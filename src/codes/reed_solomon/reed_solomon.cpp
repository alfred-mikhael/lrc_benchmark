#include "src/logging.h"
#include "reed_solomon.h"
#include "src/algebra/gf256.h"
#include "src/algebra/bitwise.h"
#include "utils.h"
#include <algorithm>
#include <cassert>
#include <vector>
#include <immintrin.h>

static constexpr size_t BLOCK_SIZE = 16 * 1024;

using std::span;
namespace
{
    // Accumulate this rack's weighted inputs into its zero-initialized output.
    void aggregate_rack(span<const span<const uint8_t>> inputs, span<uint8_t> output,
                        span<const uint8_t> coefficients, uint16_t num_threads)
    {
        const size_t blocks = (output.size() + BLOCK_SIZE - 1) / BLOCK_SIZE;
#pragma omp parallel for num_threads(num_threads)
        for (size_t block = 0; block < blocks; ++block)
        {
            const size_t begin = block * BLOCK_SIZE;
            const size_t end = std::min(output.size(), begin + BLOCK_SIZE);
            for (size_t source = 0; source < inputs.size(); ++source)
            {
                const auto factor = coefficients[source];
                const auto lo = GF256::lo_nib(factor);
                const auto hi = GF256::hi_nib(factor);
                size_t offset = begin;
                for (; end - offset >= 32; offset += 32)
                {
                    auto destination = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(output.data() + offset));
                    const auto input = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(inputs[source].data() + offset));
                    GF256::fma_avx2(destination, input, lo, hi);
                    _mm256_storeu_si256(reinterpret_cast<__m256i *>(output.data() + offset), destination);
                }
                const auto &products = GF256::multiplication_table(factor);
                for (; offset < end; ++offset)
                    output[offset] ^= products[inputs[source][offset]];
            }
        }
    }

    // Computes the residuals by subtracting the contribution of the shards in `data` to
    // the shards in `parity` as given by `enc`. Takes time O(p * d * L), where p is
    // the number of parity shards, d is the number of data shards, and L is the shard size.
    void compute_residuals(span<shard const> data, span<shard const> parity, MatrixGF256 const &enc, span<span<uint8_t>> residuals, uint8_t num_data_shards, uint16_t num_threads)
    {
        assert(parity.size() == residuals.size());
        const size_t shard_size = residuals[0].size();
        const size_t block_count = (shard_size + BLOCK_SIZE - 1) / BLOCK_SIZE;

#pragma omp parallel for num_threads(num_threads)
        for (size_t block = 0; block < block_count; block++)
        {
            const size_t begin = block * BLOCK_SIZE;
            const size_t end = std::min(shard_size, (block + 1) * BLOCK_SIZE);
            for (size_t i = 0; i < parity.size(); i++)
            {
                auto p = parity[i];
                std::copy(p.data.begin() + begin, p.data.begin() + end,
                          std::as_writable_bytes(residuals[i]).begin() + begin);
                for (auto ds : data)
                {
                    auto factor = enc(p.shard_id.id - num_data_shards, ds.shard_id.id);
                    // avoid repeated loads inside hot loop
                    auto const rdest = residuals[i].data();
                    auto const ddest = ds.data.data();
                    auto const lo = GF256::lo_nib(factor);
                    auto const hi = GF256::hi_nib(factor);
                    size_t k = begin;
                    for (; end - k >= 64; k += 64)
                    {
                        auto a = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(rdest + k));
                        auto b = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(ddest + k));
                        auto aa = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(rdest + k + 32));
                        auto bb = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(ddest + k + 32));
                        GF256::fma_avx2(a, b, lo, hi);
                        GF256::fma_avx2(aa, bb, lo, hi);
                        _mm256_storeu_si256(reinterpret_cast<__m256i *>(rdest + k), a);
                        _mm256_storeu_si256(reinterpret_cast<__m256i *>(rdest + k + 32), aa);
                    }
                    const auto &products = GF256::multiplication_table(factor);
                    for (; k < end; k++)
                    {
                        residuals[i][k] ^= products[std::to_integer<uint8_t>(ds.data[k])];
                    }
                }
            }
        }
    }
};

void ReedSolomonCode::init_enc_matrix()
{
    for (uint8_t i = 0; i < r; i++)
    {
        for (uint8_t j = 0; j < k; j++)
        {
            enc(i, j) = GF256::inv((k + i) ^ (j));
        }
    }
}

ReedSolomonCode::ReedSolomonCode(uint8_t k, uint8_t r, uint16_t num_threads)
    : k(k), r(r), enc(r, k)
{
    assert(k > 0);
    assert(size_t{k} + r <= 256);
    this->num_threads = num_threads;
    init_enc_matrix();
}

size_t ReedSolomonCode::num_data_shards() const noexcept { return k; }

size_t ReedSolomonCode::num_local_shards() const noexcept { return 0; }

size_t ReedSolomonCode::num_global_shards() const noexcept { return r; }

layout_info ReedSolomonCode::get_layout_info() const noexcept
{
    return {r, k, sizeof(uint8_t)};
}

void ReedSolomonCode::encode(
    std::vector<span<std::byte const>> const &data_shards,
    std::vector<span<std::byte>> const &parity_shards) const
{
    size_t shard_size = data_shards[0].size();

    for (uint8_t p = 0; p < r; p++)
    {
        const auto output = parity_shards[p];
        for (uint8_t d = 0; d < k; d++)
        {
            const uint8_t coeff = enc(p, d);
            const auto input = data_shards[d];
            for (size_t offset = 0; offset < shard_size; offset++)
            {
                output[offset] ^= static_cast<std::byte>(
                    GF256::mult(coeff, std::to_integer<uint8_t>(input[offset])));
            }
        }
    }
}

decode_status ReedSolomonCode::repair(
    ShardId target_shard,
    std::shared_ptr<ShardQueue> arrivals,
    span<std::byte> output,
    RackRequestScheduler schedule_rack_request,
    ShardLocator locate_shard,
    std::function<bool(ShardId)> is_shard_available) const
{
    EC_LOG("DEBUG", "event=repair_begin code=ReedSolomonCode target=" << target_shard.id << " bytes=" << output.size());
    auto requests = select_repair_requests(target_shard, size_t{k} + r,
        size_t{k} + CRS_REDUNDANCY, locate_shard, is_shard_available);
    if (validate_repair_inputs(target_shard, output.size(), get_layout_info(), requests) == decode_status::failure)
        return decode_status::failure;
    if (output.empty())
        return decode_status::success;
    repair_buffers.clear();
    if constexpr (CRS_REDUNDANCY > 0)
        return repair_from_shards(*this, repair_buffers, target_shard,
            std::move(requests), *arrivals, output, schedule_rack_request);

    const auto make_computation = [threads = num_threads](std::vector<uint8_t> factors) -> RepairComputation {
        return [factors = std::move(factors), threads](auto inputs, auto outputs) {
            aggregate_rack(inputs, outputs.front(), factors, threads);
        };
    };
    return repair_from_racks(k, repair_buffers, enc, make_computation,
        target_shard, std::move(requests), *arrivals, output, schedule_rack_request);
}

decode_status ReedSolomonCode::decode(
    ShardId target_shard, span<const shard> received_data,
    span<const shard> received_parity, span<std::byte> output) const
{
    EC_LOG("DEBUG", "event=decode_begin code=ReedSolomonCode target=" << target_shard.id << " bytes=" << output.size());
#ifndef NDEBUG
    for (const auto &input : received_data)
        EC_LOG("DEBUG", "event=decode_input kind=data shard=" << input.shard_id.id << " bytes=" << input.data.size());
    for (const auto &input : received_parity)
        EC_LOG("DEBUG", "event=decode_input kind=parity shard=" << input.shard_id.id << " bytes=" << input.data.size());
#endif
    if (validate_decode_inputs(target_shard, received_data, received_parity,
                               output.size(), get_layout_info()) == decode_status::failure)
        return decode_status::failure;
    // Prefer available data, then select only the parity equations needed.
    received_parity = received_parity.first(k - received_data.size());
    const auto missing_data = get_missing_shard_ids(received_data, k);

    // compute residuals
    std::vector<std::vector<uint8_t>> residual_buffers(received_parity.size());
    auto residuals = init_residuals(residual_buffers, output.size());
    compute_residuals(received_data, received_parity, enc, residuals, k, num_threads);
    MatrixGF256 to_inv{received_parity.size()};
    for (size_t row = 0; row < missing_data.size(); row++)
    {
        for (size_t col = 0; col < missing_data.size(); col++)
        {
            to_inv(row, col) = enc(received_parity[row].shard_id.id - k, missing_data[col].id);
        }
    }
    auto dec = to_inv.inv();
    size_t target_row = std::find(missing_data.begin(), missing_data.end(), target_shard) - missing_data.begin();
    auto dec_row = dec.get_row(target_row);
    // reconstruct target
    size_t num_blocks = (output.size() + BLOCK_SIZE - 1) / BLOCK_SIZE;
#pragma omp parallel for num_threads(num_threads)
    for (size_t block = 0; block < num_blocks; block++)
    {
        size_t begin = block * BLOCK_SIZE;
        size_t end = std::min(output.size(), (block + 1) * BLOCK_SIZE);
        size_t i = begin;
        for (; end - i >= 32; i += 32)
        {
            __m256i a = _mm256_loadu_si256(reinterpret_cast<__m256i *>(output.data() + i));
            for (size_t j = 0; j < residuals.size(); j++)
            {
                __m256i b = _mm256_loadu_si256(reinterpret_cast<__m256i *>(residuals[j].data() + i));
                GF256::fma_avx2(a, b, dec_row[j]);
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(output.data() + i), a);
        }
        for (; i < end; i++)
        {
            for (size_t j = 0; j < residuals.size(); j++)
            {
                output[i] ^= static_cast<std::byte>(GF256::mult(residuals[j][i], dec(target_row, j)));
            }
        }
    }
    return decode_status::success;
}
