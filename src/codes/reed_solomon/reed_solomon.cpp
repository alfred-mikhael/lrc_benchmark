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
    std::vector<uint8_t> reconstruction_coefficients(
        size_t target, size_t k, const std::vector<RepairRequest> &requests,
        const MatrixGF256 &encoding)
    {
        std::vector<size_t> helpers;
        std::vector<size_t> parity;
        std::vector<bool> available_data(k, false);
        for (const auto &request : requests)
            for (const auto source : request.shard_ids)
            {
                helpers.push_back(source);
                if (source < k)
                    available_data[source] = true;
                else
                    parity.push_back(source);
            }
        std::vector<size_t> missing_data;
        for (size_t source = 0; source < k; ++source)
            if (!available_data[source])
                missing_data.push_back(source);

        // A contains only the selected parity equations for missing data.
        MatrixGF256 missing_matrix(missing_data.size());
        for (size_t row = 0; row < parity.size(); ++row)
            for (size_t col = 0; col < missing_data.size(); ++col)
                missing_matrix(row, col) = encoding(parity[row] - k, missing_data[col]);
        const auto inverse = missing_matrix.inv();
        const size_t target_row = std::find(missing_data.begin(), missing_data.end(), target) - missing_data.begin();
        const auto weights = inverse.get_row(target_row);

        // target = d * parity XOR (d * B) * available_data, where d is
        // the target row of A^-1. Preserve the request/input order of helpers.
        std::vector<uint8_t> coefficients(helpers.size(), 0);
        size_t parity_index = 0;
        for (size_t i = 0; i < helpers.size(); ++i)
        {
            if (helpers[i] >= k)
                coefficients[i] = weights[parity_index++];
            else
                for (size_t p = 0; p < parity.size(); ++p)
                    coefficients[i] ^= GF256::mult(weights[p], encoding(parity[p] - k, helpers[i]));
        }
        return coefficients;
    }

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
                    auto factor = enc(p.shard_id - num_data_shards, ds.shard_id);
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
    size_t target_shard,
    std::shared_ptr<ShardQueue> arrivals,
    span<std::byte> output,
    ScheduleRackRequest schedule_rack_request,
    LocateShard locate_shard,
    std::function<bool(size_t)> is_shard_available) const
{
    if (target_shard >= k)
        return decode_status::failure;
    auto requests = select_repair_requests(target_shard, size_t{k} + r,
        size_t{k} + CRS_REDUNDANCY, locate_shard, is_shard_available);
    size_t helper_count = 0;
    for (const auto &request : requests)
        helper_count += request.shard_ids.size();
    if (helper_count < k)
        return decode_status::failure;
    if (output.empty())
        return decode_status::success;
    repair_buffers.clear();
    if constexpr (CRS_REDUNDANCY > 0)
        return repair_from_shards(target_shard, std::move(requests), *arrivals, output, schedule_rack_request);
    else
        return repair_from_rack_contributions(target_shard, std::move(requests), *arrivals, output, schedule_rack_request);
}

decode_status ReedSolomonCode::repair_from_shards(
    size_t target_shard, std::vector<RepairRequest> requests, ShardQueue &arrivals,
    span<std::byte> output, const ScheduleRackRequest &schedule) const
{
    std::unordered_map<const uint8_t *, size_t> shard_ids;
    for (auto &request : requests)
    {
        for (const auto source : request.shard_ids)
        {
            repair_buffers.push_back(std::make_unique<uint8_t[]>(output.size()));
            auto *buffer = repair_buffers.back().get();
            request.outputs.emplace_back(buffer, output.size());
            shard_ids.emplace(buffer, source);
        }
        request.compute = [](auto inputs, auto outputs) {
            for (size_t i = 0; i < inputs.size(); ++i)
                std::copy(inputs[i].begin(), inputs[i].end(), outputs[i].begin());
        };
        if (!schedule(request))
            return decode_status::failure;
    }
    std::vector<shard> received_data;
    std::vector<shard> received_parity;
    if (receive_shards(arrivals, shard_ids, k, received_data, received_parity) == decode_status::failure)
        return decode_status::failure;
    return decode(target_shard, received_data, received_parity, output);
}

decode_status ReedSolomonCode::repair_from_rack_contributions(
    size_t target_shard, std::vector<RepairRequest> requests, ShardQueue &arrivals,
    span<std::byte> output, const ScheduleRackRequest &schedule) const
{
    const auto coefficients = reconstruction_coefficients(target_shard, k, requests, enc);
    size_t offset = 0;
    for (auto &request : requests)
    {
        repair_buffers.push_back(std::make_unique<uint8_t[]>(output.size()));
        request.outputs.emplace_back(repair_buffers.back().get(), output.size());
        std::vector<uint8_t> factors(coefficients.begin() + offset,
                                     coefficients.begin() + offset + request.shard_ids.size());
        offset += request.shard_ids.size();
        request.compute = [factors = std::move(factors), threads = num_threads](auto inputs, auto outputs) {
            aggregate_rack(inputs, outputs.front(), factors, threads);
        };
        if (!schedule(request))
            return decode_status::failure;
    }
    const span<uint8_t> destination{reinterpret_cast<uint8_t *>(output.data()), output.size()};
    for (size_t received = 0; received < requests.size(); ++received)
    {
        const auto batch = arrivals.wait_pop();
        if (!batch)
            return decode_status::failure;
        xor_avx2(destination, batch->front());
    }
    return decode_status::success;
}

decode_status ReedSolomonCode::decode(
    size_t target_shard, span<const shard> received_data,
    span<const shard> received_parity, span<std::byte> output) const
{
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
            to_inv(row, col) = enc(received_parity[row].shard_id - k, missing_data[col]);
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
