#include "cauchy_reed_solomon.h"
#include "src/algebra/gf256.h"
#include <algorithm>
#include <cassert>
#include <vector>
#include <immintrin.h>

#define CRS_REDUNDANCY 2
static constexpr size_t BLOCK_SIZE = 16 * 1024;

using std::span;
namespace
{
    decode_status receive_shards(
        ShardQueue &arrivals, std::vector<bool> &pending,
        size_t num_data_shards, size_t shard_size,
        std::vector<shard> &received_data, std::vector<shard> &received_parity)
    {
        size_t received = 0;
        while (received < num_data_shards)
        {
            auto s = arrivals.wait_pop();
            if (!s)
                return decode_status::failure;
            if (s->shard_id >= pending.size() || !pending[s->shard_id])
                continue;
            if (s->data.size() != shard_size)
                return decode_status::failure;
            pending[s->shard_id] = false;
            ++received;
            if (s->shard_id >= num_data_shards)
                received_parity.push_back(*s);
            else
                received_data.push_back(*s);
        }
        return decode_status::success;
    }

    std::vector<size_t> get_missing_shard_ids(span<shard const> received_data, size_t num_data_shards)
    {
        std::vector<bool> received(num_data_shards, false);
        for (auto const &s : received_data)
            received[s.shard_id] = true;

        std::vector<size_t> missing;
        for (size_t id = 0; id < num_data_shards; ++id)
        {
            if (!received[id])
                missing.push_back(id);
        }
        return missing;
    }

    // Computes the residuals by subtracting the contribution of the shards in `data` to
    // the shards in `parity` as given by `enc`. Takes time O(p * d * L), where p is
    // the number of parity shards, d is the number of data shards, and L is the shard size.
    void compute_residuals(span<shard const> data, span<shard const> parity, MatrixGF256 const &enc, span<span<uint8_t>> residuals, uint8_t num_data_shards)
    {
        assert(parity.size() == residuals.size());
        const size_t shard_size = residuals[0].size();
        const size_t block_count = (shard_size + BLOCK_SIZE - 1) / BLOCK_SIZE;

#pragma omp parallel for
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

void CauchyReedSolomonCode::init_enc_matrix()
{
    for (uint8_t i = 0; i < r; i++)
    {
        for (uint8_t j = 0; j < k; j++)
        {
            enc(i, j) = GF256::inv((k + i) ^ (j));
        }
    }
}

CauchyReedSolomonCode::CauchyReedSolomonCode(uint8_t k, uint8_t r, size_t workspace_size, uint16_t num_threads)
    : k(k), r(r), enc(r, k)
{
    assert(k > 0);
    assert(size_t{k} + r <= 256);
    this->workspace_size = workspace_size;
    this->num_threads = num_threads;
    init_enc_matrix();
}

size_t CauchyReedSolomonCode::num_data_shards() const noexcept { return k; }

size_t CauchyReedSolomonCode::num_local_shards() const noexcept { return 0; }

size_t CauchyReedSolomonCode::num_global_shards() const noexcept { return r; }

layout_info CauchyReedSolomonCode::get_layout_info() const noexcept
{
    return {r, k, sizeof(uint8_t)};
}

void CauchyReedSolomonCode::encode(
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

decode_status CauchyReedSolomonCode::repair(
    size_t target_shard,
    std::shared_ptr<ShardQueue> arrivals,
    span<std::byte> output,
    std::function<bool(size_t)> request_shard) const
{
    const size_t total_shards = size_t{k} + r;
    std::vector<bool> pending(total_shards, false);
    std::vector<shard> received_data;
    std::vector<shard> received_parity;
    size_t requested = 0;
    for (size_t source = 0; source < total_shards && requested < size_t(k) + CRS_REDUNDANCY; ++source)
    {
        if (source != target_shard && request_shard(source))
        {
            pending[source] = true;
            ++requested;
        }
    }
    if (k == 0 || requested < k)
        return decode_status::failure;

    if (receive_shards(*arrivals, pending, k, output.size(), received_data, received_parity) == decode_status::failure)
        return decode_status::failure;

    return decode(target_shard, received_data, received_parity, output);
}

decode_status CauchyReedSolomonCode::decode(
    size_t target_shard, span<const shard> received_data,
    span<const shard> received_parity, span<std::byte> output) const
{
    if (target_shard >= k || received_data.size() + received_parity.size() < k)
        return decode_status::failure;
    std::vector<bool> seen(size_t{k} + r, false);
    for (auto const &s : received_data)
    {
        if (s.shard_id >= k || s.shard_id == target_shard || seen[s.shard_id] || s.data.size() != output.size())
            return decode_status::failure;
        seen[s.shard_id] = true;
    }
    for (auto const &s : received_parity)
    {
        if (s.shard_id < k || s.shard_id >= seen.size() || seen[s.shard_id] || s.data.size() != output.size())
            return decode_status::failure;
        seen[s.shard_id] = true;
    }
    // Prefer available data, then select only the parity equations needed.
    received_parity = received_parity.first(k - received_data.size());
    const auto missing_data = get_missing_shard_ids(received_data, k);

    // compute residuals
    std::vector<std::vector<uint8_t>> residual_buffers(received_parity.size());
    std::vector<span<uint8_t>> residuals;
    residuals.reserve(residual_buffers.size());
    for (auto &buffer : residual_buffers)
    {
        buffer.resize(output.size());
        residuals.emplace_back(buffer);
    }
    compute_residuals(received_data, received_parity, enc, residuals, k);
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
#pragma omp parallel for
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
