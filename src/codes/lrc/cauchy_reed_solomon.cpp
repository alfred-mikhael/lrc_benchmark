#include "cauchy_reed_solomon.h"
#include "src/algebra/gf256.h"
#include <algorithm>
#include <cassert>
#include <vector>

#define CRS_REDUNDANCY 3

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
        for (size_t i = 0; i < parity.size(); i++)
        {
            auto p = parity[i];
            std::copy(p.data.begin(), p.data.end(), std::as_writable_bytes(residuals[i]).begin());
            for (auto ds : data)
            {
                // fused multiply-add operation
                auto factor = enc(p.shard_id - num_data_shards, ds.shard_id);
                for (size_t k = 0; k < ds.data.size(); k++)
                {
                    residuals[i][k] ^= GF256::mult(factor, std::to_integer<uint8_t>(ds.data[k]));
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
    // reconstruct target
    for (size_t i = 0; i < output.size(); i++)
    {
        for (size_t j = 0; j < residuals.size(); j++)
        {
            output[i] ^= static_cast<std::byte>(GF256::mult(residuals[j][i], dec(target_row, j)));
        }
    }
    return decode_status::success;
}
