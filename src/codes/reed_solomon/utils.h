#pragma once
#include <vector>
#include <span>
#include "src/codes/erasure_code.h"
#include "src/shard_queue.h"

#define CRS_REDUNDANCY 2

inline decode_status validate_decode_inputs(
    size_t target_shard, std::span<shard const> received_data,
    std::span<shard const> received_parity, size_t shard_size,
    layout_info const &layout)
{
    const size_t k = layout.num_data_shards;
    if (target_shard >= k || received_data.size() + received_parity.size() < k ||
        layout.pad_to == 0 || shard_size % layout.pad_to != 0)
        return decode_status::failure;
    std::vector<bool> seen(k + layout.num_parity_shards, false);
    for (auto const &s : received_data)
    {
        if (s.shard_id >= k || s.shard_id == target_shard || seen[s.shard_id] || s.data.size() != shard_size)
            return decode_status::failure;
        seen[s.shard_id] = true;
    }
    for (auto const &s : received_parity)
    {
        if (s.shard_id < k || s.shard_id >= seen.size() || seen[s.shard_id] || s.data.size() != shard_size)
            return decode_status::failure;
        seen[s.shard_id] = true;
    }
    return decode_status::success;
}

// The caller owns the buffers and must keep their storage valid while using the spans.
inline std::vector<std::span<uint8_t>> init_residuals(
    std::vector<std::vector<uint8_t>> &buffers, size_t shard_size)
{
    std::vector<std::span<uint8_t>> residuals;
    residuals.reserve(buffers.size());
    for (auto &buffer : buffers)
    {
        buffer.resize(shard_size);
        residuals.emplace_back(buffer);
    }
    return residuals;
}

inline decode_status receive_shards(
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

// Request up to k + CRS_REDUNDANCY helpers and mark accepted requests in pending.
// Resets pending to k + r entries; accepted requests remain marked on failure.
inline decode_status rs_request_shards(
    size_t target_shard, size_t k, size_t r,
    std::function<bool(size_t)> const &request_shard, std::vector<bool> &pending)
{
    const size_t total_shards = k + r;
    pending.assign(total_shards, false);
    size_t requested = 0;
    for (size_t source = 0; source < total_shards && requested < k + CRS_REDUNDANCY; ++source)
    {
        if (source != target_shard && request_shard(source))
        {
            pending[source] = true;
            ++requested;
        }
    }
    if (k == 0 || requested < k)
        return decode_status::failure;

    return decode_status::success;
}

inline std::vector<size_t> get_missing_shard_ids(std::span<shard const> received_data, size_t num_data_shards)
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
