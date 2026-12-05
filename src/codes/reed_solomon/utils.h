#pragma once
#include <vector>
#include <span>
#include <algorithm>
#include <map>
#include <unordered_map>
#include <utility>
#include "src/codes/erasure_code.h"
#include "src/shard_queue.h"

#ifndef CRS_REDUNDANCY
#define CRS_REDUNDANCY 2
#endif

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
    ShardQueue &arrivals, const std::unordered_map<const uint8_t *, size_t> &shard_ids,
    size_t num_data_shards,
    std::vector<shard> &received_data, std::vector<shard> &received_parity)
{
    size_t received = 0;
    while (received < num_data_shards)
    {
        auto batch = arrivals.wait_pop();
        if (!batch)
            return decode_status::failure;
        for (const auto buffer : *batch)
        {
            const shard source{shard_ids.at(buffer.data()), std::as_bytes(buffer)};
            if (source.shard_id >= num_data_shards)
                received_parity.push_back(source);
            else
                received_data.push_back(source);
            if (++received == num_data_shards)
                break;
        }
    }
    return decode_status::success;
}

// Choose up to helper_count available helpers from the fewest racks. Racks with
// more helpers come first; ties use rack ID. Within a rack, data precedes parity.
// Output views and computation are filled by the code after selection.
inline std::vector<RepairRequest> select_repair_requests(
    size_t target_shard, size_t total_shards, size_t helper_count,
    const LocateShard &locate_shard, const std::function<bool(size_t)> &is_shard_available)
{
    std::map<size_t, std::vector<size_t>> racks;
    for (size_t source = 0; source < total_shards; ++source)
        if (source != target_shard && is_shard_available(source))
            racks[locate_shard(source).rack_id].push_back(source);
    std::vector<RepairRequest> requests;
    for (auto &[rack_id, sources] : racks)
        requests.push_back({rack_id, std::move(sources), {}, {}});
    std::sort(requests.begin(), requests.end(), [](const auto &a, const auto &b) {
        if (a.shard_ids.size() != b.shard_ids.size())
            return a.shard_ids.size() > b.shard_ids.size();
        return a.rack_id < b.rack_id;
    });
    size_t selected = 0;
    for (auto &request : requests)
    {
        if (helper_count == 0)
            break;
        request.shard_ids.resize(std::min(helper_count, request.shard_ids.size()));
        helper_count -= request.shard_ids.size();
        ++selected;
    }
    requests.resize(selected);
    return requests;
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
