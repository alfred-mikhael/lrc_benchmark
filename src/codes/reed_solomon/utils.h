#pragma once
#include <vector>
#include <span>
#include "src/shard_queue.h"

#define CRS_REDUNDANCY 2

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