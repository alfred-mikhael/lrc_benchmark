#include "src/logging.h"
#include "replica_code.h"
#include "src/codes/utils.h"
#include <algorithm>
#include <cassert>
#include <stdexcept>

ReplicaCode::ReplicaCode(uint16_t num_threads, size_t num_replicas)
    : ErasureCode(1, num_replicas ? num_replicas - 1
                                  : throw std::invalid_argument("At least one replica is required"))
{
    this->num_threads = num_threads;
    this->num_replicas = num_replicas;
    for (auto id : get_parity_shards())
        generator(id.id, 0) = 1;
}

layout_info ReplicaCode::get_layout_info() const noexcept
{
    return layout_info{.num_parity_shards = num_parity_shards(), .num_data_shards = 1, .pad_to = 1};
}

void ReplicaCode::encode(
    std::vector<std::span<std::byte const>> const &data_shards,
    std::vector<std::span<std::byte>> const &parity_shards) const
{
    std::span<std::byte const> data = data_shards[0];
    for (std::span<std::byte> p_shard : parity_shards)
    {
        // deep copy of data into p_shard
        assert(data.size() == p_shard.size());
        std::ranges::copy(data, p_shard.begin());
    }
}

decode_status ReplicaCode::decode(
    ShardId target_shard, std::span<const shard> received_data,
    std::span<const shard> received_parity, std::span<std::byte> output) const
{
    EC_LOG("DEBUG", "event=decode_begin code=ReplicaCode target=" << target_shard.id << " bytes=" << output.size());
#ifndef NDEBUG
    for (const auto &input : received_data)
        EC_LOG("DEBUG", "event=decode_input kind=data shard=" << input.shard_id.id << " bytes=" << input.shard_size);
    for (const auto &input : received_parity)
        EC_LOG("DEBUG", "event=decode_input kind=parity shard=" << input.shard_id.id << " bytes=" << input.shard_size);
#endif
    if (target_shard.id >= num_replicas || received_data.size() + received_parity.size() == 0)
        return decode_status::failure;
    std::vector<bool> seen(num_replicas, false);
    for (auto const &s : received_data)
    {
        if (s.shard_id.id != 0 || s.shard_id == target_shard || seen[s.shard_id.id] || (s.shard_size && !s.data()) || s.shard_size != output.size())
            return decode_status::failure;
        seen[s.shard_id.id] = true;
    }
    for (auto const &s : received_parity)
    {
        if (s.shard_id.id == 0 || s.shard_id.id >= num_replicas || s.shard_id == target_shard || seen[s.shard_id.id] || (s.shard_size && !s.data()) || s.shard_size != output.size())
            return decode_status::failure;
        seen[s.shard_id.id] = true;
    }
    const auto &source = received_data.empty() ? received_parity.front() : received_data.front();
    std::ranges::copy(source.view(), output.begin());
    return decode_status::success;
}
