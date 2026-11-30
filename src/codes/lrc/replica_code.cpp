#include "replica_code.h"
#include <algorithm>
#include <cassert>

ReplicaCode::ReplicaCode(size_t workspace_size, uint16_t num_threads,
                         size_t num_replicas)
{
    this->workspace_size = workspace_size;
    this->num_threads = num_threads;
    this->num_replicas = num_replicas;
}

size_t ReplicaCode::num_data_shards() const noexcept
{
    return 1;
}

size_t ReplicaCode::num_local_shards() const noexcept
{
    return 0;
}

size_t ReplicaCode::num_global_shards() const noexcept
{
    return num_replicas - 1;
}

layout_info ReplicaCode::get_layout_info() const noexcept
{
    return layout_info{.num_parity_shards = num_global_shards(), .num_data_shards = 1, .symbol_size = 1};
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

decode_status ReplicaCode::repair(
    size_t target_shard,
    std::shared_ptr<ShardQueue> arrivals,
    std::span<std::byte> output,
    std::function<bool(size_t)> request_shard) const
{
    size_t source = 0;
    while (source < num_replicas
           && (source == target_shard || !request_shard(source)))
        ++source;
    if (source == num_replicas)
        return decode_status::failure;

    while (auto received = arrivals->wait_pop())
    {
        if (received->shard_id != source)
            continue;
        if (received->data.size() != output.size())
            return decode_status::failure;
        std::ranges::copy(received->data, output.begin());
        return decode_status::success;
    }
    return decode_status::failure;
}
