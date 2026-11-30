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

std::optional<RepairDAG> ReplicaCode::plan_repair(
    size_t shard_number,
    size_t shard_size,
    std::span<const size_t> unavailable_shards) const
{
    size_t source = 0;
    while (source < num_replicas
           && (source == shard_number
               || std::find(unavailable_shards.begin(), unavailable_shards.end(), source)
                      != unavailable_shards.end()))
        ++source;
    if (source == num_replicas)
        return std::nullopt;
    RepairDAG dag;
    dag.target_shard = shard_number;
    auto rinp = RepairInput{.shard_id = source};
    auto rnode = RepairNode{.byte_size = shard_size, .operation = rinp};
    dag.add_node(rnode);
    dag.result = 0;
    return dag;
}

decode_status ReplicaCode::repair(
    const RepairDAG &plan,
    ShardQueue &arrivals,
    std::span<std::byte> output) const
{
    auto shard_id = std::get_if<RepairInput>(&plan.nodes[0].operation)->shard_id;
    std::optional<shard> received;
    do
    {
        received = arrivals.wait_pop();
        if (received.has_value() && (*received).shard_id == shard_id)
        {
            std::ranges::copy((*received).data, output.begin());
            return decode_status::success;
        }
    } while (received != std::nullopt);
    return decode_status::failure;
}
