#include "src/logging.h"
#include "replica_code.h"
#include "src/codes/utils.h"
#include "src/repair_session.h"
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

decode_status ReplicaCode::repair(const RepairSession &session) const
{
    const auto target_shard = session.target;
    if (target_shard.id >= num_replicas || !session.output)
        return decode_status::failure;
    for (size_t source = 0; source < num_replicas; ++source)
    {
        const ShardId helper{source};
        if (helper == target_shard)
            continue;
        const auto id = session.submit(RequestParameters::direct(session.locate(helper).rack_id, helper));
        if (!id)
            continue;

        auto response = session.receive();
        if (!response || response->id != *id)
            return decode_status::failure;
        const auto *batch = std::get_if<DirectShardResponse>(&response->payload);
        if (!batch || batch->data.size() != 1 || batch->data.front().shard_id != helper ||
            batch->shard_size != session.shard_size)
            return decode_status::failure;

        auto reconstruct = [this, target_shard, replica = batch->data.front(),
                            output = session.output, bytes = session.shard_size](auto, auto) {
            const std::span<const shard> input(&replica, 1);
            const std::span<const shard> empty;
            const bool is_data = replica.shard_id.id == 0;
            return decode(target_shard, is_data ? input : empty, is_data ? empty : input,
                          {output.get(), bytes}) == decode_status::success;
        };
        return session.compute(std::move(reconstruct))
            ? decode_status::success : decode_status::failure;
    }
    return decode_status::failure;
}
