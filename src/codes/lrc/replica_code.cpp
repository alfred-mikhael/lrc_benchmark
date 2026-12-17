#include "src/logging.h"
#include "replica_code.h"
#include <algorithm>
#include <cassert>

ReplicaCode::ReplicaCode(uint16_t num_threads, size_t num_replicas)
{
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
    return layout_info{.num_parity_shards = num_global_shards(), .num_data_shards = 1, .pad_to = 1};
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

decode_status ReplicaCode::repair(
    ShardId target_shard,
    std::shared_ptr<ShardQueue> arrivals,
    std::span<std::byte> output,
    RackRequestScheduler schedule_rack_request,
    ShardLocator locate_shard,
    std::function<bool(ShardId)> is_shard_available) const
{
    EC_LOG("DEBUG", "event=repair_begin code=ReplicaCode target=" << target_shard.id << " bytes=" << output.size());
    if (target_shard.id >= num_replicas)
        return decode_status::failure;
    for (size_t source = 0; source < num_replicas; ++source)
    {
        if (ShardId{source} == target_shard || !is_shard_available(ShardId{source}))
            continue;
        auto request = RequestParameters::direct(locate_shard(ShardId{source}).rack_id, ShardId{source});
        const auto id = schedule_rack_request(request);
        if (!id)
            continue;
        const auto received = arrivals->wait_pop();
        if (!received || received->id != *id)
            return decode_status::failure;
        const auto *batch = std::get_if<DirectShardResponse>(&received->payload);
        if (!batch || batch->data.size() != 1 || batch->data.front().shard_id != ShardId{source} ||
            !batch->data.front().data() ||
            batch->data.front().shard_size != batch->shard_size || batch->shard_size != output.size())
            return decode_status::failure;
        EC_LOG("DEBUG", "event=consume_replica queue=" << arrivals.get() << " shard=" << source
            << " buffer=" << static_cast<const void *>(batch->data.front().data())
            << " bytes=" << batch->shard_size);
        std::ranges::copy(batch->data.front().view(), output.begin());
        return decode_status::success;
    }
    return decode_status::failure;
}
