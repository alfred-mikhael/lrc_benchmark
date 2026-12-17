#pragma once
#include "blocking_queue.h"
#include "repair_request.h"
#include <span>
#include <variant>

struct shard
{
    ShardId shard_id;
    // Decoder views extracted from responses retain their backing storage.
    std::span<const std::byte> bytes;
    std::shared_ptr<const uint8_t[]> owner{};

    const std::byte *data() const noexcept { return bytes.data(); }
};

struct DeliveredShard
{
    ShardId shard_id;
    std::shared_ptr<const uint8_t[]> data;
};

struct DirectShardResponse
{
    std::vector<DeliveredShard> data;
    size_t shard_size = 0;

    // The decoder can retain this view after releasing the response.
    shard view(size_t index) const
    {
        const auto &source = data.at(index);
        return {source.shard_id, std::as_bytes(std::span(source.data.get(), shard_size)), source.data};
    }
};

struct AggregateResponse
{
    std::vector<std::shared_ptr<const uint8_t[]>> data;
    size_t shard_size = 0;
};

struct RepairResponse
{
    OperationId id;
    std::variant<DirectShardResponse, AggregateResponse> payload;
};

// Share only the allocations delivered to the decoder.
inline RepairResponse make_repair_response(OperationId id, const RequestParameters &request)
{
    if (request.compute)
        return {id, AggregateResponse{{request.outputs.begin(), request.outputs.end()}, request.shard_size}};
    DirectShardResponse response;
    response.shard_size = request.shard_size;
    for (size_t i = 0; i < request.inputs.size(); ++i)
        response.data.push_back({request.shard_ids.at(i), request.inputs[i]});
    return {id, std::move(response)};
}

// One response per completed request. An empty direct response signals readiness
// for a healthy direct read; it is distinct from queue closure (nullopt).
using ShardQueue = BlockingQueue<RepairResponse>;
