#pragma once
#include "blocking_queue.h"
#include "repair_request.h"
#include <span>
#include <variant>

struct shard
{
    ShardId shard_id;
    std::shared_ptr<const std::byte[]> storage;
    size_t shard_size = 0;

    // Copy the shard to retain storage. The pointer and span borrow its bytes.
    const std::byte *data() const noexcept { return storage.get(); }
    std::span<const std::byte> view() const noexcept { return {data(), shard_size}; }
};

struct DirectShardResponse
{
    std::vector<shard> data;
    size_t shard_size = 0;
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
    {
        const auto &input = request.inputs[i];
        std::shared_ptr<const std::byte[]> storage(input, reinterpret_cast<const std::byte *>(input.get()));
        response.data.push_back({request.shard_ids.at(i), std::move(storage), request.shard_size});
    }
    return {id, std::move(response)};
}

// One response per completed request. An empty direct response signals readiness
// for a healthy direct read; it is distinct from queue closure (nullopt).
using ShardQueue = BlockingQueue<RepairResponse>;
