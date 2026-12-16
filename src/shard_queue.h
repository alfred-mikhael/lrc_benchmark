#pragma once
#include "blocking_queue.h"
#include "repair_request.h"
#include <span>
#include <variant>

typedef struct shard
{
    ShardId shard_id;
    // Borrowed data: publication does not transfer ownership. Keep storage alive
    // and unchanged until the consumer has finished processing it.
    std::span<const std::byte> bytes;

    const std::byte *data() const noexcept { return bytes.data(); }
} shard;

struct DirectShardResponse
{
    // Same order as the request's shard_ids. Views borrow the source storage.
    std::vector<shard> data;
};

struct AggregateResponse
{
    // Computed outputs, including computations performed at reconstruction.
    // These views borrow the request's output storage and have no shard identity.
    std::vector<std::span<const uint8_t>> data;
};

struct RepairResponse
{
    RequestId id;
    std::variant<DirectShardResponse, AggregateResponse> payload;
};

// Build a completion after the request's computation and transfers finish.
// Copies metadata only. All referenced bytes must remain alive and unchanged
// until the consumer has finished processing the response.
inline RepairResponse make_repair_response(
    const RepairRequest &request, std::span<const std::span<const uint8_t>> inputs)
{
    if (request.compute)
        return {request.id, AggregateResponse{{request.outputs.begin(), request.outputs.end()}}};
    DirectShardResponse response;
    for (size_t i = 0; i < inputs.size(); ++i)
        response.data.push_back({request.shard_ids.at(i), std::as_bytes(inputs[i])});
    return {request.id, std::move(response)};
}

// One response per completed request. An empty direct response signals readiness
// for a healthy direct read; it is distinct from queue closure (nullopt).
using ShardQueue = BlockingQueue<RepairResponse>;
