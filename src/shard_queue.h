#pragma once
#include "blocking_queue.h"
#include "repair_request.h"
#include <span>

typedef struct shard
{
    ShardId shard_id;
    // Borrowed data: publication does not transfer ownership. Keep storage alive
    // and unchanged until the consumer has finished processing it.
    std::span<const std::byte> data;
} shard;

// Each vector contains one request's borrowed output views. An empty vector
// signals readiness for a healthy direct read; it is distinct from nullopt.
// The scheduler publishes while the decoder consumes completed requests.
using ShardQueue = BlockingQueue<std::vector<std::span<const uint8_t>>>;
