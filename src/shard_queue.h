#pragma once
#include "repair_request.h"
#include <span>
#include <queue>
#include <optional>
#include <mutex>
#include <condition_variable>

typedef struct shard
{
    ShardId shard_id;
    // Borrowed data: publication does not transfer ownership. Keep storage alive
    // and unchanged until the consumer has finished processing it.
    std::span<const std::byte> data;
} shard;

// SPSC queue for repair operations. A producer may publish
// while a consumer decodes. Synchronization makes published data visible to
// the consumer; it does not protect subsequent mutations of the backing data.
class ShardQueue
{
    std::condition_variable cv;
    std::queue<std::vector<std::span<const uint8_t>>> arrivals;
    mutable std::mutex lock;
    bool open;

public:
    ShardQueue();

    // Nonblocking; returns empty if no completion is currently available.
    std::optional<std::vector<std::span<const uint8_t>>> try_pop();
    // Waits for an arrival or closure. Returns empty only when closed and drained.
    std::optional<std::vector<std::span<const uint8_t>>> wait_pop();
    // Publishes completed outputs and wakes a waiting consumer.
    // Requires an open queue.
    // Each vector contains one request's borrowed output views. An empty vector
    // signals readiness for a healthy direct read; it is distinct from nullopt.
    void push(std::vector<std::span<const uint8_t>> outputs);
    // Marks delivery complete and wakes waiting consumers. Already queued shards
    // remain available for consumption. No further pushes are permitted.
    void close();
};
