#pragma once

#include "src/shard_queue.h"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

// Borrow the same bytes as uint8_t elements, preserving constness. The caller
// must keep the original storage alive for as long as the returned view is used.
inline std::span<uint8_t> to_uint8_span(std::span<std::byte> bytes)
{
    return {reinterpret_cast<uint8_t *>(bytes.data()), bytes.size_bytes()};
}

inline std::span<const uint8_t> to_uint8_span(std::span<const std::byte> bytes)
{
    return {reinterpret_cast<const uint8_t *>(bytes.data()), bytes.size_bytes()};
}

// Receive exactly n responses in arrival order, without validating IDs or payloads.
// Empty payloads count. Zero returns an empty vector immediately. Pending entries
// in a closed queue are still consumed; return nullopt if fewer than n remain.
// On early closure, responses already consumed are not restored. If the queue
// stays open without enough arrivals, this blocks. Extra responses remain queued.
// Reserve metadata storage before consuming anything; allocation errors propagate.
// Returned responses retain shared buffers. Bare spans still need an external owner.
inline std::optional<std::vector<RepairResponse>> receive_n(ShardQueue &arrivals, size_t n)
{
    std::vector<RepairResponse> responses;
    responses.reserve(n);
    for (size_t i = 0; i < n; ++i)
    {
        auto response = arrivals.wait_pop();
        if (!response)
            return std::nullopt;
        responses.push_back(std::move(*response));
    }
    return responses;
}

// Return IDs absent from [0, shard_count), in ascending order. Present IDs may
// be unordered or repeated. An ID outside that range throws invalid_argument.
inline std::vector<ShardId> get_missing_ids(std::span<const ShardId> present, size_t shard_count)
{
    std::vector<bool> received(shard_count, false);
    for (auto id : present)
    {
        if (id.id >= shard_count)
            throw std::invalid_argument("Shard ID is outside the layout");
        received[id.id] = true;
    }
    std::vector<ShardId> missing;
    for (size_t id = 0; id < shard_count; ++id)
        if (!received[id])
            missing.push_back(ShardId{id});
    return missing;
}

// Allocate n independent, zero-initialized arrays of shard_size bytes. The caller
// owns the arrays; construct views with {buffer.get(), shard_size} as needed.
// Zero n returns no buffers; zero shard_size returns n empty allocations.
// Allocation errors propagate, releasing any buffers already allocated.
inline std::vector<std::shared_ptr<uint8_t[]>> allocate_shard_buffer(size_t n, size_t shard_size)
{
    std::vector<std::shared_ptr<uint8_t[]>> buffers;
    buffers.reserve(n);
    for (size_t i = 0; i < n; ++i)
        buffers.push_back(std::make_shared<uint8_t[]>(shard_size));
    return buffers;
}
