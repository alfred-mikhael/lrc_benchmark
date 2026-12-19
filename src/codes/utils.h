#pragma once

#include "src/identifiers.h"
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
