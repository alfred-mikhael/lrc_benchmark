#pragma once

#include "src/repair_response.h"
#include <algorithm>

// Give array and vector fixtures the same ownership guarantees as delivered shards.
inline shard copy_test_shard(ShardId id, std::span<const std::byte> bytes)
{
    auto storage = std::make_shared<std::byte[]>(bytes.size());
    std::ranges::copy(bytes, storage.get());
    return {id, std::move(storage), bytes.size()};
}
