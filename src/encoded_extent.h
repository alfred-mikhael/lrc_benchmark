#pragma once

#include "codes/erasure_code.h"

// One immutable set of synthetic data and parity shards in encoding order.
// A shard handle keeps its bytes alive independently of the extent.
class EncodedExtent
{
public:
    using DataInitializer = std::function<void(std::span<std::byte>)>;

    // Initialize logical bytes in shard order, skipping padding. The callback
    // must not retain the writable spans. Uninitialized bytes remain zero.
    EncodedExtent(const ErasureCode &code, size_t extent_size, DataInitializer initialize = {});

    size_t shard_size() const noexcept { return shard_size_; }
    size_t num_shards() const noexcept { return shards_.size(); }
    std::shared_ptr<const std::byte[]> shard(ShardId id) const { return shards_.at(id.id); }

private:
    size_t shard_size_;
    std::vector<std::shared_ptr<std::byte[]>> shards_;
};
