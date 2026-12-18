#pragma once

#include "identifiers.h"
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

class StorageConditions;

// Entry i is the destination of shard i within a single extent.
using Placement = std::vector<MachineLocation>;

// Built-in policies use every machine once before starting another pass.
// They include offline machines and throw std::invalid_argument if a nonempty
// extent has no machines to use.

// Visit racks in ID order and machines within each rack in ID order.
struct SequentialPlacement
{
    Placement operator()(const StorageConditions &, ExtentId, std::size_t shard_count) const;
};

// Take one machine per rack in ID order, skipping exhausted racks within a pass.
struct RoundRobinPlacement
{
    Placement operator()(const StorageConditions &, ExtentId, std::size_t shard_count) const;
};

// Shuffle machines each pass. Each call restarts the generator with the given seed.
struct RandomPlacement
{
    std::uint64_t seed;

    Placement operator()(const StorageConditions &, ExtentId, std::size_t shard_count) const;
};

// Place a new extent between reads or repairs. Repeated and offline destinations
// are allowed. Warn once if there are fewer machines than shards. An existing
// extent or unknown destination is rejected before any locations are added.
void place_extent(StorageConditions &conditions, ExtentId extent_id, const Placement &locations);

// A policy receives a read-only view of the cluster and returns one destination
// per shard in shard ID order. Custom policies can be lambdas or function objects.
template <typename Policy>
void place_extent(StorageConditions &conditions, ExtentId extent_id,
                  std::size_t shard_count, Policy &&policy)
{
    Placement locations = std::forward<Policy>(policy)(std::as_const(conditions), extent_id, shard_count);
    if (locations.size() != shard_count)
        throw std::invalid_argument("Placement must provide one destination per shard");
    place_extent(conditions, extent_id, locations);
}
