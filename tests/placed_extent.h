#pragma once

#include "src/codes/lrc/replica_code.h"
#include "src/repair_session.h"
#include <algorithm>
#include <initializer_list>

// The first location holds the target. Subsequent locations hold helpers
// numbered from 1, including helpers that share a machine with the target.
struct PlacedExtent
{
    EncodedExtent data;
    const StorageConditions &storage;
    UniformMachineSelection selection{42};

    PlacedExtent(StorageConditions &storage, std::initializer_list<MachineLocation> locations,
                 size_t bytes = 1000, uint8_t value = 0)
        : data(ReplicaCode(1, locations.size()), bytes, [value](auto shard) {
              std::ranges::fill(shard, std::byte{value});
          }), storage(storage)
    {
        size_t id = 0;
        for (auto location : locations)
            storage.add_shard({{0}, {id++}}, location);
    }

    RepairSession start(DeliveryScheduler &scheduler, FluidNetworkModel network)
    {
        return RepairSession(data, {0}, {0}, storage, scheduler, std::move(network), selection);
    }
};
