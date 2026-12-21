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
    StorageConditions storage;
    UniformMachineSelection selection{42};

    PlacedExtent(Cluster &cluster, std::initializer_list<MachineLocation> locations,
                 size_t bytes = 1000, uint8_t value = 0)
        : data(ReplicaCode(1, locations.size()), bytes, [value](auto shard) {
              std::ranges::fill(shard, std::byte{value});
          }), storage(cluster)
    {
        size_t id = 0;
        for (auto location : locations)
            cluster.add_shard({{0}, {id++}}, location);
    }

    RepairSession start(DeliveryScheduler &scheduler, FluidNetworkModel network)
    {
        return RepairSession(data, {0}, {0}, storage, scheduler, std::move(network), selection);
    }
};
