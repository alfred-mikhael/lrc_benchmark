#pragma once

#include "src/codes/utils.h"

// One machine per shard. Vary the disk ordering independently of placement.
struct RepairScenario
{
    StorageConditions storage{{}, {}};
    UniformMachineSelection selection{42};
    DeliveryScheduler scheduler{std::chrono::microseconds{5}};

    RepairScenario(size_t count, size_t racks, bool reverse = false)
    {
        FluidNetworkModel network;
        for (size_t i = 0; i < racks; ++i)
        {
            storage.add_rack({true, {i}, {}});
            network.add_rack({i});
        }
        for (size_t i = 0; i < count; ++i)
        {
            const MachineLocation location{{i % racks}, {i}};
            storage.add_machine(location, {true, 0.001L / (reverse ? count - i : i + 1)});
            storage.add_shard({{0}, {i}}, location);
            network.add_machine(location);
        }
        scheduler.start(std::move(network), storage);
    }

    MachineLocation locate(size_t id) const
    {
        return storage.get_shard_location({{0}, {id}});
    }
};
