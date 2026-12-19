#pragma once

#include "src/codes/utils.h"

// One machine per shard. Vary the disk ordering independently of placement.
struct RepairScenario
{
    static ClusterTopology make_layout(size_t count, size_t racks)
    {
        ClusterTopology layout;
        for (size_t i = 0; i < racks; ++i)
            layout.add_rack({i});
        for (size_t i = 0; i < count; ++i)
            layout.add_machine({i % racks, i});
        return layout;
    }

    const ClusterTopology layout;
    StorageConditions storage{layout};
    UniformMachineSelection selection{42};
    DeliveryScheduler scheduler{std::chrono::microseconds{5}};

    RepairScenario(size_t count, size_t racks, bool reverse = false)
        : layout(make_layout(count, racks))
    {
        FluidNetworkModel network(layout);
        for (size_t i = 0; i < count; ++i)
        {
            const MachineLocation location{{i % racks}, {i}};
            storage.set_machine_info(location, {true, 0.001L / (reverse ? count - i : i + 1)});
            storage.add_shard({{0}, {i}}, location);
        }
        scheduler.start(std::move(network), storage);
    }

    MachineLocation locate(size_t id) const
    {
        return storage.get_shard_location({{0}, {id}});
    }
};
