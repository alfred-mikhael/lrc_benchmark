#pragma once

#include "src/repair_session.h"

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

    Cluster cluster;
    Availability availability{cluster.topology()};
    std::mt19937_64 disks{47};
    UniformMachineSelection selection{42};
    FluidNetworkModel network{cluster.topology()};
    DeliveryScheduler scheduler{std::chrono::microseconds{5}};

    RepairScenario(size_t count, size_t racks, bool reverse = false)
        : cluster(make_layout(count, racks))
    {
        for (size_t i = 0; i < count; ++i)
        {
            const MachineLocation location{{i % racks}, {i}};
            cluster.set_disk(location, {0.001L / (reverse ? count - i : i + 1)});
            cluster.add_shard({{0}, {i}}, location);
        }
    }

    RepairSession start(const EncodedExtent &data, size_t target)
    {
        return RepairSession(data, {0}, {target}, cluster, availability, scheduler,
                             std::move(network), selection, disks);
    }

    MachineLocation locate(size_t id) const
    {
        return cluster.locate({{0}, {id}});
    }
};
