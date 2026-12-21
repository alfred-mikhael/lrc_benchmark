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
    const Cluster &cluster;
    Availability availability;
    std::mt19937_64 disks{47};
    UniformMachineSelection selection{42};

    PlacedExtent(Cluster &cluster, std::initializer_list<MachineLocation> locations,
                 size_t bytes = 1000, uint8_t value = 0)
        : data(ReplicaCode(1, locations.size()), bytes, [value](auto shard) {
              std::ranges::fill(shard, std::byte{value});
          }), cluster(cluster), availability(cluster.topology())
    {
        size_t id = 0;
        for (auto location : locations)
            cluster.add_shard({{0}, {id++}}, location);
    }

    RepairSession start(DeliveryScheduler &scheduler)
    {
        return RepairSession(data, {0}, {0}, cluster, availability, scheduler,
                             FluidNetworkModel(cluster.topology()), selection, disks);
    }
};

// Bypass session topology validation to exercise scheduler transfer failures.
inline detail::ResolvedRequest resolved_read(MachineLocation destination,
                                             std::vector<MachineLocation> sources)
{
    std::vector<ShardId> ids;
    for (size_t i = 0; i < sources.size(); ++i)
        ids.push_back({i});
    detail::ResolvedRequest request{.parameters = RequestParameters::direct_batch(std::move(ids)),
                                    .sources = std::move(sources),
                                    .reconstruction = destination,
                                    .shard_size = 1};
    request.disk_delays.resize(request.sources.size());
    for (size_t i = 0; i < request.sources.size(); ++i)
        request.inputs.push_back(std::make_shared<uint8_t[]>(1));
    return request;
}
