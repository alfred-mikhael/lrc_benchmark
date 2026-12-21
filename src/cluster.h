#pragma once

#include "cluster_topology.h"
#include "disk.h"
#include <map>
#include <unordered_map>

// Configure placement and disks between sessions. Keep the cluster at a
// stable address while storage or network models borrow its topology.
class Cluster
{
public:
    using Locations = std::unordered_map<ShardAddress, MachineLocation, ShardAddressHash>;

    explicit Cluster(ClusterTopology topology, DiskProfile default_disk = {});

    const ClusterTopology &topology() const & noexcept { return topology_; }
    const ClusterTopology &topology() const && = delete;
    DiskProfile disk(MachineLocation location) const { return disks_.at(location); }
    void set_disk(MachineLocation location, DiskProfile profile);

    MachineLocation locate(ShardAddress address) const { return locations_.at(address); }
    const Locations &get_shard_locations() const & noexcept { return locations_; }

    // Add or replace a mapping. Both methods reject unknown destinations.
    void add_shard(ShardAddress address, MachineLocation destination);
    // Require an existing shard. Changing placement simulates no transfer.
    void move_shard(ShardAddress address, MachineLocation destination);

private:
    ClusterTopology topology_;
    std::map<MachineLocation, DiskProfile> disks_;
    Locations locations_;
};
