#include "cluster.h"
#include <utility>

Cluster::Cluster(ClusterTopology topology, DiskProfile default_disk)
    : topology_(std::move(topology))
{
    validate_disk_read_profile(default_disk);
    for (const auto &[rack, nodes] : topology_.racks())
        for (auto node : nodes)
            disks_.emplace(MachineLocation{rack, node}, default_disk);
}

void Cluster::set_disk(MachineLocation location, DiskProfile profile)
{
    validate_disk_read_profile(profile);
    disks_.at(location) = profile;
}

void Cluster::add_shard(ShardAddress address, MachineLocation destination)
{
    disks_.at(destination);
    locations_.insert_or_assign(address, destination);
}

void Cluster::move_shard(ShardAddress address, MachineLocation destination)
{
    disks_.at(destination);
    locations_.at(address) = destination;
}
