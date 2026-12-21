#pragma once
#include "availability.h"
#include "cluster.h"
#include <cstdint>
#include <random>
#include <utility>

class StorageConditions
{
    const Cluster &cluster_;
    Availability availability_;
    mutable std::mt19937_64 disk_read_generator;

public:
    // The cluster must outlive these conditions and their copies.
    explicit StorageConditions(const Cluster &cluster, std::uint64_t disk_read_seed = 47)
        : cluster_(cluster), availability_(cluster.topology()), disk_read_generator(disk_read_seed) {}

    StorageConditions(const Cluster &&, std::uint64_t = 47) = delete;

    const ClusterTopology &topology() const noexcept { return cluster_.topology(); }

    // Only replace or modify outages between sessions.
    void set_availability(Availability availability)
    {
        if (&availability.topology() != &topology())
            throw std::invalid_argument("Availability belongs to another topology");
        availability_ = std::move(availability);
    }

    void change_machine_status(MachineLocation location, bool alive)
    {
        if (alive) availability_.restore_machine(location);
        else availability_.fail_machine(location);
    }

    void change_rack_status(RackId rack, bool alive)
    {
        if (alive) availability_.restore_rack(rack);
        else availability_.fail_rack(rack);
    }

    // Samples a disk duration without changing machine configuration. Calls
    // through the same object must not overlap, including with copying it.
    // Copies preserve the RNG state; replay requires the same sampling order
    // and standard-library implementation. Availability is checked by callers.
    // Throws out_of_range for an unknown machine, even for an empty read.
    sim_time::Microseconds get_disk_read_delay(
        MachineLocation location, size_t bytes) const
    {
        return ::get_disk_read_delay(cluster_.disk(location), bytes, disk_read_generator);
    }

    MachineLocation get_shard_location(ShardAddress shard_index) const { return cluster_.locate(shard_index); }
    bool get_rack_status(RackId rack) const { return availability_.available(rack); }
    bool get_machine_status(MachineLocation machine) const { return availability_.available(machine); }
};
