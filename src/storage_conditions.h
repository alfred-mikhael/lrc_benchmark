#pragma once
#include "cluster.h"
#include <cmath>
#include <cstdint>
#include <map>
#include <random>

class StorageConditions
{
    struct RackStatus
    {
        bool alive = true;
        std::map<MachineId, bool> nodes;
    };

    const Cluster &cluster_;
    std::map<RackId, RackStatus> cluster_info;
    std::mt19937_64 availability_generator;
    mutable std::mt19937_64 disk_read_generator;

public:
    // All components start online. The cluster must outlive these conditions
    // and their copies. Only change placement or disks between sessions.
    explicit StorageConditions(const Cluster &cluster, std::uint64_t availability_seed = 42,
                               std::uint64_t disk_read_seed = 47)
        : cluster_(cluster), availability_generator(availability_seed),
          disk_read_generator(disk_read_seed)
    {
        for (const auto &[id, nodes] : topology().racks())
        {
            auto &rack = cluster_info[id];
            for (auto node : nodes)
                rack.nodes.emplace(node, true);
        }
    }

    StorageConditions(const Cluster &&, std::uint64_t = 42, std::uint64_t = 47) = delete;

    const ClusterTopology &topology() const noexcept { return cluster_.topology(); }

    // Changes availability only. Mutations must not overlap reads or repairs.
    void change_machine_status(MachineLocation location, bool alive)
    {
        cluster_info.at(location.rack_id).nodes.at(location.machine_id) = alive;
    }

    // Rack outages do not overwrite individual node states.
    void change_rack_status(RackId rack_id, bool alive)
    {
        cluster_info.at(rack_id).alive = alive;
    }

    // Resample rack and node states independently at each discrete time step.
    // Traverse rack IDs in order, sampling each rack then its nodes in ID order.
    // Nodes are sampled even in offline racks; an outage only masks their states.
    // Call only between reads/repairs. Shard locations remain unchanged.
    void advance_availability(double node_failure_probability, double rack_failure_probability = 0.0)
    {
        for (double p : {node_failure_probability, rack_failure_probability})
            if (!std::isfinite(p) || p < 0.0 || p > 1.0)
                throw std::invalid_argument("Failure probability must be between zero and one");
        std::bernoulli_distribution node_failed(node_failure_probability);
        std::bernoulli_distribution rack_failed(rack_failure_probability);
        for (auto &[rack_id, rack] : cluster_info)
        {
            rack.alive = !rack_failed(availability_generator);
            for (auto &[machine_id, machine] : rack.nodes)
                machine = !node_failed(availability_generator);
        }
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
    bool get_rack_status(RackId rack_id) const { return cluster_info.at(rack_id).alive; }
    bool get_machine_status(MachineLocation location) const
    {
        // Validate the node even when its rack is offline.
        const bool alive = cluster_info.at(location.rack_id).nodes.at(location.machine_id);
        return get_rack_status(location.rack_id) && alive;
    }
};
