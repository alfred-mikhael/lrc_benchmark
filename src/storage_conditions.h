#pragma once
#include "cluster_topology.h"
#include <map>
#include <cstddef>
#include <cmath>
#include <stdexcept>
#include <functional>
#include <utility>
#include <vector>
#include <unordered_map>
#include <cstdint>
#include <random>
#include "time.h"

struct machine_info
{
    bool alive;
    // Arithmetic throughput mean in decimal kB/us (1 kB = 1,000 bytes) and
    // variance in (kB/us)^2. Both zero disables simulated disk reading.
    long double disk_read_mean = 0.0;
    long double disk_read_var = 0.0;
};

inline void validate_disk_read_profile(const machine_info &machine)
{
    const long double mean = machine.disk_read_mean, variance = machine.disk_read_var;
    if (!std::isfinite(mean) || !std::isfinite(variance) || mean < 0 || variance < 0 ||
        (mean == 0 && variance != 0))
        throw std::invalid_argument("Disk throughput requires a positive mean and nonnegative variance, or both zero");
}

// Sample the time to read bytes, in microseconds. Availability is the caller's
// responsibility. Disabled disks, empty reads, and constant speeds do not
// consume random samples. Invalid profiles throw even for an empty read.
inline sim_time::Microseconds get_disk_read_delay(
    const machine_info &machine, size_t bytes, std::mt19937_64 &generator)
{
    validate_disk_read_profile(machine);
    if (machine.disk_read_mean == 0 || bytes == 0)
        return sim_time::Microseconds::zero();
    long double speed = machine.disk_read_mean;
    if (machine.disk_read_var > 0)
    {
        // Compute log(1 + variance / mean^2) without overflowing the ratio.
        const long double log_ratio = std::log(machine.disk_read_var) - 2 * std::log(speed);
        const long double sigma_squared = log_ratio > 0
            ? log_ratio + std::log1p(std::exp(-log_ratio))
            : std::log1p(std::exp(log_ratio));
        if (sigma_squared > 0)
        {
            std::lognormal_distribution<long double> distribution(
                std::log(speed) - sigma_squared / 2, std::sqrt(sigma_squared));
            speed = distribution(generator);
        }
    }
    if (!std::isfinite(speed) || speed <= 0)
        throw std::overflow_error("Sampled disk throughput is not representable");
    const long double delay = (static_cast<long double>(bytes) / 1000.0) / speed;
    if (!std::isfinite(delay) || delay <= 0)
        throw std::overflow_error("Disk read delay is not representable");
    return sim_time::Microseconds{delay};
}

struct rack_info
{
    bool alive;
    std::map<MachineId, machine_info> nodes;
};

class StorageConditions
{
    const ClusterTopology &topology_;
    std::map<RackId, rack_info> cluster_info;
    std::mt19937_64 availability_generator;
    mutable std::mt19937_64 disk_read_generator;
    // Maps (extent number, shard number) to a rack and node.
    std::unordered_map<ShardAddress, MachineLocation, ShardAddressHash> shard_locations;

    const machine_info &get_machine_info(MachineLocation location) const
    {
        return cluster_info.at(location.rack_id).nodes.at(location.machine_id);
    }

public:
    using Locations = std::unordered_map<ShardAddress, MachineLocation, ShardAddressHash>;

    // The layout must outlive these conditions and all copies. All racks
    // start online. Use set_machine_info for per-machine overrides.
    explicit StorageConditions(const ClusterTopology &topology, Locations locations = {},
                               std::uint64_t availability_seed = 42,
                               std::uint64_t disk_read_seed = 47,
                               machine_info defaults = {true})
        : topology_(topology), availability_generator(availability_seed),
          disk_read_generator(disk_read_seed), shard_locations(std::move(locations))
    {
        validate_disk_read_profile(defaults);
        for (const auto &[id, nodes] : topology_.racks())
        {
            auto &rack = cluster_info[id];
            rack.alive = true;
            for (auto node : nodes)
                rack.nodes.emplace(node, defaults);
        }
        for (const auto &[shard, location] : shard_locations)
            get_machine_info(location);
    }

    StorageConditions(const ClusterTopology &&, Locations = {}, std::uint64_t = 42,
                      std::uint64_t = 47, machine_info = {true}) = delete;

    const ClusterTopology &topology() const noexcept { return topology_; }

    void set_machine_info(MachineLocation location, const machine_info &machine)
    {
        validate_disk_read_profile(machine);
        cluster_info.at(location.rack_id).nodes.at(location.machine_id) = machine;
    }

    // Adds or updates a shard location. Requires an existing rack and node.
    void add_shard(ShardAddress shard_index, MachineLocation location)
    {
        get_machine_info(location);
        shard_locations.insert_or_assign(shard_index, location);
    }

    // Changes availability only. Mutations must not overlap reads or repairs.
    void change_machine_status(MachineLocation location, bool alive)
    {
        cluster_info.at(location.rack_id).nodes.at(location.machine_id).alive = alive;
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
                machine.alive = !node_failed(availability_generator);
        }
    }

    // Updates an existing shard's location; does not simulate a data transfer.
    // Throws out_of_range for a missing shard or destination machine, without
    // changing the mapping. Mutations must not overlap reads or repairs.
    void move_shard(ShardAddress shard_index, MachineLocation location)
    {
        get_machine_info(location);
        shard_locations.at(shard_index) = location;
    }

    // Samples a disk duration without changing machine configuration. Calls
    // through the same object must not overlap, including with copying it.
    // Copies preserve the RNG state; replay requires the same sampling order
    // and standard-library implementation. Availability is checked by callers.
    // Throws out_of_range for an unknown machine, even for an empty read.
    sim_time::Microseconds get_disk_read_delay(
        MachineLocation location, size_t bytes) const
    {
        return ::get_disk_read_delay(get_machine_info(location), bytes, disk_read_generator);
    }

    MachineLocation get_shard_location(ShardAddress shard_index) const { return shard_locations.at(shard_index); }
    bool get_rack_status(RackId rack_id) const { return cluster_info.at(rack_id).alive; }
    bool get_machine_status(MachineLocation location) const
    {
        // Validate the node even when its rack is offline.
        const auto &machine = get_machine_info(location);
        return get_rack_status(location.rack_id) && machine.alive;
    }
    // Read-only views of storage state and shard placement.
    // Availability remains queried through get_machine_status (rack masking).
    // Do not retain iterators across mutations or access concurrently with them.
    const std::map<RackId, rack_info> &get_racks() const { return cluster_info; }
    const std::unordered_map<ShardAddress, MachineLocation, ShardAddressHash> &get_shard_locations() const
    {
        return shard_locations;
    }
};
