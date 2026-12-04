#pragma once
#include "storage_types.h"
#include <cstddef>
#include <cmath>
#include <stdexcept>
#include <functional>
#include <utility>
#include <vector>
#include <unordered_map>
#include <cstdint>
#include <random>

struct shard_location_hash
{
    std::size_t operator()(const std::pair<std::size_t, std::size_t> &location) const noexcept
    {
        const auto extent_hash = std::hash<std::size_t>{}(location.first);
        const auto shard_hash = std::hash<std::size_t>{}(location.second);
        return extent_hash ^ (shard_hash + 0x9e3779b9U + (extent_hash << 6) + (extent_hash >> 2));
    }
};

class StorageConditions
{
    std::map<size_t, rack_info> cluster_info;
    std::mt19937_64 availability_generator;
    // Maps (extent number, shard number) to a rack and node.
    std::unordered_map<std::pair<size_t, size_t>, shard_location, shard_location_hash> shard_locations;

    static void validate_machine(const machine_info &machine)
    {
        if (!std::isfinite(machine.base_latency_us) || machine.base_latency_us < 0.0)
            throw std::invalid_argument("Machine latency must be finite and nonnegative");
    }

protected:
    const machine_info &get_machine_info(shard_location location) const
    {
        return cluster_info.at(location.rack_id).nodes.at(location.machine_id);
    }

    // Returns microseconds: node latency + inter-rack output + intra-rack input.
    // Both sizes are total bytes for the request; concurrent requests do not
    // reserve or share bandwidth with one another yet.
    double get_baseline_retrieval_delay(shard_location location, size_t input_data_size,
                                        size_t output_data_size) const
    {
        const auto &machine = get_machine_info(location);
        const auto &rack = cluster_info.at(location.rack_id);
        return machine.base_latency_us
            + static_cast<double>(output_data_size) / 1000.0 / rack.link_speed
            + static_cast<double>(input_data_size) / 1000.0 / rack.internal_link_speed;
    }

public:
    StorageConditions(
        std::vector<rack_info> racks,
        std::unordered_map<std::pair<size_t, size_t>, shard_location, shard_location_hash> locations,
        std::uint64_t availability_seed = 42)
        : availability_generator(availability_seed),
          shard_locations(std::move(locations))
    {
        for (auto &rack : racks)
            add_rack(std::move(rack));
        for (const auto &[shard, location] : shard_locations)
            get_machine_info(location);
    }

    virtual ~StorageConditions() = default;
    // IDs are explicit and stable. All mutations must not overlap reads/repairs.
    size_t add_rack(rack_info rack)
    {
        if (!std::isfinite(rack.link_speed) || rack.link_speed <= 0.0
            || !std::isfinite(rack.internal_link_speed) || rack.internal_link_speed <= 0.0)
            throw std::invalid_argument("Rack link speeds must be finite and positive");
        for (const auto &[id, machine] : rack.nodes)
            validate_machine(machine);
        const auto id = rack.rack_id;
        if (!cluster_info.emplace(id, std::move(rack)).second)
            throw std::invalid_argument("Rack ID already exists");
        return id;
    }

    shard_location add_machine(shard_location location, const machine_info &machine)
    {
        validate_machine(machine);
        auto &nodes = cluster_info.at(location.rack_id).nodes;
        if (!nodes.emplace(location.machine_id, machine).second)
            throw std::invalid_argument("Machine ID already exists in rack");
        return location;
    }

    // Adds or updates a shard location. Requires an existing rack and node.
    void add_shard(std::pair<size_t, size_t> shard_index, shard_location location)
    {
        get_machine_info(location);
        shard_locations.insert_or_assign(shard_index, location);
    }

    // Changes availability only. Mutations must not overlap reads or repairs.
    void change_machine_status(shard_location location, bool alive)
    {
        cluster_info.at(location.rack_id).nodes.at(location.machine_id).alive = alive;
    }

    // Rack outages do not overwrite individual node states.
    void change_rack_status(size_t rack_id, bool alive)
    {
        cluster_info.at(rack_id).alive = alive;
    }

    // Advance one discrete time step: online machines fail with probability p,
    // and offline machines recover with probability 1-p. Each machine is sampled
    // independently, in rack-ID then node-ID order, including in offline racks.
    // Call only between reads/repairs; locations and rack states are unchanged.
    void advance_availability(double p)
    {
        if (!std::isfinite(p) || p < 0.0 || p > 1.0)
            throw std::invalid_argument("Failure probability must be between zero and one");
        std::bernoulli_distribution failed(p);
        for (auto &[rack_id, rack] : cluster_info)
            for (auto &[machine_id, machine] : rack.nodes)
                machine.alive = !failed(availability_generator);
    }

    // Updates an existing shard's location; does not simulate a data transfer.
    // Throws out_of_range for a missing shard or destination machine, without
    // changing the mapping. Mutations must not overlap reads or repairs.
    void move_shard(std::pair<size_t, size_t> shard_index, shard_location location)
    {
        get_machine_info(location);
        shard_locations.at(shard_index) = location;
    }

    shard_location get_shard_location(std::pair<size_t, size_t> shard_index) const { return shard_locations.at(shard_index); }
    bool get_rack_status(size_t rack_id) const { return cluster_info.at(rack_id).alive; }
    bool get_machine_status(shard_location location) const
    {
        // Validate the node even when its rack is offline.
        const auto &machine = get_machine_info(location);
        return get_rack_status(location.rack_id) && machine.alive;
    }
    // Returns microseconds; input and output sizes are measured in bytes.
    virtual double get_retrieval_delay(shard_location location, size_t input_data_size,
                                       size_t output_data_size) const = 0;
};
