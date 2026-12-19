#pragma once

#include "identifiers.h"
#include <initializer_list>
#include <map>
#include <set>
#include <stdexcept>

// Finish building the layout before constructing models. Keep it unchanged
// and alive for as long as any model (including a copy) borrows it.
class ClusterTopology
{
public:
    using Machines = std::set<MachineId>;

    ClusterTopology() = default;

    // Infer the occupied racks from a list of machine locations.
    ClusterTopology(std::initializer_list<MachineLocation> locations)
    {
        for (auto location : locations)
        {
            racks_.try_emplace(location.rack_id);
            add_machine(location);
        }
    }

    void add_rack(RackId id)
    {
        if (!racks_.try_emplace(id).second)
            throw std::invalid_argument("Duplicate rack");
    }

    void add_machine(MachineLocation location)
    {
        if (!racks_.at(location.rack_id).insert(location.machine_id).second)
            throw std::invalid_argument("Duplicate machine in rack");
    }

    // Ordered by rack ID, then local machine ID, including offline machines.
    const auto &racks() const noexcept { return racks_; }

private:
    std::map<RackId, Machines> racks_;
};
