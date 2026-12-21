#pragma once

#include "cluster_topology.h"
#include <cstddef>
#include <random>
#include <set>

struct FailureProbability
{
    double machine = 0;
    double rack = 0;
};

struct FailureCount
{
    std::size_t machines = 0;
    std::size_t racks = 0;
};

// All components start online. Copies share the immutable topology and
// keep independent outages. The topology must outlive all copies.
class Availability
{
public:
    explicit Availability(const ClusterTopology &topology) : topology_(&topology) {}
    Availability(const ClusterTopology &&) = delete;

    const ClusterTopology &topology() const noexcept { return *topology_; }
    bool available(RackId rack) const;
    bool available(MachineLocation machine) const;

    void fail_machine(MachineLocation machine);
    void restore_machine(MachineLocation machine);
    void fail_rack(RackId rack);
    // Restoring a rack preserves independent machine outages.
    void restore_rack(RackId rack);

    // Both models add outages. Copy the baseline before each independent
    // trial and reuse the generator to advance the random sequence.
    // Draw for every rack and machine, including those already offline.
    void sample_failures(FailureProbability model, std::mt19937_64 &generator);

    // Choose distinct online racks first, then online machines outside them.
    // An infeasible draw throws invalid_argument without changing outages.
    // The generator may have advanced while selecting racks.
    void sample_failures(FailureCount model, std::mt19937_64 &generator);

private:
    void validate_machine(MachineLocation machine) const;

    const ClusterTopology *topology_;
    std::set<RackId> failed_racks_;
    std::set<MachineLocation> failed_machines_;
};
