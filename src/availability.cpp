#include "availability.h"
#include <algorithm>
#include <cmath>
#include <iterator>
#include <stdexcept>
#include <vector>

void Availability::validate_machine(MachineLocation machine) const
{
    if (!topology().racks().at(machine.rack_id).contains(machine.machine_id))
        throw std::out_of_range("Unknown machine");
}

bool Availability::available(RackId rack) const
{
    topology().racks().at(rack);
    return !failed_racks_.contains(rack);
}

bool Availability::available(MachineLocation machine) const
{
    validate_machine(machine);
    return !failed_racks_.contains(machine.rack_id) && !failed_machines_.contains(machine);
}

void Availability::fail_machine(MachineLocation machine)
{
    validate_machine(machine);
    failed_machines_.insert(machine);
}

void Availability::restore_machine(MachineLocation machine)
{
    validate_machine(machine);
    failed_machines_.erase(machine);
}

void Availability::fail_rack(RackId rack)
{
    topology().racks().at(rack);
    failed_racks_.insert(rack);
}

void Availability::restore_rack(RackId rack)
{
    topology().racks().at(rack);
    failed_racks_.erase(rack);
}

void Availability::sample_failures(FailureProbability model, std::mt19937_64 &generator)
{
    for (double p : {model.machine, model.rack})
        if (!std::isfinite(p) || p < 0 || p > 1)
            throw std::invalid_argument("Failure probability must be between zero and one");

    std::bernoulli_distribution rack_failed(model.rack), machine_failed(model.machine);
    for (const auto &[rack, nodes] : topology().racks())
    {
        if (rack_failed(generator))
            failed_racks_.insert(rack);
        for (auto node : nodes)
            if (machine_failed(generator))
                failed_machines_.insert({rack, node});
    }
}

void Availability::sample_failures(FailureCount model, std::mt19937_64 &generator)
{
    std::vector<RackId> racks;
    for (const auto &[rack, nodes] : topology().racks())
        if (!failed_racks_.contains(rack))
            racks.push_back(rack);
    if (model.racks > racks.size())
        throw std::invalid_argument("Too few online racks");

    auto selected = failed_racks_;
    std::sample(racks.begin(), racks.end(), std::inserter(selected, selected.end()),
                model.racks, generator);

    std::vector<MachineLocation> machines;
    for (auto rack : racks)
        if (!selected.contains(rack))
            for (auto node : topology().racks().at(rack))
                if (!failed_machines_.contains({rack, node}))
                    machines.push_back({rack, node});
    if (model.machines > machines.size())
        throw std::invalid_argument("Too few online machines after rack selection");

    std::sample(machines.begin(), machines.end(), std::inserter(failed_machines_, failed_machines_.end()),
                model.machines, generator);
    failed_racks_.swap(selected);
}
