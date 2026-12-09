#pragma once

#include "identifiers.h"
#include <algorithm>
#include <cstdint>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

// Policies receive a nonempty, sorted list of distinct eligible machines.
// Return one of those machines. Calls are serial and occur on the read thread.
class MachineSelectionPolicy
{
public:
    virtual ~MachineSelectionPolicy() = default;
    virtual MachineLocation select(std::span<const MachineLocation> candidates) = 0;
};

// Owns a selection-only RNG. Keep this object across reads to advance its stream;
// use a separate instance/seed from background-load and availability sampling.
class UniformMachineSelection : public MachineSelectionPolicy
{
public:
    explicit UniformMachineSelection(uint64_t seed) : generator_(seed) {}

    MachineLocation select(std::span<const MachineLocation> candidates) override
    {
        if (candidates.empty()) throw std::runtime_error("No eligible machine");
        std::uniform_int_distribution<size_t> index(0, candidates.size() - 1);
        return candidates[index(generator_)];
    }

private:
    std::mt19937_64 generator_;
};

// Normalize candidates before invoking any policy, so machines holding several
// shards do not receive extra weight. Reject an invalid policy result before
// scheduling work.
inline MachineLocation select_machine(std::vector<MachineLocation> candidates,
                                      MachineSelectionPolicy &policy)
{
    std::ranges::sort(candidates);
    candidates.erase(std::unique(candidates.begin(), candidates.end()), candidates.end());
    if (candidates.empty()) throw std::runtime_error("No eligible machine");
    const auto selected = policy.select(candidates);
    if (!std::ranges::binary_search(candidates, selected))
        throw std::invalid_argument("Selection policy returned an ineligible machine");
    return selected;
}
