#pragma once

#include "src/codes/linear_code.h"
#include "repair_strategy.h"

// Combine helper contributions within each rack before transferring them.
class RackAggregationStrategy final : public RepairStrategy
{
public:
    explicit RackAggregationStrategy(const LinearCode &code) : code(code) {}

    // Minimize the number of racks, preferring lower rack IDs on ties.
    [[nodiscard]] std::vector<ShardId> select_helpers(const RepairSession &session) const;

    [[nodiscard]] decode_status repair(const RepairSession &session) const override;

private:
    const LinearCode &code;
};
