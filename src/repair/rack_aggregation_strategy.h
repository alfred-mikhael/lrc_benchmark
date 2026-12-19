#pragma once

#include "src/codes/linear_code.h"
#include "src/repair/repair_strategy.h"

// Combine helper contributions within each rack before transferring them.
class RackAggregationStrategy final : public RepairStrategy
{
public:
    explicit RackAggregationStrategy(const LinearCode &code) : code(code) {}

    [[nodiscard]] decode_status repair(const RepairSession &session) const override;

private:
    const LinearCode &code;
};
