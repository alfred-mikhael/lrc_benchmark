#pragma once

#include "src/repair/repair_strategy.h"

// Request spare helpers so slow responses need not delay reconstruction.
class HedgedReadStrategy final : public RepairStrategy
{
public:
    explicit HedgedReadStrategy(const ErasureCode &code) : code(code) {}

    [[nodiscard]] decode_status repair(const RepairSession &session) const override;

private:
    const ErasureCode &code;
};
