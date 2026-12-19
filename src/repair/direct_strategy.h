#pragma once

#include "src/repair/repair_strategy.h"

// Read helpers directly and decode at the reconstruction machine.
class DirectStrategy final : public RepairStrategy
{
public:
    explicit DirectStrategy(const ErasureCode &code) : code(code) {}

    [[nodiscard]] decode_status repair(const RepairSession &session) const override;

private:
    const ErasureCode &code;
};
