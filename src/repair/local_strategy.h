#pragma once

#include "src/codes/lrc/lrc.h"
#include "src/repair/repair_strategy.h"

// Prefer a local repair and fall back to global repair when unavailable.
class LocalStrategy final : public RepairStrategy
{
public:
    explicit LocalStrategy(const LRC &code) : code(code) {}

    [[nodiscard]] decode_status repair(const RepairSession &session) const override;

private:
    const LRC &code;
};
