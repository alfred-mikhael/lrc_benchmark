#pragma once

#include "src/codes/lrc/lrc.h"
#include "repair_strategy.h"

// Prefer a local repair and fall back to global repair when unavailable.
class LocalStrategy final : public RepairStrategy
{
public:
    explicit LocalStrategy(const LRC &code) : code_(code) {}
    LocalStrategy(const LRC &&) = delete;

    [[nodiscard]] const LRC &code() const override { return code_; }

    [[nodiscard]] decode_status repair(const RepairSession &session) const override;

private:
    const LRC &code_;
};
