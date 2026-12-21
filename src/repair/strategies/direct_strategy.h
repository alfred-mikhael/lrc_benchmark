#pragma once

#include "repair_strategy.h"

// Read helpers directly and decode at the reconstruction machine.
class DirectStrategy final : public RepairStrategy
{
public:
    explicit DirectStrategy(const ErasureCode &code) : code_(code) {}
    DirectStrategy(const ErasureCode &&) = delete;

    [[nodiscard]] const ErasureCode &code() const override { return code_; }

    [[nodiscard]] decode_status repair(const RepairSession &session) const override;

    // Read every helper in a caller-selected repair group.
    [[nodiscard]] decode_status repair(const RepairSession &session,
                                       std::span<const ShardId> helpers) const;

private:
    const ErasureCode &code_;
};
