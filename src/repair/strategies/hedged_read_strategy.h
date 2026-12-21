#pragma once

#include "repair_strategy.h"

// Request spare helpers so slow responses need not delay reconstruction.
class HedgedReadStrategy final : public RepairStrategy
{
public:
    // Issue spare requests immediately. Zero disables hedging.
    explicit HedgedReadStrategy(const ErasureCode &code, size_t extra_reads = 1)
        : code_(code), extra_reads(extra_reads) {}
    HedgedReadStrategy(const ErasureCode &&, size_t = 1) = delete;

    [[nodiscard]] const ErasureCode &code() const override { return code_; }

    [[nodiscard]] decode_status repair(const RepairSession &session) const override;

    // Take one healthy helper per rack per round, including spare requests.
    [[nodiscard]] std::vector<ShardId> select_helpers(const RepairSession &session) const;

private:
    const ErasureCode &code_;
    const size_t extra_reads;
};
