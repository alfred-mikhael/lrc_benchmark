#pragma once

#include "repair_strategy.h"

// Request spare helpers so slow responses need not delay reconstruction.
class HedgedReadStrategy final : public RepairStrategy
{
public:
    // Issue spare requests immediately. Zero disables hedging.
    explicit HedgedReadStrategy(const ErasureCode &code, size_t extra_reads = 1)
        : code(code), extra_reads(extra_reads) {}

    [[nodiscard]] decode_status repair(const RepairSession &session) const override;

    // Take one healthy helper per rack per round, including spare requests.
    [[nodiscard]] std::vector<ShardId> select_helpers(const RepairSession &session) const;

private:
    const ErasureCode &code;
    const size_t extra_reads;
};
