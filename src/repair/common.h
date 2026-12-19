#pragma once

#include "src/codes/linear_code.h"

namespace repair
{
    // Request all selected helpers directly and decode their responses.
    // Helpers must be distinct, available and exclude the session target.
    [[nodiscard]] decode_status direct(const ErasureCode &code,
                                       const RepairSession &session,
                                       std::span<const ShardId> helpers);

    // Compute one partial result per rack using the same full helper set,
    // then combine the results at reconstruction. Requires a recoverable set.
    [[nodiscard]] decode_status rack_aggregate(const LinearCode &code,
                                               const RepairSession &session,
                                               std::span<const ShardId> helpers);

    // Issue extra direct reads and finish once the received shards suffice
    // for decoding. The caller supplies all eligible helpers, including spares.
    [[nodiscard]] decode_status hedged_read(const ErasureCode &code,
                                            const RepairSession &session,
                                            std::span<const ShardId> candidates);
}
