#pragma once

#include "storage_conditions/storage_types.h"
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

using RepairComputation = std::function<void(
    std::span<const std::span<const uint8_t>> inputs,
    std::span<const std::span<uint8_t>> outputs)>;

struct RepairRequest
{
    size_t rack_id;
    // Distinct helpers from this rack, in callback input order; exclude target.
    std::vector<size_t> shard_ids;
    // Borrowed, nonempty, nonoverlapping views into the code's workspace.
    // The code owns storage and keeps it valid and unchanged after computation
    // until delivery is finalized, including after repair returns or throws.
    // Outstanding requests must use distinct buffers. Read only after arrival.
    std::vector<std::span<uint8_t>> outputs;
    // Invoked synchronously exactly once for an accepted request. Capture code-
    // specific coefficients here. Must fill outputs and finish all workers before
    // returning; must not retain input/output spans or resize their storage.
    RepairComputation compute;
};

// Call serially within repair only. False means unavailable, with no computation
// or delivery. Requests must satisfy the documented preconditions. Computation
// and scheduling errors propagate to the caller.
using ScheduleRackRequest = std::function<bool(const RepairRequest &)>;
using LocateShard = std::function<shard_location(size_t)>;
