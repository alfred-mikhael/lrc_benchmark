#pragma once

#include "src/codes/erasure_code.h"

class RepairSession;

// A reusable repair algorithm. Per-read state belongs to the session or the call.
class RepairStrategy
{
public:
    virtual ~RepairStrategy() = default;

    // The caller keeps the code alive for the lifetime of the strategy.
    [[nodiscard]] virtual const ErasureCode &code() const = 0;

    // Reconstruct the target into the session's zeroed output and wait for
    // the final computation. Session teardown cancels outstanding requests.
    [[nodiscard]] virtual decode_status repair(const RepairSession &session) const = 0;
};
