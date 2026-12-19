#pragma once

#include "src/codes/erasure_code.h"

class RepairStrategy
{
public:
    virtual ~RepairStrategy() = default;

    // Reconstruct the target into the session's zeroed output and wait for
    // the final computation. Session teardown cancels outstanding requests.
    // Strategies borrow the code used to encode the extent.
    [[nodiscard]] virtual decode_status repair(const RepairSession &session) const = 0;
};
