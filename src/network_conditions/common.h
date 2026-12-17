#pragma once
#include <compare>
#include <cmath>
#include <cstdint>
#include <stdexcept>

struct FlowId
{
    uint64_t value;
    auto operator<=>(const FlowId &) const = default;
};

struct LinkCapacity
{
    // Decimal kilobits/microsecond. Each direction has independent capacity.
    long double outgoing_capacity = 1.0;
    long double incoming_capacity = 1.0;

    void validate() const
    {
        if (!std::isfinite(outgoing_capacity) || !std::isfinite(incoming_capacity) ||
            outgoing_capacity <= 0 || incoming_capacity <= 0)
            throw std::invalid_argument("Link capacities must be finite and positive");
    };
};
