#pragma once
#include <stdint.h>

struct FlowId
{
    uint64_t value;
};

struct LinkCapacity
{
    double outgoing_capacity;
    double incoming_capacity;
};
