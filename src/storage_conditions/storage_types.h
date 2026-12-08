#pragma once

#include <cstddef>
#include <map>
#include "src/identifiers.h"

struct machine_info
{
    bool alive;
};

struct rack_info
{
    bool alive;
    RackId rack_id;
    double base_latency_us;
    // Shared rack-wide bandwidths in decimal kB/us (1 kB = 1000 bytes).
    double link_speed; // Inter-rack output transfer.
    double internal_link_speed;
    std::map<MachineId, machine_info> nodes;
};
