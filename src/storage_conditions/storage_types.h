#pragma once

#include <cstddef>
#include <map>

struct machine_info
{
    bool alive;
};

struct rack_info
{
    bool alive;
    size_t rack_id;
    double base_latency_us;
    // Shared rack-wide bandwidths in decimal kB/us (1 kB = 1000 bytes).
    double link_speed; // Inter-rack output transfer.
    double internal_link_speed;
    std::map<size_t, machine_info> nodes;
};

// Machine IDs are local to their rack. Neither ID needs to be contiguous.
struct shard_location
{
    size_t rack_id;
    size_t machine_id;

    bool operator==(const shard_location &) const = default;
};
