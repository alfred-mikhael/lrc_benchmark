#pragma once
#include "common.h"
#include <random>
#include <vector>

struct LinkReservation
{
    // Fractions of each direction reserved for background traffic, in [0, 1).
    double incoming;
    double outgoing;
};

class BackgroundLoad
{
public:
    // Equal bounds give constant load; [0, 0] disables background traffic.
    explicit BackgroundLoad(double min_blocked = 0.0, double max_blocked = 0.5,
                            uint64_t seed = 0);
    std::vector<LinkReservation> sample_loads(const std::vector<LinkCapacity> &links);

private:
    std::mt19937_64 generator_;
    std::uniform_real_distribution<double> distribution_;
};
