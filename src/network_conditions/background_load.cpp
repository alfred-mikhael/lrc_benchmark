#include "background_load.h"
#include <cmath>
#include <stdexcept>

BackgroundLoad::BackgroundLoad(long double min_blocked, long double max_blocked, uint64_t seed)
    : generator_(seed)
{
    if (!std::isfinite(min_blocked) || !std::isfinite(max_blocked)
        || min_blocked < 0 || min_blocked > max_blocked || max_blocked >= 1)
        throw std::invalid_argument("Background bounds must satisfy 0 <= min <= max < 1");
    distribution_ = std::uniform_real_distribution<long double>(min_blocked, max_blocked);
}

std::vector<LinkReservation> BackgroundLoad::sample_loads(const std::vector<LinkCapacity> &links)
{
    for (const auto &link : links) link.validate();
    std::vector<LinkReservation> reservations;
    reservations.reserve(links.size());
    for (size_t i = 0; i < links.size(); ++i)
        reservations.push_back({distribution_(generator_), distribution_(generator_)});
    return reservations;
}
