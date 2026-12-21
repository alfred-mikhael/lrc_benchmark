#pragma once

#include "time.h"
#include <cmath>
#include <cstddef>
#include <random>
#include <stdexcept>

struct DiskProfile
{
    // Arithmetic throughput mean in decimal kB/us (1 kB = 1,000 bytes) and
    // variance in (kB/us)^2. Both zero disables simulated disk reading.
    long double mean = 0.0;
    long double variance = 0.0;
};

inline void validate_disk_read_profile(const DiskProfile &profile)
{
    const long double mean = profile.mean, variance = profile.variance;
    if (!std::isfinite(mean) || !std::isfinite(variance) || mean < 0 || variance < 0 ||
        (mean == 0 && variance != 0))
        throw std::invalid_argument("Disk throughput requires a positive mean and nonnegative variance, or both zero");
}

// Sample the time to read bytes, in microseconds. Availability is the caller's
// responsibility. Disabled disks, empty reads, and constant speeds do not
// consume random samples. Invalid profiles throw even for an empty read.
inline sim_time::Microseconds get_disk_read_delay(
    const DiskProfile &profile, std::size_t bytes, std::mt19937_64 &generator)
{
    validate_disk_read_profile(profile);
    if (profile.mean == 0 || bytes == 0)
        return sim_time::Microseconds::zero();
    long double speed = profile.mean;
    if (profile.variance > 0)
    {
        // Compute log(1 + variance / mean^2) without overflowing the ratio.
        const long double log_ratio = std::log(profile.variance) - 2 * std::log(speed);
        const long double sigma_squared = log_ratio > 0
            ? log_ratio + std::log1p(std::exp(-log_ratio))
            : std::log1p(std::exp(log_ratio));
        if (sigma_squared > 0)
        {
            std::lognormal_distribution<long double> distribution(
                std::log(speed) - sigma_squared / 2, std::sqrt(sigma_squared));
            speed = distribution(generator);
        }
    }
    if (!std::isfinite(speed) || speed <= 0)
        throw std::overflow_error("Sampled disk throughput is not representable");
    const long double delay = (static_cast<long double>(bytes) / 1000.0) / speed;
    if (!std::isfinite(delay) || delay <= 0)
        throw std::overflow_error("Disk read delay is not representable");
    return sim_time::Microseconds{delay};
}
