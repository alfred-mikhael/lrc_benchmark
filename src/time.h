#pragma once

#include <chrono>
#include <cmath>
#include <stdexcept>

namespace sim_time
{
using Clock = std::chrono::steady_clock;
using TimePoint = Clock::time_point;
using Duration = Clock::duration;
using Microseconds = std::chrono::duration<long double, std::micro>;

// A positive delay must never complete early. Keep the network model's
// extra precision until rounding to whole simulation ticks.
inline Duration from_microseconds(long double us)
{
    if (!std::isfinite(us) || us < 0)
        throw std::invalid_argument("Expected a finite, nonnegative delay");
    using Ticks = std::chrono::duration<long double, Clock::period>;
    const auto ticks = std::ceil(Ticks(Microseconds{us}).count());
    if (ticks > static_cast<long double>(Duration::max().count()))
        throw std::overflow_error("Delay exceeds the clock range");
    return Duration{static_cast<Duration::rep>(ticks)};
}

inline long double to_microseconds(Duration duration)
{
    return Microseconds(duration).count();
}

inline TimePoint after(TimePoint start, Duration delay)
{
    if (delay < Duration::zero())
        throw std::invalid_argument("Expected a nonnegative delay");
    if (start > TimePoint::max() - delay)
        throw std::overflow_error("Completion exceeds the clock range");
    return start + delay;
}

inline TimePoint after_microseconds(TimePoint start, long double us)
{
    return after(start, from_microseconds(us));
}
}
