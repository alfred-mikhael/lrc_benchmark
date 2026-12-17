#pragma once

#include "event.h"
#include <concepts>
#include <limits>
#include <memory>
#include <queue>
#include <stdexcept>
#include <utility>
#include <vector>

// Single-threaded simulation state. Events can schedule more work at the
// current time, after any events already scheduled for that timestamp.
class Simulation
{
public:
    using TimePoint = NetworkConditions::TimePoint;

    Simulation() = default;
    Simulation(const Simulation &) = delete;
    Simulation &operator=(const Simulation &) = delete;

    TimePoint now() const noexcept { return now_; }

    // Construct EventType(time, id, args...) without executing it.
    template <std::derived_from<Event> EventType, typename... Args>
    void schedule_event(TimePoint time, Args &&...args)
    {
        if (time < now_)
            throw std::invalid_argument("Cannot schedule an event in the past");
        if (next_event_id_ == std::numeric_limits<size_t>::max())
            throw std::overflow_error("Event IDs exhausted");
        events_.push(std::make_shared<EventType>(time, Event::EventId{next_event_id_},
                                                 std::forward<Args>(args)...));
        ++next_event_id_;
    }

    // Execute one event at its timestamp. An empty queue leaves time unchanged
    // and returns false. The caller can still submit more work.
    bool process_next_event();

    // Discard pending events and restart the clock without reusing event IDs.
    void reset();

private:
    using EventPtr = std::shared_ptr<Event>;
    std::priority_queue<EventPtr, std::vector<EventPtr>, Event::Later> events_;
    TimePoint now_{};
    size_t next_event_id_ = 0;
};
