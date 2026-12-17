#pragma once

#include "network_conditions/network_conditions.h"
#include <compare>
#include <cstddef>

class DeliveryScheduler;

// A scheduled action. Derived event types carry their own data and implement
// their behavior here; the scheduler determines when to execute them.
class Event
{
public:
    struct EventId
    {
        size_t id;
        auto operator<=>(const EventId &) const = default;
    };

    // These keys must stay fixed while the event is in the priority queue.
    const NetworkConditions::TimePoint time;
    const EventId id;

    Event(NetworkConditions::TimePoint time, EventId id) : time(time), id(id) {}
    virtual ~Event() = default;
    virtual void execute(DeliveryScheduler &scheduler) = 0;
};
