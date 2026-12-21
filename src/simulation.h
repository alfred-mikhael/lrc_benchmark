#pragma once

#include "event.h"
#include "network_conditions/fluid_network_model.h"
#include <concepts>
#include <functional>
#include <map>
#include <limits>
#include <memory>
#include <optional>
#include <queue>
#include <stdexcept>
#include <utility>
#include <vector>

// Single-threaded simulation state. Events can schedule more work at the
// current time, after any events already scheduled for that timestamp.
class Simulation
{
public:
    using TimePoint = sim_time::TimePoint;

    Simulation() = default;
    Simulation(const Simulation &) = delete;
    Simulation &operator=(const Simulation &) = delete;

    TimePoint now() const noexcept { return now_; }
    long double cross_rack_bytes() const noexcept { return network_->cross_rack_bytes(); }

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

    // Start at now(). Even a local or empty transfer dispatches its handler
    // through process_next_event(), never inline during submission.
    using CompletionCallback = std::function<void(Simulation &)>;
    FlowId initiate_transfer(MachineLocation source, MachineLocation destination,
                           size_t bytes, CompletionCallback on_complete);

    bool cancel_transfer(FlowId id);
    // Drop queued events and transfers without advancing the clock.
    void cancel_pending();
    bool processing() const noexcept { return processing_; }

    // Dispatch one completion or queued event. Network completions win ties.
    // If no event is due by the inclusive deadline, advance to it and return
    // false. Without a deadline, an idle simulation stays at its current time.
    bool process_next_event(std::optional<TimePoint> deadline = std::nullopt);

    // Discard pending events and restart the clock without reusing event IDs.
    void reset(FluidNetworkModel network = {});

private:
    using EventPtr = std::shared_ptr<Event>;
    bool processing_ = false;
    bool dispatch_completion();
    std::optional<FluidNetworkModel> network_{std::in_place};
    std::map<FlowId, CompletionCallback> handlers_;
    std::priority_queue<EventPtr, std::vector<EventPtr>, Event::Later> events_;
    TimePoint now_{};
    size_t next_event_id_ = 0;
};
