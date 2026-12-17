#pragma once

#include "time.h"
#include <compare>
#include <cstddef>
#include <exception>
#include <memory>
#include <tuple>

class Simulation;
struct Operation;

// A scheduled action. Derived event types carry their own data and implement
// their behavior here. Simulation advances the clock before execution.
class Event
{
public:
    struct EventId
    {
        size_t id;
        auto operator<=>(const EventId &) const = default;
    };

    // A priority queue with this comparator yields the earliest event first.
    struct Later
    {
        bool operator()(const std::shared_ptr<Event> &left, const std::shared_ptr<Event> &right) const
        {
            return std::tie(left->time, left->id) > std::tie(right->time, right->id);
        }
    };

    // These keys must stay fixed while the event is in the priority queue.
    const sim_time::TimePoint time;
    const EventId id;

    Event(sim_time::TimePoint time, EventId id) : time(time), id(id) {}
    virtual ~Event() = default;
    virtual bool cancelled() const noexcept { return false; }
    virtual void execute(Simulation &simulation) = 0;
};

// The active operation table owns the work. Obsolete queue entries can be
// discarded lazily without retaining the request buffers until their deadline.
class OperationEvent : public Event
{
public:
    bool cancelled() const noexcept override { return operation_.expired(); }

protected:
    OperationEvent(sim_time::TimePoint time, EventId id, const std::shared_ptr<Operation> &operation)
        : Event(time, id), operation_(operation) {}
    std::weak_ptr<Operation> operation_;
};

// Called after acceptance and after an input arrives. Only ready phases act.
void dispatch_ready(Simulation &simulation, const std::shared_ptr<Operation> &operation);

// A completed disk read makes one input available for transfer. helper_index
// is the position in the request's shard_ids, inputs and source locations.
class DiskReadEvent final : public OperationEvent
{
public:
    DiskReadEvent(sim_time::TimePoint time, EventId id,
                  std::shared_ptr<Operation> operation, size_t helper_index);
    void execute(Simulation &simulation) override;

private:
    size_t helper_index_;
};

// The callback runs at a fixed simulated time. It must not call network_wait()
// or drive the event loop recursively. Completion is scheduled after it returns.
class ComputationEvent final : public OperationEvent
{
public:
    ComputationEvent(sim_time::TimePoint time, EventId id, std::shared_ptr<Operation> operation);
    void execute(Simulation &simulation) override;
};

class ComputationCompletionEvent final : public OperationEvent
{
public:
    ComputationCompletionEvent(sim_time::TimePoint time, EventId id,
                               std::shared_ptr<Operation> operation, bool success, std::exception_ptr error);
    void execute(Simulation &simulation) override;

private:
    bool success_;
    std::exception_ptr error_;
};
