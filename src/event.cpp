#include "event.h"
#include "operation.h"
#include "simulation.h"
#include <utility>

void dispatch_ready(Simulation &simulation, const std::shared_ptr<Operation> &operation)
{
    if (operation->phase() == Operation::Phase::ready_to_compute)
        simulation.schedule_event<ComputationEvent>(simulation.now(), operation);
    else if (operation->phase() == Operation::Phase::ready_to_publish)
        operation->complete();
}

DiskReadEvent::DiskReadEvent(sim_time::TimePoint time, EventId id,
                             std::shared_ptr<Operation> operation, size_t helper_index)
    : OperationEvent(time, id, operation), helper_index_(helper_index)
{
}

void DiskReadEvent::execute(Simulation &simulation)
{
    auto op = operation_.lock();
    if (!op)
        return;
    const auto &request = op->request;
    const auto destination = request.aggregation.value_or(*request.reconstruction);
    try
    {
        auto flow = simulation.initiate_transfer(request.sources.at(helper_index_), destination,
                                                request.shard_size, [op](Simulation &engine) {
            op->input_received();
            dispatch_ready(engine, op);
        });
        op->track_transfer(flow);
    }
    catch (...)
    {
        op->fail(std::current_exception());
    }
}

ComputationEvent::ComputationEvent(sim_time::TimePoint time, EventId id,
                                   std::shared_ptr<Operation> operation)
    : OperationEvent(time, id, operation)
{
}

void ComputationEvent::execute(Simulation &simulation)
{
    auto op = operation_.lock();
    if (!op) return;
    op->begin_computation();
    const auto &request = op->request;
    const auto inputs = request.views(request.inputs);
    const auto outputs = request.views(request.outputs);
    bool success = false;
    std::exception_ptr error;
    const auto start = sim_time::Clock::now();
    try
    {
        success = request.compute(inputs, outputs);
    }
    catch (...)
    {
        error = std::current_exception();
    }
    const auto duration = op->fixed_duration.value_or(sim_time::Clock::now() - start);
    if (op->phase() == Operation::Phase::cancelled)
        return;
    op->await_completion();
    try
    {
        simulation.schedule_event<ComputationCompletionEvent>(
            sim_time::after(simulation.now(), duration), op, success, error);
    }
    catch (const std::overflow_error &)
    {
        op->fail(std::current_exception());
    }
}

ComputationCompletionEvent::ComputationCompletionEvent(sim_time::TimePoint time, EventId id,
                                                       std::shared_ptr<Operation> operation,
                                                       bool success, std::exception_ptr error)
    : OperationEvent(time, id, operation), success_(success), error_(std::move(error))
{
}

void ComputationCompletionEvent::execute(Simulation &simulation)
{
    auto op = operation_.lock();
    if (!op) return;
    if (!success_)
        return op->fail(error_);
    const auto &request = op->request;
    if (!request.aggregation)
        return op->complete();

    op->await_output();
    try
    {
        auto flow = simulation.initiate_transfer(*request.aggregation, *request.reconstruction,
            request.outputs.size() * request.shard_size, [op](Simulation &) { op->complete(); });
        op->track_transfer(flow);
    }
    catch (...)
    {
        op->fail(std::current_exception());
    }
}
