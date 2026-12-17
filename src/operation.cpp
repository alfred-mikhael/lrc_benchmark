#include "operation.h"
#include <stdexcept>
#include <utility>

Operation::Operation(OperationId id, RequestParameters request,
                     std::optional<sim_time::Duration> fixed_duration, CompletionCallback on_complete)
    : id(id), request(std::move(request)), fixed_duration(fixed_duration),
      inputs_pending_(this->request.sources.size()), on_complete_(std::move(on_complete))
{
    if (!inputs_pending_)
        phase_ = ready_phase();
}

Operation::Phase Operation::ready_phase() const noexcept
{
    return request.compute ? Phase::ready_to_compute : Phase::ready_to_publish;
}

void Operation::transition(Phase expected, Phase next)
{
    if (phase_ != expected)
        throw std::logic_error("Unexpected operation phase");
    phase_ = next;
}

void Operation::input_received()
{
    if (phase_ != Phase::waiting_for_inputs || !inputs_pending_)
        throw std::logic_error("No pending input");
    if (--inputs_pending_ == 0)
        phase_ = ready_phase();
}

void Operation::begin_computation()
{
    transition(Phase::ready_to_compute, Phase::computing);
}

void Operation::await_completion()
{
    transition(Phase::computing, Phase::awaiting_completion);
}

void Operation::await_output()
{
    if (!request.aggregation)
        throw std::logic_error("Only aggregated repairs transfer output");
    transition(Phase::awaiting_completion, Phase::waiting_for_output);
}

void Operation::complete()
{
    const auto expected = !request.compute ? Phase::ready_to_publish
                        : request.aggregation ? Phase::waiting_for_output : Phase::awaiting_completion;
    if (phase_ != expected)
        throw std::logic_error("Operation is not ready to complete");
    finish(Phase::succeeded);
}

void Operation::fail(std::exception_ptr error)
{
    finish(Phase::failed, error);
}

void Operation::cancel()
{
    finish(Phase::cancelled);
}

void Operation::finish(Phase terminal, std::exception_ptr error)
{
    if (phase_ == Phase::succeeded || phase_ == Phase::failed || phase_ == Phase::cancelled)
        throw std::logic_error("Operation already completed");
    phase_ = terminal;
    on_complete_(*this, error);
}
