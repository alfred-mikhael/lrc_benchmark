#include "operation.h"
#include <algorithm>
#include <limits>
#include <set>
#include <stdexcept>
#include <utility>

Operation::Operation(OperationId id, RequestParameters request,
                     std::optional<sim_time::Duration> fixed_duration, CompletionCallback on_complete)
    : id(id), request(std::move(request)), fixed_duration(fixed_duration),
      inputs_pending_(this->request.sources.size()), on_complete_(std::move(on_complete))
{
    validate_request();
    if (!inputs_pending_)
        phase_ = ready_phase();
}

void Operation::validate_request() const
{
    const auto &sources = request.sources;
    const auto &aggregation = request.aggregation;
    const auto input_count = request.inputs.size();
    auto invalid = [](const auto &buffer) { return !buffer || buffer.use_count() == 0; };
    if (std::ranges::any_of(request.inputs, invalid) || std::ranges::any_of(request.outputs, invalid))
        throw std::invalid_argument("Buffers require shared storage");
    if (!request.outputs.empty() && !request.shard_size)
        throw std::invalid_argument("Output buffers must be nonempty");
    if (request.shard_size && request.outputs.size() > std::numeric_limits<size_t>::max() / request.shard_size)
        throw std::overflow_error("Output byte count overflow");
    if (request.mode == RequestMode::computation)
    {
        if (!request.compute || !sources.empty() || !request.shard_ids.empty() ||
            aggregation || request.reconstruction)
            throw std::invalid_argument("Standalone computation requires a callback and local inputs");
        return;
    }
    if (!request.reconstruction)
        throw std::invalid_argument("A repair needs a reconstruction machine");
    if (sources.size() != input_count || input_count != request.shard_ids.size())
        throw std::invalid_argument("Sources, inputs and shard IDs must have equal lengths");
    if (request.mode != RequestMode::direct && request.mode != RequestMode::aggregated)
        throw std::invalid_argument("Unknown repair mode");
    if ((request.mode == RequestMode::aggregated) != aggregation.has_value())
        throw std::invalid_argument("Only aggregated requests require an aggregation machine");
    if (aggregation && (aggregation->rack_id != request.rack_id || !request.compute || request.outputs.empty()))
        throw std::invalid_argument("Aggregation requires a rack-local helper, computation and outputs");
    if (!request.compute && !request.outputs.empty())
        throw std::invalid_argument("Output preparation requires a computation");
    std::set<ShardId> distinct(request.shard_ids.begin(), request.shard_ids.end());
    if (distinct.size() != input_count)
        throw std::invalid_argument("Helpers must have distinct shard IDs");
    for (auto source : sources)
        if (source.rack_id != request.rack_id)
            throw std::invalid_argument("Helper source is outside the request rack");
}

MachineLocation Operation::input_destination() const
{
    if (!request.reconstruction)
        throw std::logic_error("Standalone computation has no input destination");
    return request.aggregation.value_or(*request.reconstruction);
}

OperationOutcome Operation::make_outcome(sim_time::TimePoint now, std::exception_ptr error) const
{
    return {id, phase_, now, error};
}

std::optional<RepairReception> Operation::make_reception(const OperationOutcome &outcome) const
{
    if (request.mode == RequestMode::computation)
        return std::nullopt;
    if (phase_ == Phase::succeeded)
        return make_repair_response(id, request);
    return outcome;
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
