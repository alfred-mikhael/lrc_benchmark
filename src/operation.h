#pragma once

#include "identifiers.h"
#include "network_conditions/common.h"
#include "time.h"
#include "repair_response.h"
#include <exception>
#include <functional>
#include <optional>
#include <variant>
#include <vector>

struct OperationOutcome;
// Successful requests carry a response. Failed or cancelled requests carry their
// outcome instead. An optional<RepairReception> with no value means no ready work
// (try) or no pending work (wait), never successful completion of an operation.
using RepairReception = std::variant<RepairResponse, OperationOutcome>;

// The scheduler owns active repairs and computations. Transfer handlers
// retain the operation until delivery or cancellation. Queued events borrow it.
struct Operation
{
    enum class Phase
    {
        waiting_for_inputs,
        ready_to_publish,
        ready_to_compute,
        computing,
        awaiting_completion,
        waiting_for_output,
        succeeded,
        failed,
        cancelled
    };

    using CompletionCallback = std::function<void(const Operation &, std::exception_ptr)>;
    Operation(OperationId id, detail::ResolvedRequest request,
              std::optional<sim_time::Duration> fixed_duration, CompletionCallback on_complete);

    Phase phase() const noexcept { return phase_; }
    // Standalone computations have no transfer destination.
    MachineLocation input_destination() const;

    // Called on completion. Standalone computations have an outcome only.
    OperationOutcome make_outcome(sim_time::TimePoint now, std::exception_ptr error) const;
    std::optional<RepairReception> make_reception(const OperationOutcome &outcome) const;

    void input_received();
    void track_transfer(FlowId flow) { transfers_.push_back(flow); }
    const auto &transfers() const noexcept { return transfers_; }
    void begin_computation();
    void await_completion();
    void await_output();
    void complete();
    void fail(std::exception_ptr error = {});
    void cancel();

    const OperationId id;
    const detail::ResolvedRequest request;
    const std::optional<sim_time::Duration> fixed_duration;

private:
    std::vector<FlowId> transfers_;
    size_t inputs_pending_;
    CompletionCallback on_complete_;
    Phase phase_ = Phase::waiting_for_inputs;

    void validate_request() const;
    Phase ready_phase() const noexcept;
    void finish(Phase terminal, std::exception_ptr error = {});
    void transition(Phase expected, Phase next);
};

// Expected computation failures can have no exception.
struct OperationOutcome
{
    OperationId id;
    Operation::Phase phase;
    std::optional<sim_time::TimePoint> completed_at;
    std::exception_ptr error;
};
