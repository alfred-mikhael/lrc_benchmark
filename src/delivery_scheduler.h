#pragma once

#include "operation.h"
#include "simulation.h"
#include <deque>
#include <map>
#include <memory>
#include <optional>
#include <vector>

class StorageConditions;

// One single-threaded session at a time. Only a blocking receive drives the
// simulation. A session stays open for more requests after it runs out of work.
class DeliveryScheduler
{
public:
    explicit DeliveryScheduler(std::optional<sim_time::Duration> computation_duration = std::nullopt);
    DeliveryScheduler(const DeliveryScheduler &) = delete;
    DeliveryScheduler &operator=(const DeliveryScheduler &) = delete;

    // Use a fresh, idle network. Storage must outlive the session. Starting a
    // new session clears previous responses and resets time, but preserves IDs.
    void start(FluidNetworkModel network, const StorageConditions &storage);
    void start(FluidNetworkModel, const StorageConditions &&) = delete;
    sim_time::TimePoint now() const noexcept { return simulation_.now(); }

    // Resolved repair inputs require one source each. Standalone computations
    // use local buffers and produce only an operation outcome.
    OperationId request(detail::ResolvedRequest parameters);
    // Stop one operation without disturbing unrelated transfers.
    void cancel(OperationId id);
    // Close the session at now(). Published responses remain readable, followed
    // by cancellation outcomes for pending repairs in submission order.
    // ID waits remain valid until start() opens the next session.
    void cancel();

    // Blocking waits cannot be called from an event or computation callback.
    // Consume one response, or return empty when no further work is pending.
    std::optional<RepairReception> network_wait();
    // Wait through an absolute deadline measured from session start. On
    // timeout, advance to the deadline even if idle and leave requests active.
    // A past deadline only consumes an already queued reception.
    std::optional<RepairReception> network_wait_until(sim_time::TimePoint deadline);
    // Consume only an already published response without processing events.
    std::optional<RepairReception> network_try();
    // Observe the terminal phase without consuming a repair response.
    OperationOutcome network_wait(OperationId id);

private:
    std::optional<RepairReception> wait_for_reception(std::optional<sim_time::TimePoint> deadline);
    void complete(const Operation &operation, std::exception_ptr error);
    const std::optional<sim_time::Duration> computation_duration_;
    const StorageConditions *storage_ = nullptr;
    size_t next_operation_id_ = 0;
    std::map<OperationId, std::shared_ptr<Operation>> operations_;
    std::map<OperationId, OperationOutcome> outcomes_;
    std::deque<RepairReception> ready_;
    Simulation simulation_;
};
