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
    void start(NetworkConditions network, const StorageConditions &storage);
    void start(NetworkConditions, const StorageConditions &&) = delete;
    sim_time::TimePoint now() const noexcept { return simulation_.now(); }

    // Sources match the resolved inputs in shard_ids order. The caller checks
    // availability before submission. Disk delays are sampled here, once per
    // input, and all reads start at the same simulated acceptance time.
    OperationId schedule_rack_request(RepairRequest request,
                                      std::vector<MachineLocation> sources,
                                      MachineLocation reconstruction,
                                      std::optional<MachineLocation> aggregation = std::nullopt);

    // Consume one response, or return empty when no further work is pending.
    std::optional<RepairReception> network_wait();
    // Consume only an already published response without processing events.
    std::optional<RepairReception> network_try();
    // Operation-specific completion is implemented in stage 3.
    OperationOutcome network_wait(OperationId id);

private:
    void complete(const Operation &operation, std::exception_ptr error);
    const std::optional<sim_time::Duration> computation_duration_;
    const StorageConditions *storage_ = nullptr;
    size_t next_operation_id_ = 0;
    std::map<OperationId, std::shared_ptr<Operation>> operations_;
    std::deque<RepairReception> ready_;
    Simulation simulation_;
};
