#pragma once

#include "delivery_scheduler.h"
#include "encoded_extent.h"
#include "machine_selection.h"
#include "storage_conditions.h"

class RepairStrategy;

// One read or repair. The extent, storage, selection policy and scheduler
// must outlive the session. Destruction cancels outstanding work.
class RepairSession
{
public:
    RepairSession(const EncodedExtent &data, ExtentId extent, ShardId target,
                  const StorageConditions &storage, DeliveryScheduler &scheduler,
                  FluidNetworkModel network, MachineSelectionPolicy &selection);

    ~RepairSession();
    RepairSession(const RepairSession &) = delete;
    RepairSession &operator=(const RepairSession &) = delete;

    // Run once with a strategy bound to the code that encoded the extent.
    // Healthy targets bypass the strategy. The returned handle
    // keeps the original or reconstructed bytes alive after session cleanup.
    std::shared_ptr<const std::byte[]> read(const RepairStrategy &strategy) const;
    MachineLocation locate(ShardId id) const;
    bool available(ShardId id) const;
    sim_time::TimePoint now() const { return scheduler.now(); }

    // Reject the entire request if any helper is unavailable.
    std::optional<OperationId> submit(RequestParameters request) const;

    // Both waits advance simulated time. Do not call them from event or
    // computation callbacks. Waiting by ID leaves queued responses untouched.
    OperationOutcome network_wait(OperationId id) const { return scheduler.network_wait(id); }
    // Consume the next response or failure/cancellation outcome. Returns
    // empty when there is no more work.
    std::optional<RepairReception> network_wait() const { return scheduler.network_wait(); }
    // Consume only an already queued result, without advancing simulated time.
    std::optional<RepairReception> network_try() const { return scheduler.network_try(); }

    // Wait for a response, rethrowing recorded exceptions. Cancellation,
    // ordinary failure and exhaustion all return empty.
    std::optional<RepairResponse> receive() const;
    bool compute(Computation computation) const;
    void cancel(OperationId id) const { scheduler.cancel(id); }

    const ShardId target;
    const MachineLocation reconstruction;
    const size_t shard_size;
    const std::shared_ptr<std::byte[]> output;

private:
    DeliveryScheduler &scheduler;
    const StorageConditions &storage;
    const ExtentId extent;
    MachineSelectionPolicy &selection;
    const EncodedExtent &data;
};
