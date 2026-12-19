#pragma once

#include "delivery_scheduler.h"
#include "encoded_extent.h"
#include "machine_selection.h"
#include "storage_conditions.h"

// One read or repair. The extent, storage, selection policy and scheduler
// must outlive the session. Destruction cancels outstanding work.
class RepairSession
{
public:
    using Reader = std::function<std::shared_ptr<const std::byte[]>(ShardId)>;

    RepairSession(const EncodedExtent &data, ExtentId extent, ShardId target,
                  const StorageConditions &storage, DeliveryScheduler &scheduler,
                  FluidNetworkModel network, MachineSelectionPolicy &selection);

    // For scenarios that supply their own buffers and reconstruction node.
    RepairSession(DeliveryScheduler &scheduler, FluidNetworkModel network,
                  const StorageConditions &storage, ExtentId extent, ShardId target,
                  MachineLocation reconstruction, MachineSelectionPolicy &selection,
                  Reader reader, size_t bytes);
    ~RepairSession();
    RepairSession(const RepairSession &) = delete;
    RepairSession &operator=(const RepairSession &) = delete;

    // Run once with the code used to encode the extent. The returned handle
    // keeps the original or reconstructed bytes alive after session cleanup.
    std::shared_ptr<const std::byte[]> read(const ErasureCode &code) const;
    MachineLocation locate(ShardId id) const;
    bool available(ShardId id) const;
    sim_time::TimePoint now() const { return scheduler.now(); }

    // Reject the entire request if any helper is unavailable.
    std::optional<OperationId> submit(RequestParameters request) const;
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
    Reader read_buffer;
};
