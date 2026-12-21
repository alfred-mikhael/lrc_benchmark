#pragma once

#include "delivery_scheduler.h"
#include "encoded_extent.h"
#include "machine_selection.h"
#include "availability.h"
#include "cluster.h"
#include <random>
#include <stdexcept>

class RepairStrategy;

// One read or repair. All references must outlive the session. Keep the
// cluster and availability fixed. The network and availability must borrow
// this cluster's topology. Destruction cancels outstanding work.
class RepairSession
{
public:
    // An outage left no reconstruction host, or the strategy could not
    // recover the target. Invalid configurations and simulator errors propagate
    // separately so callers can distinguish them from an unsuccessful read.
    struct RecoveryFailure : std::runtime_error
    {
        using std::runtime_error::runtime_error;
    };

    // Standalone read. Start a new clock and close the scheduler on exit.
    RepairSession(const EncodedExtent &data, ExtentId extent, ShardId target,
                  const Cluster &cluster, const Availability &availability,
                  DeliveryScheduler &scheduler,
                  FluidNetworkModel network, MachineSelectionPolicy &selection,
                  std::mt19937_64 &disk_rng);

    // Shared read. Call scheduler.start(network) once before the first read.
    // Destroy each session before opening the next. Its remaining work and
    // responses are discarded, but the clock and network remain in place.
    RepairSession(const EncodedExtent &data, ExtentId extent, ShardId target,
                  const Cluster &cluster, const Availability &availability,
                  DeliveryScheduler &scheduler, MachineSelectionPolicy &selection,
                  std::mt19937_64 &disk_rng);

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

    // Blocking waits advance simulated time. Do not call them from event or
    // computation callbacks. Waiting by ID leaves queued responses untouched.
    OperationOutcome network_wait(OperationId id) const { return scheduler.network_wait(id); }
    // Consume the next response or failure/cancellation outcome. Returns
    // empty when there is no more work.
    std::optional<RepairReception> network_wait() const { return scheduler.network_wait(); }
    // Consume the next reception through deadline (inclusive), measured from
    // scheduler start. Use now() + delay for a relative wait.
    // On timeout, return empty at the deadline without cancelling requests.
    // A past deadline only checks the queue and never moves time backwards.
    std::optional<RepairReception> network_wait_until(sim_time::TimePoint deadline) const
    {
        return scheduler.network_wait_until(deadline);
    }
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
    RepairSession(const EncodedExtent &data, ExtentId extent, ShardId target,
                  const Cluster &cluster, const Availability &availability,
                  DeliveryScheduler &scheduler, MachineSelectionPolicy &selection,
                  std::mt19937_64 &disk_rng, std::optional<FluidNetworkModel> network);

    const bool standalone;
    DeliveryScheduler &scheduler;
    const Cluster &cluster;
    const Availability &availability;
    std::mt19937_64 &disk_rng;
    const ExtentId extent;
    MachineSelectionPolicy &selection;
    const EncodedExtent &data;
};
