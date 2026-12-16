#pragma once

#include "identifiers.h"
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

using RepairComputation = std::function<void(
    std::span<const std::span<const uint8_t>> inputs,
    std::span<const std::span<uint8_t>> outputs)>;

// Direct requests compute at reconstruction. Aggregated requests compute on a
// helper in the source rack, then send their outputs to reconstruction.
enum class RepairMode
{
    direct,
    aggregated
};

struct RepairRequest
{
    RepairMode mode;
    RackId rack_id;
    // Helper shards in rack_id, in the order compute() expects its inputs.
    // Do not repeat a shard or include the shard being reconstructed.
    std::vector<ShardId> shard_ids;
    // Buffers for compute() to fill. The code owns their memory; each view must
    // be nonempty and must not overlap another output, including those of other
    // outstanding requests. Keep the buffers alive through scheduler cleanup,
    // even if repair fails. After computation, leave their contents unchanged
    // until delivery and decoding finish. The decoder may read them only after
    // receiving their completion from ShardQueue.
    std::vector<std::span<uint8_t>> outputs;
    // Called by the repair worker once all inputs arrive. Cancellation can skip
    // computations that have not started. Copy needed metadata into the callback;
    // keep any referenced objects alive until scheduler cleanup finishes.
    // Finish all computation before returning, without retaining the views or
    // resizing their storage. Exceptions are reported by the scheduler.
    //
    // Aggregation requires a computation. A direct request may omit it to deliver
    // its input views unchanged as DirectShardResponse; outputs must then be empty.
    // Any request with a computation publishes AggregateResponse, since computed
    // outputs need not correspond to individual source shards.
    RepairComputation compute;

    // Assigned by the caller; unique among requests within one repair operation.
    // The completion echoes this ID regardless of response payload or order.
    RequestId id{};

    static RepairRequest direct(RackId rack_id, ShardId shard_id)
    {
        RepairRequest req;
        req.mode = RepairMode::direct;
        req.shard_ids = {shard_id};
        req.rack_id = rack_id;
        return req;
    }
};

// Used by a code implementation to submit a request during repair. Do not call
// concurrently. False means the required helpers are unavailable and no work was
// scheduled. True means accepted, not finished: the scheduler copies the request
// and later performs its computation. wait()/cancel_and_wait() report execution
// errors after cleanup; validation or submission errors may throw immediately.
using RackRequestScheduler = std::function<bool(const RepairRequest &)>;
using ShardLocator = std::function<MachineLocation(ShardId)>;
