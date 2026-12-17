#pragma once

#include "identifiers.h"
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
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
    // Each output owns at least shard_size writable bytes. Outputs must not
    // overlap pending buffers. Only compute may write them before publication.
    std::vector<std::shared_ptr<uint8_t[]>> outputs;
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

    // Resolved before scheduler submission, in shard_ids order. Every pointer
    // must keep at least shard_size bytes alive, including for aliased slices.
    std::vector<std::shared_ptr<const uint8_t[]>> inputs{};
    size_t shard_size = 0;

    // Temporary views for computation. Keep this request alive while using them.
    template <typename T>
    auto views(const std::vector<std::shared_ptr<T[]>> &buffers) const
    {
        std::vector<std::span<T>> result;
        result.reserve(buffers.size());
        for (const auto &buffer : buffers)
            result.emplace_back(buffer.get(), shard_size);
        return result;
    }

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
