#pragma once

#include "identifiers.h"
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <optional>
#include <utility>
#include <vector>

// Return false for an expected failure. Exceptions are reported at the
// same simulated completion time. Capture deferred dependencies by value.
using Computation = std::function<bool(
    std::span<const std::span<const uint8_t>> inputs,
    std::span<const std::span<uint8_t>> outputs)>;

// Direct requests compute at reconstruction. Aggregated requests compute on a
// helper in the source rack, then send their outputs to reconstruction.
enum class RequestMode
{
    direct,
    aggregated,
    computation
};

struct RequestParameters
{
    RequestMode mode = RequestMode::direct;
    RackId rack_id{};
    // Helper shards in rack_id, in the order compute() expects its inputs.
    // Do not repeat a shard or include the shard being reconstructed.
    std::vector<ShardId> shard_ids;
    // Each output owns at least shard_size writable bytes. Outputs must not
    // overlap pending buffers. Only compute may write them before publication.
    std::vector<std::shared_ptr<uint8_t[]>> outputs;
    // Direct delivery may omit computation. Aggregation and standalone work require it.
    Computation compute;

    std::vector<MachineLocation> sources{};
    std::optional<MachineLocation> reconstruction{};
    std::optional<MachineLocation> aggregation{};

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

    static RequestParameters direct(RackId rack, ShardId shard)
    {
        return {RequestMode::direct, rack, {shard}, {}, {}};
    }

    static RequestParameters aggregated(RackId rack, std::vector<ShardId> helpers,
                                        size_t bytes, Computation callback)
    {
        RequestParameters result{RequestMode::aggregated, rack, std::move(helpers),
                                 {std::make_shared<uint8_t[]>(bytes)}, std::move(callback)};
        result.shard_size = bytes;
        return result;
    }

    // Inputs are already local. No placements or disk reads are required.
    static RequestParameters computation(Computation callback)
    {
        return {RequestMode::computation, {}, {}, {}, std::move(callback)};
    }
};

// An unavailable helper rejects submission without allocating an ID.
using RackRequestScheduler = std::function<std::optional<OperationId>(const RequestParameters &)>;
using ShardLocator = std::function<MachineLocation(ShardId)>;
