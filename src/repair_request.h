#pragma once

#include "identifiers.h"
#include <cstddef>
#include <cstdint>
#include <functional>
#include <set>
#include <span>
#include <stdexcept>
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

class RequestParameters
{
    RequestMode mode_;
    std::vector<ShardId> shard_ids_;
    Computation compute_;
    size_t output_count_;

    RequestParameters(RequestMode mode, std::vector<ShardId> helpers, Computation callback,
                      size_t output_count)
        : mode_(mode), shard_ids_(std::move(helpers)), compute_(std::move(callback)),
          output_count_(output_count)
    {
        const std::set<ShardId> distinct(shard_ids_.begin(), shard_ids_.end());
        if (distinct.size() != shard_ids_.size())
            throw std::invalid_argument("Helpers must have distinct shard IDs");
    }

public:
    RequestMode mode() const noexcept { return mode_; }
    const std::vector<ShardId> &shard_ids() const noexcept { return shard_ids_; }
    const Computation &callback() const noexcept { return compute_; }
    size_t output_count() const noexcept { return output_count_; }

    // Return the original shard without running a computation.
    static RequestParameters direct(ShardId shard)
    {
        return {RequestMode::direct, {shard}, {}, 0};
    }

    // Deliver unmodified shards from one rack in the requested order.
    static RequestParameters direct_batch(std::vector<ShardId> helpers)
    {
        if (helpers.empty())
            throw std::invalid_argument("A batch read requires helpers");
        return {RequestMode::direct, std::move(helpers), {}, 0};
    }

    // Helpers must share a rack. The session supplies the callback with inputs
    // in helper order and one shard-sized buffer per requested output.
    static RequestParameters direct(std::vector<ShardId> helpers, Computation callback,
                                    size_t output_count = 1)
    {
        if (!callback)
            throw std::invalid_argument("Computed read requires a callback");
        return {RequestMode::direct, std::move(helpers), std::move(callback), output_count};
    }

    // Compute on a helper in the source rack and deliver the outputs to reconstruction.
    static RequestParameters aggregated(std::vector<ShardId> helpers, Computation callback,
                                        size_t output_count = 1)
    {
        if (helpers.empty() || !callback || !output_count)
            throw std::invalid_argument("Aggregation requires helpers, computation and outputs");
        return {RequestMode::aggregated, std::move(helpers), std::move(callback), output_count};
    }

    // Inputs are already local. No placements or disk reads are required.
    static RequestParameters computation(Computation callback)
    {
        if (!callback)
            throw std::invalid_argument("Standalone computation requires a callback");
        return {RequestMode::computation, {}, std::move(callback), 0};
    }
};
