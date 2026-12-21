#pragma once

#include "../repair_request.h"
#include "../time.h"
#include <memory>
#include <optional>

namespace detail
{
// RepairSession supplies sources and input storage in helper order. Each
// buffer owns at least shard_size bytes and stays alive through execution.
struct ResolvedRequest
{
    RequestParameters parameters;
    std::vector<MachineLocation> sources{};
    // One duration per source in helper order, relative to acceptance.
    std::vector<sim_time::Microseconds> disk_delays{};
    std::optional<MachineLocation> reconstruction{};
    std::optional<MachineLocation> aggregation{};
    std::vector<std::shared_ptr<const uint8_t[]>> inputs{};
    std::vector<std::shared_ptr<uint8_t[]>> outputs{};
    size_t shard_size = 0;

    // Local computations need no helper placement or network delivery.
    static ResolvedRequest computation(Computation callback)
    {
        return {RequestParameters::computation(std::move(callback))};
    }

    // The returned spans borrow storage from this request.
    template <typename T>
    auto views(const std::vector<std::shared_ptr<T[]>> &buffers) const
    {
        std::vector<std::span<T>> result;
        result.reserve(buffers.size());
        for (const auto &buffer : buffers)
            result.emplace_back(buffer.get(), shard_size);
        return result;
    }
};
}
