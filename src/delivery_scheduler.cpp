#include "delivery_scheduler.h"
#include "storage_conditions.h"
#include <algorithm>
#include <limits>
#include <set>
#include <stdexcept>
#include <utility>

namespace
{
    void validate_request(const RepairRequest &request, const std::vector<MachineLocation> &sources,
                          std::optional<MachineLocation> aggregation)
    {
        const auto input_count = request.inputs.size();
        auto invalid = [](const auto &buffer) { return !buffer || buffer.use_count() == 0; };
        if (std::ranges::any_of(request.inputs, invalid) || std::ranges::any_of(request.outputs, invalid))
            throw std::invalid_argument("Buffers require shared storage");
        if (!request.outputs.empty() && !request.shard_size)
            throw std::invalid_argument("Output buffers must be nonempty");
        if (sources.size() != input_count || input_count != request.shard_ids.size())
            throw std::invalid_argument("Sources, inputs and shard IDs must have equal lengths");
        if (request.mode != RepairMode::direct && request.mode != RepairMode::aggregated)
            throw std::invalid_argument("Unknown repair mode");
        if ((request.mode == RepairMode::aggregated) != aggregation.has_value())
            throw std::invalid_argument("Only aggregated requests require an aggregation machine");
        if (aggregation && (aggregation->rack_id != request.rack_id || !request.compute || request.outputs.empty()))
            throw std::invalid_argument("Aggregation requires a rack-local helper, computation and outputs");
        if (!request.compute && !request.outputs.empty())
            throw std::invalid_argument("Output preparation requires a computation");
        std::set<ShardId> distinct(request.shard_ids.begin(), request.shard_ids.end());
        if (distinct.size() != input_count)
            throw std::invalid_argument("Helpers must have distinct shard IDs");
        for (auto source : sources)
            if (source.rack_id != request.rack_id)
                throw std::invalid_argument("Helper source is outside the request rack");
    }
}

DeliveryScheduler::DeliveryScheduler(std::optional<sim_time::Duration> computation_duration)
    : computation_duration_(computation_duration)
{
    if (computation_duration_ && *computation_duration_ < sim_time::Duration::zero())
        throw std::invalid_argument("Computation duration must be nonnegative");
}

void DeliveryScheduler::start(NetworkConditions network, const StorageConditions &storage)
{
    if (!operations_.empty())
        throw std::logic_error("Previous session still has pending work");
    simulation_.reset(std::move(network));
    ready_.clear();
    storage_ = &storage;
}

OperationId DeliveryScheduler::schedule_rack_request(RepairRequest request,
                                                     std::vector<MachineLocation> sources,
                                                     MachineLocation reconstruction,
                                                     std::optional<MachineLocation> aggregation)
{
    if (!storage_)
        throw std::logic_error("Start a session before submitting requests");
    validate_request(request, sources, aggregation);
    if (request.shard_size && request.outputs.size() > std::numeric_limits<size_t>::max() / request.shard_size)
        throw std::overflow_error("Output byte count overflow");
    if (next_operation_id_ == std::numeric_limits<size_t>::max())
        throw std::overflow_error("Operation IDs exhausted");

    // Resolve every deadline before publishing any part of the request.
    const auto accepted = now();
    std::vector<sim_time::TimePoint> deadlines;
    deadlines.reserve(sources.size());
    for (auto source : sources)
    {
        const auto delay = storage_->get_disk_read_delay(source, request.shard_size);
        deadlines.push_back(sim_time::after_microseconds(accepted, delay.count()));
    }

    const OperationId id{next_operation_id_++};
    auto operation = std::make_shared<Operation>(id, std::move(request), std::move(sources),
        reconstruction, aggregation, computation_duration_,
        [this](const Operation &op, std::exception_ptr error) { complete(op, error); });
    operations_.emplace(id, operation);
    operation->start(simulation_, deadlines);
    return id;
}

void DeliveryScheduler::complete(const Operation &operation, std::exception_ptr error)
{
    if (error)
        ready_.emplace_back(OperationOutcome{operation.id, OperationStatus::failed, now(), error});
    else
        ready_.emplace_back(make_repair_response(operation.request));
    operations_.erase(operation.id);
}

std::optional<RepairReception> DeliveryScheduler::network_try()
{
    if (ready_.empty())
        return std::nullopt;
    auto response = std::move(ready_.front());
    ready_.pop_front();
    return response;
}

std::optional<RepairReception> DeliveryScheduler::network_wait()
{
    while (ready_.empty())
        if (!simulation_.process_next_event())
            return std::nullopt;
    return network_try();
}
