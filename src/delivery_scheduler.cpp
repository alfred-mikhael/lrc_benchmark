#include "delivery_scheduler.h"
#include "storage_conditions.h"
#include <algorithm>
#include <limits>
#include <set>
#include <stdexcept>
#include <utility>

namespace
{
    void validate_request(const RequestParameters &request)
    {
        const auto &sources = request.sources;
        const auto &aggregation = request.aggregation;
        const auto input_count = request.inputs.size();
        auto invalid = [](const auto &buffer) { return !buffer || buffer.use_count() == 0; };
        if (std::ranges::any_of(request.inputs, invalid) || std::ranges::any_of(request.outputs, invalid))
            throw std::invalid_argument("Buffers require shared storage");
        if (!request.outputs.empty() && !request.shard_size)
            throw std::invalid_argument("Output buffers must be nonempty");
        if (request.mode == RequestMode::computation)
        {
            if (!request.compute || !sources.empty() || !request.shard_ids.empty() ||
                aggregation || request.reconstruction)
                throw std::invalid_argument("Standalone computation requires a callback and local inputs");
            return;
        }
        if (!request.reconstruction)
            throw std::invalid_argument("A repair needs a reconstruction machine");
        if (sources.size() != input_count || input_count != request.shard_ids.size())
            throw std::invalid_argument("Sources, inputs and shard IDs must have equal lengths");
        if (request.mode != RequestMode::direct && request.mode != RequestMode::aggregated)
            throw std::invalid_argument("Unknown repair mode");
        if ((request.mode == RequestMode::aggregated) != aggregation.has_value())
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
    outcomes_.clear();
    storage_ = &storage;
}

OperationId DeliveryScheduler::request(RequestParameters request)
{
    if (!storage_)
        throw std::logic_error("Start a session before submitting requests");
    validate_request(request);
    if (request.shard_size && request.outputs.size() > std::numeric_limits<size_t>::max() / request.shard_size)
        throw std::overflow_error("Output byte count overflow");
    if (next_operation_id_ == std::numeric_limits<size_t>::max())
        throw std::overflow_error("Operation IDs exhausted");

    // Resolve every deadline before publishing any part of the request.
    const auto accepted = now();
    std::vector<sim_time::TimePoint> deadlines;
    deadlines.reserve(request.sources.size());
    for (auto source : request.sources)
    {
        const auto delay = storage_->get_disk_read_delay(source, request.shard_size);
        deadlines.push_back(sim_time::after_microseconds(accepted, delay.count()));
    }

    const OperationId id{next_operation_id_++};
    auto operation = std::make_shared<Operation>(id, std::move(request), computation_duration_,
        [this](const Operation &op, std::exception_ptr error) { complete(op, error); });
    operations_.emplace(id, operation);
    dispatch_ready(simulation_, operation);
    for (size_t i = 0; i < deadlines.size(); ++i)
        simulation_.schedule_event<DiskReadEvent>(deadlines[i], operation, i);
    return id;
}

void DeliveryScheduler::complete(const Operation &operation, std::exception_ptr error)
{
    const OperationOutcome outcome{operation.id, operation.phase(), now(), error};
    outcomes_.emplace(operation.id, outcome);
    if (operation.phase() != Operation::Phase::succeeded)
        for (auto flow : operation.transfers())
            simulation_.cancel_transfer(flow);
    if (operation.request.mode != RequestMode::computation)
    {
        if (operation.phase() == Operation::Phase::succeeded)
            ready_.emplace_back(make_repair_response(operation.id, operation.request));
        else
            ready_.emplace_back(outcome);
    }
    operations_.erase(operation.id);
}

void DeliveryScheduler::cancel(OperationId id)
{
    if (outcomes_.contains(id))
        return;
    auto operation = operations_.at(id);
    operation->cancel();
}

void DeliveryScheduler::cancel()
{
    storage_ = nullptr;
    simulation_.cancel_pending();
    // Each cancellation records its outcome and removes the active operation.
    while (!operations_.empty())
        cancel(operations_.begin()->first);
}

OperationOutcome DeliveryScheduler::network_wait(OperationId id)
{
    if (simulation_.processing())
        throw std::logic_error("Recursive network wait");
    while (operations_.contains(id))
        if (!simulation_.process_next_event())
            throw std::logic_error("Pending operation has no remaining work");
    return outcomes_.at(id);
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
    if (simulation_.processing())
        throw std::logic_error("Recursive network wait");
    while (ready_.empty())
        if (!simulation_.process_next_event())
            return std::nullopt;
    return network_try();
}
