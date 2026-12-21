#include "delivery_scheduler.h"
#include <limits>
#include <stdexcept>
#include <utility>

DeliveryScheduler::DeliveryScheduler(std::optional<sim_time::Duration> computation_duration)
    : computation_duration_(computation_duration)
{
    if (computation_duration_ && *computation_duration_ < sim_time::Duration::zero())
        throw std::invalid_argument("Computation duration must be nonnegative");
}

void DeliveryScheduler::start(FluidNetworkModel network)
{
    if (reading_ || !operations_.empty())
        throw std::logic_error("Previous session still has pending work");
    const auto &topology = network.topology();
    simulation_.reset(std::move(network));
    ready_.clear();
    outcomes_.clear();
    active_topology_ = std::cref(topology);
}

const ClusterTopology &DeliveryScheduler::read_topology() const
{
    if (!active_topology_ || reading_ || !operations_.empty() || !ready_.empty() || !outcomes_.empty())
        throw std::logic_error("A shared read requires an open, idle scheduler");
    return active_topology_->get();
}

void DeliveryScheduler::begin_read(const ClusterTopology &topology)
{
    // A user-defined selection policy runs between validation and attachment.
    if (&read_topology() != &topology)
        throw std::logic_error("Scheduler topology changed during machine selection");
    reading_ = true;
}

void DeliveryScheduler::finish_read()
{
    cancel_pending();
    ready_.clear();
    outcomes_.clear();
    reading_ = false;
}

OperationId DeliveryScheduler::request(detail::ResolvedRequest request)
{
    if (!active_topology_)
        throw std::logic_error("Start a session before submitting requests");
    if (request.disk_delays.size() != request.sources.size())
        throw std::invalid_argument("Expected one disk delay per source");
    if (next_operation_id_ == std::numeric_limits<size_t>::max())
        throw std::overflow_error("Operation IDs exhausted");

    const OperationId id{next_operation_id_};
    auto operation = std::make_shared<Operation>(id, std::move(request), computation_duration_,
        [this](const Operation &op, std::exception_ptr error) { complete(op, error); });

    // Resolve every deadline before publishing any part of the request.
    const auto accepted = now();
    std::vector<sim_time::TimePoint> deadlines;
    deadlines.reserve(operation->request.disk_delays.size());
    for (auto delay : operation->request.disk_delays)
        deadlines.push_back(sim_time::after_microseconds(accepted, delay.count()));

    operations_.emplace(id, operation);
    ++next_operation_id_;
    dispatch_ready(simulation_, operation);
    for (size_t i = 0; i < deadlines.size(); ++i)
        simulation_.schedule_event<DiskReadEvent>(deadlines[i], operation, i);
    return id;
}

void DeliveryScheduler::complete(const Operation &operation, std::exception_ptr error)
{
    const auto outcome = operation.make_outcome(now(), error);
    outcomes_.emplace(operation.id, outcome);
    if (operation.phase() != Operation::Phase::succeeded)
        for (auto flow : operation.transfers())
            simulation_.cancel_transfer(flow);
    if (auto reception = operation.make_reception(outcome))
        ready_.push_back(std::move(*reception));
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
    active_topology_.reset();
    cancel_pending();
}

void DeliveryScheduler::cancel_pending()
{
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
    return wait_for_reception(std::nullopt);
}

std::optional<RepairReception> DeliveryScheduler::network_wait_until(sim_time::TimePoint deadline)
{
    return wait_for_reception(deadline);
}

std::optional<RepairReception> DeliveryScheduler::wait_for_reception(std::optional<sim_time::TimePoint> deadline)
{
    if (simulation_.processing())
        throw std::logic_error("Recursive network wait");
    while (ready_.empty())
        if (!simulation_.process_next_event(deadline))
            return std::nullopt;
    return network_try();
}
