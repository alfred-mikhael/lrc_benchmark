#include "fluid_network_model.h"
#include "background_load.h"
#include "src/logging.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace
{
    const ClusterTopology &empty_topology()
    {
        static const ClusterTopology empty;
        return empty;
    }

    constexpr long double relative_tolerance = 64 * std::numeric_limits<long double>::epsilon();

    long double bytes_per_microsecond(long double capacity)
    {
        return capacity * 125;
    }

    bool tied(long double value, long double minimum)
    {
        return value <= minimum * (1 + relative_tolerance);
    }
}

void FluidNetworkModel::require_configuration_open() const
{
    if (configuration_locked_)
        throw std::logic_error("Configure links before sampling load or submitting transfers");
}

FluidNetworkModel::Link FluidNetworkModel::add_link(LinkCapacity capacity)
{
    capacity.validate();
    return {capacity, capacity};
}

FluidNetworkModel::FluidNetworkModel() : FluidNetworkModel(empty_topology()) {}

FluidNetworkModel::FluidNetworkModel(const ClusterTopology &topology, LinkCapacity rack,
                                     LinkCapacity machine)
    : topology_(topology)
{
    const auto rack_link = add_link(rack);
    const auto machine_link = add_link(machine);
    for (const auto &[id, nodes] : topology_.racks())
    {
        racks_.emplace(id, rack_link);
        EC_LOG("DEBUG", "event=rack_added network=" << this << " rack=" << id.id
            << " outgoing_kb_us=" << rack.outgoing_capacity << " incoming_kb_us=" << rack.incoming_capacity);
        for (auto node : nodes)
        {
            machines_.emplace(MachineLocation{id, node}, machine_link);
            EC_LOG("DEBUG", "event=machine_added network=" << this << " machine=" << id.id << ':' << node.id
                << " outgoing_kb_us=" << machine.outgoing_capacity << " incoming_kb_us=" << machine.incoming_capacity);
        }
    }
}

void FluidNetworkModel::set_rack_capacity(RackId rack_id, LinkCapacity link)
{
    require_configuration_open();
    racks_.at(rack_id) = add_link(link);
}

void FluidNetworkModel::set_machine_capacity(MachineLocation location, LinkCapacity link)
{
    require_configuration_open();
    machines_.at(location) = add_link(link);
}

std::vector<FluidNetworkModel::LinkDirection> FluidNetworkModel::route(MachineLocation src, MachineLocation dest)
{
    const auto source = machines_.find(src);
    const auto destination = machines_.find(dest);
    if (source == machines_.end() || destination == machines_.end())
        throw std::invalid_argument("Unknown transfer endpoint");
    if (src == dest)
        return {};
    auto &source_link = source->second;
    auto &destination_link = destination->second;
    std::vector<LinkDirection> directions{
        {source_link.available_capacity.outgoing_capacity, source_link.outgoing_flow},
        {destination_link.available_capacity.incoming_capacity, destination_link.incoming_flow}};
    if (src.rack_id != dest.rack_id)
    {
        auto &source_rack = racks_.at(src.rack_id);
        auto &destination_rack = racks_.at(dest.rack_id);
        directions.push_back({source_rack.available_capacity.outgoing_capacity, source_rack.outgoing_flow});
        directions.push_back({destination_rack.available_capacity.incoming_capacity, destination_rack.incoming_flow});
    }
    return directions;
}

FlowId FluidNetworkModel::initiate_transfer(MachineLocation src, MachineLocation dest, size_t byte_size)
{
    route(src, dest); // Validate endpoints, including local and empty transfers.
    if (next_flow_id_ == std::numeric_limits<uint64_t>::max())
        throw std::overflow_error("Flow IDs exhausted");
    const FlowId id{next_flow_id_++};
    EC_LOG("DEBUG", "event=transfer_start network=" << this << " flow=" << id.value
        << " sim_ticks=" << now_.time_since_epoch().count() << " clock_period=" << sim_time::Clock::period::num << '/' << sim_time::Clock::period::den
        << " source=" << src.rack_id.id << ':' << src.machine_id.id
        << " destination=" << dest.rack_id.id << ':' << dest.machine_id.id << " bytes=" << byte_size
        << " immediate=" << (src == dest || byte_size == 0));
#ifndef NDEBUG
    // Capture the effective scenario on each submission, including copied or
    // resampled networks whose configuration logs belong to another object.
    for (const auto &[rack, link] : racks_)
        EC_LOG("DEBUG", "event=rack_capacity network=" << this << " flow=" << id.value << " rack=" << rack.id
            << " outgoing_kb_us=" << link.available_capacity.outgoing_capacity << " incoming_kb_us=" << link.available_capacity.incoming_capacity);
    for (const auto &[machine, link] : machines_)
        EC_LOG("DEBUG", "event=machine_capacity network=" << this << " flow=" << id.value
            << " machine=" << machine.rack_id.id << ':' << machine.machine_id.id
            << " outgoing_kb_us=" << link.available_capacity.outgoing_capacity << " incoming_kb_us=" << link.available_capacity.incoming_capacity);
#endif
    configuration_locked_ = true;
    if (src == dest || byte_size == 0)
        completed_.push_back(id);
    else
    {
        flows_.push_back({id, src, dest, static_cast<long double>(byte_size)});
        allocate_rates();
    }
    return id;
}

bool FluidNetworkModel::cancel_flow(FlowId id)
{
    if (std::erase_if(flows_, [id](const Flow &flow) { return flow.id == id; }))
    {
        allocate_rates();
        return true;
    }
    return std::erase(completed_, id) != 0;
}

void FluidNetworkModel::sample_background_load(BackgroundLoad &bg_load)
{
    if (!flows_.empty())
        throw std::logic_error("Cannot resample background during transfers");
    std::vector<Link *> links;
    for (auto &[id, link] : racks_)
        links.push_back(&link);
    for (auto &[location, link] : machines_)
        links.push_back(&link);
    std::vector<LinkCapacity> configured;
    for (const auto *link : links)
        configured.push_back(link->capacity);
    const auto reservations = bg_load.sample_loads(configured);
    for (size_t i = 0; i < links.size(); ++i)
    {
        auto &link = *links[i];
        link.available_capacity.outgoing_capacity = link.capacity.outgoing_capacity * (1 - reservations[i].outgoing);
        link.available_capacity.incoming_capacity = link.capacity.incoming_capacity * (1 - reservations[i].incoming);
        EC_LOG("DEBUG", "event=background_sample network=" << this << " link_index=" << i
            << " outgoing_fraction=" << reservations[i].outgoing << " incoming_fraction=" << reservations[i].incoming);
    }
    configuration_locked_ = true;
}

void FluidNetworkModel::allocate_rates()
{
    // Temporary progressive-filling bookkeeping, keyed by each link's usage
    // field. Flows retain only endpoints; no link indices or pointers persist.
    struct Allocation
    {
        long double residual;   // Unallocated capacity after background reservations, in kb/us.
        long double usage = 0;  // Total allocated rate, including flows frozen in earlier rounds.
        size_t users = 0;       // Flows using this direction whose rates can still grow.
        bool saturated = false; // This direction limits the increase in the current round.
    };
    // Reset flow rates
    for (auto &[id, link] : racks_)
        link.outgoing_flow = link.incoming_flow = 0;
    for (auto &[location, link] : machines_)
        link.outgoing_flow = link.incoming_flow = 0;
    // The address of outgoing_flow/incoming_flow identifies a shared direction.
    // Flows traversing that direction contribute to the same allocation entry.
    std::map<long double *, Allocation> allocations;
    std::vector<bool> growing(flows_.size(), true);
    for (auto &flow : flows_)
    {
        flow.rate = 0;
        for (auto direction : route(flow.src, flow.dest))
            // Initialize each direction once, even when several flows use it.
            allocations.try_emplace(&direction.usage, Allocation{direction.capacity});
    }
    size_t remaining = flows_.size();
    while (remaining != 0)
    {
        // Count only growing flows. Frozen flows retain their allocated bandwidth,
        // but no longer participate in dividing the residual capacity.
        for (auto &[usage, allocation] : allocations)
            allocation.users = 0;
        for (size_t i = 0; i < flows_.size(); ++i)
            if (growing[i])
                for (auto direction : route(flows_[i].src, flows_[i].dest))
                    ++allocations.at(&direction.usage).users;
        // Raise all growing rates equally. The tightest direction determines
        // the largest increase that fits along every growing flow's route.
        long double increment = std::numeric_limits<long double>::infinity();
        for (const auto &[usage, allocation] : allocations)
            if (allocation.users)
                increment = std::min(increment, allocation.residual / allocation.users);
        for (auto &[usage, allocation] : allocations)
        {
            // Identify bottlenecks before subtracting this round's allocation.
            // tied() tolerates numerical ties; the clamp avoids negative roundoff.
            allocation.saturated = allocation.users && tied(allocation.residual / allocation.users, increment);
            allocation.residual = std::max(0.L, allocation.residual - increment * allocation.users);
            allocation.usage += increment * allocation.users;
        }
        // A flow stops growing as soon as any direction on its route saturates.
        // At least one flow freezes per round; others may use residual capacity
        // in later rounds. All flows become eligible again on the next invocation.
        for (size_t i = 0; i < flows_.size(); ++i)
        {
            if (!growing[i])
                continue;
            flows_[i].rate += increment;
            const auto directions = route(flows_[i].src, flows_[i].dest);
            if (std::ranges::any_of(directions, [&](const LinkDirection &direction)
                                    { return allocations.at(&direction.usage).saturated; }))
            {
                growing[i] = false;
                --remaining;
            }
        }
    }
    for (auto &[usage, allocation] : allocations)
        *usage = allocation.usage;
#ifndef NDEBUG
    for (const auto &flow : flows_)
        EC_LOG("DEBUG", "event=flow_rate network=" << this << " flow=" << flow.id.value
            << " remaining_bytes=" << flow.remaining_bytes << " rate_kb_us=" << flow.rate);
#endif
}

long double FluidNetworkModel::next_completion_delay() const
{
    long double delay = std::numeric_limits<long double>::infinity();
    for (const auto &flow : flows_)
        delay = std::min(delay, flow.remaining_bytes / bytes_per_microsecond(flow.rate));
    return delay;
}

std::optional<sim_time::TimePoint> FluidNetworkModel::next_event() const
{
    if (flows_.empty())
        return std::nullopt;
    return sim_time::after_microseconds(now_, next_completion_delay());
}

void FluidNetworkModel::progress_flow(Flow &flow, long double elapsed_us, bool completes)
{
    const auto before = flow.remaining_bytes;
    flow.remaining_bytes = completes ? 0.L : std::max(0.L, before - bytes_per_microsecond(flow.rate) * elapsed_us);
    if (flow.src.rack_id != flow.dest.rack_id)
        cross_rack_bytes_ += before - flow.remaining_bytes;
}

void FluidNetworkModel::complete_next_flows(long double delay_us)
{
    // Remove at least the earliest flow each iteration, including zero-delay
    // events caused by rounding. Relative tolerance only groups numerical ties;
    // there is no absolute tolerance that would erase tiny transfers.
    std::erase_if(flows_, [&](Flow &flow) {
        const bool completes = tied(flow.remaining_bytes / bytes_per_microsecond(flow.rate), delay_us);
        progress_flow(flow, delay_us, completes);
        if (!completes) return false;
        completed_.push_back(flow.id);
        EC_LOG("DEBUG", "event=flow_complete network=" << this << " flow=" << flow.id.value << " step_delay_us=" << delay_us);
        return true;
    });
    allocate_rates();
}

void FluidNetworkModel::advance_to(sim_time::TimePoint time)
{
    if (time < now_)
        throw std::invalid_argument("Network time must be monotonic");
    EC_LOG("DEBUG", "event=advance network=" << this << " from_ticks=" << now_.time_since_epoch().count()
        << " to_ticks=" << time.time_since_epoch().count());
    long double elapsed_us = sim_time::to_microseconds(time - now_);
    while (!flows_.empty())
    {
        const long double delay = next_completion_delay();
        if (delay > elapsed_us)
        {
            for (auto &flow : flows_)
                progress_flow(flow, elapsed_us, false);
            break;
        }
        complete_next_flows(delay);
        elapsed_us = std::max(0.L, elapsed_us - delay);
    }
    now_ = time;
}

std::optional<FlowId> FluidNetworkModel::pop_completed_flow()
{
    if (completed_.empty())
        return std::nullopt;
    const auto id = completed_.front();
    completed_.pop_front();
    return id;
}

std::vector<FlowId> FluidNetworkModel::get_completed_flows()
{
    std::vector<FlowId> result(completed_.begin(), completed_.end());
    completed_.clear();
    return result;
}
