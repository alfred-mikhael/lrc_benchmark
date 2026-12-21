#pragma once
#include "common.h"
#include "src/cluster_topology.h"
#include "src/time.h"
#include <deque>
#include <map>
#include <optional>
#include <vector>

// forward declaration to reduce header dependencies.
class BackgroundLoad;

// A single-threaded fluid model: advance time before submitting arrivals at that
// time. No wall-clock reads, threads, callbacks, or shard buffers are owned here.
class FluidNetworkModel
{
public:

    // The default model has no endpoints. Borrowed layouts must outlive all copies.
    FluidNetworkModel();
    explicit FluidNetworkModel(const ClusterTopology &topology, LinkCapacity rack = {},
                               LinkCapacity machine = {});
    FluidNetworkModel(const ClusterTopology &&, LinkCapacity = {}, LinkCapacity = {}) = delete;
    const ClusterTopology &topology() const noexcept { return topology_; }

    // Cumulative payload sent between racks, counted once per flow. Includes
    // fractional progress before cancellation and excludes background load.
    long double cross_rack_bytes() const noexcept { return cross_rack_bytes_; }

    // Configuration is fixed after the first sample or transfer. Rack outgoing
    // means toward the fabric; machine outgoing means toward its ToR.
    void set_rack_capacity(RackId rack_id, LinkCapacity link = {});
    void set_machine_capacity(MachineLocation location, LinkCapacity link = {});

    // Uses current simulated time (initially sim_time::TimePoint{}). Validate even local
    // and zero-byte transfers; these complete immediately through the same API.
    FlowId initiate_transfer(MachineLocation src, MachineLocation dest, size_t byte_size);
    // Prediction changes on arrivals/completions; nullopt means no active flows.
    // Rounded up to the clock tick. Throws if the event exceeds sim_time::TimePoint::max().
    std::optional<sim_time::TimePoint> next_event() const;
    void advance_to(sim_time::TimePoint time);

    // Only while no transfers are active. Samples rack links in RackId order,
    // then machine links in MachineLocation order, from original capacities.
    // The scenario remains fixed until explicitly resampled. Without sampling,
    // all configured capacity is available.
    void sample_background_load(BackgroundLoad &bg_load);
    // Remove an active or undelivered flow at the current simulated time.
    // Returns false if the flow has already been consumed or cancelled.
    bool cancel_flow(FlowId id);

    // Consume one completed transfer, or return empty without advancing time.
    std::optional<FlowId> pop_completed_flow();
    // Drain exactly once, in completion order (submission order for ties).
    std::vector<FlowId> get_completed_flows();

private:
    struct Link
    {
        LinkCapacity capacity;
        LinkCapacity available_capacity;
        long double outgoing_flow = 0; // Current usage in kilobits/microsecond.
        long double incoming_flow = 0;
    };

    struct LinkDirection
    {
        long double capacity;
        long double &usage;
    };

    struct Flow
    {
        FlowId id;
        MachineLocation src;
        MachineLocation dest;
        long double remaining_bytes;
        long double rate = 0; // Kilobits/microsecond.
    };

    void require_configuration_open() const;
    Link add_link(LinkCapacity capacity);
    std::vector<LinkDirection> route(MachineLocation src, MachineLocation dest);
    void allocate_rates();
    long double next_completion_delay() const;
    void progress_flow(Flow &flow, long double elapsed_us, bool completes);
    void complete_next_flows(long double delay_us);

    const ClusterTopology &topology_;
    std::map<RackId, Link> racks_;
    std::map<MachineLocation, Link> machines_;
    std::vector<Flow> flows_;
    std::deque<FlowId> completed_;
    sim_time::TimePoint now_{};
    long double cross_rack_bytes_ = 0;
    uint64_t next_flow_id_ = 0;
    bool configuration_locked_ = false;
};
