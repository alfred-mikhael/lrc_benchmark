#include "src/network_conditions/fluid_network_model.h"
#include "src/network_conditions/background_load.h"
#include <gtest/gtest.h>
#include <algorithm>
#include <limits>
#include <stdexcept>

namespace
{
using Network = FluidNetworkModel;
using namespace std::chrono_literals;
constexpr MachineLocation a{RackId{1}, MachineId{1}};
constexpr MachineLocation b{RackId{1}, MachineId{2}};
constexpr MachineLocation c{RackId{2}, MachineId{1}};
constexpr MachineLocation d{RackId{2}, MachineId{2}};

sim_time::TimePoint at(std::chrono::nanoseconds elapsed)
{
    return sim_time::TimePoint{} + elapsed;
}

Network network(LinkCapacity rack_one = {}, LinkCapacity rack_two = {},
                LinkCapacity machines = {})
{
    static const ClusterTopology layout{a, b, c, d};
    Network result(layout, rack_one, machines);
    result.set_rack_capacity(c.rack_id, rack_two);
    return result;
}
}

TEST(FluidNetworkModelTest, CrossRackTrafficCountsPartialBytesAndExcludesLocalTraffic)
{
    auto net = network();
    net.initiate_transfer(a, a, 1000);
    net.initiate_transfer(a, b, 1000);
    net.advance_to(at(8us));
    EXPECT_EQ(net.cross_rack_bytes(), 0);

    auto cancelled = net.initiate_transfer(a, c, 1000);
    net.advance_to(at(10us));
    EXPECT_EQ(net.cross_rack_bytes(), 250);
    EXPECT_TRUE(net.cancel_flow(cancelled));
    net.advance_to(at(20us));
    EXPECT_EQ(net.cross_rack_bytes(), 250);
}

TEST(FluidNetworkModelTest, CrossRackTrafficCountsBothDirectionsOnceAcrossCompletions)
{
    auto net = network();
    net.initiate_transfer(a, c, 125);
    net.initiate_transfer(d, b, 375);
    net.advance_to(at(1us));
    EXPECT_EQ(net.cross_rack_bytes(), 250);
    auto copy = net;
    copy.advance_to(at(4us));
    EXPECT_EQ(copy.cross_rack_bytes(), 500);
    EXPECT_EQ(net.cross_rack_bytes(), 250);
}

TEST(FluidNetworkModelTest, SingleTransferConvertsKilobitsPerMicrosecond)
{
    auto net = network();
    EXPECT_FALSE(net.next_event());
    EXPECT_TRUE(net.get_completed_flows().empty());
    net.advance_to(at(10us));
    const auto flow = net.initiate_transfer(a, c, 12500);
    EXPECT_EQ(net.next_event(), at(110us));
    net.advance_to(at(110us) - 1ns);
    EXPECT_TRUE(net.get_completed_flows().empty());
    net.advance_to(at(110us));
    EXPECT_EQ(net.get_completed_flows(), (std::vector{flow}));
    EXPECT_TRUE(net.get_completed_flows().empty());
    EXPECT_FALSE(net.next_event());
}

TEST(FluidNetworkModelTest, SharesSenderAndReceiverCapacity)
{
    for (bool shared_sender : {true, false})
    {
        auto net = network({10, 10}, {10, 10});
        const auto first = net.initiate_transfer(a, c, 12500);
        const auto second = shared_sender ? net.initiate_transfer(a, d, 12500)
                                          : net.initiate_transfer(b, c, 12500);
        EXPECT_EQ(net.next_event(), at(200us));
        net.advance_to(at(200us));
        EXPECT_EQ(net.get_completed_flows(), (std::vector{first, second}));
    }
}

TEST(FluidNetworkModelTest, SharesRackEgressAndIngressAcrossDifferentMachines)
{
    for (bool shared_egress : {true, false})
    {
        auto net = shared_egress ? network({1, 10}, {10, 10}, {10, 10})
                                 : network({10, 10}, {10, 1}, {10, 10});
        const auto first = net.initiate_transfer(a, c, 12500);
        const auto second = net.initiate_transfer(b, d, 12500);
        EXPECT_EQ(net.next_event(), at(200us));
        net.advance_to(at(200us));
        EXPECT_EQ(net.get_completed_flows(), (std::vector{first, second}));
    }
}

TEST(FluidNetworkModelTest, IntrarackTransfersBypassRackUplinks)
{
    auto net = network({0.001, 0.001});
    const auto flow = net.initiate_transfer(a, b, 12500);
    EXPECT_EQ(net.next_event(), at(100us));
    net.advance_to(at(100us));
    EXPECT_EQ(net.get_completed_flows(), (std::vector{flow}));
}

TEST(FluidNetworkModelTest, IntrarackAndCrossRackTransfersShareMachineLink)
{
    auto net = network();
    const auto local_rack = net.initiate_transfer(a, b, 12500);
    const auto cross_rack = net.initiate_transfer(a, c, 12500);
    EXPECT_EQ(net.next_event(), at(200us));
    net.advance_to(at(200us));
    EXPECT_EQ(net.get_completed_flows(), (std::vector{local_rack, cross_rack}));
}

TEST(FluidNetworkModelTest, SameMachineAndZeroByteFlowsCompleteWithoutConsumingBandwidth)
{
    auto net = network();
    const auto remote = net.initiate_transfer(a, c, 12500);
    const auto local = net.initiate_transfer(a, a, 12500000);
    const auto empty = net.initiate_transfer(a, c, 0);
    EXPECT_EQ(net.pop_completed_flow(), local);
    EXPECT_EQ(net.get_completed_flows(), (std::vector{empty}));
    EXPECT_FALSE(net.pop_completed_flow());
    EXPECT_TRUE(net.get_completed_flows().empty());
    EXPECT_EQ(net.next_event(), at(100us));
    net.advance_to(at(100us));
    EXPECT_EQ(net.get_completed_flows(), (std::vector{remote}));
}

TEST(FluidNetworkModelTest, MachineAndRackDirectionsAreIndependent)
{
    for (auto destination : {b, c})
    {
        auto net = network();
        const auto forward = net.initiate_transfer(a, destination, 12500);
        const auto backward = net.initiate_transfer(destination, a, 12500);
        EXPECT_EQ(net.next_event(), at(100us));
        net.advance_to(at(100us));
        EXPECT_EQ(net.get_completed_flows(), (std::vector{forward, backward}));
    }
}

TEST(FluidNetworkModelTest, RedistributesCapacityWhenOneFlowIsLimitedElsewhere)
{
    const MachineLocation fast_receiver{a.rack_id, MachineId{3}};
    const ClusterTopology layout{a, b, fast_receiver};
    Network net(layout);
    net.set_machine_capacity(b, {1, 0.25});
    // The slow receiver takes 0.25 kb/us; the other flow gets the remaining 0.75.
    const auto slow = net.initiate_transfer(a, b, 3125);
    const auto fast = net.initiate_transfer(a, fast_receiver, 9375);
    EXPECT_EQ(net.next_event(), at(100us));
    net.advance_to(at(100us));
    EXPECT_EQ(net.get_completed_flows(), (std::vector{slow, fast}));
}

TEST(FluidNetworkModelTest, ResolvesOverlappingSenderAndReceiverBottlenecks)
{
    auto net = network({10, 10}, {10, 10});
    net.set_machine_capacity(c, {1, 0.25});
    // x <= .25, x+y <= 1, y+z <= 1: max-min rates are .25, .5, .5.
    const auto x = net.initiate_transfer(a, c, 3125);
    const auto y = net.initiate_transfer(a, d, 6250);
    const auto z = net.initiate_transfer(b, d, 6250);
    EXPECT_EQ(net.next_event(), at(100us));
    net.advance_to(at(100us));
    EXPECT_EQ(net.get_completed_flows(), (std::vector{x, y, z}));
}

TEST(FluidNetworkModelTest, ArrivalDecreasesRatesAfterAccountingForPreviousProgress)
{
    auto net = network();
    const auto first = net.initiate_transfer(a, c, 12500);
    net.advance_to(at(25us));
    const auto second = net.initiate_transfer(a, d, 12500);
    EXPECT_EQ(net.next_event(), at(175us));
    net.advance_to(at(175us));
    EXPECT_EQ(net.get_completed_flows(), (std::vector{first}));
    EXPECT_EQ(net.next_event(), at(200us));
    net.advance_to(at(200us));
    EXPECT_EQ(net.get_completed_flows(), (std::vector{second}));
}

TEST(FluidNetworkModelTest, CompletionImmediatelyIncreasesRemainingRates)
{
    auto net = network();
    const auto short_flow = net.initiate_transfer(a, c, 12500);
    const auto long_flow = net.initiate_transfer(a, d, 25000);
    EXPECT_EQ(net.next_event(), at(200us));
    net.advance_to(at(200us));
    EXPECT_EQ(net.get_completed_flows(), (std::vector{short_flow}));
    EXPECT_EQ(net.next_event(), at(300us));
    net.advance_to(at(300us));
    EXPECT_EQ(net.get_completed_flows(), (std::vector{long_flow}));
}

TEST(FluidNetworkModelTest, LongAdvanceProcessesIntermediateEventsInCompletionOrder)
{
    auto net = network();
    const auto longest = net.initiate_transfer(a, c, 37500);
    const auto shortest = net.initiate_transfer(a, d, 12500);
    const auto middle = net.initiate_transfer(a, b, 25000);
    EXPECT_EQ(net.next_event(), at(300us));
    net.advance_to(at(590us));
    EXPECT_EQ(net.get_completed_flows(), (std::vector{shortest, middle}));
    EXPECT_EQ(net.next_event(), at(600us));
    net.advance_to(at(1000us));
    EXPECT_EQ(net.get_completed_flows(), (std::vector{longest}));
    const auto subsequent = net.initiate_transfer(a, c, 12500);
    EXPECT_EQ(net.next_event(), at(1100us));
    net.advance_to(at(1100us));
    EXPECT_EQ(net.get_completed_flows(), (std::vector{subsequent}));
}

TEST(FluidNetworkModelTest, SimultaneousCompletionsPreserveSubmissionOrder)
{
    auto net = network();
    std::vector<FlowId> flows;
    for (int i = 0; i < 10; ++i) flows.push_back(net.initiate_transfer(a, c, 1250));
    net.advance_to(at(100us));
    EXPECT_EQ(net.get_completed_flows(), flows);
    EXPECT_FALSE(net.next_event());
}

TEST(FluidNetworkModelTest, SubTickEventsRedistributeCapacityBeforeTheNextClockTick)
{
    auto net = network({64, 64}, {64, 64}, {64, 64});
    const auto first = net.initiate_transfer(a, c, 1);
    const auto second = net.initiate_transfer(a, d, 3);
    EXPECT_EQ(net.next_event(), at(1ns));
    net.advance_to(at(0ns));
    EXPECT_TRUE(net.get_completed_flows().empty());
    net.advance_to(at(1ns));
    EXPECT_EQ(net.get_completed_flows(), (std::vector{first, second}));
    EXPECT_FALSE(net.next_event());
}

TEST(FluidNetworkModelTest, TinyTransfersAtHighCapacityStillMakeProgress)
{
    auto net = network({1e20, 1e20}, {1e20, 1e20}, {1e20, 1e20});
    const auto flow = net.initiate_transfer(a, c, 1);
    EXPECT_EQ(net.next_event(), at(1ns));
    net.advance_to(at(1ns));
    EXPECT_EQ(net.get_completed_flows(), (std::vector{flow}));
}

TEST(FluidNetworkModelTest, BackgroundResamplingUsesOriginalCapacities)
{
    auto net = network();
    BackgroundLoad half(0.5, 0.5);
    BackgroundLoad none(0, 0);
    for (int operation = 0; operation < 2; ++operation)
    {
        net.sample_background_load(half);
        const auto flow = net.initiate_transfer(a, c, 12500);
        EXPECT_EQ(net.next_event(), at((operation + 1) * 200us));
        EXPECT_THROW(net.sample_background_load(none), std::logic_error);
        net.advance_to(at((operation + 1) * 200us));
        EXPECT_EQ(net.get_completed_flows(), (std::vector{flow}));
    }
    net.sample_background_load(none);
    const auto flow = net.initiate_transfer(a, c, 12500);
    EXPECT_EQ(net.next_event(), at(500us));
    net.advance_to(at(500us));
    EXPECT_EQ(net.get_completed_flows(), (std::vector{flow}));
}

TEST(FluidNetworkModelTest, BackgroundSamplesEachDirectionAndAppliesThePathBottleneck)
{
    const ClusterTopology layout{a, c};
    Network net(layout);
    net.set_rack_capacity(a.rack_id, {1, 10});
    net.set_rack_capacity(c.rack_id, {10, 1});
    net.set_machine_capacity(a, {1, 10});
    net.set_machine_capacity(c, {10, 1});
    BackgroundLoad sampled(0.1, 0.8, 17);
    auto replay = sampled;
    const auto reservations = replay.sample_loads({{1, 10}, {10, 1}, {1, 10}, {10, 1}});
    const double fraction = std::max({reservations[0].outgoing, reservations[1].incoming,
                                      reservations[2].outgoing, reservations[3].incoming});
    net.sample_background_load(sampled);
    const auto flow = net.initiate_transfer(a, c, 12500);
    ASSERT_TRUE(net.next_event());
    const double delay_us = std::chrono::duration<double, std::micro>(
        *net.next_event() - at(0ns)).count();
    EXPECT_NEAR(delay_us, 100 / (1 - fraction), 0.001);
    net.advance_to(*net.next_event());
    EXPECT_EQ(net.get_completed_flows(), (std::vector{flow}));
}

TEST(FluidNetworkModelTest, BackgroundAssignmentDoesNotDependOnRegistrationOrder)
{
    auto first = network();
    const ClusterTopology reversed{d, c, b, a};
    Network second(reversed);
    BackgroundLoad first_load(0, 0.9, 123);
    BackgroundLoad second_load(0, 0.9, 123);
    first.sample_background_load(first_load);
    second.sample_background_load(second_load);
    for (auto [src, dest] : std::vector<std::pair<MachineLocation, MachineLocation>>{
             {a, c}, {b, d}, {c, b}, {a, b}})
    {
        first.initiate_transfer(src, dest, 12500);
        second.initiate_transfer(src, dest, 12500);
    }
    while (first.next_event())
    {
        ASSERT_EQ(first.next_event(), second.next_event());
        const auto time = *first.next_event();
        first.advance_to(time);
        second.advance_to(time);
        EXPECT_EQ(first.get_completed_flows(), second.get_completed_flows());
    }
    EXPECT_FALSE(second.next_event());
}

TEST(FluidNetworkModelTest, RejectsInvalidConfigurationAndEndpoints)
{
    const ClusterTopology layout{a};
    Network net(layout);
    const auto infinity = std::numeric_limits<double>::infinity();
    const auto nan = std::numeric_limits<double>::quiet_NaN();
    for (double invalid : {0.0, -1.0, infinity, nan})
    {
        EXPECT_THROW(net.set_rack_capacity(a.rack_id, {invalid, 1}), std::invalid_argument);
        EXPECT_THROW(net.set_rack_capacity(a.rack_id, {1, invalid}), std::invalid_argument);
    }
    EXPECT_THROW(net.set_machine_capacity(b), std::out_of_range);
    EXPECT_THROW(net.set_rack_capacity(c.rack_id), std::out_of_range);
    EXPECT_THROW(net.set_machine_capacity(a, {0, 1}), std::invalid_argument);
    EXPECT_THROW(net.initiate_transfer(a, b, 1), std::invalid_argument);
    EXPECT_THROW(net.initiate_transfer(b, a, 0), std::invalid_argument);
    EXPECT_THROW(net.initiate_transfer(b, b, 0), std::invalid_argument);
    net.set_machine_capacity(a); // Failed transfers do not lock configuration.
}

TEST(FluidNetworkModelTest, ConfigurationLocksAtFirstSampleOrTransfer)
{
    for (bool sample_first : {true, false})
    {
        auto net = network();
        BackgroundLoad load;
        if (sample_first) net.sample_background_load(load);
        else net.initiate_transfer(a, a, 0);
        EXPECT_THROW(net.set_rack_capacity(RackId{3}), std::logic_error);
        EXPECT_THROW(net.set_machine_capacity({RackId{1}, MachineId{3}}), std::logic_error);
    }
}

TEST(FluidNetworkModelTest, RejectsBackwardTimeWithoutChangingProgress)
{
    auto net = network();
    const auto flow = net.initiate_transfer(a, c, 12500);
    net.advance_to(at(50us));
    EXPECT_THROW(net.advance_to(at(49us)), std::invalid_argument);
    net.advance_to(at(50us));
    EXPECT_EQ(net.next_event(), at(100us));
    net.advance_to(at(100us));
    EXPECT_EQ(net.get_completed_flows(), (std::vector{flow}));
}

TEST(FluidNetworkModelTest, ReportsCompletionBeyondClockRangeWithoutIntegerOverflow)
{
    auto net = network();
    net.advance_to(sim_time::TimePoint::max() - 1ns);
    net.initiate_transfer(a, c, 12500);
    EXPECT_THROW(net.next_event(), std::overflow_error);
    net.advance_to(sim_time::TimePoint::max());
    EXPECT_TRUE(net.get_completed_flows().empty());
}
