#include "placed_extent.h"
#include "src/simulation.h"
#include "src/storage_conditions.h"
#include <gtest/gtest.h>
#include <type_traits>

namespace
{
using namespace std::chrono_literals;
using TimePoint = sim_time::TimePoint;
static_assert(!std::is_convertible_v<OperationId, size_t>);
static_assert(std::is_abstract_v<Event>);

struct Trace
{
    std::vector<Event::EventId> ids;
    std::vector<TimePoint> times;
};

class RecordingEvent final : public Event
{
public:
    RecordingEvent(TimePoint time, EventId id, std::shared_ptr<Trace> trace, bool follow_up = false)
        : Event(time, id), trace_(std::move(trace)), follow_up_(follow_up) {}

    void execute(Simulation &simulation) override
    {
        trace_->ids.push_back(id);
        trace_->times.push_back(simulation.now());
        if (follow_up_)
            simulation.schedule_event<RecordingEvent>(simulation.now(), trace_);
    }

private:
    std::shared_ptr<Trace> trace_;
    bool follow_up_;
};
}

TEST(SimulationTimeTest, ConvertsMicrosecondsAndRejectsInvalidDeadlines)
{
    EXPECT_DOUBLE_EQ(sim_time::to_microseconds(sim_time::from_microseconds(1.5)), 1.5);
    EXPECT_EQ(sim_time::from_microseconds(0), sim_time::Duration::zero());
    EXPECT_THROW(sim_time::from_microseconds(-1), std::invalid_argument);
    EXPECT_THROW(sim_time::from_microseconds(std::numeric_limits<double>::infinity()), std::invalid_argument);
    EXPECT_THROW(sim_time::after_microseconds(TimePoint::max(), 1), std::overflow_error);
}

TEST(SimulationTest, ExecutesOneEventAtATimeAndOrdersFollowUpsAfterExistingTies)
{
    Simulation simulation;
    auto trace = std::make_shared<Trace>();
    const auto early = TimePoint{} + 10us;
    const auto late = TimePoint{} + 20us;
    simulation.schedule_event<RecordingEvent>(late, trace);
    simulation.schedule_event<RecordingEvent>(early, trace, true);
    simulation.schedule_event<RecordingEvent>(early, trace);
    EXPECT_EQ(simulation.now(), TimePoint{});
    EXPECT_TRUE(trace->ids.empty());
    ASSERT_TRUE(simulation.process_next_event());
    ASSERT_EQ(trace->ids.size(), 1u);
    EXPECT_EQ(simulation.now(), early);
    EXPECT_THROW(simulation.schedule_event<RecordingEvent>(TimePoint{}, trace), std::invalid_argument);
    for (int i = 0; i < 3; ++i)
        ASSERT_TRUE(simulation.process_next_event());
    EXPECT_FALSE(simulation.process_next_event());
    EXPECT_EQ(simulation.now(), late);
    EXPECT_EQ(trace->times, (std::vector<TimePoint>{early, early, early, late}));
    EXPECT_EQ(trace->ids, (std::vector<Event::EventId>{{1}, {2}, {3}, {0}}));
}

TEST(SimulationTest, ResetReleasesPendingWorkAndPreservesSequence)
{
    Simulation simulation;
    auto trace = std::make_shared<Trace>();
    simulation.schedule_event<RecordingEvent>(TimePoint{} + 10us, trace);
    ASSERT_TRUE(simulation.process_next_event());
    EXPECT_FALSE(simulation.process_next_event());
    auto pending = std::make_shared<Trace>();
    std::weak_ptr<Trace> observed = pending;
    simulation.schedule_event<RecordingEvent>(simulation.now(), std::move(pending));
    EXPECT_FALSE(observed.expired());
    simulation.reset();
    EXPECT_TRUE(observed.expired());
    EXPECT_EQ(simulation.now(), TimePoint{});
    EXPECT_FALSE(simulation.process_next_event());
    simulation.schedule_event<RecordingEvent>(simulation.now(), trace);
    ASSERT_TRUE(simulation.process_next_event());
    ASSERT_EQ(trace->ids.size(), 2u);
    EXPECT_GT(trace->ids.back(), trace->ids.front());
}

namespace
{
constexpr MachineLocation a{{0}, {0}}, b{{0}, {1}}, c{{0}, {2}};

const ClusterTopology layout{a, b, c};

FluidNetworkModel network()
{
    return FluidNetworkModel(layout);
}

StorageConditions disks(double first = 0, double second = 0)
{
    StorageConditions storage(layout);
    storage.set_machine_info(a, {true, {first}});
    storage.set_machine_info(b, {true, {second}});
    return storage;
}
}

TEST(SimulationTest, NetworkWinsTiesAndImmediateTransfersDrainBeforeQueuedWork)
{
    Simulation sim;
    sim.reset(network());
    auto trace = std::make_shared<Trace>();
    sim.schedule_event<RecordingEvent>(TimePoint{} + 8us, trace);
    std::vector<int> order;
    sim.initiate_transfer(a, b, 1000, [&](Simulation &engine) {
        order.push_back(1);
        engine.initiate_transfer(a, a, 1000, [&](Simulation &) { order.push_back(2); });
        engine.initiate_transfer(b, c, 0, [&](Simulation &) { order.push_back(3); });
    });
    for (size_t i = 1; i <= 3; ++i)
    {
        ASSERT_TRUE(sim.process_next_event());
        EXPECT_EQ(sim.now(), TimePoint{} + 8us);
        EXPECT_EQ(order.size(), i);
        EXPECT_TRUE(trace->ids.empty());
    }
    EXPECT_EQ(order, (std::vector<int>{1, 2, 3}));
    EXPECT_TRUE(sim.process_next_event());
    EXPECT_EQ(trace->times, (std::vector<TimePoint>{TimePoint{} + 8us}));
    EXPECT_FALSE(sim.process_next_event());
}

TEST(SimulationTest, RejectsNoninitialNetworksWithoutDiscardingPendingWork)
{
    Simulation sim;
    auto trace = std::make_shared<Trace>();
    sim.schedule_event<RecordingEvent>(TimePoint{} + 1us, trace);
    auto advanced = network();
    advanced.advance_to(TimePoint{} + 1us);
    EXPECT_THROW(sim.reset(advanced), std::invalid_argument);
    auto busy = network();
    busy.initiate_transfer(a, b, 1);
    EXPECT_THROW(sim.reset(busy), std::invalid_argument);
    auto completed = network();
    completed.initiate_transfer(a, a, 1);
    EXPECT_THROW(sim.reset(completed), std::invalid_argument);
    EXPECT_TRUE(sim.process_next_event());
    EXPECT_EQ(trace->ids.size(), 1u);
}

TEST(DeliveryOperationTest, DeadlinesPreserveDiskAndTransferProgress)
{
    auto storage = disks(0.25);
    DeliveryScheduler scheduler;
    PlacedExtent extent(storage, {b, a});
    auto session = extent.start(scheduler, network());
    const auto id = session.submit(RequestParameters::direct({1})).value();
    for (auto deadline : {2us, 6us, 10us})
    {
        EXPECT_FALSE(scheduler.network_wait_until(TimePoint{} + deadline));
        EXPECT_EQ(scheduler.now(), TimePoint{} + deadline);
    }
    auto result = scheduler.network_wait_until(TimePoint{} + 20us);
    ASSERT_TRUE(result);
    EXPECT_EQ(std::get<RepairResponse>(*result).id, id);
    EXPECT_EQ(scheduler.now(), TimePoint{} + 12us);
}

TEST(DeliveryOperationTest, DeadlineIncludesAllTiedReceptionsOneAtATime)
{
    auto storage = disks(0.25);
    DeliveryScheduler scheduler;
    PlacedExtent extent(storage, {a, a, a});
    auto session = extent.start(scheduler, network());
    auto first = session.submit(RequestParameters::direct({1})).value();
    auto second = session.submit(RequestParameters::direct({2})).value();
    for (auto id : {first, second})
    {
        auto result = scheduler.network_wait_until(TimePoint{} + 4us);
        ASSERT_TRUE(result);
        EXPECT_EQ(std::get<RepairResponse>(*result).id, id);
        EXPECT_EQ(scheduler.now(), TimePoint{} + 4us);
    }
    EXPECT_FALSE(scheduler.network_wait_until(TimePoint{} + 4us));
}

TEST(DeliveryOperationTest, LocalReadsStartAtAcceptanceAndIdleSessionsCanResume)
{
    auto storage = disks(0.25);
    DeliveryScheduler scheduler;
    storage.set_machine_info(b, {true, {0.25}});
    PlacedExtent extent(storage, {a, a, a, b});
    auto session = extent.start(scheduler, network());
    auto first = session.submit(RequestParameters::direct({1})).value();
    const auto second = session.submit(RequestParameters::direct({2})).value();
    EXPECT_FALSE(scheduler.network_try());
    EXPECT_EQ(scheduler.now(), TimePoint{});
    EXPECT_EQ(std::get<RepairResponse>(scheduler.network_wait().value()).id, first);
    EXPECT_EQ(scheduler.now(), TimePoint{} + 4us);
    EXPECT_FALSE(scheduler.network_try());
    EXPECT_EQ(std::get<RepairResponse>(scheduler.network_wait().value()).id, second);
    EXPECT_EQ(scheduler.now(), TimePoint{} + 4us);
    EXPECT_FALSE(scheduler.network_wait());
    ASSERT_TRUE(session.submit(RequestParameters::direct({3})));
    EXPECT_TRUE(scheduler.network_wait());
    EXPECT_EQ(scheduler.now(), TimePoint{} + 16us);
    auto restarted = extent.start(scheduler, network());
    EXPECT_EQ(scheduler.now(), TimePoint{});
    EXPECT_GT(restarted.submit(RequestParameters::direct({1})).value(), first);
}

TEST(DeliveryOperationTest, StaggeredReadsRecomputeBandwidthOnArrivalAndDeparture)
{
    auto storage = disks(0, 0.25);
    DeliveryScheduler scheduler;
    PlacedExtent extent(storage, {c, a, b});
    auto session = extent.start(scheduler, network());
    const auto first = session.submit(RequestParameters::direct({1})).value();
    const auto second = session.submit(RequestParameters::direct({2})).value();
    // At 4us the first transfer has 500 bytes left. Each gets half the
    // incoming link until 12us, then the remaining 500 bytes take 4us.
    EXPECT_EQ(std::get<RepairResponse>(scheduler.network_wait().value()).id, first);
    EXPECT_EQ(scheduler.now(), TimePoint{} + 12us);
    EXPECT_EQ(std::get<RepairResponse>(scheduler.network_wait().value()).id, second);
    EXPECT_EQ(scheduler.now(), TimePoint{} + 16us);
    EXPECT_FALSE(scheduler.network_wait());
}

TEST(DeliveryOperationTest, AllInputsMustArriveAndResponseKeepsRequestOrder)
{
    auto storage = disks(0.125, 1);
    DeliveryScheduler scheduler;
    PlacedExtent extent(storage, {b, a, b});
    auto session = extent.start(scheduler, network());
    ASSERT_TRUE(session.submit(RequestParameters::direct_batch({{1}, {2}})));
    auto result = scheduler.network_wait();
    ASSERT_TRUE(result);
    const auto &response = std::get<DirectShardResponse>(std::get<RepairResponse>(*result).payload);
    EXPECT_EQ(scheduler.now(), TimePoint{} + 16us);
    ASSERT_EQ(response.data.size(), 2u);
    EXPECT_EQ(response.data.front().shard_id, ShardId{1});
    EXPECT_EQ(response.data.back().shard_id, ShardId{2});
    EXPECT_FALSE(scheduler.network_wait());
}

TEST(DeliveryOperationTest, SubtickDiskDelayRoundsUpAndOverflowRejectsSubmission)
{
    auto storage = disks(1e12, 1e-20);
    DeliveryScheduler scheduler;
    PlacedExtent extent(storage, {a, b, a});
    auto session = extent.start(scheduler, network());
    EXPECT_THROW(session.submit(RequestParameters::direct({1})).value(), std::overflow_error);
    EXPECT_FALSE(scheduler.network_wait());
    ASSERT_TRUE(session.submit(RequestParameters::direct({2})));
    EXPECT_TRUE(scheduler.network_wait());
    EXPECT_EQ(scheduler.now(), TimePoint{} + sim_time::Duration{1});
}

TEST(DeliveryOperationTest, FailedInputCannotPublishAgainWhenOtherTransfersFinish)
{
    auto storage = disks();
    const ClusterTopology partial{a, c};
    DeliveryScheduler scheduler;
    FluidNetworkModel net(partial);
    PlacedExtent extent(storage, {c, a, b});
    auto session = extent.start(scheduler, std::move(net));
    // The first transfer is in flight when the second encounters a missing node.
    const auto id = session.submit(RequestParameters::direct_batch({{1}, {2}})).value();
    const auto result = scheduler.network_wait();
    ASSERT_TRUE(result);
    const auto &failure = std::get<OperationOutcome>(*result);
    EXPECT_EQ(failure.id, id);
    EXPECT_EQ(failure.phase, Operation::Phase::failed);
    EXPECT_EQ(scheduler.now(), TimePoint{});
    EXPECT_FALSE(scheduler.network_wait());
    EXPECT_EQ(scheduler.now(), TimePoint{});
}

TEST(DeliveryOperationTest, ComputationWithoutHelpersStartsAtSubmissionTime)
{
    auto storage = disks();
    DeliveryScheduler scheduler(5us);
    PlacedExtent extent(storage, {a});
    auto session = extent.start(scheduler, network());
    int calls = 0;
    ASSERT_TRUE(session.submit(RequestParameters::direct({}, [&](auto, auto) {
        ++calls;
        return true;
    }, 0)));
    EXPECT_EQ(calls, 0);
    EXPECT_FALSE(scheduler.network_try());
    EXPECT_TRUE(scheduler.network_wait());
    EXPECT_EQ(calls, 1);
    EXPECT_EQ(scheduler.now(), TimePoint{} + 5us);
}

TEST(DeliveryOperationTest, LocalFailureIsTimedAndIdWaitPreservesRepairResponses)
{
    auto storage = disks();
    DeliveryScheduler scheduler(10us);
    PlacedExtent extent(storage, {c, a});
    auto session = extent.start(scheduler, network());
    auto repair = session.submit(RequestParameters::direct({1})).value();
    auto request = detail::ResolvedRequest::computation([&](auto inputs, auto) {
        EXPECT_TRUE(inputs.empty());
        EXPECT_THROW(scheduler.network_wait(), std::logic_error);
        EXPECT_THROW(scheduler.network_wait(repair), std::logic_error);
        EXPECT_THROW(scheduler.network_wait_until(TimePoint{} + 20us), std::logic_error);
        return false;
    });
    auto id = scheduler.request(std::move(request));
    auto outcome = scheduler.network_wait(id);
    EXPECT_EQ(outcome.phase, Operation::Phase::failed);
    EXPECT_EQ(outcome.completed_at, TimePoint{} + 10us);
    EXPECT_FALSE(outcome.error);
    EXPECT_EQ(scheduler.network_wait(repair).completed_at, TimePoint{} + 8us);
    EXPECT_EQ(scheduler.now(), TimePoint{} + 10us);
    EXPECT_EQ(std::get<RepairResponse>(scheduler.network_try().value()).id, repair);
    EXPECT_FALSE(scheduler.network_wait());
    scheduler.start(network(), storage);
    EXPECT_THROW(scheduler.network_wait(id), std::out_of_range);
}

TEST(DeliveryOperationTest, CancellationReleasesStorageAndSkipsFutureDiskDeadline)
{
    auto storage = disks(0.25);
    DeliveryScheduler scheduler;
    PlacedExtent extent(storage, {c, a});
    auto session = extent.start(scheduler, network());
    auto input = extent.data.shard({1});
    const auto owners = input.use_count();
    auto id = session.submit(RequestParameters::direct({1})).value();
    EXPECT_GT(input.use_count(), owners);
    scheduler.cancel(id);
    scheduler.cancel(id);
    EXPECT_EQ(input.use_count(), owners);
    EXPECT_EQ(scheduler.network_wait(id).phase, Operation::Phase::cancelled);
    EXPECT_EQ(std::get<OperationOutcome>(scheduler.network_try().value()).id, id);
    EXPECT_FALSE(scheduler.network_wait());
    EXPECT_EQ(scheduler.now(), TimePoint{});
}

TEST(DeliveryOperationTest, CancellingOneTransferRestoresBandwidthForTheOther)
{
    auto storage = disks();
    DeliveryScheduler scheduler(4us);
    PlacedExtent extent(storage, {c, a, b});
    auto session = extent.start(scheduler, network());
    auto first = session.submit(RequestParameters::direct({1})).value();
    auto second = session.submit(RequestParameters::direct({2})).value();
    auto timer = scheduler.request(detail::ResolvedRequest::computation([](auto, auto) { return true; }));
    EXPECT_EQ(scheduler.network_wait(timer).phase, Operation::Phase::succeeded);
    scheduler.cancel(first);
    EXPECT_EQ(scheduler.network_wait(first).completed_at, TimePoint{} + 4us);
    EXPECT_EQ(scheduler.network_wait(second).completed_at, TimePoint{} + 10us);
    EXPECT_EQ(std::get<OperationOutcome>(scheduler.network_try().value()).id, first);
    EXPECT_EQ(std::get<RepairResponse>(scheduler.network_try().value()).id, second);
    EXPECT_FALSE(scheduler.network_wait());
}

TEST(DeliveryOperationTest, CancelAfterComputationSkipsCompletionAndOutput)
{
    auto storage = disks(0, 0.25);
    DeliveryScheduler scheduler(12us);
    PlacedExtent extent(storage, {b, a, b});
    auto session = extent.start(scheduler, network());
    int calls = 0;
    auto request = RequestParameters::aggregated({{1}}, [&](auto, auto) {
        ++calls;
        return true;
    });
    auto id = session.submit(std::move(request)).value();
    auto other = session.submit(RequestParameters::direct({2})).value();
    EXPECT_EQ(std::get<RepairResponse>(scheduler.network_wait().value()).id, other);
    EXPECT_EQ(calls, 1);
    scheduler.cancel(id);
    EXPECT_EQ(std::get<OperationOutcome>(scheduler.network_wait().value()).phase, Operation::Phase::cancelled);
    EXPECT_FALSE(scheduler.network_wait());
    EXPECT_EQ(scheduler.now(), TimePoint{} + 4us);
}

TEST(SimulationTest, CancelUndispatchedLocalCompletionAndRejectRecursiveSteps)
{
    Simulation simulation;
    simulation.reset(network());
    auto id = simulation.initiate_transfer(a, a, 1, [](Simulation &) { ADD_FAILURE(); });
    EXPECT_TRUE(simulation.cancel_transfer(id));
    simulation.initiate_transfer(b, b, 1, [](Simulation &engine) {
        EXPECT_THROW(engine.process_next_event(), std::logic_error);
    });
    EXPECT_TRUE(simulation.process_next_event());
    EXPECT_FALSE(simulation.process_next_event());
}

TEST(DeliverySessionTest, CancellationPreservesPublishedResultsAndStopsPendingWork)
{
    auto storage = disks(0, 0.25);
    DeliveryScheduler scheduler(12us);
    storage.set_machine_info(c, {true, {0.125}});
    PlacedExtent extent(storage, {b, a, b, c});
    auto session = extent.start(scheduler, network());
    const auto computation = scheduler.request(detail::ResolvedRequest::computation(
        [](auto, auto) { return true; }));
    auto input = extent.data.shard({1});
    const auto owners = input.use_count();
    const auto active = session.submit(RequestParameters::direct({1})).value();
    const auto published = session.submit(RequestParameters::direct({2})).value();
    auto delayed = RequestParameters::direct({{3}}, [](auto, auto) {
        ADD_FAILURE() << "Cancelled disk read started computation";
        return true;
    });
    const auto pending = session.submit(std::move(delayed)).value();
    EXPECT_EQ(scheduler.network_wait(published).phase, Operation::Phase::succeeded);
    EXPECT_EQ(scheduler.now(), TimePoint{} + 4us);
    EXPECT_GT(input.use_count(), owners);

    scheduler.cancel();
    scheduler.cancel();
    EXPECT_EQ(input.use_count(), owners);
    EXPECT_THROW(session.submit(RequestParameters::direct({1})), std::logic_error);
    for (auto id : {computation, active, pending})
    {
        const auto outcome = scheduler.network_wait(id);
        EXPECT_EQ(outcome.phase, Operation::Phase::cancelled);
        EXPECT_EQ(outcome.completed_at, TimePoint{} + 4us);
    }
    EXPECT_EQ(scheduler.network_wait(published).phase, Operation::Phase::succeeded);
    EXPECT_EQ(std::get<RepairResponse>(scheduler.network_try().value()).id, published);
    for (auto id : {active, pending})
        EXPECT_EQ(std::get<OperationOutcome>(scheduler.network_wait().value()).id, id);
    EXPECT_FALSE(scheduler.network_wait());
    EXPECT_EQ(scheduler.now(), TimePoint{} + 4us);

    auto restarted = extent.start(scheduler, network());
    EXPECT_EQ(scheduler.now(), TimePoint{});
    EXPECT_THROW(scheduler.network_wait(computation), std::out_of_range);
    const auto next = restarted.submit(RequestParameters::direct({1})).value();
    EXPECT_GT(next, pending);
    EXPECT_EQ(std::get<RepairResponse>(scheduler.network_wait().value()).id, next);
    EXPECT_FALSE(scheduler.network_wait());
    EXPECT_EQ(scheduler.now(), TimePoint{} + 8us);
}

TEST(DeliverySessionTest, IndependentComputationsOverlapAndDependentWorkWaits)
{
    auto storage = disks();
    DeliveryScheduler scheduler(10us);
    PlacedExtent extent(storage, {c, a});
    auto session = extent.start(scheduler, network());
    std::vector<TimePoint> starts;
    auto compute = [&](auto, auto) {
        starts.push_back(scheduler.now());
        return true;
    };
    const auto first = scheduler.request(detail::ResolvedRequest::computation(compute));
    const auto second = scheduler.request(detail::ResolvedRequest::computation(compute));
    const auto repair = session.submit(RequestParameters::direct({1})).value();

    ASSERT_EQ(scheduler.network_wait(second).phase, Operation::Phase::succeeded);
    EXPECT_EQ(scheduler.now(), TimePoint{} + 10us);
    EXPECT_EQ(scheduler.network_wait(first).completed_at, TimePoint{} + 10us);
    EXPECT_EQ(scheduler.network_wait(repair).completed_at, TimePoint{} + 8us);
    EXPECT_EQ(std::get<RepairResponse>(scheduler.network_try().value()).id, repair);

    const auto dependent = scheduler.request(detail::ResolvedRequest::computation(compute));
    EXPECT_EQ(scheduler.network_wait(dependent).completed_at, TimePoint{} + 20us);
    EXPECT_EQ(starts, (std::vector<TimePoint>{TimePoint{}, TimePoint{}, TimePoint{} + 10us}));
    EXPECT_FALSE(scheduler.network_wait());
}

TEST(ComputationDurationTest, RejectsNegativeDuration)
{
    EXPECT_THROW(DeliveryScheduler(-1us), std::invalid_argument);
}

TEST(ComputationDurationTest, AggregateOutputTransferWaitsForSimulatedCompletion)
{
    auto storage = disks(0, 0.25);
    DeliveryScheduler scheduler(10us);
    PlacedExtent extent(storage, {b, a, b});
    auto session = extent.start(scheduler, network());
    int calls = 0;
    auto request = RequestParameters::aggregated({{1}}, [&](auto, auto outputs) {
        ++calls;
        outputs[0][0] = 42;
        return true;
    });
    const auto first = session.submit(std::move(request)).value();
    const auto second = session.submit(RequestParameters::direct({2})).value();
    EXPECT_EQ(std::get<RepairResponse>(scheduler.network_wait().value()).id, second);
    EXPECT_EQ(calls, 1);
    EXPECT_EQ(scheduler.now(), TimePoint{} + 4us);
    EXPECT_FALSE(scheduler.network_try());
    const auto result = scheduler.network_wait();
    ASSERT_TRUE(result);
    const auto &response = std::get<RepairResponse>(*result);
    EXPECT_EQ(response.id, first);
    EXPECT_EQ(std::get<AggregateResponse>(response.payload).data.front()[0], 42);
    EXPECT_EQ(scheduler.now(), TimePoint{} + 18us);
    EXPECT_FALSE(scheduler.network_wait());
}

TEST(ComputationDurationTest, FailureArrivesAtCompletionWithoutAnOutputTransfer)
{
    auto storage = disks();
    DeliveryScheduler scheduler(12us);
    PlacedExtent extent(storage, {b, a});
    auto session = extent.start(scheduler, network());
    const auto id = session.submit(RequestParameters::aggregated({{1}}, [](auto, auto) -> bool {
        throw std::runtime_error("compute failed");
    })).value();
    const auto result = scheduler.network_wait();
    ASSERT_TRUE(result);
    const auto &failure = std::get<OperationOutcome>(*result);
    EXPECT_EQ(failure.id, id);
    EXPECT_EQ(failure.phase, Operation::Phase::failed);
    EXPECT_EQ(failure.completed_at, TimePoint{} + 12us);
    ASSERT_TRUE(failure.error);
    EXPECT_THROW(std::rethrow_exception(failure.error), std::runtime_error);
    EXPECT_FALSE(scheduler.network_wait());
    EXPECT_EQ(scheduler.now(), TimePoint{} + 12us);
}

TEST(DiscreteEventOwnershipTest, DirectShardOutlivesResponseAndReleasesBeforeScheduler)
{
    DeliveryScheduler scheduler;
    auto conditions = disks();
    std::weak_ptr<const std::byte[]> observed;
    std::optional<RepairResponse> response;
    {
        PlacedExtent extent(conditions, {a, a}, 1, 42);
        auto session = extent.start(scheduler, network());
        observed = extent.data.shard({1});
        ASSERT_TRUE(session.submit(RequestParameters::direct({1})));
        response = session.receive();
    }
    ASSERT_TRUE(response);
    {
        auto helper = std::get<DirectShardResponse>(response->payload).data.at(0);
        response.reset();
        ASSERT_FALSE(observed.expired());
        EXPECT_EQ(helper.data(), observed.lock().get());
        EXPECT_EQ(helper.shard_size, 1u);
        ASSERT_EQ(helper.view().size(), 1u);
        EXPECT_EQ(helper.view().front(), std::byte{42});
    }
    EXPECT_TRUE(observed.expired());
}

TEST(DiscreteEventOwnershipTest, ComputedResponseRetainsOnlyOutputAfterRequestDestruction)
{
    std::weak_ptr<const std::byte[]> input;
    std::weak_ptr<const uint8_t[]> output;
    std::optional<RepairResponse> response;
    {
        auto storage = disks();
        DeliveryScheduler scheduler;
        PlacedExtent extent(storage, {a, a}, 1);
        auto session = extent.start(scheduler, network());
        input = extent.data.shard({1});
        ASSERT_TRUE(session.submit(RequestParameters::direct({{1}}, [](auto inputs, auto outputs) {
            outputs[0][0] = inputs[0][0] + 1;
            return true;
        })));
        response = session.receive();
        ASSERT_TRUE(response);
        output = std::get<AggregateResponse>(response->payload).data.at(0);
    }
    EXPECT_TRUE(input.expired());
    ASSERT_FALSE(output.expired());
    const auto &aggregate = std::get<AggregateResponse>(response->payload);
    EXPECT_EQ(aggregate.shard_size, 1u);
    EXPECT_EQ(aggregate.data.front()[0], 1);
    response.reset();
    EXPECT_TRUE(output.expired());
}
