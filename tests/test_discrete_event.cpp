#include "src/delivery_scheduler.h"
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
    storage.set_machine_info(a, {true, first});
    storage.set_machine_info(b, {true, second});
    return storage;
}

RequestParameters placed(RequestParameters request, std::vector<MachineLocation> sources,
                         MachineLocation destination, std::optional<MachineLocation> aggregation = {})
{
    request.sources = std::move(sources);
    request.reconstruction = destination;
    request.aggregation = aggregation;
    return request;
}

RequestParameters direct(size_t id, size_t bytes = 1000)
{
    auto request = RequestParameters::direct(a.rack_id, ShardId{id});
    request.shard_size = bytes;
    request.inputs.push_back(std::make_shared<uint8_t[]>(bytes));
    return request;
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
    scheduler.start(network(), storage);
    const auto id = scheduler.request(placed(direct(1), {a}, b));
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
    scheduler.start(network(), storage);
    auto first = scheduler.request(placed(direct(1), {a}, a));
    auto second = scheduler.request(placed(direct(2), {a}, a));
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
    scheduler.start(network(), storage);
    auto first = scheduler.request(placed(direct(1), {a}, a));
    const auto second = scheduler.request(placed(direct(2), {a}, a));
    EXPECT_FALSE(scheduler.network_try());
    EXPECT_EQ(scheduler.now(), TimePoint{});
    EXPECT_EQ(std::get<RepairResponse>(scheduler.network_wait().value()).id, first);
    EXPECT_EQ(scheduler.now(), TimePoint{} + 4us);
    EXPECT_FALSE(scheduler.network_try());
    EXPECT_EQ(std::get<RepairResponse>(scheduler.network_wait().value()).id, second);
    EXPECT_EQ(scheduler.now(), TimePoint{} + 4us);
    EXPECT_FALSE(scheduler.network_wait());
    scheduler.request(placed(direct(3), {a}, b));
    EXPECT_TRUE(scheduler.network_wait());
    EXPECT_EQ(scheduler.now(), TimePoint{} + 16us);
    scheduler.start(network(), storage);
    EXPECT_EQ(scheduler.now(), TimePoint{});
    EXPECT_GT(scheduler.request(placed(direct(4), {a}, a)), first);
}

TEST(DeliveryOperationTest, StaggeredReadsRecomputeBandwidthOnArrivalAndDeparture)
{
    auto storage = disks(0, 0.25);
    DeliveryScheduler scheduler;
    scheduler.start(network(), storage);
    const auto first = scheduler.request(placed(direct(1), {a}, c));
    const auto second = scheduler.request(placed(direct(2), {b}, c));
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
    scheduler.start(network(), storage);
    auto request = direct(1);
    request.shard_ids.push_back({2});
    request.inputs.push_back(std::make_shared<uint8_t[]>(1000));
    scheduler.request(placed(std::move(request), {a, b}, b));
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
    scheduler.start(network(), storage);
    EXPECT_THROW(scheduler.request(placed(direct(1), {b}, b)), std::overflow_error);
    EXPECT_FALSE(scheduler.network_wait());
    scheduler.request(placed(direct(2), {a}, a));
    EXPECT_TRUE(scheduler.network_wait());
    EXPECT_EQ(scheduler.now(), TimePoint{} + sim_time::Duration{1});
}

TEST(DeliveryOperationTest, FailedInputCannotPublishAgainWhenOtherTransfersFinish)
{
    auto storage = disks();
    const ClusterTopology partial{a, c};
    DeliveryScheduler scheduler;
    FluidNetworkModel net(partial);
    scheduler.start(std::move(net), storage);
    auto request = direct(1);
    request.shard_ids.push_back({2});
    request.inputs.push_back(std::make_shared<uint8_t[]>(1000));
    // The first transfer is in flight when the second encounters a missing node.
    const auto id = scheduler.request(placed(std::move(request), {a, b}, c));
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
    scheduler.start(network(), storage);
    RequestParameters request{RequestMode::direct, a.rack_id, {}, {}, {}};
    int calls = 0;
    request.compute = [&](auto, auto) { ++calls; return true; };
    scheduler.request(placed(std::move(request), {}, a));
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
    scheduler.start(network(), storage);
    auto repair = scheduler.request(placed(direct(1), {a}, c));
    auto request = RequestParameters::computation([&](auto inputs, auto) {
        EXPECT_EQ(inputs.front().size(), 7u);
        EXPECT_THROW(scheduler.network_wait(), std::logic_error);
        EXPECT_THROW(scheduler.network_wait(repair), std::logic_error);
        EXPECT_THROW(scheduler.network_wait_until(TimePoint{} + 20us), std::logic_error);
        return false;
    });
    request.inputs.push_back(std::make_shared<uint8_t[]>(7));
    request.shard_size = 7;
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
    scheduler.start(network(), storage);
    auto request = direct(1);
    std::weak_ptr<const uint8_t[]> input = request.inputs.front();
    auto id = scheduler.request(placed(std::move(request), {a}, c));
    scheduler.cancel(id);
    scheduler.cancel(id);
    EXPECT_TRUE(input.expired());
    EXPECT_EQ(scheduler.network_wait(id).phase, Operation::Phase::cancelled);
    EXPECT_EQ(std::get<OperationOutcome>(scheduler.network_try().value()).id, id);
    EXPECT_FALSE(scheduler.network_wait());
    EXPECT_EQ(scheduler.now(), TimePoint{});
}

TEST(DeliveryOperationTest, CancellingOneTransferRestoresBandwidthForTheOther)
{
    auto storage = disks();
    DeliveryScheduler scheduler(4us);
    scheduler.start(network(), storage);
    auto first = scheduler.request(placed(direct(1), {a}, c));
    auto second = scheduler.request(placed(direct(2), {b}, c));
    auto timer = scheduler.request(RequestParameters::computation([](auto, auto) { return true; }));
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
    scheduler.start(network(), storage);
    int calls = 0;
    auto request = RequestParameters::aggregated(a.rack_id, {{1}}, 1000, [&](auto, auto) {
        ++calls;
        return true;
    });
    request.inputs.push_back(std::make_shared<uint8_t[]>(1000));
    auto id = scheduler.request(placed(std::move(request), {a}, c, a));
    auto other = scheduler.request(placed(direct(2), {b}, b));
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
    scheduler.start(network(), storage);
    const auto computation = scheduler.request(RequestParameters::computation(
        [](auto, auto) { return true; }));
    auto transfer = direct(1);
    std::weak_ptr<const uint8_t[]> input = transfer.inputs.front();
    const auto active = scheduler.request(placed(std::move(transfer), {a}, c));
    const auto published = scheduler.request(placed(direct(2), {b}, b));
    auto delayed = direct(3, 2000);
    delayed.compute = [](auto, auto) {
        ADD_FAILURE() << "Cancelled disk read started computation";
        return true;
    };
    const auto pending = scheduler.request(placed(std::move(delayed), {b}, b));
    EXPECT_EQ(scheduler.network_wait(published).phase, Operation::Phase::succeeded);
    EXPECT_EQ(scheduler.now(), TimePoint{} + 4us);
    EXPECT_FALSE(input.expired());

    scheduler.cancel();
    scheduler.cancel();
    EXPECT_TRUE(input.expired());
    EXPECT_THROW(scheduler.request(placed(direct(4), {a}, a)), std::logic_error);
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

    scheduler.start(network(), storage);
    EXPECT_EQ(scheduler.now(), TimePoint{});
    EXPECT_THROW(scheduler.network_wait(computation), std::out_of_range);
    const auto next = scheduler.request(placed(direct(5), {a}, c));
    EXPECT_GT(next, pending);
    EXPECT_EQ(std::get<RepairResponse>(scheduler.network_wait().value()).id, next);
    EXPECT_FALSE(scheduler.network_wait());
    EXPECT_EQ(scheduler.now(), TimePoint{} + 8us);
}

TEST(DeliverySessionTest, IndependentComputationsOverlapAndDependentWorkWaits)
{
    auto storage = disks();
    DeliveryScheduler scheduler(10us);
    scheduler.start(network(), storage);
    std::vector<TimePoint> starts;
    auto compute = [&](auto, auto) {
        starts.push_back(scheduler.now());
        return true;
    };
    const auto first = scheduler.request(RequestParameters::computation(compute));
    const auto second = scheduler.request(RequestParameters::computation(compute));
    const auto repair = scheduler.request(placed(direct(1), {a}, c));

    ASSERT_EQ(scheduler.network_wait(second).phase, Operation::Phase::succeeded);
    EXPECT_EQ(scheduler.now(), TimePoint{} + 10us);
    EXPECT_EQ(scheduler.network_wait(first).completed_at, TimePoint{} + 10us);
    EXPECT_EQ(scheduler.network_wait(repair).completed_at, TimePoint{} + 8us);
    EXPECT_EQ(std::get<RepairResponse>(scheduler.network_try().value()).id, repair);

    const auto dependent = scheduler.request(RequestParameters::computation(compute));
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
    scheduler.start(network(), storage);
    auto request = direct(1);
    request.mode = RequestMode::aggregated;
    request.outputs.push_back(std::make_shared<uint8_t[]>(request.shard_size));
    int calls = 0;
    request.compute = [&](auto, auto outputs) {
        ++calls;
        outputs[0][0] = 42;
        return true;
    };
    const auto first = scheduler.request(placed(std::move(request), {a}, c, a));
    const auto second = scheduler.request(placed(direct(2), {b}, b));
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
    scheduler.start(network(), storage);
    auto request = direct(1);
    request.mode = RequestMode::aggregated;
    request.outputs.push_back(std::make_shared<uint8_t[]>(request.shard_size));
    request.compute = [](auto, auto) -> bool { throw std::runtime_error("compute failed"); };
    const auto id = scheduler.request(placed(std::move(request), {a}, b, a));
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
    scheduler.start(network(), conditions);
    auto storage = std::make_shared<uint8_t[]>(1);
    storage[0] = 42;
    const auto *original = reinterpret_cast<const std::byte *>(storage.get());
    std::weak_ptr<uint8_t[]> observed = storage;
    auto request = RequestParameters::direct(a.rack_id, ShardId{0});
    request.shard_size = 1;
    request.inputs = {storage};
    scheduler.request(placed(std::move(request), {a}, a));
    storage.reset();
    auto response = scheduler.network_wait();
    ASSERT_TRUE(response);
    {
        auto helper = std::get<DirectShardResponse>(std::get<RepairResponse>(*response).payload).data.at(0);
        response.reset();
        ASSERT_FALSE(observed.expired());
        EXPECT_EQ(helper.data(), original);
        EXPECT_EQ(helper.shard_size, 1u);
        ASSERT_EQ(helper.view().size(), 1u);
        EXPECT_EQ(helper.view().front(), std::byte{42});
    }
    EXPECT_TRUE(observed.expired());
}

TEST(DiscreteEventOwnershipTest, ComputedResponseRetainsOnlyOutputAfterRequestDestruction)
{
    std::weak_ptr<const uint8_t[]> input, output;
    std::optional<RepairResponse> response;
    {
        auto request = direct(1, 1);
        input = request.inputs.front();
        request.outputs.push_back(std::make_shared<uint8_t[]>(1));
        output = request.outputs.front();
        request.compute = [](auto inputs, auto outputs) { outputs[0][0] = inputs[0][0] + 1; return true; };
        request.compute(request.views(request.inputs), request.views(request.outputs));
        response = make_repair_response(OperationId{1}, request);
    }
    EXPECT_TRUE(input.expired());
    ASSERT_FALSE(output.expired());
    const auto &aggregate = std::get<AggregateResponse>(response->payload);
    EXPECT_EQ(aggregate.shard_size, 1u);
    EXPECT_EQ(aggregate.data.front()[0], 1);
    response.reset();
    EXPECT_TRUE(output.expired());
}
