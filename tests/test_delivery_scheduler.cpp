#include "placed_extent.h"
#include "src/shard_placement.h"
#include <type_traits>
#include <algorithm>
#include <stdexcept>
#include <gtest/gtest.h>

namespace
{
    using namespace std::chrono_literals;
    constexpr MachineLocation a{RackId{1}, MachineId{1}};
    constexpr MachineLocation b{RackId{1}, MachineId{2}};
    constexpr MachineLocation c{RackId{2}, MachineId{1}};

    const ClusterTopology layout{a, b, c};

    FluidNetworkModel network(double speed = 1)
    {
        return FluidNetworkModel(layout, {speed, speed}, {speed, speed});
    }
}

class SchedulerDeliveryTest : public ::testing::Test
{
protected:
    Cluster cluster{layout};
    DeliveryScheduler scheduler{5us};
};

TEST_F(SchedulerDeliveryTest, InvalidDiskDeadlinesPublishNoWorkOrIds)
{
    scheduler.start(network());
    auto computation = detail::ResolvedRequest::computation([](auto, auto) { return true; });
    computation.disk_delays = {0us};
    EXPECT_THROW(scheduler.request(computation), std::invalid_argument);

    detail::ResolvedRequest read{
        .parameters = RequestParameters::direct_batch({{0}, {1}}),
        .sources = {a, a},
        .disk_delays = {0us},
        .reconstruction = a,
        .inputs = {std::make_shared<uint8_t[]>(1), std::make_shared<uint8_t[]>(1)},
        .shard_size = 1
    };
    EXPECT_THROW(scheduler.request(read), std::invalid_argument);
    read.disk_delays = {1us, sim_time::Microseconds::max()};
    EXPECT_THROW(scheduler.request(read), std::overflow_error);
    EXPECT_FALSE(scheduler.network_wait());
    EXPECT_EQ(scheduler.now(), sim_time::TimePoint{});

    read.disk_delays = {0us, 0us};
    const auto id = scheduler.request(read);
    EXPECT_EQ(id, OperationId{0});
    EXPECT_FALSE(scheduler.network_try());
    EXPECT_EQ(scheduler.network_wait(id).completed_at, sim_time::TimePoint{});
}

TEST_F(SchedulerDeliveryTest, SharedReadDropsIdOutcomesAndUnconsumedResponses)
{
    ReplicaCode code(1, 2);
    EncodedExtent data(code, 8);
    place_extent(cluster, {0}, Placement{a, c});
    Availability availability(cluster.topology());
    UniformMachineSelection selection(42);
    std::mt19937_64 disks(47);
    scheduler.start(FluidNetworkModel(cluster.topology()));
    const auto read = [&] {
        return RepairSession(data, {0}, {0}, cluster, availability, scheduler, selection, disks);
    };
    OperationId previous{};
    {
        auto session = read();
        previous = session.submit(RequestParameters::direct({1})).value();
        EXPECT_EQ(session.network_wait(previous).phase, Operation::Phase::succeeded);
    }
    const auto finished = scheduler.now();
    auto next = read();
    EXPECT_EQ(next.now(), finished);
    EXPECT_FALSE(next.network_try());
    EXPECT_THROW(next.network_wait(previous), std::out_of_range);
    const auto current = next.submit(RequestParameters::direct({0})).value();
    EXPECT_GT(current, previous);
    EXPECT_EQ(next.receive().value().id, current);
}

TEST_F(SchedulerDeliveryTest, IdleWaitAdvancesWithoutRewinding)
{
    scheduler.start(network());
    EXPECT_FALSE(scheduler.network_wait_until(sim_time::TimePoint::min()));
    EXPECT_EQ(scheduler.now(), sim_time::TimePoint{});
    EXPECT_FALSE(scheduler.network_wait_until(sim_time::TimePoint{} + 7us));
    EXPECT_FALSE(scheduler.network_wait_until(sim_time::TimePoint{} + 3us));
    EXPECT_EQ(scheduler.now(), sim_time::TimePoint{} + 7us);
}

TEST_F(SchedulerDeliveryTest, TimeoutDuringComputationPreservesQueuedResultForPastDeadline)
{
    PlacedExtent extent(cluster, {a}, 1);
    auto session = extent.start(scheduler);
    auto request = RequestParameters::direct({}, [](auto, auto) { return true; }, 0);
    auto id = session.submit(std::move(request)).value();
    EXPECT_FALSE(scheduler.network_wait_until(sim_time::TimePoint{} + 2us));
    EXPECT_EQ(scheduler.now(), sim_time::TimePoint{} + 2us);
    EXPECT_EQ(scheduler.network_wait(id).completed_at, sim_time::TimePoint{} + 5us);
    auto result = scheduler.network_wait_until(sim_time::TimePoint{} + 1us);
    ASSERT_TRUE(result);
    EXPECT_EQ(std::get<RepairResponse>(*result).id, id);
    EXPECT_EQ(scheduler.now(), sim_time::TimePoint{} + 5us);
}

TEST_F(SchedulerDeliveryTest, EmptySessionsAndLifecycleValidation)
{
    auto request = detail::ResolvedRequest::computation([](auto, auto) { return true; });
    EXPECT_THROW(scheduler.request(request), std::logic_error);

    scheduler.start(network());
    EXPECT_FALSE(scheduler.network_wait());
    const auto id = scheduler.request(request);
    EXPECT_THROW(scheduler.start(network()), std::logic_error);
    EXPECT_EQ(scheduler.network_wait(id).phase, Operation::Phase::succeeded);
    scheduler.cancel();
    EXPECT_THROW(scheduler.request(request), std::logic_error);

    scheduler.start(network());
    EXPECT_FALSE(scheduler.network_try());
    EXPECT_THROW(scheduler.network_wait(id), std::out_of_range);
    EXPECT_GT(scheduler.request(request), id);
}

TEST_F(SchedulerDeliveryTest, DirectTransferPublishesSharedInputAfterArrival)
{
    PlacedExtent extent(cluster, {c, a}, 12500, 42);
    auto session = extent.start(scheduler);
    auto input = extent.data.shard({1});
    const auto id = session.submit(RequestParameters::direct({1})).value();
    EXPECT_FALSE(scheduler.network_try());
    EXPECT_EQ(scheduler.now(), sim_time::TimePoint{});

    const auto result = scheduler.network_wait();
    ASSERT_TRUE(result);
    // 12,500 bytes at 1 kilobit per microsecond.
    EXPECT_EQ(scheduler.now(), sim_time::TimePoint{} + 100us);
    const auto &response = std::get<RepairResponse>(*result);
    EXPECT_EQ(response.id, id);
    const auto &data = std::get<DirectShardResponse>(response.payload).data;
    ASSERT_EQ(data.size(), 1u);
    EXPECT_EQ(data.front().data(), input.get());
    EXPECT_EQ(data.front().view()[0], std::byte{42});
    EXPECT_FALSE(scheduler.network_wait());
}

TEST_F(SchedulerDeliveryTest, DirectBatchPreservesOperationAndShardIdsWithoutCopying)
{
    PlacedExtent extent(cluster, {c, a, b}, 2, 78);
    auto session = extent.start(scheduler);
    auto first = extent.data.shard({2});
    auto second = extent.data.shard({1});
    const auto id = session.submit(RequestParameters::direct_batch({{2}, {1}})).value();
    const auto result = scheduler.network_wait();
    ASSERT_TRUE(result);
    const auto &response = std::get<RepairResponse>(*result);
    EXPECT_EQ(response.id, id);
    const auto &batch = std::get<DirectShardResponse>(response.payload);
    const auto &data = batch.data;
    ASSERT_EQ(data.size(), 2u);
    EXPECT_EQ(batch.shard_size, 2u);
    EXPECT_EQ(data[0].shard_id, ShardId{2});
    EXPECT_EQ(data[1].shard_id, ShardId{1});
    EXPECT_EQ(data[0].data(), first.get());
    EXPECT_EQ(data[1].data(), second.get());
    EXPECT_EQ(data[1].view()[1], std::byte{78});
}

TEST_F(SchedulerDeliveryTest, AggregationWaitsForAllInputsThenTransfersOutput)
{
    PlacedExtent extent(cluster, {c, a, b}, 12500, 1);
    auto session = extent.start(scheduler);
    int calls = 0;
    auto request = RequestParameters::aggregated({{1}, {2}},
        [&](auto inputs, auto outputs) {
            ++calls;
            EXPECT_EQ(scheduler.now(), sim_time::TimePoint{} + 100us);
            EXPECT_EQ(inputs[0][0], 1);
            EXPECT_EQ(inputs[1][0], 1);
            std::ranges::fill(outputs[0], inputs[0][0] + inputs[1][0]);
            return true;
        });
    ASSERT_TRUE(session.submit(std::move(request)));
    const auto result = scheduler.network_wait();
    ASSERT_TRUE(result);
    EXPECT_EQ(scheduler.now(), sim_time::TimePoint{} + 205us);
    const auto &response = std::get<RepairResponse>(*result);
    const auto &batch = std::get<AggregateResponse>(response.payload);
    ASSERT_EQ(batch.data.size(), 1u);
    ASSERT_EQ(batch.shard_size, 12500u);
    EXPECT_EQ(batch.data.front()[batch.shard_size - 1], 2);
    EXPECT_EQ(calls, 1);
    EXPECT_FALSE(scheduler.network_wait());
}

TEST_F(SchedulerDeliveryTest, ImmediateDependenciesAndMultipleOutputsPublishOnce)
{
    PlacedExtent extent(cluster, {a, a, a}, 1, 5);
    auto session = extent.start(scheduler);
    int calls = 0;
    auto request = RequestParameters::aggregated({{1}, {2}},
        [&](auto inputs, auto outputs) {
            ++calls;
            outputs[0][0] = inputs[0][0];
            outputs[1][0] = inputs[1][0] + 1;
            return true;
        }, 2);
    ASSERT_TRUE(session.submit(std::move(request)));
    auto result = scheduler.network_wait();
    ASSERT_TRUE(result);
    const auto &batch = std::get<AggregateResponse>(std::get<RepairResponse>(*result).payload);
    ASSERT_EQ(batch.data.size(), 2u);
    EXPECT_EQ(batch.data[0][0], 5);
    EXPECT_EQ(batch.data[1][0], 6);
    EXPECT_EQ(calls, 1);
    EXPECT_EQ(scheduler.now(), sim_time::TimePoint{} + 5us);
    EXPECT_FALSE(scheduler.network_wait());
}

TEST_F(SchedulerDeliveryTest, DirectOutputPreparationRunsAfterInputArrival)
{
    PlacedExtent extent(cluster, {c, a}, 1, 6);
    auto session = extent.start(scheduler);
    const uint8_t *output = nullptr;
    auto request = RequestParameters::direct({{1}}, [&](auto inputs, auto outputs) {
        output = outputs.front().data();
        EXPECT_EQ(scheduler.now(), sim_time::TimePoint{} + 8ns);
        outputs[0][0] = inputs[0][0] + 1;
        return true;
    });
    const auto id = session.submit(std::move(request)).value();
    auto result = scheduler.network_wait();
    ASSERT_TRUE(result);
    const auto &response = std::get<RepairResponse>(*result);
    EXPECT_EQ(response.id, id);
    EXPECT_EQ(std::get<AggregateResponse>(response.payload).data.front().get(), output);
    ASSERT_NE(output, nullptr);
    EXPECT_EQ(output[0], 7);
    EXPECT_EQ(scheduler.now(), sim_time::TimePoint{} + 5us + 8ns);
}

TEST_F(SchedulerDeliveryTest, ResolvedRequestRetainsCallerBuffersWithoutCopyingBytes)
{
    scheduler.start(network());
    std::weak_ptr<const uint8_t[]> input;
    std::weak_ptr<const uint8_t[]> output;
    {
        auto source = std::make_shared<uint8_t[]>(1);
        auto destination = std::make_shared<uint8_t[]>(1);
        source[0] = 41;
        input = source;
        output = destination;
        auto read = RequestParameters::direct({{1}}, [input, output](auto inputs, auto outputs) {
            EXPECT_EQ(inputs.front().data(), input.lock().get());
            EXPECT_EQ(outputs.front().data(), output.lock().get());
            outputs.front()[0] = inputs.front()[0] + 1;
            return true;
        });
        scheduler.request(detail::ResolvedRequest{
            .parameters = std::move(read),
            .sources = {a},
            .disk_delays = {0us},
            .reconstruction = c,
            .inputs = {source},
            .outputs = {destination},
            .shard_size = 1
        });
    }
    EXPECT_FALSE(input.expired());
    EXPECT_FALSE(output.expired());
    auto result = scheduler.network_wait();
    ASSERT_TRUE(result);
    EXPECT_TRUE(input.expired());
    const auto &response = std::get<RepairResponse>(*result);
    const auto &buffer = std::get<AggregateResponse>(response.payload).data.at(0);
    EXPECT_EQ(buffer.get(), output.lock().get());
    EXPECT_EQ(buffer[0], 42);
    result.reset();
    EXPECT_TRUE(output.expired());
}

TEST_F(SchedulerDeliveryTest, DiskArrivalDuringDecodeChangesTransferBandwidth)
{
    cluster.set_disk(b, {0.25L});
    PlacedExtent extent(cluster, {c, a, b});
    auto session = extent.start(scheduler);
    const auto first = session.submit(RequestParameters::direct({1})).value();
    const auto second = session.submit(RequestParameters::direct({2})).value();
    const auto decode = scheduler.request(detail::ResolvedRequest::computation([](auto, auto) { return true; }));

    EXPECT_EQ(scheduler.network_wait(decode).completed_at, sim_time::TimePoint{} + 5us);
    EXPECT_FALSE(scheduler.network_try());
    // The second disk finishes at 4us. Both transfers share the destination
    // until the first finishes its remaining 500 bytes at 12us.
    EXPECT_EQ(scheduler.network_wait(first).completed_at, sim_time::TimePoint{} + 12us);
    EXPECT_EQ(scheduler.network_wait(second).completed_at, sim_time::TimePoint{} + 16us);
}

TEST_F(SchedulerDeliveryTest, CancellingDuringOutputTransferPreventsPublication)
{
    PlacedExtent extent(cluster, {c, a});
    auto session = extent.start(scheduler);
    const auto id = session.submit(RequestParameters::aggregated({{1}},
        [](auto, auto) { return true; })).value();
    const auto other = session.submit(RequestParameters::direct({1})).value();
    // The output starts at 5us and shares a's uplink with the marker.
    EXPECT_EQ(scheduler.network_wait(other).completed_at, sim_time::TimePoint{} + 11us);
    scheduler.cancel();
    EXPECT_EQ(scheduler.network_wait(id).phase, Operation::Phase::cancelled);
    EXPECT_EQ(std::get<RepairResponse>(scheduler.network_wait().value()).id, other);
    EXPECT_EQ(std::get<OperationOutcome>(scheduler.network_wait().value()).id, id);
    EXPECT_FALSE(scheduler.network_wait());
    EXPECT_EQ(scheduler.now(), sim_time::TimePoint{} + 11us);
}

TEST_F(SchedulerDeliveryTest, ComputationExceptionIsAvailableAtCompletionAndSessionCanRestart)
{
    PlacedExtent extent(cluster, {a, a}, 1);
    auto session = extent.start(scheduler);
    const auto id = session.submit(RequestParameters::direct({{1}}, [](auto, auto) -> bool {
        throw std::runtime_error("repair failed");
    })).value();
    const auto outcome = scheduler.network_wait(id);
    EXPECT_EQ(outcome.phase, Operation::Phase::failed);
    EXPECT_EQ(outcome.completed_at, sim_time::TimePoint{} + 5us);
    ASSERT_TRUE(outcome.error);
    EXPECT_THROW(std::rethrow_exception(outcome.error), std::runtime_error);
    EXPECT_EQ(std::get<OperationOutcome>(scheduler.network_try().value()).id, id);
    scheduler.start(network());
    EXPECT_FALSE(scheduler.network_wait());
}

TEST_F(SchedulerDeliveryTest, MissingNetworkEndpointFailsOnlyItsOperation)
{
    static const ClusterTopology partial{a};
    scheduler.start(FluidNetworkModel(partial));
    const auto failed = scheduler.request(resolved_read(a, {b}));
    const auto valid = scheduler.request(resolved_read(a, {a}));

    const auto outcome = scheduler.network_wait(failed);
    EXPECT_EQ(outcome.phase, Operation::Phase::failed);
    ASSERT_TRUE(outcome.error);
    EXPECT_THROW(std::rethrow_exception(outcome.error), std::invalid_argument);
    EXPECT_EQ(scheduler.network_wait(valid).phase, Operation::Phase::succeeded);
}

TEST_F(SchedulerDeliveryTest, InvalidRequestsAreRejectedBeforeAcceptance)
{
    PlacedExtent extent(cluster, {a, a, c});
    auto session = extent.start(scheduler);
    EXPECT_THROW(RequestParameters::direct_batch({}), std::invalid_argument);
    static_assert(!std::is_invocable_v<decltype(&DeliveryScheduler::request),
                                       DeliveryScheduler &, RequestParameters>);
    EXPECT_THROW(session.submit(RequestParameters::computation([](auto, auto) { return true; })),
                 std::invalid_argument);
    EXPECT_THROW(session.submit(RequestParameters::direct_batch({{1}, {1}})), std::invalid_argument);
    EXPECT_THROW(session.submit(RequestParameters::direct_batch({{1}, {2}})), std::invalid_argument);
    EXPECT_FALSE(scheduler.network_wait());
    EXPECT_EQ(scheduler.now(), sim_time::TimePoint{});
}

TEST_F(SchedulerDeliveryTest, AcceptedRequestOwnsMetadataUntilCompletion)
{
    PlacedExtent extent(cluster, {a, a}, 1);
    auto session = extent.start(scheduler);
    std::weak_ptr<int> observed;
    {
        auto metadata = std::make_shared<int>(19);
        observed = metadata;
        auto request = RequestParameters::aggregated({{1}},
            [metadata](auto, auto outputs) {
                outputs[0][0] = *metadata;
                return true;
            });
        ASSERT_TRUE(session.submit(std::move(request)));
    }
    EXPECT_FALSE(observed.expired());
    const auto result = scheduler.network_wait();
    ASSERT_TRUE(result);
    EXPECT_TRUE(observed.expired());
    const auto &response = std::get<RepairResponse>(*result);
    EXPECT_EQ(std::get<AggregateResponse>(response.payload).data.front()[0], 19);
}

TEST(DeliverySchedulerLifetimeTest, DestructionReleasesPendingComputationWithoutExecutingIt)
{
    std::weak_ptr<int> observed;
    {
        DeliveryScheduler scheduler;
        scheduler.start({});
        auto captured = std::make_shared<int>(42);
        observed = captured;
        scheduler.request(detail::ResolvedRequest::computation([captured](auto, auto) {
            ADD_FAILURE() << "Pending callback ran during destruction";
            return false;
        }));
        captured.reset();
        EXPECT_FALSE(observed.expired());
    }
    EXPECT_TRUE(observed.expired());
}
