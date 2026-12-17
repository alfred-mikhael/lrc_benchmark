#include "src/delivery_scheduler.h"
#include "src/storage_conditions.h"
#include <atomic>
#include <stdexcept>
#include <gtest/gtest.h>

namespace
{
    using Clock = std::chrono::steady_clock;
    using namespace std::chrono_literals;
    constexpr MachineLocation a{RackId{1}, MachineId{1}};
    constexpr MachineLocation b{RackId{1}, MachineId{2}};
    constexpr MachineLocation c{RackId{2}, MachineId{1}};

    NetworkConditions network(double speed = 1)
    {
        NetworkConditions net;
        net.add_rack(a.rack_id, {speed, speed});
        net.add_rack(c.rack_id, {speed, speed});
        for (auto machine : {a, b, c})
            net.add_machine(machine, {speed, speed});
        return net;
    }

    auto buffer(uint8_t value = 0, size_t size = 1)
    {
        auto bytes = std::make_shared<uint8_t[]>(size);
        std::fill_n(bytes.get(), size, value);
        return bytes;
    }

    RequestParameters with_inputs(RequestParameters request, std::vector<std::shared_ptr<const uint8_t[]>> inputs,
                              size_t size = 1)
    {
        request.inputs = std::move(inputs);
        request.shard_size = size;
        return request;
    }

    RequestParameters direct()
    {
        return {RequestMode::direct, a.rack_id, {ShardId{0}}, {}, {}};
    }

    RequestParameters aggregate(std::shared_ptr<uint8_t[]> output, Computation compute)
    {
        return {RequestMode::aggregated, a.rack_id, {ShardId{0}}, {output}, std::move(compute)};
    }

}

class SchedulerDeliveryTest : public ::testing::Test
{
protected:
    StorageConditions storage{
        {{true, a.rack_id, {{a.machine_id, {true}}, {b.machine_id, {true}}}},
         {true, c.rack_id, {{c.machine_id, {true}}}}}, {}};
    DeliveryScheduler scheduler{5us};
};

TEST_F(SchedulerDeliveryTest, EmptySessionsAndLifecycleValidation)
{
    auto request = with_inputs(direct(), {buffer()});
    request.sources = {a};
    request.reconstruction = a;
    EXPECT_THROW(scheduler.request(request), std::logic_error);

    scheduler.start(network(), storage);
    EXPECT_FALSE(scheduler.network_wait());
    const auto id = scheduler.request(request);
    EXPECT_THROW(scheduler.start(network(), storage), std::logic_error);
    EXPECT_EQ(scheduler.network_wait(id).phase, Operation::Phase::succeeded);
    scheduler.cancel();
    EXPECT_THROW(scheduler.request(request), std::logic_error);

    scheduler.start(network(), storage);
    EXPECT_FALSE(scheduler.network_try());
    EXPECT_THROW(scheduler.network_wait(id), std::out_of_range);
    EXPECT_GT(scheduler.request(request), id);
}

TEST_F(SchedulerDeliveryTest, DirectTransferPublishesSharedInputAfterArrival)
{
    auto input = buffer(42, 12500);
    auto request = with_inputs(direct(), {input}, 12500);
    request.sources = {a};
    request.reconstruction = c;
    scheduler.start(network(), storage);
    const auto id = scheduler.request(std::move(request));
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
    EXPECT_EQ(data.front().data(), reinterpret_cast<const std::byte *>(input.get()));
    EXPECT_EQ(data.front().view()[0], std::byte{42});
    EXPECT_FALSE(scheduler.network_wait());
}

TEST_F(SchedulerDeliveryTest, DirectBatchPreservesOperationAndShardIdsWithoutCopying)
{
    auto first = buffer(12, 2), second = buffer(56, 2);
    first[1] = 34;
    second[1] = 78;
    auto request = with_inputs(direct(), {first, second}, 2);
    request.shard_ids = {ShardId{9}, ShardId{4}};
    request.sources = {a, b};
    request.reconstruction = c;
    scheduler.start(network(), storage);
    const auto id = scheduler.request(std::move(request));
    const auto result = scheduler.network_wait();
    ASSERT_TRUE(result);
    const auto &response = std::get<RepairResponse>(*result);
    EXPECT_EQ(response.id, id);
    const auto &batch = std::get<DirectShardResponse>(response.payload);
    const auto &data = batch.data;
    ASSERT_EQ(data.size(), 2u);
    EXPECT_EQ(batch.shard_size, 2u);
    EXPECT_EQ(data[0].shard_id, ShardId{9});
    EXPECT_EQ(data[1].shard_id, ShardId{4});
    EXPECT_EQ(data[0].data(), reinterpret_cast<const std::byte *>(first.get()));
    EXPECT_EQ(data[1].data(), reinterpret_cast<const std::byte *>(second.get()));
    EXPECT_EQ(data[1].view()[1], std::byte{78});
}

TEST_F(SchedulerDeliveryTest, EmptyResponseIsDistinctFromNoPendingWork)
{
    scheduler.start(network(), storage);
    RequestParameters request;
    request.reconstruction = a;
    const auto id = scheduler.request(std::move(request));
    const auto ready = scheduler.network_try();
    ASSERT_TRUE(ready);
    const auto &response = std::get<RepairResponse>(*ready);
    EXPECT_EQ(response.id, id);
    EXPECT_TRUE(std::get<DirectShardResponse>(response.payload).data.empty());
    EXPECT_FALSE(scheduler.network_wait());
    EXPECT_EQ(scheduler.now(), sim_time::TimePoint{});
}

TEST(DeliverySchedulerTest, AggregationWaitsForAllInputsAndTransfersOutputAfterComputation)
{
    auto local = buffer(1, 12500), remote = buffer(2, 12500), output = buffer(0, 12500);
    auto arrivals = std::make_shared<ShardQueue>();
    Clock::time_point computed;
    std::atomic<int> calls = 0;
    DeliveryScheduler scheduler;
    scheduler.start(arrivals, network(0.01));
    auto request = aggregate(output, [&](auto inputs, auto outputs)
                             {
        ++calls;
        EXPECT_EQ(inputs.size(), 2u);
        EXPECT_EQ(inputs[0][0], 1);
        EXPECT_EQ(inputs[1][0], 2);
        std::fill(outputs[0].begin(), outputs[0].end(), inputs[0][0] + inputs[1][0]);
        computed = Clock::now(); });
    request.shard_ids.push_back(ShardId{1});
    const auto before = Clock::now();
    scheduler.schedule_rack_request(with_inputs(request, {local, remote}, 12500), {a, b}, c, a);
    scheduler.finish_scheduling(); // Internal output submissions must remain possible.
    auto result = arrivals->wait_pop();
    ASSERT_TRUE(result);
    EXPECT_GE(computed - before, 10ms);
    EXPECT_GE(Clock::now() - computed, 10ms);
    EXPECT_EQ(std::get<AggregateResponse>(result->payload).data.front()[0], 3);
    EXPECT_EQ(calls.load(), 1);
    EXPECT_FALSE(arrivals->wait_pop());
    scheduler.wait();
}

TEST(DeliverySchedulerTest, ImmediateDependenciesAndMultipleOutputsPublishOnce)
{
    auto input = buffer(5), first = buffer(), second = buffer();
    auto arrivals = std::make_shared<ShardQueue>();
    DeliveryScheduler scheduler;
    scheduler.start(arrivals, network());
    int calls = 0;
    auto request = aggregate(first, [&](auto inputs, auto outputs)
                             {
        ++calls;
        EXPECT_EQ(inputs.size(), 2u);
        outputs[0][0] = inputs[0][0];
        outputs[1][0] = inputs[1][0] + 1; });
    request.outputs.push_back(second);
    request.shard_ids.push_back(ShardId{1});
    scheduler.schedule_rack_request(with_inputs(request, {input, input}), {a, a}, a, a);
    scheduler.wait();
    auto result = arrivals->wait_pop();
    ASSERT_TRUE(result);
    ASSERT_EQ(std::get<AggregateResponse>(result->payload).data.size(), 2u);
    EXPECT_EQ(std::get<AggregateResponse>(result->payload).data[0][0], 5);
    EXPECT_EQ(std::get<AggregateResponse>(result->payload).data[1][0], 6);
    EXPECT_EQ(calls, 1);
    EXPECT_FALSE(arrivals->wait_pop());
}

TEST(DeliverySchedulerTest, DirectOutputPreparationRunsAfterInputArrival)
{
    auto input = buffer(6), output = buffer();
    auto arrivals = std::make_shared<ShardQueue>();
    DeliveryScheduler scheduler;
    scheduler.start(arrivals, network());
    auto request = direct();
    request.outputs = {output};
    request.compute = [](auto inputs, auto outputs)
    { outputs[0][0] = inputs[0][0] + 1; };
    const auto id = scheduler.schedule_rack_request(with_inputs(request, {input}), {a}, c);
    scheduler.wait();
    auto result = arrivals->wait_pop();
    ASSERT_TRUE(result);
    EXPECT_EQ(result->id, id);
    EXPECT_TRUE(std::holds_alternative<AggregateResponse>(result->payload));
    EXPECT_EQ(std::get<AggregateResponse>(result->payload).data.front().get(), output.get());
    EXPECT_EQ(output[0], 7);
}

TEST_F(SchedulerDeliveryTest, DiskArrivalDuringDecodeChangesTransferBandwidth)
{
    StorageConditions disks{
        {{true, a.rack_id, {{a.machine_id, {true}}, {b.machine_id, {true, 0.25L}}}},
         {true, c.rack_id, {{c.machine_id, {true}}}}}, {}};
    scheduler.start(network(), disks);
    auto request = with_inputs(direct(), {buffer(1, 1000)}, 1000);
    request.sources = {a};
    request.reconstruction = c;
    const auto first = scheduler.request(request);
    request.sources = {b};
    const auto second = scheduler.request(request);
    const auto decode = scheduler.request(RequestParameters::computation([](auto, auto) { return true; }));

    EXPECT_EQ(scheduler.network_wait(decode).completed_at, sim_time::TimePoint{} + 5us);
    EXPECT_FALSE(scheduler.network_try());
    // The second disk finishes at 4us. Both transfers share the destination
    // until the first finishes its remaining 500 bytes at 12us.
    EXPECT_EQ(scheduler.network_wait(first).completed_at, sim_time::TimePoint{} + 12us);
    EXPECT_EQ(scheduler.network_wait(second).completed_at, sim_time::TimePoint{} + 16us);
}

TEST_F(SchedulerDeliveryTest, CancellingDuringOutputTransferPreventsPublication)
{
    scheduler.start(network(), storage);
    auto request = RequestParameters::aggregated(a.rack_id, {{0}}, 1000,
        [](auto, auto) { return true; });
    request.inputs = {buffer(1, 1000)};
    request.sources = {a};
    request.aggregation = a;
    request.reconstruction = c;
    const auto id = scheduler.request(std::move(request));

    auto marker = with_inputs(direct(), {buffer(1, 1000)}, 1000);
    marker.sources = {a};
    marker.reconstruction = b;
    const auto other = scheduler.request(std::move(marker));
    // The output starts at 5us and shares a's uplink with the marker.
    EXPECT_EQ(scheduler.network_wait(other).completed_at, sim_time::TimePoint{} + 11us);
    scheduler.cancel();
    EXPECT_EQ(scheduler.network_wait(id).phase, Operation::Phase::cancelled);
    EXPECT_EQ(std::get<RepairResponse>(scheduler.network_wait().value()).id, other);
    EXPECT_EQ(std::get<OperationOutcome>(scheduler.network_wait().value()).id, id);
    EXPECT_FALSE(scheduler.network_wait());
    EXPECT_EQ(scheduler.now(), sim_time::TimePoint{} + 11us);
}

TEST(DeliverySchedulerTest, ComputationFailureClosesDecoderAndIsRethrownAfterCleanup)
{
    auto input = buffer(1), output = buffer();
    auto arrivals = std::make_shared<ShardQueue>();
    DeliveryScheduler scheduler;
    scheduler.start(arrivals, network());
    scheduler.schedule_rack_request(with_inputs(aggregate(output, [](auto, auto)
                                              { throw std::runtime_error("repair failed"); }), {input}), {a}, c, a);
    EXPECT_FALSE(arrivals->wait_pop());
    try
    {
        scheduler.wait();
        FAIL() << "Expected computation failure";
    }
    catch (const std::runtime_error &error)
    {
        EXPECT_STREQ(error.what(), "repair failed");
    }
    auto next = std::make_shared<ShardQueue>();
    scheduler.start(next, network());
    scheduler.wait();
    EXPECT_FALSE(next->wait_pop());
}

TEST(DeliverySchedulerTest, PublicationFailureAndBadEndpointAreReported)
{
    auto input = buffer(1);
    DeliveryScheduler scheduler;
    auto arrivals = std::make_shared<ShardQueue>();
    scheduler.start(arrivals, network());
    arrivals->close();
    scheduler.schedule_rack_request(with_inputs(direct(), {input}), {a}, a);
    EXPECT_THROW(scheduler.wait(), std::logic_error);
    arrivals = std::make_shared<ShardQueue>();
    scheduler.start(arrivals, network());
    scheduler.schedule_rack_request(with_inputs(direct(), {input}), {{a.rack_id, MachineId{99}}}, a);
    EXPECT_FALSE(arrivals->wait_pop());
    EXPECT_THROW(scheduler.wait(), std::invalid_argument);
}

TEST(DeliverySchedulerTest, InvalidRequestsAreRejectedBeforeAcceptance)
{
    auto input = buffer(1), output = buffer();
    DeliveryScheduler scheduler;
    auto arrivals = std::make_shared<ShardQueue>();
    scheduler.start(arrivals, network());
    EXPECT_THROW(scheduler.schedule_rack_request(with_inputs(direct(), {nullptr}), {a}, a), std::invalid_argument);
    auto invalid = with_inputs(aggregate(output, [](auto, auto) {}), {input});
    invalid.outputs.push_back(nullptr);
    EXPECT_THROW(scheduler.schedule_rack_request(invalid, {a}, c, a), std::invalid_argument);
    invalid.outputs.back() = buffer();
    invalid.shard_size = std::numeric_limits<size_t>::max();
    EXPECT_THROW(scheduler.schedule_rack_request(invalid, {a}, c, a), std::overflow_error);
    EXPECT_THROW(scheduler.schedule_rack_request(with_inputs(direct(), {input}), {}, a), std::invalid_argument);
    EXPECT_THROW(scheduler.schedule_rack_request(with_inputs(direct(), {input}), {c}, a), std::invalid_argument);
    EXPECT_THROW(scheduler.schedule_rack_request(with_inputs(direct(), {input}), {a}, c, a), std::invalid_argument);
    auto request = aggregate(output, [](auto, auto) {});
    EXPECT_THROW(scheduler.schedule_rack_request(with_inputs(request, {input}), {a}, c), std::invalid_argument);
    EXPECT_THROW(scheduler.schedule_rack_request(with_inputs(request, {input}), {a}, c, c), std::invalid_argument);
    request.compute = {};
    EXPECT_THROW(scheduler.schedule_rack_request(with_inputs(request, {input}), {a}, c, a), std::invalid_argument);
    scheduler.wait();
    EXPECT_FALSE(arrivals->wait_pop());
}

TEST(DeliverySchedulerTest, OwnsAcceptedMetadataAndReleasesCapturesBeforeWaitReturns)
{
    auto input = buffer(1), output = buffer();
    std::weak_ptr<int> weak;
    auto arrivals = std::make_shared<ShardQueue>();
    DeliveryScheduler scheduler;
    scheduler.start(arrivals, network());
    {
        auto metadata = std::make_shared<int>(19);
        weak = metadata;
        auto request = aggregate(output, [metadata](auto, auto outputs)
                                 { outputs[0][0] = *metadata; });
        scheduler.schedule_rack_request(with_inputs(request, {input}), {a}, a, a);
        request.compute = [](auto, auto)
        { throw std::runtime_error("must not run"); };
        request.outputs.clear();
    }
    scheduler.wait();
    EXPECT_TRUE(weak.expired());
    auto result = arrivals->wait_pop();
    ASSERT_TRUE(result);
    EXPECT_EQ(std::get<AggregateResponse>(result->payload).data.front()[0], 19);
}

TEST(DeliverySchedulerLifetimeTest, DestructionReleasesPendingComputationWithoutExecutingIt)
{
    std::weak_ptr<int> observed;
    StorageConditions storage{{}, {}};
    {
        DeliveryScheduler scheduler;
        scheduler.start({}, storage);
        auto captured = std::make_shared<int>(42);
        observed = captured;
        scheduler.request(RequestParameters::computation([captured](auto, auto) {
            ADD_FAILURE() << "Pending callback ran during destruction";
            return false;
        }));
        captured.reset();
        EXPECT_FALSE(observed.expired());
    }
    EXPECT_TRUE(observed.expired());
}
