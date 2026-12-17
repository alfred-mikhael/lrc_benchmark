#include "src/delivery_scheduler.h"
#include "src/storage_conditions.h"
#include <array>
#include <atomic>
#include <future>
#include <latch>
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

    // Releases a blocked computation even if an assertion ends the test early.
    // Declare after the scheduler so the gate opens before scheduler destruction.
    struct Gate
    {
        std::promise<void> entered;
        std::promise<void> release;
        std::shared_future<void> ready = release.get_future().share();
        ~Gate() { open(); }
        void open()
        {
            if (!opened)
            {
                release.set_value();
                opened = true;
            }
        }
        bool opened = false;
    };

    bool wait_for_workers(DeliveryScheduler &scheduler, Gate &first, Gate &second)
    {
        const auto first_status = first.entered.get_future().wait_for(2s);
        const auto second_status = second.entered.get_future().wait_for(2s);
        if (first_status == std::future_status::ready && second_status == std::future_status::ready)
            return true;
        first.open();
        second.open();
        scheduler.cancel_and_wait(); // A concurrency regression must fail without hanging.
        return false;
    }
}

class DirectDeliveryTest : public ::testing::Test
{
protected:
    StorageConditions storage{
        {{true, a.rack_id, {{a.machine_id, {true}}, {b.machine_id, {true}}}},
         {true, c.rack_id, {{c.machine_id, {true}}}}}, {}};
    DeliveryScheduler scheduler{5us};
};

TEST_F(DirectDeliveryTest, EmptySessionsAndLifecycleValidation)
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

TEST_F(DirectDeliveryTest, DirectTransferPublishesSharedInputAfterArrival)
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

TEST_F(DirectDeliveryTest, DirectBatchPreservesOperationAndShardIdsWithoutCopying)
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

TEST_F(DirectDeliveryTest, EmptyResponseIsDistinctFromNoPendingWork)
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

TEST(DeliverySchedulerTest, NetworkProgressContinuesDuringBlockedComputation)
{
    auto input = buffer(3), output = buffer();
    auto arrivals = std::make_shared<ShardQueue>();
    DeliveryScheduler scheduler;
    Gate gate;
    auto entered = gate.entered.get_future();
    scheduler.start(arrivals, network());
    scheduler.schedule_rack_request(with_inputs(aggregate(output, [&](auto, auto outputs)
                                              {
        gate.entered.set_value();
        gate.ready.wait();
        outputs[0][0] = 9; }), {input}), {a}, c, a);
    ASSERT_EQ(entered.wait_for(2s), std::future_status::ready);
    scheduler.schedule_rack_request(with_inputs(direct(), {input}), {b}, c);
    scheduler.finish_scheduling();
    auto delivery = std::async(std::launch::async, [&]
                               { return arrivals->wait_pop(); });
    const auto status = delivery.wait_for(2s);
    EXPECT_EQ(status, std::future_status::ready);
    gate.open(); // Release before any assertion or future destruction.
    auto first = delivery.get();
    ASSERT_TRUE(first);
    EXPECT_EQ(std::get<DirectShardResponse>(first->payload).data.front().data(), reinterpret_cast<const std::byte *>(input.get()));
    auto second = arrivals->wait_pop();
    ASSERT_TRUE(second);
    EXPECT_EQ(std::get<AggregateResponse>(second->payload).data.front()[0], 9);
    scheduler.wait();
    EXPECT_FALSE(arrivals->wait_pop());
}

TEST(DeliverySchedulerTest, CancellationDiscardsInputTransfersAndAllowsReuse)
{
    auto input = buffer(1), output = buffer();
    auto scenario = network(1e-9);
    auto arrivals = std::make_shared<ShardQueue>();
    std::atomic<int> calls = 0;
    DeliveryScheduler scheduler;
    scheduler.start(arrivals, scenario);
    scheduler.schedule_rack_request(with_inputs(aggregate(output, [&](auto, auto)
                                              { ++calls; }), {input}), {b}, c, a);
    scheduler.schedule_rack_request(with_inputs(direct(), {input}), {a}, a);
    ASSERT_TRUE(arrivals->wait_pop()); // Scheduler has registered the slow input too.
    scheduler.cancel_and_wait();
    EXPECT_EQ(calls.load(), 0);
    EXPECT_FALSE(arrivals->wait_pop());
    EXPECT_FALSE(scenario.next_event()); // The caller's template stays idle.
    auto next = std::make_shared<ShardQueue>();
    scheduler.start(next, scenario);
    scheduler.schedule_rack_request(with_inputs(direct(), {input}), {a}, a);
    scheduler.wait();
    EXPECT_TRUE(next->wait_pop());
    EXPECT_FALSE(next->wait_pop());
}

TEST(DeliverySchedulerTest, CancellationSuppressesQueuedWorkAndWaitsForRunningCallback)
{
    auto input = buffer(1), first = buffer(), second = buffer();
    auto arrivals = std::make_shared<ShardQueue>();
    std::atomic<int> queued_calls = 0;
    DeliveryScheduler scheduler;
    Gate gate;
    auto entered = gate.entered.get_future();
    scheduler.start(arrivals, network());
    scheduler.schedule_rack_request(with_inputs(aggregate(first, [&](auto, auto outputs)
                                              {
        gate.entered.set_value();
        gate.ready.wait();
        outputs[0][0] = 7; }), {input}), {a}, c, a);
    ASSERT_EQ(entered.wait_for(2s), std::future_status::ready);
    scheduler.schedule_rack_request(with_inputs(aggregate(second, [&](auto, auto)
                                              { ++queued_calls; }), {input}), {a}, c, a);
    // A direct probe ensures the second job has reached the repair queue.
    scheduler.schedule_rack_request(with_inputs(direct(), {input}), {a}, a);
    ASSERT_TRUE(arrivals->wait_pop());
    auto cancelled = std::async(std::launch::async, [&]
                                { scheduler.cancel_and_wait(); });
    EXPECT_FALSE(arrivals->wait_pop()); // Cancellation closes the decoder promptly.
    EXPECT_EQ(cancelled.wait_for(0ms), std::future_status::timeout);
    gate.open();
    cancelled.get();
    EXPECT_EQ(first[0], 7);
    EXPECT_EQ(queued_calls.load(), 0);
    EXPECT_FALSE(arrivals->try_pop());
}

TEST(DeliverySchedulerTest, CancellationDiscardsOutputTransfer)
{
    auto input = buffer(1), output = buffer();
    auto arrivals = std::make_shared<ShardQueue>();
    DeliveryScheduler scheduler;
    std::promise<void> computed;
    auto done = computed.get_future();
    scheduler.start(arrivals, network(1e-9));
    scheduler.schedule_rack_request(with_inputs(aggregate(output, [&](auto, auto outputs)
                                              {
        outputs[0][0] = 8;
        computed.set_value(); }), {input}), {a}, c, a);
    ASSERT_EQ(done.wait_for(2s), std::future_status::ready);
    // The direct probe may precede the completion notification, so this test
    // covers cancellation racing with output submission as well as output wait.
    scheduler.schedule_rack_request(with_inputs(direct(), {input}), {a}, a);
    ASSERT_TRUE(arrivals->wait_pop());
    scheduler.cancel_and_wait();
    EXPECT_FALSE(arrivals->wait_pop());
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

TEST(DeliverySchedulerTest, RejectsZeroRepairWorkers)
{
    EXPECT_THROW(DeliveryScheduler(0), std::invalid_argument);
}

TEST(DeliverySchedulerTest, WorkerPoolRunsConcurrentlyAndWaitsForLastJob)
{
    auto input = buffer(1), first = buffer(), second = buffer(), third = buffer();
    std::atomic<int> third_calls = 0;
    DeliveryScheduler scheduler(2);
    Gate first_gate, second_gate;
    auto arrivals = std::make_shared<ShardQueue>();
    scheduler.start(arrivals, network());
    scheduler.schedule_rack_request(with_inputs(aggregate(first, [&, ready = first_gate.ready](auto, auto outputs)
                                              {
        first_gate.entered.set_value();
        ready.wait();
        outputs[0][0] = 11; }), {input}), {a}, a, a);
    scheduler.schedule_rack_request(with_inputs(aggregate(second, [&, ready = second_gate.ready](auto, auto outputs)
                                              {
        second_gate.entered.set_value();
        ready.wait();
        outputs[0][0] = 22; }), {input}), {a}, a, a);
    ASSERT_TRUE(wait_for_workers(scheduler, first_gate, second_gate));
    scheduler.schedule_rack_request(with_inputs(aggregate(third, [&](auto, auto outputs)
                                              {
        ++third_calls;
        outputs[0][0] = 33; }), {input}), {a}, a, a);
    scheduler.schedule_rack_request(with_inputs(direct(), {input}), {a}, a);
    EXPECT_TRUE(arrivals->wait_pop()); // Network progresses with both workers blocked.
    EXPECT_EQ(third_calls.load(), 0);  // The third job cannot exceed the pool limit.
    scheduler.finish_scheduling();
    auto finished = std::async(std::launch::async, [&]
                               { scheduler.wait(); });
    first_gate.open();
    auto first_result = arrivals->wait_pop();
    auto third_result = arrivals->wait_pop(); // Freed worker can take another job.
    EXPECT_EQ(finished.wait_for(20ms), std::future_status::timeout);
    second_gate.open();
    finished.get();
    ASSERT_TRUE(first_result);
    ASSERT_TRUE(third_result);
    EXPECT_EQ(std::get<AggregateResponse>(first_result->payload).data.front()[0], 11);
    EXPECT_EQ(std::get<AggregateResponse>(third_result->payload).data.front()[0], 33);
    auto last = arrivals->wait_pop();
    ASSERT_TRUE(last);
    EXPECT_EQ(std::get<AggregateResponse>(last->payload).data.front()[0], 22);
    EXPECT_FALSE(arrivals->wait_pop());
    EXPECT_EQ(third_calls.load(), 1);
}

TEST(DeliverySchedulerTest, PoolCancellationAndFailureWaitForEveryWorkerAndReleaseCaptures)
{
    for (bool fail : {false, true})
    {
        SCOPED_TRACE(fail);
        auto input = buffer(1), first = buffer(), second = buffer(), queued = buffer();
        std::atomic<int> queued_calls = 0;
        std::array<std::weak_ptr<int>, 2> captures;
        DeliveryScheduler scheduler(2);
        Gate first_gate, second_gate;
        auto arrivals = std::make_shared<ShardQueue>();
        scheduler.start(arrivals, network());
        {
            auto metadata = std::make_shared<int>(7);
            captures[0] = metadata;
            scheduler.schedule_rack_request(with_inputs(aggregate(first, [&, metadata, ready = first_gate.ready](auto, auto outputs)
                                                      {
                first_gate.entered.set_value();
                ready.wait();
                outputs[0][0] = *metadata;
                if (fail) throw std::runtime_error("pool computation failed"); }), {input}), {a}, c, a);
        }
        {
            auto metadata = std::make_shared<int>(8);
            captures[1] = metadata;
            scheduler.schedule_rack_request(with_inputs(aggregate(second, [&, metadata, ready = second_gate.ready](auto, auto outputs)
                                                      {
                second_gate.entered.set_value();
                ready.wait();
                outputs[0][0] = *metadata; }), {input}), {a}, c, a);
        }
        ASSERT_TRUE(wait_for_workers(scheduler, first_gate, second_gate));
        scheduler.schedule_rack_request(with_inputs(aggregate(queued, [&](auto, auto)
                                                  { ++queued_calls; }), {input}), {a}, c, a);
        scheduler.schedule_rack_request(with_inputs(direct(), {input}), {a}, a);
        EXPECT_TRUE(arrivals->wait_pop());
        auto cleanup = std::async(std::launch::async, [&]
                                  {
            if (fail) scheduler.wait();
            else scheduler.cancel_and_wait(); });
        if (fail)
            first_gate.open();
        EXPECT_FALSE(arrivals->wait_pop()); // Failure/cancellation closes arrivals promptly.
        first_gate.open();
        EXPECT_EQ(cleanup.wait_for(20ms), std::future_status::timeout);
        second_gate.open();
        if (fail)
        {
            try
            {
                cleanup.get();
                FAIL() << "Expected computation failure";
            }
            catch (const std::runtime_error &error)
            {
                EXPECT_STREQ(error.what(), "pool computation failed");
            }
        }
        else
        {
            EXPECT_NO_THROW(cleanup.get());
        }
        EXPECT_EQ(first[0], 7);
        EXPECT_EQ(second[0], 8);
        EXPECT_EQ(queued_calls.load(), 0);
        for (auto &capture : captures)
            EXPECT_TRUE(capture.expired());
        scheduler.start(std::make_shared<ShardQueue>(), network());
        scheduler.schedule_rack_request(with_inputs(aggregate(queued, [](auto, auto outputs)
                                                  { outputs[0][0] = 9; }), {input}), {a}, a, a);
        scheduler.wait();
        EXPECT_EQ(queued[0], 9);
    }
}

TEST(DeliverySchedulerTest, DestructionWaitsForAllRunningWorkers)
{
    auto input = buffer(1), first = buffer(), second = buffer();
    auto scheduler = std::make_unique<DeliveryScheduler>(2);
    Gate first_gate, second_gate;
    scheduler->start(std::make_shared<ShardQueue>(), network());
    scheduler->schedule_rack_request(with_inputs(aggregate(first, [&, ready = first_gate.ready](auto, auto outputs)
                                               {
        first_gate.entered.set_value();
        ready.wait();
        outputs[0][0] = 1; }), {input}), {a}, a, a);
    scheduler->schedule_rack_request(with_inputs(aggregate(second, [&, ready = second_gate.ready](auto, auto outputs)
                                               {
        second_gate.entered.set_value();
        ready.wait();
        outputs[0][0] = 2; }), {input}), {a}, a, a);
    ASSERT_TRUE(wait_for_workers(*scheduler, first_gate, second_gate));
    auto destroyed = std::async(std::launch::async, [&]
                                { scheduler.reset(); });
    first_gate.open();
    EXPECT_EQ(destroyed.wait_for(20ms), std::future_status::timeout);
    second_gate.open();
    destroyed.get();
    EXPECT_EQ(first[0], 1);
    EXPECT_EQ(second[0], 2);
}
