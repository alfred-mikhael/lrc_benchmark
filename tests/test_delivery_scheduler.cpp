#include "src/delivery_scheduler.h"
#include <array>
#include <atomic>
#include <future>
#include <latch>
#include <stdexcept>
#include <gtest/gtest.h>

namespace
{
using Clock = NetworkConditions::Clock;
using namespace std::chrono_literals;
constexpr MachineLocation a{RackId{1}, MachineId{1}};
constexpr MachineLocation b{RackId{1}, MachineId{2}};
constexpr MachineLocation c{RackId{2}, MachineId{1}};

NetworkConditions network(double speed = 1)
{
    NetworkConditions net;
    net.add_rack(a.rack_id, {speed, speed});
    net.add_rack(c.rack_id, {speed, speed});
    for (auto machine : {a, b, c}) net.add_machine(machine, {speed, speed});
    return net;
}

RepairRequest direct()
{
    return {RepairMode::direct, a.rack_id, {ShardId{0}}, {}, {}};
}

RepairRequest aggregate(std::span<uint8_t> output, RepairComputation compute)
{
    return {RepairMode::aggregated, a.rack_id, {ShardId{0}}, {output}, std::move(compute)};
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
        if (!opened) { release.set_value(); opened = true; }
    }
    bool opened = false;
};
}

TEST(DeliverySchedulerTest, EmptySessionsAndLifecycleValidation)
{
    DeliveryScheduler scheduler;
    EXPECT_THROW(scheduler.finish_scheduling(), std::logic_error);
    EXPECT_THROW(scheduler.start(nullptr, network()), std::invalid_argument);
    scheduler.wait();
    scheduler.cancel_and_wait();
    for (int i = 0; i < 3; ++i)
    {
        auto arrivals = std::make_shared<ShardQueue>();
        scheduler.start(arrivals, network());
        EXPECT_THROW(scheduler.start(std::make_shared<ShardQueue>(), network()), std::logic_error);
        scheduler.finish_scheduling();
        EXPECT_THROW(scheduler.schedule_rack_request(direct(), {a}, {{}}, a), std::logic_error);
        scheduler.wait();
        EXPECT_FALSE(arrivals->wait_pop());
    }
}

TEST(DeliverySchedulerTest, DirectTransferPublishesBorrowedInputsAfterArrival)
{
    std::vector<uint8_t> input(12500, 42);
    auto arrivals = std::make_shared<ShardQueue>();
    DeliveryScheduler scheduler;
    scheduler.start(arrivals, network(0.01));
    const auto before = Clock::now();
    scheduler.schedule_rack_request(direct(), {a}, {input}, c);
    scheduler.finish_scheduling();
    auto result = arrivals->wait_pop();
    EXPECT_GE(Clock::now() - before, 10ms);
    ASSERT_TRUE(result);
    ASSERT_EQ(result->size(), 1u);
    EXPECT_EQ(result->front().data(), input.data());
    EXPECT_EQ(result->front()[0], 42);
    EXPECT_FALSE(arrivals->wait_pop());
    scheduler.wait();
}

TEST(DeliverySchedulerTest, EmptyReadinessIsDistinctFromQueueClosure)
{
    auto arrivals = std::make_shared<ShardQueue>();
    DeliveryScheduler scheduler;
    scheduler.start(arrivals, network());
    auto request = direct();
    request.shard_ids.clear();
    scheduler.schedule_rack_request(request, {}, {}, a);
    scheduler.wait();
    auto ready = arrivals->wait_pop();
    ASSERT_TRUE(ready);
    EXPECT_TRUE(ready->empty());
    EXPECT_FALSE(arrivals->wait_pop());
}

TEST(DeliverySchedulerTest, AggregationWaitsForAllInputsAndTransfersOutputAfterComputation)
{
    std::vector<uint8_t> local(12500, 1), remote(12500, 2), output(12500);
    auto arrivals = std::make_shared<ShardQueue>();
    Clock::time_point computed;
    std::atomic<int> calls = 0;
    DeliveryScheduler scheduler;
    scheduler.start(arrivals, network(0.01));
    auto request = aggregate(output, [&](auto inputs, auto outputs) {
        ++calls;
        EXPECT_EQ(inputs.size(), 2u);
        EXPECT_EQ(inputs[0][0], 1);
        EXPECT_EQ(inputs[1][0], 2);
        std::fill(outputs[0].begin(), outputs[0].end(), inputs[0][0] + inputs[1][0]);
        computed = Clock::now();
    });
    request.shard_ids.push_back(ShardId{1});
    const auto before = Clock::now();
    scheduler.schedule_rack_request(request, {a, b}, {local, remote}, c, a);
    scheduler.finish_scheduling(); // Internal output submissions must remain possible.
    auto result = arrivals->wait_pop();
    ASSERT_TRUE(result);
    EXPECT_GE(computed - before, 10ms);
    EXPECT_GE(Clock::now() - computed, 10ms);
    EXPECT_EQ(result->front()[0], 3);
    EXPECT_EQ(calls.load(), 1);
    EXPECT_FALSE(arrivals->wait_pop());
    scheduler.wait();
}

TEST(DeliverySchedulerTest, ImmediateDependenciesAndMultipleOutputsPublishOnce)
{
    std::array<uint8_t, 1> input{5}, first{}, second{};
    auto arrivals = std::make_shared<ShardQueue>();
    DeliveryScheduler scheduler;
    scheduler.start(arrivals, network());
    int calls = 0;
    auto request = aggregate(first, [&](auto inputs, auto outputs) {
        ++calls;
        EXPECT_EQ(inputs.size(), 2u);
        outputs[0][0] = inputs[0][0];
        outputs[1][0] = inputs[1][0] + 1;
    });
    request.outputs.push_back(second);
    request.shard_ids.push_back(ShardId{1});
    scheduler.schedule_rack_request(request, {a, a}, {input, input}, a, a);
    scheduler.wait();
    auto result = arrivals->wait_pop();
    ASSERT_TRUE(result);
    ASSERT_EQ(result->size(), 2u);
    EXPECT_EQ((*result)[0][0], 5);
    EXPECT_EQ((*result)[1][0], 6);
    EXPECT_EQ(calls, 1);
    EXPECT_FALSE(arrivals->wait_pop());
}

TEST(DeliverySchedulerTest, DirectOutputPreparationRunsAfterInputArrival)
{
    std::array<uint8_t, 1> input{6}, output{};
    auto arrivals = std::make_shared<ShardQueue>();
    DeliveryScheduler scheduler;
    scheduler.start(arrivals, network());
    auto request = direct();
    request.outputs = {output};
    request.compute = [](auto inputs, auto outputs) { outputs[0][0] = inputs[0][0] + 1; };
    scheduler.schedule_rack_request(request, {a}, {input}, c);
    scheduler.wait();
    auto result = arrivals->wait_pop();
    ASSERT_TRUE(result);
    EXPECT_EQ(result->front().data(), output.data());
    EXPECT_EQ(output[0], 7);
}

TEST(DeliverySchedulerTest, NetworkProgressContinuesDuringBlockedComputation)
{
    std::array<uint8_t, 1> input{3}, output{};
    auto arrivals = std::make_shared<ShardQueue>();
    DeliveryScheduler scheduler;
    Gate gate;
    auto entered = gate.entered.get_future();
    scheduler.start(arrivals, network());
    scheduler.schedule_rack_request(aggregate(output, [&](auto, auto outputs) {
        gate.entered.set_value();
        gate.ready.wait();
        outputs[0][0] = 9;
    }), {a}, {input}, c, a);
    ASSERT_EQ(entered.wait_for(2s), std::future_status::ready);
    scheduler.schedule_rack_request(direct(), {b}, {input}, c);
    scheduler.finish_scheduling();
    auto delivery = std::async(std::launch::async, [&] { return arrivals->wait_pop(); });
    const auto status = delivery.wait_for(2s);
    EXPECT_EQ(status, std::future_status::ready);
    gate.open(); // Release before any assertion or future destruction.
    auto first = delivery.get();
    ASSERT_TRUE(first);
    EXPECT_EQ(first->front().data(), input.data());
    auto second = arrivals->wait_pop();
    ASSERT_TRUE(second);
    EXPECT_EQ(second->front()[0], 9);
    scheduler.wait();
    EXPECT_FALSE(arrivals->wait_pop());
}

TEST(DeliverySchedulerTest, CancellationDiscardsInputTransfersAndAllowsReuse)
{
    std::array<uint8_t, 1> input{1}, output{};
    auto scenario = network(1e-9);
    auto arrivals = std::make_shared<ShardQueue>();
    std::atomic<int> calls = 0;
    DeliveryScheduler scheduler;
    scheduler.start(arrivals, scenario);
    scheduler.schedule_rack_request(aggregate(output, [&](auto, auto) { ++calls; }),
                                    {b}, {input}, c, a);
    scheduler.schedule_rack_request(direct(), {a}, {input}, a);
    ASSERT_TRUE(arrivals->wait_pop()); // Scheduler has registered the slow input too.
    scheduler.cancel_and_wait();
    EXPECT_EQ(calls.load(), 0);
    EXPECT_FALSE(arrivals->wait_pop());
    EXPECT_FALSE(scenario.next_event()); // The caller's template stays idle.
    auto next = std::make_shared<ShardQueue>();
    scheduler.start(next, scenario);
    scheduler.schedule_rack_request(direct(), {a}, {input}, a);
    scheduler.wait();
    EXPECT_TRUE(next->wait_pop());
    EXPECT_FALSE(next->wait_pop());
}

TEST(DeliverySchedulerTest, CancellationSuppressesQueuedWorkAndWaitsForRunningCallback)
{
    std::array<uint8_t, 1> input{1}, first{}, second{};
    auto arrivals = std::make_shared<ShardQueue>();
    std::atomic<int> queued_calls = 0;
    DeliveryScheduler scheduler;
    Gate gate;
    auto entered = gate.entered.get_future();
    scheduler.start(arrivals, network());
    scheduler.schedule_rack_request(aggregate(first, [&](auto, auto outputs) {
        gate.entered.set_value();
        gate.ready.wait();
        outputs[0][0] = 7;
    }), {a}, {input}, c, a);
    ASSERT_EQ(entered.wait_for(2s), std::future_status::ready);
    scheduler.schedule_rack_request(aggregate(second, [&](auto, auto) { ++queued_calls; }),
                                    {a}, {input}, c, a);
    // A direct probe ensures the second job has reached the repair queue.
    scheduler.schedule_rack_request(direct(), {a}, {input}, a);
    ASSERT_TRUE(arrivals->wait_pop());
    auto cancelled = std::async(std::launch::async, [&] { scheduler.cancel_and_wait(); });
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
    std::array<uint8_t, 1> input{1}, output{};
    auto arrivals = std::make_shared<ShardQueue>();
    DeliveryScheduler scheduler;
    std::promise<void> computed;
    auto done = computed.get_future();
    scheduler.start(arrivals, network(1e-9));
    scheduler.schedule_rack_request(aggregate(output, [&](auto, auto outputs) {
        outputs[0][0] = 8;
        computed.set_value();
    }), {a}, {input}, c, a);
    ASSERT_EQ(done.wait_for(2s), std::future_status::ready);
    // The direct probe may precede the completion notification, so this test
    // covers cancellation racing with output submission as well as output wait.
    scheduler.schedule_rack_request(direct(), {a}, {input}, a);
    ASSERT_TRUE(arrivals->wait_pop());
    scheduler.cancel_and_wait();
    EXPECT_FALSE(arrivals->wait_pop());
}

TEST(DeliverySchedulerTest, ComputationFailureClosesDecoderAndIsRethrownAfterCleanup)
{
    std::array<uint8_t, 1> input{1}, output{};
    auto arrivals = std::make_shared<ShardQueue>();
    DeliveryScheduler scheduler;
    scheduler.start(arrivals, network());
    scheduler.schedule_rack_request(aggregate(output, [](auto, auto) {
        throw std::runtime_error("repair failed");
    }), {a}, {input}, c, a);
    EXPECT_FALSE(arrivals->wait_pop());
    try { scheduler.wait(); FAIL() << "Expected computation failure"; }
    catch (const std::runtime_error &error) { EXPECT_STREQ(error.what(), "repair failed"); }
    auto next = std::make_shared<ShardQueue>();
    scheduler.start(next, network());
    scheduler.wait();
    EXPECT_FALSE(next->wait_pop());
}

TEST(DeliverySchedulerTest, PublicationFailureAndBadEndpointAreReported)
{
    std::array<uint8_t, 1> input{1};
    DeliveryScheduler scheduler;
    auto arrivals = std::make_shared<ShardQueue>();
    scheduler.start(arrivals, network());
    arrivals->close();
    scheduler.schedule_rack_request(direct(), {a}, {input}, a);
    EXPECT_THROW(scheduler.wait(), std::logic_error);
    arrivals = std::make_shared<ShardQueue>();
    scheduler.start(arrivals, network());
    scheduler.schedule_rack_request(direct(), {{a.rack_id, MachineId{99}}}, {input}, a);
    EXPECT_FALSE(arrivals->wait_pop());
    EXPECT_THROW(scheduler.wait(), std::invalid_argument);
}

TEST(DeliverySchedulerTest, InvalidRequestsAreRejectedBeforeAcceptance)
{
    std::array<uint8_t, 1> input{1}, output{};
    DeliveryScheduler scheduler;
    auto arrivals = std::make_shared<ShardQueue>();
    scheduler.start(arrivals, network());
    EXPECT_THROW(scheduler.schedule_rack_request(direct(), {}, {input}, a), std::invalid_argument);
    EXPECT_THROW(scheduler.schedule_rack_request(direct(), {c}, {input}, a), std::invalid_argument);
    EXPECT_THROW(scheduler.schedule_rack_request(direct(), {a}, {input}, c, a), std::invalid_argument);
    auto request = aggregate(output, [](auto, auto) {});
    EXPECT_THROW(scheduler.schedule_rack_request(request, {a}, {input}, c), std::invalid_argument);
    EXPECT_THROW(scheduler.schedule_rack_request(request, {a}, {input}, c, c), std::invalid_argument);
    request.compute = {};
    EXPECT_THROW(scheduler.schedule_rack_request(request, {a}, {input}, c, a), std::invalid_argument);
    scheduler.wait();
    EXPECT_FALSE(arrivals->wait_pop());
}

TEST(DeliverySchedulerTest, OwnsAcceptedMetadataAndReleasesCapturesBeforeWaitReturns)
{
    std::array<uint8_t, 1> input{1}, output{};
    std::weak_ptr<int> weak;
    auto arrivals = std::make_shared<ShardQueue>();
    DeliveryScheduler scheduler;
    scheduler.start(arrivals, network());
    {
        auto metadata = std::make_shared<int>(19);
        weak = metadata;
        auto request = aggregate(output, [metadata](auto, auto outputs) { outputs[0][0] = *metadata; });
        scheduler.schedule_rack_request(request, {a}, {input}, a, a);
        request.compute = [](auto, auto) { throw std::runtime_error("must not run"); };
        request.outputs.clear();
    }
    scheduler.wait();
    EXPECT_TRUE(weak.expired());
    auto result = arrivals->wait_pop();
    ASSERT_TRUE(result);
    EXPECT_EQ(result->front()[0], 19);
}
