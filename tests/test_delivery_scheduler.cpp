#include "src/delivery_scheduler.h"
#include <array>
#include <chrono>
#include <memory>
#include <stdexcept>
#include <vector>
#include <gtest/gtest.h>

namespace
{
using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;

std::vector<std::span<const uint8_t>> payload(size_t id)
{
    static const auto values = [] {
        std::array<uint8_t, 256> result{};
        for (size_t i = 0; i < result.size(); ++i) result[i] = i;
        return result;
    }();
    return {std::span(values).subspan(id, 1)};
}

// Call only after submissions finish; process-level timeouts catch deadlocks.
std::vector<size_t> drain_ids(ShardQueue &queue)
{
    std::vector<size_t> ids;
    while (auto item = queue.wait_pop())
        ids.push_back(item->front().front());
    return ids;
}
}

TEST(DeliverySchedulerTest, EmptySessionClosesQueue)
{
    auto queue = std::make_shared<ShardQueue>();
    DeliveryScheduler scheduler;
    scheduler.start(queue);
    scheduler.finish_scheduling();
    EXPECT_FALSE(queue->wait_pop().has_value());
    scheduler.wait();
}

TEST(DeliverySchedulerTest, WaitEndsSubmissionsAndDeliversBorrowedView)
{
    std::array data{uint8_t{0x12}, uint8_t{0x34}};
    auto queue = std::make_shared<ShardQueue>();
    DeliveryScheduler scheduler;
    scheduler.start(queue);
    scheduler.schedule({data}, 0ms);
    scheduler.wait();

    auto item = queue->wait_pop();
    ASSERT_TRUE(item.has_value());
    ASSERT_EQ(item->size(), 1u);
    EXPECT_EQ(item->front().data(), data.data());
    ASSERT_EQ(item->front().size(), data.size());
    EXPECT_EQ(item->front()[0], data[0]);
    EXPECT_EQ(item->front()[1], data[1]);
    EXPECT_FALSE(queue->wait_pop().has_value());
}

TEST(DeliverySchedulerTest, RelativeDelayDoesNotDeliverEarly)
{
    auto queue = std::make_shared<ShardQueue>();
    DeliveryScheduler scheduler;
    scheduler.start(queue);
    const auto before = Clock::now();
    scheduler.schedule(payload(1), 20ms);
    scheduler.finish_scheduling();
    auto item = queue->wait_pop();
    const auto received = Clock::now();
    scheduler.wait();
    ASSERT_TRUE(item.has_value());
    EXPECT_EQ(item->front().front(), 1u);
    EXPECT_GE(received - before, 20ms);
}

TEST(DeliverySchedulerTest, PublishesByDeadlineAndPreservesEqualDeadlineOrder)
{
    auto queue = std::make_shared<ShardQueue>();
    DeliveryScheduler scheduler;
    scheduler.start(queue);
    const auto first = Clock::now() + 100ms;
    scheduler.schedule_at(payload(3), first + 100ms);
    scheduler.schedule_at(payload(1), first);
    scheduler.schedule_at(payload(2), first);
    scheduler.finish_scheduling();
    EXPECT_EQ(drain_ids(*queue), (std::vector<size_t>{1, 2, 3}));
    scheduler.wait();
}

TEST(DeliverySchedulerTest, PastDeadlineIsImmediatelyEligible)
{
    auto queue = std::make_shared<ShardQueue>();
    DeliveryScheduler scheduler;
    scheduler.start(queue);
    scheduler.schedule_at(payload(9), Clock::now() - 1s);
    scheduler.wait();
    EXPECT_EQ(drain_ids(*queue), (std::vector<size_t>{9}));
}

TEST(DeliverySchedulerTest, AcceptsMoreDeliveriesAfterPendingQueueDrains)
{
    auto queue = std::make_shared<ShardQueue>();
    DeliveryScheduler scheduler;
    scheduler.start(queue);
    scheduler.schedule(payload(1), 0ms);
    auto first = queue->wait_pop();
    ASSERT_TRUE(first.has_value());
    EXPECT_EQ(first->front().front(), 1u);
    scheduler.schedule(payload(2), 0ms);
    scheduler.finish_scheduling();
    EXPECT_EQ(drain_ids(*queue), (std::vector<size_t>{2}));
    scheduler.wait();
}

TEST(DeliverySchedulerTest, EarlierSubmissionInterruptsLongDeadline)
{
    auto queue = std::make_shared<ShardQueue>();
    DeliveryScheduler scheduler;
    scheduler.start(queue);
    scheduler.schedule(payload(99), 1h);
    scheduler.schedule(payload(1), 0ms);
    auto first = queue->wait_pop();
    ASSERT_TRUE(first.has_value());
    EXPECT_EQ(first->front().front(), 1u);
    // After consuming an arrival, add another while the distant one is pending.
    // Exact worker wait entry is intentionally not assumed by this test.
    scheduler.schedule(payload(2), 0ms);
    auto second = queue->wait_pop();
    scheduler.cancel_and_wait();
    ASSERT_TRUE(second.has_value());
    EXPECT_EQ(second->front().front(), 2u);
    EXPECT_FALSE(queue->wait_pop().has_value());
}

TEST(DeliverySchedulerTest, CancellationDiscardsPendingDeliveriesAndClosesQueue)
{
    auto queue = std::make_shared<ShardQueue>();
    DeliveryScheduler scheduler;
    scheduler.start(queue);
    scheduler.schedule(payload(1), 1h);
    scheduler.schedule(payload(2), 2h);
    scheduler.finish_scheduling();
    scheduler.cancel_and_wait();
    EXPECT_FALSE(queue->wait_pop().has_value());
}

TEST(DeliverySchedulerTest, CancellationClosesEmptyAcceptingSession)
{
    auto queue = std::make_shared<ShardQueue>();
    DeliveryScheduler scheduler;
    scheduler.start(queue);
    scheduler.cancel_and_wait();
    EXPECT_FALSE(queue->wait_pop().has_value());
}

TEST(DeliverySchedulerTest, DestructorCancelsActiveDelivery)
{
    auto queue = std::make_shared<ShardQueue>();
    {
        DeliveryScheduler scheduler;
        scheduler.start(queue);
        scheduler.schedule(payload(1), 1h);
    }
    EXPECT_FALSE(queue->wait_pop().has_value());
}

TEST(DeliverySchedulerTest, ReusesWorkerAfterCompletionAndCancellation)
{
    // Each session shares ownership of its queue with the scheduler.
    auto first = std::make_shared<ShardQueue>();
    auto cancelled = std::make_shared<ShardQueue>();
    auto last = std::make_shared<ShardQueue>();
    DeliveryScheduler scheduler;
    scheduler.start(first);
    scheduler.schedule(payload(1), 0ms);
    scheduler.wait();
    EXPECT_EQ(drain_ids(*first), (std::vector<size_t>{1}));
    scheduler.start(cancelled);
    scheduler.schedule(payload(2), 1h);
    scheduler.cancel_and_wait();
    EXPECT_FALSE(cancelled->wait_pop().has_value());
    scheduler.start(last);
    scheduler.schedule(payload(3), 0ms);
    scheduler.wait();
    EXPECT_EQ(drain_ids(*last), (std::vector<size_t>{3}));
}

TEST(DeliverySchedulerTest, RejectsSubmissionsOutsideAcceptingSession)
{
    auto queue = std::make_shared<ShardQueue>();
    auto other = std::make_shared<ShardQueue>();
    DeliveryScheduler scheduler;
    EXPECT_THROW(scheduler.schedule(payload(1), 0ms), std::logic_error);
    EXPECT_THROW(scheduler.schedule_at(payload(1), Clock::now()), std::logic_error);
    EXPECT_THROW(scheduler.finish_scheduling(), std::logic_error);
    scheduler.start(queue);
    EXPECT_THROW(scheduler.start(other), std::logic_error);
    scheduler.schedule(payload(2), 1h);
    scheduler.finish_scheduling();
    EXPECT_THROW(scheduler.schedule(payload(3), 0ms), std::logic_error);
    EXPECT_THROW(scheduler.schedule_at(payload(3), Clock::now()), std::logic_error);
    scheduler.cancel_and_wait();
    EXPECT_FALSE(queue->wait_pop().has_value());
}

TEST(DeliverySchedulerTest, RejectsInvalidDelaysWithoutLosingSession)
{
    auto queue = std::make_shared<ShardQueue>();
    DeliveryScheduler scheduler;
    scheduler.start(queue);
    EXPECT_THROW(scheduler.schedule(payload(1), -1ms), std::invalid_argument);
    EXPECT_THROW(scheduler.schedule(payload(2), Clock::duration::max()), std::invalid_argument);
    scheduler.schedule(payload(3), 0ms);
    scheduler.wait();
    EXPECT_EQ(drain_ids(*queue), (std::vector<size_t>{3}));
}

TEST(DeliverySchedulerTest, IdleWaitAndCancellationAreHarmless)
{
    DeliveryScheduler scheduler;
    EXPECT_NO_THROW(scheduler.wait());
    EXPECT_NO_THROW(scheduler.cancel_and_wait());
}

TEST(DeliverySchedulerTest, BatchOrderingPreservesMultiOutputAndEmptyPayloads)
{
    std::array<uint8_t, 2> first{12, 34}, second{56, 78};
    auto queue = std::make_shared<ShardQueue>();
    DeliveryScheduler scheduler;
    scheduler.start(queue);
    scheduler.schedule_batch({{20ms, {}}, {0ms, {first, second}}, {0ms, {second}}});
    scheduler.finish_scheduling();
    const auto batch = queue->wait_pop();
    ASSERT_TRUE(batch);
    ASSERT_EQ(batch->size(), 2u);
    EXPECT_EQ((*batch)[0].data(), first.data());
    EXPECT_EQ((*batch)[1].data(), second.data());
    EXPECT_EQ((*batch)[0][1], 34u);
    EXPECT_EQ((*batch)[1][0], 56u);
    const auto next = queue->wait_pop();
    ASSERT_TRUE(next);
    ASSERT_EQ(next->size(), 1u);
    EXPECT_EQ(next->front().data(), second.data());
    const auto ready = queue->wait_pop();
    ASSERT_TRUE(ready);
    EXPECT_TRUE(ready->empty());
    scheduler.wait();
    EXPECT_FALSE(queue->wait_pop());
}
