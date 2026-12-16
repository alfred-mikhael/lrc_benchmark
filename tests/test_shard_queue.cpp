#include "src/shard_queue.h"
#include <thread>
#include <array>

namespace { constexpr std::array<uint8_t, 5> values{1, 2, 3, 4, 5}; }
#include <future>
#include <latch>
#include <gtest/gtest.h>

TEST(ShardQueueTest, EmptyQueueReturnsNoShard)
{
    ShardQueue queue;
    EXPECT_FALSE(queue.try_pop().has_value());
}

TEST(ShardQueueTest, RejectsPushAfterRepeatedClosure)
{
    ShardQueue queue;
    queue.close();
    queue.close();
    EXPECT_THROW(queue.push({}), std::logic_error);
    EXPECT_FALSE(queue.wait_pop());
}

TEST(ShardQueueTest, WaitPopDrainsPendingShards)
{
    ShardQueue queue;
    queue.push({RequestId{7}, AggregateResponse{{std::span(values).subspan(0, 1)}}});
    queue.push({RequestId{7}, AggregateResponse{{std::span(values).subspan(1, 1)}}});
    queue.close();
    auto first = queue.wait_pop();
    ASSERT_TRUE(first.has_value());
    EXPECT_EQ(std::get<AggregateResponse>(first->payload).data.front().front(), 1u);
    auto second = queue.wait_pop();
    ASSERT_TRUE(second.has_value());
    EXPECT_EQ(std::get<AggregateResponse>(second->payload).data.front().front(), 2u);
    EXPECT_FALSE(queue.wait_pop().has_value());
}

TEST(ShardQueueTest, TryPopDrainsPendingShards)
{
    ShardQueue queue;
    queue.push({RequestId{7}, AggregateResponse{{std::span(values).subspan(0, 1)}}});
    queue.push({RequestId{7}, AggregateResponse{{std::span(values).subspan(1, 1)}}});
    queue.close();
    auto first = queue.try_pop();
    ASSERT_TRUE(first.has_value());
    EXPECT_EQ(std::get<AggregateResponse>(first->payload).data.front().front(), 1u);
    auto second = queue.try_pop();
    ASSERT_TRUE(second.has_value());
    EXPECT_EQ(std::get<AggregateResponse>(second->payload).data.front().front(), 2u);
    EXPECT_FALSE(queue.try_pop().has_value());
}

TEST(ShardQueueTest, WaitPopCalledBeforePush)
{
    ShardQueue queue;
    std::latch started{1};
    auto consumer = std::async(std::launch::async, [&]
                               {
        started.count_down();
        return queue.wait_pop(); });
    // Synchronizes consumer startup, not the exact entry into cv.wait().
    started.wait();
    queue.push({RequestId{7}, AggregateResponse{{std::span(values).subspan(2, 1)}}});
    auto result = consumer.get();
    ASSERT_TRUE(result.has_value());
    EXPECT_EQ(std::get<AggregateResponse>(result->payload).data.front().front(), 3u);
}

TEST(ShardQueueTest, TryPopCalledBeforePush)
{
    ShardQueue queue;
    EXPECT_FALSE(queue.try_pop().has_value());
    queue.push({RequestId{7}, AggregateResponse{{std::span(values).subspan(2, 1)}}});
    auto result = queue.try_pop();
    ASSERT_TRUE(result.has_value());
    EXPECT_EQ(std::get<AggregateResponse>(result->payload).data.front().front(), 3u);
    EXPECT_FALSE(queue.try_pop().has_value());
}

TEST(ShardQueueTest, TryPopUnlocked)
{
    ShardQueue queue;
    queue.push({RequestId{7}, AggregateResponse{{std::span(values).subspan(3, 1)}}});
    auto result = queue.try_pop();
    ASSERT_TRUE(result.has_value());
    EXPECT_EQ(std::get<AggregateResponse>(result->payload).data.front().front(), 4u);
    EXPECT_FALSE(queue.try_pop().has_value());
}

TEST(ShardQueueTest, WaitPopUnlocked)
{
    ShardQueue queue;
    queue.push({RequestId{7}, AggregateResponse{{std::span(values).subspan(4, 1)}}});
    auto result = queue.wait_pop();
    ASSERT_TRUE(result.has_value());
    EXPECT_EQ(std::get<AggregateResponse>(result->payload).data.front().front(), 5u);
    EXPECT_FALSE(queue.try_pop().has_value());
}

TEST(ShardQueueTest, WaitPopExitsOnClose)
{
    ShardQueue queue;
    std::latch started{1};
    auto consumer = std::async(std::launch::async, [&]
                               {
        started.count_down();
        return queue.wait_pop(); });
    started.wait();
    queue.close();
    EXPECT_FALSE(consumer.get().has_value());
}

TEST(ShardQueueTest, TryPopDoesNothingOnClosed)
{
    ShardQueue queue;
    queue.close();
    EXPECT_FALSE(queue.try_pop().has_value());
    EXPECT_FALSE(queue.try_pop().has_value());
}

TEST(ShardQueueTest, PublishesCompletedBuffersAndDistinguishesReadinessFromClosure)
{
    ShardQueue queue;
    std::array<uint8_t, 2> first{}, second{};
    std::jthread producer([&] {
        first = {12, 34};
        second = {56, 78};
        queue.push({RequestId{8}, AggregateResponse{{first, second}}});
        queue.push({});
        queue.close();
    });
    const auto batch = queue.wait_pop();
    ASSERT_TRUE(batch);
    ASSERT_EQ(std::get<AggregateResponse>(batch->payload).data.size(), 2u);
    EXPECT_EQ(std::get<AggregateResponse>(batch->payload).data[0].data(), first.data());
    EXPECT_EQ(std::get<AggregateResponse>(batch->payload).data[1].data(), second.data());
    EXPECT_EQ(std::get<AggregateResponse>(batch->payload).data[0][0], 12u);
    EXPECT_EQ(std::get<AggregateResponse>(batch->payload).data[1][1], 78u);
    const auto ready = queue.wait_pop();
    ASSERT_TRUE(ready);
    EXPECT_TRUE(std::get<DirectShardResponse>(ready->payload).data.empty());
    EXPECT_FALSE(queue.wait_pop());
}
