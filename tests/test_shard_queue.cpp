#include "src/shard_queue.h"
#include <thread>
#include <array>

namespace
{
    AggregateResponse single(uint8_t value)
    {
        return {{std::make_shared<uint8_t[]>(1, value)}, 1};
    }
}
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
    queue.push({OperationId{7}, single(1)});
    queue.push({OperationId{7}, single(2)});
    queue.close();
    auto first = queue.wait_pop();
    ASSERT_TRUE(first.has_value());
    EXPECT_EQ(std::get<AggregateResponse>(first->payload).data.front()[0], 1u);
    auto second = queue.wait_pop();
    ASSERT_TRUE(second.has_value());
    EXPECT_EQ(std::get<AggregateResponse>(second->payload).data.front()[0], 2u);
    EXPECT_FALSE(queue.wait_pop().has_value());
}

TEST(ShardQueueTest, TryPopDrainsPendingShards)
{
    ShardQueue queue;
    queue.push({OperationId{7}, single(1)});
    queue.push({OperationId{7}, single(2)});
    queue.close();
    auto first = queue.try_pop();
    ASSERT_TRUE(first.has_value());
    EXPECT_EQ(std::get<AggregateResponse>(first->payload).data.front()[0], 1u);
    auto second = queue.try_pop();
    ASSERT_TRUE(second.has_value());
    EXPECT_EQ(std::get<AggregateResponse>(second->payload).data.front()[0], 2u);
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
    queue.push({OperationId{7}, single(3)});
    auto result = consumer.get();
    ASSERT_TRUE(result.has_value());
    EXPECT_EQ(std::get<AggregateResponse>(result->payload).data.front()[0], 3u);
}

TEST(ShardQueueTest, TryPopCalledBeforePush)
{
    ShardQueue queue;
    EXPECT_FALSE(queue.try_pop().has_value());
    queue.push({OperationId{7}, single(3)});
    auto result = queue.try_pop();
    ASSERT_TRUE(result.has_value());
    EXPECT_EQ(std::get<AggregateResponse>(result->payload).data.front()[0], 3u);
    EXPECT_FALSE(queue.try_pop().has_value());
}

TEST(ShardQueueTest, TryPopUnlocked)
{
    ShardQueue queue;
    queue.push({OperationId{7}, single(4)});
    auto result = queue.try_pop();
    ASSERT_TRUE(result.has_value());
    EXPECT_EQ(std::get<AggregateResponse>(result->payload).data.front()[0], 4u);
    EXPECT_FALSE(queue.try_pop().has_value());
}

TEST(ShardQueueTest, WaitPopUnlocked)
{
    ShardQueue queue;
    queue.push({OperationId{7}, single(5)});
    auto result = queue.wait_pop();
    ASSERT_TRUE(result.has_value());
    EXPECT_EQ(std::get<AggregateResponse>(result->payload).data.front()[0], 5u);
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
    auto first = std::make_shared<uint8_t[]>(2), second = std::make_shared<uint8_t[]>(2);
    std::jthread producer([&] {
        first[0] = 12;
        first[1] = 34;
        second[0] = 56;
        second[1] = 78;
        queue.push({OperationId{8}, AggregateResponse{{first, second}, 2}});
        queue.push({});
        queue.close();
    });
    const auto batch = queue.wait_pop();
    ASSERT_TRUE(batch);
    ASSERT_EQ(std::get<AggregateResponse>(batch->payload).data.size(), 2u);
    EXPECT_EQ(std::get<AggregateResponse>(batch->payload).data[0].get(), first.get());
    EXPECT_EQ(std::get<AggregateResponse>(batch->payload).data[1].get(), second.get());
    EXPECT_EQ(std::get<AggregateResponse>(batch->payload).data[0][0], 12u);
    EXPECT_EQ(std::get<AggregateResponse>(batch->payload).data[1][1], 78u);
    const auto ready = queue.wait_pop();
    ASSERT_TRUE(ready);
    EXPECT_TRUE(std::get<DirectShardResponse>(ready->payload).data.empty());
    EXPECT_FALSE(queue.wait_pop());
}
