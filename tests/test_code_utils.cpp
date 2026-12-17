#include "src/codes/utils.h"
#include <array>
#include <limits>
#include <gtest/gtest.h>

TEST(CodeUtilsTest, ByteViewsPreserveStorageAndConstness)
{
    std::array<std::byte, 2> bytes{std::byte{1}, std::byte{255}};
    auto writable = to_uint8_span(std::span<std::byte>(bytes));
    auto readonly = to_uint8_span(std::span<const std::byte>(bytes));
    EXPECT_EQ(writable.data(), readonly.data());
    EXPECT_EQ(writable.size(), bytes.size());
    writable[0] = 42;
    EXPECT_EQ(bytes[0], std::byte{42});
    EXPECT_EQ(readonly[1], 255);
    EXPECT_TRUE(to_uint8_span(std::span<std::byte>{}).empty());
    EXPECT_TRUE(to_uint8_span(std::span<const std::byte>{}).empty());
}

TEST(CodeUtilsTest, ReceiveCountsResponsesAndPreservesPayloadsAndExtraEntries)
{
    auto bytes = std::make_shared<uint8_t[]>(1, 42);
    const shard helper{ShardId{3}, std::make_shared<std::byte[]>(1, std::byte{42}), 1};
    ShardQueue queue;
    queue.push({OperationId{7}, DirectShardResponse{{helper, helper}, 1}});
    queue.push({OperationId{7}, AggregateResponse{{bytes}, 1}});
    queue.push({OperationId{9}, DirectShardResponse{}});
    queue.close();
    auto responses = receive_n(queue, 2);
    ASSERT_TRUE(responses);
    ASSERT_EQ(responses->size(), 2u);
    EXPECT_EQ((*responses)[0].id, OperationId{7});
    EXPECT_EQ((*responses)[1].id, OperationId{7});
    const auto &direct = std::get<DirectShardResponse>((*responses)[0].payload).data;
    EXPECT_EQ(direct.size(), 2u);
    EXPECT_EQ(direct.front().data(), helper.data());
    EXPECT_EQ(std::get<AggregateResponse>((*responses)[1].payload).data.front(), bytes);
    auto remaining = receive_n(queue, 1);
    ASSERT_TRUE(remaining);
    EXPECT_EQ(remaining->front().id, OperationId{9});
    EXPECT_FALSE(receive_n(queue, 1));
}

TEST(CodeUtilsTest, ZeroReceivesDoNotConsumeAndEarlyClosureDiscardsPartialResults)
{
    ShardQueue queue;
    queue.push({OperationId{1}, DirectShardResponse{}});
    auto empty = receive_n(queue, 0);
    ASSERT_TRUE(empty);
    EXPECT_TRUE(empty->empty());
    queue.close();
    EXPECT_FALSE(receive_n(queue, 2));
    EXPECT_FALSE(queue.try_pop());
    EXPECT_TRUE(receive_n(queue, 0).has_value());
}

TEST(CodeUtilsTest, ReceiveReservesBeforeConsuming)
{
    ShardQueue queue;
    queue.push({OperationId{5}, DirectShardResponse{}});
    EXPECT_THROW(receive_n(queue, std::numeric_limits<size_t>::max()), std::length_error);
    auto response = queue.try_pop();
    ASSERT_TRUE(response);
    EXPECT_EQ(response->id, OperationId{5});
}

TEST(CodeUtilsTest, MissingIdsHandleOrderingDuplicatesAndEmptyLayouts)
{
    const std::array<ShardId, 3> present{ShardId{3}, ShardId{1}, ShardId{3}};
    EXPECT_EQ(get_missing_ids(present, 5), (std::vector<ShardId>{{0}, {2}, {4}}));
    EXPECT_EQ(get_missing_ids({}, 2), (std::vector<ShardId>{{0}, {1}}));
    EXPECT_TRUE(get_missing_ids({}, 0).empty());
    EXPECT_THROW(get_missing_ids(present, 3), std::invalid_argument);
    const std::array<ShardId, 2> all{ShardId{1}, ShardId{0}};
    EXPECT_TRUE(get_missing_ids(all, 2).empty());
}

TEST(CodeUtilsTest, AllocationsAreIndependentZeroInitializedAndMovable)
{
    auto buffers = allocate_shard_buffer(3, 33);
    ASSERT_EQ(buffers.size(), 3u);
    for (const auto &buffer : buffers)
        for (size_t i = 0; i < 33; ++i)
            EXPECT_EQ(buffer[i], 0);
    buffers[0][0] = 42;
    EXPECT_EQ(buffers[1][0], 0);
    auto owned = std::move(buffers[0]);
    buffers.clear();
    EXPECT_EQ(owned[0], 42);
    EXPECT_TRUE(allocate_shard_buffer(0, 33).empty());
    EXPECT_EQ(allocate_shard_buffer(3, 0).size(), 3u);
}
