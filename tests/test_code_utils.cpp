#include "src/codes/utils.h"
#include <array>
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
