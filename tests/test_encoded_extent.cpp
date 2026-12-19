#include "src/encoded_extent.h"
#include "src/codes/reed_solomon/reed_solomon.h"
#include <gtest/gtest.h>

TEST(EncodedExtentTest, InitializesOnlyLogicalBytesAndRetainsShardAfterDestruction)
{
    ReedSolomonCode code(2, 1, 1);
    std::shared_ptr<const std::byte[]> retained;
    size_t count = 0;
    {
        EncodedExtent extent(code, 7, [&](auto bytes) {
            for (auto &byte : bytes) byte = std::byte(++count);
        });
        EXPECT_EQ(count, 7u);
        EXPECT_EQ(extent.shard_size(), 4u);
        EXPECT_EQ(extent.num_shards(), 3u);
        EXPECT_THROW(extent.shard({3}), std::out_of_range);
        retained = extent.shard({1});
    }
    EXPECT_EQ(retained[0], std::byte{5});
    EXPECT_EQ(retained[2], std::byte{7});
    EXPECT_EQ(retained[3], std::byte{0});
}

TEST(EncodedExtentTest, RejectsEmptyExtent)
{
    ReedSolomonCode code(2, 1, 1);
    EXPECT_THROW(EncodedExtent(code, 0), std::invalid_argument);
}
