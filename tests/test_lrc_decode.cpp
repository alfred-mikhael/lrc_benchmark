#include "src/codes/lrc/replica_code.h"
#include "src/codes/reed_solomon/reed_solomon.h"
#include <gtest/gtest.h>
#include <array>

TEST(LRCDecodeTest, ReplicaDecodesDataAndParityThroughInterface)
{
    ReplicaCode implementation(0, 3);
    const ErasureCode &code = implementation;
    const std::array<std::byte, 2> input{std::byte{42}, std::byte{255}};
    const std::array<shard, 2> parity{{{1, input}, {2, input}}};
    std::array<std::byte, 2> output{};
    ASSERT_EQ(code.decode(0, {}, parity, output), decode_status::success);
    EXPECT_EQ(output, input);
    const std::array<shard, 1> data{{{0, input}}};
    output.fill(std::byte{0});
    ASSERT_EQ(code.decode(2, data, {}, output), decode_status::success);
    EXPECT_EQ(output, input);
}

TEST(LRCDecodeTest, ReplicaRejectsInvalidHelpers)
{
    ReplicaCode implementation(0, 3);
    const ErasureCode &code = implementation;
    const std::array<std::byte, 2> input{};
    std::array<std::byte, 2> output{};
    EXPECT_EQ(code.decode(0, {}, {}, output), decode_status::failure);
    for (size_t id : {size_t{0}, size_t{3}})
    {
        const std::array<shard, 1> helpers{{{id, input}}};
        EXPECT_EQ(code.decode(0, {}, helpers, output), decode_status::failure);
    }
    const std::array<shard, 2> duplicates{{{1, input}, {1, input}}};
    EXPECT_EQ(code.decode(0, {}, duplicates, output), decode_status::failure);
    const std::array<shard, 1> wrong_size{{{1, std::span<const std::byte>(input).first(1)}}};
    EXPECT_EQ(code.decode(0, {}, wrong_size, output), decode_status::failure);
    const std::array<shard, 1> misplaced{{{1, input}}};
    EXPECT_EQ(code.decode(0, misplaced, {}, output), decode_status::failure);
    EXPECT_EQ(code.decode(3, {}, misplaced, output), decode_status::failure);
}

TEST(LRCDecodeTest, ReedSolomonAcceptsExtraHelpersThroughInterface)
{
    ReedSolomonCode implementation(2, 2, 1);
    const ErasureCode &code = implementation;
    const std::array<std::byte, 2> first{std::byte{7}, std::byte{12}};
    const std::array<std::byte, 2> second{std::byte{99}, std::byte{5}};
    std::array<std::byte, 2> p0{}, p1{}, output{};
    code.encode({first, second}, {p0, p1});
    const std::array<shard, 1> data{{{1, second}}};
    const std::array<shard, 2> parity{{{2, p0}, {3, p1}}};
    ASSERT_EQ(code.decode(0, data, parity, output), decode_status::success);
    EXPECT_EQ(output, first);
}
