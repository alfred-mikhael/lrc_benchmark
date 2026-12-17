#include "src/codes/reed_solomon/reed_solomon.h"
#include "test_shard.h"
#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <vector>

namespace
{
    class ReedSolomonTest : public ::testing::Test
    {
    protected:
        static constexpr size_t k = 4, r = 3, shard_size = 17;
        ReedSolomonCode code{k, r, 1};
        std::vector<std::vector<std::byte>> buffers{
            k + r, std::vector<std::byte>(shard_size)};

        void SetUp() override
        {
            std::vector<std::span<const std::byte>> data;
            std::vector<std::span<std::byte>> parity;
            for (size_t id = 0; id < k; ++id)
            {
                for (size_t offset = 0; offset < shard_size; ++offset)
                    buffers[id][offset] = std::byte((id * 71 + offset * 13) % 256);
                data.emplace_back(buffers[id]);
            }
            for (size_t id = k; id < k + r; ++id)
                parity.emplace_back(buffers[id]);
            code.encode(data, parity);
        }

    };

    TEST(ReedSolomonEncodingTest, MatchesKnownCauchyCoefficients)
    {
        ReedSolomonCode code(2, 2, 1);
        const std::array<std::byte, 3> first{std::byte{1}, std::byte{0}, std::byte{1}};
        const std::array<std::byte, 3> second{std::byte{0}, std::byte{1}, std::byte{1}};
        std::array<std::byte, 3> p0{}, p1{};
        code.encode({first, second}, {p0, p1});
        // In GF(256) with polynomial 0x11D: inverse(2)=142, inverse(3)=244.
        const std::array<std::byte, 3> expected0{std::byte{142}, std::byte{244}, std::byte{122}};
        const std::array<std::byte, 3> expected1{std::byte{244}, std::byte{142}, std::byte{122}};
        EXPECT_EQ(p0, expected0);
        EXPECT_EQ(p1, expected1);
    }

    TEST_F(ReedSolomonTest, DecodesDirectlyWithoutRequestsOrQueue)
    {
        const std::vector<shard> data{copy_test_shard({3}, buffers[3])};
        const std::vector<shard> parity{copy_test_shard({6}, buffers[6]), copy_test_shard({4}, buffers[4]), copy_test_shard({5}, buffers[5])};
        std::vector<std::byte> output(shard_size);
        ASSERT_EQ(code.decode(ShardId{2}, data, parity, output), decode_status::success);
        EXPECT_EQ(output, buffers[2]);
    }

    TEST_F(ReedSolomonTest, DirectDecodeRejectsInvalidHelpersAndTargets)
    {
        const std::vector<shard> data{copy_test_shard({1}, buffers[1]), copy_test_shard({2}, buffers[2]), copy_test_shard({3}, buffers[3])};
        const std::vector<shard> parity{copy_test_shard({4}, buffers[4])};
        std::vector<std::byte> output(shard_size);
        EXPECT_EQ(code.decode(ShardId{k}, data, parity, output), decode_status::failure);
        EXPECT_EQ(code.decode(ShardId{1}, data, parity, output), decode_status::failure);
        EXPECT_EQ(code.decode(ShardId{0}, data, {}, output), decode_status::failure);
        auto invalid_data = data;
        invalid_data[1] = invalid_data[0];
        EXPECT_EQ(code.decode(ShardId{0}, invalid_data, parity, output), decode_status::failure);
        invalid_data = data;
        invalid_data[0].shard_id = ShardId{k};
        EXPECT_EQ(code.decode(ShardId{0}, invalid_data, parity, output), decode_status::failure);
        invalid_data = data;
        invalid_data[0].shard_size = shard_size - 1;
        EXPECT_EQ(code.decode(ShardId{0}, invalid_data, parity, output), decode_status::failure);
        for (size_t id : {size_t{1}, k + r})
        {
            const std::vector<shard> invalid_parity{copy_test_shard({id}, buffers[4])};
            EXPECT_EQ(code.decode(ShardId{0}, data, invalid_parity, output), decode_status::failure);
        }
        const std::vector<shard> duplicates{copy_test_shard({4}, buffers[4]), copy_test_shard({4}, buffers[4])};
        EXPECT_EQ(code.decode(ShardId{0}, std::span<const shard>(data).first(2), duplicates, output),
                  decode_status::failure);
    }

    TEST(ReedSolomonEncodingTest, SupportsFullFieldSize)
    {
        ReedSolomonCode code(255, 1, 1);
        std::vector<std::byte> data(255, std::byte{1});
        std::vector<std::span<const std::byte>> inputs;
        for (auto const &value : data)
            inputs.emplace_back(&value, 1);
        std::array<std::byte, 1> parity{};
        code.encode(inputs, {parity});
        // The row contains every nonzero field element's inverse; their XOR is zero.
        EXPECT_EQ(parity[0], std::byte{0});
    }

#ifndef NDEBUG
    TEST(ReedSolomonDeathTest, RejectsInvalidDimensions)
    {
        EXPECT_DEATH((ReedSolomonCode{0, 1, 1}), "Assertion");
        EXPECT_DEATH((ReedSolomonCode{255, 2, 1}), "Assertion");
    }
#endif
}
