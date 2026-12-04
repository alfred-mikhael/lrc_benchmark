#include "src/codes/reed_solomon/reed_solomon.h"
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

        std::shared_ptr<ShardQueue> make_arrivals(std::span<const size_t> order)
        {
            auto arrivals = std::make_shared<ShardQueue>();
            for (size_t id : order)
                arrivals->push({id, buffers[id]});
            arrivals->close();
            return arrivals;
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

    TEST_F(ReedSolomonTest, RepairsEveryDataTargetForEveryArrivalOrder)
    {
        for (size_t target = 0; target < k; ++target)
        {
            std::vector<size_t> order;
            for (size_t id = 0; id < k + r; ++id)
                if (id != target)
                    order.push_back(id);
            do
            {
                SCOPED_TRACE(::testing::Message() << "target=" << target
                                                  << ", order=" << ::testing::PrintToString(order));
                std::vector<std::byte> output(shard_size);
                auto request = [target](size_t id)
                {
                    EXPECT_NE(id, target);
                    EXPECT_LT(id, k + r);
                    return true;
                };
                ASSERT_EQ(code.repair(target, make_arrivals(order), output, request), decode_status::success);
                EXPECT_EQ(output, buffers[target]);
            } while (std::next_permutation(order.begin(), order.end()));
        }
    }

    TEST_F(ReedSolomonTest, RepairsWithMaximumErasures)
    {
        // Target 2 and data shards 0 and 1 are unavailable.
        const std::array<size_t, 4> order{6, 3, 5, 4};
        std::vector<std::byte> output(shard_size);
        ASSERT_EQ(code.repair(2, make_arrivals(order), output,
                              [](size_t id)
                              { return id >= 3; }),
                  decode_status::success);
        EXPECT_EQ(output, buffers[2]);
    }

    TEST_F(ReedSolomonTest, FailsWhenTooFewRequestsAreAccepted)
    {
        auto arrivals = std::make_shared<ShardQueue>();
        arrivals->close();
        std::vector<std::byte> output(shard_size);
        EXPECT_EQ(code.repair(0, arrivals, output, [](size_t id)
                              { return id >= k; }),
                  decode_status::failure);
    }

    TEST_F(ReedSolomonTest, FailsWhenQueueClosesBeforeEnoughShardsArrive)
    {
        const std::array<size_t, 3> order{1, 2, 4};
        std::vector<std::byte> output(shard_size);
        EXPECT_EQ(code.repair(0, make_arrivals(order), output, [](size_t)
                              { return true; }),
                  decode_status::failure);
    }

    TEST_F(ReedSolomonTest, IgnoresDuplicateOutOfRangeAndUnrequestedArrivals)
    {
        auto arrivals = std::make_shared<ShardQueue>();
        // Deliver all accepted requests even when no redundant shards are requested.
        for (size_t id : {size_t{99}, size_t{0}, size_t{1}, size_t{4}, size_t{4}, size_t{2}, size_t{6}, size_t{3}, size_t{5}})
            arrivals->push({id, buffers[id < k + r ? id : 0]});
        arrivals->close();
        std::vector<std::byte> output(shard_size);
        ASSERT_EQ(code.repair(0, arrivals, output, [](size_t id)
                              { return id != 1; }),
                  decode_status::success);
        EXPECT_EQ(output, buffers[0]);
    }

    TEST_F(ReedSolomonTest, DecodesDirectlyWithoutRequestsOrQueue)
    {
        const std::vector<shard> data{{3, buffers[3]}};
        const std::vector<shard> parity{{6, buffers[6]}, {4, buffers[4]}, {5, buffers[5]}};
        std::vector<std::byte> output(shard_size);
        ASSERT_EQ(code.decode(2, data, parity, output), decode_status::success);
        EXPECT_EQ(output, buffers[2]);
    }

    TEST_F(ReedSolomonTest, DirectDecodeRejectsInvalidHelpersAndTargets)
    {
        const std::vector<shard> data{{1, buffers[1]}, {2, buffers[2]}, {3, buffers[3]}};
        const std::vector<shard> parity{{4, buffers[4]}};
        std::vector<std::byte> output(shard_size);
        EXPECT_EQ(code.decode(k, data, parity, output), decode_status::failure);
        EXPECT_EQ(code.decode(1, data, parity, output), decode_status::failure);
        EXPECT_EQ(code.decode(0, data, {}, output), decode_status::failure);
        auto invalid_data = data;
        invalid_data[1] = invalid_data[0];
        EXPECT_EQ(code.decode(0, invalid_data, parity, output), decode_status::failure);
        invalid_data = data;
        invalid_data[0].shard_id = k;
        EXPECT_EQ(code.decode(0, invalid_data, parity, output), decode_status::failure);
        invalid_data = data;
        invalid_data[0].data = invalid_data[0].data.first(shard_size - 1);
        EXPECT_EQ(code.decode(0, invalid_data, parity, output), decode_status::failure);
        for (size_t id : {size_t{1}, k + r})
        {
            const std::vector<shard> invalid_parity{{id, buffers[4]}};
            EXPECT_EQ(code.decode(0, data, invalid_parity, output), decode_status::failure);
        }
        const std::vector<shard> duplicates{{4, buffers[4]}, {4, buffers[4]}};
        EXPECT_EQ(code.decode(0, std::span<const shard>(data).first(2), duplicates, output),
                  decode_status::failure);
    }

    TEST_F(ReedSolomonTest, RejectsWrongShardSize)
    {
        auto arrivals = std::make_shared<ShardQueue>();
        arrivals->push({1, std::span<const std::byte>(buffers[1]).first(shard_size - 1)});
        arrivals->close();
        std::vector<std::byte> output(shard_size);
        EXPECT_EQ(code.repair(0, arrivals, output, [](size_t)
                              { return true; }),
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
