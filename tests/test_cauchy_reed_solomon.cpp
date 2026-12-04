#include "src/codes/reed_solomon/cauchy_rs.h"
#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <bit>
#include <random>
#include <tuple>

namespace
{
    // Packet length, strip count, and worker count.
    using Configuration = std::tuple<size_t, uint8_t, uint16_t>;

    class CauchyReedSolomonTest : public ::testing::TestWithParam<Configuration>
    {
    protected:
        static constexpr size_t k = 4, r = 3, w = 8;
        size_t packet_size = std::get<0>(GetParam());
        uint8_t strips = std::get<1>(GetParam());
        size_t shard_size = packet_size * w * strips;
        CauchyReedSolomonCode code{k, r, w, strips, std::get<2>(GetParam())};
        std::vector<std::vector<std::byte>> buffers{k + r, std::vector<std::byte>(shard_size)};

        void SetUp() override
        {
            std::mt19937 generator(42);
            std::vector<std::span<const std::byte>> data;
            std::vector<std::span<std::byte>> parity;
            for (size_t d = 0; d < k; ++d)
            {
                for (auto &value : buffers[d])
                    value = std::byte(generator() & 255);
                data.emplace_back(buffers[d]);
            }
            for (size_t p = k; p < k + r; ++p)
                parity.emplace_back(buffers[p]);
            code.encode(data, parity);
        }

        // Assemble a field symbol from one bit position across the packets.
        uint8_t input_symbol(size_t d, size_t strip, size_t offset, size_t bit) const
        {
            uint8_t symbol = 0;
            for (size_t packet = 0; packet < w; ++packet)
            {
                const auto value = std::to_integer<uint8_t>(buffers[d][(strip * w + packet) * packet_size + offset]);
                symbol |= ((value >> bit) & 1u) << packet;
            }
            return symbol;
        }

        std::vector<std::byte> reference_parity(size_t p) const
        {
            std::vector<std::byte> expected(shard_size);
            for (size_t s = 0; s < strips; ++s)
                for (size_t offset = 0; offset < packet_size; ++offset)
                    for (size_t bit = 0; bit < 8; ++bit)
                    {
                        uint8_t result = 0;
                        for (size_t d = 0; d < k; ++d)
                            result ^= GF256::mult(GF256::inv((k + p) ^ d), input_symbol(d, s, offset, bit));
                        for (size_t packet = 0; packet < w; ++packet)
                            expected[(s * w + packet) * packet_size + offset] |= std::byte(((result >> packet) & 1u) << bit);
                    }
            return expected;
        }

        std::shared_ptr<ShardQueue> arrivals(std::span<const size_t> ids)
        {
            auto queue = std::make_shared<ShardQueue>();
            for (size_t id : ids)
                queue->push({id, buffers[id < k + r ? id : 0]});
            queue->close();
            return queue;
        }
    };

    TEST_P(CauchyReedSolomonTest, EncodingMatchesFieldArithmetic)
    {
        for (size_t p = 0; p < r; ++p)
            EXPECT_EQ(buffers[k + p], reference_parity(p));
        EXPECT_EQ(code.num_data_shards(), k);
        EXPECT_EQ(code.num_global_shards(), r);
        EXPECT_EQ(code.num_local_shards(), 0);
        EXPECT_EQ(code.get_layout_info().pad_to, w * strips);
    }

    TEST_P(CauchyReedSolomonTest, DecodesEveryRecoverableHelperSubset)
    {
        for (size_t target = 0; target < k; ++target)
            for (unsigned mask = 0; mask < (1u << (k + r)); ++mask)
            {
                if ((mask & (1u << target)) || std::popcount(mask) < int(k))
                    continue;
                SCOPED_TRACE(::testing::Message() << "target=" << target << ", mask=" << mask);
                std::vector<shard> data, parity;
                // Reverse IDs to exercise noncanonical helper ordering.
                for (size_t id = k + r; id-- > 0;)
                    if (mask & (1u << id))
                        (id < k ? data : parity).push_back({id, buffers[id]});
                std::vector<std::byte> output(shard_size);
                ASSERT_EQ(code.decode(target, data, parity, output), decode_status::success);
                EXPECT_EQ(output, buffers[target]);
            }
    }

    TEST_P(CauchyReedSolomonTest, RepairsMaximumErasuresInEveryArrivalOrder)
    {
        std::array<size_t, 4> ids{3, 4, 5, 6};
        do
        {
            std::vector<std::byte> output(shard_size);
            ASSERT_EQ(code.repair(2, arrivals(ids), output, [](size_t id) { return id >= 3; }), decode_status::success);
            EXPECT_EQ(output, buffers[2]);
        } while (std::next_permutation(ids.begin(), ids.end()));
    }

    TEST_P(CauchyReedSolomonTest, RepairHandlesInvalidArrivalsAndUnavailableHelpers)
    {
        std::vector<std::byte> output(shard_size);
        const std::array<size_t, 9> noisy{99, 0, 1, 4, 4, 2, 6, 3, 5};
        ASSERT_EQ(code.repair(0, arrivals(noisy), output, [](size_t id) { return id != 1; }), decode_status::success);
        EXPECT_EQ(output, buffers[0]);
        const std::array<size_t, 3> few{1, 2, 4};
        EXPECT_EQ(code.repair(0, arrivals(few), output, [](size_t) { return true; }), decode_status::failure);
        EXPECT_EQ(code.repair(0, arrivals({}), output, [](size_t id) { return id >= k; }), decode_status::failure);
        auto wrong_size = std::make_shared<ShardQueue>();
        wrong_size->push({1, std::span<const std::byte>(buffers[1]).first(shard_size - 1)});
        wrong_size->close();
        EXPECT_EQ(code.repair(0, wrong_size, output, [](size_t) { return true; }), decode_status::failure);
    }

    TEST_P(CauchyReedSolomonTest, RejectsInvalidDecodeInputs)
    {
        const std::vector<shard> data{{1, buffers[1]}, {2, buffers[2]}, {3, buffers[3]}};
        const std::vector<shard> parity{{4, buffers[4]}};
        std::vector<std::byte> output(shard_size);
        EXPECT_EQ(code.decode(k, data, parity, output), decode_status::failure);
        EXPECT_EQ(code.decode(1, data, parity, output), decode_status::failure);
        EXPECT_EQ(code.decode(0, data, {}, output), decode_status::failure);
        auto invalid = data;
        invalid[1] = invalid[0];
        EXPECT_EQ(code.decode(0, invalid, parity, output), decode_status::failure);
        invalid = data;
        invalid[0].shard_id = k;
        EXPECT_EQ(code.decode(0, invalid, parity, output), decode_status::failure);
        invalid = data;
        invalid[0].data = invalid[0].data.first(shard_size - 1);
        EXPECT_EQ(code.decode(0, invalid, parity, output), decode_status::failure);
        for (size_t id : {size_t{1}, k + r})
        {
            const std::array<shard, 1> bad_parity{{{id, buffers[4]}}};
            EXPECT_EQ(code.decode(0, data, bad_parity, output), decode_status::failure);
        }
        const std::array<shard, 2> duplicates{{{4, buffers[4]}, {4, buffers[4]}}};
        EXPECT_EQ(code.decode(0, std::span(data).first(2), duplicates, output), decode_status::failure);
        auto short_data = data;
        auto short_parity = parity;
        for (auto &s : short_data)
            s.data = s.data.first(shard_size - 1);
        short_parity[0].data = short_parity[0].data.first(shard_size - 1);
        EXPECT_EQ(code.decode(0, short_data, short_parity, std::span(output).first(shard_size - 1)), decode_status::failure);
    }

    INSTANTIATE_TEST_SUITE_P(PacketLayouts, CauchyReedSolomonTest,
        ::testing::Combine(::testing::Values(size_t{1}, size_t{31}, size_t{32}, size_t{33}),
                           ::testing::Values(uint8_t{1}, uint8_t{3}),
                           ::testing::Values(uint16_t{1}, uint16_t{2})));

    TEST(CauchyReedSolomonEncodingTest, SupportsFullFieldSize)
    {
        CauchyReedSolomonCode code(255, 1, 8, 1, 1);
        std::array<std::byte, 8> data;
        data.fill(std::byte{0xA5});
        std::vector<std::span<const std::byte>> inputs(255, data);
        std::array<std::byte, 8> parity{};
        code.encode(inputs, {parity});
        EXPECT_EQ(parity, (std::array<std::byte, 8>{}));
    }

    TEST(CauchyReedSolomonEncodingTest, RejectsUnsupportedFieldWidth)
    {
        EXPECT_THROW((CauchyReedSolomonCode{4, 3, 4, 1, 1}), std::logic_error);
    }
}
