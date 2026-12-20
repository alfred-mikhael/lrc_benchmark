#include "src/codes/lrc/azure_lrc.h"
#include "src/codes/lrc/replica_code.h"
#include "src/codes/reed_solomon/cauchy_rs.h"
#include "src/codes/reed_solomon/reed_solomon.h"
#include "src/encoded_extent.h"
#include <gtest/gtest.h>
#include <random>

namespace
{
    void check_partitions(const LinearCode &code, ShardId target, std::vector<ShardId> helpers)
    {
        EncodedExtent extent(code, 744 * code.num_data_shards(), [](auto bytes) {
            std::mt19937 random(57);
            for (auto &value : bytes)
                value = std::byte(random() & 255);
        });
        const auto weights = code.reconstruction_coefficients(target, helpers);
        ASSERT_EQ(weights.size(), helpers.size());
        std::vector<uint8_t> result(extent.shard_size());
        for (size_t group = 0; group < 2; ++group)
        {
            std::vector<std::span<const uint8_t>> inputs;
            std::vector<uint8_t> coefficients;
            for (size_t i = group; i < helpers.size(); i += 2)
            {
                auto data = extent.shard(helpers[i]);
                inputs.emplace_back(reinterpret_cast<const uint8_t *>(data.get()), result.size());
                coefficients.push_back(weights[i]);
            }
            std::vector<uint8_t> part(result.size());
            ASSERT_EQ(code.partial_decode(inputs, coefficients, part), decode_status::success);
            for (size_t i = 0; i < part.size(); ++i)
                result[i] ^= part[i];
        }
        const auto expected = extent.shard(target);
        for (size_t i = 0; i < result.size(); ++i)
            ASSERT_EQ(std::byte(result[i]), expected[i]) << i;
    }

    TEST(PartialDecode, ReconstructsDataAndParityInBothLayouts)
    {
        ReedSolomonCode rs(4, 3, 1);
        CauchyReedSolomonCode crs(4, 3, 8, 3, 1);
        for (const LinearCode *code : std::initializer_list<const LinearCode *>{&rs, &crs})
        {
            check_partitions(*code, {1}, {{5}, {0}, {4}, {2}});
            check_partitions(*code, {6}, {{5}, {0}, {4}, {2}, {3}});
        }
    }

    TEST(PartialDecode, SupportsLocalAndGlobalEquations)
    {
        AzureLRC code(1);
        check_partitions(code, {7}, {{13}, {6}, {8}, {9}, {10}, {11}});
        // Helper 12 depends on the preceding six. The later pivot weights
        // must still line up with the second group's helpers.
        check_partitions(code, {7}, {{0}, {1}, {2}, {3}, {4}, {5}, {12},
                                     {13}, {6}, {8}, {9}, {10}, {11}});
        check_partitions(code, {0}, {{14}, {15}, {2}, {3}, {4}, {5}, {6}, {7}, {8}, {9}, {10}, {11}});
        const ShardId unrelated[] = {{6}, {7}, {8}, {9}, {10}, {11}, {13}};
        EXPECT_TRUE(code.reconstruction_coefficients({0}, unrelated).empty());
    }

    TEST(PartialDecode, HandlesDependentReplicasAndEmptySubset)
    {
        ReplicaCode code(1, 3);
        check_partitions(code, {0}, {{1}, {2}});
        check_partitions(code, {1}, {{2}});
    }

    TEST(PartialDecode, RejectsInvalidHelpersAndBufferShapes)
    {
        CauchyReedSolomonCode code(2, 2, 8, 2, 1);
        const ShardId duplicate[] = {{1}, {1}};
        const ShardId self[] = {{0}, {1}};
        const ShardId invalid[] = {{1}, {4}};
        for (auto ids : {std::span(duplicate), std::span(self), std::span(invalid)})
            EXPECT_TRUE(code.reconstruction_coefficients({0}, ids).empty());

        std::vector<uint8_t> input(16), output(16);
        const std::span<const uint8_t> inputs[] = {input};
        const uint8_t weights[] = {1};
        EXPECT_EQ(code.partial_decode(inputs, {}, output), decode_status::failure);
        EXPECT_EQ(code.partial_decode(inputs, weights, std::span(output).first(8)), decode_status::failure);
        const std::span<const uint8_t> short_inputs[] = {std::span(input).first(8)};
        EXPECT_EQ(code.partial_decode(short_inputs, weights, std::span(output).first(8)), decode_status::failure);
    }
}
