#include "src/codes/lrc/azure_lrc.h"
#include "repair_scenario.h"
#include <algorithm>
#include <array>
#include <gtest/gtest.h>

namespace
{
TEST(AzureLayoutTest, LocalAndGlobalIdsPartitionParity)
{
    AzureLRC azure(1);
    const LRC &lrc = azure;
    const ErasureCode &code = lrc;
    EXPECT_EQ(code.num_parity_shards(), 4u);
    EXPECT_EQ(lrc.num_local_shards(), 2u);
    EXPECT_EQ(lrc.num_global_shards(), 2u);
    const std::array<ShardId, 4> parity{{{12}, {13}, {14}, {15}}};
    EXPECT_TRUE(std::ranges::equal(code.get_parity_shards(), parity));
    EXPECT_TRUE(std::ranges::equal(lrc.get_local_shards(), std::span(parity).first(2)));
    EXPECT_TRUE(std::ranges::equal(lrc.get_global_shards(), std::span(parity).last(2)));
}

class AzureRepairTest : public ::testing::Test
{
protected:
    AzureLRC code{1};
    using Buffers = std::array<std::array<uint8_t, 33>, 16>;
    std::shared_ptr<Buffers> storage = std::make_shared<Buffers>();
    Buffers &buffers = *storage;

    void SetUp() override
    {
        constexpr uint8_t coefficients[2][12] = {
            {0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 1, 2, 3, 4, 5, 6},
            {0x1D, 0x74, 0x69, 0xCD, 0xD0, 0xB9, 1, 4, 5, 0x10, 0x11, 0x14}};
        for (size_t d = 0; d < 12; ++d)
            for (size_t i = 0; i < 33; ++i)
            {
                buffers[d][i] = (d * 71 + i * 19) & 255;
                buffers[12 + d / 6][i] ^= buffers[d][i];
                for (size_t p = 0; p < 2; ++p)
                    buffers[14 + p][i] ^= GF256::mult(coefficients[p][d], buffers[d][i]);
            }
    }

    void check_repair(size_t target, std::vector<size_t> missing, size_t expected)
    {
        RepairScenario scenario(16, 3, true);
        // Leave the target online to verify that repair excludes it explicitly.
        for (auto id : missing)
            if (id != target)
                scenario.storage.change_machine_status(scenario.locate(id), false);
        size_t reads = 0;
        auto read = [&](ShardId id) {
            EXPECT_NE(id.id, target);
            ++reads;
            return std::shared_ptr<const std::byte[]>(storage,
                reinterpret_cast<const std::byte *>(buffers[id.id].data()));
        };
        auto output = std::make_shared<std::byte[]>(33);
        RepairContext context{scenario.scheduler, scenario.storage, {0}, scenario.locate(target),
            scenario.selection, read, output, 33};
        ASSERT_EQ(code.repair({target}, context), decode_status::success);
        EXPECT_EQ(reads, expected);
        EXPECT_FALSE(scenario.scheduler.network_try());
        EXPECT_TRUE(std::ranges::equal(std::span(output.get(), 33), std::as_bytes(std::span(buffers[target]))));
    }
};

TEST_F(AzureRepairTest, LocalAndGlobalRepairsAcceptOutOfOrderArrivals)
{
    check_repair(0, {0}, 6);
    check_repair(7, {7}, 6);
    check_repair(0, {0, 1}, 14);
    check_repair(7, {7, 8, 9}, 13);
    check_repair(0, {0, 1, 6, 7}, 12);
}

TEST_F(AzureRepairTest, RejectsUnrelatedArrival)
{
    RepairScenario scenario(16, 3);
    auto read = [&](ShardId id) {
        return std::shared_ptr<const std::byte[]>(storage,
            reinterpret_cast<const std::byte *>(buffers[id.id].data()));
    };
    RepairContext context{scenario.scheduler, scenario.storage, {0}, scenario.locate(0),
        scenario.selection, read, std::make_shared<std::byte[]>(33), 33};
    RequestParameters unrelated;
    unrelated.reconstruction = context.reconstruction;
    scenario.scheduler.request(std::move(unrelated));
    EXPECT_EQ(code.repair({0}, context), decode_status::failure);
}

TEST_F(AzureRepairTest, InsufficientHelpersFailBeforeSubmission)
{
    RepairScenario scenario(16, 3);
    for (size_t i = 1; i < 16; ++i)
        scenario.storage.change_machine_status(scenario.locate(i), false);
    RepairContext context{scenario.scheduler, scenario.storage, {0}, scenario.locate(0),
        scenario.selection, {}, std::make_shared<std::byte[]>(33), 33};
    EXPECT_EQ(code.repair({0}, context), decode_status::failure);
    EXPECT_FALSE(scenario.scheduler.network_wait());
}
}
