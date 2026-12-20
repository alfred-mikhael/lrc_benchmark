#include "src/repair/strategies/local_strategy.h"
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
    EncodedExtent extent{code, 12 * 33, [d = size_t{0}](auto bytes) mutable {
        for (size_t i = 0; i < bytes.size(); ++i)
            bytes[i] = std::byte((d * 71 + i * 19) & 255);
        ++d;
    }};

    void check_repair(size_t target, std::vector<size_t> missing, size_t expected)
    {
        RepairScenario scenario(16, 3, true);
        // Leave the target online to verify that repair excludes it explicitly.
        for (auto id : missing)
            if (id != target)
                scenario.storage.change_machine_status(scenario.locate(id), false);
        auto context = scenario.start(extent, target);
        ASSERT_EQ(LocalStrategy(code).repair(context), decode_status::success);
        // One operation per helper, followed by the final decode.
        EXPECT_EQ(context.network_wait(OperationId{expected}).phase, Operation::Phase::succeeded);
        EXPECT_THROW(context.network_wait(OperationId{expected + 1}), std::out_of_range);
        EXPECT_FALSE(context.network_try());
        EXPECT_TRUE(std::ranges::equal(std::span(context.output.get(), 33), std::span(extent.shard({target}).get(), 33)));
    }
};

TEST_F(AzureRepairTest, LocalAndGlobalRepairsAcceptOutOfOrderArrivals)
{
    check_repair(0, {0}, 6);
    check_repair(7, {7}, 6);
    check_repair(0, {0, 1}, 13);
    check_repair(7, {7, 8, 9}, 13);
    check_repair(0, {0, 1, 6, 7}, 12);
}

TEST_F(AzureRepairTest, RejectsUnrelatedArrival)
{
    RepairScenario scenario(16, 3);
    auto context = scenario.start(extent, 0);
    RequestParameters unrelated;
    unrelated.reconstruction = context.reconstruction;
    scenario.scheduler.request(std::move(unrelated));
    EXPECT_EQ(LocalStrategy(code).repair(context), decode_status::failure);
}

TEST_F(AzureRepairTest, InsufficientHelpersFailBeforeSubmission)
{
    RepairScenario scenario(16, 3);
    for (size_t i = 1; i < 16; ++i)
        scenario.storage.change_machine_status(scenario.locate(i), false);
    auto context = scenario.start(extent, 0);
    EXPECT_EQ(LocalStrategy(code).repair(context), decode_status::failure);
    EXPECT_FALSE(context.network_wait());
}
}
