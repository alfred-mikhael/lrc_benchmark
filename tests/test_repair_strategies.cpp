#include "src/codes/lrc/azure_lrc.h"
#include "src/codes/lrc/replica_code.h"
#include "src/codes/reed_solomon/cauchy_rs.h"
#include "src/codes/reed_solomon/reed_solomon.h"
#include "src/repair/common.h"
#include "src/repair/direct_strategy.h"
#include "src/repair/hedged_read_strategy.h"
#include "src/repair/local_strategy.h"
#include "src/repair/rack_aggregation_strategy.h"
#include "src/repair_session.h"
#include <algorithm>
#include <gtest/gtest.h>
#include <random>

namespace
{
    template<typename Repair>
    void check_repair(const ErasureCode &code, Repair repair, bool lose_second = false,
                      decode_status expected = decode_status::success)
    {
        EncodedExtent extent(code, 744 * code.num_data_shards(), [](auto bytes) {
            std::mt19937 random(47);
            for (auto &value : bytes)
                value = std::byte(random() & 255);
        });
        ClusterTopology layout;
        layout.add_rack({0});
        layout.add_rack({1});
        for (size_t i = 0; i < extent.num_shards(); ++i)
            layout.add_machine({{i % 2}, {i}});
        StorageConditions storage(layout);
        for (size_t i = 0; i < extent.num_shards(); ++i)
            storage.add_shard({{0}, {i}}, {{i % 2}, {i}});
        storage.change_machine_status({{0}, {0}}, false);
        if (lose_second)
            storage.change_machine_status({{1}, {1}}, false);
        UniformMachineSelection selection(42);
        DeliveryScheduler scheduler(std::chrono::microseconds(1));
        RepairSession session(extent, {0}, {0}, storage, scheduler, FluidNetworkModel(layout), selection);
        ASSERT_EQ(repair(session), expected);
        if (expected == decode_status::success)
        {
            EXPECT_TRUE(std::equal(session.output.get(), session.output.get() + session.shard_size,
                                   extent.shard({0}).get()));
        }
    }

    TEST(RepairStrategies, DirectUsesSpecifiedDataAndParity)
    {
        ReedSolomonCode code(3, 2, 1);
        check_repair(code, [&](const RepairSession &session) {
            EXPECT_EQ(repair::available_helpers(code, session), (std::vector<ShardId>{{1}, {2}, {3}, {4}}));
            const ShardId helpers[] = {{4}, {2}, {1}};
            return repair::direct(code, session, helpers);
        });
    }

    TEST(RepairStrategies, LocalUsesHealthyGroupOrFallsBack)
    {
        AzureLRC code(1);
        EXPECT_EQ(code.local_helpers({0}), (std::vector<ShardId>{{1}, {2}, {3}, {4}, {5}, {12}}));
        EXPECT_EQ(code.local_helpers({11}), (std::vector<ShardId>{{6}, {7}, {8}, {9}, {10}, {13}}));
        EXPECT_TRUE(code.local_helpers({14}).empty());
        auto local = [&](const auto &session) { return LocalStrategy(code).repair(session); };
        check_repair(code, local);
        check_repair(code, local, true);
        check_repair(code, [&](const auto &session) { return DirectStrategy(code).repair(session); }, true);
        check_repair(code, [&](const auto &session) {
            return repair::rack_aggregate(code, session, code.local_helpers(session.target));
        });
    }

    TEST(RepairStrategies, HedgeCapsSpareRequestsAndStopsAtRecoveryThreshold)
    {
        ReedSolomonCode code(3, 4, 1);
        for (size_t extra : {0, 1, 2, 10})
        {
            check_repair(code, [&](const RepairSession &session) {
                auto status = HedgedReadStrategy(code, extra).repair(session);
                size_t remaining = 0;
                while (session.network_wait())
                    ++remaining;
                EXPECT_EQ(remaining, std::min<size_t>(extra, 3));
                return status;
            });
        }
    }

    TEST(RepairStrategies, AggregateHandlesInterleavedRacksAndPacketLayouts)
    {
        ReedSolomonCode rs(4, 3, 1);
        CauchyReedSolomonCode crs(4, 3, 8, 3, 1);
        AzureLRC azure(1);
        ReplicaCode replicas(1, 3);
        for (auto code : std::initializer_list<const LinearCode *>{&rs, &crs, &azure, &replicas})
            check_repair(*code, [&](const auto &session) { return RackAggregationStrategy(*code).repair(session); }, true);
    }

    TEST(RepairStrategies, InsufficientSurvivorsFail)
    {
        ReedSolomonCode code(3, 1, 1);
        auto check = [&](const RepairStrategy &strategy) {
            check_repair(code, [&](const auto &session) { return strategy.repair(session); },
                         true, decode_status::failure);
        };
        check(DirectStrategy(code));
        check(HedgedReadStrategy(code));
        check(RackAggregationStrategy(code));
    }
}
