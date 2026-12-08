#include <gtest/gtest.h>
#include <limits>
#include <random>
#include <unordered_set>
#include "src/storage_conditions/no_congestion_storage_condition.h"

TEST(NoCongestionStorageTest, RackLatencyIncludesBothLinks)
{
    NoCongestionStorageCondition conditions(
        {{true, 7, 10.0, 2.0, 20.0, {{MachineId{9}, {true}}, {MachineId{15}, {true}}}},
         {true, 42, 20.0, 4.0, 40.0, {{MachineId{9}, {true}}}}}, {});
    EXPECT_DOUBLE_EQ(conditions.get_retrieval_delay(RackId{7}, 0, 0), 10.0);
    EXPECT_DOUBLE_EQ(conditions.get_retrieval_delay(RackId{7}, 8000, 4000), 12.4);
    EXPECT_DOUBLE_EQ(conditions.get_retrieval_delay(RackId{42}, 8000, 4000), 21.2);
    EXPECT_DOUBLE_EQ(conditions.get_retrieval_delay(RackId{7}, 4000, 0), 10.2);
    EXPECT_DOUBLE_EQ(conditions.get_retrieval_delay(RackId{7}, 0, 4000), 12.0);
    EXPECT_THROW(conditions.get_retrieval_delay(RackId{0}, 1000, 1000), std::out_of_range);
}

TEST(NoCongestionStorageTest, ExplicitRackAndLocalNodeAddresses)
{
    NoCongestionStorageCondition conditions({}, {});
    EXPECT_EQ(conditions.add_rack({true, 7, 10, 2, 20, {}}), RackId{7});
    conditions.add_rack({true, 42, 20, 4, 40, {}});
    const auto first = conditions.add_machine({7, 9}, {true});
    const auto second = conditions.add_machine({42, 9}, {false});
    EXPECT_EQ(first, (MachineLocation{7, 9}));
    EXPECT_EQ(second, (MachineLocation{42, 9}));
    conditions.add_shard({0, 1}, first);
    conditions.add_shard({1, 0}, second);
    EXPECT_EQ(conditions.get_shard_location({0, 1}), first);
    EXPECT_EQ(conditions.get_shard_location({1, 0}), second);
    EXPECT_TRUE(conditions.get_machine_status(first));
    EXPECT_FALSE(conditions.get_machine_status(second));
    conditions.change_machine_status(second, true);
    EXPECT_TRUE(conditions.get_machine_status(second));
    conditions.move_shard({0, 1}, second);
    EXPECT_EQ(conditions.get_shard_location({0, 1}), second);
    conditions.add_shard({0, 1}, first);
    EXPECT_EQ(conditions.get_shard_location({0, 1}), first);
    EXPECT_THROW(conditions.move_shard({0, 1}, {7, 10}), std::out_of_range);
    EXPECT_EQ(conditions.get_shard_location({0, 1}), first);
    EXPECT_THROW(conditions.move_shard({2, 0}, first), std::out_of_range);
    EXPECT_THROW(conditions.add_shard({0, 1}, {99, 9}), std::out_of_range);
    EXPECT_THROW(conditions.get_shard_location({2, 0}), std::out_of_range);
    EXPECT_THROW(conditions.add_machine(first, {true}), std::invalid_argument);
    EXPECT_THROW(conditions.add_machine({99, 9}, {true}), std::out_of_range);
    EXPECT_THROW(conditions.change_machine_status({7, 10}, true), std::out_of_range);
}

TEST(NoCongestionStorageTest, RackOutagePreservesIndividualNodeStates)
{
    NoCongestionStorageCondition conditions(
        {{true, 7, 0, 1, 10, {{MachineId{1}, {true}}, {MachineId{2}, {false}}}},
         {true, 8, 0, 1, 10, {{MachineId{1}, {true}}}}}, {});
    conditions.change_rack_status(RackId{7}, false);
    EXPECT_FALSE(conditions.get_rack_status(RackId{7}));
    EXPECT_FALSE(conditions.get_machine_status({7, 1}));
    EXPECT_FALSE(conditions.get_machine_status({7, 2}));
    EXPECT_TRUE(conditions.get_machine_status({8, 1}));
    EXPECT_THROW(conditions.get_machine_status({7, 3}), std::out_of_range);
    conditions.change_rack_status(RackId{7}, true);
    EXPECT_TRUE(conditions.get_machine_status({7, 1}));
    EXPECT_FALSE(conditions.get_machine_status({7, 2}));
    EXPECT_THROW(conditions.change_rack_status(RackId{99}, false), std::out_of_range);
}

TEST(NoCongestionStorageTest, RejectsInvalidTopology)
{
    NoCongestionStorageCondition conditions({}, {});
    EXPECT_THROW(conditions.get_machine_status({0, 0}), std::out_of_range);
    EXPECT_THROW(conditions.get_retrieval_delay(RackId{0}, 0, 0), std::out_of_range);
    for (double value : {0.0, -1.0, std::numeric_limits<double>::infinity(),
                         std::numeric_limits<double>::quiet_NaN()})
    {
        EXPECT_THROW(conditions.add_rack({true, 0, 0, value, 10, {}}), std::invalid_argument);
        EXPECT_THROW(conditions.add_rack({true, 0, 0, 1, value, {}}), std::invalid_argument);
    }
    for (double value : {-1.0, std::numeric_limits<double>::infinity(),
                         std::numeric_limits<double>::quiet_NaN()})
        EXPECT_THROW(conditions.add_rack({true, 0, value, 1, 10, {}}), std::invalid_argument);
    conditions.add_rack({true, 0, 0, 1, 10, {}});
    EXPECT_THROW(conditions.add_rack({true, 0, 0, 1, 10, {}}), std::invalid_argument);
    EXPECT_THROW((NoCongestionStorageCondition({{true, 7, 0, 1, 10, {{MachineId{1}, {true}}}}},
        {{{0, 0}, {7, 2}}})), std::out_of_range);
}

TEST(NoCongestionStorageTest, FewShardHashCollisions)
{
    constexpr size_t input_count = 100000;
    std::mt19937_64 generator(42);
    std::uniform_int_distribution<size_t> distribution(0, std::numeric_limits<size_t>::max());
    std::unordered_set<ShardAddress, ShardAddressHash> inputs;
    std::unordered_set<size_t> hashes;
    inputs.reserve(input_count);
    hashes.reserve(input_count);
    size_t collisions = 0;
    while (inputs.size() < input_count)
    {
        const ShardAddress input{distribution(generator), distribution(generator)};
        if (!inputs.insert(input).second)
            continue; // Repeated identical inputs are not hash collisions.
        if (!hashes.insert(ShardAddressHash{}(input)).second)
            ++collisions;
    }
    EXPECT_LT(collisions, 10u);
}
