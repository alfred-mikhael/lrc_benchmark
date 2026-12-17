#include <gtest/gtest.h>
#include <limits>
#include <random>
#include <unordered_set>
#include <type_traits>
#include "src/storage_conditions.h"

static_assert(!std::is_abstract_v<StorageConditions>);
static_assert(std::is_const_v<std::remove_reference_t<
    decltype(std::declval<StorageConditions &>().get_racks())>>);
static_assert(std::is_const_v<std::remove_reference_t<
    decltype(std::declval<StorageConditions &>().get_shard_locations())>>);

TEST(DiskReadTest, DisabledEmptyAndConstantReadsDoNotConsumeRandomness)
{
    std::mt19937_64 generator(17);
    const auto original = generator;
    EXPECT_EQ(get_disk_read_delay({true}, 1000, generator).count(), 0);
    EXPECT_EQ(get_disk_read_delay({true, 2, 1}, 0, generator).count(), 0);
    EXPECT_DOUBLE_EQ(get_disk_read_delay({true, 2, 0}, 3000, generator).count(), 1.5);
    EXPECT_DOUBLE_EQ(get_disk_read_delay({true, 2, 0}, 1, generator).count(), 0.0005);
    EXPECT_EQ(generator, original);
}

TEST(DiskReadTest, UsesArithmeticThroughputMeanAndVariance)
{
    std::mt19937_64 actual(17), expected(17);
    const double sigma_squared = std::log1p(9.0 / 4.0);
    for (int sample = 0; sample < 20; ++sample)
    {
        std::lognormal_distribution<long double> speed(std::log(2.0) - sigma_squared / 2,
                                                  std::sqrt(sigma_squared));
        const double expected_delay = 5.0 / speed(expected);
        EXPECT_NEAR(get_disk_read_delay({true, 2, 9}, 5000, actual).count(),
                    expected_delay, expected_delay * 1e-12);
    }
}

TEST(DiskReadTest, RejectsInvalidProfilesWithoutAdvancingGenerator)
{
    const double infinity = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    std::mt19937_64 generator(17);
    const auto original = generator;
    for (const machine_info machine : {machine_info{true, -1, 0}, {true, 1, -1},
         {true, 0, 1}, {true, infinity, 0}, {true, 1, infinity}, {true, nan, 0}, {true, 1, nan}})
    {
        EXPECT_THROW(get_disk_read_delay(machine, 1000, generator), std::invalid_argument);
        EXPECT_THROW(get_disk_read_delay(machine, 0, generator), std::invalid_argument);
    }
    EXPECT_EQ(generator, original);
}

TEST(DiskReadTest, HandlesExtremeParametersAndRejectsDelayOverflow)
{
    std::mt19937_64 generator(17);
    // Squaring this mean in double would overflow, although the duration is valid.
    EXPECT_GT(get_disk_read_delay({true, 1e200, 1e300}, 1000, generator).count(), 0);
    EXPECT_THROW(get_disk_read_delay({true, std::numeric_limits<long double>::denorm_min(), 0},
                                    1000, generator), std::overflow_error);
}

TEST(StorageConditionsTest, DiskSamplingReplaysAndUsesIndependentSeeds)
{
    const std::vector<rack_info> racks{{true, 7, {{MachineId{1}, {true, 2, 1}}}}};
    StorageConditions first(racks, {}, 11, 17), second(racks, {}, 11, 17);
    const StorageConditions different_availability(racks, {}, 99, 17);
    const StorageConditions different_disk(racks, {}, 11, 99);
    const auto initial_delay = first.get_disk_read_delay({7, 1}, 1000).count();
    EXPECT_EQ(initial_delay, second.get_disk_read_delay({7, 1}, 1000).count());
    EXPECT_EQ(initial_delay, different_availability.get_disk_read_delay({7, 1}, 1000).count());
    EXPECT_NE(initial_delay, different_disk.get_disk_read_delay({7, 1}, 1000).count());
    for (int sample = 0; sample < 20; ++sample)
    {
        first.get_disk_read_delay({7, 1}, 1000);
        first.advance_availability(0.5, 0.5);
        second.advance_availability(0.5, 0.5);
        EXPECT_EQ(first.get_rack_status({7}), second.get_rack_status({7}));
        EXPECT_EQ(first.get_machine_status({7, 1}), second.get_machine_status({7, 1}));
        EXPECT_EQ(second.get_disk_read_delay({7, 1}, 1000),
                  different_availability.get_disk_read_delay({7, 1}, 1000));
    }
    const auto copy = first;
    EXPECT_EQ(first.get_disk_read_delay({7, 1}, 1000), copy.get_disk_read_delay({7, 1}, 1000));
}

TEST(StorageConditionsTest, DiskSamplingValidatesLocationsAndSkipsEmptyReads)
{
    const StorageConditions conditions({{true, 7, {{MachineId{1}, {true, 2, 1}},
                                                  {MachineId{2}, {true}}}}}, {});
    const auto original = conditions;
    EXPECT_EQ(conditions.get_disk_read_delay({7, 1}, 0).count(), 0);
    EXPECT_EQ(conditions.get_disk_read_delay({7, 2}, 1000).count(), 0);
    EXPECT_THROW(conditions.get_disk_read_delay({7, 3}, 0), std::out_of_range);
    EXPECT_THROW(conditions.get_disk_read_delay({8, 1}, 1000), std::out_of_range);
    EXPECT_EQ(conditions.get_disk_read_delay({7, 1}, 1000),
              original.get_disk_read_delay({7, 1}, 1000));
}

TEST(StorageConditionsTest, InvalidDiskProfilesDoNotChangeTopology)
{
    const machine_info invalid{true, 0, 1};
    EXPECT_THROW((StorageConditions({{true, 7, {{MachineId{1}, invalid}}}}, {})),
                 std::invalid_argument);
    StorageConditions conditions({{true, 7, {}}}, {});
    EXPECT_THROW(conditions.add_machine({7, 1}, invalid), std::invalid_argument);
    EXPECT_TRUE(conditions.get_racks().at(RackId{7}).nodes.empty());
    EXPECT_THROW(conditions.add_rack({true, 8, {{MachineId{1}, invalid}}}), std::invalid_argument);
    EXPECT_EQ(conditions.get_racks().size(), 1u);
    conditions.add_machine({7, 1}, {true, 2, 0});
    EXPECT_DOUBLE_EQ(conditions.get_disk_read_delay({7, 1}, 3000).count(), 1.5);
}

TEST(StorageConditionsTest, ReadOnlyViewsExposeTopologyAndPlacementChanges)
{
    StorageConditions conditions({{true, 42, {{MachineId{9}, {true}}}},
                                  {false, 7, {{MachineId{9}, {true}}}}},
                                 {{{0, 1}, {42, 9}}, {{1, 1}, {7, 9}}});
    const auto &racks = conditions.get_racks();
    const auto &locations = conditions.get_shard_locations();
    EXPECT_EQ(racks.begin()->first, RackId{7});
    EXPECT_TRUE(racks.at(RackId{7}).nodes.at(MachineId{9}).alive);
    EXPECT_FALSE(conditions.get_machine_status({7, 9}));
    EXPECT_EQ(locations.at({0, 1}), (MachineLocation{42, 9}));
    conditions.move_shard({0, 1}, {7, 9});
    EXPECT_EQ(locations.at({0, 1}), (MachineLocation{7, 9}));
    EXPECT_EQ(locations.at({1, 1}), (MachineLocation{7, 9}));
    conditions.add_machine({42, 15}, {false});
    EXPECT_FALSE(racks.at(RackId{42}).nodes.at(MachineId{15}).alive);
    conditions.change_rack_status(RackId{7}, true);
    EXPECT_TRUE(racks.at(RackId{7}).alive);
    EXPECT_TRUE(conditions.get_machine_status({7, 9}));
}

TEST(StorageConditionsTest, ConstructorRejectsUnknownPlacementAndDuplicateRackIds)
{
    EXPECT_THROW((StorageConditions({}, {{{0, 0}, {7, 1}}})), std::out_of_range);
    EXPECT_THROW((StorageConditions({{true, 7, {}}, {false, 7, {}}}, {})), std::invalid_argument);
    StorageConditions empty({}, {});
    EXPECT_TRUE(empty.get_racks().empty());
    EXPECT_TRUE(empty.get_shard_locations().empty());
}

TEST(StorageConditionsTest, ExplicitRackAndLocalNodeAddresses)
{
    StorageConditions conditions({}, {});
    EXPECT_EQ(conditions.add_rack({true, 7, {}}), RackId{7});
    conditions.add_rack({true, 42, {}});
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

TEST(StorageConditionsTest, RackOutagePreservesIndividualNodeStates)
{
    StorageConditions conditions(
        {{true, 7, {{MachineId{1}, {true}}, {MachineId{2}, {false}}}},
         {true, 8, {{MachineId{1}, {true}}}}}, {});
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

TEST(StorageConditionsTest, RejectsInvalidTopology)
{
    StorageConditions conditions({}, {});
    EXPECT_THROW(conditions.get_machine_status({0, 0}), std::out_of_range);
    EXPECT_THROW(conditions.get_rack_status(RackId{0}), std::out_of_range);
    conditions.add_rack({true, 0, {}});
    EXPECT_THROW(conditions.add_rack({true, 0, {}}), std::invalid_argument);
    EXPECT_THROW((StorageConditions({{true, 7, {{MachineId{1}, {true}}}}},
        {{{0, 0}, {7, 2}}})), std::out_of_range);
}

TEST(StorageConditionsTest, FewShardHashCollisions)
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
