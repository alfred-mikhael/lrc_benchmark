#include <gtest/gtest.h>
#include <limits>
#include <random>
#include <unordered_set>
#include <type_traits>
#include "src/storage_conditions.h"

static_assert(!std::is_abstract_v<StorageConditions>);

TEST(StorageConditionsTest, SharesOnlyTheTopologyWithSampledAvailability)
{
    const Cluster cluster(ClusterTopology{{7, 1}});
    const Cluster other(cluster);
    StorageConditions conditions(cluster);
    Availability state(cluster.topology());
    state.fail_machine({7, 1});
    conditions.set_availability(state);
    state.restore_machine({7, 1});
    EXPECT_THROW(conditions.set_availability(Availability(other.topology())), std::invalid_argument);
    EXPECT_FALSE(conditions.get_machine_status({7, 1}));
}

TEST(StorageConditionsTest, DiskSamplingReplaysAndUsesIndependentSeeds)
{
    const ClusterTopology racks{{7, 1}};
    const Cluster cluster(racks, {2, 1});
    StorageConditions first(cluster, 17), second(cluster, 17);
    const StorageConditions disk_only(cluster, 17);
    std::mt19937_64 failures(11), replay(11);
    const StorageConditions different_disk(cluster, 99);
    const auto initial_delay = first.get_disk_read_delay({7, 1}, 1000).count();
    EXPECT_EQ(initial_delay, second.get_disk_read_delay({7, 1}, 1000).count());
    EXPECT_EQ(initial_delay, disk_only.get_disk_read_delay({7, 1}, 1000).count());
    EXPECT_NE(initial_delay, different_disk.get_disk_read_delay({7, 1}, 1000).count());
    for (int sample = 0; sample < 20; ++sample)
    {
        first.get_disk_read_delay({7, 1}, 1000);
        Availability a(cluster.topology()), b(cluster.topology());
        a.sample_failures(FailureProbability{0.5, 0.5}, failures);
        b.sample_failures(FailureProbability{0.5, 0.5}, replay);
        first.set_availability(a);
        second.set_availability(b);
        EXPECT_EQ(first.get_rack_status({7}), second.get_rack_status({7}));
        EXPECT_EQ(first.get_machine_status({7, 1}), second.get_machine_status({7, 1}));
        EXPECT_EQ(second.get_disk_read_delay({7, 1}, 1000),
                  disk_only.get_disk_read_delay({7, 1}, 1000));
    }
    const auto copy = first;
    EXPECT_EQ(first.get_disk_read_delay({7, 1}, 1000), copy.get_disk_read_delay({7, 1}, 1000));
}

TEST(StorageConditionsTest, DiskSamplingValidatesLocationsAndSkipsEmptyReads)
{
    const ClusterTopology layout{{7, 1}, {7, 2}};
    Cluster cluster(layout);
    StorageConditions conditions(cluster);
    cluster.set_disk({7, 1}, {2, 1});
    const auto original = conditions;
    EXPECT_EQ(conditions.get_disk_read_delay({7, 1}, 0).count(), 0);
    EXPECT_EQ(conditions.get_disk_read_delay({7, 2}, 1000).count(), 0);
    EXPECT_THROW(conditions.get_disk_read_delay({7, 3}, 0), std::out_of_range);
    EXPECT_THROW(conditions.get_disk_read_delay({8, 1}, 1000), std::out_of_range);
    EXPECT_EQ(conditions.get_disk_read_delay({7, 1}, 1000),
              original.get_disk_read_delay({7, 1}, 1000));
}

TEST(ClusterTest, InvalidDiskProfilesDoNotChangeConfiguration)
{
    const ClusterTopology layout{{7, 1}, {7, 2}};
    const DiskProfile invalid{0, 1};
    EXPECT_THROW(Cluster(layout, invalid), std::invalid_argument);
    Cluster cluster(layout, {2, 1});
    EXPECT_THROW(cluster.set_disk({7, 1}, invalid), std::invalid_argument);
    EXPECT_THROW(cluster.set_disk({7, 3}, {3, 0}), std::out_of_range);
    EXPECT_EQ(cluster.disk({7, 1}).mean, 2);
    cluster.set_disk({7, 1}, {3, 0});
    EXPECT_EQ(cluster.disk({7, 1}).mean, 3);
    EXPECT_EQ(cluster.disk({7, 2}).variance, 1);
}

TEST(ClusterTest, ReadOnlyViewsExposeTopologyAndPlacementChanges)
{
    Cluster cluster(ClusterTopology{{42, 9}, {7, 9}, {42, 15}});
    cluster.add_shard({0, 1}, {42, 9});
    cluster.add_shard({1, 1}, {7, 9});
    const auto &locations = cluster.get_shard_locations();
    EXPECT_EQ(cluster.topology().racks().begin()->first, RackId{7});
    EXPECT_EQ(locations.at({0, 1}), (MachineLocation{42, 9}));
    cluster.move_shard({0, 1}, {7, 9});
    EXPECT_EQ(locations.at({0, 1}), (MachineLocation{7, 9}));
    EXPECT_EQ(locations.at({1, 1}), (MachineLocation{7, 9}));
}

TEST(ClusterTest, RejectsUnknownPlacementAndDuplicateRackIds)
{
    Cluster empty(ClusterTopology{});
    EXPECT_THROW(empty.add_shard({0, 0}, {7, 1}), std::out_of_range);
    ClusterTopology duplicate;
    duplicate.add_rack({7});
    EXPECT_THROW(duplicate.add_rack({7}), std::invalid_argument);
    EXPECT_TRUE(empty.topology().racks().empty());
    EXPECT_TRUE(empty.get_shard_locations().empty());
}

TEST(StorageConditionsTest, ExplicitRackAndLocalNodeAddresses)
{
    ClusterTopology layout;
    layout.add_rack({7});
    layout.add_rack({42});
    const MachineLocation first{7, 9}, second{42, 9};
    layout.add_machine(first);
    layout.add_machine(second);
    EXPECT_THROW(layout.add_machine(first), std::invalid_argument);
    EXPECT_THROW(layout.add_machine({99, 9}), std::out_of_range);
    Cluster cluster(layout);
    StorageConditions conditions(cluster);
    conditions.change_machine_status(second, false);
    cluster.add_shard({0, 1}, first);
    cluster.add_shard({1, 0}, second);
    EXPECT_EQ(conditions.get_shard_location({0, 1}), first);
    EXPECT_EQ(conditions.get_shard_location({1, 0}), second);
    EXPECT_TRUE(conditions.get_machine_status(first));
    EXPECT_FALSE(conditions.get_machine_status(second));
    conditions.change_machine_status(second, true);
    EXPECT_TRUE(conditions.get_machine_status(second));
    cluster.move_shard({0, 1}, second);
    EXPECT_EQ(conditions.get_shard_location({0, 1}), second);
    cluster.add_shard({0, 1}, first);
    EXPECT_EQ(conditions.get_shard_location({0, 1}), first);
    EXPECT_THROW(cluster.move_shard({0, 1}, {7, 10}), std::out_of_range);
    EXPECT_EQ(conditions.get_shard_location({0, 1}), first);
    EXPECT_THROW(cluster.move_shard({2, 0}, first), std::out_of_range);
    EXPECT_THROW(cluster.add_shard({0, 1}, {99, 9}), std::out_of_range);
    EXPECT_THROW(conditions.get_shard_location({2, 0}), std::out_of_range);
    EXPECT_THROW(conditions.change_machine_status({7, 10}, true), std::out_of_range);
}

TEST(StorageConditionsTest, RackOutagePreservesIndividualNodeStates)
{
    const ClusterTopology layout{{7, 1}, {7, 2}, {8, 1}};
    Cluster cluster(layout);
    StorageConditions conditions(cluster);
    conditions.change_machine_status({7, 2}, false);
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
    const ClusterTopology layout{{7, 1}};
    Cluster cluster(layout);
    StorageConditions conditions(cluster);
    EXPECT_THROW(conditions.get_machine_status({0, 0}), std::out_of_range);
    EXPECT_THROW(conditions.get_rack_status(RackId{0}), std::out_of_range);
    EXPECT_THROW(cluster.add_shard({0, 0}, {7, 2}), std::out_of_range);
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
