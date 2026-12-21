#include <gtest/gtest.h>
#include <limits>
#include <random>
#include <unordered_set>
#include "src/availability.h"
#include "src/cluster.h"

TEST(ClusterTest, DiskSamplingValidatesLocationsAndSkipsEmptyReads)
{
    Cluster cluster(ClusterTopology{{7, 1}, {7, 2}});
    cluster.set_disk({7, 1}, {2, 1});
    std::mt19937_64 disks(17);
    const auto original = disks;
    EXPECT_EQ(get_disk_read_delay(cluster.disk({7, 1}), 0, disks).count(), 0);
    EXPECT_EQ(get_disk_read_delay(cluster.disk({7, 2}), 1000, disks).count(), 0);
    EXPECT_THROW(cluster.disk({7, 3}), std::out_of_range);
    EXPECT_THROW(cluster.disk({8, 1}), std::out_of_range);
    EXPECT_EQ(disks, original);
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

TEST(ClusterTest, ExplicitRackAndLocalNodeAddresses)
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
    Availability conditions(cluster.topology());
    conditions.fail_machine(second);
    cluster.add_shard({0, 1}, first);
    cluster.add_shard({1, 0}, second);
    EXPECT_EQ(cluster.locate({0, 1}), first);
    EXPECT_EQ(cluster.locate({1, 0}), second);
    EXPECT_TRUE(conditions.available(first));
    EXPECT_FALSE(conditions.available(second));
    conditions.restore_machine(second);
    EXPECT_TRUE(conditions.available(second));
    cluster.move_shard({0, 1}, second);
    EXPECT_EQ(cluster.locate({0, 1}), second);
    cluster.add_shard({0, 1}, first);
    EXPECT_EQ(cluster.locate({0, 1}), first);
    EXPECT_THROW(cluster.move_shard({0, 1}, {7, 10}), std::out_of_range);
    EXPECT_EQ(cluster.locate({0, 1}), first);
    EXPECT_THROW(cluster.move_shard({2, 0}, first), std::out_of_range);
    EXPECT_THROW(cluster.add_shard({0, 1}, {99, 9}), std::out_of_range);
    EXPECT_THROW(cluster.locate({2, 0}), std::out_of_range);
    EXPECT_THROW(conditions.restore_machine({7, 10}), std::out_of_range);
}

TEST(ClusterTest, RackOutagePreservesIndividualNodeStates)
{
    const ClusterTopology layout{{7, 1}, {7, 2}, {8, 1}};
    Cluster cluster(layout);
    Availability conditions(cluster.topology());
    conditions.fail_machine({7, 2});
    conditions.fail_rack(RackId{7});
    EXPECT_FALSE(conditions.available(RackId{7}));
    EXPECT_FALSE(conditions.available({7, 1}));
    EXPECT_FALSE(conditions.available({7, 2}));
    EXPECT_TRUE(conditions.available({8, 1}));
    EXPECT_THROW(conditions.available({7, 3}), std::out_of_range);
    conditions.restore_rack(RackId{7});
    EXPECT_TRUE(conditions.available({7, 1}));
    EXPECT_FALSE(conditions.available({7, 2}));
    EXPECT_THROW(conditions.fail_rack(RackId{99}), std::out_of_range);
}

TEST(ClusterTest, RejectsInvalidTopology)
{
    const ClusterTopology layout{{7, 1}};
    Cluster cluster(layout);
    Availability conditions(cluster.topology());
    EXPECT_THROW(conditions.available({0, 0}), std::out_of_range);
    EXPECT_THROW(conditions.available(RackId{0}), std::out_of_range);
    EXPECT_THROW(cluster.add_shard({0, 0}, {7, 2}), std::out_of_range);
}

TEST(ClusterTest, FewShardHashCollisions)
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
