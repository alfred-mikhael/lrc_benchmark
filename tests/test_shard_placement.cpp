#include "src/cluster.h"
#include "src/shard_placement.h"
#include <gtest/gtest.h>

TEST(PlacementTest, PoliciesPlaceDifferentExtentsOnOneSparseTopology)
{
    Cluster cluster(ClusterTopology{{42, 3}, {7, 9}, {7, 1}});
    place_extent(cluster, {0}, 2, SequentialPlacement{});
    place_extent(cluster, {1}, 2, RoundRobinPlacement{});
    EXPECT_EQ(cluster.locate({0, 0}), (MachineLocation{7, 1}));
    EXPECT_EQ(cluster.locate({0, 1}), (MachineLocation{7, 9}));
    EXPECT_EQ(cluster.locate({1, 0}), (MachineLocation{7, 1}));
    EXPECT_EQ(cluster.locate({1, 1}), (MachineLocation{42, 3}));
    EXPECT_THROW(cluster.locate({1, 2}), std::out_of_range);
}

TEST(PlacementTest, RepeatsMachinesOnlyAfterAFullPass)
{
    Cluster cluster(ClusterTopology{{7, 1}, {7, 9}});
    place_extent(cluster, {3}, 3, RoundRobinPlacement{});
    EXPECT_NE(cluster.locate({3, 0}), cluster.locate({3, 1}));
    EXPECT_EQ(cluster.locate({3, 0}), cluster.locate({3, 2}));
    const RandomPlacement random{42};
    const auto locations = random(cluster, {4}, 4);
    EXPECT_EQ(locations, random(cluster, {4}, 4));
    EXPECT_NE(locations[0], locations[1]);
    EXPECT_NE(locations[2], locations[3]);
}

TEST(PlacementTest, InvalidPlacementsLeaveAllExtentsIntact)
{
    Cluster cluster(ClusterTopology{{7, 1}, {42, 3}});
    place_extent(cluster, {1}, Placement{{7, 1}, {7, 1}});
    const auto original = cluster.get_shard_locations();
    EXPECT_THROW(place_extent(cluster, {1}, Placement{{42, 3}}), std::invalid_argument);
    EXPECT_THROW(place_extent(cluster, {2}, Placement{{42, 3}, {7, 3}}), std::out_of_range);
    const auto incomplete = [](const Cluster &cluster, ExtentId, size_t) {
        return Placement{cluster.locate({1, 0})};
    };
    EXPECT_THROW(place_extent(cluster, {2}, 2, incomplete), std::invalid_argument);
    EXPECT_EQ(cluster.get_shard_locations(), original);
}
