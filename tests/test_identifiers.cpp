#include "src/identifiers.h"
#include "src/storage_conditions/storage_conditions.h"
#include <gtest/gtest.h>
#include <map>
#include <type_traits>
#include <unordered_map>

namespace
{
template <typename Left, typename Right>
concept ComparableIds = requires(Left left, Right right) { left == right; left < right; };

template <typename Id>
constexpr bool isolated_id =
    !std::is_convertible_v<Id, size_t> && !std::is_convertible_v<size_t, Id>
    && (std::is_same_v<Id, RackId> || !std::is_constructible_v<Id, RackId>)
    && (std::is_same_v<Id, MachineId> || !std::is_constructible_v<Id, MachineId>)
    && (std::is_same_v<Id, ExtentId> || !std::is_constructible_v<Id, ExtentId>)
    && (std::is_same_v<Id, ShardId> || !std::is_constructible_v<Id, ShardId>);

static_assert(isolated_id<RackId> && isolated_id<MachineId>
              && isolated_id<ExtentId> && isolated_id<ShardId>);
static_assert(ComparableIds<ShardId, ShardId>);
static_assert(!ComparableIds<RackId, MachineId> && !ComparableIds<ExtentId, ShardId>);
static_assert(!std::is_constructible_v<MachineLocation, MachineId, RackId>);
static_assert(!std::is_constructible_v<ShardAddress, ShardId, ExtentId>);
static_assert(!std::is_invocable_v<decltype(&StorageConditions::get_rack_status),
                                 const StorageConditions &, MachineId>);
static_assert(!std::is_invocable_v<decltype(&StorageConditions::get_shard_location),
                                 const StorageConditions &, MachineLocation>);
}

TEST(IdentifiersTest, SameTypeComparisonAndOrderedKeys)
{
    EXPECT_EQ(RackId{7}, RackId{7});
    EXPECT_LT(MachineId{1}, MachineId{2});
    EXPECT_GT(ExtentId{9}, ExtentId{8});
    EXPECT_NE(ShardId{0}, ShardId{1});
    const std::map<RackId, bool> racks{{RackId{42}, false}, {RackId{7}, true}};
    EXPECT_EQ(racks.begin()->first, RackId{7});
    EXPECT_FALSE(racks.at(RackId{42}));
}

TEST(IdentifiersTest, CompositeAddressesIncludeBothIdentifiers)
{
    const ShardAddress first{ExtentId{0}, ShardId{1}};
    const ShardAddress second{ExtentId{1}, ShardId{0}};
    const MachineLocation rack_seven{RackId{7}, MachineId{9}};
    const MachineLocation rack_eight{RackId{8}, MachineId{9}};
    EXPECT_NE(first, second);
    EXPECT_NE(rack_seven, rack_eight);
    EXPECT_LT(first, second);
    EXPECT_LT(rack_seven, rack_eight);

    std::unordered_map<ShardAddress, MachineLocation, ShardAddressHash> placements{
        {first, rack_seven}, {second, rack_eight}};
    EXPECT_EQ(placements.at(ShardAddress{ExtentId{0}, ShardId{1}}), rack_seven);
    EXPECT_EQ(placements.at(second), rack_eight);
    EXPECT_EQ(ShardAddressHash{}(first), ShardAddressHash{}(ShardAddress{ExtentId{0}, ShardId{1}}));
    placements.insert_or_assign(first, rack_eight);
    EXPECT_EQ(placements.size(), 2u);
    EXPECT_EQ(placements.at(first), rack_eight);
}
