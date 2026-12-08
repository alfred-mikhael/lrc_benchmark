#include "src/storage_conditions/no_congestion_storage_condition.h"
#include <gtest/gtest.h>
#include <limits>
#include <algorithm>

namespace
{
std::vector<rack_info> topology()
{
    std::vector<rack_info> racks;
    for (size_t id : {7u, 42u, 99u})
    {
        rack_info rack{true, id, 10, 2, 20, {}};
        for (size_t node = 0; node < 16; ++node) rack.nodes.emplace(MachineId{node}, machine_info{node % 2 == 0});
        racks.push_back(std::move(rack));
    }
    return racks;
}
}

TEST(StorageAvailabilityTest, ProbabilityEndpointsAndNodesInsideOfflineRacks)
{
    NoCongestionStorageCondition conditions(topology(), {{{0, 0}, {42, 3}}});
    for (double node_p : {0.0, 1.0})
        for (double rack_p : {0.0, 1.0})
        {
            conditions.advance_availability(node_p, rack_p);
            for (size_t rack : {7u, 42u, 99u})
            {
                EXPECT_EQ(conditions.get_rack_status(RackId{rack}), rack_p == 0);
                for (size_t node = 0; node < 16; ++node)
                    EXPECT_EQ(conditions.get_machine_status({rack, node}), node_p == 0 && rack_p == 0);
                conditions.change_rack_status(RackId{rack}, true);
                for (size_t node = 0; node < 16; ++node)
                    EXPECT_EQ(conditions.get_machine_status({rack, node}), node_p == 0);
            }
            EXPECT_EQ(conditions.get_shard_location({0, 0}), (MachineLocation{42, 3}));
            EXPECT_DOUBLE_EQ(conditions.get_retrieval_delay(RackId{42}, 2000, 1000), 10.6);
        }
    NoCongestionStorageCondition empty({}, {});
    EXPECT_NO_THROW(empty.advance_availability(1, 1));
}

TEST(StorageAvailabilityTest, SeedAndIdOrderReproduceBothLevels)
{
    auto racks = topology();
    NoCongestionStorageCondition defaults(racks, {});
    std::reverse(racks.begin(), racks.end());
    NoCongestionStorageCondition same_seed(racks, {}, 42);
    NoCongestionStorageCondition other_seed(racks, {}, 123);
    bool differs = false, saw_up = false, saw_down = false, saw_mixed_nodes = false;
    for (size_t step = 0; step < 30; ++step)
    {
        defaults.advance_availability(0.5, 0.4);
        same_seed.advance_availability(0.5, 0.4);
        other_seed.advance_availability(0.5, 0.4);
        for (size_t rack : {7u, 42u, 99u})
        {
            EXPECT_EQ(defaults.get_rack_status(RackId{rack}), same_seed.get_rack_status(RackId{rack}));
            saw_up |= defaults.get_rack_status(RackId{rack});
            saw_down |= !defaults.get_rack_status(RackId{rack});
            differs |= defaults.get_rack_status(RackId{rack}) != other_seed.get_rack_status(RackId{rack});
            // Expose the underlying node states, including for an offline rack.
            defaults.change_rack_status(RackId{rack}, true);
            same_seed.change_rack_status(RackId{rack}, true);
            other_seed.change_rack_status(RackId{rack}, true);
            for (size_t node = 0; node < 16; ++node)
            {
                EXPECT_EQ(defaults.get_machine_status({rack, node}), same_seed.get_machine_status({rack, node}));
                differs |= defaults.get_machine_status({rack, node}) != other_seed.get_machine_status({rack, node});
                saw_mixed_nodes |= defaults.get_machine_status({rack, node}) != defaults.get_machine_status({rack, 0});
            }
        }
    }
    EXPECT_TRUE(differs);
    EXPECT_TRUE(saw_up);
    EXPECT_TRUE(saw_down);
    EXPECT_TRUE(saw_mixed_nodes);
}

TEST(StorageAvailabilityTest, InvalidProbabilityDoesNotChangeStateOrRandomSequence)
{
    NoCongestionStorageCondition conditions(topology(), {}, 123);
    NoCongestionStorageCondition reference(topology(), {}, 123);
    for (double p : {-0.1, 1.1, std::numeric_limits<double>::infinity(),
                     std::numeric_limits<double>::quiet_NaN()})
    {
        EXPECT_THROW(conditions.advance_availability(p, 0.5), std::invalid_argument);
        EXPECT_THROW(conditions.advance_availability(0.5, p), std::invalid_argument);
        EXPECT_TRUE(conditions.get_rack_status(RackId{7}));
        EXPECT_TRUE(conditions.get_machine_status({7, 0}));
        EXPECT_FALSE(conditions.get_machine_status({7, 1}));
    }
    for (size_t step = 0; step < 10; ++step)
    {
        conditions.advance_availability(0.5, 0.5);
        reference.advance_availability(0.5, 0.5);
        for (size_t rack : {7u, 42u, 99u})
        {
            EXPECT_EQ(conditions.get_rack_status(RackId{rack}), reference.get_rack_status(RackId{rack}));
            conditions.change_rack_status(RackId{rack}, true);
            reference.change_rack_status(RackId{rack}, true);
            for (size_t node = 0; node < 16; ++node)
                EXPECT_EQ(conditions.get_machine_status({rack, node}), reference.get_machine_status({rack, node}));
        }
    }
}
