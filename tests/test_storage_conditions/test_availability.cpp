#include "src/storage_conditions/no_congestion_storage_condition.h"
#include <gtest/gtest.h>
#include <limits>

TEST(StorageAvailabilityTest, ProbabilityEndpointsFailAndRecoverEveryMachine)
{
    NoCongestionStorageCondition conditions(
        {{true, 10.0, 2.0}, {false, 20.0, 3.0}}, {{{0, 0}, 1}});
    conditions.advance_availability(1.0);
    EXPECT_FALSE(conditions.get_machine_status(0));
    EXPECT_FALSE(conditions.get_machine_status(1));
    conditions.advance_availability(0.0);
    EXPECT_TRUE(conditions.get_machine_status(0));
    EXPECT_TRUE(conditions.get_machine_status(1));
    EXPECT_EQ(conditions.get_shard_location({0, 0}), 1u);
    EXPECT_DOUBLE_EQ(conditions.get_retrieval_delay(1, 3000), 21.0);
}

TEST(StorageAvailabilityTest, DefaultSeedMatchesExplicit42AndAdvances)
{
    std::vector<machine_info> machines(32, {true, 0.0, 1.0});
    NoCongestionStorageCondition defaults(machines, {});
    NoCongestionStorageCondition explicit_seed(machines, {}, 42);
    bool saw_change = false;
    bool saw_mixed_states = false;
    for (size_t step = 0; step < 20; ++step)
    {
        const bool previous = defaults.get_machine_status(0);
        defaults.advance_availability(0.5);
        explicit_seed.advance_availability(0.5);
        saw_change |= previous != defaults.get_machine_status(0);
        for (size_t id = 0; id < machines.size(); ++id)
        {
            EXPECT_EQ(defaults.get_machine_status(id), explicit_seed.get_machine_status(id));
            saw_mixed_states |= defaults.get_machine_status(id) != defaults.get_machine_status(0);
        }
    }
    EXPECT_TRUE(saw_change);
    EXPECT_TRUE(saw_mixed_states);
}

TEST(StorageAvailabilityTest, InvalidProbabilityDoesNotChangeState)
{
    NoCongestionStorageCondition conditions({{true, 0.0, 1.0}, {false, 0.0, 1.0}}, {});
    for (double p : {-0.1, 1.1, std::numeric_limits<double>::infinity(),
                     std::numeric_limits<double>::quiet_NaN()})
    {
        EXPECT_THROW(conditions.advance_availability(p), std::invalid_argument);
        EXPECT_TRUE(conditions.get_machine_status(0));
        EXPECT_FALSE(conditions.get_machine_status(1));
    }
}
