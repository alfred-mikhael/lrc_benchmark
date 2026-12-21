#include "src/availability.h"
#include <gtest/gtest.h>
#include <limits>
#include <type_traits>

namespace
{
ClusterTopology topology(std::initializer_list<size_t> ids = {7, 42, 99})
{
    ClusterTopology racks;
    for (auto id : ids)
    {
        racks.add_rack({id});
        for (size_t node = 0; node < 16; ++node)
            racks.add_machine({id, node});
    }
    return racks;
}
}

static_assert(!std::is_constructible_v<Availability, ClusterTopology &&>);

TEST(AvailabilityTest, ProbabilityEndpointsAndNodesInsideOfflineRacks)
{
    const auto layout = topology();
    std::mt19937_64 rng(42);
    for (double machine_p : {0.0, 1.0})
        for (double rack_p : {0.0, 1.0})
        {
            Availability state(layout);
            state.sample_failures(FailureProbability{machine_p, rack_p}, rng);
            for (const auto &[rack, nodes] : layout.racks())
            {
                EXPECT_EQ(state.available(rack), rack_p == 0);
                for (auto node : nodes)
                    EXPECT_EQ(state.available({rack, node}), machine_p == 0 && rack_p == 0);
                state.restore_rack(rack);
                for (auto node : nodes)
                    EXPECT_EQ(state.available({rack, node}), machine_p == 0);
            }
        }
    const ClusterTopology empty;
    Availability state(empty);
    EXPECT_NO_THROW(state.sample_failures(FailureProbability{1, 1}, rng));
    EXPECT_NO_THROW(state.sample_failures(FailureCount{}, rng));
}

TEST(AvailabilityTest, PreservesOrderedDrawsAndAdvancesAcrossBaselineCopies)
{
    const auto layout = topology({99, 42, 7});
    Availability baseline(layout);
    baseline.fail_rack({7});
    baseline.fail_machine({42, 1});
    std::mt19937_64 rng(42), reference(42);
    std::bernoulli_distribution rack_failed(0.4), machine_failed(0.5);
    for (int trial = 0; trial < 30; ++trial)
    {
        auto state = baseline;
        state.sample_failures(FailureProbability{0.5, 0.4}, rng);
        for (const auto &[rack, nodes] : layout.racks())
        {
            const bool offline = rack_failed(reference);
            EXPECT_EQ(state.available(rack), !offline && rack != RackId{7});
            state.restore_rack(rack);
            for (auto node : nodes)
            {
                const bool failed = machine_failed(reference);
                const MachineLocation location{rack, node};
                EXPECT_EQ(state.available(location), !failed && location != (MachineLocation{42, 1}));
            }
        }
        EXPECT_EQ(rng, reference);
        EXPECT_FALSE(baseline.available(RackId{7}));
        EXPECT_TRUE(baseline.available({42, 2}));
    }
}

TEST(AvailabilityTest, InvalidProbabilityLeavesStateAndGeneratorUntouched)
{
    const auto layout = topology();
    Availability state(layout);
    state.fail_machine({7, 1});
    std::mt19937_64 rng(123);
    const auto original = rng;
    for (double p : {-0.1, 1.1, std::numeric_limits<double>::infinity(),
                     std::numeric_limits<double>::quiet_NaN()})
    {
        EXPECT_THROW(state.sample_failures(FailureProbability{p, 0.5}, rng), std::invalid_argument);
        EXPECT_THROW(state.sample_failures(FailureProbability{0.5, p}, rng), std::invalid_argument);
        EXPECT_TRUE(state.available({7, 0}));
        EXPECT_FALSE(state.available({7, 1}));
        EXPECT_EQ(rng, original);
    }
}

TEST(AvailabilityTest, ValidatesIdsAndMasksMachineOutages)
{
    const ClusterTopology layout{{7, 1}, {7, 2}};
    Availability state(layout);
    state.fail_machine({7, 1});
    state.fail_rack({7});
    EXPECT_THROW(state.available({7, 3}), std::out_of_range);
    EXPECT_THROW(state.fail_machine({7, 3}), std::out_of_range);
    EXPECT_THROW(state.restore_machine({7, 3}), std::out_of_range);
    EXPECT_THROW(state.available(RackId{8}), std::out_of_range);
    EXPECT_THROW(state.fail_rack({8}), std::out_of_range);
    EXPECT_THROW(state.restore_rack({8}), std::out_of_range);
    state.restore_machine({7, 2});
    EXPECT_FALSE(state.available({7, 2}));
    state.restore_rack({7});
    EXPECT_TRUE(state.available({7, 2}));
    EXPECT_FALSE(state.available({7, 1}));
    state.restore_machine({7, 1});
    EXPECT_TRUE(state.available({7, 1}));
}

TEST(AvailabilityTest, CountsAdditionalOutagesOutsideFailedRacks)
{
    const auto layout = topology();
    Availability baseline(layout);
    baseline.fail_rack({7});
    baseline.fail_machine({42, 1});
    baseline.fail_machine({99, 1});
    auto state = baseline;
    std::mt19937_64 rng(42);
    state.sample_failures(FailureCount{3, 1}, rng);
    EXPECT_FALSE(state.available(RackId{7}));
    EXPECT_NE(state.available(RackId{42}), state.available(RackId{99}));
    for (const auto &[rack, nodes] : layout.racks())
    {
        const bool online = state.available(rack);
        state.restore_rack(rack);
        size_t additional = 0;
        for (auto node : nodes)
        {
            const MachineLocation location{rack, node};
            if (!state.available(location) && baseline.available(location))
                ++additional;
        }
        EXPECT_EQ(additional, online ? 3u : 0u);
        EXPECT_EQ(state.available({rack, 1}), rack == RackId{7});
    }
}

TEST(AvailabilityTest, InfeasibleCountsDoNotCommitPartialOutages)
{
    const ClusterTopology layout{{7, 1}, {42, 1}, {42, 2}, {42, 3}};
    Availability state(layout);
    state.fail_machine({42, 1});
    std::mt19937_64 rng(42);
    EXPECT_THROW(state.sample_failures(FailureCount{0, 3}, rng), std::invalid_argument);
    EXPECT_THROW(state.sample_failures(FailureCount{3, 1}, rng), std::invalid_argument);
    EXPECT_TRUE(state.available({7, 1}));
    EXPECT_TRUE(state.available({42, 2}));
    EXPECT_TRUE(state.available({42, 3}));
    EXPECT_FALSE(state.available({42, 1}));
}

TEST(AvailabilityTest, UnevenRacksDoNotTriggerASilentRedraw)
{
    const ClusterTopology layout{{7, 1}, {42, 1}, {42, 2}};
    bool saw_infeasible = false, saw_feasible = false;
    for (unsigned seed = 0; seed < 64; ++seed)
    {
        Availability racks(layout), state(layout);
        std::mt19937_64 rng(seed), replay(seed);
        racks.sample_failures(FailureCount{0, 1}, replay);
        if (racks.available(RackId{7}))
        {
            saw_infeasible = true;
            EXPECT_THROW(state.sample_failures(FailureCount{2, 1}, rng), std::invalid_argument);
            EXPECT_TRUE(state.available(RackId{42}));
        }
        else
        {
            saw_feasible = true;
            state.sample_failures(FailureCount{2, 1}, rng);
            EXPECT_FALSE(state.available(RackId{7}));
            EXPECT_FALSE(state.available({42, 1}));
            EXPECT_FALSE(state.available({42, 2}));
        }
    }
    EXPECT_TRUE(saw_infeasible);
    EXPECT_TRUE(saw_feasible);
}
