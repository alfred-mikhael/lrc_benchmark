#include "src/network_conditions/background_load.h"
#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>

TEST(BackgroundLoadTest, DefaultSamplesStayWithinBoundsAndVaryByDirectionAndLink)
{
    BackgroundLoad load;
    const auto reservations = load.sample_loads(std::vector<LinkCapacity>(20));
    ASSERT_EQ(reservations.size(), 20u);
    bool different_directions = false;
    bool different_links = false;
    for (const auto &reservation : reservations)
    {
        EXPECT_GE(reservation.incoming, 0);
        EXPECT_LE(reservation.incoming, 0.5);
        EXPECT_GE(reservation.outgoing, 0);
        EXPECT_LE(reservation.outgoing, 0.5);
        different_directions |= reservation.incoming != reservation.outgoing;
        different_links |= reservation.incoming != reservations.front().incoming;
    }
    EXPECT_TRUE(different_directions);
    EXPECT_TRUE(different_links);
}

TEST(BackgroundLoadTest, SupportsNoLoadAndConstantReservations)
{
    for (double fraction : {0.0, 0.25, 0.9})
    {
        BackgroundLoad load(fraction, fraction);
        const auto reservations = load.sample_loads({{1, 2}, {3, 4}});
        ASSERT_EQ(reservations.size(), 2u);
        for (const auto &reservation : reservations)
        {
            EXPECT_DOUBLE_EQ(reservation.incoming, fraction);
            EXPECT_DOUBLE_EQ(reservation.outgoing, fraction);
        }
    }
}

TEST(BackgroundLoadTest, SeedReplaysScenariosAndSuccessiveSamplesAdvanceGenerator)
{
    BackgroundLoad first(0.1, 0.7, 42);
    BackgroundLoad second(0.1, 0.7, 42);
    BackgroundLoad other_seed(0.1, 0.7, 43);
    const std::vector<LinkCapacity> links(10);
    const auto initial = first.sample_loads(links);
    const auto replay = second.sample_loads(links);
    const auto next = first.sample_loads(links);
    const auto other = other_seed.sample_loads(links);
    for (size_t i = 0; i < links.size(); ++i)
    {
        EXPECT_EQ(initial[i].incoming, replay[i].incoming);
        EXPECT_EQ(initial[i].outgoing, replay[i].outgoing);
    }
    EXPECT_NE(initial.front().incoming, next.front().incoming);
    EXPECT_NE(initial.front().incoming, other.front().incoming);
    // Copying a sampler checkpoints its RNG state for paired experiments.
    auto checkpoint = first;
    EXPECT_EQ(first.sample_loads(links).front().outgoing,
              checkpoint.sample_loads(links).front().outgoing);
}

TEST(BackgroundLoadTest, RejectsInvalidBoundsAndCapacities)
{
    const auto infinity = std::numeric_limits<double>::infinity();
    const auto nan = std::numeric_limits<double>::quiet_NaN();
    for (const auto &[minimum, maximum] : std::vector<std::pair<double, double>>{
             {-0.1, 0.5}, {0.6, 0.5}, {0, 1}, {0, infinity}, {nan, 0.5}, {0, nan}})
        EXPECT_THROW((BackgroundLoad{minimum, maximum}), std::invalid_argument);
    BackgroundLoad load;
    for (double invalid : {0.0, -1.0, infinity, nan})
    {
        EXPECT_THROW(load.sample_loads({{invalid, 1}}), std::invalid_argument);
        EXPECT_THROW(load.sample_loads({{1, invalid}}), std::invalid_argument);
    }
    EXPECT_TRUE(load.sample_loads({}).empty());
}
