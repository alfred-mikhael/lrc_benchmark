#include "src/disk.h"
#include <gtest/gtest.h>
#include <limits>

TEST(DiskReadTest, DisabledEmptyAndConstantReadsDoNotConsumeRandomness)
{
    std::mt19937_64 generator(17);
    const auto original = generator;
    EXPECT_EQ(get_disk_read_delay({}, 1000, generator).count(), 0);
    EXPECT_EQ(get_disk_read_delay({2, 1}, 0, generator).count(), 0);
    EXPECT_DOUBLE_EQ(get_disk_read_delay({2, 0}, 3000, generator).count(), 1.5);
    EXPECT_DOUBLE_EQ(get_disk_read_delay({2, 0}, 1, generator).count(), 0.0005);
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
        EXPECT_NEAR(get_disk_read_delay({2, 9}, 5000, actual).count(),
                    expected_delay, expected_delay * 1e-12);
    }
    EXPECT_EQ(actual, expected);
}

TEST(DiskReadTest, RejectsInvalidProfilesWithoutAdvancingGenerator)
{
    const double infinity = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    std::mt19937_64 generator(17);
    const auto original = generator;
    for (const DiskProfile profile : {DiskProfile{-1, 0}, {1, -1},
         {0, 1}, {infinity, 0}, {1, infinity}, {nan, 0}, {1, nan}})
    {
        EXPECT_THROW(get_disk_read_delay(profile, 1000, generator), std::invalid_argument);
        EXPECT_THROW(get_disk_read_delay(profile, 0, generator), std::invalid_argument);
    }
    EXPECT_EQ(generator, original);
}

TEST(DiskReadTest, HandlesExtremeParametersAndRejectsDelayOverflow)
{
    std::mt19937_64 generator(17);
    // Squaring this mean in double would overflow, although the duration is valid.
    EXPECT_GT(get_disk_read_delay({1e200, 1e300}, 1000, generator).count(), 0);
    EXPECT_THROW(get_disk_read_delay({std::numeric_limits<long double>::denorm_min(), 0},
                                    1000, generator), std::overflow_error);
}
