#include "benchmarks/utils.h"
#include <gtest/gtest.h>
#include <array>
#include <sstream>

TEST(BenchmarkStatisticsTest, ComputesPopulationStatisticsWithoutChangingInput)
{
    const std::array<double, 4> samples{4.0, 1.0, 3.0, 2.0};
    const auto stats = benchmark::compute_statistics(samples);
    EXPECT_EQ(stats.count, 4u);
    EXPECT_DOUBLE_EQ(stats.mean, 2.5);
    EXPECT_DOUBLE_EQ(stats.median, 2.5);
    EXPECT_DOUBLE_EQ(stats.variance, 1.25);
    EXPECT_DOUBLE_EQ(stats.p90, 3.7);
    EXPECT_DOUBLE_EQ(stats.p99, 3.97);
    EXPECT_EQ(samples.front(), 4.0);
}

TEST(BenchmarkStatisticsTest, HandlesSingletonAndEmptySamples)
{
    const std::array<double, 1> samples{7.0};
    const auto stats = benchmark::compute_statistics(samples);
    EXPECT_DOUBLE_EQ(stats.mean, 7.0);
    EXPECT_DOUBLE_EQ(stats.median, 7.0);
    EXPECT_DOUBLE_EQ(stats.variance, 0.0);
    EXPECT_DOUBLE_EQ(stats.p90, 7.0);
    EXPECT_DOUBLE_EQ(stats.p99, 7.0);
    EXPECT_THROW(benchmark::compute_statistics({}), std::invalid_argument);
    std::ostringstream output;
    benchmark::print_statistics("Failure", {}, output);
    EXPECT_EQ(output.str(), "Failure: n=0 (no samples)\n");
}

TEST(BenchmarkStatisticsTest, FormatsAllStatisticsWithUnits)
{
    const std::array<double, 4> samples{1.0, 2.0, 3.0, 4.0};
    std::ostringstream output;
    benchmark::print_statistics("Decode", samples, output);
    EXPECT_EQ(output.str(), "Decode: n=4, mean=2.5 ms, median=2.5 ms, variance=1.25 ms^2, p90=3.7 ms, p99=3.97 ms\n");
}
