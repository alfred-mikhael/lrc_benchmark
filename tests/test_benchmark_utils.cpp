#include "benchmarks/utils.h"
#include <gtest/gtest.h>
#include <array>
#include <sstream>

namespace
{
    benchmark::Options parse_arguments(std::initializer_list<std::string> arguments,
                                      bool allow_code_selection = false)
    {
        std::vector<std::string> strings{"benchmark"};
        strings.insert(strings.end(), arguments.begin(), arguments.end());
        std::vector<char *> argv;
        for (auto &value : strings)
            argv.push_back(value.data());
        auto options = benchmark::parse_options(static_cast<int>(argv.size()), argv.data(), allow_code_selection);
        // The parser's code view may refer to argv; retain a literal for the test result.
        options.code = options.code == "replica" ? "replica" : options.code == "cauchy" ? "cauchy" : "rs";
        return options;
    }
}

TEST(BenchmarkOptionsTest, ParsesDimensionsExtentAndCauchyInEitherOrder)
{
    for (const auto &options : {
             parse_arguments({"--cauchy", "-d", "7", "-p", "3", "-e", "1001", "-n", "2"}),
             parse_arguments({"-e", "1001", "-n", "2", "-p", "3", "-d", "7", "--cauchy"})})
    {
        EXPECT_EQ(options.data_count, 7u);
        EXPECT_EQ(options.parity_count, 3u);
        EXPECT_EQ(options.extent_size, 1001u);
        EXPECT_EQ(options.thread_count, 2u);
        EXPECT_EQ(options.code, "cauchy");
    }
}

TEST(BenchmarkOptionsTest, PreservesDefaultShardSizeAndHandlesReplication)
{
    const auto defaults = parse_arguments({});
    EXPECT_EQ(defaults.data_count, BENCHMARK_DATA_SHARDS);
    EXPECT_EQ(defaults.parity_count, BENCHMARK_PARITY_SHARDS);
    EXPECT_EQ(defaults.extent_size, defaults.data_count * benchmark::shard_bytes);
    EXPECT_EQ(parse_arguments({"-d", "5"}).extent_size, 5 * benchmark::shard_bytes);
    const auto replica = parse_arguments({"-p", "2", "replica", "-e", "123"}, true);
    EXPECT_EQ(replica.data_count, 1u);
    EXPECT_EQ(replica.parity_count, 2u);
    EXPECT_EQ(replica.extent_size, 123u);
    EXPECT_EQ(replica.code, "replica");
    EXPECT_THROW(parse_arguments({"replica", "-d", "2"}, true), std::invalid_argument);
    EXPECT_EQ(parse_arguments({"-d", "255", "-p", "1"}).data_count, 255u);
}

TEST(BenchmarkOptionsTest, RejectsMissingMalformedAndOutOfRangeValues)
{
    for (const std::string flag : {"-n", "-d", "-p", "-e"})
    {
        SCOPED_TRACE(flag);
        EXPECT_THROW(parse_arguments({flag}), std::invalid_argument);
        for (const std::string value : {"0", "-1", "abc", "1x", "1.5", "184467440737095516160", "--cauchy"})
            EXPECT_THROW(parse_arguments({flag, value}), std::invalid_argument);
    }
    EXPECT_THROW(parse_arguments({"-n", "65536"}), std::invalid_argument);
    EXPECT_THROW(parse_arguments({"-d", "256"}), std::invalid_argument);
    EXPECT_THROW(parse_arguments({"-p", "256"}), std::invalid_argument);
    EXPECT_THROW(parse_arguments({"-d", "255", "-p", "2"}), std::invalid_argument);
    EXPECT_THROW(parse_arguments({"--unknown"}), std::invalid_argument);
}

TEST(BenchmarkOptionsTest, PadsShardLengthsAndChecksOverflow)
{
    EXPECT_EQ(benchmark::padded_shard_bytes(1001, {3, 7, 1}), 143u);
    EXPECT_EQ(benchmark::padded_shard_bytes(1001, {3, 7, 128}), 256u);
    EXPECT_EQ(benchmark::padded_shard_bytes(1024, {2, 4, 128}), 256u);
    EXPECT_THROW(benchmark::padded_shard_bytes(std::numeric_limits<size_t>::max(), {1, 1, 2}), std::overflow_error);
}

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

TEST(BenchmarkTopologyTest, GroupsNodesIntoRacksIncludingPartialLastRack)
{
    auto conditions = benchmark::make_conditions(7, 3);
    for (size_t id = 0; id < 7; ++id)
    {
        const auto location = conditions.get_shard_location({0, id});
        EXPECT_EQ(location, (MachineLocation{id / 3, id % 3}));
        EXPECT_TRUE(conditions.get_machine_status(location));
    }
    conditions.change_rack_status(RackId{1}, false);
    conditions.change_machine_status({0, 1}, false);
    for (size_t id = 0; id < 7; ++id)
        EXPECT_EQ(conditions.get_machine_status(conditions.get_shard_location({0, id})),
                  id != 1 && (id < 3 || id >= 6));
    conditions.change_rack_status(RackId{1}, true);
    EXPECT_TRUE(conditions.get_machine_status({1, 1}));
    EXPECT_FALSE(conditions.get_machine_status({0, 1}));
}

TEST(BenchmarkTopologyTest, SelectsOfflineDataForRackOrNodeFailuresReproducibly)
{
    for (bool rack_failures : {false, true})
    {
        auto first = benchmark::make_conditions(7, 2);
        auto second = benchmark::make_conditions(7, 2);
        std::mt19937_64 generator(123), reference(123);
        size_t steps = 0, reference_steps = 0;
        for (size_t trial = 0; trial < 20; ++trial)
        {
            const double node_p = rack_failures ? 0 : 0.5;
            const double rack_p = rack_failures ? 0.5 : 0;
            const auto target = benchmark::choose_offline_target(first, 4, node_p, generator, steps, rack_p);
            EXPECT_EQ(target, benchmark::choose_offline_target(second, 4, node_p, reference, reference_steps, rack_p));
            EXPECT_LT(target.id, 4u);
            EXPECT_FALSE(first.get_machine_status(first.get_shard_location({0, target})));
            if (rack_failures)
            {
                EXPECT_FALSE(first.get_rack_status(first.get_shard_location({0, target}).rack_id));
            }
            EXPECT_EQ(steps, reference_steps);
        }
    }
}
