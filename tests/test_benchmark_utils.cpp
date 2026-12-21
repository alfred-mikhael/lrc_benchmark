#include "benchmarks/experiment.h"
#include <gtest/gtest.h>
#include <array>
#include <sstream>
#include "src/machine_selection.h"

namespace
{
    benchmark::ExampleOptions parse_arguments(std::initializer_list<std::string> arguments,
                                      bool allow_code_selection = false)
    {
        std::vector<std::string> strings{"benchmark"};
        strings.insert(strings.end(), arguments.begin(), arguments.end());
        std::vector<char *> argv;
        for (auto &value : strings)
            argv.push_back(value.data());
        auto config = benchmark::parse_options(static_cast<int>(argv.size()), argv.data());
        auto options = benchmark::example_options(config, allow_code_selection);
        finish_parameters(config.args);
        return options;
    }
}

TEST(BenchmarkOptionsTest, ParsesDimensionsExtentAndCauchyInEitherOrder)
{
    for (const auto &options : {
             parse_arguments({"--cauchy", "--data", "7", "--parity", "3", "--extent-size", "1001", "--threads", "2"}),
             parse_arguments({"--extent-size", "1001", "--threads", "2", "--parity", "3", "--data", "7", "--cauchy"})})
    {
        EXPECT_EQ(options.data_count, 7u);
        EXPECT_EQ(options.parity_count, 3u);
        EXPECT_EQ(options.extent_size, 1001u);
        EXPECT_EQ(options.thread_count, 2u);
        EXPECT_EQ(options.code, "cauchy");
    }
}

TEST(BenchmarkOptionsTest, PreservesDefaultExtentSizeAndHandlesReplication)
{
    const auto defaults = parse_arguments({});
    EXPECT_EQ(defaults.data_count, BENCHMARK_DATA_SHARDS);
    EXPECT_EQ(defaults.parity_count, BENCHMARK_PARITY_SHARDS);
    EXPECT_EQ(defaults.extent_size, defaults.data_count * benchmark::shard_bytes);
    EXPECT_EQ(parse_arguments({"--data", "5"}).extent_size, defaults.extent_size);
    const auto replica = parse_arguments({"--parity", "2", "--code", "replica", "--extent-size", "123"}, true);
    EXPECT_EQ(replica.data_count, 1u);
    EXPECT_EQ(replica.parity_count, 2u);
    EXPECT_EQ(replica.extent_size, 123u);
    EXPECT_EQ(replica.code, "replica");
    EXPECT_THROW(parse_arguments({"--code", "replica", "--data", "2"}, true), std::invalid_argument);
    EXPECT_EQ(parse_arguments({"--data", "255", "--parity", "1"}).data_count, 255u);
}

TEST(BenchmarkOptionsTest, RejectsMissingMalformedAndOutOfRangeValues)
{
    for (const std::string flag : {"--threads", "--data", "--parity", "--extent-size"})
    {
        SCOPED_TRACE(flag);
        EXPECT_THROW(parse_arguments({flag}), std::invalid_argument);
        for (const std::string value : {"0", "-1", "abc", "1x", "1.5", "184467440737095516160", "--cauchy"})
            EXPECT_THROW(parse_arguments({flag, value}), std::invalid_argument);
    }
    EXPECT_THROW(parse_arguments({"--threads", "65536"}), std::invalid_argument);
    EXPECT_THROW(parse_arguments({"--data", "256"}), std::invalid_argument);
    EXPECT_THROW(parse_arguments({"--parity", "256"}), std::invalid_argument);
    EXPECT_THROW(parse_arguments({"--data", "255", "--parity", "2"}), std::invalid_argument);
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
    EXPECT_DOUBLE_EQ(stats.p95, 3.85);
    EXPECT_DOUBLE_EQ(stats.minimum, 1);
    EXPECT_DOUBLE_EQ(stats.maximum, 4);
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
    EXPECT_EQ(output.str(), "Decode: n=4, mean=2.5 ms, median=2.5 ms, variance=1.25 ms^2, "
                            "p90=3.7 ms, p95=3.85 ms, p99=3.97 ms, min=1 ms, max=4 ms\n");
}

TEST(BenchmarkTopologyTest, ModelsAndCopiesBorrowTheSameLayout)
{
    static_assert(!std::is_constructible_v<Availability, ClusterTopology &&>);
    static_assert(!std::is_constructible_v<FluidNetworkModel, ClusterTopology &&>);
    const ClusterTopology layout{{7, 9}, {42, 9}};
    const Cluster cluster(layout);
    Availability storage(cluster.topology());
    FluidNetworkModel network(cluster.topology());
    auto other_storage = storage;
    auto other_network = network;
    EXPECT_EQ(&storage.topology(), &cluster.topology());
    EXPECT_EQ(&network.topology(), &cluster.topology());
    EXPECT_EQ(&other_storage.topology(), &cluster.topology());
    EXPECT_EQ(&other_network.topology(), &cluster.topology());
    other_storage.fail_machine({7, 9});
    EXPECT_TRUE(storage.available({7, 9}));
    other_network.initiate_transfer({7, 9}, {42, 9}, 1000);
    EXPECT_FALSE(network.next_event());
}

TEST(BenchmarkTopologyTest, PlacesShardsRoundRobinAcrossRacksIncludingPartialLastRack)
{
    const auto layout = benchmark::make_topology(7, 3);
    auto cluster = benchmark::make_cluster(layout, 7);
    Availability conditions(cluster.topology());
    const std::array<MachineLocation, 7> expected{{
        {0, 0}, {1, 0}, {2, 0}, {0, 1}, {1, 1}, {0, 2}, {1, 2}}};
    for (size_t id = 0; id < 7; ++id)
    {
        const auto location = cluster.locate({0, id});
        EXPECT_EQ(location, expected[id]);
        EXPECT_TRUE(conditions.available(location));
    }
    conditions.fail_rack(RackId{1});
    conditions.fail_machine({0, 1});
    for (size_t id = 0; id < 7; ++id)
        EXPECT_EQ(conditions.available(cluster.locate({0, id})),
                  id == 0 || id == 2 || id == 5);
    conditions.restore_rack(RackId{1});
    EXPECT_TRUE(conditions.available({1, 1}));
    EXPECT_FALSE(conditions.available({0, 1}));
}

TEST(BenchmarkTopologyTest, PlacesExactlyTheRequestedShardCount)
{
    const auto topology = benchmark::make_topology(3, 2);
    const auto sparse = benchmark::make_cluster(topology, 2);
    EXPECT_EQ(sparse.get_shard_locations().size(), 2u);
    EXPECT_THROW(sparse.locate({0, 2}), std::out_of_range);

    const auto colocated = benchmark::make_cluster(topology, 4);
    EXPECT_EQ(colocated.get_shard_locations().size(), 4u);
    EXPECT_EQ(colocated.locate({0, 0}), colocated.locate({0, 3}));
}

TEST(BenchmarkTopologyTest, SelectsOfflineDataForRackOrNodeFailuresReproducibly)
{
    for (bool rack_failures : {false, true})
    {
        const auto layout = benchmark::make_topology(7, 2);
        const auto cluster = benchmark::make_cluster(layout, 7);
        std::mt19937_64 failures(42), replay(42);
        std::mt19937_64 generator(123), reference(123);
        size_t steps = 0, reference_steps = 0;
        for (size_t trial = 0; trial < 20; ++trial)
        {
            const double node_p = rack_failures ? 0 : 0.5;
            const double rack_p = rack_failures ? 0.5 : 0;
            const auto [target, first] = benchmark::choose_offline_target(cluster, 4, {node_p, rack_p}, failures, generator, steps);
            const auto [paired, second] = benchmark::choose_offline_target(cluster, 4, {node_p, rack_p}, replay, reference, reference_steps);
            EXPECT_EQ(target, paired);
            EXPECT_FALSE(second.available(cluster.locate({0, paired})));
            EXPECT_LT(target.id, 4u);
            EXPECT_FALSE(first.available(cluster.locate({0, target})));
            if (rack_failures)
            {
                EXPECT_FALSE(first.available(cluster.locate({0, target}).rack_id));
            }
            EXPECT_EQ(steps, reference_steps);
        }
    }
}

TEST(BenchmarkOptionsTest, ParsesNetworkAndIndependentSeeds)
{
    const auto options = parse_arguments({"--code", "cauchy", "--machine-speed", "2.5", "--rack-speed", "0.75",
        "--background-min", "0.1", "--background-max", "0.6", "--nodes-per-rack", "3",
        "--repetitions", "7", "--node-failure", "0", "--rack-failure", "0.2",
        "--availability-seed", "1", "--background-seed", "2", "--selection-seed", "3",
        "--target-seed", "4", "--data-seed", "0"}, true);
    EXPECT_EQ(options.code, "cauchy");
    EXPECT_DOUBLE_EQ(options.machine_speed, 2.5);
    EXPECT_DOUBLE_EQ(options.rack_speed, 0.75);
    EXPECT_DOUBLE_EQ(options.background_min, 0.1);
    EXPECT_DOUBLE_EQ(options.background_max, 0.6);
    EXPECT_EQ(options.nodes_per_rack, 3u);
    EXPECT_EQ(options.repetitions, 7u);
    EXPECT_DOUBLE_EQ(options.node_failure, 0);
    EXPECT_DOUBLE_EQ(options.rack_failure, 0.2);
    EXPECT_EQ(options.availability_seed, 1u);
    EXPECT_EQ(options.background_seed, 2u);
    EXPECT_EQ(options.selection_seed, 3u);
    EXPECT_EQ(options.target_seed, 4u);
    EXPECT_EQ(options.data_seed, 0u);
}

TEST(BenchmarkOptionsTest, RejectsInvalidNetworkAndSamplingParameters)
{
    for (const std::string flag : {"--machine-speed", "--rack-speed"})
        for (const std::string value : {"0", "-1", "inf", "nan", "1x"})
            EXPECT_THROW(parse_arguments({flag, value}), std::invalid_argument);
    for (const std::string flag : {"--background-min", "--background-max", "--node-failure", "--rack-failure"})
        for (const std::string value : {"-1", "1.1", "inf", "nan"})
            EXPECT_THROW(parse_arguments({flag, value}), std::invalid_argument);
    EXPECT_THROW(parse_arguments({"--background-min", "0.7", "--background-max", "0.5"}), std::invalid_argument);
    EXPECT_THROW(parse_arguments({"--background-max", "1"}), std::invalid_argument);
    EXPECT_THROW(parse_arguments({"--node-failure", "0", "--rack-failure", "0"}), std::invalid_argument);
    for (const std::string flag : {"--repetitions", "--nodes-per-rack"})
        EXPECT_THROW(parse_arguments({flag, "0"}), std::invalid_argument);
    for (const std::string flag : {"--availability-seed", "--background-seed", "--selection-seed", "--target-seed", "--data-seed"})
    {
        EXPECT_THROW(parse_arguments({flag, "-1"}), std::invalid_argument);
        EXPECT_THROW(parse_arguments({flag, "18446744073709551616"}), std::invalid_argument);
        EXPECT_THROW(parse_arguments({flag}), std::invalid_argument);
    }
    EXPECT_NO_THROW(parse_arguments({"--background-min", "0", "--background-max", "0"}));
    EXPECT_NO_THROW(parse_arguments({"--background-min", "0.5", "--background-max", "0.5"}));
}

TEST(BenchmarkTopologyTest, ConfiguresNetworkSeparatelyAndCopiesSampledScenarios)
{
    auto options = parse_arguments({"--machine-speed", "2", "--rack-speed", "1",
        "--background-min", "0.5", "--background-max", "0.5"});
    const auto layout = benchmark::make_topology(2, 1);
    auto baseline = benchmark::make_network(layout, options);
    auto sampled = baseline;
    BackgroundLoad background(options.background_min, options.background_max, options.background_seed);
    sampled.sample_background_load(background);
    auto paired = sampled; // Same sampled capacities, independent transfer progress.
    for (auto *network : {&baseline, &sampled, &paired})
        network->initiate_transfer({0, 0}, {1, 0}, 1000);
    ASSERT_TRUE(baseline.next_event());
    ASSERT_TRUE(sampled.next_event());
    EXPECT_EQ(*sampled.next_event(), *paired.next_event());
    EXPECT_EQ(sampled.next_event()->time_since_epoch(), 2 * baseline.next_event()->time_since_epoch());
    EXPECT_THROW(benchmark::make_topology(1, 0), std::invalid_argument);
    EXPECT_THROW(benchmark::make_topology(0, 1), std::invalid_argument);
}

TEST(BenchmarkTopologyTest, SelectionCallsDoNotChangeBackgroundOrAvailabilityStreams)
{
    const auto options = parse_arguments({});
    const auto layout = benchmark::make_topology(4, 2);
    const auto cluster = benchmark::make_cluster(layout, 4);
    std::mt19937_64 failures(options.availability_seed), replay(options.availability_seed);
    BackgroundLoad background(0, 0.5, options.background_seed), expected(0, 0.5, options.background_seed);
    UniformMachineSelection selection(options.selection_seed);
    const std::array<MachineLocation, 2> candidates{{{0, 0}, {1, 0}}};
    for (size_t trial = 0; trial < 10; ++trial)
    {
        for (size_t i = 0; i <= trial; ++i) selection.select(candidates);
        auto network = benchmark::make_network(layout, options);
        auto paired = network;
        network.sample_background_load(background);
        paired.sample_background_load(expected);
        network.initiate_transfer({0, 0}, {1, 0}, 1000);
        paired.initiate_transfer({0, 0}, {1, 0}, 1000);
        EXPECT_EQ(network.next_event(), paired.next_event());
        Availability storage(cluster.topology()), reference(cluster.topology());
        storage.sample_failures(FailureProbability{0.5, 0.1}, failures);
        reference.sample_failures(FailureProbability{0.5, 0.1}, replay);
        for (const auto &[address, location] : cluster.get_shard_locations())
            EXPECT_EQ(storage.available(location), reference.available(location));
    }
}

TEST(BenchmarkOptionsTest, DiskReadsDefaultToOffAndApplyToEveryMachine)
{
    const auto defaults = parse_arguments({}, true);
    EXPECT_EQ(defaults.disk.name, "off");
    EXPECT_EQ(defaults.disk_seed, BENCHMARK_SEED + 5u);
    EXPECT_EQ(parse_arguments({"--seed", "100"}, true).disk_seed, 105u);
    for (const auto &[name, mean] : std::initializer_list<std::pair<const char *, long double>>{
             {"off", 0}, {"slow", 0.270L}, {"med", 0.560L}, {"fast", 14.0L}})
    {
        const auto options = parse_arguments({"--disk-read", name, "--disk-seed", "0"}, true);
        EXPECT_EQ(options.disk.name, name);
        EXPECT_EQ(options.disk_seed, 0u);
        const auto layout = benchmark::make_topology(3, 2);
        const auto cluster = benchmark::make_cluster(layout, 3, options.disk);
        for (const auto &[rack_id, rack] : cluster.topology().racks())
            for (auto id : rack)
            {
                const auto disk = cluster.disk({rack_id, id});
                EXPECT_EQ(disk.mean, mean);
                EXPECT_EQ(disk.variance, options.disk.variance());
            }
    }
}

TEST(BenchmarkOptionsTest, OneMiBReadLatencyMatchesFittedPercentiles)
{
    // For lognormal throughput, reciprocal throughput has the same log variance.
    auto latency_ms = [](benchmark::DiskPreset disk, long double z) {
        const auto v = std::log1p(disk.variance() / (disk.mean * disk.mean));
        return 1.048576L / disk.mean * std::exp(v / 2 + z * std::sqrt(v));
    };
    struct Target { const char *name; long double p90, p99; };
    constexpr Target targets[] = {{"slow", 40, 200}, {"med", 7, 30}, {"fast", 0.9L, 5}};
    for (const auto &[name, target90, target99] : targets)
    {
        SCOPED_TRACE(name);
        const auto disk = benchmark::parse_disk_profile(name);
        const auto p90 = latency_ms(disk, 1.2815515655L);
        const auto p99 = latency_ms(disk, 2.3263478740L);
        EXPECT_NEAR(p90 / target90 - 1, 1 - p99 / target99, 0.001);
    }
}

TEST(BenchmarkOptionsTest, DiskSeedReplaysSamplesAndIsReported)
{
    const auto options = parse_arguments({"--disk-read", "med", "--disk-seed", "987"}, true);
    const auto layout = benchmark::make_topology(1, 1);
    const auto cluster = benchmark::make_cluster(layout, 1, options.disk);
    std::mt19937_64 first(options.disk_seed), replay(options.disk_seed), other(988);
    const auto profile = cluster.disk({0, 0});
    const auto delay = get_disk_read_delay(profile, 1000, first);
    EXPECT_GT(delay.count(), 0);
    EXPECT_EQ(delay, get_disk_read_delay(profile, 1000, replay));
    EXPECT_NE(delay, get_disk_read_delay(profile, 1000, other));
    std::ostringstream output;
    benchmark::print_disk_configuration(options, output);
    EXPECT_EQ(output.str(), "Disk read: med, mean=0.56 kB/us, variance=0.38395373 (kB/us)^2, seed=987\n");
}

TEST(BenchmarkOptionsTest, RejectsInvalidDiskOptionsAndComputeOnlyUse)
{
    EXPECT_THROW(parse_arguments({"--disk-read", "unknown"}, true), std::invalid_argument);
    EXPECT_THROW(parse_arguments({"--disk-read"}, true), std::invalid_argument);
    EXPECT_THROW(parse_arguments({"--disk-seed"}, true), std::invalid_argument);
    EXPECT_THROW(parse_arguments({"--disk-seed", "-1"}, true), std::invalid_argument);
    EXPECT_THROW(parse_arguments({"--disk-read", "fast"}), std::invalid_argument);
    EXPECT_THROW(parse_arguments({"--disk-seed", "1"}), std::invalid_argument);
}

TEST(BenchmarkOptionsTest, ReportsNetworkUnitsAndBackgroundBounds)
{
    const auto options = parse_arguments({"--machine-speed", "2", "--rack-speed", "3", "--background-max", "0"});
    std::ostringstream output;
    benchmark::print_network_configuration(options, output);
    EXPECT_NE(output.str().find("machine=2 kb/us, rack=3 kb/us"), std::string::npos);
    EXPECT_NE(output.str().find("uniform[0, 0]"), std::string::npos);
}
