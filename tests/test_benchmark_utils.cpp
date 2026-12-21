#include "benchmarks/examples.h"
#include "src/codes/reed_solomon/cauchy_rs.h"
#include "src/codes/reed_solomon/reed_solomon.h"
#include <gtest/gtest.h>
#include <array>
#include <sstream>

namespace
{
    auto dimensions(std::initializer_list<const char *> arguments)
    {
        std::vector<const char *> argv{"benchmark"};
        argv.insert(argv.end(), arguments);
        auto options = benchmark::parse_options(argv.size(), argv.data());
        auto code = get(options.args, "code", "rs");
        auto counts = read_example_parameters(options, code);
        finish_parameters(options.args);
        return counts;
    }
}

TEST(BenchmarkOptionsTest, ParsesDimensionsAndCodeInEitherOrder)
{
    EXPECT_EQ(dimensions({}), (std::pair<uint8_t, uint8_t>{BENCHMARK_DATA_SHARDS, 4}));
    EXPECT_EQ(dimensions({"--code", "cauchy", "--parity", "3", "--data", "7"}),
              dimensions({"--data", "7", "--parity", "3", "--code", "cauchy"}));
    EXPECT_EQ(dimensions({"--parity", "2", "--code", "replica"}), (std::pair<uint8_t, uint8_t>{1, 2}));
    EXPECT_EQ(dimensions({"--data", "255", "--parity", "1"}).first, 255);
    EXPECT_THROW(dimensions({"--code", "replica", "--data", "2"}), std::invalid_argument);
    EXPECT_THROW(dimensions({"--code", "azure", "--parity", "2"}), std::invalid_argument);
    EXPECT_THROW(dimensions({"--data", "255", "--parity", "2"}), std::invalid_argument);
    EXPECT_NO_THROW(dimensions({"--node-failures", "1", "--node-failure-probability", "0.2"}));
    EXPECT_THROW(dimensions({"--disk-read", "fast"}), std::invalid_argument);
}

TEST(BenchmarkOptionsTest, RejectsMissingMalformedAndOutOfRangeValues)
{
    for (auto flag : {"--data", "--parity", "--nodes-per-rack"})
    {
        SCOPED_TRACE(flag);
        EXPECT_THROW(dimensions({flag}), std::invalid_argument);
        for (auto value : {"0", "-1", "abc", "1x", "1.5", "184467440737095516160"})
            EXPECT_THROW(dimensions({flag, value}), std::invalid_argument);
    }
    EXPECT_THROW(dimensions({"--data", "256"}), std::invalid_argument);
    EXPECT_THROW(dimensions({"--parity", "256"}), std::invalid_argument);
}

TEST(BenchmarkOptionsTest, PadsShardLengthsAndChecksOverflow)
{
    const ReedSolomonCode rs(7, 3, 1);
    const CauchyReedSolomonCode cauchy(7, 3, 8, 16, 1);
    EXPECT_EQ(EncodedExtent(rs, 1001).shard_size(), 143u);
    EXPECT_EQ(EncodedExtent(cauchy, 1001).shard_size(), 256u);
    const CauchyReedSolomonCode single(1, 1, 8, 1, 1);
    EXPECT_THROW(EncodedExtent(single, std::numeric_limits<size_t>::max()), std::length_error);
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
    benchmark::print_distribution("Failure", {}, "ms", output);
    EXPECT_EQ(output.str(), "Failure: n=0 (no samples)\n");
}

TEST(BenchmarkStatisticsTest, ScalesTrafficVarianceInSquaredKibibytes)
{
    const std::array<double, 2> bytes{1024, 3072};
    const auto stats = benchmark::in_kibibytes(benchmark::summarize(bytes));
    EXPECT_EQ(stats.count, 2u);
    EXPECT_EQ(stats.mean, 2);
    EXPECT_EQ(stats.variance, 1);
    EXPECT_DOUBLE_EQ(stats.p90, 2.8);
    EXPECT_EQ(stats.minimum, 1);
    EXPECT_EQ(stats.maximum, 3);
}

TEST(BenchmarkStatisticsTest, FormatsAllStatisticsWithUnits)
{
    const std::array<double, 4> samples{1.0, 2.0, 3.0, 4.0};
    std::ostringstream output;
    benchmark::print_distribution("Decode", benchmark::summarize(samples), "ms", output);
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
    benchmark::Options options;
    options.nodes_per_rack = 3;
    const auto cluster = make_example_cluster(options, 7);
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
    auto sparse = benchmark::make_cluster(topology);
    place_extent(sparse, {0}, 2, RoundRobinPlacement{});
    EXPECT_EQ(sparse.get_shard_locations().size(), 2u);
    EXPECT_THROW(sparse.locate({0, 2}), std::out_of_range);

    auto colocated = benchmark::make_cluster(topology);
    place_extent(colocated, {0}, 4, RoundRobinPlacement{});
    EXPECT_EQ(colocated.get_shard_locations().size(), 4u);
    EXPECT_EQ(colocated.locate({0, 0}), colocated.locate({0, 3}));
}

TEST(BenchmarkTopologyTest, SelectsOfflineDataForRackOrNodeFailuresReproducibly)
{
    benchmark::Options options;
    options.extent_size = 256;
    options.nodes_per_rack = 2;
    const auto cluster = make_example_cluster(options, 7);
    ReedSolomonCode code(4, 3, 1);
    for (bool rack_failures : {false, true})
    {
        options.failure_probabilities = rack_failures ? FailureProbability{0, 0.5} : FailureProbability{0.5, 0};
        const benchmark::detail::TrialContext context{options, cluster, code};
        size_t selected = 0;
        for (size_t index = 0; index < 20; ++index)
        {
            benchmark::Trial trial(context, index), replay(context, index);
            const auto target = trial.select_target();
            EXPECT_EQ(target, replay.select_target());
            if (!target) continue;
            ++selected;
            EXPECT_LT(target->shard_id.id, code.num_data_shards());
            const auto host = cluster.locate(*target);
            EXPECT_FALSE(trial.availability.available(host));
            if (rack_failures)
            {
                EXPECT_FALSE(trial.availability.available(host.rack_id));
            }
        }
        EXPECT_GT(selected, 0u);
    }
}

TEST(BenchmarkTopologyTest, ConfiguresNetworkSeparatelyAndCopiesSampledScenarios)
{
    const auto layout = benchmark::make_topology(2, 1);
    auto baseline = benchmark::make_network(layout, 2, 1);
    auto sampled = baseline;
    BackgroundLoad background(0.5, 0.5, 42);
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

TEST(BenchmarkOptionsTest, DiskReadsDefaultToOffAndApplyToEveryMachine)
{
    EXPECT_EQ(benchmark::Options{}.disk_speed, benchmark::DiskSpeed::off);
    EXPECT_THROW(benchmark::parse_disk_speed("unknown"), std::invalid_argument);
    for (const auto &profile : benchmark::disk_profiles)
    {
        const auto speed = benchmark::parse_disk_speed(profile.name);
        const auto cluster = benchmark::make_cluster(benchmark::make_topology(3, 2), speed);
        for (const auto &[rack_id, rack] : cluster.topology().racks())
            for (auto id : rack)
            {
                const auto disk = cluster.disk({rack_id, id});
                EXPECT_EQ(disk.mean, profile.mean);
                EXPECT_EQ(disk.variance, profile.variance());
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
        const auto disk = benchmark::disk_profiles[static_cast<size_t>(benchmark::parse_disk_speed(name))];
        const auto p90 = latency_ms(disk, 1.2815515655L);
        const auto p99 = latency_ms(disk, 2.3263478740L);
        EXPECT_NEAR(p90 / target90 - 1, 1 - p99 / target99, 0.001);
    }
}

TEST(BenchmarkOptionsTest, DiskSamplesReplayForTheSameTrial)
{
    const auto cluster = benchmark::make_cluster(1, 1, benchmark::DiskSpeed::med);
    const auto profile = cluster.disk({0, 0});
    auto sample = [&](size_t trial) {
        std::mt19937_64 generator(benchmark::stream_seed(987, benchmark::Stream::disk, trial));
        return get_disk_read_delay(profile, 1000, generator);
    };
    EXPECT_GT(sample(0).count(), 0);
    EXPECT_EQ(sample(0), sample(0));
    EXPECT_NE(sample(0), sample(1));
}
