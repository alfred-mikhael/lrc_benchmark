#include "benchmarks/experiment.h"
#include "src/codes/lrc/azure_lrc.h"
#include "src/codes/lrc/replica_code.h"
#include "src/codes/reed_solomon/reed_solomon.h"
#include "src/repair/strategies/direct_strategy.h"
#include "src/repair/strategies/hedged_read_strategy.h"
#include "src/repair/strategies/local_strategy.h"
#include <gtest/gtest.h>

namespace
{
    using benchmark::Options;
    using Milliseconds = std::chrono::duration<double, std::milli>;

    TEST(ExperimentConfiguration, ShortFormRequiresPlacementForExtentZero)
    {
        Options options;
        ReedSolomonCode code(4, 2, options.thread_count);
        EXPECT_THROW(make_cluster(options, code), std::invalid_argument);
        options.racks = 2;
        options.nodes_per_rack = 3;
        options.disk_speed = benchmark::DiskSpeed::fast;
        options.placement = RoundRobinPlacement{};
        auto cluster = make_cluster(options, code);
        EXPECT_EQ(cluster.get_shard_locations().size(), 6u);
        EXPECT_EQ(cluster.locate({0, 1}), (MachineLocation{1, 0}));
        EXPECT_GT(cluster.disk({1, 2}).mean, 0);
        EXPECT_EQ(options.failure_counts.machines, 0u);
        EXPECT_EQ(options.failure_counts.racks, 0u);
        EXPECT_EQ(options.background_min, 0);
        EXPECT_EQ(options.background_max, 0);
        auto policy = options.selection(42);
        EXPECT_NE(dynamic_cast<UniformMachineSelection *>(policy.get()), nullptr);
    }

    TEST(ExperimentConfiguration, StrategiesExposeTheCodeTheyBorrow)
    {
        AzureLRC code(1);
        DirectStrategy direct(code);
        LocalStrategy local(code);
        const RepairStrategy &strategy = local;
        EXPECT_EQ(&direct.code(), &strategy.code());
        EXPECT_EQ(&local.code(), &code);
    }

    TEST(ExperimentConfiguration, ExplicitClusterAllowsDifferentPlacementsPerExtent)
    {
        auto cluster = benchmark::make_cluster(2, 3);
        place_extent(cluster, {7}, 6, SequentialPlacement{});
        place_extent(cluster, {9}, 6, RoundRobinPlacement{});
        auto network = benchmark::make_network(cluster.topology(), 1, 2);
        EXPECT_EQ(&network.topology(), &cluster.topology());
        EXPECT_EQ(cluster.locate({7, 1}), (MachineLocation{0, 1}));
        EXPECT_EQ(cluster.locate({9, 1}), (MachineLocation{1, 0}));
        EXPECT_THROW(benchmark::make_cluster(0, 3), std::invalid_argument);
        EXPECT_THROW(benchmark::make_network(cluster.topology(), 0, 2), std::invalid_argument);
    }

    TEST(ExperimentConfiguration, AcceptsCustomImplementations)
    {
        struct CustomCode : ReedSolomonCode
        {
            CustomCode() : ErasureCode(4, 2), ReedSolomonCode(4, 2, 1) {}
        };
        struct CustomStrategy : RepairStrategy
        {
            const CustomCode &source;
            explicit CustomStrategy(const CustomCode &code) : source(code) {}
            const CustomCode &code() const override { return source; }
            decode_status repair(const RepairSession &) const override { return decode_status::failure; }
        };
        struct FirstMachine : MachineSelectionPolicy
        {
            MachineLocation select(std::span<const MachineLocation> machines) override
            {
                return machines.front();
            }
        };

        Options options;
        CustomCode code;
        CustomStrategy strategy(code);
        EXPECT_EQ(&strategy.code(), &code);
        options.selection = [](uint64_t) { return std::make_unique<FirstMachine>(); };
        options.placement = [](const Cluster &, ExtentId, size_t count)
        {
            return Placement(count, MachineLocation{7, 9});
        };
        options.failure_probabilities = FailureProbability{.machine = 0.25};
        Cluster cluster(ClusterTopology{{7, 9}});
        auto locations = options.placement(cluster, {0}, 6);
        EXPECT_EQ(locations.size(), 6u);
        EXPECT_EQ(options.selection(42)->select(locations), (MachineLocation{7, 9}));
    }

    TEST(TrialSetup, RequiresCompletePlacementsForEveryExtent)
    {
        ReedSolomonCode code(2, 1, 1);
        auto cluster = benchmark::make_cluster(1, 3);
        EXPECT_THROW(benchmark::encode_extents(cluster, code, 64, 42), std::invalid_argument);
        place_extent(cluster, {9}, 3, SequentialPlacement{});
        cluster.add_shard({7, 0}, {0, 0});
        EXPECT_THROW(benchmark::encode_extents(cluster, code, 64, 42), std::invalid_argument);
        cluster.add_shard({7, 1}, {0, 1});
        cluster.add_shard({7, 3}, {0, 2});
        EXPECT_THROW(benchmark::encode_extents(cluster, code, 64, 42), std::invalid_argument);
    }

    TEST(TrialSetup, ManualFailuresAffectEveryExtentOnTheHost)
    {
        Options options;
        options.extent_size = 64;
        ReedSolomonCode code(2, 1, 1);
        auto cluster = benchmark::make_cluster(1, 3);
        place_extent(cluster, {9}, 3, SequentialPlacement{});
        place_extent(cluster, {7}, 3, SequentialPlacement{});
        const benchmark::detail::TrialContext setup{options, cluster, code};
        benchmark::Trial trial(setup, 0);
        EXPECT_THROW(trial.repair_state(), std::logic_error);
        EXPECT_FALSE(trial.select_target());
        const ShardAddress parity{9, 2};
        EXPECT_EQ(trial.select_target(parity), parity);
        trial.fail_host_of(parity);
        EXPECT_FALSE(trial.select_target());
        trial.fail_host_of({9, 1});
        EXPECT_EQ(trial.unavailable_data_shards(), (std::vector<ShardAddress>{{7, 1}, {9, 1}}));
        EXPECT_THROW(trial.select_target(ShardAddress{0, 0}), std::out_of_range);
        benchmark::Trial next(setup, 1);
        EXPECT_FALSE(next.select_target());
        EXPECT_EQ(&next.extents, &trial.extents);
    }

    TEST(TrialSetup, ExactOutagesPrecedeProbabilisticOutages)
    {
        Options options;
        options.extent_size = 64;
        options.failure_counts = {.machines = 1, .racks = 1};
        options.failure_probabilities = {.machine = 0.4, .rack = 0.2};
        ReedSolomonCode code(4, 2, 1);
        auto cluster = benchmark::make_cluster(3, 2);
        place_extent(cluster, {0}, 6, SequentialPlacement{});
        const benchmark::detail::TrialContext context{options, cluster, code};
        for (size_t index = 0; index < 10; ++index)
        {
            benchmark::Trial trial(context, index);
            Availability expected(cluster.topology());
            std::mt19937_64 rng(benchmark::stream_seed(options.seed, benchmark::Stream::outages, index));
            expected.sample_failures(options.failure_counts, rng);
            expected.sample_failures(options.failure_probabilities, rng);
            for (const auto &[address, host] : cluster.get_shard_locations())
                EXPECT_EQ(trial.availability.available(host), expected.available(host));
        }
    }

    TEST(TrialSetup, ManualFailuresSupplementSampledRackOutages)
    {
        Options options;
        options.extent_size = 64;
        options.failure_counts = FailureCount{.racks = 1};
        options.racks = 2;
        options.nodes_per_rack = 2;
        options.placement = RoundRobinPlacement{};
        ReedSolomonCode code(2, 2, 1);
        const auto cluster = make_cluster(options, code);
        const benchmark::detail::TrialContext setup{options, cluster, code};
        benchmark::Trial trial(setup, 0);
        auto target = trial.select_target();
        ASSERT_TRUE(target);
        EXPECT_FALSE(trial.availability.available(cluster.locate(*target).rack_id));
        trial.fail_host_of({0, 1 - target->shard_id.id});
        EXPECT_EQ(trial.unavailable_data_shards().size(), 2u);
    }

    TEST(TrialSetup, RepairRequiresMatchingTopologyAndSelectionPolicy)
    {
        using benchmark::detail::TrialContext;
        Options options;
        options.extent_size = 64;
        ReedSolomonCode code(2, 1, 1);
        DirectStrategy strategy(code);
        auto cluster = benchmark::make_cluster(1, 3);
        place_extent(cluster, {0}, 3, SequentialPlacement{});
        const auto other = cluster;
        const FluidNetworkModel wrong(other.topology());
        const TrialContext context(options, cluster, code);
        EXPECT_THROW(benchmark::Trial(context, wrong, strategy, 0), std::invalid_argument);
        const FluidNetworkModel network(cluster.topology());
        ReedSolomonCode other_code(2, 1, 1);
        DirectStrategy other_strategy(other_code);
        EXPECT_THROW(benchmark::Trial(context, network, other_strategy, 0), std::invalid_argument);
        options.selection = {};
        EXPECT_THROW(benchmark::Trial(context, network, strategy, 0), std::invalid_argument);
        options.selection = [](uint64_t) { return std::unique_ptr<MachineSelectionPolicy>{}; };
        EXPECT_THROW(benchmark::Trial(context, network, strategy, 0), std::invalid_argument);
    }

    TEST(TrialSetup, ReplaysByTrialAndRetryRegardlessOfEarlierReads)
    {
        Options options;
        options.extent_size = 128;
        options.failure_probabilities = FailureProbability{.machine = 0.5};
        options.background_max = 0.6;
        options.racks = 6;
        options.nodes_per_rack = 1;
        options.placement = random_placement(options);
        ReedSolomonCode code(4, 2, 1);
        DirectStrategy strategy(code);
        const auto cluster = make_cluster(options, code);
        EXPECT_EQ(cluster.get_shard_locations(), make_cluster(options, code).get_shard_locations());
        const auto network = benchmark::make_network(cluster.topology(), 1, 2);
        const benchmark::detail::TrialContext first{options, cluster, strategy.code()};
        const benchmark::detail::TrialContext replay{options, cluster, strategy.code()};
        const auto &data = first.extents.at({0});
        EXPECT_TRUE(std::equal(data.shard({0}).get(), data.shard({0}).get() + data.shard_size(),
                               replay.extents.at({0}).shard({0}).get()));
        const std::vector<MachineLocation> candidates{{0, 0}, {1, 0}};
        benchmark::Trial earlier(first, network, strategy, 0);
        for (int i = 0; i < 10; ++i)
        {
            earlier.select_target();
            earlier.repair_state().disk_rng();
            earlier.repair_state().selection().select(candidates);
        }
        auto transfer = [&](benchmark::Trial &trial) {
            trial.availability = Availability(cluster.topology());
            auto &state = trial.repair_state();
            RepairSession session(trial.extents.at({0}), {0}, {0}, cluster, trial.availability,
                                  state.scheduler, state.selection(), state.disk_rng);
            EXPECT_TRUE(session.submit(RequestParameters::direct({1})));
            EXPECT_TRUE(session.receive());
            return session.now();
        };
        transfer(earlier);
        for (size_t retry : {0, 1})
        {
            benchmark::Trial a(first, network, strategy, 1, retry);
            benchmark::Trial b(replay, network, strategy, 1, retry);
            EXPECT_EQ(a.unavailable_data_shards(), b.unavailable_data_shards());
            static_cast<void>(a.select_target(ShardAddress{0, 0}));
            EXPECT_EQ(a.select_target(), b.select_target());
            EXPECT_EQ(a.repair_state().disk_rng(), b.repair_state().disk_rng());
            EXPECT_EQ(a.repair_state().selection().select(candidates), b.repair_state().selection().select(candidates));
            EXPECT_EQ(a.cross_rack_bytes(), 0);
            EXPECT_EQ(transfer(a), transfer(b));
            EXPECT_EQ(a.cross_rack_bytes(), data.shard_size());
        }
        EXPECT_FALSE(network.next_event());
        benchmark::Trial initial(first, network, strategy, 1, 0);
        benchmark::Trial retry(first, network, strategy, 1, 1);
        EXPECT_NE(initial.repair_state().disk_rng(), retry.repair_state().disk_rng());
    }

    class DecodeMeasurement : public ::testing::Test
    {
    protected:
        Options options;
        ReplicaCode code{1, 2};
        std::ostringstream output;
        std::streambuf *original_output{};

        void SetUp() override
        {
            options.repetitions = 1;
            options.extent_size = 64;
            options.placement = SequentialPlacement{};
            original_output = std::cout.rdbuf(output.rdbuf());
        }

        void TearDown() override
        {
            std::cout.rdbuf(original_output);
        }
    };

    TEST_F(DecodeMeasurement, SumsOnlyOperationsAndReportsTheReturnedStatistics)
    {
        sim_time::Duration total{};
        auto result = measure("Pair", options, code, [&](benchmark::Trial &trial) {
            trial.decode(ShardId{0});
            const auto first = trial.simulated_latency();
            trial.fail_host_of({0, 0});
            trial.decode();
            EXPECT_EQ(trial.operation_count(), 2u);
            total = trial.simulated_latency();
            EXPECT_EQ(total, trial.wall_clock_latency());
            EXPECT_GE(total, first);
        });
        EXPECT_EQ(result.measured(), 1u);
        EXPECT_EQ(result.success_rate(), 1);
        EXPECT_DOUBLE_EQ(result.success.simulated.mean, Milliseconds(total).count());
        EXPECT_EQ(result.success.cross_rack_bytes.mean, 0);
        EXPECT_EQ(result.success.simulated.mean, result.success.wall_clock.mean);
        EXPECT_EQ(result.failure.simulated.count, 0u);
        EXPECT_EQ(output.str().find("Wall-clock"), std::string::npos);
        EXPECT_EQ(output.str().find("Simulated failure latency"), std::string::npos);
        EXPECT_EQ(output.str().find("Cross-rack failure"), std::string::npos);
        EXPECT_NE(output.str().find("\n\nCross-rack success traffic"), std::string::npos);
        std::ostringstream report;
        benchmark::print_summary(result, false, report);
        EXPECT_EQ(output.str(), report.str());
    }

    TEST_F(DecodeMeasurement, ReportsOnlyTrafficFromMeasuredAttemptsByOutcome)
    {
        options.repetitions = 2;
        options.extent_size = 256;
        ReedSolomonCode rs(2, 1, 1);
        auto cluster = benchmark::make_cluster(3, 1);
        place_extent(cluster, {7}, 3, SequentialPlacement{});
        const auto network = benchmark::make_network(cluster.topology(), 1, 1);
        size_t attempt = 0;
        auto result = measure(options, cluster, network, DirectStrategy(rs), [&](benchmark::Trial &trial) {
            ++attempt;
            trial.fail_host_of({7, 0});
            for (size_t i = 0; i < attempt; ++i)
                trial.repair();
            EXPECT_FALSE(trial.availability.available(cluster.locate({7, 0})));
            if (attempt == 1)
            {
                trial.availability.restore_machine(cluster.locate({7, 0}));
                trial.repair(); // No automatic target. Discard this attempt.
                FAIL() << "Expected a retry";
            }
            if (attempt == 3)
            {
                trial.fail_host_of({7, 1});
                trial.repair(ExtentId{7}, ShardId{0});
                FAIL() << "Insufficient helpers must end the trial";
            }
        });
        EXPECT_EQ(result.skipped(), 1u);
        EXPECT_EQ(result.success.cross_rack_bytes.mean, 256);
        EXPECT_EQ(result.failure.cross_rack_bytes.mean, 384);
        EXPECT_EQ(network.cross_rack_bytes(), 0);
        EXPECT_DOUBLE_EQ(result.success.cross_rack_gbps.mean, 0.002048 / result.success.simulated.mean);
        EXPECT_NE(output.str().find("Cross-rack success traffic: n=1, mean=0.25 KiB"), std::string::npos);
        EXPECT_EQ(output.str().find("Cross-rack failure"), std::string::npos);
        EXPECT_EQ(output.str().find("Simulated failure latency"), std::string::npos);
        std::ostringstream detailed;
        benchmark::print_summary(result, false, detailed, true);
        EXPECT_NE(detailed.str().find("Simulated failure latency: n=1"), std::string::npos);
        EXPECT_NE(detailed.str().find("Cross-rack failure traffic: n=1, mean=0.375 KiB"), std::string::npos);
        EXPECT_EQ(output.str().find("throughput"), std::string::npos);
        EXPECT_EQ(detailed.str().find("throughput"), std::string::npos);
    }

    TEST_F(DecodeMeasurement, HealthyReadDecodeAndAutomaticRepairShareOneClock)
    {
        auto cluster = benchmark::make_cluster(2, 1);
        place_extent(cluster, {0}, 2, SequentialPlacement{});
        cluster.set_disk({0, 0}, {0.001L});
        auto network = benchmark::make_network(cluster.topology(), 1, 2);
        sim_time::Duration total{};
        auto result = measure(options, cluster, network, DirectStrategy(code), [&](benchmark::Trial &trial) {
            auto &scheduler = trial.repair_state().scheduler;
            trial.repair(ShardId{0});
            EXPECT_EQ(scheduler.now(), sim_time::TimePoint{} + std::chrono::microseconds(64));
            trial.fail_host_of({0, 0});
            trial.decode();
            trial.repair();
            total = scheduler.now() - sim_time::TimePoint{};
            EXPECT_EQ(trial.operation_count(), 3u);
            EXPECT_EQ(total, trial.simulated_latency());
        });
        EXPECT_DOUBLE_EQ(result.success.simulated.mean, Milliseconds(total).count());
        EXPECT_EQ(result.success.cross_rack_bytes.mean, 0);
    }

    TEST_F(DecodeMeasurement, PairedStrategiesReplayFailuresAndAutomaticTargets)
    {
        options.repetitions = 4;
        options.failure_counts = FailureCount{.machines = 1};
        options.racks = 3;
        options.nodes_per_rack = 1;
        ReedSolomonCode rs(2, 1, 1);
        std::vector<ShardAddress> targets;
        auto callback = [&](benchmark::Trial &trial) {
            trial.repair();
            targets.push_back(trial.unavailable_data_shards().front());
        };
        const auto direct = measure("Direct", options, DirectStrategy(rs), callback);
        const auto first = targets;
        targets.clear();
        const auto hedged = measure("Hedged", options, HedgedReadStrategy(rs, 1), callback);
        EXPECT_EQ(targets, first);
        EXPECT_EQ(direct.attempts, hedged.attempts);
        EXPECT_EQ(direct.success.simulated.count, 4u);
        EXPECT_EQ(hedged.success.simulated.count, 4u);
    }

    TEST_F(DecodeMeasurement, NoSurvivingHostEndsTheTrialWithoutRetrying)
    {
        auto result = measure(options, DirectStrategy(code), [](benchmark::Trial &trial) {
            trial.fail_host_of(ShardId{0});
            trial.fail_host_of(ShardId{1});
            trial.repair();
            FAIL() << "No host was available";
        });
        EXPECT_EQ(result.attempts, 1u);
        EXPECT_EQ(result.failure.simulated.count, 1u);
        EXPECT_EQ(result.failure.cross_rack_bytes.mean, 0);
    }

    TEST_F(DecodeMeasurement, RepairWithoutStrategyIsAnExperimentError)
    {
        EXPECT_THROW(measure(options, code, [](benchmark::Trial &trial) {
            trial.repair();
        }), std::logic_error);
    }

    TEST_F(DecodeMeasurement, UnexpectedStrategyErrorsPropagate)
    {
        struct BrokenStrategy : RepairStrategy
        {
            const ErasureCode &source;
            explicit BrokenStrategy(const ErasureCode &code) : source(code) {}
            const ErasureCode &code() const override { return source; }
            decode_status repair(const RepairSession &) const override
            {
                // The message alone must never classify a simulator fault.
                throw std::runtime_error("Shard repair failed");
            }
        };
        EXPECT_THROW(measure(options, BrokenStrategy(code), [](benchmark::Trial &trial) {
            trial.fail_host_of(ShardId{0});
            trial.repair();
        }), std::runtime_error);
        EXPECT_TRUE(output.str().empty());
    }

    TEST_F(DecodeMeasurement, FailureIncludesEarlierOperationsAndEndsTheCallback)
    {
        options.wall_clock = true;
        options.repetitions = 2;
        int callbacks = 0;
        auto result = measure(options, code, [&](benchmark::Trial &trial) {
            trial.decode(ShardId{0});
            if (++callbacks == 1) return;
            trial.fail_host_of({0, 1});
            trial.decode(ShardId{0});
            FAIL() << "Callback continued after a failed decode";
        });
        EXPECT_EQ(result.attempts, 2u);
        EXPECT_EQ(result.skipped(), 0u);
        EXPECT_EQ(result.success_rate(), 0.5);
        EXPECT_EQ(result.success.simulated.count, 1u);
        EXPECT_EQ(result.failure.simulated.mean, result.failure.wall_clock.mean);
        EXPECT_NE(output.str().find("Wall-clock failure: n=1"), std::string::npos);
    }

    TEST_F(DecodeMeasurement, DiscardsEmptyAndPartialAttempts)
    {
        int attempts = 0;
        auto result = measure(options, code, [&](benchmark::Trial &trial) {
            if (++attempts == 1) return;
            trial.decode(ShardId{0});
            if (attempts == 2) trial.decode();
        });
        EXPECT_EQ(result.attempts, 3u);
        EXPECT_EQ(result.skipped(), 2u);
        EXPECT_EQ(result.success.simulated.count, 1u);
    }

    TEST_F(DecodeMeasurement, BoundsRetriesWithoutPrintingPartialResults)
    {
        int attempts = 0;
        EXPECT_THROW(measure(options, code, [&](benchmark::Trial &trial) {
            ++attempts;
            trial.decode();
        }), std::runtime_error);
        EXPECT_EQ(attempts, 1000);
        EXPECT_TRUE(output.str().empty());
    }

    TEST_F(DecodeMeasurement, UsesTheSpecifiedExtentAndPropagatesErrors)
    {
        auto cluster = benchmark::make_cluster(1, 2);
        place_extent(cluster, {7}, 2, SequentialPlacement{});
        place_extent(cluster, {9}, 2, RoundRobinPlacement{});
        auto result = measure(options, cluster, code, [](benchmark::Trial &trial) {
            trial.decode(ExtentId{7}, ShardId{0});
            trial.decode(ShardAddress{9, 0});
        });
        EXPECT_EQ(result.success.simulated.count, 1u);
        EXPECT_THROW(measure(options, cluster, code, [](benchmark::Trial &trial) {
            trial.decode(ShardAddress{8, 0});
        }), std::out_of_range);
    }

    TEST_F(DecodeMeasurement, IncorrectBytesAbortInsteadOfCountingAsRecoveryFailure)
    {
        struct CorruptCode : ReplicaCode
        {
            CorruptCode() : ErasureCode(1, 1), ReplicaCode(1, 2) {}
            decode_status decode(ShardId target, std::span<const shard> data,
                                 std::span<const shard> parity, std::span<std::byte> out) const override
            {
                const auto status = ReplicaCode::decode(target, data, parity, out);
                out.front() ^= std::byte{1};
                return status;
            }
        } corrupt;
        EXPECT_THROW(measure(options, corrupt, [](benchmark::Trial &trial) {
            trial.decode(ShardId{0});
        }), std::runtime_error);
        EXPECT_TRUE(output.str().empty());
    }

    Options parse(std::initializer_list<const char *> args)
    {
        return benchmark::parse_options(static_cast<int>(args.size()), args.begin());
    }

    TEST(ExperimentOptions, FrameworkDefaults)
    {
        auto options = parse({"example"});
        EXPECT_EQ(options.thread_count, 1);
        EXPECT_EQ(options.repetitions, 1000u);
        EXPECT_EQ(options.seed, 42u);
        EXPECT_EQ(options.extent_size, size_t{BENCHMARK_DATA_SHARDS} * benchmark::shard_bytes);
        EXPECT_FALSE(options.wall_clock);
        EXPECT_TRUE(finish_parameters(options.args));
    }

    TEST(ExperimentOptions, ParsesFrameworkFlagsBeforeCallingExperiment)
    {
        const char *args[]{"example", "--threads", "2", "--repetitions", "3", "--wall-clock",
                           "--extent-size", "4096", "--seed", "0"};
        auto experiment = [](Options &options)
        {
            EXPECT_EQ(options.thread_count, 2);
            EXPECT_EQ(omp_get_max_threads(), 2);
            EXPECT_EQ(omp_get_dynamic(), 0);
            EXPECT_EQ(options.repetitions, 3u);
            EXPECT_EQ(options.extent_size, 4096u);
            EXPECT_EQ(options.seed, 0u);
            EXPECT_TRUE(options.wall_clock);
        };
        int previous = omp_get_max_threads();
        EXPECT_EQ(benchmark::run(std::size(args), args, experiment), EXIT_SUCCESS);
        omp_set_num_threads(previous);
    }

    TEST(ExperimentOptions, ReadsTypedValuesAndDefaults)
    {
        auto options = parse({"example", "--offset", "-128", "--count", "255", "--load", "0.25",
                              "--name", "two words", "--verbose", "--verify", "false"});
        EXPECT_EQ(get<int8_t>(options.args, "offset"), -128);
        EXPECT_EQ(get<uint8_t>(options.args, "count", 1), 255);
        EXPECT_EQ(get(options.args, "load", 0.5), 0.25);
        EXPECT_EQ(get(options.args, "name", "default"), "two words");
        EXPECT_TRUE(get(options.args, "verbose", false));
        EXPECT_FALSE(get(options.args, "verify", true));
        EXPECT_EQ(get(options.args, "missing", 7), 7);
        EXPECT_EQ(get(options.args, "label", "default"), std::string("default"));
        EXPECT_TRUE(finish_parameters(options.args));
        EXPECT_TRUE(finish_parameters(options.args));
        EXPECT_THROW(get(options.args, "late", 0), std::logic_error);
    }

    TEST(ExperimentOptions, RejectsMalformedAndRepeatedFlags)
    {
        for (auto flag : {"--threads", "--extent-size", "--repetitions"})
        {
            EXPECT_THROW(parse({"example", flag, "0"}), std::invalid_argument);
            EXPECT_THROW(parse({"example", flag}), std::invalid_argument);
        }
        EXPECT_THROW(parse({"example", "--threads", "65536"}), std::invalid_argument);
        EXPECT_THROW(parse({"example", "--seed", "-1"}), std::invalid_argument);
        EXPECT_THROW(parse({"example", "--wall-clock", "maybe"}), std::invalid_argument);
        EXPECT_THROW(parse({"example", "--x", "1", "--x", "2"}), std::invalid_argument);
        EXPECT_THROW(parse({"example", "x"}), std::invalid_argument);
        EXPECT_THROW(parse({"example", "--"}), std::invalid_argument);
        auto options = parse({"example"});
        EXPECT_THROW(get(options.args, "seed", 0), std::invalid_argument);
        EXPECT_THROW(get<int>(options.args, "required"), std::invalid_argument);
    }

    TEST(ExperimentOptions, RejectsInvalidExperimentValues)
    {
        for (auto value : {"-129", "128", "1x", ""})
        {
            auto args = parse({"example", "--n", value}).args;
            EXPECT_THROW(get<int8_t>(args, "n"), std::invalid_argument);
        }
        for (auto value : {"-1", "256"})
        {
            auto args = parse({"example", "--n", value}).args;
            EXPECT_THROW(get<uint8_t>(args, "n"), std::invalid_argument);
        }
        for (auto value : {"nan", "inf", "1e999"})
        {
            auto args = parse({"example", "--n", value}).args;
            EXPECT_THROW(get<double>(args, "n"), std::invalid_argument);
        }
        auto args = parse({"example", "--n", "--wall-clock"}).args;
        EXPECT_THROW(get<int>(args, "n"), std::invalid_argument);
    }

    TEST(ExperimentRunner, HelpListsRequiredAndOptionalParametersWithoutMeasuring)
    {
        std::ostringstream out, errors;
        const char *args[]{"example", "--help"};
        auto experiment = [](Options &options)
        {
            get<int>(options.args, "count", std::nullopt, "Machine count");
            get(options.args, "label", "demo");
            ReplicaCode code(1, 2);
            measure(options, code, [](benchmark::Trial &) { FAIL() << "Unexpected measurement"; });
        };
        EXPECT_EQ(benchmark::run(std::size(args), args, experiment, out, errors), EXIT_SUCCESS);
        EXPECT_TRUE(errors.str().empty());
        for (auto text : {"--threads", "--count", "Machine count", "[required]", "--label", "demo"})
            EXPECT_NE(out.str().find(text), std::string::npos);
    }

    TEST(ExperimentRunner, UnknownArgumentsStopBeforeResults)
    {
        std::ostringstream out, errors;
        const char *args[]{"example", "--count", "2", "--typo"};
        auto experiment = [&](Options &options)
        {
            get<int>(options.args, "count");
            ReplicaCode code(1, 2);
            measure(options, code, [&](benchmark::Trial &) { out << "result"; });
        };
        EXPECT_EQ(benchmark::run(std::size(args), args, experiment, out, errors), EXIT_FAILURE);
        EXPECT_TRUE(out.str().empty());
        EXPECT_NE(errors.str().find("--typo"), std::string::npos);
    }
}
