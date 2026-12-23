#pragma once

#include "utils.h"
#include "src/machine_selection.h"
#include "src/repair_session.h"
#include "src/network_conditions/background_load.h"
#include "src/repair/strategies/repair_strategy.h"
#include <fstream>
#include <functional>
#include <locale>
#include <memory>
#include <omp.h>
#include <utility>

namespace benchmark
{
    struct Options
    {
        Arguments args;
        uint16_t thread_count = 1;
        size_t repetitions = 1000;
        uint64_t seed = BENCHMARK_SEED;
        size_t extent_size = size_t{BENCHMARK_DATA_SHARDS} * shard_bytes;
        bool wall_clock = false;
        bool failure_metrics = false;

        // Defaults for clusters and networks built by the framework.
        size_t racks = 4;
        size_t nodes_per_rack = 4;
        DiskSpeed disk_speed = DiskSpeed::off;
        long double machine_speed = 1; // Link speeds in kilobits per microsecond.
        long double rack_speed = 2;
        std::function<Placement(const Cluster &, ExtentId, size_t)> placement;

        FailureCount failure_counts{};
        FailureProbability failure_probabilities{};
        double background_min = 0;
        double background_max = 0;
        std::function<std::unique_ptr<MachineSelectionPolicy>(uint64_t)> selection =
            [](uint64_t seed) { return std::make_unique<UniformMachineSelection>(seed); };
    };

    // Use options.placement = random_placement(options) for seeded shuffling.
    // Explicit placements can use a different permutation for each extent.
    inline RandomPlacement random_placement(const Options &options, ExtentId extent = {0})
    {
        return RandomPlacement{stream_seed(options.seed, Stream::placement, extent.id)};
    }

    inline Cluster make_cluster(const Options &options, const ErasureCode &code)
    {
        if (!options.placement) throw std::invalid_argument("Missing placement policy");
        auto cluster = make_cluster(options.racks, options.nodes_per_rack, options.disk_speed);
        place_extent(cluster, ExtentId{0}, shard_count(code), options.placement);
        return cluster;
    }

    namespace detail
    {
        // Borrow the caller's configuration and own the encoded data for all attempts.
        struct TrialContext
        {
            const Options &options;
            const Cluster &cluster;
            const ErasureCode &code;
            const std::map<ExtentId, EncodedExtent> extents;

            TrialContext(const Options &, const Cluster &, const ErasureCode &&) = delete;
            TrialContext(const Options &options, const Cluster &cluster, const ErasureCode &code)
                : options(options), cluster(cluster), code(code),
                  extents(encode_extents(cluster, code, options.extent_size, options.seed)) {}
        };

        // Construct the entire repair environment together, only for repair trials.
        struct RepairState
        {
            const RepairStrategy &strategy;
            DeliveryScheduler scheduler;
            const long double initial_cross_rack_bytes;
            std::mt19937_64 disk_rng;

            RepairState(const FluidNetworkModel &, const RepairStrategy &&, const Options &, size_t, size_t) = delete;
            RepairState(const FluidNetworkModel &baseline, const RepairStrategy &strategy,
                        const Options &options, size_t index, size_t retry)
                : strategy(strategy),
                  initial_cross_rack_bytes(baseline.cross_rack_bytes()),
                  disk_rng(stream_seed(options.seed, Stream::disk, index, retry)),
                  policy(options.selection(stream_seed(options.seed, Stream::selection, index, retry)))
            {
                if (!policy) throw std::invalid_argument("Machine selection factory returned null");
                BackgroundLoad load(options.background_min, options.background_max,
                                    stream_seed(options.seed, Stream::background, index, retry));
                auto network = baseline;
                network.sample_background_load(load);
                scheduler.start(std::move(network));
            }

            MachineSelectionPolicy &selection() { return *policy; }

        private:
            std::unique_ptr<MachineSelectionPolicy> policy;
        };

        // Unwind the callback immediately, without catching user or simulator errors.
        struct RetryTrial {};
        struct FailedOperation {};
    }

    // One independent attempt. Manual failures affect only this attempt and
    // are applied on top of the outages sampled before the callback starts.
    class Trial
    {
        std::mt19937_64 targets;
        std::optional<detail::RepairState> repair_state_;
        size_t operations = 0;
        sim_time::Duration simulated_total{};
        sim_time::Duration wall_total{};

        void record_operation(sim_time::Duration simulated, sim_time::Duration wall, decode_status status)
        {
            ++operations;
            simulated_total += simulated;
            wall_total += wall;
            if (status == decode_status::failure) throw detail::FailedOperation{};
        }

    public:
        const Cluster &cluster;
        const ErasureCode &code;
        const std::map<ExtentId, EncodedExtent> &extents;
        Availability availability;

        Trial(const detail::TrialContext &&, size_t, size_t = 0) = delete;
        Trial(const detail::TrialContext &context, size_t index, size_t retry = 0)
            : targets(stream_seed(context.options.seed, Stream::target, index, retry)),
              cluster(context.cluster), code(context.code), extents(context.extents),
              availability(cluster.topology())
        {
            const auto &options = context.options;
            std::mt19937_64 outages(stream_seed(options.seed, Stream::outages, index, retry));
            const auto counts = options.failure_counts;
            const auto probabilities = options.failure_probabilities;
            if (counts.machines || counts.racks) availability.sample_failures(counts, outages);
            if (probabilities.machine || probabilities.rack) availability.sample_failures(probabilities, outages);
        }

        Trial(const detail::TrialContext &, const FluidNetworkModel &, const RepairStrategy &&,
              size_t, size_t = 0) = delete;
        Trial(const detail::TrialContext &&, const FluidNetworkModel &, const RepairStrategy &,
              size_t, size_t = 0) = delete;
        Trial(const detail::TrialContext &context, const FluidNetworkModel &network,
              const RepairStrategy &strategy, size_t index, size_t retry = 0)
            : Trial(context, index, retry)
        {
            if (&network.topology() != &cluster.topology())
                throw std::invalid_argument("Network must use the supplied cluster's topology");
            if (&strategy.code() != &code)
                throw std::invalid_argument("Strategy must use the code that encoded the extents");
            if (!context.options.selection) throw std::invalid_argument("Missing machine selection policy");
            repair_state_.emplace(network, strategy, context.options, index, retry);
        }

        // Decode-only trials have no network, disk generator or selection policy.
        detail::RepairState &repair_state()
        {
            if (!repair_state_) throw std::logic_error("Repair requires a network and strategy");
            return *repair_state_;
        }

        void fail_host_of(ShardAddress target)
        {
            availability.fail_machine(cluster.locate(target));
        }

        void fail_host_of(ShardId id) { fail_host_of(ShardAddress{0, id}); }

        size_t operation_count() const { return operations; }
        sim_time::Duration simulated_latency() const { return simulated_total; }
        sim_time::Duration wall_clock_latency() const { return wall_total; }
        long double cross_rack_bytes() const
        {
            if (!repair_state_) return 0;
            return repair_state_->scheduler.cross_rack_bytes() - repair_state_->initial_cross_rack_bytes;
        }

        // An explicit healthy target is read locally. A successful reconstruction
        // does not change availability or placement for subsequent operations.
        void repair(ShardAddress target)
        {
            auto &state = repair_state();
            const auto &extent = extents.at(target.extent_id);
            const auto expected = extent.shard(target.shard_id);
            const auto before = state.scheduler.now();
            const auto start = Clock::now();
            const auto result = read_shard(state, extent, target);
            const auto wall = Clock::now() - start;
            const auto simulated = state.scheduler.now() - before;
            record_operation(simulated, wall, result ? decode_status::success : decode_status::failure);
            verify_output({result.get(), extent.shard_size()}, {expected.get(), extent.shard_size()});
        }

        void repair(ShardId id) { repair(ShardAddress{0, id}); }
        void repair(ExtentId extent, ShardId id) { repair(ShardAddress{extent, id}); }

        void repair()
        {
            repair_state(); // Reject decode-only trials before attempting target selection.
            repair(automatic_target());
        }

        // Decode from available helpers in the target extent. Even a healthy
        // explicit target is excluded from its own reconstruction.
        void decode(ShardAddress target)
        {
            const auto &extent = extents.at(target.extent_id);
            const auto expected = extent.shard(target.shard_id);
            const auto bytes = extent.shard_size();
            std::vector<shard> data, parity;
            for (size_t i = 0; i < extent.num_shards(); ++i)
            {
                const ShardId id{i};
                if (id == target.shard_id || !availability.available(cluster.locate({target.extent_id, id})))
                    continue;
                auto &helpers = i < code.num_data_shards() ? data : parity;
                helpers.push_back({id, extent.shard(id), bytes});
            }
            std::vector<std::byte> output(bytes);
            const auto start = Clock::now();
            const auto status = code.decode(target.shard_id, data, parity, output);
            const auto duration = Clock::now() - start;
            if (repair_state_)
            {
                // Shared reads finish all pending work before returning. Advance
                // the idle clock so later reads start after this decode.
                auto &scheduler = repair_state_->scheduler;
                if (scheduler.network_wait_until(sim_time::after(scheduler.now(), duration)))
                    throw std::logic_error("Unexpected pending repair during decode");
            }
            record_operation(duration, duration, status);
            verify_output(output, {expected.get(), bytes});
        }

        void decode(ShardId id) { decode(ShardAddress{0, id}); }
        void decode(ExtentId extent, ShardId id) { decode(ShardAddress{extent, id}); }

        void decode() { decode(automatic_target()); }

        // Recompute after manual changes. Each data shard is a separate
        // candidate, including those sharing a machine or a rack.
        std::vector<ShardAddress> unavailable_data_shards() const
        {
            std::vector<ShardAddress> missing;
            for (const auto &[extent, data] : extents)
                for (ShardId id : code.get_data_shards())
                {
                    ShardAddress address{extent, id};
                    if (!availability.available(cluster.locate(address))) missing.push_back(address);
                }
            return missing;
        }

        // Explicit targets may be healthy or parity shards. An empty automatic
        // selection tells the trial loop to resample, without changing outages.
        std::optional<ShardAddress> select_target(std::optional<ShardAddress> target = std::nullopt)
        {
            if (target)
            {
                cluster.locate(*target);
                return target;
            }
            const auto missing = unavailable_data_shards();
            if (missing.empty()) return std::nullopt;
            std::uniform_int_distribution<size_t> pick(0, missing.size() - 1);
            return missing[pick(targets)];
        }

    private:
        std::shared_ptr<const std::byte[]> read_shard(detail::RepairState &state,
                                                     const EncodedExtent &extent, ShardAddress target)
        {
            try
            {
                RepairSession session(extent, target.extent_id, target.shard_id, cluster, availability,
                                      state.scheduler, state.selection(), state.disk_rng);
                return session.read(state.strategy);
            }
            catch (const RepairSession::RecoveryFailure &)
            {
                return {};
            }
        }

        ShardAddress automatic_target()
        {
            const auto target = select_target();
            if (!target) throw detail::RetryTrial{};
            return *target;
        }
    };

    namespace detail
    {
        enum class NetworkSource { none, options, custom };

        inline std::string_view disk_name(const Cluster &cluster)
        {
            const auto &racks = cluster.topology().racks();
            const auto disk = cluster.disk(cluster.get_shard_locations().begin()->second);
            for (const auto &[rack, nodes] : racks)
                for (auto node : nodes)
                {
                    const auto profile = cluster.disk({rack, node});
                    if (profile.mean != disk.mean || profile.variance != disk.variance) return "mixed";
                }
            for (const auto &preset : disk_profiles)
                if (disk.mean == preset.mean && disk.variance == preset.variance()) return preset.name;
            return "custom";
        }

        inline std::string describe_configuration(const TrialContext &context, NetworkSource network)
        {
            const auto &options = context.options;
            const auto &racks = context.cluster.topology().racks();
            size_t machines = 0;
            for (const auto &[rack, nodes] : racks) machines += nodes.size();

            std::ostringstream out;
            out << "Run: repetitions=" << options.repetitions << ", threads=" << options.thread_count
                << ", seed=" << options.seed
                << "\nNetwork: racks=" << racks.size() << ", machines=" << machines;
            if (network == NetworkSource::options)
                out << ", machine=" << options.machine_speed << " kb/us, rack=" << options.rack_speed << " kb/us";
            if (network != NetworkSource::none)
                out << ", background=uniform[" << options.background_min << ", " << options.background_max << ']';
            if (options.failure_counts.racks) out << ", rack failures=" << options.failure_counts.racks;
            if (options.failure_probabilities.rack)
                out << ", rack failure probability=" << options.failure_probabilities.rack;

            out << "\nStorage: " << context.code.num_data_shards() << " data + " << context.code.num_parity_shards()
                << " parity, extents=" << context.extents.size() << ", bytes/extent=" << options.extent_size;
            if (network != NetworkSource::none) out << ", disk=" << disk_name(context.cluster);
            if (options.failure_counts.machines) out << ", node failures=" << options.failure_counts.machines;
            if (options.failure_probabilities.machine)
                out << ", node failure probability=" << options.failure_probabilities.machine;
            return out.str();
        }

        struct OutcomeSamples
        {
            std::vector<double> simulated, wall, bytes, gbps;

            void record(const Trial &trial)
            {
                using Milliseconds = std::chrono::duration<double, std::milli>;
                const double ms = Milliseconds(trial.simulated_latency()).count();
                const auto traffic = trial.cross_rack_bytes();
                simulated.push_back(ms);
                wall.push_back(Milliseconds(trial.wall_clock_latency()).count());
                bytes.push_back(traffic);
                // One sample per trial, including computation and disk time.
                // A zero-duration attempt has no defined throughput.
                if (ms > 0) gbps.push_back(traffic * 8 / (ms * 1'000'000));
            }

            OutcomeStatistics statistics() const
            {
                return {summarize(simulated), summarize(wall), summarize(bytes), summarize(gbps)};
            }
        };

        // A failed operation ends the trial and contributes its time. A retry
        // discards the entire attempt, including any earlier operations.
        template <typename Callback>
        bool run_attempt(Trial &trial, Callback &callback, OutcomeSamples &success, OutcomeSamples &failure)
        {
            try
            {
                callback(trial);
            }
            catch (const RetryTrial &)
            {
                return false;
            }
            catch (const FailedOperation &)
            {
                failure.record(trial);
                return true;
            }
            if (!trial.operation_count()) return false;
            success.record(trial);
            return true;
        }

        template <typename Callback, typename... TrialArgs>
        MeasurementStatistics measure_trials(std::string_view label, const TrialContext &context,
                                             NetworkSource network, Callback &&callback, const TrialArgs &...args)
        {
            constexpr size_t max_attempts = 1000;
            const auto &options = context.options;
            const size_t count = options.repetitions;
            if (!count) throw std::invalid_argument("Repetitions must be positive");
            OutcomeSamples success, failure;
            MeasurementStatistics stats;
            stats.label = label;
            stats.seed = options.seed;
            stats.configuration = describe_configuration(context, network);
            for (size_t index = 0; index < count; ++index)
            {
                for (size_t retry = 0; ; ++retry)
                {
                    if (retry == max_attempts)
                        throw std::runtime_error("No measurement after " + std::to_string(max_attempts)
                            + " attempts for trial " + std::to_string(index + 1)
                            + " (total attempts=" + std::to_string(stats.attempts)
                            + ", skipped=" + std::to_string(stats.attempts - index)
                            + "). Check outages and whether the callback runs an operation.");
                    Trial trial(context, args..., index, retry);
                    ++stats.attempts;
                    if (run_attempt(trial, callback, success, failure)) break;
                }
            }
            stats.success = success.statistics();
            stats.failure = failure.statistics();
            return stats;
        }
    }

    // measure() returns statistics silently. Use the reporting flags in options
    // to print a result to standard output or a caller-provided stream.
    inline void print_summary(const Options &options, const MeasurementStatistics &stats,
                              std::ostream &out = std::cout)
    {
        print_summary(stats, options.wall_clock, out, options.failure_metrics);
    }

    namespace detail
    {
        inline std::string csv_text(std::string_view text)
        {
            std::string field = "\"";
            for (char ch : text)
            {
                if (ch == '"') field += '"';
                field += ch;
            }
            return field + '"';
        }

        inline void write_csv_outcome(std::ostream &header, std::ostream &row,
                                      std::string_view outcome, const OutcomeStatistics &stats)
        {
            auto distribution = [&](std::string_view metric, const SampleStatistics &samples) {
                for (auto field : {"count", "mean", "median", "variance", "p90", "p95", "p99", "minimum", "maximum"})
                    header << ',' << outcome << '_' << metric << '_' << field;
                row << ',' << samples.count << ',' << samples.mean << ',' << samples.median
                    << ',' << samples.variance << ',' << samples.p90 << ',' << samples.p95
                    << ',' << samples.p99 << ',' << samples.minimum << ',' << samples.maximum;
                auto interval = [&](std::string_view name, const std::optional<ConfidenceInterval> &ci) {
                    for (auto bound : {"lower", "upper"})
                        header << ',' << outcome << '_' << metric << '_' << name << "_ci95_" << bound;
                    if (ci) row << ',' << ci->lower << ',' << ci->upper;
                    else row << ",,";
                };
                interval("mean", samples.mean_ci95);
                interval("p90", samples.p90_ci95);
                interval("p99", samples.p99_ci95);
            };
            distribution("simulated_ms", stats.simulated);
            distribution("wall_clock_ms", stats.wall_clock);
            distribution("cross_rack_bytes", stats.cross_rack_bytes);
            distribution("cross_rack_gbps", stats.cross_rack_gbps);
        }
    }

    // Append one measurement to output.csv, creating the header on first use.
    // All metrics are saved regardless of the console reporting flags.
    // Empty CI fields indicate insufficient samples. Use a new file for older schemas.
    inline void save_statistics(Options &, MeasurementStatistics measurement, std::string output)
    {
        if (!output.ends_with(".csv")) output += ".csv";
        std::ostringstream header, row;
        header << "label,configuration,seed,attempts,skipped,measured,success_rate";
        row.imbue(std::locale::classic());
        row << std::setprecision(std::numeric_limits<double>::max_digits10)
            << detail::csv_text(measurement.label) << ',' << detail::csv_text(measurement.configuration)
            << ',' << measurement.seed << ',' << measurement.attempts << ',' << measurement.skipped()
            << ',' << measurement.measured() << ',' << measurement.success_rate();
        detail::write_csv_outcome(header, row, "success", measurement.success);
        detail::write_csv_outcome(header, row, "failure", measurement.failure);

        std::fstream file(output, std::ios::in | std::ios::app);
        if (!file) throw std::runtime_error("Cannot open " + output);
        if (file.peek() == std::char_traits<char>::eof() && file.eof())
        {
            file.clear();
            file << header.str() << '\n';
        }
        else
        {
            std::string existing;
            std::getline(file, existing);
            if (existing != header.str()) throw std::runtime_error("Unexpected CSV header in " + output);
            file.seekg(-1, std::ios::end);
            const bool needs_newline = file.get() != '\n';
            file.seekp(0, std::ios::end);
            if (needs_newline) file << '\n';
        }
        file << row.str() << '\n';
        file.close();
        if (!file) throw std::runtime_error("Cannot write " + output);
    }

    // With an explicit cluster, the caller places all extents before measuring.
    // Decode from memory using the supplied placement without a network.
    template <typename Callback>
    MeasurementStatistics measure(std::string_view label, Options &options, const Cluster &cluster,
                                  const ErasureCode &code, Callback &&trial)
    {
        if (!finish_parameters(options.args)) return {};
        const detail::TrialContext context{options, cluster, code};
        return detail::measure_trials(label, context, detail::NetworkSource::none, std::forward<Callback>(trial));
    }

    // The network must borrow this cluster's layout. All extents use the
    // strategy's code, including when the callback mixes repair and decode.
    template <typename Callback>
    MeasurementStatistics measure(std::string_view label, Options &options, const Cluster &cluster,
                                  const FluidNetworkModel &network, const RepairStrategy &strategy, Callback &&trial)
    {
        if (!finish_parameters(options.args)) return {};
        const detail::TrialContext context{options, cluster, strategy.code()};
        return detail::measure_trials(label, context, detail::NetworkSource::custom,
                                      std::forward<Callback>(trial), network, strategy);
    }

    // Use the caller's placement with the link speeds configured in Options.
    template <typename Callback>
    MeasurementStatistics measure(std::string_view label, Options &options, const Cluster &cluster,
                                  const RepairStrategy &strategy, Callback &&trial)
    {
        if (!finish_parameters(options.args)) return {};
        const auto network = make_network(cluster.topology(), options.machine_speed, options.rack_speed);
        const detail::TrialContext context{options, cluster, strategy.code()};
        return detail::measure_trials(label, context, detail::NetworkSource::options,
                                      std::forward<Callback>(trial), network, strategy);
    }

    // Short forms use the configured placement policy for extent 0.
    template <typename Callback>
    MeasurementStatistics measure(std::string_view label, Options &options, const ErasureCode &code, Callback &&trial)
    {
        if (!finish_parameters(options.args)) return {};
        const auto cluster = make_cluster(options, code);
        return measure(label, options, cluster, code, std::forward<Callback>(trial));
    }

    template <typename Callback>
    MeasurementStatistics measure(std::string_view label, Options &options, const RepairStrategy &strategy, Callback &&trial)
    {
        if (!finish_parameters(options.args)) return {};
        const auto cluster = make_cluster(options, strategy.code());
        return measure(label, options, cluster, strategy, std::forward<Callback>(trial));
    }

    template <typename... Args>
    auto measure(Options &options, Args &&...args)
    {
        return measure(std::string_view{}, options, std::forward<Args>(args)...);
    }

    inline Options parse_options(int argc, const char *const *argv)
    {
        Options options;
        options.args = parse_arguments(argc, argv);
        auto &args = options.args;
        options.thread_count = get_positive(args, "threads", options.thread_count, "Worker threads");
        options.repetitions = get_positive(args, "repetitions", options.repetitions, "Measured trials");
        options.seed = get(args, "seed", options.seed, "Base random seed");
        options.extent_size = get_positive(args, "extent-size", options.extent_size, "Extent size in bytes");
        options.wall_clock = get(args, "wall-clock", options.wall_clock, "Report wall-clock timings");
        options.failure_metrics = get(args, "failure-metrics", false, "Report failed-trial latency and cross-rack metrics");
        args.usage << "Experiment options:\n";
        return options;
    }

    template <typename Experiment>
    int run(int argc, const char *const *argv, Experiment experiment,
            std::ostream &out = std::cout, std::ostream &errors = std::cerr)
    {
        try
        {
            auto options = parse_options(argc, argv);
            omp_set_dynamic(0);
            omp_set_num_threads(options.thread_count);
            experiment(options);
            if (!finish_parameters(options.args)) out << options.args.usage.str();
            return EXIT_SUCCESS;
        }
        catch (const std::exception &error)
        {
            errors << "Benchmark failed: " << error.what() << '\n';
            return EXIT_FAILURE;
        }
    }
}
