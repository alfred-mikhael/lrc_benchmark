#pragma once

#ifndef BENCHMARK_REPETITIONS
#define BENCHMARK_REPETITIONS 5000
#endif
#ifndef BENCHMARK_DATA_SHARDS
#define BENCHMARK_DATA_SHARDS 12
#endif
#ifndef BENCHMARK_PARITY_SHARDS
#define BENCHMARK_PARITY_SHARDS 4
#endif
#ifndef BENCHMARK_SHARD_BYTES
#define BENCHMARK_SHARD_BYTES (1024 * 1024)
#endif
#ifndef BENCHMARK_SEED
#define BENCHMARK_SEED 42
#endif
#ifndef BENCHMARK_NODES_PER_RACK
#define BENCHMARK_NODES_PER_RACK 4
#endif
#ifndef BENCHMARK_RACK_FAILURE_PROBABILITY
#define BENCHMARK_RACK_FAILURE_PROBABILITY 0.0
#endif
#ifndef BENCHMARK_MACHINE_SPEED
#define BENCHMARK_MACHINE_SPEED 1.0
#endif
#ifndef BENCHMARK_RACK_SPEED
#define BENCHMARK_RACK_SPEED 2.0
#endif
#ifndef BENCHMARK_BACKGROUND_MIN
#define BENCHMARK_BACKGROUND_MIN 0.0
#endif
#ifndef BENCHMARK_BACKGROUND_MAX
#define BENCHMARK_BACKGROUND_MAX 0.5
#endif
#ifndef BENCHMARK_AVAILABILITY_SEED
#define BENCHMARK_AVAILABILITY_SEED BENCHMARK_SEED
#endif
#ifndef BENCHMARK_BACKGROUND_SEED
#define BENCHMARK_BACKGROUND_SEED (BENCHMARK_SEED + 1ULL)
#endif
#ifndef BENCHMARK_SELECTION_SEED
#define BENCHMARK_SELECTION_SEED (BENCHMARK_SEED + 2ULL)
#endif
#ifndef BENCHMARK_TARGET_SEED
#define BENCHMARK_TARGET_SEED (BENCHMARK_SEED + 3ULL)
#endif
#ifndef BENCHMARK_DATA_SEED
#define BENCHMARK_DATA_SEED (BENCHMARK_SEED + 4ULL)
#endif
#ifndef BENCHMARK_DISK_SEED
#define BENCHMARK_DISK_SEED (BENCHMARK_SEED + 5ULL)
#endif
#ifndef BENCHMARK_CAUCHY_STRIPS
#define BENCHMARK_CAUCHY_STRIPS 8
#endif

#include "src/codes/erasure_code.h"
#include "src/codes/lrc/replica_code.h"
#include "src/codes/reed_solomon/reed_solomon.h"
#include "src/codes/reed_solomon/cauchy_rs.h"
#include "src/codes/lrc/azure_lrc.h"
#include "src/shard_placement.h"
#include "src/storage_conditions.h"
#include "src/network_conditions/fluid_network_model.h"
#include "src/network_conditions/background_load.h"
#include <algorithm>
#include <chrono>
#include <charconv>
#include <cstdint>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace benchmark
{
    using Clock = std::chrono::steady_clock;
    inline constexpr size_t shard_bytes = BENCHMARK_SHARD_BYTES;
    static_assert(BENCHMARK_REPETITIONS > 0 && shard_bytes > 0);
    static_assert(BENCHMARK_NODES_PER_RACK > 0);
    static_assert(BENCHMARK_CAUCHY_STRIPS > 0 && BENCHMARK_CAUCHY_STRIPS <= 255);

    struct DiskProfile
    {
        std::string_view name;
        long double mean; // Decimal kB/us. See readme.md for drive specifications.

        long double coefficient_of_variation; // Throughput standard deviation / mean.

        constexpr long double variance() const
        {
            const auto stddev = mean * coefficient_of_variation;
            return stddev * stddev;
        }
    };

    // Fit the 1 MiB read p90 and p99 targets in readme.md at fixed mean throughput.
    inline constexpr DiskProfile disk_profiles[] = {
        {"off", 0, 0}, {"slow", 0.270L, 2.0357L},
        {"med", 0.560L, 1.1065L}, {"fast", 14.0L, 2.2604L}};

    inline DiskProfile parse_disk_profile(std::string_view name)
    {
        for (auto profile : disk_profiles)
            if (profile.name == name)
                return profile;
        throw std::invalid_argument("--disk-read expects off, slow, med or fast");
    }

    struct Options
    {
        uint16_t thread_count = 1;
        size_t data_count = BENCHMARK_DATA_SHARDS;
        size_t parity_count = BENCHMARK_PARITY_SHARDS;
        size_t extent_size = size_t{BENCHMARK_DATA_SHARDS} * shard_bytes;
        std::string_view code = "rs";
        std::string_view strategy;
        std::optional<size_t> extra_reads;
        size_t repetitions = BENCHMARK_REPETITIONS;
        size_t nodes_per_rack = BENCHMARK_NODES_PER_RACK;
        double machine_speed = BENCHMARK_MACHINE_SPEED;
        double rack_speed = BENCHMARK_RACK_SPEED;
        double background_min = BENCHMARK_BACKGROUND_MIN;
        double background_max = BENCHMARK_BACKGROUND_MAX;
        double rack_failure = BENCHMARK_RACK_FAILURE_PROBABILITY;
#ifdef BENCHMARK_FAILURE_PROBABILITY
        double node_failure = BENCHMARK_FAILURE_PROBABILITY;
#else
        double node_failure = -1; // Resolved from the final shard count during parsing.
#endif
        uint64_t availability_seed = BENCHMARK_AVAILABILITY_SEED;
        uint64_t background_seed = BENCHMARK_BACKGROUND_SEED;
        uint64_t selection_seed = BENCHMARK_SELECTION_SEED;
        uint64_t target_seed = BENCHMARK_TARGET_SEED;
        uint64_t data_seed = BENCHMARK_DATA_SEED;
        uint64_t disk_seed = BENCHMARK_DISK_SEED;
        DiskProfile disk = disk_profiles[0];
    };

    inline size_t parse_positive_integer(std::string_view value)
    {
        size_t result = 0;
        const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), result);
        if (error != std::errc{} || end != value.data() + value.size() || result == 0)
            throw std::invalid_argument("Option values must be positive integers representable as size_t");
        return result;
    }

    template <typename T>
    inline T parse_number(std::string_view value)
    {
        T result{};
        const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), result);
        if (error != std::errc{} || end != value.data() + value.size())
            throw std::invalid_argument("Invalid numeric option");
        return result;
    }

    inline void parse_simulation_option(Options &options, std::string_view flag, std::string_view value)
    {
        for (const auto &[name, field] : std::initializer_list<std::pair<std::string_view, double *>>{
                 {"--machine-speed", &options.machine_speed}, {"--rack-speed", &options.rack_speed}, {"--background-min", &options.background_min}, {"--background-max", &options.background_max}, {"--node-failure", &options.node_failure}, {"--rack-failure", &options.rack_failure}})
            if (flag == name)
            {
                *field = parse_number<double>(value);
                if (flag == "--node-failure" && (*field < 0 || *field > 1))
                    throw std::invalid_argument("Node failure probability must be in [0, 1]");
                return;
            }
        for (const auto &[name, field] : std::initializer_list<std::pair<std::string_view, uint64_t *>>{
                 {"--availability-seed", &options.availability_seed}, {"--background-seed", &options.background_seed}, {"--selection-seed", &options.selection_seed}, {"--target-seed", &options.target_seed}, {"--data-seed", &options.data_seed}, {"--disk-seed", &options.disk_seed}})
            if (flag == name)
            {
                *field = parse_number<uint64_t>(value);
                return;
            }
        if (flag == "--disk-read")
            options.disk = parse_disk_profile(value);
        else if (flag == "--repetitions")
            options.repetitions = parse_positive_integer(value);
        else if (flag == "--nodes-per-rack")
            options.nodes_per_rack = parse_positive_integer(value);
        else
            throw std::invalid_argument("Unknown benchmark option");
    }

    inline void validate_simulation_options(Options &options)
    {
        for (double speed : {options.machine_speed, options.rack_speed})
            if (!std::isfinite(speed) || speed <= 0)
                throw std::invalid_argument("Link speeds must be finite and positive (kb/us)");
        BackgroundLoad check(options.background_min, options.background_max, options.background_seed);
        if (options.node_failure == -1)
            options.node_failure = 2.0 / (options.data_count + options.parity_count);
        for (double probability : {options.node_failure, options.rack_failure})
            if (!std::isfinite(probability) || probability < 0 || probability > 1)
                throw std::invalid_argument("Failure probabilities must be in [0, 1]");
        if (options.node_failure == 0 && options.rack_failure == 0)
            throw std::invalid_argument("At least one failure probability must be positive");
    }

    inline Options parse_options(int argc, char **argv, bool allow_code_selection)
    {
        const char *usage = allow_code_selection
                                ? "Usage: main [-n threads] [-d data] [-p parity] [-e extent_bytes] [rs|cauchy|replica|azure] [--strategy direct|hedged|local|rack-aggregation] [--extra-reads N] [--disk-read off|slow|med|fast] [--disk-seed N] [simulation options; see readme.md]"
                                : "Usage: reed_solomon [-n threads] [-d data] [-p parity] [-e extent_bytes] [--cauchy]";
        Options options;
        bool code_selected = false;
        bool data_selected = false, extent_selected = false;
        for (int i = 1; i < argc; ++i)
        {
            const std::string_view argument = argv[i];
            if (argument == "-n" || argument == "-d" || argument == "-p" || argument == "-e")
            {
                if (++i == argc)
                    throw std::invalid_argument(usage);
                const size_t value = parse_positive_integer(argv[i]);
                if (argument == "-n")
                {
                    if (value > std::numeric_limits<uint16_t>::max())
                        throw std::invalid_argument("Thread count must be an integer from 1 to 65535");
                    options.thread_count = static_cast<uint16_t>(value);
                }
                else if (argument == "-d")
                {
                    options.data_count = value;
                    data_selected = true;
                }
                else if (argument == "-p")
                    options.parity_count = value;
                else
                {
                    options.extent_size = value;
                    extent_selected = true;
                }
            }
            else if (!allow_code_selection && argument == "--cauchy")
                options.code = "cauchy";
            else if (allow_code_selection && !code_selected && (argument == "rs" || argument == "cauchy" || argument == "replica" || argument == "azure"))
            {
                options.code = argument;
                code_selected = true;
            }
            else if (allow_code_selection && argument == "--strategy" && i + 1 < argc)
                options.strategy = argv[++i];
            else if (allow_code_selection && argument == "--extra-reads" && i + 1 < argc)
                options.extra_reads = parse_number<size_t>(argv[++i]);
            else if (!allow_code_selection && (argument == "--disk-read" || argument == "--disk-seed"))
                throw std::invalid_argument("Disk options require the end-to-end benchmark");
            else if (argument.starts_with("--") && i + 1 < argc)
                parse_simulation_option(options, argument, argv[++i]);
            else
                throw std::invalid_argument(usage);
        }
        if (allow_code_selection && options.strategy.empty())
        {
            if (options.code == "replica")
                options.strategy = "direct";
            else if (options.code == "azure")
                options.strategy = "local";
            else
                options.strategy = "rack-aggregation";
        }
        if (options.extra_reads && options.strategy != "hedged")
            throw std::invalid_argument("--extra-reads requires --strategy hedged");
        if (options.code == "replica")
        {
            if (data_selected && options.data_count != 1)
                throw std::invalid_argument("Replication requires exactly one data shard");
            options.data_count = 1;
        }
        if (options.data_count == 0 || options.data_count > 255 ||
            options.parity_count == 0 || options.parity_count > 255 ||
            options.data_count + options.parity_count > 256)
            throw std::invalid_argument("Shard counts must be in 1..255 with data + parity <= 256");
        if (!extent_selected)
        {
            if (shard_bytes > std::numeric_limits<size_t>::max() / options.data_count)
                throw std::invalid_argument("Default extent size overflows size_t");
            options.extent_size = options.data_count * shard_bytes;
        }
        validate_simulation_options(options);
        return options;
    }

    inline std::unique_ptr<ErasureCode> make_code(const Options &options)
    {
        if (options.code == "replica")
            return std::make_unique<ReplicaCode>(options.thread_count, options.parity_count + 1);
        if (options.code == "cauchy")
            return std::make_unique<CauchyReedSolomonCode>(options.data_count, options.parity_count,
                                                           8, BENCHMARK_CAUCHY_STRIPS, options.thread_count);
        if (options.code == "azure")
            return std::make_unique<AzureLRC>(options.thread_count);
        return std::make_unique<ReedSolomonCode>(options.data_count, options.parity_count, options.thread_count);
    }

    inline size_t padded_shard_bytes(size_t extent_size, layout_info const &layout)
    {
        if (layout.num_data_shards == 0 || layout.pad_to == 0)
            throw std::invalid_argument("Invalid shard layout");
        const size_t bytes = extent_size / layout.num_data_shards + (extent_size % layout.num_data_shards != 0);
        const size_t units = bytes / layout.pad_to + (bytes % layout.pad_to != 0);
        if (units > std::numeric_limits<size_t>::max() / layout.pad_to)
            throw std::overflow_error("Padded shard size overflows size_t");
        return units * layout.pad_to;
    }

    inline double elapsed_ms(Clock::time_point start)
    {
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    }

    inline double percentile(const std::vector<double> &sorted, double fraction)
    {
        const double index = fraction * (sorted.size() - 1);
        const auto lower = static_cast<size_t>(index);
        const auto upper = std::min(lower + 1, sorted.size() - 1);
        return sorted[lower] + (sorted[upper] - sorted[lower]) * (index - lower);
    }

    struct TimingStatistics
    {
        size_t count;
        double mean;
        double median;
        double variance;
        double p90;
        double p99;
    };

    inline TimingStatistics compute_statistics(std::span<const double> timings)
    {
        if (timings.empty())
            throw std::invalid_argument("Cannot compute timing statistics without samples");
        std::vector<double> samples(timings.begin(), timings.end());
        std::sort(samples.begin(), samples.end());
        const double mean = std::accumulate(samples.begin(), samples.end(), 0.0) / samples.size();
        double variance = 0.0;
        for (double value : samples)
            variance += (value - mean) * (value - mean);
        variance /= samples.size();
        return {samples.size(), mean, percentile(samples, 0.5), variance,
                percentile(samples, 0.9), percentile(samples, 0.99)};
    }

    inline void print_statistics(std::string_view label, std::span<const double> samples,
                                 std::ostream &out = std::cout)
    {
        out << label << ": n=" << samples.size();
        if (samples.empty())
        {
            out << " (no samples)\n";
            return;
        }
        const auto stats = compute_statistics(samples);
        out << ", mean=" << stats.mean << " ms, median=" << stats.median
            << " ms, variance=" << stats.variance << " ms^2, p90=" << stats.p90
            << " ms, p99=" << stats.p99 << " ms\n";
    }

    inline size_t machine_count(const ErasureCode &code)
    {
        const auto layout = code.get_layout_info();
        return layout.num_data_shards + layout.num_parity_shards;
    }

    inline ClusterTopology make_topology(size_t machines, size_t nodes_per_rack)
    {
        if (machines == 0 || nodes_per_rack == 0)
            throw std::invalid_argument("Machine count and nodes per rack must be positive");
        ClusterTopology topology;
        for (size_t id = 0; id < machines; ++id)
        {
            if (id % nodes_per_rack == 0)
                topology.add_rack({id / nodes_per_rack});
            topology.add_machine({id / nodes_per_rack, id % nodes_per_rack});
        }
        return topology;
    }

    inline StorageConditions make_conditions(const ClusterTopology &topology,
                                             uint64_t availability_seed = BENCHMARK_AVAILABILITY_SEED,
                                             DiskProfile disk = disk_profiles[0],
                                             uint64_t disk_seed = BENCHMARK_DISK_SEED)
    {
        StorageConditions conditions(topology, {}, availability_seed, disk_seed,
                                     {true, disk.mean, disk.variance()});
        size_t machines = 0;
        for (const auto &[id, nodes] : topology.racks())
            machines += nodes.size();
        place_extent(conditions, ExtentId{0}, machines, RoundRobinPlacement{});
        return conditions;
    }

    inline FluidNetworkModel make_network(const ClusterTopology &topology, const Options &options)
    {
        return FluidNetworkModel(topology, {options.rack_speed, options.rack_speed},
                                 {options.machine_speed, options.machine_speed});
    }

    // Returned models borrow the layout, so it must survive the factory call.
    StorageConditions make_conditions(const ClusterTopology &&, uint64_t = BENCHMARK_AVAILABILITY_SEED,
                                      DiskProfile = disk_profiles[0], uint64_t = BENCHMARK_DISK_SEED) = delete;
    FluidNetworkModel make_network(const ClusterTopology &&, const Options &) = delete;

    inline ShardId choose_offline_target(StorageConditions &conditions,
                                         size_t data_count, double p,
                                         std::mt19937_64 &generator, size_t &time_steps,
                                         double rack_failure_probability = BENCHMARK_RACK_FAILURE_PROBABILITY)
    {
        for (size_t attempt = 0; attempt < 10000; ++attempt)
        {
            conditions.advance_availability(p, rack_failure_probability);
            ++time_steps;
            std::vector<ShardId> candidates;
            for (size_t id = 0; id < data_count; ++id)
                if (!conditions.get_machine_status(conditions.get_shard_location({0, id})))
                    candidates.push_back(ShardId{id});
            if (!candidates.empty())
                return candidates[std::uniform_int_distribution<size_t>(0, candidates.size() - 1)(generator)];
        }
        throw std::runtime_error("No offline data machine after 10000 availability steps");
    }

    inline void verify_output(std::span<const std::byte> actual, std::span<const std::byte> expected)
    {
        if (!std::equal(actual.begin(), actual.end(), expected.begin(), expected.end()))
            throw std::runtime_error("Reconstructed bytes do not match original data");
    }

    struct Measurements
    {
        std::vector<double> success;
        std::vector<double> failure;
        size_t time_steps = 0;

        explicit Measurements(size_t repetitions = BENCHMARK_REPETITIONS)
        {
            success.reserve(repetitions);
            failure.reserve(repetitions);
        }
    };

    inline void print_summary(std::string_view label, const ErasureCode &code, const Measurements &measurements,
                              const Options &options)
    {
        const auto layout = code.get_layout_info();
        std::cout << std::defaultfloat << std::setprecision(std::numeric_limits<double>::max_digits10)
                  << label << ": " << layout.num_data_shards << " data + " << layout.num_parity_shards
                  << " parity, " << padded_shard_bytes(options.extent_size, layout) << " bytes/shard, one machine/shard\n"
                  << "Extent size=" << options.extent_size << " bytes (before padding and parity)\n"
                  << "Repetitions=" << options.repetitions << ", nodes/rack=" << options.nodes_per_rack
                  << ", node failure probability=" << options.node_failure << ", rack failure probability=" << options.rack_failure
                  << ", availability steps=" << measurements.time_steps << '\n'
                  << "Seeds: data=" << options.data_seed << ", availability=" << options.availability_seed
                  << ", target=" << options.target_seed << ", selection=" << options.selection_seed
                  << ", background=" << options.background_seed << '\n'
                  << "Population variance; linearly interpolated percentiles.\n";
        std::cout << std::fixed << std::setprecision(6);
        print_statistics("Success", measurements.success);
        print_statistics("Failure", measurements.failure);
    }

    inline void print_disk_configuration(const Options &options, std::ostream &out = std::cout)
    {
        out << std::defaultfloat << std::setprecision(8)
            << "Disk read: " << options.disk.name << ", mean=" << options.disk.mean
            << " kB/us, variance=" << options.disk.variance() << " (kB/us)^2, seed=" << options.disk_seed << '\n';
    }

    inline void print_network_configuration(const Options &options, std::ostream &out = std::cout)
    {
        out << std::defaultfloat << std::setprecision(std::numeric_limits<double>::max_digits10)
            << "Network: machine=" << options.machine_speed << " kb/us, rack=" << options.rack_speed
            << " kb/us in each direction; background blocked fraction=uniform["
            << options.background_min << ", " << options.background_max << "]\n"
            << "Background load stays fixed during each trial. Local transfers are immediate.\n";
    }
}
