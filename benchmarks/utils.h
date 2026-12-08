#pragma once

#ifndef BENCHMARK_REPETITIONS
#define BENCHMARK_REPETITIONS 1000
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
#ifndef BENCHMARK_CONGESTION_MEDIAN_US
#define BENCHMARK_CONGESTION_MEDIAN_US 100.0
#endif
#ifndef BENCHMARK_CONGESTION_SIGMA
#define BENCHMARK_CONGESTION_SIGMA 1.0
#endif

#include "src/codes/erasure_code.h"
#include "src/storage_conditions/lognormal_storage_condition.h"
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
#include <random>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace benchmark
{
    using Clock = std::chrono::steady_clock;
    inline constexpr size_t shard_bytes = BENCHMARK_SHARD_BYTES;
    inline constexpr double congestion_median_us = BENCHMARK_CONGESTION_MEDIAN_US;
    inline constexpr double congestion_sigma = BENCHMARK_CONGESTION_SIGMA;
    static_assert(BENCHMARK_REPETITIONS > 0 && shard_bytes > 0);
    static_assert(BENCHMARK_NODES_PER_RACK > 0);
    static_assert(congestion_median_us > 0.0 && congestion_sigma > 0.0);

    struct Options
    {
        uint16_t thread_count = 1;
        size_t data_count = BENCHMARK_DATA_SHARDS;
        size_t parity_count = BENCHMARK_PARITY_SHARDS;
        size_t extent_size = size_t{BENCHMARK_DATA_SHARDS} * shard_bytes;
        std::string_view code = "rs";
    };

    inline size_t parse_positive_integer(std::string_view value)
    {
        size_t result = 0;
        const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), result);
        if (error != std::errc{} || end != value.data() + value.size() || result == 0)
            throw std::invalid_argument("Option values must be positive integers representable as size_t");
        return result;
    }

    inline Options parse_options(int argc, char **argv, bool allow_code_selection)
    {
        const char *usage = allow_code_selection
                                ? "Usage: main [-n threads] [-d data] [-p parity] [-e extent_bytes] [rs|replica]"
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
            else if (allow_code_selection && !code_selected && (argument == "rs" || argument == "replica"))
            {
                options.code = argument;
                code_selected = true;
            }
            else
                throw std::invalid_argument(usage);
        }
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
        return options;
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

    inline double failure_probability([[maybe_unused]] size_t machines)
    {
#ifdef BENCHMARK_FAILURE_PROBABILITY
        const double p = BENCHMARK_FAILURE_PROBABILITY;
#else
        const double p = 2.0 / machines;
#endif
        if (!std::isfinite(p) || p <= 0.0 || p > 1.0)
            throw std::invalid_argument("Benchmark requires a failure probability in (0, 1]");
        return p;
    }

    inline LognormalStorageCondition make_conditions(size_t machines, size_t nodes_per_rack = BENCHMARK_NODES_PER_RACK)
    {
        // One node per shard; each rack shares its external and internal links.
        // Added congestion has median exp(mu) microseconds and log-space sigma.
        std::vector<rack_info> racks;
        for (size_t id = 0; id < machines; ++id)
        {
            if (id % nodes_per_rack == 0)
                racks.push_back({true, id / nodes_per_rack, 100.0, 1.0, 10.0, {}});
            racks.back().nodes.emplace(MachineId{id % nodes_per_rack}, machine_info{true});
        }
        LognormalStorageCondition conditions(
            std::move(racks), {},
            std::log(congestion_median_us), congestion_sigma, BENCHMARK_SEED);
        for (size_t id = 0; id < machines; ++id)
            conditions.add_shard({0, id}, {id / nodes_per_rack, id % nodes_per_rack});
        return conditions;
    }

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

        Measurements()
        {
            success.reserve(BENCHMARK_REPETITIONS);
            failure.reserve(BENCHMARK_REPETITIONS);
        }
    };

    inline void print_summary(std::string_view label, const ErasureCode &code, const Measurements &measurements,
                              size_t extent_size)
    {
        const auto layout = code.get_layout_info();
        std::cout << std::fixed << std::setprecision(6)
                  << label << ": " << layout.num_data_shards << " data + " << layout.num_parity_shards
                  << " parity, " << padded_shard_bytes(extent_size, layout) << " bytes/shard, one machine/shard\n"
                  << "Extent size=" << extent_size << " bytes (before padding and parity)\n"
                  << "Repetitions=" << BENCHMARK_REPETITIONS << ", seed=" << BENCHMARK_SEED
                  << ", failure probability=" << failure_probability(machine_count(code))
                  << ", availability steps=" << measurements.time_steps << '\n'
                  << "Population variance; linearly interpolated percentiles.\n";
        print_statistics("Success", measurements.success);
        print_statistics("Failure", measurements.failure);
    }
}
