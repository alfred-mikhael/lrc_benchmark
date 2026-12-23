#pragma once

#ifndef BENCHMARK_DATA_SHARDS
#define BENCHMARK_DATA_SHARDS 12
#endif
#ifndef BENCHMARK_SHARD_BYTES
#define BENCHMARK_SHARD_BYTES (1024 * 1024)
#endif
#ifndef BENCHMARK_SEED
#define BENCHMARK_SEED 42
#endif
#ifndef BENCHMARK_CAUCHY_STRIPS
#define BENCHMARK_CAUCHY_STRIPS 8
#endif

#include "src/codes/erasure_code.h"
#include "src/shard_placement.h"
#include "src/availability.h"
#include "src/cluster.h"
#include "src/encoded_extent.h"
#include "src/network_conditions/fluid_network_model.h"
#include <algorithm>
#include <chrono>
#include <charconv>
#include <cstdint>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <type_traits>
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
    static_assert(shard_bytes > 0);
    static_assert(BENCHMARK_CAUCHY_STRIPS > 0 && BENCHMARK_CAUCHY_STRIPS <= 255);

    enum class DiskSpeed { off, slow, med, fast };

    struct DiskPreset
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
    inline constexpr DiskPreset disk_profiles[] = {
        {"off", 0, 0}, {"slow", 0.270L, 2.0357L},
        {"med", 0.560L, 1.1065L}, {"fast", 14.0L, 2.2604L}};

    inline DiskSpeed parse_disk_speed(std::string_view name)
    {
        for (size_t i = 0; i < std::size(disk_profiles); ++i)
            if (disk_profiles[i].name == name)
                return static_cast<DiskSpeed>(i);
        throw std::invalid_argument("--disk-read expects off, slow, med or fast");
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

    struct Arguments
    {
        std::map<std::string, std::optional<std::string>> remaining;
        std::set<std::string> declared;
        std::ostringstream usage;
        bool closed = false;
        bool help = false;
    };

    inline void validate_argument_name(const std::string &name)
    {
        if (name.empty() || name.front() == '-' ||
            name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_")
                != std::string::npos)
            throw std::invalid_argument("Invalid parameter name '--" + name + "'");
    }

    inline void collect_arguments(Arguments &args, int argc, const char *const *argv)
    {
        for (int i = 1; i < argc; ++i)
        {
            std::string flag = argv[i];
            if (!flag.starts_with("--"))
                throw std::invalid_argument("Expected --name, got '" + flag + "'");
            auto name = flag.substr(2);
            validate_argument_name(name);
            auto [entry, inserted] = args.remaining.try_emplace(name);
            if (!inserted)
                throw std::invalid_argument("Duplicate argument " + flag);
            if (i + 1 < argc && !std::string_view(argv[i + 1]).starts_with("--"))
                entry->second = argv[++i];
        }
    }

    template <typename T>
    inline T convert_argument(const std::optional<std::string> &value)
    {
        if constexpr (std::is_same_v<T, bool>)
        {
            if (!value || *value == "true" || *value == "1") return true;
            if (*value == "false" || *value == "0") return false;
            throw std::invalid_argument("Expected true, false, 1 or 0");
        }
        else
        {
            if (!value) throw std::invalid_argument("Missing value");
            if constexpr (std::is_same_v<T, std::string>)
                return *value;
            else
            {
                T number = parse_number<T>(*value);
                if constexpr (std::is_floating_point_v<T>)
                    if (!std::isfinite(number)) throw std::invalid_argument("Expected a finite number");
                return number;
            }
        }
    }

    template <typename T>
    inline void describe_argument(Arguments &args, const std::string &name, const std::optional<T> &fallback, std::string_view description)
    {
        args.usage << "  --" << name << "  " << description;
        if (!fallback) args.usage << " [required]";
        else if constexpr (std::is_integral_v<T> && !std::is_same_v<T, bool>)
            args.usage << " [default: " << +*fallback << "]";
        else args.usage << " [default: " << std::boolalpha << *fallback << "]";
        args.usage << '\n';
    }

    template <typename T>
    inline T read_argument(Arguments &args, const std::string &name, std::optional<T> fallback, std::string_view description)
    {
        if (args.closed) throw std::logic_error("Declare parameters before the first measurement");
        validate_argument_name(name);
        if (!args.declared.insert(name).second)
            throw std::invalid_argument("Reserved or repeated parameter --" + name);
        if (args.help) describe_argument(args, name, fallback, description);
        auto argument = args.remaining.extract(name);
        if (argument.empty())
        {
            if (fallback) return *fallback;
            if (args.help) return T{};
            throw std::invalid_argument("Missing required parameter --" + name);
        }
        try
        {
            return convert_argument<T>(argument.mapped());
        }
        catch (const std::invalid_argument &error)
        {
            throw std::invalid_argument("--" + name + ": " + error.what());
        }
    }

    // Declare each option once before measuring. Omit the default to require
    // a value, e.g. get<int>(args, "count"). Pass std::nullopt to add a
    // description to a required option. A bare boolean flag means true.
    // During --help, missing required values are value-initialized so
    // declarations can run. Delay setup that depends on them until after
    // checking finish_parameters(args).
    template <typename T>
    inline T get(Arguments &args, std::string name, T fallback, std::string_view description = {})
    {
        return read_argument<T>(args, name, fallback, description);
    }

    template <typename T>
    inline T get(Arguments &args, std::string name, std::nullopt_t = std::nullopt, std::string_view description = {})
    {
        return read_argument<T>(args, name, std::nullopt, description);
    }

    inline std::string get(Arguments &args, std::string name, const char *fallback, std::string_view description = {})
    {
        return read_argument<std::string>(args, name, fallback, description);
    }

    // Call before any trial setup. Repeated measurements reuse this check.
    // Help mode collects declarations but must never run a measurement.
    inline bool finish_parameters(Arguments &args)
    {
        if (!args.remaining.empty())
            throw std::invalid_argument("Unknown argument --" + args.remaining.begin()->first);
        args.closed = true;
        return !args.help;
    }

    inline Arguments parse_arguments(int argc, const char *const *argv)
    {
        Arguments args;
        collect_arguments(args, argc, argv);
        args.help = args.remaining.contains("help");
        args.usage << "Usage: " << (argc ? argv[0] : "experiment") << " [options]\nFramework options:\n";
        args.help = get(args, "help", false, "Show this help");
        return args;
    }

    template <typename T>
    inline T get_positive(Arguments &args, const std::string &name, T fallback, std::string_view description = {})
    {
        T value = get(args, name, fallback, description);
        if (value <= 0) throw std::invalid_argument("--" + name + " must be positive");
        return value;
    }

    inline double percentile(const std::vector<double> &sorted, double fraction)
    {
        const double index = fraction * (sorted.size() - 1);
        const auto lower = static_cast<size_t>(index);
        const auto upper = std::min(lower + 1, sorted.size() - 1);
        return sorted[lower] + (sorted[upper] - sorted[lower]) * (index - lower);
    }

    struct ConfidenceInterval
    {
        double lower;
        double upper;
    };

    struct SampleStatistics
    {
        size_t count;
        double mean;
        double median;
        double variance;
        double p90;
        double p95;
        double p99;
        double minimum;
        double maximum;
        // Approximate 95% intervals assume independent observations.
        std::optional<ConfidenceInterval> mean_ci95, p90_ci95, p99_ci95;
    };

    inline constexpr double z95 = 1.96;

    inline std::optional<ConfidenceInterval> percentile_ci95(const std::vector<double> &sorted, double p)
    {
        const double rank = sorted.size() * p;
        const double margin = z95 * std::sqrt(rank * (1 - p));
        // Round one-based ranks outward. An unobserved tail cannot supply a bound.
        const double lower = std::floor(rank - margin);
        const double upper = std::ceil(rank + margin);
        if (lower < 1 || upper > sorted.size()) return std::nullopt;
        return ConfidenceInterval{sorted[size_t(lower) - 1], sorted[size_t(upper) - 1]};
    }

    inline SampleStatistics compute_statistics(std::span<const double> timings)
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
        std::optional<ConfidenceInterval> mean_ci95;
        if (samples.size() > 1)
        {
            // The stored variance uses n, so correct for the sample variance here.
            const double margin = z95 * std::sqrt(variance / (samples.size() - 1));
            mean_ci95 = ConfidenceInterval{mean - margin, mean + margin};
        }
        return {samples.size(), mean, percentile(samples, 0.5), variance,
                percentile(samples, 0.9), percentile(samples, 0.95), percentile(samples, 0.99),
                samples.front(), samples.back(), mean_ci95,
                percentile_ci95(samples, 0.9), percentile_ci95(samples, 0.99)};
    }

    inline void print_distribution(std::string_view label, const SampleStatistics &stats,
                                   std::string_view unit, std::ostream &out)
    {
        out << label << ": n=" << stats.count;
        if (!stats.count)
        {
            out << " (no samples)\n";
            return;
        }
        out << ", mean=" << stats.mean << ' ' << unit << ", median=" << stats.median << ' ' << unit
            << ", variance=" << stats.variance << ' ' << unit << "^2, p90=" << stats.p90 << ' ' << unit
            << ", p95=" << stats.p95 << ' ' << unit << ", p99=" << stats.p99 << ' ' << unit
            << ", min=" << stats.minimum << ' ' << unit << ", max=" << stats.maximum << ' ' << unit << '\n';
    }

    inline SampleStatistics summarize(std::span<const double> samples)
    {
        return samples.empty() ? SampleStatistics{} : compute_statistics(samples);
    }

    struct OutcomeStatistics
    {
        SampleStatistics simulated{};
        SampleStatistics wall_clock{};
        SampleStatistics cross_rack_bytes{};
        SampleStatistics cross_rack_gbps{};
    };

    struct MeasurementStatistics
    {
        std::string label;
        std::string configuration;
        uint64_t seed = 0;
        size_t attempts = 0;
        OutcomeStatistics success;
        OutcomeStatistics failure;

        size_t measured() const { return success.simulated.count + failure.simulated.count; }
        size_t skipped() const { return attempts - measured(); }
        double success_rate() const
        {
            return measured() ? static_cast<double>(success.simulated.count) / measured() : 0;
        }
    };

    inline SampleStatistics in_kibibytes(SampleStatistics bytes)
    {
        constexpr double bytes_per_kib = 1024;
        bytes.mean /= bytes_per_kib;
        bytes.median /= bytes_per_kib;
        bytes.variance /= bytes_per_kib * bytes_per_kib;
        bytes.p90 /= bytes_per_kib;
        bytes.p95 /= bytes_per_kib;
        bytes.p99 /= bytes_per_kib;
        bytes.minimum /= bytes_per_kib;
        bytes.maximum /= bytes_per_kib;
        for (auto interval : {&bytes.mean_ci95, &bytes.p90_ci95, &bytes.p99_ci95})
            if (*interval)
            {
                (*interval)->lower /= bytes_per_kib;
                (*interval)->upper /= bytes_per_kib;
            }
        return bytes;
    }

    inline void print_summary(const MeasurementStatistics &stats, bool wall_clock, std::ostream &out,
                              bool failure_metrics = false)
    {
        if (!stats.label.empty()) out << stats.label << '\n';
        out << stats.configuration << '\n'
            << "Attempts=" << stats.attempts << ", skipped=" << stats.skipped()
            << ", measured=" << stats.measured() << ", successes=" << stats.success.simulated.count
            << ", failures=" << stats.failure.simulated.count
            << ", success rate=" << 100 * stats.success_rate() << "%\n\n";
        auto report = [&](std::string_view label, const SampleStatistics &samples, std::string_view unit) {
            print_distribution(label, samples, unit, out);
            if (!samples.count) return;
            auto interval = [&](const std::optional<ConfidenceInterval> &ci) {
                if (ci) out << '[' << ci->lower << ", " << ci->upper << ']';
                else out << "N/A";
            };
            out << "  Approximate 95% CI (" << unit << "): mean=";
            interval(samples.mean_ci95);
            out << ", p90=";
            interval(samples.p90_ci95);
            out << ", p99=";
            interval(samples.p99_ci95);
            out << '\n';
        };
        report("Simulated success latency", stats.success.simulated, "ms");
        if (failure_metrics)
            report("Simulated failure latency", stats.failure.simulated, "ms");

        out << '\n';
        report("Cross-rack success traffic", in_kibibytes(stats.success.cross_rack_bytes), "KiB");
        report("Cross-rack success bandwidth", stats.success.cross_rack_gbps, "Gbps");
        if (failure_metrics)
        {
            report("Cross-rack failure traffic", in_kibibytes(stats.failure.cross_rack_bytes), "KiB");
            report("Cross-rack failure bandwidth", stats.failure.cross_rack_gbps, "Gbps");
        }
        if (wall_clock)
        {
            out << '\n';
            report("Wall-clock success", stats.success.wall_clock, "ms");
            report("Wall-clock failure", stats.failure.wall_clock, "ms");
        }
    }

    inline size_t shard_count(const ErasureCode &code)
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

    // Placement is chosen separately, after the experiment's code is known.
    inline Cluster make_cluster(ClusterTopology topology, DiskSpeed speed = DiskSpeed::off)
    {
        const auto index = static_cast<size_t>(speed);
        if (index >= std::size(disk_profiles)) throw std::invalid_argument("Unknown disk speed");
        const auto &disk = disk_profiles[index];
        return Cluster(std::move(topology), {disk.mean, disk.variance()});
    }

    inline Cluster make_cluster(size_t racks, size_t nodes_per_rack, DiskSpeed speed = DiskSpeed::off)
    {
        if (nodes_per_rack && racks > std::numeric_limits<size_t>::max() / nodes_per_rack)
            throw std::overflow_error("Machine count overflows size_t");
        return make_cluster(make_topology(racks * nodes_per_rack, nodes_per_rack), speed);
    }

    // The supplied layout must outlive this network and all copies of it.
    inline FluidNetworkModel make_network(const ClusterTopology &layout, long double machine_kb_per_us,
                                          long double rack_kb_per_us)
    {
        return FluidNetworkModel(layout, {rack_kb_per_us, rack_kb_per_us},
                                 {machine_kb_per_us, machine_kb_per_us});
    }
    FluidNetworkModel make_network(const ClusterTopology &&, long double, long double) = delete;

    // Index streams by trial and retry instead of advancing shared generators.
    // Data and placement use the extent ID in place of the trial index.
    enum class Stream : uint32_t { data, placement, outages, target, background, selection, disk };

    inline uint64_t stream_seed(uint64_t seed, Stream stream, uint64_t index, uint64_t retry = 0)
    {
        std::seed_seq sequence{uint32_t(seed), uint32_t(seed >> 32), uint32_t(stream),
                               uint32_t(index), uint32_t(index >> 32), uint32_t(retry), uint32_t(retry >> 32)};
        uint32_t words[2];
        sequence.generate(words, words + 2);
        return (uint64_t{words[0]} << 32) | words[1];
    }

    // Validate every placement before allocating data. The map also gives
    // target selection a stable order independent of shard insertion order.
    inline std::map<ExtentId, EncodedExtent> encode_extents(const Cluster &cluster, const ErasureCode &code,
                                                           size_t bytes, uint64_t seed)
    {
        const size_t expected = shard_count(code);
        std::map<ExtentId, size_t> counts;
        for (const auto &[address, location] : cluster.get_shard_locations())
        {
            if (address.shard_id.id >= expected)
                throw std::invalid_argument("Placed shard does not belong to this code");
            ++counts[address.extent_id];
        }
        if (counts.empty()) throw std::invalid_argument("Place at least one extent before measuring");
        for (const auto &[extent, count] : counts)
            if (count != expected) throw std::invalid_argument("Incomplete extent placement");

        std::map<ExtentId, EncodedExtent> extents;
        for (const auto &[extent, count] : counts)
        {
            std::mt19937_64 data(stream_seed(seed, Stream::data, extent.id));
            extents.try_emplace(extent, code, bytes, [&](std::span<std::byte> buffer) {
                for (auto &byte : buffer) byte = static_cast<std::byte>(data() & 255);
            });
        }
        return extents;
    }

    inline void verify_output(std::span<const std::byte> actual, std::span<const std::byte> expected)
    {
        if (!std::equal(actual.begin(), actual.end(), expected.begin(), expected.end()))
            throw std::runtime_error("Reconstructed bytes do not match original data");
    }
}
