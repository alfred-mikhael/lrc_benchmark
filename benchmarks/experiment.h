#pragma once

#include "utils.h"
#include "src/machine_selection.h"
#include "src/repair/strategies/repair_strategy.h"
#include <functional>
#include <memory>
#include <omp.h>
#include <utility>
#include <variant>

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

        // Used only when measure builds a single-extent cluster for the caller.
        size_t racks = 4;
        size_t nodes_per_rack = 4;
        DiskSpeed disk_speed = DiskSpeed::off;
        long double machine_speed = 1; // Link speeds in kilobits per microsecond.
        long double rack_speed = 2;
        std::function<Placement(const Cluster &, ExtentId, size_t)> placement;

        std::variant<FailureCount, FailureProbability> failures = FailureCount{};
        double background_min = 0;
        double background_max = 0;
        std::function<std::unique_ptr<MachineSelectionPolicy>(uint64_t)> selection =
            [](uint64_t seed) { return std::make_unique<UniformMachineSelection>(seed); };
    };

    inline Cluster make_cluster(const Options &options, const ErasureCode &code)
    {
        if (!options.placement) throw std::invalid_argument("Missing placement policy");
        auto cluster = make_cluster(options.racks, options.nodes_per_rack, options.disk_speed);
        place_extent(cluster, ExtentId{0}, shard_count(code), options.placement);
        return cluster;
    }

    namespace detail
    {
        // The synchronous trial loop will supply the statistics return type.
        template <typename Callback>
        auto measure_trials(std::string_view label, Options &options, const Cluster &cluster,
                            const FluidNetworkModel *network, const ErasureCode &code,
                            const RepairStrategy *strategy, Callback &&trial);
    }

    // With an explicit cluster, the caller places all extents before measuring.
    // Decode from memory using the supplied placement without a network.
    template <typename Callback>
    auto measure(std::string_view label, Options &options, const Cluster &cluster,
                 const ErasureCode &code, Callback &&trial)
    {
        return detail::measure_trials(label, options, cluster, nullptr, code, nullptr,
                                      std::forward<Callback>(trial));
    }

    // The network must borrow this cluster's layout. All extents use the
    // strategy's code, including when the callback mixes repair and decode.
    template <typename Callback>
    auto measure(std::string_view label, Options &options, const Cluster &cluster,
                 const FluidNetworkModel &network, const RepairStrategy &strategy, Callback &&trial)
    {
        if (&network.topology() != &cluster.topology())
            throw std::invalid_argument("Network must use the supplied cluster's topology");
        if (!options.selection) throw std::invalid_argument("Missing machine selection policy");
        return detail::measure_trials(label, options, cluster, &network, strategy.code(), &strategy,
                                      std::forward<Callback>(trial));
    }

    // Short forms use the configured placement policy for extent 0.
    template <typename Callback>
    auto measure(std::string_view label, Options &options, const ErasureCode &code, Callback &&trial)
    {
        const auto cluster = make_cluster(options, code);
        return measure(label, options, cluster, code, std::forward<Callback>(trial));
    }

    template <typename Callback>
    auto measure(std::string_view label, Options &options, const RepairStrategy &strategy, Callback &&trial)
    {
        const auto cluster = make_cluster(options, strategy.code());
        const auto network = make_network(cluster.topology(), options.machine_speed, options.rack_speed);
        return measure(label, options, cluster, network, strategy, std::forward<Callback>(trial));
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
