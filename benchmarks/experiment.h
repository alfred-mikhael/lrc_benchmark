#pragma once

#include "utils.h"
#include <omp.h>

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
    };

    inline Options parse_options(int argc, const char *const *argv)
    {
        Options options;
        auto &args = options.args;
        args = parse_arguments(argc, argv);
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
