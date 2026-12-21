#include "utils.h"
#include "src/repair/strategies/direct_strategy.h"
#include "src/repair/strategies/hedged_read_strategy.h"
#include "src/repair/strategies/local_strategy.h"
#include "src/repair/strategies/rack_aggregation_strategy.h"
#include "src/delivery_scheduler.h"
#include "src/repair_session.h"
#include <omp.h>

namespace
{
    using namespace benchmark;

    std::unique_ptr<RepairStrategy> make_strategy(const ErasureCode &code, const Options &options)
    {
        if (options.strategy == "direct")
            return std::make_unique<DirectStrategy>(code);
        if (options.strategy == "hedged")
            return std::make_unique<HedgedReadStrategy>(code, options.extra_reads.value_or(1));
        if (options.strategy == "local")
        {
            if (auto lrc = dynamic_cast<const LRC *>(&code))
                return std::make_unique<LocalStrategy>(*lrc);
            throw std::invalid_argument("Local repair requires an LRC");
        }
        if (options.strategy == "rack-aggregation")
        {
            if (auto linear = dynamic_cast<const LinearCode *>(&code))
                return std::make_unique<RackAggregationStrategy>(*linear);
            throw std::invalid_argument("Rack aggregation requires a linear code");
        }
        throw std::invalid_argument("Unknown repair strategy");
    }

    void measure_repair(const EncodedExtent &storage, const RepairStrategy &strategy,
                        const Cluster &cluster, const Availability &availability,
                        FluidNetworkModel scenario, MachineSelectionPolicy &selection,
                        ShardId target, std::mt19937_64 &disk_rng,
                        Measurements &wall_clock, Measurements &simulated)
    {
        DeliveryScheduler scheduler;
        const auto simulated_ms = [&scheduler] {
            return std::chrono::duration<double, std::milli>(scheduler.now().time_since_epoch()).count();
        };
        std::shared_ptr<const std::byte[]> result;
        const auto start = Clock::now();
        try
        {
            RepairSession session(storage, {0}, target, cluster, availability, scheduler,
                                  std::move(scenario), selection, disk_rng);
            result = session.read(strategy);
        }
        catch (const std::runtime_error &error)
        {
            const double duration = elapsed_ms(start);
            const std::string_view reason = error.what();
            if (reason != "Shard repair failed" && reason != "No eligible machine") throw;
            wall_clock.failure.push_back(duration);
            simulated.failure.push_back(simulated_ms());
            return;
        }
        wall_clock.success.push_back(elapsed_ms(start));
        simulated.success.push_back(simulated_ms());
        verify_output({result.get(), storage.shard_size()}, {storage.shard(target).get(), storage.shard_size()});
    }

    void run_benchmark(const ErasureCode &code, const RepairStrategy &strategy, const Options &options)
    {
        std::mt19937_64 generator(options.data_seed);
        EncodedExtent storage(code, options.extent_size, [&](auto bytes) {
            for (auto &byte : bytes) byte = static_cast<std::byte>(generator() & 255);
        });
        const auto cluster = make_cluster(make_topology(storage.num_shards(), options.nodes_per_rack),
                                          storage.num_shards(), options.disk);
        std::mt19937_64 disk_rng(options.disk_seed);
        std::mt19937_64 availability_rng(options.availability_seed);
        const auto baseline_network = make_network(cluster.topology(), options);
        BackgroundLoad background(options.background_min, options.background_max, options.background_seed);
        UniformMachineSelection selection(options.selection_seed);
        std::mt19937_64 target_generator(options.target_seed);
        Measurements wall_clock(options.repetitions), simulated(options.repetitions);
        for (size_t trial = 0; trial < options.repetitions; ++trial)
        {
            const auto [target, availability] = choose_offline_target(cluster, code.num_data_shards(),
                {options.node_failure, options.rack_failure}, availability_rng, target_generator, wall_clock.time_steps);
            auto scenario = baseline_network;
            scenario.sample_background_load(background);
            measure_repair(storage, strategy, cluster, availability, std::move(scenario),
                           selection, target, disk_rng, wall_clock, simulated);
        }
        std::cout << "End-to-end repair (" << options.code << "): wall-clock time includes endpoint selection,"
                     " output allocation and zeroing, event processing, computation, decoding, and scheduler cleanup.\n"
                     "Encoding, failure/background sampling, scenario copying, and verification excluded.\n"
                  << "Strategy=" << options.strategy;
        if (options.strategy == "hedged")
            std::cout << ", extra reads=" << options.extra_reads.value_or(1);
        std::cout << ", Cauchy strips=" << BENCHMARK_CAUCHY_STRIPS << '\n';
        print_network_configuration(options);
        print_disk_configuration(options);
        print_summary("Wall-clock runtime", code, wall_clock, options);
        print_statistics("Simulated success latency", simulated.success);
        print_statistics("Simulated failure latency", simulated.failure);
    }
}

int main(int argc, char **argv)
{
    try
    {
        const auto options = benchmark::parse_options(argc, argv, true);
        omp_set_dynamic(0);
        omp_set_num_threads(options.thread_count);
        const auto code = benchmark::make_code(options);
        std::cout << "Threads: " << options.thread_count << '\n';
        const auto strategy = make_strategy(*code, options);
        run_benchmark(*code, *strategy, options);
        return EXIT_SUCCESS;
    }
    catch (const std::exception &error)
    {
        std::cerr << "Benchmark failed: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
