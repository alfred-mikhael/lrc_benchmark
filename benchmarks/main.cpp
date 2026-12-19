#include "utils.h"
#include "src/codes/reed_solomon/utils.h"
#include "src/delivery_scheduler.h"
#include "src/recoverable.h"
#include <omp.h>

namespace
{
    using namespace benchmark;

    void initialize_data(Recoverable &storage, const ErasureCode &code, const Options &options)
    {
        std::mt19937_64 generator(options.data_seed);
        for (size_t offset = 0; offset < options.extent_size; ++offset)
            storage.write(static_cast<std::byte>(generator() & 255), offset);
        storage.set_layout(code.get_layout_info());
        storage.encode(code);
    }

    void measure_repair(Recoverable &storage, const ErasureCode &code,
                        const StorageConditions &conditions, DeliveryScheduler &scheduler,
                        FluidNetworkModel scenario, MachineSelectionPolicy &selection,
                        ShardId target, std::span<const std::byte> expected,
                        Measurements &wall_clock, Measurements &simulated)
    {
        const auto simulated_ms = [&scheduler] {
            return std::chrono::duration<double, std::milli>(scheduler.now().time_since_epoch()).count();
        };
        std::span<const std::byte> result;
        const auto start = Clock::now();
        try
        {
            result = storage.read_shard({0}, target, code, conditions, scheduler, std::move(scenario), selection);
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
        verify_output(result, expected);
    }

    void run_benchmark(const ErasureCode &code, const Options &options)
    {
        Recoverable storage(options.extent_size, options.extent_size);
        const auto layout = make_topology(machine_count(code), options.nodes_per_rack);
        auto conditions = make_conditions(layout, options.availability_seed,
                                          options.disk, options.disk_seed);
        const auto baseline_network = make_network(layout, options);
        BackgroundLoad background(options.background_min, options.background_max, options.background_seed);
        UniformMachineSelection selection(options.selection_seed);
        DeliveryScheduler scheduler;
        initialize_data(storage, code, options);
        std::vector<std::span<const std::byte>> originals;
        {
            // Healthy reads during verification setup must not consume trial disk samples.
            auto setup = conditions;
            for (size_t id = 0; id < code.num_data_shards(); ++id)
                originals.push_back(storage.read_shard({0}, {id}, code, setup, scheduler, baseline_network, selection));
        }

        std::mt19937_64 target_generator(options.target_seed);
        Measurements wall_clock(options.repetitions), simulated(options.repetitions);
        for (size_t trial = 0; trial < options.repetitions; ++trial)
        {
            const auto target = choose_offline_target(conditions, code.num_data_shards(), options.node_failure,
                target_generator, wall_clock.time_steps, options.rack_failure);
            auto scenario = baseline_network;
            scenario.sample_background_load(background);
            measure_repair(storage, code, conditions, scheduler, std::move(scenario), selection,
                           target, originals[target.id], wall_clock, simulated);
        }
        std::cout << "End-to-end repair (" << options.code << "): wall-clock time includes endpoint selection,"
                     " output clearing, event processing, computation, decoding, and scheduler cleanup.\n"
                     "Encoding, failure/background sampling, scenario copying, and verification excluded.\n"
                  << "CRS_REDUNDANCY=" << CRS_REDUNDANCY << ", Cauchy strips=" << BENCHMARK_CAUCHY_STRIPS << '\n';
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
        run_benchmark(*code, options);
        return EXIT_SUCCESS;
    }
    catch (const std::exception &error)
    {
        std::cerr << "Benchmark failed: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
