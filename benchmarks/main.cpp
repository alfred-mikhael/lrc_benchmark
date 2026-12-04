#include "utils.h"
#include "src/codes/reed_solomon/reed_solomon.h"
#include "src/codes/lrc/replica_code.h"
#include "src/delivery_scheduler.h"
#include "src/recoverable.h"
#include <omp.h>

namespace
{
    using namespace benchmark;

    std::unique_ptr<ErasureCode> make_code(std::string_view name, uint16_t thread_count)
    {
        if (name == "rs")
        {
            static_assert(BENCHMARK_DATA_SHARDS > 0 && BENCHMARK_DATA_SHARDS <= 255);
            static_assert(BENCHMARK_PARITY_SHARDS > 0 && BENCHMARK_PARITY_SHARDS <= 255);
            static_assert(BENCHMARK_DATA_SHARDS + BENCHMARK_PARITY_SHARDS <= 256);
            return std::make_unique<ReedSolomonCode>(
                BENCHMARK_DATA_SHARDS, BENCHMARK_PARITY_SHARDS, thread_count);
        }
        if (name == "replica")
            return std::make_unique<ReplicaCode>(thread_count, BENCHMARK_PARITY_SHARDS + 1);
        throw std::invalid_argument("Unknown code");
    }

    void initialize_data(Recoverable &storage, const ErasureCode &code)
    {
        std::mt19937_64 generator(BENCHMARK_SEED);
        for (size_t offset = 0; offset < code.num_data_shards() * shard_bytes; ++offset)
            storage.write(static_cast<std::byte>(generator() & 255), offset);
        storage.set_layout(code.get_layout_info());
        storage.encode(code);
    }

    void measure_repair(Recoverable &storage, const ErasureCode &code,
                        StorageConditions &conditions, DeliveryScheduler &scheduler,
                        size_t target, std::span<const std::byte> expected, Measurements &measurements)
    {
        std::span<const std::byte> result;
        const auto start = Clock::now();
        try
        {
            result = storage.read_shard(0, target, code, conditions, scheduler);
        }
        catch (const std::runtime_error &error)
        {
            const double duration = elapsed_ms(start);
            if (std::string_view(error.what()) != "Shard repair failed")
                throw;
            measurements.failure.push_back(duration);
            return;
        }
        measurements.success.push_back(elapsed_ms(start));
        verify_output(result, expected);
    }

    void run_benchmark(const ErasureCode &code, std::string_view name)
    {
        const size_t data_count = code.num_data_shards();
        const double p = failure_probability(machine_count(code));
        Recoverable storage(data_count * shard_bytes, data_count * shard_bytes);
        auto conditions = make_conditions(machine_count(code));
        DeliveryScheduler scheduler; // Exclude worker creation from timing.
        initialize_data(storage, code);
        std::vector<std::span<const std::byte>> originals;
        for (size_t id = 0; id < data_count; ++id)
            originals.push_back(storage.read_shard(0, id, code, conditions, scheduler));

        std::mt19937_64 target_generator(BENCHMARK_SEED);
        Measurements measurements;
        for (size_t trial = 0; trial < BENCHMARK_REPETITIONS; ++trial)
        {
            const size_t target = choose_offline_target(
                conditions, data_count, p, target_generator, measurements.time_steps);
            measure_repair(storage, code, conditions, scheduler, target, originals[target], measurements);
        }
        std::cout << "End-to-end repair (" << name << "), including output clearing, requests, delivery,"
                                                      " decoding, and scheduler cleanup.\n"
                                                      "Storage: baseline latency=100 us, link=1 kB/us. Verification excluded.\n"
                  << "Added lognormal congestion: median=" << congestion_median_us
                  << " us, log-space sigma=" << congestion_sigma << '\n';
        print_summary("End-to-end", code, measurements);
    }
}

int main(int argc, char **argv)
{
    try
    {
        const auto options = benchmark::parse_options(argc, argv, true);
        omp_set_dynamic(0);
        omp_set_num_threads(options.thread_count);
        const auto code = make_code(options.code, options.thread_count);
        std::cout << "Threads: " << options.thread_count << '\n';
        run_benchmark(*code, options.code);
        return EXIT_SUCCESS;
    }
    catch (const std::exception &error)
    {
        std::cerr << "Benchmark failed: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
