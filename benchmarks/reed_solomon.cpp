#include "utils.h"
#include "src/codes/reed_solomon/reed_solomon.h"
#include <omp.h>

namespace
{
    using namespace benchmark;
    constexpr size_t data_count = BENCHMARK_DATA_SHARDS;
    constexpr size_t parity_count = BENCHMARK_PARITY_SHARDS;
    static_assert(data_count > 0 && data_count <= 255);
    static_assert(parity_count > 0 && parity_count <= 255 && data_count + parity_count <= 256);

    std::vector<std::vector<std::byte>> make_shards(const ErasureCode &code)
    {
        std::vector<std::vector<std::byte>> buffers(
            data_count + parity_count, std::vector<std::byte>(shard_bytes));
        std::mt19937_64 generator(BENCHMARK_SEED);
        std::vector<std::span<const std::byte>> data;
        std::vector<std::span<std::byte>> parity;
        for (size_t id = 0; id < data_count; ++id)
        {
            for (auto &value : buffers[id])
                value = static_cast<std::byte>(generator() & 255);
            data.emplace_back(buffers[id]);
        }
        for (size_t id = data_count; id < buffers.size(); ++id)
            parity.emplace_back(buffers[id]);
        code.encode(data, parity);
        return buffers;
    }

    struct Helpers
    {
        std::vector<shard> data;
        std::vector<shard> parity;
    };

    Helpers select_helpers(const StorageConditions &conditions,
                           const std::vector<std::vector<std::byte>> &buffers)
    {
        Helpers helpers;
        for (size_t id = 0; id < buffers.size(); ++id)
        {
            if (conditions.get_machine_status(conditions.get_shard_location({0, id})))
            {
                auto &destination = id < data_count ? helpers.data : helpers.parity;
                destination.push_back({id, buffers[id]});
            }
        }
        return helpers;
    }

    void measure_decode(const ErasureCode &code, const Helpers &helpers, size_t target,
                        std::span<const std::byte> expected, Measurements &measurements)
    {
        std::vector<std::byte> output(shard_bytes); // Exclude output allocation/zeroing.
        const auto start = Clock::now();
        const auto status = code.decode(target, helpers.data, helpers.parity, output);
        const double duration = elapsed_ms(start);
        const bool recoverable = helpers.data.size() + helpers.parity.size() >= data_count;
        if ((status == decode_status::success) != recoverable)
            throw std::runtime_error("Reed-Solomon decoding status contradicts available helper count");
        if (status == decode_status::failure)
        {
            measurements.failure.push_back(duration);
            return;
        }
        measurements.success.push_back(duration);
        verify_output(output, expected);
    }

    void run_benchmark(uint16_t thread_count)
    {
        ReedSolomonCode code(data_count, parity_count, thread_count);
        const auto buffers = make_shards(code);
        auto conditions = make_conditions(buffers.size());
        const double p = failure_probability(buffers.size());
        std::mt19937_64 target_generator(BENCHMARK_SEED);
        Measurements measurements;
        for (size_t trial = 0; trial < BENCHMARK_REPETITIONS; ++trial)
        {
            const size_t target = choose_offline_target(
                conditions, data_count, p, target_generator, measurements.time_steps);
            const auto helpers = select_helpers(conditions, buffers);
            measure_decode(code, helpers, target, buffers[target], measurements);
        }
        std::cout << "Decoding only: includes validation, helper selection inside decode, and scratch allocation;"
                     " excludes delivery, encoding, output zeroing, and verification.\n";
        print_summary("Reed-Solomon decoding", code, measurements);
    }
}

int main(int argc, char **argv)
{
    try
    {
        const auto options = benchmark::parse_options(argc, argv, false);
        omp_set_dynamic(0);
        omp_set_num_threads(options.thread_count);
        std::cout << "Threads: " << options.thread_count << '\n';
        run_benchmark(options.thread_count);
        return EXIT_SUCCESS;
    }
    catch (const std::exception &error)
    {
        std::cerr << "Benchmark failed: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
