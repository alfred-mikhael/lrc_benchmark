#include "utils.h"
#include "src/codes/reed_solomon/reed_solomon.h"
#include "src/codes/reed_solomon/cauchy_rs.h"
#include <memory>
#include <omp.h>

namespace
{
    using namespace benchmark;
    std::vector<shard> make_shards(const ErasureCode &code, size_t extent_size, uint64_t seed)
    {
        const size_t data_count = code.num_data_shards();
        const size_t bytes = padded_shard_bytes(extent_size, code.get_layout_info());
        std::vector<shard> buffers;
        buffers.reserve(shard_count(code));
        size_t remaining = extent_size;
        std::mt19937_64 generator(seed);
        std::vector<std::span<const std::byte>> data;
        std::vector<std::span<std::byte>> parity;
        for (size_t id = 0; id < shard_count(code); ++id)
        {
            auto buffer = std::make_shared<std::byte[]>(bytes);
            buffers.push_back({ShardId{id}, buffer, bytes});
            if (id >= data_count)
            {
                parity.emplace_back(buffer.get(), bytes);
                continue;
            }
            const size_t used = std::min(remaining, bytes);
            for (size_t offset = 0; offset < used; ++offset)
                buffer[offset] = static_cast<std::byte>(generator() & 255);
            remaining -= used;
            data.push_back(buffers.back().view());
        }
        code.encode(data, parity);
        return buffers;
    }

    struct Helpers
    {
        std::vector<shard> data;
        std::vector<shard> parity;
    };

    Helpers select_helpers(const StorageConditions &conditions,
                           const std::vector<shard> &buffers, size_t data_count)
    {
        Helpers helpers;
        for (size_t id = 0; id < buffers.size(); ++id)
        {
            if (conditions.get_machine_status(conditions.get_shard_location({0, id})))
            {
                auto &destination = id < data_count ? helpers.data : helpers.parity;
                destination.push_back(buffers[id]);
            }
        }
        return helpers;
    }

    void measure_decode(const ErasureCode &code, const Helpers &helpers, ShardId target,
                        std::span<const std::byte> expected, Measurements &measurements)
    {
        std::vector<std::byte> output(expected.size()); // Exclude output allocation/zeroing.
        const auto start = Clock::now();
        const auto status = code.decode(target, helpers.data, helpers.parity, output);
        const double duration = elapsed_ms(start);
        const bool recoverable = helpers.data.size() + helpers.parity.size() >= code.num_data_shards();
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

    void run_benchmark(const Options &options)
    {
        const auto implementation = make_code(options);
        const auto &code = *implementation;
        const size_t data_count = code.num_data_shards();
        const auto buffers = make_shards(code, options.extent_size, options.data_seed);
        const auto cluster = make_cluster(make_topology(buffers.size(), options.nodes_per_rack), buffers.size());
        StorageConditions conditions(cluster);
        std::mt19937_64 availability_rng(options.availability_seed);
        std::mt19937_64 target_generator(options.target_seed);
        Measurements measurements(options.repetitions);
        for (size_t trial = 0; trial < options.repetitions; ++trial)
        {
            const ShardId target = choose_offline_target(
                conditions, data_count, {options.node_failure, options.rack_failure},
                availability_rng, target_generator, measurements.time_steps);
            const auto helpers = select_helpers(conditions, buffers, data_count);
            measure_decode(code, helpers, target, buffers[target.id].view(), measurements);
        }
        std::cout << "Decoding only: includes validation, helper selection inside decode, and scratch allocation;"
                     " excludes delivery, encoding, output zeroing, and verification.\n";
        print_summary(options.code == "cauchy" ? "Cauchy Reed-Solomon decoding" : "Reed-Solomon decoding", code, measurements, options);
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
        if (options.code == "cauchy")
            std::cout << "Cauchy layout: w=8, strips=" << BENCHMARK_CAUCHY_STRIPS << '\n';
        run_benchmark(options);
        return EXIT_SUCCESS;
    }
    catch (const std::exception &error)
    {
        std::cerr << "Benchmark failed: " << error.what() << '\n';
        std::cerr << "Usage: reed_solomon [-n threads] [-d data] [-p parity] [-e extent_bytes] [--cauchy]\n";
        return EXIT_FAILURE;
    }
}
