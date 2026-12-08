#include "utils.h"
#include "src/codes/reed_solomon/reed_solomon.h"
#include "src/codes/reed_solomon/utils.h"
#include "src/codes/lrc/replica_code.h"
#include "src/delivery_scheduler.h"
#include "src/recoverable.h"
#include <omp.h>

namespace
{
    using namespace benchmark;

    // TEMPORARY: successful repairs only. No printing inside the timed region.
    struct SerializationExperiment
    {
        std::vector<double> computation, submissions, serialized, independent, savings;
    };

    double ready_time(std::vector<std::pair<double, size_t>> arrivals, size_t required)
    {
        std::sort(arrivals.begin(), arrivals.end());
        size_t received = 0;
        for (const auto &[time, outputs] : arrivals)
        {
            received += outputs;
            if (received >= required) return time;
        }
        throw std::logic_error("Timing trace has insufficient outputs");
    }

    void record_experiment(const Recoverable &storage, const ErasureCode &code,
                           SerializationExperiment &experiment)
    {
        std::vector<std::pair<double, size_t>> serial_arrivals, independent_arrivals;
        double computation = 0;
        for (const auto &request : storage.request_timings)
        {
            computation += request.computation_ms;
            serial_arrivals.emplace_back(computation + request.transfer_ms, request.outputs);
            independent_arrivals.emplace_back(request.computation_ms + request.transfer_ms, request.outputs);
        }
        const size_t required = CRS_REDUNDANCY > 0 ? code.num_data_shards() : storage.request_timings.size();
        const double serial = ready_time(std::move(serial_arrivals), required);
        const double independent = ready_time(std::move(independent_arrivals), required);
        experiment.computation.push_back(computation);
        experiment.submissions.push_back(storage.request_timings.back().finished_ms);
        experiment.serialized.push_back(serial);
        experiment.independent.push_back(independent);
        experiment.savings.push_back(serial - independent);
    }

    void print_experiment(const SerializationExperiment &experiment)
    {
        std::cout << "\nTEMPORARY serialization experiment: paired traces from successful repairs.\n"
                     "Ready times model only computation + sampled transfer; exclude preparation, final decoding,\n"
                     "scheduler wakeups and cleanup. Independent model starts all rack computations at t=0.\n";
        print_statistics("Measured total request computation", experiment.computation);
        print_statistics("Measured repair start to final computation finish", experiment.submissions);
        print_statistics("Modeled ready time: serialized computation", experiment.serialized);
        print_statistics("Modeled ready time: independent rack computation", experiment.independent);
        print_statistics("Paired ready-time saving from independent computation", experiment.savings);
    }

    std::unique_ptr<ErasureCode> make_code(const Options &options)
    {
        if (options.code == "rs")
            return std::make_unique<ReedSolomonCode>(
                options.data_count, options.parity_count, options.thread_count);
        if (options.code == "replica")
            return std::make_unique<ReplicaCode>(options.thread_count, options.parity_count + 1);
        throw std::invalid_argument("Unknown code");
    }

    void initialize_data(Recoverable &storage, const ErasureCode &code, size_t extent_size)
    {
        std::mt19937_64 generator(BENCHMARK_SEED);
        for (size_t offset = 0; offset < extent_size; ++offset)
            storage.write(static_cast<std::byte>(generator() & 255), offset);
        storage.set_layout(code.get_layout_info());
        storage.encode(code);
    }

    void measure_repair(Recoverable &storage, const ErasureCode &code,
                        StorageConditions &conditions, DeliveryScheduler &scheduler,
                        ShardId target, std::span<const std::byte> expected, Measurements &measurements,
                        SerializationExperiment &experiment)
    {
        std::span<const std::byte> result;
        const auto start = Clock::now();
        try
        {
            result = storage.read_shard(ExtentId{0}, target, code, conditions, scheduler);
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
        record_experiment(storage, code, experiment);
        verify_output(result, expected);
    }

    void run_benchmark(const ErasureCode &code, const Options &options)
    {
        const size_t data_count = code.num_data_shards();
        const double p = failure_probability(machine_count(code));
        Recoverable storage(options.extent_size, options.extent_size);
        storage.trace_repair_requests = true;
        auto conditions = make_conditions(machine_count(code));
        DeliveryScheduler scheduler; // Exclude worker creation from timing.
        initialize_data(storage, code, options.extent_size);
        std::vector<std::span<const std::byte>> originals;
        for (size_t id = 0; id < data_count; ++id)
            originals.push_back(storage.read_shard(ExtentId{0}, ShardId{id}, code, conditions, scheduler));

        std::mt19937_64 target_generator(BENCHMARK_SEED);
        Measurements measurements;
        SerializationExperiment experiment;
        for (size_t trial = 0; trial < BENCHMARK_REPETITIONS; ++trial)
        {
            const ShardId target = choose_offline_target(
                conditions, data_count, p, target_generator, measurements.time_steps);
            measure_repair(storage, code, conditions, scheduler, target, originals[target.id], measurements, experiment);
        }
        std::cout << "End-to-end repair (" << options.code << "), including output clearing, requests, delivery,"
                                                      " decoding, and scheduler cleanup.\n"
                                                      "Storage: baseline latency=100 us, link=1 kB/us. Verification excluded.\n"
                  << "Added lognormal congestion: median=" << congestion_median_us
                  << " us, log-space sigma=" << congestion_sigma << '\n';
        print_summary("End-to-end", code, measurements, options.extent_size);
        print_experiment(experiment);
    }
}

int main(int argc, char **argv)
{
    try
    {
        const auto options = benchmark::parse_options(argc, argv, true);
        omp_set_dynamic(0);
        omp_set_num_threads(options.thread_count);
        const auto code = make_code(options);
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
