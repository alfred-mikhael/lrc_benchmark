#include "experiment.h"
#include "src/codes/reed_solomon/cauchy_rs.h"
#include "src/codes/reed_solomon/reed_solomon.h"
#include <algorithm>
#include <utility>

namespace
{
    using namespace benchmark;

    void measure_decoding(std::string_view label, Options &options, const Cluster &cluster,
                          const ErasureCode &code)
    {
        size_t expected_failures = 0;
        const auto results = measure(label, options, cluster, code, [&](Trial &trial) {
            const auto target = trial.select_target();
            if (!target) return;

            // Each available shard is a helper because the target is offline.
            const auto helpers = std::ranges::count_if(cluster.get_shard_locations(), [&](const auto &entry) {
                return trial.availability.available(entry.second);
            });
            const bool recoverable = std::cmp_greater_equal(helpers, code.num_data_shards());
            if (!recoverable) ++expected_failures;
            trial.decode(*target);
            if (!recoverable) throw std::runtime_error("Decoded with fewer than k helpers");
        });
        // Failed decodes end the callback, so check for unexpected failures here.
        if (results.failure.simulated.count != expected_failures)
            throw std::runtime_error("Reed-Solomon decoding failed with at least k helpers");
    }

    void run_experiment(Options &options)
    {
        auto &args = options.args;
        const auto data = get_positive<uint8_t>(args, "data", BENCHMARK_DATA_SHARDS, "Data shards");
        const auto parity = get_positive<uint8_t>(args, "parity", 4, "Parity shards");
        const auto cauchy = get(args, "cauchy", false, "Use Cauchy Reed-Solomon");
        const auto nodes = get_positive(args, "nodes-per-rack", options.nodes_per_rack, "Machines per rack");
        const size_t shards = data + parity;
        const auto machine_failure = get(args, "node-failure", 2.0 / shards, "Machine failure probability");
        const auto rack_failure = get(args, "rack-failure", 0.0, "Rack failure probability");
        if (!finish_parameters(args)) return;

        if (shards > 256) throw std::invalid_argument("Data and parity shards must total at most 256");
        if (machine_failure == 0 && rack_failure == 0)
            throw std::invalid_argument("Automatic decoding requires a positive failure probability");
        options.failures = FailureProbability{machine_failure, rack_failure};

        // Use exactly one machine per shard, including a partial final rack.
        auto cluster = make_cluster(make_topology(shards, nodes));
        place_extent(cluster, {0}, shards, RoundRobinPlacement{});
        if (cauchy)
        {
            CauchyReedSolomonCode code(data, parity, 8, BENCHMARK_CAUCHY_STRIPS, options.thread_count);
            measure_decoding("Cauchy Reed-Solomon decoding", options, cluster, code);
        }
        else
        {
            ReedSolomonCode code(data, parity, options.thread_count);
            measure_decoding("Reed-Solomon decoding", options, cluster, code);
        }
    }
}

int main(int argc, char **argv)
{
    return benchmark::run(argc, argv, run_experiment);
}
