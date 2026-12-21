#include "examples.h"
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
        const auto cauchy = get(options.args, "cauchy", false, "Use Cauchy Reed-Solomon");
        const auto [data, parity] = read_example_parameters(options, cauchy ? "cauchy" : "rs");
        if (!finish_parameters(options.args)) return;

        const auto cluster = make_example_cluster(options, data + parity);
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
