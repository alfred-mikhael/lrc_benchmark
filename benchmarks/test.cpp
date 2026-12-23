#include "examples.h"
#include "src/codes/lrc/azure_lrc.h"
#include "src/codes/reed_solomon/reed_solomon.h"
#include "src/repair/strategies/direct_strategy.h"
#include "src/repair/strategies/hedged_read_strategy.h"
#include "src/repair/strategies/local_strategy.h"
#include "src/repair/strategies/rack_aggregation_strategy.h"

namespace
{
    using namespace benchmark;

    void run_experiment(Options &options)
    {
        options.nodes_per_rack = 3;
        auto output = get(options.args, "output", "results.csv", "filepath for saving experiment results to csv");
        auto k = get(options.args, "data", 53, "number of data shards");
        auto r = get(options.args, "parity", 7, "number of parity shards");
        Cluster cluster = make_example_cluster(options, k + r);
        FluidNetworkModel network = make_network(cluster.topology(), 1.0, 2.0);
        ReedSolomonCode code{k, r, 2};
        RackAggregationStrategy agg = RackAggregationStrategy(code);
        HedgedReadStrategy hedged = HedgedReadStrategy(code);
        options.failure_probabilities = FailureProbability{.machine = 0.0, .rack = 0.1};
        options.failure_counts = FailureCount{.machines = 1, .racks = 0};

        if (!finish_parameters(options.args))
            return;
        auto repair = [](Trial &trial)
        { trial.repair(); };
        auto res = measure("aggregated", options, cluster, network, agg, repair);
        print_summary(options, res);
        save_statistics(options, res, output);
        res = measure("hedged", options, cluster, network, hedged, repair);
        print_summary(options, res);
        save_statistics(options, res, output);
    }
}

int main(int argc, char **argv)
{
    return benchmark::run(argc, argv, run_experiment);
}
