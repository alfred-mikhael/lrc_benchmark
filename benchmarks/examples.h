#pragma once

#include "experiment.h"

namespace benchmark
{
    inline void read_failure_parameters(Options &options)
    {
        auto &args = options.args;
        const FailureCount counts{
            get<size_t>(args, "node-failures", 0, "Exact node failures outside failed racks"),
            get<size_t>(args, "rack-failures", 0, "Exact rack failures")};
        const FailureProbability probabilities{
            get(args, "node-failure-probability", 0.0, "Failure probability per node"),
            get(args, "rack-failure-probability", 0.0, "Failure probability per rack")};

        if (probabilities.machine != 0 || probabilities.rack != 0)
        {
            if (counts.machines || counts.racks)
                throw std::invalid_argument("Choose either exact failure counts or failure probabilities");
            options.failures = probabilities;
        }
        else
        {
            if (!args.help && !counts.machines && !counts.racks)
                throw std::invalid_argument("Automatic target selection needs an outage. Try --node-failures 1");
            options.failures = counts;
        }
    }

    // Both examples repair a single extent with one machine per shard.
    inline std::pair<uint8_t, uint8_t> read_example_parameters(Options &options, std::string_view code)
    {
        auto &args = options.args;
        const auto default_data = code == "replica" ? 1 : code == "azure" ? 12 : BENCHMARK_DATA_SHARDS;
        const auto data = get_positive<uint8_t>(args, "data", default_data, "Data shards");
        const auto parity = get_positive<uint8_t>(args, "parity", 4, "Parity shards");
        if (data + parity > 256) throw std::invalid_argument("Data and parity shards must total at most 256");
        if (code == "replica" && data != 1) throw std::invalid_argument("Replication requires one data shard");
        if (code == "azure" && (data != 12 || parity != 4))
            throw std::invalid_argument("Azure LRC requires 12 data and 4 parity shards");

        options.nodes_per_rack = get_positive(args, "nodes-per-rack", options.nodes_per_rack, "Machines per rack");
        read_failure_parameters(options);
        return {data, parity};
    }

    inline Cluster make_example_cluster(const Options &options, size_t shards)
    {
        auto cluster = make_cluster(make_topology(shards, options.nodes_per_rack), options.disk_speed);
        place_extent(cluster, {0}, shards, RoundRobinPlacement{});
        return cluster;
    }
}
