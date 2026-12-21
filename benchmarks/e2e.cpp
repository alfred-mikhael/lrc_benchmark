#include "examples.h"
#include "src/codes/lrc/azure_lrc.h"
#include "src/codes/lrc/replica_code.h"
#include "src/codes/reed_solomon/cauchy_rs.h"
#include "src/codes/reed_solomon/reed_solomon.h"
#include "src/repair/strategies/direct_strategy.h"
#include "src/repair/strategies/hedged_read_strategy.h"
#include "src/repair/strategies/local_strategy.h"
#include "src/repair/strategies/rack_aggregation_strategy.h"

namespace
{
    using namespace benchmark;

    std::unique_ptr<ErasureCode> make_code(std::string_view name, uint8_t data, uint8_t parity, uint16_t threads)
    {
        if (name == "rs") return std::make_unique<ReedSolomonCode>(data, parity, threads);
        if (name == "cauchy")
            return std::make_unique<CauchyReedSolomonCode>(data, parity, 8, BENCHMARK_CAUCHY_STRIPS, threads);
        if (name == "replica") return std::make_unique<ReplicaCode>(threads, parity + 1);
        if (name == "azure") return std::make_unique<AzureLRC>(threads);
        throw std::invalid_argument("Unknown code: " + std::string(name));
    }

    std::string default_strategy(std::string_view code)
    {
        if (code == "replica") return "direct";
        if (code == "azure") return "local";
        return "rack-aggregation";
    }

    std::unique_ptr<RepairStrategy> make_strategy(const ErasureCode &code, std::string_view name, size_t extra_reads)
    {
        if (name == "direct")
            return std::make_unique<DirectStrategy>(code);
        if (name == "hedged")
            return std::make_unique<HedgedReadStrategy>(code, extra_reads);
        if (name == "local")
        {
            if (auto lrc = dynamic_cast<const LRC *>(&code))
                return std::make_unique<LocalStrategy>(*lrc);
            throw std::invalid_argument("Local repair requires an LRC");
        }
        if (name == "rack-aggregation")
        {
            if (auto linear = dynamic_cast<const LinearCode *>(&code))
                return std::make_unique<RackAggregationStrategy>(*linear);
            throw std::invalid_argument("Rack aggregation requires a linear code");
        }
        throw std::invalid_argument("Unknown repair strategy");
    }

    void run_experiment(Options &options)
    {
        auto &args = options.args;
        const auto name = get(args, "code", "rs", "rs, cauchy, replica or azure");
        const auto [data, parity] = read_example_parameters(options, name);
        const auto strategy_name = get(args, "strategy", default_strategy(name),
                                       "direct, hedged, local or rack-aggregation");
        const bool hedged = strategy_name == "hedged";
        size_t extra = 0;
        if (hedged || args.help)
            extra = get<size_t>(args, "extra-reads", 1, "Spare reads for hedged repair");
        const auto disk = get(args, "disk-read", "off", "off, slow, med or fast");
        options.disk_speed = parse_disk_speed(disk);
        options.machine_speed = get_positive(args, "machine-speed", options.machine_speed, "Machine link speed (kb/us)");
        options.rack_speed = get_positive(args, "rack-speed", options.rack_speed, "Rack link speed (kb/us)");
        options.background_min = get(args, "background-min", 0.0, "Minimum reserved link fraction");
        options.background_max = get(args, "background-max", 0.5, "Maximum reserved link fraction");
        if (!finish_parameters(args)) return;

        const auto code = make_code(name, data, parity, options.thread_count);
        const auto strategy = make_strategy(*code, strategy_name, extra);
        const auto cluster = make_example_cluster(options, shard_count(*code));
        const auto network = make_network(cluster.topology(), options.machine_speed, options.rack_speed);

        std::ostringstream label;
        label << "End-to-end repair (" << name << "), strategy=" << strategy_name;
        if (hedged) label << ", extra reads=" << extra;
        if (name == "cauchy") label << ", strips=" << BENCHMARK_CAUCHY_STRIPS;
        label << ", disk=" << disk << "\nNetwork: machine=" << options.machine_speed
              << " kb/us, rack=" << options.rack_speed << " kb/us, background=uniform["
              << options.background_min << ", " << options.background_max << ']';
        measure(label.str(), options, cluster, network, *strategy, [&](Trial &trial) {
            if (auto target = example_target(options, trial)) trial.repair(*target);
        });
    }
}

int main(int argc, char **argv)
{
    return benchmark::run(argc, argv, run_experiment);
}
