# Write a benchmark

Create `benchmarks/repair_demo.cpp` with the code below. The Makefile picks up
each `.cpp` directly under `benchmarks/` as a separate program.

This experiment measures one repair per trial. Six machines hold four data
shards and two parity shards. The default is one failed node per attempt.

```cpp
#include "experiment.h"
#include "src/codes/reed_solomon/reed_solomon.h"
#include "src/repair/strategies/direct_strategy.h"

using namespace benchmark;

void run_experiment(Options &options)
{
    options.failure_counts.machines = get_positive<size_t>(
        options.args, "node-failures", 1, "Nodes to take offline per attempt");
    if (!finish_parameters(options.args)) return;

    options.racks = 2;
    options.nodes_per_rack = 3;
    options.placement = RoundRobinPlacement{};

    ReedSolomonCode code(4, 2, options.thread_count);
    DirectStrategy direct(code);
    measure("Direct repair", options, direct, [](Trial &trial) {
        trial.repair();
    });
}

int main(int argc, char **argv)
{
    return benchmark::run(argc, argv, run_experiment);
}
```

From the repository root, build just this program and try two runs.

```sh
make build/benchmarks/repair_demo
build/benchmarks/repair_demo --help
build/benchmarks/repair_demo --extent-size 4096 --repetitions 10 --seed 42
build/benchmarks/repair_demo --extent-size 4096 --repetitions 10 --seed 42 --node-failures 3 --failure-metrics --wall-clock
```

With one outage, attempts that lose only parity are skipped. All ten measured
repairs should succeed. With three outages, only three helpers remain and
all ten repairs should fail. These are measured outcomes, so both commands
should exit successfully.

If you have commands for the older examples, see the
[flag and executable changes](../readme.md#updating-existing-commands).

## Choose parameters

The runner supplies `--threads` (1), `--repetitions` (1,000), `--seed` (42),
`--extent-size` (12 MiB by default, specified in bytes), `--failure-metrics`
and `--wall-clock` (both off). Each experiment declares its own additional flags.

- `get(options.args, "load", 0.25, "Background load")` reads `--load` as a
  double and returns 0.25 when omitted. Use `get_positive` for values above zero.
- `get<size_t>(options.args, "racks")` requires a value. A boolean with a
  default of `false` can be enabled by passing the flag alone.
- Declare all flags before the first measurement. The early return after
  `finish_parameters` lets the runner print help without constructing the
  experiment. Unknown or repeated flags are errors.

The short form of `measure` builds a cluster and places extent 0 using
`options.placement`. Choose `RoundRobinPlacement{}`, `SequentialPlacement{}`
or `random_placement(options)`. The strategy borrows the code, so keep the
code alive through every measurement.

| Setting | What it controls |
|---|---|
| `options.disk_speed` | Disk preset, such as `DiskSpeed::fast`. Defaults to `DiskSpeed::off`. |
| `options.machine_speed`, `options.rack_speed` | Link speeds in kilobits per microsecond, defaulting to 1 and 2. |
| `options.background_min`, `options.background_max` | Bounds for the fraction reserved on each link. Both default to zero. Use equal values below 1 for constant load. |
| `options.failure_counts` | Exact numbers of failed `.racks`, then additional `.machines` outside those racks. |
| `options.failure_probabilities` | Independent `.rack` and `.machine` probabilities applied after the exact failures. |

Both failure settings start at zero. This demo requires a positive node count
because it asks for an offline target. To measure a healthy read instead,
remove the failure parameter assignment and call `trial.repair(ShardId{0})`.
The [bundled examples](../readme.md#building-and-running) use that healthy
target by default and accept both failure counts and probabilities.

## Compare strategies

Add `#include "src/repair/strategies/hedged_read_strategy.h"` and replace the
single `measure` call with the following code.

```cpp
HedgedReadStrategy hedged(code, 1);
auto repair = [](Trial &trial) { trial.repair(); };
const auto baseline = measure("Direct", options, direct, repair);
const auto alternative = measure("Hedged", options, hedged, repair);
```

Each call prints and returns a summary. Compare `baseline.success.simulated.p95`
with `alternative.success.simulated.p95` for successful repairs, checking
`success.simulated.count` on both results first. Compare `success_rate()`
and `success.cross_rack_bytes.mean` alongside latency.

With the same seed, topology, placement and trial callback, both calls replay
the same input data, outages, target choices and background loads. Random
streams restart for each trial and retry. Extra requests in one strategy
cannot shift the next trial's conditions. Execution times can still vary.

## Define a trial

- `trial.repair()` and `trial.decode()` choose uniformly among unavailable
  data shards. Pass a shard ID to select a healthy or parity shard explicitly.
  A healthy repair reads locally. A decode always excludes its target.
- `trial.fail_host_of(ShardId{0})` adds a machine outage to the current attempt.
  It affects every shard on that host. A repair returns reconstructed data
  without restoring the host or changing placement.
- Operations run synchronously in callback order and share the trial's clock
  and network state. Each new attempt starts from the baseline. For decoding
  alone, pass the code in place of the strategy and call `trial.decode()`.
- If automatic selection finds no target, the runner discards the whole
  attempt, including earlier operations, and resamples. Returning without
  performing an operation also triggers a retry. The limit is 1,000 attempts
  per requested trial.
- A failed operation ends the callback immediately. The runner counts one
  failed trial including time spent on earlier operations. Invalid setups,
  incorrect reconstructed bytes and unexpected errors stop the run.

### Place multiple extents

Replace the single measurement in the first example with this block.
The explicit network borrows the cluster's topology. Place each extent
before measuring, using the same code for all of them.

```cpp
auto cluster = make_cluster(2, 3, DiskSpeed::fast);
place_extent(cluster, {0}, shard_count(code), RoundRobinPlacement{});
place_extent(cluster, {1}, shard_count(code), SequentialPlacement{});
auto network = make_network(cluster.topology(), options.machine_speed, options.rack_speed);
measure("Two reads", options, cluster, network, direct, [](Trial &trial) {
    trial.repair(ExtentId{0}, ShardId{0});
    trial.repair(ExtentId{1}, ShardId{1});
});
```

## Read the timings

One sample sums the operation durations in one trial. Setup, encoding,
outage and background sampling, callback work outside operations and byte
verification are excluded.

- Repair latency follows the simulated clock through disk reads, transfers
  and computation. A healthy local read with disk delays disabled takes zero
  simulated time.
- Decode latency measures the code's `decode` call on the host. Helper
  collection and output buffer preparation are excluded. This duration
  also advances the simulated clock in a mixed trial.
- The summary always counts failures. Use `--failure-metrics` to include
  their simulated latency and cross-rack distributions. Latencies are in
  milliseconds. Traffic is printed in KiB (1,024 bytes), while
  `cross_rack_bytes` in the returned statistics retains the original bytes.
  Cross-rack throughput divides transferred bits by simulated trial time.
  Zero-duration trials contribute bytes but no throughput sample.
- `--wall-clock` also prints host runtime for the operations. This includes
  repair session setup and cleanup. Wall-clock samples are collected even
  when the report hides them.
