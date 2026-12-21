# Fast LRCs

## Architecture

| Folder | Purpose |
|---|---|
| `benchmarks` | End-to-end repair and compute-only decoding measurements |
| `docs` | Design and migration documentation |
| `experiments` | Recorded benchmark results |
| `src/algebra` | Finite-field and matrix operations |
| `src/codes` | Erasure-code interfaces and implementations |
| `src/network_conditions` | Deterministic fluid network model and background reservations |
| `tests` | Correctness and lifecycle tests |

Construct an `EncodedExtent` once per code and input. Each `RepairSession`
reads one target. The returned shared pointer keeps the original or repaired
bytes alive after the session ends.

## Placement, network, and availability

Build the topology first. The cluster owns it along with disk profiles and
shard locations. Keep the cluster at a stable address while availability,
network models or their copies borrow its topology. This example uses one
replicated data shard and two additional copies.

```cpp
ReplicaCode code(1, 3);
EncodedExtent data(code, 1024);
Cluster cluster(ClusterTopology{{7, 0}, {7, 1}, {42, 0}});
cluster.set_disk({7, 0}, {0.5, 0});
place_extent(cluster, {0}, data.num_shards(), RoundRobinPlacement{});

Availability baseline(cluster.topology());
baseline.fail_machine({7, 0});
FluidNetworkModel network(cluster.topology());
network.set_rack_capacity({7}, {10, 10});

std::mt19937_64 failures(42), disks(47);
UniformMachineSelection selection(44);
DeliveryScheduler scheduler;
auto availability = baseline;
availability.sample_failures(FailureProbability{.machine = 0.01}, failures);
RepairSession session(data, {0}, {0}, cluster, availability, scheduler,
                      network, selection, disks);
auto bytes = session.read(DirectStrategy(code));
```

Machine IDs are local to a rack. Both IDs may be sparse. A rack outage masks
machine state, so restoring a rack preserves individual machine failures.
`cluster.move_shard()` changes a mapping without simulating a transfer.
Keep placement, disks and availability fixed during each session.

Copy the baseline before each independent trial. Sampling adds outages to
that copy. Probability sampling draws once per rack and then per machine in
ID order, including machines in offline racks. For fixed counts, use
`FailureCount{.machines = 2, .racks = 1}`. The sampler selects distinct online
racks first, then online machines outside failed racks. An infeasible draw
throws without changing availability.

`FluidNetworkModel` separately configures incoming and outgoing capacities for
each machine and rack uplink. Units are decimal **kilobits per microsecond**:
`1 kb/us = 1 Gb/s`. The defaults are 1 kb/us for both machine and rack links.
Same-machine transfers complete immediately. Same-rack transfers share machine
links; cross-rack transfers also share rack uplinks. Concurrent flows contend
for their routes' capacities, and completion predictions change as flows arrive
or finish. Disk reads can delay the start of a transfer. The network model omits packet and fixed latency.

`BackgroundLoad` reserves a sampled fraction of each link direction:
`available_capacity = configured_capacity * (1 - blocked_fraction)`. Bounds must
satisfy `0 <= min <= max < 1`; defaults are uniform `[0, 0.5]`. Equal bounds give
constant reservations; `[0, 0]` disables background load. Sample once per trial
before timing and keep that scenario fixed throughout the repair.

## Asynchronous repair lifecycle

Healthy reads use the scheduler for local disk timing. For an unavailable
target, a supplied `MachineSelectionPolicy` selects a healthy reconstruction machine
holding an extent shard. `UniformMachineSelection` owns a separately seeded RNG
and selects uniformly among distinct machines, so colocated shards do not add
weight. Aggregation endpoints are selected from each request's healthy helpers.

Strategies submit rack-local helper IDs and optional computations through
`RepairSession`. The session checks all helpers before sampling any disk delays.
An unavailable helper rejects the whole request without consuming disk samples.

- **Direct:** transfer helpers to reconstruction, then prepare outputs there.
- **Aggregated:** transfer helpers to the selected rack-local aggregator, compute
  its contribution, then transfer the output to reconstruction.

The scheduler advances simulated time through disk completions, transfers,
and computation events. Host computations run synchronously. Their simulated
durations can overlap other work. A response becomes available after its last
required computation or transfer finishes.

Capture deferred dependencies by value. Keep the extent, cluster, availability,
scheduler, selection policy and disk generator alive for the session. Destroying
the session cancels outstanding work.

The end-to-end benchmark accepts `--strategy direct|hedged|local|rack-aggregation`.
Reed–Solomon and Cauchy default to rack aggregation, selecting `k` helpers
from the fewest healthy racks. Replication defaults to direct reads. Azure
defaults to local repair with direct fallback. Only Azure supports `local`.

For `hedged`, set `--extra-reads N` to issue up to N additional requests
immediately (default 1). Helpers are selected round-robin across racks.
For Reed–Solomon and Cauchy, decoding starts after the first `k` arrivals.

## Building and running

### Write your own benchmark

Follow the [benchmark quickstart](docs/quickstart.md) to create
`benchmarks/repair_demo.cpp`. The Makefile discovers each top-level benchmark
automatically. After configuring the code, strategy, placement and outages,
define one trial with a callback.

```cpp
measure("Direct repair", options, direct, [](Trial &trial) {
    trial.repair();
});
```

The runner repeats the trial and reports the combined latency of its
operations. A failed operation ends the trial and counts as a failure.
If automatic selection finds no offline data shard, the runner retries
with fresh conditions. Use an explicit target for healthy reads.
The quickstart shows how to [override parameters](docs/quickstart.md#choose-parameters),
[compare strategies on the same inputs](docs/quickstart.md#compare-strategies)
and [interpret the timings](docs/quickstart.md#read-the-timings).

### Decoding benchmark

```sh
make build/benchmarks/decoding
build/benchmarks/decoding --help
build/benchmarks/decoding --data 4 --parity 3 --extent-size 4096 --node-failures 1 --repetitions 10 --seed 42
build/benchmarks/decoding --cauchy --data 4 --parity 3 --extent-size 4096 --node-failures 1 --repetitions 10 --seed 42
bash tests/test_decoding.sh
```

The default code is Reed–Solomon. Add `--cauchy` for the Cauchy variant
with 8-bit symbols and 8 strips (adjustable at build time with
`BENCHMARK_CAUCHY_STRIPS`). Both use 12 data and 4 parity shards by default.
Each count must be positive and their sum cannot exceed 256.

The benchmark places one shard per machine, round-robin across racks of
up to `--nodes-per-rack` machines (default 4). Both examples accept these failure options.
All four default to zero.

| Option | Meaning |
|---|---|
| `--rack-failures` | Exact number of distinct racks to take offline |
| `--node-failures` | Exact number of additional nodes to take offline outside those racks |
| `--rack-failure-probability` | Independent probability of failure for each rack, from 0 to 1 |
| `--node-failure-probability` | Independent probability of failure for each node, from 0 to 1 |

With all four settings at zero, both examples target healthy data shard 0.
The end-to-end example reads it locally. The decoding example reconstructs
it from the other shards, excluding the target from the available helpers.

You can combine counts and probabilities. Each trial takes the requested
number of racks offline first, then selects nodes outside those racks,
then samples additional outages using the probabilities. For example,
`--node-failures 1 --rack-failure-probability 0.1` takes one node offline
and gives each rack a 10% chance of failure. When outages are configured,
the examples select an unavailable data shard uniformly and retry attempts
without a target, up to 1,000 attempts per requested trial.

Only the call to `decode()` is timed. Encoding, collecting available helpers,
zeroing the output and verifying bytes are excluded. The benchmark checks that
decoding succeeds exactly when at least as many helpers as data shards are
available. Simulated latency equals decode time. Use `--wall-clock` to print
the wall-clock summary too. Use `--threads` to set the coding thread count
and `--seed` to replay the data, outages and targets.

### End-to-end benchmark

```sh
make test
make benchmark
bash tests/test_e2e.sh
build/benchmarks/e2e --help
build/benchmarks/e2e --code rs --strategy rack-aggregation --extent-size 4096 --node-failures 1 --repetitions 10
build/benchmarks/e2e --code cauchy --strategy hedged --extra-reads 2 --extent-size 4096 --node-failures 1 --repetitions 10
build/benchmarks/e2e --code azure --strategy local --extent-size 4096 --node-failures 1 --repetitions 10
build/benchmarks/e2e --code replica --parity 3 --strategy direct --extent-size 4096 --node-failures 1 --repetitions 10
```

Each trial reads or repairs one data shard. The example uses the same
placement, failure options and retry limit as the decoding benchmark.
The default code is `rs`. Replication uses one data shard and `--parity`
additional copies. Azure LRC has a fixed layout of 12 data and 4 parity shards.

Simulated latency includes disk reads, transfers and computation. The summary
reports latency, cross-rack traffic in KiB and throughput in Gbit/s for
successful trials. Failure counts are always visible. Add `--failure-metrics`
to print the same distributions for failed trials. Add `--wall-clock` to
report how long the repair took to run on
the host. Encoding, outage and background sampling, network setup and byte
verification happen outside that timer.

| Option | Default | Meaning |
|---|---|---|
| `--machine-speed` | 1 | Machine link speed in kilobits per microsecond |
| `--rack-speed` | 2 | Rack link speed in kilobits per microsecond |
| `--background-min` | 0 | Minimum fraction of each link reserved for background traffic |
| `--background-max` | 0.5 | Maximum reserved fraction |
| `--disk-read` | `off` | Disk throughput preset |

Link speeds must be finite and positive. Background fractions must satisfy
`0 <= min <= max < 1`. Set both bounds to zero to disable background traffic.

### Updating existing commands

The old `main.cpp` example is now `e2e.cpp`, and `reed_solomon.cpp` is now
`decoding.cpp`. Run them as `build/benchmarks/e2e` and `build/benchmarks/decoding`.
Use `--code rs` in place of a positional code name in the end-to-end example.
Replace `--node-failure` and `--rack-failure` with `--node-failure-probability`
and `--rack-failure-probability`. The default is now a healthy target.
To measure repairs of unavailable data, specify an outage such as
`--node-failures 1`. Add `--wall-clock` to include host timings.

The decoding example still accepts `--cauchy`. Replace `-n`, `-d`, `-p` and `-e`
with `--threads`, `--data`, `--parity` and `--extent-size` respectively.
Both examples default to one thread, 1,000 trials and a 12 MiB extent.

Use `--seed` (default 42) in place of `--availability-seed`, `--background-seed`,
`--selection-seed`, `--target-seed`, `--data-seed` and `--disk-seed`. Each
component gets an independent random stream. The new streams do not reproduce
the old sequence of samples. With the same seed and topology, extra machine
selections during one trial leave later trials' outages and background loads
unchanged.

### Disk read presets

Use `--disk-read off|slow|med|fast` to model sequential shard reads. The
presets use published drive ratings as nominal means. They are optimistic
estimates for large contiguous reads. Small random reads, seek time, device
queues and shared disk bandwidth are outside this model.

| Preset | Throughput mean | Reference |
|---|---:|---|
| `off` | No disk delay | Default |
| `slow` | 270 MB/s | [Seagate Exos X18 18 TB HDD](https://www.seagate.com/files/www-content/product-content/enterprise-hdd-fam/exos-x18/_shared/en-us/docs/100865854a.pdf#page=8), maximum sustained outer-track rate |
| `med` | 560 MB/s | [Kingston DC600M SATA SSD](https://www.kingston.com/datasheets/sedc600m_en.pdf), sequential read |
| `fast` | 14,000 MB/s | [Kingston DC3000ME NVMe SSD](https://www.kingston.com/en/ssd/dc3000me-data-center-solid-state-drive), sequential read |

Each helper independently samples lognormal throughput. At each fixed mean,
the standard deviation minimizes the larger relative error across the two
latency targets. These are simulated disk-only reads of 1 MiB (1,048,576 bytes).

| Preset | Throughput standard deviation / mean | Target p90 / p99 (ms) | Fitted p90 / p99 (ms) |
|---|---:|---:|---:|
| `slow` | 2.0357 | 40 / 200 | 45.41 / 172.93 |
| `med` | 1.1065 | 7 / 30 | 8.78 / 22.35 |
| `fast` | 2.2604 | 0.9 / 5 | 1.04 / 4.23 |

The spreads are modeling assumptions. Samples can exceed the rated speed.
Each simulated read takes its byte count divided by the sampled throughput.
Disk delays advance simulated time without sleeping on the host. A helper
samples once per accepted read in request order.

```sh
build/benchmarks/e2e --code rs --data 4 --parity 3 --extent-size 4096 --node-failures 1 --repetitions 10 --background-max 0 --disk-read med --seed 47 --wall-clock
```

Every successful reconstruction is byte-verified. Insufficient helpers and
unavailable reconstruction hosts count as failed trials. Unexpected execution
errors stop the benchmark. To replay a run, keep the configuration, call
sequence, build settings and standard library the same. Wall-clock timings
and the arrival order of redundant requests can still vary.

## References

https://www.usenix.org/system/files/conference/atc12/atc12-final181_0.pdf
https://static.googleusercontent.com/media/research.google.com/en//pubs/archive/36737.pdf
