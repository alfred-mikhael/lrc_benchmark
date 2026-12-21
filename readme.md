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

### Decoding benchmark

```sh
make build/benchmarks/decoding
build/benchmarks/decoding --help
build/benchmarks/decoding --data 4 --parity 3 --extent-size 4096 --repetitions 10 --seed 42
build/benchmarks/decoding --cauchy --data 4 --parity 3 --extent-size 4096 --repetitions 10 --seed 42
bash tests/test_decoding.sh
```

The default code is Reed–Solomon. Add `--cauchy` for the Cauchy variant
with 8-bit symbols and 8 strips (adjustable at build time with
`BENCHMARK_CAUCHY_STRIPS`). Both use 12 data and 4 parity shards by default.
Each count must be positive and their sum cannot exceed 256.

The benchmark places one shard per machine, round-robin across racks of
up to `--nodes-per-rack` machines (default 4). The default `--node-failure`
probability is 2 divided by the total shard count. `--rack-failure` defaults
to zero. Both probabilities must be in [0, 1] and at least one must be positive.
Each trial selects an unavailable data shard uniformly. Attempts without a
target are retried, up to 1,000 attempts per requested trial.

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
build/benchmarks/e2e rs --strategy rack-aggregation
build/benchmarks/e2e cauchy --strategy hedged --extra-reads 2
build/benchmarks/e2e azure --strategy local
```

`build/benchmarks/e2e` reports simulated repair latency and wall-clock runtime
for `rs`, `cauchy`, `replica`, and `azure`. Simulated time includes disk reads,
network transfers and computation through final decoding. Wall-clock time
includes endpoint selection, output clearing, disk sampling, event processing,
computation and cleanup. Encoding, failure and background sampling, scenario
copying and byte verification happen outside the timer.

The end-to-end executable accepts `-n threads`, `-d data`, `-p parity`, `-e extent_bytes`,
and the options below.
`-n` controls coding computation threads. Replica requires one data shard. Cauchy's strip count defaults to 8 and
can be changed with `BENCHMARK_CAUCHY_STRIPS` at compilation.

| Option | Default | Compile-time default override |
|---|---|---|
| `--repetitions` | 1000 | `BENCHMARK_REPETITIONS` |
| `--nodes-per-rack` | 4 | `BENCHMARK_NODES_PER_RACK` |
| `--machine-speed` | 1 kb/us | `BENCHMARK_MACHINE_SPEED` |
| `--rack-speed` | 1 kb/us | `BENCHMARK_RACK_SPEED` |
| `--background-min` | 0 | `BENCHMARK_BACKGROUND_MIN` |
| `--background-max` | 0.5 | `BENCHMARK_BACKGROUND_MAX` |
| `--node-failure` | 2 / total shards | `BENCHMARK_FAILURE_PROBABILITY` |
| `--rack-failure` | 0 | `BENCHMARK_RACK_FAILURE_PROBABILITY` |
| `--availability-seed` | 42 | `BENCHMARK_AVAILABILITY_SEED` |
| `--background-seed` | 43 | `BENCHMARK_BACKGROUND_SEED` |
| `--selection-seed` | 44 | `BENCHMARK_SELECTION_SEED` |
| `--target-seed` | 45 | `BENCHMARK_TARGET_SEED` |
| `--data-seed` | 46 | `BENCHMARK_DATA_SEED` |
| `--disk-read` | `off` | — |
| `--disk-seed` | 47 | `BENCHMARK_DISK_SEED` |

`BENCHMARK_SEED` defaults to 42 and provides the base for the six default
seeds (offsets 0 through 5). Each component owns a separate RNG: consuming more
endpoint selections does not change subsequent background or availability draws.
Probabilities must be finite and in `[0, 1]`; at least one failure probability
must be positive because trials select offline targets. Each trial searches up
to 10,000 availability steps for an offline data shard. Speeds must be finite
and positive. Seed zero is valid.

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
The benchmark prints decimal kB/us (1 kB/us = 1,000 MB/s)
and variance in (kB/us)^2. Each read takes its byte count divided by its sampled
throughput. Disk delays advance simulated time without sleeping on the host.

`--disk-seed` controls the benchmark’s disk generator. The session borrows it
and samples once per accepted helper in request order. Reusing the
seed reproduces disk samples given the same read order and standard library.

```sh
# Small runs; every successful reconstruction is byte-verified.
build/benchmarks/e2e rs -d 4 -p 3 -e 4096 --repetitions 10 --background-max 0 --disk-read med --disk-seed 47
build/benchmarks/e2e cauchy -d 4 -p 3 -e 4096 --repetitions 10 --background-max 0.5
build/benchmarks/e2e replica -p 3 -e 1024 --repetitions 10 --nodes-per-rack 2
```

The summary records dimensions, topology grouping, threads, seeds, failure
probabilities, and availability-step count. End-to-end runs also report link
capacities, background bounds, redundancy, and strip count. Success and failure
timings are reported separately with population variance and interpolated
percentiles. Failures from insufficient helpers or no healthy reconstruction
machine are expected samples; unexpected execution errors fail the benchmark.

To make paired comparisons with identical topology, copy the same already
sampled `FluidNetworkModel` scenario for each repair; each copy tracks its own
flows. These executables measure one code per run, not paired trials. Equal seeds
alone do not give identical scenarios across different topologies: the number
and order of draws depend on links and machines. Replay also requires the same
configuration, call sequence, build settings, and standard-library implementation.
Wall-clock timings and redundant-request arrival order are not deterministic.

## References

https://www.usenix.org/system/files/conference/atc12/atc12-final181_0.pdf
https://static.googleusercontent.com/media/research.google.com/en//pubs/archive/36737.pdf
