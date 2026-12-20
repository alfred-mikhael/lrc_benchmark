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

Populate a `Recoverable`, call `set_layout(code.get_layout_info())`, then
`encode(code)`. Read or repair with
`read_shard(extent_id, shard_id, code, conditions, scheduler, network, selection)`.
Stored reads borrow shard storage; repaired reads borrow the reusable reconstruction
buffer, which the next repair overwrites. `Recoverable` owns those buffers, and
each erasure code owns its request-output workspace.

## Placement, network, and availability

Build a `ClusterTopology` once and pass it to both models. They and their
copies borrow the layout by const reference. Keep it alive and unchanged
until all copies, including the scheduler's network model, are gone.

```cpp
const ClusterTopology layout{{7, 0}, {7, 1}, {42, 0}};
StorageConditions storage(layout);
FluidNetworkModel network(layout);
storage.set_machine_info({7, 0}, {true, 0.5, 0});
network.set_rack_capacity({7}, {10, 10});
```

`StorageConditions` owns rack/node availability and maps `ShardAddress` to
`MachineLocation`. IDs need not be contiguous; machine IDs are local to a rack.
A shard is available only when both its rack and machine are alive. Rack outages
mask node status without overwriting it. `move_shard` changes placement without
simulating a transfer. Keep placement and availability fixed during a read.

`advance_availability(node_probability, rack_probability)` independently samples
node and rack failures between trials. These are per-step probabilities, not
rates per second. Sampling follows rack-ID order, then node-ID order within each
rack; nodes are sampled even when their rack is down.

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

Healthy reads return local storage without starting the scheduler. For a failed
read, a supplied `MachineSelectionPolicy` selects a healthy reconstruction machine
holding an extent shard. `UniformMachineSelection` owns a separately seeded RNG
and selects uniformly among distinct machines, so colocated shards do not add
weight. Aggregation endpoints are selected from each request's healthy helpers.

Codes submit `RequestParameters` objects with an explicit mode, rack-local input IDs,
output views, and a computation closure. Acceptance copies metadata, not bytes.
Unavailable helpers reject the whole request without scheduling work.

- **Direct:** transfer helpers to reconstruction, then prepare outputs there.
- **Aggregated:** transfer helpers to the selected rack-local aggregator, compute
  its contribution, then transfer the output to reconstruction.

The scheduler advances simulated time through disk completions, transfers,
and computation events. Host computations run synchronously. Their simulated
durations can overlap other work. A response becomes available after its last
required computation or transfer finishes.

Closures must own coefficients and local metadata by value. Keep code objects,
input bytes, and output allocations alive until scheduler cleanup completes,
including after early return or exception. Only the computation may write its
outputs before publication; afterward leave them unchanged through decoding and
cleanup. `Recoverable` finalizes outstanding work before returning. Do not run
concurrent repairs sharing its output or a code's workspace.

The end-to-end benchmark accepts `--strategy direct|hedged|local|rack-aggregation`.
Reed–Solomon and Cauchy default to rack aggregation, selecting `k` helpers
from the fewest healthy racks. Replication defaults to direct reads. Azure
defaults to local repair with direct fallback. Only Azure supports `local`.

For `hedged`, set `--extra-reads N` to issue up to N additional requests
immediately (default 1). Helpers are selected round-robin across racks.
For Reed–Solomon and Cauchy, decoding starts after the first `k` arrivals.

## Building and running

```sh
make test
make benchmark
build/benchmarks/main rs --strategy rack-aggregation
build/benchmarks/main cauchy --strategy hedged --extra-reads 2
build/benchmarks/main azure --strategy local
```

`build/benchmarks/main` reports simulated repair latency and wall-clock runtime
for `rs`, `cauchy`, `replica`, and `azure`. Simulated time includes disk reads,
network transfers and computation through final decoding. Wall-clock time
includes endpoint selection, output clearing, disk sampling, event processing,
computation and cleanup. Encoding, failure and background sampling, scenario
copying and byte verification happen outside the timer.

`build/benchmarks/reed_solomon` measures only `decode()`; use `--cauchy` to select
Cauchy. It includes validation and scratch allocation inside decoding, but
excludes delivery, encoding, output allocation/zeroing, and verification. Network
and selection options do not affect this compute-only path.

Both executables accept `-n threads`, `-d data`, `-p parity`, `-e extent_bytes`,
and the options below, except that disk options require the end-to-end benchmark.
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

`--disk-seed` controls a separate generator owned by `StorageConditions`.
Setup reads use a copy so they leave the trial stream untouched. Reusing the
seed reproduces disk samples given the same read order and standard library.

```sh
# Small runs; every successful reconstruction is byte-verified.
build/benchmarks/main rs -d 4 -p 3 -e 4096 --repetitions 10 --background-max 0 --disk-read med --disk-seed 47
build/benchmarks/main cauchy -d 4 -p 3 -e 4096 --repetitions 10 --background-max 0.5
build/benchmarks/main replica -p 3 -e 1024 --repetitions 10 --nodes-per-rack 2
build/benchmarks/reed_solomon --cauchy -d 4 -p 3 -e 4096 --repetitions 10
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
