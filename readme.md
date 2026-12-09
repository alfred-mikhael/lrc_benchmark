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

`StorageConditions` owns rack/node availability and maps `ShardAddress` to
`MachineLocation`. IDs need not be contiguous; machine IDs are local to a rack.
A shard is available only when both its rack and machine are alive. Rack outages
mask node status without overwriting it. `move_shard` changes placement without
simulating a transfer. Keep placement and availability fixed during a read.

`advance_availability(node_probability, rack_probability)` independently samples
node and rack failures between trials. These are per-step probabilities, not
rates per second. Sampling follows rack-ID order, then node-ID order within each
rack; nodes are sampled even when their rack is down.

`NetworkConditions` separately configures incoming and outgoing capacities for
each machine and rack uplink. Units are decimal **kilobits per microsecond**:
`1 kb/us = 1 Gb/s`. The defaults are 1 kb/us for both machine and rack links.
Same-machine transfers complete immediately. Same-rack transfers share machine
links; cross-rack transfers also share rack uplinks. Concurrent flows contend
for their routes' capacities, and completion predictions change as flows arrive
or finish. No packet, disk, or fixed-latency simulation is included.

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

Codes submit `RepairRequest` objects with an explicit mode, rack-local input IDs,
output views, and a computation closure. Acceptance copies metadata, not bytes.
Unavailable helpers reject the whole request without scheduling work.

- **Direct:** transfer helpers to reconstruction, then prepare outputs there.
- **Aggregated:** transfer helpers to the selected rack-local aggregator, compute
  its contribution, then transfer the output to reconstruction.

The scheduler's network thread advances flows and wakes at predicted events.
A separate repair worker executes ready computations outside the scheduler lock.
The current scheduler uses one repair worker, serializing computation while
network transfers continue. Each accepted request publishes one batch of views
unless failed or cancelled. A closed, drained arrival queue returns `nullopt`.

Closures must own coefficients and local metadata by value. Keep code objects,
input bytes, and output allocations alive until scheduler cleanup completes,
including after early return or exception. Only the computation may write its
outputs before publication; afterward leave them unchanged through decoding and
cleanup. `Recoverable` finalizes outstanding work before returning. Do not run
concurrent repairs sharing its output or a code's workspace.

Reed–Solomon and Cauchy select helpers from the fewest racks. The default
`CRS_REDUNDANCY=0` selects exactly `k` helpers and aggregates one weighted target
contribution per rack. With `CRS_REDUNDANCY > 0`, direct requests fetch up to
`k + CRS_REDUNDANCY` helpers and decode the first `k` arrivals. Replica repair
uses a direct request. Cauchy uses its packet/strip representation.

## Building and running

```sh
make test
make benchmark
# Separate build for redundant direct requests:
make BUILD_DIR=build/redundant CPPFLAGS=-DCRS_REDUNDANCY=2 test benchmark
```

`build/benchmarks/main` measures end-to-end repair with `rs`, `cauchy`, or
`replica`. Timing includes endpoint selection, output clearing, transfer waits,
computation, decoding, and cleanup. Encoding, availability/background sampling,
scenario copying, worker creation, and byte verification are outside the timer.
Reported times are wall-clock measurements; OS scheduling and CPU contention
can make them longer than modeled network progress.

`build/benchmarks/reed_solomon` measures only `decode()`; use `--cauchy` to select
Cauchy. It includes validation and scratch allocation inside decoding, but
excludes delivery, encoding, output allocation/zeroing, and verification. Network
and selection options do not affect this compute-only path.

Both executables accept `-n threads`, `-d data`, `-p parity`, `-e extent_bytes`,
and the options below. `-n` controls coding computation threads, not repair-worker
count. Replica requires one data shard. Cauchy's strip count defaults to 8 and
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

`BENCHMARK_SEED` defaults to 42 and provides the base for those five default
seeds (offsets 0 through 4). Each component owns a separate RNG: consuming more
endpoint selections does not change subsequent background or availability draws.
Probabilities must be finite and in `[0, 1]`; at least one failure probability
must be positive because trials select offline targets. Each trial searches up
to 10,000 availability steps for an offline data shard. Speeds must be finite
and positive. Seed zero is valid.

```sh
# Small runs; every successful reconstruction is byte-verified.
build/benchmarks/main rs -d 4 -p 3 -e 4096 --repetitions 10 --background-max 0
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
sampled `NetworkConditions` scenario for each repair; each copy tracks its own
flows. These executables measure one code per run, not paired trials. Equal seeds
alone do not give identical scenarios across different topologies: the number
and order of draws depend on links and machines. Replay also requires the same
configuration, call sequence, build settings, and standard-library implementation.
Wall-clock timings and redundant-request arrival order are not deterministic.

## References

https://www.usenix.org/system/files/conference/atc12/atc12-final181_0.pdf
https://static.googleusercontent.com/media/research.google.com/en//pubs/archive/36737.pdf
