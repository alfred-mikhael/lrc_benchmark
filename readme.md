# Fast LRCs

## Architecture
|folder | function |
|---|---|
|benchmarks | testbed and timing functions, as well as different error conditions for testing|
|docs | technical documentation and references |
| experiments | sample benchmarked results and comparison of different codes |
|src/algebra| implementation of various finite field and matrix multiplication operations which form the backbone of the encoding / decoding|
|src/codes/lrc| implementations of locally repairable codes|
|src/codes/| interfaces which are shared across all LRCs, related to data handling and sharding|
|tests | unit tests and correctness checks for most functions|

Each LRC will implement the `ErasureCode` interface found in `src/codes/erasure_code.h`. Of note is the `get_layout_info` function. Each code must define its own `layout_info` which dictates how many shards it wants and the size of its symbols (in bytes). 

To encode data, initialize a `Recoverable`, populate its data, and pass the code's `layout_info` to `set_layout`. This allocates parity and reconstruction storage and computes padded shard sizes. Call `encode(code)`, then `read_shard(extent_id, shard_id, code, conditions, scheduler)` to read or repair a shard. `Recoverable` owns stored shards and the final reconstruction buffer; each erasure code owns its repair request buffers.

## Rack topology and availability

`StorageConditions` stores racks with explicit IDs and maps each `(extent_id, shard_id)` to a `shard_location{rack_id, machine_id}`. Node IDs are local to a rack; neither ID needs to be contiguous. Each rack has an availability flag, base latency, an external `link_speed`, a shared `internal_link_speed`, and a map of nodes. Nodes store their own availability flag.

A shard is available only if both its rack and node are alive. `change_rack_status` masks node availability without overwriting individual node states. `move_shard` changes the placement mapping without simulating a transfer. Change topology and availability only between reads or repairs.

`advance_availability(node_failure_probability, rack_failure_probability = 0.0)` resamples both levels for the next discrete time step. A rack is down with the rack probability; each node is independently down with the node probability, even inside an offline rack. These are per-step state probabilities, not failure rates per second. Zero makes that level fully available; one makes it fully unavailable. Sampling follows rack-ID order, sampling each rack before its nodes in node-ID order. Equal seeds and call sequences reproduce results with the same standard-library implementation. Congestion uses a separate random generator. The default rack probability restores all racks to available on each step.

## Repair requests and timing

Each code receives callbacks to locate shards, check availability, and schedule a `RepairRequest`. A request identifies one rack, lists its input shard IDs, supplies borrowed output spans, and captures its coefficients in a computation callback. All inputs must belong to that rack. If any input is unavailable, the request is rejected without computation or delivery.

For an accepted request, `Recoverable` calculates one rack delay using the total input and output byte counts, then runs the computation synchronously. Transfer starts after computation finishes. `DeliveryScheduler` publishes the vector of completed output views at the deadline; its worker does no coding work. An empty vector marks a healthy direct read as ready, while a closed, drained queue returns `nullopt`.

The baseline delay in microseconds is:

```text
base_latency_us + output_bytes / 1000 / link_speed
                + input_bytes / 1000 / internal_link_speed
```

Bandwidths use decimal kB/us. Lognormal conditions add one congestion sample per request. The two transfer costs are added, and synchronous computation does not overlap its request's simulated transfer. Earlier scheduled transfers can elapse while later requests compute. Concurrent requests do not yet reserve or contend for shared rack bandwidth. Actual publication can be late due to OS scheduling.

The code must retain its output buffers through delivery cleanup, including on early return or exception. `Recoverable` cancels and finalizes outstanding deliveries before returning. The queue and scheduler borrow these buffers; a code's repair workspace must not be used by concurrent repairs.

ReedSolomon and CauchyReedSolomon greedily choose helpers from the fewest racks. With `CRS_REDUNDANCY > 0` (default 2), they request up to `k + CRS_REDUNDANCY` raw helpers in rack batches and decode the first `k` arrivals. With `CRS_REDUNDANCY=0`, they select exactly `k` helpers, invert only the missing-data coefficient matrix, and compute one weighted target contribution per rack. Contributions are XORed into the zeroed reconstruction buffer. Cauchy applies the coefficients using its packet/strip representation.

## Building and validation

```sh
make test
make benchmark
# Separate build to exercise rack aggregation rather than redundant raw requests:
make BUILD_DIR=build/aggregation CPPFLAGS=-DCRS_REDUNDANCY=0 test
```

`make benchmark` builds both benchmark executables. `build/benchmarks/main` measures end-to-end reads and repairs; `build/benchmarks/reed_solomon` measures direct decoding (use `--cauchy` for Cauchy). Both accept `-n threads`, `-d data`, `-p parity`, and `-e extent_bytes`.

Benchmark topology uses one node per shard, grouped into four-node racks by default, with 100 us base latency, 1 kB/us external bandwidth, and 10 kB/us internal bandwidth. Compile-time settings `BENCHMARK_NODES_PER_RACK` and `BENCHMARK_RACK_FAILURE_PROBABILITY` control layout and rack outages; the rack probability defaults to zero. `BENCHMARK_FAILURE_PROBABILITY` controls node failures (default `2 / shard_count`). Target selection uses combined rack/node availability. For example:

```sh
make BUILD_DIR=build/rack-failures CPPFLAGS='-DBENCHMARK_NODES_PER_RACK=4 -DBENCHMARK_RACK_FAILURE_PROBABILITY=0.05' benchmark
```

## References
https://www.usenix.org/system/files/conference/atc12/atc12-final181_0.pdf
https://static.googleusercontent.com/media/research.google.com/en//pubs/archive/36737.pdf
