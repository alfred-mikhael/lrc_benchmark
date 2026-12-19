# Lossless network simulation implementation plan

## Purpose and branch

Replace independently sampled retrieval delays with a rack-aware, lossless
bandwidth-sharing simulation. Separate storage availability, network conditions,
background load, and computation scheduling.

Implement on a new branch based on `main`. That branch already provides
rack/machine placement, rack-aware repair requests, and rack-local aggregation.
This document records the implementation plan; writing it does not switch
branches or implement the changes. Carry this document onto the implementation
branch.

## Model and main decisions

- We use a lossless bandwidth sharing model, so concurrent flows share bandwidth using max-min fair sharing, and there are no packet drops or queueing issues.
- We support only one active read request at once. We have the option to model background operations by reserving some link capacity for background requests
- We slightly simplify the data center leaf-spine topology. Machines on the same rack communicate via the ToR switch, and for cross-rack communication we model ToR ingress and egress. ToR switch operates in full-duplex as is standard. We do not explicitly model the spine nodes and we assume ideal upstream routing.

## Secondary decisions
- Same rack transfer consumed source transmit and destination receive capacity. Cross-rack transfers also consume ToR ingress and egress
- No packets, drops, retransmissions, explicit switch buffers, propagation
  latency, or disk-read delay. Data waits at the sender and rates adapt instantly.
- Configure speeds in decimal kilobits/microsecond: 1 kb/us = 125 bytes/us.
  Perform conversion in one place, using bytes/us and elapsed microseconds for
  progress calculations.
- Sample a blocked fraction independently for each directed resource once per
  operation. Effective capacity is `configured_capacity * (1 - blocked_fraction)`.
  Keep this scenario fixed during the operation. It is a synthetic reservation,
  not necessarily a routable background traffic matrix.
- Randomly select a healthy reconstruction machine holding at least one shard
  of the requested extent. Deduplicate candidates by machine. Healthy reads
  select the requested shard's own machine and require no network transfer.
- For aggregated requests, randomly select an explicit healthy helper machine
  from that request's rack. Machine-selection policies must be replaceable.
- Hold placement and availability fixed throughout each read/repair.
- Perform actual computation after modeled input arrival. One repair worker is
  sufficient initially; queue synchronization supports multiple consumers.
- Keep real shard/output bytes in existing buffers. Network events model when
  consumers may access them; they do not copy data through simulated switches.

Initial configurable defaults from the design discussion:

- Machine links and rack uplinks: 1 kb/us (1 Gb/s), configurable independently.
- Background blocked fraction: uniform on `[0, 0.5]`, with configurable bounds
  satisfying `0 <= min <= max < 1`.
- Separate configurable random seeds for selection, background load, and failures.
- One repair worker. This serializes computations across modeled machines
  initially, but network transfers continue while computation runs.

These are experiment parameters, not claims about typical data centers.

## Overall execution and ownership

Aggregated request:

```text
schedule_rack_request accepts request
  -> helper-to-aggregator transfers
  -> all inputs ready
  -> RepairQueue
  -> repair worker executes callback
  -> scheduler receives computation-complete notification
  -> aggregator-to-reconstruction output transfer
  -> one completion in the decoder's ShardQueue
```

Direct request:

```text
schedule_rack_request accepts request
  -> helper-to-reconstruction transfers
  -> required local output preparation
  -> one completion in the decoder's ShardQueue
```

Local inputs are immediately ready. An aggregator's output transfer may be
cross-rack, same-rack, or local. Enqueue computation only when all inputs are
ready; repair workers must not wait for network arrivals inside a job.

`FluidNetworkModel` owns deterministic transfer progress and allocations, with
no threads or application callbacks. `DeliveryScheduler` owns the session,
operation dependencies, network-event processing, and publication. Repair
workers execute callbacks outside scheduler locks and send completion/error
notifications back to the scheduler.

The scheduler is the single producer of `RepairQueue`; repair workers are its
consumers. The decoder continues to receive complete requests through its own
`ShardQueue`. Per-machine bandwidth accounting does not require a ShardQueue per
machine.

## Stage 1: FluidNetworkModel, background load, and engine tests

### Changes

Add a `src/network_conditions/` module with network types, `FluidNetworkModel`,
and a configurable uniform `BackgroundLoad` sampler (`[0, 0]` gives no load). Keep new topology
configuration compatible with the rack/machine identities already present on
`main`; do not change storage behavior in this stage.

- Keep rack/machine link configuration in `FluidNetworkModel`, using shared
  `RackId`/`MachineLocation` identities and private directed resource indices.
  Do not introduce a separate topology class.
- Implement background sampling as a separate component. Return reservation
  fractions by value, traverse links in stable ID order, and reject invalid
  distributions, nonfinite values, and fractions outside `[0, 1)`.
- Keep each sampled scenario fixed during the operation. Sample rack links in
  RackId order, then machine links in MachineLocation order. Copies of a sampler
  preserve its RNG state for replay; equal seeds reproduce scenarios for the same
  configured links within the same standard-library implementation.
- Track each `FlowId`, routed resources, remaining bytes, and allocated rate.
  Return completed IDs directly; the engine must not depend on shard buffers,
  callbacks, or a separate completion structure.
- Provide operations to submit transfers, advance to an explicit monotonic time,
  drain completed IDs, inspect the optional next completion time, and sample
  background load while idle. Cancellation is deferred by agreement.
- Freeze configuration at the first sample or transfer. Background resampling
  uses original capacities, and never compounds previous reservations.
- Implement progressive filling for max-min fair rates. Redistribute capacity
  that a transfer cannot use because another resource limits it.
- Before changing the active set, account for elapsed progress at the old rates.
  Advance through intervening completions, reallocating after each event group.
  Do not extend stale allocations across a long elapsed interval.
- Process simultaneous completions together. Define floating-point tolerances,
  deterministic tie handling, and protection against zero-progress loops.
- Use steady-clock time points, starting at the epoch, with no wall-clock reads.
  Callers advance time before submitting arrivals at that time. Calculate progress
  in fractional microseconds and round predicted event times up to clock ticks;
  process intervening sub-tick completions without rounding each internal event.
  Use a relative tolerance of 64 long-double machine epsilons for numerical ties,
  with submission order within each completion group.
- Handle local/zero-byte transfers without dividing by zero. Validate endpoints,
  positive finite capacities, and monotonic time.
- Define fairness at transfer level: helper shard transfers are individual
  flows; one aggregated request's output buffers form one output transfer using
  their total byte count. Do not split flows merely because of memory layout.

### Validation

Add deterministic tests using explicit simulated time, without sleeping:

- Exact single-transfer duration and kb/us conversion.
- Shared sender, receiver, and rack constraints, including combined bottlenecks.
- Intrarack uplink bypass, local transfer, and independent duplex directions.
- Capacity redistribution when a competing transfer is limited elsewhere.
- Rate decreases on arrivals and increases on completion.
- Simultaneous completions and advancing past several completion events.
- Background residual capacities, seed reproducibility, stable assignment across
  registration orders, idle resampling, and invalid inputs.

Acceptance: the engine is independently testable and does not alter existing
read/repair behavior.

## Stage 2: RepairQueue and ShardQueue refactor

### Changes

- Extract the synchronization in `src/shard_queue.h/.cpp` into one reusable typed
  queue implementation. Preserve the public ShardQueue behavior.
- Add `RepairQueue` with `push`, `try_pop`, `wait_pop`, and `close`.
- Define a computation-job payload carrying owned callback/metadata, borrowed
  input/output views, and an operation identifier for reporting completion.
- Preserve nonblocking push apart from short locking, blocking `wait_pop`, and
  closed-and-drained end-of-input behavior. Reject pushes after closure.
- Support SPMC consumption: one job is consumed exactly once. Closing wakes all
  waiting consumers; jobs already queued remain drainable.
- Preserve the distinction between an empty ShardQueue completion payload and
  no completion/end of input.
- Use fresh queues for new sessions rather than adding queue reopening.

Update `tests/test_shard_queue.cpp` and add repair/generic queue tests.

### Validation

Check existing ShardQueue semantics, multiple consumers, exactly-once job
consumption, closure of empty/nonempty queues, and wakeup of all blocked consumers.
Use barriers/latches where ordering matters rather than tight timing assertions.

Acceptance: both queues share synchronization code; scheduler integration is
deferred to stage 4.

## Stage 3: StorageConditions responsibilities and derived-class removal

### Changes

Update `src/storage_conditions.h` (consolidated storage types and conditions):

- Retain identities, availability, shard locations, placement changes, and
  failure sampling.
- Remove network link speeds and latency fields from storage rack metadata.
- Remove `get_retrieval_delay` and `get_baseline_retrieval_delay`.
- Make StorageConditions directly constructible without a delay-model subclass.
- Expose only the read-only topology/placement access needed for network
  configuration and reconstruction-candidate enumeration.
- Keep network capacity configuration separate from mutable storage state; use
  consistent endpoint IDs without duplicating availability or shard placement.
- Remove `NoCongestionStorageCondition` and `LognormalStorageCondition` headers.
- Retire delay-only tests and update storage availability/placement tests to the
  simplified configuration. Network/background tests replace delay-model tests.

### Validation

Check rack/node availability, rack masking of node status, stable IDs, placement
validation, shard moves, and failure sampling with the simplified metadata.

Acceptance: storage has no network-delay responsibility. Caller migration is
completed in stages 5-7; see the staging/build note below.

Stage 3 implementation: `StorageConditions` is concrete, rack metadata contains
only identity/availability/nodes, and both delay subclasses have been removed.
`get_racks()` and `get_shard_locations()` expose const views for network
configuration and reconstruction selection. Nine storage tests and two shared
identifier tests pass independently:

```sh
g++ -I. -std=c++23 -Wall -Wextra -O0 -g \
    tests/test_storage_conditions/test_storage_conditions.cpp \
    tests/test_storage_conditions/test_availability.cpp tests/test_identifiers.cpp \
    -pthread -lgtest_main -lgtest -o /tmp/lrc-stage3-storage-tests
/tmp/lrc-stage3-storage-tests
```

Outstanding callers: `src/recoverable.cpp` still calls `get_retrieval_delay`,
and `tests/test_recoverable.cpp` still subclasses the removed no-congestion
class (stage 5). `benchmarks/utils.h` still constructs the removed lognormal
class and old rack metadata; benchmark targets and `tests/test_benchmark_utils.cpp`
depend on it (stage 7). The full build is intentionally incomplete at this stage;
no compatibility delay API is retained.

## Stage 4: RepairRequest and DeliveryScheduler

### Changes

Update `src/repair_request.h` and `src/delivery_scheduler.h/.cpp`.

RepairRequest:

- Explicitly distinguish direct transfer requests from rack aggregation.
- Retain helper/output ordering and callback semantics for computing bytes.
- Replace synchronous execution requirements with deferred execution and
  lifetime requirements.
- Copy request metadata/callbacks into session-owned operation state. Borrowed
  data views remain valid until delivery and computation cleanup finish.
- Carry resolved reconstruction/aggregation endpoints in scheduled operation
  state, without requiring code implementations to implement selection policies.

DeliveryScheduler:

- Inject/configure FluidNetworkModel and coordinate a reusable repair worker.
- Replace caller-supplied completion delays in the repair path with operation
  and transfer submissions. Transfer completion predictions are internal.
- Register all input dependencies before processing immediate local completions,
  so local transfers cannot prematurely trigger computation.
- Track accepted requests through input transfer, queued/running computation,
  output transfer, and publication. Publish each completed request once.
- Accept worker completion/error notifications through a thread-safe mechanism;
  the scheduler alone updates network state and produces RepairQueue jobs.
- Advance network state even while computation executes. Worker notifications
  wake the event loop, which reconsiders its next completion deadline.
- Distinguish closing external submissions from finishing accepted operations:
  downstream output transfers remain allowed after external submissions close.
- Preserve reusable-session behavior, error reporting, and decoder queue closure.
- On cancellation, suppress queued jobs, discard pending transfers, and wait for
  running callbacks before returning. Prevent late notifications from entering a
  later session using session-scoped state/identifiers.
- Never execute user computation or wait for worker completion while holding a
  lock the worker needs. Callback failures must wake blocked decoders and be
  rethrown after cleanup.

### Validation

Adapt `tests/test_delivery_scheduler.cpp` to synthetic operations and transfers.
Test readiness dependencies, local stages, continuing network progress during a
blocked computation, publication order, request completion exactly once, empty
sessions, cancellation in every stage, callback exceptions, and session reuse.

Acceptance: scheduler/network/computation integration works without invoking an
actual erasure code. Its worker threads are created outside timed operations.

## Stage 5: Recoverable control flow and find_reconstruction_node

### Changes

Update `src/recoverable.h/.cpp` and add a small replaceable machine-selection
policy component.

- Add `find_reconstruction_node` and call it early in `read_shard`, after index
  and placement validation and before scheduling work.
- Return the healthy target's own machine for healthy reads; otherwise select
  uniformly among distinct healthy machines holding shards of that extent.
- Use an injected selection policy with explicit RNG ownership so tests can
  choose endpoints deterministically and future policies can replace randomness.
- Select each aggregation endpoint from that request's distinct healthy helper
  machines and retain the selection for the operation.
- Remove retrieval-delay calculations and synchronous callback execution from
  `schedule_repair_request`.
- Validate helper availability, construct input views and byte counts, and submit
  the operation through the new scheduler interface.
- Route direct requests to reconstruction and aggregated requests through their
  selected helper. Treat data already at its destination as locally ready.
- Healthy reads return existing storage without a network wait. Failed reads
  continue to return reconstructed output without changing shard placement.
- Ensure successful, failed, cancelled, and throwing paths finalize all work
  before buffers can be reused. Preserve the original failure when cleanup also
  reports an error.
- Replace the temporary per-request fixed-delay timing representation with
  actual stage events, or remove it if benchmark diagnostics no longer need it.
  Worker timing updates must not race with Recoverable state.

### Validation

Update `tests/test_recoverable.cpp`, initially using controlled code/request test
doubles where necessary. Cover endpoint eligibility, machine deduplication,
healthy local reads, no eligible reconstruction machine, explicit aggregators,
input/output transfer paths, callback failures, and buffer-safe cleanup.

Acceptance: Recoverable uses the new lifecycle and selection interface. Real code
implementations and their end-to-end tests are migrated in stage 6.

Stage 5 implementation: `read_shard` now takes a `FluidNetworkModel` scenario
and a `MachineSelectionPolicy` after the scheduler argument. Healthy reads
validate placement and return stored bytes without starting a network session.
Failed reads select a reconstruction endpoint, submit asynchronous requests,
and finalize the scheduler before returning or rethrowing the original error.
Input span lengths supply transfer byte counts to the scheduler; Recoverable
does not calculate delays or execute computations itself.

`src/machine_selection.h` provides a replaceable policy and a seeded
`UniformMachineSelection` that owns its RNG. Candidate lists are sorted and
deduplicated, and policy results are checked for eligibility. Both reconstruction
and aggregation selection use this policy. The old `RequestTiming`,
`request_timings`, and `trace_repair_requests` experiment has been removed;
benchmark callers migrate in stage 7.

The stage's controlled-code tests are independent of the real erasure-code
implementations. Build the migrated suites with:

```sh
g++ -I. -std=c++23 -Wall -Wextra -O0 -g \
    src/recoverable.cpp src/delivery_scheduler.cpp \
    src/network_conditions/fluid_network_model.cpp \
    src/network_conditions/background_load.cpp \
    tests/test_recoverable.cpp tests/test_delivery_scheduler.cpp \
    tests/test_repair_queue.cpp tests/test_shard_queue.cpp \
    tests/test_fluid_network_model.cpp tests/test_background_load.cpp \
    tests/test_identifiers.cpp \
    tests/test_storage_conditions/test_storage_conditions.cpp \
    tests/test_storage_conditions/test_availability.cpp \
    -pthread -lgtest_main -lgtest -o /tmp/lrc-stage5-tests
/tmp/lrc-stage5-tests
```

Validation: all 17 Recoverable/selection tests pass, including an AddressSanitizer
and UndefinedBehaviorSanitizer run. Leak checking was disabled for that run
because LeakSanitizer cannot operate under this environment's tracing setup.
The combined binary passes 84 tests with these two existing tests excluded:

```sh
/tmp/lrc-stage5-tests --gtest_filter=-FluidNetworkModelTest.RejectsInvalidConfigurationAndEndpoints:BackgroundLoadTest.RejectsInvalidBoundsAndCapacities
```

Those tests expect invalid capacities to throw, but `LinkCapacity::validate()`
currently uses assertions. The unfiltered run aborts at the network test's first
invalid capacity. This pre-existing validation mismatch is outside stage 5;
neither the network implementation nor those tests was changed here.

Outstanding callers: real code implementations and their tests still need the
explicit request mode and asynchronous capture audit (stage 6). Benchmark code
still uses the old `read_shard` signature, removed timing fields, and removed
storage delay classes (stage 7). The full build remains intentionally incomplete
at this migration boundary.

## Stage 6: Code implementations and their tests

### Changes

Update `src/codes/erasure_code.h`, `src/codes/reed_solomon/utils.h`, and the
affected Reed-Solomon, Cauchy RS, and replica implementation/header files.

- Construct requests using the explicit direct/aggregation mode.
- Keep existing helper selection and coding mathematics; do not modify algebra
  implementations such as `bitwise.h` for this feature.
- Update interface documentation and test scheduling callbacks for asynchronous
  acceptance/computation semantics.
- Audit captures of locals, coefficients, `this`, and output workspaces. Deferred
  callbacks must remain valid after the scheduling call and after repair exits
  early until scheduler cleanup completes.
- Preserve one decoder completion per accepted request and correct output-view
  identification. Direct requests must not introduce an artificial aggregator.
- Keep output storage stable while callbacks or deliveries use it, including
  while subsequent requests allocate additional workspace.

Update code tests, `tests/test_lrc_decode.cpp`, and integration tests in
`tests/test_recoverable.cpp` as required.

### Validation

Verify reconstructed bytes for replica, Reed-Solomon, and Cauchy paths with direct
and aggregated requests, multiple rack layouts, machine/rack failures, and
insufficient helpers. Include callback/buffer lifetime regressions and cancellation
after partial work. Run the relevant existing code and storage test suites.

Acceptance: actual code implementations use the new interface, with no remaining
dependency on synchronous request computation or storage retrieval delays.

Stage 6 implementation: replica requests and redundant Reed-Solomon/Cauchy
requests use `RepairMode::direct`. Weighted rack contributions use
`RepairMode::aggregated`. Deferred computations own their factors and execution
settings by value; the Cauchy computation no longer captures `this`. The encoding
lookup used to calculate its factors remains synchronous. Existing heap-owned
workspace allocations stay stable as the workspace vector grows and survive
early repair exits until scheduler cleanup. Coding mathematics and helper
selection are unchanged.

Scheduling test doubles now copy requests and execute them on a worker after
collecting submissions. Additional tests execute saved callbacks after repair
has returned or thrown, cancel after partial computation and a later submission
exception, and exercise real codes through Recoverable with machine/rack
failures, multiple layouts, insufficient helpers, and repeated workspace use.

The default aggregation build passes 113 tests covering the code, Recoverable,
scheduler, and storage suites:

```sh
g++ -I. -std=c++23 -Wall -Wextra -O0 -g -mpclmul -mavx2 -fopenmp \
    src/recoverable.cpp src/delivery_scheduler.cpp \
    src/network_conditions/fluid_network_model.cpp \
    src/network_conditions/background_load.cpp \
    src/codes/lrc/replica_code.cpp \
    src/codes/reed_solomon/reed_solomon.cpp src/codes/reed_solomon/cauchy_rs.cpp \
    tests/test_lrc_decode.cpp tests/test_recoverable.cpp \
    tests/test_reed_solomon.cpp tests/test_cauchy_reed_solomon.cpp \
    tests/test_delivery_scheduler.cpp \
    tests/test_storage_conditions/test_storage_conditions.cpp \
    tests/test_storage_conditions/test_availability.cpp \
    -pthread -lgtest_main -lgtest -o /tmp/lrc-stage6-tests
/tmp/lrc-stage6-tests
```

A second build with `-DCRS_REDUNDANCY=2` and the two test sources
`tests/test_lrc_decode.cpp tests/test_recoverable.cpp` passes 35 tests, covering
the direct path and early completion with redundant submissions. Keep the same
production source list and other compiler flags.

The same 35 repair/integration tests also pass in the default aggregation mode
with `-fsanitize=address,undefined -fno-omit-frame-pointer`. Run that binary with
`ASAN_OPTIONS=detect_leaks=0` in this environment, as explained in stage 5. No
address or undefined-behavior errors were reported. `git diff --check` and a
warning-as-error syntax check of the updated scheduling tests also pass.

Outstanding callers are now confined to stage 7: benchmark configuration and
the benchmark configuration tests still use removed storage-delay APIs, the
old read signature, and temporary timing fields. The separate pre-existing
capacity-validation assertion/exception mismatch noted in stage 5 remains.

## Stage 7: Benchmarks, configuration, and documentation

### Changes

Update `benchmarks/utils.h`, `benchmarks/main.cpp`, and affected uses in
`benchmarks/reed_solomon.cpp`.

- Construct storage state, network topology/capacities, background model,
  selection policies, and scheduler separately.
- Expose machine/rack speeds, background distribution bounds, and seeds through
  the benchmark's configuration mechanism.
- Sample background once per trial outside the timed region; keep the scenario
  fixed during execution. Exclude reusable worker startup from measurements.
- Keep independent RNG streams so helper-selection calls do not change later
  background or failure samples. Record enough configuration to replay trials.
- Reuse sampled scenarios for paired comparisons when topology is the same.
  Do not assume an equal seed implies the same scenario when topology differs.
- Replace lognormal congestion reporting with actual bandwidth/background
  configuration and selected endpoint diagnostics where useful.
- Remove or replace the temporary serialization experiment: summing independently
  sampled fixed transfer delays no longer predicts completion times.
- If stage timing is retained, report input readiness, computation queue wait,
  computation duration, output delivery, and total request completion. Distinguish
  measured wall time from modeled network progress.
- Preserve compute-only benchmark meaning. Change its storage configuration or
  call sites only where required by the new APIs.
- Update benchmark configuration tests and `readme.md` with the model, units,
  defaults, lifetime contract, and reproducibility limits.

### Validation

Build all benchmarks; run small end-to-end smoke cases for each supported code,
with zero and nonzero background load. Verify reconstructed bytes and reported
configuration. Exercise parameter validation and rerun the full affected suite.

Acceptance: no references remain to removed delay classes/APIs, and benchmark
output accurately describes the network model being measured.

Stage 7 implementation: both benchmark executables now build against the new
storage and scheduler APIs. `benchmarks/main.cpp` constructs placement, network
topology, background load, endpoint selection, and reusable workers separately.
Each trial copies the topology and samples its background reservations before
timing. The sampled scenario is moved into the timed read; verification happens
afterward. The old serialization experiment has been removed. Reported repair
times are wall-clock measurements, with explicit descriptions of included and
excluded work.

Runtime options expose link speeds, background bounds, topology grouping,
repetitions, failure probabilities, and independent seeds for data, availability,
target selection, endpoint selection, and background sampling. Compile-time
defaults remain supported. End-to-end Cauchy runs are now available alongside
Reed-Solomon and replica. A shared code factory avoids duplicating construction
between the end-to-end and compute-only executables. Compute-only timing still
covers only decoding. `readme.md` documents units, defaults, lifecycle rules,
paired-scenario copying, and reproducibility limits.

Validation performed:

- `make benchmark` builds both executables; a separate build with
  `CRS_REDUNDANCY=2` also builds both.
- Default and redundant end-to-end builds each pass 12-trial smoke runs for
  all three codes at background bounds `[0, 0]` and `[0, 0.5]`, verifying every
  successful reconstruction. Both compute-only variants pass smoke runs.
- Seven invalid runtime configurations are rejected, and a fully unavailable
  cluster records expected failures instead of terminating the benchmark.
- The full test binary builds. With the two pre-existing capacity-validation
  tests excluded, 202 tests pass. The unfiltered run still aborts because
  `LinkCapacity::validate()` asserts where those tests expect an exception;
  that separate change awaits authorization outside this stage's file scope.
- Benchmark configuration tests pass under AddressSanitizer and
  UndefinedBehaviorSanitizer with leak checking disabled for this environment.
- No removed delay API or timing-field references remain in `src`, `benchmarks`,
  `tests`, or `readme.md`; historical migration notes above retain their context.

The remaining validation limitation is the capacity assertion/exception mismatch,
not an unmigrated caller. To reproduce the passing suite while that is pending:

```sh
make test TEST_ARGS='--gtest_filter=-FluidNetworkModelTest.RejectsInvalidConfigurationAndEndpoints:BackgroundLoadTest.RejectsInvalidBoundsAndCapacities'
```

## Staging, build, and completion rules

- Follow the seven stages above. Add Makefile source/test registration in the
  stage that introduces the relevant files if registration is not automatic.
- Stages 1-2 can be additive and preserve the existing full build. Stages 3-6
  migrate shared APIs; stage 3 also leaves benchmark callers for stage 7.
  These boundaries are work units, not a promise that every intermediate state
  builds every target. Run the independently migrated targets at each stage and
  track outstanding callers explicitly. Do not retain a second delay simulation
  solely to disguise incomplete migration. If separately buildable commits are
  required, combine the dependent migration stages at commit boundaries.
- Use apply_patch for repository changes. Keep functions small, separate
  abstraction layers, and avoid duplicating routing, bandwidth, or queue logic.
- Do not broaden this work into algebra changes, multi-repair sessions, disk
  simulation, packet-level congestion, or machine/rack failure events mid-repair.
- After stages 6-7, run the full affected test suite and benchmark smoke checks.
  Where supported, use sanitizers for the asynchronous lifetime/concurrency paths.
- Completion requires correct end-to-end repairs, deterministic engine tests,
  safe cancellation/error handling, and consistent documentation/configuration.
