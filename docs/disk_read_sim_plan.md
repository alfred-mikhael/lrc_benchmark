# Disk read simulation implementation plan

## Agreed model

Model one top-level read or repair at a time. Helper disk reads proceed
independently, including multiple inputs on the same machine. There is no disk
queue or shared disk bandwidth. A complete input is read before its network
transfer starts; local inputs also incur disk delay. Computed outputs incur no
additional disk read.

Each machine has an arithmetic throughput mean and variance. Throughput uses
decimal kilobytes per microsecond (kB/us, 1 kB = 1,000 bytes); variance uses
(kB/us)^2. Network speeds remain in kilobits per microsecond (kb/us), so these
units must not be interchanged. APIs accept byte counts and return a chrono
duration in microseconds.

Sample throughput from a lognormal distribution and divide kilobytes by the
sample. Given arithmetic mean m and variance v, the underlying normal parameters
are sigma^2 = log(1 + v/m^2) and mu = log(m) - sigma^2/2. Zero variance means
constant throughput. The profile {0, 0} disables disk delay. Enabled profiles
require finite positive mean and finite nonnegative variance. Disabled and
zero-byte reads consume no random samples.

StorageConditions owns a dedicated mutable disk RNG, independently seeded from
availability. Its const sampling method changes only random state, not topology
or configuration. Concurrent sampling on the same conditions object is not
supported. Copies preserve both RNG states. Reproducibility requires the same
sampling order and standard-library implementation; equal seeds do not promise
equal wall-clock timings.

The initial model omits fixed access latency, caching, disk queuing, and streaming
overlap between reading an input and sending it.

## Phase 1: Configuration and sampling

Scope: src/storage_conditions.h and storage-condition tests.

- Add default-zero disk_read_mean and disk_read_var fields to machine_info,
  preserving existing machine_info{true} construction.
- Keep the validation and shared get_disk_read_delay(machine, bytes, RNG)
  helper in storage_conditions.h; do not create a separate disk module.
- Validate profiles before inserting machines or racks, including construction.
  Failed validation must leave existing topology unchanged.
- Add an optional disk seed after the existing availability seed in the
  StorageConditions constructor. Use 47 as the standalone default, distinct
  from the existing availability default of 42.
- Add get_disk_read_delay(location, bytes) const, which looks up the machine
  and delegates to the helper. Keep the raw machine accessor private because
  callers no longer need it for sampling.
- Reject nonfinite or nonpositive sampled throughput and unrepresentable delay.
  Later scheduling code must also check clock-deadline representability.
- Test units, off/zero-byte behavior, constant speed, lognormal parameters,
  seeded replay, RNG independence, invalid profiles and unknown locations.

Acceptance: callers can sample disk durations without changing read_shard's
signature. Existing storage behavior is unchanged until later phases integrate
the sampler. No actual sleeping or scheduling changes belong to this phase.

## Phase 2: Scheduler disk completion events

Scope: src/delivery_scheduler.h, src/delivery_scheduler.cpp, and scheduler tests.

- Accept one disk duration per input and validate counts and durations.
- Record request acceptance time and maintain pending input reads ordered by
  completion deadline, with stable tie ordering.
- Start each input transfer at its disk completion, including local transfers.
  Keep inputs pending until transfer completion, so computation still waits
  for every input.
- Process elapsed disk deadlines chronologically: advance the network to each
  event before introducing its transfers, then advance to current time. Avoid
  advancing past unprocessed disk events or backdating new submissions.
- Wait interruptibly for the earliest disk or network event; do not sleep in
  input submission or occupy repair workers with disk waits.
- Account for pending reads in session completion; discard them on cancellation
  and reset their state before scheduler reuse. Check deadline overflow.
- Test ordering, independent overlap, local reads, computation dependencies,
  cancellation, reuse, and zero-delay compatibility with deterministic delays.

Keep this phase buildable by providing zero-delay behavior for existing callers
until phase 3 supplies sampled durations.

## Phase 3: Healthy reads and repair inputs

Scope: src/recoverable.h, src/recoverable.cpp, and Recoverable tests.

- Keep read_shard's existing signature; sample through StorageConditions.
- For a healthy read, sample using the stored shard's actual byte count and
  wait for a positive duration before returning its borrowed span. No network
  transfer is needed. Validate conversion to the steady-clock deadline.
- For repair requests, check all helper availability before sampling. Sample
  each input in request order and pass durations to the scheduler.
- Do not charge unavailable helpers or computed outputs for disk reads.
- Update API comments and test healthy-read delay and repaired-data correctness.
  Use generous tolerances for wall-clock assertions, not exact elapsed times.

## Phase 4: Benchmark presets

Scope: benchmarks/utils.h, benchmarks/main.cpp, and benchmark option tests.

- Add --disk-read off|slow|med|fast, defaulting to off. Centralize profiles:
  slow represents enterprise HDD, med SATA SSD, and fast enterprise NVMe SSD.
- Research documented sequential-read throughput suitable for the shard workload
  before assigning means. Cite the sources. Label unmeasured variance as a
  simulation assumption rather than a hardware measurement.
- Add --disk-seed with a default independent of existing benchmark seeds
  (BENCHMARK_SEED + 5), and pass it to StorageConditions construction.
- Apply profiles when constructing machines; report preset, mean, variance,
  units, and disk seed. Reject unknown presets and invalid configuration.
- Collect original healthy-shard spans through a copy of StorageConditions so
  setup reads do not advance the measured conditions' disk RNG.
- Include disk reading/sampling in measured repair time. Keep setup and worker
  startup outside timing. Existing trials continue to target failed shards;
  healthy-read semantics are verified in tests.
- Preserve compute-only benchmark behavior.

## Phase 5: Documentation and integration validation

Scope: readme.md and affected integration tests.

- Document CLI defaults, profile sources, units, assumptions, independent helper
  reads, RNG ownership, and wall-clock scheduling overhead for fast disks.
- Run affected suites and small benchmark smoke cases for all presets and code
  types. Verify repaired bytes and printed configuration.
- Keep builds and test execution within two CPU cores and 4 GB RAM.
- Do not change coding algorithms, algebra, or unrelated files.

Phase 1 adds the configuration and sampler only; phases 2 through 5 remain
separate implementation work.

## Phase 1 implementation status

Implemented configuration, validation, shared sampling, and the const
StorageConditions sampling method. Existing aggregate initializers and
constructor calls retain disabled disk simulation by default.

Validation: all 16 storage, availability, and disk sampling tests pass in a
standalone build with -Wall -Wextra -Werror. This includes seven new tests.
git diff --check also passes. Scheduler, Recoverable, and benchmark integration
have not been implemented or tested in this phase.
