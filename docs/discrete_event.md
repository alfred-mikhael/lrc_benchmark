# Transition to a discrete event simulator
As we add disk-read events, and if we add more substantial modelling of background flows, it makes sense to transition to a discrete event simulator in order to handle everything in a clean way. As a benefit, this will also get rid of latency added by a limited thread pool during rack aggregation, and it should make the simulation much faster. We will defer dynamic background traffic for now.

`Simulation` runs the single-threaded event loop. It owns the simulated clock, the network model, and a priority queue of future events ordered by time and then by `EventId`. `DeliveryScheduler` accepts requests, tracks operations, and keeps a separate FIFO of ready repair responses. Each `Operation` manages the progress of one repair or computation.

Code implementations will use `DeliveryScheduler` to submit `RequestParameters` and receive responses through `network_wait()` and `network_try()`. Codes should be responsible for choosing helpers and aggregation machines. Shared utilities for checking availability, resolving input buffers and machine locations, and selecting aggregation machines can go in `src/codes/utils.h`. `DeliveryScheduler` creates the operation and schedules its initial events through `Simulation`. Events inspect the operation phase to schedule follow-up work.

`network_wait()` will return a ready repair response if there is one. Otherwise, it will drive the main event loop, advancing to either `NetworkConditions.next_event()` or the next queued event, whichever comes first. Disk-read completions initiate network transfers. Network completions may make a response ready or allow a computation to start. At a given timestamp, we will complete network events before processing queued events, and use `EventId` to order tied events within the queue. Network predictions must be reconsidered whenever active transfers change.

`network_wait()` can return without a response when there are no queued events and no pending network events. This means there is no pending work, not that the session is closed; the caller may submit more requests afterward. `network_try()` will only check for ready repair responses. It will not process events or advance simulated time.

Computations will run synchronously on the host. Say we process a computation event at time `t`: we will time it and enqueue a completion event at `t + d`, where `d` is the measured duration. We can then process intermediate events before handling the completion. The result only becomes available at the completion event, which may publish a response or initiate an output transfer. Independent computations on the same simulated machine may overlap; we will not model CPU queues or concurrency limits.

Codes will also schedule their decode computations through the scheduler, so timing is handled centrally. Usually this is a single `decode` operation, but codes which do incremental decoding can schedule an `incremental_decode` operation whenever needed. Events which occur during decoding must still be processed at their simulated times. Scheduling a request or computation will return an `OperationId`, and `network_wait(OperationId)` will wait for that operation to succeed or fail. `EventId` is only used to order internal events. The caller is responsible for enforcing dependencies between computations.

Requests, pending operations, and delivered results share the allocations they use. Leaving pending inputs unchanged and only using ready data is the responsibility of the code. Scheduler checks for data readiness are a stretch goal. Failed computations will schedule failure events to notify the caller. We will allow fixed computation durations to be supplied instead of measured durations for deterministic tests. The scheduler will expose `Simulation::now()`, so callers can measure repair latency through the final decode completion. Wall-clock runtime will be measured separately.

## Design questions and answers

### 1. Should future events and ready responses use separate queues?

The existing `ShardQueue` is a FIFO of completed `RepairResponse`s. Its ordering answers “which response was published first?” A simulation event queue answers a different question: “which scheduled event happens next in simulated time?” Renaming the existing queue does not provide that ordering.

For example, a disk completion at time 100 might be enqueued before a computation completion at time 20. A FIFO would process them in the wrong order. Future events need a priority queue or ordered container keyed by simulated timestamp, with a sequence number or another explicit rule to resolve equal timestamps deterministically. An event at the front of this queue is not necessarily ready for the decoder: it may represent a disk read that starts a transfer, or a computation that starts an output transfer.

Ready responses have already completed their required work and can remain in a separate FIFO. This is especially useful when the decoder is busy: the simulator can process events and accumulate responses without letting the decoder consume them before its computation finishes. Code implementations receive responses through `DeliveryScheduler` without accessing the simulation queue.

Should we adopt these two separate containers? If one thread owns all simulation state, the future-event queue does not need blocking or locking. A blocking queue may still be useful for host worker communication if we retain asynchronous computation, but that is a separate responsibility.

### Answer:
Yes, we should maintain two separate containers. `Simulation` manages the priority queue directly. `DeliveryScheduler` owns the ready FIFO.

### 2. How does measured computation become a simulated completion?

If a computation starts at simulated time `t` and takes measured duration `d`, should its completion be scheduled at `t + d`? Host thread-pool queueing must not delay its simulated start, otherwise the current worker-limit artifact remains.

A simple initial approach is to execute the computation synchronously, measure its duration, and enqueue its simulated completion. Its result must remain unavailable until that event is processed. Other events between `t` and `t + d` can then be processed, allowing computations on different simulated machines to overlap even though the host executes them sequentially.

If we retain a host thread pool, how do we prevent the simulator from advancing past a completion whose duration is still unknown? Separately, should simulated machines have unlimited compute capacity, or their own CPU queues and concurrency limits? These limits should be independent of the number of host workers. Can computation durations be injected for deterministic tests?

### Answer
Let's stick to a single threaded computation. You are right about the scheduling, say we are processing a computation event at time `t`, we will time it and enqueue a completion event at time `t + d`, where `d` is the measured time. Then we can handle intermediate events before handling the completion event where we publish. 

Independent computations on the same simulated machine should overlap for the sake of simplicity. We will not model CPU queues or concurrency limits.

### 3. What happens while the decoder consumes simulated time?

Should advancing the scheduler by a decode duration process every intervening event? For example, if decoding occupies time 10–20 and a disk read completes at 12, its transfer must start at 12 and share bandwidth during the remaining interval. Advancing the network directly to 20 before handling the disk completion would produce incorrect timing.

An operation such as `advance_by(duration)` could process intervening events and collect ready responses while keeping the decoder busy until the interval ends. Which computation regions should callers measure? Timing all of `repair()` would also include time spent driving the simulator, so the measurement boundaries need to be explicit.

### Answer 
Yes, we should process every intervening event. A good idea is to have the code schedule computation events and have them handled centrally. Usually, this is just a single `decode` operation, but codes which want to do incremental decoding can schedule an `incremental_decode` operation whenever they need.

### 4. What are the exact receive and termination semantics?

Should `network_wait()` process internal events until a repair response is ready, rather than return after any network event? A helper transfer completion may only trigger aggregation and have nothing to deliver to the decoder yet.

Should `network_try()` process events due at the current simulated time before checking for a response? It should not advance to a future timestamp if it is intended to preserve non-waiting receive semantics.

How do we distinguish “nothing ready,” “no pending work,” and “submissions closed”? The current repair contract keeps submissions open during repair and tracks accepted requests rather than waiting for end-of-input. The new interface needs to support that behavior without blocking indefinitely when no work can produce another response.

### Answer
`network_wait` will process internal events until a repair response is ready, if there is not already a ready repair response. `network_try` should only check if there are pending repair responses, and return if there are any.

We need to check both the event queue and `NetworkConditions.next_event()`. If neither has pending work, `network_wait` can return without a response. This does not close the session, since the caller may submit another request afterward.

### 5. Who resolves repair requests and owns the session?

The existing scheduling callback does more than enqueue work: `Recoverable::schedule_repair_request()` checks source availability, resolves input buffers and machine locations, and selects an aggregation machine. Where will these responsibilities live if the callback is removed?

Would a small injected repair-session interface be sufficient, exposing request submission, response reception, and simulated-time advancement? This would let code implementations request repairs without constructing disk or network events or owning scheduler lifecycle management.

### Answer
We can put these utilities (checking source availability, resolving input buffers and machine locations, and aggregation machine selection) into `src/codes/utils.h`. Codes should be responsible for choosing these things themselves. Use one `RequestParameters` structure for all modes. We do not need each code to construct events; this can be done inside of `DeliveryScheduler::request`.

### 6. How do network predictions and background traffic interact with events?

`NetworkConditions` already supports explicit time advancement without reading the wall clock. Taking the minimum of its next predicted completion and the next queued event fits that model. The prediction must be reconsidered whenever active transfers change, since a new transfer can change bandwidth sharing and completion times.

What ordering should apply when a network completion and a scheduler event have the same timestamp? How should immediate local or zero-byte transfers be handled? Dynamic background traffic also needs an explicit model: the current background-load sampling API only permits sampling while no transfers are active.

### Answer
Let's defer dynamic background traffic for now. At the same timestamp, we will complete network events first. Computation events might depend on network events, so this also avoids dependency issues. Within the event queue, we can give each event an `EventId` which acts as a sequence number, and then process tied events by order of event id.

### 7. Which lifecycle and reporting guarantees must the migration preserve?

How should cancellation discard future events while preserving buffer lifetimes, and how should computation failures reach the caller? If host workers remain, cleanup must still wait for them before releasing borrowed buffers or callback state.

Which API reports simulated repair latency, separately from the simulator's wall-clock runtime? Tests should verify exact timestamps using fixed computation durations, including equal-time events, events during decoding, local transfers, cancellation, and failures.

### Answer 
Each pending operation keeps its dependencies alive. Published results retain their own buffers independently of the scheduler. Failed computations should still schedule a completion event, but one that indicates that the computation failed.

The scheduler should forward the time reported by `Simulation::now()`. Repair latency is the difference between the simulated request start and the final decode completion. Wall-clock runtime should be entirely separate.

## Completion and ownership contracts

### Submission and identity

Use one `DeliveryScheduler::request(RequestParameters)` entry point. Named factories set the mode and the scheduler validates the combination of fields at submission.

| Factory | Pending inputs at acceptance | Result |
|---|---|---|
| `RequestParameters::direct` | One per helper, transferred to reconstruction | Direct shards or computed outputs |
| `RequestParameters::aggregated` | One per helper, transferred to the aggregation machine | Computed outputs after transfer to reconstruction |
| `RequestParameters::computation` | None, even when the callback uses local input buffers | Outcome only |

Standalone computations require a callback and no network placement. Only repair requests need helper locations and disk sampling. A zero-helper repair still publishes a response.

Use the returned `OperationId` to correlate successful responses, failures, cancellations and ID waits. Remove caller-assigned `RequestId`. Codes that need helper metadata should index it by the returned ID. `EventId` orders internal events only.

### Computation results and timing

`Computation` returns `bool`. A decoder adapter returns `decode(...) == decode_status::success`. Aggregation returns true on success. False and exceptions both cause failure at simulated completion. An exception pointer is optional diagnostic information. Use `Operation::Phase` as the sole source of state, including in retained outcomes. Remove `OperationStatus`.

Include disk reads, network transfers, reconstruction coefficient and decoding matrix calculations, rack aggregation, final XOR and decoding in simulated latency. Schedule coefficient work before the computations that depend on it. Rack aggregation is already timed by `ComputationEvent` and must be counted only once. Exclude helper selection, placement lookup, buffer allocation and simulator bookkeeping. Keep unrelated work free to overlap.

Both `network_wait` overloads and `Simulation::process_next_event()` are non-reentrant. An event can schedule follow-up work. A callback must return before the simulator advances again.

### Waiting for decode completion

Scheduling a decode and waiting for a repair response are different operations. For example, say all helpers arrive at time 10, and decoding takes 5 time units. The decode callback executes on the host while processing time 10, but the caller must not report success until the completion event at time 15. `network_wait()` alone does not express this, since the decode completion need not produce another repair response.

We will keep `network_wait()` for receiving the next ready repair response, and add `network_wait(OperationId)` for waiting for a particular operation. Each accepted request or scheduled computation returns an `OperationId`. One operation may produce several internal events, each with its own `EventId`. We will not add waiting by arbitrary event type.

Waiting by operation ID means waiting for its final outcome, rather than just the event which starts the computation. In the example above, the wait returns at time 15. For a repair request, success means its repair response is ready, including any required output transfer. Waiting for one operation still processes unrelated events and leaves their repair responses available in the ready queue.

The scheduler will retain terminal operation status for the session. Waiting for an operation which has already completed returns its recorded outcome without advancing time. An ID wait observes status; it does not consume a repair response from the FIFO. `network_wait()` and `network_try()` consume repair responses once. Operation IDs must not silently refer to different operations when the scheduler is reused. Unknown or expired IDs should report an error, rather than drive the event loop indefinitely.

Independent computations may overlap, but incremental decode operations which read or modify the same decoder state have dependencies. If one operation completes at time 15, an operation which uses its result must not start before time 15, even though the host has already written the result. Enforcing this is the caller's responsibility: it can wait for the prerequisite to complete successfully before scheduling dependent work.

### Buffer ownership and publication

Each resolved `RequestParameters` object has one `shard_size` in bytes for every input and output. Inputs use `std::shared_ptr<const uint8_t[]>` and outputs use `std::shared_ptr<uint8_t[]>`. Each allocation must cover the declared size. Both `DirectShardResponse` and `AggregateResponse` carry that size so decoders can check it against their destination. Construct spans only for computation and decoding. For a subrange, use an aliasing shared pointer to its first byte. The backing allocation must stay at a stable address. A pointer to a span alone cannot keep its bytes alive.

- Requests carry input pointers in `shard_ids` order. The scheduler owns active operations. Transfer handlers and running computations keep them alive. Queued events hold weak references.
- Each direct shard retains its source. Computed responses retain their output allocations and release their dependency on inputs. Copying a span alone does not extend its lifetime.
- A deferred computation must capture by value the shared pointers for every buffer and any decoder state it uses, including data from earlier responses. Keep outputs alive until simulated publication. Leave pending inputs unchanged and read results only after successful completion.
- Release completed work independently of the scheduler lifetime. Terminal records keep only the operation ID, status, completion time and error. The last dependent object releases the allocation.

As a stretch goal, `DeliveryScheduler` could keep track of which data is ready and throw an error if a computation is scheduled with data which is not ready. This is not required for the initial implementation.

### Immediate events, failures, and tests

A queued event may initiate a local or zero-byte transfer which completes at the current timestamp. We should drain those network completions before processing the next queued event, consistent with the network-first rule.

Failed computations reach the caller through failure events. Enforcing dependencies, including not using the output of a failed computation, is the caller's responsibility. Scheduler checks could help with this as part of the data-readiness stretch goal.

Processing a failure event records a failed outcome for its operation. An ID wait returns that failure instead of waiting for a success event which will never arrive. Receiving the next repair response must also surface repair failures, so a caller using only the response interface does not lose them. `RepairReception` holds a successful `RepairResponse` or the failed or cancelled `OperationOutcome`. An empty optional from `network_wait()` means the queue is empty and no work remains.

On individual failure or cancellation, record the terminal phase once. Cancel that operation's flows through `Simulation` and `NetworkConditions`, remove their handlers, and recalculate bandwidth for surviving flows at the current time. Suppress undelivered completions belonging to that operation. Before selecting the next timestamp, discard invalid events at the queue head. A discarded disk event at time 500 must never advance the clock after failure at time 20. Expired events retain no operation buffers.

Session cancellation discards pending events and transfers and marks unfinished operations as cancelled. Already published responses remain readable, matching the existing scheduler behavior. There are no scheduler workers to join. Discarding pending events and callbacks releases their references. Published responses may outlive the scheduler. If an ID remains pending but neither the event queue nor the network has work, report an inconsistent operation state instead of treating it as success.

For deterministic tests, we will allow fixed computation durations to be supplied instead of measured durations. This lets us check exact simulated timestamps without depending on host execution speed.

## Architecture

| Component | Responsibilities |
|---|---|
| `Simulation` | Own the clock, event sequence, future-event queue and `NetworkConditions`. Advance time, execute events and dispatch completed transfers. |
| `DeliveryScheduler` | Own the session and its `Simulation`. Accept requests, sample disk delays, assign operation IDs, track active operations, retain terminal outcomes and publish ready responses. |
| `Operation` | Own immutable request metadata and buffers. Track pending inputs and enforce phase transitions. Remain independent of simulation and event types. |

Only `DeliveryScheduler` knows when a caller's wait is satisfied. It asks `Simulation` to process one step at a time. The engine has no knowledge of repair requests, erasure codes, operation IDs or response types.

```mermaid
flowchart TD
    Code[Code implementation] -->|Submit or wait| Scheduler[DeliveryScheduler]
    Scheduler -->|Sample disk delays| Storage[StorageConditions]
    Scheduler -->|Create and track| Op[Operation]
    Scheduler -->|Schedule initial events and drive waits| Sim[Simulation]
    Sim --> Queue[Future events ordered by time and ID]
    Sim --> Network[NetworkConditions]
    Queue -->|Next event| Sim
    Network -->|Completed flow IDs| Sim
    Sim -->|Execute due event or transfer completion| Event[Event]
    Event -->|Advance one operation| Op
    Event -->|Schedule work or initiate transfer| Sim
    Op -->|Report terminal result once| Scheduler
    Scheduler --> Status[Outcomes by operation ID]
    Scheduler --> Ready[Ready response FIFO]
    Scheduler -->|Return outcome or response| Code
```

### Simulation interface

- `now()` reads the current simulated time without advancing it.
- `schedule_event<EventType>(time, ...)` assigns the next `EventId` and inserts an event into the private priority queue. Reject times before `now()`.
- `initiate_transfer(...)` starts a flow at `now()` and associates it with a completion handler. The engine tracks handlers by `FlowId`. Completion times can change, so the engine never queues a predicted completion as a fixed-time event.
- `cancel_transfer(id)` removes the handler and the active or undispatched flow without advancing time.
- `process_next_event()` advances to the next event or transfer completion and returns whether work was processed. It never waits on the host clock.

An event implements `execute(Simulation&)`. It updates the operation through controlled methods and inspects `phase()` to decide what to schedule. `input_received()` returns void and only updates state. `DeliveryScheduler` checks the initial phase at acceptance so requests with no pending inputs need no synthetic input notification. Events use public interfaces without friend access.

### Completion dispatch and publication

The initiating event supplies a transfer handler that retains the operation and identifies the input or output being transferred. `Simulation` registers it before draining even an immediate completion. Remove the handler from the flow table before invoking it so a handler can safely start another transfer. The last input can trigger computation or direct delivery. Output completion makes the result ready.

An operation reports its terminal result once to its owning scheduler. The scheduler records the outcome, publishes any repair response or repair failure to the FIFO, and removes the active operation. Standalone computations produce only an outcome. Keep the link back to the scheduler non-owning. On cancellation, discard pending events and transfer handlers before releasing the active operations and session state.

### Session lifecycle and healthy reads

`DeliveryScheduler::start(NetworkConditions network, const StorageConditions &storage)` takes an idle network at its initial simulated time. The scheduler borrows `storage` for the session, so the caller must keep it alive until the session ends. Sampling through the original object preserves the disk random generator's state across sessions.

Each successful `start()` resets the simulation clock to `TimePoint{}` and expires the previous session's operation outcomes. Event and operation IDs continue increasing across sessions. The final simulated time remains available after completion or cancellation until the next successful start.

Healthy reads use a direct request with the source machine as the reconstruction machine. The read incurs disk delay and the local transfer completes immediately. Callers must supply a network containing that machine, even for healthy reads. Update benchmark setup and tests that currently pass an empty network.

### Event execution and disk timing

Each queued `Event` carries an immutable timestamp and ID. `Simulation` advances the clock before dispatch. The event identifies the transition to perform, and the operation owns the state used by that transition.

| Event | Action at its scheduled time |
|---|---|
| `DiskReadEvent` | Complete one input read and initiate its transfer through `NetworkConditions`. |
| `ComputationEvent` | Run the computation using the operation’s measured or fixed duration and schedule its completion, including any exception. |
| `ComputationCompletionEvent` | Record failure or make the result available. For a successful repair, initiate any required output transfer or publish the response. |

At request acceptance, `DeliveryScheduler` calls `StorageConditions::get_disk_read_delay` once per helper read, in request order, using its source machine and byte count. Code implementations select helpers and supply input locations and shared pointers. They never sample disk delays. The scheduler schedules each `DiskReadEvent` at the same request acceptance time plus that input's delay. A zero delay makes the event due immediately.

Transfers start directly from the events above. There is no `NetworkRequestEvent`. The event loop uses `NetworkConditions::next_event()` to predict the next transfer completion and drains completed flows before executing another queued event.

### Event ordering and waits

Before advancing time, dispatch any already completed flows. Otherwise, compare `NetworkConditions::next_event()` with the earliest queued timestamp and advance the clock and network together to the earlier time. Dispatch network completions first on ties. Process a single queued event when no network completions take precedence. Drain immediate transfers before the next queued event, and recompute predictions after every change to active flows.

Both waits check their return condition before calling `process_next_event()` and again after each step. If no work remains, a response wait returns empty. An ID wait for a still-pending operation reports inconsistent state.

`network_wait()` returns as soon as a response becomes ready, even if more events are due at the same simulated time. For example, if two disk reads finish at time 10 and the first produces a local response, the caller can consume it and cancel the second read before its event runs. An intervening `network_try()` only checks the ready FIFO. It never runs the second event.

### Operation state machine

```mermaid
stateDiagram-v2
    [*] --> Pending: Accepted and assigned OperationId
    Pending --> WaitingForInputs: Pending helper reads
    Pending --> ReadyToPublish: No pending inputs or computation
    ReadyToPublish --> Succeeded: Publish response
    Pending --> ReadyToCompute: Local computation or zero-helper computation
    WaitingForInputs --> WaitingForInputs: Disk or input transfer completes
    WaitingForInputs --> ReadyToPublish: All inputs ready, no computation
    WaitingForInputs --> ReadyToCompute: Last input received, computation required
    ReadyToCompute --> Computing: ComputationEvent executes
    ReadyToCompute --> Cancelled: Cancel
    Computing --> Cancelled: Callback cancels operation
    Computing --> AwaitingCompletion: Execute callback and determine duration
    AwaitingCompletion --> Failed: Failure event at t + d
    AwaitingCompletion --> Succeeded: Success event, no output transfer needed
    AwaitingCompletion --> WaitingForOutput: Success event, output transfer needed
    WaitingForOutput --> Succeeded: Output transfer completes
    Pending --> Cancelled: Cancel
    WaitingForInputs --> Cancelled: Cancel
    AwaitingCompletion --> Cancelled: Cancel
    WaitingForOutput --> Cancelled: Cancel
    Succeeded --> [*]
    Failed --> [*]
    Cancelled --> [*]
```

`Computing` is synchronous host execution at a fixed simulated time. No other scheduler action runs during that callback. `AwaitingCompletion` is the simulated interval during which other events can run. Successful repair operations publish a response; standalone decode operations record their completion status. Terminal outcomes remain available even after their internal events have been removed. Execution errors in input or output handling must also terminate the affected operation as failed; the diagram shows the normal path and the measured computation failure path.

## Implementation steps

**Migration dependency.** Keep the implementation stages separate. Intermediate stages may be nonfunctional. Stage 2 removes the workers, stage 2.5 unifies operation handling, stage 3 completes session handling, and stage 4 replaces blocking `ShardQueue::wait_pop()` calls with scheduler receives. Avoid running callers that still wait on the old queue after worker removal.

1. **Define events, operations, and ownership.** Add the ordered event container, internal `EventId`, public `OperationId`, and operation outcome records. Define the two wait overloads and keep `network_try()` as a ready-response check. Retain shared owners of the actual storage allocations. Add a duration provider which measures callbacks normally and supplies fixed durations in tests; callbacks still execute in both cases.

   **Stage 1.5.** Extract the clock, event queue and event ID generation into `Simulation`. Change event dispatch to `execute(Simulation&)` and extract `Operation`.

2. **Integrate network progression.** Replace scheduler workers and blocking deadlines with `process_next_event()`. Consume one completion at a time through `NetworkConditions::pop_completed_flow()`. Have `DeliveryScheduler` sample delays and schedule one `DiskReadEvent` per input. Have disk events initiate transfers and completion handlers update the operation phase. Test ordering, changing bandwidth predictions and immediate transfers through the public engine interface.

   **Stage 2.5. Unify operation state, submission and cancellation.**

   1. Keep state in `Operation`. Events and transfer handlers decide what runs next using `Simulation`.
   2. Make `input_received()` update state only. Initialize zero-transfer work as ready to compute or publish, including computations with local buffers.
   3. Use `Operation::Phase` for both active state and terminal outcomes.
   4. Submit repairs and local computations through `DeliveryScheduler::request(RequestParameters)`.
   5. Provide named direct, aggregated and computation factories. Validate resolved parameters before accepting work.
   6. Assign one `OperationId` per accepted request. Correlate repair responses and failures with this ID.
   7. Return a boolean from each computation. Publish false and exceptions as failures at simulated completion.
   8. Retain outcomes for ID waits. Keep the repair FIFO independent so an ID wait consumes no response.
   9. Fail or cancel a single operation once. Release its resources and preserve unrelated work.
   10. Cancel active and completed but undispatched flows, remove handlers and recompute surviving bandwidth.
   11. Skip expired events before advancing time. Use weak references so distant deadlines cannot retain cancelled buffers.
   12. Reject recursive waits and simulation steps. Callbacks may enqueue follow-up events.
   13. Measure each callback once, including rack aggregation. Apply the computation timing boundaries above to coefficient, matrix, XOR and decode work during caller migration. Defer optimization until correctness is verified.

3. **Complete session handling and verify computation overlap.** Add session-wide cancellation that preserves published results. Verify simultaneous computations, intermediate repair arrivals, dependent computation waits and session reuse. Independent simulated computations may overlap even on the same machine.

4. **Migrate the repair and decode callers.** Update `ErasureCode`, its implementations, and `Recoverable` to submit `RequestParameters` through the scheduler and use its receive interface. Route healthy reads through the scheduler and update callers to provide a configured network. Put shared request-resolution utilities in `src/codes/utils.h`, with their storage and placement dependencies supplied explicitly. Schedule final and incremental decode computations centrally, and wait for prerequisite operation IDs before scheduling dependent work. Update buffer ownership and report simulated latency through final decode completion, separately from wall-clock runtime.

5. **Verify the migration and remove obsolete plumbing.** Replace timing-sensitive scheduler tests with fixed-duration cases covering event ordering, overlapping computation, events during decode, local transfers, waits for already completed operations, failures, cancellation, and session reuse. Preserve data-correctness coverage for direct and aggregated repairs. Remove scheduler worker queues and blocking arrival plumbing once no callers need them; keep unrelated queue users intact. Defer performance optimization until after correctness verification, if needed at all. Dynamic background traffic, simulated CPU limits, and data-readiness enforcement remain outside this migration.
