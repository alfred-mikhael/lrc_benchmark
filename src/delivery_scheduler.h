#pragma once

#include "network_conditions/network_conditions.h"
#include "operation.h"
#include "event.h"
#include "repair_queue.h"
#include "shard_queue.h"
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <queue>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <thread>
#include <vector>

// Transfers helper data, runs repair computations, and delivers their results
// through a ShardQueue. Handles one read or repair at a time.
//
// Call start(), submit requests, then call finish_scheduling() before decoding.
// Call wait() to let all work finish, or cancel_and_wait() if decoding ends early.
// Do not call these methods concurrently.
//
// Pending operations retain the shared buffers supplied with their requests.
// Keep other borrowed buffers and objects referenced by callbacks alive until
// wait() or cancel_and_wait() returns or throws. Wait for the decoder to finish
// using delivered buffers before reusing them.
class DeliveryScheduler
{
public:
    // Starts one network thread and the requested number of reusable repair
    // workers. Count must be positive. Workers share a queue across all machines;
    // this is a global concurrency limit, not a per-machine CPU model. With more
    // than one worker, computation callbacks may run concurrently and must not
    // mutate shared state without synchronization. Construct before timing.
    // Fixed durations are for deterministic simulated computation timing. They
    // do not skip callback execution or change the legacy worker loop's timing.
    explicit DeliveryScheduler(size_t repair_worker_count = 2,
                               std::optional<NetworkConditions::Clock::duration> computation_duration = std::nullopt);
    // Stops pending work and waits for all running computations; does not throw.
    ~DeliveryScheduler();
    DeliveryScheduler(const DeliveryScheduler &) = delete;
    DeliveryScheduler &operator=(const DeliveryScheduler &) = delete;

    // Discrete-event receive interface, declared here for the staged migration.
    // Implementations arrive with the event loop and operation completion stages;
    // existing callers must continue using ShardQueue until then.
    // Wait drives events until a response/failure is ready or no work remains.
    std::optional<RepairReception> network_wait();
    // Observe a terminal outcome without consuming a response. Unknown or expired
    // IDs are errors; repeated waits return the retained outcome without advancing.
    OperationOutcome network_wait(OperationId id);
    // Check ready responses only: never execute events or advance simulated time.
    std::optional<RepairReception> network_try();

    // Begins a read or repair using a copy of the supplied network. Configure
    // links and sample background load beforehand; no transfers may be pending.
    // Supply a fresh, open queue. Only this scheduler may push into it.
    // Call wait() or cancel_and_wait() for the previous read before starting again.
    void start(std::shared_ptr<ShardQueue> arrivals, NetworkConditions network);

    // Starts work for one rack without waiting for its result. Each entry in
    // sources and request.inputs corresponds to the same entry in request.shard_ids.
    //
    // For direct requests, send inputs to reconstruction and compute there.
    // For aggregated requests, supply a helper in request.rack_id: inputs go to
    // that helper, which computes before sending its outputs to reconstruction.
    //
    // Shares the request buffers without copying their contents. Invalid
    // request structure throws here. Unknown machines and errors during execution
    // are reported by wait() or cancel_and_wait().
    void schedule_rack_request(RepairRequest request,
                               std::vector<MachineLocation> sources,
                               MachineLocation reconstruction,
                               std::optional<MachineLocation> aggregation = std::nullopt);
    // Stops accepting new requests without waiting. Accepted work continues,
    // including output transfers after computation. The arrival queue closes
    // when that work finishes, so the decoder can detect the end of its input.
    void finish_scheduling();
    // Stops accepting requests and waits for all work to finish. Closes the
    // arrival queue and allows another read to start. If execution failed,
    // cleans up outstanding work before rethrowing the first error.
    void wait();
    // Stops the current read or repair. Discards pending transfers and queued
    // computations. Waits for every running computation and its completion
    // callback to finish. Closes the arrival queue; results already in it remain
    // readable. Allows another read to start and rethrows any execution error.
    void cancel_and_wait();

private:
    using Clock = NetworkConditions::Clock;
    using EventPtr = std::shared_ptr<Event>;
    struct LaterEvent
    {
        bool operator()(const EventPtr &left, const EventPtr &right) const
        {
            return std::tie(left->time, left->id) > std::tie(right->time, right->id);
        }
    };
    // Future events are separate from ready responses. Only the single-threaded
    // event loop will use this queue once the legacy workers are replaced.
    template <typename EventType, typename... Args>
    void schedule_event(Clock::time_point time, Args &&...args)
    {
        if (next_event_id_ == std::numeric_limits<size_t>::max())
            throw std::overflow_error("Event IDs exhausted");
        events_.push(std::make_shared<EventType>(time, Event::EventId{next_event_id_},
                                                 std::forward<Args>(args)...));
        ++next_event_id_;
    }
    std::shared_ptr<Event> pop_event();
    friend class SchedulerEventsTest_OrdersByTimeThenSubmissionAndDoesNotExecuteOnPop_Test;
    friend class SchedulerEventsTest_ClearDestroysEventsWithoutExecutingAndAllowsReuse_Test;
    struct ComputationResult
    {
        Clock::duration duration;
        std::exception_ptr error;
    };
    // Execute on the host and capture failures for publication at simulated
    // completion. A fixed duration overrides measurement, not execution.
    ComputationResult execute_computation(const std::function<void()> &callback) const;
    friend class ComputationDurationTest_FixedDurationExecutesAndCapturesFailures_Test;
    friend class ComputationDurationTest_MeasuredAndZeroDurationStillExecute_Test;
    const std::optional<Clock::duration> computation_duration_;
    enum class State
    {
        idle,
        accepting,
        draining,
        completed
    };
    enum class Phase
    {
        inputs,
        computation,
        computed,
        output,
        delivered
    };
    struct Operation
    {
        size_t id;
        RepairRequest request;
        std::vector<MachineLocation> sources;
        MachineLocation reconstruction;
        std::optional<MachineLocation> aggregation;
        size_t inputs_pending = 0;
        Phase phase = Phase::inputs;
    };
    struct Transfer
    {
        std::shared_ptr<Operation> operation;
        bool output;
    };

    void run(std::stop_token stop);
    void stop_workers();
    void run_repairs(std::stop_token stop);
    void process_session();
    void start_inputs(const std::shared_ptr<Operation> &operation);
    void queue_computation(const std::shared_ptr<Operation> &operation);
    void drain_transfers();
    void finish_computation(const std::shared_ptr<Operation> &operation);
    void publish(const std::shared_ptr<Operation> &operation);
    void discard_pending();
    void complete_session();
    void record_failure(std::exception_ptr failure);

    // Hold mutex_ when accessing scheduler state. Execute computation callbacks
    // without it so transfers can continue while a computation runs.
    std::mutex mutex_;
    std::priority_queue<EventPtr, std::vector<EventPtr>, LaterEvent> events_;
    size_t next_event_id_ = 0;
    std::condition_variable changed_;
    State state_ = State::idle;
    bool cancelled_ = false;
    std::exception_ptr error_;
    std::optional<NetworkConditions> network_;
    std::shared_ptr<ShardQueue> arrivals_;
    std::unique_ptr<RepairQueue> repairs_;
    std::deque<std::shared_ptr<Operation>> submissions_;
    std::vector<std::shared_ptr<Operation>> operations_;
    std::map<FlowId, Transfer> transfers_;
    size_t next_operation_id_ = 0; // Labels jobs for debugging.
    size_t queued_jobs_ = 0;
    size_t running_jobs_ = 0;

    // Keep threads last so their destructors join them before state is destroyed.
    std::jthread network_worker_;
    std::vector<std::jthread> repair_workers_;
};
