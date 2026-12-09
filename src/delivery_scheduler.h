#pragma once

#include "network_conditions/network_conditions.h"
#include "repair_queue.h"
#include "shard_queue.h"
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <vector>

// Transfers helper data, runs repair computations, and delivers their results
// through a ShardQueue. Handles one read or repair at a time.
//
// Call start(), submit requests, then call finish_scheduling() before decoding.
// Call wait() to let all work finish, or cancel_and_wait() if decoding ends early.
// Do not call these methods concurrently.
//
// The scheduler does not own the data buffers. Keep them and any objects borrowed
// by callbacks alive until wait() or cancel_and_wait() returns or throws. Wait
// for the decoder to finish using delivered buffers before reusing them.
class DeliveryScheduler
{
public:
    // Starts one network thread and the requested number of reusable repair
    // workers. Count must be positive. Workers share a queue across all machines;
    // this is a global concurrency limit, not a per-machine CPU model. With more
    // than one worker, computation callbacks may run concurrently and must not
    // mutate shared state without synchronization. Construct before timing.
    explicit DeliveryScheduler(size_t repair_worker_count = 2);
    // Stops pending work and waits for all running computations; does not throw.
    ~DeliveryScheduler();
    DeliveryScheduler(const DeliveryScheduler &) = delete;
    DeliveryScheduler &operator=(const DeliveryScheduler &) = delete;

    // Begins a read or repair using a copy of the supplied network. Configure
    // links and sample background load beforehand; no transfers may be pending.
    // Supply a fresh, open queue. Only this scheduler may push into it.
    // Call wait() or cancel_and_wait() for the previous read before starting again.
    void start(std::shared_ptr<ShardQueue> arrivals, NetworkConditions network);

    // Starts work for one rack without waiting for its result. Each entry in
    // sources and inputs corresponds to the same entry in request.shard_ids.
    //
    // For direct requests, send inputs to reconstruction and compute there.
    // For aggregated requests, supply a helper in request.rack_id: inputs go to
    // that helper, which computes before sending its outputs to reconstruction.
    //
    // Copies the request and buffer views, but not the underlying bytes. Invalid
    // request structure throws here. Unknown machines and errors during execution
    // are reported by wait() or cancel_and_wait().
    void schedule_rack_request(RepairRequest request,
                               std::vector<MachineLocation> sources,
                               std::vector<std::span<const uint8_t>> inputs,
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
        std::vector<std::span<const uint8_t>> inputs;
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
