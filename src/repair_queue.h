#pragma once

#include "blocking_queue.h"
#include "repair_request.h"
#include <exception>
#include <functional>

struct RepairJob
{
    // Identifies the operation for logging and diagnostics.
    size_t operation_id;
    std::vector<std::span<const uint8_t>> inputs;
    std::vector<std::span<uint8_t>> outputs;
    // Own captured metadata by value. Workers invoke compute(inputs, outputs)
    // after popping, outside the queue lock, and report completion or failure.
    RepairComputation compute;
    // Supplied by the scheduler. The worker calls this exactly once after an
    // attempted computation, outside the queue lock: nullptr means success,
    // otherwise pass the captured computation exception. Must not throw.
    // Post completion to the scheduler; do not mutate network state here.
    // Captured state must outlive execution and avoid ownership cycles.
    std::function<void(std::exception_ptr)> on_complete = {};
};

// One scheduler producer, potentially multiple repair workers. The queue only
// transfers jobs; it does not execute callbacks or wait for input readiness.
using RepairQueue = BlockingQueue<RepairJob>;
