#pragma once

#include "identifiers.h"
#include "network_conditions/network_conditions.h"
#include "shard_queue.h"
#include <exception>
#include <optional>
#include <variant>

enum class OperationStatus
{
    pending,
    succeeded,
    failed,
    cancelled
};

// Retain terminal records for the session, independently of response consumption.
// A failed outcome carries its exception; pending outcomes have no completion time.
struct OperationOutcome
{
    OperationId id;
    OperationStatus status = OperationStatus::pending;
    std::optional<NetworkConditions::TimePoint> completed_at;
    std::exception_ptr error;
};

// Successful requests carry a response. Failed or cancelled requests carry their
// outcome instead. An optional<RepairReception> with no value means no ready work
// (try) or no pending work (wait), never successful completion of an operation.
using RepairReception = std::variant<RepairResponse, OperationOutcome>;
