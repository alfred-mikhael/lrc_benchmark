#pragma once

#include <compare>
#include <cstddef>
#include <functional>

// Explicitly access .id for array indexing and coding arithmetic. These types
// intentionally provide no implicit conversions to integers or to other IDs.
struct RackId
{
    size_t id;
    auto operator<=>(const RackId &) const = default;
};

struct MachineId
{
    size_t id;
    auto operator<=>(const MachineId &) const = default;
};

struct ExtentId
{
    size_t id;
    auto operator<=>(const ExtentId &) const = default;
};

struct ShardId
{
    size_t id;
    auto operator<=>(const ShardId &) const = default;
};

struct RequestId
{
    size_t id;
    auto operator<=>(const RequestId &) const = default;
};

// Assigned by a scheduler, independently of caller-supplied RequestId values.
// Values must not be reused for another operation when that scheduler is reused.
struct OperationId
{
    size_t id;
    auto operator<=>(const OperationId &) const = default;
};

// Shard IDs are local to an extent; machine IDs are local to a rack.
struct ShardAddress
{
    ExtentId extent_id;
    ShardId shard_id;
    auto operator<=>(const ShardAddress &) const = default;
};

struct MachineLocation
{
    RackId rack_id;
    MachineId machine_id;
    auto operator<=>(const MachineLocation &) const = default;
};

struct ShardAddressHash
{
    size_t operator()(const ShardAddress &address) const noexcept
    {
        const auto extent = std::hash<size_t>{}(address.extent_id.id);
        const auto shard = std::hash<size_t>{}(address.shard_id.id);
        return extent ^ (shard + 0x9e3779b9U + (extent << 6) + (extent >> 2));
    }
};
