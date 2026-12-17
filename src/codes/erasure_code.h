#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <functional>
#include <span>
#include <vector>
#include "src/repair_response.h"

struct RepairContext;

enum class decode_status : bool
{
    success,
    failure,
};

typedef struct layout_info
{
    size_t num_parity_shards;
    size_t num_data_shards;
    size_t pad_to; // Positive byte multiple to which each shard length must be padded.
} layout_info;

/**
 * Common interface for erasure codes, including replication, Reed-Solomon,
 * and locally repairable codes. Implementations define their shard layout
 * and provide encoding, decoding, and repair operations on byte buffers.
 */
class ErasureCode
{
protected:
    uint16_t num_threads;

public:
    virtual ~ErasureCode() = default;

    [[nodiscard]] virtual size_t num_data_shards() const noexcept = 0;
    [[nodiscard]] virtual size_t num_local_shards() const noexcept = 0;
    [[nodiscard]] virtual size_t num_global_shards() const noexcept = 0;

    // Counts agree with the shard-count getters; total parity is local + global.
    virtual layout_info get_layout_info() const noexcept = 0;

    // Requires the code's data/parity shard counts, equally sized shard buffers,
    // and byte lengths divisible by pad_to. Input padding is initialized.
    // Output buffers are zero initialized by the caller and must not overlap inputs
    // or each other. On return, parity has been written and all workers finished.
    virtual void encode(std::vector<std::span<std::byte const>> const &data_shards, std::vector<std::span<std::byte>> const &parity_shards) const = 0;

    // Reconstruct from available helpers without requesting or waiting for data.
    // IDs use the layout's data-first numbering (local and global parity follow).
    // Helpers must be distinct, exclude the target, and have output-sized buffers.
    // Output must be zero initialized and must not overlap helper storage.
    // Implementations select sufficient helpers; extra helpers are allowed.
    // Return failure for invalid helpers, unsupported targets, or insufficient
    // information. All decoding work finishes before return.
    [[nodiscard]] virtual decode_status decode(
        ShardId target_shard,
        std::span<const shard> received_data,
        std::span<const shard> received_parity,
        std::span<std::byte> output) const = 0;

    // Choose healthy helpers and submit work through the active scheduler.
    // The caller owns the session and provides zeroed, shared output storage.
    // Wait for the final computation before returning success. The caller
    // cancels any redundant work when repair returns or throws.
    [[nodiscard]] virtual decode_status repair(
        ShardId target_shard, const RepairContext &context) const = 0;
};
