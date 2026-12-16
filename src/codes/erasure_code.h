#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <functional>
#include <span>
#include <vector>
#include "src/shard_queue.h"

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

    // Reconstructs target_shard into zero-initialized output. locate_shard exposes
    // placement for grouping helpers by rack. schedule_rack_request checks availability,
    // accepts a copy of the request, then computes after modeled input arrival.
    // False means at least one source is unavailable and nothing was scheduled.
    // True means accepted, not computed. Requests must meet RepairRequest's
    // preconditions. Validation/submission errors may throw immediately; worker
    // failures close arrivals and are reported by scheduler cleanup.
    // Each accepted request produces one arrival unless delivery fails or is
    // cancelled. Requests use valid shard IDs other than the target.
    // is_shard_available checks availability without scheduling. Placement and
    // availability remain fixed during repair. Invoke callbacks serially during
    // this call only; do not retain them.
    // Submissions stay open during repair: track accepted requests rather than
    // waiting for end-of-input. Return failure if insufficient helpers exist.
    // Success means output is reconstructed; output is unspecified on failure.
    // All decoding workers finish before return. The caller finalizes delivery
    // on return or exception. The code owns aggregation buffers as workspace;
    // their allocations must survive repair returning/throwing until the
    // enclosing read_shard finishes delivery cleanup. Only their computation
    // callbacks may modify them before publication; afterward leave their bytes
    // unchanged until delivery cleanup finishes. Completions borrow
    // const views of these buffers, with the request ID identifying each result.
    // Computation closures must own their coefficients and other local metadata
    // by value. Do not capture repair stack variables by reference. Keep the code
    // object and its workspace alive until cleanup completes, and do not begin
    // another repair using that workspace before then.
    [[nodiscard]] virtual decode_status repair(
        ShardId target_shard,
        std::shared_ptr<ShardQueue> arrivals,
        std::span<std::byte> output,
        RackRequestScheduler schedule_rack_request,
        ShardLocator locate_shard,
        std::function<bool(ShardId)> is_shard_available) const = 0;
};
