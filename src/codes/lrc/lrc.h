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
    size_t symbol_size; // Symbol size in bytes; shard lengths must be a multiple.
} layout_info;

/**
 * Interface for Locally Repairable Codes (LRC). All LRCs in this library implement this interface.
 *
 * There are three important parameters of an LRC, the message length (k) and the code length (n) and the local
 * reconstruction cost (l). A (k, l, r) LRC splits a message into `k` data shards and computes `r` global parity
 * shards. Each shard is made of some number of  `symbols` of type `T`. For example, each symbol might be a byte
 * of type `uint8_t`, in which case an X byte  file will be coded into shards of size `X / k` (the last data shard
 * may be padded).
 *
 * As opposed to normal erasure codes, LRCs are specially designed to minimze the amount of reads when recovering
 * from the failure of a single shard. To do so, the `k` shards are divided into `l` groups, and for each group a
 * local parity shard is computed. When a single shard goes down, one only reads to read `k / l` shards to repair,
 * as opposed to the usual `k + r`.
 */
class LRC
{
protected:
    size_t workspace_size;
    uint16_t num_threads;

public:
    virtual ~LRC() = default;

    [[nodiscard]] virtual size_t num_data_shards() const noexcept = 0;
    [[nodiscard]] virtual size_t num_local_shards() const noexcept = 0;
    [[nodiscard]] virtual size_t num_global_shards() const noexcept = 0;

    // Counts agree with the shard-count getters; total parity is local + global.
    virtual layout_info get_layout_info() const noexcept = 0;

    // Requires the code's data/parity shard counts, equally sized shard buffers,
    // and byte lengths divisible by symbol_size. Input padding is initialized.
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
        size_t target_shard,
        std::span<const shard> received_data,
        std::span<const shard> received_parity,
        std::span<std::byte> output) const = 0;

    // Reconstructs target_shard into zero-initialized output. Requests helpers through a callback
    // that promptly schedules delivery and returns true, or returns false for
    // an unavailable shard. Invalid requests and scheduling errors may throw.
    // Each accepted request produces one arrival unless delivery fails and the
    // queue closes. Requests use valid shard IDs other than the target.
    // Invoke the callback serially during this call only; do not retain it.
    // Submissions stay open during repair: track accepted requests rather than
    // waiting for end-of-input. Return failure if insufficient helpers exist.
    // Success means output is reconstructed; output is unspecified on failure.
    // All decoding workers finish before return. The caller finalizes delivery
    // on return or exception and keeps shard buffers alive until then.
    [[nodiscard]] virtual decode_status repair(
        size_t target_shard,
        std::shared_ptr<ShardQueue> arrivals,
        std::span<std::byte> output,
        std::function<bool(size_t)> request_shard) const = 0;
};
