#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <functional>
#include <span>
#include <vector>
#include "src/repair_response.h"

class RepairSession;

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
    size_t data_count;
    std::vector<ShardId> shard_ids;

protected:
    uint16_t num_threads;

    ErasureCode(size_t data, size_t parity) : data_count(data), shard_ids(data + parity)
    {
        for (size_t i = 0; i < shard_ids.size(); ++i)
            shard_ids[i] = ShardId{i};
    }

public:
    virtual ~ErasureCode() = default;

    // Any d - 1 erasures are recoverable for minimum distance d.
    // Without a known distance, assume no guaranteed erasure recovery.
    [[nodiscard]] virtual size_t minimum_distance() const noexcept { return 1; }

    [[nodiscard]] virtual size_t num_data_shards() const noexcept { return data_count; }
    [[nodiscard]] virtual size_t num_parity_shards() const noexcept { return shard_ids.size() - data_count; }

    // IDs are in encoding order, with data first and parity immediately after.
    // Both views borrow storage from this code until assignment or destruction.
    [[nodiscard]] virtual std::span<const ShardId> get_data_shards() const noexcept
    {
        return std::span(shard_ids).first(data_count);
    }

    [[nodiscard]] virtual std::span<const ShardId> get_parity_shards() const noexcept
    {
        return std::span(shard_ids).subspan(data_count);
    }

    // Counts agree with the shard-count getters.
    virtual layout_info get_layout_info() const noexcept = 0;

    // Requires the code's data/parity shard counts, equally sized shard buffers,
    // and byte lengths divisible by pad_to. Input padding is initialized.
    // Output buffers are zero initialized by the caller and must not overlap inputs
    // or each other. On return, parity has been written and all workers finished.
    virtual void encode(std::vector<std::span<std::byte const>> const &data_shards, std::vector<std::span<std::byte>> const &parity_shards) const = 0;

    // Reconstruct from available helpers without requesting or waiting for data.
    // IDs use the layout's data-first numbering followed by parity.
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

    // Reconstruct the session target into its zeroed output. Wait for the
    // final computation before returning. Session teardown cancels extra work.
    [[nodiscard]] virtual decode_status repair(const RepairSession &session) const = 0;
};
