#pragma once
#include "src/codes/erasure_code.h"
#include "src/algebra/matrix.h"

/**
 * Reed Solomon erasure code using Cauchy matrix.
 */
class ReedSolomonCode : public ErasureCode
{
private:
    // number of data points
    uint8_t k;
    // number of parity points
    uint8_t r;
    MatrixGF256 enc;
    // Pointees remain valid through delivery cleanup, even after an early return.
    mutable std::vector<std::unique_ptr<uint8_t[]>> repair_buffers;

    void init_enc_matrix();
    decode_status repair_from_shards(
        size_t target_shard, std::vector<RepairRequest> requests, ShardQueue &arrivals,
        std::span<std::byte> output, const ScheduleRackRequest &schedule) const;
    decode_status repair_from_rack_contributions(
        size_t target_shard, std::vector<RepairRequest> requests, ShardQueue &arrivals,
        std::span<std::byte> output, const ScheduleRackRequest &schedule) const;

public:
    ReedSolomonCode(uint8_t k, uint8_t r, uint16_t num_threads);

    [[nodiscard]] size_t num_data_shards() const noexcept override;

    [[nodiscard]] size_t num_local_shards() const noexcept override;

    [[nodiscard]] size_t num_global_shards() const noexcept override;

    layout_info get_layout_info() const noexcept override;

    // parity shards should be initialized to 0
    void encode(
        std::vector<std::span<std::byte const>> const &data_shards,
        std::vector<std::span<std::byte>> const &parity_shards) const override;

    // Decode a missing data shard from at least k distinct helpers. Data and
    // parity lists must contain their respective shard IDs, exclude the target,
    // and have output-sized buffers that do not overlap the zeroed output.
    // Invalid IDs, counts, duplicates, or lengths return failure.
    [[nodiscard]] decode_status decode(
        size_t target_shard,
        std::span<const shard> received_data,
        std::span<const shard> received_parity,
        std::span<std::byte> output) const override;

    // Output must be zeroed. With redundancy, batch raw helpers by rack and
    // decode the first k arrivals. Without redundancy, aggregate one weighted
    // target contribution per rack. Workspace cannot be used concurrently.
    [[nodiscard]] decode_status repair(
        size_t target_shard,
        std::shared_ptr<ShardQueue> arrivals,
        std::span<std::byte> output,
        ScheduleRackRequest schedule_rack_request,
        LocateShard locate_shard,
        std::function<bool(size_t)> is_shard_available) const override;
};
