#pragma once
#include "src/codes/erasure_code.h"
#include "src/algebra/matrix.h"

/**
 * Cauchy Reed Solomon erasure code. Almost the same as the standard Reed-Solomon coding, but
 * elemenets of GF(2^w) are represented as w-bit vectors, and multiplication by constant is
 * represented by a w x w GF(2) matrix. This replaces GF(2^w) operations by GF(2) operations.
 *
 * Data is split into shards as in RS codes. Additionally, each shard is broken into `num_strips`
 * strips, each of which is divided into `w` packets. We view each packet as a collection of the
 * i-th bits of each byte in the strip. That is, we imagine we have reordered the data in each
 * strip to have all the 0th bits next to each other, then all the 1st bits, 2nd bits, and so on.
 * This means that computed parity will *not* match the RS code.
 */
class CauchyReedSolomonCode : public ErasureCode
{
private:
    // number of data points
    uint8_t k;
    // number of parity points
    uint8_t r;
    uint8_t w;
    uint8_t num_strips;
    MatrixGF2 enc;
    // Pointees remain valid through delivery cleanup, even after an early return.
    mutable std::vector<std::unique_ptr<uint8_t[]>> repair_buffers;

    void init_enc_matrix();

public:
    CauchyReedSolomonCode(uint8_t k, uint8_t r, uint8_t w, uint8_t num_strips, uint16_t num_threads);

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
        ShardId target_shard,
        std::span<const shard> received_data,
        std::span<const shard> received_parity,
        std::span<std::byte> output) const override;

    // Output must be zeroed. With redundancy, batch raw helpers by rack and
    // decode the first k arrivals. Without redundancy, aggregate one weighted
    // target contribution per rack. Direct requests compute at reconstruction;
    // aggregated requests compute at a selected rack-local helper. Workspace
    // allocations remain stable across submissions. Do not reuse or destroy the
    // code until scheduler cleanup finishes, including after repair fails.
    [[nodiscard]] decode_status repair(
        ShardId target_shard,
        std::shared_ptr<ShardQueue> arrivals,
        std::span<std::byte> output,
        RackRequestScheduler schedule_rack_request,
        ShardLocator locate_shard,
        std::function<bool(ShardId)> is_shard_available) const override;
};
