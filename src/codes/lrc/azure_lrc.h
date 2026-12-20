#pragma once
#include "lrc.h"
#include "src/codes/linear_code.h"

/**
 * The (12, 2, 2) LRC introduced in "Erasure Coding in Windows Azure Storage".
 */
class AzureLRC : public LRC, public LinearCode
{
public:
    AzureLRC(uint16_t num_threads);
    [[nodiscard]] size_t minimum_distance() const noexcept override { return 4; }
    [[nodiscard]] std::vector<ShardId> local_helpers(ShardId target) const override;
    layout_info get_layout_info() const noexcept override;
    void encode(
        std::vector<std::span<std::byte const>> const &data_shards,
        std::vector<std::span<std::byte>> const &parity_shards) const override;
    [[nodiscard]] decode_status decode(
        ShardId target_shard,
        std::span<const shard> received_data,
        std::span<const shard> received_parity,
        std::span<std::byte> output) const override;
    [[nodiscard]] virtual decode_status repair(
        const RepairSession &session) const override;
};
