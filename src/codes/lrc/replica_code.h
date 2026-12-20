#pragma once
#include "src/codes/linear_code.h"

class ReplicaCode : public LinearCode
{
private:
    size_t num_replicas;

public:
    ReplicaCode(uint16_t num_threads, size_t num_replicas);
    [[nodiscard]] size_t minimum_distance() const noexcept override { return num_replicas; }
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
