#pragma once
#include "src/codes/erasure_code.h"

class ReplicaCode : public ErasureCode
{
private:
    size_t num_replicas;
    // Persists through delivery cleanup after repair returns or throws.
    mutable std::unique_ptr<uint8_t[]> repair_buffer;

public:
    ReplicaCode(uint16_t num_threads, size_t num_replicas);
    [[nodiscard]] size_t num_data_shards() const noexcept override;
    [[nodiscard]] size_t num_local_shards() const noexcept override;
    [[nodiscard]] size_t num_global_shards() const noexcept override;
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
        ShardId target_shard,
        std::shared_ptr<ShardQueue> arrivals,
        std::span<std::byte> output,
        RackRequestScheduler schedule_rack_request,
        ShardLocator locate_shard,
        std::function<bool(ShardId)> is_shard_available) const override;
};
