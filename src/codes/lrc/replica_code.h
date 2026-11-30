#include "lrc.h"

class ReplicaCode : public LRC
{
private:
    size_t num_replicas;

public:
    ReplicaCode(size_t workspace_size, uint16_t num_threads, size_t num_replicas);
    [[nodiscard]] size_t num_data_shards() const noexcept override;
    [[nodiscard]] size_t num_local_shards() const noexcept override;
    [[nodiscard]] size_t num_global_shards() const noexcept override;
    layout_info get_layout_info() const noexcept override;
    void encode(
        std::vector<std::span<std::byte const>> const &data_shards,
        std::vector<std::span<std::byte>> const &parity_shards) const override;
    [[nodiscard]] std::optional<RepairDAG> plan_repair(
        size_t shard_number,
        size_t shard_size,
        std::span<const size_t> unavailable_shards) const override;

    [[nodiscard]] virtual decode_status repair(
        const RepairDAG &plan,
        std::shared_ptr<ShardQueue> arrivals,
        std::span<std::byte> output) const override;
};