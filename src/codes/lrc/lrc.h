#pragma once
#include "src/codes/erasure_code.h"

// Local parity precedes global parity. Both views borrow the code's parity IDs.
class LRC : public virtual ErasureCode
{
    size_t local_count;

protected:
    LRC(size_t data, size_t local, size_t global)
        : ErasureCode(data, local + global), local_count(local) {}

public:
    [[nodiscard]] virtual size_t num_local_shards() const noexcept { return local_count; }
    [[nodiscard]] virtual size_t num_global_shards() const noexcept { return num_parity_shards() - local_count; }

    [[nodiscard]] virtual std::span<const ShardId> get_local_shards() const noexcept
    {
        return get_parity_shards().first(num_local_shards());
    }

    [[nodiscard]] virtual std::span<const ShardId> get_global_shards() const noexcept
    {
        return get_parity_shards().subspan(num_local_shards());
    }
};
