#include "encoded_extent.h"
#include <algorithm>
#include <limits>
#include <stdexcept>

namespace
{
    size_t divide_round_up(size_t value, size_t divisor)
    {
        return value / divisor + (value % divisor != 0);
    }
}

EncodedExtent::EncodedExtent(const ErasureCode &code, size_t extent_size, DataInitializer initialize)
{
    const auto layout = code.get_layout_info();
    if (!extent_size || !layout.num_data_shards || !layout.pad_to)
        throw std::invalid_argument("Extent size, data shard count and padding must be positive");
    const auto units = divide_round_up(divide_round_up(extent_size, layout.num_data_shards), layout.pad_to);
    if (units > std::numeric_limits<size_t>::max() / layout.pad_to)
        throw std::length_error("Shard size overflow");
    shard_size_ = units * layout.pad_to;

    std::vector<std::span<const std::byte>> data;
    std::vector<std::span<std::byte>> parity;
    auto allocate = [this] {
        auto &buffer = shards_.emplace_back(std::make_shared<std::byte[]>(shard_size_));
        return std::span(buffer.get(), shard_size_);
    };
    for (size_t i = 0; i < layout.num_data_shards; ++i)
    {
        auto buffer = allocate();
        const auto count = std::min(extent_size, shard_size_);
        if (initialize && count) initialize(buffer.first(count));
        extent_size -= count;
        data.push_back(buffer);
    }
    for (size_t i = 0; i < layout.num_parity_shards; ++i)
        parity.push_back(allocate());
    code.encode(data, parity);
}
