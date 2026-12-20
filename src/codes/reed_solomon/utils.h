#pragma once
#include <vector>
#include <span>
#include <algorithm>
#include <utility>
#include "src/codes/erasure_code.h"
#include "src/codes/utils.h"
#include "src/repair_response.h"
#include "src/algebra/matrix.h"

inline decode_status validate_decode_inputs(
    ShardId target_shard, std::span<shard const> received_data,
    std::span<shard const> received_parity, size_t shard_size,
    layout_info const &layout)
{
    const size_t k = layout.num_data_shards;
    if (target_shard.id >= k || received_data.size() + received_parity.size() < k ||
        layout.pad_to == 0 || shard_size % layout.pad_to != 0)
        return decode_status::failure;
    std::vector<bool> seen(k + layout.num_parity_shards, false);
    for (auto const &s : received_data)
    {
        if (s.shard_id.id >= k || s.shard_id == target_shard || seen[s.shard_id.id] || (s.shard_size && !s.data()) || s.shard_size != shard_size)
            return decode_status::failure;
        seen[s.shard_id.id] = true;
    }
    for (auto const &s : received_parity)
    {
        if (s.shard_id.id < k || s.shard_id.id >= seen.size() || seen[s.shard_id.id] || (s.shard_size && !s.data()) || s.shard_size != shard_size)
            return decode_status::failure;
        seen[s.shard_id.id] = true;
    }
    return decode_status::success;
}

// Compute weights that reconstruct target directly from exactly k distinct
// helpers, excluding target. encoding(parity_index, data_id) returns the field
// coefficient for that data shard; parity_index is the shard ID minus k.
// Returned weights preserve helper order and combine residual formation with
// reconstruction, so no shard-sized residual buffers are needed.
template <typename Encoding>
std::vector<uint8_t> compute_fused_coefficients(
    ShardId target, size_t k, std::span<const ShardId> helpers,
    const Encoding &encoding)
{
    std::vector<ShardId> parity;
    std::vector<ShardId> available_data;
    for (const auto source : helpers)
    {
        if (source.id < k)
            available_data.push_back(source);
        else
            parity.push_back(source);
    }
    const auto missing_data = get_missing_ids(available_data, k);

    // A contains only the selected parity equations for missing data.
    MatrixGF256 missing_matrix(missing_data.size());
    for (size_t row = 0; row < parity.size(); ++row)
        for (size_t col = 0; col < missing_data.size(); ++col)
            missing_matrix(row, col) = encoding(parity[row].id - k, missing_data[col].id);
    const auto inverse = missing_matrix.inv();
    const size_t target_row = std::find(missing_data.begin(), missing_data.end(), target) - missing_data.begin();
    const auto weights = inverse.get_row(target_row);

    // target = d * parity XOR (d * B) * available_data, where d is
    // the target row of A^-1. Preserve the request/input order of helpers.
    std::vector<uint8_t> coefficients(helpers.size(), 0);
    size_t parity_index = 0;
    for (size_t i = 0; i < helpers.size(); ++i)
    {
        if (helpers[i].id >= k)
            coefficients[i] = weights[parity_index++];
        else
            for (size_t p = 0; p < parity.size(); ++p)
                coefficients[i] ^= GF256::mult(weights[p], encoding(parity[p].id - k, helpers[i].id));
    }
    return coefficients;
}
