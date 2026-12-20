#include "linear_code.h"
#include <algorithm>

LinearCode::LinearCode()
    : generator(num_data_shards() + num_parity_shards(), num_data_shards())
{
    for (size_t i = 0; i < num_data_shards(); ++i)
        generator(i, i) = 1;
}

std::vector<uint8_t> LinearCode::reconstruction_coefficients(
    ShardId target, std::span<const ShardId> helpers) const
{
    const auto &matrix = generator_matrix();
    if (target.id >= matrix.num_rows() || helpers.empty() || helpers.size() >= matrix.num_rows())
        return {};
    std::vector<bool> seen(matrix.num_rows());
    seen[target.id] = true;
    for (auto id : helpers)
    {
        if (id.id >= seen.size() || seen[id.id])
            return {};
        seen[id.id] = true;
    }

    // Solve G[helpers]^T * weights = G[target]^T. A local repair may
    // determine the target without spanning the full data space.
    const size_t count = helpers.size();
    MatrixGF256 work(matrix.num_cols(), count + 1);
    for (size_t row = 0; row < work.num_rows(); ++row)
    {
        for (size_t i = 0; i < count; ++i)
            work(row, i) = matrix(helpers[i].id, row);
        work(row, count) = matrix(target.id, row);
    }

    std::vector<size_t> pivots;
    for (size_t col = 0; col < count; ++col)
    {
        const size_t row = pivots.size();
        size_t pivot = row;
        while (pivot < work.num_rows() && !work(pivot, col))
            ++pivot;
        if (pivot == work.num_rows())
            continue;
        pivots.push_back(col);
        const auto scale = GF256::inv(work(pivot, col));
        for (size_t j = col; j <= count; ++j)
        {
            std::swap(work(row, j), work(pivot, j));
            work(row, j) = GF256::mult(work(row, j), scale);
        }
        for (size_t i = 0; i < work.num_rows(); ++i)
        {
            const auto factor = work(i, col);
            if (i == row || !factor)
                continue;
            for (size_t j = col; j <= count; ++j)
                work(i, j) ^= GF256::mult(factor, work(row, j));
        }
    }
    for (size_t i = pivots.size(); i < work.num_rows(); ++i)
        if (work(i, count))
            return {};
    std::vector<uint8_t> weights(count);
    for (size_t i = 0; i < pivots.size(); ++i)
        weights[pivots[i]] = work(i, count);
    return weights;
}

bool LinearCode::valid_partial_inputs(std::span<const std::span<const uint8_t>> inputs,
                                      std::span<const uint8_t> coefficients, size_t bytes) const
{
    const auto alignment = get_layout_info().pad_to;
    return inputs.size() == coefficients.size() && alignment && bytes % alignment == 0 &&
           std::ranges::all_of(inputs, [bytes](auto input) { return input.size() == bytes; });
}

decode_status LinearCode::partial_decode(std::span<const std::span<const uint8_t>> inputs,
                                         std::span<const uint8_t> coefficients,
                                         std::span<uint8_t> output) const
{
    if (!valid_partial_inputs(inputs, coefficients, output.size()))
        return decode_status::failure;
    if (!inputs.empty() && !output.empty())
        GF256::fma_avx2(output, inputs, coefficients, num_threads);
    return decode_status::success;
}
