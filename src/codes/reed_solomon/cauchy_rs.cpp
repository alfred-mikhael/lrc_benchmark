#include "src/logging.h"
#include "cauchy_rs.h"
#include "utils.h"
#include "src/algebra/bitwise.h"
#include <stdexcept>
#include <algorithm>
#include <cassert>
#include <memory>
#include <vector>

namespace
{
    using std::span;
    // void expand_gf2w_rpack(uint8_t a, uint8_t w, MatrixGF2 &out, std::pair<size_t, size_t> coord)
    // {
    //     assert(w * coord.second + w - 1 < out.num_cols());
    //     for (uint8_t col = 0; col < w; col++)
    //     {
    //         out(coord.first, w * coord.second + col) = GF256::mult(a, 1u << col);
    //     }
    // }
    void expand_gf2w_cpack(uint8_t a, uint8_t w, MatrixGF256 &out, std::pair<size_t, size_t> coord)
    {
        assert(w * coord.first + w - 1 < out.num_rows());
        for (uint8_t row = 0; row < w; row++)
        {
            uint8_t mask = 0;
            for (uint8_t col = 0; col < w; col++)
            {
                auto prod = GF256::mult(a, 1u << col);
                mask |= ((prod >> row) & 1u) << col;
            }
            out(w * coord.first + row, coord.second) = mask;
        }
    }
    // Accumulate corresponding strips from several shards into one output strip.
    void accumulate_strip(span<uint8_t> output, span<span<uint8_t const> const> input,
                          MatrixGF256 const &matrix, size_t output_shard,
                          span<size_t const> input_shards, uint8_t w)
    {
        assert(w > 0 && w <= 8);
        assert(input.size() == input_shards.size());
        assert(output.size() % w == 0);
        assert(w * output_shard + w <= matrix.num_rows());

        const size_t packet_size = output.size() / w;
        std::vector<span<uint8_t const>> involved;
        involved.reserve(input.size() * w);
        for (size_t row = 0; row < w; ++row)
        {
            auto destination = output.subspan(row * packet_size, packet_size);
            size_t source_start = 0;
            for (; input.size() - source_start >= 2; source_start += 2)
            {
                involved.clear();
                for (size_t source = source_start; source < source_start + 2; source++)
                {
                    const auto mask = matrix(w * output_shard + row, input_shards[source]);
                    for (size_t col = 0; col < w; ++col)
                    {
                        if (mask & (1u << col))
                            involved.push_back(input[source].subspan(col * packet_size, packet_size));
                    }
                }
                if (!involved.empty())
                    xor_avx2(destination, involved);
            }
            for (; source_start < input.size(); source_start++)
            {
                involved.clear();
                const auto mask = matrix(w * output_shard + row, input_shards[source_start]);
                for (size_t col = 0; col < w; ++col)
                {
                    if (mask & (1u << col))
                        involved.push_back(input[source_start].subspan(col * packet_size, packet_size));
                }
                if (!involved.empty())
                    xor_avx2(destination, involved);
            }
        }
    }

    // Apply the target coefficients to this rack's packets, preserving strip layout.
    void aggregate_rack(span<const span<const uint8_t>> inputs, span<uint8_t> output,
                        span<const uint8_t> coefficients, uint8_t w,
                        size_t num_strips, uint16_t num_threads)
    {
        MatrixGF256 masks(w, inputs.size());
        std::vector<size_t> columns(inputs.size());
        for (size_t i = 0; i < inputs.size(); ++i)
        {
            columns[i] = i;
            expand_gf2w_cpack(coefficients[i], w, masks, {0, i});
        }
        const size_t strip_size = output.size() / num_strips;
#pragma omp parallel for num_threads(num_threads)
        for (size_t strip = 0; strip < num_strips; ++strip)
        {
            const size_t begin = strip * strip_size;
            std::vector<span<const uint8_t>> strips;
            strips.reserve(inputs.size());
            for (const auto input : inputs)
                strips.push_back(input.subspan(begin, strip_size));
            accumulate_strip(output.subspan(begin, strip_size), strips, masks, 0, columns, w);
        }
    }


}

CauchyReedSolomonCode::CauchyReedSolomonCode(
    uint8_t k, uint8_t r, uint8_t w, uint8_t num_strips, uint16_t num_threads)
    : ErasureCode(k, r), w(w), num_strips(num_strips), enc(size_t{r} * w, size_t{k})
{
    assert(num_strips > 0);
    assert(num_threads > 0);
    assert(k > 0 && r > 0 && k + r <= 256);
    if (w != 8)
        throw std::logic_error("Currently only supported for w=8");
    this->num_threads = num_threads;
    init_enc_matrix();
}

void CauchyReedSolomonCode::init_enc_matrix()
{
    const auto k = num_data_shards();
    const auto r = num_parity_shards();
    for (uint8_t i = 0; i < r; i++)
    {
        for (uint8_t j = 0; j < k; j++)
        {
            auto prod = GF256::inv((k + i) ^ (j));
            generator(k + i, j) = prod;
            expand_gf2w_cpack(prod, w, enc, {i, j});
        }
    }
}

layout_info CauchyReedSolomonCode::get_layout_info() const noexcept
{
    // Each strip contains w equally sized byte packets.
    return {num_parity_shards(), num_data_shards(), size_t{w} * num_strips};
}

// encoding happens for each strip independently
// each entry of the encoding matrix is a bitmask which should be
// applied across all packets in a strip simultaneously.
void CauchyReedSolomonCode::encode(
    std::vector<std::span<std::byte const>> const &data_shards,
    std::vector<std::span<std::byte>> const &parity_shards) const
{
    const auto k = num_data_shards();
    const auto r = num_parity_shards();
    assert(data_shards.size() == k && parity_shards.size() == r);
    assert(data_shards[0].size() % (size_t{w} * num_strips) == 0);
    const size_t shard_size = data_shards[0].size();
    const size_t strip_size = shard_size / num_strips;
    const size_t packet_size = strip_size / w;
#pragma omp parallel for num_threads(num_threads)
    for (size_t s = 0; s < num_strips; ++s)
    {
        const size_t strip_start = s * strip_size;
        std::vector<span<const uint8_t>> inputs;
        inputs.reserve(k * w);
        for (const auto source : data_shards)
            for (size_t col = 0; col < w; ++col)
                inputs.push_back(to_uint8_span(source).subspan(strip_start + col * packet_size, packet_size));
        std::vector<uint8_t> coefficients(inputs.size());
        for (size_t p = 0; p < r; ++p)
            for (size_t row = 0; row < w; ++row)
            {
                // Binary weights select packets from the existing bit-matrix
                // layout; applying field coefficients to whole strips differs.
                for (size_t source = 0; source < k; ++source)
                    for (size_t col = 0; col < w; ++col)
                        coefficients[source * w + col] = (enc(w * p + row, source) >> col) & 1u;
                auto output = to_uint8_span(parity_shards[p]).subspan(strip_start + row * packet_size, packet_size);
                GF256::fma_avx2(output, inputs, coefficients);
            }
    }
}

decode_status CauchyReedSolomonCode::decode(
    ShardId target_shard,
    std::span<const shard> received_data,
    std::span<const shard> received_parity,
    std::span<std::byte> output) const
{
    EC_LOG("DEBUG", "event=decode_begin code=CauchyReedSolomonCode target=" << target_shard.id << " bytes=" << output.size());
#ifndef NDEBUG
    for (const auto &input : received_data)
        EC_LOG("DEBUG", "event=decode_input kind=data shard=" << input.shard_id.id << " bytes=" << input.shard_size);
    for (const auto &input : received_parity)
        EC_LOG("DEBUG", "event=decode_input kind=parity shard=" << input.shard_id.id << " bytes=" << input.shard_size);
#endif
    if (validate_decode_inputs(target_shard, received_data, received_parity,
                               output.size(), get_layout_info()) == decode_status::failure)
        return decode_status::failure;
    if (output.empty())
        return decode_status::success;
    const auto k = num_data_shards();
    // Prefer available data, then select only the parity equations needed.
    received_parity = received_parity.first(k - received_data.size());
    std::vector<ShardId> helpers;
    std::vector<span<const uint8_t>> inputs;
    helpers.reserve(k);
    inputs.reserve(k);
    for (const auto sources : {received_data, received_parity})
        for (const auto &source : sources)
        {
            helpers.push_back(source.shard_id);
            inputs.push_back(to_uint8_span(source.view()));
        }
    const auto encoding = [k](size_t parity, size_t data) {
        return GF256::inv((k + parity) ^ data);
    };
    const auto coefficients = compute_fused_coefficients(target_shard, k, helpers, encoding);
    return partial_decode(inputs, coefficients, to_uint8_span(output));
}

decode_status CauchyReedSolomonCode::partial_decode(
    std::span<const std::span<const uint8_t>> inputs,
    std::span<const uint8_t> coefficients, std::span<uint8_t> output) const
{
    if (!valid_partial_inputs(inputs, coefficients, output.size()))
        return decode_status::failure;
    if (!inputs.empty() && !output.empty())
        aggregate_rack(inputs, output, coefficients, w, num_strips, num_threads);
    return decode_status::success;
}

decode_status CauchyReedSolomonCode::repair(const RepairSession &session) const
{
    const auto target_shard = session.target;
    EC_LOG("DEBUG", "event=repair_begin code=CauchyReedSolomonCode target=" << target_shard.id << " bytes=" << session.shard_size);
    const auto k = num_data_shards();
    auto requests = select_repair_requests(target_shard, k + num_parity_shards(),
        k + CRS_REDUNDANCY, session);
    if (validate_repair_inputs(target_shard, session.shard_size, get_layout_info(), requests) == decode_status::failure)
        return decode_status::failure;
    if (!session.shard_size)
        return decode_status::success;
    if (!session.output)
        return decode_status::failure;
    if constexpr (CRS_REDUNDANCY > 0)
    {
        std::vector<shard> data, parity;
        if (!receive_shards(session, std::move(requests), k, data, parity))
            return decode_status::failure;
        auto reconstruct = [this, target_shard, data = std::move(data), parity = std::move(parity),
                            output = session.output, bytes = session.shard_size](auto, auto) {
            return decode(target_shard, data, parity, {output.get(), bytes}) == decode_status::success;
        };
        return session.compute(std::move(reconstruct))
            ? decode_status::success : decode_status::failure;
    }

    const auto encoding = [k](size_t parity, size_t data) {
        return GF256::inv((k + parity) ^ data);
    };
    const auto make_computation = [width = w, strips = num_strips, threads = num_threads](std::vector<uint8_t> factors) -> Computation {
        return [width, strips, threads, factors = std::move(factors)](auto inputs, auto outputs) {
            aggregate_rack(inputs, outputs.front(), factors, width, strips, threads);
            return true;
        };
    };
    return repair_from_racks(k, encoding, make_computation,
        target_shard, std::move(requests), session);
}
