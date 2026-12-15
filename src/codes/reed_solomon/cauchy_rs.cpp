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
    void expand_gf2w_cpack(uint8_t a, uint8_t w, MatrixGF2 &out, std::pair<size_t, size_t> coord)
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
                          MatrixGF2 const &matrix, size_t output_shard,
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
                xor_avx2(destination, involved);
            }
        }
    }

    // Apply the target coefficients to this rack's packets, preserving strip layout.
    void aggregate_rack(span<const span<const uint8_t>> inputs, span<uint8_t> output,
                        span<const uint8_t> coefficients, uint8_t w,
                        size_t num_strips, uint16_t num_threads)
    {
        MatrixGF2 masks(w, inputs.size());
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

    void compute_residuals(span<shard const> data, span<shard const> parity,
                           MatrixGF2 const &enc, span<span<uint8_t>> residuals,
                           uint8_t num_data_shards, size_t num_strips, uint8_t w, uint16_t num_threads)
    {
        assert(parity.size() == residuals.size());
        assert(!residuals.empty());
        const size_t shard_size = residuals[0].size();
        const size_t strip_size = shard_size / num_strips;
        std::vector<size_t> input_shards;
        input_shards.reserve(data.size());
        for (auto const &source : data)
            input_shards.push_back(source.shard_id.id);
#pragma omp parallel for num_threads(num_threads)
        for (size_t s = 0; s < num_strips; ++s)
        {
            const size_t strip_start = s * strip_size;
            std::vector<span<uint8_t const>> inputs;
            inputs.reserve(data.size());
            for (auto const &source : data)
            {
                const auto input = reinterpret_cast<uint8_t const *>(source.data.data());
                inputs.emplace_back(input + strip_start, strip_size);
            }
            for (size_t p = 0; p < parity.size(); ++p)
            {
                auto output = residuals[p].subspan(strip_start, strip_size);
                const auto parity_bytes = reinterpret_cast<uint8_t const *>(parity[p].data.data());
                std::copy_n(parity_bytes + strip_start, strip_size, output.begin());
                const size_t parity_index = parity[p].shard_id.id - num_data_shards;
                accumulate_strip(output, inputs, enc, parity_index, input_shards, w);
            }
        }
    }
}

CauchyReedSolomonCode::CauchyReedSolomonCode(
    uint8_t k, uint8_t r, uint8_t w, uint8_t num_strips, uint16_t num_threads)
    : k(k), r(r), w(w), num_strips(num_strips), enc(size_t{r} * w, size_t{k})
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
    for (uint8_t i = 0; i < r; i++)
    {
        for (uint8_t j = 0; j < k; j++)
        {
            auto prod = GF256::inv((k + i) ^ (j));
            expand_gf2w_cpack(prod, w, enc, {i, j});
        }
    }
}

size_t CauchyReedSolomonCode::num_data_shards() const noexcept { return k; }

size_t CauchyReedSolomonCode::num_local_shards() const noexcept { return 0; }

size_t CauchyReedSolomonCode::num_global_shards() const noexcept { return r; }

layout_info CauchyReedSolomonCode::get_layout_info() const noexcept
{
    // Each strip contains w equally sized byte packets.
    return {r, k, size_t{w} * num_strips};
}

// encoding happens for each strip independently
// each entry of the encoding matrix is a bitmask which should be
// applied across all packets in a strip simultaneously.
void CauchyReedSolomonCode::encode(
    std::vector<std::span<std::byte const>> const &data_shards,
    std::vector<std::span<std::byte>> const &parity_shards) const
{
    assert(data_shards.size() == k && parity_shards.size() == r);
    assert(data_shards[0].size() % (size_t{w} * num_strips) == 0);
    const size_t shard_size = data_shards[0].size();
    const size_t strip_size = shard_size / num_strips;
    // initialize input_shards
    std::vector<size_t> input_shards(k);
    for (size_t i = 0; i < k; i++)
        input_shards[i] = i;
#pragma omp parallel for num_threads(num_threads)
    for (size_t s = 0; s < num_strips; ++s)
    {
        const size_t strip_start = s * strip_size;
        std::vector<span<uint8_t const>> inputs;
        inputs.reserve(k);
        for (auto source : data_shards)
        {
            const auto input = reinterpret_cast<uint8_t const *>(source.data());
            inputs.emplace_back(input + strip_start, strip_size);
        }
        for (size_t p = 0; p < r; ++p)
        {
            const auto output = reinterpret_cast<uint8_t *>(parity_shards[p].data());
            accumulate_strip({output + strip_start, strip_size}, inputs, enc, p, input_shards, w);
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
        EC_LOG("DEBUG", "event=decode_input kind=data shard=" << input.shard_id.id << " bytes=" << input.data.size());
    for (const auto &input : received_parity)
        EC_LOG("DEBUG", "event=decode_input kind=parity shard=" << input.shard_id.id << " bytes=" << input.data.size());
#endif
    if (validate_decode_inputs(target_shard, received_data, received_parity,
                               output.size(), get_layout_info()) == decode_status::failure)
        return decode_status::failure;
    if (output.empty())
        return decode_status::success;
    size_t shard_size = output.size();
    size_t strip_size = shard_size / num_strips;
    // Prefer available data, then select only the parity equations needed.
    received_parity = received_parity.first(k - received_data.size());
    const auto missing_data = get_missing_shard_ids(received_data, k);

    // compute residuals
    std::vector<std::vector<uint8_t>> residual_buffers(received_parity.size());
    auto residuals = init_residuals(residual_buffers, output.size());
    compute_residuals(received_data, received_parity, enc, residuals, k, num_strips, w, num_threads);
    MatrixGF256 to_inv{received_parity.size()};
    for (size_t row = 0; row < missing_data.size(); row++)
    {
        for (size_t col = 0; col < missing_data.size(); col++)
        {
            to_inv(row, col) = GF256::inv(received_parity[row].shard_id.id ^ missing_data[col].id);
        }
    }
    auto dec = to_inv.inv();
    const size_t target_row = std::find(missing_data.begin(), missing_data.end(), target_shard) - missing_data.begin();
    MatrixGF2 target_masks(w, received_parity.size());
    for (size_t col = 0; col < received_parity.size(); ++col)
        expand_gf2w_cpack(dec(target_row, col), w, target_masks, {0, col});

    // Decoding mask columns correspond to residual positions, not shard IDs.
    std::vector<size_t> input_shards(residuals.size());
    for (size_t i = 0; i < residuals.size(); i++)
        input_shards[i] = i;
    auto out_ptr = reinterpret_cast<uint8_t *>(output.data());
#pragma omp parallel for num_threads(num_threads)
    for (size_t s = 0; s < num_strips; ++s)
    {
        const size_t strip_start = s * strip_size;
        std::vector<span<uint8_t const>> inputs;
        inputs.reserve(residuals.size());
        for (auto residual : residuals)
            inputs.push_back(residual.subspan(strip_start, strip_size));
        accumulate_strip({out_ptr + strip_start, strip_size}, inputs, target_masks, 0, input_shards, w);
    }
    return decode_status::success;
}

decode_status CauchyReedSolomonCode::repair(
    ShardId target_shard,
    std::shared_ptr<ShardQueue> arrivals,
    span<std::byte> output,
    RackRequestScheduler schedule_rack_request,
    ShardLocator locate_shard,
    std::function<bool(ShardId)> is_shard_available) const
{
    EC_LOG("DEBUG", "event=repair_begin code=CauchyReedSolomonCode target=" << target_shard.id << " bytes=" << output.size());
    auto requests = select_repair_requests(target_shard, size_t{k} + r,
        size_t{k} + CRS_REDUNDANCY, locate_shard, is_shard_available);
    if (validate_repair_inputs(target_shard, output.size(), get_layout_info(), requests) == decode_status::failure)
        return decode_status::failure;
    if (output.empty())
        return decode_status::success;
    repair_buffers.clear();
    if constexpr (CRS_REDUNDANCY > 0)
        return repair_from_shards(*this, repair_buffers, target_shard,
            std::move(requests), *arrivals, output, schedule_rack_request);

    const auto encoding = [this](size_t parity, size_t data) {
        return GF256::inv((k + parity) ^ data);
    };
    const auto make_computation = [width = w, strips = num_strips, threads = num_threads](std::vector<uint8_t> factors) -> RepairComputation {
        return [width, strips, threads, factors = std::move(factors)](auto inputs, auto outputs) {
            aggregate_rack(inputs, outputs.front(), factors, width, strips, threads);
        };
    };
    return repair_from_racks(k, repair_buffers, encoding, make_computation,
        target_shard, std::move(requests), *arrivals, output, schedule_rack_request);
}
