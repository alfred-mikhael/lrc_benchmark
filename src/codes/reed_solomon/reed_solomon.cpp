#include "src/logging.h"
#include "reed_solomon.h"
#include "src/algebra/gf256.h"
#include "src/algebra/bitwise.h"
#include "utils.h"
#include <algorithm>
#include <cassert>
#include <vector>
#include <immintrin.h>

using std::span;

void ReedSolomonCode::init_enc_matrix()
{
    const auto k = num_data_shards();
    const auto r = num_parity_shards();
    for (uint8_t i = 0; i < r; i++)
    {
        for (uint8_t j = 0; j < k; j++)
        {
            generator(k + i, j) = GF256::inv((k + i) ^ (j));
        }
    }
}

ReedSolomonCode::ReedSolomonCode(uint8_t k, uint8_t r, uint16_t num_threads)
    : ErasureCode(k, r)
{
    assert(k > 0);
    assert(size_t{k} + r <= 256);
    this->num_threads = num_threads;
    init_enc_matrix();
}

layout_info ReedSolomonCode::get_layout_info() const noexcept
{
    return {num_parity_shards(), num_data_shards(), sizeof(uint8_t)};
}

void ReedSolomonCode::encode(
    std::vector<span<std::byte const>> const &data_shards,
    std::vector<span<std::byte>> const &parity_shards) const
{
    const auto r = num_parity_shards();
    std::vector<span<const uint8_t>> inputs;
    inputs.reserve(data_shards.size());
    for (const auto source : data_shards)
        inputs.push_back(to_uint8_span(source));
    for (size_t p = 0; p < r; ++p)
        GF256::fma_avx2(to_uint8_span(parity_shards[p]), inputs, generator.get_row(num_data_shards() + p), num_threads);
}

decode_status ReedSolomonCode::repair(const RepairSession &session) const
{
    const auto target_shard = session.target;
    EC_LOG("DEBUG", "event=repair_begin code=ReedSolomonCode target=" << target_shard.id << " bytes=" << session.shard_size);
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

    const auto make_computation = [threads = num_threads](std::vector<uint8_t> factors) -> Computation {
        return [factors = std::move(factors), threads](auto inputs, auto outputs) {
            GF256::fma_avx2(outputs.front(), inputs, factors, threads);
            return true;
        };
    };
    auto encoding = [this](size_t parity, size_t data) { return generator(num_data_shards() + parity, data); };
    return repair_from_racks(k, encoding, make_computation,
        target_shard, std::move(requests), session);
}

decode_status ReedSolomonCode::decode(
    ShardId target_shard, span<const shard> received_data,
    span<const shard> received_parity, span<std::byte> output) const
{
    EC_LOG("DEBUG", "event=decode_begin code=ReedSolomonCode target=" << target_shard.id << " bytes=" << output.size());
#ifndef NDEBUG
    for (const auto &input : received_data)
        EC_LOG("DEBUG", "event=decode_input kind=data shard=" << input.shard_id.id << " bytes=" << input.shard_size);
    for (const auto &input : received_parity)
        EC_LOG("DEBUG", "event=decode_input kind=parity shard=" << input.shard_id.id << " bytes=" << input.shard_size);
#endif
    if (validate_decode_inputs(target_shard, received_data, received_parity,
                               output.size(), get_layout_info()) == decode_status::failure)
        return decode_status::failure;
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
    auto encoding = [this, k](size_t parity, size_t data) { return generator(k + parity, data); };
    const auto coefficients = compute_fused_coefficients(target_shard, k, helpers, encoding);
    return partial_decode(inputs, coefficients, to_uint8_span(output));
}
