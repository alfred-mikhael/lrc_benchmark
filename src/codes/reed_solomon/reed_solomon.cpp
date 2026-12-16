#include "src/logging.h"
#include "reed_solomon.h"
#include "src/algebra/gf256.h"
#include "src/algebra/bitwise.h"
#include "utils.h"
#include <algorithm>
#include <cassert>
#include <vector>
#include <immintrin.h>

static constexpr size_t BLOCK_SIZE = 16 * 1024;

using std::span;
namespace
{
    // Compute this rack's weighted sum in independent output blocks.
    void aggregate_rack(span<const span<const uint8_t>> inputs, span<uint8_t> output,
                        span<const uint8_t> coefficients, uint16_t num_threads)
    {
        const size_t blocks = (output.size() + BLOCK_SIZE - 1) / BLOCK_SIZE;
#pragma omp parallel for num_threads(num_threads)
        for (size_t block = 0; block < blocks; ++block)
        {
            const size_t begin = block * BLOCK_SIZE;
            const size_t end = std::min(output.size(), begin + BLOCK_SIZE);
            std::vector<span<const uint8_t>> block_inputs;
            block_inputs.reserve(inputs.size());
            for (const auto input : inputs)
                block_inputs.push_back(input.subspan(begin, end - begin));
            GF256::fma_avx2(output.subspan(begin, end - begin), block_inputs, coefficients);
        }
    }


};

void ReedSolomonCode::init_enc_matrix()
{
    for (uint8_t i = 0; i < r; i++)
    {
        for (uint8_t j = 0; j < k; j++)
        {
            enc(i, j) = GF256::inv((k + i) ^ (j));
        }
    }
}

ReedSolomonCode::ReedSolomonCode(uint8_t k, uint8_t r, uint16_t num_threads)
    : k(k), r(r), enc(r, k)
{
    assert(k > 0);
    assert(size_t{k} + r <= 256);
    this->num_threads = num_threads;
    init_enc_matrix();
}

size_t ReedSolomonCode::num_data_shards() const noexcept { return k; }

size_t ReedSolomonCode::num_local_shards() const noexcept { return 0; }

size_t ReedSolomonCode::num_global_shards() const noexcept { return r; }

layout_info ReedSolomonCode::get_layout_info() const noexcept
{
    return {r, k, sizeof(uint8_t)};
}

void ReedSolomonCode::encode(
    std::vector<span<std::byte const>> const &data_shards,
    std::vector<span<std::byte>> const &parity_shards) const
{
    std::vector<span<const uint8_t>> inputs;
    inputs.reserve(data_shards.size());
    for (const auto source : data_shards)
        inputs.push_back(to_uint8_span(source));
    for (size_t p = 0; p < r; ++p)
        GF256::fma_avx2(to_uint8_span(parity_shards[p]), inputs, enc.get_row(p), num_threads);
}

decode_status ReedSolomonCode::repair(
    ShardId target_shard,
    std::shared_ptr<ShardQueue> arrivals,
    span<std::byte> output,
    RackRequestScheduler schedule_rack_request,
    ShardLocator locate_shard,
    std::function<bool(ShardId)> is_shard_available) const
{
    EC_LOG("DEBUG", "event=repair_begin code=ReedSolomonCode target=" << target_shard.id << " bytes=" << output.size());
    auto requests = select_repair_requests(target_shard, size_t{k} + r,
        size_t{k} + CRS_REDUNDANCY, locate_shard, is_shard_available);
    if (validate_repair_inputs(target_shard, output.size(), get_layout_info(), requests) == decode_status::failure)
        return decode_status::failure;
    if (output.empty())
        return decode_status::success;
    repair_buffers.clear();
    if constexpr (CRS_REDUNDANCY > 0)
        return repair_from_shards(*this, target_shard,
            std::move(requests), *arrivals, output, schedule_rack_request);

    const auto make_computation = [threads = num_threads](std::vector<uint8_t> factors) -> RepairComputation {
        return [factors = std::move(factors), threads](auto inputs, auto outputs) {
            aggregate_rack(inputs, outputs.front(), factors, threads);
        };
    };
    return repair_from_racks(k, repair_buffers, enc, make_computation,
        target_shard, std::move(requests), *arrivals, output, schedule_rack_request);
}

decode_status ReedSolomonCode::decode(
    ShardId target_shard, span<const shard> received_data,
    span<const shard> received_parity, span<std::byte> output) const
{
    EC_LOG("DEBUG", "event=decode_begin code=ReedSolomonCode target=" << target_shard.id << " bytes=" << output.size());
#ifndef NDEBUG
    for (const auto &input : received_data)
        EC_LOG("DEBUG", "event=decode_input kind=data shard=" << input.shard_id.id << " bytes=" << input.bytes.size());
    for (const auto &input : received_parity)
        EC_LOG("DEBUG", "event=decode_input kind=parity shard=" << input.shard_id.id << " bytes=" << input.bytes.size());
#endif
    if (validate_decode_inputs(target_shard, received_data, received_parity,
                               output.size(), get_layout_info()) == decode_status::failure)
        return decode_status::failure;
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
            inputs.push_back(to_uint8_span(source.bytes));
        }
    const auto coefficients = compute_fused_coefficients(target_shard, k, helpers, enc);
    GF256::fma_avx2(to_uint8_span(output), inputs, coefficients, num_threads);
    return decode_status::success;
}
