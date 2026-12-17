#pragma once
#include "src/logging.h"
#include <vector>
#include <span>
#include <algorithm>
#include <map>
#include <set>
#include <utility>
#include "src/codes/erasure_code.h"
#include "src/codes/utils.h"
#include "src/repair_response.h"
#include "src/algebra/matrix.h"
#include "src/algebra/bitwise.h"

#ifndef CRS_REDUNDANCY
#define CRS_REDUNDANCY 0
#endif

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

// With redundant requests, decode as soon as the first k helpers arrive.
// Remaining transfers may progress during decode and are cancelled at session end.
inline bool receive_shards(const RepairContext &context, std::vector<RequestParameters> requests,
                           size_t k, std::vector<shard> &data, std::vector<shard> &parity)
{
    std::set<OperationId> pending;
    for (auto &request : requests)
    {
        const auto id = context.submit(std::move(request));
        if (!id)
            return false;
        pending.insert(*id);
    }
    while (data.size() + parity.size() < k)
    {
        auto batch = receive_repair(context.scheduler);
        if (!batch || !pending.erase(batch->id))
            return false;
        auto *direct = std::get_if<DirectShardResponse>(&batch->payload);
        if (!direct || direct->data.empty() || direct->shard_size != context.shard_size)
            return false;
        for (auto &source : direct->data)
        {
            if (!source.data() || source.shard_size != context.shard_size)
                return false;
            EC_LOG("DEBUG", "event=consume_shard scheduler=" << &context.scheduler
                                                             << " operation=" << batch->id.id << " shard=" << source.shard_id.id
                                                             << " buffer=" << static_cast<const void *>(source.data()) << " bytes=" << source.shard_size);
            auto &destination = source.shard_id.id < k ? data : parity;
            destination.push_back(std::move(source));
            if (data.size() + parity.size() == k)
                break;
        }
    }
    return true;
}

// Hedge across as many racks as possible. Aggregation instead minimizes the
// number of racks. Within each rack, data shards precede parity shards.
inline std::vector<RequestParameters> select_repair_requests(
    ShardId target_shard, size_t total_shards, size_t helper_count,
    const RepairContext &context)
{
    std::map<RackId, std::vector<ShardId>> racks;
    for (size_t source = 0; source < total_shards; ++source)
        if (ShardId{source} != target_shard && context.available(ShardId{source}))
            racks[context.locate(ShardId{source}).rack_id].push_back(ShardId{source});
    std::vector<RequestParameters> requests;
    if constexpr (CRS_REDUNDANCY > 0)
    {
        // Take one helper per rack per round. Separate requests let each
        // shard reach the decoder independently of slower rack neighbours.
        for (size_t round = 0; requests.size() < helper_count; ++round)
        {
            const auto before = requests.size();
            for (const auto &[rack_id, sources] : racks)
            {
                if (round >= sources.size())
                    continue;
                requests.push_back(RequestParameters::direct(rack_id, sources[round]));
                if (requests.size() == helper_count)
                    return requests;
            }
            if (requests.size() == before)
                break;
        }
        return requests;
    }

    for (auto &[rack_id, sources] : racks)
        requests.push_back({RequestMode::direct, rack_id, std::move(sources), {}, {}});
    std::sort(requests.begin(), requests.end(), [](const auto &a, const auto &b)
              {
        if (a.shard_ids.size() != b.shard_ids.size())
            return a.shard_ids.size() > b.shard_ids.size();
        return a.rack_id < b.rack_id; });
    size_t selected = 0;
    for (auto &request : requests)
    {
        if (helper_count == 0)
            break;
        request.shard_ids.resize(std::min(helper_count, request.shard_ids.size()));
        helper_count -= request.shard_ids.size();
        ++selected;
    }
    requests.resize(selected);
    return requests;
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

template <typename Encoding>
decode_status repair_from_racks(
    size_t k, const Encoding &encoding,
    const std::function<Computation(std::vector<uint8_t>)> &make_computation,
    ShardId target, std::vector<RequestParameters> requests, const RepairContext &context)
{
    std::vector<ShardId> helpers;
    for (const auto &request : requests)
        helpers.insert(helpers.end(), request.shard_ids.begin(), request.shard_ids.end());
    auto coefficients = std::make_shared<std::vector<uint8_t>>();
    auto prepare = [target, k, helpers = std::move(helpers), encoding, coefficients](auto, auto)
    {
        *coefficients = compute_fused_coefficients(target, k, helpers, encoding);
        return true;
    };
    if (!run_computation(context.scheduler, std::move(prepare)))
        return decode_status::failure;

    size_t offset = 0;
    std::set<OperationId> pending;
    for (auto &request : requests)
    {
        const auto first = coefficients->begin() + offset;
        std::vector<uint8_t> factors(first, first + request.shard_ids.size());
        offset += request.shard_ids.size();
        auto id = context.submit(RequestParameters::aggregated(request.rack_id,
                                                               std::move(request.shard_ids), context.shard_size, make_computation(std::move(factors))));
        if (!id)
            return decode_status::failure;
        pending.insert(*id);
    }
    std::vector<std::shared_ptr<const uint8_t[]>> contributions;
    while (!pending.empty())
    {
        auto batch = receive_repair(context.scheduler);
        if (!batch || !pending.erase(batch->id))
            return decode_status::failure;
        auto *result = std::get_if<AggregateResponse>(&batch->payload);
        if (!result || result->data.size() != 1 || !result->data.front() ||
            result->shard_size != context.shard_size)
            return decode_status::failure;
        EC_LOG("DEBUG", "event=consume_aggregate scheduler=" << &context.scheduler
                                                             << " operation=" << batch->id.id << " index=" << contributions.size()
                                                             << " buffer=" << static_cast<const void *>(result->data.front().get())
                                                             << " bytes=" << result->shard_size);
        contributions.push_back(std::move(result->data.front()));
    }
    auto combine = [parts = std::move(contributions), output = context.output,
                    bytes = context.shard_size](auto, auto)
    {
        auto destination = to_uint8_span(std::span(output.get(), bytes));
        for (const auto &part : parts)
            xor_avx2(destination, std::span(part.get(), bytes));
        return true;
    };
    return run_computation(context.scheduler, std::move(combine))
               ? decode_status::success
               : decode_status::failure;
}

inline decode_status validate_repair_inputs(
    ShardId target_shard, size_t shard_size, const layout_info &layout,
    const std::vector<RequestParameters> &requests)
{
    const size_t k = layout.num_data_shards;
    if (target_shard.id >= k || shard_size % layout.pad_to != 0)
        return decode_status::failure;
    size_t helper_count = 0;
    for (const auto &request : requests)
        helper_count += request.shard_ids.size();
    if (helper_count < k)
        return decode_status::failure;
    return decode_status::success;
}
