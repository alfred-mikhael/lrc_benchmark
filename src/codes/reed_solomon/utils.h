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
#include "src/shard_queue.h"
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
        if (s.shard_id.id >= k || s.shard_id == target_shard || seen[s.shard_id.id] || s.bytes.size() != shard_size)
            return decode_status::failure;
        seen[s.shard_id.id] = true;
    }
    for (auto const &s : received_parity)
    {
        if (s.shard_id.id < k || s.shard_id.id >= seen.size() || seen[s.shard_id.id] || s.bytes.size() != shard_size)
            return decode_status::failure;
        seen[s.shard_id.id] = true;
    }
    return decode_status::success;
}

inline decode_status receive_shards(
    ShardQueue &arrivals,
    size_t num_data_shards,
    std::vector<shard> &received_data, std::vector<shard> &received_parity)
{
    size_t received = 0;
    std::set<RequestId> seen_requests;
    while (received < num_data_shards)
    {
        auto batch = arrivals.wait_pop();
        if (!batch || !seen_requests.insert(batch->id).second)
            return decode_status::failure;
        const auto *direct = std::get_if<DirectShardResponse>(&batch->payload);
        if (!direct || direct->data.empty())
            return decode_status::failure;
        for (size_t i = 0; i < direct->data.size(); ++i)
        {
            if (!direct->data[i].data)
                return decode_status::failure;
            const auto source = direct->view(i);
            EC_LOG("DEBUG", "event=consume_shard queue=" << &arrivals << " shard=" << source.shard_id.id
                << " buffer=" << static_cast<const void *>(source.data()) << " bytes=" << source.bytes.size());
            if (source.shard_id.id >= num_data_shards)
                received_parity.push_back(source);
            else
                received_data.push_back(source);
            if (++received == num_data_shards)
                break;
        }
    }
    return decode_status::success;
}

// Choose up to helper_count available helpers from the fewest racks. Racks with
// more helpers come first; ties use rack ID. Within a rack, data precedes parity.
// Output views and computation are filled by the code after selection.
inline std::vector<RepairRequest> select_repair_requests(
    ShardId target_shard, size_t total_shards, size_t helper_count,
    const ShardLocator &locate_shard, const std::function<bool(ShardId)> &is_shard_available)
{
    std::map<RackId, std::vector<ShardId>> racks;
    for (size_t source = 0; source < total_shards; ++source)
        if (ShardId{source} != target_shard && is_shard_available(ShardId{source}))
            racks[locate_shard(ShardId{source}).rack_id].push_back(ShardId{source});
    std::vector<RepairRequest> requests;
    for (auto &[rack_id, sources] : racks)
        requests.push_back({RepairMode::direct, rack_id, std::move(sources), {}, {}, RequestId{requests.size()}});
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
std::vector<uint8_t> reconstruction_coefficients(
    ShardId target, size_t k, const std::vector<RepairRequest> &requests,
    const Encoding &encoding)
{
    std::vector<ShardId> helpers;
    for (const auto &request : requests)
        helpers.insert(helpers.end(), request.shard_ids.begin(), request.shard_ids.end());
    return compute_fused_coefficients(target, k, helpers, encoding);
}

inline decode_status repair_from_shards(
    const ErasureCode &code,
    ShardId target_shard, std::vector<RepairRequest> requests, ShardQueue &arrivals,
    std::span<std::byte> output, const RackRequestScheduler &schedule)
{
    for (auto &request : requests)
    {
        request.mode = RepairMode::direct;
        if (!schedule(request))
            return decode_status::failure;
    }
    std::vector<shard> received_data;
    std::vector<shard> received_parity;
    if (receive_shards(arrivals, code.num_data_shards(), received_data, received_parity) == decode_status::failure)
        return decode_status::failure;
    return code.decode(target_shard, received_data, received_parity, output);
}

template <typename Encoding>
decode_status repair_from_racks(
    size_t k,
    const Encoding &encoding,
    const std::function<RepairComputation(std::vector<uint8_t>)> &make_computation,
    ShardId target_shard, std::vector<RepairRequest> requests, ShardQueue &arrivals,
    std::span<std::byte> output, const RackRequestScheduler &schedule)
{
    const auto coefficients = reconstruction_coefficients(target_shard, k, requests, encoding);
    size_t offset = 0;
    for (auto &request : requests)
    {
        request.mode = RepairMode::aggregated;
        request.shard_size = output.size();
        request.outputs.push_back(std::make_shared<uint8_t[]>(request.shard_size));
        std::vector<uint8_t> factors(coefficients.begin() + offset,
                                     coefficients.begin() + offset + request.shard_ids.size());
        offset += request.shard_ids.size();
        request.compute = make_computation(std::move(factors));
        if (!schedule(request))
            return decode_status::failure;
    }
    const auto batches = receive_n(arrivals, requests.size());
    if (!batches)
        return decode_status::failure;
    const auto destination = to_uint8_span(output);
    std::set<RequestId> seen_requests;
    for (size_t received = 0; received < requests.size(); ++received)
    {
        const auto &batch = (*batches)[received];
        if (!seen_requests.insert(batch.id).second ||
            std::none_of(requests.begin(), requests.end(), [&](const auto &request) { return request.id == batch.id; }))
            return decode_status::failure;
        const auto *aggregate = std::get_if<AggregateResponse>(&batch.payload);
        if (!aggregate || aggregate->data.size() != 1 || !aggregate->data.front() || aggregate->shard_size != output.size())
            return decode_status::failure;
        EC_LOG("DEBUG", "event=consume_aggregate queue=" << &arrivals << " index=" << received
            << " buffer=" << static_cast<const void *>(aggregate->data.front().get())
            << " bytes=" << aggregate->shard_size);
        xor_avx2(destination, std::span(aggregate->data.front().get(), aggregate->shard_size));
    }
    return decode_status::success;
}

inline decode_status validate_repair_inputs(
    ShardId target_shard, size_t shard_size, const layout_info &layout,
    const std::vector<RepairRequest> &requests)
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
