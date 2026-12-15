#pragma once
#include "src/logging.h"
#include <vector>
#include <span>
#include <algorithm>
#include <map>
#include <unordered_map>
#include <utility>
#include "src/codes/erasure_code.h"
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
        if (s.shard_id.id >= k || s.shard_id == target_shard || seen[s.shard_id.id] || s.data.size() != shard_size)
            return decode_status::failure;
        seen[s.shard_id.id] = true;
    }
    for (auto const &s : received_parity)
    {
        if (s.shard_id.id < k || s.shard_id.id >= seen.size() || seen[s.shard_id.id] || s.data.size() != shard_size)
            return decode_status::failure;
        seen[s.shard_id.id] = true;
    }
    return decode_status::success;
}

// The caller owns the buffers and must keep their storage valid while using the spans.
inline std::vector<std::span<uint8_t>> init_residuals(
    std::vector<std::vector<uint8_t>> &buffers, size_t shard_size)
{
    std::vector<std::span<uint8_t>> residuals;
    residuals.reserve(buffers.size());
    for (auto &buffer : buffers)
    {
        buffer.resize(shard_size);
        residuals.emplace_back(buffer);
    }
    return residuals;
}

inline decode_status receive_shards(
    ShardQueue &arrivals, const std::unordered_map<const uint8_t *, ShardId> &shard_ids,
    size_t num_data_shards,
    std::vector<shard> &received_data, std::vector<shard> &received_parity)
{
    size_t received = 0;
    while (received < num_data_shards)
    {
        auto batch = arrivals.wait_pop();
        if (!batch)
            return decode_status::failure;
        for (const auto buffer : *batch)
        {
            const shard source{shard_ids.at(buffer.data()), std::as_bytes(buffer)};
            EC_LOG("DEBUG", "event=consume_shard queue=" << &arrivals << " shard=" << source.shard_id.id
                << " buffer=" << static_cast<const void *>(buffer.data()) << " bytes=" << buffer.size());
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
        requests.push_back({RepairMode::direct, rack_id, std::move(sources), {}, {}});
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

inline std::vector<ShardId> get_missing_shard_ids(std::span<shard const> received_data, size_t num_data_shards)
{
    std::vector<bool> received(num_data_shards, false);
    for (auto const &s : received_data)
        received[s.shard_id.id] = true;

    std::vector<ShardId> missing;
    for (size_t id = 0; id < num_data_shards; ++id)
    {
        if (!received[id])
            missing.push_back(ShardId{id});
    }
    return missing;
}

template <typename Encoding>
std::vector<uint8_t> reconstruction_coefficients(
    ShardId target, size_t k, const std::vector<RepairRequest> &requests,
    const Encoding &encoding)
{
    std::vector<ShardId> helpers;
    std::vector<ShardId> parity;
    std::vector<bool> available_data(k, false);
    for (const auto &request : requests)
        for (const auto source : request.shard_ids)
        {
            helpers.push_back(source);
            if (source.id < k)
                available_data[source.id] = true;
            else
                parity.push_back(source);
        }
    std::vector<ShardId> missing_data;
    for (size_t source = 0; source < k; ++source)
        if (!available_data[source])
            missing_data.push_back(ShardId{source});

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

inline decode_status repair_from_shards(
    const ErasureCode &code, std::vector<std::unique_ptr<uint8_t[]>> &repair_buffers,
    ShardId target_shard, std::vector<RepairRequest> requests, ShardQueue &arrivals,
    std::span<std::byte> output, const RackRequestScheduler &schedule)
{
    std::unordered_map<const uint8_t *, ShardId> shard_ids;
    for (auto &request : requests)
    {
        request.mode = RepairMode::direct;
        for (const auto source : request.shard_ids)
        {
            repair_buffers.push_back(std::make_unique<uint8_t[]>(output.size()));
            auto *buffer = repair_buffers.back().get();
            request.outputs.emplace_back(buffer, output.size());
            shard_ids.emplace(buffer, source);
        }
        request.compute = [](auto inputs, auto outputs)
        {
            for (size_t i = 0; i < inputs.size(); ++i)
                std::copy(inputs[i].begin(), inputs[i].end(), outputs[i].begin());
        };
        if (!schedule(request))
            return decode_status::failure;
    }
    std::vector<shard> received_data;
    std::vector<shard> received_parity;
    if (receive_shards(arrivals, shard_ids, code.num_data_shards(), received_data, received_parity) == decode_status::failure)
        return decode_status::failure;
    return code.decode(target_shard, received_data, received_parity, output);
}

template <typename Encoding>
decode_status repair_from_racks(
    size_t k, std::vector<std::unique_ptr<uint8_t[]>> &repair_buffers,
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
        repair_buffers.push_back(std::make_unique<uint8_t[]>(output.size()));
        request.outputs.emplace_back(repair_buffers.back().get(), output.size());
        std::vector<uint8_t> factors(coefficients.begin() + offset,
                                     coefficients.begin() + offset + request.shard_ids.size());
        offset += request.shard_ids.size();
        request.compute = make_computation(std::move(factors));
        if (!schedule(request))
            return decode_status::failure;
    }
    const std::span<uint8_t> destination{reinterpret_cast<uint8_t *>(output.data()), output.size()};
    for (size_t received = 0; received < requests.size(); ++received)
    {
        const auto batch = arrivals.wait_pop();
        if (!batch)
            return decode_status::failure;
        EC_LOG("DEBUG", "event=consume_aggregate queue=" << &arrivals << " index=" << received
            << " buffer=" << static_cast<const void *>(batch->front().data()) << " bytes=" << batch->front().size());
        xor_avx2(destination, batch->front());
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
