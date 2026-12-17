#include "azure_lrc.h"
#include "src/codes/utils.h"
#include "src/algebra/gf256.h"
#include "src/logging.h"
#include <algorithm>
#include <vector>

namespace
{
    // checks if the target shard can be recovered locally given the received data/parity shards.
    bool can_local_repair(ShardId target, std::span<const ShardId> data, std::span<const ShardId> parity)
    {
        auto local = target.id / 6;
        size_t num_local = 0;
        for (auto ds : data)
        {
            if (ds.id / 6 == local)
                num_local++;
        }
        for (auto ps : parity)
        {
            if (ps.id == 12 + local)
                num_local++;
        }
        return (num_local >= 6);
    }
    bool can_global_repair(std::span<const ShardId> data, std::span<const ShardId> parity)
    {
        return (12 - data.size() <= parity.size());
    }
    bool same_local_group(ShardId a, ShardId b)
    {
        return ((a.id / 6 == b.id / 6) || (b.id > 11 && b.id - 12 == a.id / 6));
    }

    // Reduce only the missing-data equations, carrying parity weights alongside
    // them. Extra parity rows may supply pivots that earlier rows cannot.
    bool compute_parity_weights(MatrixGF256 const &enc, ShardId target,
                                std::span<const ShardId> data, std::span<const ShardId> parity,
                                std::vector<uint8_t> &weights)
    {
        const auto missing = get_missing_ids(data, enc.num_cols());
        MatrixGF256 work(parity.size(), missing.size() + parity.size());
        for (size_t row = 0; row < parity.size(); ++row)
        {
            for (size_t col = 0; col < missing.size(); ++col)
                work(row, col) = enc(parity[row].id - enc.num_cols(), missing[col].id);
            work(row, missing.size() + row) = 1;
        }
        if (!work.row_reduce(missing.size()))
            return false;
        size_t target_row = 0;
        while (missing[target_row] != target)
            ++target_row;
        for (size_t j = 0; j < parity.size(); ++j)
            weights[j] = work(target_row, missing.size() + j);
        return true;
    }

}

AzureLRC::AzureLRC(uint16_t num_threads)
    : enc(num_local_shards() + num_global_shards(), num_data_shards())
{
    this->num_threads = num_threads;
    // Local parities cover the two groups of six data shards.
    enc(0, 0) = enc(0, 1) = enc(0, 2) = enc(0, 3) = enc(0, 4) = enc(0, 5) = 1u;
    enc(1, 6) = enc(1, 7) = enc(1, 8) = enc(1, 9) = enc(1, 10) = enc(1, 11) = 1u;
    // The second global row contains GF(256) squares of the first, using 0x11D.
    constexpr uint8_t global_coefficients[2][12] = {
        {0x10, 0x20, 0x30, 0x40, 0x50, 0x60,
         0x01, 0x02, 0x03, 0x04, 0x05, 0x06},
        {0x1D, 0x74, 0x69, 0xCD, 0xD0, 0xB9,
         0x01, 0x04, 0x05, 0x10, 0x11, 0x14}};
    for (size_t parity = 0; parity < num_global_shards(); ++parity)
        for (size_t data = 0; data < num_data_shards(); ++data)
            enc(num_local_shards() + parity, data) = global_coefficients[parity][data];
}

size_t AzureLRC::num_data_shards() const noexcept
{
    return 12;
}

size_t AzureLRC::num_local_shards() const noexcept
{
    return 2;
}

size_t AzureLRC::num_global_shards() const noexcept
{
    return 2;
}

layout_info AzureLRC::get_layout_info() const noexcept
{
    return {.num_parity_shards = num_local_shards() + num_global_shards(),
            .num_data_shards = num_data_shards(),
            .pad_to = 1};
}

void AzureLRC::encode(
    std::vector<std::span<std::byte const>> const &data_shards,
    std::vector<std::span<std::byte>> const &parity_shards) const
{
    EC_LOG("DEBUG", "event=encode_begin code=AzureLRC data=" << data_shards.size()
        << " parity=" << parity_shards.size() << " threads=" << num_threads);
    std::vector<std::span<const uint8_t>> inputs;
    inputs.reserve(data_shards.size());
    for (const auto source : data_shards)
        inputs.push_back(to_uint8_span(source));
    for (size_t local = 0; local < num_local_shards(); ++local)
        GF256::fma_avx2(to_uint8_span(parity_shards[local]),
                       std::span(inputs).subspan(local * 6, 6),
                       enc.get_row(local).subspan(local * 6, 6), num_threads);
    for (size_t global = num_local_shards(); global < enc.num_rows(); ++global)
        GF256::fma_avx2(to_uint8_span(parity_shards[global]), inputs, enc.get_row(global), num_threads);
    EC_LOG("DEBUG", "event=encode_end code=AzureLRC");
}

decode_status AzureLRC::decode(
    ShardId target_shard,
    std::span<const shard> received_data,
    std::span<const shard> received_parity,
    std::span<std::byte> output) const
{
    EC_LOG("DEBUG", "event=decode_begin code=AzureLRC target=" << target_shard.id
        << " bytes=" << output.size() << " data=" << received_data.size()
        << " parity=" << received_parity.size() << " threads=" << num_threads);
    if (target_shard.id >= num_data_shards())
    {
        EC_LOG("DEBUG", "event=decode_failure code=AzureLRC target=" << target_shard.id << " reason=invalid_target");
        return decode_status::failure;
    }
    bool seen[16]{};
    std::vector<ShardId> data_ids, parity_ids;
    for (auto const &s : received_data)
    {
        EC_LOG("DEBUG", "event=decode_input code=AzureLRC target=" << target_shard.id
            << " kind=data shard=" << s.shard_id.id << " bytes=" << s.bytes.size());
        if (s.shard_id.id >= 12 || s.shard_id == target_shard ||
            seen[s.shard_id.id] || s.bytes.size() != output.size())
        {
            EC_LOG("DEBUG", "event=decode_failure code=AzureLRC target=" << target_shard.id
                << " reason=invalid_data_helper shard=" << s.shard_id.id);
            return decode_status::failure;
        }
        seen[s.shard_id.id] = true;
        data_ids.push_back(s.shard_id);
    }
    for (auto const &s : received_parity)
    {
        EC_LOG("DEBUG", "event=decode_input code=AzureLRC target=" << target_shard.id
            << " kind=parity shard=" << s.shard_id.id << " bytes=" << s.bytes.size());
        if (s.shard_id.id < 12 || s.shard_id.id >= 16 ||
            seen[s.shard_id.id] || s.bytes.size() != output.size())
        {
            EC_LOG("DEBUG", "event=decode_failure code=AzureLRC target=" << target_shard.id
                << " reason=invalid_parity_helper shard=" << s.shard_id.id);
            return decode_status::failure;
        }
        seen[s.shard_id.id] = true;
        parity_ids.push_back(s.shard_id);
    }
    std::vector<std::span<const uint8_t>> inputs;
    std::vector<uint8_t> coefficients;
    if (can_local_repair(target_shard, data_ids, parity_ids))
    {
        EC_LOG("DEBUG", "event=decode_path code=AzureLRC target=" << target_shard.id
            << " mode=local group=" << target_shard.id / 6);
        for (auto ds : received_data)
        {
            if (!same_local_group(target_shard, ds.shard_id))
                continue;
            inputs.push_back(to_uint8_span(ds.bytes));
        }
        for (auto ps : received_parity)
        {
            if (ps.shard_id == ShardId{12 + target_shard.id / 6})
            {
                inputs.push_back(to_uint8_span(ps.bytes));
            }
        }
        coefficients.assign(inputs.size(), 1);
    }
    else if (can_global_repair(data_ids, parity_ids))
    {
        EC_LOG("DEBUG", "event=decode_path code=AzureLRC target=" << target_shard.id << " mode=global");
        std::vector<uint8_t> parity_weights(received_parity.size());
        if (!compute_parity_weights(enc, target_shard, data_ids, parity_ids, parity_weights))
        {
            EC_LOG("DEBUG", "event=decode_failure code=AzureLRC target=" << target_shard.id
                << " reason=dependent_parity_equations missing_data=" << num_data_shards() - data_ids.size()
                << " parity=" << parity_ids.size());
            return decode_status::failure;
        }
        coefficients.resize(received_data.size(), 0);
        // Have parity_shards[j] = sum_i enc(j, i) data_shards[i]. The usual decode operation
        // involves computing residuals residual[i] = parity_shards[j] - sum_{ds : received_data} enc(j, ds.shard_id) ds
        // and then combining residuals with the coefficients calculated by `compute_parity_weights`. We
        // can do both in one step by combining the linear operations, so the data coefficients are
        // sum_{j} parity_weights[j] * enc(received_parity[j].shard_id - 12, ds.shard_id)
        for (size_t i = 0; i < received_data.size(); ++i)
            for (size_t j = 0; j < received_parity.size(); ++j)
                coefficients[i] ^= GF256::mult(parity_weights[j],
                                               enc(received_parity[j].shard_id.id - 12, received_data[i].shard_id.id));
        inputs.reserve(received_data.size() + received_parity.size());
        for (const auto sources : {received_data, received_parity})
            for (const auto &source : sources)
                inputs.push_back(to_uint8_span(source.bytes));
        coefficients.insert(coefficients.end(), parity_weights.begin(), parity_weights.end());
    }
    else
    {
        EC_LOG("DEBUG", "event=decode_failure code=AzureLRC target=" << target_shard.id << " reason=insufficient_helpers");
        return decode_status::failure;
    }
    GF256::fma_avx2(to_uint8_span(output), inputs, coefficients, num_threads);
    EC_LOG("DEBUG", "event=decode_success code=AzureLRC target=" << target_shard.id << " helpers=" << inputs.size());
    return decode_status::success;
}

decode_status AzureLRC::repair(
    ShardId target_shard,
    std::shared_ptr<ShardQueue> arrivals,
    std::span<std::byte> output,
    RackRequestScheduler schedule_rack_request,
    ShardLocator locate_shard,
    std::function<bool(ShardId)> is_shard_available) const
{
    EC_LOG("DEBUG", "event=repair_begin code=AzureLRC target=" << target_shard.id
        << " bytes=" << output.size() << " queue=" << arrivals.get());
    if (target_shard.id >= num_data_shards() || !arrivals || output.empty())
    {
        EC_LOG("DEBUG", "event=repair_failure code=AzureLRC target=" << target_shard.id << " reason=invalid_arguments");
        return decode_status::failure;
    }
    std::vector<ShardId> available_data, available_parity, available;
    for (size_t id = 0; id < num_data_shards() + num_local_shards() + num_global_shards(); ++id)
    {
        if (ShardId{id} == target_shard)
            continue;
        const bool healthy = is_shard_available(ShardId{id});
        EC_LOG("DEBUG", "event=helper_checked code=AzureLRC target=" << target_shard.id
            << " shard=" << id << " available=" << healthy);
        if (!healthy)
            continue;
        (id < num_data_shards() ? available_data : available_parity).push_back(ShardId{id});
        available.push_back(ShardId{id});
    }
    const bool local = can_local_repair(target_shard, available_data, available_parity);
    if (!local && !can_global_repair(available_data, available_parity))
    {
        EC_LOG("DEBUG", "event=repair_failure code=AzureLRC target=" << target_shard.id
            << " reason=insufficient_helpers data=" << available_data.size() << " parity=" << available_parity.size());
        return decode_status::failure;
    }
    if (local)
        std::erase_if(available, [target_shard](ShardId id) { return !same_local_group(target_shard, id); });
    EC_LOG("DEBUG", "event=repair_path code=AzureLRC target=" << target_shard.id
        << " mode=" << (local ? "local" : "global") << " helpers=" << available.size());

    for (size_t i = 0; i < available.size(); ++i)
    {
        auto request = RepairRequest::direct(locate_shard(available[i]).rack_id, available[i]);
        request.id = RequestId{i};
        EC_LOG("DEBUG", "event=repair_request code=AzureLRC target=" << target_shard.id
            << " request=" << request.id.id << " shard=" << available[i].id << " rack=" << request.rack_id.id);
        if (!schedule_rack_request(request))
        {
            EC_LOG("DEBUG", "event=repair_failure code=AzureLRC target=" << target_shard.id
                << " reason=request_rejected request=" << request.id.id);
            return decode_status::failure;
        }
    }
    std::vector<shard> received_data, received_parity;
    std::vector<bool> received(available.size(), false);
    const auto responses = receive_n(*arrivals, available.size());
    if (!responses)
    {
        EC_LOG("DEBUG", "event=repair_failure code=AzureLRC target=" << target_shard.id << " reason=queue_closed_early");
        return decode_status::failure;
    }
    for (const auto &response : *responses)
    {
        if (response.id.id >= available.size() || received[response.id.id])
        {
            EC_LOG("DEBUG", "event=repair_failure code=AzureLRC target=" << target_shard.id
                << " reason=unknown_or_duplicate_request request=" << response.id.id);
            return decode_status::failure;
        }
        const auto *batch = std::get_if<DirectShardResponse>(&response.payload);
        if (!batch || batch->data.size() != 1 || !batch->data.front().data || batch->shard_size != output.size())
        {
            EC_LOG("DEBUG", "event=repair_failure code=AzureLRC target=" << target_shard.id
                << " reason=invalid_payload request=" << response.id.id);
            return decode_status::failure;
        }
        const auto helper = batch->view(0);
        if (helper.shard_id != available[response.id.id])
        {
            EC_LOG("DEBUG", "event=repair_failure code=AzureLRC target=" << target_shard.id
                << " reason=invalid_helper request=" << response.id.id << " shard=" << helper.shard_id.id
                << " bytes=" << helper.bytes.size());
            return decode_status::failure;
        }
        EC_LOG("DEBUG", "event=consume_shard code=AzureLRC target=" << target_shard.id
            << " request=" << response.id.id << " shard=" << helper.shard_id.id << " bytes=" << helper.bytes.size());
        received[response.id.id] = true;
        (helper.shard_id.id < num_data_shards() ? received_data : received_parity).push_back(helper);
    }
    const auto status = decode(target_shard, received_data, received_parity, output);
    EC_LOG("DEBUG", "event=repair_end code=AzureLRC target=" << target_shard.id
        << " success=" << (status == decode_status::success));
    return status;
}
