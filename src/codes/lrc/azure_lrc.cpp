#include "azure_lrc.h"
#include "src/codes/utils.h"
#include "src/repair_session.h"
#include "src/algebra/gf256.h"
#include "src/logging.h"
#include <algorithm>
#include <map>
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
        MatrixGF256 work(parity.size(), missing.size());
        auto transform = MatrixGF256::identity(parity.size());
        for (size_t row = 0; row < parity.size(); ++row)
        {
            for (size_t col = 0; col < missing.size(); ++col)
                work(row, col) = enc(parity[row].id, missing[col].id);
        }
        if (MatrixGF256::row_reduce(work, transform) != missing.size())
            return false;
        size_t target_row = 0;
        while (missing[target_row] != target)
            ++target_row;
        std::ranges::copy(transform.get_row(target_row), weights.begin());
        return true;
    }

}

AzureLRC::AzureLRC(uint16_t num_threads)
    : ErasureCode(12, 4), LRC(12, 2, 2)
{
    this->num_threads = num_threads;
    // Local parities cover the two groups of six data shards.
    for (auto id : get_data_shards())
        generator(num_data_shards() + id.id / 6, id.id) = 1;
    // The second global row contains GF(256) squares of the first, using 0x11D.
    constexpr uint8_t global_coefficients[2][12] = {
        {0x10, 0x20, 0x30, 0x40, 0x50, 0x60,
         0x01, 0x02, 0x03, 0x04, 0x05, 0x06},
        {0x1D, 0x74, 0x69, 0xCD, 0xD0, 0xB9,
         0x01, 0x04, 0x05, 0x10, 0x11, 0x14}};
    for (size_t parity = 0; parity < num_global_shards(); ++parity)
        for (size_t data = 0; data < num_data_shards(); ++data)
            generator(get_global_shards()[parity].id, data) = global_coefficients[parity][data];
}

std::vector<ShardId> AzureLRC::local_helpers(ShardId target) const
{
    std::vector<ShardId> helpers;
    if (target.id >= num_data_shards())
        return helpers;
    for (auto group : {get_data_shards(), get_local_shards()})
        for (auto id : group)
            if (id != target && same_local_group(target, id))
                helpers.push_back(id);
    return helpers;
}

layout_info AzureLRC::get_layout_info() const noexcept
{
    return {.num_parity_shards = num_parity_shards(),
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
                       generator.get_row(num_data_shards() + local).subspan(local * 6, 6), num_threads);
    for (size_t global = num_local_shards(); global < num_parity_shards(); ++global)
        GF256::fma_avx2(to_uint8_span(parity_shards[global]), inputs, generator.get_row(num_data_shards() + global), num_threads);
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
            << " kind=data shard=" << s.shard_id.id << " bytes=" << s.shard_size);
        if (s.shard_id.id >= 12 || s.shard_id == target_shard ||
            seen[s.shard_id.id] || (s.shard_size && !s.data()) || s.shard_size != output.size())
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
            << " kind=parity shard=" << s.shard_id.id << " bytes=" << s.shard_size);
        if (s.shard_id.id < 12 || s.shard_id.id >= 16 ||
            seen[s.shard_id.id] || (s.shard_size && !s.data()) || s.shard_size != output.size())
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
            inputs.push_back(to_uint8_span(ds.view()));
        }
        for (auto ps : received_parity)
        {
            if (ps.shard_id == ShardId{12 + target_shard.id / 6})
            {
                inputs.push_back(to_uint8_span(ps.view()));
            }
        }
        coefficients.assign(inputs.size(), 1);
    }
    else if (can_global_repair(data_ids, parity_ids))
    {
        EC_LOG("DEBUG", "event=decode_path code=AzureLRC target=" << target_shard.id << " mode=global");
        std::vector<uint8_t> parity_weights(received_parity.size());
        if (!compute_parity_weights(generator, target_shard, data_ids, parity_ids, parity_weights))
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
        // sum_{j} parity_weights[j] * generator(received_parity[j].shard_id, ds.shard_id)
        for (size_t i = 0; i < received_data.size(); ++i)
            for (size_t j = 0; j < received_parity.size(); ++j)
                coefficients[i] ^= GF256::mult(parity_weights[j],
                                               generator(received_parity[j].shard_id.id, received_data[i].shard_id.id));
        inputs.reserve(received_data.size() + received_parity.size());
        for (const auto sources : {received_data, received_parity})
            for (const auto &source : sources)
                inputs.push_back(to_uint8_span(source.view()));
        coefficients.insert(coefficients.end(), parity_weights.begin(), parity_weights.end());
    }
    else
    {
        EC_LOG("DEBUG", "event=decode_failure code=AzureLRC target=" << target_shard.id << " reason=insufficient_helpers");
        return decode_status::failure;
    }
    if (partial_decode(inputs, coefficients, to_uint8_span(output)) == decode_status::failure)
        return decode_status::failure;
    EC_LOG("DEBUG", "event=decode_success code=AzureLRC target=" << target_shard.id << " helpers=" << inputs.size());
    return decode_status::success;
}

decode_status AzureLRC::repair(const RepairSession &session) const
{
    const auto target_shard = session.target;
    if (target_shard.id >= num_data_shards() || !session.output || !session.shard_size)
    {
        EC_LOG("DEBUG", "event=repair_failure code=AzureLRC target=" << target_shard.id << " reason=invalid_arguments");
        return decode_status::failure;
    }
    std::vector<ShardId> available_data, available_parity, available;
    for (size_t id = 0; id < num_data_shards() + num_parity_shards(); ++id)
    {
        if (ShardId{id} == target_shard)
            continue;
        const bool healthy = session.available(ShardId{id});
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

    std::map<OperationId, ShardId> pending;
    for (auto helper : available)
    {
        const auto id = session.submit(RequestParameters::direct(session.locate(helper).rack_id, helper));
        if (!id)
            return decode_status::failure;
        pending.emplace(*id, helper);
    }

    std::vector<shard> data, parity;
    while (!pending.empty())
    {
        auto response = session.receive();
        if (!response)
            return decode_status::failure;
        auto expected = pending.extract(response->id);
        const auto *batch = std::get_if<DirectShardResponse>(&response->payload);
        if (expected.empty() || !batch || batch->data.size() != 1 ||
            batch->shard_size != session.shard_size || batch->data.front().shard_id != expected.mapped())
            return decode_status::failure;
        auto &destination = expected.mapped().id < num_data_shards() ? data : parity;
        destination.push_back(batch->data.front());
    }

    auto reconstruct = [this, target_shard, data = std::move(data), parity = std::move(parity),
                        output = session.output, bytes = session.shard_size](auto, auto) {
        return decode(target_shard, data, parity, {output.get(), bytes}) == decode_status::success;
    };
    return session.compute(std::move(reconstruct))
        ? decode_status::success : decode_status::failure;
}
