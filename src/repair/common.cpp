#include "common.h"
#include "src/repair_session.h"
#include <algorithm>

std::vector<ShardId> repair::available_helpers(const ErasureCode &code, const RepairSession &session)
{
    std::vector<ShardId> helpers;
    for (auto group : {code.get_data_shards(), code.get_parity_shards()})
        for (auto id : group)
            if (id != session.target && session.available(id))
                helpers.push_back(id);
    return helpers;
}

std::map<RackId, std::vector<ShardId>> repair::group_by_rack(
    const RepairSession &session, std::span<const ShardId> helpers)
{
    std::map<RackId, std::vector<ShardId>> racks;
    for (auto id : helpers)
        racks[session.locate(id).rack_id].push_back(id);
    return racks;
}

size_t repair::recovery_count(const ErasureCode &code, size_t available)
{
    const size_t n = code.num_data_shards() + code.num_parity_shards();
    return std::min(available, n - code.minimum_distance() + 1);
}

bool repair::submit_reads(const RepairSession &session, std::span<const ShardId> helpers,
                          PendingReads &pending)
{
    for (auto helper : helpers)
    {
        auto id = session.submit(RequestParameters::direct(session.locate(helper).rack_id, helper));
        if (!id)
            return false;
        pending.emplace(*id, helper);
    }
    return true;
}

bool repair::receive_shards(const RepairSession &session, PendingReads &pending,
                            std::vector<shard> &received, size_t required)
{
    while (received.size() < required)
    {
        if (pending.size() < required - received.size())
            return false;
        auto result = session.network_wait();
        if (!result)
            return false;
        if (auto *failure = std::get_if<OperationOutcome>(&*result))
        {
            if (failure->error)
                std::rethrow_exception(failure->error);
            if (!pending.erase(failure->id))
                return false;
            continue;
        }

        auto &response = std::get<RepairResponse>(*result);
        auto expected = pending.extract(response.id);
        auto *batch = std::get_if<DirectShardResponse>(&response.payload);
        if (expected.empty() || !batch || batch->data.size() != 1 ||
            batch->shard_size != session.shard_size || batch->data.front().shard_id != expected.mapped())
            return false;
        received.push_back(std::move(batch->data.front()));
    }
    return true;
}

decode_status repair::decode(const ErasureCode &code, const RepairSession &session,
                             std::vector<shard> received)
{
    std::vector<shard> data, parity;
    for (auto &helper : received)
    {
        auto &group = helper.shard_id.id < code.num_data_shards() ? data : parity;
        group.push_back(std::move(helper));
    }
    auto decode = [&code, target = session.target, data = std::move(data), parity = std::move(parity),
                   output = session.output, bytes = session.shard_size](auto, auto) {
        return code.decode(target, data, parity, {output.get(), bytes}) == decode_status::success;
    };
    return session.compute(std::move(decode)) ? decode_status::success : decode_status::failure;
}

bool repair::submit_aggregate_reads(const LinearCode &code, const RepairSession &session,
                                    std::span<const ShardId> helpers, PendingAggregates &pending)
{
    struct RackInputs
    {
        std::vector<ShardId> ids;
        std::vector<uint8_t> coefficients;
    };

    if (helpers.empty())
        return false;
    auto coefficients = std::make_shared<std::vector<uint8_t>>();
    auto prepare = [&code, target = session.target, ids = std::vector(helpers.begin(), helpers.end()),
                    coefficients](auto, auto) {
        *coefficients = code.reconstruction_coefficients(target, ids);
        return coefficients->size() == ids.size();
    };
    if (!session.compute(std::move(prepare)))
        return false;

    std::map<RackId, RackInputs> racks;
    for (size_t i = 0; i < helpers.size(); ++i)
    {
        if ((*coefficients)[i] == 0)
            continue;
        auto &rack = racks[session.locate(helpers[i]).rack_id];
        rack.ids.push_back(helpers[i]);
        rack.coefficients.push_back((*coefficients)[i]);
    }

    for (auto &[rack, group] : racks)
    {
        auto aggregate = [&code, weights = std::move(group.coefficients)](auto inputs, auto outputs) {
            return code.partial_decode(inputs, weights, outputs.front()) == decode_status::success;
        };
        auto id = session.submit(RequestParameters::aggregated(
            rack, std::move(group.ids), session.shard_size, std::move(aggregate)));
        if (!id)
            return false;
        pending.insert(*id);
    }
    return true;
}
