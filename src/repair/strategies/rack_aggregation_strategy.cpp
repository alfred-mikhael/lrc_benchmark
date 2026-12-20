#include "rack_aggregation_strategy.h"
#include "src/repair/common.h"
#include "src/codes/utils.h"
#include "src/repair_session.h"
#include <algorithm>

std::vector<ShardId> RackAggregationStrategy::select_helpers(const RepairSession &session) const
{
    const auto available = repair::available_helpers(code, session);
    std::map<RackId, std::vector<ShardId>> racks;
    for (auto id : available)
        racks[session.locate(id).rack_id].push_back(id);

    // Stable sorting preserves rack ID order on ties and encoding order within racks.
    std::vector<std::span<const ShardId>> groups;
    for (const auto &[rack, ids] : racks)
        groups.emplace_back(ids);
    std::ranges::stable_sort(groups, std::greater{}, &std::span<const ShardId>::size);

    auto remaining = repair::recovery_count(code, available.size());
    std::vector<ShardId> helpers;
    for (auto group : groups)
    {
        const auto take = std::min(remaining, group.size());
        helpers.insert(helpers.end(), group.begin(), group.begin() + take);
        remaining -= take;
        if (!remaining)
            break;
    }
    return helpers;
}

decode_status RackAggregationStrategy::repair(const RepairSession &session) const
{
    auto helpers = select_helpers(session);
    repair::PendingAggregates pending;
    if (!repair::submit_aggregate_reads(code, session, helpers, pending))
        return decode_status::failure;

    std::vector<std::shared_ptr<const uint8_t[]>> parts;
    while (!pending.empty())
    {
        auto response = session.receive();
        if (!response || !pending.erase(response->id))
            return decode_status::failure;
        auto *result = std::get_if<AggregateResponse>(&response->payload);
        if (!result || result->shard_size != session.shard_size ||
            result->data.size() != 1 || !result->data.front())
            return decode_status::failure;
        parts.push_back(std::move(result->data.front()));
    }

    // Each rack already applied its weights. Add the contributions with
    // unit coefficients using the same layout as the original shards.
    auto combine = [&code = code, parts = std::move(parts), output = session.output,
                    bytes = session.shard_size](auto, auto) {
        std::vector<std::span<const uint8_t>> inputs;
        for (const auto &part : parts)
            inputs.emplace_back(part.get(), bytes);
        const std::vector<uint8_t> ones(parts.size(), 1);
        return code.partial_decode(inputs, ones, to_uint8_span(std::span(output.get(), bytes)))
               == decode_status::success;
    };
    return session.compute(std::move(combine)) ? decode_status::success : decode_status::failure;
}
