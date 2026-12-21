#include "hedged_read_strategy.h"
#include "src/repair/common.h"
#include <algorithm>

std::vector<ShardId> HedgedReadStrategy::select_helpers(const RepairSession &session) const
{
    const auto candidates = repair::available_helpers(code_, session);
    const auto required = repair::recovery_count(code_, candidates.size());
    const auto spares = std::min(extra_reads, candidates.size() - required);
    const auto racks = repair::group_by_rack(session, candidates);
    std::vector<ShardId> helpers;
    for (size_t round = 0; helpers.size() < required + spares; ++round)
    {
        for (const auto &[rack, ids] : racks)
        {
            if (round < ids.size())
                helpers.push_back(ids[round]);
            if (helpers.size() == required + spares)
                break;
        }
    }
    return helpers;
}

decode_status HedgedReadStrategy::repair(const RepairSession &session) const
{
    const auto candidates = select_helpers(session);
    const auto required = repair::recovery_count(code_, candidates.size());
    repair::PendingReads pending;
    std::vector<shard> received;
    if (!required || !repair::submit_reads(session, candidates, pending))
        return decode_status::failure;
    if (!repair::receive_shards(session, pending, received, required))
        return decode_status::failure;
    return repair::decode(code_, session, std::move(received));
}
