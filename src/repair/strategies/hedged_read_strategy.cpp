#include "hedged_read_strategy.h"
#include "src/repair/common.h"
#include <algorithm>

decode_status HedgedReadStrategy::repair(const RepairSession &session) const
{
    auto candidates = repair::available_helpers(code, session);
    const auto required = repair::recovery_count(code, candidates.size());
    const auto spares = std::min(extra_reads, candidates.size() - required);
    candidates.resize(required + spares);

    repair::PendingReads pending;
    std::vector<shard> received;
    if (!required || !repair::submit_reads(session, candidates, pending))
        return decode_status::failure;
    if (!repair::receive_shards(session, pending, received, required))
        return decode_status::failure;
    return repair::decode(code, session, std::move(received));
}
