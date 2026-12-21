#include "direct_strategy.h"
#include "src/repair/common.h"

decode_status DirectStrategy::repair(const RepairSession &session) const
{
    auto helpers = repair::available_helpers(code_, session);
    helpers.resize(repair::recovery_count(code_, helpers.size()));
    return repair(session, helpers);
}

decode_status DirectStrategy::repair(const RepairSession &session, std::span<const ShardId> helpers) const
{
    repair::PendingReads pending;
    std::vector<shard> received;
    if (helpers.empty() || !repair::submit_reads(session, helpers, pending))
        return decode_status::failure;
    if (!repair::receive_shards(session, pending, received, helpers.size()))
        return decode_status::failure;
    return repair::decode(code_, session, std::move(received));
}
