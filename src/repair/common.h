#pragma once

#include "src/codes/linear_code.h"
#include <map>
#include <set>

class RepairSession;

namespace repair
{
    using PendingReads = std::map<OperationId, ShardId>;
    using PendingAggregates = std::set<OperationId>;

    // Healthy helpers in encoding order, excluding the session target.
    [[nodiscard]] std::vector<ShardId> available_helpers(const ErasureCode &code,
                                                         const RepairSession &session);

    // Any n - d + 1 helpers suffice. If fewer survive, try all survivors.
    [[nodiscard]] size_t recovery_count(const ErasureCode &code, size_t available);

    // Rack IDs in ascending order, preserving helper order within each rack.
    [[nodiscard]] std::map<RackId, std::vector<ShardId>> group_by_rack(
        const RepairSession &session, std::span<const ShardId> helpers);

    // Submit one direct request per helper without waiting. Append accepted
    // requests to pending, including those accepted before a submission fails.
    [[nodiscard]] bool submit_reads(const RepairSession &session,
                                    std::span<const ShardId> helpers, PendingReads &pending);

    // Consume direct responses until received contains required shards in total.
    // Keep pending and received across calls. Unrelated responses are an error.
    [[nodiscard]] bool receive_shards(const RepairSession &session, PendingReads &pending,
                                      std::vector<shard> &received, size_t required);

    // Schedule reconstruction using the supplied shards and wait for completion.
    [[nodiscard]] decode_status decode(const ErasureCode &code, const RepairSession &session,
                                       std::vector<shard> received);

    // Compute weights for the full helper set, then submit one request per
    // contributing rack. Append accepted IDs to pending. The caller decides
    // when to receive the results and how to combine them.
    [[nodiscard]] bool submit_aggregate_reads(const LinearCode &code, const RepairSession &session,
                                               std::span<const ShardId> helpers, PendingAggregates &pending);
}
