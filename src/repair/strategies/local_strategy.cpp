#include "local_strategy.h"
#include "direct_strategy.h"
#include "src/repair_session.h"
#include <algorithm>

decode_status LocalStrategy::repair(const RepairSession &session) const
{
    DirectStrategy direct(code_);
    auto helpers = code_.local_helpers(session.target);
    auto available = [&session](ShardId id) { return session.available(id); };
    if (helpers.empty() || !std::ranges::all_of(helpers, available))
        return direct.repair(session);
    return direct.repair(session, helpers);
}
