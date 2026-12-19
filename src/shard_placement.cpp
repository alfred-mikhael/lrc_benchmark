#include "shard_placement.h"
#include "logging.h"
#include "storage_conditions.h"
#include <algorithm>
#include <cstdio>
#include <queue>
#include <random>

namespace
{
    Placement machines_in_order(const StorageConditions &conditions)
    {
        Placement machines;
        for (const auto &[rack_id, rack] : conditions.topology().racks())
            for (auto machine_id : rack)
                machines.push_back({rack_id, machine_id});
        return machines;
    }

    Placement repeat_passes(Placement machines, std::size_t count, std::mt19937_64 *generator = nullptr)
    {
        if (count && machines.empty())
            throw std::invalid_argument("Shard placement requires at least one machine");

        Placement result;
        result.reserve(count);
        while (result.size() < count)
        {
            if (generator)
                std::shuffle(machines.begin(), machines.end(), *generator);
            const auto take = std::min(machines.size(), count - result.size());
            result.insert(result.end(), machines.begin(), machines.begin() + take);
        }
        return result;
    }
}

Placement SequentialPlacement::operator()(const StorageConditions &conditions, ExtentId,
                                           std::size_t shard_count) const
{
    return repeat_passes(machines_in_order(conditions), shard_count);
}

Placement RoundRobinPlacement::operator()(const StorageConditions &conditions, ExtentId,
                                           std::size_t shard_count) const
{
    struct RackCursor
    {
        RackId id;
        ClusterTopology::Machines::const_iterator next, end;
    };
    std::queue<RackCursor> active;
    for (const auto &[id, rack] : conditions.topology().racks())
        if (!rack.empty())
            active.push({id, rack.begin(), rack.end()});

    Placement machines;
    while (!active.empty())
    {
        auto [id, next, end] = active.front();
        active.pop();
        machines.push_back({id, *next});
        if (++next != end)
            active.push({id, next, end});
    }
    return repeat_passes(std::move(machines), shard_count);
}

Placement RandomPlacement::operator()(const StorageConditions &conditions, ExtentId,
                                       std::size_t shard_count) const
{
    std::mt19937_64 generator(seed);
    return repeat_passes(machines_in_order(conditions), shard_count, &generator);
}

void place_extent(StorageConditions &conditions, ExtentId extent_id, const Placement &locations)
{
    for (const auto &[address, location] : conditions.get_shard_locations())
        if (address.extent_id == extent_id)
            throw std::invalid_argument("Extent already has shard locations");

    const auto &racks = conditions.topology().racks();
    for (const auto &location : locations)
        if (!racks.at(location.rack_id).contains(location.machine_id))
            throw std::out_of_range("Unknown placement machine");

    std::size_t machine_count = 0;
    for (const auto &[id, rack] : racks)
        machine_count += rack.size();
    if (machine_count < locations.size())
    {
        EC_LOG("WARN", "extent=" << extent_id.id << " fewer machines than shards: "
               << machine_count << " machines, " << locations.size() << " shards");
        std::fprintf(stderr, "Warning: extent %zu has fewer machines than shards (%zu machines, %zu shards)\n",
                     extent_id.id, machine_count, locations.size());
    }

    for (std::size_t i = 0; i < locations.size(); ++i)
        conditions.add_shard({extent_id, ShardId{i}}, locations[i]);
}
