#include "repair_session.h"
#include "repair/strategies/repair_strategy.h"
#include <limits>

namespace
{
    MachineLocation select_reconstruction(const EncodedExtent &data, ExtentId extent, ShardId target,
                                          const Cluster &cluster, const Availability &availability,
                                          const ClusterTopology &topology, MachineSelectionPolicy &selection)
    {
        if (&cluster.topology() != &availability.topology() || &cluster.topology() != &topology)
            throw std::invalid_argument("Network and availability must share the cluster topology");
        data.shard(target);
        std::vector<MachineLocation> candidates;
        for (size_t id = 0; id < data.num_shards(); ++id)
        {
            const auto location = cluster.locate({extent, ShardId{id}});
            if (availability.available(location)) candidates.push_back(location);
        }
        const auto location = cluster.locate({extent, target});
        if (availability.available(location)) return location;
        if (candidates.empty()) throw RepairSession::RecoveryFailure("No eligible machine");
        return select_machine(std::move(candidates), selection);
    }
}

RepairSession::RepairSession(const EncodedExtent &data, ExtentId extent, ShardId target,
                             const Cluster &cluster, const Availability &availability,
                             DeliveryScheduler &scheduler, FluidNetworkModel network,
                             MachineSelectionPolicy &selection, std::mt19937_64 &disk_rng)
    : RepairSession(data, extent, target, cluster, availability, scheduler, selection, disk_rng, std::move(network))
{}

RepairSession::RepairSession(const EncodedExtent &data, ExtentId extent, ShardId target,
                             const Cluster &cluster, const Availability &availability,
                             DeliveryScheduler &scheduler, MachineSelectionPolicy &selection,
                             std::mt19937_64 &disk_rng)
    : RepairSession(data, extent, target, cluster, availability, scheduler, selection, disk_rng, std::nullopt)
{}

RepairSession::RepairSession(const EncodedExtent &data, ExtentId extent, ShardId target,
                             const Cluster &cluster, const Availability &availability,
                             DeliveryScheduler &scheduler, MachineSelectionPolicy &selection,
                             std::mt19937_64 &disk_rng, std::optional<FluidNetworkModel> network)
    : target(target), reconstruction(select_reconstruction(data, extent, target, cluster, availability,
          network ? network->topology() : scheduler.read_topology(), selection)),
      shard_size(data.shard_size()), output(std::make_shared<std::byte[]>(shard_size)),
      standalone(network.has_value()), scheduler(scheduler), cluster(cluster), availability(availability), disk_rng(disk_rng),
      extent(extent), selection(selection), data(data)
{
    if (network) scheduler.start(std::move(*network));
    else scheduler.begin_read(cluster.topology());
}

RepairSession::~RepairSession()
{
    if (standalone) scheduler.cancel();
    else scheduler.finish_read();
}

MachineLocation RepairSession::locate(ShardId id) const
{
    return cluster.locate({extent, id});
}

bool RepairSession::available(ShardId id) const
{
    return availability.available(locate(id));
}

std::shared_ptr<const std::byte[]> RepairSession::read(const RepairStrategy &strategy) const
{
    if (available(target))
    {
        const auto id = submit(RequestParameters::direct(target));
        if (!id) throw std::runtime_error("Shard read failed");
        auto response = receive();
        if (!response || response->id != *id) throw std::runtime_error("Shard read failed");
        return std::get<DirectShardResponse>(response->payload).data.at(0).storage;
    }
    if (strategy.repair(*this) != decode_status::success)
        throw RecoveryFailure("Shard repair failed");
    return output;
}

std::optional<OperationId> RepairSession::submit(RequestParameters parameters) const
{
    if (parameters.mode() == RequestMode::computation)
        throw std::invalid_argument("Use compute() for standalone computation");

    detail::ResolvedRequest request{.parameters = std::move(parameters),
                                    .reconstruction = reconstruction,
                                    .shard_size = shard_size};
    const auto &helpers = request.parameters.shard_ids();
    request.sources.reserve(helpers.size());
    request.inputs.reserve(helpers.size());
    for (auto id : helpers)
    {
        const auto source = locate(id);
        if (!request.sources.empty() && source.rack_id != request.sources.front().rack_id)
            throw std::invalid_argument("Helper source is outside the request rack");
        if (!availability.available(source))
            return std::nullopt;
        auto bytes = data.shard(id);
        request.inputs.emplace_back(bytes, reinterpret_cast<const uint8_t *>(bytes.get()));
        request.sources.push_back(source);
    }

    const auto count = request.parameters.output_count();
    if (shard_size && count > std::numeric_limits<size_t>::max() / shard_size)
        throw std::overflow_error("Output byte count overflow");
    request.outputs.reserve(count);
    for (size_t i = 0; i < count; ++i)
        request.outputs.push_back(std::make_shared<uint8_t[]>(shard_size));

    if (request.parameters.mode() == RequestMode::aggregated)
        request.aggregation = select_machine(request.sources, selection);

    request.disk_delays.reserve(request.sources.size());
    for (auto source : request.sources)
        request.disk_delays.push_back(get_disk_read_delay(cluster.disk(source), shard_size, disk_rng));
    return scheduler.request(std::move(request));
}

// Preserve exceptions until the simulated completion time. An ordinary
// computation failure returns false and leaves dependent work unscheduled.
bool RepairSession::compute(Computation compute) const
{
    const auto id = scheduler.request(detail::ResolvedRequest::computation(std::move(compute)));
    const auto outcome = network_wait(id);
    if (outcome.error)
        std::rethrow_exception(outcome.error);
    return outcome.phase == Operation::Phase::succeeded;
}

std::optional<RepairResponse> RepairSession::receive() const
{
    auto result = network_wait();
    if (!result)
        return std::nullopt;
    if (auto *response = std::get_if<RepairResponse>(&*result))
        return std::move(*response);
    if (auto error = std::get<OperationOutcome>(*result).error)
        std::rethrow_exception(error);
    return std::nullopt;
}
