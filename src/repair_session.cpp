#include "repair_session.h"

namespace
{
    MachineLocation select_reconstruction(const EncodedExtent &data, ExtentId extent, ShardId target,
                                          const StorageConditions &storage, MachineSelectionPolicy &selection)
    {
        data.shard(target);
        std::vector<MachineLocation> candidates;
        for (size_t id = 0; id < data.num_shards(); ++id)
        {
            const auto location = storage.get_shard_location({extent, ShardId{id}});
            if (storage.get_machine_status(location)) candidates.push_back(location);
        }
        const auto location = storage.get_shard_location({extent, target});
        if (storage.get_machine_status(location)) return location;
        return select_machine(std::move(candidates), selection);
    }
}

RepairSession::RepairSession(const EncodedExtent &data, ExtentId extent, ShardId target,
                             const StorageConditions &storage, DeliveryScheduler &scheduler,
                             FluidNetworkModel network, MachineSelectionPolicy &selection)
    : RepairSession(scheduler, std::move(network), storage, extent, target,
                    select_reconstruction(data, extent, target, storage, selection), selection,
                    [&data](ShardId id) { return data.shard(id); }, data.shard_size())
{
}

RepairSession::RepairSession(DeliveryScheduler &scheduler, FluidNetworkModel network,
                             const StorageConditions &storage, ExtentId extent, ShardId target,
                             MachineLocation reconstruction, MachineSelectionPolicy &selection,
                             Reader reader, size_t bytes)
    : target(target), reconstruction(reconstruction), shard_size(bytes),
      output(std::make_shared<std::byte[]>(bytes)), scheduler(scheduler), storage(storage),
      extent(extent), selection(selection), read_buffer(std::move(reader))
{
    scheduler.start(std::move(network), storage);
}

RepairSession::~RepairSession()
{
    scheduler.cancel();
}

MachineLocation RepairSession::locate(ShardId id) const
{
    return storage.get_shard_location({extent, id});
}

bool RepairSession::available(ShardId id) const
{
    return storage.get_machine_status(locate(id));
}

std::shared_ptr<const std::byte[]> RepairSession::read(const ErasureCode &code) const
{
    if (available(target))
    {
        const auto id = submit(RequestParameters::direct(reconstruction.rack_id, target));
        if (!id) throw std::runtime_error("Shard read failed");
        auto response = receive();
        if (!response || response->id != *id) throw std::runtime_error("Shard read failed");
        return std::get<DirectShardResponse>(response->payload).data.at(0).storage;
    }
    if (code.repair(*this) != decode_status::success)
        throw std::runtime_error("Shard repair failed");
    return output;
}

std::optional<OperationId> RepairSession::submit(RequestParameters request) const
{
    if ((request.shard_size || !request.outputs.empty()) && request.shard_size != shard_size)
        throw std::invalid_argument("Repair shard size differs from storage");
    request.shard_size = shard_size;
    request.reconstruction = reconstruction;
    for (auto id : request.shard_ids)
    {
        const auto source = locate(id);
        if (source.rack_id != request.rack_id)
            throw std::invalid_argument("Helper source is outside the request rack");
        if (!storage.get_machine_status(source))
            return std::nullopt;
        auto bytes = read_buffer(id);
        request.inputs.emplace_back(bytes, reinterpret_cast<const uint8_t *>(bytes.get()));
        request.sources.push_back(source);
    }
    if (request.mode == RequestMode::aggregated)
        request.aggregation = select_machine(request.sources, selection);
    return scheduler.request(std::move(request));
}

// Preserve exceptions until the simulated completion time. An ordinary
// computation failure returns false and leaves dependent work unscheduled.
bool RepairSession::compute(Computation compute) const
{
    const auto id = scheduler.request(RequestParameters::computation(std::move(compute)));
    const auto outcome = scheduler.network_wait(id);
    if (outcome.error)
        std::rethrow_exception(outcome.error);
    return outcome.phase == Operation::Phase::succeeded;
}

std::optional<RepairResponse> RepairSession::receive() const
{
    auto result = scheduler.network_wait();
    if (!result)
        return std::nullopt;
    if (auto *response = std::get_if<RepairResponse>(&*result))
        return std::move(*response);
    if (auto error = std::get<OperationOutcome>(*result).error)
        std::rethrow_exception(error);
    return std::nullopt;
}
