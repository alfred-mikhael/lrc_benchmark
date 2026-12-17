#include "./recoverable.h"
#include "./delivery_scheduler.h"
#include "storage_conditions.h"
#include "logging.h"
#include <algorithm>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <utility>

namespace
{
    size_t divide_round_up(size_t value, size_t divisor)
    {
        return value / divisor + (value % divisor != 0);
    }

    size_t shard_bytes(size_t extent_size, const layout_info &layout)
    {
        if (layout.num_data_shards == 0 || layout.pad_to == 0)
            throw std::invalid_argument("Data shard count and pad_to must be positive");
        const auto padding_units = divide_round_up(
            divide_round_up(extent_size, layout.num_data_shards), layout.pad_to);
        if (padding_units > std::numeric_limits<size_t>::max() / layout.pad_to)
            throw std::length_error("Shard size overflow");
        return padding_units * layout.pad_to;
    }

    std::vector<std::shared_ptr<std::byte[]>> allocate_shards(size_t count, size_t bytes)
    {
        std::vector<std::shared_ptr<std::byte[]>> shards;
        shards.reserve(count);
        for (size_t i = 0; i < count; ++i)
            shards.push_back(std::make_shared<std::byte[]>(bytes));
        return shards;
    }

    void copy_extent_data(const extent &source, size_t source_bytes,
                          extent &destination, size_t destination_bytes, size_t count)
    {
        size_t offset = 0;
        while (offset < count)
        {
            const auto amount = std::min({count - offset,
                                          source_bytes - offset % source_bytes,
                                          destination_bytes - offset % destination_bytes});
            std::copy_n(source.data_shards.at(offset / source_bytes).get() + offset % source_bytes,
                        amount, destination.data_shards.at(offset / destination_bytes).get() + offset % destination_bytes);
            offset += amount;
        }
    }

    size_t checked_file_size(const std::filesystem::path &path)
    {
        const auto bytes = std::filesystem::file_size(path);
        if (bytes > std::numeric_limits<size_t>::max())
            throw std::length_error("File is too large");
        return static_cast<size_t>(bytes);
    }

    void read_bytes(std::ifstream &input, std::byte *destination, size_t count)
    {
        while (count != 0)
        {
            const auto amount = std::min(count,
                                         static_cast<size_t>(std::numeric_limits<std::streamsize>::max()));
            input.read(reinterpret_cast<char *>(destination), static_cast<std::streamsize>(amount));
            destination += amount;
            count -= amount;
        }
    }

}

Recoverable::Recoverable(size_t data_size, size_t extent_size)
    : extent_size(extent_size), data_size(data_size)
{
    if (extent_size == 0)
        throw std::invalid_argument("Extent size must be positive");
    extents.resize(divide_round_up(data_size, extent_size));
    for (auto &item : extents)
        item.data_shards = allocate_shards(1, extent_size);
}

Recoverable::Recoverable(const std::filesystem::path &path, size_t extent_size)
    : Recoverable(checked_file_size(path), extent_size)
{
    std::ifstream input;
    input.exceptions(std::ios::failbit | std::ios::badbit);
    input.open(path, std::ios::binary);
    size_t remaining = data_size;
    for (auto &item : extents)
    {
        const auto amount = std::min(remaining, extent_size);
        read_bytes(input, item.data_shards.front().get(), amount);
        remaining -= amount;
    }
}

void Recoverable::set_layout(const layout_info &new_layout)
{
    const auto bytes = shard_bytes(extent_size, new_layout);
    const auto old_bytes = layout ? shard_bytes(extent_size, *layout) : extent_size;
    std::vector<extent> replacement(extents.size());
    size_t remaining = data_size;
    for (size_t i = 0; i < extents.size(); ++i)
    {
        replacement[i].data_shards = allocate_shards(new_layout.num_data_shards, bytes);
        replacement[i].parity_shards = allocate_shards(new_layout.num_parity_shards, bytes);
        const auto amount = std::min(remaining, extent_size);
        copy_extent_data(extents[i], old_bytes, replacement[i], bytes, amount);
        remaining -= amount;
    }
    auto new_output = std::make_unique<std::byte[]>(bytes);
    extents.swap(replacement);
    output.swap(new_output);
    layout = new_layout;
}

void Recoverable::encode(const ErasureCode &code)
{
    const auto bytes = shard_bytes(extent_size, layout.value());
    std::vector<std::span<const std::byte>> data;
    std::vector<std::span<std::byte>> parity;
    data.reserve(layout->num_data_shards);
    parity.reserve(layout->num_parity_shards);
    for (auto &item : extents)
    {
        data.clear();
        parity.clear();
        for (const auto &buffer : item.data_shards)
            data.emplace_back(buffer.get(), bytes);
        for (const auto &buffer : item.parity_shards)
        {
            std::fill_n(buffer.get(), bytes, std::byte{0});
            parity.emplace_back(buffer.get(), bytes);
        }
        code.encode(data, parity);
    }
}

void Recoverable::write(const std::filesystem::path &path)
{
    Recoverable replacement(path, extent_size);
    if (layout)
        replacement.set_layout(*layout);
    extents.swap(replacement.extents);
    output.swap(replacement.output);
    data_size = replacement.data_size;
}

void Recoverable::write(std::byte byte, size_t offset)
{
    if (offset >= data_size)
        throw std::out_of_range("Data offset is out of range");
    const auto bytes = layout ? shard_bytes(extent_size, *layout) : extent_size;
    const auto local = offset % extent_size;
    extents.at(offset / extent_size).data_shards.at(local / bytes)[local % bytes] = byte;
}

std::shared_ptr<const std::byte[]> Recoverable::read_available_shard(
    ExtentId extent_number, ShardId shard_number) const
{
    const auto &item = extents.at(extent_number.id);
    if (shard_number.id < layout.value().num_data_shards)
        return item.data_shards.at(shard_number.id);
    return item.parity_shards.at(shard_number.id - layout->num_data_shards);
}

MachineLocation Recoverable::find_reconstruction_node(
    ExtentId extent_number, ShardId shard_number,
    const StorageConditions &conditions, MachineSelectionPolicy &selection) const
{
    read_available_shard(extent_number, shard_number);
    std::vector<MachineLocation> candidates;
    for (size_t id = 0; id < layout->num_data_shards + layout->num_parity_shards; ++id)
    {
        const auto location = conditions.get_shard_location({extent_number, ShardId{id}});
        if (conditions.get_machine_status(location)) candidates.push_back(location);
    }
    const auto target = conditions.get_shard_location({extent_number, shard_number});
    if (conditions.get_machine_status(target)) return target;
    return select_machine(std::move(candidates), selection);
}

bool Recoverable::schedule_repair_request(
    ExtentId extent_number, RepairRequest request,
    const StorageConditions &conditions, DeliveryScheduler &scheduler,
    MachineLocation reconstruction, MachineSelectionPolicy &selection) const
{
    const auto bytes = shard_bytes(extent_size, layout.value());
    if ((!request.outputs.empty() || request.shard_size) && request.shard_size != bytes)
        throw std::invalid_argument("Repair shard size differs from storage");
    request.shard_size = bytes;
    std::vector<MachineLocation> sources;
    bool available = true;
    for (const auto source : request.shard_ids)
    {
        const auto data = read_available_shard(extent_number, source);
        const auto location = conditions.get_shard_location({extent_number, source});
        if (location.rack_id != request.rack_id)
            throw std::invalid_argument("Helper source is outside the request rack");
        available = conditions.get_machine_status(location) && available;
        EC_LOG("DEBUG", "event=helper_checked extent=" << extent_number.id << " shard=" << source.id
            << " machine=" << location.rack_id.id << ':' << location.machine_id.id
            << " available=" << conditions.get_machine_status(location));
        request.inputs.emplace_back(data, reinterpret_cast<const uint8_t *>(data.get()));
        sources.push_back(location);
    }
    if (!available)
        return false;
    std::optional<MachineLocation> aggregation;
    if (request.mode == RepairMode::aggregated)
        aggregation = select_machine(sources, selection);
    scheduler.schedule_rack_request(std::move(request), std::move(sources),
                                    reconstruction, aggregation);
    return true;
}

std::span<const std::byte> Recoverable::read_shard(
    ExtentId extent_number, ShardId shard_number,
    const ErasureCode &code, const StorageConditions &conditions,
    DeliveryScheduler &scheduler, NetworkConditions network,
    MachineSelectionPolicy &selection)
{
    EC_LOG("DEBUG", "event=read_start recoverable=" << this << " scheduler=" << &scheduler
        << " extent=" << extent_number.id << " target=" << shard_number.id);
    const auto storage = read_available_shard(extent_number, shard_number);
    const std::span<const std::byte> stored(storage.get(), shard_bytes(extent_size, *layout));
    const auto reconstruction = find_reconstruction_node(extent_number, shard_number, conditions, selection);
    if (conditions.get_machine_status(conditions.get_shard_location({extent_number, shard_number})))
    {
        EC_LOG("DEBUG", "event=healthy_read bytes=" << stored.size());
        return stored;
    }
    EC_LOG("DEBUG", "event=repair_start reconstruction=" << reconstruction.rack_id.id << ':' << reconstruction.machine_id.id
        << " bytes=" << stored.size() << " data_shards=" << layout->num_data_shards
        << " parity_shards=" << layout->num_parity_shards << " pad_to=" << layout->pad_to);
    auto arrivals = std::make_shared<ShardQueue>();
    // A rejected start must not cancel an existing session. Once started,
    // always finalize delivery before destroying the local queue.
    scheduler.start(arrivals, std::move(network));
    try
    {
        const ShardLocator locate_shard = [&](ShardId source)
            { return conditions.get_shard_location({extent_number, source}); };
        const RackRequestScheduler schedule_rack_request = [&](const RepairRequest &request)
            { return schedule_repair_request(extent_number, request,
                                              conditions, scheduler, reconstruction, selection); };
        const auto is_shard_available = [&](ShardId source)
            {
                const auto location = locate_shard(source);
                const bool available = conditions.get_machine_status(location);
                EC_LOG("DEBUG", "event=availability shard=" << source.id << " machine="
                    << location.rack_id.id << ':' << location.machine_id.id << " available=" << available);
                return available;
            };
        std::fill_n(output.get(), stored.size(), std::byte{0});
        const auto status = code.repair(shard_number, arrivals,
                                        {output.get(), stored.size()}, schedule_rack_request,
                                        locate_shard, is_shard_available);
        if (status != decode_status::success)
            throw std::runtime_error("Shard repair failed");
        scheduler.cancel_and_wait();
        EC_LOG("DEBUG", "event=repair_success extent=" << extent_number.id << " target=" << shard_number.id);
        return read_output();
    }
    catch (...)
    {
        EC_LOG("ERROR", "event=repair_exception extent=" << extent_number.id << " target=" << shard_number.id
            << " error=" << ec::logging::exception_message(std::current_exception()));
        try
        {
            scheduler.cancel_and_wait();
        }
        catch (...)
        {
            // Cleanup completes before a producer error is rethrown. Preserve
            // the original scheduling/decoding exception.
        }
        throw;
    }
}

std::span<const std::byte> Recoverable::read_output() const
{
    return {output.get(), shard_bytes(extent_size, layout.value())};
}
