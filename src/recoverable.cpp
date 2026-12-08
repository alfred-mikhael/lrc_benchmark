#include "./recoverable.h"
#include "./delivery_scheduler.h"
#include "./storage_conditions/storage_conditions.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <utility>
#include <cassert>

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

    std::vector<std::unique_ptr<std::byte[]>> allocate_shards(size_t count, size_t bytes)
    {
        std::vector<std::unique_ptr<std::byte[]>> shards;
        shards.reserve(count);
        for (size_t i = 0; i < count; ++i)
            shards.push_back(std::make_unique<std::byte[]>(bytes));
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

    using Clock = std::chrono::steady_clock;

    Clock::duration retrieval_delay(const StorageConditions &conditions, RackId rack_id,
                                    size_t input_bytes, size_t output_bytes)
    {
        const double microseconds = conditions.get_retrieval_delay(rack_id, input_bytes, output_bytes);
        const auto maximum = std::chrono::duration<double, std::micro>(Clock::duration::max()).count();
        if (!std::isfinite(microseconds) || microseconds < 0 || microseconds >= maximum)
            throw std::invalid_argument("Retrieval delay must be finite, nonnegative and representable");
        return std::chrono::duration_cast<Clock::duration>(
            std::chrono::duration<double, std::micro>(microseconds));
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

std::span<const std::byte> Recoverable::read_available_shard(
    ExtentId extent_number, ShardId shard_number) const
{
    const auto bytes = shard_bytes(extent_size, layout.value());
    const auto &item = extents.at(extent_number.id);
    if (shard_number.id < layout->num_data_shards)
        return {item.data_shards.at(shard_number.id).get(), bytes};
    return {item.parity_shards.at(shard_number.id - layout->num_data_shards).get(), bytes};
}

bool Recoverable::schedule_repair_request(
    ExtentId extent_number, const RepairRequest &request,
    const StorageConditions &conditions, DeliveryScheduler &scheduler) const
{
    assert(!request.shard_ids.empty() && !request.outputs.empty() && request.compute);
    std::vector<std::span<const uint8_t>> inputs;
    bool available = true;
    size_t input_bytes = 0;
    size_t output_bytes = 0;
    for (const auto source : request.shard_ids)
    {
        const auto data = read_available_shard(extent_number, source);
        const auto location = conditions.get_shard_location({extent_number, source});
        assert(location.rack_id == request.rack_id);
        available = conditions.get_machine_status(location) && available;
        inputs.emplace_back(reinterpret_cast<const uint8_t *>(data.data()), data.size());
        input_bytes += data.size();
    }
    for (const auto buffer : request.outputs)
        output_bytes += buffer.size();
    if (!available)
        return false;
    const auto delay = retrieval_delay(conditions, request.rack_id, input_bytes, output_bytes);
    std::vector<std::span<const uint8_t>> outputs(request.outputs.begin(), request.outputs.end());
    const auto compute_start = trace_repair_requests ? Clock::now() : Clock::time_point{};
    request.compute(inputs, request.outputs);
    const auto start = Clock::now();
    scheduler.schedule_at(std::move(outputs), start + delay);
    if (trace_repair_requests)
        request_timings.push_back({
            std::chrono::duration<double, std::milli>(start - compute_start).count(),
            std::chrono::duration<double, std::milli>(delay).count(),
            std::chrono::duration<double, std::milli>(start - repair_started).count(),
            request.outputs.size()});
    return true;
}

std::span<const std::byte> Recoverable::read_shard(
    ExtentId extent_number, ShardId shard_number,
    const ErasureCode &code, const StorageConditions &conditions,
    DeliveryScheduler &scheduler)
{
    const auto stored = read_available_shard(extent_number, shard_number);
    auto arrivals = std::make_shared<ShardQueue>();
    // A rejected start must not cancel an existing session. Once started,
    // always finalize delivery before destroying the local queue.
    scheduler.start(arrivals);
    try
    {
        const LocateShard locate_shard = [&](ShardId source)
            { return conditions.get_shard_location({extent_number, source}); };
        const ScheduleRackRequest schedule_rack_request = [&](const RepairRequest &request)
            { return schedule_repair_request(extent_number, request,
                                              conditions, scheduler); };
        const auto is_shard_available = [&](ShardId source)
            { return conditions.get_machine_status(locate_shard(source)); };
        std::span<const std::byte> result;
        const auto location = locate_shard(shard_number);
        if (!conditions.get_machine_status(location))
        {
            if (trace_repair_requests)
            {
                request_timings.clear();
                request_timings.reserve(layout->num_data_shards + layout->num_parity_shards);
                repair_started = Clock::now();
            }
            std::fill_n(output.get(), stored.size(), std::byte{0});
            const auto status = code.repair(shard_number, arrivals,
                                            {output.get(), stored.size()}, schedule_rack_request,
                                            locate_shard, is_shard_available);
            scheduler.cancel_and_wait();
            if (status != decode_status::success)
                throw std::runtime_error("Shard repair failed");
            result = read_output();
        }
        else
        {
            scheduler.schedule({}, retrieval_delay(conditions, location.rack_id, stored.size(), stored.size()));
            scheduler.finish_scheduling();
            const auto received = arrivals->wait_pop();
            scheduler.cancel_and_wait();
            if (!received)
                throw std::runtime_error("Shard delivery failed");
            result = stored;
        }
        return result;
    }
    catch (...)
    {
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
