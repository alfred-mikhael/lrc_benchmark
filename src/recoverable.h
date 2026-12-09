#pragma once
#include <memory>
#include <filesystem>
#include <vector>
#include <span>
#include <optional>
#include "src/codes/erasure_code.h"
#include "machine_selection.h"
#include "network_conditions/network_conditions.h"

class StorageConditions;
class DeliveryScheduler;

/**
 * Interface layer between data and LRCs.
 * Owns shard storage. Borrowed views must not outlive their backing storage.
 * Writes and layout changes must not run concurrently with readers or repairs
 * using that storage.
 */
class Recoverable
{
private:
    size_t extent_size;
    size_t data_size;
    std::optional<layout_info> layout;
    std::vector<struct extent> extents;
    std::unique_ptr<std::byte[]> output;

    // Returns a borrowed view into extent storage without initiating repair or
    // scheduling delivery. Requires an installed layout, valid indices, and
    // availability already established by the caller.
    std::span<const std::byte> read_available_shard(
        ExtentId extent_number, ShardId shard_number) const;

    bool schedule_repair_request(
        ExtentId extent_number, const RepairRequest &request,
        const StorageConditions &conditions, DeliveryScheduler &scheduler,
        MachineLocation reconstruction, MachineSelectionPolicy &selection) const;

public:
    Recoverable(const std::filesystem::path &path, size_t extent_size);
    Recoverable(size_t data_size, size_t extent_size);

    // Requires an installed layout compatible with code; mismatch is undefined
    // behavior. On successful completion, parity represents the current data.
    void encode(const ErasureCode &code);
    // Copies the layout. May be called after encoding; invalidates parity.
    // Changes to shard counts or symbol size must preserve the logical data
    // while repartitioning/padding storage as needed. May invalidate borrowed views.
    void set_layout(layout_info const &layout_info);

    // Replaces the logical data with the file contents; invalidates parity and
    // may invalidate borrowed views.
    void write(const std::filesystem::path &path);
    // Requires offset < data_size. Changes logical data and invalidates parity;
    // does not automatically recompute it.
    void write(std::byte byte, size_t offset);

    size_t get_num_extents() const { return extents.size(); };
    size_t get_extent_size() const { return extent_size; };

    // Reads a stored shard if its rack and machine are alive; otherwise lets the
    // code request rack-local aggregation and repair into output. Requests check
    // all sources before computation and never recursively repair helpers.
    // Computation runs asynchronously after input arrival. The code owns output
    // buffers and keeps their allocations stable until this call finishes, even
    // when repair returns early or throws. Only the computation may modify them
    // before delivery; decoding consumes the delivered results.
    // Indices are zero-based: data first, then parity at num_data_shards.
    // Requires valid indices and locations, a layout compatible with code, and
    // valid parity for repairs. Conditions remain unchanged throughout the call.
    // Throws std::runtime_error if repair fails.
    // Healthy reads borrow extent storage; repaired reads borrow output and are
    // overwritten by the next repair. Storage replacement may invalidate either.
    // Calls sharing output or code workspace must not repair concurrently.
    // Requires an idle scheduler, used exclusively for this call. Delivery is
    // finalized before return or exception, so the scheduler can be reused.
    // Network is a configured, idle scenario copied for this repair. Healthy
    // reads return immediately without starting the scheduler or using network.
    // Selection owns its RNG independently of network and availability sampling.
    // Both reconstruction and aggregation use the supplied policy. Aggregation
    // candidates are the request's distinct healthy helper machines.
    std::span<const std::byte> read_shard(
        ExtentId extent_number, ShardId shard_number,
        const ErasureCode &code, const StorageConditions &conditions,
        DeliveryScheduler &scheduler, NetworkConditions network,
        MachineSelectionPolicy &selection);

    // Validates the target indices and placement of every shard in the extent.
    // Healthy targets use their own machine without invoking the policy. Failed
    // targets select among distinct healthy machines holding extent shards.
    // Throws runtime_error if none exist; does not change placement or storage.
    MachineLocation find_reconstruction_node(
        ExtentId extent_number, ShardId shard_number,
        const StorageConditions &conditions, MachineSelectionPolicy &selection) const;
    // Borrows the reusable output buffer; contents are meaningful after a
    // successful repair and may be overwritten by the next repair.
    std::span<const std::byte> read_output() const;
};

struct extent
{
    std::vector<std::unique_ptr<std::byte[]>> data_shards;
    std::vector<std::unique_ptr<std::byte[]>> parity_shards;
};
