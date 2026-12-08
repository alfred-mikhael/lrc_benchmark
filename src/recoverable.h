#pragma once
#include <memory>
#include <filesystem>
#include <vector>
#include <span>
#include <optional>
#include <chrono>
#include "src/codes/erasure_code.h"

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
    std::chrono::steady_clock::time_point repair_started;

    // Returns a borrowed view into extent storage without initiating repair or
    // scheduling delivery. Requires an installed layout, valid indices, and
    // availability already established by the caller. Delivery delays are
    // handled separately so helper-shard retrievals can overlap.
    std::span<const std::byte> read_available_shard(
        ExtentId extent_number, ShardId shard_number) const;

    bool schedule_repair_request(
        ExtentId extent_number, const RepairRequest &request,
        const StorageConditions &conditions, DeliveryScheduler &scheduler) const;

public:
    // TEMPORARY: paired timing experiment; does not change scheduling.
    struct RequestTiming
    {
        double computation_ms;
        double transfer_ms;
        double finished_ms;
        size_t outputs;
    };
    bool trace_repair_requests = false;
    mutable std::vector<RequestTiming> request_timings;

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
    // Computation is synchronous; coefficients belong to its closure. Accepted
    // output buffers are owned by the code and must remain valid and unchanged
    // through delivery finalization, even when repair returns early or throws.
    // Delay is calculated once per rack request using total input/output bytes.
    // Simulated transfer starts after synchronous computation finishes.
    // Indices are zero-based: data first, then parity at num_data_shards.
    // Requires valid indices and locations, a layout compatible with code, and
    // valid parity for repairs. Conditions remain unchanged throughout the call.
    // Throws std::runtime_error if repair fails.
    // Healthy reads borrow extent storage; repaired reads borrow output and are
    // overwritten by the next repair. Storage replacement may invalidate either.
    // Calls sharing output or code workspace must not repair concurrently.
    // Requires an idle scheduler, used exclusively for this call. Delivery is
    // finalized before return or exception, so the scheduler can be reused.
    std::span<const std::byte> read_shard(
        ExtentId extent_number, ShardId shard_number,
        const ErasureCode &code, const StorageConditions &conditions,
        DeliveryScheduler &scheduler);
    // Borrows the reusable output buffer; contents are meaningful after a
    // successful repair and may be overwritten by the next repair.
    std::span<const std::byte> read_output() const;
};

struct extent
{
    std::vector<std::unique_ptr<std::byte[]>> data_shards;
    std::vector<std::unique_ptr<std::byte[]>> parity_shards;
};
