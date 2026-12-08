#include "src/codes/lrc/replica_code.h"
#include "src/delivery_scheduler.h"
#include "src/recoverable.h"
#include "src/storage_conditions/no_congestion_storage_condition.h"
#include <array>
#include <algorithm>
#include <stdexcept>
#include <vector>
#include <chrono>
#include <thread>
#include <gtest/gtest.h>

namespace
{
    class CallbackReplicaCode : public ReplicaCode
    {
    public:
        using ReplicaCode::ReplicaCode;
        mutable std::vector<std::unique_ptr<uint8_t[]>> buffers;
        std::function<decode_status(ShardId, std::shared_ptr<ShardQueue>,
            std::span<std::byte>, ScheduleRackRequest, LocateShard, std::function<bool(ShardId)>)> on_repair;

        RepairRequest request(RackId rack, std::vector<ShardId> ids, size_t bytes) const
        {
            RepairRequest result{rack, std::move(ids), {}, {}};
            for (size_t i = 0; i < result.shard_ids.size(); ++i)
            {
                buffers.push_back(std::make_unique<uint8_t[]>(bytes));
                result.outputs.emplace_back(buffers.back().get(), bytes);
            }
            result.compute = [](auto inputs, auto outputs) {
                for (size_t i = 0; i < inputs.size(); ++i)
                    std::ranges::copy(inputs[i], outputs[i].begin());
            };
            return result;
        }

        decode_status repair(ShardId target, std::shared_ptr<ShardQueue> arrivals,
                             std::span<std::byte> output, ScheduleRackRequest schedule,
                             LocateShard locate, std::function<bool(ShardId)> available) const override
        {
            return on_repair(target, arrivals, output, schedule, locate, available);
        }
    };

    class RecordingConditions : public NoCongestionStorageCondition
    {
    public:
        using NoCongestionStorageCondition::NoCongestionStorageCondition;
        mutable std::vector<std::array<size_t, 3>> requests;
        double extra_delay = 0;
        double get_retrieval_delay(RackId rack, size_t inputs, size_t outputs) const override
        {
            requests.push_back({rack.id, inputs, outputs});
            return extra_delay + NoCongestionStorageCondition::get_retrieval_delay(rack, inputs, outputs);
        }
    };

    class RecoverableReplicaTest : public ::testing::Test
    {
    protected:
        static constexpr size_t extent_size = 8;
        static constexpr size_t data_size = 13;
        static constexpr size_t copies = 3; // Original data shard plus two replicas.
        ReplicaCode code{extent_size, copies};
        Recoverable data{data_size, extent_size};
        RecordingConditions conditions{
            {{true, 7, 0.0, 1.0, 10.0, {{MachineId{0}, {true}}, {MachineId{1}, {true}}, {MachineId{2}, {true}}}}}, {}};
        DeliveryScheduler scheduler;
        std::array<std::array<std::byte, extent_size>, 2> expected{};

        void SetUp() override
        {
            for (size_t offset = 0; offset < data_size; ++offset)
            {
                const auto value = static_cast<std::byte>(offset + 1);
                data.write(value, offset);
                expected[offset / extent_size][offset % extent_size] = value;
            }
            data.set_layout(code.get_layout_info());
            data.encode(code);
            for (size_t extent = 0; extent < expected.size(); ++extent)
                for (size_t shard = 0; shard < copies; ++shard)
                    conditions.add_shard({extent, shard}, {7, shard});
        }

        void expect_contents(std::span<const std::byte> actual, size_t extent)
        {
            EXPECT_EQ((std::vector<std::byte>{actual.begin(), actual.end()}),
                      (std::vector<std::byte>{expected[extent].begin(), expected[extent].end()}));
        }
    };
}

TEST_F(RecoverableReplicaTest, HealthyReadsMatchEncodedDataAndPadding)
{
    ASSERT_EQ(data.get_num_extents(), expected.size());
    for (size_t extent = 0; extent < expected.size(); ++extent)
    {
        SCOPED_TRACE(extent);
        for (size_t shard = 0; shard < copies; ++shard)
        {
            SCOPED_TRACE(shard);
            expect_contents(data.read_shard(ExtentId{extent}, ShardId{shard}, code, conditions, scheduler), extent);
        }
    }
}

TEST_F(RecoverableReplicaTest, RepairsEachUnavailableShardIntoOutput)
{
    for (size_t shard = 0; shard < copies; ++shard)
    {
        SCOPED_TRACE(shard);
        conditions.change_machine_status({7, shard}, false);
        for (size_t extent = 0; extent < expected.size(); ++extent)
        {
            SCOPED_TRACE(extent);
            const auto repaired = data.read_shard(ExtentId{extent}, ShardId{shard}, code, conditions, scheduler);
            expect_contents(repaired, extent);
            EXPECT_EQ(repaired.data(), data.read_output().data());
            expect_contents(data.read_output(), extent);
        }
        conditions.change_machine_status({7, shard}, true);
    }
}

TEST_F(RecoverableReplicaTest, RepairsWhenOnlyLastReplicaIsAvailable)
{
    conditions.change_machine_status({7, 0}, false);
    conditions.change_machine_status({7, 1}, false);
    for (size_t extent = 0; extent < expected.size(); ++extent)
    {
        SCOPED_TRACE(extent);
        expect_contents(data.read_shard(ExtentId{extent}, ShardId{0}, code, conditions, scheduler), extent);
    }
}

TEST_F(RecoverableReplicaTest, AllCopiesUnavailable)
{
    for (size_t machine = 0; machine < copies; ++machine)
        conditions.change_machine_status({7, machine}, false);

    for (size_t extent = 0; extent < expected.size(); ++extent)
    {
        for (size_t shard = 0; shard < copies; ++shard)
        {
            SCOPED_TRACE(::testing::Message()
                         << "extent=" << extent << ", shard=" << shard);
            EXPECT_THROW(data.read_shard(ExtentId{extent}, ShardId{shard}, code, conditions, scheduler),
                         std::runtime_error);
        }
    }
}


TEST_F(RecoverableReplicaTest, RequestsAnotherHelperAfterReceivingAnArrival)
{
    CallbackReplicaCode adaptive{extent_size, copies};
    conditions.change_machine_status({7, 0}, false);
    adaptive.on_repair = [&](ShardId target, auto arrivals, auto output, auto schedule, auto locate, auto available) {
        EXPECT_EQ(target, ShardId{0});
        EXPECT_FALSE(available(ShardId{0}));
        EXPECT_TRUE(available(ShardId{1}));
        EXPECT_EQ(locate(ShardId{2}), (MachineLocation{7, 2}));
        for (size_t id : {1u, 2u})
        {
            auto request = adaptive.request(RackId{7}, {ShardId{id}}, output.size());
            if (!schedule(request)) return decode_status::failure;
            const auto batch = arrivals->wait_pop();
            if (!batch) return decode_status::failure;
            EXPECT_EQ(batch->front().data(), request.outputs.front().data());
            std::ranges::copy(std::as_bytes(batch->front()), output.begin());
        }
        return decode_status::success;
    };
    expect_contents(data.read_shard(ExtentId{0}, ShardId{0}, adaptive, conditions, scheduler), 0);
}

TEST_F(RecoverableReplicaTest, MultiInputMultiOutputUsesOneRackDelay)
{
    CallbackReplicaCode adaptive{extent_size, copies};
    conditions.change_machine_status({7, 0}, false);
    adaptive.on_repair = [&](ShardId, auto arrivals, auto output, auto schedule, auto, auto) {
        auto request = adaptive.request(RackId{7}, {ShardId{1}, ShardId{2}}, output.size());
        if (!schedule(request)) return decode_status::failure;
        const auto batch = arrivals->wait_pop();
        if (!batch) return decode_status::failure;
        EXPECT_EQ(batch->size(), 2u);
        for (size_t i = 0; i < batch->size(); ++i)
        {
            EXPECT_EQ((*batch)[i].data(), request.outputs[i].data());
            expect_contents(std::as_bytes((*batch)[i]), 0);
        }
        std::ranges::copy(std::as_bytes(batch->front()), output.begin());
        return decode_status::success;
    };
    expect_contents(data.read_shard(ExtentId{0}, ShardId{0}, adaptive, conditions, scheduler), 0);
    EXPECT_EQ(conditions.requests, (std::vector<std::array<size_t, 3>>{{7, 16, 16}}));
}

TEST_F(RecoverableReplicaTest, AggregationTransferStartsAfterSynchronousComputation)
{
    using Clock = std::chrono::steady_clock;
    CallbackReplicaCode adaptive{extent_size, copies};
    conditions.change_machine_status({7, 0}, false);
    conditions.extra_delay = 20000; // 20 ms, independent of the computation time.
    adaptive.on_repair = [&](ShardId, auto arrivals, auto output, auto schedule, auto, auto) {
        auto request = adaptive.request(RackId{7}, {ShardId{1}, ShardId{2}}, output.size());
        request.outputs.resize(1);
        Clock::time_point computed;
        request.compute = [&](auto inputs, auto outputs) {
            EXPECT_EQ(inputs.size(), 2u);
            std::this_thread::sleep_for(std::chrono::milliseconds(30));
            std::ranges::copy(inputs.front(), outputs.front().begin());
            computed = Clock::now();
        };
        if (!schedule(request)) return decode_status::failure;
        EXPECT_EQ(request.outputs.front().front(), 1u); // Already computed on return.
        const auto batch = arrivals->wait_pop();
        EXPECT_GE(Clock::now() - computed, std::chrono::milliseconds(20));
        if (!batch) return decode_status::failure;
        std::ranges::copy(std::as_bytes(batch->front()), output.begin());
        return decode_status::success;
    };
    expect_contents(data.read_shard(ExtentId{0}, ShardId{0}, adaptive, conditions, scheduler), 0);
    EXPECT_EQ(conditions.requests, (std::vector<std::array<size_t, 3>>{{7, 16, 8}}));
}

TEST_F(RecoverableReplicaTest, UnavailableInputRejectsWholeRequestWithoutComputing)
{
    CallbackReplicaCode adaptive{extent_size, copies};
    conditions.change_machine_status({7, 0}, false);
    conditions.change_machine_status({7, 1}, false);
    adaptive.on_repair = [&](ShardId, auto arrivals, auto output, auto schedule, auto, auto) {
        auto rejected = adaptive.request(RackId{7}, {ShardId{1}, ShardId{2}}, output.size());
        rejected.compute = [](auto, auto) { ADD_FAILURE() << "Rejected request computed"; };
        EXPECT_FALSE(schedule(rejected));
        EXPECT_TRUE(conditions.requests.empty());
        EXPECT_FALSE(arrivals->try_pop().has_value());
        auto accepted = adaptive.request(RackId{7}, {ShardId{2}}, output.size());
        if (!schedule(accepted)) return decode_status::failure;
        const auto batch = arrivals->wait_pop();
        if (!batch) return decode_status::failure;
        std::ranges::copy(std::as_bytes(batch->front()), output.begin());
        return decode_status::success;
    };
    expect_contents(data.read_shard(ExtentId{0}, ShardId{0}, adaptive, conditions, scheduler), 0);
}

TEST_F(RecoverableReplicaTest, FinalizesDeliveryAndPreservesCodeBuffersAfterFailureOrException)
{
    CallbackReplicaCode failing{extent_size, copies};
    conditions.change_machine_status({7, 0}, false);
    conditions.extra_delay = 1000000;
    for (bool throws : {false, true})
    {
        std::shared_ptr<ShardQueue> captured;
        failing.on_repair = [&](ShardId, auto arrivals, auto output, auto schedule, auto, auto) -> decode_status {
            captured = arrivals;
            EXPECT_TRUE(schedule(failing.request(RackId{7}, {ShardId{1}}, output.size())));
            if (throws) throw std::runtime_error("Repair exception");
            return decode_status::failure;
        };
        EXPECT_THROW(data.read_shard(ExtentId{0}, ShardId{0}, failing, conditions, scheduler), std::runtime_error);
        EXPECT_FALSE(captured->wait_pop().has_value());
        expect_contents(std::as_bytes(std::span(failing.buffers.back().get(), extent_size)), 0);
    }
    conditions.extra_delay = 0;
    expect_contents(data.read_shard(ExtentId{0}, ShardId{0}, code, conditions, scheduler), 0);
}

TEST_F(RecoverableReplicaTest, ComputationExceptionCancelsPriorPendingRequest)
{
    CallbackReplicaCode failing{extent_size, copies};
    conditions.change_machine_status({7, 0}, false);
    conditions.extra_delay = 1000000;
    std::shared_ptr<ShardQueue> captured;
    failing.on_repair = [&](ShardId, auto arrivals, auto output, auto schedule, auto, auto) {
        captured = arrivals;
        EXPECT_TRUE(schedule(failing.request(RackId{7}, {ShardId{1}}, output.size())));
        auto request = failing.request(RackId{7}, {ShardId{2}}, output.size());
        request.compute = [](auto, auto) { throw std::runtime_error("Compute exception"); };
        schedule(request);
        return decode_status::success;
    };
    EXPECT_THROW(data.read_shard(ExtentId{0}, ShardId{0}, failing, conditions, scheduler), std::runtime_error);
    EXPECT_FALSE(captured->wait_pop().has_value());
    conditions.extra_delay = 0;
    expect_contents(data.read_shard(ExtentId{0}, ShardId{0}, code, conditions, scheduler), 0);
}

TEST_F(RecoverableReplicaTest, RepairsAcrossRackOutage)
{
    conditions.add_rack({true, 8, 0, 1, 10, {{MachineId{0}, {true}}}});
    conditions.move_shard({0, 2}, {8, 0});
    conditions.change_rack_status(RackId{7}, false);
    expect_contents(data.read_shard(ExtentId{0}, ShardId{0}, code, conditions, scheduler), 0);
    EXPECT_EQ(conditions.requests, (std::vector<std::array<size_t, 3>>{{8, 8, 8}}));
}
