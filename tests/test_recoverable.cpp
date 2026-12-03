#include "src/codes/lrc/replica_code.h"
#include "src/delivery_scheduler.h"
#include "src/recoverable.h"
#include "src/storage_conditions/no_congestion_storage_condition.h"
#include <array>
#include <algorithm>
#include <stdexcept>
#include <vector>
#include <gtest/gtest.h>

namespace
{
    class CallbackReplicaCode : public ReplicaCode
    {
    public:
        using ReplicaCode::ReplicaCode;
        std::function<decode_status(size_t, std::shared_ptr<ShardQueue>,
                                    std::span<std::byte>, std::function<bool(size_t)>)>
            on_repair;

        decode_status repair(size_t target, std::shared_ptr<ShardQueue> arrivals,
                             std::span<std::byte> output,
                             std::function<bool(size_t)> request_shard) const override
        {
            return on_repair(target, arrivals, output, request_shard);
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
        NoCongestionStorageCondition conditions{
            {{true, 0.0, 1.0}, {true, 0.0, 1.0}, {true, 0.0, 1.0}}, {}};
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
                    conditions.add_shard({extent, shard}, shard);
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
            expect_contents(data.read_shard(extent, shard, code, conditions, scheduler), extent);
        }
    }
}

TEST_F(RecoverableReplicaTest, RepairsEachUnavailableShardIntoOutput)
{
    for (size_t shard = 0; shard < copies; ++shard)
    {
        SCOPED_TRACE(shard);
        conditions.change_machine_status(shard, false);
        for (size_t extent = 0; extent < expected.size(); ++extent)
        {
            SCOPED_TRACE(extent);
            const auto repaired = data.read_shard(extent, shard, code, conditions, scheduler);
            expect_contents(repaired, extent);
            EXPECT_EQ(repaired.data(), data.read_output().data());
            expect_contents(data.read_output(), extent);
        }
        conditions.change_machine_status(shard, true);
    }
}

TEST_F(RecoverableReplicaTest, RepairsWhenOnlyLastReplicaIsAvailable)
{
    conditions.change_machine_status(0, false);
    conditions.change_machine_status(1, false);
    for (size_t extent = 0; extent < expected.size(); ++extent)
    {
        SCOPED_TRACE(extent);
        expect_contents(data.read_shard(extent, 0, code, conditions, scheduler), extent);
    }
}

TEST_F(RecoverableReplicaTest, AllCopiesUnavailable)
{
    for (size_t machine = 0; machine < copies; ++machine)
        conditions.change_machine_status(machine, false);

    for (size_t extent = 0; extent < expected.size(); ++extent)
    {
        for (size_t shard = 0; shard < copies; ++shard)
        {
            SCOPED_TRACE(::testing::Message()
                         << "extent=" << extent << ", shard=" << shard);
            EXPECT_THROW(data.read_shard(extent, shard, code, conditions, scheduler),
                         std::runtime_error);
        }
    }
}

TEST_F(RecoverableReplicaTest, RequestsAnotherHelperAfterReceivingAnArrival)
{
    CallbackReplicaCode adaptive{extent_size, copies};
    conditions.change_machine_status(0, false);
    adaptive.on_repair = [](size_t target, auto arrivals, auto output, auto request)
    {
        EXPECT_EQ(target, 0u);
        if (!request(1))
            return decode_status::failure;
        const auto first = arrivals->wait_pop();
        if (!first)
            return decode_status::failure;
        EXPECT_EQ(first->shard_id, 1u);
        if (!request(2))
            return decode_status::failure;
        const auto second = arrivals->wait_pop();
        if (!second)
            return decode_status::failure;
        EXPECT_EQ(second->shard_id, 2u);
        std::ranges::copy(second->data, output.begin());
        return decode_status::success;
    };
    expect_contents(data.read_shard(0, 0, adaptive, conditions, scheduler), 0);
}

TEST_F(RecoverableReplicaTest, UnavailableRequestReturnsFalseWithoutAnArrival)
{
    CallbackReplicaCode adaptive{extent_size, copies};
    conditions.change_machine_status(0, false);
    conditions.change_machine_status(1, false);
    adaptive.on_repair = [](size_t, auto arrivals, auto output, auto request)
    {
        EXPECT_FALSE(request(1));
        EXPECT_FALSE(arrivals->try_pop().has_value());
        if (!request(2))
            return decode_status::failure;
        const auto received = arrivals->wait_pop();
        if (!received)
            return decode_status::failure;
        EXPECT_EQ(received->shard_id, 2u);
        std::ranges::copy(received->data, output.begin());
        return decode_status::success;
    };
    expect_contents(data.read_shard(0, 0, adaptive, conditions, scheduler), 0);
}

TEST_F(RecoverableReplicaTest, FinalizesDeliveryAfterRepairFailureOrException)
{
    CallbackReplicaCode failing{extent_size, copies};
    conditions.change_machine_status(0, false);
    for (bool throws : {false, true})
    {
        failing.on_repair = [throws](size_t, auto, auto, auto request) -> decode_status
        {
            EXPECT_TRUE(request(1));
            if (throws)
                throw std::runtime_error("Repair exception");
            return decode_status::failure;
        };
        EXPECT_THROW(data.read_shard(0, 0, failing, conditions, scheduler), std::runtime_error);
        expect_contents(data.read_shard(0, 0, code, conditions, scheduler), 0);
    }
}
