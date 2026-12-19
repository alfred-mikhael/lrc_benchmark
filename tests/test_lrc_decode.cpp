#include "src/codes/lrc/replica_code.h"
#include "src/codes/reed_solomon/reed_solomon.h"
#include "test_shard.h"
#include <gtest/gtest.h>
#include <array>
#include <bit>
#include <set>
#include "repair_scenario.h"
#include "src/delivery_scheduler.h"
#include "src/codes/reed_solomon/cauchy_rs.h"
#include "src/codes/reed_solomon/utils.h"

TEST(LRCDecodeTest, ReplicaDecodesDataAndParityThroughInterface)
{
    ReplicaCode implementation(0, 3);
    const ErasureCode &code = implementation;
    const std::array<std::byte, 2> input{std::byte{42}, std::byte{255}};
    const std::array<shard, 2> parity{{copy_test_shard({1}, input), copy_test_shard({2}, input)}};
    std::array<std::byte, 2> output{};
    ASSERT_EQ(code.decode(ShardId{0}, {}, parity, output), decode_status::success);
    EXPECT_EQ(output, input);
    const std::array<shard, 1> data{{copy_test_shard({0}, input)}};
    output.fill(std::byte{0});
    ASSERT_EQ(code.decode(ShardId{2}, data, {}, output), decode_status::success);
    EXPECT_EQ(output, input);
}

TEST(LRCDecodeTest, ReplicaRejectsInvalidHelpers)
{
    ReplicaCode implementation(0, 3);
    const ErasureCode &code = implementation;
    const std::array<std::byte, 2> input{};
    std::array<std::byte, 2> output{};
    EXPECT_EQ(code.decode(ShardId{0}, {}, {}, output), decode_status::failure);
    for (size_t id : {size_t{0}, size_t{3}})
    {
        const std::array<shard, 1> helpers{{copy_test_shard({id}, input)}};
        EXPECT_EQ(code.decode(ShardId{0}, {}, helpers, output), decode_status::failure);
    }
    const std::array<shard, 2> duplicates{{copy_test_shard({1}, input), copy_test_shard({1}, input)}};
    EXPECT_EQ(code.decode(ShardId{0}, {}, duplicates, output), decode_status::failure);
    const std::array<shard, 1> wrong_size{{copy_test_shard({1}, std::span<const std::byte>(input).first(1))}};
    EXPECT_EQ(code.decode(ShardId{0}, {}, wrong_size, output), decode_status::failure);
    const std::array<shard, 1> missing_storage{{{ShardId{1}, {}, input.size()}}};
    EXPECT_EQ(code.decode(ShardId{0}, {}, missing_storage, output), decode_status::failure);
    const std::array<shard, 1> misplaced{{copy_test_shard({1}, input)}};
    EXPECT_EQ(code.decode(ShardId{0}, misplaced, {}, output), decode_status::failure);
    EXPECT_EQ(code.decode(ShardId{3}, {}, misplaced, output), decode_status::failure);
}

TEST(LRCDecodeTest, ReedSolomonAcceptsExtraHelpersThroughInterface)
{
    ReedSolomonCode implementation(2, 2, 1);
    const ErasureCode &code = implementation;
    const std::array<std::byte, 2> first{std::byte{7}, std::byte{12}};
    const std::array<std::byte, 2> second{std::byte{99}, std::byte{5}};
    std::array<std::byte, 2> p0{}, p1{}, output{};
    code.encode({first, second}, {p0, p1});
    const std::array<shard, 1> data{{copy_test_shard({1}, second)}};
    const std::array<shard, 2> parity{{copy_test_shard({2}, p0), copy_test_shard({3}, p1)}};
    ASSERT_EQ(code.decode(ShardId{0}, data, parity, output), decode_status::success);
    EXPECT_EQ(output, first);
}

namespace
{
class RackRepairTest : public ::testing::TestWithParam<bool>
{
protected:
    // Cauchy packets are 33 bytes: exercise vectorized XOR and its scalar tail.
    static constexpr size_t k = 4, r = 3, bytes = 792;
    std::unique_ptr<ErasureCode> code;
    std::optional<EncodedExtent> extent;

    std::span<const std::byte> original(size_t id) const
    {
        return {extent->shard({id}).get(), bytes};
    }

    void SetUp() override
    {
        if (GetParam()) code = std::make_unique<CauchyReedSolomonCode>(k, r, 8, 3, 2);
        else code = std::make_unique<ReedSolomonCode>(k, r, 2);
        extent.emplace(*code, k * bytes, [id = size_t{0}](auto buffer) mutable {
            for (size_t offset = 0; offset < buffer.size(); ++offset)
                buffer[offset] = std::byte((id * 71 + offset * 13) % 256);
            ++id;
        });
    }

    void check_repair(size_t target, unsigned available, size_t racks, bool reverse)
    {
        const size_t helpers = std::min(static_cast<size_t>(std::popcount(available)), k + CRS_REDUNDANCY);
        RepairScenario scenario(k + r, racks, reverse);
        for (size_t id = 0; id < k + r; ++id)
            scenario.storage.change_machine_status(scenario.locate(id), available & (1u << id));
        if (!available)
        {
            EXPECT_THROW(scenario.start(*extent, target), std::runtime_error);
            return;
        }
        auto context = scenario.start(*extent, target);
        const auto status = code->repair(context);
        ASSERT_EQ(status, helpers < k ? decode_status::failure : decode_status::success);
        if (helpers < k)
        {
            EXPECT_FALSE(scenario.scheduler.network_wait());
            return;
        }

        std::set<ShardId> requested;
        std::set<RackId> requested_racks;
        for (const auto &request : select_repair_requests({target}, k + r, k + CRS_REDUNDANCY, context))
        {
            requested_racks.insert(request.rack_id);
            for (auto id : request.shard_ids)
            {
                EXPECT_NE(id.id, target);
                EXPECT_TRUE(available & (1u << id.id));
                EXPECT_TRUE(requested.insert(id).second);
                EXPECT_EQ(scenario.locate(id.id).rack_id, request.rack_id);
            }
        }
        EXPECT_EQ(requested.size(), helpers);
        check_rack_count(available, racks, helpers, requested_racks.size());
        std::vector<shard> data, parity;
        for (const ShardId id : requested)
            (id.id < k ? data : parity).push_back({id, extent->shard(id), bytes});
        std::vector<std::byte> direct(bytes);
        ASSERT_EQ(code->decode(ShardId{target}, data, parity, direct), decode_status::success);
        EXPECT_TRUE(std::ranges::equal(std::span(context.output.get(), bytes), direct));
        EXPECT_TRUE(std::ranges::equal(direct, original(target)));
    }

    void check_rack_count(unsigned available, size_t racks, size_t helpers, size_t actual)
    {
        if constexpr (CRS_REDUNDANCY > 0)
        {
            std::set<size_t> healthy_racks;
            for (size_t id = 0; id < k + r; ++id)
                if (available & (1u << id))
                    healthy_racks.insert(id % racks);
            EXPECT_EQ(actual, std::min(helpers, healthy_racks.size()));
            return;
        }

        // Enumerate rack subsets independently of the production greedy algorithm.
        size_t minimum = racks;
        for (unsigned subset = 0; subset < (1u << racks); ++subset)
        {
            size_t count = 0;
            for (size_t id = 0; id < k + r; ++id)
                if ((available & (1u << id)) && (subset & (1u << (id % racks)))) ++count;
            if (count >= helpers) minimum = std::min(minimum, static_cast<size_t>(std::popcount(subset)));
        }
        EXPECT_EQ(actual, minimum);
    }
};

TEST_P(RackRepairTest, MatchesDirectDecodingAcrossFailuresLayoutsAndArrivalOrders)
{
    for (size_t racks : {1u, 2u, 4u, 7u})
        for (size_t target = 0; target < k; ++target)
            for (unsigned available = 0; available < (1u << (k + r)); ++available)
                if (!(available & (1u << target)))
                    for (bool reverse : {false, true})
                    {
                        SCOPED_TRACE(::testing::Message() << racks << ":" << target << ":" << available << ":" << reverse);
                        check_repair(target, available, racks, reverse);
                    }
}

TEST_P(RackRepairTest, LocalRepairWaitsForAllComputationStages)
{
    RepairScenario scenario(k + r, 1);
    const auto local = scenario.locate(0);
    for (size_t id = 2; id < k + r; ++id)
        scenario.storage.move_shard({{0}, {id}}, local);
    scenario.storage.change_machine_status(scenario.locate(1), false);
    auto context = scenario.start(*extent, 1);
    ASSERT_EQ(code->repair(context), decode_status::success);
    // Reads overlap at one byte per microsecond. Aggregation charges coefficient
    // preparation, one rack computation and XOR. Direct repair charges decode.
    const auto disk = scenario.storage.get_disk_read_delay(local, bytes);
    const auto computation = std::chrono::microseconds{CRS_REDUNDANCY == 0 ? 15 : 5};
    EXPECT_EQ(scenario.scheduler.now(), sim_time::after_microseconds({}, disk.count()) + computation);
    EXPECT_TRUE(std::ranges::equal(std::span(context.output.get(), bytes), original(1)));
}

#if CRS_REDUNDANCY > 0
TEST(HedgedReadTest, VisitsEachAvailableRackBeforeReusingOne)
{
    RepairScenario scenario(10, 3);
    scenario.storage.change_machine_status(scenario.locate(1), false);
    ReedSolomonCode code(5, 5, 1);
    EncodedExtent data(code, 5);
    auto context = scenario.start(data, 0);
    const auto requests = select_repair_requests({0}, 10, 5, context);
    const std::array<size_t, 5> expected{3, 4, 2, 6, 7};
    ASSERT_EQ(requests.size(), expected.size());
    for (size_t i = 0; i < requests.size(); ++i)
    {
        EXPECT_EQ(requests[i].mode, RequestMode::direct);
        EXPECT_EQ(requests[i].rack_id, RackId{i % 3});
        ASSERT_EQ(requests[i].shard_ids.size(), 1u);
        EXPECT_EQ(requests[i].shard_ids.front(), ShardId{expected[i]});
    }
}

TEST_P(RackRepairTest, SlowHelperDoesNotBlockEarlierArrivalsFromTheSameRack)
{
    RepairScenario scenario(k + r, 1);
    scenario.storage.change_machine_status(scenario.locate(k - 1), false);
    auto context = scenario.start(*extent, k - 1);
    // With shard 3 missing, shards 0, 1, 2 and 4 arrive before shard 5's disk read.
    const auto slow_read = scenario.storage.get_disk_read_delay(scenario.locate(5), bytes);
    ASSERT_EQ(code->repair(context), decode_status::success);
    EXPECT_TRUE(std::ranges::equal(std::span(context.output.get(), bytes), original(k - 1)));
    EXPECT_LT(scenario.scheduler.now(), sim_time::after_microseconds({}, slow_read.count()));
    auto extra = context.receive();
    ASSERT_TRUE(extra);
    const auto &batch = std::get<DirectShardResponse>(extra->payload);
    ASSERT_EQ(batch.data.size(), 1u);
    EXPECT_EQ(batch.data.front().shard_id, ShardId{5});
}
#endif

TEST_P(RackRepairTest, PendingRequestsOwnBuffersAfterSubmissionException)
{
    RepairScenario scenario(k + r, k + r);
    auto context = scenario.start(*extent, 0);
    std::weak_ptr<const std::byte[]> observed = extent->shard({1});
    const auto owners = observed.use_count();
    ASSERT_TRUE(context.submit(RequestParameters::direct({1}, {1})));
    ASSERT_TRUE(context.submit(RequestParameters::direct({2}, {2})));
    EXPECT_THROW(context.submit(RequestParameters::direct({0}, {3})), std::invalid_argument);
    EXPECT_GT(observed.use_count(), owners);
    for (size_t i = 1; i <= 2; ++i)
    {
        auto response = context.receive();
        ASSERT_TRUE(response);
        const auto &batch = std::get<DirectShardResponse>(response->payload);
        ASSERT_EQ(batch.data.size(), 1u);
        EXPECT_EQ(batch.data.front().storage, extent->shard({i}));
    }
    EXPECT_FALSE(scenario.scheduler.network_wait());
    EXPECT_EQ(observed.use_count(), owners);
}

INSTANTIATE_TEST_SUITE_P(ReedSolomonVariants, RackRepairTest, ::testing::Bool());
}

TEST(LRCDecodeTest, ReplicaRepairMatchesDirectDecodeWithoutCopyBuffers)
{
    ReplicaCode code(0, 3);
    EncodedExtent extent(code, 2, [](auto bytes) {
        bytes[0] = std::byte{42};
        bytes[1] = std::byte{255};
    });
    RepairScenario scenario(3, 1);
    scenario.storage.change_machine_status(scenario.locate(0), false);
    scenario.storage.change_machine_status(scenario.locate(1), false);
    auto context = scenario.start(extent, 0);
    ASSERT_EQ(code.repair(context), decode_status::success);
    const std::array<shard, 1> helpers{{{2, extent.shard({2}), 2}}};
    std::array<std::byte, 2> direct{};
    ASSERT_EQ(code.decode({0}, {}, helpers, direct), decode_status::success);
    EXPECT_TRUE(std::ranges::equal(std::span(context.output.get(), 2), direct));
    EXPECT_EQ(scenario.scheduler.now(), sim_time::TimePoint{} + std::chrono::microseconds{11});
}
