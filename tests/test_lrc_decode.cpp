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
    using Buffers = std::vector<std::vector<std::byte>>;
    std::shared_ptr<Buffers> storage = std::make_shared<Buffers>(k + r, std::vector<std::byte>(bytes));
    Buffers &buffers = *storage;

    std::shared_ptr<const std::byte[]> read_buffer(ShardId id) const
    {
        return {storage, buffers[id.id].data()};
    }

    void SetUp() override
    {
        if (GetParam()) code = std::make_unique<CauchyReedSolomonCode>(k, r, 8, 3, 2);
        else code = std::make_unique<ReedSolomonCode>(k, r, 2);
        std::vector<std::span<const std::byte>> data;
        std::vector<std::span<std::byte>> parity;
        for (size_t id = 0; id < k; ++id)
        {
            for (size_t offset = 0; offset < bytes; ++offset)
                buffers[id][offset] = std::byte((id * 71 + offset * 13) % 256);
            data.push_back(buffers[id]);
        }
        for (size_t id = k; id < k + r; ++id) parity.push_back(buffers[id]);
        code->encode(data, parity);
    }

    void check_repair(size_t target, unsigned available, size_t racks, bool reverse)
    {
        const size_t helpers = std::min(static_cast<size_t>(std::popcount(available)), k + CRS_REDUNDANCY);
        RepairScenario scenario(k + r, racks, reverse);
        for (size_t id = 0; id < k + r; ++id)
            scenario.storage.change_machine_status(scenario.locate(id), available & (1u << id));
        std::set<ShardId> requested;
        std::set<RackId> requested_racks;
        auto read = [&](ShardId id) {
            EXPECT_NE(id.id, target);
            EXPECT_TRUE(available & (1u << id.id));
            EXPECT_TRUE(requested.insert(id).second);
            requested_racks.insert(scenario.locate(id.id).rack_id);
            return read_buffer(id);
        };
        auto output = std::make_shared<std::byte[]>(bytes);
        RepairContext context{scenario.scheduler, scenario.storage, {0},
            scenario.locate(available ? std::countr_zero(available) : 0),
            scenario.selection, read, output, bytes};
        const auto status = code->repair({target}, context);
        ASSERT_EQ(status, helpers < k ? decode_status::failure : decode_status::success);
        if (helpers < k) { EXPECT_TRUE(requested.empty()); return; }
        EXPECT_EQ(requested.size(), helpers);
        check_rack_count(available, racks, helpers, requested_racks.size());
        std::vector<shard> data, parity;
        for (const ShardId id : requested)
            (id.id < k ? data : parity).push_back({id, read_buffer(id), bytes});
        std::vector<std::byte> direct(bytes);
        ASSERT_EQ(code->decode(ShardId{target}, data, parity, direct), decode_status::success);
        EXPECT_TRUE(std::ranges::equal(std::span(output.get(), bytes), direct));
        EXPECT_EQ(direct, buffers[target]);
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
    RepairContext context{scenario.scheduler, scenario.storage, {0}, local, scenario.selection,
        [this](ShardId id) { return read_buffer(id); }, std::make_shared<std::byte[]>(bytes), bytes};
    ASSERT_EQ(code->repair({1}, context), decode_status::success);
    // Reads overlap at one byte per microsecond. Aggregation charges coefficient
    // preparation, one rack computation and XOR. Direct repair charges decode.
    const auto disk = scenario.storage.get_disk_read_delay(local, bytes);
    const auto computation = std::chrono::microseconds{CRS_REDUNDANCY == 0 ? 15 : 5};
    EXPECT_EQ(scenario.scheduler.now(), sim_time::after_microseconds({}, disk.count()) + computation);
    EXPECT_TRUE(std::ranges::equal(std::span(context.output.get(), bytes), buffers[1]));
}

#if CRS_REDUNDANCY > 0
TEST(HedgedReadTest, VisitsEachAvailableRackBeforeReusingOne)
{
    RepairScenario scenario(10, 3);
    scenario.storage.change_machine_status(scenario.locate(1), false);
    RepairContext context{scenario.scheduler, scenario.storage, {0}, scenario.locate(0),
        scenario.selection, {}, {}, 1};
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
    RepairContext context{scenario.scheduler, scenario.storage, {0}, scenario.locate(0),
        scenario.selection, [this](ShardId id) { return read_buffer(id); },
        std::make_shared<std::byte[]>(bytes), bytes};
    // With shard 3 missing, shards 0, 1, 2 and 4 arrive before shard 5's disk read.
    const auto slow_read = scenario.storage.get_disk_read_delay(scenario.locate(5), bytes);
    ASSERT_EQ(code->repair({k - 1}, context), decode_status::success);
    EXPECT_TRUE(std::ranges::equal(std::span(context.output.get(), bytes), buffers[k - 1]));
    EXPECT_LT(scenario.scheduler.now(), sim_time::after_microseconds({}, slow_read.count()));
    auto extra = receive_repair(scenario.scheduler);
    ASSERT_TRUE(extra);
    const auto &batch = std::get<DirectShardResponse>(extra->payload);
    ASSERT_EQ(batch.data.size(), 1u);
    EXPECT_EQ(batch.data.front().shard_id, ShardId{5});
}
#endif

TEST_P(RackRepairTest, PendingRequestsOwnBuffersAfterSubmissionException)
{
    RepairScenario scenario(k + r, k + r);
    size_t reads = 0;
    auto read = [&](ShardId id) {
        if (++reads == 3)
            throw std::runtime_error("Submission failed");
        return read_buffer(id);
    };
    RepairContext context{scenario.scheduler, scenario.storage, {0}, scenario.locate(1),
        scenario.selection, read, std::make_shared<std::byte[]>(bytes), bytes};
    EXPECT_THROW(code->repair({0}, context), std::runtime_error);
    std::weak_ptr<Buffers> observed = storage;
    storage.reset();
    EXPECT_FALSE(observed.expired());
    for (size_t i = 0; i < 2; ++i)
    {
        auto response = receive_repair(scenario.scheduler);
        ASSERT_TRUE(response);
        EXPECT_EQ(std::holds_alternative<AggregateResponse>(response->payload), CRS_REDUNDANCY == 0);
    }
    EXPECT_FALSE(scenario.scheduler.network_wait());
    EXPECT_TRUE(observed.expired());
}

INSTANTIATE_TEST_SUITE_P(ReedSolomonVariants, RackRepairTest, ::testing::Bool());
}

TEST(LRCDecodeTest, ReplicaRepairMatchesDirectDecodeWithoutCopyBuffers)
{
    ReplicaCode code(0, 3);
    auto input = std::make_shared<std::byte[]>(2);
    input[0] = std::byte{42};
    input[1] = std::byte{255};
    RepairScenario scenario(3, 1);
    scenario.storage.change_machine_status(scenario.locate(1), false);
    auto read = [&](ShardId id) {
        EXPECT_EQ(id, ShardId{2});
        return input;
    };
    auto output = std::make_shared<std::byte[]>(2);
    RepairContext context{scenario.scheduler, scenario.storage, {0}, scenario.locate(2),
        scenario.selection, read, output, 2};
    ASSERT_EQ(code.repair({0}, context), decode_status::success);
    const std::array<shard, 1> helpers{{{2, input, 2}}};
    std::array<std::byte, 2> direct{};
    ASSERT_EQ(code.decode({0}, {}, helpers, direct), decode_status::success);
    EXPECT_TRUE(std::ranges::equal(std::span(output.get(), 2), direct));
    EXPECT_EQ(scenario.scheduler.now(), sim_time::TimePoint{} + std::chrono::microseconds{11});
}
