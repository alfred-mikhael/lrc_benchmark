#include "src/codes/lrc/replica_code.h"
#include "src/codes/reed_solomon/reed_solomon.h"
#include <gtest/gtest.h>
#include <array>
#include <bit>
#include <set>
#include "src/codes/reed_solomon/cauchy_rs.h"
#include "src/codes/reed_solomon/utils.h"

TEST(LRCDecodeTest, ReplicaDecodesDataAndParityThroughInterface)
{
    ReplicaCode implementation(0, 3);
    const ErasureCode &code = implementation;
    const std::array<std::byte, 2> input{std::byte{42}, std::byte{255}};
    const std::array<shard, 2> parity{{{1, input}, {2, input}}};
    std::array<std::byte, 2> output{};
    ASSERT_EQ(code.decode(ShardId{0}, {}, parity, output), decode_status::success);
    EXPECT_EQ(output, input);
    const std::array<shard, 1> data{{{0, input}}};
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
        const std::array<shard, 1> helpers{{{id, input}}};
        EXPECT_EQ(code.decode(ShardId{0}, {}, helpers, output), decode_status::failure);
    }
    const std::array<shard, 2> duplicates{{{1, input}, {1, input}}};
    EXPECT_EQ(code.decode(ShardId{0}, {}, duplicates, output), decode_status::failure);
    const std::array<shard, 1> wrong_size{{{1, std::span<const std::byte>(input).first(1)}}};
    EXPECT_EQ(code.decode(ShardId{0}, {}, wrong_size, output), decode_status::failure);
    const std::array<shard, 1> misplaced{{{1, input}}};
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
    const std::array<shard, 1> data{{{1, second}}};
    const std::array<shard, 2> parity{{{2, p0}, {3, p1}}};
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
    std::vector<std::vector<std::byte>> buffers{k + r, std::vector<std::byte>(bytes)};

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
        auto queue = std::make_shared<ShardQueue>();
        std::vector<std::vector<std::span<const uint8_t>>> pending;
        std::set<ShardId> requested;
        std::set<RackId> requested_racks;
        size_t input_count = 0;
        auto schedule = [&](const RepairRequest &request) {
            EXPECT_TRUE(requested_racks.insert(request.rack_id).second);
            std::vector<std::span<const uint8_t>> inputs;
            for (const ShardId id : request.shard_ids)
            {
                EXPECT_NE(id, ShardId{target});
                EXPECT_TRUE(available & (1u << id.id));
                EXPECT_EQ(RackId{id.id % racks}, request.rack_id);
                EXPECT_TRUE(requested.insert(id).second);
                inputs.emplace_back(reinterpret_cast<const uint8_t *>(buffers[id.id].data()), bytes);
            }
            EXPECT_EQ(request.outputs.size(), CRS_REDUNDANCY > 0 ? inputs.size() : 1u);
            for (auto output : request.outputs)
                EXPECT_TRUE(std::ranges::all_of(output, [](uint8_t v) { return v == 0; }));
            request.compute(inputs, request.outputs);
            pending.emplace_back(request.outputs.begin(), request.outputs.end());
            input_count += inputs.size();
            if (input_count == helpers)
            {
                if (reverse) std::reverse(pending.begin(), pending.end());
                for (const auto &batch : pending) queue->push(batch);
                queue->close();
            }
            return true;
        };
        std::vector<std::byte> output(bytes);
        const auto status = code->repair(ShardId{target}, queue, output, schedule,
            [racks](ShardId id) { return MachineLocation{RackId{id.id % racks}, MachineId{id.id / racks}}; },
            [available](ShardId id) { return available & (1u << id.id); });
        ASSERT_EQ(status, helpers < k ? decode_status::failure : decode_status::success);
        if (helpers < k) { EXPECT_TRUE(requested.empty()); return; }
        EXPECT_EQ(requested.size(), helpers);
        check_rack_count(available, racks, helpers, requested_racks.size());
        std::vector<shard> data, parity;
        for (const ShardId id : requested)
            (id.id < k ? data : parity).push_back({id, buffers[id.id]});
        std::vector<std::byte> direct(bytes);
        ASSERT_EQ(code->decode(ShardId{target}, data, parity, direct), decode_status::success);
        EXPECT_EQ(output, direct);
        EXPECT_EQ(output, buffers[target]);
    }

    void check_rack_count(unsigned available, size_t racks, size_t helpers, size_t actual)
    {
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

TEST_P(RackRepairTest, RejectedRequestsAndEarlyQueueClosureFail)
{
    for (bool reject : {false, true})
    {
        auto queue = std::make_shared<ShardQueue>();
        queue->close();
        std::vector<std::byte> output(bytes);
        EXPECT_EQ(code->repair(ShardId{0}, queue, output,
            [reject](const RepairRequest &) { return !reject; },
            [](ShardId id) { return MachineLocation{RackId{id.id / 2}, MachineId{id.id % 2}}; },
            [](ShardId id) { return id != ShardId{0}; }), decode_status::failure);
    }
}

INSTANTIATE_TEST_SUITE_P(ReedSolomonVariants, RackRepairTest, ::testing::Bool());
}

TEST(LRCDecodeTest, ReplicaRepairMatchesDirectDecodeAndOwnsOutput)
{
    ReplicaCode code(0, 3);
    const std::array<uint8_t, 2> input{42, 255};
    auto queue = std::make_shared<ShardQueue>();
    std::array<std::byte, 2> output{}, direct{};
    const uint8_t *borrowed = nullptr;
    ASSERT_EQ(code.repair(ShardId{0}, queue, output, [&](const RepairRequest &request) {
        EXPECT_EQ(request.rack_id, RackId{7});
        EXPECT_EQ(request.shard_ids, (std::vector<ShardId>{ShardId{2}}));
        const std::array<std::span<const uint8_t>, 1> inputs{input};
        request.compute(inputs, request.outputs);
        borrowed = request.outputs.front().data();
        EXPECT_NE(borrowed, input.data());
        queue->push({request.outputs.begin(), request.outputs.end()});
        return true;
    }, [](ShardId id) { return MachineLocation{RackId{7}, MachineId{id.id}}; },
       [](ShardId id) { return id == ShardId{2}; }), decode_status::success);
    const std::array<shard, 1> helpers{{{2, std::as_bytes(std::span(input))}}};
    ASSERT_EQ(code.decode(ShardId{0}, {}, helpers, direct), decode_status::success);
    EXPECT_EQ(output, direct);
    EXPECT_EQ(borrowed[0], 42u);
}
