#include "src/codes/lrc/azure_lrc.h"
#include <algorithm>
#include <array>
#include <gtest/gtest.h>

namespace
{
class AzureRepairTest : public ::testing::Test
{
protected:
    AzureLRC code{1};
    using Buffers = std::array<std::array<uint8_t, 33>, 16>;
    std::shared_ptr<Buffers> storage = std::make_shared<Buffers>();
    Buffers &buffers = *storage;

    void SetUp() override
    {
        constexpr uint8_t coefficients[2][12] = {
            {0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 1, 2, 3, 4, 5, 6},
            {0x1D, 0x74, 0x69, 0xCD, 0xD0, 0xB9, 1, 4, 5, 0x10, 0x11, 0x14}};
        for (size_t d = 0; d < 12; ++d)
            for (size_t i = 0; i < 33; ++i)
            {
                buffers[d][i] = (d * 71 + i * 19) & 255;
                buffers[12 + d / 6][i] ^= buffers[d][i];
                for (size_t p = 0; p < 2; ++p)
                    buffers[14 + p][i] ^= GF256::mult(coefficients[p][d], buffers[d][i]);
            }
    }

    static MachineLocation locate(ShardId id) { return {{id.id % 3}, {id.id}}; }

    void check_repair(size_t target, std::vector<size_t> missing, size_t expected)
    {
        auto queue = std::make_shared<ShardQueue>();
        std::vector<RepairResponse> pending;
        std::array<std::byte, 33> output{};
        size_t next_id = 50;
        auto schedule = [&](RequestParameters request) {
            EXPECT_TRUE(request.outputs.empty());
            EXPECT_FALSE(request.compute);
            EXPECT_EQ(request.shard_ids.size(), 1u);
            const auto source = request.shard_ids.front();
            EXPECT_NE(source, ShardId{target});
            EXPECT_EQ(request.rack_id, locate(source).rack_id);
            request.inputs.emplace_back(storage, buffers[source.id].data());
            request.shard_size = buffers[source.id].size();
            const OperationId id{next_id++};
            auto response = make_repair_response(id, request);
            const auto &helper = std::get<DirectShardResponse>(response.payload).data.front();
            EXPECT_EQ(helper.data(), reinterpret_cast<const std::byte *>(buffers[source.id].data()));
            pending.push_back(std::move(response));
            if (pending.size() == expected)
                for (auto it = pending.rbegin(); it != pending.rend(); ++it)
                    queue->push(std::move(*it));
            return id;
        };
        auto available = [&](ShardId id) {
            // Deliberately report the target available: repair must exclude it.
            return id.id == target || std::find(missing.begin(), missing.end(), id.id) == missing.end();
        };
        ASSERT_EQ(code.repair({target}, queue, output, schedule, locate, available), decode_status::success);
        EXPECT_EQ(pending.size(), expected);
        EXPECT_TRUE(std::ranges::equal(output, std::as_bytes(std::span(buffers[target]))));
    }
};

TEST_F(AzureRepairTest, LocalAndGlobalRepairsAcceptReversedBorrowedArrivals)
{
    check_repair(0, {0}, 6);
    check_repair(7, {7}, 6);
    check_repair(0, {0, 1}, 14);
    check_repair(7, {7, 8, 9}, 13);
    check_repair(0, {0, 1, 6, 7}, 12);
}

TEST_F(AzureRepairTest, RejectsMismatchedIdsKindsAndDuplicateArrivals)
{
    for (int invalid = 0; invalid < 4; ++invalid)
    {
        auto queue = std::make_shared<ShardQueue>();
        std::array<std::byte, 33> output{};
        size_t next_id = 50;
        auto schedule = [&](RequestParameters request) {
            const auto source = request.shard_ids.front();
            request.inputs.emplace_back(storage, buffers[source.id].data());
            request.shard_size = buffers[source.id].size();
            const OperationId id{next_id++};
            auto response = make_repair_response(id, request);
            if (invalid == 0) response.id = OperationId{99};
            if (invalid == 1) response.payload = AggregateResponse{};
            if (invalid == 2) std::get<DirectShardResponse>(response.payload).data.front().shard_id = ShardId{0};
            queue->push(response);
            if (invalid == 3) queue->push(response);
            return id;
        };
        EXPECT_EQ(code.repair({0}, queue, output, schedule, locate, [](ShardId) { return true; }), decode_status::failure);
    }
}

TEST_F(AzureRepairTest, RejectionAndEarlyClosureReturnFailure)
{
    for (bool reject : {false, true})
    {
        auto queue = std::make_shared<ShardQueue>();
        queue->close();
        std::array<std::byte, 33> output{};
        EXPECT_EQ(code.repair({0}, queue, output, [reject](const auto &) { return reject ? std::nullopt : std::optional{OperationId{50}}; },
                              locate, [](ShardId) { return true; }), decode_status::failure);
    }
}
}
