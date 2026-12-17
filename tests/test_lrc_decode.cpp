#include "src/codes/lrc/replica_code.h"
#include "src/codes/reed_solomon/reed_solomon.h"
#include "test_shard.h"
#include <gtest/gtest.h>
#include <array>
#include <bit>
#include <set>
#include <thread>
#include <future>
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

    void resolve(RequestParameters &request)
    {
        request.shard_size = bytes;
        for (auto id : request.shard_ids)
            request.inputs.emplace_back(storage, reinterpret_cast<const uint8_t *>(buffers[id.id].data()));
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
        auto queue = std::make_shared<ShardQueue>();
        std::vector<std::function<void()>> pending;
        std::jthread worker;
        std::set<ShardId> requested;
        std::set<RackId> requested_racks;
        size_t input_count = 0;
        auto schedule = [&](RequestParameters request) {
            EXPECT_TRUE(requested_racks.insert(request.rack_id).second);
            resolve(request);
            for (const ShardId id : request.shard_ids)
            {
                EXPECT_NE(id, ShardId{target});
                EXPECT_TRUE(available & (1u << id.id));
                EXPECT_EQ(RackId{id.id % racks}, request.rack_id);
                EXPECT_TRUE(requested.insert(id).second);
            }
            EXPECT_EQ(request.outputs.size(), CRS_REDUNDANCY > 0 ? 0u : 1u);
            EXPECT_EQ(request.mode, CRS_REDUNDANCY > 0 ? RequestMode::direct : RequestMode::aggregated);
            for (auto output : request.views(request.outputs))
                EXPECT_TRUE(std::ranges::all_of(output, [](uint8_t v) { return v == 0; }));
            const OperationId id{50 + pending.size()};
            pending.push_back([request, queue, id] {
                if (request.compute) request.compute(request.views(request.inputs), request.views(request.outputs));
                queue->push(make_repair_response(id, request));
            });
            input_count += request.inputs.size();
            if (input_count == helpers)
            {
                if (reverse) std::reverse(pending.begin(), pending.end());
                worker = std::jthread([jobs = std::move(pending), queue] {
                    for (const auto &job : jobs) job();
                    queue->close();
                });
            }
            return id;
        };
        std::vector<std::byte> output(bytes);
        const auto status = code->repair(ShardId{target}, queue, output, schedule,
            [racks](ShardId id) { return MachineLocation{RackId{id.id % racks}, MachineId{id.id / racks}}; },
            [available](ShardId id) { return available & (1u << id.id); });
        if (worker.joinable()) worker.join(); // Finish unused redundant requests before workspace reuse.
        ASSERT_EQ(status, helpers < k ? decode_status::failure : decode_status::success);
        if (helpers < k) { EXPECT_TRUE(requested.empty()); return; }
        EXPECT_EQ(requested.size(), helpers);
        check_rack_count(available, racks, helpers, requested_racks.size());
        std::vector<shard> data, parity;
        for (const ShardId id : requested)
            (id.id < k ? data : parity).push_back(copy_test_shard(id, buffers[id.id]));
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
            [reject](const RequestParameters &) { return reject ? std::nullopt : std::optional{OperationId{50}}; },
            [](ShardId id) { return MachineLocation{RackId{id.id / 2}, MachineId{id.id % 2}}; },
            [](ShardId id) { return id != ShardId{0}; }), decode_status::failure);
    }
}

TEST_P(RackRepairTest, DeferredComputationsSurviveRepairExitAndWorkspaceGrowth)
{
    for (int exit : {0, 1, 2}) // Closed arrivals, rejected submission, throwing submission.
    {
        auto queue = std::make_shared<ShardQueue>();
        queue->close();
        std::vector<RequestParameters> accepted;
        std::vector<std::byte> output(bytes);
        auto schedule = [&](const RequestParameters &request) -> std::optional<OperationId> {
            if (accepted.size() == 2 && exit == 1) return std::nullopt;
            if (accepted.size() == 2 && exit == 2) throw std::runtime_error("Submission failed");
            accepted.push_back(request);
            return OperationId{accepted.size()};
        };
        auto repair = [&] {
            return code->repair({0}, queue, output, schedule,
                [](ShardId id) { return MachineLocation{{id.id}, {0}}; },
                [](ShardId id) { return id.id != 0; });
        };
        if (exit == 2) EXPECT_THROW(repair(), std::runtime_error);
        else EXPECT_EQ(repair(), decode_status::failure);
        ASSERT_GE(accepted.size(), 2u);
        std::vector<shard> data, parity;
        for (const auto &request : accepted)
        {
            std::vector<std::span<const uint8_t>> inputs;
            for (auto id : request.shard_ids)
                inputs.emplace_back(reinterpret_cast<const uint8_t *>(buffers[id.id].data()), bytes);
            // Runs after repair's factors, request list, and factories are gone.
            if (request.compute) request.compute(inputs, request.views(request.outputs));
            if (request.mode == RequestMode::aggregated)
                for (size_t i = 0; i < bytes; ++i) output[i] ^= std::byte(request.outputs.front()[i]);
            else
                for (size_t i = 0; i < inputs.size(); ++i)
                {
                    EXPECT_TRUE(request.outputs.empty());
                    const auto id = request.shard_ids[i];
                    (id.id < k ? data : parity).push_back(copy_test_shard(id, std::as_bytes(inputs[i])));
                }
        }
        if (exit == 0)
        {
            if constexpr (CRS_REDUNDANCY > 0)
            {
                ASSERT_EQ(code->decode({0}, data, parity, output), decode_status::success);
            }
            EXPECT_EQ(output, buffers[0]);
        }
    }
}

TEST_P(RackRepairTest, CancelsAfterCompletedComputationAndLaterSubmissionException)
{
    auto queue = std::make_shared<ShardQueue>();
    DeliveryScheduler scheduler;
    NetworkConditions network;
    for (size_t id = 0; id < k + r; ++id)
    {
        network.add_rack({id}, {1e-9, 1e-9});
        network.add_machine({{id}, {0}});
    }
    scheduler.start(queue, network);
    std::promise<void> computed;
    auto ready = computed.get_future();
    size_t submitted = 0;
    std::vector<std::byte> output(bytes);
    auto schedule = [&](const RequestParameters &request) {
        auto owned = request;
        const bool first = submitted++ == 0;
        const auto compute = owned.compute;
        owned.compute = [&, compute, first](auto inputs, auto outputs) {
            if (compute) compute(inputs, outputs);
            if (first) computed.set_value();
            return true;
        };
        const auto id = request.shard_ids.front();
        resolve(owned);
        const MachineLocation source{{id.id}, {0}}, reconstruction{{1}, {0}};
        owned.sources = {source};
        owned.reconstruction = reconstruction;
        if (owned.mode == RequestMode::aggregated) owned.aggregation = source;
        auto operation = scheduler.request(std::move(owned));
        if (first) ready.wait();
        else throw std::runtime_error("Submission failed after partial work");
        return operation;
    };
    // The first local computation finishes; the second request has a slow input
    // (direct mode) or output (aggregation mode) when submission throws.
    EXPECT_THROW(code->repair({0}, queue, output, schedule,
        [](ShardId id) { return MachineLocation{{id.id}, {0}}; },
        [](ShardId id) { return id.id != 0; }), std::runtime_error);
    scheduler.cancel_and_wait();
    EXPECT_EQ(submitted, 2u);
    while (queue->wait_pop()) {} // Previously published results remain readable.
    scheduler.start(std::make_shared<ShardQueue>(), network);
    scheduler.wait();
}

INSTANTIATE_TEST_SUITE_P(ReedSolomonVariants, RackRepairTest, ::testing::Bool());
}

TEST(LRCDecodeTest, ReplicaRepairMatchesDirectDecodeWithoutCopyBuffers)
{
    ReplicaCode code(0, 3);
    auto input = std::make_shared<uint8_t[]>(2);
    input[0] = 42;
    input[1] = 255;
    auto queue = std::make_shared<ShardQueue>();
    std::array<std::byte, 2> output{}, direct{};
    const uint8_t *borrowed = nullptr;
    std::jthread worker;
    ASSERT_EQ(code.repair(ShardId{0}, queue, output, [&](RequestParameters request) {
        EXPECT_EQ(request.rack_id, RackId{7});
        EXPECT_EQ(request.mode, RequestMode::direct);
        EXPECT_EQ(request.shard_ids, (std::vector<ShardId>{ShardId{2}}));
        request.inputs = {input};
        request.shard_size = 2;
        EXPECT_TRUE(request.outputs.empty());
        EXPECT_FALSE(request.compute);
        borrowed = request.inputs.front().get();
        EXPECT_EQ(borrowed, input.get());
        worker = std::jthread([request, queue] {
            queue->push(make_repair_response(OperationId{50}, request));
        });
        return OperationId{50};
    }, [](ShardId id) { return MachineLocation{RackId{7}, MachineId{id.id}}; },
       [](ShardId id) { return id == ShardId{2}; }), decode_status::success);
    worker.join();
    const std::array<shard, 1> helpers{{copy_test_shard({2}, std::as_bytes(std::span(input.get(), 2)))}};
    ASSERT_EQ(code.decode(ShardId{0}, {}, helpers, direct), decode_status::success);
    EXPECT_EQ(output, direct);
    EXPECT_EQ(borrowed[0], 42u);
}
