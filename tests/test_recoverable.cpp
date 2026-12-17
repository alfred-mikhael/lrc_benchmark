#include "src/delivery_scheduler.h"
#include "src/recoverable.h"
#include "src/storage_conditions.h"
#include "src/codes/lrc/replica_code.h"
#include "src/codes/reed_solomon/reed_solomon.h"
#include "src/codes/reed_solomon/cauchy_rs.h"
#include <algorithm>
#include <array>
#include <chrono>
#include "src/codes/utils.h"
#include <gtest/gtest.h>

namespace
{
using namespace std::chrono_literals;

class ControlledCode : public ErasureCode
{
public:
    mutable std::vector<std::shared_ptr<uint8_t[]>> buffers;
    std::function<decode_status(const RepairContext &)> on_repair;

    size_t num_data_shards() const noexcept override { return 1; }
    size_t num_local_shards() const noexcept override { return 3; }
    size_t num_global_shards() const noexcept override { return 0; }
    layout_info get_layout_info() const noexcept override { return {3, 1, 1}; }
    void encode(const std::vector<std::span<const std::byte>> &data,
                const std::vector<std::span<std::byte>> &parity) const override
    {
        for (auto destination : parity) std::ranges::copy(data.front(), destination.begin());
    }
    decode_status decode(ShardId, std::span<const shard>, std::span<const shard>,
                         std::span<std::byte>) const override { return decode_status::failure; }
    decode_status repair(ShardId, const RepairContext &context) const override
    {
        return on_repair(context);
    }
    RequestParameters request(RequestMode mode, RackId rack, std::vector<ShardId> ids) const
    {
        RequestParameters result{mode, rack, std::move(ids), {}, {}};
        buffers.push_back(std::make_shared<uint8_t[]>(8));
        result.shard_size = 8;
        result.outputs.push_back(buffers.back());
        result.compute = [](auto inputs, auto outputs) {
            std::ranges::copy(inputs.front(), outputs.front().begin());
            return true;
        };
        return result;
    }
};

class RecordingSelection : public MachineSelectionPolicy
{
public:
    std::vector<std::vector<MachineLocation>> calls;
    std::function<MachineLocation(std::span<const MachineLocation>)> choose =
        [](auto candidates) { return candidates.front(); };
    MachineLocation select(std::span<const MachineLocation> candidates) override
    {
        calls.emplace_back(candidates.begin(), candidates.end());
        return choose(candidates);
    }
};

class RecoverableTest : public ::testing::Test
{
protected:
    ControlledCode code;
    Recoverable data{13, 8};
    StorageConditions conditions{
        {{true, {7}, {{{0}, {true}}, {{1}, {true}}, {{2}, {true}}}},
         {true, {8}, {{{0}, {true}}}}}, {}};
    RecordingSelection selection;
    DeliveryScheduler scheduler{5us};

    void SetUp() override
    {
        for (size_t offset = 0; offset < 13; ++offset) data.write(std::byte(offset + 1), offset);
        data.set_layout(code.get_layout_info());
        data.encode(code);
        for (size_t extent = 0; extent < 2; ++extent)
        {
            for (size_t id = 0; id < 3; ++id) conditions.add_shard({{extent}, {id}}, {{7}, {id}});
            conditions.add_shard({{extent}, {3}}, {{8}, {0}});
        }
    }
    NetworkConditions network(double rack_speed = 1, double helper_speed = 1)
    {
        NetworkConditions result;
        result.add_rack({7}, {rack_speed, rack_speed});
        result.add_rack({8});
        result.add_machine({{7}, {0}});
        result.add_machine({{7}, {1}});
        result.add_machine({{7}, {2}}, {helper_speed, helper_speed});
        result.add_machine({{8}, {0}});
        return result;
    }
    std::span<const std::byte> read(NetworkConditions scenario = {})
    {
        return data.read_shard({0}, {0}, code, conditions, scheduler, std::move(scenario), selection);
    }
    void expect_contents(std::span<const std::byte> actual, size_t extent = 0)
    {
        ASSERT_EQ(actual.size(), 8u);
        for (size_t i = 0; i < 8; ++i)
            EXPECT_EQ(actual[i], std::byte(extent * 8 + i < 13 ? extent * 8 + i + 1 : 0));
    }
    static decode_status receive(const RepairContext &context)
    {
        auto batch = receive_repair(context.scheduler);
        if (!batch) return decode_status::failure;
        std::ranges::copy(std::as_bytes(std::span(std::get<AggregateResponse>(batch->payload).data.front().get(), 8)), context.output.get());
        return decode_status::success;
    }
};
}

TEST_F(RecoverableTest, HealthyReadsUseLocalTransfersWithoutSelection)
{
    for (size_t extent = 0; extent < 2; ++extent)
        for (size_t shard = 0; shard < 4; ++shard)
        {
            EXPECT_EQ(data.find_reconstruction_node({extent}, {shard}, conditions, selection),
                      conditions.get_shard_location({{extent}, {shard}}));
            expect_contents(data.read_shard({extent}, {shard}, code, conditions, scheduler, network(), selection), extent);
        }
    EXPECT_TRUE(selection.calls.empty());
    scheduler.start(network(), conditions);
    EXPECT_FALSE(scheduler.network_wait());
}

TEST_F(RecoverableTest, HealthyReadChargesDiskTimeAndResetsBetweenReads)
{
    StorageConditions disks{{{true, {7}, {{{0}, {true, 0.001L}}}}}, {}};
    for (size_t id = 0; id < 4; ++id)
        disks.add_shard({{0}, {id}}, {{7}, {0}});
    for (size_t id : {0u, 1u})
    {
        expect_contents(data.read_shard({0}, {id}, code, disks, scheduler, network(), selection));
        EXPECT_EQ(scheduler.now(), sim_time::TimePoint{} + 8us);
    }
}

TEST_F(RecoverableTest, ReconstructionCandidatesAreDistinctHealthyExtentHolders)
{
    conditions.change_machine_status({{7}, {0}}, false);
    conditions.move_shard({{0}, {2}}, {{7}, {1}});
    conditions.add_machine({{8}, {9}}, {true});
    EXPECT_EQ(data.find_reconstruction_node({0}, {0}, conditions, selection), (MachineLocation{{7}, {1}}));
    ASSERT_EQ(selection.calls.size(), 1u);
    EXPECT_EQ(selection.calls.front(), (std::vector<MachineLocation>{{{7}, {1}}, {{8}, {0}}}));
    conditions.change_rack_status({7}, false);
    EXPECT_EQ(data.find_reconstruction_node({0}, {0}, conditions, selection), (MachineLocation{{8}, {0}}));
    conditions.change_rack_status({8}, false);
    EXPECT_THROW(read(), std::runtime_error);
    EXPECT_EQ(selection.calls.size(), 2u);
}

TEST_F(RecoverableTest, ValidatesIndicesAndCompletePlacementBeforeSelection)
{
    EXPECT_THROW(data.find_reconstruction_node({2}, {0}, conditions, selection), std::out_of_range);
    EXPECT_THROW(data.find_reconstruction_node({0}, {4}, conditions, selection), std::out_of_range);
    StorageConditions incomplete{{{true, {7}, {{{0}, {true}}}}}, {}};
    incomplete.add_shard({{0}, {0}}, {{7}, {0}});
    EXPECT_THROW(data.read_shard({0}, {0}, code, incomplete, scheduler, network(), selection), std::out_of_range);
    EXPECT_TRUE(selection.calls.empty());
}

TEST_F(RecoverableTest, RejectsIneligiblePolicyResult)
{
    conditions.change_machine_status({{7}, {0}}, false);
    selection.choose = [](auto) { return MachineLocation{{7}, {0}}; };
    EXPECT_THROW(read(network()), std::invalid_argument);
    scheduler.start(network(), conditions);
    EXPECT_FALSE(scheduler.network_wait());
}

TEST(MachineSelectionTest, SeededUniformPolicyReplaysWithoutWeightingDuplicateMachines)
{
    UniformMachineSelection first{42}, second{42};
    std::vector<MachineLocation> candidates{{{7}, {1}}, {{7}, {1}}, {{8}, {0}}};
    std::array<size_t, 2> counts{};
    for (size_t i = 0; i < 1000; ++i)
    {
        const auto chosen = select_machine(candidates, first);
        EXPECT_EQ(chosen, select_machine(candidates, second));
        ++counts[chosen.rack_id.id == 7 ? 0 : 1];
    }
    EXPECT_GT(counts[0], 400u);
    EXPECT_GT(counts[1], 400u);
    EXPECT_THROW(select_machine({}, first), std::runtime_error);
}

TEST_F(RecoverableTest, DirectRequestsUseReconstructionAndAllowAdaptiveSubmissions)
{
    conditions.change_machine_status({{7}, {0}}, false);
    selection.choose = [](auto candidates) { return candidates.back(); };
    code.on_repair = [&](const RepairContext &context) {
        for (size_t id : {1u, 2u})
        {
            if (!context.submit(code.request(RequestMode::direct, {7}, {{id}}))) return decode_status::failure;
            if (receive(context) != decode_status::success) return decode_status::failure;
        }
        return decode_status::success;
    };
    expect_contents(read(network()));
    EXPECT_EQ(scheduler.now(), sim_time::TimePoint{} + 10us + 128ns);
    EXPECT_EQ(selection.calls.size(), 1u);
    EXPECT_EQ(conditions.get_shard_location({{0}, {0}}), (MachineLocation{{7}, {0}}));
}

TEST_F(RecoverableTest, AggregationWaitsForInputsThenTransfersOutputFromSelectedHelper)
{
    conditions.change_machine_status({{7}, {0}}, false);
    selection.choose = [&](auto candidates) {
        return selection.calls.size() == 1 ? candidates.back() : candidates.front();
    };
    code.on_repair = [&](const RepairContext &context) {
        auto request = code.request(RequestMode::aggregated, {7}, {{1}, {2}});
        request.compute = [&](auto inputs, auto outputs) {
            EXPECT_EQ(scheduler.now(), sim_time::TimePoint{} + 64ns);
            EXPECT_EQ(inputs.size(), 2u);
            std::ranges::copy(inputs.front(), outputs.front().begin());
            return true;
        };
        if (!context.submit(request)) return decode_status::failure;
        const auto status = receive(context);
        EXPECT_EQ(scheduler.now(), sim_time::TimePoint{} + 5us + 128ns);
        return status;
    };
    expect_contents(read(network()));
    ASSERT_EQ(selection.calls.size(), 2u);
    EXPECT_EQ(selection.calls.back(), (std::vector<MachineLocation>{{{7}, {1}}, {{7}, {2}}}));
}

TEST_F(RecoverableTest, AggregatorCandidatesDeduplicateHelpersAndLocalInputsAreReady)
{
    conditions.change_machine_status({{7}, {0}}, false);
    conditions.move_shard({{0}, {2}}, {{7}, {1}});
    code.on_repair = [&](const RepairContext &context) {
        if (!context.submit(code.request(RequestMode::aggregated, {7}, {{1}, {2}}))) return decode_status::failure;
        return receive(context);
    };
    NetworkConditions local;
    local.add_rack({7});
    local.add_machine({{7}, {1}}); // Accidental remote routing fails.
    expect_contents(read(local));
    ASSERT_EQ(selection.calls.size(), 2u);
    EXPECT_EQ(selection.calls.back(), (std::vector<MachineLocation>{{{7}, {1}}}));
}

TEST_F(RecoverableTest, UnavailableHelperRejectsWholeRequestWithoutSelectionOrComputation)
{
    conditions.change_machine_status({{7}, {0}}, false);
    conditions.change_machine_status({{7}, {1}}, false);
    code.on_repair = [&](const RepairContext &context) {
        auto rejected = code.request(RequestMode::aggregated, {7}, {{1}, {2}});
        rejected.compute = [](auto, auto) -> bool { ADD_FAILURE() << "Rejected request computed"; return false; };
        EXPECT_FALSE(context.submit(rejected));
        EXPECT_EQ(selection.calls.size(), 1u);
        EXPECT_FALSE(context.scheduler.network_try());
        if (!context.submit(code.request(RequestMode::direct, {7}, {{2}}))) return decode_status::failure;
        return receive(context);
    };
    expect_contents(read(network()));
}

TEST_F(RecoverableTest, DirectRequestCanDeliverUnmodifiedInput)
{
    conditions.change_machine_status({{7}, {0}}, false);
    code.on_repair = [&](const RepairContext &context) {
        if (!context.submit(RequestParameters{RequestMode::direct, {7}, {{1}}, {}, {}})) return decode_status::failure;
        const auto batch = receive_repair(context.scheduler);
        if (!batch) return decode_status::failure;
        const auto &helpers = std::get<DirectShardResponse>(batch->payload);
        if (helpers.data.size() != 1) return decode_status::failure;
        std::ranges::copy(helpers.data.at(0).view(), context.output.get());
        return decode_status::success;
    };
    expect_contents(read(network()));
}

TEST_F(RecoverableTest, CallbackFailurePropagatesAndSchedulerCanBeReused)
{
    conditions.change_machine_status({{7}, {0}}, false);
    code.on_repair = [&](const RepairContext &context) {
        auto request = code.request(RequestMode::direct, {7}, {{1}});
        request.compute = [](auto, auto) -> bool { throw std::runtime_error("Compute exception"); };
        context.submit(request);
        return receive(context);
    };
    try { read(network()); FAIL() << "Expected computation failure"; }
    catch (const std::runtime_error &error) { EXPECT_STREQ(error.what(), "Compute exception"); }
    EXPECT_EQ(scheduler.now(), sim_time::TimePoint{} + 5us);
    code.on_repair = [&](const RepairContext &context) {
        context.submit(code.request(RequestMode::direct, {7}, {{1}}));
        return receive(context);
    };
    expect_contents(read(network()));
}

TEST_F(RecoverableTest, RepairExceptionCancelsQueuedComputationAndPreservesFailure)
{
    conditions.change_machine_status({{7}, {0}}, false);
    code.on_repair = [&](const RepairContext &context) -> decode_status {
        context.scheduler.request(RequestParameters::computation([](auto, auto) {
            ADD_FAILURE() << "Discarded computation ran";
            return true;
        }));
        throw std::domain_error("Decoding failed");
    };
    EXPECT_THROW(read(network()), std::domain_error);
    EXPECT_FALSE(scheduler.network_wait());
}

TEST_F(RecoverableTest, FailedDecodeCancelsPendingRead)
{
    conditions.change_machine_status({{7}, {0}}, false);
    code.on_repair = [&](const RepairContext &context) {
        auto request = code.request(RequestMode::direct, {7}, {{2}});
        request.compute = [](auto, auto) -> bool { ADD_FAILURE() << "Cancelled computation ran"; return false; };
        context.submit(request);
        return decode_status::failure;
    };
    EXPECT_THROW(read(network()), std::runtime_error);
    EXPECT_EQ(scheduler.now(), sim_time::TimePoint{});
    EXPECT_EQ(std::get<OperationOutcome>(scheduler.network_try().value()).phase, Operation::Phase::cancelled);
    scheduler.start(network(), conditions);
    EXPECT_FALSE(scheduler.network_wait());
}

TEST_F(RecoverableTest, RepairAcrossRackOutageUsesHealthyLocalHelper)
{
    conditions.change_rack_status({7}, false);
    code.on_repair = [&](const RepairContext &context) {
        if (!context.submit(code.request(RequestMode::aggregated, {8}, {{3}}))) return decode_status::failure;
        return receive(context);
    };
    expect_contents(read(network()));
    ASSERT_EQ(selection.calls.size(), 2u);
    for (const auto &candidates : selection.calls)
        EXPECT_EQ(candidates, (std::vector<MachineLocation>{{{8}, {0}}}));
}

TEST_F(RecoverableTest, MultiOutputRequestDeliversOneBatchWithOriginalBufferViews)
{
    conditions.change_machine_status({{7}, {0}}, false);
    code.on_repair = [&](const RepairContext &context) {
        auto request = code.request(RequestMode::aggregated, {7}, {{1}, {2}});
        auto extra = code.request(RequestMode::direct, {7}, {{1}});
        request.outputs.push_back(extra.outputs.front());
        request.compute = [](auto inputs, auto outputs) {
            for (size_t i = 0; i < inputs.size(); ++i)
                std::ranges::copy(inputs[i], outputs[i].begin());
            return true;
        };
        if (!context.submit(request)) return decode_status::failure;
        const auto batch = receive_repair(context.scheduler);
        if (!batch || std::get<AggregateResponse>(batch->payload).data.size() != 2) return decode_status::failure;
        for (size_t i = 0; i < std::get<AggregateResponse>(batch->payload).data.size(); ++i)
        {
            EXPECT_EQ(std::get<AggregateResponse>(batch->payload).data[i].get(), request.outputs[i].get());
            expect_contents(std::as_bytes(std::span(std::get<AggregateResponse>(batch->payload).data[i].get(), 8)));
        }
        EXPECT_FALSE(context.scheduler.network_try());
        std::ranges::copy(std::as_bytes(std::span(std::get<AggregateResponse>(batch->payload).data.front().get(), 8)), context.output.get());
        return decode_status::success;
    };
    expect_contents(read(network()));
}

TEST_F(RecoverableTest, SubmissionExceptionFinalizesEarlierWork)
{
    conditions.change_machine_status({{7}, {0}}, false);
    code.on_repair = [&](const RepairContext &context) {
        context.submit(code.request(RequestMode::direct, {7}, {{2}}));
        context.submit(code.request(RequestMode::direct, {8}, {{1}})); // Wrong rack.
        return decode_status::success;
    };
    EXPECT_THROW(read(network()), std::invalid_argument);
    EXPECT_EQ(std::get<OperationOutcome>(scheduler.network_try().value()).phase, Operation::Phase::cancelled);
    scheduler.start(network(), conditions);
    EXPECT_FALSE(scheduler.network_wait());
}

TEST_F(RecoverableTest, RejectedStartDoesNotCancelExistingSchedulerSession)
{
    conditions.change_machine_status({{7}, {0}}, false);
    scheduler.start(network(), conditions);
    const auto id = scheduler.request(RequestParameters::computation([](auto, auto) { return true; }));
    EXPECT_THROW(read(network()), std::logic_error);
    EXPECT_EQ(scheduler.network_wait(id).phase, Operation::Phase::succeeded);
}

namespace
{
class RealCodeRecoveryTest : public ::testing::TestWithParam<int>
{
protected:
    std::unique_ptr<ErasureCode> code;
    std::unique_ptr<Recoverable> storage;
    std::unique_ptr<StorageConditions> placement;
    NetworkConditions scenario;
    DeliveryScheduler scheduler;
    UniformMachineSelection selection{123};
    std::vector<std::vector<std::byte>> originals;

    void initialize(size_t racks)
    {
        if (GetParam() == 0) code = std::make_unique<ReplicaCode>(1, 4);
        else if (GetParam() == 1) code = std::make_unique<ReedSolomonCode>(4, 3, 2);
        else code = std::make_unique<CauchyReedSolomonCode>(4, 3, 8, 3, 2);
        const size_t extent_size = code->num_data_shards() * 792;
        storage = std::make_unique<Recoverable>(extent_size, extent_size);
        for (size_t i = 0; i < extent_size; ++i) storage->write(std::byte((i * 13 + 71) % 256), i);
        storage->set_layout(code->get_layout_info());
        storage->encode(*code);
        placement = std::make_unique<StorageConditions>(std::vector<rack_info>{},
            std::unordered_map<ShardAddress, MachineLocation, ShardAddressHash>{});
        scenario = NetworkConditions{};
        for (size_t rack = 0; rack < racks; ++rack)
        {
            placement->add_rack({true, {rack}, {}});
            scenario.add_rack({rack}, {0.1, 0.1});
        }
        const size_t total = code->num_data_shards() + code->num_global_shards();
        for (size_t id = 0; id < total; ++id)
        {
            const MachineLocation location{{id % racks}, {id / racks}};
            placement->add_machine(location, {true});
            placement->add_shard({{0}, {id}}, location);
            scenario.add_machine(location, {0.1, 0.1});
        }
        originals.clear();
        for (size_t id = 0; id < total; ++id)
        {
            const auto stored = read(id);
            originals.emplace_back(stored.begin(), stored.end());
        }
    }

    std::span<const std::byte> read(size_t id)
    {
        return storage->read_shard({0}, {id}, *code, *placement, scheduler, scenario, selection);
    }

    void expect_repaired(size_t target)
    {
        const auto old_location = placement->get_shard_location({{0}, {target}});
        const auto repaired = read(target);
        EXPECT_TRUE(std::ranges::equal(repaired, originals[target]));
        EXPECT_EQ(repaired.data(), storage->read_output().data());
        EXPECT_EQ(placement->get_shard_location({{0}, {target}}), old_location);
    }
};

TEST_P(RealCodeRecoveryTest, ReconstructsBytesAcrossMachineFailuresAndRackLayouts)
{
    for (size_t racks : {1u, 2u, 7u})
    {
        initialize(racks);
        const size_t targets = GetParam() == 0 ? originals.size() : code->num_data_shards();
        for (size_t target = 0; target < targets; ++target)
        {
            SCOPED_TRACE(::testing::Message() << "racks=" << racks << " target=" << target);
            const auto failed = placement->get_shard_location({{0}, {target}});
            const size_t other = (target + 1) % originals.size();
            const auto second = placement->get_shard_location({{0}, {other}});
            placement->change_machine_status(failed, false);
            expect_repaired(target);
            placement->change_machine_status(second, false);
            expect_repaired(target);
            placement->change_machine_status(second, true);
            placement->change_machine_status(failed, true);
            EXPECT_TRUE(std::ranges::equal(read(target), originals[target]));
        }
    }
}

TEST_P(RealCodeRecoveryTest, RackOutagesAndInsufficientHelpersLeaveSchedulerReusable)
{
    initialize(3);
    placement->change_rack_status({0}, false);
    expect_repaired(0);
    placement->change_rack_status({1}, false);
    if (GetParam() == 0) expect_repaired(0);
    else EXPECT_THROW(read(0), std::runtime_error);
    placement->change_rack_status({2}, false);
    EXPECT_THROW(read(0), std::runtime_error);
    for (size_t rack = 0; rack < 3; ++rack) placement->change_rack_status({rack}, true);
    placement->change_machine_status(placement->get_shard_location({{0}, {0}}), false);
    expect_repaired(0);
}

INSTANTIATE_TEST_SUITE_P(ReplicaAndReedSolomonVariants, RealCodeRecoveryTest, ::testing::Values(0, 1, 2));
}
