#include "src/repair/strategies/direct_strategy.h"
#include "src/repair/strategies/rack_aggregation_strategy.h"
#include "src/delivery_scheduler.h"
#include "src/repair_session.h"
#include "src/storage_conditions.h"
#include "src/codes/lrc/replica_code.h"
#include "src/codes/reed_solomon/reed_solomon.h"
#include "src/codes/reed_solomon/cauchy_rs.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <limits>
#include <type_traits>
#include "src/codes/utils.h"
#include <gtest/gtest.h>

namespace
{
using namespace std::chrono_literals;

class ControlledStrategy : public RepairStrategy
{
public:
    std::function<decode_status(const RepairSession &)> on_repair;

    decode_status repair(const RepairSession &context) const override
    {
        return on_repair(context);
    }
};

const Computation copy_first_input = [](auto inputs, auto outputs)
{
    std::ranges::copy(inputs.front(), outputs.front().begin());
    return true;
};

TEST(RequestParametersTest, RejectsInvalidFactories)
{
    static_assert(!std::is_default_constructible_v<RequestParameters>);
    EXPECT_THROW(RequestParameters::direct({{1}}, {}), std::invalid_argument);
    EXPECT_THROW(RequestParameters::aggregated({}, copy_first_input), std::invalid_argument);
    EXPECT_THROW(RequestParameters::aggregated({{1}}, {}, 1), std::invalid_argument);
    EXPECT_THROW(RequestParameters::aggregated({{1}}, copy_first_input, 0), std::invalid_argument);
    EXPECT_THROW(RequestParameters::computation({}), std::invalid_argument);
}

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

class RepairSessionTest : public ::testing::Test
{
protected:
    ReplicaCode code{1, 4};
    ControlledStrategy strategy;
    EncodedExtent data{code, 8, [](auto bytes) {
        for (size_t i = 0; i < bytes.size(); ++i) bytes[i] = std::byte(i + 1);
    }};
    std::shared_ptr<const std::byte[]> result;
    const ClusterTopology layout{{7, 0}, {7, 1}, {7, 2}, {8, 0}, {8, 9}};
    Cluster cluster{layout};
    StorageConditions conditions{cluster};
    RecordingSelection selection;
    DeliveryScheduler scheduler{5us};

    void SetUp() override
    {
        for (size_t extent = 0; extent < 2; ++extent)
        {
            for (size_t id = 0; id < 3; ++id) cluster.add_shard({{extent}, {id}}, {{7}, {id}});
            cluster.add_shard({{extent}, {3}}, {{8}, {0}});
        }
    }
    FluidNetworkModel network(double rack_speed = 1, double helper_speed = 1)
    {
        FluidNetworkModel result(cluster.topology());
        result.set_rack_capacity({7}, {rack_speed, rack_speed});
        result.set_machine_capacity({7, 2}, {helper_speed, helper_speed});
        return result;
    }
    std::span<const std::byte> read(FluidNetworkModel scenario = {})
    {
        result = RepairSession(data, {0}, {0}, conditions, scheduler, std::move(scenario), selection).read(strategy);
        return {result.get(), data.shard_size()};
    }
    void expect_contents(std::span<const std::byte> actual)
    {
        ASSERT_EQ(actual.size(), 8u);
        for (size_t i = 0; i < 8; ++i)
            EXPECT_EQ(actual[i], std::byte(i + 1));
    }
    static decode_status receive(const RepairSession &context)
    {
        auto batch = context.receive();
        if (!batch) return decode_status::failure;
        std::ranges::copy(std::as_bytes(std::span(std::get<AggregateResponse>(batch->payload).data.front().get(), 8)), context.output.get());
        return decode_status::success;
    }
};
}

TEST_F(RepairSessionTest, HealthyReadsUseLocalTransfersWithoutSelection)
{
    for (size_t extent = 0; extent < 2; ++extent)
        for (size_t shard = 0; shard < 4; ++shard)
        {
            EXPECT_EQ(RepairSession(data, {extent}, {shard}, conditions, scheduler, network(), selection).reconstruction,
                      conditions.get_shard_location({{extent}, {shard}}));
            expect_contents({RepairSession(data, {extent}, {shard}, conditions, scheduler, network(), selection).read(strategy).get(), data.shard_size()});
        }
    EXPECT_TRUE(selection.calls.empty());
    scheduler.start(network());
    EXPECT_FALSE(scheduler.network_wait());
}

TEST_F(RepairSessionTest, HealthyReadChargesDiskTimeAndResetsBetweenReads)
{
    cluster.set_disk({7, 0}, {0.001L});
    for (size_t id = 0; id < 4; ++id)
        cluster.move_shard({{0}, {id}}, {{7}, {0}});
    for (size_t id : {0u, 1u})
    {
        expect_contents({RepairSession(data, {0}, {id}, conditions, scheduler, network(), selection).read(strategy).get(), data.shard_size()});
        EXPECT_EQ(scheduler.now(), sim_time::TimePoint{} + 8us);
    }
}

TEST_F(RepairSessionTest, ReconstructionCandidatesAreDistinctHealthyExtentHolders)
{
    conditions.change_machine_status({{7}, {0}}, false);
    cluster.move_shard({{0}, {2}}, {{7}, {1}});
    EXPECT_EQ(RepairSession(data, {0}, {0}, conditions, scheduler, network(), selection).reconstruction, (MachineLocation{{7}, {1}}));
    ASSERT_EQ(selection.calls.size(), 1u);
    EXPECT_EQ(selection.calls.front(), (std::vector<MachineLocation>{{{7}, {1}}, {{8}, {0}}}));
    conditions.change_rack_status({7}, false);
    EXPECT_EQ(RepairSession(data, {0}, {0}, conditions, scheduler, network(), selection).reconstruction, (MachineLocation{{8}, {0}}));
    conditions.change_rack_status({8}, false);
    EXPECT_THROW(read(), std::runtime_error);
    EXPECT_EQ(selection.calls.size(), 2u);
}

TEST_F(RepairSessionTest, ValidatesIndicesAndCompletePlacementBeforeSelection)
{
    EXPECT_THROW(RepairSession(data, {2}, {0}, conditions, scheduler, network(), selection).reconstruction, std::out_of_range);
    EXPECT_THROW(RepairSession(data, {0}, {4}, conditions, scheduler, network(), selection).reconstruction, std::out_of_range);
    cluster.add_shard({{2}, {0}}, {{7}, {0}});
    EXPECT_THROW(RepairSession(data, {2}, {0}, conditions, scheduler, network(), selection).read(strategy), std::out_of_range);
    EXPECT_TRUE(selection.calls.empty());
}

TEST_F(RepairSessionTest, RejectsIneligiblePolicyResult)
{
    conditions.change_machine_status({{7}, {0}}, false);
    selection.choose = [](auto) { return MachineLocation{{7}, {0}}; };
    EXPECT_THROW(read(network()), std::invalid_argument);
    scheduler.start(network());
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

TEST_F(RepairSessionTest, RejectsOutputOverflowBeforeAllocation)
{
    RepairSession session(data, {0}, {0}, conditions, scheduler, network(), selection);
    auto request = RequestParameters::direct({{1}}, copy_first_input, std::numeric_limits<size_t>::max());
    EXPECT_THROW(session.submit(request), std::overflow_error);
    EXPECT_FALSE(session.network_wait());
}

TEST_F(RepairSessionTest, DirectRequestsUseReconstructionAndAllowAdaptiveSubmissions)
{
    conditions.change_machine_status({{7}, {0}}, false);
    selection.choose = [](auto candidates) { return candidates.back(); };
    strategy.on_repair = [&](const RepairSession &context) {
        for (size_t id : {1u, 2u})
        {
            if (!context.submit(RequestParameters::direct({{id}}, copy_first_input))) return decode_status::failure;
            if (receive(context) != decode_status::success) return decode_status::failure;
        }
        return decode_status::success;
    };
    expect_contents(read(network()));
    EXPECT_EQ(scheduler.now(), sim_time::TimePoint{} + 10us + 128ns);
    EXPECT_EQ(selection.calls.size(), 1u);
    EXPECT_EQ(conditions.get_shard_location({{0}, {0}}), (MachineLocation{{7}, {0}}));
}

TEST_F(RepairSessionTest, AggregationWaitsForInputsThenTransfersOutputFromSelectedHelper)
{
    conditions.change_machine_status({{7}, {0}}, false);
    selection.choose = [&](auto candidates) {
        return selection.calls.size() == 1 ? candidates.back() : candidates.front();
    };
    strategy.on_repair = [&](const RepairSession &context) {
        auto request = RequestParameters::aggregated({{1}, {2}}, [&](auto inputs, auto outputs) {
            EXPECT_EQ(scheduler.now(), sim_time::TimePoint{} + 64ns);
            EXPECT_EQ(inputs.size(), 2u);
            std::ranges::copy(inputs.front(), outputs.front().begin());
            return true;
        });
        if (!context.submit(request)) return decode_status::failure;
        const auto status = receive(context);
        EXPECT_EQ(scheduler.now(), sim_time::TimePoint{} + 5us + 128ns);
        return status;
    };
    expect_contents(read(network()));
    ASSERT_EQ(selection.calls.size(), 2u);
    EXPECT_EQ(selection.calls.back(), (std::vector<MachineLocation>{{{7}, {1}}, {{7}, {2}}}));
}

TEST_F(RepairSessionTest, AggregatorCandidatesDeduplicateHelpersAndLocalInputsAreReady)
{
    conditions.change_machine_status({{7}, {0}}, false);
    cluster.move_shard({{0}, {2}}, {{7}, {1}});
    strategy.on_repair = [&](const RepairSession &context) {
        if (!context.submit(RequestParameters::aggregated({{1}, {2}}, copy_first_input))) return decode_status::failure;
        return receive(context);
    };
    static const ClusterTopology single{{7, 1}};
    FluidNetworkModel local(single); // Accidental remote routing fails.
    expect_contents(read(local));
    ASSERT_EQ(selection.calls.size(), 2u);
    EXPECT_EQ(selection.calls.back(), (std::vector<MachineLocation>{{{7}, {1}}}));
}

TEST_F(RepairSessionTest, UnavailableHelperRejectsWholeRequestWithoutSelectionOrComputation)
{
    conditions.change_machine_status({{7}, {0}}, false);
    conditions.change_machine_status({{7}, {1}}, false);
    strategy.on_repair = [&](const RepairSession &context) {
        auto rejected = RequestParameters::aggregated({{1}, {2}}, [](auto, auto) {
            ADD_FAILURE() << "Rejected request computed";
            return false;
        });
        EXPECT_FALSE(context.submit(rejected));
        EXPECT_EQ(selection.calls.size(), 1u);
        EXPECT_FALSE(context.network_try());
        if (!context.submit(RequestParameters::direct({{2}}, copy_first_input))) return decode_status::failure;
        return receive(context);
    };
    expect_contents(read(network()));
}

TEST_F(RepairSessionTest, OnlyAcceptedHelpersConsumeDiskSamplesInRequestOrder)
{
    // The slow local read determines completion. Its duration must come
    // from the second sample, even though its shard ID sorts first.
    cluster.set_disk({7, 1}, {0.00001L, 1e-11L});
    cluster.set_disk({7, 2}, {3, 0.4});
    conditions.change_machine_status({7, 0}, false);
    const auto reference = conditions;
    RepairSession session(data, {0}, {1}, conditions, scheduler, network(), selection);
    EXPECT_FALSE(session.submit(RequestParameters::direct_batch({{1}, {0}})));
    EXPECT_THROW(session.submit(RequestParameters::direct_batch({{1}, {1}})), std::invalid_argument);
    EXPECT_THROW(session.submit(RequestParameters::direct_batch({{1}, {3}})), std::invalid_argument);
    const auto id = session.submit(RequestParameters::direct_batch({{2}, {1}}));
    ASSERT_TRUE(id);
    reference.get_disk_read_delay({7, 2}, data.shard_size());
    const auto local = reference.get_disk_read_delay({7, 1}, data.shard_size());
    EXPECT_EQ(session.network_wait(*id).completed_at, sim_time::after_microseconds({}, local.count()));
    EXPECT_EQ(conditions.get_disk_read_delay({7, 1}, data.shard_size()),
              reference.get_disk_read_delay({7, 1}, data.shard_size()));
}

TEST_F(RepairSessionTest, DirectRequestCanDeliverUnmodifiedInput)
{
    conditions.change_machine_status({{7}, {0}}, false);
    strategy.on_repair = [&](const RepairSession &context) {
        if (!context.submit(RequestParameters::direct({1}))) return decode_status::failure;
        const auto batch = context.receive();
        if (!batch) return decode_status::failure;
        const auto &helpers = std::get<DirectShardResponse>(batch->payload);
        if (helpers.data.size() != 1) return decode_status::failure;
        std::ranges::copy(helpers.data.at(0).view(), context.output.get());
        return decode_status::success;
    };
    expect_contents(read(network()));
}

TEST_F(RepairSessionTest, CallbackFailurePropagatesAndSchedulerCanBeReused)
{
    conditions.change_machine_status({{7}, {0}}, false);
    strategy.on_repair = [&](const RepairSession &context) {
        auto request = RequestParameters::direct({{1}}, [](auto, auto) -> bool {
            throw std::runtime_error("Compute exception");
        });
        context.submit(request);
        return receive(context);
    };
    try { read(network()); FAIL() << "Expected computation failure"; }
    catch (const std::runtime_error &error) { EXPECT_STREQ(error.what(), "Compute exception"); }
    EXPECT_EQ(scheduler.now(), sim_time::TimePoint{} + 5us);
    strategy.on_repair = [&](const RepairSession &context) {
        context.submit(RequestParameters::direct({{1}}, copy_first_input));
        return receive(context);
    };
    expect_contents(read(network()));
}

TEST_F(RepairSessionTest, RepairExceptionCancelsQueuedComputationAndPreservesFailure)
{
    conditions.change_machine_status({{7}, {0}}, false);
    strategy.on_repair = [&](const RepairSession &) -> decode_status {
        scheduler.request(detail::ResolvedRequest::computation([](auto, auto) {
            ADD_FAILURE() << "Discarded computation ran";
            return true;
        }));
        throw std::domain_error("Decoding failed");
    };
    EXPECT_THROW(read(network()), std::domain_error);
    EXPECT_FALSE(scheduler.network_wait());
}

TEST_F(RepairSessionTest, FailedDecodeCancelsPendingRead)
{
    conditions.change_machine_status({{7}, {0}}, false);
    strategy.on_repair = [&](const RepairSession &context) {
        auto request = RequestParameters::direct({{2}}, [](auto, auto) {
            ADD_FAILURE() << "Cancelled computation ran";
            return false;
        });
        context.submit(request);
        return decode_status::failure;
    };
    EXPECT_THROW(read(network()), std::runtime_error);
    EXPECT_EQ(scheduler.now(), sim_time::TimePoint{});
    EXPECT_EQ(std::get<OperationOutcome>(scheduler.network_try().value()).phase, Operation::Phase::cancelled);
    scheduler.start(network());
    EXPECT_FALSE(scheduler.network_wait());
}

TEST_F(RepairSessionTest, RepairAcrossRackOutageUsesHealthyLocalHelper)
{
    conditions.change_rack_status({7}, false);
    strategy.on_repair = [&](const RepairSession &context) {
        if (!context.submit(RequestParameters::aggregated({{3}}, copy_first_input))) return decode_status::failure;
        return receive(context);
    };
    expect_contents(read(network()));
    ASSERT_EQ(selection.calls.size(), 2u);
    for (const auto &candidates : selection.calls)
        EXPECT_EQ(candidates, (std::vector<MachineLocation>{{{8}, {0}}}));
}

TEST_F(RepairSessionTest, MultiOutputRequestDeliversOneBatchWithOriginalBufferViews)
{
    conditions.change_machine_status({{7}, {0}}, false);
    strategy.on_repair = [&](const RepairSession &context) {
        std::vector<const uint8_t *> addresses;
        auto request = RequestParameters::aggregated({{1}, {2}}, [&](auto inputs, auto outputs) {
            for (auto output : outputs)
                addresses.push_back(output.data());
            for (size_t i = 0; i < inputs.size(); ++i)
                std::ranges::copy(inputs[i], outputs[i].begin());
            return true;
        }, 2);
        if (!context.submit(request)) return decode_status::failure;
        const auto batch = context.receive();
        if (!batch || std::get<AggregateResponse>(batch->payload).data.size() != 2) return decode_status::failure;
        EXPECT_NE(addresses.at(0), addresses.at(1));
        for (size_t i = 0; i < std::get<AggregateResponse>(batch->payload).data.size(); ++i)
        {
            EXPECT_EQ(std::get<AggregateResponse>(batch->payload).data[i].get(), addresses.at(i));
            expect_contents(std::as_bytes(std::span(std::get<AggregateResponse>(batch->payload).data[i].get(), 8)));
        }
        EXPECT_FALSE(context.network_try());
        std::ranges::copy(std::as_bytes(std::span(std::get<AggregateResponse>(batch->payload).data.front().get(), 8)), context.output.get());
        return decode_status::success;
    };
    expect_contents(read(network()));
}

TEST_F(RepairSessionTest, SubmissionExceptionFinalizesEarlierWork)
{
    conditions.change_machine_status({{7}, {0}}, false);
    strategy.on_repair = [&](const RepairSession &context) {
        context.submit(RequestParameters::direct({{2}}, copy_first_input));
        context.submit(RequestParameters::direct({{1}, {3}}, copy_first_input)); // Mixed racks.
        return decode_status::success;
    };
    EXPECT_THROW(read(network()), std::invalid_argument);
    EXPECT_EQ(std::get<OperationOutcome>(scheduler.network_try().value()).phase, Operation::Phase::cancelled);
    scheduler.start(network());
    EXPECT_FALSE(scheduler.network_wait());
}

TEST_F(RepairSessionTest, RejectedStartDoesNotCancelExistingSchedulerSession)
{
    conditions.change_machine_status({{7}, {0}}, false);
    scheduler.start(network());
    const auto id = scheduler.request(detail::ResolvedRequest::computation([](auto, auto) { return true; }));
    EXPECT_THROW(read(network()), std::logic_error);
    EXPECT_EQ(scheduler.network_wait(id).phase, Operation::Phase::succeeded);
}

namespace
{
class RealCodeRecoveryTest : public ::testing::TestWithParam<int>
{
protected:
    std::unique_ptr<LinearCode> code;
    std::unique_ptr<EncodedExtent> storage;
    std::shared_ptr<const std::byte[]> result;
    std::optional<Cluster> cluster;
    std::unique_ptr<StorageConditions> placement;
    std::optional<DeliveryScheduler> scheduler;
    UniformMachineSelection selection{123};
    std::vector<std::vector<std::byte>> originals;

    void initialize(size_t racks)
    {
        if (GetParam() == 0) code = std::make_unique<ReplicaCode>(1, 4);
        else if (GetParam() == 1) code = std::make_unique<ReedSolomonCode>(4, 3, 2);
        else code = std::make_unique<CauchyReedSolomonCode>(4, 3, 8, 3, 2);
        const size_t extent_size = code->num_data_shards() * 792;
        storage = std::make_unique<EncodedExtent>(*code, extent_size, [i = size_t{0}](auto bytes) mutable {
            for (auto &byte : bytes) byte = std::byte((i++ * 13 + 71) % 256);
        });
        const size_t total = code->num_data_shards() + code->num_parity_shards();
        scheduler.reset();
        placement.reset();
        ClusterTopology layout;
        for (size_t rack = 0; rack < racks; ++rack)
            layout.add_rack({rack});
        for (size_t id = 0; id < total; ++id)
            layout.add_machine({id % racks, id / racks});
        cluster.emplace(std::move(layout));
        placement = std::make_unique<StorageConditions>(*cluster);
        scheduler.emplace();
        for (size_t id = 0; id < total; ++id)
            cluster->add_shard({0, id}, {id % racks, id / racks});
        originals.clear();
        for (size_t id = 0; id < total; ++id)
        {
            const auto stored = read(id);
            originals.emplace_back(stored.begin(), stored.end());
        }
    }

    std::span<const std::byte> read(size_t id)
    {
        FluidNetworkModel scenario(cluster->topology(), {0.1, 0.1}, {0.1, 0.1});
        RepairSession session(*storage, {0}, {id}, *placement, *scheduler, std::move(scenario), selection);
        result = GetParam() == 0 ? session.read(DirectStrategy(*code))
                                 : session.read(RackAggregationStrategy(*code));
        return {result.get(), storage->shard_size()};
    }

    void expect_repaired(size_t target)
    {
        const auto old_location = placement->get_shard_location({{0}, {target}});
        const auto repaired = read(target);
        EXPECT_TRUE(std::ranges::equal(repaired, originals[target]));
        EXPECT_NE(repaired.data(), storage->shard({target}).get());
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
