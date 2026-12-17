#include "src/delivery_scheduler.h"
#include "src/simulation.h"
#include <gtest/gtest.h>
#include <type_traits>

namespace
{
using namespace std::chrono_literals;
using TimePoint = NetworkConditions::TimePoint;
static_assert(!std::is_convertible_v<OperationId, RequestId>);
static_assert(!std::is_convertible_v<OperationId, size_t>);
static_assert(std::is_abstract_v<Event>);

struct Trace
{
    std::vector<Event::EventId> ids;
    std::vector<TimePoint> times;
};

class RecordingEvent final : public Event
{
public:
    RecordingEvent(TimePoint time, EventId id, std::shared_ptr<Trace> trace, bool follow_up = false)
        : Event(time, id), trace_(std::move(trace)), follow_up_(follow_up) {}

    void execute(Simulation &simulation) override
    {
        trace_->ids.push_back(id);
        trace_->times.push_back(simulation.now());
        if (follow_up_)
            simulation.schedule_event<RecordingEvent>(simulation.now(), trace_);
    }

private:
    std::shared_ptr<Trace> trace_;
    bool follow_up_;
};
}

TEST(SimulationTest, ExecutesOneEventAtATimeAndOrdersFollowUpsAfterExistingTies)
{
    Simulation simulation;
    auto trace = std::make_shared<Trace>();
    const auto early = TimePoint{} + 10us;
    const auto late = TimePoint{} + 20us;
    simulation.schedule_event<RecordingEvent>(late, trace);
    simulation.schedule_event<RecordingEvent>(early, trace, true);
    simulation.schedule_event<RecordingEvent>(early, trace);
    EXPECT_EQ(simulation.now(), TimePoint{});
    EXPECT_TRUE(trace->ids.empty());
    ASSERT_TRUE(simulation.process_next_event());
    ASSERT_EQ(trace->ids.size(), 1u);
    EXPECT_EQ(simulation.now(), early);
    EXPECT_THROW(simulation.schedule_event<RecordingEvent>(TimePoint{}, trace), std::invalid_argument);
    for (int i = 0; i < 3; ++i)
        ASSERT_TRUE(simulation.process_next_event());
    EXPECT_FALSE(simulation.process_next_event());
    EXPECT_EQ(simulation.now(), late);
    EXPECT_EQ(trace->times, (std::vector<TimePoint>{early, early, early, late}));
    EXPECT_EQ(trace->ids, (std::vector<Event::EventId>{{1}, {2}, {3}, {0}}));
}

TEST(SimulationTest, ResetReleasesPendingWorkAndPreservesSequence)
{
    Simulation simulation;
    auto trace = std::make_shared<Trace>();
    simulation.schedule_event<RecordingEvent>(TimePoint{} + 10us, trace);
    ASSERT_TRUE(simulation.process_next_event());
    EXPECT_FALSE(simulation.process_next_event());
    auto pending = std::make_shared<Trace>();
    std::weak_ptr<Trace> observed = pending;
    simulation.schedule_event<RecordingEvent>(simulation.now(), std::move(pending));
    EXPECT_FALSE(observed.expired());
    simulation.reset();
    EXPECT_TRUE(observed.expired());
    EXPECT_EQ(simulation.now(), TimePoint{});
    EXPECT_FALSE(simulation.process_next_event());
    simulation.schedule_event<RecordingEvent>(simulation.now(), trace);
    ASSERT_TRUE(simulation.process_next_event());
    ASSERT_EQ(trace->ids.size(), 2u);
    EXPECT_GT(trace->ids.back(), trace->ids.front());
}

TEST(DeliveryOperationTest, ReusingSessionDoesNotReuseOperationIds)
{
    DeliveryScheduler scheduler(1);
    auto submit = [&] {
        scheduler.start(std::make_shared<ShardQueue>(), NetworkConditions{});
        auto id = scheduler.schedule_rack_request({RepairMode::direct, {}, {}, {}, {}}, {}, {});
        scheduler.wait();
        return id;
    };
    const auto first = submit();
    EXPECT_GT(submit(), first);
}

TEST(ComputationDurationTest, RejectsNegativeDuration)
{
    EXPECT_THROW(DeliveryScheduler(1, -1us), std::invalid_argument);
}

TEST(ComputationDurationTest, FixedDurationsStillExecuteAndReportFailures)
{
    for (auto duration : {0us, 12us})
    {
        DeliveryScheduler scheduler(1, duration);
        scheduler.start(std::make_shared<ShardQueue>(), NetworkConditions{});
        auto request = RepairRequest::direct(RackId{0}, ShardId{0});
        request.shard_ids.clear();
        request.compute = [](auto, auto) { throw std::runtime_error("computation failed"); };
        scheduler.schedule_rack_request(std::move(request), {}, {});
        EXPECT_THROW(scheduler.wait(), std::runtime_error);
    }
}

TEST(DiscreteEventOwnershipTest, DirectShardOutlivesResponseAndReleasesBeforeScheduler)
{
    DeliveryScheduler scheduler(1);
    const MachineLocation local{RackId{0}, MachineId{0}};
    NetworkConditions network;
    network.add_rack(local.rack_id);
    network.add_machine(local);
    auto arrivals = std::make_shared<ShardQueue>();
    scheduler.start(arrivals, network);
    auto storage = std::make_shared<uint8_t[]>(1);
    storage[0] = 42;
    std::weak_ptr<uint8_t[]> observed = storage;
    auto request = RepairRequest::direct(local.rack_id, ShardId{0});
    request.shard_size = 1;
    request.inputs = {storage};
    scheduler.schedule_rack_request(std::move(request), {local}, local);
    storage.reset();
    scheduler.wait();
    auto response = arrivals->try_pop();
    ASSERT_TRUE(response);
    {
        auto helper = std::get<DirectShardResponse>(response->payload).view(0);
        response.reset();
        ASSERT_FALSE(observed.expired());
        ASSERT_EQ(helper.bytes.size(), 1u);
        EXPECT_EQ(helper.bytes.front(), std::byte{42});
    }
    EXPECT_TRUE(observed.expired());
}

TEST(DiscreteEventOwnershipTest, ComputedResponseRetainsOnlyOutputAcrossSchedulerDestruction)
{
    std::weak_ptr<uint8_t[]> input, output;
    auto arrivals = std::make_shared<ShardQueue>();
    {
        DeliveryScheduler scheduler(1);
        const MachineLocation local{RackId{0}, MachineId{0}};
        NetworkConditions network;
        network.add_rack(local.rack_id);
        network.add_machine(local);
        scheduler.start(arrivals, network);
        auto source = std::make_shared<uint8_t[]>(1);
        auto destination = std::make_shared<uint8_t[]>(1);
        input = source;
        output = destination;
        source[0] = 7;
        auto request = RepairRequest::direct(local.rack_id, ShardId{0});
        request.shard_size = 1;
        request.inputs = {source};
        request.outputs = {destination};
        request.compute = [](auto inputs, auto outputs) { outputs[0][0] = inputs[0][0] + 1; };
        scheduler.schedule_rack_request(std::move(request), {local}, local);
        source.reset();
        destination.reset();
        scheduler.wait();
        EXPECT_TRUE(input.expired());
    }
    auto response = arrivals->try_pop();
    ASSERT_TRUE(response);
    EXPECT_EQ(std::get<AggregateResponse>(response->payload).shard_size, 1u);
    ASSERT_FALSE(output.expired());
    EXPECT_EQ(std::get<AggregateResponse>(response->payload).data.at(0)[0], 8);
    response.reset();
    EXPECT_TRUE(output.expired());
}
