#include "src/delivery_scheduler.h"
#include <gtest/gtest.h>
#include <type_traits>

namespace
{
using namespace std::chrono_literals;
using TimePoint = NetworkConditions::TimePoint;
static_assert(!std::is_convertible_v<OperationId, RequestId>);
static_assert(!std::is_convertible_v<OperationId, size_t>);
static_assert(std::is_abstract_v<Event>);

class RecordingEvent : public Event
{
public:
    RecordingEvent(TimePoint time, EventId id, std::shared_ptr<std::vector<int>> executed, int value)
        : Event(time, id), executed_(std::move(executed)), value_(value) {}

    void execute(DeliveryScheduler &) override { executed_->push_back(value_); }

private:
    std::shared_ptr<std::vector<int>> executed_;
    int value_;
};
}

TEST(SchedulerEventsTest, OrdersByTimeThenSubmissionAndDoesNotExecuteOnPop)
{
    DeliveryScheduler scheduler(1);
    auto executed = std::make_shared<std::vector<int>>();
    scheduler.schedule_event<RecordingEvent>(TimePoint{} + 20us, executed, 3);
    scheduler.schedule_event<RecordingEvent>(TimePoint{} + 10us, executed, 1);
    scheduler.schedule_event<RecordingEvent>(TimePoint{} + 10us, executed, 2);
    auto first = scheduler.pop_event();
    ASSERT_TRUE(first);
    EXPECT_EQ(first->time, TimePoint{} + 10us);
    EXPECT_TRUE(executed->empty());
    first->execute(scheduler);
    // Same-time events submitted while processing follow those already queued.
    scheduler.schedule_event<RecordingEvent>(TimePoint{} + 10us, executed, 4);
    while (auto event = scheduler.pop_event())
        event->execute(scheduler);
    EXPECT_EQ(*executed, (std::vector<int>{1, 2, 4, 3}));
    EXPECT_TRUE(scheduler.events_.empty());
    EXPECT_FALSE(scheduler.pop_event());
}

TEST(SchedulerEventsTest, ClearDestroysEventsWithoutExecutingAndAllowsReuse)
{
    DeliveryScheduler scheduler(1);
    auto storage = std::make_shared<std::vector<int>>();
    std::weak_ptr<std::vector<int>> observed = storage;
    scheduler.schedule_event<RecordingEvent>(TimePoint{}, storage, 1);
    auto first_id = scheduler.events_.top()->id;
    scheduler.events_ = {};
    EXPECT_TRUE(storage->empty());
    scheduler.schedule_event<RecordingEvent>(TimePoint{}, storage, 2);
    EXPECT_GT(scheduler.events_.top()->id, first_id);
    storage.reset();
    EXPECT_FALSE(observed.expired());
    scheduler.events_ = {};
    EXPECT_TRUE(observed.expired());
}

TEST(ComputationDurationTest, FixedDurationExecutesAndCapturesFailures)
{
    DeliveryScheduler scheduler(1, 12us);
    int calls = 0;
    auto success = scheduler.execute_computation([&] { ++calls; });
    EXPECT_EQ(calls, 1);
    EXPECT_EQ(success.duration, 12us);
    EXPECT_FALSE(success.error);
    auto failure = scheduler.execute_computation([&] {
        ++calls;
        throw std::runtime_error("computation failed");
    });
    EXPECT_EQ(calls, 2);
    EXPECT_EQ(failure.duration, 12us);
    ASSERT_TRUE(failure.error);
    EXPECT_THROW(std::rethrow_exception(failure.error), std::runtime_error);
    EXPECT_THROW(DeliveryScheduler(1, -1us), std::invalid_argument);
}

TEST(ComputationDurationTest, MeasuredAndZeroDurationStillExecute)
{
    int calls = 0;
    auto measured = DeliveryScheduler(1).execute_computation([&] { ++calls; });
    EXPECT_GE(measured.duration, NetworkConditions::Clock::duration::zero());
    EXPECT_FALSE(measured.error);
    auto immediate = DeliveryScheduler(1, 0us).execute_computation([&] { ++calls; });
    EXPECT_EQ(immediate.duration, 0us);
    EXPECT_EQ(calls, 2);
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
