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

class TestEvent : public Event
{
public:
    using Event::Event;
    void execute(DeliveryScheduler &) override {}
};
}

TEST(EventTest, EarlierTimeWinsThenLowerId)
{
    auto late = std::make_shared<TestEvent>(TimePoint{} + 20us, Event::EventId{0});
    auto first = std::make_shared<TestEvent>(TimePoint{} + 10us, Event::EventId{1});
    auto second = std::make_shared<TestEvent>(TimePoint{} + 10us, Event::EventId{2});
    Event::Later later;
    EXPECT_TRUE(later(late, first));
    EXPECT_FALSE(later(first, late));
    EXPECT_TRUE(later(second, first));
    EXPECT_FALSE(later(first, second));
    EXPECT_FALSE(later(first, first));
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
