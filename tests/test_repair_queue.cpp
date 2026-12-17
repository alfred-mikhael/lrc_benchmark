#include "src/repair_queue.h"
#include <array>
#include <atomic>
#include <future>
#include <latch>
#include <memory>
#include <thread>
#include <gtest/gtest.h>

TEST(RepairQueueTest, OwnsCallbackAndViewsButBorrowsBuffers)
{
    RepairQueue queue;
    std::array<uint8_t, 2> input{4, 5}, output{};
    {
        const uint8_t offset = 3;
        RepairJob job{17, {input}, {output}, [offset](auto inputs, auto outputs) {
            for (size_t i = 0; i < inputs[0].size(); ++i)
                outputs[0][i] = inputs[0][i] + offset;
            return true;
        }};
        queue.push(std::move(job));
    }
    EXPECT_EQ(output[0], 0); // Publication does not execute computation.
    auto job = queue.try_pop();
    ASSERT_TRUE(job);
    EXPECT_EQ(job->operation_id, 17u);
    ASSERT_EQ(job->inputs.size(), 1u);
    ASSERT_EQ(job->outputs.size(), 1u);
    EXPECT_EQ(job->inputs[0].data(), input.data());
    EXPECT_EQ(job->outputs[0].data(), output.data());
    job->compute(job->inputs, job->outputs);
    EXPECT_EQ(output, (std::array<uint8_t, 2>{7, 8}));
    EXPECT_FALSE(queue.try_pop());
    queue.close();
}

TEST(RepairQueueTest, PreservesCompletionCallbackForSuccessAndFailure)
{
    for (bool fail : {false, true})
    {
        RepairQueue queue;
        int notifications = 0;
        std::exception_ptr reported;
        {
            auto state = std::make_shared<size_t>(17);
            queue.push({*state, {}, {}, [fail](auto, auto) {
                if (fail) throw std::runtime_error("Computation failed");
                return true;
            }, [state, &queue, &notifications, &reported](std::exception_ptr error) {
                EXPECT_EQ(*state, 17u);
                ++notifications;
                reported = error;
                queue.close(); // Callback can access the queue after pop.
            }});
        }
        EXPECT_EQ(notifications, 0);
        auto job = queue.wait_pop();
        ASSERT_TRUE(job);
        ASSERT_TRUE(job->on_complete);
        std::exception_ptr error;
        try
        {
            job->compute(job->inputs, job->outputs);
        }
        catch (...)
        {
            error = std::current_exception();
        }
        job->on_complete(error);
        EXPECT_EQ(notifications, 1);
        EXPECT_EQ(reported, error);
        if (fail)
        {
            ASSERT_TRUE(reported);
            EXPECT_THROW(std::rethrow_exception(reported), std::runtime_error);
        }
        else EXPECT_FALSE(reported);
        EXPECT_FALSE(queue.wait_pop());
    }
}

TEST(RepairQueueTest, DrainsJobsInOrderAfterClosureAndRejectsPush)
{
    RepairQueue queue;
    EXPECT_FALSE(queue.try_pop());
    queue.push({1, {}, {}, [](auto, auto) { return true; }});
    queue.push({2, {}, {}, [](auto, auto) { return true; }});
    queue.close();
    queue.close();
    EXPECT_THROW(queue.push({3, {}, {}, {}}), std::logic_error);
    auto first = queue.try_pop();
    auto second = queue.wait_pop();
    ASSERT_TRUE(first);
    ASSERT_TRUE(second);
    EXPECT_EQ(first->operation_id, 1u);
    EXPECT_EQ(second->operation_id, 2u);
    EXPECT_FALSE(queue.wait_pop());
    EXPECT_FALSE(queue.try_pop());
}

TEST(RepairQueueTest, MultipleConsumersExecuteEveryJobExactlyOnce)
{
    RepairQueue queue;
    constexpr size_t count = 200;
    std::array<std::atomic<int>, count> executions{};
    std::array<std::atomic<int>, count> deliveries{};
    std::latch started(4);
    std::vector<std::jthread> workers;
    for (int i = 0; i < 4; ++i)
        workers.emplace_back([&] {
            started.count_down();
            while (auto job = queue.wait_pop())
            {
                ++deliveries.at(job->operation_id);
                job->compute(job->inputs, job->outputs);
            }
        });
    started.wait();
    for (size_t i = 0; i < count; ++i)
        queue.push({i, {}, {}, [&, i](auto, auto) { ++executions[i]; return true; }});
    queue.close();
    for (auto &worker : workers) worker.join();
    for (size_t i = 0; i < count; ++i)
    {
        EXPECT_EQ(deliveries[i].load(), 1);
        EXPECT_EQ(executions[i].load(), 1);
    }
}

TEST(RepairQueueTest, ClosingEmptyQueueReleasesAllConsumers)
{
    RepairQueue queue;
    std::latch started(4);
    std::vector<std::future<bool>> consumers;
    for (int i = 0; i < 4; ++i)
        consumers.push_back(std::async(std::launch::async, [&] {
            started.count_down();
            return queue.wait_pop().has_value();
        }));
    // Synchronizes startup; closure must work whether wait_pop has blocked yet
    // or observes the closed state on entry. No timing-based ordering assumptions.
    started.wait();
    queue.close();
    for (auto &consumer : consumers) EXPECT_FALSE(consumer.get());
}

TEST(RepairQueueTest, WorkerExecutesOutsideQueueLock)
{
    RepairQueue queue;
    queue.push({1, {}, {}, [&queue](auto, auto) {
        queue.push({2, {}, {}, {}});
        queue.close();
        return true;
    }});
    auto job = queue.wait_pop();
    ASSERT_TRUE(job);
    job->compute(job->inputs, job->outputs);
    auto next = queue.wait_pop();
    ASSERT_TRUE(next);
    EXPECT_EQ(next->operation_id, 2u);
    EXPECT_FALSE(queue.wait_pop());
}

TEST(BlockingQueueTest, SupportsMoveOnlyPayloads)
{
    BlockingQueue<std::unique_ptr<int>> queue;
    queue.push(std::make_unique<int>(42));
    queue.push(std::make_unique<int>(73));
    queue.close();
    auto first = queue.try_pop();
    auto second = queue.wait_pop();
    ASSERT_TRUE(first && *first);
    ASSERT_TRUE(second && *second);
    EXPECT_EQ(**first, 42);
    EXPECT_EQ(**second, 73);
    EXPECT_FALSE(queue.wait_pop());
}
