#include "src/blocking_queue.h"
#include <memory>
#include <gtest/gtest.h>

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
