#include "src/shard_queue.h"
#include <mutex>
#include <condition_variable>
#include <stdexcept>
#include <utility>

ShardQueue::ShardQueue() : open(true) {}

std::optional<std::vector<std::span<const uint8_t>>> ShardQueue::try_pop()
{
    auto mtx = std::unique_lock<std::mutex>(lock, std::try_to_lock);
    if (!mtx.owns_lock())
        return std::nullopt;

    if (arrivals.empty())
        return std::nullopt;
    auto s = std::move(arrivals.front());
    arrivals.pop();
    return s;
}

std::optional<std::vector<std::span<const uint8_t>>> ShardQueue::wait_pop()
{
    auto mtx = std::unique_lock<std::mutex>(lock);
    cv.wait(mtx, [this]
            { return !arrivals.empty() || !open; });
    if (arrivals.empty())
        return std::nullopt;

    auto s = std::move(arrivals.front());
    arrivals.pop();
    return s;
}

void ShardQueue::push(std::vector<std::span<const uint8_t>> outputs)
{
    {
        auto mtx = std::scoped_lock<std::mutex>(lock);
        if (!open)
            throw std::logic_error("Cannot publish to a closed arrival queue");
        arrivals.push(std::move(outputs));
    }
    cv.notify_one();
}

void ShardQueue::close()
{
    {
        auto mtx = std::scoped_lock<std::mutex>(lock);
        open = false;
    }
    cv.notify_all();
}
