#pragma once

#include <condition_variable>
#include <mutex>
#include <optional>
#include <queue>
#include <stdexcept>
#include <utility>

// Supports a producer and multiple consumers. Close and join all users before
// destroying the queue. Publication synchronizes payload access, not subsequent
// mutations of any borrowed storage referenced by the payload.
template <typename T>
class BlockingQueue
{
public:
    // Never waits for data or the mutex; nullopt may also mean lock contention.
    std::optional<T> try_pop()
    {
        std::unique_lock guard(mutex_, std::try_to_lock);
        if (!guard.owns_lock()) return std::nullopt;
        return pop_locked();
    }

    // Returns nullopt only when closed and drained.
    std::optional<T> wait_pop()
    {
        std::unique_lock guard(mutex_);
        ready_.wait(guard, [this] { return !items_.empty() || !open_; });
        return pop_locked();
    }

    // Unbounded queue: only mutex acquisition can wait; wakes one consumer.
    void push(T item)
    {
        {
            std::lock_guard guard(mutex_);
            if (!open_) throw std::logic_error("Cannot push to a closed queue");
            items_.push(std::move(item));
        }
        ready_.notify_one();
    }

    // Idempotent. Pending items remain consumable; all waiters are awakened.
    void close()
    {
        {
            std::lock_guard guard(mutex_);
            open_ = false;
        }
        ready_.notify_all();
    }

private:
    // Caller holds mutex_. Sharing this path preserves identical pop semantics.
    std::optional<T> pop_locked()
    {
        if (items_.empty()) return std::nullopt;
        T item = std::move(items_.front());
        items_.pop();
        return item;
    }

    std::condition_variable ready_;
    std::queue<T> items_;
    std::mutex mutex_;
    bool open_ = true;
};
