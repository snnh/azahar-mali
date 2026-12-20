// Copyright 2026 Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#pragma once

#include <atomic>
#include <mutex>
#include <thread>
#include "common/common_types.h"

namespace Common {

/**
 * Recursive mutex with a low-overhead same-thread fast path.
 *
 * The HLE lock is acquired on every guest SVC. Most SVCs are not nested, but nested SVC/HLE
 * paths and the DSP interrupt thread still require recursive, cross-thread behavior. The owner
 * field is only an optimization hint; the underlying mutex still provides all synchronization.
 */
class RecursiveLock {
public:
    void lock() {
        const auto self = std::this_thread::get_id();
        if (owner.load(std::memory_order_relaxed) == self) {
            ++depth;
            return;
        }

        slow_mutex.lock();
        owner.store(self, std::memory_order_relaxed);
        depth = 1;
    }

    void unlock() {
        if (--depth == 0) {
            owner.store(std::thread::id{}, std::memory_order_relaxed);
            slow_mutex.unlock();
        }
    }

private:
    std::mutex slow_mutex;
    std::atomic<std::thread::id> owner{};
    u32 depth{0};
};

} // namespace Common
