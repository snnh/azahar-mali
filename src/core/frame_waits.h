// Copyright 2026 Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>

namespace Core {

/// Per-system-frame wait buckets, matching the diagnostic CSV columns after emu_cpu_ms.
enum class FrameWait {
    Worker,
    Tick,
    FreeFrame,
    PresentFence,
    Acquire,
    Present,
    Count,
};

using FrameWaitSample =
    std::array<std::chrono::nanoseconds, static_cast<std::size_t>(FrameWait::Count)>;

/// Each bucket is drained independently. Async work is counted when its scope ends.
class FrameWaitCounters {
public:
    void Add(FrameWait kind, std::chrono::nanoseconds duration) {
        const auto index = static_cast<std::size_t>(kind);
        if (index >= counters.size()) {
            return;
        }
        counters[index].fetch_add(duration.count(), std::memory_order_relaxed);
    }

    /// Returns the accumulated durations and resets every bucket to zero.
    FrameWaitSample Take() {
        FrameWaitSample sample{};
        for (std::size_t i = 0; i < counters.size(); ++i) {
            sample[i] =
                std::chrono::nanoseconds{counters[i].exchange(0, std::memory_order_relaxed)};
        }
        return sample;
    }

private:
    std::array<std::atomic<std::int64_t>, static_cast<std::size_t>(FrameWait::Count)> counters{};
};

/// Measures wall time until destruction and adds it to the selected bucket. When counters is
/// null the disabled path skips both clock reads and counter updates.
class ScopedFrameWait {
public:
    ScopedFrameWait(FrameWaitCounters* counters, FrameWait kind)
        : counters{counters}, kind{kind} {
        if (counters) {
            start = std::chrono::steady_clock::now();
        }
    }

    ~ScopedFrameWait() {
        if (counters) {
            const auto elapsed = std::chrono::steady_clock::now() - start;
            counters->Add(kind, std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed));
        }
    }

    ScopedFrameWait(const ScopedFrameWait&) = delete;
    ScopedFrameWait& operator=(const ScopedFrameWait&) = delete;

private:
    FrameWaitCounters* counters;
    FrameWait kind;
    std::chrono::steady_clock::time_point start{};
};

} // namespace Core
