// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#pragma once

#include <chrono>
#include <cstdint>

struct APerformanceHintSession;

// Represents an ADPF hint session (APerformanceHint, Android 13 and later).
class PerformanceHintSession {
public:
    explicit PerformanceHintSession(std::chrono::nanoseconds target);
    ~PerformanceHintSession();

    PerformanceHintSession(const PerformanceHintSession&) = delete;
    PerformanceHintSession& operator=(const PerformanceHintSession&) = delete;

    /// Reports the duration of the last frame's work, and the target duration for the next one.
    /// The actual duration is taken from the calling thread's CPU time so sleeping in the frame
    /// limiter or blocking on the GPU is not reported as work; `actual` is used as a fallback when
    /// CLOCK_THREAD_CPUTIME_ID is unavailable.
    void ReportWork(std::chrono::nanoseconds actual, std::chrono::nanoseconds target);

private:
    APerformanceHintSession* session{};
    std::chrono::nanoseconds current_target{};
    std::int64_t last_cpu_time_ns{-1};
};
