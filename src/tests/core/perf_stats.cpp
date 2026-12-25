// Copyright 2026 Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <fstream>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <type_traits>
#include <vector>
#include <catch2/catch_test_macros.hpp>
#include "common/scope_exit.h"
#include "common/settings.h"
#include "core/frame_waits.h"
#include "core/gpu_timings.h"
#include "core/perf_stats.h"

TEST_CASE("PerfStats keeps the system work mean without recording", "[core][perf_stats]") {
    Core::PerfStats stats{0};
    REQUIRE(stats.GetMeanFrametime() == 0.0);
    for (int i = 0; i < 5; ++i) {
        stats.BeginSystemFrame();
        stats.EndSystemFrame();
    }
    REQUIRE(stats.GetMeanFrametime() == 0.0);

    double sum_ms = 0;
    for (int i = 1; i <= 3; ++i) {
        stats.BeginSystemFrame();
        stats.EndSystemFrame();
        sum_ms += std::chrono::duration<double, std::milli>(stats.GetLastSystemFrameTime()).count();
        REQUIRE(stats.GetMeanFrametime() == sum_ms / i);
    }
}

TEST_CASE("PerfStats can stop recording before warmup ends", "[core][perf_stats]") {
    const bool previous = Settings::values.record_frame_times;
    const bool updated = Core::PerfStats::game_frames_updated;
    SCOPE_EXIT({
        Settings::values.record_frame_times = previous;
        Core::PerfStats::game_frames_updated = updated;
    });
    Settings::values.record_frame_times = true;
    for (int count = 0; count <= 5; ++count) {
        Core::PerfStats stats{1};
        for (int i = 0; i < count; ++i) {
            stats.BeginSystemFrame();
            stats.RecordVulkanFrame({});
            stats.EndGameFrame();
            stats.EndSystemFrame();
        }
        REQUIRE(stats.GetGameFrameCount() == static_cast<u64>(count));
        REQUIRE(stats.GetMeanFrametime() == 0.0);
    }
}

TEST_CASE("FrameWaitCounters Take starts zero and resets every bucket", "[core][frame_waits]") {
    constexpr std::size_t kCount = static_cast<std::size_t>(Core::FrameWait::Count);
    REQUIRE(kCount == 6);
    Core::FrameWaitCounters counters;
    REQUIRE(counters.Take() == Core::FrameWaitSample{});

    counters.Add(Core::FrameWait::Worker, std::chrono::nanoseconds{12});
    counters.Add(Core::FrameWait::Acquire, std::chrono::nanoseconds{34});
    counters.Add(Core::FrameWait::Count, std::chrono::nanoseconds{56}); // Invalid kind is ignored.
    const auto first = counters.Take();
    REQUIRE(first[static_cast<std::size_t>(Core::FrameWait::Worker)].count() == 12);
    REQUIRE(first[static_cast<std::size_t>(Core::FrameWait::Acquire)].count() == 34);
    REQUIRE(first[static_cast<std::size_t>(Core::FrameWait::Tick)].count() == 0);
    REQUIRE(counters.Take() == Core::FrameWaitSample{});
}

TEST_CASE("FrameWaitCounters accumulates every bucket", "[core][frame_waits]") {
    constexpr std::size_t kCount = static_cast<std::size_t>(Core::FrameWait::Count);
    Core::FrameWaitCounters counters;
    for (std::size_t b = 0; b < kCount; ++b) {
        const std::int64_t step = 11 * static_cast<std::int64_t>(b + 1);
        counters.Add(static_cast<Core::FrameWait>(b), std::chrono::nanoseconds{step});
        counters.Add(static_cast<Core::FrameWait>(b), std::chrono::nanoseconds{step});
    }
    const auto sample = counters.Take();
    for (std::size_t b = 0; b < kCount; ++b) {
        REQUIRE(sample[b] == std::chrono::nanoseconds{22 * static_cast<std::int64_t>(b + 1)});
    }
    REQUIRE(sample.back() == std::chrono::nanoseconds{132}); // Present is the last real bucket.
    REQUIRE(counters.Take() == Core::FrameWaitSample{});
}

TEST_CASE("FrameWaitCounters keeps concurrent Add and Take bounded and exact",
          "[core][frame_waits]") {
    constexpr std::size_t kCount = static_cast<std::size_t>(Core::FrameWait::Count);
    constexpr int kThreads = 2;
    constexpr int kAddsPerThread = 2000;
    constexpr std::int64_t kStep = 10;
    constexpr std::int64_t kExpected =
        static_cast<std::int64_t>(kThreads) * kAddsPerThread * kStep;

    Core::FrameWaitCounters counters;
    std::atomic<int> ready{0};
    std::atomic<bool> start{false};
    std::array<std::thread, kThreads> writers;
    for (auto& writer : writers) {
        writer = std::thread([&] {
            ready.fetch_add(1, std::memory_order_relaxed);
            while (!start.load(std::memory_order_relaxed)) {
                std::this_thread::yield();
            }
            for (int i = 0; i < kAddsPerThread; ++i) {
                for (std::size_t b = 0; b < kCount; ++b) {
                    counters.Add(static_cast<Core::FrameWait>(b), std::chrono::nanoseconds{kStep});
                }
            }
        });
    }
    while (ready.load(std::memory_order_relaxed) != kThreads) {
        std::this_thread::yield();
    }
    start.store(true, std::memory_order_relaxed);

    std::array<std::int64_t, kCount> observed{};
    for (int i = 0; i < 500; ++i) {
        const auto sample = counters.Take();
        for (std::size_t b = 0; b < kCount; ++b) {
            observed[b] += sample[b].count();
        }
    }
    for (auto& writer : writers) {
        writer.join();
    }
    const auto tail = counters.Take();
    for (std::size_t b = 0; b < kCount; ++b) {
        observed[b] += tail[b].count();
        REQUIRE(observed[b] == kExpected);
    }
    REQUIRE(counters.Take() == Core::FrameWaitSample{});
}

TEST_CASE("ScopedFrameWait ignores null counters and measures live waits", "[core][frame_waits]") {
    static_assert(!std::is_copy_constructible_v<Core::ScopedFrameWait>);
    static_assert(!std::is_copy_assignable_v<Core::ScopedFrameWait>);
    constexpr std::size_t kFreeFrame = static_cast<std::size_t>(Core::FrameWait::FreeFrame);
    constexpr std::size_t kTick = static_cast<std::size_t>(Core::FrameWait::Tick);

    Core::FrameWaitCounters counters;
    counters.Add(Core::FrameWait::Tick, std::chrono::nanoseconds{7});
    {
        Core::ScopedFrameWait ignored{nullptr, Core::FrameWait::Worker};
    }
    const auto baseline = counters.Take();
    REQUIRE(baseline[kTick] == std::chrono::nanoseconds{7});
    REQUIRE(baseline[static_cast<std::size_t>(Core::FrameWait::Worker)].count() == 0);

    {
        Core::ScopedFrameWait timer{&counters, Core::FrameWait::FreeFrame};
        std::this_thread::sleep_for(std::chrono::milliseconds{2});
    }
    const auto sample = counters.Take();
    REQUIRE(sample[kFreeFrame] >= std::chrono::milliseconds{2});
    for (std::size_t b = 0; b < sample.size(); ++b) {
        if (b != kFreeFrame) {
            REQUIRE(sample[b].count() == 0);
        }
    }
    REQUIRE(counters.Take() == Core::FrameWaitSample{});
}

namespace fs = std::filesystem;

namespace {
constexpr auto SettleDelay = std::chrono::milliseconds{1};

std::vector<std::vector<std::string>> ReadCsv(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    std::vector<std::vector<std::string>> rows;
    for (std::string line; std::getline(in, line);) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        auto& fields = rows.emplace_back(1);
        for (const char c : line) {
            if (c == ',') {
                fields.emplace_back();
            } else {
                fields.back() += c;
            }
        }
    }
    return rows;
}

// Keep consecutive diagnostic rows at least a millisecond apart so their order stays observable
// without busy waiting on the clock.
void Settle() {
    std::this_thread::sleep_for(SettleDelay);
}

struct TimelineRow {
    std::string event;
    u64 start_us{}, end_us{}, swap_us{}, svc_calls{}, ipc_calls{}, gpu_calls{};
};

// Owns an isolated CSV directory and restores the recording settings on scope exit.
struct IsolatedPerfDir {
    bool old_record = Settings::values.record_frame_times;
    bool old_updated = Core::PerfStats::game_frames_updated;
    fs::path dir;

    IsolatedPerfDir(std::string_view tag, bool record)
        : dir(fs::current_path() /
              ("azahar_" + std::string{tag} + "_" +
               std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()))) {
        REQUIRE(fs::create_directory(dir));
        Settings::values.record_frame_times = record;
    }
    ~IsolatedPerfDir() {
        Settings::values.record_frame_times = old_record;
        Core::PerfStats::game_frames_updated = old_updated;
        std::error_code ec;
        fs::remove_all(dir, ec);
    }
};

std::string FindPrefix(const fs::path& dir, std::string_view suffix) {
    for (const auto& entry : fs::directory_iterator(dir)) {
        const std::string name = entry.path().filename().string();
        if (name.ends_with(suffix)) {
            return name.substr(0, name.size() - suffix.size());
        }
    }
    return {};
}
} // namespace

TEST_CASE("PerfStats writes isolated CSV diagnostics for warmed-up system and GSP frames",
          "[core][perf_stats]") {
    const bool old_record = Settings::values.record_frame_times;
    const bool old_updated = Core::PerfStats::game_frames_updated;
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const fs::path dir = fs::current_path() / ("azahar_perf_test_" + std::to_string(stamp));
    REQUIRE(fs::create_directory(dir));
    SCOPE_EXIT({
        Settings::values.record_frame_times = old_record;
        Core::PerfStats::game_frames_updated = old_updated;
        std::error_code ec;
        fs::remove_all(dir, ec);
    });
    Settings::values.record_frame_times = true;
    const std::array<bool, 6> events{true, false, false, true, false, false};
    {
        Core::PerfStats stats{0x0004010012345678ULL, dir.string()};
        const auto swap = [&] {
            stats.StartSwap();
            Settle();
            stats.EndSwap();
        };
        const auto calls = [&](int svc, int ipc, int gpu) {
            for (int i = 0; i < svc; ++i) {
                stats.BeginSVCProcessing();
                stats.EndSVCProcessing();
            }
            for (int i = 0; i < ipc; ++i) {
                stats.BeginIPCProcessing();
                stats.EndIPCProcessing();
            }
            for (int i = 0; i < gpu; ++i) {
                stats.BeginGPUProcessing();
                stats.EndGPUProcessing();
            }
        };
        swap();
        calls(4, 2, 1); // Warmup work is drained by the fifth sample and never emitted.
        for (int i = 0; i < 5; ++i) {
            stats.EndGameFrame();
            Settle();
        }
        for (int i = 0; i < 5; ++i) {
            stats.RecordVulkanFrame({});
            Settle();
        }
        swap();
        calls(1, 1, 2);
        for (std::size_t i = 0; i < events.size(); ++i) {
            if (events[i]) {
                stats.RecordVulkanFrame({});
            } else {
                stats.EndGameFrame();
            }
            Settle();
            if (i == 0) {
                calls(130, 7, 3); // >64 SVC calls: counters ignore the timing sample rate.
            }
        }
        for (int i = 0; i < 7; ++i) {
            stats.BeginSystemFrame();
            stats.EndSystemFrame();
        }
    }
    constexpr std::string_view kSuffix = "_timeline.csv";
    std::string prefix;
    for (const auto& entry : fs::directory_iterator(dir)) {
        const std::string name = entry.path().filename().string();
        if (name.ends_with(kSuffix)) {
            prefix = name.substr(0, name.size() - kSuffix.size());
        }
    }
    REQUIRE(!prefix.empty());
    const auto work = ReadCsv(dir / (prefix + ".csv"));
    const auto gsp = ReadCsv(dir / (prefix + "_gsp.csv"));
    const auto waits = ReadCsv(dir / (prefix + "_waits.csv"));
    const auto timeline = ReadCsv(dir / (prefix + "_timeline.csv"));
    REQUIRE(work.size() == 2);
    for (const auto& row : work) {
        REQUIRE(row.size() == 1);
        REQUIRE(std::stod(row[0]) >= 0.0);
    }
    REQUIRE(gsp.size() == 5);
    REQUIRE((gsp[0] == std::vector<std::string>{"game_interval_ms"}));
    for (std::size_t i = 1; i < gsp.size(); ++i) {
        REQUIRE(gsp[i].size() == 1);
        REQUIRE(std::stod(gsp[i][0]) > 0.0);
    }
    REQUIRE(waits.size() == 3);
    REQUIRE((waits[0] == std::vector<std::string>{
                          "interval_ms", "emu_cpu_ms", "worker_ms", "tick_ms", "free_frame_ms",
                          "present_fence_ms", "acquire_ms", "present_ms"}));
    for (std::size_t i = 1; i < waits.size(); ++i) {
        REQUIRE(waits[i].size() == 8);
        REQUIRE(std::stod(waits[i][0]) > 0.0);
    }
    REQUIRE(timeline.size() == 7);
    REQUIRE((timeline[0] == std::vector<std::string>{"event", "start_us", "end_us", "swap_us",
                                                     "svc_calls", "ipc_calls", "gpu_commands"}));
    std::vector<TimelineRow> rows;
    for (std::size_t i = 1; i < timeline.size(); ++i) {
        const auto& f = timeline[i];
        REQUIRE(f.size() == 7);
        TimelineRow row{f[0], std::stoull(f[1]), std::stoull(f[2])};
        REQUIRE(row.start_us < row.end_us);
        if (row.event == "gsp") {
            REQUIRE(f[3].empty());
            REQUIRE(f[4].empty());
            REQUIRE(f[5].empty());
            REQUIRE(f[6].empty());
        } else {
            row.swap_us = std::stoull(f[3]);
            row.svc_calls = std::stoull(f[4]);
            row.ipc_calls = std::stoull(f[5]);
            row.gpu_calls = std::stoull(f[6]);
        }
        rows.push_back(row);
    }
    REQUIRE(rows.size() == 6);
    for (std::size_t i = 0; i < rows.size(); ++i) {
        REQUIRE(rows[i].event == (events[i] ? "system" : "gsp"));
        if (i > 0) {
            REQUIRE(rows[i - 1].end_us < rows[i].end_us);
        }
    }
    REQUIRE(rows[3].start_us == rows[0].end_us);
    REQUIRE(rows[2].start_us == rows[1].end_us);
    REQUIRE(rows[4].start_us == rows[2].end_us);
    REQUIRE(rows[5].start_us == rows[4].end_us);
    REQUIRE(rows[0].swap_us > 0);
    REQUIRE(rows[0].swap_us <= rows[0].end_us - rows[0].start_us);
    REQUIRE((std::array<u64, 3>{rows[0].svc_calls, rows[0].ipc_calls, rows[0].gpu_calls} ==
             std::array<u64, 3>{1, 1, 2}));
    REQUIRE(rows[3].swap_us == 0);
    REQUIRE((std::array<u64, 3>{rows[3].svc_calls, rows[3].ipc_calls, rows[3].gpu_calls} ==
             std::array<u64, 3>{130, 7, 3}));
}

TEST_CASE("GPU timestamp ticks convert with timestamp period", "[core][gpu_timings]") {
    REQUIRE(Core::GpuTimestampTicksToNanoseconds(0, 13.5) == 0);
    REQUIRE(Core::GpuTimestampTicksToNanoseconds(100, 0.0) == 0);
    REQUIRE(Core::GpuTimestampTicksToNanoseconds(100, 13.5) == 1350);
    REQUIRE(Core::GpuTimestampTicksToNanoseconds(1, 13.5) == 14);
    REQUIRE(Core::GpuTimestampTicksToNanoseconds(std::numeric_limits<u64>::max(), 1.0) ==
            std::numeric_limits<u64>::max());
}

TEST_CASE("PerfStats aligns GPU diagnostics with system frame rows", "[core][perf_stats][gpu]") {
    IsolatedPerfDir isolated{"gpu_rows", true};
    {
        Core::PerfStats stats{0x0004010012345678ULL, isolated.dir.string()};
        for (int i = 0; i < 5; ++i) {
            stats.RecordVulkanFrame({}, static_cast<u64>(i));
        }
        stats.RecordVulkanFrame({}, 100);
        Core::GpuFrameSample sample{};
        sample.renderpass_ns = 1'500'000;
        sample.display_transfer_ns = 250'000;
        sample.texture_transfer_ns = 125'000;
        sample.present_copy_ns = 750'000;
        sample.scopes = 4;
        stats.RecordGpuFrame(100, sample);
        stats.RecordVulkanFrame({}, 101);
        stats.RecordGpuFrame(101, Core::GpuFrameSample{});
        stats.RecordGpuFrame(999, sample); // Unknown frame ids are ignored.
    }
    const std::string prefix = FindPrefix(isolated.dir, "_timeline.csv");
    REQUIRE(!prefix.empty());
    const auto timeline = ReadCsv(isolated.dir / (prefix + "_timeline.csv"));
    const auto gpu = ReadCsv(isolated.dir / (prefix + "_gpu.csv"));
    REQUIRE(timeline.size() == 3);
    REQUIRE(gpu.size() == 3);
    REQUIRE((gpu[0] == std::vector<std::string>{
                          "frame_id", "start_us", "end_us", "gpu_renderpass_ms",
                          "gpu_display_transfer_ms", "gpu_texture_transfer_ms",
                          "gpu_present_copy_ms", "gpu_scopes", "battery_temp_c",
                          "thermal_status", "thermal_headroom", "gpu_freq_mhz",
                          "gpu_load_pct"}));
    REQUIRE(gpu[1].size() == 13);
    REQUIRE(gpu[1][0] == "100");
    REQUIRE(gpu[1][1] == timeline[1][1]);
    REQUIRE(gpu[1][2] == timeline[1][2]);
    REQUIRE(gpu[1][3] == "1.500000");
    REQUIRE(gpu[1][4] == "0.250000");
    REQUIRE(gpu[1][5] == "0.125000");
    REQUIRE(gpu[1][6] == "0.750000");
    REQUIRE(gpu[1][7] == "4");
    REQUIRE(gpu[1][9] == "-1");
    REQUIRE(gpu[2].size() == 13);
    REQUIRE(gpu[2][0] == "101");
    REQUIRE(gpu[2][1] == timeline[2][1]);
    REQUIRE(gpu[2][2] == timeline[2][2]);
    REQUIRE(gpu[2][3] == "0.000000");
    REQUIRE(gpu[2][7] == "0");
}

TEST_CASE("PerfStats writes no JIT CSV unless recording is on and JIT is enabled",
          "[core][perf_stats]") {
    // Frame recording off: no history, no diagnostics.
    IsolatedPerfDir disabled{"jit_record_off", false};
    {
        Core::PerfStats stats{0x0004010012345678ULL, disabled.dir.string()};
        stats.EnableJitRecording();
        stats.RecordJitBlock(100);
        stats.RecordVulkanFrame({});
        stats.EndGameFrame();
    }
    REQUIRE(fs::is_empty(disabled.dir));

    // Recording on but JIT diagnostics never enabled: timeline exists without `_jit.csv`.
    IsolatedPerfDir unenabled{"jit_flag_off", true};
    {
        Core::PerfStats stats{0x0004010012345678ULL, unenabled.dir.string()};
        REQUIRE_FALSE(stats.IsJitRecording());
        stats.RecordJitBlock(50);
        for (int i = 0; i < 6; ++i) {
            stats.RecordVulkanFrame({});
        }
    }
    REQUIRE(!FindPrefix(unenabled.dir, "_timeline.csv").empty());
    REQUIRE(FindPrefix(unenabled.dir, "_jit.csv").empty());
}

TEST_CASE("PerfStats JIT CSV rows match timeline system rows and exact block totals",
          "[core][perf_stats]") {
    IsolatedPerfDir isolated{"jit_rows", true};
    {
        Core::PerfStats stats{0x0004010012345678ULL, isolated.dir.string()};
        REQUIRE_FALSE(stats.IsJitRecording());
        stats.EnableJitRecording();
        REQUIRE(stats.IsJitRecording());
        for (int i = 0; i < 5; ++i) { // Warmup compilations are dropped with the warmup rows.
            stats.RecordJitBlock(9000);
            stats.RecordVulkanFrame({});
        }
        stats.RecordVulkanFrame({}); // Enabled with no compilation still exports zeroes.
        stats.RecordJitBlock(700);
        stats.RecordJitBlock(300);
        stats.RecordVulkanFrame({}); // Two known blocks: total 1000 ns, max 700 ns.
        stats.RecordVulkanFrame({}); // The next empty frame clears the counters.
    }
    const std::string prefix = FindPrefix(isolated.dir, "_timeline.csv");
    REQUIRE(!prefix.empty());
    const auto jit = ReadCsv(isolated.dir / (prefix + "_jit.csv"));
    const auto timeline = ReadCsv(isolated.dir / (prefix + "_timeline.csv"));
    REQUIRE((jit.size() == 4 && timeline.size() == 4));
    REQUIRE((jit[0] == std::vector<std::string>{"start_us", "end_us", "jit_blocks",
                                                "jit_total_ns", "jit_max_ns"}));
    for (std::size_t i = 1; i < jit.size(); ++i) {
        REQUIRE((timeline[i][0] == "system"));
        REQUIRE(jit[i].size() == 5);
        for (const auto& f : jit[i]) {
            REQUIRE((!f.empty() && f.find_first_not_of("0123456789") == std::string::npos));
        }
        REQUIRE((jit[i][0] == timeline[i][1]));
        REQUIRE((jit[i][1] == timeline[i][2]));
    }
    const std::vector<std::vector<std::string>> counts{
        {"0", "0", "0"}, {"2", "1000", "700"}, {"0", "0", "0"}};
    for (std::size_t r = 0; r < counts.size(); ++r) {
        const auto& row = jit[r + 1];
        REQUIRE((std::vector<std::string>{row[2], row[3], row[4]} == counts[r]));
    }
}
