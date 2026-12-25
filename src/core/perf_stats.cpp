// Copyright 2017-2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <deque>
#include <iterator>
#include <limits>
#include <locale>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>
#if !defined(_WIN32)
#include <time.h>
#endif
#include <fmt/chrono.h>
#include <fmt/format.h>
#include "common/file_util.h"
#include "common/logging/log.h"
#include "common/settings.h"
#include "common/thermal_monitor.h"
#include "core/core_timing.h"
#include "core/frame_waits.h"
#include "core/gpu_timings.h"
#include "core/perf_stats.h"
#include "video_core/gpu.h"

using namespace std::chrono_literals;
using DoubleSecs = std::chrono::duration<double, std::chrono::seconds::period>;
using std::chrono::duration_cast;
using std::chrono::microseconds;

constexpr double FRAME_LENGTH = 1.0 / SCREEN_REFRESH_RATE;
// Purposefully ignore the first five frames, as there's a significant amount of overhead in
// booting that we shouldn't account for
constexpr std::size_t IgnoreFrames = 5;
constexpr std::size_t MaxFrames = 216000; // One hour at 60 Hz

namespace Core {

namespace {

// SVCs run on each emulated CPU thread. Keep sampling bookkeeping thread-local so cores do not
// overwrite each other's begin/end pairing; sampled times are scaled up when accumulated.
struct TimingSampleState {
    PerfStats::Clock::time_point svc_start;
    PerfStats::Clock::time_point ipc_start;
    PerfStats::Clock::time_point gpu_start;
    u32 svc_sample_countdown = 0;
    bool svc_active = false;
    bool ipc_active = false;
    bool gpu_active = false;
};

thread_local TimingSampleState timing_sample;

// Wall interval and emulation-thread CPU time, then one elapsed time per wait bucket.
using WaitRow = std::array<float, 2 + FrameWaitSample{}.size()>;
static_assert(WaitRow{}.size() == 8);
constexpr char WaitCsvHeader[] =
    "interval_ms,emu_cpu_ms,worker_ms,tick_ms,free_frame_ms,present_fence_ms,acquire_ms,"
    "present_ms\n";

std::optional<std::chrono::nanoseconds> QueryThreadCpuTime() {
#ifdef CLOCK_THREAD_CPUTIME_ID
    timespec ts{};
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts) == 0) {
        return std::chrono::seconds{ts.tv_sec} + std::chrono::nanoseconds{ts.tv_nsec};
    }
#endif
    return std::nullopt;
}

void WriteWaitCsv(const std::string& filename, const std::deque<WaitRow>& rows) {
    FileUtil::IOFile file(filename, "w");
    if (!file.IsOpen()) {
        return;
    }
    // Keep shutdown memory bounded even for a full hour of samples.
    constexpr std::size_t ChunkBytes = 64 * 1024;
    std::string chunk{WaitCsvHeader};
    chunk.reserve(ChunkBytes + 128);
    for (const auto& row : rows) {
        for (std::size_t i = 0; i < row.size(); ++i) {
            if (!std::isnan(row[i])) {
                fmt::format_to(std::back_inserter(chunk), "{:.6f}", row[i]);
            }
            chunk.push_back(i + 1 == row.size() ? '\n' : ',');
        }
        if (chunk.size() >= ChunkBytes) {
            if (file.WriteString(chunk) != chunk.size()) {
                return;
            }
            chunk.clear();
        }
    }
    if (!chunk.empty()) {
        file.WriteString(chunk);
    }
}

constexpr char GpuCsvHeader[] =
    "frame_id,start_us,end_us,gpu_renderpass_ms,gpu_display_transfer_ms,"
    "gpu_texture_transfer_ms,gpu_present_copy_ms,gpu_scopes,battery_temp_c,thermal_status,"
    "thermal_headroom,gpu_freq_mhz,gpu_load_pct\n";

struct GpuRow {
    u64 frame_id{};
    u64 start_us{};
    u64 end_us{};
    f64 renderpass_ms{};
    f64 display_transfer_ms{};
    f64 texture_transfer_ms{};
    f64 present_copy_ms{};
    u64 scopes{};
    f64 battery_temp_c{};
    f64 thermal_headroom{};
    s32 thermal_status{-1};
    f64 gpu_freq_mhz{};
    f64 gpu_load_pct{};
};

void WriteGpuCsv(const std::string& filename, const std::deque<GpuRow>& rows) {
    FileUtil::IOFile file(filename, "w");
    if (!file.IsOpen()) {
        return;
    }
    constexpr std::size_t ChunkBytes = 64 * 1024;
    std::string chunk{GpuCsvHeader};
    chunk.reserve(ChunkBytes + 256);
    const auto append_number = [](std::string& out, f64 value) {
        if (!std::isnan(value)) {
            fmt::format_to(std::back_inserter(out), "{:.6f}", value);
        }
    };
    for (const auto& row : rows) {
        fmt::format_to(std::back_inserter(chunk), "{},{},{}", row.frame_id, row.start_us,
                       row.end_us);
        chunk.push_back(',');
        append_number(chunk, row.renderpass_ms);
        chunk.push_back(',');
        append_number(chunk, row.display_transfer_ms);
        chunk.push_back(',');
        append_number(chunk, row.texture_transfer_ms);
        chunk.push_back(',');
        append_number(chunk, row.present_copy_ms);
        fmt::format_to(std::back_inserter(chunk), ",{},", row.scopes);
        append_number(chunk, row.battery_temp_c);
        fmt::format_to(std::back_inserter(chunk), ",{},", row.thermal_status);
        append_number(chunk, row.thermal_headroom);
        chunk.push_back(',');
        append_number(chunk, row.gpu_freq_mhz);
        chunk.push_back(',');
        append_number(chunk, row.gpu_load_pct);
        chunk.push_back('\n');
        if (chunk.size() >= ChunkBytes) {
            if (file.WriteString(chunk) != chunk.size()) {
                return;
            }
            chunk.clear();
        }
    }
    if (!chunk.empty()) {
        file.WriteString(chunk);
    }
}

constexpr char TimelineCsvHeader[] =
    "event,start_us,end_us,swap_us,svc_calls,ipc_calls,gpu_commands\n";

// One row of the merged diagnostic timeline. `system` rows come from RecordVulkanFrame (the same
// samples as `_waits.csv`) and `gsp` rows from EndGameFrame (the same samples as `_gsp.csv`).
struct TimelineSystemRow {
    u64 start_us;
    u64 end_us;
    u64 swap_us;
    u64 svc_calls;
    u64 ipc_calls;
    u64 gpu_calls;
};

struct TimelineGspRow {
    u64 start_us;
    u64 end_us;
};

// One `system` row of the JIT diagnostics; its timestamps are identical to the matching
// TimelineSystemRow. `total_ns` is host wall-clock time spent in JIT compilation on cache misses.
struct JitRow {
    u64 start_us;
    u64 end_us;
    u64 blocks;
    u64 total_ns;
    u64 max_ns;
};

constexpr char JitCsvHeader[] = "start_us,end_us,jit_blocks,jit_total_ns,jit_max_ns\n";

void WriteJitCsv(const std::string& filename, const std::deque<JitRow>& rows) {
    FileUtil::IOFile file(filename, "w");
    if (!file.IsOpen()) {
        return;
    }
    constexpr std::size_t ChunkBytes = 64 * 1024;
    std::string chunk{JitCsvHeader};
    chunk.reserve(ChunkBytes + 128);
    for (const auto& row : rows) {
        fmt::format_to(std::back_inserter(chunk), "{},{},{},{},{}\n", row.start_us, row.end_us,
                       row.blocks, row.total_ns, row.max_ns);
        if (chunk.size() >= ChunkBytes) {
            if (file.WriteString(chunk) != chunk.size()) {
                return;
            }
            chunk.clear();
        }
    }
    if (!chunk.empty()) {
        file.WriteString(chunk);
    }
}

// Both row kinds share the history's steady-clock origin; clamp just in case a timestamp
// predates it.
u64 SteadyMicrosSince(std::chrono::steady_clock::time_point origin,
                      std::chrono::steady_clock::time_point timestamp) {
    if (timestamp <= origin) {
        return 0;
    }
    return static_cast<u64>(
        std::chrono::duration_cast<std::chrono::microseconds>(timestamp - origin).count());
}

void WriteTimelineCsv(const std::string& filename,
                      const std::deque<TimelineSystemRow>& system_rows,
                      const std::deque<TimelineGspRow>& gsp_rows) {
    FileUtil::IOFile file(filename, "w");
    if (!file.IsOpen()) {
        return;
    }
    // Keep shutdown memory bounded even for a full hour of samples.
    constexpr std::size_t ChunkBytes = 64 * 1024;
    std::string chunk{TimelineCsvHeader};
    chunk.reserve(ChunkBytes + 128);
    // Both lists are chronological; merge them by end_us (system rows first on a tie).
    std::size_t system_index = 0;
    std::size_t gsp_index = 0;
    while (system_index < system_rows.size() || gsp_index < gsp_rows.size()) {
        const bool take_system =
            gsp_index >= gsp_rows.size() ||
            (system_index < system_rows.size() &&
             system_rows[system_index].end_us <= gsp_rows[gsp_index].end_us);
        if (take_system) {
            const auto& row = system_rows[system_index++];
            fmt::format_to(std::back_inserter(chunk), "system,{},{},{},{},{},{}\n", row.start_us,
                           row.end_us, row.swap_us, row.svc_calls, row.ipc_calls, row.gpu_calls);
        } else {
            const auto& row = gsp_rows[gsp_index++];
            fmt::format_to(std::back_inserter(chunk), "gsp,{},{},,,,\n", row.start_us, row.end_us);
        }
        if (chunk.size() >= ChunkBytes) {
            if (file.WriteString(chunk) != chunk.size()) {
                return;
            }
            chunk.clear();
        }
    }
    if (!chunk.empty()) {
        file.WriteString(chunk);
    }
}

} // namespace

bool PerfStats::game_frames_updated = true;

struct PerfStats::FrameHistory {
    FrameHistory() {
        system_work_ms.reserve(MaxFrames);
        game_interval_ms.reserve(MaxFrames);
    }

    std::vector<double> system_work_ms;
    std::vector<double> game_interval_ms;
    std::chrono::steady_clock::time_point last_game_frame;

    // Grow incrementally without copying earlier samples on the emulation thread.
    std::deque<WaitRow> waits_ms;
    std::size_t waits_samples{};
    std::chrono::steady_clock::time_point waits_wall{};
    std::optional<std::chrono::nanoseconds> waits_cpu;
    std::thread::id waits_thread{};

    // Shared steady-clock origin for every `_timeline.csv` timestamp. The rows grow incrementally
    // without any large preallocation.
    std::chrono::steady_clock::time_point timeline_origin{std::chrono::steady_clock::now()};
    std::deque<TimelineSystemRow> timeline_system;
    std::deque<TimelineGspRow> timeline_gsp;

    // JIT block diagnostics (`_jit.csv`). Only the emulation thread touches the counters and
    // rows: EnableJitRecording/RecordJitBlock and RecordVulkanFrame all run there, so no
    // per-block locking is needed. `jit_enabled` is atomic so IsJitRecording can be queried
    // from any thread. Counters are drained (and cleared) on every RecordVulkanFrame call,
    // including the five warmup samples, so each emitted row covers only its own interval.
    std::atomic<bool> jit_enabled{false};
    u64 jit_blocks{};
    u64 jit_total_ns{};
    u64 jit_max_ns{};
    std::deque<JitRow> jit_rows;

    // Frame-aligned GPU and thermal diagnostics (`_gpu.csv`). Rows are created by
    // RecordVulkanFrame and completed asynchronously by RecordGpuFrame when timestamp queries
    // finish; thermal values are sampled at most once per second by ThermalMonitor.
    std::deque<GpuRow> gpu_rows;
    std::unordered_map<u64, std::size_t> gpu_row_indices;
    Common::ThermalMonitor thermal_monitor;

    // Per-interval diagnostic counters, drained by RecordVulkanFrame. Shared by all threads with
    // relaxed atomics so Begin*Processing and EndSwap stay lock-free; never reset by
    // GetAndResetStats. `history` is created once in the constructor and never replaced, so
    // checking the pointer is enough to tell whether recording is enabled.
    std::atomic<u64> svc_entries{0};
    std::atomic<u64> ipc_entries{0};
    std::atomic<u64> gpu_entries{0};
    std::atomic<u64> swap_ns{0};
    std::string log_dir;
};

PerfStats::PerfStats(u64 title_id, std::string log_dir) : title_id(title_id) {
    if (Settings::values.record_frame_times && title_id != 0) {
        history = std::make_unique<FrameHistory>();
        history->log_dir = std::move(log_dir);
    }
}

PerfStats::~PerfStats() {
    if (!history || !Settings::values.record_frame_times ||
        (history->system_work_ms.empty() && history->game_interval_ms.empty() &&
         history->waits_ms.empty() && history->jit_rows.empty() &&
         history->gpu_rows.empty())) {
        return;
    }

    const std::time_t t = std::time(nullptr);
    const std::string path = history->log_dir.empty()
                                 ? FileUtil::GetUserPath(FileUtil::UserPath::LogDir)
                                 : history->log_dir;
    const auto prefix = fmt::format("{}/{:%F-%H-%M}_{:016X}", path, *std::localtime(&t), title_id);
    const auto write_csv = [](const std::string& filename, const std::vector<double>& samples,
                              const char* header) {
        if (samples.empty()) {
            return;
        }
        std::ostringstream stream;
        stream.imbue(std::locale::classic());
        stream << header;
        std::copy(samples.begin(), samples.end(), std::ostream_iterator<double>(stream, "\n"));
        FileUtil::WriteStringToFile(true, filename, stream.view());
    };
    // Preserve the original headerless system work CSV for existing tools.
    write_csv(prefix + ".csv", history->system_work_ms, "");
    write_csv(prefix + "_gsp.csv", history->game_interval_ms, "game_interval_ms\n");

    if (!history->waits_ms.empty()) {
        WriteWaitCsv(prefix + "_waits.csv", history->waits_ms);
    }
    if (!history->timeline_system.empty() || !history->timeline_gsp.empty()) {
        WriteTimelineCsv(prefix + "_timeline.csv", history->timeline_system,
                         history->timeline_gsp);
    }
    // Only emit `_jit.csv` when JIT recording was enabled; otherwise the file is not created.
    if (history->jit_enabled.load(std::memory_order_acquire) && !history->jit_rows.empty()) {
        WriteJitCsv(prefix + "_jit.csv", history->jit_rows);
    }
    if (!history->gpu_rows.empty()) {
        WriteGpuCsv(prefix + "_gpu.csv", history->gpu_rows);
    }

    // Print a compact long-frame attribution summary so the user/log reader can separate GPU,
    // CPU and present backpressure without re-parsing the CSV files.
    u64 slow20 = 0;
    u64 slow25 = 0;
    u64 slow33 = 0;
    f64 slow_emu_sum = 0.0;
    f64 slow_present_sum = 0.0;
    for (const auto& row : history->waits_ms) {
        const f64 interval = row[0];
        if (interval > 20.0) {
            ++slow20;
            slow_emu_sum += row[1];
            slow_present_sum += row[7];
            if (interval > 25.0) {
                ++slow25;
            }
            if (interval > 33.3) {
                ++slow33;
            }
        }
    }
    u64 gpu_rows_count = 0;
    u64 gpu_rp_gt16_7 = 0;
    u64 gpu_rp_gt20 = 0;
    f64 gpu_rp_sum = 0.0;
    f64 gpu_dt_sum = 0.0;
    u64 gpu_dt_count = 0;
    for (const auto& row : history->gpu_rows) {
        if (!std::isnan(row.renderpass_ms)) {
            ++gpu_rows_count;
            gpu_rp_sum += row.renderpass_ms;
            if (row.renderpass_ms > 16.7) {
                ++gpu_rp_gt16_7;
            }
            if (row.renderpass_ms > 20.0) {
                ++gpu_rp_gt20;
            }
        }
        if (!std::isnan(row.display_transfer_ms)) {
            ++gpu_dt_count;
            gpu_dt_sum += row.display_transfer_ms;
        }
    }
    if (!history->waits_ms.empty() || gpu_rows_count != 0) {
        LOG_INFO(Core,
                 "Frame diagnostics: frames={} >20ms={} >25ms={} >33ms={} "
                 "slow_emu_cpu_mean_ms={:.2f} slow_present_mean_ms={:.2f} gpu_rows={} "
                 "gpu_renderpass_mean_ms={:.2f} gpu_renderpass_gt16_7={} "
                 "gpu_renderpass_gt20={} gpu_display_mean_ms={:.2f}",
                 history->waits_ms.size(), slow20, slow25, slow33,
                 slow20 != 0 ? slow_emu_sum / static_cast<f64>(slow20) : 0.0,
                 slow20 != 0 ? slow_present_sum / static_cast<f64>(slow20) : 0.0,
                 gpu_rows_count,
                 gpu_rows_count != 0 ? gpu_rp_sum / static_cast<f64>(gpu_rows_count) : 0.0,
                 gpu_rp_gt16_7, gpu_rp_gt20,
                 gpu_dt_count != 0 ? gpu_dt_sum / static_cast<f64>(gpu_dt_count) : 0.0);
    }
}

void PerfStats::BeginSVCProcessing() {
    if (history) {
        history->svc_entries.fetch_add(1, std::memory_order_relaxed);
    }
    auto& sample = timing_sample;
    if (sample.svc_sample_countdown != 0) {
        --sample.svc_sample_countdown;
        sample.svc_active = false;
        return;
    }

    sample.svc_sample_countdown = SVC_SAMPLE_RATE - 1;
    sample.svc_active = true;
    sample.svc_start = Clock::now();
}

void PerfStats::EndSVCProcessing() {
    auto& sample = timing_sample;
    if (!sample.svc_active) {
        return;
    }

    sample.svc_active = false;
    accumulated_svc_time += (Clock::now() - sample.svc_start) * SVC_SAMPLE_RATE;
}

void PerfStats::BeginIPCProcessing() {
    if (history) {
        history->ipc_entries.fetch_add(1, std::memory_order_relaxed);
    }
    // IPC calls are nested inside SVC handling. Only time IPC when its enclosing SVC was sampled,
    // so the SVC-minus-IPC calculation keeps using a consistent sample.
    auto& sample = timing_sample;
    if (!sample.svc_active) {
        sample.ipc_active = false;
        return;
    }

    sample.ipc_active = true;
    sample.ipc_start = Clock::now();
}

void PerfStats::EndIPCProcessing() {
    auto& sample = timing_sample;
    if (!sample.ipc_active) {
        return;
    }

    sample.ipc_active = false;
    accumulated_ipc_time += (Clock::now() - sample.ipc_start) * SVC_SAMPLE_RATE;
}

void PerfStats::BeginGPUProcessing() {
    if (history) {
        history->gpu_entries.fetch_add(1, std::memory_order_relaxed);
    }
    // GPU command execution is nested inside HLE IPC; sample it with the same SVC/IPC pair so
    // time_hle_ipc = accumulated_ipc_time - accumulated_gpu_time stays consistent.
    auto& sample = timing_sample;
    if (!sample.ipc_active) {
        sample.gpu_active = false;
        return;
    }

    sample.gpu_active = true;
    sample.gpu_start = Clock::now();
}

void PerfStats::EndGPUProcessing() {
    auto& sample = timing_sample;
    if (!sample.gpu_active) {
        return;
    }

    sample.gpu_active = false;
    accumulated_gpu_time += (Clock::now() - sample.gpu_start) * SVC_SAMPLE_RATE;
}

void PerfStats::StartSwap() {
    start_swap_time = Clock::now();
}

void PerfStats::EndSwap() {
    const auto elapsed = Clock::now() - start_swap_time;
    accumulated_swap_time += elapsed;
    // Reuse the existing StartSwap/EndSwap measurement without changing what the old stats see.
    if (history && elapsed > Clock::duration::zero()) {
        history->swap_ns.fetch_add(
            static_cast<u64>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count()),
            std::memory_order_relaxed);
    }
}

void PerfStats::BeginSystemFrame() {
    std::scoped_lock lock{object_mutex};

    frame_begin = Clock::now();
}

void PerfStats::EndSystemFrame() {
    std::scoped_lock lock{object_mutex};

    auto frame_end = Clock::now();
    const auto frame_time = frame_end - frame_begin;
    if (history_frames >= IgnoreFrames && history_frames < MaxFrames) {
        const double work_ms = std::chrono::duration<double, std::milli>(frame_time).count();
        history_sum_ms += work_ms;
        if (history) {
            history->system_work_ms.push_back(work_ms);
        }
    }
    history_frames = std::min(history_frames + 1, MaxFrames);
    accumulated_frametime += frame_time;
    last_system_frame_time = frame_time;
    system_frames += 1;

    // TODO: Track previous frame times in a less stupid way. -OS
    previous_previous_frame_length = previous_frame_length;

    previous_frame_length = frame_end - previous_frame_end;
    previous_frame_end = frame_end;
}

void PerfStats::EndGameFrame() {
    std::scoped_lock lock{object_mutex};

    game_frames += 1;
    total_game_frames += 1;
    // Top-screen GSP submissions include time spent waiting between frames. They are
    // independent of VBlank frequency and are not Android display timestamps.
    if (history && total_game_frames <= MaxFrames) {
        const auto now = std::chrono::steady_clock::now();
        if (total_game_frames > IgnoreFrames) {
            const auto interval = now - history->last_game_frame;
            history->game_interval_ms.push_back(
                std::chrono::duration<double, std::milli>(interval).count());
            history->timeline_gsp.push_back(TimelineGspRow{
                SteadyMicrosSince(history->timeline_origin, history->last_game_frame),
                SteadyMicrosSince(history->timeline_origin, now)});
        }
        history->last_game_frame = now;
    }
    PerfStats::game_frames_updated = true;
}

void PerfStats::EnableJitRecording() noexcept {
    // Fast path for the hot Run/Step path: no history (frame recording off) or already enabled.
    if (!history || history->jit_enabled.load(std::memory_order_relaxed)) {
        return;
    }
    history->jit_enabled.store(true, std::memory_order_release);
}

bool PerfStats::IsJitRecording() const noexcept {
    return history && history->jit_enabled.load(std::memory_order_acquire);
}

void PerfStats::RecordJitBlock(u64 elapsed_ns) noexcept {
    // No locking, allocation, logging or timing here: called once per JIT-compiled block on the
    // emulation thread. Stop counting once the frame history is full so nothing already captured
    // is overwritten or lost.
    if (!history || !history->jit_enabled.load(std::memory_order_relaxed) ||
        history->waits_samples >= MaxFrames) {
        return;
    }
    ++history->jit_blocks;
    history->jit_total_ns += elapsed_ns;
    if (elapsed_ns > history->jit_max_ns) {
        history->jit_max_ns = elapsed_ns;
    }
}

void PerfStats::RecordVulkanFrame(const FrameWaitSample& waits, u64 frame_id) {
    std::scoped_lock lock{object_mutex};
    if (!history || history->waits_samples >= MaxFrames) {
        return;
    }
    const auto wall_now = std::chrono::steady_clock::now();
    const auto cpu_now = QueryThreadCpuTime();
    const auto thread = std::this_thread::get_id();

    // Take the per-interval totals on every sample, including the warmup ones, so the first
    // emitted row only covers its own interval. Never reset by GetAndResetStats.
    const u64 swap_ns_delta = history->swap_ns.exchange(0, std::memory_order_relaxed);
    const u64 svc_calls = history->svc_entries.exchange(0, std::memory_order_relaxed);
    const u64 ipc_calls = history->ipc_entries.exchange(0, std::memory_order_relaxed);
    const u64 gpu_calls = history->gpu_entries.exchange(0, std::memory_order_relaxed);
    // Drain the JIT block counters the same way (including warmup frames) even if recording is
    // still disabled, so the first emitted row only covers its own interval.
    const bool jit_recording = history->jit_enabled.load(std::memory_order_relaxed);
    const u64 jit_blocks = history->jit_blocks;
    const u64 jit_total_ns = history->jit_total_ns;
    const u64 jit_max_ns = history->jit_max_ns;
    history->jit_blocks = 0;
    history->jit_total_ns = 0;
    history->jit_max_ns = 0;

    if (history->waits_samples++ >= IgnoreFrames) {
        using Millis = std::chrono::duration<float, std::milli>;
        WaitRow row{};
        row[0] = Millis{wall_now - history->waits_wall}.count();
        // A thread switch invalidates only the CPU delta, not the completed wait totals.
        row[1] = std::numeric_limits<float>::quiet_NaN();
        if (thread == history->waits_thread && cpu_now && history->waits_cpu &&
            *cpu_now >= *history->waits_cpu) {
            row[1] = Millis{*cpu_now - *history->waits_cpu}.count();
        }
        for (std::size_t i = 0; i < waits.size(); ++i) {
            row[2 + i] = Millis{waits[i]}.count();
        }
        history->waits_ms.push_back(row);
        const u64 start_us = SteadyMicrosSince(history->timeline_origin, history->waits_wall);
        const u64 end_us = SteadyMicrosSince(history->timeline_origin, wall_now);
        // Swap nanoseconds -> microseconds; the cap only absorbs tiny ordering drift.
        const u64 interval_us = end_us >= start_us ? end_us - start_us : 0;
        const u64 swap_us = std::min(swap_ns_delta / 1000, interval_us);
        history->timeline_system.push_back(TimelineSystemRow{
            start_us, end_us, swap_us, svc_calls, ipc_calls, gpu_calls});
        if (jit_recording) {
            history->jit_rows.push_back(
                JitRow{start_us, end_us, jit_blocks, jit_total_ns, jit_max_ns});
        }
        const auto thermal = history->thermal_monitor.Sample();
        GpuRow gpu_row{};
        gpu_row.frame_id = frame_id;
        gpu_row.start_us = start_us;
        gpu_row.end_us = end_us;
        gpu_row.renderpass_ms = std::numeric_limits<f64>::quiet_NaN();
        gpu_row.display_transfer_ms = std::numeric_limits<f64>::quiet_NaN();
        gpu_row.texture_transfer_ms = std::numeric_limits<f64>::quiet_NaN();
        gpu_row.present_copy_ms = std::numeric_limits<f64>::quiet_NaN();
        gpu_row.battery_temp_c = thermal.battery_temp_c;
        gpu_row.thermal_headroom = thermal.thermal_headroom;
        gpu_row.thermal_status = thermal.thermal_status;
        gpu_row.gpu_freq_mhz = thermal.gpu_freq_mhz;
        gpu_row.gpu_load_pct = thermal.gpu_load_pct;
        history->gpu_row_indices[frame_id] = history->gpu_rows.size();
        history->gpu_rows.push_back(gpu_row);
    }
    history->waits_wall = wall_now;
    history->waits_cpu = cpu_now;
    history->waits_thread = thread;
}

void PerfStats::RecordGpuFrame(u64 frame_id, const GpuFrameSample& sample) {
    std::scoped_lock lock{object_mutex};
    if (!history) {
        return;
    }
    const auto it = history->gpu_row_indices.find(frame_id);
    if (it == history->gpu_row_indices.end() || it->second >= history->gpu_rows.size()) {
        return;
    }
    GpuRow& row = history->gpu_rows[it->second];
    constexpr f64 ns_to_ms = 1.0 / 1'000'000.0;
    row.renderpass_ms = sample.renderpass_ns * ns_to_ms;
    row.display_transfer_ms = sample.display_transfer_ns * ns_to_ms;
    row.texture_transfer_ms = sample.texture_transfer_ns * ns_to_ms;
    row.present_copy_ms = sample.present_copy_ns * ns_to_ms;
    row.scopes = sample.scopes;
}

double PerfStats::GetMeanFrametime() const {
    std::scoped_lock lock{object_mutex};

    if (history_frames <= IgnoreFrames) {
        return 0;
    }
    return history_sum_ms / static_cast<double>(history_frames - IgnoreFrames);
}

PerfStats::Clock::duration PerfStats::GetLastSystemFrameTime() const {
    std::scoped_lock lock{object_mutex};
    return last_system_frame_time;
}

u64 PerfStats::GetGameFrameCount() const {
    std::scoped_lock lock{object_mutex};
    return total_game_frames;
}

PerfStats::Results PerfStats::GetAndResetStats(microseconds current_system_time_us) {
    std::scoped_lock lock{object_mutex};

    const auto now = Clock::now();
    // Walltime elapsed since stats were reset
    const auto interval = duration_cast<DoubleSecs>(now - reset_point).count();

    const auto system_us_per_second = (current_system_time_us - reset_point_system_us) / interval;

    last_stats.system_fps = static_cast<double>(system_frames) / interval;
    last_stats.game_fps = static_cast<double>(game_frames) / interval;
    last_stats.time_vblank_interval =
        system_frames ? (duration_cast<DoubleSecs>(accumulated_frametime).count() /
                         static_cast<double>(system_frames))
                      : 0;
    last_stats.time_hle_svc =
        system_frames
            ? (duration_cast<DoubleSecs>(accumulated_svc_time - accumulated_ipc_time).count() /
               static_cast<double>(system_frames))
            : 0;
    last_stats.time_hle_ipc =
        system_frames
            ? (duration_cast<DoubleSecs>(accumulated_ipc_time - accumulated_gpu_time).count() /
               static_cast<double>(system_frames))
            : 0;
    last_stats.time_gpu = system_frames ? (duration_cast<DoubleSecs>(accumulated_gpu_time).count() /
                                           static_cast<double>(system_frames))
                                        : 0;
    last_stats.time_swap = system_frames
                               ? (duration_cast<DoubleSecs>(accumulated_swap_time).count() /
                                  static_cast<double>(system_frames))
                               : 0;

    last_stats.time_remaining =
        system_frames ? (duration_cast<DoubleSecs>((accumulated_frametime - accumulated_svc_time) -
                                                   accumulated_swap_time)
                             .count() /
                         static_cast<double>(system_frames))
                      : 0;
    last_stats.emulation_speed = system_us_per_second.count() / 1'000'000.0;
    last_stats.artic_transmitted = static_cast<double>(artic_transmitted) / interval;
    last_stats.artic_events.raw = artic_events.raw | prev_artic_event.raw;

    // Reset counters
    reset_point = now;
    reset_point_system_us = current_system_time_us;
    accumulated_frametime = Clock::duration::zero();
    system_frames = 0;
    accumulated_svc_time = Clock::duration::zero();
    accumulated_ipc_time = Clock::duration::zero();
    accumulated_gpu_time = Clock::duration::zero();
    accumulated_swap_time = Clock::duration::zero();
    game_frames = 0;
    artic_transmitted = 0;
    prev_artic_event.raw &= artic_events.raw;

    return last_stats;
}

PerfStats::Results PerfStats::GetLastStats() {
    std::scoped_lock lock{object_mutex};

    return last_stats;
}

double PerfStats::GetLastFrameTimeScale() const {
    std::scoped_lock lock{object_mutex};

    return duration_cast<DoubleSecs>(previous_frame_length).count() / FRAME_LENGTH;
}

double PerfStats::GetStableFrameTimeScale() const {
    std::scoped_lock lock{object_mutex};

    const double stable_previous_frame_length =
        (duration_cast<DoubleSecs>(previous_frame_length).count() +
         duration_cast<DoubleSecs>(previous_previous_frame_length).count()) /
        2;
    return stable_previous_frame_length / FRAME_LENGTH;
}

void FrameLimiter::WaitForFrameAdvance() {
    waiting_for_frame_advance = true;
    if (pause_callback) {
        pause_callback(true);
    }
    if (wait_callback) {
        // Let the callback wait in short steps, checking for the frame advance in between
        constexpr auto check_interval = std::chrono::milliseconds(2);
        while (!frame_advance_event.IsSet()) {
            wait_callback(std::chrono::steady_clock::now() + check_interval);
        }
    }
    frame_advance_event.Wait();
    frame_advance_event.Reset();
    waiting_for_frame_advance = false;
    if (pause_callback) {
        pause_callback(false);
    }
}

bool FrameLimiter::IsWaitingForFrameAdvance() const {
    return waiting_for_frame_advance;
}

void FrameLimiter::SetWaitCallback(WaitCallback callback) {
    wait_callback = std::move(callback);
}

void FrameLimiter::SetPauseCallback(PauseCallback callback) {
    pause_callback = std::move(callback);
}

void FrameLimiter::WaitOnce() {
    if (frame_advancing_enabled) {
        // Frame advancing is enabled: wait on event instead of doing framelimiting
        WaitForFrameAdvance();
    }
}

void FrameLimiter::DoFrameLimiting(microseconds current_system_time_us) {
    if (frame_advancing_enabled) {
        // Frame advancing is enabled: wait on event instead of doing framelimiting
        WaitForFrameAdvance();
        return;
    }

    auto now = Clock::now();
    double sleep_scale = Settings::GetFrameLimit() / 100.0;

    if (Settings::GetFrameLimit() == 0) {
        return;
    }

    // Max lag caused by slow frames. Shouldn't be more than the length of a frame at the current
    // speed percent or it will clamp too much and prevent this from properly limiting to that
    // percent. High values means it'll take longer after a slow frame to recover and start limiting
    const microseconds max_lag_time_us = duration_cast<microseconds>(
        std::chrono::duration<double, std::chrono::microseconds::period>(25ms / sleep_scale));
    frame_limiting_delta_err += duration_cast<microseconds>(
        std::chrono::duration<double, std::chrono::microseconds::period>(
            (current_system_time_us - previous_system_time_us) / sleep_scale));
    frame_limiting_delta_err -= duration_cast<microseconds>(now - previous_walltime);
    frame_limiting_delta_err =
        std::clamp(frame_limiting_delta_err, -max_lag_time_us, max_lag_time_us);

    if (frame_limiting_delta_err > microseconds::zero()) {
        if (wait_callback) {
            wait_callback(std::chrono::steady_clock::now() + frame_limiting_delta_err);
        } else {
            std::this_thread::sleep_for(frame_limiting_delta_err);
        }
        auto now_after_sleep = Clock::now();
        frame_limiting_delta_err -= duration_cast<microseconds>(now_after_sleep - now);
        now = now_after_sleep;
    }

    previous_system_time_us = current_system_time_us;
    previous_walltime = now;
}

bool FrameLimiter::IsFrameAdvancing() const {
    return frame_advancing_enabled;
}

void FrameLimiter::SetFrameAdvancing(bool value) {
    const bool was_enabled = frame_advancing_enabled.exchange(value);
    if (was_enabled && !value) {
        // Set the event to let emulation continue
        frame_advance_event.Set();
    }
}

void FrameLimiter::AdvanceFrame() {
    frame_advance_event.Set();
}

} // namespace Core
