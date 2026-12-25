// Copyright 2023-2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#include <mutex>
#include <numeric>
#include <utility>
#include "common/aarch64/cpu_topology.h"
#include "common/logging/log.h"
#include "common/microprofile.h"
#include "common/settings.h"
#include "common/thread.h"
#include "video_core/renderer_vulkan/vk_instance.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#ifdef HAVE_LIBRETRO
#include "citra_libretro/libretro_vk.h"
#endif

MICROPROFILE_DEFINE(Vulkan_WaitForWorker, "Vulkan", "Wait for worker", MP_RGB(255, 192, 192));
MICROPROFILE_DEFINE(Vulkan_Submit, "Vulkan", "Submit Exectution", MP_RGB(255, 192, 255));

namespace Vulkan {

namespace {

std::unique_ptr<MasterSemaphore> MakeMasterSemaphore(const Instance& instance) {
#ifdef HAVE_LIBRETRO
    return CreateLibRetroMasterSemaphore(instance);
#else
    if (instance.IsTimelineSemaphoreSupported()) {
        return std::make_unique<MasterSemaphoreTimeline>(instance);
    } else {
        return std::make_unique<MasterSemaphoreFence>(instance);
    }
#endif
}

} // Anonymous namespace

void Scheduler::CommandChunk::ExecuteAll(vk::CommandBuffer cmdbuf) {
    auto command = first;
    while (command != nullptr) {
        auto next = command->GetNext();
        command->Execute(cmdbuf);
        command->~Command();
        command = next;
    }
    submit = false;
    command_offset = 0;
    first = nullptr;
    last = nullptr;
}

Scheduler::Scheduler(const Instance& instance_)
    : instance{instance_}, master_semaphore{MakeMasterSemaphore(instance_)},
      command_pool{instance_, master_semaphore.get()}, use_worker_thread{true} {
    if (Settings::values.record_frame_times) {
        frame_waits = std::make_unique<Core::FrameWaitCounters>();
    }
    if (Settings::values.record_frame_times && instance.IsGpuTimestampSupported()) {
        try {
            const vk::QueryPoolCreateInfo query_info = {
                .queryType = vk::QueryType::eTimestamp,
                .queryCount = kGpuTimestampSlots * 2,
            };
            gpu_query_pool = instance.GetDevice().createQueryPool(query_info);
            gpu_free_slots.resize(kGpuTimestampSlots);
            std::iota(gpu_free_slots.begin(), gpu_free_slots.end(), 0u);
            gpu_timing_enabled = true;
            LOG_INFO(Render_Vulkan,
                     "GPU timestamp diagnostics: enabled queries={} valid_bits={} period_ns={:.1f}",
                     kGpuTimestampSlots * 2, instance.GetGpuTimestampValidBits(),
                     instance.GetGpuTimestampPeriod());
        } catch (const vk::SystemError& err) {
            gpu_timing_enabled = false;
            LOG_WARNING(Render_Vulkan, "GPU timestamp diagnostics disabled: {}", err.what());
        }
    } else {
        LOG_INFO(Render_Vulkan,
                 "GPU timestamp diagnostics: disabled record_frame_times={} supported={}",
                 static_cast<bool>(Settings::values.record_frame_times),
                 instance.IsGpuTimestampSupported());
    }
    AllocateWorkerCommandBuffers();
    if (use_worker_thread) {
        AcquireNewChunk();
        worker_thread = std::jthread(
            [this, use_arm_worker_policy = instance.UseArmWorkerPolicy()](std::stop_token token) {
                if (use_arm_worker_policy) {
                    Common::ApplyArmPerformanceAffinity("VulkanWorker");
                }
                WorkerThread(token);
            });
    }
}

Scheduler::~Scheduler() {
    if (worker_thread.joinable()) {
        worker_thread.request_stop();
        worker_thread.join();
    }
    if (gpu_dropped_scopes != 0) {
        LOG_WARNING(Render_Vulkan, "GPU timestamp diagnostics: dropped scopes={}",
                    gpu_dropped_scopes);
    }
    if (gpu_query_pool) {
        instance.GetDevice().destroyQueryPool(gpu_query_pool);
        gpu_query_pool = nullptr;
    }
}

void Scheduler::Flush(vk::Semaphore signal, vk::Semaphore wait) {
    // When flushing, we only send data to the worker thread; no waiting is necessary.
    SubmitExecution(signal, wait);
}

void Scheduler::Finish(vk::Semaphore signal, vk::Semaphore wait) {
    // When finishing, we need to wait for the submission to have executed on the device.
    const u64 presubmit_tick = CurrentTick();
    SubmitExecution(signal, wait);
    Wait(presubmit_tick);
}

void Scheduler::WaitWorker() {
    if (!use_worker_thread) {
        return;
    }

    MICROPROFILE_SCOPE(Vulkan_WaitForWorker);
    DispatchWork();

    const Core::ScopedFrameWait worker_wait{GetFrameWaits(), Core::FrameWait::Worker};

    // Ensure the queue is drained.
    {
        std::unique_lock ql{queue_mutex};
        event_cv.wait(ql, [this] { return work_queue.empty(); });
    }

    // Now wait for execution to finish.
    // This needs to be done in the same order as WorkerThread.
    std::scoped_lock el{execution_mutex};
}

void Scheduler::Wait(u64 tick) {
    if (tick >= master_semaphore->CurrentTick()) {
        // Make sure we are not waiting for the current tick without signalling
        Flush();
    }
    Core::FrameWaitCounters* const waits = GetFrameWaits();
    const Core::ScopedFrameWait tick_wait{waits && !IsFree(tick) ? waits : nullptr,
                                          Core::FrameWait::Tick};
    master_semaphore->Wait(tick);
}

void Scheduler::DispatchWork() {
    if (!use_worker_thread || chunk->Empty()) {
        return;
    }

    on_dispatch();

    {
        std::scoped_lock ql{queue_mutex};
        work_queue.push(std::move(chunk));
    }

    event_cv.notify_all();
    AcquireNewChunk();
}

void Scheduler::WorkerThread(std::stop_token stop_token) {
    Common::SetCurrentThreadName("VulkanWorker");

    const auto TryPopQueue{[this](auto& work) -> bool {
        if (work_queue.empty()) {
            return false;
        }

        work = std::move(work_queue.front());
        work_queue.pop();
        event_cv.notify_all();
        return true;
    }};

    while (!stop_token.stop_requested()) {
        std::unique_ptr<CommandChunk> work;

        {
            std::unique_lock lk{queue_mutex};

            // Wait for work.
            Common::CondvarWait(event_cv, lk, stop_token, [&] { return TryPopQueue(work); });

            // If we've been asked to stop, we're done.
            if (stop_token.stop_requested()) {
                return;
            }

            // Exchange lock ownership so that we take the execution lock before
            // the queue lock goes out of scope. This allows us to force execution
            // to complete in the next step.
            std::exchange(lk, std::unique_lock{execution_mutex});

            // Perform the work, tracking whether the chunk was a submission
            // before executing.
            const bool has_submit = work->HasSubmit();
            work->ExecuteAll(current_cmdbuf);

            // If the chunk was a submission, reallocate the command buffer.
            if (has_submit) {
                AllocateWorkerCommandBuffers();
            }
        }

        {
            std::scoped_lock rl{reserve_mutex};

            // Recycle the chunk back to the reserve.
            chunk_reserve.emplace_back(std::move(work));
        }
    }
}

void Scheduler::AllocateWorkerCommandBuffers() {
    const vk::CommandBufferBeginInfo begin_info = {
        .flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit,
    };

    current_cmdbuf = command_pool.Commit();
    current_cmdbuf.begin(begin_info);
}

void Scheduler::SubmitExecution(vk::Semaphore signal_semaphore, vk::Semaphore wait_semaphore) {
    state = StateFlags::AllDirty;
    const u64 signal_value = master_semaphore->NextTick();

    in_submit = true;
    on_submit();
    in_submit = false;

    Record([signal_semaphore, wait_semaphore, signal_value, this](vk::CommandBuffer cmdbuf) {
        MICROPROFILE_SCOPE(Vulkan_Submit);
        std::scoped_lock lock{submit_mutex};
        master_semaphore->SubmitWork(cmdbuf, wait_semaphore, signal_semaphore, signal_value);
    });

    master_semaphore->Refresh();

    if (!use_worker_thread) {
        AllocateWorkerCommandBuffers();
    } else {
        chunk->MarkSubmit();
        DispatchWork();
    }
}

void Scheduler::AcquireNewChunk() {
    std::scoped_lock lock{reserve_mutex};
    if (chunk_reserve.empty()) {
        chunk = std::make_unique<CommandChunk>();
        return;
    }

    chunk = std::move(chunk_reserve.back());
    chunk_reserve.pop_back();
}

Core::GpuTimestampToken Scheduler::AllocateGpuScope(Core::GpuStage stage) {
    if (!gpu_timing_enabled || !gpu_query_pool) {
        return {};
    }
    std::scoped_lock lock{gpu_mutex};
    if (gpu_free_slots.empty()) {
        ++gpu_dropped_scopes;
        return {};
    }
    const u32 slot = gpu_free_slots.back();
    gpu_free_slots.pop_back();
    auto& info = gpu_slots[slot];
    info.stage = stage;
    info.frame_id = gpu_frame_id.load(std::memory_order_relaxed);
    info.ended = false;
    info.allocated = true;
    if (++info.generation == 0) {
        info.generation = 1;
    }
    auto& frame = gpu_frames[info.frame_id];
    ++frame.in_flight;
    return Core::GpuTimestampToken{slot, info.generation};
}

bool Scheduler::MarkGpuScopeEnded(Core::GpuTimestampToken token) {
    std::scoped_lock lock{gpu_mutex};
    if (token.slot >= gpu_slots.size()) {
        return false;
    }
    auto& info = gpu_slots[token.slot];
    if (!info.allocated || info.ended || info.generation != token.generation) {
        return false;
    }
    info.ended = true;
    return true;
}

Core::GpuTimestampToken Scheduler::BeginGpuScope(Core::GpuStage stage) {
    const auto token = AllocateGpuScope(stage);
    if (!token.Valid()) {
        return token;
    }
    const vk::QueryPool pool = gpu_query_pool;
    const u32 begin_query = token.slot * 2;
    Record([pool, begin_query](vk::CommandBuffer cmdbuf) {
        cmdbuf.resetQueryPool(pool, begin_query, 2);
        cmdbuf.writeTimestamp(vk::PipelineStageFlagBits::eBottomOfPipe, pool, begin_query);
    });
    return token;
}

void Scheduler::EndGpuScope(Core::GpuTimestampToken token) {
    if (!token.Valid() || !MarkGpuScopeEnded(token)) {
        return;
    }
    const vk::QueryPool pool = gpu_query_pool;
    const u32 end_query = token.slot * 2 + 1;
    Record([pool, end_query](vk::CommandBuffer cmdbuf) {
        cmdbuf.writeTimestamp(vk::PipelineStageFlagBits::eBottomOfPipe, pool, end_query);
    });
}

void Scheduler::RecordGpuScopeBegin(vk::CommandBuffer cmdbuf, Core::GpuTimestampToken token) const {
    if (!token.Valid() || !gpu_query_pool) {
        return;
    }
    const u32 begin_query = token.slot * 2;
    cmdbuf.resetQueryPool(gpu_query_pool, begin_query, 2);
    cmdbuf.writeTimestamp(vk::PipelineStageFlagBits::eBottomOfPipe, gpu_query_pool, begin_query);
}

void Scheduler::RecordGpuScopeEnd(vk::CommandBuffer cmdbuf, Core::GpuTimestampToken token) {
    if (!token.Valid() || !MarkGpuScopeEnded(token)) {
        return;
    }
    cmdbuf.writeTimestamp(vk::PipelineStageFlagBits::eBottomOfPipe, gpu_query_pool,
                          token.slot * 2 + 1);
}

void Scheduler::MarkGpuFrameComplete(u64 frame_id) {
    if (!gpu_timing_enabled) {
        return;
    }
    std::scoped_lock lock{gpu_mutex};
    gpu_frames[frame_id].complete = true;
}

void Scheduler::CollectGpuFrames(std::vector<std::pair<u64, Core::GpuFrameSample>>& out) {
    out.clear();
    if (!gpu_timing_enabled || !gpu_query_pool) {
        return;
    }

    std::scoped_lock lock{gpu_mutex};
    const vk::Device device = instance.GetDevice();
    const f64 period_ns = instance.GetGpuTimestampPeriod();
    for (u32 slot = 0; slot < gpu_slots.size(); ++slot) {
        auto& info = gpu_slots[slot];
        if (!info.allocated || !info.ended) {
            continue;
        }
        std::array<u64, 4> results{};
        const u32 begin_query = slot * 2;
        const vk::Result result = device.getQueryPoolResults(
            gpu_query_pool, begin_query, 2, sizeof(results), results.data(),
            sizeof(u64) * 2,
            vk::QueryResultFlagBits::e64 | vk::QueryResultFlagBits::eWithAvailability);
        if (result == vk::Result::eNotReady) {
            if (results[1] == 0 || results[3] == 0) {
                continue;
            }
        } else if (result != vk::Result::eSuccess) {
            continue;
        }
        const u64 begin = results[0];
        const u64 end = results[2];
        const u64 elapsed_ns = end >= begin
                                   ? Core::GpuTimestampTicksToNanoseconds(end - begin, period_ns)
                                   : 0;
        const auto frame_it = gpu_frames.find(info.frame_id);
        if (frame_it != gpu_frames.end()) {
            Core::AddGpuStageDuration(frame_it->second.sample, info.stage, elapsed_ns);
            if (frame_it->second.in_flight != 0) {
                --frame_it->second.in_flight;
            }
        }
        info.allocated = false;
        info.ended = false;
        gpu_free_slots.push_back(slot);
    }

    for (auto it = gpu_frames.begin(); it != gpu_frames.end();) {
        if (it->second.complete && it->second.in_flight == 0) {
            out.emplace_back(it->first, it->second.sample);
            it = gpu_frames.erase(it);
        } else {
            ++it;
        }
    }
}

} // namespace Vulkan
