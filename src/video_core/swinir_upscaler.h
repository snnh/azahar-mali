// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#pragma once

#include <atomic>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "common/common_types.h"

namespace VideoCore {

#ifdef ANDROID
struct NcnnState;
#endif

struct SwinIROutput {
    u32 tag = 0;
    u32 width = 0;
    u32 height = 0;
    std::shared_ptr<const std::vector<u8>> rgba;
    u64 sequence = 0;
};

/// Runs the bundled full-frame SwinIR-S x2 Transformer model through NCNN's
/// Vulkan backend. All model loading and inference runs on a worker thread so
/// a slow GPU backend can never block the emulation or UI threads. The
/// renderer submits the latest frame only when the worker is idle and keeps
/// displaying the previous AI output (or linear output) otherwise.
class SwinIRUpscaler {
public:
    static SwinIRUpscaler& Instance();

    /// Returns true if the model has not been requested yet. Failed loads are
    /// not retried automatically until Unload() is called.
    bool NeedsModel() const;

    /// Queues the NCNN param and bin bytes for loading on the worker thread.
    /// Takes ownership of both buffers.
    void RequestModel(std::vector<u8>&& param_data, std::vector<u8>&& bin_data);

    /// Stops using the model and clears pending work. Releases NCNN resources
    /// asynchronously on the worker thread.
    void Unload();

    bool IsReady() const {
        return ready_.load(std::memory_order_acquire);
    }

    /// True while the worker is loading a model or running inference.
    bool IsBusy() const {
        return busy_.load(std::memory_order_acquire);
    }

    /// Replaces the pending frame with the supplied RGBA image, taking
    /// ownership of the buffer. Only the latest submitted frame is kept, and
    /// only one inference runs at a time. The tag is returned with the
    /// matching output.
    void SubmitFrame(u32 tag, std::vector<u8>&& rgba, u32 width, u32 height);

    /// Takes a newly completed output, if any. The caller keeps the previous
    /// output otherwise.
    bool TakeOutput(SwinIROutput& output);

    SwinIRUpscaler(const SwinIRUpscaler&) = delete;
    SwinIRUpscaler& operator=(const SwinIRUpscaler&) = delete;

private:
    SwinIRUpscaler() = default;
    ~SwinIRUpscaler();

    std::atomic<bool> ready_{false};
    std::atomic<bool> busy_{false};

#ifdef ANDROID
    struct Frame {
        u32 tag = 0;
        u32 width = 0;
        u32 height = 0;
        std::vector<u8> rgba;
    };

    void StartWorkerLocked();
    void WorkerMain();
    void ResetInternal();
    bool LoadModelInternal(std::vector<u8>&& param_data, std::vector<u8>&& bin_data);
    bool UpscaleInternal(const u8* rgba, u32 width, u32 height, std::vector<u8>& output,
                         u32& out_width, u32& out_height);
    void BuildMask();

    mutable std::mutex mutex_;
    std::condition_variable cv_;
    std::thread worker_;
    bool worker_started_ = false;
    bool stop_ = false;
    bool unload_requested_ = false;
    bool model_requested_ = false;

    bool has_pending_model_ = false;
    std::vector<u8> pending_param_data_;
    std::vector<u8> pending_bin_data_;

    std::unique_ptr<Frame> pending_frame_;
    bool has_pending_frame_ = false;

    SwinIROutput latest_output_;
    bool has_new_output_ = false;
    u64 output_sequence_ = 0;
    u64 generation_ = 0;

    std::unique_ptr<NcnnState> ncnn_state_;
    std::vector<std::shared_ptr<std::vector<u8>>> output_pool_;
    u64 call_count_ = 0;
    u64 total_us_ = 0;
#endif
};

} // namespace VideoCore
