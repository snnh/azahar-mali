// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#include "video_core/swinir_upscaler.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <mutex>
#include <string>

#include "common/logging/log.h"

#ifdef ANDROID
#include <cstring>

#include <ncnn/datareader.h>
#include <ncnn/gpu.h>
#include <ncnn/mat.h>
#include <ncnn/net.h>
#include <ncnn/option.h>
#endif

namespace VideoCore {

#ifdef ANDROID
struct NcnnState {
    ncnn::Net net;
    std::vector<u8> model_param;
    std::vector<u8> model_bin;
    std::vector<float> mask_data;
    std::vector<float> input_planes;
};
#endif

namespace {

constexpr u32 INPUT_WIDTH = 240;
constexpr u32 INPUT_HEIGHT = 400;
constexpr u32 SCALE = 2;
constexpr u32 WINDOW_SIZE = 8;
constexpr u32 SHIFT_SIZE = 4;
constexpr u32 MASK_GROUPS = (INPUT_HEIGHT / WINDOW_SIZE) * (INPUT_WIDTH / WINDOW_SIZE);
constexpr u32 MASK_TOKENS = WINDOW_SIZE * WINDOW_SIZE;

#ifdef ANDROID
struct GpuState {
    bool available = false;
    int index = 0;
    std::string name;
    bool fp16_storage = false;
    bool fp16_packed = false;
};

const GpuState& GetGpuState() {
    static const GpuState state = [] {
        GpuState result;
        ncnn::create_gpu_instance();
        const int count = ncnn::get_gpu_count();
        if (count <= 0) {
            LOG_WARNING(Render_Vulkan, "NCNN: no Vulkan GPU available");
            return result;
        }
        result.index = ncnn::get_default_gpu_index();
        const ncnn::GpuInfo& info = ncnn::get_gpu_info(result.index);
        result.name = info.device_name() ? info.device_name() : "unknown";
        result.fp16_storage = info.support_fp16_storage();
        result.fp16_packed = info.support_fp16_packed();
        result.available = true;
        LOG_INFO(Render_Vulkan, "NCNN Vulkan GPU {}: {} (fp16 storage={}, packed={})", result.index,
                 result.name, result.fp16_storage, result.fp16_packed);
        return result;
    }();
    return state;
}
#endif

} // namespace

SwinIRUpscaler& SwinIRUpscaler::Instance() {
    static SwinIRUpscaler instance;
    return instance;
}

SwinIRUpscaler::~SwinIRUpscaler() {
#ifdef ANDROID
    {
        std::lock_guard lock(mutex_);
        stop_ = true;
        cv_.notify_all();
    }
    if (worker_.joinable()) {
        worker_.join();
    }
#endif
}

bool SwinIRUpscaler::NeedsModel() const {
#ifdef ANDROID
    std::lock_guard lock(mutex_);
    return !model_requested_;
#else
    return false;
#endif
}

void SwinIRUpscaler::RequestModel(std::vector<u8>&& param_data, std::vector<u8>&& bin_data) {
#ifdef ANDROID
    if (param_data.empty() || bin_data.empty()) {
        LOG_ERROR(Render_Vulkan, "SwinIR NCNN model data is empty");
        return;
    }

    std::lock_guard lock(mutex_);
    StartWorkerLocked();
    model_requested_ = true;
    pending_param_data_ = std::move(param_data);
    pending_bin_data_ = std::move(bin_data);
    has_pending_model_ = true;
    unload_requested_ = false;
    pending_frame_.reset();
    has_pending_frame_ = false;
    latest_output_.rgba.reset();
    has_new_output_ = false;
    ++generation_;
    ready_.store(false, std::memory_order_release);
    busy_.store(true, std::memory_order_release);
    cv_.notify_all();
#else
    (void)param_data;
    (void)bin_data;
#endif
}

void SwinIRUpscaler::Unload() {
#ifdef ANDROID
    std::lock_guard lock(mutex_);
    model_requested_ = false;
    has_pending_model_ = false;
    pending_param_data_.clear();
    pending_bin_data_.clear();
    pending_param_data_.shrink_to_fit();
    pending_bin_data_.shrink_to_fit();
    pending_frame_.reset();
    has_pending_frame_ = false;
    latest_output_.rgba.reset();
    has_new_output_ = false;
    ++generation_;
    ready_.store(false, std::memory_order_release);
    if (worker_started_) {
        unload_requested_ = true;
        cv_.notify_all();
    } else {
        busy_.store(false, std::memory_order_release);
    }
#endif
}

void SwinIRUpscaler::SubmitFrame(u32 tag, std::vector<u8>&& rgba, u32 width, u32 height) {
#ifdef ANDROID
    if (width != INPUT_WIDTH || (height != 320 && height != INPUT_HEIGHT) ||
        rgba.size() != static_cast<std::size_t>(width) * height * 4) {
        return;
    }
    std::lock_guard lock(mutex_);
    if (!ready_.load(std::memory_order_acquire) || !worker_started_) {
        return;
    }
    auto frame = std::make_unique<Frame>();
    frame->tag = tag;
    frame->width = width;
    frame->height = height;
    frame->rgba = std::move(rgba);
    pending_frame_ = std::move(frame);
    has_pending_frame_ = true;
    busy_.store(true, std::memory_order_release);
    cv_.notify_all();
#else
    (void)tag;
    (void)rgba;
    (void)width;
    (void)height;
#endif
}

bool SwinIRUpscaler::TakeOutput(SwinIROutput& output) {
#ifdef ANDROID
    std::lock_guard lock(mutex_);
    if (!has_new_output_ || !latest_output_.rgba) {
        return false;
    }
    output = latest_output_;
    has_new_output_ = false;
    return true;
#else
    (void)output;
    return false;
#endif
}

#ifdef ANDROID
void SwinIRUpscaler::StartWorkerLocked() {
    if (worker_started_) {
        return;
    }
    worker_started_ = true;
    worker_ = std::thread([this] { WorkerMain(); });
}

void SwinIRUpscaler::WorkerMain() {
    std::vector<u8> param_data;
    std::vector<u8> bin_data;
    std::unique_ptr<Frame> frame;
    bool do_load = false;
    bool do_unload = false;

    for (;;) {
        param_data.clear();
        bin_data.clear();
        frame.reset();
        do_load = false;
        do_unload = false;
        u64 task_generation = 0;

        {
            std::unique_lock lock(mutex_);
            cv_.wait(lock, [this] {
                return stop_ || unload_requested_ || has_pending_model_ || has_pending_frame_;
            });
            if (stop_) {
                break;
            }
            if (unload_requested_) {
                unload_requested_ = false;
                has_pending_model_ = false;
                pending_param_data_.clear();
                pending_bin_data_.clear();
                pending_param_data_.shrink_to_fit();
                pending_bin_data_.shrink_to_fit();
                pending_frame_.reset();
                has_pending_frame_ = false;
                latest_output_.rgba.reset();
                has_new_output_ = false;
                do_unload = true;
            } else if (has_pending_model_) {
                param_data = std::move(pending_param_data_);
                bin_data = std::move(pending_bin_data_);
                pending_param_data_.clear();
                pending_bin_data_.clear();
                has_pending_model_ = false;
                task_generation = generation_;
                do_load = true;
            } else if (has_pending_frame_) {
                frame = std::move(pending_frame_);
                has_pending_frame_ = false;
                task_generation = generation_;
            }
        }

        if (do_unload) {
            ResetInternal();
            busy_.store(false, std::memory_order_release);
            continue;
        }

        if (do_load) {
            LOG_INFO(Render_Vulkan, "SwinIR NCNN worker loading model: param={} bytes, bin={} bytes",
                     param_data.size(), bin_data.size());
            const bool ok = LoadModelInternal(std::move(param_data), std::move(bin_data));
            {
                std::lock_guard lock(mutex_);
                if (generation_ == task_generation && !unload_requested_) {
                    ready_.store(ok, std::memory_order_release);
                }
            }
            if (!ok) {
                LOG_WARNING(Render_Vulkan,
                            "SwinIR disabled: NCNN/Vulkan model load failed");
            }
        } else if (frame) {
            std::shared_ptr<std::vector<u8>> output;
            for (auto& candidate : output_pool_) {
                if (candidate.use_count() == 1) {
                    output = candidate;
                    break;
                }
            }
            if (!output) {
                output = std::make_shared<std::vector<u8>>();
                if (output_pool_.size() < 4) {
                    output_pool_.push_back(output);
                }
            }
            u32 out_width = 0;
            u32 out_height = 0;
            const bool ok = ready_.load(std::memory_order_acquire) &&
                            UpscaleInternal(frame->rgba.data(), frame->width, frame->height, *output,
                                            out_width, out_height);
            if (ok) {
                std::lock_guard lock(mutex_);
                if (generation_ == task_generation && !unload_requested_) {
                    latest_output_.tag = frame->tag;
                    latest_output_.width = out_width;
                    latest_output_.height = out_height;
                    latest_output_.rgba = output;
                    latest_output_.sequence = ++output_sequence_;
                    has_new_output_ = true;
                }
            } else if (ready_.load(std::memory_order_acquire)) {
                LOG_WARNING(Render_Vulkan,
                            "SwinIR disabled after NCNN inference failure");
                ready_.store(false, std::memory_order_release);
            }
        }

        {
            std::lock_guard lock(mutex_);
            const bool more = !stop_ && !unload_requested_ &&
                              (has_pending_model_ || has_pending_frame_);
            busy_.store(more, std::memory_order_release);
        }
    }

    ResetInternal();
}

void SwinIRUpscaler::ResetInternal() {
    if (ncnn_state_) {
        ncnn_state_->net.clear();
        ncnn_state_->model_param.clear();
        ncnn_state_->model_bin.clear();
        ncnn_state_->model_param.shrink_to_fit();
        ncnn_state_->model_bin.shrink_to_fit();
        ncnn_state_->mask_data.clear();
        ncnn_state_->mask_data.shrink_to_fit();
    }
    output_pool_.clear();
    call_count_ = 0;
    total_us_ = 0;
    ready_.store(false, std::memory_order_release);
}

void SwinIRUpscaler::BuildMask() {
    constexpr u32 groups_y = INPUT_HEIGHT / WINDOW_SIZE;
    constexpr u32 groups_x = INPUT_WIDTH / WINDOW_SIZE;
    ncnn_state_->mask_data.assign(static_cast<std::size_t>(MASK_GROUPS) * MASK_TOKENS * MASK_TOKENS, 0.0f);
    std::array<int, MASK_TOKENS> ids{};
    for (u32 gy = 0; gy < groups_y; ++gy) {
        for (u32 gx = 0; gx < groups_x; ++gx) {
            for (u32 r = 0; r < WINDOW_SIZE; ++r) {
                for (u32 c = 0; c < WINDOW_SIZE; ++c) {
                    const u32 row = gy * WINDOW_SIZE + r;
                    const u32 col = gx * WINDOW_SIZE + c;
                    const int hs = row < INPUT_HEIGHT - WINDOW_SIZE
                                       ? 0
                                       : (row < INPUT_HEIGHT - SHIFT_SIZE ? 1 : 2);
                    const int ws = col < INPUT_WIDTH - WINDOW_SIZE
                                       ? 0
                                       : (col < INPUT_WIDTH - SHIFT_SIZE ? 1 : 2);
                    ids[r * WINDOW_SIZE + c] = hs * 3 + ws;
                }
            }
            const std::size_t base =
                (static_cast<std::size_t>(gy) * groups_x + gx) * MASK_TOKENS * MASK_TOKENS;
            for (u32 i = 0; i < MASK_TOKENS; ++i) {
                for (u32 j = 0; j < MASK_TOKENS; ++j) {
                    ncnn_state_->mask_data[base + static_cast<std::size_t>(i) * MASK_TOKENS + j] =
                        ids[i] != ids[j] ? -100.0f : 0.0f;
                }
            }
        }
    }
}

bool SwinIRUpscaler::LoadModelInternal(std::vector<u8>&& param_data,
                                       std::vector<u8>&& bin_data) {
    ResetInternal();
    const GpuState& gpu = GetGpuState();
    if (!gpu.available) {
        LOG_WARNING(Render_Vulkan, "SwinIR disabled: no NCNN Vulkan GPU available");
        return false;
    }

    ncnn_state_ = std::make_unique<NcnnState>();
    ncnn_state_->model_param = std::move(param_data);
    ncnn_state_->model_bin = std::move(bin_data);
    ncnn_state_->input_planes.resize(static_cast<std::size_t>(INPUT_WIDTH) * INPUT_HEIGHT * 3);

    ncnn_state_->net.opt.use_vulkan_compute = true;
    ncnn_state_->net.opt.use_fp16_packed = gpu.fp16_packed;
    ncnn_state_->net.opt.use_fp16_storage = gpu.fp16_storage;
    // fp16 arithmetic produces black output on some Mali/Adreno drivers.
    ncnn_state_->net.opt.use_fp16_arithmetic = false;
    ncnn_state_->net.opt.use_bf16_storage = false;
    ncnn_state_->net.opt.lightmode = true;
    ncnn_state_->net.opt.num_threads = 2;
    ncnn_state_->net.set_vulkan_device(gpu.index);

    const auto start = std::chrono::steady_clock::now();
    const unsigned char* param_ptr = ncnn_state_->model_param.data();
    ncnn::DataReaderFromMemory param_reader(param_ptr, ncnn_state_->model_param.size());
    const int rp = ncnn_state_->net.load_param(param_reader);
    if (rp != 0) {
        LOG_ERROR(Render_Vulkan, "SwinIR NCNN load_param failed: {}", rp);
        ResetInternal();
        return false;
    }
    const unsigned char* bin_ptr = ncnn_state_->model_bin.data();
    ncnn::DataReaderFromMemory bin_reader(bin_ptr, ncnn_state_->model_bin.size());
    const int rm = ncnn_state_->net.load_model(bin_reader);
    if (rm != 0) {
        LOG_ERROR(Render_Vulkan, "SwinIR NCNN load_model failed: {}", rm);
        ResetInternal();
        return false;
    }

    BuildMask();

    const auto inputs = ncnn_state_->net.input_names();
    const auto outputs = ncnn_state_->net.output_names();
    bool has_input = false;
    bool has_mask = false;
    bool has_output = false;
    for (const char* name : inputs) {
        if (std::strcmp(name, "in0") == 0) {
            has_input = true;
        } else if (std::strcmp(name, "in1") == 0) {
            has_mask = true;
        }
    }
    for (const char* name : outputs) {
        if (std::strcmp(name, "out0") == 0) {
            has_output = true;
        }
    }
    if (!has_input || !has_mask || !has_output) {
        LOG_ERROR(Render_Vulkan, "Unexpected SwinIR NCNN graph inputs/outputs");
        ResetInternal();
        return false;
    }

    const auto elapsed_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() -
                                                              start)
            .count();
    LOG_INFO(Render_Vulkan,
             "SwinIR NCNN initialized: backend=Vulkan (fp16 storage={}), input=240x400, output=480x800, {} ms",
             gpu.fp16_storage, elapsed_ms);
    return true;
}

bool SwinIRUpscaler::UpscaleInternal(const u8* rgba, u32 width, u32 height,
                                     std::vector<u8>& output, u32& out_width, u32& out_height) {
    if (!rgba || (width != INPUT_WIDTH) || (height != 320 && height != INPUT_HEIGHT)) {
        LOG_WARNING(Render_Vulkan, "SwinIR unsupported input size {}x{}", width, height);
        return false;
    }
    if (!ncnn_state_ || ncnn_state_->mask_data.empty()) {
        return false;
    }

    const auto start = std::chrono::steady_clock::now();
    ncnn::Mat input(static_cast<int>(INPUT_WIDTH), static_cast<int>(INPUT_HEIGHT), 3,
                    ncnn_state_->input_planes.data(), 4u);
    if (input.empty()) {
        LOG_ERROR(Render_Vulkan, "SwinIR failed to allocate NCNN input");
        return false;
    }
    constexpr f32 INV255 = 1.0f / 255.0f;
    float* r_plane = input.channel(0);
    float* g_plane = input.channel(1);
    float* b_plane = input.channel(2);
    for (u32 y = 0; y < INPUT_HEIGHT; ++y) {
        const u32 src_y = y < height ? y : height - 1;
        const u8* src_row = rgba + static_cast<std::size_t>(src_y) * width * 4;
        float* r_row = r_plane + static_cast<std::size_t>(y) * INPUT_WIDTH;
        float* g_row = g_plane + static_cast<std::size_t>(y) * INPUT_WIDTH;
        float* b_row = b_plane + static_cast<std::size_t>(y) * INPUT_WIDTH;
        for (u32 x = 0; x < INPUT_WIDTH; ++x) {
            const u8* px = src_row + static_cast<std::size_t>(x) * 4;
            r_row[x] = px[0] * INV255;
            g_row[x] = px[1] * INV255;
            b_row[x] = px[2] * INV255;
        }
    }

    ncnn::Mat mask(static_cast<int>(WINDOW_SIZE), static_cast<int>(WINDOW_SIZE),
                   static_cast<int>(MASK_GROUPS), const_cast<float*>(ncnn_state_->mask_data.data()), 4u);
    ncnn::Extractor ex = ncnn_state_->net.create_extractor();
    if (ex.input("in0", input) != 0 || ex.input("in1", mask) != 0) {
        LOG_ERROR(Render_Vulkan, "SwinIR failed to upload NCNN inputs");
        return false;
    }
    ncnn::Mat out;
    const int rc = ex.extract("out0", out);
    if (rc != 0 || out.empty()) {
        LOG_ERROR(Render_Vulkan, "SwinIR NCNN extract failed: {}", rc);
        return false;
    }
    if (out.w != static_cast<int>(INPUT_WIDTH * SCALE) ||
        out.h != static_cast<int>(INPUT_HEIGHT * SCALE) || out.c != 3) {
        LOG_ERROR(Render_Vulkan, "Unexpected SwinIR NCNN output {}x{}x{}", out.w, out.h, out.c);
        return false;
    }

    out_width = width * SCALE;
    out_height = height * SCALE;
    output.resize(static_cast<std::size_t>(out_width) * out_height * 4);
    const float* out_r = out.channel(0);
    const float* out_g = out.channel(1);
    const float* out_b = out.channel(2);
    const u32 out_stride = INPUT_WIDTH * SCALE;
    const auto to_u8 = [](f32 value) -> u8 {
        return static_cast<u8>(std::clamp(value * 255.0f + 0.5f, 0.0f, 255.0f));
    };
    for (u32 y = 0; y < out_height; ++y) {
        const float* r_row = out_r + static_cast<std::size_t>(y) * out_stride;
        const float* g_row = out_g + static_cast<std::size_t>(y) * out_stride;
        const float* b_row = out_b + static_cast<std::size_t>(y) * out_stride;
        u8* dst_row = output.data() + static_cast<std::size_t>(y) * out_width * 4;
        for (u32 x = 0; x < out_width; ++x) {
            u8* dst = dst_row + static_cast<std::size_t>(x) * 4;
            dst[0] = to_u8(r_row[x]);
            dst[1] = to_u8(g_row[x]);
            dst[2] = to_u8(b_row[x]);
            dst[3] = 255;
        }
    }

    const auto elapsed_us =
        std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() -
                                                              start)
            .count();
    ++call_count_;
    total_us_ += static_cast<u64>(elapsed_us);
    if (call_count_ == 1 || call_count_ % 10 == 0) {
        LOG_INFO(Render_Vulkan,
                 "SwinIR NCNN [Vulkan FP16] {}x{} -> {}x{}: {:.1f} ms (avg {:.1f} ms over {} calls)",
                 width, height, out_width, out_height, elapsed_us / 1000.0f,
                 static_cast<double>(total_us_) / call_count_ / 1000.0, call_count_);
    }
    return true;
}
#endif

} // namespace VideoCore
