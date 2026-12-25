// Copyright 2024-2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#pragma once

#include <array>
#include <bit>
#include <mutex>
#include <vector>

#include "common/math_util.h"
#include "core/gpu_timings.h"
#include "video_core/renderer_vulkan/vk_common.h"

namespace VideoCore {
enum class PixelFormat : u32;
}

namespace Vulkan {

/// Reason a renderpass was ended. Used only for diagnostics of pass breaks on Mali TBDR.
enum class RenderPassFlushReason : u32 {
    TargetSwitch,
    Clear,
    LoadOpChange,
    DepthStoreSplit,
    Submit,
    Present,
    Transfer,
    ClearTarget,
    Upload,
    Download,
    ImageChange,
    Readback,
    Mipmap,
    Scale,
    StorageUpgrade,
    Other,
    Count,
};

class Instance;
class Scheduler;
class Framebuffer;

struct RenderPass {
    vk::Framebuffer framebuffer;
    vk::RenderPass render_pass;
    vk::Rect2D render_area;
    std::array<vk::ClearValue, 2> clears;
    /// Number of clear values to pass to vkCmdBeginRenderPass (0 means no clear).
    u32 do_clear;

    bool operator==(const RenderPass& other) const noexcept {
        return std::tie(framebuffer, render_pass, do_clear) ==
                   std::tie(other.framebuffer, other.render_pass, other.do_clear) &&
               std::memcmp(&clears, &other.clears, sizeof(clears)) == 0 &&
               render_area.offset == other.render_area.offset &&
               render_area.extent == other.render_area.extent;
    }
};

class RenderManager {
    static constexpr u32 NumColorFormats = static_cast<u32>(VideoCore::PixelFormat::NumColorFormat);
    static constexpr u32 NumDepthFormats = static_cast<u32>(VideoCore::PixelFormat::NumDepthFormat);
    static constexpr size_t MaxSamples = 16;
    static_assert(std::has_single_bit(MaxSamples));

public:
    explicit RenderManager(const Instance& instance, Scheduler& scheduler);
    ~RenderManager();

    /// Begins a new renderpass with the provided framebuffer as render target.
    /// The render area covers the full framebuffer; drawing ranges are restricted via dynamic
    /// scissor so Mali TBDR passes are not split when the draw rectangle changes. If the draw
    /// that follows overwrites every pixel of color or depth/stencil, that attachment skips
    /// loading its previous contents from memory.
    void BeginRendering(const Framebuffer* framebuffer, bool overwrites_color = false,
                        bool overwrites_depth = false,
                        const vk::ClearValue* color_clear = nullptr,
                        const vk::ClearValue* depth_clear = nullptr,
                        const Common::Rectangle<u32>& draw_rect = {},
                        bool depth_tested = false, bool depth_written = true);

    /// Begins a new renderpass with the provided render state.
    void BeginRendering(const RenderPass& new_pass,
                        RenderPassFlushReason reason = RenderPassFlushReason::TargetSwitch,
                        bool force_new = false);

    /// Exits from any currently active renderpass instance
    void EndRendering(RenderPassFlushReason reason = RenderPassFlushReason::Other);

    /// Returns the renderpass associated with the color-depth format pair
    vk::RenderPass GetRenderpass(VideoCore::PixelFormat color, VideoCore::PixelFormat depth,
                                 bool is_clear, u8 sample_count = 1);

    /// Returns/creates a renderpass with an explicit attachment load operation. Load/store
    /// operations are not part of renderpass compatibility, so pipelines built for the Load
    /// variant remain valid.
    vk::RenderPass GetRenderpassWithLoadOp(VideoCore::PixelFormat color,
                                           VideoCore::PixelFormat depth,
                                           vk::AttachmentLoadOp load_op, u8 sample_count = 1);

    /// Returns a renderpass with independent color and depth/stencil load operations.
    vk::RenderPass GetRenderpassWithLoadOps(VideoCore::PixelFormat color,
                                            VideoCore::PixelFormat depth,
                                            vk::AttachmentLoadOp color_load_op,
                                            vk::AttachmentLoadOp depth_load_op,
                                            u8 sample_count = 1, bool depth_store_none = false);

    /// Returns a renderpass that does not load the named attachments. Used when a draw
    /// overwrites their whole render area; load operations are not part of renderpass
    /// compatibility, so existing pipelines remain valid.
    vk::RenderPass GetDiscardingRenderpass(VideoCore::PixelFormat color,
                                           VideoCore::PixelFormat depth, bool discard_color,
                                           bool discard_depth, u8 sample_count = 1);

private:
    /// Creates a renderpass configured appropriately and stores it in cached_renderpasses
    vk::UniqueRenderPass CreateRenderPass(vk::Format color, vk::Format depth,
                                          vk::AttachmentLoadOp color_load_op,
                                          vk::AttachmentLoadOp depth_load_op,
                                          vk::AttachmentStoreOp depth_store_op) const;

    /// Creates an MSAA renderpass configured appropriately and stores it in cached_renderpasses
    vk::UniqueRenderPass CreateRenderPassMSAA(vk::Format color, vk::Format depth,
                                              vk::AttachmentLoadOp color_load_op,
                                              vk::AttachmentLoadOp depth_load_op,
                                              vk::SampleCountFlagBits sample_count,
                                              vk::AttachmentStoreOp depth_store_op) const;

private:
    const Instance& instance;
    Scheduler& scheduler;
    /// Last two indices select the color and depth/stencil load operation (Load/Clear/DontCare).
    vk::UniqueRenderPass cached_renderpasses[NumColorFormats + 1][NumDepthFormats + 1]
                                            [std::bit_width(MaxSamples)][3][3][2];
    std::mutex cache_mutex;
    std::array<vk::Image, 4> images;
    std::array<vk::ImageAspectFlags, 4> aspects;
    bool shadow_rendering{};
    RenderPass pass{};
    Core::GpuTimestampToken pass_gpu_token{};
    u32 num_draws{};
    u64 total_passes{};
    u64 reused_passes{};
    /// Target switches that keep the same color attachment; depth_only switches change only
    /// the depth attachment and are the pass-merge candidates (plan P1-7).
    u64 target_switch_same_color{};
    u64 target_switch_depth_only{};
    u64 loaded_color_passes{};
    u64 loaded_depth_passes{};
    u64 flushed_passes{};
    u64 draw_calls{};
    u64 loaded_color_bytes{};
    u64 loaded_depth_bytes{};
    u64 stored_color_bytes{};
    u64 stored_depth_bytes{};
    std::array<u64, 5> pass_area_buckets{};
    struct TargetStats {
        u32 width{};
        u32 height{};
        u32 color_format{};
        u32 depth_format{};
        u32 samples{};
        u32 color_usage{};
        u32 depth_usage{};
        u32 color_flags{};
        u32 depth_flags{};
        u32 color_levels{};
        u32 depth_levels{};
        u64 passes{};
        u64 load_color{};
        u64 load_depth{};
        u64 clear_color{};
        u64 clear_depth{};
        u64 load_color_bytes{};
        u64 load_depth_bytes{};
        u64 store_color_bytes{};
        u64 store_depth_bytes{};
        u64 depth_tested{};
        u64 depth_written{};
        u64 depth_store_none{};
    };
    std::vector<TargetStats> target_stats;
    void FinalizePassCoverage();
    Common::Rectangle<u32> pass_draw_rect{};
    u32 pass_target_width{};
    u32 pass_target_height{};
    bool pass_draw_valid{};
    std::array<u64, 5> pass_coverage_buckets{};
    u64 discarded_color_passes{};
    u64 discarded_depth_passes{};
    u64 cleared_color_passes{};
    u64 cleared_depth_passes{};
    u64 depth_store_none_passes{};
    bool pass_depth_store_none{};
    bool pass_depth_tested{};
    bool pass_depth_written{};
    bool pass_stats_valid{};
    std::size_t pass_target_index{};
    std::array<u64, static_cast<std::size_t>(RenderPassFlushReason::Count)> flush_reasons{};
};

} // namespace Vulkan
