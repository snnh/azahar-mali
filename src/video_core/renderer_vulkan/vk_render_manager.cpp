// Copyright 2024-2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#include <limits>
#include <boost/container/static_vector.hpp>
#include "common/assert.h"
#include "common/logging/log.h"
#include "video_core/rasterizer_cache/pixel_format.h"
#include "video_core/renderer_vulkan/vk_instance.h"
#include "video_core/renderer_vulkan/vk_render_manager.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_texture_runtime.h"

#include <vulkan/vulkan_format_traits.hpp>

namespace Vulkan {

constexpr u32 MinDrawsToFlush = 20;

using VideoCore::PixelFormat;
using VideoCore::SurfaceType;

RenderManager::RenderManager(const Instance& instance, Scheduler& scheduler)
    : instance{instance}, scheduler{scheduler} {}

namespace {

u32 LoadOpIndex(vk::AttachmentLoadOp load_op) {
    switch (load_op) {
    case vk::AttachmentLoadOp::eClear:
        return 1;
    case vk::AttachmentLoadOp::eDontCare:
        return 2;
    default:
        return 0;
    }
}

bool SameRenderTarget(const RenderPass& lhs, const RenderPass& rhs) {
    return lhs.framebuffer && lhs.framebuffer == rhs.framebuffer &&
           lhs.render_area.offset == rhs.render_area.offset &&
           lhs.render_area.extent == rhs.render_area.extent;
}

} // Anonymous namespace

RenderManager::~RenderManager() {
    FinalizePassCoverage();
    if (discarded_color_passes != 0 || discarded_depth_passes != 0 ||
        cleared_color_passes != 0 || cleared_depth_passes != 0) {
        LOG_INFO(Render_Vulkan,
                 "Renderpass load discard: color_passes={} depth_passes={} "
                 "clear_color_passes={} clear_depth_passes={}",
                 discarded_color_passes, discarded_depth_passes, cleared_color_passes,
                 cleared_depth_passes);
    }
    if (total_passes != 0) {
        LOG_INFO(Render_Vulkan,
                 "Renderpass stats: passes={} reused={} load_color={} load_depth={} "
                 "discard_color={} discard_depth={} clear_color={} clear_depth={} flushes={}",
                 total_passes, reused_passes, loaded_color_passes, loaded_depth_passes,
                 discarded_color_passes, discarded_depth_passes, cleared_color_passes,
                 cleared_depth_passes, flushed_passes);
        u64 depth_tested_passes{};
        u64 depth_written_passes{};
        for (const auto& target : target_stats) {
            depth_tested_passes += target.depth_tested;
            depth_written_passes += target.depth_written;
        }
        LOG_INFO(Render_Vulkan,
                 "Renderpass depth: tested={} written={} store_none={}",
                 depth_tested_passes, depth_written_passes, depth_store_none_passes);
        const auto reason_count = [&](RenderPassFlushReason reason) {
            return flush_reasons[static_cast<std::size_t>(reason)];
        };
        LOG_INFO(Render_Vulkan,
                 "Renderpass flush reasons: target_switch={} clear={} load_op={} depth_split={} "
                 "submit={} present={} transfer={} clear_target={} upload={} download={} "
                 "image={} readback={} mipmap={} scale={} storage={} other={} "
                 "target_same_color={} target_depth_only={}",
                 reason_count(RenderPassFlushReason::TargetSwitch),
                 reason_count(RenderPassFlushReason::Clear),
                 reason_count(RenderPassFlushReason::LoadOpChange),
                 reason_count(RenderPassFlushReason::DepthStoreSplit),
                 reason_count(RenderPassFlushReason::Submit),
                 reason_count(RenderPassFlushReason::Present),
                 reason_count(RenderPassFlushReason::Transfer),
                 reason_count(RenderPassFlushReason::ClearTarget),
                 reason_count(RenderPassFlushReason::Upload),
                 reason_count(RenderPassFlushReason::Download),
                 reason_count(RenderPassFlushReason::ImageChange),
                 reason_count(RenderPassFlushReason::Readback),
                 reason_count(RenderPassFlushReason::Mipmap),
                 reason_count(RenderPassFlushReason::Scale),
                 reason_count(RenderPassFlushReason::StorageUpgrade),
                 reason_count(RenderPassFlushReason::Other), target_switch_same_color,
                 target_switch_depth_only);
        constexpr f64 mib = 1.0 / (1024.0 * 1024.0);
        LOG_INFO(Render_Vulkan,
                 "Renderpass bandwidth: draw_calls={} load_color_mb={:.1f} load_depth_mb={:.1f} "
                 "store_color_mb={:.1f} store_depth_mb={:.1f} passes_le64k={} passes_le1m={} "
                 "passes_le4m={} passes_le16m={} passes_gt16m={}",
                 draw_calls, loaded_color_bytes * mib, loaded_depth_bytes * mib,
                 stored_color_bytes * mib, stored_depth_bytes * mib, pass_area_buckets[0],
                 pass_area_buckets[1], pass_area_buckets[2], pass_area_buckets[3],
                 pass_area_buckets[4]);
        if (pass_coverage_buckets[0] != 0 || pass_coverage_buckets[1] != 0 ||
            pass_coverage_buckets[2] != 0 || pass_coverage_buckets[3] != 0 ||
            pass_coverage_buckets[4] != 0) {
            LOG_INFO(Render_Vulkan,
                     "Renderpass coverage: full={} le25={} le50={} le75={} lt100={}",
                     pass_coverage_buckets[4], pass_coverage_buckets[0],
                     pass_coverage_buckets[1], pass_coverage_buckets[2],
                     pass_coverage_buckets[3]);
        }
        for (const auto& target : target_stats) {
            const auto format_name = [](u32 value) {
                if (value == std::numeric_limits<u32>::max()) {
                    return std::string_view{"none"};
                }
                return VideoCore::PixelFormatAsString(static_cast<PixelFormat>(value));
            };
            LOG_INFO(Render_Vulkan,
                     "Renderpass target: extent={}x{} color={} depth={} samples={} passes={} "
                     "depth_tested={} depth_written={} depth_store_none={} "
                     "color_usage=0x{:x} depth_usage=0x{:x} color_flags=0x{:x} depth_flags=0x{:x} "
                     "color_levels={} depth_levels={} load_color={} load_depth={} "
                     "clear_color={} clear_depth={} load_color_mb={:.1f} load_depth_mb={:.1f} "
                     "store_color_mb={:.1f} store_depth_mb={:.1f}",
                     target.width, target.height, format_name(target.color_format),
                     format_name(target.depth_format), target.samples, target.passes,
                     target.depth_tested, target.depth_written, target.depth_store_none,
                     target.color_usage, target.depth_usage, target.color_flags,
                     target.depth_flags, target.color_levels, target.depth_levels,
                     target.load_color, target.load_depth, target.clear_color,
                     target.clear_depth, target.load_color_bytes * mib,
                     target.load_depth_bytes * mib, target.store_color_bytes * mib,
                     target.store_depth_bytes * mib);
        }
    }
}

void RenderManager::FinalizePassCoverage() {
    if (!pass_draw_valid) {
        return;
    }
    pass_draw_valid = false;
    if (pass_target_width == 0 || pass_target_height == 0) {
        return;
    }
    const u64 x0 = std::min(pass_draw_rect.left, pass_draw_rect.right);
    const u64 x1 = std::max(pass_draw_rect.left, pass_draw_rect.right);
    const u64 y0 = std::min(pass_draw_rect.top, pass_draw_rect.bottom);
    const u64 y1 = std::max(pass_draw_rect.top, pass_draw_rect.bottom);
    const u64 left = std::min<u64>(x0, pass_target_width);
    const u64 right = std::min<u64>(x1, pass_target_width);
    const u64 bottom = std::min<u64>(y0, pass_target_height);
    const u64 top = std::min<u64>(y1, pass_target_height);
    const u64 covered = (right > left && top > bottom) ? (right - left) * (top - bottom) : 0;
    const u64 target =
        static_cast<u64>(pass_target_width) * static_cast<u64>(pass_target_height);
    std::size_t bucket = 3;
    if (covered >= target) {
        bucket = 4;
    } else if (covered * 100 <= target * 25) {
        bucket = 0;
    } else if (covered * 100 <= target * 50) {
        bucket = 1;
    } else if (covered * 100 <= target * 75) {
        bucket = 2;
    }
    ++pass_coverage_buckets[bucket];
}

void RenderManager::BeginRendering(const Framebuffer* framebuffer, bool overwrites_color,
                                   bool overwrites_depth, const vk::ClearValue* color_clear,
                                   const vk::ClearValue* depth_clear,
                                   const Common::Rectangle<u32>& draw_rect, bool depth_tested,
                                   bool depth_written) {
    ++draw_calls;
    const vk::Rect2D render_area = {
        .offset{0, 0},
        .extent{
            .width = framebuffer->GetWidth(),
            .height = framebuffer->GetHeight(),
        },
    };
    const PixelFormat color_format = framebuffer->Format(SurfaceType::Color);
    const PixelFormat depth_format = framebuffer->Format(SurfaceType::Depth);
    const bool has_color = color_format != PixelFormat::Invalid;
    const bool has_depth = depth_format != PixelFormat::Invalid;

    // A draw that replaces every pixel of an attachment in its render area does not need what
    // the attachment held before: on a TBDR GPU loading it costs a full tile read from memory.
    // A deferred full-surface clear is applied as the load operation of this pass, avoiding a
    // separate full-target transfer clear and the load that would follow it.
    const bool discard_color = overwrites_color && has_color;
    const bool discard_depth = overwrites_depth && has_depth;
    const bool clear_color = color_clear && has_color && !discard_color;
    const bool clear_depth = depth_clear && has_depth && !discard_depth;
    const vk::AttachmentLoadOp color_load =
        !has_color        ? vk::AttachmentLoadOp::eLoad
        : discard_color   ? vk::AttachmentLoadOp::eDontCare
        : clear_color     ? vk::AttachmentLoadOp::eClear
                          : vk::AttachmentLoadOp::eLoad;
    const vk::AttachmentLoadOp depth_load =
        !has_depth        ? vk::AttachmentLoadOp::eLoad
        : discard_depth   ? vk::AttachmentLoadOp::eDontCare
        : clear_depth     ? vk::AttachmentLoadOp::eClear
                          : vk::AttachmentLoadOp::eLoad;

    // A depth attachment that is only read for depth/stencil tests keeps the previous contents
    // in memory: skipping its store is safe when nothing in the pass writes depth/stencil.
    const bool depth_store_none =
        has_depth && !discard_depth && !clear_depth && !depth_written &&
        framebuffer->Samples() == 1 && instance.IsLoadStoreOpNoneSupported();
    const vk::RenderPass render_pass =
        (discard_color || discard_depth || clear_color || clear_depth || depth_store_none)
            ? GetRenderpassWithLoadOps(color_format, depth_format, color_load, depth_load,
                                       framebuffer->Samples(), depth_store_none)
            : framebuffer->RenderPass();

    RenderPass new_pass = {
        .framebuffer = framebuffer->Handle(),
        .render_pass = render_pass,
        .render_area = render_area,
        .clears = {},
        .do_clear = 0,
    };
    if (color_clear && has_color) {
        new_pass.clears[0] = *color_clear;
    }
    if (depth_clear && has_depth) {
        new_pass.clears[has_color ? 1u : 0u] = *depth_clear;
    }
    if (clear_color || clear_depth) {
        // pClearValues is indexed by attachment, so include values up to the last attachment.
        new_pass.do_clear = static_cast<u32>(has_color) + static_cast<u32>(has_depth);
    }

    // Count only actual renderpass starts; consecutive draws in the same pass reuse the load.
    // If the current pass skipped its depth store and a later draw writes depth/stencil, the
    // pass must be split so the write is not discarded.
    const bool needs_depth_store =
        has_depth && (depth_written || discard_depth || clear_depth);
    const bool reuse_pass = !new_pass.do_clear &&
                            !(pass_depth_store_none && needs_depth_store) && pass.render_pass &&
                            SameRenderTarget(pass, new_pass);
    std::size_t new_target_index{};
    if (!reuse_pass) {
        ++total_passes;
        const u64 pixels = static_cast<u64>(framebuffer->GetWidth()) * framebuffer->GetHeight();
        u64 color_bytes{};
        u64 depth_bytes{};
        if (has_color) {
            color_bytes = pixels * vk::blockSize(instance.GetTraits(color_format).native);
            stored_color_bytes += color_bytes;
            if (color_load == vk::AttachmentLoadOp::eLoad) {
                ++loaded_color_passes;
                loaded_color_bytes += color_bytes;
            }
        }
        if (has_depth) {
            depth_bytes = pixels * vk::blockSize(instance.GetTraits(depth_format).native);
            if (!depth_store_none) {
                stored_depth_bytes += depth_bytes;
            }
            if (depth_load == vk::AttachmentLoadOp::eLoad) {
                ++loaded_depth_passes;
                loaded_depth_bytes += depth_bytes;
            }
        }
        if (pixels <= 64 * 1024) {
            ++pass_area_buckets[0];
        } else if (pixels <= 1024 * 1024) {
            ++pass_area_buckets[1];
        } else if (pixels <= 4 * 1024 * 1024) {
            ++pass_area_buckets[2];
        } else if (pixels <= 16 * 1024 * 1024) {
            ++pass_area_buckets[3];
        } else {
            ++pass_area_buckets[4];
        }
        TargetStats* target = nullptr;
        const u32 color_key = static_cast<u32>(color_format);
        const u32 depth_key = static_cast<u32>(depth_format);
        for (auto& item : target_stats) {
            if (item.width == framebuffer->GetWidth() && item.height == framebuffer->GetHeight() &&
                item.color_format == color_key && item.depth_format == depth_key &&
                item.samples == framebuffer->Samples() &&
                item.color_usage == static_cast<u32>(framebuffer->ColorUsage()) &&
                item.depth_usage == static_cast<u32>(framebuffer->DepthUsage()) &&
                item.color_flags == static_cast<u32>(framebuffer->ColorCreateFlags()) &&
                item.depth_flags == static_cast<u32>(framebuffer->DepthCreateFlags()) &&
                item.color_levels == framebuffer->ColorLevels() &&
                item.depth_levels == framebuffer->DepthLevels()) {
                target = &item;
                break;
            }
        }
        if (!target) {
            target_stats.push_back(TargetStats{
                .width = framebuffer->GetWidth(),
                .height = framebuffer->GetHeight(),
                .color_format = color_key,
                .depth_format = depth_key,
                .samples = framebuffer->Samples(),
                .color_usage = static_cast<u32>(framebuffer->ColorUsage()),
                .depth_usage = static_cast<u32>(framebuffer->DepthUsage()),
                .color_flags = static_cast<u32>(framebuffer->ColorCreateFlags()),
                .depth_flags = static_cast<u32>(framebuffer->DepthCreateFlags()),
                .color_levels = framebuffer->ColorLevels(),
                .depth_levels = framebuffer->DepthLevels(),
            });
            target = &target_stats.back();
        }
        new_target_index = static_cast<std::size_t>(target - target_stats.data());
        ++target->passes;
        if (color_bytes != 0) {
            target->store_color_bytes += color_bytes;
            if (color_load == vk::AttachmentLoadOp::eLoad) {
                ++target->load_color;
                target->load_color_bytes += color_bytes;
            }
            if (clear_color) {
                ++target->clear_color;
            }
        }
        if (depth_bytes != 0) {
            if (!depth_store_none) {
                target->store_depth_bytes += depth_bytes;
            }
            if (depth_load == vk::AttachmentLoadOp::eLoad) {
                ++target->load_depth;
                target->load_depth_bytes += depth_bytes;
            }
            if (clear_depth) {
                ++target->clear_depth;
            }
            if (depth_tested) {
                ++target->depth_tested;
            }
            if (depth_written) {
                ++target->depth_written;
            }
            if (depth_store_none) {
                ++target->depth_store_none;
                ++depth_store_none_passes;
            }
        }
        const u64 previous_clear_passes = cleared_color_passes + cleared_depth_passes;
        if (discard_color) {
            discarded_color_passes++;
        }
        if (discard_depth) {
            discarded_depth_passes++;
        }
        if (clear_color) {
            cleared_color_passes++;
        }
        if (clear_depth) {
            cleared_depth_passes++;
        }
        if (previous_clear_passes == 0 && (clear_color || clear_depth)) {
            LOG_INFO(Render_Vulkan,
                     "Renderpass clear merge: applied deferred clear (color={} depth={})",
                     clear_color, clear_depth);
        }
    } else {
        ++reused_passes;
    }
    RenderPassFlushReason break_reason = RenderPassFlushReason::TargetSwitch;
    if (pass.render_pass && SameRenderTarget(pass, new_pass)) {
        if (pass_depth_store_none && needs_depth_store) {
            break_reason = RenderPassFlushReason::DepthStoreSplit;
        } else if (new_pass.do_clear) {
            break_reason = RenderPassFlushReason::Clear;
        } else if (!reuse_pass) {
            break_reason = RenderPassFlushReason::LoadOpChange;
        }
    }
    if (!reuse_pass && pass.render_pass && break_reason == RenderPassFlushReason::TargetSwitch) {
        // A switch that keeps the color attachment only differs by the depth attachment. Those
        // passes could share one renderpass if the 2D draws used a pipeline built for the
        // depth-attached renderpass; count them before changing anything.
        const auto new_images = framebuffer->Images();
        if (new_images[0] && new_images[0] == images[0]) {
            ++target_switch_same_color;
            if ((aspects[1] != vk::ImageAspectFlags{}) != has_depth) {
                ++target_switch_depth_only;
            }
        }
    }
    BeginRendering(new_pass, break_reason, !reuse_pass);
    if (!reuse_pass) {
        pass_depth_store_none = depth_store_none;
        pass_depth_tested = has_depth && depth_tested;
        pass_depth_written = has_depth && depth_written;
        pass_stats_valid = has_depth;
        pass_target_index = new_target_index;
        pass_draw_valid =
            draw_rect.GetWidth() != 0 && draw_rect.GetHeight() != 0;
        pass_draw_rect = draw_rect;
        pass_target_width = framebuffer->GetWidth();
        pass_target_height = framebuffer->GetHeight();
    } else {
        if (has_depth && pass_stats_valid) {
            auto& target_stats_item = target_stats[pass_target_index];
            if (depth_tested && !pass_depth_tested) {
                pass_depth_tested = true;
                ++target_stats_item.depth_tested;
            }
            if (depth_written && !pass_depth_written) {
                pass_depth_written = true;
                ++target_stats_item.depth_written;
            }
        }
        if (pass_draw_valid && draw_rect.GetWidth() != 0 && draw_rect.GetHeight() != 0) {
            const u32 left = std::min(pass_draw_rect.left, pass_draw_rect.right);
            const u32 right = std::max(pass_draw_rect.left, pass_draw_rect.right);
            const u32 bottom = std::min(pass_draw_rect.top, pass_draw_rect.bottom);
            const u32 top = std::max(pass_draw_rect.top, pass_draw_rect.bottom);
            pass_draw_rect = Common::Rectangle<u32>{
                std::min(left, std::min(draw_rect.left, draw_rect.right)),
                std::max(top, std::max(draw_rect.top, draw_rect.bottom)),
                std::max(right, std::max(draw_rect.left, draw_rect.right)),
                std::min(bottom, std::min(draw_rect.top, draw_rect.bottom)),
            };
        }
    }

    // Assigned after BeginRendering is called, so that EndRendering registers barriers properly.
    images = framebuffer->Images();
    aspects = framebuffer->Aspects();
    shadow_rendering = framebuffer->shadow_rendering;
}

void RenderManager::BeginRendering(const RenderPass& new_pass, RenderPassFlushReason reason,
                                   bool force_new) {
    // Load/store operations are not part of renderpass compatibility. If a pass is already open
    // for the same framebuffer and area, keep rendering into it instead of ending the pass and
    // starting a load pass for the next draw. force_new is used when the caller deliberately
    // needs a new renderpass instance (clear or depth-store policy change).
    if (!force_new && !new_pass.do_clear && pass.render_pass &&
        SameRenderTarget(pass, new_pass)) {
        num_draws++;
        return;
    }

    EndRendering(reason);
    pass_gpu_token = scheduler.BeginGpuScope(Core::GpuStage::Renderpass);
    scheduler.Record([info = new_pass](vk::CommandBuffer cmdbuf) {
        const vk::RenderPassBeginInfo renderpass_begin_info = {
            .renderPass = info.render_pass,
            .framebuffer = info.framebuffer,
            .renderArea = info.render_area,
            .clearValueCount = info.do_clear,
            .pClearValues = info.clears.data(),
        };
        cmdbuf.beginRenderPass(renderpass_begin_info, vk::SubpassContents::eInline);
    });

    pass = new_pass;
}

void RenderManager::EndRendering(RenderPassFlushReason reason) {
    if (!pass.render_pass) {
        return;
    }

    ++flush_reasons[static_cast<std::size_t>(reason)];
    FinalizePassCoverage();
    scheduler.Record([images = images, aspects = aspects,
                      shadow_rendering = shadow_rendering](vk::CommandBuffer cmdbuf) {
        u32 num_barriers = 0;
        vk::PipelineStageFlags pipeline_flags{};
        vk::AccessFlags src_access_flags{};
        std::array<vk::ImageMemoryBarrier, 4> barriers;
        for (u32 i = 0; i < images.size(); i++) {
            if (!images[i]) {
                continue;
            }
            const bool is_color = static_cast<bool>(aspects[i] & vk::ImageAspectFlagBits::eColor);
            if (is_color) {
                pipeline_flags |= shadow_rendering
                                      ? vk::PipelineStageFlagBits::eFragmentShader
                                      : vk::PipelineStageFlagBits::eColorAttachmentOutput;
                src_access_flags = shadow_rendering ? vk::AccessFlagBits::eShaderWrite
                                                    : vk::AccessFlagBits::eColorAttachmentWrite;
            } else {
                pipeline_flags |= vk::PipelineStageFlagBits::eEarlyFragmentTests |
                                  vk::PipelineStageFlagBits::eLateFragmentTests;
                src_access_flags = vk::AccessFlagBits::eDepthStencilAttachmentWrite;
            }
            barriers[num_barriers++] = vk::ImageMemoryBarrier{
                .srcAccessMask = src_access_flags,
                .dstAccessMask =
                    vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eTransferRead,
                .oldLayout = vk::ImageLayout::eGeneral,
                .newLayout = vk::ImageLayout::eGeneral,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = images[i],
                .subresourceRange{
                    .aspectMask = aspects[i],
                    .baseMipLevel = 0,
                    .levelCount = 1,
                    .baseArrayLayer = 0,
                    .layerCount = VK_REMAINING_ARRAY_LAYERS,
                },
            };
        }
        cmdbuf.endRenderPass();
        if (num_barriers == 0) {
            return;
        }
        cmdbuf.pipelineBarrier(pipeline_flags,
                               vk::PipelineStageFlagBits::eFragmentShader |
                                   vk::PipelineStageFlagBits::eTransfer,
                               vk::DependencyFlagBits::eByRegion, 0, nullptr, 0, nullptr,
                               num_barriers, barriers.data());
    });
    scheduler.EndGpuScope(pass_gpu_token);
    pass_gpu_token = {};

    // Reset state.
    pass = {};
    images = {};
    aspects = {};
    shadow_rendering = false;
    pass_depth_store_none = false;
    pass_depth_tested = false;
    pass_depth_written = false;
    pass_stats_valid = false;
    pass_target_index = 0;

    // The Mali guide recommends flushing at the end of each major renderpass
    // Testing has shown this has a significant effect on rendering performance
    if (num_draws > MinDrawsToFlush && instance.ShouldFlush()) {
        // EndRendering can run from Scheduler::on_submit while a submission is being prepared;
        // submitting again there would nest SubmitExecution and break timeline tick ordering.
        if (!scheduler.IsSubmitting()) {
            scheduler.Flush();
            ++flushed_passes;
        }
        num_draws = 0;
    }
}

vk::RenderPass RenderManager::GetRenderpass(VideoCore::PixelFormat color,
                                            VideoCore::PixelFormat depth, bool is_clear,
                                            u8 sample_count) {
    return GetRenderpassWithLoadOp(color, depth,
                                   is_clear ? vk::AttachmentLoadOp::eClear
                                            : vk::AttachmentLoadOp::eLoad,
                                   sample_count);
}

vk::RenderPass RenderManager::GetRenderpassWithLoadOp(VideoCore::PixelFormat color,
                                                      VideoCore::PixelFormat depth,
                                                      vk::AttachmentLoadOp load_op,
                                                      u8 sample_count) {
    return GetRenderpassWithLoadOps(color, depth, load_op, load_op, sample_count);
}

vk::RenderPass RenderManager::GetRenderpassWithLoadOps(VideoCore::PixelFormat color,
                                                       VideoCore::PixelFormat depth,
                                                       vk::AttachmentLoadOp color_load_op,
                                                       vk::AttachmentLoadOp depth_load_op,
                                                       u8 sample_count, bool depth_store_none) {
    std::scoped_lock lock{cache_mutex};

    const u32 color_index =
        color == VideoCore::PixelFormat::Invalid ? NumColorFormats : static_cast<u32>(color);
    const u32 depth_index =
        depth == VideoCore::PixelFormat::Invalid
            ? NumDepthFormats
            : (static_cast<u32>(depth - VideoCore::PixelFormat::NumColorFormat));

    ASSERT_MSG(color_index <= NumColorFormats && depth_index <= NumDepthFormats,
               "Invalid color index {} and/or depth_index {}", color_index, depth_index);

    ASSERT_MSG(sample_count && std::has_single_bit(sample_count) && sample_count <= MaxSamples,
               "Invalid sample count {}", static_cast<u32>(sample_count));

    const u32 samples_index = static_cast<u32>(std::bit_width(sample_count) - 1);
    vk::UniqueRenderPass& renderpass =
        cached_renderpasses[color_index][depth_index][samples_index][LoadOpIndex(color_load_op)]
                           [LoadOpIndex(depth_load_op)][depth_store_none ? 1 : 0];
    if (!renderpass) {
        const vk::Format color_format = instance.GetTraits(color).native;
        const vk::Format depth_format = instance.GetTraits(depth).native;
        const vk::AttachmentStoreOp depth_store_op =
            depth_store_none ? vk::AttachmentStoreOp::eNone : vk::AttachmentStoreOp::eStore;
        renderpass = (sample_count > 1)
                         ? CreateRenderPassMSAA(color_format, depth_format, color_load_op,
                                                depth_load_op,
                                                static_cast<vk::SampleCountFlagBits>(sample_count),
                                                depth_store_op)
                         : CreateRenderPass(color_format, depth_format, color_load_op,
                                            depth_load_op, depth_store_op);
    }

    return *renderpass;
}

vk::RenderPass RenderManager::GetDiscardingRenderpass(VideoCore::PixelFormat color,
                                                      VideoCore::PixelFormat depth,
                                                      bool discard_color, bool discard_depth,
                                                      u8 sample_count) {
    return GetRenderpassWithLoadOps(
        color, depth,
        discard_color ? vk::AttachmentLoadOp::eDontCare : vk::AttachmentLoadOp::eLoad,
        discard_depth ? vk::AttachmentLoadOp::eDontCare : vk::AttachmentLoadOp::eLoad,
        sample_count);
}

vk::UniqueRenderPass RenderManager::CreateRenderPass(
    vk::Format color, vk::Format depth, vk::AttachmentLoadOp color_load_op,
    vk::AttachmentLoadOp depth_load_op, vk::AttachmentStoreOp depth_store_op) const {

    boost::container::static_vector<vk::AttachmentDescription, 2> attachments{};
    bool use_color = false;
    vk::AttachmentReference color_attachment_ref{};
    bool use_depth = false;
    vk::AttachmentReference depth_attachment_ref{};

    if (color != vk::Format::eUndefined) {
        attachments.emplace_back(vk::AttachmentDescription{
            .format = color,
            .samples = vk::SampleCountFlagBits::e1,
            .loadOp = color_load_op,
            .storeOp = vk::AttachmentStoreOp::eStore,
            .stencilLoadOp = vk::AttachmentLoadOp::eDontCare,
            .stencilStoreOp = vk::AttachmentStoreOp::eDontCare,
            .initialLayout = vk::ImageLayout::eGeneral,
            .finalLayout = vk::ImageLayout::eGeneral,
        });

        color_attachment_ref = vk::AttachmentReference{
            .attachment = static_cast<u32>(attachments.size() - 1),
            .layout = vk::ImageLayout::eGeneral,
        };

        use_color = true;
    }

    if (depth != vk::Format::eUndefined) {
        attachments.emplace_back(vk::AttachmentDescription{
            .format = depth,
            .samples = vk::SampleCountFlagBits::e1,
            .loadOp = depth_load_op,
            .storeOp = depth_store_op,
            .stencilLoadOp = depth_load_op,
            .stencilStoreOp = depth_store_op,
            .initialLayout = vk::ImageLayout::eGeneral,
            .finalLayout = vk::ImageLayout::eGeneral,
        });

        depth_attachment_ref = vk::AttachmentReference{
            .attachment = static_cast<u32>(attachments.size() - 1),
            .layout = vk::ImageLayout::eGeneral,
        };

        use_depth = true;
    }

    const vk::SubpassDescription subpass = {
        .pipelineBindPoint = vk::PipelineBindPoint::eGraphics,
        .inputAttachmentCount = 0,
        .pInputAttachments = nullptr,
        .colorAttachmentCount = use_color ? 1u : 0u,
        .pColorAttachments = &color_attachment_ref,
        .pDepthStencilAttachment = use_depth ? &depth_attachment_ref : nullptr,
    };

    const vk::RenderPassCreateInfo renderpass_info = {
        .attachmentCount = static_cast<u32>(attachments.size()),
        .pAttachments = attachments.data(),
        .subpassCount = 1,
        .pSubpasses = &subpass,
        .dependencyCount = 0,
        .pDependencies = nullptr,
    };

    return instance.GetDevice().createRenderPassUnique(renderpass_info);
}

vk::UniqueRenderPass RenderManager::CreateRenderPassMSAA(
    vk::Format color, vk::Format depth, vk::AttachmentLoadOp color_load_op,
    vk::AttachmentLoadOp depth_load_op, vk::SampleCountFlagBits sample_count,
    vk::AttachmentStoreOp depth_store_op) const {
    boost::container::static_vector<vk::AttachmentDescription2, 4> attachments{};

    vk::AttachmentReference2 color_resolve_attachment = {.attachment = VK_ATTACHMENT_UNUSED};
    vk::AttachmentReference2 depth_resolve_attachment = {.attachment = VK_ATTACHMENT_UNUSED};

    bool use_color = false;
    vk::AttachmentReference2 color_attachment_ref{};
    bool use_depth = false;
    vk::AttachmentReference2 depth_attachment_ref{};

    // The 1x attachments only receive the end-of-pass resolve; they are not read by the subpass.
    // DontCare avoids loading full-screen 1x color/depth into tile memory on TBDR GPUs.
    const vk::AttachmentLoadOp resolve_color_load_op =
        (sample_count > vk::SampleCountFlagBits::e1) ? vk::AttachmentLoadOp::eDontCare
                                                     : color_load_op;
    const vk::AttachmentLoadOp resolve_depth_load_op =
        (sample_count > vk::SampleCountFlagBits::e1) ? vk::AttachmentLoadOp::eDontCare
                                                     : depth_load_op;

    if (color != vk::Format::eUndefined) {
        attachments.emplace_back(vk::AttachmentDescription2{
            .format = color,
            .samples = vk::SampleCountFlagBits::e1,
            .loadOp = resolve_color_load_op,
            .storeOp = vk::AttachmentStoreOp::eStore,
            .stencilLoadOp = vk::AttachmentLoadOp::eDontCare,
            .stencilStoreOp = vk::AttachmentStoreOp::eDontCare,
            .initialLayout = vk::ImageLayout::eGeneral,
            .finalLayout = vk::ImageLayout::eGeneral,
        });

        color_attachment_ref = vk::AttachmentReference2{
            .attachment = static_cast<u32>(attachments.size() - 1),
            .layout = vk::ImageLayout::eGeneral,
            .aspectMask = vk::ImageAspectFlagBits::eColor,
        };

        use_color = true;
    }

    if (depth != vk::Format::eUndefined) {
        attachments.emplace_back(vk::AttachmentDescription2{
            .format = depth,
            .samples = vk::SampleCountFlagBits::e1,
            .loadOp = resolve_depth_load_op,
            .storeOp = depth_store_op,
            .stencilLoadOp = resolve_depth_load_op,
            .stencilStoreOp = depth_store_op,
            .initialLayout = vk::ImageLayout::eGeneral,
            .finalLayout = vk::ImageLayout::eGeneral,
        });

        depth_attachment_ref = vk::AttachmentReference2{
            .attachment = static_cast<u32>(attachments.size() - 1),
            .layout = vk::ImageLayout::eGeneral,
            .aspectMask = vk::ImageAspectFlagBits::eDepth,
        };

        use_depth = true;
    }

    // In the case of MSAA, each attachment gets an additional MSAA attachment that now becomes the
    // main attachment and the original attachments now get resolved into
    if (sample_count > vk::SampleCountFlagBits::e1) {
        if (color != vk::Format::eUndefined) {
            attachments.emplace_back(vk::AttachmentDescription2{
                .format = color,
                .samples = sample_count,
                .loadOp = color_load_op,
                .storeOp = vk::AttachmentStoreOp::eStore,
                .stencilLoadOp = vk::AttachmentLoadOp::eDontCare,
                .stencilStoreOp = vk::AttachmentStoreOp::eDontCare,
                .initialLayout = vk::ImageLayout::eGeneral,
                .finalLayout = vk::ImageLayout::eGeneral,
            });

            color_resolve_attachment = color_attachment_ref;

            color_attachment_ref = vk::AttachmentReference2{
                .attachment = static_cast<u32>(attachments.size() - 1),
                .layout = vk::ImageLayout::eGeneral,
            };
        }

        if (depth != vk::Format::eUndefined) {
            attachments.emplace_back(vk::AttachmentDescription2{
                .format = depth,
                .samples = sample_count,
                .loadOp = depth_load_op,
                .storeOp = vk::AttachmentStoreOp::eStore,
                .stencilLoadOp = depth_load_op,
                .stencilStoreOp = vk::AttachmentStoreOp::eStore,
                .initialLayout = vk::ImageLayout::eGeneral,
                .finalLayout = vk::ImageLayout::eGeneral,
            });

            depth_resolve_attachment = depth_attachment_ref;

            depth_attachment_ref = vk::AttachmentReference2{
                .attachment = static_cast<u32>(attachments.size() - 1),
                .layout = vk::ImageLayout::eGeneral,
            };
        }
    }

    const vk::StructureChain<vk::SubpassDescription2, vk::SubpassDescriptionDepthStencilResolve>
        subpass = {
            vk::SubpassDescription2{
                .pipelineBindPoint = vk::PipelineBindPoint::eGraphics,
                .inputAttachmentCount = 0,
                .pInputAttachments = nullptr,
                .colorAttachmentCount = use_color ? 1u : 0u,
                .pColorAttachments = &color_attachment_ref,
                .pResolveAttachments = &color_resolve_attachment,
                .pDepthStencilAttachment = use_depth ? &depth_attachment_ref : nullptr,
            },
            vk::SubpassDescriptionDepthStencilResolve{
                .depthResolveMode = vk::ResolveModeFlagBits::eSampleZero,
                .stencilResolveMode = vk::ResolveModeFlagBits::eSampleZero,
                .pDepthStencilResolveAttachment = &depth_resolve_attachment},
        };

    const vk::RenderPassCreateInfo2 renderpass_info = {
        .attachmentCount = static_cast<u32>(attachments.size()),
        .pAttachments = attachments.data(),
        .subpassCount = 1,
        .pSubpasses = &subpass.get(),
        .dependencyCount = 0,
        .pDependencies = nullptr,
    };

    return instance.GetDevice().createRenderPass2Unique(renderpass_info);
}

} // namespace Vulkan
