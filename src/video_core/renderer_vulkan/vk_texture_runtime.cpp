// Copyright 2023-2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#include "video_core/renderer_vulkan/vk_texture_runtime.h"

#include <algorithm>
#include <array>
#include <bit>
#include <limits>
#include <span>
#include <string>
#include <boost/container/small_vector.hpp>
#include <boost/container/static_vector.hpp>
#include <vulkan/vulkan.hpp>
#include "video_core/custom_textures/custom_tex_manager.h"
#include "video_core/rasterizer_cache/pixel_format.h"
#include "video_core/rasterizer_cache/surface_params.h"
#include "video_core/renderer_vulkan/vk_blit_helper.h"
#include "video_core/renderer_vulkan/vk_descriptor_update_queue.h"
#include "video_core/renderer_vulkan/vk_stream_buffer.h"

#include "common/literals.h"
#include "common/logging/log.h"
#include "common/microprofile.h"
#include "common/scope_exit.h"
#include "video_core/custom_textures/material.h"
#include "video_core/rasterizer_cache/texture_codec.h"
#include "video_core/rasterizer_cache/utils.h"
#include "video_core/renderer_vulkan/pica_to_vk.h"
#include "video_core/renderer_vulkan/vk_instance.h"
#include "video_core/renderer_vulkan/vk_render_manager.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_texture_runtime.h"

#include <vk_mem_alloc.h>
#include <vulkan/vulkan_format_traits.hpp>

MICROPROFILE_DEFINE(Vulkan_ImageAlloc, "Vulkan", "Texture Allocation", MP_RGB(192, 52, 235));

namespace Vulkan {

namespace {

using VideoCore::MapType;
using VideoCore::PixelFormat;
using VideoCore::SurfaceType;
using VideoCore::TextureType;
using namespace Common::Literals;

struct RecordParams {
    vk::ImageAspectFlags aspect;
    vk::Filter filter;
    vk::PipelineStageFlags pipeline_flags;
    vk::AccessFlags src_access;
    vk::AccessFlags dst_access;
    vk::Image src_image;
    vk::Image dst_image;
};

vk::Filter MakeFilter(VideoCore::PixelFormat pixel_format) {
    switch (pixel_format) {
    case VideoCore::PixelFormat::D16:
    case VideoCore::PixelFormat::D24:
    case VideoCore::PixelFormat::D24S8:
        return vk::Filter::eNearest;
    default:
        return vk::Filter::eLinear;
    }
}

[[nodiscard]] vk::ClearValue MakeVulkanClearValue(VideoCore::ClearValue clear) {
    static_assert(sizeof(VideoCore::ClearValue) == sizeof(vk::ClearValue));

    vk::ClearValue value{};
    std::memcpy(&value, &clear, sizeof(vk::ClearValue));
    return value;
}

[[nodiscard]] vk::ClearColorValue MakeClearColorValue(Common::Vec4f color) {
    return vk::ClearColorValue{
        .float32 = std::array{color[0], color[1], color[2], color[3]},
    };
}

[[nodiscard]] vk::ClearDepthStencilValue MakeClearDepthStencilValue(VideoCore::ClearValue clear) {
    return vk::ClearDepthStencilValue{
        .depth = clear.depth,
        .stencil = clear.stencil,
    };
}

u32 UnpackDepthStencil(const VideoCore::StagingData& data, vk::Format dest) {
    // Upload staging memory isn't host-cached, so unpack in fixed L1-sized chunks
    // instead of doing per-pixel read-modify-writes in place.
    const u32 depth_size = 4 * data.size / 5;
    const u32 pixel_count = depth_size / 4;
    constexpr u32 ChunkPixels = 1024;
    thread_local std::array<u32, ChunkPixels> depth;
    thread_local std::array<u8, ChunkPixels> stencil;

    const auto unpack = [&](auto&& convert_chunk) {
        u8* const mapped = data.mapped.data();
        u8* const stencil_base = mapped + depth_size;
        for (u32 offset = 0; offset < pixel_count; offset += ChunkPixels) {
            const u32 count = std::min(ChunkPixels, pixel_count - offset);
            const u32 depth_bytes = count * sizeof(u32);
            u8* const depth_ptr = mapped + static_cast<std::size_t>(offset) * sizeof(u32);
            std::memcpy(depth.data(), depth_ptr, depth_bytes);
            convert_chunk(count);
            std::memcpy(depth_ptr, depth.data(), depth_bytes);
            std::memcpy(stencil_base + offset, stencil.data(), count);
        }
    };

    switch (dest) {
    case vk::Format::eD24UnormS8Uint:
        unpack([&](u32 count) {
            for (u32 i = 0; i < count; i++) {
                stencil[i] = static_cast<u8>(depth[i] & 0xFF);
                depth[i] >>= 8;
            }
        });
        break;
    case vk::Format::eD32SfloatS8Uint:
        unpack([&](u32 count) {
            for (u32 i = 0; i < count; i++) {
                stencil[i] = static_cast<u8>(depth[i] & 0xFF);
                const float d32 = (depth[i] >> 8) / 16777215.f;
                depth[i] = std::bit_cast<u32>(d32);
            }
        });
        break;
    default:
        LOG_ERROR(Render_Vulkan, "Unimplemented convertion for depth format {}",
                  vk::to_string(dest));
        UNREACHABLE();
    }

    return depth_size;
}

void MakeInitBarriers(vk::ImageAspectFlags aspect, u32 num_images,
                      std::span<const vk::Image> images,
                      std::span<vk::ImageMemoryBarrier> out_barriers) {
    for (u32 i = 0; i < num_images; i++) {
        out_barriers[i] = vk::ImageMemoryBarrier{
            .srcAccessMask = vk::AccessFlagBits::eNone,
            .dstAccessMask = vk::AccessFlagBits::eNone,
            .oldLayout = vk::ImageLayout::eUndefined,
            .newLayout = vk::ImageLayout::eGeneral,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = images[i],
            .subresourceRange{
                .aspectMask = aspect,
                .baseMipLevel = 0,
                .levelCount = VK_REMAINING_MIP_LEVELS,
                .baseArrayLayer = 0,
                .layerCount = VK_REMAINING_ARRAY_LAYERS,
            },
        };
    }
}

void MakeInitBarriers(vk::ImageAspectFlags aspect, std::span<const vk::Image> images,
                      std::span<vk::ImageMemoryBarrier> out_barriers) {
    MakeInitBarriers(aspect, images.size(), images, out_barriers);
}

vk::ImageSubresourceRange MakeSubresourceRange(vk::ImageAspectFlags aspect, u32 level = 0,
                                               u32 levels = 1, u32 layer = 0) {
    return vk::ImageSubresourceRange{
        .aspectMask = aspect,
        .baseMipLevel = level,
        .levelCount = levels,
        .baseArrayLayer = layer,
        .layerCount = VK_REMAINING_ARRAY_LAYERS,
    };
}

constexpr u64 UPLOAD_BUFFER_SIZE = 512_MiB;
constexpr u64 DOWNLOAD_BUFFER_SIZE = 16_MiB;

} // Anonymous namespace

void Handle::Create(u32 width, u32 height, u32 levels, TextureType type, vk::Format format,
                    vk::SampleCountFlagBits samples, vk::ImageUsageFlags usage,
                    vk::ImageCreateFlags flags, vk::ImageAspectFlags aspect, bool need_format_list,
                    std::string_view debug_name) {

    Destroy();

    const bool is_cube_map = type == TextureType::CubeMap && instance.IsLayeredRenderingSupported();
    if (!is_cube_map) {
        flags &= ~vk::ImageCreateFlagBits::eCubeCompatible;
    }

    this->width = width;
    this->height = height;
    this->levels = levels;
    this->layers = is_cube_map ? 6 : 1;

    const std::array format_list = {
        vk::Format::eR8G8B8A8Unorm,
        vk::Format::eR32Uint,
    };
    const vk::ImageFormatListCreateInfo image_format_list = {
        .viewFormatCount = static_cast<u32>(format_list.size()),
        .pViewFormats = format_list.data(),
    };

    const vk::ImageCreateInfo image_info = {
        .pNext = need_format_list ? &image_format_list : nullptr,
        .flags = flags,
        .imageType = vk::ImageType::e2D,
        .format = format,
        .extent = {width, height, 1},
        .mipLevels = levels,
        .arrayLayers = layers,
        .samples = samples,
        .usage = usage,
    };

    const VmaAllocationCreateInfo alloc_info = {
        .flags = VMA_ALLOCATION_CREATE_WITHIN_BUDGET_BIT,
        .usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
        .requiredFlags = 0,
        .preferredFlags = 0,
        .pool = VK_NULL_HANDLE,
        .pUserData = nullptr,
    };

    VkImage unsafe_image{};
    VkImageCreateInfo unsafe_image_info = static_cast<VkImageCreateInfo>(image_info);

    VkResult result = vmaCreateImage(instance.GetAllocator(), &unsafe_image_info, &alloc_info,
                                     &unsafe_image, &allocation, nullptr);
    if (result != VK_SUCCESS) [[unlikely]] {
        LOG_CRITICAL(Render_Vulkan, "Failed allocating image with error {}", result);
        UNREACHABLE();
    }

    image = vk::Image{unsafe_image};

    const vk::ImageViewCreateInfo view_info = {
        .image = image,
        .viewType = is_cube_map ? vk::ImageViewType::eCube : vk::ImageViewType::e2D,
        .format = format,
        .subresourceRange{
            .aspectMask = aspect,
            .baseMipLevel = 0,
            .levelCount = VK_REMAINING_MIP_LEVELS,
            .baseArrayLayer = 0,
            .layerCount = VK_REMAINING_ARRAY_LAYERS,
        },
    };
    image_views[ViewType::Sample] = instance.GetDevice().createImageView(view_info);
    if (levels == 1) {
        image_views[ViewType::Mip0] = image_views[ViewType::Sample];
    }

    if (!debug_name.empty() && instance.HasDebuggingToolAttached()) {
        SetObjectName(instance.GetDevice(), image, debug_name);
        SetObjectName(instance.GetDevice(), image_views[ViewType::Sample], "{} View({})",
                      debug_name, vk::to_string(aspect));
    }
}

void Handle::Destroy() {
    const auto device = instance.GetDevice();

    // Image views
    if (auto view = image_views[ViewType::Sample]) {
        device.destroyImageView(view);
    }
    if (auto view = image_views[ViewType::Mip0]; view && view != image_views[ViewType::Sample]) {
        device.destroyImageView(view);
    }
    if (auto view = image_views[ViewType::Storage]) {
        device.destroyImageView(view);
    }
    if (auto view = image_views[ViewType::Depth]) {
        device.destroyImageView(view);
    }
    if (auto view = image_views[ViewType::Stencil]) {
        device.destroyImageView(view);
    }

    image_views = {};

    if (framebuffer) {
        device.destroyFramebuffer(framebuffer);
        framebuffer = VK_NULL_HANDLE;
    }

    if (allocation) {
        vmaDestroyImage(instance.GetAllocator(), image, allocation);
    }

    image = VK_NULL_HANDLE;
    allocation = VK_NULL_HANDLE;
}

TextureRuntime::TextureRuntime(const Instance& instance, Scheduler& scheduler,
                               RenderManager& renderpass_cache, DescriptorUpdateQueue& update_queue,
                               u32 num_swapchain_images_)
    : instance{instance}, scheduler{scheduler}, renderpass_cache{renderpass_cache},
      blit_helper{instance, scheduler, renderpass_cache, update_queue},
      upload_buffer{instance, scheduler, vk::BufferUsageFlagBits::eTransferSrc, UPLOAD_BUFFER_SIZE,
                    BufferType::Upload},
      download_buffer{instance, scheduler,
                      vk::BufferUsageFlagBits::eTransferDst |
                          vk::BufferUsageFlagBits::eStorageBuffer,
                      DOWNLOAD_BUFFER_SIZE, BufferType::Download},
      num_swapchain_images{num_swapchain_images_} {}

TextureRuntime::~TextureRuntime() {
    if (diagnostics.clear_deferred != 0 || diagnostics.clear_transfer != 0 ||
        diagnostics.clear_renderpass != 0 || diagnostics.pending_clear_flushed != 0 ||
        diagnostics.copy_calls != 0 || diagnostics.copy_bytes != 0 ||
        diagnostics.blit_calls != 0 || diagnostics.blit_bytes != 0 ||
        diagnostics.display_copy_calls != 0 || diagnostics.display_blit_calls != 0 ||
        diagnostics.blit_scale_calls != 0 || diagnostics.reinterpret_calls != 0 ||
        diagnostics.scale_up_calls != 0 || diagnostics.upload_bytes != 0 ||
        diagnostics.download_bytes != 0) {
        constexpr f64 mib = 1.0 / (1024.0 * 1024.0);
        LOG_INFO(Render_Vulkan,
                 "Texture stats: clear_deferred={} clear_transfer={} clear_renderpass={} "
                 "pending_clear_flushed={} copy_calls={} copy_rects={} copy_mb={:.1f} "
                 "copy_target_mb={:.1f} blit_calls={} blit_scale_calls={} blit_mb={:.1f} "
                 "blit_target_mb={:.1f} display_copy_calls={} display_copy_mb={:.1f} "
                 "display_copy_target_mb={:.1f} display_blit_calls={} display_blit_mb={:.1f} "
                 "display_blit_target_mb={:.1f} reinterpret_calls={} mipmap_calls={} "
                 "scale_up_calls={} upload_mb={:.1f} download_mb={:.1f}",
                 diagnostics.clear_deferred, diagnostics.clear_transfer,
                 diagnostics.clear_renderpass, diagnostics.pending_clear_flushed,
                 diagnostics.copy_calls, diagnostics.copy_rects,
                 diagnostics.copy_bytes * mib, diagnostics.copy_target_bytes * mib,
                 diagnostics.blit_calls, diagnostics.blit_scale_calls,
                 diagnostics.blit_bytes * mib, diagnostics.blit_target_bytes * mib,
                 diagnostics.display_copy_calls, diagnostics.display_copy_bytes * mib,
                 diagnostics.display_copy_target_bytes * mib,
                 diagnostics.display_blit_calls, diagnostics.display_blit_bytes * mib,
                 diagnostics.display_blit_target_bytes * mib, diagnostics.reinterpret_calls,
                 diagnostics.mipmap_calls, diagnostics.scale_up_calls,
                 diagnostics.upload_bytes * mib, diagnostics.download_bytes * mib);
    }
}

VideoCore::StagingData TextureRuntime::FindStaging(u32 size, bool upload) {
    StreamBuffer& buffer = upload ? upload_buffer : download_buffer;
    const auto [data, offset, invalidate] = buffer.Map(size, 16);
    return VideoCore::StagingData{
        .size = size,
        .offset = offset,
        .mapped = std::span{data, size},
    };
}

u64 TextureRuntime::GetResourceTick() {
    return scheduler.GetMasterSemaphore()->CurrentTick();
}

u64 TextureRuntime::GetResourceFreeTick() {
    // Ensure we are getting the latest GpuTick value to reduce garbage-collection latency and
    // allows the deletion of resources immediately when they are done being used.
    scheduler.GetMasterSemaphore()->Refresh();
    return scheduler.GetMasterSemaphore()->KnownGpuTick();
}

void TextureRuntime::Finish() {
    scheduler.Flush();
}

bool TextureRuntime::Reinterpret(Surface& source, Surface& dest,
                                 const VideoCore::TextureCopy& copy) {
    ++diagnostics.reinterpret_calls;
    source.FlushPendingClear();
    dest.FlushPendingClear();
    const PixelFormat src_format = source.pixel_format;
    const PixelFormat dst_format = dest.pixel_format;
    ASSERT_MSG(src_format != dst_format, "Reinterpretation with the same format is invalid");

    if (!source.traits.needs_conversion && !dest.traits.needs_conversion &&
        source.type == dest.type) {
        CopyTextures(source, dest, copy);
        return true;
    }

    if (src_format == PixelFormat::D24S8 && dst_format == PixelFormat::RGBA8) {
        // The conversion writes the destination as a storage image.
        if (!dest.MakeStorageCapable(false)) {
            return false;
        }
        return blit_helper.ConvertDS24S8ToRGBA8(source, dest, copy);
    }
    if (blit_helper.ReinterpretColor16(source, dest, copy)) {
        return true;
    }

    LOG_WARNING(Render_Vulkan, "Unimplemented reinterpretation {}({}) -> {}({})",
                VideoCore::PixelFormatAsString(src_format), vk::to_string(source.traits.native),
                VideoCore::PixelFormatAsString(dst_format), vk::to_string(dest.traits.native));
    return false;
}

bool TextureRuntime::ClearTexture(Surface& surface, const VideoCore::TextureClear& clear) {
    // A full-surface clear of a render target can be folded into the load operation of the next
    // renderpass. That avoids writing the whole (often high-resolution) target with a transfer
    // clear only to load it back at the start of the next pass.
    const bool deferrable =
        clear.texture_rect == surface.GetScaledRect() && clear.texture_level == 0 &&
        clear.texture_layer == 0 && surface.GetSampleCount() == 1 && surface.levels == 1 &&
        surface.texture_type != VideoCore::TextureType::CubeMap &&
        (surface.type == VideoCore::SurfaceType::Color ||
         surface.type == VideoCore::SurfaceType::Depth ||
         surface.type == VideoCore::SurfaceType::DepthStencil);
    if (deferrable) {
        ++diagnostics.clear_deferred;
        surface.pending_clear_value = clear.value;
        surface.has_pending_clear = true;
        return true;
    }

    surface.FlushPendingClear();
    renderpass_cache.EndRendering(RenderPassFlushReason::ClearTarget);

    const RecordParams params = {
        .aspect = surface.Aspect(),
        .pipeline_flags = surface.PipelineStageFlags(),
        .src_access = surface.AccessFlags(),
        .src_image = surface.Image(),
    };

    // MSAA images should always use a render-pass to clear both the MSAA texture and the regular
    // texture at the same time

    if (clear.texture_rect == surface.GetScaledRect() && (surface.GetSampleCount() == 1)) {
        ++diagnostics.clear_transfer;
        scheduler.Record([params, clear](vk::CommandBuffer cmdbuf) {
            const vk::ImageSubresourceRange range = {
                .aspectMask = params.aspect,
                .baseMipLevel = clear.texture_level,
                .levelCount = 1,
                .baseArrayLayer = clear.texture_layer,
                .layerCount = 1,
            };

            const vk::ImageMemoryBarrier pre_barrier = {
                .srcAccessMask = params.src_access,
                .dstAccessMask = vk::AccessFlagBits::eTransferWrite,
                .oldLayout = vk::ImageLayout::eGeneral,
                .newLayout = vk::ImageLayout::eTransferDstOptimal,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = params.src_image,
                .subresourceRange = range,
            };

            const vk::ImageMemoryBarrier post_barrier = {
                .srcAccessMask = vk::AccessFlagBits::eTransferWrite,
                .dstAccessMask = params.src_access,
                .oldLayout = vk::ImageLayout::eTransferDstOptimal,
                .newLayout = vk::ImageLayout::eGeneral,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = params.src_image,
                .subresourceRange = range,
            };

            cmdbuf.pipelineBarrier(params.pipeline_flags, vk::PipelineStageFlagBits::eTransfer,
                                   vk::DependencyFlagBits::eByRegion, {}, {}, pre_barrier);

            const bool is_color =
                static_cast<bool>(params.aspect & vk::ImageAspectFlagBits::eColor);
            if (is_color) {
                cmdbuf.clearColorImage(params.src_image, vk::ImageLayout::eTransferDstOptimal,
                                       MakeClearColorValue(clear.value.color), range);
            } else {
                cmdbuf.clearDepthStencilImage(params.src_image,
                                              vk::ImageLayout::eTransferDstOptimal,
                                              MakeClearDepthStencilValue(clear.value), range);
            }

            cmdbuf.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, params.pipeline_flags,
                                   vk::DependencyFlagBits::eByRegion, {}, {}, post_barrier);
        });
        return true;
    }

    ClearTextureWithRenderpass(surface, clear);
    return true;
}

void TextureRuntime::ClearTextureWithRenderpass(Surface& surface,
                                                const VideoCore::TextureClear& clear) {
    ++diagnostics.clear_renderpass;
    surface.FlushPendingClear();
    const bool is_color = surface.type != VideoCore::SurfaceType::Depth &&
                          surface.type != VideoCore::SurfaceType::DepthStencil;

    const auto color_format = is_color ? surface.pixel_format : PixelFormat::Invalid;
    const auto depth_format = is_color ? PixelFormat::Invalid : surface.pixel_format;
    const auto render_pass =
        renderpass_cache.GetRenderpass(color_format, depth_format, true, surface.GetSampleCount());

    const RecordParams params = {
        .aspect = surface.Aspect(),
        .pipeline_flags = surface.PipelineStageFlags(),
        .src_access = surface.AccessFlags(),
        .src_image = surface.Image(),
    };

    // Ensure we get the MSAA framebuffer if we are are doing an MSAA texture
    const vk::Framebuffer framebuffer =
        surface.Framebuffer((surface.GetSampleCount() > 1) ? Type::MultiSampled : Type::Current);

    scheduler.Record([params, is_color, clear, render_pass, framebuffer](vk::CommandBuffer cmdbuf) {
        const vk::AccessFlags access_flag =
            is_color ? vk::AccessFlagBits::eColorAttachmentRead |
                           vk::AccessFlagBits::eColorAttachmentWrite
                     : vk::AccessFlagBits::eDepthStencilAttachmentRead |
                           vk::AccessFlagBits::eDepthStencilAttachmentWrite;

        const vk::PipelineStageFlags pipeline_flags =
            is_color ? vk::PipelineStageFlagBits::eColorAttachmentOutput
                     : vk::PipelineStageFlagBits::eEarlyFragmentTests;

        const vk::ImageMemoryBarrier pre_barrier = {
            .srcAccessMask = params.src_access,
            .dstAccessMask = access_flag,
            .oldLayout = vk::ImageLayout::eGeneral,
            .newLayout = vk::ImageLayout::eGeneral,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = params.src_image,
            .subresourceRange =
                MakeSubresourceRange(params.aspect, clear.texture_level, 1, clear.texture_layer),
        };

        const vk::ImageMemoryBarrier post_barrier = {
            .srcAccessMask = access_flag,
            .dstAccessMask = params.src_access,
            .oldLayout = vk::ImageLayout::eGeneral,
            .newLayout = vk::ImageLayout::eGeneral,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = params.src_image,
            .subresourceRange = MakeSubresourceRange(params.aspect, clear.texture_level),
        };

        const vk::Rect2D render_area = {
            .offset{
                .x = static_cast<s32>(clear.texture_rect.left),
                .y = static_cast<s32>(clear.texture_rect.bottom),
            },
            .extent{
                .width = clear.texture_rect.GetWidth(),
                .height = clear.texture_rect.GetHeight(),
            },
        };

        const auto clear_value = MakeVulkanClearValue(clear.value);
        std::array<vk::ClearValue, 2> clear_values = {clear_value, clear_value};

        const vk::RenderPassBeginInfo renderpass_begin_info = {
            .renderPass = render_pass,
            .framebuffer = framebuffer,
            .renderArea = render_area,
            .clearValueCount = static_cast<u32>(clear_values.size()),
            .pClearValues = clear_values.data(),
        };

        cmdbuf.pipelineBarrier(params.pipeline_flags, pipeline_flags,
                               vk::DependencyFlagBits::eByRegion, {}, {}, pre_barrier);

        cmdbuf.beginRenderPass(renderpass_begin_info, vk::SubpassContents::eInline);
        cmdbuf.endRenderPass();

        cmdbuf.pipelineBarrier(pipeline_flags, params.pipeline_flags,
                               vk::DependencyFlagBits::eByRegion, {}, {}, post_barrier);
    });
}

bool TextureRuntime::CopyTextures(Surface& source, Surface& dest,
                                  std::span<const VideoCore::TextureCopy> copies) {
    ++diagnostics.copy_calls;
    diagnostics.copy_rects += copies.size();
    const u64 bytes_per_pixel = VideoCore::GetFormatBytesPerPixel(source.pixel_format);
    const u64 target_bytes_per_pixel = VideoCore::GetFormatBytesPerPixel(dest.pixel_format);
    const bool display_transfer =
        scheduler.GetGpuTimestampStage() == Core::GpuStage::DisplayTransfer;
    u64 copy_bytes = 0;
    u64 target_bytes = 0;
    for (const auto& copy : copies) {
        const u64 pixels = static_cast<u64>(copy.extent.width) * copy.extent.height;
        copy_bytes += pixels * bytes_per_pixel;
        target_bytes += pixels * target_bytes_per_pixel;
    }
    diagnostics.copy_bytes += copy_bytes;
    diagnostics.copy_target_bytes += target_bytes;
    if (display_transfer) {
        ++diagnostics.display_copy_calls;
        diagnostics.display_copy_bytes += copy_bytes;
        diagnostics.display_copy_target_bytes += target_bytes;
    }
    source.FlushPendingClear();
    dest.FlushPendingClear();
    renderpass_cache.EndRendering(RenderPassFlushReason::Transfer);

    const RecordParams params = {
        .aspect = source.Aspect(),
        .filter = MakeFilter(source.pixel_format),
        .pipeline_flags = source.PipelineStageFlags() | dest.PipelineStageFlags(),
        .src_access = source.AccessFlags(),
        .dst_access = dest.AccessFlags(),
        .src_image = source.Image(),
        .dst_image = dest.Image(),
    };

    boost::container::small_vector<vk::ImageCopy, 2> vk_copies;
    std::ranges::transform(copies, std::back_inserter(vk_copies), [&](const auto& copy) {
        return vk::ImageCopy{
            .srcSubresource{
                .aspectMask = params.aspect,
                .mipLevel = copy.src_level,
                .baseArrayLayer = copy.src_layer,
                .layerCount = 1,
            },
            .srcOffset = {static_cast<s32>(copy.src_offset.x), static_cast<s32>(copy.src_offset.y),
                          0},
            .dstSubresource{
                .aspectMask = params.aspect,
                .mipLevel = copy.dst_level,
                .baseArrayLayer = copy.dst_layer,
                .layerCount = 1,
            },
            .dstOffset = {static_cast<s32>(copy.dst_offset.x), static_cast<s32>(copy.dst_offset.y),
                          0},
            .extent = {copy.extent.width, copy.extent.height, 1},
        };
    });

    const auto gpu_scope = scheduler.BeginGpuScope(scheduler.GetGpuTimestampStage());
    scheduler.Record([params, copies = std::move(vk_copies)](vk::CommandBuffer cmdbuf) {
        const bool self_copy = params.src_image == params.dst_image;
        const vk::ImageLayout new_src_layout =
            self_copy ? vk::ImageLayout::eGeneral : vk::ImageLayout::eTransferSrcOptimal;
        const vk::ImageLayout new_dst_layout =
            self_copy ? vk::ImageLayout::eGeneral : vk::ImageLayout::eTransferDstOptimal;

        const std::array pre_barriers = {
            vk::ImageMemoryBarrier{
                .srcAccessMask = params.src_access,
                .dstAccessMask = vk::AccessFlagBits::eTransferRead,
                .oldLayout = vk::ImageLayout::eGeneral,
                .newLayout = new_src_layout,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = params.src_image,
                .subresourceRange = MakeSubresourceRange(params.aspect, 0, VK_REMAINING_MIP_LEVELS),
            },
            vk::ImageMemoryBarrier{
                .srcAccessMask = params.dst_access,
                .dstAccessMask = vk::AccessFlagBits::eTransferWrite,
                .oldLayout = vk::ImageLayout::eGeneral,
                .newLayout = new_dst_layout,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = params.dst_image,
                .subresourceRange = MakeSubresourceRange(params.aspect, 0, VK_REMAINING_MIP_LEVELS),
            },
        };
        const std::array post_barriers = {
            vk::ImageMemoryBarrier{
                .srcAccessMask = vk::AccessFlagBits::eNone,
                .dstAccessMask = vk::AccessFlagBits::eNone,
                .oldLayout = new_src_layout,
                .newLayout = vk::ImageLayout::eGeneral,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = params.src_image,
                .subresourceRange = MakeSubresourceRange(params.aspect, 0, VK_REMAINING_MIP_LEVELS),
            },
            vk::ImageMemoryBarrier{
                .srcAccessMask = vk::AccessFlagBits::eTransferWrite,
                .dstAccessMask = params.dst_access,
                .oldLayout = new_dst_layout,
                .newLayout = vk::ImageLayout::eGeneral,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = params.dst_image,
                .subresourceRange = MakeSubresourceRange(params.aspect, 0, VK_REMAINING_MIP_LEVELS),
            },
        };

        cmdbuf.pipelineBarrier(params.pipeline_flags, vk::PipelineStageFlagBits::eTransfer,
                               vk::DependencyFlagBits::eByRegion, {}, {}, pre_barriers);

        cmdbuf.copyImage(params.src_image, new_src_layout, params.dst_image, new_dst_layout,
                         copies);

        cmdbuf.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, params.pipeline_flags,
                               vk::DependencyFlagBits::eByRegion, {}, {}, post_barriers);
    });
    scheduler.EndGpuScope(gpu_scope);

    return true;
}

bool TextureRuntime::BlitTextures(Surface& source, Surface& dest,
                                  const VideoCore::TextureBlit& blit) {
    ++diagnostics.blit_calls;
    const u64 source_bytes = static_cast<u64>(blit.src_rect.GetWidth()) *
                             static_cast<u64>(blit.src_rect.GetHeight()) *
                             VideoCore::GetFormatBytesPerPixel(source.pixel_format);
    const u64 target_bytes = static_cast<u64>(blit.dst_rect.GetWidth()) *
                             static_cast<u64>(blit.dst_rect.GetHeight()) *
                             VideoCore::GetFormatBytesPerPixel(dest.pixel_format);
    diagnostics.blit_bytes += source_bytes;
    diagnostics.blit_target_bytes += target_bytes;
    if (scheduler.GetGpuTimestampStage() == Core::GpuStage::DisplayTransfer) {
        ++diagnostics.display_blit_calls;
        diagnostics.display_blit_bytes += source_bytes;
        diagnostics.display_blit_target_bytes += target_bytes;
    }
    source.FlushPendingClear();
    dest.FlushPendingClear();
    const bool is_depth_stencil = source.type == VideoCore::SurfaceType::DepthStencil;
    const auto& depth_traits = instance.GetTraits(source.pixel_format);
    if (is_depth_stencil && !depth_traits.blit_support) {
        return blit_helper.BlitDepthStencil(source, dest, blit);
    }

    renderpass_cache.EndRendering(RenderPassFlushReason::Transfer);

    const auto gpu_scope = scheduler.BeginGpuScope(scheduler.GetGpuTimestampStage());

    // Only resolve color MSAA surfaces that have unresolved writes in Type::MultiSampled.
    // Renderpass MSAA resolves via pResolveAttachments at endRenderPass, and vkCmdResolveImage
    // is invalid on depth/stencil images. Skip resolving dest when the blit overwrites it fully.
    if (source.NeedsMsaaResolve() && source.Aspect() == vk::ImageAspectFlagBits::eColor) {
        blit_helper.ResolveTexture(source);
    }
    const bool dest_overwritten = blit.dst_level == 0 && blit.dst_rect == dest.GetScaledRect();
    if (dest.NeedsMsaaResolve() && dest.Aspect() == vk::ImageAspectFlagBits::eColor) {
        if (dest_overwritten) {
            dest.ClearMsaaDirty();
        } else {
            blit_helper.ResolveTexture(dest);
        }
    }

    const RecordParams params = {
        .aspect = source.Aspect(),
        .filter = vk::Filter::eNearest,
        .pipeline_flags = source.PipelineStageFlags() | dest.PipelineStageFlags(),
        .src_access = source.AccessFlags(),
        .dst_access = dest.AccessFlags(),
        .src_image = source.Image(),
        .dst_image = dest.Image(),
    };

    scheduler.Record([params, blit](vk::CommandBuffer cmdbuf) {
        const std::array source_offsets = {
            vk::Offset3D{static_cast<s32>(blit.src_rect.left),
                         static_cast<s32>(blit.src_rect.bottom), 0},
            vk::Offset3D{static_cast<s32>(blit.src_rect.right), static_cast<s32>(blit.src_rect.top),
                         1},
        };

        const std::array dest_offsets = {
            vk::Offset3D{static_cast<s32>(blit.dst_rect.left),
                         static_cast<s32>(blit.dst_rect.bottom), 0},
            vk::Offset3D{static_cast<s32>(blit.dst_rect.right), static_cast<s32>(blit.dst_rect.top),
                         1},
        };

        const vk::ImageBlit blit_area = {
            .srcSubresource{
                .aspectMask = params.aspect,
                .mipLevel = blit.src_level,
                .baseArrayLayer = blit.src_layer,
                .layerCount = 1,
            },
            .srcOffsets = source_offsets,
            .dstSubresource{
                .aspectMask = params.aspect,
                .mipLevel = blit.dst_level,
                .baseArrayLayer = blit.dst_layer,
                .layerCount = 1,
            },
            .dstOffsets = dest_offsets,
        };

        // All surfaces stay in GENERAL layout. Blit accepts GENERAL for both images, so avoid
        // transitioning to TRANSFER_*_OPTIMAL and back: display transfer is 3 full-screen blits
        // per frame on ALBW and the four layout transitions per call are pure overhead.
        const std::array read_barriers = {
            vk::ImageMemoryBarrier{
                .srcAccessMask = params.src_access,
                .dstAccessMask = vk::AccessFlagBits::eTransferRead,
                .oldLayout = vk::ImageLayout::eGeneral,
                .newLayout = vk::ImageLayout::eGeneral,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = params.src_image,
                .subresourceRange = MakeSubresourceRange(params.aspect, blit.src_level),
            },
            vk::ImageMemoryBarrier{
                .srcAccessMask = params.dst_access,
                .dstAccessMask = vk::AccessFlagBits::eTransferWrite,
                .oldLayout = vk::ImageLayout::eGeneral,
                .newLayout = vk::ImageLayout::eGeneral,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = params.dst_image,
                .subresourceRange = MakeSubresourceRange(params.aspect, blit.dst_level),
            },
        };
        const std::array write_barriers = {
            vk::ImageMemoryBarrier{
                .srcAccessMask = vk::AccessFlagBits::eTransferRead,
                .dstAccessMask = params.src_access,
                .oldLayout = vk::ImageLayout::eGeneral,
                .newLayout = vk::ImageLayout::eGeneral,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = params.src_image,
                .subresourceRange = MakeSubresourceRange(params.aspect, blit.src_level),
            },
            vk::ImageMemoryBarrier{
                .srcAccessMask = vk::AccessFlagBits::eTransferWrite,
                .dstAccessMask = params.dst_access,
                .oldLayout = vk::ImageLayout::eGeneral,
                .newLayout = vk::ImageLayout::eGeneral,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = params.dst_image,
                .subresourceRange = MakeSubresourceRange(params.aspect, blit.dst_level),
            },
        };

        cmdbuf.pipelineBarrier(params.pipeline_flags, vk::PipelineStageFlagBits::eTransfer,
                               vk::DependencyFlagBits::eByRegion, {}, {}, read_barriers);

        cmdbuf.blitImage(params.src_image, vk::ImageLayout::eGeneral, params.dst_image,
                         vk::ImageLayout::eGeneral, blit_area, params.filter);

        cmdbuf.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, params.pipeline_flags,
                               vk::DependencyFlagBits::eByRegion, {}, {}, write_barriers);
    });
    scheduler.EndGpuScope(gpu_scope);

    return true;
}

void TextureRuntime::GenerateMipmaps(Surface& surface) {
    ++diagnostics.mipmap_calls;
    surface.FlushPendingClear();
    if (VideoCore::IsCustomFormatCompressed(surface.custom_format)) {
        LOG_ERROR(Render_Vulkan, "Generating mipmaps for compressed formats unsupported!");
        return;
    }

    renderpass_cache.EndRendering(RenderPassFlushReason::Mipmap);

    auto [width, height] = surface.RealExtent();
    const u32 levels = surface.levels;
    for (u32 i = 1; i < levels; i++) {
        const Common::Rectangle<u32> src_rect{0, height, width, 0};
        width = width > 1 ? width >> 1 : 1;
        height = height > 1 ? height >> 1 : 1;
        const Common::Rectangle<u32> dst_rect{0, height, width, 0};

        const VideoCore::TextureBlit blit = {
            .src_level = i - 1,
            .dst_level = i,
            .src_rect = src_rect,
            .dst_rect = dst_rect,
        };
        BlitTextures(surface, surface, blit);
    }
}

bool TextureRuntime::NeedsConversion(const Surface& surface) const {
    const FormatTraits& traits = surface.traits;
    return traits.needs_conversion &&
           // DepthStencil formats are handled elsewhere due to de-interleaving.
           traits.aspect != (vk::ImageAspectFlagBits::eDepth | vk::ImageAspectFlagBits::eStencil);
}

Surface::Surface(TextureRuntime& runtime_, const VideoCore::SurfaceParams& params,
                 const VideoCore::SurfaceFlagBits& initial_flag_bits)
    : SurfaceBase{params, initial_flag_bits}, runtime{runtime_}, instance{runtime_.GetInstance()},
      scheduler{runtime_.GetScheduler()}, traits{instance.GetTraits(pixel_format)},
      handles{Handle(instance), Handle(instance), Handle(instance), Handle(instance),
              Handle(instance)} {
    if (pixel_format == VideoCore::PixelFormat::Invalid || !traits.transfer_support) {
        return;
    }

    if (True(flags & VideoCore::SurfaceFlagBits::ShadowSource) &&
        traits.native != vk::Format::eR8G8B8A8Unorm) {
        // If the surface is a shadow source, it needs conversion
        // to be forced as it always has to be RGBA8
        traits = instance.GetTraits(VideoCore::PixelFormat::RGBA8);
        traits.needs_conversion = true;
    }

    const vk::Format format = traits.native;
    const bool is_rgba8 = format == vk::Format::eR8G8B8A8Unorm;

    // Shadow sources need storage + R32 view; conversion destinations remember storage usage.
    // Normal RGBA8 textures must NOT request storage/mutable format: it disables AFBC/UBWC on
    // mobile GPUs.
    const bool needs_r32_view =
        is_rgba8 && traits.storage_support &&
        (True(flags & VideoCore::SurfaceFlagBits::ShadowSource) ||
         runtime.HadStorageUse(addr, width, height, true));
    const bool needs_storage_write =
        is_rgba8 && traits.storage_support && runtime.HadStorageUse(addr, width, height, false);
    const bool uses_storage = needs_r32_view || needs_storage_write;
    const bool is_mutable = needs_r32_view;

    ASSERT_MSG(format != vk::Format::eUndefined && levels >= 1,
               "Image allocation parameters are invalid");

    boost::container::static_vector<vk::Image, 3> raw_images;

    vk::ImageCreateFlags image_flags{};
    if (texture_type == VideoCore::TextureType::CubeMap) {
        image_flags |= vk::ImageCreateFlagBits::eCubeCompatible;
    }
    if (is_mutable) {
        image_flags |= vk::ImageCreateFlagBits::eMutableFormat;
    }

    // Ensure color formats have the color attachment bit set for framebuffers
    auto usage = traits.usage;
    const bool is_color =
        (traits.aspect & vk::ImageAspectFlagBits::eColor) != vk::ImageAspectFlags{};
    if (is_color) {
        usage |= vk::ImageUsageFlagBits::eColorAttachment;
    }
    if (uses_storage) {
        usage |= vk::ImageUsageFlagBits::eStorage;
    }

    const bool need_format_list = is_mutable && instance.IsImageFormatListSupported();
    image_usage = usage;
    image_create_flags = image_flags;
    image_format_list = need_format_list;
    has_image_params = true;
    has_storage_usage = uses_storage;
    has_r32_view = needs_r32_view;

    handles[Type::Base].Create(width, height, levels, texture_type, format,
                               vk::SampleCountFlagBits::e1, usage, image_flags, traits.aspect,
                               need_format_list, DebugName(false));
    raw_images.emplace_back(handles[Type::Base].image);

    // Upscaled image
    if (res_scale != 1) {
        handles[Type::Scaled].Create(GetScaledWidth(), GetScaledHeight(), levels, texture_type,
                                     format, vk::SampleCountFlagBits::e1, usage, image_flags,
                                     traits.aspect, need_format_list, DebugName(true));
        raw_images.emplace_back(handles[Type::Scaled].image);
    }

    // Upscaled+MSAA image
    if (sample_count > 1) {
        handles[Type::MultiSampled].Create(
            GetScaledWidth(), GetScaledHeight(), levels, texture_type, format,
            vk::SampleCountFlagBits(sample_count), usage, image_flags, traits.aspect,
            need_format_list, DebugName(true, false, sample_count));
        raw_images.emplace_back(handles[Type::MultiSampled].image);
    }

    current = res_scale != 1 ? Type::Scaled : Type::Base;

    runtime.renderpass_cache.EndRendering(RenderPassFlushReason::ImageChange);
    scheduler.Record([raw_images, aspect = traits.aspect](vk::CommandBuffer cmdbuf) {
        std::array<vk::ImageMemoryBarrier, 4> barriers;
        MakeInitBarriers(aspect, raw_images, barriers);
        cmdbuf.pipelineBarrier(vk::PipelineStageFlagBits::eTopOfPipe,
                               vk::PipelineStageFlagBits::eTopOfPipe,
                               vk::DependencyFlagBits::eByRegion, 0, nullptr, 0, nullptr,
                               raw_images.size(), barriers.data());
    });
}

Surface::Surface(TextureRuntime& runtime_, const VideoCore::SurfaceBase& surface,
                 const VideoCore::Material* mat)
    : SurfaceBase{surface}, runtime{runtime_}, instance{runtime_.GetInstance()},
      scheduler{runtime_.GetScheduler()}, traits{instance.GetTraits(mat->format)},
      handles{Handle(instance), Handle(instance), Handle(instance), Handle(instance),
              Handle(instance)} {
    if (!traits.transfer_support) {
        return;
    }

    const bool has_normal = mat && mat->Map(MapType::Normal);
    const vk::Format format = traits.native;

    boost::container::static_vector<vk::Image, 4> raw_images;

    vk::ImageCreateFlags flags{};
    if (texture_type == VideoCore::TextureType::CubeMap) {
        flags |= vk::ImageCreateFlagBits::eCubeCompatible;
    }

    const std::string debug_name = DebugName(false, true);
    handles[Type::Base].Create(mat->width, mat->height, levels, texture_type, format,
                               vk::SampleCountFlagBits::e1, traits.usage, flags, traits.aspect,
                               false, debug_name);
    raw_images.emplace_back(handles[Type::Base].image);

    if (res_scale != 1) {
        handles[Type::Scaled].Create(mat->width, mat->height, levels, texture_type,
                                     vk::Format::eR8G8B8A8Unorm, vk::SampleCountFlagBits::e1,
                                     traits.usage, flags, traits.aspect, false, debug_name);
        raw_images.emplace_back(handles[Type::Scaled].image);
    }
    if (sample_count > 1) {
        handles[Type::MultiSampled].Create(
            GetScaledWidth(), GetScaledHeight(), levels, texture_type, format,
            vk::SampleCountFlagBits(sample_count), traits.usage, flags, traits.aspect, false,
            DebugName(res_scale != 1, true, sample_count));
        raw_images.emplace_back(handles[Type::MultiSampled].image);
    }
    if (has_normal) {
        handles[Type::Custom].Create(mat->width, mat->height, levels, texture_type, format,
                                     vk::SampleCountFlagBits::e1, traits.usage, flags,
                                     traits.aspect, false, debug_name);
        raw_images.emplace_back(handles[Type::Custom].image);
    }

    current = res_scale != 1 ? Type::Scaled : Type::Base;

    runtime.renderpass_cache.EndRendering(RenderPassFlushReason::ImageChange);
    scheduler.Record([raw_images, aspect = traits.aspect](vk::CommandBuffer cmdbuf) {
        std::array<vk::ImageMemoryBarrier, 4> barriers;
        MakeInitBarriers(aspect, raw_images, barriers);
        cmdbuf.pipelineBarrier(vk::PipelineStageFlagBits::eTopOfPipe,
                               vk::PipelineStageFlagBits::eTopOfPipe,
                               vk::DependencyFlagBits::eByRegion, 0, nullptr, 0, nullptr,
                               raw_images.size(), barriers.data());
    });

    custom_format = mat->format;
    material = mat;
}

void Surface::Upload(const VideoCore::BufferTextureCopy& upload,
                     const VideoCore::StagingData& staging) {
    runtime.diagnostics.upload_bytes += staging.size;
    FlushPendingClear();
    runtime.renderpass_cache.EndRendering(RenderPassFlushReason::ImageChange);

    const RecordParams params = {
        .aspect = Aspect(),
        .pipeline_flags = PipelineStageFlags(),
        .src_access = AccessFlags(),
        .src_image = Image(Type::Base),
    };

    scheduler.Record([buffer = runtime.upload_buffer.Handle(), format = traits.native, params,
                      staging, upload](vk::CommandBuffer cmdbuf) {
        boost::container::static_vector<vk::BufferImageCopy, 2> buffer_image_copies;

        const auto rect = upload.texture_rect;
        buffer_image_copies.emplace_back(vk::BufferImageCopy{
            .bufferOffset = upload.buffer_offset,
            .bufferRowLength = rect.GetWidth(),
            .bufferImageHeight = rect.GetHeight(),
            .imageSubresource{
                .aspectMask = params.aspect,
                .mipLevel = upload.texture_level,
                .baseArrayLayer = 0,
                .layerCount = 1,
            },
            .imageOffset = {static_cast<s32>(rect.left), static_cast<s32>(rect.bottom), 0},
            .imageExtent = {rect.GetWidth(), rect.GetHeight(), 1},
        });

        if (params.aspect & vk::ImageAspectFlagBits::eStencil) {
            buffer_image_copies[0].imageSubresource.aspectMask = vk::ImageAspectFlagBits::eDepth;

            vk::BufferImageCopy& stencil_copy =
                buffer_image_copies.emplace_back(buffer_image_copies[0]);
            stencil_copy = buffer_image_copies[0];
            stencil_copy.bufferOffset += UnpackDepthStencil(staging, format);
            stencil_copy.imageSubresource.aspectMask = vk::ImageAspectFlagBits::eStencil;
        }

        const vk::ImageMemoryBarrier read_barrier = {
            .srcAccessMask = params.src_access,
            .dstAccessMask = vk::AccessFlagBits::eTransferWrite,
            .oldLayout = vk::ImageLayout::eGeneral,
            .newLayout = vk::ImageLayout::eTransferDstOptimal,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = params.src_image,
            .subresourceRange = MakeSubresourceRange(params.aspect, upload.texture_level),
        };
        const vk::ImageMemoryBarrier write_barrier = {
            .srcAccessMask = vk::AccessFlagBits::eTransferWrite,
            .dstAccessMask = params.src_access,
            .oldLayout = vk::ImageLayout::eTransferDstOptimal,
            .newLayout = vk::ImageLayout::eGeneral,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = params.src_image,
            .subresourceRange = MakeSubresourceRange(params.aspect, upload.texture_level),
        };

        cmdbuf.pipelineBarrier(params.pipeline_flags, vk::PipelineStageFlagBits::eTransfer,
                               vk::DependencyFlagBits::eByRegion, {}, {}, read_barrier);

        cmdbuf.copyBufferToImage(buffer, params.src_image, vk::ImageLayout::eTransferDstOptimal,
                                 buffer_image_copies);

        cmdbuf.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, params.pipeline_flags,
                               vk::DependencyFlagBits::eByRegion, {}, {}, write_barrier);
    });

    runtime.upload_buffer.Commit(staging.size);

    if (res_scale != 1) {
        ASSERT_MSG(handles[Type::Scaled], "Scaled allocation missing during upload");

        const VideoCore::TextureBlit blit = {
            .src_level = upload.texture_level,
            .dst_level = upload.texture_level,
            .src_rect = upload.texture_rect,
            .dst_rect = upload.texture_rect * res_scale,
        };
        if ((type != SurfaceType::Color && type != SurfaceType::Texture) ||
            !runtime.blit_helper.Filter(*this, blit)) {
            BlitScale(blit, true);
        }
    }
}

void Surface::UploadCustom(const VideoCore::Material* material, u32 level) {
    FlushPendingClear();
    const u32 width = material->width;
    const u32 height = material->height;
    const auto color = material->textures[0];
    auto* normal = material->textures[u32(MapType::Normal)];
    const Common::Rectangle rect{0U, height, width, 0U};

    const u32 base_size = static_cast<u32>(color->data.size());
    const u32 normal_size = normal ? static_cast<u32>(normal->data.size()) : 0;
    const u32 normal_offset = Common::AlignUp(base_size, 16);
    const u32 total_size = normal_offset + normal_size;
    runtime.diagnostics.upload_bytes += total_size;

    const auto [mapped, buffer_offset, invalidate] = runtime.upload_buffer.Map(total_size, 16);
    std::memcpy(mapped, color->data.data(), base_size);
    if (normal && normal_size > 0) {
        std::memcpy(mapped + normal_offset, normal->data.data(), normal_size);
    }
    runtime.upload_buffer.Commit(total_size);

    const auto record_upload = [&](Type type, u32 offset_in_batch) {
        const RecordParams params = {
            .aspect = vk::ImageAspectFlagBits::eColor,
            .pipeline_flags = PipelineStageFlags(),
            .src_access = AccessFlags(),
            .src_image = Image(type),
        };
        const u32 copy_offset = buffer_offset + offset_in_batch;
        scheduler.Record([buffer = runtime.upload_buffer.Handle(), level, params, rect,
                          copy_offset](vk::CommandBuffer cmdbuf) {
            const vk::BufferImageCopy buffer_image_copy = {
                .bufferOffset = copy_offset,
                .bufferRowLength = 0,
                .bufferImageHeight = rect.GetHeight(),
                .imageSubresource{
                    .aspectMask = params.aspect,
                    .mipLevel = level,
                    .baseArrayLayer = 0,
                    .layerCount = 1,
                },
                .imageOffset = {static_cast<s32>(rect.left), static_cast<s32>(rect.bottom), 0},
                .imageExtent = {rect.GetWidth(), rect.GetHeight(), 1},
            };

            const vk::ImageMemoryBarrier read_barrier = {
                .srcAccessMask = params.src_access,
                .dstAccessMask = vk::AccessFlagBits::eTransferWrite,
                .oldLayout = vk::ImageLayout::eGeneral,
                .newLayout = vk::ImageLayout::eTransferDstOptimal,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = params.src_image,
                .subresourceRange = MakeSubresourceRange(params.aspect, level),
            };
            const vk::ImageMemoryBarrier write_barrier = {
                .srcAccessMask = vk::AccessFlagBits::eTransferWrite,
                .dstAccessMask = params.src_access,
                .oldLayout = vk::ImageLayout::eTransferDstOptimal,
                .newLayout = vk::ImageLayout::eGeneral,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = params.src_image,
                .subresourceRange = MakeSubresourceRange(params.aspect, level),
            };

            cmdbuf.pipelineBarrier(params.pipeline_flags, vk::PipelineStageFlagBits::eTransfer,
                                   vk::DependencyFlagBits::eByRegion, {}, {}, read_barrier);

            cmdbuf.copyBufferToImage(buffer, params.src_image, vk::ImageLayout::eTransferDstOptimal,
                                     buffer_image_copy);

            cmdbuf.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, params.pipeline_flags,
                                   vk::DependencyFlagBits::eByRegion, {}, {}, write_barrier);
        });
    };

    record_upload(Type::Base, 0);
    if (normal && normal_size > 0) {
        record_upload(Type::Custom, normal_offset);
    }
}

void Surface::Download(const VideoCore::BufferTextureCopy& download,
                       const VideoCore::StagingData& staging) {
    runtime.diagnostics.download_bytes += staging.size;
    SCOPE_EXIT({
        scheduler.Finish();
        runtime.download_buffer.Commit(staging.size);
    });

    FlushPendingClear();
    runtime.renderpass_cache.EndRendering(RenderPassFlushReason::Download);

    if (pixel_format == PixelFormat::D24S8) {
        runtime.blit_helper.DepthToBuffer(*this, runtime.download_buffer.Handle(), download);
        return;
    }

    if (res_scale != 1) {
        const VideoCore::TextureBlit blit = {
            .src_level = download.texture_level,
            .dst_level = download.texture_level,
            .src_rect = download.texture_rect * res_scale,
            .dst_rect = download.texture_rect,
        };

        BlitScale(blit, false);
    }

    RecordDownload(Type::Base, download);
}

#ifdef ENABLE_SURFACE_VIEWER
void Surface::DownloadScaledForDebug(const VideoCore::BufferTextureCopy& download,
                                     const VideoCore::StagingData& staging) {
    runtime.diagnostics.download_bytes += staging.size;
    SCOPE_EXIT({
        scheduler.Finish();
        runtime.download_buffer.Commit(staging.size);
    });

    FlushPendingClear();
    runtime.renderpass_cache.EndRendering(RenderPassFlushReason::Download);
    RecordDownload(Type::Scaled, download);
}
#endif

void Surface::RecordDownload(Type image_type, const VideoCore::BufferTextureCopy& download) {
    const RecordParams params = {
        .aspect = Aspect(),
        .pipeline_flags = PipelineStageFlags(),
        .src_access = AccessFlags(),
        .src_image = Image(image_type),
    };

    scheduler.Record(
        [buffer = runtime.download_buffer.Handle(), params, download](vk::CommandBuffer cmdbuf) {
            const auto rect = download.texture_rect;
            const vk::BufferImageCopy buffer_image_copy = {
                .bufferOffset = download.buffer_offset,
                .bufferRowLength = rect.GetWidth(),
                .bufferImageHeight = rect.GetHeight(),
                .imageSubresource{
                    .aspectMask = params.aspect,
                    .mipLevel = download.texture_level,
                    .baseArrayLayer = 0,
                    .layerCount = 1,
                },
                .imageOffset = {static_cast<s32>(rect.left), static_cast<s32>(rect.bottom), 0},
                .imageExtent = {rect.GetWidth(), rect.GetHeight(), 1},
            };

            const vk::ImageMemoryBarrier read_barrier = {
                .srcAccessMask = vk::AccessFlagBits::eMemoryWrite,
                .dstAccessMask = vk::AccessFlagBits::eTransferRead,
                .oldLayout = vk::ImageLayout::eGeneral,
                .newLayout = vk::ImageLayout::eTransferSrcOptimal,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = params.src_image,
                .subresourceRange = MakeSubresourceRange(params.aspect, download.texture_level),
            };
            const vk::ImageMemoryBarrier image_write_barrier = {
                .srcAccessMask = vk::AccessFlagBits::eNone,
                .dstAccessMask = vk::AccessFlagBits::eMemoryWrite,
                .oldLayout = vk::ImageLayout::eTransferSrcOptimal,
                .newLayout = vk::ImageLayout::eGeneral,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = params.src_image,
                .subresourceRange = MakeSubresourceRange(params.aspect, download.texture_level),
            };
            const vk::MemoryBarrier memory_write_barrier = {
                .srcAccessMask = vk::AccessFlagBits::eMemoryWrite,
                .dstAccessMask = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite,
            };

            cmdbuf.pipelineBarrier(params.pipeline_flags, vk::PipelineStageFlagBits::eTransfer,
                                   vk::DependencyFlagBits::eByRegion, {}, {}, read_barrier);

            cmdbuf.copyImageToBuffer(params.src_image, vk::ImageLayout::eTransferSrcOptimal, buffer,
                                     buffer_image_copy);

            cmdbuf.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, params.pipeline_flags,
                                   vk::DependencyFlagBits::eByRegion, memory_write_barrier, {},
                                   image_write_barrier);
        });
}

void Surface::ScaleUp(u32 new_scale, u8 new_sample_count) {
    ++runtime.diagnostics.scale_up_calls;
    FlushPendingClear();
    const bool is_mutable = pixel_format == VideoCore::PixelFormat::RGBA8;

    vk::ImageCreateFlags flags{};
    if (texture_type == VideoCore::TextureType::CubeMap) {
        flags |= vk::ImageCreateFlagBits::eCubeCompatible;
    }
    if (has_image_params) {
        flags = image_create_flags;
    } else if (is_mutable) {
        flags |= vk::ImageCreateFlagBits::eMutableFormat;
    }
    const vk::ImageUsageFlags usage = has_image_params ? image_usage : traits.usage;

    const bool res_scale_modified = res_scale != new_scale;
    if (res_scale_modified && new_scale > 1) {
        res_scale = new_scale;

        handles[Type::Scaled].Create(GetScaledWidth(), GetScaledHeight(), levels, texture_type,
                                     traits.native, vk::SampleCountFlagBits::e1, usage,
                                     flags, traits.aspect, image_format_list, DebugName(true));
        current = Type::Scaled;

        handles[Type::Copy].Destroy();

        runtime.renderpass_cache.EndRendering(RenderPassFlushReason::Scale);
        scheduler.Record(
            [raw_images = std::array{Image()}, aspect = traits.aspect](vk::CommandBuffer cmdbuf) {
                std::array<vk::ImageMemoryBarrier, 1> barriers;
                MakeInitBarriers(aspect, 1, raw_images, barriers);
                cmdbuf.pipelineBarrier(vk::PipelineStageFlagBits::eTopOfPipe,
                                       vk::PipelineStageFlagBits::eTopOfPipe,
                                       vk::DependencyFlagBits::eByRegion, {}, {}, barriers);
            });

        for (u32 level = 0; level < levels; level++) {
            const VideoCore::TextureBlit blit = {
                .src_level = level,
                .dst_level = level,
                .src_rect = GetRect(level),
                .dst_rect = GetScaledRect(level),
            };
            BlitScale(blit, true);
        }
    }

    if ((res_scale_modified || sample_count != new_sample_count) && new_sample_count > 1) {
        sample_count = new_sample_count;
        msaa_resolve_dirty = false;
        handles[Type::MultiSampled].Create(
            GetScaledWidth(), GetScaledHeight(), levels, texture_type, traits.native,
            vk::SampleCountFlagBits(sample_count), usage, flags, traits.aspect,
            image_format_list, DebugName(res_scale != 1, false, sample_count));

        // The multi-sampled image is just a transient image that is almost always immediately
        // resolved into the current image, and should not be representative of the entire surface!
        //
        // current = Type::MultiSampled;

        runtime.renderpass_cache.EndRendering(RenderPassFlushReason::Scale);
        scheduler.Record([raw_images = std::array{Image(Type::MultiSampled)},
                          aspect = traits.aspect](vk::CommandBuffer cmdbuf) {
            std::array<vk::ImageMemoryBarrier, 1> barriers;
            MakeInitBarriers(aspect, 1, raw_images, barriers);
            cmdbuf.pipelineBarrier(vk::PipelineStageFlagBits::eTopOfPipe,
                                   vk::PipelineStageFlagBits::eTopOfPipe,
                                   vk::DependencyFlagBits::eByRegion, {}, {}, barriers);
        });
    }
}

u32 Surface::GetInternalBytesPerPixel() const {
    // Request 5 bytes for D24S8 as well because we can use the
    // extra space when deinterleaving the data during upload
    if (traits.native == vk::Format::eD24UnormS8Uint) {
        return 5;
    }

    return vk::blockSize(traits.native);
}

vk::AccessFlags Surface::AccessFlags() const noexcept {
    const bool is_color = static_cast<bool>(Aspect() & vk::ImageAspectFlagBits::eColor);
    const vk::AccessFlags attachment_flags =
        is_color
            ? vk::AccessFlagBits::eColorAttachmentRead | vk::AccessFlagBits::eColorAttachmentWrite
            : vk::AccessFlagBits::eDepthStencilAttachmentRead |
                  vk::AccessFlagBits::eDepthStencilAttachmentWrite;

    return vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eTransferRead |
           vk::AccessFlagBits::eTransferWrite |
           (is_framebuffer ? attachment_flags : vk::AccessFlagBits::eNone) |
           (is_storage ? vk::AccessFlagBits::eShaderWrite : vk::AccessFlagBits::eNone);
}

vk::PipelineStageFlags Surface::PipelineStageFlags() const noexcept {
    const bool is_color = static_cast<bool>(Aspect() & vk::ImageAspectFlagBits::eColor);
    const vk::PipelineStageFlags attachment_flags =
        is_color ? vk::PipelineStageFlagBits::eColorAttachmentOutput
                 : vk::PipelineStageFlagBits::eEarlyFragmentTests |
                       vk::PipelineStageFlagBits::eLateFragmentTests;

    return vk::PipelineStageFlagBits::eTransfer | vk::PipelineStageFlagBits::eFragmentShader |
           (is_framebuffer ? attachment_flags : vk::PipelineStageFlagBits::eNone) |
           (is_storage ? vk::PipelineStageFlagBits::eComputeShader
                       : vk::PipelineStageFlagBits::eNone);
}

void TextureRuntime::NoteStorageUse(PAddr addr, u32 width, u32 height, bool r32_view) {
    static constexpr std::size_t MaxStorageUses = 64;
    const StorageUse use{addr, width, height};
    if (r32_view) {
        if (std::find(storage_r32_uses.begin(), storage_r32_uses.end(), use) ==
            storage_r32_uses.end()) {
            if (storage_r32_uses.size() >= MaxStorageUses) {
                storage_r32_uses.erase(storage_r32_uses.begin());
            }
            storage_r32_uses.push_back(use);
        }
    }
    if (std::find(storage_uses.begin(), storage_uses.end(), use) == storage_uses.end()) {
        if (storage_uses.size() >= MaxStorageUses) {
            storage_uses.erase(storage_uses.begin());
        }
        storage_uses.push_back(use);
    }
}

bool TextureRuntime::HadStorageUse(PAddr addr, u32 width, u32 height, bool r32_view) const {
    const StorageUse use{addr, width, height};
    if (r32_view) {
        return std::find(storage_r32_uses.begin(), storage_r32_uses.end(), use) !=
               storage_r32_uses.end();
    }
    return std::find(storage_uses.begin(), storage_uses.end(), use) != storage_uses.end();
}

bool Surface::MakeStorageCapable(bool r32_view) {
    if (!has_image_params || !traits.storage_support ||
        traits.native != vk::Format::eR8G8B8A8Unorm) {
        return false;
    }
    if (has_storage_usage && (!r32_view || has_r32_view)) {
        return true;
    }

    FlushPendingClear();
    runtime.renderpass_cache.EndRendering(RenderPassFlushReason::StorageUpgrade);
    // Preserve any unresolved MSAA writes before replacing the MSAA image.
    if (sample_count > 1 && msaa_resolve_dirty &&
        Aspect() == vk::ImageAspectFlagBits::eColor) {
        runtime.blit_helper.ResolveTexture(*this);
    }

    const vk::ImageUsageFlags new_usage = image_usage | vk::ImageUsageFlagBits::eStorage;
    const vk::ImageCreateFlags new_flags =
        image_create_flags | (r32_view ? vk::ImageCreateFlagBits::eMutableFormat
                                       : vk::ImageCreateFlags{});
    const bool new_format_list =
        image_format_list || (r32_view && instance.IsImageFormatListSupported());

    struct PendingImage {
        explicit PendingImage(const Instance& inst) : fresh(inst) {}
        PendingImage(PendingImage&&) noexcept = default;
        PendingImage& operator=(PendingImage&&) noexcept = default;
        Type type{};
        Handle fresh;
        vk::Image old_image{};
        bool copy_contents{};
        u32 width{};
        u32 height{};
        u32 levels{};
        u32 layers{};
    };
    std::vector<PendingImage> pending;
    std::vector<Handle> old_handles;

    for (const Type type : {Type::Base, Type::Scaled, Type::MultiSampled}) {
        Handle& old = handles[type];
        if (!old) {
            continue;
        }
        old_handles.push_back(Handle{instance});
        // Move the old handle into the retirement list so fresh can be created safely.
        old_handles.back() = std::move(old);
        Handle& moved_old = old_handles.back();

        pending.emplace_back(instance);
        PendingImage& item = pending.back();
        item.type = type;
        item.old_image = moved_old.image;
        item.width = moved_old.width;
        item.height = moved_old.height;
        item.levels = moved_old.levels;
        item.layers = moved_old.layers;
        item.copy_contents = type != Type::MultiSampled;
        const auto samples = type == Type::MultiSampled
                                 ? vk::SampleCountFlagBits(sample_count)
                                 : vk::SampleCountFlagBits::e1;
        item.fresh.Create(moved_old.width, moved_old.height, moved_old.levels, texture_type,
                          traits.native, samples, new_usage, new_flags, traits.aspect,
                          new_format_list, DebugName(type == Type::Scaled));
    }

    if (pending.empty()) {
        // An invalid/no-image surface should not reach here.
        return false;
    }

    for (auto& item : pending) {
        const vk::Image old_image = item.old_image;
        const vk::Image fresh_image = item.fresh.image;
        const bool copy_contents = item.copy_contents;
        const u32 item_width = item.width;
        const u32 item_height = item.height;
        const u32 item_levels = item.levels;
        const u32 item_layers = item.layers;
        scheduler.Record([aspect = traits.aspect, old_image, fresh_image, copy_contents,
                          item_width, item_height, item_levels,
                          item_layers](vk::CommandBuffer cmdbuf) {
            const vk::ImageSubresourceRange range = {
                .aspectMask = aspect,
                .baseMipLevel = 0,
                .levelCount = item_levels,
                .baseArrayLayer = 0,
                .layerCount = item_layers,
            };
            const vk::ImageMemoryBarrier pre_old = {
                .srcAccessMask = vk::AccessFlagBits::eShaderRead |
                                 vk::AccessFlagBits::eShaderWrite |
                                 vk::AccessFlagBits::eTransferRead |
                                 vk::AccessFlagBits::eTransferWrite |
                                 vk::AccessFlagBits::eColorAttachmentRead |
                                 vk::AccessFlagBits::eColorAttachmentWrite |
                                 vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite,
                .dstAccessMask = vk::AccessFlagBits::eTransferRead,
                .oldLayout = vk::ImageLayout::eGeneral,
                .newLayout = vk::ImageLayout::eTransferSrcOptimal,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = old_image,
                .subresourceRange = range,
            };
            const vk::ImageMemoryBarrier pre_new = {
                .srcAccessMask = vk::AccessFlagBits::eNone,
                .dstAccessMask = vk::AccessFlagBits::eTransferWrite,
                .oldLayout = vk::ImageLayout::eUndefined,
                .newLayout = vk::ImageLayout::eTransferDstOptimal,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = fresh_image,
                .subresourceRange = range,
            };
            const vk::ImageMemoryBarrier post_new = {
                .srcAccessMask = vk::AccessFlagBits::eTransferWrite,
                .dstAccessMask = vk::AccessFlagBits::eShaderRead |
                                 vk::AccessFlagBits::eShaderWrite |
                                 vk::AccessFlagBits::eTransferRead |
                                 vk::AccessFlagBits::eTransferWrite |
                                 vk::AccessFlagBits::eColorAttachmentRead |
                                 vk::AccessFlagBits::eColorAttachmentWrite,
                .oldLayout = vk::ImageLayout::eTransferDstOptimal,
                .newLayout = vk::ImageLayout::eGeneral,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = fresh_image,
                .subresourceRange = range,
            };
            std::array<vk::ImageMemoryBarrier, 2> pre_barriers = {pre_old, pre_new};
            if (!copy_contents) {
                pre_barriers = {pre_new};
            }
            cmdbuf.pipelineBarrier(
                vk::PipelineStageFlagBits::eAllCommands, vk::PipelineStageFlagBits::eTransfer,
                vk::DependencyFlagBits::eByRegion, {}, {}, pre_barriers);
            if (copy_contents) {
                std::vector<vk::ImageCopy> copies;
                copies.reserve(item_levels);
                for (u32 level = 0; level < item_levels; level++) {
                    const vk::ImageSubresourceLayers subresource = {
                        .aspectMask = aspect,
                        .mipLevel = level,
                        .baseArrayLayer = 0,
                        .layerCount = item_layers,
                    };
                    copies.push_back(vk::ImageCopy{
                        .srcSubresource = subresource,
                        .srcOffset = {0, 0, 0},
                        .dstSubresource = subresource,
                        .dstOffset = {0, 0, 0},
                        .extent = {std::max(item_width >> level, 1u),
                                   std::max(item_height >> level, 1u), 1},
                    });
                }
                cmdbuf.copyImage(old_image, vk::ImageLayout::eTransferSrcOptimal, fresh_image,
                                 vk::ImageLayout::eTransferDstOptimal, copies);
            }
            cmdbuf.pipelineBarrier(
                vk::PipelineStageFlagBits::eTransfer,
                vk::PipelineStageFlagBits::eAllCommands, vk::DependencyFlagBits::eByRegion, {},
                {}, post_new);
        });
    }
    scheduler.Finish();

    handles[Type::Copy].Destroy();
    for (auto& item : pending) {
        handles[item.type] = std::move(item.fresh);
    }
    old_handles.clear();

    image_usage = new_usage;
    image_create_flags = new_flags;
    image_format_list = new_format_list;
    has_storage_usage = true;
    has_r32_view = has_r32_view || r32_view;
    image_generation++;
    runtime.NoteStorageUse(addr, width, height, r32_view);
    LOG_INFO(Render_Vulkan, "Surface {}x{} @{:08X} upgraded to storage usage (r32={})", width,
             height, addr, r32_view);
    return true;
}

vk::ImageView Surface::CopyImageView() noexcept {
    FlushPendingClear();
    auto& copy_handle = handles[Type::Copy];
    vk::ImageLayout copy_layout = vk::ImageLayout::eGeneral;
    if (!copy_handle) {
        vk::ImageCreateFlags flags{};
        if (texture_type == VideoCore::TextureType::CubeMap) {
            flags |= vk::ImageCreateFlagBits::eCubeCompatible;
        }
        copy_handle.Create(GetScaledWidth(), GetScaledHeight(), levels, texture_type, traits.native,
                           vk::SampleCountFlagBits::e1,
                           has_image_params ? image_usage : traits.usage,
                           has_image_params ? image_create_flags : flags, traits.aspect,
                           has_image_params ? image_format_list : false);
        copy_layout = vk::ImageLayout::eUndefined;
    }

    runtime.renderpass_cache.EndRendering(RenderPassFlushReason::ImageChange);

    const RecordParams params = {
        .aspect = Aspect(),
        .pipeline_flags = PipelineStageFlags(),
        .src_access = AccessFlags(),
        .src_image = Image(),
        .dst_image = copy_handle.image,
    };

    scheduler.Record([params, copy_layout, levels = this->levels, width = GetScaledWidth(),
                      height = GetScaledHeight()](vk::CommandBuffer cmdbuf) {
        std::array pre_barriers = {
            vk::ImageMemoryBarrier{
                .srcAccessMask = vk::AccessFlagBits::eColorAttachmentWrite,
                .dstAccessMask = vk::AccessFlagBits::eTransferRead,
                .oldLayout = vk::ImageLayout::eGeneral,
                .newLayout = vk::ImageLayout::eTransferSrcOptimal,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = params.src_image,
                .subresourceRange = MakeSubresourceRange(params.aspect, 0, levels),
            },
            vk::ImageMemoryBarrier{
                .srcAccessMask = vk::AccessFlagBits::eShaderRead,
                .dstAccessMask = vk::AccessFlagBits::eTransferWrite,
                .oldLayout = copy_layout,
                .newLayout = vk::ImageLayout::eTransferDstOptimal,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = params.dst_image,
                .subresourceRange = MakeSubresourceRange(params.aspect, 0, levels),
            },
        };
        std::array post_barriers = {
            vk::ImageMemoryBarrier{
                .srcAccessMask = vk::AccessFlagBits::eTransferRead,
                .dstAccessMask = vk::AccessFlagBits::eColorAttachmentWrite,
                .oldLayout = vk::ImageLayout::eTransferSrcOptimal,
                .newLayout = vk::ImageLayout::eGeneral,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = params.src_image,
                .subresourceRange = MakeSubresourceRange(params.aspect, 0, levels),
            },
            vk::ImageMemoryBarrier{
                .srcAccessMask = vk::AccessFlagBits::eTransferWrite,
                .dstAccessMask = vk::AccessFlagBits::eShaderRead,
                .oldLayout = vk::ImageLayout::eTransferDstOptimal,
                .newLayout = vk::ImageLayout::eGeneral,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = params.dst_image,
                .subresourceRange = MakeSubresourceRange(params.aspect, 0, levels),
            },
        };

        boost::container::small_vector<vk::ImageCopy, 3> image_copies;
        for (u32 level = 0; level < levels; level++) {
            image_copies.push_back(vk::ImageCopy{
                .srcSubresource{
                    .aspectMask = vk::ImageAspectFlagBits::eColor,
                    .mipLevel = level,
                    .baseArrayLayer = 0,
                    .layerCount = 1,
                },
                .srcOffset = {0, 0, 0},
                .dstSubresource{
                    .aspectMask = vk::ImageAspectFlagBits::eColor,
                    .mipLevel = level,
                    .baseArrayLayer = 0,
                    .layerCount = 1,
                },
                .dstOffset = {0, 0, 0},
                .extent = {width >> level, height >> level, 1},
            });
        }

        cmdbuf.pipelineBarrier(params.pipeline_flags, vk::PipelineStageFlagBits::eTransfer,
                               vk::DependencyFlagBits::eByRegion, {}, {}, pre_barriers);

        cmdbuf.copyImage(params.src_image, vk::ImageLayout::eTransferSrcOptimal, params.dst_image,
                         vk::ImageLayout::eTransferDstOptimal, image_copies);

        cmdbuf.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, params.pipeline_flags,
                               vk::DependencyFlagBits::eByRegion, {}, {}, post_barriers);
    });

    return copy_handle.image_views[ViewType::Sample];
}

vk::ClearValue Surface::PendingClearValue() const noexcept {
    return MakeVulkanClearValue(pending_clear_value);
}

void Surface::FlushPendingClear() noexcept {
    if (!has_pending_clear) {
        return;
    }
    ++runtime.diagnostics.pending_clear_flushed;
    has_pending_clear = false;
    const VideoCore::ClearValue clear = pending_clear_value;
    runtime.renderpass_cache.EndRendering(RenderPassFlushReason::ClearTarget);

    const vk::ImageAspectFlags aspect = Aspect();
    const vk::Image image = Image();
    const vk::PipelineStageFlags pipeline_flags = PipelineStageFlags();
    const vk::AccessFlags access_flags = AccessFlags();
    scheduler.Record([aspect, image, pipeline_flags, access_flags, clear](
                         vk::CommandBuffer cmdbuf) {
        const vk::ImageSubresourceRange range{
            .aspectMask = aspect,
            .baseMipLevel = 0,
            .levelCount = 1,
            .baseArrayLayer = 0,
            .layerCount = 1,
        };
        const vk::ImageMemoryBarrier pre_barrier{
            .srcAccessMask = access_flags,
            .dstAccessMask = vk::AccessFlagBits::eTransferWrite,
            .oldLayout = vk::ImageLayout::eGeneral,
            .newLayout = vk::ImageLayout::eTransferDstOptimal,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = image,
            .subresourceRange = range,
        };
        const vk::ImageMemoryBarrier post_barrier{
            .srcAccessMask = vk::AccessFlagBits::eTransferWrite,
            .dstAccessMask = access_flags,
            .oldLayout = vk::ImageLayout::eTransferDstOptimal,
            .newLayout = vk::ImageLayout::eGeneral,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = image,
            .subresourceRange = range,
        };
        cmdbuf.pipelineBarrier(pipeline_flags, vk::PipelineStageFlagBits::eTransfer,
                               vk::DependencyFlagBits::eByRegion, {}, {}, pre_barrier);
        if (aspect & vk::ImageAspectFlagBits::eColor) {
            cmdbuf.clearColorImage(image, vk::ImageLayout::eTransferDstOptimal,
                                   MakeClearColorValue(clear.color), range);
        } else {
            cmdbuf.clearDepthStencilImage(image, vk::ImageLayout::eTransferDstOptimal,
                                          MakeClearDepthStencilValue(clear), range);
        }
        cmdbuf.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, pipeline_flags,
                               vk::DependencyFlagBits::eByRegion, {}, {}, post_barrier);
    });
}

vk::ImageView Surface::ImageView(ViewType view_type, Type type, bool flush_pending) noexcept {
    if (flush_pending) {
        FlushPendingClear();
    }
    if (view_type == ViewType::Storage) {
        ASSERT_MSG(traits.storage_support,
                   "Creating a storage-view for format({}) which doesn't have storage-support!",
                   vk::to_string(traits.native));
        if (MakeStorageCapable(true) == false) {
            return {};
        }
        is_storage = true;
    }

    auto& handle = handles[type == Type::Current ? current : type];
    if (auto image_view = handle.image_views[view_type]) {
        return image_view;
    }

    auto aspect = traits.aspect;
    if (view_type == ViewType::Depth || view_type == ViewType::Stencil) {
        ASSERT(this->type == SurfaceType::DepthStencil);
        aspect = view_type == ViewType::Depth ? vk::ImageAspectFlagBits::eDepth
                                              : vk::ImageAspectFlagBits::eStencil;
    }

    const vk::ImageViewCreateInfo view_info = {
        .image = handle.image,
        .viewType = vk::ImageViewType::e2D,
        .format = view_type == ViewType::Storage ? vk::Format::eR32Uint : traits.native,
        .subresourceRange{
            .aspectMask = aspect,
            .baseMipLevel = 0,
            .levelCount = (view_type == ViewType::Mip0 || view_type == ViewType::Storage)
                              ? 1u
                              : VK_REMAINING_MIP_LEVELS,
            .baseArrayLayer = 0,
            .layerCount = VK_REMAINING_ARRAY_LAYERS,
        },
    };
    handle.image_views[view_type] = instance.GetDevice().createImageView(view_info);
    return handle.image_views[view_type];
}

vk::Framebuffer Surface::Framebuffer(Type type) noexcept {
    type = (type == Type::Current) ? current : type;
    auto& handle = handles[type];
    if (handle.framebuffer) {
        return handle.framebuffer;
    }

    const bool is_depth =
        this->type == SurfaceType::Depth || this->type == SurfaceType::DepthStencil;
    const auto color_format = is_depth ? PixelFormat::Invalid : pixel_format;
    const auto depth_format = is_depth ? pixel_format : PixelFormat::Invalid;

    boost::container::small_vector<vk::ImageView, 2> image_views;
    if (sample_count > 1) {
        // Main surface + MSAA surface
        image_views.emplace_back(ImageView(ViewType::Mip0, current));
        image_views.emplace_back(ImageView(ViewType::Mip0, Type::MultiSampled));
    } else {
        image_views.emplace_back(ImageView(ViewType::Mip0, type));
    }

    const vk::FramebufferCreateInfo framebuffer_info = {
        .renderPass =
            runtime.renderpass_cache.GetRenderpass(color_format, depth_format, false, sample_count),
        .attachmentCount = static_cast<u32>(image_views.size()),
        .pAttachments = image_views.data(),
        .width = handle.width,
        .height = handle.height,
        .layers = handle.layers,
    };
    handle.framebuffer = instance.GetDevice().createFramebuffer(framebuffer_info);
    return handle.framebuffer;
}

void Surface::BlitScale(const VideoCore::TextureBlit& blit, bool up_scale) {
    ++runtime.diagnostics.blit_scale_calls;
    FlushPendingClear();
    const bool is_depth_stencil = pixel_format == PixelFormat::D24S8;
    if (is_depth_stencil && !traits.blit_support) {
        LOG_WARNING(Render_Vulkan, "Depth scale unsupported by hardware");
        return;
    }

    const auto src_type = up_scale ? Type::Base : Type::Scaled;
    const auto dst_type = up_scale ? Type::Scaled : Type::Base;

    scheduler.Record([src_image = Image(src_type), aspect = Aspect(), filter = vk::Filter::eNearest,
                      dst_image = Image(dst_type), blit](vk::CommandBuffer render_cmdbuf) {
        const std::array source_offsets = {
            vk::Offset3D{static_cast<s32>(blit.src_rect.left),
                         static_cast<s32>(blit.src_rect.bottom), 0},
            vk::Offset3D{static_cast<s32>(blit.src_rect.right), static_cast<s32>(blit.src_rect.top),
                         1},
        };

        const std::array dest_offsets = {
            vk::Offset3D{static_cast<s32>(blit.dst_rect.left),
                         static_cast<s32>(blit.dst_rect.bottom), 0},
            vk::Offset3D{static_cast<s32>(blit.dst_rect.right), static_cast<s32>(blit.dst_rect.top),
                         1},
        };

        const vk::ImageBlit blit_area = {
            .srcSubresource{
                .aspectMask = aspect,
                .mipLevel = blit.src_level,
                .baseArrayLayer = blit.src_layer,
                .layerCount = 1,
            },
            .srcOffsets = source_offsets,
            .dstSubresource{
                .aspectMask = aspect,
                .mipLevel = blit.dst_level,
                .baseArrayLayer = blit.dst_layer,
                .layerCount = 1,
            },
            .dstOffsets = dest_offsets,
        };

        const std::array read_barriers = {
            vk::ImageMemoryBarrier{
                .srcAccessMask = vk::AccessFlagBits::eMemoryWrite,
                .dstAccessMask = vk::AccessFlagBits::eTransferRead,
                .oldLayout = vk::ImageLayout::eGeneral,
                .newLayout = vk::ImageLayout::eTransferSrcOptimal,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = src_image,
                .subresourceRange = MakeSubresourceRange(aspect, blit.src_level),
            },
            vk::ImageMemoryBarrier{
                .srcAccessMask = vk::AccessFlagBits::eShaderRead |
                                 vk::AccessFlagBits::eDepthStencilAttachmentRead |
                                 vk::AccessFlagBits::eColorAttachmentRead |
                                 vk::AccessFlagBits::eTransferRead,
                .dstAccessMask = vk::AccessFlagBits::eTransferWrite,
                .oldLayout = vk::ImageLayout::eGeneral,
                .newLayout = vk::ImageLayout::eTransferDstOptimal,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = dst_image,
                .subresourceRange = MakeSubresourceRange(aspect, blit.dst_level),
            },
        };
        const std::array write_barriers = {
            vk::ImageMemoryBarrier{
                .srcAccessMask = vk::AccessFlagBits::eNone,
                .dstAccessMask = vk::AccessFlagBits::eMemoryWrite | vk::AccessFlagBits::eMemoryRead,
                .oldLayout = vk::ImageLayout::eTransferSrcOptimal,
                .newLayout = vk::ImageLayout::eGeneral,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = src_image,
                .subresourceRange = MakeSubresourceRange(aspect, blit.src_level),
            },
            vk::ImageMemoryBarrier{
                .srcAccessMask = vk::AccessFlagBits::eTransferWrite,
                .dstAccessMask = vk::AccessFlagBits::eMemoryWrite | vk::AccessFlagBits::eMemoryRead,
                .oldLayout = vk::ImageLayout::eTransferDstOptimal,
                .newLayout = vk::ImageLayout::eGeneral,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = dst_image,
                .subresourceRange = MakeSubresourceRange(aspect, blit.dst_level),
            },
        };

        render_cmdbuf.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
                                      vk::PipelineStageFlagBits::eTransfer,
                                      vk::DependencyFlagBits::eByRegion, {}, {}, read_barriers);

        render_cmdbuf.blitImage(src_image, vk::ImageLayout::eTransferSrcOptimal, dst_image,
                                vk::ImageLayout::eTransferDstOptimal, blit_area, filter);

        render_cmdbuf.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
                                      vk::PipelineStageFlagBits::eAllCommands,
                                      vk::DependencyFlagBits::eByRegion, {}, {}, write_barriers);
    });
}

Framebuffer::Framebuffer(TextureRuntime& runtime, const VideoCore::FramebufferParams& params,
                         Surface* color, Surface* depth)
    : VideoCore::FramebufferParams{params}, instance{runtime.GetInstance()},
      res_scale{color ? color->res_scale : (depth ? depth->res_scale : 1u)},
      sample_count{color ? color->sample_count : (depth ? depth->sample_count : u8(1u))} {
    auto& renderpass_cache = runtime.GetRenderpassCache();
    if (color) {
        color_usage = color->image_usage;
        color_create_flags = color->image_create_flags;
        color_levels = color->levels;
    }
    if (depth) {
        depth_usage = depth->image_usage;
        depth_create_flags = depth->image_create_flags;
        depth_levels = depth->levels;
    }
    if (shadow_rendering && !color) {
        return;
    }

    width = height = std::numeric_limits<u32>::max();

    u32 num_attachments{};
    std::array<vk::ImageView, 4> attachments;

    const auto prepare = [&](u32 index, Surface* surface) {
        const auto extent = surface->RealExtent();
        width = std::min(width, extent.width);
        height = std::min(height, extent.height);
        formats[index] = surface->pixel_format;
        images[index] = surface->Image();
        aspects[index] = surface->Aspect();
        image_views[index] = surface->FramebufferView();
    };

    if (shadow_rendering) {
        const auto extent = color->RealExtent();
        width = extent.width;
        height = extent.height;
        render_pass = renderpass_cache.GetRenderpass(PixelFormat::Invalid, PixelFormat::Invalid,
                                                     false, sample_count);
        image_views[0] = color->StorageView();
        images[0] = color->Image();
        aspects[0] = vk::ImageAspectFlagBits::eColor;
    } else {
        if (color) {
            prepare(0, color);
            attachments[num_attachments++] = image_views[0];
        }
        if (depth) {
            prepare(1, depth);
            attachments[num_attachments++] = image_views[1];
        }

        // MSAA attachments
        if (sample_count > 1) {
            if (color) {
                images[2] = color->Image(Type::MultiSampled);
                image_views[2] = color->ImageView(ViewType::Mip0, Type::MultiSampled, false);
                aspects[2] = color->Aspect();
                attachments[num_attachments++] = image_views[2];
            }
            if (depth) {
                images[3] = depth->Image(Type::MultiSampled);
                image_views[3] = depth->ImageView(ViewType::Mip0, Type::MultiSampled, false);
                aspects[3] = depth->Aspect();
                attachments[num_attachments++] = image_views[3];
            }
        }
        render_pass = renderpass_cache.GetRenderpass(formats[0], formats[1], false, sample_count);
    }

    const vk::FramebufferCreateInfo framebuffer_info = {
        .renderPass = render_pass,
        .attachmentCount = num_attachments,
        .pAttachments = attachments.data(),
        .width = width,
        .height = height,
        .layers = 1,
    };
    framebuffer = instance.GetDevice().createFramebuffer(framebuffer_info);
}

Framebuffer::~Framebuffer() {
    if (framebuffer) {
        instance.GetDevice().destroyFramebuffer(framebuffer);
    }
}

Sampler::Sampler(TextureRuntime& runtime, const VideoCore::SamplerParams& params) {
    using TextureConfig = VideoCore::SamplerParams::TextureConfig;

    const Instance& instance = runtime.GetInstance();
    const bool use_border_color =
        instance.IsCustomBorderColorSupported() && (params.wrap_s == TextureConfig::ClampToBorder ||
                                                    params.wrap_t == TextureConfig::ClampToBorder);

    const auto color = PicaToVK::ColorRGBA8(params.border_color);
    const vk::SamplerCustomBorderColorCreateInfoEXT border_color_info = {
        .customBorderColor = MakeClearColorValue(color),
        .format = vk::Format::eUndefined,
    };

    const vk::Filter mag_filter = PicaToVK::TextureFilterMode(params.mag_filter);
    const vk::Filter min_filter = PicaToVK::TextureFilterMode(params.min_filter);
    const vk::SamplerMipmapMode mipmap_mode = PicaToVK::TextureMipFilterMode(params.mip_filter);
    const vk::SamplerAddressMode wrap_u = PicaToVK::WrapMode(params.wrap_s);
    const vk::SamplerAddressMode wrap_v = PicaToVK::WrapMode(params.wrap_t);
    const float lod_min = static_cast<float>(params.lod_min);
    const float lod_max = static_cast<float>(params.lod_max);

    // Do not apply anisotropic filtering if nearest filtering is used at all, as drivers
    // are only recommended (not enforced) to follow the mag/min filter in such cases.
    // Adreno drivers are an example of this, as they force linear filtering when using
    // anisotropic filtering.
    const bool use_anisotropy = instance.IsAnisotropicFilteringSupported() &&
                                mag_filter == vk::Filter::eLinear &&
                                min_filter == vk::Filter::eLinear;

    const vk::SamplerCreateInfo sampler_info = {
        .pNext = use_border_color ? &border_color_info : nullptr,
        .magFilter = mag_filter,
        .minFilter = min_filter,
        .mipmapMode = mipmap_mode,
        .addressModeU = wrap_u,
        .addressModeV = wrap_v,
        .mipLodBias = 0,
        .anisotropyEnable = use_anisotropy,
        .maxAnisotropy = use_anisotropy ? instance.MaxSamplerAnisotropy() : 1.0f,
        .compareEnable = false,
        .compareOp = vk::CompareOp::eAlways,
        .minLod = lod_min,
        .maxLod = lod_max,
        .borderColor =
            use_border_color ? vk::BorderColor::eFloatCustomEXT : vk::BorderColor::eIntOpaqueBlack,
        .unnormalizedCoordinates = false,
    };
    sampler = instance.GetDevice().createSamplerUnique(sampler_info);
}

Sampler::~Sampler() = default;

DebugScope::DebugScope(TextureRuntime& runtime, Common::Vec4f color, std::string_view label)
    : scheduler{runtime.GetScheduler()},
      has_debug_tool{runtime.GetInstance().HasDebuggingToolAttached()} {
    if (!has_debug_tool) {
        return;
    }
    scheduler.Record([color, label = std::string(label)](vk::CommandBuffer cmdbuf) {
        const vk::DebugUtilsLabelEXT debug_label = {
            .pLabelName = label.data(),
            .color = std::array{color[0], color[1], color[2], color[3]},
        };
        cmdbuf.beginDebugUtilsLabelEXT(debug_label);
    });
}

DebugScope::~DebugScope() {
    if (!has_debug_tool) {
        return;
    }
    scheduler.Record([](vk::CommandBuffer cmdbuf) { cmdbuf.endDebugUtilsLabelEXT(); });
}

} // namespace Vulkan
