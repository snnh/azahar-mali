// Copyright 2023-2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#include <cmath>

#include "common/assert.h"
#include "common/logging/log.h"
#include "common/memory_detect.h"
#include "common/microprofile.h"
#include "common/settings.h"
#include "core/core.h"
#include "core/frame_waits.h"
#include "core/frontend/emu_window.h"
#include "video_core/gpu.h"
#include "video_core/pica/pica_core.h"
#include "video_core/renderer_vulkan/renderer_vulkan.h"
#include "video_core/renderer_vulkan/vk_memory_util.h"
#include "video_core/renderer_vulkan/vk_shader_util.h"
#include "video_core/swinir_upscaler.h"

#include "video_core/host_shaders/vulkan_present_anaglyph_frag.h"
#include "video_core/host_shaders/vulkan_present_frag.h"
#include "video_core/host_shaders/vulkan_present_fsr_frag.h"
#include "video_core/host_shaders/vulkan_present_interlaced_frag.h"
#include "video_core/host_shaders/vulkan_present_vert.h"

#include "video_core/host_shaders/vulkan_cursor_frag.h"
#include "video_core/host_shaders/vulkan_cursor_vert.h"

#include <vk_mem_alloc.h>
#if defined(__APPLE__) && !defined(HAVE_LIBRETRO)
#include "common/apple_utils.h"
#endif

#ifdef ENABLE_SDL2
#include <SDL.h>
#endif

MICROPROFILE_DEFINE(Vulkan_RenderFrame, "Vulkan", "Render Frame", MP_RGB(128, 128, 64));

namespace Vulkan {

struct ScreenRectVertex {
    ScreenRectVertex() = default;
    ScreenRectVertex(float x, float y, float u, float v)
        : position{Common::MakeVec(x, y)}, tex_coord{Common::MakeVec(u, v)} {}

    Common::Vec2f position;
    Common::Vec2f tex_coord;
};

constexpr u32 VERTEX_BUFFER_SIZE = sizeof(ScreenRectVertex) * 8192;

constexpr std::array<f32, 4 * 4> MakeOrthographicMatrix(u32 width, u32 height) {
    // clang-format off
    return { 2.f / width, 0.f,         0.f, -1.f,
            0.f,         2.f / height, 0.f, -1.f,
            0.f,         0.f,          1.f,  0.f,
            0.f,         0.f,          0.f,  1.f};
    // clang-format on
}

constexpr static std::array<vk::DescriptorSetLayoutBinding, 1> PRESENT_BINDINGS = {{
    {0, vk::DescriptorType::eCombinedImageSampler, 3, vk::ShaderStageFlagBits::eFragment},
}};

namespace {
static bool IsLowRefreshRate() {
#if (defined(__APPLE__) || defined(ENABLE_SDL2)) && !defined(HAVE_LIBRETRO)
    if (!Settings::values.use_display_refresh_rate_detection) {
        LOG_INFO(Render_Vulkan, "Refresh rate detection is currently disabled via settings");
        return false;
    }
#ifdef __APPLE__
    // Apple's low power mode sometimes limits applications to 30fps without changing the refresh
    // rate, meaning the above code doesn't catch it.
    if (AppleUtils::IsLowPowerModeEnabled()) {
        LOG_WARNING(Render_Vulkan, "Apple's low power mode is enabled, assuming low application "
                                   "framerate. FIFO will be disabled");
        return true;
    }

    const auto cur_refresh_rate = AppleUtils::GetRefreshRate();
#elif defined(ENABLE_SDL2)
    if (SDL_WasInit(SDL_INIT_VIDEO) == 0) {
        LOG_ERROR(Render_Vulkan, "Attempted to check refresh rate via SDL, but failed because "
                                 "SDL_INIT_VIDEO wasn't initialized");
        return false;
    }

    SDL_DisplayMode cur_display_mode;
    SDL_GetCurrentDisplayMode(0, &cur_display_mode); // TODO: Multimonitor handling. -OS

    const auto cur_refresh_rate = cur_display_mode.refresh_rate;
#endif // ENABLE_SDL2

    if (cur_refresh_rate < SCREEN_REFRESH_RATE) {
        LOG_WARNING(Render_Vulkan,
                    "Detected refresh rate lower than the emulated 3DS screen: {}hz. FIFO will "
                    "be disabled",
                    cur_refresh_rate);
        return true;
    } else {
        LOG_INFO(Render_Vulkan, "Refresh rate is above emulated 3DS screen: {}hz. Good.",
                 cur_refresh_rate);
    }
#endif // (defined(__APPLE__) || defined(ENABLE_SDL2)) && !defined(HAVE_LIBRETRO)

    // We have no available method of checking refresh rate. Just assume that everything is fine :)
    return false;
}

std::vector<u8> DownsampleScreenRGBA(const u8* raw, u32 src_w, u32 src_h, vk::Format format,
                                    u32 width, u32 height) {
    const auto bytes_per_pixel =
        format == vk::Format::eB8G8R8Unorm ? std::size_t{3} : std::size_t{4};
    const auto read_rgb = [&](u32 x, u32 y, f32& r, f32& g, f32& b) {
        const u8* src = raw + (static_cast<std::size_t>(y) * src_w + x) * bytes_per_pixel;
        if (format == vk::Format::eR8G8B8A8Unorm) {
            r = src[0];
            g = src[1];
            b = src[2];
        } else {
            r = src[2];
            g = src[1];
            b = src[0];
        }
    };

    std::vector<u8> rgba(static_cast<std::size_t>(width) * height * 4);
    if (src_w == width && src_h == height) {
        for (std::size_t i = 0; i < static_cast<std::size_t>(width) * height; ++i) {
            f32 r;
            f32 g;
            f32 b;
            read_rgb(static_cast<u32>(i % width), static_cast<u32>(i / width), r, g, b);
            u8* dst = rgba.data() + i * 4;
            dst[0] = static_cast<u8>(std::lround(r));
            dst[1] = static_cast<u8>(std::lround(g));
            dst[2] = static_cast<u8>(std::lround(b));
            dst[3] = 255;
        }
        return rgba;
    }

    const f32 sx_scale = static_cast<f32>(src_w) / width;
    const f32 sy_scale = static_cast<f32>(src_h) / height;
    for (u32 dy = 0; dy < height; ++dy) {
        const f32 y0 = dy * sy_scale;
        const f32 y1 = (dy + 1) * sy_scale;
        const int sy0 = static_cast<int>(std::floor(y0));
        const int sy1 = std::min(static_cast<int>(std::ceil(y1)), static_cast<int>(src_h));
        for (u32 dx = 0; dx < width; ++dx) {
            const f32 x0 = dx * sx_scale;
            const f32 x1 = (dx + 1) * sx_scale;
            const int sx0 = static_cast<int>(std::floor(x0));
            const int sx1 = std::min(static_cast<int>(std::ceil(x1)), static_cast<int>(src_w));
            f64 r_sum = 0.0;
            f64 g_sum = 0.0;
            f64 b_sum = 0.0;
            f64 weight_sum = 0.0;
            for (int sy = sy0; sy < sy1; ++sy) {
                const f32 wy = std::max(0.0f, std::min(y1, static_cast<f32>(sy + 1)) -
                                                   std::max(y0, static_cast<f32>(sy)));
                if (wy <= 0.0f) {
                    continue;
                }
                for (int sx = sx0; sx < sx1; ++sx) {
                    const f32 wx = std::max(0.0f, std::min(x1, static_cast<f32>(sx + 1)) -
                                                       std::max(x0, static_cast<f32>(sx)));
                    if (wx <= 0.0f) {
                        continue;
                    }
                    f32 r;
                    f32 g;
                    f32 b;
                    read_rgb(static_cast<u32>(sx), static_cast<u32>(sy), r, g, b);
                    const f64 w = static_cast<f64>(wx) * wy;
                    r_sum += r * w;
                    g_sum += g * w;
                    b_sum += b * w;
                    weight_sum += w;
                }
            }
            u8* dst = rgba.data() + (static_cast<std::size_t>(dy) * width + dx) * 4;
            const f64 inv = weight_sum > 0.0 ? 1.0 / weight_sum : 0.0;
            dst[0] = static_cast<u8>(std::clamp(std::lround(r_sum * inv), 0L, 255L));
            dst[1] = static_cast<u8>(std::clamp(std::lround(g_sum * inv), 0L, 255L));
            dst[2] = static_cast<u8>(std::clamp(std::lround(b_sum * inv), 0L, 255L));
            dst[3] = 255;
        }
    }
    return rgba;
}

} // Anonymous namespace

RendererVulkan::RendererVulkan(Core::System& system, Pica::PicaCore& pica_,
                               Frontend::EmuWindow& window, Frontend::EmuWindow* secondary_window)
    : RendererBase{system, window, secondary_window}, memory{system.Memory()}, pica{pica_},
      instance{window, Settings::values.physical_device.GetValue()}, scheduler{instance},
      renderpass_cache{instance, scheduler},
      main_present_window{window, instance, scheduler, IsLowRefreshRate()},
      vertex_buffer{instance, scheduler, vk::BufferUsageFlagBits::eVertexBuffer,
                    VERTEX_BUFFER_SIZE},
      update_queue{instance}, rasterizer{memory,
                                         pica,
                                         system.CustomTexManager(),
                                         *this,
                                         render_window,
                                         instance,
                                         scheduler,
                                         renderpass_cache,
                                         update_queue,
                                         main_present_window.ImageCount()},
      present_heap{instance, scheduler.GetMasterSemaphore(), PRESENT_BINDINGS, 32} {
    CompileShaders();
    BuildLayouts();
    BuildPipelines();
    ReloadPipeline(render_window.GetFramebufferLayout().render_3d_mode);
    CreateScreenTextures();
    // The secondary PresentWindow (including its swapchain and present thread) is created lazily
    // in SwapBuffers only while a real secondary display is active. HiddenDisplay is a 64x64
    // compatibility surface and must not allocate a swapchain when presentation is inactive.
}

RendererVulkan::~RendererVulkan() {
    vk::Device device = instance.GetDevice();
    scheduler.Finish();
    main_present_window.WaitPresent();
    device.waitIdle();
    if (scheduler.IsGpuTimingEnabled() && system.perf_stats) {
        std::vector<std::pair<u64, Core::GpuFrameSample>> samples;
        scheduler.CollectGpuFrames(samples);
        for (const auto& [frame_id, sample] : samples) {
            system.perf_stats->RecordGpuFrame(frame_id, sample);
        }
    }

    for (auto& slot : ai_staging_slots) {
        if (slot.buffer) {
            vmaDestroyBuffer(instance.GetAllocator(), slot.buffer, slot.allocation);
            slot.buffer = nullptr;
            slot.allocation = VK_NULL_HANDLE;
            slot.mapped = nullptr;
            slot.size = 0;
        }
    }
    if (ai_readback_image) {
        vmaDestroyImage(instance.GetAllocator(), ai_readback_image, ai_readback_allocation);
        ai_readback_image = nullptr;
        ai_readback_allocation = VK_NULL_HANDLE;
    }
    if (ai_upload_texture.image_view) {
        device.destroyImageView(ai_upload_texture.image_view);
        ai_upload_texture.image_view = nullptr;
    }
    if (ai_upload_texture.image) {
        vmaDestroyImage(instance.GetAllocator(), ai_upload_texture.image,
                        ai_upload_texture.allocation);
        ai_upload_texture.image = nullptr;
        ai_upload_texture.allocation = VK_NULL_HANDLE;
    }
    for (auto& info : ai_textures) {
        if (info.image_view) {
            device.destroyImageView(info.image_view);
            info.image_view = nullptr;
        }
        if (info.image) {
            vmaDestroyImage(instance.GetAllocator(), info.image, info.allocation);
            info.image = nullptr;
            info.allocation = VK_NULL_HANDLE;
        }
    }

    device.destroyShaderModule(present_vertex_shader);
    for (u32 i = 0; i < PRESENT_PIPELINES; i++) {
        device.destroyPipeline(present_pipelines[i]);
        device.destroyShaderModule(present_shaders[i]);
    }

    for (auto& sampler : present_samplers) {
        device.destroySampler(sampler);
    }

    for (auto& info : screen_infos) {
        device.destroyImageView(info.texture.image_view);
        vmaDestroyImage(instance.GetAllocator(), info.texture.image, info.texture.allocation);
    }

    device.destroyPipeline(cursor_pipeline);
    device.destroyShaderModule(cursor_vertex_shader);
    device.destroyShaderModule(cursor_fragment_shader);
}

void RendererVulkan::PrepareRendertarget() {
    const auto& framebuffer_config = pica.regs.framebuffer_config;
    const auto& regs_lcd = pica.regs_lcd;
    const bool mono_top = render_window.GetFramebufferLayout().render_3d_mode ==
                          Settings::StereoRenderOption::Off;
    const u32 mono_eye = static_cast<u32>(Settings::values.mono_render_option.GetValue());
    for (u32 i = 0; i < 3; i++) {
        const u32 fb_id = i == 2 ? 1 : 0;
        const auto& framebuffer = framebuffer_config[fb_id];
        auto& texture = screen_infos[i].texture;

        texture.width = framebuffer.width;
        texture.height = framebuffer.height;

        screen_infos[i].source_image = nullptr;
        screen_infos[i].source_format = vk::Format::eUndefined;
        screen_infos[i].source_width = 0;
        screen_infos[i].source_height = 0;

        if (mono_top && i < 2 && i != mono_eye) {
            // The unused eye is never drawn in 2D output and may be left stale by the right-eye
            // skip; do not resolve/materialize its framebuffer.
            screen_infos[i].image_view = texture.image_view;
            continue;
        }

        const auto color_fill = fb_id == 0 ? regs_lcd.color_fill_top : regs_lcd.color_fill_bottom;
        if (color_fill.is_enabled) {
            screen_infos[i].image_view = texture.image_view;
            screen_infos[i].source_image = texture.image;
            screen_infos[i].source_format = vk::Format::eR8G8B8A8Unorm;
            screen_infos[i].source_width = 1;
            screen_infos[i].source_height = 1;
            FillScreen(color_fill.AsVector(), texture);
            continue;
        }

        LoadFBToScreenInfo(framebuffer, screen_infos[i], i == 1);
    }
    ApplySwinIR();
}

bool RendererVulkan::ShouldUpscaleScreen(u32 screen_id) const {
    // Screen selection only applies to the FSR 1 presentation pass. When FSR is off, SwinIR
    // (a texture filter) must still be allowed to process every enabled screen.
    if (Settings::values.upscaling_mode.GetValue() != Settings::UpscalingMode::Fsr1Easu) {
        return true;
    }
    const auto screen = Settings::values.upscaling_screen.GetValue();
    if (screen == Settings::UpscalingScreen::Both) {
        return true;
    }
    const bool is_bottom = screen_id == 2;
    if (screen == Settings::UpscalingScreen::TopOnly) {
        return !is_bottom;
    }
    return is_bottom;
}

void RendererVulkan::RefreshAiStagingSlots() {
    auto* semaphore = scheduler.GetMasterSemaphore();
    semaphore->Refresh();
    for (auto& slot : ai_staging_slots) {
        if (slot.in_use && slot.tick != 0 && semaphore->IsFree(slot.tick)) {
            slot.in_use = false;
            slot.tick = 0;
        }
    }
}

bool RendererVulkan::EnsureAiStagingSlot(std::size_t index, std::size_t size) {
    if (index >= ai_staging_slots.size()) {
        return false;
    }
    auto& slot = ai_staging_slots[index];
    if (slot.in_use) {
        return false;
    }
    if (slot.buffer && slot.size >= size) {
        return true;
    }
    if (slot.buffer) {
        vmaDestroyBuffer(instance.GetAllocator(), slot.buffer, slot.allocation);
        slot.buffer = nullptr;
        slot.allocation = VK_NULL_HANDLE;
        slot.mapped = nullptr;
        slot.size = 0;
    }

    const VkBufferCreateInfo buffer_info = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = size,
        .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    const VmaAllocationCreateInfo alloc_info = {
        .flags = VMA_ALLOCATION_CREATE_WITHIN_BUDGET_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT |
                 VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT,
        .usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
        .requiredFlags = 0,
        .preferredFlags = 0,
        .pool = VK_NULL_HANDLE,
        .pUserData = nullptr,
    };
    VkBuffer unsafe_buffer{};
    VmaAllocation allocation{};
    VmaAllocationInfo mapped_info{};
    const VkResult result = vmaCreateBuffer(instance.GetAllocator(), &buffer_info, &alloc_info,
                                             &unsafe_buffer, &allocation, &mapped_info);
    if (result != VK_SUCCESS) {
        LOG_ERROR(Render_Vulkan, "Failed to allocate AI staging buffer ({})", result);
        return false;
    }
    slot.buffer = vk::Buffer{unsafe_buffer};
    slot.allocation = allocation;
    slot.mapped = mapped_info.pMappedData;
    slot.size = size;
    slot.tick = 0;
    return true;
}

std::optional<std::size_t> RendererVulkan::AcquireAiStagingSlot(std::size_t size) {
    RefreshAiStagingSlots();
    for (std::size_t i = 0; i < ai_staging_slots.size(); ++i) {
        if (ai_staging_slots[i].in_use) {
            continue;
        }
        if (!EnsureAiStagingSlot(i, size)) {
            return std::nullopt;
        }
        ai_staging_slots[i].in_use = true;
        ai_staging_slots[i].tick = 0;
        return i;
    }

    // Backpressure: wait only for the oldest in-flight upload/readback slot.
    bool found = false;
    u64 oldest = 0;
    for (const auto& slot : ai_staging_slots) {
        if (slot.in_use && slot.tick != 0 && (!found || slot.tick < oldest)) {
            oldest = slot.tick;
            found = true;
        }
    }
    if (found) {
        scheduler.Wait(oldest);
        RefreshAiStagingSlots();
        for (std::size_t i = 0; i < ai_staging_slots.size(); ++i) {
            if (ai_staging_slots[i].in_use) {
                continue;
            }
            if (!EnsureAiStagingSlot(i, size)) {
                return std::nullopt;
            }
            ai_staging_slots[i].in_use = true;
            ai_staging_slots[i].tick = 0;
            return i;
        }
    }
    return std::nullopt;
}

bool RendererVulkan::EnsureAiReadbackImage(u32 width, u32 height) {
    if (ai_readback_image && ai_readback_width == width && ai_readback_height == height) {
        return true;
    }
    if (ai_readback_image) {
        scheduler.Finish();
        vmaDestroyImage(instance.GetAllocator(), ai_readback_image, ai_readback_allocation);
        ai_readback_image = nullptr;
        ai_readback_allocation = VK_NULL_HANDLE;
    }

    constexpr vk::Format format = vk::Format::eR8G8B8A8Unorm;
    const vk::ImageCreateInfo image_info = {
        .imageType = vk::ImageType::e2D,
        .format = format,
        .extent = {width, height, 1},
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = vk::SampleCountFlagBits::e1,
        .usage = vk::ImageUsageFlagBits::eTransferDst | vk::ImageUsageFlagBits::eTransferSrc,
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
    VmaAllocation allocation{};
    VkImageCreateInfo unsafe_info = static_cast<VkImageCreateInfo>(image_info);
    if (vmaCreateImage(instance.GetAllocator(), &unsafe_info, &alloc_info, &unsafe_image,
                       &allocation, nullptr) != VK_SUCCESS) {
        LOG_ERROR(Render_Vulkan, "Failed to allocate SwinIR readback image");
        return false;
    }
    ai_readback_image = vk::Image{unsafe_image};
    ai_readback_allocation = allocation;
    ai_readback_width = width;
    ai_readback_height = height;
    ai_readback_layout_general = false;
    return true;
}

bool RendererVulkan::StartAiReadback(u32 screen_id, const ScreenInfo& info) {
    const u32 src_w = info.source_width;
    const u32 src_h = info.source_height;
    if (!info.source_image || src_w < 240 || src_h < 320) {
        return false;
    }

    u32 native_height = 0;
    const auto matches_aspect = [&](u32 target_height) {
        const u64 lhs = static_cast<u64>(src_h) * 240;
        const u64 rhs = static_cast<u64>(src_w) * target_height;
        const u64 diff = lhs > rhs ? lhs - rhs : rhs - lhs;
        return diff * 100 <= rhs;
    };
    if (matches_aspect(400)) {
        native_height = 400;
    } else if (matches_aspect(320)) {
        native_height = 320;
    } else {
        if (!ai_format_warned) {
            ai_format_warned = true;
            LOG_WARNING(Render_Vulkan, "SwinIR: unsupported framebuffer aspect {}x{}", src_w,
                        src_h);
        }
        return false;
    }

    if (info.texcoords.left != 0.0f || info.texcoords.top != 0.0f ||
        info.texcoords.right != 1.0f || info.texcoords.bottom != 1.0f) {
        return false;
    }

    std::size_t bytes_per_pixel = 0;
    switch (info.source_format) {
    case vk::Format::eR8G8B8A8Unorm:
    case vk::Format::eB8G8R8A8Unorm:
        bytes_per_pixel = 4;
        break;
    case vk::Format::eB8G8R8Unorm:
        bytes_per_pixel = 3;
        break;
    default:
        if (!ai_format_warned) {
            ai_format_warned = true;
            LOG_WARNING(Render_Vulkan, "SwinIR: unsupported framebuffer format {}",
                        vk::to_string(info.source_format));
        }
        return false;
    }

    const auto physical_device = instance.GetPhysicalDevice();
    const auto format_props = physical_device.getFormatProperties(info.source_format);
    if (!(format_props.optimalTilingFeatures & vk::FormatFeatureFlagBits::eTransferSrc)) {
        if (!ai_format_warned) {
            ai_format_warned = true;
            LOG_WARNING(Render_Vulkan, "SwinIR: framebuffer format {} has no transfer support",
                        vk::to_string(info.source_format));
        }
        return false;
    }

    constexpr vk::Format readback_format = vk::Format::eR8G8B8A8Unorm;
    const auto readback_props = physical_device.getFormatProperties(readback_format);
    const bool can_gpu_downsample =
        (format_props.optimalTilingFeatures & vk::FormatFeatureFlagBits::eBlitSrc) &&
        (format_props.optimalTilingFeatures & vk::FormatFeatureFlagBits::eSampledImageFilterLinear) &&
        (readback_props.optimalTilingFeatures & vk::FormatFeatureFlagBits::eBlitDst) &&
        (readback_props.optimalTilingFeatures & vk::FormatFeatureFlagBits::eTransferDst) &&
        (readback_props.optimalTilingFeatures & vk::FormatFeatureFlagBits::eTransferSrc);

    const u32 width = 240;
    const u32 height = native_height;
    std::size_t raw_size = 0;
    if (can_gpu_downsample) {
        if (!EnsureAiReadbackImage(width, height)) {
            return false;
        }
        raw_size = static_cast<std::size_t>(width) * height * 4;
    } else {
        raw_size = static_cast<std::size_t>(src_w) * src_h * bytes_per_pixel;
    }

    const auto slot_index = AcquireAiStagingSlot(raw_size);
    if (!slot_index) {
        return false;
    }
    auto& slot = ai_staging_slots[*slot_index];

    renderpass_cache.EndRendering(RenderPassFlushReason::Readback);
    if (can_gpu_downsample) {
        const bool readback_layout_general = ai_readback_layout_general;
        scheduler.Record([this, image = info.source_image, src_w, src_h, width, height,
                          readback_image = ai_readback_image, staging = slot.buffer,
                          readback_layout_general](vk::CommandBuffer cmdbuf) {
            const vk::ImageSubresourceRange range = {
                .aspectMask = vk::ImageAspectFlagBits::eColor,
                .baseMipLevel = 0,
                .levelCount = 1,
                .baseArrayLayer = 0,
                .layerCount = 1,
            };
            const vk::ImageMemoryBarrier src_pre{
                .srcAccessMask = vk::AccessFlagBits::eMemoryWrite,
                .dstAccessMask = vk::AccessFlagBits::eTransferRead,
                .oldLayout = vk::ImageLayout::eGeneral,
                .newLayout = vk::ImageLayout::eTransferSrcOptimal,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = image,
                .subresourceRange = range,
            };
            cmdbuf.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
                                   vk::PipelineStageFlagBits::eTransfer,
                                   vk::DependencyFlagBits::eByRegion, {}, {}, src_pre);

            const vk::ImageMemoryBarrier readback_pre{
                .srcAccessMask = vk::AccessFlagBits::eNone,
                .dstAccessMask = vk::AccessFlagBits::eTransferWrite,
                .oldLayout = readback_layout_general ? vk::ImageLayout::eGeneral
                                                     : vk::ImageLayout::eUndefined,
                .newLayout = vk::ImageLayout::eTransferDstOptimal,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = readback_image,
                .subresourceRange = range,
            };
            cmdbuf.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
                                   vk::PipelineStageFlagBits::eTransfer,
                                   vk::DependencyFlagBits::eByRegion, {}, {}, readback_pre);

            const std::array<vk::Offset3D, 2> src_offsets = {
                vk::Offset3D{0, 0, 0},
                vk::Offset3D{static_cast<s32>(src_w), static_cast<s32>(src_h), 1},
            };
            const std::array<vk::Offset3D, 2> dst_offsets = {
                vk::Offset3D{0, 0, 0},
                vk::Offset3D{static_cast<s32>(width), static_cast<s32>(height), 1},
            };
            const vk::ImageBlit blit_area = {
                .srcSubresource{
                    .aspectMask = vk::ImageAspectFlagBits::eColor,
                    .mipLevel = 0,
                    .baseArrayLayer = 0,
                    .layerCount = 1,
                },
                .srcOffsets = src_offsets,
                .dstSubresource{
                    .aspectMask = vk::ImageAspectFlagBits::eColor,
                    .mipLevel = 0,
                    .baseArrayLayer = 0,
                    .layerCount = 1,
                },
                .dstOffsets = dst_offsets,
            };
            cmdbuf.blitImage(image, vk::ImageLayout::eTransferSrcOptimal, readback_image,
                             vk::ImageLayout::eTransferDstOptimal, blit_area, vk::Filter::eLinear);

            const vk::ImageMemoryBarrier readback_copy_pre{
                .srcAccessMask = vk::AccessFlagBits::eTransferWrite,
                .dstAccessMask = vk::AccessFlagBits::eTransferRead,
                .oldLayout = vk::ImageLayout::eTransferDstOptimal,
                .newLayout = vk::ImageLayout::eTransferSrcOptimal,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = readback_image,
                .subresourceRange = range,
            };
            cmdbuf.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
                                   vk::PipelineStageFlagBits::eTransfer,
                                   vk::DependencyFlagBits::eByRegion, {}, {}, readback_copy_pre);

            const vk::BufferImageCopy copy = {
                .bufferOffset = 0,
                .bufferRowLength = 0,
                .bufferImageHeight = 0,
                .imageSubresource =
                    {
                        .aspectMask = vk::ImageAspectFlagBits::eColor,
                        .mipLevel = 0,
                        .baseArrayLayer = 0,
                        .layerCount = 1,
                    },
                .imageOffset = {0, 0, 0},
                .imageExtent = {width, height, 1},
            };
            cmdbuf.copyImageToBuffer(readback_image, vk::ImageLayout::eTransferSrcOptimal,
                                     staging, copy);

            const vk::ImageMemoryBarrier readback_post{
                .srcAccessMask = vk::AccessFlagBits::eTransferRead,
                .dstAccessMask = vk::AccessFlagBits::eNone,
                .oldLayout = vk::ImageLayout::eTransferSrcOptimal,
                .newLayout = vk::ImageLayout::eGeneral,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = readback_image,
                .subresourceRange = range,
            };
            const vk::ImageMemoryBarrier src_post{
                .srcAccessMask = vk::AccessFlagBits::eTransferRead,
                .dstAccessMask = vk::AccessFlagBits::eMemoryWrite,
                .oldLayout = vk::ImageLayout::eTransferSrcOptimal,
                .newLayout = vk::ImageLayout::eGeneral,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = image,
                .subresourceRange = range,
            };
            cmdbuf.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
                                   vk::PipelineStageFlagBits::eAllCommands,
                                   vk::DependencyFlagBits::eByRegion, {}, {},
                                   std::array{readback_post, src_post});
        });
        ai_readback_layout_general = true;
    } else {
        scheduler.Record([this, image = info.source_image, src_w, src_h, staging = slot.buffer](
                             vk::CommandBuffer cmdbuf) {
            const vk::ImageSubresourceRange range = {
                .aspectMask = vk::ImageAspectFlagBits::eColor,
                .baseMipLevel = 0,
                .levelCount = 1,
                .baseArrayLayer = 0,
                .layerCount = 1,
            };
            const vk::ImageMemoryBarrier pre_barrier = {
                .srcAccessMask = vk::AccessFlagBits::eMemoryWrite,
                .dstAccessMask = vk::AccessFlagBits::eTransferRead,
                .oldLayout = vk::ImageLayout::eGeneral,
                .newLayout = vk::ImageLayout::eTransferSrcOptimal,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = image,
                .subresourceRange = range,
            };
            const vk::ImageMemoryBarrier post_barrier = {
                .srcAccessMask = vk::AccessFlagBits::eTransferRead,
                .dstAccessMask = vk::AccessFlagBits::eMemoryWrite,
                .oldLayout = vk::ImageLayout::eTransferSrcOptimal,
                .newLayout = vk::ImageLayout::eGeneral,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = image,
                .subresourceRange = range,
            };
            const vk::BufferImageCopy copy = {
                .bufferOffset = 0,
                .bufferRowLength = 0,
                .bufferImageHeight = 0,
                .imageSubresource =
                    {
                        .aspectMask = vk::ImageAspectFlagBits::eColor,
                        .mipLevel = 0,
                        .baseArrayLayer = 0,
                        .layerCount = 1,
                    },
                .imageOffset = {0, 0, 0},
                .imageExtent = {src_w, src_h, 1},
            };
            cmdbuf.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
                                   vk::PipelineStageFlagBits::eTransfer,
                                   vk::DependencyFlagBits::eByRegion, {}, {}, pre_barrier);
            cmdbuf.copyImageToBuffer(image, vk::ImageLayout::eTransferSrcOptimal, staging, copy);
            cmdbuf.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
                                   vk::PipelineStageFlagBits::eAllCommands,
                                   vk::DependencyFlagBits::eByRegion, {}, {}, post_barrier);
        });
    }

    const u64 tick = scheduler.CurrentTick();
    scheduler.Flush();
    ai_readback.active = true;
    ai_readback.screen_id = screen_id;
    ai_readback.slot = *slot_index;
    ai_readback.width = width;
    ai_readback.height = height;
    ai_readback.src_width = src_w;
    ai_readback.src_height = src_h;
    ai_readback.source_format = info.source_format;
    ai_readback.raw_size = raw_size;
    ai_readback.gpu_downsampled = can_gpu_downsample;
    ai_readback.tick = tick;
    return true;
}

bool RendererVulkan::FinishAiReadback(u32& screen_id, std::vector<u8>& rgba, u32& width,
                                      u32& height) {
    if (!ai_readback.active) {
        return false;
    }
    auto* semaphore = scheduler.GetMasterSemaphore();
    semaphore->Refresh();
    if (!semaphore->IsFree(ai_readback.tick)) {
        return false;
    }

    auto& slot = ai_staging_slots[ai_readback.slot];
    const auto* raw = static_cast<const u8*>(slot.mapped);
    const u32 out_width = ai_readback.width;
    const u32 out_height = ai_readback.height;
    const bool gpu_downsampled = ai_readback.gpu_downsampled;
    const vk::Format source_format = ai_readback.source_format;
    const u32 src_width = ai_readback.src_width;
    const u32 src_height = ai_readback.src_height;
    const std::size_t raw_size = ai_readback.raw_size;
    const u32 out_screen = ai_readback.screen_id;

    if (raw) {
        vmaInvalidateAllocation(instance.GetAllocator(), slot.allocation, 0, raw_size);
        if (gpu_downsampled) {
            rgba.assign(raw, raw + out_width * out_height * 4);
        } else {
            rgba = DownsampleScreenRGBA(raw, src_width, src_height, source_format, out_width,
                                        out_height);
        }
    }
    slot.in_use = false;
    slot.tick = 0;
    ai_readback.active = false;

    if (!raw) {
        return false;
    }

    screen_id = out_screen;
    width = out_width;
    height = out_height;
    if (src_width != 240 &&
        (ai_last_source_width != src_width || ai_last_source_height != src_height)) {
        ai_last_source_width = src_width;
        ai_last_source_height = src_height;
        LOG_INFO(Render_Vulkan,
                 "SwinIR sampled {}x{} framebuffer to 240x{} for model input ({} downsample)",
                 src_width, src_height, out_height,
                 gpu_downsampled ? "GPU" : "CPU");
    }
    return true;
}

bool RendererVulkan::EnsureAiTexture(TextureInfo& texture, u32 width, u32 height,
                                     vk::ImageUsageFlags usage) {
    if (texture.image && texture.width == width && texture.height == height) {
        return true;
    }
    const vk::Device device = instance.GetDevice();
    if (texture.image) {
        // The texture may still be referenced by queued present/blit commands.
        scheduler.Finish();
    }
    if (texture.image_view) {
        device.destroyImageView(texture.image_view);
        texture.image_view = nullptr;
    }
    if (texture.image) {
        vmaDestroyImage(instance.GetAllocator(), texture.image, texture.allocation);
        texture.image = nullptr;
        texture.allocation = VK_NULL_HANDLE;
    }

    constexpr vk::Format format = vk::Format::eR8G8B8A8Unorm;
    const vk::ImageCreateInfo image_info = {
        .imageType = vk::ImageType::e2D,
        .format = format,
        .extent = {width, height, 1},
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = vk::SampleCountFlagBits::e1,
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
    VmaAllocation allocation{};
    VkImageCreateInfo unsafe_info = static_cast<VkImageCreateInfo>(image_info);
    if (vmaCreateImage(instance.GetAllocator(), &unsafe_info, &alloc_info, &unsafe_image,
                       &allocation, nullptr) != VK_SUCCESS) {
        LOG_ERROR(Render_Vulkan, "Failed to allocate SwinIR texture ({}x{})", width, height);
        return false;
    }
    texture.image = vk::Image{unsafe_image};
    texture.allocation = allocation;
    texture.width = width;
    texture.height = height;
    const vk::ImageViewCreateInfo view_info = {
        .image = texture.image,
        .viewType = vk::ImageViewType::e2D,
        .format = format,
        .subresourceRange{
            .aspectMask = vk::ImageAspectFlagBits::eColor,
            .baseMipLevel = 0,
            .levelCount = 1,
            .baseArrayLayer = 0,
            .layerCount = 1,
        },
    };
    texture.image_view = device.createImageView(view_info);
    return true;
}

bool RendererVulkan::UploadAiTexture(u32 screen_id, const u8* data, u32 width, u32 height,
                                     u32 out_width, u32 out_height) {
    if (screen_id >= ai_textures.size() || !data || width == 0 || height == 0 || out_width == 0 ||
        out_height == 0) {
        return false;
    }
    const bool scale_needed = out_width != width || out_height != height;
    const std::size_t size = static_cast<std::size_t>(width) * height * 4;

    TextureInfo& texture = ai_textures[screen_id];
    const bool recreate =
        !texture.image || texture.width != out_width || texture.height != out_height;
    if (!EnsureAiTexture(texture, out_width, out_height,
                         vk::ImageUsageFlagBits::eSampled | vk::ImageUsageFlagBits::eTransferDst)) {
        return false;
    }

    bool upload_recreate = false;
    if (scale_needed) {
        upload_recreate = !ai_upload_texture.image || ai_upload_texture.width != width ||
                          ai_upload_texture.height != height;
        if (!EnsureAiTexture(ai_upload_texture, width, height,
                             vk::ImageUsageFlagBits::eTransferDst |
                                 vk::ImageUsageFlagBits::eTransferSrc)) {
            return false;
        }
    }

    const auto slot_index = AcquireAiStagingSlot(size);
    if (!slot_index) {
        return false;
    }
    auto& slot = ai_staging_slots[*slot_index];
    std::memcpy(slot.mapped, data, size);
    vmaFlushAllocation(instance.GetAllocator(), slot.allocation, 0, size);

    const vk::ImageLayout old_layout =
        recreate ? vk::ImageLayout::eUndefined : vk::ImageLayout::eGeneral;
    if (!scale_needed) {
        scheduler.Record([this, image = texture.image, width, height, old_layout,
                          staging = slot.buffer](vk::CommandBuffer cmdbuf) {
            const vk::ImageSubresourceRange range = {
                .aspectMask = vk::ImageAspectFlagBits::eColor,
                .baseMipLevel = 0,
                .levelCount = 1,
                .baseArrayLayer = 0,
                .layerCount = 1,
            };
            const vk::ImageMemoryBarrier pre_barrier = {
                .srcAccessMask = vk::AccessFlagBits::eNone,
                .dstAccessMask = vk::AccessFlagBits::eTransferWrite,
                .oldLayout = old_layout,
                .newLayout = vk::ImageLayout::eTransferDstOptimal,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = image,
                .subresourceRange = range,
            };
            const vk::ImageMemoryBarrier post_barrier = {
                .srcAccessMask = vk::AccessFlagBits::eTransferWrite,
                .dstAccessMask = vk::AccessFlagBits::eShaderRead,
                .oldLayout = vk::ImageLayout::eTransferDstOptimal,
                .newLayout = vk::ImageLayout::eGeneral,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = image,
                .subresourceRange = range,
            };
            const vk::BufferImageCopy copy = {
                .bufferOffset = 0,
                .bufferRowLength = 0,
                .bufferImageHeight = 0,
                .imageSubresource =
                    {
                        .aspectMask = vk::ImageAspectFlagBits::eColor,
                        .mipLevel = 0,
                        .baseArrayLayer = 0,
                        .layerCount = 1,
                    },
                .imageOffset = {0, 0, 0},
                .imageExtent = {width, height, 1},
            };
            cmdbuf.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
                                   vk::PipelineStageFlagBits::eTransfer,
                                   vk::DependencyFlagBits::eByRegion, {}, {}, pre_barrier);
            cmdbuf.copyBufferToImage(staging, image, vk::ImageLayout::eTransferDstOptimal, copy);
            cmdbuf.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
                                   vk::PipelineStageFlagBits::eAllCommands,
                                   vk::DependencyFlagBits::eByRegion, {}, {}, post_barrier);
        });
    } else {
        const vk::ImageLayout upload_old_layout =
            upload_recreate ? vk::ImageLayout::eUndefined : vk::ImageLayout::eGeneral;
        scheduler.Record([this, upload_image = ai_upload_texture.image, target_image = texture.image,
                          width, height, out_width, out_height, old_layout,
                          upload_old_layout, staging = slot.buffer](vk::CommandBuffer cmdbuf) {
            const vk::ImageSubresourceRange range = {
                .aspectMask = vk::ImageAspectFlagBits::eColor,
                .baseMipLevel = 0,
                .levelCount = 1,
                .baseArrayLayer = 0,
                .layerCount = 1,
            };
            const vk::ImageMemoryBarrier upload_pre = {
                .srcAccessMask = vk::AccessFlagBits::eNone,
                .dstAccessMask = vk::AccessFlagBits::eTransferWrite,
                .oldLayout = upload_old_layout,
                .newLayout = vk::ImageLayout::eTransferDstOptimal,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = upload_image,
                .subresourceRange = range,
            };
            const vk::ImageMemoryBarrier target_pre = {
                .srcAccessMask = vk::AccessFlagBits::eNone,
                .dstAccessMask = vk::AccessFlagBits::eTransferWrite,
                .oldLayout = old_layout,
                .newLayout = vk::ImageLayout::eTransferDstOptimal,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = target_image,
                .subresourceRange = range,
            };
            cmdbuf.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
                                   vk::PipelineStageFlagBits::eTransfer,
                                   vk::DependencyFlagBits::eByRegion, {}, {},
                                   std::array{upload_pre, target_pre});

            const vk::BufferImageCopy copy = {
                .bufferOffset = 0,
                .bufferRowLength = 0,
                .bufferImageHeight = 0,
                .imageSubresource =
                    {
                        .aspectMask = vk::ImageAspectFlagBits::eColor,
                        .mipLevel = 0,
                        .baseArrayLayer = 0,
                        .layerCount = 1,
                    },
                .imageOffset = {0, 0, 0},
                .imageExtent = {width, height, 1},
            };
            cmdbuf.copyBufferToImage(staging, upload_image, vk::ImageLayout::eTransferDstOptimal,
                                     copy);

            const vk::ImageMemoryBarrier upload_source = {
                .srcAccessMask = vk::AccessFlagBits::eTransferWrite,
                .dstAccessMask = vk::AccessFlagBits::eTransferRead,
                .oldLayout = vk::ImageLayout::eTransferDstOptimal,
                .newLayout = vk::ImageLayout::eTransferSrcOptimal,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = upload_image,
                .subresourceRange = range,
            };
            cmdbuf.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
                                   vk::PipelineStageFlagBits::eTransfer,
                                   vk::DependencyFlagBits::eByRegion, {}, {}, upload_source);

            const std::array<vk::Offset3D, 2> src_offsets = {
                vk::Offset3D{0, 0, 0},
                vk::Offset3D{static_cast<s32>(width), static_cast<s32>(height), 1},
            };
            const std::array<vk::Offset3D, 2> dst_offsets = {
                vk::Offset3D{0, 0, 0},
                vk::Offset3D{static_cast<s32>(out_width), static_cast<s32>(out_height), 1},
            };
            const vk::ImageBlit blit_area = {
                .srcSubresource{
                    .aspectMask = vk::ImageAspectFlagBits::eColor,
                    .mipLevel = 0,
                    .baseArrayLayer = 0,
                    .layerCount = 1,
                },
                .srcOffsets = src_offsets,
                .dstSubresource{
                    .aspectMask = vk::ImageAspectFlagBits::eColor,
                    .mipLevel = 0,
                    .baseArrayLayer = 0,
                    .layerCount = 1,
                },
                .dstOffsets = dst_offsets,
            };
            cmdbuf.blitImage(upload_image, vk::ImageLayout::eTransferSrcOptimal, target_image,
                             vk::ImageLayout::eTransferDstOptimal, blit_area,
                             vk::Filter::eLinear);

            const vk::ImageMemoryBarrier upload_post = {
                .srcAccessMask = vk::AccessFlagBits::eTransferRead,
                .dstAccessMask = vk::AccessFlagBits::eNone,
                .oldLayout = vk::ImageLayout::eTransferSrcOptimal,
                .newLayout = vk::ImageLayout::eGeneral,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = upload_image,
                .subresourceRange = range,
            };
            const vk::ImageMemoryBarrier target_post = {
                .srcAccessMask = vk::AccessFlagBits::eTransferWrite,
                .dstAccessMask = vk::AccessFlagBits::eShaderRead,
                .oldLayout = vk::ImageLayout::eTransferDstOptimal,
                .newLayout = vk::ImageLayout::eGeneral,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = target_image,
                .subresourceRange = range,
            };
            cmdbuf.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
                                   vk::PipelineStageFlagBits::eAllCommands,
                                   vk::DependencyFlagBits::eByRegion, {}, {},
                                   std::array{upload_post, target_post});
        });
    }

    const u64 tick = scheduler.CurrentTick();
    scheduler.Flush();
    slot.tick = tick;
    return true;
}

void RendererVulkan::ApplySwinIR() {
    if (!Settings::IsSwinIRTextureFilter(Settings::values.texture_filter.GetValue())) {
        ai_unavailable_logged = false;
        ai_timeout_logged = false;
        ai_has_texture.fill(false);
        if (ai_readback.active) {
            auto& slot = ai_staging_slots[ai_readback.slot];
            // Let the GPU finish the pending copy before this slot can be reused.
            slot.tick = ai_readback.tick;
            ai_readback.active = false;
        }
        bool has_ai_textures = false;
        for (const auto& info : ai_textures) {
            if (info.image || info.image_view) {
                has_ai_textures = true;
                break;
            }
        }
        if (has_ai_textures) {
            scheduler.Finish();
            const vk::Device device = instance.GetDevice();
            for (auto& info : ai_textures) {
                if (info.image_view) {
                    device.destroyImageView(info.image_view);
                    info.image_view = nullptr;
                }
                if (info.image) {
                    vmaDestroyImage(instance.GetAllocator(), info.image, info.allocation);
                    info.image = nullptr;
                    info.allocation = VK_NULL_HANDLE;
                }
                info.width = 0;
                info.height = 0;
            }
        }
        return;
    }
    auto& upscaler = VideoCore::SwinIRUpscaler::Instance();
    if (!upscaler.IsReady()) {
        if (!ai_unavailable_logged) {
            ai_unavailable_logged = true;
            LOG_WARNING(Render_Vulkan,
                        "SwinIR selected but the model is not loaded yet; using linear present");
        }
        if (ai_readback.active) {
            // Release the staging slot safely once the pending GPU copy completes.
            auto& slot = ai_staging_slots[ai_readback.slot];
            slot.tick = ai_readback.tick;
            ai_readback.active = false;
        }
        return;
    }
    ai_unavailable_logged = false;

    const auto& layout = render_window.GetFramebufferLayout();
    const bool mono_top = layout.render_3d_mode == Settings::StereoRenderOption::Off;
    const u32 top_eye = static_cast<u32>(Settings::values.mono_render_option.GetValue());

    const auto screen_eligible = [&](u32 screen_id) {
        if (screen_id == 2) {
            if (!layout.bottom_screen_enabled) {
                return false;
            }
        } else if (!layout.top_screen_enabled || (mono_top && screen_id != top_eye)) {
            return false;
        }
        return ShouldUpscaleScreen(screen_id);
    };

    VideoCore::SwinIROutput ai_output;
    while (upscaler.TakeOutput(ai_output)) {
        if (ai_output.tag >= ai_textures.size() || !ai_output.rgba) {
            continue;
        }
        const u32 ai_scale =
            Settings::GetSwinIRScale(Settings::values.texture_filter.GetValue());
        const u32 out_width = ai_output.width * ai_scale / 2;
        const u32 out_height = ai_output.height * ai_scale / 2;
        const bool uploaded =
            UploadAiTexture(ai_output.tag, ai_output.rgba->data(), ai_output.width,
                            ai_output.height, out_width, out_height);
        if (uploaded) {
            ai_has_texture[ai_output.tag] = true;
            ai_last_output[ai_output.tag] = std::chrono::steady_clock::now();
            ai_timeout_logged = false;
        }
    }

    // Complete a previously recorded async readback without blocking the render thread.
    if (ai_readback.active) {
        u32 finished_screen = 0;
        std::vector<u8> finished_rgba;
        u32 finished_width = 0;
        u32 finished_height = 0;
        if (FinishAiReadback(finished_screen, finished_rgba, finished_width, finished_height)) {
            if (screen_eligible(finished_screen) && !upscaler.IsBusy() && upscaler.IsReady()) {
                upscaler.SubmitFrame(finished_screen, std::move(finished_rgba), finished_width,
                                     finished_height);
            }
        }
    }

    // Submit at most one new frame per render pass, and only when the worker
    // is idle. Readback itself is also pipelined over several GPU frames.
    if (!ai_readback.active && !upscaler.IsBusy() && upscaler.IsReady()) {
        for (u32 attempt = 0; attempt < screen_infos.size(); ++attempt) {
            const u32 screen_id = ai_next_screen;
            ai_next_screen = (ai_next_screen + 1) % static_cast<u32>(screen_infos.size());
            if (!screen_eligible(screen_id)) {
                continue;
            }
            if (!StartAiReadback(screen_id, screen_infos[screen_id])) {
                continue;
            }
            break;
        }
    }

    const auto now = std::chrono::steady_clock::now();
    for (u32 screen_id = 0; screen_id < screen_infos.size(); ++screen_id) {
        if (!screen_eligible(screen_id) || !ai_has_texture[screen_id]) {
            continue;
        }
        if (now - ai_last_output[screen_id] > std::chrono::seconds(2)) {
            if (!ai_timeout_logged && upscaler.IsBusy()) {
                ai_timeout_logged = true;
                LOG_WARNING(Render_Vulkan,
                            "SwinIR inference is taking too long; keeping linear present until it recovers");
            }
            ai_has_texture[screen_id] = false;
            continue;
        }
        // AI result becomes the screen texture; FSR1 (if enabled) upscales it to the window.
        screen_infos[screen_id].image_view = ai_textures[screen_id].image_view;
        screen_infos[screen_id].texture.width = ai_textures[screen_id].width;
        screen_infos[screen_id].texture.height = ai_textures[screen_id].height;
        screen_infos[screen_id].texcoords = Common::Rectangle<f32>(0.f, 0.f, 1.f, 1.f);
    }
}

void RendererVulkan::PrepareDraw(Frame* frame, const Layout::FramebufferLayout& layout) {
    const auto sampler = present_samplers[!Settings::values.filter_mode.GetValue()];
    const auto present_set = present_heap.Commit();
    for (u32 index = 0; index < screen_infos.size(); index++) {
        update_queue.AddImageSampler(present_set, 0, index, screen_infos[index].image_view,
                                     sampler);
    }

    renderpass_cache.EndRendering(RenderPassFlushReason::Present);
    present_gpu_scope = scheduler.BeginGpuScope(Core::GpuStage::Renderpass);
    scheduler.Record([this, layout, frame, present_set,
                      renderpass = main_present_window.Renderpass(),
                      index = current_pipeline](vk::CommandBuffer cmdbuf) {
        const vk::Viewport viewport = {
            .x = 0.0f,
            .y = 0.0f,
            .width = static_cast<float>(layout.width),
            .height = static_cast<float>(layout.height),
            .minDepth = 0.0f,
            .maxDepth = 1.0f,
        };

        const vk::Rect2D scissor = {
            .offset = {0, 0},
            .extent = {layout.width, layout.height},
        };

        cmdbuf.setViewport(0, viewport);
        cmdbuf.setScissor(0, scissor);

        const vk::ClearValue clear{.color = clear_color};
        const vk::PipelineLayout layout{*present_pipeline_layout};
        const vk::RenderPassBeginInfo renderpass_begin_info = {
            .renderPass = renderpass,
            .framebuffer = frame->framebuffer,
            .renderArea =
                vk::Rect2D{
                    .offset = {0, 0},
                    .extent = {frame->width, frame->height},
                },
            .clearValueCount = 1,
            .pClearValues = &clear,
        };

        cmdbuf.beginRenderPass(renderpass_begin_info, vk::SubpassContents::eInline);
        cmdbuf.bindPipeline(vk::PipelineBindPoint::eGraphics, present_pipelines[index]);
        cmdbuf.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, layout, 0, present_set, {});
    });
}

void RendererVulkan::RenderToWindow(PresentWindow& window, const Layout::FramebufferLayout& layout,
                                    bool flipped) {
    if (!Settings::values.use_skip_duplicate_frames.GetValue() ||
        Core::PerfStats::game_frames_updated) {
        Frame* frame = window.GetRenderFrame();

        if (layout.width != frame->width || layout.height != frame->height) {
            window.WaitPresent();
            scheduler.Finish();
            window.RecreateFrame(frame, layout.width, layout.height);
        }

        clear_color.float32[0] = Settings::values.bg_red.GetValue();
        clear_color.float32[1] = Settings::values.bg_green.GetValue();
        clear_color.float32[2] = Settings::values.bg_blue.GetValue();
        clear_color.float32[3] = 1.0f;

        DrawScreens(frame, layout, flipped);
        scheduler.Flush(frame->render_ready);
        window.Present(frame);
        if ((secondaryWindowEnabled && isSecondaryWindow) || (!secondaryWindowEnabled)) {
            Core::PerfStats::game_frames_updated = false;
            screenRendered = true;
        }
    }
}

void RendererVulkan::LoadFBToScreenInfo(const Pica::FramebufferConfig& framebuffer,
                                        ScreenInfo& screen_info, bool right_eye) {

    if (framebuffer.address_right1 == 0 || framebuffer.address_right2 == 0) {
        right_eye = false;
    }

    const PAddr framebuffer_addr =
        framebuffer.active_fb == 0
            ? (right_eye ? framebuffer.address_right1 : framebuffer.address_left1)
            : (right_eye ? framebuffer.address_right2 : framebuffer.address_left2);

    LOG_TRACE(Render_Vulkan, "0x{:08x} bytes from 0x{:08x}({}x{}), fmt {:x}",
              framebuffer.stride * framebuffer.height, framebuffer_addr, framebuffer.width.Value(),
              framebuffer.height.Value(), framebuffer.format);

    const u32 bpp = Pica::BytesPerPixel(framebuffer.color_format);
    const std::size_t pixel_stride = framebuffer.stride / bpp;

    ASSERT(pixel_stride * bpp == framebuffer.stride);
    ASSERT(pixel_stride % 4 == 0);

    if (!rasterizer.AccelerateDisplay(framebuffer, framebuffer_addr, static_cast<u32>(pixel_stride),
                                      screen_info)) {
        // Reset the screen info's display texture to its own permanent texture
        screen_info.image_view = screen_info.texture.image_view;
        screen_info.texcoords = {0.f, 0.f, 1.f, 1.f};

        ASSERT(false);
    }
}

void RendererVulkan::CompileShaders() {
    const vk::Device device = instance.GetDevice();
    const std::string_view preamble =
        instance.IsImageArrayDynamicIndexSupported() ? "#define ARRAY_DYNAMIC_INDEX" : "";
    present_vertex_shader =
        Compile(HostShaders::VULKAN_PRESENT_VERT, vk::ShaderStageFlagBits::eVertex, device);
    present_shaders[0] = Compile(HostShaders::VULKAN_PRESENT_FRAG,
                                 vk::ShaderStageFlagBits::eFragment, device, preamble);
    present_shaders[1] = Compile(HostShaders::VULKAN_PRESENT_ANAGLYPH_FRAG,
                                 vk::ShaderStageFlagBits::eFragment, device, preamble);
    present_shaders[2] = Compile(HostShaders::VULKAN_PRESENT_INTERLACED_FRAG,
                                 vk::ShaderStageFlagBits::eFragment, device, preamble);
    present_shaders[3] = Compile(HostShaders::VULKAN_PRESENT_FSR_FRAG,
                                 vk::ShaderStageFlagBits::eFragment, device, preamble);

    cursor_vertex_shader =
        Compile(HostShaders::VULKAN_CURSOR_VERT, vk::ShaderStageFlagBits::eVertex, device);
    cursor_fragment_shader =
        Compile(HostShaders::VULKAN_CURSOR_FRAG, vk::ShaderStageFlagBits::eFragment, device);

    for (std::size_t i = 0; i < present_samplers.size(); i++) {
        const bool linear = i == 0;
        const vk::Filter filter_mode = linear ? vk::Filter::eLinear : vk::Filter::eNearest;
        const vk::SamplerMipmapMode mipmap_mode =
            linear ? vk::SamplerMipmapMode::eLinear : vk::SamplerMipmapMode::eNearest;
        const vk::SamplerCreateInfo sampler_info = {
            .magFilter = filter_mode,
            .minFilter = filter_mode,
            .mipmapMode = mipmap_mode,
            .addressModeU = vk::SamplerAddressMode::eClampToEdge,
            .addressModeV = vk::SamplerAddressMode::eClampToEdge,
            .anisotropyEnable = VK_FALSE,
            .maxAnisotropy = 1.0f,
            .compareEnable = false,
            .compareOp = vk::CompareOp::eAlways,
            .minLod = 0.0f,
            .maxLod = 0.0f,
            .borderColor = vk::BorderColor::eIntOpaqueBlack,
            .unnormalizedCoordinates = false,
        };

        present_samplers[i] = device.createSampler(sampler_info);
    }
}

void RendererVulkan::BuildLayouts() {
    const vk::PushConstantRange push_range = {
        .stageFlags = vk::ShaderStageFlagBits::eVertex | vk::ShaderStageFlagBits::eFragment,
        .offset = 0,
        .size = sizeof(PresentUniformData),
    };

    const auto descriptor_set_layout = present_heap.Layout();
    const vk::PipelineLayoutCreateInfo layout_info = {
        .setLayoutCount = 1,
        .pSetLayouts = &descriptor_set_layout,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &push_range,
    };
    present_pipeline_layout = instance.GetDevice().createPipelineLayoutUnique(layout_info);

    const vk::PipelineLayoutCreateInfo cursor_layout_info = {};
    cursor_pipeline_layout = instance.GetDevice().createPipelineLayoutUnique(cursor_layout_info);
}

void RendererVulkan::BuildPipelines() {
    const vk::VertexInputBindingDescription binding = {
        .binding = 0,
        .stride = sizeof(ScreenRectVertex),
        .inputRate = vk::VertexInputRate::eVertex,
    };

    const std::array attributes = {
        vk::VertexInputAttributeDescription{
            .location = 0,
            .binding = 0,
            .format = vk::Format::eR32G32Sfloat,
            .offset = offsetof(ScreenRectVertex, position),
        },
        vk::VertexInputAttributeDescription{
            .location = 1,
            .binding = 0,
            .format = vk::Format::eR32G32Sfloat,
            .offset = offsetof(ScreenRectVertex, tex_coord),
        },
    };

    const vk::PipelineVertexInputStateCreateInfo vertex_input_info = {
        .vertexBindingDescriptionCount = 1,
        .pVertexBindingDescriptions = &binding,
        .vertexAttributeDescriptionCount = static_cast<u32>(attributes.size()),
        .pVertexAttributeDescriptions = attributes.data(),
    };

    const vk::PipelineInputAssemblyStateCreateInfo input_assembly = {
        .topology = vk::PrimitiveTopology::eTriangleStrip,
        .primitiveRestartEnable = false,
    };

    const vk::PipelineRasterizationStateCreateInfo raster_state = {
        .depthClampEnable = false,
        .rasterizerDiscardEnable = false,
        .cullMode = vk::CullModeFlagBits::eNone,
        .frontFace = vk::FrontFace::eClockwise,
        .depthBiasEnable = false,
        .lineWidth = 1.0f,
    };

    const vk::PipelineMultisampleStateCreateInfo multisampling = {
        .rasterizationSamples = vk::SampleCountFlagBits::e1,
        .sampleShadingEnable = false,
    };

    const vk::PipelineColorBlendAttachmentState colorblend_attachment = {
        .blendEnable = true,
        .srcColorBlendFactor = vk::BlendFactor::eConstantAlpha,
        .dstColorBlendFactor = vk::BlendFactor::eOneMinusConstantAlpha,
        .colorBlendOp = vk::BlendOp::eAdd,
        .srcAlphaBlendFactor = vk::BlendFactor::eConstantAlpha,
        .dstAlphaBlendFactor = vk::BlendFactor::eOneMinusConstantAlpha,
        .alphaBlendOp = vk::BlendOp::eAdd,
        .colorWriteMask = vk::ColorComponentFlagBits::eR | vk::ColorComponentFlagBits::eG |
                          vk::ColorComponentFlagBits::eB | vk::ColorComponentFlagBits::eA,
    };

    const vk::PipelineColorBlendStateCreateInfo color_blending = {
        .logicOpEnable = false,
        .attachmentCount = 1,
        .pAttachments = &colorblend_attachment,
    };

    const vk::Viewport placeholder_viewport = vk::Viewport{0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f};
    const vk::Rect2D placeholder_scissor = vk::Rect2D{{0, 0}, {1, 1}};
    const vk::PipelineViewportStateCreateInfo viewport_info = {
        .viewportCount = 1,
        .pViewports = &placeholder_viewport,
        .scissorCount = 1,
        .pScissors = &placeholder_scissor,
    };

    const std::array dynamic_states = {
        vk::DynamicState::eBlendConstants,
        vk::DynamicState::eViewport,
        vk::DynamicState::eScissor,
    };

    const vk::PipelineDynamicStateCreateInfo dynamic_info = {
        .dynamicStateCount = static_cast<u32>(dynamic_states.size()),
        .pDynamicStates = dynamic_states.data(),
    };

    const vk::PipelineDepthStencilStateCreateInfo depth_info = {
        .depthTestEnable = false,
        .depthWriteEnable = false,
        .depthCompareOp = vk::CompareOp::eAlways,
        .depthBoundsTestEnable = false,
        .stencilTestEnable = false,
    };

    for (u32 i = 0; i < PRESENT_PIPELINES; i++) {
        const std::array shader_stages = {
            vk::PipelineShaderStageCreateInfo{
                .stage = vk::ShaderStageFlagBits::eVertex,
                .module = present_vertex_shader,
                .pName = "main",
            },
            vk::PipelineShaderStageCreateInfo{
                .stage = vk::ShaderStageFlagBits::eFragment,
                .module = present_shaders[i],
                .pName = "main",
            },
        };

        const vk::GraphicsPipelineCreateInfo pipeline_info = {
            .stageCount = static_cast<u32>(shader_stages.size()),
            .pStages = shader_stages.data(),
            .pVertexInputState = &vertex_input_info,
            .pInputAssemblyState = &input_assembly,
            .pViewportState = &viewport_info,
            .pRasterizationState = &raster_state,
            .pMultisampleState = &multisampling,
            .pDepthStencilState = &depth_info,
            .pColorBlendState = &color_blending,
            .pDynamicState = &dynamic_info,
            .layout = *present_pipeline_layout,
            .renderPass = main_present_window.Renderpass(),
        };

        const auto [result, pipeline] =
            instance.GetDevice().createGraphicsPipeline({}, pipeline_info);
        ASSERT_MSG(result == vk::Result::eSuccess, "Unable to build present pipelines");
        present_pipelines[i] = pipeline;
    }

    // Build cursor pipeline (simple position-only, inverted color blending)
    {
        const vk::VertexInputBindingDescription cursor_binding = {
            .binding = 0,
            .stride = sizeof(float) * 2,
            .inputRate = vk::VertexInputRate::eVertex,
        };

        const vk::VertexInputAttributeDescription cursor_attribute = {
            .location = 0,
            .binding = 0,
            .format = vk::Format::eR32G32Sfloat,
            .offset = 0,
        };

        const vk::PipelineVertexInputStateCreateInfo cursor_vertex_input = {
            .vertexBindingDescriptionCount = 1,
            .pVertexBindingDescriptions = &cursor_binding,
            .vertexAttributeDescriptionCount = 1,
            .pVertexAttributeDescriptions = &cursor_attribute,
        };

        const vk::PipelineInputAssemblyStateCreateInfo cursor_input_assembly = {
            .topology = vk::PrimitiveTopology::eTriangleList,
            .primitiveRestartEnable = false,
        };

        const vk::PipelineRasterizationStateCreateInfo cursor_raster = {
            .depthClampEnable = false,
            .rasterizerDiscardEnable = false,
            .cullMode = vk::CullModeFlagBits::eNone,
            .frontFace = vk::FrontFace::eClockwise,
            .depthBiasEnable = false,
            .lineWidth = 1.0f,
        };

        const vk::PipelineMultisampleStateCreateInfo cursor_multisample = {
            .rasterizationSamples = vk::SampleCountFlagBits::e1,
            .sampleShadingEnable = false,
        };

        const vk::PipelineColorBlendAttachmentState cursor_blend_attachment = {
            .blendEnable = true,
            .srcColorBlendFactor = vk::BlendFactor::eOneMinusDstColor,
            .dstColorBlendFactor = vk::BlendFactor::eOneMinusSrcColor,
            .colorBlendOp = vk::BlendOp::eAdd,
            .srcAlphaBlendFactor = vk::BlendFactor::eOne,
            .dstAlphaBlendFactor = vk::BlendFactor::eZero,
            .alphaBlendOp = vk::BlendOp::eAdd,
            .colorWriteMask = vk::ColorComponentFlagBits::eR | vk::ColorComponentFlagBits::eG |
                              vk::ColorComponentFlagBits::eB | vk::ColorComponentFlagBits::eA,
        };

        const vk::PipelineColorBlendStateCreateInfo cursor_color_blending = {
            .logicOpEnable = false,
            .attachmentCount = 1,
            .pAttachments = &cursor_blend_attachment,
        };

        const vk::Viewport placeholder_vp = {0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f};
        const vk::Rect2D placeholder_sc = {{0, 0}, {1, 1}};
        const vk::PipelineViewportStateCreateInfo cursor_viewport = {
            .viewportCount = 1,
            .pViewports = &placeholder_vp,
            .scissorCount = 1,
            .pScissors = &placeholder_sc,
        };

        const std::array cursor_dynamic_states = {
            vk::DynamicState::eViewport,
            vk::DynamicState::eScissor,
        };

        const vk::PipelineDynamicStateCreateInfo cursor_dynamic = {
            .dynamicStateCount = static_cast<u32>(cursor_dynamic_states.size()),
            .pDynamicStates = cursor_dynamic_states.data(),
        };

        const vk::PipelineDepthStencilStateCreateInfo cursor_depth = {
            .depthTestEnable = false,
            .depthWriteEnable = false,
            .depthCompareOp = vk::CompareOp::eAlways,
            .depthBoundsTestEnable = false,
            .stencilTestEnable = false,
        };

        const std::array cursor_shader_stages = {
            vk::PipelineShaderStageCreateInfo{
                .stage = vk::ShaderStageFlagBits::eVertex,
                .module = cursor_vertex_shader,
                .pName = "main",
            },
            vk::PipelineShaderStageCreateInfo{
                .stage = vk::ShaderStageFlagBits::eFragment,
                .module = cursor_fragment_shader,
                .pName = "main",
            },
        };

        const vk::GraphicsPipelineCreateInfo cursor_pipeline_info = {
            .stageCount = static_cast<u32>(cursor_shader_stages.size()),
            .pStages = cursor_shader_stages.data(),
            .pVertexInputState = &cursor_vertex_input,
            .pInputAssemblyState = &cursor_input_assembly,
            .pViewportState = &cursor_viewport,
            .pRasterizationState = &cursor_raster,
            .pMultisampleState = &cursor_multisample,
            .pDepthStencilState = &cursor_depth,
            .pColorBlendState = &cursor_color_blending,
            .pDynamicState = &cursor_dynamic,
            .layout = *cursor_pipeline_layout,
            .renderPass = main_present_window.Renderpass(),
        };

        const auto [result, pipeline] =
            instance.GetDevice().createGraphicsPipeline({}, cursor_pipeline_info);
        ASSERT_MSG(result == vk::Result::eSuccess, "Unable to build cursor pipeline");
        cursor_pipeline = pipeline;
    }
}

void RendererVulkan::CreateScreenTextures() {
    const vk::Device device = instance.GetDevice();
    // The screen textures only hold the LCD fill color, framebuffers are displayed from the
    // rasterizer cache.
    // TODO(PabloMK7): Cleanup all of this code because on practice only the fill texture is used.
    constexpr vk::Format format = vk::Format::eR8G8B8A8Unorm;
    const vk::ImageCreateInfo image_info = {
        .imageType = vk::ImageType::e2D,
        .format = format,
        .extent = {1, 1, 1},
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = vk::SampleCountFlagBits::e1,
        .usage = vk::ImageUsageFlagBits::eSampled | vk::ImageUsageFlagBits::eTransferDst,
    };

    const VmaAllocationCreateInfo alloc_info = {
        .flags = VMA_ALLOCATION_CREATE_WITHIN_BUDGET_BIT,
        .usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
        .requiredFlags = 0,
        .preferredFlags = 0,
        .pool = VK_NULL_HANDLE,
        .pUserData = nullptr,
    };

    for (auto& info : screen_infos) {
        TextureInfo& texture = info.texture;
        VkImage unsafe_image{};
        VkImageCreateInfo unsafe_image_info = static_cast<VkImageCreateInfo>(image_info);

        VkResult result = vmaCreateImage(instance.GetAllocator(), &unsafe_image_info, &alloc_info,
                                         &unsafe_image, &texture.allocation, nullptr);
        if (result != VK_SUCCESS) [[unlikely]] {
            LOG_CRITICAL(Render_Vulkan, "Failed allocating texture with error {}", result);
            UNREACHABLE();
        }
        texture.image = vk::Image{unsafe_image};

        const vk::ImageViewCreateInfo view_info = {
            .image = texture.image,
            .viewType = vk::ImageViewType::e2D,
            .format = format,
            .subresourceRange{
                .aspectMask = vk::ImageAspectFlagBits::eColor,
                .baseMipLevel = 0,
                .levelCount = 1,
                .baseArrayLayer = 0,
                .layerCount = 1,
            },
        };
        texture.image_view = device.createImageView(view_info);
        info.image_view = texture.image_view;

        FillScreen(Common::MakeVec<u8>(0, 0, 0), texture);
    }
}

void RendererVulkan::FillScreen(Common::Vec3<u8> color, const TextureInfo& texture) {
    const vk::ClearColorValue clear_color = {
        .float32 =
            std::array{
                color.r() / 255.0f,
                color.g() / 255.0f,
                color.b() / 255.0f,
                1.0f,
            },
    };

    renderpass_cache.EndRendering(RenderPassFlushReason::ClearTarget);
    scheduler.Record([image = texture.image, clear_color](vk::CommandBuffer cmdbuf) {
        const vk::ImageSubresourceRange range = {
            .aspectMask = vk::ImageAspectFlagBits::eColor,
            .baseMipLevel = 0,
            .levelCount = VK_REMAINING_MIP_LEVELS,
            .baseArrayLayer = 0,
            .layerCount = VK_REMAINING_ARRAY_LAYERS,
        };

        const vk::ImageMemoryBarrier pre_barrier = {
            .srcAccessMask = vk::AccessFlagBits::eShaderRead,
            .dstAccessMask = vk::AccessFlagBits::eTransferWrite,
            .oldLayout = vk::ImageLayout::eUndefined,
            .newLayout = vk::ImageLayout::eTransferDstOptimal,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = image,
            .subresourceRange = range,
        };

        const vk::ImageMemoryBarrier post_barrier = {
            .srcAccessMask = vk::AccessFlagBits::eTransferWrite,
            .dstAccessMask = vk::AccessFlagBits::eShaderRead,
            .oldLayout = vk::ImageLayout::eTransferDstOptimal,
            .newLayout = vk::ImageLayout::eGeneral,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = image,
            .subresourceRange = range,
        };

        cmdbuf.pipelineBarrier(vk::PipelineStageFlagBits::eFragmentShader,
                               vk::PipelineStageFlagBits::eTransfer,
                               vk::DependencyFlagBits::eByRegion, {}, {}, pre_barrier);

        cmdbuf.clearColorImage(image, vk::ImageLayout::eTransferDstOptimal, clear_color, range);

        cmdbuf.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
                               vk::PipelineStageFlagBits::eFragmentShader,
                               vk::DependencyFlagBits::eByRegion, {}, {}, post_barrier);
    });
}

void RendererVulkan::ReloadPipeline(Settings::StereoRenderOption render_3d) {
    const auto upscaling_mode = Settings::values.upscaling_mode.GetValue();
    const bool fsr_enabled = upscaling_mode == Settings::UpscalingMode::Fsr1Easu;
    switch (render_3d) {
    case Settings::StereoRenderOption::Anaglyph:
        current_pipeline = 1;
        if (fsr_enabled) {
            LOG_WARNING(Render_Vulkan,
                        "Anaglyph 3D does not support FSR1 upscaling yet; using linear present");
        }
        break;
    case Settings::StereoRenderOption::Interlaced:
    case Settings::StereoRenderOption::ReverseInterlaced:
        current_pipeline = 2;
        draw_info.reverse_interlaced = render_3d == Settings::StereoRenderOption::ReverseInterlaced;
        if (fsr_enabled) {
            LOG_WARNING(Render_Vulkan,
                        "Interlaced 3D does not support FSR1 upscaling yet; using linear present");
        }
        break;
    default:
        current_pipeline = fsr_enabled ? 3 : 0;
        break;
    }
}

void RendererVulkan::DrawSingleScreen(u32 screen_id, float x, float y, float w, float h,
                                      Layout::DisplayOrientation orientation) {
    const ScreenInfo& screen_info = screen_infos[screen_id];
    const auto& texcoords = screen_info.texcoords;

    std::array<ScreenRectVertex, 4> vertices;
    switch (orientation) {
    case Layout::DisplayOrientation::Landscape:
        vertices = {{
            ScreenRectVertex(x, y, texcoords.bottom, texcoords.left),
            ScreenRectVertex(x + w, y, texcoords.bottom, texcoords.right),
            ScreenRectVertex(x, y + h, texcoords.top, texcoords.left),
            ScreenRectVertex(x + w, y + h, texcoords.top, texcoords.right),
        }};
        break;
    case Layout::DisplayOrientation::Portrait:
        vertices = {{
            ScreenRectVertex(x, y, texcoords.bottom, texcoords.right),
            ScreenRectVertex(x + w, y, texcoords.top, texcoords.right),
            ScreenRectVertex(x, y + h, texcoords.bottom, texcoords.left),
            ScreenRectVertex(x + w, y + h, texcoords.top, texcoords.left),
        }};
        std::swap(h, w);
        break;
    case Layout::DisplayOrientation::LandscapeFlipped:
        vertices = {{
            ScreenRectVertex(x, y, texcoords.top, texcoords.right),
            ScreenRectVertex(x + w, y, texcoords.top, texcoords.left),
            ScreenRectVertex(x, y + h, texcoords.bottom, texcoords.right),
            ScreenRectVertex(x + w, y + h, texcoords.bottom, texcoords.left),
        }};
        break;
    case Layout::DisplayOrientation::PortraitFlipped:
        vertices = {{
            ScreenRectVertex(x, y, texcoords.top, texcoords.left),
            ScreenRectVertex(x + w, y, texcoords.bottom, texcoords.left),
            ScreenRectVertex(x, y + h, texcoords.top, texcoords.right),
            ScreenRectVertex(x + w, y + h, texcoords.bottom, texcoords.right),
        }};
        std::swap(h, w);
        break;
    default:
        LOG_ERROR(Render_Vulkan, "Unknown DisplayOrientation: {}", orientation);
        break;
    }

    const u64 size = sizeof(ScreenRectVertex) * vertices.size();
    auto [data, offset, invalidate] = vertex_buffer.Map(size, 16);
    std::memcpy(data, vertices.data(), size);
    vertex_buffer.Commit(size);

    const u32 scale_factor = GetResolutionScaleFactor();
    u32 source_width = screen_info.source_width != 0
                           ? screen_info.source_width
                           : screen_info.texture.width * scale_factor;
    u32 source_height = screen_info.source_height != 0
                            ? screen_info.source_height
                            : screen_info.texture.height * scale_factor;
    if (Settings::IsSwinIRTextureFilter(Settings::values.texture_filter.GetValue()) &&
        ai_has_texture[screen_id] && ai_textures[screen_id].image_view &&
        static_cast<VkImageView>(screen_info.image_view) ==
            static_cast<VkImageView>(ai_textures[screen_id].image_view)) {
        source_width = ai_textures[screen_id].width;
        source_height = ai_textures[screen_id].height;
    }
    draw_info.i_resolution =
        Common::MakeVec(static_cast<f32>(source_width), static_cast<f32>(source_height),
                        1.0f / static_cast<f32>(source_width),
                        1.0f / static_cast<f32>(source_height));
    draw_info.o_resolution = Common::MakeVec(h, w, 1.0f / h, 1.0f / w);
    draw_info.screen_id_l = screen_id;

    scheduler.Record([this, offset = offset, info = draw_info](vk::CommandBuffer cmdbuf) {
        const u32 first_vertex = static_cast<u32>(offset) / sizeof(ScreenRectVertex);
        cmdbuf.pushConstants(*present_pipeline_layout,
                             vk::ShaderStageFlagBits::eFragment | vk::ShaderStageFlagBits::eVertex,
                             0, sizeof(info), &info);

        cmdbuf.bindVertexBuffers(0, vertex_buffer.Handle(), {0});
        cmdbuf.draw(4, 1, first_vertex, 0);
    });
}

void RendererVulkan::DrawSingleScreenStereo(u32 screen_id_l, u32 screen_id_r, float x, float y,
                                            float w, float h,
                                            Layout::DisplayOrientation orientation) {
    const ScreenInfo& screen_info_l = screen_infos[screen_id_l];
    const auto& texcoords = screen_info_l.texcoords;

    std::array<ScreenRectVertex, 4> vertices;
    switch (orientation) {
    case Layout::DisplayOrientation::Landscape:
        vertices = {{
            ScreenRectVertex(x, y, texcoords.bottom, texcoords.left),
            ScreenRectVertex(x + w, y, texcoords.bottom, texcoords.right),
            ScreenRectVertex(x, y + h, texcoords.top, texcoords.left),
            ScreenRectVertex(x + w, y + h, texcoords.top, texcoords.right),
        }};
        break;
    case Layout::DisplayOrientation::Portrait:
        vertices = {{
            ScreenRectVertex(x, y, texcoords.bottom, texcoords.right),
            ScreenRectVertex(x + w, y, texcoords.top, texcoords.right),
            ScreenRectVertex(x, y + h, texcoords.bottom, texcoords.left),
            ScreenRectVertex(x + w, y + h, texcoords.top, texcoords.left),
        }};
        std::swap(h, w);
        break;
    case Layout::DisplayOrientation::LandscapeFlipped:
        vertices = {{
            ScreenRectVertex(x, y, texcoords.top, texcoords.right),
            ScreenRectVertex(x + w, y, texcoords.top, texcoords.left),
            ScreenRectVertex(x, y + h, texcoords.bottom, texcoords.right),
            ScreenRectVertex(x + w, y + h, texcoords.bottom, texcoords.left),
        }};
        break;
    case Layout::DisplayOrientation::PortraitFlipped:
        vertices = {{
            ScreenRectVertex(x, y, texcoords.top, texcoords.left),
            ScreenRectVertex(x + w, y, texcoords.bottom, texcoords.left),
            ScreenRectVertex(x, y + h, texcoords.top, texcoords.right),
            ScreenRectVertex(x + w, y + h, texcoords.bottom, texcoords.right),
        }};
        std::swap(h, w);
        break;
    default:
        LOG_ERROR(Render_Vulkan, "Unknown DisplayOrientation: {}", orientation);
        break;
    }

    const u64 size = sizeof(ScreenRectVertex) * vertices.size();
    auto [data, offset, invalidate] = vertex_buffer.Map(size, 16);
    std::memcpy(data, vertices.data(), size);
    vertex_buffer.Commit(size);

    const u32 scale_factor = GetResolutionScaleFactor();
    u32 source_width = screen_info_l.source_width != 0
                           ? screen_info_l.source_width
                           : screen_info_l.texture.width * scale_factor;
    u32 source_height = screen_info_l.source_height != 0
                            ? screen_info_l.source_height
                            : screen_info_l.texture.height * scale_factor;
    if (Settings::IsSwinIRTextureFilter(Settings::values.texture_filter.GetValue()) &&
        ai_has_texture[screen_id_l] && ai_textures[screen_id_l].image_view &&
        static_cast<VkImageView>(screen_info_l.image_view) ==
            static_cast<VkImageView>(ai_textures[screen_id_l].image_view)) {
        source_width = ai_textures[screen_id_l].width;
        source_height = ai_textures[screen_id_l].height;
    }
    draw_info.i_resolution =
        Common::MakeVec(static_cast<f32>(source_width), static_cast<f32>(source_height),
                        1.0f / static_cast<f32>(source_width),
                        1.0f / static_cast<f32>(source_height));
    draw_info.o_resolution = Common::MakeVec(h, w, 1.0f / h, 1.0f / w);
    draw_info.screen_id_l = screen_id_l;
    draw_info.screen_id_r = screen_id_r;

    scheduler.Record([this, offset = offset, info = draw_info](vk::CommandBuffer cmdbuf) {
        const u32 first_vertex = static_cast<u32>(offset) / sizeof(ScreenRectVertex);
        cmdbuf.pushConstants(*present_pipeline_layout,
                             vk::ShaderStageFlagBits::eFragment | vk::ShaderStageFlagBits::eVertex,
                             0, sizeof(info), &info);

        cmdbuf.bindVertexBuffers(0, vertex_buffer.Handle(), {0});
        cmdbuf.draw(4, 1, first_vertex, 0);
    });
}

void RendererVulkan::ApplySecondLayerOpacity(float alpha) {
    scheduler.Record([alpha](vk::CommandBuffer cmdbuf) {
        const std::array<float, 4> blend_constants = {0.0f, 0.0f, 0.0f, alpha};
        cmdbuf.setBlendConstants(blend_constants.data());
    });
}

void RendererVulkan::DrawTopScreen(const Layout::FramebufferLayout& layout,
                                   const Common::Rectangle<u32>& top_screen) {
    if (!layout.top_screen_enabled) {
        return;
    }
    int leftside, rightside;
    leftside = Settings::values.swap_eyes_3d.GetValue() ? 1 : 0;
    rightside = Settings::values.swap_eyes_3d.GetValue() ? 0 : 1;
    const float top_screen_left = static_cast<float>(top_screen.left);
    const float top_screen_top = static_cast<float>(top_screen.top);
    const float top_screen_width = static_cast<float>(top_screen.GetWidth());
    const float top_screen_height = static_cast<float>(top_screen.GetHeight());

    const auto orientation = layout.is_rotated ? Layout::DisplayOrientation::Landscape
                                               : Layout::DisplayOrientation::Portrait;
    switch (layout.render_3d_mode) {
    case Settings::StereoRenderOption::Off: {
        const int eye = static_cast<int>(Settings::values.mono_render_option.GetValue());
        DrawSingleScreen(eye, top_screen_left, top_screen_top, top_screen_width, top_screen_height,
                         orientation);
        break;
    }
    case Settings::StereoRenderOption::SideBySide: {
        DrawSingleScreen(leftside, top_screen_left / 2, top_screen_top, top_screen_width / 2,
                         top_screen_height, orientation);
        draw_info.layer = 1;
        DrawSingleScreen(rightside, static_cast<float>((top_screen_left / 2) + (layout.width / 2)),
                         top_screen_top, top_screen_width / 2, top_screen_height, orientation);
        break;
    }
    case Settings::StereoRenderOption::SideBySideFull: {
        DrawSingleScreen(leftside, top_screen_left, top_screen_top, top_screen_width,
                         top_screen_height, orientation);
        draw_info.layer = 1;
        DrawSingleScreen(rightside, top_screen_left + layout.width / 2, top_screen_top,
                         top_screen_width, top_screen_height, orientation);
        break;
    }
    case Settings::StereoRenderOption::CardboardVR: {
        DrawSingleScreen(leftside, top_screen_left, top_screen_top, top_screen_width,
                         top_screen_height, orientation);
        draw_info.layer = 1;
        DrawSingleScreen(
            rightside,
            static_cast<float>(layout.cardboard.top_screen_right_eye + (layout.width / 2)),
            top_screen_top, top_screen_width, top_screen_height, orientation);
        break;
    }
    case Settings::StereoRenderOption::Anaglyph:
    case Settings::StereoRenderOption::Interlaced:
    case Settings::StereoRenderOption::ReverseInterlaced: {
        DrawSingleScreenStereo(leftside, rightside, top_screen_left, top_screen_top,
                               top_screen_width, top_screen_height, orientation);
        break;
    }
    }
}

void RendererVulkan::DrawBottomScreen(const Layout::FramebufferLayout& layout,
                                      const Common::Rectangle<u32>& bottom_screen) {
    if (!layout.bottom_screen_enabled) {
        return;
    }

    const float bottom_screen_left = static_cast<float>(bottom_screen.left);
    const float bottom_screen_top = static_cast<float>(bottom_screen.top);
    const float bottom_screen_width = static_cast<float>(bottom_screen.GetWidth());
    const float bottom_screen_height = static_cast<float>(bottom_screen.GetHeight());

    const auto orientation = layout.is_rotated ? Layout::DisplayOrientation::Landscape
                                               : Layout::DisplayOrientation::Portrait;

    switch (layout.render_3d_mode) {
    case Settings::StereoRenderOption::Off: {
        DrawSingleScreen(2, bottom_screen_left, bottom_screen_top, bottom_screen_width,
                         bottom_screen_height, orientation);

        break;
    }
    case Settings::StereoRenderOption::SideBySide: // Bottom screen is identical on both sides
    {
        DrawSingleScreen(2, bottom_screen_left / 2, bottom_screen_top, bottom_screen_width / 2,
                         bottom_screen_height, orientation);
        draw_info.layer = 1;
        DrawSingleScreen(2, static_cast<float>((bottom_screen_left / 2) + (layout.width / 2)),
                         bottom_screen_top, bottom_screen_width / 2, bottom_screen_height,
                         orientation);
        break;
    }
    case Settings::StereoRenderOption::SideBySideFull: {
        DrawSingleScreen(2, bottom_screen_left, bottom_screen_top, bottom_screen_width,
                         bottom_screen_height, orientation);
        draw_info.layer = 1;
        DrawSingleScreen(2, bottom_screen_left + layout.width / 2, bottom_screen_top,
                         bottom_screen_width, bottom_screen_height, orientation);
        break;
    }
    case Settings::StereoRenderOption::CardboardVR: {
        DrawSingleScreen(2, bottom_screen_left, bottom_screen_top, bottom_screen_width,
                         bottom_screen_height, orientation);
        draw_info.layer = 1;
        DrawSingleScreen(
            2, static_cast<float>(layout.cardboard.bottom_screen_right_eye + (layout.width / 2)),
            bottom_screen_top, bottom_screen_width, bottom_screen_height, orientation);
        break;
    }
    case Settings::StereoRenderOption::Anaglyph:
    case Settings::StereoRenderOption::Interlaced:
    case Settings::StereoRenderOption::ReverseInterlaced: {
        DrawSingleScreenStereo(2, 2, bottom_screen_left, bottom_screen_top, bottom_screen_width,
                               bottom_screen_height, orientation);
        break;
    }
    }
}

void RendererVulkan::DrawScreens(Frame* frame, const Layout::FramebufferLayout& layout,
                                 bool flipped) {
    if (settings.bg_color_update_requested.exchange(false)) {
        clear_color.float32[0] = Settings::values.bg_red.GetValue();
        clear_color.float32[1] = Settings::values.bg_green.GetValue();
        clear_color.float32[2] = Settings::values.bg_blue.GetValue();
    }
    if (settings.shader_update_requested.exchange(false)) {
        ReloadPipeline(layout.render_3d_mode);
    }

    PrepareDraw(frame, layout);

    const auto& top_screen = layout.top_screen;
    const auto& bottom_screen = layout.bottom_screen;
    draw_info.modelview = MakeOrthographicMatrix(layout.width, layout.height);
    draw_info.upscaling_strength =
        static_cast<f32>(Settings::values.upscaling_strength.GetValue()) / 100.0f;
    draw_info.upscaling_screen = static_cast<int>(Settings::values.upscaling_screen.GetValue());

    draw_info.layer = 0;

    // Apply the initial default opacity value; Needed to avoid flickering
    ApplySecondLayerOpacity(1.0f);

    if (!Settings::values.swap_screen.GetValue()) {
        DrawTopScreen(layout, top_screen);
        draw_info.layer = 0;
        if (layout.bottom_opacity < 1) {
            ApplySecondLayerOpacity(layout.bottom_opacity);
        }
        DrawBottomScreen(layout, bottom_screen);
    } else {
        DrawBottomScreen(layout, bottom_screen);
        draw_info.layer = 0;
        if (layout.top_opacity < 1) {
            ApplySecondLayerOpacity(layout.top_opacity);
        }
        DrawTopScreen(layout, top_screen);
    }

    if (layout.additional_screen_enabled) {
        const auto& additional_screen = layout.additional_screen;
        if (!layout.additional_screen_is_bottom) {
            DrawTopScreen(layout, additional_screen);
        } else {
            DrawBottomScreen(layout, additional_screen);
        }
    }

    DrawCursor(layout);

    scheduler.Record([](vk::CommandBuffer cmdbuf) { cmdbuf.endRenderPass(); });
    scheduler.EndGpuScope(present_gpu_scope);
    present_gpu_scope = {};
}

void RendererVulkan::DrawCursor(const Layout::FramebufferLayout& layout) {
    const auto cursor = render_window.GetCursorInfo();
    if (!cursor.visible) {
        return;
    }

    const float buf_w = static_cast<float>(layout.width);
    const float buf_h = static_cast<float>(layout.height);

    // Convert from bottom-screen-local to layout-absolute, then to NDC
    const float abs_x = layout.bottom_screen.left + cursor.projected_x;
    const float abs_y = layout.bottom_screen.top + cursor.projected_y;
    const float cx = (abs_x / buf_w) * 2.0f - 1.0f;
    const float cy = (abs_y / buf_h) * 2.0f - 1.0f;
    const float ratio = static_cast<float>(layout.bottom_screen.GetHeight()) / 30.0f;
    const float rw = ratio / buf_w;
    const float rh = ratio / buf_h;

    // Bottom screen bounds in NDC
    const float bl = (layout.bottom_screen.left / buf_w) * 2.0f - 1.0f;
    const float bt = (layout.bottom_screen.top / buf_h) * 2.0f - 1.0f;
    const float br = (layout.bottom_screen.right / buf_w) * 2.0f - 1.0f;
    const float bb = (layout.bottom_screen.bottom / buf_h) * 2.0f - 1.0f;

    // Crosshair geometry clamped to bottom screen bounds
    const float vl = std::fmax(cx - rw / 5.0f, bl);
    const float vr = std::fmin(cx + rw / 5.0f, br);
    const float vt = std::fmax(cy - rh, bt);
    const float vb = std::fmin(cy + rh, bb);

    const float hl = std::fmax(cx - rw, bl);
    const float hr = std::fmin(cx + rw, br);
    const float ht = std::fmax(cy - rh / 5.0f, bt);
    const float hb = std::fmin(cy + rh / 5.0f, bb);

    // 12 vertices = 4 triangles (2 for vertical bar, 2 for horizontal bar)
    // clang-format off
    const float vertices[] = {
        // Vertical bar
        vl, vt,  vr, vt,  vr, vb,
        vl, vt,  vr, vb,  vl, vb,
        // Horizontal bar
        hl, ht,  hr, ht,  hr, hb,
        hl, ht,  hr, hb,  hl, hb,
    };
    // clang-format on

    const u64 size = sizeof(vertices);
    auto [data, offset, invalidate] = vertex_buffer.Map(size, 16);
    std::memcpy(data, vertices, size);
    vertex_buffer.Commit(size);

    scheduler.Record([this, offset = offset, pipeline = cursor_pipeline](vk::CommandBuffer cmdbuf) {
        cmdbuf.bindPipeline(vk::PipelineBindPoint::eGraphics, pipeline);
        cmdbuf.bindVertexBuffers(0, vertex_buffer.Handle(), {0});
        const u32 first_vertex = static_cast<u32>(offset) / (sizeof(float) * 2);
        cmdbuf.draw(12, 1, first_vertex, 0);
    });
}

void RendererVulkan::SwapBuffers() {
    const u64 frame_id = GetCurrentFrame();
    system.perf_stats->StartSwap();
    screenRendered = false;
#ifndef ANDROID
    if (Settings::values.layout_option.GetValue() == Settings::LayoutOption::SeparateWindows) {
        ASSERT(secondary_window);
        secondaryWindowEnabled = true;
    } else {
        secondaryWindowEnabled = false;
    }
#endif

#ifdef ANDROID
    if (secondary_window && secondary_window->IsSecondaryDisplayActive()) {
        secondaryWindowEnabled = true;
    } else {
        secondaryWindowEnabled = false;
    }
#endif

    const Layout::FramebufferLayout& layout = render_window.GetFramebufferLayout();
    PrepareRendertarget();
    RenderScreenshot();
    isSecondaryWindow = false;
    RenderToWindow(main_present_window, layout, false);
#ifndef ANDROID
    if (Settings::values.layout_option.GetValue() == Settings::LayoutOption::SeparateWindows) {
        ASSERT(secondary_window);
        const auto& secondary_layout = secondary_window->GetFramebufferLayout();
        if (!secondary_present_window_ptr) {
            secondary_present_window_ptr = std::make_unique<PresentWindow>(
                *secondary_window, instance, scheduler, IsLowRefreshRate());
        }
        isSecondaryWindow = true;
        RenderToWindow(*secondary_present_window_ptr, secondary_layout, false);
        secondary_window->PollEvents();
    }
#endif

#ifdef ANDROID
    if (secondary_window && secondaryWindowEnabled) {
        const auto& secondary_layout = secondary_window->GetFramebufferLayout();
        if (!secondary_present_window_ptr) {
            secondary_present_window_ptr = std::make_unique<PresentWindow>(
                *secondary_window, instance, scheduler, IsLowRefreshRate());
        }
        isSecondaryWindow = true;
        RenderToWindow(*secondary_present_window_ptr, secondary_layout, false);
        secondary_window->PollEvents();
    }
#endif
    if (screenRendered) {
        rasterizer.FinishDisplayAliases();
    }
    // Submit the work of a skipped frame without waiting for the GPU.
    if (!screenRendered) {
        scheduler.Flush();
    }

    system.perf_stats->EndSwap();
    rasterizer.TickFrame();
    if (auto* waits = scheduler.GetFrameWaits()) {
        system.perf_stats->RecordVulkanFrame(waits->Take(), frame_id);
    }
    scheduler.MarkGpuFrameComplete(frame_id);
    if (scheduler.IsGpuTimingEnabled() && system.perf_stats) {
        std::vector<std::pair<u64, Core::GpuFrameSample>> samples;
        scheduler.CollectGpuFrames(samples);
        for (const auto& [sample_frame, sample] : samples) {
            system.perf_stats->RecordGpuFrame(sample_frame, sample);
        }
    }
    scheduler.SetGpuFrame(frame_id + 1);
    EndFrame();
}

void RendererVulkan::LimitFramesAheadOfGpu() {
    if (previous_game_frame_tick != 0) {
        scheduler.Wait(previous_game_frame_tick);
    }
    previous_game_frame_tick = scheduler.CurrentTick() - 1;
}

void RendererVulkan::RenderScreenshot() {
    if (!settings.screenshot_requested.exchange(false)) {
        return;
    }

    if (!TryRenderScreenshotWithHostMemory()) {
        RenderScreenshotWithStagingCopy();
    }

    settings.screenshot_complete_callback(false);
}

void RendererVulkan::RenderScreenshotWithStagingCopy() {
    const vk::Device device = instance.GetDevice();

    const Layout::FramebufferLayout layout{settings.screenshot_framebuffer_layout};
    const u32 width = layout.width;
    const u32 height = layout.height;

    const std::size_t staging_size = static_cast<std::size_t>(width) * height * 4;
    const auto slot_index = AcquireAiStagingSlot(staging_size);
    AiStagingSlot* pooled_slot = slot_index ? &ai_staging_slots[*slot_index] : nullptr;
    vk::Buffer staging_buffer{};
    VmaAllocation staging_allocation = VK_NULL_HANDLE;
    VmaAllocationInfo staging_alloc_info{};
    void* staging_mapped = nullptr;
    if (pooled_slot) {
        staging_buffer = pooled_slot->buffer;
        staging_allocation = pooled_slot->allocation;
        staging_mapped = pooled_slot->mapped;
    } else {
        const vk::BufferCreateInfo staging_buffer_info = {
            .size = staging_size,
            .usage = vk::BufferUsageFlagBits::eTransferDst,
        };
        const VmaAllocationCreateInfo alloc_create_info = {
            .flags = VMA_ALLOCATION_CREATE_WITHIN_BUDGET_BIT |
                     VMA_ALLOCATION_CREATE_MAPPED_BIT |
                     VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT,
            .usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
            .requiredFlags = 0,
            .preferredFlags = 0,
            .pool = VK_NULL_HANDLE,
            .pUserData = nullptr,
        };
        VkBuffer unsafe_buffer{};
        VkBufferCreateInfo unsafe_buffer_info = static_cast<VkBufferCreateInfo>(staging_buffer_info);
        const VkResult result = vmaCreateBuffer(instance.GetAllocator(), &unsafe_buffer_info,
                                                &alloc_create_info, &unsafe_buffer,
                                                &staging_allocation, &staging_alloc_info);
        if (result != VK_SUCCESS) [[unlikely]] {
            LOG_CRITICAL(Render_Vulkan, "Failed allocating screenshot staging buffer: {}",
                         result);
            return;
        }
        staging_buffer = vk::Buffer{unsafe_buffer};
        staging_mapped = staging_alloc_info.pMappedData;
    }

    Frame frame{};
    main_present_window.RecreateFrame(&frame, width, height);

    DrawScreens(&frame, layout, false);

    scheduler.Record(
        [width, height, source_image = frame.image, staging_buffer](vk::CommandBuffer cmdbuf) {
            const vk::ImageMemoryBarrier read_barrier = {
                .srcAccessMask = vk::AccessFlagBits::eMemoryWrite,
                .dstAccessMask = vk::AccessFlagBits::eTransferRead,
                .oldLayout = vk::ImageLayout::eTransferSrcOptimal,
                .newLayout = vk::ImageLayout::eTransferSrcOptimal,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = source_image,
                .subresourceRange{
                    .aspectMask = vk::ImageAspectFlagBits::eColor,
                    .baseMipLevel = 0,
                    .levelCount = VK_REMAINING_MIP_LEVELS,
                    .baseArrayLayer = 0,
                    .layerCount = VK_REMAINING_ARRAY_LAYERS,
                },
            };
            const vk::ImageMemoryBarrier write_barrier = {
                .srcAccessMask = vk::AccessFlagBits::eTransferRead,
                .dstAccessMask = vk::AccessFlagBits::eMemoryWrite,
                .oldLayout = vk::ImageLayout::eTransferSrcOptimal,
                .newLayout = vk::ImageLayout::eTransferSrcOptimal,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = source_image,
                .subresourceRange{
                    .aspectMask = vk::ImageAspectFlagBits::eColor,
                    .baseMipLevel = 0,
                    .levelCount = VK_REMAINING_MIP_LEVELS,
                    .baseArrayLayer = 0,
                    .layerCount = VK_REMAINING_ARRAY_LAYERS,
                },
            };
            static constexpr vk::MemoryBarrier memory_write_barrier = {
                .srcAccessMask = vk::AccessFlagBits::eMemoryWrite,
                .dstAccessMask = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite,
            };

            const vk::BufferImageCopy image_copy = {
                .bufferOffset = 0,
                .bufferRowLength = 0,
                .bufferImageHeight = 0,
                .imageSubresource =
                    {
                        .aspectMask = vk::ImageAspectFlagBits::eColor,
                        .mipLevel = 0,
                        .baseArrayLayer = 0,
                        .layerCount = 1,
                    },
                .imageOffset = {0, 0, 0},
                .imageExtent = {width, height, 1},
            };

            cmdbuf.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
                                   vk::PipelineStageFlagBits::eTransfer,
                                   vk::DependencyFlagBits::eByRegion, {}, {}, read_barrier);
            cmdbuf.copyImageToBuffer(source_image, vk::ImageLayout::eTransferSrcOptimal,
                                     staging_buffer, image_copy);
            cmdbuf.pipelineBarrier(
                vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eAllCommands,
                vk::DependencyFlagBits::eByRegion, memory_write_barrier, {}, write_barrier);
        });

    // Ensure the copy is fully completed before saving the screenshot
    scheduler.Finish();

    // Copy backing image data to the QImage screenshot buffer
    vmaInvalidateAllocation(instance.GetAllocator(), staging_allocation, 0, staging_size);
    if (staging_mapped) {
        std::memcpy(settings.screenshot_bits, staging_mapped, staging_size);
    } else {
        LOG_ERROR(Render_Vulkan, "Screenshot staging buffer is not mapped");
    }

    // QImage::Format_RGB32 expects BGRA byte order. If the swapchain format is RGBA,
    // swap R and B channels so the screenshot colors are correct.
    if (main_present_window.GetSurfaceFormat() == vk::Format::eR8G8B8A8Unorm) {
        u8* pixels = static_cast<u8*>(settings.screenshot_bits);
        for (u32 i = 0; i < width * height; i++) {
            std::swap(pixels[i * 4 + 0], pixels[i * 4 + 2]);
        }
    }

    if (pooled_slot) {
        pooled_slot->in_use = false;
        pooled_slot->tick = 0;
    } else {
        vmaDestroyBuffer(instance.GetAllocator(), staging_buffer, staging_allocation);
    }

    // Destroy allocated resources
    vmaDestroyImage(instance.GetAllocator(), frame.image, frame.allocation);
    device.destroyFramebuffer(frame.framebuffer);
    device.destroyImageView(frame.image_view);
}

bool RendererVulkan::TryRenderScreenshotWithHostMemory() {
    // If the host-memory import alignment matches the allocation granularity of the platform, then
    // the entire span of memory can be trivially imported
    const bool trivial_import =
        instance.IsExternalMemoryHostSupported() &&
        instance.GetMinImportedHostPointerAlignment() == Common::GetPageSize();
    if (!trivial_import) {
        return false;
    }

    const vk::Device device = instance.GetDevice();

    const Layout::FramebufferLayout layout{settings.screenshot_framebuffer_layout};
    const u32 width = layout.width;
    const u32 height = layout.height;

    // For a span of memory [x, x + s], import [AlignDown(x, alignment), AlignUp(x + s, alignment)]
    // and maintain an offset to the start of the data
    const u64 import_alignment = instance.GetMinImportedHostPointerAlignment();
    const uintptr_t address = reinterpret_cast<uintptr_t>(settings.screenshot_bits);
    void* aligned_pointer = reinterpret_cast<void*>(Common::AlignDown(address, import_alignment));
    const u64 offset = address % import_alignment;
    const u64 aligned_size = Common::AlignUp(offset + width * height * 4ull, import_alignment);

    // Buffer<->Image mapping for the imported imported buffer
    const vk::BufferImageCopy buffer_image_copy = {
        .bufferOffset = offset,
        .bufferRowLength = 0,
        .bufferImageHeight = 0,
        .imageSubresource =
            {
                .aspectMask = vk::ImageAspectFlagBits::eColor,
                .mipLevel = 0,
                .baseArrayLayer = 0,
                .layerCount = 1,
            },
        .imageOffset = {0, 0, 0},
        .imageExtent = {width, height, 1},
    };

    const vk::MemoryHostPointerPropertiesEXT import_properties =
        device.getMemoryHostPointerPropertiesEXT(
            vk::ExternalMemoryHandleTypeFlagBits::eHostAllocationEXT, aligned_pointer);

    if (!import_properties.memoryTypeBits) {
        // Could not import memory
        return false;
    }

    const std::optional<u32> memory_type_index = FindMemoryType(
        instance.GetPhysicalDevice().getMemoryProperties(),
        vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent,
        import_properties.memoryTypeBits);

    if (!memory_type_index.has_value()) {
        // Could not find memory type index
        return false;
    }

    const vk::StructureChain<vk::MemoryAllocateInfo, vk::ImportMemoryHostPointerInfoEXT>
        allocation_chain = {
            vk::MemoryAllocateInfo{
                .allocationSize = aligned_size,
                .memoryTypeIndex = memory_type_index.value(),
            },
            vk::ImportMemoryHostPointerInfoEXT{
                .handleType = vk::ExternalMemoryHandleTypeFlagBits::eHostAllocationEXT,
                .pHostPointer = aligned_pointer,
            },
        };

    // Import host memory
    const vk::UniqueDeviceMemory imported_memory =
        device.allocateMemoryUnique(allocation_chain.get());

    const vk::StructureChain<vk::BufferCreateInfo, vk::ExternalMemoryBufferCreateInfo> buffer_info =
        {
            vk::BufferCreateInfo{
                .size = aligned_size,
                .usage = vk::BufferUsageFlagBits::eTransferDst,
                .sharingMode = vk::SharingMode::eExclusive,
            },
            vk::ExternalMemoryBufferCreateInfo{
                .handleTypes = vk::ExternalMemoryHandleTypeFlagBits::eHostAllocationEXT,
            },
        };

    // Bind imported memory to buffer
    const vk::UniqueBuffer imported_buffer = device.createBufferUnique(buffer_info.get());
    device.bindBufferMemory(imported_buffer.get(), imported_memory.get(), 0);

    Frame frame{};
    main_present_window.RecreateFrame(&frame, width, height);

    DrawScreens(&frame, layout, false);

    scheduler.Record([buffer_image_copy, source_image = frame.image,
                      imported_buffer = imported_buffer.get()](vk::CommandBuffer cmdbuf) {
        const vk::ImageMemoryBarrier read_barrier = {
            .srcAccessMask = vk::AccessFlagBits::eMemoryWrite,
            .dstAccessMask = vk::AccessFlagBits::eTransferRead,
            .oldLayout = vk::ImageLayout::eTransferSrcOptimal,
            .newLayout = vk::ImageLayout::eTransferSrcOptimal,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = source_image,
            .subresourceRange{
                .aspectMask = vk::ImageAspectFlagBits::eColor,
                .baseMipLevel = 0,
                .levelCount = VK_REMAINING_MIP_LEVELS,
                .baseArrayLayer = 0,
                .layerCount = VK_REMAINING_ARRAY_LAYERS,
            },
        };
        const vk::ImageMemoryBarrier write_barrier = {
            .srcAccessMask = vk::AccessFlagBits::eTransferRead,
            .dstAccessMask = vk::AccessFlagBits::eMemoryWrite,
            .oldLayout = vk::ImageLayout::eTransferSrcOptimal,
            .newLayout = vk::ImageLayout::eTransferSrcOptimal,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = source_image,
            .subresourceRange{
                .aspectMask = vk::ImageAspectFlagBits::eColor,
                .baseMipLevel = 0,
                .levelCount = VK_REMAINING_MIP_LEVELS,
                .baseArrayLayer = 0,
                .layerCount = VK_REMAINING_ARRAY_LAYERS,
            },
        };
        static constexpr vk::MemoryBarrier memory_write_barrier = {
            .srcAccessMask = vk::AccessFlagBits::eMemoryWrite,
            .dstAccessMask = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite,
        };

        cmdbuf.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
                               vk::PipelineStageFlagBits::eTransfer,
                               vk::DependencyFlagBits::eByRegion, {}, {}, read_barrier);
        cmdbuf.copyImageToBuffer(source_image, vk::ImageLayout::eTransferSrcOptimal,
                                 imported_buffer, buffer_image_copy);
        cmdbuf.pipelineBarrier(
            vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eAllCommands,
            vk::DependencyFlagBits::eByRegion, memory_write_barrier, {}, write_barrier);
    });

    // Ensure the copy is fully completed before saving the screenshot
    scheduler.Finish();

    // QImage::Format_RGB32 expects BGRA byte order. If the swapchain format is RGBA,
    // swap R and B channels so the screenshot colors are correct.
    if (main_present_window.GetSurfaceFormat() == vk::Format::eR8G8B8A8Unorm) {
        u8* pixels = static_cast<u8*>(settings.screenshot_bits);
        for (u32 i = 0; i < width * height; i++) {
            std::swap(pixels[i * 4 + 0], pixels[i * 4 + 2]);
        }
    }

    // Image data has been copied directly to host memory
    device.destroyFramebuffer(frame.framebuffer);
    device.destroyImageView(frame.image_view);

    return true;
}

void RendererVulkan::SavePipelineCache() {
    rasterizer.SavePipelineCache();
}

void RendererVulkan::NotifySurfaceChanged(bool is_second_window) {
    if (is_second_window) {
        if (secondary_present_window_ptr) {
            secondary_present_window_ptr->NotifySurfaceChanged();
        }
    } else {
        main_present_window.NotifySurfaceChanged();
    }
}

} // namespace Vulkan
