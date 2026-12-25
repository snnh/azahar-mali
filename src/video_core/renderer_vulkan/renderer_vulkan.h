// Copyright 2023-2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#pragma once

#include <chrono>
#include <optional>

#include "common/common_types.h"
#include "common/math_util.h"
#include "video_core/renderer_base.h"
#ifdef HAVE_LIBRETRO
#include "citra_libretro/libretro_vk.h"
#else
#include "video_core/renderer_vulkan/vk_instance.h"
#include "video_core/renderer_vulkan/vk_present_window.h"
#endif
#include "video_core/renderer_vulkan/vk_rasterizer.h"
#include "video_core/renderer_vulkan/vk_render_manager.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"

namespace Core {
class System;
}

namespace Memory {
class MemorySystem;
}

namespace Pica {
class PicaCore;
}

namespace Layout {
struct FramebufferLayout;
}

namespace VideoCore {
class GPU;
}

namespace Vulkan {

struct TextureInfo {
    u32 width;
    u32 height;
    vk::Image image;
    vk::ImageView image_view;
    VmaAllocation allocation;
};

struct ScreenInfo {
    TextureInfo texture;
    Common::Rectangle<f32> texcoords;
    vk::ImageView image_view;

    // Source image used by the AI upscaler. Filled by AccelerateDisplay().
    vk::Image source_image{};
    vk::Format source_format = vk::Format::eUndefined;
    u32 source_width = 0;
    u32 source_height = 0;
};

struct PresentUniformData {
    std::array<f32, 4 * 4> modelview;
    Common::Vec4f i_resolution;
    Common::Vec4f o_resolution;
    int screen_id_l = 0;
    int screen_id_r = 0;
    int layer = 0;
    int reverse_interlaced = 0;
    f32 upscaling_strength = 1.0f;
    int upscaling_screen = 0;
};
static_assert(sizeof(PresentUniformData) == 120,
              "PresentUniformData does not structure in shader!");

class RendererVulkan : public VideoCore::RendererBase {
    // 0: plain linear, 1: anaglyph, 2: interlaced, 3: plain FSR1 EASU.
    static constexpr std::size_t PRESENT_PIPELINES = 4;

public:
    explicit RendererVulkan(Core::System& system, Pica::PicaCore& pica, Frontend::EmuWindow& window,
                            Frontend::EmuWindow* secondary_window);
    ~RendererVulkan() override;

    [[nodiscard]] VideoCore::RasterizerInterface* Rasterizer() override {
        return &rasterizer;
    }

    void NotifySurfaceChanged(bool second) override;
    void SavePipelineCache() override;

    void SwapBuffers() override;
    void TryPresent(int timeout_ms, bool is_secondary) override {}

private:
    void ReloadPipeline(Settings::StereoRenderOption render_3d);
    void CompileShaders();
    void BuildLayouts();
    void BuildPipelines();
    void CreateScreenTextures();
    void ConfigureRenderPipeline();
    void PrepareRendertarget();
    void LimitFramesAheadOfGpu() override;
    void RenderScreenshot();
    void RenderScreenshotWithStagingCopy();
    bool TryRenderScreenshotWithHostMemory();
    void PrepareDraw(Frame* frame, const Layout::FramebufferLayout& layout);
    void RenderToWindow(PresentWindow& window, const Layout::FramebufferLayout& layout,
                        bool flipped);

    void DrawScreens(Frame* frame, const Layout::FramebufferLayout& layout, bool flipped);
    void DrawBottomScreen(const Layout::FramebufferLayout& layout,
                          const Common::Rectangle<u32>& bottom_screen);

    void DrawTopScreen(const Layout::FramebufferLayout& layout,
                       const Common::Rectangle<u32>& top_screen);
    void DrawSingleScreen(u32 screen_id, float x, float y, float w, float h,
                          Layout::DisplayOrientation orientation);
    void DrawSingleScreenStereo(u32 screen_id_l, u32 screen_id_r, float x, float y, float w,
                                float h, Layout::DisplayOrientation orientation);

    void ApplySecondLayerOpacity(float alpha);

    void DrawCursor(const Layout::FramebufferLayout& layout);

    void LoadFBToScreenInfo(const Pica::FramebufferConfig& framebuffer, ScreenInfo& screen_info,
                            bool right_eye);
    void FillScreen(Common::Vec3<u8> color, const TextureInfo& texture);

    static constexpr std::size_t AI_STAGING_SLOTS = 4;
    struct AiStagingSlot {
        vk::Buffer buffer{};
        VmaAllocation allocation = VK_NULL_HANDLE;
        void* mapped = nullptr;
        std::size_t size = 0;
        u64 tick = 0;
        bool in_use = false;
    };
    struct AiReadbackState {
        bool active = false;
        u32 screen_id = 0;
        std::size_t slot = 0;
        u32 width = 0;
        u32 height = 0;
        u32 src_width = 0;
        u32 src_height = 0;
        vk::Format source_format = vk::Format::eUndefined;
        std::size_t raw_size = 0;
        bool gpu_downsampled = false;
        u64 tick = 0;
    };

    bool EnsureAiStagingSlot(std::size_t index, std::size_t size);
    std::optional<std::size_t> AcquireAiStagingSlot(std::size_t size);
    void RefreshAiStagingSlots();
    bool EnsureAiReadbackImage(u32 width, u32 height);
    bool StartAiReadback(u32 screen_id, const ScreenInfo& info);
    bool FinishAiReadback(u32& screen_id, std::vector<u8>& rgba, u32& width, u32& height);
    bool EnsureAiTexture(TextureInfo& texture, u32 width, u32 height, vk::ImageUsageFlags usage);
    bool UploadAiTexture(u32 screen_id, const u8* data, u32 width, u32 height, u32 out_width,
                         u32 out_height);
    void ApplySwinIR();
    bool ShouldUpscaleScreen(u32 screen_id) const;

private:
    Memory::MemorySystem& memory;
    Pica::PicaCore& pica;

#ifdef HAVE_LIBRETRO
    LibRetroVKInstance instance;
#else
    Instance instance;
#endif
    Scheduler scheduler;
    RenderManager renderpass_cache;
    PresentWindow main_present_window;
    StreamBuffer vertex_buffer;
    DescriptorUpdateQueue update_queue;
    RasterizerVulkan rasterizer;
    std::unique_ptr<PresentWindow> secondary_present_window_ptr;
    DescriptorHeap present_heap;
    vk::UniquePipelineLayout present_pipeline_layout;
    std::array<vk::Pipeline, PRESENT_PIPELINES> present_pipelines;
    std::array<vk::ShaderModule, PRESENT_PIPELINES> present_shaders;
    std::array<vk::Sampler, 2> present_samplers;
    vk::ShaderModule present_vertex_shader;
    u32 current_pipeline = 0;

    std::array<ScreenInfo, 3> screen_infos{};
    PresentUniformData draw_info{};
    vk::ClearColorValue clear_color{};

    vk::ShaderModule cursor_vertex_shader{};
    vk::ShaderModule cursor_fragment_shader{};
    vk::Pipeline cursor_pipeline{};
    vk::UniquePipelineLayout cursor_pipeline_layout{};

    std::array<AiStagingSlot, AI_STAGING_SLOTS> ai_staging_slots{};
    AiReadbackState ai_readback{};
    vk::Image ai_readback_image{};
    VmaAllocation ai_readback_allocation = VK_NULL_HANDLE;
    u32 ai_readback_width = 0;
    u32 ai_readback_height = 0;
    bool ai_readback_layout_general = false;
    TextureInfo ai_upload_texture{};
    std::array<TextureInfo, 3> ai_textures{};
    std::array<bool, 3> ai_has_texture{};
    std::array<std::chrono::steady_clock::time_point, 3> ai_last_output{};
    u32 ai_next_screen = 0;
    bool ai_unavailable_logged = false;
    bool ai_format_warned = false;
    bool ai_timeout_logged = false;
    u32 ai_last_source_width = 0;
    u32 ai_last_source_height = 0;
    bool isSecondaryWindow;
    bool secondaryWindowEnabled;
    bool screenRendered;
    u64 previous_game_frame_tick{};
    Core::GpuTimestampToken present_gpu_scope{};
};

} // namespace Vulkan
