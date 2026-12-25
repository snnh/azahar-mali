// Copyright 2022-2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#pragma once

#include <array>
#include <cstddef>

#include "video_core/rasterizer_accelerated.h"
#include "video_core/renderer_vulkan/vk_descriptor_update_queue.h"
#include "video_core/renderer_vulkan/vk_pipeline_cache.h"
#include "video_core/renderer_vulkan/vk_render_manager.h"
#include "video_core/renderer_vulkan/vk_stream_buffer.h"
#include "video_core/renderer_vulkan/vk_texture_runtime.h"

namespace Frontend {
class EmuWindow;
}

namespace VideoCore {
class CustomTexManager;
class RendererBase;
} // namespace VideoCore

namespace Pica {
struct DisplayTransferConfig;
struct MemoryFillConfig;
struct FramebufferConfig;
} // namespace Pica

namespace Vulkan {

struct ScreenInfo;

class Instance;
class Scheduler;
class RenderManager;

class RasterizerVulkan : public VideoCore::RasterizerAccelerated {
public:
    explicit RasterizerVulkan(Memory::MemorySystem& memory, Pica::PicaCore& pica,
                              VideoCore::CustomTexManager& custom_tex_manager,
                              VideoCore::RendererBase& renderer, Frontend::EmuWindow& emu_window,
                              const Instance& instance, Scheduler& scheduler,
                              RenderManager& renderpass_cache, DescriptorUpdateQueue& update_queue,
                              u32 image_count);
    ~RasterizerVulkan() override;

    void TickFrame();
    void SavePipelineCache();
    void LoadDefaultDiskResources(const std::atomic_bool& stop_loading,
                                  const VideoCore::DiskResourceLoadCallback& callback) override;

    void DrawTriangles() override;
    void FlushAll() override;
    void FlushRegion(PAddr addr, u32 size) override;
    void InvalidateRegion(PAddr addr, u32 size) override;
    void FlushAndInvalidateRegion(PAddr addr, u32 size) override;
    void ClearAll(bool flush) override;
#ifdef ENABLE_SURFACE_VIEWER
    void SetSurfaceDebugTracking(bool enabled) override;
    std::optional<VideoCore::SurfaceCacheDebugInfo> GetSurfaceDebugInfo() override;
    VideoCore::SurfaceDebugImage ReadSurfaceForDebug(u32 index,
                                                     const VideoCore::SurfaceParams& params,
                                                     u32 level, bool upscaled) override;
    VideoCore::SurfaceDebugResult ImportSurfaceForDebug(u32 index,
                                                        const VideoCore::SurfaceParams& params,
                                                        const std::string& path,
                                                        bool upscaled) override;
    VideoCore::SurfaceDebugResult RevertSurfaceImportForDebug(
        u32 index, const VideoCore::SurfaceParams& params) override;
    VideoCore::SurfaceDebugResult SaveSurfaceToPackForDebug(u32 index,
                                                            const VideoCore::SurfaceParams& params,
                                                            u32 level) override;
#endif
    bool AccelerateDisplayTransfer(const Pica::DisplayTransferConfig& config) override;
    bool AccelerateTextureCopy(const Pica::DisplayTransferConfig& config) override;
    bool AccelerateFill(const Pica::MemoryFillConfig& config) override;
    bool AccelerateDisplay(const Pica::FramebufferConfig& config, PAddr framebuffer_addr,
                           u32 pixel_stride, ScreenInfo& screen_info);
    /// Records the WAR barrier after the present pass sampled deferred display sources. This is
    /// a no-op while deferred display transfers are disabled.
    void FinishDisplayAliases();
    bool AccelerateDrawBatch(bool is_indexed) override;
    void NoteDrawOverwrites(bool color, bool depth) override;

    /// Switches the disk resources to the specified title
    void SwitchDiskResources(u64 title_id) override;

    bool DiskResourcesLoadCrashed(u64 title_id) override;

private:
    /// Syncs pipeline state from PICA registers
    void SyncDrawState();

    /// Syncs and uploads the lighting, fog and proctex LUTs
    void SyncAndUploadLUTs();
    void SyncAndUploadLUTsLF();

    /// Syncs all enabled PICA texture units
    void SyncTextureUnits(const Framebuffer* framebuffer);

    /// Syncs all utility textures in the fragment shader.
    void SyncUtilityTextures(const Framebuffer* framebuffer);

    /// Binds the PICA shadow cube required for shadow mapping
    void BindShadowCube(const Pica::TexturingRegs::FullTextureConfig& texture,
                        vk::DescriptorSet texture_set);

    /// Binds a texture cube to texture unit 0
    void BindTextureCube(const Pica::TexturingRegs::FullTextureConfig& texture,
                         vk::DescriptorSet texture_set);

    /// Upload the uniform blocks to the uniform buffer object
    void UploadUniforms(bool accelerate_draw);

    /// Generic draw function for DrawTriangles and AccelerateDrawBatch
    bool Draw(bool accelerate, bool is_indexed);

    /// Internal implementation for AccelerateDrawBatch
    bool AccelerateDrawBatchInternal(bool is_indexed);

    /// Setup index array for AccelerateDrawBatch
    void SetupIndexArray();

    /// Setup vertex array for AccelerateDrawBatch
    void SetupVertexArray();

    /// Setup the fixed attribute emulation in vulkan
    void SetupFixedAttribs();

    /// Setup vertex shader for AccelerateDrawBatch
    bool SetupVertexShader();

    /// Setup geometry shader for AccelerateDrawBatch
    bool SetupGeometryShader();

    /// Creates the vertex layout struct used for software shader pipelines
    void MakeSoftwareVertexLayout();

private:
    struct TextureDescriptorKey {
        std::array<vk::ImageView, 4> views{};
        std::array<vk::Sampler, 4> samplers{};

        bool operator==(const TextureDescriptorKey&) const = default;
    };

    struct UtilityDescriptorKey {
        vk::ImageView view{};

        bool operator==(const UtilityDescriptorKey&) const = default;
    };

    template <typename Key>
    struct DescriptorCacheEntry {
        Key key{};
        vk::DescriptorSet set{};
        bool valid{};
    };

    static constexpr std::size_t TextureDescriptorCacheSize = 64;
    static constexpr std::size_t UtilityDescriptorCacheSize = 32;

    /// Marks both descriptor caches for clearing before the next draw.
    void InvalidateDescriptorCaches() {
        texture_descriptor_cache_dirty = true;
        utility_descriptor_cache_dirty = true;
    }

    /// Marks the texture descriptor cache for clearing before the next draw.
    void InvalidateTextureDescriptorCache() {
        texture_descriptor_cache_dirty = true;
    }

    void RefreshDescriptorCacheGeneration();
    void FlushTextureDescriptorCache();
    void FlushUtilityDescriptorCache();

    [[nodiscard]] static std::size_t TextureDescriptorKeyHash(const TextureDescriptorKey& key);
    [[nodiscard]] static std::size_t UtilityDescriptorKeyHash(const UtilityDescriptorKey& key);

    const Instance& instance;
    Scheduler& scheduler;
    RenderManager& renderpass_cache;
    DescriptorUpdateQueue& update_queue;
    PipelineCache pipeline_cache;
    TextureRuntime runtime;
    RasterizerCache res_cache;

    VertexLayout software_layout;
    std::array<u32, 16> binding_offsets{};
    std::array<bool, 16> enable_attributes{};
    std::array<vk::Buffer, 16> vertex_buffers;
    VertexArrayInfo vertex_info;
    PipelineInfo pipeline_info{};

    StreamBuffer stream_buffer;     ///< Vertex+Index buffer
    StreamBuffer uniform_buffer;    ///< Uniform buffer
    StreamBuffer texture_buffer;    ///< Texture buffer
    StreamBuffer texture_lf_buffer; ///< Texture Light-Fog buffer
    vk::UniqueBufferView texture_lf_view;
    vk::UniqueBufferView texture_rg_view;
    vk::UniqueBufferView texture_rgba_view;
    vk::DeviceSize uniform_buffer_alignment;
    u32 uniform_size_aligned_vs_pica;
    u32 uniform_size_aligned_vs;
    u32 uniform_size_aligned_fs;
    bool async_shaders{false};
    /// What the draw that comes next overwrites of the area it is confined to.
    bool next_draw_overwrites_color{};
    bool next_draw_overwrites_depth{};

    std::array<DescriptorCacheEntry<TextureDescriptorKey>, TextureDescriptorCacheSize>
        texture_descriptor_cache{};
    std::array<DescriptorCacheEntry<UtilityDescriptorKey>, UtilityDescriptorCacheSize>
        utility_descriptor_cache{};
    bool texture_descriptor_cache_dirty{};
    bool utility_descriptor_cache_dirty{};
    u64 descriptor_cache_generation{};
    u64 texture_descriptor_cache_hits{};
    u64 texture_descriptor_cache_misses{};
    u64 utility_descriptor_cache_hits{};
    u64 utility_descriptor_cache_misses{};
    u64 overwrite_hint_color{};
    u64 overwrite_hint_depth{};
    u64 overwrite_accept_color{};
    u64 overwrite_accept_depth{};
    u64 overwrite_reject_placement{};
    u64 overwrite_reject_partial{};
    u64 overwrite_reject_write{};
    u64 dt_dest_top{};
    u64 dt_dest_bottom{};
    u64 dt_dest_other{};
    u64 dt_src_top{};
    u64 dt_src_bottom{};
    u64 dt_src_other{};
    struct DisplayAliasSource {
        vk::Image image{};
        vk::ImageAspectFlags aspect{};
        vk::AccessFlags access{};
        vk::PipelineStageFlags stages{};
        u64 deferred_id{};
    };
    std::vector<DisplayAliasSource> display_alias_sources;
    u32 deferred_present_logs{};
    struct DtScreenBuffer {
        PAddr addr{};
        u32 bytes{};
        u32 screen{};
        u64 seen{};
    };
    std::array<DtScreenBuffer, 16> dt_screen_buffers{};
    u64 dt_screen_clock{};
    void NoteDtScreenBuffers();
    bool DtScreenBufferOverlaps(PAddr addr, PAddr size, u32 screen) const;
};

} // namespace Vulkan
