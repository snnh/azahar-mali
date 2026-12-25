// Copyright 2023-2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#pragma once

#include <span>
#include <vector>
#include "video_core/rasterizer_cache/framebuffer_base.h"
#include "video_core/rasterizer_cache/rasterizer_cache_base.h"
#include "video_core/rasterizer_cache/surface_base.h"
#include "video_core/rasterizer_cache/utils.h"
#include "video_core/renderer_vulkan/vk_blit_helper.h"
#include "video_core/renderer_vulkan/vk_instance.h"
#include "video_core/renderer_vulkan/vk_stream_buffer.h"

VK_DEFINE_HANDLE(VmaAllocation)

namespace VideoCore {
struct Material;
}

namespace Vulkan {

class Instance;
class RenderManager;
class Surface;
class DescriptorUpdateQueue;

enum Type {
    Current = -1,
    Base = 0,
    Scaled,
    MultiSampled,
    Custom,
    Copy,
    Num,
};

enum ViewType {
    Sample = 0,
    Mip0,
    Storage,
    Depth,
    Stencil,
    Max,
};

struct Handle {
    explicit Handle(const Instance& _instance) : instance(_instance) {}

    ~Handle() {
        Destroy();
    }

    Handle(const Handle& other) = delete;

    Handle(Handle&& other) noexcept
        : instance(other.instance), allocation(std::exchange(other.allocation, VK_NULL_HANDLE)),
          image(std::exchange(other.image, VK_NULL_HANDLE)),
          image_views(std::exchange(other.image_views, {})),
          framebuffer(std::exchange(other.framebuffer, VK_NULL_HANDLE)),
          width(std::exchange(other.width, 0)), height(std::exchange(other.height, 0)),
          levels(std::exchange(other.levels, 0)), layers(std::exchange(other.layers, 0)) {}

    Handle& operator=(const Handle& other) = delete;

    Handle& operator=(Handle&& other) noexcept {
        if (this == &other)
            return *this;

        allocation = std::exchange(other.allocation, VK_NULL_HANDLE);
        image = std::exchange(other.image, VK_NULL_HANDLE);
        image_views = std::exchange(other.image_views, {});
        framebuffer = std::exchange(other.framebuffer, VK_NULL_HANDLE);
        width = std::exchange(other.width, 0);
        height = std::exchange(other.height, 0);
        levels = std::exchange(other.levels, 0);
        layers = std::exchange(other.layers, 0);

        return *this;
    }

    void Create(u32 width, u32 height, u32 levels, VideoCore::TextureType type, vk::Format format,
                vk::SampleCountFlagBits samples, vk::ImageUsageFlags usage,
                vk::ImageCreateFlags flags, vk::ImageAspectFlags aspect, bool need_format_list,
                std::string_view debug_name = {});

    void Destroy();

    operator bool() const {
        return allocation;
    }

    const Instance& instance;

    VmaAllocation allocation{VK_NULL_HANDLE};
    vk::Image image{VK_NULL_HANDLE};
    std::array<vk::ImageView, ViewType::Max> image_views{};
    vk::Framebuffer framebuffer{VK_NULL_HANDLE};
    u32 width{};
    u32 height{};
    u32 levels{};
    u32 layers{};
};

/**
 * Provides texture manipulation functions to the rasterizer cache
 * Separating this into a class makes it easier to abstract graphics API code
 */
class TextureRuntime {
    friend class Surface;

public:
    explicit TextureRuntime(const Instance& instance, Scheduler& scheduler,
                            RenderManager& renderpass_cache, DescriptorUpdateQueue& update_queue,
                            u32 num_swapchain_images);
    ~TextureRuntime();

    const Instance& GetInstance() const {
        return instance;
    }

    bool SupportsCustomFormat(VideoCore::CustomPixelFormat pixel_format) const {
        return instance.GetTraits(pixel_format).transfer_support;
    }

    Scheduler& GetScheduler() const {
        return scheduler;
    }

    RenderManager& GetRenderpassCache() {
        return renderpass_cache;
    }

    /// Gets an opaque tick-value used to indicate to the garbage collector when a surface was made.
    u64 GetResourceTick();

    /// Gets an opaque tick-value used to indicate to the garbage collector what surfaces can be
    /// safely deleted.
    u64 GetResourceFreeTick();

    /// Gets an opaque tick-value used to indicate to the garbage collector what surfaces can be
    /// recycled.
    u64 GetResourceRecycleTick() {
        return GetResourceFreeTick();
    }

    /// Submits and waits for current GPU work.
    void Finish();

    /// Counters for texture operations that can dominate GPU bandwidth at high resolution.
    struct Diagnostics {
        u64 clear_deferred{};
        u64 clear_transfer{};
        u64 clear_renderpass{};
        u64 pending_clear_flushed{};
        u64 copy_calls{};
        u64 copy_rects{};
        u64 copy_bytes{};
        u64 copy_target_bytes{};
        u64 blit_calls{};
        u64 blit_bytes{};
        u64 blit_target_bytes{};
        u64 display_copy_calls{};
        u64 display_copy_bytes{};
        u64 display_copy_target_bytes{};
        u64 display_blit_calls{};
        u64 display_blit_bytes{};
        u64 display_blit_target_bytes{};
        u64 blit_scale_calls{};
        u64 reinterpret_calls{};
        u64 mipmap_calls{};
        u64 scale_up_calls{};
        u64 upload_bytes{};
        u64 download_bytes{};
    } diagnostics;

    /// Maps an internal staging buffer of the provided size for pixel uploads/downloads
    VideoCore::StagingData FindStaging(u32 size, bool upload);

    /// Attempts to reinterpret a rectangle of source to another rectangle of dest
    bool Reinterpret(Surface& source, Surface& dest, const VideoCore::TextureCopy& copy);

    /// Fills the rectangle of the texture with the clear value provided
    bool ClearTexture(Surface& surface, const VideoCore::TextureClear& clear);

    /// Copies a rectangle of src_tex to another rectange of dst_rect
    bool CopyTextures(Surface& source, Surface& dest,
                      std::span<const VideoCore::TextureCopy> copies);

    bool CopyTextures(Surface& source, Surface& dest, const VideoCore::TextureCopy& copy) {
        return CopyTextures(source, dest, std::array{copy});
    }

    /// Blits a rectangle of src_tex to another rectange of dst_rect
    bool BlitTextures(Surface& surface, Surface& dest, const VideoCore::TextureBlit& blit);

    /// Generates mipmaps for all the available levels of the texture
    void GenerateMipmaps(Surface& surface);

    /// Returns true if the provided pixel format needs convertion
    bool NeedsConversion(const Surface& surface) const;

    /// Remembers that a surface of these guest pixels needed storage usage so future surfaces
    /// are created with it directly (avoids recreating images every time a surface is evicted).
    void NoteStorageUse(PAddr addr, u32 width, u32 height, bool r32_view);
    bool HadStorageUse(PAddr addr, u32 width, u32 height, bool r32_view) const;

private:
    struct StorageUse {
        PAddr addr;
        u32 width;
        u32 height;
        bool operator==(const StorageUse&) const = default;
    };

    /// Clears a partial texture rect using a clear rectangle
    void ClearTextureWithRenderpass(Surface& surface, const VideoCore::TextureClear& clear);

private:
    const Instance& instance;
    Scheduler& scheduler;
    RenderManager& renderpass_cache;
    BlitHelper blit_helper;
    StreamBuffer upload_buffer;
    StreamBuffer download_buffer;
    u32 num_swapchain_images;
    std::vector<StorageUse> storage_uses;
    std::vector<StorageUse> storage_r32_uses;
};

class Surface : public VideoCore::SurfaceBase {
    friend class TextureRuntime;

public:
    explicit Surface(TextureRuntime& runtime, const VideoCore::SurfaceParams& params,
                     const VideoCore::SurfaceFlagBits& initial_flag_bits = {});
    explicit Surface(TextureRuntime& runtime, const VideoCore::SurfaceBase& surface,
                     const VideoCore::Material* materal);

    Surface(const Surface&) = delete;
    Surface& operator=(const Surface&) = delete;

    Surface(Surface&& o) noexcept = default;
    Surface& operator=(Surface&& o) noexcept = default;

    vk::ImageAspectFlags Aspect() const noexcept {
        return traits.aspect;
    }

    /// Returns the image at index, otherwise the base image
    vk::Image Image(Type type = Type::Current) const noexcept {
        return handles[type == Type::Current ? current : type].image;
    }

    /// Returns the image view at index, otherwise the base view. Unless flush_pending is false,
    /// a deferred full-surface clear is materialized first so the view sees the clear result.
    vk::ImageView ImageView(ViewType view_type = ViewType::Sample, Type type = Type::Current,
                            bool flush_pending = true) noexcept;

    /// Returns a framebuffer handle for rendering to this surface
    vk::Framebuffer Framebuffer(Type type = Type::Current) noexcept;

    /// Returns width of the surface
    u32 GetWidth() const noexcept {
        return width;
    }

    /// Returns height of the surface
    u32 GetHeight() const noexcept {
        return height;
    }

    /// Returns the native Vulkan format of the surface image
    vk::Format GetFormat() const noexcept {
        return traits.native;
    }

    /// Returns resolution scale of the surface
    u32 GetResScale() const noexcept {
        return res_scale;
    }

    /// Returns a copy of the upscaled image handle, used for feedback loops.
    vk::ImageView CopyImageView() noexcept;

    /// Whether a full-surface clear is pending and will be merged into the next renderpass.
    bool HasPendingClear() const noexcept {
        return has_pending_clear;
    }

    const VideoCore::ClearValue& GetPendingClearValue() const noexcept {
        return pending_clear_value;
    }

    /// Marks a pending clear as consumed (it was applied by a renderpass load op).
    void ConsumePendingClear() noexcept {
        has_pending_clear = false;
    }

    /// Discards a pending clear when the surface is recreated or invalidated.
    void CancelPendingClear() noexcept {
        has_pending_clear = false;
    }

    /// Returns the pending clear value in Vulkan form.
    vk::ClearValue PendingClearValue() const noexcept;

    /// Materializes a pending full-surface clear with a transfer clear before another use.
    void FlushPendingClear() noexcept;

    /// Returns the framebuffer view of the surface image. This does not materialize a deferred
    /// clear; framebuffer creation must stay lazy so Draw can apply it as a renderpass load op.
    vk::ImageView FramebufferView() noexcept {
        is_framebuffer = true;
        return ImageView(ViewType::Mip0, Type::Current, false);
    }

    /// Returns the depth view of the surface image
    vk::ImageView DepthView() noexcept {
        return ImageView(ViewType::Depth);
    }

    /// Returns the stencil view of the surface image
    vk::ImageView StencilView() noexcept {
        return ImageView(ViewType::Stencil);
    }

    /// Returns the R32 image view used for atomic load/store.
    vk::ImageView StorageView() noexcept {
        is_storage = true;
        return ImageView(ViewType::Storage);
    }

    /// Uploads pixel data in staging to a rectangle region of the surface texture
    void Upload(const VideoCore::BufferTextureCopy& upload, const VideoCore::StagingData& staging);

    /// Uploads the custom material to the surface allocation.
    void UploadCustom(const VideoCore::Material* material, u32 level);

    /// Downloads pixel data to staging from a rectangle region of the surface texture
    void Download(const VideoCore::BufferTextureCopy& download,
                  const VideoCore::StagingData& staging);

#ifdef ENABLE_SURFACE_VIEWER
    /// Downloads pixel data of the upscaled texture to staging without scaling it down. The
    /// rectangle is in scaled coordinates. Used by the surface viewer.
    void DownloadScaledForDebug(const VideoCore::BufferTextureCopy& download,
                                const VideoCore::StagingData& staging);
#endif

    /// Scales up the surface to match the new resolution scale and sample-count.
    void ScaleUp(u32 new_scale, u8 new_sample_count);

    /// Marks the Type::MultiSampled image as holding unresolved compute writes.
    void MarkMsaaDirty() noexcept {
        msaa_resolve_dirty = (sample_count > 1);
    }

    void ClearMsaaDirty() noexcept {
        msaa_resolve_dirty = false;
    }

    bool NeedsMsaaResolve() const noexcept {
        return sample_count > 1 && msaa_resolve_dirty;
    }

    /// Returns the bpp of the internal surface format
    u32 GetInternalBytesPerPixel() const;

    /// Returns the access flags indicative of the surface
    vk::AccessFlags AccessFlags() const noexcept;

    /// Returns the pipeline stage flags indicative of the surface
    vk::PipelineStageFlags PipelineStageFlags() const noexcept;

    /// Whether the surface images currently have storage usage / an R32 storage view.
    bool HasStorageUsage() const noexcept {
        return has_storage_usage;
    }

    bool HasR32View() const noexcept {
        return has_r32_view;
    }

    /// Gives the surface images storage usage (and an R32Uint view when r32_view is true).
    /// Recreates the images while preserving their contents when needed. Returns false when the
    /// format/device cannot use storage images.
    bool MakeStorageCapable(bool r32_view);

private:
    /// Performs blit between the scaled/unscaled images
    void BlitScale(const VideoCore::TextureBlit& blit, bool up_scale);

    /// Records a copy of a rectangle of one of the images to the download buffer
    void RecordDownload(Type image_type, const VideoCore::BufferTextureCopy& download);

    /// Downloads scaled depth stencil data
    void DepthStencilDownload(const VideoCore::BufferTextureCopy& download,
                              const VideoCore::StagingData& staging);

public:
    TextureRuntime& runtime;
    const Instance& instance;
    Scheduler& scheduler;
    FormatTraits traits;
    std::array<Handle, Type::Num> handles;
    Type current{};
    vk::UniqueImageView depth_view;
    vk::UniqueImageView stencil_view;
    vk::UniqueImageView storage_view;
    bool is_framebuffer{};
    bool is_storage{};
    /// True when the multisampled image has unresolved writes not copied to Type::Current.
    bool msaa_resolve_dirty{};
    bool has_image_params{};
    bool has_pending_clear{};
    VideoCore::ClearValue pending_clear_value{};
    bool has_storage_usage{};
    bool has_r32_view{};
    bool image_format_list{};
    vk::ImageUsageFlags image_usage{};
    vk::ImageCreateFlags image_create_flags{};
};

class Framebuffer : public VideoCore::FramebufferParams {
public:
    explicit Framebuffer(TextureRuntime& runtime, const VideoCore::FramebufferParams& params,
                         Surface* color, Surface* depth_stencil);
    ~Framebuffer();

    Framebuffer(const Framebuffer&) = delete;
    Framebuffer& operator=(const Framebuffer&) = delete;

    Framebuffer(Framebuffer&& other) noexcept
        : VideoCore::FramebufferParams(std::move(other)), instance(other.instance),
          images(std::exchange(other.images, {})),
          image_views(std::exchange(other.image_views, {})),
          framebuffer(std::exchange(other.framebuffer, VK_NULL_HANDLE)),
          render_pass(std::exchange(other.render_pass, VK_NULL_HANDLE)),
          framebuffer_views(std::move(other.framebuffer_views)),
          aspects(std::exchange(other.aspects, {})),
          formats(std::exchange(
              other.formats, {VideoCore::PixelFormat::Invalid, VideoCore::PixelFormat::Invalid})),
          width(std::exchange(other.width, 0)), height(std::exchange(other.height, 0)),
          res_scale(std::exchange(other.res_scale, 1)),
          sample_count(std::exchange(other.sample_count, 1)),
          color_usage(std::exchange(other.color_usage, {})),
          depth_usage(std::exchange(other.depth_usage, {})),
          color_create_flags(std::exchange(other.color_create_flags, {})),
          depth_create_flags(std::exchange(other.depth_create_flags, {})),
          color_levels(std::exchange(other.color_levels, 0)),
          depth_levels(std::exchange(other.depth_levels, 0)) {}

    Framebuffer& operator=(Framebuffer&& other) noexcept {
        VideoCore::FramebufferParams::operator=(std::move(other));
        images = std::exchange(other.images, {});
        image_views = std::exchange(other.image_views, {});
        framebuffer = std::exchange(other.framebuffer, VK_NULL_HANDLE);
        render_pass = std::exchange(other.render_pass, VK_NULL_HANDLE);
        framebuffer_views = std::move(other.framebuffer_views);
        aspects = std::exchange(other.aspects, {});
        formats = std::exchange(other.formats,
                                {VideoCore::PixelFormat::Invalid, VideoCore::PixelFormat::Invalid});
        width = std::exchange(other.width, 0);
        height = std::exchange(other.height, 0);
        res_scale = std::exchange(other.res_scale, 1);
        sample_count = std::exchange(other.sample_count, 1);
        color_usage = std::exchange(other.color_usage, {});
        depth_usage = std::exchange(other.depth_usage, {});
        color_create_flags = std::exchange(other.color_create_flags, {});
        depth_create_flags = std::exchange(other.depth_create_flags, {});
        color_levels = std::exchange(other.color_levels, 0);
        depth_levels = std::exchange(other.depth_levels, 0);

        return *this;
    }

    VideoCore::PixelFormat Format(VideoCore::SurfaceType type) const noexcept {
        return formats[Index(type)];
    }

    [[nodiscard]] vk::ImageView ImageView(VideoCore::SurfaceType type) const noexcept {
        return image_views[Index(type)];
    }

    [[nodiscard]] vk::Framebuffer Handle() const noexcept {
        return framebuffer;
    }

    [[nodiscard]] std::array<vk::Image, 4> Images() const noexcept {
        return images;
    }

    [[nodiscard]] std::array<vk::ImageAspectFlags, 4> Aspects() const noexcept {
        return aspects;
    }

    [[nodiscard]] vk::RenderPass RenderPass() const noexcept {
        return render_pass;
    }

    u32 GetWidth() const noexcept {
        return width;
    }

    u32 GetHeight() const noexcept {
        return height;
    }

    u32 Scale() const noexcept {
        return res_scale;
    }

    u8 Samples() const noexcept {
        return sample_count;
    }

    vk::ImageUsageFlags ColorUsage() const noexcept {
        return color_usage;
    }

    vk::ImageUsageFlags DepthUsage() const noexcept {
        return depth_usage;
    }

    vk::ImageCreateFlags ColorCreateFlags() const noexcept {
        return color_create_flags;
    }

    vk::ImageCreateFlags DepthCreateFlags() const noexcept {
        return depth_create_flags;
    }

    u32 ColorLevels() const noexcept {
        return color_levels;
    }

    u32 DepthLevels() const noexcept {
        return depth_levels;
    }

private:
    const Instance& instance;
    // Color, Depth, ColorMSAA, DepthMSAA
    std::array<vk::Image, 4> images{};
    std::array<vk::ImageView, 4> image_views{};
    vk::Framebuffer framebuffer{};
    vk::RenderPass render_pass{};
    std::vector<vk::UniqueImageView> framebuffer_views;
    std::array<vk::ImageAspectFlags, 4> aspects{};
    std::array<VideoCore::PixelFormat, 4> formats{
        VideoCore::PixelFormat::Invalid, VideoCore::PixelFormat::Invalid,
        VideoCore::PixelFormat::Invalid, VideoCore::PixelFormat::Invalid};
    u32 width{};
    u32 height{};
    u32 res_scale{1};
    u8 sample_count{1};
    vk::ImageUsageFlags color_usage{};
    vk::ImageUsageFlags depth_usage{};
    vk::ImageCreateFlags color_create_flags{};
    vk::ImageCreateFlags depth_create_flags{};
    u32 color_levels{};
    u32 depth_levels{};
};

class Sampler {
public:
    Sampler(TextureRuntime& runtime, const VideoCore::SamplerParams& params);
    ~Sampler();

    Sampler(const Sampler&) = delete;
    Sampler& operator=(const Sampler&) = delete;

    Sampler(Sampler&& o) noexcept = default;
    Sampler& operator=(Sampler&& o) noexcept = default;

    [[nodiscard]] vk::Sampler Handle() const noexcept {
        return sampler.get();
    }

private:
    vk::UniqueSampler sampler;
};

class DebugScope {
public:
    /// Returns true when labels are recorded. Callers whose label is expensive to build should
    /// check this first; the label is only formatted and allocated when it is actually consumed.
    static bool Enabled(TextureRuntime& runtime) {
        return runtime.GetInstance().HasDebuggingToolAttached();
    }

    template <typename... T>
    explicit DebugScope(TextureRuntime& runtime, Common::Vec4f color,
                        fmt::format_string<T...> format, T... args)
        : DebugScope{runtime, color,
                     Enabled(runtime) ? fmt::format(format, std::move(args)...) : std::string{}} {}
    explicit DebugScope(TextureRuntime& runtime, Common::Vec4f color, std::string_view label);
    ~DebugScope();

private:
    Scheduler& scheduler;
    bool has_debug_tool;
};

struct Traits {
    using Runtime = Vulkan::TextureRuntime;
    using Surface = Vulkan::Surface;
    using Sampler = Vulkan::Sampler;
    using Framebuffer = Vulkan::Framebuffer;
    using DebugScope = Vulkan::DebugScope;
};

using RasterizerCache = VideoCore::RasterizerCache<Traits>;

} // namespace Vulkan
