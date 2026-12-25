// Copyright 2023-2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#include <algorithm>
#include <span>
#include <string_view>
#include <vector>

#include <fmt/ranges.h>

#include "common/assert.h"
#include "common/settings.h"
#include "core/frontend/emu_window.h"
#include "video_core/custom_textures/custom_format.h"
#include "video_core/renderer_vulkan/vk_instance.h"
#include "video_core/renderer_vulkan/vk_platform.h"

#include <vk_mem_alloc.h>

namespace Vulkan {

namespace {

vk::Format MakeFormat(VideoCore::PixelFormat format) {
    switch (format) {
    case VideoCore::PixelFormat::RGBA8:
        return vk::Format::eR8G8B8A8Unorm;
    case VideoCore::PixelFormat::RGB8:
        return vk::Format::eB8G8R8Unorm;
    case VideoCore::PixelFormat::RGB5A1:
        return vk::Format::eR5G5B5A1UnormPack16;
    case VideoCore::PixelFormat::RGB565:
        return vk::Format::eR5G6B5UnormPack16;
    case VideoCore::PixelFormat::RGBA4:
        return vk::Format::eR4G4B4A4UnormPack16;
    case VideoCore::PixelFormat::D16:
        return vk::Format::eD16Unorm;
    case VideoCore::PixelFormat::D24:
        return vk::Format::eX8D24UnormPack32;
    case VideoCore::PixelFormat::D24S8:
        return vk::Format::eD24UnormS8Uint;
    case VideoCore::PixelFormat::Invalid:
        LOG_ERROR(Render_Vulkan, "Unknown texture format {}!", format);
        return vk::Format::eUndefined;
    default:
        return vk::Format::eR8G8B8A8Unorm; ///< Use default case for the texture formats
    }
}

vk::Format MakeCustomFormat(VideoCore::CustomPixelFormat format) {
    switch (format) {
    case VideoCore::CustomPixelFormat::RGBA8:
        return vk::Format::eR8G8B8A8Unorm;
    case VideoCore::CustomPixelFormat::BC1:
        return vk::Format::eBc1RgbaUnormBlock;
    case VideoCore::CustomPixelFormat::BC3:
        return vk::Format::eBc3UnormBlock;
    case VideoCore::CustomPixelFormat::BC5:
        return vk::Format::eBc5UnormBlock;
    case VideoCore::CustomPixelFormat::BC7:
        return vk::Format::eBc7UnormBlock;
    case VideoCore::CustomPixelFormat::ASTC4:
        return vk::Format::eAstc4x4UnormBlock;
    case VideoCore::CustomPixelFormat::ASTC6:
        return vk::Format::eAstc6x6UnormBlock;
    case VideoCore::CustomPixelFormat::ASTC8:
        return vk::Format::eAstc8x6UnormBlock;
    default:
        LOG_ERROR(Render_Vulkan, "Unknown custom format {}", format);
    }
    return vk::Format::eR8G8B8A8Unorm;
}

vk::Format MakeAttributeFormat(Pica::PipelineRegs::VertexAttributeFormat format, u32 count,
                               bool scaled = true) {
    static constexpr std::array attrib_formats_scaled = {
        vk::Format::eR8Sscaled,        vk::Format::eR8G8Sscaled,
        vk::Format::eR8G8B8Sscaled,    vk::Format::eR8G8B8A8Sscaled,
        vk::Format::eR8Uscaled,        vk::Format::eR8G8Uscaled,
        vk::Format::eR8G8B8Uscaled,    vk::Format::eR8G8B8A8Uscaled,
        vk::Format::eR16Sscaled,       vk::Format::eR16G16Sscaled,
        vk::Format::eR16G16B16Sscaled, vk::Format::eR16G16B16A16Sscaled,
        vk::Format::eR32Sfloat,        vk::Format::eR32G32Sfloat,
        vk::Format::eR32G32B32Sfloat,  vk::Format::eR32G32B32A32Sfloat,
    };
    static constexpr std::array attrib_formats_int = {
        vk::Format::eR8Sint,          vk::Format::eR8G8Sint,
        vk::Format::eR8G8B8Sint,      vk::Format::eR8G8B8A8Sint,
        vk::Format::eR8Uint,          vk::Format::eR8G8Uint,
        vk::Format::eR8G8B8Uint,      vk::Format::eR8G8B8A8Uint,
        vk::Format::eR16Sint,         vk::Format::eR16G16Sint,
        vk::Format::eR16G16B16Sint,   vk::Format::eR16G16B16A16Sint,
        vk::Format::eR32Sfloat,       vk::Format::eR32G32Sfloat,
        vk::Format::eR32G32B32Sfloat, vk::Format::eR32G32B32A32Sfloat,
    };

    const u32 index = static_cast<u32>(format);
    return (scaled ? attrib_formats_scaled : attrib_formats_int)[index * 4 + count - 1];
}

vk::ImageAspectFlags MakeAspect(VideoCore::SurfaceType type) {
    switch (type) {
    case VideoCore::SurfaceType::Color:
    case VideoCore::SurfaceType::Texture:
    case VideoCore::SurfaceType::Fill:
        return vk::ImageAspectFlagBits::eColor;
    case VideoCore::SurfaceType::Depth:
        return vk::ImageAspectFlagBits::eDepth;
    case VideoCore::SurfaceType::DepthStencil:
        return vk::ImageAspectFlagBits::eDepth | vk::ImageAspectFlagBits::eStencil;
    default:
        LOG_CRITICAL(Render_Vulkan, "Invalid surface type {}", type);
        UNREACHABLE();
    }

    return vk::ImageAspectFlagBits::eColor;
}

std::vector<std::string> GetSupportedExtensions(vk::PhysicalDevice physical) {
    const std::vector extensions = physical.enumerateDeviceExtensionProperties();
    std::vector<std::string> supported_extensions;
    supported_extensions.reserve(extensions.size());
    for (const auto& extension : extensions) {
        supported_extensions.emplace_back(extension.extensionName.data());
    }
    return supported_extensions;
}

std::string GetReadableVersion(u32 version) {
    return fmt::format("{}.{}.{}", VK_VERSION_MAJOR(version), VK_VERSION_MINOR(version),
                       VK_VERSION_PATCH(version));
}

constexpr int GetGpuTierCap() {
#if defined(CITRA_GPU_TIER_CAP)
    return CITRA_GPU_TIER_CAP;
#else
    return 3;
#endif
}

} // Anonymous namespace

GpuTierProbeResult ProbeGpuTier(const Common::DynamicLibrary* library) {
    GpuTierProbeResult result{};
    result.tier_cap = GetGpuTierCap();

    // CreateInstance initializes Vulkan-Hpp's process-wide default dispatcher. Restore the
    // dispatcher after probing so a paused emulation using a custom Android driver keeps its
    // original function pointers when it resumes.
    struct DispatcherRestorer {
        VULKAN_HPP_DEFAULT_DISPATCHER_TYPE saved = VULKAN_HPP_DEFAULT_DISPATCHER;
        ~DispatcherRestorer() {
            VULKAN_HPP_DEFAULT_DISPATCHER = saved;
        }
    };
    const DispatcherRestorer dispatcher_restorer;

    try {
        auto owned_library = library ? nullptr : OpenLibrary();
        auto instance = CreateInstance(library ? *library : *owned_library,
                                       Frontend::WindowSystemType::Headless, false, false);
        const auto devices = instance->enumeratePhysicalDevices();
        if (devices.empty()) {
            LOG_WARNING(Render_Vulkan, "GPU capability probe: no Vulkan physical devices");
            return result;
        }

        const vk::PhysicalDevice physical = devices.front();
        const auto extensions = physical.enumerateDeviceExtensionProperties();
        const auto has_extension = [&](const char* name) {
            return std::any_of(extensions.begin(), extensions.end(), [name](const auto& ext) {
                return std::string_view(ext.extensionName.data()) == name;
            });
        };

        const bool has_fragment_shading_rate_ext =
            result.tier_cap >= 1 &&
            has_extension(VK_KHR_FRAGMENT_SHADING_RATE_EXTENSION_NAME);
        bool pipeline_shading_rate = false;
        bool supports_2x2 = false;
        if (has_fragment_shading_rate_ext) {
            const auto features = physical.getFeatures2<
                vk::PhysicalDeviceFeatures2, vk::PhysicalDeviceFragmentShadingRateFeaturesKHR>();
            pipeline_shading_rate =
                features.get<vk::PhysicalDeviceFragmentShadingRateFeaturesKHR>()
                    .pipelineFragmentShadingRate;
            if (pipeline_shading_rate) {
                try {
                    for (const auto& rate : physical.getFragmentShadingRatesKHR()) {
                        if (rate.fragmentSize.width == 2 && rate.fragmentSize.height == 2 &&
                            (rate.sampleCounts & vk::SampleCountFlagBits::e1)) {
                            supports_2x2 = true;
                            break;
                        }
                    }
                } catch (const vk::SystemError& err) {
                    LOG_WARNING(Render_Vulkan,
                                "GPU capability probe: unable to query fragment shading rates: {}",
                                err.what());
                }
            }
        }
        result.fragment_shading_rate = pipeline_shading_rate && supports_2x2;

        const bool has_barycentric_ext =
            has_extension(VK_KHR_FRAGMENT_SHADER_BARYCENTRIC_EXTENSION_NAME);
        if (has_barycentric_ext) {
            const auto features = physical.getFeatures2<
                vk::PhysicalDeviceFeatures2,
                vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR>();
            result.fragment_shader_barycentric =
                features.get<vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR>()
                    .fragmentShaderBarycentric;
        }

        GpuTier tier = result.fragment_shading_rate
                           ? (result.fragment_shader_barycentric ? GpuTier::Next
                                                                  : GpuTier::Modern)
                           : GpuTier::Legacy;
        if (result.tier_cap < 3 && static_cast<int>(tier) > result.tier_cap) {
            tier = static_cast<GpuTier>(result.tier_cap);
        }
        result.tier = static_cast<int>(tier);

        LOG_INFO(Render_Vulkan,
                 "GPU capability probe: tier={} tier_cap={} fragment_shading_rate={} "
                 "fragment_shader_barycentric={}",
                 tier == GpuTier::Next       ? "next"
                 : tier == GpuTier::Modern ? "modern"
                                           : "legacy",
                 result.tier_cap, result.fragment_shading_rate,
                 result.fragment_shader_barycentric);
    } catch (const std::exception& err) {
        LOG_WARNING(Render_Vulkan, "GPU capability probe failed: {}", err.what());
    }

    return result;
}

Instance::Instance(bool enable_validation, bool dump_command_buffers)
    : library{OpenLibrary()},
      instance{CreateInstance(*library, Frontend::WindowSystemType::Headless, enable_validation,
                              dump_command_buffers)},
      physical_devices{instance->enumeratePhysicalDevices()} {}

Instance::Instance(Frontend::EmuWindow& window, u32 physical_device_index)
    : library{OpenLibrary(&window)},
      instance{CreateInstance(*library, window.GetWindowInfo().type,
                              Settings::values.renderer_debug.GetValue(),
                              Settings::values.dump_command_buffers.GetValue())},
      debug_callback{CreateDebugCallback(*instance, debug_utils_supported)},
      physical_devices{instance->enumeratePhysicalDevices()} {
    const std::size_t num_physical_devices = static_cast<u16>(physical_devices.size());
    ASSERT_MSG(physical_device_index < num_physical_devices,
               "Invalid physical device index {} provided when only {} devices exist",
               physical_device_index, num_physical_devices);

    physical_device = physical_devices[physical_device_index];
    available_extensions = GetSupportedExtensions(physical_device);
    properties = physical_device.getProperties();
    if (properties.apiVersion < TargetVulkanApiVersion) {
        throw std::runtime_error(fmt::format(
            "Vulkan {}.{} is required, but only {}.{} is supported by device!",
            VK_VERSION_MAJOR(TargetVulkanApiVersion), VK_VERSION_MINOR(TargetVulkanApiVersion),
            VK_VERSION_MAJOR(properties.apiVersion), VK_VERSION_MINOR(properties.apiVersion)));
    }

    CreateDevice();
    CreateFormatTable();
    CollectToolingInfo();
    CreateCustomFormatTable();
    CreateAttribTable();
    LogMaliCapabilities();
}

Instance::~Instance() {
    vmaDestroyAllocator(allocator);
}

const FormatTraits& Instance::GetTraits(VideoCore::PixelFormat pixel_format) const {
    if (pixel_format == VideoCore::PixelFormat::Invalid) [[unlikely]] {
        return null_traits;
    }
    return format_table[static_cast<u32>(pixel_format)];
}

const FormatTraits& Instance::GetTraits(VideoCore::CustomPixelFormat pixel_format) const {
    return custom_format_table[static_cast<u32>(pixel_format)];
}

const FormatTraits& Instance::GetTraits(Pica::PipelineRegs::VertexAttributeFormat format,
                                        u32 count) const {
    if (count == 0) [[unlikely]] {
        ASSERT_MSG(false, "Unable to retrieve traits for invalid attribute component count");
    }
    const u32 index = static_cast<u32>(format);
    return attrib_table[index * 4 + count - 1];
}

std::string Instance::GetDriverVersionName() {
    // Extracted from
    // https://github.com/SaschaWillems/vulkan.gpuinfo.org/blob/5dddea46ea1120b0df14eef8f15ff8e318e35462/functions.php#L308-L314
    const u32 version = properties.driverVersion;
    if (driver_id == vk::DriverId::eNvidiaProprietary) {
        const u32 major = (version >> 22) & 0x3ff;
        const u32 minor = (version >> 14) & 0x0ff;
        const u32 secondary = (version >> 6) & 0x0ff;
        const u32 tertiary = version & 0x003f;
        return fmt::format("{}.{}.{}.{}", major, minor, secondary, tertiary);
    }
    if (driver_id == vk::DriverId::eIntelProprietaryWindows) {
        const u32 major = version >> 14;
        const u32 minor = version & 0x3fff;
        return fmt::format("{}.{}", major, minor);
    }
    return GetReadableVersion(version);
}

FormatTraits Instance::DetermineTraits(VideoCore::PixelFormat pixel_format, vk::Format format) {
    const vk::ImageAspectFlags format_aspect = MakeAspect(VideoCore::GetFormatType(pixel_format));
    const vk::FormatProperties format_properties = physical_device.getFormatProperties(format);

    const vk::FormatFeatureFlagBits attachment_usage =
        (format_aspect & vk::ImageAspectFlagBits::eDepth)
            ? vk::FormatFeatureFlagBits::eDepthStencilAttachment
            : vk::FormatFeatureFlagBits::eColorAttachmentBlend;

    const vk::FormatFeatureFlags storage_usage = vk::FormatFeatureFlagBits::eStorageImage;
    const vk::FormatFeatureFlags transfer_usage = vk::FormatFeatureFlagBits::eSampledImage;
    const vk::FormatFeatureFlags blit_usage =
        vk::FormatFeatureFlagBits::eBlitSrc | vk::FormatFeatureFlagBits::eBlitDst;

    const bool supports_transfer =
        (format_properties.optimalTilingFeatures & transfer_usage) == transfer_usage;
    const bool supports_blit = (format_properties.optimalTilingFeatures & blit_usage) == blit_usage;
    const bool supports_attachment =
        (format_properties.optimalTilingFeatures & attachment_usage) == attachment_usage &&
        pixel_format != VideoCore::PixelFormat::RGB8;
    const bool supports_storage =
        (format_properties.optimalTilingFeatures & storage_usage) == storage_usage;
    const bool needs_conversion =
        // Requires component flip.
        pixel_format == VideoCore::PixelFormat::RGBA8 ||
        // Requires (de)interleaving.
        pixel_format == VideoCore::PixelFormat::D24S8;

    // Find the most inclusive usage flags for this format
    vk::ImageUsageFlags best_usage{};
    if (supports_blit || supports_transfer) {
        best_usage |= vk::ImageUsageFlagBits::eSampled | vk::ImageUsageFlagBits::eTransferDst |
                      vk::ImageUsageFlagBits::eTransferSrc;
    }
    // Attachment flag is only needed for color and depth formats.
    if (supports_attachment &&
        VideoCore::GetFormatType(pixel_format) != VideoCore::SurfaceType::Texture) {
        best_usage |= (format_aspect & vk::ImageAspectFlagBits::eDepth)
                          ? vk::ImageUsageFlagBits::eDepthStencilAttachment
                          : vk::ImageUsageFlagBits::eColorAttachment;
    }
    // Storage usage is not added globally: on Mali (and some other mobile GPUs) an image with
    // storage usage loses framebuffer compression (AFBC/UBWC). Only surfaces that actually need
    // it (shadow maps and compute conversion outputs) add it, see Surface::MakeStorageCapable.

    return FormatTraits{
        .transfer_support = supports_transfer,
        .blit_support = supports_blit,
        .attachment_support = supports_attachment,
        .storage_support = supports_storage,
        .needs_conversion = needs_conversion,
        .usage = best_usage,
        .aspect = format_aspect,
        .native = format,
    };
}

void Instance::CreateFormatTable() {
    constexpr std::array pixel_formats = {
        VideoCore::PixelFormat::RGBA8,  VideoCore::PixelFormat::RGB8,
        VideoCore::PixelFormat::RGB5A1, VideoCore::PixelFormat::RGB565,
        VideoCore::PixelFormat::RGBA4,  VideoCore::PixelFormat::IA8,
        VideoCore::PixelFormat::RG8,    VideoCore::PixelFormat::I8,
        VideoCore::PixelFormat::A8,     VideoCore::PixelFormat::IA4,
        VideoCore::PixelFormat::I4,     VideoCore::PixelFormat::A4,
        VideoCore::PixelFormat::ETC1,   VideoCore::PixelFormat::ETC1A4,
        VideoCore::PixelFormat::D16,    VideoCore::PixelFormat::D24,
        VideoCore::PixelFormat::D24S8,
    };

    for (const auto& pixel_format : pixel_formats) {
        const vk::Format format = MakeFormat(pixel_format);
        FormatTraits traits = DetermineTraits(pixel_format, format);

        const bool is_suitable =
            traits.transfer_support && traits.attachment_support &&
            (traits.blit_support || traits.aspect & vk::ImageAspectFlagBits::eDepth);

        // Fall back if the native format is not suitable.
        if (!is_suitable) {
            // Always fallback to RGBA8 or D32(S8) for convenience
            auto fallback = vk::Format::eR8G8B8A8Unorm;
            if (traits.aspect & vk::ImageAspectFlagBits::eDepth) {
                fallback = vk::Format::eD32Sfloat;
                if (traits.aspect & vk::ImageAspectFlagBits::eStencil) {
                    fallback = vk::Format::eD32SfloatS8Uint;
                }
            }
            LOG_WARNING(Render_Vulkan, "Format {} unsupported, falling back unconditionally to {}",
                        vk::to_string(format), vk::to_string(fallback));
            traits = DetermineTraits(pixel_format, fallback);
            // Always requires conversion if backing format does not match.
            traits.needs_conversion = true;
        }

        const u32 index = static_cast<u32>(pixel_format);
        format_table[index] = traits;
    }
}

void Instance::CreateCustomFormatTable() {
    // The traits are the same for RGBA8
    custom_format_table[0] = format_table[static_cast<u32>(VideoCore::PixelFormat::RGBA8)];

    constexpr std::array custom_formats = {
        VideoCore::CustomPixelFormat::BC1,   VideoCore::CustomPixelFormat::BC3,
        VideoCore::CustomPixelFormat::BC5,   VideoCore::CustomPixelFormat::BC7,
        VideoCore::CustomPixelFormat::ASTC4, VideoCore::CustomPixelFormat::ASTC6,
        VideoCore::CustomPixelFormat::ASTC8,
    };

    for (const auto& custom_format : custom_formats) {
        const vk::Format format = MakeCustomFormat(custom_format);
        const vk::FormatProperties format_properties = physical_device.getFormatProperties(format);

        // Compressed formats don't support blit_dst in general so just check for transfer
        const vk::FormatFeatureFlags transfer_usage = vk::FormatFeatureFlagBits::eSampledImage;
        const bool supports_transfer =
            (format_properties.optimalTilingFeatures & transfer_usage) == transfer_usage;

        vk::ImageUsageFlags best_usage{};
        if (supports_transfer) {
            best_usage |= vk::ImageUsageFlagBits::eSampled | vk::ImageUsageFlagBits::eTransferDst |
                          vk::ImageUsageFlagBits::eTransferSrc;
        }

        const u32 index = static_cast<u32>(custom_format);
        custom_format_table[index] = FormatTraits{
            .transfer_support = supports_transfer,
            .usage = best_usage,
            .aspect = vk::ImageAspectFlagBits::eColor,
            .native = format,
        };
    }
}

void Instance::DetermineEmulation(Pica::PipelineRegs::VertexAttributeFormat format,
                                  bool& needs_cast) {
    // Check if (u)scaled formats can be used to emulate the 3 component format
    vk::Format four_comp_format = MakeAttributeFormat(format, 4);
    vk::FormatProperties format_properties = physical_device.getFormatProperties(four_comp_format);
    needs_cast = !(format_properties.bufferFeatures & vk::FormatFeatureFlagBits::eVertexBuffer);
}

void Instance::CreateAttribTable() {
    constexpr std::array attrib_formats = {
        Pica::PipelineRegs::VertexAttributeFormat::BYTE,
        Pica::PipelineRegs::VertexAttributeFormat::UBYTE,
        Pica::PipelineRegs::VertexAttributeFormat::SHORT,
        Pica::PipelineRegs::VertexAttributeFormat::FLOAT,
    };

    for (const auto& format : attrib_formats) {
        for (u32 count = 1; count <= 4; count++) {
            bool needs_cast{false};
            bool needs_emulation{false};
            vk::Format attrib_format = MakeAttributeFormat(format, count);
            vk::FormatProperties format_properties =
                physical_device.getFormatProperties(attrib_format);
            if (!(format_properties.bufferFeatures & vk::FormatFeatureFlagBits::eVertexBuffer)) {
                needs_cast = true;
                attrib_format = MakeAttributeFormat(format, count, false);
                format_properties = physical_device.getFormatProperties(attrib_format);
                if (!(format_properties.bufferFeatures &
                      vk::FormatFeatureFlagBits::eVertexBuffer)) {
                    ASSERT_MSG(
                        count == 3,
                        "Vertex attribute emulation is only supported for 3 component formats");
                    DetermineEmulation(format, needs_cast);
                    needs_emulation = true;
                }
            }

            const u32 index = static_cast<u32>(format) * 4 + count - 1;
            attrib_table[index] = FormatTraits{
                .needs_conversion = needs_cast,
                .needs_emulation = needs_emulation,
                .native = attrib_format,
            };
        }
    }
}

bool Instance::CreateDevice() {
    const vk::StructureChain feature_chain = physical_device.getFeatures2<
        vk::PhysicalDeviceFeatures2, vk::PhysicalDevicePortabilitySubsetFeaturesKHR,
        vk::PhysicalDeviceExtendedDynamicStateFeaturesEXT,
        vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT,
        vk::PhysicalDeviceVertexInputDynamicStateFeaturesEXT,
        vk::PhysicalDeviceTimelineSemaphoreFeaturesKHR,
        vk::PhysicalDeviceCustomBorderColorFeaturesEXT, vk::PhysicalDeviceIndexTypeUint8FeaturesEXT,
        vk::PhysicalDeviceRobustness2FeaturesEXT,
        vk::PhysicalDeviceFragmentShaderInterlockFeaturesEXT,
        vk::PhysicalDevicePipelineCreationCacheControlFeaturesEXT,
        vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR,
        vk::PhysicalDeviceShaderFloat16Int8FeaturesKHR>();
    const vk::StructureChain properties_chain =
        physical_device
            .getProperties2<vk::PhysicalDeviceProperties2, vk::PhysicalDeviceDriverProperties,
                            vk::PhysicalDevicePortabilitySubsetPropertiesKHR,
                            vk::PhysicalDeviceExternalMemoryHostPropertiesEXT>();
    const vk::PhysicalDeviceDriverProperties driver =
        properties_chain.get<vk::PhysicalDeviceDriverProperties>();

    driver_id = driver.driverID;
    vendor_name = driver.driverName.data();
    driver_info = driver.driverInfo.data();

    features = feature_chain.get().features;
    if (available_extensions.empty()) {
        LOG_CRITICAL(Render_Vulkan, "No extensions supported by device.");
        return false;
    }

    std::vector<const char*> enabled_extensions;
    const auto add_extension = [&](std::string_view extension, bool blacklist = false,
                                   std::string_view reason = "") -> bool {
        const auto result =
            std::find_if(available_extensions.begin(), available_extensions.end(),
                         [&](const std::string& name) { return name == extension; });

        if (result != available_extensions.end() && !blacklist) {
            LOG_INFO(Render_Vulkan, "Enabling extension: {}", extension);
            enabled_extensions.push_back(extension.data());
            return true;
        } else if (blacklist) {
            LOG_WARNING(Render_Vulkan, "Extension {} has been blacklisted because {}", extension,
                        reason);
            return false;
        }

        LOG_WARNING(Render_Vulkan, "Extension {} unavailable.", extension);
        return false;
    };

    const bool is_nvidia = driver_id == vk::DriverIdKHR::eNvidiaProprietary;
    const bool is_moltenvk = driver_id == vk::DriverIdKHR::eMoltenvk;
    const bool is_arm = driver_id == vk::DriverIdKHR::eArmProprietary;
    const bool is_qualcomm = driver_id == vk::DriverIdKHR::eQualcommProprietary;
    const bool is_samsung = driver_id == vk::DriverIdKHR::eSamsungProprietary;
    const bool is_turnip = driver_id == vk::DriverIdKHR::eMesaTurnip;
    const bool is_intel_windows = driver_id == vk::DriverIdKHR::eIntelProprietaryWindows;

    add_extension(VK_KHR_SWAPCHAIN_EXTENSION_NAME);
    image_format_list = add_extension(VK_KHR_IMAGE_FORMAT_LIST_EXTENSION_NAME);
    create_renderpass2 = add_extension(VK_KHR_CREATE_RENDERPASS_2_EXTENSION_NAME);
    depth_stencil_resolve = add_extension(VK_KHR_DEPTH_STENCIL_RESOLVE_EXTENSION_NAME);
    shader_stencil_export = add_extension(VK_EXT_SHADER_STENCIL_EXPORT_EXTENSION_NAME);
    external_memory_host = add_extension(VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME);
    tooling_info = add_extension(VK_EXT_TOOLING_INFO_EXTENSION_NAME, is_moltenvk,
                                 "function pointer is not exposed by MoltenVK");
    const bool has_timeline_semaphores =
        add_extension(VK_KHR_TIMELINE_SEMAPHORE_EXTENSION_NAME, is_qualcomm || is_turnip,
                      "it is broken on Qualcomm drivers");
    const bool has_portability_subset = add_extension(VK_KHR_PORTABILITY_SUBSET_EXTENSION_NAME);
    const bool has_extended_dynamic_state =
        add_extension(VK_EXT_EXTENDED_DYNAMIC_STATE_EXTENSION_NAME);
    const bool has_extended_dynamic_state3 =
        add_extension(VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME);
    const u32 nvidia_version = (properties.driverVersion >> 22) << 16 |
                               ((properties.driverVersion >> 14) & 0xff) << 8 |
                               ((properties.driverVersion >> 6) & 0xff);
    const bool is_nvidia_before_580_119_02 =
        is_nvidia && nvidia_version < (580 << 16 | 119 << 8 | 2);
    const bool has_vertex_input_dynamic_state =
        add_extension(VK_EXT_VERTEX_INPUT_DYNAMIC_STATE_EXTENSION_NAME,
                      is_intel_windows || is_nvidia_before_580_119_02,
                      "it is broken on Intel Windows and Nvidia drivers older than 580.119.02");
    const bool has_custom_border_color =
        add_extension(VK_EXT_CUSTOM_BORDER_COLOR_EXTENSION_NAME, is_qualcomm,
                      "it is broken on most Qualcomm driver versions");
    const bool has_index_type_uint8 =
        add_extension(VK_EXT_INDEX_TYPE_UINT8_EXTENSION_NAME, is_moltenvk,
                      "uint8 index conversion causes memory leaks in MoltenVK");
    const bool has_robustness2 = add_extension(VK_EXT_ROBUSTNESS_2_EXTENSION_NAME);
    const bool has_fragment_shader_interlock =
        add_extension(VK_EXT_FRAGMENT_SHADER_INTERLOCK_EXTENSION_NAME, is_nvidia,
                      "it is broken on Nvidia drivers");
    const bool has_pipeline_creation_cache_control =
        add_extension(VK_EXT_PIPELINE_CREATION_CACHE_CONTROL_EXTENSION_NAME, is_nvidia,
                      "it is broken on Nvidia drivers");
    const bool has_fragment_shader_barycentric =
        add_extension(VK_KHR_FRAGMENT_SHADER_BARYCENTRIC_EXTENSION_NAME, is_moltenvk,
                      "the PerVertexKHR attribute is not supported by MoltenVK");
    const bool has_shader_float16 = add_extension(VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME);
    const bool has_load_store_op_none_ext =
        std::any_of(available_extensions.begin(), available_extensions.end(),
                    [](const std::string& name) {
                        return name == VK_EXT_LOAD_STORE_OP_NONE_EXTENSION_NAME;
                    });
    load_store_op_none =
        has_load_store_op_none_ext
            ? add_extension(VK_EXT_LOAD_STORE_OP_NONE_EXTENSION_NAME)
            : add_extension(VK_KHR_LOAD_STORE_OP_NONE_EXTENSION_NAME);
    const bool has_image_compression_control_ext =
        std::any_of(available_extensions.begin(), available_extensions.end(),
                    [](const std::string& name) {
                        return name == VK_EXT_IMAGE_COMPRESSION_CONTROL_EXTENSION_NAME;
                    });
    image_compression_control =
        has_image_compression_control_ext &&
        add_extension(VK_EXT_IMAGE_COMPRESSION_CONTROL_EXTENSION_NAME);
    constexpr int gpu_tier_cap = GetGpuTierCap();
    const bool has_fragment_shading_rate =
        gpu_tier_cap >= 1 && add_extension(VK_KHR_FRAGMENT_SHADING_RATE_EXTENSION_NAME);

    const auto family_properties = physical_device.getQueueFamilyProperties();
    if (family_properties.empty()) {
        LOG_CRITICAL(Render_Vulkan, "Physical device reported no queues.");
        return false;
    }

#ifndef HAVE_LIBRETRO
    // Find graphics queue family. LibRetro builds skip this since queue_family_index
    // is already set by LibRetroVKInstance from the frontend-provided context.
    bool graphics_queue_found = false;
    for (std::size_t i = 0; i < family_properties.size(); i++) {
        const u32 index = static_cast<u32>(i);
        if (family_properties[i].queueFlags & vk::QueueFlagBits::eGraphics) {
            queue_family_index = index;
            graphics_queue_found = true;
        }
    }

    if (!graphics_queue_found) {
        LOG_CRITICAL(Render_Vulkan, "Unable to find graphics and/or present queues.");
        return false;
    }
#endif

    static constexpr std::array<f32, 2> queue_priorities = {1.0f, 0.8f};

#ifdef HAVE_LIBRETRO
    constexpr u32 queue_count = 1;
#else
    // Use a second queue from the graphics family for presentation when available. On Android
    // vkQueuePresentKHR can block for a full frame; a separate queue keeps command submission
    // from waiting behind presentation on the same queue.
    const u32 queue_count = std::min<u32>(family_properties[queue_family_index].queueCount, 2);
#endif

    if (queue_family_index < family_properties.size()) {
        gpu_timestamp_valid_bits = family_properties[queue_family_index].timestampValidBits;
    }
    gpu_timestamp_period = properties.limits.timestampPeriod;
    gpu_timestamp_supported = gpu_timestamp_valid_bits != 0 && gpu_timestamp_period > 0.0f;
    LOG_INFO(Render_Vulkan,
             "GPU timestamp support: supported={} valid_bits={} period_ns={:.1f}",
             gpu_timestamp_supported, gpu_timestamp_valid_bits, gpu_timestamp_period);

    const vk::DeviceQueueCreateInfo queue_info = {
        .queueFamilyIndex = queue_family_index,
        .queueCount = queue_count,
        .pQueuePriorities = queue_priorities.data(),
    };

    vk::StructureChain device_chain = {
        vk::DeviceCreateInfo{
            .queueCreateInfoCount = 1u,
            .pQueueCreateInfos = &queue_info,
            .enabledExtensionCount = static_cast<u32>(enabled_extensions.size()),
            .ppEnabledExtensionNames = enabled_extensions.data(),
        },
        vk::PhysicalDeviceFeatures2{
            .features{
                .robustBufferAccess = features.robustBufferAccess,
                .geometryShader = features.geometryShader,
                .sampleRateShading = features.sampleRateShading,
                .logicOp = features.logicOp,
                .samplerAnisotropy = features.samplerAnisotropy,
                .fragmentStoresAndAtomics = features.fragmentStoresAndAtomics,
                .shaderStorageImageMultisample = features.shaderStorageImageMultisample,
                .shaderClipDistance = features.shaderClipDistance,
            },
        },
        vk::PhysicalDevicePortabilitySubsetFeaturesKHR{},
        vk::PhysicalDeviceTimelineSemaphoreFeaturesKHR{},
        vk::PhysicalDeviceExtendedDynamicStateFeaturesEXT{},
        vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT{},
        vk::PhysicalDeviceVertexInputDynamicStateFeaturesEXT{},
        vk::PhysicalDeviceCustomBorderColorFeaturesEXT{},
        vk::PhysicalDeviceIndexTypeUint8FeaturesEXT{},
        vk::PhysicalDeviceRobustness2FeaturesEXT{},
        vk::PhysicalDeviceFragmentShaderInterlockFeaturesEXT{},
        vk::PhysicalDevicePipelineCreationCacheControlFeaturesEXT{},
        vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR{},
        vk::PhysicalDeviceShaderFloat16Int8FeaturesKHR{},
        vk::PhysicalDeviceFragmentShadingRateFeaturesKHR{},
    };

#define PROP_GET(structName, prop, property) property = properties_chain.get<structName>().prop;

#define FEAT_SET(structName, feature, property)                                                    \
    if (feature_chain.get<structName>().feature) {                                                 \
        property = true;                                                                           \
        device_chain.get<structName>().feature = true;                                             \
    } else {                                                                                       \
        property = false;                                                                          \
        device_chain.get<structName>().feature = false;                                            \
    }

    if (has_portability_subset) {
        FEAT_SET(vk::PhysicalDevicePortabilitySubsetFeaturesKHR, triangleFans,
                 triangle_fan_supported)
        FEAT_SET(vk::PhysicalDevicePortabilitySubsetFeaturesKHR, imageViewFormatReinterpretation,
                 image_view_reinterpretation)
        PROP_GET(vk::PhysicalDevicePortabilitySubsetPropertiesKHR,
                 minVertexInputBindingStrideAlignment, min_vertex_stride_alignment)
    } else {
        device_chain.unlink<vk::PhysicalDevicePortabilitySubsetFeaturesKHR>();
    }

    if (has_timeline_semaphores) {
        FEAT_SET(vk::PhysicalDeviceTimelineSemaphoreFeaturesKHR, timelineSemaphore,
                 timeline_semaphores)
    } else {
        device_chain.unlink<vk::PhysicalDeviceTimelineSemaphoreFeaturesKHR>();
    }

    if (has_index_type_uint8) {
        FEAT_SET(vk::PhysicalDeviceIndexTypeUint8FeaturesEXT, indexTypeUint8, index_type_uint8)
    } else {
        device_chain.unlink<vk::PhysicalDeviceIndexTypeUint8FeaturesEXT>();
    }

    if (has_robustness2) {
        FEAT_SET(vk::PhysicalDeviceRobustness2FeaturesEXT, nullDescriptor, null_descriptor)
    } else {
        device_chain.unlink<vk::PhysicalDeviceRobustness2FeaturesEXT>();
    }

    if (has_fragment_shader_interlock) {
        FEAT_SET(vk::PhysicalDeviceFragmentShaderInterlockFeaturesEXT, fragmentShaderPixelInterlock,
                 fragment_shader_interlock)
    } else {
        device_chain.unlink<vk::PhysicalDeviceFragmentShaderInterlockFeaturesEXT>();
    }

    if (has_extended_dynamic_state) {
        FEAT_SET(vk::PhysicalDeviceExtendedDynamicStateFeaturesEXT, extendedDynamicState,
                 extended_dynamic_state)

        // Arm erratum 3809538. ARM driver versions read as r<major>p<minor>
        const u32 version = properties.driverVersion;
        loses_dynamic_state_on_pipeline_change =
            is_arm && (VK_API_VERSION_MAJOR(version) < 44 ||
                       (VK_API_VERSION_MAJOR(version) == 44 && VK_API_VERSION_MINOR(version) < 1));
        if (loses_dynamic_state_on_pipeline_change) {
            LOG_INFO(Render_Vulkan, "Setting dynamic state again on pipeline changes (ARM driver "
                                    "older than r44p1)");
        }
    } else {
        device_chain.unlink<vk::PhysicalDeviceExtendedDynamicStateFeaturesEXT>();
    }

    if (has_extended_dynamic_state3) {
        FEAT_SET(vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT,
                 extendedDynamicState3ColorBlendEquation, dynamic_blend_equation)
        FEAT_SET(vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT,
                 extendedDynamicState3ColorWriteMask, dynamic_color_write_mask)
        if (is_samsung && dynamic_blend_equation) {
            LOG_WARNING(Render_Vulkan, "Dynamic color blend equation has been blacklisted because "
                                       "it is broken on Samsung drivers");
            dynamic_blend_equation = false;
            device_chain.get<vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT>()
                .extendedDynamicState3ColorBlendEquation = false;
        }

        loses_blend_state_on_colorless_pipeline =
            driver_id == vk::DriverIdKHR::eMesaLlvmpipe &&
            (dynamic_blend_equation || dynamic_color_write_mask);
        if (loses_blend_state_on_colorless_pipeline) {
            LOG_INFO(Render_Vulkan, "Setting color blend state again after pipelines without "
                                    "color attachments because it is being lost on lavapipe.");
        }
    } else {
        device_chain.unlink<vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT>();
    }

    if (has_vertex_input_dynamic_state) {
        FEAT_SET(vk::PhysicalDeviceVertexInputDynamicStateFeaturesEXT, vertexInputDynamicState,
                 vertex_input_dynamic_state)
    } else {
        device_chain.unlink<vk::PhysicalDeviceVertexInputDynamicStateFeaturesEXT>();
    }

    if (has_custom_border_color) {
        FEAT_SET(vk::PhysicalDeviceCustomBorderColorFeaturesEXT, customBorderColors,
                 custom_border_color)
        FEAT_SET(vk::PhysicalDeviceCustomBorderColorFeaturesEXT, customBorderColorWithoutFormat,
                 custom_border_color)
    } else {
        device_chain.unlink<vk::PhysicalDeviceCustomBorderColorFeaturesEXT>();
    }

    if (has_pipeline_creation_cache_control) {
        FEAT_SET(vk::PhysicalDevicePipelineCreationCacheControlFeaturesEXT,
                 pipelineCreationCacheControl, pipeline_creation_cache_control)
    } else {
        device_chain.unlink<vk::PhysicalDevicePipelineCreationCacheControlFeaturesEXT>();
    }

    if (external_memory_host) {
        PROP_GET(vk::PhysicalDeviceExternalMemoryHostPropertiesEXT, minImportedHostPointerAlignment,
                 min_imported_host_pointer_alignment);
    }

    if (has_fragment_shader_barycentric) {
        FEAT_SET(vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR, fragmentShaderBarycentric,
                 fragment_shader_barycentric)
    } else {
        device_chain.unlink<vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR>();
    }

    if (has_shader_float16) {
        FEAT_SET(vk::PhysicalDeviceShaderFloat16Int8FeaturesKHR, shaderFloat16, shader_float16)
    } else {
        device_chain.unlink<vk::PhysicalDeviceShaderFloat16Int8FeaturesKHR>();
    }

    bool supports_pipeline_shading_rate = false;
    if (has_fragment_shading_rate) {
        vk::PhysicalDeviceFragmentShadingRateFeaturesKHR vrs_features{};
        vk::PhysicalDeviceFeatures2 vrs_query{};
        vrs_query.pNext = &vrs_features;
        physical_device.getFeatures2(&vrs_query);
        supports_pipeline_shading_rate = vrs_features.pipelineFragmentShadingRate;
    }
    if (supports_pipeline_shading_rate) {
        bool supports_2x2 = false;
        try {
            for (const auto& rate : physical_device.getFragmentShadingRatesKHR()) {
                if (rate.fragmentSize.width == 2 && rate.fragmentSize.height == 2 &&
                    (rate.sampleCounts & vk::SampleCountFlagBits::e1)) {
                    supports_2x2 = true;
                    break;
                }
            }
        } catch (const vk::SystemError& err) {
            LOG_WARNING(Render_Vulkan, "Unable to query fragment shading rates: {}", err.what());
        }
        if (supports_2x2) {
            device_chain.get<vk::PhysicalDeviceFragmentShadingRateFeaturesKHR>()
                .pipelineFragmentShadingRate = true;
            fragment_shading_rate_supported = true;
        } else {
            device_chain.unlink<vk::PhysicalDeviceFragmentShadingRateFeaturesKHR>();
        }
    } else {
        device_chain.unlink<vk::PhysicalDeviceFragmentShadingRateFeaturesKHR>();
    }

#ifdef HAVE_LIBRETRO
    // LibRetro builds: device already created by frontend, just return after feature detection.
    // The frontend does not enable the fragment shading rate feature, so keep VRS off there.
    fragment_shading_rate_supported = false;
#endif

    gpu_tier = fragment_shading_rate_supported
                   ? (fragment_shader_barycentric ? GpuTier::Next : GpuTier::Modern)
                   : GpuTier::Legacy;
    if (gpu_tier_cap < 3 && static_cast<int>(gpu_tier) > gpu_tier_cap) {
        gpu_tier = static_cast<GpuTier>(gpu_tier_cap);
    }
    LOG_INFO(Render_Vulkan,
             "GPU profile: tier={} tier_cap={} fragment_shading_rate={} "
             "fragment_shader_barycentric={} load_store_op_none={}",
             gpu_tier == GpuTier::Next       ? "next"
             : gpu_tier == GpuTier::Modern ? "modern"
                                            : "legacy",
             gpu_tier_cap, fragment_shading_rate_supported, fragment_shader_barycentric,
             load_store_op_none);

#undef PROP_GET
#undef FEAT_SET

    // Check layered rendering support on MoltenVK
    // MoltenVK maps Metal's layeredRendering capability to shaderOutputLayer
    if (is_moltenvk) {
        vk::PhysicalDeviceVulkan12Features vulkan12_features;
        vk::PhysicalDeviceFeatures2 features2;
        features2.pNext = &vulkan12_features;
        physical_device.getFeatures2(&features2);
        if (!vulkan12_features.shaderOutputLayer) {
            LOG_INFO(Render_Vulkan,
                     "Disabling layered rendering (shaderOutputLayer not supported by device)");
            layered_rendering_supported = false;
        }
    }

#ifdef HAVE_LIBRETRO
    return true;
#else
    try {
        device = physical_device.createDeviceUnique(device_chain.get());
    } catch (vk::ExtensionNotPresentError& err) {
        LOG_CRITICAL(Render_Vulkan, "Some required extensions are not available {}", err.what());
        return false;
    }

    VULKAN_HPP_DEFAULT_DISPATCHER.init(*device);

    graphics_queue = device->getQueue(queue_family_index, 0);
    if (queue_count > 1) {
        present_queue = device->getQueue(queue_family_index, 1);
        dedicated_present_queue = true;
        LOG_INFO(Render_Vulkan, "Present queue: dedicated (family {}, queue 1)",
                 queue_family_index);
    } else {
        present_queue = graphics_queue;
        dedicated_present_queue = false;
        LOG_INFO(Render_Vulkan, "Present queue: shared (family {} has one queue)",
                 queue_family_index);
    }

    CreateAllocator();
    return true;
#endif
}

void Instance::CreateAllocator() {
    const VmaVulkanFunctions functions = {
        .vkGetInstanceProcAddr = VULKAN_HPP_DEFAULT_DISPATCHER.vkGetInstanceProcAddr,
        .vkGetDeviceProcAddr = VULKAN_HPP_DEFAULT_DISPATCHER.vkGetDeviceProcAddr,
    };

    const VmaAllocatorCreateInfo allocator_info = {
        .physicalDevice = physical_device,
        .device = GetDevice(),
        .pVulkanFunctions = &functions,
        .instance = GetInstance(),
        .vulkanApiVersion = TargetVulkanApiVersion,
    };

    const VkResult result = vmaCreateAllocator(&allocator_info, &allocator);
    if (result != VK_SUCCESS) {
        UNREACHABLE_MSG("Failed to initialize VMA with error {}", result);
    }
}

void Instance::LogMaliCapabilities() {
    const auto has_ext = [&](const char* name) {
        return std::any_of(available_extensions.begin(), available_extensions.end(),
                           [name](const std::string& ext) {
                               return std::string_view{ext} == name;
                           });
    };
    const bool has_unified_layouts = has_ext("VK_KHR_unified_image_layouts");
    const bool has_compression_swapchain =
        has_ext(VK_EXT_IMAGE_COMPRESSION_CONTROL_SWAPCHAIN_EXTENSION_NAME);
    const bool has_feedback_loop = has_ext(VK_EXT_ATTACHMENT_FEEDBACK_LOOP_LAYOUT_EXTENSION_NAME);
    const bool has_rasterization_order_arm =
        has_ext(VK_ARM_RASTERIZATION_ORDER_ATTACHMENT_ACCESS_EXTENSION_NAME);
    const bool has_rasterization_order_ext =
        has_ext(VK_EXT_RASTERIZATION_ORDER_ATTACHMENT_ACCESS_EXTENSION_NAME);
    const bool has_sync2 = has_ext(VK_KHR_SYNCHRONIZATION_2_EXTENSION_NAME);
    const bool has_dynamic_rendering = has_ext(VK_KHR_DYNAMIC_RENDERING_EXTENSION_NAME);
    const bool has_memory_priority = has_ext(VK_EXT_MEMORY_PRIORITY_EXTENSION_NAME);
    const bool has_memory_budget = has_ext(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
    const bool has_compression_control = has_ext(VK_EXT_IMAGE_COMPRESSION_CONTROL_EXTENSION_NAME);

    LOG_INFO(Render_Vulkan,
             "Mali capabilities: vendor=0x{:04x} device=0x{:04x} device_name={} driver_id={} "
             "driver_name={} driver_info={} api={}",
             properties.vendorID, properties.deviceID, properties.deviceName.data(),
             static_cast<u32>(driver_id), vendor_name, driver_info,
             GetReadableVersion(properties.apiVersion));
    LOG_INFO(Render_Vulkan,
             "Mali extensions: unified_image_layouts={} image_compression_control={} "
             "image_compression_control_swapchain={} attachment_feedback_loop={} "
             "rasterization_order_arm={} rasterization_order_ext={} sync2={} dynamic_rendering={} "
             "memory_priority={} memory_budget={} load_store_op_none={}",
             has_unified_layouts, has_compression_control, has_compression_swapchain,
             has_feedback_loop, has_rasterization_order_arm, has_rasterization_order_ext, has_sync2,
             has_dynamic_rendering, has_memory_priority, has_memory_budget, load_store_op_none);

    if (!image_compression_control) {
        LOG_INFO(Render_Vulkan,
                 "Mali image compression: unavailable (VK_EXT_image_compression_control not "
                 "enabled; AFBC state must be verified externally)");
        return;
    }

    constexpr std::array formats = {
        VideoCore::PixelFormat::RGB565,
        VideoCore::PixelFormat::RGBA8,
        VideoCore::PixelFormat::D24S8,
    };
    for (const auto format : formats) {
        const auto& traits = GetTraits(format);
        const vk::PhysicalDeviceImageFormatInfo2 format_info = {
            .format = traits.native,
            .type = vk::ImageType::e2D,
            .tiling = vk::ImageTiling::eOptimal,
            .usage = traits.usage,
            .flags = {},
        };
        try {
            const auto chain = physical_device.getImageFormatProperties2<
                vk::ImageFormatProperties2, vk::ImageCompressionPropertiesEXT>(format_info);
            const auto& compression = chain.get<vk::ImageCompressionPropertiesEXT>();
            LOG_INFO(Render_Vulkan,
                     "Mali image compression: format={} usage=0x{:x} flags=0x{:x} "
                     "fixed_rate=0x{:x} (driver query only; not proof AFBC is active)",
                     vk::to_string(traits.native), static_cast<u32>(traits.usage),
                     static_cast<u32>(compression.imageCompressionFlags),
                     static_cast<u32>(compression.imageCompressionFixedRateFlags));
        } catch (const vk::SystemError& err) {
            LOG_WARNING(Render_Vulkan,
                        "Mali image compression query failed: format={} error={}",
                        vk::to_string(traits.native), err.what());
        }
    }
}

void Instance::CollectToolingInfo() {
    if (!tooling_info) {
        return;
    }
    const vk::StructureChain property_chain =
        physical_device
            .getProperties2<vk::PhysicalDeviceProperties2, vk::PhysicalDeviceDriverProperties>();
    const vk::PhysicalDeviceDriverProperties driver =
        property_chain.get<vk::PhysicalDeviceDriverProperties>();

    driver_id = driver.driverID;
    vendor_name = driver.driverName.data();

    const std::string model_name{GetModelName()};
    const std::string driver_version = GetDriverVersionName();
    const std::string driver_name = fmt::format("{} {}", vendor_name, driver_version);
    const std::string api_version = GetReadableVersion(properties.apiVersion);
    const std::string extensions = fmt::format("{}", fmt::join(available_extensions, ", "));

    LOG_INFO(Render_Vulkan, "VK_DRIVER: {}", driver_name);
    LOG_INFO(Render_Vulkan, "VK_DEVICE: {}", model_name);
    LOG_INFO(Render_Vulkan, "VK_VERSION: {}", api_version);
    const auto tools = physical_device.getToolPropertiesEXT();
    for (const vk::PhysicalDeviceToolProperties& tool : tools) {
        const std::string_view name = tool.name;
        LOG_INFO(Render_Vulkan, "Attached debugging tool: {}", name);
        has_renderdoc = has_renderdoc || name == "RenderDoc";
        has_nsight_graphics = has_nsight_graphics || name == "NVIDIA Nsight Graphics";
    }
}

} // namespace Vulkan
