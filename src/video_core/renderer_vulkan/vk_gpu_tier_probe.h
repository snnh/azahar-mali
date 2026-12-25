// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#pragma once

namespace Common {
class DynamicLibrary;
}

namespace Vulkan {

/// Result of a lightweight Vulkan capability probe used by the Android UI.
/// tier is -1 when Vulkan could not be initialized, otherwise GpuTier (0/1/2).
struct GpuTierProbeResult {
    int tier = -1;
    bool fragment_shading_rate = false;
    bool fragment_shader_barycentric = false;
    int tier_cap = 3;
};

/// Probes the Vulkan driver without creating a logical device.
/// When library is non-null (for example the active Android custom driver), it is used for the
/// probe and the caller's Vulkan-Hpp dispatcher is restored afterwards.
GpuTierProbeResult ProbeGpuTier(const Common::DynamicLibrary* library = nullptr);

} // namespace Vulkan
