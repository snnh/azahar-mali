// Copyright 2026 Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#pragma once

#include <limits>

#include "common/common_types.h"

namespace Core {

/// GPU stages bracketed by Vulkan timestamp queries when frame diagnostics are enabled.
enum class GpuStage : u8 {
    Renderpass,
    DisplayTransfer,
    TextureTransfer,
    PresentCopy,
    Count,
};

/// A query-pair allocation. The generation guards against reusing a stale token after the slot was
/// collected.
struct GpuTimestampToken {
    u32 slot = ~u32{0};
    u32 generation = 0;

    [[nodiscard]] bool Valid() const noexcept {
        return slot != ~u32{0};
    }
};

/// Per-system-frame accumulated GPU stage durations, in nanoseconds.
struct GpuFrameSample {
    u64 renderpass_ns{};
    u64 display_transfer_ns{};
    u64 texture_transfer_ns{};
    u64 present_copy_ns{};
    u64 scopes{};
};

inline void AddGpuStageDuration(GpuFrameSample& sample, GpuStage stage, u64 ns) noexcept {
    switch (stage) {
    case GpuStage::Renderpass:
        sample.renderpass_ns += ns;
        break;
    case GpuStage::DisplayTransfer:
        sample.display_transfer_ns += ns;
        break;
    case GpuStage::TextureTransfer:
        sample.texture_transfer_ns += ns;
        break;
    case GpuStage::PresentCopy:
        sample.present_copy_ns += ns;
        break;
    case GpuStage::Count:
        return;
    }
    ++sample.scopes;
}

inline u64 GpuTimestampTicksToNanoseconds(u64 ticks, f64 period_ns) noexcept {
    if (ticks == 0 || period_ns <= 0.0) {
        return 0;
    }
    const f64 ns = static_cast<f64>(ticks) * period_ns;
    if (ns >= static_cast<f64>(std::numeric_limits<u64>::max())) {
        return std::numeric_limits<u64>::max();
    }
    return static_cast<u64>(ns + 0.5);
}

} // namespace Core
