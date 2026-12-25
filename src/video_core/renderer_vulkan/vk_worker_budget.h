// Copyright 2023-2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#pragma once

#include <algorithm>

#include "common/aarch64/cpu_topology.h"

namespace Vulkan {

/// Per-pool worker counts for shader and pipeline compilation.
struct WorkerBudget {
    unsigned pipelines;
    unsigned shaders;
};

/// Actual pipeline creation is serialized behind a mutex, yet the two pools stay separate:
/// neither pool is ever zero, and no pool exceeds the symmetric baseline for its core class.
constexpr WorkerBudget GetWorkerBudget(unsigned hardware_threads, Common::ArmCpuTopology topology) {
    // Baseline per pool: clamp(hardware_threads / 2, 1, 4); hardware_threads == 0 also yields 1.
    const unsigned default_count = std::clamp(hardware_threads / 2, 1U, 4U);
    const unsigned allowed = topology.performance + topology.efficiency + topology.unknown;
    // Empty topology (non-target platforms) preserves the default baseline unchanged.
    const unsigned baseline = allowed != 0
                                  ? std::min(default_count, std::clamp(allowed / 2, 1U, 4U))
                                  : default_count;
    // Unknown or small-core topologies keep the legacy symmetric baseline counts.
    if (topology.unknown > 0 || topology.performance < 6) {
        return {baseline, baseline};
    }
    // Modern big.LITTLE: reserve 2 performance cores of headroom; little cores do not count.
    const unsigned pipelines = std::min(2U, baseline);
    const unsigned shaders = std::min(baseline, topology.performance - 2 - pipelines);
    return {pipelines, shaders};
}

} // namespace Vulkan
