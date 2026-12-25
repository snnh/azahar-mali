// Copyright 2026 Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#pragma once

#include <chrono>
#include <string>

#include "common/common_types.h"

namespace Common {

/// Best-effort thermal and GPU frequency sample for frame diagnostics.
/// Android battery/PowerManager values are sampled through JNI; sysfs values are used only when
/// readable by the app. Unavailable values are NaN (thermal_status is -1).
struct ThermalSample {
    f64 battery_temp_c{};
    s32 thermal_status{};
    f64 thermal_headroom{};
    f64 gpu_freq_mhz{};
    f64 gpu_load_pct{};
};

class ThermalMonitor {
public:
    ThermalMonitor();

    /// Returns the cached sample, refreshing it at most once per second.
    const ThermalSample& Sample();

private:
    void Refresh();
    void DiscoverSysfsPaths();
    void LogAvailability();

    ThermalSample sample{};
    std::chrono::steady_clock::time_point next_refresh{};
    std::string gpu_freq_path;
    std::string gpu_load_path;
    bool initialized{};
    bool logged{};
};

} // namespace Common
