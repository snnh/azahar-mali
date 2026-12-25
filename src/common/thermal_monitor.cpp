// Copyright 2026 Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#include "common/thermal_monitor.h"

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <optional>
#include <system_error>
#include <vector>

#include "common/logging/log.h"
#if defined(ANDROID) && !defined(HAVE_LIBRETRO)
#include "common/android_utils.h"
#endif

namespace Common {

namespace {

constexpr f64 kUnavailable = std::numeric_limits<f64>::quiet_NaN();

std::optional<f64> ReadNumberFile(const std::string& path) {
    if (path.empty()) {
        return std::nullopt;
    }
    std::ifstream file(path);
    if (!file) {
        return std::nullopt;
    }
    std::string line;
    if (!std::getline(file, line) || line.empty()) {
        return std::nullopt;
    }
    char* end = nullptr;
    const f64 value = std::strtod(line.c_str(), &end);
    if (end == line.c_str() || !std::isfinite(value)) {
        return std::nullopt;
    }
    return value;
}

std::string FindFirstReadable(std::initializer_list<const char*> paths) {
    for (const char* path : paths) {
        if (ReadNumberFile(path).has_value()) {
            return path;
        }
    }
    return {};
}

std::string FindDevfreqFile(const char* leaf, bool prefer_gpu) {
    try {
        std::error_code ec;
        const std::filesystem::path root{"/sys/class/devfreq"};
        std::filesystem::directory_iterator it{root, ec};
        if (ec) {
            return {};
        }
        std::string first;
        for (const auto& entry : it) {
            const std::string name = entry.path().filename().string();
            const bool gpu_like = name.find("gpu") != std::string::npos ||
                                  name.find("mali") != std::string::npos ||
                                  name.find("kgsl") != std::string::npos;
            if (prefer_gpu && !gpu_like) {
                continue;
            }
            const std::filesystem::path candidate = entry.path() / leaf;
            if (!ReadNumberFile(candidate.string()).has_value()) {
                continue;
            }
            if (first.empty()) {
                first = candidate.string();
            }
            if (gpu_like) {
                return candidate.string();
            }
        }
        return first;
    } catch (const std::exception&) {
        return {};
    }
}

f64 NormalizeFrequencyMhz(f64 raw) {
    if (!std::isfinite(raw) || raw <= 0.0) {
        return kUnavailable;
    }
    // Most Linux devfreq/sysfs nodes report Hz, some vendor nodes report kHz, and a few report MHz.
    if (raw > 1'000'000.0) {
        return raw / 1'000'000.0;
    }
    if (raw > 10'000.0) {
        return raw / 1'000.0;
    }
    return raw;
}

} // namespace

ThermalMonitor::ThermalMonitor() {
    sample.battery_temp_c = kUnavailable;
    sample.thermal_status = -1;
    sample.thermal_headroom = kUnavailable;
    sample.gpu_freq_mhz = kUnavailable;
    sample.gpu_load_pct = kUnavailable;
    DiscoverSysfsPaths();
}

void ThermalMonitor::DiscoverSysfsPaths() {
    gpu_freq_path = FindFirstReadable({
        "/sys/kernel/gpu/gpu_freq",
        "/sys/class/kgsl/kgsl-3d0/gpuclk",
        "/sys/class/kgsl/kgsl-3d0/devfreq/cur_freq",
    });
    if (gpu_freq_path.empty()) {
        gpu_freq_path = FindDevfreqFile("cur_freq", true);
    }

    gpu_load_path = FindFirstReadable({
        "/sys/kernel/gpu/gpu_utilization",
        "/sys/kernel/gpu/gpu_load",
        "/sys/class/kgsl/kgsl-3d0/gpu_busy_percentage",
    });
    if (gpu_load_path.empty()) {
        gpu_load_path = FindDevfreqFile("load", true);
        if (gpu_load_path.empty()) {
            gpu_load_path = FindDevfreqFile("gpu_load", true);
        }
    }
}

void ThermalMonitor::LogAvailability() {
    if (logged) {
        return;
    }
    logged = true;
    LOG_INFO(Common,
             "Thermal diagnostics: battery_temp={} thermal_status={} thermal_headroom={} "
             "gpu_freq_path={} gpu_load_path={}",
             !std::isnan(sample.battery_temp_c), sample.thermal_status >= 0,
             !std::isnan(sample.thermal_headroom),
             gpu_freq_path.empty() ? "unavailable" : gpu_freq_path,
             gpu_load_path.empty() ? "unavailable" : gpu_load_path);
}

void ThermalMonitor::Refresh() {
    sample.battery_temp_c = kUnavailable;
    sample.thermal_status = -1;
    sample.thermal_headroom = kUnavailable;
    sample.gpu_freq_mhz = kUnavailable;
    sample.gpu_load_pct = kUnavailable;

#if defined(ANDROID) && !defined(HAVE_LIBRETRO)
    sample.battery_temp_c = AndroidUtils::GetBatteryTemperatureC();
    sample.thermal_status = AndroidUtils::GetThermalStatus();
    sample.thermal_headroom = AndroidUtils::GetThermalHeadroom();
#endif

    if (const auto raw = ReadNumberFile(gpu_freq_path)) {
        sample.gpu_freq_mhz = NormalizeFrequencyMhz(*raw);
    }
    if (const auto raw = ReadNumberFile(gpu_load_path)) {
        sample.gpu_load_pct = *raw;
    }
    LogAvailability();
}

const ThermalSample& ThermalMonitor::Sample() {
    const auto now = std::chrono::steady_clock::now();
    if (!initialized || now >= next_refresh) {
        Refresh();
        next_refresh = now + std::chrono::seconds{1};
        initialized = true;
    }
    return sample;
}

} // namespace Common
