// Copyright 2026 Citra Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the license.txt file included.

#pragma once

#include <iosfwd>
#include <span>
#include <vector>

namespace Common {

/// Number of allowed Arm64 CPUs per performance/efficiency/unknown class.
struct ArmCpuTopology {
    unsigned performance{};
    unsigned efficiency{};
    unsigned unknown{};
};

/**
 * Parses Linux /proc/cpuinfo text and classifies only the allowed CPU IDs.
 * @param cpuinfo Stream containing /proc/cpuinfo formatted text
 * @param allowed_cpus CPU IDs to consider; other IDs are ignored
 */
ArmCpuTopology ParseArmCpuTopology(std::istream& cpuinfo, std::span<const unsigned> allowed_cpus);

/**
 * Parses Linux /proc/cpuinfo text and classifies every CPU record in it.
 * @param cpuinfo Stream containing /proc/cpuinfo formatted text
 */
ArmCpuTopology ParseArmCpuTopology(std::istream& cpuinfo);

/**
 * Selects the allowed Arm64 performance CPU IDs suitable for affinity pinning.
 * @param cpuinfo Stream containing /proc/cpuinfo formatted text
 * @param allowed_cpus CPU IDs to consider; other IDs are ignored
 * @return Unique allowed performance CPU IDs in allowed order, or {} when the topology is not
 *         supported (needs >= 6 performance, >= 1 efficiency and no unknown CPUs)
 */
std::vector<unsigned> SelectArmPerformanceCpus(std::istream& cpuinfo,
                                               std::span<const unsigned> allowed_cpus);

/**
 * Gets the topology of all online Arm64 CPUs reported by /proc/cpuinfo.
 * This is independent of the calling thread's affinity mask, which Android may restrict to a
 * subset of online CPUs.
 * @return Topology counts, or {} when unavailable
 */
ArmCpuTopology GetArmCpuTopology();

/**
 * Pins the calling thread to the performance CPUs reported by /proc/cpuinfo on Android arm64.
 * The system topology must have >= 6 performance, >= 1 efficiency and no unknown CPUs. Narrowing
 * is limited to the performance CPUs in the thread's current affinity mask and is skipped unless
 * that mask stays stable between reading and applying.
 * @param thread_name Thread name used for logging
 */
void ApplyArmPerformanceAffinity(const char* thread_name);

} // namespace Common
