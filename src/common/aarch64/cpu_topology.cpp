// Copyright 2026 Citra Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the license.txt file included.
//
// CPU part IDs follow util-linux lscpu-arm.c:
// https://github.com/util-linux/util-linux/blob/master/sys-utils/lscpu-arm.c

#include "common/aarch64/cpu_topology.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <istream>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#if defined(__ANDROID__) && defined(__aarch64__)
#include <cerrno>
#include <fstream>
#include <sched.h>
#include "common/logging/log.h"
#endif

namespace Common {
namespace {

constexpr unsigned kArmImplementer = 0x41;
// C2-Pro shares the C1-Pro part number; C2-Ultra has its own part number.
// Sources: Arm C2-Ultra TRM and linux arch/arm64/include/asm/cputype.h (0xD96).
constexpr std::array<unsigned, 16> kPerformanceParts{
    0xd0b, 0xd0d, 0xd41, 0xd44, 0xd47, 0xd48, 0xd4d,
    0xd4e, 0xd81, 0xd82, 0xd85, 0xd87, 0xd8b, 0xd8c, 0xd90, 0xd96,
};
constexpr std::array<unsigned, 5> kEfficiencyParts{0xd03, 0xd05, 0xd46, 0xd80, 0xd8a};

// Minimum usable big.LITTLE topology for pinning work to the performance cluster.
constexpr unsigned kMinPerformanceCpus = 6;
constexpr unsigned kMinEfficiencyCpus = 1;

enum class CpuClass : std::uint8_t { Unknown, Performance, Efficiency };

struct ArmCpuSelection {
    ArmCpuTopology topology;
    std::vector<unsigned> performance_cpus;
};

std::string_view Trim(std::string_view text) {
    constexpr std::string_view kSpace = " \t\r\n";
    const std::size_t begin = text.find_first_not_of(kSpace);
    if (begin == std::string_view::npos) {
        return {};
    }
    const std::size_t end = text.find_last_not_of(kSpace);
    return text.substr(begin, end - begin + 1);
}

// Parses a whole string as base 10 or, for base 16, as a "0x" prefixed number.
bool ParseNumber(std::string_view text, int base, unsigned& value) {
    if (text.empty()) {
        return false;
    }
    if (base == 16) {
        if (text.size() < 3 || text[0] != '0' || (text[1] != 'x' && text[1] != 'X')) {
            return false;
        }
        text.remove_prefix(2);
    }
    const auto [ptr, ec] = std::from_chars(text.data(), text.data() + text.size(), value, base);
    return ec == std::errc{} && ptr == text.data() + text.size();
}

CpuClass Classify(unsigned implementer, unsigned part) {
    if (implementer != kArmImplementer) {
        return CpuClass::Unknown;
    }
    if (std::ranges::find(kPerformanceParts, part) != kPerformanceParts.end()) {
        return CpuClass::Performance;
    }
    if (std::ranges::find(kEfficiencyParts, part) != kEfficiencyParts.end()) {
        return CpuClass::Efficiency;
    }
    return CpuClass::Unknown;
}

// One /proc/cpuinfo record; a blank line, a new "processor" line or EOF ends it.
// Malformed, conflicting or duplicate fields invalidate the whole record.
struct Record {
    std::optional<unsigned> processor, implementer, part;
    bool invalid{};

    void Read(std::optional<unsigned>& field, std::string_view text, int base) {
        unsigned value = 0;
        if (ParseNumber(text, base, value) && !field) {
            field = value;
        } else {
            invalid = true;
        }
    }
};

template <typename Callback>
void ForEachCpuRecord(std::istream& cpuinfo, Callback&& callback) {
    Record current;
    std::string line;
    while (std::getline(cpuinfo, line)) {
        const std::string_view text = Trim(line);
        if (text.empty()) {
            callback(current);
            current = Record{};
            continue;
        }
        const std::size_t colon = text.find(':');
        if (colon == std::string_view::npos) {
            continue;
        }
        const std::string_view key = Trim(text.substr(0, colon));
        const std::string_view value = Trim(text.substr(colon + 1));
        if (key == "processor") {
            callback(current);
            current = Record{};
            current.Read(current.processor, value, 10);
        } else if (key == "CPU implementer") {
            current.Read(current.implementer, value, 16);
        } else if (key == "CPU part") {
            current.Read(current.part, value, 16);
        }
    }
    callback(current);
}

ArmCpuSelection MakeCpuSelection(ArmCpuTopology topology,
                                 std::vector<unsigned> performance_cpus) {
    ArmCpuSelection result;
    result.topology = topology;
    if (topology.performance < kMinPerformanceCpus ||
        topology.efficiency < kMinEfficiencyCpus || topology.unknown != 0) {
        return result;
    }
    result.performance_cpus = std::move(performance_cpus);
    return result;
}

ArmCpuSelection ParseCpuSelection(std::istream& cpuinfo, std::span<const unsigned> allowed_cpus) {
    const std::size_t count = allowed_cpus.size();
    std::vector<std::optional<CpuClass>> states(count);

    ForEachCpuRecord(cpuinfo, [&](const Record& record) {
        if (!record.processor) {
            return;
        }
        const auto it = std::find(allowed_cpus.begin(), allowed_cpus.end(), *record.processor);
        if (it == allowed_cpus.end()) {
            return;
        }
        const std::size_t index = static_cast<std::size_t>(it - allowed_cpus.begin());
        if (states[index] || record.invalid || !record.implementer || !record.part) {
            states[index] = CpuClass::Unknown;
        } else {
            states[index] = Classify(*record.implementer, *record.part);
        }
    });

    ArmCpuTopology topology;
    std::vector<unsigned> performance_cpus;
    for (std::size_t i = 0; i < count; ++i) {
        const auto earlier = allowed_cpus.first(i);
        if (std::find(earlier.begin(), earlier.end(), allowed_cpus[i]) != earlier.end()) {
            continue;
        }
        switch (states[i].value_or(CpuClass::Unknown)) {
        case CpuClass::Performance:
            ++topology.performance;
            performance_cpus.push_back(allowed_cpus[i]);
            break;
        case CpuClass::Efficiency:
            ++topology.efficiency;
            break;
        case CpuClass::Unknown:
            ++topology.unknown;
            break;
        }
    }
    return MakeCpuSelection(topology, std::move(performance_cpus));
}

ArmCpuSelection ParseAllCpuSelection(std::istream& cpuinfo) {
    std::map<unsigned, CpuClass> states;
    ForEachCpuRecord(cpuinfo, [&](const Record& record) {
        if (!record.processor) {
            return;
        }
        const CpuClass cpu_class =
            !record.invalid && record.implementer && record.part
                ? Classify(*record.implementer, *record.part)
                : CpuClass::Unknown;
        const auto [it, inserted] = states.emplace(*record.processor, cpu_class);
        if (!inserted) {
            it->second = CpuClass::Unknown;
        }
    });

    ArmCpuTopology topology;
    std::vector<unsigned> performance_cpus;
    for (const auto& [cpu, cpu_class] : states) {
        switch (cpu_class) {
        case CpuClass::Performance:
            ++topology.performance;
            performance_cpus.push_back(cpu);
            break;
        case CpuClass::Efficiency:
            ++topology.efficiency;
            break;
        case CpuClass::Unknown:
            ++topology.unknown;
            break;
        }
    }
    return MakeCpuSelection(topology, std::move(performance_cpus));
}

const char* TopologySkipReason(const ArmCpuTopology& topology) {
    if (topology.unknown > 0) {
        return "unknown cpus present";
    }
    if (topology.efficiency < kMinEfficiencyCpus) {
        return "all performance or no efficiency cpus";
    }
    if (topology.performance < kMinPerformanceCpus) {
        return "too few performance cpus";
    }
    return "topology not supported";
}

} // namespace

ArmCpuTopology ParseArmCpuTopology(std::istream& cpuinfo, std::span<const unsigned> allowed_cpus) {
    return ParseCpuSelection(cpuinfo, allowed_cpus).topology;
}

ArmCpuTopology ParseArmCpuTopology(std::istream& cpuinfo) {
    return ParseAllCpuSelection(cpuinfo).topology;
}

std::vector<unsigned> SelectArmPerformanceCpus(std::istream& cpuinfo,
                                               std::span<const unsigned> allowed_cpus) {
    return ParseCpuSelection(cpuinfo, allowed_cpus).performance_cpus;
}

#if defined(__ANDROID__) && defined(__aarch64__)
namespace {

std::vector<unsigned> AllowedCpuIds(const cpu_set_t& set) {
    std::vector<unsigned> allowed;
    for (int i = 0; i < CPU_SETSIZE; ++i) {
        if (CPU_ISSET(i, &set)) {
            allowed.push_back(static_cast<unsigned>(i));
        }
    }
    return allowed;
}

} // namespace

ArmCpuTopology GetArmCpuTopology() {
    std::ifstream file("/proc/cpuinfo");
    return ParseArmCpuTopology(file);
}

void ApplyArmPerformanceAffinity(const char* name) {
    cpu_set_t original;
    CPU_ZERO(&original);
    if (sched_getaffinity(0, sizeof(original), &original) != 0) {
        LOG_WARNING(Common, "{} affinity read failed: errno={}", name, errno);
        return;
    }
    const std::vector<unsigned> allowed = AllowedCpuIds(original);
    std::ifstream file("/proc/cpuinfo");
    if (!file) {
        LOG_WARNING(Common, "{} affinity skipped: cannot read /proc/cpuinfo", name);
        return;
    }
    const ArmCpuSelection selection = ParseAllCpuSelection(file);
    const ArmCpuTopology& topology = selection.topology;
    if (selection.performance_cpus.empty()) {
        LOG_INFO(Common, "{} affinity skipped ({}): performance={} efficiency={} unknown={}", name,
                 TopologySkipReason(topology), topology.performance, topology.efficiency,
                 topology.unknown);
        return;
    }

    // Narrow to the system's performance CPUs that this thread is still allowed to use.
    std::vector<unsigned> target_cpus;
    target_cpus.reserve(selection.performance_cpus.size());
    for (const unsigned cpu : selection.performance_cpus) {
        if (cpu < static_cast<unsigned>(CPU_SETSIZE) &&
            CPU_ISSET(static_cast<int>(cpu), &original)) {
            target_cpus.push_back(cpu);
        }
    }
    if (target_cpus.empty()) {
        LOG_INFO(Common,
                 "{} affinity skipped (no allowed performance cpus): performance={} efficiency={} "
                 "unknown={}",
                 name, topology.performance, topology.efficiency, topology.unknown);
        return;
    }
    if (target_cpus.size() == allowed.size()) {
        LOG_INFO(Common,
                 "{} affinity skipped (allowed cpus already performance): performance={} "
                 "efficiency={} unknown={}",
                 name, topology.performance, topology.efficiency, topology.unknown);
        return;
    }

    // Narrow only if this thread's mask is still what was classified.
    cpu_set_t current;
    CPU_ZERO(&current);
    if (sched_getaffinity(0, sizeof(current), &current) != 0) {
        LOG_WARNING(Common, "{} affinity recheck failed: errno={}", name, errno);
        return;
    }
    if (!CPU_EQUAL(&original, &current)) {
        LOG_INFO(Common,
                 "{} affinity skipped (mask changed): performance={} efficiency={} unknown={}",
                 name, topology.performance, topology.efficiency, topology.unknown);
        return;
    }

    cpu_set_t target;
    CPU_ZERO(&target);
    for (const unsigned cpu : target_cpus) {
        CPU_SET(cpu, &target);
    }
    if (sched_setaffinity(0, sizeof(target), &target) != 0) {
        LOG_WARNING(Common, "{} affinity apply failed: errno={}", name, errno);
        return;
    }

    cpu_set_t effective;
    CPU_ZERO(&effective);
    if (sched_getaffinity(0, sizeof(effective), &effective) != 0) {
        LOG_WARNING(Common, "{} affinity readback failed: errno={}", name, errno);
        return;
    }
    if (!CPU_EQUAL(&effective, &target)) {
        LOG_WARNING(Common, "{} affinity readback mismatch: expected={} effective={}", name,
                    target_cpus.size(), CPU_COUNT(&effective));
        return;
    }
    LOG_INFO(Common, "{} affinity applied: performance={} efficiency={} unknown={}", name,
             topology.performance, topology.efficiency, topology.unknown);
}
#else
ArmCpuTopology GetArmCpuTopology() {
    return {};
}

void ApplyArmPerformanceAffinity(const char*) {
}
#endif

} // namespace Common
