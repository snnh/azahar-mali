// Copyright 2026 Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#include <algorithm>
#include <array>
#include <span>
#include <sstream>
#include <string>
#include <vector>
#include <catch2/catch_test_macros.hpp>
#include "common/aarch64/cpu_topology.h"
#include "video_core/renderer_vulkan/vk_worker_budget.h"

namespace {

std::string CpuRecord(unsigned id, const char* part, const char* impl = "0x41") {
    return "processor\t: " + std::to_string(id) + "\nCPU implementer\t: " + impl +
           "\nCPU part\t: " + part + "\n\n";
}

Common::ArmCpuTopology Parse(const std::string& text, std::span<const unsigned> allowed) {
    std::istringstream stream{text};
    return Common::ParseArmCpuTopology(stream, allowed);
}

std::vector<unsigned> Select(const std::string& text, std::span<const unsigned> allowed) {
    std::istringstream stream{text};
    return Common::SelectArmPerformanceCpus(stream, allowed);
}

void CheckBudget(unsigned hw, Common::ArmCpuTopology topo, unsigned pipes, unsigned shaders) {
    const Vulkan::WorkerBudget budget = Vulkan::GetWorkerBudget(hw, topo);
    CHECK(budget.pipelines == pipes);
    CHECK(budget.shaders == shaders);
}

} // namespace

TEST_CASE("ParseArmCpuTopology classifies arm parts and honours the allowed filter",
          "[core][worker_budget]") {
    const std::string text =
        CpuRecord(0, "0xd81") + CpuRecord(1, "0xd82") + CpuRecord(2, "0xd8b") +
        CpuRecord(3, "0xd8c") + CpuRecord(4, "0xd90") + CpuRecord(5, "0xd87") +
        CpuRecord(6, "0xd03") + CpuRecord(7, "0xd05") + CpuRecord(8, "0xd46") +
        CpuRecord(9, "0xd80") + CpuRecord(10, "0xd8a");
    const auto topo = Parse(text, std::array<unsigned, 11>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10});
    REQUIRE(topo.performance == 6);
    REQUIRE(topo.efficiency == 5);
    REQUIRE(topo.unknown == 0);
    // Sparse, unsorted mask: cpus 0 and 4 are big, cpu 10 is little, the rest is ignored.
    const auto sparse = Parse(text, std::array<unsigned, 3>{10, 4, 0});
    REQUIRE(sparse.performance == 2);
    REQUIRE(sparse.efficiency == 1);
    REQUIRE(sparse.unknown == 0);
}

TEST_CASE("C2-Ultra is classified as performance without an affinity subset", "[core][worker_budget]") {
    // MediaTek MT6995: 3x C1-Pro, 3x C2-Pro (same C1-Pro part), 2x C2-Ultra.
    const std::string text =
        CpuRecord(0, "0xd8b") + CpuRecord(1, "0xd8b") + CpuRecord(2, "0xd8b") +
        CpuRecord(3, "0xd8b") + CpuRecord(4, "0xd8b") + CpuRecord(5, "0xd8b") +
        CpuRecord(6, "0xd96") + CpuRecord(7, "0xd96");
    const std::array<unsigned, 8> allowed{0, 1, 2, 3, 4, 5, 6, 7};
    const auto topo = Parse(text, allowed);
    REQUIRE(topo.performance == 8);
    REQUIRE(topo.efficiency == 0);
    REQUIRE(topo.unknown == 0);
    // All cores are big: retain system scheduling, but apply the eight-core worker budget.
    CHECK(Select(text, allowed).empty());
    CheckBudget(8, topo, 2, 4);
}

TEST_CASE("ParseArmCpuTopology without a filter uses all online records", "[core][worker_budget]") {
    // MT6995: 8 online performance CPUs; Android may restrict one thread's affinity mask to 5.
    const std::string text =
        CpuRecord(0, "0xd8b") + CpuRecord(1, "0xd8b") + CpuRecord(2, "0xd8b") +
        CpuRecord(3, "0xd8b") + CpuRecord(4, "0xd8b") + CpuRecord(5, "0xd8b") +
        CpuRecord(6, "0xd96") + CpuRecord(7, "0xd96");
    std::istringstream stream{text};
    const auto topo = Common::ParseArmCpuTopology(stream);
    REQUIRE(topo.performance == 8);
    REQUIRE(topo.efficiency == 0);
    REQUIRE(topo.unknown == 0);
    CheckBudget(8, topo, 2, 4);

    // A restricted thread mask must not shrink the system topology used by the worker budget.
    const auto restricted = Parse(text, std::array<unsigned, 5>{0, 1, 2, 3, 4});
    REQUIRE(restricted.performance == 5);
    REQUIRE(restricted.efficiency == 0);
    REQUIRE(restricted.unknown == 0);
    CheckBudget(8, restricted, 2, 2);
}

TEST_CASE("ParseArmCpuTopology without a filter handles malformed and duplicate records",
          "[core][worker_budget]") {
    const std::string text =
        CpuRecord(0, "0xd81") + CpuRecord(0, "0xd81") + CpuRecord(1, "0xd81 trailing") +
        CpuRecord(2, "0xd03") + "processor\t: nope\nCPU part\t: 0xd05\n\n";
    std::istringstream stream{text};
    const auto topo = Common::ParseArmCpuTopology(stream);
    REQUIRE(topo.performance == 0);
    REQUIRE(topo.efficiency == 1);
    REQUIRE(topo.unknown == 2);
}

TEST_CASE("ParseArmCpuTopology reports unusable cpus as unknown", "[core][worker_budget]") {
    const std::array<unsigned, 2> allowed{0, 4}; // cpu 4 has no record at all
    const auto missing = Parse(CpuRecord(0, "0xd81"), allowed);
    REQUIRE((missing.performance == 1 && missing.unknown == 1));
    const auto foreign = Parse(CpuRecord(0, "0xd05", "0x4e") + CpuRecord(4, "0xd81"), allowed);
    REQUIRE((foreign.performance == 1 && foreign.efficiency == 0 && foreign.unknown == 1));
    const auto dup = Parse(CpuRecord(0, "0xd81") + CpuRecord(0, "0xd81") + CpuRecord(2, "0xd05"),
                           std::array<unsigned, 2>{0, 2});
    REQUIRE((dup.performance == 0 && dup.efficiency == 1 && dup.unknown == 1));
}

TEST_CASE("ParseArmCpuTopology ignores malformed and trailing input", "[core][worker_budget]") {
    const std::string text = CpuRecord(0, "0xd81") + "junk without a colon\nprocessor\t: nope\n" +
                             "CPU part\t: 0xd05\n\n" + CpuRecord(2, "0xd80") + "\n\n   \n";
    const auto topo = Parse(text, std::array<unsigned, 2>{0, 2});
    REQUIRE((topo.performance == 1 && topo.efficiency == 1 && topo.unknown == 0));
}

TEST_CASE("ParseArmCpuTopology rejects conflicting or malformed part fields",
          "[core][worker_budget]") {
    const std::array<unsigned, 1> one{0};
    const std::string conflict =
        "processor\t: 0\nCPU implementer\t: 0x41\nCPU part\t: 0xd81\nCPU part\t: 0xd05\n\n";
    const auto clash = Parse(conflict, one);
    REQUIRE((clash.performance == 0 && clash.efficiency == 0 && clash.unknown == 1));
    const auto garbage = Parse(CpuRecord(0, "0xd81 trailing"), one);
    REQUIRE((garbage.performance == 0 && garbage.efficiency == 0 && garbage.unknown == 1));
}

TEST_CASE("ParseArmCpuTopology splits records on blank lines and on processor lines",
          "[core][worker_budget]") {
    const std::array<unsigned, 2> pair{0, 1};
    const std::string orphan = "processor\t: 0\nCPU implementer\t: 0x41\n\nCPU part\t: 0xd81\n\n";
    const auto split = Parse(orphan + CpuRecord(1, "0xd05"), pair);
    REQUIRE((split.performance == 0 && split.efficiency == 1 && split.unknown == 1));
    const std::string adjacent =
        "processor\t: 0\nCPU implementer\t: 0x41\nCPU part\t: 0xd81\n"
        "processor\t: 1\nCPU implementer\t: 0x41\nCPU part\t: 0xd05\n";
    const auto packed = Parse(adjacent, pair);
    REQUIRE((packed.performance == 1 && packed.efficiency == 1 && packed.unknown == 0));
}

TEST_CASE("ParseArmCpuTopology survives unreadable streams and empty masks",
          "[core][worker_budget]") {
    std::istringstream broken{CpuRecord(0, "0xd81")};
    broken.setstate(std::ios::failbit);
    const auto unreadable = Common::ParseArmCpuTopology(broken, std::array<unsigned, 1>{0});
    REQUIRE((unreadable.performance == 0 && unreadable.efficiency == 0 && unreadable.unknown == 1));
    const auto none = Parse(CpuRecord(0, "0xd81"), std::span<const unsigned>{});
    REQUIRE((none.performance == 0 && none.efficiency == 0 && none.unknown == 0));
}

TEST_CASE("SelectArmPerformanceCpus keeps eligible performance cpus in allowed order",
          "[core][worker_budget]") {
    const std::string text =
        CpuRecord(0, "0xd81") + CpuRecord(1, "0xd82") + CpuRecord(2, "0xd8b") +
        CpuRecord(3, "0xd8c") + CpuRecord(4, "0xd90") + CpuRecord(5, "0xd87") +
        CpuRecord(6, "0xd03") + CpuRecord(7, "0xd05") + CpuRecord(11, "0xd4d");
    // Duplicate allowed IDs do not inflate the count; the six-core threshold is not a cap.
    CHECK(Select(text, std::array<unsigned, 10>{7, 0, 6, 1, 5, 4, 3, 2, 7, 0}) ==
          std::vector<unsigned>{0, 1, 5, 4, 3, 2});
    CHECK(Select(text, std::array<unsigned, 8>{7, 0, 1, 11, 2, 3, 4, 5}) ==
          std::vector<unsigned>{0, 1, 11, 2, 3, 4, 5});
}

TEST_CASE("SelectArmPerformanceCpus needs six allowed performance CPUs and an efficiency core",
          "[core][worker_budget]") {
    const std::string text =
        CpuRecord(0, "0xd81") + CpuRecord(1, "0xd82") + CpuRecord(2, "0xd8b") +
        CpuRecord(3, "0xd8c") + CpuRecord(4, "0xd90") + CpuRecord(5, "0xd87") +
        CpuRecord(6, "0xd03");
    CHECK(Select(text, std::array<unsigned, 7>{0, 1, 2, 3, 4, 4, 6}).empty());
    CHECK(Select(text, std::array<unsigned, 6>{0, 1, 2, 3, 4, 5}).empty());
}

TEST_CASE("SelectArmPerformanceCpus skips ambiguous masks even with six known performance CPUs",
          "[core][worker_budget]") {
    const std::array<unsigned, 8> allowed{0, 1, 2, 3, 4, 5, 6, 7};
    const std::string text =
        CpuRecord(0, "0xd81") + CpuRecord(1, "0xd82") + CpuRecord(2, "0xd8b") +
        CpuRecord(3, "0xd8c") + CpuRecord(4, "0xd90") + CpuRecord(5, "0xd87") +
        CpuRecord(6, "0xd03");
    CHECK(Select(text, allowed).empty());
    CHECK(Select(text + CpuRecord(7, "0xd87") + CpuRecord(7, "0xd87"), allowed).empty());
    CHECK(Select(text + CpuRecord(7, "0xd87 trailing"), allowed).empty());
    CHECK(Select(text + CpuRecord(7, "0xd05") + CpuRecord(9, "invalid"), allowed) ==
          std::vector<unsigned>{0, 1, 2, 3, 4, 5});
}

TEST_CASE("SelectArmPerformanceCpus returns empty on unreadable streams or unusable masks",
          "[core][worker_budget]") {
    const std::string text = CpuRecord(0, "0xd03");
    std::istringstream broken{text};
    broken.setstate(std::ios::failbit);
    CHECK(Common::SelectArmPerformanceCpus(broken, std::array<unsigned, 1>{0}).empty());
    CHECK(Select(text, std::span<const unsigned>{}).empty());
    CHECK(Select(text, std::array<unsigned, 1>{0}).empty());
}

TEST_CASE("GetWorkerBudget follows the arm worker policy", "[core][worker_budget]") {
    CheckBudget(8, {}, 4, 4);
    CheckBudget(8, {4, 4, 0}, 4, 4);
    CheckBudget(8, {7, 0, 1}, 4, 4);
    CheckBudget(8, {8, 0, 0}, 2, 4);
    CheckBudget(8, {6, 2, 0}, 2, 2);
    CheckBudget(7, {7, 0, 0}, 2, 3);
    CheckBudget(8, {2, 2, 0}, 2, 2);
    CheckBudget(0, {}, 1, 1);
}

TEST_CASE("GetWorkerBudget never returns an empty or oversized pool", "[core][worker_budget]") {
    const Common::ArmCpuTopology topologies[] = {{}, {4, 4, 0}, {8, 0, 0}, {6, 2, 0}, {7, 0, 1}};
    for (unsigned hw = 0; hw <= 16; ++hw) {
        const unsigned cap = std::clamp(hw / 2, 1U, 4U);
        for (const auto& topo : topologies) {
            const auto budget = Vulkan::GetWorkerBudget(hw, topo);
            CHECK(std::min(budget.pipelines, budget.shaders) >= 1);
            CHECK(std::max(budget.pipelines, budget.shaders) <= cap);
        }
    }
}
