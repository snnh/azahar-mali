// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#include <thread>
#include <catch2/catch_test_macros.hpp>
#include "video_core/renderer_vulkan/vk_fragment_cache_stats.h"

TEST_CASE("Missing FS references count pipelines separately from shaders", "[video_core][vulkan]") {
    Vulkan::FragmentCacheStats stats;
    stats.RecordMissing(0x1234);
    stats.RecordMissing(0x1234);
    stats.RecordMissing(0x5678);
    CHECK(stats.skipped_pipelines == 3);
    CHECK(stats.missing_ids.size() == 2);
    CHECK(stats.compiled_missing.load() == 0);

    stats.RecordCompile(0x1234);
    stats.RecordCompile(0x9999);
    CHECK(stats.compiled.load() == 2);
    CHECK(stats.compiled_missing.load() == 1);
    CHECK(stats.missing_ids.size() == 2);
}

TEST_CASE("Concurrent FS workers count only modules missing at load", "[video_core][vulkan]") {
    Vulkan::FragmentCacheStats stats;
    for (u64 id = 0; id < 512; id += 2) {
        stats.RecordMissing(id);
    }
    const auto compile = [&stats](u64 start) {
        for (u64 id = start; id < start + 256; ++id) {
            stats.RecordCompile(id);
        }
    };
    std::thread worker{compile, 0};
    compile(256);
    worker.join();
    CHECK(stats.compiled.load() == 512);
    CHECK(stats.compiled_missing.load() == 256);
}
