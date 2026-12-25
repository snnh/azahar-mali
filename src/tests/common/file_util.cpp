// Copyright 2023-2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "common/file_util.h"
#include "common/string_util.h"
#include "core/file_sys/romfs_reader.h"

TEST_CASE("SplitFilename83 Sanity", "[common]") {
    std::string filename = "long_ass_file_name.cci";
    std::array<char, 9> short_name;
    std::array<char, 4> extension;

    FileUtil::SplitFilename83(filename, short_name, extension);

    filename = Common::ToUpper(filename);
    std::string expected_short_name = filename.substr(0, 6).append("~1");
    std::string expected_extension = filename.substr(filename.find('.') + 1, 3);

    REQUIRE(std::memcmp(short_name.data(), expected_short_name.data(), short_name.size()) == 0);
    REQUIRE(std::memcmp(extension.data(), expected_extension.data(), extension.size()) == 0);
}

TEST_CASE("DirectRomFSReader CacheReady accuracy and concurrent thread-safety", "[common]") {
    const auto unique_id =
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    const auto dir =
        std::filesystem::temp_directory_path() / ("azahar_test_romfs_reader_" + unique_id);
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    const std::string path = (dir / "romfs.bin").string();

    // 9 MiB + 137 bytes (larger than the 8 MiB cache; non-page-aligned tail)
    constexpr std::size_t TOTAL_SIZE = 9 * 1024 * 1024 + 137;
    std::vector<u8> ground_truth(TOTAL_SIZE);
    for (std::size_t i = 0; i < TOTAL_SIZE; ++i) {
        ground_truth[i] = static_cast<u8>((i * 131u + 17u) & 0xFFu);
    }
    {
        FileUtil::IOFile out(path, "wb");
        REQUIRE(out.IsOpen());
        REQUIRE(out.WriteBytes(ground_truth.data(), ground_truth.size()) == ground_truth.size());
    }

    auto io = std::make_unique<FileUtil::IOFile>(path, "rb");
    REQUIRE(io->IsOpen());
    auto reader = std::make_unique<FileSys::DirectRomFSReader>(std::move(io));

    // Zero-length & past-EOF are immediately ready; >8 KiB always bypasses cache.
    REQUIRE(reader->CacheReady(0, 0));
    REQUIRE(reader->CacheReady(TOTAL_SIZE, 64));
    REQUIRE_FALSE(reader->CacheReady(0, 8193));

    // Cold small read reports CacheReady == false, then true after populating the page(s).
    REQUIRE_FALSE(reader->CacheReady(0x1F00, 0x200)); // straddles page 0 and page 1
    std::array<u8, 0x200> span_buf{};
    REQUIRE(reader->ReadFile(0x1F00, 0x200, span_buf.data()) == 0x200);
    REQUIRE(std::memcmp(span_buf.data(), ground_truth.data() + 0x1F00, 0x200) == 0);
    REQUIRE(reader->CacheReady(0x1F00, 0x200));
    REQUIRE(reader->CacheReady(0x0000, 0x2000));
    REQUIRE(reader->CacheReady(0x2000, 0x2000));
    REQUIRE_FALSE(reader->CacheReady(0x4000, 0x10));

    // Tail read past EOF clamps cleanly.
    std::array<u8, 256> tail_buf{};
    REQUIRE(reader->ReadFile(TOTAL_SIZE - 50, 256, tail_buf.data()) == 50);
    REQUIRE(std::memcmp(tail_buf.data(), ground_truth.data() + TOTAL_SIZE - 50, 50) == 0);

    // Multi-threaded stress: mix concurrent CacheReady, small cached reads, straddling reads,
    // and large >8 KiB uncached reads.
    std::atomic<u32> mismatches{0};
    auto worker = [&](u32 seed) {
        std::vector<u8> buf(16384);
        u32 rng = seed;
        for (int iter = 0; iter < 300; ++iter) {
            rng = rng * 1664525u + 1013904223u;
            const std::size_t len =
                (iter % 5 == 0) ? (8193u + (rng % 4096u)) : (1u + (rng % 8192u));
            rng = rng * 1664525u + 1013904223u;
            const std::size_t off = rng % (TOTAL_SIZE - 1);
            const std::size_t expected = std::min(len, TOTAL_SIZE - off);
            (void)reader->CacheReady(off, len);
            const std::size_t got = reader->ReadFile(off, len, buf.data());
            if (got != expected ||
                std::memcmp(buf.data(), ground_truth.data() + off, expected) != 0) {
                mismatches.fetch_add(1, std::memory_order_relaxed);
            }
        }
    };

    std::vector<std::thread> threads;
    for (u32 t = 0; t < 4; ++t) {
        threads.emplace_back(worker, 0x1001u * (t + 1));
    }
    for (auto& t : threads) {
        t.join();
    }
    REQUIRE(mismatches.load() == 0);

    std::filesystem::remove_all(dir);
}

#if defined(__APPLE__)

TEST_CASE("NormalizeNFDToNFC Sanity", "[common]") {
    const std::string decomposed = "i\xCC\x81";
    const std::string composed = "\xC3\xAD";

    REQUIRE(Common::NormalizeNFDToNFC(decomposed) == composed);
}
#endif