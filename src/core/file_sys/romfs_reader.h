// Copyright 2018-2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <array>
#include <atomic>
#include <mutex>
#include <shared_mutex>
#include <boost/serialization/array.hpp>
#include <boost/serialization/base_object.hpp>
#include <boost/serialization/export.hpp>
#include "common/alignment.h"
#include "common/common_types.h"
#include "common/file_util.h"
#include "common/static_lru_cache.h"
#include "core/file_sys/artic_cache.h"
#include "network/artic_base/artic_base_client.h"

namespace Loader {
enum class ResultStatus;
}

namespace FileSys {

/**
 * Interface for reading RomFS data.
 */
class RomFSReader {
public:
    virtual ~RomFSReader() = default;

    virtual std::size_t GetSize() const = 0;
    virtual std::size_t ReadFile(std::size_t offset, std::size_t length, u8* buffer) = 0;
    virtual bool AllowsCachedReads() const = 0;
    virtual bool CacheReady(std::size_t file_offset, std::size_t length) = 0;

private:
    template <class Archive>
    void serialize(Archive& ar, const unsigned int file_version) {}
    friend class boost::serialization::access;
};

/**
 * A RomFS reader that directly reads the RomFS file.
 */
class DirectRomFSReader : public RomFSReader {
public:
    DirectRomFSReader(std::unique_ptr<FileUtil::IOFileBase>&& file)
        : file(std::move(file)), cached_file_size(this->file->GetSize()) {}

    ~DirectRomFSReader() override = default;

    std::size_t GetSize() const override {
        std::size_t size = cached_file_size.load(std::memory_order_acquire);
        if (size != 0) {
            return size;
        }
        std::scoped_lock lock(size_mutex);
        size = cached_file_size.load(std::memory_order_relaxed);
        if (size == 0) {
            size = file->GetSize();
            cached_file_size.store(size, std::memory_order_release);
        }
        return size;
    }

    std::size_t ReadFile(std::size_t offset, std::size_t length, u8* buffer) override;

    bool AllowsCachedReads() const override;

    bool CacheReady(std::size_t file_offset, std::size_t length) override;

private:
    std::unique_ptr<FileUtil::IOFileBase> file;

    // Total cache capacity: 8MB (1024 x 8KB pages), allocated lazily per populated page so
    // each reader does not reserve 8MB up front.
    static constexpr std::size_t cache_line_size = (1 << 13); // 8KB
    static constexpr std::size_t cache_line_count = 1024;

    struct CachePage {
        std::array<u8, cache_line_size> data;
        std::size_t valid_size = 0;
    };

    using CacheEntry = std::unique_ptr<CachePage>;
    Common::StaticLRUCache<std::size_t, CacheEntry, cache_line_count> cache;
    // Protects only the in-memory LRU cache (never held across disk I/O so slow misses and big
    // reads never block CacheReady() or cache hits).
    mutable std::shared_mutex cache_mutex;
    // Serializes underlying IOFileBase::ReadAtBytes for stateful wrappers (CryptoIOFile/Z3DS).
    std::mutex io_mutex;
    // IOFile::GetSize seek/tell is not thread-safe; RomFS files are immutable, so cache the size.
    mutable std::mutex size_mutex;
    mutable std::atomic<std::size_t> cached_file_size{0};

    DirectRomFSReader() = default;

    static std::size_t OffsetToPage(std::size_t offset) {
        return Common::AlignDown<std::size_t>(offset, cache_line_size);
    }

    struct SmallSegments {
        std::array<std::pair<std::size_t, std::size_t>, 2> items{};
        std::size_t count = 0;
    };

    static SmallSegments BreakupSmallRead(std::size_t offset, std::size_t length);

    template <class Archive>
    void serialize(Archive& ar, const unsigned int) {
        ar& boost::serialization::base_object<RomFSReader>(*this);
        ar & file;
    }
    friend class boost::serialization::access;
};

/**
 * A RomFS reader that reads from an artic base server.
 */
class ArticRomFSReader : public RomFSReader {
public:
    ArticRomFSReader() = default;
    ArticRomFSReader(std::shared_ptr<Network::ArticBase::Client>& cli, bool is_update_romfs);

    ~ArticRomFSReader() override;

    std::size_t GetSize() const override {
        return data_size;
    }

    std::size_t ReadFile(std::size_t offset, std::size_t length, u8* buffer) override;

    bool AllowsCachedReads() const override;

    bool CacheReady(std::size_t file_offset, std::size_t length) override;

    Loader::ResultStatus OpenStatus() {
        return load_status;
    }

    void ClearCache() {
        cache.Clear();
    }

    void CloseFile();

private:
    std::shared_ptr<Network::ArticBase::Client> client;
    size_t data_size = 0;
    s32 romfs_handle = -1;
    Loader::ResultStatus load_status;

    ArticCache cache;

    template <class Archive>
    void serialize(Archive& ar, const unsigned int) {
        ar& boost::serialization::base_object<RomFSReader>(*this);
        ar & data_size;
    }
    friend class boost::serialization::access;
};

} // namespace FileSys

BOOST_CLASS_EXPORT_KEY(FileSys::DirectRomFSReader)
BOOST_CLASS_EXPORT_KEY(FileSys::ArticRomFSReader)
