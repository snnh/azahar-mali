// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#pragma once

#include <cstddef>
#include <vector>
#include "common/common_types.h"

namespace Common {

/**
 * Shared host memory that can be mapped at several places in the host address space.
 * Used to build a per-process 4 GiB host view of emulated memory for Dynarmic fastmem.
 * Starts and ends on a 4 KiB host page boundary; IsValid() is false where unsupported.
 */
class SharedBacking {
public:
    explicit SharedBacking(std::size_t size);
    ~SharedBacking();

    SharedBacking(const SharedBacking&) = delete;
    SharedBacking& operator=(const SharedBacking&) = delete;

    [[nodiscard]] bool IsValid() const {
        return base != nullptr;
    }

    [[nodiscard]] u8* Data() const {
        return base;
    }

    [[nodiscard]] std::size_t Size() const {
        return size;
    }

    [[nodiscard]] bool Contains(const u8* pointer) const {
        return base != nullptr && pointer >= base && pointer < base + size;
    }

private:
    friend class AddressSpaceView;

    u8* base = nullptr;
    std::size_t size = 0;
};

/**
 * A reserved stretch of host address space, initially PROT_NONE, into which pages of a
 * SharedBacking can be mapped page by page. Emulated addresses then become offsets into this
 * view so Dynarmic's ARM64 fastmem path can access emulated memory through the host MMU.
 *
 * Per-page state is tracked so repeated rasterizer cache mark/unmark cycles do not rebuild
 * mappings: pages that become inaccessible keep their backing mapping with PROT_NONE and only
 * an mprotect is needed when the same backing page becomes accessible again.
 */
class AddressSpaceView {
public:
    AddressSpaceView(const SharedBacking& backing, std::size_t size, std::size_t guard = 0,
                     std::size_t alignment = 4096);
    ~AddressSpaceView();

    AddressSpaceView(const AddressSpaceView&) = delete;
    AddressSpaceView& operator=(const AddressSpaceView&) = delete;

    [[nodiscard]] bool IsValid() const {
        return base != nullptr;
    }

    [[nodiscard]] u8* Base() const {
        return base;
    }

    /// Show [offset, offset + length) of the view as [backing_offset, ...) of the backing.
    bool Map(std::size_t offset, std::size_t backing_offset, std::size_t length,
             bool writable = true);

    /// Leave [offset, offset + length) of the view inaccessible again. If a page was mapped,
    /// its backing mapping is kept with PROT_NONE so a later map of the same page only needs
    /// an mprotect.
    void Unmap(std::size_t offset, std::size_t length);

    /// Make the whole view inaccessible and forget all cached page mappings.
    void Reset();

private:
    const SharedBacking& backing;
    u8* base = nullptr;
    std::size_t size = 0;
    u8* reserved = nullptr;
    std::size_t reserved_size = 0;
    /// Per 4 KiB page: (backing_page << 2) | state; state 0 = no backing mapping,
    /// 1 = mapped read/write, 2 = mapped PROT_NONE, 3 = mapped read-only.
    std::vector<u32> page_state;
};

} // namespace Common
