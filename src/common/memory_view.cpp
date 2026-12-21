// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#include "common/memory_view.h"

#include <algorithm>
#include <cstring>

#if defined(__linux__) || defined(__ANDROID__)
#include <sys/mman.h>
#include <unistd.h>
#define CITRA_HAS_MEMORY_VIEWS 1
#endif

namespace Common {

#ifdef CITRA_HAS_MEMORY_VIEWS

namespace {

constexpr long EMULATED_PAGE_SIZE = 4096;
constexpr u32 PAGE_STATE_MASK = 3;
constexpr u32 PAGE_STATE_NONE = 0;
constexpr u32 PAGE_STATE_RW = 1;
constexpr u32 PAGE_STATE_PROTECTED = 2;
constexpr u32 PAGE_STATE_READ_ONLY = 3;

u32 EncodePage(u32 backing_page, u32 state) {
    return (backing_page << 2) | state;
}

} // Anonymous namespace

SharedBacking::SharedBacking(std::size_t size_) {
    if (sysconf(_SC_PAGESIZE) != EMULATED_PAGE_SIZE || size_ == 0 ||
        size_ % EMULATED_PAGE_SIZE != 0) {
        return;
    }
    // Shared so the same physical pages can be mapped into a process's host view.
    void* const memory =
        mmap(nullptr, size_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    if (memory == MAP_FAILED) {
        return;
    }
    base = static_cast<u8*>(memory);
    size = size_;
}

SharedBacking::~SharedBacking() {
    if (base != nullptr) {
        munmap(base, size);
    }
}

AddressSpaceView::AddressSpaceView(const SharedBacking& backing_, std::size_t size_,
                                   std::size_t guard, std::size_t alignment)
    : backing{backing_} {
    if (!backing.IsValid() || size_ == 0 || size_ % EMULATED_PAGE_SIZE != 0 ||
        guard % EMULATED_PAGE_SIZE != 0 || alignment % EMULATED_PAGE_SIZE != 0) {
        return;
    }
    const std::size_t wanted = size_ + 2 * guard;
    const std::size_t asked_for = wanted + (alignment - EMULATED_PAGE_SIZE);
    void* const memory =
        mmap(nullptr, asked_for, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (memory == MAP_FAILED) {
        return;
    }
    u8* const start = static_cast<u8*>(memory);
    const std::uintptr_t aligned =
        (reinterpret_cast<std::uintptr_t>(start) + guard + alignment - 1) & ~(alignment - 1);
    base = reinterpret_cast<u8*>(aligned);
    size = size_;
    reserved = base - guard;
    reserved_size = wanted;
    if (reserved != start) {
        munmap(start, static_cast<std::size_t>(reserved - start));
    }
    if (reserved + wanted != start + asked_for) {
        munmap(reserved + wanted,
               static_cast<std::size_t>(start + asked_for - reserved - wanted));
    }
    page_state.assign(size / EMULATED_PAGE_SIZE, PAGE_STATE_NONE);
}

AddressSpaceView::~AddressSpaceView() {
    if (base != nullptr) {
        munmap(reserved, reserved_size);
    }
}

bool AddressSpaceView::Map(std::size_t offset, std::size_t backing_offset, std::size_t length,
                           bool writable) {
    if (base == nullptr || length == 0 || offset > size || length > size - offset ||
        backing_offset > backing.size || length > backing.size - backing_offset ||
        offset % EMULATED_PAGE_SIZE != 0 || backing_offset % EMULATED_PAGE_SIZE != 0 ||
        length % EMULATED_PAGE_SIZE != 0) {
        return false;
    }

    const u32 first_page = static_cast<u32>(offset / EMULATED_PAGE_SIZE);
    const u32 page_count = static_cast<u32>(length / EMULATED_PAGE_SIZE);
    const u32 backing_first = static_cast<u32>(backing_offset / EMULATED_PAGE_SIZE);
    const u32 desired_state = writable ? PAGE_STATE_RW : PAGE_STATE_READ_ONLY;
    const int prot = writable ? (PROT_READ | PROT_WRITE) : PROT_READ;

    u32 i = 0;
    while (i < page_count) {
        const u32 encoded = page_state[first_page + i];
        const u32 state = encoded & PAGE_STATE_MASK;
        const u32 current_backing = encoded >> 2;

        if (state != PAGE_STATE_NONE && current_backing == backing_first + i) {
            // The right backing page is already mapped here. Group contiguous pages that do
            // not need remapping and just change protection if necessary.
            u32 end = i + 1;
            while (end < page_count) {
                const u32 next = page_state[first_page + end];
                if ((next & PAGE_STATE_MASK) == PAGE_STATE_NONE ||
                    (next >> 2) != backing_first + end) {
                    break;
                }
                end++;
            }
            bool needs_protect = false;
            for (u32 k = i; k < end; k++) {
                if ((page_state[first_page + k] & PAGE_STATE_MASK) != desired_state) {
                    needs_protect = true;
                    break;
                }
            }
            if (needs_protect) {
                const std::size_t run_offset =
                    offset + static_cast<std::size_t>(i) * EMULATED_PAGE_SIZE;
                const std::size_t run_length =
                    static_cast<std::size_t>(end - i) * EMULATED_PAGE_SIZE;
                if (mprotect(base + run_offset, run_length, prot) != 0) {
                    return false;
                }
                for (u32 k = i; k < end; k++) {
                    page_state[first_page + k] =
                        EncodePage(backing_first + k, desired_state);
                }
            }
            i = end;
            continue;
        }

        // Pages whose backing is not currently mapped here (or differs) need an alias.
        u32 end = i + 1;
        while (end < page_count) {
            const u32 next = page_state[first_page + end];
            if ((next & PAGE_STATE_MASK) != PAGE_STATE_NONE &&
                (next >> 2) == backing_first + end) {
                break;
            }
            end++;
        }
        const std::size_t run_offset = offset + static_cast<std::size_t>(i) * EMULATED_PAGE_SIZE;
        const std::size_t run_length =
            static_cast<std::size_t>(end - i) * EMULATED_PAGE_SIZE;
        const std::size_t source_offset =
            backing_offset + static_cast<std::size_t>(i) * EMULATED_PAGE_SIZE;
        // old_size=0 duplicates the backing mapping at a new address instead of moving it.
        void* const memory =
            mremap(backing.base + source_offset, 0, run_length, MREMAP_MAYMOVE | MREMAP_FIXED,
                   base + run_offset);
        if (memory == MAP_FAILED) {
            mmap(base + run_offset, run_length, PROT_NONE,
                 MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED, -1, 0);
            for (u32 k = i; k < end; k++) {
                page_state[first_page + k] = PAGE_STATE_NONE;
            }
            return false;
        }
        if (!writable && mprotect(base + run_offset, run_length, PROT_READ) != 0) {
            mmap(base + run_offset, run_length, PROT_NONE,
                 MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED, -1, 0);
            for (u32 k = i; k < end; k++) {
                page_state[first_page + k] = PAGE_STATE_NONE;
            }
            return false;
        }
        for (u32 k = i; k < end; k++) {
            page_state[first_page + k] = EncodePage(backing_first + k, desired_state);
        }
        i = end;
    }
    return true;
}

void AddressSpaceView::Unmap(std::size_t offset, std::size_t length) {
    if (base == nullptr || length == 0 || offset > size || length > size - offset ||
        offset % EMULATED_PAGE_SIZE != 0 || length % EMULATED_PAGE_SIZE != 0) {
        return;
    }
    const u32 first_page = static_cast<u32>(offset / EMULATED_PAGE_SIZE);
    const u32 page_count = static_cast<u32>(length / EMULATED_PAGE_SIZE);
    u32 i = 0;
    while (i < page_count) {
        const u32 state = page_state[first_page + i] & PAGE_STATE_MASK;
        if (state != PAGE_STATE_RW && state != PAGE_STATE_READ_ONLY) {
            i++;
            continue;
        }
        u32 end = i + 1;
        while (end < page_count) {
            const u32 next_state = page_state[first_page + end] & PAGE_STATE_MASK;
            if (next_state != PAGE_STATE_RW && next_state != PAGE_STATE_READ_ONLY) {
                break;
            }
            end++;
        }
        const std::size_t run_offset = offset + static_cast<std::size_t>(i) * EMULATED_PAGE_SIZE;
        const std::size_t run_length =
            static_cast<std::size_t>(end - i) * EMULATED_PAGE_SIZE;
        if (mprotect(base + run_offset, run_length, PROT_NONE) != 0) {
            mmap(base + run_offset, run_length, PROT_NONE,
                 MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED, -1, 0);
            for (u32 k = i; k < end; k++) {
                page_state[first_page + k] = PAGE_STATE_NONE;
            }
        } else {
            for (u32 k = i; k < end; k++) {
                page_state[first_page + k] =
                    (page_state[first_page + k] & ~PAGE_STATE_MASK) | PAGE_STATE_PROTECTED;
            }
        }
        i = end;
    }
}

void AddressSpaceView::Reset() {
    if (base == nullptr) {
        return;
    }
    mmap(base, size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED, -1, 0);
    std::fill(page_state.begin(), page_state.end(), PAGE_STATE_NONE);
}

#else // No memory views on this host

SharedBacking::SharedBacking(std::size_t) {}
SharedBacking::~SharedBacking() = default;

AddressSpaceView::AddressSpaceView(const SharedBacking& backing_, std::size_t, std::size_t,
                                   std::size_t)
    : backing{backing_} {}
AddressSpaceView::~AddressSpaceView() = default;

bool AddressSpaceView::Map(std::size_t, std::size_t, std::size_t, bool) {
    return false;
}

void AddressSpaceView::Unmap(std::size_t, std::size_t) {}

void AddressSpaceView::Reset() {}

#endif

} // namespace Common
