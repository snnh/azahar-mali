// Copyright 2014-2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#include <array>
#include <csignal>
#include <cstring>
#include <boost/serialization/array.hpp>
#include <boost/serialization/binary_object.hpp>
#include "audio_core/dsp_interface.h"
#include "common/archives.h"
#include "common/assert.h"
#include "common/atomic_ops.h"
#include "common/common_types.h"
#include "common/logging/log.h"
#include "common/optional_helper.h"
#include "common/settings.h"
#include "common/swap.h"
#include "core/arm/arm_interface.h"
#include "core/arm/exception_handler.h"
#include "core/core.h"
#ifdef ENABLE_GDBSTUB
#include "core/gdbstub/gdbstub.h"
#endif
#include "core/global.h"
#include "core/hle/kernel/process.h"
#include "core/hle/service/plgldr/plgldr.h"
#include "core/memory.h"
#include "video_core/gpu.h"
#include "video_core/renderer_base.h"
#ifdef CITRA_FASTMEM
#include <algorithm>
#include <memory>
#include <mutex>
#include "common/memory_view.h"
#endif

SERIALIZE_EXPORT_IMPL(Memory::MemorySystem::BackingMemImpl<Memory::Region::FCRAM>)
SERIALIZE_EXPORT_IMPL(Memory::MemorySystem::BackingMemImpl<Memory::Region::VRAM>)
SERIALIZE_EXPORT_IMPL(Memory::MemorySystem::BackingMemImpl<Memory::Region::DSP>)
SERIALIZE_EXPORT_IMPL(Memory::MemorySystem::BackingMemImpl<Memory::Region::N3DS>)

#ifndef SIGTRAP
constexpr u32 SIGTRAP = 5;
#endif

#ifndef SIGSEGV
constexpr u32 SIGSEGV = 11;
#endif

namespace Memory {

#ifdef CITRA_FASTMEM
namespace {

constexpr std::size_t BACKING_FCRAM = 0;
constexpr std::size_t BACKING_VRAM = BACKING_FCRAM + FCRAM_N3DS_SIZE;
constexpr std::size_t BACKING_N3DS = BACKING_VRAM + VRAM_SIZE;
constexpr std::size_t BACKING_DSP = BACKING_N3DS + N3DS_EXTRA_RAM_SIZE;
constexpr std::size_t BACKING_SIZE = BACKING_DSP + DSP_RAM_SIZE;
constexpr std::size_t HOST_VIEW_SIZE = std::size_t{1} << 32;
constexpr std::size_t HOST_VIEW_GUARD = 16 * 1024 * 1024;

Common::SharedBacking* host_backing = nullptr;

std::unique_ptr<Common::SharedBacking> MakeHostBacking() {
    auto backing = std::make_unique<Common::SharedBacking>(BACKING_SIZE);
    if (!backing->IsValid()) {
        LOG_WARNING(HW_Memory, "Fastmem: 4 KiB shared memory unavailable; using page tables");
        return nullptr;
    }
    LOG_INFO(HW_Memory, "Fastmem: shared emulated memory backing ready ({} bytes)", BACKING_SIZE);
    return backing;
}

} // Anonymous namespace
#endif

class RamBlock {
public:
    explicit RamBlock(std::size_t size) : own(std::make_unique<u8[]>(size)), pointer(own.get()) {}
#ifdef CITRA_FASTMEM
    RamBlock(Common::SharedBacking* backing, std::size_t offset, std::size_t size) {
        if (backing && backing->IsValid()) {
            pointer = backing->Data() + offset;
        } else {
            own = std::make_unique<u8[]>(size);
            pointer = own.get();
        }
    }
#endif
    [[nodiscard]] u8* get() const {
        return pointer;
    }

private:
    std::unique_ptr<u8[]> own;
    u8* pointer = nullptr;
};

PageTable::PageTable() {
    pointers.raw.fill(nullptr);
    pointers.refs.fill(MemoryRef());
    attributes.fill(PageType::Unmapped);
}
PageTable::~PageTable() = default;

#ifdef CITRA_FASTMEM
PageTable::Pointers::Pointers() {
    if (!host_backing) {
        return;
    }
    auto view = std::make_unique<Common::AddressSpaceView>(*host_backing, HOST_VIEW_SIZE,
                                                           HOST_VIEW_GUARD);
    if (!view->IsValid()) {
        LOG_WARNING(HW_Memory, "Fastmem: could not reserve 4 GiB host view; using page tables");
        return;
    }
    host_view = std::move(view);
    host_view_backing = host_backing;
}

u8* PageTable::Pointers::HostView() const {
    return host_view ? host_view->Base() : nullptr;
}

void PageTable::Pointers::BeginChanges() {
    changes_depth++;
}

void PageTable::Pointers::EndChanges() {
    if (changes_depth == 0 || --changes_depth != 0 || changed.empty()) {
        return;
    }
    std::sort(changed.begin(), changed.end());
    changed.erase(std::unique(changed.begin(), changed.end()), changed.end());
    std::size_t run_start = 0;
    for (std::size_t i = 1; i <= changed.size(); i++) {
        if (i == changed.size() || changed[i] != changed[i - 1] + 1) {
            ApplyToView(changed[run_start], i - run_start);
            run_start = i;
        }
    }
    changed.clear();
}

void PageTable::Pointers::NoteChange(std::size_t idx) {
    if (changes_depth != 0) {
        changed.push_back(static_cast<u32>(idx));
    } else {
        ApplyToView(idx, 1);
    }
}

void PageTable::Pointers::ResetView() {
    changed.clear();
    if (host_view) {
        host_view->Reset();
    }
}

void PageTable::Pointers::ApplyToView(std::size_t first, std::size_t count, bool skip_unmap) {
    if (!host_view) {
        return;
    }
    WalkRuns(
        first, count,
        [this](std::size_t offset, std::size_t backing_offset, std::size_t length, bool writable) {
            host_view->Map(offset, backing_offset, length, writable);
        },
        [this, skip_unmap](std::size_t offset, std::size_t length) {
            if (!skip_unmap) {
                host_view->Unmap(offset, length);
            }
        });
}

template <typename MapFn, typename UnmapFn>
void PageTable::Pointers::WalkRuns(std::size_t first, std::size_t count, MapFn&& map,
                                   UnmapFn&& unmap) const {
    const auto shown = [&](std::size_t idx) -> std::optional<std::size_t> {
        const u8* raw_pointer = raw[idx];
        if (!raw_pointer || !host_view_backing) {
            return std::nullopt;
        }
        const u8* pointer = raw_pointer + (static_cast<std::uintptr_t>(idx) << CITRA_PAGE_BITS);
        if (!host_view_backing->Contains(pointer)) {
            return std::nullopt;
        }
        const std::size_t offset = static_cast<std::size_t>(pointer - host_view_backing->Data());
        if (offset % CITRA_PAGE_SIZE != 0) {
            return std::nullopt;
        }
        return offset;
    };
    const std::size_t end = first + count;
    std::size_t idx = first;
    while (idx < end) {
        const auto start = shown(idx);
        std::size_t pages = 1;
        if (start) {
            while (idx + pages < end) {
                const auto next = shown(idx + pages);
                if (!next || *next != *start + pages * CITRA_PAGE_SIZE) {
                    break;
                }
                pages++;
            }
            map(idx * CITRA_PAGE_SIZE, *start, pages * CITRA_PAGE_SIZE, true);
        } else {
            while (idx + pages < end && !shown(idx + pages)) {
                pages++;
            }
            unmap(idx * CITRA_PAGE_SIZE, pages * CITRA_PAGE_SIZE);
        }
        idx += pages;
    }
}
#else
PageTable::Pointers::Pointers() = default;
#endif
PageTable::Pointers::~Pointers() = default;

void PageTable::Clear() {
    pointers.raw.fill(nullptr);
    pointers.refs.fill(MemoryRef());
    attributes.fill(PageType::Unmapped);
#ifdef CITRA_FASTMEM
    pointers.ResetView();
#endif
}

class RasterizerCacheMarker {
public:
    void Mark(VAddr addr, bool cached) {
        bool* p = At(addr);
        if (p)
            *p = cached;
    }

    bool IsCached(VAddr addr) {
        bool* p = At(addr);
        if (p)
            return *p;
        return false;
    }

private:
    bool* At(VAddr addr) {
        if (addr >= VRAM_VADDR && addr < VRAM_VADDR_END) {
            return &vram[(addr - VRAM_VADDR) / CITRA_PAGE_SIZE];
        }
        if (addr >= LINEAR_HEAP_VADDR && addr < LINEAR_HEAP_VADDR_END) {
            return &linear_heap[(addr - LINEAR_HEAP_VADDR) / CITRA_PAGE_SIZE];
        }
        if (addr >= NEW_LINEAR_HEAP_VADDR && addr < NEW_LINEAR_HEAP_VADDR_END) {
            return &new_linear_heap[(addr - NEW_LINEAR_HEAP_VADDR) / CITRA_PAGE_SIZE];
        }
        if (addr >= PLUGIN_3GX_FB_VADDR && addr < PLUGIN_3GX_FB_VADDR_END) {
            return &plugin_fb[(addr - PLUGIN_3GX_FB_VADDR) / CITRA_PAGE_SIZE];
        }
        return nullptr;
    }

    std::array<bool, VRAM_SIZE / CITRA_PAGE_SIZE> vram{};
    std::array<bool, LINEAR_HEAP_SIZE / CITRA_PAGE_SIZE> linear_heap{};
    std::array<bool, NEW_LINEAR_HEAP_SIZE / CITRA_PAGE_SIZE> new_linear_heap{};
    std::array<bool, PLUGIN_3GX_FB_SIZE / CITRA_PAGE_SIZE> plugin_fb{};

    static_assert(sizeof(bool) == 1);
    friend class boost::serialization::access;
    template <typename Archive>
    void serialize(Archive& ar, const unsigned int file_version) {
        ar & vram;
        ar & linear_heap;
        ar & new_linear_heap;
        ar & plugin_fb;
    }
};

class MemorySystem::Impl {
public:
    // Visual Studio would try to allocate these on compile time
    // if they are std::array which would exceed the memory limit.
#ifdef CITRA_FASTMEM
    std::unique_ptr<Common::SharedBacking> backing = MakeHostBacking();
    RamBlock fcram{backing.get(), BACKING_FCRAM, Memory::FCRAM_N3DS_SIZE};
    RamBlock vram{backing.get(), BACKING_VRAM, Memory::VRAM_SIZE};
    RamBlock n3ds_extra_ram{backing.get(), BACKING_N3DS, Memory::N3DS_EXTRA_RAM_SIZE};
    RamBlock dsp_ram{backing.get(), BACKING_DSP, Memory::DSP_RAM_SIZE};
    std::mutex mark_mutex;
#else
    RamBlock fcram{Memory::FCRAM_N3DS_SIZE};
    RamBlock vram{Memory::VRAM_SIZE};
    RamBlock n3ds_extra_ram{Memory::N3DS_EXTRA_RAM_SIZE};
    RamBlock dsp_ram{Memory::DSP_RAM_SIZE};
#endif

    Core::System& system;
    std::shared_ptr<PageTable> current_page_table = nullptr;
    RasterizerCacheMarker cache_marker;
    std::vector<std::shared_ptr<PageTable>> page_table_list;

    std::shared_ptr<BackingMem> fcram_mem;
    std::shared_ptr<BackingMem> vram_mem;
    std::shared_ptr<BackingMem> n3ds_extra_ram_mem;
    std::shared_ptr<BackingMem> dsp_mem;

    // Immutable lookup table. Keeping this precomputed avoids a mutable cache shared between
    // the CPU and GPU threads and removes the region lookup from the access hot path.
    std::array<PhysMemRegionInfo, 4> phys_regions{};

    PAddr plugin_fb_address{};

    Impl(Core::System& system_);
#ifdef CITRA_FASTMEM
    ~Impl();
#endif

    const u8* GetPtr(Region r) const {
        switch (r) {
        case Region::VRAM:
            return vram.get();
        case Region::DSP:
            return dsp_ram.get();
        case Region::FCRAM:
            return fcram.get();
        case Region::N3DS:
            return n3ds_extra_ram.get();
        default:
            UNREACHABLE();
        }
    }

    u8* GetPtr(Region r) {
        switch (r) {
        case Region::VRAM:
            return vram.get();
        case Region::DSP:
            return dsp_ram.get();
        case Region::FCRAM:
            return fcram.get();
        case Region::N3DS:
            return n3ds_extra_ram.get();
        default:
            UNREACHABLE();
        }
    }

    u32 GetSize(Region r) const {
        switch (r) {
        case Region::VRAM:
            return VRAM_SIZE;
        case Region::DSP:
            return DSP_RAM_SIZE;
        case Region::FCRAM:
            return FCRAM_N3DS_SIZE;
        case Region::N3DS:
            return N3DS_EXTRA_RAM_SIZE;
        default:
            UNREACHABLE();
        }
    }

    u32 GetPC() const noexcept {
        return system.GetRunningCore().GetPC();
    }

    template <bool UNSAFE>
    void ReadBlockImpl(const Kernel::Process& process, const VAddr src_addr, void* dest_buffer,
                       const std::size_t size) {
        auto& page_table = *process.vm_manager.page_table;

        std::size_t remaining_size = size;
        std::size_t page_index = src_addr >> CITRA_PAGE_BITS;
        std::size_t page_offset = src_addr & CITRA_PAGE_MASK;

        while (remaining_size > 0) {
            const std::size_t copy_amount = std::min(CITRA_PAGE_SIZE - page_offset, remaining_size);
            const VAddr current_vaddr =
                static_cast<VAddr>((page_index << CITRA_PAGE_BITS) + page_offset);

            switch (page_table.attributes[page_index]) {
            case PageType::Unmapped: {
                LOG_ERROR(
                    HW_Memory,
                    "unmapped ReadBlock @ 0x{:08X} (start address = 0x{:08X}, size = {}) at PC "
                    "0x{:08X}",
                    current_vaddr, src_addr, size, GetPC());
                std::memset(dest_buffer, 0, copy_amount);
                break;
            }
            case PageType::Memory: {
                DEBUG_ASSERT(page_table.pointers[page_index]);

                const u8* src_ptr = page_table.pointers[page_index] + current_vaddr;
                std::memcpy(dest_buffer, src_ptr, copy_amount);
                break;
            }
            case PageType::MemoryWatchpoint: {
                auto it = page_table.watchpoint_pages_map.find(page_index);
                ASSERT_MSG(it != page_table.watchpoint_pages_map.end(),
                           "Missing memory for watchpoint page");

                const u8* src_ptr = it->second.memory.GetPtr() + page_offset;
                std::memcpy(dest_buffer, src_ptr, copy_amount);
                break;
            }
            case PageType::RasterizerCachedMemory:
            case PageType::RasterizerCachedMemoryWatchpoint: {
                if constexpr (!UNSAFE) {
                    RasterizerFlushVirtualRegion(current_vaddr, static_cast<u32>(copy_amount),
                                                 FlushMode::Flush);
                }
                std::memcpy(dest_buffer, GetPointerForRasterizerCacheRaw(current_vaddr),
                            copy_amount);
                break;
            }
            default:
                UNREACHABLE();
            }

            page_index++;
            page_offset = 0;
            dest_buffer = static_cast<u8*>(dest_buffer) + copy_amount;
            remaining_size -= copy_amount;
        }
    }

    template <bool UNSAFE>
    void WriteBlockImpl(const Kernel::Process& process, const VAddr dest_addr,
                        const void* src_buffer, const std::size_t size) {
        auto& page_table = *process.vm_manager.page_table;
        std::size_t remaining_size = size;
        std::size_t page_index = dest_addr >> CITRA_PAGE_BITS;
        std::size_t page_offset = dest_addr & CITRA_PAGE_MASK;

        while (remaining_size > 0) {
            const std::size_t copy_amount = std::min(CITRA_PAGE_SIZE - page_offset, remaining_size);
            const VAddr current_vaddr =
                static_cast<VAddr>((page_index << CITRA_PAGE_BITS) + page_offset);

            switch (page_table.attributes[page_index]) {
            case PageType::Unmapped: {
                LOG_ERROR(
                    HW_Memory,
                    "unmapped WriteBlock @ 0x{:08X} (start address = 0x{:08X}, size = {}) at PC "
                    "0x{:08X}",
                    current_vaddr, dest_addr, size, GetPC());
                break;
            }
            case PageType::Memory: {
                DEBUG_ASSERT(page_table.pointers[page_index]);

                u8* dest_ptr = page_table.pointers[page_index] + current_vaddr;
                std::memcpy(dest_ptr, src_buffer, copy_amount);
                break;
            }
            case PageType::MemoryWatchpoint: {
                auto it = page_table.watchpoint_pages_map.find(page_index);
                ASSERT_MSG(it != page_table.watchpoint_pages_map.end(),
                           "Missing memory for watchpoint page");

                u8* dest_ptr = it->second.memory.GetPtr() + page_offset;
                std::memcpy(dest_ptr, src_buffer, copy_amount);
                break;
            }
            case PageType::RasterizerCachedMemory:
            case PageType::RasterizerCachedMemoryWatchpoint: {
                if constexpr (!UNSAFE) {
                    RasterizerFlushVirtualRegion(current_vaddr, static_cast<u32>(copy_amount),
                                                 FlushMode::Invalidate);
                }
                std::memcpy(GetPointerForRasterizerCacheRaw(current_vaddr), src_buffer,
                            copy_amount);
                break;
            }
            default:
                UNREACHABLE();
            }

            page_index++;
            page_offset = 0;
            src_buffer = static_cast<const u8*>(src_buffer) + copy_amount;
            remaining_size -= copy_amount;
        }
    }

    MemoryRef GetPointerForRasterizerCache(VAddr addr) const {
        if (addr >= LINEAR_HEAP_VADDR && addr < LINEAR_HEAP_VADDR_END) {
            return {fcram_mem, addr - LINEAR_HEAP_VADDR};
        }
        if (addr >= NEW_LINEAR_HEAP_VADDR && addr < NEW_LINEAR_HEAP_VADDR_END) {
            return {fcram_mem, addr - NEW_LINEAR_HEAP_VADDR};
        }
        if (addr >= VRAM_VADDR && addr < VRAM_VADDR_END) {
            return {vram_mem, addr - VRAM_VADDR};
        }
        if (addr >= PLUGIN_3GX_FB_VADDR && addr < PLUGIN_3GX_FB_VADDR_END && plugin_fb_address) {
            return {fcram_mem, addr - PLUGIN_3GX_FB_VADDR + plugin_fb_address - FCRAM_PADDR};
        }

        UNREACHABLE();
        return MemoryRef{};
    }

    /// Raw pointer for a rasterizer-cached address, without constructing a MemoryRef (which
    /// would copy a shared_ptr through atomic refcounts on every guest access).
    u8* GetPointerForRasterizerCacheRaw(VAddr addr) const {
        if (addr >= LINEAR_HEAP_VADDR && addr < LINEAR_HEAP_VADDR_END) {
            return fcram.get() + (addr - LINEAR_HEAP_VADDR);
        }
        if (addr >= NEW_LINEAR_HEAP_VADDR && addr < NEW_LINEAR_HEAP_VADDR_END) {
            return fcram.get() + (addr - NEW_LINEAR_HEAP_VADDR);
        }
        if (addr >= VRAM_VADDR && addr < VRAM_VADDR_END) {
            return vram.get() + (addr - VRAM_VADDR);
        }
        if (addr >= PLUGIN_3GX_FB_VADDR && addr < PLUGIN_3GX_FB_VADDR_END && plugin_fb_address) {
            return fcram.get() + (addr - PLUGIN_3GX_FB_VADDR + plugin_fb_address - FCRAM_PADDR);
        }

        return nullptr;
    }

    /// Single-access fast path: flush/invalidate the one rasterizer region containing the access.
    /// Falls back to the general range path if the access crosses a region boundary.
    void RasterizerFlushVirtualAccess(VAddr start, u32 size, FlushMode mode) {
        VAddr region_start;
        VAddr region_end;
        PAddr paddr_region_start;
        bool matched = true;
        if (start >= LINEAR_HEAP_VADDR && start < LINEAR_HEAP_VADDR_END) {
            region_start = LINEAR_HEAP_VADDR;
            region_end = LINEAR_HEAP_VADDR_END;
            paddr_region_start = FCRAM_PADDR;
        } else if (start >= NEW_LINEAR_HEAP_VADDR && start < NEW_LINEAR_HEAP_VADDR_END) {
            region_start = NEW_LINEAR_HEAP_VADDR;
            region_end = NEW_LINEAR_HEAP_VADDR_END;
            paddr_region_start = FCRAM_PADDR;
        } else if (start >= VRAM_VADDR && start < VRAM_VADDR_END) {
            region_start = VRAM_VADDR;
            region_end = VRAM_VADDR_END;
            paddr_region_start = VRAM_PADDR;
        } else if (plugin_fb_address && start >= PLUGIN_3GX_FB_VADDR &&
                   start < PLUGIN_3GX_FB_VADDR_END) {
            region_start = PLUGIN_3GX_FB_VADDR;
            region_end = PLUGIN_3GX_FB_VADDR_END;
            paddr_region_start = plugin_fb_address;
        } else {
            matched = false;
        }

        if (!matched || size > region_end - start) {
            RasterizerFlushVirtualRegion(start, size, mode);
            return;
        }

        auto* rasterizer = system.GPU().Renderer().Rasterizer();
        const PAddr physical_start = paddr_region_start + (start - region_start);
        switch (mode) {
        case FlushMode::Flush:
            rasterizer->FlushRegion(physical_start, size);
            break;
        case FlushMode::Invalidate:
            rasterizer->InvalidateRegion(physical_start, size);
            break;
        case FlushMode::FlushAndInvalidate:
            rasterizer->FlushAndInvalidateRegion(physical_start, size);
            break;
        }
    }

    void RasterizerFlushVirtualRegion(VAddr start, u32 size, FlushMode mode) {
        const VAddr end = start + size;

        auto CheckRegion = [&](VAddr region_start, VAddr region_end, PAddr paddr_region_start) {
            if (start >= region_end || end <= region_start) {
                // No overlap with region
                return;
            }

            auto& renderer = system.GPU().Renderer();
            VAddr overlap_start = std::max(start, region_start);
            VAddr overlap_end = std::min(end, region_end);
            PAddr physical_start = paddr_region_start + (overlap_start - region_start);
            u32 overlap_size = overlap_end - overlap_start;

            auto* rasterizer = renderer.Rasterizer();
            switch (mode) {
            case FlushMode::Flush:
                rasterizer->FlushRegion(physical_start, overlap_size);
                break;
            case FlushMode::Invalidate:
                rasterizer->InvalidateRegion(physical_start, overlap_size);
                break;
            case FlushMode::FlushAndInvalidate:
                rasterizer->FlushAndInvalidateRegion(physical_start, overlap_size);
                break;
            }
        };

        CheckRegion(LINEAR_HEAP_VADDR, LINEAR_HEAP_VADDR_END, FCRAM_PADDR);
        CheckRegion(NEW_LINEAR_HEAP_VADDR, NEW_LINEAR_HEAP_VADDR_END, FCRAM_PADDR);
        CheckRegion(VRAM_VADDR, VRAM_VADDR_END, VRAM_PADDR);
        if (plugin_fb_address) {
            CheckRegion(PLUGIN_3GX_FB_VADDR, PLUGIN_3GX_FB_VADDR_END, plugin_fb_address);
        }
    }

private:
    friend class boost::serialization::access;
    template <class Archive>
    void serialize(Archive& ar, const unsigned int file_version) {
        bool save_n3ds_ram = Settings::values.is_new_3ds.GetValue();
        ar & save_n3ds_ram;
        ar& boost::serialization::make_binary_object(vram.get(), Memory::VRAM_SIZE);
        ar& boost::serialization::make_binary_object(
            fcram.get(), save_n3ds_ram ? Memory::FCRAM_N3DS_SIZE : Memory::FCRAM_SIZE);
        ar& boost::serialization::make_binary_object(
            n3ds_extra_ram.get(), save_n3ds_ram ? Memory::N3DS_EXTRA_RAM_SIZE : 0);
        ar& boost::serialization::make_binary_object(dsp_ram.get(), Memory::DSP_RAM_SIZE);
        ar & cache_marker;
        ar & page_table_list;
        // dsp is set from Core::System at startup
        ar & current_page_table;
        ar & fcram_mem;
        ar & vram_mem;
        ar & n3ds_extra_ram_mem;
        ar & dsp_mem;
        ar & plugin_fb_address;
    }
};

// We use this rather than BufferMem because we don't want new objects to be allocated when
// deserializing. This avoids unnecessary memory thrashing.
template <Region R>
class MemorySystem::BackingMemImpl : public BackingMem {
public:
    BackingMemImpl() : impl(*Core::Global<Core::System>().Memory().impl) {}
    explicit BackingMemImpl(MemorySystem::Impl& impl_) : impl(impl_) {}
    u8* GetPtr() override {
        return impl.GetPtr(R);
    }
    const u8* GetPtr() const override {
        return impl.GetPtr(R);
    }
    std::size_t GetSize() const override {
        return impl.GetSize(R);
    }

private:
    MemorySystem::Impl& impl;

    template <class Archive>
    void serialize(Archive& ar, const unsigned int) {
        ar& boost::serialization::base_object<BackingMem>(*this);
    }
    friend class boost::serialization::access;
};

MemorySystem::Impl::Impl(Core::System& system_)
    : system{system_}, fcram_mem(std::make_shared<BackingMemImpl<Region::FCRAM>>(*this)),
      vram_mem(std::make_shared<BackingMemImpl<Region::VRAM>>(*this)),
      n3ds_extra_ram_mem(std::make_shared<BackingMemImpl<Region::N3DS>>(*this)),
      dsp_mem(std::make_shared<BackingMemImpl<Region::DSP>>(*this)) {
#ifdef CITRA_FASTMEM
    if (backing) {
        host_backing = backing.get();
    }
#endif
    phys_regions = {{
        {&vram_mem, VRAM_PADDR, VRAM_SIZE, vram.get()},
        {&dsp_mem, DSP_RAM_PADDR, DSP_RAM_SIZE, dsp_ram.get()},
        {&fcram_mem, FCRAM_PADDR, FCRAM_N3DS_SIZE, fcram.get()},
        {&n3ds_extra_ram_mem, N3DS_EXTRA_RAM_PADDR, N3DS_EXTRA_RAM_SIZE, n3ds_extra_ram.get()},
    }};
}

#ifdef CITRA_FASTMEM
MemorySystem::Impl::~Impl() {
    if (backing && host_backing == backing.get()) {
        host_backing = nullptr;
    }
}
#endif

MemorySystem::MemorySystem(Core::System& system) : impl(std::make_unique<Impl>(system)) {}
MemorySystem::~MemorySystem() = default;

template <class Archive>
void MemorySystem::serialize(Archive& ar, const unsigned int file_version) {
    ar&* impl.get();
}

SERIALIZE_IMPL(MemorySystem)

void MemorySystem::SetCurrentPageTable(const std::shared_ptr<PageTable>& page_table) {
    if (impl->current_page_table != page_table) {
        impl->current_page_table = page_table;
    }
}

std::shared_ptr<PageTable> MemorySystem::GetCurrentPageTable() const {
    return impl->current_page_table;
}

bool MemorySystem::IsCurrentPageTable(const std::shared_ptr<PageTable>& page_table) const {
    return impl->current_page_table == page_table;
}

void MemorySystem::RasterizerFlushVirtualRegion(VAddr start, u32 size, FlushMode mode) {
    impl->RasterizerFlushVirtualRegion(start, size, mode);
}

PAddr& Memory::MemorySystem::Plugin3GXFramebufferAddress() {
    return impl->plugin_fb_address;
}

void MemorySystem::RegisterWatchpoint(const Kernel::Process& process, VAddr addr, u32 size) {
    auto& page_table = *process.vm_manager.page_table;
#ifdef CITRA_FASTMEM
    std::scoped_lock mark_lock{impl->mark_mutex};
#endif

    VAddr current = addr;
    VAddr end = addr + size;

    while (current < end) {
        const VAddr page_base = (current & ~CITRA_PAGE_MASK);
        const VAddr page_index = page_base >> CITRA_PAGE_BITS;

        auto it = page_table.watchpoint_pages_map.find(page_index);
        if (it != page_table.watchpoint_pages_map.end()) {
            // Nothing to do, only increment count.
            it->second.watchpoint_count++;
        } else {
            MemoryRef mem;
            PageType& type = page_table.attributes[page_index];

            switch (type) {
            case PageType::Memory:
                mem = page_table.pointers.Ref(page_index);
                type = PageType::MemoryWatchpoint;
                page_table.pointers[page_index] = nullptr;
                break;
            case PageType::RasterizerCachedMemory:
                mem = GetPointerForRasterizerCache(page_base);
                type = PageType::RasterizerCachedMemoryWatchpoint;
                break;
            default:
                LOG_ERROR(HW_Memory, "Cannot get pointer to register watchpoint for page 0x{:08X}",
                          page_base);
                continue;
            }

            page_table.watchpoint_pages_map.insert(
                {page_index,
                 PageTable::WatchpointPageInfo{.watchpoint_count = 1, .memory = std::move(mem)}});
        }

        current = page_base + CITRA_PAGE_SIZE;
    }
}

void MemorySystem::UnregisterWatchpoint(const Kernel::Process& process, VAddr addr, u32 size) {
    auto& page_table = *process.vm_manager.page_table;
#ifdef CITRA_FASTMEM
    std::scoped_lock mark_lock{impl->mark_mutex};
#endif

    VAddr current = addr;
    VAddr end = addr + size;

    while (current < end) {
        const VAddr page_base = (current & ~CITRA_PAGE_MASK);
        const VAddr page_index = page_base >> CITRA_PAGE_BITS;

        auto it = page_table.watchpoint_pages_map.find(page_index);
        if (it != page_table.watchpoint_pages_map.end()) {
            if (--it->second.watchpoint_count == 0) {

                PageType& type = page_table.attributes[page_index];

                switch (type) {
                case PageType::MemoryWatchpoint:
                    type = PageType::Memory;
                    page_table.pointers[page_index] = it->second.memory;
                    break;
                case PageType::RasterizerCachedMemoryWatchpoint:
                    type = PageType::RasterizerCachedMemory;
                    break;
                default:
                    LOG_ERROR(HW_Memory, "Invalid watchpoint page type for page 0x{:08X}: {}",
                              page_base, static_cast<u8>(type));
                }

                page_table.watchpoint_pages_map.erase(page_index);
            }
        } else {
            LOG_ERROR(HW_Memory, "No watchpoint found on page 0x{:08X}", page_base);
        }

        current = page_base + CITRA_PAGE_SIZE;
    }
}

void MemorySystem::MapPages(PageTable& page_table, u32 base, u32 size, MemoryRef memory,
                            PageType type) {
    LOG_DEBUG(HW_Memory, "Mapping {} onto {:08X}-{:08X}", (void*)memory.GetPtr(),
              base * CITRA_PAGE_SIZE, (base + size) * CITRA_PAGE_SIZE);

    if (impl->system.IsPoweredOn()) {
        RasterizerFlushVirtualRegion(base << CITRA_PAGE_BITS, size * CITRA_PAGE_SIZE,
                                     FlushMode::FlushAndInvalidate);
    }

#ifdef CITRA_FASTMEM
    std::scoped_lock mark_lock{impl->mark_mutex};
    page_table.pointers.BeginChanges();
#endif
    u32 end = base + size;
    while (base != end) {
        ASSERT_MSG(base < PAGE_TABLE_NUM_ENTRIES, "out of range mapping at {:08X}", base);

        // If the memory to map is already rasterizer-cached, mark the page without writing
        // the temporary non-cached pointer into the host view.
        if (type == PageType::Memory && impl->cache_marker.IsCached(base * CITRA_PAGE_SIZE)) {
            page_table.attributes[base] = PageType::RasterizerCachedMemory;
            page_table.pointers[base] = nullptr;
        } else {
            page_table.attributes[base] = type;
            page_table.pointers[base] = memory;
        }

        base += 1;
        if (memory != nullptr && memory.GetSize() > CITRA_PAGE_SIZE)
            memory += CITRA_PAGE_SIZE;
    }
#ifdef CITRA_FASTMEM
    page_table.pointers.EndChanges();
#endif
}

void MemorySystem::MapMemoryRegion(PageTable& page_table, VAddr base, u32 size, MemoryRef target) {
    ASSERT_MSG((size & CITRA_PAGE_MASK) == 0, "non-page aligned size: {:08X}", size);
    ASSERT_MSG((base & CITRA_PAGE_MASK) == 0, "non-page aligned base: {:08X}", base);
    MapPages(page_table, base / CITRA_PAGE_SIZE, size / CITRA_PAGE_SIZE, target, PageType::Memory);
}

void MemorySystem::UnmapRegion(PageTable& page_table, VAddr base, u32 size) {
    ASSERT_MSG((size & CITRA_PAGE_MASK) == 0, "non-page aligned size: {:08X}", size);
    ASSERT_MSG((base & CITRA_PAGE_MASK) == 0, "non-page aligned base: {:08X}", base);
    MapPages(page_table, base / CITRA_PAGE_SIZE, size / CITRA_PAGE_SIZE, nullptr,
             PageType::Unmapped);
}

MemoryRef MemorySystem::GetPointerForRasterizerCache(VAddr addr) const {
    return impl->GetPointerForRasterizerCache(addr);
}

void MemorySystem::RegisterPageTable(std::shared_ptr<PageTable> page_table) {
    impl->page_table_list.push_back(page_table);
}

void MemorySystem::UnregisterPageTable(std::shared_ptr<PageTable> page_table) {
    auto it = std::find(impl->page_table_list.begin(), impl->page_table_list.end(), page_table);
    if (it != impl->page_table_list.end()) {
        impl->page_table_list.erase(it);
    }
}

template <typename T>
void MemorySystem::UnmappedAccess(const VAddr vaddr, const T value, bool read) {
    const std::string mode = (read ? "Read" : "Write");
    const std::string value_str = read ? std::string("") : fmt::format(" 0x{:08X}", value);
    const std::string message = fmt::format("unmapped {}{}{} @ 0x{:08X} at PC 0x{:08X}", mode,
                                            sizeof(T) * 8, value_str, vaddr, impl->GetPC());
#ifdef ENABLE_GDBSTUB
    if (GDBStub::IsConnected()) {
        GDBStub::Break(SIGSEGV);
    }
#endif
    LOG_ERROR(HW_Memory, "{}", message);
    if (Settings::values.enable_exception_handler) {
        Core::LogException(impl->system, read ? Core::ExceptionType::UnmappedRead
                                              : Core::ExceptionType::UnmappedWrite);
    }
}

template <typename T>
T MemorySystem::Read(const std::shared_ptr<PageTable>& page_table, const VAddr vaddr) {
    constexpr bool is_optional = is_optional_type<T>;
    using ReadType = optional_inner_or_type<T>;

    constexpr size_t read_size = sizeof(ReadType);

    const u8* page_pointer = page_table->pointers[vaddr >> CITRA_PAGE_BITS];
    if (page_pointer) {
        // NOTE: Avoid adding any extra logic to this fast-path block
        ReadType value;
        std::memcpy(&value, &page_pointer[vaddr], read_size);
        return value;
    }

    // Custom Luma3ds mapping (bit 31 set) Bypasses page tables for FCRAM/MMIO
    constexpr VAddr LUMA_ALIAS_BIT = 0x80000000u;

    if (vaddr & LUMA_ALIAS_BIT) [[unlikely]] {
        const PAddr paddr = vaddr & ~LUMA_ALIAS_BIT;

        // FCRAM (0x2xxxxxxx)
        if ((paddr & 0xF0000000) == Memory::FCRAM_PADDR) {
            ReadType value;
            std::memcpy(&value, GetFCRAMPointer(paddr - Memory::FCRAM_PADDR), read_size);
            return value;
        }

        // MMIO (0x1xxxxxxx, >= IO_AREA_PADDR) - Strictly 32-bit
        if ((paddr & 0xF0000000) == 0x10000000 && paddr >= Memory::IO_AREA_PADDR) [[unlikely]] {
            return static_cast<ReadType>(impl->system.GPU().ReadReg(
                static_cast<VAddr>(paddr) - Memory::IO_AREA_PADDR + 0x1EC00000));
        }
        // Fallthrough: Standard page table lookup
    }

    PageType type = page_table->attributes[vaddr >> CITRA_PAGE_BITS];
    switch (type) {
    case PageType::Unmapped: {

        UnmappedAccess<ReadType>(vaddr, 0, true);

        if constexpr (is_optional) {
            return std::nullopt;
        } else {
            return T{};
        }
    }
    case PageType::Memory:
        ASSERT_MSG(false, "Mapped memory page without a pointer @ {:08X}", vaddr);
        break;
    case PageType::MemoryWatchpoint: {
        auto it = page_table->watchpoint_pages_map.find(vaddr >> CITRA_PAGE_BITS);
        ASSERT_MSG(it != page_table->watchpoint_pages_map.end(),
                   "Missing memory for watchpoint page");

        ReadType value;
        std::memcpy(&value, it->second.memory.GetPtr() + (vaddr & CITRA_PAGE_MASK), read_size);

#ifdef ENABLE_GDBSTUB
        if (GDBStub::CheckBreakpoint(vaddr, read_size, GDBStub::BreakpointType::Read)) {
            GDBStub::Break(SIGTRAP);
        }
#endif

        return value;
    }
    [[likely]] case PageType::RasterizerCachedMemory: {
        impl->RasterizerFlushVirtualAccess(vaddr, read_size, FlushMode::Flush);

        ReadType value;
        std::memcpy(&value, impl->GetPointerForRasterizerCacheRaw(vaddr), read_size);
        return value;
    }
    case PageType::RasterizerCachedMemoryWatchpoint: {
        impl->RasterizerFlushVirtualAccess(vaddr, read_size, FlushMode::Flush);

        ReadType value;
        std::memcpy(&value, impl->GetPointerForRasterizerCacheRaw(vaddr), read_size);

#ifdef ENABLE_GDBSTUB
        if (GDBStub::CheckBreakpoint(vaddr, read_size, GDBStub::BreakpointType::Read)) {
            GDBStub::Break(SIGTRAP);
        }
#endif

        return value;
    }
    default:
        UNREACHABLE();
    }

    if constexpr (is_optional) {
        return std::nullopt;
    } else {
        return T{};
    }
}

template <typename T>
void MemorySystem::Write(const std::shared_ptr<PageTable>& page_table, const VAddr vaddr,
                         const T data) {
    u8* page_pointer = page_table->pointers[vaddr >> CITRA_PAGE_BITS];
    if (page_pointer) {
        // NOTE: Avoid adding any extra logic to this fast-path block
        std::memcpy(&page_pointer[vaddr], &data, sizeof(T));
        return;
    }

    // Custom Luma3ds mapping (bit 31 set) Bypasses page tables for FCRAM/MMIO
    constexpr VAddr LUMA_ALIAS_BIT = 0x80000000u;

    if (vaddr & LUMA_ALIAS_BIT) [[unlikely]] {
        const PAddr paddr = vaddr & ~LUMA_ALIAS_BIT;

        // FCRAM (0x2xxxxxxx)
        if ((paddr & 0xF0000000) == Memory::FCRAM_PADDR) {
            std::memcpy(GetFCRAMPointer(paddr - Memory::FCRAM_PADDR), &data, sizeof(T));
            return;
        }

        // MMIO (0x1xxxxxxx, >= IO_AREA_PADDR) - Strictly 32-bit
        if ((paddr & 0xF0000000) == 0x10000000 && paddr >= Memory::IO_AREA_PADDR) [[unlikely]] {
            ASSERT(sizeof(data) == sizeof(u32));
            impl->system.GPU().WriteReg(static_cast<VAddr>(paddr) - Memory::IO_AREA_PADDR +
                                            0x1EC00000,
                                        static_cast<u32>(data));
            return;
        }
        // Fallthrough: Standard page table lookup
    }

    PageType type = page_table->attributes[vaddr >> CITRA_PAGE_BITS];
    switch (type) {
    case PageType::Unmapped:
        (void)UnmappedAccess<T>(vaddr, data, false);
        return;
    case PageType::Memory:
        ASSERT_MSG(false, "Mapped memory page without a pointer @ {:08X}", vaddr);
        break;
    case PageType::MemoryWatchpoint: {
        auto it = page_table->watchpoint_pages_map.find(vaddr >> CITRA_PAGE_BITS);
        ASSERT_MSG(it != page_table->watchpoint_pages_map.end(),
                   "Missing memory for watchpoint page");

        std::memcpy(it->second.memory.GetPtr() + (vaddr & CITRA_PAGE_MASK), &data, sizeof(T));

#ifdef ENABLE_GDBSTUB
        if (GDBStub::CheckBreakpoint(vaddr, sizeof(T), GDBStub::BreakpointType::Write)) {
            GDBStub::Break(SIGTRAP);
        }
#endif

        break;
    }
    [[likely]] case PageType::RasterizerCachedMemory: {
        impl->RasterizerFlushVirtualAccess(vaddr, sizeof(T), FlushMode::Invalidate);
        std::memcpy(impl->GetPointerForRasterizerCacheRaw(vaddr), &data, sizeof(T));
        break;
    }
    case PageType::RasterizerCachedMemoryWatchpoint: {
        impl->RasterizerFlushVirtualAccess(vaddr, sizeof(T), FlushMode::Invalidate);
        std::memcpy(impl->GetPointerForRasterizerCacheRaw(vaddr), &data, sizeof(T));

#ifdef ENABLE_GDBSTUB
        if (GDBStub::CheckBreakpoint(vaddr, sizeof(T), GDBStub::BreakpointType::Write)) {
            GDBStub::Break(SIGTRAP);
        }
#endif

        break;
    }
    default:
        UNREACHABLE();
    }
}

template <typename T>
bool MemorySystem::WriteExclusive(const VAddr vaddr, const T data, const T expected) {
    u8* page_pointer = impl->current_page_table->pointers[vaddr >> CITRA_PAGE_BITS];

    if (page_pointer) {
        const auto volatile_pointer = reinterpret_cast<volatile T*>(&page_pointer[vaddr]);
        return Common::AtomicCompareAndSwap(volatile_pointer, data, expected);
    }

    PageType type = impl->current_page_table->attributes[vaddr >> CITRA_PAGE_BITS];
    switch (type) {
    case PageType::Unmapped:
        (void)UnmappedAccess<T>(vaddr, data, false);
        return true;
    case PageType::Memory:
        ASSERT_MSG(false, "Mapped memory page without a pointer @ {:08X}", vaddr);
        return true;
    case PageType::MemoryWatchpoint: {
        auto it = impl->current_page_table->watchpoint_pages_map.find(vaddr >> CITRA_PAGE_BITS);
        ASSERT_MSG(it != impl->current_page_table->watchpoint_pages_map.end(),
                   "Missing memory for watchpoint page");

        const auto volatile_pointer =
            reinterpret_cast<volatile T*>(it->second.memory.GetPtr() + (vaddr & CITRA_PAGE_MASK));

        bool ret = Common::AtomicCompareAndSwap(volatile_pointer, data, expected);

#ifdef ENABLE_GDBSTUB
        if (GDBStub::CheckBreakpoint(vaddr, sizeof(T), GDBStub::BreakpointType::Write)) {
            GDBStub::Break(SIGTRAP);
        }
#endif

        return ret;
    }
    [[likely]] case PageType::RasterizerCachedMemory: {
        impl->RasterizerFlushVirtualAccess(vaddr, sizeof(T), FlushMode::Invalidate);
        const auto volatile_pointer =
            reinterpret_cast<volatile T*>(impl->GetPointerForRasterizerCacheRaw(vaddr));
        return Common::AtomicCompareAndSwap(volatile_pointer, data, expected);
    }
    case PageType::RasterizerCachedMemoryWatchpoint: {
        impl->RasterizerFlushVirtualAccess(vaddr, sizeof(T), FlushMode::Invalidate);
        const auto volatile_pointer =
            reinterpret_cast<volatile T*>(impl->GetPointerForRasterizerCacheRaw(vaddr));

#ifdef ENABLE_GDBSTUB
        if (GDBStub::CheckBreakpoint(vaddr, sizeof(T), GDBStub::BreakpointType::Write)) {
            GDBStub::Break(SIGTRAP);
        }
#endif

        return Common::AtomicCompareAndSwap(volatile_pointer, data, expected);
    }
    default:
        UNREACHABLE();
    }
    return true;
}

bool MemorySystem::IsValidVirtualAddress(const Kernel::Process& process, const VAddr vaddr) {
    auto& page_table = *process.vm_manager.page_table;

    auto page_pointer = page_table.pointers[vaddr >> CITRA_PAGE_BITS];
    if (page_pointer) {
        return true;
    }

    if (page_table.attributes[vaddr >> CITRA_PAGE_BITS] != PageType::Unmapped) {
        return true;
    }

    return false;
}

bool MemorySystem::IsValidPhysicalAddress(const PAddr paddr) {
    return GetPhysicalRef(paddr);
}

u8* MemorySystem::GetPointer(const VAddr vaddr) {
    u8* page_pointer = impl->current_page_table->pointers[vaddr >> CITRA_PAGE_BITS];
    if (page_pointer) {
        return page_pointer + vaddr;
    }

    if (impl->current_page_table->attributes[vaddr >> CITRA_PAGE_BITS] ==
            PageType::RasterizerCachedMemory ||
        impl->current_page_table->attributes[vaddr >> CITRA_PAGE_BITS] ==
            PageType::RasterizerCachedMemoryWatchpoint) {
        return impl->GetPointerForRasterizerCacheRaw(vaddr);
    }

    LOG_ERROR(HW_Memory, "unknown GetPointer @ 0x{:08x} at PC 0x{:08X}", vaddr, impl->GetPC());
    return nullptr;
}

const u8* MemorySystem::GetPointer(const VAddr vaddr) const {
    const u8* page_pointer = impl->current_page_table->pointers[vaddr >> CITRA_PAGE_BITS];
    if (page_pointer) {
        return page_pointer + vaddr;
    }

    if (impl->current_page_table->attributes[vaddr >> CITRA_PAGE_BITS] ==
            PageType::RasterizerCachedMemory ||
        impl->current_page_table->attributes[vaddr >> CITRA_PAGE_BITS] ==
            PageType::RasterizerCachedMemoryWatchpoint) {
        return impl->GetPointerForRasterizerCacheRaw(vaddr);
    }

    LOG_ERROR(HW_Memory, "unknown GetPointer @ 0x{:08x}", vaddr);
    return nullptr;
}

std::string MemorySystem::ReadCString(VAddr vaddr, std::size_t max_length) {
    std::string string;
    string.reserve(max_length);
    for (std::size_t i = 0; i < max_length; ++i) {
        char c = Read8(vaddr);
        if (c == '\0') {
            break;
        }

        string.push_back(c);
        ++vaddr;
    }

    string.shrink_to_fit();
    return string;
}

const MemorySystem::PhysMemRegionInfo& MemorySystem::GetPhysMemRegionInfo(PAddr address) const {
    for (const auto& region : impl->phys_regions) {
        // Note: the region end check is inclusive because the user can pass in an address that
        // represents an open right bound.
        if (address >= region.region_start && address <= region.region_end) {
            return region;
        }
    }

    LOG_ERROR(HW_Memory, "Unknown GetPhysMemRegionInfo @ {:#08X} at PC {:#08X}", address,
              impl->GetPC());
    static const PhysMemRegionInfo invalid{};
    return invalid;
}

u8* MemorySystem::GetPhysicalPointer(PAddr address) {
    const auto& target_mem = GetPhysMemRegionInfo(address);

    if (!target_mem.valid()) [[unlikely]] {
        return {nullptr};
    }

    return target_mem.base_ptr + (address - target_mem.region_start);
}

MemoryRef MemorySystem::GetPhysicalRef(PAddr address) {
    const auto& target_mem = GetPhysMemRegionInfo(address);

    if (!target_mem.valid()) [[unlikely]] {
        return {nullptr};
    }

    u32 offset_into_region = address - target_mem.region_start;
    return {*target_mem.backing_mem, offset_into_region};
}

u32 MemorySystem::PhysicalToVirtualAddressForRasterizer(PAddr addr, std::array<VAddr, 2>& out) {
    if (addr >= VRAM_PADDR && addr < VRAM_PADDR_END) {
        out[0] = addr - VRAM_PADDR + VRAM_VADDR;
        return 1;
    }
    // NOTE: Order matters here.
    PAddr plg_fb_addr = Plugin3GXFramebufferAddress();
    if (plg_fb_addr && addr >= plg_fb_addr && addr < plg_fb_addr + PLUGIN_3GX_FB_SIZE) {
        out[0] = addr - plg_fb_addr + PLUGIN_3GX_FB_VADDR;
        return 1;
    }
    if (addr >= FCRAM_PADDR && addr < FCRAM_PADDR_END) {
        out[0] = addr - FCRAM_PADDR + LINEAR_HEAP_VADDR;
        out[1] = addr - FCRAM_PADDR + NEW_LINEAR_HEAP_VADDR;
        return 2;
    }
    if (addr >= FCRAM_PADDR_END && addr < FCRAM_N3DS_PADDR_END) {
        out[0] = addr - FCRAM_PADDR + NEW_LINEAR_HEAP_VADDR;
        return 1;
    }
    // While the physical <-> virtual mapping is 1:1 for the regions supported by the cache,
    // some games (like Pokemon Super Mystery Dungeon) will try to use textures that go beyond
    // the end address of VRAM, causing the Virtual->Physical translation to fail when flushing
    // parts of the texture.
    LOG_ERROR(HW_Memory,
              "Trying to use invalid physical address for rasterizer: {:08X} at PC 0x{:08X}", addr,
              impl->GetPC());
    return 0;
}

void MemorySystem::RasterizerMarkRegionCached(PAddr start, u32 size, bool cached) {
    if (start == 0) {
        return;
    }

    u32 num_pages = ((start + size - 1) >> CITRA_PAGE_BITS) - (start >> CITRA_PAGE_BITS) + 1;
    PAddr paddr = start;

#ifdef CITRA_FASTMEM
    std::scoped_lock mark_lock{impl->mark_mutex};
    for (auto& page_table : impl->page_table_list) {
        page_table->pointers.BeginChanges();
    }
#endif
    for (unsigned i = 0; i < num_pages; ++i, paddr += CITRA_PAGE_SIZE) {
        std::array<VAddr, 2> vaddrs{};
        const u32 vaddr_count = PhysicalToVirtualAddressForRasterizer(paddr, vaddrs);
        for (u32 j = 0; j < vaddr_count; ++j) {
            const VAddr vaddr = vaddrs[j];
            impl->cache_marker.Mark(vaddr, cached);
            for (auto& page_table : impl->page_table_list) {
                PageType& page_type = page_table->attributes[vaddr >> CITRA_PAGE_BITS];

                if (cached) {
                    // Switch page type to cached if now cached
                    switch (page_type) {
                    case PageType::Unmapped:
                        // It is not necessary for a process to have this region mapped into its
                        // address space, for example, a system module need not have a VRAM mapping.
                        break;
                    case PageType::Memory:
                    case PageType::MemoryWatchpoint:
                        page_type = (page_type == PageType::Memory)
                                        ? PageType::RasterizerCachedMemory
                                        : PageType::RasterizerCachedMemoryWatchpoint;
                        page_table->pointers[vaddr >> CITRA_PAGE_BITS] = nullptr;
                        break;
                    case PageType::RasterizerCachedMemory:
                    case PageType::RasterizerCachedMemoryWatchpoint:
                        // Already cached; repeated marks are no-ops.
                        break;
                    default:
                        UNREACHABLE();
                    }
                } else {
                    // Switch page type to uncached if now uncached
                    switch (page_type) {
                    case PageType::Unmapped:
                        // It is not necessary for a process to have this region mapped into its
                        // address space, for example, a system module need not have a VRAM mapping.
                        break;
                    case PageType::RasterizerCachedMemory:
                    case PageType::RasterizerCachedMemoryWatchpoint: {
                        page_type = (page_type == PageType::RasterizerCachedMemory)
                                        ? PageType::Memory
                                        : PageType::MemoryWatchpoint;

                        if (page_type == PageType::Memory) {
                            page_table->pointers[vaddr >> CITRA_PAGE_BITS] =
                                GetPointerForRasterizerCache(vaddr & ~CITRA_PAGE_MASK);
                        }
                        break;
                    }
                    case PageType::Memory:
                    case PageType::MemoryWatchpoint:
                        // Already uncached; repeated marks are no-ops.
                        break;
                    default:
                        UNREACHABLE();
                    }
                }
            }
        }
    }
#ifdef CITRA_FASTMEM
    for (auto& page_table : impl->page_table_list) {
        page_table->pointers.EndChanges();
    }
#endif
}

u8 MemorySystem::Read8(const VAddr addr) {
    return Read<u8>(impl->current_page_table, addr);
}

u8 MemorySystem::Read8(const Kernel::Process& process, VAddr addr) {
    return Read<u8>(process.vm_manager.page_table, addr);
}

u16 MemorySystem::Read16(const VAddr addr) {
    return Read<u16_le>(impl->current_page_table, addr);
}

u16 MemorySystem::Read16(const Kernel::Process& process, VAddr addr) {
    return Read<u16_le>(process.vm_manager.page_table, addr);
}

u32 MemorySystem::Read32(const VAddr addr) {
    return Read<u32_le>(impl->current_page_table, addr);
}

u32 MemorySystem::Read32(const Kernel::Process& process, VAddr addr) {
    return Read<u32_le>(process.vm_manager.page_table, addr);
}

u64 MemorySystem::Read64(const VAddr addr) {
    return Read<u64_le>(impl->current_page_table, addr);
}

u64 MemorySystem::Read64(const Kernel::Process& process, VAddr addr) {
    return Read<u64_le>(process.vm_manager.page_table, addr);
}

std::optional<u32> MemorySystem::Read32OrNullopt(VAddr addr) {
    return Read<std::optional<u32_le>>(impl->current_page_table, addr);
}

std::optional<u32> MemorySystem::Read32OrNullopt(const Kernel::Process& process, VAddr addr) {
    return Read<std::optional<u32_le>>(process.vm_manager.page_table, addr);
}

void MemorySystem::ReadBlock(const Kernel::Process& process, const VAddr src_addr,
                             void* dest_buffer, const std::size_t size) {
    return impl->ReadBlockImpl<false>(process, src_addr, dest_buffer, size);
}

void MemorySystem::ReadBlock(VAddr src_addr, void* dest_buffer, std::size_t size) {
    const auto& process = *impl->system.Kernel().GetCurrentProcess();
    return impl->ReadBlockImpl<false>(process, src_addr, dest_buffer, size);
}

void MemorySystem::Write8(const VAddr addr, const u8 data) {
    Write<u8>(impl->current_page_table, addr, data);
}

void MemorySystem::Write8(const Kernel::Process& process, const VAddr addr, const u8 data) {
    Write<u8>(process.vm_manager.page_table, addr, data);
}

void MemorySystem::Write16(const VAddr addr, const u16 data) {
    Write<u16_le>(impl->current_page_table, addr, data);
}

void MemorySystem::Write16(const Kernel::Process& process, const VAddr addr, const u16 data) {
    Write<u16_le>(process.vm_manager.page_table, addr, data);
}

void MemorySystem::Write32(const VAddr addr, const u32 data) {
    Write<u32_le>(impl->current_page_table, addr, data);
}

void MemorySystem::Write32(const Kernel::Process& process, const VAddr addr, const u32 data) {
    Write<u32_le>(process.vm_manager.page_table, addr, data);
}

void MemorySystem::Write64(const VAddr addr, const u64 data) {
    Write<u64_le>(impl->current_page_table, addr, data);
}

void MemorySystem::Write64(const Kernel::Process& process, const VAddr addr, const u64 data) {
    Write<u64_le>(process.vm_manager.page_table, addr, data);
}

bool MemorySystem::WriteExclusive8(const VAddr addr, const u8 data, const u8 expected) {
    return WriteExclusive<u8>(addr, data, expected);
}

bool MemorySystem::WriteExclusive16(const VAddr addr, const u16 data, const u16 expected) {
    return WriteExclusive<u16_le>(addr, data, expected);
}

bool MemorySystem::WriteExclusive32(const VAddr addr, const u32 data, const u32 expected) {
    return WriteExclusive<u32_le>(addr, data, expected);
}

bool MemorySystem::WriteExclusive64(const VAddr addr, const u64 data, const u64 expected) {
    return WriteExclusive<u64_le>(addr, data, expected);
}

void MemorySystem::WriteBlock(const Kernel::Process& process, const VAddr dest_addr,
                              const void* src_buffer, const std::size_t size) {
    return impl->WriteBlockImpl<false>(process, dest_addr, src_buffer, size);
}

void MemorySystem::WriteBlock(const VAddr dest_addr, const void* src_buffer,
                              const std::size_t size) {
    auto& process = *impl->system.Kernel().GetCurrentProcess();
    return impl->WriteBlockImpl<false>(process, dest_addr, src_buffer, size);
}

void MemorySystem::ZeroBlock(const Kernel::Process& process, const VAddr dest_addr,
                             const std::size_t size) {
    auto& page_table = *process.vm_manager.page_table;
    std::size_t remaining_size = size;
    std::size_t page_index = dest_addr >> CITRA_PAGE_BITS;
    std::size_t page_offset = dest_addr & CITRA_PAGE_MASK;

    while (remaining_size > 0) {
        const std::size_t copy_amount = std::min(CITRA_PAGE_SIZE - page_offset, remaining_size);
        const VAddr current_vaddr =
            static_cast<VAddr>((page_index << CITRA_PAGE_BITS) + page_offset);

        switch (page_table.attributes[page_index]) {
        case PageType::Unmapped: {
            LOG_ERROR(HW_Memory,
                      "unmapped ZeroBlock @ 0x{:08X} (start address = 0x{:08X}, size = {}) at PC "
                      "0x{:08X}",
                      current_vaddr, dest_addr, size, impl->GetPC());
            break;
        }
        case PageType::Memory: {
            DEBUG_ASSERT(page_table.pointers[page_index]);

            u8* dest_ptr = page_table.pointers[page_index] + current_vaddr;
            std::memset(dest_ptr, 0, copy_amount);
            break;
        }
        case PageType::MemoryWatchpoint: {
            auto it = page_table.watchpoint_pages_map.find(page_index);
            ASSERT_MSG(it != page_table.watchpoint_pages_map.end(),
                       "Missing memory for watchpoint page");

            u8* dest_ptr = it->second.memory.GetPtr() + page_offset;
            std::memset(dest_ptr, 0, copy_amount);
            break;
        }
        case PageType::RasterizerCachedMemory:
        case PageType::RasterizerCachedMemoryWatchpoint: {
            RasterizerFlushVirtualRegion(current_vaddr, static_cast<u32>(copy_amount),
                                         FlushMode::Invalidate);
            std::memset(impl->GetPointerForRasterizerCacheRaw(current_vaddr), 0, copy_amount);
            break;
        }
        default:
            UNREACHABLE();
        }

        page_index++;
        page_offset = 0;
        remaining_size -= copy_amount;
    }
}

void MemorySystem::CopyBlock(const Kernel::Process& process, VAddr dest_addr, VAddr src_addr,
                             const std::size_t size) {
    CopyBlock(process, process, dest_addr, src_addr, size);
}

void MemorySystem::CopyBlock(const Kernel::Process& dest_process,
                             const Kernel::Process& src_process, VAddr dest_addr, VAddr src_addr,
                             std::size_t size) {
    auto& page_table = *src_process.vm_manager.page_table;
    std::size_t remaining_size = size;
    std::size_t page_index = src_addr >> CITRA_PAGE_BITS;
    std::size_t page_offset = src_addr & CITRA_PAGE_MASK;

    while (remaining_size > 0) {
        const std::size_t copy_amount = std::min(CITRA_PAGE_SIZE - page_offset, remaining_size);
        const VAddr current_vaddr =
            static_cast<VAddr>((page_index << CITRA_PAGE_BITS) + page_offset);

        switch (page_table.attributes[page_index]) {
        case PageType::Unmapped: {
            LOG_ERROR(HW_Memory,
                      "unmapped CopyBlock @ 0x{:08X} (start address = 0x{:08X}, size = {}) at PC "
                      "0x{:08X}",
                      current_vaddr, src_addr, size, impl->GetPC());
            ZeroBlock(dest_process, dest_addr, copy_amount);
            break;
        }
        case PageType::Memory: {
            DEBUG_ASSERT(page_table.pointers[page_index]);
            const u8* src_ptr = page_table.pointers[page_index] + current_vaddr;
            WriteBlock(dest_process, dest_addr, src_ptr, copy_amount);
            break;
        }
        case PageType::MemoryWatchpoint: {
            auto it = page_table.watchpoint_pages_map.find(page_index);
            ASSERT_MSG(it != page_table.watchpoint_pages_map.end(),
                       "Missing memory for watchpoint page");

            const u8* src_ptr = it->second.memory.GetPtr() + page_offset;
            WriteBlock(dest_process, dest_addr, src_ptr, copy_amount);
            break;
        }
        case PageType::RasterizerCachedMemory:
        case PageType::RasterizerCachedMemoryWatchpoint: {
            RasterizerFlushVirtualRegion(current_vaddr, static_cast<u32>(copy_amount),
                                         FlushMode::Flush);
            WriteBlock(dest_process, dest_addr, impl->GetPointerForRasterizerCacheRaw(current_vaddr),
                       copy_amount);
            break;
        }
        default:
            UNREACHABLE();
        }

        page_index++;
        page_offset = 0;
        dest_addr += static_cast<VAddr>(copy_amount);
        src_addr += static_cast<VAddr>(copy_amount);
        remaining_size -= copy_amount;
    }
}

u32 MemorySystem::GetFCRAMOffset(const u8* pointer) const {
    ASSERT(pointer >= impl->fcram.get() && pointer <= impl->fcram.get() + Memory::FCRAM_N3DS_SIZE);
    return static_cast<u32>(pointer - impl->fcram.get());
}

u8* MemorySystem::GetFCRAMPointer(std::size_t offset) {
    ASSERT(offset <= Memory::FCRAM_N3DS_SIZE);
    return impl->fcram.get() + offset;
}

const u8* MemorySystem::GetFCRAMPointer(std::size_t offset) const {
    ASSERT(offset <= Memory::FCRAM_N3DS_SIZE);
    return impl->fcram.get() + offset;
}

MemoryRef MemorySystem::GetFCRAMRef(std::size_t offset) const {
    ASSERT(offset <= Memory::FCRAM_N3DS_SIZE);
    return MemoryRef(impl->fcram_mem, offset);
}

u8* MemorySystem::GetDspMemory(std::size_t offset) const {
    ASSERT(offset <= Memory::DSP_RAM_SIZE);
    return impl->dsp_ram.get() + offset;
}

} // namespace Memory
