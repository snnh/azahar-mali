// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#pragma once

#include <atomic>
#include <cstddef>
#include <unordered_set>
#include "common/common_types.h"

namespace Vulkan {

struct FragmentCacheStats {
    // Populate during PL load, then keep read-only while shader workers run.
    std::unordered_set<u64> missing_ids;
    std::size_t skipped_pipelines{};
    std::atomic_size_t compiled{};
    std::atomic_size_t compiled_missing{};

    void RecordMissing(u64 id) {
        ++skipped_pipelines;
        missing_ids.insert(id);
    }

    // Called once per successfully created runtime FS module, not per draw.
    void RecordCompile(u64 id) {
        compiled.fetch_add(1, std::memory_order_relaxed);
        if (missing_ids.contains(id)) {
            compiled_missing.fetch_add(1, std::memory_order_relaxed);
        }
    }
};

} // namespace Vulkan
