// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#include <catch2/catch_test_macros.hpp>
#include <cstring>
#include "common/memory_view.h"

TEST_CASE("common.SharedBacking and AddressSpaceView alias pages", "[common][memory_view]") {
    Common::SharedBacking backing(64 * 1024);
    if (!backing.IsValid()) {
        return; // Host does not support 4 KiB shared memory views.
    }
    REQUIRE(backing.Data() != nullptr);

    const u8 pattern[] = {0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88};
    std::memcpy(backing.Data() + 0x2000, pattern, sizeof(pattern));

    Common::AddressSpaceView view(backing, 64 * 1024, 16 * 1024);
    REQUIRE(view.IsValid());

    // Alias two separate view ranges to the same backing pages.
    REQUIRE(view.Map(0, 0, 16 * 1024));
    REQUIRE(view.Map(16 * 1024, 0, 16 * 1024));

    // The second alias sees the same physical pages.
    REQUIRE(std::memcmp(view.Base() + 16 * 1024 + 0x2000, pattern, sizeof(pattern)) == 0);
    // Writes through either alias are visible in the backing and the other alias.
    view.Base()[0x2001] = 0xAA;
    REQUIRE(backing.Data()[0x2001] == 0xAA);
    REQUIRE(view.Base()[16 * 1024 + 0x2001] == 0xAA);

    // Remapping a range to a different backing offset updates the view.
    REQUIRE(view.Map(0, 0x4000, 4 * 1024));
    backing.Data()[0x4000] = 0x5A;
    REQUIRE(view.Base()[0] == 0x5A);

    // Unmap keeps the backing mapping protected; mapping the same page again must alias it.
    view.Unmap(0, 16 * 1024);
    REQUIRE(view.Map(0, 0, 16 * 1024));
    REQUIRE(view.Base()[0x2001] == 0xAA);
    REQUIRE(backing.Data()[0x2001] == 0xAA);

    // Mapping a different backing offset over a previously mapped page replaces the alias.
    view.Unmap(0, 16 * 1024);
    REQUIRE(view.Map(0, 0x4000, 4 * 1024));
    REQUIRE(view.Base()[0] == 0x5A);

    // Reset makes the whole view inaccessible and forgets mappings; a fresh map works.
    view.Reset();
    REQUIRE(view.Map(8 * 1024, 0x2000, 4 * 1024));
    REQUIRE(view.Base()[8 * 1024] == 0x11);

    view.Unmap(0, 16 * 1024);
    view.Unmap(16 * 1024, 16 * 1024);
}
