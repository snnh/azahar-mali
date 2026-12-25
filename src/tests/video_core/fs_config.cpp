// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#include <catch2/catch_test_macros.hpp>
#include "video_core/pica/regs_internal.h"
#include "video_core/shader/generator/pica_fs_config.h"

TEST_CASE("FSConfig host scissor disables shader scissor", "[video_core]") {
    Pica::RegsInternal regs{};
    regs.rasterizer.scissor_test.mode.Assign(Pica::RasterizerRegs::ScissorMode::Include);

    const Pica::Shader::FSConfig shader_scissor{regs, false};
    const Pica::Shader::FSConfig host_scissor{regs, false, false, true};

    REQUIRE(shader_scissor.framebuffer.scissor_test_mode.Value() ==
            Pica::RasterizerRegs::ScissorMode::Include);
    REQUIRE(host_scissor.framebuffer.scissor_test_mode.Value() ==
            Pica::RasterizerRegs::ScissorMode::Disabled);
    REQUIRE(shader_scissor.Hash() != host_scissor.Hash());
}

TEST_CASE("FSConfig host scissor keeps exclude mode in shader", "[video_core]") {
    Pica::RegsInternal regs{};
    regs.rasterizer.scissor_test.mode.Assign(Pica::RasterizerRegs::ScissorMode::Exclude);

    const Pica::Shader::FSConfig config{regs, false, false, true};

    REQUIRE(config.framebuffer.scissor_test_mode.Value() ==
            Pica::RasterizerRegs::ScissorMode::Exclude);
}
