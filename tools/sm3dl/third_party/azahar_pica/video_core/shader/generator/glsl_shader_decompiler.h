// Copyright 2017 Citra Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the license.txt file included.

#pragma once

#include <functional>
#include <optional>
#include <string>
#include "video_core/pica/shader_setup.h"

namespace Pica::Shader::Generator::GLSL {

using RegGetter = std::function<std::string(u32)>;

struct DecompileOptions {
    bool sanitize_mul = true;
    std::optional<u16> specialized_bool_mask = std::nullopt;
    // When true, compute backward liveness over the full program's CFG from
    // `live_output_mask` (bit = out_reg * 4 + comp) and omit dead instructions
    // and dead AlwaysReturn control-flow regions. May-be-inf / sanitize_mul
    // decisions are ALWAYS computed on the full unsliced program first so
    // surviving instructions stay bit-identical to the unsliced shader.
    bool slice_outputs = false;
    u64 live_output_mask = ~u64{0};
};

std::string DecompileProgram(const Pica::ProgramCode& program_code,
                             const Pica::SwizzleData& swizzle_data, u32 main_offset,
                             const RegGetter& inputreg_getter, const RegGetter& outputreg_getter,
                             const DecompileOptions& options);

std::string DecompileProgram(const Pica::ProgramCode& program_code,
                             const Pica::SwizzleData& swizzle_data, u32 main_offset,
                             const RegGetter& inputreg_getter, const RegGetter& outputreg_getter,
                             bool sanitize_mul,
                             std::optional<u16> specialized_bool_mask = std::nullopt);

} // namespace Pica::Shader::Generator::GLSL
