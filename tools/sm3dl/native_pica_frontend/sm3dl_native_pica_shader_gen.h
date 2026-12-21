#pragma once

#include "sm3dl_native_pica_draw_state.h"
#include "sm3dl_native_pica_texture_interpolation.h"
#include "fast/renderer3ds/pica_affine_uniform_layout.h"
#include "sm3dl/renderer/pica_shader_hooks.h"
#include "sm3dl/renderer/pica_shader_source_identity.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <string>

namespace Sm3dlNativeGame {

struct Sm3dlPicaVertexUniformState {
    Sm3dlPicaVertexUniformState()
        : BooleanMask(0), FlipViewport(-1), PaddingZero(0), Integers{}, Floats{} {}
    explicit Sm3dlPicaVertexUniformState(Sm3dlPicaUninitializedTag) noexcept {}
    uint32_t BooleanMask;
    // Matches Fast::Sm3dl::kPicaPackedVertexFlipViewportOffset when 0 or 1;
    // -1 marks an unset/custom state so WithSm3dlPicaVulkanDrawView packs it.
    int32_t FlipViewport;
    uint64_t PaddingZero;
    std::array<std::array<uint32_t, 4>, 4> Integers;
    std::array<std::array<float, 4>, 96> Floats;
};

struct Sm3dlPicaTemporalVertexProgram {
    Sm3dl::Renderer::PicaVertexShaderHookLayout Hooks;
    Fast::Renderer3ds::PicaAffineUniformLayout AffineLayout;
    Sm3dlCmbTextureCoordinates CmbTextureCoordinates{};
    std::string PreviousRegisterState;
    std::string PreviousMainBody;
    // The program multiplies a vector by the rows c86-c89 (DP4): on titles
    // whose model shaders keep the projection there (NW4C: Super Mario 3D
    // Land) this is a program of the 3D scene. Their 2D layer programs
    // (layout panes, text) keep discrete data in uniforms: a glyph's
    // rectangle in the font texture, matrix indices.
    bool UsesWorldProjectionRows = false;
    // Facts about the code reachable from the entry point (diagnostics and
    // the in-between sampler): a dot product with a view row c90-c92, MOVA
    // (uniforms read through an index), the instruction count, the entry.
    bool UsesViewRows = false;
    bool UsesAddressRegister = false;
    uint32_t ReachableWords = 0;
    uint32_t MainOffset = 0;
    // The uploaded program words (one copy per cached vertex shader): the
    // in-between sampler works out from them, the entry point and a draw's
    // boolean uniforms which float uniform rows the draw reads. A captured
    // draw carries all 96 rows, also the ones another draw left behind.
    std::shared_ptr<const std::vector<uint32_t>> ProgramWords;
    // Swizzle descriptor table and output semantic mapping (semantic 0..23 ->
    // {outputReg, component}, or {0xff, 0xff} when unmapped) for CPU-evaluated
    // periodic texture-translation analysis of non-CMB vertex programs.
    std::shared_ptr<const std::vector<uint32_t>> SwizzleWords;
    std::array<std::array<uint8_t, 2>, 24> OutputSemantics{{
        {0xffU, 0xffU}, {0xffU, 0xffU}, {0xffU, 0xffU}, {0xffU, 0xffU},
        {0xffU, 0xffU}, {0xffU, 0xffU}, {0xffU, 0xffU}, {0xffU, 0xffU},
        {0xffU, 0xffU}, {0xffU, 0xffU}, {0xffU, 0xffU}, {0xffU, 0xffU},
        {0xffU, 0xffU}, {0xffU, 0xffU}, {0xffU, 0xffU}, {0xffU, 0xffU},
        {0xffU, 0xffU}, {0xffU, 0xffU}, {0xffU, 0xffU}, {0xffU, 0xffU},
        {0xffU, 0xffU}, {0xffU, 0xffU}, {0xffU, 0xffU}, {0xffU, 0xffU},
    }};
    uint64_t InstanceId = NextInstanceId();

    static uint64_t NextInstanceId() noexcept {
        static std::atomic<uint64_t> counter{0U};
        return counter.fetch_add(1U, std::memory_order_relaxed) + 1U;
    }
};

struct Sm3dlPicaGeneratedVertexShader {
    Sm3dlPicaGeneratedVertexShader()
        : Uniforms(),
          StateKey(0),
          SourceIdentity(),
          Source(),
          TemporalProgram() {}
    explicit Sm3dlPicaGeneratedVertexShader(Sm3dlPicaUninitializedTag tag) noexcept
        : Uniforms(tag),
          SourceIdentity(
              Sm3dl::Renderer::PicaShaderSourceIdentity::UninitializedTag{}) {}
    Sm3dlPicaVertexUniformState Uniforms;
    uint64_t StateKey;
    Sm3dl::Renderer::PicaShaderSourceIdentity SourceIdentity;
    std::string Source;
    std::shared_ptr<const Sm3dlPicaTemporalVertexProgram>
        TemporalProgram;
};

uint64_t ComputeSm3dlPicaVertexShaderStateKey(
    const Sm3dlPicaDrawPacket& packet);

void PopulateSm3dlPicaVertexUniformState(
    const Sm3dlPicaDrawPacket& packet,
    Sm3dlPicaVertexUniformState& uniforms,
    int32_t flipViewport = -1,
    uint32_t* nonZeroFloatPageMask = nullptr,
    bool prevFloatPageMaskValid = false) noexcept;

Sm3dlPicaVertexUniformState BuildSm3dlPicaVertexUniformState(
    const Sm3dlPicaDrawPacket& packet);

bool GenerateSm3dlPicaVertexShader(
    const Sm3dlPicaDrawPacket& packet,
    const Sm3dlPicaDecodedDrawState& state,
    Sm3dlPicaGeneratedVertexShader& shader,
    std::string* error = nullptr,
    bool requireTranslatedProgram = false,
    bool buildTemporalSources = true,
    bool buildTemporalProgram = true);

} // namespace Sm3dlNativeGame
