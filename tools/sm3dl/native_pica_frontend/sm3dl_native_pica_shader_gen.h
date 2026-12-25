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
        : BooleanMask(0),
          FlipViewport(-1),
          CanonicalizeNormquat(0),
          PaddingZero(0),
          Integers{},
          Floats{} {}
    explicit Sm3dlPicaVertexUniformState(Sm3dlPicaUninitializedTag) noexcept {}
    uint32_t BooleanMask;
    // Matches Fast::Sm3dl::kPicaPackedVertexFlipViewportOffset when 0 or 1;
    // -1 marks an unset/custom state so WithSm3dlPicaVulkanDrawView packs it.
    int32_t FlipViewport;
    // Matches Fast::Sm3dl::kPicaPackedVertexCanonicalizeNormquatOffset when 0 or 1.
    int32_t CanonicalizeNormquat;
    uint32_t PaddingZero;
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
          PrewarmedDkshKey(0),
          PrewarmedUsedUniformBytes(0),
          DialectFlags(0),
          SourceIdentity(),
          Source(),
          TemporalProgram() {}
    explicit Sm3dlPicaGeneratedVertexShader(Sm3dlPicaUninitializedTag tag) noexcept
        : Uniforms(tag),
          PrewarmedDkshKey(0),
          PrewarmedUsedUniformBytes(0),
          DialectFlags(0),
          SourceIdentity(
              Sm3dl::Renderer::PicaShaderSourceIdentity::UninitializedTag{}) {}
    Sm3dlPicaVertexUniformState Uniforms;
    uint64_t StateKey;
    uint64_t PrewarmedDkshKey;
    uint32_t PrewarmedUsedUniformBytes;
    uint16_t DialectFlags;
    Sm3dl::Renderer::PicaShaderSourceIdentity SourceIdentity;
    std::string Source;
    std::shared_ptr<const Sm3dlPicaTemporalVertexProgram>
        TemporalProgram;
};

uint64_t ComputeSm3dlPicaVertexShaderStateKey(
    const Sm3dlPicaDrawPacket& packet,
    bool canonicalizeNormalQuaternion = false);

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
    bool buildTemporalProgram = true,
    bool canonicalizeNormalQuaternion = false);

// Strips the optional normal-quaternion canonicalization uniform and block
// from a generated canonical GLSL 4.50 vertex shader to recover the exact
// pre-canonicalization vertex shader source (used as a zero-wait OTA fallback
// when an older precompiled shader pack only holds non-canonicalized shaders).
// Returns an empty string when the shader did not emit canonicalize_normquat.
[[nodiscard]] inline std::string BuildSm3dlPicaNonCanonicalizedVertexFallbackSource(
    std::string_view canonicalizedGlsl) {
    constexpr std::string_view kUniformDecl = "    int canonicalize_normquat;\n";
    constexpr std::string_view kBlock =
        "    if (uniforms.canonicalize_normquat != 0) {\n"
        "        float pica_nq_len2 = dot(pica_normquat, pica_normquat);\n"
        "        vec4 pica_nq = (pica_nq_len2 > 1.0e-12) ? (pica_normquat * inversesqrt(pica_nq_len2)) : vec4(0.0, 0.0, 0.0, 1.0);\n"
        "        vec3 pica_n = vec3(\n"
        "            2.0 * (pica_nq.x * pica_nq.z + pica_nq.w * pica_nq.y),\n"
        "            2.0 * (pica_nq.y * pica_nq.z - pica_nq.w * pica_nq.x),\n"
        "            1.0 - 2.0 * (pica_nq.x * pica_nq.x + pica_nq.y * pica_nq.y));\n"
        "        float pica_nz = max(pica_n.z, -0.999);\n"
        "        pica_normquat = normalize(vec4(-pica_n.y, pica_n.x, 0.0, 1.0 + pica_nz));\n"
        "    }\n";
    const size_t declPos = canonicalizedGlsl.find(kUniformDecl);
    if (declPos == std::string_view::npos) {
        return {};
    }
    const size_t blockPos = canonicalizedGlsl.find(kBlock, declPos + kUniformDecl.size());
    if (blockPos == std::string_view::npos) {
        return {};
    }
    std::string fallback;
    fallback.reserve(canonicalizedGlsl.size() - kUniformDecl.size() - kBlock.size());
    fallback.append(canonicalizedGlsl.substr(0U, declPos));
    fallback.append(canonicalizedGlsl.substr(declPos + kUniformDecl.size(),
                                             blockPos - (declPos + kUniformDecl.size())));
    fallback.append(canonicalizedGlsl.substr(blockPos + kBlock.size()));
    return fallback;
}

} // namespace Sm3dlNativeGame
