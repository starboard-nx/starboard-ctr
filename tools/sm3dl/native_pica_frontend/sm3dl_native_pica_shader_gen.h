#pragma once

#include "sm3dl_native_pica_draw_state.h"
#include "sm3dl_native_pica_texture_interpolation.h"
#include "fast/renderer3ds/pica_affine_uniform_layout.h"
#include "fast/renderer3ds/pica_native_state.h"
#include "sm3dl/renderer/pica_shader_hooks.h"
#include "sm3dl/renderer/pica_shader_source_identity.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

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
    // Precomputed DP4 projection/view/model uniform row layout (computed once
    // on construction so Sample/Prepare/Match/Carry never re-scan ProgramWords).
    bool Dp4LayoutComputed = false;
    bool HasDp4Projection = false;
    bool HasDp4View = false;
    bool HasDp4Model = false;
    bool HasDp4CameraRows = false;
    uint8_t Dp4ProjectionFirstRow = 0U;
    uint8_t Dp4ViewFirstRow = 0U;
    uint8_t Dp4ModelFirstRow = 0U;
    uint8_t Dp4CameraProjStart = 0U;
    uint8_t Dp4CameraViewStart = 0U;
    uint8_t Dp4CameraViewRowCount = 0U;
    std::array<uint64_t, 2> Dp4CameraRowMask{};
    uint64_t InstanceId = NextInstanceId();

    static uint64_t NextInstanceId() noexcept {
        static std::atomic<uint64_t> counter{0U};
        return counter.fetch_add(1U, std::memory_order_relaxed) + 1U;
    }
};

// Scans a PICA vertex program's DP4 chains once and caches projection, view,
// and model uniform row starts + camera row bitmask on the temporal program.
inline void PopulateSm3dlPicaDp4CameraLayout(
    Sm3dlPicaTemporalVertexProgram& program) noexcept {
    program.Dp4LayoutComputed = true;
    program.HasDp4Projection = false;
    program.HasDp4View = false;
    program.HasDp4Model = false;
    program.HasDp4CameraRows = false;
    program.Dp4ProjectionFirstRow = 0U;
    program.Dp4ViewFirstRow = 0U;
    program.Dp4ModelFirstRow = 0U;
    program.Dp4CameraProjStart = 0U;
    program.Dp4CameraViewStart = 0U;
    program.Dp4CameraViewRowCount = 0U;
    program.Dp4CameraRowMask = {};
    if (!program.ProgramWords || program.ProgramWords->size() < 4U) {
        return;
    }
    const uint8_t posReg = program.OutputSemantics[0][0];
    if (posReg >= 16U || program.OutputSemantics[1][0] != posReg ||
        program.OutputSemantics[2][0] != posReg ||
        program.OutputSemantics[3][0] != posReg) {
        return;
    }
    const auto& words = *program.ProgramWords;
    const auto matchDp4Run = [&](size_t at, uint32_t count, bool checkDest,
                                 uint32_t expectedDest, uint32_t& outDest,
                                 uint32_t& outSrc2,
                                 size_t& outFirstRow) noexcept -> bool {
        if (at + count > words.size()) {
            return false;
        }
        const uint32_t w0 = words[at];
        if ((w0 >> 26U) != 0x02U || ((w0 >> 19U) & 3U) != 0U) {
            return false;
        }
        const uint32_t dest = (w0 >> 21U) & 0x1FU;
        if (checkDest && dest != expectedDest) {
            return false;
        }
        const uint32_t src2 = (w0 >> 7U) & 0x1FU;
        uint32_t src1s[4]{};
        uint32_t minSrc1 = 0xFFU;
        uint32_t matched = 0U;
        uint32_t gap = 0U;
        constexpr uint32_t kMaxGap = 4U;
        for (size_t pos = at; pos < words.size() && matched < count; ++pos) {
            const uint32_t wi = words[pos];
            const uint32_t op = wi >> 26U;
            if (op == 0x02U && ((wi >> 19U) & 3U) == 0U &&
                ((wi >> 21U) & 0x1FU) == dest && ((wi >> 7U) & 0x1FU) == src2) {
                const uint32_t s1 = (wi >> 12U) & 0x7FU;
                if (s1 < 0x20U) {
                    return false;
                }
                src1s[matched++] = s1;
                if (s1 < minSrc1) {
                    minSrc1 = s1;
                }
                gap = 0U;
                continue;
            }
            if (matched == 0U || ++gap > kMaxGap) {
                return false;
            }
            if (op >= 0x20U && op <= 0x2FU) {
                if (op == 0x21U) {
                    continue;
                }
                return false;
            }
            uint32_t iDest = 0xFFU;
            if (op >= 0x30U) {
                iDest = (wi >> 24U) & 0x1FU;
            } else if (op != 0x12U && op != 0x0EU && op != 0x0FU) {
                iDest = (wi >> 21U) & 0x1FU;
            }
            if (iDest == src2 || iDest == dest) {
                return false;
            }
        }
        if (matched != count || minSrc1 - 0x20U + count > 96U) {
            return false;
        }
        uint32_t mask = 0U;
        for (uint32_t i = 0U; i < count; ++i) {
            const uint32_t off = src1s[i] - minSrc1;
            if (off >= count) {
                return false;
            }
            mask |= (1U << off);
        }
        if (mask != ((1U << count) - 1U)) {
            return false;
        }
        outDest = dest;
        outSrc2 = src2;
        outFirstRow = static_cast<size_t>(minSrc1 - 0x20U);
        return true;
    };
    struct Dp4Run {
        uint32_t Dest = 0U;
        uint32_t Src2 = 0U;
        size_t FirstRow = 0U;
        size_t WordIndex = 0U;
    };
    Dp4Run tempCandidate{};
    bool hasTempCandidate = false;
    Dp4Run projRun{};
    const auto movesTempToPos = [&](uint32_t reg, size_t startAt) noexcept -> bool {
        for (size_t k = startAt; k < words.size(); ++k) {
            const uint32_t w = words[k];
            if ((w >> 26U) == 0x13U && ((w >> 21U) & 0x1FU) == posReg &&
                ((w >> 12U) & 0x7FU) == reg) {
                return true;
            }
        }
        return false;
    };
    for (size_t at = 0U; at + 4U <= words.size(); ++at) {
        uint32_t dest = 0U;
        uint32_t src2 = 0U;
        size_t firstRow = 0U;
        if (!matchDp4Run(at, 4U, false, 0U, dest, src2, firstRow)) {
            continue;
        }
        if (dest == posReg) {
            projRun = {dest, src2, firstRow, at};
            program.Dp4ProjectionFirstRow = static_cast<uint8_t>(firstRow);
            program.HasDp4Projection = true;
            break;
        }
        if (dest >= 0x10U && !hasTempCandidate && movesTempToPos(dest, at + 4U)) {
            tempCandidate = {dest, src2, firstRow, at};
            hasTempCandidate = true;
        }
    }
    if (!program.HasDp4Projection && hasTempCandidate) {
        projRun = tempCandidate;
        program.Dp4ProjectionFirstRow = static_cast<uint8_t>(tempCandidate.FirstRow);
        program.HasDp4Projection = true;
    }
    if (!program.HasDp4Projection || projRun.Src2 < 0x10U) {
        return;
    }
    Dp4Run viewRun{};
    const size_t scanLimit = projRun.WordIndex;
    for (size_t at = 0U; at + 3U <= scanLimit; ++at) {
        uint32_t dest = 0U;
        uint32_t src2 = 0U;
        size_t firstRow = 0U;
        if (matchDp4Run(at, 3U, true, projRun.Src2, dest, src2, firstRow)) {
            viewRun = {dest, src2, firstRow, at};
            program.Dp4ViewFirstRow = static_cast<uint8_t>(firstRow);
            program.HasDp4View = true;
            break;
        }
    }
    if (program.HasDp4View && viewRun.Src2 >= 0x10U) {
        for (size_t at = 0U; at + 3U <= viewRun.WordIndex; ++at) {
            uint32_t dest = 0U;
            uint32_t src2 = 0U;
            size_t firstRow = 0U;
            if (matchDp4Run(at, 3U, true, viewRun.Src2, dest, src2, firstRow)) {
                program.Dp4ModelFirstRow = static_cast<uint8_t>(firstRow);
                program.HasDp4Model = true;
                break;
            }
        }
    }
    if (program.HasDp4Projection && program.HasDp4View) {
        program.HasDp4CameraRows = true;
        program.Dp4CameraProjStart = program.Dp4ProjectionFirstRow;
        program.Dp4CameraViewStart = program.Dp4ViewFirstRow;
        program.Dp4CameraViewRowCount = 3U;
        const auto markRow = [&](size_t row) noexcept {
            if (row < 96U) {
                program.Dp4CameraRowMask[row >> 6U] |= uint64_t{1} << (row & 63U);
            }
        };
        for (size_t r = 0U; r < 4U; ++r) {
            markRow(static_cast<size_t>(program.Dp4CameraProjStart) + r);
        }
        for (size_t r = 0U; r < 3U; ++r) {
            markRow(static_cast<size_t>(program.Dp4CameraViewStart) + r);
        }
    }
}

struct Sm3dlPicaVertexProgramStats {
    uint16_t UsedBoolMask = 0U;
    bool UsesAddressRegister = false;
    uint32_t CodeWords = 0U;
};

struct Sm3dlPicaVertexShaderGenOptions {
    bool RequireTranslatedProgram = false;
    bool BuildTemporalSources = true;
    bool BuildTemporalProgram = true;
    bool CanonicalizeNormalQuaternion = false;
    bool BiasTexcoordVForTopDownFlip = false;
    bool PositionOnly = false;
    std::optional<uint16_t> SpecializedBoolMask = std::nullopt;
    bool FastVertexMul = false;
    bool SlicePositionOnly = false;
    bool EmitInvariantPosition = false;
};

struct Sm3dlPicaVertexBlueprintGenOptions {
    bool PositionOnly = false;
    std::optional<uint16_t> SpecializedBoolMask = std::nullopt;
    bool FastVertexMul = false;
    bool SlicePositionOnly = false;
    bool EmitInvariantPosition = false;
};

struct Sm3dlPicaVertexShaderBlueprint {
    uint64_t BaseStateKey = 0U;
    uint16_t BaseDialectFlags = 0U;
    bool CanonicalizeNormquat = false;
    bool BiasTexcoordV = false;
    uint32_t VertexMainOffset = 0U;
    uint32_t OutputMask = 0U;
    std::array<uint32_t, 7> OutputMapRegisters{};
    std::vector<uint32_t> ProgramWords;
    std::vector<uint32_t> SwizzleWords;
    Sm3dlPicaVertexProgramStats Stats{};
};

[[nodiscard]] inline uint64_t DeriveSm3dlPicaBoolSpecializedVertexStateKey(
    uint64_t baseStateKey, uint16_t effectiveBoolMask) noexcept {
    uint64_t key = baseStateKey ^ 0x424F4F4C53504543ULL;
    key ^= static_cast<uint64_t>(effectiveBoolMask) * 0x9E3779B97F4A7C15ULL;
    key ^= key >> 30U;
    key *= 0xBF58476D1CE4E5B9ULL;
    key ^= key >> 27U;
    return key == 0U ? 1U : key;
}

struct Sm3dlPicaGeneratedVertexShader {
    Sm3dlPicaGeneratedVertexShader()
        : Uniforms(),
          StateKey(0),
          PrewarmedDkshKey(0),
          PrewarmedUsedUniformBytes(0),
          DialectFlags(0),
          PositionOnlyStateKey(0),
          PositionOnlyPrewarmedDkshKey(0),
          PositionOnlyPrewarmedUsedUniformBytes(0),
          PositionOnlyDialectFlags(0),
          UsedBoolMask(0),
          UsesAddressRegister(false),
          CodeWords(0),
          PrimaryColorAlphaProvenance(),
          SourceIdentity(),
          PositionOnlySourceIdentity(),
          Source(),
          TemporalProgram(),
          Blueprint() {}
    explicit Sm3dlPicaGeneratedVertexShader(Sm3dlPicaUninitializedTag tag) noexcept
        : Uniforms(tag),
          PrewarmedDkshKey(0),
          PrewarmedUsedUniformBytes(0),
          DialectFlags(0),
          PositionOnlyStateKey(0),
          PositionOnlyPrewarmedDkshKey(0),
          PositionOnlyPrewarmedUsedUniformBytes(0),
          PositionOnlyDialectFlags(0),
          UsedBoolMask(0),
          UsesAddressRegister(false),
          CodeWords(0),
          PrimaryColorAlphaProvenance(),
          SourceIdentity(
              Sm3dl::Renderer::PicaShaderSourceIdentity::UninitializedTag{}),
          PositionOnlySourceIdentity(
              Sm3dl::Renderer::PicaShaderSourceIdentity::UninitializedTag{}) {}
    Sm3dlPicaVertexUniformState Uniforms;
    uint64_t StateKey;
    uint64_t PrewarmedDkshKey;
    uint32_t PrewarmedUsedUniformBytes;
    uint16_t DialectFlags;
    uint64_t PositionOnlyStateKey;
    uint64_t PositionOnlyPrewarmedDkshKey;
    uint32_t PositionOnlyPrewarmedUsedUniformBytes;
    uint16_t PositionOnlyDialectFlags;
    uint16_t UsedBoolMask;
    bool UsesAddressRegister;
    uint32_t CodeWords;
    Fast::Renderer3ds::PicaPrimaryColorAlphaProvenance PrimaryColorAlphaProvenance;
    Sm3dl::Renderer::PicaShaderSourceIdentity SourceIdentity;
    Sm3dl::Renderer::PicaShaderSourceIdentity PositionOnlySourceIdentity;
    std::string Source;
    std::shared_ptr<const Sm3dlPicaTemporalVertexProgram>
        TemporalProgram;
    std::shared_ptr<const Sm3dlPicaVertexShaderBlueprint>
        Blueprint;
};

[[nodiscard]] Sm3dlPicaVertexProgramStats AnalyzeSm3dlPicaVertexProgramStats(
    const Sm3dlPicaDrawPacket& packet,
    uint32_t mainOffset) noexcept;

// Canonicalizes a 16-bit vertex shader boolean uniform mask against the
// reachable control flow from `mainOffset`: clears both unused bool bits and
// any bool bits that are only tested inside branches never reached under
// `rawMask` (e.g. inner IFU/CALLU/JMPU gated by a false outer bool).
[[nodiscard]] uint16_t CanonicalizeSm3dlPicaVertexBoolMask(
    std::span<const uint32_t> programWords,
    uint32_t mainOffset,
    uint16_t rawMask,
    uint16_t usedBoolMaskFallback = 0xFFFFU) noexcept;

[[nodiscard]] inline uint16_t CanonicalizeSm3dlPicaVertexBoolMask(
    const Sm3dlPicaVertexShaderBlueprint& blueprint,
    uint16_t rawMask) noexcept {
    return CanonicalizeSm3dlPicaVertexBoolMask(
        blueprint.ProgramWords, blueprint.VertexMainOffset, rawMask,
        blueprint.Stats.UsedBoolMask);
}

[[nodiscard]] inline uint16_t CanonicalizeSm3dlPicaVertexBoolMask(
    const Sm3dlPicaDrawPacket& packet,
    uint32_t mainOffset,
    uint16_t rawMask,
    uint16_t usedBoolMaskFallback = 0xFFFFU) noexcept {
    const size_t progWords = std::min<size_t>(
        packet.VertexShader.ProgramWordCount, packet.VertexShader.Program.size());
    return CanonicalizeSm3dlPicaVertexBoolMask(
        std::span<const uint32_t>(packet.VertexShader.Program.data(), progWords),
        mainOffset, rawMask, usedBoolMaskFallback);
}

[[nodiscard]] std::shared_ptr<const Sm3dlPicaVertexShaderBlueprint>
BuildSm3dlPicaVertexShaderBlueprint(
    const Sm3dlPicaDrawPacket& packet,
    const Sm3dlPicaDecodedDrawState& state,
    uint64_t baseStateKey,
    uint16_t baseDialectFlags,
    bool canonicalizeNormalQuaternion,
    bool biasTexcoordV = false);

uint64_t ComputeSm3dlPicaVertexShaderStateKey(
    const Sm3dlPicaDrawPacket& packet,
    bool canonicalizeNormalQuaternion = false,
    bool biasTexcoordV = false);

void PopulateSm3dlPicaVertexUniformState(
    const Sm3dlPicaDrawPacket& packet,
    Sm3dlPicaVertexUniformState& uniforms,
    int32_t flipViewport = -1,
    uint32_t* nonZeroFloatPageMask = nullptr,
    bool prevFloatPageMaskValid = false,
    uint32_t usedUniformBytes = 0U) noexcept;

Sm3dlPicaVertexUniformState BuildSm3dlPicaVertexUniformState(
    const Sm3dlPicaDrawPacket& packet);

bool GenerateSm3dlPicaVertexShader(
    const Sm3dlPicaDrawPacket& packet,
    const Sm3dlPicaDecodedDrawState& state,
    Sm3dlPicaGeneratedVertexShader& shader,
    const Sm3dlPicaVertexShaderGenOptions& options,
    std::string* error = nullptr);

bool GenerateSm3dlPicaVertexShaderFromBlueprint(
    const Sm3dlPicaVertexShaderBlueprint& blueprint,
    const Sm3dlPicaVertexBlueprintGenOptions& options,
    Sm3dlPicaGeneratedVertexShader& shader,
    std::string* error = nullptr);

bool GenerateSm3dlPicaVertexShaderFromBlueprint(
    const Sm3dlPicaVertexShaderBlueprint& blueprint,
    bool positionOnly,
    std::optional<uint16_t> specializedBoolMask,
    Sm3dlPicaGeneratedVertexShader& shader,
    std::string* error = nullptr);

bool GenerateSm3dlPicaVertexShader(
    const Sm3dlPicaDrawPacket& packet,
    const Sm3dlPicaDecodedDrawState& state,
    Sm3dlPicaGeneratedVertexShader& shader,
    std::string* error = nullptr,
    bool requireTranslatedProgram = false,
    bool buildTemporalSources = true,
    bool buildTemporalProgram = true,
    bool canonicalizeNormalQuaternion = false,
    bool biasTexcoordV = false);

// Strips the optional bottom-up texcoord V boundary bias lines from a
// generated canonical GLSL 4.50 vertex shader to recover the exact unbiased
// source for zero-wait OTA fallback against older shader packs.
// Returns an empty string when no texcoord V bias line is present.
[[nodiscard]] inline std::string BuildSm3dlPicaUnbiasedTexcoordVVertexFallbackSource(
    std::string_view biasedGlsl) {
    static constexpr std::array<std::string_view, 3> kLines{{
        "    pica_texcoord0.y += 3.0517578125e-5;\n",
        "    pica_texcoord1.y += 3.0517578125e-5;\n",
        "    pica_texcoord2.y += 3.0517578125e-5;\n",
    }};
    std::string out(biasedGlsl);
    bool removed = false;
    for (const std::string_view line : kLines) {
        const size_t pos = out.find(line);
        if (pos != std::string::npos) {
            out.erase(pos, line.size());
            removed = true;
        }
    }
    return removed ? out : std::string{};
}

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
