#pragma once

// Package 5 of the deko3d backend (docs/DEKO3D_PROGRESSO.md): render targets,
// pipeline state, display transfers and the scanout, as plain decisions free
// of deko3d so the host checks them (sm3dl_deko3d_backend_tests). The console
// side (gfx_deko3d.cpp, gfx_deko3d_pica_targets.cpp) turns them into
// DkImage/Dk*State and command-buffer calls.
//
// Every rule mirrors the GL backend (gfx_opengl_pica.cpp): the target key,
// the PICA fill decode, the scaled viewport/scissor edges, the cull state,
// the display-transfer extents and the scanout placement. The enum values
// returned here are the deko3d ones (DkCompareOp, DkStencilOp, DkLogicOp,
// DkBlendOp, DkBlendFactor, DkPrimitive); gfx_deko3d.cpp static_asserts them.

#include "fast/backends/gfx_pica_raw_texture_copy.h"
#include "fast/renderer3ds/pica_native_state.h"
#include "fast/renderer3ds/pica_render_backend.h"
#include "fast/renderer3ds/pica_vertex_geometry.h"
#include "fast/sm3dl/pica_uniform_layout.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace Fast::Deko3d {

// ---- enum values (deko3d.h) -------------------------------------------------

[[nodiscard]] constexpr uint8_t DekoCompareOp(Renderer3ds::PicaCompareFunction compare) noexcept {
    using C = Renderer3ds::PicaCompareFunction;
    switch (compare) {
        case C::Never: return 1U;          // DkCompareOp_Never
        case C::Less: return 2U;           // DkCompareOp_Less
        case C::Equal: return 3U;          // DkCompareOp_Equal
        case C::LessOrEqual: return 4U;    // DkCompareOp_Lequal
        case C::Greater: return 5U;        // DkCompareOp_Greater
        case C::NotEqual: return 6U;       // DkCompareOp_NotEqual
        case C::GreaterOrEqual: return 7U; // DkCompareOp_Gequal
        case C::Always: break;
    }
    return 8U; // DkCompareOp_Always
}

[[nodiscard]] constexpr uint8_t DekoStencilOp(Renderer3ds::PicaStencilAction action) noexcept {
    using A = Renderer3ds::PicaStencilAction;
    switch (action) {
        case A::Keep: return 1U;
        case A::Zero: return 2U;
        case A::Replace: return 3U;
        case A::Increment: return 4U;
        case A::Decrement: return 5U;
        case A::Invert: return 6U;
        case A::IncrementWrap: return 7U;
        case A::DecrementWrap: return 8U;
    }
    return 1U;
}

// DkLogicOp follows GL's order (Clear, And, AndReverse, Copy, AndInverted,
// NoOp, Xor, Or, Nor, Equivalent, Invert, OrReverse, CopyInverted,
// OrInverted, Nand, Set); the PICA enum does not.
[[nodiscard]] constexpr uint8_t DekoLogicOp(Renderer3ds::PicaLogicOperation operation) noexcept {
    using L = Renderer3ds::PicaLogicOperation;
    switch (operation) {
        case L::Clear: return 0U;
        case L::And: return 1U;
        case L::AndReverse: return 2U;
        case L::Copy: return 3U;
        case L::AndInverted: return 4U;
        case L::NoOp: return 5U;
        case L::Xor: return 6U;
        case L::Or: return 7U;
        case L::Nor: return 8U;
        case L::Equivalent: return 9U;
        case L::Invert: return 10U;
        case L::OrReverse: return 11U;
        case L::CopyInverted: return 12U;
        case L::OrInverted: return 13U;
        case L::Nand: return 14U;
        case L::Set: return 15U;
    }
    return 3U;
}
constexpr uint8_t kDekoLogicOpCopy = 3U;

[[nodiscard]] constexpr uint8_t DekoBlendOp(Renderer3ds::NativeBlendEquation equation) noexcept {
    using E = Renderer3ds::NativeBlendEquation;
    switch (equation) {
        case E::Add: return 1U;
        case E::Subtract: return 2U;
        case E::ReverseSubtract: return 3U;
        case E::Min: return 4U;
        case E::Max: return 5U;
    }
    return 1U;
}

[[nodiscard]] constexpr uint8_t DekoBlendFactor(Renderer3ds::NativeBlendFactor factor) noexcept {
    using F = Renderer3ds::NativeBlendFactor;
    switch (factor) {
        case F::Zero: return 1U;
        case F::One: return 2U;
        case F::SourceColor: return 3U;
        case F::OneMinusSourceColor: return 4U;
        case F::SourceAlpha: return 5U;
        case F::OneMinusSourceAlpha: return 6U;
        case F::DestAlpha: return 7U;
        case F::OneMinusDestAlpha: return 8U;
        case F::DestColor: return 9U;
        case F::OneMinusDestColor: return 10U;
        case F::SourceAlphaSaturate: return 11U;
        case F::ConstantColor: return 1U | 0x20U;
        case F::OneMinusConstantColor: return 2U | 0x20U;
        case F::ConstantAlpha: return 3U | 0x20U;
        case F::OneMinusConstantAlpha: return 4U | 0x20U;
    }
    return 2U;
}

[[nodiscard]] constexpr uint8_t DekoPrimitive(Renderer3ds::PicaTopology topology) noexcept {
    using T = Renderer3ds::PicaTopology;
    switch (topology) {
        case T::TriangleStrip: return 5U; // DkPrimitive_TriangleStrip
        case T::TriangleFan: return 6U;   // DkPrimitive_TriangleFan
        case T::TriangleList:
        case T::GeometryShader: break;
    }
    return 4U; // DkPrimitive_Triangles
}

// ---- output merger (GPU lean: fold identity / no-op blend & logic ops) ------

struct PicaOutputMergerPlan {
    uint8_t ColorMask = 0;
    bool BlendEnable = false;
    uint8_t LogicOp = kDekoLogicOpCopy;
    bool UsesConstantColor = false;
    // A fragment whose alpha is exactly zero leaves the colour target as it
    // is: source colour times SourceAlpha is zero, the destination factor is
    // one (One, or OneMinusSourceAlpha at alpha zero), and the same holds for
    // the alpha channel when it is written. With no depth write and no
    // stencil test such a fragment changes nothing at all, so it may be
    // dropped by the fixed-function alpha test before the blend reads and
    // writes the target (config/deko3d_alpha_zero_drop).
    bool AlphaZeroKeepsDestination = false;
};

[[nodiscard]] constexpr bool PicaBlendFactorUsesConstant(Renderer3ds::NativeBlendFactor factor) noexcept {
    using F = Renderer3ds::NativeBlendFactor;
    return factor == F::ConstantColor || factor == F::OneMinusConstantColor || factor == F::ConstantAlpha ||
           factor == F::OneMinusConstantAlpha;
}

// On PICA colorbuffer formats without an alpha channel (1=RGB8, 3=RGB565),
// destination alpha is always 1.0 in hardware even though backends back the
// target with RGBA8_Unorm. Remap DestAlpha -> One and OneMinusDestAlpha -> Zero.
[[nodiscard]] constexpr Renderer3ds::NativeBlendFactor ResolvePicaBlendFactorForColorFormat(
    Renderer3ds::NativeBlendFactor factor, uint8_t framebufferColorFormat) noexcept {
    if (framebufferColorFormat != 1U && framebufferColorFormat != 3U) {
        return factor;
    }
    using F = Renderer3ds::NativeBlendFactor;
    if (factor == F::DestAlpha) {
        return F::One;
    }
    if (factor == F::OneMinusDestAlpha) {
        return F::Zero;
    }
    return factor;
}

[[nodiscard]] constexpr PicaOutputMergerPlan PlanPicaOutputMerger(
    const Renderer3ds::NativeBlendState& blend, Renderer3ds::PicaLogicOperation logicOperation,
    uint8_t colorWriteMask, uint8_t framebufferColorFormat = 0U) noexcept {
    using E = Renderer3ds::NativeBlendEquation;
    using F = Renderer3ds::NativeBlendFactor;
    PicaOutputMergerPlan plan;
    const uint8_t mask = static_cast<uint8_t>(colorWriteMask & 0xFU);
    if (mask == 0U) {
        return plan;
    }
    if (blend.Enabled) {
        const F srcRgb = ResolvePicaBlendFactorForColorFormat(blend.SourceRgb, framebufferColorFormat);
        const F dstRgb = ResolvePicaBlendFactorForColorFormat(blend.DestRgb, framebufferColorFormat);
        const F srcAlpha = ResolvePicaBlendFactorForColorFormat(blend.SourceAlpha, framebufferColorFormat);
        const F dstAlpha = ResolvePicaBlendFactorForColorFormat(blend.DestAlpha, framebufferColorFormat);
        const bool keepsDestination = blend.EquationRgb == E::Add && blend.EquationAlpha == E::Add &&
                                      srcRgb == F::Zero && dstRgb == F::One &&
                                      srcAlpha == F::Zero && dstAlpha == F::One;
        if (keepsDestination) {
            return plan;
        }
        const bool identity = blend.EquationRgb == E::Add && blend.EquationAlpha == E::Add &&
                              srcRgb == F::One && dstRgb == F::Zero &&
                              srcAlpha == F::One && dstAlpha == F::Zero;
        plan.ColorMask = mask;
        if (!identity) {
            plan.BlendEnable = true;
            plan.UsesConstantColor = PicaBlendFactorUsesConstant(srcRgb) ||
                                     PicaBlendFactorUsesConstant(dstRgb) ||
                                     PicaBlendFactorUsesConstant(srcAlpha) ||
                                     PicaBlendFactorUsesConstant(dstAlpha);
            plan.AlphaZeroKeepsDestination =
                blend.EquationRgb == E::Add && blend.EquationAlpha == E::Add && srcRgb == F::SourceAlpha &&
                (dstRgb == F::One || dstRgb == F::OneMinusSourceAlpha) &&
                ((mask & 0x8U) == 0U || dstAlpha == F::One || dstAlpha == F::OneMinusSourceAlpha);
        }
        return plan;
    }
    if (logicOperation == Renderer3ds::PicaLogicOperation::NoOp) {
        return plan;
    }
    plan.ColorMask = mask;
    plan.LogicOp = DekoLogicOp(logicOperation);
    return plan;
}

// ---- provably constant-zero-alpha whole-draw skip --------------------------

// Statically proves through PICA TEV stages 0..5 whether the final fragment
// output alpha is unconditionally exact 0.0 for EVERY fragment. Conservative:
// returns false on any unknown source, operand, combiner operation, Dot3_RGBA
// alpha overwrite, or non-constant channel value.
[[nodiscard]] inline bool IsPicaTevAlphaProvablyZero(
    const Renderer3ds::PicaTevProgram& program,
    const std::array<std::array<float, 4>, 6>& tevConstants,
    const std::array<float, 4>& combinerBufferColor) noexcept {
    enum class ConstScalar : uint8_t { Unknown = 0U, Zero = 1U, One = 2U };
    const auto classifyFloat = [](float v) noexcept -> ConstScalar {
        if (!std::isfinite(v)) {
            return ConstScalar::Unknown;
        }
        if (v == 0.0F) {
            return ConstScalar::Zero;
        }
        if (v == 1.0F) {
            return ConstScalar::One;
        }
        return ConstScalar::Unknown;
    };
    const auto invertScalar = [](ConstScalar v) noexcept -> ConstScalar {
        if (v == ConstScalar::Zero) {
            return ConstScalar::One;
        }
        if (v == ConstScalar::One) {
            return ConstScalar::Zero;
        }
        return ConstScalar::Unknown;
    };

    // PICA hardware initializes combiner_buffer = vec4(0.0), next_combiner_buffer
    // = combiner_buffer_color, and previous = vec4(0.0) before stage 0.
    std::array<ConstScalar, 4> buffer{
        ConstScalar::Zero, ConstScalar::Zero, ConstScalar::Zero, ConstScalar::Zero};
    std::array<ConstScalar, 4> nextBuffer{
        classifyFloat(combinerBufferColor[0]), classifyFloat(combinerBufferColor[1]),
        classifyFloat(combinerBufferColor[2]), classifyFloat(combinerBufferColor[3])};
    ConstScalar prevAlpha = ConstScalar::Zero;

    for (size_t stage = 0U; stage < program.Stages.size(); ++stage) {
        const auto& words = program.Stages[stage];
        const uint32_t colorOp = words[2] & 0xFU;
        const uint32_t alphaOp = (words[2] >> 16U) & 0xFU;

        if (colorOp == 7U) {
            // Dot3_RGBA writes the RGB dot product into alpha too.
            prevAlpha = ConstScalar::Unknown;
        } else {
            uint32_t activeInputs = 0U;
            switch (alphaOp) {
                case 0U: activeInputs = 1U; break;                         // Replace
                case 1U: case 2U: case 3U: case 5U: activeInputs = 2U; break; // Modulate, Add, AddSigned, Subtract
                case 4U: case 8U: case 9U: activeInputs = 3U; break;       // Interpolate, MultiplyAdd, AddMult
                default: activeInputs = 0U; break;
            }
            if (activeInputs == 0U) {
                prevAlpha = ConstScalar::Unknown;
            } else {
                std::array<ConstScalar, 3> a{
                    ConstScalar::Unknown, ConstScalar::Unknown, ConstScalar::Unknown};
                for (uint32_t input = 0U; input < activeInputs; ++input) {
                    uint32_t src = (words[0] >> (16U + input * 4U)) & 0xFU;
                    // Native stage-0 PREVIOUS aliases source C for inputs A and B.
                    if (stage == 0U && input < 2U && src == 15U) {
                        src = (words[0] >> 24U) & 0xFU;
                    }
                    const uint32_t operand = (words[1] >> (12U + input * 4U)) & 7U;
                    const size_t channel =
                        operand < 2U ? 3U : (operand < 4U ? 0U : (operand < 6U ? 1U : 2U));
                    ConstScalar base = ConstScalar::Unknown;
                    if (src == 14U) {
                        base = classifyFloat(tevConstants[stage][channel]);
                    } else if (src == 13U) {
                        base = buffer[channel];
                    } else if (src == 15U) {
                        if (stage == 0U) {
                            base = ConstScalar::Zero;
                        } else if (channel == 3U) {
                            base = prevAlpha;
                        }
                    }
                    a[input] = ((operand & 1U) != 0U) ? invertScalar(base) : base;
                }

                ConstScalar out = ConstScalar::Unknown;
                switch (alphaOp) {
                    case 0U: // Replace(a0)
                        out = a[0];
                        break;
                    case 1U: // Modulate(a0 * a1)
                        if (a[0] == ConstScalar::Zero || a[1] == ConstScalar::Zero) {
                            out = ConstScalar::Zero;
                        } else if (a[0] == ConstScalar::One && a[1] == ConstScalar::One) {
                            out = ConstScalar::One;
                        }
                        break;
                    case 2U: // Add(clamp(a0 + a1, 0, 1))
                    case 3U: // AddSigned(clamp(a0 + a1 - 0.5, 0, 1))
                        if (a[0] == ConstScalar::Zero && a[1] == ConstScalar::Zero) {
                            out = ConstScalar::Zero;
                        } else if (alphaOp == 2U && (a[0] == ConstScalar::One || a[1] == ConstScalar::One)) {
                            out = ConstScalar::One;
                        } else if (alphaOp == 3U && a[0] == ConstScalar::One && a[1] == ConstScalar::One) {
                            out = ConstScalar::One;
                        }
                        break;
                    case 4U: // Interpolate(mix(a1, a0, a2) = a1*(1-a2) + a0*a2)
                        if ((a[0] == ConstScalar::Zero && a[1] == ConstScalar::Zero) ||
                            (a[2] == ConstScalar::Zero && a[1] == ConstScalar::Zero) ||
                            (a[2] == ConstScalar::One && a[0] == ConstScalar::Zero)) {
                            out = ConstScalar::Zero;
                        } else if ((a[0] == ConstScalar::One && a[1] == ConstScalar::One) ||
                                   (a[2] == ConstScalar::Zero && a[1] == ConstScalar::One) ||
                                   (a[2] == ConstScalar::One && a[0] == ConstScalar::One)) {
                            out = ConstScalar::One;
                        }
                        break;
                    case 5U: // Subtract(clamp(a0 - a1, 0, 1)); all PICA TEV inputs >= 0
                        if (a[0] == ConstScalar::Zero) {
                            out = ConstScalar::Zero;
                        } else if (a[0] == ConstScalar::One && a[1] == ConstScalar::Zero) {
                            out = ConstScalar::One;
                        }
                        break;
                    case 8U: { // MultiplyAdd(clamp(a0 * a1 + a2, 0, 1))
                        const bool abZero = (a[0] == ConstScalar::Zero || a[1] == ConstScalar::Zero);
                        const bool abOne = (a[0] == ConstScalar::One && a[1] == ConstScalar::One);
                        if (abZero && a[2] == ConstScalar::Zero) {
                            out = ConstScalar::Zero;
                        } else if (abOne || a[2] == ConstScalar::One) {
                            out = ConstScalar::One;
                        }
                        break;
                    }
                    case 9U: { // AddMult(min(a0 + a1, 1) * a2)
                        const bool abZero = (a[0] == ConstScalar::Zero && a[1] == ConstScalar::Zero);
                        const bool abOne = (a[0] == ConstScalar::One || a[1] == ConstScalar::One);
                        if (abZero || a[2] == ConstScalar::Zero) {
                            out = ConstScalar::Zero;
                        } else if (abOne && a[2] == ConstScalar::One) {
                            out = ConstScalar::One;
                        }
                        break;
                    }
                    default:
                        break;
                }
                // Scale factor (1x, 2x, 4x) preserves both exact 0.0 and clamped 1.0.
                prevAlpha = out;
            }
        }

        // Buffer updates become visible one stage later than PREVIOUS.
        buffer = nextBuffer;
        if (stage < 4U) {
            if ((program.Control[0] & (1U << (8U + stage))) != 0U) {
                nextBuffer[0] = ConstScalar::Unknown;
                nextBuffer[1] = ConstScalar::Unknown;
                nextBuffer[2] = ConstScalar::Unknown;
            }
            if ((program.Control[0] & (1U << (12U + stage))) != 0U) {
                nextBuffer[3] = prevAlpha;
            }
        }
    }
    return prevAlpha == ConstScalar::Zero;
}

// True when a blended PICA draw writes neither depth nor stencil, leaves every
// enabled color channel equal to its destination value whenever srcA == 0, has
// no side-effect fragment mode or synthetic overlay pass, and its TEV alpha
// chain statically evaluates to exact 0.0 for every fragment.
[[nodiscard]] inline bool IsPicaDrawProvablyAlphaZeroNoOp(
    const PicaOutputMergerPlan& merger, bool depthWriteEnabled, bool stencilWrites,
    uint8_t fragmentOperationMode, bool glyphOutlineActive, bool bottomScrimActive,
    const Renderer3ds::PicaTevProgram& program,
    const std::array<std::array<float, 4>, 6>& tevConstants,
    const std::array<float, 4>& combinerBufferColor) noexcept {
    if (merger.ColorMask == 0U || !merger.BlendEnable || !merger.AlphaZeroKeepsDestination ||
        depthWriteEnabled || stencilWrites || fragmentOperationMode != 0U ||
        glyphOutlineActive || bottomScrimActive) {
        return false;
    }
    return IsPicaTevAlphaProvablyZero(program, tevConstants, combinerBufferColor);
}

[[nodiscard]] inline bool IsPicaDrawProvablyAlphaZeroNoOp(
    const PicaOutputMergerPlan& merger, bool depthWriteEnabled, bool stencilWrites,
    uint8_t fragmentOperationMode, bool glyphOutlineActive, bool bottomScrimActive,
    const Renderer3ds::PicaTevProgram& program,
    std::span<const uint8_t> fragmentUniformBytes) noexcept {
    if (merger.ColorMask == 0U || !merger.BlendEnable || !merger.AlphaZeroKeepsDestination ||
        depthWriteEnabled || stencilWrites || fragmentOperationMode != 0U ||
        glyphOutlineActive || bottomScrimActive) {
        return false;
    }
    constexpr size_t kMinBytes =
        Sm3dl::kPicaPackedFragmentCombinerBufferOffset + Sm3dl::kPicaPackedVec4Bytes;
    if (fragmentUniformBytes.size() < kMinBytes) {
        return false;
    }
    std::array<std::array<float, 4>, 6> tevConstants{};
    std::array<float, 4> combinerBufferColor{};
    std::memcpy(tevConstants.data(),
                fragmentUniformBytes.data() + Sm3dl::kPicaPackedFragmentTevConstantsOffset,
                sizeof(tevConstants));
    std::memcpy(combinerBufferColor.data(),
                fragmentUniformBytes.data() + Sm3dl::kPicaPackedFragmentCombinerBufferOffset,
                sizeof(combinerBufferColor));
    return IsPicaTevAlphaProvablyZero(program, tevConstants, combinerBufferColor);
}

// ---- exact conservative alpha-test outcome & opaque-texture Early-Z folding -

enum class PicaAlphaTestOutcome : uint8_t {
    Dynamic = 0U,
    AlwaysPass = 1U,
    AlwaysFail = 2U,
};

enum class PicaAlphaTestProofKind : uint8_t {
    None = 0U,
    Trivial = 1U,      // Proved from compare op + reference alone
    TevConstant = 2U,  // Proved through TEV constants/buffer without texture opacity
    TevOpaqueTex = 3U, // Proved through TEV using at least one provably opaque texture unit
};

struct PicaAlphaTestEvaluation {
    PicaAlphaTestOutcome Outcome = PicaAlphaTestOutcome::Dynamic;
    PicaAlphaTestProofKind Proof = PicaAlphaTestProofKind::None;
    bool UsedOpaqueTexture = false;

    bool operator==(const PicaAlphaTestEvaluation&) const = default;
};

struct PicaAlphaByteRange {
    int16_t MinByte = 0;
    int16_t MaxByte = 255;

    bool operator==(const PicaAlphaByteRange&) const = default;
};

// True when a sampled texture unit is provably guaranteed to sample alpha == 255
// for every UV coordinate. Conservative on border wrap (requires border alpha
// byte == 255) and rejects unsupported wrap modes (matches MapPicaWrap).
[[nodiscard]] constexpr bool IsPicaSampledTextureAlphaOpaque(
    bool textureOpaqueAlpha, uint8_t nativeWrapS, uint8_t nativeWrapT,
    uint32_t borderColor) noexcept {
    if (!textureOpaqueAlpha) {
        return false;
    }
    const auto wrapSafe = [&](uint8_t wrap) noexcept -> bool {
        switch (wrap) {
            case 0U: // ClampToEdge
            case 2U: // Repeat
            case 3U: // MirroredRepeat
            case 6U: // Repeat alias
            case 7U: // Repeat alias
                return true;
            case 1U: // ClampToBorder
            case 5U: // ClampToBorder alias
                return ((borderColor >> 24U) & 0xFFU) == 255U;
            default:
                return false;
        }
    };
    return wrapSafe(nativeWrapS) && wrapSafe(nativeWrapT);
}

// Parity with sm3dl_switch_shader_precompile.cpp:3431 and Sm3dlPicaCanUseRopAlphaTest:
// precompiled shipping shader packs contain the ropAlphaTestHandled=true
// (early_fragment_tests, no discard) variant for Less/LEqual/Greater/GEqual
// when FragmentOperationMode == 0 and GlyphOutline == 0.
[[nodiscard]] constexpr bool CanPicaAlphaTestUsePrecompiledRopVariant(
    bool alphaTestEnabled, Renderer3ds::PicaCompareFunction alphaCompare,
    uint8_t fragmentOperationMode, float glyphOutline) noexcept {
    using C = Renderer3ds::PicaCompareFunction;
    if (!alphaTestEnabled || fragmentOperationMode != 0U || glyphOutline > 0.0F) {
        return false;
    }
    return alphaCompare == C::Less || alphaCompare == C::LessOrEqual ||
           alphaCompare == C::Greater || alphaCompare == C::GreaterOrEqual;
}

[[nodiscard]] constexpr PicaAlphaTestOutcome ClassifyPicaAlphaRangeCompare(
    Renderer3ds::PicaCompareFunction alphaCompare, uint8_t alphaReference,
    PicaAlphaByteRange range) noexcept {
    using C = Renderer3ds::PicaCompareFunction;
    const int lo = std::clamp<int>(range.MinByte, 0, 255);
    const int hi = std::clamp<int>(range.MaxByte, lo, 255);
    const int ref = static_cast<int>(alphaReference);
    switch (alphaCompare) {
        case C::Never:
            return PicaAlphaTestOutcome::AlwaysFail;
        case C::Always:
            return PicaAlphaTestOutcome::AlwaysPass;
        case C::Equal:
            if (lo == hi && lo == ref) {
                return PicaAlphaTestOutcome::AlwaysPass;
            }
            if (ref < lo || ref > hi) {
                return PicaAlphaTestOutcome::AlwaysFail;
            }
            return PicaAlphaTestOutcome::Dynamic;
        case C::NotEqual:
            if (ref < lo || ref > hi) {
                return PicaAlphaTestOutcome::AlwaysPass;
            }
            if (lo == hi && lo == ref) {
                return PicaAlphaTestOutcome::AlwaysFail;
            }
            return PicaAlphaTestOutcome::Dynamic;
        case C::Less:
            if (hi < ref) {
                return PicaAlphaTestOutcome::AlwaysPass;
            }
            if (lo >= ref) {
                return PicaAlphaTestOutcome::AlwaysFail;
            }
            return PicaAlphaTestOutcome::Dynamic;
        case C::LessOrEqual:
            if (hi <= ref) {
                return PicaAlphaTestOutcome::AlwaysPass;
            }
            if (lo > ref) {
                return PicaAlphaTestOutcome::AlwaysFail;
            }
            return PicaAlphaTestOutcome::Dynamic;
        case C::Greater:
            if (lo > ref) {
                return PicaAlphaTestOutcome::AlwaysPass;
            }
            if (hi <= ref) {
                return PicaAlphaTestOutcome::AlwaysFail;
            }
            return PicaAlphaTestOutcome::Dynamic;
        case C::GreaterOrEqual:
            if (lo >= ref) {
                return PicaAlphaTestOutcome::AlwaysPass;
            }
            if (hi < ref) {
                return PicaAlphaTestOutcome::AlwaysFail;
            }
            return PicaAlphaTestOutcome::Dynamic;
    }
    return PicaAlphaTestOutcome::Dynamic;
}

// Conservative interval evaluation of the 6 PICA TEV alpha stages in integer
// byte space [0, 255]. Exact [0, 0] and [255, 255] propagate without slack;
// Returns true iff any active TEV alpha combiner input reads `targetSrc`'s alpha
// channel (channel == 3), matching EvaluatePicaTevAlphaRange's stage 0 Prev remap.
[[nodiscard]] inline bool PicaTevAlphaReadsSource(
    const Renderer3ds::PicaTevProgram& program, uint32_t targetSrc) noexcept {
    for (size_t stage = 0U; stage < program.Stages.size(); ++stage) {
        const auto& words = program.Stages[stage];
        const uint32_t colorOp = words[2] & 0xFU;
        if (colorOp == 7U) {
            continue;
        }
        const uint32_t alphaOp = (words[2] >> 16U) & 0xFU;
        uint32_t activeInputs = 0U;
        switch (alphaOp) {
            case 0U: activeInputs = 1U; break;
            case 1U: case 2U: case 3U: case 5U: activeInputs = 2U; break;
            case 4U: case 8U: case 9U: activeInputs = 3U; break;
            default: activeInputs = 0U; break;
        }
        for (uint32_t input = 0U; input < activeInputs; ++input) {
            uint32_t src = (words[0] >> (16U + input * 4U)) & 0xFU;
            if (stage == 0U && input < 2U && src == 15U) {
                src = (words[0] >> 24U) & 0xFU;
            }
            const uint32_t operand = (words[1] >> (12U + input * 4U)) & 7U;
            if (src == targetSrc && operand < 2U) {
                return true;
            }
        }
    }
    return false;
}

// Returns true iff TEV alpha reads at least one texture unit's alpha channel
// (sources 3..5) and every texture unit read by TEV alpha is provably opaque.
[[nodiscard]] inline bool PicaTevAlphaAllReadTexturesOpaque(
    const Renderer3ds::PicaTevProgram& program,
    const std::array<bool, 3>& textureOpaqueAlpha) noexcept {
    bool readAny = false;
    for (uint32_t slot = 0U; slot < 3U; ++slot) {
        if (!PicaTevAlphaReadsSource(program, 3U + slot)) {
            continue;
        }
        readAny = true;
        if (!textureOpaqueAlpha[slot]) {
            return false;
        }
    }
    return readAny;
}

// Conservative alpha byte range of FragmentPrimaryColor.a (TEV src 1):
//  - lighting disabled -> primary_fragment_color == vec4(0.0) -> {0, 0}
//  - lighting enabled && (fresnelSel & 1) == 0 -> primary_fragment_color.a == 1.0 -> {254, 255}
//  - otherwise -> unknown {0, 255}
[[nodiscard]] constexpr PicaAlphaByteRange ComputePicaFragmentPrimaryAlphaRange(
    bool fragmentLightingEnabled, uint8_t fresnelSelector) noexcept {
    if (!fragmentLightingEnabled) {
        return PicaAlphaByteRange{0, 0};
    }
    if ((fresnelSelector & 1U) == 0U) {
        return PicaAlphaByteRange{254, 255};
    }
    return PicaAlphaByteRange{0, 255};
}

// Conservative alpha byte range of FragmentSecondaryColor.a (TEV src 2):
//  - lighting disabled -> secondary_fragment_color == vec4(0.0) -> {0, 0}
//  - lighting enabled && (fresnelSel & 2) == 0 -> pica_specular_sum.a stays 1.0 -> {254, 255}
//  - otherwise -> unknown {0, 255}
[[nodiscard]] constexpr PicaAlphaByteRange ComputePicaFragmentSecondaryAlphaRange(
    bool fragmentLightingEnabled, uint8_t fresnelSelector) noexcept {
    if (!fragmentLightingEnabled) {
        return PicaAlphaByteRange{0, 0};
    }
    if ((fresnelSelector & 2U) == 0U) {
        return PicaAlphaByteRange{254, 255};
    }
    return PicaAlphaByteRange{0, 255};
}

// Reads a single float uniform c[row][comp] directly from the draw's packed
// std140 PicaVertexUniforms buffer. Returns false if out of bounds or non-finite.
[[nodiscard]] inline bool ReadPicaVertexUniformFloat(
    std::span<const uint8_t> vertexUniformBytes, uint8_t row, uint8_t comp,
    float& valueOut) noexcept {
    if (row >= 96U || comp >= 4U) {
        return false;
    }
    const size_t offset =
        Sm3dl::kPicaPackedVertexFloatOffset +
        static_cast<size_t>(row) * Sm3dl::kPicaPackedVec4Bytes +
        static_cast<size_t>(comp) * sizeof(float);
    if (offset + sizeof(float) > vertexUniformBytes.size()) {
        return false;
    }
    float v = 0.0F;
    std::memcpy(&v, vertexUniformBytes.data() + offset, sizeof(float));
    if (!std::isfinite(v)) {
        return false;
    }
    valueOut = v;
    return true;
}

// Computes the exact minimum |decoded_float| across all elements of a vertex
// attribute component, strictly mirroring FillDkVertexInputState's unnormalized
// conversion (Uscaled / Sscaled / Float). Returns 0.0F conservatively on any
// missing component, zero/invalid stride, out-of-bounds offset, or non-finite float.
[[nodiscard]] inline float ComputePicaVertexAttributeComponentMinAbs(
    std::span<const uint8_t> bytes, uint16_t byteStride, bool perInstance,
    Renderer3ds::PicaVertexFormat format, uint8_t componentCount,
    uint16_t byteOffset, uint8_t componentIndex,
    bool* allNonNegativeOut = nullptr) noexcept {
    if (allNonNegativeOut != nullptr) {
        *allNonNegativeOut = false;
    }
    if (componentCount == 0U || componentCount > 4U ||
        componentIndex >= componentCount || bytes.empty()) {
        return 0.0F;
    }
    size_t elemBytes = 0U;
    switch (format) {
        case Renderer3ds::PicaVertexFormat::SignedByte:
        case Renderer3ds::PicaVertexFormat::UnsignedByte:
            elemBytes = 1U;
            break;
        case Renderer3ds::PicaVertexFormat::SignedShort:
            elemBytes = 2U;
            break;
        case Renderer3ds::PicaVertexFormat::Float:
            elemBytes = 4U;
            break;
        default:
            return 0.0F;
    }
    const size_t compOffset =
        static_cast<size_t>(byteOffset) + static_cast<size_t>(componentIndex) * elemBytes;
    if (compOffset + elemBytes > bytes.size()) {
        return 0.0F;
    }
    size_t count = 1U;
    size_t stride = 0U;
    if (!perInstance) {
        if (byteStride == 0U || compOffset + elemBytes > byteStride ||
            (bytes.size() % byteStride) != 0U) {
            return 0.0F;
        }
        count = bytes.size() / byteStride;
        if (count == 0U) {
            return 0.0F;
        }
        stride = byteStride;
    }
    const uint8_t* ptr = bytes.data() + compOffset;
    switch (format) {
        case Renderer3ds::PicaVertexFormat::UnsignedByte: {
            uint8_t minVal = 255U;
            for (size_t i = 0U; i < count; ++i, ptr += stride) {
                const uint8_t v = *ptr;
                if (v < minVal) {
                    minVal = v;
                    if (minVal == 0U) {
                        if (allNonNegativeOut != nullptr) {
                            *allNonNegativeOut = true;
                        }
                        return 0.0F;
                    }
                }
            }
            if (allNonNegativeOut != nullptr) {
                *allNonNegativeOut = true;
            }
            return static_cast<float>(minVal);
        }
        case Renderer3ds::PicaVertexFormat::SignedByte: {
            uint8_t minAbs = 128U;
            bool allNonNeg = true;
            for (size_t i = 0U; i < count; ++i, ptr += stride) {
                const int8_t s = static_cast<int8_t>(*ptr);
                if (s < 0) {
                    allNonNeg = false;
                }
                const uint8_t a = s < 0 ? static_cast<uint8_t>(-static_cast<int>(s))
                                        : static_cast<uint8_t>(s);
                if (a < minAbs) {
                    minAbs = a;
                    if (minAbs == 0U) {
                        return 0.0F;
                    }
                }
            }
            if (allNonNegativeOut != nullptr) {
                *allNonNegativeOut = allNonNeg;
            }
            return static_cast<float>(minAbs);
        }
        case Renderer3ds::PicaVertexFormat::SignedShort: {
            uint16_t minAbs = 32768U;
            bool allNonNeg = true;
            for (size_t i = 0U; i < count; ++i, ptr += stride) {
                int16_t s = 0;
                std::memcpy(&s, ptr, sizeof(int16_t));
                if (s < 0) {
                    allNonNeg = false;
                }
                const uint16_t a = s < 0 ? static_cast<uint16_t>(-static_cast<int>(s))
                                         : static_cast<uint16_t>(s);
                if (a < minAbs) {
                    minAbs = a;
                    if (minAbs == 0U) {
                        return 0.0F;
                    }
                }
            }
            if (allNonNegativeOut != nullptr) {
                *allNonNegativeOut = allNonNeg;
            }
            return static_cast<float>(minAbs);
        }
        case Renderer3ds::PicaVertexFormat::Float: {
            bool haveMin = false;
            float minAbs = 0.0F;
            bool allNonNeg = true;
            for (size_t i = 0U; i < count; ++i, ptr += stride) {
                float v = 0.0F;
                std::memcpy(&v, ptr, sizeof(float));
                if (!std::isfinite(v)) {
                    return 0.0F;
                }
                if (v < 0.0F) {
                    allNonNeg = false;
                }
                const float a = std::abs(v);
                if (!haveMin || a < minAbs) {
                    minAbs = a;
                    haveMin = true;
                    if (minAbs == 0.0F) {
                        return 0.0F;
                    }
                }
            }
            if (haveMin && allNonNegativeOut != nullptr) {
                *allNonNegativeOut = allNonNeg;
            }
            return haveMin ? minAbs : 0.0F;
        }
        default:
            return 0.0F;
    }
}

// Evaluates all recorded pure-uniform CMP guards against the live draw
// VertexUniformBytes. Returns false (fail-closed) if any guard fails, reads
// out-of-range, or observes a non-finite float.
[[nodiscard]] inline bool EvaluatePicaPrimaryColorAlphaGuards(
    const Renderer3ds::PicaPrimaryColorAlphaProvenance& provenance,
    std::span<const uint8_t> vertexUniformBytes) noexcept {
    if (provenance.GuardCount == 0U) {
        return true;
    }
    if (provenance.GuardCount > Renderer3ds::kPicaPrimaryColorAlphaMaxGuards) {
        return false;
    }
    for (uint8_t i = 0U; i < provenance.GuardCount; ++i) {
        const auto& g = provenance.Guards[i];
        float a = 0.0F;
        float b = 0.0F;
        if (!ReadPicaVertexUniformFloat(vertexUniformBytes, g.RowA, g.CompA, a) ||
            !ReadPicaVertexUniformFloat(vertexUniformBytes, g.RowB, g.CompB, b)) {
            return false;
        }
        if ((g.Flags & 1U) != 0U) {
            a = -a;
        }
        if ((g.Flags & 2U) != 0U) {
            b = -b;
        }
        bool cmpResult = false;
        switch (g.CmpOp) {
            case 0U: cmpResult = (a == b); break;
            case 1U: cmpResult = (a != b); break;
            case 2U: cmpResult = (a < b); break;
            case 3U: cmpResult = (a <= b); break;
            case 4U: cmpResult = (a > b); break;
            case 5U: cmpResult = (a >= b); break;
            case 6U:
            case 7U: cmpResult = true; break;
            default: return false;
        }
        const bool expectTrue = (g.Flags & 4U) != 0U;
        if (cmpResult != expectTrue) {
            return false;
        }
    }
    return true;
}

// Evaluates PrimaryColor.a byte range from static vertex-shader provenance,
// exact draw VertexUniformBytes, and optional vertex-attribute minimum |value|.
// Returns {254, 255} (safe against truncation int(a * 255.0)) when provably
// opaque, or {0, 255} conservatively otherwise.
[[nodiscard]] inline PicaAlphaByteRange EvaluatePicaPrimaryColorAlphaRange(
    const Renderer3ds::PicaPrimaryColorAlphaProvenance& provenance,
    std::span<const uint8_t> vertexUniformBytes,
    bool hasVertexInputMinAbs, float vertexInputMinAbs,
    bool vertexInputAllNonNegative = true,
    bool hasTerm1InputMinAbs = false, float term1InputMinAbs = 0.0F,
    bool term1InputAllNonNegative = true) noexcept {
    static constexpr PicaAlphaByteRange kUnknown{0, 255};
    static constexpr PicaAlphaByteRange kOpaquePrimary{254, 255};
    using Kind = Renderer3ds::PicaPrimaryColorAlphaKind;

    struct TermEval {
        bool ProvenOpaque = false;
        bool ProvenFinite = false;
    };
    const auto evalSimpleTerm = [&](Kind kind, uint8_t uRow, uint8_t uComp,
                                    uint8_t u2Row, uint8_t u2Comp,
                                    bool hasIn, float inMinAbs, bool inNonNeg,
                                    bool requirePositive) noexcept -> TermEval {
        switch (kind) {
            case Kind::Uniform: {
                float u = 0.0F;
                if (!ReadPicaVertexUniformFloat(vertexUniformBytes, uRow, uComp, u)) {
                    return {};
                }
                const bool ok = requirePositive ? (u >= 0.999F) : (std::abs(u) >= 1.0F);
                return {ok, true};
            }
            case Kind::Input: {
                if (!hasIn || !std::isfinite(inMinAbs)) {
                    return {};
                }
                // Note: minAbs > 0 guarantees ComputePicaVertexAttributeComponentMinAbs
                // scanned every element without early-exit and verified all floats finite.
                const bool finite = inMinAbs > 0.0F;
                const bool ok = finite && (!requirePositive || inNonNeg) && inMinAbs >= 1.0F;
                return {ok, finite};
            }
            case Kind::InputTimesUniform: {
                float u = 0.0F;
                if (!hasIn || !std::isfinite(inMinAbs) || inMinAbs <= 0.0F ||
                    !ReadPicaVertexUniformFloat(vertexUniformBytes, uRow, uComp, u)) {
                    return {};
                }
                const double mag =
                    static_cast<double>(inMinAbs) * std::abs(static_cast<double>(u));
                const bool finite = std::isfinite(mag);
                const bool signOk = !requirePositive || (inNonNeg && u > 0.0F);
                return {finite && signOk && mag >= 0.999, finite};
            }
            case Kind::UniformTimesUniform: {
                float u1 = 0.0F;
                float u2 = 0.0F;
                if (!ReadPicaVertexUniformFloat(vertexUniformBytes, uRow, uComp, u1) ||
                    !ReadPicaVertexUniformFloat(vertexUniformBytes, u2Row, u2Comp, u2)) {
                    return {};
                }
                const float prodF = std::abs(u1) * std::abs(u2);
                const double prod =
                    std::abs(static_cast<double>(u1)) * std::abs(static_cast<double>(u2));
                const bool finite = std::isfinite(prodF);
                const bool positive = (u1 > 0.0F && u2 > 0.0F) || (u1 < 0.0F && u2 < 0.0F);
                const bool signOk = !requirePositive || positive;
                return {finite && signOk && prod >= 0.999, finite};
            }
            case Kind::InputTimesTwoUniforms: {
                float u1 = 0.0F;
                float u2 = 0.0F;
                if (!hasIn || !std::isfinite(inMinAbs) || inMinAbs <= 0.0F ||
                    !ReadPicaVertexUniformFloat(vertexUniformBytes, uRow, uComp, u1) ||
                    !ReadPicaVertexUniformFloat(vertexUniformBytes, u2Row, u2Comp, u2)) {
                    return {};
                }
                const float uProdF = std::abs(u1) * std::abs(u2);
                const double prod = static_cast<double>(inMinAbs) *
                                    std::abs(static_cast<double>(u1)) *
                                    std::abs(static_cast<double>(u2));
                const bool finite = std::isfinite(uProdF) && std::isfinite(prod);
                const bool uPositive = (u1 > 0.0F && u2 > 0.0F) || (u1 < 0.0F && u2 < 0.0F);
                const bool signOk = !requirePositive || (inNonNeg && uPositive);
                return {finite && signOk && u1 != 0.0F && u2 != 0.0F && prod >= 0.999, finite};
            }
            default:
                return {};
        }
    };

    if (provenance.Kind == Kind::Unmapped) {
        return kOpaquePrimary;
    }
    if (provenance.Kind == Kind::Unknown) {
        return kUnknown;
    }
    if (!EvaluatePicaPrimaryColorAlphaGuards(provenance, vertexUniformBytes)) {
        return kUnknown;
    }
    if (provenance.HasFloorUniform) {
        float uFloor = 0.0F;
        if (!ReadPicaVertexUniformFloat(vertexUniformBytes, provenance.FloorUniformRow,
                                        provenance.FloorUniformComp, uFloor)) {
            return kUnknown;
        }
    }
    if (provenance.HasCeilUniform) {
        float uCeil = 0.0F;
        if (!ReadPicaVertexUniformFloat(vertexUniformBytes, provenance.CeilUniformRow,
                                        provenance.CeilUniformComp, uCeil) ||
            uCeil < 0.999F) {
            return kUnknown;
        }
    }
    if (provenance.Kind == Kind::UniformSum || provenance.Kind == Kind::InputTimesUniformSum) {
        if (provenance.SumTermCount == 0U ||
            provenance.SumTermCount > Renderer3ds::kPicaPrimaryColorAlphaMaxSumTerms) {
            return kUnknown;
        }
        double sum = 0.0;
        for (uint8_t i = 0U; i < provenance.SumTermCount; ++i) {
            const auto& term = provenance.SumTerms[i];
            float u0 = 0.0F;
            if (!ReadPicaVertexUniformFloat(vertexUniformBytes, term.Row0, term.Comp0, u0)) {
                return kUnknown;
            }
            double termVal = static_cast<double>(u0);
            if ((term.Comp1 & 0x80U) != 0U) {
                float u1 = 0.0F;
                if (!ReadPicaVertexUniformFloat(vertexUniformBytes, term.Row1,
                                                static_cast<uint8_t>(term.Comp1 & 3U), u1)) {
                    return kUnknown;
                }
                const float prodF = u0 * u1;
                if (!std::isfinite(prodF)) {
                    return kUnknown;
                }
                termVal = static_cast<double>(u0) * static_cast<double>(u1);
            }
            sum += termVal;
            if (!std::isfinite(sum) || !std::isfinite(static_cast<float>(sum))) {
                return kUnknown;
            }
        }
        if (provenance.Kind == Kind::UniformSum) {
            return (sum >= 0.999) ? kOpaquePrimary : kUnknown;
        }
        // InputTimesUniformSum: sum * v[InputReg][InputComp] (* c[UniformRow][UniformComp] if UniformRow < 96).
        if (!hasVertexInputMinAbs || !std::isfinite(vertexInputMinAbs) ||
            vertexInputMinAbs <= 0.0F || !vertexInputAllNonNegative || sum <= 0.0) {
            return kUnknown;
        }
        double scale = sum;
        if (provenance.UniformRow < 96U) {
            float uScale = 0.0F;
            if (!ReadPicaVertexUniformFloat(vertexUniformBytes, provenance.UniformRow,
                                            provenance.UniformComp, uScale) ||
                uScale <= 0.0F) {
                return kUnknown;
            }
            scale *= static_cast<double>(uScale);
        }
        const double total = scale * static_cast<double>(vertexInputMinAbs);
        return (std::isfinite(total) && total >= 0.999) ? kOpaquePrimary : kUnknown;
    }
    const bool reqPos =
        provenance.RequirePositive || provenance.HasFloorUniform || provenance.HasCeilUniform;
    if (provenance.Kind == Kind::MinOfTwo) {
        const TermEval t0 = evalSimpleTerm(
            provenance.Term0Kind, provenance.UniformRow, provenance.UniformComp,
            provenance.Uniform2Row, provenance.Uniform2Comp,
            hasVertexInputMinAbs, vertexInputMinAbs, vertexInputAllNonNegative, true);
        const TermEval t1 = evalSimpleTerm(
            provenance.Term1Kind, provenance.Term1UniformRow, provenance.Term1UniformComp,
            provenance.Term1Uniform2Row, provenance.Term1Uniform2Comp,
            hasTerm1InputMinAbs, term1InputMinAbs, term1InputAllNonNegative, true);
        return (t0.ProvenOpaque && t1.ProvenOpaque) ? kOpaquePrimary : kUnknown;
    }
    if (provenance.Kind == Kind::MaxOfTwo) {
        const TermEval t0 = evalSimpleTerm(
            provenance.Term0Kind, provenance.UniformRow, provenance.UniformComp,
            provenance.Uniform2Row, provenance.Uniform2Comp,
            hasVertexInputMinAbs, vertexInputMinAbs, vertexInputAllNonNegative, true);
        const TermEval t1 = evalSimpleTerm(
            provenance.Term1Kind, provenance.Term1UniformRow, provenance.Term1UniformComp,
            provenance.Term1Uniform2Row, provenance.Term1Uniform2Comp,
            hasTerm1InputMinAbs, term1InputMinAbs, term1InputAllNonNegative, true);
        return (t0.ProvenFinite && t1.ProvenFinite && (t0.ProvenOpaque || t1.ProvenOpaque))
                   ? kOpaquePrimary
                   : kUnknown;
    }
    const TermEval t = evalSimpleTerm(
        provenance.Kind, provenance.UniformRow, provenance.UniformComp,
        provenance.Uniform2Row, provenance.Uniform2Comp,
        hasVertexInputMinAbs, vertexInputMinAbs, vertexInputAllNonNegative, reqPos);
    return t.ProvenOpaque ? kOpaquePrimary : kUnknown;
}

// intermediate constants and products widen conservatively by +/- 1 LSB so
// fast-math or truncation rounding can never produce a false proof.
[[nodiscard]] inline PicaAlphaByteRange EvaluatePicaTevAlphaRange(
    const Renderer3ds::PicaTevProgram& program,
    const std::array<std::array<float, 4>, 6>& tevConstants,
    const std::array<float, 4>& combinerBufferColor,
    const std::array<bool, 3>& texOpaqueAlpha,
    PicaAlphaByteRange primaryAlphaRange = PicaAlphaByteRange{0, 255},
    PicaAlphaByteRange fragmentPrimaryAlphaRange = PicaAlphaByteRange{0, 255},
    PicaAlphaByteRange fragmentSecondaryAlphaRange = PicaAlphaByteRange{0, 255}) noexcept {
    static constexpr PicaAlphaByteRange kUnknown{0, 255};
    static constexpr PicaAlphaByteRange kZero{0, 0};
    static constexpr PicaAlphaByteRange kOpaque{255, 255};

    const auto classifyFloat = [](float v) noexcept -> PicaAlphaByteRange {
        if (!std::isfinite(v) || v < 0.0F || v > 1.0F) {
            return kUnknown;
        }
        if (v == 0.0F) {
            return kZero;
        }
        if (v == 1.0F) {
            return kOpaque;
        }
        const float scaled = v * 255.0F;
        const int lo = std::clamp<int>(static_cast<int>(std::floor(scaled)) - 1, 0, 255);
        const int hi = std::clamp<int>(static_cast<int>(std::ceil(scaled)) + 1, lo, 255);
        return {static_cast<int16_t>(lo), static_cast<int16_t>(hi)};
    };
    const auto invertRange = [](PicaAlphaByteRange r) noexcept -> PicaAlphaByteRange {
        return {static_cast<int16_t>(255 - r.MaxByte), static_cast<int16_t>(255 - r.MinByte)};
    };
    const auto modulateRange = [](PicaAlphaByteRange a, PicaAlphaByteRange b) noexcept -> PicaAlphaByteRange {
        if (a.MaxByte == 0 || b.MaxByte == 0) {
            return kZero;
        }
        if (a.MinByte == 255 && a.MaxByte == 255) {
            return b;
        }
        if (b.MinByte == 255 && b.MaxByte == 255) {
            return a;
        }
        const int lo = (a.MinByte == 0 || b.MinByte == 0)
                           ? 0
                           : std::clamp<int>(
                                 static_cast<int>((static_cast<int32_t>(a.MinByte) * b.MinByte) / 255) - 1, 0, 255);
        const int hi = (a.MaxByte == 255 && b.MaxByte == 255)
                           ? 255
                           : std::clamp<int>(
                                 static_cast<int>((static_cast<int32_t>(a.MaxByte) * b.MaxByte + 254) / 255) + 1,
                                 lo, 255);
        return {static_cast<int16_t>(lo), static_cast<int16_t>(hi)};
    };
    const auto addRange = [](PicaAlphaByteRange a, PicaAlphaByteRange b) noexcept -> PicaAlphaByteRange {
        const int lo = std::min<int>(255, static_cast<int>(a.MinByte) + b.MinByte);
        const int hi = std::min<int>(255, static_cast<int>(a.MaxByte) + b.MaxByte);
        return {static_cast<int16_t>(lo), static_cast<int16_t>(hi)};
    };
    const auto addSignedRange = [](PicaAlphaByteRange a, PicaAlphaByteRange b) noexcept -> PicaAlphaByteRange {
        const int lo = std::clamp<int>(static_cast<int>(a.MinByte) + b.MinByte - 128, 0, 255);
        const int hi = std::clamp<int>(static_cast<int>(a.MaxByte) + b.MaxByte - 127, lo, 255);
        return {static_cast<int16_t>(lo), static_cast<int16_t>(hi)};
    };
    const auto interpolateRange = [](PicaAlphaByteRange a0, PicaAlphaByteRange a1,
                                     PicaAlphaByteRange a2) noexcept -> PicaAlphaByteRange {
        if (a2.MinByte == 0 && a2.MaxByte == 0) {
            return a1;
        }
        if (a2.MinByte == 255 && a2.MaxByte == 255) {
            return a0;
        }
        return {std::min(a0.MinByte, a1.MinByte), std::max(a0.MaxByte, a1.MaxByte)};
    };
    const auto subtractRange = [](PicaAlphaByteRange a0, PicaAlphaByteRange a1) noexcept -> PicaAlphaByteRange {
        const int lo = std::clamp<int>(static_cast<int>(a0.MinByte) - a1.MaxByte, 0, 255);
        const int hi = std::clamp<int>(static_cast<int>(a0.MaxByte) - a1.MinByte, lo, 255);
        return {static_cast<int16_t>(lo), static_cast<int16_t>(hi)};
    };

    std::array<PicaAlphaByteRange, 4> buffer{kZero, kZero, kZero, kZero};
    std::array<PicaAlphaByteRange, 4> nextBuffer{
        classifyFloat(combinerBufferColor[0]), classifyFloat(combinerBufferColor[1]),
        classifyFloat(combinerBufferColor[2]), classifyFloat(combinerBufferColor[3])};
    PicaAlphaByteRange prevAlpha = kZero;

    for (size_t stage = 0U; stage < program.Stages.size(); ++stage) {
        const auto& words = program.Stages[stage];
        const uint32_t colorOp = words[2] & 0xFU;
        const uint32_t alphaOp = (words[2] >> 16U) & 0xFU;

        if (colorOp == 7U) {
            // Dot3_RGBA overwrites alpha with the RGB dot product.
            prevAlpha = kUnknown;
        } else {
            uint32_t activeInputs = 0U;
            switch (alphaOp) {
                case 0U: activeInputs = 1U; break;
                case 1U: case 2U: case 3U: case 5U: activeInputs = 2U; break;
                case 4U: case 8U: case 9U: activeInputs = 3U; break;
                default: activeInputs = 0U; break;
            }
            if (activeInputs == 0U) {
                prevAlpha = kUnknown;
            } else {
                std::array<PicaAlphaByteRange, 3> a{kUnknown, kUnknown, kUnknown};
                for (uint32_t input = 0U; input < activeInputs; ++input) {
                    uint32_t src = (words[0] >> (16U + input * 4U)) & 0xFU;
                    if (stage == 0U && input < 2U && src == 15U) {
                        src = (words[0] >> 24U) & 0xFU;
                    }
                    const uint32_t operand = (words[1] >> (12U + input * 4U)) & 7U;
                    const size_t channel =
                        operand < 2U ? 3U : (operand < 4U ? 0U : (operand < 6U ? 1U : 2U));
                    PicaAlphaByteRange base = kUnknown;
                    if (src == 14U) {
                        base = classifyFloat(tevConstants[stage][channel]);
                    } else if (src == 13U) {
                        base = buffer[channel];
                    } else if (src == 15U) {
                        if (stage == 0U) {
                            base = kZero;
                        } else if (channel == 3U) {
                            base = prevAlpha;
                        }
                    } else if (src >= 3U && src <= 5U && channel == 3U) {
                        if (texOpaqueAlpha[src - 3U]) {
                            base = kOpaque;
                        }
                    } else if (src == 0U && channel == 3U) {
                        base = primaryAlphaRange;
                    } else if (src == 1U && channel == 3U) {
                        base = fragmentPrimaryAlphaRange;
                    } else if (src == 2U && channel == 3U) {
                        base = fragmentSecondaryAlphaRange;
                    }
                    a[input] = ((operand & 1U) != 0U) ? invertRange(base) : base;
                }

                PicaAlphaByteRange out = kUnknown;
                switch (alphaOp) {
                    case 0U: out = a[0]; break;
                    case 1U: out = modulateRange(a[0], a[1]); break;
                    case 2U: out = addRange(a[0], a[1]); break;
                    case 3U: out = addSignedRange(a[0], a[1]); break;
                    case 4U: out = interpolateRange(a[0], a[1], a[2]); break;
                    case 5U: out = subtractRange(a[0], a[1]); break;
                    case 8U: out = addRange(modulateRange(a[0], a[1]), a[2]); break;
                    case 9U: out = modulateRange(addRange(a[0], a[1]), a[2]); break;
                    default: out = kUnknown; break;
                }
                const uint32_t alphaScaleBits = (words[3] >> 16U) & 3U;
                const int alphaScale = (alphaScaleBits < 3U) ? (1 << alphaScaleBits) : 1;
                if (alphaScale > 1) {
                    out.MinByte = static_cast<int16_t>(std::min<int>(255, static_cast<int>(out.MinByte) * alphaScale));
                    out.MaxByte = static_cast<int16_t>(std::min<int>(255, static_cast<int>(out.MaxByte) * alphaScale));
                }
                prevAlpha = out;
            }
        }

        buffer = nextBuffer;
        if (stage < 4U) {
            if ((program.Control[0] & (1U << (8U + stage))) != 0U) {
                nextBuffer[0] = kUnknown;
                nextBuffer[1] = kUnknown;
                nextBuffer[2] = kUnknown;
            }
            if ((program.Control[0] & (1U << (12U + stage))) != 0U) {
                nextBuffer[3] = prevAlpha;
            }
        }
    }
    return prevAlpha;
}

[[nodiscard]] inline PicaAlphaTestEvaluation EvaluatePicaAlphaTestOutcome(
    bool alphaTestEnabled, Renderer3ds::PicaCompareFunction alphaCompare, uint8_t alphaReference,
    const Renderer3ds::PicaTevProgram* program,
    const std::array<std::array<float, 4>, 6>* tevConstants,
    const std::array<float, 4>* combinerBufferColor,
    const std::array<bool, 3>& texOpaqueAlpha = {false, false, false},
    PicaAlphaByteRange primaryAlphaRange = PicaAlphaByteRange{0, 255},
    PicaAlphaByteRange fragmentPrimaryAlphaRange = PicaAlphaByteRange{0, 255},
    PicaAlphaByteRange fragmentSecondaryAlphaRange = PicaAlphaByteRange{0, 255}) noexcept {
    if (!alphaTestEnabled) {
        return {PicaAlphaTestOutcome::AlwaysPass, PicaAlphaTestProofKind::Trivial, false};
    }
    const PicaAlphaTestOutcome trivial =
        ClassifyPicaAlphaRangeCompare(alphaCompare, alphaReference, PicaAlphaByteRange{0, 255});
    if (trivial != PicaAlphaTestOutcome::Dynamic) {
        return {trivial, PicaAlphaTestProofKind::Trivial, false};
    }
    if (program == nullptr || tevConstants == nullptr || combinerBufferColor == nullptr) {
        return {};
    }
    const PicaAlphaByteRange range = EvaluatePicaTevAlphaRange(
        *program, *tevConstants, *combinerBufferColor, texOpaqueAlpha,
        primaryAlphaRange, fragmentPrimaryAlphaRange, fragmentSecondaryAlphaRange);
    const PicaAlphaTestOutcome outcome = ClassifyPicaAlphaRangeCompare(alphaCompare, alphaReference, range);
    if (outcome == PicaAlphaTestOutcome::Dynamic) {
        return {};
    }
    const bool anyOpaqueTex = texOpaqueAlpha[0] || texOpaqueAlpha[1] || texOpaqueAlpha[2];
    bool usedTex = false;
    if (anyOpaqueTex) {
        const PicaAlphaByteRange noTexRange = EvaluatePicaTevAlphaRange(
            *program, *tevConstants, *combinerBufferColor, {false, false, false},
            primaryAlphaRange, fragmentPrimaryAlphaRange, fragmentSecondaryAlphaRange);
        usedTex = (ClassifyPicaAlphaRangeCompare(alphaCompare, alphaReference, noTexRange) != outcome);
    }
    return {outcome,
            usedTex ? PicaAlphaTestProofKind::TevOpaqueTex : PicaAlphaTestProofKind::TevConstant,
            usedTex};
}

[[nodiscard]] inline PicaAlphaTestEvaluation EvaluatePicaAlphaTestOutcome(
    bool alphaTestEnabled, Renderer3ds::PicaCompareFunction alphaCompare, uint8_t alphaReference,
    const Renderer3ds::PicaTevProgram* program, std::span<const uint8_t> fragmentUniformBytes,
    bool fragmentUniformBytesCompact = false,
    const std::array<bool, 3>& texOpaqueAlpha = {false, false, false},
    PicaAlphaByteRange primaryAlphaRange = PicaAlphaByteRange{0, 255},
    PicaAlphaByteRange fragmentPrimaryAlphaRange = PicaAlphaByteRange{0, 255},
    PicaAlphaByteRange fragmentSecondaryAlphaRange = PicaAlphaByteRange{0, 255}) noexcept {
    if (!alphaTestEnabled) {
        return {PicaAlphaTestOutcome::AlwaysPass, PicaAlphaTestProofKind::Trivial, false};
    }
    const PicaAlphaTestOutcome trivial =
        ClassifyPicaAlphaRangeCompare(alphaCompare, alphaReference, PicaAlphaByteRange{0, 255});
    if (trivial != PicaAlphaTestOutcome::Dynamic) {
        return {trivial, PicaAlphaTestProofKind::Trivial, false};
    }
    constexpr size_t kMinBytes =
        Sm3dl::kPicaPackedFragmentCombinerBufferOffset + Sm3dl::kPicaPackedVec4Bytes;
    if (fragmentUniformBytes.size() < kMinBytes) {
        return {};
    }
    Renderer3ds::PicaTevProgram unpackedTev{};
    const Renderer3ds::PicaTevProgram* effectiveProgram = program;
    if (effectiveProgram == nullptr) {
        constexpr size_t kTevEnd =
            Sm3dl::kPicaPackedFragmentTevProgramOffset + sizeof(Renderer3ds::PicaTevProgram);
        if (!fragmentUniformBytesCompact && fragmentUniformBytes.size() >= kTevEnd) {
            std::memcpy(&unpackedTev,
                        fragmentUniformBytes.data() + Sm3dl::kPicaPackedFragmentTevProgramOffset,
                        sizeof(unpackedTev));
            effectiveProgram = &unpackedTev;
        } else {
            return {};
        }
    }
    std::array<std::array<float, 4>, 6> tevConstants{};
    std::array<float, 4> combinerBufferColor{};
    std::memcpy(tevConstants.data(),
                fragmentUniformBytes.data() + Sm3dl::kPicaPackedFragmentTevConstantsOffset,
                sizeof(tevConstants));
    std::memcpy(combinerBufferColor.data(),
                fragmentUniformBytes.data() + Sm3dl::kPicaPackedFragmentCombinerBufferOffset,
                sizeof(combinerBufferColor));
    return EvaluatePicaAlphaTestOutcome(
        alphaTestEnabled, alphaCompare, alphaReference, effectiveProgram, &tevConstants, &combinerBufferColor,
        texOpaqueAlpha, primaryAlphaRange, fragmentPrimaryAlphaRange, fragmentSecondaryAlphaRange);
}

// ---- provably constant-blend no-op skip & constant-identity ROP fold -------

[[nodiscard]] constexpr bool PicaFloatIsFiniteExact(float value, float expected) noexcept {
    if (!std::is_constant_evaluated()) {
        if (!std::isfinite(value)) {
            return false;
        }
    } else if (!(value == value) || !((value - value) == 0.0F)) {
        return false;
    }
    return value == expected;
}

[[nodiscard]] constexpr bool PicaBlendFactorIsConstZero(
    Renderer3ds::NativeBlendFactor factor, const float constColor[4],
    uint8_t channelMask, bool isAlpha) noexcept {
    using F = Renderer3ds::NativeBlendFactor;
    switch (factor) {
        case F::Zero:
            return true;
        case F::ConstantAlpha:
            return PicaFloatIsFiniteExact(constColor[3], 0.0F);
        case F::OneMinusConstantAlpha:
            return PicaFloatIsFiniteExact(constColor[3], 1.0F);
        case F::ConstantColor:
            if (isAlpha) {
                return PicaFloatIsFiniteExact(constColor[3], 0.0F);
            }
            if ((channelMask & 0x7U) == 0U) {
                return false;
            }
            for (uint32_t c = 0U; c < 3U; ++c) {
                if ((channelMask & (1U << c)) != 0U &&
                    !PicaFloatIsFiniteExact(constColor[c], 0.0F)) {
                    return false;
                }
            }
            return true;
        case F::OneMinusConstantColor:
            if (isAlpha) {
                return PicaFloatIsFiniteExact(constColor[3], 1.0F);
            }
            if ((channelMask & 0x7U) == 0U) {
                return false;
            }
            for (uint32_t c = 0U; c < 3U; ++c) {
                if ((channelMask & (1U << c)) != 0U &&
                    !PicaFloatIsFiniteExact(constColor[c], 1.0F)) {
                    return false;
                }
            }
            return true;
        default:
            return false;
    }
}

[[nodiscard]] constexpr bool PicaBlendFactorIsConstOne(
    Renderer3ds::NativeBlendFactor factor, const float constColor[4],
    uint8_t channelMask, bool isAlpha) noexcept {
    using F = Renderer3ds::NativeBlendFactor;
    switch (factor) {
        case F::One:
            return true;
        case F::ConstantAlpha:
            return PicaFloatIsFiniteExact(constColor[3], 1.0F);
        case F::OneMinusConstantAlpha:
            return PicaFloatIsFiniteExact(constColor[3], 0.0F);
        case F::ConstantColor:
            if (isAlpha) {
                return PicaFloatIsFiniteExact(constColor[3], 1.0F);
            }
            if ((channelMask & 0x7U) == 0U) {
                return false;
            }
            for (uint32_t c = 0U; c < 3U; ++c) {
                if ((channelMask & (1U << c)) != 0U &&
                    !PicaFloatIsFiniteExact(constColor[c], 1.0F)) {
                    return false;
                }
            }
            return true;
        case F::OneMinusConstantColor:
            if (isAlpha) {
                return PicaFloatIsFiniteExact(constColor[3], 0.0F);
            }
            if ((channelMask & 0x7U) == 0U) {
                return false;
            }
            for (uint32_t c = 0U; c < 3U; ++c) {
                if ((channelMask & (1U << c)) != 0U &&
                    !PicaFloatIsFiniteExact(constColor[c], 0.0F)) {
                    return false;
                }
            }
            return true;
        default:
            return false;
    }
}

// True when a blended draw writes neither depth nor stencil, has no fragment
// side effects or synthetic bottom scrim, and its constant blend factors prove
// `src * 0 + dst * 1 == dst` across every enabled channel in ColorMask.
[[nodiscard]] constexpr bool IsPicaDrawProvablyConstantBlendNoOp(
    const PicaOutputMergerPlan& merger, const Renderer3ds::NativeBlendState& blend,
    bool depthWriteEnabled, bool stencilWrites, uint8_t fragmentOperationMode,
    bool bottomScrimActive) noexcept {
    using E = Renderer3ds::NativeBlendEquation;
    const uint8_t mask = static_cast<uint8_t>(merger.ColorMask & 0xFU);
    if (mask == 0U || !merger.BlendEnable || !blend.Enabled ||
        depthWriteEnabled || stencilWrites || fragmentOperationMode != 0U ||
        bottomScrimActive) {
        return false;
    }
    const bool writesRgb = (mask & 0x7U) != 0U;
    const bool writesAlpha = (mask & 0x8U) != 0U;
    const bool rgbNoOp =
        !writesRgb ||
        (blend.EquationRgb == E::Add &&
         PicaBlendFactorIsConstZero(blend.SourceRgb, blend.ConstantColor, mask, false) &&
         PicaBlendFactorIsConstOne(blend.DestRgb, blend.ConstantColor, mask, false));
    const bool alphaNoOp =
        !writesAlpha ||
        (blend.EquationAlpha == E::Add &&
         PicaBlendFactorIsConstZero(blend.SourceAlpha, blend.ConstantColor, mask, true) &&
         PicaBlendFactorIsConstOne(blend.DestAlpha, blend.ConstantColor, mask, true));
    return rgbNoOp && alphaNoOp;
}

// True when a blended draw's constant blend factors prove `src * 1 + dst * 0`
// across every enabled channel in ColorMask, allowing the ROP to disable blend
// and skip destination reads (guarded against active synthetic glyph outlines).
[[nodiscard]] constexpr bool IsPicaDrawProvablyConstantBlendIdentity(
    const PicaOutputMergerPlan& merger, const Renderer3ds::NativeBlendState& blend,
    bool glyphOutlineActive) noexcept {
    using E = Renderer3ds::NativeBlendEquation;
    const uint8_t mask = static_cast<uint8_t>(merger.ColorMask & 0xFU);
    if (mask == 0U || !merger.BlendEnable || !blend.Enabled || glyphOutlineActive) {
        return false;
    }
    const bool writesRgb = (mask & 0x7U) != 0U;
    const bool writesAlpha = (mask & 0x8U) != 0U;
    const bool rgbIdentity =
        !writesRgb ||
        (blend.EquationRgb == E::Add &&
         PicaBlendFactorIsConstOne(blend.SourceRgb, blend.ConstantColor, mask, false) &&
         PicaBlendFactorIsConstZero(blend.DestRgb, blend.ConstantColor, mask, false));
    const bool alphaIdentity =
        !writesAlpha ||
        (blend.EquationAlpha == E::Add &&
         PicaBlendFactorIsConstOne(blend.SourceAlpha, blend.ConstantColor, mask, true) &&
         PicaBlendFactorIsConstZero(blend.DestAlpha, blend.ConstantColor, mask, true));
    return rgbIdentity && alphaIdentity;
}

// ---- synthetic glyph outline (lifted lower-screen captions) -----------------

struct PicaGlyphOutlinePlan {
    bool Active = false;
    float ReachPixels = 0.0F;
    // Two-tier opacity weights: outer 16-tap halo scaled by OuterToInnerRatio
    // before gathering the inner 8-tap core via Max blend, then scaled by
    // InnerWeight before darkening target RGB by (1 - dstAlpha). This achieves
    // max(OuterWeight * outerAlpha, InnerWeight * innerAlpha) on Maxwell/Vulkan
    // hardware where Max blend ignores ConstAlpha blend factors.
    float OuterWeight = 0.0F;
    float InnerWeight = 0.0F;
    float OuterToInnerRatio = 0.0F;
    // Saturating doublings of the gathered coverage before the InnerWeight
    // scale (0..2), so dim glyphs still cast a full-strength outline.
    uint8_t GainDoublings = 0U;
};

[[nodiscard]] constexpr float PicaBlendConstantFadeFactor(
    const Renderer3ds::NativeBlendState& blend) noexcept {
    using F = Renderer3ds::NativeBlendFactor;
    switch (blend.SourceRgb) {
        case F::ConstantAlpha:
            return std::clamp(blend.ConstantColor[3], 0.0F, 1.0F);
        case F::OneMinusConstantAlpha:
            return std::clamp(1.0F - blend.ConstantColor[3], 0.0F, 1.0F);
        case F::ConstantColor:
            return std::clamp(
                std::max(blend.ConstantColor[0],
                         std::max(blend.ConstantColor[1], blend.ConstantColor[2])),
                0.0F, 1.0F);
        case F::OneMinusConstantColor:
            return std::clamp(
                1.0F - std::min(blend.ConstantColor[0],
                                std::min(blend.ConstantColor[1], blend.ConstantColor[2])),
                0.0F, 1.0F);
        default:
            return 1.0F;
    }
}

[[nodiscard]] constexpr PicaGlyphOutlinePlan PlanPicaGlyphOutline(
    float glyphOutlineGuestPixels, float targetScale,
    const PicaOutputMergerPlan& merger,
    const Renderer3ds::NativeBlendState& blend, bool depthOnly,
    float gain = 1.0F) noexcept {
    PicaGlyphOutlinePlan plan;
    if (!(glyphOutlineGuestPixels > 0.0F) || !merger.BlendEnable ||
        merger.ColorMask == 0U || depthOnly) {
        return plan;
    }
    constexpr float kBaseOuterWeight = 0.48F;
    constexpr float kBaseInnerWeight = 0.88F;
    const float constFade = PicaBlendConstantFadeFactor(blend);
    const float outerWeight = kBaseOuterWeight * constFade;
    const float innerWeight = kBaseInnerWeight * constFade;
    if (innerWeight <= 0.005F) {
        return plan;
    }
    plan.Active = true;
    plan.ReachPixels = std::max(1.0F, glyphOutlineGuestPixels * targetScale);
    plan.OuterWeight = outerWeight;
    plan.InnerWeight = innerWeight;
    plan.OuterToInnerRatio = outerWeight / innerWeight;
    plan.GainDoublings = gain >= 3.99F ? 2U : (gain >= 1.99F ? 1U : 0U);
    return plan;
}

// ---- cull -----------------------------------------------------------------

struct PicaCullPlan {
    bool Enabled = false;
    bool CullFront = false; // else back (DkFace_Front / DkFace_Back)
    bool FrontCcw = true;   // DkFrontFace_CCW, else CW
};

// GL: front face CCW for KeepCounterClockwise (else CW), cull FRONT on a
// flipped framebuffer (else BACK). deko3d with OriginUpperLeft rasterizes
// with window Y pointing down, which reverses the window-space winding of
// the GL convention (the Vulkan backend compensates the same way:
// ToPicaSceneFrontFace). `invertWinding` (config/deko3d_cull_invert) flips
// it back without a rebuild if the console shows inside-out geometry.
[[nodiscard]] constexpr PicaCullPlan PlanPicaCull(Renderer3ds::NativeCullMode mode, bool framebufferFlipped,
                                                  bool invertWinding) noexcept {
    PicaCullPlan plan;
    if (mode == Renderer3ds::NativeCullMode::KeepAll) {
        return plan;
    }
    plan.Enabled = true;
    plan.CullFront = framebufferFlipped;
    const bool glCcw = mode == Renderer3ds::NativeCullMode::KeepCounterClockwise;
    plan.FrontCcw = invertWinding ? glCcw : !glCcw;
    return plan;
}

// ---- render targets ---------------------------------------------------------

// Same identity as the GL backend's PicaGlTargetKey.
struct PicaTargetKey {
    uint64_t Namespace = 0;
    uint32_t ColorAddress = 0;
    uint32_t DepthAddress = 0;
    uint16_t Width = 0;
    uint16_t Height = 0;
    uint8_t ColorFormat = 0;
    uint8_t DepthFormat = 0;

    bool operator==(const PicaTargetKey&) const = default;
};

struct PicaTargetKeyHash {
    size_t operator()(const PicaTargetKey& key) const noexcept {
        uint64_t value = key.Namespace * 0x9E3779B97F4A7C15ULL;
        value ^= (static_cast<uint64_t>(key.ColorAddress) << 32U) | key.DepthAddress;
        value *= 0xBF58476D1CE4E5B9ULL;
        value ^= (static_cast<uint64_t>(key.Width) << 32U) | (static_cast<uint64_t>(key.Height) << 16U) |
                 (static_cast<uint64_t>(key.ColorFormat) << 8U) | key.DepthFormat;
        value *= 0x94D049BB133111EBULL;
        return static_cast<size_t>(value ^ (value >> 31U));
    }
};

[[nodiscard]] constexpr PicaTargetKey MakePicaTargetKey(const Renderer3ds::PicaDrawView& draw) noexcept {
    return {draw.RenderTargetNamespace,
            draw.FramebufferColorPhysicalAddress,
            draw.FramebufferDepthPhysicalAddress,
            static_cast<uint16_t>(draw.FramebufferWidth),
            static_cast<uint16_t>(draw.FramebufferHeight),
            draw.FramebufferColorFormat,
            draw.FramebufferDepthFormat};
}

// Independent PICA200 colour and depth/stencil surface keys. On real hardware,
// colour and depth buffers occupy separate VRAM allocations: a post-process or
// HUD pass that switches DepthAddress while keeping ColorAddress must draw onto
// the same colour image, and passes that share DepthAddress across different
// colour targets must share the same depth/stencil image.
struct PicaColorTargetKey {
    uint64_t Namespace = 0;
    uint32_t ColorAddress = 0;
    uint16_t Width = 0;
    uint16_t Height = 0;
    uint8_t ColorFormat = 0;

    bool operator==(const PicaColorTargetKey&) const = default;
};

struct PicaColorTargetKeyHash {
    size_t operator()(const PicaColorTargetKey& key) const noexcept {
        uint64_t value = key.Namespace * 0x9E3779B97F4A7C15ULL;
        value ^= static_cast<uint64_t>(key.ColorAddress);
        value *= 0xBF58476D1CE4E5B9ULL;
        value ^= (static_cast<uint64_t>(key.Width) << 24U) | (static_cast<uint64_t>(key.Height) << 8U) |
                 key.ColorFormat;
        value *= 0x94D049BB133111EBULL;
        return static_cast<size_t>(value ^ (value >> 31U));
    }
};

struct PicaDepthTargetKey {
    uint64_t Namespace = 0;
    uint32_t DepthAddress = 0;
    // When DepthAddress is 0 (no guest depth address), keep a private depth
    // surface per ColorAddress so unrelated colour targets do not alias.
    uint32_t FallbackColorAddress = 0;
    uint16_t Width = 0;
    uint16_t Height = 0;
    uint8_t DepthFormat = 0;

    bool operator==(const PicaDepthTargetKey&) const = default;
};

struct PicaDepthTargetKeyHash {
    size_t operator()(const PicaDepthTargetKey& key) const noexcept {
        uint64_t value = key.Namespace * 0x9E3779B97F4A7C15ULL;
        value ^= (static_cast<uint64_t>(key.DepthAddress) << 32U) | key.FallbackColorAddress;
        value *= 0xBF58476D1CE4E5B9ULL;
        value ^= (static_cast<uint64_t>(key.Width) << 24U) | (static_cast<uint64_t>(key.Height) << 8U) |
                 key.DepthFormat;
        value *= 0x94D049BB133111EBULL;
        return static_cast<size_t>(value ^ (value >> 31U));
    }
};

[[nodiscard]] constexpr PicaColorTargetKey MakePicaColorTargetKey(const Renderer3ds::PicaDrawView& draw) noexcept {
    return {draw.RenderTargetNamespace, draw.FramebufferColorPhysicalAddress,
            static_cast<uint16_t>(draw.FramebufferWidth), static_cast<uint16_t>(draw.FramebufferHeight),
            draw.FramebufferColorFormat};
}

[[nodiscard]] constexpr PicaDepthTargetKey MakePicaDepthTargetKey(const Renderer3ds::PicaDrawView& draw) noexcept {
    return {draw.RenderTargetNamespace, draw.FramebufferDepthPhysicalAddress,
            draw.FramebufferDepthPhysicalAddress == 0U ? draw.FramebufferColorPhysicalAddress : 0U,
            static_cast<uint16_t>(draw.FramebufferWidth), static_cast<uint16_t>(draw.FramebufferHeight),
            draw.FramebufferDepthFormat};
}

// PicaGlScale::ScaledEdge / ScaledExtent (gfx_opengl_pica_scale.h).
[[nodiscard]] inline int32_t ScaledEdge(int64_t native, float scale) noexcept {
    return static_cast<int32_t>(std::llround(static_cast<double>(native) * static_cast<double>(scale)));
}

[[nodiscard]] inline uint32_t ScaledExtent(uint32_t native, float scale) noexcept {
    return static_cast<uint32_t>(std::max<int32_t>(native == 0U ? 0 : 1, ScaledEdge(native, scale)));
}

// Top LCD target (Sm3dl::kNativeTopScreenPhysicalWidth/Height): 480x400
// stored rotated (its 400-pixel axis is the presented width); the only one
// widescreen widens.
constexpr uint32_t kTopScreenPhysicalWidth = 480U;
constexpr uint32_t kTopScreenPhysicalHeight = 400U;

struct PicaTargetExtent {
    uint32_t Width = 0;
    uint32_t Height = 0;
    float Scale = 1.0F;  // host pixels per native pixel along X
    float ScaleY = 1.0F; // along Y (wider on a widescreen top target)
    bool Wide = false;
    bool SsaaHalfX = false; // 2x-SSAA top target (480/512 wide) scaled 0.5x on portrait X to avoid redundant 2x oversampling
    float WideFactor = 1.0F;
};

[[nodiscard]] constexpr float PicaTargetNominalScale(const PicaTargetExtent& extent) noexcept {
    return extent.SsaaHalfX ? extent.Scale * 2.0F : extent.Scale;
}

// Active host X extent for in-target Post/FXAA/AO/Bloom passes. On 512x400
// half-X SSAA targets, columns [480..512) are power-of-two stride padding
// outside the 3DS top LCD (kTopScreenPhysicalWidth = 480); clamping post and
// bloom to [0, ScaledExtent(480, extent.Scale)) avoids shading 6.25% invisible
// padding pixels and prevents black padding from bleeding into right-edge bloom.
[[nodiscard]] inline uint32_t PicaPostPassContentWidth(const PicaTargetExtent& extent) noexcept {
    if (extent.SsaaHalfX && extent.Width > 0U && extent.Scale > 0.0F) {
        return std::min<uint32_t>(extent.Width, ScaledExtent(kTopScreenPhysicalWidth, extent.Scale));
    }
    return extent.Width;
}

[[nodiscard]] constexpr bool IsPicaTopScreenTargetExtent(uint32_t width, uint32_t height,
                                                         uint32_t topWidth, uint32_t topHeight) noexcept {
    if (width == topWidth && height == topHeight) {
        return true;
    }
    // Padded single-eye top render targets (e.g. 256x416 for a 240x400 LCD).
    return topWidth == 240U && topHeight == 400U && width == 256U && height == 416U;
}

// Restores dynamic-resolution eligibility when a primary top-screen transfer
// promotes a shared framebuffer target that saw a lower-screen transfer first
// (for example right after a PICA reset). Non-top targets stay ineligible.
[[nodiscard]] constexpr bool ResolvePicaTargetDynamicEligibleAfterPrimary(
    uint32_t targetWidth, uint32_t targetHeight, uint32_t topWidth, uint32_t topHeight) noexcept {
    return IsPicaTopScreenTargetExtent(targetWidth, targetHeight, topWidth, topHeight);
}

// GetPicaGlTarget's extent: the native extent times the scale; a top-screen
// target taller by the widescreen factor (> 1 only when enabled and the
// window is wider than 5:3). Small auxiliary offscreen targets (<= 128x128,
// such as dynamic shadow/blur maps) are capped at 2.0x (still 4x native pixels)
// so docked 4.5x does not burn 20.25x fillrate and VRAM on offscreen effects.
[[nodiscard]] inline PicaTargetExtent PlanPicaTargetExtent(uint32_t width, uint32_t height, float scale,
                                                           float widescreenFactor, uint32_t topWidth,
                                                           uint32_t topHeight) noexcept {
    constexpr float kMaxSmallOffscreenScale = 2.0F;
    const bool isTopTarget = IsPicaTopScreenTargetExtent(width, height, topWidth, topHeight);
    const float effectiveScale =
        (width <= 128U && height <= 128U && !isTopTarget)
            ? std::min(scale, kMaxSmallOffscreenScale)
            : scale;
    // 2x-SSAA top render targets (512x400 padded single-eye buffers downscaled
    // 2:1 to 240x400 at display transfer; excludes 480x400 dual-eye stereo
    // buffers) already double portrait X natively. At >= 2x host scale, halving
    // portrait X keeps exact 1:1 native display pixels (720x1280 at 3x handheld,
    // 1080x1920 at 4.5x docked) instead of wasting 2x GPU fillrate and VRAM on
    // pixels discarded at transfer.
    const bool ssaaHalfX = isTopTarget && topWidth == 512U && effectiveScale >= 2.0F;
    const float scaleX = ssaaHalfX ? effectiveScale * 0.5F : effectiveScale;
    PicaTargetExtent extent;
    extent.Scale = scaleX;
    extent.Width = ScaledExtent(width, scaleX);
    extent.Height = ScaledExtent(height, effectiveScale);
    extent.ScaleY = effectiveScale;
    extent.SsaaHalfX = ssaaHalfX;
    if (isTopTarget && widescreenFactor > 1.0F) {
        extent.Height = static_cast<uint32_t>(std::lround(static_cast<float>(extent.Height) * widescreenFactor));
        extent.ScaleY = static_cast<float>(extent.Height) / static_cast<float>(height);
        extent.Wide = true;
        extent.WideFactor = widescreenFactor;
    }
    return extent;
}

struct PicaRect {
    int32_t X = 0;
    int32_t Y = 0;
    int32_t Width = 0;
    int32_t Height = 0;

    bool operator==(const PicaRect&) const = default;
};

struct PicaViewportF {
    float X = 0.0F;
    float Y = 0.0F;
    float Width = 0.0F;
    float Height = 0.0F;
    float Near = 0.0F;
    float Far = 1.0F;

    bool operator==(const PicaViewportF&) const = default;
};

// Maxwell GM20B HwCompression (CBC) tile alignment for partial DRS clears
// across 1x/2x/4x/8x 32bpp color and Z24S8 surfaces (64x16 pixels = exact
// integer multiple of 16x16 ROP tiles and 1x..8x MSAA GOB boundaries).
inline constexpr uint32_t kMaxwellCompClearAlignX = 64U;
inline constexpr uint32_t kMaxwellCompClearAlignY = 16U;

[[nodiscard]] constexpr PicaRect PlanPicaAlignedClearRect(bool hwCompressed,
                                                          uint32_t x0,
                                                          uint32_t y0,
                                                          uint32_t x1,
                                                          uint32_t y1,
                                                          uint32_t allocWidth,
                                                          uint32_t allocHeight) noexcept {
    if (allocWidth == 0U || allocHeight == 0U) {
        return {};
    }
    if (x1 <= x0 || y1 <= y0) {
        return {0, 0, static_cast<int32_t>(allocWidth), static_cast<int32_t>(allocHeight)};
    }
    uint32_t cx0 = x0 < allocWidth ? x0 : allocWidth;
    uint32_t cy0 = y0 < allocHeight ? y0 : allocHeight;
    uint32_t cx1 = x1 < allocWidth ? x1 : allocWidth;
    uint32_t cy1 = y1 < allocHeight ? y1 : allocHeight;
    if (hwCompressed) {
        cx0 &= ~(kMaxwellCompClearAlignX - 1U);
        cy0 &= ~(kMaxwellCompClearAlignY - 1U);
        cx1 = std::min<uint32_t>(allocWidth,
                                 (cx1 + kMaxwellCompClearAlignX - 1U) & ~(kMaxwellCompClearAlignX - 1U));
        cy1 = std::min<uint32_t>(allocHeight,
                                 (cy1 + kMaxwellCompClearAlignY - 1U) & ~(kMaxwellCompClearAlignY - 1U));
    }
    if (cx1 <= cx0 || cy1 <= cy0) {
        return {0, 0, static_cast<int32_t>(allocWidth), static_cast<int32_t>(allocHeight)};
    }
    return {static_cast<int32_t>(cx0), static_cast<int32_t>(cy0),
            static_cast<int32_t>(cx1 - cx0), static_cast<int32_t>(cy1 - cy0)};
}

// Clear scissor for ApplyPicaColorFill / ClearPicaRenderTarget: when Maxwell
// HwCompression is enabled on the target, align the active DRS sub-rectangle
// outward to 64x16 compression-tile boundaries inside Alloc (falling back to
// full Alloc if Extent is unset) so DRS below 4.5x never wastes fill bandwidth
// clearing unused pixels while keeping C32_2CRA CBC tags coherent.
[[nodiscard]] constexpr PicaRect PlanPicaColorClearRect(bool hwCompressed,
                                                        uint32_t extentWidth,
                                                        uint32_t extentHeight,
                                                        uint32_t allocWidth,
                                                        uint32_t allocHeight) noexcept {
    if (hwCompressed && allocWidth > 0U && allocHeight > 0U) {
        if (extentWidth == 0U || extentHeight == 0U) {
            return {0, 0, static_cast<int32_t>(allocWidth), static_cast<int32_t>(allocHeight)};
        }
        return PlanPicaAlignedClearRect(true, 0U, 0U, extentWidth, extentHeight, allocWidth, allocHeight);
    }
    return {0, 0, static_cast<int32_t>(extentWidth), static_cast<int32_t>(extentHeight)};
}

// Depth-buffer clear scissor rectangle: clear only the active DRS sub-rectangle
// (matching paired target.Extent), aligned outward to 64x16 Maxwell CBC tile
// boundaries when HwCompression is enabled on the depth target. When
// forceFullAlloc is true (e.g. hardware ZCULL enabled), always clear the full
// allocation so ZCULL super-tiles reset cleanly across DRS scale changes.
[[nodiscard]] constexpr PicaRect PlanPicaDepthClearRect(uint32_t allocWidth, uint32_t allocHeight,
                                                        uint32_t activeWidth, uint32_t activeHeight,
                                                        bool hwCompressed = false,
                                                        bool forceFullAlloc = false) noexcept {
    if (forceFullAlloc) {
        return {0, 0, static_cast<int32_t>(allocWidth), static_cast<int32_t>(allocHeight)};
    }
    const uint32_t w = (activeWidth > 0U && activeWidth < allocWidth) ? activeWidth : allocWidth;
    const uint32_t h = (activeHeight > 0U && activeHeight < allocHeight) ? activeHeight : allocHeight;
    if (hwCompressed) {
        return PlanPicaAlignedClearRect(true, 0U, 0U, w, h, allocWidth, allocHeight);
    }
    return {0, 0, static_cast<int32_t>(w), static_cast<int32_t>(h)};
}

// Viewport of a draw on a target that is not widened: both edges of the
// guest rectangle (truncated to integers first) scaled, as the GL backend.
[[nodiscard]] inline PicaRect PlanPicaViewport(float x, float y, float width, float height, float scale) noexcept {
    const auto vx = static_cast<int64_t>(static_cast<int32_t>(x));
    const auto vy = static_cast<int64_t>(static_cast<int32_t>(y));
    const auto vw = static_cast<int64_t>(static_cast<int32_t>(width));
    const auto vh = static_cast<int64_t>(static_cast<int32_t>(height));
    return {ScaledEdge(vx, scale), ScaledEdge(vy, scale), ScaledEdge(vx + vw, scale) - ScaledEdge(vx, scale),
            ScaledEdge(vy + vh, scale) - ScaledEdge(vy, scale)};
}

// Floating-point viewport on a non-widened target: preserves subpixel viewport
// shifts cleanly without integer truncation.
[[nodiscard]] inline PicaViewportF PlanPicaViewportF(float x, float y, float width, float height,
                                                     float scale) noexcept {
    const float x0 = x * scale;
    const float y0 = y * scale;
    const float x1 = (x + width) * scale;
    const float y1 = (y + height) * scale;
    return {x0, y0, std::max(0.0F, x1 - x0), std::max(0.0F, y1 - y0)};
}

// Scissor (mode 3 = inclusive rectangle; anything else = the whole target).
[[nodiscard]] inline PicaRect PlanPicaScissor(uint8_t mode, uint32_t x1, uint32_t y1, uint32_t x2, uint32_t y2,
                                              float scale, uint32_t targetWidth, uint32_t targetHeight) noexcept {
    if (mode != 3U) {
        return {0, 0, static_cast<int32_t>(targetWidth), static_cast<int32_t>(targetHeight)};
    }
    const int64_t width = x2 >= x1 ? static_cast<int64_t>(x2) - x1 + 1 : 0;
    const int64_t height = y2 >= y1 ? static_cast<int64_t>(y2) - y1 + 1 : 0;
    const auto sx = static_cast<int64_t>(x1);
    const auto sy = static_cast<int64_t>(y1);
    return {ScaledEdge(sx, scale), ScaledEdge(sy, scale), ScaledEdge(sx + width, scale) - ScaledEdge(sx, scale),
            ScaledEdge(sy + height, scale) - ScaledEdge(sy, scale)};
}

// A deko3d scissor is unsigned: clip a rectangle to the target (an empty
// one stays empty, at the origin).
[[nodiscard]] inline PicaRect ClipPicaRect(const PicaRect& rect, uint32_t width, uint32_t height) noexcept {
    const int64_t x0 = std::clamp<int64_t>(rect.X, 0, width);
    const int64_t y0 = std::clamp<int64_t>(rect.Y, 0, height);
    const int64_t x1 = std::clamp<int64_t>(static_cast<int64_t>(rect.X) + std::max(0, rect.Width), 0, width);
    const int64_t y1 = std::clamp<int64_t>(static_cast<int64_t>(rect.Y) + std::max(0, rect.Height), 0, height);
    if (x1 <= x0 || y1 <= y0) {
        return {};
    }
    return {static_cast<int32_t>(x0), static_cast<int32_t>(y0), static_cast<int32_t>(x1 - x0),
            static_cast<int32_t>(y1 - y0)};
}

// ---- fills (ApplyPicaFill / DecodePicaClearColor of the GL backend) --------

[[nodiscard]] constexpr uint32_t PicaColorBytesPerPixel(uint8_t format) noexcept {
    return format == 0U ? 4U : (format == 1U ? 3U : 2U);
}

[[nodiscard]] constexpr uint32_t PicaDepthBytesPerPixel(uint8_t format) noexcept {
    return format == 0U ? 2U : (format == 2U ? 3U : 4U);
}

[[nodiscard]] constexpr uint32_t PicaFillElementSize(uint16_t control) noexcept {
    return (control & (1U << 9U)) != 0U ? 4U : ((control & (1U << 8U)) != 0U ? 3U : 2U);
}

[[nodiscard]] constexpr uint8_t PicaFillByte(const Renderer3ds::PicaMemoryFillView& fill, uint32_t index) noexcept {
    const uint32_t shift = (index % PicaFillElementSize(fill.Control)) * 8U;
    return static_cast<uint8_t>(fill.Value >> shift);
}

struct PicaFillCoverage {
    bool Color = false;
    bool Depth = false;
};

[[nodiscard]] constexpr PicaFillCoverage PicaFillCovers(const Renderer3ds::PicaMemoryFillView& fill,
                                                        const PicaTargetKey& key) noexcept {
    const uint64_t pixels = static_cast<uint64_t>(key.Width) * key.Height;
    const uint64_t colorEnd = static_cast<uint64_t>(key.ColorAddress) + pixels * PicaColorBytesPerPixel(key.ColorFormat);
    const uint64_t depthEnd = static_cast<uint64_t>(key.DepthAddress) + pixels * PicaDepthBytesPerPixel(key.DepthFormat);
    PicaFillCoverage coverage;
    coverage.Color = fill.StartPhysicalAddress <= key.ColorAddress && fill.EndPhysicalAddress >= colorEnd;
    coverage.Depth = key.DepthAddress != 0U && fill.StartPhysicalAddress <= key.DepthAddress &&
                     fill.EndPhysicalAddress >= depthEnd;
    return coverage;
}

[[nodiscard]] constexpr bool PicaFillCoversColor(const Renderer3ds::PicaMemoryFillView& fill,
                                                 const PicaColorTargetKey& key) noexcept {
    const uint64_t pixels = static_cast<uint64_t>(key.Width) * key.Height;
    const uint64_t colorEnd = static_cast<uint64_t>(key.ColorAddress) + pixels * PicaColorBytesPerPixel(key.ColorFormat);
    return fill.StartPhysicalAddress <= key.ColorAddress && fill.EndPhysicalAddress >= colorEnd;
}

[[nodiscard]] constexpr bool PicaFillCoversDepth(const Renderer3ds::PicaMemoryFillView& fill,
                                                 const PicaDepthTargetKey& key) noexcept {
    if (key.DepthAddress == 0U) {
        return false;
    }
    const uint64_t pixels = static_cast<uint64_t>(key.Width) * key.Height;
    const uint64_t depthEnd = static_cast<uint64_t>(key.DepthAddress) + pixels * PicaDepthBytesPerPixel(key.DepthFormat);
    return fill.StartPhysicalAddress <= key.DepthAddress && fill.EndPhysicalAddress >= depthEnd;
}

[[nodiscard]] inline float PicaUnorm(uint32_t value, uint32_t maximum) noexcept {
    return static_cast<float>(value) / static_cast<float>(maximum);
}

[[nodiscard]] inline std::array<float, 4> DecodePicaClearColor(const Renderer3ds::PicaMemoryFillView& fill,
                                                               uint8_t format) noexcept {
    const uint8_t b0 = PicaFillByte(fill, 0U);
    const uint8_t b1 = PicaFillByte(fill, 1U);
    const uint8_t b2 = PicaFillByte(fill, 2U);
    const uint8_t b3 = PicaFillByte(fill, 3U);
    if (format == 0U) {
        return {PicaUnorm(b3, 0xFFU), PicaUnorm(b2, 0xFFU), PicaUnorm(b1, 0xFFU), PicaUnorm(b0, 0xFFU)};
    }
    if (format == 1U) {
        return {PicaUnorm(b2, 0xFFU), PicaUnorm(b1, 0xFFU), PicaUnorm(b0, 0xFFU), 1.0F};
    }
    const uint16_t packed = static_cast<uint16_t>(b0 | (b1 << 8U));
    // GPUREG_COLORBUFFER_FORMAT (0x0117 bits 16..18): 2=RGBA5551, 3=RGB565, 4=RGBA4.
    if (format == 2U) {
        return {PicaUnorm((packed >> 11U) & 0x1FU, 0x1FU), PicaUnorm((packed >> 6U) & 0x1FU, 0x1FU),
                PicaUnorm((packed >> 1U) & 0x1FU, 0x1FU), static_cast<float>(packed & 1U)};
    }
    if (format == 3U) {
        return {PicaUnorm((packed >> 11U) & 0x1FU, 0x1FU), PicaUnorm((packed >> 5U) & 0x3FU, 0x3FU),
                PicaUnorm(packed & 0x1FU, 0x1FU), 1.0F};
    }
    return {PicaUnorm((packed >> 12U) & 0xFU, 0xFU), PicaUnorm((packed >> 8U) & 0xFU, 0xFU),
            PicaUnorm((packed >> 4U) & 0xFU, 0xFU), PicaUnorm(packed & 0xFU, 0xFU)};
}

[[nodiscard]] inline std::pair<float, uint8_t> DecodePicaClearDepthStencil(const Renderer3ds::PicaMemoryFillView& fill,
                                                                           uint8_t format) noexcept {
    const uint32_t b0 = PicaFillByte(fill, 0U);
    const uint32_t b1 = PicaFillByte(fill, 1U);
    const uint32_t b2 = PicaFillByte(fill, 2U);
    const uint32_t depth = format == 0U ? b0 | (b1 << 8U) : b0 | (b1 << 8U) | (b2 << 16U);
    return {PicaUnorm(depth, format == 0U ? 0xFFFFU : 0xFFFFFFU),
            format == 3U ? PicaFillByte(fill, 3U) : static_cast<uint8_t>(0U)};
}

// GL backend's DepthFillClearsStencil with GPU lean on (its default): a D24S8
// fill clears the stencil plane; without one nothing reads the stencil, so
// clearing it too (to the decoded 0) makes it a full depth/stencil clear.
[[nodiscard]] constexpr bool PicaDepthFillClearsStencil(uint8_t depthFormat) noexcept {
    (void)depthFormat;
    return true;
}

// A pending PICA memory fill tagged with a monotonic submission serial so that
// multiple render targets sharing colour or depth VRAM all observe every fill
// in submission order without one target erasing the fill before another sees
// it, while existing targets never re-apply fills they already observed.
struct PendingPicaFill {
    Renderer3ds::PicaMemoryFillView Fill{};
    uint64_t Serial = 0U;
};

inline uint64_t UpsertPendingPicaFill(std::vector<PendingPicaFill>& pending, uint64_t& nextSerial,
                                      const Renderer3ds::PicaMemoryFillView& fill) {
    const uint64_t serial = ++nextSerial;
    const auto previous = std::find_if(pending.begin(), pending.end(), [&](const PendingPicaFill& entry) {
        return entry.Fill.RenderTargetNamespace == fill.RenderTargetNamespace &&
               entry.Fill.StartPhysicalAddress == fill.StartPhysicalAddress &&
               entry.Fill.EndPhysicalAddress == fill.EndPhysicalAddress;
    });
    if (previous != pending.end()) {
        pending.erase(previous);
    }
    pending.push_back({fill, serial});
    return serial;
}

// Fast 2-bit 64-bit Bloom mask for active render-target colour addresses so
// normal CPU texture lookups reject non-RTT addresses in a single bitwise test.
[[nodiscard]] constexpr uint64_t PicaColorAddressBloomMask(uint32_t address) noexcept {
    const uint64_t h1 = (static_cast<uint64_t>(address) * 0x9E3779B97F4A7C15ULL) >> 58U;
    const uint64_t h2 = (static_cast<uint64_t>(address) * 0xBF58476D1CE4E5B9ULL) >> 58U;
    return (uint64_t{1} << h1) | (uint64_t{1} << h2);
}

// Render-to-texture targets carried across a resolution-scale change (dock /
// undock; Akokoo rc.9 item 1). PicaTargets::Reset used to free every target
// on a dock change. A texture the game rendered ONCE and keeps sampling (the
// Mii portraits and CFL face textures, 64x64 .. 256x256) then had no live
// target: ResolveDirectTargetTexture found nothing and the draw sampled the
// guest's own VRAM bytes, which the GPU path never wrote, so the Mii faces
// turned to garbage until the game happened to render them again. Written
// targets up to 256x256 texels (the per-frame screen targets, 240x400,
// 240x320 and 256x512, are larger) stay readable after the change at their
// old scale until the game writes that address again.
inline constexpr uint64_t kPicaCarriedRttMaxTexels = 256ULL * 256ULL;
inline constexpr uint64_t kPicaCarriedRttMaxBytes = 24ULL << 20U;
// Small carried RTTs (<= 128x128 native or <= 256 KiB, e.g. 64x64 File Select /
// StreetPass / Mystery Box Mii faces) are protected from unconditional 30-second
// idle eviction while total carried bytes <= 24 MiB and count <= 64 (matching
// RenderTargetPolicy()). Larger carried RTTs still age out after 1800 idle frames.
inline constexpr uint32_t kPicaCarriedRttProtectedMaxDim = 128U;
inline constexpr uint64_t kPicaCarriedRttProtectedMaxBytes = 256ULL << 10U;
inline constexpr size_t kPicaCarriedRttMaxCount = 64U;
inline constexpr uint64_t kPicaCarriedRttMaxIdleFrames = 1800ULL;

[[nodiscard]] constexpr bool PicaCarriedRttIsSmallProtected(uint32_t width, uint32_t height,
                                                            uint64_t targetBytes) noexcept {
    if (width == 0U || height == 0U) {
        return false;
    }
    return (width <= kPicaCarriedRttProtectedMaxDim && height <= kPicaCarriedRttProtectedMaxDim) ||
           targetBytes <= kPicaCarriedRttProtectedMaxBytes;
}

[[nodiscard]] constexpr bool PicaCarriedRttShouldAgeOut(
    uint64_t currentFrame, uint64_t lastUsedFrame,
    uint64_t maxIdleFrames = kPicaCarriedRttMaxIdleFrames) noexcept {
    return currentFrame > lastUsedFrame && (currentFrame - lastUsedFrame) >= maxIdleFrames;
}

[[nodiscard]] constexpr bool PicaCarriedRttShouldAgeOutForTarget(
    uint32_t width, uint32_t height, uint64_t targetBytes, uint64_t currentFrame, uint64_t lastUsedFrame,
    uint64_t totalCarriedBytes, size_t totalCarriedCount, uint64_t maxBytes = kPicaCarriedRttMaxBytes,
    size_t maxCount = kPicaCarriedRttMaxCount, uint64_t maxIdleFrames = kPicaCarriedRttMaxIdleFrames) noexcept {
    if (!PicaCarriedRttShouldAgeOut(currentFrame, lastUsedFrame, maxIdleFrames)) {
        return false;
    }
    if (PicaCarriedRttIsSmallProtected(width, height, targetBytes) &&
        totalCarriedBytes <= maxBytes && totalCarriedCount <= maxCount) {
        return false;
    }
    return true;
}

// Dock/undock Reset(/*preserveDisplays=*/true) retention policy:
// - Keep copy surfaces/producers/pins across dock scale changes (only clearing
//   screen-scale derived copies), freeing everything on shutdown (false).
// - Keep direct RTT snapshots whose PicaColorTargetKey survived into carried RTTs.
[[nodiscard]] constexpr bool PicaResetShouldPreserveCopySurfaces(bool preserveDisplays) noexcept {
    return preserveDisplays;
}

[[nodiscard]] constexpr bool PicaResetShouldPreserveDirectRttSnapshot(
    bool preserveDisplays, bool keySurvivedInCarriedRtts) noexcept {
    return preserveDisplays && keySurvivedInCarriedRtts;
}

[[nodiscard]] constexpr bool PicaKeepRttAcrossScaleChange(uint32_t width, uint32_t height,
                                                          uint64_t writeSerial, bool hasMemory,
                                                          uint64_t carriedBytes,
                                                          uint64_t targetBytes) noexcept {
    if (writeSerial == 0U || !hasMemory || width == 0U || height == 0U) {
        return false;
    }
    if (static_cast<uint64_t>(width) * height > kPicaCarriedRttMaxTexels) {
        return false;
    }
    return carriedBytes <= kPicaCarriedRttMaxBytes && targetBytes <= kPicaCarriedRttMaxBytes - carriedBytes;
}

struct PicaCarriedRttCandidate {
    size_t Index = 0U;
    uint32_t Width = 0U;
    uint32_t Height = 0U;
    uint64_t WriteSerial = 0U;
    bool HasMemory = false;
    uint64_t Bytes = 0U;
    uint64_t LastUsedFrame = 0U;
};

// Selects which written <=256x256 targets survive a dock/undock scale change
// within `maxBytes` and `maxCount`: small protected RTTs (<= 128x128 or
// <= 256 KiB, such as 64x64 Mii faces) survive regardless of idle age under
// budget/count and sort ahead of larger 256x256 RTTs; larger RTTs still age out
// past `maxIdleFrames`.
[[nodiscard]] inline std::vector<size_t> SelectPicaCarriedRttCandidates(
    const std::vector<PicaCarriedRttCandidate>& candidates, uint64_t currentFrame,
    uint64_t maxBytes = kPicaCarriedRttMaxBytes,
    uint64_t maxIdleFrames = kPicaCarriedRttMaxIdleFrames,
    size_t maxCount = kPicaCarriedRttMaxCount) {
    std::vector<PicaCarriedRttCandidate> eligible;
    eligible.reserve(candidates.size());
    for (const PicaCarriedRttCandidate& c : candidates) {
        if (c.WriteSerial == 0U || !c.HasMemory || c.Width == 0U || c.Height == 0U) {
            continue;
        }
        if (static_cast<uint64_t>(c.Width) * c.Height > kPicaCarriedRttMaxTexels) {
            continue;
        }
        const bool smallProtected = PicaCarriedRttIsSmallProtected(c.Width, c.Height, c.Bytes);
        if (!smallProtected && PicaCarriedRttShouldAgeOut(currentFrame, c.LastUsedFrame, maxIdleFrames)) {
            continue;
        }
        eligible.push_back(c);
    }
    std::sort(eligible.begin(), eligible.end(),
              [](const PicaCarriedRttCandidate& a, const PicaCarriedRttCandidate& b) noexcept {
                  const bool aSmall = PicaCarriedRttIsSmallProtected(a.Width, a.Height, a.Bytes);
                  const bool bSmall = PicaCarriedRttIsSmallProtected(b.Width, b.Height, b.Bytes);
                  if (aSmall != bSmall) return aSmall;
                  if (a.Bytes != b.Bytes) return a.Bytes < b.Bytes;
                  if (a.LastUsedFrame != b.LastUsedFrame) return a.LastUsedFrame > b.LastUsedFrame;
                  if (a.WriteSerial != b.WriteSerial) return a.WriteSerial > b.WriteSerial;
                  return a.Index < b.Index;
              });
    std::vector<size_t> selected;
    selected.reserve(std::min(eligible.size(), maxCount));
    uint64_t carriedBytes = 0U;
    for (const PicaCarriedRttCandidate& c : eligible) {
        if (selected.size() >= maxCount) {
            break;
        }
        if (carriedBytes <= maxBytes && c.Bytes <= maxBytes - carriedBytes) {
            carriedBytes += c.Bytes;
            selected.push_back(c.Index);
        }
    }
    return selected;
}

// True when a live GPU render target matches a direct 2D texture sample (a
// draw reading a rendered framebuffer without an intervening TextureCopy).
[[nodiscard]] constexpr bool PicaDirectRttTargetMatches(
    uint64_t targetNamespace, uint32_t targetColorAddress, uint16_t targetWidth, uint16_t targetHeight,
    uint8_t targetColorFormat, uint64_t targetWriteSerial, uint64_t drawNamespace, uint32_t texturePhysicalAddress,
    uint32_t textureWidth, uint32_t textureHeight, uint8_t textureFormat) noexcept {
    if (targetWriteSerial == 0U || texturePhysicalAddress == 0U) {
        return false;
    }
    if (targetNamespace != drawNamespace || targetColorAddress != texturePhysicalAddress) {
        return false;
    }
    if (targetWidth != textureWidth || targetHeight != textureHeight) {
        return false;
    }
    return PicaRawCopy::FramebufferFormatMatchesTextureFormat(targetColorFormat, textureFormat);
}

// ---- display transfer -------------------------------------------------------

// Ranks render targets sharing a colour VRAM address with a display transfer:
//   2 = exact native dimension match (or exact width covering offset + output,
//       or exact OutputHeight match when scaling == 0 at offset 0 so WriteSerial
//       breaks the tie between a shared 240x400 upper target and a 240x320 lower target)
//   1 = containing target (sub-rectangle transfer inside a larger target)
//   0 = fallback (mismatched dimensions before the matching target exists)
[[nodiscard]] constexpr uint32_t PicaTransferTargetMatchTier(
    uint32_t targetWidth, uint32_t targetHeight, uint32_t inputWidth, uint32_t inputHeight,
    uint32_t inputLineOffset, uint32_t outputHeight, uint32_t scaling = 0U) noexcept {
    if (inputLineOffset == 0U) {
        if (targetWidth == inputWidth && targetHeight == inputHeight) {
            return 2U;
        }
        // Titles sharing a 240x400 colour buffer across top and bottom screens
        // may issue the lower-screen display transfer with InputSize=240x400
        // (stride height) and OutputSize=240x320 while drawing the lower screen
        // into a 240x320 render target at the same address. Rank it at tier 2
        // (only when unscaled) so WriteSerial recency selects whichever target
        // was drawn most recently without letting a stale short target beat a
        // live full-height target.
        if (scaling == 0U && outputHeight != 0U && outputHeight < inputHeight &&
            targetWidth == inputWidth && targetHeight == outputHeight) {
            return 2U;
        }
        if (targetWidth >= inputWidth && targetHeight >= inputHeight) {
            return 1U;
        }
        if (scaling == 0U && outputHeight != 0U && outputHeight < inputHeight &&
            targetWidth >= inputWidth && targetHeight == outputHeight) {
            return 1U;
        }
        return 0U;
    }
    if (targetHeight <= inputLineOffset) {
        return 0U;
    }
    const uint32_t neededHeight = inputLineOffset + std::max(outputHeight, uint32_t{1U});
    if (targetWidth == inputWidth && targetHeight >= neededHeight) {
        return 2U;
    }
    if (targetWidth >= inputWidth) {
        return 1U;
    }
    return 0U;
}

struct PicaTransferPlan {
    bool Valid = false;
    const char* Error = nullptr;
    uint32_t OutputWidth = 0;  // native, in source pixels' terms
    uint32_t OutputHeight = 0;
    bool Linear = false;       // 2:1 box filter (scaling 1 or 2)
    uint32_t SourceY = 0;      // host Y offset into the source target
    uint32_t SourceWidth = 0;  // host pixels read from the target
    uint32_t SourceHeight = 0;
    uint32_t AllocWidth = 0;   // display image
    uint32_t AllocHeight = 0;
    uint32_t ContentWidth = 0; // host pixels written into it
    uint32_t ContentHeight = 0;
    bool Flip = false;         // scanout reads the image upside down
};

[[nodiscard]] constexpr bool PicaTransferFlipFromFlags(uint32_t flags) noexcept {
    const bool inputLinear = (flags & (1U << 1U)) != 0U;
    const bool dontSwizzle = (flags & (1U << 5U)) != 0U;
    return (!inputLinear != (inputLinear != dontSwizzle)) ^ ((flags & 1U) != 0U);
}

// SubmitPicaDisplayTransfer of the GL backend, minus dynamic resolution
// (scale == allocation scale): the extents of the copy into the display
// image (keyed by namespace and output address) and the scanout flip.
[[nodiscard]] inline PicaTransferPlan PlanPicaTransfer(const Renderer3ds::PicaDisplayTransferView& transfer,
                                                       uint32_t sourceNativeWidth, uint32_t sourceNativeHeight,
                                                       float scale, float scaleY, uint32_t targetWidth,
                                                       uint32_t targetHeight, float allocScale = 0.0F,
                                                       float allocScaleY = 0.0F, bool ssaaHalfX = false) noexcept {
    PicaTransferPlan plan;
    const auto fail = [&](const char* why) {
        plan.Error = why;
        return plan;
    };
    if (transfer.InputPhysicalAddress == 0U || transfer.OutputPhysicalAddress == 0U || transfer.InputWidth == 0U ||
        transfer.InputHeight == 0U || transfer.OutputWidth == 0U || transfer.OutputHeight == 0U) {
        return fail("PICA display transfer is incomplete");
    }
    const uint32_t scaling = (transfer.Flags >> 24U) & 3U;
    // Bit 16 (block_32) is ignored, as Azahar (regs_external.h: unimplemented):
    // the copy reads the host target, whatever its guest tiling.
    if ((transfer.Flags & 8U) != 0U || scaling > 2U) {
        return fail("PICA display transfer mode is unsupported");
    }
    const auto scaledY = [&](uint32_t native) {
        return static_cast<uint32_t>(std::lround(static_cast<float>(native) * scaleY));
    };
    // Sub-rectangle source (e.g. a 240x320 bottom screen drawn inside a larger
    // shared render target at InputLineOffset = 80 or 112): memory row y maps
    // to attachment row (sourceNativeHeight - 1 - y), so reading readRows
    // consecutive memory rows starting at InputLineOffset reads attachment rows
    // [sourceNativeHeight - InputLineOffset - readRows, sourceNativeHeight - InputLineOffset).
    uint32_t effectiveSourceHeight = sourceNativeHeight;
    uint32_t effectiveInputHeight = transfer.InputHeight;
    if (transfer.InputLineOffset == 0U && scaling == 0U &&
        sourceNativeHeight == transfer.OutputHeight && transfer.InputHeight > sourceNativeHeight) {
        effectiveInputHeight = sourceNativeHeight;
    }
    const bool subRect = transfer.InputLineOffset != 0U || effectiveInputHeight < sourceNativeHeight;
    if (subRect) {
        if (transfer.InputLineOffset >= sourceNativeHeight) {
            return fail("PICA display transfer starts past its target");
        }
        const uint32_t subRows = std::min<uint32_t>(transfer.InputHeight, sourceNativeHeight - transfer.InputLineOffset);
        effectiveSourceHeight = subRows;
        if (transfer.InputLineOffset != 0U) {
            effectiveInputHeight = subRows;
        }
    }
    plan.OutputWidth = std::max<uint32_t>(
        1U, static_cast<uint32_t>((static_cast<uint64_t>(transfer.OutputWidth) * sourceNativeWidth +
                                   transfer.InputWidth / 2U) /
                                  transfer.InputWidth));
    plan.OutputHeight = std::max<uint32_t>(
        1U, static_cast<uint32_t>((static_cast<uint64_t>(transfer.OutputHeight) * effectiveSourceHeight +
                                   effectiveInputHeight / 2U) /
                                  effectiveInputHeight));
    const uint32_t horizontalSamples = scaling != 0U ? 2U : 1U;
    const uint32_t verticalSamples = scaling == 2U ? 2U : 1U;
    if (static_cast<uint64_t>(plan.OutputWidth) * horizontalSamples > sourceNativeWidth ||
        static_cast<uint64_t>(plan.OutputHeight) * verticalSamples > effectiveSourceHeight) {
        return fail("PICA display transfer samples out of bounds");
    }
    if (subRect) {
        const uint32_t readRows = plan.OutputHeight * verticalSamples;
        const uint32_t firstRow = sourceNativeHeight - transfer.InputLineOffset - readRows;
        plan.SourceY = std::min<uint32_t>(scaledY(firstRow), targetHeight);
    }
    // Dynamic resolution (gl_pica_dynamic_scale.h): the source may be drawn
    // below its allocation scale. The display image keeps the allocation's
    // extent (never reallocated as the scale moves) and the copy fills its
    // bottom-left part, the content the scanout reads.
    if (!(allocScale > 0.0F)) {
        allocScale = scale;
    }
    if (!(allocScaleY > 0.0F)) {
        allocScaleY = scaleY;
    }
    const float outScale = ssaaHalfX ? scale * 2.0F : scale;
    const float outAllocScale = ssaaHalfX ? allocScale * 2.0F : allocScale;
    plan.AllocWidth = ScaledExtent(plan.OutputWidth, outAllocScale);
    plan.AllocHeight = std::max<uint32_t>(
        1U, static_cast<uint32_t>(std::lround(static_cast<float>(plan.OutputHeight) * allocScaleY)));
    plan.ContentWidth = std::min(plan.AllocWidth, ScaledExtent(plan.OutputWidth, outScale));
    plan.ContentHeight = std::min(plan.AllocHeight, std::max<uint32_t>(1U, scaledY(plan.OutputHeight)));
    plan.SourceWidth = std::min<uint32_t>(ScaledExtent(plan.OutputWidth * horizontalSamples, scale), targetWidth);
    const uint32_t availHeight = targetHeight > plan.SourceY ? targetHeight - plan.SourceY : 0U;
    plan.SourceHeight = std::min<uint32_t>(scaledY(plan.OutputHeight * verticalSamples), availHeight);
    // Only request a 2:1 box-filter blit when host extents actually downsample;
    // half-X SSAA targets already match output pixels 1:1 and can scan out directly.
    plan.Linear =
        scaling != 0U && (plan.SourceWidth != plan.ContentWidth || plan.SourceHeight != plan.ContentHeight);
    plan.Flip = PicaTransferFlipFromFlags(transfer.Flags);
    plan.Valid = plan.SourceWidth > 0U && plan.SourceHeight > 0U;
    return plan;
}

// Computes the exact host texel rectangle read from a source render target by a
// display transfer (accounting for SourceY, SourceWidth/Height, and optional
// ScanoutCrop + Flip). Used on 256x416 padded top targets to trim unused 16px
// overscan padding from MSAA resolves without ever clipping active content.
[[nodiscard]] constexpr PicaRect PlanPicaTransferReadRect(
    const PicaTransferPlan& plan, uint32_t targetExtentWidth, uint32_t targetExtentHeight,
    uint16_t cropX = 0U, uint16_t cropY = 0U, uint16_t cropW = 0U, uint16_t cropH = 0U) noexcept {
    if (!plan.Valid || targetExtentWidth == 0U || targetExtentHeight == 0U) {
        return {};
    }
    uint32_t x0 = 0U;
    uint32_t y0 = plan.SourceY;
    uint32_t x1 = std::min<uint32_t>(plan.SourceWidth, targetExtentWidth);
    uint32_t y1 = std::min<uint32_t>(plan.SourceY + plan.SourceHeight, targetExtentHeight);
    const bool hasCrop =
        plan.OutputWidth > 0U && plan.OutputHeight > 0U && cropW > 0U && cropH > 0U &&
        static_cast<uint32_t>(cropX) + cropW <= plan.OutputWidth &&
        static_cast<uint32_t>(cropY) + cropH <= plan.OutputHeight &&
        (cropX != 0U || cropY != 0U || cropW != plan.OutputWidth || cropH != plan.OutputHeight);
    if (hasCrop) {
        const uint32_t vFirst = plan.Flip ? (plan.OutputHeight - cropY - cropH) : cropY;
        const uint32_t cx0 = static_cast<uint32_t>(
            (static_cast<uint64_t>(cropX) * plan.SourceWidth) / plan.OutputWidth);
        const uint32_t cx1 = static_cast<uint32_t>(
            (static_cast<uint64_t>(cropX + cropW) * plan.SourceWidth + plan.OutputWidth - 1U) /
            plan.OutputWidth);
        const uint32_t cy0 = static_cast<uint32_t>(
            (static_cast<uint64_t>(vFirst) * plan.SourceHeight) / plan.OutputHeight);
        const uint32_t cy1 = static_cast<uint32_t>(
            (static_cast<uint64_t>(vFirst + cropH) * plan.SourceHeight + plan.OutputHeight - 1U) /
            plan.OutputHeight);
        x0 = std::min<uint32_t>(cx0, targetExtentWidth);
        x1 = std::min<uint32_t>(cx1, targetExtentWidth);
        y0 = std::min<uint32_t>(plan.SourceY + cy0, targetExtentHeight);
        y1 = std::min<uint32_t>(plan.SourceY + cy1, targetExtentHeight);
    }
    if (x1 <= x0 || y1 <= y0) {
        return {};
    }
    return {static_cast<int32_t>(x0), static_cast<int32_t>(y0),
            static_cast<int32_t>(x1 - x0), static_cast<int32_t>(y1 - y0)};
}

// Computes the exact sub-rectangle to resolve from 2DMS ColorMsaa -> 1x Color
// via dkCmdBufBlitImage(..., DkBlitFlag_FilterLinear, 0). Restricts resolves to
// active DRS Extent (honoring SsaaHalfX content width and optional tracked
// 256x416 overscan bounds unioned with MSAA drawn viewport bounds + 4px guard
// margin), clamped strictly inside [0, allocWidth) x [0, allocHeight).
[[nodiscard]] constexpr PicaRect PlanPicaMsaaResolveRect(
    uint32_t contentWidth, uint32_t extentHeight,
    uint32_t allocWidth, uint32_t allocHeight,
    bool fullExtent = false,
    const PicaRect* primaryTransferRect = nullptr,
    const PicaRect* drawnBoundsRect = nullptr) noexcept {
    if (allocWidth == 0U || allocHeight == 0U) {
        return {};
    }
    const uint32_t maxW = (contentWidth > 0U && contentWidth < allocWidth) ? contentWidth : allocWidth;
    const uint32_t maxH = (extentHeight > 0U && extentHeight < allocHeight) ? extentHeight : allocHeight;
    if (fullExtent || primaryTransferRect == nullptr ||
        primaryTransferRect->Width <= 0 || primaryTransferRect->Height <= 0) {
        return {0, 0, static_cast<int32_t>(maxW), static_cast<int32_t>(maxH)};
    }
    constexpr int32_t kGuardPx = 4;
    int32_t rx0 = std::max<int32_t>(0, primaryTransferRect->X - kGuardPx);
    int32_t ry0 = std::max<int32_t>(0, primaryTransferRect->Y - kGuardPx);
    int32_t rx1 = std::min<int32_t>(static_cast<int32_t>(maxW),
                                    primaryTransferRect->X + primaryTransferRect->Width + kGuardPx);
    int32_t ry1 = std::min<int32_t>(static_cast<int32_t>(maxH),
                                    primaryTransferRect->Y + primaryTransferRect->Height + kGuardPx);
    if (drawnBoundsRect != nullptr && drawnBoundsRect->Width > 0 && drawnBoundsRect->Height > 0) {
        rx0 = std::min<int32_t>(rx0, std::max<int32_t>(0, drawnBoundsRect->X));
        ry0 = std::min<int32_t>(ry0, std::max<int32_t>(0, drawnBoundsRect->Y));
        rx1 = std::max<int32_t>(rx1, std::min<int32_t>(static_cast<int32_t>(maxW),
                                                       drawnBoundsRect->X + drawnBoundsRect->Width));
        ry1 = std::max<int32_t>(ry1, std::min<int32_t>(static_cast<int32_t>(maxH),
                                                       drawnBoundsRect->Y + drawnBoundsRect->Height));
    }
    if (rx1 <= rx0 || ry1 <= ry0) {
        return {0, 0, static_cast<int32_t>(maxW), static_cast<int32_t>(maxH)};
    }
    return {rx0, ry0, rx1 - rx0, ry1 - ry0};
}

// Whether a plain (non-TextureCopy, non-CopyDisplayTransfer) PICA display
// transfer can ever be scanned out to one of the two physical 3DS LCD screens.
// Deko3D's mDisplays map is strictly scanout-only (never sampled as a PICA
// texture and never read back to guest RAM), so unpresented non-LCD transfers
// such as 2x2 VRAM downsample copies (256x200 scaling=2, 32x64, or tiled
// dont_swizzle outputs) can skip their offscreen blit and DkBarrier_Full pair.
[[nodiscard]] constexpr bool IsPresentablePicaLcdDisplayTransfer(uint32_t flags, uint32_t outputWidth,
                                                                 uint32_t outputHeight) noexcept {
    if ((flags & 0x20U) != 0U) {
        return false;
    }
    const uint32_t scaling = (flags >> 24U) & 3U;
    if (outputWidth != 240U && outputWidth != 256U) {
        return false;
    }
    const bool isUpperLcd = scaling <= 2U && (outputHeight == 400U || outputHeight == 416U);
    const bool isLowerLcd = scaling <= 1U && outputHeight > 0U && outputHeight <= 320U;
    return isUpperLcd || isLowerLcd;
}

struct PicaScanoutPlacement {
    PicaRect Viewport;
    bool CoversWindow = false;
};

// Presentation of a portrait display image on the window (GL scanout): the
// transposed logical extent, widened like its target, fitted and centred.
// `allocScale` is the source target's allocation scale.
[[nodiscard]] inline PicaScanoutPlacement PlanPicaScanout(uint32_t outputWidth, uint32_t outputHeight,
                                                          uint32_t displayAllocHeight, float allocScale,
                                                          uint32_t windowWidth, uint32_t windowHeight) noexcept {
    PicaScanoutPlacement placement;
    const float presentedWidth = static_cast<float>(outputHeight) * static_cast<float>(displayAllocHeight) /
                                 (static_cast<float>(outputHeight) * allocScale);
    const float presentedHeight = static_cast<float>(outputWidth);
    const float scale = std::min(static_cast<float>(windowWidth) / presentedWidth,
                                 static_cast<float>(windowHeight) / presentedHeight);
    int width = std::max(1, static_cast<int>(std::lround(presentedWidth * scale)));
    int height = std::max(1, static_cast<int>(std::lround(presentedHeight * scale)));
    const int ww = static_cast<int>(windowWidth);
    const int wh = static_cast<int>(windowHeight);
    if (std::abs(width - ww) <= 2) {
        width = ww;
    }
    if (std::abs(height - wh) <= 2) {
        height = wh;
    }
    placement.Viewport = {(ww - width) / 2, (wh - height) / 2, width, height};
    placement.CoversWindow = placement.Viewport.X <= 0 && placement.Viewport.Y <= 0 &&
                             placement.Viewport.X + width >= ww && placement.Viewport.Y + height >= wh;
    return placement;
}

// Centered TV overscan safe area for config/screen_scale (92..100%).
// At 100%, returns the exact full window {0, 0, windowWidth, windowHeight}
// with zero overhead. Below 100%, rounds to even dimensions centered inside
// the window so letterbox margins remain symmetric on both sides.
[[nodiscard]] inline PicaRect ComputePicaScreenSafeArea(uint32_t windowWidth, uint32_t windowHeight,
                                                        uint8_t screenScalePercent) noexcept {
    const int ww = static_cast<int>(windowWidth);
    const int wh = static_cast<int>(windowHeight);
    if (ww <= 0 || wh <= 0 || screenScalePercent >= 100U) {
        return {0, 0, ww, wh};
    }
    const int clamped = std::clamp<int>(static_cast<int>(screenScalePercent), 92, 100);
    int safeW = static_cast<int>(std::lround(static_cast<double>(ww) * static_cast<double>(clamped) / 100.0));
    int safeH = static_cast<int>(std::lround(static_cast<double>(wh) * static_cast<double>(clamped) / 100.0));
    if (ww >= 2) {
        safeW = std::clamp(safeW & ~1, 2, ww);
    } else {
        safeW = std::max(1, safeW);
    }
    if (wh >= 2) {
        safeH = std::clamp(safeH & ~1, 2, wh);
    } else {
        safeH = std::max(1, safeH);
    }
    return {(ww - safeW) / 2, (wh - safeH) / 2, safeW, safeH};
}

// Fits the primary scanout inside the active TV overscan safe area.
// CoversWindow is true only when screenScalePercent >= 100 and the viewport
// covers the full physical swapchain window (guaranteeing black border clear
// whenever Screen size < 100%).
[[nodiscard]] inline PicaScanoutPlacement PlanPicaScanoutInSafeArea(
    uint32_t outputWidth, uint32_t outputHeight, uint32_t displayAllocHeight, float allocScale,
    uint32_t windowWidth, uint32_t windowHeight, uint8_t screenScalePercent) noexcept {
    const PicaRect safe = ComputePicaScreenSafeArea(windowWidth, windowHeight, screenScalePercent);
    if (safe.Width <= 0 || safe.Height <= 0) {
        return {};
    }
    PicaScanoutPlacement placement = PlanPicaScanout(
        outputWidth, outputHeight, displayAllocHeight, allocScale,
        static_cast<uint32_t>(safe.Width), static_cast<uint32_t>(safe.Height));
    placement.Viewport.X += safe.X;
    placement.Viewport.Y += safe.Y;
    const int ww = static_cast<int>(windowWidth);
    const int wh = static_cast<int>(windowHeight);
    placement.CoversWindow = screenScalePercent >= 100U &&
                             placement.Viewport.X <= 0 && placement.Viewport.Y <= 0 &&
                             placement.Viewport.X + placement.Viewport.Width >= ww &&
                             placement.Viewport.Y + placement.Viewport.Height >= wh;
    return placement;
}

// Whether SubmitPicaDisplayTransfer can scan out `source->Color` directly
// without copying into a separate PicaDisplay image (including when dynamic
// resolution or a sub-rectangle lower screen such as 240x320 inside a 240x400
// target draws into a ContentWidth x ContentHeight bottom-left sub-rectangle
// of the larger target allocation; 2:1 box-filtered downsamples have
// SourceWidth > ContentWidth and keep the 2D-engine blit).
[[nodiscard]] constexpr bool CanDirectScanoutPicaTransfer(
    bool directScanoutEnabled, bool hasValidSlot, const PicaTransferPlan& plan,
    uint32_t sourceAllocWidth, uint32_t sourceAllocHeight) noexcept {
    return directScanoutEnabled && hasValidSlot && plan.Valid && !plan.Linear && plan.SourceY == 0U &&
           plan.ContentWidth > 0U && plan.ContentHeight > 0U &&
           plan.SourceWidth == plan.ContentWidth && plan.SourceHeight == plan.ContentHeight &&
           plan.ContentWidth <= plan.AllocWidth && plan.ContentHeight <= plan.AllocHeight &&
           plan.AllocWidth <= sourceAllocWidth && plan.AllocHeight <= sourceAllocHeight;
}

// How SubmitPicaDisplayTransfer handles a transfer when direct scanout is
// eligible: if a copy-on-write snapshot already captured this exact
// CompletionId before the live colour target was overwritten (e.g. a shared
// colour VRAM clear or redraw), reuse that captured display image instead of
// scanning out the overwritten live target.
enum class PicaDirectSnapshotAction : uint8_t {
    ScanoutLiveTarget = 0,
    ReuseCapturedDisplay = 1,
    CopyToDisplay = 2,
};

[[nodiscard]] constexpr PicaDirectSnapshotAction PlanPicaDirectSnapshot(
    bool canDirectScanout, bool present, uint64_t transferCompletionId,
    bool hasCapturedDisplay, uint64_t capturedDisplayCompletionId) noexcept {
    if (present && transferCompletionId != 0U && hasCapturedDisplay &&
        capturedDisplayCompletionId == transferCompletionId) {
        return PicaDirectSnapshotAction::ReuseCapturedDisplay;
    }
    if (canDirectScanout) {
        return PicaDirectSnapshotAction::ScanoutLiveTarget;
    }
    return PicaDirectSnapshotAction::CopyToDisplay;
}

// A deferred (unpresented) direct transfer repeats a CompletionId whose
// copy-on-write snapshot was already captured, but the live colour target has
// since been written again (newer Version). Discard that snapshot so Present
// scans out the newer live picture (a replayed/interpolated 60 FPS pass of an
// exclusive upper target) ONLY when the live target can still be trusted to
// hold this screen's picture. When the target has been latched as a shared output
// (one VRAM colour buffer feeding both the upper LCD and a lower/overlay
// output, e.g. a shared-target 20 Hz map) or is overwritten again later in the same
// sample, the newer Version is the OTHER screen's pass: keep the captured
// snapshot, which is the only correct copy of this CompletionId.
[[nodiscard]] constexpr bool ShouldDiscardStaleDirectSnapshot(
    uint64_t transferCompletionId, bool hasCapturedDisplay, uint64_t capturedDisplayCompletionId,
    bool capturedCopyMatchesLiveVersion, bool multiScreenTarget,
    bool overwrittenLaterInSample) noexcept {
    return transferCompletionId != 0U && hasCapturedDisplay &&
           capturedDisplayCompletionId == transferCompletionId &&
           !capturedCopyMatchesLiveVersion && !multiScreenTarget && !overwrittenLaterInSample;
}

// Non-primary presentations (PiP / overlay) and targets sharing a colour VRAM
// address may be overwritten before or between PresentExisting calls (e.g.
// when another screen clears a shared VRAM address). Arm the copy-on-write
// snapshot guard only in those cases so exclusive primary targets never
// allocate unused full-screen display images for unpresented frames.
[[nodiscard]] constexpr bool ShouldArmDirectSnapshot(
    bool colorAddressShared, Renderer3ds::PicaPresentationMode mode) noexcept {
    return colorAddressShared || mode != Renderer3ds::PicaPresentationMode::Replace;
}

[[nodiscard]] constexpr bool ShouldKeepDirectSnapshotAfterPresent(
    bool colorAddressShared, Renderer3ds::PicaPresentationMode mode) noexcept {
    return ShouldArmDirectSnapshot(colorAddressShared, mode);
}

// Latch a target as a persistently shared output only when it is used as a
// non-primary presentation (PiP/overlay) or a sub-rectangle slice inside a
// shared framebuffer (InputLineOffset != 0). Do not latch on AA/widescreen
// dimension differences or single-frame SharedColorTarget hints, which would
// defeat zero-copy direct scanout on exclusive primary targets.
[[nodiscard]] constexpr bool ShouldLatchSharedOutputTarget(
    Renderer3ds::PicaPresentationMode mode, uint32_t inputLineOffset) noexcept {
    return mode != Renderer3ds::PicaPresentationMode::Replace || inputLineOffset != 0U;
}

// Keep a latched shared-output target active only while non-primary or
// sub-rectangle transfers are actively occurring on it (within the last 2
// frames). Once a title switches back to exclusive single-screen presentation,
// auto-expiring the latch avoids a wasted full-screen CoW blit + DkBarrier_Full
// on every subsequent colour clear, while explicit per-frame SharedColorTarget
// hints still arm CoW protection immediately if sharing resumes.
constexpr uint64_t kSharedOutputTargetExpiryFrames = 2U;

[[nodiscard]] constexpr bool IsSharedOutputTargetActive(
    bool latched, uint64_t currentFrame, uint64_t lastSharedFrame) noexcept {
    return latched && currentFrame >= lastSharedFrame &&
           (currentFrame - lastSharedFrame) <= kSharedOutputTargetExpiryFrames;
}

// Snapshot-preservation decisions (keep a captured display snapshot instead of
// scanning the live target out) need to recognise a multi-screen target across
// sub-60 Hz scenes, where the second output is fed less often than the 2-frame
// CoW window above (e.g. a 20 Hz overworld map rendering every 3rd refresh). This longer
// window still lets a title that returns to exclusive single-screen output
// regain live 60 FPS scanout within half a second.
constexpr uint64_t kSharedOutputMultiScreenExpiryFrames = 30U;

[[nodiscard]] constexpr bool IsMultiScreenOutputTarget(
    bool latched, uint64_t currentFrame, uint64_t lastSharedFrame) noexcept {
    return latched && currentFrame >= lastSharedFrame &&
           (currentFrame - lastSharedFrame) <= kSharedOutputMultiScreenExpiryFrames;
}

// True when a target genuinely shares VRAM between the primary top screen and
// a secondary/lower screen (or an aliased sibling colour target) AND recently
// fed a multi-screen output. Dedicated lower-screen targets (which never fed
// a primary top transfer and do not alias another colour target) return false
// so interpolated 60 FPS lower-screen updates are never frozen on Step's snapshot.
[[nodiscard]] constexpr bool IsPicaSharedMultiScreenTarget(
    bool hasPrimaryTopTransfer, bool colorAddressShared,
    bool sharedOutput, uint64_t frame, uint64_t sharedOutputLastFrame) noexcept {
    return (hasPrimaryTopTransfer || colorAddressShared) &&
           IsMultiScreenOutputTarget(sharedOutput, frame, sharedOutputLastFrame);
}

// True when DiscardSupersededPrimarySnapshot may drop a target's pending
// direct-scanout CoW snapshot at the start of a fresh presented execution list:
// post-present primary targets, secondary lower targets, and dedicated
// non-shared lower targets all supersede cleanly on the next rendered pass.
[[nodiscard]] constexpr bool ShouldDiscardPicaDirectSnapshotTarget(
    bool afterPrimaryPresent, bool secondaryLowerScreen,
    bool hasPrimaryTopTransfer, bool colorAddressShared) noexcept {
    return afterPrimaryPresent || secondaryLowerScreen ||
           (!hasPrimaryTopTransfer && !colorAddressShared);
}

// Preserve a target's pending copy-on-write direct snapshot before any draw
// that writes colour pixels into it (opaque or blended); depth-only prepass
// draws and colour-mask-zero stencil/depth draws leave colour untouched.
[[nodiscard]] constexpr bool ShouldPreserveDirectSnapshotOnDraw(
    bool depthOnly, uint8_t colorMask, bool targetHasPendingSnapshot) noexcept {
    return !depthOnly && colorMask != 0U && targetHasPendingSnapshot;
}

// When two PICA colour targets alias the same (namespace, physical address)
// with different formats or dimensions, writing colour to one advances its
// WriteSerial above the other (which can affect FindColor selection). Preserve
// any pending direct snapshot on sibling targets at that address first.
[[nodiscard]] constexpr bool ShouldPreserveSiblingDirectSnapshotOnDraw(
    bool depthOnly, uint8_t colorMask, uint64_t drawNamespace, uint32_t drawColorAddress,
    uint64_t siblingNamespace, uint32_t siblingColorAddress, bool siblingHasPendingSnapshot) noexcept {
    return !depthOnly && colorMask != 0U && drawColorAddress != 0U &&
           drawNamespace == siblingNamespace && drawColorAddress == siblingColorAddress &&
           siblingHasPendingSnapshot;
}

struct PicaScanoutUvParams {
    float Flip = 0.0F;
    float Reserved = 0.0F;
    float ScaleU = 1.0F;
    float ScaleV = 1.0F;
    float OffsetU = 0.0F;
    float OffsetV = 0.0F;
    float MinU = 0.0F;
    float MinV = 0.0F;
    float MaxU = 1.0F;
    float MaxV = 1.0F;
    float RcpTexU = 0.0F;
    float RcpTexV = 0.0F;
};
static_assert(sizeof(PicaScanoutUvParams) == 48);

// Identity-orientation UV payload for the 1-draw 3D fullscreen shader pass
// that seeds 2DMS ColorMsaa from 1x Color (using scanout_vsh + scanout_fxaa_fsh
// with Reserved=1.0 to disable portrait/landscape transpose and RcpTex=0.0 so
// scanout_fxaa_fsh skips the FXAA branch and emits an exact 1-tap copy).
[[nodiscard]] constexpr PicaScanoutUvParams BuildPicaMsaaSeedUvParams(
    uint32_t width, uint32_t height, uint32_t allocWidth, uint32_t allocHeight, bool clipYNegated) noexcept {
    PicaScanoutUvParams uv{};
    if (width == 0U || height == 0U || allocWidth == 0U || allocHeight == 0U) {
        return uv;
    }
    const float rcpW = 1.0F / static_cast<float>(allocWidth);
    const float rcpH = 1.0F / static_cast<float>(allocHeight);
    const float clampedW = static_cast<float>(width < allocWidth ? width : allocWidth);
    const float clampedH = static_cast<float>(height < allocHeight ? height : allocHeight);
    const float scaleU = clampedW * rcpW;
    const float scaleV = clampedH * rcpH;
    uv.Flip = clipYNegated ? 1.0F : 0.0F;
    uv.Reserved = 1.0F;
    uv.ScaleU = scaleU;
    uv.ScaleV = scaleV;
    uv.OffsetU = 0.0F;
    uv.OffsetV = 0.0F;
    uv.MinU = 0.5F * rcpW;
    uv.MinV = 0.5F * rcpH;
    uv.MaxU = (scaleU - 0.5F * rcpW) > uv.MinU ? (scaleU - 0.5F * rcpW) : uv.MinU;
    uv.MaxV = (scaleV - 0.5F * rcpH) > uv.MinV ? (scaleV - 0.5F * rcpH) : uv.MinV;
    uv.RcpTexU = 0.0F;
    uv.RcpTexV = 0.0F;
    return uv;
}

// Uniform payload for tools/sm3dl/deko3d_scanout/scanout_post_fsh.glsl (the
// 3D-only remaster pass, config/post_grade): the scanout UV block, then the
// post parameters as three std140 vec4s.
struct PicaScanoutPostParams {
    PicaScanoutUvParams Uv;
    float Fxaa = 0.0F;             // 1: FXAA on edge pixels
    float SharpenStrength = 0.0F;  // CAS sharpness [0, 1]
    float SharpenLimit = 0.0F;     // max per-channel sharpening change
    float Grade = 0.0F;            // 1: filmic grade
    float Exposure = 1.0F;         // linear multiplier
    float Gamma = 1.0F;
    float Saturation = 0.0F;       // Tonemap.fx saturation, (-1, 1)
    float Vibrance = 0.0F;
    float Lift = 1.0F;             // mid-tone lift k, 0 and 1 stay fixed; 1 = off
    float BloomMix = 0.0F;         // PD80 BloomMix of the screen-blended bloom image (0 = off)
    float Lightroom = 0.0F;        // 1: qUINT Lightroom palette
    float AoFarFade = 0.0F;        // AO fades out as |depth - far pivot| drops from this to 0.4x it (0 = off)
    float LightroomHue[8] = {};    // band target hues (red, orange, yellow, green, aqua, blue, magenta)
    float LightroomSat[8] = {};    // band saturation scales
    float GiStrength = 0.0F;       // fake GI shadow fill from the bloom image's local luma (0 = off)
    float GiSaturation = 0.0F;     // 0: neutral fill, 1: fill in the pixel's own hue
    float GiBlackFade = 1.0F;      // luma under which the fill fades to 0 (keeps the black point)
    float AoDebug = 0.0F;          // 0: off; 1: show the AO term; 2: show the depth (dev views)
    // Depth crease AO (pica_post4 / pica_post5): the scene depth bound at binding 2.
    float AoStrength = 0.0F;       // 0 = off
    float AoGain = 0.0F;           // relative crease depth -> occlusion
    float AoMaxRelative = 0.0F;    // relative depth gap at which a tap pair is ignored (no halos)
    float AoLightReduce = 0.0F;    // AO fades by this much at luma 1 (Glamarye reduce_ao_in_light_areas)
    float AoStepU = 0.0F;          // tap radius in uv along the target's X
    float AoStepV = 0.0F;          // and Y
    float AoPivot = 1.0F;          // depth value of the far side (1: z/w with far at 1; 0: reversed or w-buffer)
    float AoSign = 1.0F;           // +1 when larger depth values are farther
    // pica_post6: Tegra X1 AO variants + precomputed reciprocals.
    float AoPairMode = 0.0F;       // 0: four pairs (9 depth fetches); 1: two diagonal pairs (5 fetches)
    float AoAsymLimit = 0.0F;      // one-sided relative step at which a pair is dropped (silhouette halo; 0 = off)
    float AoInvHalfGap = 0.0F;     // precomputed 1 / max(AoMaxRelative * 0.5, 1e-6)
    float AoInvHalfAsym = 0.0F;    // precomputed 1 / max(AoAsymLimit * 0.5, 1e-6) (0 when AoAsymLimit == 0)
    // pica_post7: active sub-rect of the alloc-sized bloom image (DRS-safe).
    // Default (1, 1, 1, 1) samples the full [0, 1] bloom image.
    float BloomUvScaleU = 1.0F;    // contentBloomW / allocBloomW
    float BloomUvScaleV = 1.0F;    // contentBloomH / allocBloomH
    float BloomUvMaxU = 1.0F;      // (contentBloomW - 0.5) / allocBloomW (MinU = ScaleU - MaxU)
    float BloomUvMaxV = 1.0F;      // (contentBloomH - 0.5) / allocBloomH (MinV = ScaleV - MaxV)
    // pica_post8: CPU-precomputed post-pass constants.
    float CasPeak = 0.0F;          // -1 / mix(8, 5, clamp(SharpenStrength, 0, 1))
    float GiInvBlackFade = 0.0F;   // 1 / max(GiBlackFade, 1/256)
    float AoFarInvSpan = 0.0F;     // AoFarFade > 0 ? 1 / max(AoFarFade * 0.6, 1e-6) : 0
    float AoFarLo = 0.0F;          // AoFarFade * 0.4
    // pica_post9: Super-Wave 3 remaster extensions (all default 0 = off).
    float GiContrast = 0.0F;       // Glamayre multiplicative GI + adaptive local contrast (0 = legacy additive)
    float AoShine = 0.0F;          // convex ridge highlight pop from half-res AO .b channel (0 = off)
    float CasFarFade = 0.0F;       // depth-attenuated CAS reduction on distant pixels [0, 1] (0 = off)
    float CasFarRef = 0.0F;        // far depth reference e0 for CAS attenuation (default AoFar or 0.010)
    // pica_post10: pure edge-only silhouette post-AA (subpix=0) for hardware MSAA targets,
    // plus FXAA subpixel/interior blend cap [0, 1] for 1x FXAA targets (default 0.40).
    float EdgeAa = 0.0F;           // edge-only tangent smoothing strength on MSAA targets [0, 1] (0 = off)
    float FxaaSubpix = 0.40F;      // FXAA non-coherent/subpixel blend cap [0, 1] (default 0.40; 1.0 = legacy)
    float ReservedPost10Z = 0.0F;
    float ReservedPost10W = 0.0F;
};
static_assert(sizeof(PicaScanoutPostParams) == 288);

// The PD80-style bloom stage of the default cinematic preset (BloomMix 0.377,
// BloomLimit 0.28, GreyValue 0.333, BlurSigma 30 at BLOOM_QUALITY 2, i.e. 30
// pixels of a 1080p buffer). Thresholds at the adapted scene luma
// max(log-average, BloomLimit); darker scenes sit at that floor (most pixels
// under 0.28 linear), so a fixed 0.30 stands in for the adaptation and saves
// the luma mip chain and its feedback texture.
inline constexpr float kPicaBloomMix = 0.377F;
inline constexpr float kPicaBloomLimit = 0.28F;
inline constexpr float kPicaBloomGreyValue = 0.333F;
inline constexpr float kPicaBloomSceneLuma = 0.30F;
inline constexpr float kPicaBloomSigmaScreen = 30.0F / 1080.0F; // of the screen height
// Top-screen targets store the screen's vertical axis along X: Y spans the
// screen width, 400 / 240 of the height.
inline constexpr float kPicaBloomScreenAspect = 240.0F / 400.0F;
inline constexpr uint32_t kPicaBloomDownscale = 8U;
// Cap the internal bloom pyramid to handheld-3x equivalent (96x160) so docked
// 4.5x (1080p) and 2x-AA targets save 2.25x-4.5x bloom bandwidth and blur taps
// while producing a visually identical soft wide halo.
inline constexpr uint32_t kPicaBloomMaxWidth = 96U;
inline constexpr uint32_t kPicaBloomMaxHeight = 160U;
inline constexpr float kPicaBloomMaxSigmaTexels = 8.0F; // the blur shader reaches 24 texels = 3 sigma
// Mid-tone lift with bloom on (1 = off). With the fake GI fill below, a 1.15
// lift overshot target mid-tone brightness; tuning across dark interior
// scenes settled on 0.9 with GI 0.5: the stronger fill opens the shadows and
// the lower lift keeps mid-tones rich with fewer crushed blacks.
inline constexpr float kPicaBloomGradeLift = 0.9F;
// Fake GI (Glamarye Fast Effects "Fake GI" of the same preset: gi_strength
// 0.58, gi_saturation 0.5), screen-space and depth-free: the bloom down pass
// also writes the local mean luma of the graded scene into the bloom image's
// alpha, the blur passes spread it at the bloom sigma, and the post pass adds
// strength * localLuma * (1 - luma)^2 of fill to each pixel (in a mix of
// neutral grey and the pixel's own hue), fading out under GiBlackFade so
// blacks stay black. Dark pixels next to lit areas brighten, lit areas and
// dark rooms barely change: softer contrast at no extra texture fetch.
inline constexpr float kPicaFakeGiStrength = 0.5F;
inline constexpr float kPicaFakeGiSaturation = 0.5F;
inline constexpr float kPicaFakeGiBlackFade = 0.10F;
// Depth crease AO (stands in for Glamarye's depth AO of the same preset:
// ao_strength 0.83, ao_max_depth_diff 0.5, reduce_ao_in_light_areas 1). The
// 3D-only pass runs before the first HUD draw, so the scene's depth target is
// still intact: it is sampled at binding 2 (no copy, no readback). For each of
// four opposite tap pairs at the radius, the centre's depth against the mean
// of the pair, in the depth buffer's own z/w (affine in screen space across a
// plane, so flat floors and walls of any slope give exactly 0) and divided by
// the distance to the far pivot (relative depth, about dz/z, so the look is the
// same near and far). A pair whose taps differ from the centre by more than
// AoMaxRelative is dropped (a character in front of a far wall gets no halo);
// the sky and the far clear give no AO. 9 depth fetches per pixel.
// Sweep across interior and exterior scenes: radius 1.5 / gain 100 drew thin
// hard lines like outlines; 3.5 native pixels at gain 40 gives soft contact
// shading under foliage, props, and wall bases, and stays off flat ground
// and silhouettes (no halo around characters at gap 0.08).
inline constexpr float kPicaAoStrength = 0.9F;
inline constexpr float kPicaAoRadiusNative = 3.5F; // native 3DS pixels
inline constexpr float kPicaAoGain = 0.4F;          // x100 (ParsePicaPostTuning's range is [0, 4])
inline constexpr float kPicaAoMaxRelative = 0.08F;
inline constexpr float kPicaAoLightReduce = 0.5F;
// Outdoor scenes: a sky dome mesh sits near the far plane (1 - z/w around
// 0.0012..0.003 against 0.0025..0.005 for distant architecture, 0.010 for
// nearby characters, 0.034..0.041 for foreground geometry; measured with
// debug=2). Seen from inside, the dome's facets meet at concave edges that
// crease AO darkened into lines across the sky. The AO fades out between
// 1 - z/w = 0.010 (full) and 0.004 (none): contact shadows near the camera
// stay, the sky and far background get none (SSAO's usual distance fade).
inline constexpr float kPicaAoFarFade = 0.010F;
inline constexpr float kPicaAoGainScale = 100.0F;
// Two-pair AO (config/post_tune aopairs=2, Tegra X1 default): the diagonal
// pairs (r.x, +-r.y) at the full axis step. On a straight crease along a
// screen axis whose depth is linear in the distance to it, the four pairs give
// (1 + 0.7071 * 2) / 3 = 0.8047 of one crossing pair and the two diagonals
// 2 * w; w = (1 + sqrt 2) / 6 keeps that response equal (a 45 degree crease
// gets 0.71 of the four-pair value). 5 depth fetches per pixel instead of 9
// (-44.4% AO depth fetches, 0 extra passes).
inline constexpr float kPicaAoTwoPairWeight = 0.40236893F;
inline constexpr uint32_t kPicaAoDefaultPairs = 2U;
// Default one-sided relative step limit (aoasym=0.03): drops 5% foreground
// block silhouette halos against a background wall while keeping 1% wall-floor
// corners bit-identical. Overridable via config/post_tune aoasym=0.
inline constexpr float kPicaAoDefaultAsym = 0.03F;

// The default cinematic filmic grade and CAS sharpening: Exposure 0.11 EV,
// Gamma 1.271, Saturation -0.12, sharp_strength 0.75 / max_sharp_diff 0.1,
// plus the vibrance stand-in. These are the defaults of the post_tune grade
// keys below, so a title without a config/post_tune keeps exactly this look.
inline constexpr float kPicaGradeExposureEv = 0.11F;
inline constexpr float kPicaGradeExposure = 1.0792F; // 2^0.11
inline constexpr float kPicaGradeGamma = 1.271F;
inline constexpr float kPicaGradeSaturation = -0.12F;
inline constexpr float kPicaGradeVibrance = 0.15F;
inline constexpr float kPicaSharpenStrength = 0.75F;
inline constexpr float kPicaSharpenLimit = 0.10F;
// Clean FXAA subpixel / interior blend cap [0, 1]: coherent edges keep full
// 1.0 smoothing while isolated 1-px interior texture details cap blur at 0.40
// instead of smearing fine relief and fabric at legacy 1.0.
inline constexpr float kPicaFxaaSubpix = 0.40F;

// Look values that config/post_tune can override, for A/B sweeps and for a
// title's own look ("lift=1.0 gi=0.4 gisat=0.5 gifade=0.1"; any subset,
// unknown keys ignored). Defaults are the shipping constants above. The grade
// keys (ev, gamma, sat, vib, bloom, lr, cas, casmax) let a bright title
// keep its primaries: the cinematic default's gamma 1.271 darkens mid-tones
// and its Lightroom bands shift blue toward aqua and red toward orange.
struct PicaPostTuning {
    float Lift = kPicaBloomGradeLift;
    float GiStrength = kPicaFakeGiStrength;
    float GiSaturation = kPicaFakeGiSaturation;
    float GiBlackFade = kPicaFakeGiBlackFade;
    float Ao = kPicaAoStrength;
    float AoRadius = kPicaAoRadiusNative;
    float AoGain = kPicaAoGain;
    float AoMaxRelative = kPicaAoMaxRelative;
    float AoLightReduce = kPicaAoLightReduce;
    float AoFar = kPicaAoFarFade; // distance fade of the AO in |depth - far pivot| (0 = off)
    // 0: z/w with far at 1 (default), 1: reversed z/w (far at 0), 2: w-buffer (linear, far at 1 from 0)
    uint32_t AoDepthMode = 0U;
    uint32_t Debug = 0U; // 1: AO term, 2: depth
    // Tegra X1 AO variants: aopairs 2 (default, -44.4% depth fetches) or 4;
    // aoasym: one-sided relative step [0, 1] at which a tap pair is dropped
    // (0 = off; 0.03 default drops 5% block silhouette halos while keeping 1% corners).
    uint32_t AoPairs = kPicaAoDefaultPairs;
    float AoAsym = kPicaAoDefaultAsym;
    // Grade (both the grade-only and the bloom look). ev: exposure in EV
    // [-2, 2]; gamma (0.25, 4]; sat: Tonemap.fx saturation [-0.9, 0.9];
    // vib: vibrance [-1, 1]; cas: sharpen strength [0, 1] (0 = off); casmax:
    // max per-channel sharpen change [0, 0.5].
    float Exposure = kPicaGradeExposure;
    float Gamma = kPicaGradeGamma;
    float Saturation = kPicaGradeSaturation;
    float Vibrance = kPicaGradeVibrance;
    float SharpenStrength = kPicaSharpenStrength;
    float SharpenLimit = kPicaSharpenLimit;
    // Bloom look only. bloom: PD80 BloomMix [0, 1] (0 = no glow; the bloom
    // image is still made for the fake GI); lr: Lightroom palette strength
    // [0, 1] (0 = off, 1 = the preset's bands, between = the band shifts and
    // saturation offsets scaled).
    float BloomMix = kPicaBloomMix;
    float LightroomStrength = 1.0F;
    // bloomth: the bloom threshold luma [0.1, 0.95]. 0 keeps the shipping
    // max(kPicaBloomSceneLuma, kPicaBloomLimit) = 0.30, which suits darker
    // scenes; a bright title needs a higher one or the glow covers most
    // of the picture.
    float BloomThreshold = 0.0F;
    // Super-Wave 3 4K parity tuning (all default 0 = off so existing presets stay identical):
    // gicon [0, 2]: Glamayre multiplicative colored GI + adaptive local contrast (0 = legacy additive);
    // aoshine [0, 2]: convex ridge highlight pop from half-res AO depth curvature;
    // bloomadapt [0, 1]: PD80 scene-adaptive bloom threshold from 3x3 coarse scene luma;
    // bloomwide [0, 1]: 1/16 wide atmospheric halo composite weight into Bloom[2];
    // casfar [0, 1]: depth-attenuated CAS reduction on distant background pixels;
    // edgeaa [0, 1]: pure edge-only silhouette post-AA (subpix=0, zero interior
    // texture blur) + silhouette CAS attenuation on hardware MSAA targets;
    // subpix / fxaasubpix [0, 1]: FXAA subpixel/interior blend cap (default 0.40;
    // 0.0 = coherent edges only, 1.0 = legacy full FXAA blend).
    float GiContrast = 0.0F;
    float AoShine = 0.0F;
    float BloomAdapt = 0.0F;
    float BloomWide = 0.0F;
    float CasFarFade = 0.0F;
    float EdgeAa = 0.0F;
    float FxaaSubpix = kPicaFxaaSubpix;
    // Explicit opt-in required to run post-resolve EdgeAA on hardware MSAA
    // targets (`msaa_edgeaa=1`). Legacy `edgeaa=...` configs stay OFF on MSAA
    // so hardware MSAA silhouettes stay clean and the 9-GPR resolve+grade
    // shader runs whenever AO/Bloom/CAS/Lightroom are inactive.
    bool MsaaEdgeAaOverride = false;
    // True when a non-cinematic look preset (neutral/scifi) dropped tone shifts,
    // so non-bloom grading honors tuning.Lift (default 1.0) instead of
    // substituting the legacy cinematic 1.15 mid-tone lift.
    bool UseTuningLiftWithoutBloom = false;
};

// Named looks for config/post_tune ("look=NAME", then any key overrides it,
// wherever it stands in the line):
// - cinematic (or default / no look key): the full filmic grade, Lightroom
//   palette, bloom, fake GI and AO using every constant above.
// - neutral: the same pass without its tone and hue shifts (exposure 0 EV,
//   gamma 1, saturation 0, Lightroom off, lift 1): sharpening, vibrance,
//   bloom, fake GI and AO stay. For bright titles whose palette should stay
//   their own.
// - scifi: neutral base with restrained fake GI (0.25), full crease AO
//   (0.9 / radius 3.5 / gain 0.4), and lighter bloom mix (0.2) for titles
//   whose engine already composites its own bloom.
enum class PicaPostLook : uint8_t { Cinematic, Neutral, SciFi };

[[nodiscard]] inline std::optional<PicaPostLook> ParsePicaPostLook(std::string_view name) noexcept {
    if (name == "cinematic" || name == "default") {
        return PicaPostLook::Cinematic;
    }
    if (name == "neutral") {
        return PicaPostLook::Neutral;
    }
    if (name == "scifi") {
        return PicaPostLook::SciFi;
    }
    return std::nullopt;
}

[[nodiscard]] inline PicaPostTuning PicaPostTuningForLook(PicaPostLook look) noexcept {
    PicaPostTuning tuning;
    if (look == PicaPostLook::Cinematic) {
        return tuning;
    }
    tuning.Exposure = 1.0F;
    tuning.Gamma = 1.0F;
    tuning.Saturation = 0.0F;
    tuning.LightroomStrength = 0.0F;
    tuning.Lift = 1.0F;
    tuning.UseTuningLiftWithoutBloom = true;
    if (look == PicaPostLook::SciFi) {
        tuning.GiStrength = 0.25F;
        tuning.Ao = 0.9F;
        tuning.AoRadius = 3.5F;
        tuning.AoGain = 0.4F;
        tuning.BloomMix = 0.2F;
    }
    return tuning;
}

// Calls visit(key, value) for each "key=value" item of a config/post_tune
// line (items split at spaces, tabs, line breaks and commas).
template <typename Visit> inline void ForEachPicaPostTuningItem(std::string_view text, Visit&& visit) {
    size_t pos = 0U;
    while (pos < text.size()) {
        while (pos < text.size() && (text[pos] == ' ' || text[pos] == '\t' || text[pos] == '\n' ||
                                     text[pos] == '\r' || text[pos] == ',')) {
            ++pos;
        }
        const size_t start = pos;
        while (pos < text.size() && text[pos] != ' ' && text[pos] != '\t' && text[pos] != '\n' &&
               text[pos] != '\r' && text[pos] != ',') {
            ++pos;
        }
        const std::string_view item = text.substr(start, pos - start);
        const size_t eq = item.find('=');
        if (eq == std::string_view::npos || eq + 1U >= item.size()) {
            continue;
        }
        visit(item.substr(0U, eq), item.substr(eq + 1U));
    }
}

[[nodiscard]] inline PicaPostTuning ParsePicaPostTuning(std::string_view text) noexcept {
    PicaPostTuning tuning;
    ForEachPicaPostTuningItem(text, [&](std::string_view key, std::string_view value) {
        if (key == "look") {
            if (const auto look = ParsePicaPostLook(value)) {
                tuning = PicaPostTuningForLook(*look);
            }
        }
    });
    size_t pos = 0U;
    while (pos < text.size()) {
        while (pos < text.size() && (text[pos] == ' ' || text[pos] == '\t' || text[pos] == '\n' ||
                                     text[pos] == '\r' || text[pos] == ',')) {
            ++pos;
        }
        const size_t start = pos;
        while (pos < text.size() && text[pos] != ' ' && text[pos] != '\t' && text[pos] != '\n' &&
               text[pos] != '\r' && text[pos] != ',') {
            ++pos;
        }
        const std::string_view item = text.substr(start, pos - start);
        const size_t eq = item.find('=');
        if (eq == std::string_view::npos || eq + 1U >= item.size()) {
            continue;
        }
        const std::string_view key = item.substr(0U, eq);
        const std::string value(item.substr(eq + 1U));
        char* end = nullptr;
        const float v = std::strtof(value.c_str(), &end);
        if (end == value.c_str() || !(v >= -4.0F && v <= 4.0F)) {
            continue;
        }
        // Signed keys first; every other key keeps the [0, 4] range it had.
        if (key == "ev" && v >= -2.0F && v <= 2.0F) {
            tuning.Exposure = std::exp2(v);
            continue;
        }
        if (key == "sat" && v >= -0.9F && v <= 0.9F) {
            tuning.Saturation = v;
            continue;
        }
        if (key == "vib" && v >= -1.0F && v <= 1.0F) {
            tuning.Vibrance = v;
            continue;
        }
        if (!(v >= 0.0F)) {
            continue;
        }
        if (key == "lift" && v > 0.0F) {
            tuning.Lift = v;
        } else if (key == "gi") {
            tuning.GiStrength = v;
        } else if (key == "gisat" && v <= 1.0F) {
            tuning.GiSaturation = v;
        } else if (key == "gifade" && v > 0.0F && v <= 1.0F) {
            tuning.GiBlackFade = v;
        } else if (key == "ao" && v <= 1.0F) {
            tuning.Ao = v;
        } else if (key == "aor" && v >= 0.25F) {
            tuning.AoRadius = v;
        } else if (key == "aok" && v > 0.0F) {
            tuning.AoGain = v;
        } else if (key == "aomax" && v > 0.0F) {
            tuning.AoMaxRelative = v;
        } else if (key == "aolight" && v <= 1.0F) {
            tuning.AoLightReduce = v;
        } else if (key == "aofar" && v <= 0.5F) {
            tuning.AoFar = v;
        } else if (key == "aodepth" && v <= 2.0F) {
            tuning.AoDepthMode = static_cast<uint32_t>(v);
        } else if (key == "aopairs" && (v == 2.0F || v == 4.0F)) {
            tuning.AoPairs = static_cast<uint32_t>(v);
        } else if (key == "aoasym" && v <= 1.0F) {
            tuning.AoAsym = v;
        } else if (key == "debug" && v <= 2.0F) {
            tuning.Debug = static_cast<uint32_t>(v);
        } else if (key == "gamma" && v >= 0.25F) {
            tuning.Gamma = v;
        } else if (key == "cas" && v <= 1.0F) {
            tuning.SharpenStrength = v;
        } else if (key == "casmax" && v <= 0.5F) {
            tuning.SharpenLimit = v;
        } else if (key == "bloom" && v <= 1.0F) {
            tuning.BloomMix = v;
        } else if (key == "lr" && v <= 1.0F) {
            tuning.LightroomStrength = v;
        } else if (key == "bloomth" && v >= 0.1F && v <= 0.95F) {
            tuning.BloomThreshold = v;
        } else if (key == "gicon" && v <= 2.0F) {
            tuning.GiContrast = v;
        } else if (key == "aoshine" && v <= 2.0F) {
            tuning.AoShine = v;
        } else if (key == "bloomadapt" && v <= 1.0F) {
            tuning.BloomAdapt = v;
        } else if (key == "bloomwide" && v <= 1.0F) {
            tuning.BloomWide = v;
        } else if (key == "casfar" && v <= 1.0F) {
            tuning.CasFarFade = v;
        } else if (key == "edgeaa" && v <= 1.0F) {
            tuning.EdgeAa = v;
        } else if (key == "msaa_edgeaa" && v <= 1.0F) {
            tuning.MsaaEdgeAaOverride = v > 0.0F;
        } else if ((key == "subpix" || key == "fxaasubpix") && v <= 1.0F) {
            tuning.FxaaSubpix = v;
        }
    }
    return tuning;
}

// Formats a PicaPostTuning back into an ASCII key=value config/post_tune line
// that round-trips cleanly through ParsePicaPostTuning.
[[nodiscard]] inline std::string FormatPicaPostTuning(const PicaPostTuning& tuning) {
    const float ev = tuning.Exposure > 0.0F ? std::log2(tuning.Exposure) : 0.0F;
    char buf[512];
    const int n = std::snprintf(
        buf, sizeof(buf),
        "ev=%.4g gamma=%.4g sat=%.4g vib=%.4g lift=%.4g cas=%.4g casmax=%.4g "
        "bloom=%.4g lr=%.4g gi=%.4g gisat=%.4g gifade=%.4g "
        "ao=%.4g aor=%.4g aok=%.4g aomax=%.4g aolight=%.4g aofar=%.4g "
        "aodepth=%u aopairs=%u aoasym=%.4g debug=%u "
        "gicon=%.4g aoshine=%.4g bloomadapt=%.4g bloomwide=%.4g casfar=%.4g",
        static_cast<double>(ev), static_cast<double>(tuning.Gamma),
        static_cast<double>(tuning.Saturation), static_cast<double>(tuning.Vibrance),
        static_cast<double>(tuning.Lift), static_cast<double>(tuning.SharpenStrength),
        static_cast<double>(tuning.SharpenLimit), static_cast<double>(tuning.BloomMix),
        static_cast<double>(tuning.LightroomStrength), static_cast<double>(tuning.GiStrength),
        static_cast<double>(tuning.GiSaturation), static_cast<double>(tuning.GiBlackFade),
        static_cast<double>(tuning.Ao), static_cast<double>(tuning.AoRadius),
        static_cast<double>(tuning.AoGain), static_cast<double>(tuning.AoMaxRelative),
        static_cast<double>(tuning.AoLightReduce), static_cast<double>(tuning.AoFar),
        tuning.AoDepthMode, tuning.AoPairs, static_cast<double>(tuning.AoAsym), tuning.Debug,
        static_cast<double>(tuning.GiContrast), static_cast<double>(tuning.AoShine),
        static_cast<double>(tuning.BloomAdapt), static_cast<double>(tuning.BloomWide),
        static_cast<double>(tuning.CasFarFade));
    std::string out = (n > 0 && static_cast<size_t>(n) < sizeof(buf)) ? std::string(buf, static_cast<size_t>(n))
                                                                      : std::string();
    if (tuning.BloomThreshold >= 0.1F && tuning.BloomThreshold <= 0.95F) {
        char thBuf[32];
        const int tn = std::snprintf(thBuf, sizeof(thBuf), " bloomth=%.4g",
                                     static_cast<double>(tuning.BloomThreshold));
        if (tn > 0 && static_cast<size_t>(tn) < sizeof(thBuf)) {
            out.append(thBuf, static_cast<size_t>(tn));
        }
    }
    if (tuning.EdgeAa > 0.0F) {
        char eaBuf[32];
        const int en = std::snprintf(eaBuf, sizeof(eaBuf), " edgeaa=%.4g",
                                     static_cast<double>(std::clamp(tuning.EdgeAa, 0.0F, 1.0F)));
        if (en > 0 && static_cast<size_t>(en) < sizeof(eaBuf)) {
            out.append(eaBuf, static_cast<size_t>(en));
        }
    }
    if (tuning.MsaaEdgeAaOverride) {
        out.append(" msaa_edgeaa=1");
    }
    if (std::fabs(tuning.FxaaSubpix - kPicaFxaaSubpix) > 1.0e-4F) {
        char spBuf[32];
        const int sn = std::snprintf(spBuf, sizeof(spBuf), " subpix=%.4g",
                                     static_cast<double>(std::clamp(tuning.FxaaSubpix, 0.0F, 1.0F)));
        if (sn > 0 && static_cast<size_t>(sn) < sizeof(spBuf)) {
            out.append(spBuf, static_cast<size_t>(sn));
        }
    }
    return out;
}

// The small bloom image for a 3D target with contentWidth x contentHeight
// texels inside allocWidth x allocHeight: about 1/8 per axis, capped where the
// blur sigma reaches 8 texels. AllocWidth/AllocHeight follow the target's
// allocated size so dynamic-resolution steps reuse the same GPU memory blocks
// and render into the [0, Width) x [0, Height) active sub-rectangle.
struct PicaBloomPlan {
    uint32_t Width = 0;
    uint32_t Height = 0;
    uint32_t AllocWidth = 0;
    uint32_t AllocHeight = 0;
    float SigmaU = 0.0F; // texels of the active bloom sub-rect
    float SigmaV = 0.0F;
    float Threshold = 0.0F;
    float Gain = 0.0F;
    // Optional 1/16 wide atmospheric halo sub-rect and sigmas (in 1/16 texels).
    uint32_t WideWidth = 0;
    uint32_t WideHeight = 0;
    uint32_t WideAllocWidth = 0;
    uint32_t WideAllocHeight = 0;
    float WideSigmaU = 0.0F;
    float WideSigmaV = 0.0F;
};

[[nodiscard]] inline PicaBloomPlan PlanPicaBloom(uint32_t contentWidth, uint32_t contentHeight,
                                                 uint32_t allocWidth = 0U, uint32_t allocHeight = 0U) noexcept {
    PicaBloomPlan plan;
    if (contentWidth == 0U || contentHeight == 0U) {
        return plan;
    }
    const uint32_t effectiveAllocW = std::max(contentWidth, allocWidth);
    const uint32_t effectiveAllocH = std::max(contentHeight, allocHeight);
    const auto axis = [](uint32_t size, float sigmaFrac, uint32_t maxExtent) noexcept {
        const uint32_t down = (size + kPicaBloomDownscale - 1U) / kPicaBloomDownscale;
        const auto sigmaCap = static_cast<uint32_t>(kPicaBloomMaxSigmaTexels / sigmaFrac);
        return std::max<uint32_t>(1U, std::min({down, sigmaCap, maxExtent}));
    };
    const auto scaledContent = [](uint32_t content, uint32_t alloc, uint32_t allocBloom) noexcept {
        if (content >= alloc || alloc == 0U) {
            return allocBloom;
        }
        const uint64_t scaled = (uint64_t{content} * allocBloom + alloc - 1U) / alloc;
        return std::clamp<uint32_t>(static_cast<uint32_t>(scaled), 1U, allocBloom);
    };
    const float sigmaV = kPicaBloomSigmaScreen * kPicaBloomScreenAspect;
    plan.AllocWidth = axis(effectiveAllocW, kPicaBloomSigmaScreen, kPicaBloomMaxWidth);
    plan.AllocHeight = axis(effectiveAllocH, sigmaV, kPicaBloomMaxHeight);
    plan.Width = scaledContent(contentWidth, effectiveAllocW, plan.AllocWidth);
    plan.Height = scaledContent(contentHeight, effectiveAllocH, plan.AllocHeight);
    plan.SigmaU = kPicaBloomSigmaScreen * static_cast<float>(plan.Width);
    plan.SigmaV = sigmaV * static_cast<float>(plan.Height);
    plan.Threshold = std::max(kPicaBloomSceneLuma, kPicaBloomLimit);
    // PS_BloomIn: (c - avg) / (1 - avg), then exposed by GreyValue / avg.
    plan.Gain = kPicaBloomGreyValue / plan.Threshold / (1.0F - plan.Threshold);
    plan.WideAllocWidth = std::max<uint32_t>(1U, (plan.AllocWidth + 1U) / 2U);
    plan.WideAllocHeight = std::max<uint32_t>(1U, (plan.AllocHeight + 1U) / 2U);
    plan.WideWidth = std::min(std::max<uint32_t>(1U, (plan.Width + 1U) / 2U), plan.WideAllocWidth);
    plan.WideHeight = std::min(std::max<uint32_t>(1U, (plan.Height + 1U) / 2U), plan.WideAllocHeight);
    plan.WideSigmaU = std::clamp(plan.SigmaU * 1.15F, 2.0F, kPicaBloomMaxSigmaTexels);
    plan.WideSigmaV = std::clamp(plan.SigmaV * 1.15F, 2.0F, kPicaBloomMaxSigmaTexels);
    return plan;
}

// Selects the direct 2DMS sample-0 box downsample shader for DirectTargetCopy
// downscales out of a dirty live MSAA colour target, avoiding a full-resolution
// MSAA resolve + 2D blit round-trip.
[[nodiscard]] constexpr bool ShouldUseDirectCopyMsaaDownsample(
    bool msaaActive, uint8_t msaaSamples, bool msaaColorDirty,
    uint32_t horizontalShift, uint32_t verticalShift) noexcept {
    return msaaActive && msaaSamples > 1U && msaaColorDirty &&
           (horizontalShift != 0U || verticalShift != 0U);
}

// Uniform block matching tools/sm3dl/deko3d_scanout/scanout_direct_copy_msaa_fsh.glsl.
struct PicaDirectCopyMsaaParams {
    float SrcOriginX = 0.0F;
    float SrcOriginY = 0.0F;
    float SrcScaleX = 0.0F;
    float SrcScaleY = 0.0F;
    float ClampMinX = 0.0F;
    float ClampMinY = 0.0F;
    float ClampMaxX = 0.0F;
    float ClampMaxY = 0.0F;
    float TapHalfX = 0.0F;
    float TapHalfY = 0.0F;
    float ContentH = 0.0F;
    float FlipY = 0.0F;
    float OpaqueAlpha = 0.0F;
    float Pad0 = 0.0F;
    float Pad1 = 0.0F;
    float Pad2 = 0.0F;
};
static_assert(sizeof(PicaDirectCopyMsaaParams) == 64U);

[[nodiscard]] inline PicaDirectCopyMsaaParams BuildPicaDirectCopyMsaaParams(
    uint32_t srcX, uint32_t srcY, uint32_t srcW, uint32_t srcH,
    uint32_t contentW, uint32_t contentH,
    bool flipVertically, bool linear, bool opaqueAlpha) noexcept {
    PicaDirectCopyMsaaParams out{};
    if (srcW == 0U || srcH == 0U || contentW == 0U || contentH == 0U) {
        return out;
    }
    const float scaleX = static_cast<float>(srcW) / static_cast<float>(contentW);
    const float scaleY = static_cast<float>(srcH) / static_cast<float>(contentH);
    out.SrcOriginX = static_cast<float>(srcX);
    out.SrcOriginY = static_cast<float>(srcY);
    out.SrcScaleX = scaleX;
    out.SrcScaleY = scaleY;
    out.ClampMinX = static_cast<float>(srcX);
    out.ClampMinY = static_cast<float>(srcY);
    out.ClampMaxX = static_cast<float>(srcX + srcW - 1U);
    out.ClampMaxY = static_cast<float>(srcY + srcH - 1U);
    out.TapHalfX = linear ? (0.25F * scaleX) : 0.0F;
    out.TapHalfY = linear ? (0.25F * scaleY) : 0.0F;
    out.ContentH = static_cast<float>(contentH);
    out.FlipY = flipVertically ? 0.0F : 1.0F;
    out.OpaqueAlpha = opaqueAlpha ? 1.0F : 0.0F;
    return out;
}

// Configures pica_post7 so scanout_post_fsh.glsl samples strictly inside the
// active [0, plan.Width) x [0, plan.Height) sub-rect of the alloc-sized bloom
// image (clamped to half-texel centers; MinU = ScaleU - MaxU).
inline void SetPicaScanoutPostBloomSubrect(PicaScanoutPostParams& params, const PicaBloomPlan& plan) noexcept {
    const uint32_t allocW = std::max(plan.AllocWidth, plan.Width);
    const uint32_t allocH = std::max(plan.AllocHeight, plan.Height);
    if (plan.Width == 0U || plan.Height == 0U || allocW == 0U || allocH == 0U) {
        params.BloomUvScaleU = 1.0F;
        params.BloomUvScaleV = 1.0F;
        params.BloomUvMaxU = 1.0F;
        params.BloomUvMaxV = 1.0F;
        return;
    }
    const float rcpW = 1.0F / static_cast<float>(allocW);
    const float rcpH = 1.0F / static_cast<float>(allocH);
    params.BloomUvScaleU = static_cast<float>(plan.Width) * rcpW;
    params.BloomUvScaleV = static_cast<float>(plan.Height) * rcpH;
    params.BloomUvMaxU = std::max(0.5F * rcpW, params.BloomUvScaleU - 0.5F * rcpW);
    params.BloomUvMaxV = std::max(0.5F * rcpH, params.BloomUvScaleV - 0.5F * rcpH);
}

// config/post_tune bloomth: moves the bloom threshold (and the PS_BloomIn
// gain that goes with it) of a plan made by PlanPicaBloom.
inline void ApplyPicaBloomTuning(PicaBloomPlan& plan, const PicaPostTuning& tuning) noexcept {
    if (!(tuning.BloomThreshold > 0.0F)) {
        return;
    }
    plan.Threshold = tuning.BloomThreshold;
    plan.Gain = kPicaBloomGreyValue / plan.Threshold / (1.0F - plan.Threshold);
}

// Live-target byte accounting of an image group (the two bloom images): the
// group's bytes are added to the live total only once every image of it
// exists, so a release after a partial failure takes back nothing it did not
// add (and never eats into other targets' bytes).
inline void CommitPicaGroupBytes(uint64_t& live, uint64_t& peak, uint64_t& owned, uint64_t pending) noexcept {
    owned = pending;
    live += pending;
    peak = std::max(peak, live);
}

inline void ReleasePicaGroupBytes(uint64_t& live, uint64_t& owned) noexcept {
    live -= std::min(live, owned);
    owned = 0U;
}

// The 3D-only post pass is due on a target that saw 3D draws since its clear
// and has not settled it yet. Settled = the pass ran, or it failed to get its
// images or uniforms (no retry on every later HUD draw of the same frame).
[[nodiscard]] constexpr bool PicaPostPassDue(bool saw3dSinceClear, bool settledSinceClear,
                                             bool passActive) noexcept {
    return saw3dSinceClear && !settledSinceClear && passActive;
}

// Pure classifier for whether a draw into a PICA colour target participates in
// 3D-only post-FX / FXAA tracking. Dedicated secondary lower-screen targets
// never run a second full-resolution Bloom/AO/Post pass.
[[nodiscard]] constexpr bool PicaDrawNeedsFxaaClass(bool secondaryLowerScreen, bool depthOnly,
                                                    uint8_t colorWriteMask, uint32_t extentWidth,
                                                    uint32_t extentHeight, bool extentWide,
                                                    bool saw3dSinceClear, bool fxaaAppliedSinceClear,
                                                    bool framePostPassActive, bool msaaActive) noexcept {
    return !secondaryLowerScreen && !depthOnly && colorWriteMask != 0U &&
           (extentHeight > extentWidth || extentWide) &&
           (!saw3dSinceClear || (!fxaaAppliedSinceClear && framePostPassActive) || msaaActive);
}

// Pure gate for the HUD-less transfer post pass (config/post_nohud): never
// triggers a second full Bloom/AO/Post pass on dedicated secondary lower-screen
// targets (including their first lower-screen transfer before the flag latches).
[[nodiscard]] constexpr bool PicaTransferNeedsNoHudPostPass(bool postNoHud, bool secondaryLowerScreen,
                                                            bool saw3dSinceClear, bool fxaaAppliedSinceClear,
                                                            bool isReplacePresentation,
                                                            bool framePostPassActive) noexcept {
    return postNoHud && !secondaryLowerScreen && saw3dSinceClear && !fxaaAppliedSinceClear &&
           isReplacePresentation && framePostPassActive;
}

// Preserves pending 3D post-pass state across a host frame boundary when a
// guest frame's 3D draws landed in host frame N-1 and its HUD draw or display
// transfer arrives in host frame N. Only re-arms targets whose prior post pass
// already settled (or that have not seen 3D draws yet).
[[nodiscard]] constexpr bool ShouldRearmPicaTargetPostPassAtBeginFrame(
    bool saw3dDrawSinceClear, bool fxaaAppliedSinceClear) noexcept {
    return !(saw3dDrawSinceClear && !fxaaAppliedSinceClear);
}

// Before running a HUD-less post pass on a display transfer, reset a pending
// COW snapshot if it belongs to this exact transfer (so we do not snapshot
// pre-post pixels into the display image and discard ApplyTargetFxaa via
// ReuseCapturedDisplay); preserve only snapshots belonging to other transfers.
[[nodiscard]] constexpr bool ShouldResetPendingSnapshotBeforeNoHudPost(
    uint64_t snapCompletionId, uint32_t snapOutputAddress,
    uint64_t transferCompletionId, uint32_t transferOutputAddress) noexcept {
    return snapCompletionId == transferCompletionId && snapOutputAddress == transferOutputAddress;
}

// Early-out predicate for BindPicaDepthOnly: requires RT0 color to already be
// unbound so Maxwell's 2x depth/stencil-only rasterization (rtCount == 0) is
// never bypassed by a stale color target binding.
[[nodiscard]] constexpr bool CanSkipBindPicaDepthOnly(
    bool boundTargetIsNull, bool boundDepthMatches, bool boundDepthIsMsaa,
    bool wantMsaa) noexcept {
    return boundTargetIsNull && boundDepthMatches && boundDepthIsMsaa == wantMsaa;
}

// True when RecordPicaDraw should bind only the depth/stencil attachment
// (rtCount = 0) instead of pairing RT0 color.
[[nodiscard]] constexpr bool ShouldBindPicaDepthOnlyForDraw(
    bool noColorShader, bool hasDepthTarget) noexcept {
    return noColorShader && hasDepthTarget;
}

// Per-stage shader rebind plan for RecordPicaDraw: when ShadersValid is already
// true, only stages whose bound DkShader pointer changed are rebound.
struct PicaShaderRebindPlan {
    bool BindVertex = false;
    bool BindFragment = false;
};

[[nodiscard]] constexpr PicaShaderRebindPlan PlanPicaShaderRebind(
    bool shadersValid, const void* boundVertex, const void* boundFragment,
    const void* nextVertex, const void* nextFragment) noexcept {
    if (!shadersValid) {
        return {true, true};
    }
    return {boundVertex != nextVertex, boundFragment != nextFragment};
}

// True when DrawPicaScanout is a plain 1:1 pixel-aligned copy (no post/FXAA/
// round-mask shader, no crop or sub-pixel source rect, and rotated portrait
// content dimensions match the landscape viewport 1:1), allowing nearest
// sampling instead of bilinear filtering with bit-exact output.
[[nodiscard]] constexpr bool CanUseNearestDirectPicaScanout(
    bool postShaderEnabled, bool fxaaEnabled, bool roundMask, bool hasCrop,
    float scanoutSourceWidth, float scanoutSourceHeight,
    int32_t viewportWidth, int32_t viewportHeight,
    uint32_t contentWidth, uint32_t contentHeight) noexcept {
    return !postShaderEnabled && !fxaaEnabled && !roundMask && !hasCrop &&
           scanoutSourceWidth <= 0.0F && scanoutSourceHeight <= 0.0F &&
           viewportWidth > 0 && viewportHeight > 0 &&
           contentWidth > 0U && contentHeight > 0U &&
           static_cast<uint32_t>(viewportWidth) == contentHeight &&
           static_cast<uint32_t>(viewportHeight) == contentWidth;
}

// Dedicated lower-screen target latch: includes both sub-rect transfers out of
// a 240x400 target (targetHeight > outputHeight) and dedicated 240x320 lower
// targets (targetHeight == outputHeight <= 320), never latching on primary top.
[[nodiscard]] constexpr bool ShouldLatchPicaSecondaryLowerScreen(
    bool hasPrimaryTopTransfer, uint32_t outputHeight, uint32_t targetHeight) noexcept {
    return !hasPrimaryTopTransfer && outputHeight <= 320U && targetHeight >= outputHeight;
}

// Desired internal resolution scale for a dedicated secondary lower-screen
// target:
// - Tiny corner PiP minimap (< 25% viewport height, uncropped equivalent):
//   capped <= 1.5x (360x480 for <= 270 px tall panel, >1.33x supersampled).
// - Hidden (!present) or compact panel (< 45% viewport height): capped <= 2.0x.
// - Full Map / large or centered overlay (>= 45% height): full Alloc.Scale.
[[nodiscard]] inline float ResolvePicaSecondaryLowerScale(float allocScale, bool present,
                                                          bool isCenteredOverlay,
                                                          float presentRectHeight,
                                                          float pipHeightFraction = 0.0F,
                                                          float cropHeightFraction = 1.0F) noexcept {
    if (!present) {
        return std::min<float>(allocScale, 2.0F);
    }
    const float safeCrop =
        (std::isfinite(cropHeightFraction) && cropHeightFraction > 0.05F && cropHeightFraction <= 1.0F)
            ? cropHeightFraction
            : 1.0F;
    float displayHeight = 0.0F;
    if (std::isfinite(presentRectHeight) && presentRectHeight > 0.0F) {
        displayHeight = presentRectHeight;
    } else if (!isCenteredOverlay && std::isfinite(pipHeightFraction) && pipHeightFraction > 0.0F) {
        displayHeight = pipHeightFraction;
    }
    const float effectiveHeight = displayHeight / safeCrop;
    if (effectiveHeight > 0.0F && effectiveHeight < 0.25F) {
        return std::min<float>(allocScale, 1.5F);
    }
    const bool compactView =
        (!isCenteredOverlay && (effectiveHeight <= 0.0F || effectiveHeight < 0.45F)) ||
        (isCenteredOverlay && effectiveHeight > 0.0F && effectiveHeight < 0.45F);
    return compactView ? std::min<float>(allocScale, 2.0F) : allocScale;
}

// Hysteresis wrapper for SecondaryDesiredScale so non-presented execute steps
// (!present) never bounce a recently presented secondary target's scale back
// to 2.0x between frames, and multiple sub-regions in the same frame keep the
// highest required scale.
inline void UpdatePicaSecondaryDesiredScale(float allocScale, bool present, bool isCenteredOverlay,
                                            float presentRectHeight, float pipHeightFraction,
                                            float cropHeightFraction, uint64_t currentFrame,
                                            uint64_t& lastPresentFrame, float& frameMaxPresentScale,
                                            float& desiredScale) noexcept {
    constexpr uint64_t kHiddenDecayFrames = 4U;
    const float resolved = ResolvePicaSecondaryLowerScale(
        allocScale, present, isCenteredOverlay, presentRectHeight, pipHeightFraction, cropHeightFraction);
    if (present) {
        if (lastPresentFrame == currentFrame && currentFrame != 0U) {
            frameMaxPresentScale = std::max(frameMaxPresentScale, resolved);
        } else {
            lastPresentFrame = currentFrame;
            frameMaxPresentScale = resolved;
        }
        desiredScale = frameMaxPresentScale;
        return;
    }
    if (lastPresentFrame == 0U || currentFrame > lastPresentFrame + kHiddenDecayFrames) {
        desiredScale = resolved;
    }
}

// Sub-rect 3D fullscreen shader MSAA resolve avoids resolving dead DRS padding
// pixels whenever active content extent is smaller than the backing allocation.
[[nodiscard]] constexpr bool ShouldUseSubRectShaderMsaaResolve(
    uint32_t resolveW, uint32_t resolveH, uint32_t allocW, uint32_t allocH, uint8_t msaaSamples) noexcept {
    return msaaSamples > 1U && resolveW > 0U && resolveH > 0U &&
           resolveW <= allocW && resolveH <= allocH &&
           (resolveW < allocW || resolveH < allocH);
}

// Hardware MSAA alpha-to-coverage is permanently disabled for PICA200 draws:
// PICA fragment shaders already execute exact fixed-function alphaTest discard,
// whereas non-blended opaque 3D meshes frequently leave non-1.0 values (0.0..0.75
// bloom/rim/lighting/material weights) in out.a while passing Greater/GE alpha
// test. Enabling hardware alphaToCoverage turns those opaque meshes into 2x2
// dithered checkerboard transparency or 0%-coverage invisible geometry with no
// depth writes.
[[nodiscard]] constexpr bool ShouldEnablePicaMsaaAlphaToCoverage(
    uint8_t boundMsaaSamples, bool depthOnly, uint8_t colorMask, bool alphaTestEnabled,
    Renderer3ds::PicaCompareFunction alphaCompare, bool blendEnabled, bool is2dUi,
    uint8_t fragmentOperationMode) noexcept {
    (void)boundMsaaSamples;
    (void)depthOnly;
    (void)colorMask;
    (void)alphaTestEnabled;
    (void)alphaCompare;
    (void)blendEnabled;
    (void)is2dUi;
    (void)fragmentOperationMode;
    return false;
}

// Skip lazy Z24S8 depth-target allocation (~8.19 MiB at docked 4.5x) on draws
// that neither test nor write depth/stencil (e.g. depth-disabled fullscreen
// bounce / post-process / 2D passes).
[[nodiscard]] constexpr bool ShouldAllocatePicaDepthTarget(bool depthOnly, bool depthTestEnabled,
                                                           bool depthWriteEnabled,
                                                           bool stencilEnabled) noexcept {
    return depthOnly || depthTestEnabled || depthWriteEnabled || stencilEnabled;
}

// The 7-band Lightroom palette of the default cinematic look: per-band hue
// controls and saturation controls (exposures are all 0).
inline constexpr float kPicaLightroomHueShift[7] = {0.05F, -0.019F, -0.10F, 0.0F, 0.0F, -0.25F, 0.0F};
inline constexpr float kPicaLightroomSaturation[7] = {0.0F, 0.05F, 0.0F, 0.0F, 0.05F, 0.0F, 0.0F};

struct PicaLightroomBands {
    float Hue[8] = {};
    float Sat[8] = {};
};

// VS_Lightroom huefactors: a positive control moves a band toward the next
// band centre, a negative one toward the previous (red wraps through 1).
// strength scales every band's hue shift and saturation offset (1: the
// preset's bands; 0: neutral bands, the identity palette).
[[nodiscard]] constexpr PicaLightroomBands BuildPicaLightroomBands(float strength = 1.0F) noexcept {
    constexpr float kCentre[8] = {0.0F,        1.0F / 12.0F, 2.0F / 12.0F,  4.0F / 12.0F,
                                  6.0F / 12.0F, 8.0F / 12.0F, 10.0F / 12.0F, 1.0F};
    PicaLightroomBands bands;
    for (int i = 0; i < 7; ++i) {
        const float shift = kPicaLightroomHueShift[i] * strength;
        float from = kCentre[i];
        float to = kCentre[i + 1];
        // A zero shift keeps the band centre itself (red at 0, not 1).
        if (shift < 0.0F) {
            from = (i == 0) ? kCentre[7] : kCentre[i];
            to = (i == 0) ? kCentre[6] : kCentre[i - 1];
        }
        const float t = shift < 0.0F ? -shift : shift;
        bands.Hue[i] = from + (to - from) * t;
        bands.Sat[i] = 1.0F + kPicaLightroomSaturation[i] * strength;
    }
    // Wrap slot 7 to band 0 (red) so scanout_post_fsh.glsl reads b = a + 1 without branching.
    bands.Hue[7] = bands.Hue[0];
    bands.Sat[7] = bands.Sat[0];
    return bands;
}

// True when the post pass actually samples the blurred bloom/local-luma image
// (either for PD80 bloom glow or for Fake GI shadow fill). When false, the
// three bloom passes can be skipped without affecting grade/Lightroom/AO.
[[nodiscard]] constexpr bool PicaPostNeedsBloomImage(const PicaPostTuning& tuning) noexcept {
    return tuning.BloomMix > 0.0F || tuning.GiStrength > 0.0F || tuning.GiContrast > 0.0F;
}

// True when bloom/GI or post debug visualization actually modifies pixels in
// the post shader (distinguishing an enabled bloom toggle whose tuning has
// bloom=0, gi=0, gicontrast=0, debug=0 from an active bloom/GI pass).
[[nodiscard]] constexpr bool IsEffectivePicaBloomPostActive(bool bloomMode, const PicaPostTuning& tuning) noexcept {
    return bloomMode && (PicaPostNeedsBloomImage(tuning) || tuning.Debug != 0U);
}

// True when the full-resolution 3D post fragment shader performs any visible
// work. When false, 2x+ MSAA targets bypass the post fragment shader and use
// fixed-function hardware MSAA resolve directly, and 1x targets skip FxaaAlt
// prewarming / redundant post passes.
[[nodiscard]] constexpr bool ShouldRunPicaPostShader(bool grade, bool sharpen, bool bloomMode,
                                                     const PicaPostTuning& tuning, bool wantAo,
                                                     bool wantEdgeAa) noexcept {
    return grade || sharpen || IsEffectivePicaBloomPostActive(bloomMode, tuning) || wantAo || wantEdgeAa;
}

// True when Grade() / Lightroom() in the post shader performs any non-identity
// color transform for the current tuning and bloom mode. When false (and no
// CAS/Bloom/AO/EdgeAA is active), 2x+ MSAA targets bypass the post fragment
// shader completely and resolve directly via fixed-function hardware resolve.
[[nodiscard]] constexpr float EffectivePicaPostGradeLift(const PicaPostTuning& tuning, bool bloomMode) noexcept {
    return (bloomMode || tuning.UseTuningLiftWithoutBloom) ? tuning.Lift : 1.15F;
}

[[nodiscard]] inline bool IsPicaPostGradeNonIdentity(const PicaPostTuning& tuning, bool bloomMode) noexcept {
    const float effectiveLift = EffectivePicaPostGradeLift(tuning, bloomMode);
    return std::fabs(tuning.Exposure - 1.0F) > 1.0e-4F ||
           std::fabs(tuning.Gamma - 1.0F) > 1.0e-4F ||
           std::fabs(tuning.Saturation) > 1.0e-4F ||
           std::fabs(tuning.Vibrance) > 1.0e-4F ||
           std::fabs(effectiveLift - 1.0F) > 1.0e-4F ||
           (bloomMode && tuning.LightroomStrength > 1.0e-4F);
}

// Vibrance threshold below which vibrance-only grading is skipped inside bloom
// Pass 0 downsample (avoiding 16 VibStep ALU sequences per 1/8-res bloom texel
// when Exposure/Gamma/Saturation/Lift/Lightroom are all neutral).
inline constexpr float kPicaBloomGradeSubtleVibranceMax = 0.05F;

[[nodiscard]] inline bool ShouldApplyPicaBloomPass0Grade(bool applyGrade,
                                                         const PicaPostTuning& tuning) noexcept {
    if (!applyGrade) {
        return false;
    }
    if (std::fabs(tuning.Exposure - 1.0F) > 1.0e-4F ||
        std::fabs(tuning.Gamma - 1.0F) > 1.0e-4F ||
        std::fabs(tuning.Saturation) > 1.0e-4F ||
        std::fabs(tuning.Lift - 1.0F) > 1.0e-4F ||
        tuning.LightroomStrength > 1.0e-4F) {
        return true;
    }
    return std::fabs(tuning.Vibrance) > kPicaBloomGradeSubtleVibranceMax + 1.0e-6F;
}

// Active output scissor for fullscreen in-target post/resolve/SMAA passes: on
// padded single-eye top targets (e.g. 256x416 presenting 240x400), restricts
// fragment execution to the visible PrimaryTransferRect grown by marginPx
// (clamped to [0, contentW) x [0, contentH)) without changing gl_FragCoord.xy
// or viewport UV mapping (saving ~6.25%-10.9% shaded pixels).
[[nodiscard]] constexpr PicaRect PlanPicaPostPassScissor(uint32_t contentW, uint32_t contentH,
                                                         bool primaryTransferRectValid,
                                                         const PicaRect& primaryTransferRect,
                                                         uint32_t marginPx = 0U) noexcept {
    if (primaryTransferRectValid && primaryTransferRect.X >= 0 && primaryTransferRect.Y >= 0 &&
        primaryTransferRect.Width > 0 && primaryTransferRect.Height > 0 &&
        static_cast<uint64_t>(primaryTransferRect.X) + static_cast<uint64_t>(primaryTransferRect.Width) <= contentW &&
        static_cast<uint64_t>(primaryTransferRect.Y) + static_cast<uint64_t>(primaryTransferRect.Height) <= contentH) {
        if (marginPx == 0U) {
            return primaryTransferRect;
        }
        const int64_t m = static_cast<int64_t>(marginPx);
        const int64_t x0 = std::max<int64_t>(0, static_cast<int64_t>(primaryTransferRect.X) - m);
        const int64_t y0 = std::max<int64_t>(0, static_cast<int64_t>(primaryTransferRect.Y) - m);
        const int64_t x1 = std::min<int64_t>(
            static_cast<int64_t>(contentW),
            static_cast<int64_t>(primaryTransferRect.X) + static_cast<int64_t>(primaryTransferRect.Width) + m);
        const int64_t y1 = std::min<int64_t>(
            static_cast<int64_t>(contentH),
            static_cast<int64_t>(primaryTransferRect.Y) + static_cast<int64_t>(primaryTransferRect.Height) + m);
        return {static_cast<int32_t>(x0), static_cast<int32_t>(y0),
                static_cast<int32_t>(x1 - x0), static_cast<int32_t>(y1 - y0)};
    }
    return {0, 0, static_cast<int32_t>(contentW), static_cast<int32_t>(contentH)};
}

// Independent 3D post pass parameters:
// - grade (config/post_grade): filmic tone-map stage + Lightroom palette.
//   When false, passes identity grade uniforms (Grade=0, Exposure=1, Gamma=1,
//   Saturation=0, Vibrance=0, Lift=1, Lightroom=0) so Grade() is skipped cleanly.
// - sharpen (config/post_sharpen; defaults to grade when omitted for legacy
//   3..5-arg callers): contrast-adaptive sharpening (CAS) independent of grade.
// - bloom (config/post_bloom): PD80 bloom + Fake GI independent of grade.
[[nodiscard]] inline PicaScanoutPostParams BuildPicaScanoutPostParams(
    const PicaScanoutUvParams& uv, bool fxaa, bool grade, bool bloom = false,
    const PicaPostTuning& tuning = {}, std::optional<bool> sharpenOpt = std::nullopt) noexcept {
    PicaScanoutPostParams params;
    params.Uv = uv;
    params.Fxaa = fxaa ? 1.0F : 0.0F;
    params.Grade = grade ? 1.0F : 0.0F;
    params.FxaaSubpix = std::clamp(tuning.FxaaSubpix, 0.0F, 1.0F);
    const bool sharpen = sharpenOpt.value_or(grade);
    if (sharpen && tuning.SharpenStrength > 0.0F) {
        params.SharpenStrength = tuning.SharpenStrength;
        params.SharpenLimit = tuning.SharpenLimit;
        params.CasPeak = -1.0F / (8.0F - 3.0F * std::clamp(tuning.SharpenStrength, 0.0F, 1.0F));
    }
    if (grade) {
        params.Exposure = tuning.Exposure;
        params.Gamma = tuning.Gamma;
        params.Saturation = tuning.Saturation;
        params.Vibrance = tuning.Vibrance;
        params.Lift = EffectivePicaPostGradeLift(tuning, bloom);
        if (bloom) {
            params.Lightroom = tuning.LightroomStrength > 0.0F ? 1.0F : 0.0F;
            const PicaLightroomBands bands = BuildPicaLightroomBands(tuning.LightroomStrength);
            for (int i = 0; i < 8; ++i) {
                params.LightroomHue[i] = bands.Hue[i];
                params.LightroomSat[i] = bands.Sat[i];
            }
        }
    }
    if (bloom) {
        params.BloomMix = tuning.BloomMix;
        params.GiStrength = tuning.GiStrength;
        params.GiSaturation = std::clamp(tuning.GiSaturation, 0.0F, 1.0F);
        params.GiBlackFade = tuning.GiBlackFade;
        params.GiInvBlackFade = 1.0F / std::max(tuning.GiBlackFade, 1.0F / 256.0F);
        params.GiContrast = tuning.GiContrast;
        params.AoDebug = static_cast<float>(tuning.Debug);
    }
    return params;
}

// Universal Display Brightness & Color Profile helpers (zero cost at defaults).
// Color profile values match Fast::Deko3d::kDisplayColorProfile*:
//   0 = Default, 1 = Vivid, 2 = Warm, 3 = Original 3DS.
inline constexpr uint8_t kPicaColorProfileDefault = 0U;
inline constexpr uint8_t kPicaColorProfileVivid = 1U;
inline constexpr uint8_t kPicaColorProfileWarm = 2U;
inline constexpr uint8_t kPicaColorProfileOriginal3ds = 3U;

// Subtle warm Lightroom palette for the "Warm" Display color profile:
// gently nudges reds/yellows/greens toward warm amber and softens cool blues.
inline constexpr float kPicaWarmLightroomHueShift[7] = {0.06F, 0.03F, -0.08F, -0.08F, -0.06F, -0.05F, 0.08F};
inline constexpr float kPicaWarmLightroomSaturation[7] = {0.05F, 0.05F, 0.02F, 0.0F, -0.06F, -0.06F, 0.02F};

[[nodiscard]] constexpr float ComputePicaDisplayBrightnessMultiplier(int8_t brightnessPercent) noexcept {
    const int clamped = brightnessPercent < -20 ? -20 : (brightnessPercent > 20 ? 20 : brightnessPercent);
    return 1.0F + static_cast<float>(clamped) * 0.01F;
}

[[nodiscard]] constexpr bool HasPicaDisplayScanoutGradeOverride(int8_t brightnessPercent,
                                                                uint8_t colorProfile) noexcept {
    return brightnessPercent != 0 ||
           colorProfile == kPicaColorProfileVivid ||
           colorProfile == kPicaColorProfileWarm;
}

[[nodiscard]] constexpr PicaLightroomBands BuildPicaWarmLightroomBands() noexcept {
    constexpr float kCentre[8] = {0.0F,        1.0F / 12.0F, 2.0F / 12.0F,  4.0F / 12.0F,
                                  6.0F / 12.0F, 8.0F / 12.0F, 10.0F / 12.0F, 1.0F};
    PicaLightroomBands bands;
    for (int i = 0; i < 7; ++i) {
        const float shift = kPicaWarmLightroomHueShift[i];
        float from = kCentre[i];
        float to = kCentre[i + 1];
        if (shift < 0.0F) {
            from = (i == 0) ? kCentre[7] : kCentre[i];
            to = (i == 0) ? kCentre[6] : kCentre[i - 1];
        }
        const float t = shift < 0.0F ? -shift : shift;
        bands.Hue[i] = from + (to - from) * t;
        bands.Sat[i] = 1.0F + kPicaWarmLightroomSaturation[i];
    }
    bands.Hue[7] = bands.Hue[0];
    bands.Sat[7] = bands.Sat[0];
    return bands;
}

// Applies Display Brightness (-20..+20%) and Color Profile (Vivid / Warm) on
// top of scanout grade uniforms without mutating config/post_tune on disk.
// Original 3DS disables title post_grade upstream before this function runs
// (while still allowing Brightness adjustments on top of raw 3DS colors).
// At 0% brightness + Default (or Original 3DS), this function is a strict no-op.
inline void ApplyPicaDisplayGradeOverrides(PicaScanoutPostParams& params, int8_t brightnessPercent,
                                           uint8_t colorProfile) noexcept {
    if (!HasPicaDisplayScanoutGradeOverride(brightnessPercent, colorProfile)) {
        return;
    }
    if (colorProfile == kPicaColorProfileVivid) {
        params.Vibrance = std::clamp(params.Vibrance + 0.22F, -1.0F, 1.0F);
        params.Saturation = std::clamp(params.Saturation + 0.06F, -0.9F, 0.9F);
    } else if (colorProfile == kPicaColorProfileWarm) {
        params.Gamma = std::clamp(params.Gamma * 0.96F, 0.25F, 4.0F);
        params.Vibrance = std::clamp(params.Vibrance + 0.05F, -1.0F, 1.0F);
        const PicaLightroomBands warm = BuildPicaWarmLightroomBands();
        if (params.Lightroom == 0.0F) {
            params.Lightroom = 1.0F;
            for (int i = 0; i < 8; ++i) {
                params.LightroomHue[i] = warm.Hue[i];
                params.LightroomSat[i] = warm.Sat[i];
            }
        } else {
            const PicaLightroomBands neutral = BuildPicaLightroomBands(0.0F);
            for (int i = 0; i < 7; ++i) {
                float delta = warm.Hue[i] - neutral.Hue[i];
                if (delta > 0.5F) {
                    delta -= 1.0F;
                } else if (delta < -0.5F) {
                    delta += 1.0F;
                }
                float h = params.LightroomHue[i] + delta;
                if (h < 0.0F) {
                    h += 1.0F;
                } else if (h >= 1.0F) {
                    h -= 1.0F;
                }
                params.LightroomHue[i] = h;
                params.LightroomSat[i] = std::clamp(params.LightroomSat[i] * warm.Sat[i], 0.0F, 2.0F);
            }
            params.LightroomHue[7] = params.LightroomHue[0];
            params.LightroomSat[7] = params.LightroomSat[0];
        }
    }
    if (brightnessPercent != 0) {
        params.Exposure = std::clamp(
            params.Exposure * ComputePicaDisplayBrightnessMultiplier(brightnessPercent), 0.25F, 4.0F);
    }
    const bool gradeNonIdentity =
        std::fabs(params.Exposure - 1.0F) > 1.0e-4F ||
        std::fabs(params.Gamma - 1.0F) > 1.0e-4F ||
        std::fabs(params.Saturation) > 1.0e-4F ||
        std::fabs(params.Vibrance) > 1.0e-4F ||
        std::fabs(params.Lift - 1.0F) > 1.0e-4F;
    params.Grade = gradeNonIdentity ? 1.0F : 0.0F;
}

// Effective title-grade check for the 3D remaster pass (ApplyTargetFxaa):
// Original 3DS disables title color grading cleanly so raw 3DS colors pass
// straight through (and 2x+ MSAA takes the zero-cost hardware resolve path
// when no sharpen/bloom/AO/EdgeAA is active).
[[nodiscard]] inline bool IsEffectivePicaTitleGradeActive(bool frameGradeActive, const PicaPostTuning& tuning,
                                                          bool bloomMode, uint8_t colorProfile) noexcept {
    if (!frameGradeActive || colorProfile == kPicaColorProfileOriginal3ds) {
        return false;
    }
    return IsPicaPostGradeNonIdentity(tuning, bloomMode);
}

// Effective combined grade check (title grade + display brightness/profile).
[[nodiscard]] inline bool IsEffectivePicaPostGradeNonIdentity(bool frameGradeActive, const PicaPostTuning& tuning,
                                                              bool bloomMode, int8_t brightnessPercent,
                                                              uint8_t colorProfile) noexcept {
    if (HasPicaDisplayScanoutGradeOverride(brightnessPercent, colorProfile)) {
        return true;
    }
    return IsEffectivePicaTitleGradeActive(frameGradeActive, tuning, bloomMode, colorProfile);
}

// Turns the depth crease AO on in params built by BuildPicaScanoutPostParams
// for a 3D target whose depth is bound at binding 2. stepU / stepV: the tap
// radius in uv (tuning.AoRadius native pixels times the target's host pixels
// per native pixel, over the allocated size). Runs independently of Color grading.
inline void EnablePicaScanoutPostAo(PicaScanoutPostParams& params, const PicaPostTuning& tuning, float stepU,
                                    float stepV) noexcept {
    if ((!(tuning.Ao > 0.0F) && !(tuning.AoShine > 0.0F)) ||
        !(stepU > 0.0F) || !(stepV > 0.0F)) {
        return;
    }
    params.AoDebug = static_cast<float>(tuning.Debug);
    params.AoStrength = tuning.Ao;
    params.AoShine = tuning.AoShine;
    params.AoGain = tuning.AoGain * kPicaAoGainScale;
    params.AoMaxRelative = tuning.AoMaxRelative;
    params.AoLightReduce = tuning.AoLightReduce;
    params.AoStepU = stepU;
    params.AoStepV = stepV;
    params.AoPivot = tuning.AoDepthMode == 0U ? 1.0F : 0.0F;
    params.AoSign = tuning.AoDepthMode == 1U ? -1.0F : 1.0F;
    // The pivot is the far plane only for z/w (mode 0) and reversed z/w (mode
    // 1); a w-buffer's pivot (0) is the near plane, so no distance fade there.
    params.AoFarFade = tuning.AoDepthMode <= 1U ? tuning.AoFar : 0.0F;
    params.AoPairMode = tuning.AoPairs == 2U ? 1.0F : 0.0F;
    params.AoAsymLimit = tuning.AoAsym;
    params.AoInvHalfGap = 1.0F / std::max(params.AoMaxRelative * 0.5F, 1.0e-6F);
    params.AoInvHalfAsym =
        params.AoAsymLimit > 0.0F ? (1.0F / std::max(params.AoAsymLimit * 0.5F, 1.0e-6F)) : 0.0F;
    params.AoFarLo = params.AoFarFade * 0.4F;
    params.AoFarInvSpan =
        params.AoFarFade > 0.0F ? (1.0F / std::max(params.AoFarFade * 0.6F, 1.0e-6F)) : 0.0F;
}

// Enables depth-attenuated CAS (casfar) when a real scene depth target is bound
// at binding 2 (never called at scanout where no depth buffer is bound).
inline void EnablePicaScanoutPostDepthCas(PicaScanoutPostParams& params, const PicaPostTuning& tuning) noexcept {
    if (!(tuning.CasFarFade > 0.0F) || !(params.SharpenStrength > 0.0F) ||
        tuning.AoDepthMode > 1U) {
        return;
    }
    params.AoPivot = tuning.AoDepthMode == 0U ? 1.0F : 0.0F;
    params.AoSign = tuning.AoDepthMode == 1U ? -1.0F : 1.0F;
    params.CasFarFade = std::clamp(tuning.CasFarFade, 0.0F, 1.0F);
    params.CasFarRef = tuning.AoFar > 0.0F ? tuning.AoFar : kPicaAoFarFade;
}

// Hardware MSAA targets already resolve 3D geometry silhouettes; post-resolve
// EdgeAA stays OFF by default on MSAA (avoiding coarse edge bars on 0.5px
// interpolated frames and unlocking the 9-GPR resolve+grade shader) unless
// explicitly enabled with `msaa_edgeaa=1`.
[[nodiscard]] constexpr bool ShouldEnablePicaMsaaEdgeAa(
    uint8_t msaaSamples, const PicaPostTuning& tuning) noexcept {
    return msaaSamples > 1U && tuning.MsaaEdgeAaOverride && tuning.EdgeAa > 0.0F;
}

// Enables silhouette post-AA and silhouette CAS attenuation on hardware MSAA
// targets (msaaSamples > 1) when explicitly opted in via `msaa_edgeaa=1` and
// tuning.EdgeAa > 0. Applies mild subpixel smoothing (0.15) on 2x MSAA only;
// 4x/8x MSAA keeps subpix=0.0.
inline void EnablePicaScanoutPostEdgeAa(PicaScanoutPostParams& params, const PicaPostTuning& tuning,
                                        uint8_t msaaSamples) noexcept {
    if (!ShouldEnablePicaMsaaEdgeAa(msaaSamples, tuning) || params.Fxaa != 0.0F) {
        return;
    }
    params.EdgeAa = std::clamp(tuning.EdgeAa, 0.0F, 1.0F);
    params.FxaaSubpix = (msaaSamples == 2U) ? 0.15F : 0.0F;
}

// CPU reference of the AO's distance fade in scanout_post_fsh.glsl (CreaseAo):
// 1 at |d0 - pivot| >= farFade, 0 at <= 0.4 * farFade, smoothstep between.
[[nodiscard]] inline float PicaAoFarWeight(float d0, float pivot, float farFade) noexcept {
    if (!(farFade > 0.0F)) {
        return 1.0F;
    }
    const float lo = farFade * 0.4F;
    float t = (std::fabs(d0 - pivot) - lo) / std::max(farFade - lo, 1.0e-6F);
    t = std::clamp(t, 0.0F, 1.0F);
    return t * t * (3.0F - 2.0F * t);
}

// CPU reference of one tap pair of the AO in scanout_post_fsh.glsl (the
// shader must match it): the occlusion [0, 1] the pair (da, db) around the
// centre depth d0 gives, before the strength. asymLimit > 0 (aoasym) also
// drops a pair by its one-sided step: with na, nb how far each tap stands in
// front of the centre (relative), step = max(na, nb) - max(min(na, nb), 0).
// A groove (both taps in front) keeps its full weight up to its asymmetry, a
// plane has no crease to drop, and a silhouette over a plane (one tap in
// front, the other on the centre's plane) is dropped from 0.5 * asymLimit on,
// tighter than the two-sided gap test (maxRelative) that left the halo band.
[[nodiscard]] inline float PicaAoPairOcclusion(float d0, float da, float db, float pivot, float sign, float gain,
                                               float maxRelative, float asymLimit = 0.0F) noexcept {
    const float e0 = std::max(std::fabs(d0 - pivot), 1.0e-6F);
    const float ra = (da - d0) * sign / e0;
    const float rb = (db - d0) * sign / e0;
    const float crease = -(ra + rb) * 0.5F;
    const float gap = std::max(std::fabs(ra), std::fabs(rb));
    const float lo = maxRelative * 0.5F;
    float t = (gap - lo) / std::max(maxRelative - lo, 1.0e-6F);
    t = std::clamp(t, 0.0F, 1.0F);
    float range = 1.0F - t * t * (3.0F - 2.0F * t);
    if (asymLimit > 0.0F) {
        const float hi = std::max(-ra, -rb);
        const float nlo = std::min(-ra, -rb);
        const float step = hi - std::max(nlo, 0.0F);
        const float alo = asymLimit * 0.5F;
        float u = (step - alo) / std::max(asymLimit - alo, 1.0e-6F);
        u = std::clamp(u, 0.0F, 1.0F);
        range *= 1.0F - u * u * (3.0F - 2.0F * u);
    }
    return std::clamp(crease * gain, 0.0F, 1.0F) * range;
}

// CPU reference of CreaseAo in scanout_post_fsh.glsl: the occlusion [0, 1]
// of the four opposite tap pairs taps[2i], taps[2i + 1] around d0, before the
// strength, faded by PicaAoFarWeight. Where that weight is 0 the shader
// returns before its 8 depth fetches (Wave 21, Tegra X1); the result is the
// same, since the sum is finite and multiplied by the weight.
[[nodiscard]] inline float PicaAoCreaseOcclusion(float d0, const std::array<float, 8>& taps, float pivot, float sign,
                                                 float gain, float maxRelative, float farFade,
                                                 float asymLimit = 0.0F) noexcept {
    const float farW = PicaAoFarWeight(d0, pivot, farFade);
    if (farW <= 0.0F) {
        return 0.0F;
    }
    float sum = 0.0F;
    for (size_t i = 0U; i < 4U; ++i) {
        sum += PicaAoPairOcclusion(d0, taps[2U * i], taps[2U * i + 1U], pivot, sign, gain, maxRelative, asymLimit);
    }
    return std::clamp(sum * (1.0F / 3.0F), 0.0F, 1.0F) * farW;
}

// CPU reference of the two-pair CreaseAo (pica_post6.x = 1, aopairs=2):
// taps[0], taps[1] at uv +-(r.x, r.y), taps[2], taps[3] at uv +-(r.x, -r.y),
// summed with kPicaAoTwoPairWeight. Same distance fade and early-out.
[[nodiscard]] inline float PicaAoDiagonalCreaseOcclusion(float d0, const std::array<float, 4>& taps, float pivot,
                                                         float sign, float gain, float maxRelative, float farFade,
                                                         float asymLimit = 0.0F) noexcept {
    const float farW = PicaAoFarWeight(d0, pivot, farFade);
    if (farW <= 0.0F) {
        return 0.0F;
    }
    const float sum = PicaAoPairOcclusion(d0, taps[0], taps[1], pivot, sign, gain, maxRelative, asymLimit) +
                      PicaAoPairOcclusion(d0, taps[2], taps[3], pivot, sign, gain, maxRelative, asymLimit);
    return std::clamp(sum * kPicaAoTwoPairWeight, 0.0F, 1.0F) * farW;
}

// Half-resolution depth crease AO plan: allocated from target.Alloc so
// dynamic-resolution steps reuse the same RG16_Float image without reallocating,
// rendering into the active [0, Width) x [0, Height) sub-rect where texel
// (ax, ay) samples exact full-res depth texel (2*ax, 2*ay).
struct PicaAoPlan {
    uint32_t Width = 0;
    uint32_t Height = 0;
    uint32_t AllocWidth = 0;
    uint32_t AllocHeight = 0;
    uint32_t ContentWidth = 0;
    uint32_t ContentHeight = 0;
};

[[nodiscard]] constexpr PicaAoPlan PlanPicaHalfResAo(uint32_t contentWidth, uint32_t contentHeight,
                                                     uint32_t allocWidth = 0U, uint32_t allocHeight = 0U) noexcept {
    PicaAoPlan plan;
    if (contentWidth == 0U || contentHeight == 0U) {
        return plan;
    }
    const uint32_t effectiveAllocW = std::max(contentWidth, allocWidth);
    const uint32_t effectiveAllocH = std::max(contentHeight, allocHeight);
    plan.AllocWidth = std::max<uint32_t>(1U, (effectiveAllocW + 1U) / 2U);
    plan.AllocHeight = std::max<uint32_t>(1U, (effectiveAllocH + 1U) / 2U);
    plan.Width = std::min(std::max<uint32_t>(1U, (contentWidth + 1U) / 2U), plan.AllocWidth);
    plan.Height = std::min(std::max<uint32_t>(1U, (contentHeight + 1U) / 2U), plan.AllocHeight);
    plan.ContentWidth = contentWidth;
    plan.ContentHeight = contentHeight;
    return plan;
}

// Relative depth-edge tolerance for the 4-tap bilateral upsample of half-res AO
// in scanout_post_fsh.glsl: uses the tighter of AoMaxRelative * 0.5 and AoAsym
// so foreground silhouettes drop to 0 weight (zero halo bleed) while sloped
// surfaces interpolate smoothly.
[[nodiscard]] constexpr float PicaAoBilateralInvTolerance(const PicaPostTuning& tuning) noexcept {
    float tolRel = tuning.AoMaxRelative * 0.5F;
    if (tuning.AoAsym > 0.0F && tuning.AoAsym < tolRel) {
        tolRel = tuning.AoAsym;
    }
    return 1.0F / (tolRel > 1.0e-4F ? tolRel : 1.0e-4F);
}

// Uniform payload for tools/sm3dl/deko3d_scanout/scanout_ao_fsh.glsl (std140,
// 112 bytes <= 256-byte UBO slot).
struct PicaAoPassParams {
    PicaScanoutUvParams Uv;        // 0..47: pica_params, pica_offset, pica_clamp
    float ComputeConvex = 0.0F;    // 48: pica_ao0.x (1: compute convex ridge exposure into .b)
    float AoGain = 0.0F;           // 52: pica_ao0.y
    float AoMaxRelative = 0.0F;    // 56: pica_ao0.z
    float Reserved1 = 0.0F;        // 60: pica_ao0.w
    float AoStepU = 0.0F;          // 64: pica_ao1.x
    float AoStepV = 0.0F;          // 68: pica_ao1.y
    float AoPivot = 1.0F;          // 72: pica_ao1.z
    float AoSign = 1.0F;           // 76: pica_ao1.w
    float AoPairMode = 0.0F;       // 80: pica_ao2.x
    float AoAsymLimit = 0.0F;      // 84: pica_ao2.y
    float AoInvHalfGap = 0.0F;     // 88: pica_ao2.z
    float AoInvHalfAsym = 0.0F;    // 92: pica_ao2.w
    float Reserved2 = 0.0F;        // 96: pica_ao3.x
    float Reserved3 = 0.0F;        // 100: pica_ao3.y
    float AoFarInvSpan = 0.0F;     // 104: pica_ao3.z
    float AoFarLo = 0.0F;          // 108: pica_ao3.w
};
static_assert(sizeof(PicaAoPassParams) == 112 && sizeof(PicaAoPassParams) <= 256);

[[nodiscard]] inline PicaAoPassParams BuildPicaAoPassParams(bool flip, const PicaAoPlan& plan,
                                                            uint32_t depthAllocWidth, uint32_t depthAllocHeight,
                                                            const PicaPostTuning& tuning, float stepU,
                                                            float stepV) noexcept {
    PicaAoPassParams params;
    const uint32_t allocW = std::max<uint32_t>(1U, depthAllocWidth);
    const uint32_t allocH = std::max<uint32_t>(1U, depthAllocHeight);
    const float rcpW = 1.0F / static_cast<float>(allocW);
    const float rcpH = 1.0F / static_cast<float>(allocH);
    const uint32_t contentW = std::clamp<uint32_t>(plan.ContentWidth, 1U, allocW);
    const uint32_t contentH = std::clamp<uint32_t>(plan.ContentHeight, 1U, allocH);
    // Maps half-res texel (ax, ay) -> full-res texel center (2*ax + 0.5, 2*ay + 0.5)
    // inside [0.5, content - 0.5] / alloc so nearest depth fetches never hit ties.
    params.Uv.Flip = flip ? 1.0F : 0.0F;
    params.Uv.Reserved = 1.0F;
    params.Uv.ScaleU = static_cast<float>(2U * std::max<uint32_t>(1U, plan.Width)) * rcpW;
    params.Uv.ScaleV = static_cast<float>(2U * std::max<uint32_t>(1U, plan.Height)) * rcpH;
    params.Uv.OffsetU = -0.5F * rcpW;
    params.Uv.OffsetV = -0.5F * rcpH;
    params.Uv.MinU = 0.5F * rcpW;
    params.Uv.MinV = 0.5F * rcpH;
    params.Uv.MaxU = std::max(params.Uv.MinU, (static_cast<float>(contentW) - 0.5F) * rcpW);
    params.Uv.MaxV = std::max(params.Uv.MinV, (static_cast<float>(contentH) - 0.5F) * rcpH);
    params.Uv.RcpTexU = rcpW;
    params.Uv.RcpTexV = rcpH;

    params.ComputeConvex = tuning.AoShine > 0.0F ? 1.0F : 0.0F;
    params.AoGain = tuning.AoGain * kPicaAoGainScale;
    params.AoMaxRelative = tuning.AoMaxRelative;
    params.AoStepU = stepU;
    params.AoStepV = stepV;
    params.AoPivot = tuning.AoDepthMode == 0U ? 1.0F : 0.0F;
    params.AoSign = tuning.AoDepthMode == 1U ? -1.0F : 1.0F;
    params.AoPairMode = tuning.AoPairs == 2U ? 1.0F : 0.0F;
    params.AoAsymLimit = tuning.AoAsym;
    params.AoInvHalfGap = 1.0F / std::max(params.AoMaxRelative * 0.5F, 1.0e-6F);
    params.AoInvHalfAsym =
        params.AoAsymLimit > 0.0F ? (1.0F / std::max(params.AoAsymLimit * 0.5F, 1.0e-6F)) : 0.0F;
    const float farFade = tuning.AoDepthMode <= 1U ? tuning.AoFar : 0.0F;
    params.AoFarLo = farFade * 0.4F;
    params.AoFarInvSpan = farFade > 0.0F ? (1.0F / std::max(farFade * 0.6F, 1.0e-6F)) : 0.0F;
    return params;
}

// Configures scanout_post_fsh.glsl to bilaterally upsample the half-res AO
// target (binding 3, RG16_Float) rendered with PlanPicaHalfResAo. Packs the
// upsample parameters into the AoGain/AoStep/AoInvHalf slots (zero UBO growth).
inline void SetPicaScanoutPostHalfResAo(PicaScanoutPostParams& params, const PicaAoPlan& plan,
                                        const PicaPostTuning& tuning) noexcept {
    if ((params.AoStrength <= 0.0F && params.AoShine <= 0.0F) || plan.Width == 0U || plan.Height == 0U ||
        plan.AllocWidth == 0U || plan.AllocHeight == 0U) {
        return;
    }
    params.AoGain = PicaAoBilateralInvTolerance(tuning);
    params.AoStepU = 0.5F * static_cast<float>(plan.ContentWidth);
    params.AoStepV = 0.5F * static_cast<float>(plan.ContentHeight);
    params.AoInvHalfGap = 1.0F / static_cast<float>(plan.AllocWidth);
    params.AoInvHalfAsym = 1.0F / static_cast<float>(plan.AllocHeight);
}

// Reuses PicaAoPassParams for scanout_ao_msaa_fsh.glsl (direct 2DMS depth
// sampling): packs pixel-space AO tap radius in pica_ao1.xy and max valid
// full-res pixel coordinate (contentW - 1, contentH - 1) in pica_ao3.xy.
inline void ConfigurePicaAoPassParamsForMsaa(PicaAoPassParams& params, uint32_t contentWidth,
                                             uint32_t contentHeight, float stepPxX, float stepPxY) noexcept {
    params.AoStepU = stepPxX;
    params.AoStepV = stepPxY;
    params.Reserved2 = static_cast<float>(contentWidth > 0U ? (contentWidth - 1U) : 0U);
    params.Reserved3 = static_cast<float>(contentHeight > 0U ? (contentHeight - 1U) : 0U);
}

// Reuses PicaScanoutPostParams::ReservedPost10Z/W for scanout_post_msaa_fsh.glsl
// (fused 2x MSAA resolve + post): packs max valid pixel coordinate (contentW - 1,
// contentH - 1) for clamped texelFetch on sampler2DMS.
inline void SetPicaScanoutPostMsaaMaxCoord(PicaScanoutPostParams& params, uint32_t contentWidth,
                                           uint32_t contentHeight) noexcept {
    params.ReservedPost10Z = static_cast<float>(contentWidth > 0U ? (contentWidth - 1U) : 0U);
    params.ReservedPost10W = static_cast<float>(contentHeight > 0U ? (contentHeight - 1U) : 0U);
}

// Pure eligibility predicate for the fused 2x MSAA resolve + 3D remaster post
// pass (scanout_post_msaa_fsh.glsl) paired with direct half-res MSAA depth AO
// (scanout_ao_msaa_fsh.glsl) and direct 2x MSAA bloom downsample
// (scanout_bloom_down_msaa_fsh.glsl). Eliminates standalone color resolve,
// FxaaAlt allocation/swap, and Z24S8 depth resolve on eligible 2x MSAA frames
// (including EdgeAA and Bloom/Fake GI).
[[nodiscard]] constexpr bool CanUseFusedMsaa2xPostPass(
    uint8_t msaaSamples, bool hasMsaaMemory, bool has1xMemory, bool msaaColorDirty, bool postArmedByComposite,
    bool usePostShader, bool needBloomImage, bool wantEdgeAa, bool hasPostMsaaShader, bool wantAo,
    bool wantDepthCas, bool hasSceneDepth, uint8_t sceneDepthMsaaSamples, bool sceneDepthHasMsaaMemory,
    bool sceneDepthMsaaHwCompressed, bool sceneDepthPendingMsaaClear, bool hasAoMsaaShader,
    bool hasBloomDownMsaaShader) noexcept {
    (void)wantEdgeAa;
    if (msaaSamples != 2U || !hasMsaaMemory || !has1xMemory || !msaaColorDirty || postArmedByComposite ||
        !usePostShader || !hasPostMsaaShader) {
        return false;
    }
    if (needBloomImage && !hasBloomDownMsaaShader) {
        return false;
    }
    if (wantAo || wantDepthCas) {
        if (!hasSceneDepth || sceneDepthMsaaSamples <= 1U || !sceneDepthHasMsaaMemory ||
            sceneDepthMsaaHwCompressed || sceneDepthPendingMsaaClear) {
            return false;
        }
        if (wantAo && !hasAoMsaaShader) {
            return false;
        }
    }
    return true;
}

// Pure selector for the lean ~12-GPR 2x MSAA resolve + Grade-only fragment
// shader (scanout_resolve_grade_msaa_fsh.glsl) when fused 2x MSAA post only
// applies color grading (no EdgeAA, CAS, Bloom/GI, Depth AO, or Lightroom).
[[nodiscard]] constexpr bool CanUseFastMsaa2xResolveGradePass(
    bool useFusedMsaa2x, bool grade, bool sharpen, bool bloomPost, bool aoRendered,
    bool wantEdgeAa, bool wantDepthCas, bool lightroomActive, bool hasFastShader) noexcept {
    return useFusedMsaa2x && grade && hasFastShader &&
           !sharpen && !bloomPost && !aoRendered && !wantEdgeAa && !wantDepthCas && !lightroomActive;
}

// Pure selector for the lean 100%-SM-occupancy (<= 28 GPRs, < 6 KB code)
// 2x MSAA resolve + CAS + Grade + Bloom/Fake GI fragment shader
// (scanout_post_msaa_lean_fsh.glsl). Selected right after the 9-GPR Grade-only
// fast path (CanUseFastMsaa2xResolveGradePass) whenever AO / convex shine,
// EdgeAA, Lightroom, depth-attenuated CAS (casfar), and debug views are all off.
[[nodiscard]] constexpr bool CanUseLeanMsaa2xPostPass(
    const PicaScanoutPostParams& params, uint32_t msaaSamples, bool hasLeanShader) noexcept {
    if (msaaSamples != 2U || !hasLeanShader) {
        return false;
    }
    if (params.AoStrength > 0.0F || params.AoShine > 0.0F ||
        params.EdgeAa > 0.0F || params.Lightroom != 0.0F ||
        params.CasFarFade > 0.0F || params.AoDebug != 0.0F) {
        return false;
    }
    const bool grade = params.Grade != 0.0F;
    const bool sharpen = params.SharpenStrength > 0.0F;
    const bool bloomOrGi = params.BloomMix > 0.0F || params.GiStrength > 0.0F || params.GiContrast > 0.0F;
    return !CanUseFastMsaa2xResolveGradePass(
        /*useFusedMsaa2x=*/true, grade, sharpen, bloomOrGi, /*aoRendered=*/false,
        /*wantEdgeAa=*/false, /*wantDepthCas=*/false, /*lightroomActive=*/false,
        /*hasFastShader=*/true);
}

// Pure selector for the specialized low-GPR 2x MSAA post permutation
// (POST_MSAA_ENABLE_GI=0, POST_MSAA_GRADE_VIB_ONLY=1) that strips fake GI and
// pow()/Exposure/Saturation/Lift at compile time while keeping full 2x MSAA
// center resolve, 4x sample-0 CAS, optional vibrance, and bloom add.
[[nodiscard]] constexpr bool CanUseFastMsaa2xNoGiVibPostPass(
    const PicaScanoutPostParams& params, uint32_t msaaSamples, bool hasFastShader) noexcept {
    if (!CanUseLeanMsaa2xPostPass(params, msaaSamples, hasFastShader)) {
        return false;
    }
    if (params.GiStrength != 0.0F || params.GiContrast != 0.0F) {
        return false;
    }
    if (params.Grade == 0.0F) {
        return true;
    }
    return params.Exposure == 1.0F && params.Gamma == 1.0F &&
           params.Saturation == 0.0F && params.Lift == 1.0F;
}

// CPU reference of BilateralAo in scanout_post_fsh.glsl.
// occs / signedEs follow GLSL textureGather order:
//   [0]=(i0, j0+1), [1]=(i0+1, j0+1), [2]=(i0+1, j0), [3]=(i0, j0).
[[nodiscard]] inline float PicaAoBilateralUpsample(float d0, float pivot, float sign, float farFade,
                                                   float bilateralInvTol, float fx, float fy,
                                                   const std::array<float, 4>& occs,
                                                   const std::array<float, 4>& signedEs) noexcept {
    const float signedE0 = (d0 - pivot) * sign;
    const float e0 = std::fabs(signedE0);
    if (farFade > 0.0F && e0 <= farFade * 0.4F) {
        return 0.0F;
    }
    const std::array<float, 4> spatialW = {
        (1.0F - fx) * fy,
        fx * fy,
        fx * (1.0F - fy),
        (1.0F - fx) * (1.0F - fy),
    };
    const float invTol = bilateralInvTol / std::max(e0, 1.0e-6F);
    float wSum = 0.0F;
    float acc = 0.0F;
    std::array<float, 4> diff{};
    for (size_t k = 0U; k < 4U; ++k) {
        diff[k] = std::fabs(signedEs[k] - signedE0);
        const float u = std::clamp(1.0F - diff[k] * invTol, 0.0F, 1.0F);
        const float w = spatialW[k] * (u * u);
        wSum += w;
        acc += occs[k] * w;
    }
    if (wSum > 1.0e-4F) {
        return acc / wSum;
    }
    const float minDiff = std::min(std::min(diff[0], diff[1]), std::min(diff[2], diff[3]));
    if (minDiff * invTol >= 2.0F) {
        return 0.0F;
    }
    float bestSum = 0.0F;
    float bestCount = 0.0F;
    for (size_t k = 0U; k < 4U; ++k) {
        if (diff[k] == minDiff) {
            bestSum += occs[k];
            bestCount += 1.0F;
        }
    }
    return bestSum / std::max(bestCount, 1.0F);
}

// Uniforms of scanout_bloom_{down,blur}_fsh.glsl (std140, 208 bytes <= 256-byte UBO slot).
// Passes 1/2 carry the exact CPU-precomputed normalized bilinear Gaussian taps
// (eliminating all 24 exp() and 14 RCP instructions per texel on Tegra X1).
struct PicaBloomPassParams {
    PicaScanoutUvParams Uv;
    float Threshold = 0.0F;
    float Gain = 0.0F;
    float Sigma = 0.0F;  // texels (blur passes)
    float Grade = 0.0F;  // 1: grade the taps like the post pass (down pass)
    float Exposure = 1.0F;
    float Gamma = 1.0F;
    float Saturation = 0.0F;
    float Vibrance = 0.0F;
    float Lift = 1.0F;
    float StepU = 0.0F;  // blur step (uv per texel along the pass axis)
    float StepV = 0.0F;
    float BlurCenterWeight = 1.0F; // 1 / wsum (blur passes)
    float BlurTapOffset[12] = {};  // precomputed bilinear tap offsets in texels
    float BlurTapWeight[12] = {};  // precomputed normalized pair weights (w_i / wsum)
    float PassLoopCount = 0.0F;    // 8.0 for down pass (8 horizontal pairs); [0..12] active blur pairs
    float LiftMinusOne = 0.0F;     // Lift - 1.0 (down pass)
    float DownGainScale = 0.0F;    // Gain * (1/16) (down pass)
    float BloomAdapt = 0.0F;       // scene-adaptive threshold weight [0, 1] (down pass)
};
static_assert(sizeof(PicaBloomPassParams) == 208 && sizeof(PicaBloomPassParams) <= 256);

// pass 0: threshold + 1/8 downsample of the source content rect;
// pass 1: horizontal (U) blur of [0] -> [1];
// pass 2: vertical (V) blur of [1] -> [2];
// pass 3: wide 1/16 horizontal (U) blur + 2x downsample of [2] -> Wide[0];
// pass 4: wide 1/16 vertical (V) blur of Wide[0] -> Wide[1];
// pass 5: single-tap upscale read of Wide[1] -> [2] (blended via ConstAlpha).
[[nodiscard]] inline PicaBloomPassParams BuildPicaBloomPassParams(const PicaScanoutUvParams& source, bool flip,
                                                                  const PicaBloomPlan& plan, int pass,
                                                                  const PicaPostTuning& tuning = {},
                                                                  bool applyGrade = true) noexcept {
    PicaBloomPassParams params;
    params.Threshold = plan.Threshold;
    params.Gain = plan.Gain;
    if (pass == 0) {
        params.Uv = source;
        params.Uv.Flip = flip ? 1.0F : 0.0F;
        params.Uv.Reserved = 1.0F;
        if (ShouldApplyPicaBloomPass0Grade(applyGrade, tuning)) {
            const PicaScanoutPostParams grade = BuildPicaScanoutPostParams(source, false, true, true, tuning, false);
            params.Grade = 1.0F;
            params.Exposure = grade.Exposure;
            params.Gamma = grade.Gamma;
            params.Saturation = grade.Saturation;
            params.Vibrance = grade.Vibrance;
            params.Lift = grade.Lift;
            params.LiftMinusOne = grade.Lift - 1.0F;
        } else {
            params.Grade = 0.0F;
            params.Exposure = 1.0F;
            params.Gamma = 1.0F;
            params.Saturation = 0.0F;
            params.Vibrance = 0.0F;
            params.Lift = 1.0F;
            params.LiftMinusOne = 0.0F;
        }
        params.PassLoopCount = 8.0F;
        params.DownGainScale = plan.Gain * (1.0F / 16.0F);
        params.BloomAdapt = std::clamp(tuning.BloomAdapt, 0.0F, 1.0F);
        return params;
    }
    const bool readsWideTarget = (pass == 4 || pass == 5);
    const uint32_t srcW = readsWideTarget ? plan.WideWidth : plan.Width;
    const uint32_t srcH = readsWideTarget ? plan.WideHeight : plan.Height;
    const uint32_t srcAllocW =
        std::max<uint32_t>(1U, std::max(readsWideTarget ? plan.WideAllocWidth : plan.AllocWidth, srcW));
    const uint32_t srcAllocH =
        std::max<uint32_t>(1U, std::max(readsWideTarget ? plan.WideAllocHeight : plan.AllocHeight, srcH));
    const float rcpW = 1.0F / static_cast<float>(srcAllocW);
    const float rcpH = 1.0F / static_cast<float>(srcAllocH);
    const float scaleU = static_cast<float>(std::max<uint32_t>(1U, srcW)) * rcpW;
    const float scaleV = static_cast<float>(std::max<uint32_t>(1U, srcH)) * rcpH;
    params.Uv.Flip = flip ? 1.0F : 0.0F;
    params.Uv.Reserved = 1.0F;
    params.Uv.ScaleU = scaleU;
    params.Uv.ScaleV = scaleV;
    params.Uv.MinU = 0.5F * rcpW;
    params.Uv.MinV = 0.5F * rcpH;
    params.Uv.MaxU = std::max(params.Uv.MinU, scaleU - 0.5F * rcpW);
    params.Uv.MaxV = std::max(params.Uv.MinV, scaleV - 0.5F * rcpH);
    params.Uv.RcpTexU = rcpW;
    params.Uv.RcpTexV = rcpH;
    if (pass == 5) {
        // Single bilinear centre tap from Wide[1] for hardware ConstAlpha composite into [2].
        params.Sigma = 0.0F;
        params.StepU = 0.0F;
        params.StepV = 0.0F;
        params.BlurCenterWeight = 1.0F;
        params.PassLoopCount = 0.0F;
        return params;
    }
    if (pass == 3) {
        params.Sigma = plan.WideSigmaU;
        params.StepU = 2.0F * rcpW; // 1 wide (1/16) texel == 2 bloom (1/8) texels
        params.StepV = 0.0F;
    } else if (pass == 4) {
        params.Sigma = plan.WideSigmaV;
        params.StepU = 0.0F;
        params.StepV = rcpH;
    } else {
        params.Sigma = pass == 1 ? plan.SigmaU : plan.SigmaV;
        params.StepU = pass == 1 ? rcpW : 0.0F;
        params.StepV = pass == 1 ? 0.0F : rcpH;
    }
    // Precompute exact normalized center-merged bilinear Gaussian tap offsets
    // and weights on CPU: pair 0 merges half of the center tap (0.5 * w0) with
    // +/-1 at offset w1 / (0.5 + w1), and each subsequent pair i merges
    // (2i, 2i+1). Eliminates the separate center TEX fetch on all blur passes
    // (BlurCenterWeight = 0.0) while matching the 3-sigma Gaussian within
    // < 0.009 L1 across 720p, 1080p, and wide halo sigma ranges.
    const double sigma = std::max(static_cast<double>(params.Sigma), 0.5);
    const double k = -0.5 / (sigma * sigma);
    const double maxRadius = sigma * 2.75;
    double rawWeights[12] = {};
    double rawOffsets[12] = {};
    const double w1 = std::exp(1.0 * k);
    rawWeights[0] = 0.5 + w1;
    rawOffsets[0] = w1 / rawWeights[0];
    double wsum = 2.0 * rawWeights[0];
    int pairCount = 1;
    for (int i = 1; i < 12; ++i) {
        const double o1 = static_cast<double>(2 * i);
        if (o1 > maxRadius) {
            break;
        }
        const double o2 = o1 + 1.0;
        const double wa = std::exp(o1 * o1 * k);
        const double wb = std::exp(o2 * o2 * k);
        const double w = wa + wb;
        rawWeights[i] = w;
        rawOffsets[i] = (o1 * wa + o2 * wb) / w;
        wsum += 2.0 * w;
        pairCount = i + 1;
    }
    const double invWsum = 1.0 / wsum;
    params.BlurCenterWeight = 0.0F;
    params.PassLoopCount = static_cast<float>(pairCount);
    for (int i = 0; i < pairCount; ++i) {
        params.BlurTapOffset[i] = static_cast<float>(rawOffsets[i]);
        params.BlurTapWeight[i] = static_cast<float>(rawWeights[i] * invWsum);
    }
    return params;
}

// CPU references for Super-Wave 3 post-FX math (mirrors GLSL shaders).
struct PicaBloomAdaptiveResult {
    float Threshold = 0.0F;
    float Gain = 0.0F;
};

[[nodiscard]] inline PicaBloomAdaptiveResult ComputePicaBloomAdaptiveParams(
    float baseThreshold, float sceneMeanLuma, float bloomAdapt) noexcept {
    const float baseGain = kPicaBloomGreyValue / std::max(baseThreshold * (1.0F - baseThreshold), 0.04F);
    if (!(bloomAdapt > 0.0F)) {
        return {baseThreshold, baseGain};
    }
    const float adapt = std::clamp(bloomAdapt, 0.0F, 1.0F);
    const float adaptedTh = std::clamp(std::max(baseThreshold, sceneMeanLuma * 0.92F), 0.10F, 0.92F);
    const float effTh = baseThreshold + (adaptedTh - baseThreshold) * adapt;
    const float adaptedGain = kPicaBloomGreyValue / std::max(effTh * (1.0F - effTh), 0.04F);
    const float effGain = baseGain + (adaptedGain - baseGain) * adapt;
    return {effTh, effGain};
}

[[nodiscard]] inline float PicaAoPairConvexity(float d0, float da, float db, float pivot, float sign, float gain,
                                               float maxRelative, float asymLimit = 0.0F) noexcept {
    const float e0 = std::max(std::fabs(d0 - pivot), 1.0e-6F);
    const float ra = (da - d0) * sign / e0;
    const float rb = (db - d0) * sign / e0;
    const float ridge = (ra + rb) * 0.5F;
    const float gap = std::max(std::fabs(ra), std::fabs(rb));
    const float lo = maxRelative * 0.5F;
    float t = (gap - lo) / std::max(maxRelative - lo, 1.0e-6F);
    t = std::clamp(t, 0.0F, 1.0F);
    float range = 1.0F - t * t * (3.0F - 2.0F * t);
    if (asymLimit > 0.0F) {
        const float hi = std::max(ra, rb);
        const float nlo = std::min(ra, rb);
        const float step = hi - std::max(nlo, 0.0F);
        const float alo = asymLimit * 0.5F;
        float u = (step - alo) / std::max(asymLimit - alo, 1.0e-6F);
        u = std::clamp(u, 0.0F, 1.0F);
        range *= 1.0F - u * u * (3.0F - 2.0F * u);
    }
    return std::clamp(ridge * gain, 0.0F, 1.0F) * range;
}

[[nodiscard]] inline std::array<float, 3> PicaPostApplyGlamayreGi(
    std::array<float, 3> color, std::array<float, 4> bloom, float giStrength, float giSat,
    float giBlackFade, float giContrast) noexcept {
    for (float& c : color) {
        c = std::clamp(c, 0.0F, 1.0F);
    }
    const float luma = 0.299F * color[0] + 0.587F * color[1] + 0.114F * color[2];
    const float localLuma = std::clamp(bloom[3], 0.0F, 1.0F);
    const float ft = std::clamp(luma / std::max(giBlackFade, 1.0F / 256.0F), 0.0F, 1.0F);
    const float fade = ft * ft * (3.0F - 2.0F * ft);
    const float bloomMax = std::max(bloom[0], std::max(bloom[1], bloom[2]));
    std::array<float, 3> bounceHue = {1.0F, 1.0F, 1.0F};
    if (bloomMax > 1.0F / 256.0F) {
        for (size_t i = 0U; i < 3U; ++i) {
            bounceHue[i] = 1.0F + ((bloom[i] / bloomMax) - 1.0F) * giSat;
        }
    }
    const float bounceAmt = giStrength * localLuma * (1.0F - luma) * fade;
    const float contrastGain = std::clamp(1.0F + giContrast * (luma - localLuma) * 2.0F, 0.5F, 1.5F);
    return {
        std::clamp(color[0] * (contrastGain + bounceHue[0] * bounceAmt), 0.0F, 1.0F),
        std::clamp(color[1] * (contrastGain + bounceHue[1] * bounceAmt), 0.0F, 1.0F),
        std::clamp(color[2] * (contrastGain + bounceHue[2] * bounceAmt), 0.0F, 1.0F),
    };
}

[[nodiscard]] inline float PicaCasFarScale(float d0, float pivot, float sign,
                                           float casFarFade, float casFarRef) noexcept {
    if (!(casFarFade > 0.0F)) {
        return 1.0F;
    }
    const float e0 = std::fabs((d0 - pivot) * sign);
    const float lo = casFarRef * 0.2F;
    const float hi = casFarRef * 1.2F;
    float t = (e0 - lo) / std::max(hi - lo, 1.0e-6F);
    t = std::clamp(t, 0.0F, 1.0F);
    const float nearW = t * t * (3.0F - 2.0F * t);
    return 1.0F - std::clamp(casFarFade, 0.0F, 1.0F) * (1.0F - nearW);
}

// Uniform payload for tools/sm3dl/deko3d_scanout/scanout_fsh.glsl: scales [0,1]
// into the rendered sub-rectangle (and optional LCD crop inside a padded
// display transfer) and clamps at the centers of the outer valid texels so
// bilinear filtering never samples padding or stale texels outside Content.
[[nodiscard]] constexpr PicaScanoutUvParams PlanPicaScanoutUv(
    bool flip, uint32_t contentWidth, uint32_t contentHeight,
    uint32_t allocWidth, uint32_t allocHeight,
    uint32_t outputWidth = 0U, uint32_t outputHeight = 0U,
    uint32_t cropX = 0U, uint32_t cropY = 0U,
    uint32_t cropWidth = 0U, uint32_t cropHeight = 0U,
    float sourceX = 0.0F, float sourceY = 0.0F,
    float sourceWidth = 0.0F, float sourceHeight = 0.0F) noexcept {
    PicaScanoutUvParams out;
    out.Flip = flip ? 1.0F : 0.0F;
    if (allocWidth != 0U && allocHeight != 0U) {
        const uint32_t cw = std::clamp<uint32_t>(contentWidth, 1U, allocWidth);
        const uint32_t ch = std::clamp<uint32_t>(contentHeight, 1U, allocHeight);
        const float allocW = static_cast<float>(allocWidth);
        const float allocH = static_cast<float>(allocHeight);
        out.RcpTexU = 1.0F / allocW;
        out.RcpTexV = 1.0F / allocH;
        const float contentW = static_cast<float>(cw);
        const float contentH = static_cast<float>(ch);
        const bool hasCrop = outputWidth != 0U && outputHeight != 0U &&
                             cropWidth != 0U && cropHeight != 0U &&
                             cropX + cropWidth <= outputWidth &&
                             cropY + cropHeight <= outputHeight &&
                             (cropX != 0U || cropY != 0U ||
                              cropWidth != outputWidth || cropHeight != outputHeight);
        // A source rectangle in parts of a pixel (output coordinates) takes
        // the place of the whole-pixel crop. It may reach past the content:
        // the mapping stays exact and the clamp repeats the edge texels.
        const bool hasSource = outputWidth != 0U && outputHeight != 0U && sourceWidth > 0.0F && sourceHeight > 0.0F;
        if (hasSource) {
            const float firstV = flip ? static_cast<float>(outputHeight) - sourceY - sourceHeight : sourceY;
            const float startTexelU = (sourceX / static_cast<float>(outputWidth)) * contentW;
            const float endTexelU = ((sourceX + sourceWidth) / static_cast<float>(outputWidth)) * contentW;
            const float startTexelV = (firstV / static_cast<float>(outputHeight)) * contentH;
            const float endTexelV = ((firstV + sourceHeight) / static_cast<float>(outputHeight)) * contentH;
            const auto inside = [](float texel, float limit) constexpr noexcept {
                return texel < 0.0F ? 0.0F : (texel > limit ? limit : texel);
            };
            out.OffsetU = startTexelU / allocW;
            out.OffsetV = startTexelV / allocH;
            out.ScaleU = (endTexelU - startTexelU) / allocW;
            out.ScaleV = (endTexelV - startTexelV) / allocH;
            out.MinU = (inside(startTexelU, contentW - 1.0F) + 0.5F) / allocW;
            out.MinV = (inside(startTexelV, contentH - 1.0F) + 0.5F) / allocH;
            out.MaxU = (inside(endTexelU, contentW) - 0.5F) / allocW;
            out.MaxV = (inside(endTexelV, contentH) - 0.5F) / allocH;
            if (out.MaxU < out.MinU) out.MaxU = out.MinU;
            if (out.MaxV < out.MinV) out.MaxV = out.MinV;
            return out;
        }
        if (hasCrop) {
            const uint32_t vFirst = flip ? (outputHeight - cropY - cropHeight) : cropY;
            const float startTexelU =
                (static_cast<float>(cropX) / static_cast<float>(outputWidth)) * contentW;
            const float endTexelU =
                (static_cast<float>(cropX + cropWidth) / static_cast<float>(outputWidth)) * contentW;
            const float startTexelV =
                (static_cast<float>(vFirst) / static_cast<float>(outputHeight)) * contentH;
            const float endTexelV =
                (static_cast<float>(vFirst + cropHeight) / static_cast<float>(outputHeight)) * contentH;
            const auto ceilNonNeg = [](float v) constexpr noexcept {
                if (v <= 0.0F) return 0.0F;
                const float trunc = static_cast<float>(static_cast<uint32_t>(v));
                return v > trunc + 1.0e-5F ? trunc + 1.0F : trunc;
            };
            const auto floorNonNeg = [](float v) constexpr noexcept {
                if (v <= 0.0F) return 0.0F;
                const float trunc = static_cast<float>(static_cast<uint32_t>(v));
                return v >= trunc + 1.0F - 1.0e-5F ? trunc + 1.0F : trunc;
            };
            out.OffsetU = startTexelU / allocW;
            out.OffsetV = startTexelV / allocH;
            out.ScaleU = (endTexelU - startTexelU) / allocW;
            out.ScaleV = (endTexelV - startTexelV) / allocH;
            out.MinU = (ceilNonNeg(startTexelU) + 0.5F) / allocW;
            out.MinV = (ceilNonNeg(startTexelV) + 0.5F) / allocH;
            out.MaxU = (floorNonNeg(endTexelU) - 0.5F) / allocW;
            out.MaxV = (floorNonNeg(endTexelV) - 0.5F) / allocH;
        } else {
            out.OffsetU = 0.0F;
            out.OffsetV = 0.0F;
            out.ScaleU = contentW / allocW;
            out.ScaleV = contentH / allocH;
            out.MinU = 0.5F / allocW;
            out.MinV = 0.5F / allocH;
            out.MaxU = (contentW - 0.5F) / allocW;
            out.MaxV = (contentH - 0.5F) / allocH;
        }
        if (out.MinU > out.MaxU) {
            const float midU = out.OffsetU + 0.5F * out.ScaleU;
            out.MinU = midU;
            out.MaxU = midU;
        }
        if (out.MinV > out.MaxV) {
            const float midV = out.OffsetV + 0.5F * out.ScaleV;
            out.MinV = midV;
            out.MaxV = midV;
        }
    }
    return out;
}

// FXAA always stays active on 1x targets whenever configured, regardless of
// dynamic resolution scale, so sub-native DRS scenes (e.g. 2.75x..3.50x on a
// 4.50x docked target) never lose edge anti-aliasing or expose raw staircases
// to AMD CAS sharpening.
inline constexpr float kPicaDrsCasAttenuationStartScale = 3.00F;
inline constexpr float kPicaDrsCasAttenuationFloorScale = 2.00F;
inline constexpr float kPicaDrsCasMinFactor = 0.35F;

[[nodiscard]] constexpr float PicaDrsCasScaleFactor(float currentNominalScale) noexcept {
    if (!(currentNominalScale > 0.0F) || currentNominalScale >= kPicaDrsCasAttenuationStartScale) {
        return 1.0F;
    }
    const float span = kPicaDrsCasAttenuationStartScale - kPicaDrsCasAttenuationFloorScale;
    const float t = std::clamp((currentNominalScale - kPicaDrsCasAttenuationFloorScale) / span, 0.0F, 1.0F);
    return kPicaDrsCasMinFactor + (1.0F - kPicaDrsCasMinFactor) * t;
}

inline void ApplyPicaDrsCasAttenuation(PicaScanoutPostParams& params, float currentNominalScale) noexcept {
    if (!(params.SharpenStrength > 0.0F)) {
        return;
    }
    const float factor = PicaDrsCasScaleFactor(currentNominalScale);
    if (factor >= 0.9999F) {
        return;
    }
    params.SharpenStrength = std::clamp(params.SharpenStrength * factor, 0.0F, 1.0F);
    params.SharpenLimit *= factor;
    params.CasPeak = -1.0F / (8.0F - 3.0F * params.SharpenStrength);
}

[[nodiscard]] constexpr bool PicaPostFxaaActiveAtScale(
    bool fxaaConfigured, bool /*gradeActive*/, float /*sharpenStrength*/,
    float /*currentNominalScale*/, float /*allocNominalScale*/) noexcept {
    return fxaaConfigured;
}

// Disables FXAA when hardware MSAA antialiased the 3D scene (msaaSamples > 1)
// so interior texture detail stays razor-sharp while preserving grade / CAS /
// bloom / lightroom.
[[nodiscard]] constexpr bool PicaPostFxaaActiveForTarget(
    bool fxaaConfigured, bool gradeActive, float sharpenStrength,
    float currentNominalScale, float allocNominalScale,
    uint8_t msaaSamples) noexcept {
    if (msaaSamples > 1U) {
        return false;
    }
    return PicaPostFxaaActiveAtScale(fxaaConfigured, gradeActive, sharpenStrength,
                                     currentNominalScale, allocNominalScale);
}

// ---- Clean-room analytical SMAA 1x (3-pass morphological AA) ----------------

inline constexpr uint32_t kPicaSmaaDefaultMaxSearchSteps = 12U;
inline constexpr float kPicaSmaaDefaultEdgeThreshold = 0.08F;
// Scissor margins around PrimaryTransferRect so 1x SMAA Edge/Weights/Blend
// produce bit-identical pixels inside PrimaryTransferRect:
// - Weights (+1 px): blend fetches weights at p, p+(1,0), p+(0,1).
// - Edges (+14 px): weights searches +/-12 px and checks crossing end-caps at
//   +13 from weights (+14 from post/blend).
inline constexpr uint32_t kPicaSmaaWeightScissorMarginPx = 1U;
inline constexpr uint32_t kPicaSmaaEdgeScissorMarginPx = kPicaSmaaDefaultMaxSearchSteps + 2U;

// Shared UBO layout for scanout_smaa_{edge,weight,blend}_fsh.glsl (std140, 64 B).
struct PicaSmaaPassParams {
    PicaScanoutUvParams Uv;
    float MaxCoordX = 0.0F;      // contentW - 1
    float MaxCoordY = 0.0F;      // contentH - 1
    float MaxSearchSteps = 12.0F;
    float EdgeThreshold = 0.08F;
};
static_assert(sizeof(PicaSmaaPassParams) == 64U && sizeof(PicaSmaaPassParams) <= 256U);

[[nodiscard]] constexpr PicaSmaaPassParams BuildPicaSmaaPassParams(
    const PicaScanoutUvParams& uvParams, uint32_t contentW, uint32_t contentH,
    uint32_t maxSearchSteps = kPicaSmaaDefaultMaxSearchSteps,
    float edgeThreshold = kPicaSmaaDefaultEdgeThreshold) noexcept {
    PicaSmaaPassParams out{};
    out.Uv = uvParams;
    out.MaxCoordX = contentW > 0U ? static_cast<float>(contentW - 1U) : 0.0F;
    out.MaxCoordY = contentH > 0U ? static_cast<float>(contentH - 1U) : 0.0F;
    out.MaxSearchSteps = static_cast<float>(std::clamp<uint32_t>(maxSearchSteps, 1U, 32U));
    out.EdgeThreshold = std::clamp(edgeThreshold, 0.01F, 0.5F);
    return out;
}

// Activation predicate for clean-room analytical SMAA 1x: runs strictly on 1x
// targets when SMAA mode is selected, shaders are loaded, and the frame is not
// a solid blackout wipe. Returns false for Off, FXAA, 2x MSAA, and 4x MSAA so
// SMAA targets are never allocated (0 B VRAM) and passes never execute (0 ms).
[[nodiscard]] constexpr bool ShouldUsePicaSmaa(bool smaaFrameActive, uint8_t targetMsaaSamples,
                                               bool skipBlackoutPostFx, bool smaaShadersReady) noexcept {
    return smaaFrameActive && targetMsaaSamples <= 1U && !skipBlackoutPostFx && smaaShadersReady;
}

[[nodiscard]] constexpr bool ShouldAllocatePicaSmaaTargets(bool smaaFrameActive, uint8_t targetMsaaSamples,
                                                           bool skipBlackoutPostFx,
                                                           bool smaaShadersReady) noexcept {
    return ShouldUsePicaSmaa(smaaFrameActive, targetMsaaSamples, skipBlackoutPostFx, smaaShadersReady);
}

// Pure eligibility predicate for fusing SMAA Pass 3 (neighborhood blend) into
// scanout_post_smaa_fsh.glsl whenever SMAA 1x and 3D remaster post run together
// on a 1x target. Skips standalone Pass 3 write/read, trailing barrier, and swap.
[[nodiscard]] constexpr bool CanUseFusedSmaaPostPass(bool wantSmaa, uint8_t targetMsaaSamples,
                                                     bool usePostShader,
                                                     bool hasPostSmaaShader) noexcept {
    return wantSmaa && targetMsaaSamples <= 1U && usePostShader && hasPostSmaaShader;
}

// True when fused SMAA Pass 1/2 and Bloom Pass 0/1/2 can interleave inside
// ApplyTargetFxaa to eliminate two DkBarrier_Full pipeline stalls per frame.
[[nodiscard]] constexpr bool CanInterleaveFusedSmaaAndBloom(bool useFusedSmaaPost,
                                                            bool needBloomImage) noexcept {
    return useFusedSmaaPost && needBloomImage;
}

// Trailing DkBarrier_Full after RenderPicaSmaa is redundant whenever SMAA Pass 3
// is fused into post OR another bloom/AO/post pass immediately follows (each
// opens with its own DkBarrier_Full + DkInvalidateFlags_Image).
[[nodiscard]] constexpr bool ShouldEmitSmaaTrailingBarrier(bool fuseWithPost,
                                                           bool postPassFollows) noexcept {
    return !fuseWithPost && !postPassFollows;
}

// CPU reference mirror of scanout_smaa_weight_fsh.glsl's 2-texel linear edge
// search: simulates hardware linear filtering at +/-0.25 texels from each near
// texel center toward the far texel (0.75 * eNear + 0.25 * eFar), clamped to
// [0, length - 1], so host tests verify bit-exact parity with 1-texel search.
[[nodiscard]] constexpr int EvaluatePicaSmaa2TexelLinearSpan(const uint8_t* edgeBits, int length,
                                                             int startIdx, int dir,
                                                             int maxSteps) noexcept {
    if (edgeBits == nullptr || length <= 0 || startIdx < 0 || startIdx >= length || maxSteps <= 0 ||
        (dir != -1 && dir != 1)) {
        return 0;
    }
    const int avail = (dir < 0) ? startIdx : (length - 1 - startIdx);
    const int limit = avail < maxSteps ? avail : maxSteps;
    const int maxPairs = (maxSteps + 1) >> 1;
    int dist = 0;
    for (int s = 0; s < maxPairs; ++s) {
        const int i = s * 2;
        if (i >= limit) {
            break;
        }
        const int idxNear = startIdx + dir * (i + 1);
        const int idxFar = startIdx + dir * (i + 2);
        const float eNear = edgeBits[idxNear] != 0U ? 1.0F : 0.0F;
        // Clamped linear tap at boundary (idxFar out of [0, length - 1]) lands on
        // the exact center of idxNear -> 1.0 * eNear.
        const bool farValid = idxFar >= 0 && idxFar < length;
        const float eFar = farValid ? (edgeBits[idxFar] != 0U ? 1.0F : 0.0F) : eNear;
        const float val = 0.75F * eNear + 0.25F * eFar;
        if (val > 0.875F) {
            dist = (i + 2) < limit ? (i + 2) : limit;
        } else {
            if (val > 0.5F) {
                dist = i + 1;
            }
            break;
        }
    }
    return dist;
}

// CPU reference mirror of EvalTrapezoid() in scanout_smaa_weight_fsh.glsl for
// host-side mathematical verification across Flat, L-shape, Z-step, and U-shape spans.
struct PicaSmaaTrapezoidWeights {
    float PosSide = 0.0F;
    float NegSide = 0.0F;
};

[[nodiscard]] constexpr PicaSmaaTrapezoidWeights EvaluatePicaSmaaTrapezoidWeights(
    float dL, float dR, int sL, int sR) noexcept {
    const float len = dL + dR + 1.0F;
    const float mid = 0.5F * len;
    const float invMid = 1.0F / (mid > 0.5F ? mid : 0.5F);
    const float u0 = dL;
    const float u1 = dL + 1.0F;

    const float uL1 = u1 < mid ? u1 : mid;
    const float lenL = (uL1 - u0) > 0.0F ? (uL1 - u0) : 0.0F;
    const float yL0 = std::clamp(1.0F - u0 * invMid, 0.0F, 1.0F);
    const float yL1 = std::clamp(1.0F - uL1 * invMid, 0.0F, 1.0F);
    const float wL = 0.25F * (yL0 + yL1) * lenL;

    const float uR0 = u0 > mid ? u0 : mid;
    const float lenR = (u1 - uR0) > 0.0F ? (u1 - uR0) : 0.0F;
    const float yR0 = std::clamp((uR0 - mid) * invMid, 0.0F, 1.0F);
    const float yR1 = std::clamp((u1 - mid) * invMid, 0.0F, 1.0F);
    const float wR = 0.25F * (yR0 + yR1) * lenR;

    const float fSL = static_cast<float>(sL);
    const float fSR = static_cast<float>(sR);
    const float wPos = (fSL > 0.0F ? fSL : 0.0F) * wL + (fSR > 0.0F ? fSR : 0.0F) * wR;
    const float wNeg = (-fSL > 0.0F ? -fSL : 0.0F) * wL + (-fSR > 0.0F ? -fSR : 0.0F) * wR;
    return {std::clamp(wPos, 0.0F, 0.5F), std::clamp(wNeg, 0.0F, 0.5F)};
}

// Target failure accounting: separates genuine GPU memory/descriptor allocation
// failures (which drive OutOfMemoryEvents / gl_oom) from non-OOM copy-plan or
// producer-lookup rejections.
enum class PicaTargetFailureKind : uint8_t {
    OomAllocation = 0,
    NonOomCopyRejection = 1,
};

struct PicaTargetFailureAccounting {
    uint64_t Failures = 0;
    uint64_t OomFailures = 0;
    uint64_t CopyRejections = 0;

    // Records a failure and returns the prior count for that specific bucket
    // (used to cap diagnostic log bursts per bucket independently).
    constexpr uint64_t Record(PicaTargetFailureKind kind) noexcept {
        ++Failures;
        if (kind == PicaTargetFailureKind::OomAllocation) {
            return OomFailures++;
        }
        return CopyRejections++;
    }
};

[[nodiscard]] constexpr uint64_t ComputeDeko3dOutOfMemoryEvents(
    uint64_t streamFailures, uint64_t targetOomFailures) noexcept {
    return streamFailures + targetOomFailures;
}

// ---- fullscreen clear-quad hardware fast-clear & ZCULL reset promotion ------

// Statically proves whether every enabled channel in `colorMask` (R=1, G=2,
// B=4, A=8) produced by the 6 PICA TEV stages is an exact fragment-independent
// constant (depends ONLY on Constant, Previous, PreviousBuffer, and any
// vertex-proven constant PrimaryColor channels in `constantPrimaryColorMask` --
// never lighting, Texture0..2, or ProcTex). Evaluates the exact RGBA
// using PICA's 8-bit quantization, clamping, and 1x/2x/4x scale rules.
[[nodiscard]] inline bool TryEvaluatePicaTevConstantRgba(
    const Renderer3ds::PicaTevProgram& program,
    const std::array<std::array<float, 4>, 6>& tevConstants,
    const std::array<float, 4>& combinerBufferColor, uint8_t colorMask,
    std::array<float, 4>& outRgba,
    const std::array<float, 4>* constantPrimaryColor = nullptr,
    uint8_t constantPrimaryColorMask = 0U) noexcept {
    outRgba = {0.0F, 0.0F, 0.0F, 0.0F};
    const uint8_t mask = static_cast<uint8_t>(colorMask & 0xFU);
    if (mask == 0U) {
        return true;
    }
    struct KnownScalar {
        bool Known = false;
        float Value = 0.0F;
    };
    using KnownVec4 = std::array<KnownScalar, 4>;
    const auto makeConst = [](float v) noexcept -> KnownScalar {
        if (!std::isfinite(v) || v < 0.0F || v > 1.0F) {
            return {false, 0.0F};
        }
        return {true, v};
    };
    const auto round255 = [](float v) noexcept -> float {
        return std::floor(std::clamp(v, 0.0F, 1.0F) * 255.0F + 0.5F) / 255.0F;
    };
    const auto applyColorOp = [](const KnownVec4& src, uint32_t op) noexcept -> std::array<KnownScalar, 3> {
        std::array<KnownScalar, 3> r{src[0], src[1], src[2]};
        switch (op & 14U) {
            case 0U: break;
            case 2U: r = {src[3], src[3], src[3]}; break;
            case 4U: r = {src[0], src[0], src[0]}; break;
            case 8U: r = {src[1], src[1], src[1]}; break;
            case 12U: r = {src[2], src[2], src[2]}; break;
            default: return {};
        }
        if ((op & 1U) != 0U) {
            for (auto& c : r) {
                if (c.Known) {
                    c.Value = 1.0F - c.Value;
                }
            }
        }
        return r;
    };
    const auto applyAlphaOp = [](const KnownVec4& src, uint32_t op) noexcept -> KnownScalar {
        const size_t ch = op < 2U ? 3U : (op < 4U ? 0U : (op < 6U ? 1U : 2U));
        KnownScalar s = src[ch];
        if ((op & 1U) != 0U && s.Known) {
            s.Value = 1.0F - s.Value;
        }
        return s;
    };
    const auto evalScalarOp = [&](uint32_t op, KnownScalar a, KnownScalar b, KnownScalar c) noexcept -> KnownScalar {
        switch (op) {
            case 0U:
                return a.Known ? KnownScalar{true, round255(a.Value)} : KnownScalar{};
            case 1U:
                return (a.Known && b.Known) ? KnownScalar{true, round255(a.Value * b.Value)} : KnownScalar{};
            case 2U:
                return (a.Known && b.Known) ? KnownScalar{true, round255(a.Value + b.Value)} : KnownScalar{};
            case 3U:
                return (a.Known && b.Known) ? KnownScalar{true, round255(a.Value + b.Value - 0.5F)} : KnownScalar{};
            case 4U:
                if (c.Known && c.Value == 0.0F && b.Known) {
                    return {true, round255(b.Value)};
                }
                if (c.Known && c.Value == 1.0F && a.Known) {
                    return {true, round255(a.Value)};
                }
                return (a.Known && b.Known && c.Known)
                           ? KnownScalar{true, round255(b.Value + (a.Value - b.Value) * c.Value)}
                           : KnownScalar{};
            case 5U:
                return (a.Known && b.Known) ? KnownScalar{true, round255(a.Value - b.Value)} : KnownScalar{};
            case 8U:
                return (a.Known && b.Known && c.Known)
                           ? KnownScalar{true, round255(a.Value * b.Value + c.Value)}
                           : KnownScalar{};
            case 9U:
                return (a.Known && b.Known && c.Known)
                           ? KnownScalar{true, round255(std::min(a.Value + b.Value, 1.0F) * c.Value)}
                           : KnownScalar{};
            default:
                return {};
        }
    };

    KnownVec4 buffer{{{true, 0.0F}, {true, 0.0F}, {true, 0.0F}, {true, 0.0F}}};
    KnownVec4 nextBuffer{{makeConst(combinerBufferColor[0]), makeConst(combinerBufferColor[1]),
                          makeConst(combinerBufferColor[2]), makeConst(combinerBufferColor[3])}};
    KnownVec4 previous{{{true, 0.0F}, {true, 0.0F}, {true, 0.0F}, {true, 0.0F}}};

    const auto resolveSource = [&](uint32_t src, size_t stage) noexcept -> KnownVec4 {
        if (src == 0U && constantPrimaryColor != nullptr && constantPrimaryColorMask != 0U) {
            KnownVec4 primary{};
            for (size_t c = 0U; c < 4U; ++c) {
                if ((constantPrimaryColorMask & (1U << c)) != 0U) {
                    const KnownScalar s = makeConst((*constantPrimaryColor)[c]);
                    if (s.Known) {
                        primary[c] = {true, round255(s.Value)};
                    }
                }
            }
            return primary;
        }
        if (src == 13U) {
            return buffer;
        }
        if (src == 14U) {
            return {{makeConst(tevConstants[stage][0]), makeConst(tevConstants[stage][1]),
                     makeConst(tevConstants[stage][2]), makeConst(tevConstants[stage][3])}};
        }
        if (src == 15U) {
            return previous;
        }
        return {};
    };

    for (size_t stage = 0U; stage < program.Stages.size(); ++stage) {
        const auto& words = program.Stages[stage];
        const uint32_t colorOp = words[2] & 0xFU;
        const uint32_t alphaOp = (words[2] >> 16U) & 0xFU;
        const uint32_t rgbScaleBits = words[3] & 3U;
        const uint32_t alphaScaleBits = (words[3] >> 16U) & 3U;
        const float rgbFactor = static_cast<float>(rgbScaleBits < 3U ? (1U << rgbScaleBits) : 1U);
        const float alphaFactor = static_cast<float>(alphaScaleBits < 3U ? (1U << alphaScaleBits) : 1U);

        std::array<std::array<KnownScalar, 3>, 3> rgbInputs{};
        std::array<KnownScalar, 3> alphaInputs{};
        for (uint32_t inp = 0U; inp < 3U; ++inp) {
            uint32_t rgbSrc = (words[0] >> (inp * 4U)) & 0xFU;
            uint32_t alphaSrc = (words[0] >> (16U + inp * 4U)) & 0xFU;
            if (stage == 0U && inp < 2U) {
                if (rgbSrc == 15U) {
                    rgbSrc = (words[0] >> 8U) & 0xFU;
                }
                if (alphaSrc == 15U) {
                    alphaSrc = (words[0] >> 24U) & 0xFU;
                }
            }
            rgbInputs[inp] = applyColorOp(resolveSource(rgbSrc, stage), (words[1] >> (inp * 4U)) & 0xFU);
            alphaInputs[inp] = applyAlphaOp(resolveSource(alphaSrc, stage), (words[1] >> (12U + inp * 4U)) & 7U);
        }

        KnownVec4 nextPrev{};
        if (colorOp == 6U || colorOp == 7U) {
            const bool allKnown = rgbInputs[0][0].Known && rgbInputs[0][1].Known && rgbInputs[0][2].Known &&
                                  rgbInputs[1][0].Known && rgbInputs[1][1].Known && rgbInputs[1][2].Known;
            if (allKnown) {
                float dot = 0.0F;
                for (size_t c = 0U; c < 3U; ++c) {
                    dot += (rgbInputs[0][c].Value - 0.5F) * (rgbInputs[1][c].Value - 0.5F);
                }
                const float r = round255(dot * 4.0F);
                for (size_t c = 0U; c < 3U; ++c) {
                    nextPrev[c] = {true, std::clamp(r * rgbFactor, 0.0F, 1.0F)};
                }
                if (colorOp == 7U) {
                    nextPrev[3] = {true, std::clamp(r * alphaFactor, 0.0F, 1.0F)};
                }
            }
        } else {
            for (size_t c = 0U; c < 3U; ++c) {
                const KnownScalar out = evalScalarOp(colorOp, rgbInputs[0][c], rgbInputs[1][c], rgbInputs[2][c]);
                if (out.Known) {
                    nextPrev[c] = {true, std::clamp(out.Value * rgbFactor, 0.0F, 1.0F)};
                }
            }
        }
        if (colorOp != 7U) {
            const KnownScalar outA = evalScalarOp(alphaOp, alphaInputs[0], alphaInputs[1], alphaInputs[2]);
            if (outA.Known) {
                nextPrev[3] = {true, std::clamp(outA.Value * alphaFactor, 0.0F, 1.0F)};
            }
        }

        previous = nextPrev;
        buffer = nextBuffer;
        if (stage < 4U) {
            if ((program.Control[0] & (1U << (8U + stage))) != 0U) {
                nextBuffer[0] = previous[0];
                nextBuffer[1] = previous[1];
                nextBuffer[2] = previous[2];
            }
            if ((program.Control[0] & (1U << (12U + stage))) != 0U) {
                nextBuffer[3] = previous[3];
            }
        }
    }

    for (size_t c = 0U; c < 4U; ++c) {
        if ((mask & (1U << c)) != 0U) {
            if (!previous[c].Known || !std::isfinite(previous[c].Value)) {
                return false;
            }
            outRgba[c] = previous[c].Value;
        }
    }
    return true;
}

// Updates a depth target's StencilHighBitClean (bit 0x80) flag after a
// hardware depth/stencil clear promoted from a fullscreen clear quad.
[[nodiscard]] constexpr bool UpdatePicaDepthStencilHighBitClean(
    bool currentClean, bool clearStencil, uint8_t stencilMask,
    uint8_t stencilValue, bool fullTargetClear,
    bool syncsAlternateSurface) noexcept {
    constexpr uint8_t kStencilHighBit = 0x80U;
    if (!clearStencil || (stencilMask & kStencilHighBit) == 0U) {
        return currentClean;
    }
    if ((stencilValue & kStencilHighBit) != 0U) {
        return false;
    }
    return (fullTargetClear && syncsAlternateSurface) ? true : currentClean;
}

struct PicaFullscreenClearQuadMatch {
    bool Matched = false;
    bool ClearColor = false;
    uint8_t ColorMask = 0U;
    std::array<float, 4> ColorRgba{};
    bool ClearDepth = false;
    float ClearDepthValue = 1.0F;
    bool ClearStencil = false;
    uint8_t StencilMask = 0U;
    uint8_t StencilValue = 0U;

    bool operator==(const PicaFullscreenClearQuadMatch&) const = default;
};

// Ultra-conservative detector promoting fullscreen constant-depth / constant-
// color clear quads (DepthCompare == Always) into hardware fast-clear +
// ZCULL reset. Falls back to normal draw on ANY ambiguity (fog, blend,
// dynamic alpha test, partial scissor/viewport, varying Z, textured/lit/
// vertex-color TEV, stencil compare != Always, unknown vertex transform, or
// non-convex / partial / culled coverage).
[[nodiscard]] inline PicaFullscreenClearQuadMatch TryMatchPicaFullscreenClearQuad(
    const Renderer3ds::PicaDrawView& draw, const PicaOutputMergerPlan& merger,
    const PicaViewportF& viewport, uint32_t scissorX, uint32_t scissorY,
    uint32_t scissorWidth, uint32_t scissorHeight,
    uint32_t targetExtentWidth, uint32_t targetExtentHeight,
    bool hasDepthTarget, bool anyCopyReference, bool bottomScrimActive,
    bool cullInvert, PicaAlphaTestOutcome alphaTestOutcome,
    bool depthBiasEnabled = false) noexcept {
    using C = Renderer3ds::PicaCompareFunction;
    using S = Renderer3ds::PicaStencilAction;
    using T = Renderer3ds::PicaTopology;
    using namespace Renderer3ds::VertexGeometry;

    PicaFullscreenClearQuadMatch result{};
    if (!hasDepthTarget || draw.DepthOnly || draw.FragmentOperationMode != 0U ||
        draw.WBuffering || draw.GlyphOutline > 0.0F || bottomScrimActive ||
        draw.FogEnabled || draw.FragmentFeatures.FogEnabled ||
        draw.FragmentLightingEnabled || draw.FragmentFeatures.FragmentLightingEnabled ||
        cullInvert || depthBiasEnabled ||
        targetExtentWidth == 0U || targetExtentHeight == 0U) {
        return result;
    }
    if (!std::isfinite(draw.DepthRange) || !std::isfinite(draw.NearPlane)) {
        return result;
    }
    // Must unconditionally overwrite depth.
    if (!draw.DepthWriteEnabled || (draw.DepthTestEnabled && draw.DepthCompare != C::Always)) {
        return result;
    }
    // Must not discard any fragment via alpha test.
    if (draw.AlphaTestEnabled && alphaTestOutcome != PicaAlphaTestOutcome::AlwaysPass) {
        return result;
    }
    // Stencil: allow disabled, read-only Always, or unconditional Keep/Zero/Replace.
    bool clearStencil = false;
    uint8_t stencilMask = 0U;
    uint8_t stencilValue = 0U;
    if (draw.Stencil.Enabled) {
        if (draw.Stencil.Compare != C::Always) {
            return result;
        }
        if (draw.Stencil.WriteMask != 0U) {
            if (draw.Stencil.Pass == S::Zero) {
                clearStencil = true;
                stencilMask = draw.Stencil.WriteMask;
                stencilValue = 0U;
            } else if (draw.Stencil.Pass == S::Replace) {
                clearStencil = true;
                stencilMask = draw.Stencil.WriteMask;
                stencilValue = draw.Stencil.Reference;
            } else if (draw.Stencil.Pass != S::Keep) {
                return result;
            }
        }
    }
    // Full unclipped viewport and scissor covering the entire active target.
    if (!(viewport.X <= 0.5F && viewport.Y <= 0.5F &&
          viewport.X >= -0.5F && viewport.Y >= -0.5F &&
          viewport.X + viewport.Width >= static_cast<float>(targetExtentWidth) - 0.5F &&
          viewport.Y + viewport.Height >= static_cast<float>(targetExtentHeight) - 0.5F)) {
        return result;
    }
    if (scissorX != 0U || scissorY != 0U ||
        scissorWidth < targetExtentWidth || scissorHeight < targetExtentHeight) {
        return result;
    }
    // Output merger: if color writes are enabled, must overwrite with exact constant RGBA.
    std::array<float, 4> clearColorRgba{};
    const bool clearColor = (merger.ColorMask != 0U);
    if (clearColor) {
        if (merger.BlendEnable || merger.LogicOp != kDekoLogicOpCopy || anyCopyReference) {
            return result;
        }
        constexpr size_t kMinFragBytes =
            Sm3dl::kPicaPackedFragmentCombinerBufferOffset + Sm3dl::kPicaPackedVec4Bytes;
        if (draw.FragmentUniformBytes.size() < kMinFragBytes) {
            return result;
        }
        Renderer3ds::PicaTevProgram unpackedTev{};
        const Renderer3ds::PicaTevProgram* tev = draw.TevProgram;
        if (tev == nullptr) {
            constexpr size_t kTevEnd =
                Sm3dl::kPicaPackedFragmentTevProgramOffset + sizeof(Renderer3ds::PicaTevProgram);
            if (!draw.FragmentUniformBytesCompact && draw.FragmentUniformBytes.size() >= kTevEnd) {
                std::memcpy(&unpackedTev,
                            draw.FragmentUniformBytes.data() + Sm3dl::kPicaPackedFragmentTevProgramOffset,
                            sizeof(unpackedTev));
                tev = &unpackedTev;
            } else {
                return result;
            }
        }
        std::array<std::array<float, 4>, 6> tevConstants{};
        std::array<float, 4> combinerBufferColor{};
        std::memcpy(tevConstants.data(),
                    draw.FragmentUniformBytes.data() + Sm3dl::kPicaPackedFragmentTevConstantsOffset,
                    sizeof(tevConstants));
        std::memcpy(combinerBufferColor.data(),
                    draw.FragmentUniformBytes.data() + Sm3dl::kPicaPackedFragmentCombinerBufferOffset,
                    sizeof(combinerBufferColor));
        const size_t preEvalIndexSize = draw.IndicesAre16Bit ? 2U : 1U;
        const size_t preEvalCount =
            draw.Indexed ? std::min<size_t>(draw.VertexCount, draw.IndexBytes.size() / preEvalIndexSize)
                         : draw.VertexCount;
        const bool hasVerifiedPrimaryColor =
            draw.PreEvaluatedPrimaryColorMask != 0U &&
            preEvalCount >= 3U &&
            draw.PreEvaluatedClipPositions.size() == preEvalCount;
        if (!TryEvaluatePicaTevConstantRgba(
                *tev, tevConstants, combinerBufferColor, merger.ColorMask, clearColorRgba,
                hasVerifiedPrimaryColor ? &draw.PreEvaluatedPrimaryColor : nullptr,
                hasVerifiedPrimaryColor ? draw.PreEvaluatedPrimaryColorMask : 0U)) {
            return result;
        }
    }

    // Geometry: 1 triangle (3 verts) or 2-triangle quad (4 strip/fan or 6 list verts).
    if (draw.Topology != T::TriangleList && draw.Topology != T::TriangleStrip &&
        draw.Topology != T::TriangleFan) {
        return result;
    }
    const size_t indexSize = draw.IndicesAre16Bit ? 2U : 1U;
    const size_t count =
        draw.Indexed ? std::min<size_t>(draw.VertexCount, draw.IndexBytes.size() / indexSize)
                     : draw.VertexCount;
    const bool validCount =
        (draw.Topology == T::TriangleList && (count == 3U || count == 6U)) ||
        ((draw.Topology == T::TriangleStrip || draw.Topology == T::TriangleFan) &&
         (count == 3U || count == 4U));
    if (!validCount) {
        return result;
    }

    struct NdcPoint {
        double X = 0.0;
        double Y = 0.0;
    };
    std::array<NdcPoint, 6> ndcPts{};
    double refPicaNdcZ = 0.0;
    const auto acceptClipPos = [&](size_t item, double cx, double cy, double cz, double cw) noexcept -> bool {
        if (!std::isfinite(cx) || !std::isfinite(cy) || !std::isfinite(cz) || !std::isfinite(cw) ||
            !(cw > 1.0e-6)) {
            return false;
        }
        const double x = cx / cw;
        const double y = cy / cw;
        double z = cz / cw;
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
            return false;
        }
        // Match exact PICA VS depth edge snap (sm3dl_native_pica_shader_gen.cpp:1286-1289).
        if (z > 0.0 && z < 1.0e-6) {
            z = 0.0;
        }
        if (z < -1.0 && z > -1.00001) {
            z = -1.0;
        }
        if (z < -1.0 - 1.0e-6 || z > 0.0 + 1.0e-6) {
            return false;
        }
        if (item == 0U) {
            refPicaNdcZ = z;
        } else if (std::fabs(z - refPicaNdcZ) > 1.0e-5) {
            return false;
        }
        ndcPts[item] = {x, y};
        return true;
    };

    if (draw.PreEvaluatedClipPositions.size() == count) {
        for (size_t item = 0U; item < count; ++item) {
            const auto& clip = draw.PreEvaluatedClipPositions[item];
            if (!acceptClipPos(item, clip[0], clip[1], clip[2], clip[3])) {
                return result;
            }
        }
    } else {
        const auto& hooks = draw.TemporalVertexProgram.Hooks;
        const auto* transform = hooks.TransformProgram();
        if (transform == nullptr) {
            return result;
        }
        if (draw.VertexUniformBytes.size() < Sm3dl::kPicaPackedVertexFloatOffset) {
            return result;
        }
        uint32_t booleanUniforms = 0U;
        std::memcpy(&booleanUniforms,
                    draw.VertexUniformBytes.data() + Sm3dl::kPicaPackedVertexBooleanMaskOffset,
                    sizeof(booleanUniforms));
        if (const auto* skeleton = hooks.SkeletonProgram();
            skeleton != nullptr && skeleton->EnableBooleanUniform < 32U &&
            (booleanUniforms & (1U << skeleton->EnableBooleanUniform)) != 0U) {
            return result;
        }
        const std::span<const uint8_t> floatUniforms =
            draw.VertexUniformBytes.subspan(Sm3dl::kPicaPackedVertexFloatOffset);
        Renderer3ds::ShadowMatrix view;
        Renderer3ds::ShadowMatrix model;
        std::array<Vec4, 4> projection{};
        if (!UniformMatrix(floatUniforms, transform->ViewFirstUniform, view) ||
            !UniformMatrix(floatUniforms, transform->ModelFirstUniform, model) ||
            floatUniforms.size() <
                (size_t{transform->ProjectionFirstUniform} + projection.size()) * sizeof(Vec4)) {
            return result;
        }
        for (size_t row = 0U; row < projection.size(); ++row) {
            std::memcpy(projection[row].data(),
                        floatUniforms.data() + (transform->ProjectionFirstUniform + row) * sizeof(Vec4),
                        sizeof(Vec4));
            if (!std::all_of(projection[row].begin(), projection[row].end(),
                             [](float value) { return std::isfinite(value); })) {
                return result;
            }
        }
        const auto attribute = std::find_if(
            draw.VertexAttributes.begin(), draw.VertexAttributes.end(),
            [&](const auto& item) { return item.Location == transform->PositionInputRegister; });
        if (attribute == draw.VertexAttributes.end() ||
            attribute->ComponentCount < 2U || attribute->ComponentCount > 4U) {
            return result;
        }
        const auto binding = std::find_if(
            draw.VertexBindings.begin(), draw.VertexBindings.end(),
            [&](const auto& item) { return item.Binding == attribute->Binding; });
        if (binding == draw.VertexBindings.end() || binding->PerInstance || binding->ByteStride == 0U) {
            return result;
        }
        const size_t compBytes = (attribute->Format == Renderer3ds::PicaVertexFormat::Float)
                                     ? 4U
                                     : ((attribute->Format == Renderer3ds::PicaVertexFormat::SignedShort) ? 2U : 1U);
        const size_t attrBytes = size_t{attribute->ComponentCount} * compBytes;

        for (size_t item = 0U; item < count; ++item) {
            uint32_t index = static_cast<uint32_t>(item);
            if (draw.Indexed) {
                if (draw.IndicesAre16Bit) {
                    uint16_t v = 0U;
                    std::memcpy(&v, draw.IndexBytes.data() + item * 2U, sizeof(v));
                    index = v;
                } else {
                    index = draw.IndexBytes[item];
                }
            }
            const int64_t vertex = int64_t{index} + draw.BaseVertex;
            const uint64_t offset =
                static_cast<uint64_t>(vertex) * binding->ByteStride + attribute->ByteOffset;
            if (vertex < 0 || offset > binding->Bytes.size() || attrBytes > binding->Bytes.size() - offset) {
                return result;
            }
            Vec4 position{0.0F, 0.0F, 0.0F, 1.0F};
            const uint8_t* ptr = binding->Bytes.data() + offset;
            for (uint8_t c = 0U; c < attribute->ComponentCount; ++c) {
                switch (attribute->Format) {
                    case Renderer3ds::PicaVertexFormat::Float: {
                        float f = 0.0F;
                        std::memcpy(&f, ptr + size_t{c} * 4U, sizeof(f));
                        position[c] = f;
                        break;
                    }
                    case Renderer3ds::PicaVertexFormat::SignedShort: {
                        int16_t s = 0;
                        std::memcpy(&s, ptr + size_t{c} * 2U, sizeof(s));
                        position[c] = static_cast<float>(s);
                        break;
                    }
                    case Renderer3ds::PicaVertexFormat::SignedByte: {
                        int8_t b = 0;
                        std::memcpy(&b, ptr + size_t{c}, sizeof(b));
                        position[c] = static_cast<float>(b);
                        break;
                    }
                    case Renderer3ds::PicaVertexFormat::UnsignedByte: {
                        position[c] = static_cast<float>(ptr[c]);
                        break;
                    }
                }
            }
            if (!std::all_of(position.begin(), position.end(),
                             [](float value) { return std::isfinite(value); })) {
                return result;
            }
            const auto modelPos = Transform(model, position);
            const auto eye = Transform(view, {modelPos[0], modelPos[1], modelPos[2], 1.0F});
            const Vec4 eye4{eye[0], eye[1], eye[2], 1.0F};
            const auto projRow = [&](size_t which) noexcept -> double {
                double sum = 0.0;
                for (size_t col = 0U; col < 4U; ++col) {
                    sum += double{projection[which][col]} * eye4[col];
                }
                return sum;
            };
            if (!acceptClipPos(item, projRow(0U), projRow(1U), projRow(2U), projRow(3U))) {
                return result;
            }
        }
    }

    // Expand primitive into 1 or 2 triangles and reject any culled or degenerate triangle.
    std::array<std::array<NdcPoint, 3>, 2> tris{};
    size_t triCount = 0U;
    if (count == 3U) {
        tris[0] = {ndcPts[0], ndcPts[1], ndcPts[2]};
        triCount = 1U;
    } else if (draw.Topology == T::TriangleList) {
        tris[0] = {ndcPts[0], ndcPts[1], ndcPts[2]};
        tris[1] = {ndcPts[3], ndcPts[4], ndcPts[5]};
        triCount = 2U;
    } else if (draw.Topology == T::TriangleStrip) {
        tris[0] = {ndcPts[0], ndcPts[1], ndcPts[2]};
        tris[1] = {ndcPts[2], ndcPts[1], ndcPts[3]};
        triCount = 2U;
    } else {
        tris[0] = {ndcPts[0], ndcPts[1], ndcPts[2]};
        tris[1] = {ndcPts[0], ndcPts[2], ndcPts[3]};
        triCount = 2U;
    }

    const auto cross2d = [](NdcPoint o, NdcPoint a, NdcPoint b) noexcept -> double {
        return (a.X - o.X) * (b.Y - o.Y) - (a.Y - o.Y) * (b.X - o.X);
    };
    const auto isTriangleKept = [&](const std::array<NdcPoint, 3>& t) noexcept -> bool {
        const double area2 = cross2d(t[0], t[1], t[2]);
        if (std::fabs(area2) <= 1.0e-6) {
            return false;
        }
        if (draw.CullMode == Renderer3ds::NativeCullMode::KeepCounterClockwise) {
            return draw.FramebufferFlipped ? (area2 < 0.0) : (area2 > 0.0);
        }
        if (draw.CullMode == Renderer3ds::NativeCullMode::KeepClockwise) {
            return draw.FramebufferFlipped ? (area2 > 0.0) : (area2 < 0.0);
        }
        return true;
    };
    for (size_t i = 0U; i < triCount; ++i) {
        if (!isTriangleKept(tris[i])) {
            return result;
        }
    }

    static constexpr std::array<NdcPoint, 4> kViewportCorners{{
        {-1.0, -1.0}, {1.0, -1.0}, {1.0, 1.0}, {-1.0, 1.0},
    }};
    const auto convexPolyCoversViewport = [&](const NdcPoint* poly, size_t n) noexcept -> bool {
        // Ensure strict CCW orientation and convexity.
        std::array<NdcPoint, 4> ccw{};
        for (size_t i = 0U; i < n; ++i) {
            ccw[i] = poly[i];
        }
        if (cross2d(ccw[0], ccw[1], ccw[2]) < 0.0) {
            std::reverse(ccw.begin(), ccw.begin() + static_cast<std::ptrdiff_t>(n));
        }
        for (size_t i = 0U; i < n; ++i) {
            const NdcPoint a = ccw[i];
            const NdcPoint b = ccw[(i + 1U) % n];
            const NdcPoint c = ccw[(i + 2U) % n];
            if (!(cross2d(a, b, c) > 1.0e-5)) {
                return false;
            }
        }
        for (const NdcPoint& corner : kViewportCorners) {
            for (size_t i = 0U; i < n; ++i) {
                const NdcPoint a = ccw[i];
                const NdcPoint b = ccw[(i + 1U) % n];
                const double edgeLen = std::hypot(b.X - a.X, b.Y - a.Y);
                if (cross2d(a, b, corner) < -1.0e-3 * std::max(1.0, edgeLen)) {
                    return false;
                }
            }
        }
        return true;
    };

    bool fullCoverage = false;
    if (triCount == 1U) {
        fullCoverage = convexPolyCoversViewport(tris[0].data(), 3U);
    } else {
        const auto ptsMatch = [](NdcPoint a, NdcPoint b) noexcept -> bool {
            return std::fabs(a.X - b.X) <= 1.0e-4 && std::fabs(a.Y - b.Y) <= 1.0e-4;
        };
        // Find shared diagonal edge between the two triangles so their union is
        // guaranteed to be a gap-free convex quad.
        int sharedA0 = -1;
        int sharedC0 = -1;
        int sharedA1 = -1;
        int sharedC1 = -1;
        for (int i0 = 0; i0 < 3 && sharedC0 < 0; ++i0) {
            for (int i1 = 0; i1 < 3; ++i1) {
                if (ptsMatch(tris[0][static_cast<size_t>(i0)], tris[1][static_cast<size_t>(i1)])) {
                    if (sharedA0 < 0) {
                        sharedA0 = i0;
                        sharedA1 = i1;
                    } else if (i0 != sharedA0 && i1 != sharedA1) {
                        sharedC0 = i0;
                        sharedC1 = i1;
                        break;
                    }
                }
            }
        }
        if (sharedA0 >= 0 && sharedC0 >= 0) {
            const int opp0 = 3 - sharedA0 - sharedC0;
            const int opp1 = 3 - sharedA1 - sharedC1;
            const NdcPoint pA = tris[0][static_cast<size_t>(sharedA0)];
            const NdcPoint pB = tris[0][static_cast<size_t>(opp0)];
            const NdcPoint pC = tris[0][static_cast<size_t>(sharedC0)];
            const NdcPoint pD = tris[1][static_cast<size_t>(opp1)];
            const double sideB = cross2d(pA, pC, pB);
            const double sideD = cross2d(pA, pC, pD);
            if (sideB * sideD < -1.0e-8) {
                const std::array<NdcPoint, 4> quad{pA, pB, pC, pD};
                fullCoverage = convexPolyCoversViewport(quad.data(), 4U);
            }
        }
    }
    if (!fullCoverage) {
        return result;
    }

    const float clearDepth =
        std::clamp(static_cast<float>(refPicaNdcZ) * draw.DepthRange + draw.NearPlane, 0.0F, 1.0F);
    if (!std::isfinite(clearDepth)) {
        return result;
    }

    result.Matched = true;
    result.ClearColor = clearColor;
    result.ColorMask = clearColor ? merger.ColorMask : 0U;
    result.ColorRgba = clearColorRgba;
    result.ClearDepth = true;
    result.ClearDepthValue = clearDepth;
    result.ClearStencil = clearStencil;
    result.StencilMask = stencilMask;
    result.StencilValue = stencilValue;
    return result;
}

} // namespace Fast::Deko3d
