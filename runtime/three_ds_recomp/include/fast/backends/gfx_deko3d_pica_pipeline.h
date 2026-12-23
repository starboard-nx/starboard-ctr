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

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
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

[[nodiscard]] constexpr PicaOutputMergerPlan PlanPicaOutputMerger(
    const Renderer3ds::NativeBlendState& blend, Renderer3ds::PicaLogicOperation logicOperation,
    uint8_t colorWriteMask) noexcept {
    using E = Renderer3ds::NativeBlendEquation;
    using F = Renderer3ds::NativeBlendFactor;
    PicaOutputMergerPlan plan;
    const uint8_t mask = static_cast<uint8_t>(colorWriteMask & 0xFU);
    if (mask == 0U) {
        return plan;
    }
    if (blend.Enabled) {
        const bool keepsDestination = blend.EquationRgb == E::Add && blend.EquationAlpha == E::Add &&
                                      blend.SourceRgb == F::Zero && blend.DestRgb == F::One &&
                                      blend.SourceAlpha == F::Zero && blend.DestAlpha == F::One;
        if (keepsDestination) {
            return plan;
        }
        const bool identity = blend.EquationRgb == E::Add && blend.EquationAlpha == E::Add &&
                              blend.SourceRgb == F::One && blend.DestRgb == F::Zero &&
                              blend.SourceAlpha == F::One && blend.DestAlpha == F::Zero;
        plan.ColorMask = mask;
        if (!identity) {
            plan.BlendEnable = true;
            plan.UsesConstantColor = PicaBlendFactorUsesConstant(blend.SourceRgb) ||
                                     PicaBlendFactorUsesConstant(blend.DestRgb) ||
                                     PicaBlendFactorUsesConstant(blend.SourceAlpha) ||
                                     PicaBlendFactorUsesConstant(blend.DestAlpha);
            plan.AlphaZeroKeepsDestination =
                blend.EquationRgb == E::Add && blend.EquationAlpha == E::Add && blend.SourceRgb == F::SourceAlpha &&
                (blend.DestRgb == F::One || blend.DestRgb == F::OneMinusSourceAlpha) &&
                ((mask & 0x8U) == 0U || blend.DestAlpha == F::One || blend.DestAlpha == F::OneMinusSourceAlpha);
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
    const Renderer3ds::NativeBlendState& blend, bool depthOnly) noexcept {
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
    float WideFactor = 1.0F;
};

// GetPicaGlTarget's extent: the native extent times the scale; a top-screen
// target taller by the widescreen factor (> 1 only when enabled and the
// window is wider than 5:3). Small auxiliary offscreen targets (<= 128x128,
// such as dynamic shadow/blur maps) are capped at 2.0x (still 4x native pixels)
// so docked 4.5x does not burn 20.25x fillrate and VRAM on offscreen effects.
[[nodiscard]] inline PicaTargetExtent PlanPicaTargetExtent(uint32_t width, uint32_t height, float scale,
                                                           float widescreenFactor, uint32_t topWidth,
                                                           uint32_t topHeight) noexcept {
    constexpr float kMaxSmallOffscreenScale = 2.0F;
    const float effectiveScale =
        (width <= 128U && height <= 128U && !(width == topWidth && height == topHeight))
            ? std::min(scale, kMaxSmallOffscreenScale)
            : scale;
    PicaTargetExtent extent;
    extent.Scale = effectiveScale;
    extent.Width = ScaledExtent(width, effectiveScale);
    extent.Height = ScaledExtent(height, effectiveScale);
    extent.ScaleY = effectiveScale;
    if (width == topWidth && height == topHeight && widescreenFactor > 1.0F) {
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
    if (format == 2U) {
        return {PicaUnorm((packed >> 11U) & 0x1FU, 0x1FU), PicaUnorm((packed >> 5U) & 0x3FU, 0x3FU),
                PicaUnorm(packed & 0x1FU, 0x1FU), 1.0F};
    }
    if (format == 3U) {
        return {PicaUnorm((packed >> 11U) & 0x1FU, 0x1FU), PicaUnorm((packed >> 6U) & 0x1FU, 0x1FU),
                PicaUnorm((packed >> 1U) & 0x1FU, 0x1FU), static_cast<float>(packed & 1U)};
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
//   2 = exact native dimension match (or exact width covering offset + output)
//   1 = containing target (sub-rectangle transfer inside a larger target)
//   0 = fallback (mismatched dimensions before the matching target exists)
[[nodiscard]] constexpr uint32_t PicaTransferTargetMatchTier(
    uint32_t targetWidth, uint32_t targetHeight, uint32_t inputWidth, uint32_t inputHeight,
    uint32_t inputLineOffset, uint32_t outputHeight) noexcept {
    if (inputLineOffset == 0U) {
        if (targetWidth == inputWidth && targetHeight == inputHeight) {
            return 2U;
        }
        if (targetWidth >= inputWidth && targetHeight >= inputHeight) {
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
                                                       float allocScaleY = 0.0F) noexcept {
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
    const bool subRect = transfer.InputLineOffset != 0U || transfer.InputHeight < sourceNativeHeight;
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
    plan.Linear = scaling != 0U;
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
    plan.AllocWidth = ScaledExtent(plan.OutputWidth, allocScale);
    plan.AllocHeight = std::max<uint32_t>(
        1U, static_cast<uint32_t>(std::lround(static_cast<float>(plan.OutputHeight) * allocScaleY)));
    plan.ContentWidth = std::min(plan.AllocWidth, ScaledExtent(plan.OutputWidth, scale));
    plan.ContentHeight = std::min(plan.AllocHeight, std::max<uint32_t>(1U, scaledY(plan.OutputHeight)));
    plan.SourceWidth = std::min<uint32_t>(ScaledExtent(plan.OutputWidth * horizontalSamples, scale), targetWidth);
    const uint32_t availHeight = targetHeight > plan.SourceY ? targetHeight - plan.SourceY : 0U;
    plan.SourceHeight = std::min<uint32_t>(scaledY(plan.OutputHeight * verticalSamples), availHeight);
    plan.Flip = PicaTransferFlipFromFlags(transfer.Flags);
    plan.Valid = plan.SourceWidth > 0U && plan.SourceHeight > 0U;
    return plan;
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
            out.OffsetU = startTexelU / allocW;
            out.OffsetV = startTexelV / allocH;
            out.ScaleU = (endTexelU - startTexelU) / allocW;
            out.ScaleV = (endTexelV - startTexelV) / allocH;
            out.MinU = (startTexelU + 0.5F) / allocW;
            out.MinV = (startTexelV + 0.5F) / allocH;
            out.MaxU = (endTexelU - 0.5F) / allocW;
            out.MaxV = (endTexelV - 0.5F) / allocH;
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

} // namespace Fast::Deko3d
