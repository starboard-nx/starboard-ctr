#pragma once

// Shared widescreen draw evidence gathering and placement resolution for the
// OpenGL and deko3d PICA backends.

#include "fast/backends/gfx_rendering_api.h"
#include "fast/renderer3ds/pica_draw_coverage.h"
#include "fast/sm3dl/gl_widescreen_menu_policy.h"
#include "fast/sm3dl/pica_uniform_layout.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <optional>

namespace Fast {

struct PicaWidescreenProjectionCache {
    bool* Valid = nullptr;
    std::array<uint8_t, 64>* Bytes = nullptr;
    Sm3dl::GlProjectionScales* Scales = nullptr;
};

struct PicaWidescreenPlacementOptions {
    bool MenusEnabled = false;
    bool AllowSplitCorners = false;
    bool CollectRelocatedBounds = false;
    // Optional precomputed copy-reference flag to avoid rescanning draw.Textures.
    std::optional<bool> AnyCopyReference;
    PicaWidescreenProjectionCache ProjectionCache{};
};

struct PicaWidescreenPlacementResult {
    Sm3dl::GlWidescreenDrawPlacement Placement{};
    Sm3dl::GlWidescreenDrawEvidence Evidence{};
    bool UniformsAvailable = false;
    bool NeedsCoverage = false;
};

// Gathers PICA viewport, projection, copy-reference, and vertex-coverage
// evidence to resolve how a draw maps onto a widened top-screen target.
[[nodiscard]] inline PicaWidescreenPlacementResult ResolvePicaWidescreenPlacement(
    const GfxNativePicaDrawView& draw, float widescreenFactor,
    const PicaWidescreenPlacementOptions& options) {
    PicaWidescreenPlacementResult result;
    if (draw.WidescreenPlacement != 0U) {
        result.Placement = Sm3dl::ExplicitGlWidescreenPlacement(
            draw.WidescreenPlacement, draw.WidescreenCanvasShift);
        return result;
    }

    auto& evidence = result.Evidence;
    evidence.UiDomain =
        draw.CompositionDomain == Renderer3ds::PicaCompositionDomain::Ui;
    evidence.Atmosphere =
        draw.Composition.Layer == Renderer3ds::PicaCompositionLayer::Atmosphere;
    evidence.ViewportSpansPresentedWidth =
        draw.ViewportY <= 0.5F &&
        draw.ViewportY + draw.ViewportHeight >=
            static_cast<float>(draw.FramebufferHeight) - 0.5F;
    evidence.ViewportCoversTarget =
        draw.ViewportX <= 0.0F && draw.ViewportY <= 0.0F &&
        draw.ViewportX + draw.ViewportWidth >=
            static_cast<float>(draw.FramebufferWidth) &&
        draw.ViewportY + draw.ViewportHeight >=
            static_cast<float>(draw.FramebufferHeight);

    const bool uniformsAvailable =
        draw.VertexUniformBytes.size() >=
        Sm3dl::kPicaPackedVertexFloatOffset + 4U * Sm3dl::kPicaPackedVec4Bytes;
    result.UniformsAvailable = uniformsAvailable;

    const bool menus = options.MenusEnabled;
    if (menus && uniformsAvailable) {
        const uint8_t* rawProj =
            draw.VertexUniformBytes.data() + Sm3dl::kPicaPackedVertexFloatOffset;
        Sm3dl::GlProjectionScales projection;
        const auto& cache = options.ProjectionCache;
        const bool hasCache =
            cache.Valid != nullptr && cache.Bytes != nullptr && cache.Scales != nullptr;
        if (hasCache && *cache.Valid &&
            std::memcmp(cache.Bytes->data(), rawProj, 64U) == 0) {
            projection = *cache.Scales;
        } else {
            std::array<float, 16> rows{};
            std::memcpy(rows.data(), rawProj, sizeof(rows));
            projection = Sm3dl::DecodeGlProjection(rows);
            if (hasCache) {
                std::memcpy(cache.Bytes->data(), rawProj, 64U);
                *cache.Scales = projection;
                *cache.Valid = true;
            }
        }
        evidence.Projection = projection.Shape;
        evidence.PixelAnisotropy = Sm3dl::GlNativePixelAnisotropy(
            projection, draw.ViewportWidth, draw.ViewportHeight,
            draw.FramebufferWidth);
    }
    if (menus && !evidence.UiDomain) {
        evidence.SamplesRenderedCopy = options.AnyCopyReference.has_value()
            ? *options.AnyCopyReference
            : std::any_of(draw.Textures.begin(), draw.Textures.end(),
                          [](const auto& texture) { return !texture.CopyReferences.empty(); });
    }
    if (menus) {
        evidence.Untextured = draw.Textures.empty();
        evidence.GuestScissor = draw.ScissorMode != 0U;
    }

    const bool relocatedFill =
        menus && Sm3dl::GlWidescreenRelocatedFillCandidate(evidence);
    const bool needsCoverage =
        uniformsAvailable &&
        ((evidence.UiDomain && evidence.ViewportCoversTarget) ||
         (menus && Sm3dl::GlWidescreenOrthographicPanelCandidate(evidence)) ||
         relocatedFill);
    result.NeedsCoverage = needsCoverage;

    const bool relocatedBounds =
        menus && uniformsAvailable && options.CollectRelocatedBounds &&
        widescreenFactor > 1.0F && !evidence.ViewportSpansPresentedWidth &&
        !evidence.SamplesRenderedCopy;
    uint32_t booleanUniforms = 0U;
    if (needsCoverage || relocatedBounds) {
        std::memcpy(&booleanUniforms,
                    draw.VertexUniformBytes.data() +
                        Sm3dl::kPicaPackedVertexBooleanMaskOffset,
                    sizeof(booleanUniforms));
    }
    if (relocatedBounds) {
        constexpr uint32_t kMaximumElementVertices = 4096U;
        const auto element = Renderer3ds::PicaDrawGeometryNdcBounds(
            draw, booleanUniforms,
            draw.VertexUniformBytes.subspan(Sm3dl::kPicaPackedVertexFloatOffset),
            kMaximumElementVertices);
        if (element.has_value()) {
            evidence.BoundsKnown = true;
            evidence.NdcMin = element->Minimum;
            evidence.NdcMax = element->Maximum;
        }
    }
    if (needsCoverage) {
        const auto bounds = Renderer3ds::PicaDrawGeometryNdcBounds(
            draw, booleanUniforms,
            draw.VertexUniformBytes.subspan(Sm3dl::kPicaPackedVertexFloatOffset));
        // A fill of the relocated menu covers its native viewport, whose edge
        // a widened frustum puts at 1/factor on the presented horizontal.
        const float horizontal = relocatedFill
            ? Sm3dl::GlWidescreenNativeHorizontalExtent(evidence, widescreenFactor)
            : 1.0F;
        evidence.GeometryCoversViewport =
            bounds.has_value() && bounds->Reaches({1.0F, horizontal});
    }

    result.Placement =
        Sm3dl::ResolveGlWidescreenDrawPlacement(evidence, widescreenFactor, menus);
    if (!options.AllowSplitCorners) {
        result.Placement.SplitCorners = false;
    }
    return result;
}

} // namespace Fast
