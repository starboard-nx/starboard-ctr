#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "fast/renderer3ds/pica_composition.h"
#include "fast/renderer3ds/pica_ui_canvas.h"

#ifndef SM3DL_UI_OVERLAY_LAYOUT_SPEC_DEFINED
#define SM3DL_UI_OVERLAY_LAYOUT_SPEC_DEFINED
namespace Sm3dl::Renderer {

enum class UiOverlayAnchor : std::uint8_t {
    Center = 0,     // Centered modal over full upper screen (default)
    DockLeft = 1,   // Lower drawer docked left over full upper screen
    DockRight = 2,  // Lower drawer docked right over full upper screen
    SplitLeft = 3,  // Side-by-side: lower drawer LEFT, upper screen RIGHT
    SplitRight = 4, // Side-by-side: lower drawer RIGHT, upper screen LEFT
};

struct UiOverlayLayoutSpec {
    UiOverlayAnchor Anchor = UiOverlayAnchor::Center;
    float HeightFraction = 0.76F;     // 0 = default (0.76 Center, 0.64 Dock, 0.72 max Split)
    float EdgeMarginFraction = 0.025F;
    float SplitGapFraction = 0.020F;
    float DimAlphaScale = 1.0F;       // <1.0 lets DockLeft/DockRight keep upper screen bright
    bool HideFooterLegend = false;    // True when the card has its own close bar or upper screen shows bottom captions
    float VerticalBias = 0.5F;        // 0.0 = top-aligned, 0.5 = centred (default), 1.0 = bottom-aligned
    float UnDimBottomFraction = 0.0F; // Keep bottom fraction of window undimmed (for upper-screen bottom preview bars)
};

} // namespace Sm3dl::Renderer
#endif

namespace Sm3dl::Renderer {

struct UiPresentationRect {
    float X = 0.0F;
    float Y = 0.0F;
    float Width = 0.0F;
    float Height = 0.0F;

    [[nodiscard]] bool Valid() const noexcept {
        return Width > 0.0F && Height > 0.0F;
    }
};

struct UiSplitPresentation {
    UiPresentationRect LowerRect{}; // Drawer/modal rect in window px
    UiPresentationRect UpperRect{}; // Upper card rect (Valid() iff SplitsUpper)
    bool SplitsUpper = false;
};

struct UiPresentationViewport {
    std::uint32_t X = 0U;
    std::uint32_t Y = 0U;
    std::uint32_t Width = 0U;
    std::uint32_t Height = 0U;

    [[nodiscard]] bool Valid() const noexcept {
        return Width > 0U && Height > 0U;
    }
};

struct UiPresentationPoint {
    float X = 0.0F;
    float Y = 0.0F;
    bool Inside = false;
};

[[nodiscard]] inline UiPresentationRect FitUiPresentation(
    std::uint32_t targetWidth, std::uint32_t targetHeight, float logicalWidth,
    float logicalHeight) noexcept {
    if (targetWidth == 0U || targetHeight == 0U ||
        !(logicalWidth > 0.0F) || !(logicalHeight > 0.0F)) {
        return {};
    }

    float presentWidth = static_cast<float>(targetWidth);
    float presentHeight = presentWidth * logicalHeight / logicalWidth;
    if (presentHeight > static_cast<float>(targetHeight)) {
        presentHeight = static_cast<float>(targetHeight);
        presentWidth = presentHeight * logicalWidth / logicalHeight;
    }
    return {
        (static_cast<float>(targetWidth) - presentWidth) * 0.5F,
        (static_cast<float>(targetHeight) - presentHeight) * 0.5F,
        presentWidth,
        presentHeight,
    };
}

// A second screen shown as picture-in-picture over the main one: a third of
// the target height (or `heightFraction` when positive) at native proportions,
// in the bottom-right (or top-right when topRight is true), with a margin of
// 2% of the height (the 3DS lower screen in dual-screen titles).
[[nodiscard]] inline UiPresentationRect PlaceUiPictureInPicture(
    std::uint32_t targetWidth, std::uint32_t targetHeight, float logicalWidth,
    float logicalHeight, bool topRight = false,
    float heightFraction = 0.0F) noexcept {
    if (targetWidth == 0U || targetHeight == 0U ||
        !(logicalWidth > 0.0F) || !(logicalHeight > 0.0F)) {
        return {};
    }
    const float width = static_cast<float>(targetWidth);
    const float height = static_cast<float>(targetHeight);
    const float margin = height * 0.02F;
    float presentHeight = (std::isfinite(heightFraction) && heightFraction > 0.0F)
                              ? height * std::min(heightFraction, 0.90F)
                              : (height / 3.0F);
    float presentWidth = presentHeight * logicalWidth / logicalHeight;
    if (presentWidth > width - 2.0F * margin) {
        presentWidth = std::max(width - 2.0F * margin, 1.0F);
        presentHeight = presentWidth * logicalHeight / logicalWidth;
    }
    return {
        std::max(width - margin - presentWidth, 0.0F),
        topRight ? margin : std::max(height - margin - presentHeight, 0.0F),
        presentWidth,
        presentHeight,
    };
}

// A second screen shown as a large centered overlay over the main one:
// 76% of the target height at native proportions, centered in the window
// (for interactive lower-screen maps, inventories, and file-select menus).
[[nodiscard]] inline UiPresentationRect PlaceUiCenteredOverlay(
    std::uint32_t targetWidth, std::uint32_t targetHeight, float logicalWidth,
    float logicalHeight) noexcept {
    if (targetWidth == 0U || targetHeight == 0U ||
        !(logicalWidth > 0.0F) || !(logicalHeight > 0.0F)) {
        return {};
    }
    const float width = static_cast<float>(targetWidth);
    const float height = static_cast<float>(targetHeight);
    const float margin = height * 0.04F;
    float presentHeight = height * 0.76F;
    float presentWidth = presentHeight * logicalWidth / logicalHeight;
    if (presentWidth > width - 2.0F * margin) {
        presentWidth = std::max(width - 2.0F * margin, 1.0F);
        presentHeight = presentWidth * logicalHeight / logicalWidth;
    }
    return {
        (width - presentWidth) * 0.5F,
        (height - presentHeight) * 0.5F,
        presentWidth,
        presentHeight,
    };
}

// Places an interactive lower-screen overlay according to `spec`, supporting
// centered modals, edge-docked drawers, and non-occluding equal-height
// side-by-side splits alongside the upper screen.
[[nodiscard]] inline UiSplitPresentation PlaceUiOverlayLayout(
    std::uint32_t targetWidth, std::uint32_t targetHeight,
    float lowerLogicalWidth, float lowerLogicalHeight,
    float upperLogicalWidth, float upperLogicalHeight,
    const UiOverlayLayoutSpec& spec) noexcept {
    if (targetWidth == 0U || targetHeight == 0U ||
        !(lowerLogicalWidth > 0.0F) || !(lowerLogicalHeight > 0.0F)) {
        return {};
    }
    const float width = static_cast<float>(targetWidth);
    const float height = static_cast<float>(targetHeight);
    const float edgeFrac =
        (std::isfinite(spec.EdgeMarginFraction) && spec.EdgeMarginFraction >= 0.0F)
            ? std::clamp(spec.EdgeMarginFraction, 0.0F, 0.25F)
            : 0.025F;
    const float gapFrac =
        (std::isfinite(spec.SplitGapFraction) && spec.SplitGapFraction >= 0.0F)
            ? std::clamp(spec.SplitGapFraction, 0.0F, 0.25F)
            : 0.020F;
    const float edgeMargin = width * edgeFrac;
    const float splitGap = width * gapFrac;
    const auto resolveHeightFrac = [&](float defaultFrac) noexcept {
        if (std::isfinite(spec.HeightFraction) && spec.HeightFraction > 0.0F) {
            return std::clamp(spec.HeightFraction, 0.15F, 0.92F);
        }
        return defaultFrac;
    };

    const auto resolveCardY = [&](float presentHeight, float verticalMargin) noexcept {
        const float bias = std::clamp(
            std::isfinite(spec.VerticalBias) ? spec.VerticalBias : 0.5F,
            0.0F, 1.0F);
        if (std::fabs(bias - 0.5F) <= 1.0e-4F) {
            return (height - presentHeight) * 0.5F;
        }
        const float availY = std::max(0.0F, height - presentHeight - 2.0F * verticalMargin);
        return verticalMargin + availY * bias;
    };

    switch (spec.Anchor) {
    case UiOverlayAnchor::Center: {
        const float margin = height * 0.04F;
        float presentHeight = height * resolveHeightFrac(0.76F);
        float presentWidth = presentHeight * lowerLogicalWidth / lowerLogicalHeight;
        if (presentWidth > width - 2.0F * margin) {
            presentWidth = std::max(width - 2.0F * margin, 1.0F);
            presentHeight = presentWidth * lowerLogicalHeight / lowerLogicalWidth;
        }
        UiSplitPresentation out{};
        out.LowerRect = {
            (width - presentWidth) * 0.5F,
            resolveCardY(presentHeight, height * 0.032F),
            presentWidth,
            presentHeight,
        };
        return out;
    }
    case UiOverlayAnchor::DockLeft:
    case UiOverlayAnchor::DockRight: {
        const float verticalMargin = height * 0.04F;
        float presentHeight = height * resolveHeightFrac(0.64F);
        float presentWidth = presentHeight * lowerLogicalWidth / lowerLogicalHeight;
        const float maxWidth = std::max(width - 2.0F * edgeMargin, 1.0F);
        if (presentWidth > maxWidth) {
            presentWidth = maxWidth;
            presentHeight = presentWidth * lowerLogicalHeight / lowerLogicalWidth;
        }
        const float maxHeight = std::max(height - 2.0F * verticalMargin, 1.0F);
        if (presentHeight > maxHeight) {
            presentHeight = maxHeight;
            presentWidth = presentHeight * lowerLogicalWidth / lowerLogicalHeight;
        }
        const float x = (spec.Anchor == UiOverlayAnchor::DockLeft)
                            ? edgeMargin
                            : std::max(width - edgeMargin - presentWidth, 0.0F);
        UiSplitPresentation out{};
        out.LowerRect = {
            x,
            resolveCardY(presentHeight, verticalMargin),
            presentWidth,
            presentHeight,
        };
        return out;
    }
    case UiOverlayAnchor::SplitLeft:
    case UiOverlayAnchor::SplitRight: {
        const float upW =
            (std::isfinite(upperLogicalWidth) && upperLogicalWidth > 0.0F &&
             std::isfinite(upperLogicalHeight) && upperLogicalHeight > 0.0F)
                ? upperLogicalWidth
                : width;
        const float upH =
            (std::isfinite(upperLogicalWidth) && upperLogicalWidth > 0.0F &&
             std::isfinite(upperLogicalHeight) && upperLogicalHeight > 0.0F)
                ? upperLogicalHeight
                : height;
        const float lowerAspect = lowerLogicalWidth / lowerLogicalHeight;
        const float upperAspect = upW / upH;
        const float availWidth = std::max(width - 2.0F * edgeMargin - splitGap, 2.0F);
        const float maxHeightByWidth = availWidth / (lowerAspect + upperAspect);
        const float cardHeight = std::min(height * resolveHeightFrac(0.72F), maxHeightByWidth);
        const float lowerWidth = cardHeight * lowerAspect;
        const float upperWidth = cardHeight * upperAspect;
        const float totalWidth = lowerWidth + splitGap + upperWidth;
        const float leftStart = std::max((width - totalWidth) * 0.5F, 0.0F);
        const float cardY = (height - cardHeight) * 0.5F;
        UiSplitPresentation out{};
        out.SplitsUpper = true;
        if (spec.Anchor == UiOverlayAnchor::SplitLeft) {
            out.LowerRect = {leftStart, cardY, lowerWidth, cardHeight};
            out.UpperRect = {leftStart + lowerWidth + splitGap, cardY, upperWidth, cardHeight};
        } else {
            out.UpperRect = {leftStart, cardY, upperWidth, cardHeight};
            out.LowerRect = {leftStart + upperWidth + splitGap, cardY, lowerWidth, cardHeight};
        }
        return out;
    }
    }
    return {};
}

[[nodiscard]] inline UiPresentationRect FillUiPresentation(
    std::uint32_t targetWidth, std::uint32_t targetHeight, float logicalWidth,
    float logicalHeight) noexcept {
    if (targetWidth == 0U || targetHeight == 0U ||
        !(logicalWidth > 0.0F) || !(logicalHeight > 0.0F)) {
        return {};
    }

    float presentWidth = static_cast<float>(targetWidth);
    float presentHeight = presentWidth * logicalHeight / logicalWidth;
    if (presentHeight < static_cast<float>(targetHeight)) {
        presentHeight = static_cast<float>(targetHeight);
        presentWidth = presentHeight * logicalWidth / logicalHeight;
    }
    return {
        (static_cast<float>(targetWidth) - presentWidth) * 0.5F,
        (static_cast<float>(targetHeight) - presentHeight) * 0.5F,
        presentWidth,
        presentHeight,
    };
}

[[nodiscard]] inline UiPresentationViewport FitUiPresentationViewport(
    std::uint32_t targetWidth, std::uint32_t targetHeight, float logicalWidth,
    float logicalHeight) noexcept {
    const UiPresentationRect fitted =
        FitUiPresentation(targetWidth, targetHeight, logicalWidth,
                          logicalHeight);
    if (!fitted.Valid()) {
        return {};
    }

    const std::uint32_t width = std::clamp(
        static_cast<std::uint32_t>(std::lround(fitted.Width)), 1U,
        targetWidth);
    const std::uint32_t height = std::clamp(
        static_cast<std::uint32_t>(std::lround(fitted.Height)), 1U,
        targetHeight);
    return {
        (targetWidth - width) / 2U,
        (targetHeight - height) / 2U,
        width,
        height,
    };
}

[[nodiscard]] inline UiPresentationPoint MapUiPresentationPoint(
    std::uint32_t targetWidth, std::uint32_t targetHeight, float logicalWidth,
    float logicalHeight, float targetX, float targetY) noexcept {
    const UiPresentationRect fitted =
        FitUiPresentation(targetWidth, targetHeight, logicalWidth,
                          logicalHeight);
    if (!fitted.Valid() || !std::isfinite(targetX) ||
        !std::isfinite(targetY) || targetX < fitted.X ||
        targetY < fitted.Y || targetX >= fitted.X + fitted.Width ||
        targetY >= fitted.Y + fitted.Height) {
        return {};
    }

    return {
        (targetX - fitted.X) * logicalWidth / fitted.Width,
        (targetY - fitted.Y) * logicalHeight / fitted.Height,
        true,
    };
}

// A window point inside the lower-screen picture-in-picture
// (PlaceUiPictureInPicture), in that screen's logical coordinates. When
// [cropLeft..cropRight, cropTop..cropBottom] is valid, maps touch into that
// sub-rectangle instead of [0..logicalWidth, 0..logicalHeight].
[[nodiscard]] inline UiPresentationPoint MapUiPictureInPicturePoint(
    std::uint32_t targetWidth, std::uint32_t targetHeight, float logicalWidth,
    float logicalHeight, float targetX, float targetY,
    bool topRight = false, float heightFraction = 0.0F,
    float cropLeft = 0.0F, float cropTop = 0.0F,
    float cropRight = 0.0F, float cropBottom = 0.0F) noexcept {
    const bool hasCrop = cropRight > cropLeft && cropBottom > cropTop;
    const float boxWidth = hasCrop ? (cropRight - cropLeft) : logicalWidth;
    const float boxHeight = hasCrop ? (cropBottom - cropTop) : logicalHeight;
    const UiPresentationRect placed =
        PlaceUiPictureInPicture(targetWidth, targetHeight, boxWidth,
                                boxHeight, topRight, heightFraction);
    if (!placed.Valid() || !std::isfinite(targetX) ||
        !std::isfinite(targetY) || targetX < placed.X ||
        targetY < placed.Y || targetX >= placed.X + placed.Width ||
        targetY >= placed.Y + placed.Height) {
        return {};
    }
    return {
        (hasCrop ? cropLeft : 0.0F) + (targetX - placed.X) * boxWidth / placed.Width,
        (hasCrop ? cropTop : 0.0F) + (targetY - placed.Y) * boxHeight / placed.Height,
        true,
    };
}

// A window point inside the lower-screen centered overlay
// (PlaceUiCenteredOverlay), in that screen's logical coordinates.
[[nodiscard]] inline UiPresentationPoint MapUiCenteredOverlayPoint(
    std::uint32_t targetWidth, std::uint32_t targetHeight, float logicalWidth,
    float logicalHeight, float targetX, float targetY) noexcept {
    const UiPresentationRect placed =
        PlaceUiCenteredOverlay(targetWidth, targetHeight, logicalWidth,
                               logicalHeight);
    if (!placed.Valid() || !std::isfinite(targetX) ||
        !std::isfinite(targetY) || targetX < placed.X ||
        targetY < placed.Y || targetX >= placed.X + placed.Width ||
        targetY >= placed.Y + placed.Height) {
        return {};
    }
    return {
        (targetX - placed.X) * logicalWidth / placed.Width,
        (targetY - placed.Y) * logicalHeight / placed.Height,
        true,
    };
}

// A window point inside the lower-screen drawer/modal placed by
// PlaceUiOverlayLayout, in that screen's logical coordinates.
[[nodiscard]] inline UiPresentationPoint MapUiOverlayLayoutPoint(
    std::uint32_t targetWidth, std::uint32_t targetHeight,
    float lowerLogicalWidth, float lowerLogicalHeight,
    float upperLogicalWidth, float upperLogicalHeight,
    float targetX, float targetY,
    const UiOverlayLayoutSpec& spec) noexcept {
    const UiSplitPresentation placed = PlaceUiOverlayLayout(
        targetWidth, targetHeight, lowerLogicalWidth, lowerLogicalHeight,
        upperLogicalWidth, upperLogicalHeight, spec);
    if (!placed.LowerRect.Valid() || !std::isfinite(targetX) ||
        !std::isfinite(targetY) || targetX < placed.LowerRect.X ||
        targetY < placed.LowerRect.Y ||
        targetX >= placed.LowerRect.X + placed.LowerRect.Width ||
        targetY >= placed.LowerRect.Y + placed.LowerRect.Height) {
        return {};
    }
    return {
        (targetX - placed.LowerRect.X) * lowerLogicalWidth / placed.LowerRect.Width,
        (targetY - placed.LowerRect.Y) * lowerLogicalHeight / placed.LowerRect.Height,
        true,
    };
}

// Native framebuffer coordinates include the LCD rotation/sampling convention.
// Fit in that coordinate system, not in host logical screen coordinates.
// Ownership, not an orthographic matrix or shader mode, distinguishes UI.
// Title-side: it applies this title's presentation convention and placement
// policy, so it stays out of the title-neutral renderer boundary.
// `storageSamplingX` (NativeTopScreenStorageSamplingX): host samples per native sample along storage X relative
// to the native target's own sampling. 1 when the host target keeps it (the
// fit in native coordinates is then proportional); 0.5 for a top-screen
// target rendered at the presented density, whose 480 native columns hold 240
// presented lines (render_resolution_policy.h): the fit then preserves the
// presented proportions and the canvas scales X by half of Y.
[[nodiscard]] inline Fast::Renderer3ds::PicaRasterCanvas ResolvePicaRasterCanvas(
    Fast::Renderer3ds::PicaCompositionDomain domain,
    Fast::Renderer3ds::PicaScreenContent screenContent,
    std::uint32_t nativeWidth, std::uint32_t nativeHeight,
    std::uint32_t targetWidth, std::uint32_t targetHeight,
    float storageSamplingX = 1.0F) noexcept {
    if (!nativeWidth || !nativeHeight || !targetWidth || !targetHeight ||
        !(storageSamplingX > 0.0F)) {
        return {};
    }
    const float fittedNativeWidth = static_cast<float>(nativeWidth) * storageSamplingX;
    // Placed UI, and an opaque picture of its own (a movie frame): the whole
    // native screen at its own proportions, centred. Around a picture the
    // renderer shows black bars (`SurroundPicaCanvas`), never what was drawn
    // behind it.
    if (domain == Fast::Renderer3ds::PicaCompositionDomain::Ui ||
        (domain == Fast::Renderer3ds::PicaCompositionDomain::Screen &&
         screenContent == Fast::Renderer3ds::PicaScreenContent::OwnPicture)) {
        const auto fit = FitUiPresentation(
            targetWidth, targetHeight, fittedNativeWidth,
            static_cast<float>(nativeHeight));
        return {fit.X, fit.Y, fit.Width / nativeWidth, fit.Height / nativeHeight};
    }
    if (domain == Fast::Renderer3ds::PicaCompositionDomain::Screen &&
        screenContent == Fast::Renderer3ds::PicaScreenContent::PictureOverlay) {
        // An overlay with its own transparency (a mask, a glow) covers the
        // target without distortion: native proportions kept, the excess
        // centred, so no part of the frame under it is left uncovered.
        const auto cover = FillUiPresentation(
            targetWidth, targetHeight, fittedNativeWidth,
            static_cast<float>(nativeHeight));
        return {cover.X, cover.Y, cover.Width / nativeWidth,
                cover.Height / nativeHeight};
    }
    // The scene, and screen content that shows the rendered frame: a redraw of
    // the copied frame must land on the pixels it copied (the copy holds the
    // scene as this mapping rasterised it), and a wash reaches every pixel.
    return {0, 0, static_cast<float>(targetWidth) / nativeWidth,
            static_cast<float>(targetHeight) / nativeHeight};
}

} // namespace Sm3dl::Renderer
