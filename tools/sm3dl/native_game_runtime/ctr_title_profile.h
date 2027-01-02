#pragma once

// CTR title runtime profile for Super Mario 3D Land.
// Configures title-specific input shortcuts, single-screen layout, GSP frame
// boundary detection, and host service policies.

#include <array>
#include <span>
#include <cstdint>
#include <optional>
#include <string_view>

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

namespace Sm3dlNativeGame {

enum class UpperHudAction : uint8_t {
    Relocate = 0,
    Suppress = 1,
    StretchWide = 2,
};

enum class HudDialogReaction : uint8_t {
    None = 0,
    HideOnTopDialog = 1,
    HideOnBottomDialog = 2,
    HideOnAnyDialog = 3,
    NudgeOnTopDialog = 4,
    NudgeOnBottomDialog = 5,
};

enum class LowerScreenAutoAction : uint8_t {
    None = 0,
    AutoModal = 1,
    AutoCornerCard = 2,
    SuppressOverlay = 3,
    SubtitleStrip = 4,
};

enum class CtrTitleKind : uint8_t {
    Generic,
};

// How the runtime detects game frame boundaries (ctr_frame_boundary.h).
enum class CtrFrameBoundarySource : uint8_t {
    // Framebuffer commit in GSP presented on VBlank.
    GspPresent,
};

// A button that also taps a point of the lower screen for a few guest input
// refreshes: an action the title only offers on its touch screen, made
// reachable from the pad (sm3dl_native_a32_input.h, ApplyCtrTitleTouchShortcut).
struct CtrTitleTouchShortcut {
    // 3DS pad bit(s) that start the tap; 0 = no shortcut.
    uint32_t ButtonMask = 0;
    // Lower-screen position (320x240, origin top-left).
    uint16_t TouchX = 0;
    uint16_t TouchY = 0;
    // Guest input refreshes the touch stays down.
    uint8_t HoldRefreshes = 0;
    // The button itself is not passed to the title while the shortcut is
    // allowed. Off: the title sees the button and the touch.
    bool ConsumeButton = false;
};

struct CtrTitleProfile {
    CtrTitleKind Kind = CtrTitleKind::Generic;
    std::optional<uint64_t> TitleId;
    // Probe file prefix (save data, reports) and the name in the
    // SM3DL_TITLE_PROFILE log line: "generic" for another title, or "sm3dl".
    std::string_view Name = "generic";
    // Hand-written native overrides at fixed guest PCs (unused for SM3DL).
    bool ManualCompiledFunctions = false;
    // Guest overrides table (unused for SM3DL).
    bool GuestOverrides = false;
    // srv:GetServiceHandle on an unknown service returns a logging stub session
    // instead of halting boot.
    bool StubUnknownServices = true;
    // WaitSynchronization1/N honour real timeouts (0 = poll, >0 = deadline).
    bool KernelWaitTimeouts = true;
    // A large read of game data still on the card by a guest thread other
    // than the main one is made by a host worker while only that thread
    // waits (NativeA32CtrHostConfig::AsyncBackgroundFileReads): for a title
    // that streams data on a loader thread during play. Each such read
    // completes at the next refresh at the earliest, so a title that loads
    // behind a loading screen gains nothing from it.
    bool AsyncBackgroundFileReads = false;
    // Fixed probe RTC (ms since CTR epoch "1900"; see
    // NativeA32CtrHostConfig::FixedDateTimeMilliseconds).
    uint64_t ProbeDateTimeMilliseconds = 3530649600000ULL; // 2011-11-18
    // Legacy fixed-PC guest hooks (off for SM3DL; whole-AOT only).
    bool LegacyGuestHooks = false;
    // Legacy top-screen UI profile (off for SM3DL).
    bool TopScreenUi = false;
    // Lower screen as picture-in-picture when single-screen mode is disabled.
    bool BottomScreenPictureInPicture = true;
    // Widen the 5:3 (240x400) upper screen to 16:9 via CtrWidescreenFilter when
    // SingleScreen is false (title keeps its own separate lower screen pass).
    bool WidescreenUpperScreen = false;
    // Widen depth-tested orthographic upper-screen world draws (2.5D sidescrollers)
    // across 16:9 by scaling the presented-X projection row by 1/wideFactor
    // instead of treating them as 2D HUD overlays.
    bool WidenDepthTestedOrthoDraws = false;
    // Allow constant-W pass-through NDC upper-screen shaders (no uniform
    // projection matrix) to be measured as 2D orthographic quads on 240-wide
    // targets (already active automatically on 2x-SSAA >=480-wide targets).
    bool AllowPassthroughUpper2d = false;
    // Stretch non-fullscreen depth-tested orthographic upper-screen draws
    // (such as world skybox or cloud planes without perspective W) edge-to-edge
    // in 16:9 instead of anchoring them to 5:3 screen edges.
    bool StretchDepthTestedOrthoDraws = false;
    // Disable automatic left/right 16:9 edge-anchoring of unmatched upper-screen
    // 2D ortho draws (e.g. for titles that lift gameplay HUD from the lower
    // screen so centered 3-slice upper banners are never split apart).
    bool DisableAutoUpperEdgeAnchor = false;
    // Present the toggled lower screen as a large centered overlay (~76% height)
    // rather than a corner PiP, toggled with Minus (-) and quick-tab triggers.
    bool BottomScreenCenteredOverlay = false;
    // Place the compact corner picture-in-picture in the top-right corner
    // instead of bottom-right (keeps bottom-of-screen dialogue boxes clear).
    bool BottomScreenCornerTopRight = false;
    // Place the FPS, GPU time, and update toast corner pills in the top-left
    // corner instead of bottom-left (keeps bottom-left HUD elements clear).
    bool FpsCounterTopLeft = false;
    // Start with the bottom-screen overlay open (e.g. for File Select), then
    // auto-hide it once the title clears the lower screen entering gameplay.
    bool BottomScreenAutoHideAfterBoot = false;
    // Minimum textured lower-screen draws in a transfer before auto-opening
    // the centered boot overlay (0 opens immediately at boot). Titles with a
    // full-screen 3D title logo above a minimal bottom prompt can set a
    // threshold so the title logo plays unobstructed before File Select opens.
    uint32_t BottomScreenOverlayMinBootDraws = 0U;
    // Frames in a row the lower screen must hold that many draws before the
    // boot menu opens: a menu that builds up over its first frames (a bare
    // panel, then its contents) opens complete instead of flickering.
    uint32_t BottomScreenOverlayBootEnterFrames = 1U;
    // Optional quick-open bottom-screen tab shortcuts (320x240 touch coordinates)
    // triggered by ZL and ZR when BottomScreenCenteredOverlay is enabled.
    struct OverlayTabShortcut {
        uint16_t TouchX = 0U;
        uint16_t TouchY = 0U;
        const char* Label = nullptr;
        // Optional touch coordinate that closes the tab back to the default
        // lower screen when toggled off via ZL, ZR, or Minus.
        uint16_t CloseTouchX = 0U;
        uint16_t CloseTouchY = 0U;
        // When true, a native B button press while this tab is active also
        // dismisses the centered overlay so the game's B-to-close returns
        // straight to full-screen play in one press.
        bool CloseOverlayOnB = false;
        // Presentation layout when this tab is active (Center, Dock*, Split*).
        Sm3dl::Renderer::UiOverlayLayoutSpec Layout{};
        // Optional touch hit-rectangle (320x240) on the base screen that opens this tab.
        uint16_t HitLeft = 0U;
        uint16_t HitTop = 0U;
        uint16_t HitRight = 0U;
        uint16_t HitBottom = 0U;
        // Optional touch hit-rectangle (320x240) while this tab is active that closes it.
        uint16_t CloseHitLeft = 0U;
        uint16_t CloseHitTop = 0U;
        uint16_t CloseHitRight = 0U;
        uint16_t CloseHitBottom = 0U;
        // When true, a centered tab automatically docks to DockLeft as soon as
        // an upper-screen detail panel (ModalPanelTransform) appears, keeping
        // the modal centered when no detail panel is drawn.
        bool DockLeftWhenUpperPanelActive = false;
        [[nodiscard]] constexpr bool Enabled() const noexcept { return TouchX != 0U || TouchY != 0U; }
        [[nodiscard]] constexpr bool HasCloseTouch() const noexcept {
            return CloseTouchX != 0U || CloseTouchY != 0U;
        }
        [[nodiscard]] constexpr bool HasHitRect() const noexcept {
            return HitRight > HitLeft && HitBottom > HitTop;
        }
        [[nodiscard]] constexpr bool HasCloseHitRect() const noexcept {
            return CloseHitRight > CloseHitLeft && CloseHitBottom > CloseHitTop;
        }
        [[nodiscard]] constexpr bool ContainsHit(uint16_t x, uint16_t y) const noexcept {
            return HasHitRect() && x >= HitLeft && x <= HitRight && y >= HitTop && y <= HitBottom;
        }
        [[nodiscard]] constexpr bool ContainsCloseHit(uint16_t x, uint16_t y) const noexcept {
            return HasCloseHitRect() && x >= CloseHitLeft && x <= CloseHitRight &&
                   y >= CloseHitTop && y <= CloseHitBottom;
        }
    };
    OverlayTabShortcut OverlayZlTab{};
    OverlayTabShortcut OverlayZrTab{};
    // Overlay presentation layouts for the base gameplay modal and boot/menu phase.
    Sm3dl::Renderer::UiOverlayLayoutSpec OverlayBaseLayout{};
    Sm3dl::Renderer::UiOverlayLayoutSpec OverlayBootLayout{};
    // When true and BottomScreenCenteredOverlay is active, pressing Start (+)
    // during gameplay passes Start to the title AND opens/closes the centred
    // overlay (for titles whose native Start button opens a lower-screen menu
    // dismissed by B or Start).
    bool OverlayStartOpensModal = false;
    // Optional Switch-style tab pill labels and themed modal chrome for
    // BottomScreenCenteredOverlay.
    const char* OverlayBaseTabLabel = nullptr;
    const char* OverlayStartTabLabel = nullptr;
    bool OverlayStyledModalChrome = false;
    // Draw the frame around a boot or automatic modal in the shadow colour
    // instead of the bright rim: the game's own fade darkens the picture
    // inside it, and a bright frame would be left standing on black.
    bool OverlayModalDarkRim = false;
    // Omit the "R-Stick + A Touch" legend section from the bottom overlay
    // footer pill for titles that rely primarily on controller navigation.
    bool OverlayHideTouchCursorHint = false;
    // Disable the right-stick virtual touch cursor on centred overlays (such as
    // File Select) for titles that navigate menus natively via D-Pad / L-Stick.
    // Physical handheld touchscreen taps still work directly.
    bool OverlayDisableVirtualCursor = false;
    // Compact cropped corner minimap configuration for dual-screen titles
    // when BottomScreenStyle == 1 ("Corner minimap" / "Corner").
    struct CornerMinimapSpec {
        // Sub-rectangle in lower-screen 320x240 pixels; all zeros = full 320x240.
        uint16_t CropLeft = 0U;
        uint16_t CropTop = 0U;
        uint16_t CropRight = 0U;
        uint16_t CropBottom = 0U;
        // 0 = default 1/3 PiP height; positive values override the fraction of window height.
        float HeightFraction = 0.0F;
        bool CornerBottomRight = true;
        bool AutoHideDuringUpperDialog = false;
        // Minimum non-backdrop textured lower draws required to keep the corner
        // minimap visible when AutoHideWhenLowerEmpty is enabled (0 = any content).
        uint32_t MinLowerDraws = 0U;
        bool AutoHideWhenLowerEmpty = false;
        [[nodiscard]] constexpr bool HasCrop() const noexcept {
            return CropRight > CropLeft && CropBottom > CropTop &&
                   CropRight <= 320U && CropBottom <= 240U;
        }
    };
    CornerMinimapSpec CornerMinimap{};
    // Upper-screen HUD widget region relocated toward a 16:9 edge or corner
    // (or suppressed) in CtrWidescreenFilter.
    struct UpperHudRegion {
        // Source bounds in native 400x240 upper-screen pixels (origin top-left).
        float SrcLeft = 0.0F;
        float SrcTop = 0.0F;
        float SrcRight = 0.0F;
        float SrcBottom = 0.0F;
        // Draw size bounds in upper-screen pixels.
        float MaxDrawWidth = 200.0F;
        float MaxDrawHeight = 120.0F;
        float MinDrawWidth = 0.0F;
        float MinDrawHeight = 0.0F;
        // Optional minimum right edge of the draw in upper-screen pixels
        // (0 = any). Lets a corner cluster whose source box overlaps a
        // centred widget's box (rules match first-come) leave that widget's
        // pieces to the later rule.
        float MinRight = 0.0F;
        // Upper-screen anchor (AnchorX, AnchorY) lands on (TargetX, TargetY)
        // at Scale, anchored to WideSide (-1 = left, 0 = centre, +1 = right).
        float AnchorX = 0.0F;
        float AnchorY = 0.0F;
        float TargetX = 0.0F;
        float TargetY = 0.0F;
        float Scale = 1.0F;
        float WideSide = -1.0F;
        bool ClipToSourceRegion = false;
        // Skips depth-tested 3D scene draws where (registers[0x107U] & 0x0001U) != 0U.
        bool DepthlessOnly = true;
        // Skips untextured fades/fills where no texture unit is enabled.
        bool TexturedOnly = true;
        // Suppresses relocation for the rest of an upper pass once a non-fullscreen
        // wide 2D panel has been drawn in that pass.
        bool SuppressDuringWideOverlay = true;
        // Optional texture0 dimension filter (0 = any).
        uint16_t RequiredTextureWidth = 0U;
        uint16_t RequiredTextureHeight = 0U;
        // Relocate toward TargetX/TargetY or drop the matching draw cleanly.
        UpperHudAction Action = UpperHudAction::Relocate;
        // For Suppress: only suppress when lower-screen HUD composition is active
        // (turning HUD overlay off restores the native upper-screen widget).
        bool RequiresLowerHudComposed = false;
        // Only match when at least one lower-screen HUD presence region was
        // observed (prevents matching non-gameplay loading/transition elements).
        bool RequireLowerHudPresent = false;
        // Grace frames after lower-screen HUD presence clears before
        // RequireLowerHudPresent stops matching (avoids 1-frame snap-backs
        // during dialogue/menu transitions).
        uint8_t LowerHudGraceFrames = 0U;
        // Extra margin outside SrcLeft/Top/Right/Bottom permitted when a draw
        // is sliding partly off the 400x240 screen edge (keeps relocated HUD
        // elements anchored throughout slide-in / slide-out animations).
        float OffscreenSlideMargin = 0.0F;
        // Optional threshold in native upper-screen Y (0 = disabled): when a
        // matching relocated draw's top edge exceeds this value (e.g. a
        // bottom-anchored HUD widget starting a downward slide-out or upward
        // slide-in), drop it cleanly instead of relocating it into the scene.
        float SuppressBelowTop = 0.0F;
        // Optional bitmask of UpperDrawProbes (bit i = probe i observed on
        // the current or previous upper pass). RequireUpperProbeMask requires
        // all set bits to be present; ExcludeUpperProbeMask requires none of
        // its set bits to be present.
        uint8_t RequireUpperProbeMask = 0U;
        uint8_t ExcludeUpperProbeMask = 0U;
        // When true, Hide HUD drops matching draws during gameplay.
        bool HideWithHud = true;
        // Automatic reaction while a top or bottom upper-screen dialogue box is active.
        HudDialogReaction DialogReaction = HudDialogReaction::None;
        float DialogNudgeX = 0.0F;
        float DialogNudgeY = 0.0F;
        // When true, use the draw's measured horizontal center (0.5 * (left + right))
        // as the placement anchor X instead of the fixed AnchorX so variable-width
        // upper-screen banners (e.g. area or chapter titles) land identically centered
        // on TargetX regardless of string length.
        bool AnchorToMeasuredCenter = false;
        [[nodiscard]] constexpr bool Valid() const noexcept {
            return SrcRight > SrcLeft && SrcBottom > SrcTop &&
                   (Action != UpperHudAction::Relocate || Scale > 0.0F);
        }
    };
    static constexpr size_t kMaxUpperHudRegions = 16U;
    std::array<UpperHudRegion, kMaxUpperHudRegions> UpperHudRegions{};
    uint8_t UpperHudRegionCount = 0U;
    [[nodiscard]] constexpr bool HasUpperHudRegions() const noexcept {
        return UpperHudRegionCount > 0U;
    }
    constexpr void AddUpperHudRegion(const UpperHudRegion& region) noexcept {
        if (UpperHudRegionCount < kMaxUpperHudRegions && region.Valid()) {
            UpperHudRegions[UpperHudRegionCount++] = region;
        }
    }
    // Lightweight presence probe for upper-screen 2D draws, used to gate
    // UpperHudRegions (RequireUpperProbeMask / ExcludeUpperProbeMask) when
    // multiple widgets share the same screen corner.
    struct UpperDrawProbe {
        float SrcLeft = 0.0F;
        float SrcTop = 0.0F;
        float SrcRight = 0.0F;
        float SrcBottom = 0.0F;
        float MaxDrawWidth = 200.0F;
        float MaxDrawHeight = 120.0F;
        float MinDrawWidth = 0.0F;
        float MinDrawHeight = 0.0F;
        uint16_t RequiredTextureWidth = 0U;
        uint16_t RequiredTextureHeight = 0U;
        bool DepthlessOnly = true;
        bool TexturedOnly = true;
        [[nodiscard]] constexpr bool Valid() const noexcept {
            return SrcRight > SrcLeft && SrcBottom > SrcTop &&
                   MaxDrawWidth > 0.0F && MaxDrawHeight > 0.0F;
        }
    };
    static constexpr size_t kMaxUpperDrawProbes = 8U;
    static_assert(kMaxUpperDrawProbes <= 8U, "UpperDrawProbe bitmasks are 8-bit");
    std::array<UpperDrawProbe, kMaxUpperDrawProbes> UpperDrawProbes{};
    uint8_t UpperDrawProbeCount = 0U;
    [[nodiscard]] constexpr bool HasUpperDrawProbes() const noexcept {
        return UpperDrawProbeCount > 0U;
    }
    constexpr void AddUpperDrawProbe(const UpperDrawProbe& probe) noexcept {
        if (UpperDrawProbeCount < kMaxUpperDrawProbes && probe.Valid()) {
            UpperDrawProbes[UpperDrawProbeCount++] = probe;
        }
    }
    // Optional uniform transform for oversized upper-screen 2D dialogue boxes
    // (and their text glyphs), centered on 16:9 (WideSide = 0.0F).
    struct UpperDialogTransform {
        bool Enabled = false;
        // Region in native 400x240 upper-screen pixels where bottom dialogue
        // boxes and glyphs live.
        float SrcLeft = 0.0F;
        float SrcTop = 140.0F;
        float SrcRight = 400.0F;
        float SrcBottom = 240.0F;
        float AnchorX = 200.0F;
        float AnchorY = 234.0F;
        float TargetX = 200.0F;
        float TargetY = 232.0F;
        float Scale = 1.0F;
        // Optional symmetric top-dialogue transform.
        bool ApplyToTopDialog = false;
        float TopSrcTop = 0.0F;
        float TopSrcBottom = 100.0F;
        float TopAnchorY = 8.0F;
        float TopTargetY = 10.0F;
        // Optional minimum top-dialogue / stage-banner dimensions so compact
        // top area banners match from Frame 1 of their scale-in animation.
        float TopDialogMinWidth = 220.0F;
        float TopDialogMinHeight = 42.0F;
        // Optional narrow right-side choice-pill band above SrcTop (e.g. 4-choice
        // dialogue option 1) so centred item-get effects above SrcTop stay untouched.
        float ChoiceSrcLeft = 0.0F;
        float ChoiceSrcTop = 0.0F;
        float ChoiceSrcRight = 0.0F;
        float ChoiceSrcBottom = 0.0F;
        float ChoiceMaxDrawHeight = 0.0F;
        [[nodiscard]] constexpr bool Valid() const noexcept {
            return Enabled && Scale > 0.0F && Scale != 1.0F &&
                   SrcRight > SrcLeft && SrcBottom > SrcTop;
        }
    };
    UpperDialogTransform DialogTransform{};
    // Optional centred scale (0 or >= 1 = disabled, e.g. 0.78F) for upper-screen
    // confirmation / pause modals drawn over a full-screen dim scrim.
    float UpperDimModalScale = 0.0F;
    // Optional extraction transform that relocates an upper-screen detail or
    // inspection card (which originally sat behind a centered lower-screen
    // modal) cleanly onto the side of the 16:9 frame while matching modal
    // tab(s) are open.
    struct UpperModalPanelTransform {
        bool Enabled = false;
        // Bitmask of ActiveTab values (1 << tab: bit 0 = Base, bit 1 = ZL, bit 2 = ZR).
        uint8_t ActiveTabMask = 0U;
        // Source region in native 400x240 upper-screen pixels containing the card
        // and all of its child draws (frame, shadow, icon, title, body text).
        float SrcLeft = 0.0F;
        float SrcTop = 0.0F;
        float SrcRight = 400.0F;
        float SrcBottom = 240.0F;
        // Minimum draw dimensions proving the card is currently drawn on screen.
        float MinProbeWidth = 180.0F;
        float MinProbeHeight = 70.0F;
        // Source anchor and 16:9 target placement (WideSide = +1 right, -1 left).
        float AnchorX = 200.0F;
        float AnchorY = 120.0F;
        float TargetX = 388.0F;
        float TargetY = 120.0F;
        float Scale = 0.56F;
        float WideSide = 1.0F;
        // Normalized window rect [0..1] kept undimmed while the card is active.
        float CutoutX = 0.0F;
        float CutoutY = 0.0F;
        float CutoutWidth = 0.0F;
        float CutoutHeight = 0.0F;
        // Optional 45-degree corner chamfer fraction of min(width, height) filled
        // by the dim scrim inside the cutout corners for bevelled/octagonal cards.
        float CutoutCornerChamfer = 0.0F;
        // Optional upper-screen region (native 400x240 pixels) suppressed while
        // an ActiveTabMask modal tab is open (and for SuppressExitGracePasses
        // upper passes after closing), e.g. a 3DS dual-screen footer instruction
        // banner pointing down toward the lower LCD.
        float SuppressLeft = 0.0F;
        float SuppressTop = 0.0F;
        float SuppressRight = 0.0F;
        float SuppressBottom = 0.0F;
        uint8_t SuppressExitGracePasses = 0U;
        [[nodiscard]] constexpr bool Valid() const noexcept {
            return Enabled && ActiveTabMask != 0U &&
                   SrcRight > SrcLeft && SrcBottom > SrcTop && Scale > 0.0F;
        }
        [[nodiscard]] constexpr bool HasCutout() const noexcept {
            return CutoutWidth > 0.0F && CutoutHeight > 0.0F;
        }
        [[nodiscard]] constexpr bool HasSuppressRect() const noexcept {
            return SuppressRight > SuppressLeft && SuppressBottom > SuppressTop;
        }
    };
    UpperModalPanelTransform ModalPanelTransform{};
    // When true, CtrWidescreenFilter skips the redundant right-eye upper pass
    // whenever 2+ upper passes per frame are calibrated, even if lower HUD
    // composition is disabled or unconfigured.
    bool FilterSkipsRightEye = false;
    // Physical PICA colour target width (rotated 3DS vertical axis) for the
    // upper screen. Standard titles render 240x400; 2x-SSAA titles render
    // 480x400 inside a 480x400 or 512x400 colour target.
    uint32_t TopScreenTargetWidth = 240U;
    // Lower-screen HUD widget region lifted directly onto the upper screen
    // when the full bottom-screen modal overlay is hidden.
    struct LowerHudRegion {
        // Source bounds in lower-screen pixels (320x240, origin top-left).
        float SrcLeft = 0.0F;
        float SrcTop = 0.0F;
        float SrcRight = 0.0F;
        float SrcBottom = 0.0F;
        // Maximum draw dimensions (lower-screen pixels) eligible for lifting;
        // excludes full-screen backdrops, dim overlays, and wide panels.
        float MaxDrawWidth = 120.0F;
        float MaxDrawHeight = 120.0F;
        // Minimum draw dimensions (lower-screen pixels), 0 = no minimum.
        float MinDrawWidth = 0.0F;
        float MinDrawHeight = 0.0F;
        // Lower-screen anchor (AnchorX, AnchorY) lands on upper-screen
        // (TargetX, TargetY) at Scale, anchored to WideSide (-1 = left,
        // 0 = center, +1 = right edge of 16:9).
        float AnchorX = 0.0F;
        float AnchorY = 0.0F;
        float TargetX = 0.0F;
        float TargetY = 0.0F;
        float Scale = 1.0F;
        float WideSide = 1.0F;
        // Optional scissor clip in lower-screen pixels applied before relocation
        // (0 = no extra clip beyond the draw's own bounds). When ClipRight > ClipLeft
        // and ClipBottom > ClipTop, that tighter sub-rectangle is clipped instead of Src*.
        bool ClipToSourceRegion = false;
        // When true, suppress lifting this region on any frame where the upper
        // screen draws a non-fullscreen 2D UI element overlapping its target
        // rectangle (prevents double-HUD overlap with transient top-screen banners).
        bool YieldToUpperUi = false;
        // Non-zero group id: if any member overlaps upper UI, all members yield atomically.
        uint8_t YieldGroup = 0U;
        // Consecutive overlapping upper passes required beyond the first before
        // YieldToUpperUi hides this region (0 = immediate, 1 = require 2 passes).
        uint8_t YieldDebouncePasses = 0U;
        // Automatic reaction while a top or bottom upper-screen dialogue box is active.
        HudDialogReaction DialogReaction = HudDialogReaction::None;
        float DialogNudgeX = 0.0F;
        float DialogNudgeY = 0.0F;
        // Optional alternate TargetY used whenever no LowerHudRegion belonging to
        // YieldGroup == AlignWhenGroupAbsent matched on the lower screen (e.g.
        // flush top-corner placement before action slots above it are unlocked).
        uint8_t AlignWhenGroupAbsent = 0U;
        float AbsentTargetY = 0.0F;
        // Optional alternate TargetX used whenever none of the LowerHudRegions in
        // AlignXWhenRegionMask matched on the lower screen (e.g. a single slot
        // sitting flush to a corner before a neighbouring slot unlocks).
        uint16_t AlignXWhenRegionMask = 0U;
        float AbsentTargetX = 0.0F;
        // When true (default), matching this region counts toward lower-screen
        // gameplay HUD presence (used for RequireNoLowerHudMatch auto-mode exits
        // and RequireHudPresence / RequireLowerHudPresent gating).
        bool CountsForHudPresence = true;
        // When true, skip matching/lifting this region unless at least one
        // CountsForHudPresence region was observed on the current or previous pass.
        bool RequireHudPresence = false;
        // Optional layout gate (0 = off): skip matching/lifting this region unless
        // every LowerHudRegion bit in RequireMatchedRegionMask matched a textured
        // draw on the current or previous pass. Lets a full-screen backdrop clip
        // lift only while a layout-specific element (e.g. 1P Score digits) is on
        // screen, so sibling layouts sharing the same backdrop size stay clear.
        uint16_t RequireMatchedRegionMask = 0U;
        // Extra margin outside SrcLeft/Top/Right/Bottom permitted when a draw
        // is sliding partly off the 320x240 lower screen edge.
        float OffscreenSlideMargin = 0.0F;
        // Optional texture0 dimension filter (0 = any).
        uint16_t RequiredTextureWidth = 0U;
        uint16_t RequiredTextureHeight = 0U;
        // Optional minimum right edge (lower-screen X, 0 = disabled) to distinguish
        // batched draws that reach into a side column from narrower interior draws.
        float MinRight = 0.0F;
        // Tighter clip sub-rectangle in lower-screen pixels when ClipToSourceRegion is true.
        float ClipLeft = 0.0F;
        float ClipTop = 0.0F;
        float ClipRight = 0.0F;
        float ClipBottom = 0.0F;
        // Optional per-quad vertex slice for non-indexed multi-quad 2D batches
        // (6 vertices per quad): keeps the contiguous run of quads whose measured
        // bounds fit inside [QuadKeepLeft..QuadKeepRight, QuadKeepTop..QuadKeepBottom]
        // and within [QuadKeepMaxWidth x QuadKeepMaxHeight], dropping backdrop/seam
        // quads cleanly before GPU submission.
        bool FilterQuadsByBounds = false;
        float QuadKeepLeft = 0.0F;
        float QuadKeepTop = 0.0F;
        float QuadKeepRight = 320.0F;
        float QuadKeepBottom = 240.0F;
        float QuadKeepMaxWidth = 320.0F;
        float QuadKeepMaxHeight = 240.0F;
        // Optional LowerHudRegion index (0..15, -1 = disabled) whose measured left
        // edge dynamically anchors this region's TargetX (to the left of that
        // region's lifted left edge by FollowRegionGap upper-screen pixels).
        int8_t FollowRegionLeftIndex = -1;
        float FollowRegionGap = 0.0F;
        // When true, use the draw's measured left edge instead of static AnchorX
        // so right-aligned counters stay cleanly left-aligned beside their icon
        // across 1-, 2-, and 3-digit counts.
        bool AnchorToMeasuredLeft = false;
        // Dark outline (lower-screen pixels, before Scale) drawn under lifted
        // glyphs from their own alpha coverage; 0 = none.
        float OutlinePixels = 0.0F;
        // Outline coverage gain (1 = off, 2 = one doubling, 4 = two). Lets
        // semi-transparent glyphs (e.g. a dimmed counter row) cast a full
        // strength outline over bright backgrounds.
        float OutlineGain = 1.0F;
        // Optional alternate TargetX trigger: when non-zero and none of the
        // UpperDrawProbes in this bitmask matched on the current or previous
        // upper pass, EffectiveLowerTargetX returns AbsentTargetX (e.g. flush
        // top-right score when a top-screen timer/counter is absent).
        uint8_t AlignXWhenUpperProbeMask = 0U;
        // When true, this region remains eligible for matching and lifting even
        // while LowerHudSuppressOnLowerDimOverlay observes a full-screen
        // alpha-blended dim overlay on the lower screen.
        bool IgnoreLowerDimOverlay = false;
        // Companion-draw gate (off by default). A slot column whose empty or
        // locked slots draw the same dark backing frame as owned ones, minus
        // the inner glyph: with the gate on, a draw that fits this region
        // counts as a match (and is lifted) only when a companion draw sits
        // inside its bounds grown by CompanionRectPad lower-screen pixels: a
        // textured lower-screen draw whose centre is inside those bounds and
        // whose size differs from the matched draw's by more than 0.5 pixel,
        // smaller in area (CompanionRegionIndex < 0) or matched to
        // LowerHudRegion CompanionRegionIndex (0..15). Companions are taken
        // from draws earlier in the same lower pass and from the whole
        // previous lower pass, so a glyph drawn after its frame still counts
        // (a slot that empties keeps its frame for one more lower pass). A
        // draw that fails the gate is not a match of this region and may
        // still match a later region (put the glyph's own region after this
        // one, or give this region a MinDrawWidth/Height only frames reach).
        bool RequireCompanionDraw = false;
        float CompanionRectPad = 0.0F;
        int8_t CompanionRegionIndex = -1;
        [[nodiscard]] constexpr bool HasClipRect() const noexcept {
            return ClipRight > ClipLeft && ClipBottom > ClipTop;
        }
        [[nodiscard]] constexpr bool Valid() const noexcept {
            return SrcRight > SrcLeft && SrcBottom > SrcTop && Scale > 0.0F;
        }
    };
    static constexpr size_t kMaxLowerHudRegions = 16U;
    std::array<LowerHudRegion, kMaxLowerHudRegions> LowerHudRegions{};
    uint8_t LowerHudRegionCount = 0U;
    // Minimum textured lower-screen draws required on a frame before lifting
    // HUD regions (avoids lifting stray splash/transition draws).
    uint32_t LowerHudMinLowerDraws = 0U;
    // When true, gameplay lower-HUD lifting requires at least one 3D perspective
    // draw on the upper pass so pure-black / 2D transition screens never show
    // stale gameplay HUD overlays (subtitles still compose independently).
    bool LowerHudRequiresUpper3dScene = false;
    // When true (default), full-screen post-3D alpha/capture quads pause lower-HUD
    // composition during fades/transitions. Disable on titles that submit a
    // full-screen depthless post-process or zero-alpha fade quad every 3D frame.
    bool LowerHudSuppressOnFullscreenFade = true;
    // When true, suppress lower-screen HUD lifting whenever the lower pass ends
    // with a full-screen blended dim scrim drawn after HUD elements (used by
    // titles that dim/lock the touchscreen during cutscenes and dialogue).
    bool LowerHudSuppressOnLowerDimOverlay = false;
    // Grace frames to hold steady gameplay lifted lower HUD across brief 1-2
    // frame lower-pass skips (such as quadrant/streaming loads) without a
    // 1-frame uncomposed HUD flicker (0 = disabled).
    uint32_t LowerHudMissingGraceFrames = 0U;
    [[nodiscard]] constexpr bool HasLowerHudRegions() const noexcept {
        return LowerHudRegionCount > 0U;
    }
    constexpr void AddLowerHudRegion(const LowerHudRegion& region) noexcept {
        if (LowerHudRegionCount < kMaxLowerHudRegions && region.Valid()) {
            LowerHudRegions[LowerHudRegionCount++] = region;
        }
    }
    // Reports where the lower screen draws sprites of one kind (told apart
    // by texture size and drawn size), so a native overlay can follow markers
    // the title draws there. A draw that batches several sprites reports each
    // of them. The probe's index is its order of addition.
    struct LowerDrawProbe {
        // Texture 0 size in texels; 0 = any.
        uint16_t TextureWidth = 0U;
        uint16_t TextureHeight = 0U;
        // Drawn size of one sprite in lower-screen pixels (320x240).
        float MinWidth = 0.0F;
        float MaxWidth = 0.0F;
        float MinHeight = 0.0F;
        float MaxHeight = 0.0F;
        [[nodiscard]] constexpr bool Valid() const noexcept {
            return MinWidth >= 0.0F && MinHeight >= 0.0F && MaxWidth >= MinWidth &&
                   MaxHeight >= MinHeight && MaxWidth > 0.0F && MaxHeight > 0.0F;
        }
        [[nodiscard]] constexpr bool AcceptsTexture(uint32_t width, uint32_t height) const noexcept {
            return (TextureWidth == 0U || TextureWidth == width) &&
                   (TextureHeight == 0U || TextureHeight == height);
        }
        [[nodiscard]] constexpr bool AcceptsSize(float width, float height) const noexcept {
            return width >= MinWidth && width <= MaxWidth && height >= MinHeight && height <= MaxHeight;
        }
    };
    static constexpr size_t kMaxLowerDrawProbes = 8U;
    std::array<LowerDrawProbe, kMaxLowerDrawProbes> LowerDrawProbes{};
    uint8_t LowerDrawProbeCount = 0U;
    constexpr void AddLowerDrawProbe(const LowerDrawProbe& probe) noexcept {
        if (LowerDrawProbeCount < kMaxLowerDrawProbes && probe.Valid()) {
            LowerDrawProbes[LowerDrawProbeCount++] = probe;
        }
    }
    // Optional compact transform for oversized lower-screen popup menus
    // (such as touch callout pickers magnified inside a large native map view).
    // When a lower draw matches the container probe, the container and
    // subsequent child draws inside its padded bounds are scaled around
    // bottom-center and clamped inside [ClampLeft..ClampRight, ClampTop..ClampBottom].
    struct LowerPopupTransform {
        bool Enabled = false;
        float ProbeMinWidth = 100.0F;
        float ProbeMaxWidth = 240.0F;
        float ProbeMinHeight = 32.0F;
        float ProbeMaxHeight = 100.0F;
        float ProbeMinLeft = 0.0F;
        float ProbeMaxRight = 320.0F;
        float ProbeMinTop = 0.0F;
        float ProbeMaxBottom = 220.0F;
        uint16_t ProbeTextureWidth = 0U;
        uint16_t ProbeTextureHeight = 0U;
        uint16_t ProbeMinVertexCount = 0U;
        float ChildPadLeft = 8.0F;
        float ChildPadRight = 8.0F;
        float ChildPadTop = 12.0F;
        float ChildPadBottom = 64.0F;
        float Scale = 0.62F;
        // Vertical anchor inside the source box: 0.0 = top-anchored (keeps top
        // pointer hugging the pin above), 1.0 = bottom-anchored (legacy default).
        float AnchorY = 1.0F;
        float OffsetY = 0.0F;
        // Optional LowerDrawProbe index for the marker that spawned this popup.
        // When present on the current lower pass, keeps the marker's horizontal
        // position fixed under scaling and auto-anchors to bottom (popup above
        // marker) or top (popup below marker) so the pointer tail never drifts.
        int8_t AnchorProbeIndex = -1;
        float ClampLeft = 58.0F;
        float ClampTop = 10.0F;
        float ClampRight = 246.0F;
        float ClampBottom = 202.0F;
        bool ActiveOnlyDuringCompose = true;
        [[nodiscard]] constexpr bool Valid() const noexcept {
            return Enabled && Scale > 0.0F && Scale < 1.0F &&
                   ProbeMaxWidth >= ProbeMinWidth && ProbeMaxHeight >= ProbeMinHeight &&
                   ClampRight > ClampLeft && ClampBottom > ClampTop;
        }
    };
    LowerPopupTransform PopupTransform{};
    // One sprite a probe found, in lower-screen pixels (origin top-left).
    struct LowerProbeQuad {
        uint8_t Probe = 0U;
        float Left = 0.0F;
        float Top = 0.0F;
        float Right = 0.0F;
        float Bottom = 0.0F;
    };
    static constexpr size_t kMaxLowerProbeQuads = 32U;
    // A sprite is two triangles: six vertices in draw order.
    static constexpr uint32_t kLowerProbeSpriteVertices = 6U;
    // A quad as one word (probe in the top 4 bits, then four coordinates in
    // eighths of a pixel, +-2048 px), so a frame's quads can be handed from
    // the drawing thread to the host without a lock.
    [[nodiscard]] static constexpr uint64_t PackLowerProbeQuad(const LowerProbeQuad& quad) noexcept {
        const auto field = [](float value) constexpr noexcept -> uint64_t {
            const float scaled = value * 8.0F;
            const float clamped = scaled < -16384.0F ? -16384.0F : (scaled > 16383.0F ? 16383.0F : scaled);
            const auto fixed = static_cast<int32_t>(clamped < 0.0F ? clamped - 0.5F : clamped + 0.5F);
            const int32_t bounded = fixed < -16384 ? -16384 : (fixed > 16383 ? 16383 : fixed);
            return static_cast<uint64_t>(static_cast<uint32_t>(bounded + 16384) & 0x7FFFU);
        };
        return (static_cast<uint64_t>(quad.Probe & 0xFU) << 60U) | (field(quad.Left) << 45U) |
               (field(quad.Top) << 30U) | (field(quad.Right) << 15U) | field(quad.Bottom);
    }
    [[nodiscard]] static constexpr LowerProbeQuad UnpackLowerProbeQuad(uint64_t packed) noexcept {
        const auto field = [packed](uint32_t shift) constexpr noexcept -> float {
            const auto raw = static_cast<int32_t>((packed >> shift) & 0x7FFFU) - 16384;
            return static_cast<float>(raw) / 8.0F;
        };
        LowerProbeQuad quad;
        quad.Probe = static_cast<uint8_t>((packed >> 60U) & 0xFU);
        quad.Left = field(45U);
        quad.Top = field(30U);
        quad.Right = field(15U);
        quad.Bottom = field(0U);
        return quad;
    }
    // The bounds of sprite `sprite` among a draw's points (lower-screen
    // pixels, kLowerProbeSpriteVertices per sprite, in draw order).
    [[nodiscard]] static constexpr LowerProbeQuad LowerProbeSpriteBounds(
        std::span<const std::array<float, 2>> points, size_t sprite) noexcept {
        LowerProbeQuad quad;
        const size_t first = sprite * kLowerProbeSpriteVertices;
        if (first + kLowerProbeSpriteVertices > points.size()) {
            return quad;
        }
        quad.Left = quad.Right = points[first][0];
        quad.Top = quad.Bottom = points[first][1];
        for (size_t i = first + 1U; i < first + kLowerProbeSpriteVertices; ++i) {
            quad.Left = points[i][0] < quad.Left ? points[i][0] : quad.Left;
            quad.Right = points[i][0] > quad.Right ? points[i][0] : quad.Right;
            quad.Top = points[i][1] < quad.Top ? points[i][1] : quad.Top;
            quad.Bottom = points[i][1] > quad.Bottom ? points[i][1] : quad.Bottom;
        }
        return quad;
    }
    // Configuration for LowerScreenAutoAction::SubtitleStrip (full-screen
    // cinema caption extraction from the lower screen onto the upper screen).
    struct LowerSubtitleStripSpec {
        // Source caption band in 320x240 lower-screen pixels (origin top-left).
        float SrcLeft = 0.0F;
        float SrcTop = 0.0F;
        float SrcRight = 320.0F;
        float SrcBottom = 240.0F;
        // Maximum draw dimensions (lower pixels); rejects full-screen backdrops/fades.
        float MaxDrawWidth = 310.0F;
        float MaxDrawHeight = 160.0F;
        // Target placement in the 400x240 upper coordinate frame (centered on 16:9, WideSide = 0.0F).
        float TargetCenterX = 200.0F;
        float TargetBottomY = 230.0F;
        float Scale = 1.0F;
        bool DrawBackdropBar = true;
        // Behind-the-glyphs cinema gradient scrim rendered into the upper color
        // target directly before the first lifted caption draw.
        float BackdropAlpha = 0.88F;
        float BackdropHeightFrac = 0.42F;
        // Restrict the dark cinema scrim to 2D scenes (!Upper3dSceneActive) so
        // 3D title screens with lifted prompts stay scrim-free.
        bool Backdrop2dOnly = true;
        // Skip the dark cinema scrim whenever an upper-screen 2D title logo or
        // dialogue overlay is active (allows 3D-layered story scenes with no
        // upper overlay to draw the scrim while keeping title prompts scrim-free).
        bool BackdropSkipWhenUpperOverlay = false;
        // Optional content anchor Y in lower-screen pixels (0 = use SrcBottom).
        // When AlignBottomToContent is true, aligns the actual measured bottom
        // of the caption draws on the pass to TargetBottomY instead of SrcBottom.
        float AnchorBottomY = 0.0F;
        bool AlignBottomToContent = false;
        // Optional texture 0 dimensions required on lifted subtitle draws (0 = any).
        uint16_t RequiredTextureWidth = 0U;
        uint16_t RequiredTextureHeight = 0U;
        // Dark outline (lower-screen pixels, before Scale) drawn under the
        // lifted caption glyphs from their own coverage; 0 = none. Keeps text
        // readable over any picture without a backdrop.
        float OutlinePixels = 0.0F;
        [[nodiscard]] constexpr bool Valid() const noexcept {
            return SrcRight > SrcLeft && SrcBottom > SrcTop &&
                   MaxDrawWidth > 0.0F && MaxDrawHeight > 0.0F &&
                   Scale > 0.0F;
        }
    };
    // Data-driven lower-screen mode classifier rule evaluated in priority order
    // by CtrWidescreenFilter to auto-open interactive modals, compact corner
    // control cards, subtitle strips, or suppress blank overlays.
    struct LowerScreenAutoModeRule {
        LowerScreenAutoAction Action = LowerScreenAutoAction::None;
        uint32_t MinTexturedDraws = 0U;
        uint32_t MaxTexturedDraws = 0xFFFFFFFFU;
        bool RequireNoLowerHudMatch = true;
        // When true, match only when at least one LowerHudRegion matched on the
        // current lower-screen pass (guards gameplay-only corner cards against
        // non-gameplay modals that share draw counts or probes).
        bool RequireLowerHudMatch = false;
        // When true, block matching while a wide 2D upper-screen overlay or
        // dialogue banner is active (prevents subtitle rules from matching
        // title or save-select transitions).
        bool RequireNoUpperOverlay = false;
        // When true, match only while a wide 2D upper-screen overlay (a title
        // logo) is active: for a prompt that belongs to that screen.
        bool RequireUpperOverlay = false;
        // Optional probe rect (all zeros = skip spatial probe; matches if >=1
        // textured draw fits inside within MaxProbeDrawWidth/Height).
        float ProbeLeft = 0.0F;
        float ProbeTop = 0.0F;
        float ProbeRight = 0.0F;
        float ProbeBottom = 0.0F;
        float MaxProbeDrawWidth = 320.0F;
        float MaxProbeDrawHeight = 240.0F;
        uint16_t RequiredTextureWidth = 0U;
        uint16_t RequiredTextureHeight = 0U;
        // Presentation when Action == AutoModal, AutoCornerCard, or SubtitleStrip:
        Sm3dl::Renderer::UiOverlayLayoutSpec ModalLayout{};
        CornerMinimapSpec CardSpec{};
        LowerSubtitleStripSpec SubtitleSpec{};
        // Optional controller-to-touch bindings active only while this rule is active.
        std::array<CtrTitleTouchShortcut, 2> ModeShortcuts{};
        uint8_t EnterStreak = 4U;
        uint8_t ExitStreak = 5U;
        // SubtitleStrip only: while this rule is active (until its
        // ExitStreak runs out) an AutoModal rule does not take over, so a
        // lower screen that fits the modal for a few frames between two
        // captions does not flash up.
        bool HoldsOffAutoModal = false;
        // AutoCornerCard only: when true, keep composing LowerHudRegions onto
        // the upper screen while this auto-corner card is visible (preserving
        // the lower screen into the scratch target for the cropped card).
        bool CoexistsWithLowerHud = false;
        [[nodiscard]] constexpr bool Valid() const noexcept {
            return Action != LowerScreenAutoAction::None &&
                   (Action != LowerScreenAutoAction::SubtitleStrip || SubtitleSpec.Valid());
        }
        [[nodiscard]] constexpr bool HasProbeRect() const noexcept {
            return ProbeRight > ProbeLeft && ProbeBottom > ProbeTop;
        }
    };
    static constexpr size_t kMaxLowerAutoModeRules = 8U;
    std::array<LowerScreenAutoModeRule, kMaxLowerAutoModeRules> LowerAutoModeRules{};
    uint8_t LowerAutoModeRuleCount = 0U;
    [[nodiscard]] constexpr bool HasLowerAutoModes() const noexcept {
        return LowerAutoModeRuleCount > 0U;
    }
    constexpr void AddLowerAutoModeRule(const LowerScreenAutoModeRule& rule) noexcept {
        if (LowerAutoModeRuleCount < kMaxLowerAutoModeRules && rule.Valid()) {
            LowerAutoModeRules[LowerAutoModeRuleCount++] = rule;
        }
    }
    // Lightweight lower-screen quick-tap prompt classifier (e.g. skip prompts)
    // that renders a clean corner hint pill without uncovering an empty screen.
    struct LowerQuickTapRule {
        float ProbeLeft = 0.0F;
        float ProbeTop = 0.0F;
        float ProbeRight = 0.0F;
        float ProbeBottom = 0.0F;
        float MaxDrawWidth = 160.0F;
        float MaxDrawHeight = 80.0F;
        uint32_t MinTotalDraws = 1U;
        uint32_t MaxTotalDraws = 8U;
        bool RequireNoLowerHudMatch = true;
        // When true, match only when at least one LowerHudRegion matched on the
        // current lower-screen pass (guards gameplay-only corner cards against
        // non-gameplay modals that share draw counts or probes).
        bool RequireLowerHudMatch = false;
        uint32_t TriggerButtonMask = 0U;
        bool ConsumeTriggerButtons = true;
        uint16_t TapX = 0U;
        uint16_t TapY = 0U;
        const char* HintKeyLabel = nullptr;
        const char* HintLabel = nullptr;
        // Optional wake tap when lower screen is empty post-boot (no dialogue, no modal).
        uint32_t WakeButtonMask = 0U;
        uint16_t WakeTapX = 0U;
        uint16_t WakeTapY = 0U;
        uint8_t EnterStreak = 2U;
        uint8_t ExitStreak = 3U;
        [[nodiscard]] constexpr bool HasProbeRect() const noexcept {
            return ProbeRight > ProbeLeft && ProbeBottom > ProbeTop;
        }
        [[nodiscard]] constexpr bool Valid() const noexcept {
            return TriggerButtonMask != 0U && (TapX != 0U || TapY != 0U);
        }
        [[nodiscard]] constexpr bool HasWakeTap() const noexcept {
            return WakeButtonMask != 0U && (WakeTapX != 0U || WakeTapY != 0U);
        }
    };
    static constexpr size_t kMaxLowerQuickTapRules = 4U;
    std::array<LowerQuickTapRule, kMaxLowerQuickTapRules> LowerQuickTapRules{};
    uint8_t LowerQuickTapRuleCount = 0U;
    [[nodiscard]] constexpr bool HasLowerQuickTapRules() const noexcept {
        return LowerQuickTapRuleCount > 0U;
    }
    constexpr void AddLowerQuickTapRule(const LowerQuickTapRule& rule) noexcept {
        if (LowerQuickTapRuleCount < kMaxLowerQuickTapRules && rule.Valid()) {
            LowerQuickTapRules[LowerQuickTapRuleCount++] = rule;
        }
    }
    // Sub-rectangle display transfers run on GPU (SM3DL draws its bottom screen
    // into the lower lines of the upper render target).
    bool SubRectDisplayTransfers = true;
    // Frame boundary source: GSP framebuffer commit presented on VBlank.
    CtrFrameBoundarySource FrameBoundary = CtrFrameBoundarySource::GspPresent;
    // Single-screen presentation (ctr_single_screen.h): the lower screen's
    // elements are drawn over the upper image and a touch on the window goes
    // back to the lower screen through the composer.
    bool SingleScreen = false;
    // Only while the lower screen shows the in-level layout
    // (CtrSingleScreenScene::Course).
    CtrTitleTouchShortcut ReserveItemShortcut{};
    // Only while the lower screen shows the world map
    // (CtrSingleScreenScene::Map): the SM3DL character toggle button.
    CtrTitleTouchShortcut MapCharacterShortcut{};
    // Only on the world map: L and R (and ZL/ZR with ZlZrAsShoulders) tap the
    // world tab left or right of the selected one (ApplyCtrMapWorldShortcut;
    // the tabs are touch-only on the 3DS).
    bool MapWorldTabShortcut = false;
    // The title reads no ZL/ZR (an original-3DS game): the Switch's ZL and
    // ZR also press L and R (config/zlzr_as_lr containing 0 turns it off).
    bool ZlZrAsShoulders = true;
    // The title turns its camera with D-pad left/right and reads no right
    // stick: in a level the right stick also holds D-pad left or right
    // (config/rstick_camera containing 0 turns it off).
    bool RightStickTurnsCamera = false;
    // The title pans its camera with the 4-way/8-way D-pad and reads no right
    // stick: during gameplay the right stick also holds D-pad up/down/left/right
    // (config/rstick_camera containing 0 turns it off).
    bool RightStickPansCamera = false;
    // A foreground thread that runs this many dispatch slices (about 2 ms
    // each on the Switch) while no thread of it or above reaches a wait gives
    // the host its turn: the refresh goes on, the VBlank and the other
    // interrupts are delivered, and a higher-priority thread they wake runs
    // first. On the 3DS the interrupt preempts a foreground spinning thread
    // polling a flag set by interrupt-driven threads after saving.
    // 0: the run goes on until the threads wait (SM3DL, whose timing
    // is tuned to that). config/foreground_spin_slices overrides it.
    uint32_t ForegroundSpinSlices = 64U;
    // The title reads the pad once per game step and makes a long jump only
    // when the crouch was seen a step before the jump: a jump pressed with a
    // fresh crouch is passed up to two refreshes later, in the next step
    // (sm3dl_native_a32_input.h; config/crouch_jump_buffer containing 0
    // turns it off).
    bool CrouchJumpBuffer = false;
};

using UpperDialogTransform = CtrTitleProfile::UpperDialogTransform;
using LowerSubtitleStripSpec = CtrTitleProfile::LowerSubtitleStripSpec;
using LowerScreenAutoModeRule = CtrTitleProfile::LowerScreenAutoModeRule;
using LowerQuickTapRule = CtrTitleProfile::LowerQuickTapRule;

// Super Mario 3D Land (EU, US, JP, KR, TW, CN).
constexpr bool IsSm3dlTitleId(uint64_t titleId) noexcept {
    return titleId == 0x0004000000053F00ULL || titleId == 0x0004000000054000ULL ||
           titleId == 0x0004000000054100ULL || titleId == 0x0004000000089D00ULL ||
           titleId == 0x0004000000089E00ULL || titleId == 0x0004000000089F00ULL;
}

inline CtrTitleProfile Sm3dlTitleProfile(std::optional<uint64_t> titleId = std::nullopt) {
    CtrTitleProfile profile;
    profile.TitleId = titleId;
    profile.Name = "sm3dl";
    profile.SingleScreen = true;
    profile.BottomScreenPictureInPicture = true;
    profile.ReserveItemShortcut = {1U << 6U, 160U, 131U, 3U, false};
    profile.MapCharacterShortcut = {1U << 2U, 292U, 192U, 3U, true};
    profile.MapWorldTabShortcut = true;
    profile.ZlZrAsShoulders = true;
    profile.RightStickTurnsCamera = true;
    profile.RightStickPansCamera = false;
    profile.ForegroundSpinSlices = 0U;
    profile.CrouchJumpBuffer = true;
    return profile;
}

inline CtrTitleProfile GenericTitleProfile(std::optional<uint64_t> titleId = std::nullopt) {
    CtrTitleProfile profile;
    profile.TitleId = titleId;
    profile.Name = "generic";
    profile.SingleScreen = false;
    profile.BottomScreenPictureInPicture = true;
    profile.ReserveItemShortcut = {};
    profile.MapCharacterShortcut = {};
    profile.MapWorldTabShortcut = false;
    profile.RightStickTurnsCamera = false;
    profile.RightStickPansCamera = false;
    profile.ForegroundSpinSlices = 64U;
    profile.CrouchJumpBuffer = false;
    return profile;
}

inline CtrTitleProfile SelectCtrTitleProfile(std::optional<uint64_t> titleId) {
    if (!titleId.has_value() || IsSm3dlTitleId(*titleId)) {
        return Sm3dlTitleProfile(titleId);
    }
    return GenericTitleProfile(titleId);
}

// State machine for BottomScreenCenteredOverlay tab shortcuts (Minus / ZL / ZR / B).
// Kept pure and header-only so host unit tests exercise every transition.
struct CtrCenteredOverlayTabController {
    static constexpr uint8_t kTapHoldRefreshes = 4U;
    static constexpr uint8_t kTabSwitchWaitRefreshes = 42U;
    static constexpr uint8_t kTabCloseHoldRefreshes = 18U;
    static constexpr uint8_t kCloseCooldownRefreshes = 36U;
    static constexpr uint8_t kOpenVisualDelayRefreshes = 10U;

    uint8_t ActiveTab = 0U; // 0 = base lower screen, 1 = ZL tab, 2 = ZR tab, 3 = native Start modal
    uint8_t ClosingFromTab = 0U;
    bool BaseModalExpanded = false;
    bool RestoreVisibleAfterTab = false;
    uint16_t PendingTapX = 0U;
    uint16_t PendingTapY = 0U;
    uint8_t PendingTapRefreshes = 0U;
    uint8_t ChainedWaitRefreshes = 0U;
    uint16_t ChainedTapX = 0U;
    uint16_t ChainedTapY = 0U;
    uint8_t ChainedTapRefreshes = 0U;
    uint8_t CloseCooldownRefreshes = 0U;
    uint8_t OpenVisualDelayRefreshes = 0U;
    bool StickySidePanelDock = false;
    bool TouchWasDown = false;
    int8_t ActiveAutoModeRule = -1;
    bool AutoModalOpenedOverlay = false;
    bool AutoModalRestoreVisible = false;
    bool AutoModalWaitForClear = false;
    uint32_t QuickTapPrevButtons = 0U;
    float QuickTapPillAlpha = 0.0F;
    std::array<bool, 2> ModeShortcutHeld{};
    std::array<uint8_t, 2> ModeShortcutRemaining{};

    constexpr void Reset() noexcept {
        ActiveTab = 0U;
        ClosingFromTab = 0U;
        BaseModalExpanded = false;
        RestoreVisibleAfterTab = false;
        PendingTapRefreshes = 0U;
        ChainedWaitRefreshes = 0U;
        ChainedTapRefreshes = 0U;
        CloseCooldownRefreshes = 0U;
        OpenVisualDelayRefreshes = 0U;
        StickySidePanelDock = false;
        TouchWasDown = false;
        ActiveAutoModeRule = -1;
        AutoModalOpenedOverlay = false;
        AutoModalRestoreVisible = false;
        AutoModalWaitForClear = false;
        QuickTapPrevButtons = 0U;
        QuickTapPillAlpha = 0.0F;
        ModeShortcutHeld = {};
        ModeShortcutRemaining = {};
    }

    // Visual tab index shown by modal chrome and layout resolution: keeps the
    // departing tab briefly while its close animation finishes, then holds on
    // the base tab (0) across the Map gap and brief open slide-in so header and
    // side-panel layout stay synced with the screen.
    [[nodiscard]] constexpr uint8_t DisplayActiveTab() const noexcept {
        if (ChainedWaitRefreshes > 0U && ChainedTapRefreshes > 0U) {
            if (ClosingFromTab != 0U &&
                (PendingTapRefreshes > 0U ||
                 ChainedWaitRefreshes > (kTabSwitchWaitRefreshes - kTabCloseHoldRefreshes))) {
                return ClosingFromTab;
            }
            return 0U;
        }
        if (OpenVisualDelayRefreshes > 0U) {
            return 0U;
        }
        return ActiveTab;
    }

    [[nodiscard]] constexpr bool TabTransitionInProgress() const noexcept {
        return PendingTapRefreshes > 0U || ChainedWaitRefreshes > 0U ||
               ChainedTapRefreshes > 0U || OpenVisualDelayRefreshes > 0U;
    }

    // Syncs ActiveTab when the player directly taps an on-screen tab button or
    // close hit-rect inside an open modal (handheld finger or docked cursor),
    // without queuing a duplicate synthetic tap. Returns true on state change.
    constexpr bool ObserveTouchPress(uint16_t touchX, uint16_t touchY,
                                     const CtrTitleProfile::OverlayTabShortcut& zlTab,
                                     const CtrTitleProfile::OverlayTabShortcut& zrTab,
                                     bool& visible, bool keepBaseVisible,
                                     bool* cursorActive = nullptr) noexcept {
        if (!visible) {
            return false;
        }
        if (ActiveTab == 0U) {
            if (zlTab.Enabled() && zlTab.ContainsHit(touchX, touchY)) {
                if (!BaseModalExpanded) {
                    RestoreVisibleAfterTab = keepBaseVisible && visible;
                }
                ActiveTab = 1U;
                BaseModalExpanded = false;
                PendingTapRefreshes = 0U;
                ChainedWaitRefreshes = 0U;
                ChainedTapRefreshes = 0U;
                return true;
            }
            if (zrTab.Enabled() && zrTab.ContainsHit(touchX, touchY)) {
                if (!BaseModalExpanded) {
                    RestoreVisibleAfterTab = keepBaseVisible && visible;
                }
                ActiveTab = 2U;
                BaseModalExpanded = false;
                PendingTapRefreshes = 0U;
                ChainedWaitRefreshes = 0U;
                ChainedTapRefreshes = 0U;
                return true;
            }
            return false;
        }
        if ((ActiveTab == 1U && zlTab.ContainsCloseHit(touchX, touchY)) ||
            (ActiveTab == 2U && zrTab.ContainsCloseHit(touchX, touchY))) {
            const bool restore = RestoreVisibleAfterTab;
            visible = keepBaseVisible ? restore : false;
            ActiveTab = 0U;
            BaseModalExpanded = false;
            RestoreVisibleAfterTab = false;
            AutoModalWaitForClear = true;
            PendingTapRefreshes = 0U;
            ChainedWaitRefreshes = 0U;
            ChainedTapRefreshes = 0U;
            if (cursorActive != nullptr) {
                *cursorActive = false;
            }
            return true;
        }
        return false;
    }

    [[nodiscard]] constexpr bool IsCenteredModalOpen() const noexcept {
        return ActiveTab != 0U || BaseModalExpanded;
    }

    [[nodiscard]] constexpr bool ClosesOnB(
        const CtrTitleProfile::OverlayTabShortcut& zlTab,
        const CtrTitleProfile::OverlayTabShortcut& zrTab) const noexcept {
        return (ActiveTab == 1U && zlTab.CloseOverlayOnB) ||
               (ActiveTab == 2U && zrTab.CloseOverlayOnB) ||
               (ActiveTab == 3U);
    }

    constexpr void QueueTap(uint16_t x, uint16_t y, uint8_t refreshes = kTapHoldRefreshes) noexcept {
        PendingTapX = x;
        PendingTapY = y;
        PendingTapRefreshes = refreshes;
        ChainedWaitRefreshes = 0U;
        ChainedTapRefreshes = 0U;
        OpenVisualDelayRefreshes = 0U;
        ClosingFromTab = 0U;
    }

    constexpr void QueueOpenTapRespectingCooldown(uint16_t x, uint16_t y) noexcept {
        if (CloseCooldownRefreshes > 0U) {
            PendingTapRefreshes = 0U;
            ChainedWaitRefreshes = CloseCooldownRefreshes;
            ChainedTapX = x;
            ChainedTapY = y;
            ChainedTapRefreshes = kTapHoldRefreshes;
            CloseCooldownRefreshes = 0U;
            OpenVisualDelayRefreshes = kOpenVisualDelayRefreshes;
            ClosingFromTab = 0U;
        } else {
            QueueTap(x, y);
        }
    }

    constexpr void QueueCloseThenOpen(uint8_t fromTab, uint16_t closeX, uint16_t closeY,
                                      uint16_t openX, uint16_t openY) noexcept {
        PendingTapX = closeX;
        PendingTapY = closeY;
        PendingTapRefreshes = kTapHoldRefreshes;
        ChainedWaitRefreshes = kTabSwitchWaitRefreshes;
        ChainedTapX = openX;
        ChainedTapY = openY;
        ChainedTapRefreshes = kTapHoldRefreshes;
        CloseCooldownRefreshes = 0U;
        OpenVisualDelayRefreshes = kOpenVisualDelayRefreshes;
        ClosingFromTab = fromTab;
    }

    constexpr void ApplyRisingEdges(bool backEdge, bool zlEdge, bool zrEdge, bool bEdge,
                                    const CtrTitleProfile::OverlayTabShortcut& zlTab,
                                    const CtrTitleProfile::OverlayTabShortcut& zrTab,
                                    bool& visible, bool& cursorActive, bool& manualToggled,
                                    bool keepBaseVisible = false,
                                    bool startOpensModal = false, bool startEdge = false,
                                    bool closeBaseOnB = false, bool* outConsumeB = nullptr,
                                    bool backOpensBaseModal = false) noexcept {
        if (outConsumeB != nullptr) {
            *outConsumeB = false;
        }
        if (startOpensModal && startEdge) {
            manualToggled = true;
            if (visible && ActiveTab == 3U) {
                visible = keepBaseVisible ? RestoreVisibleAfterTab : false;
                ActiveTab = 0U;
                BaseModalExpanded = false;
                RestoreVisibleAfterTab = false;
                AutoModalWaitForClear = true;
                cursorActive = false;
            } else {
                if (ActiveTab == 0U && !BaseModalExpanded) {
                    RestoreVisibleAfterTab = keepBaseVisible && visible;
                }
                visible = true;
                ActiveTab = 3U;
                BaseModalExpanded = false;
                PendingTapRefreshes = 0U;
                ChainedWaitRefreshes = 0U;
                ChainedTapRefreshes = 0U;
                cursorActive = false;
            }
            return;
        }
        if (backEdge) {
            manualToggled = true;
            if (keepBaseVisible && backOpensBaseModal) {
                if (ActiveTab != 0U) {
                    if (ActiveTab == 1U && zlTab.HasCloseTouch()) {
                        QueueTap(zlTab.CloseTouchX, zlTab.CloseTouchY);
                    } else if (ActiveTab == 2U && zrTab.HasCloseTouch()) {
                        QueueTap(zrTab.CloseTouchX, zrTab.CloseTouchY);
                    } else if (ActiveTab == 3U && zlTab.HasCloseTouch()) {
                        QueueTap(zlTab.CloseTouchX, zlTab.CloseTouchY);
                    } else {
                        ChainedWaitRefreshes = 0U;
                        ChainedTapRefreshes = 0U;
                    }
                    visible = RestoreVisibleAfterTab;
                    ActiveTab = 0U;
                    BaseModalExpanded = false;
                    RestoreVisibleAfterTab = false;
                    AutoModalWaitForClear = true;
                    cursorActive = false;
                } else if (BaseModalExpanded) {
                    visible = RestoreVisibleAfterTab;
                    ActiveTab = 0U;
                    BaseModalExpanded = false;
                    RestoreVisibleAfterTab = false;
                    AutoModalWaitForClear = true;
                    cursorActive = false;
                } else {
                    RestoreVisibleAfterTab = visible;
                    visible = true;
                    ActiveTab = 0U;
                    BaseModalExpanded = true;
                    cursorActive = false;
                }
                return;
            }
            if (visible) {
                const bool closingTab = ActiveTab != 0U;
                if (ActiveTab == 1U && zlTab.HasCloseTouch()) {
                    QueueTap(zlTab.CloseTouchX, zlTab.CloseTouchY);
                } else if (ActiveTab == 2U && zrTab.HasCloseTouch()) {
                    QueueTap(zrTab.CloseTouchX, zrTab.CloseTouchY);
                } else if (ActiveTab == 3U && zlTab.HasCloseTouch()) {
                    QueueTap(zlTab.CloseTouchX, zlTab.CloseTouchY);
                } else {
                    ChainedWaitRefreshes = 0U;
                    ChainedTapRefreshes = 0U;
                }
                visible = (closingTab && keepBaseVisible) ? RestoreVisibleAfterTab : false;
                ActiveTab = 0U;
                BaseModalExpanded = false;
                RestoreVisibleAfterTab = false;
                if (closingTab) {
                    AutoModalWaitForClear = true;
                }
                cursorActive = false;
            } else {
                visible = true;
                ActiveTab = 0U;
                BaseModalExpanded = false;
                RestoreVisibleAfterTab = false;
                cursorActive = false;
            }
            return;
        }
        if (zlTab.Enabled() && zlEdge) {
            manualToggled = true;
            if (visible && (ActiveTab == 1U || ActiveTab == 3U)) {
                if (zlTab.HasCloseTouch()) {
                    QueueTap(zlTab.CloseTouchX, zlTab.CloseTouchY);
                    CloseCooldownRefreshes = kCloseCooldownRefreshes;
                }
                visible = keepBaseVisible ? RestoreVisibleAfterTab : false;
                ActiveTab = 0U;
                BaseModalExpanded = false;
                RestoreVisibleAfterTab = false;
                StickySidePanelDock = false;
                AutoModalWaitForClear = true;
                cursorActive = false;
            } else if (visible && ActiveTab == 2U && zrTab.HasCloseTouch()) {
                ActiveTab = 1U;
                BaseModalExpanded = false;
                QueueCloseThenOpen(2U, zrTab.CloseTouchX, zrTab.CloseTouchY, zlTab.TouchX, zlTab.TouchY);
            } else {
                if (ActiveTab == 0U && !BaseModalExpanded) {
                    RestoreVisibleAfterTab = keepBaseVisible && visible;
                }
                visible = true;
                ActiveTab = 1U;
                BaseModalExpanded = false;
                StickySidePanelDock = false;
                QueueOpenTapRespectingCooldown(zlTab.TouchX, zlTab.TouchY);
            }
            return;
        }
        if (zrTab.Enabled() && zrEdge) {
            manualToggled = true;
            if (visible && ActiveTab == 2U) {
                if (zrTab.HasCloseTouch()) {
                    QueueTap(zrTab.CloseTouchX, zrTab.CloseTouchY);
                    CloseCooldownRefreshes = kCloseCooldownRefreshes;
                }
                visible = keepBaseVisible ? RestoreVisibleAfterTab : false;
                ActiveTab = 0U;
                BaseModalExpanded = false;
                RestoreVisibleAfterTab = false;
                StickySidePanelDock = false;
                AutoModalWaitForClear = true;
                cursorActive = false;
            } else if (visible && (ActiveTab == 1U || ActiveTab == 3U) && zlTab.HasCloseTouch()) {
                const uint8_t prevTab = ActiveTab;
                ActiveTab = 2U;
                BaseModalExpanded = false;
                QueueCloseThenOpen(prevTab, zlTab.CloseTouchX, zlTab.CloseTouchY, zrTab.TouchX, zrTab.TouchY);
            } else {
                if (ActiveTab == 0U && !BaseModalExpanded) {
                    RestoreVisibleAfterTab = keepBaseVisible && visible;
                }
                visible = true;
                ActiveTab = 2U;
                BaseModalExpanded = false;
                StickySidePanelDock = false;
                QueueOpenTapRespectingCooldown(zrTab.TouchX, zrTab.TouchY);
            }
            return;
        }
        if (visible && bEdge && ClosesOnB(zlTab, zrTab)) {
            manualToggled = true;
            visible = keepBaseVisible ? RestoreVisibleAfterTab : false;
            ActiveTab = 0U;
            BaseModalExpanded = false;
            RestoreVisibleAfterTab = false;
            StickySidePanelDock = false;
            AutoModalWaitForClear = true;
            cursorActive = false;
            ChainedWaitRefreshes = 0U;
            ChainedTapRefreshes = 0U;
            OpenVisualDelayRefreshes = 0U;
            ClosingFromTab = 0U;
            CloseCooldownRefreshes = kCloseCooldownRefreshes;
            return;
        }
        if (visible && bEdge && closeBaseOnB && ActiveTab == 0U && (!keepBaseVisible || BaseModalExpanded)) {
            manualToggled = true;
            visible = BaseModalExpanded ? RestoreVisibleAfterTab : false;
            BaseModalExpanded = false;
            RestoreVisibleAfterTab = false;
            cursorActive = false;
            if (outConsumeB != nullptr) {
                *outConsumeB = true;
            }
        }
    }

    constexpr void ApplySyntheticTouch(bool guestRefreshDue, bool& touchPressed, uint16_t& touchX,
                                       uint16_t& touchY) noexcept {
        if (guestRefreshDue && CloseCooldownRefreshes > 0U && PendingTapRefreshes == 0U) {
            --CloseCooldownRefreshes;
        }
        if (PendingTapRefreshes > 0U) {
            if (!touchPressed) {
                touchPressed = true;
                touchX = PendingTapX;
                touchY = PendingTapY;
                if (guestRefreshDue) {
                    --PendingTapRefreshes;
                }
            }
            return;
        }
        if (guestRefreshDue) {
            if (ChainedWaitRefreshes > 0U) {
                --ChainedWaitRefreshes;
            } else if (ChainedTapRefreshes > 0U) {
                PendingTapX = ChainedTapX;
                PendingTapY = ChainedTapY;
                PendingTapRefreshes = ChainedTapRefreshes;
                ChainedTapRefreshes = 0U;
                ClosingFromTab = 0U;
                if (!touchPressed) {
                    touchPressed = true;
                    touchX = PendingTapX;
                    touchY = PendingTapY;
                    --PendingTapRefreshes;
                }
            } else if (OpenVisualDelayRefreshes > 0U) {
                --OpenVisualDelayRefreshes;
            }
        }
    }
};

// Pre-gameplay boot/file-select phase for dual-screen titles using
// BottomScreenCenteredOverlay + BottomScreenAutoHideAfterBoot. Both "overlay"
// and "corner" bottom-screen modes stay hidden during the title logo and
// present File Select centered; once gameplay starts, corner mode transitions
// straight to its persistent corner minimap.
[[nodiscard]] constexpr bool CtrBootOverlayPhaseActive(
    const CtrTitleProfile& profile, bool autoHiddenAfterBoot) noexcept {
    return profile.BottomScreenCenteredOverlay &&
           profile.BottomScreenAutoHideAfterBoot &&
           !autoHiddenAfterBoot;
}

[[nodiscard]] constexpr bool CtrUseCenteredOverlayLayout(
    const CtrTitleProfile& profile, int bottomScreenStyle,
    bool autoHiddenAfterBoot) noexcept {
    return profile.BottomScreenCenteredOverlay &&
           (bottomScreenStyle == 0 ||
            CtrBootOverlayPhaseActive(profile, autoHiddenAfterBoot));
}

// Empty-lower-screen fade hold threshold (in consecutive empty lower frames):
// side-by-side split overlays stay mounted for 20 frames across sub-panel swaps
// so the upper screen never pops fullscreen mid-transition, while floating or
// centered AutoModal popups use the fast 2-frame fade so dismissal never
// lingers as an empty black frame.
[[nodiscard]] constexpr uint32_t CtrOverlayEmptyFadeThreshold(
    Sm3dl::Renderer::UiOverlayAnchor anchor) noexcept {
    return (anchor == Sm3dl::Renderer::UiOverlayAnchor::SplitLeft ||
            anchor == Sm3dl::Renderer::UiOverlayAnchor::SplitRight)
               ? 20U
               : 2U;
}

// Single source of truth resolving the active overlay layout spec across
// scanout, modal chrome, handheld touch, and docked virtual cursor.
[[nodiscard]] constexpr Sm3dl::Renderer::UiOverlayLayoutSpec ResolveActiveOverlayLayout(
    const CtrTitleProfile& profile,
    const CtrCenteredOverlayTabController& tabs,
    bool bootPhase,
    const CtrTitleProfile::LowerScreenAutoModeRule* activeAutoMode = nullptr,
    bool sidePanelDocked = false) noexcept {
    if (bootPhase) {
        return profile.OverlayBootLayout;
    }
    const uint8_t tab = tabs.DisplayActiveTab();
    if (tab == 1U && profile.OverlayZlTab.Enabled()) {
        auto layout = profile.OverlayZlTab.Layout;
        if (profile.OverlayZlTab.DockLeftWhenUpperPanelActive &&
            (sidePanelDocked || tabs.StickySidePanelDock)) {
            layout.Anchor = Sm3dl::Renderer::UiOverlayAnchor::DockLeft;
        }
        return layout;
    }
    if (tab == 2U && profile.OverlayZrTab.Enabled()) {
        auto layout = profile.OverlayZrTab.Layout;
        if (profile.OverlayZrTab.DockLeftWhenUpperPanelActive &&
            (sidePanelDocked || tabs.StickySidePanelDock)) {
            layout.Anchor = Sm3dl::Renderer::UiOverlayAnchor::DockLeft;
        }
        return layout;
    }
    if (activeAutoMode != nullptr &&
        activeAutoMode->Action == LowerScreenAutoAction::AutoModal) {
        return activeAutoMode->ModalLayout;
    }
    return profile.OverlayBaseLayout;
}

} // namespace Sm3dlNativeGame
