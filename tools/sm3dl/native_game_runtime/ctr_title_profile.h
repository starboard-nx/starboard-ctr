#pragma once

// CTR title runtime profile for Super Mario 3D Land.
// Configures title-specific input shortcuts, single-screen layout, GSP frame
// boundary detection, and host service policies.

#include <array>
#include <cstdint>
#include <optional>
#include <string_view>

namespace Sm3dlNativeGame {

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
        [[nodiscard]] constexpr bool Enabled() const noexcept { return TouchX != 0U || TouchY != 0U; }
        [[nodiscard]] constexpr bool HasCloseTouch() const noexcept {
            return CloseTouchX != 0U || CloseTouchY != 0U;
        }
    };
    OverlayTabShortcut OverlayZlTab{};
    OverlayTabShortcut OverlayZrTab{};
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
        [[nodiscard]] constexpr bool HasCrop() const noexcept {
            return CropRight > CropLeft && CropBottom > CropTop &&
                   CropRight <= 320U && CropBottom <= 240U;
        }
    };
    CornerMinimapSpec CornerMinimap{};
    // Upper-screen HUD widget region relocated toward a 16:9 edge or corner
    // when HUD overlay relocation is enabled in CtrWidescreenFilter.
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
        [[nodiscard]] constexpr bool Valid() const noexcept {
            return SrcRight > SrcLeft && SrcBottom > SrcTop && Scale > 0.0F;
        }
    };
    static constexpr size_t kMaxUpperHudRegions = 8U;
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
    // When true, CtrWidescreenFilter skips the redundant right-eye upper pass
    // whenever 2+ upper passes per frame are calibrated, even if lower HUD
    // composition is disabled or unconfigured.
    bool FilterSkipsRightEye = false;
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
        // (0 = no extra clip beyond the draw's own bounds).
        bool ClipToSourceRegion = false;
        // When true, suppress lifting this region on any frame where the upper
        // screen draws a non-fullscreen 2D UI element overlapping its target
        // rectangle (prevents double-HUD overlap with transient top-screen banners).
        bool YieldToUpperUi = false;
        [[nodiscard]] constexpr bool Valid() const noexcept {
            return SrcRight > SrcLeft && SrcBottom > SrcTop && Scale > 0.0F;
        }
    };
    static constexpr size_t kMaxLowerHudRegions = 8U;
    std::array<LowerHudRegion, kMaxLowerHudRegions> LowerHudRegions{};
    uint8_t LowerHudRegionCount = 0U;
    // Minimum textured lower-screen draws required on a frame before lifting
    // HUD regions (avoids lifting stray splash/transition draws).
    uint32_t LowerHudMinLowerDraws = 0U;
    [[nodiscard]] constexpr bool HasLowerHudRegions() const noexcept {
        return LowerHudRegionCount > 0U;
    }
    constexpr void AddLowerHudRegion(const LowerHudRegion& region) noexcept {
        if (LowerHudRegionCount < kMaxLowerHudRegions && region.Valid()) {
            LowerHudRegions[LowerHudRegionCount++] = region;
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
    // A foreground thread that runs this many dispatch slices (about 2 ms
    // each on the Switch) while no thread of it or above reaches a wait gives
    // the host its turn: the refresh goes on, the VBlank and the other
    // interrupts are delivered, and a higher-priority thread they wake runs
    // first. On the 3DS the interrupt preempts a foreground spinning thread
    // polling a flag set by interrupt-driven threads after saving.
    // 0: the run goes on until the threads wait (SM3DL, whose timing
    // is tuned to that). config/foreground_spin_slices overrides it.
    uint32_t ForegroundSpinSlices = 8U;
    // The title reads the pad once per game step and makes a long jump only
    // when the crouch was seen a step before the jump: a jump pressed with a
    // fresh crouch is passed up to two refreshes later, in the next step
    // (sm3dl_native_a32_input.h; config/crouch_jump_buffer containing 0
    // turns it off).
    bool CrouchJumpBuffer = false;
};

// Super Mario 3D Land (EU, US, JP).
constexpr bool IsSm3dlTitleId(uint64_t titleId) noexcept {
    return titleId == 0x0004000000053F00ULL || titleId == 0x0004000000054000ULL ||
           titleId == 0x0004000000054100ULL;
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
    profile.ForegroundSpinSlices = 8U;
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
    static constexpr uint8_t kTabSwitchWaitRefreshes = 45U;

    uint8_t ActiveTab = 0U; // 0 = base lower screen, 1 = ZL tab, 2 = ZR tab, 3 = native Start modal
    bool BaseModalExpanded = false;
    bool RestoreVisibleAfterTab = false;
    uint16_t PendingTapX = 0U;
    uint16_t PendingTapY = 0U;
    uint8_t PendingTapRefreshes = 0U;
    uint8_t ChainedWaitRefreshes = 0U;
    uint16_t ChainedTapX = 0U;
    uint16_t ChainedTapY = 0U;
    uint8_t ChainedTapRefreshes = 0U;

    constexpr void Reset() noexcept {
        ActiveTab = 0U;
        BaseModalExpanded = false;
        RestoreVisibleAfterTab = false;
        PendingTapRefreshes = 0U;
        ChainedWaitRefreshes = 0U;
        ChainedTapRefreshes = 0U;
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
    }

    constexpr void QueueCloseThenOpen(uint16_t closeX, uint16_t closeY, uint16_t openX, uint16_t openY) noexcept {
        PendingTapX = closeX;
        PendingTapY = closeY;
        PendingTapRefreshes = kTapHoldRefreshes;
        ChainedWaitRefreshes = kTabSwitchWaitRefreshes;
        ChainedTapX = openX;
        ChainedTapY = openY;
        ChainedTapRefreshes = kTapHoldRefreshes;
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
                    cursorActive = false;
                } else if (BaseModalExpanded) {
                    visible = RestoreVisibleAfterTab;
                    ActiveTab = 0U;
                    BaseModalExpanded = false;
                    RestoreVisibleAfterTab = false;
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
                }
                visible = keepBaseVisible ? RestoreVisibleAfterTab : false;
                ActiveTab = 0U;
                BaseModalExpanded = false;
                RestoreVisibleAfterTab = false;
                cursorActive = false;
            } else if (visible && ActiveTab == 2U && zrTab.HasCloseTouch()) {
                ActiveTab = 1U;
                BaseModalExpanded = false;
                QueueCloseThenOpen(zrTab.CloseTouchX, zrTab.CloseTouchY, zlTab.TouchX, zlTab.TouchY);
            } else {
                if (ActiveTab == 0U && !BaseModalExpanded) {
                    RestoreVisibleAfterTab = keepBaseVisible && visible;
                }
                visible = true;
                ActiveTab = 1U;
                BaseModalExpanded = false;
                QueueTap(zlTab.TouchX, zlTab.TouchY);
            }
            return;
        }
        if (zrTab.Enabled() && zrEdge) {
            manualToggled = true;
            if (visible && ActiveTab == 2U) {
                if (zrTab.HasCloseTouch()) {
                    QueueTap(zrTab.CloseTouchX, zrTab.CloseTouchY);
                }
                visible = keepBaseVisible ? RestoreVisibleAfterTab : false;
                ActiveTab = 0U;
                BaseModalExpanded = false;
                RestoreVisibleAfterTab = false;
                cursorActive = false;
            } else if (visible && (ActiveTab == 1U || ActiveTab == 3U) && zlTab.HasCloseTouch()) {
                ActiveTab = 2U;
                BaseModalExpanded = false;
                QueueCloseThenOpen(zlTab.CloseTouchX, zlTab.CloseTouchY, zrTab.TouchX, zrTab.TouchY);
            } else {
                if (ActiveTab == 0U && !BaseModalExpanded) {
                    RestoreVisibleAfterTab = keepBaseVisible && visible;
                }
                visible = true;
                ActiveTab = 2U;
                BaseModalExpanded = false;
                QueueTap(zrTab.TouchX, zrTab.TouchY);
            }
            return;
        }
        if (visible && bEdge && ClosesOnB(zlTab, zrTab)) {
            manualToggled = true;
            visible = keepBaseVisible ? RestoreVisibleAfterTab : false;
            ActiveTab = 0U;
            BaseModalExpanded = false;
            RestoreVisibleAfterTab = false;
            cursorActive = false;
            ChainedWaitRefreshes = 0U;
            ChainedTapRefreshes = 0U;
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
                if (!touchPressed) {
                    touchPressed = true;
                    touchX = PendingTapX;
                    touchY = PendingTapY;
                    --PendingTapRefreshes;
                }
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

} // namespace Sm3dlNativeGame
