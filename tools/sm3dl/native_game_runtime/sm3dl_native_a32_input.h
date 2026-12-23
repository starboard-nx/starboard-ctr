#pragma once

#include "ctr_title_profile.h"
#include "sm3dl_native_control_config.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <utility>
#include <vector>

namespace Sm3dlNativeGame {

inline constexpr uint16_t NativeA32TouchWidth =
    ThreeDsRecomp::Input::kTouchWidth;
inline constexpr uint16_t NativeA32TouchHeight =
    ThreeDsRecomp::Input::kTouchHeight;
inline constexpr uint16_t NativeA32TopScreenWidth = 400U;
inline constexpr uint16_t NativeA32TopScreenHeight = 240U;

using NativeA32HidButton = ThreeDsRecomp::Input::Button;

constexpr uint32_t NativeA32HidButtonMask(NativeA32HidButton button) {
    return ThreeDsRecomp::Input::ButtonMask(button);
}

using NativeA32HidState = ThreeDsRecomp::Input::HidState;
using NativeFreeCameraInputKind = ThreeDsRecomp::Input::AxisInputKind;
using NativeFreeCameraInputSample = ThreeDsRecomp::Input::AxisInputSample;
using NativeFreeCameraInputAccumulator =
    ThreeDsRecomp::Input::AxisInputAccumulator;

struct NativeA32InputFrame : ThreeDsRecomp::Input::InputFrame {
    bool Exit = false;
    bool Scripted = false;
    int32_t ScriptSegmentIndex = -1;
};

bool ResolveNativeGameplayMouseOwnership(
    bool nativeFrontendTouchEnabled, bool hostGuiVisible,
    bool mouseEnabled, bool sourceUsesMouse) noexcept;

// Host polling may observe a complete press between guest refreshes. Preserve
// that rising edge without replacing the physical held level with a pulse.
struct NativeA32PolledButtonLatch {
    bool PhysicalHeld = false;
    bool PendingPressed = false;
    uint64_t ObservedPresses = 0;
    uint64_t RecoveredShortPresses = 0;
};

void ObserveNativeA32PolledButton(
    bool physicalHeld, NativeA32PolledButtonLatch& state) noexcept;

bool ResolveNativeA32PolledButton(
    bool physicalHeld, NativeA32PolledButtonLatch& state) noexcept;

// Platform-independent sample assembled by the SDL/window adapter. Digital
// actions are resolved from the active binding profile before reaching this
// boundary; analog and motion values retain their physical units.
struct NativeControlHostInputState
    : ThreeDsRecomp::Input::PhysicalInputState {
    std::array<bool, kNativeControlActionCount> Actions{};
};

// Optional application/profile adjustment applied only to right-stick-derived
// native aiming. Free-camera routing retains its own TopScreen speed,
// inversion and dead-zone contract.
struct NativeAimProfileTransform {
  float RightStickScale = 1.0F;
  float RightStickSmoothingCoefficient = 1.0F;
  bool RightStickInvertX = false;
  bool RightStickInvertY = false;
};

using NativeRightStickProfileState =
    ThreeDsRecomp::Input::CStickFilterState;

NativeA32InputFrame MapNativeControlInput(
    const NativeControlConfig& config,
    const NativeControlHostInputState& host,
    const NativeAimProfileTransform& aimTransform = {},
    NativeRightStickProfileState* rightStickState = nullptr,
    bool advanceRightStickState = true,
    ThreeDsRecomp::Input::VirtualMotionState* virtualMotion = nullptr) noexcept;

// Applies independent right-stick / first-person aim axis inversion without
// disturbing physical gyroscope/accelerometer axes (InvertGyroX/Y) or a
// southpaw right-stick movement axis.
void ApplyNativeRightStickAimInvert(
    const NativeControlConfig& config,
    bool invertAimX,
    bool invertAimY,
    NativeControlHostInputState& host,
    NativeAimProfileTransform& aimTransform) noexcept;

// Applies Invert Aim X/Y to the mapped 3DS Circle Pad ONLY while a first-person
// scope/aim overlay (Binoculars or Cannon) is active, leaving regular character
// movement untouched.
void ApplyNativeScopeCirclePadAimInvert(
    bool scopeAimActive,
    bool invertAimX,
    bool invertAimY,
    NativeA32InputFrame& frame) noexcept;

using NativeA32TouchMapping = ThreeDsRecomp::Input::TouchMapping;

enum class NativeA32TouchPresentation : uint8_t {
    NativeLowerScreen320x240,
    TopScreen400x240,
    // The 320x240 lower screen as a picture-in-picture in the window's
    // bottom-right corner (PlaceUiPictureInPicture).
    LowerScreenPictureInPicture,
    // The 320x240 lower screen as a picture-in-picture in the window's
    // top-right corner (PlaceUiPictureInPicture with topRight = true).
    LowerScreenPictureInPictureTopRight,
    // The 320x240 lower screen as a large centered overlay
    // (PlaceUiCenteredOverlay; Map / Items / Gear / File Select).
    LowerScreenCenteredOverlay,
};

enum class NativeA32TopScreenPage : uint8_t {
    None,
    Gear,
    Map,
    Items,
};

// Native lower-screen tab centers retained by the TopScreen mod. Desktop
// shortcuts synthesize these touch positions instead of adding a new menu
// control path.
NativeA32TouchMapping MapTopScreenPageShortcutToNativeTouch(
    NativeA32TopScreenPage page) noexcept;

// SM3DL convenience bindings are adapters, not additional gameplay inputs.
// The regular actions resolve to DigitalControl; Gear/Map/Items synthesize
// the title's native lower-screen touch targets.
[[nodiscard]] bool MapNativeControlActionToThreeDsControl(
    NativeControlAction action,
    ThreeDsRecomp::Input::DigitalControl* control) noexcept;
[[nodiscard]] NativeA32TopScreenPage ResolveNativeControlPageShortcut(
    const NativeControlHostInputState& host) noexcept;
void ApplyNativeControlShortcutTouch(
    const NativeControlHostInputState& host,
    NativeA32InputFrame& frame) noexcept;

// The native pause-open gesture spans multiple guest refreshes. Keep START
// suppressed until that physical gesture is released so it cannot also close
// the page it just opened.
struct TopScreenStartRoutingState {
    bool StartHeld = false;
    // One consuming sample's START edge, transferred to the pause transaction.
    bool OpenRequested = false;
    bool OpenGestureHeld = false;
    bool CloseGestureHeld = false;
    // TopScreen 2.1.1 005D52C4..537C records the page that owns the pause UI
    // (Items 0xC, Gear 0x10, Map 0x14 in 005E21C8, initial 0xC) on every
    // update, and the START open at 005D5B0C..5B24 reopens that page.
    NativeA32TopScreenPage LastPage = NativeA32TopScreenPage::Items;
};

// Source form of the 005E21C8 page memory: Items, then Gear, then Map, as in
// 005D52C4..537C. Other states (System Menu, no page) keep the last value.
void ObserveTopScreenStartRoutingPage(bool itemsActive, bool gearActive,
                                      bool mapActive,
                                      TopScreenStartRoutingState& state) noexcept;

void MarkTopScreenStartOpenGestureConsumed(
    TopScreenStartRoutingState& state) noexcept;

void MarkTopScreenStartCloseGestureConsumed(
    TopScreenStartRoutingState& state) noexcept;

// Guest refreshes release the consumed-gesture latch only when one of them
// observes the physical release. During guest stalls several host polls can
// pass without a consuming refresh, so a release-plus-repress landing in that
// window would be swallowed by the stale latch. Releasing the latch at host
// poll rate keeps the suppression window tied to the physical gesture.
void ReleaseTopScreenStartRoutingLatch(
    bool physicalStartHeld, TopScreenStartRoutingState& state) noexcept;

// TopScreen keeps pointer ownership only for actual pause pages and native
// frontends. The broad SM3DL touch-presentation flag is still authoritative
// for the unchanged default two-screen profile.
bool ResolveNativeA32TouchInputEnabled(
    bool topScreenProfile, bool nativeTouchPresentationActive,
    bool nativeFrontendPresentationActive,
    bool nativePausePageActive) noexcept;

// On one screen the title keeps its "PRESS START" until the player acts: the
// game slides the mode-selection cards onto the lower screen by itself,
// so TopScreen withholds them and every guest input until a START, A or touch
// press reveals them. That press only reveals (it is swallowed until released,
// so it cannot also confirm a card). A press during the title prompt, before
// the panels enter, reaches the game as on hardware and counts as the reveal.
// Returns true on the revealing sample.
struct TopScreenVersionChoiceRevealState {
    bool GestureHeld = false;
};

bool ApplyTopScreenVersionChoiceReveal(
    NativeA32InputFrame& frame, bool awaitingReveal, bool prompting,
    TopScreenVersionChoiceRevealState& state) noexcept;

// Capture one OpenLastPage request on a gameplay START edge, without touch.
// Once Pause owns the UI, leave START for the pause-close dispatcher. Routing
// state changes only when a guest refresh will consume the sample.
void ApplyTopScreenStartRouting(NativeA32InputFrame& frame,
                                bool topScreenProfile,
                                bool routeGameplayStartToLastPage,
                                bool nativePauseOpen,
                                bool guestRefreshWillConsume,
                                TopScreenStartRoutingState& state) noexcept;

// SaveContext.game_mode uses 0 for ordinary play and 1 for the title
// screen's gameplay demo; frontend modes begin at 2.
constexpr bool
IsTopScreenGameplayInputMode(std::uint32_t nativeGameMode) noexcept {
  return nativeGameMode <= 1U;
}

// START opens the last page only in ordinary play, as 2.1.1 0x005D5A54
// does. The title demo draws the gameplay HUD but owns START: routing it
// there swallowed the press that leaves the title.
constexpr bool
IsTopScreenStartRoutingMode(std::uint32_t nativeGameMode) noexcept {
  return nativeGameMode == 0U;
}

NativeA32TouchMapping MapHostPointerToNativeA32Touch(
    int32_t pointerX, int32_t pointerY, uint32_t hostWidth,
    uint32_t hostHeight, bool pointerPressed,
    NativeA32TouchPresentation presentation =
        NativeA32TouchPresentation::NativeLowerScreen320x240,
    float pipHeightFraction = 0.0F,
    float pipCropLeft = 0.0F, float pipCropTop = 0.0F,
    float pipCropRight = 0.0F, float pipCropBottom = 0.0F,
    const Sm3dl::Renderer::UiOverlayLayoutSpec* overlayLayout = nullptr,
    float upperLogicalWidth = 0.0F,
    float upperLogicalHeight = 0.0F) noexcept;

// --- a two-screen title presented on one screen (ctr_single_screen.h) -------

// Lower-screen position of the element drawn at a point of the presented
// upper screen (400x240); nullopt when nothing of the lower screen is there
// (CtrSingleScreenComposer::MapTouch).
using NativeA32SingleScreenTouchMapper =
    std::function<std::optional<std::pair<uint16_t, uint16_t>>(float upperX, float upperY)>;

// A host pointer on the window of a title presented on one screen. The upper
// screen is fitted into the window like every other presentation
// (FitUiPresentation, 400x240); the pointer is placed on it and the mapper
// turns that point into the lower-screen position the title expects. Inside
// and Pressed are false outside the upper image and where no lower-screen
// element is drawn.
// Widescreen: the presented picture is `presentedWidth` upper-screen pixels
// wide (400 x the widescreen factor; 400 = off), the 400 native ones in its
// middle. The mapper is then given x from -(presentedWidth - 400) / 2 to
// 400 + (presentedWidth - 400) / 2. Set once at start-up.
void SetNativeA32SingleScreenPresentedWidth(float presentedWidth) noexcept;
[[nodiscard]] float NativeA32SingleScreenPresentedWidth() noexcept;

NativeA32TouchMapping MapHostPointerToSingleScreenTouch(
    int32_t pointerX, int32_t pointerY, uint32_t hostWidth,
    uint32_t hostHeight, bool pointerPressed,
    const NativeA32SingleScreenTouchMapper& mapper);

struct CtrTouchShortcutState {
    bool ButtonHeld = false;
    uint8_t RemainingRefreshes = 0;
};

// Applies a title's touch shortcut (ctr_title_profile.h) to one input sample.
// A press of the shortcut's button while `allowed` starts a touch at its
// position that stays down for HoldRefreshes samples a guest refresh consumes;
// holding the button does not repeat it. A touch already in the sample (a real
// one) is kept. Without a button mask nothing changes. Returns true while the
// synthesized touch is in the sample.
bool ApplyCtrTitleTouchShortcut(NativeA32InputFrame& frame,
                                const CtrTitleTouchShortcut& shortcut,
                                bool allowed, bool guestRefreshWillConsume,
                                CtrTouchShortcutState& state) noexcept;

// The world tabs of a world map that are touch-only on the 3DS (Super Mario
// 3D Land: a bar of eight 40-pixel tabs at the top of the lower screen):
// a press of L or R while `allowed` taps the tab left or right of the
// selected one (`selectedTab`, 0-7; negative: unknown, nothing is tapped)
// for HoldRefreshes samples a guest refresh consumes. L and R themselves are
// not passed to the title while `allowed`. A real touch in the sample wins.
struct CtrMapWorldShortcutState {
    bool LeftHeld = false;
    bool RightHeld = false;
    uint8_t RemainingRefreshes = 0;
    uint16_t TouchX = 0;
    uint16_t TouchY = 0;
    // The world chosen with L and R and not tapped yet (-1: none), and the
    // guest refreshes since the last press.
    int8_t Pending = -1;
    uint16_t IdleRefreshes = 0;
    // The tab last tapped, kept until the game shows it selected (or
    // kCtrMapWorldPreviewRefreshes passed), so the arrow stays there and
    // further presses count from it.
    int8_t Tapped = -1;
    uint16_t TappedRefreshes = 0;
};
inline constexpr uint8_t kCtrMapWorldTapRefreshes = 3U;
// L and R choose a world; the tab is tapped once this many guest refreshes
// (60 a second) after the last press, so several quick presses go to the
// world they add up to with one change of world (the owner, 2026-12-06:
// "navigate many worlds when spamming L and R, ... half a second").
inline constexpr uint16_t kCtrMapWorldSettleRefreshes = 30U;
inline constexpr uint16_t kCtrMapWorldPreviewRefreshes = 90U;
// The world the map's arrow should point at while a choice is made (-1: the
// game's own selection).
[[nodiscard]] inline int CtrMapWorldPreviewTab(const CtrMapWorldShortcutState& state) noexcept {
    return state.Pending >= 0 ? state.Pending : state.Tapped;
}
bool ApplyCtrMapWorldShortcut(NativeA32InputFrame& frame, int selectedTab, bool allowed,
                              bool guestRefreshWillConsume, CtrMapWorldShortcutState& state, bool ready = true,
                              uint8_t unlockedTabMask = 0xFFU) noexcept;

// Titles that do not read ZL and ZR (made for the original 3DS): ZL also
// presses L and ZR also presses R (ctr_title_profile.h, ZlZrAsShoulders).
inline void MirrorZlZrToShoulders(NativeA32InputFrame& frame) noexcept {
    auto& buttons = frame.Hid.Buttons;
    if ((buttons & NativeA32HidButtonMask(NativeA32HidButton::Zl)) != 0U) {
        buttons |= NativeA32HidButtonMask(NativeA32HidButton::L);
    }
    if ((buttons & NativeA32HidButtonMask(NativeA32HidButton::Zr)) != 0U) {
        buttons |= NativeA32HidButtonMask(NativeA32HidButton::R);
    }
}

// Titles whose camera turns with D-pad left and right and that read no right
// stick (ctr_title_profile.h, RightStickTurnsCamera): pushed past half of its
// range the right stick also holds D-pad left or right, until it comes back
// under a fifth of its range (the gap keeps a stick held near the edge from
// pressing and releasing in turn). Only where `allowed` (in a level); outside
// it nothing is added and the state is cleared.
struct RightStickDpadState {
    int8_t Held = 0;
};

inline void MirrorRightStickToDpad(NativeA32InputFrame& frame,
                                   RightStickDpadState& state,
                                   bool allowed,
                                   bool invertX = false) noexcept {
    constexpr int32_t kPressAt = 77;    // half of the 154 maximum
    constexpr int32_t kReleaseUnder = 31;
    if (!allowed) {
        state.Held = 0;
        return;
    }
    const int32_t x = invertX ? -static_cast<int32_t>(frame.CStick.X)
                              : static_cast<int32_t>(frame.CStick.X);
    int8_t held = 0;
    if (x >= kPressAt || (state.Held > 0 && x >= kReleaseUnder)) {
        held = 1;
    } else if (x <= -kPressAt || (state.Held < 0 && x <= -kReleaseUnder)) {
        held = -1;
    }
    state.Held = held;
    if (held > 0) {
        frame.Hid.Buttons |= NativeA32HidButtonMask(NativeA32HidButton::DpadRight);
    } else if (held < 0) {
        frame.Hid.Buttons |= NativeA32HidButtonMask(NativeA32HidButton::DpadLeft);
    }
}

// Smooth right-stick vertical camera pitch/tilt offset for 3D courses.
// Maps right-stick Y ([-154, 154]) to a clip-space vertical frustum shift
// in [-0.22, +0.22] and glides cleanly back to 0.0 when released or outside
// a course. Strictly 0.0 when untouched so default gameplay stays bit-identical.
[[nodiscard]] inline float UpdateCourseCameraPitch(float currentPitch,
                                                   int32_t cstickY,
                                                   bool allowed,
                                                   bool invertY,
                                                   float dtSeconds) noexcept {
    if (!allowed) {
        return 0.0F;
    }
    constexpr int32_t kDeadZone = 24;
    constexpr int32_t kMaxStick = 154;
    constexpr float kMaxPitchShift = 0.22F;
    float target = 0.0F;
    const int32_t absY = cstickY < 0 ? -cstickY : cstickY;
    if (absY > kDeadZone) {
        const float mag = static_cast<float>(std::min(absY, kMaxStick) - kDeadZone) /
                          static_cast<float>(kMaxStick - kDeadZone);
        const float signedNorm = cstickY > 0 ? mag : -mag;
        // On rotated 3DS upper screen, +ndc.x is top of screen; pushing stick up
        // tilts view upward (world shifts down -> negative pitch shift) unless inverted.
        target = (invertY ? signedNorm : -signedNorm) * kMaxPitchShift;
    }
    if (target == 0.0F && currentPitch == 0.0F) {
        return 0.0F;
    }
    const float clampedDt = std::clamp(dtSeconds, 0.0F, 0.1F);
    const float blend = std::min(1.0F, clampedDt * 12.0F);
    float next = currentPitch + (target - currentPitch) * blend;
    if (target == 0.0F && (next > -0.0015F && next < 0.0015F)) {
        next = 0.0F;
    }
    return std::clamp(next, -kMaxPitchShift, kMaxPitchShift);
}

// Crouch-jump buffer for titles that read the pad once per game step of two
// guest refreshes (ctr_title_profile.h, CrouchJumpBuffer). Such a title makes
// a long jump or a backflip only when it saw L or R held in an earlier step
// than the jump press; a crouch and a jump that reach it in the same step give
// a normal jump. A player who presses ZL and B almost together (on purpose:
// there is no other reason to press both) gets either, depending on where the
// step boundary falls. Here, a jump press (A or B) that rises less than two
// refreshes after a crouch press (L or R) is held back until two refreshes
// after the crouch press, so the two always fall into different steps; the
// jump is late by at most two refreshes (33 ms), and only in that case. A jump
// released while held back is still passed, for two refreshes. Called once per
// guest refresh, after ZL/ZR were mirrored to L/R. Only where `allowed` (in a
// level); outside it a held-back jump is passed at once.
struct CrouchJumpBufferState {
    uint32_t Refresh = 0;
    uint32_t CrouchRoseAt = 0;
    bool CrouchHeld = false;
    uint32_t JumpPrevious = 0;
    uint32_t Waiting = 0;
    uint32_t ReleaseAt = 0;
    uint32_t Forced = 0;
    uint32_t ForcedUntil = 0;
    uint64_t Buffered = 0;
};

inline void ApplyCrouchJumpBuffer(NativeA32InputFrame& frame,
                                  CrouchJumpBufferState& state,
                                  bool allowed) noexcept {
    const uint32_t crouchMask = NativeA32HidButtonMask(NativeA32HidButton::L) |
                                NativeA32HidButtonMask(NativeA32HidButton::R);
    const uint32_t jumpMask = NativeA32HidButtonMask(NativeA32HidButton::A) |
                              NativeA32HidButtonMask(NativeA32HidButton::B);
    ++state.Refresh;
    const bool crouch = (frame.Hid.Buttons & crouchMask) != 0U;
    if (crouch && !state.CrouchHeld) {
        state.CrouchRoseAt = state.Refresh;
    }
    state.CrouchHeld = crouch;
    const uint32_t jump = frame.Hid.Buttons & jumpMask;
    const uint32_t rose = jump & ~state.JumpPrevious;
    state.JumpPrevious = jump;
    if (!allowed) {
        state.Waiting = 0U;
        state.Forced = 0U;
        return;
    }
    if (rose != 0U && state.Waiting == 0U && crouch &&
        state.Refresh - state.CrouchRoseAt < 2U) {
        state.Waiting = rose;
        state.ReleaseAt = state.CrouchRoseAt + 2U;
        ++state.Buffered;
    }
    if (state.Waiting != 0U) {
        if (state.Refresh < state.ReleaseAt) {
            frame.Hid.Buttons &= ~state.Waiting;
            return;
        }
        // Passed now; a press that was already let go stays down for two
        // refreshes so the game's next read sees it.
        state.Forced = state.Waiting & ~jump;
        state.ForcedUntil = state.Refresh + 2U;
        state.Waiting = 0U;
    }
    if (state.Forced != 0U) {
        if (state.Refresh < state.ForcedUntil) {
            frame.Hid.Buttons |= state.Forced;
        } else {
            state.Forced = 0U;
        }
    }
}

// Keeps CrouchJumpBufferState coherent when a late mid-refresh pad poll updates
// the current refresh's button mask after ApplyCrouchJumpBuffer already ran for
// this refresh. Never increments state.Refresh. Returns any jump bits masked
// out so the caller can lock them across sub-frame HID samples as well.
inline uint32_t ReconcileLateCrouchJumpBuffer(uint32_t& buttons,
                                              CrouchJumpBufferState& state,
                                              bool allowed) noexcept {
    const uint32_t crouchMask = NativeA32HidButtonMask(NativeA32HidButton::L) |
                                NativeA32HidButtonMask(NativeA32HidButton::R);
    const uint32_t jumpMask = NativeA32HidButtonMask(NativeA32HidButton::A) |
                              NativeA32HidButtonMask(NativeA32HidButton::B);
    const bool crouch = (buttons & crouchMask) != 0U;
    if (crouch && !state.CrouchHeld) {
        state.CrouchRoseAt = state.Refresh;
    }
    state.CrouchHeld = crouch;
    const uint32_t jump = buttons & jumpMask;
    const uint32_t rose = jump & ~state.JumpPrevious;
    state.JumpPrevious = jump;
    if (!allowed) {
        return 0U;
    }
    if (rose != 0U && state.Waiting == 0U && crouch &&
        state.Refresh - state.CrouchRoseAt < 2U) {
        state.Waiting = rose;
        state.ReleaseAt = state.CrouchRoseAt + 2U;
        ++state.Buffered;
    }
    if (state.Waiting != 0U && state.Refresh < state.ReleaseAt) {
        const uint32_t suppressed = buttons & state.Waiting;
        buttons &= ~state.Waiting;
        return suppressed;
    }
    return 0U;
}

struct NativeA32InputDiagnostics {
    uint32_t SampledFrameCount = 0;
    uint32_t ScriptedFrameCount = 0;
    uint32_t ActiveSegmentFrameCount = 0;
    uint32_t ButtonFrameCount = 0;
    uint32_t CirclePadFrameCount = 0;
    uint32_t TouchFrameCount = 0;
    NativeA32InputFrame LastFrame;

    void Observe(const NativeA32InputFrame& frame);
};

enum class NativeA32InputTimelineFrameOrigin : uint8_t {
    Guest,
    Run,
};

const char* NativeA32InputTimelineFrameOriginName(
    NativeA32InputTimelineFrameOrigin origin) noexcept;

struct NativeA32CoopTimelineSample {
    bool Joined = false;
    bool Connected = false;
    uint32_t Buttons = 0U;
    int16_t CirclePadX = 0;
    int16_t CirclePadY = 0;
    int16_t CStickX = 0;
    int16_t CStickY = 0;
};

class NativeA32InputTimeline {
  public:
    static NativeA32InputTimeline LoadFile(const std::filesystem::path& path);

    bool Enabled() const;
    bool HasCoopPort1() const;
    size_t SegmentCount() const;
    const std::filesystem::path& SourcePath() const;
    NativeA32InputTimelineFrameOrigin FrameOrigin() const;
    NativeA32InputFrame Sample(uint32_t guestFrame, uint32_t runFrame) const;
    NativeA32CoopTimelineSample SampleCoopPort1(uint32_t guestFrame, uint32_t runFrame) const;
    // One past the last scripted frame (0 when empty).
    uint32_t EndFrame() const;

  private:
    struct Segment : ThreeDsRecomp::Input::InputFrame {
        uint32_t StartFrame = 0;
        uint32_t EndFrameExclusive = 0;
        bool HasCoopPort1 = false;
        NativeA32CoopTimelineSample CoopPort1{};
    };

    std::filesystem::path mSourcePath;
    std::vector<Segment> mSegments;
    bool mHasCoopPort1 = false;
    NativeA32InputTimelineFrameOrigin mFrameOrigin =
        NativeA32InputTimelineFrameOrigin::Guest;
};

// Records the guest input frame by frame as an input timeline (the format
// NativeA32InputTimeline loads, frame origin "guest"): one segment per run
// of identical frames. Buttons, circle pad and C-stick; no touch or motion.
class NativeA32InputRecorder {
  public:
    // `frame` counts from 0 and grows by one per call.
    void Observe(uint32_t frame, const ThreeDsRecomp::Input::InputFrame& input);
    size_t SegmentCount() const { return mSegments.size(); }
    uint32_t EndFrame() const { return mSegments.empty() ? 0U : mSegments.back().End; }
    std::string ToJson() const;

  private:
    struct Segment {
        uint32_t Start = 0;
        uint32_t End = 0;
        uint32_t Buttons = 0;
        int16_t CircleX = 0;
        int16_t CircleY = 0;
        int16_t RightX = 0;
        int16_t RightY = 0;
    };
    std::vector<Segment> mSegments;
};

} // namespace Sm3dlNativeGame
