// Native A32 window session: guest refresh input sampling, HLE service ticking,
// DSP audio delivery, and single guest step execution (extracted from
// sm3dl_native_a32_window_frame.cpp).
#include "sm3dl_native_a32_window_frame_shared.h"
#include "sm3dl_native_a32_ctr_host.h"
#include "sm3dl_native_a32_window_session.h"
#include "sm3dl_native_deferred_read_stats.h"
#include "sm3dl_native_hid_edge_capture.h"
#include "sm3dl_native_pica_cpu_framebuffer.h"
#include "sm3dl_native_pica_framebuffer_transfer.h"
#include "sm3dl_native_settings_menu_runtime.h"
#include "sm3dl_switch_clocks.h"
#include "sm3dl_switch_cpu_boost.h"
#include "sm3dl_whole_aot_gcov.h"
#include "starboard_coop_input.h"
#include "starboard_title_hooks.h"
#include "fast/backends/pica_ab_cycle.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <span>
#include <string_view>

namespace Sm3dlA32Window {

#if defined(__SWITCH__)
bool SwitchConfigFilePresent(std::string_view name);
#endif
bool RefreshLivePadButtonsForHid(
    NativeControlPollingState &pollingState,
    uint32_t *latestResolvedButtonsOut) noexcept;
void RefreshLivePadSticksForHid(
    NativeControlPollingState &pollingState,
    const Sm3dlNativeGame::NativeAimProfileTransform &aimTransform,
    bool allowLeftStick,
    bool allowCStick,
    Sm3dlNativeGame::NativeA32InputFrame &inputFrame) noexcept;
bool RefreshLivePadInputForPairStep(
    NativeControlPollingState &pollingState,
    const Sm3dlNativeGame::NativeAimProfileTransform &aimTransform,
    bool allowCStick,
    Sm3dlNativeGame::NativeA32InputFrame &physicalInputFrame) noexcept;

std::chrono::steady_clock::time_point &CurrentStepPollTime() noexcept {
  static std::chrono::steady_clock::time_point t{};
  return t;
}

namespace {
struct StepInputTransformTracking {
  bool Valid = false;
  bool MirrorZlZr = false;
  bool CrouchJumpBufferActive = false;
  bool AllowLateLeftStick = false;
  bool AllowLateCStick = false;
  uint32_t LockedBitsMask = 0U;
  Sm3dlNativeGame::NativeAimProfileTransform AimTransform{};
};

StepInputTransformTracking gStepInputTransform{};
[[nodiscard]] uint32_t ApplyZlZrMirrorMask(uint32_t buttons) noexcept {
  const uint32_t zl = Sm3dlNativeGame::NativeA32HidButtonMask(
      Sm3dlNativeGame::NativeA32HidButton::Zl);
  const uint32_t zr = Sm3dlNativeGame::NativeA32HidButtonMask(
      Sm3dlNativeGame::NativeA32HidButton::Zr);
  const uint32_t l = Sm3dlNativeGame::NativeA32HidButtonMask(
      Sm3dlNativeGame::NativeA32HidButton::L);
  const uint32_t r = Sm3dlNativeGame::NativeA32HidButtonMask(
      Sm3dlNativeGame::NativeA32HidButton::R);
  if ((buttons & zl) != 0U) buttons |= l;
  if ((buttons & zr) != 0U) buttons |= r;
  return buttons;
}


uint64_t HashDiagnosticBytes(std::span<const uint8_t> bytes) noexcept {
  uint64_t hash = 14695981039346656037ULL;
  for (const uint8_t byte : bytes) {
    hash ^= byte;
    hash *= 1099511628211ULL;
  }
  return hash;
}


Sm3dlNativeGame::NativeGuestClockDeadlineResolution AdvanceGuestClockTo(
    Sm3dlNativeGame::NativeA32Process &process,
    Sm3dlNativeGame::NativeA32CtrHostServices &hostServices,
    Sm3dlNativeGame::NativeA32ProcessRunResult &processResult,
    uint64_t deadline, uint32_t wholeAotBlockBudget,
    const std::chrono::steady_clock::time_point *secondaryDeadline = nullptr,
    const std::chrono::steady_clock::time_point *foregroundWallDeadline = nullptr,
    bool *foregroundSpinYieldedOut = nullptr,
    void (*preWakeFlush)(void *) = nullptr,
    void *preWakeFlushUser = nullptr) {
  auto resolution = Sm3dlNativeGame::ResolveNativeGuestClockDeadline(
      hostServices.SystemTicks(), deadline);
  if (resolution.OvershootTicks != 0U) {
    return resolution;
  }
  while (processResult.Kind !=
         Sm3dlNativeGame::NativeA32ProcessRunKind::Terminated) {
    const auto wakeTick = hostServices.NextSleepWakeTick();
    if (!wakeTick.has_value() || *wakeTick > deadline) {
      break;
    }
    const uint64_t currentTick = hostServices.SystemTicks();
    hostServices.AdvanceSystemTicks(
        *wakeTick > currentTick ? *wakeTick - currentTick : 0U);
    if (preWakeFlush != nullptr && hostServices.HasDueHidPadSample()) {
      preWakeFlush(preWakeFlushUser);
    }
    const uint32_t bgQuantum =
        StarboardCtr::GetTitleHooks().Native60Hz
            ? Sm3dlNativeGame::NativeLoadBoost::kNative60HzForegroundResumeBackgroundQuantum
            : Sm3dlNativeGame::NativeLoadBoost::kActiveDrawForegroundResumeBackgroundQuantum;
    {
      Sm3dlNativeGame::ScopedNativeBackgroundBlockQuantum quantumScope(bgQuantum);
      processResult = RunUntilGuestWait(
          process, wholeAotBlockBudget, nullptr, nullptr, secondaryDeadline,
          true, foregroundWallDeadline);
      if (gForegroundSpinYielded && foregroundSpinYieldedOut != nullptr) {
        *foregroundSpinYieldedOut = true;
      }
    }
    RequireRunnableGuest(processResult);
    resolution = Sm3dlNativeGame::ResolveNativeGuestClockDeadline(
        hostServices.SystemTicks(), deadline);
    if (resolution.OvershootTicks != 0U) {
      return resolution;
    }
  }
  resolution = Sm3dlNativeGame::ResolveNativeGuestClockDeadline(
      hostServices.SystemTicks(), deadline);
  if (resolution.AdvanceTicks != 0U) {
    hostServices.AdvanceSystemTicks(resolution.AdvanceTicks);
  }
  return resolution;
}


} // namespace

// The guest input of one refresh: the input timeline or the polled frame.
// False when the input asked to close the window.
bool NativeA32WindowSession::SampleGuestRefreshInput(
    const uint32_t &guestRefreshIndex,
    Sm3dlNativeGame::NativeA32InputFrame &physicalInputFrame,
    Sm3dlNativeGame::NativeA32InputFrame &inputFrame) {
  auto &process = *processStorage;
  auto &window = *windowPointer;
  if (guestRefreshIndex != 0U) {
    picaCompositionDomain =
        Sm3dlNativeGame::Sm3dlPicaCompositionDomain::Unknown;
  }
  // Re-arm after any state restore: RestoreState replaces the memory
  // image, and the watch is diagnostic state that must not disappear with
  // it. Cheap when the trapped page set is unchanged.
  if (!rawCopyWatchRanges.empty() &&
      !process.Memory().RangeWatchActive()) {
    process.Memory().SetRangeWatch(rawCopyWatchRanges);
  }
  inputFrame = ResolveNativeA32GuestInput(
      physicalInputFrame, inputTimeline, frameCount, runFrameCount,
      nativeCandidateDispatch.StartButtonLatch,
      // The reserve item shortcut taps only while the lower screen shows the
      // in-level layout: elsewhere the button is menu navigation. On the
      // world map the shortcut is the Mario/Luigi button's.
      singleScreenComposerStorage.has_value() &&
              singleScreenComposerStorage->Scene() ==
                  Sm3dlNativeGame::CtrSingleScreenScene::Map
          ? &titleProfile.MapCharacterShortcut
          : &titleProfile.ReserveItemShortcut,
      singleScreenComposerStorage.has_value() &&
          (singleScreenComposerStorage->Scene() ==
               Sm3dlNativeGame::CtrSingleScreenScene::Course ||
           singleScreenComposerStorage->Scene() ==
               Sm3dlNativeGame::CtrSingleScreenScene::Map),
      &reserveItemShortcutState,
      singleScreenComposerStorage.has_value() &&
          singleScreenComposerStorage->Scene() !=
              Sm3dlNativeGame::CtrSingleScreenScene::Course);
  // Automated test-harness replay for extra controller port 1 ("p2" in timeline JSON).
  if (inputTimeline.Enabled() && inputTimeline.HasCoopPort1()) {
    struct ScriptedCoopPortState {
      bool PrevJoined = false;
      uint32_t Joins = 0U;
      uint32_t Leaves = 0U;
      uint64_t Polls = 0U;
    };
    static ScriptedCoopPortState scriptedP2{};
    if (runFrameCount == 0U && frameCount == 0U) {
      scriptedP2 = {};
    }
    StarboardCtr::SetCoopPortScripted(1U, true);
    const auto p2 = inputTimeline.SampleCoopPort1(frameCount, runFrameCount);
    if (p2.Joined && !scriptedP2.PrevJoined) {
      ++scriptedP2.Joins;
    } else if (!p2.Joined && scriptedP2.PrevJoined) {
      ++scriptedP2.Leaves;
    }
    scriptedP2.PrevJoined = p2.Joined;
    ++scriptedP2.Polls;
    StarboardCtr::CoopPortInput out{};
    out.Joined = p2.Joined;
    out.Connected = p2.Connected;
    out.CirclePadX = p2.CirclePadX;
    out.CirclePadY = p2.CirclePadY;
    out.CStickX = p2.CStickX;
    out.CStickY = p2.CStickY;
    out.GuestButtons =
        p2.Buttons |
        StarboardCtr::CoopCirclePadDirections(out.CirclePadX, out.CirclePadY);
    out.Joins = scriptedP2.Joins;
    out.Leaves = scriptedP2.Leaves;
    out.Polls = scriptedP2.Polls;
    StarboardCtr::PublishCoopPort(1U, out);
  }
  // Buttons the title's native overlay took this frame never reach the game.
  inputFrame.Hid.Buttons &= ~titleOverlaySwallowHidMask;
  // The same for the sticks and the touch screen (a timeline's as well).
  if (titleOverlayLastResult.SwallowSticks) {
    inputFrame.Hid.CirclePadX = 0;
    inputFrame.Hid.CirclePadY = 0;
    inputFrame.CStick = {};
  }
  if (titleOverlayLastResult.GuestTouch || titleOverlayLastResult.SwallowPointer) {
    const auto overlayTouch = StarboardCtr::ApplyTitleOverlayGuestTouch(
        titleOverlayLastResult, inputFrame.Hid.TouchPressed,
        inputFrame.Hid.TouchX, inputFrame.Hid.TouchY);
    inputFrame.Hid.TouchPressed = overlayTouch.Pressed;
    inputFrame.Hid.TouchX = overlayTouch.X;
    inputFrame.Hid.TouchY = overlayTouch.Y;
  }
  if (inputTimeline.Enabled() && bottomScreenOverlayInputActive) {
    inputFrame.Hid.Buttons &=
        ~Sm3dlNativeGame::NativeA32HidButtonMask(Sm3dlNativeGame::NativeA32HidButton::Select);
    if (titleProfile.OverlayZlTab.Enabled()) {
      inputFrame.Hid.Buttons &=
          ~Sm3dlNativeGame::NativeA32HidButtonMask(Sm3dlNativeGame::NativeA32HidButton::Zl);
    }
    if (titleProfile.OverlayZrTab.Enabled()) {
      inputFrame.Hid.Buttons &=
          ~Sm3dlNativeGame::NativeA32HidButtonMask(Sm3dlNativeGame::NativeA32HidButton::Zr);
    }
    if (bottomScreenOverlayConsumeB) {
      inputFrame.Hid.Buttons &=
          ~Sm3dlNativeGame::NativeA32HidButtonMask(Sm3dlNativeGame::NativeA32HidButton::B);
    }
    if (bottomScreenOverlaySyntheticTouch && !inputFrame.Hid.TouchPressed) {
      inputFrame.Hid.TouchPressed = true;
      inputFrame.Hid.TouchX = bottomScreenOverlaySyntheticTouchX;
      inputFrame.Hid.TouchY = bottomScreenOverlaySyntheticTouchY;
    }
  }
  // ZL/ZR also crouch on titles that do not read them (ctr_title_profile.h).
  // Switch: config/zlzr_as_lr containing 0 turns it off; desktop:
  // SM3DL_ZLZR_AS_LR=0.
  static const bool zlZrAsShoulders = [] {
#if defined(__SWITCH__)
    if (!SwitchConfigFilePresent("zlzr_as_lr")) return true;
    const std::string zlzrPath =
        StarboardCtr::GetTitleHooks().Identity.SwitchConfigPath("zlzr_as_lr");
    if (std::FILE *file = std::fopen(zlzrPath.c_str(), "rb")) {
      const int first = std::fgetc(file);
      std::fclose(file);
      return first != '0';
    }
    return true;
#else
    const char *value = std::getenv("SM3DL_ZLZR_AS_LR");
    return value == nullptr || value[0] != '0';
#endif
  }();
  const bool mirrorZlZr = titleProfile.ZlZrAsShoulders && zlZrAsShoulders;
  // The buttons behind the port's hints, as pressed: the pad and the input
  // timeline, before the world shortcut takes L and R (the Mario/Luigi
  // button counts from the pad): L (or ZL when mirrored), R (or ZR when
  // mirrored), minus, D-pad up.
  if (titleProfile.MapWorldTabShortcut) {
    const uint32_t pad = physicalInputFrame.Hid.Buttons | inputFrame.Hid.Buttons;
    const auto any = [pad](uint32_t mask) { return (pad & mask) != 0U; };
    using Button = Sm3dlNativeGame::NativeA32HidButton;
    uint32_t leftMask = Sm3dlNativeGame::NativeA32HidButtonMask(Button::L);
    uint32_t rightMask = Sm3dlNativeGame::NativeA32HidButtonMask(Button::R);
    if (mirrorZlZr) {
      leftMask |= Sm3dlNativeGame::NativeA32HidButtonMask(Button::Zl);
      rightMask |= Sm3dlNativeGame::NativeA32HidButtonMask(Button::Zr);
    }
    uint32_t held = 0U;
    if (any(leftMask)) held |= 1U << 0U;
    if (any(rightMask)) held |= 1U << 1U;
    if (any(titleProfile.MapCharacterShortcut.ButtonMask)) held |= 1U << 2U;
    if (any(titleProfile.ReserveItemShortcut.ButtonMask)) held |= 1U << 3U;
    Sm3dlNativeGame::SettingsMenuRuntime::NoteButtonHintButtons(held);
  }
  if (mirrorZlZr) {
    Sm3dlNativeGame::MirrorZlZrToShoulders(inputFrame);
  }
  // Title demo parallax: the 3D slider at 1 while the title is shown, so the
  // game draws its right-eye pass with a stereo offset (ctr_single_screen.h).
  // The game takes the slider when a scene sets up its camera, and the title
  // is recognised only after that: raised only then, the two eyes stayed the
  // same and the title did not sway (owner, v65). So the slider is also up
  // from the start until the title is first seen, and from then on only
  // while the title is shown: whatever follows the title (the file select,
  // a transition, a level) sets up its camera with the slider down (Linux,
  // 2026-12-04: the title's eye offset 0 before, 28.9 after).
  if (singleScreenComposerStorage.has_value()) {
    static bool sliderUp = false;
    static Sm3dlNativeGame::CtrTitleSliderLatch sliderLatch{};
    const bool wanted = sliderLatch.Update(singleScreenComposerStorage->Scene(),
                                           singleScreenComposerStorage->TitleParallaxEnabled(),
                                           singleScreenComposerStorage->TitleParallaxActive());
    if (wanted != sliderUp) {
      sliderUp = wanted;
      Sm3dlNativeGame::SetNativeA32CtrHost3dSlider(wanted ? 1.0F : 0.0F);
    }
    if (singleScreenComposerStorage->TitleParallaxActive()) {
      singleScreenComposerStorage->SetTitleParallaxStickX(
          static_cast<float>(inputFrame.CStick.X) / 154.0F);
    }
  }
  // World tabs, touch-only on the 3DS: on the world map L or R (and ZL/ZR)
  // choose the previous or next world (the arrow moves at once) and half a
  // second after the last press the chosen world's tab is tapped. Each call
  // here is a guest refresh that consumes the sample.
  if (titleProfile.MapWorldTabShortcut && singleScreenComposerStorage.has_value()) {
    const bool onMap = singleScreenComposerStorage->Scene() ==
                       Sm3dlNativeGame::CtrSingleScreenScene::Map;
    Sm3dlNativeGame::ApplyCtrMapWorldShortcut(
        inputFrame, singleScreenComposerStorage->SelectedWorldTab(), onMap, true,
        mapWorldShortcutState, singleScreenComposerStorage->MapSettled(),
        singleScreenComposerStorage->UnlockedWorldTabMask());
    singleScreenComposerStorage->SetMapTabPreview(
        Sm3dlNativeGame::CtrMapWorldPreviewTab(mapWorldShortcutState));
  }
  if (singleScreenComposerStorage.has_value()) {
    const auto scene = singleScreenComposerStorage->Scene();
    const bool dockedNavScene =
        scene == Sm3dlNativeGame::CtrSingleScreenScene::FileSelect ||
        scene == Sm3dlNativeGame::CtrSingleScreenScene::FileInfo ||
        scene == Sm3dlNativeGame::CtrSingleScreenScene::PhotoAlbumMenu;
    const auto placedElements =
        dockedNavScene ? singleScreenComposerStorage->LastPlacedElements()
                       : std::vector<Sm3dlNativeGame::CtrSingleScreenPlacedElement>{};
    const bool hostGuiVisibleNow =
        gui != nullptr &&
        (gui->GetMenuOrMenubarVisible() || gui->GetAnyGuiWindowVisible());
    if (!hostGuiVisibleNow && !Sm3dlNativeGame::SettingsMenuRuntime::HoldsInput()) {
      (void)dockedTouchNav.Update(
          scene, placedElements,
          singleScreenComposerStorage->WidescreenFactor(), inputFrame,
          1.0F / static_cast<float>(kGuestDisplayRefreshRate),
          !guestRefreshInterrupted,
          singleScreenComposerStorage->FileSelectHighlightedSlot());
    } else {
      // Never feed zeroed idleInput with guestRefreshWillConsume=true while
      // Settings/GUI holds input; preserve openGuard, SFX, and focus state.
      dockedTouchNav.HoldForHostOverlay(scene);
    }
    singleScreenComposerStorage->SetSuppressFileSelectCursor(
        dockedTouchNav.ShouldSuppressFileSelectCursor());
  }
  // The right stick turns the camera in a level on titles that turn it with
  // D-pad left/right (ctr_title_profile.h). Switch: config/rstick_camera
  // containing 0 turns it off; desktop: SM3DL_RSTICK_CAMERA=0.
  static const bool rightStickCamera = [] {
#if defined(__SWITCH__)
    if (!SwitchConfigFilePresent("rstick_camera")) return true;
    const std::string rstickPath =
        StarboardCtr::GetTitleHooks().Identity.SwitchConfigPath("rstick_camera");
    if (std::FILE *file = std::fopen(rstickPath.c_str(), "rb")) {
      const int first = std::fgetc(file);
      std::fclose(file);
      return first != '0';
    }
    return true;
#else
    const char *value = std::getenv("SM3DL_RSTICK_CAMERA");
    return value == nullptr || value[0] != '0';
#endif
  }();
  const auto singleScreenScene =
      singleScreenComposerStorage.has_value()
          ? singleScreenComposerStorage->Scene()
          : Sm3dlNativeGame::CtrSingleScreenScene::Unknown;
  const bool inSingleScreenCourse =
      singleScreenScene == Sm3dlNativeGame::CtrSingleScreenScene::Course;
  const bool inSingleScreenCoursePause =
      singleScreenScene == Sm3dlNativeGame::CtrSingleScreenScene::Pause;
  if (titleProfile.RightStickTurnsCamera && rightStickCamera) {
    Sm3dlNativeGame::MirrorRightStickToDpad(
        inputFrame, rightStickDpadState, inSingleScreenCourse,
        Sm3dlNativeGame::SettingsMenuRuntime::InvertCameraX());
  }
  if (singleScreenComposerStorage.has_value()) {
    const bool pitchEnabled =
        rightStickCamera &&
        Sm3dlNativeGame::SettingsMenuRuntime::CameraPitchOn();
    if (!(inSingleScreenCoursePause && pitchEnabled)) {
      const bool allowPitch = inSingleScreenCourse && pitchEnabled;
      courseCameraPitch = Sm3dlNativeGame::UpdateCourseCameraPitch(
          courseCameraPitch, inputFrame.CStick.Y, allowPitch,
          Sm3dlNativeGame::SettingsMenuRuntime::InvertCameraY(),
          1.0F / 60.0F);
    }
    singleScreenComposerStorage->SetCourseCameraZoom(
        Sm3dlNativeGame::SettingsMenuRuntime::CameraZoomFactor());
    singleScreenComposerStorage->SetCourseCameraPitch(courseCameraPitch);
    const auto &cheats = StarboardCtr::GetTitleHooks().Cheats;
    singleScreenComposerStorage->SetCourseTimerHidden(
        cheats.IsCourseTimerHidden != nullptr && cheats.IsCourseTimerHidden());
  }
  // A jump pressed together with a fresh crouch reaches the game one step
  // later (ctr_title_profile.h, CrouchJumpBuffer). Switch:
  // config/crouch_jump_buffer containing 0 turns it off; desktop:
  // SM3DL_CROUCH_JUMP_BUFFER=0.
  static const bool crouchJumpBuffer = [] {
#if defined(__SWITCH__)
    if (!SwitchConfigFilePresent("crouch_jump_buffer")) return true;
    const std::string cjbPath =
        StarboardCtr::GetTitleHooks().Identity.SwitchConfigPath("crouch_jump_buffer");
    if (std::FILE *file = std::fopen(cjbPath.c_str(), "rb")) {
      const int first = std::fgetc(file);
      std::fclose(file);
      return first != '0';
    }
    return true;
#else
    const char *value = std::getenv("SM3DL_CROUCH_JUMP_BUFFER");
    return value == nullptr || value[0] != '0';
#endif
  }();
  const bool crouchJumpCourseAllowed =
      titleProfile.CrouchJumpBuffer && crouchJumpBuffer &&
      singleScreenComposerStorage.has_value() &&
      singleScreenComposerStorage->Scene() ==
          Sm3dlNativeGame::CtrSingleScreenScene::Course;
  if (titleProfile.CrouchJumpBuffer && crouchJumpBuffer) {
    const uint64_t bufferedBefore = crouchJumpBufferState.Buffered;
    Sm3dlNativeGame::ApplyCrouchJumpBuffer(
        inputFrame, crouchJumpBufferState, crouchJumpCourseAllowed);
    static const bool crouchJumpLog =
        std::getenv("SM3DL_CROUCH_JUMP_LOG") != nullptr;
    if (crouchJumpLog && crouchJumpBufferState.Buffered != bufferedBefore) {
      std::fprintf(stderr, "SM3DL_CROUCH_JUMP_BUFFER guest_frame=%u buffered=%llu\n",
                   static_cast<unsigned>(frameCount),
                   static_cast<unsigned long long>(crouchJumpBufferState.Buffered));
    }
  }
  {
    auto &edgeRuntime = Sm3dlNativeGame::SharedHidEdgeCaptureRuntime();
    uint32_t lockedBits =
        (edgeRuntime.LastDeliveredButtons ^ inputFrame.Hid.Buttons) |
        Sm3dlNativeGame::NativeA32HidButtonMask(
            Sm3dlNativeGame::NativeA32HidButton::Start);
    if (crouchJumpCourseAllowed &&
        (crouchJumpBufferState.Waiting != 0U ||
         (crouchJumpBufferState.CrouchHeld &&
          (crouchJumpBufferState.Refresh - crouchJumpBufferState.CrouchRoseAt) < 2U))) {
      // Keep late mid-step pad refresh from injecting A/B into the same 30 Hz
      // guest step where crouch just rose, which would turn a long jump into a
      // normal jump.
      lockedBits |= Sm3dlNativeGame::NativeA32HidButtonMask(
                        Sm3dlNativeGame::NativeA32HidButton::A) |
                    Sm3dlNativeGame::NativeA32HidButtonMask(
                        Sm3dlNativeGame::NativeA32HidButton::B);
    }
    if (bottomScreenOverlayInputActive) {
      lockedBits |= Sm3dlNativeGame::NativeA32HidButtonMask(
          Sm3dlNativeGame::NativeA32HidButton::Select);
      if (titleProfile.OverlayZlTab.Enabled()) {
        lockedBits |= Sm3dlNativeGame::NativeA32HidButtonMask(
            Sm3dlNativeGame::NativeA32HidButton::Zl);
      }
      if (titleProfile.OverlayZrTab.Enabled()) {
        lockedBits |= Sm3dlNativeGame::NativeA32HidButtonMask(
            Sm3dlNativeGame::NativeA32HidButton::Zr);
      }
      if (bottomScreenOverlayConsumeB) {
        lockedBits |= Sm3dlNativeGame::NativeA32HidButtonMask(
            Sm3dlNativeGame::NativeA32HidButton::B);
      }
    }
    const bool dockedNavOwnsInput =
        singleScreenComposerStorage.has_value() &&
        (dockedTouchNav.OwnsSceneInput() || dockedTouchNav.Active() ||
         dockedTouchNav.ShouldSuppressFileSelectCursor());
    if (dockedNavOwnsInput) {
      // CtrDockedTouchNav owns FileSelect/FileInfo/PhotoAlbum directions and
      // action buttons (plus its rising-edge FileSelect SFX pulses): prevent
      // late mid-step button/stick refreshes and sub-frame re-press injection
      // from leaking raw physical D-pad or Left Stick input directly to SM3DL
      // (which caused duplicate and desynced/missing File Select cursor SFX).
      lockedBits |=
          Sm3dlNativeGame::NativeA32HidButtonMask(Sm3dlNativeGame::NativeA32HidButton::DpadUp) |
          Sm3dlNativeGame::NativeA32HidButtonMask(Sm3dlNativeGame::NativeA32HidButton::DpadDown) |
          Sm3dlNativeGame::NativeA32HidButtonMask(Sm3dlNativeGame::NativeA32HidButton::DpadLeft) |
          Sm3dlNativeGame::NativeA32HidButtonMask(Sm3dlNativeGame::NativeA32HidButton::DpadRight) |
          Sm3dlNativeGame::NativeA32HidButtonMask(Sm3dlNativeGame::NativeA32HidButton::A) |
          Sm3dlNativeGame::NativeA32HidButtonMask(Sm3dlNativeGame::NativeA32HidButton::B) |
          Sm3dlNativeGame::NativeA32HidButtonMask(Sm3dlNativeGame::NativeA32HidButton::L) |
          Sm3dlNativeGame::NativeA32HidButtonMask(Sm3dlNativeGame::NativeA32HidButton::R);
    }
    gStepInputTransform.Valid =
        !inputTimeline.Enabled() &&
        !Sm3dlNativeGame::SettingsMenuRuntime::HoldsInput();
    gStepInputTransform.MirrorZlZr = mirrorZlZr;
    gStepInputTransform.CrouchJumpBufferActive = crouchJumpCourseAllowed;
    gStepInputTransform.AllowLateLeftStick =
        !titleOverlayLastResult.SwallowSticks && !dockedNavOwnsInput;
    gStepInputTransform.AllowLateCStick =
        !titleOverlayLastResult.SwallowSticks && !bottomScreenCursorActive;
    gStepInputTransform.LockedBitsMask = lockedBits;
    gStepInputTransform.AimTransform = {};
    gStepInputTransform.AimTransform.RightStickInvertX =
        Sm3dlNativeGame::SettingsMenuRuntime::InvertCameraX();
    gStepInputTransform.AimTransform.RightStickInvertY =
        Sm3dlNativeGame::SettingsMenuRuntime::InvertCameraY();
  }
  inputDiagnostics.Observe(inputFrame);
  if (inputFrame.Exit) {
    window.Close();
    return false;
  }
  return true;
}

// Before the guest runs a refresh: the structural scenario, the guest clock to the
// next vblank, HID and DSP audio. False when the scenario closed the window.
bool NativeA32WindowSession::UpdateGuestServicesForRefresh(
    Sm3dlNativeGame::NativeA32InputFrame &inputFrame) {
  auto &hostServices = *hostServicesStorage;
  auto &process = *processStorage;
  auto &window = *windowPointer;
  auto &dspHle = *dspHleStorage;
  if (scenarioBootstrap.has_value() && !scenarioBootstrap->Finished()) {
    std::string scenarioError;
    if (!scenarioBootstrap->Advance(
            process, sceneViewProbe.Stats().LastPlayStateAddress,
            frameCount, &scenarioError)) {
      std::cerr << "sm3dl_native_game: structural scenario failed: "
                << scenarioError << '\n';
      if (launch.ScenarioStrict) {
        scriptedExit = true;
        window.Close();
        return false;
      }
    }
    if (launch.ScenarioAutoExit && scenarioBootstrap->Complete()) {
      scriptedExit = true;
      window.Close();
      return false;
    }
  }
  refreshTickRemainder += kCtrArm11TicksPerSecond;
  nextVblankTick += refreshTickRemainder / kGuestDisplayRefreshRate;
  refreshTickRemainder %= kGuestDisplayRefreshRate;
  const bool serviceNative60Hz = StarboardCtr::GetTitleHooks().Native60Hz;
  const bool capServiceSecondary = serviceNative60Hz && loadBoost.Enabled();
  const auto serviceSecondaryDeadline =
      std::chrono::steady_clock::now() +
      (previousRefreshHadHeavyDraws ? std::chrono::microseconds(500)
                                    : std::chrono::microseconds(2000));
  auto &edgeRuntime = Sm3dlNativeGame::SharedHidEdgeCaptureRuntime();
  const bool liveInputActive =
      gStepInputTransform.Valid && !inputTimeline.Enabled() &&
      !Sm3dlNativeGame::SettingsMenuRuntime::HoldsInput() &&
      (gui == nullptr ||
       (!gui->GetMenuOrMenubarVisible() && !gui->GetAnyGuiWindowVisible()));
#if defined(__SWITCH__)
  // SwitchNpadFifoReader reads Horizon's 200 Hz lock-free Npad shared memory
  // without taking SDL's joystick mutex (~5 us), so a tighter 0.10 ms refresh
  // window keeps guest hid:USER state sub-0.1 ms fresh right before read.
  constexpr double kLateHidRefreshElapsedThresholdSec = 0.00010;
#else
  constexpr double kLateHidRefreshElapsedThresholdSec = 0.00025;
#endif
  bool anyHidEventsSignaled = false;
  uint32_t deliveredSubStepRepressMask = 0U;
  auto computePendingRawRepress = [&]() noexcept -> uint32_t {
    const uint32_t mutableMask =
        edgeRuntime.LastEligibleMask & ~gStepInputTransform.LockedBitsMask;
    const uint32_t repressEligibleMask =
        ThreeDsRecomp::Input::kStandardHidButtonMask |
        (gStepInputTransform.MirrorZlZr
             ? (Sm3dlNativeGame::NativeA32HidButtonMask(
                    Sm3dlNativeGame::NativeA32HidButton::Zl) |
                Sm3dlNativeGame::NativeA32HidButtonMask(
                    Sm3dlNativeGame::NativeA32HidButton::Zr))
             : 0U);
    return edgeRuntime.Latch.PendingRePressMask(
               edgeRuntime.LastRawPhysicalButtons,
               edgeRuntime.LastEligibleMask) &
           mutableMask & repressEligibleMask & ~deliveredSubStepRepressMask;
  };
  auto sanitizeSubFrameHistory =
      [&](std::array<uint32_t, Sm3dlNativeGame::FifoEdgeExtractResult::kMaxSubFrameSamples>
              &out,
          uint32_t clearMask) noexcept -> std::span<const uint32_t> {
    if (!liveInputActive || edgeRuntime.SubFrameCount == 0U) {
      return {};
    }
    const size_t count = std::min(edgeRuntime.SubFrameCount, out.size());
    for (size_t i = 0U; i < count; ++i) {
      uint32_t sub = edgeRuntime.SubFrameButtons[i];
      if (gStepInputTransform.MirrorZlZr) {
        sub = ApplyZlZrMirrorMask(sub);
      }
      sub = (sub & ~gStepInputTransform.LockedBitsMask) |
            (inputFrame.Hid.Buttons & gStepInputTransform.LockedBitsMask);
      if (clearMask != 0U) {
        sub &= ~clearMask;
      }
      out[i] = sub;
    }
    return std::span<const uint32_t>(out.data(), count);
  };
  auto hasDeferredSubFrameEdge = [&](uint32_t rawRepress) noexcept -> bool {
    if (rawRepress != 0U) {
      return true;
    }
    if (edgeRuntime.SubFrameCount == 0U) {
      return false;
    }
    std::array<uint32_t, Sm3dlNativeGame::FifoEdgeExtractResult::kMaxSubFrameSamples>
        sanitized{};
    const auto span = sanitizeSubFrameHistory(sanitized, 0U);
    return Sm3dlNativeGame::HasSubFrameButtonReversal(
        hostServices.HidRuntimeProfile().LastButtons, span,
        inputFrame.Hid.Buttons,
        ThreeDsRecomp::Input::kStandardHidButtonMask);
  };
  auto flushHidSample = [&](bool forceLateRefresh, bool preWake) {
    // Preserve brief within-frame taps (0->1->0) and rapid 1->0->1 re-presses
    // for the full-refresh final flush with >= 2 HID ring slots. On Switch the
    // 200 Hz Npad FIFO populates SubFrameCount >= 1 on every live refresh, so
    // only defer pre-wake when rawRepress is pending or the sub-frame history
    // contains a non-monotonic button reversal.
    if (preWake && liveInputActive &&
        hasDeferredSubFrameEdge(computePendingRawRepress())) {
      return;
    }
    const double elapsedSincePollSec =
        std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                      CurrentStepPollTime())
            .count();
    if (liveInputActive &&
        (forceLateRefresh ||
         elapsedSincePollSec > kLateHidRefreshElapsedThresholdSec)) {
      uint32_t freshResolved = 0U;
      if (RefreshLivePadButtonsForHid(nativeControlPollingState, &freshResolved)) {
        const uint32_t mutableMask =
            edgeRuntime.LastEligibleMask & ~gStepInputTransform.LockedBitsMask;
        if (mutableMask != 0U) {
          uint32_t nextButtons =
              (inputFrame.Hid.Buttons & ~mutableMask) |
              (freshResolved & mutableMask);
          if (gStepInputTransform.MirrorZlZr) {
            nextButtons = ApplyZlZrMirrorMask(nextButtons);
          }
          // Keep CrouchJumpBufferState coherent when the late clock refresh brings
          // in fresh crouch/jump edges on this same refresh, so simultaneous crouch
          // + jump never bypasses ApplyCrouchJumpBuffer into a normal jump.
          if (gStepInputTransform.CrouchJumpBufferActive) {
            const uint32_t suppressedJump =
                Sm3dlNativeGame::ReconcileLateCrouchJumpBuffer(
                    nextButtons, crouchJumpBufferState, true);
            if (suppressedJump != 0U) {
              edgeRuntime.LastDeliveredButtons &= ~suppressedJump;
              gStepInputTransform.LockedBitsMask |= suppressedJump;
            }
          }
          inputFrame.Hid.Buttons = nextButtons;
        }
        RefreshLivePadSticksForHid(
            nativeControlPollingState, gStepInputTransform.AimTransform,
            gStepInputTransform.AllowLateLeftStick,
            gStepInputTransform.AllowLateCStick, inputFrame);
        CurrentStepPollTime() = std::chrono::steady_clock::now();
      }
    }
    uint32_t subStepRepressMask = 0U;
    if (liveInputActive) {
      const uint32_t rawRepress = computePendingRawRepress();
      // If the late physical refresh above just observed a brief tap or rapid
      // 1->0->1 re-press, still defer this pre-wake flush so SubFrameCount and
      // >= 2 HID ring slots remain intact for the post-clock final flush.
      if (preWake && hasDeferredSubFrameEdge(rawRepress)) {
        return;
      }
      if (rawRepress != 0U) {
        const auto hidProfile = hostServices.HidRuntimeProfile();
        const uint64_t nowTicks = hostServices.SystemTicks();
        const bool hasSubStepRingSlots =
            hidProfile.SharedMemoryMapped && hidProfile.SamplesWritten > 0U &&
            nowTicks >= hidProfile.LastSampleTick &&
            (nowTicks - hidProfile.LastSampleTick) >=
                (2ULL * Sm3dlNativeGame::NativeA32CtrHostServices::HidPadUpdateTicks);
        if (hasSubStepRingSlots) {
          subStepRepressMask = rawRepress;
          inputFrame.Hid.Buttons |= subStepRepressMask;
          if (gStepInputTransform.MirrorZlZr) {
            Sm3dlNativeGame::MirrorZlZrToShoulders(inputFrame);
          }
        }
      }
    }
    const uint32_t subStepRepressClearMask =
        gStepInputTransform.MirrorZlZr ? ApplyZlZrMirrorMask(subStepRepressMask)
                                       : subStepRepressMask;
    std::array<uint32_t, Sm3dlNativeGame::FifoEdgeExtractResult::kMaxSubFrameSamples>
        sanitizedSubFrame{};
    std::span<const uint32_t> subFrameSpan =
        sanitizeSubFrameHistory(sanitizedSubFrame, subStepRepressClearMask);
    if (subFrameSpan.empty() && subStepRepressClearMask != 0U) {
      sanitizedSubFrame[0] = inputFrame.Hid.Buttons & ~subStepRepressClearMask;
      subFrameSpan = std::span<const uint32_t>(sanitizedSubFrame.data(), 1U);
    }
    edgeRuntime.SubFrameCount = 0U;
    const auto extraHid = ThreeDsRecomp::Input::ProjectExtraHid(
        inputFrame, ThreeDsRecomp::Input::HardwareProfile::New3ds);
    const auto hidUpdate = hostServices.AdvanceHidToCurrentTick(
        process.Memory(), inputFrame.Hid, extraHid, subFrameSpan);
    if (hidUpdate.Status ==
        Sm3dlNativeGame::NativeA32CtrHidUpdateStatus::Failed) {
      throw std::runtime_error(
          "native HID sample could not be written to shared memory");
    }
    if (hidUpdate.SamplesWritten >= 2U && subStepRepressMask != 0U) {
      deliveredSubStepRepressMask |= subStepRepressMask;
    }
    anyHidEventsSignaled = anyHidEventsSignaled || hidUpdate.EventsSignaled;
  };
  using FlushHidFn = decltype(flushHidSample);
  const auto clockStart = FastClockNow();
  const auto clockResolution = AdvanceGuestClockTo(
      process, hostServices, processResult, nextVblankTick,
      launch.WholeAotBlockBudget,
      capServiceSecondary ? &serviceSecondaryDeadline : nullptr,
      activeHostFrameGuestDeadlinePtr,
      &refreshAuxForegroundSpinYielded,
      [](void *user) { (*static_cast<FlushHidFn *>(user))(false, true); },
      &flushHidSample);
  const double clockSeconds = FastSecondsSince(clockStart);
  phaseTiming.GuestClockSeconds += clockSeconds;
  phaseTiming.GuestSeconds += clockSeconds;
  refreshAuxGuestSeconds += clockSeconds;
  if (clockResolution.OvershootTicks != 0U) {
    ++lateVblankDeadlineCount;
    maximumVblankDeadlineOvershootTicks =
        std::max(maximumVblankDeadlineOvershootTicks,
                 clockResolution.OvershootTicks);
  }
  flushHidSample(clockSeconds > 0.00015, false);
  edgeRuntime.LastSubStepRePressMask = deliveredSubStepRepressMask;
  if (anyHidEventsSignaled &&
      processResult.Kind !=
          Sm3dlNativeGame::NativeA32ProcessRunKind::Terminated) {
    phaseStart = FastClockNow();
    const uint32_t hidBgQuantum =
        serviceNative60Hz
            ? Sm3dlNativeGame::NativeLoadBoost::kNative60HzForegroundResumeBackgroundQuantum
            : Sm3dlNativeGame::NativeLoadBoost::kActiveDrawForegroundResumeBackgroundQuantum;
    {
      Sm3dlNativeGame::ScopedNativeBackgroundBlockQuantum quantumScope(hidBgQuantum);
      processResult = RunUntilGuestWait(
          process, launch.WholeAotBlockBudget, nullptr, nullptr,
          capServiceSecondary ? &serviceSecondaryDeadline : nullptr,
          true, activeHostFrameGuestDeadlinePtr);
      if (gForegroundSpinYielded) {
        refreshAuxForegroundSpinYielded = true;
      }
    }
    const double hidSeconds = FastSecondsSince(phaseStart);
    phaseTiming.GuestSeconds += hidSeconds;
    refreshAuxGuestSeconds += hidSeconds;
    RequireRunnableGuest(processResult);
  }
  const uint32_t dspAudioFrames =
      hostServices.TakePendingDspAudioFrames();
  // config/audio_deferred: the DSP frames of this refresh (HLE mix and the
  // guest sound thread they wake) run after the host frame is presented,
  // off the path to the render thread's handoff (DeliverDspAudioFrames).
  if (deferDspAudio)
    deferredDspAudioFrames += dspAudioFrames;
  else
    DeliverDspAudioFrames(dspAudioFrames);
#if !defined(__SWITCH__)
  // SM3DL_VERIFY_FLAT_READ=1: the inline read table against the page
  // table at every refresh (a scan of 2^20 entries).
  {
    static const bool verifyFlatRead =
        std::getenv("SM3DL_VERIFY_FLAT_READ") != nullptr;
    if (verifyFlatRead && !process.Memory().FlatReadTableConsistent()) {
      throw std::runtime_error(
          "guest memory: the inline read table differs from the page table");
    }
  }
#endif
  if (!hostServices.SignalVBlank(process.Memory())) {
    throw std::runtime_error(
        "native VBlank could not enter the GSP relay queue");
  }
  // The GSP provider already counted the VBlank inside the host; the PC one
  // counts here (pacing statistics only, it does not change the game).
  if (frameBoundaryProvider != nullptr &&
      frameBoundaryProvider->Source() !=
          Sm3dlNativeGame::CtrFrameBoundarySource::GspPresent) {
    frameBoundaryProvider->ObserveVBlank();
  }
  ++vblankCount;
  hitchRefreshes.fetch_add(1U, std::memory_order_relaxed);
  // SM3DL_GUEST_STATE_DUMP=<N>: threads, last SVC and IPC every N VBlanks.
  if (guestStateDumper != nullptr && guestStateDumper->Due(vblankCount)) {
    const std::string dump = guestStateDumper->Format(
        process, hostServices, vblankCount, inputFrame.Hid.Buttons);
    std::fwrite(dump.data(), 1, dump.size(), stderr);
    std::fflush(stderr);
  }
  return true;
}

// One DSP audio frame at a time: HLE mix, then the DSP interrupt and the
// guest threads it wakes (the sound thread), then the host audio output.
void NativeA32WindowSession::DeliverDspAudioFrames(uint32_t dspAudioFrames) {
  hitchSoundFrames.fetch_add(dspAudioFrames, std::memory_order_relaxed);
  // Half-step presents: while a refresh is paused the main guest thread is
  // ready in the middle of its step, and running the guest for the sound
  // thread here would run it on to the end of the step. The frames wait for
  // the pass that finishes the refresh (they arrive as late as they do when
  // a whole step is one pass).
  if (guestRefreshInterrupted) {
    deferredDspAudioFrames += dspAudioFrames;
    return;
  }
  auto &hostServices = *hostServicesStorage;
  auto &process = *processStorage;
  auto &dspHle = *dspHleStorage;
  // Storage kept across refreshes (no allocation per refresh); the samples
  // are the same.
  std::vector<int16_t> &audioSamples = refreshAudioSamples;
  audioSamples.clear();
  audioSamples.reserve(static_cast<size_t>(dspAudioFrames) * 320U);
  const bool recordDspDiagnostics =
      !launch.Host.OutputPath.empty() || launch.ExtendedDiagnostics;
  const bool dspNative60Hz = StarboardCtr::GetTitleHooks().Native60Hz;
  const bool capDspSecondary = dspNative60Hz && loadBoost.Enabled();
  const uint32_t dspBgQuantum =
      dspNative60Hz
          ? Sm3dlNativeGame::NativeLoadBoost::kNative60HzForegroundResumeBackgroundQuantum
          : Sm3dlNativeGame::NativeLoadBoost::kActiveDrawForegroundResumeBackgroundQuantum;
  const auto dspSecondaryDeadline =
      std::chrono::steady_clock::now() +
      (previousRefreshHadHeavyDraws ? std::chrono::microseconds(500)
                                    : std::chrono::microseconds(2000));
  // Share the host frame's foreground spin deadline across all DSP audio
  // slices (with a 2 ms audio-interrupt floor so sound threads never starve
  // when a loader already reached the host-frame budget) instead of handing
  // each of 3-4 DSP slices a fresh 14 ms wall cap (70 ms/frame stall!).
  std::optional<std::chrono::steady_clock::time_point> dspForegroundDeadline;
  if (gForegroundSpinSlices != 0U && activeHostFrameGuestDeadlinePtr != nullptr) {
    dspForegroundDeadline = std::max(
        *activeHostFrameGuestDeadlinePtr,
        std::chrono::steady_clock::now() + std::chrono::milliseconds(2));
  }
  const auto *const dspForegroundDeadlinePtr =
      dspForegroundDeadline.has_value() ? &*dspForegroundDeadline : nullptr;
  for (uint32_t audioFrame = 0; audioFrame < dspAudioFrames;
       ++audioFrame) {
    const size_t frameSampleOffset = audioSamples.size();
    const auto dspMixStart = FastClockNow();
    CpuProbe::Scope cpuDsp(CpuProbe::Phase::Dsp);
    if (!dspHle.ProcessFrame(process.Memory(), audioSamples, &error)) {
      throw std::runtime_error("native DSP HLE mix failed: " + error);
    }
    phaseTiming.DspMixSeconds += FastSecondsSince(dspMixStart);
    cpuDsp.Stop();
    if (recordDspDiagnostics) {
      pcmContinuityDiagnostics.ObserveFrame(
          dspStats.FramesMixed, std::span<const int16_t>(audioSamples)
                                    .subspan(frameSampleOffset));
    }
    ++dspStats.FramesMixed;
    dspStats.FramesSuppressed += launch.DisableAudio ? 1U : 0U;
    if (!hostServices.SignalDspAudioFrame()) {
      break;
    }
    phaseStart = FastClockNow();
    {
      Sm3dlNativeGame::ScopedNativeBackgroundBlockQuantum quantumScope(dspBgQuantum);
      processResult = RunUntilGuestWait(
          process, launch.WholeAotBlockBudget, nullptr, nullptr,
          capDspSecondary ? &dspSecondaryDeadline : nullptr,
          true, dspForegroundDeadlinePtr);
      if (gForegroundSpinYielded) {
        refreshAuxForegroundSpinYielded = true;
      }
    }
    const double dspGuestSeconds = FastSecondsSince(phaseStart);
    phaseTiming.GuestSeconds += dspGuestSeconds;
    refreshAuxGuestSeconds += dspGuestSeconds;
    RequireRunnableGuest(processResult);
  }
  if (recordDspDiagnostics) {
    for (const int16_t sample : audioSamples) {
      const int32_t magnitude = std::abs(static_cast<int32_t>(sample));
      dspStats.PeakMagnitude = std::max(dspStats.PeakMagnitude, magnitude);
      dspStats.NonzeroSamples += sample != 0 ? 1U : 0U;
      const uint16_t bits = static_cast<uint16_t>(sample);
      dspStats.PcmFnv1a64 ^= static_cast<uint8_t>(bits);
      dspStats.PcmFnv1a64 *= 1099511628211ULL;
      dspStats.PcmFnv1a64 ^= static_cast<uint8_t>(bits >> 8U);
      dspStats.PcmFnv1a64 *= 1099511628211ULL;
    }
  }
  dspStats.SamplesMixed += audioSamples.size() / 2U;
  if (!launch.AudioPcmDumpPath.empty()) {
    pcmDumpSamples.insert(pcmDumpSamples.end(), audioSamples.begin(),
                          audioSamples.end());
  }
  if (hostAudioStream != nullptr && !audioSamples.empty()) {
    // Stretch, resampling and the device queue run on the audio worker.
    const auto audioOutputStart = FastClockNow();
    hostAudioStream->Submit(audioSamples);
    phaseTiming.AudioOutputSeconds += FastSecondsSince(audioOutputStart);
  } else if (hostAudioStream == nullptr && !launch.DisableAudio &&
             audioPlayer != nullptr && audioPlayer->IsInitialized() &&
             !audioSamples.empty()) {
    const auto audioOutputStart = FastClockNow();
    CpuProbe::Scope cpuAudio(CpuProbe::Phase::AudioOutput);
    const int32_t bufferedBefore = audioPlayer->Buffered();
    const std::vector<int16_t> *outputSamples = &audioSamples;
    if (hostAudioResampler.has_value()) {
      // Keep the host queue at its target by nudging the conversion ratio
      // (at most 0.5%, a few cents) instead of letting rate mismatch end in
      // underruns or dropped chunks.
      const double target =
          std::max<double>(audioPlayer->GetDesiredBuffered(), 1.0);
      hostAudioQueueEstimate =
          hostAudioQueueEstimate < 0.0
              ? static_cast<double>(bufferedBefore)
              : hostAudioQueueEstimate +
                    0.05 * (static_cast<double>(bufferedBefore) -
                            hostAudioQueueEstimate);
      hostAudioResampler->SetRateAdjustment(std::clamp(
          (hostAudioQueueEstimate - target) / target * 0.01, -0.005, 0.005));
      hostAudioResampled.clear();
      hostAudioResampler->Process(audioSamples, hostAudioResampled);
      outputSamples = &hostAudioResampled;
    }
    if (!outputSamples->empty()) {
      const int32_t volumePct = Sm3dlNativeGame::HostAudioVolumePercent();
      const bool hasUiSfx = StarboardCtr::HasActiveUiSfx();
      if (volumePct < 100 || hasUiSfx) {
        if (outputSamples != &hostAudioResampled) {
          hostAudioResampled.assign(outputSamples->begin(), outputSamples->end());
          outputSamples = &hostAudioResampled;
        }
        if (volumePct < 100) {
          Sm3dlNativeGame::ScaleHostAudioSamples(
              hostAudioResampled.data(), hostAudioResampled.size(), volumePct);
        }
        if (hasUiSfx) {
          StarboardCtr::MixUiSfx(
              hostAudioResampled.data(), hostAudioResampled.size() / 2U,
              static_cast<uint32_t>(std::max(audioPlayer->GetSampleRate(), 1)),
              volumePct, Sm3dlNativeGame::HostAudioSfxVolumePercent());
        }
      }
      audioPlayer->Play(
          reinterpret_cast<const uint8_t *>(outputSamples->data()),
          outputSamples->size() * sizeof(int16_t));
    }
    audioOutputDiagnostics.Observe(
        frameCount, bufferedBefore, audioPlayer->Buffered(),
        outputSamples->size() / 2U, audioPlayer->GetDesiredBuffered());
    phaseTiming.AudioOutputSeconds += FastSecondsSince(audioOutputStart);
  }
}

// Drains pending PICA draws, completions, display transfers, and memory fills
// from submissionQueue into picaPresentationScheduler and flushes native
// dependencies (installing lazy GPU readbacks on backends that support them).
// Invoked both from RunGuestRefresh and synchronously on the guest thread from
// OnDeferredRawTextureCopy so a DisplayTransfer queued immediately behind a
// GPU-deferred TextureCopy observes the deferred readback range instead of
// stale zeroed guest RAM.
bool NativeA32WindowSession::DrainSubmittedPicaWork(
    std::string *errorOut, DrainSubmittedPicaWorkResult *resultOut) {
  if (resultOut != nullptr) {
    *resultOut = {};
  }
  if (drainingSubmittedPicaWork || !hostServicesStorage.has_value() ||
      !processStorage.has_value() || !submissionQueueStorage.has_value() ||
      !picaMemoryViewStorage.has_value() ||
      !picaSemanticTraceStorage.has_value() || apiPointer == nullptr) {
    return true;
  }
  struct ScopedDrainGuard {
    bool &Active;
    explicit ScopedDrainGuard(bool &active) noexcept : Active(active) {
      Active = true;
    }
    ~ScopedDrainGuard() noexcept { Active = false; }
  } drainGuard(drainingSubmittedPicaWork);

  auto &hostServices = *hostServicesStorage;
  auto &process = *processStorage;
  const auto &picaMemoryView = *picaMemoryViewStorage;
  auto &submissionQueue = *submissionQueueStorage;
  auto &picaSemanticTrace = *picaSemanticTraceStorage;

  const auto takeStart = FastClockNow();
  auto &draws = drainedDraws;
  auto &completions = drainedCompletions;
  auto &displayTransfers = drainedDisplayTransfers;
  auto &memoryFills = drainedMemoryFills;
  submissionQueue.TakePendingAll(draws, completions, displayTransfers,
                                 memoryFills);
  const void *activeHudTagSource = nullptr;
  uint64_t activeHudTagEpoch = 0U;
  if (singleScreenComposerStorage.has_value()) {
    activeHudTagSource = &*singleScreenComposerStorage;
    activeHudTagEpoch = singleScreenComposerStorage->HudTagEpoch();
  } else if (widescreenFilterStorage.has_value()) {
    activeHudTagSource = &*widescreenFilterStorage;
    activeHudTagEpoch = widescreenFilterStorage->HudTagEpoch();
  }
  if (hudTagSourcePtr != activeHudTagSource ||
      hudTagSourceEpoch != activeHudTagEpoch) {
    hudTagSourcePtr = activeHudTagSource;
    hudTagSourceEpoch = activeHudTagEpoch;
    hudTagConsumedOrdinal = 0U;
    pendingHudTags.clear();
  }
  if (!draws.empty()) {
    if (singleScreenComposerStorage.has_value()) {
      singleScreenComposerStorage->TakeHudViewportTags(pendingHudTags);
    } else if (widescreenFilterStorage.has_value()) {
      widescreenFilterStorage->TakeHudViewportTags(pendingHudTags);
    }
  }
  phaseTiming.PicaSubmitDeliverSeconds += FastSecondsSince(takeStart);
  if (draws.empty() && completions.empty() && displayTransfers.empty() &&
      memoryFills.empty()) {
    return true;
  }

  ++picaStats.PicaDrainPassCount;
  if (activeGuestRefreshDrainTracking) {
    ++activeRefreshDrainPasses;
    activeRefreshHadNativeDraws = activeRefreshHadNativeDraws || !draws.empty();
    activeRefreshTraceDraws += draws.size();
    activeRefreshTraceTransfers += displayTransfers.size();
    activeRefreshTraceFills += memoryFills.size();
  }
#if defined(__SWITCH__)
  // Restore normal GPU clocks before submitting any native draws after cold boot
  // or a dark loading screen (76.8 MHz GPU can push even 1-8 draw transitions
  // past 17-20 ms on Switch). Outside a genuine opaque blackout curtain, always
  // release gameplay FastLoad immediately.
  const size_t trackedDraws =
      activeGuestRefreshDrainTracking ? activeRefreshTraceDraws : draws.size();
  const bool genuineOpaqueBlackout =
      Fast::Deko3dOpaqueBlackoutActive() || hostServices.LcdForceBlack();
  if (trackedDraws > 0U) {
    Sm3dlNativeGame::EndSwitchBootFastLoad();
  }
  if (loadCpuBoostApplied &&
      (!genuineOpaqueBlackout ||
       loadCpuBoost.ShouldReleaseForTrackedDraws(trackedDraws, genuineOpaqueBlackout))) {
    (void)loadCpuBoost.Observe(false);
    Sm3dlNativeGame::ReleaseSwitchFastLoadBoost();
    loadCpuBoostApplied = false;
    ++loadCpuBoostSwitches;
  }
#endif
  constexpr bool suppressTopScreenFrontendBackdrop = false;
  bool signaledPicaCompletion = false;
  size_t completionIndex = 0;
  size_t memoryFillIndex = 0;
  size_t displayTransferIndex = 0;
  const auto failDrain = [&](std::string message) -> bool {
    if (errorOut != nullptr) {
      *errorOut = std::move(message);
    }
    return false;
  };
  const auto submitMemoryFill =
      [&](const Sm3dlNativeGame::Sm3dlPicaMemoryFillSubmission &fill) -> bool {
    picaSemanticTrace.RecordMemoryFill(presentationFrameCount, frameCount,
                                       fill);
    picaPresentationScheduler.Capture(fill);
    if (fill.CompletionId != 0U) {
      if (!fill.Interrupt.has_value() ||
          !hostServices.SignalPicaInterrupt(process.Memory(),
                                            *fill.Interrupt)) {
        return failDrain("native PICA memory fill completion "
                         "could not enter the GSP relay queue");
      }
      if (*fill.Interrupt == Sm3dlNativeGame::Sm3dlPicaInterruptId::P3d) {
        ++picaStats.CompletedP3dCount;
      } else if (*fill.Interrupt ==
                 Sm3dlNativeGame::Sm3dlPicaInterruptId::Ppf) {
        ++picaStats.CompletedPpfCount;
      }
      ++picaStats.RecordedCompletionCount;
      signaledPicaCompletion = true;
    }
    return true;
  };
  const auto submitDisplayTransfer =
      [&](const Sm3dlNativeGame::Sm3dlPicaDisplayTransferSubmission &transfer)
      -> bool {
    const auto topFramebuffer = hostServices.TopFramebuffer();
    const bool selectedForTop =
        topFramebuffer.has_value() &&
        (Sm3dlNativeGame::Sm3dlPicaDisplayTransferCovers(
             transfer.Transfer, topFramebuffer->AddressLeft) ||
         Sm3dlNativeGame::Sm3dlPicaDisplayTransferCovers(
             transfer.Transfer, topFramebuffer->AddressRight));
    picaSemanticTrace.RecordDisplayTransfer(
        presentationFrameCount, frameCount, transfer, selectedForTop,
        suppressTopScreenFrontendBackdrop);
    if (launch.ExtendedDiagnostics) {
      if (displayTransferEvents.size() == 64U) {
        displayTransferEvents.erase(displayTransferEvents.begin());
      }
      displayTransferEvents.push_back({
          {"input_address", transfer.Transfer.InputAddress},
          {"output_address", transfer.Transfer.OutputAddress},
          {"input_physical_address", transfer.InputPhysicalAddress},
          {"output_physical_address", transfer.OutputPhysicalAddress},
          {"input_size", transfer.Transfer.InputSize},
          {"output_size", transfer.Transfer.OutputSize},
          {"flags", transfer.Transfer.Flags},
          {"texture_copy_bytes", transfer.Transfer.TextureCopyBytes},
          {"after_draw_submission_id", transfer.AfterDrawSubmissionId},
          {"signals_guest_interrupt", transfer.SignalInterrupt},
          {"selected_for_top_at_submission", selectedForTop},
          {"topscreen_frontend_backdrop_suppression_active",
           suppressTopScreenFrontendBackdrop},
      });
      if (transfer.Transfer.TextureCopyBytes != 0U) {
        // Same span the backend writes: byte count plus the per-row
        // gap, so every byte the copy materializes is inside the
        // watch. For a raw copy OutputSize carries the native
        // width/height pair in 16-byte units (see the bridge).
        const uint32_t copySize = transfer.Transfer.TextureCopyBytes & ~15U;
        const uint32_t copyGap = (transfer.Transfer.OutputSize >> 16U) * 16U;
        const uint32_t copyWidth =
            copyGap == 0U ? copySize
                          : (transfer.Transfer.OutputSize & 0xFFFFU) * 16U;
        if (copySize != 0U && copyWidth != 0U) {
          const uint64_t copyEnd =
              uint64_t{transfer.OutputPhysicalAddress} + copySize +
              uint64_t{(copySize - 1U) / copyWidth} * copyGap;
          const auto copySpan = static_cast<size_t>(
              std::min<uint64_t>(copyEnd, uint64_t{1} << 32) -
              transfer.OutputPhysicalAddress);
          // The memory object is indexed by guest addresses: the
          // transfer names a physical destination, so it has to be
          // translated before anything can be trapped. A span that
          // does not translate is skipped rather than watched at the
          // wrong address.
          const auto watchGuest =
              picaMemoryView.Translate(transfer.OutputPhysicalAddress, copySpan);
          if (watchGuest.has_value()) {
            const std::pair<uint32_t, uint32_t> watched{
                *watchGuest, *watchGuest + static_cast<uint32_t>(copySpan)};
            if (std::find(rawCopyWatchRanges.begin(), rawCopyWatchRanges.end(),
                          watched) == rawCopyWatchRanges.end()) {
              rawCopyWatchRanges.push_back(watched);
              process.Memory().SetRangeWatch(rawCopyWatchRanges);
            } else if (!process.Memory().RangeWatchActive()) {
              process.Memory().SetRangeWatch(rawCopyWatchRanges);
            }
          }
        }
      }
    }
    const bool directLazyRawCopy =
        skipNativeReplay && apiPointer != nullptr &&
        !apiPointer->PicaNativeNamespaceObservable() &&
        (transfer.Transfer.TextureCopyBytes != 0U ||
         !transfer.InputCopyReferences.empty());
    if (directLazyRawCopy) {
      if (apiPointer->SupportsPicaRawCopyReadback()) {
        ArmLazyRawCopyReadback(transfer);
      }
      // Capture with SignalInterrupt cleared so FlushNativeDependencies never
      // re-signals PPF; signal PPF right here in strict CompletionId FIFO order.
      auto captured = transfer;
      captured.SignalInterrupt = false;
      picaPresentationScheduler.Capture(captured);
      if (transfer.SignalInterrupt) {
        if (!hostServices.SignalPicaInterrupt(
                process.Memory(), Sm3dlNativeGame::Sm3dlPicaInterruptId::Ppf)) {
          return failDrain("native PICA raw copy completion could not "
                           "enter the GSP relay queue");
        }
        ++picaStats.CompletedPpfCount;
        ++picaStats.RecordedCompletionCount;
        signaledPicaCompletion = true;
      }
    } else {
      auto captured = transfer;
      if (transfer.SignalInterrupt && transfer.Transfer.TextureCopyBytes == 0U &&
          !transfer.InputCopyReferences.empty()) {
        captured.SignalInterrupt = false;
      }
      picaPresentationScheduler.Capture(captured);
      if (transfer.SignalInterrupt && transfer.Transfer.TextureCopyBytes == 0U) {
        if (!hostServices.SignalPicaInterrupt(
                process.Memory(), Sm3dlNativeGame::Sm3dlPicaInterruptId::Ppf)) {
          return failDrain("native PICA display transfer completion could not "
                           "enter the GSP relay queue");
        }
        ++picaStats.CompletedPpfCount;
        ++picaStats.RecordedCompletionCount;
        signaledPicaCompletion = true;
      }
    }
    displayTransfersByOutput[transfer.Transfer.OutputAddress] = transfer;
    ++picaStats.DisplayTransferCount;
    return true;
  };
  const auto signalDrawCompletion =
      [&](const Sm3dlNativeGame::Sm3dlPicaCompletionSubmission &completion)
      -> bool {
    if (!hostServices.SignalPicaInterrupt(process.Memory(),
                                          completion.Interrupt)) {
      return failDrain("native PICA draw completion could not "
                       "enter the GSP relay queue");
    }
    if (completion.Interrupt == Sm3dlNativeGame::Sm3dlPicaInterruptId::P3d) {
      ++picaStats.CompletedP3dCount;
    } else if (completion.Interrupt ==
               Sm3dlNativeGame::Sm3dlPicaInterruptId::Ppf) {
      ++picaStats.CompletedPpfCount;
    }
    ++picaStats.RecordedCompletionCount;
    signaledPicaCompletion = true;
    return true;
  };
  // Merge-drain completions, display transfers, and memory fills that belong
  // at or before a given draw boundary in strict ascending CompletionId /
  // OrderCompletionId order so queued 0-draw P3D, suppressed PPF, deferred
  // display-transfer PPF, and PSC0/PSC1 memory-fill interrupts always reach
  // the guest in exact GSP submission FIFO order.
  const auto drainOrderedBoundary =
      [&](uint64_t upToDrawId, uint64_t maxFillBeforeDrawId,
          const auto &onBeforeFirstEvent) -> bool {
    bool paused = false;
    for (;;) {
      const bool hasComp =
          completionIndex < completions.size() &&
          completions[completionIndex].AfterDrawSubmissionId <= upToDrawId;
      const bool hasXfer =
          displayTransferIndex < displayTransfers.size() &&
          displayTransfers[displayTransferIndex].AfterDrawSubmissionId <=
              upToDrawId;
      const bool hasFill =
          memoryFillIndex < memoryFills.size() &&
          memoryFills[memoryFillIndex].BeforeDrawSubmissionId <=
              maxFillBeforeDrawId;
      if (!hasComp && !hasXfer && !hasFill) {
        return true;
      }
      if (!paused) {
        onBeforeFirstEvent();
        paused = true;
      }
      const uint64_t compKey =
          hasComp ? completions[completionIndex].Id : UINT64_MAX;
      const uint64_t xferKey =
          hasXfer ? displayTransfers[displayTransferIndex].CompletionId
                  : UINT64_MAX;
      const uint64_t fillKey =
          hasFill ? memoryFills[memoryFillIndex].OrderCompletionId
                  : UINT64_MAX;
      // OrderCompletionId is captured from mNextCompletionId before advancing,
      // so a fill ordered before completion/transfer C has fillKey <= C.Id,
      // while a fill ordered after C has fillKey > C.Id.
      if (hasFill && fillKey <= compKey && fillKey <= xferKey) {
        if (!submitMemoryFill(memoryFills[memoryFillIndex++])) {
          return false;
        }
      } else if (hasComp && (!hasXfer || compKey <= xferKey)) {
        if (!signalDrawCompletion(completions[completionIndex++])) {
          return false;
        }
      } else {
        if (!submitDisplayTransfer(displayTransfers[displayTransferIndex++])) {
          return false;
        }
      }
    }
  };
  // A command list that submitted no draw of its own (a pass the
  // single-screen composer or right-eye skip dropped, or a list of state only)
  // completes after a draw of an earlier batch: drain all boundary work up to
  // lastSubmittedDrawId (and fills before lastSubmittedDrawId + 1) in strict
  // FIFO completion order. Guard against pre-e3fa3b25 / legacy savestate
  // restores where lastSubmittedDrawId may trail mNextSubmissionId - 1.
  uint64_t initialBoundaryDrawId = lastSubmittedDrawId;
  if (!completions.empty() || !displayTransfers.empty()) {
    uint64_t maxQueuedAfterDrawId = 0U;
    for (const auto &completion : completions) {
      maxQueuedAfterDrawId =
          std::max(maxQueuedAfterDrawId, completion.AfterDrawSubmissionId);
    }
    for (const auto &transfer : displayTransfers) {
      maxQueuedAfterDrawId =
          std::max(maxQueuedAfterDrawId, transfer.AfterDrawSubmissionId);
    }
    const uint64_t firstBatchDrawId = draws.empty() ? 0U : draws.front().Id;
    if (maxQueuedAfterDrawId > lastSubmittedDrawId &&
        (firstBatchDrawId > 1U || firstBatchDrawId == 0U)) {
      const uint64_t queueLastDrawId =
          firstBatchDrawId == 0U ? submissionQueue.LastSubmittedDrawId() : 0U;
      const auto boundaryPlan =
          Sm3dlNativeGame::PlanSm3dlPicaInitialDrainBoundary(
              lastSubmittedDrawId, firstBatchDrawId, queueLastDrawId,
              maxQueuedAfterDrawId);
      initialBoundaryDrawId = boundaryPlan.InitialBoundaryDrawId;
      lastSubmittedDrawId = boundaryPlan.AdvancedLastSubmittedDrawId;
    }
  }
  if (!drainOrderedBoundary(initialBoundaryDrawId, initialBoundaryDrawId + 1U,
                            [] {})) {
    return false;
  }
  // Deferred planning: each draw enters the accumulator as a placeholder
  // (identity and decoded state only) and its plan is built off this
  // thread from the same immutable submission snapshot. Diagnostics that
  // read the plan here (semantic trace, extended diagnostics) keep the
  // serial build.
  std::shared_ptr<Sm3dlNativeGame::Sm3dlPicaDeferredPlanBatch> deferredPlans;
  if (picaPlanBuilder.Deferred() && !draws.empty() &&
      !launch.ExtendedDiagnostics && !picaSemanticTrace.Enabled()) {
    // Swaps vectors with a recycled batch: `draws` comes back empty with
    // capacity for the submission queue to fill next; nothing is copied
    // or allocated per pass.
    deferredPlans = picaPlanBuilder.BeginBatch(draws);
  }
  auto &drawList =
      deferredPlans != nullptr ? deferredPlans->Submissions : draws;
  const bool batchPlanTimed =
      deferredPlans != nullptr && offload.Plan && !drawList.empty();
  FastClockStamp batchPlanStart{};
  bool batchPlanSpanActive = false;
  const auto pauseBatchPlanTimer = [&] {
    if (batchPlanSpanActive) {
      phaseTiming.PicaPlanSeconds += FastSecondsSince(batchPlanStart);
      batchPlanSpanActive = false;
    }
  };
  for (size_t drawIndex = 0; drawIndex < drawList.size(); ++drawIndex) {
    auto &draw = drawList[drawIndex];
    Sm3dlNativeGame::Sm3dlPicaHudViewportLinear drawHudLinear{};
    if (hudTagSourcePtr != nullptr) {
      const uint64_t ordinal = hudTagConsumedOrdinal++;
      while (!pendingHudTags.empty() &&
             (pendingHudTags.front().Epoch != hudTagSourceEpoch ||
              pendingHudTags.front().DrawOrdinal < ordinal)) {
        pendingHudTags.pop_front();
      }
      if (!pendingHudTags.empty() &&
          pendingHudTags.front().Epoch == hudTagSourceEpoch &&
          pendingHudTags.front().DrawOrdinal == ordinal) {
        const auto &tag = pendingHudTags.front();
        if (tag.ExpectedViewport.CornerX == draw.State.Viewport.CornerX &&
            tag.ExpectedViewport.CornerY == draw.State.Viewport.CornerY &&
            tag.ExpectedViewport.HalfWidth == draw.State.Viewport.HalfWidth &&
            tag.ExpectedViewport.HalfHeight ==
                draw.State.Viewport.HalfHeight) {
          drawHudLinear.Active = tag.Linear.Active;
          drawHudLinear.Hideable = tag.Linear.Hideable;
          drawHudLinear.MaxScale = tag.Linear.MaxScale;
          drawHudLinear.RefHalfWidth = tag.Linear.RefHalfWidth;
          drawHudLinear.RefHalfHeight = tag.Linear.RefHalfHeight;
          drawHudLinear.RefCornerX = tag.Linear.RefCornerX;
          drawHudLinear.RefCornerY = tag.Linear.RefCornerY;
          drawHudLinear.SlopeHalfWidth = tag.Linear.SlopeHalfWidth;
          drawHudLinear.SlopeHalfHeight = tag.Linear.SlopeHalfHeight;
          drawHudLinear.SlopeCornerX = tag.Linear.SlopeCornerX;
          drawHudLinear.SlopeCornerY = tag.Linear.SlopeCornerY;
        }
        pendingHudTags.pop_front();
      }
    }
    if (memoryFillIndex < memoryFills.size() &&
        memoryFills[memoryFillIndex].BeforeDrawSubmissionId <= draw.Id) {
      pauseBatchPlanTimer();
      do {
        if (!submitMemoryFill(memoryFills[memoryFillIndex++])) {
          return false;
        }
      } while (memoryFillIndex < memoryFills.size() &&
               memoryFills[memoryFillIndex].BeforeDrawSubmissionId <= draw.Id);
    }
    constexpr bool usesCommonBackground = false;
    constexpr bool isOpaqueTargetInitialization = false;
    constexpr bool suppressNativeFrontendBackdropDraw = false;
    if (deferredPlans != nullptr && offload.Plan) {
      // config/offload_plan: the placeholder is written where the
      // accumulator keeps it; no plan is built, moved or copied here.
      // Batch the steady_clock read across contiguous placeholder draws
      // instead of reading the clock twice per draw on Core 0.
      if (!batchPlanSpanActive) {
        batchPlanStart = FastClockNow();
        batchPlanSpanActive = true;
      }
      if (!suppressNativeFrontendBackdropDraw) {
        auto &capturedPlan = picaPresentationScheduler.CaptureInPlace();
        picaPlanBuilder.FillDeferredPlan(deferredPlans, drawIndex,
                                         capturedPlan);
        capturedPlan.HudViewportLinear = drawHudLinear;
      }
      if (suppressNativeFrontendBackdropDraw) {
        picaStats.NativeMenuBackdropDrawOmissionCount +=
            usesCommonBackground ? 1U : 0U;
        picaStats.NativeMenuClearDrawOmissionCount +=
            isOpaqueTargetInitialization ? 1U : 0U;
      }
    } else {
      Sm3dlNativeGame::Sm3dlPicaVulkanDrawPlan plan;
      auto drawPhaseStart = FastClockNow();
      if (deferredPlans != nullptr) {
        if (!suppressNativeFrontendBackdropDraw) {
          plan = picaPlanBuilder.MakeDeferredPlan(deferredPlans, drawIndex);
        }
      } else if (!picaPlanBuilder.Build(draw, plan, &error)) {
        return failDrain("native PICA Vulkan plan failed: " + error);
      }
      plan.HudViewportLinear = drawHudLinear;
      phaseTiming.PicaPlanSeconds += FastSecondsSince(drawPhaseStart);
      if (deferredPlans == nullptr) {
        picaSemanticTrace.RecordDraw(
            presentationFrameCount, frameCount, draw, plan,
            suppressNativeFrontendBackdropDraw, usesCommonBackground,
            isOpaqueTargetInitialization);
      }
      if (suppressNativeFrontendBackdropDraw) {
        picaStats.NativeMenuBackdropDrawOmissionCount +=
            usesCommonBackground ? 1U : 0U;
        picaStats.NativeMenuClearDrawOmissionCount +=
            isOpaqueTargetInitialization ? 1U : 0U;
      }
      if (launch.ExtendedDiagnostics) {
        drawPhaseStart = FastClockNow();
        if (drawEvents.size() == 128U) {
          drawEvents.erase(drawEvents.begin());
        }
        nlohmann::json textures = nlohmann::json::array();
        for (size_t slot = 0; slot < draw.State.Textures.size(); ++slot) {
          const auto &texture = draw.State.Textures[slot];
          if (!texture.Enabled) {
            continue;
          }
          const auto planTexture = std::find_if(
              plan.Textures.begin(), plan.Textures.end(),
              [slot](const auto &candidate) { return candidate.Slot == slot; });
          const std::span<const uint8_t> nativeBytes =
              planTexture != plan.Textures.end()
                  ? std::span<const uint8_t>(planTexture->NativeBytes)
                  : std::span<const uint8_t>();
          textures.push_back({
              {"slot", slot},
              {"width", texture.Width},
              {"height", texture.Height},
              {"physical_address", texture.PhysicalAddress},
              {"format", texture.Format},
              {"type", texture.Type},
              {"native_byte_count", nativeBytes.size()},
              {"native_byte_hash", HashDiagnosticBytes(nativeBytes)},
              {"native_nonzero_bytes",
               std::count_if(
                   nativeBytes.begin(), nativeBytes.end(),
                   [](const uint8_t byte) { return byte != 0U; })},
          });
        }
        nlohmann::json vertexBindings = nlohmann::json::array();
        for (const auto &binding : plan.VertexBindings) {
          constexpr size_t kDiagnosticByteLimit = 256U;
          const auto bindingBytes = binding.ResolvedBytes();
          const size_t byteCount =
              std::min(bindingBytes.size(), kDiagnosticByteLimit);
          vertexBindings.push_back({
              {"binding", binding.Binding},
              {"byte_stride", binding.ByteStride},
              {"per_instance",
               binding.InputRate ==
                   Sm3dlNativeGame::Sm3dlPicaVertexInputRate::PerInstance},
              {"byte_count", bindingBytes.size()},
              {"prefix_bytes",
               std::vector<uint8_t>(bindingBytes.begin(),
                                    bindingBytes.begin() + byteCount)},
          });
        }
        nlohmann::json defaultAttributes = nlohmann::json::array();
        for (size_t attributeIndex = 0;
             attributeIndex < draw.State.VertexInput.AttributeCount;
             ++attributeIndex) {
          if (!draw.State.VertexInput.Attributes[attributeIndex].Default) {
            continue;
          }
          defaultAttributes.push_back({
              {"attribute", attributeIndex},
              {"input_register",
               draw.State.ShaderInterface
                   .InputRegisterByAttribute[attributeIndex]},
              {"value", draw.Packet.DefaultAttributes[attributeIndex]},
          });
        }
        const auto &drawRegisters = draw.Packet.Registers;
        constexpr std::array<uint16_t, 6> kTevStageRegisters{
            0x0C0U, 0x0C8U, 0x0D0U, 0x0D8U, 0x0F0U, 0x0F8U};
        nlohmann::json tevStages = nlohmann::json::array();
        for (const uint16_t base : kTevStageRegisters) {
          tevStages.push_back({
              {"base_register", base},
              {"sources", drawRegisters[base]},
              {"modifiers", drawRegisters[base + 1U]},
              {"operations", drawRegisters[base + 2U]},
              {"constant", drawRegisters[base + 3U]},
              {"scales", drawRegisters[base + 4U]},
          });
        }
        drawEvents.push_back({
            {"frame", frameCount},
            {"submission_id", draw.Id},
            {"command_list_address", draw.Packet.CommandListAddress},
            {"command_list_offset_words", draw.Packet.CommandListOffsetWords},
            {"topscreen_frontend_backdrop_suppressed",
             suppressNativeFrontendBackdropDraw},
            {"native_frontend_background_texture", usesCommonBackground},
            {"native_frontend_target_initialization",
             isOpaqueTargetInitialization},
            {"vertex_count", draw.State.VertexInput.VertexCount},
            {"vertex_offset", draw.State.VertexInput.VertexOffset},
            {"minimum_vertex_index", draw.MinimumVertexIndex},
            {"maximum_vertex_index", draw.MaximumVertexIndex},
            {"indexed", draw.State.VertexInput.Indexed},
            {"indices_are_16_bit", draw.State.VertexInput.IndicesAre16Bit},
            {"attribute_count", draw.State.VertexInput.AttributeCount},
            {"vulkan_base_vertex", plan.BaseVertex},
            {"vulkan_vertex_bindings", plan.VertexBindings.size()},
            {"vertex_shader_key", plan.VertexShader.StateKey},
            {"fragment_shader_key", plan.FragmentShader.StateKey},
            {"vertex_shader_source",
             std::string(plan.ResolvedVertexShaderSource())},
            {"fragment_shader_source",
             std::string(plan.ResolvedFragmentShaderSource())},
            {"vertex_uniform_floats", plan.VertexShader.Uniforms.Floats},
            {"shader_output_mask", draw.State.ShaderInterface.OutputMask},
            {"shader_output_total", drawRegisters[0x04FU] & 7U},
            {"geometry_shader_enabled",
             draw.State.ShaderInterface.GeometryShaderEnabled},
            {"geometry_shader_mode", drawRegisters[0x229U] & 3U},
            {"shader_output_maps",
             {drawRegisters[0x050U], drawRegisters[0x051U],
              drawRegisters[0x052U], drawRegisters[0x053U],
              drawRegisters[0x054U], drawRegisters[0x055U],
              drawRegisters[0x056U]}},
            {"framebuffer",
             {{"color_address", draw.State.Framebuffer.ColorPhysicalAddress},
              {"depth_address", draw.State.Framebuffer.DepthPhysicalAddress},
              {"width", draw.State.Framebuffer.Width},
              {"height", draw.State.Framebuffer.Height},
              {"color_format", draw.State.Framebuffer.ColorFormat},
              {"depth_format", draw.State.Framebuffer.DepthFormat},
              {"flipped", draw.State.Framebuffer.Flipped}}},
            {"viewport",
             {{"half_width", draw.State.Viewport.HalfWidth},
              {"half_height", draw.State.Viewport.HalfHeight},
              {"depth_range", draw.State.Viewport.DepthRange},
              {"near_plane", draw.State.Viewport.NearPlane},
              {"z_buffering", draw.State.Viewport.ZBuffering},
              {"corner_x", draw.State.Viewport.CornerX},
              {"corner_y", draw.State.Viewport.CornerY}}},
            {"scissor",
             {{"mode", static_cast<uint32_t>(draw.State.Scissor.Mode)},
              {"x1", draw.State.Scissor.X1},
              {"y1", draw.State.Scissor.Y1},
              {"x2", draw.State.Scissor.X2},
              {"y2", draw.State.Scissor.Y2}}},
            {"topology", static_cast<uint32_t>(draw.State.Topology)},
            {"cull_mode", static_cast<uint32_t>(draw.State.CullMode)},
            {"output_merger",
             {{"fragment_operation_mode",
               plan.State.OutputMerger.FragmentOperationMode},
              {"color_write_mask", plan.State.OutputMerger.ColorWriteMask},
              {"logic_operation",
               static_cast<uint32_t>(plan.State.OutputMerger.LogicOperation)},
              {"blend_enabled", plan.State.OutputMerger.Blend.Enabled},
              {"blend_color_equation",
               static_cast<uint32_t>(
                   plan.State.OutputMerger.Blend.ColorEquation)},
              {"blend_source_color",
               static_cast<uint32_t>(
                   plan.State.OutputMerger.Blend.SourceColor)},
              {"blend_destination_color",
               static_cast<uint32_t>(
                   plan.State.OutputMerger.Blend.DestinationColor)},
              {"depth_test_enabled", plan.State.OutputMerger.Depth.TestEnabled},
              {"depth_write_enabled",
               plan.State.OutputMerger.Depth.WriteEnabled},
              {"depth_compare",
               static_cast<uint32_t>(plan.State.OutputMerger.Depth.Compare)}}},
            {"textures", std::move(textures)},
            {"vertex_bindings", std::move(vertexBindings)},
            {"default_attributes", std::move(defaultAttributes)},
            {"tev_stages", std::move(tevStages)},
            {"combiner_buffer_color", drawRegisters[0x0FDU]},
        });
        phaseTiming.PicaDiagnosticsSeconds += FastSecondsSince(drawPhaseStart);
      }
      if (!suppressNativeFrontendBackdropDraw) {
        picaPresentationScheduler.Capture(std::move(plan));
      }
    }
    lastSubmittedDrawId = draw.Id;
    if (!drainOrderedBoundary(draw.Id, draw.Id + 1U, pauseBatchPlanTimer)) {
      return false;
    }
    ++picaStats.DrawCount;
  }
  if (batchPlanTimed) {
    pauseBatchPlanTimer();
  }
  // From here on the submissions belong to the plan builder.
  picaPlanBuilder.Publish(std::move(deferredPlans));
  if (completionIndex != completions.size()) {
    return failDrain("native PICA completion did not match a submitted draw");
  }
  while (memoryFillIndex < memoryFills.size()) {
    if (!submitMemoryFill(memoryFills[memoryFillIndex++])) {
      return false;
    }
  }
  if (displayTransferIndex != displayTransfers.size()) {
    return failDrain(
        "native PICA display transfer did not match a submitted draw");
  }
  {
    const auto flushStart = FastClockNow();
    try {
      signaledPicaCompletion =
          FlushNativeDependencies() || signaledPicaCompletion;
    } catch (const std::exception &exception) {
      phaseTiming.PicaSubmitDeliverSeconds += FastSecondsSince(flushStart);
      return failDrain(exception.what());
    }
    phaseTiming.PicaSubmitDeliverSeconds += FastSecondsSince(flushStart);
  }
  if (resultOut != nullptr) {
    resultOut->HadWork = true;
    resultOut->SignaledPicaCompletion = signaledPicaCompletion;
  }
  return true;
}

// Runs the guest until it waits and drains the PICA work it submitted during the refresh.
void NativeA32WindowSession::RunGuestRefresh(
    FastClockStamp hostFrameGuestStart,
    bool loadBoostCatchingUp,
    bool pair30HzStep,
    const std::chrono::steady_clock::time_point *hostFrameGuestDeadline,
    bool blackoutLoadingActive) {
  auto &hostServices = *hostServicesStorage;
  auto &process = *processStorage;
  auto &submissionQueue = *submissionQueueStorage;
  // Half-step presents (sm3dl_native_half_step.h): this call finishes a
  // refresh that the previous pass paused in its first guest run, or it may
  // pause the one it starts.
  const bool resumingRefresh = std::exchange(guestRefreshInterrupted, false);
  const bool mayPauseRefresh =
      std::exchange(halfStepArmed, false) && !resumingRefresh;
  if (!resumingRefresh) {
    interruptedRefreshSeconds = 0.0;
    // PPF unblocks the current guest refresh, not the next presentation.
    // The dependency capture keeps its plans for the complete visual frame.
    (void)FlushNativeDependencies();
  }
  activeRefreshDrainPasses = 0;
  activeRefreshHadNativeDraws = false;
  activeRefreshTraceDraws = 0;
  activeRefreshTraceTransfers = 0;
  activeRefreshTraceFills = 0;
  struct ScopedRefreshDrainTracking {
    bool &Active;
    bool &PrevHeavy;
    bool &CurHadDraws;
    size_t &CurTraceDraws;
    ScopedRefreshDrainTracking(bool &active, bool &prevHeavy, bool &curHadDraws,
                               size_t &curTraceDraws) noexcept
        : Active(active), PrevHeavy(prevHeavy), CurHadDraws(curHadDraws),
          CurTraceDraws(curTraceDraws) {
      Active = true;
    }
    ~ScopedRefreshDrainTracking() noexcept {
      Active = false;
      PrevHeavy = CurHadDraws && CurTraceDraws > 16U;
    }
  } refreshDrainTracking(activeGuestRefreshDrainTracking,
                         previousRefreshHadHeavyDraws,
                         activeRefreshHadNativeDraws,
                         activeRefreshTraceDraws);
  // GX worker: the guest run also comes back when the worker has finished a
  // request, so that its completion reaches the guest while other guest
  // threads still have work, and the drain loop below goes on until the
  // guest waits, the worker has nothing left and nothing is pending.
  auto *const gxWorker =
      gxWorkerStorage.has_value() ? &*gxWorkerStorage : nullptr;
  const std::atomic<bool> *const gxAttention =
      gxWorker != nullptr ? &gxWorker->Attention() : nullptr;
  if (gxWorker != nullptr && !resumingRefresh) {
    // config/gx_hold_early (SM3DL_GX_HOLD_EARLY on the desktop; on unless
    // it starts with 0, turned by the comparison cycle's "gxhold" and the
    // settings menu): a hold after a raw texture copy ends after 30 refreshes without
    // a read of a deferred range instead of 240 (NativePicaGxWorker).
    static const bool gxHoldEarlyConfigured = [] {
#if defined(__SWITCH__)
      const std::string gxHoldPath =
          StarboardCtr::GetTitleHooks().Identity.SwitchConfigPath("gx_hold_early");
      if (std::FILE *file = std::fopen(gxHoldPath.c_str(), "rb")) {
        const int first = std::fgetc(file);
        std::fclose(file);
        return first != '0';
      }
      // On by default since 2026-11-29 (smoother world maps); 0 turns it off.
      return true;
#else
      const char *value = std::getenv("SM3DL_GX_HOLD_EARLY");
      return value == nullptr || value[0] != '0';
#endif
    }();
    const bool gxHoldEarly =
        gxHoldEarlyConfigured != Fast::PicaAbCycle::Toggled(Fast::PicaAbCycle::kGxHold);
    gxWorker->TickRefresh(Sm3dlNativeGame::NativeA32DeferredReadResolves(), gxHoldEarly);
  }
  // A foreground thread that spun ForegroundSpinSlices also ends the
  // guest's part of the refresh (gForegroundSpinYielded).
  const auto guestAtWaitBoundary = [&] {
    return processResult.Kind !=
               Sm3dlNativeGame::NativeA32ProcessRunKind::Yielded ||
           process.OnlyBackgroundThreadsReady() || gForegroundSpinYielded;
  };
  phaseStart = FastClockNow();
  const auto guestRefreshStart = phaseStart;
  std::optional<std::chrono::steady_clock::time_point> pauseRefreshAt;
  if (mayPauseRefresh) {
    if (const auto after = halfStepPresents.PauseAfterSeconds()) {
      pauseRefreshAt =
          std::chrono::steady_clock::now() +
          std::chrono::duration_cast<std::chrono::steady_clock::duration>(
              std::chrono::duration<double>(*after));
    }
  }
  // A run that may be paused does not come back for the GX worker: the
  // queue is first drained after the pause, so until then no draw of this
  // refresh has left it (the worker goes on with what it was given; the
  // completions it produces wait for the drain loop).
  const bool native60Hz = StarboardCtr::GetTitleHooks().Native60Hz;
  const bool capSecondaryThreads = native60Hz && loadBoost.Enabled();
  const auto makeSecondaryDeadline = [&](bool hasDraws) -> std::chrono::steady_clock::time_point {
    const double limitSec = loadBoost.EffectiveBudgetSeconds(hasDraws, false);
    const double elapsedSec = FastSecondsSince(hostFrameGuestStart);
    const double remainingSec = std::max(0.0, limitSec - elapsedSec);
    return std::chrono::steady_clock::now() +
           std::chrono::duration_cast<std::chrono::steady_clock::duration>(
               std::chrono::duration<double>(remainingSec));
  };
  const uint32_t foregroundResumeBackgroundQuantum =
      native60Hz
          ? Sm3dlNativeGame::NativeLoadBoost::kNative60HzForegroundResumeBackgroundQuantum
          : Sm3dlNativeGame::NativeLoadBoost::kActiveDrawForegroundResumeBackgroundQuantum;
  uint32_t refreshForegroundSlices = 0U;
  bool refreshHitForegroundWallCap = false;
  {
    const bool initialHasDraws =
        previousRefreshHadHeavyDraws ||
        (gxWorker != nullptr && (gxWorker->Busy() || gxWorker->FinishedPending())) ||
        !submissionQueue.PendingDraws().empty();
    const auto initialSecondaryDeadline =
        capSecondaryThreads ? makeSecondaryDeadline(initialHasDraws)
                            : std::chrono::steady_clock::time_point{};
    const bool allowForegroundSpinWallCap =
        !(widescreenFilterStorage.has_value() &&
          widescreenFilterStorage->HasWithheldUpperTransfer());
    Sm3dlNativeGame::ScopedNativeBackgroundBlockQuantum quantumScope(
        foregroundResumeBackgroundQuantum);
    processResult = RunUntilGuestWait(
        process, launch.WholeAotBlockBudget,
        pauseRefreshAt.has_value() ? nullptr : gxAttention,
        pauseRefreshAt.has_value() ? &*pauseRefreshAt : nullptr,
        (capSecondaryThreads && !pauseRefreshAt.has_value()) ? &initialSecondaryDeadline : nullptr,
        allowForegroundSpinWallCap,
        pauseRefreshAt.has_value() ? nullptr : hostFrameGuestDeadline,
        blackoutLoadingActive,
        &refreshForegroundSlices);
    if (gForegroundSpinYielded) {
      refreshHitForegroundWallCap = true;
    }
  }
  phaseTiming.GuestSeconds += FastSecondsSince(phaseStart);
  RequireRunnableGuest(processResult);
  if (pauseRefreshAt.has_value() && !guestAtWaitBoundary() &&
      std::chrono::steady_clock::now() >= *pauseRefreshAt) {
    // Paused before any of this refresh's draws left the queue: the pass
    // presents the in-between picture and the next pass finishes the
    // refresh (the first thing it does).
    guestRefreshInterrupted = true;
    interruptedRefreshSeconds = FastSecondsSince(guestRefreshStart);
    ++halfStepPauses;
    return;
  }

  phaseStart = FastClockNow();
  const auto picaSubmitStart = phaseStart;
  CpuProbe::Scope cpuQueue(CpuProbe::Phase::PicaQueue);
  // Load boost: while a low-priority guest thread (a loader) is still ready
  // and the refresh has time left, it gets more slices. The drain loop goes
  // on after each batch, so anything a woken foreground thread submits is
  // handled as in any other pass.
  bool refreshBoosted = false;
  unsigned boostSlices = 0;
  const auto boostLowPriorityThreads = [&]() -> bool {
    constexpr unsigned kSlicesPerBatch = 32U;
    bool ran = false;
    for (unsigned slice = 0; slice < kSlicesPerBatch; ++slice) {
      const bool lowPriorityReady =
          processResult.Kind ==
              Sm3dlNativeGame::NativeA32ProcessRunKind::Yielded &&
          (native60Hz ? process.OnlySecondaryThreadsReady()
                      : process.OnlyBackgroundThreadsReady());
      // During cold boot before preparation_done, or on lightweight loading
      // screens on native 60 Hz titles (<= 16 draws, e.g. animated boot/load
      // emblems that take < 1.5 ms on GPU), allow the full load-boost budget
      // and block quantum so boot and area-load screens finish rapidly.
      constexpr size_t kNative60HzLightLoadMaxDraws = 16U;
      const bool native60HzLightLoad =
          native60Hz && activeRefreshTraceDraws <= kNative60HzLightLoadMaxDraws;
      const bool boostHasDraws =
          (activeRefreshHadNativeDraws || (!native60Hz && previousRefreshHadHeavyDraws)) &&
          !native60HzLightLoad &&
          (!preparationScreenStorage.has_value() || preparationScreenStorage->Done());
      // On 30 Hz titles running a normal 2-refresh pair step (33.33 ms window),
      // dark 0-draw loading screens spend up to 20 ms draining background
      // loaders, while light animated loading cards (1..32 draws, e.g. World
      // Info) cap at 9 ms so 60 Hz presentation is not starved into 21-29 ms
      // hitches. Exclude non-step refreshes immediately after a heavy-draw
      // refresh (e.g. live World Map) so pre-stage SZS loads obey the active-draw cap.
      const bool pair30HzLightLoad =
          !native60Hz && pair30HzStep && !previousRefreshHadHeavyDraws &&
          (!boostHasDraws || activeRefreshTraceDraws <= 32U);
      const bool loadBoostHasDraws =
          pair30HzLightLoad ? (activeRefreshTraceDraws > 0U) : boostHasDraws;
      const double elapsedSec = FastSecondsSince(hostFrameGuestStart);
      if (!loadBoost.Allows(lowPriorityReady, elapsedSec,
                            loadBoostCatchingUp, loadBoostHasDraws,
                            pair30HzLightLoad)) {
        break;
      }
      const double limitSec =
          loadBoost.EffectiveBudgetSeconds(loadBoostHasDraws, pair30HzLightLoad);
      const double remainingSec = std::max(0.0, limitSec - elapsedSec);
      auto boostDeadline =
          std::chrono::steady_clock::now() +
          std::chrono::duration_cast<std::chrono::steady_clock::duration>(
              std::chrono::duration<double>(remainingSec));
      if (hostFrameGuestDeadline != nullptr && blackoutLoadingActive) {
        if (std::chrono::steady_clock::now() >= *hostFrameGuestDeadline) {
          break;
        }
        if (*hostFrameGuestDeadline < boostDeadline) {
          boostDeadline = *hostFrameGuestDeadline;
        }
      }
      const uint32_t boostBlockBudget = loadBoost.SliceBlockBudget(
          launch.WholeAotBlockBudget, loadBoostHasDraws, native60Hz,
          pair30HzLightLoad);
      const uint32_t boostQuantum =
          (!boostHasDraws || pair30HzLightLoad)
              ? Sm3dlNativeGame::NativeLoadBoost::kZeroDrawLoadBackgroundBlockQuantum
              : (native60Hz
                     ? Sm3dlNativeGame::NativeLoadBoost::kNative60HzActiveDrawBlockBudget
                     : Sm3dlNativeGame::NativeLoadBoost::kActiveDrawBlockBudget);
      const auto sliceStart = FastClockNow();
      {
        Sm3dlNativeGame::ScopedNativeBackgroundBlockQuantum quantumScope(
            boostQuantum);
        Sm3dlNativeGame::ScopedNativeSecondaryBlockQuantum secondaryScope(
            native60Hz ? boostQuantum : 0U);
        processResult = RunUntilGuestWait(
            process, boostBlockBudget, gxAttention, &boostDeadline);
      }
      const double boostSliceSeconds = FastSecondsSince(sliceStart);
      phaseTiming.GuestSeconds += boostSliceSeconds;
      phaseTiming.GuestInsidePicaSubmitSeconds += boostSliceSeconds;
      phaseTiming.PicaSubmitBoostSeconds += boostSliceSeconds;
      RequireRunnableGuest(processResult);
      ran = true;
      ++boostSlices;
    }
    refreshBoosted = refreshBoosted || ran;
    return ran;
  };
  const auto resumeGuestForGxWorker = [&] {
    const auto resumeStart = FastClockNow();
    constexpr size_t kNative60HzLightLoadMaxDraws = 16U;
    const bool hasDrawsNow =
        (!native60Hz || activeRefreshTraceDraws > kNative60HzLightLoadMaxDraws) &&
        (activeRefreshHadNativeDraws ||
         (gxWorker != nullptr && (gxWorker->Busy() || gxWorker->FinishedPending())) ||
         !submissionQueue.PendingDraws().empty());
    const auto resumeSecondaryDeadline =
        capSecondaryThreads ? makeSecondaryDeadline(hasDrawsNow)
                            : std::chrono::steady_clock::time_point{};
    {
      const bool allowForegroundSpinWallCap =
          !(widescreenFilterStorage.has_value() &&
            widescreenFilterStorage->HasWithheldUpperTransfer());
      Sm3dlNativeGame::ScopedNativeBackgroundBlockQuantum quantumScope(
          foregroundResumeBackgroundQuantum);
      processResult = RunUntilGuestWait(
          process, launch.WholeAotBlockBudget, gxAttention, nullptr,
          capSecondaryThreads ? &resumeSecondaryDeadline : nullptr,
          allowForegroundSpinWallCap,
          hostFrameGuestDeadline,
          blackoutLoadingActive,
          &refreshForegroundSlices);
      if (gForegroundSpinYielded) {
        refreshHitForegroundWallCap = true;
      }
    }
    const double resumedGuestSeconds = FastSecondsSince(resumeStart);
    phaseTiming.GuestSeconds += resumedGuestSeconds;
    phaseTiming.GuestInsidePicaSubmitSeconds += resumedGuestSeconds;
    RequireRunnableGuest(processResult);
  };
  while (activeRefreshDrainPasses < kMaximumPicaDrainPassesPerRefresh) {
    bool gxWorkerDelivered = false;
    if (gxWorker != nullptr) {
      if (guestAtWaitBoundary()) {
        // Nothing else to do on this thread: wait for the worker.
        const auto waitStart = FastClockNow();
        gxWorker->WaitIdle();
        phaseTiming.PicaSubmitWaitSeconds += FastSecondsSince(waitStart);
      }
    }
    const auto deliverStart = FastClockNow();
    if (gxWorker != nullptr) {
      gxWorker->Attention().store(false, std::memory_order_release);
      gxWorkerDelivered =
          hostServices.DeliverFinishedPicaJobs(process.Memory()) != 0U;
    }
    PublishNativeSceneView();
    phaseTiming.PicaSubmitDeliverSeconds += FastSecondsSince(deliverStart);
    std::string drainError;
    DrainSubmittedPicaWorkResult drainResult{};
    if (!DrainSubmittedPicaWork(&drainError, &drainResult)) {
      throw std::runtime_error(drainError);
    }
    if (!drainResult.HadWork) {
      if (gxWorker != nullptr) {
        if (gxWorkerDelivered || !guestAtWaitBoundary()) {
          // Interrupts were delivered, or the guest only came back for the
          // worker: it goes on.
          resumeGuestForGxWorker();
          continue;
        }
        if (gxWorker->Busy() || gxWorker->FinishedPending()) {
          continue;  // the next pass waits for the worker
        }
      }
      if (boostLowPriorityThreads()) {
        continue;
      }
      break;
    }
    const bool signaledPicaCompletion = drainResult.SignaledPicaCompletion;
    if (gxWorker != nullptr) {
      if (signaledPicaCompletion || gxWorkerDelivered ||
          !guestAtWaitBoundary()) {
        resumeGuestForGxWorker();
        continue;
      }
      if (gxWorker->Busy() || gxWorker->FinishedPending()) {
        continue;  // the next pass waits for the worker
      }
      if (boostLowPriorityThreads()) {
        continue;
      }
      break;
    }
    if (!signaledPicaCompletion) {
      if (boostLowPriorityThreads()) {
        continue;
      }
      break;
    }
    phaseStart = FastClockNow();
    const bool tailHasDraws =
        activeRefreshHadNativeDraws || !submissionQueue.PendingDraws().empty();
    const auto tailSecondaryDeadline =
        capSecondaryThreads ? makeSecondaryDeadline(tailHasDraws)
                            : std::chrono::steady_clock::time_point{};
    {
      const bool allowForegroundSpinWallCap =
          !(widescreenFilterStorage.has_value() &&
            widescreenFilterStorage->HasWithheldUpperTransfer());
      Sm3dlNativeGame::ScopedNativeBackgroundBlockQuantum quantumScope(
          foregroundResumeBackgroundQuantum);
      processResult = RunUntilGuestWait(
          process, launch.WholeAotBlockBudget, nullptr, nullptr,
          capSecondaryThreads ? &tailSecondaryDeadline : nullptr,
          allowForegroundSpinWallCap,
          hostFrameGuestDeadline,
          blackoutLoadingActive,
          &refreshForegroundSlices);
      if (gForegroundSpinYielded) {
        refreshHitForegroundWallCap = true;
      }
    }
    const double resumedGuestSeconds = FastSecondsSince(phaseStart);
    phaseTiming.GuestSeconds += resumedGuestSeconds;
    phaseTiming.GuestInsidePicaSubmitSeconds += resumedGuestSeconds;
    RequireRunnableGuest(processResult);
  }
  if (activeRefreshDrainPasses >= kMaximumPicaDrainPassesPerRefresh &&
      (!submissionQueue.PendingDraws().empty() ||
       !submissionQueue.PendingCompletions().empty() ||
       !submissionQueue.PendingDisplayTransfers().empty() ||
       !submissionQueue.PendingMemoryFills().empty())) {
    throw std::runtime_error("native PICA completion chain exceeded "
                             "the per-refresh drain limit");
  }
  picaStats.MaximumPicaDrainPassesPerRefresh = std::max<uint64_t>(
      picaStats.MaximumPicaDrainPassesPerRefresh, activeRefreshDrainPasses);
  picaStats.RefreshesWithNativeDraws += activeRefreshHadNativeDraws ? 1U : 0U;
  const double refreshTotalSeconds =
      interruptedRefreshSeconds + FastSecondsSince(guestRefreshStart);
  const double auxGuestSeconds = std::exchange(refreshAuxGuestSeconds, 0.0);
  const bool auxForegroundSpinYielded =
      std::exchange(refreshAuxForegroundSpinYielded, false);
  const double boostRefreshGuestSeconds = refreshTotalSeconds + auxGuestSeconds;
  const bool anyForegroundSpinYielded =
      refreshHitForegroundWallCap || auxForegroundSpinYielded;
  halfStepPresents.ObserveRefresh(refreshTotalSeconds);
  if (activeRefreshTraceDraws > 0U) {
    consecutiveZeroDrawRefreshes = 0U;
  } else {
    ++consecutiveZeroDrawRefreshes;
  }
  const bool lowPriorityStillReady =
      processResult.Kind == Sm3dlNativeGame::NativeA32ProcessRunKind::Yielded &&
      (native60Hz ? process.OnlySecondaryThreadsReady()
                  : process.OnlyBackgroundThreadsReady());
  loadBoost.FinishRefresh(refreshBoosted, lowPriorityStillReady);
#if defined(__SWITCH__)
  // config/cpu_boost_load: official FastLoad lowers the Switch GPU clock to
  // 76.8 MHz (6-10x slower), so strictly gate gameplay FastLoad to genuine
  // opaque solid-black loading curtains when sys-clk is not active, and never
  // engage during live 3D rendering or non-blackout refreshes.
  const bool genuineOpaqueBlackout =
      Fast::Deko3dOpaqueBlackoutActive() || hostServices.LcdForceBlack();
  const bool sysClkActive =
      Sm3dlNativeGame::ReadSwitchClockLiveReading(false).SysClkEnabled;
  const uint32_t refreshDrawCount = static_cast<uint32_t>(
      std::min<size_t>(activeRefreshTraceDraws,
                       Sm3dlNativeGame::NativeLoadCpuBoost::kUnknownDrawCount - 1U));
  bool gpuDrawsInFlight =
      activeRefreshTraceDraws > 0U || !submissionQueue.PendingDraws().empty() ||
      (gxWorker != nullptr && (gxWorker->Busy() || gxWorker->FinishedPending()));
  if (!gpuDrawsInFlight) {
    Sm3dlNativeGame::NativeRenderCommandStream::SyncSnapshot renderSnap{};
    if (!renderStream.TryGetSyncSnapshot(renderSnap) || renderSnap.Busy ||
        renderSnap.Queued > 0U || renderSnap.FramesQueued > 0U) {
      gpuDrawsInFlight = true;
    }
  }
  const bool foregroundBlackoutYielded =
      genuineOpaqueBlackout && anyForegroundSpinYielded && activeRefreshTraceDraws == 0U;
  if (const bool wanted = loadCpuBoost.ObserveRefresh(
          activeRefreshTraceDraws > 0U, refreshBoosted, lowPriorityStillReady,
          boostRefreshGuestSeconds,
          loadBoost.Enabled() ? loadBoost.BudgetSeconds() : 0.0,
          gpuDrawsInFlight, foregroundBlackoutYielded, refreshDrawCount,
          anyForegroundSpinYielded, genuineOpaqueBlackout, sysClkActive);
      wanted != loadCpuBoostApplied) {
    if (wanted) {
      Sm3dlNativeGame::AcquireSwitchFastLoadBoost();
    } else {
      Sm3dlNativeGame::ReleaseSwitchFastLoadBoost();
    }
    loadCpuBoostApplied = wanted;
    ++loadCpuBoostSwitches;
  }
#endif
  {
    // SM3DL_REFRESH_TRACE=1: one line per guest refresh (what the guest
    // sent in it), to compare two runs refresh by refresh.
    static const bool traceRefreshes =
        std::getenv("SM3DL_REFRESH_TRACE") != nullptr;
    static uint64_t tracedRefresh = 0;
    if (traceRefreshes) {
      static const auto traceStart = std::chrono::steady_clock::now();
      std::fprintf(stderr,
                   "SM3DL_REFRESH n=%llu draws=%zu transfers=%zu fills=%zu "
                   "passes=%zu boost=%u paused=%d ms=%lld\n",
                   static_cast<unsigned long long>(tracedRefresh),
                   activeRefreshTraceDraws, activeRefreshTraceTransfers,
                   activeRefreshTraceFills, activeRefreshDrainPasses,
                   boostSlices, resumingRefresh ? 1 : 0,
                   static_cast<long long>(
                       std::chrono::duration_cast<std::chrono::milliseconds>(
                           std::chrono::steady_clock::now() - traceStart)
                           .count()));
    }
    ++tracedRefresh;
  }
  phaseTiming.PicaSubmitSeconds += FastSecondsSince(picaSubmitStart);
}


} // namespace Sm3dlA32Window
