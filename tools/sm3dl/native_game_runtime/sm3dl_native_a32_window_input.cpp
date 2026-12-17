// Host input polling of the A32 window and the TopScreen pause transitions it drives.
#include "sm3dl_native_a32_window_shared.h"
#include "fast/sm3dl/gl_widescreen_menu_policy.h"
#include "sm3dl_native_settings_menu_runtime.h"
#include "sm3dl_native_controller_tap_latch.h"
#include "starboard_title_hooks.h"
#if defined(__SWITCH__)
#include "fast/sm3dl/debug_menu.h"
#include "starboard_hd_rumble.h"
#include <cstdlib>
#include <mutex>
#include <switch.h>
#endif

namespace Sm3dlA32Window {

#if defined(__SWITCH__)
namespace {

// The console's touch screen. SDL reports it as finger events normalised to
// the window (the panel is 1280x720; docked there is no touch device). The
// PC path reads the mouse as the pointer; here the first finger is the
// pointer instead, and SDL's synthetic touch->mouse events are disabled so a
// touch never reaches mouse-bound gameplay actions or mouse aim.
//
// Polling alone would miss a tap that goes down and up between two polls
// (the guest samples at most 30-60 times a second), so an event watch
// latches every press until a guest refresh has consumed it, like the
// pending button presses of PollNativeA32Input.
struct SwitchTouchLatch {
  std::mutex Mutex;
  SDL_FingerID Finger = 0;
  bool Down = false;
  bool PendingPress = false;
  float X = 0.0F;
  float Y = 0.0F;
};

SwitchTouchLatch &SwitchTouch() {
  static SwitchTouchLatch latch;
  return latch;
}

int ObserveSwitchTouchEvent(void *, SDL_Event *event) {
  if (event->type != SDL_FINGERDOWN && event->type != SDL_FINGERMOTION &&
      event->type != SDL_FINGERUP) {
    return 0;
  }
  auto &touch = SwitchTouch();
  std::lock_guard lock(touch.Mutex);
  const auto &finger = event->tfinger;
  if (event->type == SDL_FINGERDOWN) {
    if (touch.Down && finger.fingerId != touch.Finger) {
      return 0; // a second finger does not move the pointer
    }
    touch.Finger = finger.fingerId;
    touch.Down = true;
    touch.PendingPress = true;
  } else if (!touch.Down || finger.fingerId != touch.Finger) {
    return 0;
  } else if (event->type == SDL_FINGERUP) {
    touch.Down = false;
  }
  touch.X = std::clamp(finger.x, 0.0F, 1.0F);
  touch.Y = std::clamp(finger.y, 0.0F, 1.0F);
  return 0;
}

struct SwitchTouchSample {
  bool Pressed = false;
  float X = 0.0F;
  float Y = 0.0F;
};

SwitchTouchSample SampleSwitchTouch(bool guestRefreshWillConsume) {
  static std::once_flag installed;
  std::call_once(installed, [] {
    SDL_SetHint(SDL_HINT_TOUCH_MOUSE_EVENTS, "0");
    SDL_AddEventWatch(&ObserveSwitchTouchEvent, nullptr);
  });
  auto &touch = SwitchTouch();
  std::lock_guard lock(touch.Mutex);
  SwitchTouchSample sample{touch.Down || touch.PendingPress, touch.X, touch.Y};
  if (guestRefreshWillConsume) {
    touch.PendingPress = false;
  }
  return sample;
}

// Switch SDL2 links the dummy sensor driver, so six-axis IMU readings come
// directly from Horizon's HID service across handheld, Pro Controller, and
// detached Joy-Con pairs. Handles start lazily on first enabled poll and stop
// cleanly when toggled off or on session shutdown.
struct SwitchSixAxisReader {
  std::mutex Mutex;
  bool Started = false;
  std::array<HidSixAxisSensorHandle, 4> Handles{};
  std::array<bool, 4> HandleReady{};
  std::array<uint64_t, 4> LastSamplingNumber{};
  int ActiveHandleIndex = -1;
  ThreeDsRecomp::Input::SwitchSixAxisBiasFilter BiasFilter{};

  void StartLocked() noexcept {
    if (Started) return;
    HandleReady = {};
    LastSamplingNumber = {};
    ActiveHandleIndex = -1;
    BiasFilter.Reset();
    if (R_SUCCEEDED(hidGetSixAxisSensorHandles(
            &Handles[0], 1, HidNpadIdType_Handheld,
            HidNpadStyleTag_NpadHandheld))) {
      HandleReady[0] = R_SUCCEEDED(hidStartSixAxisSensor(Handles[0]));
    }
    if (R_SUCCEEDED(hidGetSixAxisSensorHandles(
            &Handles[1], 1, HidNpadIdType_No1,
            HidNpadStyleTag_NpadFullKey))) {
      HandleReady[1] = R_SUCCEEDED(hidStartSixAxisSensor(Handles[1]));
    }
    if (R_SUCCEEDED(hidGetSixAxisSensorHandles(
            &Handles[2], 2, HidNpadIdType_No1,
            HidNpadStyleTag_NpadJoyDual))) {
      HandleReady[2] = R_SUCCEEDED(hidStartSixAxisSensor(Handles[2]));
      HandleReady[3] = R_SUCCEEDED(hidStartSixAxisSensor(Handles[3]));
    }
    Started = true;
  }

  void StopLocked() noexcept {
    if (!Started) return;
    for (size_t i = 0; i < Handles.size(); ++i) {
      if (HandleReady[i]) {
        hidStopSixAxisSensor(Handles[i]);
        HandleReady[i] = false;
      }
    }
    LastSamplingNumber = {};
    ActiveHandleIndex = -1;
    BiasFilter.Reset();
    Started = false;
  }

  ThreeDsRecomp::Input::MotionObservation Sample(bool enabled, bool consumeSamples) noexcept {
    std::lock_guard lock(Mutex);
    if (!enabled) {
      StopLocked();
      return {};
    }
    StartLocked();
    const auto readHandle = [&](size_t index) noexcept
        -> ThreeDsRecomp::Input::MotionObservation {
      if (!HandleReady[index]) return {};
      std::array<HidSixAxisSensorState, 16> states{};
      const size_t count = hidGetSixAxisSensorStates(Handles[index], states.data(), states.size());
      if (count == 0U) return {};
      if (ActiveHandleIndex != static_cast<int>(index)) {
        ActiveHandleIndex = static_cast<int>(index);
        BiasFilter.Reset();
        // Seed at the newest sample on handle switch so we don't integrate
        // stale history from before this controller became active.
        LastSamplingNumber[index] = states[0].sampling_number > 0U
                                        ? states[0].sampling_number - 1U
                                        : 0U;
      }
      std::array<ThreeDsRecomp::Input::SwitchSixAxisRawSample, 16> raw{};
      const size_t n = std::min(count, raw.size());
      for (size_t i = 0; i < n; ++i) {
        const auto &st = states[i];
        raw[i].SamplingNumber = st.sampling_number;
        raw[i].DeltaTimeNanoseconds = st.delta_time;
        raw[i].AccelerationG = {st.acceleration.x, st.acceleration.y, st.acceleration.z};
        raw[i].AngularVelocityTurnsPerSec = {
            st.angular_velocity.x, st.angular_velocity.y, st.angular_velocity.z};
        raw[i].Connected =
            (st.attributes & HidSixAxisSensorAttribute_IsConnected) != 0U;
      }
      auto obs = ThreeDsRecomp::Input::AggregateSwitchSixAxisSamples(
          std::span<const ThreeDsRecomp::Input::SwitchSixAxisRawSample>(raw.data(), n),
          LastSamplingNumber[index], consumeSamples);
      BiasFilter.Filter(obs, consumeSamples);
      return obs;
    };
    const auto valid = [](const ThreeDsRecomp::Input::MotionObservation &obs) noexcept {
      return obs.GyroscopeValid || obs.AccelerometerValid;
    };
    // Prefer Player 1 external controller when paired (covers docked and
    // tabletop play while Joy-Cons remain attached), then handheld rails.
    const u32 no1Style = hidGetNpadStyleSet(HidNpadIdType_No1);
    if ((no1Style & HidNpadStyleTag_NpadFullKey) != 0U) {
      if (auto obs = readHandle(1); valid(obs)) return obs;
    }
    if ((no1Style & HidNpadStyleTag_NpadJoyDual) != 0U) {
      // Prefer the right Joy-Con for split-hand aiming, falling back to left.
      if (auto obs = readHandle(3); valid(obs)) return obs;
      if (auto obs = readHandle(2); valid(obs)) return obs;
    }
    const u32 handheldStyle = hidGetNpadStyleSet(HidNpadIdType_Handheld);
    if ((handheldStyle & HidNpadStyleTag_NpadHandheld) != 0U) {
      if (auto obs = readHandle(0); valid(obs)) return obs;
    }
    return {};
  }

  void Shutdown() noexcept {
    std::lock_guard lock(Mutex);
    StopLocked();
  }
};

SwitchSixAxisReader &SwitchSixAxis() {
  static SwitchSixAxisReader reader;
  return reader;
}

void ObserveSwitchActiveNpadForRumble() noexcept {
  constexpr s32 kStickThreshold = 8000;
  const auto hasInput = [](const HidNpadCommonState& st) noexcept -> bool {
    if ((st.attributes & HidNpadAttribute_IsConnected) == 0U) return false;
    if (st.buttons != 0U) return true;
    return std::abs(st.analog_stick_l.x) > kStickThreshold ||
           std::abs(st.analog_stick_l.y) > kStickThreshold ||
           std::abs(st.analog_stick_r.x) > kStickThreshold ||
           std::abs(st.analog_stick_r.y) > kStickThreshold;
  };
  bool hhActive = false;
  if ((hidGetNpadStyleSet(HidNpadIdType_Handheld) & HidNpadStyleTag_NpadHandheld) != 0U) {
    HidNpadHandheldState hh{};
    if (hidGetNpadStatesHandheld(HidNpadIdType_Handheld, &hh, 1) > 0 && hasInput(hh)) {
      hhActive = true;
    }
  }
  bool no1Active = false;
  const u32 no1Style = hidGetNpadStyleSet(HidNpadIdType_No1);
  if ((no1Style & HidNpadStyleTag_NpadFullKey) != 0U) {
    HidNpadFullKeyState fk{};
    if (hidGetNpadStatesFullKey(HidNpadIdType_No1, &fk, 1) > 0 && hasInput(fk)) {
      no1Active = true;
    }
  } else if ((no1Style & HidNpadStyleTag_NpadJoyDual) != 0U) {
    HidNpadJoyDualState jd{};
    if (hidGetNpadStatesJoyDual(HidNpadIdType_No1, &jd, 1) > 0 && hasInput(jd)) {
      no1Active = true;
    }
  } else if ((no1Style & HidNpadStyleTag_NpadJoyLeft) != 0U) {
    HidNpadJoyLeftState jl{};
    if (hidGetNpadStatesJoyLeft(HidNpadIdType_No1, &jl, 1) > 0 && hasInput(jl)) {
      no1Active = true;
    }
  } else if ((no1Style & HidNpadStyleTag_NpadJoyRight) != 0U) {
    HidNpadJoyRightState jr{};
    if (hidGetNpadStatesJoyRight(HidNpadIdType_No1, &jr, 1) > 0 && hasInput(jr)) {
      no1Active = true;
    }
  }
  if (hhActive && !no1Active) {
    StarboardCtr::HdRumble::NotifyActiveInputHandheld(true);
  } else if (no1Active && !hhActive) {
    StarboardCtr::HdRumble::NotifyActiveInputHandheld(false);
  }
}

} // namespace
#endif

namespace {
// config/input_tap_latch (sm3dl_native_controller_tap_latch.h).
bool ControllerTapLatchEnabled() {
  static const bool enabled = [] {
#if defined(__SWITCH__)
    std::ifstream file(StarboardCtr::GetTitleHooks().Identity.SwitchConfigPath("input_tap_latch"));
    if (!file) return false;
    char first = '1';
    file.get(first);
    return first != '0';
#else
    const char *value = std::getenv("SM3DL_INPUT_TAP_LATCH");
    return value != nullptr && value[0] == '1';
#endif
  }();
  return enabled;
}

Sm3dlNativeGame::ControllerTapLatch &ControllerTaps() {
  static Sm3dlNativeGame::ControllerTapLatch latch;
  return latch;
}

int ObserveControllerTapEvent(void *, SDL_Event *event) {
  if (event->type == SDL_CONTROLLERBUTTONDOWN) {
    ControllerTaps().ObserveButtonDown(event->cbutton.which, event->cbutton.button);
  } else if (event->type == SDL_CONTROLLERAXISMOTION &&
             (event->caxis.axis == SDL_CONTROLLER_AXIS_TRIGGERLEFT ||
              event->caxis.axis == SDL_CONTROLLER_AXIS_TRIGGERRIGHT)) {
    ControllerTaps().ObserveTrigger(event->caxis.which,
                                    event->caxis.axis == SDL_CONTROLLER_AXIS_TRIGGERLEFT,
                                    event->caxis.value);
  }
  return 0;
}

struct BindingCaptureTimerState {
  std::chrono::steady_clock::time_point Deadline{};
  bool Armed = false;
};

BindingCaptureTimerState &BindingCaptureTimer() noexcept {
  static BindingCaptureTimerState state;
  return state;
}
} // namespace

Sm3dlNativeGame::NativeA32InputFrame
PollNativeA32Input(Fast::Fast3dWindow &window,
                   bool nativeFrontendTouchEnabled,
                   bool hostGuiVisible,
                   Sm3dlNativeGame::NativeControlConfigRuntime &controls,
                   const Sm3dlNativeGame::NativeAimProfileTransform
                       &aimTransform,
                   double samplePeriodSeconds,
                   bool guestRefreshWillConsume,
                   NativeControlPollingState &pollingState,
                   bool widescreenMenuCorners,
                   bool lowerScreenPictureInPicture,
                   const Sm3dlNativeGame::NativeA32SingleScreenTouchMapper
                       *singleScreenTouch,
                   bool lowerScreenCenteredOverlay,
                   bool guestMotionActive,
                   bool lowerScreenPictureInPictureTopRight,
                   float lowerScreenPipHeightFraction,
                   float lowerScreenPipCropLeft,
                   float lowerScreenPipCropTop,
                   float lowerScreenPipCropRight,
                   float lowerScreenPipCropBottom,
                   const Sm3dl::Renderer::UiOverlayLayoutSpec
                       *lowerScreenOverlayLayout,
                   float upperScreenLogicalWidth,
                   float upperScreenLogicalHeight) {
  using namespace Sm3dlNativeGame;
  // The controller state SDL hands out is the one of its last update. That
  // update used to happen only when the render thread pumped the window's
  // events (window.StartFrame, queued for this pass just before this call
  // and usually not run yet), so a game step read the sticks and buttons of
  // the previous pass: up to one pass (33 ms in a level) late. Reading the
  // pads here first gives the step the state of this moment. SDL guards its
  // joystick state with its own lock, so the render thread's pump may run at
  // the same time. Switch: config/input_direct_poll containing "0" turns it
  // off; desktop: SM3DL_INPUT_DIRECT_POLL=0.
  static const bool directPoll = [] {
#if defined(__SWITCH__)
    std::ifstream file(StarboardCtr::GetTitleHooks().Identity.SwitchConfigPath("input_direct_poll"));
    char first = '1';
    if (file) file.get(first);
    return first != '0';
#else
    const char *value = std::getenv("SM3DL_INPUT_DIRECT_POLL");
    return value == nullptr || value[0] != '0';
#endif
  }();
  if (directPoll) SDL_GameControllerUpdate();
#if defined(__SWITCH__)
  ObserveSwitchActiveNpadForRumble();
#endif
  const uint64_t configRev = controls.RevisionFast();
  const bool configChanged = pollingState.CachedConfigRevision != configRev;
  if (configChanged) {
    const auto snapshot = controls.Snapshot();
    pollingState.CachedBaseConfig = snapshot.Config;
    pollingState.CachedConfigRevision = snapshot.Revision;
  }
  NativeControlHostInputState host;
  if (hostGuiVisible) pollingState.PendingInputSeconds = 0.0;
  host.SamplePeriodSeconds = ThreeDsRecomp::Input::ConsumeInputPeriod(
      samplePeriodSeconds, guestRefreshWillConsume || hostGuiVisible, pollingState.PendingInputSeconds);
  SDL_GameController *selectedPad = nullptr;
  int32_t selectedInstanceId = -1;
  auto *context = Ship::Context::GetRawInstance();
  auto controlDeck = context != nullptr ? context->GetControlDeck() : nullptr;
  auto devices = controlDeck != nullptr ? controlDeck->GetConnectedPhysicalDeviceManager() : nullptr;
  const uint64_t sdlDeviceRev = devices != nullptr ? devices->GetDeviceRevision() : 0U;
  bool devicesChanged =
      !pollingState.CachedSdlValid || configChanged ||
      pollingState.CachedSdlDeviceRevision != sdlDeviceRev ||
      (pollingState.CachedSdlController != nullptr &&
       SDL_GameControllerGetAttached(pollingState.CachedSdlController) != SDL_TRUE);
  if (devicesChanged) {
    ThreeDsRecomp::Input::SdlControllerSelection selectedController;
    if (devices != nullptr) {
      const auto connected = devices->GetConnectedSDLGamepadsForPort(0);
      selectedController = ThreeDsRecomp::Input::ResolveSdlController(
          connected, pollingState.CachedBaseConfig.PreferredControllerGuid,
          pollingState.CachedBaseConfig.PreferredControllerSerial,
          pollingState.ControllerInstance);
    }
    selectedPad = selectedController.Controller;
    selectedInstanceId = selectedController.InstanceId;
    pollingState.CachedSdlController = selectedPad;
    pollingState.CachedSdlInstanceId = selectedInstanceId;
    pollingState.CachedSdlDeviceRevision = sdlDeviceRev;
    const auto selectedDevice = std::find_if(
        selectedController.Devices.begin(), selectedController.Devices.end(),
        [](const auto &device) { return device.Selected; });
    if (selectedDevice != selectedController.Devices.end()) {
      pollingState.CachedSdlHasSelectedDevice = true;
      pollingState.CachedSdlSelectedDevice = *selectedDevice;
      pollingState.CachedSdlTouchpadCount = selectedDevice->TouchpadCount;
    } else {
      pollingState.CachedSdlHasSelectedDevice = false;
      pollingState.CachedSdlSelectedDevice = {};
      pollingState.CachedSdlTouchpadCount = 0;
    }
    pollingState.CachedEffectiveConfig = ControlsForDevice(
        pollingState.CachedBaseConfig,
        pollingState.CachedSdlHasSelectedDevice ? &pollingState.CachedSdlSelectedDevice : nullptr);
    controls.ObserveDevices(std::move(selectedController.Devices));
    pollingState.CachedSdlValid = true;
  } else {
    selectedPad = pollingState.CachedSdlController;
    selectedInstanceId = pollingState.CachedSdlInstanceId;
  }
  const auto &config = pollingState.CachedEffectiveConfig;
  if (pollingState.ControllerInstance != selectedInstanceId) {
    pollingState.RightStickProfile = {};
    pollingState.VirtualMotion.ResetController();
    pollingState.PreviousControllerButtons = pollingState.PendingControllerButtons = 0;
  }
  pollingState.ControllerInstance = selectedInstanceId;
  const int16_t triggerThreshold = static_cast<int16_t>(
      32767 * std::clamp(config.TriggerDeadZonePercent, 0, 95) / 100);
  // Read all SDL controller buttons and stick axes once per poll instead of
  // re-entering SDL's joystick lock across menu, bindings, sample, and dev pad.
  const bool padAttached =
      selectedPad != nullptr && SDL_GameControllerGetAttached(selectedPad) == SDL_TRUE;
  uint32_t rawPadButtons = 0U;
  int16_t rawLeftX = 0, rawLeftY = 0, rawRightX = 0, rawRightY = 0;
  if (padAttached) {
    for (int i = 0; i < SDL_CONTROLLER_BUTTON_MAX && i < 32; ++i) {
      if (SDL_GameControllerGetButton(selectedPad, static_cast<SDL_GameControllerButton>(i)) != 0) {
        rawPadButtons |= uint32_t{1U} << i;
      }
    }
    if (SDL_GameControllerGetAxis(selectedPad, SDL_CONTROLLER_AXIS_TRIGGERLEFT) > triggerThreshold) {
      rawPadButtons |= uint32_t{1U} << 30;
    }
    if (SDL_GameControllerGetAxis(selectedPad, SDL_CONTROLLER_AXIS_TRIGGERRIGHT) > triggerThreshold) {
      rawPadButtons |= uint32_t{1U} << 31;
    }
    rawLeftX = SDL_GameControllerGetAxis(selectedPad, SDL_CONTROLLER_AXIS_LEFTX);
    rawLeftY = SDL_GameControllerGetAxis(selectedPad, SDL_CONTROLLER_AXIS_LEFTY);
    rawRightX = SDL_GameControllerGetAxis(selectedPad, SDL_CONTROLLER_AXIS_RIGHTX);
    rawRightY = SDL_GameControllerGetAxis(selectedPad, SDL_CONTROLLER_AXIS_RIGHTY);
  }
  // In-game settings menu (sm3dl_native_settings_menu_runtime.h): both
  // stick buttons held for half a second open and close it (F3 on the
  // desktop). It takes the place of the upstream debug-menu toggle, which
  // drew nothing on this port. While it is open the game sees host UI (no
  // buttons, sticks or touch) and the pad drives the menu.
  {
    Sm3dlNativeGame::SettingsMenu::Buttons menuButtons;
    if (padAttached) {
      const auto held = [rawPadButtons](SDL_GameControllerButton button) noexcept {
        return (rawPadButtons & (uint32_t{1U} << static_cast<int>(button))) != 0U;
      };
      menuButtons.L3 = held(SDL_CONTROLLER_BUTTON_LEFTSTICK);
      menuButtons.R3 = held(SDL_CONTROLLER_BUTTON_RIGHTSTICK);
      menuButtons.Up = held(SDL_CONTROLLER_BUTTON_DPAD_UP);
      menuButtons.Down = held(SDL_CONTROLLER_BUTTON_DPAD_DOWN);
      menuButtons.Left = held(SDL_CONTROLLER_BUTTON_DPAD_LEFT);
      menuButtons.Right = held(SDL_CONTROLLER_BUTTON_DPAD_RIGHT);
      menuButtons.A = held(SDL_CONTROLLER_BUTTON_A);
      menuButtons.B = held(SDL_CONTROLLER_BUTTON_B);
      menuButtons.L = held(SDL_CONTROLLER_BUTTON_LEFTSHOULDER) || ((rawPadButtons & (uint32_t{1U} << 30)) != 0U);
      menuButtons.R = held(SDL_CONTROLLER_BUTTON_RIGHTSHOULDER) || ((rawPadButtons & (uint32_t{1U} << 31)) != 0U);
      // The left stick moves the selection (Y) and steps multi-value rows (X):
      // past half of its travel, released under 30%.
      static int stickDirectionY = 0;
      static int stickDirectionX = 0;
      const int engage = 32767 / 2;
      const int release = 32767 * 3 / 10;
      const auto updateAxis = [engage, release](int axis, int& dir) noexcept {
        if (axis <= -engage) dir = -1;
        else if (axis >= engage) dir = 1;
        else if (std::abs(axis) < release) dir = 0;
        else if ((dir < 0) != (axis < 0)) dir = 0;
      };
      updateAxis(rawLeftY, stickDirectionY);
      updateAxis(rawLeftX, stickDirectionX);
      menuButtons.Up = menuButtons.Up || stickDirectionY < 0;
      menuButtons.Down = menuButtons.Down || stickDirectionY > 0;
      menuButtons.Left = menuButtons.Left || stickDirectionX < 0;
      menuButtons.Right = menuButtons.Right || stickDirectionX > 0;
    }
#if !defined(__SWITCH__)
    menuButtons.Key = window.IsKeyDown(Ship::KbScancode::LUS_KB_F3);
    if (Sm3dlNativeGame::SettingsMenuRuntime::HoldsInput()) {
      menuButtons.Up = menuButtons.Up || window.IsKeyDown(Ship::KbScancode::LUS_KB_ARROWKEY_UP);
      menuButtons.Down = menuButtons.Down || window.IsKeyDown(Ship::KbScancode::LUS_KB_ARROWKEY_DOWN);
      menuButtons.Left = menuButtons.Left || window.IsKeyDown(Ship::KbScancode::LUS_KB_ARROWKEY_LEFT);
      menuButtons.Right = menuButtons.Right || window.IsKeyDown(Ship::KbScancode::LUS_KB_ARROWKEY_RIGHT);
      menuButtons.A = menuButtons.A || window.IsKeyDown(Ship::KbScancode::LUS_KB_ENTER);
      menuButtons.B = menuButtons.B || window.IsKeyDown(Ship::KbScancode::LUS_KB_BACKSPACE);
      menuButtons.L = menuButtons.L || window.IsKeyDown(Ship::KbScancode::LUS_KB_Q);
      menuButtons.R = menuButtons.R || window.IsKeyDown(Ship::KbScancode::LUS_KB_E);
    }
#endif
    if (Sm3dlNativeGame::SettingsMenuRuntime::Sample(menuButtons)) {
      hostGuiVisible = true;
      pollingState.PendingInputSeconds = 0.0;
    }
    if (Sm3dlNativeGame::SettingsMenuRuntime::RestartRequested()) {
      window.Close();
    }
  }
  const auto &io = ImGui::GetIO();
  const bool keyboardCaptured = hostGuiVisible || io.WantCaptureKeyboard;
  const bool mouseCaptured = hostGuiVisible;

  class LusHostButtonSource final
      : public ThreeDsRecomp::Input::HostButtonSource {
   public:
    LusHostButtonSource(Fast::Fast3dWindow &window,
                        bool keyboardCaptured,
                        bool mouseCaptured,
                        bool padActive,
                        uint32_t rawButtons,
                        uint32_t tapMask = 0U)
        : mWindow(window), mKeyboardCaptured(keyboardCaptured),
          mMouseCaptured(mouseCaptured), mPadActive(padActive),
          mRawButtons(rawButtons), mTapMask(tapMask) {}

    bool IsKeyboardKeyHeld(
        NativeKeyboardKey key) const noexcept override {
      return !mKeyboardCaptured && key != NativeKeyboardKey::None && key != NativeKeyboardKey::Escape &&
             mWindow.IsKeyDown(static_cast<int32_t>(key));
    }

    bool IsMouseButtonHeld(
        NativeMouseButton button) const noexcept override {
      return !mMouseCaptured && button != NativeMouseButton::None &&
             mWindow.GetMouseState(static_cast<Ship::MouseBtn>(button));
    }

    bool IsGamepadButtonHeld(
        NativeGamepadButton binding) const noexcept override {
      if (!mPadActive) return false;
      bool held = false;
      if (binding == NativeGamepadButton::LeftTrigger) {
        held = (mRawButtons & (uint32_t{1U} << 30)) != 0U;
      } else if (binding == NativeGamepadButton::RightTrigger) {
        held = (mRawButtons & (uint32_t{1U} << 31)) != 0U;
      } else {
        const int idx = static_cast<int>(binding);
        held = idx >= 0 && idx <= static_cast<int>(NativeGamepadButton::DpadRight) &&
               (mRawButtons & (uint32_t{1U} << idx)) != 0U;
      }
      // A press SDL reported since the last consumed poll counts once, also
      // when the button was let go before this poll (ControllerTapLatch).
      return held || Sm3dlNativeGame::ControllerTapLatch::Has(mTapMask, static_cast<int>(binding));
    }

   private:
    Fast::Fast3dWindow &mWindow;
    bool mKeyboardCaptured = false;
    bool mMouseCaptured = false;
    bool mPadActive = false;
    uint32_t mRawButtons = 0U;
    uint32_t mTapMask = 0U;
  };
  // Remapping observes the same physical source, before gameplay's device and
  // UI filters. It works even for a currently disabled device.
  const bool menuBindingCapture =
      Sm3dlNativeGame::SettingsMenuRuntime::BindingCaptureActive();
  auto &bindingCaptureTimer = BindingCaptureTimer();
  if (hostGuiVisible || menuBindingCapture) {
    bool cancelCapture = window.IsKeyDown(Ship::LUS_KB_ESCAPE);
    if (menuBindingCapture) {
      const auto now = std::chrono::steady_clock::now();
      if (!bindingCaptureTimer.Armed) {
        bindingCaptureTimer.Deadline = now + std::chrono::seconds(5);
        bindingCaptureTimer.Armed = true;
      } else if (now >= bindingCaptureTimer.Deadline) {
        cancelCapture = true;
      }
    } else {
      bindingCaptureTimer.Armed = false;
    }
    LusHostButtonSource rawButtonSource(window, false, false, padAttached, rawPadButtons);
    controls.ObserveBindingCapture(rawButtonSource, cancelCapture);
    if (menuBindingCapture) {
      const auto phase = controls.BindingCaptureStatus().Phase;
      const bool stillActive =
          phase == ThreeDsRecomp::Input::BindingCapturePhase::Release ||
          phase == ThreeDsRecomp::Input::BindingCapturePhase::Listening;
      const bool completedOrCancelled =
          phase == ThreeDsRecomp::Input::BindingCapturePhase::Complete ||
          phase == ThreeDsRecomp::Input::BindingCapturePhase::Cancelled;
      Sm3dlNativeGame::SettingsMenuRuntime::NoteBindingCaptureObserved(
          stillActive, completedOrCancelled);
      if (!stillActive) {
        bindingCaptureTimer.Armed = false;
      }
    }
  } else {
    bindingCaptureTimer.Armed = false;
    if (controls.HasActiveBindingCaptureFast()) {
      const auto phase = controls.BindingCaptureStatus().Phase;
      if (phase != ThreeDsRecomp::Input::BindingCapturePhase::Idle &&
          phase != ThreeDsRecomp::Input::BindingCapturePhase::Cancelled)
        controls.CancelBindingCapture();
    }
  }
  uint32_t tapMask = 0U;
  if (ControllerTapLatchEnabled()) {
    static std::once_flag tapWatchInstalled;
    std::call_once(tapWatchInstalled, [] { SDL_AddEventWatch(&ObserveControllerTapEvent, nullptr); });
    auto &taps = ControllerTaps();
    taps.SetController(selectedInstanceId, triggerThreshold);
    // Taken (and cleared) only by a poll that a guest refresh consumes; host
    // UI drops them.
    tapMask = guestRefreshWillConsume || hostGuiVisible ? taps.Take() : taps.Peek();
    if (hostGuiVisible) tapMask = 0U;
  }
  LusHostButtonSource buttonSource(
      window, keyboardCaptured, mouseCaptured,
      !hostGuiVisible && padAttached, rawPadButtons, tapMask);
  const ThreeDsRecomp::Input::HostDeviceEnablement enabledDevices{
      config.KeyboardEnabled,
      config.MouseEnabled,
      config.ControllerEnabled,
  };

  for (size_t index = 0; index < kNativeControlActionCount; ++index) {
    if (hostGuiVisible) pollingState.PendingPressedActions[index] = false;
    const auto &binding = config.Bindings[index];
    const bool physicalHeld = ThreeDsRecomp::Input::IsHostBindingHeld(
        binding, enabledDevices, buttonSource);
    if (physicalHeld && !pollingState.PhysicalActions[index] &&
        static_cast<NativeControlAction>(index) !=
            NativeControlAction::Start) {
      pollingState.PendingPressedActions[index] = true;
    }
    pollingState.PhysicalActions[index] = physicalHeld;
    host.Actions[index] = physicalHeld;
    if (guestRefreshWillConsume &&
        static_cast<NativeControlAction>(index) !=
            NativeControlAction::Start) {
      host.Actions[index] =
          physicalHeld || pollingState.PendingPressedActions[index];
      pollingState.PendingPressedActions[index] = false;
    }
  }

  const bool wantTouchpad =
      config.ControllerTouchpadEnabled && pollingState.CachedSdlTouchpadCount > 0;
  if (config.ControllerEnabled && padAttached && !wantTouchpad) {
    ThreeDsRecomp::Input::SampleSdlController(
        selectedPad, host, false, -1, triggerThreshold);
    if (!hostGuiVisible) {
      const auto invertAxis = [](int16_t value) noexcept {
        return static_cast<int16_t>(std::clamp(-static_cast<int32_t>(value), -32767, 32767));
      };
      host.ControllerButtons = rawPadButtons;
      host.LeftStickX = rawLeftX;
      host.LeftStickY = invertAxis(rawLeftY);
      host.RightStickX = rawRightX;
      host.RightStickY = invertAxis(rawRightY);
    }
  } else {
    ThreeDsRecomp::Input::SampleSdlController(
        config.ControllerEnabled ? selectedPad : nullptr, host, !hostGuiVisible,
        wantTouchpad ? config.ControllerTouchpadIndex : -1, triggerThreshold);
  }
  const bool motionControlsOn =
      Sm3dlNativeGame::SettingsMenuRuntime::MotionControlsOn();
  if (pollingState.PreviousMotionControlsOn != motionControlsOn) {
    pollingState.VirtualMotion = {};
    pollingState.PreviousMotionControlsOn = motionControlsOn;
  }
  // Keep VirtualMotion.Composition at identity whenever the guest is not
  // reading HID gyroscope/accelerometer so Right Stick camera inputs during
  // regular gameplay never twist or invert physical gyro upon entering
  // binoculars or cannons.
  if (!guestMotionActive) {
    pollingState.VirtualMotion = {};
  }
  if (!motionControlsOn || !config.ControllerEnabled) {
    host.ControllerMotion = {};
#if defined(__SWITCH__)
    static_cast<void>(SwitchSixAxis().Sample(false, false));
#endif
  } else {
#if defined(__SWITCH__)
    if (!host.ControllerMotion.GyroscopeValid &&
        !host.ControllerMotion.AccelerometerValid) {
      host.ControllerMotion = SwitchSixAxis().Sample(true, guestRefreshWillConsume);
    }
#endif
  }
  if (hostGuiVisible || controls.IsCalibrationActiveFast()) {
    controls.ObserveMotion(host.ControllerMotion);
  }
  pollingState.PendingControllerButtons |= host.ControllerButtons & ~pollingState.PreviousControllerButtons;
  pollingState.PreviousControllerButtons = host.ControllerButtons;
  if (guestRefreshWillConsume) {
    host.ControllerPressed = pollingState.PendingControllerButtons;
    pollingState.PendingControllerButtons = 0;
  }
  if (hostGuiVisible) {
    pollingState.PendingControllerButtons = 0;
    host.ControllerMotion = {};
    pollingState.RightStickProfile = {};
  }

  const bool sourceUsesMouse =
      config.NativeAimSource == NativeMotionSource::Mouse ||
      config.NativeAimSource == NativeMotionSource::Automatic;
  const bool gameplayMouseEligible = ResolveNativeGameplayMouseOwnership(
      nativeFrontendTouchEnabled, hostGuiVisible, config.MouseEnabled,
      sourceUsesMouse);
  const bool wasCaptured = window.IsMouseCaptured();
  window.SetMouseCapture(gameplayMouseEligible && config.CaptureMouseInGameplay);
  window.SetCursorVisibility(!window.IsMouseCaptured());
  const bool gameplayMouseOwned = gameplayMouseEligible && !window.IsMouseCaptureReleased();
  bool mouseCaptureChanged =
      gameplayMouseOwned != pollingState.GameplayMouseOwned || wasCaptured != window.IsMouseCaptured();
  pollingState.MouseEligiblePolls += gameplayMouseEligible ? 1U : 0U;
  pollingState.MouseReleasedPolls += window.IsMouseCaptureReleased() ? 1U : 0U;
  pollingState.MouseHostUiPolls += hostGuiVisible ? 1U : 0U;
  pollingState.MouseNativeUiPolls += nativeFrontendTouchEnabled ? 1U : 0U;
  pollingState.MouseCaptureTransitions += mouseCaptureChanged ? 1U : 0U;
  pollingState.GameplayMouseOwned = gameplayMouseOwned;
  // SDL relative motion is an accumulator. Drain it even while ImGui owns the
  // pointer so menu movement and capture warps cannot leak into gameplay.
  const auto mouseDelta = window.GetMouseDelta();
  pollingState.MouseMovementPolls += mouseDelta.x != 0 || mouseDelta.y != 0 ? 1U : 0U;
  pollingState.DevMouseDeltaX += mouseDelta.x;
  pollingState.DevMouseDeltaY += mouseDelta.y;
  pollingState.DevMouseRightHeld = window.GetMouseState(Ship::LUS_MOUSE_BTN_RIGHT);
  {
    const auto axis = [&](int16_t raw, float sign, float deadZone) noexcept {
      if (!padAttached) return 0.0F;
      const float value = static_cast<float>(raw) / 32767.0F * sign;
      return std::abs(value) < deadZone ? 0.0F
          : std::clamp((value - std::copysign(deadZone, value)) / (1.0F - deadZone), -1.0F, 1.0F);
    };
    const float leftDeadZone = std::clamp(
        static_cast<float>(config.MovementStickDeadZonePercent) / 100.0F,
        0.05F, 0.45F);
    const float rightDeadZone = std::clamp(
        static_cast<float>(config.LookStickDeadZonePercent) / 100.0F,
        0.05F, 0.45F);
    pollingState.DevPadLeftStick = {axis(rawLeftX, 1.0F, leftDeadZone),
                                    axis(rawLeftY, -1.0F, leftDeadZone)};
    pollingState.DevPadRightStick = {axis(rawRightX, 1.0F, rightDeadZone),
                                     axis(rawRightY, -1.0F, rightDeadZone)};
    pollingState.DevPadLeftShoulder =
        padAttached && (rawPadButtons & (uint32_t{1U} << SDL_CONTROLLER_BUTTON_LEFTSHOULDER)) != 0U;
    pollingState.DevPadRightShoulder =
        padAttached && (rawPadButtons & (uint32_t{1U} << SDL_CONTROLLER_BUTTON_RIGHTSHOULDER)) != 0U;
  }
  if (gameplayMouseOwned && !mouseCaptureChanged) {
    pollingState.PendingMouseDeltaX += mouseDelta.x;
    pollingState.PendingMouseDeltaY += mouseDelta.y;
    if (guestRefreshWillConsume) {
      host.MouseDeltaX = static_cast<int32_t>(std::clamp<int64_t>(
          pollingState.PendingMouseDeltaX, INT32_MIN, INT32_MAX));
      host.MouseDeltaY = static_cast<int32_t>(std::clamp<int64_t>(
          pollingState.PendingMouseDeltaY, INT32_MIN, INT32_MAX));
      pollingState.PendingMouseDeltaX = 0;
      pollingState.PendingMouseDeltaY = 0;
    }
  } else {
    pollingState.PendingMouseDeltaX = 0;
    pollingState.PendingMouseDeltaY = 0;
  }

  const float gyroScale =
      Sm3dlNativeGame::SettingsMenuRuntime::GyroSensitivityScale();
  const bool gyroInvX = Sm3dlNativeGame::SettingsMenuRuntime::InvertGyroX();
  const bool gyroInvY = Sm3dlNativeGame::SettingsMenuRuntime::InvertGyroY();
  Sm3dlNativeGame::NativeControlConfig effectiveConfig = config;
  if (gyroScale != 1.0F) {
    effectiveConfig.ControllerGyroscopeSensitivity *= gyroScale;
  }
  // Invert physical gyro axes directly rather than mutating NativeAimInvertX/Y,
  // which also applies to right-stick aiming.
  if (gyroInvX) {
    if (host.ControllerMotion.GyroscopeValid) {
      host.ControllerMotion.GyroscopeDegreesPerSecond[1] =
          -host.ControllerMotion.GyroscopeDegreesPerSecond[1];
      host.ControllerMotion.GyroscopeDegreesPerSecond[2] =
          -host.ControllerMotion.GyroscopeDegreesPerSecond[2];
    }
    if (host.ControllerMotion.AccelerometerValid) {
      host.ControllerMotion.Accelerometer[0] =
          -host.ControllerMotion.Accelerometer[0];
    }
  }
  if (gyroInvY) {
    if (host.ControllerMotion.GyroscopeValid) {
      host.ControllerMotion.GyroscopeDegreesPerSecond[0] =
          -host.ControllerMotion.GyroscopeDegreesPerSecond[0];
    }
    if (host.ControllerMotion.AccelerometerValid) {
      host.ControllerMotion.Accelerometer[2] =
          -host.ControllerMotion.Accelerometer[2];
    }
  }
  auto frame = MapNativeControlInput(effectiveConfig, host, aimTransform,
                                     &pollingState.RightStickProfile,
                                     guestRefreshWillConsume,
                                     guestMotionActive ? &pollingState.VirtualMotion : nullptr);
#if defined(__SWITCH__)
  // Sampled every poll so a press latched outside a touch-enabled page is
  // consumed (and so never replayed when one opens).
  const auto switchTouch = SampleSwitchTouch(guestRefreshWillConsume);
#endif
  if (nativeFrontendTouchEnabled && !hostGuiVisible) {
    if (window.IsMouseCaptured()) {
      window.SetMouseCapture(false);
    }
    window.SetCursorVisibility(true);
    auto pointer = window.GetMousePos();
    bool pointerPressed = window.GetMouseState(Ship::LUS_MOUSE_BTN_LEFT);
#if defined(__SWITCH__)
    if (switchTouch.Pressed) {
      pointer.x = static_cast<int32_t>(
          switchTouch.X * static_cast<float>(window.GetWidth()));
      pointer.y = static_cast<int32_t>(
          switchTouch.Y * static_cast<float>(window.GetHeight()));
      pointerPressed = true;
    }
#endif
    if (widescreenMenuCorners) {
      // The OpenGL widescreen draws the relocated lower menu's bottom
      // corners (the BACK tab) at the window's corners
      // (gl_widescreen_menu_policy.h); a touch there goes back to the corner
      // of the menu the game expects.
      const auto remapped = Fast::Sm3dl::RemapGlWidescreenCornerPointer(
          static_cast<float>(pointer.x), static_cast<float>(pointer.y),
          static_cast<float>(window.GetWidth()),
          static_cast<float>(window.GetHeight()));
      pointer.x = static_cast<int32_t>(remapped.X);
      pointer.y = static_cast<int32_t>(remapped.Y);
    }
    // One screen (ctr_single_screen.h): the pointer is on the upper image and
    // goes back to the lower-screen position of the element drawn there.
    const auto touch =
        singleScreenTouch != nullptr && *singleScreenTouch
            ? Sm3dlNativeGame::MapHostPointerToSingleScreenTouch(
                  pointer.x, pointer.y, window.GetWidth(), window.GetHeight(),
                  pointerPressed, *singleScreenTouch)
            : Sm3dlNativeGame::MapHostPointerToNativeA32Touch(
        pointer.x, pointer.y, window.GetWidth(), window.GetHeight(),
        pointerPressed,
        lowerScreenCenteredOverlay
            ? Sm3dlNativeGame::NativeA32TouchPresentation::
                  LowerScreenCenteredOverlay
        : lowerScreenPictureInPicture
            ? (lowerScreenPictureInPictureTopRight
                   ? Sm3dlNativeGame::NativeA32TouchPresentation::
                         LowerScreenPictureInPictureTopRight
                   : Sm3dlNativeGame::NativeA32TouchPresentation::
                         LowerScreenPictureInPicture)
            : Sm3dlNativeGame::NativeA32TouchPresentation::
                  NativeLowerScreen320x240,
        lowerScreenPipHeightFraction,
        lowerScreenPipCropLeft, lowerScreenPipCropTop,
        lowerScreenPipCropRight, lowerScreenPipCropBottom,
        lowerScreenOverlayLayout,
        upperScreenLogicalWidth, upperScreenLogicalHeight);
    frame.Hid.TouchX = touch.X;
    frame.Hid.TouchY = touch.Y;
    frame.Hid.TouchPressed = touch.Pressed;
    if (!frame.Hid.TouchPressed) {
      const auto pad = ThreeDsRecomp::Input::MapNormalizedTouch(host.ControllerTouch);
      if (pad.Pressed) {
        frame.Hid.TouchX = pad.X;
        frame.Hid.TouchY = pad.Y;
        frame.Hid.TouchPressed = true;
      }
    }
  }
  ApplyNativeControlShortcutTouch(host, frame);
  return frame;
}

Sm3dlNativeGame::NativeA32InputFrame ResolveNativeA32GuestInput(
    const Sm3dlNativeGame::NativeA32InputFrame &physical,
    const Sm3dlNativeGame::NativeA32InputTimeline &timeline,
    uint32_t guestFrameIndex, uint32_t runFrameIndex,
    Sm3dlNativeGame::NativeA32PolledButtonLatch &startButtonLatch,
    const Sm3dlNativeGame::CtrTitleTouchShortcut *touchShortcut,
    bool touchShortcutAllowed,
    Sm3dlNativeGame::CtrTouchShortcutState *touchShortcutState) {
  auto resolved = physical;
  if (timeline.Enabled()) {
    resolved = timeline.Sample(guestFrameIndex, runFrameIndex);
    resolved.Exit = physical.Exit;
  } else {
    const uint32_t start = Sm3dlNativeGame::NativeA32HidButtonMask(
        Sm3dlNativeGame::NativeA32HidButton::Start);
    const bool physicalStartHeld = (resolved.Hid.Buttons & start) != 0U;
    if (Sm3dlNativeGame::ResolveNativeA32PolledButton(
            physicalStartHeld, startButtonLatch)) {
      resolved.Hid.Buttons |= start;
    } else {
      resolved.Hid.Buttons &= ~start;
    }
  }
  // A title's pad shortcut for a touch-only action (ctr_title_profile.h).
  // After the timeline, so a scripted button press taps as well. This sample
  // is the one the guest refresh consumes.
  if (touchShortcut != nullptr && touchShortcutState != nullptr) {
    Sm3dlNativeGame::ApplyCtrTitleTouchShortcut(
        resolved, *touchShortcut, touchShortcutAllowed, true,
        *touchShortcutState);
  }
  return resolved;
}

void ShutdownNativeA32WindowInput() noexcept {
  BindingCaptureTimer() = {};
#if defined(__SWITCH__)
  SwitchSixAxis().Shutdown();
#endif
}

} // namespace Sm3dlA32Window
