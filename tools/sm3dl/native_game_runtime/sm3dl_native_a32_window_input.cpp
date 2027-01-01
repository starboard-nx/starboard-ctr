// Host input polling of the A32 window and the TopScreen pause transitions it drives.
#include "sm3dl_native_a32_window_shared.h"
#include "ctr_title_profile.h"
#include "fast/Fast3dWindow.h"
#include "fast/sm3dl/gl_widescreen_menu_policy.h"
#include "ship/Context.h"
#include "ship/controller/controldeck/ControlDeck.h"
#include "ship/controller/controldevice/controller/mapping/keyboard/KeyboardScancodes.h"
#include "ship/controller/physicaldevice/ConnectedPhysicalDeviceManager.h"
#include "ship/controller/physicaldevice/GlobalSDLDeviceSettings.h"
#include "ship/window/gui/Gui.h"
#include "sm3dl_native_settings_menu_runtime.h"
#include "sm3dl_native_controller_tap_latch.h"
#include "sm3dl_native_hid_edge_capture.h"
#include "starboard_button_mapping.h"
#include "starboard_single_joycon_mapping.h"
#include "starboard_coop_input.h"
#include "starboard_title_identity.h"
#include <SDL2/SDL.h>
#include <imgui.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <span>
#include <string>
#include <utility>
#include <vector>
#if defined(__SWITCH__)
#include "fast/sm3dl/debug_menu.h"
#include "starboard_hd_rumble.h"
#include <algorithm>
#include <array>
#include <cstdlib>
#include <mutex>
#include <switch.h>
#endif

namespace Sm3dlA32Window {

#if defined(__SWITCH__)
namespace {

// The console's touch screen, read directly from Horizon's HID service.
// Under deko3d, gfx_sdl2.cpp skips SDL_CreateWindow(), so SDL2's internal
// SWITCH_PollTouch() sees SDL_GetFocusWindow() == nullptr and never emits
// SDL_FINGER* events. Reading hidGetTouchScreenStates() directly works in
// every graphics backend, ignores docked mode cleanly, and inspects the 16-entry
// LIFO ring with a 3-refresh quick-tap hold so short taps between 30 Hz guest
// frames are never dropped.
struct SwitchTouchState {
  std::mutex Mutex;
  bool HasLastSamplingNumber = false;
  u64 LastSamplingNumber = 0U;
  bool Down = false;
  u32 ActiveFingerId = 0U;
  int HoldRefreshesRemaining = 0;
  float X = 0.0F;
  float Y = 0.0F;
};

SwitchTouchState &SwitchTouch() {
  static SwitchTouchState state;
  return state;
}

struct SwitchTouchSample {
  bool Pressed = false;
  float X = 0.0F;
  float Y = 0.0F;
};

SwitchTouchSample SampleSwitchTouch(bool guestRefreshWillConsume) {
  static std::once_flag initialized;
  std::call_once(initialized, [] {
    SDL_SetHint(SDL_HINT_TOUCH_MOUSE_EVENTS, "0");
    hidInitializeTouchScreen();
  });
  auto &touch = SwitchTouch();
  if (appletGetOperationMode() == AppletOperationMode_Console) {
    std::lock_guard lock(touch.Mutex);
    touch.HasLastSamplingNumber = false;
    touch.LastSamplingNumber = 0U;
    touch.Down = false;
    touch.ActiveFingerId = 0U;
    touch.HoldRefreshesRemaining = 0;
    return {};
  }
  std::array<HidTouchScreenState, 16> states{};
  const size_t count = hidGetTouchScreenStates(states.data(), states.size());
  std::lock_guard lock(touch.Mutex);
  if (count > 0U) {
    const auto pickTouch = [&](const HidTouchScreenState &st, bool keepExisting) noexcept
        -> const HidTouchState & {
      const int n = std::min<int>(st.count, 16);
      if (keepExisting) {
        for (int idx = 0; idx < n; ++idx) {
          if (st.touches[idx].finger_id == touch.ActiveFingerId) {
            return st.touches[idx];
          }
        }
      }
      return st.touches[0];
    };
    const auto recordTouch = [&](const HidTouchState &pt) noexcept {
      touch.ActiveFingerId = pt.finger_id;
      touch.X = std::clamp(static_cast<float>(pt.x) / 1280.0F, 0.0F, 1.0F);
      touch.Y = std::clamp(static_cast<float>(pt.y) / 720.0F, 0.0F, 1.0F);
    };
    if (!touch.HasLastSamplingNumber) {
      if (states[0].count > 0) {
        recordTouch(pickTouch(states[0], false));
        touch.Down = true;
        touch.HoldRefreshesRemaining = 3;
      } else {
        touch.Down = false;
      }
    } else {
      bool prevDown = touch.Down;
      // Walk newer LIFO samples chronologically (oldest to newest) so a brief
      // tap that went down and up between polls still latches for 3 refreshes.
      for (size_t i = count; i-- > 0U;) {
        const auto &st = states[i];
        if (st.sampling_number <= touch.LastSamplingNumber) {
          continue;
        }
        if (st.count > 0) {
          recordTouch(pickTouch(st, prevDown));
          if (!prevDown) {
            touch.HoldRefreshesRemaining = 3;
          }
          prevDown = true;
        } else {
          prevDown = false;
        }
      }
      touch.Down = (states[0].count > 0);
      if (touch.Down) {
        recordTouch(pickTouch(states[0], true));
      }
    }
    touch.LastSamplingNumber = states[0].sampling_number;
    touch.HasLastSamplingNumber = true;
  } else {
    touch.Down = false;
  }
  const SwitchTouchSample sample{
      touch.Down || touch.HoldRefreshesRemaining > 0, touch.X, touch.Y};
  if (guestRefreshWillConsume && touch.HoldRefreshesRemaining > 0) {
    --touch.HoldRefreshesRemaining;
  }
  return sample;
}

// Tracks which Switch Npad the player most recently used (0 = unknown,
// 1 = Handheld rails, 2 = Player 1 external Pro Controller / Joy-Con) so
// six-axis gyro follows active input instead of getting starved by an idle
// paired Pro Controller sitting on a table when undocked.
std::atomic<int> gLastActiveSwitchNpadForSixAxis{0};

// Switch SDL2 links the dummy sensor driver, so six-axis IMU readings come
// directly from Horizon's HID service across handheld, Pro Controller, and
// detached Joy-Con pairs. Handles start lazily per-controller style when
// connected (including mid-session dock/undock transitions) and stop cleanly
// when toggled off or on session shutdown.
struct SwitchSixAxisReader {
  std::mutex Mutex;
  bool Started = false;
  std::array<HidSixAxisSensorHandle, 4> Handles{};
  std::array<bool, 4> HandleReady{};
  std::array<uint64_t, 4> LastSamplingNumber{};
  int ActiveHandleIndex = -1;
  uint32_t ActiveP1Slot = 0U;
  std::array<HidSixAxisSensorHandle, 5> P2Handles{};
  std::array<bool, 5> P2HandleReady{};
  std::array<uint64_t, 5> P2LastSamplingNumber{};
  uint32_t ActiveP2Slot = 1U;
  ThreeDsRecomp::Input::SwitchSixAxisBiasFilter BiasFilter{};

  void StopP2HandlesLocked() noexcept {
    for (size_t i = 0; i < P2Handles.size(); ++i) {
      if (P2HandleReady[i]) {
        hidStopSixAxisSensor(P2Handles[i]);
        P2HandleReady[i] = false;
      }
    }
    P2LastSamplingNumber = {};
    if (ActiveHandleIndex >= 100) {
      ActiveHandleIndex = -1;
      BiasFilter.Reset();
    }
  }

  void EnsureP2HandleReadyLocked(size_t index, HidNpadIdType npadId) noexcept {
    if (P2HandleReady[index]) return;
    if (index == 0U) {
      if (R_SUCCEEDED(hidGetSixAxisSensorHandles(
              &P2Handles[0], 1, npadId, HidNpadStyleTag_NpadFullKey))) {
        P2HandleReady[0] = R_SUCCEEDED(hidStartSixAxisSensor(P2Handles[0]));
      }
    } else if (index == 1U || index == 2U) {
      if (R_SUCCEEDED(hidGetSixAxisSensorHandles(
              &P2Handles[1], 2, npadId, HidNpadStyleTag_NpadJoyDual))) {
        if (!P2HandleReady[1]) {
          P2HandleReady[1] = R_SUCCEEDED(hidStartSixAxisSensor(P2Handles[1]));
        }
        if (!P2HandleReady[2]) {
          P2HandleReady[2] = R_SUCCEEDED(hidStartSixAxisSensor(P2Handles[2]));
        }
      }
    } else if (index == 3U) {
      if (R_SUCCEEDED(hidGetSixAxisSensorHandles(
              &P2Handles[3], 1, npadId, HidNpadStyleTag_NpadJoyLeft))) {
        P2HandleReady[3] = R_SUCCEEDED(hidStartSixAxisSensor(P2Handles[3]));
      }
    } else if (index == 4U) {
      if (R_SUCCEEDED(hidGetSixAxisSensorHandles(
              &P2Handles[4], 1, npadId, HidNpadStyleTag_NpadJoyRight))) {
        P2HandleReady[4] = R_SUCCEEDED(hidStartSixAxisSensor(P2Handles[4]));
      }
    }
  }

  void EnsureHandleReadyLocked(size_t index) noexcept {
    if (HandleReady[index]) return;
    const auto p1Id = static_cast<HidNpadIdType>(HidNpadIdType_No1 + ActiveP1Slot);
    if (index == 0U) {
      if (R_SUCCEEDED(hidGetSixAxisSensorHandles(
              &Handles[0], 1, HidNpadIdType_Handheld,
              HidNpadStyleTag_NpadHandheld))) {
        HandleReady[0] = R_SUCCEEDED(hidStartSixAxisSensor(Handles[0]));
      }
    } else if (index == 1U) {
      if (R_SUCCEEDED(hidGetSixAxisSensorHandles(
              &Handles[1], 1, p1Id,
              HidNpadStyleTag_NpadFullKey))) {
        HandleReady[1] = R_SUCCEEDED(hidStartSixAxisSensor(Handles[1]));
      }
    } else if (index == 2U || index == 3U) {
      if (R_SUCCEEDED(hidGetSixAxisSensorHandles(
              &Handles[2], 2, p1Id,
              HidNpadStyleTag_NpadJoyDual))) {
        if (!HandleReady[2]) {
          HandleReady[2] = R_SUCCEEDED(hidStartSixAxisSensor(Handles[2]));
        }
        if (!HandleReady[3]) {
          HandleReady[3] = R_SUCCEEDED(hidStartSixAxisSensor(Handles[3]));
        }
      }
    }
  }

  void StartLocked() noexcept {
    if (!Started) {
      HandleReady = {};
      LastSamplingNumber = {};
      P2HandleReady = {};
      P2LastSamplingNumber = {};
      ActiveHandleIndex = -1;
      BiasFilter.Reset();
      Started = true;
    }
    const u32 hhStyle = hidGetNpadStyleSet(HidNpadIdType_Handheld);
    if ((hhStyle & HidNpadStyleTag_NpadHandheld) != 0U) {
      EnsureHandleReadyLocked(0U);
    }
    const auto p1Id = static_cast<HidNpadIdType>(HidNpadIdType_No1 + ActiveP1Slot);
    const u32 no1Style = hidGetNpadStyleSet(p1Id);
    if ((no1Style & HidNpadStyleTag_NpadFullKey) != 0U) {
      EnsureHandleReadyLocked(1U);
    }
    if ((no1Style & HidNpadStyleTag_NpadJoyDual) != 0U) {
      EnsureHandleReadyLocked(2U);
      EnsureHandleReadyLocked(3U);
    }
  }

  void StopLocked() noexcept {
    if (!Started) return;
    for (size_t i = 0; i < Handles.size(); ++i) {
      if (HandleReady[i]) {
        hidStopSixAxisSensor(Handles[i]);
        HandleReady[i] = false;
      }
    }
    StopP2HandlesLocked();
    LastSamplingNumber = {};
    ActiveHandleIndex = -1;
    BiasFilter.Reset();
    Started = false;
  }

  void SetPlayerSlots(uint32_t p1Slot, uint32_t p2Slot) noexcept {
    std::lock_guard lock(Mutex);
    const uint32_t c1 = std::min(p1Slot, 7U);
    const uint32_t c2 = std::min(p2Slot, 7U);
    if (c1 != ActiveP1Slot) {
      for (size_t i = 1U; i < Handles.size(); ++i) {
        if (HandleReady[i]) {
          hidStopSixAxisSensor(Handles[i]);
          HandleReady[i] = false;
        }
      }
      ActiveP1Slot = c1;
      if (ActiveHandleIndex >= 1 && ActiveHandleIndex < 100) {
        ActiveHandleIndex = -1;
        BiasFilter.Reset();
      }
    }
    if (c2 != ActiveP2Slot) {
      StopP2HandlesLocked();
      ActiveP2Slot = c2;
    }
  }

  ThreeDsRecomp::Input::MotionObservation Sample(bool enabled, bool consumeSamples) noexcept {
    std::lock_guard lock(Mutex);
    if (!enabled) {
      StopLocked();
      return {};
    }
    StartLocked();
    const auto readRawHandle = [&](HidSixAxisSensorHandle handle,
                                   uint64_t &lastSample,
                                   int tagIndex,
                                   bool handheldUpright) noexcept
        -> ThreeDsRecomp::Input::MotionObservation {
      std::array<HidSixAxisSensorState, 16> states{};
      const size_t count = hidGetSixAxisSensorStates(handle, states.data(), states.size());
      if (count == 0U) return {};
      if (ActiveHandleIndex != tagIndex) {
        ActiveHandleIndex = tagIndex;
        BiasFilter.Reset();
        // Seed at the newest sample on handle switch so we don't integrate
        // stale history from before this controller became active.
        lastSample = states[0].sampling_number > 0U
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
          lastSample, consumeSamples, handheldUpright,
          /*gravityAligned=*/true);
      BiasFilter.Filter(obs, consumeSamples);
      return obs;
    };
    const auto valid = [](const ThreeDsRecomp::Input::MotionObservation &obs) noexcept {
      return obs.GyroscopeValid || obs.AccelerometerValid;
    };
    if (StarboardCtr::CoopMotionOwnerPort() == 1U) {
      const auto p2Id = static_cast<HidNpadIdType>(HidNpadIdType_No1 + ActiveP2Slot);
      const u32 p2Style = hidGetNpadStyleSet(p2Id);
      if ((p2Style & HidNpadStyleTag_NpadFullKey) != 0U) {
        EnsureP2HandleReadyLocked(0U, p2Id);
        if (P2HandleReady[0]) {
          if (auto obs = readRawHandle(P2Handles[0], P2LastSamplingNumber[0], 100, false);
              valid(obs)) {
            return obs;
          }
        }
      }
      if ((p2Style & HidNpadStyleTag_NpadJoyDual) != 0U) {
        EnsureP2HandleReadyLocked(1U, p2Id);
        EnsureP2HandleReadyLocked(2U, p2Id);
        if (P2HandleReady[2]) {
          if (auto obs = readRawHandle(P2Handles[2], P2LastSamplingNumber[2], 102, false);
              valid(obs)) {
            return obs;
          }
        }
        if (P2HandleReady[1]) {
          if (auto obs = readRawHandle(P2Handles[1], P2LastSamplingNumber[1], 101, false);
              valid(obs)) {
            return obs;
          }
        }
      }
      if ((p2Style & HidNpadStyleTag_NpadJoyLeft) != 0U) {
        EnsureP2HandleReadyLocked(3U, p2Id);
        if (P2HandleReady[3]) {
          if (auto obs = readRawHandle(P2Handles[3], P2LastSamplingNumber[3], 103, false);
              valid(obs)) {
            return obs;
          }
        }
      }
      if ((p2Style & HidNpadStyleTag_NpadJoyRight) != 0U) {
        EnsureP2HandleReadyLocked(4U, p2Id);
        if (P2HandleReady[4]) {
          if (auto obs = readRawHandle(P2Handles[4], P2LastSamplingNumber[4], 104, false);
              valid(obs)) {
            return obs;
          }
        }
      }
      // Never bleed P1's gyro when P2 explicitly owns motion aiming.
      return {};
    }
    const auto readHandle = [&](size_t index) noexcept
        -> ThreeDsRecomp::Input::MotionObservation {
      if (!HandleReady[index]) return {};
      return readRawHandle(Handles[index], LastSamplingNumber[index],
                           static_cast<int>(index), index == 0U);
    };
    const u32 handheldStyle = hidGetNpadStyleSet(HidNpadIdType_Handheld);
    const auto p1Id = static_cast<HidNpadIdType>(HidNpadIdType_No1 + ActiveP1Slot);
    const u32 no1Style = hidGetNpadStyleSet(p1Id);
    const auto tryHandheld = [&]() noexcept
        -> std::optional<ThreeDsRecomp::Input::MotionObservation> {
      if ((handheldStyle & HidNpadStyleTag_NpadHandheld) != 0U) {
        if (auto obs = readHandle(0); valid(obs)) return obs;
      }
      return std::nullopt;
    };
    const auto tryNo1 = [&]() noexcept
        -> std::optional<ThreeDsRecomp::Input::MotionObservation> {
      if ((no1Style & HidNpadStyleTag_NpadFullKey) != 0U) {
        if (auto obs = readHandle(1); valid(obs)) return obs;
      }
      if ((no1Style & HidNpadStyleTag_NpadJoyDual) != 0U) {
        // Prefer the right Joy-Con for split-hand aiming, falling back to left.
        if (auto obs = readHandle(3); valid(obs)) return obs;
        if (auto obs = readHandle(2); valid(obs)) return obs;
      }
      return std::nullopt;
    };
    // Follow the controller the player is actively using (so an idle paired Pro
    // Controller sitting on a table never starves handheld rails after undocking),
    // breaking initial ties with the current Horizon operation mode.
    const int activeNpad =
        gLastActiveSwitchNpadForSixAxis.load(std::memory_order_relaxed);
    const bool preferHandheld =
        (activeNpad == 1) ||
        (activeNpad == 0 &&
         appletGetOperationMode() == AppletOperationMode_Handheld);
    if (preferHandheld) {
      if (auto obs = tryHandheld(); obs.has_value()) return *obs;
      if (auto obs = tryNo1(); obs.has_value()) return *obs;
    } else {
      if (auto obs = tryNo1(); obs.has_value()) return *obs;
      if (auto obs = tryHandheld(); obs.has_value()) return *obs;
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

struct SwitchNpadActivityTracker {
  bool HasBaseline = false;
  u64 LastSamplingNumber = 0U;
  u64 LastButtons = 0U;
  s32 AnchorLX = 0;
  s32 AnchorLY = 0;
  s32 AnchorRX = 0;
  s32 AnchorRY = 0;

  void Reset() noexcept {
    HasBaseline = false;
    LastSamplingNumber = 0U;
    LastButtons = 0U;
    AnchorLX = AnchorLY = AnchorRX = AnchorRY = 0;
  }

  template <typename NpadState>
  bool ObserveStates(const NpadState *states, size_t count,
                     u32 connectedMask) noexcept {
    // Low 16 bits are physical buttons (A..Down), bits 24..27 are single
    // Joy-Con SL/SR rail buttons; bits 16..23 are virtual stick direction flags
    // that would fire continuously on minor stick drift.
    constexpr u64 kRealButtonsMask = 0x0F00FFFFULL;
    constexpr s32 kStickDeltaThreshold = 4000;
    if (count == 0U || (states[0].attributes & connectedMask) == 0U) {
      Reset();
      return false;
    }
    if (!HasBaseline) {
      HasBaseline = true;
      LastSamplingNumber = states[0].sampling_number;
      LastButtons = states[0].buttons & kRealButtonsMask;
      AnchorLX = states[0].analog_stick_l.x;
      AnchorLY = states[0].analog_stick_l.y;
      AnchorRX = states[0].analog_stick_r.x;
      AnchorRY = states[0].analog_stick_r.y;
      return LastButtons != 0ULL;
    }
    bool active = false;
    for (size_t i = count; i-- > 0U;) {
      const auto &st = states[i];
      if ((st.attributes & connectedMask) == 0U ||
          st.sampling_number <= LastSamplingNumber) {
        continue;
      }
      const u64 buttons = st.buttons & kRealButtonsMask;
      const bool buttonEdge = (buttons & ~LastButtons) != 0ULL;
      const bool stickMoved =
          std::abs(st.analog_stick_l.x - AnchorLX) > kStickDeltaThreshold ||
          std::abs(st.analog_stick_l.y - AnchorLY) > kStickDeltaThreshold ||
          std::abs(st.analog_stick_r.x - AnchorRX) > kStickDeltaThreshold ||
          std::abs(st.analog_stick_r.y - AnchorRY) > kStickDeltaThreshold;
      if (buttonEdge || stickMoved) {
        active = true;
      }
      LastButtons = buttons;
      if (stickMoved) {
        AnchorLX = st.analog_stick_l.x;
        AnchorLY = st.analog_stick_l.y;
        AnchorRX = st.analog_stick_r.x;
        AnchorRY = st.analog_stick_r.y;
      }
      LastSamplingNumber = st.sampling_number;
    }
    return active;
  }
};

void ObserveSwitchActiveNpadForRumble() noexcept {
  static SwitchNpadActivityTracker handheldTracker;
  static SwitchNpadActivityTracker no1Tracker;
  static u32 lastNo1StyleKind = 0U;
  constexpr u32 kConnectedMask = static_cast<u32>(HidNpadAttribute_IsConnected);
  constexpr u32 kJoyDualConnectedMask =
      static_cast<u32>(HidNpadAttribute_IsConnected) |
      static_cast<u32>(HidNpadAttribute_IsLeftConnected) |
      static_cast<u32>(HidNpadAttribute_IsRightConnected);

  bool hhActive = false;
  if ((hidGetNpadStyleSet(HidNpadIdType_Handheld) & HidNpadStyleTag_NpadHandheld) != 0U) {
    std::array<HidNpadHandheldState, 16> hh{};
    const size_t n = hidGetNpadStatesHandheld(HidNpadIdType_Handheld, hh.data(), hh.size());
    hhActive = handheldTracker.ObserveStates(hh.data(), n, kConnectedMask);
  } else {
    handheldTracker.Reset();
  }

  bool no1Active = false;
  const u32 no1Style = hidGetNpadStyleSet(HidNpadIdType_No1);
  u32 no1Kind = 0U;
  if ((no1Style & HidNpadStyleTag_NpadFullKey) != 0U) {
    no1Kind = HidNpadStyleTag_NpadFullKey;
  } else if ((no1Style & HidNpadStyleTag_NpadJoyDual) != 0U) {
    no1Kind = HidNpadStyleTag_NpadJoyDual;
  } else if ((no1Style & HidNpadStyleTag_NpadJoyLeft) != 0U) {
    no1Kind = HidNpadStyleTag_NpadJoyLeft;
  } else if ((no1Style & HidNpadStyleTag_NpadJoyRight) != 0U) {
    no1Kind = HidNpadStyleTag_NpadJoyRight;
  }
  if (no1Kind != lastNo1StyleKind) {
    no1Tracker.Reset();
    lastNo1StyleKind = no1Kind;
  }
  if (no1Kind == HidNpadStyleTag_NpadFullKey) {
    std::array<HidNpadFullKeyState, 16> fk{};
    const size_t n = hidGetNpadStatesFullKey(HidNpadIdType_No1, fk.data(), fk.size());
    no1Active = no1Tracker.ObserveStates(fk.data(), n, kConnectedMask);
  } else if (no1Kind == HidNpadStyleTag_NpadJoyDual) {
    std::array<HidNpadJoyDualState, 16> jd{};
    const size_t n = hidGetNpadStatesJoyDual(HidNpadIdType_No1, jd.data(), jd.size());
    no1Active = no1Tracker.ObserveStates(jd.data(), n, kJoyDualConnectedMask);
  } else if (no1Kind == HidNpadStyleTag_NpadJoyLeft) {
    std::array<HidNpadJoyLeftState, 16> jl{};
    const size_t n = hidGetNpadStatesJoyLeft(HidNpadIdType_No1, jl.data(), jl.size());
    no1Active = no1Tracker.ObserveStates(jl.data(), n, kConnectedMask);
  } else if (no1Kind == HidNpadStyleTag_NpadJoyRight) {
    std::array<HidNpadJoyRightState, 16> jr{};
    const size_t n = hidGetNpadStatesJoyRight(HidNpadIdType_No1, jr.data(), jr.size());
    no1Active = no1Tracker.ObserveStates(jr.data(), n, kConnectedMask);
  }

  if (hhActive && !no1Active) {
    gLastActiveSwitchNpadForSixAxis.store(1, std::memory_order_relaxed);
    StarboardCtr::HdRumble::NotifyActiveInputHandheld(true);
  } else if (no1Active && !hhActive) {
    gLastActiveSwitchNpadForSixAxis.store(2, std::memory_order_relaxed);
    StarboardCtr::HdRumble::NotifyActiveInputHandheld(false);
  }
}

struct SwitchNpadDirectSticks {
  bool Valid = false;
  int16_t LeftX = 0;
  int16_t LeftY = 0;
  int16_t RightX = 0;
  int16_t RightY = 0;
};

struct SwitchNpadFifoSample {
  Sm3dlNativeGame::FifoEdgeExtractResult Edges{};
  SwitchNpadDirectSticks Sticks{};
};

struct SwitchNpadFifoReader {
  Sm3dlNativeGame::FifoEdgeCursor HandheldCursor{};
  Sm3dlNativeGame::FifoEdgeCursor No1Cursor{};
  u32 LastNo1StyleKind = 0U;
  SwitchNpadDirectSticks LastSticks{};

  void Reset() noexcept {
    HandheldCursor.Reset();
    No1Cursor.Reset();
    LastNo1StyleKind = 0U;
    LastSticks = {};
  }

  template <typename NpadState>
  static SwitchNpadDirectSticks ExtractStyleSticks(
      const NpadState *states, size_t count, u32 connectedMask,
      Sm3dlNativeGame::SwitchNpadStyleKind style) noexcept {
    if (count == 0U || (states[0].attributes & connectedMask) == 0U) {
      return {};
    }
    const auto mapped = Sm3dlNativeGame::MapSwitchNpadStyleSticks(
        states[0].analog_stick_l.x, states[0].analog_stick_l.y,
        states[0].analog_stick_r.x, states[0].analog_stick_r.y, style);
    SwitchNpadDirectSticks out{};
    out.Valid = true;
    out.LeftX = mapped.LeftX;
    out.LeftY = mapped.LeftY;
    out.RightX = mapped.RightX;
    out.RightY = mapped.RightY;
    return out;
  }

  template <typename NpadState>
  static Sm3dlNativeGame::FifoEdgeExtractResult ExtractStates(
      const NpadState *states, size_t count, u32 connectedMask,
      Sm3dlNativeGame::SwitchNpadStyleKind style,
      Sm3dlNativeGame::FifoEdgeCursor &cursor) noexcept {
    if (count == 0U || (states[0].attributes & connectedMask) == 0U) {
      cursor.Reset();
      return {};
    }
    const bool crossed =
        Ship::ConnectedPhysicalDeviceManager::SwitchCrossedShoulders();
    std::array<Sm3dlNativeGame::FifoButtonSample, 16> samples{};
    size_t validCount = 0U;
    const size_t n = std::min(count, samples.size());
    for (size_t i = 0U; i < n; ++i) {
      if ((states[i].attributes & connectedMask) == 0U) {
        break;
      }
      samples[validCount++] = {
          states[i].sampling_number,
          Sm3dlNativeGame::MapSwitchNpadStyleButtonsToGamepadMask(
              states[i].buttons, style, crossed),
      };
    }
    if (validCount == 0U) {
      cursor.Reset();
      return {};
    }
    return Sm3dlNativeGame::ExtractChronologicalFifoEdges(
        std::span<const Sm3dlNativeGame::FifoButtonSample>(samples.data(), validCount),
        cursor, true);
  }

  SwitchNpadFifoSample SampleWithSticks() noexcept {
    constexpr u32 kConnectedMask = static_cast<u32>(HidNpadAttribute_IsConnected);
    constexpr u32 kJoyDualConnectedMask =
        static_cast<u32>(HidNpadAttribute_IsConnected) |
        static_cast<u32>(HidNpadAttribute_IsLeftConnected) |
        static_cast<u32>(HidNpadAttribute_IsRightConnected);

    Sm3dlNativeGame::FifoEdgeExtractResult hhRes{};
    SwitchNpadDirectSticks hhSticks{};
    if ((hidGetNpadStyleSet(HidNpadIdType_Handheld) & HidNpadStyleTag_NpadHandheld) != 0U) {
      std::array<HidNpadHandheldState, 16> hh{};
      const size_t n = hidGetNpadStatesHandheld(HidNpadIdType_Handheld, hh.data(), hh.size());
      hhRes = ExtractStates(hh.data(), n, kConnectedMask,
                            Sm3dlNativeGame::SwitchNpadStyleKind::Handheld, HandheldCursor);
      hhSticks = ExtractStyleSticks(hh.data(), n, kConnectedMask,
                                    Sm3dlNativeGame::SwitchNpadStyleKind::Handheld);
    } else {
      HandheldCursor.Reset();
    }

    Sm3dlNativeGame::FifoEdgeExtractResult no1Res{};
    SwitchNpadDirectSticks no1Sticks{};
    const u32 no1Style = hidGetNpadStyleSet(HidNpadIdType_No1);
    u32 no1Kind = 0U;
    if ((no1Style & HidNpadStyleTag_NpadFullKey) != 0U) {
      no1Kind = HidNpadStyleTag_NpadFullKey;
    } else if ((no1Style & HidNpadStyleTag_NpadJoyDual) != 0U) {
      no1Kind = HidNpadStyleTag_NpadJoyDual;
    } else if ((no1Style & HidNpadStyleTag_NpadJoyLeft) != 0U) {
      no1Kind = HidNpadStyleTag_NpadJoyLeft;
    } else if ((no1Style & HidNpadStyleTag_NpadJoyRight) != 0U) {
      no1Kind = HidNpadStyleTag_NpadJoyRight;
    }
    if (no1Kind != LastNo1StyleKind) {
      No1Cursor.Reset();
      LastNo1StyleKind = no1Kind;
    }
    if (no1Kind == HidNpadStyleTag_NpadFullKey) {
      std::array<HidNpadFullKeyState, 16> fk{};
      const size_t n = hidGetNpadStatesFullKey(HidNpadIdType_No1, fk.data(), fk.size());
      no1Res = ExtractStates(fk.data(), n, kConnectedMask,
                             Sm3dlNativeGame::SwitchNpadStyleKind::FullKey, No1Cursor);
      no1Sticks = ExtractStyleSticks(fk.data(), n, kConnectedMask,
                                     Sm3dlNativeGame::SwitchNpadStyleKind::FullKey);
    } else if (no1Kind == HidNpadStyleTag_NpadJoyDual) {
      std::array<HidNpadJoyDualState, 16> jd{};
      const size_t n = hidGetNpadStatesJoyDual(HidNpadIdType_No1, jd.data(), jd.size());
      no1Res = ExtractStates(jd.data(), n, kJoyDualConnectedMask,
                             Sm3dlNativeGame::SwitchNpadStyleKind::JoyDual, No1Cursor);
      no1Sticks = ExtractStyleSticks(jd.data(), n, kJoyDualConnectedMask,
                                     Sm3dlNativeGame::SwitchNpadStyleKind::JoyDual);
    } else if (no1Kind == HidNpadStyleTag_NpadJoyLeft) {
      std::array<HidNpadJoyLeftState, 16> jl{};
      const size_t n = hidGetNpadStatesJoyLeft(HidNpadIdType_No1, jl.data(), jl.size());
      no1Res = ExtractStates(jl.data(), n, kConnectedMask,
                             Sm3dlNativeGame::SwitchNpadStyleKind::JoyLeft, No1Cursor);
      no1Sticks = ExtractStyleSticks(jl.data(), n, kConnectedMask,
                                     Sm3dlNativeGame::SwitchNpadStyleKind::JoyLeft);
    } else if (no1Kind == HidNpadStyleTag_NpadJoyRight) {
      std::array<HidNpadJoyRightState, 16> jr{};
      const size_t n = hidGetNpadStatesJoyRight(HidNpadIdType_No1, jr.data(), jr.size());
      no1Res = ExtractStates(jr.data(), n, kConnectedMask,
                             Sm3dlNativeGame::SwitchNpadStyleKind::JoyRight, No1Cursor);
      no1Sticks = ExtractStyleSticks(jr.data(), n, kConnectedMask,
                                     Sm3dlNativeGame::SwitchNpadStyleKind::JoyRight);
    }

    SwitchNpadFifoSample out{};
    if (no1Sticks.Valid && !hhSticks.Valid) {
      out.Sticks = no1Sticks;
    } else if (hhSticks.Valid && !no1Sticks.Valid) {
      out.Sticks = hhSticks;
    } else if (hhSticks.Valid && no1Sticks.Valid) {
      const auto stickMag = [](const SwitchNpadDirectSticks &s) noexcept -> int32_t {
        return std::abs(static_cast<int32_t>(s.LeftX)) +
               std::abs(static_cast<int32_t>(s.LeftY)) +
               std::abs(static_cast<int32_t>(s.RightX)) +
               std::abs(static_cast<int32_t>(s.RightY));
      };
      const int32_t hhMag = stickMag(hhSticks);
      const int32_t no1Mag = stickMag(no1Sticks);
      if (no1Mag > hhMag + 2000) {
        out.Sticks = no1Sticks;
      } else if (hhMag > no1Mag + 2000) {
        out.Sticks = hhSticks;
      } else {
        const int activeNpad =
            gLastActiveSwitchNpadForSixAxis.load(std::memory_order_relaxed);
        const bool preferHandheld =
            (activeNpad == 1) ||
            (activeNpad == 0 &&
             appletGetOperationMode() == AppletOperationMode_Handheld);
        out.Sticks = preferHandheld ? hhSticks : no1Sticks;
      }
    }
    LastSticks = out.Sticks;

    if (no1Res.HasSamples && !hhRes.HasSamples) {
      out.Edges = no1Res;
      return out;
    }
    if (hhRes.HasSamples && !no1Res.HasSamples) {
      out.Edges = hhRes;
      return out;
    }
    if (!hhRes.HasSamples && !no1Res.HasSamples) {
      return out;
    }
    Sm3dlNativeGame::FifoEdgeExtractResult merged{};
    merged.HasSamples = true;
    merged.LatestButtons = hhRes.LatestButtons | no1Res.LatestButtons;
    merged.RisingEdges = hhRes.RisingEdges | no1Res.RisingEdges;
    merged.FallingEdges = hhRes.FallingEdges | no1Res.FallingEdges;
    merged.DiscontinuityReset = hhRes.DiscontinuityReset || no1Res.DiscontinuityReset;
    const bool no1Active =
        (no1Res.RisingEdges | no1Res.FallingEdges | no1Res.LatestButtons) != 0U;
    const bool hhActive =
        (hhRes.RisingEdges | hhRes.FallingEdges | hhRes.LatestButtons) != 0U;
    if (no1Active && !hhActive) {
      merged.SubFrameSamples = no1Res.SubFrameSamples;
      merged.SubFrameCount = no1Res.SubFrameCount;
    } else if (hhActive && !no1Active) {
      merged.SubFrameSamples = hhRes.SubFrameSamples;
      merged.SubFrameCount = hhRes.SubFrameCount;
    } else {
      const auto &primary = no1Res.SubFrameCount >= hhRes.SubFrameCount ? no1Res : hhRes;
      const uint32_t otherLatest =
          (&primary == &no1Res) ? hhRes.LatestButtons : no1Res.LatestButtons;
      merged.SubFrameCount = primary.SubFrameCount;
      for (size_t i = 0U; i < primary.SubFrameCount; ++i) {
        merged.SubFrameSamples[i] = primary.SubFrameSamples[i] | otherLatest;
      }
    }
    out.Edges = merged;
    return out;
  }

  SwitchNpadDirectSticks SampleSticksOnly() noexcept {
    constexpr u32 kConnectedMask = static_cast<u32>(HidNpadAttribute_IsConnected);
    constexpr u32 kJoyDualConnectedMask =
        static_cast<u32>(HidNpadAttribute_IsConnected) |
        static_cast<u32>(HidNpadAttribute_IsLeftConnected) |
        static_cast<u32>(HidNpadAttribute_IsRightConnected);
    SwitchNpadDirectSticks hhSticks{};
    if ((hidGetNpadStyleSet(HidNpadIdType_Handheld) & HidNpadStyleTag_NpadHandheld) != 0U) {
      HidNpadHandheldState hh{};
      const size_t n = hidGetNpadStatesHandheld(HidNpadIdType_Handheld, &hh, 1U);
      hhSticks = ExtractStyleSticks(&hh, n, kConnectedMask,
                                    Sm3dlNativeGame::SwitchNpadStyleKind::Handheld);
    }
    SwitchNpadDirectSticks no1Sticks{};
    const u32 no1Style = hidGetNpadStyleSet(HidNpadIdType_No1);
    if ((no1Style & HidNpadStyleTag_NpadFullKey) != 0U) {
      HidNpadFullKeyState fk{};
      const size_t n = hidGetNpadStatesFullKey(HidNpadIdType_No1, &fk, 1U);
      no1Sticks = ExtractStyleSticks(&fk, n, kConnectedMask,
                                     Sm3dlNativeGame::SwitchNpadStyleKind::FullKey);
    } else if ((no1Style & HidNpadStyleTag_NpadJoyDual) != 0U) {
      HidNpadJoyDualState jd{};
      const size_t n = hidGetNpadStatesJoyDual(HidNpadIdType_No1, &jd, 1U);
      no1Sticks = ExtractStyleSticks(&jd, n, kJoyDualConnectedMask,
                                     Sm3dlNativeGame::SwitchNpadStyleKind::JoyDual);
    } else if ((no1Style & HidNpadStyleTag_NpadJoyLeft) != 0U) {
      HidNpadJoyLeftState jl{};
      const size_t n = hidGetNpadStatesJoyLeft(HidNpadIdType_No1, &jl, 1U);
      no1Sticks = ExtractStyleSticks(&jl, n, kConnectedMask,
                                     Sm3dlNativeGame::SwitchNpadStyleKind::JoyLeft);
    } else if ((no1Style & HidNpadStyleTag_NpadJoyRight) != 0U) {
      HidNpadJoyRightState jr{};
      const size_t n = hidGetNpadStatesJoyRight(HidNpadIdType_No1, &jr, 1U);
      no1Sticks = ExtractStyleSticks(&jr, n, kConnectedMask,
                                     Sm3dlNativeGame::SwitchNpadStyleKind::JoyRight);
    }
    SwitchNpadDirectSticks out{};
    if (no1Sticks.Valid && !hhSticks.Valid) {
      out = no1Sticks;
    } else if (hhSticks.Valid && !no1Sticks.Valid) {
      out = hhSticks;
    } else if (hhSticks.Valid && no1Sticks.Valid) {
      const auto stickMag = [](const SwitchNpadDirectSticks &s) noexcept -> int32_t {
        return std::abs(static_cast<int32_t>(s.LeftX)) +
               std::abs(static_cast<int32_t>(s.LeftY)) +
               std::abs(static_cast<int32_t>(s.RightX)) +
               std::abs(static_cast<int32_t>(s.RightY));
      };
      const int32_t hhMag = stickMag(hhSticks);
      const int32_t no1Mag = stickMag(no1Sticks);
      if (no1Mag > hhMag + 2000) {
        out = no1Sticks;
      } else if (hhMag > no1Mag + 2000) {
        out = hhSticks;
      } else {
        const int activeNpad =
            gLastActiveSwitchNpadForSixAxis.load(std::memory_order_relaxed);
        const bool preferHandheld =
            (activeNpad == 1) ||
            (activeNpad == 0 &&
             appletGetOperationMode() == AppletOperationMode_Handheld);
        out = preferHandheld ? hhSticks : no1Sticks;
      }
    }
    if (out.Valid) {
      LastSticks = out;
    }
    return out.Valid ? out : LastSticks;
  }

  Sm3dlNativeGame::FifoEdgeExtractResult Sample() noexcept {
    return SampleWithSticks().Edges;
  }
};

SwitchNpadFifoReader &SwitchNpadFifo() noexcept {
  static SwitchNpadFifoReader reader;
  return reader;
}

} // namespace
#endif

namespace {
bool DirectPollEnabled() {
  static const bool directPoll = [] {
#if defined(__SWITCH__)
    std::ifstream file(StarboardCtr::GetTitleIdentity().SwitchConfigPath("input_direct_poll"));
    char first = '1';
    if (file) file.get(first);
    return first != '0';
#else
    const char *value = std::getenv("SM3DL_INPUT_DIRECT_POLL");
    return value == nullptr || value[0] != '0';
#endif
  }();
  return directPoll;
}

// ControllerTapLatch (sm3dl_native_controller_tap_latch.h):
// Enabled by default on desktop unless config/controller_tap_latch starts with
// '0' or SM3DL_INPUT_TAP_LATCH=0. On Switch, SwitchNpadFifoReader provides
// direct 200 Hz Horizon HID edges by default; config/input_tap_latch opts into
// SDL event watch as well if requested.
bool ControllerTapLatchEnabled() {
  static const bool enabled = [] {
#if defined(__SWITCH__)
    std::ifstream file(StarboardCtr::GetTitleIdentity().SwitchConfigPath("input_tap_latch"));
    if (!file) return false;
    char first = '1';
    file.get(first);
    return first != '0';
#else
    if (const char *value = std::getenv("SM3DL_INPUT_TAP_LATCH")) {
      return value[0] != '0';
    }
    std::ifstream file("config/controller_tap_latch");
    if (file) {
      char first = '1';
      if (file.get(first) && first == '0') return false;
    }
    return true;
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
  } else if (event->type == SDL_CONTROLLERBUTTONUP) {
    ControllerTaps().ObserveButtonUp(event->cbutton.which, event->cbutton.button);
  } else if (event->type == SDL_CONTROLLERAXISMOTION &&
             (event->caxis.axis == SDL_CONTROLLER_AXIS_TRIGGERLEFT ||
              event->caxis.axis == SDL_CONTROLLER_AXIS_TRIGGERRIGHT)) {
    ControllerTaps().ObserveTrigger(event->caxis.which,
                                    event->caxis.axis == SDL_CONTROLLER_AXIS_TRIGGERLEFT,
                                    event->caxis.value);
  }
  return 0;
}

// Maps a GamepadButton bitmask (bits 0..16, matching ControllerTapLatch and
// MapSwitchNpadButtonsToGamepadMask) through config.Bindings into 3DS HID
// button bits (excluding Start by default, since P1 uses StartButtonLatch).
// The table itself lives in starboard_button_mapping.h, so a title that reads
// another player's controller directly gets exactly this mapping.
static_assert(StarboardCtr::kButtonMappingGamepadBits ==
              static_cast<unsigned>(Sm3dlNativeGame::ControllerTapLatch::kRightTrigger) + 1U);
[[nodiscard]] uint32_t MapGamepadMaskToCtrHidButtons(
    uint32_t gamepadMask,
    const Sm3dlNativeGame::NativeControlConfig &config,
    bool includeStart = false) noexcept {
  return StarboardCtr::MapGamepadMaskThroughBindings(gamepadMask, config, includeStart);
}

// The bindings a single sideways Joy-Con plays with: `base` with its own
// Button Mapping profile (starboard_single_joycon_mapping.h) in place of the
// full controller's gamepad bindings, so editing one never changes the other.
// Rebuilt only when the base configuration, the profile or `key` changes
// (one cached copy for Player 1's effective config, one for the co-op base).
[[nodiscard]] const Sm3dlNativeGame::NativeControlConfig &SingleJoyConBindingsFor(
    const Sm3dlNativeGame::NativeControlConfig &base, int64_t key = 0) {
  struct Entry {
    const Sm3dlNativeGame::NativeControlConfig *Base = nullptr;
    uint64_t BaseRevision = ~uint64_t{0U};
    uint64_t ProfileRevision = ~uint64_t{0U};
    int64_t Key = 0;
    Sm3dlNativeGame::NativeControlConfig Config{};
  };
  static std::array<Entry, 2U> cache{};
  static size_t nextVictim = 0U;
  uint64_t baseRevision = 0U;
  (void)StarboardCtr::ActiveButtonMappingPublished(&baseRevision);
  const uint64_t profileRevision = StarboardCtr::ActiveSingleJoyConMappingRevision();
  for (auto &e : cache) {
    if (e.Base == &base && e.Key == key && e.BaseRevision == baseRevision &&
        e.ProfileRevision == profileRevision) {
      return e.Config;
    }
  }
  Entry *slot = nullptr;
  for (auto &e : cache) {
    if (e.Base == &base) slot = &e;
  }
  if (slot == nullptr) {
    slot = &cache[nextVictim];
    nextVictim = (nextVictim + 1U) % cache.size();
  }
  slot->Base = &base;
  slot->Key = key;
  slot->BaseRevision = baseRevision;
  slot->ProfileRevision = profileRevision;
  slot->Config = StarboardCtr::SingleJoyConControlConfig(base, StarboardCtr::ActiveSingleJoyConMapping());
  return slot->Config;
}

[[nodiscard]] uint32_t RawSdlButtonsToGamepadMask(uint32_t rawPadButtons) noexcept {
  // rawPadButtons stores SDL_CONTROLLER_BUTTON_* in bits 0..14 and triggers
  // in bits 30/31; convert to GamepadButton bitmask 0..16.
  uint32_t mask = rawPadButtons & 0x7FFFU;
  if ((rawPadButtons & (uint32_t{1U} << 30)) != 0U) {
    mask |= uint32_t{1U} << Sm3dlNativeGame::ControllerTapLatch::kLeftTrigger;
  }
  if ((rawPadButtons & (uint32_t{1U} << 31)) != 0U) {
    mask |= uint32_t{1U} << Sm3dlNativeGame::ControllerTapLatch::kRightTrigger;
  }
  return mask;
}

[[nodiscard]] bool ActionMapsToStepLatchedHidButton(
    Sm3dlNativeGame::NativeControlAction action) noexcept {
  if (action == Sm3dlNativeGame::NativeControlAction::Start) {
    return false;
  }
  ThreeDsRecomp::Input::DigitalControl control{};
  if (!Sm3dlNativeGame::MapNativeControlActionToThreeDsControl(action, &control)) {
    return false;
  }
  const auto route = ThreeDsRecomp::Input::NativeRouteFor(control);
  return route.Channel == ThreeDsRecomp::Input::NativeChannelKind::StandardHidButton ||
         route.Channel == ThreeDsRecomp::Input::NativeChannelKind::ExtraHidButton;
}

struct BindingCaptureTimerState {
  std::chrono::steady_clock::time_point Deadline{};
  bool Armed = false;
};

BindingCaptureTimerState &BindingCaptureTimer() noexcept {
  static BindingCaptureTimerState state;
  return state;
}

#if defined(__SWITCH__)
[[nodiscard]] Sm3dlNativeGame::SwitchNpadStyleKind
DetectSwitchNpadStyleKind(HidNpadIdType npadId) noexcept {
  const u32 style = hidGetNpadStyleSet(npadId);
  if ((style & HidNpadStyleTag_NpadFullKey) != 0U) {
    return Sm3dlNativeGame::SwitchNpadStyleKind::FullKey;
  }
  if ((style & HidNpadStyleTag_NpadJoyDual) != 0U) {
    return Sm3dlNativeGame::SwitchNpadStyleKind::JoyDual;
  }
  if ((style & HidNpadStyleTag_NpadJoyLeft) != 0U) {
    return Sm3dlNativeGame::SwitchNpadStyleKind::JoyLeft;
  }
  if ((style & HidNpadStyleTag_NpadJoyRight) != 0U) {
    return Sm3dlNativeGame::SwitchNpadStyleKind::JoyRight;
  }
  return Sm3dlNativeGame::SwitchNpadStyleKind::None;
}

[[nodiscard]] bool SwitchHorizonHorizontalHold() noexcept {
  HidNpadJoyHoldType holdType = HidNpadJoyHoldType_Vertical;
  (void)hidGetNpadJoyHoldType(&holdType);
  return holdType == HidNpadJoyHoldType_Horizontal;
}

[[nodiscard]] uint32_t MapSwitchNpadButtonsToCoopRawButtons(
    uint64_t npadButtons,
    Sm3dlNativeGame::SwitchNpadStyleKind style,
    bool horizonHorizontalHold) noexcept {
  namespace Btn = starboard::coop::Btn;
  const uint32_t gb = Sm3dlNativeGame::MapSwitchNpadStyleButtonsToGamepadMask(
      npadButtons, style,
      Ship::ConnectedPhysicalDeviceManager::SwitchCrossedShoulders(),
      horizonHorizontalHold);
  const auto hasGb = [gb](unsigned bit) noexcept {
    return (gb & (uint32_t{1U} << bit)) != 0U;
  };
  uint32_t out = 0U;
  if (hasGb(0U)) out |= Btn::FaceEast;   // A
  if (hasGb(1U)) out |= Btn::FaceSouth;  // B
  if (hasGb(2U)) out |= Btn::FaceNorth;  // X
  if (hasGb(3U)) out |= Btn::FaceWest;   // Y
  if (hasGb(7U)) out |= Btn::StickL;
  if (hasGb(8U)) out |= Btn::StickR;
  if (hasGb(11U)) out |= Btn::DUp;
  if (hasGb(12U)) out |= Btn::DDown;
  if (hasGb(13U)) out |= Btn::DLeft;
  if (hasGb(14U)) out |= Btn::DRight;
  if (Sm3dlNativeGame::IsSwitchNpadSidewaysStyle(style)) {
    const bool sl = (style == Sm3dlNativeGame::SwitchNpadStyleKind::JoyLeft)
                        ? ((npadButtons & (uint64_t{1U} << 24U)) != 0U)
                        : ((npadButtons & (uint64_t{1U} << 26U)) != 0U);
    const bool sr = (style == Sm3dlNativeGame::SwitchNpadStyleKind::JoyLeft)
                        ? ((npadButtons & (uint64_t{1U} << 25U)) != 0U)
                        : ((npadButtons & (uint64_t{1U} << 27U)) != 0U);
    if (sl) out |= Btn::SL | Btn::L;
    if (sr) out |= Btn::SR | Btn::R;
    // Both single sideways Left (-) and Right (+) hold cleanly to leave (Btn::Minus).
    if (hasGb(6U)) out |= Btn::Plus | Btn::Minus;
    if (hasGb(4U)) out |= Btn::Minus;
    return out;
  }
  const bool physL = (npadButtons & (uint64_t{1U} << 6U)) != 0U;
  const bool physR = (npadButtons & (uint64_t{1U} << 7U)) != 0U;
  const bool zl = (npadButtons & (uint64_t{1U} << 8U)) != 0U;
  const bool zr = (npadButtons & (uint64_t{1U} << 9U)) != 0U;
  const bool bothZ = zl && zr;
  if (physL || bothZ) out |= Btn::L;
  if (physR || bothZ) out |= Btn::R;
  if (zl) out |= Btn::ZL;
  if (zr) out |= Btn::ZR;
  if (hasGb(6U)) out |= Btn::Plus;
  if (hasGb(4U)) out |= Btn::Minus;
  return out;
}

struct SwitchCoopNpadSample {
  bool Connected = false;
  bool Sideways = false;
  Sm3dlNativeGame::FifoEdgeExtractResult Edges{};
  Sm3dlNativeGame::SwitchNpadMappedStick Sticks{};
};

struct SwitchCoopNpadSlotReader {
  uint32_t LastDeviceId = 0xFFFFFFFFU;
  Sm3dlNativeGame::SwitchNpadStyleKind LastStyle =
      Sm3dlNativeGame::SwitchNpadStyleKind::None;
  Sm3dlNativeGame::FifoEdgeCursor Cursor{};

  void Reset() noexcept {
    LastDeviceId = 0xFFFFFFFFU;
    LastStyle = Sm3dlNativeGame::SwitchNpadStyleKind::None;
    Cursor.Reset();
  }

  template <typename NpadState>
  static SwitchCoopNpadSample ExtractSlot(
      const NpadState *states, size_t count, u32 connectedMask,
      Sm3dlNativeGame::SwitchNpadStyleKind style,
      bool horizonHorizontalHold,
      Sm3dlNativeGame::FifoEdgeCursor &cursor) noexcept {
    if (count == 0U || (states[0].attributes & connectedMask) == 0U) {
      cursor.Reset();
      return {};
    }
    const bool crossed =
        Ship::ConnectedPhysicalDeviceManager::SwitchCrossedShoulders();
    std::array<Sm3dlNativeGame::FifoButtonSample, 16> samples{};
    size_t validCount = 0U;
    const size_t n = std::min(count, samples.size());
    for (size_t i = 0U; i < n; ++i) {
      if ((states[i].attributes & connectedMask) == 0U) {
        break;
      }
      // A single sideways Joy-Con's stick click is reserved for the Settings
      // shortcut: strip it (and Minus / Plus while it is held) before the
      // seat's bindings map its buttons.
      samples[validCount++] = {
          states[i].sampling_number,
          Sm3dlNativeGame::StripSingleJoyConSettingsStick(
              Sm3dlNativeGame::MapSwitchNpadStyleButtonsToGamepadMask(
                  states[i].buttons, style, crossed, horizonHorizontalHold),
              style),
      };
    }
    if (validCount == 0U) {
      cursor.Reset();
      return {};
    }
    SwitchCoopNpadSample out{};
    out.Connected = true;
    out.Sideways = Sm3dlNativeGame::IsSwitchNpadSidewaysStyle(style);
    out.Edges = Sm3dlNativeGame::ExtractChronologicalFifoEdges(
        std::span<const Sm3dlNativeGame::FifoButtonSample>(samples.data(), validCount),
        cursor, true);
    out.Sticks = Sm3dlNativeGame::MapSwitchNpadStyleSticks(
        states[0].analog_stick_l.x, states[0].analog_stick_l.y,
        states[0].analog_stick_r.x, states[0].analog_stick_r.y,
        style, horizonHorizontalHold);
    return out;
  }

  SwitchCoopNpadSample SampleDevice(uint32_t deviceId) noexcept {
    if (deviceId > 7U) {
      Reset();
      return {};
    }
    const auto npadId = static_cast<HidNpadIdType>(HidNpadIdType_No1 + deviceId);
    const auto style = DetectSwitchNpadStyleKind(npadId);
    if (deviceId != LastDeviceId || style != LastStyle) {
      Cursor.Reset();
      LastDeviceId = deviceId;
      LastStyle = style;
    }
    constexpr u32 kConnectedMask = static_cast<u32>(HidNpadAttribute_IsConnected);
    constexpr u32 kJoyDualConnectedMask =
        static_cast<u32>(HidNpadAttribute_IsConnected) |
        static_cast<u32>(HidNpadAttribute_IsLeftConnected) |
        static_cast<u32>(HidNpadAttribute_IsRightConnected);
    const bool horiz = SwitchHorizonHorizontalHold();
    if (style == Sm3dlNativeGame::SwitchNpadStyleKind::FullKey) {
      std::array<HidNpadFullKeyState, 16> fk{};
      const size_t n = hidGetNpadStatesFullKey(npadId, fk.data(), fk.size());
      return ExtractSlot(fk.data(), n, kConnectedMask, style, horiz, Cursor);
    }
    if (style == Sm3dlNativeGame::SwitchNpadStyleKind::JoyDual) {
      std::array<HidNpadJoyDualState, 16> jd{};
      const size_t n = hidGetNpadStatesJoyDual(npadId, jd.data(), jd.size());
      return ExtractSlot(jd.data(), n, kJoyDualConnectedMask, style, horiz, Cursor);
    }
    if (style == Sm3dlNativeGame::SwitchNpadStyleKind::JoyLeft) {
      std::array<HidNpadJoyLeftState, 16> jl{};
      const size_t n = hidGetNpadStatesJoyLeft(npadId, jl.data(), jl.size());
      return ExtractSlot(jl.data(), n, kConnectedMask, style, horiz, Cursor);
    }
    if (style == Sm3dlNativeGame::SwitchNpadStyleKind::JoyRight) {
      std::array<HidNpadJoyRightState, 16> jr{};
      const size_t n = hidGetNpadStatesJoyRight(npadId, jr.data(), jr.size());
      return ExtractSlot(jr.data(), n, kConnectedMask, style, horiz, Cursor);
    }
    return {};
  }
};

[[nodiscard]] bool ReadSwitchNpadCandidate(
    uint32_t deviceId, bool &connectedOut, bool &sidewaysOut,
    uint32_t &rawButtonsOut) noexcept {
  connectedOut = false;
  sidewaysOut = false;
  rawButtonsOut = 0U;
  if (deviceId > 7U) {
    return false;
  }
  const auto npadId = static_cast<HidNpadIdType>(HidNpadIdType_No1 + deviceId);
  const auto style = DetectSwitchNpadStyleKind(npadId);
  if (style == Sm3dlNativeGame::SwitchNpadStyleKind::None) {
    return false;
  }
  constexpr u32 kConnectedMask = static_cast<u32>(HidNpadAttribute_IsConnected);
  constexpr u32 kJoyDualConnectedMask =
      static_cast<u32>(HidNpadAttribute_IsConnected) |
      static_cast<u32>(HidNpadAttribute_IsLeftConnected) |
      static_cast<u32>(HidNpadAttribute_IsRightConnected);
  const bool horiz = SwitchHorizonHorizontalHold();
  u64 buttons = 0U;
  bool conn = false;
  if (style == Sm3dlNativeGame::SwitchNpadStyleKind::FullKey) {
    HidNpadFullKeyState st{};
    conn = hidGetNpadStatesFullKey(npadId, &st, 1U) > 0U &&
           (st.attributes & kConnectedMask) != 0U;
    buttons = st.buttons;
  } else if (style == Sm3dlNativeGame::SwitchNpadStyleKind::JoyDual) {
    HidNpadJoyDualState st{};
    conn = hidGetNpadStatesJoyDual(npadId, &st, 1U) > 0U &&
           (st.attributes & kJoyDualConnectedMask) != 0U;
    buttons = st.buttons;
  } else if (style == Sm3dlNativeGame::SwitchNpadStyleKind::JoyLeft) {
    HidNpadJoyLeftState st{};
    conn = hidGetNpadStatesJoyLeft(npadId, &st, 1U) > 0U &&
           (st.attributes & kConnectedMask) != 0U;
    buttons = st.buttons;
  } else if (style == Sm3dlNativeGame::SwitchNpadStyleKind::JoyRight) {
    HidNpadJoyRightState st{};
    conn = hidGetNpadStatesJoyRight(npadId, &st, 1U) > 0U &&
           (st.attributes & kConnectedMask) != 0U;
    buttons = st.buttons;
  }
  connectedOut = conn;
  sidewaysOut = Sm3dlNativeGame::IsSwitchNpadSidewaysStyle(style);
  rawButtonsOut = conn ? MapSwitchNpadButtonsToCoopRawButtons(buttons, style, horiz) : 0U;
  return conn;
}

// Read-only latest-sample peek of a Switch Npad slot (No1..No8) for Settings
// menu shortcut detection and navigation. Never touches any co-op FIFO cursor,
// so Player 2's 200 Hz gameplay button edges stay intact. A single sideways
// Joy-Con reports its stick click as Buttons::SideStick (never L3) and
// `sidewaysOut` tells the caller it is one.
// `captureRawOut` receives the rotated buttons in PollNativeA32Input's raw SDL
// layout (GamepadMaskToRawSdlButtons, Settings stick stripped) for Button
// Mapping capture.
[[nodiscard]] bool PeekSwitchNpadMenuButtons(
    uint32_t deviceId, bool crossShoulders,
    Sm3dlNativeGame::SettingsMenu::Buttons &out,
    int &stickDirX, int &stickDirY, uint32_t &captureRawOut,
    bool *sidewaysOut = nullptr) noexcept {
  out = {};
  captureRawOut = 0U;
  if (sidewaysOut != nullptr) *sidewaysOut = false;
  if (deviceId > 7U) {
    stickDirX = 0;
    stickDirY = 0;
    return false;
  }
  const auto npadId = static_cast<HidNpadIdType>(HidNpadIdType_No1 + deviceId);
  const auto style = DetectSwitchNpadStyleKind(npadId);
  if (style == Sm3dlNativeGame::SwitchNpadStyleKind::None) {
    stickDirX = 0;
    stickDirY = 0;
    return false;
  }
  constexpr u32 kConnectedMask = static_cast<u32>(HidNpadAttribute_IsConnected);
  constexpr u32 kJoyDualConnectedMask =
      static_cast<u32>(HidNpadAttribute_IsConnected) |
      static_cast<u32>(HidNpadAttribute_IsLeftConnected) |
      static_cast<u32>(HidNpadAttribute_IsRightConnected);
  const bool horiz = SwitchHorizonHorizontalHold();
  u64 buttons = 0U;
  s32 lx = 0, ly = 0, rx = 0, ry = 0;
  bool conn = false;
  if (style == Sm3dlNativeGame::SwitchNpadStyleKind::FullKey) {
    HidNpadFullKeyState st{};
    conn = hidGetNpadStatesFullKey(npadId, &st, 1U) > 0U &&
           (st.attributes & kConnectedMask) != 0U;
    buttons = st.buttons;
    lx = st.analog_stick_l.x;
    ly = st.analog_stick_l.y;
    rx = st.analog_stick_r.x;
    ry = st.analog_stick_r.y;
  } else if (style == Sm3dlNativeGame::SwitchNpadStyleKind::JoyDual) {
    HidNpadJoyDualState st{};
    conn = hidGetNpadStatesJoyDual(npadId, &st, 1U) > 0U &&
           (st.attributes & kJoyDualConnectedMask) != 0U;
    buttons = st.buttons;
    lx = st.analog_stick_l.x;
    ly = st.analog_stick_l.y;
    rx = st.analog_stick_r.x;
    ry = st.analog_stick_r.y;
  } else if (style == Sm3dlNativeGame::SwitchNpadStyleKind::JoyLeft) {
    HidNpadJoyLeftState st{};
    conn = hidGetNpadStatesJoyLeft(npadId, &st, 1U) > 0U &&
           (st.attributes & kConnectedMask) != 0U;
    buttons = st.buttons;
    lx = st.analog_stick_l.x;
    ly = st.analog_stick_l.y;
  } else if (style == Sm3dlNativeGame::SwitchNpadStyleKind::JoyRight) {
    HidNpadJoyRightState st{};
    conn = hidGetNpadStatesJoyRight(npadId, &st, 1U) > 0U &&
           (st.attributes & kConnectedMask) != 0U;
    buttons = st.buttons;
    rx = st.analog_stick_r.x;
    ry = st.analog_stick_r.y;
  }
  if (!conn) {
    stickDirX = 0;
    stickDirY = 0;
    return false;
  }
  const uint32_t mask = Sm3dlNativeGame::MapSwitchNpadStyleButtonsToGamepadMask(
      buttons, style, crossShoulders, horiz);
  const auto sticks = Sm3dlNativeGame::MapSwitchNpadStyleSticks(
      lx, ly, rx, ry, style, horiz);
  const auto bitHeld = [mask](int bit) noexcept {
    return (mask & (uint32_t{1U} << static_cast<unsigned>(bit))) != 0U;
  };
  const bool isSideways = Sm3dlNativeGame::IsSwitchNpadSidewaysStyle(style);
  using B = Sm3dlNativeGame::ControllerTapLatch;
  out.L3 = !isSideways && bitHeld(SDL_CONTROLLER_BUTTON_LEFTSTICK);
  out.R3 = bitHeld(SDL_CONTROLLER_BUTTON_RIGHTSTICK);
  out.SideStick = Sm3dlNativeGame::SingleJoyConSettingsStickHeld(mask, style);
  if (sidewaysOut != nullptr) *sidewaysOut = isSideways;
  captureRawOut = Sm3dlNativeGame::GamepadMaskToRawSdlButtons(
      Sm3dlNativeGame::StripSingleJoyConSettingsStick(mask, style));
  out.Up = !isSideways && bitHeld(SDL_CONTROLLER_BUTTON_DPAD_UP);
  out.Down = bitHeld(SDL_CONTROLLER_BUTTON_DPAD_DOWN);
  out.Left = bitHeld(SDL_CONTROLLER_BUTTON_DPAD_LEFT);
  out.Right = bitHeld(SDL_CONTROLLER_BUTTON_DPAD_RIGHT);
  out.A = bitHeld(SDL_CONTROLLER_BUTTON_A);
  out.B = bitHeld(SDL_CONTROLLER_BUTTON_B);
  out.X = bitHeld(SDL_CONTROLLER_BUTTON_X);
  out.Y = bitHeld(SDL_CONTROLLER_BUTTON_Y);
  if (crossShoulders && !isSideways) {
    out.L = bitHeld(B::kLeftTrigger);
    out.R = bitHeld(B::kRightTrigger);
    out.ZL = bitHeld(SDL_CONTROLLER_BUTTON_LEFTSHOULDER);
    out.ZR = bitHeld(SDL_CONTROLLER_BUTTON_RIGHTSHOULDER);
  } else {
    out.L = bitHeld(SDL_CONTROLLER_BUTTON_LEFTSHOULDER);
    out.R = bitHeld(SDL_CONTROLLER_BUTTON_RIGHTSHOULDER);
    out.ZL = bitHeld(B::kLeftTrigger);
    out.ZR = bitHeld(B::kRightTrigger);
  }
  out.Plus = bitHeld(SDL_CONTROLLER_BUTTON_START);
  out.Minus = bitHeld(SDL_CONTROLLER_BUTTON_BACK);
  const int engage = 32767 / 2;
  const int release = 32767 * 3 / 10;
  const auto updateAxis = [engage, release](int axis, int &dir) noexcept {
    if (axis <= -engage) dir = -1;
    else if (axis >= engage) dir = 1;
    else if (std::abs(axis) < release) dir = 0;
    else if ((dir < 0) != (axis < 0)) dir = 0;
  };
  // Horizon Npad LeftY is +up, while SDL_CONTROLLER_AXIS_LEFTY is -up.
  updateAxis(-static_cast<int>(sticks.LeftY), stickDirY);
  updateAxis(static_cast<int>(sticks.LeftX), stickDirX);
  out.Up = out.Up || stickDirY < 0;
  out.Down = out.Down || stickDirY > 0;
  out.Left = out.Left || stickDirX < 0;
  out.Right = out.Right || stickDirX > 0;
  return true;
}
#endif

// ---- Extra controller ports (starboard_coop_input.h) ----
//
// While a title asks for extra ports, every controller other than Player 1's
// is offered one; the seat bookkeeping (join chord, leave hold, reconnect
// grace) is StarboardCtr::CoopPortSeats. A seated controller goes through
// Player 1's button mapping (MapNativeControlInput with the same bindings and
// dead zones, controller only: no keyboard, mouse, motion or touch) and is
// published once per poll for the title's game thread.
struct CoopExtraPortsState {
  StarboardCtr::CoopPortSeats Seats;
  uint64_t DeviceRevision = ~uint64_t{0U};
  std::vector<std::pair<int32_t, SDL_GameController *>> Pads;
  std::array<Sm3dlNativeGame::NativeRightStickProfileState,
             StarboardCtr::kCoopMaxExtraPorts + 1U>
      RightStick{};
  std::array<Sm3dlNativeGame::StepButtonEdgeLatch,
             StarboardCtr::kCoopMaxExtraPorts + 1U>
      EdgeLatch{};
  std::array<uint32_t, StarboardCtr::kCoopMaxExtraPorts + 1U> LastDelivered{};
  std::array<uint32_t, StarboardCtr::kCoopMaxExtraPorts + 1U> TapLatched{};
  std::array<bool, StarboardCtr::kCoopMaxExtraPorts + 1U> SeatSideways{};
  std::array<uint32_t, 8U> SecondaryShortcutDevices{};
  size_t SecondaryShortcutDeviceCount = 0U;
  // Secondary controllers' held buttons (raw SDL layout: bits 0..14, 30 = LT,
  // 31 = RT; single sideways Joy-Cons rotated, Settings stick stripped),
  // gathered only while Button Mapping capture listens, so any controller can
  // answer a rebind.
  uint32_t SecondaryCaptureRawButtons = 0U;
  [[nodiscard]] bool IsDeviceHoldingSettingsShortcut(uint32_t deviceId) const noexcept {
    for (size_t i = 0U; i < SecondaryShortcutDeviceCount; ++i) {
      if (SecondaryShortcutDevices[i] == deviceId) {
        return true;
      }
    }
    return false;
  }
#if defined(__SWITCH__)
  std::array<SwitchCoopNpadSlotReader, StarboardCtr::kCoopMaxExtraPorts + 1U>
      SwitchFifo{};
#endif
  uint64_t Polls = 0U;
  std::array<uint32_t, StarboardCtr::kCoopMaxExtraPorts + 1U> ToldJoins{};
  std::array<uint32_t, StarboardCtr::kCoopMaxExtraPorts + 1U> ToldLeaves{};
  std::array<bool, StarboardCtr::kCoopMaxExtraPorts + 1U> ToldConnected{};
  bool ToldHowToJoin = false;
  bool Initialized = false;
};

void CoopToast(uint32_t port, const char *what, float seconds = 3.0F) {
  std::string text = "Player ";
  text += std::to_string(port + 1U);
  text += what;
  Sm3dlNativeGame::SettingsMenuRuntime::NotifyStatusToast(std::move(text), seconds);
}

void ToastCoopChanges(CoopExtraPortsState &state, uint32_t port,
                      const StarboardCtr::CoopPortSeats::Seat &seat) {
  const uint32_t joins = state.Seats.JoinsAt(port);
  const uint32_t leaves = state.Seats.LeavesAt(port);
  const bool joined = joins != state.ToldJoins[port];
  const bool left = leaves != state.ToldLeaves[port];
  if (joined && seat.Joined) {
    CoopToast(port, " joined");
  } else if (left && !seat.Joined) {
    CoopToast(port, " left");
  } else if (seat.Joined && state.ToldConnected[port] != seat.Connected) {
    CoopToast(port, seat.Connected ? ": controller back" : ": controller disconnected");
  }
  state.ToldJoins[port] = joins;
  state.ToldLeaves[port] = leaves;
  state.ToldConnected[port] = seat.Connected;
}

CoopExtraPortsState &CoopExtraPorts() noexcept {
  static CoopExtraPortsState state;
  return state;
}

[[nodiscard]] int32_t CoopSeatedInstance(uint32_t port) noexcept {
  const auto seat = CoopExtraPorts().Seats.SeatAt(port);
  return seat.Joined ? static_cast<int32_t>(seat.DeviceId) : -1;
}

[[nodiscard]] uint32_t CoopRawButtons(SDL_GameController *pad,
                                      int16_t triggerThreshold) noexcept {
  namespace Btn = starboard::coop::Btn;
  const auto held = [pad](SDL_GameControllerButton b) noexcept {
    return SDL_GameControllerGetButton(pad, b) != 0;
  };
  const bool leftTrigger =
      SDL_GameControllerGetAxis(pad, SDL_CONTROLLER_AXIS_TRIGGERLEFT) > triggerThreshold;
  const bool rightTrigger =
      SDL_GameControllerGetAxis(pad, SDL_CONTROLLER_AXIS_TRIGGERRIGHT) > triggerThreshold;
  const bool physL = held(SDL_CONTROLLER_BUTTON_LEFTSHOULDER);
  const bool physR = held(SDL_CONTROLLER_BUTTON_RIGHTSHOULDER);
  const bool bothTriggers = leftTrigger && rightTrigger;
  // Accept both physical L+R (including SL+SR on a single sideways Joy-Con) and
  // ZL+ZR as the join chord, even on titles with crossed Switch shoulders.
  const bool l = physL || bothTriggers;
  const bool r = physR || bothTriggers;
  const bool zl = leftTrigger;
  const bool zr = rightTrigger;
  uint32_t out = 0U;
  if (held(SDL_CONTROLLER_BUTTON_A)) out |= Btn::FaceSouth;
  if (held(SDL_CONTROLLER_BUTTON_B)) out |= Btn::FaceEast;
  if (held(SDL_CONTROLLER_BUTTON_X)) out |= Btn::FaceWest;
  if (held(SDL_CONTROLLER_BUTTON_Y)) out |= Btn::FaceNorth;
  if (l) out |= Btn::L;
  if (r) out |= Btn::R;
  if (zl) out |= Btn::ZL;
  if (zr) out |= Btn::ZR;
  if (held(SDL_CONTROLLER_BUTTON_START)) out |= Btn::Plus;
  // On Switch single sideways Joy-Cons, devkitPro SDL2 maps both Left (-) and
  // Right (+) to SDL_CONTROLLER_BUTTON_BACK, so 1s hold cleanly leaves on both.
  if (held(SDL_CONTROLLER_BUTTON_BACK)) out |= Btn::Minus;
  if (held(SDL_CONTROLLER_BUTTON_LEFTSTICK)) out |= Btn::StickL;
  if (held(SDL_CONTROLLER_BUTTON_RIGHTSTICK)) out |= Btn::StickR;
  if (held(SDL_CONTROLLER_BUTTON_DPAD_UP)) out |= Btn::DUp;
  if (held(SDL_CONTROLLER_BUTTON_DPAD_DOWN)) out |= Btn::DDown;
  if (held(SDL_CONTROLLER_BUTTON_DPAD_LEFT)) out |= Btn::DLeft;
  if (held(SDL_CONTROLLER_BUTTON_DPAD_RIGHT)) out |= Btn::DRight;
  return out;
}

[[nodiscard]] StarboardCtr::CoopPortInput
MapCoopPad(SDL_GameController *pad,
           const Sm3dlNativeGame::NativeControlConfig &baseConfig,
           Sm3dlNativeGame::NativeRightStickProfileState &rightStick,
           int16_t triggerThreshold, double samplePeriodSeconds) {
  using namespace Sm3dlNativeGame;
  class PadButtons final : public ThreeDsRecomp::Input::HostButtonSource {
   public:
    PadButtons(SDL_GameController *pad, int16_t threshold)
        : mPad(pad), mThreshold(threshold) {}
    bool IsKeyboardKeyHeld(NativeKeyboardKey) const noexcept override { return false; }
    bool IsMouseButtonHeld(NativeMouseButton) const noexcept override { return false; }
    bool IsGamepadButtonHeld(NativeGamepadButton binding) const noexcept override {
      return ThreeDsRecomp::Input::IsSdlControllerButtonHeld(mPad, binding, mThreshold);
    }

   private:
    SDL_GameController *mPad = nullptr;
    int16_t mThreshold = 0;
  };
  NativeControlConfig config = baseConfig;
  config.KeyboardEnabled = false;
  config.MouseEnabled = false;
  config.ControllerEnabled = true;
  NativeControlHostInputState host;
  host.SamplePeriodSeconds = samplePeriodSeconds;
  const PadButtons source(pad, triggerThreshold);
  const ThreeDsRecomp::Input::HostDeviceEnablement enabled{false, false, true};
  for (size_t index = 0; index < kNativeControlActionCount; ++index) {
    host.Actions[index] =
        ThreeDsRecomp::Input::IsHostBindingHeld(config.Bindings[index], enabled, source);
  }
  const auto invertAxis = [](int16_t value) noexcept {
    return static_cast<int16_t>(std::clamp(-static_cast<int32_t>(value), -32767, 32767));
  };
  host.LeftStickX = SDL_GameControllerGetAxis(pad, SDL_CONTROLLER_AXIS_LEFTX);
  host.LeftStickY = invertAxis(SDL_GameControllerGetAxis(pad, SDL_CONTROLLER_AXIS_LEFTY));
  host.RightStickX = SDL_GameControllerGetAxis(pad, SDL_CONTROLLER_AXIS_RIGHTX);
  host.RightStickY = invertAxis(SDL_GameControllerGetAxis(pad, SDL_CONTROLLER_AXIS_RIGHTY));
  const auto frame = MapNativeControlInput(config, host, {}, &rightStick, true, nullptr);
  StarboardCtr::CoopPortInput out;
  out.CirclePadX = frame.Hid.CirclePadX;
  out.CirclePadY = frame.Hid.CirclePadY;
  out.CStickX = frame.CStick.X;
  out.CStickY = frame.CStick.Y;
  out.GuestButtons = frame.Hid.Buttons |
                     StarboardCtr::CoopCirclePadDirections(out.CirclePadX, out.CirclePadY);
  return out;
}

[[nodiscard]] StarboardCtr::CoopPortInput
MapCoopGamepadMask(uint32_t gamepadMask,
                   int16_t leftX, int16_t leftY,
                   int16_t rightX, int16_t rightY,
                   const Sm3dlNativeGame::NativeControlConfig &baseConfig,
                   Sm3dlNativeGame::NativeRightStickProfileState &rightStick,
                   double samplePeriodSeconds) noexcept {
  using namespace Sm3dlNativeGame;
  class MaskButtons final : public ThreeDsRecomp::Input::HostButtonSource {
   public:
    explicit MaskButtons(uint32_t mask) noexcept : mMask(mask) {}
    bool IsKeyboardKeyHeld(NativeKeyboardKey) const noexcept override { return false; }
    bool IsMouseButtonHeld(NativeMouseButton) const noexcept override { return false; }
    bool IsGamepadButtonHeld(NativeGamepadButton binding) const noexcept override {
      const int bit = static_cast<int>(binding);
      return bit >= 0 && bit <= ControllerTapLatch::kRightTrigger &&
             (mMask & (uint32_t{1U} << static_cast<unsigned>(bit))) != 0U;
    }

   private:
    uint32_t mMask = 0U;
  };
  NativeControlConfig config = baseConfig;
  config.KeyboardEnabled = false;
  config.MouseEnabled = false;
  config.ControllerEnabled = true;
  NativeControlHostInputState host;
  host.SamplePeriodSeconds = samplePeriodSeconds;
  const MaskButtons source(gamepadMask);
  const ThreeDsRecomp::Input::HostDeviceEnablement enabled{false, false, true};
  for (size_t index = 0; index < kNativeControlActionCount; ++index) {
    host.Actions[index] =
        ThreeDsRecomp::Input::IsHostBindingHeld(config.Bindings[index], enabled, source);
  }
  host.LeftStickX = leftX;
  host.LeftStickY = leftY;
  host.RightStickX = rightX;
  host.RightStickY = rightY;
  const auto frame = MapNativeControlInput(config, host, {}, &rightStick, true, nullptr);
  StarboardCtr::CoopPortInput out;
  out.CirclePadX = frame.Hid.CirclePadX;
  out.CirclePadY = frame.Hid.CirclePadY;
  out.CStickX = frame.CStick.X;
  out.CStickY = frame.CStick.Y;
  out.GuestButtons = frame.Hid.Buttons |
                     StarboardCtr::CoopCirclePadDirections(out.CirclePadX, out.CirclePadY);
  return out;
}

constexpr uint32_t kCoopStepLatchEligibleMask = 0x0FFFFFFFU;

void FinalizeAndLatchCoopPort(
    CoopExtraPortsState &state, uint32_t port,
    const StarboardCtr::CoopPortSeats::Seat &seat,
    bool sideways,
    StarboardCtr::CoopPortInput &out,
    uint32_t fifoRisingHid,
    uint32_t fifoFallingHid) noexcept {
  const uint32_t cpadDirMask = out.GuestButtons & 0xF0000000U;
  const uint32_t physicalHid = out.GuestButtons & kCoopStepLatchEligibleMask;
  const uint32_t prevPhys = state.EdgeLatch[port].PrevPhysical();
  const uint32_t risingHid =
      (fifoRisingHid | (physicalHid & ~prevPhys)) & kCoopStepLatchEligibleMask;
  state.EdgeLatch[port].ObservePoll(
      physicalHid, fifoRisingHid & kCoopStepLatchEligibleMask,
      fifoFallingHid & kCoopStepLatchEligibleMask);
  const uint32_t resolvedHid =
      state.EdgeLatch[port].ResolveForRefresh(physicalHid, kCoopStepLatchEligibleMask);
  state.LastDelivered[port] = resolvedHid;
  state.TapLatched[port] |= risingHid;
  state.SeatSideways[port] = sideways;
  out.GuestButtons = resolvedHid | cpadDirMask;
  out.Sideways = sideways;
  out.TapLatchedButtons = state.TapLatched[port];
  out.Joined = seat.Joined;
  out.Connected = seat.Connected;
  out.ReserveItemTriggered = StarboardCtr::CoopPortTriggersReserveItem(out);
  out.Joins = state.Seats.JoinsAt(port);
  out.Leaves = state.Seats.LeavesAt(port);
  out.Polls = state.Polls;
}

void ResetCoopPortEdgeState(CoopExtraPortsState &state, uint32_t port) noexcept {
  state.RightStick[port] = {};
  state.EdgeLatch[port].Reset(0U);
  state.LastDelivered[port] = 0U;
  state.TapLatched[port] = 0U;
  state.SeatSideways[port] = false;
#if defined(__SWITCH__)
  state.SwitchFifo[port].Reset();
#endif
}

#if defined(__SWITCH__)
extern "C" {
Result __real_hidLaShowControllerSupport(HidLaControllerSupportResultInfo *result_info,
                                         const HidLaControllerSupportArg *arg);
Result __real_hidLaShowControllerSupportForSystem(HidLaControllerSupportResultInfo *result_info,
                                                  const HidLaControllerSupportArg *arg,
                                                  bool flag);

Result __wrap_hidLaShowControllerSupport(HidLaControllerSupportResultInfo *result_info,
                                         const HidLaControllerSupportArg *arg) {
  if (arg == nullptr) {
    return __real_hidLaShowControllerSupport(result_info, arg);
  }
  HidLaControllerSupportArg clamped = *arg;
  StarboardCtr::ClampSwitchControllerSupportPlayerCounts(
      StarboardCtr::CoopExtraPorts(), clamped.hdr.player_count_min,
      clamped.hdr.player_count_max);
  return __real_hidLaShowControllerSupport(result_info, &clamped);
}

Result __wrap_hidLaShowControllerSupportForSystem(HidLaControllerSupportResultInfo *result_info,
                                                  const HidLaControllerSupportArg *arg,
                                                  bool flag) {
  if (arg == nullptr) {
    return __real_hidLaShowControllerSupportForSystem(result_info, arg, flag);
  }
  HidLaControllerSupportArg clamped = *arg;
  StarboardCtr::ClampSwitchControllerSupportPlayerCounts(
      StarboardCtr::CoopExtraPorts(), clamped.hdr.player_count_min,
      clamped.hdr.player_count_max);
  return __real_hidLaShowControllerSupportForSystem(result_info, &clamped, flag);
}
} // extern "C"

// Offers the console's controller screens exactly as many Npad player slots
// as the game has players (StarboardCtr::CoopSupportedNpadPlayers): Player 1
// plus the co-op ports while co-op is on, all eight otherwise. Re-applied when
// the count or Switch handheld/docked operation mode changes; a failed call is
// retried on the next poll.
void ApplySwitchNpadPlayerLimit(uint32_t players) noexcept {
  static uint32_t applied = 0U;
  static AppletOperationMode appliedMode = static_cast<AppletOperationMode>(-1);
  const AppletOperationMode modeNow = appletGetOperationMode();
  if ((players == applied && modeNow == appliedMode) || players == 0U ||
      players > StarboardCtr::kSwitchNpadMaxPlayers) {
    return;
  }
  std::array<HidNpadIdType, StarboardCtr::kSwitchNpadMaxPlayers + 1U> ids{};
  for (uint32_t i = 0U; i < players; ++i) {
    ids[i] = static_cast<HidNpadIdType>(HidNpadIdType_No1 + i);
  }
  ids[players] = HidNpadIdType_Handheld;
  if (R_SUCCEEDED(hidSetSupportedNpadIdType(ids.data(), players + 1U))) {
    (void)hidSetSupportedNpadStyleSet(HidNpadStyleSet_NpadStandard);
    (void)hidSetNpadJoyHoldType(HidNpadJoyHoldType_Horizontal);
    applied = players;
    appliedMode = modeNow;
  }
}
#endif

void PollCoopExtraPorts(Ship::ConnectedPhysicalDeviceManager *devices,
                        uint64_t deviceRevision, int32_t primaryInstance,
                        const Sm3dlNativeGame::NativeControlConfig &baseConfig,
                        bool hostGuiVisible, int16_t triggerThreshold,
                        double samplePeriodSeconds) {
  auto &state = CoopExtraPorts();
  const uint32_t wanted = StarboardCtr::CoopExtraPorts();
#if defined(__SWITCH__)
  ApplySwitchNpadPlayerLimit(StarboardCtr::CoopSupportedNpadPlayers(wanted));
#endif
  const bool firstPoll = !state.Initialized;
  state.Initialized = true;
  if (firstPoll && wanted > 0U) {
    // Co-op was already enabled in persisted config at boot; keep the title
    // splash clean (the in-course HUD shows the native join prompt, and
    // toggling Co-op ON in Settings during a session still shows the toast).
    state.ToldHowToJoin = true;
  }
  const double now = std::chrono::duration<double>(
                         std::chrono::steady_clock::now().time_since_epoch())
                         .count();
  if (wanted == 0U) {
    if (state.Seats.Ports() != 0U) {
      state.Seats.Update(0U, {}, now);
      state.Pads.clear();
      state.DeviceRevision = ~uint64_t{0U};
      for (uint32_t p = 1U; p <= StarboardCtr::kCoopMaxExtraPorts; ++p) {
        ResetCoopPortEdgeState(state, p);
      }
    }
    state.ToldHowToJoin = false;
    return;
  }
  if (devices != nullptr && state.DeviceRevision != deviceRevision) {
    state.Pads.clear();
    // Query all open SDL gamepads without legacy port-1 ignore filtering (which
    // ignores every connected device by default). primaryInstance is skipped below.
    for (const auto &[id, pad] : devices->GetAllConnectedSDLGamepads()) {
      state.Pads.emplace_back(id, pad);
    }
    std::sort(state.Pads.begin(), state.Pads.end(),
              [](const auto &a, const auto &b) { return a.first < b.first; });
    state.DeviceRevision = deviceRevision;
  }
  std::array<StarboardCtr::CoopPortSeats::Candidate,
             StarboardCtr::CoopPortSeats::kMaxCandidates>
      candidates{};
  size_t count = 0U;
#if defined(__SWITCH__)
  // Lock-free Horizon Npad scan for slots 0..7 (No1..No8), skipping Player 1's
  // active slot so co-op join/leave and sideways Joy-Con detection never stall
  // on SDL joystick mutexes.
  for (uint32_t slot = 0U; slot < 8U && count < candidates.size(); ++slot) {
    if (static_cast<int32_t>(slot) == primaryInstance) {
      continue;
    }
    bool attached = false;
    bool sideways = false;
    uint32_t rawButtons = 0U;
    (void)ReadSwitchNpadCandidate(slot, attached, sideways, rawButtons);
    auto &c = candidates[count++];
    c.DeviceId = slot;
    c.Connected = attached;
    c.Sideways = sideways;
    c.Buttons = rawButtons;
  }
#else
  for (const auto &[id, pad] : state.Pads) {
    if (count >= candidates.size()) break;
    if (id < 0 || id == primaryInstance) continue;
    auto &c = candidates[count++];
    c.DeviceId = static_cast<uint32_t>(id);
    c.Connected = pad != nullptr && SDL_GameControllerGetAttached(pad) == SDL_TRUE;
    c.Buttons = c.Connected ? CoopRawButtons(pad, triggerThreshold) : 0U;
  }
#endif
  state.Seats.Update(wanted, std::span(candidates.data(), count), now);
  ++state.Polls;
  if (!state.ToldHowToJoin && !StarboardCtr::IsCoopPortScripted(1U)) {
    state.ToldHowToJoin = true;
    if (!state.Seats.SeatAt(1U).Joined) {
      Sm3dlNativeGame::SettingsMenuRuntime::NotifyStatusToast(
          "Co-op: Player 2, press L+R (or SL+SR) to join", 5.0F);
    }
  }
  for (uint32_t port = 1U; port <= wanted; ++port) {
    if (StarboardCtr::IsCoopPortScripted(port)) {
      continue;
    }
    const auto seat = state.Seats.SeatAt(port);
    ToastCoopChanges(state, port, seat);
#if defined(__SWITCH__)
    if (primaryInstance >= 0 && primaryInstance <= 7) {
      StarboardCtr::HdRumble::SetPlayer1NpadSlot(
          static_cast<uint32_t>(primaryInstance));
    }
    if (port == 1U && seat.Joined && seat.DeviceId <= 7U) {
      StarboardCtr::HdRumble::SetPlayer2NpadSlot(seat.DeviceId);
      const uint32_t p1Slot = (primaryInstance >= 0 && primaryInstance <= 7)
                                  ? static_cast<uint32_t>(primaryInstance)
                                  : 0U;
      SwitchSixAxis().SetPlayerSlots(p1Slot, seat.DeviceId);
    }
#endif
    StarboardCtr::CoopPortInput out;
    bool sideways = false;
    uint32_t fifoRisingHid = 0U;
    uint32_t fifoFallingHid = 0U;
    if (seat.Connected && !seat.Swallow && !hostGuiVisible &&
        !(Sm3dlNativeGame::SettingsMenuRuntime::MenuShortcutUsesLRStartSelect() &&
          state.IsDeviceHoldingSettingsShortcut(seat.DeviceId))) {
#if defined(__SWITCH__)
      const auto sw = state.SwitchFifo[port].SampleDevice(seat.DeviceId);
      if (sw.Connected && sw.Edges.HasSamples) {
        sideways = sw.Sideways;
        // A single sideways Joy-Con seat plays with the single Joy-Con
        // profile; upright controllers keep the full Button Mapping.
        const auto &seatConfig =
            sw.Sideways ? SingleJoyConBindingsFor(baseConfig) : baseConfig;
        out = MapCoopGamepadMask(sw.Edges.LatestButtons,
                                 sw.Sticks.LeftX, sw.Sticks.LeftY,
                                 sw.Sticks.RightX, sw.Sticks.RightY,
                                 seatConfig, state.RightStick[port],
                                 samplePeriodSeconds);
        fifoRisingHid = MapGamepadMaskToCtrHidButtons(
            sw.Edges.RisingEdges, seatConfig, /*includeStart=*/true);
        fifoFallingHid = MapGamepadMaskToCtrHidButtons(
            sw.Edges.FallingEdges, seatConfig, /*includeStart=*/true);
      }
#else
      for (const auto &[id, pad] : state.Pads) {
        if (static_cast<uint32_t>(id) == seat.DeviceId && pad != nullptr) {
          out = MapCoopPad(pad, baseConfig, state.RightStick[port], triggerThreshold,
                           samplePeriodSeconds);
          break;
        }
      }
#endif
      FinalizeAndLatchCoopPort(state, port, seat, sideways, out,
                               fifoRisingHid, fifoFallingHid);
    } else {
      ResetCoopPortEdgeState(state, port);
      out.Joined = seat.Joined;
      out.Connected = seat.Connected;
      out.Joins = state.Seats.JoinsAt(port);
      out.Leaves = state.Seats.LeavesAt(port);
      out.Polls = state.Polls;
    }
    StarboardCtr::PublishCoopPort(port, out);
  }
}

// Polls every connected secondary controller (e.g. Player 2 / pad1 on Switch
// Npad No2..No8 or non-primary desktop SDL gamepads) so Player 2 can toggle
// the Settings menu with the configured shortcut (default L3 + R3) and
// navigate/close it even before joining a co-op seat or on menus/world maps,
// without stealing Player 1 gameplay inputs, consuming P2's 200 Hz FIFO edges,
// or allowing cross-controller half-chords (e.g. P1 L3 + P2 R3).
struct SecondaryMenuInputsResult {
  uint32_t Connected = 0U;  // other controllers connected (co-op seats included)
  bool AnySideways = false; // one of them is a single sideways Joy-Con
};

SecondaryMenuInputsResult MergeSecondarySettingsMenuInputs(
    Sm3dlNativeGame::SettingsMenu::Buttons &menuButtons,
    Ship::ConnectedPhysicalDeviceManager *devices,
    int32_t primaryInstanceToSkip,
    int16_t triggerThreshold) noexcept {
  SecondaryMenuInputsResult result{};
  // Player 1's own buttons: the single Joy-Con pair (P1 stick + P2 stick) is
  // judged against them, not against buttons merged from a third controller.
  const Sm3dlNativeGame::SettingsMenu::Buttons primaryButtons = menuButtons;
  auto &state = CoopExtraPorts();
  state.SecondaryShortcutDeviceCount = 0U;
  state.SecondaryCaptureRawButtons = 0U;
  const bool bindingCapture = Sm3dlNativeGame::SettingsMenuRuntime::BindingCaptureActive();
  const auto combo = Sm3dlNativeGame::SettingsMenuRuntime::ActiveShortcutCombo();
  const bool acceptsNav = Sm3dlNativeGame::SettingsMenuRuntime::AcceptsNavigationInput();
  const bool holdsInput = Sm3dlNativeGame::SettingsMenuRuntime::HoldsInput();
  const uint32_t wanted = StarboardCtr::CoopExtraPorts();
  const auto isBlockedByCoopSeat = [&](uint32_t deviceId) noexcept -> bool {
    for (uint32_t port = 1U; port <= wanted; ++port) {
      const auto seat = state.Seats.SeatAt(port);
      if (seat.Connected && seat.DeviceId == deviceId) {
        if (StarboardCtr::IsCoopPortScripted(port) || seat.Swallow) {
          return true;
        }
      }
    }
    return false;
  };
  const auto noteShortcutDevice = [&](uint32_t deviceId) noexcept {
    if (state.SecondaryShortcutDeviceCount < state.SecondaryShortcutDevices.size()) {
      state.SecondaryShortcutDevices[state.SecondaryShortcutDeviceCount++] = deviceId;
    }
  };
#if defined(__SWITCH__)
  const bool crossShoulders =
      Ship::ConnectedPhysicalDeviceManager::SwitchCrossedShoulders();
  static std::array<int, 8U> stickDirX{};
  static std::array<int, 8U> stickDirY{};
  for (uint32_t slot = 0U; slot < 8U; ++slot) {
    if (primaryInstanceToSkip >= 0 && static_cast<int32_t>(slot) == primaryInstanceToSkip) {
      stickDirX[slot] = 0;
      stickDirY[slot] = 0;
      continue;
    }
    if (isBlockedByCoopSeat(slot)) {
      stickDirX[slot] = 0;
      stickDirY[slot] = 0;
      ++result.Connected;
      continue;
    }
    Sm3dlNativeGame::SettingsMenu::Buttons sec{};
    uint32_t captureRaw = 0U;
    bool sideways = false;
    if (!PeekSwitchNpadMenuButtons(slot, crossShoulders, sec, stickDirX[slot], stickDirY[slot],
                                   captureRaw, &sideways)) {
      continue;
    }
    ++result.Connected;
    result.AnySideways = result.AnySideways || sideways;
    if (bindingCapture) {
      state.SecondaryCaptureRawButtons |= captureRaw;
    }
    if (Sm3dlNativeGame::SettingsMenu::MergeSecondaryMenuButtons(
            menuButtons, sec, combo, acceptsNav, holdsInput, &primaryButtons)) {
      noteShortcutDevice(slot);
    }
  }
#else
  if (devices == nullptr) {
    return result;
  }
  static std::array<int, 16U> stickDirX{};
  static std::array<int, 16U> stickDirY{};
  const int engage = 32767 / 2;
  const int release = 32767 * 3 / 10;
  const auto updateAxis = [engage, release](int axis, int &dir) noexcept {
    if (axis <= -engage) dir = -1;
    else if (axis >= engage) dir = 1;
    else if (std::abs(axis) < release) dir = 0;
    else if ((dir < 0) != (axis < 0)) dir = 0;
  };
  size_t idx = 0U;
  for (const auto &[id, pad] : devices->GetAllConnectedSDLGamepads()) {
    if (id < 0 || (primaryInstanceToSkip >= 0 && id == primaryInstanceToSkip)) {
      continue;
    }
    if (pad == nullptr || SDL_GameControllerGetAttached(pad) != SDL_TRUE) {
      continue;
    }
    const uint32_t deviceId = static_cast<uint32_t>(id);
    if (isBlockedByCoopSeat(deviceId)) {
      ++result.Connected;
      continue;
    }
    ++result.Connected;
    const size_t stickSlot = idx < stickDirX.size() ? idx : (stickDirX.size() - 1U);
    ++idx;
    const auto held = [pad](SDL_GameControllerButton b) noexcept {
      return SDL_GameControllerGetButton(pad, b) != 0;
    };
    const bool lt = SDL_GameControllerGetAxis(pad, SDL_CONTROLLER_AXIS_TRIGGERLEFT) > triggerThreshold;
    const bool rt = SDL_GameControllerGetAxis(pad, SDL_CONTROLLER_AXIS_TRIGGERRIGHT) > triggerThreshold;
    Sm3dlNativeGame::SettingsMenu::Buttons sec{};
    sec.L3 = held(SDL_CONTROLLER_BUTTON_LEFTSTICK);
    sec.R3 = held(SDL_CONTROLLER_BUTTON_RIGHTSTICK);
    sec.Up = held(SDL_CONTROLLER_BUTTON_DPAD_UP);
    sec.Down = held(SDL_CONTROLLER_BUTTON_DPAD_DOWN);
    sec.Left = held(SDL_CONTROLLER_BUTTON_DPAD_LEFT);
    sec.Right = held(SDL_CONTROLLER_BUTTON_DPAD_RIGHT);
    sec.A = held(SDL_CONTROLLER_BUTTON_A);
    sec.B = held(SDL_CONTROLLER_BUTTON_B);
    sec.X = held(SDL_CONTROLLER_BUTTON_X);
    sec.Y = held(SDL_CONTROLLER_BUTTON_Y);
    sec.L = held(SDL_CONTROLLER_BUTTON_LEFTSHOULDER);
    sec.R = held(SDL_CONTROLLER_BUTTON_RIGHTSHOULDER);
    sec.ZL = lt;
    sec.ZR = rt;
    sec.Plus = held(SDL_CONTROLLER_BUTTON_START);
    sec.Minus = held(SDL_CONTROLLER_BUTTON_BACK);
    if (bindingCapture) {
      uint32_t captureRaw = 0U;
      for (int b = 0; b <= static_cast<int>(SDL_CONTROLLER_BUTTON_DPAD_RIGHT); ++b) {
        if (held(static_cast<SDL_GameControllerButton>(b))) {
          captureRaw |= uint32_t{1U} << static_cast<unsigned>(b);
        }
      }
      if (lt) captureRaw |= uint32_t{1U} << 30;
      if (rt) captureRaw |= uint32_t{1U} << 31;
      state.SecondaryCaptureRawButtons |= captureRaw;
    }
    updateAxis(SDL_GameControllerGetAxis(pad, SDL_CONTROLLER_AXIS_LEFTY), stickDirY[stickSlot]);
    updateAxis(SDL_GameControllerGetAxis(pad, SDL_CONTROLLER_AXIS_LEFTX), stickDirX[stickSlot]);
    sec.Up = sec.Up || stickDirY[stickSlot] < 0;
    sec.Down = sec.Down || stickDirY[stickSlot] > 0;
    sec.Left = sec.Left || stickDirX[stickSlot] < 0;
    sec.Right = sec.Right || stickDirX[stickSlot] > 0;
    if (Sm3dlNativeGame::SettingsMenu::MergeSecondaryMenuButtons(
            menuButtons, sec, combo, acceptsNav, holdsInput, &primaryButtons)) {
      noteShortcutDevice(deviceId);
    }
  }
#endif
  return result;
}

void RefreshLiveCoopExtraPorts(const NativeControlPollingState &pollingState) noexcept {
  const uint32_t wanted = StarboardCtr::CoopExtraPorts();
  if (wanted == 0U || Sm3dlNativeGame::SettingsMenuRuntime::HoldsInput()) {
    return;
  }
  auto &state = CoopExtraPorts();
  const auto &baseConfig = pollingState.CachedBaseConfig;
  const int16_t triggerThreshold = static_cast<int16_t>(
      32767 * std::clamp(baseConfig.TriggerDeadZonePercent, 0, 95) / 100);
  for (uint32_t port = 1U; port <= wanted; ++port) {
    if (StarboardCtr::IsCoopPortScripted(port)) {
      continue;
    }
    const auto seat = state.Seats.SeatAt(port);
    if (!seat.Joined || !seat.Connected || seat.Swallow) {
      continue;
    }
#if defined(__SWITCH__)
    const auto sw = state.SwitchFifo[port].SampleDevice(seat.DeviceId);
    if (sw.Connected && sw.Edges.HasSamples) {
      const auto &seatConfig =
          sw.Sideways ? SingleJoyConBindingsFor(baseConfig) : baseConfig;
      auto out = MapCoopGamepadMask(sw.Edges.LatestButtons,
                                    sw.Sticks.LeftX, sw.Sticks.LeftY,
                                    sw.Sticks.RightX, sw.Sticks.RightY,
                                    seatConfig, state.RightStick[port],
                                    1.0 / 60.0);
      const uint32_t fifoRisingHid = MapGamepadMaskToCtrHidButtons(
          sw.Edges.RisingEdges, seatConfig, /*includeStart=*/true);
      const uint32_t fifoFallingHid = MapGamepadMaskToCtrHidButtons(
          sw.Edges.FallingEdges, seatConfig, /*includeStart=*/true);
      FinalizeAndLatchCoopPort(state, port, seat, sw.Sideways, out,
                               fifoRisingHid, fifoFallingHid);
      StarboardCtr::PublishCoopPort(port, out);
    }
#else
    for (const auto &[id, pad] : state.Pads) {
      if (static_cast<uint32_t>(id) == seat.DeviceId && pad != nullptr &&
          SDL_GameControllerGetAttached(pad) == SDL_TRUE) {
        auto out = MapCoopPad(pad, baseConfig, state.RightStick[port],
                              triggerThreshold, 1.0 / 60.0);
        FinalizeAndLatchCoopPort(state, port, seat, state.SeatSideways[port],
                                 out, 0U, 0U);
        StarboardCtr::PublishCoopPort(port, out);
        break;
      }
    }
#endif
  }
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
  if (DirectPollEnabled()) SDL_GameControllerUpdate();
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
  if (configChanged || !StarboardCtr::ActiveButtonMappingPublished()) {
    // Players a title reads itself (starboard_button_mapping.h) follow the
    // same Button Mapping as Player 1.
    StarboardCtr::PublishActiveButtonMapping(pollingState.CachedBaseConfig,
                                             pollingState.CachedConfigRevision);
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
      auto connected = devices->GetConnectedSDLGamepadsForPort(0);
      // A controller Player 2 has taken stays Player 2's while another one
      // is there for Player 1 (starboard_coop_input.h).
      if (const int32_t seated = CoopSeatedInstance(1U);
          seated >= 0 && connected.size() > 1U) {
        connected.erase(seated);
      }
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
  const auto &p1BaseConfig = pollingState.CachedEffectiveConfig;
  if (pollingState.ControllerInstance != selectedInstanceId) {
    pollingState.RightStickProfile = {};
    pollingState.VirtualMotion.ResetController();
    pollingState.PreviousControllerButtons = pollingState.PendingControllerButtons = 0;
  }
  pollingState.ControllerInstance = selectedInstanceId;
  const int16_t triggerThreshold = static_cast<int16_t>(
      32767 * std::clamp(p1BaseConfig.TriggerDeadZonePercent, 0, 95) / 100);
  // Read all SDL controller buttons and stick axes once per poll instead of
  // re-entering SDL's joystick lock across menu, bindings, sample, and dev pad.
  bool padAttached =
      selectedPad != nullptr && SDL_GameControllerGetAttached(selectedPad) == SDL_TRUE;
  uint32_t rawPadButtons = 0U;
  int16_t rawLeftX = 0, rawLeftY = 0, rawRightX = 0, rawRightY = 0;
  bool p1SidewaysJoyCon = false;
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
#if defined(__SWITCH__)
  // devkitPro SDL2 skips analog axes on single sideways Joy-Cons and maps the
  // stick to D-pad buttons, SL/SR to b8/b9 (ZL/ZR when shoulders are not
  // crossed), stick click to Start, and Right (+) to Back. Bypass SDL2
  // completely when Player 1's active Npad slot is a single sideways Joy-Con
  // and read Horizon's Npad state directly with exact sideways rotation.
  {
    const uint32_t p1Slot =
        (selectedInstanceId >= 0 && selectedInstanceId <= 7)
            ? static_cast<uint32_t>(selectedInstanceId)
            : 0U;
    bool handheldConnected = false;
    if (p1Slot == 0U &&
        (hidGetNpadStyleSet(HidNpadIdType_Handheld) & HidNpadStyleTag_NpadHandheld) != 0U) {
      HidNpadHandheldState hh{};
      constexpr u32 kHhConn = static_cast<u32>(HidNpadAttribute_IsConnected);
      handheldConnected =
          hidGetNpadStatesHandheld(HidNpadIdType_Handheld, &hh, 1U) > 0U &&
          (hh.attributes & kHhConn) != 0U;
    }
    if (!handheldConnected) {
      const auto p1NpadId = static_cast<HidNpadIdType>(HidNpadIdType_No1 + p1Slot);
      const auto p1Style = DetectSwitchNpadStyleKind(p1NpadId);
      if (Sm3dlNativeGame::IsSwitchNpadSidewaysStyle(p1Style)) {
        constexpr u32 kConnectedMask = static_cast<u32>(HidNpadAttribute_IsConnected);
        bool conn = false;
        u64 rawBtns = 0U;
        s32 lx = 0, ly = 0, rx = 0, ry = 0;
        if (p1Style == Sm3dlNativeGame::SwitchNpadStyleKind::JoyLeft) {
          HidNpadJoyLeftState jl{};
          conn = hidGetNpadStatesJoyLeft(p1NpadId, &jl, 1U) > 0U &&
                 (jl.attributes & kConnectedMask) != 0U;
          rawBtns = jl.buttons;
          lx = jl.analog_stick_l.x;
          ly = jl.analog_stick_l.y;
        } else {
          HidNpadJoyRightState jr{};
          conn = hidGetNpadStatesJoyRight(p1NpadId, &jr, 1U) > 0U &&
                 (jr.attributes & kConnectedMask) != 0U;
          rawBtns = jr.buttons;
          rx = jr.analog_stick_r.x;
          ry = jr.analog_stick_r.y;
        }
        if (conn) {
          const bool crossShoulders =
              Ship::ConnectedPhysicalDeviceManager::SwitchCrossedShoulders();
          const uint32_t gbMask = Sm3dlNativeGame::MapSwitchNpadStyleButtonsToGamepadMask(
              rawBtns, p1Style, crossShoulders);
          const auto sticks = Sm3dlNativeGame::MapSwitchNpadStyleSticks(
              lx, ly, rx, ry, p1Style);
          rawPadButtons = Sm3dlNativeGame::GamepadMaskToRawSdlButtons(gbMask);
          rawLeftX = sticks.LeftX;
          // SDL_CONTROLLER_AXIS_LEFTY is -up (+down); Horizon sticks are +up (-down).
          rawLeftY = static_cast<int16_t>(
              std::clamp(-static_cast<int32_t>(sticks.LeftY), -32767, 32767));
          rawRightX = 0;
          rawRightY = 0;
          padAttached = true;
          p1SidewaysJoyCon = true;
        }
      }
    }
  }
#endif
  // Player 1 as a single sideways Joy-Con plays with the single Joy-Con
  // Button Mapping profile; every other controller with the full bindings.
  const auto &config = p1SidewaysJoyCon
                           ? SingleJoyConBindingsFor(p1BaseConfig, selectedInstanceId)
                           : p1BaseConfig;
  // In-game settings menu (sm3dl_native_settings_menu_runtime.h): both
  // stick buttons held for half a second open and close it (F3 on the
  // desktop). It takes the place of the upstream debug-menu toggle, which
  // drew nothing on this port. While it is open the game sees host UI (no
  // buttons, sticks or touch) and the pad drives the menu.
  Sm3dlNativeGame::SettingsMenu::Buttons menuButtons;
  pollingState.HostPadButtons = 0U;
  pollingState.HostPadButtonsValid = padAttached;
  {
    if (padAttached) {
      const auto held = [rawPadButtons](SDL_GameControllerButton button) noexcept {
        return (rawPadButtons & (uint32_t{1U} << static_cast<int>(button))) != 0U;
      };
      // A single sideways Joy-Con's stick click is never L3 (it cannot arm
      // L3 + L/R savestates) and never a shortcut alone: with a second
      // controller's stick click it is the L3 + R3 pair, on a lone Joy-Con
      // stick + Minus / Plus (SettingsMenu::Buttons::SideStick).
      menuButtons.L3 = !p1SidewaysJoyCon && held(SDL_CONTROLLER_BUTTON_LEFTSTICK);
      menuButtons.R3 = held(SDL_CONTROLLER_BUTTON_RIGHTSTICK);
      menuButtons.SideStick =
          p1SidewaysJoyCon && held(SDL_CONTROLLER_BUTTON_LEFTSTICK);
      menuButtons.Up = !p1SidewaysJoyCon && held(SDL_CONTROLLER_BUTTON_DPAD_UP);
      menuButtons.Down = held(SDL_CONTROLLER_BUTTON_DPAD_DOWN);
      menuButtons.Left = held(SDL_CONTROLLER_BUTTON_DPAD_LEFT);
      menuButtons.Right = held(SDL_CONTROLLER_BUTTON_DPAD_RIGHT);
      menuButtons.A = held(SDL_CONTROLLER_BUTTON_A);
      menuButtons.B = held(SDL_CONTROLLER_BUTTON_B);
      menuButtons.X = held(SDL_CONTROLLER_BUTTON_X);
      menuButtons.Y = held(SDL_CONTROLLER_BUTTON_Y);
#if defined(__SWITCH__)
      const bool crossShoulders =
          Ship::ConnectedPhysicalDeviceManager::SwitchCrossedShoulders();
#else
      constexpr bool crossShoulders = false;
#endif
      if (crossShoulders && !p1SidewaysJoyCon) {
        // ConnectedPhysicalDeviceManager crosses Switch shoulders in SDL2
        // (ZL/ZR -> Left/RightShoulder, L/R -> Left/RightTrigger) when the
        // title mirrors ZL/ZR onto L/R. Translate back to physical Switch
        // labels for host UI menus and title overlays.
        menuButtons.L = (rawPadButtons & (uint32_t{1U} << 30)) != 0U;
        menuButtons.R = (rawPadButtons & (uint32_t{1U} << 31)) != 0U;
        menuButtons.ZL = held(SDL_CONTROLLER_BUTTON_LEFTSHOULDER);
        menuButtons.ZR = held(SDL_CONTROLLER_BUTTON_RIGHTSHOULDER);
      } else {
        menuButtons.L = held(SDL_CONTROLLER_BUTTON_LEFTSHOULDER);
        menuButtons.R = held(SDL_CONTROLLER_BUTTON_RIGHTSHOULDER);
        menuButtons.ZL = (rawPadButtons & (uint32_t{1U} << 30)) != 0U;
        menuButtons.ZR = (rawPadButtons & (uint32_t{1U} << 31)) != 0U;
      }
      menuButtons.Plus = held(SDL_CONTROLLER_BUTTON_START);
      menuButtons.Minus = held(SDL_CONTROLLER_BUTTON_BACK);
      // The same buttons for the title's native overlay, which names them
      // as the controller does whatever the game's button mapping is.
      pollingState.HostPadButtons = static_cast<uint16_t>(
          (menuButtons.A ? 1U << 0U : 0U) | (menuButtons.B ? 1U << 1U : 0U) |
          (menuButtons.X ? 1U << 2U : 0U) | (menuButtons.Y ? 1U << 3U : 0U) |
          (menuButtons.L ? 1U << 4U : 0U) | (menuButtons.R ? 1U << 5U : 0U) |
          (menuButtons.ZL ? 1U << 6U : 0U) | (menuButtons.ZR ? 1U << 7U : 0U) |
          (menuButtons.Plus ? 1U << 8U : 0U) | (menuButtons.Minus ? 1U << 9U : 0U));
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
    const Sm3dlNativeGame::SettingsMenu::Buttons p1MenuButtons = menuButtons;
    const auto secondaryMenu = MergeSecondarySettingsMenuInputs(
        menuButtons, devices.get(), padAttached ? selectedInstanceId : -1,
        triggerThreshold);
    // A lone single sideways Joy-Con (no other controller connected) opens
    // Settings with its stick click + Minus / Plus, never the stick alone.
    if (p1SidewaysJoyCon && secondaryMenu.Connected == 0U &&
        Sm3dlNativeGame::SettingsMenu::SoloJoyConShortcutHeld(p1MenuButtons)) {
      menuButtons.SingleJoyConShortcut = true;
    }
    // The Settings menu's Button Mapping shows the single Joy-Con list while
    // Player 1 or another controller is a single sideways Joy-Con.
    StarboardCtr::SetSingleSidewaysJoyConSeats(p1SidewaysJoyCon, secondaryMenu.AnySideways);
#if !defined(__SWITCH__)
    menuButtons.Key = window.IsKeyDown(Ship::KbScancode::LUS_KB_F3);
    if (Sm3dlNativeGame::SettingsMenuRuntime::HoldsInput()) {
      menuButtons.Up = menuButtons.Up || window.IsKeyDown(Ship::KbScancode::LUS_KB_ARROWKEY_UP);
      menuButtons.Down = menuButtons.Down || window.IsKeyDown(Ship::KbScancode::LUS_KB_ARROWKEY_DOWN);
      menuButtons.Left = menuButtons.Left || window.IsKeyDown(Ship::KbScancode::LUS_KB_ARROWKEY_LEFT);
      menuButtons.Right = menuButtons.Right || window.IsKeyDown(Ship::KbScancode::LUS_KB_ARROWKEY_RIGHT);
      menuButtons.A = menuButtons.A || window.IsKeyDown(Ship::KbScancode::LUS_KB_ENTER);
      menuButtons.B = menuButtons.B || window.IsKeyDown(Ship::KbScancode::LUS_KB_BACKSPACE);
      menuButtons.X = menuButtons.X || window.IsKeyDown(Ship::KbScancode::LUS_KB_X);
      menuButtons.Y = menuButtons.Y || window.IsKeyDown(Ship::KbScancode::LUS_KB_Y);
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
    menuButtons = p1MenuButtons;
  }
  // Suppress menu-shortcut combo buttons from guest input starting on frame 0
  // (before the hold threshold opens Settings) so L+R+Plus / L+R+Minus /
  // ZL+ZR+Minus never leak into the 3DS L+R+Start/Select soft-reset check.
  const bool shortcutComboHeld =
      !hostGuiVisible &&
      Sm3dlNativeGame::SettingsMenuRuntime::IsShortcutComboHeld(menuButtons);
  const bool menuUsesLRStartSelect =
      Sm3dlNativeGame::SettingsMenuRuntime::MenuShortcutUsesLRStartSelect();
  const bool lrOrZlZrHeld =
      (menuButtons.L && menuButtons.R) || (menuButtons.ZL && menuButtons.ZR);
  uint32_t shortcutPadMask = 0U;
  uint32_t shortcutTapMask = 0U;
  if (shortcutComboHeld) {
    const auto maskBtn = [&](bool heldNow, SDL_GameControllerButton btn) noexcept {
      if (!heldNow) return;
      const uint32_t bit = uint32_t{1U} << static_cast<int>(btn);
      shortcutPadMask |= bit;
      shortcutTapMask |= bit;
    };
    maskBtn(menuButtons.L3, SDL_CONTROLLER_BUTTON_LEFTSTICK);
    maskBtn(menuButtons.R3, SDL_CONTROLLER_BUTTON_RIGHTSTICK);
#if defined(__SWITCH__)
    const bool crossShoulders =
        Ship::ConnectedPhysicalDeviceManager::SwitchCrossedShoulders();
#else
    constexpr bool crossShoulders = false;
#endif
    if (crossShoulders && !p1SidewaysJoyCon) {
      if (menuButtons.L) {
        shortcutPadMask |= uint32_t{1U} << 30;
        shortcutTapMask |= uint32_t{1U} << Sm3dlNativeGame::ControllerTapLatch::kLeftTrigger;
      }
      if (menuButtons.R) {
        shortcutPadMask |= uint32_t{1U} << 31;
        shortcutTapMask |= uint32_t{1U} << Sm3dlNativeGame::ControllerTapLatch::kRightTrigger;
      }
      maskBtn(menuButtons.ZL, SDL_CONTROLLER_BUTTON_LEFTSHOULDER);
      maskBtn(menuButtons.ZR, SDL_CONTROLLER_BUTTON_RIGHTSHOULDER);
    } else {
      maskBtn(menuButtons.L, SDL_CONTROLLER_BUTTON_LEFTSHOULDER);
      maskBtn(menuButtons.R, SDL_CONTROLLER_BUTTON_RIGHTSHOULDER);
      if (menuButtons.ZL) {
        shortcutPadMask |= uint32_t{1U} << 30;
        shortcutTapMask |= uint32_t{1U} << Sm3dlNativeGame::ControllerTapLatch::kLeftTrigger;
      }
      if (menuButtons.ZR) {
        shortcutPadMask |= uint32_t{1U} << 31;
        shortcutTapMask |= uint32_t{1U} << Sm3dlNativeGame::ControllerTapLatch::kRightTrigger;
      }
    }
    maskBtn(menuButtons.Plus, SDL_CONTROLLER_BUTTON_START);
    maskBtn(menuButtons.Minus, SDL_CONTROLLER_BUTTON_BACK);
  }
  if (p1SidewaysJoyCon) {
    // The stick click of Player 1's single sideways Joy-Con is reserved for
    // the Settings shortcut: it never reaches gameplay, not even as a quick
    // tap shorter than the hold guard (FIFO edges included).
    shortcutPadMask |= Sm3dlNativeGame::kSingleJoyConSettingsStickGamepadBit;
    shortcutTapMask |= Sm3dlNativeGame::kSingleJoyConSettingsStickGamepadBit;
    if ((rawPadButtons & Sm3dlNativeGame::kSingleJoyConSettingsStickGamepadBit) != 0U) {
      // With the stick click held, Minus / Plus is the lone Joy-Con's Settings
      // shortcut: it must not pause the game.
      shortcutPadMask |= Sm3dlNativeGame::kSingleJoyConMenuButtonGamepadBit;
      shortcutTapMask |= Sm3dlNativeGame::kSingleJoyConMenuButtonGamepadBit;
    }
  }
  if (!hostGuiVisible && menuUsesLRStartSelect && lrOrZlZrHeld) {
    const uint32_t startSelectMask =
        (uint32_t{1U} << static_cast<int>(SDL_CONTROLLER_BUTTON_START)) |
        (uint32_t{1U} << static_cast<int>(SDL_CONTROLLER_BUTTON_BACK));
    shortcutPadMask |= startSelectMask;
    shortcutTapMask |= startSelectMask;
  }
  // Quick savestate shortcuts (L3 + L / L3 + R): suppress ONLY the physical L
  // and R buttons BEFORE StepButtonEdgeLatch and ZL/ZR mirroring, so ZL/ZR
  // crouch is never interrupted by an L3 stick click and L/R never leak into
  // gameplay during an intentional quick-save/load.
  if (!hostGuiVisible &&
      Sm3dlNativeGame::SettingsMenuRuntime::SuppressesSavestateShortcutButtons()) {
#if defined(__SWITCH__)
    const bool crossShoulders =
        Ship::ConnectedPhysicalDeviceManager::SwitchCrossedShoulders();
#else
    constexpr bool crossShoulders = false;
#endif
    if (crossShoulders && !p1SidewaysJoyCon) {
      shortcutPadMask |= (uint32_t{1U} << 30) | (uint32_t{1U} << 31);
      shortcutTapMask |=
          (uint32_t{1U} << Sm3dlNativeGame::ControllerTapLatch::kLeftTrigger) |
          (uint32_t{1U} << Sm3dlNativeGame::ControllerTapLatch::kRightTrigger);
    } else {
      const uint32_t lrMask =
          (uint32_t{1U} << static_cast<int>(SDL_CONTROLLER_BUTTON_LEFTSHOULDER)) |
          (uint32_t{1U} << static_cast<int>(SDL_CONTROLLER_BUTTON_RIGHTSHOULDER));
      shortcutPadMask |= lrMask;
      shortcutTapMask |= lrMask;
    }
  }
  const uint32_t guestPadButtons = rawPadButtons & ~shortcutPadMask;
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
    // Player 1's buttons are already rotated when it is a single sideways
    // Joy-Con (direct Npad read above), so a rebind captures the intuitive
    // button (e.g. JoyLeft Down -> A). Its Settings-reserved stick click is
    // left out, and every secondary controller (Player 2 included, rotated
    // the same way) can answer the capture too.
    const uint32_t p1CaptureButtons =
        p1SidewaysJoyCon
            ? (rawPadButtons & ~Sm3dlNativeGame::kSingleJoyConSettingsStickGamepadBit)
            : rawPadButtons;
    const uint32_t secondaryCaptureButtons =
        menuBindingCapture ? CoopExtraPorts().SecondaryCaptureRawButtons : 0U;
    LusHostButtonSource rawButtonSource(
        window, false, false, padAttached || secondaryCaptureButtons != 0U,
        (padAttached ? p1CaptureButtons : 0U) | secondaryCaptureButtons);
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
  uint32_t fifoRisingGamepad = 0U;
  uint32_t fifoFallingGamepad = 0U;
  std::array<uint32_t, Sm3dlNativeGame::FifoEdgeExtractResult::kMaxSubFrameSamples>
      subFrameGamepadSamples{};
  size_t subFrameGamepadCount = 0U;
#if defined(__SWITCH__)
  {
    const auto switchFifo = SwitchNpadFifo().Sample();
    if (switchFifo.HasSamples && !hostGuiVisible) {
      fifoRisingGamepad |= switchFifo.RisingEdges & ~shortcutTapMask;
      fifoFallingGamepad |= switchFifo.FallingEdges & ~shortcutTapMask;
      subFrameGamepadCount = switchFifo.SubFrameCount;
      for (size_t i = 0U; i < subFrameGamepadCount; ++i) {
        subFrameGamepadSamples[i] = switchFifo.SubFrameSamples[i] & ~shortcutTapMask;
      }
    }
  }
#endif
  uint32_t tapMask = 0U;
  if (ControllerTapLatchEnabled() && !p1SidewaysJoyCon) {
    static std::once_flag tapWatchInstalled;
    std::call_once(tapWatchInstalled, [] { SDL_AddEventWatch(&ObserveControllerTapEvent, nullptr); });
    auto &taps = ControllerTaps();
    taps.SetController(selectedInstanceId, triggerThreshold);
    // Drain press and release events on every poll into StepButtonEdgeLatch
    // (which retains edges across non-step VBlanks until the guest step commits).
    const uint32_t sdlRising = taps.Take();
    const uint32_t sdlFalling = taps.TakeReleases();
    if (!hostGuiVisible) {
      fifoRisingGamepad |= sdlRising & ~shortcutTapMask;
      fifoFallingGamepad |= sdlFalling & ~shortcutTapMask;
      // Keep non-HID page shortcut bindings (Gear/Map/Items) latched via tapMask
      // when a guest refresh consumes the poll.
      tapMask = guestRefreshWillConsume ? (sdlRising & ~shortcutTapMask) : 0U;
    }
  }
  LusHostButtonSource buttonSource(
      window, keyboardCaptured, mouseCaptured,
      !hostGuiVisible && padAttached, guestPadButtons, 0U);
  LusHostButtonSource shortcutButtonSource(
      window, keyboardCaptured, mouseCaptured,
      !hostGuiVisible && padAttached, guestPadButtons, tapMask);
  const ThreeDsRecomp::Input::HostDeviceEnablement enabledDevices{
      config.KeyboardEnabled,
      config.MouseEnabled,
      config.ControllerEnabled,
  };

  for (size_t index = 0; index < kNativeControlActionCount; ++index) {
    const auto action = static_cast<NativeControlAction>(index);
    const bool stepLatchedHidButton = ActionMapsToStepLatchedHidButton(action);
    const bool suppressActionLatch =
        hostGuiVisible ||
        (shortcutComboHeld &&
         (action == NativeControlAction::Start ||
          action == NativeControlAction::Select ||
          action == NativeControlAction::L ||
          action == NativeControlAction::R ||
          action == NativeControlAction::Zl ||
          action == NativeControlAction::Zr)) ||
        (menuUsesLRStartSelect && lrOrZlZrHeld &&
         (action == NativeControlAction::Start ||
          action == NativeControlAction::Select));
    if (suppressActionLatch || stepLatchedHidButton) {
      pollingState.PendingPressedActions[index] = false;
    }
    const auto &binding = config.Bindings[index];
    const bool physicalHeld = ThreeDsRecomp::Input::IsHostBindingHeld(
        binding, enabledDevices,
        stepLatchedHidButton ? buttonSource : shortcutButtonSource);
    if (!stepLatchedHidButton && physicalHeld && !pollingState.PhysicalActions[index] &&
        !suppressActionLatch && action != NativeControlAction::Start) {
      pollingState.PendingPressedActions[index] = true;
    }
    pollingState.PhysicalActions[index] = physicalHeld;
    host.Actions[index] = physicalHeld;
    if (!stepLatchedHidButton && guestRefreshWillConsume &&
        action != NativeControlAction::Start) {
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
      host.ControllerButtons = guestPadButtons;
      host.LeftStickX = rawLeftX;
      host.LeftStickY = invertAxis(rawLeftY);
      host.RightStickX = rawRightX;
      host.RightStickY = invertAxis(rawRightY);
    }
  } else {
    ThreeDsRecomp::Input::SampleSdlController(
        config.ControllerEnabled ? selectedPad : nullptr, host, !hostGuiVisible,
        wantTouchpad ? config.ControllerTouchpadIndex : -1, triggerThreshold);
    if (!hostGuiVisible && shortcutPadMask != 0U) {
      host.ControllerButtons &= ~shortcutPadMask;
    }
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
    const auto radialStick = [&](int16_t rawX, int16_t rawY, float deadZone) noexcept
        -> std::array<float, 2> {
      if (!padAttached) return {0.0F, 0.0F};
      const float x = std::clamp(static_cast<float>(rawX) / 32767.0F, -1.0F, 1.0F);
      const float y = std::clamp(-static_cast<float>(rawY) / 32767.0F, -1.0F, 1.0F);
      const float len = std::hypot(x, y);
      if (len <= deadZone || len <= 0.0F) return {0.0F, 0.0F};
      const float scale = std::clamp((len - deadZone) / (1.0F - deadZone), 0.0F, 1.0F) / len;
      return {x * scale, y * scale};
    };
    const float leftDeadZone = std::clamp(
        static_cast<float>(config.MovementStickDeadZonePercent) / 100.0F,
        0.0F, 0.45F);
    const float rightDeadZone = std::clamp(
        static_cast<float>(config.LookStickDeadZonePercent) / 100.0F,
        0.0F, 0.45F);
    pollingState.DevPadLeftStick = radialStick(rawLeftX, rawLeftY, leftDeadZone);
    pollingState.DevPadRightStick = radialStick(rawRightX, rawRightY, rightDeadZone);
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
  const bool aimInvX = Sm3dlNativeGame::SettingsMenuRuntime::InvertAimX();
  const bool aimInvY = Sm3dlNativeGame::SettingsMenuRuntime::InvertAimY();
  Sm3dlNativeGame::NativeControlConfig effectiveConfig = config;
  Sm3dlNativeGame::NativeAimProfileTransform effectiveAimTransform = aimTransform;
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
  Sm3dlNativeGame::ApplyNativeRightStickAimInvert(
      effectiveConfig, aimInvX, aimInvY, host, effectiveAimTransform);
  auto frame = MapNativeControlInput(effectiveConfig, host, effectiveAimTransform,
                                     &pollingState.RightStickProfile,
                                     guestRefreshWillConsume,
                                     guestMotionActive ? &pollingState.VirtualMotion : nullptr);
  Sm3dlNativeGame::ApplyNativeScopeCirclePadAimInvert(
      pollingState.ScopeAimActive, aimInvX, aimInvY, frame);
#if defined(__SWITCH__)
  // Sampled every poll so a press latched outside a touch-enabled page is
  // consumed (and so never replayed when one opens).
  const auto switchTouch = SampleSwitchTouch(guestRefreshWillConsume);
  pollingState.HostPointerDown = switchTouch.Pressed;
  pollingState.HostPointerX = switchTouch.X;
  pollingState.HostPointerY = switchTouch.Y;
#else
  {
    const auto hostPointer = window.GetMousePos();
    const float hostWidth = std::max(static_cast<float>(window.GetWidth()), 1.0F);
    const float hostHeight = std::max(static_cast<float>(window.GetHeight()), 1.0F);
    pollingState.HostPointerDown = !hostGuiVisible && window.GetMouseState(Ship::LUS_MOUSE_BTN_LEFT);
    pollingState.HostPointerX = std::clamp(static_cast<float>(hostPointer.x) / hostWidth, 0.0F, 1.0F);
    pollingState.HostPointerY = std::clamp(static_cast<float>(hostPointer.y) / hostHeight, 0.0F, 1.0F);
  }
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
    auto touch =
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
    if (singleScreenTouch != nullptr && *singleScreenTouch) {
      if (!pointerPressed) {
        pollingState.ActiveSingleScreenTouch = false;
      } else if (touch.Inside) {
        if (!pollingState.ActiveSingleScreenTouch) {
          pollingState.ActiveSingleScreenTouch = true;
          pollingState.SingleScreenTouchStartX = touch.X;
          pollingState.SingleScreenTouchStartY = touch.Y;
        }
      } else if (pollingState.ActiveSingleScreenTouch) {
        // Finger started on a lower-screen element and dragged outside without
        // lifting: keep TouchPressed=true at a neutral off-button corner so the
        // 3DS UI cancels the press instead of seeing a synthetic finger-up click.
        const bool startedOnBottomRightControl =
            pollingState.SingleScreenTouchStartY >= 188U &&
            pollingState.SingleScreenTouchStartX >= 42U;
        touch.Inside = true;
        touch.Pressed = true;
        touch.X = startedOnBottomRightControl ? 0U : 319U;
        touch.Y = startedOnBottomRightControl ? 0U : 239U;
      }
    } else {
      pollingState.ActiveSingleScreenTouch = false;
    }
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
  uint32_t suppressedHidMask = 0U;
  if (shortcutComboHeld || (menuUsesLRStartSelect && lrOrZlZrHeld)) {
    suppressedHidMask |=
        Sm3dlNativeGame::NativeA32HidButtonMask(
            Sm3dlNativeGame::NativeA32HidButton::Start) |
        Sm3dlNativeGame::NativeA32HidButtonMask(
            Sm3dlNativeGame::NativeA32HidButton::Select);
  }
  if (shortcutTapMask != 0U) {
    suppressedHidMask |= MapGamepadMaskToCtrHidButtons(shortcutTapMask, config);
  }
  frame.Hid.Buttons &= ~suppressedHidMask;

  // StepButtonEdgeLatch: captures every >= 5 ms tap and 15+ Hz rapid mash
  // (1 -> 0 -> 1) across 200 Hz Switch HID FIFOs and desktop SDL events without
  // clearing pending edges on non-step VBlanks (committed in window_frame.cpp
  // only when a guest step completes).
  auto &edgeRuntime = Sm3dlNativeGame::SharedHidEdgeCaptureRuntime();
  if (hostGuiVisible) {
    edgeRuntime.Reset(0U);
  } else {
    const uint32_t startMask =
        Sm3dlNativeGame::NativeA32HidButtonMask(
            Sm3dlNativeGame::NativeA32HidButton::Start);
    const uint32_t eligibleMask =
        (ThreeDsRecomp::Input::kStandardHidButtonMask |
         ThreeDsRecomp::Input::kExtraHidButtonMask) &
        ~startMask & ~suppressedHidMask;
    const uint32_t physicalHidButtons = frame.Hid.Buttons;
    const uint32_t padPhysicalHid =
        MapGamepadMaskToCtrHidButtons(
            RawSdlButtonsToGamepadMask(guestPadButtons), config) &
        eligibleMask;
    const uint32_t nonPadPhysicalHid = physicalHidButtons & ~padPhysicalHid;
    const uint32_t fifoRisingHid =
        MapGamepadMaskToCtrHidButtons(fifoRisingGamepad, config) & eligibleMask;
    const uint32_t fifoFallingHid =
        MapGamepadMaskToCtrHidButtons(fifoFallingGamepad, config) & eligibleMask;
    edgeRuntime.Latch.ObservePoll(physicalHidButtons, fifoRisingHid, fifoFallingHid);
    const uint32_t resolvedHid =
        edgeRuntime.Latch.ResolveForRefresh(physicalHidButtons, eligibleMask);
    frame.Hid.Buttons =
        (frame.Hid.Buttons & ~eligibleMask) | (resolvedHid & eligibleMask);
    edgeRuntime.LastRawPhysicalButtons = physicalHidButtons;
    edgeRuntime.LastNonPadButtons = nonPadPhysicalHid;
    edgeRuntime.LastDeliveredButtons = frame.Hid.Buttons;
    edgeRuntime.LastEligibleMask = eligibleMask;
    if (subFrameGamepadCount > 0U) {
      edgeRuntime.SubFrameCount = subFrameGamepadCount;
      for (size_t i = 0U; i < subFrameGamepadCount; ++i) {
        const uint32_t subHid =
            (MapGamepadMaskToCtrHidButtons(subFrameGamepadSamples[i], config) &
             eligibleMask) |
            (nonPadPhysicalHid & ~suppressedHidMask);
        edgeRuntime.SubFrameButtons[i] = subHid;
      }
    } else {
      edgeRuntime.SubFrameCount = 0U;
    }
  }
  PollCoopExtraPorts(devices.get(), sdlDeviceRev, selectedInstanceId,
                     pollingState.CachedBaseConfig, hostGuiVisible,
                     triggerThreshold, host.SamplePeriodSeconds);
  return frame;
}

// Fast late physical pad refresh called after a > 0.4 ms AdvanceGuestClockTo
// right before AdvanceHidToCurrentTick so button edges that arrived during
// guest clock work reach the guest in the same VBlank.
bool RefreshLivePadButtonsForHid(
    NativeControlPollingState &pollingState,
    uint32_t *latestResolvedButtonsOut) noexcept {
  if (latestResolvedButtonsOut == nullptr) {
    return false;
  }
  auto &edgeRuntime = Sm3dlNativeGame::SharedHidEdgeCaptureRuntime();
  const uint32_t eligibleMask = edgeRuntime.LastEligibleMask;
  if (eligibleMask == 0U) {
    return false;
  }
  const auto &config = pollingState.CachedEffectiveConfig;
  if (!config.ControllerEnabled) {
    return false;
  }
  uint32_t freshPadGamepadMask = 0U;
  uint32_t freshRisingGamepad = 0U;
  uint32_t freshFallingGamepad = 0U;
  bool gotPadState = false;
  bool needsSdlPoll = true;
  uint32_t savestateShortcutGamepadMask = 0U;
  if (Sm3dlNativeGame::SettingsMenuRuntime::SuppressesSavestateShortcutButtons()) {
#if defined(__SWITCH__)
    const bool crossShoulders =
        Ship::ConnectedPhysicalDeviceManager::SwitchCrossedShoulders();
#else
    constexpr bool crossShoulders = false;
#endif
    if (crossShoulders) {
      savestateShortcutGamepadMask =
          (uint32_t{1U} << Sm3dlNativeGame::ControllerTapLatch::kLeftTrigger) |
          (uint32_t{1U} << Sm3dlNativeGame::ControllerTapLatch::kRightTrigger);
    } else {
      savestateShortcutGamepadMask =
          (uint32_t{1U} << static_cast<int>(SDL_CONTROLLER_BUTTON_LEFTSHOULDER)) |
          (uint32_t{1U} << static_cast<int>(SDL_CONTROLLER_BUTTON_RIGHTSHOULDER));
    }
  }
#if defined(__SWITCH__)
  // Read Horizon's 200 Hz Npad shared-memory ring directly (lock-free, zero
  // SDL joystick_lock contention with the render thread's SDL_PumpEvents) for
  // Player 1 on Handheld / Pro Controller / Dual Joy-Con. Fall back to SDL2
  // only for sideways single Joy-Con, non-slot-0 Player 1, or opt-in tap latch.
  if (pollingState.CachedSdlInstanceId <= 0) {
    const auto switchSample = SwitchNpadFifo().SampleWithSticks();
    const auto &switchFifo = switchSample.Edges;
    if (switchFifo.HasSamples) {
      gotPadState = true;
      freshPadGamepadMask = switchFifo.LatestButtons & ~savestateShortcutGamepadMask;
      freshRisingGamepad = switchFifo.RisingEdges & ~savestateShortcutGamepadMask;
      freshFallingGamepad = switchFifo.FallingEdges & ~savestateShortcutGamepadMask;
      if (switchFifo.SubFrameCount > 0U) {
        for (size_t i = 0U; i < switchFifo.SubFrameCount; ++i) {
          const uint32_t subHid =
              (MapGamepadMaskToCtrHidButtons(
                   switchFifo.SubFrameSamples[i] & ~savestateShortcutGamepadMask, config) &
               eligibleMask) |
              edgeRuntime.LastNonPadButtons;
          if (edgeRuntime.SubFrameCount < edgeRuntime.SubFrameButtons.size()) {
            edgeRuntime.SubFrameButtons[edgeRuntime.SubFrameCount++] = subHid;
          } else {
            edgeRuntime.SubFrameButtons[edgeRuntime.SubFrameButtons.size() - 1U] = subHid;
          }
        }
      }
      if (switchSample.Sticks.Valid && !ControllerTapLatchEnabled()) {
        needsSdlPoll = false;
      }
    }
  }
#endif
#if defined(__SWITCH__)
  // On Switch, co-op extra ports read Horizon's lock-free 200 Hz Npad FIFO
  // directly (zero SDL joystick mutex contention in RefreshLiveCoopExtraPorts).
  if (needsSdlPoll && DirectPollEnabled()) {
    SDL_GameControllerUpdate();
  }
#else
  if (needsSdlPoll && DirectPollEnabled()) {
    SDL_GameControllerUpdate();
  } else if (StarboardCtr::CoopExtraPorts() > 0U && DirectPollEnabled()) {
    SDL_GameControllerUpdate();
  }
#endif
  RefreshLiveCoopExtraPorts(pollingState);
  if (!gotPadState) {
    SDL_GameController *pad = pollingState.CachedSdlController;
    if (pad == nullptr || SDL_GameControllerGetAttached(pad) != SDL_TRUE) {
      return false;
    }
    const int16_t triggerThreshold = static_cast<int16_t>(
        32767 * std::clamp(config.TriggerDeadZonePercent, 0, 95) / 100);
    for (int i = 0; i < Sm3dlNativeGame::ControllerTapLatch::kButtonCount; ++i) {
      if (SDL_GameControllerGetButton(pad, static_cast<SDL_GameControllerButton>(i)) != 0) {
        freshPadGamepadMask |= uint32_t{1U} << static_cast<unsigned>(i);
      }
    }
    if (SDL_GameControllerGetAxis(pad, SDL_CONTROLLER_AXIS_TRIGGERLEFT) > triggerThreshold) {
      freshPadGamepadMask |=
          uint32_t{1U} << Sm3dlNativeGame::ControllerTapLatch::kLeftTrigger;
    }
    if (SDL_GameControllerGetAxis(pad, SDL_CONTROLLER_AXIS_TRIGGERRIGHT) > triggerThreshold) {
      freshPadGamepadMask |=
          uint32_t{1U} << Sm3dlNativeGame::ControllerTapLatch::kRightTrigger;
    }
    freshPadGamepadMask &= ~savestateShortcutGamepadMask;
    gotPadState = true;
  }
  if (ControllerTapLatchEnabled()) {
    auto &taps = ControllerTaps();
    freshRisingGamepad |= taps.Take() & ~savestateShortcutGamepadMask;
    freshFallingGamepad |= taps.TakeReleases() & ~savestateShortcutGamepadMask;
  }
  const uint32_t freshPhysicalHid =
      edgeRuntime.LastNonPadButtons |
      (MapGamepadMaskToCtrHidButtons(freshPadGamepadMask, config) & eligibleMask);
  const uint32_t freshRisingHid =
      MapGamepadMaskToCtrHidButtons(freshRisingGamepad, config) & eligibleMask;
  const uint32_t freshFallingHid =
      MapGamepadMaskToCtrHidButtons(freshFallingGamepad, config) & eligibleMask;
  edgeRuntime.Latch.ObservePoll(freshPhysicalHid, freshRisingHid, freshFallingHid);
  const uint32_t resolved =
      edgeRuntime.Latch.ResolveForRefresh(freshPhysicalHid, eligibleMask);
  edgeRuntime.LastRawPhysicalButtons = freshPhysicalHid;
  edgeRuntime.LastDeliveredButtons =
      (edgeRuntime.LastDeliveredButtons & ~eligibleMask) | (resolved & eligibleMask);
  *latestResolvedButtonsOut = resolved;
  return true;
}

// Fast fresh analog stick refresh (left Circle Pad and right C-Stick) using the
// already-updated SDL controller state, respecting digital keyboard overrides
// and overlay stick-swallow permissions.
void RefreshLivePadSticksForHid(
    NativeControlPollingState &pollingState,
    const Sm3dlNativeGame::NativeAimProfileTransform &aimTransform,
    bool allowLeftStick,
    bool allowCStick,
    Sm3dlNativeGame::NativeA32InputFrame &inputFrame) noexcept {
  if (!allowLeftStick && !allowCStick) {
    return;
  }
  const auto &config = pollingState.CachedEffectiveConfig;
  if (!config.ControllerEnabled) {
    return;
  }
  Sm3dlNativeGame::NativeControlHostInputState stickHost{};
  bool gotDirectSticks = false;
#if defined(__SWITCH__)
  if (pollingState.CachedSdlInstanceId <= 0) {
    const auto directSticks = SwitchNpadFifo().SampleSticksOnly();
    if (directSticks.Valid) {
      stickHost.LeftStickX = directSticks.LeftX;
      stickHost.LeftStickY = directSticks.LeftY;
      stickHost.RightStickX = directSticks.RightX;
      stickHost.RightStickY = directSticks.RightY;
      gotDirectSticks = true;
    }
  }
#endif
  if (!gotDirectSticks) {
    SDL_GameController *pad = pollingState.CachedSdlController;
    if (pad == nullptr || SDL_GameControllerGetAttached(pad) != SDL_TRUE) {
      return;
    }
    const auto invertAxis = [](int16_t value) noexcept {
      return static_cast<int16_t>(
          std::clamp(-static_cast<int32_t>(value), -32767, 32767));
    };
    stickHost.LeftStickX =
        SDL_GameControllerGetAxis(pad, SDL_CONTROLLER_AXIS_LEFTX);
    stickHost.LeftStickY = invertAxis(
        SDL_GameControllerGetAxis(pad, SDL_CONTROLLER_AXIS_LEFTY));
    stickHost.RightStickX =
        SDL_GameControllerGetAxis(pad, SDL_CONTROLLER_AXIS_RIGHTX);
    stickHost.RightStickY = invertAxis(
        SDL_GameControllerGetAxis(pad, SDL_CONTROLLER_AXIS_RIGHTY));
  }
  Sm3dlNativeGame::NativeAimProfileTransform effectiveAimTransform = aimTransform;
  const bool liveAimInvX = Sm3dlNativeGame::SettingsMenuRuntime::InvertAimX();
  const bool liveAimInvY = Sm3dlNativeGame::SettingsMenuRuntime::InvertAimY();
  Sm3dlNativeGame::ApplyNativeRightStickAimInvert(
      config, liveAimInvX, liveAimInvY, stickHost, effectiveAimTransform);
  auto rightStickCopy = pollingState.RightStickProfile;
  auto stickFrame = MapNativeControlInput(
      config, stickHost, effectiveAimTransform, &rightStickCopy, false, nullptr);
  Sm3dlNativeGame::ApplyNativeScopeCirclePadAimInvert(
      pollingState.ScopeAimActive, liveAimInvX, liveAimInvY, stickFrame);
  const bool digitalCirclePadHeld =
      pollingState.PhysicalActions[static_cast<size_t>(
          Sm3dlNativeGame::NativeControlAction::MoveForward)] ||
      pollingState.PhysicalActions[static_cast<size_t>(
          Sm3dlNativeGame::NativeControlAction::MoveBackward)] ||
      pollingState.PhysicalActions[static_cast<size_t>(
          Sm3dlNativeGame::NativeControlAction::MoveLeft)] ||
      pollingState.PhysicalActions[static_cast<size_t>(
          Sm3dlNativeGame::NativeControlAction::MoveRight)];
  if (allowLeftStick && !digitalCirclePadHeld) {
    inputFrame.Hid.CirclePadX = stickFrame.Hid.CirclePadX;
    inputFrame.Hid.CirclePadY = stickFrame.Hid.CirclePadY;
  }
  const bool digitalCStickHeld =
      pollingState.PhysicalActions[static_cast<size_t>(
          Sm3dlNativeGame::NativeControlAction::LookUp)] ||
      pollingState.PhysicalActions[static_cast<size_t>(
          Sm3dlNativeGame::NativeControlAction::LookDown)] ||
      pollingState.PhysicalActions[static_cast<size_t>(
          Sm3dlNativeGame::NativeControlAction::LookLeft)] ||
      pollingState.PhysicalActions[static_cast<size_t>(
          Sm3dlNativeGame::NativeControlAction::LookRight)];
  if (allowCStick && !digitalCStickHeld) {
    inputFrame.CStick = stickFrame.CStick;
  }
}

// Fast fresh input poll right before the second refresh of a Pair pass:
// updates physical buttons (including Switch 200 Hz FIFO + StepButtonEdgeLatch)
// and analog sticks without re-entering SettingsMenuRuntime::Sample or touch
// hold counters.
bool RefreshLivePadInputForPairStep(
    NativeControlPollingState &pollingState,
    const Sm3dlNativeGame::NativeAimProfileTransform &aimTransform,
    bool allowCStick,
    Sm3dlNativeGame::NativeA32InputFrame &physicalInputFrame) noexcept {
  uint32_t freshButtons = 0U;
  if (!RefreshLivePadButtonsForHid(pollingState, &freshButtons)) {
    return false;
  }
  const auto &edgeRuntime = Sm3dlNativeGame::SharedHidEdgeCaptureRuntime();
  const uint32_t eligibleMask = edgeRuntime.LastEligibleMask;
  physicalInputFrame.Hid.Buttons =
      (physicalInputFrame.Hid.Buttons & ~eligibleMask) |
      (freshButtons & eligibleMask);
  RefreshLivePadSticksForHid(pollingState, aimTransform, true, allowCStick,
                             physicalInputFrame);
  return true;
}

Sm3dlNativeGame::NativeA32InputFrame ResolveNativeA32GuestInput(
    const Sm3dlNativeGame::NativeA32InputFrame &physical,
    const Sm3dlNativeGame::NativeA32InputTimeline &timeline,
    uint32_t guestFrameIndex, uint32_t runFrameIndex,
    Sm3dlNativeGame::NativeA32PolledButtonLatch &startButtonLatch,
    const Sm3dlNativeGame::CtrTitleTouchShortcut *touchShortcut,
    bool touchShortcutAllowed,
    Sm3dlNativeGame::CtrTouchShortcutState *touchShortcutState,
    bool shareMenuControlsWithCoop) {
  auto resolved = physical;
  if (timeline.Enabled()) {
    resolved = timeline.Sample(guestFrameIndex, runFrameIndex);
    resolved.Exit = physical.Exit;
  } else {
    const uint32_t lMask = Sm3dlNativeGame::NativeA32HidButtonMask(
        Sm3dlNativeGame::NativeA32HidButton::L);
    const uint32_t rMask = Sm3dlNativeGame::NativeA32HidButtonMask(
        Sm3dlNativeGame::NativeA32HidButton::R);
    const uint32_t zlMask = Sm3dlNativeGame::NativeA32HidButtonMask(
        Sm3dlNativeGame::NativeA32HidButton::Zl);
    const uint32_t zrMask = Sm3dlNativeGame::NativeA32HidButtonMask(
        Sm3dlNativeGame::NativeA32HidButton::Zr);
    const uint32_t start = Sm3dlNativeGame::NativeA32HidButtonMask(
        Sm3dlNativeGame::NativeA32HidButton::Start);
    const uint32_t select = Sm3dlNativeGame::NativeA32HidButtonMask(
        Sm3dlNativeGame::NativeA32HidButton::Select);
    // Allow joined co-op players equal access to Pause (Start), touch
    // shortcuts (e.g. course reserve item / map character swap), and
    // non-course menus (Pause, Map, Game Over, Title).
    const uint32_t dpadUp = Sm3dlNativeGame::NativeA32HidButtonMask(
        Sm3dlNativeGame::NativeA32HidButton::DpadUp);
    const uint32_t coopWanted = StarboardCtr::CoopExtraPorts();
    for (uint32_t port = 1U; port <= coopWanted; ++port) {
      const auto cp = StarboardCtr::ReadCoopPort(port);
      if (!cp.Joined || !cp.Connected) {
        continue;
      }
      const uint32_t p2Buttons = cp.GuestButtons | cp.TapLatchedButtons;
      const bool p2Pause = StarboardCtr::CoopPortTriggersPause(cp);
      if (p2Pause) {
        resolved.Hid.Buttons |= start;
      }
      if (touchShortcut != nullptr && touchShortcutAllowed) {
        const bool p1PressedShortcut =
            (physical.Hid.Buttons & touchShortcut->ButtonMask) != 0U;
        const bool p2DirectShortcut =
            (p2Buttons & touchShortcut->ButtonMask) != 0U;
        const bool p2ReserveShortcut =
            !p2Pause && StarboardCtr::CoopPortTriggersReserveItem(cp) &&
            (touchShortcut->ButtonMask & dpadUp) != 0U;
        if (p1PressedShortcut) {
          StarboardCtr::SetCoopReserveItemRequester(1U);
        } else if (p2DirectShortcut || p2ReserveShortcut) {
          StarboardCtr::SetCoopReserveItemRequester(
              static_cast<uint8_t>(port + 1U));
        }
        resolved.Hid.Buttons |= (p2Buttons & touchShortcut->ButtonMask);
        if (p2ReserveShortcut) {
          resolved.Hid.Buttons |= dpadUp;
        }
      }
      if (shareMenuControlsWithCoop) {
        const uint32_t menuMask =
            Sm3dlNativeGame::NativeA32HidButtonMask(Sm3dlNativeGame::NativeA32HidButton::A) |
            Sm3dlNativeGame::NativeA32HidButtonMask(Sm3dlNativeGame::NativeA32HidButton::B) |
            Sm3dlNativeGame::NativeA32HidButtonMask(Sm3dlNativeGame::NativeA32HidButton::X) |
            Sm3dlNativeGame::NativeA32HidButtonMask(Sm3dlNativeGame::NativeA32HidButton::Y) |
            Sm3dlNativeGame::NativeA32HidButtonMask(Sm3dlNativeGame::NativeA32HidButton::DpadRight) |
            Sm3dlNativeGame::NativeA32HidButtonMask(Sm3dlNativeGame::NativeA32HidButton::DpadLeft) |
            dpadUp |
            Sm3dlNativeGame::NativeA32HidButtonMask(Sm3dlNativeGame::NativeA32HidButton::DpadDown) |
            lMask | rMask | 0xF0000000U;
        resolved.Hid.Buttons |= (p2Buttons & menuMask);
        if (std::abs(resolved.Hid.CirclePadX) < 16 &&
            std::abs(resolved.Hid.CirclePadY) < 16 &&
            (std::abs(cp.CirclePadX) >= 16 || std::abs(cp.CirclePadY) >= 16)) {
          resolved.Hid.CirclePadX = cp.CirclePadX;
          resolved.Hid.CirclePadY = cp.CirclePadY;
        }
      }
    }
    const bool suppressSoftReset =
        Sm3dlNativeGame::SettingsMenuRuntime::MenuShortcutUsesLRStartSelect() &&
        (((resolved.Hid.Buttons & (lMask | rMask)) == (lMask | rMask)) ||
         ((resolved.Hid.Buttons & (zlMask | zrMask)) == (zlMask | zrMask)));
    if (suppressSoftReset) {
      startButtonLatch = {};
      resolved.Hid.Buttons &= ~(start | select);
    } else {
      const bool physicalStartHeld = (resolved.Hid.Buttons & start) != 0U;
      if (Sm3dlNativeGame::ResolveNativeA32PolledButton(
              physicalStartHeld, startButtonLatch)) {
        resolved.Hid.Buttons |= start;
      } else {
        resolved.Hid.Buttons &= ~start;
      }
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

void CommitCoopExtraPortSteps() noexcept {
  const uint32_t wanted = StarboardCtr::CoopExtraPorts();
  if (wanted == 0U) {
    return;
  }
  auto &state = CoopExtraPorts();
  for (uint32_t port = 1U; port <= wanted; ++port) {
    if (StarboardCtr::IsCoopPortScripted(port)) {
      continue;
    }
    state.EdgeLatch[port].CommitStep(state.LastDelivered[port],
                                     kCoopStepLatchEligibleMask);
    state.TapLatched[port] = 0U;
  }
}

void ShutdownNativeA32WindowInput() noexcept {
  BindingCaptureTimer() = {};
  Sm3dlNativeGame::SharedHidEdgeCaptureRuntime().Reset(0U);
  auto &coopState = CoopExtraPorts();
  for (uint32_t port = 1U; port <= StarboardCtr::kCoopMaxExtraPorts; ++port) {
    ResetCoopPortEdgeState(coopState, port);
  }
#if defined(__SWITCH__)
  SwitchNpadFifo().Reset();
  SwitchSixAxis().Shutdown();
#endif
}

} // namespace Sm3dlA32Window
