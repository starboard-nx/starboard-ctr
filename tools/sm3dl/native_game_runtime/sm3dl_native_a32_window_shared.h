#pragma once

// Shared declarations of the A32 window host (sm3dl_native_a32_window.cpp) and its topic files:
// the dispatch and projection state, and the functions the window calls.

#include "sm3dl_native_a32_window.h"
#include "ctr_library_natives.h"
#include "ctr_widescreen_frustum.h"
#include "starboard_title_hooks.h"
#include "three_ds_sdl_controller.h"
#include "sm3dl_prebackend_budget.h"
#include "sm3dl_cpu_phase_probe.h"
#if defined(__SWITCH__)
#include "fast/sm3dl/debug_menu.h"
#endif
#include "fast/renderer/frame_time_distribution.h"
#include "fast/renderer/slow_frame_samples.h"
#include "fast/renderer3ds/pica_program_preparation.h"
#include "fast/renderer3ds/slow_step_trace.h"
#include "sm3dl_native_preparation_screen.h"
#include "sm3dl_game_language_panel.h"
#include "sm3dl_video_settings_panel.h"
#include "sm3dl_graphics_settings_schedule.h"
#include "sm3dl_scene_environment.h"
#ifdef SM3DL_WHOLE_AOT_PRODUCT_MODE
#include "sm3dl_native_crash_diagnostics.h"
#endif

#include "sm3dl_a32_provenance.h"
#include "sm3dl_demo_host_context.h"
#include "sm3dl_demo_host_io.h"
#include "sm3dl_demo_host_screenshot.h"
#include "sm3dl_demo_host_window_timing.h"
#include "sm3dl_native_a32_ctr_host.h"
#include "sm3dl_native_a32_dsp_hle.h"
#include "sm3dl_native_a32_dsp_memory_adapter.h"
#include "sm3dl_native_a32_process_image.h"
#include "sm3dl_native_a32_registry.h"
#include "sm3dl_native_a32_savestate.h"
#include "sm3dl_native_a32_scene_view.h"
#include "fast/sm3dl/grass_interaction_bridge.h"
#include "sm3dl_native_a32_timing_probe.h"
#include "sm3dl_native_compiled_functions.h"
#include "sm3dl_native_controls_settings_panel.h"
#include "ctr_frame_boundary.h"
#include "sm3dl_native_frame_rate.h"
#include "sm3dl_native_game_bootstrap.h"
#include "sm3dl_native_mass_aot.h"
#include "sm3dl_native_pcm_diagnostics.h"
#include "sm3dl_native_presentation_pacer.h"
#include "sm3dl_native_pica_frontend.h"
#include "sm3dl_native_pica_composition.h"
#include "sm3dl_native_pica_presentation_scheduler.h"
#include "sm3dl_native_render_command_stream.h"
#include "sm3dl_native_pica_semantic_trace.h"
#include "sm3dl_native_pica_submission.h"
#include "sm3dl_native_pica_visual_frame.h"
#include "sm3dl_native_pica_visual_savestate.h"
#include "sm3dl_native_pica_vulkan_bridge.h"
#include "sm3dl_native_pica_vulkan_plan.h"
#include "sm3dl_native_scenario_bootstrap.h"
#include "sm3dl_native_temporal_event_ledger.h"
#include "sm3dl_native_true_aot_blocks.h"
#include "sm3dl_native_whole_aot_runtime.h"
#ifdef SM3DL_NATIVE_DIRECT_AOT_PLUGIN
#include "sm3dl_native_direct_aot.h"
#endif

#include "fast/Fast3dGui.h"
#include "fast/Fast3dWindow.h"
#include "fast/sm3dl/graphics_settings_persistence.h"
#include "fast/sm3dl/graphics_settings_runtime.h"
#include "fast/sm3dl/graphics_settings_window.h"
#include "fast/sm3dl/perspective_fov_policy.h"
#include "fast/sm3dl/presentation_pacing_policy.h"
#include "fast/sm3dl/title_render_backend.h"
#include "ship/Context.h"
#include "ship/audio/Audio.h"
#include "ship/audio/AudioPlayer.h"
#include "ship/controller/controldeck/ControlDeck.h"
#include "ship/controller/controldevice/controller/mapping/keyboard/KeyboardScancodes.h"
#include "ship/controller/physicaldevice/ConnectedPhysicalDeviceManager.h"
#include "ship/controller/physicaldevice/GlobalSDLDeviceSettings.h"
#include "ship/window/gui/Gui.h"

#include <SDL2/SDL.h>
#include <imgui.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(_WIN32)
#include <Windows.h>
#elif defined(__linux__)
#include <unistd.h>
#endif

namespace Sm3dlA32Window {

inline constexpr uint64_t kCtrArm11TicksPerSecond = 268111856ULL;
inline constexpr uint64_t kGuestDisplayRefreshRate =
    Sm3dlNativeGame::kSm3dlNativeTimeUnitsPerSecond;
inline constexpr uint32_t kMinimumHostAudioPrebufferMilliseconds = 100U;
inline constexpr uint64_t kA32RuntimeSampleDenominator = 64ULL;
inline constexpr uint64_t kNativeDependencyRenderTargetNamespace = 1ULL;
inline constexpr uint64_t kVisualInterpolationRenderTargetNamespace = 2ULL;
// Reduced-resolution in-between frames (config/interp_scale): images of
// their own, at the lower scale, so the full-scale ones stay intact.
inline constexpr uint64_t kReducedVisualRenderTargetNamespace = 3ULL;
inline constexpr size_t kMaximumPicaDrainPassesPerRefresh = 64U;
inline constexpr size_t kMaximumA32BlockTraceRecords = 65'536U;

namespace CpuProbe = Sm3dlNativeGame::CpuPhaseProbe;

struct NativeFramePhaseTiming {
  double GuestSeconds = 0.0;
  double GuestInsidePicaSubmitSeconds = 0.0;
  double PicaSubmitBoostSeconds = 0.0;
  double PicaSubmitWaitSeconds = 0.0;
  double PicaSubmitDeliverSeconds = 0.0;
  double GuestClockSeconds = 0.0;
  double FrameStartSeconds = 0.0;
  double HostFrameStartSeconds = 0.0;
  double InputPollSeconds = 0.0;
  double RendererFrameStartSeconds = 0.0;
  double DspMixSeconds = 0.0;
  double AudioOutputSeconds = 0.0;
  double PicaSubmitSeconds = 0.0;
  double PicaPlanSeconds = 0.0;
  double PicaBackendSeconds = 0.0;
  double PicaDiagnosticsSeconds = 0.0;
  double VisualPresentationSeconds = 0.0;
  double VisualReplaySeconds = 0.0;
  double PresentSeconds = 0.0;
  double PacingWaitSeconds = 0.0;
  std::array<double, 15> Values() const {
    return {GuestSeconds, FrameStartSeconds, HostFrameStartSeconds, InputPollSeconds,
      RendererFrameStartSeconds, DspMixSeconds, AudioOutputSeconds, PicaSubmitSeconds,
      PicaPlanSeconds, PicaBackendSeconds, PicaDiagnosticsSeconds,
      VisualPresentationSeconds, VisualReplaySeconds, PresentSeconds, PacingWaitSeconds};
  }
};

struct NativeAudioOutputDiagnostics {
  void Observe(uint32_t hostFrame, int32_t before, int32_t after,
               uint64_t requestedFrames, int32_t desiredBuffered) {
    const auto now = std::chrono::steady_clock::now();
    if (HasSubmitTime) {
      const double gapSeconds =
          std::chrono::duration<double>(now - LastSubmitTime).count();
      MaximumSubmitGapSeconds = std::max(MaximumSubmitGapSeconds, gapSeconds);
      if (gapSeconds >= 0.05 && SubmitGapEvents.size() < 64U) {
        SubmitGapEvents.push_back({
            {"host_frame", hostFrame},
            {"gap_seconds", gapSeconds},
            {"buffered_before", before},
        });
      }
    }
    LastSubmitTime = now;
    HasSubmitTime = true;
    ++SubmitCalls;
    RequestedFrames += requestedFrames;
    if (!HasBufferObservation) {
      MinimumBufferedBefore = before;
      MaximumBufferedBefore = before;
      MinimumBufferedAfter = after;
      MaximumBufferedAfter = after;
      HasBufferObservation = true;
    } else {
      MinimumBufferedBefore = std::min(MinimumBufferedBefore, before);
      MaximumBufferedBefore = std::max(MaximumBufferedBefore, before);
      MinimumBufferedAfter = std::min(MinimumBufferedAfter, after);
      MaximumBufferedAfter = std::max(MaximumBufferedAfter, after);
    }
    const bool wasPrimed = Primed;
    if (after >= desiredBuffered) {
      Primed = true;
    }
    if (wasPrimed && before == 0) {
      ++StarvationObservations;
      StarvationEvents.push_back({
          {"host_frame", hostFrame},
          {"buffered_before", before},
          {"buffered_after", after},
          {"requested_frames", requestedFrames},
      });
    }
    const uint64_t growth =
        after > before ? static_cast<uint64_t>(after - before) : 0U;
    if (growth < requestedFrames) {
      EstimatedShortfallFrames += requestedFrames - growth;
      ++ShortGrowthSubmissions;
    }
  }

  bool HasBufferObservation = false;
  bool HasSubmitTime = false;
  bool Primed = false;
  std::chrono::steady_clock::time_point LastSubmitTime{};
  double MaximumSubmitGapSeconds = 0.0;
  uint64_t SubmitCalls = 0;
  uint64_t RequestedFrames = 0;
  uint64_t ShortGrowthSubmissions = 0;
  uint64_t EstimatedShortfallFrames = 0;
  uint64_t StarvationObservations = 0;
  int32_t MinimumBufferedBefore = 0;
  int32_t MaximumBufferedBefore = 0;
  int32_t MinimumBufferedAfter = 0;
  int32_t MaximumBufferedAfter = 0;
  nlohmann::json StarvationEvents = nlohmann::json::array();
  nlohmann::json SubmitGapEvents = nlohmann::json::array();
};

struct NativeInputConsumerDiagnostics {
  uint64_t Samples = 0;
  uint64_t ReadFailures = 0;
  uint64_t HeldFrames = 0;
  uint64_t PressedFrames = 0;
  uint64_t ReleasedFrames = 0;
  uint32_t LastHeld = 0;
  uint32_t LastPressed = 0;
  uint32_t LastReleased = 0;
  uint32_t LastRawCurrent = 0;
  uint32_t LastRawPrevious = 0;
  bool HasPrevious = false;
  nlohmann::json Transitions = nlohmann::json::array();

  void Observe(Sm3dlNativeGame::NativeA32Memory &memory, uint32_t hostFrame) {
    static_cast<void>(memory);
    static_cast<void>(hostFrame);
  }
};

struct NativeSceneProjectionState {
  struct CallsiteStats {
    uint64_t Calls = 0;
    float FirstLeft = 0.0F;
    float FirstRight = 0.0F;
    std::array<float, 6> LastFrustum{};
  };

  Fast::Sm3dl::ScenePresentationPolicy Presentation{};
  float FovMultiplier = 1.0F;
  uint64_t FrustumCalls = 0;
  uint64_t OrthographicCalls = 0;
  std::map<std::pair<uint32_t, uint32_t>, CallsiteStats> Callsites;
};

struct NativeWidescreenProjectionState {
  struct A32BlockTraceRecord {
    uint32_t HostFrame = 0;
    uint32_t Pc = 0;
    uint64_t MemoryWriteGeneration = 0;
    uint64_t MemoryWriteFingerprint = 0;
    uint64_t FastReadMismatchCount = 0;
    uint32_t LastFastReadMismatchAddress = 0;
    uint64_t LastFastReadMismatchValue = 0;
    uint64_t LastCheckedReadMismatchValue = 0;
    std::array<uint32_t, 16> Registers{};
    uint32_t Cpsr = 0;
    uint32_t Fpscr = 0;
    uint32_t ThreadPointer = 0;
    std::array<uint32_t, 32> Vfp{};
    uint32_t ExclusiveAddress = 0;
    uint64_t ExclusiveToken = 0;
    uint8_t ExclusiveSize = 0;
    bool ExclusiveValid = false;
  };

  NativeSceneProjectionState Projection;
  bool CollectExtendedDiagnostics = false;
  uint32_t CurrentHostFrame = 0;
  bool ProfileA32Blocks = false;
  uint64_t BlockEntries = 0;
  uint32_t BlockSampleState = 0x6D2B79F5U;
  std::unordered_map<uint32_t, uint64_t> BlockSamples;
  bool TraceA32Blocks = false;
  bool BlockTraceTruncated = false;
  uint64_t BlockTraceRecordsObserved = 0;
  Sm3dlNativeGame::NativeA32Memory *TraceMemory = nullptr;
  std::deque<A32BlockTraceRecord> BlockTrace;
  Sm3dlNativeGame::Sm3dlPicaCompositionDomain *PicaCompositionDomain = nullptr;
  Sm3dlNativeGame::Sm3dlNativePicaCompositionTracker *PicaCompositionTracker =
      nullptr;
  Sm3dlNativeGame::NativeFrameRatePolicy *FrameRatePolicy = nullptr;
  Sm3dlNativeGame::FrameBoundaryProvider *FrameBoundary = nullptr;
  Sm3dlNativeGame::NativeA32SceneViewProbe *SceneViewProbe = nullptr;
  Sm3dlNativeGame::NativeA32PlayerTimingProbe *PlayerTimingProbe = nullptr;
  Sm3dlNativeGame::NativeTemporalEventLedger *TemporalEventLedger = nullptr;
  nlohmann::json PlayerTimingEvents = nlohmann::json::array();
  bool PlayerTimingEventsTruncated = false;
};

struct NativeCandidateDispatchState {
  sm3dl::recomp::a32::BlockEntryCallback BlockEntry = nullptr;
  void *BlockEntryUser = nullptr;
  std::span<const uint32_t> BlockEntryPcs;
  Sm3dlNativeGame::Sm3dlMassAotPcFilter MassAotBlockEntryFilter;
  Sm3dlNativeGame::Sm3dlMassAotPcFilter MassAotObservableExitFilter;
  Sm3dlNativeGame::NativeA32Memory *Memory = nullptr;
  bool MassAot = false;
  bool CompiledFunctions = false;
  bool WholeAot = false;
  bool ManualCompiledFunctions = false;
  bool TrueAotBlocks = false;
  bool ProfileRuntime = false;
  Sm3dlNativeGame::NativeA32PolledButtonLatch StartButtonLatch;
  std::vector<Sm3dlNativeGame::CtrLibraryNativeEntry> LibraryNatives;
  Sm3dlNativeGame::CtrWidescreenFrustum *WidescreenFrustum = nullptr;
  const StarboardCtr::TitleCheatsProvider *TitleCheats = nullptr;
  uint32_t SampleState = 0xA32C0DE1U;
  uint64_t Calls = 0;
  uint64_t Samples = 0;
  uint64_t CompiledSamples = 0;
  uint64_t CompiledSampleNanoseconds = 0;
  uint64_t TrueAotSamples = 0;
  uint64_t TrueAotSampleNanoseconds = 0;
  uint64_t UnhandledSamples = 0;
  uint64_t UnhandledSampleNanoseconds = 0;
  Sm3dlNativeGame::Sm3dlPicaCompositionDomain *PicaCompositionDomain = nullptr;
};

[[nodiscard]] inline StarboardCtr::TitleCheatMemory
MakeTitleCheatMemory(Sm3dlNativeGame::NativeA32Memory &memory) noexcept {
  StarboardCtr::TitleCheatMemory bridge{};
  bridge.Context = &memory;
  bridge.IsMappedFn = [](void *ctx, uint32_t addr, size_t size) noexcept -> bool {
    return static_cast<Sm3dlNativeGame::NativeA32Memory *>(ctx)->IsMapped(addr, size);
  };
  bridge.Read8Fn = [](void *ctx, uint32_t addr, uint8_t *out) noexcept -> bool {
    return static_cast<Sm3dlNativeGame::NativeA32Memory *>(ctx)->Read8(addr, out);
  };
  bridge.Read16Fn = [](void *ctx, uint32_t addr, uint16_t *out) noexcept -> bool {
    return static_cast<Sm3dlNativeGame::NativeA32Memory *>(ctx)->Read16(addr, out);
  };
  bridge.Read32Fn = [](void *ctx, uint32_t addr, uint32_t *out) noexcept -> bool {
    return static_cast<Sm3dlNativeGame::NativeA32Memory *>(ctx)->Read32(addr, out);
  };
  bridge.Write8Fn = [](void *ctx, uint32_t addr, uint8_t value) noexcept -> bool {
    return static_cast<Sm3dlNativeGame::NativeA32Memory *>(ctx)->Write8(addr, value);
  };
  bridge.Write16Fn = [](void *ctx, uint32_t addr, uint16_t value) noexcept -> bool {
    return static_cast<Sm3dlNativeGame::NativeA32Memory *>(ctx)->Write16(addr, value);
  };
  bridge.Write32Fn = [](void *ctx, uint32_t addr, uint32_t value) noexcept -> bool {
    return static_cast<Sm3dlNativeGame::NativeA32Memory *>(ctx)->Write32(addr, value);
  };
  bridge.WriteHostBytesFn = [](void *ctx, uint32_t addr, std::span<const uint8_t> bytes) noexcept -> bool {
    return static_cast<Sm3dlNativeGame::NativeA32Memory *>(ctx)->WriteHostBytes(addr, bytes);
  };
  return bridge;
}

[[nodiscard]] inline StarboardCtr::TitleCheatMemory
MakeTitleCheatMemory(sm3dl::recomp::a32::MemoryBus &memory) noexcept {
  StarboardCtr::TitleCheatMemory bridge{};
  bridge.Context = &memory;
  bridge.IsMappedFn = [](void *, uint32_t, size_t) noexcept -> bool { return true; };
  bridge.Read8Fn = [](void *ctx, uint32_t addr, uint8_t *out) noexcept -> bool {
    return static_cast<sm3dl::recomp::a32::MemoryBus *>(ctx)->Read8(addr, out);
  };
  bridge.Read16Fn = [](void *ctx, uint32_t addr, uint16_t *out) noexcept -> bool {
    return static_cast<sm3dl::recomp::a32::MemoryBus *>(ctx)->Read16(addr, out);
  };
  bridge.Read32Fn = [](void *ctx, uint32_t addr, uint32_t *out) noexcept -> bool {
    return static_cast<sm3dl::recomp::a32::MemoryBus *>(ctx)->Read32(addr, out);
  };
  bridge.Write8Fn = [](void *ctx, uint32_t addr, uint8_t value) noexcept -> bool {
    return static_cast<sm3dl::recomp::a32::MemoryBus *>(ctx)->Write8(addr, value);
  };
  bridge.Write16Fn = [](void *ctx, uint32_t addr, uint16_t value) noexcept -> bool {
    return static_cast<sm3dl::recomp::a32::MemoryBus *>(ctx)->Write16(addr, value);
  };
  bridge.Write32Fn = [](void *ctx, uint32_t addr, uint32_t value) noexcept -> bool {
    return static_cast<sm3dl::recomp::a32::MemoryBus *>(ctx)->Write32(addr, value);
  };
  bridge.WriteHostBytesFn = [](void *ctx, uint32_t addr, std::span<const uint8_t> bytes) noexcept -> bool {
    auto *bus = static_cast<sm3dl::recomp::a32::MemoryBus *>(ctx);
    for (size_t i = 0U; i < bytes.size(); ++i) {
      if (!bus->Write8(addr + static_cast<uint32_t>(i), bytes[i])) return false;
    }
    return true;
  };
  return bridge;
}

struct NativeControlPollingState {
  int32_t ControllerInstance = -1;
  std::array<bool, Sm3dlNativeGame::kNativeControlActionCount>
      PhysicalActions{};
  std::array<bool, Sm3dlNativeGame::kNativeControlActionCount>
      PendingPressedActions{};
  int64_t PendingMouseDeltaX = 0;
  int64_t PendingMouseDeltaY = 0;
  double PendingInputSeconds = 0.0;
  bool GameplayMouseOwned = false;
  uint64_t MouseEligiblePolls = 0;
  uint64_t MouseReleasedPolls = 0;
  uint64_t MouseHostUiPolls = 0;
  uint64_t MouseNativeUiPolls = 0;
  uint64_t MouseCaptureTransitions = 0;
  uint64_t MouseMovementPolls = 0;
  Sm3dlNativeGame::NativeRightStickProfileState RightStickProfile;
  ThreeDsRecomp::Input::VirtualMotionState VirtualMotion;
  bool PreviousMotionControlsOn = true;
  uint32_t PreviousControllerButtons = 0;
  uint32_t PendingControllerButtons = 0;
  bool ActiveSingleScreenTouch = false;
  uint16_t SingleScreenTouchStartX = 0;
  uint16_t SingleScreenTouchStartY = 0;
#if defined(__SWITCH__)
  Fast::Sm3dl::DebugMenuCombo DebugMenuCombo;
#endif
  int64_t DevMouseDeltaX = 0;
  int64_t DevMouseDeltaY = 0;
  bool DevMouseRightHeld = false;
  std::array<float, 2> DevPadLeftStick{};
  std::array<float, 2> DevPadRightStick{};
  // The finger on the touch screen (the left mouse button on a desktop) as
  // a fraction of the window, whatever the page does with touches.
  bool HostPointerDown = false;
  float HostPointerX = 0.0F;
  float HostPointerY = 0.0F;
  // The controller's own buttons by the names printed on them, before any
  // button mapping (bits as StarboardCtr::TitleOverlayHostPad). Valid only
  // while a controller is attached.
  uint16_t HostPadButtons = 0U;
  bool HostPadButtonsValid = false;
  bool DevPadLeftShoulder = false;
  bool DevPadRightShoulder = false;
  uint64_t CachedConfigRevision = 0U;
  Sm3dlNativeGame::NativeControlConfig CachedBaseConfig{};
  Sm3dlNativeGame::NativeControlConfig CachedEffectiveConfig{};
  bool CachedSdlValid = false;
  uint64_t CachedSdlDeviceRevision = 0U;
  SDL_GameController *CachedSdlController = nullptr;
  int32_t CachedSdlInstanceId = -1;
  int32_t CachedSdlTouchpadCount = 0;
  bool CachedSdlHasSelectedDevice = false;
  Sm3dlNativeGame::NativeControlDeviceDescriptor CachedSdlSelectedDevice{};
};

bool ExecuteNativeCandidate(uint32_t pc, sm3dl::recomp::a32::GuestState &state,
                            sm3dl::recomp::a32::MemoryBus &memory,
                            sm3dl::recomp::a32::ExecutionResult *result,
                            uint32_t blockBudget, uint32_t *blocksConsumed,
                            void *user);

// Only the RVCT library routines found by their bytes (LibraryNatives); the
// product build's native block callback (no other native candidate).
bool ExecuteLibraryNative(uint32_t pc, sm3dl::recomp::a32::GuestState &state,
                          sm3dl::recomp::a32::MemoryBus &memory,
                          sm3dl::recomp::a32::ExecutionResult *result,
                          uint32_t blockBudget, uint32_t *blocksConsumed,
                          void *user);

void ApplyNativeWidescreenProjectionPolicy(
    uint32_t pc, sm3dl::recomp::a32::GuestState &state,
    sm3dl::recomp::a32::MemoryBus &memory, void *user);

void ShutdownNativeA32WindowInput() noexcept;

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
                   bool widescreenMenuCorners = false,
                   bool lowerScreenPictureInPicture = false,
                   const Sm3dlNativeGame::NativeA32SingleScreenTouchMapper
                       *singleScreenTouch = nullptr,
                   bool lowerScreenCenteredOverlay = false,
                   bool guestMotionActive = true,
                   bool lowerScreenPictureInPictureTopRight = false,
                   float lowerScreenPipHeightFraction = 0.0F,
                   float lowerScreenPipCropLeft = 0.0F,
                   float lowerScreenPipCropTop = 0.0F,
                   float lowerScreenPipCropRight = 0.0F,
                   float lowerScreenPipCropBottom = 0.0F,
                   const Sm3dl::Renderer::UiOverlayLayoutSpec
                       *lowerScreenOverlayLayout = nullptr,
                   float upperScreenLogicalWidth = 0.0F,
                   float upperScreenLogicalHeight = 0.0F);

Sm3dlNativeGame::NativeA32InputFrame ResolveNativeA32GuestInput(
    const Sm3dlNativeGame::NativeA32InputFrame &physical,
    const Sm3dlNativeGame::NativeA32InputTimeline &timeline,
    uint32_t guestFrameIndex, uint32_t runFrameIndex,
    Sm3dlNativeGame::NativeA32PolledButtonLatch &startButtonLatch,
    const Sm3dlNativeGame::CtrTitleTouchShortcut *touchShortcut = nullptr,
    bool touchShortcutAllowed = false,
    Sm3dlNativeGame::CtrTouchShortcutState *touchShortcutState = nullptr);

} // namespace Sm3dlA32Window
