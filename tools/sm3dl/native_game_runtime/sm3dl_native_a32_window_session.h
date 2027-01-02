#pragma once

// The native A32 window session: one run of the game window, from setup through the frame loop to the
// runtime summary. Methods: sm3dl_native_a32_window.cpp (driver and guest-run helpers), _setup.cpp,
// _frame.cpp (frame loop and renderer side) and _savestate.cpp.

#include "starboard_title_overlay.h"
#include "sm3dl_native_input_latency.h"
#include "sm3dl_native_pair_cadence.h"
#include "three_ds_sdl_controller.h"
#include "sm3dl_prebackend_budget.h"
#include "sm3dl_cpu_phase_probe.h"
#include "fast/renderer/frame_time_distribution.h"
#include "fast/renderer/slow_frame_samples.h"
#include "fast/renderer3ds/pica_program_preparation.h"
#include "sm3dl_native_preparation_screen.h"
#include "sm3dl_input_bench.h"
#include "sm3dl_graphics_settings_schedule.h"
#include "sm3dl_scene_environment.h"
#include "sm3dl_savestate_library.h"
#include "sm3dl_savestate_settings.h"
#include "sm3dl_native_settings_menu_runtime.h"

#include "sm3dl_a32_provenance.h"
#include "sm3dl_demo_host_context.h"
#include "sm3dl_demo_host_screenshot.h"
#include "sm3dl_demo_host_window_timing.h"
#include "sm3dl_native_a32_ctr_host.h"
#include "sm3dl_native_a32_guest_state_dump.h"
#include "ctr_frame_boundary.h"
#include "ctr_handheld_clocks.h"
#include "ctr_right_eye_skip.h"
#include "ctr_widescreen_frustum.h"
#include "ctr_title_profile.h"
#include "sm3dl_native_a32_dsp_hle.h"
#include "sm3dl_host_audio_resampler.h"
#include "sm3dl_host_audio_stream.h"
#include "sm3dl_native_a32_dsp_memory_adapter.h"
#include "sm3dl_native_a32_process_image.h"
#include "sm3dl_native_a32_savestate.h"
#include "sm3dl_native_a32_scene_view.h"
#include "fast/sm3dl/grass_interaction_bridge.h"
#include "sm3dl_native_a32_timing_probe.h"
#include "sm3dl_native_compiled_functions.h"
#include "sm3dl_native_guest_profile.h"
#include "sm3dl_native_frame_rate.h"
#include "sm3dl_native_cadence_governor.h"

#if defined(__SWITCH__)
#include <switch/arm/counter.h>
#endif
#include "sm3dl_native_dynamic_resolution.h"
#include "sm3dl_native_interpolation_pacing.h"
#include "sm3dl_native_step_preprepare.h"
#include "sm3dl_native_reduced_replay.h"
#include "sm3dl_native_launch_frame_rate.h"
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
#include "ctr_single_screen.h"
#include "ctr_docked_touch_nav.h"
#include "ctr_hud_tune.h"
#include "ctr_widescreen_filter.h"
#include "sm3dl_native_pica_visual_frame.h"
#include "sm3dl_native_pica_vulkan_plan.h"
#include "sm3dl_native_pica_deferred_plan.h"
#include "sm3dl_native_half_step.h"
#include "sm3dl_native_load_boost.h"
#include "sm3dl_native_load_cpu_boost.h"
#include "sm3dl_native_pica_gx_worker.h"
#include "sm3dl_native_offload.h"
#include "sm3dl_hitch_recorder.h"
#include "sm3dl_frame_spike_log.h"
#include "sm3dl_vsync_clock.h"
#include "sm3dl_native_scenario_bootstrap.h"
#include "sm3dl_native_temporal_event_ledger.h"
#include "sm3dl_native_whole_aot_runtime.h"
#ifdef SM3DL_NATIVE_DIRECT_AOT_PLUGIN
#include "sm3dl_native_direct_aot.h"
#endif

#include "fast/Fast3dGui.h"
#include "fast/Fast3dWindow.h"
#include "fast/backends/gfx_deko3d_pica_plan.h"
#include "fast/sm3dl/graphics_settings_runtime.h"
#include "fast/sm3dl/graphics_settings_window.h"
#include "fast/sm3dl/presentation_pacing_policy.h"
#include "fast/sm3dl/title_render_backend.h"
#include "ship/Context.h"
#include "ship/audio/Audio.h"
#include "ship/audio/AudioPlayer.h"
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
#include <mutex>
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

#include "sm3dl_native_a32_window_shared.h"
#include "sm3dl_native_a32_window_stats.h"

namespace Sm3dlA32Window {

#if defined(__SWITCH__)
inline size_t gSwitchBlockHookCount = 0U;
inline bool gSwitchBlockHooksSorted = false;
inline bool gSwitchBlockHooksContainProcessEntry = false;
inline uint64_t gSwitchRuntimeHostFrames = 0U;
inline uint32_t gSwitchRuntimeGuestFrames = 0U;
inline std::string gSwitchUiProfile = "unknown";
inline std::string gSwitchGameplayTiming = "unknown";
inline std::string gSwitchControlProfile = "unknown";
inline uint32_t gSwitchPresentationRateHz = 0U;
inline bool gSwitchVisualInterpolation = false;
inline bool gSwitchTopScreen211Assets = false;
inline uint32_t gSwitchWholeAotBlockBudget = 0U;
inline uint64_t gSwitchWholeAotBlockLimitExits = 0U;
inline bool gSwitchPicaGeometryCacheEnabled = false;
inline uint64_t gSwitchPicaGeometryPersistentDraws = 0U;
inline uint64_t gSwitchPicaGeometryPersistentUploads = 0U;
inline uint64_t gSwitchPicaGeometryRegistryEntries = 0U;
inline bool gSwitchPicaGeometryCacheObserved = false;

void WriteSwitchBootStage(const char* stage);
void DrainSwitchBootStatusWriter() noexcept;
#endif

// CtrTitleProfile::ForegroundSpinSlices of the running title (RunUntilGuestWait).
inline uint32_t gForegroundSpinSlices = 0U;
// The last RunUntilGuestWait returned because a foreground thread spun that
// long: the refresh treats it as a wait boundary (it delivers its events and
// goes on instead of resuming the guest at once).
inline bool gForegroundSpinYielded = false;

inline double SecondsSince(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
      .count();
}

#if defined(__SWITCH__)
using FastClockStamp = uint64_t;
inline FastClockStamp FastClockNow() noexcept {
  return armGetSystemTick();
}
inline double FastSecondsSince(FastClockStamp start) noexcept {
  return static_cast<double>(armTicksToNs(armGetSystemTick() - start)) * 1.0e-9;
}
#else
using FastClockStamp = std::chrono::steady_clock::time_point;
inline FastClockStamp FastClockNow() noexcept {
  return std::chrono::steady_clock::now();
}
inline double FastSecondsSince(FastClockStamp start) noexcept {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
      .count();
}
#endif

Sm3dlNativeGame::NativeA32ProcessRunResult
RunUntilGuestWait(
    Sm3dlNativeGame::NativeA32Process &process,
    uint32_t wholeAotBlockBudget,
    const std::atomic<bool> *attention = nullptr,
    const std::chrono::steady_clock::time_point *deadline = nullptr,
    const std::chrono::steady_clock::time_point *secondaryDeadline = nullptr,
    bool allowForegroundSpinWallCap = true,
    const std::chrono::steady_clock::time_point *foregroundWallDeadline = nullptr,
    bool blackoutLoadingActive = false,
    uint32_t *sharedForegroundSlices = nullptr,
    bool pairStepWallBudget = false);

void RequireRunnableGuest(
    const Sm3dlNativeGame::NativeA32ProcessRunResult &result);

void WriteA32BlockTrace(const std::filesystem::path &path,
                        const NativeWidescreenProjectionState &runtime);

class ScopedA32BlockTraceWriter final {
 public:
  ScopedA32BlockTraceWriter(
      const std::filesystem::path &path,
      const NativeWidescreenProjectionState &runtime)
      : Path(path), Runtime(runtime) {}

  ~ScopedA32BlockTraceWriter() {
    if (Written || Path.empty()) {
      return;
    }
    try {
      Write();
    } catch (const std::exception &exception) {
      std::cerr << "sm3dl_native_game: failed to preserve A32 fault trace: "
                << exception.what() << '\n';
    }
  }

  void Write() {
    if (Written || Path.empty()) {
      return;
    }
    WriteA32BlockTrace(Path, Runtime);
    Written = true;
  }

 private:
  std::filesystem::path Path;
  const NativeWidescreenProjectionState &Runtime;
  bool Written = false;
};

// One run of the native A32 window. The members are the former locals of RunSm3dlNativeA32Window, in
// declaration order and with their names: Setup() is the code before the frame loop, RunFrame() its body
// and Finish() the code after it; the setup's lambdas are member functions. A member constructed with
// arguments lives in `<name>Storage` and is emplaced where the local was declared; a reference lives in
// `<name>Pointer`. Methods bind `<name>` to either on entry, so the bodies read as before.
class NativeA32WindowSession {
public:
  explicit NativeA32WindowSession(const Sm3dlNativeGameLaunch &launch) : launch(launch) {}
  // Stops the renderer before any member dies (also when Run throws).
  ~NativeA32WindowSession();
  NativeA32WindowSession(const NativeA32WindowSession &) = delete;
  NativeA32WindowSession &operator=(const NativeA32WindowSession &) = delete;

  void Run();

private:
  struct CopyWriteObserverLifetime {
    Sm3dlNativeGame::NativeA32Memory& Memory;
    ~CopyWriteObserverLifetime() { Memory.SetWriteObserver({}); }
  };

  struct PhysicalMemoryAccessLifetime {
    Fast::Renderer3ds::PicaRenderBackend& Backend;
    ~PhysicalMemoryAccessLifetime() { Backend.SetPicaPhysicalMemoryAccess({}, {}, {}, {}, {}); }
  };

  struct RenderStreamStop {
    Sm3dlNativeGame::NativeRenderCommandStream& Stream;
    ~RenderStreamStop() {
      try {
        Stream.SetMode(Sm3dlNativeGame::NativeRenderCommandStream::Mode::Inline);
      } catch (...) {
      }
    }
  };

  struct GuiRendererRoutingReset {
    Fast::Fast3dGui* Gui;
    ~GuiRendererRoutingReset() {
      if (Gui != nullptr) Gui->SetRendererRouting({});
    }
  };

  void Setup();
  // One iteration of the frame loop; false when the frame closed the window.
  bool RunFrame();
  // The phases of one guest refresh inside RunFrame() (sm3dl_native_a32_window_frame.cpp).
  bool SampleGuestRefreshInput(
      const uint32_t &guestRefreshIndex,
      Sm3dlNativeGame::NativeA32InputFrame &physicalInputFrame,
      Sm3dlNativeGame::NativeA32InputFrame &inputFrame);
  bool UpdateGuestServicesForRefresh(
      Sm3dlNativeGame::NativeA32InputFrame &inputFrame);
  void DeliverDspAudioFrames(uint32_t dspAudioFrames);
  void RunGuestRefresh(
      FastClockStamp hostFrameGuestStart,
      bool loadBoostCatchingUp,
      bool pair30HzStep = false,
      const std::chrono::steady_clock::time_point *hostFrameGuestDeadline = nullptr,
      bool blackoutLoadingActive = false);
  void PresentVisualFrame(const double &presentationElapsedSeconds, const float &visualInterpolationAlpha);
#if defined(__SWITCH__)
  void FlushPeriodicPerfLog(Fast::GfxRenderingAPI &api);
#endif
  // Render thread: the in-between picture (see the definitions).
  bool InBetweenVisualSampleReady() const;
  bool PresentInBetweenVisualSample(double presentationElapsedSeconds, float visualInterpolationAlpha, uint64_t &reducedRefusedThisFrame);
  void PresentPairedInBetweenPicture(uint32_t width, uint32_t height, uint64_t presentationSerial, double presentationElapsedSeconds, uint64_t spikeGuestFrame, const std::function<void()> &pairedGuiReplay = {});
  void Finish();
  // Leaving the game: no render command that has not started runs any more
  // (queued frames, interpolated or repeated samples are discarded), the
  // render worker is joined, then the plan worker stops. Idempotent; the
  // first thing Finish and the destructor do.
  void StopRendering() noexcept;
  // The setup's former lambdas.
  void UpdateScenePresentation();
  bool WidescreenMenuCornersActive();
  void RestoreSavestateTiming(const Sm3dlNativeGame::NativeA32SavestateRuntimeState &runtime);
  void RestoreSavestatePicaTextureCache(const Sm3dlNativeGame::NativeA32SavestateRuntimeState &runtime);
  void RestoreSavestatePicaColorTargets(const Sm3dlNativeGame::NativeA32SavestateRuntimeState &runtime);
  void RestoreSavestatePicaPresentationState(const Sm3dlNativeGame::NativeA32SavestateRuntimeState &runtime);
  void RestoreSavestatePicaVisualReplayState(const Sm3dlNativeGame::NativeA32SavestateRuntimeState &runtime);
  Fast::Renderer3ds::PicaFrameCompositionPolicy ResolveFrameCompositionPolicy(const Fast::Sm3dl::PresentationPacingPolicy& pacing);
  void PublishNativeSceneView();
  void RequireStoppedGuest();
  std::vector<Fast::Renderer3ds::PicaTextureCopyReference> CollectGuestCopyReferences();
  void PinGpuCopyResources(const Sm3dlNativeGame::Sm3dlPicaVisualFrameViewSample& sample);
  struct DrainSubmittedPicaWorkResult {
    bool HadWork = false;
    bool SignaledPicaCompletion = false;
  };
  bool DrainSubmittedPicaWork(std::string *errorOut,
                              DrainSubmittedPicaWorkResult *resultOut = nullptr);
  void DiscardInvalidatedRawCopyDeferredWrites();
  void ArmLazyRawCopyReadback(
      const Sm3dlNativeGame::Sm3dlPicaDisplayTransferSubmission &transfer);
  void DiscardLazyDisplayTransferDeferredWrites();
  void ArmLazyDisplayTransferReadback(
      const Sm3dlNativeGame::Sm3dlPicaDisplayTransferSubmission &transfer);
  bool FlushNativeDependencies();
  // Render thread: configures the paced interpolation once the backend and
  // the pacer rate are known (and again if the rate changes).
  void EnsureInterpolationPacing();
  // Render thread, before the pacing wait: closes the frame's cost (GPU
  // timestamps, render-thread time) and feeds the governor and perf.txt.
  void FinishRenderFrameCost();
  // Render thread, right after the swap: the presentation cadence
  // (sm3dl_native_cadence_governor.h) of the frame just presented.
  void ObservePresentCadence(uint8_t renderFrameKind, double pacerWaitMs = -1.0);
  // config/frame_spikes (or gpu_timing): one sample per presented frame
  // (render thread, after the swap); a frame that lost its vsync goes to
  // spikeRing (logs/spikes.txt). skipped: a renderer-skipped present (only
  // keeps the refresh counter's clock).
  void ObserveFrameSpike(uint8_t renderFrameKind, bool thirtyStep,
                         double pacerWaitMs, uint64_t guestFrame, bool skipped);
  // Game thread, perf window: formats the ring's records in one batch.
  void DrainFrameSpikes();
  void ExecuteVisualSample(const Sm3dlNativeGame::Sm3dlPicaVisualFrameViewSample &sample, Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind kind, bool present, const Fast::Sm3dl::NativeFrameTemporalSample& temporalSample, uint64_t renderTargetNamespace = kVisualInterpolationRenderTargetNamespace);
  // Deferred: a host continuation is pending, retry at a later frame boundary. Failed: reported once; the request is
  // dropped because every retry repeats the full GPU drain and readback.
  enum class SaveStateOutcome : uint8_t { Saved, Deferred, Failed };
  // A save state holds the game moment only; withSettings also stores the host settings beside it, or
  // storedSettings verbatim when given (a conversion keeps the settings block it loaded).
  SaveStateOutcome SaveState(const std::filesystem::path &path, bool withSettings = false,
                             const std::string *storedSettings = nullptr);
  SaveStateOutcome FailSave(std::string message);
  // applySettings applies the settings a state carries before the renderer restore, so the restored
  // content is rebuilt at their scale. lastSavestateMessage describes the outcome.
  bool LoadState(const std::filesystem::path &path, bool applySettings = false);
  void ApplyLoadedSavestateSettings(const Sm3dlNativeGame::NativeA32SavestateRuntimeState &runtime,
                                    bool applySettings);
  // F5/F8 and the F1 Save states tab: one request per frame boundary.
  void ServiceSavestateRequests();
  // Periodic zero-stutter rolling background auto-savestate tick.
  void ServiceAutoSavestate(double dtSeconds, bool hostGuiVisible,
                            bool preRefreshQuiescentPass = false);
  Sm3dlNativeGame::SavestateSettingsOwners SavestateSettingsOwners() const;

  // The former locals, in declaration order: construction (in Setup()), lifetime and destruction order are
  // those of the function.
  const Sm3dlNativeGameLaunch &launch;
  std::shared_ptr<Sm3dlNativeGame::NativeControlConfigRuntime> controlConfigRuntime{};
  std::string error;
  std::optional<Sm3dlNativeGame::NativeA32ProcessImageManifest> manifest{};
  std::optional<Sm3dlNativeGame::NativeScenarioCatalog> scenarioCatalog;
  std::optional<Sm3dlNativeGame::NativeScenarioBootstrap> scenarioBootstrap;
  // The game's right-eye draw list (ctr_right_eye_skip.h), once per game refresh.
  Sm3dlNativeGame::CtrRightEyeSkip rightEyeSkip;
  void UpdateRightEyeSkip(Sm3dlNativeGame::NativeA32Memory &memory, uint64_t frame);
  // 16:9 CPU frustum culling hook (ctr_widescreen_frustum.h).
  Sm3dlNativeGame::CtrWidescreenFrustum widescreenFrustum;
  Sm3dlNativeGame::CtrShadowMarginGate shadowMarginGate;
  bool lastFrustumInCourseCamera = false;
  void UpdateWidescreenFrustum(Sm3dlNativeGame::NativeA32Memory &memory);
  // Optional opt-in per-title cheats registered via TitleHooks::Cheats.
  void UpdateTitleCheats(Sm3dlNativeGame::NativeA32Memory &memory);
  // Smooth right-stick vertical camera pitch offset for courses (0.0 when untouched).
  float courseCameraPitch = 0.0F;
  Sm3dlNativeGame::Sm3dlNativePicaFrontend picaFrontend;
  Sm3dlNativeGame::Sm3dlNativePicaCompositionTracker picaCompositionTracker;
  Sm3dlNativeGame::Sm3dlPicaCompositionDomain picaCompositionDomain{};
  Sm3dlNativeGame::NativeA32CtrHostConfig hostConfig;
  std::shared_ptr<Sm3dlNativeGame::GameLanguageSettings> languageSettings{};
  std::filesystem::path saveDataDirectory{};
  std::filesystem::path quickStatePath{};
  std::shared_ptr<Sm3dlNativeGame::SavestateLibrary> savestateLibrary{};
  std::string lastSavestateMessage;
  Sm3dlNativeGame::NativeA32SavestateCompatibility savestateCompatibility{};
  std::optional<Sm3dlNativeGame::NativeA32CtrHostServices> hostServicesStorage;
  Sm3dlNativeGame::NativeFrameRateContract frameRateContract{};
  std::optional<Sm3dlNativeGame::NativeFrameRatePolicy> frameRatePolicyStorage;
  std::unique_ptr<Sm3dlNativeGame::FrameBoundaryProvider> frameBoundaryProvider;
  Sm3dlNativeGame::CtrTitleProfile titleProfile{};
  bool genericTitle = false;
  bool genericTitleWithoutHooks = false;
  Sm3dlNativeGame::NativeA32SceneViewProbe sceneViewProbe;
  bool publishedEmptySceneView = false;
  uint64_t lastPublishedSceneViewSettingsRevision = 0U;
  bool hasSubmittedSceneViewState = false;
  bool holdPreservedTopAfterSavestateLoad = false;
  bool lastSubmittedHasSnapshot = false;
  uint64_t lastSubmittedSnapshotSerial = 0U;
  std::optional<uint16_t> lastSubmittedSceneId;
  std::optional<Sm3dlNativeGame::SceneEnvironmentTime> lastSubmittedEnvironmentTime;
  std::optional<Sm3dlNativeGame::ScenePlayerPlacement> lastSubmittedPlayer;
  Sm3dlNativeGame::NativeA32PlayerTimingProbe playerTimingProbe;
  Sm3dlNativeGame::NativeTemporalEventLedger temporalEventLedger;
  NativeWidescreenProjectionState widescreenProjection;
  std::optional<ScopedA32BlockTraceWriter> blockTraceWriterStorage;
  // Per-function profile of the guest code (config/guest_profile); off by default.
  Sm3dlNativeGame::GuestBlockProfiler guestProfiler;
  bool guestProfilerInstalled = true;
  std::vector<uint32_t> blockEntryHooks{};
  std::span<const uint32_t> picaCompositionHooks{};
  bool enableCompiledFunctions{};
  bool wholeAotAvailable{};
  bool enableWholeAot{};
  bool enableMassAot{};
  bool enableTrueAot{};
  bool enableManualCompiledFunctions{};
  std::span<const uint32_t> trueAotEntries{};
  std::span<const uint32_t> compiledFunctionEntries{};
  std::vector<uint32_t> nativeCandidateEntries;
  std::vector<uint32_t> wholeAotObservableExitBlocks;
  std::optional<Sm3dlNativeGame::NativeA32Process> processStorage;
  std::span<const uint32_t> nativeBlockEntryPcs{};
  NativeCandidateDispatchState nativeCandidateDispatch{};
  std::vector<Sm3dlNativeGame::Sm3dlPicaPhysicalMemoryRegion> picaMemoryRegions{};
  std::optional<Sm3dlNativeGame::Sm3dlPicaPhysicalMemoryView> picaMemoryViewStorage;
  std::optional<Sm3dlNativeGame::CtrSingleScreenComposer> singleScreenComposerStorage;
  std::optional<Sm3dlNativeGame::CtrWidescreenFilter> widescreenFilterStorage;
  // Empty unless single-screen presentation is on.
  Sm3dlNativeGame::NativeA32SingleScreenTouchMapper singleScreenTouchMapper;
  Sm3dlNativeGame::CtrTouchShortcutState reserveItemShortcutState;
  Sm3dlNativeGame::CtrMapWorldShortcutState mapWorldShortcutState;
  Sm3dlNativeGame::CtrDockedTouchNav dockedTouchNav;
  Sm3dlNativeGame::RightStickDpadState rightStickDpadState;
  Sm3dlNativeGame::CrouchJumpBufferState crouchJumpBufferState;
  std::optional<Sm3dlNativeGame::Sm3dlNativePicaSubmissionQueue> submissionQueueStorage;
  // GX requests off the game thread (config/gx_worker, SM3DL_GX_WORKER;
  // sm3dl_native_pica_gx_worker.h). Declared after what it uses, so that it
  // stops first.
  std::optional<Sm3dlNativeGame::NativePicaGxWorker> gxWorkerStorage;
  // The spare time of a refresh for the guest's loader threads
  // (sm3dl_native_load_boost.h).
  Sm3dlNativeGame::NativeLoadBoost loadBoost;
  // config/cpu_boost_load: the system's fast-load mode while the game loads
  // (sm3dl_native_load_cpu_boost.h). Applied is what was last asked of the
  // system.
  Sm3dlNativeGame::NativeLoadCpuBoost loadCpuBoost;
  bool loadCpuBoostApplied = false;
  uint64_t loadCpuBoostSwitches = 0;
  Sm3dlNativeGame::HandheldClockController handheldClockController;
  uint32_t handheldClockLastDispatchedCfg = 0U;
  bool handheldClockLastDocked = false;
  void UpdateSwitchHandheldClocks(bool switchDockedNow) noexcept;
  const std::chrono::steady_clock::time_point *activeHostFrameGuestDeadlinePtr = nullptr;
  bool activeHostFrameGuestPairBudget = false;
  double refreshAuxGuestSeconds = 0.0;
  bool refreshAuxForegroundSpinYielded = false;
  // Half-step presents (sm3dl_native_half_step.h): two presented pictures per
  // game step while a step does not fit into two display periods.
  Sm3dlNativeGame::NativeHalfStepPresents halfStepPresents;
  // The refresh about to run may be paused (set by the pass, cleared
  // by RunGuestRefresh).
  bool halfStepArmed = false;
  // A refresh was paused in its first guest run: the next pass finishes it
  // before anything else.
  bool guestRefreshInterrupted = false;
  // The time the paused refresh has used so far.
  double interruptedRefreshSeconds = 0.0;
  uint64_t halfStepPauses = 0;
  // config/fps60_pair: a pass that ran a whole game step presents the step
  // picture and, one display period later, the in-between picture, both from
  // the render thread (PresentPairedInBetweenPicture).
  bool fps60PairPresents = false;
  Sm3dlNativeGame::NativePairCadenceController pairCadence;
  std::atomic<uint64_t> pairPresentedPictures{0};
  // Controller read to picture swap (sm3dl_native_input_latency.h).
  Sm3dlNativeGame::InputLatencyRecorder inputLatency;
  // Milliseconds the controller read waited (config/input_frame_delay) since
  // the last perf window.
  double inputFrameDelayTotalMs = 0.0;
  // Milliseconds the game thread waited at the frame-ending submit (a free
  // frame slot) since the last perf window: slack a late read could use.
  double frameSlotWaitTotalMs = 0.0;
  uint64_t pairPassCount = 0;
  bool copyWritesObservable{};
  std::optional<CopyWriteObserverLifetime> copyWriteObserverLifetime;
  Args hostArgs{};
  std::shared_ptr<Sm3dlNativeGame::SceneEnvironmentRuntime> sceneEnvironment{};
  std::vector<std::shared_ptr<Fast::Sm3dl::GraphicsSettingsPanelTab>> applicationSettingsTabs;
  Fast::Fast3dWindow *windowPointer = nullptr;
  Fast::GfxRenderingAPI *apiPointer = nullptr;
  Fast::Renderer3ds::PicaProgramPreparationBackend *programPreparation{};
  bool alwaysAvailablePrograms{};
  std::optional<Sm3dlNativeGame::NativePreparationScreen> preparationScreenStorage;
  bool preparationScreenHeldLastFrame = false;
  Fast::Sm3dl::TitleRenderBackend *titleRenderBackend{};
  std::shared_ptr<Ship::Gui> gui{};
  Sm3dlNativeGame::NativeA32InputTimeline inputTimeline{};
  Sm3dlNativeGame::GraphicsSettingsSchedule graphicsSettingsSchedule{};
  NativeFramePhaseTiming phaseTiming;
  Sm3dlNativeGame::NativeA32InputDiagnostics inputDiagnostics;
  NativeInputConsumerDiagnostics inputConsumerDiagnostics;
  NativeControlPollingState nativeControlPollingState;
  Sm3dlNativeGame::Sm3dlPicaVulkanShaderSourceCache shaderSourceCache;
  // Builds the PICA draw plans; with deferred planning (Switch default,
  // config/serial_pica turns it off) on a worker and the render thread
  // instead of the guest thread. Declared after the cache it uses and before
  // the render stream, whose commands resolve deferred plans.
  Sm3dlNativeGame::Sm3dlPicaDeferredPlanBuilder picaPlanBuilder{shaderSourceCache};
  std::optional<Sm3dlNativeGame::Sm3dlPicaSemanticTraceWriter> picaSemanticTraceStorage;
  std::optional<Sm3dlNativeGame::NativeA32DspHle> dspHleStorage;
  Ship::Context *context{};
  std::shared_ptr<Ship::Audio> audio{};
  std::shared_ptr<Ship::AudioPlayer> audioPlayer{};
  // DSP HLE (32728 Hz) to the host device rate when they differ (Switch:
  // 48000 Hz, so the console plays the game's own resampled PCM unchanged).
  std::optional<Sm3dlNativeGame::HostAudioResampler> hostAudioResampler;
  std::vector<int16_t> hostAudioResampled;
  double hostAudioQueueEstimate = -1.0;
  // Host audio off the game thread (stretch on a low queue, concealment of
  // late frames, resampling, device queue). Null: the inline path above.
  // Declared after audioPlayer so its worker stops before the player goes.
  std::unique_ptr<Sm3dlNativeGame::HostAudioStream> hostAudioStream;
  FastClockStamp phaseStart{};
  Sm3dlNativeGame::NativeA32ProcessRunResult processResult;
  uint32_t frameCount = 0;
  uint32_t runFrameCount = 0;
  // A one-frame capture path requested by a developer camera tour.
  std::filesystem::path pendingForcedScreenshot;
  uint64_t presentationFrameCount = 0;
  uint64_t refreshTickRemainder = 0;
  uint64_t nextVblankTick = 0;
  uint64_t lateVblankDeadlineCount = 0;
  uint64_t maximumVblankDeadlineOvershootTicks = 0;
  NativeA32SavestateStats savestateStats;
  Sm3dlNativeGame::AutoSavestateScheduler autoSavestateScheduler;
  Sm3dlNativeGame::CtrSaveDataSnapshotCache autoSaveDataSnapshotCache;
  int inFlightAutoSaveRingIndex = -1;
  bool autoSaveThumbArmed = false;
  int autoSaveThumbWaitFrames = 0;
  bool autoSaveThumbReady = false;
  int autoSaveQuiescentDeferFrames = 0;
  int autoSaveShadowPrepFrames = 0;
  std::vector<uint8_t> autoSaveThumbScratch;
  uint32_t autoSaveThumbWidth = 0U;
  uint32_t autoSaveThumbHeight = 0U;
  bool lastFrameSceneTransitionActive = false;
  bool lastFrameUpperFadeActive = false;
  std::atomic<bool> sceneTransitionActiveForRender{false};
  std::atomic<bool> upperFadeActiveForRender{false};
  bool lastFrameOpaqueBlackout = false;
  bool lastFrameOverlayModalOpen = false;
  uint32_t consecutiveZeroDrawRefreshes = 0U;
  std::optional<Sm3dlNativeGame::NativePresentationScheduler> presentationSchedulerStorage;
  Sm3dlNativeGame::NativeVisualSampleCadence visualSampleCadence;
  Sm3dlNativeGame::Sm3dlPicaPresentationScheduler picaPresentationScheduler;
  Sm3dlNativeGame::Sm3dlPicaVisualContinuityTracker visualContinuityTracker;
  Sm3dlNativeGame::Sm3dlPicaPreparedVisualTransition preparedVisualTransition;
  std::shared_ptr<Sm3dlNativeGame::Sm3dlPicaVisualFrame> latestVisualFrame;
  std::shared_ptr<Sm3dlNativeGame::Sm3dlPicaVisualFrame> previousVisualFrame;
  // Previous frame retired at step handoff and released after window.EndFrame()
  // so destroying ~140+ plans stays off rt_ms_step and the step swap deadline.
  std::shared_ptr<Sm3dlNativeGame::Sm3dlPicaVisualFrame> retiredVisualFrame;
  bool latestVisualTransitionContinuous = false;
  bool droppedInterpolationOnLatestStep = false;
  uint64_t visualContinuityEpoch = 1U;
  std::map<uint32_t, Sm3dlNativeGame::Sm3dlPicaDisplayTransferSubmission> displayTransfersByOutput;
  struct LazyDisplayTransferSlot {
    uint32_t OutputPhysicalAddress = 0U;
    size_t OutputBytes = 0U;
    Sm3dlNativeGame::Sm3dlPicaDisplayTransferSubmission LatestTransfer{};
    std::vector<std::pair<uint32_t, size_t>> GuestRanges;
    std::atomic<bool> Armed{false};
    bool Materializing = false;
  };
  std::vector<std::shared_ptr<LazyDisplayTransferSlot>> lazyDisplayTransferSlots;
  uint64_t lastSubmittedDrawId = 0;
  // Diagnostic: raw TextureCopy destinations watched for guest access while
  // extended diagnostics are on. Empty otherwise, so normal runs are untouched.
  std::vector<std::pair<uint32_t, uint32_t>> rawCopyWatchRanges;
  // Instrument control: SM3DL_WATCH_GUEST_RANGE=0xSTART:0xSIZE watches an
  // arbitrary guest range, so a run can show that typed accesses from the
  // precompiled title module really are counted instead of assumed.
  bool watchReportRequested = false;
  uint64_t lastSelectedTopTransferCompletionId = 0;
  std::optional<Sm3dlNativeGame::Sm3dlPicaDisplayTransferSubmission> lastSelectedTopTransfer;
  uint64_t lastDrainedFallbackTransferCompletionId = 0;
  NativeA32PicaSubmissionStats picaStats;
  NativeA32VisualStats visualStats;
  Sm3dlNativeGame::Sm3dlPicaVisualInterpolationTiming visualInterpolationTiming;
  // Output addresses of selected top-screen transfers (the display
  // framebuffers): an earlier snapshot into one ends a superseded guest frame.
  std::vector<uint32_t> topDisplayOutputs;
  std::vector<uint32_t> fallbackDisplayOutputs;
  // CPU-written top-screen framebuffer cache (used when the active GSP top
  // framebuffer has no matching PICA display transfer).
  std::vector<uint8_t> cpuTopRawScratch;
  uint64_t cpuTopLastFingerprint = 0;
  uint32_t cpuTopLastStride = 0;
  uint32_t cpuTopLastFormat = 0xFFFFFFFFU;
  bool cpuTopHasCachedTexture = false;
  uint32_t cpuTopTextureId = 0;
  Fast::ShaderProgram* cpuTopShader = nullptr;
  uint64_t vblankCount = 0;
  std::unique_ptr<Sm3dlNativeGame::GuestStateDumper> guestStateDumper;
  NativeA32DspMixStats dspStats;
  nlohmann::json displayTransferEvents = nlohmann::json::array();
  nlohmann::json drawEvents = nlohmann::json::array();
  nlohmann::json visualTransitionEvents = nlohmann::json::array();
  WindowDemoTimingState timing;
  Fast::Sm3dl::PresentationPacingPolicy presentationPacingPolicy{};
  // Set on the Switch from the launch (ResolveLaunchFrameRateMode): it
  // replaces the graphics settings' FrameRate when pacing is resolved.
  std::optional<Fast::Sm3dl::FrameRateMode> launchFrameRateMode;
  Fast::Sm3dl::FrameRateMode EffectiveFrameRateMode() const;
  Fast::Renderer3ds::PicaFrameCompositionPolicy frameCompositionPolicy{};
  std::optional<Sm3dlNativeGame::NativeRealtimeRefreshPacer> realtimePacerStorage;
  bool visualInterpolationEnabled{};
  Fast::Renderer3ds::PicaFrameCompositionPolicy guestCompositionPolicy{};
  bool guestInterpolationEnabled{};
  std::chrono::steady_clock::time_point lastPresentationTime{};
  // config/early_frame_slot (opt-in): the end-of-frame command hands the
  // frame slot back when the pacer starts waiting, so the next game frame
  // starts during the previous picture's pacer and swap instead of after it;
  // that frame's refresh clock is then the pacer deadline it waited for (not
  // the wake-up time), published here per presentation serial.
  bool earlyFrameSlot{};
  std::array<std::atomic<uint64_t>, 4> earlySlotDeadlineSerial{};
  std::array<std::atomic<int64_t>, 4> earlySlotDeadlineNs{};
  uint64_t earlySlotClockFrames = 0;
  void PublishPresentationDeadline(uint64_t serial,
                                   std::chrono::steady_clock::time_point deadline);
  std::optional<std::chrono::steady_clock::time_point>
  PublishedPresentationDeadline(uint64_t serial) const;
  // Adaptive async transition pre-preparation of the next interpolated step
  // frame (config/step_preprepare). Runs Resolve + Prepare + Sample(0.5) on a
  // Core-1 worker thread in parallel with Core-2's swap/pacer/StartFrame so
  // InputFrameDelay never deadlocks WakeCutoffMs. Declared before renderStream
  // so destruction stops the worker and drains the render thread cleanly.
  bool stepPrePrepareEnabled = false;
  std::mutex prePrepareMutex;
  std::condition_variable prePrepareCv;
  std::condition_variable prePrepareDoneCv;
  bool prePrepareClosed = false;
  bool asyncPrePrepareRunning = false;
  bool asyncPrePrepareSampling = false;
  bool sampleScratchInUse = false;
  std::atomic<bool> interpolationBypassForPrePrepare{false};
  std::atomic<uint32_t> asyncPrePrepareThreadHandle{0U};
  double lastStepPrePrepareWaitMs = 0.0;
  uint64_t historySyncEpoch = 0U;
  uint64_t lastSubmittedPrePrepareSeq = 0U;
  uint64_t pendingPrePrepareExpectedPrevSeq = 0U;
  std::shared_ptr<Sm3dlNativeGame::Sm3dlPicaVisualFrame> pendingPrePrepareFrame;
  std::shared_ptr<const Sm3dlNativeGame::Sm3dlPicaVisualFrame> asyncPrePrepareLatestFrame;
  Sm3dlNativeGame::Sm3dlPicaPreparedVisualTransition asyncPreparedTransition;
  Sm3dlNativeGame::Sm3dlPicaVisualInterpolationTiming asyncInterpolationTiming{};
  struct SampleScratchUseGuard {
    NativeA32WindowSession* Session = nullptr;
    bool Active = false;
    void Adopt() noexcept { Active = (Session != nullptr); }
    void AcquireForWrite(bool needed) noexcept {
      if (!needed || Active || Session == nullptr) return;
      {
        std::unique_lock lock(Session->prePrepareMutex);
        Session->prePrepareDoneCv.wait(lock, [&] {
          return !Session->asyncPrePrepareSampling || Session->prePrepareClosed;
        });
        Session->asyncCompletedStep.Sampled = false;
        Session->asyncCompletedStep.SampleReady = false;
        Session->sampleScratchInUse = true;
      }
      Active = true;
    }
    void Release() noexcept {
      if (!Active || Session == nullptr) return;
      {
        std::lock_guard lock(Session->prePrepareMutex);
        Session->sampleScratchInUse = false;
      }
      Session->prePrepareCv.notify_all();
      Active = false;
    }
    ~SampleScratchUseGuard() { Release(); }
  };
  Sm3dlNativeGame::VisualStepPrePreparePolicy prePreparePolicy;
  struct PrePreparedStepState {
    std::shared_ptr<Sm3dlNativeGame::Sm3dlPicaVisualFrame> Frame;
    const Sm3dlNativeGame::Sm3dlPicaVulkanDrawPlan* SampleDrawsBase = nullptr;
    uint64_t LatestSequence = 0U;
    int LeadMode = 0;
    bool TransitionPrepared = false;
    bool Sampled = false;
    bool SampleReady = false;
    float SampleAlpha = 0.0F;
  };
  PrePreparedStepState prePreparedStep;
  PrePreparedStepState asyncCompletedStep;
  std::thread asyncPrePrepareThread;
  void StartAsyncPrePrepareWorker();
  void AsyncPrePrepareWorkerLoop();
  void PublishAsyncLatestFrame(
      const std::shared_ptr<const Sm3dlNativeGame::Sm3dlPicaVisualFrame>& frame) noexcept;
  void PublishPendingPrePrepare(
      const std::shared_ptr<Sm3dlNativeGame::Sm3dlPicaVisualFrame>& frame,
      uint64_t expectedPrevSeq = 0U);
  bool ConsumeAsyncPrePreparedStep(
      const std::shared_ptr<Sm3dlNativeGame::Sm3dlPicaVisualFrame>& completedFrame,
      bool allowConsume,
      PrePreparedStepState& outStep) noexcept;
  void CancelPendingPrePrepare() noexcept;
  void ClearPrePreparedStep() noexcept;
  void TryPrePrepareNextStepDuringPacerWait(
      std::chrono::steady_clock::time_point deadline);
  NativeAudioOutputDiagnostics audioOutputDiagnostics;
  Sm3dlNativeGame::NativePcmContinuityDiagnostics pcmContinuityDiagnostics;
  std::vector<int16_t> pcmDumpSamples;
  FramebufferScreenshotState screenshotState;
  uint64_t lastPublishedSceneViewSerial = 0;
  uint64_t publishedSceneViewCount = 0;
  // Renderer work of the loop, in program order. Inline: runs at submission.
  // Declared after every object its commands touch, so destruction drains it
  // first.
  Sm3dlNativeGame::NativeRenderCommandStream renderStream;
  std::optional<PhysicalMemoryAccessLifetime> physicalMemoryAccessLifetime;
  std::optional<Fast::Sm3dl::NativeFrameTemporalSample> capturedTemporalSample;
  std::vector<Fast::Renderer3ds::PicaTextureCopyReference> pinnedCopyReferences;
  // Renderer-side state written only by render commands (or at a drain).
  // Inline mode points the timings at the loop's own phase timing.
  NativeFramePhaseTiming workerPhaseTiming;
  NativeFramePhaseTiming* rendererTiming{};
  std::string renderError;
  // A renderer frame that acquired no image skips its drawing commands. In
  // worker mode the guest learns it at its next frame begin and synchronizes.
  bool rendererFrameSkipped = false;
  std::atomic<bool> rendererFrameWasInactive{false};
  // Copy references still owned by the guest side (submission queue and the
  // accumulator), snapshotted where the serial loop read them.
  std::vector<Fast::Renderer3ds::PicaTextureCopyReference> guestCopyReferences;
  Sm3dlNativeGame::Sm3dlPicaVisualFrameViewSample dependencySampleScratch;
  // In-between pictures (Sample() interpolating): its views keep their engaged
  // uniform storage from one in-between picture to the next.
  Sm3dlNativeGame::Sm3dlPicaVisualFrameViewSample visualFrameSampleScratch;
  // Whole frames (ViewSm3dlPicaVisualFrame, or Sample() showing a step whole):
  // viewing resets every view's uniform overrides, which in the scratch above
  // made each in-between picture after a step picture start cold.
  Sm3dlNativeGame::Sm3dlPicaVisualFrameViewSample visualFrameStepViewScratch;
  // Paced interpolation and frame costs (render thread; see
  // sm3dl_native_interpolation_pacing.h). Options read at setup.
  struct InterpolationPacingOptions {
    bool KeepGameSpeed = true;
    std::string ReducedScaleText;
    // config/interp_margin_ms (ms off the pair budget; empty: the default).
    std::string MarginText;
    bool ReducedAlways = false;
    // config/native_replay=1: replay the native namespace although the
    // backend never observes it (A/B).
    bool ForceNativeReplay = false;
    // config/fps60_mode (sm3dl_native_cadence_governor.h): adaptive
    // (default), strict60 or legacy, then options.
    Sm3dlNativeGame::Fps60ModeConfig Fps60Mode{};
    // config/dynamic_resolution (sm3dl_native_dynamic_resolution.h): the
    // file turns it on (off by default); its text, if any, is the lowest
    // scale ("2.25").
    bool DynamicResolution = false;
    std::string DynamicResolutionText;
  } interpolationPacingOptions;
  Sm3dlNativeGame::InterpolationPacingGovernor interpolationPacing;
  // Dynamic resolution of the top-screen scene (render thread).
  Sm3dlNativeGame::DynamicResolutionController dynamicResolution;
  bool dynamicResolutionActive = false;
  bool dynamicResolutionOptionEnabled = false;
  std::string dynamicResolutionOptionText;
  double dynamicResolutionBudgetMs = 0.0;
  // Render-thread busy time per frame (no acquire wait), averaged: a
  // governor that sheds with this above the GPU is CPU-bound and fewer
  // pixels do not help (dynamic resolution ignores that shedding).
  double drsRenderBusyAverageMs = 0.0;
  uint64_t lastFastLoadReleaseCount = 0U;
  uint32_t fastLoadDrsGraceFrames = 0U;
  std::atomic<uint64_t> autoSaveCaptureGeneration{0U};
  // The last auto-savestate capture's cost on the game thread, stored before
  // autoSaveCaptureGeneration is bumped; the render thread writes it to
  // logs/hitches.txt as an "autosave" marker (autosave_capture_ms, dirty_kb).
  std::atomic<uint64_t> autoSaveLastCaptureNs{0U};
  std::atomic<uint64_t> autoSaveLastDirtyBytes{0U};
  std::atomic<uint64_t> autoSaveLastPresyncSkippedPages{0U};
  std::atomic<bool> autoSaveLastIncremental{false};
  bool autoSaveMarkerPending = false;
  uint64_t lastAutoSaveCaptureGeneration = 0U;
  uint32_t autoSaveDrsGraceFrames = 0U;
  bool lastDrsPausedState = false;
  uint32_t pauseResumeDrsGraceFrames = 0U;
  std::atomic<uint64_t> savestateLoadGeneration{0U};
  uint64_t lastSavestateLoadGeneration = 0U;
  std::atomic<uint64_t> drsStageChangeGeneration{0U};
  uint64_t lastDrsStageChangeGeneration = 0U;
  uint32_t drsWarmupGraceFrames = Sm3dlNativeGame::kDrsWarmupGraceFrames;
  uint32_t drsUploadGraceFrames = 0U;
  uint32_t drsConsecutiveUploadSuppressFrames = 0U;
  uint32_t drsShaderCompileGraceFrames = 0U;
  uint32_t drsConsecutiveShaderCompileSuppressFrames = 0U;
  uint32_t screenshotDrsGraceFrames = 0U;
  bool drsUploadStatsInitialized = false;
  uint64_t drsPrevTexturesCreated = 0U;
  uint64_t drsPrevProgramsLive = 0U;
  uint64_t drsPrevTextureCreateNs = 0U;
  uint64_t drsPrevProgramLoadNs = 0U;
  std::string lastDrsStageName;
  std::string lastDrsNonEmptyStageName;
  Sm3dlNativeGame::DynamicResolutionPrepassExemptTracker drsPrepassExemptTracker;
  Sm3dlNativeGame::DynamicResolutionPairingTracker drsPairingTracker;
  Sm3dlNativeGame::DynamicResolutionEmptyStage3dTracker drsEmptyStage3dTracker;
  Sm3dlNativeGame::DrsPairPressureTracker drsPairPressure;
  // Presentation cadence (render thread): counters and the locked 30.
  Sm3dlNativeGame::NativeCadenceGovernor cadenceGovernor;
  bool cadenceGovernorConfigured = false;
  // Render thread -> game thread: the cadence is locked at 30 (the game
  // thread then runs both refreshes of a step in one host frame).
  std::atomic<bool> cadenceLockedThirty{false};
  // Game thread: the previous host frame, for the governor's game-thread
  // cost (busy = duration minus the waits for the renderer).
  struct HostFrameCost {
    bool Valid = false;
    std::chrono::steady_clock::time_point Start{};
    double GuestSeconds = 0.0;
    uint64_t WaitNanoseconds = 0U;
    uint32_t Refreshes = 0U;
  } previousHostFrameCost;
  // Game thread: the host frame being built completed a guest frame.
  bool hostFrameCompletedStep = false;
  // Scratch of SampleSuitsReducedReplay (render thread only).
  Sm3dlNativeGame::ReducedReplayScratch reducedReplayScratch;
  bool interpolationPacingConfigured = false;
  uint32_t interpolationPacingRateHz = 0U;
  bool interpolationPacingVisualInterpolation = false;
  bool skipNativeReplay = false;
  uint64_t lastDependencyFlushNamespace = 0U;
  // Work taken off the game thread (config/offload_*; sm3dl_native_offload.h).
  Sm3dlNativeGame::NativeOffloadOptions offload;
  // logs/perf.txt through a service thread (config/offload_perf).
  std::optional<Sm3dlNativeGame::AsyncLineWriter> perfWriter;
  // logs/hitches.txt (render thread): one line per late presentation.
  std::optional<Sm3dlNativeGame::AsyncLineWriter> hitchWriter;
  Sm3dlNativeGame::HitchRecorder hitchRecorder;
  uint64_t hitchPresents = 0U;
  double hitchGameBusyMs = 0.0;
  std::atomic<double> latestGamePairP90Ms{0.0};
  Sm3dlNativeGame::ThinFrameWatch thinFrameWatch;
  // Refreshes given to the guest and sound frames delivered, for the hitch
  // log (HitchSample::Refreshes / SoundFrames).
  std::atomic<uint64_t> hitchRefreshes{0U};
  std::atomic<uint64_t> hitchSoundFrames{0U};
  double hitchGuestMs = 0.0;
  double hitchInputDelayMs = -1.0;
  double hitchDelayCapMs = 0.0;
  double hitchPassBusyHighWaterMs = 0.0;
  Sm3dlNativeGame::NativeA32GuestSpikeProfile hitchGuestSpike;
  std::array<std::atomic<uint64_t>, static_cast<size_t>(Sm3dlNativeGame::HitchCause::Count)>
      hitchCounts{};
  std::array<std::atomic<uint64_t>, 4U> hitchMicroBuckets{};
  std::atomic<uint64_t> hitchGpuLateEvents{0U};
  bool hitchPendingTailLate = false;
  double hitchPendingTailLateGpuMs = 0.0;
  std::atomic<uint64_t> hitchPrevGxWorkNs{0U};
  std::atomic<uint64_t> hitchPrevCaptureNs{0U};
  std::atomic<double> hitchLastUiOverlayMs{0.0};
  std::atomic<bool> titleOverlayActiveForMarkers{false};
  Sm3dlNativeGame::HudTuneWatcher hudTuneWatcher{};
  // Frame spikes (sm3dl_frame_spike_log.h): config/frame_spikes or
  // config/gpu_timing. Render-thread scratch below is written by
  // FinishRenderFrameCost and the scene lambda, read at the present.
  bool frameSpikesEnabled = false;
  std::optional<Sm3dlNativeGame::AsyncLineWriter> spikeWriter;
  Sm3dlNativeGame::FrameSpikeRing<256> spikeRing;
  Sm3dlNativeGame::FrameSpikeTotals spikeTotals;
  Sm3dlNativeGame::SpikeRefreshCounter spikeRefreshCounter;
  std::atomic<uint64_t> spikeHoldPresents{0U}; // presents without a new sample
  uint64_t spikePresents = 0U;
  double spikeRenderBusyMs = 0.0;
  double spikeRenderWaitMs = 0.0;
  double spikeGpuMs = 0.0;
  uint8_t spikeGpuKind = 0U;
  double handheldClockSampleGpuMs = 0.0;
  uint8_t handheldClockSampleKind = 0U;
  bool handheldClockSampleValid = false;
  bool handheldClockSampleDropped = false;
  bool handheldClockSampleDroppedOnly = false;
  bool spikeHasPrevious = false;
  uint64_t spikePrevTextures = 0U, spikePrevPrograms = 0U, spikePrevEvicted = 0U,
           spikePrevOom = 0U, spikePrevShaders = 0U, spikePrevDrsChanges = 0U;
  std::optional<uint32_t> spikeLastScene;
  // The newest present, waiting for its host frame's game-thread cost.
  std::optional<Sm3dlNativeGame::FrameSpikeSample> spikePending;
  double spikePendingPeriodMs = 1000.0 / 60.0;
  uint64_t spikeSceneChangePresent = ~uint64_t{0};
  // Real vsync of the display (config/pacer_vsync, config/frame_spikes).
  Sm3dlNativeGame::SwitchVsyncClock vsyncClock;
  bool pacerVsyncConfigured = false;
  double pacerVsyncOffsetMs = 1.0;
  // Game-thread cost of the previous perf.txt window line (format + write
  // or enqueue), ms, and of the PICA capture inside the guest's GX
  // commands (SubmitDrawPacket), cumulative.
  double perfLineGameMs = 0.0;
  // Switch startup-cached heap-check flags and one-shot post-prep receipt flag
  // (read at setup so frame 150 does not open SD files on the game thread).
  bool switchHeapStatsEnabled = false;
  uint32_t switchHeapCheckWindows = 0U;
  bool switchRuntimeReceiptPostPrepWritten = false;
  // Total synchronous RomFS read calls recorded at preparation_done so
  // perf.txt can expose any live-gameplay main-thread SD I/O regression.
  std::atomic<uint64_t> syncFsReadsAtPrepDone{0U};
  std::atomic<bool> syncFsPrepDoneCaptured{false};
  // Tracks scene/room transitions (black fades, RomFS load bursts, stage/mode
  // switches) to drain newly loaded 4K pack textures and shader compiles behind
  // transitions instead of flashing low-res assets or missing models.
  Fast::Deko3d::SceneTransitionSyncTracker sceneTransitionSyncTracker{};
  Fast::Deko3d::TransitionCurtainDrainState transitionCurtainDrain{};
  Fast::Deko3d::CurtainHdReadinessTracker curtainHdReadiness{};
  float lastFrameTransitionCurtainAlpha = 0.0F;
  uint32_t lastFrameTransitionCurtainRgb = 0U;
  uint64_t sceneTransitionPrevFsBytes = 0U;
  uint64_t sceneTransitionPrevFsCalls = 0U;
  std::string sceneTransitionPrevStage;
  std::string sceneTransitionPrevMode;
  // DSP HLE frames of one refresh: storage reused across refreshes.
  std::vector<int16_t> refreshAudioSamples;
  // config/audio_deferred (Switch, absent = on, "0" = off): DSP frames of
  // the host frame's refreshes are delivered after its presentation.
  bool deferDspAudio = false;
  uint32_t deferredDspAudioFrames = 0U;
  uint64_t dspAudioInRenderWait = 0U;
  // Kind of the frame the render thread is drawing (RenderFrameKind) and
  // its render-thread milliseconds so far.
  uint8_t renderFrameKind = 0U;
  double renderFrameCpuMs = 0.0;
  double lastSwapMs = 0.0;
  // The transfer and namespace of the last presented visual sample: a
  // dropped in-between frame presents it again.
  std::optional<std::pair<Sm3dlNativeGame::Sm3dlPicaDisplayTransferSubmission,
                          uint64_t>>
      lastPresentedVisual;
  // Render-thread record of the step picture's lower-screen PiP/minimap/modal
  // overlay presentations, replayed on paired 60 FPS in-between frames before
  // deferred ImGui chrome so lower overlays never flicker away on odd frames.
  struct LastStepBottomPresent {
    Sm3dlNativeGame::Sm3dlPicaDisplayTransferSubmission Selection{};
    uint64_t Namespace = 0U;
    Sm3dl::Renderer::PicaPresentationMode Mode =
        Sm3dl::Renderer::PicaPresentationMode::CenteredOverlay;
  };
  std::vector<LastStepBottomPresent> lastStepBottomPresents;
  std::atomic<bool> settingsMenuOpenForRender{false};
  // Cumulative counters for logs/perf.txt (written by the render thread,
  // read by the guest thread under the mutex).
  struct VisualUnmatchedTotals {
    uint64_t Transitions = 0;
    uint64_t WithUnmatched = 0;     // transitions with any unmatched draw
    uint64_t UnmatchedPrevious = 0;
    uint64_t UnmatchedCurrent = 0;
    uint64_t CarriedCurrent = 0;
    uint64_t InsertedPrevious = 0;
    uint64_t WithoutCamera = 0;
    uint64_t RowsProjectionRejected = 0;
    uint64_t SkippedSkinned = 0;
    uint64_t SkippedBlink = 0;
    uint64_t SkippedStencilTest = 0;
    uint64_t SkippedNoLayout = 0;
    uint64_t SkippedNonWorld = 0;
    uint64_t CameraMeasured = 0;
    uint64_t Discontinuities = 0;
  };
  VisualUnmatchedTotals visualUnmatchedTotals;
  struct InterpolationPerfCounters {
    std::array<uint64_t, 5> Frames{};
    std::array<uint64_t, 5> GpuFrames{};
    std::array<double, 5> GpuMs{};
    std::array<double, 5> CpuMs{};
    std::array<double, 5> WaitMs{}; // of CpuMs, blocked at the window acquire
    uint64_t NativeReplaysSkipped = 0;
    uint64_t ReducedRefused = 0;
    uint64_t RepeatFallbacks = 0;
    uint64_t Probes = 0;
    uint64_t LevelChanges = 0;
    uint8_t Level = 0;
    bool GpuTimer = false;
    double GpuFactor = 1.0;
    double StepCostMs = 0.0;
    double FullEstimateMs = 0.0;
    double ReducedEstimateMs = 0.0;
    double BudgetMs = 0.0;
    double DecisionBudgetMs = 0.0; // BudgetMs minus config/interp_margin_ms
    float ReducedScale = 0.0F;
    // Render-thread visual-frame preparation (matching + analysis) and
    // sampling, cumulative (copy of visualInterpolationTiming).
    Sm3dlNativeGame::Sm3dlPicaVisualInterpolationTiming VisualTiming{};
    // Draws without a partner between two guest frames (copy of
    // visualUnmatchedTotals): what config/interp_exact_step and
    // config/interp_carry_unmatched act on.
    VisualUnmatchedTotals Unmatched{};
    // Presentation cadence (cadenceGovernor): counters, the lock, the hold
    // and the game-thread step pair p90; guest frames never shown.
    Sm3dlNativeGame::CadenceStats Cadence{};
    bool CadenceThirty = false;
    double CadenceHoldSeconds = 0.0;
    double GamePairP90Ms = 0.0;
    uint64_t SupersededFrames = 0;
    Sm3dlNativeGame::VisualStepPrePrepareStats PrePrepare{};
    // Dynamic resolution (config/dynamic_resolution): on, current and lowest
    // scale, the controller's pair average and its changes.
    bool DrsActive = false;
    float DrsScale = 0.0F;
    float DrsMinScale = 0.0F;
    double DrsPairMs = 0.0;
    double DrsBudgetMs = 0.0;
    Sm3dlNativeGame::DynamicResolutionStats Drs{};
  };
  std::mutex interpolationPerfMutex;
  InterpolationPerfCounters interpolationPerf;
  std::optional<RenderStreamStop> renderStreamStop;
  bool renderingStopped = false;
  // The run closed itself (frame limit, structural scenario, dev lab quit):
  // the frames it already submitted still complete (screenshots, captures)
  // before rendering stops. Any other exit (Quit, HOME > Close, the window)
  // discards them.
  std::atomic<bool> scriptedExit{false};
  std::vector<Sm3dlNativeGame::Sm3dlPicaDrawSubmission> drainedDraws;
  std::vector<Sm3dlNativeGame::Sm3dlPicaCompletionSubmission> drainedCompletions;
  std::vector<Sm3dlNativeGame::Sm3dlPicaDisplayTransferSubmission>
      drainedDisplayTransfers;
  std::vector<Sm3dlNativeGame::Sm3dlPicaMemoryFillSubmission>
      drainedMemoryFills;
  bool drainingSubmittedPicaWork = false;
  bool activeGuestRefreshDrainTracking = false;
  size_t activeRefreshDrainPasses = 0;
  bool activeRefreshHadNativeDraws = false;
  bool previousRefreshHadHeavyDraws = false;
  size_t activeRefreshTraceDraws = 0;
  size_t activeRefreshTraceTransfers = 0;
  size_t activeRefreshTraceFills = 0;
  const void *hudTagSourcePtr = nullptr;
  uint64_t hudTagSourceEpoch = 0U;
  uint64_t hudTagConsumedOrdinal = 0U;
  std::deque<Sm3dlNativeGame::CtrHudViewportTag> pendingHudTags;
  bool quickSaveKeyWasDown = false;
  bool quickLoadKeyWasDown = false;
  // F7 / Minus hides/shows a generic title's lower-screen overlay or PiP.
  bool bottomScreenPictureInPictureVisible = true;
  bool bottomScreenPictureInPictureKeyWasDown = false;
  bool bottomScreenOverlayBackWasDown = false;
  bool bottomScreenOverlayZlWasDown = false;
  bool bottomScreenOverlayZrWasDown = false;
  bool bottomScreenOverlayBWasDown = false;
  bool bottomScreenOverlayStartWasDown = false;
  bool bottomScreenAutoHiddenAfterBoot = false;
  bool bottomScreenBootMenuOpened = false;
  uint32_t bottomScreenBootMenuReadyFrames = 0U;
  bool bottomScreenManualToggled = false;
  int bottomScreenStyleLast = -1;
  Sm3dlNativeGame::CtrCenteredOverlayTabController bottomScreenOverlayTabs{};
  bool bottomScreenOverlayInputActive = false;
  bool bottomScreenOverlayModalOpen = false;
  // The title's native overlay (starboard_title_overlay.h): what its
  // HandleInput answered on the latest host frame.
  bool titleOverlayHoldsGuest = false;
  bool titleOverlayNativeWorldPause = false;
  uint32_t titleOverlaySwallowHidMask = 0U;
  uint32_t titleOverlayPrevHeld = 0U;
  uint32_t titleOverlayPrevGuestHeld = 0U;
  uint32_t titleOverlayPrevDpadHeld = 0U;
  // The overlay's last result, for the input frame the guest gets.
  StarboardCtr::TitleOverlayInputResult titleOverlayLastResult{};
  StarboardCtr::TitleOverlayRepeat titleOverlayRepeat{};
  StarboardCtr::TitleOverlaySwallowLatch titleOverlaySwallowLatch{};
  // Shared cutscene skip controller and latest frame state (starboard_cutscene_skip.h).
  StarboardCtr::CutsceneSkipController cutsceneSkipController{};
  StarboardCtr::CutsceneSkipFrameState cutsceneSkipState{};
  bool cutsceneSkipPrevPointerDown = false;
  bool bottomScreenOverlayConsumeB = false;
  bool bottomScreenOverlaySyntheticTouch = false;
  uint16_t bottomScreenOverlaySyntheticTouchX = 0U;
  uint16_t bottomScreenOverlaySyntheticTouchY = 0U;
  bool bottomScreenCursorActive = false;
  float bottomScreenCursorX = 160.0F;
  float bottomScreenCursorY = 120.0F;
  float centeredOverlayOpenProgress = 0.0F;
  bool centeredOverlayWasAutoModal = false;
  Sm3dlNativeGame::SettingsMenuRuntime::BottomScreenModalChromeSpec lastAutoModalChromeSpec{};
  bool guiFrameActiveThisFrame = false;
  bool autoModalSnapshotLatched = false;
  uint8_t autoModalSnapshotWaitFrames = 0U;
  bool automatedStateSaved = false;
  bool automatedStateSaveFailed = false;
  // The settings block of the --load-state file, for --convert-state.
  std::optional<std::string> initialStateHostSettings;
  std::optional<uint32_t> automatedStateSavedAtRunFrame;
  std::optional<uint32_t> automatedStateSavedAtGuestFrame;
  NativeA32BenchmarkWindow benchmark;
  const char* pacingTrace{};
  bool measurePacing{};
  std::unique_ptr<Fast::Renderer::FrameTimeDistribution> benchmarkFrameTimes{};
  // Measurement starts after the initial preparation and the warm-up frames.
  bool benchmarkMeasurementStarted = false;
  std::chrono::steady_clock::time_point lastCompletedFrameTime{};
  const char* cpuProbeEnvironment{};
  bool cpuProbeRequested{};
  CpuProbe::Totals benchmarkCpuPhases{};
  uint32_t guestFrameBeginWidth = 0;
  uint32_t guestFrameBeginHeight = 0;
  uint64_t guestFrameBeginSettings = 0;
  bool guestFrameBeginNativePresentation = false;
  const char* parallelPresentationEnvironment{};
  bool parallelPresentation{};
  Fast::Fast3dGui *fast3dGui{};
  std::optional<GuiRendererRoutingReset> guiRendererRoutingReset;
};

} // namespace Sm3dlA32Window
