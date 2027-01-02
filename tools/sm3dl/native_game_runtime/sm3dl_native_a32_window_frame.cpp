// Native A32 window session: one frame of the loop and the renderer-side work it schedules.
// First: on the Switch it brings in glad, which must precede any GL header.
#include "ctr_right_eye_skip.h"
#include "sm3dl_native_a32_window_frame_shared.h"
#include "sm3dl_native_gpu_frame_timer.h"
#include "sm3dl_native_a32_ctr_host.h"
#include "sm3dl_native_a32_ctr_save_safety.h"
#include "sm3dl_native_a32_window_session.h"
#include "fast/renderer3ds/slow_step_trace.h"
#include "fast/sm3dl/graphics_settings_persistence.h"
#include "ship/controller/controldevice/controller/mapping/keyboard/KeyboardScancodes.h"
#include "sm3dl_native_deferred_read_stats.h"
#include "sm3dl_native_pica_cpu_framebuffer.h"
#include "sm3dl_native_pica_framebuffer_transfer.h"
#include "fast/renderer/compatibility_combiner.h"
#include "sm3dl_native_input_frame_delay.h"
#include "sm3dl_native_guest_wait_policy.h"
#include "sm3dl_native_gui_frame_policy.h"
#include "sm3dl_native_hid_edge_capture.h"
#include "sm3dl_whole_aot_gcov.h"
#include <deque>
#include <fstream>
#include <locale>
#include <sstream>
#include <string_view>
#include "fast/renderer3ds/pica_surface_debug.h"
#include "sm3dl_native_room_shadow_shell.h"
#include "sm3dl_switch_threads.h"
#include "sm3dl_switch_loading_screen.h"
#if defined(__SWITCH__)
#include "sm3dl_switch_shader_precompile.h"
#endif
#include "sm3dl_switch_clocks.h"
#include "sm3dl_switch_cpu_boost.h"
#include "sm3dl_hang_watchdog.h"
#include "sm3dl_heap_bin_check.h"
#include "sm3dl_switch_guard_alloc.h"
#include "sm3dl_fps_counter.h"
#include "sm3dl_native_settings_menu_runtime.h"
#include "starboard_coop_input.h"
#include "starboard_hd_rumble.h"
#include "starboard_hitch_counters.h"
#include "starboard_mii_bridge.h"
#include "starboard_title_hooks.h"
#include "fast/backends/pica_ab_cycle.h"
#if defined(__SWITCH__)
#include "fast/sm3dl/debug_menu.h"
#endif
#include "fast/sm3dl/pica_texture_predecode.h"
#include <imgui.h>
#include "fast/backends/gl_frame_profiler.h"
#include "fast/backends/gl_pica_dynamic_scale.h"
#include "fast/backends/gfx_deko3d.h"
#include "fast/backends/gfx_deko3d_pica_plan.h"
#include "sm3dl/renderer/azahar_texture_pack.h"
#include "sm3dl/renderer/ui_presentation_layout.h"
#if defined(__SWITCH__)
namespace Fast {
// gfx_opengl.h (its GL headers stay out).
using WindowAcquireHook = void (*)(bool after);
void SetWindowAcquireHook(WindowAcquireHook hook);
} // namespace Fast
#endif
#if defined(__SWITCH__)
#include <malloc.h>
#include <switch.h>
#endif

extern "C" {
// Provided only by a Mesa built with the Horizon shader cache (mesa_switch.h).
unsigned mesa_switch_get_stats(uint64_t* out, unsigned count) __attribute__((weak));
const char* mesa_switch_shader_cache_status(void) __attribute__((weak));
#if defined(__SWITCH__)
// newlib's running totals (mallocr.c: arena = memory taken with sbrk), kept
// up to date by malloc itself: reading them takes no lock, unlike mallinfo(),
// which holds the malloc lock shared with Mesa while it walks every free list.
extern struct mallinfo __malloc_current_mallinfo __attribute__((weak));
extern size_t __malloc_max_sbrked_mem __attribute__((weak));
#endif
}

namespace Sm3dlA32Window {

extern std::atomic<bool> gLatestFilteredGpuTailLate;
extern std::atomic<bool> gLatestRawTailMissedSwap;
bool IsSameSeamlessWorldTileTransition(std::string_view prev,
                                       std::string_view next) noexcept;
bool IsAutoSavePreMaterializePending(
    const NativeA32WindowSession *session) noexcept;

#if defined(__SWITCH__)
bool SwitchConfigFilePresent(std::string_view name);
#endif
bool RefreshLivePadButtonsForHid(
    NativeControlPollingState &pollingState,
    uint32_t *latestResolvedButtonsOut) noexcept;
bool RefreshLivePadInputForPairStep(
    NativeControlPollingState &pollingState,
    const Sm3dlNativeGame::NativeAimProfileTransform &aimTransform,
    bool allowCStick,
    Sm3dlNativeGame::NativeA32InputFrame &physicalInputFrame) noexcept;

namespace {

// Lock-free SPSC queue carrying closed-loop Stage 2 render/GPU headroom samples
// from the render thread back to the game thread's InputFrameDelay controller.
class RenderHeadroomQueue {
public:
  struct Entry {
    Sm3dlNativeGame::InputFrameDelay::CadenceBucket Bucket =
        Sm3dlNativeGame::InputFrameDelay::CadenceBucket::SingleStep;
    Sm3dlNativeGame::InputFrameDelay::RenderHeadroomSample Sample{};
  };

  void Push(Sm3dlNativeGame::InputFrameDelay::CadenceBucket bucket,
            const Sm3dlNativeGame::InputFrameDelay::RenderHeadroomSample &sample) noexcept {
    const uint32_t write = mWrite.load(std::memory_order_relaxed);
    const uint32_t next = (write + 1U) & kMask;
    if (next == mRead.load(std::memory_order_acquire)) {
      return;
    }
    mEntries[write] = {bucket, sample};
    mWrite.store(next, std::memory_order_release);
  }

  struct DrainSummary {
    bool DrainedAny = false;
    bool AnyUrgentSleepAbort = false;
  };

  [[nodiscard]] bool HasPending() const noexcept {
    return mRead.load(std::memory_order_relaxed) !=
           mWrite.load(std::memory_order_acquire);
  }

  DrainSummary Drain(Sm3dlNativeGame::InputFrameDelay &delay) noexcept {
    uint32_t read = mRead.load(std::memory_order_relaxed);
    const uint32_t write = mWrite.load(std::memory_order_acquire);
    DrainSummary summary{};
    summary.DrainedAny = (read != write);
    while (read != write) {
      const auto &entry = mEntries[read];
      if (Sm3dlNativeGame::InputFrameDelay::ShouldAbortSleepForSample(
              entry.Sample)) {
        summary.AnyUrgentSleepAbort = true;
      }
      delay.ObserveRenderHeadroom(entry.Bucket, entry.Sample);
      read = (read + 1U) & kMask;
    }
    mRead.store(read, std::memory_order_release);
    return summary;
  }

  void Clear() noexcept {
    mRead.store(mWrite.load(std::memory_order_acquire), std::memory_order_release);
  }

private:
  static constexpr uint32_t kCapacity = 32U;
  static constexpr uint32_t kMask = kCapacity - 1U;
  std::array<Entry, kCapacity> mEntries{};
  std::atomic<uint32_t> mWrite{0U};
  std::atomic<uint32_t> mRead{0U};
};

RenderHeadroomQueue gRenderHeadroomQueue;
std::atomic<uint64_t> gLastRenderFinishedToken{0U};
std::atomic<int64_t> gLastRenderFinishedNs{0};


thread_local uint64_t gPrevRenderWorkerIdleNs = 0U;
thread_local bool gHasPrevRenderWorkerIdle = false;
struct FrameDelaySessionState {
  bool SingleStepParityNext = false;
  uint32_t SingleStepConsecutiveNonStep = 0U;
  uint32_t SingleStepConsecutiveStep = 0U;
  bool LastPassCrossBoundaryActive = false;
  double PrevPassRenderIdleMs = 0.0;
  double PrevHostFrameInputDelayMs = 0.0;
  double PrevHostFrameDelayCapMs = 0.0;
  double PrevHostFramePassBusyHighWaterMs = 0.0;
  Sm3dlNativeGame::InputFrameDelay::CadenceBucket LastSubmittedBucket =
      Sm3dlNativeGame::InputFrameDelay::CadenceBucket::Native30;
  bool LastSubmittedDelayEligible = false;
  uint64_t SubmittedPassToken = 0U;
  bool LastSubmittedEndSerialValid = false;
  uint64_t LastSubmittedEndSerial = 0U;
  bool LastSubmittedWasPair = false;
  bool PrevSubmittedEndSerialValid = false;
  uint64_t PrevSubmittedEndSerial = 0U;
  bool PrevSubmittedWasPair = false;

  void ResetDiscontinuity() noexcept {
    SingleStepParityNext = false;
    SingleStepConsecutiveNonStep = 0U;
    SingleStepConsecutiveStep = 0U;
    LastPassCrossBoundaryActive = false;
    PrevPassRenderIdleMs = 0.0;
    PrevHostFrameInputDelayMs = 0.0;
    PrevHostFrameDelayCapMs = 0.0;
    PrevHostFramePassBusyHighWaterMs = 0.0;
    LastSubmittedBucket =
        Sm3dlNativeGame::InputFrameDelay::CadenceBucket::Native30;
    LastSubmittedDelayEligible = false;
    LastSubmittedEndSerialValid = false;
    PrevSubmittedEndSerialValid = false;
    gRenderHeadroomQueue.Clear();
    gLastRenderFinishedToken.store(0U, std::memory_order_relaxed);
    gLastRenderFinishedNs.store(0, std::memory_order_relaxed);
  }
};

FrameDelaySessionState gFrameDelayState{};

} // namespace

namespace {
bool RightEyeSkipConfigured() {
  static const bool configured = [] {
#if defined(__SWITCH__)
    std::ifstream file(
        StarboardCtr::GetTitleHooks().Identity.SwitchConfigPath("skip_right_eye"));
    char first = '0';
    if (!file) return true;  // on without the file since 2026-12-08 (B56: the kit's value)
    if (!file.get(first)) return true;  // an empty file counts as on
    return first != '0';
#else
    const char *value = std::getenv("SM3DL_SKIP_RIGHT_EYE");
    return value != nullptr && value[0] == '1';
#endif
  }();
  return configured;
}
bool WidescreenFrustumConfigured() {
  static const bool configured = [] {
#if defined(__SWITCH__)
    std::ifstream file(
        StarboardCtr::GetTitleHooks().Identity.SwitchConfigPath("widescreen_frustum"));
    char first = '1';
    if (!file) return true;
    if (!file.get(first)) return true;
    return first != '0';
#else
    const char *value = std::getenv("SM3DL_WIDESCREEN_FRUSTUM");
    return value == nullptr || value[0] != '0';
#endif
  }();
  return configured;
}

}  // namespace

void NativeA32WindowSession::UpdateWidescreenFrustum(
    Sm3dlNativeGame::NativeA32Memory &memory) {
  if (!StarboardCtr::GetTitleHooks().EnableWidescreenFrustum) {
    return;
  }
  const bool wasPatched = widescreenFrustum.GetStats().Patched;
  const bool wasFrustumHook = widescreenFrustum.GetStats().FrustumHookPatched;
  const bool enabled =
      WidescreenFrustumConfigured() && singleScreenComposerStorage.has_value();
  const float baseWideFactor =
      enabled ? singleScreenComposerStorage->WidescreenFactor() : 1.0F;
  const float cameraZoom =
      Sm3dlNativeGame::SettingsMenuRuntime::CameraZoomFactor();
  const float absPitch =
      enabled ? std::fabs(singleScreenComposerStorage->CourseCameraPitch()) : 0.0F;
  // Expand CPU actor far-clip in courses from stock 2000.0 to 13000.0 (6.5x)
  // at Normal zoom and up to 17000.0 (8.5x) when zoomed out or tilted so
  // distant coins, blocks, enemies, and scenery visible in long vista scenes
  // (like W1-3 DownHillStage) never pop in on screen while behind-camera and
  // side frustum culling stay active.
  const float zoomOut = (enabled && cameraZoom < 1.0F) ? (1.0F / cameraZoom) : 1.0F;
  const float horizFactor = enabled ? (baseWideFactor * zoomOut) : 1.0F;
  const float vertFactor = enabled ? (zoomOut * (1.0F + absPitch)) : 1.0F;
  const auto scene =
      singleScreenComposerStorage.has_value()
          ? singleScreenComposerStorage->Scene()
          : Sm3dlNativeGame::CtrSingleScreenScene::Unknown;
  const bool inCourseCamera =
      scene == Sm3dlNativeGame::CtrSingleScreenScene::Course ||
      scene == Sm3dlNativeGame::CtrSingleScreenScene::Pause;
  const bool inNonCourseScene =
      scene != Sm3dlNativeGame::CtrSingleScreenScene::Unknown &&
      scene != Sm3dlNativeGame::CtrSingleScreenScene::Window &&
      !inCourseCamera;
  const auto stageFn = StarboardCtr::GetTitleHooks().Cheats.CurrentStageName;
  const char *stagePtr = stageFn != nullptr ? stageFn() : nullptr;
  const std::string_view stageName =
      stagePtr != nullptr ? std::string_view(stagePtr) : std::string_view{};
  static const NativeA32WindowSession *lastFrustumStageSession = nullptr;
  static std::string lastFrustumCourseStageName;
  if (lastFrustumStageSession != this || runFrameCount == 0U) {
    lastFrustumStageSession = this;
    lastFrustumCourseStageName.clear();
  }
  if (inNonCourseScene) {
    lastFrustumInCourseCamera = false;
    lastFrustumCourseStageName.clear();
  } else if (inCourseCamera) {
    // Only notify course entry when coming from a non-course menu/map/title
    // scene or when switching to a different guest stage, never on intra-course
    // Warp Box Course -> Unknown -> Course blips inside the same stage.
    const bool enteredFromNonCourse = !lastFrustumInCourseCamera;
    const bool stageChanged =
        !stageName.empty() && !lastFrustumCourseStageName.empty() &&
        stageName != lastFrustumCourseStageName;
    if (enteredFromNonCourse || stageChanged) {
      shadowMarginGate.NotifyCourseEntry();
    }
    lastFrustumInCourseCamera = true;
    if (!stageName.empty()) {
      lastFrustumCourseStageName.assign(stageName);
    }
  }
  // The vertical shadow margin is dropped while the scene is heavy
  // (CtrShadowMarginGate): the draws it adds must never cost the 60 fps lock.
  if (submissionQueueStorage.has_value()) {
    shadowMarginGate.Observe(submissionQueueStorage->Counters().Draws);
  }
  // The course far-clip (6.5x, up to 8.5x zoomed out or tilted) is kept
  // whatever the draw pressure: the shadow margin gate above only drops the
  // vertical shadow margin on heavy scenes and never shortens the view, so
  // distant coins and enemies of long open courses do not pop in.
  // Preserve course far-clip across transient 1-frame Unknown/Window blips
  // (e.g. Warp Box transitions, flight cutscenes, modals) using the same
  // lastFrustumInCourseCamera latch that clears on genuine non-course scenes.
  const bool effectiveInCourse = inCourseCamera || lastFrustumInCourseCamera;
  const float farFactor = Sm3dlNativeGame::CtrCourseFarFactor(
      enabled, effectiveInCourse, vertFactor, zoomOut, absPitch);
  widescreenFrustum.Update(memory, horizFactor, vertFactor, farFactor,
                           shadowMarginGate.Enabled());
  const auto &stats = widescreenFrustum.GetStats();
  if ((stats.Patched && !wasPatched) ||
      (stats.FrustumHookPatched && !wasFrustumHook)) {
    std::fprintf(stderr,
                 "SM3DL_WIDESCREEN_FRUSTUM active=1 horiz=%.4f vert=%.4f far=%.4f frustum_hook=%d execute=0x%08X vtable=0x%08X\n",
                 static_cast<double>(stats.WideFactor),
                 static_cast<double>(stats.VertFactor),
                 static_cast<double>(stats.FarFactor),
                 stats.FrustumHookPatched ? 1 : 0, stats.ExecutePc, stats.VtableSlot);
  }
}

void NativeA32WindowSession::UpdateTitleCheats(
    Sm3dlNativeGame::NativeA32Memory &memory) {
  const auto &provider = StarboardCtr::GetTitleHooks().Cheats;
  if (provider.Update == nullptr) {
    return;
  }
  if (provider.ShouldUpdate != nullptr && !provider.ShouldUpdate()) {
    if (provider.ResetIdleState != nullptr) {
      provider.ResetIdleState();
    }
    return;
  }
  provider.Update(MakeTitleCheatMemory(memory));
}

void NativeA32WindowSession::UpdateRightEyeSkip(Sm3dlNativeGame::NativeA32Memory &memory, uint64_t frame) {
  if (!StarboardCtr::GetTitleHooks().EnableRightEyeSkip) {
    return;
  }
  if (!rightEyeSkip.GetStats().SignatureChecked && !rightEyeSkip.SeadNames().Valid()) {
    // Generic sead::DualScreenMethodTreeMgr discovery: locate the four static
    // node-name ASCII literals once in the guest code/rodata image.
    constexpr std::string_view kTopName = "sead::TopRootDraw";
    constexpr std::string_view kBtmName = "sead::BtmRootDraw";
    constexpr std::string_view kRightName = "sead::RightRootDraw";
    constexpr std::string_view kRightSysName = "sead::RightSysDraw";
    Sm3dlNativeGame::CtrRightEyeSkip::SeadMethodTreeNames names{};
    const auto findInView = [](std::span<const uint8_t> view, uint32_t baseAddr,
                               std::string_view needle) noexcept -> uint32_t {
      const size_t needWithNul = needle.size() + 1U;
      if (view.size() < needWithNul) {
        return 0U;
      }
      const uint8_t first = static_cast<uint8_t>(needle[0]);
      const size_t limit = view.size() - needWithNul;
      for (size_t i = 0U; i <= limit; ++i) {
        if (view[i] == first && view[i + needle.size()] == 0U &&
            std::memcmp(view.data() + i, needle.data(), needle.size()) == 0) {
          return baseAddr + static_cast<uint32_t>(i);
        }
      }
      return 0U;
    };
    for (uint32_t cursor = 0x00100000U; cursor < 0x00C00000U && !names.Valid();) {
      if (!memory.IsMapped(cursor, 0x1000U)) {
        cursor += 0x1000U;
        continue;
      }
      uint32_t step = 0x10000U;
      auto view = (cursor + step <= 0x00C00000U && memory.IsMapped(cursor, step))
                      ? memory.SynchronousReadView(cursor, step)
                      : std::span<const uint8_t>{};
      if (view.empty()) {
        step = 0x1000U;
        view = memory.SynchronousReadView(cursor, step);
      }
      if (!view.empty()) {
        if (names.TopRootDraw == 0U) names.TopRootDraw = findInView(view, cursor, kTopName);
        if (names.BtmRootDraw == 0U) names.BtmRootDraw = findInView(view, cursor, kBtmName);
        if (names.RightRootDraw == 0U) names.RightRootDraw = findInView(view, cursor, kRightName);
        if (names.RightSysDraw == 0U) names.RightSysDraw = findInView(view, cursor, kRightSysName);
        // Handle the rare case where a node-name literal crosses a chunk boundary.
        if (!names.Valid() && cursor + step < 0x00C00000U &&
            memory.IsMapped(cursor + step, 0x1000U)) {
          uint8_t seam[64]{};
          const uint32_t seamStart = cursor + step - 32U;
          if (memory.ReadBytes(seamStart, std::span<uint8_t>(seam, sizeof(seam)))) {
            const std::span<const uint8_t> seamView(seam, sizeof(seam));
            if (names.TopRootDraw == 0U) names.TopRootDraw = findInView(seamView, seamStart, kTopName);
            if (names.BtmRootDraw == 0U) names.BtmRootDraw = findInView(seamView, seamStart, kBtmName);
            if (names.RightRootDraw == 0U) names.RightRootDraw = findInView(seamView, seamStart, kRightName);
            if (names.RightSysDraw == 0U) names.RightSysDraw = findInView(seamView, seamStart, kRightSysName);
          }
        }
      }
      cursor += step;
    }
    if (names.Valid()) {
      rightEyeSkip.SetSeadMethodTreeNames(names);
    }
  }
  const bool titleSway = singleScreenComposerStorage.has_value() &&
                         singleScreenComposerStorage->TitleParallaxActive();
  const bool wanted =
      RightEyeSkipConfigured() != Fast::PicaAbCycle::Toggled(Fast::PicaAbCycle::kRightEye);
  rightEyeSkip.Update(memory, frame, wanted && !titleSway, [this, &memory](uint32_t word) -> uint32_t {
    const bool seadDirect = rightEyeSkip.UsingSeadDirect();
    constexpr uint32_t kRightNameFieldOffset =
        Sm3dlNativeGame::CtrRightEyeSkip::kRightListOffset +
        Sm3dlNativeGame::CtrRightEyeSkip::kNodeNameOffset;
    // The linear heap (up to 128 MiB FCRAM window) and main heap (plus static data for legacy builds).
    for (const auto [first, last] : {std::pair<uint32_t, uint32_t>{0x14000000U, 0x1C000000U},
                                     std::pair<uint32_t, uint32_t>{0x08000000U, 0x10000000U},
                                     std::pair<uint32_t, uint32_t>{0x003E0000U, 0x00440000U}}) {
      for (uint32_t cursor = first; cursor < last;) {
        if (!memory.IsMapped(cursor, 0x1000U)) {
          cursor += 0x1000U;
          continue;
        }
        const uint32_t chunk =
            (last - cursor >= 0x10000U && memory.IsMapped(cursor, 0x10000U))
                ? 0x10000U
                : 0x1000U;
        const auto bytes = memory.SynchronousReadView(cursor, chunk);
        for (size_t offset = 0; offset + 4U <= bytes.size(); offset += 4U) {
          uint32_t value = 0;
          std::memcpy(&value, bytes.data() + offset, sizeof(value));
          if (value != word) {
            continue;
          }
          const uint32_t candidate = cursor + static_cast<uint32_t>(offset);
          if (seadDirect) {
            if (candidate >= first + kRightNameFieldOffset) {
              const uint32_t director = candidate - kRightNameFieldOffset;
              if (Sm3dlNativeGame::CtrRightEyeSkip::LooksLikeSeadDirector(
                      memory, director, rightEyeSkip.SeadNames())) {
                return director;
              }
            }
          } else if (Sm3dlNativeGame::CtrRightEyeSkip::LooksLikeFramework(memory, candidate, word)) {
            return candidate;
          }
        }
        cursor += chunk;
      }
    }
    return 0U;
  });
}

bool NativeA32WindowSession::RunFrame() {
  auto &process = *processStorage;
  auto &window = *windowPointer;
  auto &api = *apiPointer;
  auto &preparationScreen = *preparationScreenStorage;
  auto &picaSemanticTrace = *picaSemanticTraceStorage;
  auto &presentationScheduler = *presentationSchedulerStorage;
  auto &realtimePacer = *realtimePacerStorage;
  // Hang watchdog: one host frame of progress, then the stage markers below.
  Sm3dlNativeGame::HangWatch::Advance();
  Sm3dlNativeGame::HangWatch::Mark(Sm3dlNativeGame::HangWatch::Stage::FrameBegin);
  const auto phaseBeforeFrame = phaseTiming.Values();
  const double nestedGuestBeforeFrame = phaseTiming.GuestInsidePicaSubmitSeconds;
  const double guestClockBeforeFrame = phaseTiming.GuestClockSeconds;
  widescreenProjection.CurrentHostFrame =
      static_cast<uint32_t>(presentationFrameCount);
  // The render thread saw the exit request: leave before simulating more.
  if (renderStream.ShutdownRequested()) {
    window.Close();
    return false;
  }
  WindowDemoFrameTiming frameTiming;
  if (!PrepareNextWindowDemoFrame(hostArgs, window, timing, frameTiming)) {
    StarboardCtr::HdRumble::SetPaused(true);
    StarboardCtr::HdRumble::TickHostFrame(0.0F);
    return true;
  }
  const auto requestedPresentationPolicy =
      Fast::Sm3dl::ResolvePresentationPacingPolicy(EffectiveFrameRateMode());
  if (Fast::Sm3dl::PresentationPacingPolicyChanged(
          presentationPacingPolicy, requestedPresentationPolicy)) {
    const auto requestedCompositionPolicy =
        ResolveFrameCompositionPolicy(requestedPresentationPolicy);
    const bool previousInterpolationEnabled = guestInterpolationEnabled;
    const bool requestedInterpolationEnabled =
        Sm3dlNativeGame::ShouldUseNativeVisualInterpolation(
            frameRateContract,
            requestedCompositionPolicy.InterpolationEnabled());
    const bool compositionModeChanged =
        guestCompositionPolicy.Interpolation !=
            requestedCompositionPolicy.Interpolation ||
        guestCompositionPolicy.FixedSampleMultiplier !=
            requestedCompositionPolicy.FixedSampleMultiplier;
    presentationPacingPolicy = requestedPresentationPolicy;
    guestCompositionPolicy = requestedCompositionPolicy;
    guestInterpolationEnabled = requestedInterpolationEnabled;
    if (previousInterpolationEnabled != requestedInterpolationEnabled) {
      picaPlanBuilder.SetComputeStrictIdentities(
          requestedInterpolationEnabled && !StarboardCtr::GetTitleHooks().Native60Hz);
      lastSubmittedPrePrepareSeq = 0U;
    }
    renderStream.Submit([&, requestedPresentationPolicy,
                         requestedCompositionPolicy,
                         requestedInterpolationEnabled,
                         previousInterpolationEnabled,
                         compositionModeChanged] {
    frameCompositionPolicy = requestedCompositionPolicy;
    realtimePacer.Configure(requestedPresentationPolicy.Enabled &&
                                !hostArgs.ThroughputBenchmark,
                            requestedPresentationPolicy.TargetRateHz);
    visualSampleCadence.Configure(
        frameCompositionPolicy.FixedMultiplier()
            ? frameCompositionPolicy.FixedSampleMultiplier
            : 0U);
    visualInterpolationEnabled = requestedInterpolationEnabled;
    if (compositionModeChanged) {
      ++visualContinuityEpoch;
    }
    if (previousInterpolationEnabled != visualInterpolationEnabled) {
      preparedVisualTransition.Reset();
      ClearPrePreparedStep();
      visualContinuityTracker = {};
      previousVisualFrame.reset();
      retiredVisualFrame.reset();
      latestVisualFrame.reset();
      latestVisualTransitionContinuous = false;
      visualSampleCadence.Reset();
    }
    });
  }
  if (runFrameCount == 0U) {
    gFrameDelayState.ResetDiscontinuity();
    Sm3dlNativeGame::SharedHidEdgeCaptureRuntime().Reset(0U);
  }
  const auto presentationTime = std::chrono::steady_clock::now();
  // Detect focus resume (Switch Album / HOME / Sleep) or any realtime
  // wall-clock gap >= 250 ms and cleanly reset frame pacing, vsync acquire
  // phase, cadence state, and FPS window so returning never locks into
  // alternating-frame jitter.
  bool resumeDiscontinuity = false;
  bool focusRestoredDiscontinuity = false;
#if defined(__SWITCH__)
  struct SwitchAppletResumeHook {
    AppletHookCookie Cookie{};
    std::atomic<bool> OsResumed{false};
    static void Callback(AppletHookType hook, void *param) {
      if (param == nullptr) return;
      if (hook == AppletHookType_OnResume ||
          hook == AppletHookType_OnFocusState ||
          hook == AppletHookType_OnOperationMode) {
        static_cast<SwitchAppletResumeHook *>(param)->OsResumed.store(
            true, std::memory_order_release);
      }
    }
    SwitchAppletResumeHook() { appletHook(&Cookie, &Callback, this); }
    ~SwitchAppletResumeHook() { appletUnhook(&Cookie); }
  };
  static SwitchAppletResumeHook switchAppletResumeHook;
  static bool switchWasInFocus = true;
  const bool switchInFocus = (appletGetFocusState() == AppletFocusState_InFocus);
  if (!switchInFocus) {
    if (switchWasInFocus) {
      switchWasInFocus = false;
      Sm3dlNativeGame::NotifyBackgroundShaderUpgradeFrameTiming(0.0, true, false);
      StarboardCtr::HdRumble::SetPaused(true);
      StarboardCtr::HdRumble::TickHostFrame(0.0F);
      Sm3dlNativeGame::SetHostAudioSuspended(true);
      pairCadence.Reset();
      previousHostFrameCost.Valid = false;
      gFrameDelayState.ResetDiscontinuity();
      Sm3dlNativeGame::SharedHidEdgeCaptureRuntime().Reset(0U);
    }
    lastPresentationTime = std::chrono::steady_clock::now();
    // Keep pumping Horizon OS applet events (via SDL_PumpEvents -> appletMainLoop)
    // on the render thread and drain synchronously so we neither spam renderStream
    // nor soft-lock when focus returns (Quick Settings / Album / HOME) or HOME -> Close
    // is requested.
    renderStream.Submit([&] {
      window.StartFrame();
      realtimePacer.ResetDeadline();
      ResetRenderHeadroomTiming();
      vsyncClock.ResetAcquire();
      cadenceGovernor.ResetAfterDiscontinuity();
      if (!window.IsRunning() && !scriptedExit.load()) {
        CancelPendingPrePrepare();
        renderStream.BeginShutdown();
      }
    });
    renderStream.Drain();
    if (!window.IsRunning() && !scriptedExit.load()) {
      return false;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(16));
    return true;
  }
  const bool osHookResumed =
      switchAppletResumeHook.OsResumed.exchange(false, std::memory_order_acq_rel);
  if (!switchWasInFocus || osHookResumed) {
    switchWasInFocus = true;
    resumeDiscontinuity = true;
    focusRestoredDiscontinuity = true;
    const bool settingsMenuHolds =
        Sm3dlNativeGame::SettingsMenuRuntime::HoldsGame() &&
        !(titleOverlayNativeWorldPause &&
          !Sm3dlNativeGame::SettingsMenuRuntime::MiiPickerOpen());
    const bool menuPaused = settingsMenuHolds || titleOverlayHoldsGuest;
    StarboardCtr::HdRumble::NotifySwitchResume();
    StarboardCtr::HdRumble::SetPaused(menuPaused);
    Sm3dlNativeGame::SetHostAudioMenuPaused(menuPaused);
    Sm3dlNativeGame::SetHostAudioSuspended(false);
  }
#endif
  // config/early_frame_slot: this frame waited (at the previous frame's end
  // submission) for the slot of picture S-2, released when its pacer began;
  // its refresh clock is that picture's deadline, so a wake-up before the
  // swap does not shift the refresh phase. Without a published deadline
  // (slot free, skipped frame) the clock is `now`.
  auto refreshClock = presentationTime;
  if (earlyFrameSlot && presentationFrameCount >= 2U) {
    if (const auto deadline =
            PublishedPresentationDeadline(presentationFrameCount - 2U)) {
      refreshClock = *deadline;
      ++earlySlotClockFrames;
    }
  } else if (!earlyFrameSlot && realtimePacer.Enabled() &&
             renderStream.MaxFramesInFlight() == 1U &&
             gFrameDelayState.PrevSubmittedEndSerialValid) {
    // Anchor refreshClock to the previously submitted frame's published
    // presentation deadline whenever 1-frame-in-flight pacing is active so
    // small handoff crossings past D_{K-1} stay locked to 1.000 refresh
    // without inducing 2-then-0 cadence oscillations.
    auto deadline =
        PublishedPresentationDeadline(gFrameDelayState.PrevSubmittedEndSerial);
    if (!deadline.has_value() && gFrameDelayState.PrevSubmittedWasPair &&
        gFrameDelayState.PrevSubmittedEndSerial > 0U) {
      deadline = PublishedPresentationDeadline(
          gFrameDelayState.PrevSubmittedEndSerial - 1U);
    }
    if (deadline.has_value()) {
      const double deltaSec = std::fabs(
          std::chrono::duration<double>(presentationTime - *deadline).count());
      if (deltaSec < 0.1) {
        refreshClock = *deadline;
      }
    }
  }
  const double rawElapsedSeconds =
      hostArgs.FixedDeltaSeconds > 0.0
          ? hostArgs.FixedDeltaSeconds
          : std::max(0.0, std::chrono::duration<double>(refreshClock -
                                                        lastPresentationTime)
                              .count());
  if (hostArgs.FixedDeltaSeconds <= 0.0 && !hostArgs.ThroughputBenchmark &&
      preparationScreen.Done() && rawElapsedSeconds >= 0.25) {
    resumeDiscontinuity = true;
    // A single-frame wall-clock gap >= 5 s cannot be a normal in-focus loading
    // pause; treat it as an OS sleep/suspend so the VSync phase re-acquires cleanly.
    if (rawElapsedSeconds >= 5.0) {
      focusRestoredDiscontinuity = true;
    }
  }
  static bool resetFpsCounterAfterResume = false;
  if (resumeDiscontinuity) {
    pairCadence.Reset();
    previousHostFrameCost.Valid = false;
    gFrameDelayState.ResetDiscontinuity();
    Sm3dlNativeGame::SharedHidEdgeCaptureRuntime().Reset(0U);
    lastPresentationTime = presentationTime;
    resetFpsCounterAfterResume = true;
    renderStream.Submit([&, focusRestoredDiscontinuity] {
      realtimePacer.ResetDeadline();
      ResetRenderHeadroomTiming();
      // Only reset the acquired VSync phase after an actual OS focus/sleep
      // interruption. An in-focus >= 250 ms guest loading pause keeps the
      // Switch's hardware VSync clock aligned, so resetting it would leave
      // vsync_clock=0 for the rest of the session whenever acquire_wait=0.
      if (focusRestoredDiscontinuity) {
        vsyncClock.ResetAcquire();
        Sm3dlNativeGame::NotifySm3dlPicaDepthPrepassSceneChange();
      }
      cadenceGovernor.ResetAfterDiscontinuity();
      latestGamePairP90Ms.store(0.0, std::memory_order_relaxed);
    });
  } else {
    renderStream.Submit([&, presentationTime] {
      realtimePacer.ObservePresentation(presentationTime);
    });
    lastPresentationTime = std::max(lastPresentationTime, refreshClock);
  }
  const double presentationElapsedSeconds =
      resumeDiscontinuity ? 0.0 : rawElapsedSeconds;
  static Sm3dlNativeGame::InputFrameDelay inputFrameDelay;
  // Presentation cadence (config/fps60_mode): the previous host frame's
  // game-thread cost (its duration minus the waits for the renderer) goes
  // to the render thread's governor.
  {
    const auto waits = renderStream.GetWaitStats();
    const uint64_t waitNanoseconds =
        waits.SubmitWaitNanoseconds + waits.DrainWaitNanoseconds;
    auto &previous = previousHostFrameCost;
    if (previous.Valid) {
      const double frameMs = std::chrono::duration<double, std::milli>(
                                 presentationTime - previous.Start)
                                 .count();
      const double waitMs =
          static_cast<double>(waitNanoseconds - previous.WaitNanoseconds) /
          1.0e6;
      const double inputDelayMs = gFrameDelayState.PrevHostFrameInputDelayMs;
      const double delayCapMs = gFrameDelayState.PrevHostFrameDelayCapMs;
      const double passBusyHwMs = gFrameDelayState.PrevHostFramePassBusyHighWaterMs;
      const double busyMs = std::max(0.0, frameMs - waitMs - inputDelayMs);
      if (gFrameDelayState.LastSubmittedDelayEligible && !resumeDiscontinuity) {
        inputFrameDelay.ObservePassBusy(gFrameDelayState.LastSubmittedBucket, busyMs);
      }
      const double guestMs =
          (phaseTiming.GuestSeconds - previous.GuestSeconds) * 1000.0;
      const auto guestSpike = processStorage.has_value()
                                  ? processStorage->TakeGuestSpikeProfile()
                                  : Sm3dlNativeGame::NativeA32GuestSpikeProfile{};
      renderStream.Submit([&, busyMs, guestMs, inputDelayMs, delayCapMs, passBusyHwMs,
                           guestSpike,
                           refreshes = previous.Refreshes,
                           step = hostFrameCompletedStep] {
        cadenceGovernor.ObserveGameFrame(busyMs, guestMs, refreshes, step);
        latestGamePairP90Ms.store(cadenceGovernor.GamePairP90Ms(),
                                  std::memory_order_relaxed);
        hitchGameBusyMs = busyMs;
        hitchGuestMs = guestMs;
        hitchInputDelayMs = inputDelayMs;
        hitchDelayCapMs = delayCapMs;
        hitchPassBusyHighWaterMs = passBusyHwMs;
        hitchGuestSpike = guestSpike;
      });
#if defined(__SWITCH__)
      const double bgUpgradePacingMs = (frameMs > 18.5) ? frameMs : busyMs;
      const bool bgUpgradeInTransitionOrLoad =
          lastFrameSceneTransitionActive || !preparationScreen.Done() ||
          resumeDiscontinuity || loadCpuBoostApplied;
      const bool bgUpgradeHdOrAutoSaveBusy =
          ::Sm3dl::Renderer::AzaharTexturePackRuntime::Instance().HasPendingLoads() ||
          Sm3dlNativeGame::IsAutoSavestatePending();
      Sm3dlNativeGame::NotifyBackgroundShaderUpgradeFrameTiming(
          bgUpgradePacingMs, bgUpgradeInTransitionOrLoad, bgUpgradeHdOrAutoSaveBusy);
#endif
    }
#if defined(__SWITCH__)
    static bool syncedShaderRecipe = false;
    if (!syncedShaderRecipe) {
      syncedShaderRecipe = true;
      const uint32_t activeRecipe = Sm3dlNativeGame::ActiveShaderPackRecipeVersion();
      Sm3dlNativeGame::SettingsMenuRuntime::SetActiveShaderPackRecipeVersion(activeRecipe);
      std::fprintf(stderr,
                   "SM3DL_SHADER_PACK_RECIPE shader_recipe=%u latest_recipe=%u\n",
                   activeRecipe, Sm3dlNativeGame::kSwitchShaderPrecompileRecipeVersion);
    }
    if (preparationScreen.Done()) {
      static bool bgUpgradeToastActive = false;
      static std::string bgUpgradeLastToastText;
      static FastClockStamp bgUpgradeLastToastRefresh{};
      if (Sm3dlNativeGame::ConsumePendingBackgroundShaderUpgradeCompleteToast()) {
        bgUpgradeToastActive = false;
        bgUpgradeLastToastText.clear();
        Sm3dlNativeGame::SettingsMenuRuntime::NotifyStatusToast(
            std::string(Sm3dlNativeGame::kShaderUpgradeCompleteToast), 6.0F);
      } else {
        const bool startConsumed =
            Sm3dlNativeGame::ConsumePendingBackgroundShaderUpgradeToast();
        const auto bgProgress =
            Sm3dlNativeGame::QueryBackgroundShaderUpgradeProgress();
        if (startConsumed || bgProgress.Active) {
          const std::string toastText =
              Sm3dlNativeGame::FormatBackgroundShaderUpgradeToastText(bgProgress);
          const bool settingsOpenNow =
              Sm3dlNativeGame::SettingsMenuRuntime::IsOpen();
          const bool shouldPost =
              startConsumed ||
              (!settingsOpenNow &&
               (!bgUpgradeToastActive ||
                toastText != bgUpgradeLastToastText ||
                FastSecondsSince(bgUpgradeLastToastRefresh) >= 2.0));
          if (shouldPost) {
            Sm3dlNativeGame::SettingsMenuRuntime::NotifyStatusToast(toastText, 3.2F);
            bgUpgradeToastActive = true;
            bgUpgradeLastToastText = toastText;
            bgUpgradeLastToastRefresh = FastClockNow();
          }
        } else if (bgUpgradeToastActive) {
          bgUpgradeToastActive = false;
          bgUpgradeLastToastText.clear();
        }
      }
    }
#endif
    if (hostServicesStorage.has_value()) {
      const auto romFsWarmPolicy =
          Sm3dlNativeGame::NativeA32CtrHostServices::ResolveBootRomFsWarmPolicy(
              runFrameCount, activeRefreshTraceDraws,
              ::Sm3dl::Renderer::AzaharTexturePackRuntime::Instance()
                  .HasPendingDemandLoads());
      hostServicesStorage->SetBootRomFsWarmDeferred(romFsWarmPolicy.Defer);
      hostServicesStorage->SetBootRomFsWarmFastMode(romFsWarmPolicy.FastMode);
    }
    previous.Valid = true;
    previous.Start = presentationTime;
    previous.GuestSeconds = phaseTiming.GuestSeconds;
    previous.WaitNanoseconds = waitNanoseconds;
    gFrameDelayState.PrevHostFrameInputDelayMs = 0.0;
    gFrameDelayState.PrevHostFrameDelayCapMs = 0.0;
    gFrameDelayState.PrevHostFramePassBusyHighWaterMs = 0.0;
    hostFrameCompletedStep = false;
  }
  // adaptive at 60: one refresh per host frame (a refresh of debt instead
  // of a two-refresh catch-up frame), or both refreshes of a step at the
  // locked 30 (sm3dl_native_cadence_governor.h). Otherwise as before.
  const bool cadencePlanning =
      guestInterpolationEnabled && presentationPacingPolicy.Enabled &&
      presentationPacingPolicy.TargetRateHz == 60U &&
      hostArgs.FixedDeltaSeconds <= 0.0 && !hostArgs.ThroughputBenchmark &&
      interpolationPacingOptions.Fps60Mode.Mode ==
          Sm3dlNativeGame::Fps60Mode::Adaptive;
  const bool cadenceThirty =
      cadencePlanning && cadenceLockedThirty.load(std::memory_order_relaxed);
  const bool pairModeEligible =
      fps60PairPresents && guestInterpolationEnabled && !earlyFrameSlot &&
      !halfStepPresents.Active() && hostArgs.FixedDeltaSeconds <= 0.0 &&
      !hostArgs.ThroughputBenchmark && !guestRefreshInterrupted;
  if (!pairModeEligible) {
    pairCadence.Reset();
  }
  // PlanSixtyRefreshes (debt instead of a two-refresh frame) slowed the game
  // in the simulation of integ4 (52 of 60 refreshes/s): not used until it
  // keeps the game speed. The scheduler plans as legacy in every mode.
  (void)cadenceThirty;
  const auto presentationStateBeforeFrame = presentationScheduler.CaptureState();
  const double elapsedGuestRefreshes =
      presentationElapsedSeconds *
      static_cast<double>(Sm3dlNativeGame::kSm3dlNativeTimeUnitsPerSecond);
  const auto pairPlan = pairCadence.PlanRefresh(
      pairModeEligible && presentationStateBeforeFrame.Started,
      elapsedGuestRefreshes,
      presentationStateBeforeFrame.GuestRefreshPhase);
  const bool steadyPacedEligible =
      !pairPlan.Active && presentationStateBeforeFrame.Started &&
      presentationPacingPolicy.Enabled &&
      (presentationPacingPolicy.TargetRateHz == 60U ||
       presentationPacingPolicy.TargetRateHz == 30U) &&
      !halfStepPresents.Active() && hostArgs.FixedDeltaSeconds <= 0.0 &&
      !hostArgs.ThroughputBenchmark && !guestRefreshInterrupted;
  const auto steadyPlan =
      steadyPacedEligible
          ? Sm3dlNativeGame::PlanSteadyPacedRefreshes(
                presentationPacingPolicy.TargetRateHz, elapsedGuestRefreshes,
                presentationStateBeforeFrame.GuestRefreshPhase,
                /*allowDoubleCatchUp=*/visualInterpolationEnabled)
          : Sm3dlNativeGame::SteadyPacedRefreshPlan{};
  auto presentationStep =
      pairPlan.Active
          ? presentationScheduler.AdvanceWithDecision(
                presentationElapsedSeconds,
                {pairPlan.Due, 0U, pairPlan.NextPhase})
      : steadyPlan.Active
          ? presentationScheduler.AdvanceWithDecision(
                presentationElapsedSeconds,
                {steadyPlan.Due, steadyPlan.Dropped, steadyPlan.NextPhase})
          : presentationScheduler.Advance(presentationElapsedSeconds);
  // The settings menu holds the game (config/menu_pause, on): the game's
  // clock is put back, no refresh runs, and the frame shows the picture of
  // the same moment again (the same in-between weight), under the menu.
  // Open the in-game Switch-styled Mii picker modal when the guest launches
  // the 3DS APT MiiSelector library applet in interactive mode.
  if (hostServicesStorage.has_value() &&
      hostServicesStorage->HasPendingMiiSelector() &&
      !Sm3dlNativeGame::SettingsMenuRuntime::MiiPickerOpen()) {
    StarboardCtr::MiiBridge::Refresh();
    Sm3dlNativeGame::SettingsMenuRuntime::OpenMiiPicker(
        hostServicesStorage->PendingMiiSelectorRequest());
  }
  // Asked before the input poll, so the state is the previous frame's: the
  // frame in which the menu opens still runs, the one in which it closes
  // does not.
  // The title's native overlay (starboard_title_overlay.h): what its
  // HandleInput answered on the previous host frame.
  const auto &titleNativeOverlay = StarboardCtr::GetTitleHooks().NativeOverlay;
  const double titleOverlaySeconds =
      std::chrono::duration<double>(presentationTime.time_since_epoch()).count();
  {
    static double heldAlpha = 0.0;
    const bool settingsMenuHolds =
        Sm3dlNativeGame::SettingsMenuRuntime::HoldsGame() &&
        !(titleOverlayNativeWorldPause &&
          !Sm3dlNativeGame::SettingsMenuRuntime::MiiPickerOpen());
    const bool menuHoldsGame =
        (settingsMenuHolds || titleOverlayHoldsGuest) &&
        !guestRefreshInterrupted;
    Sm3dlNativeGame::SetHostAudioMenuPaused(menuHoldsGame);
    if (menuHoldsGame && hostAudioStream == nullptr && !launch.DisableAudio &&
        audioPlayer != nullptr && audioPlayer->IsInitialized() &&
        StarboardCtr::HasActiveUiSfx()) {
      const uint32_t outRate = static_cast<uint32_t>(std::max(audioPlayer->GetSampleRate(), 1));
      const size_t chunkFrames = std::max<size_t>(outRate / 60U, 256U);
      static std::vector<int16_t> inlineUiBuf;
      inlineUiBuf.assign(chunkFrames * 2U, int16_t{0});
      StarboardCtr::MixUiSfx(inlineUiBuf.data(), chunkFrames, outRate,
                             Sm3dlNativeGame::HostAudioVolumePercent(),
                             Sm3dlNativeGame::HostAudioSfxVolumePercent());
      audioPlayer->Play(reinterpret_cast<const uint8_t *>(inlineUiBuf.data()),
                        inlineUiBuf.size() * sizeof(int16_t));
    }
    if (menuHoldsGame) {
      std::string holdError;
      if (!presentationScheduler.Restore(presentationStateBeforeFrame, &holdError)) {
        throw std::runtime_error("cannot hold the presentation clock under the settings menu: " + holdError);
      }
      pairCadence.Reset();
      presentationStep.GuestRefreshesDue = 0U;
      presentationStep.InterpolationAlpha = heldAlpha;
#if defined(__SWITCH__)
      if (loadCpuBoostApplied) {
        (void)loadCpuBoost.Observe(false);
        Sm3dlNativeGame::ReleaseSwitchFastLoadBoost();
        loadCpuBoostApplied = false;
        ++loadCpuBoostSwitches;
      }
#endif
    } else {
      heldAlpha = presentationStep.InterpolationAlpha;
    }
  }
  const uint32_t guestRefreshesDue = presentationStep.GuestRefreshesDue;
  previousHostFrameCost.Refreshes = guestRefreshesDue;
  // The locked 30 keeps the 60 Hz host loop (in-between frames dropped).
  // Running both refreshes of a step in one host frame (PlanThirtyRefreshes)
  // serialised the game thread and the GPU on the console (integ4: 8.7% of
  // pictures held 3 refreshes while locked) and is no longer used.
  const bool cadenceThirtyPair = false;
  const float visualInterpolationAlpha = static_cast<float>(
      std::clamp(presentationStep.InterpolationAlpha, 0.0, 1.0));

  const uint32_t width = std::max<uint32_t>(1, window.GetWidth());
  const uint32_t height = std::max<uint32_t>(1, window.GetHeight());
  UpdateScenePresentation();
  phaseStart = FastClockNow();
  Fast::Renderer3ds::SlowStepTrace hostStartSteps("host_frame_start");
  window.GetMouseStateManager()->StartFrame();
  hostStartSteps.Mark("mouse");
  const bool fpsCounterOn =
      Sm3dlNativeGame::SettingsMenuRuntime::FpsCounterOn();
  const bool abCycleVisible =
      Fast::PicaAbCycle::GetConfig().Enabled &&
      Fast::PicaAbCycle::gState.Running.load(std::memory_order_relaxed);
  const bool settingsMenuOpen =
      Sm3dlNativeGame::SettingsMenuRuntime::IsOpen();
  const bool miiPickerOpen =
      Sm3dlNativeGame::SettingsMenuRuntime::MiiPickerOpen();
  const bool gpuTimeOn =
      Sm3dlNativeGame::SettingsMenuRuntime::GpuTimeOn();
  const bool clockOverlayOn =
      Sm3dlNativeGame::SettingsMenuRuntime::ClockOverlayOn();
#if defined(__SWITCH__)
  const bool switchDockedNow =
      (appletGetOperationMode() == AppletOperationMode_Console);
  Sm3dlNativeGame::SettingsMenuRuntime::SetDockedMode(switchDockedNow);
  Sm3dlNativeGame::SetSm3dlPicaDepthPrepassDockedMode(switchDockedNow);
#else
  const bool switchDockedNow = true;
#endif
  const float hudScaleNow = Sm3dlNativeGame::SettingsMenuRuntime::HudScale();
  const bool userHideHudNow = Sm3dlNativeGame::SettingsMenuRuntime::HideHudOn();
  const bool hideHudNow = userHideHudNow || titleOverlayLastResult.HideHud;
  if (singleScreenComposerStorage.has_value()) {
    singleScreenComposerStorage->SetHudScale(hudScaleNow);
    singleScreenComposerStorage->SetHideHud(hideHudNow);
    singleScreenComposerStorage->SetLivesSecondaryIconShift(
        titleOverlayLastResult.CourseLivesValueOffsetX);
    singleScreenComposerStorage->SetSuppressFileSelectCursor(
        dockedTouchNav.ShouldSuppressFileSelectCursor());
  }
  if (widescreenFilterStorage.has_value()) {
    widescreenFilterStorage->SetHudScale(hudScaleNow);
    widescreenFilterStorage->SetUpperHudRegionOffsetY(
        titleOverlayLastResult.UpperHudRegionOffsetY);
    if (hudTuneWatcher.Active()) {
      size_t applied = 0U;
      if (hudTuneWatcher.PollReload(runFrameCount, titleProfile, &applied, 30U)) {
        widescreenFilterStorage->ApplyProfileLayout(titleProfile);
        std::fprintf(stderr, "STARBOARD_HUD_TUNE reloaded fields=%zu frame=%llu\n",
                     applied, static_cast<unsigned long long>(runFrameCount));
      }
    }
  }
  struct ComputedButtonHints {
    std::vector<Sm3dlNativeGame::CtrButtonHint> Hints;
    bool HasVisible = false;
    float WideFactor = 1.0F;
    float Strength = 0.0F;
  };
  const auto computeButtonHints = [&](bool hideHudVal, bool menuOpenVal,
                                      bool pickerOpenVal,
                                      float hudScaleVal) -> ComputedButtonHints {
    ComputedButtonHints out;
    if (singleScreenComposerStorage.has_value() && titleProfile.MapWorldTabShortcut &&
        !hideHudVal &&
        !singleScreenComposerStorage->CutsceneBarsShown() &&
        !singleScreenComposerStorage->ScopeOverlayShown() &&
        singleScreenComposerStorage->PiecesPlaced() &&
        Sm3dlNativeGame::SettingsMenuRuntime::ButtonHintsOn() &&
        !menuOpenVal && !pickerOpenVal &&
        singleScreenComposerStorage->HintStrength() > 0.01F) {
      const auto &composer = *singleScreenComposerStorage;
      out.WideFactor = composer.WidescreenFactor();
      out.Strength = composer.HintStrength();
      out.Hints = Sm3dlNativeGame::CtrSingleScreenButtonHints(
          composer.MapFadeActive() ? Sm3dlNativeGame::CtrSingleScreenScene::Map : composer.Scene(),
          composer.SelectedWorldTab(), composer.CharacterButtonShown(),
          out.WideFactor, composer.UnlockedWorldTabMask(), hudScaleVal);
      const float scopeReserveSlideY =
          composer.Scene() == Sm3dlNativeGame::CtrSingleScreenScene::Course
              ? composer.ScopeHudReserveSlideOffsetY()
              : 0.0F;
      if (scopeReserveSlideY > 0.01F) {
        for (auto &hint : out.Hints) {
          if (hint.Kind == Sm3dlNativeGame::CtrButtonHintKind::DpadUp) {
            hint.Center.Y += scopeReserveSlideY;
          }
        }
      }
      // The reserve item hidden by the title's HUD mask takes its D-pad Up
      // hint with it (the shortcut itself still works).
      const bool reserveItemHidden =
          composer.Scene() == Sm3dlNativeGame::CtrSingleScreenScene::Course &&
          (composer.HiddenHudElementsMask() & Sm3dlNativeGame::kCtrHudElementReserveItem) != 0U;
      out.Hints.erase(
          std::remove_if(out.Hints.begin(), out.Hints.end(),
                         [&](const Sm3dlNativeGame::CtrButtonHint &hint) {
                           return (reserveItemHidden &&
                                   hint.Kind == Sm3dlNativeGame::CtrButtonHintKind::DpadUp) ||
                                  composer.UpperCurtainCovers(hint.Center.X) ||
                                  composer.UpperIrisCoversButtonHint(
                                      hint, hudScaleVal, scopeReserveSlideY);
                         }),
          out.Hints.end());
      out.HasVisible = !out.Hints.empty();
    }
    return out;
  };
  const auto preButtonHints =
      computeButtonHints(hideHudNow, settingsMenuOpen, miiPickerOpen, hudScaleNow);
  const auto &buttonHints = preButtonHints.Hints;
  const bool hasVisibleButtonHints = preButtonHints.HasVisible;
  const float buttonHintWideFactor = preButtonHints.WideFactor;
  const float buttonHintStrength = preButtonHints.Strength;
  const int bottomScreenStyleNow =
      Sm3dlNativeGame::SettingsMenuRuntime::BottomScreenStyle();
  const bool hudOverlayOnNow =
      Sm3dlNativeGame::SettingsMenuRuntime::HudOverlayOn();
  const bool bootOverlayPhaseActive =
      Sm3dlNativeGame::CtrBootOverlayPhaseActive(
          titleProfile, bottomScreenAutoHiddenAfterBoot);
  const bool useCenteredOverlayLayout =
      Sm3dlNativeGame::CtrUseCenteredOverlayLayout(
          titleProfile, bottomScreenStyleNow, bottomScreenAutoHiddenAfterBoot);
  const float upperScreenLogicalW =
      widescreenFilterStorage.has_value()
          ? 400.0F * widescreenFilterStorage->WidescreenFactor()
          : 400.0F;
  constexpr float upperScreenLogicalH = 240.0F;
  const auto computeOverlayVisibility = [&]() noexcept -> DualScreenOverlayState {
    return ComputeDualScreenOverlayState(
        titleProfile, bottomScreenOverlayTabs, widescreenFilterStorage,
        bottomScreenStyleNow, bottomScreenPictureInPictureVisible,
        bottomScreenAutoHiddenAfterBoot,
        userHideHudNow || titleOverlayLastResult.HideHud);
  };
  bool stageOrModeChangedPre = false;
  if (titleProfile.BottomScreenPictureInPicture) {
    if (bottomScreenStyleLast < 0) {
      bottomScreenStyleLast = bottomScreenStyleNow;
      if (bottomScreenAutoHiddenAfterBoot) {
        bottomScreenBootMenuOpened = true;
        bottomScreenPictureInPictureVisible = (bottomScreenStyleNow != 0);
      } else if (titleProfile.BottomScreenCenteredOverlay &&
                 titleProfile.BottomScreenOverlayMinBootDraws > 0U &&
                 widescreenFilterStorage.has_value()) {
        bottomScreenBootMenuOpened = false;
        bottomScreenPictureInPictureVisible = !useCenteredOverlayLayout;
      } else {
        bottomScreenBootMenuOpened = true;
      }
    } else if (titleProfile.BottomScreenCenteredOverlay &&
               bottomScreenStyleNow != bottomScreenStyleLast) {
      bottomScreenPictureInPictureVisible =
          (!bootOverlayPhaseActive && bottomScreenStyleNow != 0) ||
          (bottomScreenBootMenuOpened && !bottomScreenAutoHiddenAfterBoot);
      bottomScreenOverlayTabs.Reset();
      bottomScreenCursorActive = false;
      bottomScreenStyleLast = bottomScreenStyleNow;
    }
    const bool bootMenuReady =
        titleProfile.BottomScreenOverlayMinBootDraws > 0U &&
        !bottomScreenBootMenuOpened &&
        widescreenFilterStorage.has_value() &&
        !widescreenFilterStorage->LowerSubtitleStripActive() &&
        !widescreenFilterStorage->LowerSubtitleStripPending() &&
        widescreenFilterStorage->LastLowerTexturedDraws() >=
            titleProfile.BottomScreenOverlayMinBootDraws;
    bottomScreenBootMenuReadyFrames =
        bootMenuReady ? bottomScreenBootMenuReadyFrames + 1U : 0U;
    if (bootMenuReady &&
        bottomScreenBootMenuReadyFrames >=
            std::max<uint32_t>(1U, titleProfile.BottomScreenOverlayBootEnterFrames)) {
      bottomScreenBootMenuOpened = true;
      if (useCenteredOverlayLayout && !bottomScreenManualToggled) {
        bottomScreenPictureInPictureVisible = true;
        bottomScreenOverlayTabs.Reset();
        bottomScreenCursorActive = false;
      }
    }
    if (titleProfile.BottomScreenAutoHideAfterBoot &&
        !bottomScreenAutoHiddenAfterBoot &&
        widescreenFilterStorage.has_value() &&
        (widescreenFilterStorage->LastMatchedLowerHudMask() != 0U ||
         (bottomScreenBootMenuOpened &&
          ((widescreenFilterStorage->SawNonEmptyLowerTransfer() &&
            widescreenFilterStorage->EmptyLowerTransferStreak() >= 20U) ||
           widescreenFilterStorage->LowerSubtitleStripActive())))) {
      const bool preTitleOnlyDialog =
          widescreenFilterStorage->LastMatchedLowerHudMask() == 0U &&
          !widescreenFilterStorage->LowerSubtitleStripActive() &&
          !widescreenFilterStorage->SawUpper3dSceneDraw();
      if (preTitleOnlyDialog) {
        // A pre-title boot dialog (such as first-run save creation) closed
        // before the 3D title screen appeared: hide the overlay cleanly but
        // stay in boot phase so the upcoming title/file-select menus retain
        // boot-phase navigation hints.
        bottomScreenBootMenuOpened = false;
        bottomScreenPictureInPictureVisible = !useCenteredOverlayLayout;
        bottomScreenOverlayTabs.Reset();
        bottomScreenCursorActive = false;
      } else {
        bottomScreenAutoHiddenAfterBoot = true;
        // Modal-only mode hides the overlay entering gameplay; corner mode
        // transitions straight to the persistent corner minimap.
        bottomScreenPictureInPictureVisible = (bottomScreenStyleNow != 0);
        bottomScreenOverlayTabs.Reset();
        bottomScreenCursorActive = false;
      }
    }
    const bool inGameplayAutoPhase =
        !titleProfile.BottomScreenAutoHideAfterBoot || bottomScreenAutoHiddenAfterBoot;
    // Allow 2D UI pack textures (intro logo, title, file select, loading cards)
    // to prioritize front-of-queue decoding and persist into pack_boot_prewarm.txt
    // so they render HD from frame 1 instead of flashing native textures.
    bool preferSyncUiPackDecode = !inGameplayAutoPhase;
    if (singleScreenComposerStorage.has_value()) {
      const auto uiScene = singleScreenComposerStorage->Scene();
      preferSyncUiPackDecode =
          uiScene == Sm3dlNativeGame::CtrSingleScreenScene::Unknown ||
          uiScene == Sm3dlNativeGame::CtrSingleScreenScene::Title ||
          uiScene == Sm3dlNativeGame::CtrSingleScreenScene::TitleMenu ||
          uiScene == Sm3dlNativeGame::CtrSingleScreenScene::FileSelect ||
          uiScene == Sm3dlNativeGame::CtrSingleScreenScene::FileInfo ||
          uiScene == Sm3dlNativeGame::CtrSingleScreenScene::Menu;
    } else if (const auto &cheats = StarboardCtr::GetTitleHooks().Cheats;
               cheats.CurrentModeMarker != nullptr) {
      if (const char *mode = cheats.CurrentModeMarker();
          mode != nullptr && std::string_view(mode) == "gameplay") {
        preferSyncUiPackDecode = false;
      }
    }
    ::Sm3dl::Renderer::AzaharTexturePackRuntime::Instance().SetPreferSyncUiPackDecode(
        preferSyncUiPackDecode);
    {
      const auto &fsCounters = Sm3dlNativeGame::GetHitchFileReadCounters();
      const uint64_t fsBytesNow = fsCounters.Bytes.load(std::memory_order_relaxed);
      const uint64_t fsCallsNow = fsCounters.Calls.load(std::memory_order_relaxed);
      const uint64_t fsBytesDelta =
          fsBytesNow >= sceneTransitionPrevFsBytes ? (fsBytesNow - sceneTransitionPrevFsBytes) : 0U;
      const uint64_t fsCallsDelta =
          fsCallsNow >= sceneTransitionPrevFsCalls ? (fsCallsNow - sceneTransitionPrevFsCalls) : 0U;
      sceneTransitionPrevFsBytes = fsBytesNow;
      sceneTransitionPrevFsCalls = fsCallsNow;
      const auto &transitionCheats = StarboardCtr::GetTitleHooks().Cheats;
      const char *stagePtr =
          transitionCheats.CurrentStageName != nullptr ? transitionCheats.CurrentStageName() : nullptr;
      const char *modePtr =
          transitionCheats.CurrentModeMarker != nullptr ? transitionCheats.CurrentModeMarker() : nullptr;
      const std::string_view stageView = stagePtr != nullptr ? std::string_view(stagePtr) : std::string_view{};
      const std::string_view modeView = modePtr != nullptr ? std::string_view(modePtr) : std::string_view{};
      const bool stageChanged = !stageView.empty() && stageView != sceneTransitionPrevStage;
      const bool modeChanged = !modeView.empty() && modeView != sceneTransitionPrevMode;
      if (stageChanged) {
        drsStageChangeGeneration.fetch_add(1U, std::memory_order_release);
      }
      if (!stageView.empty()) {
        sceneTransitionPrevStage.assign(stageView);
      }
      if (!modeView.empty()) {
        sceneTransitionPrevMode.assign(modeView);
      }
      stageOrModeChangedPre = stageChanged || modeChanged;
      const bool lcdForceBlackPre =
          hostServicesStorage.has_value() &&
          hostServicesStorage->LcdForceBlack();
      const float guestFadeAlphaPre =
          transitionCheats.GuestFadeAlpha != nullptr
              ? transitionCheats.GuestFadeAlpha()
              : 0.0F;
      const bool upperFadeActive =
          (singleScreenComposerStorage.has_value() &&
           singleScreenComposerStorage->UpperFadeAlpha() >= 0.85F) ||
          (widescreenFilterStorage.has_value() &&
           widescreenFilterStorage->UpperOpaqueFullscreenFadeActive()) ||
          guestFadeAlphaPre >= 0.85F;
      const bool solidBlackoutActive =
          lcdForceBlackPre ||
          (singleScreenComposerStorage.has_value() &&
           singleScreenComposerStorage->UpperFadeAlpha() >= 0.99F) ||
          (widescreenFilterStorage.has_value() &&
           widescreenFilterStorage->UpperSolidBlackoutActive());
      auto &packRuntime = ::Sm3dl::Renderer::AzaharTexturePackRuntime::Instance();
      const bool curtainHoldingPre = transitionCurtainDrain.Holding();
      Fast::SetDeko3dOpaqueBlackoutActive(
          solidBlackoutActive || curtainHoldingPre ||
          titleOverlayLastResult.OpaqueFullscreen);
      lastFrameOpaqueBlackout =
          solidBlackoutActive || curtainHoldingPre;
      const Fast::Deko3d::SceneTransitionSyncSignals signals{
          .UpperFadeActive = upperFadeActive,
          .LoadingPhase = !preparationScreen.Done() ||
                          holdPreservedTopAfterSavestateLoad,
          .StageChanged = stageChanged,
          .ModeChanged = modeChanged,
          .FsReadBytesDelta = fsBytesDelta,
          .FsReadCallsDelta = fsCallsDelta,
      };
      const bool sceneTransitionSync =
          sceneTransitionSyncTracker.Observe(signals) || curtainHoldingPre;
      lastFrameSceneTransitionActive = sceneTransitionSync;
      lastFrameUpperFadeActive = upperFadeActive || curtainHoldingPre;
      sceneTransitionActiveForRender.store(lastFrameSceneTransitionActive,
                                           std::memory_order_release);
      upperFadeActiveForRender.store(lastFrameUpperFadeActive,
                                     std::memory_order_release);
      packRuntime.SetSceneTransitionSync(
          sceneTransitionSync,
          !curtainHoldingPre && sceneTransitionSyncTracker.BlockingWaitActive(),
          sceneTransitionSyncTracker.HiddenTransitionActive() ||
              curtainHoldingPre);
    }
    if (inGameplayAutoPhase && widescreenFilterStorage.has_value()) {
      const int autoIdx = widescreenFilterStorage->ActiveAutoModeIndex();
      if (autoIdx != static_cast<int>(bottomScreenOverlayTabs.ActiveAutoModeRule)) {
        bottomScreenOverlayTabs.ModeShortcutHeld = {};
        bottomScreenOverlayTabs.ModeShortcutRemaining = {};
        bottomScreenOverlayTabs.ActiveAutoModeRule = static_cast<int8_t>(autoIdx);
      }
      const bool wantAutoModal =
          !titleOverlayLastResult.SuppressAutoModal &&
          autoIdx >= 0 &&
          static_cast<size_t>(autoIdx) < titleProfile.LowerAutoModeRuleCount &&
          titleProfile.LowerAutoModeRules[static_cast<size_t>(autoIdx)].Action ==
              Sm3dlNativeGame::LowerScreenAutoAction::AutoModal;
      if (!wantAutoModal) {
        bottomScreenOverlayTabs.AutoModalWaitForClear = false;
      }
      const bool tapSequenceIdle =
          bottomScreenOverlayTabs.PendingTapRefreshes == 0U &&
          bottomScreenOverlayTabs.ChainedWaitRefreshes == 0U &&
          bottomScreenOverlayTabs.ChainedTapRefreshes == 0U;
      if (wantAutoModal && !bottomScreenOverlayTabs.AutoModalOpenedOverlay &&
          !bottomScreenOverlayTabs.AutoModalWaitForClear && tapSequenceIdle &&
          bottomScreenOverlayTabs.ActiveTab == 0U) {
        bottomScreenOverlayTabs.AutoModalRestoreVisible =
            bottomScreenPictureInPictureVisible;
        bottomScreenOverlayTabs.AutoModalOpenedOverlay = true;
        bottomScreenPictureInPictureVisible = true;
        bottomScreenCursorActive = false;
      } else if (!wantAutoModal && bottomScreenOverlayTabs.AutoModalOpenedOverlay) {
        bottomScreenPictureInPictureVisible =
            (bottomScreenStyleNow != 0)
                ? bottomScreenOverlayTabs.AutoModalRestoreVisible
                : false;
        bottomScreenOverlayTabs.AutoModalOpenedOverlay = false;
        bottomScreenOverlayTabs.BaseModalExpanded = false;
        bottomScreenCursorActive = false;
      }
      if (!wantAutoModal && !bottomScreenOverlayTabs.AutoModalOpenedOverlay &&
          bottomScreenOverlayTabs.ActiveTab == 0U &&
          titleProfile.CornerMinimap.AutoHideWhenLowerEmpty &&
          widescreenFilterStorage->EmptyLowerTransferStreak() >= 15U) {
        const auto emptyCheck = computeOverlayVisibility();
        if (emptyCheck.ModalOpen) {
          bottomScreenPictureInPictureVisible = (bottomScreenStyleNow != 0);
          bottomScreenOverlayTabs.BaseModalExpanded = false;
          bottomScreenCursorActive = false;
        }
      }
    }
    if (widescreenFilterStorage.has_value()) {
      const auto ovPre = computeOverlayVisibility();
      lastFrameOverlayModalOpen = ovPre.ModalOpen;
      const bool hideUpperHudForGameplayModal =
          ovPre.ModalOpen && !ovPre.BootPhase && !ovPre.AutoModalActive;
      const uint8_t activeModalTabPre =
          hideUpperHudForGameplayModal ? bottomScreenOverlayTabs.DisplayActiveTab() : 0xFFU;
      widescreenFilterStorage->SetUpperHudRelocateEnabled(hudOverlayOnNow);
      widescreenFilterStorage->SetHideHud(hideHudNow && !ovPre.ModalOpen);
      widescreenFilterStorage->SetHideUpperHudForModal(hideUpperHudForGameplayModal);
      widescreenFilterStorage->SetActiveModalTab(activeModalTabPre);
      if (!hideUpperHudForGameplayModal || activeModalTabPre == 0U) {
        bottomScreenOverlayTabs.StickySidePanelDock = false;
      } else if (!bottomScreenOverlayTabs.TabTransitionInProgress() &&
                 widescreenFilterStorage->UpperModalPanelActive()) {
        bottomScreenOverlayTabs.StickySidePanelDock = true;
      }
      const bool cornerMinimapCoexistPre =
          ovPre.CornerVisible && titleProfile.CornerMinimap.HasCrop() &&
          (!ovPre.AutoCornerCardActive ||
           (ovPre.AutoModeRule != nullptr && ovPre.AutoModeRule->CoexistsWithLowerHud));
      const bool composeLowerHud =
          titleProfile.HasLowerHudRegions() &&
          hudOverlayOnNow &&
          !hideHudNow &&
          (!titleProfile.BottomScreenAutoHideAfterBoot ||
           bottomScreenAutoHiddenAfterBoot || bottomScreenManualToggled) &&
          !ovPre.ModalOpen &&
          (!ovPre.CornerVisible || cornerMinimapCoexistPre);
      widescreenFilterStorage->SetLowerHudComposeEnabled(composeLowerHud);
      widescreenFilterStorage->SetPreserveLowerScreenDuringCompose(
          titleNativeOverlay.Enabled() || (composeLowerHud && cornerMinimapCoexistPre));
      widescreenFilterStorage->SetLowerSubtitleComposeEnabled(
          !ovPre.ModalOpen && !titleOverlayLastResult.SuppressSubtitleStrip);
    }
  } else {
    // Single-screen titles (e.g. SM3DL): keep blackout/fade flags and UI sync
    // pack hints current so the starboard-wide Black-Curtain HD Readiness Hold
    // and input-delay suppression see every room/stage transition curtain.
    const bool upperFadeActive =
        (singleScreenComposerStorage.has_value() &&
         (singleScreenComposerStorage->UpperFadeAlpha() >= 0.85F ||
          singleScreenComposerStorage->UpperCurtainActive())) ||
        (widescreenFilterStorage.has_value() &&
         widescreenFilterStorage->UpperOpaqueFullscreenFadeActive()) ||
        (hostServicesStorage.has_value() &&
         hostServicesStorage->LcdForceBlack());
    const bool solidBlackoutActive =
        (singleScreenComposerStorage.has_value() &&
         singleScreenComposerStorage->UpperFadeAlpha() >= 0.99F) ||
        (widescreenFilterStorage.has_value() &&
         widescreenFilterStorage->UpperSolidBlackoutActive()) ||
        (hostServicesStorage.has_value() &&
         hostServicesStorage->LcdForceBlack());
    Fast::SetDeko3dOpaqueBlackoutActive(
        solidBlackoutActive || titleOverlayLastResult.OpaqueFullscreen);
    lastFrameOpaqueBlackout = solidBlackoutActive;
    lastFrameUpperFadeActive = upperFadeActive;
    upperFadeActiveForRender.store(lastFrameUpperFadeActive,
                                   std::memory_order_release);
    if (singleScreenComposerStorage.has_value()) {
      const auto uiScene = singleScreenComposerStorage->Scene();
      const bool preferSyncUiPackDecode =
          uiScene == Sm3dlNativeGame::CtrSingleScreenScene::Unknown ||
          uiScene == Sm3dlNativeGame::CtrSingleScreenScene::Title ||
          uiScene == Sm3dlNativeGame::CtrSingleScreenScene::TitleMenu ||
          uiScene == Sm3dlNativeGame::CtrSingleScreenScene::FileSelect ||
          uiScene == Sm3dlNativeGame::CtrSingleScreenScene::FileInfo ||
          uiScene == Sm3dlNativeGame::CtrSingleScreenScene::Menu;
      ::Sm3dl::Renderer::AzaharTexturePackRuntime::Instance()
          .SetPreferSyncUiPackDecode(preferSyncUiPackDecode);
    }
  }
  const bool hostGuiVisiblePre =
      gui->GetMenuOrMenubarVisible() || gui->GetAnyGuiWindowVisible();
  const auto dockedFocusVisual =
      (singleScreenComposerStorage.has_value() && !settingsMenuOpen &&
       !miiPickerOpen && !hostGuiVisiblePre)
          ? dockedTouchNav.ActiveFocusVisual()
          : std::nullopt;
  float shortcutHintAlpha = 0.0F;
  if (!settingsMenuOpen && !miiPickerOpen && !hostGuiVisiblePre) {
    if (singleScreenComposerStorage.has_value() &&
        !singleScreenComposerStorage->CutsceneBarsShown()) {
      const auto shortcutScene = singleScreenComposerStorage->Scene();
      if (shortcutScene == Sm3dlNativeGame::CtrSingleScreenScene::Title ||
          shortcutScene == Sm3dlNativeGame::CtrSingleScreenScene::TitleMenu ||
          shortcutScene == Sm3dlNativeGame::CtrSingleScreenScene::Pause ||
          shortcutScene == Sm3dlNativeGame::CtrSingleScreenScene::MapPause) {
        shortcutHintAlpha =
            std::clamp(singleScreenComposerStorage->HintStrength(), 0.0F, 1.0F);
      }
    } else if (!singleScreenComposerStorage.has_value() &&
               widescreenFilterStorage.has_value()) {
      static float widescreenShortcutFade = 0.0F;
      const auto ovShortcut = computeOverlayVisibility();
      const bool titleOverlayVisible =
          widescreenFilterStorage->UpperTopDialogActive() ||
          widescreenFilterStorage->UpperBottomDialogActive();
      const bool onBootOrAutoModal =
          ovShortcut.ModalOpen &&
          ovShortcut.BootPhase &&
          !widescreenFilterStorage->LowerSubtitleStripActive();
      // Live 3D title scenes keep Upper3dSceneActive() true even when a lower-screen
      // prompt activates SubtitleStrip, whereas 2D cinema/prologue murals have
      // Upper3dSceneActive() == false so the shortcut pill stays hidden there.
      // When a title overlay explicitly hides HUD (e.g. letterbox/in-game dialog
      // with no lower HUD), keep the shortcut pill suppressed as well.
      const bool onLiveTitleScreen =
          !bottomScreenAutoHiddenAfterBoot && !ovShortcut.ModalOpen &&
          !titleOverlayLastResult.HideHud &&
          widescreenFilterStorage->LastMatchedLowerHudMask() == 0U &&
          widescreenFilterStorage->Upper3dSceneActive() &&
          !widescreenFilterStorage->UpperDimScrimActive() &&
          titleOverlayVisible;
      const bool onTitleOrBootMenu = onBootOrAutoModal || onLiveTitleScreen;
      const float dtShortcut =
          static_cast<float>(std::clamp(presentationElapsedSeconds, 0.001, 0.05));
      if (onTitleOrBootMenu) {
        widescreenShortcutFade =
            std::min(1.0F, widescreenShortcutFade + dtShortcut * 6.0F);
      } else if (!bottomScreenAutoHiddenAfterBoot &&
                 widescreenFilterStorage->Upper3dSceneActive()) {
        // Between the title and its menu the hint is off for a few
        // frames: it fades out as it fades in instead of blinking. (On a
        // screen with no scene behind it, a loading screen, it just goes.)
        widescreenShortcutFade =
            std::max(0.0F, widescreenShortcutFade - dtShortcut * 6.0F);
      } else {
        widescreenShortcutFade = 0.0F;
      }
      shortcutHintAlpha = widescreenShortcutFade;
    }
  }
  const bool showMenuShortcutHint = shortcutHintAlpha > 0.01F;
#if defined(__SWITCH__)
  // Skip building/rendering ImGui on Switch gameplay frames that either draw
  // no overlays at all or draw only unchanged static button hints (replaying
  // the already-cloned gDeferredGuiReplay on the render thread instead).
  static uint32_t lastGuiWidth = 0U;
  static uint32_t lastGuiHeight = 0U;
  static bool prevShowMenuShortcutHint = false;
  struct CachedStaticButtonHints {
    bool Valid = false;
    uint32_t Width = 0U;
    uint32_t Height = 0U;
    float WideFactor = 0.0F;
    float Strength = 0.0F;
    std::vector<Sm3dlNativeGame::CtrButtonHint> Hints;
  };
  static CachedStaticButtonHints cachedStaticButtonHints;
  const auto ovGuiPre = computeOverlayVisibility();
  const bool cornerBezelGuiNeeded =
      titleProfile.OverlayStyledModalChrome && ovGuiPre.CornerVisible;
  const bool quickTapPillGuiNeeded =
      ovGuiPre.QuickTapRule != nullptr ||
      bottomScreenOverlayTabs.QuickTapPillAlpha > 0.01F;
  static float subtitleStripBackdropAlpha = 0.0F;
  const bool subtitleStripActive =
      widescreenFilterStorage.has_value() && widescreenFilterStorage->LowerSubtitleStripActive();
  const bool subtitleStripGuiNeeded =
      subtitleStripActive || subtitleStripBackdropAlpha > 0.01F;
  const bool titleOverlayVisible =
      titleNativeOverlay.Enabled() && preparationScreen.Done() &&
      (titleNativeOverlay.Visible == nullptr || titleNativeOverlay.Visible());
  const bool cutsceneSkipGuiNeeded =
      StarboardCtr::GetTitleHooks().CutsceneSkip.Enabled() &&
      preparationScreen.Done() &&
      (cutsceneSkipState.Visible || cutsceneSkipState.Active);
  const bool otherGuiNeeded =
      !preparationScreen.Done() ||
      width != lastGuiWidth || height != lastGuiHeight ||
      fpsCounterOn || abCycleVisible || settingsMenuOpen || miiPickerOpen ||
      gpuTimeOn || clockOverlayOn ||
      ovGuiPre.ModalOpen ||
      (centeredOverlayWasAutoModal && centeredOverlayOpenProgress > 0.01F) ||
      cornerBezelGuiNeeded ||
      quickTapPillGuiNeeded ||
      subtitleStripGuiNeeded ||
      showMenuShortcutHint || prevShowMenuShortcutHint ||
      dockedFocusVisual.has_value() ||
      Sm3dlNativeGame::SettingsMenuRuntime::HasActiveNotification() ||
      Fast::Sm3dl::DebugMenuOpen() ||
      titleOverlayVisible ||
      cutsceneSkipGuiNeeded ||
      lastFrameTransitionCurtainAlpha > 0.001F ||
      hostGuiVisiblePre;
  prevShowMenuShortcutHint = showMenuShortcutHint;
  const bool buttonHintsInTransition =
      singleScreenComposerStorage.has_value() &&
      (singleScreenComposerStorage->MapFadeActive() ||
       singleScreenComposerStorage->UpperCurtainActive());
  const bool staticHintsCandidate =
      !otherGuiNeeded && hasVisibleButtonHints && !buttonHintsInTransition &&
      !Sm3dlNativeGame::SettingsMenuRuntime::ButtonHintsAnimating();
  auto buttonHintsEqual = [](const std::vector<Sm3dlNativeGame::CtrButtonHint> &a,
                             const std::vector<Sm3dlNativeGame::CtrButtonHint> &b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
      if (a[i].Kind != b[i].Kind || a[i].Center.X != b[i].Center.X ||
          a[i].Center.Y != b[i].Center.Y || a[i].Height != b[i].Height) {
        return false;
      }
    }
    return true;
  };
  bool reuseDeferredButtonHints =
      staticHintsCandidate && cachedStaticButtonHints.Valid &&
      cachedStaticButtonHints.Width == width &&
      cachedStaticButtonHints.Height == height &&
      cachedStaticButtonHints.WideFactor == buttonHintWideFactor &&
      cachedStaticButtonHints.Strength == buttonHintStrength &&
      buttonHintsEqual(cachedStaticButtonHints.Hints, buttonHints);
  bool guiFrameActive =
      otherGuiNeeded || (hasVisibleButtonHints && !reuseDeferredButtonHints);
  Sm3dlNativeGame::SwitchGuiFrameState switchGuiFrameState{
      .GuiFrameActive = guiFrameActive,
      .ReuseDeferredButtonHints = reuseDeferredButtonHints,
      .LateActivated = false,
  };
  if (staticHintsCandidate && !reuseDeferredButtonHints) {
    cachedStaticButtonHints.Valid = true;
    cachedStaticButtonHints.Width = width;
    cachedStaticButtonHints.Height = height;
    cachedStaticButtonHints.WideFactor = buttonHintWideFactor;
    cachedStaticButtonHints.Strength = buttonHintStrength;
    cachedStaticButtonHints.Hints = buttonHints;
  } else if (!reuseDeferredButtonHints) {
    cachedStaticButtonHints.Valid = false;
  }
  if (guiFrameActive) {
    lastGuiWidth = width;
    lastGuiHeight = height;
    gui->StartDraw();
    Sm3dlNativeGame::SettingsMenuRuntime::BeginGuiOverlayFrame();
  }
  const auto activateGuiFrameLateIfNeeded = [&](bool needOverlayNow) {
    const auto decision = Sm3dlNativeGame::PlanSwitchGuiLateWakeup(
        switchGuiFrameState, needOverlayNow);
    if (!decision.ActivateNow) {
      return;
    }
    guiFrameActive = true;
    guiFrameActiveThisFrame = true;
    reuseDeferredButtonHints = false;
    if (decision.InvalidateStaticHintCache) {
      cachedStaticButtonHints.Valid = false;
    }
    if (decision.ResetDeferredReplay) {
      renderStream.Submit([] { Fast::ResetDeferredGuiReplay(); });
    }
    lastGuiWidth = width;
    lastGuiHeight = height;
    gui->StartDraw();
    Sm3dlNativeGame::SettingsMenuRuntime::BeginGuiOverlayFrame();
  };
#else
  const bool reuseDeferredButtonHints = false;
  const bool guiFrameActive = true;
  gui->StartDraw();
  Sm3dlNativeGame::SettingsMenuRuntime::BeginGuiOverlayFrame();
  const auto activateGuiFrameLateIfNeeded = [](bool) noexcept {};
#endif
  guiFrameActiveThisFrame = guiFrameActive;
  hostStartSteps.Mark("gui_start_draw");
  // Keep bottom-left overlay pills (FPS, GPU, A/B, update toast) anchored
  // consistently at the bottom-left corner across all screens (World Map tabs
  // are centred in the bottom strip, leaving the bottom-left clear).
  const float bottomHudLift = 0.0F;
  // Shared corner debug box drawer so FPS and Clock boxes ALWAYS render at
  // bit-identical height, top/bottom Y alignment, border, and pixel-snapped bounds.
  const auto drawCornerDebugBox = [&](const char *text, ImU32 textColor,
                                      bool alignRight, bool topLeft,
                                      float avoidLeftPx, float fallbackChars) {
    const auto hud =
        Sm3dlNativeGame::SettingsMenuRuntime::ComputeCornerHudPillMetrics(
            static_cast<float>(height));
    ImFont *font = ImGui::GetFont();
    const ImVec2 textSz = font != nullptr
                              ? font->CalcTextSizeA(hud.FontSize, FLT_MAX, 0.0F, text)
                              : ImVec2(hud.FontSize * fallbackChars, hud.FontSize);
    const auto box = Sm3dlNativeGame::SettingsMenu::ComputeCornerDebugBoxRect(
        static_cast<float>(width), static_cast<float>(height), textSz.x,
        hud.PadX, hud.MarginX, hud.MarginY, hud.PillHeight, bottomHudLift,
        alignRight, topLeft, avoidLeftPx);
    const ImVec2 pMin(box.MinX, box.MinY);
    const ImVec2 pMax(box.MaxX, box.MaxY);
    const float radius = box.Height * 0.35F;
    auto *drawList = ImGui::GetForegroundDrawList();
    drawList->AddRectFilled(pMin, pMax, IM_COL32(16, 22, 34, 196), radius);
    drawList->AddRect(pMin, pMax, IM_COL32(255, 255, 255, 72), radius, 0, 1.0F);
    const ImVec2 textPos(std::round(pMin.x + hud.PadX),
                         std::round(pMin.y + (box.Height - textSz.y) * 0.5F));
    drawList->AddText(font, hud.FontSize, ImVec2(textPos.x + 1.0F, textPos.y + 1.0F),
                      IM_COL32(0, 0, 0, 200), text);
    drawList->AddText(font, hud.FontSize, textPos, textColor, text);
  };
  // config/fps_counter: FPS and average frame period of the real presented
  // frames (both step and fps60 in-between swaps) in the corner of the screen.
  static bool fpsCounterWasOn = false;
  if (!fpsCounterOn) {
    fpsCounterWasOn = false;
  }
  if (guiFrameActive && fpsCounterOn) {
    static Sm3dlNativeGame::FpsCounter fpsCounter;
    if (!fpsCounterWasOn || !preparationScreen.Done() || resetFpsCounterAfterResume) {
      // Keep cold-boot / preparation screen, toggle-on, and Album/HOME resume
      // gaps out of the live FPS counter so it never reports a stale spike.
      fpsCounter.Reset();
      ClearPresentedTimestamps();
      resetFpsCounterAfterResume = false;
      fpsCounterWasOn = true;
    } else {
      DrainPresentedTimestamps(fpsCounter);
    }
    // Corner pill: tucked tightly in bottom-left so it never overlaps the
    // bottom-left Reserve Item ring (which ends ~5.8% above the bottom edge),
    // or top-left when configured by the title profile.
    const int fpsPos = Sm3dlNativeGame::SettingsMenuRuntime::FpsCounterPosition();
    const bool fpsRight = (fpsPos == 2);
    const float avoidLeftPx =
        (!fpsRight && !titleProfile.FpsCounterTopLeft &&
         titleOverlayLastResult.BottomLeftFpsAvoidWidth > 0.0F)
            ? std::round(titleOverlayLastResult.BottomLeftFpsAvoidWidth *
                         (static_cast<float>(height) / 720.0F))
            : 0.0F;
    drawCornerDebugBox(fpsCounter.Text(), IM_COL32(255, 244, 110, 255),
                       fpsRight, (!fpsRight && titleProfile.FpsCounterTopLeft),
                       avoidLeftPx, 9.0F);
  }
  // config/clock_overlay: live CPU, GPU, and RAM clock speeds corner pill
  // (sys-clk measured values when present, otherwise docked stock or active
  // official Horizon OS nn::apm handheld profile). Placed in the bottom-right
  // corner by default (when FPS is off or bottom-left) so bottom-left game HUD
  // slots stay clear, shifting to bottom-left only when FPS occupies
  // bottom-right.
  static bool hasClockPollStamp = false;
  static FastClockStamp lastClockPoll{};
  if (!clockOverlayOn) {
    hasClockPollStamp = false;
  }
  if (guiFrameActive && clockOverlayOn) {
    bool requestRefresh = false;
    if (!hasClockPollStamp || FastSecondsSince(lastClockPoll) >= 1.0) {
      hasClockPollStamp = true;
      lastClockPoll = FastClockNow();
      requestRefresh = true;
    }
    const auto liveReading =
        Sm3dlNativeGame::ReadSwitchClockLiveReading(requestRefresh);
#if defined(__SWITCH__)
    const bool clockDocked = switchDockedNow;
#else
    const bool clockDocked = (width >= 1920U);
#endif
    const auto clockInfo = Sm3dlNativeGame::ResolveSwitchClockDisplayInfo(
        clockDocked,
        Sm3dlNativeGame::LastAppliedSwitchApmConfig(),
        Sm3dlNativeGame::SettingsMenuRuntime::HandheldGpuModeSetting(),
        Sm3dlNativeGame::SettingsMenuRuntime::HandheldRamModeSetting(),
        liveReading.CpuMhz,
        liveReading.GpuMhz,
        liveReading.RamMhz);
    char clockText[64];
    Sm3dlNativeGame::FormatSwitchClockOverlayText(clockInfo, clockText, sizeof(clockText));
    const int fpsPos = Sm3dlNativeGame::SettingsMenuRuntime::FpsCounterPosition();
    const bool clockRight = Sm3dlNativeGame::ClockOverlayOnBottomRight(true, fpsPos);
    const bool clockTopLeft = (!clockRight && titleProfile.FpsCounterTopLeft);
    const float avoidLeftPx =
        (!clockRight && !titleProfile.FpsCounterTopLeft &&
         titleOverlayLastResult.BottomLeftFpsAvoidWidth > 0.0F)
            ? std::round(titleOverlayLastResult.BottomLeftFpsAvoidWidth *
                         (static_cast<float>(height) / 720.0F))
            : 0.0F;
    drawCornerDebugBox(clockText, IM_COL32(140, 232, 255, 255),
                       clockRight, clockTopLeft, avoidLeftPx, 14.0F);
  }
  // Comparison cycle: the active variant in the corner while it runs.
  if (guiFrameActive && abCycleVisible) {
    const uint32_t abIndex = Fast::PicaAbCycle::gState.Index.load(std::memory_order_relaxed);
    char abLabel[48];
    std::snprintf(abLabel, sizeof(abLabel), "test %u %s", abIndex,
                  Fast::PicaAbCycle::NameOfIndex(Fast::PicaAbCycle::GetConfig(), abIndex));
    // Corner label: stack alongside the FPS / clock pill row if visible.
    const auto hud =
        Sm3dlNativeGame::SettingsMenuRuntime::ComputeCornerHudPillMetrics(static_cast<float>(height));
    const float abFont = std::max(16.0F, static_cast<float>(height) / 20.0F);
    const int abFpsPos = Sm3dlNativeGame::SettingsMenuRuntime::FpsCounterPosition();
    const bool hasLeftCornerPillRow =
        (abFpsPos == 1) || Sm3dlNativeGame::ClockOverlayOnBottomLeft(clockOverlayOn, abFpsPos);
    const float fpsStack = hasLeftCornerPillRow ? (hud.PillHeight + hud.Gap) : 0.0F;
    const float abY = titleProfile.FpsCounterTopLeft
                          ? (hud.MarginY + fpsStack)
                          : (static_cast<float>(height) - abFont * 1.5F - hud.MarginY - bottomHudLift - fpsStack);
    const ImVec2 abPosition(hud.MarginX, abY);
    auto *abList = ImGui::GetForegroundDrawList();
    abList->AddText(ImGui::GetFont(), abFont, ImVec2(abPosition.x + 2.0F, abPosition.y + 2.0F),
                    IM_COL32(0, 0, 0, 200), abLabel);
    abList->AddText(ImGui::GetFont(), abFont, abPosition, IM_COL32(120, 255, 255, 255), abLabel);
  }
  // In-game settings menu and the GPU time line
  // (sm3dl_native_settings_menu_runtime.h). Drawn in the step picture; the
  // in-between picture replays the overlay (Fast::ReplayDeferredGui).
  // Button hints for what the 3DS did by touch (ctr_single_screen_layout.h).
  // The hints follow the pieces they stand beside: drawn only when the last
  // frame placed pieces (the first frame of a scene does not yet; the minus
  // hint stood alone on the white screen when the map came back from a
  // level), at the strength the lower screen's fade leaves, and through the
  // map's fade at a world change.
  const auto uiOverlayStart = FastClockNow();
  bool drewMenuShortcutHintPre = false;
  if (guiFrameActive && showMenuShortcutHint) {
    const auto ovShortcutPre = computeOverlayVisibility();
    if (!(ovShortcutPre.ModalOpen && titleProfile.OverlayStyledModalChrome)) {
      const bool bootModalPrefersTopLeftHint =
          Sm3dlNativeGame::SettingsMenu::BootModalShortcutHintTopLeft(
              titleProfile.OverlayStyledModalChrome,
              titleProfile.OverlayBootLayout.VerticalBias);
      Sm3dlNativeGame::SettingsMenuRuntime::DrawMenuShortcutHint(
          width, height, shortcutHintAlpha, bootModalPrefersTopLeftHint);
      drewMenuShortcutHintPre = true;
    }
  }
  if (guiFrameActive && dockedFocusVisual.has_value()) {
    const auto &composer = *singleScreenComposerStorage;
    Sm3dlNativeGame::SettingsMenuRuntime::DrawTouchFocusHighlight(
        width, height, 400.0F * composer.WidescreenFactor(),
        dockedFocusVisual->Rect, composer.HintStrength(),
        dockedFocusVisual->InsetBrackets);
  }
  bool drewTitleOverlay = false;
  bool titleOverlayVisibleForFrame = false;
  double titleOverlayDurationSeconds = 0.0;
  const auto drawTitleOverlay = [&]() {
    if (drewTitleOverlay) {
      return;
    }
    drewTitleOverlay = true;
    const auto overlayStart = FastClockNow();
    titleOverlayVisibleForFrame =
        titleNativeOverlay.Enabled() && preparationScreen.Done() &&
        (titleNativeOverlay.Visible == nullptr || titleNativeOverlay.Visible());
    activateGuiFrameLateIfNeeded(titleOverlayVisibleForFrame);
    if (guiFrameActive && titleOverlayVisibleForFrame) {
      float titleOverlayVisualAlpha = 1.0F;
      if (visualInterpolationEnabled && InBetweenVisualSampleReady()) {
        const uint8_t mult = visualSampleCadence.FixedSampleMultiplier();
        if (mult >= 2U) {
          const uint8_t nextOrdinal = visualSampleCadence.Stats().SampleOrdinal + 1U;
          if (nextOrdinal < mult) {
            titleOverlayVisualAlpha = static_cast<float>(nextOrdinal) / static_cast<float>(mult);
          }
        } else if (guestRefreshesDue == 0U) {
          titleOverlayVisualAlpha = visualInterpolationAlpha;
        }
      }
      Sm3dlNativeGame::SettingsMenuRuntime::DrawTitleOverlay(
          width, height, titleOverlaySeconds, titleOverlayVisualAlpha);
    } else {
      Sm3dlNativeGame::SettingsMenuRuntime::ClearTitleOverlayScreenRegions();
    }
    titleOverlayDurationSeconds = guiFrameActive ? FastSecondsSince(overlayStart) : 0.0;
  };
  bool drewSettingsOverlay = false;
  const auto drawSettingsOverlay = [&](double postOverlayStartSeconds) {
    if (drewSettingsOverlay) {
      return;
    }
    drewSettingsOverlay = true;
    const auto overlayStart = FastClockNow();
    const bool lateSettingsOverlayNeeded =
        cutsceneSkipState.Visible ||
        Sm3dlNativeGame::SettingsMenuRuntime::HasActiveNotification();
    activateGuiFrameLateIfNeeded(lateSettingsOverlayNeeded);
    if (guiFrameActive) {
      const float scale720 = static_cast<float>(height) / 720.0F;
      const float statusToastOffsetX =
          (titleOverlayLastResult.BottomLeftAvoidWidth > 0.0F)
              ? (titleOverlayLastResult.BottomLeftAvoidWidth * scale720)
              : 0.0F;
      const float statusToastAvoidHeight =
          (titleOverlayLastResult.BottomLeftAvoidHeight > 0.0F)
              ? (titleOverlayLastResult.BottomLeftAvoidHeight * scale720)
              : 0.0F;
      if (cutsceneSkipState.Visible) {
        Sm3dlNativeGame::SettingsMenuRuntime::DrawCutsceneSkipOverlay(
            width, height, cutsceneSkipState, titleOverlaySeconds);
      }
      Sm3dlNativeGame::SettingsMenuRuntime::Draw(width, height, bottomHudLift,
                                                 titleProfile.FpsCounterTopLeft,
                                                 statusToastOffsetX,
                                                 statusToastAvoidHeight);
    }
    hitchLastUiOverlayMs.store(
        guiFrameActive
            ? (postOverlayStartSeconds + titleOverlayDurationSeconds +
               FastSecondsSince(overlayStart)) *
                  1000.0
            : 0.0,
        std::memory_order_relaxed);
  };
  const double preTitleUiOverlaySeconds =
      guiFrameActive ? FastSecondsSince(uiOverlayStart) : 0.0;
  renderStream.Submit([&] {
    window.StartFrame();
    // The window's events are pumped here, on the render thread: an exit
    // request (Quit, HOME > Close) seen now ends rendering before the rest of
    // this frame and any frame queued behind it runs.
    // (A run that closes itself completes its frames: see Finish.)
    if (!window.IsRunning() && !scriptedExit.load()) {
      CancelPendingPrePrepare();
      renderStream.BeginShutdown();
    }
  });
  hostStartSteps.Mark("render_start_frame");
  phaseTiming.HostFrameStartSeconds += FastSecondsSince(phaseStart);
  // Late controller read (sm3dl_native_input_frame_delay.h): Stage 1 consumes
  // proven pre-boundary slack before D_{K-1} (margin 2.5 ms, cap 10.5 ms,
  // soft/hard two-tier backoff) and closed-loop Stage 2 adds up to +4.0 ms
  // cross-boundary delay when GPU TailFence and render headroom prove safe.
  // On Switch: both Stage 1 and Stage 2 are on by default
  // (config/input_frame_delay="0" disables both; config/input_frame_delay_cross="0"
  // disables Stage 2 for A/B). On desktop: opt-in via SM3DL_INPUT_FRAME_DELAY=1
  // (SM3DL_INPUT_FRAME_DELAY_CROSS=0 disables Stage 2).
  static const bool inputFrameDelayConfigured = [] {
#if defined(__SWITCH__)
    if (!SwitchConfigFilePresent("input_frame_delay")) return true;
    const std::string delayPath =
        StarboardCtr::GetTitleHooks().Identity.SwitchConfigPath("input_frame_delay");
    if (std::FILE *file = std::fopen(delayPath.c_str(), "rb")) {
      const int first = std::fgetc(file);
      std::fclose(file);
      return first != '0';
    }
    return true;
#else
    const char *value = std::getenv("SM3DL_INPUT_FRAME_DELAY");
    return value != nullptr && value[0] == '1';
#endif
  }();
  static const bool inputFrameDelayCrossConfigured = [] {
#if defined(__SWITCH__)
    if (!SwitchConfigFilePresent("input_frame_delay_cross")) return true;
    const std::string crossPath =
        StarboardCtr::GetTitleHooks().Identity.SwitchConfigPath("input_frame_delay_cross");
    if (std::FILE *file = std::fopen(crossPath.c_str(), "rb")) {
      const int first = std::fgetc(file);
      std::fclose(file);
      return first != '0';
    }
    return true;
#else
    const char *value = std::getenv("SM3DL_INPUT_FRAME_DELAY_CROSS");
    return value == nullptr || value[0] != '0';
#endif
  }();
  static const bool inputFrameDelayAdaptiveConfigured = [] {
#if defined(__SWITCH__)
    if (!SwitchConfigFilePresent("input_frame_delay_adaptive")) return true;
    const std::string adaptivePath =
        StarboardCtr::GetTitleHooks().Identity.SwitchConfigPath("input_frame_delay_adaptive");
    if (std::FILE *file = std::fopen(adaptivePath.c_str(), "rb")) {
      const int first = std::fgetc(file);
      std::fclose(file);
      return first != '0';
    }
    return true;
#else
    const char *value = std::getenv("SM3DL_INPUT_FRAME_DELAY_ADAPTIVE");
    return value == nullptr || value[0] != '0';
#endif
  }();
  static std::string lastDelayStageName;
  static Sm3dlNativeGame::CtrSingleScreenScene lastDelayComposerScene =
      Sm3dlNativeGame::CtrSingleScreenScene::Unknown;
  static uint64_t lastDelayDeferredResolves = 0U;
  static uint64_t lastDelayRawCopyCaptures = 0U;
  static uint64_t lastDelayB2lCaptures = 0U;
  static uint64_t lastDelayRawCopyFrame = 0U;
  if (runFrameCount == 0U || resumeDiscontinuity) {
    inputFrameDelay.Reset();
    lastDelayStageName.clear();
    lastDelayComposerScene = Sm3dlNativeGame::CtrSingleScreenScene::Unknown;
    lastDelayDeferredResolves = Sm3dlNativeGame::NativeA32DeferredReadResolves();
    lastDelayRawCopyCaptures =
        submissionQueueStorage.has_value()
            ? submissionQueueStorage->RawCopyCaptureCount()
            : 0U;
    lastDelayB2lCaptures =
        submissionQueueStorage.has_value()
            ? submissionQueueStorage->RawCopyB2lCaptureCount()
            : 0U;
    lastDelayRawCopyFrame = 0U;
  }
  const uint64_t nowDeferredResolves =
      Sm3dlNativeGame::NativeA32DeferredReadResolves();
  const uint64_t nowRawCopyCaptures =
      submissionQueueStorage.has_value()
          ? submissionQueueStorage->RawCopyCaptureCount()
          : 0U;
  const uint64_t nowB2lCaptures =
      submissionQueueStorage.has_value()
          ? submissionQueueStorage->RawCopyB2lCaptureCount()
          : 0U;
  const bool deferredReadResolved =
      nowDeferredResolves != lastDelayDeferredResolves;
  const bool rawCopyCaptured = nowRawCopyCaptures != lastDelayRawCopyCaptures;
  const bool b2lCopyCaptured = nowB2lCaptures != lastDelayB2lCaptures;
  const uint64_t framesSinceLastRawCopy =
      (lastDelayRawCopyFrame == 0U || runFrameCount < lastDelayRawCopyFrame)
          ? UINT64_MAX
          : static_cast<uint64_t>(runFrameCount - lastDelayRawCopyFrame);
  const bool suppressDelayForRawCopy =
      Sm3dlNativeGame::InputFrameDelay::ShouldCoolForRawCopy(
          deferredReadResolved, b2lCopyCaptured, rawCopyCaptured,
          framesSinceLastRawCopy);
  lastDelayDeferredResolves = nowDeferredResolves;
  lastDelayRawCopyCaptures = nowRawCopyCaptures;
  lastDelayB2lCaptures = nowB2lCaptures;
  if (rawCopyCaptured) {
    lastDelayRawCopyFrame = runFrameCount;
  }
  if (suppressDelayForRawCopy) {
    inputFrameDelay.CoolForSceneTransition();
  }
  if (const auto stageFn = StarboardCtr::GetTitleHooks().Cheats.CurrentStageName;
      stageFn != nullptr) {
    const char *stageNow = stageFn();
    const std::string_view stageView =
        stageNow != nullptr ? std::string_view(stageNow) : std::string_view{};
    if (stageView != lastDelayStageName) {
      const bool seamlessTileTransition =
          IsSameSeamlessWorldTileTransition(lastDelayStageName, stageView);
      lastDelayStageName.assign(stageView);
      inputFrameDelay.CoolForSceneTransition();
      if (!seamlessTileTransition) {
        Sm3dlNativeGame::NotifySm3dlPicaDepthPrepassSceneChange();
      }
    }
  }
  if (singleScreenComposerStorage.has_value()) {
    const auto sceneNow = singleScreenComposerStorage->Scene();
    if (sceneNow != lastDelayComposerScene) {
      lastDelayComposerScene = sceneNow;
      inputFrameDelay.CoolForSceneTransition();
    }
  }
  const bool nonGameplayUiScene =
      singleScreenComposerStorage.has_value() &&
      Sm3dlNativeGame::CtrSceneSuppressesInputFrameDelay(
          singleScreenComposerStorage->Scene());
  const bool cutsceneOrWipeActive =
      (singleScreenComposerStorage.has_value() &&
       (singleScreenComposerStorage->CutsceneBarsShown() ||
        singleScreenComposerStorage->UpperCurtainActive() ||
        singleScreenComposerStorage->LowerScreenFadedOut() ||
        singleScreenComposerStorage->UpperFadeAlpha() > 0.05F)) ||
      (widescreenFilterStorage.has_value() &&
       widescreenFilterStorage->UpperFadeAlpha() > 0.06F);
  const bool suppressDelayForVisualState =
      Sm3dlNativeGame::InputFrameDelay::ShouldSuppressForVisualState(
          lastFrameUpperFadeActive, lastFrameOpaqueBlackout,
          lastFrameSceneTransitionActive, nonGameplayUiScene,
          cutsceneOrWipeActive);
  if (suppressDelayForVisualState) {
    inputFrameDelay.CoolForSceneTransition();
  }
  inputFrameDelay.SetUnifiedAdaptiveEnabled(inputFrameDelayAdaptiveConfigured);
  inputFrameDelay.SetExtraSafetyMarginMs(
      guestInterpolationEnabled
          ? Sm3dlNativeGame::InputFrameDelay::kDefaultInterpolatedSafetyMarginMs
          : 0.0);
  inputFrameDelay.SetCrossBoundaryEnabled(
      inputFrameDelayCrossConfigured && !earlyFrameSlot &&
      renderStream.CurrentMode() ==
          Sm3dlNativeGame::NativeRenderCommandStream::Mode::Worker &&
      renderStream.MaxFramesInFlight() == 1U);
  (void)gRenderHeadroomQueue.Drain(inputFrameDelay);
  const double delaySinglePeriodMs =
      realtimePacer.TargetRateHz() > 0U
          ? 1000.0 / static_cast<double>(realtimePacer.TargetRateHz())
          : (presentationPacingPolicy.TargetRateHz > 0U
                 ? 1000.0 / static_cast<double>(presentationPacingPolicy.TargetRateHz)
                 : 1000.0 / 60.0);
  inputFrameDelay.SetGamePairP90Ms(
      delaySinglePeriodMs, latestGamePairP90Ms.load(std::memory_order_relaxed));
  using DelayBucket = Sm3dlNativeGame::InputFrameDelay::CadenceBucket;
  const bool predictedPairPass =
      gFrameDelayState.LastSubmittedWasPair &&
      pairPlan.Active && guestRefreshesDue >= 2U && !pairCadence.ExitPending();
  const DelayBucket predictedDelayBucket =
      !guestInterpolationEnabled
          ? DelayBucket::Native30
          : predictedPairPass
                ? DelayBucket::Pair
                : gFrameDelayState.SingleStepParityNext
                      ? DelayBucket::SingleStep
                      : DelayBucket::SingleNonStep;
  const auto suppressFrameDelayFn =
      StarboardCtr::GetTitleHooks().SuppressInputFrameDelay;
  const bool autoSavePendingThisFrame =
      autoSaveThumbArmed || autoSaveThumbReady ||
      autoSaveQuiescentDeferFrames > 0 ||
      IsAutoSavePreMaterializePending(this);
  const bool delayEligible =
      !Sm3dlNativeGame::SettingsMenuRuntime::HoldsGame() &&
      !Sm3dlNativeGame::IsSwitchFastLoadBoostActive() &&
      !suppressDelayForVisualState && !suppressDelayForRawCopy &&
      !autoSavePendingThisFrame &&
      !resumeDiscontinuity && guestRefreshesDue > 0U &&
      hostArgs.FixedDeltaSeconds <= 0.0 && !hostArgs.ThroughputBenchmark &&
      (suppressFrameDelayFn == nullptr || !suppressFrameDelayFn());
  const double startOffsetPastBoundaryMs =
      (delayEligible && !earlyFrameSlot) ? gFrameDelayState.PrevPassRenderIdleMs : 0.0;
  double plannedStage1DelayMs = 0.0;
  double plannedStage2DelayMs = 0.0;
  double actualSleptDelayMs = 0.0;
  if (delayEligible &&
      (inputFrameDelayConfigured != Fast::PicaAbCycle::Toggled(Fast::PicaAbCycle::kFrameDelay))) {
    plannedStage1DelayMs = inputFrameDelay.Stage1DelayMs(predictedDelayBucket);
    const double plannedTotalDelayMs = inputFrameDelay.DelayMs(predictedDelayBucket);
    plannedStage2DelayMs =
        std::max(0.0, plannedTotalDelayMs - plannedStage1DelayMs);
    // Subtract any cross-boundary offset this pass already inherited past D_{K-2}
    // so Stage 2 holds constant phase relative to the VSync grid with zero drift.
    const double targetSleepMs =
        std::max(0.0, plannedTotalDelayMs - startOffsetPastBoundaryMs);
    if (targetSleepMs >= 0.5) {
      const double initialStage1DelayMs = plannedStage1DelayMs;
      const bool hadPlannedStage2 = plannedStage2DelayMs > 0.0;
      const auto sleepStart = std::chrono::steady_clock::now();
      auto wakeDeadline =
          sleepStart +
          std::chrono::microseconds(static_cast<int64_t>(targetSleepMs * 1000.0));
      // Check the lock-free headroom queue mid-sleep both when Stage 2 sleeps
      // past D_{K-1} and during Stage 1 sleeps (>= 1.5 ms) so a fresh
      // RenderHeadroomSample reporting DeadlineMissed or tight GPU headroom
      // (< kStage1GpuFloorMs) aborts remaining sleep cleanly instead of
      // compounding into a back-to-back hitch.
      const double singlePeriodMs =
          realtimePacer.TargetRateHz() > 0U
              ? 1000.0 / static_cast<double>(realtimePacer.TargetRateHz())
              : 1000.0 / 60.0;
      const double expectedPrevRenderEndMs =
          std::max(0.0,
                   singlePeriodMs *
                           (predictedDelayBucket == DelayBucket::Pair ? 2.0 : 1.0) -
                       startOffsetPastBoundaryMs) +
          0.35;
      const bool checkStage2MidSleep =
          plannedStage2DelayMs > 0.0 &&
          expectedPrevRenderEndMs + 0.75 < targetSleepMs;
      const bool checkHeadroomMidSleep =
          checkStage2MidSleep ||
          (plannedStage1DelayMs > 0.0 && targetSleepMs >= 1.5);
      const auto midSleepCheckAt =
          sleepStart +
          std::chrono::microseconds(
              static_cast<int64_t>(expectedPrevRenderEndMs * 1000.0));
      // Donate idle input-delay sleep time to ready background threads (e.g.
      // async region/asset streamers) using small slices, stopping with >=0.8 ms
      // margin before wakeDeadline so live input polling keeps identical phase.
      // A file read that the host worker finished since the last clock tick
      // is completed here, so its thread can use this window.
      if (hostServicesStorage->ParkedFileReadCount() != 0U) {
        hostServicesStorage->CompleteParkedFileReads();
      }
      const bool idleNative60Hz = StarboardCtr::GetTitleHooks().Native60Hz;
      const auto idleThreadsReady = [&]() noexcept {
        return idleNative60Hz ? process.OnlySecondaryThreadsReady()
                              : process.OnlyBackgroundThreadsReady();
      };
      if (!guestRefreshInterrupted && guestRefreshesDue == 1U &&
          !hostGuiVisiblePre && loadBoost.HasPostPresentBudget() &&
          targetSleepMs >= 1.5 && idleThreadsReady()) {
        auto *const idleGxWorker =
            gxWorkerStorage.has_value() ? &*gxWorkerStorage : nullptr;
        const std::atomic<bool> *const idleGxAttention =
            idleGxWorker != nullptr ? &idleGxWorker->Attention() : nullptr;
        const auto boostStop =
          checkStage2MidSleep
              ? std::min(wakeDeadline - std::chrono::microseconds(800),
                         midSleepCheckAt)
              : (wakeDeadline - std::chrono::microseconds(800));
        constexpr unsigned kMaxIdleSlices = 16U;
        bool ranIdleBoost = false;
        for (unsigned slice = 0U; slice < kMaxIdleSlices; ++slice) {
          if (std::chrono::steady_clock::now() >= boostStop) {
            break;
          }
          if (checkHeadroomMidSleep && gRenderHeadroomQueue.HasPending()) {
            break;
          }
          const double elapsedFromBoundarySec =
              (startOffsetPastBoundaryMs +
               std::chrono::duration<double, std::milli>(
                   std::chrono::steady_clock::now() - sleepStart)
                   .count()) /
              1000.0;
          if (!loadBoost.AllowsPostPresent(idleThreadsReady(),
                                           elapsedFromBoundarySec, false)) {
            break;
          }
          if ((idleGxWorker != nullptr &&
               (idleGxWorker->Busy() || idleGxWorker->FinishedPending())) ||
              (submissionQueueStorage.has_value() &&
               (!submissionQueueStorage->PendingDraws().empty() ||
                !submissionQueueStorage->PendingCompletions().empty() ||
                !submissionQueueStorage->PendingDisplayTransfers().empty() ||
                !submissionQueueStorage->PendingMemoryFills().empty()))) {
            break;
          }
          const auto sliceStart = FastClockNow();
          Sm3dlNativeGame::NativeA32ProcessRunResult idleResult{};
          {
            Sm3dlNativeGame::ScopedNativeBackgroundBlockQuantum quantumScope(
                Sm3dlNativeGame::NativeLoadBoost::kNative60HzActiveDrawBlockBudget);
            Sm3dlNativeGame::ScopedNativeSecondaryBlockQuantum secondaryScope(
                idleNative60Hz
                    ? Sm3dlNativeGame::NativeLoadBoost::kNative60HzActiveDrawBlockBudget
                    : 0U);
            idleResult = RunUntilGuestWait(
                process,
                Sm3dlNativeGame::NativeLoadBoost::kNative60HzActiveDrawBlockBudget,
                idleGxAttention, &boostStop);
          }
          const double sliceSec = FastSecondsSince(sliceStart);
          phaseTiming.GuestSeconds += sliceSec;
          phaseTiming.PicaSubmitBoostSeconds += sliceSec;
          RequireRunnableGuest(idleResult);
          ranIdleBoost = true;
          if (idleResult.Kind !=
                  Sm3dlNativeGame::NativeA32ProcessRunKind::Yielded ||
              !idleThreadsReady() ||
              (idleGxAttention != nullptr &&
               idleGxAttention->load(std::memory_order_acquire))) {
            break;
          }
        }
        if (ranIdleBoost) {
          loadBoost.RecordPostPresentBoost(idleThreadsReady());
        }
      }
      const auto nowAfterBoost = std::chrono::steady_clock::now();
      bool abortedMidSleep = false;
      const auto drainAndAdjustMidSleep =
          [&](std::chrono::steady_clock::time_point now) -> bool {
        const auto summary = gRenderHeadroomQueue.Drain(inputFrameDelay);
        if (!summary.DrainedAny) {
          return false;
        }
        const double refreshedStage1Ms =
            inputFrameDelay.Stage1DelayMs(predictedDelayBucket);
        const double refreshedTotalMs =
            inputFrameDelay.DelayMs(predictedDelayBucket);
        if (summary.AnyUrgentSleepAbort) {
          plannedStage1DelayMs = refreshedStage1Ms;
          plannedStage2DelayMs =
              std::max(0.0, refreshedTotalMs - refreshedStage1Ms);
          wakeDeadline = std::min(wakeDeadline, now);
          abortedMidSleep = true;
          return true;
        }
        if (refreshedTotalMs + 0.05 < plannedTotalDelayMs) {
          plannedStage1DelayMs = refreshedStage1Ms;
          plannedStage2DelayMs =
              std::max(0.0, refreshedTotalMs - refreshedStage1Ms);
          const double refreshedSleepMs =
              std::max(0.0, refreshedTotalMs - startOffsetPastBoundaryMs);
          wakeDeadline = std::min(
              wakeDeadline,
              sleepStart +
                  std::chrono::microseconds(
                      static_cast<int64_t>(refreshedSleepMs * 1000.0)));
          abortedMidSleep = true;
          return true;
        }
        return false;
      };
      if (checkStage2MidSleep && nowAfterBoost < wakeDeadline) {
        auto cursor = nowAfterBoost;
        while (cursor < midSleepCheckAt && cursor < wakeDeadline) {
          if (gRenderHeadroomQueue.HasPending() &&
              drainAndAdjustMidSleep(cursor)) {
            break;
          }
          const auto stepTarget =
              std::min(midSleepCheckAt, cursor + std::chrono::milliseconds(2));
          std::this_thread::sleep_until(stepTarget);
          cursor = std::chrono::steady_clock::now();
        }
        if (cursor < wakeDeadline) {
          (void)drainAndAdjustMidSleep(cursor);
        }
      }
      auto nowBeforeFinalSleep = std::chrono::steady_clock::now();
      if (checkHeadroomMidSleep && gRenderHeadroomQueue.HasPending() &&
          nowBeforeFinalSleep < wakeDeadline) {
        (void)drainAndAdjustMidSleep(nowBeforeFinalSleep);
        nowBeforeFinalSleep = std::chrono::steady_clock::now();
      }
      if (nowBeforeFinalSleep < wakeDeadline) {
#if defined(__SWITCH__)
        constexpr auto kInputDelaySpinWindow = std::chrono::microseconds(250);
#else
        constexpr auto kInputDelaySpinWindow = std::chrono::microseconds(500);
#endif
        if (checkHeadroomMidSleep) {
          auto cursor = nowBeforeFinalSleep;
          for (;;) {
            const auto sleepTarget = wakeDeadline - kInputDelaySpinWindow;
            if (cursor >= sleepTarget) {
              break;
            }
            if (gRenderHeadroomQueue.HasPending() &&
                drainAndAdjustMidSleep(cursor)) {
              cursor = std::chrono::steady_clock::now();
              if (cursor >= wakeDeadline) {
                break;
              }
              continue;
            }
            const auto stepTarget =
                std::min(sleepTarget, cursor + std::chrono::milliseconds(2));
            std::this_thread::sleep_until(stepTarget);
            cursor = std::chrono::steady_clock::now();
          }
        } else {
          const auto sleepTarget = wakeDeadline - kInputDelaySpinWindow;
          if (nowBeforeFinalSleep < sleepTarget) {
            std::this_thread::sleep_until(sleepTarget);
          }
        }
        while (std::chrono::steady_clock::now() < wakeDeadline) {
#if defined(__aarch64__)
          asm volatile("yield" ::: "memory");
#else
          std::this_thread::yield();
#endif
        }
      }
      actualSleptDelayMs = std::max(
          0.0,
          std::chrono::duration<double, std::milli>(
              std::chrono::steady_clock::now() - sleepStart)
              .count());
      if (abortedMidSleep && hadPlannedStage2) {
        plannedStage2DelayMs = std::max(
            plannedStage2DelayMs,
            std::max(0.0, (startOffsetPastBoundaryMs + actualSleptDelayMs) -
                              initialStage1DelayMs));
      }
    }
  }
  const double effectiveDelayFromBoundaryMs =
      startOffsetPastBoundaryMs + actualSleptDelayMs;
  const double expectedCrossBoundaryMs =
      std::max(plannedStage2DelayMs,
               gFrameDelayState.LastPassCrossBoundaryActive
                   ? std::max(0.0, startOffsetPastBoundaryMs - plannedStage1DelayMs)
                   : 0.0);
  inputFrameDelayTotalMs += actualSleptDelayMs;
  gFrameDelayState.PrevHostFrameInputDelayMs = actualSleptDelayMs;
  gFrameDelayState.PrevHostFrameDelayCapMs =
      inputFrameDelay.ActiveTotalCapMsForBucket(predictedDelayBucket);
  gFrameDelayState.PrevHostFramePassBusyHighWaterMs =
      inputFrameDelay.PassBusyHighWaterMs(predictedDelayBucket);
  const auto inputPhaseStart = std::chrono::steady_clock::now();
  auto stepPollTime = inputPhaseStart;
  CurrentStepPollTime() = stepPollTime;
  // F5 saves the game moment and F8 loads the last state; with Shift, the
  // settings are saved beside it / applied from it.
  const bool quickSaveKeyDown = window.IsKeyDown(Ship::KbScancode::LUS_KB_F5);
  const bool quickLoadKeyDown = window.IsKeyDown(Ship::KbScancode::LUS_KB_F8);
  const bool shiftDown = window.IsKeyDown(Ship::KbScancode::LUS_KB_SHIFT) ||
                         window.IsKeyDown(Ship::KbScancode::LUS_KB_RSHIFT);
  if (quickLoadKeyDown && !quickLoadKeyWasDown) {
    savestateLibrary->Request(
        {Sm3dlNativeGame::SavestateRequestKind::Load, shiftDown, {}});
  } else if (quickSaveKeyDown && !quickSaveKeyWasDown) {
    savestateLibrary->Request(
        {Sm3dlNativeGame::SavestateRequestKind::Save, shiftDown, {}});
  }
  quickSaveKeyWasDown = quickSaveKeyDown;
  quickLoadKeyWasDown = quickLoadKeyDown;
  const bool pictureInPictureKeyDown =
      window.IsKeyDown(Ship::KbScancode::LUS_KB_F7);
  if (pictureInPictureKeyDown && !bottomScreenPictureInPictureKeyWasDown) {
    bottomScreenPictureInPictureVisible = !bottomScreenPictureInPictureVisible;
    bottomScreenManualToggled = true;
    bottomScreenOverlayTabs.Reset();
    bottomScreenCursorActive = false;
  }
  bottomScreenPictureInPictureKeyWasDown = pictureInPictureKeyDown;
  picaCompositionDomain =
      Sm3dlNativeGame::Sm3dlPicaCompositionDomain::Unknown;
  Sm3dlNativeGame::NativeAimProfileTransform aimProfileTransform;
  aimProfileTransform.RightStickInvertX =
      Sm3dlNativeGame::SettingsMenuRuntime::InvertCameraX();
  aimProfileTransform.RightStickInvertY =
      Sm3dlNativeGame::SettingsMenuRuntime::InvertCameraY();
  const bool hostGuiVisible =
      gui->GetMenuOrMenubarVisible() || gui->GetAnyGuiWindowVisible();
  // A click/touch on a generic title's lower-screen overlay or PiP is its touch.
  const auto ovPreInput = computeOverlayVisibility();
  const auto &activeCornerSpecPre =
      ovPreInput.AutoCornerCardActive && ovPreInput.AutoModeRule != nullptr
          ? ovPreInput.AutoModeRule->CardSpec
          : titleProfile.CornerMinimap;
  const bool cornerTopRight =
      ovPreInput.AutoCornerCardActive
          ? !activeCornerSpecPre.CornerBottomRight
          : (titleProfile.BottomScreenCornerTopRight ||
             !activeCornerSpecPre.CornerBottomRight);
  const bool lowerScreenPictureInPicture =
      ovPreInput.ModalOpen || ovPreInput.CornerVisible;
  const bool lowerScreenCenteredOverlay = ovPreInput.ModalOpen;
  const auto *modalCropSpecPre =
      (lowerScreenCenteredOverlay && ovPreInput.AutoModalActive &&
       ovPreInput.AutoModeRule != nullptr &&
       ovPreInput.AutoModeRule->CardSpec.HasCrop())
          ? &ovPreInput.AutoModeRule->CardSpec
          : nullptr;
  const auto &inputCropSpecPre =
      modalCropSpecPre != nullptr ? *modalCropSpecPre : activeCornerSpecPre;
  const bool useCornerCropForInput =
      modalCropSpecPre != nullptr ||
      (!lowerScreenCenteredOverlay && activeCornerSpecPre.HasCrop());
  const bool sidePanelDockedPre =
      widescreenFilterStorage.has_value() && widescreenFilterStorage->UpperModalPanelActive();
  const auto activeOverlayLayoutPre =
      Sm3dlNativeGame::ResolveActiveOverlayLayout(
          titleProfile, bottomScreenOverlayTabs, ovPreInput.BootPhase,
          ovPreInput.AutoModeRule, sidePanelDockedPre);
  // One screen: the whole upper image takes touches for the lower screen.
  const bool singleScreenTouch = static_cast<bool>(singleScreenTouchMapper);
  Sm3dlNativeGame::SettingsMenuRuntime::BeginHostFrame(runFrameCount);
  // Track persistent VirtualMotion composition only while the guest actively
  // enables the HID gyroscope for scope/aiming overlays (binoculars, cannons,
  // gyro puzzles). Some titles enable HID gyro for the entire stage; keeping
  // composition active outside scope overlays would let regular right-stick
  // camera turns (or a sleep/resume discontinuity) twist SensorToVirtual and
  // invert horizontal gyro upon entering binoculars.
  const bool scopeOverlayActive =
      !singleScreenComposerStorage.has_value() ||
      singleScreenComposerStorage->ScopeOverlayShown();
  nativeControlPollingState.ScopeAimActive =
      singleScreenComposerStorage.has_value() &&
      singleScreenComposerStorage->ScopeOverlayShown();
  const bool guestMotionActive =
      !resetFpsCounterAfterResume && scopeOverlayActive &&
      hostServicesStorage && hostServicesStorage->HidGyroscopeEnabled();
  auto physicalInputFrame =
      PollNativeA32Input(window,
                         lowerScreenPictureInPicture || singleScreenTouch,
                         hostGuiVisible,
                         *controlConfigRuntime, aimProfileTransform,
                         presentationElapsedSeconds,
                         guestRefreshesDue != 0U,
                         nativeControlPollingState,
                         WidescreenMenuCornersActive(),
                         lowerScreenPictureInPicture,
                         singleScreenTouch ? &singleScreenTouchMapper : nullptr,
                         lowerScreenCenteredOverlay,
                         guestMotionActive,
                         cornerTopRight,
                         lowerScreenCenteredOverlay ? 0.0F : activeCornerSpecPre.HeightFraction,
                         useCornerCropForInput ? static_cast<float>(inputCropSpecPre.CropLeft) : 0.0F,
                         useCornerCropForInput ? static_cast<float>(inputCropSpecPre.CropTop) : 0.0F,
                         useCornerCropForInput ? static_cast<float>(inputCropSpecPre.CropRight) : 0.0F,
                         useCornerCropForInput ? static_cast<float>(inputCropSpecPre.CropBottom) : 0.0F,
                         lowerScreenCenteredOverlay ? &activeOverlayLayoutPre : nullptr,
                         upperScreenLogicalW,
                         upperScreenLogicalH);
  if (guestRefreshesDue == 0U && singleScreenComposerStorage.has_value() &&
      !hostGuiVisible && !Sm3dlNativeGame::SettingsMenuRuntime::HoldsInput()) {
    const auto touchScene = singleScreenComposerStorage->Scene();
    if (touchScene == Sm3dlNativeGame::CtrSingleScreenScene::FileSelect ||
        touchScene == Sm3dlNativeGame::CtrSingleScreenScene::FileInfo ||
        touchScene == Sm3dlNativeGame::CtrSingleScreenScene::PhotoAlbumMenu) {
      if (touchScene == Sm3dlNativeGame::CtrSingleScreenScene::FileSelect ||
          touchScene == Sm3dlNativeGame::CtrSingleScreenScene::FileInfo) {
        const auto touchPlaced = singleScreenComposerStorage->LastPlacedElements();
        (void)dockedTouchNav.SyncPhysicalTouch(
            touchScene, touchPlaced,
            singleScreenComposerStorage->WidescreenFactor(),
            physicalInputFrame.Hid.TouchPressed,
            physicalInputFrame.Hid.TouchX,
            physicalInputFrame.Hid.TouchY);
        singleScreenComposerStorage->SetSuppressFileSelectCursor(
            dockedTouchNav.ShouldSuppressFileSelectCursor());
      }
      dockedTouchNav.ObserveInterpolatedInput(
          touchScene, physicalInputFrame,
          static_cast<float>(presentationElapsedSeconds));
    }
  }
  if (auto miiResult = Sm3dlNativeGame::SettingsMenuRuntime::ConsumeMiiPickerResult();
      miiResult.has_value() && hostServicesStorage.has_value()) {
    hostServicesStorage->CompleteMiiSelector(
        miiResult->Cancelled,
        miiResult->Cancelled ? nullptr : &miiResult->Cfsd);
  }
#if defined(__SWITCH__)
  if (Sm3dlNativeGame::SettingsMenuRuntime::ConsumeMiiEditorRequest()) {
    const bool wasAudioSuspended = Sm3dlNativeGame::HostAudioSuspended();
    Sm3dlNativeGame::SetHostAudioSuspended(true);
    if (hostAudioStream != nullptr) {
      hostAudioStream->Pump();
    }
    StarboardCtr::HdRumble::SilenceForBlockingIo();
    StarboardCtr::HdRumble::SetPaused(true);
    renderStream.Drain();
    if (audioPlayer != nullptr && audioPlayer->IsInitialized()) {
      const bool hadQueuedAudio = audioPlayer->Buffered() > 0;
      const auto drainStart = std::chrono::steady_clock::now();
      while (audioPlayer->Buffered() > 0 &&
             std::chrono::steady_clock::now() - drainStart <
                 std::chrono::milliseconds(140)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
      }
      if (hadQueuedAudio) {
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
      }
    } else {
      std::this_thread::sleep_for(std::chrono::milliseconds(45));
    }
    (void)StarboardCtr::MiiBridge::LaunchSwitchMiiEditor();
    Sm3dlNativeGame::SettingsMenuRuntime::RefreshMiiRows();
    (void)StarboardCtr::MiiBridge::SyncKnownDatabaseFile();
    StarboardCtr::HdRumble::NotifySwitchResume();
    StarboardCtr::HdRumble::SetPaused(
        Sm3dlNativeGame::SettingsMenuRuntime::HoldsGame());
    Sm3dlNativeGame::SetHostAudioSuspended(wasAudioSuspended);
    pairCadence.Reset();
    previousHostFrameCost.Valid = false;
    gFrameDelayState.ResetDiscontinuity();
    Sm3dlNativeGame::SharedHidEdgeCaptureRuntime().Reset(0U);
    lastPresentationTime = std::chrono::steady_clock::now();
    resetFpsCounterAfterResume = true;
    renderStream.Submit([&] {
      realtimePacer.ResetDeadline();
      ResetRenderHeadroomTiming();
      vsyncClock.ResetAcquire();
      cadenceGovernor.ResetAfterDiscontinuity();
      latestGamePairP90Ms.store(0.0, std::memory_order_relaxed);
    });
  }
#endif
  bool titleOverlayToggleLowerScreen = false;
  if (titleNativeOverlay.Enabled()) {
    const auto overlayPad =
        inputTimeline.Enabled()
            ? inputTimeline.Sample(frameCount, runFrameCount).Hid
            : physicalInputFrame.Hid;
    StarboardCtr::TitleOverlayInput overlayInput{};
    overlayInput.Held = StarboardCtr::TitleOverlayButtonsFromGuestPad(
        overlayPad.Buttons, overlayPad.CirclePadX, overlayPad.CirclePadY);
    const uint32_t overlayDpadHeld =
        StarboardCtr::TitleOverlayButtonsFromGuestPad(overlayPad.Buttons, 0, 0) &
        StarboardCtr::TitleOverlayButton::Directions;
    overlayInput.DpadHeld = overlayDpadHeld;
    overlayInput.DpadPressed = overlayDpadHeld & ~titleOverlayPrevDpadHeld;
    // What the guest pad itself still holds (a tap can outlast the finger):
    // a swallowed button stays swallowed until both have let go.
    const uint32_t overlayGuestHeld = overlayInput.Held;
    overlayInput.GuestPadValid = true;
    overlayInput.GuestHeld = overlayGuestHeld;
    overlayInput.GuestPressed = overlayGuestHeld & ~titleOverlayPrevGuestHeld;
    if (controlConfigRuntime != nullptr) {
      const auto& bindings = controlConfigRuntime->Snapshot().Config.Bindings;
      const auto glyphFor = [&](Sm3dlNativeGame::NativeControlAction action,
                                uint32_t fallback) noexcept -> uint32_t {
        namespace B = StarboardCtr::TitleOverlayButton;
        const size_t idx = static_cast<size_t>(action);
        if (idx >= bindings.size()) {
          return fallback;
        }
        switch (bindings[idx].Gamepad) {
        case Sm3dlNativeGame::NativeGamepadButton::A: return B::A;
        case Sm3dlNativeGame::NativeGamepadButton::B: return B::B;
        case Sm3dlNativeGame::NativeGamepadButton::X: return B::X;
        case Sm3dlNativeGame::NativeGamepadButton::Y: return B::Y;
        case Sm3dlNativeGame::NativeGamepadButton::LeftShoulder: return B::L;
        case Sm3dlNativeGame::NativeGamepadButton::RightShoulder: return B::R;
        case Sm3dlNativeGame::NativeGamepadButton::LeftTrigger: return B::ZL;
        case Sm3dlNativeGame::NativeGamepadButton::RightTrigger: return B::ZR;
        case Sm3dlNativeGame::NativeGamepadButton::Start: return B::Plus;
        case Sm3dlNativeGame::NativeGamepadButton::Back: return B::Minus;
        case Sm3dlNativeGame::NativeGamepadButton::LeftStick: return B::L3;
        case Sm3dlNativeGame::NativeGamepadButton::RightStick: return B::R3;
        case Sm3dlNativeGame::NativeGamepadButton::DpadUp: return B::Up;
        case Sm3dlNativeGame::NativeGamepadButton::DpadDown: return B::Down;
        case Sm3dlNativeGame::NativeGamepadButton::DpadLeft: return B::Left;
        case Sm3dlNativeGame::NativeGamepadButton::DpadRight: return B::Right;
        default: return fallback;
        }
      };
      overlayInput.GlyphForGuestL = glyphFor(Sm3dlNativeGame::NativeControlAction::L, StarboardCtr::TitleOverlayButton::L);
      overlayInput.GlyphForGuestR = glyphFor(Sm3dlNativeGame::NativeControlAction::R, StarboardCtr::TitleOverlayButton::R);
      overlayInput.GlyphForGuestZl = glyphFor(Sm3dlNativeGame::NativeControlAction::Zl, StarboardCtr::TitleOverlayButton::ZL);
      overlayInput.GlyphForGuestZr = glyphFor(Sm3dlNativeGame::NativeControlAction::Zr, StarboardCtr::TitleOverlayButton::ZR);
    }
    if (!inputTimeline.Enabled() && nativeControlPollingState.HostPadButtonsValid) {
      overlayInput.Held = StarboardCtr::TitleOverlayButtonsWithHostPad(
          overlayInput.Held, nativeControlPollingState.HostPadButtons);
    }
    overlayInput.Pressed = overlayInput.Held & ~titleOverlayPrevHeld;
    overlayInput.Seconds = titleOverlaySeconds;
    overlayInput.Repeated = titleOverlayRepeat.Update(
        overlayInput.Held, overlayInput.Pressed, overlayInput.Seconds);
    overlayInput.Blocked =
        hostGuiVisible || Sm3dlNativeGame::SettingsMenuRuntime::HoldsInput() ||
        !preparationScreen.Done();
    overlayInput.DialogVisible =
        widescreenFilterStorage.has_value() &&
        (widescreenFilterStorage->UpperBottomDialogActive() ||
         widescreenFilterStorage->UpperTopDialogActive() ||
         widescreenFilterStorage->UpperCenterModalActive());
    overlayInput.LowerScreenShown = ovPreInput.ModalOpen || ovPreInput.AutoModalActive;
    overlayInput.LowerHudPresent =
        (!widescreenFilterStorage.has_value() || !titleProfile.HasLowerHudRegions())
            ? true
            : widescreenFilterStorage->LowerHudPresent();
    overlayInput.SettingsMenuOpen =
        Sm3dlNativeGame::SettingsMenuRuntime::IsOpen();
    overlayInput.HideHud = userHideHudNow;
    overlayInput.ScopeHudHideProgress =
        singleScreenComposerStorage.has_value()
            ? singleScreenComposerStorage->ScopeHudHideProgress()
            : 0.0F;
    overlayInput.UpperFadeAlpha =
        singleScreenComposerStorage.has_value()
            ? singleScreenComposerStorage->UpperFadeAlpha()
            : (widescreenFilterStorage.has_value()
                   ? widescreenFilterStorage->UpperFadeAlpha()
                   : 0.0F);
    if (singleScreenComposerStorage.has_value()) {
      const auto livesSlot = singleScreenComposerStorage->PublishedLivesPrimaryIconSlot();
      overlayInput.LivesIconValid = livesSlot.Valid;
      overlayInput.LivesIconRightFrac = livesSlot.RightFrac;
      overlayInput.LivesIconCenterYFrac = livesSlot.CenterYFrac;
      overlayInput.LivesIconHeightFrac = livesSlot.HeightFrac;
    }
    overlayInput.HudScale = Sm3dlNativeGame::SettingsMenuRuntime::HudScale();
    if (widescreenFilterStorage.has_value()) {
      std::array<Sm3dlNativeGame::CtrTitleProfile::LowerProbeQuad,
                 StarboardCtr::TitleOverlayInput::kMaxLowerMarks> probeQuads{};
      const size_t probeQuadCount = widescreenFilterStorage->LowerProbeQuads(probeQuads);
      for (size_t i = 0U; i < probeQuadCount; ++i) {
        overlayInput.LowerMarks[i] = {probeQuads[i].Probe, probeQuads[i].Left, probeQuads[i].Top,
                                      probeQuads[i].Right, probeQuads[i].Bottom};
      }
      overlayInput.LowerMarkCount = static_cast<uint8_t>(probeQuadCount);
      overlayInput.UpperProbeMask = widescreenFilterStorage->LastUpperProbeMask();
      overlayInput.LowerHudMatchedMask = widescreenFilterStorage->LastMatchedLowerHudMask();
      overlayInput.LowerHudComposedActive = widescreenFilterStorage->LastLowerHudComposedActive();
      const auto popup = widescreenFilterStorage->LastLowerPopupBounds();
      overlayInput.LowerPopupActive = popup.Active;
      overlayInput.LowerPopupSrcLeft = popup.SrcLeft;
      overlayInput.LowerPopupSrcTop = popup.SrcTop;
      overlayInput.LowerPopupSrcRight = popup.SrcRight;
      overlayInput.LowerPopupSrcBottom = popup.SrcBottom;
      overlayInput.LowerPopupDstLeft = popup.DstLeft;
      overlayInput.LowerPopupDstTop = popup.DstTop;
      overlayInput.LowerPopupDstRight = popup.DstRight;
      overlayInput.LowerPopupDstBottom = popup.DstBottom;
    }
    overlayInput.StickX = StarboardCtr::TitleOverlayStickFromCirclePad(overlayPad.CirclePadX);
    overlayInput.StickY = StarboardCtr::TitleOverlayStickFromCirclePad(overlayPad.CirclePadY);
    if (!inputTimeline.Enabled()) {
      overlayInput.PointerDown = nativeControlPollingState.HostPointerDown;
      overlayInput.PointerX = nativeControlPollingState.HostPointerX;
      overlayInput.PointerY = nativeControlPollingState.HostPointerY;
    }
    titleOverlayPrevHeld = overlayInput.Held;
    titleOverlayPrevGuestHeld = overlayGuestHeld;
    titleOverlayPrevDpadHeld = overlayDpadHeld;
    const auto overlayResult = titleNativeOverlay.HandleInput(overlayInput);
    titleOverlayLastResult = overlayResult;
    Fast::SetDeko3dOpaqueBlackoutActive(
        lastFrameOpaqueBlackout || titleOverlayLastResult.OpaqueFullscreen);
    if (overlayResult.SoundEffect != StarboardCtr::UiSfxEvent::None) {
      StarboardCtr::TriggerUiSfx(overlayResult.SoundEffect);
    }
    if (!overlayResult.SettingKey.empty()) {
      (void)Sm3dlNativeGame::SettingsMenuRuntime::SetTitleSetting(
          overlayResult.SettingKey, overlayResult.SettingValue);
    }
    if (overlayResult.OpenSettingsMenu) {
      Sm3dlNativeGame::SettingsMenuRuntime::RequestOpen();
    }
    titleOverlayHoldsGuest = overlayResult.HoldsGuest ||
                             (overlayResult.OpenSettingsMenu &&
                              !overlayResult.NativeWorldPauseActive);
    titleOverlayNativeWorldPause = overlayResult.NativeWorldPauseActive;
    titleOverlayActiveForMarkers.store(titleOverlayHoldsGuest, std::memory_order_relaxed);
    titleOverlayToggleLowerScreen = overlayResult.ToggleLowerScreen;
    titleOverlaySwallowLatch.Release(overlayResult.ReleaseButtons);
    titleOverlaySwallowHidMask = StarboardCtr::GuestPadMaskFromTitleOverlayButtons(
        titleOverlaySwallowLatch.Update(overlayInput.Held | overlayGuestHeld, overlayResult.SwallowButtons));
    physicalInputFrame.Hid.Buttons &= ~titleOverlaySwallowHidMask;
    if (overlayResult.SwallowSticks) {
      physicalInputFrame.Hid.CirclePadX = 0;
      physicalInputFrame.Hid.CirclePadY = 0;
      physicalInputFrame.CStick = {};
    }
    const auto overlayTouch = StarboardCtr::ApplyTitleOverlayGuestTouch(
        overlayResult, physicalInputFrame.Hid.TouchPressed,
        physicalInputFrame.Hid.TouchX, physicalInputFrame.Hid.TouchY);
    physicalInputFrame.Hid.TouchPressed = overlayTouch.Pressed;
    physicalInputFrame.Hid.TouchX = overlayTouch.X;
    physicalInputFrame.Hid.TouchY = overlayTouch.Y;
    if (widescreenFilterStorage.has_value()) {
      widescreenFilterStorage->SetLowerPopupTransformSuppressed(
          overlayResult.SuppressLowerPopupTransform);
      widescreenFilterStorage->SetLowerHudSuppressed(
          overlayResult.SuppressLowerHud);
      std::array<Sm3dlNativeGame::CtrWidescreenFilter::LowerMenuLiftSpec,
                 Sm3dlNativeGame::CtrWidescreenFilter::kMaxLowerMenuLifts>
          menuLifts{};
      size_t menuLiftCount = 0U;
      for (const auto &srcLift : overlayResult.LowerMenuLifts) {
        if (!srcLift.Valid() || menuLiftCount >= menuLifts.size()) {
          continue;
        }
        auto &dst = menuLifts[menuLiftCount++];
        dst.Active = srcLift.Active;
        dst.SrcLeft = srcLift.SrcLeft;
        dst.SrcTop = srcLift.SrcTop;
        dst.SrcRight = srcLift.SrcRight;
        dst.SrcBottom = srcLift.SrcBottom;
        dst.MinDrawWidth = srcLift.MinDrawWidth;
        dst.MinDrawHeight = srcLift.MinDrawHeight;
        dst.MaxDrawWidth = srcLift.MaxDrawWidth;
        dst.MaxDrawHeight = srcLift.MaxDrawHeight;
        dst.AnchorX = srcLift.AnchorX;
        dst.AnchorY = srcLift.AnchorY;
        dst.TargetX = srcLift.TargetX;
        dst.TargetY = srcLift.TargetY;
        dst.Scale = srcLift.Scale;
        dst.WideSide = srcLift.WideSide;
        dst.ClipToSourceRegion = srcLift.ClipToSourceRegion;
        dst.ClipLeft = srcLift.ClipLeft;
        dst.ClipTop = srcLift.ClipTop;
        dst.ClipRight = srcLift.ClipRight;
        dst.ClipBottom = srcLift.ClipBottom;
        dst.RequiredTextureWidth = srcLift.RequiredTextureWidth;
        dst.RequiredTextureHeight = srcLift.RequiredTextureHeight;
        dst.RequireUpper3dScene = srcLift.RequireUpper3dScene;
        dst.HideWithHud = srcLift.HideWithHud;
        dst.ApplyHudScale = srcLift.ApplyHudScale;
        dst.CountsForHudPresence = srcLift.CountsForHudPresence;
      }
      widescreenFilterStorage->SetLowerMenuLifts(menuLifts.data(), menuLiftCount);
      if (overlayResult.SuppressSubtitleStrip) {
        widescreenFilterStorage->SetLowerSubtitleComposeEnabled(false);
      }
      widescreenFilterStorage->SetLastLowerTouch(
          physicalInputFrame.Hid.TouchPressed,
          static_cast<float>(physicalInputFrame.Hid.TouchX),
          static_cast<float>(physicalInputFrame.Hid.TouchY));
    }
  } else {
    titleOverlayLastResult = {};
    if (widescreenFilterStorage.has_value()) {
      widescreenFilterStorage->SetLowerMenuLifts(nullptr, 0U);
    }
    Fast::SetDeko3dOpaqueBlackoutActive(lastFrameOpaqueBlackout);
  }
  const auto &cutsceneSkipProvider = StarboardCtr::GetTitleHooks().CutsceneSkip;
  if (cutsceneSkipProvider.Enabled()) {
    const bool cutsceneSkipSuppressed =
        !preparationScreen.Done() || hostGuiVisible ||
        Sm3dlNativeGame::SettingsMenuRuntime::IsOpen() ||
        Sm3dlNativeGame::SettingsMenuRuntime::HoldsInput() ||
        Sm3dlNativeGame::SettingsMenuRuntime::MiiPickerOpen() ||
        titleOverlayHoldsGuest || ovPreInput.ModalOpen;
    const uint32_t cutsceneStartMask =
        Sm3dlNativeGame::NativeA32HidButtonMask(Sm3dlNativeGame::NativeA32HidButton::Start);
    const auto cutscenePad =
        inputTimeline.Enabled()
            ? inputTimeline.Sample(frameCount, runFrameCount).Hid
            : physicalInputFrame.Hid;
    const bool hasHostPad =
        !inputTimeline.Enabled() && nativeControlPollingState.HostPadButtonsValid;
    const uint16_t hostPadBits =
        hasHostPad ? nativeControlPollingState.HostPadButtons : uint16_t{0U};
    const bool lrShortcutHeld =
        hasHostPad &&
        Sm3dlNativeGame::SettingsMenuRuntime::MenuShortcutUsesLRStartSelect() &&
        ((hostPadBits & (StarboardCtr::TitleOverlayHostPad::L |
                         StarboardCtr::TitleOverlayHostPad::R)) ==
         (StarboardCtr::TitleOverlayHostPad::L | StarboardCtr::TitleOverlayHostPad::R));
    const bool rawPlusHeld =
        ((hostPadBits & StarboardCtr::TitleOverlayHostPad::Plus) != 0U) ||
        ((cutscenePad.Buttons & cutsceneStartMask) != 0U);
    const uint32_t cutsceneRevealMask =
        Sm3dlNativeGame::NativeA32HidButtonMask(Sm3dlNativeGame::NativeA32HidButton::A) |
        Sm3dlNativeGame::NativeA32HidButtonMask(Sm3dlNativeGame::NativeA32HidButton::B);
    const bool rawRevealFaceDown =
        ((hostPadBits & (StarboardCtr::TitleOverlayHostPad::A |
                         StarboardCtr::TitleOverlayHostPad::B)) != 0U) ||
        ((cutscenePad.Buttons & cutsceneRevealMask) != 0U);
    static thread_local bool cutsceneSkipPrevRevealFaceDown = false;
    const bool revealHintRisingEdge =
        !cutsceneSkipSuppressed && !lrShortcutHeld && rawRevealFaceDown &&
        !cutsceneSkipPrevRevealFaceDown;
    cutsceneSkipPrevRevealFaceDown = rawRevealFaceDown;
    const bool pointerDown =
        !inputTimeline.Enabled() && nativeControlPollingState.HostPointerDown;
    const bool pointerPressed = pointerDown && !cutsceneSkipPrevPointerDown;
    cutsceneSkipPrevPointerDown = pointerDown;
    bool tappedSkipPill = false;
    if (!cutsceneSkipSuppressed && pointerPressed && cutsceneSkipState.Visible &&
        cutsceneSkipState.Mode == StarboardCtr::CutsceneSkipTriggerMode::PressPlus) {
      const auto pillLayout =
          Sm3dlNativeGame::SettingsMenuRuntime::LastCutsceneSkipPillLayout();
      tappedSkipPill = pillLayout.ContainsPoint(
          nativeControlPollingState.HostPointerX * static_cast<float>(width),
          nativeControlPollingState.HostPointerY * static_cast<float>(height));
      if (tappedSkipPill) {
        physicalInputFrame.Hid.TouchPressed = false;
      }
    }
    StarboardCtr::CutsceneSkipFrameInput skipInput{};
    skipInput.Seconds = titleOverlaySeconds;
    skipInput.Suppressed = cutsceneSkipSuppressed;
    skipInput.PlusHeld = rawPlusHeld && !lrShortcutHeld;
    skipInput.PointerTapped = tappedSkipPill;
    skipInput.RevealHintPressed = revealHintRisingEdge;
    cutsceneSkipState = cutsceneSkipController.Step(cutsceneSkipProvider, skipInput);
    if (cutsceneSkipState.TriggerAcceptedThisFrame) {
      StarboardCtr::TriggerUiSfx(StarboardCtr::UiSfxEvent::Confirm);
    }
    StarboardCtr::ApplyCutsceneSkipInputMask(
        physicalInputFrame.Hid.Buttons, cutsceneStartMask, cutsceneSkipState);
  } else {
    cutsceneSkipState = {};
    cutsceneSkipPrevPointerDown = false;
  }
  const bool hideHudPostInput = userHideHudNow || titleOverlayLastResult.HideHud;
  if (singleScreenComposerStorage.has_value()) {
    singleScreenComposerStorage->SetHideHud(hideHudPostInput);
    singleScreenComposerStorage->SetLivesSecondaryIconShift(
        titleOverlayLastResult.CourseLivesValueOffsetX);
  }
  if (widescreenFilterStorage.has_value()) {
    const auto ovOverlay = computeOverlayVisibility();
    widescreenFilterStorage->SetHideHud(hideHudPostInput && !ovOverlay.ModalOpen);
    widescreenFilterStorage->SetUpperHudRegionOffsetY(
        titleOverlayLastResult.UpperHudRegionOffsetY);
    if (hideHudPostInput) {
      widescreenFilterStorage->SetLowerHudComposeEnabled(false);
    }
  }
  bottomScreenOverlayInputActive = false;
  bottomScreenOverlayModalOpen = false;
  bottomScreenOverlayConsumeB = false;
  bottomScreenOverlaySyntheticTouch = false;
  if (hostGuiVisible || Sm3dlNativeGame::SettingsMenuRuntime::HoldsInput() ||
      dockedTouchNav.ShouldSuppressFileSelectCursor()) {
    bottomScreenCursorActive = false;
  }
  if (titleProfile.BottomScreenPictureInPicture &&
      titleProfile.BottomScreenCenteredOverlay &&
      !hostGuiVisible &&
      !Sm3dlNativeGame::SettingsMenuRuntime::HoldsInput()) {
    bottomScreenOverlayInputActive = true;
    constexpr uint32_t kPadBackBit = 1U << 4U;
    constexpr uint32_t kPadR3Bit = 1U << 8U;
    constexpr uint32_t kPadZlBit = 1U << 30U;
    constexpr uint32_t kPadZrBit = 1U << 31U;
    const uint32_t padBtns = nativeControlPollingState.PreviousControllerButtons;
    const uint32_t effectiveHidButtons =
        inputTimeline.Enabled()
            ? inputTimeline.Sample(frameCount, runFrameCount).Hid.Buttons
            : physicalInputFrame.Hid.Buttons;
    const uint32_t selectMask =
        Sm3dlNativeGame::NativeA32HidButtonMask(Sm3dlNativeGame::NativeA32HidButton::Select);
    const uint32_t zlMask =
        Sm3dlNativeGame::NativeA32HidButtonMask(Sm3dlNativeGame::NativeA32HidButton::Zl);
    const uint32_t zrMask =
        Sm3dlNativeGame::NativeA32HidButtonMask(Sm3dlNativeGame::NativeA32HidButton::Zr);
    const uint32_t bMask =
        Sm3dlNativeGame::NativeA32HidButtonMask(Sm3dlNativeGame::NativeA32HidButton::B);
    const uint32_t startMask =
        Sm3dlNativeGame::NativeA32HidButtonMask(Sm3dlNativeGame::NativeA32HidButton::Start);
    const auto physicalPadButtonRemappedElsewhere =
        [&](Sm3dlNativeGame::NativeGamepadButton padButton,
            Sm3dlNativeGame::NativeControlAction ownAction) noexcept {
          const auto &bindings =
              nativeControlPollingState.CachedEffectiveConfig.Bindings;
          for (size_t idx = 0U; idx < bindings.size(); ++idx) {
            const auto action = static_cast<Sm3dlNativeGame::NativeControlAction>(idx);
            if (action == ownAction) continue;
            if (bindings[idx].Gamepad == padButton) return true;
          }
          return false;
        };
    const bool rawBackAllowed = !physicalPadButtonRemappedElsewhere(
        Sm3dlNativeGame::NativeGamepadButton::Back,
        Sm3dlNativeGame::NativeControlAction::Select);
    const bool rawZlAllowed = !physicalPadButtonRemappedElsewhere(
        Sm3dlNativeGame::NativeGamepadButton::LeftTrigger,
        Sm3dlNativeGame::NativeControlAction::Zl);
    const bool rawZrAllowed = !physicalPadButtonRemappedElsewhere(
        Sm3dlNativeGame::NativeGamepadButton::RightTrigger,
        Sm3dlNativeGame::NativeControlAction::Zr);
    const bool backDown =
        (rawBackAllowed && ((padBtns & kPadBackBit) != 0U)) ||
        ((effectiveHidButtons & selectMask) != 0U);
    const bool zlDown =
        (rawZlAllowed && ((padBtns & kPadZlBit) != 0U)) ||
        ((effectiveHidButtons & zlMask) != 0U);
    const bool zrDown =
        (rawZrAllowed && ((padBtns & kPadZrBit) != 0U)) ||
        ((effectiveHidButtons & zrMask) != 0U);
    const bool bDown = (effectiveHidButtons & bMask) != 0U;
    const bool startDown = (effectiveHidButtons & startMask) != 0U;
    // A title that draws this interface itself (starboard_title_overlay.h)
    // owns these buttons: the lower screen is not opened by hand.
    const bool manualLowerModal = !titleNativeOverlay.Enabled();
    const bool inGameplayModalMode =
        !titleProfile.BottomScreenAutoHideAfterBoot || bottomScreenAutoHiddenAfterBoot;
    bool consumeB = false;
    const bool backOpensBaseModal =
        inGameplayModalMode &&
        (titleProfile.HasLowerHudRegions() ||
         titleProfile.CornerMinimap.HasCrop() ||
         titleProfile.OverlayStyledModalChrome);
    const bool upperDialogBlocksTabOpen =
        widescreenFilterStorage.has_value() &&
        (widescreenFilterStorage->UpperBottomDialogActive() ||
         widescreenFilterStorage->UpperTopDialogActive());
    const bool allowQuickTabTrigger =
        ovPreInput.ModalOpen ||
        (inGameplayModalMode && !upperDialogBlocksTabOpen &&
         (!titleProfile.HasLowerHudRegions() || !widescreenFilterStorage.has_value() ||
          widescreenFilterStorage->LastMatchedLowerHudMask() != 0U));
    bottomScreenOverlayTabs.ApplyRisingEdges(
        !ovPreInput.AutoModalActive &&
            ((manualLowerModal && backDown && !bottomScreenOverlayBackWasDown) ||
             titleOverlayToggleLowerScreen),
        manualLowerModal && !ovPreInput.AutoModalActive && allowQuickTabTrigger &&
            (zlDown && !bottomScreenOverlayZlWasDown),
        manualLowerModal && !ovPreInput.AutoModalActive && allowQuickTabTrigger &&
            (zrDown && !bottomScreenOverlayZrWasDown),
        bDown && !bottomScreenOverlayBWasDown,
        titleProfile.OverlayZlTab,
        titleProfile.OverlayZrTab,
        bottomScreenPictureInPictureVisible,
        bottomScreenCursorActive,
        bottomScreenManualToggled,
        !ovPreInput.UseCenteredLayout,
        titleProfile.OverlayStartOpensModal && inGameplayModalMode && !ovPreInput.AutoModalActive,
        manualLowerModal && startDown && !bottomScreenOverlayStartWasDown,
        titleProfile.HasLowerHudRegions() && inGameplayModalMode && !ovPreInput.AutoModalActive,
        &consumeB,
        backOpensBaseModal);
    bottomScreenOverlayConsumeB = consumeB;
    if (consumeB) {
      physicalInputFrame.Hid.Buttons &= ~bMask;
    }
    bottomScreenOverlayBackWasDown = backDown;
    bottomScreenOverlayZlWasDown = zlDown;
    bottomScreenOverlayZrWasDown = zrDown;
    bottomScreenOverlayBWasDown = bDown;
    bottomScreenOverlayStartWasDown = startDown;

    const auto ovMidInput = computeOverlayVisibility();
    const bool centeredOverlayInteractive = ovMidInput.ModalOpen;
    if (centeredOverlayInteractive) {
      // Real handheld touch/mouse immediately supersedes the virtual cursor.
      if (titleProfile.OverlayDisableVirtualCursor ||
          physicalInputFrame.Hid.TouchPressed ||
          dockedTouchNav.ShouldSuppressFileSelectCursor()) {
        bottomScreenCursorActive = false;
      } else {
        const float rx = nativeControlPollingState.DevPadRightStick[0];
        const float ry = nativeControlPollingState.DevPadRightStick[1];
        // Require a clear deliberate deflection to wake the virtual cursor so
        // slight Joy-Con stick drift never spawns a drifting ring at File Select.
        const float wakeDeadzone = bottomScreenCursorActive ? 0.06F : 0.24F;
        if (std::fabs(rx) > wakeDeadzone || std::fabs(ry) > wakeDeadzone) {
          bottomScreenCursorActive = true;
          const float dt = static_cast<float>(std::clamp(presentationElapsedSeconds, 0.0, 0.05));
          constexpr float kCursorSpeedPxPerSec = 280.0F;
          bottomScreenCursorX = std::clamp(bottomScreenCursorX + rx * kCursorSpeedPxPerSec * dt, 0.0F, 319.0F);
          bottomScreenCursorY = std::clamp(bottomScreenCursorY - ry * kCursorSpeedPxPerSec * dt, 0.0F, 239.0F);
        }
        // D-pad or Left Stick returns control to native button navigation (e.g. File Select).
        const float lx = nativeControlPollingState.DevPadLeftStick[0];
        const float ly = nativeControlPollingState.DevPadLeftStick[1];
        constexpr uint32_t kDpadBits = (1U << 11U) | (1U << 12U) | (1U << 13U) | (1U << 14U);
        if ((padBtns & kDpadBits) != 0U || std::fabs(lx) > 0.35F || std::fabs(ly) > 0.35F) {
          bottomScreenCursorActive = false;
        }
        if (bottomScreenCursorActive) {
          physicalInputFrame.CStick = {};
          const uint32_t aMask =
              Sm3dlNativeGame::NativeA32HidButtonMask(Sm3dlNativeGame::NativeA32HidButton::A);
          const bool clickHeld = ((padBtns & kPadR3Bit) != 0U) ||
                                 ((physicalInputFrame.Hid.Buttons & aMask) != 0U);
          if (clickHeld) {
            physicalInputFrame.Hid.TouchPressed = true;
            physicalInputFrame.Hid.TouchX = static_cast<uint16_t>(std::lround(bottomScreenCursorX));
            physicalInputFrame.Hid.TouchY = static_cast<uint16_t>(std::lround(bottomScreenCursorY));
            physicalInputFrame.Hid.Buttons &= ~aMask;
          }
        }
      }
      // Sync ActiveTab when tapping an on-screen tab or close button directly.
      const bool modalTouchDown = physicalInputFrame.Hid.TouchPressed;
      if (modalTouchDown && !bottomScreenOverlayTabs.TouchWasDown &&
          !ovMidInput.BootPhase && !ovMidInput.AutoModalActive) {
        bottomScreenOverlayTabs.ObserveTouchPress(
            physicalInputFrame.Hid.TouchX,
            physicalInputFrame.Hid.TouchY,
            titleProfile.OverlayZlTab,
            titleProfile.OverlayZrTab,
            bottomScreenPictureInPictureVisible,
            !ovMidInput.UseCenteredLayout,
            &bottomScreenCursorActive);
      }
      bottomScreenOverlayTabs.TouchWasDown = modalTouchDown;
    } else {
      bottomScreenCursorActive = false;
      bottomScreenOverlayTabs.TouchWasDown = false;
    }
    const auto ovPostInput = computeOverlayVisibility();
    bottomScreenOverlayModalOpen = ovPostInput.ModalOpen || ovPostInput.AutoModalActive;
    if (widescreenFilterStorage.has_value()) {
      const bool hideUpperHudForGameplayModalPost =
          ovPostInput.ModalOpen && !ovPostInput.BootPhase && !ovPostInput.AutoModalActive;
      const uint8_t activeModalTabPost =
          hideUpperHudForGameplayModalPost ? bottomScreenOverlayTabs.DisplayActiveTab() : 0xFFU;
      widescreenFilterStorage->SetHideHud(hideHudPostInput && !ovPostInput.ModalOpen);
      widescreenFilterStorage->SetHideUpperHudForModal(hideUpperHudForGameplayModalPost);
      widescreenFilterStorage->SetActiveModalTab(activeModalTabPost);
      if (!hideUpperHudForGameplayModalPost || activeModalTabPost == 0U) {
        bottomScreenOverlayTabs.StickySidePanelDock = false;
      } else if (!bottomScreenOverlayTabs.TabTransitionInProgress() &&
                 widescreenFilterStorage->UpperModalPanelActive()) {
        bottomScreenOverlayTabs.StickySidePanelDock = true;
      }
      const bool cornerMinimapCoexistPost =
          ovPostInput.CornerVisible && titleProfile.CornerMinimap.HasCrop() &&
          (!ovPostInput.AutoCornerCardActive ||
           (ovPostInput.AutoModeRule != nullptr && ovPostInput.AutoModeRule->CoexistsWithLowerHud));
      const bool composeLowerHud =
          titleProfile.HasLowerHudRegions() &&
          hudOverlayOnNow &&
          !hideHudPostInput &&
          (!titleProfile.BottomScreenAutoHideAfterBoot ||
           bottomScreenAutoHiddenAfterBoot || bottomScreenManualToggled) &&
          !ovPostInput.ModalOpen &&
          (!ovPostInput.CornerVisible || cornerMinimapCoexistPost);
      widescreenFilterStorage->SetLowerHudComposeEnabled(composeLowerHud);
      widescreenFilterStorage->SetPreserveLowerScreenDuringCompose(
          titleNativeOverlay.Enabled() || (composeLowerHud && cornerMinimapCoexistPost));
      widescreenFilterStorage->SetLowerSubtitleComposeEnabled(
          !ovPostInput.ModalOpen && !titleOverlayLastResult.SuppressSubtitleStrip);
      widescreenFilterStorage->SetLowerMenuLiftComposeEnabled(
          !ovPostInput.ModalOpen);
    }
    // Consume Minus/Select when overlay toggle is owned by BottomScreenCenteredOverlay.
    physicalInputFrame.Hid.Buttons &=
        ~Sm3dlNativeGame::NativeA32HidButtonMask(Sm3dlNativeGame::NativeA32HidButton::Select);
    if (titleProfile.OverlayZlTab.Enabled()) {
      physicalInputFrame.Hid.Buttons &=
          ~Sm3dlNativeGame::NativeA32HidButtonMask(Sm3dlNativeGame::NativeA32HidButton::Zl);
    }
    if (titleProfile.OverlayZrTab.Enabled()) {
      physicalInputFrame.Hid.Buttons &=
          ~Sm3dlNativeGame::NativeA32HidButtonMask(Sm3dlNativeGame::NativeA32HidButton::Zr);
    }
    const uint32_t currentHidButtons = physicalInputFrame.Hid.Buttons;
    const uint32_t risingHidButtons =
        currentHidButtons & ~bottomScreenOverlayTabs.QuickTapPrevButtons;
    bottomScreenOverlayTabs.QuickTapPrevButtons = currentHidButtons;
    if (ovPostInput.QuickTapRule != nullptr) {
      if ((risingHidButtons & ovPostInput.QuickTapRule->TriggerButtonMask) != 0U) {
        bottomScreenOverlayTabs.QueueTap(
            ovPostInput.QuickTapRule->TapX, ovPostInput.QuickTapRule->TapY);
        if (ovPostInput.QuickTapRule->ConsumeTriggerButtons) {
          physicalInputFrame.Hid.Buttons &= ~ovPostInput.QuickTapRule->TriggerButtonMask;
        }
      }
    } else if (inGameplayModalMode && !ovPostInput.ModalOpen && !ovPostInput.CornerVisible &&
               titleProfile.HasLowerQuickTapRules() &&
               widescreenFilterStorage.has_value() &&
               widescreenFilterStorage->EmptyLowerTransferStreak() >= 3U &&
               !widescreenFilterStorage->UpperBottomDialogActive() &&
               !widescreenFilterStorage->UpperTopDialogActive()) {
      for (uint8_t qi = 0U; qi < titleProfile.LowerQuickTapRuleCount; ++qi) {
        const auto &qtRule = titleProfile.LowerQuickTapRules[qi];
        if (qtRule.HasWakeTap() && (risingHidButtons & qtRule.WakeButtonMask) != 0U) {
          bottomScreenOverlayTabs.QueueTap(qtRule.WakeTapX, qtRule.WakeTapY);
          break;
        }
      }
    }
    if (ovPostInput.AutoModeRule != nullptr &&
        (ovPostInput.AutoModalActive || ovPostInput.AutoCornerCardActive)) {
      for (size_t si = 0U; si < ovPostInput.AutoModeRule->ModeShortcuts.size(); ++si) {
        const auto &sc = ovPostInput.AutoModeRule->ModeShortcuts[si];
        if (sc.ButtonMask == 0U || sc.HoldRefreshes == 0U) {
          continue;
        }
        const bool held = (physicalInputFrame.Hid.Buttons & sc.ButtonMask) != 0U;
        if (held && !bottomScreenOverlayTabs.ModeShortcutHeld[si]) {
          bottomScreenOverlayTabs.ModeShortcutRemaining[si] = sc.HoldRefreshes;
        }
        bottomScreenOverlayTabs.ModeShortcutHeld[si] = held;
        if (sc.ConsumeButton) {
          physicalInputFrame.Hid.Buttons &= ~sc.ButtonMask;
        }
        if (bottomScreenOverlayTabs.ModeShortcutRemaining[si] > 0U &&
            !physicalInputFrame.Hid.TouchPressed) {
          physicalInputFrame.Hid.TouchPressed = true;
          physicalInputFrame.Hid.TouchX = sc.TouchX;
          physicalInputFrame.Hid.TouchY = sc.TouchY;
          bottomScreenOverlaySyntheticTouch = true;
          bottomScreenOverlaySyntheticTouchX = sc.TouchX;
          bottomScreenOverlaySyntheticTouchY = sc.TouchY;
          if (guestRefreshesDue != 0U) {
            --bottomScreenOverlayTabs.ModeShortcutRemaining[si];
          }
        }
      }
    }
    const bool hadPhysicalTouch = physicalInputFrame.Hid.TouchPressed;
    bottomScreenOverlayTabs.ApplySyntheticTouch(
        guestRefreshesDue != 0U,
        physicalInputFrame.Hid.TouchPressed,
        physicalInputFrame.Hid.TouchX,
        physicalInputFrame.Hid.TouchY);
    if (!hadPhysicalTouch && physicalInputFrame.Hid.TouchPressed) {
      bottomScreenOverlaySyntheticTouch = true;
      bottomScreenOverlaySyntheticTouchX = physicalInputFrame.Hid.TouchX;
      bottomScreenOverlaySyntheticTouchY = physicalInputFrame.Hid.TouchY;
    }
  } else {
    bottomScreenOverlayTabs.QuickTapPrevButtons = physicalInputFrame.Hid.Buttons;
    bottomScreenOverlayTabs.TouchWasDown = false;
  }
  // Each change made in the settings menu goes into logs/perf.txt, so a log
  // shows which settings a stretch of play had.
  for (const auto &menuLine : Sm3dlNativeGame::SettingsMenuRuntime::TakeLogLines()) {
    std::fprintf(stderr, "SM3DL_SETTINGS_MENU host_frames=%llu %s\n",
                 static_cast<unsigned long long>(runFrameCount), menuLine.c_str());
    std::string line = "menu host_frames=" + std::to_string(runFrameCount) + " " + menuLine + "\n";
    if (perfWriter.has_value()) {
      (void)perfWriter->Push(std::move(line));
    }
  }
  if (physicalInputFrame.Exit) {
    window.Close();
    return false;
  }
  // Developer qualification: scheduled settings take the F1 commit path
  // (applied, not persisted) before this frame is rendered.
  for (const auto *step : graphicsSettingsSchedule.TakeDue(runFrameCount)) {
    auto &graphicsSettings = Fast::Sm3dl::GraphicsSettingsRuntime::Instance();
    const auto current = graphicsSettings.Snapshot();
    const auto decoded = Fast::Sm3dl::DeserializeGraphicsSettings(
        Sm3dlNativeGame::MergeScheduledGraphics(
            Fast::Sm3dl::SerializeGraphicsSettings(current), step->Graphics),
        current);
    const auto applied = graphicsSettings.Apply(decoded.Value, false);
    std::fprintf(stderr,
                 "SM3DL_GRAPHICS_SETTINGS_SCHEDULE frame=%u accepted=%d "
                 "decode_issues=%zu apply_issues=%zu\n",
                 step->Frame, applied.Accepted() ? 1 : 0,
                 decoded.Issues.size(), applied.Issues.size());
    if (decoded.UnsupportedFutureVersion || !applied.Accepted())
      throw std::runtime_error(
          "graphics settings schedule step at frame " +
          std::to_string(step->Frame) + " was rejected");
  }
  if (!inputTimeline.Enabled()) {
    const uint32_t start = Sm3dlNativeGame::NativeA32HidButtonMask(
        Sm3dlNativeGame::NativeA32HidButton::Start);
    const bool physicalStartHeld =
        ((physicalInputFrame.Hid.Buttons & start) != 0U) ||
        StarboardCtr::AnyJoinedCoopPortTriggersPause();
    Sm3dlNativeGame::ObserveNativeA32PolledButton(
        physicalStartHeld, nativeCandidateDispatch.StartButtonLatch);
  }
  Sm3dlNativeGame::NativeA32InputFrame inputFrame;
  phaseTiming.InputPollSeconds += SecondsSince(inputPhaseStart);
  // Fire armed or deferred auto-savestate work (thumbnail consumption, paced
  // deferred raw-copy pre-materialization, or final quiescent capture) BEFORE
  // beginRendererFrame opens the next GPU timestamp slot (t[0]) and before new
  // GX commands are queued.
  if ((autoSaveQuiescentDeferFrames > 0 || autoSaveThumbArmed ||
       autoSaveThumbReady || IsAutoSavePreMaterializePending(this)) &&
      !guestRefreshInterrupted && !hostGuiVisible &&
      preparationScreen.Done() &&
      !Fast::Sm3dl::GraphicsSettingsRuntime::Instance()
           .PresentationTransactionActiveFast() &&
      !rendererFrameWasInactive.load()) {
    ServiceAutoSavestate(0.0, hostGuiVisible, /*preRefreshQuiescentPass=*/true);
  }
  const auto rendererFrameStart = FastClockNow();
  CpuProbe::Scope cpuRendererStart(CpuProbe::Phase::RendererStart);
  const auto beginRendererFrame = [&, width, height,
                                   reuseDeferredButtonHints,
                                   presentationSerial =
                                       presentationFrameCount] {
    api.UpdateFramebufferParameters(0, width, height, 1, false, true, true,
                                    true);
    if (titleRenderBackend != nullptr) {
      // Display settings are window operations: applied only by a frame
      // begun on the window's thread.
      titleRenderBackend->SetPresentationSettingsHeld(
          !renderStream.InSynchronousCommand());
    }
    api.StartFrame();
    rendererFrameSkipped = !api.HasActiveFrame();
    if (rendererFrameSkipped) {
      rendererFrameWasInactive.store(true);
      return;
    }
    if (!reuseDeferredButtonHints) {
      Fast::ResetDeferredGuiReplay();
    }
    picaPresentationScheduler.BeginPresentation(presentationSerial);
    lastDependencyFlushNamespace = 0U;
    api.StartDrawToFramebuffer(0, 1.0F);
    api.SetClearColor(0.0F, 0.0F, 0.0F, 1.0F);
    api.ClearFramebuffer(true, true);
    api.SetViewport(0, 0, static_cast<int>(width), static_cast<int>(height));
    api.SetScissor(0, 0, static_cast<int>(width), static_cast<int>(height));
  };
  // A frame begin may recreate targets (and so read back GPU copies into
  // guest memory) after a resize or a graphics settings change, may apply
  // display settings (window operations), and an inactive frame must not
  // advance the guest: those begin synchronously, on this thread.
  // Otherwise the guest goes on while the renderer finishes the previous
  // frame.
  auto &graphicsSettings = Fast::Sm3dl::GraphicsSettingsRuntime::Instance();
  const auto renderSettings = graphicsSettings.CurrentRevision();
  const bool renderNativePresentation =
      graphicsSettings.NativePresentationOverrideActiveFast();
  const bool presentationTransactionActive =
      graphicsSettings.PresentationTransactionActiveFast();
  const bool previousRendererFrameInactive =
      rendererFrameWasInactive.exchange(false);
  const bool synchronousFrameBegin =
      renderStream.CurrentMode() ==
          Sm3dlNativeGame::NativeRenderCommandStream::Mode::Inline ||
      presentationTransactionActive || previousRendererFrameInactive ||
      width != guestFrameBeginWidth ||
      height != guestFrameBeginHeight ||
      renderSettings != guestFrameBeginSettings ||
      renderNativePresentation != guestFrameBeginNativePresentation;
  guestFrameBeginWidth = width;
  guestFrameBeginHeight = height;
  guestFrameBeginSettings = renderSettings;
  guestFrameBeginNativePresentation = renderNativePresentation;
  bool rendererFrameActive = true;
  if (synchronousFrameBegin) {
    renderStream.Run(beginRendererFrame);
    // The renderer is idle after Run: its frame state is readable.
    rendererFrameActive = !rendererFrameSkipped;
  } else {
    renderStream.Submit(beginRendererFrame);
  }
  if (!rendererFrameActive) {
    // A minimized or changing surface is not a guest/PICA failure. Keep events
    // and UI balanced, but do not consume guest time without an acquired frame.
    StarboardCtr::HdRumble::SetPaused(true);
    StarboardCtr::HdRumble::TickHostFrame(0.0F);
#if defined(__SWITCH__)
    cachedStaticButtonHints.Valid = false;
#endif
    pairCadence.Reset();
    gFrameDelayState.ResetDiscontinuity();
    Sm3dlNativeGame::SharedHidEdgeCaptureRuntime().Reset(0U);
    if (!presentationScheduler.Restore(presentationStateBeforeFrame, &error)) {
      throw std::runtime_error("cannot restore suspended presentation clock: " + error);
    }
    if (guiFrameActive) {
      gui->EndDraw();
    } else {
      gui->CheckSaveCvars();
    }
    renderStream.Submit([&] { window.EndFrame(); }, true);
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    renderStream.Submit([&] {
      realtimePacer.ResetDeadline();
      ResetRenderHeadroomTiming();
    });
    lastPresentationTime = std::chrono::steady_clock::now();
    return true;
  }
  auto preparationStatus = programPreparation != nullptr
      ? programPreparation->PreparationStatus()
      : Fast::Renderer3ds::PicaPreparationStatus{};
  {
    // Hold the boot loading screen briefly while installed HD texture packs
    // finish indexing / decoding their critical blocking boot set (early pack
    // init has already overlapped with renderer setup). Bound the extra hold
    // to <= 250 ms once indexed (<= 600 ms while cold-indexing) so large 4K
    // packs never add a 2.5 s cold-boot stall; remaining blocking seeds keep
    // decoding at high worker priority during the guest's boot/logo sequence.
    static const auto kPackPrewarmBootStart = std::chrono::steady_clock::now();
    static bool sPackPrewarmDoneRecorded = false;
    const auto elapsedMs = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - kPackPrewarmBootStart).count();
    auto& packRt = Sm3dl::Renderer::AzaharTexturePackRuntime::Instance();
    uint32_t packDone = 0U;
    uint32_t packTotal = 0U;
    const bool prewarmInProgress = packRt.BootPrewarmProgress(packDone, packTotal);
    if (Fast::Deko3d::ShouldHoldBootForTexturePackPrewarm(
            elapsedMs, prewarmInProgress, packDone, packTotal, packRt.IsIndexReady())) {
      preparationStatus.TextureParts = static_cast<size_t>(packTotal);
      preparationStatus.PreparedTextureParts = static_cast<size_t>(packDone);
      preparationStatus.TexturesReady = false;
    } else if (!sPackPrewarmDoneRecorded) {
      sPackPrewarmDoneRecorded = true;
      (void)Sm3dlNativeGame::RecordBootTimelineStage("pack_prewarm_done");
    }
  }
  if (preparationScreen.HoldsGuest(preparationStatus,
                                   std::chrono::steady_clock::now())) {
    preparationScreenHeldLastFrame = true;
    transitionCurtainDrain.Reset();
    curtainHdReadiness.Reset();
    Fast::Deko3d::SetCurtainHdDrainActive(false);
    lastFrameTransitionCurtainAlpha = 0.0F;
    lastFrameTransitionCurtainRgb = 0U;
    ::Sm3dl::Renderer::AzaharTexturePackRuntime::Instance().SetTransitionCurtainDrainActive(false);
    // The guest waits for the initial preparation: its clock does not run
    // and the frame shows the progress instead of a game image.
    pairCadence.Reset();
    gFrameDelayState.ResetDiscontinuity();
    Sm3dlNativeGame::SharedHidEdgeCaptureRuntime().Reset(0U);
    if (!presentationScheduler.Restore(presentationStateBeforeFrame, &error)) {
      throw std::runtime_error("cannot restore the presentation clock during preparation: " + error);
    }
    if (guiFrameActive) {
      preparationScreen.Draw(preparationStatus);
      gui->EndDraw();
    } else {
      gui->CheckSaveCvars();
    }
    const auto prepNowBeforeSubmit = std::chrono::steady_clock::now();
    const auto prepFrameDeadline = std::min(
        prepNowBeforeSubmit + std::chrono::microseconds(16667),
        lastPresentationTime + std::chrono::microseconds(16667));
    renderStream.Submit([&] { window.EndFrame(); }, true);
    renderStream.Submit([&] {
      realtimePacer.ResetDeadline();
      ResetRenderHeadroomTiming();
    });
    // Pace preparation frames smoothly at 60 Hz without stacking an extra 15 ms
    // sleep on top of VSync (which halved Switch preparation FPS to 30 Hz).
    const auto prepNow = std::chrono::steady_clock::now();
    if (prepNow < prepFrameDeadline) {
      std::this_thread::sleep_until(prepFrameDeadline);
    }
    lastPresentationTime = std::chrono::steady_clock::now();
    lastCompletedFrameTime = lastPresentationTime;
    return true;
  }
  if (preparationScreenHeldLastFrame) {
    preparationScreenHeldLastFrame = false;
#if defined(__SWITCH__)
    static const bool kBootPrepDrainEnabled = [] {
      const auto path = StarboardCtr::GetTitleHooks().Identity.SwitchConfigPath(
          "vsync_lock_drain");
      std::ifstream f(path);
      if (!f.good()) return true;
      std::string word;
      f >> word;
      return word != "0" && word != "off" && word != "false";
    }();
    if (kBootPrepDrainEnabled && Fast::Deko3dRendererSelected()) {
      // Drain the 2-deep NVFlinger FIFO accumulated during unpaced preparation
      // frames immediately on the black boot transition without arming the
      // 300-frame visible-gameplay cooldown.
      renderStream.Submit([&] { realtimePacer.RequestSwapchainBacklogDrain(); });
    }
#endif
  }
  phaseTiming.RendererFrameStartSeconds += FastSecondsSince(rendererFrameStart);
  cpuRendererStart.Stop();
  phaseTiming.FrameStartSeconds += FastSecondsSince(phaseStart);
  pairCadence.ConsumePlannedOverride();
  // Half-step presents: a refresh the previous pass paused is finished
  // first (its input and services were set when it started). While the mode
  // is active such a pass then runs at most the one refresh that follows,
  // and a pass that did not finish one may pause a refresh it starts.
  const auto hostFrameGuestStart = FastClockNow();
  const bool blackoutLoadingThisFrame =
      (hostServicesStorage.has_value() &&
       hostServicesStorage->LcdForceBlack()) ||
      lastFrameOpaqueBlackout || lastFrameUpperFadeActive ||
      consecutiveZeroDrawRefreshes >= 2U ||
      (preparationScreenStorage.has_value() && !preparationScreenStorage->Done());
  const bool useHostFrameGuestDeadline =
      gForegroundSpinSlices != 0U &&
      !inputTimeline.Enabled() &&
      launch.SavestateActions.empty() &&
      !launch.SaveStateFrameAvailable;
  const bool pairHostFrameGuestBudget =
      !blackoutLoadingThisFrame && pairPlan.Active && guestRefreshesDue >= 2U;
  std::optional<std::chrono::steady_clock::time_point> hostFrameGuestDeadline;
  if (useHostFrameGuestDeadline) {
    hostFrameGuestDeadline =
        std::chrono::steady_clock::now() +
        Sm3dlNativeGame::ComputeHostFrameGuestWallBudget(
            blackoutLoadingThisFrame, pairHostFrameGuestBudget);
  }
  const auto *const hostFrameGuestDeadlinePtr =
      hostFrameGuestDeadline.has_value() ? &*hostFrameGuestDeadline : nullptr;
  struct ScopedActiveHostFrameGuestDeadline {
    const std::chrono::steady_clock::time_point *&Slot;
    const std::chrono::steady_clock::time_point *Previous;
    bool &PairSlot;
    bool PreviousPair;
    ScopedActiveHostFrameGuestDeadline(
        const std::chrono::steady_clock::time_point *&slot,
        const std::chrono::steady_clock::time_point *value,
        bool &pairSlot,
        bool pairValue) noexcept
        : Slot(slot), Previous(slot), PairSlot(pairSlot), PreviousPair(pairSlot) {
      Slot = value;
      PairSlot = pairValue;
    }
    ~ScopedActiveHostFrameGuestDeadline() noexcept {
      Slot = Previous;
      PairSlot = PreviousPair;
    }
  } activeGuestDeadlineScope(activeHostFrameGuestDeadlinePtr,
                             hostFrameGuestDeadlinePtr,
                             activeHostFrameGuestPairBudget,
                             pairHostFrameGuestBudget);
  const bool continuedGuestRefresh = guestRefreshInterrupted;
  uint32_t guestRefreshesRunThisPass = 0U;
  uint32_t stepsCompletedThisPass = 0U;
  bool lastRefreshCompletedStep = false;
  auto currentTopTransferCompletionId = [&]() -> uint64_t {
    if (!hostServicesStorage.has_value() || hostServicesStorage->LcdForceBlack()) return 0U;
    const auto topFramebuffer = hostServicesStorage->TopFramebuffer();
    if (!topFramebuffer.has_value()) return 0U;
    uint32_t matchedTopAddress = topFramebuffer->AddressLeft;
    auto selected = Sm3dlNativeGame::FindSm3dlFramebufferTransfer(
        displayTransfersByOutput, topFramebuffer->AddressLeft);
    if (selected == displayTransfersByOutput.end() &&
        topFramebuffer->AddressRight != topFramebuffer->AddressLeft) {
      selected = Sm3dlNativeGame::FindSm3dlFramebufferTransfer(
          displayTransfersByOutput, topFramebuffer->AddressRight);
      matchedTopAddress = topFramebuffer->AddressRight;
    }
    if (selected == displayTransfersByOutput.end()) return 0U;
    const uint32_t excludeTopAddress =
        (topFramebuffer->AddressRight != 0U &&
         topFramebuffer->AddressRight != topFramebuffer->AddressLeft)
            ? ((matchedTopAddress == topFramebuffer->AddressLeft)
                   ? topFramebuffer->AddressRight
                   : topFramebuffer->AddressLeft)
            : 0U;
    const bool candidateTopWithheld =
        widescreenFilterStorage.has_value() &&
        widescreenFilterStorage->HasWithheldUpperTransferFor(matchedTopAddress);
    return Sm3dlNativeGame::ResolveMonotonicTopTransferCompletionId(
        displayTransfersByOutput, matchedTopAddress, selected->second,
        candidateTopWithheld, lastSelectedTopTransferCompletionId,
        topDisplayOutputs, excludeTopAddress);
  };
  const bool edgeLatchActiveThisPass =
      !inputTimeline.Enabled() && !hostGuiVisible &&
      !Sm3dlNativeGame::SettingsMenuRuntime::HoldsInput();
  if (!edgeLatchActiveThisPass) {
    Sm3dlNativeGame::SharedHidEdgeCaptureRuntime().Reset(0U);
  }
  bool committedEdgeStepThisPass = false;
  const auto deliverDepthProbeResults = [&]() {
    if (const auto &depthProbeHooks = StarboardCtr::GetTitleHooks().DepthProbes;
        depthProbeHooks.Enabled()) {
      std::array<Fast::PicaDepthProbeResult, Fast::kMaxPicaDepthProbes> readyProbes{};
      const size_t readyCount =
          api.TakeReadyPicaDepthProbes(readyProbes.data(), readyProbes.size());
      depthProbeHooks.OnResultsReady(
          MakeTitleCheatMemory(process.Memory()), readyProbes.data(), readyCount);
    }
  };
  if (continuedGuestRefresh) {
    ++guestRefreshesRunThisPass;
    const uint64_t completionBefore = currentTopTransferCompletionId();
    deliverDepthProbeResults();
    Sm3dlNativeGame::HangWatch::Mark(Sm3dlNativeGame::HangWatch::Stage::GuestRefresh);
    RunGuestRefresh(hostFrameGuestStart, /*loadBoostCatchingUp=*/true,
                    /*pair30HzStep=*/false, hostFrameGuestDeadlinePtr,
                    blackoutLoadingThisFrame);
    const uint64_t completionAfter = currentTopTransferCompletionId();
    lastRefreshCompletedStep = completionAfter > completionBefore;
    if (lastRefreshCompletedStep) {
      ++stepsCompletedThisPass;
      Sm3dlA32Window::CommitCoopExtraPortSteps();
      dockedTouchNav.CommitGuestStep();
      if (edgeLatchActiveThisPass) {
        auto &edgeRuntime = Sm3dlNativeGame::SharedHidEdgeCaptureRuntime();
        // Commit the interrupted refresh's delivered buttons right now and
        // re-resolve physicalInputFrame before guestRefreshIndex == 0 so a
        // button press consumed by the stalled refresh cannot replay onto the
        // first un-stalled refresh (e.g. kicking Mario out of Binoculars).
        physicalInputFrame.Hid.Buttons =
            edgeRuntime.CommitInterruptedStepAndReResolve(
                physicalInputFrame.Hid.Buttons);
        committedEdgeStepThisPass = true;
      }
    } else if (edgeLatchActiveThisPass && !guestRefreshInterrupted) {
      auto &edgeRuntime = Sm3dlNativeGame::SharedHidEdgeCaptureRuntime();
      edgeRuntime.InterruptedRefreshValid = false;
    }
    ++frameCount;
  }
  uint32_t guestRefreshesThisPass = guestRefreshesDue;
  if (continuedGuestRefresh && halfStepPresents.Active()) {
    guestRefreshesThisPass = std::min<uint32_t>(guestRefreshesThisPass, 1U);
  }
  if (continuedGuestRefresh && hostFrameGuestDeadline.has_value() &&
      std::chrono::steady_clock::now() >= *hostFrameGuestDeadline) {
    guestRefreshesThisPass = 0U;
  }
  // Any refresh of such a pass may be paused: a pass often starts with the
  // short refresh that follows a step, and the step's refresh comes second.
  const bool halfStepPass = !continuedGuestRefresh && halfStepPresents.Active();
  // Normal 30 Hz pair mode runs 2 guest refreshes per 33.33 ms step; only treat
  // a pass as catching up when it exceeds its planned refresh count or resumes
  // an interrupted half-step refresh.
  const uint32_t expectedRefreshesThisPass = pairPlan.Active ? 2U : 1U;
  const bool loadBoostCatchingUp =
      continuedGuestRefresh || guestRefreshesThisPass > expectedRefreshesThisPass;
  const uint32_t guestRefreshIterations =
      std::max<uint32_t>(1U, guestRefreshesThisPass);
  for (uint32_t guestRefreshIndex = 0;
       guestRefreshIndex < guestRefreshIterations; ++guestRefreshIndex) {
    const bool advanceGuest = guestRefreshIndex < guestRefreshesThisPass;
    bool presentHostFrame =
        guestRefreshIndex + 1U == guestRefreshIterations;
    if (advanceGuest) {
      if (guestRefreshIndex > 0U && edgeLatchActiveThisPass) {
        if (RefreshLivePadInputForPairStep(
                nativeControlPollingState, aimProfileTransform,
                !bottomScreenCursorActive, physicalInputFrame)) {
          if (bottomScreenOverlayInputActive) {
            physicalInputFrame.Hid.Buttons &=
                ~Sm3dlNativeGame::NativeA32HidButtonMask(
                    Sm3dlNativeGame::NativeA32HidButton::Select);
            if (titleProfile.OverlayZlTab.Enabled()) {
              physicalInputFrame.Hid.Buttons &=
                  ~Sm3dlNativeGame::NativeA32HidButtonMask(
                      Sm3dlNativeGame::NativeA32HidButton::Zl);
            }
            if (titleProfile.OverlayZrTab.Enabled()) {
              physicalInputFrame.Hid.Buttons &=
                  ~Sm3dlNativeGame::NativeA32HidButtonMask(
                      Sm3dlNativeGame::NativeA32HidButton::Zr);
            }
            if (bottomScreenOverlayConsumeB) {
              physicalInputFrame.Hid.Buttons &=
                  ~Sm3dlNativeGame::NativeA32HidButtonMask(
                      Sm3dlNativeGame::NativeA32HidButton::B);
            }
          }
          stepPollTime = std::chrono::steady_clock::now();
          CurrentStepPollTime() = stepPollTime;
        } else {
          // Even if the live pad could not be re-polled (e.g. non-pad input
          // or transient detach), re-resolve against the updated latch so a
          // tap already committed on refresh 0 cannot replay on refresh 1+.
          auto &edgeRuntime = Sm3dlNativeGame::SharedHidEdgeCaptureRuntime();
          const uint32_t eligible = edgeRuntime.LastEligibleMask;
          if (eligible != 0U) {
            const uint32_t resolved = edgeRuntime.Latch.ResolveForRefresh(
                edgeRuntime.LastRawPhysicalButtons, eligible);
            physicalInputFrame.Hid.Buttons =
                (physicalInputFrame.Hid.Buttons & ~eligible) |
                (resolved & eligible);
            edgeRuntime.LastDeliveredButtons =
                (edgeRuntime.LastDeliveredButtons & ~eligible) |
                (resolved & eligible);
          }
        }
      }
      if (!SampleGuestRefreshInput(
              guestRefreshIndex,
              physicalInputFrame,
              inputFrame)) {
        break;
      }
      // Capture top-screen transfer completion ID BEFORE UpdateGuestServicesForRefresh,
      // because SignalVBlank -> ApplyGspFramebufferUpdate flips ShownBuffer inside it.
      const uint64_t completionBefore = currentTopTransferCompletionId();
      if (!UpdateGuestServicesForRefresh(inputFrame)) {
        break;
      }
      deliverDepthProbeResults();
      Sm3dlNativeGame::HangWatch::Mark(Sm3dlNativeGame::HangWatch::Stage::GuestRefresh);
      halfStepArmed = halfStepPass;
      RunGuestRefresh(hostFrameGuestStart, loadBoostCatchingUp, pairPlan.Active,
                      hostFrameGuestDeadlinePtr, blackoutLoadingThisFrame);
      halfStepArmed = false;
      const uint64_t completionAfter = currentTopTransferCompletionId();
      lastRefreshCompletedStep = completionAfter > completionBefore;
      if (lastRefreshCompletedStep) {
        ++stepsCompletedThisPass;
        Sm3dlA32Window::CommitCoopExtraPortSteps();
        dockedTouchNav.CommitGuestStep();
        if (edgeLatchActiveThisPass) {
          auto &edgeRuntime = Sm3dlNativeGame::SharedHidEdgeCaptureRuntime();
          const uint32_t commitDelivered =
              edgeRuntime.LastDeliveredButtons |
              edgeRuntime.LastSubStepRePressMask;
          edgeRuntime.Latch.CommitStep(commitDelivered,
                                       edgeRuntime.LastEligibleMask);
          edgeRuntime.LastSubStepRePressMask = 0U;
          edgeRuntime.ConsecutiveNonStepRefreshes = 0U;
          committedEdgeStepThisPass = true;
        }
      } else if (edgeLatchActiveThisPass && !guestRefreshInterrupted) {
        auto &edgeRuntime = Sm3dlNativeGame::SharedHidEdgeCaptureRuntime();
        ++edgeRuntime.ConsecutiveNonStepRefreshes;
        // Never clear pending edges on SingleNonStep (streak == 1). Only on
        // static/loading screens with >= 4 consecutive non-step refreshes do
        // we commit so latched taps do not stick across long blackouts.
        if (edgeRuntime.ConsecutiveNonStepRefreshes >= 4U) {
          Sm3dlA32Window::CommitCoopExtraPortSteps();
          dockedTouchNav.CommitGuestStep();
          const uint32_t commitDelivered =
              edgeRuntime.LastDeliveredButtons |
              edgeRuntime.LastSubStepRePressMask;
          edgeRuntime.Latch.CommitStep(commitDelivered,
                                       edgeRuntime.LastEligibleMask);
          edgeRuntime.LastSubStepRePressMask = 0U;
          edgeRuntime.ConsecutiveNonStepRefreshes = 0U;
        }
      }
      ++guestRefreshesRunThisPass;
      // Paused: this pass presents now and runs nothing more.
      if (guestRefreshInterrupted) {
        if (edgeLatchActiveThisPass) {
          Sm3dlNativeGame::SharedHidEdgeCaptureRuntime().NoteInterruptedRefresh();
        }
        presentHostFrame = true;
      }
    }
    const bool breakCatchupForDeadline =
        advanceGuest && !guestRefreshInterrupted &&
        Sm3dlNativeGame::ShouldBreakGuestRefreshCatchupLoop(
            guestRefreshIndex, guestRefreshIterations,
            hostFrameGuestDeadline.has_value(),
            hostFrameGuestDeadline.has_value() &&
                std::chrono::steady_clock::now() >= *hostFrameGuestDeadline);
    // In 30 Hz pair mode, if refresh 0 already completed a step (1-VBlank
    // parity slip from a ~33.0 ms guest timer vs 33.33 ms host VBlanks), stop
    // after refresh 0 instead of starting the non-step half of step N+1.
    const bool breakPairEarlyStep =
        advanceGuest && !guestRefreshInterrupted && !continuedGuestRefresh &&
        pairPlan.Active && pairCadence.InPairMode() &&
        guestRefreshIndex == 0U && guestRefreshesRunThisPass == 1U &&
        stepsCompletedThisPass == 1U && lastRefreshCompletedStep &&
        guestRefreshIndex + 1U < guestRefreshIterations;
    if (breakCatchupForDeadline || breakPairEarlyStep) {
      presentHostFrame = true;
    }
    // Deferred DSP frames go into the renderer wait when there is one
    // (tour24: after the presentation they delayed the next host frame).
    if (deferredDspAudioFrames != 0U && renderStream.FrameSlotsFull()) {
      ++dspAudioInRenderWait;
      DeliverDspAudioFrames(std::exchange(deferredDspAudioFrames, 0U));
    }
    // A paused refresh is counted by the pass that finishes it.
    const bool refreshPaused = advanceGuest && guestRefreshInterrupted;
    // Sync title hooks/overlay state right after the guest finishes rendering
    // this frame and before PresentVisualFrame crops its lower framebuffer so
    // minimap/overlay ScreenRegions match this exact frame with zero 1-frame lag.
    if (advanceGuest && !refreshPaused) {
      UpdateTitleCheats(process.Memory());
    }
    if (presentHostFrame && !refreshPaused) {
      if (const auto &depthProbeHooks = StarboardCtr::GetTitleHooks().DepthProbes;
          depthProbeHooks.Enabled()) {
        std::array<Fast::PicaDepthProbeRequest, Fast::kMaxPicaDepthProbes> pendingProbes{};
        const size_t probeCount = depthProbeHooks.CollectProbes(
            MakeTitleCheatMemory(process.Memory()), pendingProbes.data(),
            pendingProbes.size());
        const size_t clampedCount = std::min(probeCount, pendingProbes.size());
        api.SetPendingPicaDepthProbes(
            std::span<const Fast::PicaDepthProbeRequest>(pendingProbes.data(),
                                                         clampedCount));
      }
    }
    if (presentHostFrame) {
      drawTitleOverlay();
#if defined(__SWITCH__)
      if (!guiFrameActive && titleProfile.BottomScreenPictureInPicture &&
          preparationScreen.Done() && !settingsMenuOpen) {
        const auto ovPrePresent = computeOverlayVisibility();
        const bool lateChromeNeeded =
            ovPrePresent.ModalOpen ||
            (titleProfile.OverlayStyledModalChrome && ovPrePresent.CornerVisible) ||
            ovPrePresent.QuickTapRule != nullptr;
        activateGuiFrameLateIfNeeded(lateChromeNeeded);
      }
#endif
      // Starboard-wide Black-Curtain HD Readiness Hold (all titles): strictly
      // while covered by a genuine current-frame opaque solid-black curtain,
      // drain decodes and GPU uploads in bounded per-frame slices (<= 4 ms
      // pre-present + <= 6 ms in-present, up to 200 ms total per transition)
      // so room-transition blackouts drain smoothly at 60 Hz while visible
      // fade-ins and level starts never stall.
      {
        auto &packRuntime =
            ::Sm3dl::Renderer::AzaharTexturePackRuntime::Instance();
        const auto &transitionCheatsPrePresent =
            StarboardCtr::GetTitleHooks().Cheats;
        const bool lcdForceBlack =
            hostServicesStorage.has_value() &&
            hostServicesStorage->LcdForceBlack();
        const float guestFadeAlphaPrePresent =
            transitionCheatsPrePresent.GuestFadeAlpha != nullptr
                ? transitionCheatsPrePresent.GuestFadeAlpha()
                : 0.0F;
        const bool guestBlackoutArmedPrePresent =
            guestFadeAlphaPrePresent >=
            Fast::Deko3d::TransitionCurtainDrainState::kBlackoutFadeAlphaThreshold;
        const bool opaqueBlackoutNow =
            lcdForceBlack ||
            transitionCurtainDrain.Holding() ||
            (singleScreenComposerStorage.has_value() &&
             singleScreenComposerStorage->UpperFadeAlpha() >= 0.99F) ||
            (widescreenFilterStorage.has_value() &&
             widescreenFilterStorage->UpperSolidBlackoutActive());
        const bool opaqueBlackoutWithOverlay =
            opaqueBlackoutNow || titleOverlayLastResult.OpaqueFullscreen;
        Fast::SetDeko3dOpaqueBlackoutActive(opaqueBlackoutWithOverlay);
#if defined(__SWITCH__)
        if (loadCpuBoostApplied && !opaqueBlackoutWithOverlay) {
          (void)loadCpuBoost.Observe(false);
          Sm3dlNativeGame::ReleaseSwitchFastLoadBoost();
          loadCpuBoostApplied = false;
          ++loadCpuBoostSwitches;
        }
#endif
        const bool packActiveForReadiness =
            preparationScreen.Done() && !settingsMenuOpen &&
            !holdPreservedTopAfterSavestateLoad &&
            packRuntime.IsIndexReady() && packRuntime.HasIndexedTextures() &&
            (!Fast::Deko3dRendererSelected() ||
             Fast::Deko3d::TexturePackActiveNow());
        if (packActiveForReadiness) {
          curtainHdReadiness.SyncRemainingMs(
              static_cast<double>(Fast::Deko3d::CurtainHdDrainRemainingUs()) /
              1000.0);
          const bool upperFadeNow =
              opaqueBlackoutNow || guestBlackoutArmedPrePresent ||
              (singleScreenComposerStorage.has_value() &&
               (singleScreenComposerStorage->UpperFadeAlpha() >= 0.85F ||
                singleScreenComposerStorage->UpperCurtainActive())) ||
              (widescreenFilterStorage.has_value() &&
               widescreenFilterStorage->UpperOpaqueFullscreenFadeActive());
          const uint32_t pendingActiveLoadsPrePresent =
              packRuntime.PendingDemandLoadsCount() +
              packRuntime.PendingScenePrewarmLoadsCount();
          const bool hasPendingLoads = pendingActiveLoadsPrePresent > 0U;
          const bool hasPendingUploads =
              Fast::Deko3d::HasPendingReplacementUploads();
          const auto readiness = curtainHdReadiness.Observe({
              .OpaqueBlackout = opaqueBlackoutNow,
              .UpperFadeActive = upperFadeNow,
              .PackActive = true,
              .HasPendingLoads = hasPendingLoads,
              .HasPendingGpuUploads = hasPendingUploads,
          });
          if (readiness.ResetBudget) {
            Fast::Deko3d::ResetCurtainHdDrainBudget(
                Fast::Deko3d::kCurtainHdDrainCapUs);
          }
          const bool curtainHoldActive = transitionCurtainDrain.Holding();
          // Keep uncapped GPU replacement uploads enabled throughout an active
          // solid-black transition curtain hold even after the 200 ms CPU
          // sync-wait budget has been consumed waiting on cold async decodes.
          // EffectiveCurtainHdSyncWaitMs enforces remainingUs == 0 -> 0 ms so
          // CPU waits stay strictly bounded while GPU uploads drain immediately
          // once decoded textures arrive.
          Fast::Deko3d::SetCurtainHdDrainActive(
              (readiness.Active || curtainHoldActive) && opaqueBlackoutNow);
          // During an active multi-texture curtain hold, avoid spinning Core 0
          // on a 4 ms pre-present WaitForPendingLoads (which always times out
          // when > 2 cold textures remain and prematurely drains the 200 ms
          // readiness budget before GPU uploads arrive); save the pre-present
          // catch-up wait for the final 1-2 textures or non-holding blackouts.
          const bool allowPrePresentLoadWait =
              !curtainHoldActive || pendingActiveLoadsPrePresent <= 2U;
          if (readiness.Active && opaqueBlackoutNow && hasPendingLoads &&
              allowPrePresentLoadWait) {
            const uint64_t remainingUs =
                Fast::Deko3d::CurtainHdDrainRemainingUs();
            const uint64_t sliceUs = std::min<uint64_t>(
                remainingUs, Fast::Deko3d::kCurtainHdDrainPrePresentCapUs);
            if (sliceUs > 0U) {
              const auto waitStart = std::chrono::steady_clock::now();
              (void)packRuntime.WaitForPendingLoads(
                  static_cast<double>(sliceUs) / 1000.0);
              const uint64_t elapsedUs = static_cast<uint64_t>(
                  std::chrono::duration_cast<std::chrono::microseconds>(
                      std::chrono::steady_clock::now() - waitStart)
                      .count());
              (void)Fast::Deko3d::ConsumeCurtainHdDrainUs(elapsedUs);
              curtainHdReadiness.ConsumeMs(static_cast<double>(elapsedUs) /
                                           1000.0);
            }
          }
          // Pre-enable transition curtain drain boost BEFORE PresentVisualFrame()
          // on Frame 1 exiting a blackout (or during an active curtain hold) so
          // the render thread's PICA Prepare / ResolveTexture pass immediately
          // uses the full synchronous transition drain budget for new room
          // textures instead of missing Frame 1 and falling back to native art.
          const bool upperBlackoutForCurtainPre =
              lcdForceBlack ||
              (singleScreenComposerStorage.has_value() &&
               singleScreenComposerStorage->UpperFadeAlpha() >=
                   Fast::Deko3d::TransitionCurtainDrainState::kBlackoutFadeAlphaThreshold) ||
              (widescreenFilterStorage.has_value() &&
               widescreenFilterStorage->UpperSolidBlackoutActive()) ||
              guestBlackoutArmedPrePresent;
          if (titleProfile.BottomScreenPictureInPicture &&
              !upperBlackoutForCurtainPre &&
              (transitionCurtainDrain.PendingBlackoutExit() ||
               transitionCurtainDrain.Holding())) {
            packRuntime.SetTransitionCurtainDrainActive(true);
          }
        } else {
          curtainHdReadiness.Reset();
          Fast::Deko3d::SetCurtainHdDrainActive(false);
        }
      }
      Sm3dlNativeGame::HangWatch::Mark(Sm3dlNativeGame::HangWatch::Stage::PresentVisual);
      PresentVisualFrame(presentationElapsedSeconds, visualInterpolationAlpha);
    }
    frameCount += advanceGuest && !refreshPaused ? 1U : 0U;
    if (refreshPaused) break;
    // The game's right-eye draw list (ctr_right_eye_skip.h): switched off
    // while config/skip_right_eye (desktop SM3DL_SKIP_RIGHT_EYE=1) asks
    // for it, turned around by the comparison cycle's "righteye", and left on
    // while the title demo's sway takes the right eye's camera.
    if (advanceGuest) {
      UpdateRightEyeSkip(process.Memory(), frameCount);
      UpdateWidescreenFrustum(process.Memory());
      auto& gatewayCheats = Sm3dlNativeGame::SettingsMenuRuntime::GatewayCheats();
      if (gatewayCheats.AnyEnabled()) {
        const uint32_t cheatHidButtons =
            inputTimeline.Enabled()
                ? inputTimeline.Sample(frameCount, runFrameCount).Hid.Buttons
                : physicalInputFrame.Hid.Buttons;
        gatewayCheats.Update(process.Memory(), cheatHidButtons);
      }
    }
#if !defined(__SWITCH__)
    // Desktop investigation aids (guest memory by value):
    // SM3DL_GUEST_FLOAT_SCAN="<float>:<guest frame>" prints the guest
    // addresses that hold that float at that frame;
    // SM3DL_GUEST_FLOAT_POKE="<hex address>:<float>,..." writes those
    // floats every guest frame.
    if (advanceGuest) {
      static const char* const scan = std::getenv("SM3DL_GUEST_FLOAT_SCAN");
      static const char* const poke = std::getenv("SM3DL_GUEST_FLOAT_POKE");
      if (scan != nullptr) {
        float wanted = 0.0F;
        unsigned long atFrame = 0;
        if (std::sscanf(scan, "%f:%lu", &wanted, &atFrame) == 2 && frameCount == atFrame) {
          uint32_t bits = 0;
          std::memcpy(&bits, &wanted, sizeof(bits));
          size_t found = 0;
          for (const auto [first, last] : {std::pair<uint32_t, uint32_t>{0x00100000U, 0x00800000U},
                                           std::pair<uint32_t, uint32_t>{0x08000000U, 0x10000000U},
                                           std::pair<uint32_t, uint32_t>{0x14000000U, 0x1C000000U}}) {
            for (uint32_t page = first; page < last; page += 0x1000U) {
              if (!process.Memory().IsMapped(page, 0x1000U)) continue;
              const auto bytes = process.Memory().SynchronousReadView(page, 0x1000U);
              for (size_t offset = 0; offset + 4U <= bytes.size(); offset += 4U) {
                uint32_t word = 0;
                std::memcpy(&word, bytes.data() + offset, sizeof(word));
                if (word == bits && ++found <= 400U) {
                  std::fprintf(stderr, "SM3DL_GUEST_FLOAT_SCAN 0x%08X\n",
                               page + static_cast<uint32_t>(offset));
                }
              }
            }
          }
          std::fprintf(stderr, "SM3DL_GUEST_FLOAT_SCAN frame=%lu value=%g found=%zu\n", atFrame,
                       static_cast<double>(wanted), found);
        }
      }
      if (poke != nullptr) {
        const char* cursor = poke;
        while (*cursor != '\0') {
          unsigned address = 0;
          float value = 0.0F;
          int consumed = 0;
          if (std::sscanf(cursor, "%x:%f%n", &address, &value, &consumed) != 2) break;
          uint32_t valueBits = 0;
          std::memcpy(&valueBits, &value, sizeof(valueBits));
          (void)process.Memory().WriteHost<uint32_t>(address, valueBits);
          cursor += consumed;
          if (*cursor == ',') ++cursor;
        }
      }
    }
#endif
    if (breakCatchupForDeadline || breakPairEarlyStep) {
      break;
    }
  }
  if (edgeLatchActiveThisPass && hostFrameCompletedStep && !committedEdgeStepThisPass) {
    Sm3dlA32Window::CommitCoopExtraPortSteps();
    auto &edgeRuntime = Sm3dlNativeGame::SharedHidEdgeCaptureRuntime();
    const uint32_t commitDelivered =
        edgeRuntime.LastDeliveredButtons | edgeRuntime.LastSubStepRePressMask;
    edgeRuntime.Latch.CommitStep(commitDelivered,
                                 edgeRuntime.LastEligibleMask);
    edgeRuntime.LastSubStepRePressMask = 0U;
    edgeRuntime.ConsecutiveNonStepRefreshes = 0U;
  }
  if (deferredDspAudioFrames != 0U) {
    Sm3dlNativeGame::HangWatch::Mark(Sm3dlNativeGame::HangWatch::Stage::GuestRefresh);
    DeliverDspAudioFrames(std::exchange(deferredDspAudioFrames, 0U));
  }
  // Post-present background load boost for 60 Hz native titles: after the
  // visual frame and DSP audio are already submitted, donate remaining safe
  // wall-clock headroom (accounting for inputFrameDelay) to ready background
  // streaming threads without delaying rendering or input polling.
  // A file read that the host worker finished during this frame is completed
  // first, so its thread starts in this frame's headroom.
  if (hostServicesStorage->ParkedFileReadCount() != 0U) {
    hostServicesStorage->CompleteParkedFileReads();
  }
  const bool postNative60Hz = StarboardCtr::GetTitleHooks().Native60Hz;
  const auto postThreadsReady = [&]() noexcept {
    return postNative60Hz ? process.OnlySecondaryThreadsReady()
                          : process.OnlyBackgroundThreadsReady();
  };
  if (guestRefreshesRunThisPass > 0U && !guestRefreshInterrupted &&
      !loadBoostCatchingUp && !hostGuiVisible &&
      loadBoost.HasPostPresentBudget() && postThreadsReady()) {
    auto *const postGxWorker =
        gxWorkerStorage.has_value() ? &*gxWorkerStorage : nullptr;
    const std::atomic<bool> *const postGxAttention =
        postGxWorker != nullptr ? &postGxWorker->Attention() : nullptr;
    constexpr unsigned kMaxPostSlices = 16U;
    bool ranPostBoost = false;
    for (unsigned slice = 0U; slice < kMaxPostSlices; ++slice) {
      const double totalElapsedSec =
          (effectiveDelayFromBoundaryMs / 1000.0) +
          FastSecondsSince(hostFrameGuestStart);
      if (!loadBoost.AllowsPostPresent(postThreadsReady(),
                                       totalElapsedSec, loadBoostCatchingUp)) {
        break;
      }
      if ((postGxWorker != nullptr &&
           (postGxWorker->Busy() || postGxWorker->FinishedPending())) ||
          (submissionQueueStorage.has_value() &&
           (!submissionQueueStorage->PendingDraws().empty() ||
            !submissionQueueStorage->PendingCompletions().empty() ||
            !submissionQueueStorage->PendingDisplayTransfers().empty() ||
            !submissionQueueStorage->PendingMemoryFills().empty()))) {
        break;
      }
      const double remainingPostSec =
          std::max(0.0, loadBoost.PostPresentBudgetSeconds() - totalElapsedSec);
      const auto postBoostDeadline =
          std::chrono::steady_clock::now() +
          std::chrono::duration_cast<std::chrono::steady_clock::duration>(
              std::chrono::duration<double>(remainingPostSec));
      const auto sliceStart = FastClockNow();
      Sm3dlNativeGame::NativeA32ProcessRunResult postResult{};
      {
        Sm3dlNativeGame::ScopedNativeBackgroundBlockQuantum quantumScope(
            Sm3dlNativeGame::NativeLoadBoost::kNative60HzActiveDrawBlockBudget);
        Sm3dlNativeGame::ScopedNativeSecondaryBlockQuantum secondaryScope(
            postNative60Hz
                ? Sm3dlNativeGame::NativeLoadBoost::kNative60HzActiveDrawBlockBudget
                : 0U);
        postResult = RunUntilGuestWait(
            process,
            Sm3dlNativeGame::NativeLoadBoost::kNative60HzActiveDrawBlockBudget,
            postGxAttention, &postBoostDeadline);
      }
      const double sliceSec = FastSecondsSince(sliceStart);
      phaseTiming.GuestSeconds += sliceSec;
      phaseTiming.PicaSubmitBoostSeconds += sliceSec;
      RequireRunnableGuest(postResult);
      ranPostBoost = true;
      if (postResult.Kind !=
              Sm3dlNativeGame::NativeA32ProcessRunKind::Yielded ||
          !postThreadsReady() ||
          (postGxAttention != nullptr &&
           postGxAttention->load(std::memory_order_acquire))) {
        break;
      }
    }
    if (ranPostBoost) {
      loadBoost.RecordPostPresentBoost(postThreadsReady());
    }
  }

  if (launch.ExtendedDiagnostics) {
    inputConsumerDiagnostics.Observe(process.Memory(), frameCount);
  }

  Sm3dlNativeGame::HangWatch::Mark(Sm3dlNativeGame::HangWatch::Stage::PresentSubmit);
  phaseStart = FastClockNow();
  CpuProbe::Scope cpuPresent(CpuProbe::Phase::Present);
  Fast::Renderer3ds::SlowStepTrace presentSteps("present");
  {
    if (titleProfile.BottomScreenPictureInPicture &&
        widescreenFilterStorage.has_value() &&
        bottomScreenOverlayTabs.AutoModalOpenedOverlay) {
      const int autoIdxPost = widescreenFilterStorage->ActiveAutoModeIndex();
      const bool wantAutoModalPost =
          !titleOverlayLastResult.SuppressAutoModal &&
          autoIdxPost >= 0 &&
          static_cast<size_t>(autoIdxPost) < titleProfile.LowerAutoModeRuleCount &&
          titleProfile.LowerAutoModeRules[static_cast<size_t>(autoIdxPost)].Action ==
              Sm3dlNativeGame::LowerScreenAutoAction::AutoModal;
      if (!wantAutoModalPost) {
        bottomScreenPictureInPictureVisible =
            (bottomScreenStyleNow != 0)
                ? bottomScreenOverlayTabs.AutoModalRestoreVisible
                : false;
        bottomScreenOverlayTabs.AutoModalOpenedOverlay = false;
        bottomScreenOverlayTabs.BaseModalExpanded = false;
        bottomScreenCursorActive = false;
      }
    }
    const auto ovPost = computeOverlayVisibility();
    if (!ovPost.AutoModalActive) {
      autoModalSnapshotLatched = false;
      autoModalSnapshotWaitFrames = 0U;
    }
    const bool modalChromeVisible =
        ovPost.ModalOpen && (!ovPost.AutoModalActive || autoModalSnapshotLatched);
    const float animDt = static_cast<float>(std::clamp(presentationElapsedSeconds, 0.001, 0.05));
    if (modalChromeVisible && !settingsMenuOpen) {
      centeredOverlayOpenProgress =
          std::min(1.0F, centeredOverlayOpenProgress + animDt * 9.0F);
      centeredOverlayWasAutoModal = ovPost.AutoModalActive;
    } else {
      // Never linger modal chrome after PICA stops presenting the lower-screen
      // content, which otherwise paints a hollow black outline box for several
      // frames when dismissing floating AutoModal popups.
      centeredOverlayOpenProgress = 0.0F;
      centeredOverlayWasAutoModal = false;
    }
    if (ovPost.QuickTapRule != nullptr && !settingsMenuOpen) {
      bottomScreenOverlayTabs.QuickTapPillAlpha =
          std::min(1.0F, bottomScreenOverlayTabs.QuickTapPillAlpha + animDt * 10.0F);
    } else {
      bottomScreenOverlayTabs.QuickTapPillAlpha = 0.0F;
    }
    if (guiFrameActive && !settingsMenuOpen) {
      if (modalChromeVisible) {
        const uint8_t displayTabPost = bottomScreenOverlayTabs.DisplayActiveTab();
        const bool upperModalPanelNow =
            widescreenFilterStorage.has_value() &&
            displayTabPost != 0U &&
            widescreenFilterStorage->UpperModalPanelActive();
        if (upperModalPanelNow && !bottomScreenOverlayTabs.TabTransitionInProgress() &&
            !ovPost.BootPhase && !ovPost.AutoModalActive) {
          bottomScreenOverlayTabs.StickySidePanelDock = true;
        }
        const auto activeLayoutPost = Sm3dlNativeGame::ResolveActiveOverlayLayout(
            titleProfile, bottomScreenOverlayTabs, ovPost.BootPhase,
            ovPost.AutoModeRule, upperModalPanelNow);
        const auto *modalCropSpecPost =
            (ovPost.AutoModalActive && ovPost.AutoModeRule != nullptr &&
             ovPost.AutoModeRule->CardSpec.HasCrop())
                ? &ovPost.AutoModeRule->CardSpec
                : nullptr;
        const float modalLogicalWPost =
            modalCropSpecPost != nullptr
                ? static_cast<float>(modalCropSpecPost->CropRight -
                                     modalCropSpecPost->CropLeft)
                : 320.0F;
        const float modalLogicalHPost =
            modalCropSpecPost != nullptr
                ? static_cast<float>(modalCropSpecPost->CropBottom -
                                     modalCropSpecPost->CropTop)
                : 240.0F;
        const auto splitLayout = ::Sm3dl::Renderer::PlaceUiOverlayLayout(
            width, height, modalLogicalWPost, modalLogicalHPost,
            upperScreenLogicalW, upperScreenLogicalH, activeLayoutPost);
        const auto &overlayRect = splitLayout.LowerRect;
        if (overlayRect.Valid()) {
          const bool closesOnB =
              !ovPost.AutoModalActive &&
              (bottomScreenOverlayTabs.ClosesOnB(titleProfile.OverlayZlTab, titleProfile.OverlayZrTab) ||
               titleProfile.HasLowerHudRegions());
          if (titleProfile.OverlayStyledModalChrome) {
            const uint8_t displayTab = bottomScreenOverlayTabs.DisplayActiveTab();
            Sm3dlNativeGame::SettingsMenuRuntime::BottomScreenModalChromeSpec spec{};
            spec.OverlayX = overlayRect.X;
            spec.OverlayY = overlayRect.Y;
            spec.OverlayWidth = overlayRect.Width;
            spec.OverlayHeight = overlayRect.Height;
            spec.WindowWidth = width;
            spec.WindowHeight = height;
            spec.BootPhase = ovPost.BootPhase;
            spec.ClosesOnB = closesOnB;
            spec.CursorActive = bottomScreenCursorActive;
            spec.CursorX = bottomScreenCursorX;
            spec.CursorY = bottomScreenCursorY;
            spec.ActiveTab = displayTab;
            spec.BaseTabLabel = titleProfile.OverlayBaseTabLabel;
            spec.ZlTabLabel = titleProfile.OverlayZlTab.Enabled()
                                  ? titleProfile.OverlayZlTab.Label
                                  : nullptr;
            spec.ZrTabLabel = titleProfile.OverlayZrTab.Enabled()
                                  ? titleProfile.OverlayZrTab.Label
                                  : nullptr;
            spec.StartTabLabel = titleProfile.OverlayStartTabLabel;
            spec.OpenProgress = centeredOverlayOpenProgress;
            spec.HasUpperCard =
                splitLayout.SplitsUpper && splitLayout.UpperRect.Valid();
            spec.UpperX = splitLayout.UpperRect.X;
            spec.UpperY = splitLayout.UpperRect.Y;
            spec.UpperWidth = splitLayout.UpperRect.Width;
            spec.UpperHeight = splitLayout.UpperRect.Height;
            spec.DimAlphaScale = activeLayoutPost.DimAlphaScale;
            spec.AutoModalMode = ovPost.AutoModalActive;
            spec.DarkRim = titleProfile.OverlayModalDarkRim &&
                           (ovPost.BootPhase || ovPost.AutoModalActive);
            spec.HideTouchCursorHint = titleProfile.OverlayHideTouchCursorHint;
            spec.HideFooterLegend = activeLayoutPost.HideFooterLegend;
            spec.UnDimBottomFraction = activeLayoutPost.UnDimBottomFraction;
            const auto &mp = titleProfile.ModalPanelTransform;
            if (upperModalPanelNow && !ovPost.BootPhase && !ovPost.AutoModalActive &&
                mp.Valid() && mp.HasCutout() && displayTab < 8U &&
                ((mp.ActiveTabMask & static_cast<uint8_t>(1U << displayTab)) != 0U)) {
              spec.HasSideCutout = true;
              spec.SideCutoutX = mp.CutoutX * static_cast<float>(width);
              spec.SideCutoutY = mp.CutoutY * static_cast<float>(height);
              spec.SideCutoutWidth = mp.CutoutWidth * static_cast<float>(width);
              spec.SideCutoutHeight = mp.CutoutHeight * static_cast<float>(height);
              spec.SideCutoutCornerChamfer = mp.CutoutCornerChamfer;
            }
            Sm3dlNativeGame::SettingsMenuRuntime::DrawBottomScreenModalChrome(spec);
            if (ovPost.AutoModalActive) {
              lastAutoModalChromeSpec = spec;
            }
            if (showMenuShortcutHint &&
                !(drewMenuShortcutHintPre && activeLayoutPost.DimAlphaScale <= 0.0F)) {
              Sm3dlNativeGame::SettingsMenuRuntime::DrawMenuShortcutHint(
                  width, height, shortcutHintAlpha,
                  Sm3dlNativeGame::SettingsMenu::ModalShortcutHintTopLeft(
                      activeLayoutPost.VerticalBias));
            }
          } else {
            auto *ovList = ImGui::GetForegroundDrawList();
            const ImVec2 pMin(overlayRect.X, overlayRect.Y);
            const ImVec2 pMax(overlayRect.X + overlayRect.Width,
                              overlayRect.Y + overlayRect.Height);
            ovList->AddRect(ImVec2(pMin.x - 3.0F, pMin.y - 3.0F),
                            ImVec2(pMax.x + 3.0F, pMax.y + 3.0F),
                            IM_COL32(20, 16, 12, 220), 6.0F, 0, 5.0F);
            ovList->AddRect(ImVec2(pMin.x - 1.5F, pMin.y - 1.5F),
                            ImVec2(pMax.x + 1.5F, pMax.y + 1.5F),
                            IM_COL32(232, 200, 120, 235), 4.0F, 0, 2.5F);
            if (bottomScreenCursorActive) {
              const float cx = overlayRect.X + (bottomScreenCursorX / 320.0F) * overlayRect.Width;
              const float cy = overlayRect.Y + (bottomScreenCursorY / 240.0F) * overlayRect.Height;
              const float r = std::max(8.0F, overlayRect.Height * 0.018F);
              ovList->AddCircle(ImVec2(cx, cy), r + 1.5F, IM_COL32(15, 12, 8, 220), 24, 3.5F);
              ovList->AddCircle(ImVec2(cx, cy), r, IM_COL32(255, 224, 110, 255), 24, 2.2F);
              ovList->AddCircleFilled(ImVec2(cx, cy), std::max(2.5F, r * 0.25F),
                                      IM_COL32(255, 248, 200, 255), 12);
            }
            std::string hintBuf;
            if (ovPost.BootPhase) {
              hintBuf = "D-Pad / A: Select   R-Stick + A: Touch";
            } else if (ovPost.AutoModalActive) {
              hintBuf = "[B] Back   R-Stick + A: Touch";
            } else {
              hintBuf = closesOnB ? "[B]/[-] Close" : "[-] Close";
              if (titleProfile.OverlayZlTab.Enabled()) {
                hintBuf += "   ZL: ";
                hintBuf += (titleProfile.OverlayZlTab.Label != nullptr && titleProfile.OverlayZlTab.Label[0] != '\0')
                               ? titleProfile.OverlayZlTab.Label
                               : "Tab 1";
              }
              if (titleProfile.OverlayZrTab.Enabled()) {
                hintBuf += "   ZR: ";
                hintBuf += (titleProfile.OverlayZrTab.Label != nullptr && titleProfile.OverlayZrTab.Label[0] != '\0')
                               ? titleProfile.OverlayZrTab.Label
                               : "Tab 2";
              }
              hintBuf += "   R-Stick + A: Touch/Drag";
            }
            const char *hintText = hintBuf.c_str();
            const float hintSize = std::max(14.0F, std::round(static_cast<float>(height) * 0.021F));
            ImFont *hintFont = ImGui::GetFont();
            const ImVec2 ts = hintFont != nullptr
                                  ? hintFont->CalcTextSizeA(hintSize, FLT_MAX, 0.0F, hintText)
                                  : ImVec2(hintSize * 20.0F, hintSize);
            const float padX = hintSize * 0.7F;
            const float padY = hintSize * 0.32F;
            const float hx = (static_cast<float>(width) - ts.x) * 0.5F;
            const float hy = std::min(pMax.y + std::max(10.0F, static_cast<float>(height) * 0.018F),
                                      static_cast<float>(height) - ts.y - padY * 2.0F - 4.0F);
            ovList->AddRectFilled(ImVec2(hx - padX, hy - padY),
                                  ImVec2(hx + ts.x + padX, hy + ts.y + padY),
                                  IM_COL32(14, 14, 18, 200), hintSize * 0.4F);
            ovList->AddText(hintFont, hintSize, ImVec2(hx, hy), IM_COL32(242, 238, 224, 245), hintText);
          }
        }
      } else if (ovPost.CornerVisible && titleProfile.OverlayStyledModalChrome) {
        const auto &mm =
            ovPost.AutoCornerCardActive && ovPost.AutoModeRule != nullptr
                ? ovPost.AutoModeRule->CardSpec
                : titleProfile.CornerMinimap;
        const bool hasMmCrop = mm.HasCrop();
        const float logicalW = hasMmCrop ? static_cast<float>(mm.CropRight - mm.CropLeft) : 320.0F;
        const float logicalH = hasMmCrop ? static_cast<float>(mm.CropBottom - mm.CropTop) : 240.0F;
        const bool pipTopRight =
            ovPost.AutoCornerCardActive
                ? !mm.CornerBottomRight
                : (titleProfile.BottomScreenCornerTopRight || !mm.CornerBottomRight);
        const auto pipRect = ::Sm3dl::Renderer::PlaceUiPictureInPicture(
            width, height, logicalW, logicalH, pipTopRight, mm.HeightFraction);
        if (pipRect.Valid()) {
          Sm3dlNativeGame::SettingsMenuRuntime::DrawCornerMinimapBezel(
              pipRect.X, pipRect.Y, pipRect.Width, pipRect.Height);
        }
      } else if (ovPost.QuickTapRule != nullptr) {
        Sm3dlNativeGame::SettingsMenuRuntime::DrawQuickTapPromptPill(
            ovPost.QuickTapRule->HintKeyLabel,
            ovPost.QuickTapRule->HintLabel,
            width, height,
            bottomScreenOverlayTabs.QuickTapPillAlpha);
      }
      // Behind-the-glyphs cinema subtitle scrim is now rendered directly into
      // the upper PICA color target before the first lifted caption draw (see
      // CtrWidescreenFilter::SetNextDrawBottomScrim) so lifted text stays full
      // brightness instead of being darkened by an overlay quad.
      subtitleStripBackdropAlpha = 0.0F;
    }
  }
  // Evaluate transition curtain AFTER RunGuestRefresh + PresentVisualFrame so
  // UpperFadeAlpha, stage/mode changes, and newly enqueued HD texture-pack
  // loads / GPU replacement uploads all reflect THIS exact visual frame before
  // deciding whether to overlay the ImGui black curtain.
  if (titleProfile.BottomScreenPictureInPicture) {
    const auto &transitionCheatsPost = StarboardCtr::GetTitleHooks().Cheats;
    const char *stagePtrPost =
        transitionCheatsPost.CurrentStageName != nullptr ? transitionCheatsPost.CurrentStageName() : nullptr;
    const char *modePtrPost =
        transitionCheatsPost.CurrentModeMarker != nullptr ? transitionCheatsPost.CurrentModeMarker() : nullptr;
    const std::string_view stageViewPost =
        stagePtrPost != nullptr ? std::string_view(stagePtrPost) : std::string_view{};
    const std::string_view modeViewPost =
        modePtrPost != nullptr ? std::string_view(modePtrPost) : std::string_view{};
    const bool stageChangedPost = !stageViewPost.empty() && stageViewPost != sceneTransitionPrevStage;
    const bool modeChangedPost = !modeViewPost.empty() && modeViewPost != sceneTransitionPrevMode;
    if (stageChangedPost) {
      drsStageChangeGeneration.fetch_add(1U, std::memory_order_release);
    }
    if (!stageViewPost.empty()) {
      sceneTransitionPrevStage.assign(stageViewPost);
    }
    if (!modeViewPost.empty()) {
      sceneTransitionPrevMode.assign(modeViewPost);
    }
    const bool lcdForceBlackPost =
        hostServicesStorage.has_value() &&
        hostServicesStorage->LcdForceBlack();
    const float guestFadeAlphaPost =
        transitionCheatsPost.GuestFadeAlpha != nullptr
            ? transitionCheatsPost.GuestFadeAlpha()
            : 0.0F;
    const uint32_t guestFadeColorRgbPost =
        transitionCheatsPost.GuestFadeColorRgb != nullptr
            ? (transitionCheatsPost.GuestFadeColorRgb() & 0x00FFFFFFU)
            : 0U;
    const bool guestBlackoutArmedPost =
        guestFadeAlphaPost >=
        Fast::Deko3d::TransitionCurtainDrainState::kBlackoutFadeAlphaThreshold;
    const bool upperFadeActiveNow =
        (singleScreenComposerStorage.has_value() &&
         singleScreenComposerStorage->UpperFadeAlpha() >= 0.85F) ||
        (widescreenFilterStorage.has_value() &&
         widescreenFilterStorage->UpperOpaqueFullscreenFadeActive()) ||
        guestFadeAlphaPost >= 0.85F;
    const bool solidBlackoutNow =
        lcdForceBlackPost ||
        (singleScreenComposerStorage.has_value() &&
         singleScreenComposerStorage->UpperFadeAlpha() >=
             Fast::Deko3d::TransitionCurtainDrainState::kBlackoutFadeAlphaThreshold) ||
        (widescreenFilterStorage.has_value() &&
         widescreenFilterStorage->UpperSolidBlackoutActive());
    const float upperFadeAlphaNow =
        std::max(
            singleScreenComposerStorage.has_value()
                ? singleScreenComposerStorage->UpperFadeAlpha()
                : (widescreenFilterStorage.has_value()
                       ? widescreenFilterStorage->UpperFadeAlpha()
                       : 0.0F),
            guestFadeAlphaPost);
    // Only genuine opaque dark blackouts (or an explicit guest fader blackout
    // signal) qualify for arming the transition curtain. While UpperBlackout is
    // true, Observe() draws CurtainAlpha=0 so 3D corner loading indicators stay
    // visible, and Deko3dOpaqueBlackoutActive remains gated on solidBlackoutNow.
    // Do NOT OR in PICA upperFadeAlphaNow >= 0.99F when widescreenFilter is
    // active, because textured fullscreen 256x512 capture/menu quads set
    // UpperFadeAlpha=1.0 while intentionally keeping UpperSolidBlackoutActive
    // false; treating them as blackouts flashes solid black over File Select.
    const bool upperBlackoutNow = solidBlackoutNow || guestBlackoutArmedPost;
    const bool upper3dSceneSeenNow =
        widescreenFilterStorage.has_value()
            ? widescreenFilterStorage->Upper3dSceneActive()
            : true;
    auto &packRuntime = ::Sm3dl::Renderer::AzaharTexturePackRuntime::Instance();
    const bool packActiveForCurtain =
        packRuntime.IsIndexReady() && packRuntime.HasIndexedTextures() &&
        (!Fast::Deko3dRendererSelected() || Fast::Deko3d::TexturePackActiveNow());
    const bool loadingPhaseForCurtain =
        !preparationScreen.Done() || holdPreservedTopAfterSavestateLoad;
    const uint32_t pendingTitlePrewarmJobsPre =
        (packActiveForCurtain && transitionCheatsPost.PendingScenePrewarmJobs != nullptr)
            ? transitionCheatsPost.PendingScenePrewarmJobs()
            : 0U;
    const uint32_t pendingPackLoadsPreDrain =
        packActiveForCurtain
            ? (packRuntime.PendingDemandLoadsCount() +
               packRuntime.PendingScenePrewarmLoadsCount() +
               pendingTitlePrewarmJobsPre)
            : 0U;
    // On the single frame exiting a qualified opaque blackout (or while
    // confirming final GPU upload completion on an active hold), pre-enable
    // transition curtain drain boost before draining the render stream so
    // Frame 1's PICA Prepare / ResolveTexture pass runs with the full
    // synchronous transition drain budget and reflects exact pending counts.
    const bool needRenderDrainForCurtain =
        packActiveForCurtain && !loadingPhaseForCurtain && !settingsMenuOpen &&
        !upperBlackoutNow &&
        (transitionCurtainDrain.PendingBlackoutExit() ||
         (transitionCurtainDrain.Holding() && pendingPackLoadsPreDrain == 0U));
    if (needRenderDrainForCurtain) {
      packRuntime.SetTransitionCurtainDrainActive(true);
      renderStream.Drain();
    }
    const uint32_t pendingTitlePrewarmJobsPost =
        (packActiveForCurtain && transitionCheatsPost.PendingScenePrewarmJobs != nullptr)
            ? transitionCheatsPost.PendingScenePrewarmJobs()
            : 0U;
    const Fast::Deko3d::TransitionCurtainDrainSignals curtainSignals{
        .UpperBlackout = upperBlackoutNow,
        .StageOrModeChanged = stageOrModeChangedPre || stageChangedPost || modeChangedPost,
        .LoadingPhase = loadingPhaseForCurtain,
        .PackActive = packActiveForCurtain,
        .PendingPackLoads = packActiveForCurtain
                                ? (packRuntime.PendingDemandLoadsCount() +
                                   packRuntime.PendingScenePrewarmLoadsCount() +
                                   pendingTitlePrewarmJobsPost)
                                : 0U,
        .PendingGpuUploads = packActiveForCurtain &&
                             Fast::Deko3d::HasPendingReplacementUploads(),
        .UpperFading = upperFadeAlphaNow >= 0.15F,
        .Upper3dSceneSeen = upper3dSceneSeenNow,
        .CompletedGpuUploads = packActiveForCurtain
                                   ? Fast::Deko3d::CompletedReplacementUploadsCount()
                                   : 0U,
    };
    const auto curtainState = transitionCurtainDrain.Observe(curtainSignals);
    lastFrameTransitionCurtainAlpha = curtainState.CurtainAlpha;
    if (upperBlackoutNow) {
      lastFrameTransitionCurtainRgb =
          guestBlackoutArmedPost ? guestFadeColorRgbPost : 0U;
    } else if (!curtainState.HoldBlackCurtain &&
               curtainState.CurtainAlpha <= 0.001F &&
               !transitionCurtainDrain.PendingBlackoutExit()) {
      lastFrameTransitionCurtainRgb = 0U;
    }
    packRuntime.SetTransitionCurtainDrainActive(curtainState.DrainBoostActive);
    Fast::SetDeko3dOpaqueBlackoutActive(
        solidBlackoutNow || curtainState.HoldBlackCurtain ||
        titleOverlayLastResult.OpaqueFullscreen);
    lastFrameOpaqueBlackout =
        solidBlackoutNow || curtainState.HoldBlackCurtain;
    const bool sceneTransitionSyncPost =
        sceneTransitionSyncTracker.Active() || curtainState.DrainBoostActive;
    lastFrameSceneTransitionActive = sceneTransitionSyncPost;
    lastFrameUpperFadeActive = upperFadeActiveNow || curtainState.HoldBlackCurtain;
    sceneTransitionActiveForRender.store(lastFrameSceneTransitionActive,
                                         std::memory_order_release);
    upperFadeActiveForRender.store(lastFrameUpperFadeActive,
                                   std::memory_order_release);
    packRuntime.SetSceneTransitionSync(
        sceneTransitionSyncPost,
        !curtainState.HoldBlackCurtain && sceneTransitionSyncTracker.BlockingWaitActive(),
        sceneTransitionSyncTracker.HiddenTransitionActive() ||
            curtainState.DrainBoostActive);
  }
  // Recompute and draw button hints AFTER PresentVisualFrame so they match the
  // guest frame just submitted (zero 1-guest-frame lag during wipes/fades).
  const auto postButtonHints = computeButtonHints(
      hideHudPostInput, Sm3dlNativeGame::SettingsMenuRuntime::IsOpen(),
      Sm3dlNativeGame::SettingsMenuRuntime::MiiPickerOpen(),
      Sm3dlNativeGame::SettingsMenuRuntime::HudScale());
  // Ensure title overlay runs if no host frame presented, then draw settings
  // menu and bottom-left toasts AFTER both pre-present and post-present
  // DrawMenuShortcutHint calls so toasts always stack cleanly above the live
  // [L3]+[R3] Settings pill on frame 1 and every subsequent frame.
  drawTitleOverlay();
  drawSettingsOverlay(preTitleUiOverlaySeconds);
  const bool drawTransitionCurtain =
      lastFrameTransitionCurtainAlpha > 0.001F && !settingsMenuOpen;
  auto drawTransitionCurtainQuad = [&]() {
    const int curtainAlphaByte = static_cast<int>(
        std::lround(std::clamp(lastFrameTransitionCurtainAlpha, 0.0F, 1.0F) * 255.0F));
    if (curtainAlphaByte > 0) {
      ImGui::GetForegroundDrawList()->AddRectFilled(
          ImVec2(0.0F, 0.0F),
          ImVec2(static_cast<float>(width), static_cast<float>(height)),
          IM_COL32(lastFrameTransitionCurtainRgb & 0xFFU,
                   (lastFrameTransitionCurtainRgb >> 8U) & 0xFFU,
                   (lastFrameTransitionCurtainRgb >> 16U) & 0xFFU,
                   curtainAlphaByte));
    }
  };
  // The first frames render under the preparation screen.
  if (guiFrameActive) {
    if (postButtonHints.HasVisible) {
      Sm3dlNativeGame::SettingsMenuRuntime::DrawButtonHints(
          width, height, 400.0F * postButtonHints.WideFactor,
          postButtonHints.Hints, postButtonHints.Strength);
    }
    if (drawTransitionCurtain) {
      drawTransitionCurtainQuad();
    }
#if defined(__SWITCH__)
    const bool postHintsTransition =
        singleScreenComposerStorage.has_value() &&
        (singleScreenComposerStorage->MapFadeActive() ||
         singleScreenComposerStorage->UpperCurtainActive());
    if (Sm3dlNativeGame::ShouldCacheSwitchStaticButtonHints(
            staticHintsCandidate, switchGuiFrameState.LateActivated,
            postHintsTransition, drawTransitionCurtain,
            postButtonHints.HasVisible,
            Sm3dlNativeGame::SettingsMenuRuntime::ButtonHintsAnimating())) {
      cachedStaticButtonHints.Valid = true;
      cachedStaticButtonHints.Width = width;
      cachedStaticButtonHints.Height = height;
      cachedStaticButtonHints.WideFactor = postButtonHints.WideFactor;
      cachedStaticButtonHints.Strength = postButtonHints.Strength;
      cachedStaticButtonHints.Hints = postButtonHints.Hints;
    } else {
      cachedStaticButtonHints.Valid = false;
    }
#endif
    preparationScreen.Draw(preparationStatus);
    gui->EndDraw();
  } else {
#if defined(__SWITCH__)
    const bool postHintsTransition =
        singleScreenComposerStorage.has_value() &&
        (singleScreenComposerStorage->MapFadeActive() ||
         singleScreenComposerStorage->UpperCurtainActive());
    const bool postMatchesCached =
        !drawTransitionCurtain &&
        reuseDeferredButtonHints && !postHintsTransition &&
        postButtonHints.HasVisible && cachedStaticButtonHints.Valid &&
        cachedStaticButtonHints.Width == width &&
        cachedStaticButtonHints.Height == height &&
        cachedStaticButtonHints.WideFactor == postButtonHints.WideFactor &&
        cachedStaticButtonHints.Strength == postButtonHints.Strength &&
        buttonHintsEqual(cachedStaticButtonHints.Hints, postButtonHints.Hints);
    if (postMatchesCached) {
      renderStream.Submit([] { Fast::ReplayDeferredGui(); });
      gui->CheckSaveCvars();
    } else if (postButtonHints.HasVisible || drawTransitionCurtain) {
      cachedStaticButtonHints.Valid = false;
      lastGuiWidth = width;
      lastGuiHeight = height;
      gui->StartDraw();
      if (postButtonHints.HasVisible) {
        Sm3dlNativeGame::SettingsMenuRuntime::DrawButtonHints(
            width, height, 400.0F * postButtonHints.WideFactor,
            postButtonHints.Hints, postButtonHints.Strength);
      }
      if (drawTransitionCurtain) {
        drawTransitionCurtainQuad();
      }
      gui->EndDraw();
    } else {
      if (reuseDeferredButtonHints) {
        cachedStaticButtonHints.Valid = false;
        renderStream.Submit([] { Fast::ResetDeferredGuiReplay(); });
      }
      gui->CheckSaveCvars();
    }
#else
    if (reuseDeferredButtonHints) {
      renderStream.Submit([] { Fast::ReplayDeferredGui(); });
    }
    gui->CheckSaveCvars();
#endif
  }
  presentSteps.Mark("gui_end_draw");
  const double passStepWorkMs = FastSecondsSince(hostFrameGuestStart) * 1000.0;
  // config/fps60_pair: a pass that ran a whole game step (both of its
  // refreshes, because the step takes longer than one display period)
  // presents two pictures from the render thread: the step picture, and one
  // display period later the in-between picture of the transition this step
  // prepared. NativePairCadenceController enforces even-parity whole steps,
  // keeps pair mode balanced (2, 2, 2, 2) instead of locking into a jittery
  // (2, 1, 2, 1) 40 Hz cycle, and exits cleanly back to (1, 1, 1, 1) once
  // step work returns within budget.
  const bool pairPass = pairCadence.DecidePairPass(
      pairModeEligible && !guestRefreshInterrupted,
      guestRefreshesRunThisPass, hostFrameCompletedStep,
      stepsCompletedThisPass, lastRefreshCompletedStep, passStepWorkMs);
  // Build a fresh, self-owned paired in-between ImDrawData on the game thread
  // right after gui->EndDraw() when a TitleNativeOverlay is active and visible
  // (and neither Settings nor Mii picker is open), advancing overlay time by
  // +1/60 s at visualAlpha = 0.5 while preserving step foreground chrome so
  // native overlays animate smoothly at 60 Hz in fps60_pair mode with zero
  // render-thread ImGui contention.
  std::function<void()> pairedInBetweenGuiReplay;
  if (pairPass && guiFrameActive && titleOverlayVisibleForFrame &&
      !settingsMenuOpen && !miiPickerOpen && preparationScreen.Done() &&
      fast3dGui != nullptr) {
    if (auto pairedDrawData =
            Sm3dlNativeGame::SettingsMenuRuntime::BuildPairedTitleOverlayDrawData(
                width, height, titleOverlaySeconds + (1.0 / 60.0), 0.5F)) {
      pairedInBetweenGuiReplay =
          fast3dGui->MakeDeferredGuiReplay(std::move(pairedDrawData));
    }
  }
  // Track single-step parity independently of pairModeEligible so
  // predictedDelayBucket stays exact even when fps60_pair=0 or early_frame_slot=1.
  if (!guestInterpolationEnabled) {
    gFrameDelayState.SingleStepConsecutiveNonStep = 0U;
    gFrameDelayState.SingleStepConsecutiveStep = 0U;
    gFrameDelayState.SingleStepParityNext = false;
  } else if (guestRefreshesRunThisPass > 0U && !guestRefreshInterrupted) {
    if (lastRefreshCompletedStep) {
      gFrameDelayState.SingleStepConsecutiveNonStep = 0U;
      if (guestRefreshesRunThisPass == 1U) {
        ++gFrameDelayState.SingleStepConsecutiveStep;
      } else {
        gFrameDelayState.SingleStepConsecutiveStep = 1U;
      }
      // In 30 Hz gameplay, a step is followed by a non-step refresh; in 60 Hz
      // screens where consecutive single refreshes each complete a step, the
      // next refresh also completes a step.
      gFrameDelayState.SingleStepParityNext =
          (gFrameDelayState.SingleStepConsecutiveStep >= 2U);
    } else {
      gFrameDelayState.SingleStepConsecutiveStep = 0U;
      gFrameDelayState.SingleStepConsecutiveNonStep += guestRefreshesRunThisPass;
      gFrameDelayState.SingleStepParityNext =
          (gFrameDelayState.SingleStepConsecutiveNonStep == 1U);
    }
  }
  const DelayBucket actualDelayBucket =
      !guestInterpolationEnabled
          ? DelayBucket::Native30
          : pairPass
                ? DelayBucket::Pair
                : hostFrameCompletedStep
                      ? DelayBucket::SingleStep
                      : DelayBucket::SingleNonStep;
  const uint64_t prevPassToken = gFrameDelayState.SubmittedPassToken;
  const uint64_t thisPassToken = ++gFrameDelayState.SubmittedPassToken;
  const int64_t submitEnterNs =
      std::chrono::steady_clock::now().time_since_epoch().count();
  const uint64_t submitWaitBefore = renderStream.GetWaitStats().SubmitWaitNanoseconds;
  renderStream.Submit([&, width, height, switchDockedNow,
                       presentationSerial = presentationFrameCount,
                       spikeGuestFrame = frameCount,
                       pollTime = CurrentStepPollTime(),
                       cadenceThirtyPair, pairPass,
                       delayBucket = actualDelayBucket,
                       recordHeadroom = delayEligible,
                       pacingPolicyEnabled = presentationPacingPolicy.Enabled,
                       passToken = thisPassToken,
                       pairElapsedSeconds = presentationElapsedSeconds,
                       pairedInBetweenGuiReplay = std::move(pairedInBetweenGuiReplay),
                       forcedScreenshot = std::exchange(pendingForcedScreenshot, {})] {
    const uint64_t workerIdleNow = renderStream.GetWaitStats().WorkerIdleNanoseconds;
    const double renderIdleMs =
        (gHasPrevRenderWorkerIdle && workerIdleNow >= gPrevRenderWorkerIdleNs)
            ? static_cast<double>(workerIdleNow - gPrevRenderWorkerIdleNs) / 1.0e6
            : 0.0;
    gPrevRenderWorkerIdleNs = workerIdleNow;
    gHasPrevRenderWorkerIdle = true;
    LastPairedPictureHeadroom() = {};
    if (!forcedScreenshot.empty()) screenshotState.ForcedPath = forcedScreenshot;
    if (rendererFrameSkipped) {
      capturedTemporalSample.reset();
      window.EndFrame();
      retiredVisualFrame.reset();
      ClearPrePreparedStep();
      realtimePacer.ResetDeadline();
      ResetRenderHeadroomTiming();
      ObserveFrameSpike(0U, false, 0.0, spikeGuestFrame, true);
      return;
    }
    const uint32_t screenshotsBefore = screenshotState.WrittenCount;
    MaybeWriteFramebufferScreenshot(
        hostArgs, api, width, height,
        static_cast<uint32_t>(presentationSerial), screenshotState,
        capturedTemporalSample ? &*capturedTemporalSample : nullptr);
    if (screenshotState.WrittenCount != screenshotsBefore) {
      screenshotDrsGraceFrames = 4U;
    }
    capturedTemporalSample.reset();
    const uint8_t presentedKind = renderFrameKind;
    FinishRenderFrameCost();
    UpdateSwitchHandheldClocks(switchDockedNow);
    const bool thirtyStep =
        cadenceThirtyPair &&
        presentedKind ==
            static_cast<uint8_t>(Sm3dlNativeGame::RenderFrameKind::Step);
#if defined(__SWITCH__)
    // Enabled by default (opt-out via config/vsync_lock_drain containing 0):
    // drains the 3-image NVFlinger swapchain from FIFO depth 2 -> 1 once on
    // initial VSync lock / resume so acquire_wait_ms stays near 0 ms,
    // InputFrameDelay stays active (-27 ms input lag), and DRS never sees
    // false tail-late penalties. Mid-gameplay backlog checks use CPU
    // acquire_wait_ms directly so phase slewing never false-triggers a drain.
    static const bool kSwitchVsyncLockDrainEnabled = [] {
      const auto path = StarboardCtr::GetTitleHooks().Identity.SwitchConfigPath(
          "vsync_lock_drain");
      std::ifstream f(path);
      if (!f.good()) return true;
      std::string word;
      f >> word;
      return word != "0" && word != "off" && word != "false";
    }();
    if (kSwitchVsyncLockDrainEnabled) {
      if (Fast::Deko3dRendererSelected()) {
        const uint32_t swapImages = Fast::Deko3dSwapchainImageCount();
        realtimePacer.ConfigureVsyncLockDrain(vsyncClock.Source(), swapImages);
        const auto vsyncSnap = vsyncClock.Read();
        const bool hiddenOrEarlyBoot =
            Fast::Deko3dOpaqueBlackoutActive() ||
            upperFadeActiveForRender.load(std::memory_order_relaxed) ||
            (presentationSerial < 16U &&
             !Sm3dlNativeGame::Sm3dlPicaLastPictureHad3dDraws());
        if (!thirtyStep &&
            ThreadSwapchainBacklogDrainTracker().Observe(
                vsyncSnap.Valid, vsyncClock.Source(), swapImages,
                Fast::Deko3dLastCpuAcquireWaitMs(), spikeGpuMs,
                Fast::Deko3dLastGpuAcquireWaitMs(),
                Fast::Deko3dLastTailFinishedBeforeSwap(),
                hiddenOrEarlyBoot)) {
          realtimePacer.RequestSwapchainBacklogDrain();
        }
      } else {
        realtimePacer.ConfigureVsyncLockDrain(vsyncClock.Source(), 3U);
      }
    }
#endif
    const uint64_t deadlineMissesBefore = realtimePacer.Stats().DeadlineMisses;
    const auto waitStart = FastClockNow();
    CpuProbe::Scope cpuPacing(CpuProbe::Phase::Pacing);
    Fast::GlPerf::Mark(Fast::GlPerf::Stage::Pacing);
    // Locked 30: a step two periods after the previous picture, and a late
    // one rebases the clock (hold 3 then 2, 2... instead of 3 then 1).
    {
      Sm3dlNativeGame::HangWatch::StageScope hangPacer(
          Sm3dlNativeGame::HangWatch::Stage::RenderPacer);
      const bool isInBetweenPicture =
          presentedKind ==
              static_cast<uint8_t>(Sm3dlNativeGame::RenderFrameKind::Full) ||
          presentedKind ==
              static_cast<uint8_t>(Sm3dlNativeGame::RenderFrameKind::Reduced) ||
          presentedKind ==
              static_cast<uint8_t>(Sm3dlNativeGame::RenderFrameKind::Dropped);
      const bool allowStepPrePrepare =
          stepPrePrepareEnabled && !cadenceThirtyPair && isInBetweenPicture &&
          !interpolationBypassForPrePrepare.load(std::memory_order_acquire);
      struct PacerBeforeWait {
        NativeA32WindowSession* Session;
        uint64_t Serial;
        bool ReleaseSlot;
        bool PrePrepare;
      } ctx{this, presentationSerial, earlyFrameSlot, allowStepPrePrepare};
      const bool resyncLateRefresh =
          thirtyStep ||
          (!guestInterpolationEnabled && realtimePacer.TargetRateHz() >= 60U);
      realtimePacer.WaitForNextRefresh(
          thirtyStep ? 2U : 1U, resyncLateRefresh,
          [](void* user, std::chrono::steady_clock::time_point deadline) {
            auto& c = *static_cast<PacerBeforeWait*>(user);
            c.Session->PublishPresentationDeadline(c.Serial, deadline);
            if (c.ReleaseSlot) {
              c.Session->renderStream.ReleaseFrameSlot();
            }
            if (c.PrePrepare) {
              c.Session->TryPrePrepareNextStepDuringPacerWait(deadline);
            }
          },
          &ctx);
    }
    cpuPacing.Stop();
    const double pacerWaitSeconds = FastSecondsSince(waitStart);
    const double pacerWaitMs = pacerWaitSeconds * 1000.0;
    const bool deadlineMissed =
        realtimePacer.Stats().DeadlineMisses != deadlineMissesBefore;
    rendererTiming->PacingWaitSeconds += pacerWaitSeconds;
    const auto swapStart = FastClockNow();
    {
      Sm3dlNativeGame::HangWatch::StageScope hangSwap(
          Sm3dlNativeGame::HangWatch::Stage::RenderSwap);
      window.EndFrame();
    }
    // An acquire inside the swap (a frame that never drew to the window) is
    // not part of the next frame's render-thread time.
    (void)RenderWaitClock().Take();
    lastSwapMs = FastSecondsSince(swapStart) * 1000.0;
#if defined(__SWITCH__)
    const bool gpuOnTime =
        Fast::Deko3dRendererSelected()
            ? Fast::Deko3dLastTailFinishedBeforeSwap()
            : !deadlineMissed;
#else
    const bool gpuOnTime = !deadlineMissed;
#endif
    const double periodMs =
        (realtimePacer.TargetRateHz() > 0U
             ? 1000.0 / static_cast<double>(realtimePacer.TargetRateHz())
             : 1000.0 / 60.0) *
        (thirtyStep ? 2.0 : 1.0);
    const double gpuWallSlackMs = Sm3dlNativeGame::ComputeRenderGpuWallSlackMs(
        periodMs, renderIdleMs, spikeRenderBusyMs, spikeGpuMs, pacerWaitMs,
        lastSwapMs);
    PushPresentedTimestampNow();
    const uint64_t lateStepsBefore = cadenceGovernor.Stats().LateSteps;
    ObservePresentCadence(presentedKind, pacerWaitMs);
    const bool stepLate = cadenceGovernor.Stats().LateSteps != lateStepsBefore;
    const bool presentOrVsyncMissed = ObserveRenderHeadroomPresentMissed(
        vsyncClock.Read(), pacerVsyncConfigured,
        realtimePacer.Enabled() ? realtimePacer.TargetRateHz() : 60U,
        thirtyStep);
    const bool headroomDeadlineMissed =
        deadlineMissed || presentOrVsyncMissed || stepLate;
    ObserveFrameSpike(presentedKind, thirtyStep, pacerWaitMs,
                      spikeGuestFrame, false);
    retiredVisualFrame.reset();
    const bool stepPicture =
        presentedKind == static_cast<uint8_t>(Sm3dlNativeGame::RenderFrameKind::Step);
    const bool pairing = pairPass && stepPicture && InBetweenVisualSampleReady();
    // With config/fps60_lead the step picture is the newest step itself;
    // with half lead (h) it is half way to it and the in-between slot shows it.
    const int leadMode = Sm3dlNativeGame::Sm3dlPicaVisualLeadMode();
    const auto swappedAt = std::chrono::steady_clock::now();
    if (!guestInterpolationEnabled) {
      if (stepPicture) {
        inputLatency.StepPresented(pollTime, false, swappedAt);
      }
    } else if (pairing) {
      if (leadMode == 1) {
        inputLatency.InBetweenPresented(pollTime, swappedAt);
      } else {
        inputLatency.StepPresented(pollTime, leadMode == 0, swappedAt);
      }
    } else if (stepPicture) {
      const int effectiveLeadMode =
          (leadMode == 1 && !latestVisualTransitionContinuous) ? 2 : leadMode;
      inputLatency.SingleStepPresented(pollTime, effectiveLeadMode, swappedAt);
    } else if (presentedKind == static_cast<uint8_t>(Sm3dlNativeGame::RenderFrameKind::Full) ||
               presentedKind == static_cast<uint8_t>(Sm3dlNativeGame::RenderFrameKind::Reduced)) {
      inputLatency.SingleInBetweenPresented(swappedAt);
    }
    if (pairing) {
      PresentPairedInBetweenPicture(width, height, presentationSerial + 1U,
                                    pairElapsedSeconds + 1.0 / 60.0,
                                    spikeGuestFrame, pairedInBetweenGuiReplay);
      const auto pairSwappedAt = std::chrono::steady_clock::now();
      if (leadMode == 0) inputLatency.InBetweenPresented(pollTime, pairSwappedAt);
      if (leadMode == 1) inputLatency.FullPresented(pollTime, pairSwappedAt);
    }
    const double stepPrePrepareWaitMs = std::exchange(lastStepPrePrepareWaitMs, 0.0);
    if (recordHeadroom && (realtimePacer.Enabled() || pacingPolicyEnabled)) {
      Sm3dlNativeGame::InputFrameDelay::RenderHeadroomSample sample{};
      sample.RenderIdleMs = renderIdleMs;
      sample.PacerWaitMs = pacerWaitMs;
      sample.GpuWallSlackMs = gpuWallSlackMs;
      sample.PrePrepareWaitMs = stepPrePrepareWaitMs;
      sample.GpuFinishedBeforeSwap = gpuOnTime;
      sample.DeadlineMissed = headroomDeadlineMissed;
      sample.GpuMs = spikeGpuMs;
      sample.PeriodMs = periodMs;
      if (pairing && LastPairedPictureHeadroom().Valid) {
        sample.PacerWaitMs =
            std::min(sample.PacerWaitMs, LastPairedPictureHeadroom().PacerWaitMs);
        sample.GpuWallSlackMs =
            std::min(sample.GpuWallSlackMs, LastPairedPictureHeadroom().GpuWallSlackMs);
        sample.GpuFinishedBeforeSwap =
            sample.GpuFinishedBeforeSwap && LastPairedPictureHeadroom().GpuFinishedBeforeSwap;
        sample.DeadlineMissed =
            sample.DeadlineMissed || LastPairedPictureHeadroom().DeadlineMissed;
        sample.GpuMs =
            std::max(sample.GpuMs, LastPairedPictureHeadroom().GpuMs);
        if (LastPairedPictureHeadroom().PeriodMs > 0.0) {
          sample.PeriodMs = sample.PeriodMs > 0.0
                                ? std::min(sample.PeriodMs, LastPairedPictureHeadroom().PeriodMs)
                                : LastPairedPictureHeadroom().PeriodMs;
        }
      }
      gRenderHeadroomQueue.Push(delayBucket, sample);
    }
    gLastRenderFinishedNs.store(
        std::chrono::steady_clock::now().time_since_epoch().count(),
        std::memory_order_relaxed);
    gLastRenderFinishedToken.store(passToken, std::memory_order_release);
  }, true);
  {
    const double submitWaitMs =
        static_cast<double>(renderStream.GetWaitStats().SubmitWaitNanoseconds - submitWaitBefore) / 1.0e6;
    double gameObservedRenderIdleMs = 0.0;
    if (submitWaitMs <= 0.0 && !earlyFrameSlot &&
        renderStream.CurrentMode() ==
            Sm3dlNativeGame::NativeRenderCommandStream::Mode::Worker &&
        renderStream.MaxFramesInFlight() == 1U && prevPassToken != 0U) {
      if (gLastRenderFinishedToken.load(std::memory_order_acquire) == prevPassToken) {
        const int64_t finishedNs =
            gLastRenderFinishedNs.load(std::memory_order_relaxed);
        if (finishedNs > 0 && submitEnterNs > finishedNs) {
          gameObservedRenderIdleMs = std::min(
              50.0, static_cast<double>(submitEnterNs - finishedNs) / 1.0e6);
        }
      }
    }
    const bool pairBoundaryMatches =
        !guestInterpolationEnabled ||
        (pairPass == gFrameDelayState.LastSubmittedWasPair);
    if (delayEligible && pairBoundaryMatches) {
      inputFrameDelay.Observe(actualDelayBucket, submitWaitMs,
                              effectiveDelayFromBoundaryMs,
                              expectedCrossBoundaryMs,
                              gameObservedRenderIdleMs);
    } else if (!pairBoundaryMatches) {
      inputFrameDelay.NotifyCadenceChange(actualDelayBucket);
    }
    gFrameDelayState.PrevPassRenderIdleMs = gameObservedRenderIdleMs;
    gFrameDelayState.LastPassCrossBoundaryActive =
        delayEligible && expectedCrossBoundaryMs > 0.0;
    gFrameDelayState.PrevSubmittedEndSerialValid =
        gFrameDelayState.LastSubmittedEndSerialValid;
    gFrameDelayState.PrevSubmittedEndSerial =
        gFrameDelayState.LastSubmittedEndSerial;
    gFrameDelayState.PrevSubmittedWasPair =
        gFrameDelayState.LastSubmittedWasPair;
    gFrameDelayState.LastSubmittedEndSerialValid = true;
    gFrameDelayState.LastSubmittedEndSerial =
        pairPass ? (presentationFrameCount + 1U) : presentationFrameCount;
    gFrameDelayState.LastSubmittedWasPair = pairPass;
    gFrameDelayState.LastSubmittedBucket = actualDelayBucket;
    gFrameDelayState.LastSubmittedDelayEligible = delayEligible;
    frameSlotWaitTotalMs += submitWaitMs;
#if !defined(__SWITCH__)
    // SM3DL_FRAME_DELAY_DEBUG=1: each pass's pair flag, wait and delay.
    static const bool frameDelayDebug = [] {
      const char *value = std::getenv("SM3DL_FRAME_DELAY_DEBUG");
      return value != nullptr && value[0] == '1';
    }();
    if (frameDelayDebug && runFrameCount % 30U == 0U) {
      std::fprintf(stderr, "SM3DL_FRAME_DELAY host_frames=%llu pair=%d refreshes=%u wait_ms=%.2f delay_ms=%.2f cross_ms=%.2f idle_ms=%.2f\n",
                   static_cast<unsigned long long>(runFrameCount), pairPass ? 1 : 0,
                   static_cast<unsigned>(guestRefreshesRunThisPass), submitWaitMs,
                   actualSleptDelayMs, expectedCrossBoundaryMs, gameObservedRenderIdleMs);
    }
#endif
  }
  presentSteps.Mark("render_end_frame");
  picaSemanticTrace.RecordFrameBoundary(
      presentationFrameCount, frameCount, guestRefreshesDue != 0U);
  phaseTiming.PresentSeconds += FastSecondsSince(phaseStart);
  cpuPresent.Stop();
  ++presentationFrameCount;
  // The in-between picture of a pair has its own number (screenshots).
  if (pairPass) {
    ++presentationFrameCount;
    ++pairPassCount;
  }
  ++runFrameCount;
  Sm3dlNativeGame::HangWatch::Mark(Sm3dlNativeGame::HangWatch::Stage::FrameEnd);
  if (guestProfiler.Active()) {
    // Guest profile by frame sampling: in the measured frames the profile
    // receives all blocks; in the others the original callback with the hook
    // filter is restored, and the game runs at normal speed.
    const bool sample = guestProfiler.OnHostFrame(runFrameCount);
    if (sample != guestProfilerInstalled && processStorage) {
      guestProfilerInstalled = sample;
      const bool forAll =
          launch.ProfileA32Blocks || widescreenProjection.TraceA32Blocks;
      if (sample) {
        processStorage->SetBlockEntryCallback(
            &Sm3dlNativeGame::GuestBlockProfiler::OnBlockEntry, &guestProfiler,
            std::vector<uint32_t>{});
        nativeCandidateDispatch.BlockEntry =
            &Sm3dlNativeGame::GuestBlockProfiler::OnBlockEntry;
        nativeCandidateDispatch.BlockEntryUser = &guestProfiler;
        nativeBlockEntryPcs = {};
      } else {
        processStorage->SetBlockEntryCallback(
            &ApplyNativeWidescreenProjectionPolicy, &widescreenProjection,
            forAll ? std::vector<uint32_t>{} : blockEntryHooks);
        nativeCandidateDispatch.BlockEntry = &ApplyNativeWidescreenProjectionPolicy;
        nativeCandidateDispatch.BlockEntryUser = &widescreenProjection;
        nativeBlockEntryPcs = forAll ? std::span<const uint32_t>{}
                                     : std::span<const uint32_t>{blockEntryHooks};
      }
      nativeCandidateDispatch.BlockEntryPcs = nativeBlockEntryPcs;
      nativeCandidateDispatch.MassAotBlockEntryFilter =
          Sm3dlNativeGame::BuildSm3dlMassAotPcFilter(nativeBlockEntryPcs,
                                                     nativeBlockEntryPcs.empty());
      guestProfiler.Interrupt();
    }
  }
#if !defined(__SWITCH__)
  // SM3DL_LATENCY_LOG=1: the input delay figures every 300 host frames.
  {
    static const bool latencyLog = [] {
      const char *value = std::getenv("SM3DL_LATENCY_LOG");
      return value != nullptr && value[0] == '1';
    }();
    // SM3DL_GX_LOG=1: the GX worker's counters every 300 host frames
    // (the console's perf.txt fields gx_jobs, gx_holds, gx_hold_refreshes).
    static const bool gxLog = [] {
      const char *value = std::getenv("SM3DL_GX_LOG");
      return value != nullptr && value[0] == '1';
    }();
    if (gxLog && runFrameCount % 300U == 0U && gxWorkerStorage.has_value() && gxWorkerStorage->Enabled()) {
      static Sm3dlNativeGame::NativePicaGxWorkerStats last{};
      const auto gx = gxWorkerStorage->Stats();
      static uint64_t lastResolves = 0U;
      const uint64_t resolves = Sm3dlNativeGame::NativeA32DeferredReadResolves();
      std::fprintf(stderr, "SM3DL_GX host_frames=%llu jobs=%llu work_ms=%.1f holds=%llu hold_refreshes=%llu deferred_resolves=%llu early=%llu\n",
                   static_cast<unsigned long long>(runFrameCount),
                   static_cast<unsigned long long>(gx.Jobs - last.Jobs),
                   static_cast<double>(gx.WorkNanoseconds - last.WorkNanoseconds) / 1.0e6,
                   static_cast<unsigned long long>(gx.Holds - last.Holds),
                   static_cast<unsigned long long>(gx.HoldRefreshes - last.HoldRefreshes),
                   static_cast<unsigned long long>(resolves - lastResolves),
                   static_cast<unsigned long long>(gx.EarlyReleases - last.EarlyReleases));
      last = gx;
      lastResolves = resolves;
    }
    if (latencyLog && runFrameCount % 300U == 0U) {
      const auto lag = inputLatency.Take();
      std::fprintf(stderr,
                   "SM3DL_LATENCY host_frames=%llu first_ms=%.1f first_max_ms=%.1f full_ms=%.1f "
                   "full_max_ms=%.1f samples=%zu frame_delay_ms=%.2f\n",
                   static_cast<unsigned long long>(runFrameCount), lag.FirstMedianMs, lag.FirstMaxMs,
                   lag.FullMedianMs, lag.FullMaxMs, lag.Samples, inputFrameDelayTotalMs / 300.0);
      inputFrameDelayTotalMs = 0.0;
    }
  }
#endif
#if defined(__SWITCH__)
  gSwitchRuntimeHostFrames = runFrameCount;
  gSwitchRuntimeGuestFrames = frameCount;
  Sm3dlNativeGame::Sm3dlWholeAotGcovFrame(runFrameCount);
  FlushPeriodicPerfLog(api);
  // Write once at the first frame, once after initial preparation once the
  // guest has advanced past startup (so deko3d receipts still show live
  // host_frames/guest_frames > 1 without repeating synchronous SD writes every
  // 10 seconds during gameplay), and once when a persistent GL geometry cache
  // is first observed.
  const bool needPostPrepReceipt =
      !switchRuntimeReceiptPostPrepWritten && runFrameCount >= 120U &&
      preparationScreen.Done();
  if (runFrameCount == 1U || needPostPrepReceipt ||
      (!gSwitchPicaGeometryCacheObserved && gSwitchPicaGeometryCacheEnabled)) {
    const auto wholeAotStats =
        Sm3dlNativeGame::GetSm3dlCompiledFunctionStats();
    gSwitchWholeAotBlockLimitExits =
        wholeAotStats.WholeAotBlockLimitExits;
    const auto picaBackend = api.GetNativePicaBackendStats();
    gSwitchPicaGeometryCacheEnabled =
        picaBackend.GeometryCacheEnabled;
    gSwitchPicaGeometryPersistentDraws =
        picaBackend.GeometryPersistentDraws;
    gSwitchPicaGeometryPersistentUploads =
        picaBackend.GeometryPersistentUploads;
    gSwitchPicaGeometryRegistryEntries =
        picaBackend.GeometryRegistryEntries;
    const bool observedNow =
        gSwitchPicaGeometryPersistentDraws != 0U &&
        gSwitchPicaGeometryPersistentUploads != 0U &&
        gSwitchPicaGeometryRegistryEntries != 0U;
    const bool newlyObserved = observedNow && !gSwitchPicaGeometryCacheObserved;
    gSwitchPicaGeometryCacheObserved = observedNow;
    if (runFrameCount == 1U || newlyObserved || needPostPrepReceipt) {
      if (needPostPrepReceipt) {
        switchRuntimeReceiptPostPrepWritten = true;
      }
      WriteSwitchBootStage("runtime_running");
    }
  }
#endif
  const auto completedFrameTime = std::chrono::steady_clock::now();
  if (!preparationScreen.Done()) {
    preparationScreen.ObserveFrame(
        std::chrono::duration<double, std::milli>(completedFrameTime - lastCompletedFrameTime).count(),
        completedFrameTime);
    if (preparationScreen.Done()) {
      Fast::Deko3d::SetBootPrepDone(true);
      const auto &fsCounters = Sm3dlNativeGame::GetHitchFileReadCounters();
      syncFsReadsAtPrepDone.store(
          fsCounters.SyncDiskCalls.load(std::memory_order_relaxed),
          std::memory_order_relaxed);
      syncFsPrepDoneCaptured.store(true, std::memory_order_relaxed);
#if defined(__SWITCH__)
      Sm3dlNativeGame::EndSwitchBootFastLoad();
      ::Sm3dl::Renderer::AzaharTexturePackRuntime::Instance().NotifyBootPreparationDone();
      WriteSwitchBootStage("preparation_done");
#endif
      std::fprintf(stderr,
                   "SM3DL_INITIAL_PREPARATION parts=%zu startup_seconds=%.3f wait_seconds=%.3f "
                   "first_frames=%u first_frames_seconds=%.3f\n",
                   preparationScreen.Parts(), preparationScreen.StartupSeconds(),
                   preparationScreen.WaitSeconds(),
                   preparationScreen.FirstFrames(), preparationScreen.FirstFramesSeconds());
    }
  }
  lastCompletedFrameTime = completedFrameTime;
  if (!benchmarkMeasurementStarted && preparationScreen.Done() &&
      runFrameCount >= hostArgs.BenchmarkWarmupFrames) {
    benchmark.MeasurementStart = completedFrameTime;
    benchmark.MeasurementEnd = completedFrameTime;
    benchmarkMeasurementStarted = true;
    if (cpuProbeRequested) CpuProbe::Thread.StartAt(CpuProbe::Read());
  } else if (benchmarkMeasurementStarted &&
             runFrameCount > hostArgs.BenchmarkWarmupFrames) {
    const auto currentPhases = phaseTiming.Values();
    std::array<double, 15> delta{};
    for (size_t i=0; i<delta.size(); ++i) {
      delta[i]=currentPhases[i]-phaseBeforeFrame[i];
      benchmark.PhaseSeconds[i]+=delta[i];
    }
    const double nestedGuest=phaseTiming.GuestInsidePicaSubmitSeconds-nestedGuestBeforeFrame;
    benchmark.NestedGuestSeconds+=nestedGuest;
    benchmark.GuestClockSeconds+=phaseTiming.GuestClockSeconds-guestClockBeforeFrame;
    const Sm3dlNativeGame::PreBackendBudget budget{
      delta[0],delta[7],nestedGuest,delta[8],delta[2],delta[3],delta[5],delta[6]};
    if(budget.Valid()) benchmark.PreBackendTimes.RecordMilliseconds(budget.Total()*1000.0);
    else ++benchmark.InvalidPreBackendIntervals;
    // Present includes pacing. Visual presentation includes backend/replay.
    // Remove each inclusive scope once; keep unclassified host/UI work visible.
    const double envelope=std::chrono::duration<double>(completedFrameTime-benchmark.MeasurementEnd).count()
        -delta[4]-delta[11]-delta[13];
    benchmark.PreBackendEnvelopeTimes.RecordMilliseconds(envelope*1000.0);
    benchmark.UnattributedSeconds+=envelope-budget.Total();
    if (benchmarkFrameTimes) {
      auto phases = phaseTiming.Values();
      for (size_t i = 0; i < phases.size(); ++i)
        phases[i] = (phases[i] - phaseBeforeFrame[i]) * 1000.0;
      benchmark.SlowFrames.Record(runFrameCount, std::chrono::duration<double, std::milli>(
          completedFrameTime - benchmark.MeasurementEnd).count(), phases);
      benchmarkFrameTimes->RecordMilliseconds(
          std::chrono::duration<double, std::milli>(
              completedFrameTime - benchmark.MeasurementEnd).count());
    }
    benchmark.MeasurementEnd = completedFrameTime;
    ++benchmark.MeasuredFrames;
    if (cpuProbeRequested) benchmarkCpuPhases = CpuProbe::Thread.Snapshot();
  }
  for (const auto &action : launch.SavestateActions) {
    if (runFrameCount == static_cast<uint64_t>(action.RunFrame) + 1U) {
      savestateLibrary->Request(
          {action.Load ? Sm3dlNativeGame::SavestateRequestKind::Load
                       : Sm3dlNativeGame::SavestateRequestKind::Save,
           action.WithSettings, action.Path});
    }
  }
  if (!guestRefreshInterrupted) {
    const auto prevSavestateOutcome = savestateLibrary->LastOutcome();
    ServiceSavestateRequests();
    const auto nextSavestateOutcome = savestateLibrary->LastOutcome();
    if (nextSavestateOutcome.has_value() &&
        (!prevSavestateOutcome.has_value() ||
         nextSavestateOutcome->When != prevSavestateOutcome->When ||
         nextSavestateOutcome->Message != prevSavestateOutcome->Message ||
         nextSavestateOutcome->Success != prevSavestateOutcome->Success)) {
      std::string toast;
      if (nextSavestateOutcome->Success) {
        if (nextSavestateOutcome->Message.rfind("State saved", 0U) == 0U ||
            nextSavestateOutcome->Message.rfind("State and settings saved", 0U) == 0U) {
          toast = "State saved";
        } else if (nextSavestateOutcome->Message.rfind("State loaded", 0U) == 0U ||
                   nextSavestateOutcome->Message.rfind("State and settings loaded", 0U) == 0U) {
          toast = "State loaded";
        } else {
          toast = nextSavestateOutcome->Message;
        }
      } else {
        toast = nextSavestateOutcome->Message;
        if (const size_t nl = toast.find('\n'); nl != std::string::npos) {
          toast.resize(nl);
        }
        if (toast.size() > 72U) {
          toast.resize(69U);
          toast += "...";
        }
      }
      if (!toast.empty()) {
        Sm3dlNativeGame::SettingsMenuRuntime::NotifyStatusToast(std::move(toast));
      }
    }
    ServiceAutoSavestate(presentationElapsedSeconds, hostGuiVisible);
  }
  {
    if (Sm3dlNativeGame::ShouldCaptureNativeA32AutomatedState(
            launch.SaveStateFrameAvailable,
            automatedStateSaved || automatedStateSaveFailed, runFrameCount,
            launch.SaveStateFrame)) {
      const auto outcome =
          SaveState(launch.SaveStatePath, launch.SaveStateWithSettings);
      if (outcome == SaveStateOutcome::Saved) {
        automatedStateSaved = true;
        automatedStateSavedAtRunFrame = runFrameCount - 1U;
        automatedStateSavedAtGuestFrame = frameCount;
      } else if (outcome == SaveStateOutcome::Failed) {
        automatedStateSaveFailed = true;
      }
    }
  }
  StarboardCtr::HdRumble::SetPaused(
      Sm3dlNativeGame::SettingsMenuRuntime::HoldsGame() || hostGuiVisible);
  const bool nonCourseScene =
      singleScreenComposerStorage.has_value() &&
      singleScreenComposerStorage->Scene() !=
          Sm3dlNativeGame::CtrSingleScreenScene::Course;
  StarboardCtr::HdRumble::SetGameplaySuppressed(nonCourseScene);
  const float rumbleDtSeconds =
      (pairPass && hostFrameCompletedStep && presentationElapsedSeconds > (1.0 / 60.0))
          ? std::max(1.0F / 120.0F, static_cast<float>(presentationElapsedSeconds - (1.0 / 60.0)))
          : static_cast<float>(presentationElapsedSeconds);
  StarboardCtr::HdRumble::TickHostFrame(rumbleDtSeconds);
  if (hostArgs.FrameLimit > 0 && runFrameCount >= hostArgs.FrameLimit)
    scriptedExit = true;  // before the close the render thread may observe
  ApplyWindowDemoFrameLimit(hostArgs, window, runFrameCount);
  return true;
}

void NativeA32WindowSession::UpdateSwitchHandheldClocks(bool switchDockedNow) noexcept {
  handheldClockLastDocked = switchDockedNow;
#if defined(__SWITCH__)
  if (!Sm3dlNativeGame::SwitchApmInitialized()) {
    return;
  }
  const uint32_t targetRateHz =
      (realtimePacerStorage.has_value() && realtimePacerStorage->TargetRateHz() != 0U)
          ? realtimePacerStorage->TargetRateHz()
          : 60U;
  const double frameBudgetMs = 1000.0 / static_cast<double>(targetRateHz);
  const bool drsDroppedNow =
      dynamicResolutionActive && dynamicResolution.Level() > 0U;
  const bool blackoutNow = Fast::Deko3dOpaqueBlackoutActive();
  const double clockGpuMs =
      (handheldClockSampleValid && !handheldClockSampleDroppedOnly)
          ? handheldClockSampleGpuMs
          : 0.0;
  const bool isInterpGpuSample =
      visualInterpolationEnabled && handheldClockSampleValid &&
      !handheldClockSampleDroppedOnly &&
      (handheldClockSampleKind ==
           static_cast<uint8_t>(Sm3dlNativeGame::RenderFrameKind::Full) ||
       handheldClockSampleKind ==
           static_cast<uint8_t>(Sm3dlNativeGame::RenderFrameKind::Reduced));
  const bool tailLateNow =
      Fast::Deko3dRendererSelected() &&
      gLatestFilteredGpuTailLate.load(std::memory_order_acquire);
  const bool rawTailMissedSwapNow =
      Fast::Deko3dRendererSelected() &&
      gLatestRawTailMissedSwap.load(std::memory_order_acquire);
  const bool interpDroppedNow =
      handheldClockSampleDropped ||
      (visualInterpolationEnabled && cadenceGovernor.DropsInBetween());
  const bool fastLoadActiveNow = Sm3dlNativeGame::IsSwitchFastLoadBoostActive();
  const uint32_t desiredCfg = handheldClockController.Update(
      switchDockedNow, clockGpuMs, frameBudgetMs, drsDroppedNow, blackoutNow,
      Sm3dlNativeGame::SettingsMenuRuntime::HandheldGpuModeSetting(),
      Sm3dlNativeGame::SettingsMenuRuntime::HandheldRamModeSetting(),
      isInterpGpuSample, tailLateNow, interpDroppedNow, rawTailMissedSwapNow,
      fastLoadActiveNow);
  if (desiredCfg == 0U) {
    return;
  }
  if (handheldClockLastDispatchedCfg == 0U) {
    handheldClockLastDispatchedCfg = Sm3dlNativeGame::LastAppliedSwitchApmConfig();
  }
  if (desiredCfg == handheldClockLastDispatchedCfg) {
    return;
  }
  handheldClockLastDispatchedCfg = desiredCfg;
  const double loggedGpuMs = (clockGpuMs > 0.0) ? clockGpuMs : spikeGpuMs;
  const Sm3dlNativeGame::ApmPerfDispatchRequest req{
      desiredCfg, loggedGpuMs, frameBudgetMs, drsDroppedNow, blackoutNow,
  };
  Sm3dlNativeGame::SwitchApmAsyncDispatcher().Enqueue(
      req,
      [](const Sm3dlNativeGame::ApmPerfDispatchRequest& r, void*) {
        const Result apmRes =
            apmSetPerformanceConfiguration(ApmPerformanceMode_Normal, r.Config);
        if (R_SUCCEEDED(apmRes)) {
          Sm3dlNativeGame::SetLastAppliedSwitchApmConfig(r.Config);
        }
        std::fprintf(stderr,
                     "SM3DL_APM_PERF handheld profile=0x%08x gpu_ms=%.2f "
                     "budget_ms=%.2f drs=%d blackout=%d result=0x%x\n",
                     static_cast<unsigned>(r.Config), r.GpuMs,
                     r.BudgetMs, r.DrsDropped ? 1 : 0,
                     r.Blackout ? 1 : 0, static_cast<unsigned>(apmRes));
      });
#else
  (void)switchDockedNow;
#endif
}

} // namespace Sm3dlA32Window
