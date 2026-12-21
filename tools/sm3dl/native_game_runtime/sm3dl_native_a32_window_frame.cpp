// Native A32 window session: one frame of the loop and the renderer-side work it schedules.
// First: on the Switch it brings in glad, which must precede any GL header.
#include "ctr_right_eye_skip.h"
#include "sm3dl_native_gpu_frame_timer.h"
#include "sm3dl_native_a32_ctr_host.h"
#include "sm3dl_native_a32_ctr_save_safety.h"
#include "sm3dl_native_a32_window_session.h"
#include "sm3dl_native_deferred_read_stats.h"
#include "sm3dl_native_pica_cpu_framebuffer.h"
#include "sm3dl_native_pica_framebuffer_transfer.h"
#include "fast/renderer/compatibility_combiner.h"
#include "sm3dl_native_input_frame_delay.h"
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
#include "sm3dl_switch_clocks.h"
#include "sm3dl_switch_cpu_boost.h"
#include "sm3dl_hang_watchdog.h"
#include "sm3dl_heap_bin_check.h"
#include "sm3dl_switch_guard_alloc.h"
#include "sm3dl_fps_counter.h"
#include "sm3dl_native_settings_menu_runtime.h"
#include "starboard_hd_rumble.h"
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

  void Drain(Sm3dlNativeGame::InputFrameDelay &delay) noexcept {
    uint32_t read = mRead.load(std::memory_order_relaxed);
    const uint32_t write = mWrite.load(std::memory_order_acquire);
    while (read != write) {
      const auto &entry = mEntries[read];
      delay.ObserveRenderHeadroom(entry.Bucket, entry.Sample);
      read = (read + 1U) & kMask;
    }
    mRead.store(read, std::memory_order_release);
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

struct PairedPictureHeadroom {
  bool Valid = false;
  double PacerWaitMs = 0.0;
  double GpuWallSlackMs = 0.0;
  bool GpuFinishedBeforeSwap = false;
  bool DeadlineMissed = false;
};

thread_local uint64_t gPrevRenderWorkerIdleNs = 0U;
thread_local bool gHasPrevRenderWorkerIdle = false;
thread_local PairedPictureHeadroom gLastPairedPictureHeadroom{};
thread_local Sm3dlNativeGame::SpikeRefreshCounter gHeadroomRefreshCounter{};
thread_local uint64_t gHeadroomPrevVsyncResets = 0U;
thread_local bool gHeadroomHasVsyncResets = false;
#if defined(__SWITCH__)
thread_local Sm3dlNativeGame::SwapchainBacklogDrainTracker gSwapchainBacklogDrainTracker{};
#endif

void ResetRenderHeadroomTiming() noexcept {
  gHeadroomRefreshCounter.Reset();
  gHeadroomHasVsyncResets = false;
#if defined(__SWITCH__)
  gSwapchainBacklogDrainTracker.Reset();
#endif
}

[[nodiscard]] bool ObserveRenderHeadroomPresentMissed(
    const Sm3dlNativeGame::VsyncClockSnapshot &vsync,
    bool pacerVsyncConfigured,
    uint32_t targetRateHz,
    bool thirtyStep) noexcept {
  const int64_t nowNs =
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count();
  const uint32_t targetHz = targetRateHz != 0U ? targetRateHz : 60U;
  const uint32_t perPicture = std::max<uint32_t>(
      1U, static_cast<uint32_t>(std::lround(60.0 / static_cast<double>(targetHz))));
  const uint32_t expected = perPicture * (thirtyStep ? 2U : 1U);
  const uint32_t refreshes = gHeadroomRefreshCounter.Observe(
      nowNs, vsync.Valid, vsync.LastVsyncNs, vsync.PeriodNs, 1.0e9 / 60.0);
  const bool vsyncReset =
      gHeadroomHasVsyncResets && (vsync.Resets != gHeadroomPrevVsyncResets);
  gHeadroomPrevVsyncResets = vsync.Resets;
  gHeadroomHasVsyncResets = true;
  const bool vsyncUnhealthy =
      pacerVsyncConfigured && (!vsync.Valid || vsyncReset);
  return refreshes > expected || vsyncUnhealthy;
}

struct FrameDelaySessionState {
  bool SingleStepParityNext = false;
  uint32_t SingleStepConsecutiveNonStep = 0U;
  uint32_t SingleStepConsecutiveStep = 0U;
  bool LastPassCrossBoundaryActive = false;
  double PrevPassRenderIdleMs = 0.0;
  double PrevHostFrameInputDelayMs = 0.0;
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
    LastSubmittedEndSerialValid = false;
    PrevSubmittedEndSerialValid = false;
    gRenderHeadroomQueue.Clear();
    gLastRenderFinishedToken.store(0U, std::memory_order_relaxed);
    gLastRenderFinishedNs.store(0, std::memory_order_relaxed);
  }
};

FrameDelaySessionState gFrameDelayState{};

struct StepInputTransformTracking {
  bool Valid = false;
  bool MirrorZlZr = false;
  bool CrouchJumpBufferActive = false;
  uint32_t LockedBitsMask = 0U;
};

StepInputTransformTracking gStepInputTransform{};
std::chrono::steady_clock::time_point gCurrentStepPollTime{};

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

struct NormalizedPresentRect {
  float X = 0.0F;
  float Y = 0.0F;
  float W = 0.0F;
  float H = 0.0F;

  [[nodiscard]] bool Valid() const noexcept {
    return W > 0.0F && H > 0.0F;
  }
};

void ApplyPresentRect(
    Sm3dlNativeGame::Sm3dlPicaDisplayTransferSubmission &transfer,
    const NormalizedPresentRect &rect) noexcept {
  if (rect.Valid()) {
    transfer.PresentRectX = rect.X;
    transfer.PresentRectY = rect.Y;
    transfer.PresentRectWidth = rect.W;
    transfer.PresentRectHeight = rect.H;
  } else {
    transfer.PresentRectX = 0.0F;
    transfer.PresentRectY = 0.0F;
    transfer.PresentRectWidth = 0.0F;
    transfer.PresentRectHeight = 0.0F;
  }
}

[[nodiscard]] NormalizedPresentRect NormalizeUiRect(
    const ::Sm3dl::Renderer::UiPresentationRect &rect,
    uint32_t winW, uint32_t winH) noexcept {
  if (!rect.Valid() || winW == 0U || winH == 0U) {
    return {};
  }
  return {
      rect.X / static_cast<float>(winW),
      rect.Y / static_cast<float>(winH),
      rect.Width / static_cast<float>(winW),
      rect.Height / static_cast<float>(winH),
  };
}

thread_local NormalizedPresentRect gRenderThreadTopPresentRect{};
thread_local NormalizedPresentRect gLastStepTopPresentRect{};

struct ScopedTopPresentRect {
  NormalizedPresentRect Previous;
  explicit ScopedTopPresentRect(const NormalizedPresentRect &next) noexcept
      : Previous(gRenderThreadTopPresentRect) {
    gRenderThreadTopPresentRect = next;
  }
  ~ScopedTopPresentRect() noexcept {
    gRenderThreadTopPresentRect = Previous;
  }
};

struct DualScreenOverlayState {
  bool BootPhase = false;
  bool UseCenteredLayout = false;
  bool ModalOpen = false;
  bool CornerVisible = false;
  bool AutoModalActive = false;
  bool AutoCornerCardActive = false;
  const Sm3dlNativeGame::CtrTitleProfile::LowerScreenAutoModeRule *AutoModeRule = nullptr;
  const Sm3dlNativeGame::CtrTitleProfile::LowerQuickTapRule *QuickTapRule = nullptr;
};

[[nodiscard]] DualScreenOverlayState ComputeDualScreenOverlayState(
    const Sm3dlNativeGame::CtrTitleProfile &titleProfile,
    const Sm3dlNativeGame::CtrCenteredOverlayTabController &tabs,
    const std::optional<Sm3dlNativeGame::CtrWidescreenFilter> &widescreenFilter,
    int bottomScreenStyle,
    bool bottomScreenVisible,
    bool bottomScreenAutoHiddenAfterBoot,
    bool hideHudNow) noexcept {
  DualScreenOverlayState out{};
  out.BootPhase = Sm3dlNativeGame::CtrBootOverlayPhaseActive(
      titleProfile, bottomScreenAutoHiddenAfterBoot);
  out.UseCenteredLayout = Sm3dlNativeGame::CtrUseCenteredOverlayLayout(
      titleProfile, bottomScreenStyle, bottomScreenAutoHiddenAfterBoot);
  const bool inGameplay =
      !titleProfile.BottomScreenAutoHideAfterBoot || bottomScreenAutoHiddenAfterBoot;
  if (widescreenFilter.has_value()) {
    const int autoIdx = widescreenFilter->ActiveAutoModeIndex();
    if (autoIdx >= 0 &&
        static_cast<size_t>(autoIdx) < titleProfile.LowerAutoModeRuleCount) {
      const auto &candidate =
          titleProfile.LowerAutoModeRules[static_cast<size_t>(autoIdx)];
      if (inGameplay ||
          candidate.Action == Sm3dlNativeGame::LowerScreenAutoAction::SubtitleStrip) {
        out.AutoModeRule = &candidate;
      }
    }
  }
  const bool autoModalRuleActive =
      out.AutoModeRule != nullptr &&
      out.AutoModeRule->Action == Sm3dlNativeGame::LowerScreenAutoAction::AutoModal;
  const bool autoCornerRuleActive =
      out.AutoModeRule != nullptr &&
      out.AutoModeRule->Action == Sm3dlNativeGame::LowerScreenAutoAction::AutoCornerCard;
  const bool autoSuppressOverlay =
      out.AutoModeRule != nullptr &&
      (out.AutoModeRule->Action == Sm3dlNativeGame::LowerScreenAutoAction::SuppressOverlay ||
       out.AutoModeRule->Action == Sm3dlNativeGame::LowerScreenAutoAction::SubtitleStrip);

  const bool autoModalExitedMidFrame =
      tabs.AutoModalOpenedOverlay && !autoModalRuleActive &&
      !tabs.IsCenteredModalOpen();
  const bool autoOrBootEmptyFade =
      widescreenFilter.has_value() &&
      widescreenFilter->SawNonEmptyLowerTransfer() &&
      widescreenFilter->EmptyLowerTransferStreak() >= 2U &&
      ((out.BootPhase && !tabs.IsCenteredModalOpen()) ||
       (tabs.AutoModalOpenedOverlay && tabs.ActiveTab == 0U));
  out.ModalOpen =
      titleProfile.BottomScreenPictureInPicture &&
      bottomScreenVisible &&
      !autoModalExitedMidFrame &&
      !autoOrBootEmptyFade &&
      (out.UseCenteredLayout ||
       tabs.AutoModalOpenedOverlay ||
       (titleProfile.BottomScreenCenteredOverlay && tabs.IsCenteredModalOpen()));
  out.AutoModalActive =
      out.ModalOpen && tabs.AutoModalOpenedOverlay &&
      autoModalRuleActive && tabs.ActiveTab == 0U;
  out.AutoCornerCardActive =
      titleProfile.BottomScreenPictureInPicture &&
      !out.ModalOpen && autoCornerRuleActive;

  const bool upperDialogSuppressesCorner =
      titleProfile.CornerMinimap.AutoHideDuringUpperDialog &&
      widescreenFilter.has_value() &&
      (widescreenFilter->UpperBottomDialogActive() ||
       widescreenFilter->UpperTopDialogActive());
  const bool lowerEmptySuppressesCorner =
      titleProfile.CornerMinimap.AutoHideWhenLowerEmpty &&
      widescreenFilter.has_value() &&
      (widescreenFilter->EmptyLowerTransferStreak() >= 3U ||
       (titleProfile.CornerMinimap.MinLowerDraws > 0U &&
        widescreenFilter->LastLowerNonBackdropDraws() <
            titleProfile.CornerMinimap.MinLowerDraws));
  const bool regularCornerVisible =
      titleProfile.BottomScreenPictureInPicture &&
      bottomScreenVisible &&
      !out.ModalOpen &&
      // The centred layout has no corner picture: while its modal fades out
      // on an empty lower screen (boot menu closing into a load) nothing is
      // shown, instead of one empty framed corner picture for a few frames.
      !out.UseCenteredLayout &&
      !hideHudNow &&
      !autoSuppressOverlay &&
      !upperDialogSuppressesCorner &&
      !lowerEmptySuppressesCorner;
  out.CornerVisible = out.AutoCornerCardActive || regularCornerVisible;

  if (inGameplay && !out.ModalOpen && !out.CornerVisible &&
      widescreenFilter.has_value()) {
    const int qtIdx = widescreenFilter->ActiveQuickTapIndex();
    if (qtIdx >= 0 &&
        static_cast<size_t>(qtIdx) < titleProfile.LowerQuickTapRuleCount) {
      out.QuickTapRule =
          &titleProfile.LowerQuickTapRules[static_cast<size_t>(qtIdx)];
    }
  }
  return out;
}

uint64_t HashDiagnosticBytes(std::span<const uint8_t> bytes) noexcept {
  uint64_t hash = 14695981039346656037ULL;
  for (const uint8_t byte : bytes) {
    hash ^= byte;
    hash *= 1099511628211ULL;
  }
  return hash;
}

bool IsNativeFrontendOpaqueTargetInitializationDraw(
    const Sm3dlNativeGame::Sm3dlPicaDrawSubmission &draw) {
  const auto &state = draw.State;
  const auto &blend = state.OutputMerger.Blend;
  const auto &depth = state.OutputMerger.Depth;
  const bool hasTexture =
      std::any_of(state.Textures.begin(), state.Textures.end(),
                  [](const auto &texture) { return texture.Enabled; });
  // Native UI targets include rotated/padded storage outside the logical
  // viewport, so framebuffer dimensions cannot establish whether this copy
  // quad initializes the frontend canvas. The replacement blend/depth state
  // identifies that operation; its association with CommonBackground00's
  // target AND viewport is checked by the caller, preserving the scene clear.
  return !hasTexture && state.VertexInput.Indexed &&
         state.VertexInput.VertexCount == 4U &&
         state.OutputMerger.ColorWriteMask == 0x0FU &&
         state.OutputMerger.LogicOperation ==
             Sm3dlNativeGame::Sm3dlPicaLogicOperation::Copy &&
         blend.Enabled &&
         blend.SourceColor == Sm3dlNativeGame::Sm3dlPicaBlendFactor::One &&
         blend.DestinationColor ==
             Sm3dlNativeGame::Sm3dlPicaBlendFactor::Zero &&
         blend.SourceAlpha == Sm3dlNativeGame::Sm3dlPicaBlendFactor::One &&
         blend.DestinationAlpha ==
             Sm3dlNativeGame::Sm3dlPicaBlendFactor::Zero &&
         depth.TestEnabled && depth.WriteEnabled &&
         depth.Compare == Sm3dlNativeGame::Sm3dlPicaCompareFunction::Always;
}

Sm3dlNativeGame::NativeGuestClockDeadlineResolution AdvanceGuestClockTo(
    Sm3dlNativeGame::NativeA32Process &process,
    Sm3dlNativeGame::NativeA32CtrHostServices &hostServices,
    Sm3dlNativeGame::NativeA32ProcessRunResult &processResult,
    uint64_t deadline, uint32_t wholeAotBlockBudget) {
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
    processResult = RunUntilGuestWait(process, wholeAotBlockBudget);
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

// GPU time of the presented frames (render thread only; one session).
Sm3dlNativeGame::NativeGpuFrameTimer &GpuFrameTimer() {
  static Sm3dlNativeGame::NativeGpuFrameTimer timer;
  return timer;
}

// Blocking window acquire inside the render-thread frame (render thread).
Sm3dlNativeGame::NativeRenderWaitClock &RenderWaitClock() {
  static Sm3dlNativeGame::NativeRenderWaitClock clock;
  return clock;
}
// The governor's render-thread cost keeps the acquire wait (pgo5i, the
// default again since pgo5l); config/interp_cpu_exclude_wait leaves it out
// (994ccd7d, with config/interp_margin_ms 5 as in pgo5k).
bool gCountRenderWait = true;
// config/gl_pacing_flush: glFlush between the frame's last command and the
// pacer's wait (994ccd7d). Off by default since pgo5l (pgo5i: scanout and UI
// reach the GPU at the swap).
bool gFlushBeforePacing = false;

#if defined(__SWITCH__)
void MarkGpuFrameAcquire(bool after) {
  GpuFrameTimer().MarkAcquire(after);
  // armGetSystemTick (cntpct_el0); cntvct_el0 faults on Horizon.
  static uint64_t beginTick = 0U;
  const uint64_t tick = armGetSystemTick();
  if (after) {
    RenderWaitClock().End(tick);
    // tour19: without the display's vsync event, an acquire that blocked
    // returned at a vsync (sm3dl_vsync_clock.h, AcquireVsyncFilter).
    // On deko3d, Device::CollectTimestamps feeds both GPU-side acquire fence
    // waits and CPU-blocked acquires in strict FIFO frame order, so skip the
    // direct CPU observation here to avoid out-of-order timestamp mixing.
    if (!Fast::Deko3dRendererSelected()) {
      if (auto *clock =
              Sm3dlNativeGame::gAcquireVsyncClock.load(std::memory_order_acquire);
          clock != nullptr && beginTick != 0U && tick > beginTick) {
        const double waitMs =
            static_cast<double>(armTicksToNs(tick - beginTick)) / 1.0e6;
        const int64_t nowNs =
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch())
                .count();
        clock->ObserveAcquire(nowNs, waitMs);
      }
    }
  } else {
    RenderWaitClock().Begin(tick);
    beginTick = tick;
  }
}
#endif

} // namespace

void NativeA32WindowSession::EnsureInterpolationPacing() {
  auto &api = *apiPointer;
  auto &realtimePacer = *realtimePacerStorage;
  const uint32_t rateHz = realtimePacer.TargetRateHz() != 0U
                              ? realtimePacer.TargetRateHz()
                              : 60U;
  if (interpolationPacingConfigured && rateHz == interpolationPacingRateHz) {
    // A backend reset (InitNativePica) forgets the namespace scale.
    if (interpolationPacing.ReducedAvailable() &&
        api.PicaNamespaceResolutionScale(kReducedVisualRenderTargetNamespace) !=
            interpolationPacing.Config().ReducedScale) {
      (void)api.SetPicaNamespaceResolutionScale(
          kReducedVisualRenderTargetNamespace,
          interpolationPacing.Config().ReducedScale);
    }
    return;
  }
  const bool firstConfiguration = !interpolationPacingConfigured;
  interpolationPacingConfigured = true;
  interpolationPacingRateHz = rateHz;
  const auto &options = interpolationPacingOptions;
  const float baseScale =
      api.PicaNamespaceResolutionScale(kVisualInterpolationRenderTargetNamespace);
  Sm3dlNativeGame::InterpolationPacingConfig config;
  config.KeepGameSpeed = options.KeepGameSpeed;
  config.ReducedScale = Sm3dlNativeGame::ParseInterpolationReducedScale(
      options.ReducedScaleText, baseScale);
  if (const auto margin =
          Sm3dlNativeGame::ParseInterpolationMarginMs(options.MarginText))
    config.MarginMs = *margin;
  config.ReducedMode = options.ReducedAlways
                           ? Sm3dlNativeGame::InterpolationReducedScaleMode::Always
                           : Sm3dlNativeGame::InterpolationReducedScaleMode::Auto;
  const bool reducedAvailable =
      config.ReducedScale > 0.0F &&
      api.SetPicaNamespaceResolutionScale(kReducedVisualRenderTargetNamespace,
                                          config.ReducedScale);
  // Two presentation periods: one step frame and one in-between frame.
  interpolationPacing.Configure(config, 2000.0 / static_cast<double>(rateHz),
                                baseScale, reducedAvailable);
  // Dynamic resolution (config/dynamic_resolution, off by default): between
  // the backend's scale and the configured lowest one, on the same pair
  // budget (sm3dl_native_dynamic_resolution.h).
  {
    auto &backendScale = Fast::PicaGlDynamicScale::gState;
    Sm3dlNativeGame::DynamicResolutionConfig drsConfig;
    drsConfig.MaxScale = backendScale.MaxScale;
    drsConfig.MinScale = Sm3dlNativeGame::ParseDynamicResolutionMinScale(
        options.DynamicResolutionText, drsConfig.MaxScale);
    if (!visualInterpolationEnabled && options.DynamicResolutionText.empty() &&
        drsConfig.MaxScale > 3.0F) {
      // Allow high-scale 60 Hz docked output (e.g. 4.5x -> 3.0x) enough
      // dynamic range to hold locked 60 FPS through heavy GPU flyovers while
      // staying at full native MaxScale everywhere else.
      drsConfig.MinScale = std::min(drsConfig.MinScale, 3.0F);
    }
    drsConfig.PinMinScale = Sm3dlNativeGame::ParseDynamicResolutionPinMinScale(
        options.DynamicResolutionText);
    if (!visualInterpolationEnabled) {
      drsConfig.HiddenGpuMs = 1.5;
    }
    dynamicResolutionActive = options.DynamicResolution &&
                              backendScale.Supported &&
                              drsConfig.MinScale < drsConfig.MaxScale;
    const double drsBudgetMs = visualInterpolationEnabled
                                   ? (2000.0 / static_cast<double>(rateHz))
                                   : (1000.0 / static_cast<double>(rateHz));
    dynamicResolution.Configure(drsConfig, drsBudgetMs);
    backendScale.Requested = 0.0F;
    if (options.DynamicResolution)
      std::fprintf(stderr,
                   "SM3DL_DYNAMIC_RESOLUTION active=%d supported=%d "
                   "max=%.2f min=%.2f\n",
                   dynamicResolutionActive ? 1 : 0,
                   backendScale.Supported ? 1 : 0, drsConfig.MaxScale,
                   dynamicResolution.Config().MinScale);
    std::lock_guard lock(interpolationPerfMutex);
    interpolationPerf.DrsActive = dynamicResolutionActive;
    interpolationPerf.DrsMinScale = dynamicResolution.Config().MinScale;
  }
  // Presentation cadence (config/fps60_mode): its lock only means something
  // at 60 (at 30 every picture holds two refreshes by design).
  auto cadenceConfig = options.Fps60Mode;
  if (rateHz != 60U)
    cadenceConfig.Mode = Sm3dlNativeGame::Fps60Mode::Legacy;
  cadenceGovernor.Configure(cadenceConfig,
                            1000.0 / static_cast<double>(rateHz));
  cadenceGovernorConfigured = true;
  cadenceLockedThirty.store(false, std::memory_order_relaxed);
  // Single in-between frames are dropped only in legacy; adaptive drops
  // them as a whole (the locked 30) and strict60 never.
  interpolationPacing.SetDropAllowed(cadenceGovernor.PerFrameDropAllowed());
  if (firstConfiguration) {
#if defined(__SWITCH__)
    // The window acquire's idle gap is not GPU work (gpu_frame_timer.h);
    // config/interp_count_acquire_wait counts it as before.
    const auto &titleId = StarboardCtr::GetTitleHooks().Identity;
    const bool countAcquireWait =
        std::ifstream(titleId.SwitchConfigPath("interp_count_acquire_wait"))
            .good();
    gCountRenderWait =
        !std::ifstream(titleId.SwitchConfigPath("interp_cpu_exclude_wait"))
             .good();
    gFlushBeforePacing =
        std::ifstream(titleId.SwitchConfigPath("gl_pacing_flush")).good();
    GpuFrameTimer().SetExcludeAcquireWait(!countAcquireWait);
    // The hook also times the render thread's wait (perf rt_wait_ms_*).
    Fast::SetWindowAcquireHook(&MarkGpuFrameAcquire);
#endif
    skipNativeReplay =
        !options.ForceNativeReplay && !api.PicaNativeNamespaceObservable();
    std::fprintf(stderr,
                 "SM3DL_INTERP_PACING keep_speed=%d reduced_scale=%.2f "
                 "reduced_available=%d mode=%s base_scale=%.2f "
                 "native_replay=%d fps60_mode=%s cpu_count_wait=%d "
                 "flush_before_pacing=%d margin_ms=%.2f\n",
                 config.KeepGameSpeed ? 1 : 0, config.ReducedScale,
                 reducedAvailable ? 1 : 0,
                 options.ReducedAlways ? "always" : "auto", baseScale,
                 skipNativeReplay ? 0 : 1,
                 Sm3dlNativeGame::Fps60ModeName(options.Fps60Mode.Mode).data(),
                 gCountRenderWait ? 1 : 0, gFlushBeforePacing ? 1 : 0,
                 config.MarginMs);
  }
#if defined(__SWITCH__)
  realtimePacer.ConfigureVsyncLockDrain(
      vsyncClock.Source(),
      Fast::Deko3dRendererSelected() ? Fast::Deko3dSwapchainImageCount() : 3U);
#endif
  std::lock_guard lock(interpolationPerfMutex);
  interpolationPerf.ReducedScale = reducedAvailable ? config.ReducedScale : 0.0F;
}

void NativeA32WindowSession::FinishRenderFrameCost() {
  auto &timer = GpuFrameTimer();
  const auto kind = renderFrameKind;
  const double cpuMs = renderFrameCpuMs;
  renderFrameKind = 0U;
  renderFrameCpuMs = 0.0;
  // Render-thread waits inside the frame (the window acquire) are not its
  // work: the governor learns the busy part (gpu_frame_timer.h).
  uint64_t waitTicks = RenderWaitClock().Take();
#if defined(__SWITCH__)
  const double waitMs = static_cast<double>(armTicksToNs(waitTicks)) / 1.0e6;
#else
  (void)waitTicks;
  const double waitMs = 0.0;
#endif
  const double costCpuMs =
      gCountRenderWait ? cpuMs
                       : Sm3dlNativeGame::NativeRenderThreadBusyMs(cpuMs, waitMs);
  // logs/spikes.txt: this frame's render-thread work and acquire wait.
  spikeRenderBusyMs = Sm3dlNativeGame::NativeRenderThreadBusyMs(cpuMs, waitMs);
  spikeRenderWaitMs = waitMs;
  if (spikeRenderBusyMs > 0.0 && std::isfinite(spikeRenderBusyMs))
    drsRenderBusyAverageMs =
        drsRenderBusyAverageMs > 0.0
            ? (7.0 * drsRenderBusyAverageMs +
               std::min(spikeRenderBusyMs, 2.0 * drsRenderBusyAverageMs)) /
                  8.0
            : spikeRenderBusyMs;
  const auto observe = [&](uint8_t frameKind, double costMs) {
    switch (static_cast<Sm3dlNativeGame::RenderFrameKind>(frameKind)) {
    case Sm3dlNativeGame::RenderFrameKind::Step:
      interpolationPacing.ObserveStep(costMs);
      break;
    case Sm3dlNativeGame::RenderFrameKind::Full:
      interpolationPacing.ObserveInterpolated(
          Sm3dlNativeGame::InterpolatedSampleLevel::Full, costMs);
      break;
    case Sm3dlNativeGame::RenderFrameKind::Reduced:
      interpolationPacing.ObserveInterpolated(
          Sm3dlNativeGame::InterpolatedSampleLevel::Reduced, costMs);
      break;
    case Sm3dlNativeGame::RenderFrameKind::Dropped:
      interpolationPacing.ObserveInterpolated(
          Sm3dlNativeGame::InterpolatedSampleLevel::Dropped, costMs);
      break;
    case Sm3dlNativeGame::RenderFrameKind::Other:
      break;
    }
  };
  std::array<double, Sm3dlNativeGame::kRenderFrameKindCount> gpuMs{};
  std::array<uint64_t, Sm3dlNativeGame::kRenderFrameKindCount> gpuFrames{};
#if defined(__SWITCH__)
  // deko3d: the device times its frames itself (gfx_deko3d_device.cpp, busy
  // = scene + tail, the acquire wait left out like MarkAcquire does here).
  const bool deko3dTiming = Fast::Deko3dRendererSelected();
#else
  const bool deko3dTiming = false;
#endif
  const bool gpuAvailable = timer.Available() || deko3dTiming;
  if (deko3dTiming)
    Fast::Deko3dTagFrame(kind, costCpuMs,
                         Sm3dlNativeGame::Sm3dlPicaLastPictureUsedDepthPrepass() ? 1U : 0U);
  timer.EndFrame(kind, costCpuMs);
#if defined(__SWITCH__)
  // The frame's last commands (scanout, UI) and its end timestamp / TailFence
  // go to the GPU now, not at the swap after the pacer's wait: the GPU works
  // while the render thread waits, and the end timestamp no longer lands after
  // the wait (an idle gap counted as GPU work). On deko3d, EndFrame() calls
  // Device::SubmitTail(), which is idempotent when window.EndFrame() runs next.
  if (deko3dTiming) {
    apiPointer->EndFrame();
  } else if (gFlushBeforePacing) {
    glFlush();
  }
#endif
  const auto onGpuResult = [&](const Sm3dlNativeGame::NativeGpuFrameTime &result) {
    if (result.Kind >= gpuMs.size()) return;
    spikeGpuMs = result.Milliseconds; // newest GPU result (logs/spikes.txt)
    gpuMs[result.Kind] += result.Milliseconds;
    ++gpuFrames[result.Kind];
    // Dynamic resolution learns the GPU side only (a smaller image saves
    // no render-thread time): the step frame, twice while interpolating
    // (the in-between frame is one more replay of the same scene).
    // tour19: on the governor's terms (sm3dl_native_dynamic_resolution.h):
    // its shedding of in-between frames counts when the GPU, not the render
    // thread's own work, is the larger side of the pair.
    if (dynamicResolutionActive &&
        result.Kind ==
            static_cast<uint8_t>(Sm3dlNativeGame::RenderFrameKind::Step)) {
      const double pairMs = visualInterpolationEnabled
                                ? 2.0 * result.Milliseconds
                                : result.Milliseconds;
      const bool shedding =
          visualInterpolationEnabled &&
          (interpolationPacing.Level() != interpolationPacing.PreferredLevel() ||
           cadenceGovernor.DropsInBetween());
      const double busyPairMs = 2.0 * drsRenderBusyAverageMs;
      (void)dynamicResolution.ObservePair(
          pairMs, shedding &&
                      pairMs + dynamicResolution.Config().HiddenGpuMs >=
                          busyPairMs);
    }
    // Both sides of a frame overlap the neighbouring frames: the pair fits
    // only if each fits.
    observe(result.Kind, std::max(result.Milliseconds, result.CpuMilliseconds));
  };
  timer.Poll(onGpuResult);
  for (Fast::Deko3dGpuFrame frame; deko3dTiming && Fast::Deko3dTakeGpuFrame(frame);) {
    // config/depth_prepass = auto: feed pure GPU time so step-frame
    // Prepare+Sample CPU time never masks a GPU depth-prepass win.
    if ((frame.Kind == static_cast<uint8_t>(Sm3dlNativeGame::RenderFrameKind::Step) ||
         frame.Kind == static_cast<uint8_t>(Sm3dlNativeGame::RenderFrameKind::Full)) &&
        frame.Milliseconds > 0.0) {
      Sm3dlNativeGame::ObserveSm3dlPicaDepthPrepassGpuTime(
          frame.Variant != 0U, frame.Milliseconds);
    }
    Sm3dlNativeGame::NativeGpuFrameTime result;
    result.Kind = frame.Kind;
    result.Milliseconds = frame.Milliseconds;
    result.CpuMilliseconds = frame.CpuMilliseconds;
    onGpuResult(result);
  }
  if (!gpuAvailable) {
    // No GPU clock (yet): render-thread time only. The swap is left out:
    // it includes the vsync wait, which made every pair look over budget
    // in the first seconds and dropped in-between frames that fit.
    observe(kind, costCpuMs);
  }
  std::lock_guard lock(interpolationPerfMutex);
  auto &perf = interpolationPerf;
  if (kind < perf.Frames.size()) {
    ++perf.Frames[kind];
    perf.CpuMs[kind] += cpuMs;
    perf.WaitMs[kind] += waitMs;
  }
  for (size_t index = 0U; index < gpuMs.size(); ++index) {
    perf.GpuMs[index] += gpuMs[index];
    perf.GpuFrames[index] += gpuFrames[index];
  }
  const auto &stats = interpolationPacing.Stats();
  perf.Probes = stats.Probes;
  perf.LevelChanges = stats.LevelChanges;
  perf.Level = static_cast<uint8_t>(interpolationPacing.Level());
  perf.GpuTimer = gpuAvailable;
  perf.GpuFactor = timer.NanosecondsPerTick();
  perf.StepCostMs = interpolationPacing.StepCostMs();
  perf.FullEstimateMs = interpolationPacing.Estimate(
      Sm3dlNativeGame::InterpolatedSampleLevel::Full);
  perf.ReducedEstimateMs = interpolationPacing.Estimate(
      Sm3dlNativeGame::InterpolatedSampleLevel::Reduced);
  perf.BudgetMs = interpolationPacing.PairBudgetMs();
  perf.DecisionBudgetMs = interpolationPacing.DecisionBudgetMs();
  perf.DrsScale = dynamicResolutionActive ? dynamicResolution.Scale() : 0.0F;
  perf.DrsPairMs = dynamicResolution.AveragePairMs();
  perf.Drs = dynamicResolution.Stats();
}

void NativeA32WindowSession::ObservePresentCadence(uint8_t frameKind) {
  if (!cadenceGovernorConfigured)
    return;
  using Kind = Sm3dlNativeGame::RenderFrameKind;
  using Picture = Sm3dlNativeGame::PresentedPicture;
  const auto kind = static_cast<Kind>(frameKind);
  const Picture picture = kind == Kind::Step ? Picture::Step
                          : kind == Kind::Full || kind == Kind::Reduced
                              ? Picture::InBetween
                              : Picture::Repeat;
  const double now = std::chrono::duration<double>(
                         std::chrono::steady_clock::now().time_since_epoch())
                         .count();
  const double stepMs = interpolationPacing.StepCostMs();
  const double gpuPairMs =
      stepMs > 0.0
          ? stepMs + interpolationPacing.Estimate(
                         Sm3dlNativeGame::InterpolatedSampleLevel::Full)
          : 0.0;
  cadenceGovernor.ObservePresent(picture, now, gpuPairMs);
  const auto &hitchTitleHooks = StarboardCtr::GetTitleHooks();
  const char *activeStageName =
      hitchTitleHooks.Cheats.CurrentStageName != nullptr
          ? hitchTitleHooks.Cheats.CurrentStageName()
          : nullptr;
  {
    static thread_local std::string lastObservedStageName;
    const std::string_view currentStageView =
        activeStageName != nullptr ? std::string_view(activeStageName) : std::string_view{};
    if (currentStageView != lastObservedStageName) {
      lastObservedStageName.assign(currentStageView);
      if (!currentStageView.empty()) {
        Sm3dlNativeGame::NotifySm3dlPicaDepthPrepassSceneChange();
      }
    }
  }
  if (hitchWriter.has_value()) {
    const auto gpu = apiPointer->GetNativePicaBackendStats();
    const uint32_t rateHz = cadenceGovernor.DropsInBetween()
                                ? 30U
                                : std::max<uint32_t>(interpolationPacingRateHz, 1U);
    // The game never steps more often than 30 times a second.
    const auto &hitchFileReads = Sm3dlNativeGame::GetHitchFileReadCounters();
    const auto planConsumer = picaPlanBuilder.ConsumerSnapshot();
    double frameGxWorkMs = 0.0;
    if (gxWorkerStorage.has_value() && gxWorkerStorage->Enabled()) {
      const uint64_t curGxNs = gxWorkerStorage->Stats().WorkNanoseconds;
      const uint64_t prevGxNs = hitchPrevGxWorkNs.exchange(curGxNs, std::memory_order_relaxed);
      if (curGxNs > prevGxNs) {
        frameGxWorkMs = static_cast<double>(curGxNs - prevGxNs) / 1.0e6;
      }
    }
    double frameCapMs = 0.0;
    if (submissionQueueStorage.has_value()) {
      const uint64_t curCapNs = submissionQueueStorage->Counters().Nanoseconds;
      const uint64_t prevCapNs = hitchPrevCaptureNs.exchange(curCapNs, std::memory_order_relaxed);
      if (curCapNs > prevCapNs) {
        frameCapMs = static_cast<double>(curCapNs - prevCapNs) / 1.0e6;
      }
    }
    const Sm3dlNativeGame::HitchSample sample{hitchGuestMs,
                                              hitchGameBusyMs,
                                              gpu.TexturesCreated,
                                              gpu.ProgramsLive,
                                              std::max(1000.0 / rateHz, 1000.0 / 30.0),
                                              gpu.TextureCreateNanoseconds,
                                              gpu.ProgramLoadNanoseconds,
                                              gpu.TexturesDecodedOnRenderThread,
                                              activeStageName,
                                              hitchFileReads.Calls.load(std::memory_order_relaxed),
                                              hitchFileReads.Bytes.load(std::memory_order_relaxed),
                                              hitchFileReads.Nanoseconds.load(std::memory_order_relaxed),
                                              hitchFileReads.BackgroundCalls.load(std::memory_order_relaxed),
                                              hitchFileReads.BackgroundNanoseconds.load(
                                                  std::memory_order_relaxed),
                                              spikeRenderBusyMs,
                                              spikeGpuMs,
                                              lastSwapMs,
                                              hitchRefreshes.load(std::memory_order_relaxed),
                                              hitchSoundFrames.load(std::memory_order_relaxed),
                                              planConsumer.BuildNanoseconds,
                                              planConsumer.LockWaitNanoseconds,
                                              planConsumer.Builds,
                                              Sm3dlNativeGame::GetSm3dlPicaShaderGenNanoseconds(),
                                              gpu.ShaderCompileActive,
                                              frameGxWorkMs,
                                              frameCapMs,
                                              hitchLastUiOverlayMs.load(std::memory_order_relaxed),
                                              spikeRenderWaitMs};
    if (auto line = hitchRecorder.Observe(now, hitchPresents, 1000.0 / rateHz, sample)) {
      (void)hitchWriter->Push(std::move(*line));
      for (size_t cause = 0U; cause < hitchCounts.size(); ++cause)
        hitchCounts[cause].store(
            hitchRecorder.Count(static_cast<Sm3dlNativeGame::HitchCause>(cause)),
            std::memory_order_relaxed);
    }
    {
      const auto &buckets = hitchRecorder.MicroBuckets();
      for (size_t b = 0U; b < hitchMicroBuckets.size(); ++b) {
        hitchMicroBuckets[b].store(buckets[b], std::memory_order_relaxed);
      }
    }
    ++hitchPresents;
  }
  cadenceLockedThirty.store(cadenceGovernor.DropsInBetween(),
                            std::memory_order_relaxed);
  std::lock_guard lock(interpolationPerfMutex);
  auto &perf = interpolationPerf;
  perf.Cadence = cadenceGovernor.Stats();
  perf.CadenceThirty = cadenceGovernor.DropsInBetween();
  perf.CadenceHoldSeconds = cadenceGovernor.HoldSeconds();
  perf.GamePairP90Ms = cadenceGovernor.GamePairP90Ms();
}

void NativeA32WindowSession::ObserveFrameSpike(uint8_t frameKind,
                                               bool thirtyStep,
                                               double pacerWaitMs,
                                               uint64_t guestFrame,
                                               bool skipped) {
  if (!frameSpikesEnabled)
    return;
  using Kind = Sm3dlNativeGame::RenderFrameKind;
  const int64_t nowNs =
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count();
  const auto vsync = vsyncClock.Read();
  const auto &pacer = *realtimePacerStorage;
  const uint32_t targetHz =
      pacer.Enabled() && pacer.TargetRateHz() != 0U ? pacer.TargetRateHz() : 60U;
  const double displayNs = vsync.Valid ? vsync.PeriodNs : 1.0e9 / 60.0;
  const uint32_t refreshes = spikeRefreshCounter.Observe(
      nowNs, vsync.Valid, vsync.LastVsyncNs, vsync.PeriodNs, 1.0e9 / 60.0);
  ++spikePresents;
  // The game thread's cost of the host frame that made the previous
  // present arrives (render stream) just before this one: that sample is
  // complete now. Classified and recorded one present late.
  const auto flushPending = [&] {
    if (!spikePending.has_value())
      return;
    spikePending->GuestMs = static_cast<float>(hitchGuestMs);
    spikePending->GameBusyMs = static_cast<float>(hitchGameBusyMs);
    (void)Sm3dlNativeGame::ObserveFrameSpike(*spikePending, spikePendingPeriodMs,
                                             spikeTotals, spikeRing);
    spikePending.reset();
  };
  flushPending();
  if (skipped)
    return;
  const auto kind = static_cast<Kind>(frameKind);
  if (kind == Kind::Other)
    Sm3dlNativeGame::AddOwner(spikeHoldPresents, 1U);
  // Context: what changed since the previous present (cumulative totals).
  const auto gpu = apiPointer->GetNativePicaBackendStats();
  uint64_t shaders = 0U;
  if (mesa_switch_get_stats != nullptr) {
    std::array<uint64_t, 9> mesa{};
    if (mesa_switch_get_stats(mesa.data(), static_cast<unsigned>(mesa.size())) >= 9U)
      shaders = mesa[0] + mesa[8]; // glsl_compiles + nvc0_translates
  }
  const uint64_t drsChanges = dynamicResolution.Stats().Changes;
  const auto delta = [](uint64_t now, uint64_t before) {
    return now > before ? now - before : uint64_t{0};
  };
  const auto clamp16 = [](uint64_t value) {
    return static_cast<uint16_t>(std::min<uint64_t>(value, 0xFFFFU));
  };
  Sm3dlNativeGame::FrameSpikeSample sample;
  if (spikeHasPrevious) {
    sample.TexturesNew = clamp16(delta(gpu.TexturesCreated, spikePrevTextures));
    sample.ProgramsNew = clamp16(delta(gpu.ProgramsLive, spikePrevPrograms));
    sample.ShadersNew = clamp16(delta(shaders, spikePrevShaders));
    if (sample.TexturesNew != 0U) sample.Context |= Sm3dlNativeGame::kSpikeTexUpload;
    if (sample.ProgramsNew != 0U) sample.Context |= Sm3dlNativeGame::kSpikeProgram;
    if (sample.ShadersNew != 0U) sample.Context |= Sm3dlNativeGame::kSpikeShader;
    if (delta(gpu.OutOfMemoryEvents, spikePrevOom) != 0U)
      sample.Context |= Sm3dlNativeGame::kSpikeGlOom;
    if (delta(gpu.TexturesEvicted, spikePrevEvicted) != 0U)
      sample.Context |= Sm3dlNativeGame::kSpikeEvict;
    if (drsChanges != spikePrevDrsChanges)
      sample.Context |= Sm3dlNativeGame::kSpikeDrs;
  }
  // A scene change in the last ~2 s (120 presents): warp/loading.
  if (spikeSceneChangePresent != ~uint64_t{0} &&
      spikePresents - spikeSceneChangePresent <= 120U)
    sample.Context |= Sm3dlNativeGame::kSpikeLoad;
  spikeHasPrevious = true;
  spikePrevTextures = gpu.TexturesCreated;
  spikePrevPrograms = gpu.ProgramsLive;
  spikePrevShaders = shaders;
  spikePrevOom = gpu.OutOfMemoryEvents;
  spikePrevEvicted = gpu.TexturesEvicted;
  spikePrevDrsChanges = drsChanges;

  sample.HostFrame = spikePresents;
  sample.GuestFrame = guestFrame;
  sample.TimeSeconds = static_cast<double>(nowNs) / 1.0e9;
  sample.Kind = kind == Kind::Step ? Sm3dlNativeGame::SpikeFrameKind::Step
                : kind == Kind::Full || kind == Kind::Reduced
                    ? Sm3dlNativeGame::SpikeFrameKind::Interp
                    : Sm3dlNativeGame::SpikeFrameKind::Hold;
  // 60 Hz display: a 30 Hz target shows each picture two refreshes, and so
  // does a step of the locked 30.
  const uint32_t perPicture = std::max<uint32_t>(
      1U, static_cast<uint32_t>(std::lround(60.0 / static_cast<double>(targetHz))));
  sample.Expected = static_cast<uint8_t>(std::min<uint32_t>(
      perPicture * (thirtyStep ? 2U : 1U), 255U));
  sample.Refreshes = static_cast<uint8_t>(std::min<uint32_t>(refreshes, 255U));
  sample.RenderBusyMs = static_cast<float>(spikeRenderBusyMs);
  sample.RenderWaitMs = static_cast<float>(spikeRenderWaitMs);
  sample.PacerWaitMs = static_cast<float>(pacerWaitMs);
  sample.GpuMs = static_cast<float>(spikeGpuMs);
  sample.SwapMs = static_cast<float>(lastSwapMs);
#if defined(__SWITCH__)
  if (Fast::Deko3dRendererSelected()) {
    const Fast::Deko3dSwapTimes swap = Fast::Deko3dLastSwapTimes();
    sample.DkFinishMs = swap.FinishMs;
    sample.DkFenceMs = swap.FenceMs;
    sample.DkSubmitMs = swap.SubmitMs;
    sample.DkPresentMs = swap.PresentMs;
    sample.DkWaitPresentMs = swap.WaitPresentMs;
    sample.DkAcquireMs = swap.AcquireMs;
    sample.DkQueueBufferMs = swap.QueueBufferMs;
  }
#endif
  float topMs = 0.0F;
  uint8_t top = 0xFFU;
  if (Fast::GlPerf::LastFrameTopStage(&top, &topMs)) {
    sample.TopStage = top;
    sample.TopStageMs = topMs;
  }
  spikePending = sample;
  spikePendingPeriodMs = displayNs / 1.0e6;
}

void NativeA32WindowSession::DrainFrameSpikes() {
  if (!spikeWriter.has_value())
    return;
  std::string batch;
  char line[512];
  (void)spikeRing.Drain([&](const Sm3dlNativeGame::FrameSpikeRecord &record) {
    const int size = Sm3dlNativeGame::FormatFrameSpike(record, line, sizeof(line));
    if (size > 0)
      batch.append(line, std::min<size_t>(static_cast<size_t>(size), sizeof(line) - 1U));
  });
  if (!batch.empty())
    (void)spikeWriter->Push(std::move(batch));
}

void NativeA32WindowSession::PublishPresentationDeadline(
    uint64_t serial, std::chrono::steady_clock::time_point deadline) {
  const size_t index = serial % earlySlotDeadlineSerial.size();
  // Serial 0 marks an empty entry: store serial + 1.
  earlySlotDeadlineSerial[index].store(0U, std::memory_order_relaxed);
  earlySlotDeadlineNs[index].store(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          deadline.time_since_epoch())
          .count(),
      std::memory_order_relaxed);
  earlySlotDeadlineSerial[index].store(serial + 1U, std::memory_order_release);
}

std::optional<std::chrono::steady_clock::time_point>
NativeA32WindowSession::PublishedPresentationDeadline(uint64_t serial) const {
  const size_t index = serial % earlySlotDeadlineSerial.size();
  if (earlySlotDeadlineSerial[index].load(std::memory_order_acquire) !=
      serial + 1U) {
    return std::nullopt;
  }
  const int64_t ns = earlySlotDeadlineNs[index].load(std::memory_order_relaxed);
  std::atomic_thread_fence(std::memory_order_acquire);
  if (earlySlotDeadlineSerial[index].load(std::memory_order_relaxed) !=
      serial + 1U) {
    return std::nullopt;
  }
  return std::chrono::steady_clock::time_point(
      std::chrono::duration_cast<std::chrono::steady_clock::duration>(
          std::chrono::nanoseconds(ns)));
}

void NativeA32WindowSession::StartAsyncPrePrepareWorker() {
  if (asyncPrePrepareThread.joinable()) return;
  {
    std::lock_guard lock(prePrepareMutex);
    prePrepareClosed = false;
  }
  asyncPrePrepareThread = std::thread([this] { AsyncPrePrepareWorkerLoop(); });
}

void NativeA32WindowSession::AsyncPrePrepareWorkerLoop() {
  Sm3dlNativeGame::PlaceSwitchThread(
      Sm3dlNativeGame::SwitchThreadRole::StepPrePrepare);
  for (;;) {
    std::shared_ptr<const Sm3dlNativeGame::Sm3dlPicaVisualFrame> prev;
    std::shared_ptr<Sm3dlNativeGame::Sm3dlPicaVisualFrame> cur;
    int leadMode = 0;
    bool stage2 = false;
    {
      std::unique_lock lock(prePrepareMutex);
      prePrepareCv.wait(lock, [&] {
        return prePrepareClosed ||
               (pendingPrePrepareFrame != nullptr &&
                asyncPrePrepareLatestFrame != nullptr &&
                Sm3dlNativeGame::Sm3dlPicaVisualLeadMode() <= 1 &&
                pendingPrePrepareFrame->Sequence >
                    asyncPrePrepareLatestFrame->Sequence &&
                asyncCompletedStep.Frame.get() !=
                    pendingPrePrepareFrame.get());
      });
      if (prePrepareClosed) break;
      prev = asyncPrePrepareLatestFrame;
      cur = std::move(pendingPrePrepareFrame);
      leadMode = Sm3dlNativeGame::Sm3dlPicaVisualLeadMode();
      stage2 = prePreparePolicy.Stage2SampleEnabled();
      asyncCompletedStep = {};
      asyncPrePrepareRunning = true;
    }

    Sm3dlNativeGame::NoteSwitchThreadCore();
    asyncInterpolationTiming = {};
    std::string prepError;
    const auto prepStart = FastClockNow();
    const bool resolvedOk =
        Sm3dlNativeGame::ResolveSm3dlPicaDeferredVisualFrame(*cur, &prepError);
    bool transitionPrepared = false;
    bool sampled = false;
    bool sampleReady = false;
    double prepMs = 0.0;
    double sampleMs = 0.0;
    if (resolvedOk) {
      transitionPrepared = asyncPreparedTransition.Prepare(
          *prev, *cur, &asyncInterpolationTiming);
      prepMs = FastSecondsSince(prepStart) * 1000.0;
      if (stage2 && transitionPrepared &&
          !asyncPreparedTransition.SampleViewsWholeFrame(0.0F)) {
        const auto sampleStart = FastClockNow();
        sampleReady = asyncPreparedTransition.Sample(
            *prev, *cur, 0.0F, asyncSampleScratch, &asyncInterpolationTiming);
        sampleMs = FastSecondsSince(sampleStart) * 1000.0;
        sampled = true;
      }
    }
    {
      std::lock_guard lock(prePrepareMutex);
      asyncPrePrepareRunning = false;
      if (resolvedOk && !prePrepareClosed) {
        prePreparePolicy.ObservePrepare(prepMs);
        ++prePreparePolicy.Stats.Attempts;
        ++prePreparePolicy.Stats.PrepareRuns;
        if (sampled) {
          prePreparePolicy.ObserveSample(sampleMs);
          ++prePreparePolicy.Stats.SampleRuns;
        }
        asyncCompletedStep.Frame = std::move(cur);
        asyncCompletedStep.SampleDrawsBase =
            asyncCompletedStep.Frame->Draws.data();
        asyncCompletedStep.LatestSequence = prev->Sequence;
        asyncCompletedStep.LeadMode = leadMode;
        asyncCompletedStep.TransitionPrepared = transitionPrepared;
        asyncCompletedStep.Sampled = sampled;
        asyncCompletedStep.SampleReady = sampleReady;
        asyncCompletedStep.SampleAlpha = 0.0F;
      }
    }
    prePrepareDoneCv.notify_all();
  }
}

void NativeA32WindowSession::PublishAsyncLatestFrame(
    const std::shared_ptr<const Sm3dlNativeGame::Sm3dlPicaVisualFrame>& frame) noexcept {
  {
    std::lock_guard lock(prePrepareMutex);
    asyncPrePrepareLatestFrame = frame;
  }
  if (frame != nullptr && asyncPrePrepareThread.joinable()) {
    prePrepareCv.notify_one();
  }
}

void NativeA32WindowSession::PublishPendingPrePrepare(
    const std::shared_ptr<Sm3dlNativeGame::Sm3dlPicaVisualFrame>& frame) {
  if (!stepPrePrepareEnabled ||
      renderStream.CurrentMode() !=
          Sm3dlNativeGame::NativeRenderCommandStream::Mode::Worker) {
    return;
  }
  {
    std::lock_guard lock(prePrepareMutex);
    if (prePrepareClosed) return;
    pendingPrePrepareFrame = frame;
  }
  if (frame != nullptr) {
    prePrepareCv.notify_one();
  }
}

bool NativeA32WindowSession::ConsumeAsyncPrePreparedStep(
    const std::shared_ptr<Sm3dlNativeGame::Sm3dlPicaVisualFrame>& completedFrame,
    bool allowConsume,
    PrePreparedStepState& outStep) noexcept {
  if (!asyncPrePrepareThread.joinable()) return false;
  std::unique_lock lock(prePrepareMutex);
  // Wait for any in-flight Core-1 Resolve+Prepare+Sample to finish before Core 2
  // accesses completedFrame, latestVisualFrame, or swaps transition scratch.
  if (asyncPrePrepareRunning) {
    prePrepareDoneCv.wait(lock, [&] {
      return !asyncPrePrepareRunning || prePrepareClosed;
    });
  }
  if (completedFrame != nullptr &&
      pendingPrePrepareFrame != nullptr &&
      pendingPrePrepareFrame->Sequence <= completedFrame->Sequence) {
    pendingPrePrepareFrame.reset();
  }
  const int leadMode = Sm3dlNativeGame::Sm3dlPicaVisualLeadMode();
  const bool hit =
      allowConsume &&
      completedFrame != nullptr &&
      latestVisualFrame != nullptr &&
      asyncCompletedStep.Frame != nullptr &&
      asyncCompletedStep.Frame.get() == completedFrame.get() &&
      asyncCompletedStep.LatestSequence == latestVisualFrame->Sequence &&
      asyncCompletedStep.LeadMode == leadMode;
  if (hit) {
    outStep = std::move(asyncCompletedStep);
    asyncCompletedStep = {};
    outStep.Frame.reset();
    std::swap(preparedVisualTransition, asyncPreparedTransition);
    if (outStep.Sampled) {
      std::swap(visualFrameSampleScratch, asyncSampleScratch);
    }
    visualInterpolationTiming.MatchingNanoseconds +=
        asyncInterpolationTiming.MatchingNanoseconds;
    visualInterpolationTiming.AnalysisNanoseconds +=
        asyncInterpolationTiming.AnalysisNanoseconds;
    visualInterpolationTiming.SamplingNanoseconds +=
        asyncInterpolationTiming.SamplingNanoseconds;
    asyncInterpolationTiming = {};
    return true;
  }
  if (asyncCompletedStep.Frame != nullptr &&
      completedFrame != nullptr &&
      asyncCompletedStep.Frame->Sequence <= completedFrame->Sequence) {
    ++prePreparePolicy.Stats.DiscardedMismatch;
    asyncCompletedStep = {};
    asyncPreparedTransition.Reset();
  }
  return false;
}

void NativeA32WindowSession::CancelPendingPrePrepare() noexcept {
  {
    std::lock_guard lock(prePrepareMutex);
    prePrepareClosed = true;
    pendingPrePrepareFrame.reset();
    asyncPrePrepareLatestFrame.reset();
  }
  prePrepareCv.notify_all();
  prePrepareDoneCv.notify_all();
  if (asyncPrePrepareThread.joinable()) {
    asyncPrePrepareThread.join();
  }
  asyncCompletedStep = {};
  asyncPreparedTransition.Reset();
}

void NativeA32WindowSession::ClearPrePreparedStep() noexcept {
  if (prePreparedStep.Frame != nullptr) {
    preparedVisualTransition.Reset();
  }
  prePreparedStep = {};
  std::unique_lock lock(prePrepareMutex);
  pendingPrePrepareFrame.reset();
  asyncPrePrepareLatestFrame.reset();
  if (asyncPrePrepareRunning) {
    prePrepareDoneCv.wait(lock, [&] {
      return !asyncPrePrepareRunning || prePrepareClosed;
    });
  }
  asyncCompletedStep = {};
  asyncPreparedTransition.Reset();
}

void NativeA32WindowSession::TryPrePrepareNextStepDuringPacerWait(
    std::chrono::steady_clock::time_point deadline) {
  if (asyncPrePrepareThread.joinable()) {
    // Async Core-1 Transition Worker runs Resolve+Prepare+Sample independently
    // of Core 2's VSync pacer wait without any WakeCutoffMs / InputFrameDelay deadlock.
    return;
  }
  if (!stepPrePrepareEnabled || !visualInterpolationEnabled ||
      latestVisualFrame == nullptr || prePreparedStep.Frame != nullptr ||
      renderStream.ShutdownRequested()) {
    return;
  }
  const auto wakeCutoff = std::chrono::duration_cast<std::chrono::steady_clock::duration>(
      std::chrono::duration<double, std::milli>(prePreparePolicy.WakeCutoffMs()));
  const auto now0 = std::chrono::steady_clock::now();
  if (now0 + wakeCutoff >= deadline) {
    ++prePreparePolicy.Stats.EarlyTightDeadline;
    return;
  }
  std::shared_ptr<Sm3dlNativeGame::Sm3dlPicaVisualFrame> frame;
  const uint64_t latestSeq = latestVisualFrame->Sequence;
  {
    std::unique_lock lock(prePrepareMutex);
    if (pendingPrePrepareFrame != nullptr &&
        pendingPrePrepareFrame->Sequence <= latestSeq) {
      pendingPrePrepareFrame.reset();
    }
    const auto waitLimit = deadline - wakeCutoff;
    prePrepareCv.wait_until(lock, waitLimit, [&] {
      return (pendingPrePrepareFrame != nullptr &&
              pendingPrePrepareFrame->Sequence > latestSeq) ||
             prePrepareClosed || renderStream.ShutdownRequested();
    });
    if (prePrepareClosed || renderStream.ShutdownRequested()) {
      return;
    }
    if (pendingPrePrepareFrame == nullptr ||
        pendingPrePrepareFrame->Sequence <= latestSeq) {
      ++prePreparePolicy.Stats.WaitTimedOut;
      return;
    }
    frame = std::move(pendingPrePrepareFrame);
  }
  ++prePreparePolicy.Stats.Attempts;
  const double remainingMs =
      std::chrono::duration<double, std::milli>(
          deadline - std::chrono::steady_clock::now())
          .count();
  if (!prePreparePolicy.CanStartPrepare(remainingMs)) {
    ++prePreparePolicy.Stats.SkippedBudget;
    return;
  }
  const auto prepStart = FastClockNow();
  std::string prepError;
  if (!Sm3dlNativeGame::ResolveSm3dlPicaDeferredVisualFrame(*frame, &prepError)) {
    // Let the normal step frame command run resolution and surface the error.
    return;
  }
  const bool transitionPrepared = preparedVisualTransition.Prepare(
      *latestVisualFrame, *frame, &visualInterpolationTiming);
  const double prepMs = FastSecondsSince(prepStart) * 1000.0;
  prePreparePolicy.ObservePrepare(prepMs);
  ++prePreparePolicy.Stats.PrepareRuns;

  const int leadMode = Sm3dlNativeGame::Sm3dlPicaVisualLeadMode();
  prePreparedStep.Frame = frame;
  prePreparedStep.SampleDrawsBase = frame->Draws.data();
  prePreparedStep.LatestSequence = latestVisualFrame->Sequence;
  prePreparedStep.LeadMode = leadMode;
  prePreparedStep.TransitionPrepared = transitionPrepared;
  prePreparedStep.Sampled = false;
  prePreparedStep.SampleReady = false;
  prePreparedStep.SampleAlpha = 0.0F;

  if (prePreparePolicy.Stage2SampleEnabled() && transitionPrepared &&
      !renderStream.ShutdownRequested() &&
      !preparedVisualTransition.SampleViewsWholeFrame(0.0F)) {
    const double afterPrepRemainingMs =
        std::chrono::duration<double, std::milli>(
            deadline - std::chrono::steady_clock::now())
            .count();
    if (prePreparePolicy.CanStartSample(afterPrepRemainingMs)) {
      const auto sampleStart = FastClockNow();
      const bool sampleOk = preparedVisualTransition.Sample(
          *latestVisualFrame, *frame, 0.0F, visualFrameSampleScratch,
          &visualInterpolationTiming);
      const double sampleMs = FastSecondsSince(sampleStart) * 1000.0;
      prePreparePolicy.ObserveSample(sampleMs);
      ++prePreparePolicy.Stats.SampleRuns;
      prePreparedStep.Sampled = true;
      prePreparedStep.SampleReady = sampleOk;
      prePreparedStep.SampleAlpha = 0.0F;
    } else {
      ++prePreparePolicy.Stats.SkippedBudget;
    }
  }
}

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

// Lock-free SPSC ring of real display presentation timestamps (seconds on
// steady_clock) recorded right after window.EndFrame() on the render thread
// and drained by the FPS overlay on the main thread.
struct PresentedTimestampQueue {
  static constexpr size_t kCapacity = 64U;
  std::array<double, kCapacity> Samples{};
  std::atomic<uint64_t> Write{0U};
  std::atomic<uint64_t> Read{0U};

  void PushNow() noexcept {
    const uint64_t w = Write.load(std::memory_order_relaxed);
    const uint64_t r = Read.load(std::memory_order_acquire);
    if (w - r >= kCapacity) {
      return;
    }
    Samples[w & (kCapacity - 1U)] =
        std::chrono::duration<double>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count();
    Write.store(w + 1U, std::memory_order_release);
  }

  void Drain(Sm3dlNativeGame::FpsCounter &counter) noexcept {
    uint64_t r = Read.load(std::memory_order_relaxed);
    const uint64_t w = Write.load(std::memory_order_acquire);
    while (r < w) {
      counter.Observe(Samples[r & (kCapacity - 1U)]);
      ++r;
    }
    Read.store(r, std::memory_order_release);
  }

  void Clear() noexcept {
    Read.store(Write.load(std::memory_order_acquire), std::memory_order_release);
  }
};

PresentedTimestampQueue gPresentedTimestamps;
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
  const float minFar = inCourseCamera ? 6.5F : 1.0F;
  const float farFactor =
      (enabled && (inCourseCamera || zoomOut > 1.0F || absPitch > 0.001F))
          ? std::clamp(vertFactor * vertFactor * vertFactor * 6.5F, minFar, 8.5F)
          : 1.0F;
  // The vertical shadow margin is dropped while the scene is heavy
  // (CtrShadowMarginGate): the draws it adds must never cost the 60 fps lock.
  if (submissionQueueStorage.has_value()) {
    shadowMarginGate.Observe(submissionQueueStorage->Counters().Draws);
  }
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
    // The linear heap and main heap (plus static data for legacy builds).
    for (const auto [first, last] : {std::pair<uint32_t, uint32_t>{0x14000000U, 0x18000000U},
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
#if defined(__SWITCH__)
  static bool switchWasInFocus = true;
  const bool switchInFocus = (appletGetFocusState() == AppletFocusState_InFocus);
  if (!switchInFocus) {
    if (switchWasInFocus) {
      switchWasInFocus = false;
      StarboardCtr::HdRumble::SetPaused(true);
      StarboardCtr::HdRumble::TickHostFrame(0.0F);
      Sm3dlNativeGame::SetHostAudioMenuPaused(true);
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
  if (!switchWasInFocus) {
    switchWasInFocus = true;
    resumeDiscontinuity = true;
    const bool menuPaused = Sm3dlNativeGame::SettingsMenuRuntime::HoldsGame();
    StarboardCtr::HdRumble::NotifySwitchResume();
    StarboardCtr::HdRumble::SetPaused(menuPaused);
    Sm3dlNativeGame::SetHostAudioMenuPaused(menuPaused);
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
  }
  static bool resetFpsCounterAfterResume = false;
  if (resumeDiscontinuity) {
    pairCadence.Reset();
    previousHostFrameCost.Valid = false;
    gFrameDelayState.ResetDiscontinuity();
    Sm3dlNativeGame::SharedHidEdgeCaptureRuntime().Reset(0U);
    lastPresentationTime = presentationTime;
    resetFpsCounterAfterResume = true;
    renderStream.Submit([&] {
      realtimePacer.ResetDeadline();
      ResetRenderHeadroomTiming();
      vsyncClock.ResetAcquire();
      cadenceGovernor.ResetAfterDiscontinuity();
    });
  } else {
    renderStream.Submit([&, presentationTime] {
      realtimePacer.ObservePresentation(presentationTime);
    });
    lastPresentationTime = std::max(lastPresentationTime, refreshClock);
  }
  const double presentationElapsedSeconds =
      resumeDiscontinuity ? 0.0 : rawElapsedSeconds;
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
      const double busyMs = std::max(0.0, frameMs - waitMs - inputDelayMs);
      const double guestMs =
          (phaseTiming.GuestSeconds - previous.GuestSeconds) * 1000.0;
      renderStream.Submit([&, busyMs, guestMs,
                           refreshes = previous.Refreshes,
                           step = hostFrameCompletedStep] {
        cadenceGovernor.ObserveGameFrame(busyMs, guestMs, refreshes, step);
        hitchGameBusyMs = busyMs;
        hitchGuestMs = guestMs;
      });
    }
    previous.Valid = true;
    previous.Start = presentationTime;
    previous.GuestSeconds = phaseTiming.GuestSeconds;
    previous.WaitNanoseconds = waitNanoseconds;
    gFrameDelayState.PrevHostFrameInputDelayMs = 0.0;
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
  const auto pairPlan = pairCadence.PlanRefresh(
      pairModeEligible && presentationStateBeforeFrame.Started,
      presentationElapsedSeconds *
          static_cast<double>(Sm3dlNativeGame::kSm3dlNativeTimeUnitsPerSecond),
      presentationStateBeforeFrame.GuestRefreshPhase);
  auto presentationStep =
      pairPlan.Active
          ? presentationScheduler.AdvanceWithDecision(
                presentationElapsedSeconds,
                {pairPlan.Due, 0U, pairPlan.NextPhase})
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
    const bool menuHoldsGame =
        (Sm3dlNativeGame::SettingsMenuRuntime::HoldsGame() || titleOverlayHoldsGuest) &&
        !guestRefreshInterrupted;
    Sm3dlNativeGame::SetHostAudioMenuPaused(menuHoldsGame);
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
#if defined(__SWITCH__)
  Sm3dlNativeGame::SettingsMenuRuntime::SetDockedMode(
      appletGetOperationMode() == AppletOperationMode_Console);
#endif
  const float hudScaleNow = Sm3dlNativeGame::SettingsMenuRuntime::HudScale();
  const bool hideHudNow = Sm3dlNativeGame::SettingsMenuRuntime::HideHudOn();
  if (singleScreenComposerStorage.has_value()) {
    singleScreenComposerStorage->SetHudScale(hudScaleNow);
    singleScreenComposerStorage->SetHideHud(hideHudNow);
    singleScreenComposerStorage->SetSuppressFileSelectCursor(
        dockedTouchNav.ShouldSuppressFileSelectCursor());
  }
  if (widescreenFilterStorage.has_value()) {
    widescreenFilterStorage->SetHudScale(hudScaleNow);
    if (hudTuneWatcher.Active()) {
      size_t applied = 0U;
      if (hudTuneWatcher.PollReload(runFrameCount, titleProfile, &applied, 30U)) {
        widescreenFilterStorage->ApplyProfileLayout(titleProfile);
        std::fprintf(stderr, "STARBOARD_HUD_TUNE reloaded fields=%zu frame=%llu\n",
                     applied, static_cast<unsigned long long>(runFrameCount));
      }
    }
  }
  std::vector<Sm3dlNativeGame::CtrButtonHint> buttonHints;
  bool hasVisibleButtonHints = false;
  float buttonHintWideFactor = 1.0F;
  float buttonHintStrength = 0.0F;
  if (singleScreenComposerStorage.has_value() && titleProfile.MapWorldTabShortcut &&
      !hideHudNow &&
      !singleScreenComposerStorage->CutsceneBarsShown() &&
      !singleScreenComposerStorage->ScopeOverlayShown() &&
      singleScreenComposerStorage->PiecesPlaced() &&
      Sm3dlNativeGame::SettingsMenuRuntime::ButtonHintsOn() &&
      !settingsMenuOpen && !miiPickerOpen &&
      singleScreenComposerStorage->HintStrength() > 0.01F) {
    const auto &composer = *singleScreenComposerStorage;
    buttonHintWideFactor = composer.WidescreenFactor();
    buttonHintStrength = composer.HintStrength();
    buttonHints = Sm3dlNativeGame::CtrSingleScreenButtonHints(
        composer.MapFadeActive() ? Sm3dlNativeGame::CtrSingleScreenScene::Map : composer.Scene(),
        composer.SelectedWorldTab(), composer.CharacterButtonShown(),
        buttonHintWideFactor, composer.UnlockedWorldTabMask(), hudScaleNow);
    const float scopeReserveSlideY =
        composer.Scene() == Sm3dlNativeGame::CtrSingleScreenScene::Course
            ? composer.ScopeHudReserveSlideOffsetY()
            : 0.0F;
    if (scopeReserveSlideY > 0.01F) {
      for (auto &hint : buttonHints) {
        if (hint.Kind == Sm3dlNativeGame::CtrButtonHintKind::DpadUp) {
          hint.Center.Y += scopeReserveSlideY;
        }
      }
    }
    hasVisibleButtonHints = !buttonHints.empty();
  }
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
        bottomScreenAutoHiddenAfterBoot, hideHudNow);
  };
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
            widescreenFilterStorage->EmptyLowerTransferStreak() >= 6U) ||
           widescreenFilterStorage->LowerSubtitleStripActive())))) {
      const bool preTitleOnlyDialog =
          widescreenFilterStorage->LastMatchedLowerHudMask() == 0U &&
          !widescreenFilterStorage->LowerSubtitleStripActive() &&
          titleProfile.WidescreenUpperScreen &&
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
    // Allow 2D UI pack textures (intro logo, title, file select) to decode
    // synchronously with front-of-queue priority before gameplay starts so they
    // render HD from frame 1 instead of popping in after 30+ frames.
    ::Sm3dl::Renderer::AzaharTexturePackRuntime::Instance().SetPreferSyncUiPackDecode(
        !inGameplayAutoPhase);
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
      const bool composeLowerHud =
          titleProfile.HasLowerHudRegions() &&
          hudOverlayOnNow &&
          !hideHudNow &&
          (!titleProfile.BottomScreenAutoHideAfterBoot ||
           bottomScreenAutoHiddenAfterBoot || bottomScreenManualToggled) &&
          !ovPre.ModalOpen &&
          !ovPre.CornerVisible;
      widescreenFilterStorage->SetLowerHudComposeEnabled(composeLowerHud);
      widescreenFilterStorage->SetPreserveLowerScreenDuringCompose(
          titleNativeOverlay.Enabled());
      widescreenFilterStorage->SetLowerSubtitleComposeEnabled(!ovPre.ModalOpen);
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
      const bool onLiveTitleScreen =
          !bottomScreenAutoHiddenAfterBoot && !ovShortcut.ModalOpen &&
          widescreenFilterStorage->LastMatchedLowerHudMask() == 0U &&
          widescreenFilterStorage->Upper3dSceneActive() &&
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
  const bool otherGuiNeeded =
      !preparationScreen.Done() ||
      width != lastGuiWidth || height != lastGuiHeight ||
      fpsCounterOn || abCycleVisible || settingsMenuOpen || miiPickerOpen ||
      gpuTimeOn ||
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
      hostGuiVisiblePre;
  prevShowMenuShortcutHint = showMenuShortcutHint;
  const bool staticHintsCandidate =
      !otherGuiNeeded && hasVisibleButtonHints &&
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
  const bool reuseDeferredButtonHints =
      staticHintsCandidate && cachedStaticButtonHints.Valid &&
      cachedStaticButtonHints.Width == width &&
      cachedStaticButtonHints.Height == height &&
      cachedStaticButtonHints.WideFactor == buttonHintWideFactor &&
      cachedStaticButtonHints.Strength == buttonHintStrength &&
      buttonHintsEqual(cachedStaticButtonHints.Hints, buttonHints);
  const bool guiFrameActive =
      otherGuiNeeded || (hasVisibleButtonHints && !reuseDeferredButtonHints);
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
  }
#else
  const bool reuseDeferredButtonHints = false;
  const bool guiFrameActive = true;
  gui->StartDraw();
#endif
  guiFrameActiveThisFrame = guiFrameActive;
  hostStartSteps.Mark("gui_start_draw");
  // Keep bottom-left overlay pills (FPS, GPU, A/B, update toast) anchored
  // consistently at the bottom-left corner across all screens (World Map tabs
  // are centred in the bottom strip, leaving the bottom-left clear).
  const float bottomHudLift = 0.0F;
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
      gPresentedTimestamps.Clear();
      resetFpsCounterAfterResume = false;
      fpsCounterWasOn = true;
    } else {
      gPresentedTimestamps.Drain(fpsCounter);
    }
    // Corner pill: tucked tightly in bottom-left so it never overlaps the
    // bottom-left Reserve Item ring (which ends ~5.8% above the bottom edge),
    // or top-left when configured by the title profile.
    const auto hud =
        Sm3dlNativeGame::SettingsMenuRuntime::ComputeCornerHudPillMetrics(static_cast<float>(height));
    ImFont *font = ImGui::GetFont();
    const ImVec2 textSz = font != nullptr
                              ? font->CalcTextSizeA(hud.FontSize, FLT_MAX, 0.0F, fpsCounter.Text())
                              : ImVec2(hud.FontSize * 9.0F, hud.FontSize);
    const float pillW = textSz.x + hud.PadX * 2.0F;
    const float pillH = hud.PillHeight;
    const int fpsPos = Sm3dlNativeGame::SettingsMenuRuntime::FpsCounterPosition();
    const bool fpsRight = (fpsPos == 2);
    const float fpsMinX = fpsRight
                              ? std::round(static_cast<float>(width) - hud.MarginX - pillW)
                              : hud.MarginX;
    const float fpsMinY = (!fpsRight && titleProfile.FpsCounterTopLeft)
                              ? hud.MarginY
                              : std::round(static_cast<float>(height) - hud.MarginY - bottomHudLift - pillH);
    const ImVec2 pMin(fpsMinX, fpsMinY);
    const ImVec2 pMax(pMin.x + pillW, pMin.y + pillH);
    const float radius = pillH * 0.35F;
    auto *drawList = ImGui::GetForegroundDrawList();
    drawList->AddRectFilled(pMin, pMax, IM_COL32(16, 22, 34, 196), radius);
    drawList->AddRect(pMin, pMax, IM_COL32(255, 255, 255, 58), radius, 0, 1.0F);
    const ImVec2 textPos(std::round(pMin.x + hud.PadX), std::round(pMin.y + hud.PadY));
    drawList->AddText(font, hud.FontSize, ImVec2(textPos.x + 1.0F, textPos.y + 1.0F),
                      IM_COL32(0, 0, 0, 200), fpsCounter.Text());
    drawList->AddText(font, hud.FontSize, textPos, IM_COL32(255, 244, 110, 255), fpsCounter.Text());
  }
  // Comparison cycle: the active variant in the corner while it runs.
  if (guiFrameActive && abCycleVisible) {
    const uint32_t abIndex = Fast::PicaAbCycle::gState.Index.load(std::memory_order_relaxed);
    char abLabel[48];
    std::snprintf(abLabel, sizeof(abLabel), "test %u %s", abIndex,
                  Fast::PicaAbCycle::NameOfIndex(Fast::PicaAbCycle::GetConfig(), abIndex));
    // Corner label: stack alongside the FPS pill if it is visible.
    const auto hud =
        Sm3dlNativeGame::SettingsMenuRuntime::ComputeCornerHudPillMetrics(static_cast<float>(height));
    const float abFont = std::max(16.0F, static_cast<float>(height) / 20.0F);
    const float fpsStack = (Sm3dlNativeGame::SettingsMenuRuntime::FpsCounterPosition() == 1)
                               ? (hud.PillHeight + hud.Gap)
                               : 0.0F;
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
  if (guiFrameActive && hasVisibleButtonHints) {
    const auto &composer = *singleScreenComposerStorage;
    Sm3dlNativeGame::SettingsMenuRuntime::DrawButtonHints(
        width, height, 400.0F * composer.WidescreenFactor(), buttonHints, composer.HintStrength());
  }
  if (guiFrameActive && showMenuShortcutHint) {
    const auto ovShortcutPre = computeOverlayVisibility();
    if (!(ovShortcutPre.ModalOpen && titleProfile.OverlayStyledModalChrome)) {
      Sm3dlNativeGame::SettingsMenuRuntime::DrawMenuShortcutHint(
          width, height, shortcutHintAlpha);
    }
  }
  if (guiFrameActive && dockedFocusVisual.has_value()) {
    const auto &composer = *singleScreenComposerStorage;
    Sm3dlNativeGame::SettingsMenuRuntime::DrawTouchFocusHighlight(
        width, height, 400.0F * composer.WidescreenFactor(),
        dockedFocusVisual->Rect, composer.HintStrength(),
        dockedFocusVisual->InsetBrackets);
  }
  if (guiFrameActive && titleOverlayVisible) {
    Sm3dlNativeGame::SettingsMenuRuntime::DrawTitleOverlay(width, height, titleOverlaySeconds);
  } else {
    Sm3dlNativeGame::SettingsMenuRuntime::ClearTitleOverlayScreenRegions();
  }
  if (guiFrameActive) {
    Sm3dlNativeGame::SettingsMenuRuntime::Draw(width, height, bottomHudLift,
                                               titleProfile.FpsCounterTopLeft);
  }
  hitchLastUiOverlayMs.store(
      guiFrameActive ? FastSecondsSince(uiOverlayStart) * 1000.0 : 0.0,
      std::memory_order_relaxed);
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
  static Sm3dlNativeGame::InputFrameDelay inputFrameDelay;
  if (runFrameCount == 0U || resumeDiscontinuity) {
    inputFrameDelay.Reset();
  }
  inputFrameDelay.SetCrossBoundaryEnabled(
      inputFrameDelayCrossConfigured && !earlyFrameSlot &&
      !StarboardCtr::GetTitleHooks().Native60Hz &&
      renderStream.CurrentMode() ==
          Sm3dlNativeGame::NativeRenderCommandStream::Mode::Worker &&
      renderStream.MaxFramesInFlight() == 1U);
  gRenderHeadroomQueue.Drain(inputFrameDelay);
  using DelayBucket = Sm3dlNativeGame::InputFrameDelay::CadenceBucket;
  const DelayBucket predictedDelayBucket =
      !guestInterpolationEnabled
          ? DelayBucket::Native30
          : (pairCadence.InPairMode() || guestRefreshesDue >= 2U)
                ? DelayBucket::Pair
                : gFrameDelayState.SingleStepParityNext
                      ? DelayBucket::SingleStep
                      : DelayBucket::SingleNonStep;
  const bool delayEligible =
      !Sm3dlNativeGame::SettingsMenuRuntime::HoldsGame() &&
      !resumeDiscontinuity && guestRefreshesDue > 0U &&
      hostArgs.FixedDeltaSeconds <= 0.0 && !hostArgs.ThroughputBenchmark;
  const double startOffsetPastBoundaryMs =
      (delayEligible && !earlyFrameSlot) ? gFrameDelayState.PrevPassRenderIdleMs : 0.0;
  double plannedStage1DelayMs = 0.0;
  double plannedStage2DelayMs = 0.0;
  double actualSleptDelayMs = 0.0;
  if (delayEligible &&
      (inputFrameDelayConfigured != Fast::PicaAbCycle::Toggled(Fast::PicaAbCycle::kFrameDelay))) {
    plannedStage1DelayMs = inputFrameDelay.Stage1DelayMs(predictedDelayBucket);
    plannedStage2DelayMs = inputFrameDelay.CrossBoundaryDelayMs(predictedDelayBucket);
    const double plannedTotalDelayMs = inputFrameDelay.DelayMs(predictedDelayBucket);
    // Subtract any cross-boundary offset this pass already inherited past D_{K-2}
    // so Stage 2 holds constant phase relative to the VSync grid with zero drift.
    const double targetSleepMs =
        std::max(0.0, plannedTotalDelayMs - startOffsetPastBoundaryMs);
    if (targetSleepMs >= 0.5) {
      const auto sleepStart = std::chrono::steady_clock::now();
      const auto wakeDeadline =
          sleepStart +
          std::chrono::microseconds(static_cast<int64_t>(targetSleepMs * 1000.0));
      // Donate idle input-delay sleep time to ready background threads (e.g.
      // async region/asset streamers) using small slices, stopping with >=0.8 ms
      // margin before wakeDeadline so live input polling keeps identical phase.
      // A file read that the host worker finished since the last clock tick
      // is completed here, so its thread can use this window.
      if (hostServicesStorage->ParkedFileReadCount() != 0U) {
        hostServicesStorage->CompleteParkedFileReads();
      }
      if (!guestRefreshInterrupted && guestRefreshesDue == 1U &&
          !hostGuiVisiblePre && loadBoost.HasPostPresentBudget() &&
          targetSleepMs >= 1.5 && process.OnlyBackgroundThreadsReady()) {
        auto *const idleGxWorker =
            gxWorkerStorage.has_value() ? &*gxWorkerStorage : nullptr;
        const std::atomic<bool> *const idleGxAttention =
            idleGxWorker != nullptr ? &idleGxWorker->Attention() : nullptr;
        const auto boostStop = wakeDeadline - std::chrono::microseconds(800);
        constexpr unsigned kMaxIdleSlices = 16U;
        bool ranIdleBoost = false;
        for (unsigned slice = 0U; slice < kMaxIdleSlices; ++slice) {
          if (std::chrono::steady_clock::now() >= boostStop) {
            break;
          }
          const double elapsedFromBoundarySec =
              (startOffsetPastBoundaryMs +
               std::chrono::duration<double, std::milli>(
                   std::chrono::steady_clock::now() - sleepStart)
                   .count()) /
              1000.0;
          if (!loadBoost.AllowsPostPresent(process.OnlyBackgroundThreadsReady(),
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
            idleResult = RunUntilGuestWait(
                process,
                Sm3dlNativeGame::NativeLoadBoost::kNative60HzActiveDrawBlockBudget,
                idleGxAttention);
          }
          const double sliceSec = FastSecondsSince(sliceStart);
          phaseTiming.GuestSeconds += sliceSec;
          phaseTiming.PicaSubmitBoostSeconds += sliceSec;
          RequireRunnableGuest(idleResult);
          ranIdleBoost = true;
          if (idleResult.Kind !=
                  Sm3dlNativeGame::NativeA32ProcessRunKind::Yielded ||
              !process.OnlyBackgroundThreadsReady() ||
              (idleGxAttention != nullptr &&
               idleGxAttention->load(std::memory_order_acquire))) {
            break;
          }
        }
        if (ranIdleBoost) {
          loadBoost.RecordPostPresentBoost(process.OnlyBackgroundThreadsReady());
        }
      }
      const auto nowAfterBoost = std::chrono::steady_clock::now();
      if (nowAfterBoost < wakeDeadline) {
        std::this_thread::sleep_until(wakeDeadline);
      }
      actualSleptDelayMs = std::max(
          0.0,
          std::chrono::duration<double, std::milli>(
              std::chrono::steady_clock::now() - sleepStart)
              .count());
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
  const auto inputPhaseStart = std::chrono::steady_clock::now();
  auto stepPollTime = inputPhaseStart;
  gCurrentStepPollTime = stepPollTime;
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
  const bool useCornerCropForInput =
      !lowerScreenCenteredOverlay && activeCornerSpecPre.HasCrop();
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
                         useCornerCropForInput ? static_cast<float>(activeCornerSpecPre.CropLeft) : 0.0F,
                         useCornerCropForInput ? static_cast<float>(activeCornerSpecPre.CropTop) : 0.0F,
                         useCornerCropForInput ? static_cast<float>(activeCornerSpecPre.CropRight) : 0.0F,
                         useCornerCropForInput ? static_cast<float>(activeCornerSpecPre.CropBottom) : 0.0F,
                         lowerScreenCenteredOverlay ? &activeOverlayLayoutPre : nullptr,
                         upperScreenLogicalW,
                         upperScreenLogicalH);
  if (guestRefreshesDue == 0U && singleScreenComposerStorage.has_value() &&
      !hostGuiVisible && !Sm3dlNativeGame::SettingsMenuRuntime::HoldsInput()) {
    const auto touchScene = singleScreenComposerStorage->Scene();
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
  }
  if (auto miiResult = Sm3dlNativeGame::SettingsMenuRuntime::ConsumeMiiPickerResult();
      miiResult.has_value() && hostServicesStorage.has_value()) {
    hostServicesStorage->CompleteMiiSelector(
        miiResult->Cancelled,
        miiResult->Cancelled ? nullptr : &miiResult->Cfsd);
  }
#if defined(__SWITCH__)
  if (Sm3dlNativeGame::SettingsMenuRuntime::ConsumeMiiEditorRequest()) {
    const bool wasAudioMenuPaused = Sm3dlNativeGame::HostAudioMenuPaused();
    Sm3dlNativeGame::SetHostAudioMenuPaused(true);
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
    Sm3dlNativeGame::SetHostAudioMenuPaused(wasAudioMenuPaused);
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
    overlayInput.HideHud = hideHudNow;
    if (widescreenFilterStorage.has_value()) {
      std::array<Sm3dlNativeGame::CtrTitleProfile::LowerProbeQuad,
                 StarboardCtr::TitleOverlayInput::kMaxLowerMarks> probeQuads{};
      const size_t probeQuadCount = widescreenFilterStorage->LowerProbeQuads(probeQuads);
      for (size_t i = 0U; i < probeQuadCount; ++i) {
        overlayInput.LowerMarks[i] = {probeQuads[i].Probe, probeQuads[i].Left, probeQuads[i].Top,
                                      probeQuads[i].Right, probeQuads[i].Bottom};
      }
      overlayInput.LowerMarkCount = static_cast<uint8_t>(probeQuadCount);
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
    const auto overlayResult = titleNativeOverlay.HandleInput(overlayInput);
    titleOverlayLastResult = overlayResult;
    if (!overlayResult.SettingKey.empty()) {
      (void)Sm3dlNativeGame::SettingsMenuRuntime::SetTitleSetting(
          overlayResult.SettingKey, overlayResult.SettingValue);
    }
    if (overlayResult.OpenSettingsMenu) {
      Sm3dlNativeGame::SettingsMenuRuntime::RequestOpen();
    }
    titleOverlayHoldsGuest = overlayResult.HoldsGuest || overlayResult.OpenSettingsMenu;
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
      widescreenFilterStorage->SetLastLowerTouch(
          physicalInputFrame.Hid.TouchPressed,
          static_cast<float>(physicalInputFrame.Hid.TouchX),
          static_cast<float>(physicalInputFrame.Hid.TouchY));
    }
  } else {
    titleOverlayLastResult = {};
  }
  bottomScreenOverlayInputActive = false;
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
    if (widescreenFilterStorage.has_value()) {
      const bool hideUpperHudForGameplayModalPost =
          ovPostInput.ModalOpen && !ovPostInput.BootPhase && !ovPostInput.AutoModalActive;
      const uint8_t activeModalTabPost =
          hideUpperHudForGameplayModalPost ? bottomScreenOverlayTabs.DisplayActiveTab() : 0xFFU;
      widescreenFilterStorage->SetHideHud(hideHudNow && !ovPostInput.ModalOpen);
      widescreenFilterStorage->SetHideUpperHudForModal(hideUpperHudForGameplayModalPost);
      widescreenFilterStorage->SetActiveModalTab(activeModalTabPost);
      if (!hideUpperHudForGameplayModalPost || activeModalTabPost == 0U) {
        bottomScreenOverlayTabs.StickySidePanelDock = false;
      } else if (!bottomScreenOverlayTabs.TabTransitionInProgress() &&
                 widescreenFilterStorage->UpperModalPanelActive()) {
        bottomScreenOverlayTabs.StickySidePanelDock = true;
      }
      const bool composeLowerHud =
          titleProfile.HasLowerHudRegions() &&
          hudOverlayOnNow &&
          !hideHudNow &&
          (!titleProfile.BottomScreenAutoHideAfterBoot ||
           bottomScreenAutoHiddenAfterBoot || bottomScreenManualToggled) &&
          !ovPostInput.ModalOpen &&
          !ovPostInput.CornerVisible;
      widescreenFilterStorage->SetLowerHudComposeEnabled(composeLowerHud);
      widescreenFilterStorage->SetPreserveLowerScreenDuringCompose(
          titleNativeOverlay.Enabled());
      widescreenFilterStorage->SetLowerSubtitleComposeEnabled(!ovPostInput.ModalOpen);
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
        (physicalInputFrame.Hid.Buttons & start) != 0U;
    Sm3dlNativeGame::ObserveNativeA32PolledButton(
        physicalStartHeld, nativeCandidateDispatch.StartButtonLatch);
  }
  Sm3dlNativeGame::NativeA32InputFrame inputFrame;
  phaseTiming.InputPollSeconds += SecondsSince(inputPhaseStart);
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
    // finish indexing and decoding their initial boot/intro/title prewarm set
    // on parallel workers (capped at 8 s so a slow card can never hang boot).
    static const auto kPackPrewarmBootStart = std::chrono::steady_clock::now();
    const auto elapsedMs = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - kPackPrewarmBootStart).count();
    uint32_t packDone = 0U;
    uint32_t packTotal = 0U;
    if (elapsedMs < 8000 &&
        Sm3dl::Renderer::AzaharTexturePackRuntime::Instance().BootPrewarmProgress(
            packDone, packTotal)) {
      preparationStatus.Parts += static_cast<size_t>(packTotal);
      preparationStatus.PreparedParts += static_cast<size_t>(packDone);
      preparationStatus.ProgramsReady = false;
    }
  }
  if (preparationScreen.HoldsGuest(preparationStatus,
                                   std::chrono::steady_clock::now())) {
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
    renderStream.Submit([&] { window.EndFrame(); }, true);
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    renderStream.Submit([&] {
      realtimePacer.ResetDeadline();
      ResetRenderHeadroomTiming();
    });
    lastPresentationTime = std::chrono::steady_clock::now();
    lastCompletedFrameTime = lastPresentationTime;
    return true;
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
  const bool continuedGuestRefresh = guestRefreshInterrupted;
  uint32_t guestRefreshesRunThisPass = 0U;
  uint32_t stepsCompletedThisPass = 0U;
  bool lastRefreshCompletedStep = false;
  auto currentTopTransferCompletionId = [&]() -> uint64_t {
    if (!hostServicesStorage.has_value() || hostServicesStorage->LcdForceBlack()) return 0U;
    const auto topFramebuffer = hostServicesStorage->TopFramebuffer();
    if (!topFramebuffer.has_value()) return 0U;
    auto selected = Sm3dlNativeGame::FindSm3dlFramebufferTransfer(
        displayTransfersByOutput, topFramebuffer->AddressLeft);
    if (selected == displayTransfersByOutput.end() &&
        topFramebuffer->AddressRight != topFramebuffer->AddressLeft) {
      selected = Sm3dlNativeGame::FindSm3dlFramebufferTransfer(
          displayTransfersByOutput, topFramebuffer->AddressRight);
    }
    return selected != displayTransfersByOutput.end() ? selected->second.CompletionId : 0U;
  };
  if (continuedGuestRefresh) {
    ++guestRefreshesRunThisPass;
    const uint64_t completionBefore = currentTopTransferCompletionId();
    Sm3dlNativeGame::HangWatch::Mark(Sm3dlNativeGame::HangWatch::Stage::GuestRefresh);
    RunGuestRefresh(hostFrameGuestStart, /*loadBoostCatchingUp=*/true);
    const uint64_t completionAfter = currentTopTransferCompletionId();
    lastRefreshCompletedStep = completionAfter != 0U && completionAfter != completionBefore;
    if (lastRefreshCompletedStep) ++stepsCompletedThisPass;
    ++frameCount;
  }
  uint32_t guestRefreshesThisPass = guestRefreshesDue;
  if (continuedGuestRefresh && halfStepPresents.Active()) {
    guestRefreshesThisPass = std::min<uint32_t>(guestRefreshesThisPass, 1U);
  }
  // Any refresh of such a pass may be paused: a pass often starts with the
  // short refresh that follows a step, and the step's refresh comes second.
  const bool halfStepPass = !continuedGuestRefresh && halfStepPresents.Active();
  const bool loadBoostCatchingUp =
      continuedGuestRefresh || guestRefreshesThisPass > 1U;
  const uint32_t guestRefreshIterations =
      std::max<uint32_t>(1U, guestRefreshesThisPass);
  const bool edgeLatchActiveThisPass =
      !inputTimeline.Enabled() && !hostGuiVisible &&
      !Sm3dlNativeGame::SettingsMenuRuntime::HoldsInput();
  if (!edgeLatchActiveThisPass) {
    Sm3dlNativeGame::SharedHidEdgeCaptureRuntime().Reset(0U);
  }
  bool committedEdgeStepThisPass = false;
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
          gCurrentStepPollTime = stepPollTime;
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
      Sm3dlNativeGame::HangWatch::Mark(Sm3dlNativeGame::HangWatch::Stage::GuestRefresh);
      halfStepArmed = halfStepPass;
      RunGuestRefresh(hostFrameGuestStart, loadBoostCatchingUp);
      halfStepArmed = false;
      const uint64_t completionAfter = currentTopTransferCompletionId();
      lastRefreshCompletedStep = completionAfter != 0U && completionAfter != completionBefore;
      if (lastRefreshCompletedStep) {
        ++stepsCompletedThisPass;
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
      if (guestRefreshInterrupted) presentHostFrame = true;
    }
    // Deferred DSP frames go into the renderer wait when there is one
    // (tour24: after the presentation they delayed the next host frame).
    if (deferredDspAudioFrames != 0U && renderStream.FrameSlotsFull()) {
      ++dspAudioInRenderWait;
      DeliverDspAudioFrames(std::exchange(deferredDspAudioFrames, 0U));
    }
    if (presentHostFrame) {
      Sm3dlNativeGame::HangWatch::Mark(Sm3dlNativeGame::HangWatch::Stage::PresentVisual);
      PresentVisualFrame(presentationElapsedSeconds, visualInterpolationAlpha);
    }
    // A paused refresh is counted by the pass that finishes it.
    const bool refreshPaused = advanceGuest && guestRefreshInterrupted;
    frameCount += advanceGuest && !refreshPaused ? 1U : 0U;
    if (refreshPaused) break;
    // The game's right-eye draw list (ctr_right_eye_skip.h): switched off
    // while config/skip_right_eye (desktop SM3DL_SKIP_RIGHT_EYE=1) asks
    // for it, turned around by the comparison cycle's "righteye", and left on
    // while the title demo's sway takes the right eye's camera.
    if (advanceGuest) {
      UpdateRightEyeSkip(process.Memory(), frameCount);
      UpdateWidescreenFrustum(process.Memory());
      UpdateTitleCheats(process.Memory());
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
  }
  if (edgeLatchActiveThisPass && hostFrameCompletedStep && !committedEdgeStepThisPass) {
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
  if (guestRefreshesRunThisPass > 0U && !guestRefreshInterrupted &&
      !loadBoostCatchingUp && !hostGuiVisible &&
      loadBoost.HasPostPresentBudget() && process.OnlyBackgroundThreadsReady()) {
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
      if (!loadBoost.AllowsPostPresent(process.OnlyBackgroundThreadsReady(),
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
      const auto sliceStart = FastClockNow();
      Sm3dlNativeGame::NativeA32ProcessRunResult postResult{};
      {
        Sm3dlNativeGame::ScopedNativeBackgroundBlockQuantum quantumScope(
            Sm3dlNativeGame::NativeLoadBoost::kNative60HzActiveDrawBlockBudget);
        postResult = RunUntilGuestWait(
            process,
            Sm3dlNativeGame::NativeLoadBoost::kNative60HzActiveDrawBlockBudget,
            postGxAttention);
      }
      const double sliceSec = FastSecondsSince(sliceStart);
      phaseTiming.GuestSeconds += sliceSec;
      phaseTiming.PicaSubmitBoostSeconds += sliceSec;
      RequireRunnableGuest(postResult);
      ranPostBoost = true;
      if (postResult.Kind !=
              Sm3dlNativeGame::NativeA32ProcessRunKind::Yielded ||
          !process.OnlyBackgroundThreadsReady() ||
          (postGxAttention != nullptr &&
           postGxAttention->load(std::memory_order_acquire))) {
        break;
      }
    }
    if (ranPostBoost) {
      loadBoost.RecordPostPresentBoost(process.OnlyBackgroundThreadsReady());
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
    const bool modalChromeVisible = ovPost.ModalOpen;
    const float animDt = static_cast<float>(std::clamp(presentationElapsedSeconds, 0.001, 0.05));
    if (modalChromeVisible && !settingsMenuOpen) {
      centeredOverlayOpenProgress =
          std::min(1.0F, centeredOverlayOpenProgress + animDt * 9.0F);
      centeredOverlayWasAutoModal = ovPost.AutoModalActive;
    } else if (!settingsMenuOpen && centeredOverlayWasAutoModal &&
               centeredOverlayOpenProgress > 0.01F) {
      centeredOverlayOpenProgress =
          std::max(0.0F, centeredOverlayOpenProgress - animDt * 8.5F);
      if (centeredOverlayOpenProgress <= 0.01F) {
        centeredOverlayOpenProgress = 0.0F;
        centeredOverlayWasAutoModal = false;
      }
    } else {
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
        const auto splitLayout = ::Sm3dl::Renderer::PlaceUiOverlayLayout(
            width, height, 320.0F, 240.0F,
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
            if (showMenuShortcutHint) {
              Sm3dlNativeGame::SettingsMenuRuntime::DrawMenuShortcutHint(
                  width, height, shortcutHintAlpha,
                  activeLayoutPost.VerticalBias < 0.35F);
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
      } else if (centeredOverlayWasAutoModal && centeredOverlayOpenProgress > 0.01F &&
                 titleProfile.OverlayStyledModalChrome) {
        auto fadeSpec = lastAutoModalChromeSpec;
        fadeSpec.WindowWidth = width;
        fadeSpec.WindowHeight = height;
        fadeSpec.OpenProgress = centeredOverlayOpenProgress;
        fadeSpec.CursorActive = false;
        Sm3dlNativeGame::SettingsMenuRuntime::DrawBottomScreenModalChrome(fadeSpec);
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
  // The first frames render under the preparation screen.
  if (guiFrameActive) {
    preparationScreen.Draw(preparationStatus);
    gui->EndDraw();
  } else {
    if (reuseDeferredButtonHints) {
      renderStream.Submit([] { Fast::ReplayDeferredGui(); });
    }
    gui->CheckSaveCvars();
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
  renderStream.Submit([&, width, height,
                       presentationSerial = presentationFrameCount,
                       spikeGuestFrame = frameCount,
                       pollTime = gCurrentStepPollTime,
                       cadenceThirtyPair, pairPass,
                       delayBucket = actualDelayBucket,
                       recordHeadroom = delayEligible,
                       passToken = thisPassToken,
                       pairElapsedSeconds = presentationElapsedSeconds,
                       forcedScreenshot = std::exchange(pendingForcedScreenshot, {})] {
    const uint64_t workerIdleNow = renderStream.GetWaitStats().WorkerIdleNanoseconds;
    const double renderIdleMs =
        (gHasPrevRenderWorkerIdle && workerIdleNow >= gPrevRenderWorkerIdleNs)
            ? static_cast<double>(workerIdleNow - gPrevRenderWorkerIdleNs) / 1.0e6
            : 0.0;
    gPrevRenderWorkerIdleNs = workerIdleNow;
    gHasPrevRenderWorkerIdle = true;
    gLastPairedPictureHeadroom = {};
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
    MaybeWriteFramebufferScreenshot(
        hostArgs, api, width, height,
        static_cast<uint32_t>(presentationSerial), screenshotState,
        capturedTemporalSample ? &*capturedTemporalSample : nullptr);
    capturedTemporalSample.reset();
    const uint8_t presentedKind = renderFrameKind;
    FinishRenderFrameCost();
    const bool thirtyStep =
        cadenceThirtyPair &&
        presentedKind ==
            static_cast<uint8_t>(Sm3dlNativeGame::RenderFrameKind::Step);
#if defined(__SWITCH__)
    if (Fast::Deko3dRendererSelected()) {
      const uint32_t swapImages = Fast::Deko3dSwapchainImageCount();
      realtimePacer.ConfigureVsyncLockDrain(vsyncClock.Source(), swapImages);
      const auto vsyncSnap = vsyncClock.Read();
      if (!thirtyStep &&
          gSwapchainBacklogDrainTracker.Observe(
              vsyncSnap.Valid, vsyncClock.Source(), swapImages,
              Fast::Deko3dLastGpuAcquireWaitMs(), spikeGpuMs)) {
        realtimePacer.RequestSwapchainBacklogDrain();
      }
    } else {
      realtimePacer.ConfigureVsyncLockDrain(vsyncClock.Source(), 3U);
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
          stepPrePrepareEnabled && !cadenceThirtyPair && isInBetweenPicture;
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
    gPresentedTimestamps.PushNow();
    const uint64_t lateStepsBefore = cadenceGovernor.Stats().LateSteps;
    ObservePresentCadence(presentedKind);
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
      inputLatency.SingleStepPresented(pollTime, leadMode, swappedAt);
    } else if (presentedKind == static_cast<uint8_t>(Sm3dlNativeGame::RenderFrameKind::Full) ||
               presentedKind == static_cast<uint8_t>(Sm3dlNativeGame::RenderFrameKind::Reduced)) {
      inputLatency.SingleInBetweenPresented(swappedAt);
    }
    if (pairing) {
      PresentPairedInBetweenPicture(width, height, presentationSerial + 1U,
                                    pairElapsedSeconds + 1.0 / 60.0,
                                    spikeGuestFrame);
      const auto pairSwappedAt = std::chrono::steady_clock::now();
      if (leadMode == 0) inputLatency.InBetweenPresented(pollTime, pairSwappedAt);
      if (leadMode == 1) inputLatency.FullPresented(pollTime, pairSwappedAt);
    }
    if (recordHeadroom && realtimePacer.Enabled()) {
      Sm3dlNativeGame::InputFrameDelay::RenderHeadroomSample sample{};
      sample.RenderIdleMs = renderIdleMs;
      sample.PacerWaitMs = pacerWaitMs;
      sample.GpuWallSlackMs = gpuWallSlackMs;
      sample.GpuFinishedBeforeSwap = gpuOnTime;
      sample.DeadlineMissed = headroomDeadlineMissed;
      if (pairing && gLastPairedPictureHeadroom.Valid) {
        sample.PacerWaitMs =
            std::min(sample.PacerWaitMs, gLastPairedPictureHeadroom.PacerWaitMs);
        sample.GpuWallSlackMs =
            std::min(sample.GpuWallSlackMs, gLastPairedPictureHeadroom.GpuWallSlackMs);
        sample.GpuFinishedBeforeSwap =
            sample.GpuFinishedBeforeSwap && gLastPairedPictureHeadroom.GpuFinishedBeforeSwap;
        sample.DeadlineMissed =
            sample.DeadlineMissed || gLastPairedPictureHeadroom.DeadlineMissed;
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
    if (delayEligible) {
      inputFrameDelay.Observe(actualDelayBucket, submitWaitMs,
                              effectiveDelayFromBoundaryMs,
                              expectedCrossBoundaryMs,
                              gameObservedRenderIdleMs);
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
  // Physical-console profile: every 150 host frames, append the rate and the
  // per-frame milliseconds of each phase over that window to logs/perf.txt.
  {
    static auto windowStart = std::chrono::steady_clock::now();
    static std::array<double, 15> windowValues{};
    static uint64_t windowHostFrames = 0U;
    static uint64_t windowGuestFrames = 0U;
    if (runFrameCount - windowHostFrames >= 150U) {
      Sm3dlNativeGame::HangWatch::Mark(Sm3dlNativeGame::HangWatch::Stage::PerfWindow);
      const auto now = std::chrono::steady_clock::now();
      const double seconds = std::chrono::duration<double>(now - windowStart).count();
      const auto values = phaseTiming.Values();
      const uint64_t hostFrames = runFrameCount - windowHostFrames;
      static constexpr std::array<const char*, 15> kNames{
          "guest", "frame_start", "host_frame_start", "input", "renderer_frame_start",
          "dsp_mix", "audio_out", "pica_submit", "pica_plan", "pica_backend",
          "pica_diag", "visual_present", "visual_replay", "present", "pacing_wait"};
      // The line is built in memory and written in one piece: by the
      // service thread (config/offload_perf) or here, as before.
      // Reuse one classic-locale ostringstream across windows so we avoid
      // per-window locale mutexes and repeated heap growth on the game thread.
      const auto perfLineStart = std::chrono::steady_clock::now();
      static std::ostringstream perf = [] {
        std::ostringstream s;
        s.imbue(std::locale::classic());
        return s;
      }();
      perf.str("");
      perf.clear();
      const uint64_t guestFrameDelta =
          frameCount >= windowGuestFrames ? (frameCount - windowGuestFrames) : 0ULL;
      perf << "host_frames=" << runFrameCount << " fps=" << (hostFrames / seconds)
           << " guest_fps=" << (guestFrameDelta / seconds) << " ms/frame:";
      for (size_t index = 0; index < values.size(); ++index) {
        perf << ' ' << kNames[index] << '='
             << ((values[index] - windowValues[index]) * 1000.0 / hostFrames);
      }
      perf << " guest_in_pica=" << phaseTiming.GuestInsidePicaSubmitSeconds
           << " total_ms=" << (seconds * 1000.0 / hostFrames);
      // Half-step presents (config/fps60_half_step): active now, and the
      // refreshes paused in this window. GX worker (config/gx_worker): its
      // requests, its frontend time and the game thread's waits for it, per
      // host frame.
      {
        static uint64_t windowHalfStepPauses = 0U;
        static uint64_t windowPairPictures = 0U;
        const uint64_t pairPictures =
            pairPresentedPictures.load(std::memory_order_relaxed);
        perf << " pair=" << (fps60PairPresents ? 1 : 0)
             << " pair_pictures=" << (pairPictures - windowPairPictures)
             << " pictures_fps="
             << ((hostFrames + static_cast<double>(pairPictures -
                                                    windowPairPictures)) /
                 seconds);
        windowPairPictures = pairPictures;
        perf << " half_step=" << (halfStepPresents.Active() ? 1 : 0)
             << " half_step_pauses=" << (halfStepPauses - windowHalfStepPauses)
             << " load_boosted=" << loadBoost.TotalBoostedRefreshes()
             << " cpu_boost_load=" << (loadCpuBoostApplied ? 1 : 0)
             << " cpu_boost_switches=" << loadCpuBoostSwitches;
        windowHalfStepPauses = halfStepPauses;
        if (gxWorkerStorage.has_value() && gxWorkerStorage->Enabled()) {
          static Sm3dlNativeGame::NativePicaGxWorkerStats windowGx{};
          const auto gx = gxWorkerStorage->Stats();
          perf << " gx_jobs=" << (gx.Jobs - windowGx.Jobs) << " gx_work_ms="
               << (static_cast<double>(gx.WorkNanoseconds - windowGx.WorkNanoseconds) / 1.0e6 / hostFrames)
               << " gx_wait_ms="
               << (static_cast<double>(gx.WaitNanoseconds - windowGx.WaitNanoseconds) / 1.0e6 / hostFrames)
               << " gx_holds=" << (gx.Holds - windowGx.Holds)
               << " gx_hold_refreshes=" << (gx.HoldRefreshes - windowGx.HoldRefreshes)
               << " gx_hold_early=" << (gx.EarlyReleases - windowGx.EarlyReleases);
          {
            const auto &eye = rightEyeSkip.GetStats();
            const auto &wf = widescreenFrustum.GetStats();
            perf << " right_eye_skip=" << (eye.Skipping ? 1 : 0) << " right_eye_writes=" << eye.Writes
                 << " right_eye_scans=" << eye.Scans
                 << " shadow_margin=" << (shadowMarginGate.Enabled() ? 1 : 0)
                 << " shadow_margin_draws=" << shadowMarginGate.LastMeanDraws()
                 << " shadow_margin_switches=" << shadowMarginGate.Switches()
                 << " frustum_wide=" << (wf.Patched ? 1 : 0)
                 << " frustum_calls=" << wf.HookCalls
                 << " frustum_patch_calls=" << wf.FrustumPatchCalls;
          }
          windowGx = gx;
          // Reads that fetched a deferred range (the event the hold guards
          // against; config/gx_hold_early assumes it stays rare).
          static uint64_t windowResolves = 0U;
          const uint64_t resolves = Sm3dlNativeGame::NativeA32DeferredReadResolves();
          perf << " deferred_resolves=" << (resolves - windowResolves);
          windowResolves = resolves;
        }
      }
      // Clocks of this window (sys-clk IPC, read only; -1 when unknown): one
      // IPC per window, after `now`, so it is not billed to this window.
      {
        Sm3dlNativeGame::HangWatch::StageScope hangClocks(
            Sm3dlNativeGame::HangWatch::Stage::PerfClocks);
        perf << ' ' << Sm3dlNativeGame::SwitchClockPerfSummary();
      }
      if (hostAudioStream != nullptr) {
        perf << ' ' << hostAudioStream->PerfSummary();
      }
      // Plan builds off the guest thread (deferred planning): ms per host
      // frame on the plan worker and on the render thread / dependency
      // flushes ("late": the worker had not reached them yet).
      {
        static Sm3dlNativeGame::Sm3dlPicaDeferredPlanStats windowPlanStats{};
        const auto planStats = picaPlanBuilder.Stats();
        const auto perFrameMs = [&](uint64_t now, uint64_t before) {
          return static_cast<double>(now - before) / 1.0e6 / hostFrames;
        };
        perf << " pica_plan_deferred=" << (picaPlanBuilder.Deferred() ? 1 : 0)
             << " plan_worker=" << (picaPlanBuilder.WorkerEnabled() ? 1 : 0)
             << " plan_worker_ms="
             << perFrameMs(planStats.WorkerBuildNanoseconds,
                           windowPlanStats.WorkerBuildNanoseconds)
             << " plan_late_ms="
             << perFrameMs(planStats.ConsumerBuildNanoseconds,
                           windowPlanStats.ConsumerBuildNanoseconds)
             << " plan_late_draws="
             << (planStats.ConsumerBuilds - windowPlanStats.ConsumerBuilds)
             << " plan_serial_ms="
             << perFrameMs(planStats.SerialBuildNanoseconds,
                           windowPlanStats.SerialBuildNanoseconds)
             // Must stay small and constant (recycled batches).
             << " plan_batches_live=" << planStats.LiveBatches
             << " plan_batches_queued=" << planStats.QueuedBatches
             << " plan_batches_allocated=" << planStats.AllocatedBatches
             // Build-mutex contention, ms per host frame and count: render
             // thread (resolves) and worker; resolve_locks = acquisitions by
             // the resolves (runs of up to 32 draws, not one per draw).
             << " plan_lock_wait_render_ms="
             << perFrameMs(planStats.ConsumerLockWaitNanoseconds,
                           windowPlanStats.ConsumerLockWaitNanoseconds)
             << " plan_lock_waits_render="
             << (planStats.ConsumerLockWaits - windowPlanStats.ConsumerLockWaits)
             << " plan_lock_wait_worker_ms="
             << perFrameMs(planStats.WorkerLockWaitNanoseconds,
                           windowPlanStats.WorkerLockWaitNanoseconds)
             << " plan_resolve_locks="
             << (planStats.ConsumerLocks - windowPlanStats.ConsumerLocks)
             << " plan_worker_idle_ms="
             << perFrameMs(planStats.WorkerIdleNanoseconds,
                           windowPlanStats.WorkerIdleNanoseconds);
        windowPlanStats = planStats;
      }
      // Waits between threads, ms per host frame: the guest blocked by the
      // frames-in-flight limit (renderer behind) or in Drain/Run (synchronous
      // renderer work), the render thread without commands (guest behind),
      // and the pacer's tail (spin = busy-wait, oversleep = woke late).
      {
        static Sm3dlNativeGame::NativeRenderCommandStream::WaitStats previousWaits{};
        static Sm3dlNativeGame::NativePacerTailCounters previousTail{};
        const auto waits = renderStream.GetWaitStats();
        const auto tail = realtimePacer.TailCounters();
        const auto perFrameMs = [&](uint64_t now, uint64_t before) {
          return static_cast<double>(now - before) / 1.0e6 / hostFrames;
        };
        perf << " sync: guest_wait_frames_ms="
             << perFrameMs(waits.SubmitWaitNanoseconds, previousWaits.SubmitWaitNanoseconds)
             << " guest_wait_frames_n=" << (waits.SubmitWaits - previousWaits.SubmitWaits)
             << " guest_wait_drain_ms="
             << perFrameMs(waits.DrainWaitNanoseconds, previousWaits.DrainWaitNanoseconds)
             << " guest_wait_drain_n=" << (waits.DrainWaits - previousWaits.DrainWaits)
             << " render_idle_ms="
             << perFrameMs(waits.WorkerIdleNanoseconds, previousWaits.WorkerIdleNanoseconds)
             << " signals_skipped=" << (waits.SkippedNotifies - previousWaits.SkippedNotifies)
             << " pacer_spin_ms="
             << perFrameMs(tail.SpinNanoseconds, previousTail.SpinNanoseconds)
             << " pacer_oversleep_ms="
             << perFrameMs(tail.OversleepNanoseconds, previousTail.OversleepNanoseconds)
             << " pacer_oversleep_max_ms="
             << static_cast<double>(realtimePacer.TakeMaximumOversleepNanoseconds()) / 1.0e6
             << " early_slot=" << (earlyFrameSlot ? 1 : 0)
             << " early_slot_releases="
             << (waits.EarlyFrameSlotReleases - previousWaits.EarlyFrameSlotReleases)
             << " early_slot_clock_frames=" << earlySlotClockFrames
             << ' ' << Sm3dlNativeGame::SwitchThreadPerfSummary()
             // Hang watchdog (logs/hang.txt): on, and reports written.
             << " hang_wd=" << (Sm3dlNativeGame::HangWatch::Running() ? 1 : 0)
             << " hang_reports=" << Sm3dlNativeGame::HangWatch::ReportsWritten();
#if defined(__SWITCH__)
        // Guard pages (config/guard_alloc): blocks made, live, quarantined.
        if (const auto guard = Sm3dlNativeGame::GuardAlloc::CurrentStats(); guard.Enabled) {
          perf << " guard_alloc=1 guard_made=" << guard.Guarded
               << " guard_live=" << guard.Live
               << " guard_quarantine=" << guard.Quarantined
               << " guard_fallbacks=" << guard.Fallbacks
               << " guard_skipped=" << guard.Skipped
               << " guard_canary=" << (guard.Canary ? 1 : 0)
               << " guard_canary_hits=" << guard.CanaryHits
               << " guard_double_frees=" << guard.DoubleFrees;
        }
#endif
        previousWaits = waits;
        previousTail = tail;
      }
      // Paced interpolation (config/fps60) and frame costs: frames of each
      // kind in the window, their GPU ms (GL_TIMESTAMP; gpu_timer=0 until
      // the clock is calibrated) and render-thread ms, the governor's level
      // and estimates, and the native replays skipped.
      {
        static NativeA32WindowSession::InterpolationPerfCounters previous{};
        NativeA32WindowSession::InterpolationPerfCounters current;
        {
          std::lock_guard lock(interpolationPerfMutex);
          current = interpolationPerf;
        }
        const auto frames = [&](size_t kind) {
          return current.Frames[kind] - previous.Frames[kind];
        };
        {
          // Controller read to swap (sm3dl_native_input_latency.h).
          const auto lag = inputLatency.Take();
          perf << " lag: lag_first_ms=" << lag.FirstMedianMs << " lag_first_max_ms=" << lag.FirstMaxMs
               << " lag_full_ms=" << lag.FullMedianMs << " lag_full_max_ms=" << lag.FullMaxMs
               << " lag_samples=" << lag.Samples
               << " frame_delay_ms=" << inputFrameDelayTotalMs / static_cast<double>(hostFrames)
               << " slot_wait_ms=" << frameSlotWaitTotalMs / static_cast<double>(hostFrames);
          inputFrameDelayTotalMs = 0.0;
          frameSlotWaitTotalMs = 0.0;
        }
        perf << " interp: pacing=" << (interpolationPacingOptions.KeepGameSpeed ? 1 : 0)
             << " interp_scale=" << current.ReducedScale
             << " level=" << Sm3dlNativeGame::InterpolatedSampleLevelName(
                    static_cast<Sm3dlNativeGame::InterpolatedSampleLevel>(current.Level))
             << " step_frames=" << frames(1)
             << " interp_frames=" << frames(2)
             << " interp_reduced=" << frames(3)
             << " interp_dropped=" << frames(4)
             << " other_frames=" << frames(0)
             << " reduced_refused=" << (current.ReducedRefused - previous.ReducedRefused)
             << " repeat_fallbacks=" << (current.RepeatFallbacks - previous.RepeatFallbacks)
             << " native_replay_skipped=" << (current.NativeReplaysSkipped - previous.NativeReplaysSkipped)
             << " probes=" << (current.Probes - previous.Probes)
             << " level_changes=" << (current.LevelChanges - previous.LevelChanges)
             << Sm3dlNativeGame::Sm3dlPicaDepthPrepassAutoReport()
             << " gpu_timer=" << (current.GpuTimer ? 1 : 0)
             << " gpu_ns_per_tick=" << current.GpuFactor;
        for (size_t kind = 0U; kind < Sm3dlNativeGame::kRenderFrameKindCount; ++kind) {
          const uint64_t gpuFrames = current.GpuFrames[kind] - previous.GpuFrames[kind];
          if (gpuFrames != 0U) {
            perf << " gpu_ms_" << Sm3dlNativeGame::kRenderFrameKindNames[kind] << '='
                 << ((current.GpuMs[kind] - previous.GpuMs[kind]) / gpuFrames);
            if (kind == 1U) {
              // The settings menu's "Show GPU time" line (gpu_ms_step).
              Sm3dlNativeGame::SettingsMenuRuntime::SetGpuMsStep(
                  (current.GpuMs[kind] - previous.GpuMs[kind]) / gpuFrames);
            }
          }
          if (frames(kind) != 0U) {
            perf << " rt_ms_" << Sm3dlNativeGame::kRenderFrameKindNames[kind] << '='
                 << ((current.CpuMs[kind] - previous.CpuMs[kind]) / frames(kind))
                 // Part of rt_ms_ blocked at the window acquire (not costed
                 // with config/interp_cpu_exclude_wait).
                 << " rt_wait_ms_" << Sm3dlNativeGame::kRenderFrameKindNames[kind] << '='
                 << ((current.WaitMs[kind] - previous.WaitMs[kind]) / frames(kind));
          }
        }
        // Visual-frame preparation before the first draw (matching and
        // analysis of the new guest frame) and its samples, ms per host frame.
        const auto visualMs = [&](uint64_t now, uint64_t before) {
          return static_cast<double>(now - before) / 1.0e6 / hostFrames;
        };
        perf << " rt_prepare_ms="
             << visualMs(current.VisualTiming.MatchingNanoseconds +
                             current.VisualTiming.AnalysisNanoseconds,
                         previous.VisualTiming.MatchingNanoseconds +
                             previous.VisualTiming.AnalysisNanoseconds)
             << " rt_match_ms="
             << visualMs(current.VisualTiming.MatchingNanoseconds,
                         previous.VisualTiming.MatchingNanoseconds)
             << " rt_sample_ms="
             << visualMs(current.VisualTiming.SamplingNanoseconds,
                         previous.VisualTiming.SamplingNanoseconds)
             << " preprep_prep="
             << (current.PrePrepare.ConsumedPrepare -
                 previous.PrePrepare.ConsumedPrepare)
             << " preprep_samp="
             << (current.PrePrepare.ConsumedSample -
                 previous.PrePrepare.ConsumedSample)
             << " preprep_skip="
             << (current.PrePrepare.SkippedBudget -
                 previous.PrePrepare.SkippedBudget)
             << " preprep_tight="
             << (current.PrePrepare.EarlyTightDeadline -
                 previous.PrePrepare.EarlyTightDeadline)
             << " preprep_to="
             << (current.PrePrepare.WaitTimedOut -
                 previous.PrePrepare.WaitTimedOut)
             << " preprep_mis="
             << (current.PrePrepare.DiscardedMismatch -
                 previous.PrePrepare.DiscardedMismatch);
        // Draws without a partner (config/interp_exact_step,
        // config/interp_carry_unmatched): per transition in the window.
        {
          const auto &now = current.Unmatched;
          const auto &before = previous.Unmatched;
          const auto transitions = now.Transitions - before.Transitions;
          const auto perTransition = [&](uint64_t a, uint64_t b) {
            return transitions != 0U ? static_cast<double>(a - b) / transitions
                                     : 0.0;
          };
          const auto options = preparedVisualTransition.Options();
          perf << " exact_step=" << (options.ExactStep ? 1 : 0)
               << " carry_unmatched=" << (options.CarryUnmatched ? 1 : 0)
               << " carry_rows=" << (Sm3dlNativeGame::Sm3dlPicaVisualCarryCameraRowsEnabled() ? 1 : 0)
               << " carry_particles=" << (Sm3dlNativeGame::Sm3dlPicaVisualCarryParticlesEnabled() ? 1 : 0)
               << " carry_rows_proj=" << (Sm3dlNativeGame::Sm3dlPicaVisualCarryRowsProjectionEnabled() ? 1 : 0)
               << " transitions=" << transitions
               << " trans_unmatched=" << (now.WithUnmatched - before.WithUnmatched)
               << " unmatched_prev=" << perTransition(now.UnmatchedPrevious, before.UnmatchedPrevious)
               << " unmatched_cur=" << perTransition(now.UnmatchedCurrent, before.UnmatchedCurrent)
               << " carried_cur=" << perTransition(now.CarriedCurrent, before.CarriedCurrent)
               << " inserted_prev=" << perTransition(now.InsertedPrevious, before.InsertedPrevious)
               << " unmatched_no_camera=" << perTransition(now.WithoutCamera, before.WithoutCamera)
               << " rows_proj_rejected=" << perTransition(now.RowsProjectionRejected, before.RowsProjectionRejected)
               << " camera_measured=" << (now.CameraMeasured - before.CameraMeasured)
               << " discontinuities=" << (now.Discontinuities - before.Discontinuities);
        }
        perf << " est_step_ms=" << current.StepCostMs
             << " est_full_ms=" << current.FullEstimateMs
             << " est_reduced_ms=" << current.ReducedEstimateMs
             << " pair_budget_ms=" << current.BudgetMs
             << " decision_budget_ms=" << current.DecisionBudgetMs;
        // Dynamic resolution (config/dynamic_resolution): on, the scale now
        // and its lowest, the mean scale of the presented top-screen frames
        // in the window, the controller's pair average (GPU ms) and its
        // changes (down/up, ups undone soon) in the window.
        {
          static uint64_t previousPresented = 0U, previousMilli = 0U,
                          previousApplied = 0U, previousAppliedDraw = 0U;
          const auto &backendScale = Fast::PicaGlDynamicScale::gState;
          const uint64_t presented =
              backendScale.PresentedFrames.load(std::memory_order_relaxed);
          const uint64_t milli =
              backendScale.PresentedScaleMilli.load(std::memory_order_relaxed);
          const uint64_t applied =
              backendScale.Applied.load(std::memory_order_relaxed);
          const uint64_t appliedDraw =
              backendScale.AppliedAtDraw.load(std::memory_order_relaxed);
          const uint64_t presentedWindow = presented - previousPresented;
          perf << " drs=" << (current.DrsActive ? 1 : 0)
               << " drs_scale=" << current.DrsScale
               << " drs_min=" << current.DrsMinScale << " drs_scale_avg="
               << (presentedWindow != 0U
                       ? static_cast<double>(milli - previousMilli) /
                             1000.0 / static_cast<double>(presentedWindow)
                       : 0.0)
               << " drs_pair_ms=" << current.DrsPairMs
               << " drs_changes=" << (current.Drs.Changes - previous.Drs.Changes)
               << " drs_downs=" << (current.Drs.Downs - previous.Drs.Downs)
               << " drs_ups=" << (current.Drs.Ups - previous.Drs.Ups)
               << " drs_bounces=" << (current.Drs.Bounces - previous.Drs.Bounces)
               << " drs_applied=" << (applied - previousApplied)
               << " drs_applied_draw=" << (appliedDraw - previousAppliedDraw)
               << " drs_shed=" << (current.Drs.Shedding - previous.Drs.Shedding)
               << " drs_exempt="
               << backendScale.ExemptTargets.load(std::memory_order_relaxed);
          previousAppliedDraw = appliedDraw;
          previousPresented = presented;
          previousMilli = milli;
          previousApplied = applied;
        }
        previous = current;
      }
      // Presentation cadence (config/fps60_mode, sm3dl_native_cadence_governor.h),
      // per window: presents 1/2/3/4+ refreshes after the previous one, how
      // many refreshes each new picture stayed (hold_), repeats of the same
      // picture, changes of hold between consecutive pictures, late steps,
      // guest frames never shown, the lock (60/30) and its changes, ms at
      // 30, and the game thread's step pair (mean and p90 of the last 64).
      {
        static Sm3dlNativeGame::CadenceStats previousCadence{};
        static uint64_t previousSuperseded = 0U;
        Sm3dlNativeGame::CadenceStats cadence;
        bool thirty = false;
        double holdSeconds = 0.0;
        double gameP90 = 0.0;
        uint64_t superseded = 0U;
        {
          std::lock_guard lock(interpolationPerfMutex);
          cadence = interpolationPerf.Cadence;
          thirty = interpolationPerf.CadenceThirty;
          holdSeconds = interpolationPerf.CadenceHoldSeconds;
          gameP90 = interpolationPerf.GamePairP90Ms;
          superseded = interpolationPerf.SupersededFrames;
        }
        const auto delta = [](uint64_t now, uint64_t before) {
          return now - before;
        };
        static constexpr std::array<const char *, 4> kBuckets{"1", "2", "3",
                                                              "4p"};
        perf << " cadence: fps60_mode="
             << Sm3dlNativeGame::Fps60ModeName(
                    interpolationPacingOptions.Fps60Mode.Mode)
             << " lock=" << (thirty ? 30 : 60);
        for (size_t bucket = 0U; bucket < kBuckets.size(); ++bucket)
          perf << " present_" << kBuckets[bucket] << '='
               << delta(cadence.Intervals[bucket],
                        previousCadence.Intervals[bucket]);
        for (size_t bucket = 0U; bucket < kBuckets.size(); ++bucket)
          perf << " hold_" << kBuckets[bucket] << '='
               << delta(cadence.Holds[bucket], previousCadence.Holds[bucket]);
        const uint64_t pairs = cadence.GamePairs - previousCadence.GamePairs;
        perf << " repeats=" << delta(cadence.Repeats, previousCadence.Repeats)
             << " cadence_switches="
             << delta(cadence.CadenceSwitches, previousCadence.CadenceSwitches)
             << " late_steps="
             << delta(cadence.LateSteps, previousCadence.LateSteps)
             << " superseded_frames=" << (superseded - previousSuperseded)
             << " lock_changes="
             << delta(cadence.LockChanges, previousCadence.LockChanges)
             << " lock30_ms="
             << (cadence.ThirtySeconds - previousCadence.ThirtySeconds) * 1000.0
             << " hold_s=" << holdSeconds << " game_pair_ms="
             << (pairs != 0U ? (cadence.GamePairMsSum -
                                previousCadence.GamePairMsSum) /
                                   static_cast<double>(pairs)
                             : 0.0)
             << " game_pair_p90_ms=" << gameP90;
        // Late presentations by cause since the start (logs/hitches.txt) + micro-hitch buckets.
        for (size_t cause = 0U; cause < hitchCounts.size(); ++cause)
          perf << " hitch_"
               << Sm3dlNativeGame::HitchCauseName(
                      static_cast<Sm3dlNativeGame::HitchCause>(cause))
               << '=' << hitchCounts[cause].load(std::memory_order_relaxed);
        perf << " micro_17=" << hitchMicroBuckets[0].load(std::memory_order_relaxed)
             << " micro_18_5=" << hitchMicroBuckets[1].load(std::memory_order_relaxed)
             << " micro_20=" << hitchMicroBuckets[2].load(std::memory_order_relaxed)
             << " micro_25=" << hitchMicroBuckets[3].load(std::memory_order_relaxed);
        // Frames that lost their vsync in this window (logs/spikes.txt):
        // refreshes lost, by the stage that went over budget.
        if (frameSpikesEnabled) {
          static Sm3dlNativeGame::FrameSpikeTotals::Snapshot previousSpikes;
          static uint64_t previousHolds = 0U;
          const auto spikes = spikeTotals.Take();
          const uint64_t holds = spikeHoldPresents.load(std::memory_order_relaxed);
          perf << " missed_refresh="
               << (spikes.MissedRefreshes - previousSpikes.MissedRefreshes)
               << " missed_frames="
               << (spikes.MissedFrames - previousSpikes.MissedFrames);
          for (size_t stage = 0U; stage < Sm3dlNativeGame::kSpikeStageCount; ++stage)
            perf << " missed_by_stage_"
                 << Sm3dlNativeGame::SpikeStageName(
                        static_cast<Sm3dlNativeGame::SpikeStage>(stage))
                 << '='
                 << (spikes.MissedByStage[stage] - previousSpikes.MissedByStage[stage]);
          perf << " hold_presents=" << (holds - previousHolds)
               << " spikes_dropped=" << spikeRing.Dropped();
          const auto vsync = vsyncClock.Read();
          const auto tail = realtimePacer.TailCounters();
          perf << " vsync_clock=" << (vsync.Valid ? 1 : 0)
               << " vsync_period_us=" << (vsync.PeriodNs / 1000.0)
               << " vsync_resets=" << vsync.Resets
               << " pacer_vsync=" << (pacerVsyncConfigured ? 1 : 0)
               << " pacer_vsync_waits=" << tail.VsyncAnchoredWaits
               << " pacer_vsync_snap_max_us="
               << (tail.MaximumVsyncSnapNanoseconds / 1000U);
          previousSpikes = spikes;
          previousHolds = holds;
          DrainFrameSpikes();
        }
        // Guest time per guest thread in this window: thr_<entry>_us and
        // thr_<entry>_n (dispatches).
        perf << " audio_deferred=" << (deferDspAudio ? 1 : 0)
             << " audio_in_render_wait=" << dspAudioInRenderWait;
        if (process.ThreadTimingEnabled()) {
          static std::array<Sm3dlNativeGame::NativeA32ThreadTime,
                            Sm3dlNativeGame::kNativeA32ThreadTimeSlots>
              previousThreads{};
          const auto& threads = process.ThreadTimes();
          for (size_t i = 0U; i < threads.size(); ++i) {
            if (threads[i].Dispatches == 0U) break;
            perf << " thr_" << std::hex << threads[i].EntryAddress << std::dec
                 << "_us="
                 << (threads[i].Nanoseconds - previousThreads[i].Nanoseconds) / 1000U
                 << " thr_" << std::hex << threads[i].EntryAddress << std::dec
                 << "_n=" << (threads[i].Dispatches - previousThreads[i].Dispatches);
          }
          previousThreads = threads;
        }
        // Textures the plan worker decoded ahead (hit) or the render thread
        // still decoded itself (miss), since the start.
        {
          const auto predecode =
              Fast::Sm3dl::SharedPicaPredecodeCache().Snapshot();
          perf << " predecode_hit=" << predecode.Hits
               << " predecode_miss=" << predecode.Misses
               << " predecode_evicted=" << predecode.Evicted
               << " predecode_kb=" << (predecode.Bytes >> 10U);
        }
        previousCadence = cadence;
        previousSuperseded = superseded;
      }
      // GPU residency and memory: every live count and byte total must stay
      // bounded over a long session (a texture cache that never released
      // ran the console out of memory after ~8 minutes).
      const auto gpu = api.GetNativePicaBackendStats();
      {
        constexpr double kMb = 1024.0 * 1024.0;
        perf << " gl_textures_live=" << gpu.TexturesLive
             << " gl_tex_mb=" << (gpu.TextureBytes / kMb)
             << " gl_tex_budget_mb=" << (gpu.TextureBudgetBytes / kMb)
             << " gl_tex_created=" << gpu.TexturesCreated
             << " gl_tex_evicted=" << gpu.TexturesEvicted
             << " gl_luts_live=" << gpu.LutsLive
             << " gl_lut_mb=" << (gpu.LutBytes / kMb)
             << " gl_programs=" << gpu.ProgramsLive
             << " gl_targets=" << gpu.TargetsLive
             << " gl_target_mb=" << (gpu.TargetBytes / kMb)
             << " gl_slab_mb=" << (gpu.SlabBytes / kMb)
             << " gl_displays=" << gpu.DisplaysLive
             << " gl_buffers_live=" << gpu.GeometryBuffersLive
             << " gl_buffer_mb=" << (gpu.GeometryBufferBytes / kMb)
             << " gl_geometry_entries=" << gpu.GeometryRegistryEntries
             << " gl_ring_orphans=" << gpu.StreamRingOrphans
             << " gl_oom=" << gpu.OutOfMemoryEvents
             << " gl_draws_skipped=" << gpu.SkippedDraws;
        // config/skip_bottom_screen: samples by decision (cumulative).
        if (picaPresentationScheduler.SkipBottomScreen()) {
          const auto bottom = picaPresentationScheduler.TakeBottomSkipCounters();
          perf << " bottom_skip: draws=" << bottom.SkippedDraws
               << " missing_sources=" << bottom.MissingSources;
          for (size_t reason = 0; reason < bottom.Samples.size(); ++reason) {
            perf << ' '
                 << Sm3dlNativeGame::BottomSkipReasonName(
                        static_cast<Sm3dlNativeGame::BottomSkipReason>(reason))
                 << '=' << bottom.Samples[reason];
          }
        }
        // Lock-free arena every window. The bytes in use need mallinfo(),
        // which holds the malloc lock shared with Mesa and walks the heap
        // (a corrupted heap crashes there): opt-in only, with
        // config/heap_stats or config/gpu_timing, every 20th window.
        static uint32_t heapWindows = 0U;
        if (&__malloc_current_mallinfo != nullptr) {
          const volatile size_t& arena = __malloc_current_mallinfo.arena;
          perf << " heap_arena_mb=" << (static_cast<double>(arena) / kMb);
        }
        if (&__malloc_max_sbrked_mem != nullptr) {
          const volatile size_t& peak = __malloc_max_sbrked_mem;
          perf << " heap_arena_peak_mb=" << (static_cast<double>(peak) / kMb);
        }
        const uint32_t heapEvery =
            switchHeapCheckWindows != 0U ? switchHeapCheckWindows : 20U;
        // Not mallinfo(): with a corrupted free list (a double free leaves
        // p->bk == p) its walk never ends while it holds the malloc lock, and
        // the whole process freezes without a crash report (switch-logs/
        // crash1, 2026-10-17). The bounded walk checks every link and reports
        // instead (sm3dl_heap_bin_check.h); after a corruption it stops.
        static bool heapCorrupt = false;
        if ((switchHeapStatsEnabled || switchHeapCheckWindows != 0U) && !heapCorrupt &&
            heapWindows++ % heapEvery == 0U) {
          uint64_t usedBytes = 0U;
          Sm3dlNativeGame::HeapBinCheckResult heap;
          {
            Sm3dlNativeGame::HangWatch::StageScope hangHeap(
                Sm3dlNativeGame::HangWatch::Stage::PerfHeapWalk);
            heap = Sm3dlNativeGame::CheckSwitchMallocHeap(&usedBytes);
          }
          perf << " heap_used_mb=" << (static_cast<double>(usedBytes) / kMb)
               << " heap_free_chunks=" << heap.FreeChunks;
          if (!heap.Ok) {
            heapCorrupt = true;
            char details[512];
            Sm3dlNativeGame::HangWatch::Text text(details, sizeof(details));
            text.Str("heap_corrupt=").Str(heap.Reason).Str(" bin=").Dec(heap.Bin)
                .Str(" chunk=").Hex(heap.Chunk).Str(" size=").Hex(heap.ChunkSize)
                .Str(" fd=").Hex(heap.ChunkFd).Str(" bk=").Hex(heap.ChunkBk)
                .Str(" steps=").Dec(heap.Steps).Str(" host_frames=").Dec(runFrameCount);
            perf << ' ' << text.Data();
            Sm3dlNativeGame::HangWatch::ReportEvent(
                "HEAP CORRUPTED (scan of the malloc bins)", text.Data());
          }
        }
        uint64_t usedMemory = 0U;
        uint64_t totalMemory = 0U;
        if (R_SUCCEEDED(svcGetInfo(&usedMemory, InfoType_UsedMemorySize,
                                   CUR_PROCESS_HANDLE, 0)) &&
            R_SUCCEEDED(svcGetInfo(&totalMemory, InfoType_TotalMemorySize,
                                   CUR_PROCESS_HANDLE, 0))) {
          perf << " proc_used_mb=" << (usedMemory / kMb)
               << " proc_total_mb=" << (totalMemory / kMb);
        }
      }
      // OpenGL PICA draw path (config/gl_stats), per host frame: draws,
      // fixed-function GL calls issued and dropped by the state cache
      // (config/gl_state_cache), binds, uniform uploads and render-thread
      // time inside SubmitPicaDraw.
      {
        const auto& gl = gpu;
        if (gl.GlStatsEnabled) {
          static decltype(api.GetNativePicaBackendStats()) windowGl{};
          if (gl.PicaDraws < windowGl.PicaDraws ||
              gl.PicaPresents < windowGl.PicaPresents) {
            windowGl = {}; // backend state was recreated
          }
          const auto perFrame = [&](uint64_t now, uint64_t before) {
            return static_cast<double>(now - before) / hostFrames;
          };
          const uint64_t draws = gl.PicaDraws - windowGl.PicaDraws;
          const uint64_t issued =
              gl.GlStateCallsIssued - windowGl.GlStateCallsIssued;
          const uint64_t skipped =
              gl.GlStateCallsSkipped - windowGl.GlStateCallsSkipped;
          const uint64_t nanoseconds =
              gl.PicaDrawNanoseconds - windowGl.PicaDrawNanoseconds;
          perf << " gl_cache=" << (gl.GlStateCacheEnabled ? 1 : 0)
               << " gl_draws=" << perFrame(gl.PicaDraws, windowGl.PicaDraws)
               << " gl_presents="
               << perFrame(gl.PicaPresents, windowGl.PicaPresents)
               << " gl_state_calls=" << static_cast<double>(issued) / hostFrames
               << " gl_state_skipped="
               << static_cast<double>(skipped) / hostFrames
               << " gl_state_calls_per_draw="
               << (draws != 0U ? static_cast<double>(issued) / draws : 0.0)
               << " gl_program_binds="
               << perFrame(gl.GlProgramBinds, windowGl.GlProgramBinds)
               << " gl_texture_binds="
               << perFrame(gl.GlTextureBinds, windowGl.GlTextureBinds)
               << " gl_vao_binds="
               << perFrame(gl.GlVertexArrayBinds, windowGl.GlVertexArrayBinds)
               << " gl_fb_binds="
               << perFrame(gl.GlFramebufferBinds, windowGl.GlFramebufferBinds)
               << " gl_ubo_uploads="
               << perFrame(gl.PublishedUniformUploads,
                           windowGl.PublishedUniformUploads)
               << " gl_draw_ms="
               << static_cast<double>(nanoseconds) / 1.0e6 / hostFrames
               << " gl_us_per_draw="
               << (draws != 0U ? static_cast<double>(nanoseconds) / 1.0e3 / draws
                               : 0.0);
          windowGl = gl;
        }
      }
      // Work taken off the game thread (config/offload_*), per host frame:
      // the guest thread's time inside the draw submissions (part of
      // `guest`: decode, vertex/index/texture snapshots, hashes) and its
      // bytes, pica_submit without the guest resumed inside it, and the
      // game-thread cost of the previous perf line (format + write/enqueue).
      {
        static Sm3dlNativeGame::Sm3dlNativePicaSubmissionQueue::CaptureCounters
            previousCapture{};
        static double previousGuestInPica = 0.0;
        static double previousPicaSubmit = 0.0;
        static double previousPicaBoost = 0.0;
        static double previousPicaWait = 0.0;
        static double previousPicaDeliver = 0.0;
        static uint64_t previousWriterNanoseconds = 0U;
        const auto capture = submissionQueueStorage->Counters();
        const double picaSubmitSeconds = phaseTiming.PicaSubmitSeconds;
        const double picaSubmitDelta = picaSubmitSeconds - previousPicaSubmit;
        const double guestInPicaDelta =
            phaseTiming.GuestInsidePicaSubmitSeconds - previousGuestInPica;
        const double picaBoostDelta =
            phaseTiming.PicaSubmitBoostSeconds - previousPicaBoost;
        const double picaWaitDelta =
            phaseTiming.PicaSubmitWaitSeconds - previousPicaWait;
        const double picaDeliverDelta =
            phaseTiming.PicaSubmitDeliverSeconds - previousPicaDeliver;
        perf << " offload: offload_capture=" << (offload.Capture ? 1 : 0)
             << " offload_plan=" << (offload.Plan ? 1 : 0)
             << " offload_perf=" << (perfWriter.has_value() ? 1 : 0)
             << " offload_actors=" << (offload.Actors ? 1 : 0)
             << " pica_capture_ms="
             << static_cast<double>(capture.Nanoseconds - previousCapture.Nanoseconds) /
                    1.0e6 / hostFrames
             << " pica_capture_draws="
             << static_cast<double>(capture.Draws - previousCapture.Draws) / hostFrames
             << " capture_copy_kb="
             << static_cast<double>(capture.CopiedBytes - previousCapture.CopiedBytes) /
                    1024.0 / hostFrames
             << " capture_hash_kb="
             << static_cast<double>(capture.HashedBytes - previousCapture.HashedBytes) /
                    1024.0 / hostFrames
             << " index_range_reuses="
             << static_cast<double>(capture.IndexRangeReuses -
                                    previousCapture.IndexRangeReuses) /
                    hostFrames
             << " pica_submit_host_ms="
             << (picaSubmitDelta - guestInPicaDelta) * 1000.0 / hostFrames
             << " pica_submit_guest_ms="
             << (guestInPicaDelta - picaBoostDelta) * 1000.0 / hostFrames
             << " pica_submit_boost_ms="
             << picaBoostDelta * 1000.0 / hostFrames
             << " pica_submit_wait_ms="
             << picaWaitDelta * 1000.0 / hostFrames
             << " pica_submit_deliver_ms="
             << picaDeliverDelta * 1000.0 / hostFrames
             << " perf_line_ms=" << perfLineGameMs;
        // The save's time on the card in this window, only in windows with a
        // save (B35): sums and the longest single write or commit, in ms.
        {
          const auto saveIo = Sm3dlNativeGame::TakeCtrSaveIoTotals();
          if (saveIo.Writes != 0U || saveIo.Commits != 0U) {
            perf << " save_write_ms=" << static_cast<double>(saveIo.WriteNanoseconds) / 1.0e6
                 << " save_write_max_ms=" << static_cast<double>(saveIo.WriteMaxNanoseconds) / 1.0e6
                 << " save_writes=" << saveIo.Writes
                 << " save_commit_ms=" << static_cast<double>(saveIo.CommitNanoseconds) / 1.0e6
                 << " save_commit_max_ms=" << static_cast<double>(saveIo.CommitMaxNanoseconds) / 1.0e6
                 << " save_commits=" << saveIo.Commits;
          }
        }
        if (perfWriter.has_value()) {
          const uint64_t writer = perfWriter->WriteNanoseconds();
          perf << " perf_writer_ms="
               << static_cast<double>(writer - previousWriterNanoseconds) / 1.0e6
               << " perf_dropped=" << perfWriter->Dropped();
          previousWriterNanoseconds = writer;
        }
        previousCapture = capture;
        previousGuestInPica = phaseTiming.GuestInsidePicaSubmitSeconds;
        previousPicaSubmit = picaSubmitSeconds;
        previousPicaBoost = phaseTiming.PicaSubmitBoostSeconds;
        previousPicaWait = phaseTiming.PicaSubmitWaitSeconds;
        previousPicaDeliver = phaseTiming.PicaSubmitDeliverSeconds;
      }
      // Totals of a Mesa built with the Horizon shader cache (absent from
      // the stock devkitPro library, hence weak).
      if (mesa_switch_get_stats != nullptr) {
        static constexpr std::array<const char*, 25> kMesaNames{
            "glsl_compiles", "glsl_compile_ms", "glsl_compiles_skipped", "links", "link_ms",
            "link_glsl_ms", "link_st_ms", "links_from_cache", "nvc0_translates", "nvc0_translate_ms",
            "nvc0_cache_hits", "binary_loads", "binary_load_fails", "binary_load_ms", "binary_saves",
            "binary_save_ms", "cache_gets", "cache_get_hits", "cache_get_ms", "cache_corrupt",
            "cache_puts", "cache_put_bytes", "cache_put_ms", "cache_puts_dropped", "cache_has_key_hits"};
        std::array<uint64_t, 32> mesa{};
        const unsigned count = std::min<unsigned>(
            mesa_switch_get_stats(mesa.data(), static_cast<unsigned>(mesa.size())), kMesaNames.size());
        perf << " mesa:";
        for (unsigned index = 0; index < count; ++index) {
          const bool nanoseconds = std::string_view(kMesaNames[index]).ends_with("_ms");
          perf << ' ' << kMesaNames[index] << '='
               << (nanoseconds ? mesa[index] / 1000000U : mesa[index]);
        }
        if (mesa_switch_shader_cache_status != nullptr) {
          perf << " cache_status=\"" << mesa_switch_shader_cache_status() << '"';
        }
      }
      perf << '\n';
      // config/gpu_timing: GPU/CPU per render-thread stage and GL call
      // counts over the same window (empty when off).
      if (Fast::GlPerf::Enabled()) {
        perf << Fast::GlPerf::TakeReport(runFrameCount) << '\n';
      }
      // deko3d: GPU time per frame over the same window (empty with GL).
      if (const std::string dkperf = Fast::Deko3dPerfReport(runFrameCount); !dkperf.empty()) {
        perf << dkperf << '\n';
      }
      // Comparison cycle (fast/backends/pica_ab_cycle.h): which variant
      // this window ran with, then the next window's variant. A variant
      // lasts three windows; the first one after a change holds the change
      // itself (new shader stages, new targets) and is marked window=0.
      if (const auto& ab = Fast::PicaAbCycle::GetConfig(); ab.Enabled) {
        static constexpr uint64_t kWindowsPerVariant = 3U;
        static uint64_t abWindows = 0U;
        static const auto abStart = std::chrono::steady_clock::now();
        auto& abState = Fast::PicaAbCycle::gState;
        const uint32_t activeIndex = abState.Index.load(std::memory_order_relaxed);
        perf << "abcycle host_frames=" << runFrameCount << " variant=" << activeIndex
             << " name=" << Fast::PicaAbCycle::NameOfIndex(ab, activeIndex)
             << " window=" << (abWindows % kWindowsPerVariant) << '\n';
        if (frameCount != windowGuestFrames) ++abWindows;
        const bool running =
            std::chrono::duration<double>(now - abStart).count() < ab.Minutes * 60.0;
        uint32_t nextIndex =
            running ? Fast::PicaAbCycle::IndexOfStep(abWindows / kWindowsPerVariant, ab.Variants.size()) : 0U;
        // A switch the settings menu changed is the menu's: its variant
        // runs as base.
        if (nextIndex != 0U &&
            (ab.Variants[nextIndex - 1U].Bits & abState.MenuTouched.load(std::memory_order_relaxed)) != 0U) {
          nextIndex = 0U;
        }
        if (nextIndex != activeIndex) {
          abState.Bits.store(nextIndex != 0U ? ab.Variants[nextIndex - 1U].Bits : 0U,
                             std::memory_order_relaxed);
          abState.Index.store(nextIndex, std::memory_order_relaxed);
          Sm3dlNativeGame::ApplySwitchPicaPlanAbToggle(
              Fast::PicaAbCycle::Toggled(Fast::PicaAbCycle::kPlanCore0));
          std::fprintf(stderr, "SM3DL_AB_CYCLE host_frames=%llu variant=%u name=%s\n",
                       static_cast<unsigned long long>(runFrameCount), nextIndex,
                       Fast::PicaAbCycle::NameOfIndex(ab, nextIndex));
        }
        abState.Running.store(running, std::memory_order_relaxed);
      }
      if (perfWriter.has_value()) {
        (void)perfWriter->Push(perf.str());
      } else {
        // The SD write (open, write, close) as before, on this thread.
        Sm3dlNativeGame::HangWatch::Mark(Sm3dlNativeGame::HangWatch::Stage::PerfFileClose);
        std::ofstream file(
            StarboardCtr::GetTitleHooks().Identity.SwitchLogPath("perf.txt"),
            std::ios::app);
        file << perf.str();
      }
      perfLineGameMs = SecondsSince(perfLineStart) * 1000.0;
      windowStart = now;
      windowValues = values;
      windowHostFrames = runFrameCount;
      windowGuestFrames = frameCount;
      Sm3dlNativeGame::HangWatch::Mark(Sm3dlNativeGame::HangWatch::Stage::FrameEnd);
    }
  }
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
#if defined(__SWITCH__)
      Sm3dlNativeGame::EndSwitchBootFastLoad();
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
      &reserveItemShortcutState);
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
    static bool titleSeen = false;
    if (singleScreenComposerStorage->Scene() == Sm3dlNativeGame::CtrSingleScreenScene::Title) {
      titleSeen = true;
    }
    const bool wanted = singleScreenComposerStorage->TitleParallaxActive() ||
                        (singleScreenComposerStorage->TitleParallaxEnabled() && !titleSeen);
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
          !guestRefreshInterrupted);
    } else {
      ThreeDsRecomp::Input::InputFrame idleInput{};
      (void)dockedTouchNav.Update(
          scene, placedElements,
          singleScreenComposerStorage->WidescreenFactor(), idleInput,
          0.0F, true);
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
    gStepInputTransform.Valid =
        !inputTimeline.Enabled() &&
        !Sm3dlNativeGame::SettingsMenuRuntime::HoldsInput();
    gStepInputTransform.MirrorZlZr = mirrorZlZr;
    gStepInputTransform.CrouchJumpBufferActive = crouchJumpCourseAllowed;
    gStepInputTransform.LockedBitsMask = lockedBits;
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
  const auto clockStart = FastClockNow();
  const auto clockResolution = AdvanceGuestClockTo(
      process, hostServices, processResult, nextVblankTick,
      launch.WholeAotBlockBudget);
  const double clockSeconds = FastSecondsSince(clockStart);
  phaseTiming.GuestClockSeconds += clockSeconds;
  phaseTiming.GuestSeconds += clockSeconds;
  if (clockResolution.OvershootTicks != 0U) {
    ++lateVblankDeadlineCount;
    maximumVblankDeadlineOvershootTicks =
        std::max(maximumVblankDeadlineOvershootTicks,
                 clockResolution.OvershootTicks);
  }
  auto &edgeRuntime = Sm3dlNativeGame::SharedHidEdgeCaptureRuntime();
  const bool liveInputActive =
      gStepInputTransform.Valid && !inputTimeline.Enabled() &&
      !Sm3dlNativeGame::SettingsMenuRuntime::HoldsInput() &&
      (gui == nullptr ||
       (!gui->GetMenuOrMenubarVisible() && !gui->GetAnyGuiWindowVisible()));
  if (liveInputActive && clockSeconds > 0.0004) {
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
        gCurrentStepPollTime = std::chrono::steady_clock::now();
      }
    }
  }
  uint32_t subStepRepressMask = 0U;
  if (liveInputActive) {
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
    const uint32_t rawRepress =
        edgeRuntime.Latch.PendingRePressMask(
            edgeRuntime.LastRawPhysicalButtons,
            edgeRuntime.LastEligibleMask) &
        mutableMask & repressEligibleMask;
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
  std::span<const uint32_t> subFrameSpan{};
  if (liveInputActive && edgeRuntime.SubFrameCount > 0U) {
    const size_t count =
        std::min(edgeRuntime.SubFrameCount, sanitizedSubFrame.size());
    for (size_t i = 0U; i < count; ++i) {
      uint32_t sub = edgeRuntime.SubFrameButtons[i];
      if (gStepInputTransform.MirrorZlZr) {
        sub = ApplyZlZrMirrorMask(sub);
      }
      sub = (sub & ~gStepInputTransform.LockedBitsMask) |
            (inputFrame.Hid.Buttons & gStepInputTransform.LockedBitsMask);
      if (subStepRepressClearMask != 0U) {
        sub &= ~subStepRepressClearMask;
      }
      sanitizedSubFrame[i] = sub;
    }
    subFrameSpan = std::span<const uint32_t>(sanitizedSubFrame.data(), count);
  } else if (subStepRepressClearMask != 0U) {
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
  edgeRuntime.LastSubStepRePressMask =
      (hidUpdate.SamplesWritten >= 2U) ? subStepRepressMask : 0U;
  if (hidUpdate.EventsSignaled &&
      processResult.Kind !=
          Sm3dlNativeGame::NativeA32ProcessRunKind::Terminated) {
    phaseStart = FastClockNow();
    processResult =
        RunUntilGuestWait(process, launch.WholeAotBlockBudget);
    phaseTiming.GuestSeconds += FastSecondsSince(phaseStart);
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
    pcmContinuityDiagnostics.ObserveFrame(
        dspStats.FramesMixed, std::span<const int16_t>(audioSamples)
                            .subspan(frameSampleOffset));
    ++dspStats.FramesMixed;
    dspStats.FramesSuppressed += launch.DisableAudio ? 1U : 0U;
    if (!hostServices.SignalDspAudioFrame()) {
      break;
    }
    phaseStart = FastClockNow();
    processResult =
        RunUntilGuestWait(process, launch.WholeAotBlockBudget);
    phaseTiming.GuestSeconds += FastSecondsSince(phaseStart);
    RequireRunnableGuest(processResult);
  }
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
      if (volumePct < 100) {
        if (outputSamples != &hostAudioResampled) {
          hostAudioResampled.assign(outputSamples->begin(), outputSamples->end());
          outputSamples = &hostAudioResampled;
        }
        Sm3dlNativeGame::ScaleHostAudioSamples(
            hostAudioResampled.data(), hostAudioResampled.size(), volumePct);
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

// Runs the guest until it waits and drains the PICA work it submitted during the refresh.
void NativeA32WindowSession::RunGuestRefresh(
    FastClockStamp hostFrameGuestStart,
    bool loadBoostCatchingUp) {
  auto &hostServices = *hostServicesStorage;
  auto &process = *processStorage;
  const auto &picaMemoryView = *picaMemoryViewStorage;
  auto &submissionQueue = *submissionQueueStorage;
  auto &picaSemanticTrace = *picaSemanticTraceStorage;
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
  const uint32_t foregroundResumeBackgroundQuantum =
      native60Hz
          ? Sm3dlNativeGame::NativeLoadBoost::kNative60HzForegroundResumeBackgroundQuantum
          : Sm3dlNativeGame::NativeLoadBoost::kDefaultBackgroundBlockQuantum;
  {
    Sm3dlNativeGame::ScopedNativeBackgroundBlockQuantum quantumScope(
        foregroundResumeBackgroundQuantum);
    processResult = RunUntilGuestWait(
        process, launch.WholeAotBlockBudget,
        pauseRefreshAt.has_value() ? nullptr : gxAttention,
        pauseRefreshAt.has_value() ? &*pauseRefreshAt : nullptr);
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
  size_t drainPassesThisRefresh = 0;
  bool refreshHadNativeDraws = false;
  size_t refreshTraceDraws = 0, refreshTraceTransfers = 0, refreshTraceFills = 0;
  // Load boost: while a low-priority guest thread (a loader) is still ready
  // and the refresh has time left, it gets more slices. The drain loop goes
  // on after each batch, so anything a woken foreground thread submits is
  // handled as in any other pass.
  bool refreshBoosted = false;
  unsigned boostSlices = 0;
  const auto boostLowPriorityThreads = [&]() -> bool {
    constexpr unsigned kSlicesPerBatch = 8U;
    bool ran = false;
    for (unsigned slice = 0; slice < kSlicesPerBatch; ++slice) {
      const bool lowPriorityReady =
          processResult.Kind ==
              Sm3dlNativeGame::NativeA32ProcessRunKind::Yielded &&
          process.OnlyBackgroundThreadsReady();
      if (!loadBoost.Allows(lowPriorityReady,
                            FastSecondsSince(hostFrameGuestStart),
                            loadBoostCatchingUp, refreshHadNativeDraws)) {
        break;
      }
      const uint32_t boostBlockBudget = loadBoost.SliceBlockBudget(
          launch.WholeAotBlockBudget, refreshHadNativeDraws, native60Hz);
      const uint32_t boostQuantum =
          refreshHadNativeDraws
              ? (native60Hz
                     ? Sm3dlNativeGame::NativeLoadBoost::kNative60HzActiveDrawBlockBudget
                     : Sm3dlNativeGame::NativeLoadBoost::kDefaultBackgroundBlockQuantum)
              : Sm3dlNativeGame::NativeLoadBoost::kZeroDrawLoadBackgroundBlockQuantum;
      const auto sliceStart = FastClockNow();
      {
        Sm3dlNativeGame::ScopedNativeBackgroundBlockQuantum quantumScope(
            boostQuantum);
        processResult =
            RunUntilGuestWait(process, boostBlockBudget, gxAttention);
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
    {
      Sm3dlNativeGame::ScopedNativeBackgroundBlockQuantum quantumScope(
          foregroundResumeBackgroundQuantum);
      processResult =
          RunUntilGuestWait(process, launch.WholeAotBlockBudget, gxAttention);
    }
    const double resumedGuestSeconds = FastSecondsSince(resumeStart);
    phaseTiming.GuestSeconds += resumedGuestSeconds;
    phaseTiming.GuestInsidePicaSubmitSeconds += resumedGuestSeconds;
    RequireRunnableGuest(processResult);
  };
  while (drainPassesThisRefresh < kMaximumPicaDrainPassesPerRefresh) {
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
    auto &draws = drainedDraws;
    auto &completions = drainedCompletions;
    auto &displayTransfers = drainedDisplayTransfers;
    auto &memoryFills = drainedMemoryFills;
    submissionQueue.TakePendingAll(draws, completions, displayTransfers,
                                   memoryFills);
    static const void *hudTagSourcePtr = nullptr;
    static uint64_t hudTagSourceEpoch = 0U;
    static uint64_t hudTagConsumedOrdinal = 0U;
    static std::deque<Sm3dlNativeGame::CtrHudViewportTag> pendingHudTags;
    const void *activeHudTagSource = nullptr;
    uint64_t activeHudTagEpoch = 0U;
    if (singleScreenComposerStorage.has_value()) {
      activeHudTagSource = &*singleScreenComposerStorage;
      activeHudTagEpoch = singleScreenComposerStorage->HudTagEpoch();
    } else if (widescreenFilterStorage.has_value()) {
      activeHudTagSource = &*widescreenFilterStorage;
      activeHudTagEpoch = widescreenFilterStorage->HudTagEpoch();
    }
    if (hudTagSourcePtr != activeHudTagSource || hudTagSourceEpoch != activeHudTagEpoch) {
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
    phaseTiming.PicaSubmitDeliverSeconds += FastSecondsSince(deliverStart);
    if (draws.empty() && completions.empty() &&
        displayTransfers.empty() && memoryFills.empty()) {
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
    ++drainPassesThisRefresh;
    ++picaStats.PicaDrainPassCount;
    refreshHadNativeDraws = refreshHadNativeDraws || !draws.empty();
    refreshTraceDraws += draws.size();
    refreshTraceTransfers += displayTransfers.size();
    refreshTraceFills += memoryFills.size();
#if defined(__SWITCH__)
    // Restore normal GPU clocks before submitting the first draw after a pure
    // zero-draw loading screen so the returning scene never renders at 76.8 MHz.
    if (loadCpuBoostApplied && refreshTraceDraws > 0U) {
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
    const auto submitMemoryFill =
        [&](const Sm3dlNativeGame::Sm3dlPicaMemoryFillSubmission &fill) {
          picaSemanticTrace.RecordMemoryFill(
              presentationFrameCount, frameCount, fill);
          picaPresentationScheduler.Capture(fill);
          if (fill.CompletionId != 0U) {
            if (!fill.Interrupt.has_value() ||
                !hostServices.SignalPicaInterrupt(process.Memory(),
                                                  *fill.Interrupt)) {
              throw std::runtime_error(
                  "native PICA memory fill completion "
                  "could not enter the GSP relay queue");
            }
            if (*fill.Interrupt ==
                Sm3dlNativeGame::Sm3dlPicaInterruptId::P3d) {
              ++picaStats.CompletedP3dCount;
            } else if (*fill.Interrupt ==
                       Sm3dlNativeGame::Sm3dlPicaInterruptId::Ppf) {
              ++picaStats.CompletedPpfCount;
            }
            ++picaStats.RecordedCompletionCount;
            signaledPicaCompletion = true;
          }
        };
    const auto submitDisplayTransfer =
        [&](const Sm3dlNativeGame::Sm3dlPicaDisplayTransferSubmission
                &transfer) {
          const auto topFramebuffer = hostServices.TopFramebuffer();
          const bool selectedForTop =
              topFramebuffer.has_value() &&
              (Sm3dlNativeGame::Sm3dlPicaDisplayTransferCovers(
                   transfer.Transfer, topFramebuffer->AddressLeft) ||
               Sm3dlNativeGame::Sm3dlPicaDisplayTransferCovers(
                   transfer.Transfer, topFramebuffer->AddressRight));
          picaSemanticTrace.RecordDisplayTransfer(
              presentationFrameCount, frameCount, transfer,
              selectedForTop, suppressTopScreenFrontendBackdrop);
          if (launch.ExtendedDiagnostics) {
            if (displayTransferEvents.size() == 64U) {
              displayTransferEvents.erase(displayTransferEvents.begin());
            }
            displayTransferEvents.push_back({
                {"input_address", transfer.Transfer.InputAddress},
                {"output_address", transfer.Transfer.OutputAddress},
                {"input_physical_address", transfer.InputPhysicalAddress},
                {"output_physical_address",
                 transfer.OutputPhysicalAddress},
                {"input_size", transfer.Transfer.InputSize},
                {"output_size", transfer.Transfer.OutputSize},
                {"flags", transfer.Transfer.Flags},
                {"texture_copy_bytes", transfer.Transfer.TextureCopyBytes},
                {"after_draw_submission_id",
                 transfer.AfterDrawSubmissionId},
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
              const uint32_t copySize =
                  transfer.Transfer.TextureCopyBytes & ~15U;
              const uint32_t copyGap =
                  (transfer.Transfer.OutputSize >> 16U) * 16U;
              const uint32_t copyWidth =
                  copyGap == 0U
                      ? copySize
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
                const auto watchGuest = picaMemoryView.Translate(
                    transfer.OutputPhysicalAddress, copySpan);
                if (watchGuest.has_value()) {
                  const std::pair<uint32_t, uint32_t> watched{
                      *watchGuest,
                      *watchGuest + static_cast<uint32_t>(copySpan)};
                  if (std::find(rawCopyWatchRanges.begin(),
                                rawCopyWatchRanges.end(),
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
          picaPresentationScheduler.Capture(transfer);
          if (transfer.SignalInterrupt && transfer.Transfer.TextureCopyBytes == 0U) {
            if (!hostServices.SignalPicaInterrupt(
                    process.Memory(),
                    Sm3dlNativeGame::Sm3dlPicaInterruptId::Ppf)) {
              throw std::runtime_error(
                  "native PICA display transfer completion could not "
                  "enter the GSP relay queue");
            }
            ++picaStats.CompletedPpfCount;
            ++picaStats.RecordedCompletionCount;
            signaledPicaCompletion = true;
          }
          displayTransfersByOutput[transfer.Transfer.OutputAddress] =
              transfer;
          ++picaStats.DisplayTransferCount;
        };
    const auto signalDrawCompletion =
        [&](const Sm3dlNativeGame::Sm3dlPicaCompletionSubmission &completion) {
          if (!hostServices.SignalPicaInterrupt(process.Memory(),
                                                completion.Interrupt)) {
            throw std::runtime_error(
                "native PICA draw completion could not "
                "enter the GSP relay queue");
          }
          if (completion.Interrupt ==
              Sm3dlNativeGame::Sm3dlPicaInterruptId::P3d) {
            ++picaStats.CompletedP3dCount;
          } else if (completion.Interrupt ==
                     Sm3dlNativeGame::Sm3dlPicaInterruptId::Ppf) {
            ++picaStats.CompletedPpfCount;
          }
          ++picaStats.RecordedCompletionCount;
          signaledPicaCompletion = true;
        };
    // A command list that submitted no draw of its own (a pass the
    // single-screen composer dropped, or a list of state only) completes
    // after a draw of an earlier batch: nothing in this batch carries its
    // id, so it is delivered before this batch's draws, like the display
    // transfers below.
    while (completionIndex < completions.size() &&
           completions[completionIndex].AfterDrawSubmissionId <=
               lastSubmittedDrawId) {
      signalDrawCompletion(completions[completionIndex++]);
    }
    while (displayTransferIndex < displayTransfers.size() &&
           displayTransfers[displayTransferIndex].AfterDrawSubmissionId <=
               lastSubmittedDrawId) {
      submitDisplayTransfer(displayTransfers[displayTransferIndex++]);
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
              tag.ExpectedViewport.HalfHeight == draw.State.Viewport.HalfHeight) {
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
          submitMemoryFill(memoryFills[memoryFillIndex++]);
        } while (memoryFillIndex < memoryFills.size() &&
                 memoryFills[memoryFillIndex].BeforeDrawSubmissionId <=
                     draw.Id);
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
          picaPlanBuilder.FillDeferredPlan(
              deferredPlans, drawIndex, capturedPlan);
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
        throw std::runtime_error("native PICA Vulkan plan failed: " +
                                 error);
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
        for (size_t slot = 0; slot < draw.State.Textures.size();
             ++slot) {
          const auto &texture = draw.State.Textures[slot];
          if (!texture.Enabled) {
            continue;
          }
          const auto planTexture = std::find_if(
              plan.Textures.begin(), plan.Textures.end(),
              [slot](const auto &candidate) {
                return candidate.Slot == slot;
              });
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
               std::count_if(nativeBytes.begin(), nativeBytes.end(),
                             [](const uint8_t byte) {
                               return byte != 0U;
                             })},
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
                   Sm3dlNativeGame::Sm3dlPicaVertexInputRate::
                       PerInstance},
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
          if (!draw.State.VertexInput.Attributes[attributeIndex]
                   .Default) {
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
            {"command_list_offset_words",
             draw.Packet.CommandListOffsetWords},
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
            {"indices_are_16_bit",
             draw.State.VertexInput.IndicesAre16Bit},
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
            {"shader_output_total",
             drawRegisters[0x04FU] & 7U},
            {"geometry_shader_enabled",
             draw.State.ShaderInterface.GeometryShaderEnabled},
            {"geometry_shader_mode",
             drawRegisters[0x229U] & 3U},
            {"shader_output_maps",
             {drawRegisters[0x050U],
              drawRegisters[0x051U],
              drawRegisters[0x052U],
              drawRegisters[0x053U],
              drawRegisters[0x054U],
              drawRegisters[0x055U],
              drawRegisters[0x056U]}},
            {"framebuffer",
             {{"color_address",
               draw.State.Framebuffer.ColorPhysicalAddress},
              {"depth_address",
               draw.State.Framebuffer.DepthPhysicalAddress},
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
              {"color_write_mask",
               plan.State.OutputMerger.ColorWriteMask},
              {"logic_operation",
               static_cast<uint32_t>(
                   plan.State.OutputMerger.LogicOperation)},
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
              {"depth_test_enabled",
               plan.State.OutputMerger.Depth.TestEnabled},
              {"depth_write_enabled",
               plan.State.OutputMerger.Depth.WriteEnabled},
              {"depth_compare",
               static_cast<uint32_t>(
                   plan.State.OutputMerger.Depth.Compare)}}},
            {"textures", std::move(textures)},
            {"vertex_bindings", std::move(vertexBindings)},
            {"default_attributes", std::move(defaultAttributes)},
            {"tev_stages", std::move(tevStages)},
            {"combiner_buffer_color", drawRegisters[0x0FDU]},
        });
        phaseTiming.PicaDiagnosticsSeconds +=
            FastSecondsSince(drawPhaseStart);
      }
      if (!suppressNativeFrontendBackdropDraw) {
        picaPresentationScheduler.Capture(std::move(plan));
      }
      }
      if (completionIndex < completions.size() &&
          completions[completionIndex].AfterDrawSubmissionId == draw.Id) {
        pauseBatchPlanTimer();
        do {
          signalDrawCompletion(completions[completionIndex++]);
        } while (completionIndex < completions.size() &&
                 completions[completionIndex].AfterDrawSubmissionId ==
                     draw.Id);
      }
      lastSubmittedDrawId = draw.Id;
      if (displayTransferIndex < displayTransfers.size() &&
          displayTransfers[displayTransferIndex].AfterDrawSubmissionId ==
              draw.Id) {
        pauseBatchPlanTimer();
        do {
          submitDisplayTransfer(displayTransfers[displayTransferIndex++]);
        } while (displayTransferIndex < displayTransfers.size() &&
                 displayTransfers[displayTransferIndex].AfterDrawSubmissionId ==
                     draw.Id);
      }
      ++picaStats.DrawCount;
    }
    if (batchPlanTimed) {
      pauseBatchPlanTimer();
    }
    // From here on the submissions belong to the plan builder.
    picaPlanBuilder.Publish(std::move(deferredPlans));
    if (completionIndex != completions.size()) {
      throw std::runtime_error(
          "native PICA completion did not match a submitted draw");
    }
    while (memoryFillIndex < memoryFills.size()) {
      submitMemoryFill(memoryFills[memoryFillIndex++]);
    }
    if (displayTransferIndex != displayTransfers.size()) {
      throw std::runtime_error("native PICA display transfer did not "
                               "match a submitted draw");
    }
    {
      const auto flushStart = FastClockNow();
      signaledPicaCompletion =
          FlushNativeDependencies() || signaledPicaCompletion;
      phaseTiming.PicaSubmitDeliverSeconds += FastSecondsSince(flushStart);
    }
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
    {
      Sm3dlNativeGame::ScopedNativeBackgroundBlockQuantum quantumScope(
          foregroundResumeBackgroundQuantum);
      processResult =
          RunUntilGuestWait(process, launch.WholeAotBlockBudget);
    }
    const double resumedGuestSeconds = FastSecondsSince(phaseStart);
    phaseTiming.GuestSeconds += resumedGuestSeconds;
    phaseTiming.GuestInsidePicaSubmitSeconds += resumedGuestSeconds;
    RequireRunnableGuest(processResult);
  }
  if (drainPassesThisRefresh == kMaximumPicaDrainPassesPerRefresh &&
      (!submissionQueue.PendingDraws().empty() ||
       !submissionQueue.PendingCompletions().empty() ||
       !submissionQueue.PendingDisplayTransfers().empty() ||
       !submissionQueue.PendingMemoryFills().empty())) {
    throw std::runtime_error("native PICA completion chain exceeded "
                             "the per-refresh drain limit");
  }
  picaStats.MaximumPicaDrainPassesPerRefresh = std::max<uint64_t>(
      picaStats.MaximumPicaDrainPassesPerRefresh, drainPassesThisRefresh);
  picaStats.RefreshesWithNativeDraws += refreshHadNativeDraws ? 1U : 0U;
  const double refreshTotalSeconds =
      interruptedRefreshSeconds + FastSecondsSince(guestRefreshStart);
  halfStepPresents.ObserveRefresh(refreshTotalSeconds);
  const bool lowPriorityStillReady =
      processResult.Kind == Sm3dlNativeGame::NativeA32ProcessRunKind::Yielded &&
      process.OnlyBackgroundThreadsReady();
  loadBoost.FinishRefresh(refreshBoosted, lowPriorityStillReady);
#if defined(__SWITCH__)
  // config/cpu_boost_load: official FastLoad lowers the Switch GPU clock to
  // 76.8 MHz (10x slower when docked), so only activate it during genuinely
  // dark zero-draw loading refreshes, never during frames with active draws.
  if (const bool wanted = loadCpuBoost.ObserveRefresh(
          refreshTraceDraws > 0U, refreshBoosted, lowPriorityStillReady,
          refreshTotalSeconds,
          loadBoost.Enabled() ? loadBoost.BudgetSeconds() : 0.0);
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
                   refreshTraceDraws, refreshTraceTransfers, refreshTraceFills,
                   drainPassesThisRefresh, boostSlices, resumingRefresh ? 1 : 0,
                   static_cast<long long>(
                       std::chrono::duration_cast<std::chrono::milliseconds>(
                           std::chrono::steady_clock::now() - traceStart)
                           .count()));
    }
    ++tracedRefresh;
  }
  phaseTiming.PicaSubmitSeconds += FastSecondsSince(picaSubmitStart);
}

// Presents the host frame: selects the top-screen transfer and replays the visual frame or its samples.
// Render thread. The transition between the two newest game frames is
// prepared and continuous: an in-between picture can be sampled from it.
bool NativeA32WindowSession::InBetweenVisualSampleReady() const {
  return visualInterpolationEnabled && latestVisualTransitionContinuous &&
         previousVisualFrame != nullptr && latestVisualFrame != nullptr &&
         prePreparedStep.Frame == nullptr &&
         preparedVisualTransition.Ready();
}

// Render thread. The in-between picture of that transition, or (when the
// pacing drops it) the last presented picture again. False: nothing was
// presented.
bool NativeA32WindowSession::PresentInBetweenVisualSample(
    double presentationElapsedSeconds, float visualInterpolationAlpha,
    uint64_t &reducedRefusedThisFrame) {
  auto &api = *apiPointer;
  bool presentedVisualSample = false;
  const float sampleAlpha =
      visualSampleCadence.Resolve(
          false, visualInterpolationAlpha);
  auto &sample = preparedVisualTransition.SampleViewsWholeFrame(sampleAlpha)
                     ? visualFrameStepViewScratch
                     : visualFrameSampleScratch;
  // Paced: the in-between frame at full or reduced resolution, or
  // dropped (the step image again) when the pair would not fit.
  // config/fps60_mode: at the locked 30 every in-between frame is
  // dropped (the step image again); otherwise the per-frame
  // governor (which drops single frames only in legacy).
  auto level =
      cadenceGovernor.DropsInBetween()
          ? Sm3dlNativeGame::InterpolatedSampleLevel::Dropped
          : interpolationPacing.Decide();
  if (level == Sm3dlNativeGame::InterpolatedSampleLevel::Dropped) {
    if (lastPresentedVisual.has_value() &&
        picaPresentationScheduler.HasSnapshot(
            lastPresentedVisual->first,
            lastPresentedVisual->second)) {
      const auto started = FastClockNow();
      auto repeatTop = lastPresentedVisual->first;
      ApplyPresentRect(repeatTop, gRenderThreadTopPresentRect);
      if (!picaPresentationScheduler.PresentExisting(
              api, repeatTop,
              lastPresentedVisual->second, &renderError)) {
        throw std::runtime_error(
            "native top-screen dropped in-between frame failed: " +
            renderError);
      }
      rendererTiming->VisualReplaySeconds += FastSecondsSince(started);
      renderFrameKind = static_cast<uint8_t>(
          Sm3dlNativeGame::RenderFrameKind::Dropped);
      presentedVisualSample = true;
    } else {
      level = Sm3dlNativeGame::InterpolatedSampleLevel::Full;
    }
  }
  if (!presentedVisualSample &&
      preparedVisualTransition.Sample(
          *previousVisualFrame, *latestVisualFrame, sampleAlpha,
          sample, &visualInterpolationTiming)) {
    uint64_t sampleNamespace = kVisualInterpolationRenderTargetNamespace;
    if (level == Sm3dlNativeGame::InterpolatedSampleLevel::Reduced) {
      if (Sm3dlNativeGame::SampleSuitsReducedReplay(
              sample, reducedReplayScratch)) {
        sampleNamespace = kReducedVisualRenderTargetNamespace;
      } else {
        level = Sm3dlNativeGame::InterpolatedSampleLevel::Full;
        ++reducedRefusedThisFrame;
      }
    }
    const auto temporalSample =
        Fast::Sm3dl::BuildNativeFrameTemporalSample(
            frameCompositionPolicy,
            Fast::Sm3dl::NativeFrameTemporalSampleKind::
                Transition,
            previousVisualFrame->Sequence,
            latestVisualFrame->Sequence,
            visualContinuityEpoch, sampleAlpha,
            static_cast<float>(presentationElapsedSeconds));
    ApplyPresentRect(sample.TopTransfer, gRenderThreadTopPresentRect);
    ExecuteVisualSample(
        sample,
        Sm3dlNativeGame::
            Sm3dlPicaPresentationExecutionKind::RepeatedFrame,
        true, temporalSample, sampleNamespace);
    renderFrameKind = static_cast<uint8_t>(
        Sm3dlNativeGame::RenderFrameKindOf(level));
    ++visualStats.SamplesPresented;
    visualStats.SampleDrawCount += sample.Draws.size();
    visualStats.InterpolatedDrawCount += sample.InterpolatedDraws;
    visualStats.InterpolatedPerInstanceVertexDrawCount +=
        sample.InterpolatedPerInstanceVertexDraws;
    visualStats.InterpolatedPerVertexDrawCount +=
        sample.InterpolatedPerVertexDraws;
    presentedVisualSample = true;
  }
  return presentedVisualSample;
}

// Render thread, inside the frame-ending command of a pass that ran a whole
// game step (config/fps60_pair): the step picture has been swapped, and the
// in-between picture of the transition that step prepared follows one
// display period later, while the game thread already runs the next step.
// The game thread reserved presentationSerial for it.
void NativeA32WindowSession::PresentPairedInBetweenPicture(
    uint32_t width, uint32_t height, uint64_t presentationSerial,
    double presentationElapsedSeconds, uint64_t spikeGuestFrame) {
  auto &api = *apiPointer;
  auto &window = *windowPointer;
  auto &realtimePacer = *realtimePacerStorage;
  api.UpdateFramebufferParameters(0, width, height, 1, false, true, true,
                                  true);
  if (titleRenderBackend != nullptr) {
    titleRenderBackend->SetPresentationSettingsHeld(true);
  }
  api.StartFrame();
  if (!api.HasActiveFrame()) {
    rendererFrameWasInactive.store(true);
    window.EndFrame();
    realtimePacer.ResetDeadline();
    ResetRenderHeadroomTiming();
    return;
  }
  picaPresentationScheduler.BeginPresentation(presentationSerial);
  api.StartDrawToFramebuffer(0, 1.0F);
  api.SetClearColor(0.0F, 0.0F, 0.0F, 1.0F);
  api.ClearFramebuffer(true, true);
  api.SetViewport(0, 0, static_cast<int>(width), static_cast<int>(height));
  api.SetScissor(0, 0, static_cast<int>(width), static_cast<int>(height));
  {
    const auto started = FastClockNow();
    GpuFrameTimer().BeginFrame();
    ScopedTopPresentRect pairedTopRectScope(gLastStepTopPresentRect);
    uint64_t reducedRefused = 0U;
    bool presented = PresentInBetweenVisualSample(
        presentationElapsedSeconds, 0.5F, reducedRefused);
    if (!presented && lastPresentedVisual.has_value() &&
        picaPresentationScheduler.HasSnapshot(lastPresentedVisual->first,
                                              lastPresentedVisual->second)) {
      // No sample: the step picture again rather than a black one.
      auto pairedTop = lastPresentedVisual->first;
      ApplyPresentRect(pairedTop, gRenderThreadTopPresentRect);
      if (!picaPresentationScheduler.PresentExisting(
              api, pairedTop, lastPresentedVisual->second,
              &renderError)) {
        throw std::runtime_error(
            "native top-screen paired scanout failed: " + renderError);
      }
      presented = true;
    }
    // The overlay of the step picture (a frame counter) again.
    Fast::ReplayDeferredGui();
    renderFrameCpuMs += FastSecondsSince(started) * 1000.0;
    if (reducedRefused != 0U) {
      std::lock_guard lock(interpolationPerfMutex);
      interpolationPerf.ReducedRefused += reducedRefused;
    }
  }
  MaybeWriteFramebufferScreenshot(
      hostArgs, api, width, height, static_cast<uint32_t>(presentationSerial),
      screenshotState,
      capturedTemporalSample ? &*capturedTemporalSample : nullptr);
  capturedTemporalSample.reset();
  const uint8_t presentedKind = renderFrameKind;
  FinishRenderFrameCost();
#if defined(__SWITCH__)
  if (Fast::Deko3dRendererSelected()) {
    const uint32_t swapImages = Fast::Deko3dSwapchainImageCount();
    realtimePacer.ConfigureVsyncLockDrain(vsyncClock.Source(), swapImages);
    const auto vsyncSnap = vsyncClock.Read();
    if (gSwapchainBacklogDrainTracker.Observe(
            vsyncSnap.Valid, vsyncClock.Source(), swapImages,
            Fast::Deko3dLastGpuAcquireWaitMs(), spikeGpuMs)) {
      realtimePacer.RequestSwapchainBacklogDrain();
    }
  } else {
    realtimePacer.ConfigureVsyncLockDrain(vsyncClock.Source(), 3U);
  }
#endif
  const uint64_t deadlineMissesBefore = realtimePacer.Stats().DeadlineMisses;
  const auto waitStart = FastClockNow();
  {
    Sm3dlNativeGame::HangWatch::StageScope hangPacer(
        Sm3dlNativeGame::HangWatch::Stage::RenderPacer);
    struct PairedBeforeWait {
      NativeA32WindowSession* Session;
      uint64_t Serial;
      bool PrePrepare;
    } ctx{this, presentationSerial, stepPrePrepareEnabled};
    realtimePacer.WaitForNextRefresh(
        1U, false,
        [](void* user, std::chrono::steady_clock::time_point deadline) {
          auto& c = *static_cast<PairedBeforeWait*>(user);
          c.Session->PublishPresentationDeadline(c.Serial, deadline);
          if (c.PrePrepare) {
            c.Session->TryPrePrepareNextStepDuringPacerWait(deadline);
          }
        },
        &ctx);
  }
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
  const double pairedSwapMs = FastSecondsSince(swapStart) * 1000.0;
  StarboardCtr::HdRumble::TickHostFrame(1.0F / 60.0F);
  (void)RenderWaitClock().Take();
#if defined(__SWITCH__)
  const bool pairedGpuOnTime =
      Fast::Deko3dRendererSelected()
          ? Fast::Deko3dLastTailFinishedBeforeSwap()
          : !deadlineMissed;
#else
  const bool pairedGpuOnTime = !deadlineMissed;
#endif
  const double pairedPeriodMs =
      realtimePacer.TargetRateHz() > 0U
          ? 1000.0 / static_cast<double>(realtimePacer.TargetRateHz())
          : 1000.0 / 60.0;
  const double pairedGpuWallSlackMs =
      Sm3dlNativeGame::ComputeRenderGpuWallSlackMs(
          pairedPeriodMs, 0.0, spikeRenderBusyMs, spikeGpuMs, pacerWaitMs,
          pairedSwapMs);
  retiredVisualFrame.reset();
  gPresentedTimestamps.PushNow();
  const uint64_t pairedLateStepsBefore = cadenceGovernor.Stats().LateSteps;
  ObservePresentCadence(presentedKind);
  const bool pairedStepLate =
      cadenceGovernor.Stats().LateSteps != pairedLateStepsBefore;
  const bool pairedPresentOrVsyncMissed = ObserveRenderHeadroomPresentMissed(
      vsyncClock.Read(), pacerVsyncConfigured,
      realtimePacer.Enabled() ? realtimePacer.TargetRateHz() : 60U,
      false);
  gLastPairedPictureHeadroom.Valid = true;
  gLastPairedPictureHeadroom.PacerWaitMs = pacerWaitMs;
  gLastPairedPictureHeadroom.GpuWallSlackMs = pairedGpuWallSlackMs;
  gLastPairedPictureHeadroom.GpuFinishedBeforeSwap = pairedGpuOnTime;
  gLastPairedPictureHeadroom.DeadlineMissed =
      deadlineMissed || pairedPresentOrVsyncMissed || pairedStepLate;
  ObserveFrameSpike(presentedKind, false, pacerWaitMs,
                    spikeGuestFrame, false);
  pairPresentedPictures.fetch_add(1U, std::memory_order_relaxed);
}

void NativeA32WindowSession::PresentVisualFrame(
    const double &presentationElapsedSeconds,
    const float &visualInterpolationAlpha) {
  auto &hostServices = *hostServicesStorage;
  auto &api = *apiPointer;
  auto &picaSemanticTrace = *picaSemanticTraceStorage;
  CpuProbe::Scope cpuVisual(CpuProbe::Phase::VisualPresentation);
  const auto visualPresentationStart = FastClockNow();
  constexpr auto presentationRenderTargetNamespace =
      kVisualInterpolationRenderTargetNamespace;
  const bool lcdForceBlack = hostServices.LcdForceBlack();
  const auto topFramebuffer = hostServices.TopFramebuffer();
  const Sm3dlNativeGame::Sm3dlPicaDisplayTransferSubmission
      *traceSelectedTopTransfer = nullptr;
  if (topFramebuffer.has_value()) {
    // The transfer whose output holds the framebuffer: it may start inside
    // the output (sm3dl_native_pica_framebuffer_transfer.h).
    auto traceSelected = Sm3dlNativeGame::FindSm3dlFramebufferTransfer(
        displayTransfersByOutput, topFramebuffer->AddressLeft);
    if (traceSelected == displayTransfersByOutput.end() &&
        topFramebuffer->AddressRight != topFramebuffer->AddressLeft) {
      traceSelected = Sm3dlNativeGame::FindSm3dlFramebufferTransfer(
          displayTransfersByOutput, topFramebuffer->AddressRight);
    }
    if (traceSelected != displayTransfersByOutput.end()) {
      traceSelectedTopTransfer = &traceSelected->second;
    }
  }
  picaSemanticTrace.RecordPresentationSelection(
      presentationFrameCount, frameCount, lcdForceBlack,
      topFramebuffer.has_value()
          ? std::optional<uint32_t>(topFramebuffer->AddressLeft)
          : std::nullopt,
      topFramebuffer.has_value()
          ? std::optional<uint32_t>(topFramebuffer->AddressRight)
          : std::nullopt,
      traceSelectedTopTransfer);
  if (!lcdForceBlack) {
    const auto ovPresent = ComputeDualScreenOverlayState(
        titleProfile, bottomScreenOverlayTabs, widescreenFilterStorage,
        Sm3dlNativeGame::SettingsMenuRuntime::BottomScreenStyle(),
        bottomScreenPictureInPictureVisible,
        bottomScreenAutoHiddenAfterBoot,
        Sm3dlNativeGame::SettingsMenuRuntime::HideHudOn());
    const auto &titleNativeOverlay = StarboardCtr::GetTitleHooks().NativeOverlay;
    const auto titleOverlayRegions =
        Sm3dlNativeGame::SettingsMenuRuntime::TitleOverlayScreenRegions();
    const StarboardCtr::TitleOverlayLowerPicture titleLowerPicture =
        titleNativeOverlay.Enabled() && titleNativeOverlay.LowerPicture != nullptr
            ? titleNativeOverlay.LowerPicture()
            : StarboardCtr::TitleOverlayLowerPicture::AsShown;
    const bool titleOverlayWantsLowerScreen =
        !titleOverlayRegions.empty() ||
        titleLowerPicture != StarboardCtr::TitleOverlayLowerPicture::AsShown ||
        (titleNativeOverlay.Enabled() &&
         (titleNativeOverlay.Visible == nullptr || titleNativeOverlay.Visible()));
    const bool lowerOverlayPrewarm =
        bottomScreenBootMenuReadyFrames > 0U ||
        (widescreenFilterStorage.has_value() && widescreenFilterStorage->LowerAutoModalPending());
    const bool bottomDisplayNeeded =
        ovPresent.ModalOpen || ovPresent.CornerVisible || titleOverlayWantsLowerScreen ||
        lowerOverlayPrewarm;
    const bool skipUnframedSwitchModalFrame =
        ovPresent.ModalOpen &&
        titleProfile.OverlayStyledModalChrome &&
        !guiFrameActiveThisFrame;
    const bool presentModalNow =
        ovPresent.ModalOpen && !skipUnframedSwitchModalFrame;
    // The title's overlay keeps the lower screen's last picture
    // (TitleOverlayLowerPicture::Held).
    const bool holdLowerPicture =
        titleLowerPicture == StarboardCtr::TitleOverlayLowerPicture::Held &&
        !ovPresent.ModalOpen && !ovPresent.CornerVisible;
    const float upperLogicalW =
        widescreenFilterStorage.has_value()
            ? 400.0F * widescreenFilterStorage->WidescreenFactor()
            : 400.0F;
    constexpr float upperLogicalH = 240.0F;
    ::Sm3dl::Renderer::UiSplitPresentation splitPresent{};
    NormalizedPresentRect topPresentRect{};
    NormalizedPresentRect bottomModalPresentRect{};
    if (presentModalNow) {
      const bool sidePanelDockedPresent =
          widescreenFilterStorage.has_value() && widescreenFilterStorage->UpperModalPanelActive();
      const auto activeLayoutPresent =
          Sm3dlNativeGame::ResolveActiveOverlayLayout(
              titleProfile, bottomScreenOverlayTabs, ovPresent.BootPhase,
              ovPresent.AutoModeRule, sidePanelDockedPresent);
      splitPresent = ::Sm3dl::Renderer::PlaceUiOverlayLayout(
          guestFrameBeginWidth, guestFrameBeginHeight,
          320.0F, 240.0F, upperLogicalW, upperLogicalH,
          activeLayoutPresent);
      if (splitPresent.SplitsUpper && splitPresent.UpperRect.Valid()) {
        topPresentRect = NormalizeUiRect(
            splitPresent.UpperRect, guestFrameBeginWidth, guestFrameBeginHeight);
      }
      if (splitPresent.LowerRect.Valid()) {
        bottomModalPresentRect = NormalizeUiRect(
            splitPresent.LowerRect, guestFrameBeginWidth, guestFrameBeginHeight);
      }
    }
    const auto bottomFramebuffer = hostServices.BottomFramebuffer();
    const auto findBottomTransfer = [&](uint32_t *matchedAddress = nullptr) {
      auto selected = Sm3dlNativeGame::FindSm3dlFramebufferTransfer(
          displayTransfersByOutput, bottomFramebuffer->AddressLeft);
      uint32_t address = bottomFramebuffer->AddressLeft;
      if (selected == displayTransfersByOutput.end() &&
          bottomFramebuffer->AddressRight != 0U &&
          bottomFramebuffer->AddressRight !=
              bottomFramebuffer->AddressLeft) {
        selected = Sm3dlNativeGame::FindSm3dlFramebufferTransfer(
            displayTransfersByOutput, bottomFramebuffer->AddressRight);
        address = bottomFramebuffer->AddressRight;
      }
      if (matchedAddress != nullptr &&
          selected != displayTransfersByOutput.end()) {
        *matchedAddress = address;
      }
      return selected;
    };
    if (topFramebuffer.has_value()) {
      auto selected = Sm3dlNativeGame::FindSm3dlFramebufferTransfer(
          displayTransfersByOutput, topFramebuffer->AddressLeft);
      uint32_t matchedTopAddress = topFramebuffer->AddressLeft;
      if (selected == displayTransfersByOutput.end() &&
          topFramebuffer->AddressRight != topFramebuffer->AddressLeft) {
        selected = Sm3dlNativeGame::FindSm3dlFramebufferTransfer(
            displayTransfersByOutput, topFramebuffer->AddressRight);
        matchedTopAddress = topFramebuffer->AddressRight;
      }
      if (selected != displayTransfersByOutput.end()) {
        // Guest side: transfer selection, frame completion and the
        // guest-memory reads the renderer needs. The rest runs as one
        // render command, in renderer order.
        auto topSelection = selected->second;
        Sm3dlNativeGame::ApplySm3dlFramebufferScanoutCrop(
            topSelection, matchedTopAddress, 240U, 400U);
        std::shared_ptr<Sm3dlNativeGame::Sm3dlPicaVisualFrame>
            completedFrame;
        // Guest frames completed before the selected one while the host
        // fell behind: canonical work and interpolation history only.
        std::shared_ptr<std::vector<Sm3dlNativeGame::Sm3dlPicaVisualFrame>>
            supersededFrames;
        std::vector<Fast::Sm3dl::GrassInteractor> frameActors;
        if (topSelection.CompletionId !=
            lastSelectedTopTransferCompletionId) {
          lastSelectedTopTransferCompletionId =
              topSelection.CompletionId;
          ++picaStats.SelectedTopTransferCount;
          auto finishedFrames = picaPresentationScheduler.FinishFrames(
              topSelection, topDisplayOutputs,
              std::span<const Sm3dlNativeGame::Sm3dlPicaViewportState>());
          if (std::find(topDisplayOutputs.begin(), topDisplayOutputs.end(),
                        topSelection.OutputPhysicalAddress) == topDisplayOutputs.end()) {
            if (topDisplayOutputs.size() == 4U)
              topDisplayOutputs.erase(topDisplayOutputs.begin());
            topDisplayOutputs.push_back(topSelection.OutputPhysicalAddress);
          }
          std::optional<Sm3dlNativeGame::Sm3dlPicaVisualFrame> finished;
          if (!finishedFrames.empty()) {
            finished = std::move(finishedFrames.back());
            finishedFrames.pop_back();
            if (!finishedFrames.empty())
              supersededFrames = std::make_shared<
                  std::vector<Sm3dlNativeGame::Sm3dlPicaVisualFrame>>(
                  std::move(finishedFrames));
          }
          if (finished.has_value()) {
            ++visualStats.SnapshotCount;
            completedFrame =
                std::make_shared<Sm3dlNativeGame::Sm3dlPicaVisualFrame>(
                    std::move(*finished));
            hostFrameCompletedStep = true;
            if (hitchWriter.has_value()) {
              Sm3dlNativeGame::SceneFrameNote note;
              note.Sequence = completedFrame->Sequence;
              note.Draws = static_cast<uint32_t>(completedFrame->Draws.size());
              note.Fills = static_cast<uint32_t>(completedFrame->MemoryFills.size());
              note.Transfers = static_cast<uint32_t>(completedFrame->DisplayTransfers.size());
              note.InputAddress = completedFrame->TopTransfer.InputPhysicalAddress;
              note.OutputAddress = completedFrame->TopTransfer.OutputPhysicalAddress;
              note.Superseded = supersededFrames != nullptr
                                    ? static_cast<uint32_t>(supersededFrames->size())
                                    : 0U;
              if (auto line = thinFrameWatch.Observe(note))
                (void)hitchWriter->Push(std::move(*line));
            }
          }
        }
        if (completedFrame != nullptr && supersededFrames == nullptr &&
            guestInterpolationEnabled) {
          PublishPendingPrePrepare(completedFrame);
        } else if (supersededFrames != nullptr || !guestInterpolationEnabled) {
          PublishPendingPrePrepare(nullptr);
        }
        const bool livePreviewMenuPaused =
            Sm3dlNativeGame::SettingsMenuRuntime::IsOpen() &&
            Sm3dlNativeGame::SettingsMenuRuntime::HoldsGame();
        const uint64_t liveDisplayRev =
            Sm3dlNativeGame::SettingsMenuRuntime::LiveDisplayRevision();
        const float liveHudScale =
            Sm3dlNativeGame::SettingsMenuRuntime::HudScale();
        const bool liveHideHud =
            Sm3dlNativeGame::SettingsMenuRuntime::HideHudOn();
        renderStream.Submit([&, topSelection, topPresentRect, completedFrame, supersededFrames,
                             frameActors,
                             bottomDisplayNeeded, holdLowerPicture,
                             livePreviewMenuPaused, liveDisplayRev, liveHudScale, liveHideHud,
                             presentationElapsedSeconds,
                             visualInterpolationAlpha, frameCount = frameCount,
                             guestReferences =
                                 CollectGuestCopyReferences()] {
        if (rendererFrameSkipped) return;
        picaPresentationScheduler.SetBottomDisplayTransferNeeded(
            bottomDisplayNeeded);
        picaPresentationScheduler.SetBottomDisplayHeld(holdLowerPicture);
        gLastStepTopPresentRect = topPresentRect;
        ScopedTopPresentRect topRectScope(topPresentRect);
        struct RenderCost {
          double &Total;
          FastClockStamp Start = FastClockNow();
          ~RenderCost() { Total += FastSecondsSince(Start) * 1000.0; }
        } renderCost{renderFrameCpuMs};
        GpuFrameTimer().BeginFrame();
        EnsureInterpolationPacing();
        PrePreparedStepState activePrePrep{};
        bool prePrepHit = false;
        if (asyncPrePrepareThread.joinable()) {
          const bool allowConsume =
              completedFrame != nullptr &&
              supersededFrames == nullptr &&
              visualInterpolationEnabled &&
              latestVisualFrame != nullptr;
          prePrepHit = ConsumeAsyncPrePreparedStep(
              completedFrame, allowConsume, activePrePrep);
        } else {
          prePrepHit =
              completedFrame != nullptr &&
              prePreparedStep.Frame != nullptr &&
              prePreparedStep.Frame.get() == completedFrame.get() &&
              supersededFrames == nullptr &&
              visualInterpolationEnabled &&
              latestVisualFrame != nullptr &&
              prePreparedStep.LatestSequence == latestVisualFrame->Sequence &&
              prePreparedStep.LeadMode == Sm3dlNativeGame::Sm3dlPicaVisualLeadMode();
          if (prePrepHit) {
            activePrePrep = std::move(prePreparedStep);
            prePreparedStep = {};
            activePrePrep.Frame.reset();
          } else if (completedFrame != nullptr) {
            if (prePreparedStep.Frame != nullptr) {
              ++prePreparePolicy.Stats.DiscardedMismatch;
              preparedVisualTransition.Reset();
              prePreparedStep = {};
            }
            // Consume any unpicked pending slot for this frame so the next
            // in-between pacer wait never pre-prepares an already-drawn step.
            std::lock_guard lock(prePrepareMutex);
            if (pendingPrePrepareFrame != nullptr &&
                pendingPrePrepareFrame->Sequence <= completedFrame->Sequence) {
              pendingPrePrepareFrame.reset();
            }
          }
        }
        // Deferred plans of the closed frames are built (or taken from the
        // plan worker) here, on the render thread, before any use.
        if (completedFrame != nullptr && !prePrepHit) {
          Fast::GlPerf::SectionScope perfResolve(
              Fast::GlPerf::Section::ResolvePlans);
          Sm3dlNativeGame::HangWatch::StageScope hangResolve(
              Sm3dlNativeGame::HangWatch::Stage::RenderResolvePlans);
          if (supersededFrames != nullptr) {
            for (auto &superseded : *supersededFrames) {
              if (!Sm3dlNativeGame::ResolveSm3dlPicaDeferredVisualFrame(
                      superseded, &renderError))
                throw std::runtime_error(renderError);
            }
          }
          if (!Sm3dlNativeGame::ResolveSm3dlPicaDeferredVisualFrame(
                  *completedFrame, &renderError))
            throw std::runtime_error(renderError);
        }
        guestCopyReferences = guestReferences;
        uint64_t nativeReplaysSkippedThisFrame = 0U;
        uint64_t reducedRefusedThisFrame = 0U;
        uint64_t repeatFallbacksThisFrame = 0U;
        bool presentedVisualSample = false;
        bool selectedNewVisualFrame = false;
        {
          if (completedFrame != nullptr && supersededFrames != nullptr) {
            for (auto &superseded : *supersededFrames) {
              if (skipNativeReplay) {
                ++nativeReplaysSkippedThisFrame;
              } else {
                auto &sample = visualFrameStepViewScratch;
                (void)Sm3dlNativeGame::ViewSm3dlPicaVisualFrame(
                    superseded, sample, true);
                const auto nativeTemporalSample =
                    Fast::Sm3dl::BuildNativeFrameTemporalSample(
                        frameCompositionPolicy,
                        Fast::Sm3dl::NativeFrameTemporalSampleKind::
                            Authoritative,
                        superseded.Sequence, superseded.Sequence,
                        visualContinuityEpoch, 1.0F,
                        static_cast<float>(presentationElapsedSeconds));
                ExecuteVisualSample(
                    sample,
                    Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::
                        NativeFrame,
                    false, nativeTemporalSample,
                    kNativeDependencyRenderTargetNamespace);
              }
              if (visualInterpolationEnabled) {
                preparedVisualTransition.Reset();
                if (latestVisualFrame != nullptr)
                  previousVisualFrame = std::move(latestVisualFrame);
                latestVisualFrame =
                    std::make_shared<Sm3dlNativeGame::Sm3dlPicaVisualFrame>(
                        std::move(superseded));
              }
            }
          }
          if (completedFrame != nullptr) {
            std::shared_ptr<Sm3dlNativeGame::Sm3dlPicaVisualFrame>
                currentVisualFrame = completedFrame;
            Fast::Sm3dl::GrassInteractionBridge::Instance().PublishFrame(
                currentVisualFrame->Sequence, frameActors);
            selectedNewVisualFrame = true;
            renderFrameKind =
                static_cast<uint8_t>(Sm3dlNativeGame::RenderFrameKind::Step);
            // Dynamic resolution moves with the step frame: the backend
            // applies it at the top-screen target's next colour clear (this
            // step's), and the in-between frame that follows keeps it.
            Fast::PicaGlDynamicScale::gState.Requested =
                dynamicResolutionActive ? dynamicResolution.Scale() : 0.0F;
            // tour19: the scale applies at this frame's colour clear or, if
            // none comes, at its first draw into the target.
            ++Fast::PicaGlDynamicScale::gState.FrameSerial;
            auto &sample = visualFrameStepViewScratch;
            // The native namespace exists for read-backs into guest memory;
            // a backend that never reads it (GL/deko3d) skips the replay, a
            // whole scene drawn for nothing (config/native_replay=1 keeps it).
            if (skipNativeReplay) {
              ++nativeReplaysSkippedThisFrame;
            } else {
              // Keep the canonical target complete independently of the
              // delayed visual target. Raw-copy prefixes have already
              // executed; only the native suffix remains here.
              (void)Sm3dlNativeGame::ViewSm3dlPicaVisualFrame(
                  *currentVisualFrame, sample, true);
              const auto nativeTemporalSample =
                  Fast::Sm3dl::BuildNativeFrameTemporalSample(
                      frameCompositionPolicy,
                      Fast::Sm3dl::NativeFrameTemporalSampleKind::
                          Authoritative,
                      currentVisualFrame->Sequence,
                      currentVisualFrame->Sequence, visualContinuityEpoch,
                      1.0F, static_cast<float>(presentationElapsedSeconds));
              ExecuteVisualSample(
                  sample,
                  Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::
                      NativeFrame,
                  false, nativeTemporalSample,
                  kNativeDependencyRenderTargetNamespace);
            }
            if (!visualInterpolationEnabled) {
              if (Sm3dlNativeGame::ViewSm3dlPicaVisualFrame(
                      *currentVisualFrame, sample)) {
                const auto temporalSample =
                    Fast::Sm3dl::BuildNativeFrameTemporalSample(
                        frameCompositionPolicy,
                        Fast::Sm3dl::NativeFrameTemporalSampleKind::
                            Authoritative,
                        currentVisualFrame->Sequence,
                        currentVisualFrame->Sequence,
                        visualContinuityEpoch, 1.0F,
                        static_cast<float>(
                            presentationElapsedSeconds));
                ApplyPresentRect(sample.TopTransfer, gRenderThreadTopPresentRect);
                ExecuteVisualSample(
                    sample,
                    Sm3dlNativeGame::
                        Sm3dlPicaPresentationExecutionKind::CurrentFrame,
                    true, temporalSample);
                ++visualStats.DirectFramesPresented;
                ++visualStats.SamplesPresented;
                visualStats.SampleDrawCount += sample.Draws.size();
                presentedVisualSample = true;
              }
              // Direct gameplay modes retain no cross-frame matching
              // history, keeping only the latest frame so live display
              // previews behind the paused Settings menu work in 30 FPS too.
              // Move the previous latest frame into retiredVisualFrame so its
              // ~100+ draw plans are destroyed after swap instead of inside
              // rt_ms_step before the swap deadline.
              preparedVisualTransition.Reset();
              previousVisualFrame.reset();
              retiredVisualFrame = std::move(latestVisualFrame);
              latestVisualFrame = std::move(currentVisualFrame);
              PublishAsyncLatestFrame(latestVisualFrame);
              latestVisualTransitionContinuous = false;
            } else {
              bool resynchronizeVisualNamespace =
                  latestVisualFrame == nullptr;
              if (latestVisualFrame != nullptr) {
                const bool transitionPrepared =
                    prePrepHit
                        ? activePrePrep.TransitionPrepared
                        : preparedVisualTransition.Prepare(
                              *latestVisualFrame, *currentVisualFrame,
                              &visualInterpolationTiming);
                if (prePrepHit) {
                  ++prePreparePolicy.Stats.ConsumedPrepare;
                }
                const auto &transition =
                    preparedVisualTransition.Stats();
                const float sampleAlpha =
                    visualSampleCadence.Resolve(
                        true, visualInterpolationAlpha);
                const bool viewsWholeFrame =
                    preparedVisualTransition.SampleViewsWholeFrame(sampleAlpha);
                auto &transitionSample =
                    viewsWholeFrame
                        ? visualFrameStepViewScratch
                        : visualFrameSampleScratch;
                const bool preSampleHit =
                    prePrepHit && activePrePrep.Sampled && !viewsWholeFrame &&
                    activePrePrep.SampleAlpha == sampleAlpha &&
                    currentVisualFrame->Draws.data() ==
                        activePrePrep.SampleDrawsBase;
                const bool visualSampleReady =
                    transitionPrepared &&
                    (preSampleHit
                         ? activePrePrep.SampleReady
                         : preparedVisualTransition.Sample(
                               *latestVisualFrame, *currentVisualFrame,
                               sampleAlpha, transitionSample,
                               &visualInterpolationTiming));
                if (preSampleHit) {
                  ++prePreparePolicy.Stats.ConsumedSample;
                }
                ++visualStats.TransitionCount;
                visualStats.MatchedDrawCount += transition.MatchedDraws;
                visualStats.StrictUniqueMatchedDrawCount +=
                    transition.StrictUniqueMatchedDraws;
                visualStats.StrictOrdinalMatchedDrawCount +=
                    transition.StrictOrdinalMatchedDraws;
                visualStats.StructuralOrdinalMatchedDrawCount +=
                    transition.StructuralOrdinalMatchedDraws;
                visualStats.PipelineOrdinalMatchedDrawCount +=
                    transition.PipelineOrdinalMatchedDraws;
                visualStats.ChangedContinuousDrawCount +=
                    transition.ChangedContinuousDraws;
                visualStats.ChangedPerInstanceVertexDrawCount +=
                    transition.ChangedPerInstanceVertexDraws;
                visualStats.ChangedPerVertexDrawCount +=
                    transition.ChangedPerVertexDraws;
                visualStats.AmbiguousPreviousDrawCount +=
                    transition.AmbiguousPreviousDraws;
                visualStats.AmbiguousCurrentDrawCount +=
                    transition.AmbiguousCurrentDraws;
                visualStats.UnmatchedPreviousDrawCount +=
                    transition.UnmatchedPreviousDraws;
                visualStats.UnmatchedCurrentDrawCount +=
                    transition.UnmatchedCurrentDraws;
                const double continuityThreshold =
                    visualContinuityTracker.CurrentThreshold();
                const bool continuousTransition =
                    transitionPrepared &&
                    visualContinuityTracker.Accept(transition);
                latestVisualTransitionContinuous = continuousTransition;
                visualStats.DiscontinuityCount +=
                    continuousTransition ? 0U : 1U;
                {
                  const auto &unmatched =
                      preparedVisualTransition.UnmatchedStats();
                  auto &totals = visualUnmatchedTotals;
                  ++totals.Transitions;
                  totals.WithUnmatched +=
                      transition.UnmatchedPreviousDraws +
                                  transition.UnmatchedCurrentDraws !=
                              0U
                          ? 1U
                          : 0U;
                  totals.UnmatchedPrevious += transition.UnmatchedPreviousDraws;
                  totals.UnmatchedCurrent += transition.UnmatchedCurrentDraws;
                  totals.CarriedCurrent += unmatched.CarriedCurrent;
                  totals.InsertedPrevious += unmatched.InsertedPrevious;
                  totals.WithoutCamera += unmatched.WithoutCamera;
                  totals.RowsProjectionRejected += unmatched.RowsProjectionRejected;
                  totals.CameraMeasured += unmatched.CameraMeasured ? 1U : 0U;
                  totals.Discontinuities += continuousTransition ? 0U : 1U;
                }
                if (launch.ExtendedDiagnostics) {
                  if (visualTransitionEvents.size() == 1024U) {
                    visualTransitionEvents.erase(
                        visualTransitionEvents.begin());
                  }
                  visualTransitionEvents.push_back({
                      {"host_frame", frameCount},
                      {"previous_sequence",
                       latestVisualFrame->Sequence},
                      {"current_sequence",
                       currentVisualFrame->Sequence},
                      {"matched_draws", transition.MatchedDraws},
                      {"strict_unique_matched_draws",
                       transition.StrictUniqueMatchedDraws},
                      {"strict_ordinal_matched_draws",
                       transition.StrictOrdinalMatchedDraws},
                      {"structural_ordinal_matched_draws",
                       transition.StructuralOrdinalMatchedDraws},
                      {"pipeline_ordinal_matched_draws",
                       transition.PipelineOrdinalMatchedDraws},
                      {"changed_per_instance_vertex_draws",
                       transition.ChangedPerInstanceVertexDraws},
                      {"changed_per_vertex_draws",
                       transition.ChangedPerVertexDraws},
                      {"unmatched_previous_draws",
                       transition.UnmatchedPreviousDraws},
                      {"unmatched_current_draws",
                       transition.UnmatchedCurrentDraws},
                      {"top_target_matched_draws",
                       transition.TopTargetMatchedDraws},
                      {"matched_draw_coverage",
                       transition.MatchedDrawCoverage},
                      {"median_normalized_continuous_delta",
                       transition.MedianNormalizedContinuousDelta},
                      {"p90_normalized_continuous_delta",
                       transition.P90NormalizedContinuousDelta},
                      {"continuity_threshold", continuityThreshold},
                      {"continuous", continuousTransition},
                  });
                }
                if (continuousTransition && visualSampleReady) {
                  const auto temporalSample =
                      Fast::Sm3dl::BuildNativeFrameTemporalSample(
                          frameCompositionPolicy,
                          Fast::Sm3dl::NativeFrameTemporalSampleKind::
                              Transition,
                          latestVisualFrame->Sequence,
                          currentVisualFrame->Sequence,
                          visualContinuityEpoch, sampleAlpha,
                          static_cast<float>(
                              presentationElapsedSeconds));
                  ApplyPresentRect(transitionSample.TopTransfer,
                                   gRenderThreadTopPresentRect);
                  ExecuteVisualSample(
                      transitionSample,
                      Sm3dlNativeGame::
                          Sm3dlPicaPresentationExecutionKind::
                              InterpolatedFrame,
                      true, temporalSample);
                  ++visualStats.SamplesPresented;
                  visualStats.SampleDrawCount += transitionSample.Draws.size();
                  visualStats.InterpolatedDrawCount +=
                      transitionSample.InterpolatedDraws;
                  visualStats.InterpolatedPerInstanceVertexDrawCount +=
                      transitionSample.InterpolatedPerInstanceVertexDraws;
                  visualStats.InterpolatedPerVertexDrawCount +=
                      transitionSample.InterpolatedPerVertexDraws;
                  presentedVisualSample = true;
                } else {
                  resynchronizeVisualNamespace = true;
                }
              }
              if (resynchronizeVisualNamespace &&
                  Sm3dlNativeGame::ViewSm3dlPicaVisualFrame(
                      *currentVisualFrame, sample)) {
                preparedVisualTransition.Reset();
                ++visualContinuityEpoch;
                const auto temporalSample =
                    Fast::Sm3dl::BuildNativeFrameTemporalSample(
                        frameCompositionPolicy,
                        Fast::Sm3dl::NativeFrameTemporalSampleKind::
                            Resynchronized,
                        currentVisualFrame->Sequence,
                        currentVisualFrame->Sequence,
                        visualContinuityEpoch, 1.0F,
                        static_cast<float>(
                            presentationElapsedSeconds));
                ApplyPresentRect(sample.TopTransfer, gRenderThreadTopPresentRect);
                ExecuteVisualSample(
                    sample,
                    Sm3dlNativeGame::
                        Sm3dlPicaPresentationExecutionKind::CurrentFrame,
                    true, temporalSample);
                ++visualStats.NamespaceResyncCount;
                ++visualStats.SamplesPresented;
                visualStats.SampleDrawCount += sample.Draws.size();
                presentedVisualSample = true;
              }
              if (latestVisualFrame != nullptr) {
                retiredVisualFrame = std::move(previousVisualFrame);
                previousVisualFrame = std::move(latestVisualFrame);
              } else {
                latestVisualTransitionContinuous = false;
              }
              latestVisualFrame = std::move(currentVisualFrame);
              PublishAsyncLatestFrame(latestVisualFrame);
            }
          }
        }
        static uint64_t lastPresentedFrameSequence = 0U;
        static uint64_t lastPresentedLiveDisplayRev = 0U;
        static float lastPresentedHudScale = -1.0F;
        static bool lastPresentedHideHud = false;
        static bool livePreviewActiveOnCurrentFrame = false;
        static uint64_t lastPresentedPackGeneration = 0U;
        static bool lastPresentedPackIndexReady = true;
        static uint64_t lastPresentedPackLoadedTextures = 0U;
        static bool livePreviewPackTracked = false;
        static uint32_t livePreviewPackPumpFrames = 0U;
        if (latestVisualFrame == nullptr) {
          livePreviewActiveOnCurrentFrame = false;
          livePreviewPackTracked = false;
          livePreviewPackPumpFrames = 0U;
          Fast::Deko3d::SetTexturePackLivePreviewBoost(false);
        }
        if (selectedNewVisualFrame && presentedVisualSample &&
            latestVisualFrame != nullptr) {
          const auto &packRuntime =
              ::Sm3dl::Renderer::AzaharTexturePackRuntime::Instance();
          lastPresentedFrameSequence = latestVisualFrame->Sequence;
          lastPresentedLiveDisplayRev = liveDisplayRev;
          lastPresentedHudScale = liveHudScale;
          lastPresentedHideHud = liveHideHud;
          lastPresentedPackGeneration = packRuntime.PackGeneration();
          lastPresentedPackIndexReady = packRuntime.IsIndexReady();
          livePreviewActiveOnCurrentFrame = false;
          livePreviewPackTracked = false;
          livePreviewPackPumpFrames = 0U;
          Fast::Deko3d::SetTexturePackLivePreviewBoost(false);
        }
        if (!livePreviewMenuPaused) {
          livePreviewPackTracked = false;
          livePreviewPackPumpFrames = 0U;
          Fast::Deko3d::SetTexturePackLivePreviewBoost(false);
        }
        if (!selectedNewVisualFrame && !presentedVisualSample &&
            livePreviewMenuPaused && latestVisualFrame != nullptr) {
          const auto &packRuntime =
              ::Sm3dl::Renderer::AzaharTexturePackRuntime::Instance();
          const uint64_t packGen = packRuntime.PackGeneration();
          const bool packIndexReady = packRuntime.IsIndexReady();
          const uint64_t packLoadedCount = packRuntime.LoadedTexturesCount();
          const bool packHasPendingLoads = packRuntime.HasPendingLoads();
          if (!livePreviewPackTracked) {
            if (lastPresentedPackGeneration == 0U) {
              lastPresentedPackGeneration = packGen;
              lastPresentedPackIndexReady = packIndexReady;
            }
            lastPresentedPackLoadedTextures = packLoadedCount;
            livePreviewPackTracked = true;
          }
          const bool packIndexBecameReady =
              !lastPresentedPackIndexReady && packIndexReady;
          const bool packStateChanged =
              packGen != lastPresentedPackGeneration ||
              packIndexBecameReady ||
              packLoadedCount != lastPresentedPackLoadedTextures;
          const bool livePreviewSettingsChanged =
              lastPresentedFrameSequence != latestVisualFrame->Sequence ||
              liveDisplayRev != lastPresentedLiveDisplayRev ||
              std::fabs(liveHudScale - lastPresentedHudScale) > 1.0e-4F ||
              liveHideHud != lastPresentedHideHud;
          if (livePreviewSettingsChanged || packStateChanged) {
            livePreviewPackPumpFrames = 24U;
          }
          bool packIndexPending = false;
          if (!packIndexReady) {
            const auto packStatus = packRuntime.Snapshot();
            packIndexPending =
                packStatus.LoadCustomTextures &&
                (!packIndexReady || packStatus.IndexPending);
          }
          const bool packAsyncInFlight =
              packIndexPending || packHasPendingLoads;
          const bool shouldReplayLivePreview =
              livePreviewSettingsChanged || packStateChanged ||
              packAsyncInFlight || livePreviewPackPumpFrames > 0U;
          Fast::Deko3d::SetTexturePackLivePreviewBoost(shouldReplayLivePreview);
          if (shouldReplayLivePreview) {
            static std::vector<std::pair<Sm3dlNativeGame::Sm3dlPicaVulkanDrawPlan *,
                                         Sm3dlNativeGame::Sm3dlPicaScissorState>>
                savedPreviewScissors;
            struct ScissorRestoreGuard {
              std::vector<std::pair<Sm3dlNativeGame::Sm3dlPicaVulkanDrawPlan *,
                                    Sm3dlNativeGame::Sm3dlPicaScissorState>> &Saved;
              ~ScissorRestoreGuard() {
                for (const auto &[planPtr, scissor] : Saved) {
                  planPtr->State.Scissor = scissor;
                }
                Saved.clear();
              }
            } restorePreviewScissors{savedPreviewScissors};
            auto &previewSample = visualFrameStepViewScratch;
            if (Sm3dlNativeGame::ViewSm3dlPicaVisualFrameForHudPreview(
                    *latestVisualFrame, liveHudScale, liveHideHud,
                    previewSample, savedPreviewScissors)) {
              const auto previewTemporalSample =
                  Fast::Sm3dl::BuildNativeFrameTemporalSample(
                      frameCompositionPolicy,
                      Fast::Sm3dl::NativeFrameTemporalSampleKind::Authoritative,
                      latestVisualFrame->Sequence, latestVisualFrame->Sequence,
                      visualContinuityEpoch, 1.0F,
                      static_cast<float>(presentationElapsedSeconds));
              ApplyPresentRect(previewSample.TopTransfer,
                               gRenderThreadTopPresentRect);
              ExecuteVisualSample(
                  previewSample,
                  Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::
                      RepeatedFrame,
                  true, previewTemporalSample,
                  presentationRenderTargetNamespace);
              lastPresentedFrameSequence = latestVisualFrame->Sequence;
              lastPresentedLiveDisplayRev = liveDisplayRev;
              lastPresentedHudScale = liveHudScale;
              lastPresentedHideHud = liveHideHud;
              lastPresentedPackGeneration = packGen;
              lastPresentedPackIndexReady = packIndexReady;
              lastPresentedPackLoadedTextures = packLoadedCount;
              if (!packAsyncInFlight && livePreviewPackPumpFrames > 0U) {
                --livePreviewPackPumpFrames;
              }
              livePreviewActiveOnCurrentFrame = true;
              presentedVisualSample = true;
            }
          }
        }
        if (!selectedNewVisualFrame && !presentedVisualSample &&
            !livePreviewActiveOnCurrentFrame &&
            InBetweenVisualSampleReady()) {
          presentedVisualSample = PresentInBetweenVisualSample(
              presentationElapsedSeconds, visualInterpolationAlpha,
              reducedRefusedThisFrame);
        }
        if (!presentedVisualSample && livePreviewActiveOnCurrentFrame &&
            lastPresentedVisual.has_value() &&
            picaPresentationScheduler.HasSnapshot(
                lastPresentedVisual->first, lastPresentedVisual->second)) {
          const auto started = FastClockNow();
          auto repeatTop = lastPresentedVisual->first;
          ApplyPresentRect(repeatTop, topPresentRect);
          if (!picaPresentationScheduler.PresentExisting(
                  api, repeatTop, lastPresentedVisual->second, &renderError)) {
            throw std::runtime_error(
                "native top-screen live-preview scanout failed: " +
                renderError);
          }
          rendererTiming->VisualReplaySeconds += FastSecondsSince(started);
          ++visualStats.ReusedSnapshotPresentations;
          presentedVisualSample = true;
        }
        if (!presentedVisualSample &&
            picaPresentationScheduler.HasSnapshot(
                topSelection,
                presentationRenderTargetNamespace)) {
          const auto started = FastClockNow();
          auto presentTop = topSelection;
          ApplyPresentRect(presentTop, topPresentRect);
          if (!picaPresentationScheduler.PresentExisting(
                  api, presentTop,
                  presentationRenderTargetNamespace, &renderError)) {
            throw std::runtime_error(
                "native top-screen scheduled scanout failed: " +
                renderError);
          }
          rendererTiming->VisualReplaySeconds += FastSecondsSince(started);
          ++visualStats.ReusedSnapshotPresentations;
        } else if (!presentedVisualSample && visualInterpolationEnabled &&
                   lastPresentedVisual.has_value() &&
                   picaPresentationScheduler.HasSnapshot(
                       lastPresentedVisual->first,
                       lastPresentedVisual->second)) {
          // The delayed visual namespace holds the previous guest frame,
          // not the one just selected: show the last presented sample
          // again rather than nothing.
          const auto started = FastClockNow();
          auto repeatTop = lastPresentedVisual->first;
          ApplyPresentRect(repeatTop, topPresentRect);
          if (!picaPresentationScheduler.PresentExisting(
                  api, repeatTop,
                  lastPresentedVisual->second, &renderError)) {
            throw std::runtime_error(
                "native top-screen repeated scanout failed: " + renderError);
          }
          rendererTiming->VisualReplaySeconds += FastSecondsSince(started);
          ++visualStats.ReusedSnapshotPresentations;
          ++repeatFallbacksThisFrame;
        }
        const uint64_t supersededThisFrame =
            supersededFrames != nullptr ? supersededFrames->size() : 0U;
        if (nativeReplaysSkippedThisFrame != 0U ||
            reducedRefusedThisFrame != 0U || repeatFallbacksThisFrame != 0U ||
            supersededThisFrame != 0U) {
          std::lock_guard lock(interpolationPerfMutex);
          interpolationPerf.SupersededFrames += supersededThisFrame;
          interpolationPerf.NativeReplaysSkipped += nativeReplaysSkippedThisFrame;
          interpolationPerf.ReducedRefused += reducedRefusedThisFrame;
          interpolationPerf.RepeatFallbacks += repeatFallbacksThisFrame;
        }
        {
          std::lock_guard lock(interpolationPerfMutex);
          interpolationPerf.VisualTiming = visualInterpolationTiming;
          interpolationPerf.Unmatched = visualUnmatchedTotals;
          interpolationPerf.PrePrepare = prePreparePolicy.Stats;
        }
        });
      } else {
        // CPU-written top framebuffer (no matching PICA display transfer):
        // 1) Drain pending GPU work anchored by the lower screen's transfer
        //    (or the newest transfer once pending draws accumulate) so lower-
        //    screen GPU rendering stays live and batches never pile up.
        std::optional<Sm3dlNativeGame::Sm3dlPicaDisplayTransferSubmission>
            drainAnchor;
        if (bottomFramebuffer.has_value()) {
          const auto selectedBottom = findBottomTransfer();
          if (selectedBottom != displayTransfersByOutput.end()) {
            drainAnchor = selectedBottom->second;
          }
        }
        if (!drainAnchor.has_value() &&
            picaPresentationScheduler.PendingDrawCount() >= 256U &&
            !displayTransfersByOutput.empty()) {
          const auto newest = std::max_element(
              displayTransfersByOutput.begin(), displayTransfersByOutput.end(),
              [](const auto &lhs, const auto &rhs) {
                return lhs.second.CompletionId < rhs.second.CompletionId;
              });
          if (newest != displayTransfersByOutput.end()) {
            drainAnchor = newest->second;
          }
        }
        std::shared_ptr<Sm3dlNativeGame::Sm3dlPicaVisualFrame>
            drainedCompletedFrame;
        std::shared_ptr<std::vector<Sm3dlNativeGame::Sm3dlPicaVisualFrame>>
            drainedSupersededFrames;
        if (drainAnchor.has_value() &&
            (drainAnchor->CompletionId !=
                 lastDrainedFallbackTransferCompletionId ||
             picaPresentationScheduler.PendingDrawCount() != 0U)) {
          lastDrainedFallbackTransferCompletionId = drainAnchor->CompletionId;
          auto finishedFrames = picaPresentationScheduler.FinishFrames(
              *drainAnchor, fallbackDisplayOutputs,
              std::span<const Sm3dlNativeGame::Sm3dlPicaViewportState>());
          if (std::find(fallbackDisplayOutputs.begin(),
                        fallbackDisplayOutputs.end(),
                        drainAnchor->OutputPhysicalAddress) ==
              fallbackDisplayOutputs.end()) {
            if (fallbackDisplayOutputs.size() == 4U) {
              fallbackDisplayOutputs.erase(fallbackDisplayOutputs.begin());
            }
            fallbackDisplayOutputs.push_back(
                drainAnchor->OutputPhysicalAddress);
          }
          if (!finishedFrames.empty()) {
            drainedCompletedFrame =
                std::make_shared<Sm3dlNativeGame::Sm3dlPicaVisualFrame>(
                    std::move(finishedFrames.back()));
            finishedFrames.pop_back();
            if (!finishedFrames.empty()) {
              drainedSupersededFrames = std::make_shared<
                  std::vector<Sm3dlNativeGame::Sm3dlPicaVisualFrame>>(
                  std::move(finishedFrames));
            }
          }
        }

        // 2) Capture CPU-written top framebuffer bytes (400x240 column-major)
        //    and re-decode only when its content changes.
        constexpr uint32_t kCpuTopWidth = 400U;
        constexpr uint32_t kCpuTopHeight = 240U;
        uint64_t cpuFingerprint = 0U;
        bool cpuHasPixels = false;
        const bool cpuReadable = Sm3dlNativeGame::Sm3dlReadCpuFramebufferRaw(
            processStorage->Memory(), topFramebuffer->AddressLeft,
            topFramebuffer->AddressRight, topFramebuffer->Stride,
            topFramebuffer->Format, kCpuTopWidth, kCpuTopHeight,
            cpuTopRawScratch, &cpuFingerprint, &cpuHasPixels);
        std::shared_ptr<std::vector<uint8_t>> cpuRgbaUpload;
        if (cpuReadable) {
          const uint32_t pixelFormat = topFramebuffer->Format & 7U;
          if (!cpuTopHasCachedTexture ||
              cpuFingerprint != cpuTopLastFingerprint ||
              topFramebuffer->Stride != cpuTopLastStride ||
              pixelFormat != cpuTopLastFormat) {
            auto decoded = std::make_shared<std::vector<uint8_t>>();
            if (Sm3dlNativeGame::Sm3dlDecodeCpuFramebufferRawToRgba8(
                    cpuTopRawScratch, kCpuTopWidth, kCpuTopHeight,
                    topFramebuffer->Stride, pixelFormat, *decoded)) {
              cpuTopLastFingerprint = cpuFingerprint;
              cpuTopLastStride = topFramebuffer->Stride;
              cpuTopLastFormat = pixelFormat;
              cpuTopHasCachedTexture = true;
              cpuRgbaUpload = std::move(decoded);
            }
          }
        }

        if (drainedCompletedFrame != nullptr ||
            (cpuReadable && cpuTopHasCachedTexture)) {
          const uint32_t winWidth = guestFrameBeginWidth;
          const uint32_t winHeight = guestFrameBeginHeight;
          const bool drawCpuTop = cpuReadable && cpuTopHasCachedTexture;
          renderStream.Submit(
              [&, drainedCompletedFrame, drainedSupersededFrames,
               cpuRgbaUpload, drawCpuTop, winWidth, winHeight,
               presentationElapsedSeconds,
               guestReferences = CollectGuestCopyReferences()] {
                if (rendererFrameSkipped) return;
                guestCopyReferences = guestReferences;
                if (drainedCompletedFrame != nullptr) {
                  if (drainedSupersededFrames != nullptr && !skipNativeReplay) {
                    for (auto &superseded : *drainedSupersededFrames) {
                      if (!Sm3dlNativeGame::ResolveSm3dlPicaDeferredVisualFrame(
                              superseded, &renderError)) {
                        throw std::runtime_error(renderError);
                      }
                      auto &sample = visualFrameStepViewScratch;
                      (void)Sm3dlNativeGame::ViewSm3dlPicaVisualFrame(
                          superseded, sample, true);
                      const auto temporal =
                          Fast::Sm3dl::BuildNativeFrameTemporalSample(
                              frameCompositionPolicy,
                              Fast::Sm3dl::NativeFrameTemporalSampleKind::
                                  Authoritative,
                              superseded.Sequence, superseded.Sequence,
                              visualContinuityEpoch, 1.0F,
                              static_cast<float>(presentationElapsedSeconds));
                      ExecuteVisualSample(
                          sample,
                          Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::
                              NativeFrame,
                          false, temporal,
                          kNativeDependencyRenderTargetNamespace);
                    }
                  }
                  if (!Sm3dlNativeGame::ResolveSm3dlPicaDeferredVisualFrame(
                          *drainedCompletedFrame, &renderError)) {
                    throw std::runtime_error(renderError);
                  }
                  auto &sample = visualFrameStepViewScratch;
                  if (!skipNativeReplay) {
                    (void)Sm3dlNativeGame::ViewSm3dlPicaVisualFrame(
                        *drainedCompletedFrame, sample, true);
                    const auto nativeTemporal =
                        Fast::Sm3dl::BuildNativeFrameTemporalSample(
                            frameCompositionPolicy,
                            Fast::Sm3dl::NativeFrameTemporalSampleKind::
                                Authoritative,
                            drainedCompletedFrame->Sequence,
                            drainedCompletedFrame->Sequence,
                            visualContinuityEpoch, 1.0F,
                            static_cast<float>(presentationElapsedSeconds));
                    ExecuteVisualSample(
                        sample,
                        Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::
                            NativeFrame,
                        false, nativeTemporal,
                        kNativeDependencyRenderTargetNamespace);
                  }
                  if (Sm3dlNativeGame::ViewSm3dlPicaVisualFrame(
                          *drainedCompletedFrame, sample)) {
                    const auto visualTemporal =
                        Fast::Sm3dl::BuildNativeFrameTemporalSample(
                            frameCompositionPolicy,
                            Fast::Sm3dl::NativeFrameTemporalSampleKind::
                                Authoritative,
                            drainedCompletedFrame->Sequence,
                            drainedCompletedFrame->Sequence,
                            visualContinuityEpoch, 1.0F,
                            static_cast<float>(presentationElapsedSeconds));
                    ExecuteVisualSample(
                        sample,
                        Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::
                            CurrentFrame,
                        false, visualTemporal,
                        presentationRenderTargetNamespace);
                  }
                }

                if (drawCpuTop && winWidth != 0U && winHeight != 0U) {
                  if (cpuTopShader == nullptr) {
                    constexpr uint64_t kHalf =
                        static_cast<uint64_t>(SHADER_TEXEL0) |
                        (static_cast<uint64_t>(SHADER_INPUT_1) << 8U);
                    constexpr uint64_t kShaderId0 = kHalf | (kHalf << 16U);
                    constexpr uint64_t kShaderId1 =
                        SHADER_OPT(ALPHA) |
                        Fast::ShaderIdMask(Fast::SHADER_ID_DEFAULT);
                    cpuTopShader = api.LookupShader(kShaderId0, kShaderId1);
                    if (cpuTopShader == nullptr) {
                      cpuTopShader =
                          api.CreateAndLoadNewShader(kShaderId0, kShaderId1);
                    }
                  }
                  if (cpuTopTextureId == 0U) {
                    cpuTopTextureId = api.NewTexture();
                  }
                  if (cpuTopTextureId != 0U && cpuRgbaUpload != nullptr) {
                    api.SelectTexture(0, cpuTopTextureId);
                    api.UploadTexture(cpuRgbaUpload->data(), kCpuTopWidth,
                                      kCpuTopHeight);
                    api.SetSamplerParameters(0, true, 2U, 2U);
                  }
                  if (cpuTopTextureId != 0U) {
                    static constexpr float kIdentity[16] = {
                        1.0F, 0.0F, 0.0F, 0.0F, 0.0F, 1.0F, 0.0F, 0.0F,
                        0.0F, 0.0F, 1.0F, 0.0F, 0.0F, 0.0F, 0.0F, 1.0F};
                    const auto vp =
                        Sm3dlNativeGame::Sm3dlPlanCpuFramebufferViewport(
                            winWidth, winHeight, kCpuTopWidth, kCpuTopHeight);
                    api.StartDrawToFramebuffer(0, 1.0F);
                    if (cpuTopShader != nullptr) {
                      api.LoadShader(cpuTopShader);
                    }
                    api.SelectTexture(0, cpuTopTextureId);
                    api.SetSamplerParameters(0, true, 2U, 2U);
                    api.SetDepthTestAndMask(false, false);
                    api.SetUseAlpha(false);
                    api.SetSm3dlNativeTransform(kIdentity);
                    api.SetViewport(vp.X, vp.Y, vp.Width, vp.Height);
                    api.SetScissor(0, 0, static_cast<int>(winWidth),
                                   static_cast<int>(winHeight));
                    float quad[60] = {
                        // x,     y,     z,    w,    u,    v,    r,    g,    b,    a
                        -1.0F,  1.0F, 0.0F, 1.0F, 0.0F, 0.0F, 1.0F, 1.0F, 1.0F, 1.0F,
                        -1.0F, -1.0F, 0.0F, 1.0F, 0.0F, 1.0F, 1.0F, 1.0F, 1.0F, 1.0F,
                         1.0F, -1.0F, 0.0F, 1.0F, 1.0F, 1.0F, 1.0F, 1.0F, 1.0F, 1.0F,
                        -1.0F,  1.0F, 0.0F, 1.0F, 0.0F, 0.0F, 1.0F, 1.0F, 1.0F, 1.0F,
                         1.0F, -1.0F, 0.0F, 1.0F, 1.0F, 1.0F, 1.0F, 1.0F, 1.0F, 1.0F,
                         1.0F,  1.0F, 0.0F, 1.0F, 1.0F, 0.0F, 1.0F, 1.0F, 1.0F, 1.0F,
                    };
                    api.DrawTriangles(quad, 60U, 2U);
                    api.SetViewport(0, 0, static_cast<int>(winWidth),
                                    static_cast<int>(winHeight));
                  }
                }
              });
        }
      }
    }

    // Parts of the lower screen the title's native overlay shows
    // (starboard_title_overlay.h), under the host interface.
    static std::optional<std::pair<Sm3dlNativeGame::Sm3dlPicaDisplayTransferSubmission, uint32_t>>
        lastTitleOverlayBottomTransfer;
    static std::optional<Sm3dlNativeGame::Sm3dlPicaDisplayTransferSubmission>
        lastExecutedTitleOverlayBottomTransfer;
    // While the picture is held, the regions show one output only: the
    // first one whose transfer was left out. A guest that takes turns
    // between two outputs last wrote that one two frames before, so a hold
    // asked for one frame late still keeps a picture from before the change.
    static std::optional<std::pair<Sm3dlNativeGame::Sm3dlPicaDisplayTransferSubmission, uint32_t>>
        heldTitleOverlayBottomTransfer;
    if (!holdLowerPicture) {
      heldTitleOverlayBottomTransfer.reset();
    } else if (!heldTitleOverlayBottomTransfer.has_value() &&
               bottomFramebuffer.has_value()) {
      uint32_t firstHeldAddress = 0U;
      const auto firstHeld = findBottomTransfer(&firstHeldAddress);
      if (firstHeld != displayTransfersByOutput.end())
        heldTitleOverlayBottomTransfer = {firstHeld->second, firstHeldAddress};
    }
    if (!titleOverlayRegions.empty() && bottomFramebuffer.has_value()) {
      uint32_t matchedRegionAddress = 0U;
      auto regionBottom = findBottomTransfer(&matchedRegionAddress);
      std::optional<Sm3dlNativeGame::Sm3dlPicaDisplayTransferSubmission> chosenBottom;
      if (regionBottom != displayTransfersByOutput.end()) {
        chosenBottom = regionBottom->second;
        lastTitleOverlayBottomTransfer = {*chosenBottom, matchedRegionAddress};
      } else if (lastTitleOverlayBottomTransfer.has_value()) {
        chosenBottom = lastTitleOverlayBottomTransfer->first;
        matchedRegionAddress = lastTitleOverlayBottomTransfer->second;
      }
      if (heldTitleOverlayBottomTransfer.has_value()) {
        chosenBottom = heldTitleOverlayBottomTransfer->first;
        matchedRegionAddress = heldTitleOverlayBottomTransfer->second;
      }
      if (chosenBottom.has_value()) {
        for (const auto &region : titleOverlayRegions) {
          auto regionTransfer = *chosenBottom;
          Sm3dlNativeGame::ApplySm3dlFramebufferScanoutCrop(
              regionTransfer, matchedRegionAddress, 240U, 320U);
          Sm3dlNativeGame::ApplyGlidingScanoutCrop(
              regionTransfer, region.SourceLeft, region.SourceTop,
              region.SourceRight, region.SourceBottom);
          NormalizedPresentRect regionRect{};
          regionRect.X = region.Target.X / static_cast<float>(guestFrameBeginWidth);
          regionRect.Y = region.Target.Y / static_cast<float>(guestFrameBeginHeight);
          regionRect.W = region.Target.W / static_cast<float>(guestFrameBeginWidth);
          regionRect.H = region.Target.H / static_cast<float>(guestFrameBeginHeight);
          ApplyPresentRect(regionTransfer, regionRect);
          regionTransfer.PresentRoundMask = region.Round ? 1.0F : 0.0F;
          renderStream.Submit(
              [&, regionSelection = std::move(regionTransfer)]() mutable {
                if (rendererFrameSkipped) {
                  return;
                }
                auto executed =
                    picaPresentationScheduler.LatestSnapshotCompletion(
                        regionSelection, presentationRenderTargetNamespace);
                if (!executed.has_value() &&
                    lastExecutedTitleOverlayBottomTransfer.has_value()) {
                  auto fallback = *lastExecutedTitleOverlayBottomTransfer;
                  fallback.ScanoutCropX = regionSelection.ScanoutCropX;
                  fallback.ScanoutCropY = regionSelection.ScanoutCropY;
                  fallback.ScanoutCropWidth = regionSelection.ScanoutCropWidth;
                  fallback.ScanoutCropHeight = regionSelection.ScanoutCropHeight;
                  fallback.ScanoutSourceX = regionSelection.ScanoutSourceX;
                  fallback.ScanoutSourceY = regionSelection.ScanoutSourceY;
                  fallback.ScanoutSourceWidth = regionSelection.ScanoutSourceWidth;
                  fallback.ScanoutSourceHeight = regionSelection.ScanoutSourceHeight;
                  fallback.PresentRectX = regionSelection.PresentRectX;
                  fallback.PresentRectY = regionSelection.PresentRectY;
                  fallback.PresentRectWidth = regionSelection.PresentRectWidth;
                  fallback.PresentRectHeight = regionSelection.PresentRectHeight;
                  fallback.PresentRoundMask = regionSelection.PresentRoundMask;
                  executed = picaPresentationScheduler.LatestSnapshotCompletion(
                      fallback, presentationRenderTargetNamespace);
                  if (executed.has_value()) {
                    regionSelection = std::move(fallback);
                  }
                }
                if (!executed.has_value()) {
                  return;
                }
                regionSelection.CompletionId = *executed;
                lastExecutedTitleOverlayBottomTransfer = regionSelection;
                if (!picaPresentationScheduler.PresentExisting(
                        api, regionSelection,
                        presentationRenderTargetNamespace, &renderError,
                        Sm3dl::Renderer::PicaPresentationMode::CenteredOverlay)) {
                  throw std::runtime_error(
                      "title overlay lower-screen region presentation "
                      "failed: " + renderError);
                }
              });
        }
      }
    }

    // A dual-screen title's lower screen goes over the top one, either as a
    // modal/drawer or in a corner (ctr_title_profile.h).
    if ((presentModalNow || ovPresent.CornerVisible) &&
        bottomFramebuffer.has_value()) {
      uint32_t matchedBottomAddress = 0U;
      const auto selectedBottom = findBottomTransfer(&matchedBottomAddress);
      picaStats.BottomScreenTransferHitCount +=
          selectedBottom != displayTransfersByOutput.end() ? 1U : 0U;
      if (selectedBottom != displayTransfersByOutput.end()) {
        auto bottomTransfer = selectedBottom->second;
        Sm3dlNativeGame::ApplySm3dlFramebufferScanoutCrop(
            bottomTransfer, matchedBottomAddress, 240U, 320U);
        const auto &activeCornerSpec =
            ovPresent.AutoCornerCardActive && ovPresent.AutoModeRule != nullptr
                ? ovPresent.AutoModeRule->CardSpec
                : titleProfile.CornerMinimap;
        if (presentModalNow) {
          ApplyPresentRect(bottomTransfer, bottomModalPresentRect);
        } else {
          ApplyPresentRect(bottomTransfer, {});
          if (activeCornerSpec.HasCrop()) {
            Sm3dlNativeGame::ApplyCornerMinimapScanoutCrop(
                bottomTransfer,
                activeCornerSpec.CropLeft,
                activeCornerSpec.CropTop,
                activeCornerSpec.CropRight,
                activeCornerSpec.CropBottom);
          }
          bottomTransfer.PictureInPictureHeightFraction =
              activeCornerSpec.HeightFraction;
        }
        const bool cornerTopRight =
            ovPresent.AutoCornerCardActive
                ? !activeCornerSpec.CornerBottomRight
                : (titleProfile.BottomScreenCornerTopRight ||
                   !activeCornerSpec.CornerBottomRight);
        renderStream.Submit(
            [&, presentCenteredOverlay = presentModalNow, cornerTopRight,
             bottomSelection = std::move(bottomTransfer)]() mutable {
              // The executed visual sample is a guest frame behind the
              // latest transfer: show what it executed into this output.
              const auto executed =
                  picaPresentationScheduler.LatestSnapshotCompletion(
                      bottomSelection, presentationRenderTargetNamespace);
              if (rendererFrameSkipped || !executed.has_value()) {
                ++picaStats.BottomScreenSnapshotMissCount;
                return;
              }
              bottomSelection.CompletionId = *executed;
              if (!picaPresentationScheduler.PresentExisting(
                      api, bottomSelection,
                      presentationRenderTargetNamespace, &renderError,
                      presentCenteredOverlay
                          ? Sm3dl::Renderer::PicaPresentationMode::CenteredOverlay
                      : cornerTopRight
                          ? Sm3dl::Renderer::PicaPresentationMode::PictureInPictureTopRight
                          : Sm3dl::Renderer::PicaPresentationMode::PictureInPicture)) {
                throw std::runtime_error(
                    "lower-screen picture-in-picture presentation "
                    "failed: " + renderError);
              }
              ++picaStats.BottomScreenPictureInPictureCount;
            });
      }
    }
  }
  phaseTiming.VisualPresentationSeconds +=
      FastSecondsSince(visualPresentationStart);
}

void NativeA32WindowSession::PublishNativeSceneView() {
#if !defined(SM3DL_DEVELOPER_TOOLS)
  const uint64_t settingsRevision =
      Fast::Sm3dl::GraphicsSettingsRuntime::Instance().CurrentRevision();
  if (!sceneViewProbe.HasPerspective() &&
      playerTimingProbe.Stats().LastPlayerAddress == 0U &&
      publishedEmptySceneView &&
      lastPublishedSceneViewSettingsRevision == settingsRevision) {
    return;
  }
#endif
  auto &process = *processStorage;
  // Guest memory is read here; the scene environment, the duplicate check
  // and the publish belong to the renderer and run in its order.
  auto snapshot = sceneViewProbe.Capture(process.Memory());
  auto environmentTime = snapshot
      ? Sm3dlNativeGame::CaptureSceneEnvironmentTime(snapshot->PlayStateAddress, process.Memory())
      : std::nullopt;
  if (environmentTime)
    environmentTime->Group = Sm3dlNativeGame::CaptureNativeEnvironmentGroup(
        snapshot->PlayStateAddress, process.Memory(), &environmentTime->AuthoredScene);
  std::optional<Sm3dlNativeGame::ScenePlayerPlacement> player;
  if (const uint32_t actor = playerTimingProbe.Stats().LastPlayerAddress; actor != 0U) {
    Sm3dlNativeGame::ScenePlayerPlacement placement;
    uint32_t bits[3]{};
    uint16_t yaw = 0;
    if (process.Memory().Read32(actor + 0x28U, &bits[0]) &&
        process.Memory().Read32(actor + 0x2CU, &bits[1]) &&
        process.Memory().Read32(actor + 0x30U, &bits[2]) &&
        process.Memory().Read16(actor + 0xBEU, &yaw)) {
      for (size_t axis = 0; axis < 3; ++axis)
        placement.Position[axis] = std::bit_cast<float>(bits[axis]);
      placement.Yaw = static_cast<float>(static_cast<int16_t>(yaw)) * (180.0F / 32768.0F);
      if (std::isfinite(placement.Position[0]) && std::isfinite(placement.Position[1]) &&
          std::isfinite(placement.Position[2]))
        player = placement;
    }
  }
#if !defined(SM3DL_DEVELOPER_TOOLS)
  if (!snapshot.has_value() && !player.has_value()) {
    publishedEmptySceneView = true;
    lastPublishedSceneViewSettingsRevision = settingsRevision;
  } else {
    publishedEmptySceneView = false;
  }
  const bool hasSnap = snapshot.has_value();
  const uint64_t snapSerial = hasSnap ? snapshot->Serial : 0U;
  const std::optional<uint16_t> snapSceneId = hasSnap ? snapshot->SceneId : std::nullopt;
  if (hasSubmittedSceneViewState &&
      lastPublishedSceneViewSettingsRevision == settingsRevision &&
      lastSubmittedHasSnapshot == hasSnap &&
      lastSubmittedSnapshotSerial == snapSerial &&
      lastSubmittedSceneId == snapSceneId &&
      lastSubmittedEnvironmentTime == environmentTime &&
      lastSubmittedPlayer == player) {
    return;
  }
  hasSubmittedSceneViewState = true;
  lastPublishedSceneViewSettingsRevision = settingsRevision;
  lastSubmittedHasSnapshot = hasSnap;
  lastSubmittedSnapshotSerial = snapSerial;
  lastSubmittedSceneId = snapSceneId;
  lastSubmittedEnvironmentTime = environmentTime;
  lastSubmittedPlayer = player;
#endif
  const bool freeCamera = false;
  renderStream.Submit([&, snapshot, environmentTime, player, freeCamera] {
  Fast::GlPerf::SectionScope perfScene(Fast::GlPerf::Section::SceneEnv);
  if (frameSpikesEnabled && snapshot && snapshot->SceneId.has_value()) {
    // Scene change (warp, door, loading): logs/spikes.txt ctx=load.
    const uint32_t scene = *snapshot->SceneId;
    if (spikeLastScene.has_value() && *spikeLastScene != scene)
      spikeSceneChangePresent = spikePresents;
    spikeLastScene = scene;
  }
  sceneEnvironment->ObserveScene(snapshot ? snapshot->SceneId : std::nullopt,
      environmentTime.value_or(Sm3dlNativeGame::SceneEnvironmentTime{}), player);
  sceneEnvironment->PollProfileFiles();
  const auto shadowSettings = Fast::Sm3dl::GraphicsSettingsRuntime::Instance().SnapshotForRendering();
  picaCompositionTracker.SetRoomShadowShellsEnabled(
      shadowSettings.Environment.CasterFaces == Fast::Renderer3ds::ShadowCasterFaces::InteriorShells &&
      shadowSettings.Value.Effects.DirectionalShadows.Mode == Fast::Sm3dl::DirectionalShadowMode::VirtualShadowMaps);
  sceneEnvironment->PublishLightGizmo(
      snapshot && snapshot->CameraAvailable ? std::optional(snapshot->Eye) : std::nullopt, freeCamera);
  if (!snapshot.has_value() ||
      snapshot->Serial == lastPublishedSceneViewSerial) {
    return;
  }
  const Fast::Sm3dl::TitleSceneViewSubmission view{
      snapshot->GuestFunction,
      snapshot->GuestReturnAddress,
      snapshot->Left,
      snapshot->Right,
      snapshot->Bottom,
      snapshot->Top,
      snapshot->NearPlane,
      snapshot->FarPlane,
      snapshot->Eye,
      snapshot->At,
      snapshot->CameraAvailable,
      // Rooms share their scene's coordinates; another scene is another world.
      snapshot->SceneId.has_value() ? uint64_t{*snapshot->SceneId} + 1U : 0U,
  };
  if (titleRenderBackend != nullptr &&
      titleRenderBackend->PublishSceneView(view)) {
    lastPublishedSceneViewSerial = snapshot->Serial;
    ++publishedSceneViewCount;
  }
  });
}

// Guest memory and guest interrupts belong to the guest. The renderer
// reaches them only from a command the guest waits for (inline or Run);
// anything else would race the running guest, so it fails instead.
void NativeA32WindowSession::RequireStoppedGuest() {
  if (renderStream.InCommand() && !renderStream.InSynchronousCommand()) {
    throw std::runtime_error(
        "renderer reached guest state while the guest was running");
  }
}

std::vector<Fast::Renderer3ds::PicaTextureCopyReference> NativeA32WindowSession::CollectGuestCopyReferences() {
  auto &submissionQueue = *submissionQueueStorage;
  std::vector<Fast::Renderer3ds::PicaTextureCopyReference> references;
  submissionQueue.CollectLiveCopyReferences(references);
  for (const auto& draw : submissionQueue.PendingDraws()) {
    for (const auto& resource : draw.Resources) {
      references.insert(references.end(), resource.CopyReferences.begin(),
                        resource.CopyReferences.end());
    }
  }
  for (const auto& plan : picaPresentationScheduler.PendingDraws()) {
    Sm3dlNativeGame::CollectSm3dlPicaPlanCopyReferences(plan, references);
  }
  return references;
}

void NativeA32WindowSession::PinGpuCopyResources(const Sm3dlNativeGame::Sm3dlPicaVisualFrameViewSample& sample) {
  Fast::GlPerf::SectionScope perfPin(Fast::GlPerf::Section::PinCopy);
  auto &api = *apiPointer;
  pinnedCopyReferences = guestCopyReferences;
  if (previousVisualFrame) {
    Sm3dlNativeGame::CollectSm3dlPicaFrameCopyReferences(
        *previousVisualFrame, pinnedCopyReferences);
  }
  if (latestVisualFrame) {
    Sm3dlNativeGame::CollectSm3dlPicaFrameCopyReferences(
        *latestVisualFrame, pinnedCopyReferences);
  }
  // The active sample may already have left the accumulator, or may be
  // the new frame before it replaces latestVisualFrame.
  for (const auto& draw : sample.Draws) {
    if (draw.BasePlan != nullptr) {
      Sm3dlNativeGame::CollectSm3dlPicaPlanCopyReferences(
          *draw.BasePlan, pinnedCopyReferences);
    }
  }
  if (!api.SetPinnedPicaTextureCopies(pinnedCopyReferences, &renderError)) {
    throw std::runtime_error("native PICA copy retention failed: " + renderError);
  }
}

bool NativeA32WindowSession::FlushNativeDependencies() {
  auto &api = *apiPointer;
  // The accumulator is guest-owned, so whether there is dependency work is
  // known here; only real work waits for the renderer.
  if (!picaPresentationScheduler.ViewDependencyWork(dependencySampleScratch))
    return false;
  // Synchronous: raw copies read and write guest memory and signal PPF
  // while the guest waits.
  bool flushed = false;
  renderStream.Run([&] {
    // Without an acquired image the flush waits; PPF arrives later, as it
    // may on hardware.
    if (rendererFrameSkipped) return;
    // Deferred placeholders this flush executes are built now (the guest
    // waits here anyway); the render worker is idle inside Run.
    uint64_t lastDependencyDraw = 0U;
    for (const auto& draw : dependencySampleScratch.Draws) {
      if (draw.BasePlan != nullptr)
        lastDependencyDraw = std::max(lastDependencyDraw, draw.BasePlan->SubmissionId);
    }
    if (!picaPresentationScheduler.ResolveDeferredDraws(
            lastDependencyDraw,
            [&](Sm3dlNativeGame::Sm3dlPicaVulkanDrawPlan& plan) {
              return Sm3dlNativeGame::ResolveSm3dlPicaDeferredDrawPlan(plan, &renderError);
            })) {
      throw std::runtime_error(renderError);
    }
    guestCopyReferences = CollectGuestCopyReferences();
    PinGpuCopyResources(dependencySampleScratch);
    if (!picaPresentationScheduler.Execute(
            api, dependencySampleScratch, kNativeDependencyRenderTargetNamespace,
            Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::DependencyFlush,
            false, &renderError)) {
      throw std::runtime_error("native PICA dependency flush failed: " + renderError);
    }
    flushed = true;
  });
  return flushed;
}

void NativeA32WindowSession::ExecuteVisualSample(const Sm3dlNativeGame::Sm3dlPicaVisualFrameViewSample &sample, Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind kind, bool present, const Fast::Sm3dl::NativeFrameTemporalSample& temporalSample, uint64_t renderTargetNamespace) {
  auto &api = *apiPointer;
  // Leaving the game: a command already running (a new frame followed by its
  // interpolated sample, a repeated sample of the previous frame) draws
  // nothing more once the exit has begun.
  if (renderStream.ShutdownRequested()) return;
  Fast::GlPerf::SectionScope perfVisual(Fast::GlPerf::Section::VisualSample);
  const auto started = FastClockNow();
  (void)api.PublishPicaFrameTemporalSample(temporalSample);
  // Only displayed samples advance the grass colliders: the authoritative
  // replay of a new frame is not shown, and taking it as the previous position
  // gave the next displayed sample a backward sweep.
  if (present) Fast::Sm3dl::GrassInteractionBridge::Instance().SelectSample(temporalSample);
  PinGpuCopyResources(sample);
  // config/gpu_timing: step/interp frame and canonical (hidden) draws.
  // A new guest frame is every kind but the repeated (in-between) sample:
  // with interpolation the step frame presents an InterpolatedFrame (the
  // delayed sample at alpha 0), and the native replay may be skipped, so
  // counting only NativeFrame/CurrentFrame classified every step as interp.
  Fast::GlPerf::SampleScope perfSample(
      kind != Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::RepeatedFrame,
      present);
  bool executed;
  {
    Fast::GlPerf::SectionScope perfExecute(Fast::GlPerf::Section::Execute);
    executed = picaPresentationScheduler.Execute(
        api, sample, renderTargetNamespace, kind, present, &renderError);
  }
  if (!executed) {
    throw std::runtime_error(
        "native PICA scheduled presentation failed: " + renderError);
  }
  const double elapsed = FastSecondsSince(started);
  if (present) {
    capturedTemporalSample = temporalSample;
    lastPresentedVisual.emplace(sample.TopTransfer, renderTargetNamespace);
    ApplyPresentRect(lastPresentedVisual->first, {});
  }
  rendererTiming->PicaBackendSeconds += elapsed;
  rendererTiming->VisualReplaySeconds += elapsed;
}

} // namespace Sm3dlA32Window
