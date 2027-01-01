// Native A32 window session: visual presentation, single-screen / dual-screen
// display transfers, native scene publishing, and GPU copy pinning (extracted
// from sm3dl_native_a32_window_frame.cpp).
#include "sm3dl_native_a32_window_frame_shared.h"
#include "sm3dl_native_gpu_frame_timer.h"
#include "sm3dl_native_a32_ctr_host.h"
#include "sm3dl_native_a32_window_session.h"
#include "sm3dl_native_pica_cpu_framebuffer.h"
#include "sm3dl_native_pica_framebuffer_transfer.h"
#include "sm3dl_native_input_frame_delay.h"
#include "sm3dl_native_room_shadow_shell.h"
#include "sm3dl_hang_watchdog.h"
#include "sm3dl_fps_counter.h"
#include "sm3dl_native_settings_menu_runtime.h"
#include "sm3dl_switch_cpu_boost.h"
#include "starboard_title_hooks.h"
#include "fast/renderer/compatibility_combiner.h"
#include "fast/renderer3ds/pica_surface_debug.h"
#include "fast/backends/gfx_deko3d.h"
#include "fast/backends/gfx_deko3d_pica_plan.h"
#include "fast/backends/gfx_pica_raw_texture_copy.h"
#include "fast/backends/gl_frame_profiler.h"
#include "fast/backends/gl_pica_dynamic_scale.h"
#include "fast/sm3dl/pica_texture_predecode.h"
#include "sm3dl/renderer/azahar_texture_pack.h"
#include "sm3dl/renderer/ui_presentation_layout.h"
#include <imgui.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <string_view>
#if defined(__SWITCH__)
#include <switch.h>
#endif

namespace Sm3dlA32Window {

namespace {
thread_local PairedPictureHeadroom gLastPairedPictureHeadroom{};
thread_local Sm3dlNativeGame::SpikeRefreshCounter gHeadroomRefreshCounter{};
thread_local uint64_t gHeadroomPrevVsyncResets = 0U;
thread_local bool gHeadroomHasVsyncResets = false;
#if defined(__SWITCH__)
thread_local Sm3dlNativeGame::SwapchainBacklogDrainTracker gSwapchainBacklogDrainTracker{};
#endif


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

// config/skip_bottom_screen (desktop SM3DL_SKIP_BOTTOM_SCREEN): default ON
// ("auto"), skipping hidden 240x320 lower-screen passes when the Switch display
// does not present the 3DS lower framebuffer. Write "0", "off", or "false" to
// disable as a kill-switch.
bool SkipBottomScreenConfigured() {
  static const bool configured = [] {
#if defined(__SWITCH__)
    std::ifstream file(
        StarboardCtr::GetTitleHooks().Identity.SwitchConfigPath(
            "skip_bottom_screen"));
    if (!file) return true;
    std::string word;
    if (!(file >> word)) return true;
    return word != "0" && word != "off" && word != "OFF" &&
           word != "false" && word != "FALSE";
#else
    const char *value = std::getenv("SM3DL_SKIP_BOTTOM_SCREEN");
    if (value == nullptr) return true;
    const std::string_view word(value);
    return word != "0" && word != "off" && word != "OFF" &&
           word != "false" && word != "FALSE";
#endif
  }();
  return configured;
}
}  // namespace

PairedPictureHeadroom &LastPairedPictureHeadroom() noexcept {
  return gLastPairedPictureHeadroom;
}

#if defined(__SWITCH__)
Sm3dlNativeGame::SwapchainBacklogDrainTracker &ThreadSwapchainBacklogDrainTracker() noexcept {
  return gSwapchainBacklogDrainTracker;
}
#endif

void PushPresentedTimestampNow() noexcept { gPresentedTimestamps.PushNow(); }
void DrainPresentedTimestamps(Sm3dlNativeGame::FpsCounter &counter) noexcept {
  gPresentedTimestamps.Drain(counter);
}
void ClearPresentedTimestamps() noexcept { gPresentedTimestamps.Clear(); }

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
  const uint32_t emptyLowerStreak =
      widescreenFilter.has_value() ? widescreenFilter->EmptyLowerTransferStreak() : 0U;
  const uint32_t bootEmptyFadeThreshold =
      Sm3dlNativeGame::CtrOverlayEmptyFadeThreshold(titleProfile.OverlayBootLayout.Anchor);
  const uint32_t autoModalEmptyFadeThreshold =
      out.AutoModeRule != nullptr
          ? Sm3dlNativeGame::CtrOverlayEmptyFadeThreshold(
                out.AutoModeRule->ModalLayout.Anchor)
          : 2U;
  const bool autoOrBootEmptyFade =
      widescreenFilter.has_value() &&
      widescreenFilter->SawNonEmptyLowerTransfer() &&
      ((out.BootPhase && !tabs.IsCenteredModalOpen() &&
        emptyLowerStreak >= bootEmptyFadeThreshold) ||
       (tabs.AutoModalOpenedOverlay && tabs.ActiveTab == 0U &&
        emptyLowerStreak >= autoModalEmptyFadeThreshold));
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
  const bool autoCornerSuppressedByFade =
      out.AutoModeRule != nullptr &&
      out.AutoModeRule->CoexistsWithLowerHud &&
      widescreenFilter.has_value() &&
      (widescreenFilter->UpperOpaqueFullscreenFadeActive() ||
       widescreenFilter->LowerHudSuppressed());
  out.AutoCornerCardActive =
      titleProfile.BottomScreenPictureInPicture &&
      !out.ModalOpen && !hideHudNow && !autoCornerSuppressedByFade &&
      autoCornerRuleActive;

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


// Presents the host frame: selects the top-screen transfer and replays the visual frame or its samples.
// Render thread. The transition between the two newest game frames is
// prepared and continuous: an in-between picture can be sampled from it.
bool NativeA32WindowSession::InBetweenVisualSampleReady() const {
  if (!visualInterpolationEnabled || latestVisualFrame == nullptr ||
      prePreparedStep.Frame != nullptr) {
    return false;
  }
  if (droppedInterpolationOnLatestStep) {
    return lastPresentedVisual.has_value();
  }
  return latestVisualTransitionContinuous &&
         previousVisualFrame != nullptr &&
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
  const bool transitionAvailable =
      !droppedInterpolationOnLatestStep &&
      previousVisualFrame != nullptr &&
      latestVisualFrame != nullptr &&
      preparedVisualTransition.Ready();
  // Paced: the in-between frame at full or reduced resolution, or
  // dropped (the step image again) when the pair would not fit.
  // config/fps60_mode: at the locked 30 every in-between frame is
  // dropped (the step image again); otherwise the per-frame
  // governor (which drops single frames only in legacy).
  // The level was decided once for the pair by its step frame
  // (InterpolationPacingGovernor::DecidePair), so the step picture and this
  // one agree; a frame without a step decision decides for itself.
  auto level = interpolationPacing.DecideInBetween(
      cadenceGovernor.DropsInBetween());
  if (!transitionAvailable) {
    level = Sm3dlNativeGame::InterpolatedSampleLevel::Dropped;
  }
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
    } else if (transitionAvailable) {
      level = Sm3dlNativeGame::InterpolatedSampleLevel::Full;
    }
  }
  if (!presentedVisualSample && transitionAvailable) {
    const float sampleAlpha =
        visualSampleCadence.Resolve(
            false, visualInterpolationAlpha);
    const bool usesSampleScratch =
        !preparedVisualTransition.SampleViewsWholeFrame(sampleAlpha);
    SampleScratchUseGuard sampleScratchGuard{this};
    sampleScratchGuard.AcquireForWrite(usesSampleScratch);
    auto &sample = usesSampleScratch ? visualFrameSampleScratch
                                     : visualFrameStepViewScratch;
    if (preparedVisualTransition.Sample(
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
      sampleScratchGuard.Release();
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
    double presentationElapsedSeconds, uint64_t spikeGuestFrame,
    const std::function<void()> &pairedGuiReplay) {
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
  lastDependencyFlushNamespace = 0U;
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
    // Replay the step picture's lower-screen PiP/minimap/modal overlay(s)
    // before replaying ImGui chrome so paired 60 FPS in-between frames never
    // show an empty minimap or modal frame.
    if (presented) {
      const bool hideCornerForSettings =
          settingsMenuOpenForRender.load(std::memory_order_acquire);
      for (const auto &bottomPresent : lastStepBottomPresents) {
        if (hideCornerForSettings &&
            (bottomPresent.Mode ==
                 Sm3dl::Renderer::PicaPresentationMode::PictureInPicture ||
             bottomPresent.Mode ==
                 Sm3dl::Renderer::PicaPresentationMode::PictureInPictureTopRight)) {
          continue;
        }
        if (picaPresentationScheduler.HasSnapshot(bottomPresent.Selection,
                                                  bottomPresent.Namespace)) {
          if (!picaPresentationScheduler.PresentExisting(
                  api, bottomPresent.Selection, bottomPresent.Namespace,
                  &renderError, bottomPresent.Mode)) {
            throw std::runtime_error(
                "native lower-screen paired scanout failed: " + renderError);
          }
        }
      }
    }
    // Fresh paired in-between native overlay pass (at seconds + 1/60,
    // visualAlpha = 0.5) merged with step foreground chrome when active,
    // otherwise replay the step picture's deferred ImGui overlay.
    if (pairedGuiReplay) {
      pairedGuiReplay();
    } else {
      Fast::ReplayDeferredGui();
    }
    renderFrameCpuMs += FastSecondsSince(started) * 1000.0;
    if (reducedRefused != 0U) {
      std::lock_guard lock(interpolationPerfMutex);
      interpolationPerf.ReducedRefused += reducedRefused;
    }
  }
  const uint32_t screenshotsBefore = screenshotState.WrittenCount;
  MaybeWriteFramebufferScreenshot(
      hostArgs, api, width, height, static_cast<uint32_t>(presentationSerial),
      screenshotState,
      capturedTemporalSample ? &*capturedTemporalSample : nullptr);
  if (screenshotState.WrittenCount != screenshotsBefore) {
    screenshotDrsGraceFrames = 4U;
  }
  capturedTemporalSample.reset();
  const uint8_t presentedKind = renderFrameKind;
  FinishRenderFrameCost();
  UpdateSwitchHandheldClocks(handheldClockLastDocked);
#if defined(__SWITCH__)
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
      if (gSwapchainBacklogDrainTracker.Observe(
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
  lastSwapMs = pairedSwapMs;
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
  ObservePresentCadence(presentedKind, pacerWaitMs);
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
  gLastPairedPictureHeadroom.GpuMs = spikeGpuMs;
  gLastPairedPictureHeadroom.PeriodMs = pairedPeriodMs;
  ObserveFrameSpike(presentedKind, false, pacerWaitMs,
                    spikeGuestFrame, false);
  // Advance HD Rumble after present timing/cadence telemetry so Horizon HID
  // IPC never skews paired-picture dt_ms or stalls scanout accounting.
  StarboardCtr::HdRumble::TickHostFrame(1.0F / 60.0F);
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
        Sm3dlNativeGame::SettingsMenuRuntime::HideHudOn() ||
            titleOverlayLastResult.HideHud);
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
        (titleNativeOverlay.Enabled() && titleNativeOverlay.NeedsLowerScreen &&
         (titleNativeOverlay.Visible == nullptr || titleNativeOverlay.Visible()));
    const bool lowerOverlayPrewarm =
        bottomScreenBootMenuReadyFrames > 0U ||
        (widescreenFilterStorage.has_value() && widescreenFilterStorage->LowerAutoModalPending());
    const bool settingsMenuOpenNow =
        Sm3dlNativeGame::SettingsMenuRuntime::IsOpen();
    settingsMenuOpenForRender.store(settingsMenuOpenNow,
                                    std::memory_order_release);
    const bool presentCornerNow =
        ovPresent.CornerVisible && !settingsMenuOpenNow;
    const bool bottomDisplayNeeded =
        ovPresent.ModalOpen || presentCornerNow || titleOverlayWantsLowerScreen ||
        lowerOverlayPrewarm;
    // Skip hidden 240x320 lower-screen passes only when the lower screen is
    // genuinely absent from every Switch display path (no modal/split/overlay,
    // no corner PiP/minimap, no title overlay region/Fresh/Held lower picture,
    // no boot/auto-modal prewarm, no boot phase, and no active touch cursor).
    const bool skipBottomScreenNow =
        SkipBottomScreenConfigured() &&
        !bottomDisplayNeeded &&
        !ovPresent.CornerVisible &&
        !ovPresent.BootPhase &&
        !bottomScreenCursorActive;
    const bool skipUnframedSwitchModalFrame =
        ovPresent.ModalOpen &&
        titleProfile.OverlayStyledModalChrome &&
        !guiFrameActiveThisFrame;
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
    if (!ovPresent.AutoModalActive) {
      autoModalSnapshotLatched = false;
      autoModalSnapshotWaitFrames = 0U;
    } else if (!autoModalSnapshotLatched) {
      if (!bottomFramebuffer.has_value()) {
        autoModalSnapshotLatched = true;
      } else {
        const auto selectedBottomGate = findBottomTransfer();
        if (selectedBottomGate != displayTransfersByOutput.end()) {
          const uint32_t bottomPhys =
              selectedBottomGate->second.OutputPhysicalAddress;
          const bool outputFresh =
              picaPresentationScheduler.HasFreshNonPrimaryOutput(bottomPhys);
          const uint32_t freshCount =
              picaPresentationScheduler.FreshNonPrimaryTransferCount();
          if (outputFresh &&
              (freshCount >= 3U || autoModalSnapshotWaitFrames >= 4U)) {
            autoModalSnapshotLatched = true;
          } else if (autoModalSnapshotWaitFrames < 255U) {
            ++autoModalSnapshotWaitFrames;
          }
        }
      }
    }
    const bool presentModalNow =
        ovPresent.ModalOpen && !skipUnframedSwitchModalFrame &&
        (!ovPresent.AutoModalActive || autoModalSnapshotLatched);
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
    const auto *modalCropSpecPresent =
        (presentModalNow && ovPresent.AutoModalActive &&
         ovPresent.AutoModeRule != nullptr &&
         ovPresent.AutoModeRule->CardSpec.HasCrop())
            ? &ovPresent.AutoModeRule->CardSpec
            : nullptr;
    if (presentModalNow) {
      const bool sidePanelDockedPresent =
          widescreenFilterStorage.has_value() && widescreenFilterStorage->UpperModalPanelActive();
      const auto activeLayoutPresent =
          Sm3dlNativeGame::ResolveActiveOverlayLayout(
              titleProfile, bottomScreenOverlayTabs, ovPresent.BootPhase,
              ovPresent.AutoModeRule, sidePanelDockedPresent);
      const float modalLogicalW =
          modalCropSpecPresent != nullptr
              ? static_cast<float>(modalCropSpecPresent->CropRight -
                                   modalCropSpecPresent->CropLeft)
              : 320.0F;
      const float modalLogicalH =
          modalCropSpecPresent != nullptr
              ? static_cast<float>(modalCropSpecPresent->CropBottom -
                                   modalCropSpecPresent->CropTop)
              : 240.0F;
      splitPresent = ::Sm3dl::Renderer::PlaceUiOverlayLayout(
          guestFrameBeginWidth, guestFrameBeginHeight,
          modalLogicalW, modalLogicalH, upperLogicalW, upperLogicalH,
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
    bool clearedStepBottomPresents = false;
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
        holdPreservedTopAfterSavestateLoad = false;
        // Guest side: transfer selection, frame completion and the
        // guest-memory reads the renderer needs. The rest runs as one
        // render command, in renderer order.
        auto topSelection = selected->second;
        const uint32_t rawTopOffset =
            matchedTopAddress >= topSelection.Transfer.OutputAddress
                ? (matchedTopAddress - topSelection.Transfer.OutputAddress)
                : 0U;
        const uint32_t excludeTopAddress =
            (topFramebuffer->AddressRight != 0U &&
             topFramebuffer->AddressRight != topFramebuffer->AddressLeft)
                ? ((matchedTopAddress == topFramebuffer->AddressLeft)
                       ? topFramebuffer->AddressRight
                       : topFramebuffer->AddressLeft)
                : 0U;
        Sm3dlNativeGame::ApplySm3dlFramebufferScanoutCrop(
            topSelection, matchedTopAddress, 240U, 400U);
        const bool candidateTopWithheld =
            widescreenFilterStorage.has_value() &&
            widescreenFilterStorage->HasWithheldUpperTransferFor(matchedTopAddress);
        auto resolvedTop = Sm3dlNativeGame::ResolveMonotonicTopTransferSelection(
            displayTransfersByOutput, matchedTopAddress, topSelection,
            candidateTopWithheld, picaPresentationScheduler.PendingDrawCount(),
            lastSelectedTopTransferCompletionId, lastSelectedTopTransfer,
            topDisplayOutputs, excludeTopAddress, rawTopOffset);
        topSelection = std::move(resolvedTop.Selection);
        std::shared_ptr<Sm3dlNativeGame::Sm3dlPicaVisualFrame>
            completedFrame;
        // Guest frames completed before the selected one while the host
        // fell behind: canonical work and interpolation history only.
        std::shared_ptr<std::vector<Sm3dlNativeGame::Sm3dlPicaVisualFrame>>
            supersededFrames;
        std::vector<Fast::Sm3dl::GrassInteractor> frameActors;
        if (resolvedTop.ShouldFinishFrame) {
          lastSelectedTopTransferCompletionId =
              topSelection.CompletionId;
          lastSelectedTopTransfer = topSelection;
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
#if defined(__SWITCH__)
            // Drop boot FastLoad's 76.8 MHz GPU throttle immediately on the
            // first completed visual frame (even if it has <= 8 draws) so early
            // title frames render at full docked 768 MHz without DRS drops.
            Sm3dlNativeGame::EndSwitchBootFastLoad();
#endif
            hostFrameCompletedStep = true;
            if (const auto &ov = StarboardCtr::GetTitleHooks().NativeOverlay;
                ov.OnVisualFrameCommitted != nullptr) {
              ov.OnVisualFrameCommitted(guestInterpolationEnabled);
            }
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
        if (completedFrame != nullptr) {
          const uint64_t expectedPrevSeq = lastSubmittedPrePrepareSeq;
          lastSubmittedPrePrepareSeq = completedFrame->Sequence;
          if (supersededFrames == nullptr && guestInterpolationEnabled) {
            PublishPendingPrePrepare(completedFrame, expectedPrevSeq);
          } else {
            PublishPendingPrePrepare(nullptr, 0U);
          }
        } else if (supersededFrames != nullptr || !guestInterpolationEnabled) {
          PublishPendingPrePrepare(nullptr, 0U);
        }
        const bool livePreviewMenuPaused =
            Sm3dlNativeGame::SettingsMenuRuntime::IsOpen() &&
            Sm3dlNativeGame::SettingsMenuRuntime::HoldsGame();
        const uint64_t liveDisplayRev =
            Sm3dlNativeGame::SettingsMenuRuntime::LiveDisplayRevision();
        const float liveHudScale =
            Sm3dlNativeGame::SettingsMenuRuntime::HudScale();
        const bool liveHideHud =
            Sm3dlNativeGame::SettingsMenuRuntime::HideHudOn() ||
            titleOverlayLastResult.HideHud;
        clearedStepBottomPresents = true;
        renderStream.Submit([&, topSelection, topPresentRect, completedFrame, supersededFrames,
                             frameActors,
                             bottomDisplayNeeded, holdLowerPicture, skipBottomScreenNow,
                             livePreviewMenuPaused, liveDisplayRev, liveHudScale, liveHideHud,
                             presentationElapsedSeconds,
                             visualInterpolationAlpha, frameCount = frameCount,
                             guestReferences =
                                 CollectGuestCopyReferences()] {
        if (rendererFrameSkipped) return;
        lastStepPrePrepareWaitMs = 0.0;
        picaPresentationScheduler.SetBottomDisplayTransferNeeded(
            bottomDisplayNeeded);
        picaPresentationScheduler.SetBottomDisplayHeld(holdLowerPicture);
        picaPresentationScheduler.SetSkipBottomScreen(skipBottomScreenNow);
        gLastStepTopPresentRect = topPresentRect;
        lastStepBottomPresents.clear();
        ScopedTopPresentRect topRectScope(topPresentRect);
        struct RenderCost {
          double &Total;
          const double &PrePrepareWaitMs;
          FastClockStamp Start = FastClockNow();
          ~RenderCost() {
            const double elapsedMs = FastSecondsSince(Start) * 1000.0;
            Total += Sm3dlNativeGame::NativeRenderThreadBusyMs(
                elapsedMs, PrePrepareWaitMs);
          }
        } renderCost{renderFrameCpuMs, lastStepPrePrepareWaitMs};
        GpuFrameTimer().BeginFrame();
        EnsureInterpolationPacing();
        // A new step decides its pair's in-between level now, once: the
        // step picture (half-way sample or direct frame) and the in-between
        // picture that follows then always agree.
        if (completedFrame != nullptr && visualInterpolationEnabled) {
          (void)interpolationPacing.DecidePair(
              cadenceGovernor.DropsInBetween());
        }
        const bool dropInBetweenThisStep =
            visualInterpolationEnabled &&
            Sm3dlNativeGame::ShouldBypassInterpolationStepPrepare(
                cadenceGovernor.DropsInBetween() &&
                    !interpolationPacing.PairDecision().has_value(),
                interpolationPacing.NextInBetweenWillDrop());
        if (completedFrame != nullptr && visualInterpolationEnabled) {
          interpolationBypassForPrePrepare.store(dropInBetweenThisStep,
                                                 std::memory_order_release);
        }
        PrePreparedStepState activePrePrep{};
        SampleScratchUseGuard stepSampleScratchGuard{this};
        bool prePrepHit = false;
        if (asyncPrePrepareThread.joinable()) {
          const bool allowConsume =
              !dropInBetweenThisStep &&
              completedFrame != nullptr &&
              supersededFrames == nullptr &&
              visualInterpolationEnabled &&
              latestVisualFrame != nullptr;
          prePrepHit = ConsumeAsyncPrePreparedStep(
              completedFrame, allowConsume, activePrePrep);
          if (prePrepHit && activePrePrep.Sampled) {
            stepSampleScratchGuard.Adopt();
          }
        } else {
          prePrepHit =
              !dropInBetweenThisStep &&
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
              if (!dropInBetweenThisStep) {
                ++prePreparePolicy.Stats.DiscardedMismatch;
              }
              preparedVisualTransition.Reset();
              prePreparedStep = {};
            }
            // Consume any unpicked pending slot for this frame so the next
            // in-between pacer wait never pre-prepares an already-drawn step.
            std::lock_guard lock(prePrepareMutex);
            if (pendingPrePrepareFrame != nullptr &&
                pendingPrePrepareFrame->Sequence <= completedFrame->Sequence) {
              pendingPrePrepareFrame.reset();
              pendingPrePrepareExpectedPrevSeq = 0U;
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
          const auto frameHasUncapturedRawCopy =
              [&](const Sm3dlNativeGame::Sm3dlPicaVisualFrame &frame) {
                return picaPresentationScheduler.HasUncapturedRawCopy(
                    frame.DisplayTransfers, presentationRenderTargetNamespace);
              };
          if (completedFrame != nullptr && supersededFrames != nullptr) {
            bool executedSupersededInPresentation = false;
            for (auto &superseded : *supersededFrames) {
              if (skipNativeReplay) {
                if (frameHasUncapturedRawCopy(superseded)) {
                  auto &sample = visualFrameStepViewScratch;
                  const bool skipSupersededPrefix =
                      superseded.HasDependencyPrefixInNamespace(
                          presentationRenderTargetNamespace) ||
                      (superseded.DependencyExecutedThroughDraw.has_value() &&
                       superseded.DependencyExecutedNamespace == 0U &&
                       lastDependencyFlushNamespace ==
                           presentationRenderTargetNamespace);
                  if (Sm3dlNativeGame::ViewSm3dlPicaVisualFrame(
                          superseded, sample, skipSupersededPrefix)) {
                    const auto temporalSample =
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
                            CurrentFrame,
                        false, temporalSample,
                        presentationRenderTargetNamespace);
                    executedSupersededInPresentation = true;
                  }
                } else {
                  ++nativeReplaysSkippedThisFrame;
                }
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
            if (executedSupersededInPresentation) {
              picaPresentationScheduler.ClearExecutedDraws(
                  presentationRenderTargetNamespace);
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
            // If FlushNativeDependencies already drew this frame's prefix into
            // presentationRenderTargetNamespace, keep the same scale for its suffix.
            const bool dependencyPrefixInPresentation =
                skipNativeReplay &&
                (currentVisualFrame->HasDependencyPrefixInNamespace(
                     presentationRenderTargetNamespace) ||
                 (!visualInterpolationEnabled &&
                  currentVisualFrame->DependencyExecutedThroughDraw
                       .has_value() &&
                  currentVisualFrame->DependencyExecutedNamespace == 0U &&
                  lastDependencyFlushNamespace ==
                      presentationRenderTargetNamespace));
            const bool splitDependencyPrefixInPresentation =
                dependencyPrefixInPresentation &&
                currentVisualFrame->DependencyExecutedThroughDraw.has_value();
            if (!splitDependencyPrefixInPresentation) {
              Fast::PicaGlDynamicScale::gState.Requested =
                  dynamicResolutionActive ? dynamicResolution.Scale() : 0.0F;
              // tour19: the scale applies at this frame's colour clear or, if
              // none comes, at its first draw into the target.
              ++Fast::PicaGlDynamicScale::gState.FrameSerial;
            }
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
                      *currentVisualFrame, sample, dependencyPrefixInPresentation)) {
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
              droppedInterpolationOnLatestStep = false;
              interpolationBypassForPrePrepare.store(false,
                                                     std::memory_order_release);
            } else {
              // Retire S-2 before ExecuteVisualSample so PinGpuCopyResources
              // does not keep the superseded frame's raw-copy surfaces pinned
              // while this step allocates new ones.
              if (latestVisualFrame != nullptr && previousVisualFrame != nullptr) {
                retiredVisualFrame = std::move(previousVisualFrame);
              }
              bool resynchronizeVisualNamespace =
                  latestVisualFrame == nullptr || dropInBetweenThisStep;
              bool publishedAsyncLatestEarly = false;
              if (dropInBetweenThisStep) {
                latestVisualTransitionContinuous = false;
                droppedInterpolationOnLatestStep = true;
              } else {
                droppedInterpolationOnLatestStep = false;
              }
              if (!dropInBetweenThisStep && latestVisualFrame != nullptr) {
                if (!prePrepHit &&
                    asyncPreparedTransition.TemporalHistoryEpoch() >
                        preparedVisualTransition.TemporalHistoryEpoch()) {
                  preparedVisualTransition.SyncTemporalHistoryFrom(
                      asyncPreparedTransition);
                }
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
                if (viewsWholeFrame) {
                  stepSampleScratchGuard.Release();
                } else if (!preSampleHit) {
                  stepSampleScratchGuard.AcquireForWrite(true);
                }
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
                  totals.SkippedSkinned += unmatched.SkippedSkinned;
                  totals.SkippedBlink += unmatched.SkippedBlink;
                  totals.SkippedStencilTest += unmatched.SkippedStencilTest;
                  totals.SkippedNoLayout += unmatched.SkippedNoLayout;
                  totals.SkippedNonWorld += unmatched.SkippedNonWorld;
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
                  // currentVisualFrame is resolved/immutable and
                  // preparedVisualTransition is finalized for this step: publish
                  // it now so StepPrePrepare overlaps Frame N+1 with Core-2 draw
                  // submission of Frame N instead of stalling on stale N-1.
                  PublishAsyncLatestFrame(currentVisualFrame);
                  publishedAsyncLatestEarly = true;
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
                  stepSampleScratchGuard.Release();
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
                  stepSampleScratchGuard.Release();
                  resynchronizeVisualNamespace = true;
                }
              }
              if (resynchronizeVisualNamespace &&
                  skipNativeReplay && latestVisualFrame != nullptr &&
                  frameHasUncapturedRawCopy(*latestVisualFrame) &&
                  Sm3dlNativeGame::ViewSm3dlPicaVisualFrame(
                      *latestVisualFrame, sample, false)) {
                const auto priorTemporalSample =
                    Fast::Sm3dl::BuildNativeFrameTemporalSample(
                        frameCompositionPolicy,
                        Fast::Sm3dl::NativeFrameTemporalSampleKind::
                            Authoritative,
                        latestVisualFrame->Sequence,
                        latestVisualFrame->Sequence, visualContinuityEpoch,
                        1.0F, static_cast<float>(presentationElapsedSeconds));
                ExecuteVisualSample(
                    sample,
                    Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::
                        CurrentFrame,
                    false, priorTemporalSample,
                    presentationRenderTargetNamespace);
              }
              if (resynchronizeVisualNamespace &&
                  Sm3dlNativeGame::ViewSm3dlPicaVisualFrame(
                      *currentVisualFrame, sample,
                      skipNativeReplay &&
                          currentVisualFrame->HasDependencyPrefixInNamespace(
                              presentationRenderTargetNamespace))) {
                preparedVisualTransition.Reset();
                ++visualContinuityEpoch;
                const auto temporalSample =
                    Fast::Sm3dl::BuildNativeFrameTemporalSample(
                        frameCompositionPolicy,
                        dropInBetweenThisStep
                            ? Fast::Sm3dl::NativeFrameTemporalSampleKind::
                                  Authoritative
                            : Fast::Sm3dl::NativeFrameTemporalSampleKind::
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
                if (dropInBetweenThisStep) {
                  ++visualStats.DirectFramesPresented;
                } else {
                  ++visualStats.NamespaceResyncCount;
                }
                ++visualStats.SamplesPresented;
                visualStats.SampleDrawCount += sample.Draws.size();
                presentedVisualSample = true;
              }
              if (latestVisualFrame != nullptr) {
                if (previousVisualFrame != nullptr) {
                  retiredVisualFrame = std::move(previousVisualFrame);
                }
                previousVisualFrame = std::move(latestVisualFrame);
              } else {
                latestVisualTransitionContinuous = false;
              }
              latestVisualFrame = std::move(currentVisualFrame);
              if (!publishedAsyncLatestEarly) {
                PublishAsyncLatestFrame(latestVisualFrame);
              }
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
          // A newly presented visual frame (or the prior step shown at alpha=0
          // under exact-step interpolation) may still contain hideable gameplay
          // HUD draws captured before liveHideHud took effect (e.g. on the
          // exact host frame a game-pausing overlay opens). Leave
          // lastPresentedHideHud false in that case so the first paused
          // live-preview frame strips the HUD via ViewSm3dlPicaVisualFrameForHudPreview.
          const bool presentedMayHaveHideableHud =
              Sm3dlNativeGame::Sm3dlPicaVisualFrameHasHideableHud(
                  *latestVisualFrame) ||
              (previousVisualFrame != nullptr &&
               Sm3dlNativeGame::Sm3dlPicaVisualFrameHasHideableHud(
                   *previousVisualFrame));
          lastPresentedHideHud = liveHideHud && !presentedMayHaveHideableHud;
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
          if (packStateChanged) {
            livePreviewPackPumpFrames = 1U;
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
          // Only re-render the full 3D scene behind the paused Settings menu
          // when display/HUD/pack state actually changed (never spin 3D draws
          // at 60 FPS waiting on background pack decode, which pushed paused
          // menu GPU frames to 16-26 ms on Switch hardware).
          const bool shouldReplayLivePreview =
              livePreviewSettingsChanged || packStateChanged ||
              livePreviewPackPumpFrames > 0U;
          Fast::Deko3d::SetTexturePackLivePreviewBoost(
              shouldReplayLivePreview || packAsyncInFlight);
          if (shouldReplayLivePreview) {
            if (asyncPrePrepareThread.joinable()) {
              std::unique_lock lock(prePrepareMutex);
              prePrepareDoneCv.wait(lock, [&] {
                return !asyncPrePrepareRunning || prePrepareClosed;
              });
            }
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
            !livePreviewActiveOnCurrentFrame && !livePreviewMenuPaused &&
            InBetweenVisualSampleReady()) {
          presentedVisualSample = PresentInBetweenVisualSample(
              presentationElapsedSeconds, visualInterpolationAlpha,
              reducedRefusedThisFrame);
        }
        if (!presentedVisualSample &&
            (livePreviewActiveOnCurrentFrame || livePreviewMenuPaused) &&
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
          renderFrameKind = static_cast<uint8_t>(
              Sm3dlNativeGame::RenderFrameKind::Other);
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

        const bool holdPreservedTop = holdPreservedTopAfterSavestateLoad;
        if (drainedCompletedFrame != nullptr || holdPreservedTop ||
            (cpuReadable && cpuTopHasCachedTexture)) {
          const uint32_t winWidth = guestFrameBeginWidth;
          const uint32_t winHeight = guestFrameBeginHeight;
          const bool drawCpuTop = !holdPreservedTop && cpuReadable && cpuTopHasCachedTexture;
          renderStream.Submit(
              [&, drainedCompletedFrame, drainedSupersededFrames,
               cpuRgbaUpload, drawCpuTop, holdPreservedTop, winWidth, winHeight,
               presentationElapsedSeconds,
               guestReferences = CollectGuestCopyReferences()] {
                if (rendererFrameSkipped) return;
                picaPresentationScheduler.SetSkipBottomScreen(false);
                guestCopyReferences = guestReferences;
                if (drainedCompletedFrame != nullptr) {
                  if (drainedSupersededFrames != nullptr) {
                    bool executedDrainedSupersededInPresentation = false;
                    for (auto &superseded : *drainedSupersededFrames) {
                      if (skipNativeReplay &&
                          !picaPresentationScheduler.HasUncapturedRawCopy(
                              superseded.DisplayTransfers,
                              presentationRenderTargetNamespace)) {
                        continue;
                      }
                      if (!Sm3dlNativeGame::ResolveSm3dlPicaDeferredVisualFrame(
                              superseded, &renderError)) {
                        throw std::runtime_error(renderError);
                      }
                      auto &sample = visualFrameStepViewScratch;
                      const bool skipSupersededPrefix =
                          !skipNativeReplay ||
                          superseded.HasDependencyPrefixInNamespace(
                              presentationRenderTargetNamespace) ||
                          (superseded.DependencyExecutedThroughDraw
                               .has_value() &&
                           superseded.DependencyExecutedNamespace == 0U &&
                           lastDependencyFlushNamespace ==
                               presentationRenderTargetNamespace);
                      (void)Sm3dlNativeGame::ViewSm3dlPicaVisualFrame(
                          superseded, sample, skipSupersededPrefix);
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
                          skipNativeReplay
                              ? Sm3dlNativeGame::
                                    Sm3dlPicaPresentationExecutionKind::
                                        CurrentFrame
                              : Sm3dlNativeGame::
                                    Sm3dlPicaPresentationExecutionKind::
                                        NativeFrame,
                          false, temporal,
                          skipNativeReplay
                              ? presentationRenderTargetNamespace
                              : kNativeDependencyRenderTargetNamespace);
                      if (skipNativeReplay) {
                        executedDrainedSupersededInPresentation = true;
                      }
                    }
                    if (executedDrainedSupersededInPresentation) {
                      picaPresentationScheduler.ClearExecutedDraws(
                          presentationRenderTargetNamespace);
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
                  const bool drainedPrefixInPresentation =
                      skipNativeReplay &&
                      (drainedCompletedFrame->HasDependencyPrefixInNamespace(
                           presentationRenderTargetNamespace) ||
                       (!visualInterpolationEnabled &&
                        drainedCompletedFrame->DependencyExecutedThroughDraw
                             .has_value() &&
                        drainedCompletedFrame->DependencyExecutedNamespace ==
                            0U &&
                        lastDependencyFlushNamespace ==
                            presentationRenderTargetNamespace));
                  if (Sm3dlNativeGame::ViewSm3dlPicaVisualFrame(
                          *drainedCompletedFrame, sample,
                          drainedPrefixInPresentation)) {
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

                if (holdPreservedTop) {
                  (void)api.PresentPreservedPicaScanout();
                } else if (drawCpuTop && winWidth != 0U && winHeight != 0U) {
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
    if (!clearedStepBottomPresents) {
      renderStream.Submit([&] {
        if (!rendererFrameSkipped) {
          lastStepBottomPresents.clear();
        }
      });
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
              [&, regionSelection = std::move(regionTransfer),
               allowPreservedFallback = holdPreservedTopAfterSavestateLoad,
               promoteToNewestLower = !holdLowerPicture]() mutable {
                if (rendererFrameSkipped) {
                  return;
                }
                auto executed =
                    picaPresentationScheduler.LatestSnapshotCompletion(
                        regionSelection, presentationRenderTargetNamespace);
                if (promoteToNewestLower) {
                  if (const auto latestNonPrimary =
                          picaPresentationScheduler.LatestNonPrimaryTransfer(
                              presentationRenderTargetNamespace);
                      latestNonPrimary.has_value() &&
                      latestNonPrimary->Transfer.OutputSize ==
                          regionSelection.Transfer.OutputSize &&
                      (!executed.has_value() ||
                       latestNonPrimary->CompletionId > *executed)) {
                    auto newest = *latestNonPrimary;
                    newest.ScanoutCropX = regionSelection.ScanoutCropX;
                    newest.ScanoutCropY = regionSelection.ScanoutCropY;
                    newest.ScanoutCropWidth = regionSelection.ScanoutCropWidth;
                    newest.ScanoutCropHeight = regionSelection.ScanoutCropHeight;
                    newest.ScanoutSourceX = regionSelection.ScanoutSourceX;
                    newest.ScanoutSourceY = regionSelection.ScanoutSourceY;
                    newest.ScanoutSourceWidth = regionSelection.ScanoutSourceWidth;
                    newest.ScanoutSourceHeight = regionSelection.ScanoutSourceHeight;
                    newest.PresentRectX = regionSelection.PresentRectX;
                    newest.PresentRectY = regionSelection.PresentRectY;
                    newest.PresentRectWidth = regionSelection.PresentRectWidth;
                    newest.PresentRectHeight = regionSelection.PresentRectHeight;
                    newest.PresentRoundMask = regionSelection.PresentRoundMask;
                    regionSelection = std::move(newest);
                    executed = regionSelection.CompletionId;
                  }
                }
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
                  if (!allowPreservedFallback) {
                    return;
                  }
                  regionSelection.CompletionId = 0U;
                  if (!picaPresentationScheduler.PresentPreservedExisting(
                          api, regionSelection,
                          presentationRenderTargetNamespace, &renderError,
                          Sm3dl::Renderer::PicaPresentationMode::CenteredOverlay)) {
                    throw std::runtime_error(
                        "title overlay lower-screen preserved presentation "
                        "failed: " + renderError);
                  }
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
                lastStepBottomPresents.push_back(
                    {regionSelection, presentationRenderTargetNamespace,
                     Sm3dl::Renderer::PicaPresentationMode::CenteredOverlay});
              });
        }
      }
    }

    // A dual-screen title's lower screen goes over the top one, either as a
    // modal/drawer or in a corner (ctr_title_profile.h).
    if ((presentModalNow || presentCornerNow) &&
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
          if (modalCropSpecPresent != nullptr) {
            Sm3dlNativeGame::ApplyCornerMinimapScanoutCrop(
                bottomTransfer,
                modalCropSpecPresent->CropLeft,
                modalCropSpecPresent->CropTop,
                modalCropSpecPresent->CropRight,
                modalCropSpecPresent->CropBottom);
          }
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
              // The executed visual sample can lag behind GSP's BottomFramebuffer()
              // swap on multi-buffered lower displays: never jump backwards to an
              // older swapchain slot when a newer non-primary lower transfer has
              // already executed in this namespace.
              auto executed =
                  picaPresentationScheduler.LatestSnapshotCompletion(
                      bottomSelection, presentationRenderTargetNamespace);
              if (const auto latestNonPrimary =
                      picaPresentationScheduler.LatestNonPrimaryTransfer(
                          presentationRenderTargetNamespace);
                  latestNonPrimary.has_value() &&
                  latestNonPrimary->Transfer.OutputSize ==
                      bottomSelection.Transfer.OutputSize &&
                  (!executed.has_value() ||
                   latestNonPrimary->CompletionId > *executed)) {
                auto newest = *latestNonPrimary;
                newest.ScanoutCropX = bottomSelection.ScanoutCropX;
                newest.ScanoutCropY = bottomSelection.ScanoutCropY;
                newest.ScanoutCropWidth = bottomSelection.ScanoutCropWidth;
                newest.ScanoutCropHeight = bottomSelection.ScanoutCropHeight;
                newest.ScanoutSourceX = bottomSelection.ScanoutSourceX;
                newest.ScanoutSourceY = bottomSelection.ScanoutSourceY;
                newest.ScanoutSourceWidth = bottomSelection.ScanoutSourceWidth;
                newest.ScanoutSourceHeight = bottomSelection.ScanoutSourceHeight;
                newest.PresentRectX = bottomSelection.PresentRectX;
                newest.PresentRectY = bottomSelection.PresentRectY;
                newest.PresentRectWidth = bottomSelection.PresentRectWidth;
                newest.PresentRectHeight = bottomSelection.PresentRectHeight;
                newest.PictureInPictureHeightFraction =
                    bottomSelection.PictureInPictureHeightFraction;
                newest.PresentRoundMask = bottomSelection.PresentRoundMask;
                bottomSelection = std::move(newest);
                executed = bottomSelection.CompletionId;
              }
              if (rendererFrameSkipped || !executed.has_value()) {
                ++picaStats.BottomScreenSnapshotMissCount;
                return;
              }
              bottomSelection.CompletionId = *executed;
              const auto bottomPresentMode =
                  presentCenteredOverlay
                      ? Sm3dl::Renderer::PicaPresentationMode::CenteredOverlay
                  : cornerTopRight
                      ? Sm3dl::Renderer::PicaPresentationMode::PictureInPictureTopRight
                      : Sm3dl::Renderer::PicaPresentationMode::PictureInPicture;
              if (!picaPresentationScheduler.PresentExisting(
                      api, bottomSelection,
                      presentationRenderTargetNamespace, &renderError,
                      bottomPresentMode)) {
                throw std::runtime_error(
                    "lower-screen picture-in-picture presentation "
                    "failed: " + renderError);
              }
              lastStepBottomPresents.push_back(
                  {bottomSelection, presentationRenderTargetNamespace,
                   bottomPresentMode});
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
  for (const auto& transfer : submissionQueue.PendingDisplayTransfers()) {
    if (!transfer.InputCopyReferences.empty()) {
      references.insert(references.end(), transfer.InputCopyReferences.begin(),
                        transfer.InputCopyReferences.end());
    }
  }
  for (const auto& plan : picaPresentationScheduler.PendingDraws()) {
    Sm3dlNativeGame::CollectSm3dlPicaPlanCopyReferences(plan, references);
  }
  for (const auto& transfer : picaPresentationScheduler.PendingDisplayTransfers()) {
    if (!transfer.InputCopyReferences.empty()) {
      references.insert(references.end(), transfer.InputCopyReferences.begin(),
                        transfer.InputCopyReferences.end());
    }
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
  if (sample.HasDrawCopyReferences) {
    for (const auto& draw : sample.Draws) {
      if (draw.BasePlan != nullptr) {
        Sm3dlNativeGame::CollectSm3dlPicaPlanCopyReferences(
            *draw.BasePlan, pinnedCopyReferences);
      }
    }
  }
  for (const auto& transfer : sample.DisplayTransfers) {
    if (!transfer.InputCopyReferences.empty()) {
      pinnedCopyReferences.insert(pinnedCopyReferences.end(),
                                  transfer.InputCopyReferences.begin(),
                                  transfer.InputCopyReferences.end());
    }
  }
  if (!api.SetPinnedPicaTextureCopies(pinnedCopyReferences, &renderError)) {
    throw std::runtime_error("native PICA copy retention failed: " + renderError);
  }
}

void NativeA32WindowSession::DiscardInvalidatedRawCopyDeferredWrites() {
  if (!submissionQueueStorage.has_value() ||
      !picaMemoryViewStorage.has_value() || !processStorage.has_value()) {
    return;
  }
  std::vector<std::pair<uint32_t, size_t>> invalidatedRanges;
  submissionQueueStorage->TakeInvalidatedRawCopyRanges(invalidatedRanges);
  if (invalidatedRanges.empty()) {
    return;
  }
  auto &memory = processStorage->Memory();
  const auto &picaMemoryView = *picaMemoryViewStorage;
  for (const auto &[physicalAddress, byteCount] : invalidatedRanges) {
    if (byteCount == 0U) {
      continue;
    }
    (void)picaMemoryView.ForEachGuestAlias(
        physicalAddress, byteCount,
        [&](uint32_t guestAddress, size_t size) {
          memory.DiscardDeferredWrites(guestAddress, size);
          return true;
        });
  }
}

void NativeA32WindowSession::ArmLazyRawCopyReadback(
    const Sm3dlNativeGame::Sm3dlPicaDisplayTransferSubmission &transfer) {
  if (!picaMemoryViewStorage.has_value() || !processStorage.has_value() ||
      apiPointer == nullptr || !apiPointer->SupportsPicaRawCopyReadback()) {
    return;
  }
  if (submissionQueueStorage.has_value() &&
      !submissionQueueStorage->HasLiveRawCopyProducer(transfer.CompletionId)) {
    return;
  }
  const uint64_t dependencyNamespace =
      (skipNativeReplay && !guestInterpolationEnabled)
          ? kVisualInterpolationRenderTargetNamespace
          : kNativeDependencyRenderTargetNamespace;
  auto &picaMemoryView = *picaMemoryViewStorage;
  std::vector<std::pair<uint32_t, size_t>> ranges;
  bool aliasesOk = true;
  if (transfer.Transfer.TextureCopyBytes != 0U) {
    Fast::Renderer3ds::PicaDisplayTransferView spanView{};
    spanView.RenderTargetNamespace = dependencyNamespace;
    spanView.CompletionId = transfer.CompletionId;
    spanView.AfterDrawSubmissionId = transfer.AfterDrawSubmissionId;
    spanView.InputPhysicalAddress = transfer.InputPhysicalAddress;
    spanView.OutputPhysicalAddress = transfer.OutputPhysicalAddress;
    spanView.InputWidth =
        static_cast<uint16_t>(transfer.Transfer.InputSize & 0xFFFFU);
    spanView.InputHeight =
        static_cast<uint16_t>(transfer.Transfer.InputSize >> 16U);
    spanView.OutputWidth =
        static_cast<uint16_t>(transfer.Transfer.OutputSize & 0xFFFFU);
    spanView.OutputHeight =
        static_cast<uint16_t>(transfer.Transfer.OutputSize >> 16U);
    spanView.Flags = transfer.Transfer.Flags;
    spanView.TextureCopyBytes = transfer.Transfer.TextureCopyBytes;
    std::vector<Fast::Renderer3ds::PicaRawCopySpan> spans;
    uint64_t inputEnd = 0U;
    uint64_t outputEnd = 0U;
    if (!Fast::PicaRawCopy::WalkRawCopySpans(spanView, spans, inputEnd,
                                             outputEnd, nullptr)) {
      return;
    }
    ranges.reserve(spans.size());
    for (const auto &span : spans) {
      if (!picaMemoryView.ForEachGuestAlias(
              span.DestinationAddress, span.ByteCount,
              [&](uint32_t address, size_t size) {
                ranges.emplace_back(address, size);
                return true;
              })) {
        aliasesOk = false;
        break;
      }
    }
  } else if (!transfer.InputCopyReferences.empty() || transfer.DirectTargetCopy) {
    const uint64_t outBytes =
        Sm3dlNativeGame::Sm3dlPicaDisplayTransferOutputBytes(transfer.Transfer);
    if (outBytes == 0U || outBytes > 0x7FFFFFFFULL) {
      return;
    }
    aliasesOk = picaMemoryView.ForEachGuestAlias(
        transfer.OutputPhysicalAddress, static_cast<size_t>(outBytes),
        [&](uint32_t address, size_t size) {
          ranges.emplace_back(address, size);
          return true;
        });
  } else {
    return;
  }
  if (!aliasesOk || ranges.empty()) {
    return;
  }
  const uint64_t completionId = transfer.CompletionId;
  const uint64_t afterDrawId = transfer.AfterDrawSubmissionId;
  (void)processStorage->Memory().DeferWritesBatch(
      ranges,
      [this, dependencyNamespace, completionId, afterDrawId](
          std::span<const std::pair<uint32_t, std::span<uint8_t>>> batchSpans)
          -> bool {
        if (!picaMemoryViewStorage.has_value() ||
            renderStream.ShutdownRequested()) {
          return false;
        }
        // If the guest CPU actually reads back a deferred raw copy while async
        // GX is active, synchronize pending GX work once for the whole batch.
        const bool fromQueueLockedThread =
            submissionQueueStorage.has_value() &&
            submissionQueueStorage->IsLockedByCurrentThread();
        if (hostServicesStorage.has_value() && processStorage.has_value() &&
            !renderStream.InCommand() && !fromQueueLockedThread) {
          hostServicesStorage->SynchronizePicaAsync(processStorage->Memory());
        }
        // Discard any deferred ranges superseded by subsequent GPU draws or
        // memory fills; if this producer is no longer live (e.g. a later color
        // target draw overwrote its VRAM and unpinned its copy surface), its
        // old bytes are obsolete and must not fail materialization.
        DiscardInvalidatedRawCopyDeferredWrites();
        if (submissionQueueStorage.has_value() &&
            !submissionQueueStorage->HasLiveRawCopyProducer(completionId)) {
          return true;
        }
        std::vector<std::pair<uint32_t, std::span<uint8_t>>> physicalSpans;
        physicalSpans.reserve(batchSpans.size());
        for (const auto &[guestAddress, bytes] : batchSpans) {
          const auto physical =
              picaMemoryViewStorage->TranslateGuest(guestAddress, bytes.size());
          if (!physical) {
            return false;
          }
          physicalSpans.emplace_back(*physical, bytes);
        }
        auto preCollectedGuestRefs = CollectGuestCopyReferences();
        auto &renderApi = *apiPointer;
        const auto executeAndReadAll = [&]() -> bool {
          bool executedInDependencyNs = false;
          Sm3dlNativeGame::Sm3dlPicaVisualFrameViewSample lazySample;
          if (picaPresentationScheduler.ViewUnexecutedRawCopyWork(
                  completionId, lazySample)) {
            uint64_t lastDraw = 0U;
            for (const auto &draw : lazySample.Draws) {
              if (draw.BasePlan != nullptr) {
                lastDraw = std::max(lastDraw, draw.BasePlan->SubmissionId);
              }
            }
            if (!picaPresentationScheduler.ResolveDeferredDraws(
                    lastDraw,
                    [&](Sm3dlNativeGame::Sm3dlPicaVulkanDrawPlan &plan) {
                      return Sm3dlNativeGame::ResolveSm3dlPicaDeferredDrawPlan(
                          plan, &renderError);
                    })) {
              return false;
            }
            guestCopyReferences = std::move(preCollectedGuestRefs);
            PinGpuCopyResources(lazySample);
            if (!picaPresentationScheduler.Execute(
                    renderApi, lazySample, dependencyNamespace,
                    Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::
                        DependencyFlush,
                    false, &renderError)) {
              return false;
            }
            lastDependencyFlushNamespace = dependencyNamespace;
            executedInDependencyNs = true;
          }
          // When skipNativeReplay ran the copy only in the presentation
          // namespace (ns 2) during Present, query ns 2 directly first so a
          // reduced-resolution copy in ns 3 cannot make cross-namespace lookup
          // from ns 1 ambiguous, while still falling back to dependencyNs.
          const uint64_t primaryReadNs =
              (!executedInDependencyNs && skipNativeReplay)
                  ? kVisualInterpolationRenderTargetNamespace
                  : dependencyNamespace;
          const uint64_t fallbackReadNs =
              (primaryReadNs == kVisualInterpolationRenderTargetNamespace)
                  ? kNativeDependencyRenderTargetNamespace
                  : kVisualInterpolationRenderTargetNamespace;
          for (const auto &[physicalAddress, bytes] : physicalSpans) {
            if (!renderApi.ReadPicaRawTextureCopyBytes(
                    primaryReadNs, completionId, afterDrawId,
                    physicalAddress, bytes, &renderError) &&
                !renderApi.ReadPicaRawTextureCopyBytes(
                    fallbackReadNs, completionId, afterDrawId,
                    physicalAddress, bytes, &renderError)) {
              return false;
            }
          }
          return true;
        };
        if (renderStream.InCommand() ||
            renderStream.CurrentMode() ==
                Sm3dlNativeGame::NativeRenderCommandStream::Mode::Inline) {
          return executeAndReadAll();
        }
        bool readOk = false;
        renderStream.Run([&] { readOk = executeAndReadAll(); });
        return readOk;
      });
}

void NativeA32WindowSession::DiscardLazyDisplayTransferDeferredWrites() {
  if (lazyDisplayTransferSlots.empty()) {
    return;
  }
  if (processStorage.has_value()) {
    auto &memory = processStorage->Memory();
    for (const auto &slot : lazyDisplayTransferSlots) {
      if (!slot) {
        continue;
      }
      slot->Armed.store(false, std::memory_order_relaxed);
      for (const auto &[guestAddress, size] : slot->GuestRanges) {
        memory.DiscardDeferredWrites(guestAddress, size);
      }
    }
  }
  lazyDisplayTransferSlots.clear();
}

void NativeA32WindowSession::ArmLazyDisplayTransferReadback(
    const Sm3dlNativeGame::Sm3dlPicaDisplayTransferSubmission &transfer) {
  if (transfer.Transfer.TextureCopyBytes != 0U ||
      transfer.IsCopyProducerTransfer() ||
      transfer.OutputPhysicalAddress == 0U ||
      !picaMemoryViewStorage.has_value() || !processStorage.has_value() ||
      apiPointer == nullptr || !apiPointer->SupportsPicaDisplayTransferReadback()) {
    return;
  }
  const uint64_t outBytes =
      Sm3dlNativeGame::Sm3dlPicaDisplayTransferOutputBytes(transfer.Transfer);
  if (outBytes == 0U || outBytes > 0x7FFFFFFFULL) {
    return;
  }
  const size_t outputBytes = static_cast<size_t>(outBytes);
  auto &memory = processStorage->Memory();

  // Steady-state O(1) fast path: once a GPU-deferred display transfer output
  // buffer (e.g. double-buffered LCD framebuffer) is armed, later frames only
  // update LatestTransfer without re-running DeferWritesBatch or touching page
  // tables unless the guest read or overwrote the range.
  std::shared_ptr<LazyDisplayTransferSlot> slot;
  for (const auto &existing : lazyDisplayTransferSlots) {
    if (existing &&
        existing->OutputPhysicalAddress == transfer.OutputPhysicalAddress) {
      slot = existing;
      break;
    }
  }
  if (slot) {
    slot->LatestTransfer = transfer;
    if (slot->Materializing) {
      return;
    }
    if (slot->OutputBytes != outputBytes) {
      slot->Armed.store(false, std::memory_order_relaxed);
      for (const auto &[guestAddress, size] : slot->GuestRanges) {
        memory.DiscardDeferredWrites(guestAddress, size);
      }
      slot->GuestRanges.clear();
      slot->OutputBytes = outputBytes;
    } else if (slot->Armed.load(std::memory_order_relaxed) &&
               !slot->GuestRanges.empty()) {
      bool stillCovered = true;
      for (const auto &[guestAddress, size] : slot->GuestRanges) {
        if (!memory.HasDeferredWriteCovering(guestAddress, size)) {
          stillCovered = false;
          break;
        }
      }
      if (stillCovered) {
        return;
      }
    }
  }

  std::vector<std::pair<uint32_t, size_t>> ranges;
  if (!picaMemoryViewStorage->ForEachGuestAlias(
          transfer.OutputPhysicalAddress, outputBytes,
          [&](uint32_t address, size_t size) {
            ranges.emplace_back(address, size);
            return true;
          }) ||
      ranges.empty()) {
    return;
  }
  if (!slot) {
    slot = std::make_shared<LazyDisplayTransferSlot>();
    slot->OutputPhysicalAddress = transfer.OutputPhysicalAddress;
    slot->OutputBytes = outputBytes;
    slot->LatestTransfer = transfer;
    lazyDisplayTransferSlots.push_back(slot);
  }
  slot->GuestRanges = ranges;
  slot->Armed.store(true, std::memory_order_relaxed);
  const std::weak_ptr<LazyDisplayTransferSlot> weakSlot = slot;
  const bool armed = memory.DeferWritesBatch(
      ranges,
      [this, weakSlot](
          std::span<const std::pair<uint32_t, std::span<uint8_t>>> batchSpans)
          -> bool {
        const auto lockedSlot = weakSlot.lock();
        if (!lockedSlot) {
          return true;
        }
        lockedSlot->Armed.store(false, std::memory_order_relaxed);
        struct MaterializingScope {
          LazyDisplayTransferSlot *Slot = nullptr;
          explicit MaterializingScope(LazyDisplayTransferSlot *s) noexcept
              : Slot(s) {
            if (Slot != nullptr) Slot->Materializing = true;
          }
          ~MaterializingScope() noexcept {
            if (Slot != nullptr) Slot->Materializing = false;
          }
        } materializingScope(lockedSlot.get());
        if (!picaMemoryViewStorage.has_value() || apiPointer == nullptr ||
            renderStream.ShutdownRequested()) {
          return false;
        }
        const bool fromQueueLockedThread =
            submissionQueueStorage.has_value() &&
            submissionQueueStorage->IsLockedByCurrentThread();
        if (hostServicesStorage.has_value() && processStorage.has_value() &&
            !renderStream.InCommand() && !fromQueueLockedThread) {
          hostServicesStorage->SynchronizePicaAsync(processStorage->Memory());
          (void)DrainSubmittedPicaWork(nullptr);
        }
        const auto latest = lockedSlot->LatestTransfer;
        if (latest.CompletionId == 0U || latest.OutputPhysicalAddress == 0U) {
          return true;
        }
        std::vector<std::pair<uint32_t, std::span<uint8_t>>> physicalSpans;
        physicalSpans.reserve(batchSpans.size());
        for (const auto &[guestAddress, bytes] : batchSpans) {
          const auto physical =
              picaMemoryViewStorage->TranslateGuest(guestAddress, bytes.size());
          if (!physical) {
            return false;
          }
          physicalSpans.emplace_back(*physical, bytes);
        }
        const uint64_t dependencyNamespace =
            (skipNativeReplay && !guestInterpolationEnabled)
                ? kVisualInterpolationRenderTargetNamespace
                : kNativeDependencyRenderTargetNamespace;
        auto preCollectedGuestRefs = CollectGuestCopyReferences();
        auto &renderApi = *apiPointer;
        const auto buildView =
            [&](uint64_t ns) -> Fast::Renderer3ds::PicaDisplayTransferView {
          Fast::Renderer3ds::PicaDisplayTransferView view{};
          view.CompletionId = latest.CompletionId;
          view.RenderTargetNamespace = ns;
          view.InputPhysicalAddress = latest.InputPhysicalAddress;
          view.OutputPhysicalAddress = latest.OutputPhysicalAddress;
          view.InputLineOffset = latest.InputLineOffset;
          view.InputWidth =
              static_cast<uint16_t>(latest.Transfer.InputSize & 0xFFFFU);
          view.InputHeight =
              static_cast<uint16_t>(latest.Transfer.InputSize >> 16U);
          const uint16_t declaredOutW =
              static_cast<uint16_t>(latest.Transfer.OutputSize & 0xFFFFU);
          const uint16_t declaredOutH =
              static_cast<uint16_t>(latest.Transfer.OutputSize >> 16U);
          const uint32_t scaling = (latest.Transfer.Flags >> 24U) & 3U;
          view.OutputWidth =
              static_cast<uint16_t>(declaredOutW >> (scaling != 0U ? 1U : 0U));
          view.OutputHeight =
              static_cast<uint16_t>(declaredOutH >> (scaling == 2U ? 1U : 0U));
          view.Flags = latest.Transfer.Flags;
          view.TextureCopyBytes = latest.Transfer.TextureCopyBytes;
          view.AfterDrawSubmissionId = latest.AfterDrawSubmissionId;
          return view;
        };
        const auto executeAndReadAll = [&]() -> bool {
          bool executedInDependencyNs = false;
          Sm3dlNativeGame::Sm3dlPicaVisualFrameViewSample lazySample;
          if (picaPresentationScheduler.ViewUnexecutedDisplayTransferWork(
                  latest.CompletionId, lazySample)) {
            uint64_t lastDraw = 0U;
            for (const auto &draw : lazySample.Draws) {
              if (draw.BasePlan != nullptr) {
                lastDraw = std::max(lastDraw, draw.BasePlan->SubmissionId);
              }
            }
            if (!picaPresentationScheduler.ResolveDeferredDraws(
                    lastDraw,
                    [&](Sm3dlNativeGame::Sm3dlPicaVulkanDrawPlan &plan) {
                      return Sm3dlNativeGame::ResolveSm3dlPicaDeferredDrawPlan(
                          plan, &renderError);
                    })) {
              return false;
            }
            guestCopyReferences = std::move(preCollectedGuestRefs);
            PinGpuCopyResources(lazySample);
            if (!picaPresentationScheduler.Execute(
                    renderApi, lazySample, dependencyNamespace,
                    Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::
                        DependencyFlush,
                    false, &renderError)) {
              return false;
            }
            picaPresentationScheduler.ClearExecutedDraws(dependencyNamespace);
            executedInDependencyNs = true;
          }
          const uint64_t primaryReadNs =
              (!executedInDependencyNs && skipNativeReplay)
                  ? kVisualInterpolationRenderTargetNamespace
                  : dependencyNamespace;
          const uint64_t fallbackReadNs =
              (primaryReadNs == kVisualInterpolationRenderTargetNamespace)
                  ? kNativeDependencyRenderTargetNamespace
                  : kVisualInterpolationRenderTargetNamespace;
          const auto primaryView = buildView(primaryReadNs);
          const auto fallbackView = buildView(fallbackReadNs);
          for (const auto &[physicalAddress, bytes] : physicalSpans) {
            if (!renderApi.ReadPicaDisplayTransferBytes(
                    primaryView, physicalAddress, bytes, &renderError) &&
                !renderApi.ReadPicaDisplayTransferBytes(
                    fallbackView, physicalAddress, bytes, &renderError)) {
              return false;
            }
          }
          return true;
        };
        if (renderStream.InCommand() ||
            renderStream.CurrentMode() ==
                Sm3dlNativeGame::NativeRenderCommandStream::Mode::Inline) {
          return executeAndReadAll();
        }
        bool readOk = false;
        renderStream.Run([&] { readOk = executeAndReadAll(); });
        return readOk;
      });
  if (!armed) {
    slot->Armed.store(false, std::memory_order_relaxed);
  }
}

bool NativeA32WindowSession::FlushNativeDependencies() {
  auto &api = *apiPointer;
  // The accumulator is guest-owned, so whether there is dependency work is
  // known here; only real work waits for the renderer.
  if (!picaPresentationScheduler.ViewDependencyWork(dependencySampleScratch))
    return false;
  // When raw texture copies stay GPU-resident in the presentation namespace and
  // guest memory never observes native-namespace readbacks (deko3d), signal PPF
  // directly on the guest thread without draining the render stream or drawing
  // a redundant ns 1 copy of the scene. The complete frame (including the raw
  // copy) executes once in presentationRenderTargetNamespace during Present.
  if (skipNativeReplay && !api.PicaNativeNamespaceObservable()) {
    auto &hostServices = *hostServicesStorage;
    auto &process = *processStorage;
    const bool installLazyReadback = api.SupportsPicaRawCopyReadback();
    for (const auto &transfer : dependencySampleScratch.DisplayTransfers) {
      if (transfer.IsCopyProducerTransfer()) {
        if (installLazyReadback) {
          ArmLazyRawCopyReadback(transfer);
        }
        if (transfer.SignalInterrupt) {
          if (!hostServices.SignalPicaInterrupt(
                  process.Memory(), Sm3dlNativeGame::Sm3dlPicaInterruptId::Ppf)) {
            throw std::runtime_error(
                "deferred raw PICA copy PPF completion failed");
          }
          ++picaStats.CompletedPpfCount;
          ++picaStats.RecordedCompletionCount;
        }
      }
    }
    picaPresentationScheduler.CompleteDeferredDependencyWork();
    return true;
  }
  // Synchronous: raw copies read and write guest memory and signal PPF
  // while the guest waits.
  bool flushed = false;
  auto preCollectedGuestRefs = CollectGuestCopyReferences();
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
    guestCopyReferences = std::move(preCollectedGuestRefs);
    PinGpuCopyResources(dependencySampleScratch);
    const uint64_t dependencyNamespace =
        (skipNativeReplay && !visualInterpolationEnabled)
            ? kVisualInterpolationRenderTargetNamespace
            : kNativeDependencyRenderTargetNamespace;
    if (!picaPresentationScheduler.Execute(
            api, dependencySampleScratch, dependencyNamespace,
            Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::DependencyFlush,
            false, &renderError)) {
      throw std::runtime_error("native PICA dependency flush failed: " + renderError);
    }
    lastDependencyFlushNamespace = dependencyNamespace;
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
    const auto &presentedTop =
        picaPresentationScheduler.LastPresentedTopTransfer().has_value()
            ? *picaPresentationScheduler.LastPresentedTopTransfer()
            : sample.TopTransfer;
    lastPresentedVisual.emplace(presentedTop, renderTargetNamespace);
    ApplyPresentRect(lastPresentedVisual->first, {});
  }
  rendererTiming->PicaBackendSeconds += elapsed;
  rendererTiming->VisualReplaySeconds += elapsed;
}

} // namespace Sm3dlA32Window
