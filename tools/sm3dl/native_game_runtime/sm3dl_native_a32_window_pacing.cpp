// Native A32 window session: frame pacing, present cadence, hitch diagnostics,
// and async pre-prepare worker (extracted from sm3dl_native_a32_window_frame.cpp).
#include "sm3dl_native_a32_window_frame_shared.h"
#include "sm3dl_native_gpu_frame_timer.h"
#include "sm3dl_native_a32_window_session.h"
#include "sm3dl_switch_cpu_boost.h"
#include "sm3dl_switch_threads.h"
#include "starboard_title_hooks.h"
#include "fast/backends/gfx_deko3d.h"
#include "fast/backends/gl_frame_profiler.h"
#include "fast/backends/gl_pica_dynamic_scale.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string_view>
#if defined(__SWITCH__)
#include <switch.h>
namespace Fast {
using WindowAcquireHook = void (*)(bool after);
void SetWindowAcquireHook(WindowAcquireHook hook);
} // namespace Fast
#endif

extern "C" {
unsigned mesa_switch_get_stats(uint64_t* out, unsigned count) __attribute__((weak));
const char* mesa_switch_shader_cache_status(void) __attribute__((weak));
}

namespace Sm3dlA32Window {

// Latest Deko3dIsEarlyTailLate-filtered tail-late flag observed by
// FinishRenderFrameCost(), read by UpdateSwitchHandheldClocks() so pipelined
// 60 Hz triple-buffered frames do not falsely pin handheld GPU clocks at 461 MHz.
std::atomic<bool> gLatestFilteredGpuTailLate{false};
std::atomic<bool> gLatestRawTailMissedSwap{false};

// Seamless overworld area transitions change only a compact grid-tile suffix
// after '_' on the same world prefix (e.g. "FieldLight_A15" -> "FieldLight_A16").
// Keeping the depth-prepass A/B decision across these border crossings avoids
// spurious re-trials on identical shading.
bool IsSameSeamlessWorldTileTransition(std::string_view prev,
                                       std::string_view next) noexcept {
  if (prev.empty() || next.empty() || prev == next) {
    return false;
  }
  const size_t prevSep = prev.rfind('_');
  const size_t nextSep = next.rfind('_');
  if (prevSep == std::string_view::npos || nextSep == std::string_view::npos ||
      prevSep == 0U || prevSep != nextSep) {
    return false;
  }
  if (prev.substr(0U, prevSep) != next.substr(0U, nextSep)) {
    return false;
  }
  const auto isGridTileSuffix = [](std::string_view suffix) noexcept -> bool {
    if (suffix.size() < 2U || suffix.size() > 4U) {
      return false;
    }
    const char head = suffix[0];
    if (head < 'A' || head > 'Z') {
      return false;
    }
    for (size_t i = 1U; i < suffix.size(); ++i) {
      if (suffix[i] < '0' || suffix[i] > '9') {
        return false;
      }
    }
    return true;
  };
  return isGridTileSuffix(prev.substr(prevSep + 1U)) &&
         isGridTileSuffix(next.substr(nextSep + 1U));
}

Sm3dlNativeGame::NativeGpuFrameTimer &GpuFrameTimer() {
  static Sm3dlNativeGame::NativeGpuFrameTimer timer;
  return timer;
}

Sm3dlNativeGame::NativeRenderWaitClock &RenderWaitClock() {
  static Sm3dlNativeGame::NativeRenderWaitClock clock;
  return clock;
}

namespace {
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
  if (interpolationPacingConfigured && rateHz == interpolationPacingRateHz &&
      visualInterpolationEnabled == interpolationPacingVisualInterpolation) {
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
  interpolationPacingVisualInterpolation = visualInterpolationEnabled;
  drsPrepassExemptTracker.Reset();
  drsPairingTracker.Reset();
  drsPairPressure.Reset();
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
    if (options.DynamicResolutionText.empty()) {
      if (drsConfig.MaxScale > 3.0F) {
        // Allow docked 1080p (4.5x) enough dynamic range down to 2.5x during
        // extreme boss/cutscene particle storms while staying at full MaxScale
        // everywhere else.
        drsConfig.MinScale = std::min(drsConfig.MinScale, 2.50F);
      } else if (drsConfig.MaxScale > 2.0F) {
        // Handheld 720p (3.0x): allow emergency step-down to 2.0x on heavy
        // overdraw peaks.
        drsConfig.MinScale = std::min(drsConfig.MinScale, 2.00F);
      }
    }
    drsConfig.PinMinScale = Sm3dlNativeGame::ParseDynamicResolutionPinMinScale(
        options.DynamicResolutionText);
    if (drsConfig.MaxScale > 3.0F && !drsConfig.PinMinScale) {
      drsConfig.InitialScale =
          StarboardCtr::GetTitleHooks().InitialDockedDrsScale;
    }
    const bool deko3dTiming = Fast::Deko3dRendererSelected();
    Sm3dlNativeGame::ApplyDynamicResolutionBackendProfile(
        drsConfig, visualInterpolationEnabled, deko3dTiming);
    dynamicResolutionOptionEnabled = options.DynamicResolution;
    dynamicResolutionOptionText = options.DynamicResolutionText;
    dynamicResolutionActive = options.DynamicResolution &&
                              backendScale.Supported &&
                              drsConfig.MinScale < drsConfig.MaxScale;
    const double drsBudgetMs = visualInterpolationEnabled
                                   ? (2000.0 / static_cast<double>(rateHz))
                                   : (1000.0 / static_cast<double>(rateHz));
    dynamicResolutionBudgetMs = drsBudgetMs;
    dynamicResolution.Configure(drsConfig, drsBudgetMs);
    drsWarmupGraceFrames =
        std::max(drsWarmupGraceFrames, Sm3dlNativeGame::kDrsWarmupGraceFrames);
    drsConsecutiveUploadSuppressFrames = 0U;
    drsConsecutiveShaderCompileSuppressFrames = 0U;
    drsEmptyStage3dTracker.Reset();
    backendScale.Requested =
        (dynamicResolutionActive && dynamicResolution.Level() > 0U)
            ? dynamicResolution.Scale()
            : 0.0F;
    if (backendScale.Requested > 0.0F) {
      ++backendScale.FrameSerial;
    }
    if (options.DynamicResolution)
      std::fprintf(stderr,
                   "SM3DL_DYNAMIC_RESOLUTION active=%d supported=%d "
                   "max=%.2f min=%.2f init=%.2f\n",
                   dynamicResolutionActive ? 1 : 0,
                   backendScale.Supported ? 1 : 0, drsConfig.MaxScale,
                   dynamicResolution.Config().MinScale,
                   dynamicResolution.Scale());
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
    if (hostServicesStorage.has_value()) {
      // On Deko3D (skipNativeReplay == true), raw TextureCopy surfaces stay
      // GPU-resident with lazy readback on guest CPU read, so holding the async
      // GX worker for 30 refreshes on every wipe/stage-start TextureCopy only
      // dumps 13+ ms of synchronous cmdlist work onto Core 0.
      hostServicesStorage->SetHoldPicaAsyncOnTextureCopy(!skipNativeReplay);
    }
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
  // Enabled by default (opt-out via config/vsync_lock_drain containing 0):
  // drains the 3-image NVFlinger swapchain from FIFO depth 2 -> 1 once when
  // falling back to Acquire VSync (no-op under DisplayEvent hardware vsync).
  static const bool kSwitchVsyncLockDrainEnabled = [] {
    const auto path =
        StarboardCtr::GetTitleHooks().Identity.SwitchConfigPath("vsync_lock_drain");
    std::ifstream f(path);
    if (!f.good()) return true;
    std::string word;
    f >> word;
    return word != "0" && word != "off" && word != "false";
  }();
  if (kSwitchVsyncLockDrainEnabled) {
    realtimePacer.ConfigureVsyncLockDrain(
        vsyncClock.Source(),
        Fast::Deko3dRendererSelected() ? Fast::Deko3dSwapchainImageCount() : 3U);
  }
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
  constexpr uint8_t kDeko3dVariantDepthPrepass = 1U << 0U;
  constexpr uint8_t kDeko3dVariantSuppressDrs = 1U << 1U;
  constexpr uint8_t kDeko3dVariantPrepassDrsExempt = 1U << 2U;
  constexpr uint8_t kDeko3dVariantUnpairedSingleFrame = 1U << 3U;
  const uint64_t fastLoadReleaseNow = Sm3dlNativeGame::SwitchFastLoadReleaseCount();
  if (fastLoadReleaseNow != lastFastLoadReleaseCount) {
    lastFastLoadReleaseCount = fastLoadReleaseNow;
    fastLoadDrsGraceFrames = 6U;
    drsWarmupGraceFrames =
        std::max(drsWarmupGraceFrames, Sm3dlNativeGame::kDrsWarmupGraceFrames);
    drsConsecutiveUploadSuppressFrames = 0U;
    drsConsecutiveShaderCompileSuppressFrames = 0U;
    drsEmptyStage3dTracker.Reset();
  }
  const bool fastLoadActiveOrGrace =
      Sm3dlNativeGame::IsSwitchFastLoadBoostActive() || fastLoadDrsGraceFrames > 0U;
  if (fastLoadDrsGraceFrames > 0U) {
    --fastLoadDrsGraceFrames;
  }
  // Ignore the next few frames' GPU timing outliers after a background auto-save
  // capture so transient Core-0 capture stalls never cause spurious DRS drops.
  const uint64_t autoSaveGenNow =
      autoSaveCaptureGeneration.load(std::memory_order_acquire);
  if (autoSaveGenNow != lastAutoSaveCaptureGeneration) {
    lastAutoSaveCaptureGeneration = autoSaveGenNow;
    autoSaveDrsGraceFrames = 4U;
    autoSaveMarkerPending = true;
  }
  const bool autoSaveDrsGrace = autoSaveDrsGraceFrames > 0U;
  if (autoSaveDrsGraceFrames > 0U) {
    --autoSaveDrsGraceFrames;
  }
  const bool screenshotDrsGrace = screenshotDrsGraceFrames > 0U;
  if (screenshotDrsGraceFrames > 0U) {
    --screenshotDrsGraceFrames;
  }
  const uint64_t savestateLoadGenNow =
      savestateLoadGeneration.load(std::memory_order_acquire);
  if (savestateLoadGenNow != lastSavestateLoadGeneration) {
    lastSavestateLoadGeneration = savestateLoadGenNow;
    drsWarmupGraceFrames =
        std::max(drsWarmupGraceFrames, Sm3dlNativeGame::kDrsWarmupGraceFrames);
    drsConsecutiveUploadSuppressFrames = 0U;
    drsConsecutiveShaderCompileSuppressFrames = 0U;
    drsUploadStatsInitialized = false;
    drsEmptyStage3dTracker.Reset();
  }
  const auto &backendScaleNow = Fast::PicaGlDynamicScale::gState;
  if (dynamicResolutionOptionEnabled && dynamicResolutionBudgetMs > 0.0 &&
      backendScaleNow.Supported &&
      std::abs(backendScaleNow.MaxScale - dynamicResolution.Config().MaxScale) > 0.01F) {
    auto drsConfig = dynamicResolution.Config();
    drsConfig.MaxScale = backendScaleNow.MaxScale;
    drsConfig.MinScale = Sm3dlNativeGame::ParseDynamicResolutionMinScale(
        dynamicResolutionOptionText, drsConfig.MaxScale);
    if (dynamicResolutionOptionText.empty()) {
      if (drsConfig.MaxScale > 3.0F) {
        drsConfig.MinScale = std::min(drsConfig.MinScale, 2.50F);
      } else if (drsConfig.MaxScale > 2.0F) {
        drsConfig.MinScale = std::min(drsConfig.MinScale, 2.00F);
      }
    }
    drsConfig.PinMinScale = Sm3dlNativeGame::ParseDynamicResolutionPinMinScale(
        dynamicResolutionOptionText);
    dynamicResolutionActive = drsConfig.MinScale < drsConfig.MaxScale;
    dynamicResolution.Configure(drsConfig, dynamicResolutionBudgetMs);
    Fast::PicaGlDynamicScale::gState.Requested = 0.0F;
    drsWarmupGraceFrames =
        std::max(drsWarmupGraceFrames, Sm3dlNativeGame::kDrsWarmupGraceFrames);
    drsConsecutiveUploadSuppressFrames = 0U;
    drsConsecutiveShaderCompileSuppressFrames = 0U;
    drsEmptyStage3dTracker.Reset();
    std::lock_guard lock(interpolationPerfMutex);
    interpolationPerf.DrsActive = dynamicResolutionActive;
    interpolationPerf.DrsMinScale = dynamicResolution.Config().MinScale;
  }
  const auto &drsStageHooks = StarboardCtr::GetTitleHooks().Cheats;
  const char *drsStageName =
      drsStageHooks.CurrentStageName != nullptr ? drsStageHooks.CurrentStageName()
                                                : nullptr;
  const char *drsModeName =
      drsStageHooks.CurrentModeMarker != nullptr ? drsStageHooks.CurrentModeMarker()
                                                 : nullptr;
  const std::string_view drsStageView =
      drsStageName != nullptr ? std::string_view(drsStageName) : std::string_view{};
  bool drsStageChangedNow = false;
  const uint64_t drsStageGenNow =
      drsStageChangeGeneration.load(std::memory_order_acquire);
  if (drsStageGenNow != lastDrsStageChangeGeneration) {
    lastDrsStageChangeGeneration = drsStageGenNow;
    drsStageChangedNow = true;
  }
  if (drsStageView != lastDrsStageName) {
    const bool seamlessTileTransition =
        IsSameSeamlessWorldTileTransition(lastDrsStageName, drsStageView);
    const bool enteredRealStage = !drsStageView.empty();
    const bool distinctRealStage =
        enteredRealStage && drsStageView != lastDrsNonEmptyStageName;
    lastDrsStageName.assign(drsStageView);
    if (enteredRealStage) {
      lastDrsNonEmptyStageName.assign(drsStageView);
      if (!seamlessTileTransition) {
        drsWarmupGraceFrames =
            std::max(drsWarmupGraceFrames, Sm3dlNativeGame::kDrsWarmupGraceFrames);
        drsConsecutiveUploadSuppressFrames = 0U;
        drsConsecutiveShaderCompileSuppressFrames = 0U;
      }
      if (distinctRealStage) {
        drsStageChangedNow = true;
      }
    }
  }
  if (drsStageChangedNow && dynamicResolutionActive) {
    dynamicResolution.NotifyStageChange();
  }
  if (drsStageChangedNow) {
    drsEmptyStage3dTracker.Reset();
  }
  const auto drsGpuStats = apiPointer->GetNativePicaBackendStats();
  bool uploadBurstNow = false;
  if (drsUploadStatsInitialized) {
    const auto statDelta = [](uint64_t cur, uint64_t prev) noexcept -> uint64_t {
      return cur > prev ? (cur - prev) : 0U;
    };
    const uint64_t texNew =
        statDelta(drsGpuStats.TexturesCreated, drsPrevTexturesCreated);
    const uint64_t progNew =
        statDelta(drsGpuStats.ProgramsLive, drsPrevProgramsLive);
    const uint64_t texCreateDeltaNs =
        statDelta(drsGpuStats.TextureCreateNanoseconds, drsPrevTextureCreateNs);
    const uint64_t progLoadDeltaNs =
        statDelta(drsGpuStats.ProgramLoadNanoseconds, drsPrevProgramLoadNs);
    // Track ShaderCompileActive on its own 240-frame suppression cap below so
    // texture-upload bursts stay capped at 30 frames while rare pack-miss
    // compiles suppress DRS cleanly until completion plus grace frames.
    uploadBurstNow = Sm3dlNativeGame::IsDynamicResolutionUploadBurst(
        texNew, progNew, texCreateDeltaNs, progLoadDeltaNs, false);
  } else {
    drsUploadStatsInitialized = true;
  }
  drsPrevTexturesCreated = drsGpuStats.TexturesCreated;
  drsPrevProgramsLive = drsGpuStats.ProgramsLive;
  drsPrevTextureCreateNs = drsGpuStats.TextureCreateNanoseconds;
  drsPrevProgramLoadNs = drsGpuStats.ProgramLoadNanoseconds;
  const bool warmupActive = drsWarmupGraceFrames > 0U;
  if (drsWarmupGraceFrames > 0U) {
    --drsWarmupGraceFrames;
  }
  const bool uploadSuppressActive =
      Sm3dlNativeGame::AdvanceDynamicResolutionBurstSuppression(
          uploadBurstNow, Sm3dlNativeGame::kDrsUploadGraceFrames,
          Sm3dlNativeGame::kDrsMaxConsecutiveUploadSuppressFrames,
          drsUploadGraceFrames, drsConsecutiveUploadSuppressFrames);
  const bool shaderCompileSuppressActive =
      Sm3dlNativeGame::AdvanceDynamicResolutionBurstSuppression(
          drsGpuStats.ShaderCompileActive,
          Sm3dlNativeGame::kDrsShaderCompileGraceFrames,
          Sm3dlNativeGame::kDrsMaxConsecutiveShaderCompileSuppressFrames,
          drsShaderCompileGraceFrames,
          drsConsecutiveShaderCompileSuppressFrames);
  const bool warmupOrUploadActive =
      warmupActive || uploadSuppressActive || shaderCompileSuppressActive;
  const auto drsScene =
      singleScreenComposerStorage.has_value()
          ? singleScreenComposerStorage->Scene()
          : Sm3dlNativeGame::CtrSingleScreenScene::Unknown;
  const bool pausedNow =
      settingsMenuOpenForRender.load(std::memory_order_acquire) ||
      titleOverlayActiveForMarkers.load(std::memory_order_acquire) ||
      drsScene == Sm3dlNativeGame::CtrSingleScreenScene::Pause ||
      drsScene == Sm3dlNativeGame::CtrSingleScreenScene::MapPause ||
      (widescreenFilterStorage.has_value() &&
       (widescreenFilterStorage->UpperCenterModalActive() ||
        widescreenFilterStorage->UpperPauseDimActive())) ||
      Sm3dlNativeGame::IsPausedModeMarker(drsModeName);
  if (lastDrsPausedState && !pausedNow) {
    // Cover in-flight GPU timestamps still tagged from the pause screen so
    // resuming gameplay starts at the active gameplay DRS scale and prepass mode.
    pauseResumeDrsGraceFrames = 3U;
  }
  lastDrsPausedState = pausedNow;
  const bool pauseOrResumeGrace = pausedNow || pauseResumeDrsGraceFrames > 0U;
  if (pauseResumeDrsGraceFrames > 0U) {
    --pauseResumeDrsGraceFrames;
  }
  const bool drsActiveNonStageScene =
      drsScene == Sm3dlNativeGame::CtrSingleScreenScene::Map ||
      drsScene == Sm3dlNativeGame::CtrSingleScreenScene::Title ||
      drsScene == Sm3dlNativeGame::CtrSingleScreenScene::TitleMenu ||
      drsScene == Sm3dlNativeGame::CtrSingleScreenScene::FileSelect ||
      drsScene == Sm3dlNativeGame::CtrSingleScreenScene::FileInfo ||
      drsScene == Sm3dlNativeGame::CtrSingleScreenScene::Menu;
  const bool has3dDrawsNow = Sm3dlNativeGame::Sm3dlPicaLastPictureHad3dDraws();
  const bool loadingModeNow = Sm3dlNativeGame::IsLoadingModeMarker(drsModeName);
  const bool fadeOrTransitionNow =
      sceneTransitionActiveForRender.load(std::memory_order_acquire) ||
      upperFadeActiveForRender.load(std::memory_order_acquire);
  const bool non3dOrTransitionNow =
      !has3dDrawsNow || fadeOrTransitionNow || loadingModeNow;
  const bool transientHoldNow =
      warmupOrUploadActive || autoSaveDrsGrace || pauseOrResumeGrace ||
      screenshotDrsGrace;
  const bool emptyStage3dActive =
      drsStageHooks.CurrentStageName != nullptr &&
      drsEmptyStage3dTracker.ObserveFrame(
          drsStageView.empty(), has3dDrawsNow,
          fastLoadActiveOrGrace || fadeOrTransitionNow || loadingModeNow,
          transientHoldNow);
  const bool suppressDrsNow = Sm3dlNativeGame::ShouldSuppressDynamicResolutionSample(
      fastLoadActiveOrGrace, drsStageHooks.CurrentStageName != nullptr,
      drsStageName, drsActiveNonStageScene || emptyStage3dActive,
      autoSaveDrsGrace || pauseOrResumeGrace || screenshotDrsGrace,
      non3dOrTransitionNow, warmupOrUploadActive);
  Sm3dlNativeGame::SetSm3dlPicaDepthPrepassSamplingSuppressed(suppressDrsNow);
  const bool prepassUsedThisFrame =
      Sm3dlNativeGame::Sm3dlPicaLastPictureUsedDepthPrepass();
  const bool prepassTrialOrCheckNow =
      Sm3dlNativeGame::Sm3dlPicaLastPictureDepthPrepassTrialOrCheck();
  const bool prepassDrsExemptNow = drsPrepassExemptTracker.ObserveFrame(
      prepassUsedThisFrame, prepassTrialOrCheckNow);
  const bool isStepFrameNow =
      kind == static_cast<uint8_t>(Sm3dlNativeGame::RenderFrameKind::Step);
  const bool unpairedSingleFrameNow =
      !visualInterpolationEnabled ||
      drsPairingTracker.ObserveRenderedFrame(isStepFrameNow,
                                             cadenceGovernor.DropsInBetween());
  const bool gpuAvailable = timer.Available() || deko3dTiming;
  if (deko3dTiming) {
    const uint8_t variant =
        (prepassUsedThisFrame ? kDeko3dVariantDepthPrepass : 0U) |
        (suppressDrsNow ? kDeko3dVariantSuppressDrs : 0U) |
        (prepassDrsExemptNow ? kDeko3dVariantPrepassDrsExempt : 0U) |
        (unpairedSingleFrameNow ? kDeko3dVariantUnpairedSingleFrame : 0U);
    Fast::Deko3dTagFrame(kind, costCpuMs, variant);
  }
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
  const double singlePeriodMs =
      interpolationPacingRateHz > 0U
          ? (1000.0 / static_cast<double>(interpolationPacingRateHz))
          : (1000.0 / 60.0);
  Sm3dlNativeGame::HandheldGpuDrainBatch handheldDrain{};
  const auto onGpuResult = [&](const Sm3dlNativeGame::NativeGpuFrameTime &result,
                               bool tailLate, bool suppressDrsSample,
                               bool rawTailMissedSwap = false,
                               bool prepassDrsExempt = false,
                               bool unpairedSingleFrame = false) {
    if (result.Kind >= gpuMs.size()) return;
    spikeGpuMs = result.Milliseconds; // newest GPU result (logs/spikes.txt)
    spikeGpuKind = result.Kind;
    handheldDrain.Observe(
        result.Kind, result.Milliseconds, tailLate,
        static_cast<uint8_t>(Sm3dlNativeGame::RenderFrameKind::Dropped),
        rawTailMissedSwap);
    gpuMs[result.Kind] += result.Milliseconds;
    ++gpuFrames[result.Kind];
    // Dynamic resolution learns the GPU side only (a smaller image saves
    // no render-thread time): the step frame, twice while paired-interpolating
    // (the in-between frame is one more replay of the same scene), or once
    // against the single-refresh budget when presenting unpaired native 60 Hz.
    // Prepass Trial/Check and toggle-transition frames are exempt from DRS
    // sampling while still feeding the prepass tuner itself.
    const bool drsExemptSample = suppressDrsSample || prepassDrsExempt;
    if (dynamicResolutionActive && !drsExemptSample &&
        result.Kind ==
            static_cast<uint8_t>(Sm3dlNativeGame::RenderFrameKind::Step)) {
      const bool useSingleFrameBudget =
          !visualInterpolationEnabled || unpairedSingleFrame;
      const double effectiveDrsBudgetMs =
          useSingleFrameBudget ? singlePeriodMs : (2.0 * singlePeriodMs);
      dynamicResolution.SetBudgetMs(effectiveDrsBudgetMs);
      const double pairMs = useSingleFrameBudget
                                ? result.Milliseconds
                                : (2.0 * result.Milliseconds);
      const bool shedding =
          !useSingleFrameBudget && visualInterpolationEnabled &&
          (interpolationPacing.Level() != interpolationPacing.PreferredLevel() ||
           cadenceGovernor.DropsInBetween());
      const double busyPairMs = 2.0 * drsRenderBusyAverageMs;
#if defined(__SWITCH__)
      const bool freezeDrsDown =
          Sm3dlNativeGame::SwitchApmInitialized() &&
          handheldClockController.HasClockHeadroom(
              handheldClockLastDocked,
              Sm3dlNativeGame::SettingsMenuRuntime::HandheldGpuModeSetting(),
              Sm3dlNativeGame::SettingsMenuRuntime::HandheldRamModeSetting());
#else
      const bool freezeDrsDown = false;
#endif
      // Late pairs whose whole chain (game + render + GPU) overran the pair
      // budget while the GPU is a real part of it: the controller sees the
      // overrun, not the GPU pair alone (sm3dl_native_dynamic_resolution.h).
      double pressurePairMs = pairMs;
      if (useSingleFrameBudget) {
        drsPairPressure.Reset();
      } else {
        const double renderMs = result.CpuMilliseconds > 0.0
                                    ? result.CpuMilliseconds
                                    : drsRenderBusyAverageMs;
        pressurePairMs = drsPairPressure.Observe(
            pairMs, result.Milliseconds, hitchGameBusyMs, renderMs,
            effectiveDrsBudgetMs, tailLate || rawTailMissedSwap,
            dynamicResolution.Config().HiddenGpuMs);
      }
      (void)dynamicResolution.ObservePair(
          pressurePairMs,
          shedding &&
              pairMs + dynamicResolution.Config().HiddenGpuMs >= busyPairMs,
          tailLate, false, freezeDrsDown, rawTailMissedSwap);
    } else if (dynamicResolutionActive && drsExemptSample &&
               result.Kind ==
                   static_cast<uint8_t>(Sm3dlNativeGame::RenderFrameKind::Step)) {
      // A suppressed or prepass-probe step sample ends a run of stall outliers.
      dynamicResolution.ResetOutlierStreak();
    }
    // Both sides of a frame overlap the neighbouring frames: the pair fits
    // only if each fits. Skip suppressed stage-load / transition / shader-compile
    // / upload-burst frames so 30+ ms cold spikes never pollute interpolation
    // pacing and drop in-between frames right at course entry.
    if (!suppressDrsSample) {
      observe(result.Kind, std::max(result.Milliseconds, result.CpuMilliseconds));
    }
  };
  timer.Poll([&](const Sm3dlNativeGame::NativeGpuFrameTime &result) {
    onGpuResult(result, false, suppressDrsNow, false, prepassDrsExemptNow,
                unpairedSingleFrameNow);
  });
  for (Fast::Deko3dGpuFrame frame; deko3dTiming && Fast::Deko3dTakeGpuFrame(frame);) {
    const bool frameSuppressDrs =
        suppressDrsNow || (frame.Variant & kDeko3dVariantSuppressDrs) != 0U;
    const bool framePrepassDrsExempt =
        prepassDrsExemptNow ||
        (frame.Variant & kDeko3dVariantPrepassDrsExempt) != 0U;
    const bool frameUnpairedSingleFrame =
        !visualInterpolationEnabled ||
        (frame.Variant & kDeko3dVariantUnpairedSingleFrame) != 0U;
    // config/depth_prepass = auto: feed gpu_ms directly when GPU timestamps are
    // active so render-thread CPU time never hides a real GPU prepass win.
    if (!frameSuppressDrs &&
        (frame.Kind == static_cast<uint8_t>(Sm3dlNativeGame::RenderFrameKind::Step) ||
         frame.Kind == static_cast<uint8_t>(Sm3dlNativeGame::RenderFrameKind::Full)) &&
        frame.Milliseconds > 0.0) {
      Sm3dlNativeGame::ObserveSm3dlPicaDepthPrepassGpuTime(
          (frame.Variant & kDeko3dVariantDepthPrepass) != 0U,
          frame.Milliseconds);
    }
    Sm3dlNativeGame::NativeGpuFrameTime result;
    result.Kind = frame.Kind;
    result.Milliseconds = frame.Milliseconds;
    result.CpuMilliseconds = frame.CpuMilliseconds;
    if (frame.TailLate) {
      hitchPendingTailLate = true;
      if (frame.Milliseconds > hitchPendingTailLateGpuMs) {
        hitchPendingTailLateGpuMs = frame.Milliseconds;
      }
    }
    onGpuResult(result, frame.TailLate, frameSuppressDrs, frame.RawTailMissedSwap,
                framePrepassDrsExempt, frameUnpairedSingleFrame);
  }
  handheldDrain.ApplyToSample(
      handheldClockSampleValid, handheldClockSampleDropped,
      handheldClockSampleDroppedOnly, handheldClockSampleGpuMs,
      handheldClockSampleKind);
  gLatestFilteredGpuTailLate.store(
      handheldDrain.SawAny ? handheldDrain.AnyTailLate : false,
      std::memory_order_release);
  gLatestRawTailMissedSwap.store(
      handheldDrain.SawAny ? handheldDrain.AnyRawTailMissedSwap : false,
      std::memory_order_release);
  if (!gpuAvailable) {
    // No GPU clock (yet): render-thread time only. The swap is left out:
    // it includes the vsync wait, which made every pair look over budget
    // in the first seconds and dropped in-between frames that fit.
    if (!suppressDrsNow) {
      observe(kind, costCpuMs);
    }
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
  perf.DrsBudgetMs = dynamicResolution.BudgetMs();
  perf.Drs = dynamicResolution.Stats();
}

void NativeA32WindowSession::ObservePresentCadence(uint8_t frameKind, double pacerWaitMs) {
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
  const char *activeModeMarker =
      hitchTitleHooks.Cheats.CurrentModeMarker != nullptr
          ? hitchTitleHooks.Cheats.CurrentModeMarker()
          : nullptr;
  const bool settingsMenuOpen = Sm3dlNativeGame::SettingsMenuRuntime::IsOpen();
  const bool titleOverlayOpen =
      titleOverlayActiveForMarkers.load(std::memory_order_relaxed);
  const float drsScaleNow =
      dynamicResolutionActive ? dynamicResolution.Scale() : 0.0F;
  const bool prepassUsedNow =
      Sm3dlNativeGame::Sm3dlPicaLastPictureUsedDepthPrepass();
  const bool prepassDecisionNow =
      Sm3dlNativeGame::Sm3dlPicaDepthPrepassDecisionActive();
  {
    static thread_local std::string lastObservedStageName;
    const std::string_view currentStageView =
        activeStageName != nullptr ? std::string_view(activeStageName) : std::string_view{};
    if (currentStageView != lastObservedStageName) {
      const bool seamlessTileTransition =
          IsSameSeamlessWorldTileTransition(lastObservedStageName, currentStageView);
      lastObservedStageName.assign(currentStageView);
      if (!currentStageView.empty() && !seamlessTileTransition) {
        Sm3dlNativeGame::NotifySm3dlPicaDepthPrepassSceneChange();
      }
      if (hitchWriter.has_value()) {
        (void)hitchWriter->Push(Sm3dlNativeGame::FormatHitchMarker(
            hitchPresents, now, "stage",
            currentStageView.empty() ? "none" : lastObservedStageName.c_str()));
      }
    }
  }
  if (hitchWriter.has_value() && autoSaveMarkerPending) {
    autoSaveMarkerPending = false;
    char autoSaveDetail[160];
    std::snprintf(
        autoSaveDetail, sizeof(autoSaveDetail),
        "autosave_capture_ms=%.2f,dirty_kb=%llu,presynced_pages=%llu,"
        "incremental=%d",
        static_cast<double>(
            autoSaveLastCaptureNs.load(std::memory_order_relaxed)) /
            1.0e6,
        static_cast<unsigned long long>(
            autoSaveLastDirtyBytes.load(std::memory_order_relaxed) / 1024U),
        static_cast<unsigned long long>(
            autoSaveLastPresyncSkippedPages.load(std::memory_order_relaxed)),
        autoSaveLastIncremental.load(std::memory_order_relaxed) ? 1 : 0);
    (void)hitchWriter->Push(Sm3dlNativeGame::FormatHitchMarker(
        hitchPresents, now, "autosave", autoSaveDetail));
  }
  if (hitchWriter.has_value()) {
    static thread_local std::string lastObservedModeMarker;
    const std::string_view currentModeView =
        activeModeMarker != nullptr ? std::string_view(activeModeMarker) : std::string_view{};
    if (currentModeView != lastObservedModeMarker) {
      lastObservedModeMarker.assign(currentModeView);
      if (!currentModeView.empty()) {
        (void)hitchWriter->Push(Sm3dlNativeGame::FormatHitchMarker(
            hitchPresents, now, "mode", lastObservedModeMarker.c_str()));
      }
    }
    static thread_local bool lastSettingsMenuOpen = false;
    static thread_local bool hasSettingsMenuState = false;
    if (!hasSettingsMenuState || settingsMenuOpen != lastSettingsMenuOpen) {
      if (hasSettingsMenuState || settingsMenuOpen) {
        (void)hitchWriter->Push(Sm3dlNativeGame::FormatHitchMarker(
            hitchPresents, now, "settings_menu", settingsMenuOpen ? "open" : "closed"));
      }
      hasSettingsMenuState = true;
      lastSettingsMenuOpen = settingsMenuOpen;
    }
    static thread_local bool lastTitleOverlayOpen = false;
    static thread_local bool hasTitleOverlayState = false;
    if (!hasTitleOverlayState || titleOverlayOpen != lastTitleOverlayOpen) {
      if (hasTitleOverlayState || titleOverlayOpen) {
        (void)hitchWriter->Push(Sm3dlNativeGame::FormatHitchMarker(
            hitchPresents, now, "title_overlay", titleOverlayOpen ? "open" : "closed"));
      }
      hasTitleOverlayState = true;
      lastTitleOverlayOpen = titleOverlayOpen;
    }
    if (dynamicResolutionActive) {
      static thread_local int lastDrsScaleCenti = -1;
      const int curDrsScaleCenti = static_cast<int>(std::lround(drsScaleNow * 100.0F));
      if (curDrsScaleCenti != lastDrsScaleCenti) {
        if (lastDrsScaleCenti >= 0) {
          char detail[32];
          std::snprintf(detail, sizeof(detail), "%.2f", static_cast<double>(drsScaleNow));
          (void)hitchWriter->Push(
              Sm3dlNativeGame::FormatHitchMarker(hitchPresents, now, "drs", detail));
        }
        lastDrsScaleCenti = curDrsScaleCenti;
      }
    }
    if (kind == Kind::Step) {
      static thread_local int lastPrepassState = -1;
      const int curPrepassState = prepassDecisionNow ? 1 : 0;
      if (curPrepassState != lastPrepassState) {
        if (lastPrepassState >= 0) {
          (void)hitchWriter->Push(Sm3dlNativeGame::FormatHitchMarker(
              hitchPresents, now, "prepass", prepassDecisionNow ? "on" : "off"));
        }
        lastPrepassState = curPrepassState;
      }
    }
  }
  const bool tailLate = hitchPendingTailLate;
  const double tailLateGpuMs = hitchPendingTailLateGpuMs;
  hitchPendingTailLate = false;
  hitchPendingTailLateGpuMs = 0.0;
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
    const char *kindName =
        frameKind < Sm3dlNativeGame::kRenderFrameKindCount
            ? Sm3dlNativeGame::kRenderFrameKindNames[frameKind].data()
            : "?";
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
                                              (tailLate && tailLateGpuMs > 0.0) ? tailLateGpuMs : spikeGpuMs,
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
                                              spikeRenderWaitMs,
                                              pacerWaitMs,
                                              drsScaleNow,
                                              kindName,
                                              tailLate,
                                              static_cast<int8_t>(prepassUsedNow ? 1 : 0),
                                              hitchGuestSpike.MaxAotEntryPc,
                                              hitchGuestSpike.MaxAotExitPc,
                                              hitchGuestSpike.MaxAotThreadEntryPc,
                                              static_cast<float>(hitchGuestSpike.MaxAotNanoseconds) / 1.0e6F,
                                              hitchGuestSpike.MaxSvcImmediate,
                                              hitchGuestSpike.MaxSvcPc,
                                              static_cast<float>(hitchGuestSpike.MaxSvcNanoseconds) / 1.0e6F,
                                              hitchInputDelayMs,
                                              hitchGuestSpike.MaxSvcName[0] != '\0'
                                                  ? hitchGuestSpike.MaxSvcName.data()
                                                  : nullptr};
    if (auto line = hitchRecorder.Observe(now, hitchPresents, 1000.0 / rateHz, sample)) {
      (void)hitchWriter->Push(std::move(*line));
      for (size_t cause = 0U; cause < hitchCounts.size(); ++cause)
        hitchCounts[cause].store(
            hitchRecorder.Count(static_cast<Sm3dlNativeGame::HitchCause>(cause)),
            std::memory_order_relaxed);
    }
    hitchGpuLateEvents.store(hitchRecorder.GpuLateTotal(), std::memory_order_relaxed);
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
    spikePending->GuestTopEntryPc = hitchGuestSpike.MaxAotEntryPc;
    spikePending->GuestTopExitPc = hitchGuestSpike.MaxAotExitPc;
    spikePending->GuestTopThreadPc = hitchGuestSpike.MaxAotThreadEntryPc;
    spikePending->GuestTopMs =
        static_cast<float>(hitchGuestSpike.MaxAotNanoseconds) / 1.0e6F;
    spikePending->SvcTopImm = hitchGuestSpike.MaxSvcImmediate;
    spikePending->SvcTopPc = hitchGuestSpike.MaxSvcPc;
    spikePending->SvcTopMs =
        static_cast<float>(hitchGuestSpike.MaxSvcNanoseconds) / 1.0e6F;
    spikePending->SvcTopName = hitchGuestSpike.MaxSvcName;
    spikePending->InputDelayMs =
        hitchInputDelayMs > 0.0 ? static_cast<float>(hitchInputDelayMs) : 0.0F;
    spikePending->DelayCapMs = static_cast<float>(hitchDelayCapMs);
    spikePending->PassBusyHighWaterMs = static_cast<float>(hitchPassBusyHighWaterMs);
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
  char line[640];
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
#if defined(__SWITCH__)
  asyncPrePrepareThreadHandle.store(static_cast<uint32_t>(threadGetCurHandle()),
                                    std::memory_order_release);
#endif
  for (;;) {
    std::shared_ptr<const Sm3dlNativeGame::Sm3dlPicaVisualFrame> prev;
    std::shared_ptr<Sm3dlNativeGame::Sm3dlPicaVisualFrame> cur;
    int leadMode = 0;
    bool stage2 = false;
    {
      std::unique_lock lock(prePrepareMutex);
      prePrepareCv.wait(lock, [&] {
        return prePrepareClosed ||
               Sm3dlNativeGame::CanStartAsyncStepPrePrepare(
                   pendingPrePrepareFrame != nullptr,
                   asyncPrePrepareLatestFrame != nullptr,
                   interpolationBypassForPrePrepare.load(
                       std::memory_order_acquire),
                   asyncCompletedStep.Frame != nullptr,
                   Sm3dlNativeGame::Sm3dlPicaVisualLeadMode(),
                   pendingPrePrepareFrame != nullptr
                       ? pendingPrePrepareFrame->Sequence
                       : 0U,
                   pendingPrePrepareExpectedPrevSeq,
                   asyncPrePrepareLatestFrame != nullptr
                       ? asyncPrePrepareLatestFrame->Sequence
                       : 0U);
      });
      if (prePrepareClosed) break;
      prev = asyncPrePrepareLatestFrame;
      cur = std::move(pendingPrePrepareFrame);
      pendingPrePrepareExpectedPrevSeq = 0U;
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
      Sm3dlNativeGame::NoteSwitchThreadCore();
      transitionPrepared = asyncPreparedTransition.Prepare(
          *prev, *cur, &asyncInterpolationTiming);
      prepMs = FastSecondsSince(prepStart) * 1000.0;
      if (stage2 && transitionPrepared &&
          !asyncPreparedTransition.SampleViewsWholeFrame(0.0F)) {
        // Stage 1 (Resolve + Prepare) already ran in parallel with Core 2's
        // ExecuteVisualSample; wait only until Core 2 finishes reading
        // visualFrameSampleScratch so Stage 2 samples directly into it (no
        // double-buffer swap), keeping VerbatimSerial aligned with F_N.
        bool canRunStage2 = false;
        {
          std::unique_lock lock(prePrepareMutex);
          prePrepareCv.wait(lock, [&] {
            return !sampleScratchInUse || prePrepareClosed;
          });
          if (!prePrepareClosed) {
            asyncPrePrepareSampling = true;
            canRunStage2 = true;
          }
        }
        if (canRunStage2) {
          const auto sampleStart = FastClockNow();
          sampleReady = asyncPreparedTransition.Sample(
              *prev, *cur, 0.0F, visualFrameSampleScratch,
              &asyncInterpolationTiming);
          sampleMs = FastSecondsSince(sampleStart) * 1000.0;
          sampled = true;
          {
            std::lock_guard lock(prePrepareMutex);
            asyncPrePrepareSampling = false;
          }
          prePrepareDoneCv.notify_all();
        }
      }
    }
    Sm3dlNativeGame::NoteSwitchThreadCore();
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
#if defined(__SWITCH__)
  asyncPrePrepareThreadHandle.store(0U, std::memory_order_release);
#endif
}

void NativeA32WindowSession::PublishAsyncLatestFrame(
    const std::shared_ptr<const Sm3dlNativeGame::Sm3dlPicaVisualFrame>& frame) noexcept {
  {
    std::lock_guard lock(prePrepareMutex);
    asyncPrePrepareLatestFrame = frame;
    if (!asyncPrePrepareRunning) {
      const uint64_t currentEpoch = preparedVisualTransition.TemporalHistoryEpoch();
      if (currentEpoch > historySyncEpoch) {
        asyncPreparedTransition.SyncTemporalHistoryFrom(preparedVisualTransition);
        historySyncEpoch = currentEpoch;
      }
    }
  }
  if (frame != nullptr && asyncPrePrepareThread.joinable()) {
    prePrepareCv.notify_one();
  }
}

void NativeA32WindowSession::PublishPendingPrePrepare(
    const std::shared_ptr<Sm3dlNativeGame::Sm3dlPicaVisualFrame>& frame,
    uint64_t expectedPrevSeq) {
  if (!stepPrePrepareEnabled ||
      renderStream.CurrentMode() !=
          Sm3dlNativeGame::NativeRenderCommandStream::Mode::Worker) {
    return;
  }
  const bool bypass =
      interpolationBypassForPrePrepare.load(std::memory_order_acquire);
  {
    std::lock_guard lock(prePrepareMutex);
    if (prePrepareClosed) return;
    if (bypass || frame == nullptr) {
      pendingPrePrepareFrame.reset();
      pendingPrePrepareExpectedPrevSeq = 0U;
    } else {
      pendingPrePrepareFrame = frame;
      pendingPrePrepareExpectedPrevSeq = expectedPrevSeq;
    }
  }
  if (!bypass && frame != nullptr) {
    prePrepareCv.notify_one();
  }
}

bool NativeA32WindowSession::ConsumeAsyncPrePreparedStep(
    const std::shared_ptr<Sm3dlNativeGame::Sm3dlPicaVisualFrame>& completedFrame,
    bool allowConsume,
    PrePreparedStepState& outStep) noexcept {
  if (!asyncPrePrepareThread.joinable()) return false;
  // Non-step frames (completedFrame == nullptr, allowConsume == false) only
  // sample immutable previousVisualFrame/latestVisualFrame using Render's own
  // preparedVisualTransition, so return immediately without stalling Core 2 on
  // an in-flight pre-prepare of a future step frame.
  if (!allowConsume && completedFrame == nullptr) return false;
  std::unique_lock lock(prePrepareMutex);
  // Wait for any in-flight StepPrePrepare Resolve+Prepare+Sample to finish
  // before Core 2 accesses completedFrame, latestVisualFrame, or swaps
  // transition scratch.
  if (asyncPrePrepareRunning) {
    const auto waitStart = FastClockNow();
    const uint32_t handle =
        asyncPrePrepareThreadHandle.load(std::memory_order_acquire);
    if (handle != 0U) {
      Sm3dlNativeGame::BoostSwitchStepPrePreparePriority(handle, true);
    }
    prePrepareDoneCv.wait(lock, [&] {
      return !asyncPrePrepareRunning || prePrepareClosed;
    });
    if (handle != 0U && !prePrepareClosed) {
      Sm3dlNativeGame::BoostSwitchStepPrePreparePriority(handle, false);
    }
    lastStepPrePrepareWaitMs += FastSecondsSince(waitStart) * 1000.0;
  }
  if (completedFrame != nullptr &&
      pendingPrePrepareFrame != nullptr &&
      pendingPrePrepareFrame->Sequence <= completedFrame->Sequence) {
    pendingPrePrepareFrame.reset();
    pendingPrePrepareExpectedPrevSeq = 0U;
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
    // O(1) pointer swap keeps the newest temporal history on Core 1's
    // asyncPreparedTransition with zero deep vector copies on Core 2; if Core 2
    // ever falls back to synchronous Prepare(), it syncs lazily from
    // asyncPreparedTransition first.
    preparedVisualTransition.SwapTemporalHistoryWith(asyncPreparedTransition);
    historySyncEpoch = asyncPreparedTransition.TemporalHistoryEpoch();
    if (outStep.Sampled) {
      sampleScratchInUse = true;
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
    if (allowConsume) {
      ++prePreparePolicy.Stats.DiscardedMismatch;
    }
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
    pendingPrePrepareExpectedPrevSeq = 0U;
    asyncPrePrepareLatestFrame.reset();
  }
  prePrepareCv.notify_all();
  prePrepareDoneCv.notify_all();
  if (asyncPrePrepareThread.joinable()) {
    asyncPrePrepareThread.join();
  }
  asyncPrePrepareSampling = false;
  sampleScratchInUse = false;
  asyncCompletedStep = {};
  asyncPreparedTransition.Reset();
  historySyncEpoch = 0U;
}

void NativeA32WindowSession::ClearPrePreparedStep() noexcept {
  if (prePreparedStep.Frame != nullptr) {
    preparedVisualTransition.Reset();
  }
  prePreparedStep = {};
  droppedInterpolationOnLatestStep = false;
  interpolationBypassForPrePrepare.store(false, std::memory_order_release);
  std::unique_lock lock(prePrepareMutex);
  pendingPrePrepareFrame.reset();
  pendingPrePrepareExpectedPrevSeq = 0U;
  asyncPrePrepareLatestFrame.reset();
  if (asyncPrePrepareRunning) {
    const uint32_t handle =
        asyncPrePrepareThreadHandle.load(std::memory_order_acquire);
    if (handle != 0U) {
      Sm3dlNativeGame::BoostSwitchStepPrePreparePriority(handle, true);
    }
    prePrepareDoneCv.wait(lock, [&] {
      return !asyncPrePrepareRunning || prePrepareClosed;
    });
    if (handle != 0U && !prePrepareClosed) {
      Sm3dlNativeGame::BoostSwitchStepPrePreparePriority(handle, false);
    }
  }
  asyncCompletedStep = {};
  asyncPreparedTransition.Reset();
  historySyncEpoch = 0U;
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


} // namespace Sm3dlA32Window
