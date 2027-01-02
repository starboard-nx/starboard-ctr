#pragma once

// Dynamic resolution of the top-screen scene (config/dynamic_resolution).
//
// tour17 (pgo5l, 2026-10-23): the Water Temple is GPU-bound at scale 3: a
// step frame costs ~14.8 ms of GPU, so the step + in-between pair (~29.6 ms
// measured, plus ~2.5-3 ms the timer does not see) misses the 33.3 ms of two
// refreshes and the interpolation governor drops almost every in-between
// frame (55 FPS, 10 interpolated against 65 held per 150 frames). Drawing
// the scene a little smaller there (2.75, 2.5 ...) makes the pair fit; the
// areas that already fit keep the configured scale.
//
// The controller watches the GPU time of the step frames (the same
// stall-free GL_TIMESTAMP measure the governor learns,
// sm3dl_native_gpu_frame_timer.h; no render-thread time: a smaller image
// only saves GPU work) and moves the scale in steps of 0.25 between
// MaxScale (config/resolution_scale) and MinScale:
//   down - the pair (twice the step frame while interpolating: both are one
//          replay of the same scene) stays above DownFraction of the budget
//          for DownAfter step frames in a row;
//   up   - the pair the next scale up would cost (the pixel model below)
//          stays at or under UpFraction for UpAfter step frames in a row.
// After every change SettleSteps results are discarded (the GPU timestamps
// arrive up to 8 frames late and still describe the old scale) and the
// average starts again. An up step that has to come back down within
// BounceWindow step frames doubles the wait before trying that level again
// (up to MaxBackoff times UpAfter); a level that held for BounceWindow
// returns to UpAfter.
//
// Cost model of one replay at scale s against the current scale c: a fixed
// part (vertex work, state, scanout) plus the pixel part scaled by the area,
// cost(s) = cost(c) * (F + (1 - F) * (s / c)^2), F = FixedFraction (the
// governor's initial guess for the reduced in-between frame, 0.35).
//
// tour19 (pgo5n, 2026-10-23): the controller only saw the timer's GPU pair
// (~26 ms in the Water Temple, under 85% of 33.3) while the governor was
// already dropping in-between frames there: the timer misses ~2.5-3 ms of
// GPU per pair (lesson 37; the governor's cost counts the acquire wait,
// where that hidden work shows). Since then the controller decides on the
// governor's terms:
//   - HiddenGpuMs is added to every pair before the comparisons;
//   - a step result while the governor sheds in-between frames (its level
//     below the preferred one, or the cadence governor's locked 30) counts
//     as over budget when the GPU is a real part of the pair (GPU pair at
//     least GpuBoundFraction of the budget; a CPU-bound pair gains nothing
//     from fewer pixels);
//   - no up step while the governor sheds.
// Calibration (perf.txt of tour17/tour19 at 3x, windows by GPU pair): the
// governor drops 0-2% of the in-between frames under 24 ms, 3-9% at 24-28,
// 13-28% at 28-30 and 33-80% above. Down at pair + 3 > 28.3 (pair > 25.3),
// up when the pair predicted at the scale above + 3 <= 26.7 (pair <= 23.7).
//
// Pure logic (no GL, no clock): sm3dl_native_dynamic_resolution_tests.cpp.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <cstddef>
#include <cstdint>
#include <string_view>

namespace Sm3dlNativeGame {

struct DynamicResolutionConfig {
  // config/resolution_scale (the allocated images) and the lowest scale.
  float MaxScale = 3.0F;
  float MinScale = 2.25F;
  float StepScale = 0.25F;
  // Fractions of the pair budget (two refresh periods while interpolating).
  // tour15: GPU pairs up to ~27-28 ms of 33.3 kept 59+ FPS, 29-33 did not.
  double DownFraction = 0.85;
  double UpFraction = 0.80;
  uint32_t DownAfter = 3U;
  uint32_t UpAfter = 60U;
  uint32_t SettleSteps = 5U;
  uint32_t BounceWindow = 180U;
  uint32_t MaxBackoff = 8U;
  double FixedFraction = 0.35;
  // GPU work the timer does not see, per pair (lesson 37; tour17/tour19).
  double HiddenGpuMs = 3.0;
  // Governor shedding counts as over only with a GPU pair at least this
  // fraction of the budget.
  double GpuBoundFraction = 0.65;
  // Sporadic GPU tail misses (early_tail_late: GPU missed scanout deadline even
  // when average GPU ms looks under budget because guest + peak GPU > 16.7 ms).
  // Step down once TailLateDownCount GPU-bound late tails occur within
  // TailLateWindowSteps, and hold up-steps for TailLateHoldUpSteps after any miss.
  // TailLateGpuFloorFraction (> 0): minimum total pairMs (incl. HiddenGpuMs) as
  // a fraction of budget required for a tailLate signal to count as GPU overload
  // (0 falls back to GpuBoundFraction). Prevents healthy 60 FPS pipelined frames
  // (e.g. 10.67 ms GPU on a 20 Hz overworld map) from resetting TailLateHoldUpSteps
  // and permanently trapping DRS at MinScale (2.50x).
  uint32_t TailLateWindowSteps = 150U;
  uint32_t TailLateDownCount = 2U;
  uint32_t TailLateHoldUpSteps = 180U;
  double TailLateGpuFloorFraction = 0.0;
  // Pin at MinScale inside the MaxScale allocation ("fixed=3" in config), for
  // deterministic sub-rectangle / direct-scanout verification on fast GPUs.
  bool PinMinScale = false;
  // Optional initial scale (0 = start at MaxScale). Clamped to [MinScale, MaxScale]
  // when not pinned; DRS climbs smoothly back up to MaxScale whenever GPU headroom
  // permits so heavy docked boot scenes avoid initial MaxScale overrun bursts.
  float InitialScale = 0.0F;
  // Fast-attack peak protection (0 / false disables, preserving legacy EMA):
  // - EmergencyDownFraction: raw pairMs (with HiddenGpuMs) at or above this
  //   fraction of budget steps down 1 level once EmergencyAfter consecutive
  //   emergency/severe frames occur when GPU-bound.
  // - SevereDownFraction: raw pairMs at or above this fraction steps down 2
  //   levels once EmergencyAfter consecutive emergency/severe frames occur
  //   when GPU-bound (e.g. sudden boss/cutscene particle storms).
  // - EmergencyAfter: consecutive emergency/severe frames required before
  //   firing an immediate emergency/severe drop (default 1 preserves legacy).
  // - OutlierPairBudgetMultiple: when > 0, ignore totalPairMs above this
  //   multiple of budget (e.g. OS/capture/screenshot stalls) without
  //   poisoning EMA, tail-late hold-up, or stepping down, for at most
  //   kDrsMaxConsecutiveOutlierDiscards step frames in a row; a longer run
  //   is a real GPU overload and is observed like any other sample.
  // - DownSettleSteps: settle steps after a down-step (0 uses SettleSteps).
  // - TailLateImmediateAboveDown: step down immediately on the first GPU-bound
  //   late tail when raw pairMs >= DownFraction * budget.
  // Up-step hold window (in observed step frames) armed on StageChanged
  // transitions so crossing a stage/region boundary never bounces DRS back up
  // before the new area settles, while still permitting down-steps.
  uint32_t StageChangeHoldUpSteps = 120U;
  double EmergencyDownFraction = 0.0;
  double SevereDownFraction = 0.0;
  uint32_t EmergencyAfter = 1U;
  double OutlierPairBudgetMultiple = 0.0;
  uint32_t DownSettleSteps = 0U;
  bool TailLateImmediateAboveDown = false;
};

// Default lowest scale: three steps below the configured one (3 -> 2.25).
inline constexpr float kDynamicResolutionDefaultSteps = 3.0F;

// Texture/shader upload burst and cold-start warmup suppression thresholds for
// dynamic resolution. Catches HD replacement / GPU upscaling bursts even when
// TexturesCreated delta is 0 (in-place upgrades), while ignoring cheap
// (< 0.3 ms) dynamic subtile blits during steady gameplay.
inline constexpr uint64_t kDrsUploadTexCreateMinNs = 1'500'000ULL;
inline constexpr uint64_t kDrsUploadProgLoadMinNs = 500'000ULL;
inline constexpr uint32_t kDrsWarmupGraceFrames = 16U;
inline constexpr uint32_t kDrsUploadGraceFrames = 2U;
inline constexpr uint32_t kDrsMaxConsecutiveUploadSuppressFrames = 30U;
inline constexpr uint32_t kDrsShaderCompileGraceFrames = 4U;
inline constexpr uint32_t kDrsMaxConsecutiveShaderCompileSuppressFrames = 240U;
// Longest run of step samples above OutlierPairBudgetMultiple that is
// discarded as a stall (capture, screenshot, OS hitch). The next sample in
// the same run is a sustained GPU overload and is observed.
inline constexpr uint32_t kDrsMaxConsecutiveOutlierDiscards = 3U;
// Sustained raw early-tail scanout misses (TailFence missed swap without
// compositor acquire wait, even when GPU busy alone is 13-15.3 ms) trigger a
// clean 1-step DRS fallback once clocks are maxed so persistent scanout misses
// (e.g. 150/150 early_tail_late at 3.00x) cannot persist in live gameplay.
inline constexpr uint32_t kDrsSustainedRawTailMissWindowSteps = 30U;
inline constexpr uint32_t kDrsSustainedRawTailMissDownCount = 12U;
inline constexpr double kDrsSustainedRawTailMissGpuFloorFraction = 0.78;
// Default up-step hold window after StageChanged (~2 s at native 60 Hz; 60
// step frames = 120 display frames = ~2 s in 30->60 interpolated mode).
inline constexpr uint32_t kDrsStageChangeHoldUpSteps = 120U;
inline constexpr uint32_t kDrsStageChangeHoldUpStepsInterpolated = 60U;
// Trailing frames exempt from DRS sampling after a depth-prepass state toggle
// or exiting a Trial/Check block so lagged GPU timestamps cannot poison DRS.
inline constexpr uint32_t kDrsPrepassToggleGraceFrames = 4U;
// Consecutive non-locked-30 Step frames required to recognize unpaired native
// 60 Hz presentation (e.g. native 60 FPS non-stage 3D menus/maps inside a
// 30->60 interpolated session) and apply the single-refresh 16.67 ms budget.
inline constexpr uint32_t kDrsUnpairedNativeStepThreshold = 4U;
inline constexpr uint32_t kDrsEmptyStageActive3dThreshold = 30U;

// Tracks depth-prepass Trial/Check blocks and prepass ON/OFF toggle transitions
// so DRS sampling skips probe/transition frames (while still letting the
// depth-prepass tuner itself consume every frame's GPU timestamp).
struct DynamicResolutionPrepassExemptTracker {
  bool HasLastPrepassState = false;
  bool LastPrepassUsed = false;
  bool LastTrialOrCheck = false;
  uint32_t ToggleGraceRemaining = 0U;

  void Reset() noexcept {
    HasLastPrepassState = false;
    LastPrepassUsed = false;
    LastTrialOrCheck = false;
    ToggleGraceRemaining = 0U;
  }

  // Called once per rendered picture at frame tag time.
  // Returns true when this picture must be exempt from DRS sampling.
  [[nodiscard]] bool ObserveFrame(bool prepassUsedNow,
                                  bool trialOrCheckNow) noexcept {
    const bool toggled =
        (HasLastPrepassState && prepassUsedNow != LastPrepassUsed) ||
        (LastTrialOrCheck && !trialOrCheckNow);
    HasLastPrepassState = true;
    LastPrepassUsed = prepassUsedNow;
    LastTrialOrCheck = trialOrCheckNow;
    if (toggled) {
      ToggleGraceRemaining = kDrsPrepassToggleGraceFrames;
    }
    const bool exempt = trialOrCheckNow || ToggleGraceRemaining > 0U;
    if (!trialOrCheckNow && ToggleGraceRemaining > 0U) {
      --ToggleGraceRemaining;
    }
    return exempt;
  }
};

// Detects when a 30->60 interpolated session is presenting unpaired native-rate
// Step frames (every refresh is a Step with no in-between pictures and cadence
// is not locked to 30 Hz) so DRS evaluates each frame against the single-frame
// 16.67 ms budget rather than a 33.33 ms pair budget.
struct DynamicResolutionPairingTracker {
  uint32_t ConsecutiveUnpairedSteps = 0U;
  bool UnpairedNativeActive = false;

  void Reset() noexcept {
    ConsecutiveUnpairedSteps = 0U;
    UnpairedNativeActive = false;
  }

  [[nodiscard]] bool ObserveRenderedFrame(bool isStepFrame,
                                          bool isThirtyLockedStep) noexcept {
    if (isThirtyLockedStep || !isStepFrame) {
      ConsecutiveUnpairedSteps = 0U;
      UnpairedNativeActive = false;
      return false;
    }
    if (ConsecutiveUnpairedSteps < kDrsUnpairedNativeStepThreshold) {
      ++ConsecutiveUnpairedSteps;
    }
    if (ConsecutiveUnpairedSteps >= kDrsUnpairedNativeStepThreshold) {
      UnpairedNativeActive = true;
    }
    return UnpairedNativeActive;
  }
};

struct DynamicResolutionEmptyStage3dTracker {
  uint32_t ConsecutiveActive3dFrames = 0U;
  bool Active3dEmptyStage = false;

  void Reset() noexcept {
    ConsecutiveActive3dFrames = 0U;
    Active3dEmptyStage = false;
  }

  [[nodiscard]] bool ObserveFrame(bool stageNameEmpty,
                                  bool has3dDraws,
                                  bool hardResetCondition,
                                  bool transientHoldCondition) noexcept {
    if (!stageNameEmpty || !has3dDraws || hardResetCondition) {
      Reset();
      return false;
    }
    if (transientHoldCondition) {
      return Active3dEmptyStage;
    }
    if (ConsecutiveActive3dFrames < kDrsEmptyStageActive3dThreshold) {
      ++ConsecutiveActive3dFrames;
    }
    if (ConsecutiveActive3dFrames >= kDrsEmptyStageActive3dThreshold) {
      Active3dEmptyStage = true;
    }
    return Active3dEmptyStage;
  }
};

[[nodiscard]] constexpr bool IsDynamicResolutionUploadBurst(
    uint64_t texturesNew, uint64_t programsNew, uint64_t textureCreateDeltaNs,
    uint64_t programLoadDeltaNs, bool shaderCompileActive) noexcept {
  return shaderCompileActive || texturesNew > 0U || programsNew > 0U ||
         textureCreateDeltaNs >= kDrsUploadTexCreateMinNs ||
         programLoadDeltaNs >= kDrsUploadProgLoadMinNs;
}

// Advances one bounded burst-suppression window (e.g. texture-upload bursts
// capped at 30 frames or on-console shader compiles capped at 240 frames)
// with trailing grace frames after the burst finishes.
[[nodiscard]] inline bool AdvanceDynamicResolutionBurstSuppression(
    bool activeNow, uint32_t graceFramesOnActive, uint32_t maxConsecutiveFrames,
    uint32_t &graceRemaining, uint32_t &consecutiveFrames) noexcept {
  const bool rawActive = activeNow || graceRemaining > 0U;
  if (activeNow) {
    graceRemaining = graceFramesOnActive;
  } else if (graceRemaining > 0U) {
    --graceRemaining;
  }
  if (rawActive) {
    if (consecutiveFrames < maxConsecutiveFrames) {
      ++consecutiveFrames;
      return true;
    }
    return false;
  }
  consecutiveFrames = 0U;
  return false;
}

// Applies the backend- and pacing-specific dynamic resolution tuning profile.
// Pair-budget pressure (console flight logs, 2026-12-31): on heavy stages
// the step frame's GPU time was about 12.0 ms, under every solo GPU
// threshold of the controller, while the serial chain of one step (game
// thread 16.4 + render thread 5.8 + GPU 12.0 = 34.2 ms) overran the 33.3 ms
// pair: 229 missed refreshes and 78 two-frame (50 ms) cascades with the
// scale held at its maximum through 65 hitches in a row. When the pair is
// late for kDrsPairPressureMinLatePairs step results in a row AND the GPU is
// a real part of it (step GPU >= kDrsPairPressureMinStepGpuMs, so fewer
// pixels do buy back time), the controller is shown the chain's overrun
// instead of the GPU pair alone. Capped at kDrsPairPressureCapFraction of
// the budget minus HiddenGpuMs (the controller adds it back): one level at
// a time, never the two-level severe drop. On-time pairs are untouched.
inline constexpr double kDrsPairPressureMinStepGpuMs = 9.5;
inline constexpr uint32_t kDrsPairPressureMinLatePairs = 2U;
inline constexpr double kDrsPairPressureCapFraction = 1.04;

// Finite and >= 0 by the exponent bits (the Switch build folds isfinite).
[[nodiscard]] inline bool DrsPressureValueUsable(double value) noexcept {
  uint64_t bits = 0;
  std::memcpy(&bits, &value, sizeof bits);
  return ((bits >> 52) & 0x7FFU) != 0x7FFU && value >= 0.0;
}

// pairGpuMs: what ObservePair would be given (the paired GPU cost).
// stepGpuMs: the step frame's GPU time. gameMs / renderMs: the game thread's
// and the render thread's busy time of that step. budgetMs: the pair budget.
// consecutiveLatePairs: step results in a row whose tail missed the swap
// (this one included; 0 when this one was on time).
[[nodiscard]] inline double EffectiveDrsPressureMsForPair(
    double pairGpuMs, double stepGpuMs, double gameMs, double renderMs,
    double budgetMs, uint32_t consecutiveLatePairs,
    double hiddenGpuMs = 0.0) noexcept {
  if (consecutiveLatePairs < kDrsPairPressureMinLatePairs)
    return pairGpuMs;
  if (!DrsPressureValueUsable(pairGpuMs) || !DrsPressureValueUsable(stepGpuMs) ||
      !DrsPressureValueUsable(gameMs) || !DrsPressureValueUsable(renderMs) ||
      !DrsPressureValueUsable(budgetMs) || !(budgetMs > 0.0))
    return pairGpuMs;
  if (stepGpuMs < kDrsPairPressureMinStepGpuMs)
    return pairGpuMs;
  const double chainMs = gameMs + renderMs + stepGpuMs;
  if (!(chainMs > budgetMs))
    return pairGpuMs;
  const double hidden =
      DrsPressureValueUsable(hiddenGpuMs) ? hiddenGpuMs : 0.0;
  const double capMs = kDrsPairPressureCapFraction * budgetMs - hidden;
  return std::max(pairGpuMs, std::min(chainMs, capMs));
}

// Keeps the late streak between step results (render thread).
struct DrsPairPressureTracker {
  uint32_t LateStreak = 0U;
  uint64_t Applied = 0U;
  void Reset() noexcept { LateStreak = 0U; }
  [[nodiscard]] double Observe(double pairGpuMs, double stepGpuMs,
                               double gameMs, double renderMs,
                               double budgetMs, bool lateNow,
                               double hiddenGpuMs = 0.0) noexcept {
    if (lateNow) {
      if (LateStreak < 0xFFFFFFFFU)
        ++LateStreak;
    } else {
      LateStreak = 0U;
    }
    const double pressure = EffectiveDrsPressureMsForPair(
        pairGpuMs, stepGpuMs, gameMs, renderMs, budgetMs, LateStreak,
        hiddenGpuMs);
    if (pressure != pairGpuMs)
      ++Applied;
    return pressure;
  }
};

// Leaves DynamicResolutionConfig's default struct fields untouched so legacy
// callers and GL unit tests retain their exact defaults.
inline void ApplyDynamicResolutionBackendProfile(
    DynamicResolutionConfig &cfg, bool visualInterpolationEnabled,
    bool deko3dTiming) noexcept {
  if (!visualInterpolationEnabled) {
    if (deko3dTiming) {
      cfg.HiddenGpuMs = 0.5;
      cfg.FixedFraction = 0.50;
      cfg.GpuBoundFraction = 0.65;
      cfg.DownFraction = 0.93;
      cfg.UpFraction = 0.88;
      cfg.DownAfter = 4U;
      cfg.UpAfter = 35U;
      cfg.DownSettleSteps = 3U;
      cfg.EmergencyDownFraction = 1.02;
      cfg.SevereDownFraction = 1.15;
      cfg.EmergencyAfter = 2U;
      cfg.OutlierPairBudgetMultiple = 2.5;
      cfg.TailLateImmediateAboveDown = false;
      cfg.TailLateGpuFloorFraction = 0.92;
      cfg.TailLateDownCount = 3U;
      cfg.TailLateHoldUpSteps = 45U;
      cfg.StageChangeHoldUpSteps = kDrsStageChangeHoldUpSteps;
    } else {
      cfg.HiddenGpuMs = 1.5;
      cfg.FixedFraction = 0.35;
      cfg.GpuBoundFraction = 0.52;
      cfg.DownFraction = 0.80;
      cfg.UpFraction = 0.72;
      cfg.DownAfter = 2U;
      cfg.UpAfter = 60U;
      cfg.DownSettleSteps = 3U;
      cfg.EmergencyDownFraction = 0.94;
      cfg.SevereDownFraction = 1.05;
      cfg.EmergencyAfter = 1U;
      cfg.OutlierPairBudgetMultiple = 0.0;
      cfg.TailLateImmediateAboveDown = true;
      cfg.TailLateGpuFloorFraction = 0.0;
      cfg.TailLateDownCount = 2U;
      cfg.TailLateHoldUpSteps = 180U;
      cfg.StageChangeHoldUpSteps = kDrsStageChangeHoldUpSteps;
    }
  } else {
    if (deko3dTiming) {
      cfg.HiddenGpuMs = 0.5;
      cfg.FixedFraction = 0.50;
      cfg.GpuBoundFraction = 0.65;
      cfg.DownFraction = 0.91;
      cfg.UpFraction = 0.86;
      cfg.DownAfter = 3U;
      cfg.UpAfter = 25U;
      cfg.DownSettleSteps = 3U;
      cfg.EmergencyDownFraction = 1.00;
      cfg.SevereDownFraction = 1.12;
      cfg.EmergencyAfter = 2U;
      cfg.OutlierPairBudgetMultiple = 2.5;
      cfg.TailLateImmediateAboveDown = false;
      cfg.TailLateGpuFloorFraction = 0.90;
      cfg.TailLateDownCount = 3U;
      cfg.TailLateHoldUpSteps = 25U;
      cfg.StageChangeHoldUpSteps = kDrsStageChangeHoldUpStepsInterpolated;
    } else {
      cfg.HiddenGpuMs = 3.0;
      cfg.FixedFraction = 0.35;
      cfg.GpuBoundFraction = 0.65;
      cfg.DownFraction = 0.82;
      cfg.UpFraction = 0.74;
      cfg.DownAfter = 2U;
      cfg.UpAfter = 60U;
      cfg.DownSettleSteps = 3U;
      cfg.EmergencyDownFraction = 0.96;
      cfg.SevereDownFraction = 1.08;
      cfg.EmergencyAfter = 1U;
      cfg.OutlierPairBudgetMultiple = 0.0;
      cfg.TailLateImmediateAboveDown = false;
      cfg.TailLateGpuFloorFraction = 0.0;
      cfg.TailLateDownCount = 2U;
      cfg.TailLateHoldUpSteps = 180U;
      cfg.StageChangeHoldUpSteps = kDrsStageChangeHoldUpStepsInterpolated;
    }
  }
}

[[nodiscard]] inline bool IsPausedModeMarker(const char *modeMarker) noexcept {
  if (modeMarker == nullptr || modeMarker[0] == '\0')
    return false;
  const std::string_view view(modeMarker);
  constexpr std::string_view kNeedle = "pause";
  if (view.size() < kNeedle.size())
    return false;
  for (size_t i = 0U; i + kNeedle.size() <= view.size(); ++i) {
    bool match = true;
    for (size_t j = 0U; j < kNeedle.size(); ++j) {
      const char c = view[i + j];
      const char lower = (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
      if (lower != kNeedle[j]) {
        match = false;
        break;
      }
    }
    if (match)
      return true;
  }
  return false;
}

[[nodiscard]] inline bool IsLoadingModeMarker(const char *modeMarker) noexcept {
  if (modeMarker == nullptr || modeMarker[0] == '\0')
    return false;
  const std::string_view view(modeMarker);
  constexpr std::string_view kNeedle = "load";
  if (view.size() < kNeedle.size())
    return false;
  for (size_t i = 0U; i + kNeedle.size() <= view.size(); ++i) {
    bool match = true;
    for (size_t j = 0U; j < kNeedle.size(); ++j) {
      const char c = view[i + j];
      const char lower = (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
      if (lower != kNeedle[j]) {
        match = false;
        break;
      }
    }
    if (match)
      return true;
  }
  return false;
}

// Suppresses dynamic resolution sampling while FastLoad GPU throttling (76.8 MHz)
// or its post-release clock-ramp grace window is active, while paused (Settings
// overlay, Title overlay, native Pause/MapPause, upper pause/dim scrim), during
// pause-resume / post-auto-save grace frames, during non-3D 2D loading/title
// cards or active scene transitions/fades, or during stage=none loading screens
// on titles that publish CurrentStageName. Active 3D non-stage scenes (such as
// World Map where CurrentStageName is null) must NOT be suppressed, otherwise
// DRS stays frozen at MaxScale and drops interpolation.
[[nodiscard]] inline bool ShouldSuppressDynamicResolutionSample(
    bool fastLoadActive, bool hasStageNameHook, const char *stageName,
    bool activeNonStageScene = false,
    bool pausedOrAutoSaveActive = false,
    bool non3dOrTransitionActive = false,
    bool warmupOrUploadBurstActive = false) noexcept {
  if (fastLoadActive || pausedOrAutoSaveActive || non3dOrTransitionActive ||
      warmupOrUploadBurstActive)
    return true;
  if (hasStageNameHook && !activeNonStageScene &&
      (stageName == nullptr || stageName[0] == '\0'))
    return true;
  return false;
}

[[nodiscard]] inline bool
ParseDynamicResolutionPinMinScale(std::string_view text) noexcept {
  while (!text.empty() && (text.front() == ' ' || text.front() == '\t'))
    text.remove_prefix(1U);
  return text.starts_with("fixed=") || text.starts_with("fixed ");
}

// config/dynamic_resolution: present turns it on; its text, if any, is the
// lowest scale ("2.25", "2,5", or "fixed=3" to hold that sub-rectangle scale;
// multiples of 0.25, from 1 up to maxScale). Empty or unreadable: three steps
// below maxScale (at least 1). A value at or above maxScale leaves nothing to
// vary (MinScale == MaxScale).
[[nodiscard]] inline float ParseDynamicResolutionMinScale(
    std::string_view text, float maxScale) noexcept {
  const float fallback =
      std::max(1.0F, maxScale - kDynamicResolutionDefaultSteps * 0.25F);
  while (!text.empty() && (text.front() == ' ' || text.front() == '\t'))
    text.remove_prefix(1U);
  if (text.starts_with("fixed=") || text.starts_with("fixed "))
    text.remove_prefix(6U);
  while (!text.empty() && (text.front() == ' ' || text.front() == '\t'))
    text.remove_prefix(1U);
  double value = 0.0, divisor = 1.0;
  bool digits = false, point = false;
  for (const char c : text) {
    if (c >= '0' && c <= '9') {
      digits = true;
      if (point) {
        divisor *= 10.0;
        value += (c - '0') / divisor;
      } else {
        value = value * 10.0 + (c - '0');
      }
    } else if ((c == '.' || c == ',') && !point) {
      point = true;
    } else if (c == '\r' || c == '\n' || c == ' ' || c == '\t') {
      break;
    } else {
      return fallback;
    }
  }
  if (!digits)
    return fallback;
  const float scale = static_cast<float>(std::round(value * 4.0) / 4.0);
  if (scale < 1.0F)
    return fallback;
  return std::min(scale, maxScale);
}

struct DynamicResolutionStats {
  uint64_t Steps = 0;    // step-frame GPU results observed
  uint64_t Changes = 0;  // scale changes (down + up)
  uint64_t Downs = 0;
  uint64_t Ups = 0;
  uint64_t Bounces = 0;  // up steps undone within BounceWindow
  uint64_t Shedding = 0; // results counted over because the governor shed
  uint64_t Outliers = 0; // results discarded as stall outliers
};

class DynamicResolutionController {
public:
  // pairBudgetMs: two presentation periods (33.3 ms at 60 Hz).
  void Configure(const DynamicResolutionConfig &config,
                 double pairBudgetMs) noexcept {
    mConfig = config;
    if (!(mConfig.StepScale > 0.0F))
      mConfig.StepScale = 0.25F;
    mConfig.MaxScale = std::max(1.0F, mConfig.MaxScale);
    mConfig.MinScale = std::clamp(mConfig.MinScale, 1.0F, mConfig.MaxScale);
    mLevels = static_cast<uint32_t>(std::floor(
        (mConfig.MaxScale - mConfig.MinScale) / mConfig.StepScale + 1.0e-3));
    mLevels = std::min<uint32_t>(mLevels, kMaxLevels - 1U);
    mBudgetMs = pairBudgetMs > 0.0 ? pairBudgetMs : 1000.0 / 30.0;
    if (mConfig.PinMinScale) {
      mLevel = mLevels;
    } else if (mConfig.InitialScale > 0.0F && mConfig.InitialScale < mConfig.MaxScale) {
      const float clamped =
          std::clamp(mConfig.InitialScale, mConfig.MinScale, mConfig.MaxScale);
      const uint32_t level = static_cast<uint32_t>(
          std::floor((mConfig.MaxScale - clamped) / mConfig.StepScale + 0.5));
      mLevel = std::min(level, mLevels);
    } else {
      mLevel = 0U;
    }
    mAverageMs = 0.0;
    mSettle = 0U;
    mOver = 0U;
    mEmergencyOver = 0U;
    mUnder = 0U;
    mSinceUp = 0U;
    mLastWasUp = false;
    mTailLateWindowSteps = 0U;
    mTailLateWindowCount = 0U;
    mTailLateHoldUp = 0U;
    mStageChangeHoldUp = 0U;
    mWasFreezeDown = false;
    mOutlierStreak = 0U;
    mBackoff.fill(1U);
  }

  // Updates the active frame/pair budget (e.g. switching between paired 30->60
  // 33.33 ms and unpaired native 60 Hz 16.67 ms) while preserving the current
  // scale level, bounce backoff table, and stage-change hold window.
  void SetBudgetMs(double budgetMs) noexcept {
    uint64_t bits = 0;
    std::memcpy(&bits, &budgetMs, sizeof bits);
    if (((bits >> 52) & 0x7FFU) == 0x7FFU || !(budgetMs > 0.0)) {
      return;
    }
    if (std::fabs(budgetMs - mBudgetMs) <= 1.0e-3) {
      return;
    }
    mBudgetMs = budgetMs;
    mAverageMs = 0.0;
    mOver = 0U;
    mEmergencyOver = 0U;
    mUnder = 0U;
  }

  // Arms an up-step hold window after StageChanged transitions (defaulting to
  // StageChangeHoldUpSteps when holdSteps == 0). Suppresses upward scale steps
  // until the hold expires while still allowing emergency/sustained down-steps.
  void NotifyStageChange(uint32_t holdSteps = 0U) noexcept {
    const uint32_t steps =
        holdSteps > 0U ? holdSteps : mConfig.StageChangeHoldUpSteps;
    if (steps > mStageChangeHoldUp) {
      mStageChangeHoldUp = steps;
    }
    mUnder = 0U;
  }
  [[nodiscard]] uint32_t StageChangeHoldUpRemaining() const noexcept {
    return mStageChangeHoldUp;
  }

  // Level 0 is MaxScale; level n is n steps below.
  [[nodiscard]] float Scale() const noexcept { return ScaleOf(mLevel); }
  [[nodiscard]] float ScaleOf(uint32_t level) const noexcept {
    return std::max(mConfig.MinScale,
                    mConfig.MaxScale -
                        static_cast<float>(level) * mConfig.StepScale);
  }
  [[nodiscard]] uint32_t Level() const noexcept { return mLevel; }
  [[nodiscard]] uint32_t LowestLevel() const noexcept { return mLevels; }
  [[nodiscard]] double AveragePairMs() const noexcept { return mAverageMs; }
  [[nodiscard]] double BudgetMs() const noexcept { return mBudgetMs; }
  [[nodiscard]] const DynamicResolutionStats &Stats() const noexcept {
    return mStats;
  }
  [[nodiscard]] const DynamicResolutionConfig &Config() const noexcept {
    return mConfig;
  }
  // Stall outliers discarded in a row (at most
  // kDrsMaxConsecutiveOutlierDiscards); 0 after any normal sample.
  [[nodiscard]] uint32_t OutlierStreak() const noexcept {
    return mOutlierStreak;
  }
  // A stage change or any other stretch of suppressed samples ends a run of
  // stall outliers: the next stall gets the full allowance again.
  void ResetOutlierStreak() noexcept { mOutlierStreak = 0U; }

  // Relative cost of one replay at scale `to` against scale `from`.
  [[nodiscard]] double CostRatio(float from, float to) const noexcept {
    if (!(from > 0.0F))
      return 1.0;
    const double area = static_cast<double>(to) / from;
    return mConfig.FixedFraction + (1.0 - mConfig.FixedFraction) * area * area;
  }

  // The pair the next scale up would cost (0 at the top).
  [[nodiscard]] double PredictedUpPairMs() const noexcept {
    if (mLevel == 0U || mAverageMs <= 0.0)
      return 0.0;
    return mAverageMs * CostRatio(Scale(), ScaleOf(mLevel - 1U));
  }

  // One step frame's pair cost at the current scale (ms of GPU, as the
  // timer measures it; HiddenGpuMs is added here). governorShedding: the
  // interpolation/cadence governor is dropping in-between frames now.
  // tailLate: the GPU missed the display swap deadline on this frame (early_tail_late).
  // Returns true when the scale changed.
  // - governorShedding: the interpolation pacing governor is shedding.
  // - tailLate: Deko3D early-tail fence had not finished before swap.
  // - freezeUp: blocks upward resolution steps (e.g. during low-draw pause/dim
  //   frames) so resuming gameplay keeps the active gameplay DRS scale.
  // - freezeDown: blocks downward resolution steps while handheld Auto GPU
  //   still has unused clock headroom (< 460 MHz or ramping up), still updating
  //   mAverageMs and allowing upward resolution recovery cleanly.
  bool ObservePair(double pairMs, bool governorShedding = false,
                   bool tailLate = false, bool freezeUp = false,
                   bool freezeDown = false,
                   bool rawTailMissedSwap = false) noexcept {
    // The exponent bits, not std::isfinite: the Switch build (GCC, -ffast-math, so
    // -ffinite-math-only) folds isfinite to true and `!(x > 0)` to `x <= 0`, which let a
    // NaN or infinite sample through (sm3dl_native_dynamic_resolution_tests, built the same way).
    uint64_t bits = 0;
    std::memcpy(&bits, &pairMs, sizeof bits);
    if (((bits >> 52) & 0x7FFU) == 0x7FFU || !(pairMs > 0.0))
      return false;
    if (mConfig.PinMinScale) {
      ++mStats.Steps;
      return false;
    }
    const double totalPairMs = pairMs + std::max(0.0, mConfig.HiddenGpuMs);
    if (mConfig.OutlierPairBudgetMultiple > 0.0 &&
        totalPairMs > mConfig.OutlierPairBudgetMultiple * mBudgetMs) {
      if (mOutlierStreak < kDrsMaxConsecutiveOutlierDiscards) {
        // A stall of 1-3 step frames: ignored whole.
        ++mOutlierStreak;
        ++mStats.Steps;
        ++mStats.Outliers;
        return false;
      }
      // Still above the limit after the allowance: a sustained overload,
      // observed below until one normal sample ends the run.
    } else {
      mOutlierStreak = 0U;
    }
    const bool gpuBound = pairMs >= mConfig.GpuBoundFraction * mBudgetMs;
    const bool shedOver = governorShedding && gpuBound;
    const bool tailLateGpuEligible =
        mConfig.TailLateGpuFloorFraction > 0.0
            ? (totalPairMs >= mConfig.TailLateGpuFloorFraction * mBudgetMs)
            : gpuBound;
    const bool tailLateOver = tailLate && tailLateGpuEligible;
    const bool rawTailMissEligible =
        (rawTailMissedSwap || tailLate) &&
        (totalPairMs >= kDrsSustainedRawTailMissGpuFloorFraction * mBudgetMs);
    pairMs = totalPairMs;
    ++mStats.Steps;
    const bool stageChangeHoldUp = mStageChangeHoldUp > 0U;
    if (mStageChangeHoldUp > 0U) {
      --mStageChangeHoldUp;
    }
    if (mLastWasUp && mSinceUp < mConfig.BounceWindow &&
        ++mSinceUp >= mConfig.BounceWindow) {
      // The level reached by the last up step held: no more backoff there.
      mBackoff[mLevel] = 1U;
      mLastWasUp = false;
    }
    if (mSettle > 0U) {
      --mSettle;
      return false;
    }
    if (mTailLateHoldUp > 0U) {
      --mTailLateHoldUp;
    }
    if (mConfig.TailLateWindowSteps > 0U && mTailLateWindowCount > 0U) {
      if (++mTailLateWindowSteps >= mConfig.TailLateWindowSteps) {
        mTailLateWindowSteps = 0U;
        mTailLateWindowCount = 0U;
      }
    }
    if (mRawTailMissWindowCount > 0U) {
      if (++mRawTailMissWindowSteps >= kDrsSustainedRawTailMissWindowSteps) {
        mRawTailMissWindowSteps = 0U;
        mRawTailMissWindowCount = 0U;
      }
    }
    if (tailLateOver) {
      if (mTailLateWindowCount == 0U) {
        mTailLateWindowSteps = 0U;
      }
      ++mTailLateWindowCount;
      mTailLateHoldUp = mConfig.TailLateHoldUpSteps;
    }
    if (rawTailMissEligible) {
      if (mRawTailMissWindowCount == 0U) {
        mRawTailMissWindowSteps = 0U;
      }
      ++mRawTailMissWindowCount;
      if (mRawTailMissWindowCount >= 4U) {
        mTailLateHoldUp = std::max(mTailLateHoldUp, mConfig.TailLateHoldUpSteps);
      }
    }
    const bool freezeDownJustReleased = mWasFreezeDown && !freezeDown;
    mWasFreezeDown = freezeDown;
    if (mAverageMs <= 0.0 ||
        (freezeDownJustReleased && mAverageMs > mConfig.DownFraction * mBudgetMs)) {
      mAverageMs = pairMs;
    } else {
      const double sample = std::min(pairMs, 2.0 * mAverageMs);
      mAverageMs = (3.0 * mAverageMs + sample) / 4.0;
    }
    if (mLevels == 0U)
      return false;
    if (freezeDown) {
      mOver = 0U;
      mEmergencyOver = 0U;
      mTailLateWindowSteps = 0U;
      mTailLateWindowCount = 0U;
      mRawTailMissWindowSteps = 0U;
      mRawTailMissWindowCount = 0U;
    } else {
      const bool sporadicTailDown =
          tailLateOver && mConfig.TailLateDownCount > 0U &&
          mTailLateWindowCount >= mConfig.TailLateDownCount;
      const bool sustainedRawTailDown =
          rawTailMissEligible &&
          mRawTailMissWindowCount >= kDrsSustainedRawTailMissDownCount;
      const bool severeDown =
          gpuBound && mConfig.SevereDownFraction > 0.0 &&
          pairMs >= mConfig.SevereDownFraction * mBudgetMs;
      const bool emergencyDown =
          gpuBound && mConfig.EmergencyDownFraction > 0.0 &&
          pairMs >= mConfig.EmergencyDownFraction * mBudgetMs;
      if (emergencyDown || severeDown) {
        ++mEmergencyOver;
      } else {
        mEmergencyOver = 0U;
      }
      const bool emergencyTriggered =
          (emergencyDown || severeDown) &&
          mEmergencyOver >= std::max<uint32_t>(1U, mConfig.EmergencyAfter);
      const bool tailLateImmediate =
          mConfig.TailLateImmediateAboveDown && tailLateOver &&
          pairMs >= mConfig.DownFraction * mBudgetMs;
      if (shedOver || tailLateOver || sustainedRawTailDown)
        ++mStats.Shedding;
      if (mAverageMs > mConfig.DownFraction * mBudgetMs || shedOver ||
          sporadicTailDown || sustainedRawTailDown || emergencyDown || severeDown ||
          tailLateImmediate) {
        mUnder = 0U;
        const bool immediateDown =
            sporadicTailDown || sustainedRawTailDown || emergencyTriggered || tailLateImmediate;
        if (mLevel < mLevels &&
            (immediateDown || ++mOver >= std::max<uint32_t>(1U, mConfig.DownAfter))) {
          if (mLastWasUp && mSinceUp < mConfig.BounceWindow) {
            // The up step did not hold: wait longer before the next try.
            ++mStats.Bounces;
            // (Up from level L + 1 waits on mBackoff[L]; this is level L.)
            mBackoff[mLevel] = std::min<uint32_t>(
                mConfig.MaxBackoff, std::max<uint32_t>(1U, mBackoff[mLevel]) * 2U);
          }
          mLastWasUp = false;
          ++mStats.Downs;
          const uint32_t dropSteps = (severeDown && emergencyTriggered) ? 2U : 1U;
          Change(std::min(mLevels, mLevel + dropSteps), true);
          return true;
        }
        return false;
      }
      mOver = 0U;
    }
    if (mLevel == 0U || freezeUp || stageChangeHoldUp) {
      mUnder = 0U;
      return false;
    }
    const double predictedUp = PredictedUpPairMs();
    // When GPU load is comfortably below budget (e.g. returning to a light
    // World Map or normal gameplay after a transient spike), decay stale
    // tail-late hold-up and recover crisp native resolution 3x faster.
    const bool ampleRoom =
        !governorShedding && !tailLateOver &&
        predictedUp <= std::max(0.0, mConfig.UpFraction - 0.10) * mBudgetMs;
    if (ampleRoom && mTailLateHoldUp > 0U) {
      mTailLateHoldUp = mTailLateHoldUp > 2U ? (mTailLateHoldUp - 2U) : 0U;
    }
    if (!governorShedding && mTailLateHoldUp == 0U &&
        predictedUp <= mConfig.UpFraction * mBudgetMs) {
      const uint32_t wait = std::max<uint32_t>(1U, mConfig.UpAfter) *
                            std::max<uint32_t>(1U, mBackoff[mLevel - 1U]);
      mUnder += ampleRoom ? 2U : 1U;
      if (mUnder >= wait) {
        ++mStats.Ups;
        mLastWasUp = true;
        mSinceUp = 0U;
        Change(mLevel - 1U);
        return true;
      }
    } else {
      mUnder = 0U;
    }
    return false;
  }

  // Steps the next up from `level` currently waits (UpAfter times backoff).
  [[nodiscard]] uint32_t UpWait(uint32_t level) const noexcept {
    if (level == 0U || level > mLevels)
      return 0U;
    return std::max<uint32_t>(1U, mConfig.UpAfter) *
           std::max<uint32_t>(1U, mBackoff[level - 1U]);
  }

private:
  static constexpr uint32_t kMaxLevels = 16U;

  void Change(uint32_t level, bool isDown = false) noexcept {
    mLevel = level;
    ++mStats.Changes;
    mAverageMs = 0.0;
    mSettle = (isDown && mConfig.DownSettleSteps > 0U) ? mConfig.DownSettleSteps
                                                     : mConfig.SettleSteps;
    mOver = 0U;
    mEmergencyOver = 0U;
    mUnder = 0U;
    mTailLateWindowSteps = 0U;
    mTailLateWindowCount = 0U;
    mRawTailMissWindowSteps = 0U;
    mRawTailMissWindowCount = 0U;
  }

  DynamicResolutionConfig mConfig{};
  double mBudgetMs = 1000.0 / 30.0;
  uint32_t mLevels = 0U;
  uint32_t mLevel = 0U;
  double mAverageMs = 0.0;
  uint32_t mSettle = 0U;
  uint32_t mOver = 0U;
  uint32_t mEmergencyOver = 0U;
  uint32_t mUnder = 0U;
  uint32_t mSinceUp = 0U;
  bool mLastWasUp = false;
  uint32_t mTailLateWindowSteps = 0U;
  uint32_t mTailLateWindowCount = 0U;
  uint32_t mRawTailMissWindowSteps = 0U;
  uint32_t mRawTailMissWindowCount = 0U;
  uint32_t mTailLateHoldUp = 0U;
  uint32_t mStageChangeHoldUp = 0U;
  bool mWasFreezeDown = false;
  uint32_t mOutlierStreak = 0U;
  std::array<uint32_t, kMaxLevels> mBackoff{};
  DynamicResolutionStats mStats{};
};

} // namespace Sm3dlNativeGame
