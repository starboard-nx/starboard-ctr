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
  // (e.g. 10.67 ms GPU on NSMB2 World Map) from resetting TailLateHoldUpSteps
  // and permanently trapping DRS at MinScale (2.50x).
  uint32_t TailLateWindowSteps = 150U;
  uint32_t TailLateDownCount = 2U;
  uint32_t TailLateHoldUpSteps = 180U;
  double TailLateGpuFloorFraction = 0.0;
  // Pin at MinScale inside the MaxScale allocation ("fixed=3" in config), for
  // deterministic sub-rectangle / direct-scanout verification on fast GPUs.
  bool PinMinScale = false;
  // Fast-attack peak protection (0 / false disables, preserving legacy EMA):
  // - EmergencyDownFraction: raw pairMs (with HiddenGpuMs) at or above this
  //   fraction of budget steps down 1 level immediately when GPU-bound.
  // - SevereDownFraction: raw pairMs at or above this fraction steps down 2
  //   levels immediately when GPU-bound (e.g. sudden boss/cutscene particle storms).
  // - DownSettleSteps: settle steps after a down-step (0 uses SettleSteps).
  // - TailLateImmediateAboveDown: step down immediately on the first GPU-bound
  //   late tail when raw pairMs >= DownFraction * budget.
  double EmergencyDownFraction = 0.0;
  double SevereDownFraction = 0.0;
  uint32_t DownSettleSteps = 0U;
  bool TailLateImmediateAboveDown = false;
};

// Default lowest scale: three steps below the configured one (3 -> 2.25).
inline constexpr float kDynamicResolutionDefaultSteps = 3.0F;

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
    bool non3dOrTransitionActive = false) noexcept {
  if (fastLoadActive || pausedOrAutoSaveActive || non3dOrTransitionActive)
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
    mLevel = mConfig.PinMinScale ? mLevels : 0U;
    mAverageMs = 0.0;
    mSettle = 0U;
    mOver = 0U;
    mUnder = 0U;
    mSinceUp = 0U;
    mLastWasUp = false;
    mTailLateWindowSteps = 0U;
    mTailLateWindowCount = 0U;
    mTailLateHoldUp = 0U;
    mBackoff.fill(1U);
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
  bool ObservePair(double pairMs, bool governorShedding = false,
                   bool tailLate = false, bool freezeUp = false) noexcept {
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
    const bool gpuBound = pairMs >= mConfig.GpuBoundFraction * mBudgetMs;
    const bool shedOver = governorShedding && gpuBound;
    const bool tailLateGpuEligible =
        mConfig.TailLateGpuFloorFraction > 0.0
            ? (totalPairMs >= mConfig.TailLateGpuFloorFraction * mBudgetMs)
            : gpuBound;
    const bool tailLateOver = tailLate && tailLateGpuEligible;
    pairMs = totalPairMs;
    ++mStats.Steps;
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
    if (tailLateOver) {
      if (mTailLateWindowCount == 0U) {
        mTailLateWindowSteps = 0U;
      }
      ++mTailLateWindowCount;
      mTailLateHoldUp = mConfig.TailLateHoldUpSteps;
    }
    if (mAverageMs <= 0.0) {
      mAverageMs = pairMs;
    } else {
      const double sample = std::min(pairMs, 2.0 * mAverageMs);
      mAverageMs = (3.0 * mAverageMs + sample) / 4.0;
    }
    if (mLevels == 0U)
      return false;
    const bool sporadicTailDown =
        tailLateOver && mConfig.TailLateDownCount > 0U &&
        mTailLateWindowCount >= mConfig.TailLateDownCount;
    const bool severeDown =
        gpuBound && mConfig.SevereDownFraction > 0.0 &&
        pairMs >= mConfig.SevereDownFraction * mBudgetMs;
    const bool emergencyDown =
        gpuBound && mConfig.EmergencyDownFraction > 0.0 &&
        pairMs >= mConfig.EmergencyDownFraction * mBudgetMs;
    const bool tailLateImmediate =
        mConfig.TailLateImmediateAboveDown && tailLateOver &&
        pairMs >= mConfig.DownFraction * mBudgetMs;
    if (shedOver || tailLateOver)
      ++mStats.Shedding;
    if (mAverageMs > mConfig.DownFraction * mBudgetMs || shedOver ||
        sporadicTailDown || emergencyDown || severeDown || tailLateImmediate) {
      mUnder = 0U;
      const bool immediateDown =
          sporadicTailDown || emergencyDown || severeDown || tailLateImmediate;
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
        const uint32_t dropSteps = severeDown ? 2U : 1U;
        Change(std::min(mLevels, mLevel + dropSteps), true);
        return true;
      }
      return false;
    }
    mOver = 0U;
    if (mLevel == 0U || freezeUp) {
      mUnder = 0U;
      return false;
    }
    const double predictedUp = PredictedUpPairMs();
    // When GPU load is far below budget (e.g. returning to a light World Map
    // after a transient loading-frame spike), decay stale tail-late hold-up
    // and recover crisp native resolution 3x faster instead of sitting blurry.
    const bool ampleRoom =
        !governorShedding && !tailLateOver &&
        predictedUp <= std::max(0.0, mConfig.UpFraction - 0.18) * mBudgetMs;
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
    mUnder = 0U;
    mTailLateWindowSteps = 0U;
    mTailLateWindowCount = 0U;
  }

  DynamicResolutionConfig mConfig{};
  double mBudgetMs = 1000.0 / 30.0;
  uint32_t mLevels = 0U;
  uint32_t mLevel = 0U;
  double mAverageMs = 0.0;
  uint32_t mSettle = 0U;
  uint32_t mOver = 0U;
  uint32_t mUnder = 0U;
  uint32_t mSinceUp = 0U;
  bool mLastWasUp = false;
  uint32_t mTailLateWindowSteps = 0U;
  uint32_t mTailLateWindowCount = 0U;
  uint32_t mTailLateHoldUp = 0U;
  std::array<uint32_t, kMaxLevels> mBackoff{};
  DynamicResolutionStats mStats{};
};

} // namespace Sm3dlNativeGame
