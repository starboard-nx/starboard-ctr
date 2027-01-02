#pragma once

// Official Horizon OS (nn::apm) dynamic handheld GPU & RAM clock profile
// controller for Nintendo Switch.
//
// Strictly uses Nintendo's official ApmPerformanceMode_Normal profiles only
// (zero clkrst/pcv calls, zero overclocking, and docked mode is never touched):
//   - 0x00020003U: 307.2 MHz GPU / 1331.2 MHz RAM (stock handheld default)
//   - 0x00020004U: 384.0 MHz GPU / 1331.2 MHz RAM (official handheld boost)
//   - 0x92220008U: 460.8 MHz GPU / 1331.2 MHz RAM (official handheld high GPU)
//   - 0x92220007U: 460.8 MHz GPU / 1600.0 MHz RAM (official handheld max)
//
// Pure header with zero libnx dependencies so host unit tests verify every
// state-machine transition, hysteresis threshold, blackout drop, manual pin,
// docked no-op guarantee, and legacy config/apm_perf migration deterministically.

#include <algorithm>
#include <atomic>
#include <cctype>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>

namespace Sm3dlNativeGame {

// Official Horizon OS ApmPerformanceMode_Normal handheld profiles.
inline constexpr uint32_t kApmHandheldGpu307Ram1331 = 0x00020003U;
inline constexpr uint32_t kApmHandheldGpu384Ram1331 = 0x00020004U;
inline constexpr uint32_t kApmHandheldGpu460Ram1331 = 0x92220008U;
inline constexpr uint32_t kApmHandheldGpu460Ram1600 = 0x92220007U;

enum class HandheldGpuMode : uint8_t {
    Auto = 0,
    Mhz307 = 1,
    Mhz384 = 2,
    Mhz460 = 3,
};

enum class HandheldRamMode : uint8_t {
    Auto = 0,
    Mhz1331 = 1,
    Mhz1600 = 2,
};

namespace detail {

[[nodiscard]] inline std::string TrimLowerAscii(std::string_view sv) {
    const size_t nl = sv.find_first_of("\r\n");
    if (nl != std::string_view::npos) {
        sv = sv.substr(0U, nl);
    }
    while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t')) {
        sv.remove_prefix(1U);
    }
    while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t')) {
        sv.remove_suffix(1U);
    }
    std::string out;
    out.reserve(sv.size());
    for (const char ch : sv) {
        out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
    }
    return out;
}

[[nodiscard]] inline bool IsLegacyApmPerfDisabled(std::optional<std::string_view> legacyApmPerfText) {
    if (!legacyApmPerfText.has_value()) {
        return false;
    }
    const std::string token = TrimLowerAscii(*legacyApmPerfText);
    return !token.empty() && (token[0] == '0' || token == "off" || token == "false");
}

inline std::atomic<bool>& SwitchApmInitializedFlag() noexcept {
    static std::atomic<bool> flag{false};
    return flag;
}

inline std::atomic<uint32_t>& SwitchLastAppliedApmConfigValue() noexcept {
    static std::atomic<uint32_t> cfg{0U};
    return cfg;
}

} // namespace detail

inline void SetSwitchApmInitialized(bool initialized) noexcept {
    detail::SwitchApmInitializedFlag().store(initialized, std::memory_order_release);
}

[[nodiscard]] inline bool SwitchApmInitialized() noexcept {
    return detail::SwitchApmInitializedFlag().load(std::memory_order_acquire);
}

inline void SetLastAppliedSwitchApmConfig(uint32_t cfg) noexcept {
    detail::SwitchLastAppliedApmConfigValue().store(cfg, std::memory_order_release);
}

[[nodiscard]] inline uint32_t LastAppliedSwitchApmConfig() noexcept {
    return detail::SwitchLastAppliedApmConfigValue().load(std::memory_order_acquire);
}

// Parses config/handheld_gpu ("auto", "307", "384", "460") with automatic
// legacy migration: when config/handheld_gpu is absent and legacy
// config/apm_perf contains "0", migrates to 307 MHz; otherwise defaults to Auto.
[[nodiscard]] inline HandheldGpuMode ParseHandheldGpuMode(
    std::optional<std::string_view> gpuText,
    std::optional<std::string_view> legacyApmPerfText = std::nullopt) {
    if (!gpuText.has_value()) {
        return detail::IsLegacyApmPerfDisabled(legacyApmPerfText)
                   ? HandheldGpuMode::Mhz307
                   : HandheldGpuMode::Auto;
    }
    const std::string token = detail::TrimLowerAscii(*gpuText);
    if (token == "307" || token == "307mhz" || token == "low" || token == "stock") {
        return HandheldGpuMode::Mhz307;
    }
    if (token == "384" || token == "384mhz" || token == "med" || token == "medium") {
        return HandheldGpuMode::Mhz384;
    }
    if (token == "460" || token == "460mhz" || token == "high" || token == "max") {
        return HandheldGpuMode::Mhz460;
    }
    return HandheldGpuMode::Auto;
}

// Parses config/handheld_ram ("auto", "1331", "1600") with automatic legacy
// migration: when both config/handheld_ram and config/handheld_gpu are absent
// and legacy config/apm_perf contains "0", migrates to 1331 MHz; otherwise Auto.
[[nodiscard]] inline HandheldRamMode ParseHandheldRamMode(
    std::optional<std::string_view> ramText,
    std::optional<std::string_view> legacyApmPerfText = std::nullopt,
    bool gpuConfigPresent = false) {
    if (!ramText.has_value()) {
        return (!gpuConfigPresent && detail::IsLegacyApmPerfDisabled(legacyApmPerfText))
                   ? HandheldRamMode::Mhz1331
                   : HandheldRamMode::Auto;
    }
    const std::string token = detail::TrimLowerAscii(*ramText);
    if (token == "1331" || token == "1331mhz" || token == "low" || token == "stock") {
        return HandheldRamMode::Mhz1331;
    }
    if (token == "1600" || token == "1600mhz" || token == "high" || token == "max") {
        return HandheldRamMode::Mhz1600;
    }
    return HandheldRamMode::Auto;
}

[[nodiscard]] constexpr const char* HandheldGpuModeFileText(HandheldGpuMode mode) noexcept {
    switch (mode) {
    case HandheldGpuMode::Mhz307: return "307";
    case HandheldGpuMode::Mhz384: return "384";
    case HandheldGpuMode::Mhz460: return "460";
    case HandheldGpuMode::Auto:
    default:
        return "auto";
    }
}

[[nodiscard]] constexpr const char* HandheldRamModeFileText(HandheldRamMode mode) noexcept {
    switch (mode) {
    case HandheldRamMode::Mhz1331: return "1331";
    case HandheldRamMode::Mhz1600: return "1600";
    case HandheldRamMode::Auto:
    default:
        return "auto";
    }
}

// Resolves the startup ApmPerformanceMode_Normal handheld configuration before
// the frame loop starts (Auto GPU warms up at 460/1331 for hitch-free launch;
// pinned 1600 MHz RAM uses Horizon's official 460/1600 profile).
[[nodiscard]] constexpr uint32_t ResolveStartupHandheldApmConfig(
    HandheldGpuMode gpuMode, HandheldRamMode ramMode) noexcept {
    if (ramMode == HandheldRamMode::Mhz1600) {
        return kApmHandheldGpu460Ram1600;
    }
    switch (gpuMode) {
    case HandheldGpuMode::Mhz307: return kApmHandheldGpu307Ram1331;
    case HandheldGpuMode::Mhz384: return kApmHandheldGpu384Ram1331;
    case HandheldGpuMode::Mhz460: return kApmHandheldGpu460Ram1331;
    case HandheldGpuMode::Auto:
    default:
        return kApmHandheldGpu460Ram1331;
    }
}

// Aggregates all GPU timing results drained during one FinishRenderFrameCost()
// call so a trailing Dropped repeat-scanout result (~0.7 ms, tailLate=false)
// never overwrites an active Step/Full/Reduced 3D GPU result (~18.4 ms,
// tailLate=true) before HandheldClockController::Update() runs.
struct HandheldGpuDrainBatch {
    bool SawAny = false;
    bool HasActive = false;
    bool AnyTailLate = false;
    bool AnyRawTailMissedSwap = false;
    bool AnyDropped = false;
    double ActiveGpuMs = 0.0;
    uint8_t ActiveKind = 0U;

    void Observe(uint8_t kind, double gpuMs, bool tailLate, uint8_t droppedKind,
                 bool rawTailMissedSwap = false) noexcept {
        SawAny = true;
        AnyTailLate = AnyTailLate || tailLate;
        AnyRawTailMissedSwap = AnyRawTailMissedSwap || rawTailMissedSwap;
        if (kind == droppedKind) {
            AnyDropped = true;
            return;
        }
        if (!HasActive || gpuMs >= ActiveGpuMs) {
            HasActive = true;
            ActiveGpuMs = gpuMs;
            ActiveKind = kind;
        }
    }

    void ApplyToSample(bool& sampleValid, bool& sampleDropped, bool& sampleDroppedOnly,
                       double& sampleGpuMs, uint8_t& sampleKind) const noexcept {
        sampleDropped = AnyDropped;
        if (HasActive) {
            sampleValid = true;
            sampleDroppedOnly = false;
            sampleGpuMs = ActiveGpuMs;
            sampleKind = ActiveKind;
        } else if (SawAny) {
            sampleDroppedOnly = true;
        } else {
            sampleValid = false;
            sampleDroppedOnly = false;
        }
    }
};

class HandheldClockController {
  public:
    static constexpr uint32_t kWarmupFrames = 120U;
    static constexpr uint32_t kGpuStepUpFrames = 2U;
    static constexpr uint32_t kGpuTailLateStepUpFrames = 4U;
    static constexpr uint32_t kGpuRawTailMissStepUpFrames = 8U;
    static constexpr uint32_t kGpuStepDownFrames = 120U;
    static constexpr uint32_t kGpuStepDownMaxHoldFrames = 960U;
    static constexpr uint32_t kGpuLowFrameTransientPenalty = 32U;
    static constexpr uint32_t kBounceWindowFrames = 300U;
    static constexpr uint32_t kBounceDecayStableFrames = 1800U;
    static constexpr uint32_t kRatioMeasureSkipFrames = 4U;
    static constexpr uint32_t kRatioMeasureSampleFrames = 20U;
    static constexpr uint32_t kGpuStepUpDrsGraceFrames = 12U;
    static constexpr uint32_t kRamStepUpDrsGraceFrames = 12U;
    static constexpr uint32_t kPostBlackoutBoostHoldFrames = 45U;
    static constexpr uint32_t kRamStepUpFrames = 6U;
    static constexpr uint32_t kRamFastStepUpFrames = 2U;
    static constexpr uint32_t kRamDrsStepUpFrames = 10U;
    static constexpr uint32_t kRamTailLateWindowFrames = 150U;
    static constexpr uint32_t kRamTailLateStepUpCount = 2U;
    static constexpr uint32_t kRamRawTailMissStepUpCount = 8U;
    static constexpr uint32_t kRamInterpDropStepUpFrames = 4U;
    static constexpr uint32_t kRamStepDownFrames = 180U;
    static constexpr uint32_t kRamDrsStepDownFrames = kRamStepDownFrames * 2U;
    // Longest run of GPU samples above kGpuOutlierBudgetMultiple that is
    // discarded as a stall (capture, screenshot, OS hitch). The next sample in
    // the same run is a sustained GPU overload and is evaluated normally.
    static constexpr uint32_t kGpuMaxConsecutiveOutlierFrames = 3U;

    static constexpr double kGpuStepUpFraction = 0.78;
    static constexpr double kGpuStepUpImmediateFraction = 0.93;
    static constexpr double kGpuOutlierBudgetMultiple = 3.0;
    static constexpr double kGpuTailLateStepUpMinUtil = 0.55;
    static constexpr double kGpuStepDownTargetPostUtil = 0.72;
    static constexpr double kGpuStepDownThresholdMax = 0.68;
    static constexpr double kGpuStepDownFrom460Fraction = 0.63;
    // Only enter 307 MHz when projected GPU time at 307 MHz stays <= 10.0 ms
    // at 60 Hz (<= 60% of frame budget at 384/307.2 = 1.25x scaling -> 48%).
    static constexpr double kGpuStepDownTargetPostUtil307 = 0.60;
    static constexpr double kGpuStepDown307ClockRatio = 384.0 / 307.2;
    static constexpr double kGpuStepDownFrom384Fraction =
        kGpuStepDownTargetPostUtil307 / kGpuStepDown307ClockRatio;
    static constexpr double kGpuStepDownPairPeakPostUtilMax = 0.76;
    static constexpr double kGpuMeasuredRatioMin = 1.05;
    static constexpr double kGpuMeasuredRatioMax = 1.25;
    static constexpr double kGpuDefaultMeasuredRatio460 =
        kGpuStepDownTargetPostUtil / kGpuStepDownFrom460Fraction;
    static constexpr double kGpuDefaultMeasuredRatio384 = kGpuStepDown307ClockRatio;
    static constexpr double kRatioMeasureMinPreUtil = 0.25;
    static constexpr double kGpuUtilEmaAlpha = 1.0 / 16.0;
    static constexpr double kRamStepUpFraction = 0.86;
    static constexpr double kRamFastStepUpFraction = 1.02;
    static constexpr double kRamDrsStepUpMinUtil = 0.80;
    static constexpr double kRamTailLateStepUpMinUtil = 0.72;
    static constexpr double kRamRawTailMissStepUpMinUtil = 0.68;
    static constexpr double kRamInterpDropMinUtil = 0.65;
    // Keep RAM at 1600 MHz until steady GPU utilization drops below 73%
    // (~12.17 ms at 60 Hz, ~13.3 ms projected at 1331 MHz) so borderline
    // 12.3-12.8 ms scenes do not step down into 14+ ms / early_tail_late spikes.
    static constexpr double kRamStepDownFraction = 0.73;
    static constexpr double kRamDrsStepDownFraction = 0.70;
    static constexpr double kRamStepDownBlackoutFraction = 0.82;

    // Evaluates one rendered frame and returns the target official Horizon OS
    // ApmPerformanceMode_Normal configuration, or 0U when docked (docked mode
    // never touches nn::apm).
    // When 30->60 frame interpolation is active (`isInterpFrame` alternating
    // false/true), evaluates EMA on the 2-frame pair mean (step + interp) * 0.5
    // while spike / consecutive-high / step-down safety checks guard against
    // pair max max(step, interp), preventing step/interp oscillation and letting
    // two consecutive heavy step frames trigger step-up cleanly.
    [[nodiscard]] uint32_t Update(bool docked, double gpuMs, double frameBudgetMs,
                                  bool drsDropped, bool opaqueBlackout,
                                  HandheldGpuMode gpuMode,
                                  HandheldRamMode ramMode,
                                  bool isInterpFrame = false,
                                  bool tailLate = false,
                                  bool interpDropped = false,
                                  bool rawTailMissedSwap = false,
                                  bool fastLoadActive = false) noexcept {
        if (docked) {
            mGpuStepUpGraceFrames = 0U;
            mRamStepUpGraceFrames = 0U;
            mPrevOpaqueBlackout = false;
            mPostBlackoutBoostHoldFrames = 0U;
            mGpuOutlierStreak = 0U;
            ResetCounters();
            ResetSmoothedUtil();
            ResetPairWindow();
            CancelPendingRatioMeasurement();
            return 0U;
        }

        const double budget = (frameBudgetMs > 0.0) ? frameBudgetMs : (1000.0 / 60.0);
        const bool gpuSampleValid = (gpuMs > 0.0) && (gpuMs < 1.0e6);
        const bool gpuOverOutlierLimit =
            gpuSampleValid && (gpuMs > kGpuOutlierBudgetMultiple * budget);
        // A stall of 1-3 frames is discarded whole; a longer run above the
        // limit is real GPU load. The run ends on any normal GPU sample, and an
        // opaque transition curtain (stage change) forgives every stall under it.
        if (opaqueBlackout) {
            mGpuOutlierStreak = 0U;
        }
        bool gpuOutlier = false;
        if (gpuOverOutlierLimit) {
            if (mGpuOutlierStreak < kGpuMaxConsecutiveOutlierFrames) {
                ++mGpuOutlierStreak;
                gpuOutlier = true;
            }
        } else if (gpuSampleValid) {
            mGpuOutlierStreak = 0U;
        }
        const bool hasGpuSample = gpuSampleValid && !gpuOutlier;
        const bool effectiveTailLate = gpuOutlier ? false : tailLate;
        const bool effectiveRawTailMiss = gpuOutlier ? false : (rawTailMissedSwap || tailLate);
        const double util = hasGpuSample ? (gpuMs / budget) : 0.0;

        // Manual 1600 MHz RAM requires Horizon's official 460/1600 profile.
        if (ramMode == HandheldRamMode::Mhz1600) {
            mGpuTier = 2U;
            mRam1600 = true;
            mGpuStepUpGraceFrames = 0U;
            mRamStepUpGraceFrames = 0U;
            mPrevOpaqueBlackout = opaqueBlackout;
            mPostBlackoutBoostHoldFrames = 0U;
            ResetCounters();
            ResetSmoothedUtil();
            ResetPairWindow();
            CancelPendingRatioMeasurement();
            return kApmHandheldGpu460Ram1600;
        }

        // Manual 307 MHz / 384 MHz GPU pins stay at 1331 MHz RAM.
        if (gpuMode == HandheldGpuMode::Mhz307) {
            mGpuTier = 0U;
            mRam1600 = false;
            mGpuStepUpGraceFrames = 0U;
            mRamStepUpGraceFrames = 0U;
            mPrevOpaqueBlackout = opaqueBlackout;
            mPostBlackoutBoostHoldFrames = 0U;
            ResetCounters();
            ResetSmoothedUtil();
            ResetPairWindow();
            CancelPendingRatioMeasurement();
            return kApmHandheldGpu307Ram1331;
        }
        if (gpuMode == HandheldGpuMode::Mhz384) {
            mGpuTier = 1U;
            mRam1600 = false;
            mGpuStepUpGraceFrames = 0U;
            mRamStepUpGraceFrames = 0U;
            mPrevOpaqueBlackout = opaqueBlackout;
            mPostBlackoutBoostHoldFrames = 0U;
            ResetCounters();
            ResetSmoothedUtil();
            ResetPairWindow();
            CancelPendingRatioMeasurement();
            return kApmHandheldGpu384Ram1331;
        }

        // Manual 460 MHz + 1331 MHz pin.
        if (gpuMode == HandheldGpuMode::Mhz460 && ramMode == HandheldRamMode::Mhz1331) {
            mGpuTier = 2U;
            mRam1600 = false;
            mGpuStepUpGraceFrames = 0U;
            mRamStepUpGraceFrames = 0U;
            mPrevOpaqueBlackout = opaqueBlackout;
            mPostBlackoutBoostHoldFrames = 0U;
            ResetCounters();
            ResetSmoothedUtil();
            ResetPairWindow();
            CancelPendingRatioMeasurement();
            return kApmHandheldGpu460Ram1331;
        }

        // Update 2-frame step/interp pair window when a valid GPU sample arrives.
        double emaSample = util;
        double peakSample = util;
        bool pairActive = false;
        if (hasGpuSample) {
            if (isInterpFrame) {
                mLastInterpUtil = util;
                mHasLastInterpUtil = true;
                mInterpPairCooldown = 4U;
            } else {
                mLastStepUtil = util;
                mHasLastStepUtil = true;
                if (mInterpPairCooldown > 0U) {
                    --mInterpPairCooldown;
                    if (mInterpPairCooldown == 0U) {
                        mHasLastInterpUtil = false;
                    }
                }
            }
            pairActive = mHasLastStepUtil && mHasLastInterpUtil &&
                         (isInterpFrame || mInterpPairCooldown > 0U);
            if (pairActive) {
                emaSample = 0.5 * (mLastStepUtil + mLastInterpUtil);
                peakSample = std::max(mLastStepUtil, mLastInterpUtil);
            }
        }

        // Manual 460 MHz + Auto RAM: pin GPU at 460 and run RAM hysteresis only.
        if (gpuMode == HandheldGpuMode::Mhz460) {
            if (mGpuTier != 2U) {
                mGpuTier = 2U;
                ResetSmoothedUtil();
                ResetPairWindow();
            }
            mGpuStepUpGraceFrames = 0U;
            if (mRamStepUpGraceFrames > 0U) {
                --mRamStepUpGraceFrames;
            }
            mPrevOpaqueBlackout = opaqueBlackout;
            mPostBlackoutBoostHoldFrames = 0U;
            CancelPendingRatioMeasurement();
            if (hasGpuSample) {
                ObserveSmoothedUtil(emaSample, peakSample);
            }
            mGpuHighFrames = 0U;
            mGpuLowFrames = 0U;
            StepAutoRam(hasGpuSample, util, peakSample, pairActive, isInterpFrame,
                        drsDropped, opaqueBlackout, effectiveTailLate, interpDropped,
                        effectiveRawTailMiss);
            return CurrentConfig();
        }

        // Auto GPU mode (with Auto or pinned 1331 MHz RAM).
        const bool exitingBlackout = mPrevOpaqueBlackout && !opaqueBlackout;
        mPrevOpaqueBlackout = opaqueBlackout;
        if (mGpuStepUpGraceFrames > 0U) {
            --mGpuStepUpGraceFrames;
        }
        if (mRamStepUpGraceFrames > 0U) {
            --mRamStepUpGraceFrames;
        }
        if (mPostBlackoutBoostHoldFrames > 0U) {
            --mPostBlackoutBoostHoldFrames;
        }
        if (opaqueBlackout) {
            mPostBlackoutBoostHoldFrames = 0U;
        }
        if (ramMode == HandheldRamMode::Mhz1331) {
            if (mRam1600) {
                mRam1600 = false;
                ResetSmoothedUtil();
                ResetPairWindow();
            }
            mRamStepUpGraceFrames = 0U;
            ResetRamStepUpCounters();
            mRamLowFrames = 0U;
        }

        const bool inWarmup = (mWarmupRemaining > 0U);
        if (inWarmup) {
            --mWarmupRemaining;
            if (exitingBlackout) {
                mPostBlackoutBoostHoldFrames = kPostBlackoutBoostHoldFrames;
            }
            mGpuTier = 2U;
            mGpuHighFrames = 0U;
            mGpuLowFrames = 0U;
            if (mRam1600) {
                if (hasGpuSample) {
                    ObserveSmoothedUtil(emaSample, peakSample);
                }
            } else {
                ResetSmoothedUtil();
            }
            if (ramMode == HandheldRamMode::Auto) {
                StepAutoRam(hasGpuSample, util, peakSample, pairActive, isInterpFrame,
                            drsDropped, opaqueBlackout, effectiveTailLate, interpDropped,
                            effectiveRawTailMiss);
            }
            return CurrentConfig();
        }

        // Proactively pre-boost handheld Auto GPU to 460 MHz (preserving 1331 MHz
        // RAM unless already at 1600 MHz) when exiting an opaque transition
        // curtain (true -> false) so the first frame of a newly loaded course or
        // stage never runs at 307 MHz. Hold 460 MHz for kPostBlackoutBoostHoldFrames
        // without penalizing bounce-back step-down hysteresis.
        if (exitingBlackout) {
            mPostBlackoutBoostHoldFrames = kPostBlackoutBoostHoldFrames;
            if (mGpuTier < 2U) {
                mGpuTier = 2U;
                mGpuStepUpGraceFrames = kGpuStepUpDrsGraceFrames;
                mFramesSinceStepDown = kBounceWindowFrames + 1U;
                ResetCounters();
                ResetSmoothedUtil();
                ResetPairWindow();
                CancelPendingRatioMeasurement();
                return CurrentConfig();
            }
            mGpuLowFrames = 0U;
        }

        const bool wasAt460 = (mGpuTier == 2U);

        if (mRam1600) {
            // While 1600 MHz RAM is active, GPU stays at 460 MHz until RAM
            // cleanly steps back down to 1331 MHz.
            mGpuTier = 2U;
            mGpuHighFrames = 0U;
            mGpuLowFrames = 0U;
            CancelPendingRatioMeasurement();
            if (hasGpuSample) {
                ObserveSmoothedUtil(emaSample, peakSample);
            }
            if (ramMode == HandheldRamMode::Auto) {
                StepAutoRam(hasGpuSample, util, peakSample, pairActive, isInterpFrame,
                            drsDropped, opaqueBlackout, effectiveTailLate, interpDropped,
                            effectiveRawTailMiss);
            }
            return CurrentConfig();
        }

        // Advance bounce-back window & 30s stability decay counters.
        if (mFramesSinceStepDown <= kBounceWindowFrames) {
            ++mFramesSinceStepDown;
        }
        if (mGpuStepDownHoldFrames > kGpuStepDownFrames) {
            ++mStableFramesSinceBounce;
            if (mStableFramesSinceBounce >= kBounceDecayStableFrames) {
                mGpuStepDownHoldFrames = std::max(kGpuStepDownFrames, mGpuStepDownHoldFrames / 2U);
                mStableFramesSinceBounce = 0U;
            }
        }

        // Update EMA-smoothed utilization ONLY when a valid GPU timestamp is present.
        if (hasGpuSample) {
            ObserveSmoothedUtil(emaSample, peakSample);
            ObservePendingRatioMeasurement(emaSample);
        }

        // GPU step-UP (307 -> 384 -> 460): instant response on 1 frame > 93%,
        // DRS drop, or dropped 60fps interpolation, or 2 consecutive heavy
        // frames >= 78% (holding across the companion cheap interp half of a
        // 30->60 pair so two consecutive heavy step frames trigger reliably).
        if (mGpuTier < 2U) {
            if (drsDropped || interpDropped || (hasGpuSample && util > kGpuStepUpImmediateFraction)) {
                const bool gpuLoadCause =
                    (hasGpuSample && util > kGpuStepUpImmediateFraction) ||
                    (interpDropped && (!hasGpuSample || util >= kGpuTailLateStepUpMinUtil));
                ++mGpuTier;
                OnGpuStepUp(gpuLoadCause);
                ResetCounters();
                ResetSmoothedUtil();
                ResetPairWindow();
                return CurrentConfig();
            }
            if (hasGpuSample && util >= kGpuStepUpFraction) {
                ++mGpuHighFrames;
                mGpuLowFrames = 0U;
                if (mGpuHighFrames >= kGpuStepUpFrames) {
                    ++mGpuTier;
                    OnGpuStepUp(/*causedByGpuLoad=*/true);
                    ResetCounters();
                    ResetSmoothedUtil();
                    ResetPairWindow();
                }
                return CurrentConfig();
            }
            if (effectiveTailLate && hasGpuSample && util >= kGpuTailLateStepUpMinUtil) {
                ++mGpuTailLateFrames;
                mGpuLowFrames = 0U;
                if (mGpuTailLateFrames >= kGpuTailLateStepUpFrames) {
                    ++mGpuTier;
                    OnGpuStepUp(/*causedByGpuLoad=*/true);
                    ResetCounters();
                    ResetSmoothedUtil();
                    ResetPairWindow();
                }
                return CurrentConfig();
            }
            if (effectiveRawTailMiss && hasGpuSample && util >= kGpuTailLateStepUpMinUtil) {
                ++mGpuRawTailMissFrames;
                mGpuLowFrames = 0U;
                if (mGpuRawTailMissFrames >= kGpuRawTailMissStepUpFrames) {
                    ++mGpuTier;
                    OnGpuStepUp(/*causedByGpuLoad=*/true);
                    ResetCounters();
                    ResetSmoothedUtil();
                    ResetPairWindow();
                }
                return CurrentConfig();
            }
            if (!gpuOutlier && !effectiveTailLate && mGpuTailLateFrames > 0U) {
                --mGpuTailLateFrames;
            }
            if (!gpuOutlier && !effectiveRawTailMiss && mGpuRawTailMissFrames > 0U) {
                --mGpuRawTailMissFrames;
            }
            if (pairActive && isInterpFrame && peakSample >= kGpuStepUpFraction) {
                // Cheap interp companion frame right after a heavy step frame:
                // hold mGpuHighFrames so the next heavy step completes the pair.
                mGpuLowFrames = 0U;
                return CurrentConfig();
            }
            mGpuHighFrames = 0U;
        } else {
            mGpuHighFrames = 0U;
            mGpuTailLateFrames = 0U;
            mGpuRawTailMissFrames = 0U;
        }

        // Auto RAM step-UP (1331 -> 1600): only when ALREADY at 460 MHz GPU.
        if (wasAt460 && ramMode == HandheldRamMode::Auto) {
            StepAutoRam(hasGpuSample, util, peakSample, pairActive, isInterpFrame,
                        drsDropped, opaqueBlackout, effectiveTailLate, interpDropped,
                        effectiveRawTailMiss);
            if (mRam1600) {
                mGpuLowFrames = 0U;
                CancelPendingRatioMeasurement();
                return CurrentConfig();
            }
        }

        // Adaptive EMA-smoothed GPU step-DOWN with measured clock scaling ratio,
        // pair-peak safety guard, and exponential bounce-back hold window.
        // Never step the GPU down while the Horizon FastLoad boost is active:
        // loading frames are light because the GPU is parked, not because the
        // scene needs less clock.
        if (mGpuTier > 0U && mPostBlackoutBoostHoldFrames == 0U && !fastLoadActive) {
            const double expectedRatio = ExpectedRatioForTier(mGpuTier);
            const double downThreshold = DownThresholdForTier(mGpuTier);
            const double peakPostLimit =
                (mGpuTier == 1U) ? kGpuStepDownTargetPostUtil307 : kGpuStepDownPairPeakPostUtilMax;
            const double peakRatio =
                (mGpuTier == 1U) ? std::max(expectedRatio, kGpuStepDown307ClockRatio) : expectedRatio;
            const bool peakSafeAtLowerClock =
                !pairActive || (mSmoothedPeakUtil * peakRatio <= peakPostLimit);
            if (!hasGpuSample) {
                if (drsDropped) {
                    mGpuLowFrames = 0U;
                } else if (effectiveTailLate || effectiveRawTailMiss || interpDropped) {
                    mGpuLowFrames = (mGpuLowFrames > kGpuLowFrameTransientPenalty)
                                        ? (mGpuLowFrames - kGpuLowFrameTransientPenalty)
                                        : 0U;
                }
            } else if (mHasSmoothedUtil && !drsDropped &&
                       mSmoothedUtil < downThreshold && peakSafeAtLowerClock) {
                if (!effectiveTailLate && !effectiveRawTailMiss && !interpDropped) {
                    ++mGpuLowFrames;
                    if (mGpuLowFrames >= mGpuStepDownHoldFrames) {
                        const uint8_t prevTier = mGpuTier;
                        const double preUtil = mSmoothedUtil;
                        --mGpuTier;
                        BeginRatioMeasurement(prevTier, preUtil);
                        mFramesSinceStepDown = 0U;
                        ResetCounters();
                        ResetSmoothedUtil();
                        ResetPairWindow();
                    }
                } else {
                    mGpuLowFrames = (mGpuLowFrames > kGpuLowFrameTransientPenalty)
                                        ? (mGpuLowFrames - kGpuLowFrameTransientPenalty)
                                        : 0U;
                }
            } else {
                mGpuLowFrames = 0U;
            }
        } else {
            mGpuLowFrames = 0U;
        }

        return CurrentConfig();
    }

    [[nodiscard]] uint32_t CurrentConfig() const noexcept {
        if (mRam1600) {
            return kApmHandheldGpu460Ram1600;
        }
        if (mGpuTier == 0U) {
            return kApmHandheldGpu307Ram1331;
        }
        if (mGpuTier == 1U) {
            return kApmHandheldGpu384Ram1331;
        }
        return kApmHandheldGpu460Ram1331;
    }

    [[nodiscard]] uint8_t CurrentGpuTier() const noexcept {
        return mGpuTier;
    }

    [[nodiscard]] bool IsRam1600() const noexcept {
        return mRam1600;
    }

    [[nodiscard]] uint32_t GpuStepUpGraceFramesRemaining() const noexcept {
        return mGpuStepUpGraceFrames;
    }

    [[nodiscard]] uint32_t RamStepUpGraceFramesRemaining() const noexcept {
        return mRamStepUpGraceFrames;
    }

    [[nodiscard]] uint32_t PostBlackoutBoostHoldFramesRemaining() const noexcept {
        return mPostBlackoutBoostHoldFrames;
    }

    // Returns true while handheld Auto GPU still has unused clock tiers
    // (< 460 MHz) or is within the brief post-step-up timestamp-drain grace
    // window, so dynamic resolution freezes downward drops until GPU clock
    // headroom is exhausted first.
    [[nodiscard]] bool HasGpuClockHeadroom(bool docked,
                                           HandheldGpuMode gpuMode) const noexcept {
        return !docked && gpuMode == HandheldGpuMode::Auto &&
               (mGpuTier < 2U || mGpuStepUpGraceFrames > 0U);
    }

    // Returns true while handheld Auto GPU or Auto RAM still has unused
    // official clock headroom (< 460 MHz GPU, < 1600 MHz RAM when GPU is
    // Auto or 460 MHz, or within either post-step-up timestamp-drain grace
    // window), so dynamic resolution freezes downward drops until official
    // handheld clocks escalate first.
    [[nodiscard]] bool HasClockHeadroom(bool docked,
                                        HandheldGpuMode gpuMode,
                                        HandheldRamMode ramMode) const noexcept {
        if (HasGpuClockHeadroom(docked, gpuMode)) {
            return true;
        }
        return !docked && ramMode == HandheldRamMode::Auto &&
               (gpuMode == HandheldGpuMode::Auto ||
                gpuMode == HandheldGpuMode::Mhz460) &&
               (!mRam1600 || mRamStepUpGraceFrames > 0U);
    }

    [[nodiscard]] uint32_t CurrentGpuStepDownHoldFrames() const noexcept {
        return mGpuStepDownHoldFrames;
    }

    [[nodiscard]] double CurrentGpuStepDownThreshold() const noexcept {
        return mGpuTier > 0U ? DownThresholdForTier(mGpuTier) : 0.0;
    }

    [[nodiscard]] double MeasuredRatioFrom460() const noexcept {
        return mMeasuredRatioFrom460;
    }

    [[nodiscard]] double MeasuredRatioFrom384() const noexcept {
        return mMeasuredRatioFrom384;
    }

    // Stall outliers discarded in a row (at most
    // kGpuMaxConsecutiveOutlierFrames); 0 after any normal GPU sample.
    [[nodiscard]] uint32_t ConsecutiveGpuOutlierFrames() const noexcept {
        return mGpuOutlierStreak;
    }

    void Reset() noexcept {
        mGpuTier = 2U;
        mRam1600 = false;
        mWarmupRemaining = kWarmupFrames;
        mGpuStepUpGraceFrames = 0U;
        mRamStepUpGraceFrames = 0U;
        mPrevOpaqueBlackout = false;
        mPostBlackoutBoostHoldFrames = 0U;
        mGpuStepDownHoldFrames = kGpuStepDownFrames;
        mFramesSinceStepDown = kBounceWindowFrames + 1U;
        mStableFramesSinceBounce = 0U;
        mMeasuredRatioFrom460 = kGpuDefaultMeasuredRatio460;
        mMeasuredRatioFrom384 = kGpuDefaultMeasuredRatio384;
        mHasMeasuredRatioFrom460 = false;
        mHasMeasuredRatioFrom384 = false;
        mGpuOutlierStreak = 0U;
        ResetCounters();
        ResetSmoothedUtil();
        ResetPairWindow();
        CancelPendingRatioMeasurement();
    }

  private:
    [[nodiscard]] double ExpectedRatioForTier(uint8_t tier) const noexcept {
        return (tier == 2U) ? mMeasuredRatioFrom460 : mMeasuredRatioFrom384;
    }

    [[nodiscard]] double DownThresholdForTier(uint8_t tier) const noexcept {
        if (tier == 1U) {
            const double ratio = std::max(mMeasuredRatioFrom384, kGpuStepDown307ClockRatio);
            return std::min(kGpuStepDownFrom384Fraction, kGpuStepDownTargetPostUtil307 / ratio);
        }
        return std::min(kGpuStepDownThresholdMax,
                        kGpuStepDownTargetPostUtil / ExpectedRatioForTier(tier));
    }

    void ResetRamStepUpCounters() noexcept {
        mRamHighFrames = 0U;
        mRamFastHighFrames = 0U;
        mRamDrsHighFrames = 0U;
        mRamTailLateWindowFrames = 0U;
        mRamTailLateWindowCount = 0U;
        mRamRawTailMissWindowFrames = 0U;
        mRamRawTailMissWindowCount = 0U;
        mRamInterpDropFrames = 0U;
    }

    void EngageRam1600() noexcept {
        mRam1600 = true;
        mRamStepUpGraceFrames = kRamStepUpDrsGraceFrames;
        ResetRamStepUpCounters();
        mRamLowFrames = 0U;
        ResetSmoothedUtil();
        ResetPairWindow();
    }

    void ResetCounters() noexcept {
        mGpuHighFrames = 0U;
        mGpuTailLateFrames = 0U;
        mGpuRawTailMissFrames = 0U;
        mGpuLowFrames = 0U;
        ResetRamStepUpCounters();
        mRamLowFrames = 0U;
    }

    void ResetSmoothedUtil() noexcept {
        mHasSmoothedUtil = false;
        mSmoothedUtil = 0.0;
        mSmoothedPeakUtil = 0.0;
    }

    void ResetPairWindow() noexcept {
        mHasLastStepUtil = false;
        mHasLastInterpUtil = false;
        mLastStepUtil = 0.0;
        mLastInterpUtil = 0.0;
        mInterpPairCooldown = 0U;
    }

    void CancelPendingRatioMeasurement() noexcept {
        mPendingRatioMeasurement = false;
        mPendingRatioFromTier = 0U;
        mPendingPreUtil = 0.0;
        mPendingPostSum = 0.0;
        mPendingPostFrames = 0U;
        mPendingPostSamples = 0U;
    }

    void BeginRatioMeasurement(uint8_t fromTier, double preUtil) noexcept {
        CancelPendingRatioMeasurement();
        if (fromTier == 0U || preUtil < kRatioMeasureMinPreUtil) {
            return;
        }
        mPendingRatioMeasurement = true;
        mPendingRatioFromTier = fromTier;
        mPendingPreUtil = preUtil;
    }

    void ObservePendingRatioMeasurement(double sampleUtil) noexcept {
        if (!mPendingRatioMeasurement) {
            return;
        }
        ++mPendingPostFrames;
        if (mPendingPostFrames <= kRatioMeasureSkipFrames) {
            return;
        }
        mPendingPostSum += sampleUtil;
        ++mPendingPostSamples;
        if (mPendingPostSamples < kRatioMeasureSampleFrames) {
            return;
        }
        const double postUtil = mPendingPostSum / static_cast<double>(mPendingPostSamples);
        const double rawRatio = (mPendingPreUtil > 1.0e-6) ? (postUtil / mPendingPreUtil) : 0.0;
        if (rawRatio >= 0.95 && rawRatio <= 1.50) {
            const double clamped = std::clamp(rawRatio, kGpuMeasuredRatioMin, kGpuMeasuredRatioMax);
            if (mPendingRatioFromTier == 2U) {
                mMeasuredRatioFrom460 =
                    mHasMeasuredRatioFrom460 ? (0.5 * mMeasuredRatioFrom460 + 0.5 * clamped) : clamped;
                mHasMeasuredRatioFrom460 = true;
            } else if (mPendingRatioFromTier == 1U) {
                mMeasuredRatioFrom384 =
                    mHasMeasuredRatioFrom384 ? (0.5 * mMeasuredRatioFrom384 + 0.5 * clamped) : clamped;
                mHasMeasuredRatioFrom384 = true;
            }
        }
        CancelPendingRatioMeasurement();
    }

    void OnGpuStepUp(bool causedByGpuLoad) noexcept {
        mGpuStepUpGraceFrames = kGpuStepUpDrsGraceFrames;
        if (mFramesSinceStepDown <= kBounceWindowFrames) {
            mGpuStepDownHoldFrames =
                std::min(kGpuStepDownMaxHoldFrames, mGpuStepDownHoldFrames * 2U);
            mStableFramesSinceBounce = 0U;
            if (mPendingRatioMeasurement && causedByGpuLoad) {
                if (mPendingRatioFromTier == 2U) {
                    mMeasuredRatioFrom460 = kGpuMeasuredRatioMax;
                    mHasMeasuredRatioFrom460 = true;
                } else if (mPendingRatioFromTier == 1U) {
                    mMeasuredRatioFrom384 = kGpuMeasuredRatioMax;
                    mHasMeasuredRatioFrom384 = true;
                }
            }
        }
        mFramesSinceStepDown = kBounceWindowFrames + 1U;
        CancelPendingRatioMeasurement();
    }

    void ObserveSmoothedUtil(double emaSample, double peakSample) noexcept {
        if (!mHasSmoothedUtil) {
            mSmoothedUtil = emaSample;
            mSmoothedPeakUtil = peakSample;
            mHasSmoothedUtil = true;
        } else {
            mSmoothedUtil += kGpuUtilEmaAlpha * (emaSample - mSmoothedUtil);
            mSmoothedPeakUtil += kGpuUtilEmaAlpha * (peakSample - mSmoothedPeakUtil);
        }
    }

    void StepAutoRam(bool hasGpuSample, double util, double peakSample,
                     bool pairActive, bool isInterpFrame,
                     bool drsDropped, bool opaqueBlackout,
                     bool tailLate = false,
                     bool interpDropped = false,
                     bool rawTailMissedSwap = false) noexcept {
        if (!mRam1600) {
            mRamLowFrames = 0U;
            if (mRamTailLateWindowCount > 0U) {
                if (++mRamTailLateWindowFrames >= kRamTailLateWindowFrames) {
                    mRamTailLateWindowFrames = 0U;
                    mRamTailLateWindowCount = 0U;
                }
            }
            if (mRamRawTailMissWindowCount > 0U) {
                if (++mRamRawTailMissWindowFrames >= kRamTailLateWindowFrames) {
                    mRamRawTailMissWindowFrames = 0U;
                    mRamRawTailMissWindowCount = 0U;
                }
            }
            // On pipelined 0-drain frames when GPU timestamps are active
            // (mHasSmoothedUtil == true), missing an observation is NOT load:
            // hold counters without falsely boosting a calm GPU to 1600 MHz.
            if (!hasGpuSample && mHasSmoothedUtil) {
                return;
            }
            // Require genuine GPU pressure (>= 80% util, or no GPU timer at all)
            // for drsDropped to boost RAM to 1600 MHz so breaking a RAM 1600
            // <-> DRS deadlock while GPU is calm (< 75%) cannot immediately
            // ping-pong back to 1600 MHz before DRS finishes its climb-back.
            const bool drsRamLoadHigh = !hasGpuSample || peakSample >= kRamDrsStepUpMinUtil;
            if (drsDropped && drsRamLoadHigh) {
                ++mRamDrsHighFrames;
                if (mRamDrsHighFrames >= kRamDrsStepUpFrames) {
                    EngageRam1600();
                    return;
                }
            } else {
                mRamDrsHighFrames = 0U;
            }
            // Fast RAM escalation on acute GPU overruns (> 102% budget, > 17.0 ms
            // at 60 Hz) while already at 460 MHz GPU: 2 consecutive frames step
            // 1331 -> 1600 MHz immediately instead of waiting 6 frames.
            if (hasGpuSample && util > kRamFastStepUpFraction) {
                ++mRamFastHighFrames;
                if (mRamFastHighFrames >= kRamFastStepUpFrames) {
                    EngageRam1600();
                    return;
                }
            } else if (!(pairActive && isInterpFrame && peakSample > kRamFastStepUpFraction)) {
                mRamFastHighFrames = 0U;
            }
            if (hasGpuSample && util > kRamStepUpFraction) {
                ++mRamHighFrames;
                if (mRamHighFrames >= kRamStepUpFrames) {
                    EngageRam1600();
                    return;
                }
            } else if (!(pairActive && isInterpFrame && peakSample > kRamStepUpFraction)) {
                mRamHighFrames = 0U;
            }
            // Escalate RAM to 1600 MHz on sustained GPU-bound interpolation
            // drops (>= 65% util for 4 frames) so DRS freezeDown never deadlocks
            // waiting for RAM 1600; pure CPU-bound drops stay at 1331 MHz.
            if (interpDropped && hasGpuSample && peakSample >= kRamInterpDropMinUtil) {
                ++mRamInterpDropFrames;
                if (mRamInterpDropFrames >= kRamInterpDropStepUpFrames) {
                    EngageRam1600();
                    return;
                }
            } else if (!(interpDropped && !hasGpuSample)) {
                mRamInterpDropFrames = 0U;
            }
            // Escalate RAM to 1600 MHz on sporadic GPU-bound late tails
            // (>= 72% util = >= 12.0 ms at 60 Hz, 2 hits within 150 frames)
            // before DRS drops or live scanout misses persist at 1331 MHz.
            if (tailLate && hasGpuSample && peakSample >= kRamTailLateStepUpMinUtil) {
                if (mRamTailLateWindowCount == 0U) {
                    mRamTailLateWindowFrames = 0U;
                }
                ++mRamTailLateWindowCount;
                if (mRamTailLateWindowCount >= kRamTailLateStepUpCount) {
                    EngageRam1600();
                    return;
                }
            }
            // Escalate RAM to 1600 MHz on sustained raw early-tail scanout misses
            // (>= 68% util = >= 11.3 ms at 60 Hz, 8 misses within 150 frames) so
            // active gameplay with repeated scanout misses never stays at 1331 MHz.
            if (rawTailMissedSwap && hasGpuSample && peakSample >= kRamRawTailMissStepUpMinUtil) {
                if (mRamRawTailMissWindowCount == 0U) {
                    mRamRawTailMissWindowFrames = 0U;
                }
                ++mRamRawTailMissWindowCount;
                if (mRamRawTailMissWindowCount >= kRamRawTailMissStepUpCount) {
                    EngageRam1600();
                    return;
                }
            }
            return;
        }

        // Currently at 1600 MHz RAM: step back down to 1331 MHz after
        // >= 180 consecutive frames (~3s) with smoothed utilization < 73% when
        // DRS is at MaxScale, OR >= 360 consecutive frames (~6s) under < 70%
        // even while drsDropped is true (breaking permanent RAM 1600 <-> DRS
        // deadlock during backoff/hysteresis), OR during an invisible
        // opaqueBlackout curtain under < 82% (never on missing GPU timing).
        ResetRamStepUpCounters();
        if (hasGpuSample && opaqueBlackout &&
            peakSample < kRamStepDownBlackoutFraction) {
            mRam1600 = false;
            mRamStepUpGraceFrames = 0U;
            mRamLowFrames = 0U;
            mGpuLowFrames = 0U;
            ResetSmoothedUtil();
            ResetPairWindow();
            return;
        }
        if (!hasGpuSample) {
            return;
        }
        const double downUtil = mHasSmoothedUtil ? mSmoothedUtil : util;
        const bool peakSafe = !pairActive || (mSmoothedPeakUtil < kRamStepUpFraction);
        const bool peakSafeWhileDrs = !pairActive || (mSmoothedPeakUtil < kRamStepDownFraction);
        const bool canStepDownNormal =
            !drsDropped && downUtil < kRamStepDownFraction && peakSafe;
        const bool canStepDownWhileDrs =
            drsDropped && downUtil < kRamDrsStepDownFraction && peakSafeWhileDrs;
        if (canStepDownNormal || canStepDownWhileDrs) {
            if (!tailLate && !rawTailMissedSwap && !interpDropped) {
                ++mRamLowFrames;
                const uint32_t requiredFrames =
                    drsDropped ? kRamDrsStepDownFrames : kRamStepDownFrames;
                if (mRamLowFrames >= requiredFrames) {
                    mRam1600 = false;
                    mRamStepUpGraceFrames = 0U;
                    mRamLowFrames = 0U;
                    mGpuLowFrames = 0U;
                    ResetSmoothedUtil();
                    ResetPairWindow();
                }
            } else {
                mRamLowFrames = (mRamLowFrames > kGpuLowFrameTransientPenalty)
                                    ? (mRamLowFrames - kGpuLowFrameTransientPenalty)
                                    : 0U;
            }
        } else {
            mRamLowFrames = 0U;
        }
    }

    uint8_t mGpuTier = 2U; // 0 = 307 MHz, 1 = 384 MHz, 2 = 460 MHz
    bool mRam1600 = false;
    uint32_t mWarmupRemaining = kWarmupFrames;
    uint32_t mGpuStepUpGraceFrames = 0U;
    uint32_t mRamStepUpGraceFrames = 0U;
    bool mPrevOpaqueBlackout = false;
    uint32_t mPostBlackoutBoostHoldFrames = 0U;
    uint32_t mGpuHighFrames = 0U;
    uint32_t mGpuTailLateFrames = 0U;
    uint32_t mGpuRawTailMissFrames = 0U;
    uint32_t mGpuLowFrames = 0U;
    uint32_t mGpuOutlierStreak = 0U;
    uint32_t mRamHighFrames = 0U;
    uint32_t mRamFastHighFrames = 0U;
    uint32_t mRamDrsHighFrames = 0U;
    uint32_t mRamTailLateWindowFrames = 0U;
    uint32_t mRamTailLateWindowCount = 0U;
    uint32_t mRamRawTailMissWindowFrames = 0U;
    uint32_t mRamRawTailMissWindowCount = 0U;
    uint32_t mRamInterpDropFrames = 0U;
    uint32_t mRamLowFrames = 0U;
    bool mHasSmoothedUtil = false;
    double mSmoothedUtil = 0.0;
    double mSmoothedPeakUtil = 0.0;
    // 30->60 step/interp pair window.
    bool mHasLastStepUtil = false;
    bool mHasLastInterpUtil = false;
    double mLastStepUtil = 0.0;
    double mLastInterpUtil = 0.0;
    uint8_t mInterpPairCooldown = 0U;
    // Adaptive measured clock-scaling ratio & exponential bounce-back hysteresis.
    double mMeasuredRatioFrom460 = kGpuDefaultMeasuredRatio460;
    double mMeasuredRatioFrom384 = kGpuDefaultMeasuredRatio384;
    bool mHasMeasuredRatioFrom460 = false;
    bool mHasMeasuredRatioFrom384 = false;
    bool mPendingRatioMeasurement = false;
    uint8_t mPendingRatioFromTier = 0U;
    double mPendingPreUtil = 0.0;
    double mPendingPostSum = 0.0;
    uint32_t mPendingPostFrames = 0U;
    uint32_t mPendingPostSamples = 0U;
    uint32_t mGpuStepDownHoldFrames = kGpuStepDownFrames;
    uint32_t mFramesSinceStepDown = kBounceWindowFrames + 1U;
    uint32_t mStableFramesSinceBounce = 0U;
};

// Pure constexpr helper matching HandheldClockController::HasGpuClockHeadroom():
// freezes dynamic resolution down-steps while handheld Auto GPU still has
// higher official clock tiers (< 460 MHz) or is within post-step-up grace.
[[nodiscard]] constexpr bool ShouldFreezeDrsDownForHandheldAutoClock(
    bool docked, HandheldGpuMode gpuMode, uint8_t currentGpuTier,
    uint32_t stepUpGraceFrames = 0U) noexcept {
    return !docked && gpuMode == HandheldGpuMode::Auto &&
           (currentGpuTier < 2U || stepUpGraceFrames > 0U);
}

// Pure constexpr helper matching HandheldClockController::HasClockHeadroom():
// freezes dynamic resolution down-steps while handheld Auto GPU or Auto RAM
// still has unused official clock headroom or is within post-step-up grace.
[[nodiscard]] constexpr bool ShouldFreezeDrsDownForHandheldAutoClocks(
    bool docked, HandheldGpuMode gpuMode, HandheldRamMode ramMode,
    uint8_t currentGpuTier, bool ram1600,
    uint32_t gpuStepUpGraceFrames = 0U,
    uint32_t ramStepUpGraceFrames = 0U) noexcept {
    if (ShouldFreezeDrsDownForHandheldAutoClock(docked, gpuMode, currentGpuTier,
                                                gpuStepUpGraceFrames)) {
        return true;
    }
    return !docked && ramMode == HandheldRamMode::Auto &&
           (gpuMode == HandheldGpuMode::Auto ||
            gpuMode == HandheldGpuMode::Mhz460) &&
           (!ram1600 || ramStepUpGraceFrames > 0U);
}

struct ApmPerfDispatchRequest {
    uint32_t Config = 0U;
    double GpuMs = 0.0;
    double BudgetMs = 0.0;
    bool DrsDropped = false;
    bool Blackout = false;
};

// Single-worker asynchronous coalescing dispatcher for Horizon OS nn::apm
// performance profile transitions + stderr logging. Keeps kernel IPC and SD
// log writes strictly off the render-stream critical path; coalesces rapid
// transitions to the latest requested target config and joins cleanly on shutdown.
class AsyncApmConfigDispatcher {
  public:
    using ApplyFn = void (*)(const ApmPerfDispatchRequest&, void*);

    AsyncApmConfigDispatcher() = default;
    ~AsyncApmConfigDispatcher() { Shutdown(); }

    AsyncApmConfigDispatcher(const AsyncApmConfigDispatcher&) = delete;
    AsyncApmConfigDispatcher& operator=(const AsyncApmConfigDispatcher&) = delete;

    // Pre-starts the worker thread during startup so the first live APM
    // transition never pays std::thread / stack creation on the render thread.
    // Idempotent: a started worker is reused; a stopping one is left alone.
    void Start() {
        std::lock_guard lock(mMutex);
        if (mStopping || mStarted) {
            return;
        }
        mStarted = true;
        mWorker = std::thread([this]() { WorkerLoop(); });
        mSpawnCount.fetch_add(1U, std::memory_order_relaxed);
    }

    // Number of worker threads created so far (tests and diagnostics).
    [[nodiscard]] uint32_t WorkerSpawnCount() const noexcept {
        return mSpawnCount.load(std::memory_order_relaxed);
    }

    void Enqueue(const ApmPerfDispatchRequest& request, ApplyFn applyFn, void* user = nullptr) {
        if (request.Config == 0U || applyFn == nullptr) {
            return;
        }
        {
            std::lock_guard lock(mMutex);
            if (mStopping) {
                return;
            }
            mPending = request;
            mHasPending = true;
            mApplyFn = applyFn;
            mApplyUser = user;
            if (!mStarted) {
                mStarted = true;
                mWorker = std::thread([this]() { WorkerLoop(); });
                mSpawnCount.fetch_add(1U, std::memory_order_relaxed);
            }
        }
        mWake.notify_one();
    }

    void Shutdown() noexcept {
        std::thread workerToJoin;
        {
            std::lock_guard lock(mMutex);
            mStopping = true;
            mHasPending = false;
            if (mWorker.joinable()) {
                workerToJoin = std::move(mWorker);
            }
            mStarted = false;
        }
        mWake.notify_all();
        if (workerToJoin.joinable()) {
            workerToJoin.join();
        }
        {
            std::lock_guard lock(mMutex);
            mStopping = false;
        }
    }

  private:
    void WorkerLoop() {
        for (;;) {
            ApmPerfDispatchRequest req{};
            ApplyFn fn = nullptr;
            void* user = nullptr;
            {
                std::unique_lock lock(mMutex);
                mWake.wait(lock, [&]() { return mStopping || mHasPending; });
                if (mStopping) {
                    return;
                }
                req = mPending;
                fn = mApplyFn;
                user = mApplyUser;
                mHasPending = false;
            }
            if (fn != nullptr) {
                fn(req, user);
            }
        }
    }

    std::mutex mMutex;
    std::condition_variable mWake;
    std::thread mWorker;
    ApmPerfDispatchRequest mPending{};
    ApplyFn mApplyFn = nullptr;
    void* mApplyUser = nullptr;
    bool mHasPending = false;
    bool mStarted = false;
    bool mStopping = false;
    std::atomic<uint32_t> mSpawnCount{0U};
};

inline AsyncApmConfigDispatcher& SwitchApmAsyncDispatcher() noexcept {
    static AsyncApmConfigDispatcher dispatcher;
    return dispatcher;
}

// Called from the early Switch I/O thread beside WarmSwitchClockReader().
inline void WarmSwitchApmAsyncDispatcher() noexcept {
    try {
        SwitchApmAsyncDispatcher().Start();
    } catch (...) {
    }
}

inline void ShutdownSwitchApmAsyncDispatcher() noexcept {
    SwitchApmAsyncDispatcher().Shutdown();
}

struct SwitchClockDisplayInfo {
    int CpuMhz = 1020;
    int GpuMhz = 307;
    int RamMhz = 1331;
    bool Measured = false;
};

// Resolves the live Switch CPU / GPU / RAM clocks for the corner overlay:
// uses measured sys-clk frequencies whenever available, otherwise falls back
// deterministically to docked stock clocks (1020 / 768 / 1600 MHz) or the
// active official Horizon OS nn::apm handheld performance profile.
[[nodiscard]] constexpr SwitchClockDisplayInfo ResolveSwitchClockDisplayInfo(
    bool docked,
    uint32_t lastAppliedHandheldApmConfig,
    HandheldGpuMode gpuMode,
    HandheldRamMode ramMode,
    int measuredCpuMhz = -1,
    int measuredGpuMhz = -1,
    int measuredRamMhz = -1) noexcept {
    if (measuredGpuMhz > 0 && measuredRamMhz > 0) {
        return {
            measuredCpuMhz > 0 ? measuredCpuMhz : 1020,
            measuredGpuMhz,
            measuredRamMhz,
            true,
        };
    }
    if (docked) {
        return {1020, 768, 1600, false};
    }
    const uint32_t cfg = (lastAppliedHandheldApmConfig != 0U)
                             ? lastAppliedHandheldApmConfig
                             : ResolveStartupHandheldApmConfig(gpuMode, ramMode);
    switch (cfg) {
    case kApmHandheldGpu307Ram1331:
        return {1020, 307, 1331, false};
    case kApmHandheldGpu384Ram1331:
        return {1020, 384, 1331, false};
    case kApmHandheldGpu460Ram1331:
        return {1020, 460, 1331, false};
    case kApmHandheldGpu460Ram1600:
        return {1020, 460, 1600, false};
    default:
        return {1020, 307, 1331, false};
    }
}

inline void FormatSwitchClockOverlayText(
    const SwitchClockDisplayInfo& info, char* outBuf, size_t outBufSize) noexcept {
    if (outBuf == nullptr || outBufSize == 0U) {
        return;
    }
    std::snprintf(outBuf, outBufSize, "CPU %d  GPU %d  RAM %d MHz",
                  info.CpuMhz, info.GpuMhz, info.RamMhz);
}

// Corner placement policy for the live clock speeds pill:
// - Bottom-right by default when the FPS counter is Off (0) or Bottom-Left (1)
//   so bottom-left HUD items (e.g. reserve-item slots) stay completely clear.
// - Shifts opposite to bottom-left only when the FPS counter occupies
//   Bottom-Right (2).
[[nodiscard]] constexpr bool ClockOverlayOnBottomRight(
    bool clockOverlayOn, int fpsCounterPosition) noexcept {
    return clockOverlayOn && (fpsCounterPosition != 2);
}

[[nodiscard]] constexpr bool ClockOverlayOnBottomLeft(
    bool clockOverlayOn, int fpsCounterPosition) noexcept {
    return clockOverlayOn && (fpsCounterPosition == 2);
}

} // namespace Sm3dlNativeGame
