#pragma once

// Late controller read across presentation cadences (config/input_frame_delay;
// the comparison cycle's "framedelay" turns it, and
// config/input_frame_delay_cross="0" disables Stage 2 cross-boundary delay).
//
// Stage 1 (pre-boundary):
//   The game thread reads the controller, runs a pass, and blocks at the
//   frame-ending submit until the render thread finishes frame K-1 at D_{K-1}.
//   Sleeping before the controller read by the sliding-window minimum slack
//   minus kMarginMs (2.0 ms, capped at 12.5 ms across all four buckets) moves
//   the controller poll closer to D_{K-1} with two-tier backoff:
//   - Hard near-miss (< 0.25 ms): instant drop to 0.0 ms for 16 passes.
//   - Soft near-miss (0.25..1.50 ms): proportional step-down clamping the
//     window to the observed slack and cooling Stage 2 without oscillating
//     Stage 1 to 0.0 ms.
//
// Stage 2 (closed-loop cross-boundary):
//   When the render thread and GPU have proven spare headroom inside frame K
//   (TailFence signaled before swap, zero deadline misses, PacerWaitMs >= 1.0
//   ms, and GpuWallSlackMs >= 1.0 ms across a full window), Stage 2 adds
//   cross-boundary delay so handoff intentionally crosses D_{K-1} and trims
//   input-to-photon latency further. SingleNonStep never uses Stage 2 so
//   interpolated in-between frames keep their full GPU window and SingleStep
//   starts cleanly on D_{K-1}. Any single unsafe render sample instantly
//   zeroes Stage 2 for kRenderCooldownPasses while keeping Stage 1 intact.
//
// Unified adaptive mode (SetUnifiedAdaptiveEnabled(true); enabled by default
// on Switch via config/input_frame_delay_adaptive, "0" disables for A/B):
//   1. Eliminates double-margin subtraction (2.0 + 2.5 = 4.5 ms) when Stage 2
//      is active and healthy by budgeting a single continuous end-to-end
//      deadline margin (kAdaptiveEndToEndMarginMs = 2.75 ms) before D_K.
//   2. Safely raises the cross-boundary ceiling up to kAdaptiveMaxCrossBoundaryMs
//      (10.0 ms, total 22.0 ms single / 36.0 ms Pair) bounded by both the
//      bucket's minimum game slack and (for SingleStep) SingleNonStep's minimum
//      game slack minus kAdaptiveBackoffSlackGuardMs (0.5 ms), guaranteeing
//      instant 1-frame recovery to render_idle == 0.0 on any sudden GPU spike.
//   3. Ramps Stage 1 conservatively starting at kWarmupMinPasses (4) clean
//      passes with an extra transient safety margin (+2.0 ms decaying linearly
//      to 0.0 ms at kWindow = 12), eliminating 400 ms zero-delay lag spikes in
//      Pair mode and across scene transitions. Stage 2 still requires full
//      12-pass warmed-up game and render windows.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace Sm3dlNativeGame {

// Estimates remaining GPU-wall slack inside a presentation period, accounting
// for render-thread CPU lead time before the GPU starts/completes the scanout
// tail so Stage 2 cross-boundary delay never pushes a ~10 ms GPU frame past
// the pre-vsync swap deadline.
[[nodiscard]] inline double ComputeRenderGpuWallSlackMs(
    double periodMs,
    double renderIdleMs,
    double renderBusyMs,
    double gpuMs,
    double pacerWaitMs,
    double swapMs,
    double measuredTailWallSlackMs = -1.0) noexcept {
    const double swapStallPenaltyMs = std::max(0.0, swapMs - 1.5);
    const double pacerSlack = std::max(0.0, pacerWaitMs - swapStallPenaltyMs);
    // When hardware GPU timestamps measured exact wall slack from tail-end
    // completion to swap (deko3d early-tail), use that directly instead of
    // the conservative synthetic renderLeadMs estimate.
    if (std::isfinite(measuredTailWallSlackMs) && measuredTailWallSlackMs >= 0.0) {
        const double maxPeriod = (std::isfinite(periodMs) && periodMs > 0.0) ? periodMs : pacerSlack;
        const double measured = std::clamp(measuredTailWallSlackMs - swapStallPenaltyMs, 0.0, maxPeriod);
        return std::min(pacerSlack, measured);
    }
    if (!(gpuMs > 0.0) || !std::isfinite(gpuMs)) {
        return pacerSlack;
    }
    const double idle = (std::isfinite(renderIdleMs) && renderIdleMs > 0.0) ? renderIdleMs : 0.0;
    const double busy = (std::isfinite(renderBusyMs) && renderBusyMs > 0.0) ? renderBusyMs : 0.0;
    // With early scene-part submits the GPU overlaps part of render-thread
    // recording, but cannot start before the first submit (~half of render CPU,
    // capped at 4 ms) and cannot run the ~1.5 ms scanout tail until recording
    // ends. Take the tighter of both physical bounds.
    const double renderLeadMs = std::min(busy * 0.5, 4.0);
    const double gpuFinishBoundMs =
        std::max(idle + renderLeadMs + gpuMs, idle + busy + 1.5);
    const double wallSlack = std::max(0.0, periodMs - gpuFinishBoundMs - swapStallPenaltyMs);
    return std::min(pacerSlack, wallSlack);
}

class InputFrameDelay {
  public:
    enum class CadenceBucket : uint8_t {
        Pair = 0,
        SingleStep = 1,
        SingleNonStep = 2,
        Native30 = 3,
    };

    struct RenderHeadroomSample {
        double RenderIdleMs = 0.0;
        double PacerWaitMs = 0.0;
        double GpuWallSlackMs = 0.0;
        bool GpuFinishedBeforeSwap = false;
        bool DeadlineMissed = false;
        double PrePrepareWaitMs = 0.0;
        double GpuMs = 0.0;
        double PeriodMs = 0.0;
    };

    static constexpr size_t kBucketCount = 4U;
    static constexpr size_t kWindow = 12U;
    static constexpr double kMarginMs = 2.0;
    static constexpr double kCapMs = 12.5;
    static constexpr double kSingleStepCapMs = 12.5;
    static constexpr double kPairCapMs = 24.0;
    static constexpr double kHardNearMissMs = 0.25;
    static constexpr double kSoftNearMissMs = 1.50;
    static constexpr double kNearMissMs = kHardNearMissMs;
    static constexpr uint32_t kCooldownPasses = 6U;
    static constexpr uint32_t kSceneTransitionCooldownPasses = 16U;
    static constexpr double kDefaultInterpolatedSafetyMarginMs = 1.25;

    static constexpr double kRenderMarginMs = 2.5;
    static constexpr double kRenderMinSafeSlackMs = 1.0;
    static constexpr double kMaxCrossBoundaryMs = 6.0;
    static constexpr double kTotalDelayCapMs = 16.0;
    static constexpr double kPairTotalDelayCapMs = 28.0;
    static constexpr uint32_t kRenderCooldownPasses = 12U;
    static constexpr uint32_t kSoftRenderCooldownPasses = 6U;
    static constexpr double kStage1RenderStepDownMs = 1.0;
    static constexpr double kStage1RenderRecoveryStepMs = 1.0;
    static constexpr uint32_t kStage1RenderRecoveryPasses = 6U;
    // Stage 1 pre-boundary delay finishes before D_{K-1} and does not consume
    // frame K's GPU window; only taper Stage 1 when GPU headroom drops below
    // 3.5 ms (>13.17 ms at 60 Hz) down to a 1.5 ms floor (>15.17 ms at 60 Hz).
    static constexpr double kStage1GpuFullHeadroomMs = 3.5;
    static constexpr double kStage1GpuFloorMs = 1.5;
    static constexpr double kStage2GpuMinFreeMs = 3.5;

    // Unified adaptive low-latency constants (active when
    // SetUnifiedAdaptiveEnabled(true)).
    static constexpr size_t kWarmupMinPasses = 4U;
    static constexpr double kWarmupExtraMarginMs = 2.0;
    static constexpr double kAdaptiveCapMs = 14.0;
    static constexpr double kAdaptivePairCapMs = 26.0;
    static constexpr double kAdaptiveEndToEndMarginMs = 2.75;
    static constexpr double kAdaptiveMaxCrossBoundaryMs = 10.0;
    static constexpr double kAdaptiveTotalDelayCapMs = 22.0;
    static constexpr double kAdaptivePairTotalDelayCapMs = 36.0;
    static constexpr double kAdaptiveBackoffSlackGuardMs = 0.5;

    [[nodiscard]] static constexpr double CapMsForBucket(CadenceBucket bucket) noexcept {
        if (bucket == CadenceBucket::Pair) return kPairCapMs;
        return bucket == CadenceBucket::SingleStep ? kSingleStepCapMs : kCapMs;
    }

    [[nodiscard]] static constexpr double TotalCapMsForBucket(CadenceBucket bucket) noexcept {
        return bucket == CadenceBucket::Pair ? kPairTotalDelayCapMs : kTotalDelayCapMs;
    }

    // Computes a GPU-budgeted ceiling for Stage 1 pre-boundary delay from
    // remaining GPU headroom inside the presentation period (periodMs - gpuMs).
    // When GPU work leaves >= 6.0 ms before VSync (e.g. <= 10.67 ms at 60 Hz),
    // Stage 1 is uncapped; as GPU load approaches the VSync deadline (12-14 ms
    // at 60 Hz), Stage 1 tapers smoothly to 0.0 ms so game-thread delay never
    // starves the render thread or pushes heavy GPU scanout past VSync.
    [[nodiscard]] static constexpr double ComputeStage1GpuCapMsFromFree(
        double gpuFreeMs, double stage1CapMs) noexcept {
        if (!(stage1CapMs > 0.0)) {
            return 0.0;
        }
        if (gpuFreeMs >= kStage1GpuFullHeadroomMs) {
            return stage1CapMs;
        }
        if (gpuFreeMs <= kStage1GpuFloorMs) {
            return 0.0;
        }
        const double t =
            (gpuFreeMs - kStage1GpuFloorMs) /
            (kStage1GpuFullHeadroomMs - kStage1GpuFloorMs);
        return stage1CapMs * t * t;
    }

    [[nodiscard]] static inline double ComputeStage1GpuCapMs(
        double periodMs, double gpuMs, double stage1CapMs) noexcept {
        if (!(gpuMs > 0.0) || !(periodMs > 0.0) ||
            !std::isfinite(gpuMs) || !std::isfinite(periodMs)) {
            return std::max(0.0, stage1CapMs);
        }
        return ComputeStage1GpuCapMsFromFree(
            std::max(0.0, periodMs - gpuMs), std::max(0.0, stage1CapMs));
    }

    [[nodiscard]] double ActiveCapMsForBucket(CadenceBucket bucket) const noexcept {
        const double base = !mUnifiedAdaptiveEnabled
                                ? CapMsForBucket(bucket)
                                : (bucket == CadenceBucket::Pair ? kAdaptivePairCapMs : kAdaptiveCapMs);
        return std::max(0.0, base - mExtraSafetyMarginMs);
    }

    [[nodiscard]] double ActiveTotalCapMsForBucket(CadenceBucket bucket) const noexcept {
        const double base = !mUnifiedAdaptiveEnabled
                                ? TotalCapMsForBucket(bucket)
                                : (bucket == CadenceBucket::Pair ? kAdaptivePairTotalDelayCapMs
                                                                 : kAdaptiveTotalDelayCapMs);
        return std::max(0.0, base - mExtraSafetyMarginMs);
    }

    void SetExtraSafetyMarginMs(double marginMs) noexcept {
        mExtraSafetyMarginMs =
            (std::isfinite(marginMs) && marginMs > 0.0) ? std::min(marginMs, 8.0) : 0.0;
    }

    [[nodiscard]] double ExtraSafetyMarginMs() const noexcept {
        return mExtraSafetyMarginMs;
    }

    void SetCrossBoundaryEnabled(bool enabled) noexcept {
        mCrossBoundaryEnabled = enabled;
    }

    [[nodiscard]] bool CrossBoundaryEnabled() const noexcept {
        return mCrossBoundaryEnabled;
    }

    void SetUnifiedAdaptiveEnabled(bool enabled) noexcept {
        mUnifiedAdaptiveEnabled = enabled;
    }

    [[nodiscard]] bool UnifiedAdaptiveEnabled() const noexcept {
        return mUnifiedAdaptiveEnabled;
    }

    // After the frame-ending submit of a pass in the specified cadence bucket.
    // When Stage 2 intentionally crosses D_{K-1}, submitWaitMs is naturally 0
    // and the crossing distance appears as renderIdleMs; reconstructing
    // effectiveWait = submitWaitMs + expectedCrossBoundaryMs - renderIdleMs
    // and slack = submitWaitMs + appliedDelayMs - renderIdleMs keeps Stage 1
    // accurate without false hard-backoff.
    void Observe(CadenceBucket bucket, double submitWaitMs,
                 double appliedDelayMs = 0.0,
                 double expectedCrossBoundaryMs = 0.0,
                 double renderIdleMs = 0.0) noexcept {
        BucketState& state = mBuckets[BucketIndex(bucket)];
        if (!std::isfinite(submitWaitMs)) {
            state.Cooldown = kCooldownPasses;
            state.Count = 0U;
            state.RenderCooldown = kRenderCooldownPasses;
            state.RenderCount = 0U;
            return;
        }
        const double wait = std::max(0.0, submitWaitMs);
        const double applied =
            (std::isfinite(appliedDelayMs) && appliedDelayMs > 0.0)
                ? appliedDelayMs
                : 0.0;
        const double expectedCross =
            (std::isfinite(expectedCrossBoundaryMs) && expectedCrossBoundaryMs > 0.0)
                ? expectedCrossBoundaryMs
                : 0.0;
        const double idle =
            (std::isfinite(renderIdleMs) && renderIdleMs > 0.0)
                ? renderIdleMs
                : 0.0;

        const double effectiveWait = wait + expectedCross - idle;
        const double slack = std::max(0.0, wait + applied - idle);

        if (effectiveWait < kHardNearMissMs) {
            state.Cooldown = kCooldownPasses;
            state.Count = 0U;
            state.RenderCooldown = kRenderCooldownPasses;
            state.RenderCount = 0U;
            return;
        }
        if (effectiveWait < kSoftNearMissMs) {
            // Proportional step-down: clamp every entry in the sliding window
            // to <= slack and briefly cool Stage 2 so Stage 1 steps back smoothly
            // without oscillating to 0.0 ms.
            if (state.Cooldown > 0U) --state.Cooldown;
            state.RenderCooldown =
                std::max(state.RenderCooldown, kSoftRenderCooldownPasses);
            state.RenderCount = 0U;
            for (size_t index = 0U; index < state.Count; ++index) {
                state.Slack[index] = std::min(state.Slack[index], slack);
            }
            state.Slack[state.Next] = slack;
            state.Next = (state.Next + 1U) % kWindow;
            state.Count = std::min(state.Count + 1U, kWindow);
            return;
        }
        if (state.Cooldown > 0U) --state.Cooldown;
        state.Slack[state.Next] = slack;
        state.Next = (state.Next + 1U) % kWindow;
        state.Count = std::min(state.Count + 1U, kWindow);
    }

    // Overload matching Observe(submitWaitMs, bucket[, appliedDelayMs, ...]).
    void Observe(double submitWaitMs, CadenceBucket bucket,
                 double appliedDelayMs = 0.0,
                 double expectedCrossBoundaryMs = 0.0,
                 double renderIdleMs = 0.0) noexcept {
        Observe(bucket, submitWaitMs, appliedDelayMs, expectedCrossBoundaryMs,
                renderIdleMs);
    }

    // Backwards-compatible Pair-only overload: pairPass == true observes
    // CadenceBucket::Pair; pairPass == false resets the Pair bucket window.
    void Observe(bool pairPass, double submitWaitMs,
                 double appliedDelayMs = 0.0) noexcept {
        if (!pairPass) {
            auto& pairState = mBuckets[BucketIndex(CadenceBucket::Pair)];
            pairState.Count = 0U;
            pairState.RenderCount = 0U;
            return;
        }
        Observe(CadenceBucket::Pair, submitWaitMs, appliedDelayMs);
    }

    // Backwards-compatible overload matching Observe(submitWaitMs, pairPass[, appliedDelayMs]).
    void Observe(double submitWaitMs, bool pairPass,
                 double appliedDelayMs = 0.0) noexcept {
        Observe(pairPass, submitWaitMs, appliedDelayMs);
    }

    // Closed-loop Stage 2 render/GPU headroom observation from the render thread.
    // The first unsafe render sample instantly zeroes Stage 2 for
    // kRenderCooldownPasses while keeping Stage 1 intact. If an actual
    // presentation deadline miss or render-starved GPU tail persists while
    // Stage 2 is already off, Stage 1 steps down smoothly by
    // kStage1RenderStepDownMs until frames finish on time, then recovers after
    // clean headroom returns. Pure GPU-bound frames with zero render idle and
    // zero deadline miss never falsely lock out Stage 1 (pre-boundary delay
    // finishes before D_{K-1} and has no effect on GPU fillrate).
    void ObserveRenderHeadroom(CadenceBucket bucket,
                               const RenderHeadroomSample& sample) noexcept {
        BucketState& state = mBuckets[BucketIndex(bucket)];
        const bool invalid =
            !std::isfinite(sample.RenderIdleMs) ||
            !std::isfinite(sample.PacerWaitMs) ||
            !std::isfinite(sample.GpuWallSlackMs) ||
            !std::isfinite(sample.PrePrepareWaitMs);
        const double prePrepareWaitMs =
            (!invalid && sample.PrePrepareWaitMs > 0.0) ? sample.PrePrepareWaitMs : 0.0;
        const bool hasGpuTiming =
            !invalid && std::isfinite(sample.GpuMs) && sample.GpuMs > 0.0 &&
            std::isfinite(sample.PeriodMs) && sample.PeriodMs > 0.0;
        const double gpuFreeMs =
            hasGpuTiming ? std::max(0.0, sample.PeriodMs - sample.GpuMs) : 0.0;
        if (hasGpuTiming) {
            state.GpuFree[state.GpuFreeNext] = gpuFreeMs;
            state.GpuFreeNext = (state.GpuFreeNext + 1U) % kWindow;
            state.GpuFreeCount = std::min(state.GpuFreeCount + 1U, kWindow);
        }
        const bool prePrepareStarved = sample.DeadlineMissed && prePrepareWaitMs > 0.25;
        const bool gpuOrDeadlineLate =
            invalid || !sample.GpuFinishedBeforeSwap || sample.DeadlineMissed;
        const bool gpuTightLate =
            !invalid && !sample.GpuFinishedBeforeSwap &&
            (sample.GpuWallSlackMs < kRenderMarginMs ||
             (hasGpuTiming && gpuFreeMs < kStage1GpuFullHeadroomMs));
        const bool stage1CausalLate =
            invalid ||
            ((sample.DeadlineMissed || !sample.GpuFinishedBeforeSwap) &&
             sample.RenderIdleMs > 0.25) ||
            prePrepareStarved || gpuTightLate;
        const bool tightSlack =
            !invalid && (sample.PacerWaitMs < kRenderMinSafeSlackMs ||
                         sample.GpuWallSlackMs < kRenderMinSafeSlackMs);
        if (gpuOrDeadlineLate) {
            const bool stage2AlreadyOff =
                state.RenderCooldown > 0U || !mCrossBoundaryEnabled;
            state.RenderCooldown = kRenderCooldownPasses;
            state.RenderCount = 0U;
            if (stage1CausalLate) {
                state.Stage1RenderCleanStreak = 0U;
                if (stage2AlreadyOff || prePrepareStarved || gpuTightLate) {
                    const double stepDown = prePrepareStarved
                        ? std::max(kStage1RenderStepDownMs, prePrepareWaitMs)
                        : kStage1RenderStepDownMs;
                    state.Stage1RenderPenaltyMs = std::min(
                        ActiveCapMsForBucket(bucket),
                        state.Stage1RenderPenaltyMs + stepDown);
                }
            } else if (!sample.DeadlineMissed) {
                // Pure GPU-bound or transient FIFO-2 !GpuFinishedBeforeSwap
                // where Stage 1 did not starve the render thread
                // (RenderIdleMs <= 0.25): keep Stage 2 off, but allow any
                // prior Stage 1 penalty to unwind instead of deadlocking.
                if (state.Stage1RenderPenaltyMs > 0.0) {
                    ++state.Stage1RenderCleanStreak;
                    if (state.Stage1RenderCleanStreak >= kStage1RenderRecoveryPasses) {
                        state.Stage1RenderCleanStreak = 0U;
                        state.Stage1RenderPenaltyMs = std::max(
                            0.0, state.Stage1RenderPenaltyMs - kStage1RenderRecoveryStepMs);
                    }
                }
            } else {
                state.Stage1RenderCleanStreak = 0U;
            }
            return;
        }
        const double idle = std::max(0.0, sample.RenderIdleMs);
        const double totalHeadroom =
            std::min(sample.PacerWaitMs, sample.GpuWallSlackMs) + idle;
        if (tightSlack) {
            // Proportional Stage 2 step-down on tight (but on-time) render
            // slack: clamp the render headroom window down so Stage 2 settles
            // smoothly at the safe ceiling instead of sawtoothing 0 <-> +6 ms.
            state.Stage1RenderCleanStreak = 0U;
            for (size_t index = 0U; index < state.RenderCount; ++index) {
                state.RenderHeadroom[index] =
                    std::min(state.RenderHeadroom[index], totalHeadroom);
            }
            state.RenderHeadroom[state.RenderNext] = totalHeadroom;
            state.RenderNext = (state.RenderNext + 1U) % kWindow;
            state.RenderCount = std::min(state.RenderCount + 1U, kWindow);
            return;
        }
        if (state.Stage1RenderPenaltyMs > 0.0) {
            ++state.Stage1RenderCleanStreak;
            if (state.Stage1RenderCleanStreak >= kStage1RenderRecoveryPasses) {
                state.Stage1RenderCleanStreak = 0U;
                state.Stage1RenderPenaltyMs = std::max(
                    0.0, state.Stage1RenderPenaltyMs - kStage1RenderRecoveryStepMs);
            }
        }
        if (state.RenderCooldown > 0U) --state.RenderCooldown;
        state.RenderHeadroom[state.RenderNext] = totalHeadroom;
        state.RenderNext = (state.RenderNext + 1U) % kWindow;
        state.RenderCount = std::min(state.RenderCount + 1U, kWindow);
    }

    // Stage 1 pre-boundary delay only.
    [[nodiscard]] double Stage1DelayMs(CadenceBucket bucket) const noexcept {
        const BucketState& state = mBuckets[BucketIndex(bucket)];
        if (state.Cooldown > 0U) return 0.0;
        const size_t minPasses =
            mUnifiedAdaptiveEnabled ? kWarmupMinPasses : kWindow;
        if (state.Count < minPasses) return 0.0;
        const double smallest = MinSlack(state);
        double extraMargin = 0.0;
        if (mUnifiedAdaptiveEnabled && state.Count < kWindow) {
            const double remaining = static_cast<double>(kWindow - state.Count);
            const double span = static_cast<double>(kWindow - kWarmupMinPasses);
            extraMargin = kWarmupExtraMarginMs * (remaining / span);
        }
        const double baseCap = ActiveCapMsForBucket(bucket);
        const double gpuCap =
            (state.GpuFreeCount > 0U)
                ? ComputeStage1GpuCapMsFromFree(MinGpuFree(state), baseCap)
                : baseCap;
        const double effectiveCap = std::min(baseCap, gpuCap);
        const double raw = std::clamp(
            smallest - kMarginMs - extraMargin - mExtraSafetyMarginMs, 0.0,
            effectiveCap);
        return std::max(0.0, raw - state.Stage1RenderPenaltyMs);
    }

    // Stage 2 cross-boundary delay only (requires healthy warmed-up Stage 1 + render windows).
    // SingleNonStep stays strictly pre-boundary so interpolated in-between
    // frames keep their full GPU budget and SingleStep starts cleanly on D_{K-1}.
    [[nodiscard]] double CrossBoundaryDelayMs(CadenceBucket bucket) const noexcept {
        if (!mCrossBoundaryEnabled || bucket == CadenceBucket::SingleNonStep) return 0.0;
        const BucketState& state = mBuckets[BucketIndex(bucket)];
        if (state.Cooldown > 0U || state.Count < kWindow) return 0.0;
        if (state.Stage1RenderPenaltyMs > 0.0) return 0.0;
        if (state.RenderCooldown > 0U || state.RenderCount < kWindow) return 0.0;
        if (state.GpuFreeCount > 0U && MinGpuFree(state) < kStage2GpuMinFreeMs) {
            return 0.0;
        }
        const double smallestRender = MinRenderHeadroom(state);
        if (!mUnifiedAdaptiveEnabled) {
            return std::clamp(smallestRender - kRenderMarginMs - mExtraSafetyMarginMs,
                              0.0, kMaxCrossBoundaryMs);
        }
        const double smallestSlack = MinSlack(state);
        const double stage1 = Stage1DelayMs(bucket);
        // Guarantee instant 1-frame backoff to render_idle == 0.0 by bounding
        // crossing distance below both this bucket's minimum game slack and
        // (for 30->60 Hz alternating SingleStep) SingleNonStep's minimum slack.
        double maxSafeCross = std::min(
            kAdaptiveMaxCrossBoundaryMs,
            std::max(0.0, smallestSlack - kAdaptiveBackoffSlackGuardMs));
        if (bucket == CadenceBucket::SingleStep) {
            const BucketState& nonStep = mBuckets[BucketIndex(CadenceBucket::SingleNonStep)];
            if (nonStep.Count >= kWarmupMinPasses) {
                maxSafeCross = std::min(
                    maxSafeCross,
                    std::max(0.0, MinSlack(nonStep) - kAdaptiveBackoffSlackGuardMs));
            }
        }
        const double endToEndMargin = kAdaptiveEndToEndMarginMs + mExtraSafetyMarginMs;
        if (smallestRender <= endToEndMargin) {
            return 0.0;
        }
        // Continuous unified end-to-end budget across both native-60 (extra=0)
        // and interpolated-60 (extra>0): avoids double-subtracting Stage 1's
        // (kMarginMs + extra) on top of Stage 2's endToEndMargin while
        // preserving the full endToEndMargin (e.g. 4.00 ms) before D_K.
        const double endToEndBudget =
            smallestSlack + smallestRender - endToEndMargin;
        const double unifiedTotal = std::min(
            std::min(endToEndBudget, smallestSlack + maxSafeCross),
            ActiveTotalCapMsForBucket(bucket));
        return std::max(0.0, unifiedTotal - stage1);
    }

    // Effective delay before the controller read of the next pass in the given bucket.
    [[nodiscard]] double DelayMs(CadenceBucket bucket) const noexcept {
        const double stage1 = Stage1DelayMs(bucket);
        const double stage2 = CrossBoundaryDelayMs(bucket);
        return std::clamp(stage1 + stage2, 0.0, ActiveTotalCapMsForBucket(bucket));
    }

    // Backwards-compatible query (defaults to CadenceBucket::Pair).
    [[nodiscard]] double NextDelayMs(CadenceBucket bucket = CadenceBucket::Pair) const noexcept {
        return DelayMs(bucket);
    }

    // Clears accumulated slack across a stage transition (e.g. exiting a light
    // loading card into a heavy 3D level) so the previous light scene's delay
    // never slams the first frames of the new stage.
    void CoolForSceneTransition() noexcept {
        for (auto& state : mBuckets) {
            state.Count = 0U;
            state.RenderCount = 0U;
            state.GpuFreeCount = 0U;
            state.GpuFreeNext = 0U;
            state.Cooldown = std::max(state.Cooldown, kSceneTransitionCooldownPasses);
            state.RenderCooldown = std::max(state.RenderCooldown, kSceneTransitionCooldownPasses);
            state.Stage1RenderPenaltyMs = 0.0;
            state.Stage1RenderCleanStreak = 0U;
        }
    }

    // Returns true when InputFrameDelay must stay cooled and suppressed due to
    // an active fade/blackout/scene transition, cutscene/wipe, or an explicit
    // non-gameplay UI scene (Title, FileSelect, Menu, Dialog, etc.).
    [[nodiscard]] static constexpr bool ShouldSuppressForVisualState(
        bool upperFadeActive, bool opaqueBlackout, bool sceneTransitionActive,
        bool nonGameplayUiScene, bool cutsceneOrWipeActive = false) noexcept {
        return upperFadeActive || opaqueBlackout || sceneTransitionActive ||
               nonGameplayUiScene || cutsceneOrWipeActive;
    }

    // Returns true when InputFrameDelay should cool immediately because a
    // deferred raw-copy CPU readback, a Block-to-Linear screen capture, or an
    // isolated (non-steady-state) raw copy occurred. Steady per-frame bloom
    // copies (framesSinceLastRawCopy < 8) do not suppress InputFrameDelay.
    [[nodiscard]] static constexpr bool ShouldCoolForRawCopy(
        bool deferredReadResolved, bool b2lCopyCaptured,
        bool rawCopyCaptured, uint64_t framesSinceLastRawCopy) noexcept {
        return deferredReadResolved || b2lCopyCaptured ||
               (rawCopyCaptured && framesSinceLastRawCopy >= 8U);
    }

    // Clears all cadence buckets (e.g. on focus resume or presentation mode switch).
    void Reset() noexcept {
        for (auto& state : mBuckets) {
            state = {};
        }
    }

    // Clears a single cadence bucket.
    void Reset(CadenceBucket bucket) noexcept {
        mBuckets[BucketIndex(bucket)] = {};
    }

  private:
    struct BucketState {
        std::array<double, kWindow> Slack{};
        size_t Next = 0U;
        size_t Count = 0U;
        uint32_t Cooldown = 0U;

        std::array<double, kWindow> RenderHeadroom{};
        size_t RenderNext = 0U;
        size_t RenderCount = 0U;
        uint32_t RenderCooldown = 0U;
        std::array<double, kWindow> GpuFree{};
        size_t GpuFreeNext = 0U;
        size_t GpuFreeCount = 0U;
        double Stage1RenderPenaltyMs = 0.0;
        uint32_t Stage1RenderCleanStreak = 0U;
    };

    [[nodiscard]] static double MinSlack(const BucketState& state) noexcept {
        double smallest = state.Slack[0];
        for (size_t index = 1U; index < state.Count; ++index) {
            smallest = std::min(smallest, state.Slack[index]);
        }
        return smallest;
    }

    [[nodiscard]] static double MinRenderHeadroom(const BucketState& state) noexcept {
        double smallest = state.RenderHeadroom[0];
        for (size_t index = 1U; index < state.RenderCount; ++index) {
            smallest = std::min(smallest, state.RenderHeadroom[index]);
        }
        return smallest;
    }

    [[nodiscard]] static double MinGpuFree(const BucketState& state) noexcept {
        double smallest = state.GpuFree[0];
        for (size_t index = 1U; index < state.GpuFreeCount; ++index) {
            smallest = std::min(smallest, state.GpuFree[index]);
        }
        return smallest;
    }

    [[nodiscard]] static constexpr size_t BucketIndex(CadenceBucket bucket) noexcept {
        const size_t idx = static_cast<size_t>(bucket);
        return idx < kBucketCount ? idx : 0U;
    }

    std::array<BucketState, kBucketCount> mBuckets{};
    bool mCrossBoundaryEnabled = true;
    bool mUnifiedAdaptiveEnabled = false;
    double mExtraSafetyMarginMs = 0.0;
};

} // namespace Sm3dlNativeGame
