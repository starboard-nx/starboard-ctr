#pragma once

// Late controller read across presentation cadences (config/input_frame_delay;
// the comparison cycle's "framedelay" turns it, and
// config/input_frame_delay_cross="0" disables Stage 2 cross-boundary delay).
//
// Stage 1 (pre-boundary):
//   The game thread reads the controller, runs a pass, and blocks at the
//   frame-ending submit until the render thread finishes frame K-1 at D_{K-1}.
//   Sleeping before the controller read by the sliding-window minimum slack
//   minus kMarginMs (2.5 ms, capped at 10.5 ms across all four buckets) moves
//   the controller poll closer to D_{K-1} with two-tier backoff:
//   - Hard near-miss (< 0.75 ms): instant drop to 0.0 ms for 30 passes.
//   - Soft near-miss (0.75..1.75 ms): proportional step-down clamping the
//     window to the observed slack without oscillating to 0.0 ms.
//
// Stage 2 (closed-loop cross-boundary):
//   When the render thread and GPU have proven spare headroom inside frame K
//   (TailFence signaled before swap, zero deadline misses, PacerWaitMs >= 2.5
//   ms, and GpuWallSlackMs >= 2.5 ms across a full window), Stage 2 adds up to
//   +4.0 ms (minus 3.0 ms render margin, total capped at 16.0 ms) so handoff
//   intentionally crosses D_{K-1} and trims input-to-photon latency further.
//   Any single unsafe render sample instantly zeroes Stage 2 for 60 passes
//   while keeping Stage 1 intact.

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
    double swapMs) noexcept {
    const double swapStallPenaltyMs = std::max(0.0, swapMs - 1.5);
    const double pacerSlack = std::max(0.0, pacerWaitMs - swapStallPenaltyMs);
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
    };

    static constexpr size_t kBucketCount = 4U;
    static constexpr size_t kWindow = 32U;
    static constexpr double kMarginMs = 2.5;
    static constexpr double kCapMs = 10.5;
    static constexpr double kSingleStepCapMs = 10.5;
    static constexpr double kHardNearMissMs = 0.75;
    static constexpr double kSoftNearMissMs = 1.75;
    static constexpr double kNearMissMs = kHardNearMissMs;
    static constexpr uint32_t kCooldownPasses = 30U;

    static constexpr double kRenderMarginMs = 3.0;
    static constexpr double kRenderMinSafeSlackMs = 2.5;
    static constexpr double kMaxCrossBoundaryMs = 4.0;
    static constexpr double kTotalDelayCapMs = 16.0;
    static constexpr uint32_t kRenderCooldownPasses = 60U;
    static constexpr double kStage1RenderStepDownMs = 1.5;
    static constexpr double kStage1RenderRecoveryStepMs = 0.5;
    static constexpr uint32_t kStage1RenderRecoveryPasses = 45U;

    [[nodiscard]] static constexpr double CapMsForBucket(CadenceBucket bucket) noexcept {
        return bucket == CadenceBucket::SingleStep ? kSingleStepCapMs : kCapMs;
    }

    void SetCrossBoundaryEnabled(bool enabled) noexcept {
        mCrossBoundaryEnabled = enabled;
    }

    [[nodiscard]] bool CrossBoundaryEnabled() const noexcept {
        return mCrossBoundaryEnabled;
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
            // to <= slack so Stage 1 steps back smoothly without dropping to 0.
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
    // kRenderCooldownPasses while keeping Stage 1 intact. If actual late GPU
    // tails or deadline misses persist while Stage 2 is already off (e.g.
    // Stage 1 starving Core-1 async pre-prepare on heavy scenes), Stage 1
    // steps down smoothly by kStage1RenderStepDownMs until GPU frames finish
    // on time, then slowly recovers after clean headroom returns.
    void ObserveRenderHeadroom(CadenceBucket bucket,
                               const RenderHeadroomSample& sample) noexcept {
        BucketState& state = mBuckets[BucketIndex(bucket)];
        const bool invalid =
            !std::isfinite(sample.RenderIdleMs) ||
            !std::isfinite(sample.PacerWaitMs) ||
            !std::isfinite(sample.GpuWallSlackMs);
        const bool gpuOrDeadlineLate =
            invalid || !sample.GpuFinishedBeforeSwap || sample.DeadlineMissed;
        const bool tightSlack =
            !invalid && (sample.PacerWaitMs < kRenderMinSafeSlackMs ||
                         sample.GpuWallSlackMs < kRenderMinSafeSlackMs);
        if (gpuOrDeadlineLate || tightSlack) {
            const bool stage2AlreadyOff =
                state.RenderCooldown > 0U || !mCrossBoundaryEnabled;
            state.RenderCooldown = kRenderCooldownPasses;
            state.RenderCount = 0U;
            state.Stage1RenderCleanStreak = 0U;
            if (stage2AlreadyOff && gpuOrDeadlineLate) {
                state.Stage1RenderPenaltyMs = std::min(
                    CapMsForBucket(bucket),
                    state.Stage1RenderPenaltyMs + kStage1RenderStepDownMs);
            }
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
        const double idle = std::max(0.0, sample.RenderIdleMs);
        const double totalHeadroom =
            std::min(sample.PacerWaitMs, sample.GpuWallSlackMs) + idle;
        state.RenderHeadroom[state.RenderNext] = totalHeadroom;
        state.RenderNext = (state.RenderNext + 1U) % kWindow;
        state.RenderCount = std::min(state.RenderCount + 1U, kWindow);
    }

    // Stage 1 pre-boundary delay only.
    [[nodiscard]] double Stage1DelayMs(CadenceBucket bucket) const noexcept {
        const BucketState& state = mBuckets[BucketIndex(bucket)];
        if (state.Cooldown > 0U || state.Count < kWindow) return 0.0;
        double smallest = state.Slack[0];
        for (size_t index = 1U; index < kWindow; ++index) {
            smallest = std::min(smallest, state.Slack[index]);
        }
        const double raw = std::clamp(smallest - kMarginMs, 0.0, CapMsForBucket(bucket));
        return std::max(0.0, raw - state.Stage1RenderPenaltyMs);
    }

    // Stage 2 cross-boundary delay only (requires healthy warmed-up Stage 1 + render windows).
    [[nodiscard]] double CrossBoundaryDelayMs(CadenceBucket bucket) const noexcept {
        if (!mCrossBoundaryEnabled) return 0.0;
        const BucketState& state = mBuckets[BucketIndex(bucket)];
        if (state.Cooldown > 0U || state.Count < kWindow) return 0.0;
        if (state.Stage1RenderPenaltyMs > 0.0) return 0.0;
        if (state.RenderCooldown > 0U || state.RenderCount < kWindow) return 0.0;
        double smallest = state.RenderHeadroom[0];
        for (size_t index = 1U; index < kWindow; ++index) {
            smallest = std::min(smallest, state.RenderHeadroom[index]);
        }
        return std::clamp(smallest - kRenderMarginMs, 0.0, kMaxCrossBoundaryMs);
    }

    // Effective delay before the controller read of the next pass in the given bucket.
    [[nodiscard]] double DelayMs(CadenceBucket bucket) const noexcept {
        const double stage1 = Stage1DelayMs(bucket);
        const double stage2 = CrossBoundaryDelayMs(bucket);
        return std::clamp(stage1 + stage2, 0.0, kTotalDelayCapMs);
    }

    // Backwards-compatible query (defaults to CadenceBucket::Pair).
    [[nodiscard]] double NextDelayMs(CadenceBucket bucket = CadenceBucket::Pair) const noexcept {
        return DelayMs(bucket);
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
        double Stage1RenderPenaltyMs = 0.0;
        uint32_t Stage1RenderCleanStreak = 0U;
    };

    [[nodiscard]] static constexpr size_t BucketIndex(CadenceBucket bucket) noexcept {
        const size_t idx = static_cast<size_t>(bucket);
        return idx < kBucketCount ? idx : 0U;
    }

    std::array<BucketState, kBucketCount> mBuckets{};
    bool mCrossBoundaryEnabled = true;
};

} // namespace Sm3dlNativeGame
