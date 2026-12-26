#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace Sm3dlNativeGame {

// Balances config/fps60_pair (presenting both the step picture and its paired
// in-between picture from one 2-refresh pass) and shields 60 FPS realtime
// cadence from three distinct hardware jitter sources:
//
// 1. Sub-millisecond vsync / 59.94 Hz drift across the 0.0 / 1.0 phase cliff:
//    Holding phase centered at 0.5 within the normal 1-refresh deadband
//    ([0.75, 1.85) refreshes, re-centering when elapsed is within 0.85..1.20
//    refreshes) prevents 59.94 Hz TVs and +/-2 ms swapchain jitter from ever
//    causing due=0 (duplicate freeze) or spurious due=2 cadence glitches.
// 2. Odd-parity due=2 step splits:
//    In 30 Hz gameplay (2 refreshes per step), running due=2 when the very
//    next refresh already completes step S finishes S on refresh 0 and starts
//    S+1 on refresh 1, skipping S's in-between picture (+1.0 jump). Tracking
//    step parity defers catch-up by 1 frame so due=2 always executes on even
//    parity (whole step S+1).
// 3. The stateless (2, 1, 2, 1) 40 Hz limit cycle:
//    Once pair mode is entered on an even-parity whole step, each subsequent
//    host frame runs 2 refreshes (balanced (2, 2, 2, 2), full 33.33 ms budget,
//    0 freezes, 0 skips) until consecutive fast steps (<= FastStepMs) trigger
//    a clean, refresh-conserving return to (1, 1, 1, 1) at mid-bucket phase 0.5.
class NativePairCadenceController {
public:
    static constexpr double kDefaultFastStepMs = 16.5;
    static constexpr uint32_t kDefaultFastStreakToExit = 15U;
    static constexpr double kDefaultSlowStepMs = 20.5;
    static constexpr double kDefaultSlowSingleRefreshMs = 16.0;
    static constexpr uint32_t kDefaultSlowStreakToEnter = 3U;
    static constexpr double kMidBucketPhase = 0.5;
    static constexpr double kCatchUpThreshold = 1.85;
    static constexpr double kMinSteadyElapsed = 0.85;
    static constexpr double kMaxSteadyElapsed = 1.20;
    // Wall-clock gap >= 6 refreshes (100 ms: Sleep/Wake, HOME return,
    // dock/undock transition) resyncs cleanly with 1 refresh at mid-bucket
    // instead of falsely tripping 2-refresh pair mode or holding stale mode.
    static constexpr double kDiscontinuityRefreshes = 6.0;

    struct Config {
        double FastStepMs = kDefaultFastStepMs;
        uint32_t FastStreakToExit = kDefaultFastStreakToExit;
        double SlowStepMs = kDefaultSlowStepMs;
        double SlowSingleRefreshMs = kDefaultSlowSingleRefreshMs;
        uint32_t SlowStreakToEnter = kDefaultSlowStreakToEnter;
    };

    NativePairCadenceController() noexcept = default;
    explicit NativePairCadenceController(Config config) noexcept : mConfig(config) {}

    struct RefreshPlan {
        bool Active = false;
        uint32_t Due = 1U;
        double NextPhase = kMidBucketPhase;
    };

    // Pure peek called before advancing NativePresentationScheduler on each
    // host frame. Does not mutate state so early-return frames (menu pause,
    // inactive surface, preparation screen) can simply call Reset().
    [[nodiscard]] RefreshPlan PlanRefresh(bool eligible,
                                          double elapsedRefreshes,
                                          double currentPhase) const noexcept {
        if (!eligible) {
            return {};
        }
        const double clampedElapsed = std::max(0.0, elapsedRefreshes);
        if (clampedElapsed >= kDiscontinuityRefreshes) {
            return {true, 1U, kMidBucketPhase};
        }
        if (mExitPending) {
            // Return the 1 refresh borrowed on entry and land mid-bucket (0.5)
            // so normal 60 Hz / 59.94 Hz jitter cannot trigger due=0 next frame.
            return {true, 1U, kMidBucketPhase};
        }
        if (mInPairMode) {
            return {true, 2U, kMidBucketPhase};
        }
        const double clampedPhase = std::max(0.0, currentPhase);
        const double total = clampedPhase + clampedElapsed;
        if (total < 0.25) {
            return {true, 0U, total};
        }
        if (total < kCatchUpThreshold) {
            const double nextPhase =
                (clampedElapsed >= kMinSteadyElapsed && clampedElapsed <= kMaxSteadyElapsed)
                    ? kMidBucketPhase
                    : std::clamp(total - 1.0, 0.25, 0.85);
            return {true, 1U, nextPhase};
        }
        // Genuine catch-up needed (total >= 1.85 refreshes). If the next single
        // refresh already completes the in-progress 30 Hz step (odd parity),
        // run 1 refresh first so the 2-refresh batch lands on even parity next
        // frame without skipping an in-between picture.
        if (mNextRefreshCompletesStep) {
            return {true, 1U, std::clamp(total - 1.0, 0.85, 1.50)};
        }
        return {true, 2U, std::clamp(total - 2.0, 0.0, 0.85)};
    }

    // Called once the host frame commits to running guest refreshes.
    void ConsumePlannedOverride() noexcept {
        if (mExitPending) {
            mExitPending = false;
            mInPairMode = false;
            mFastStreak = 0U;
            mConsecutivePairSlipSteps = 0U;
        }
    }

    // Called after the guest refresh loop finishes for this host frame.
    // Updates 30 Hz step parity and returns true if the render thread should
    // present the paired in-between picture after the step picture.
    [[nodiscard]] bool DecidePairPass(bool eligible,
                                      uint32_t guestRefreshesRun,
                                      bool hostFrameCompletedStep,
                                      uint32_t stepsCompletedThisPass,
                                      bool lastRefreshCompletedStep,
                                      double passStepWorkMs) noexcept {
        if (!eligible) {
            Reset();
            return false;
        }
        const bool hadPendingNonStep = mPendingSingleStepHasNonStep;
        const double pendingNonStepMs = mPendingSingleStepWorkMs;
        if (guestRefreshesRun > 0U) {
            if (lastRefreshCompletedStep) {
                mConsecutiveNonStepRefreshes = 0U;
                mNextRefreshCompletesStep = false;
                mPendingSingleStepHasNonStep = false;
                mPendingSingleStepWorkMs = 0.0;
            } else {
                mConsecutiveNonStepRefreshes =
                    (stepsCompletedThisPass > 0U)
                        ? 1U
                        : (mConsecutiveNonStepRefreshes + guestRefreshesRun);
                // In 30 Hz gameplay, exactly one non-step refresh precedes the
                // step-completing refresh. Two or more consecutive non-step
                // refreshes indicate a loading/blanking stretch, so never hold
                // parity deferral or accumulate slow-step timing there.
                mNextRefreshCompletesStep = (mConsecutiveNonStepRefreshes == 1U);
                if (guestRefreshesRun == 1U && mConsecutiveNonStepRefreshes == 1U) {
                    mPendingSingleStepHasNonStep = true;
                    mPendingSingleStepWorkMs = std::max(0.0, passStepWorkMs);
                } else {
                    mPendingSingleStepHasNonStep = false;
                    mPendingSingleStepWorkMs = 0.0;
                    mSlowStreak = 0U;
                }
            }
        }
        // A 30 Hz guest whose internal timer ticks slightly faster than 2 host
        // VBlanks (e.g. 33.0 ms vs 33.33 ms) slips parity by 1 VBlank roughly
        // once every 50 steps: refresh 0 completes step N instead of refresh 1.
        // The refresh loop stops after refresh 0 (never starting step N+1's
        // non-step half), and we accept that single isolated 1-refresh step as
        // a clean whole step so pair mode stays locked with zero cadence
        // collapse. Two consecutive 1-refresh steps indicate a genuine 60 Hz
        // screen and exit pair mode cleanly.
        const bool pairSlipWholeStep =
            mInPairMode && !mExitPending && mConsecutivePairSlipSteps == 0U &&
            guestRefreshesRun == 1U && hostFrameCompletedStep &&
            stepsCompletedThisPass == 1U && lastRefreshCompletedStep;
        const bool evenWholeStep =
            (guestRefreshesRun == 2U && hostFrameCompletedStep &&
             stepsCompletedThisPass == 1U && lastRefreshCompletedStep) ||
            pairSlipWholeStep;
        if (!evenWholeStep) {
            const bool wasInPairMode = mInPairMode;
            const bool wasExitPending = mExitPending;
            mInPairMode = false;
            mExitPending = false;
            mFastStreak = 0U;
            mConsecutivePairSlipSteps = 0U;
            // Proactive slow-step entry: in 30 Hz single mode, the two refreshes
            // of a step run in separate 16.67 ms host frames, so only enter pair
            // mode when the step-completing refresh itself threatens 16.67 ms
            // (stepRefreshMs >= SlowSingleRefreshMs) or the combined 2-refresh
            // work is genuinely heavy (wholeStepMs >= SlowStepMs) for
            // SlowStreakToEnter consecutive steps. Returning true on this
            // step-completing refresh presents both pictures of the step (Step
            // + In-Between, zero skip/dup) and moves the next pass cleanly onto
            // even-parity due=2 pair mode (33.33 ms budget).
            if (!wasInPairMode && !wasExitPending &&
                guestRefreshesRun == 1U && hostFrameCompletedStep &&
                stepsCompletedThisPass == 1U && lastRefreshCompletedStep) {
                if (hadPendingNonStep) {
                    const double stepRefreshMs = std::max(0.0, passStepWorkMs);
                    const double wholeStepMs = pendingNonStepMs + stepRefreshMs;
                    if (wholeStepMs >= mConfig.SlowStepMs ||
                        stepRefreshMs >= mConfig.SlowSingleRefreshMs) {
                        ++mSlowStreak;
                        if (mSlowStreak >= mConfig.SlowStreakToEnter) {
                            mInPairMode = true;
                            mSlowStreak = 0U;
                            return true;
                        }
                    } else {
                        mSlowStreak = 0U;
                    }
                } else {
                    // Consecutive single-refresh steps (60 Hz native screens)
                    // must never enter 30 Hz pair mode.
                    mSlowStreak = 0U;
                }
            } else if (guestRefreshesRun != 1U || lastRefreshCompletedStep) {
                mSlowStreak = 0U;
            }
            return false;
        }
        mSlowStreak = 0U;
        if (pairSlipWholeStep) {
            ++mConsecutivePairSlipSteps;
        } else {
            mConsecutivePairSlipSteps = 0U;
        }
        if (mInPairMode) {
            if (!pairSlipWholeStep) {
                if (passStepWorkMs <= mConfig.FastStepMs) {
                    ++mFastStreak;
                } else {
                    mFastStreak = 0U;
                }
                if (mFastStreak >= mConfig.FastStreakToExit) {
                    mExitPending = true;
                    mFastStreak = 0U;
                    return false;
                }
            }
            return true;
        }
        mInPairMode = true;
        mExitPending = false;
        mFastStreak = 0U;
        return true;
    }

    void Reset() noexcept {
        mInPairMode = false;
        mExitPending = false;
        mFastStreak = 0U;
        mSlowStreak = 0U;
        mConsecutivePairSlipSteps = 0U;
        mNextRefreshCompletesStep = false;
        mConsecutiveNonStepRefreshes = 0U;
        mPendingSingleStepHasNonStep = false;
        mPendingSingleStepWorkMs = 0.0;
    }

    [[nodiscard]] bool InPairMode() const noexcept { return mInPairMode; }
    [[nodiscard]] bool ExitPending() const noexcept { return mExitPending; }
    [[nodiscard]] uint32_t FastStreak() const noexcept { return mFastStreak; }
    [[nodiscard]] uint32_t SlowStreak() const noexcept { return mSlowStreak; }
    [[nodiscard]] bool NextRefreshCompletesStep() const noexcept {
        return mNextRefreshCompletesStep;
    }

private:
    Config mConfig{};
    bool mInPairMode = false;
    bool mExitPending = false;
    uint32_t mFastStreak = 0U;
    uint32_t mSlowStreak = 0U;
    uint32_t mConsecutivePairSlipSteps = 0U;
    bool mNextRefreshCompletesStep = false;
    uint32_t mConsecutiveNonStepRefreshes = 0U;
    bool mPendingSingleStepHasNonStep = false;
    double mPendingSingleStepWorkMs = 0.0;
};

struct SteadyPacedRefreshPlan {
    bool Active = false;
    uint32_t Due = 1U;
    uint32_t Dropped = 0U;
    double NextPhase = NativePairCadenceController::kMidBucketPhase;
};

// Universal mid-bucket phase deadband for paced 60 Hz and 30 Hz presentation
// modes that do not run NativePairCadenceController (native 60 Hz titles,
// 30 FPS mode, early_frame_slot, and desktop 60/30 Hz).
// Holding guest-refresh phase centered at 0.5 within the normal refresh
// deadband eliminates 0-then-2 (repeat + superseded frame) oscillation from
// microsecond VSync slew jitter, 59.94 Hz TVs, and post-hitch recovery.
[[nodiscard]] inline SteadyPacedRefreshPlan
PlanSteadyPacedRefreshes(uint32_t targetRateHz, double elapsedRefreshes,
                         double currentPhase,
                         bool allowDoubleCatchUp = true) noexcept {
    const double clampedElapsed = std::max(0.0, elapsedRefreshes);
    const double clampedPhase = std::max(0.0, currentPhase);
    constexpr double kMid = NativePairCadenceController::kMidBucketPhase;
    constexpr double kDiscontinuity =
        NativePairCadenceController::kDiscontinuityRefreshes;
    if (targetRateHz == 60U) {
        if (clampedElapsed >= kDiscontinuity) {
            return {true, 1U, 0U, kMid};
        }
        const double total = clampedPhase + clampedElapsed;
        if (total < 0.25) {
            return {true, 0U, 0U, total};
        }
        if (total < NativePairCadenceController::kCatchUpThreshold) {
            const double nextPhase =
                (clampedElapsed >= NativePairCadenceController::kMinSteadyElapsed &&
                 clampedElapsed <= NativePairCadenceController::kMaxSteadyElapsed)
                    ? kMid
                    : std::clamp(total - 1.0, 0.25, 0.85);
            return {true, 1U, 0U, nextPhase};
        }
        const uint32_t owed =
            static_cast<uint32_t>(std::floor(total + 1.0e-9));
        if (!allowDoubleCatchUp) {
            // Native 60 Hz titles run 1 full guest+GX frame per refresh. Running
            // 2 refreshes inside one 16.67 ms host frame after a stage-load hitch
            // takes 20-30 ms, misses the next VBlank, and triggers a multi-frame
            // catch-up death spiral. Drop excess catch-up debt cleanly and return
            // immediately to a single 60 Hz refresh centered at mid-bucket.
            const uint32_t dropped = owed > 1U ? (owed - 1U) : 0U;
            return {true, 1U, dropped, kMid};
        }
        const uint32_t consumed = std::max<uint32_t>(owed, 2U);
        const uint32_t dropped = consumed > 2U ? (consumed - 2U) : 0U;
        const double nextPhase =
            std::clamp(total - static_cast<double>(consumed), 0.0, 0.85);
        return {true, 2U, dropped, nextPhase};
    }
    if (targetRateHz == 30U) {
        if (clampedElapsed >= kDiscontinuity) {
            return {true, 2U, 0U, kMid};
        }
        const double total = clampedPhase + clampedElapsed;
        if (total < 0.75) {
            return {true, 0U, 0U, total};
        }
        if (total < 1.35) {
            return {true, 1U, 0U, std::clamp(total - 1.0, 0.0, 0.85)};
        }
        const uint32_t owed =
            static_cast<uint32_t>(std::floor(total + 1.0e-9));
        const uint32_t consumed = std::max<uint32_t>(owed, 2U);
        const uint32_t dropped = consumed > 2U ? (consumed - 2U) : 0U;
        const double nextPhase =
            (clampedElapsed >= 1.60 && clampedElapsed <= 2.40)
                ? kMid
                : std::clamp(total - static_cast<double>(consumed), 0.0, 0.85);
        return {true, 2U, dropped, nextPhase};
    }
    return {};
}

} // namespace Sm3dlNativeGame
