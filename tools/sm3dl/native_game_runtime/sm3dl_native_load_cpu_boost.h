#pragma once

// CPU boost during loads (opt-in: config/cpu_boost_load on the Switch).
//
// The system offers applications a "fast load" mode (appletSetCpuBoostMode,
// ApmCpuBoostMode_FastLoad): the CPU runs at 1785 MHz instead of 1020 and the
// GPU at 76.8 MHz. Games switch it on for loading screens. Here a load is a
// run of refreshes in which the load boost (sm3dl_native_load_boost.h) found
// the game's loader threads ready: on the map and in a level no refresh has
// that, during a load every refresh has.
//
// This class only decides when: on after a short run of such refreshes, off
// at the first refresh without one, and off after 30 seconds whatever
// happens (a thread that never stops must not leave the GPU slowed down).

#include <cstddef>
#include <cstdint>

namespace Sm3dlNativeGame {

class NativeLoadCpuBoost {
  public:
    // ~50 ms (3 consecutive zero-draw loading refreshes) before lowering GPU clocks for FastLoad.
    static constexpr uint32_t kOnAfterRefreshes = 3U;
    // A single zero-draw refresh that already stalled >= 35 ms is a genuine
    // synchronous area/room load: engage FastLoad immediately for the next refresh.
    static constexpr double kSlowZeroDrawImmediateSeconds = 0.035;
    // 30 s: longer than any load; then off until a refresh without loading.
    static constexpr uint32_t kMaximumRefreshes = 1800U;
    // Zero-draw refreshes to wait after in-flight GPU draw work finishes
    // draining (~133 ms at 60 Hz) before FastLoad may drop GPU clocks to
    // 76.8 MHz, preventing first-scene uber-shader frames from stalling 10x.
    static constexpr uint32_t kGpuDrainGraceRefreshes = 8U;
    // Low-draw, high-guest-CPU loading spinner detector (e.g. black loading
    // screen with a small animated 2D spinner drawing <= 16 quads while CPU
    // decompression spends >= 22 ms/refresh): engages Horizon OS 1785 MHz
    // FastLoad after 2 consecutive qualifying refreshes and exits immediately
    // once drawCount > 24 or guest time drops below 14 ms.
    static constexpr uint32_t kSpinnerMaxEnterDraws = 16U;
    static constexpr uint32_t kSpinnerMaxHoldDraws = 24U;
    static constexpr double kSpinnerMinEnterGuestSeconds = 0.022;
    static constexpr double kSpinnerMinHoldGuestSeconds = 0.014;
    static constexpr uint32_t kSpinnerOnAfterRefreshes = 2U;
    static constexpr uint32_t kUnknownDrawCount = ~uint32_t{0};

    void SetEnabled(bool enabled) noexcept {
        mEnabled = enabled;
        if (!enabled) {
            mRun = 0U;
            mSpinnerRun = 0U;
            mSpinnerTotalRun = 0U;
            mSpinnerActive = false;
            mSpinnerLockedOut = false;
            mGpuDrainGrace = 0U;
            mWanted = false;
        }
    }
    [[nodiscard]] bool Enabled() const noexcept { return mEnabled; }
    [[nodiscard]] bool Wanted() const noexcept { return mWanted; }
    [[nodiscard]] bool IsSpinnerActive() const noexcept { return mSpinnerActive; }
    // Returns true when an incoming PICA draw batch must immediately drop an
    // active FastLoad lease before rendering. Outside an opaque blackout
    // loading curtain, any draw drops FastLoad immediately so Horizon OS never
    // leaves the GPU at 76.8 MHz during live rendering. Inside a blackout
    // spinner screen, <= kSpinnerMaxHoldDraws (24) 2D spinner quads may keep
    // FastLoad held while heavier (> 24 draw) scenes release immediately.
    [[nodiscard]] bool ShouldReleaseForTrackedDraws(
        size_t trackedDraws, bool opaqueBlackoutActive = true) const noexcept {
        if (trackedDraws == 0U) return false;
        if (opaqueBlackoutActive && mSpinnerActive && trackedDraws <= kSpinnerMaxHoldDraws) {
            return false;
        }
        return true;
    }

    // Once at the end of every refresh. loadingRefresh: the load boost ran
    // the loader threads in it. Returns whether fast load is wanted now.
    bool Observe(bool loadingRefresh) noexcept {
        if (!mEnabled || !loadingRefresh) {
            mRun = 0U;
            mSpinnerActive = false;
            mSpinnerTotalRun = 0U;
            mWanted = false;
            return false;
        }
        if (mRun <= kMaximumRefreshes) ++mRun;
        mWanted = mRun >= kOnAfterRefreshes && mRun <= kMaximumRefreshes;
        return mWanted;
    }

    // Hardware-safe refresh observation: Horizon OS throttles the GPU to
    // 76.8 MHz in FastLoad mode, so FastLoad is strictly forbidden whenever:
    //  - sys-clk is actively managing clocks (sysClkActive == true), OR
    //  - the screen is not covered by a genuine opaque blackout loading
    //    curtain (opaqueBlackoutActive == false).
    // Strictly inside an opaque blackout loading period without sys-clk,
    // engages FastLoad on:
    //  1) Sustained low-draw (1..16 quads), high-guest-CPU loading spinner
    //     screens (guest_ms >= 22 ms or foreground spin yield for >= 2
    //     consecutive refreshes; exits immediately on > 24 draws or < 14 ms), OR
    //  2) Pure zero-draw loading refreshes after kOnAfterRefreshes (or an
    //     immediate slow >= 35 ms zero-draw stall) once GPU draws have drained.
    bool ObserveRefresh(bool hadDraws, bool refreshBoosted,
                        bool lowPriorityReady,
                        double refreshElapsedSeconds,
                        double loadBoostBudgetSeconds,
                        bool gpuDrawsInFlight = false,
                        bool foregroundBlackoutYielded = false,
                        uint32_t drawCount = kUnknownDrawCount,
                        bool foregroundSpinYielded = false,
                        bool opaqueBlackoutActive = true,
                        bool sysClkActive = false) noexcept {
        if (!mEnabled || sysClkActive) {
            mRun = 0U;
            mSpinnerRun = 0U;
            mSpinnerTotalRun = 0U;
            mSpinnerActive = false;
            mSpinnerLockedOut = false;
            mGpuDrainGrace = 0U;
            mWanted = false;
            return false;
        }
        if (!opaqueBlackoutActive) {
            mSpinnerRun = 0U;
            mSpinnerTotalRun = 0U;
            mSpinnerActive = false;
            mSpinnerLockedOut = false;
            if (gpuDrawsInFlight || hadDraws) {
                mGpuDrainGrace = kGpuDrainGraceRefreshes;
            }
            return Observe(false);
        }
        const uint32_t effectiveDraws =
            (drawCount != kUnknownDrawCount)
                ? drawCount
                : (hadDraws ? (kSpinnerMaxHoldDraws + 1U) : 0U);
        const bool spinnerHoldEligible =
            effectiveDraws <= kSpinnerMaxHoldDraws &&
            (refreshElapsedSeconds >= kSpinnerMinHoldGuestSeconds || foregroundSpinYielded);
        if (!spinnerHoldEligible) {
            mSpinnerLockedOut = false;
        }
        if (mSpinnerActive) {
            if (spinnerHoldEligible && mSpinnerTotalRun < kMaximumRefreshes) {
                ++mSpinnerTotalRun;
                mRun = 0U;
                mGpuDrainGrace = 0U;
                mWanted = true;
                return true;
            }
            if (spinnerHoldEligible && mSpinnerTotalRun >= kMaximumRefreshes) {
                mSpinnerLockedOut = true;
            }
            mSpinnerActive = false;
            mSpinnerRun = 0U;
            mSpinnerTotalRun = 0U;
            mWanted = false;
        } else if (!mSpinnerLockedOut &&
                   effectiveDraws >= 1U &&
                   effectiveDraws <= kSpinnerMaxEnterDraws &&
                   (refreshElapsedSeconds >= kSpinnerMinEnterGuestSeconds || foregroundSpinYielded)) {
            ++mSpinnerRun;
            if (mSpinnerRun >= kSpinnerOnAfterRefreshes) {
                mSpinnerActive = true;
                mSpinnerTotalRun = mSpinnerRun;
                mRun = 0U;
                mGpuDrainGrace = 0U;
                mWanted = true;
                return true;
            }
        } else {
            mSpinnerRun = 0U;
        }
        if (gpuDrawsInFlight) {
            mGpuDrainGrace = kGpuDrainGraceRefreshes;
            return Observe(false);
        }
        if (hadDraws) {
            return Observe(false);
        }
        if (mGpuDrainGrace > 0U) {
            --mGpuDrainGrace;
            return Observe(false);
        }
        const bool slowZeroDrawStall =
            loadBoostBudgetSeconds > 0.0 &&
            refreshElapsedSeconds >= kSlowZeroDrawImmediateSeconds;
        if (slowZeroDrawStall && mRun + 1U < kOnAfterRefreshes) {
            mRun = kOnAfterRefreshes - 1U;
        }
        const bool zeroDrawLoading =
            refreshBoosted || lowPriorityReady || slowZeroDrawStall ||
            foregroundBlackoutYielded ||
            (loadBoostBudgetSeconds > 0.0 &&
             refreshElapsedSeconds >= loadBoostBudgetSeconds);
        return Observe(zeroDrawLoading);
    }

  private:
    bool mEnabled = false;
    bool mWanted = false;
    uint32_t mRun = 0U;
    uint32_t mSpinnerRun = 0U;
    uint32_t mSpinnerTotalRun = 0U;
    bool mSpinnerActive = false;
    bool mSpinnerLockedOut = false;
    uint32_t mGpuDrainGrace = 0U;
};

} // namespace Sm3dlNativeGame
