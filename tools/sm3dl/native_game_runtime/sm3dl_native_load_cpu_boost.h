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

    void SetEnabled(bool enabled) noexcept {
        mEnabled = enabled;
        if (!enabled) {
            mRun = 0U;
            mGpuDrainGrace = 0U;
            mWanted = false;
        }
    }
    [[nodiscard]] bool Enabled() const noexcept { return mEnabled; }
    [[nodiscard]] bool Wanted() const noexcept { return mWanted; }

    // Once at the end of every refresh. loadingRefresh: the load boost ran
    // the loader threads in it. Returns whether fast load is wanted now.
    bool Observe(bool loadingRefresh) noexcept {
        if (!mEnabled || !loadingRefresh) {
            mRun = 0U;
            mWanted = false;
            return false;
        }
        if (mRun <= kMaximumRefreshes) ++mRun;
        mWanted = mRun >= kOnAfterRefreshes && mRun <= kMaximumRefreshes;
        return mWanted;
    }

    // Hardware-safe refresh observation: Horizon OS throttles the GPU to
    // 76.8 MHz in FastLoad mode, so any refresh with active native draws
    // (hadDraws == true) must immediately cancel/forbid FastLoad. On pure
    // zero-draw refreshes, engage FastLoad after kOnAfterRefreshes consecutive
    // refreshes when either load boost ran slices, a low-priority loader
    // remained ready (even on a catch-up or over-budget pass), a foreground
    // blackout decompression hit the guest wall-clock yield cap, or the
    // zero-draw refresh itself stalled >= loadBoostBudgetSeconds.
    bool ObserveRefresh(bool hadDraws, bool refreshBoosted,
                        bool lowPriorityReady,
                        double refreshElapsedSeconds,
                        double loadBoostBudgetSeconds,
                        bool gpuDrawsInFlight = false,
                        bool foregroundBlackoutYielded = false) noexcept {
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
        if (mEnabled && slowZeroDrawStall && mRun + 1U < kOnAfterRefreshes) {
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
    uint32_t mGpuDrainGrace = 0U;
};

} // namespace Sm3dlNativeGame
