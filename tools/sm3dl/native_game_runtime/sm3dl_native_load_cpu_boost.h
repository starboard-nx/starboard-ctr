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
    // 0.4 s of consecutive zero-draw loading before lowering GPU clocks for FastLoad.
    static constexpr uint32_t kOnAfterRefreshes = 24U;
    // 30 s: longer than any load; then off until a refresh without loading.
    static constexpr uint32_t kMaximumRefreshes = 1800U;

    void SetEnabled(bool enabled) noexcept {
        mEnabled = enabled;
        if (!enabled) {
            mRun = 0U;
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

  private:
    bool mEnabled = false;
    bool mWanted = false;
    uint32_t mRun = 0U;
};

} // namespace Sm3dlNativeGame
