#include "sm3dl_native_load_cpu_boost.h"

#include <cstdio>
#include <cstdlib>

namespace {

void Require(bool condition, const char* message) {
    if (!condition) {
        std::fprintf(stderr, "sm3dl_native_load_cpu_boost_tests: %s\n", message);
        std::exit(1);
    }
}

} // namespace

int main() {
    using Sm3dlNativeGame::NativeLoadCpuBoost;
    NativeLoadCpuBoost boost;
    for (int refresh = 0; refresh < 100; ++refresh) {
        Require(!boost.Observe(true), "off: fast load was asked for");
    }
    boost.SetEnabled(true);
    // A few loading refreshes in a row (a short hitch) do not switch it on.
    for (uint32_t refresh = 0; refresh + 1U < NativeLoadCpuBoost::kOnAfterRefreshes; ++refresh) {
        Require(!boost.Observe(true), "fast load asked for before the run was long enough");
    }
    Require(boost.Observe(true), "fast load not asked for after a run of loading refreshes");
    Require(boost.Observe(true) && boost.Wanted(), "fast load dropped during the load");
    // The first refresh without loading ends it at once.
    Require(!boost.Observe(false) && !boost.Wanted(), "fast load kept after the load");
    for (uint32_t refresh = 0; refresh + 1U < NativeLoadCpuBoost::kOnAfterRefreshes; ++refresh) {
        Require(!boost.Observe(true), "the run was not started again after the load");
    }
    Require(boost.Observe(true), "second load: fast load not asked for");
    // A run that never ends: off after the limit, and it stays off.
    for (uint32_t refresh = 0; refresh < 2U * NativeLoadCpuBoost::kMaximumRefreshes; ++refresh) {
        boost.Observe(true);
    }
    Require(!boost.Wanted() && !boost.Observe(true), "fast load kept past the limit");
    Require(!boost.Observe(false), "wanted without loading");
    for (uint32_t refresh = 0; refresh < NativeLoadCpuBoost::kOnAfterRefreshes; ++refresh) {
        boost.Observe(true);
    }
    Require(boost.Wanted(), "a new load after the limit does not get fast load");
    boost.SetEnabled(false);
    Require(!boost.Wanted() && !boost.Observe(true), "turned off: still wanted");

    // Verify lowered 8-refresh engagement threshold (~133 ms at 60 Hz).
    Require(NativeLoadCpuBoost::kOnAfterRefreshes == 8U,
            "kOnAfterRefreshes must be 8 refreshes (~133 ms)");

    // Hardware safety gate: ObserveRefresh must NEVER activate FastLoad when
    // hadDraws == true, even under sustained loader activity or CPU stalls.
    boost.SetEnabled(true);
    for (int refresh = 0; refresh < 100; ++refresh) {
        Require(!boost.ObserveRefresh(/*hadDraws=*/true, /*refreshBoosted=*/true,
                                      /*lowPriorityReady=*/true,
                                      /*refreshElapsedSeconds=*/0.050,
                                      /*loadBoostBudgetSeconds=*/0.011),
                "FastLoad must never activate during refreshes with active draws");
    }

    // 11 ms catch-22 fix: pure zero-draw loading refreshes that stalled >= 11 ms
    // before load boost ran (refreshBoosted == false, lowPriorityReady == false)
    // still engage FastLoad after kOnAfterRefreshes consecutive refreshes.
    for (uint32_t i = 0; i + 1U < NativeLoadCpuBoost::kOnAfterRefreshes; ++i) {
        Require(!boost.ObserveRefresh(false, false, false, 0.012, 0.011),
                "zero-draw stall activated too early");
    }
    Require(boost.ObserveRefresh(false, false, false, 0.012, 0.011),
            "zero-draw >= 11 ms loading stall failed to engage FastLoad");
    // The very first draw refresh immediately drops FastLoad.
    Require(!boost.ObserveRefresh(true, true, true, 0.020, 0.011) && !boost.Wanted(),
            "first draw refresh did not immediately drop FastLoad");

    // Zero-draw refresh with low-priority thread still ready (e.g. catch-up pass
    // where loadBoost.Allows returned false so refreshBoosted == false) engages FastLoad.
    for (uint32_t i = 0; i + 1U < NativeLoadCpuBoost::kOnAfterRefreshes; ++i) {
        Require(!boost.ObserveRefresh(false, false, true, 0.005, 0.011),
                "zero-draw low-priority ready activated too early");
    }
    Require(boost.ObserveRefresh(false, false, true, 0.005, 0.011),
            "zero-draw low-priority ready failed to engage FastLoad");
    Require(!boost.ObserveRefresh(false, false, false, 0.002, 0.011) && !boost.Wanted(),
            "fast idle zero-draw refresh did not drop FastLoad");

    // Fast idle zero-draw refreshes (< 11 ms, no loader ready) never engage FastLoad.
    for (int refresh = 0; refresh < 50; ++refresh) {
        Require(!boost.ObserveRefresh(false, false, false, 0.002, 0.011),
                "fast idle zero-draw refreshes falsely engaged FastLoad");
    }

    std::puts("sm3dl_native_load_cpu_boost_tests: ok");
    return 0;
}
