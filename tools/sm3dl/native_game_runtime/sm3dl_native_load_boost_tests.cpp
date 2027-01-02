#include "sm3dl_native_load_boost.h"
#include "sm3dl_native_load_cpu_boost.h"
#include "sm3dl_switch_cpu_boost.h"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>

namespace {

using Sm3dlNativeGame::NativeLoadBoost;
using Sm3dlNativeGame::ParseLoadBoostMilliseconds;

void Require(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "sm3dl_native_load_boost_tests: " << message << '\n';
        std::exit(1);
    }
}

} // namespace

int main() {
    // Off until a budget is set; a budget is clamped.
    NativeLoadBoost boost;
    Require(!boost.Enabled() && !boost.Allows(true, 0.0), "the boost is on without a budget");
    boost.SetBudgetMilliseconds(-3.0);
    Require(!boost.Enabled(), "a negative budget turned the boost on");
    boost.SetBudgetMilliseconds(100.0);
    Require(boost.BudgetSeconds() == NativeLoadBoost::kMaximumBudgetMilliseconds / 1000.0, "the budget is not clamped");
    boost.SetBudgetMilliseconds(11.0);

    // Only with a low-priority thread ready, and only inside the budget.
    Require(boost.Allows(true, 0.002), "a refresh with spare time and a ready loader is not boosted");
    Require(!boost.Allows(false, 0.002), "a refresh without a ready low-priority thread is boosted");
    Require(!boost.Allows(true, 0.011) && !boost.Allows(true, 0.030), "a refresh past its budget is boosted");

    // A load: boosted refreshes in a row, far fewer than the limit.
    for (int refresh = 0; refresh < 400; ++refresh) boost.FinishRefresh(true, true);
    Require(!boost.Suspended() && boost.Allows(true, 0.0) && boost.TotalBoostedRefreshes() == 400U,
            "a load of 400 refreshes suspended the boost");
    boost.FinishRefresh(false, false);

    // A thread that never waits: the boost stops after the limit, stays off
    // while that thread is ready, and comes back once no such thread is.
    for (uint32_t refresh = 0; refresh + 1U < NativeLoadBoost::kMaximumBoostedRefreshes; ++refresh) {
        boost.FinishRefresh(true, true);
    }
    Require(!boost.Suspended(), "the boost stopped before the limit");
    boost.FinishRefresh(true, true);
    Require(boost.Suspended() && !boost.Allows(true, 0.0), "a thread that never waits is boosted for ever");
    boost.FinishRefresh(false, true);
    Require(boost.Suspended(), "the boost came back while the thread was still ready");
    boost.FinishRefresh(false, false);
    Require(!boost.Suspended() && boost.Allows(true, 0.0), "the boost did not come back");
    // A refresh over budget with the loader ready (not boosted) does not
    // count towards the limit and does not reset it.
    for (uint32_t refresh = 0; refresh < 10U; ++refresh) boost.FinishRefresh(true, true);
    for (uint32_t refresh = 0; refresh < NativeLoadBoost::kMaximumBoostedRefreshes; ++refresh) {
        boost.FinishRefresh(false, true);
    }
    Require(!boost.Suspended(), "refreshes that were not boosted counted towards the limit");

    // Catch-up passes never steal time for background threads.
    Require(!boost.Allows(true, 0.0, /*catchingUp=*/true, /*hadDraws=*/false),
            "a catch-up pass was boosted");
    Require(!boost.Allows(true, 0.0, /*catchingUp=*/true, /*hadDraws=*/true),
            "a catch-up pass with draws was boosted");

    // Draw-refresh budget defaults to BudgetSeconds() until explicitly set.
    Require(!boost.HasDrawBudget() && boost.DrawBudgetSeconds() == boost.BudgetSeconds(),
            "draw budget did not default to the overall budget");
    Require(boost.Allows(true, 0.010, false, true),
            "draw refresh inside default budget was blocked");

    // Explicit draw budget caps only refreshes with native draws, and never
    // exceeds the overall budget.
    boost.SetDrawBudgetMilliseconds(3.0);
    Require(boost.HasDrawBudget() && boost.DrawBudgetSeconds() == 0.003,
            "draw budget was not stored");
    Require(boost.Allows(true, 0.002, false, true),
            "draw refresh inside draw budget was blocked");
    Require(!boost.Allows(true, 0.003, false, true),
            "draw refresh at draw budget was boosted");
    Require(boost.Allows(true, 0.010, false, false),
            "non-draw refresh was capped by draw budget");
    boost.SetDrawBudgetMilliseconds(0.0);
    Require(!boost.Allows(true, 0.0, false, true),
            "zero draw budget still boosted a draw refresh");
    Require(boost.Allows(true, 0.005, false, false),
            "zero draw budget disabled non-draw refreshes");
    boost.SetDrawBudgetMilliseconds(14.0);
    Require(boost.DrawBudgetSeconds() == boost.BudgetSeconds(),
            "draw budget exceeded overall budget");
    boost.SetBudgetMilliseconds(0.0);
    Require(boost.DrawBudgetSeconds() == 0.0 && !boost.Allows(true, 0.0, false, true),
            "draw budget stayed active when load boost was off");
    boost.SetBudgetMilliseconds(11.0);
    boost.ClearDrawBudget();
    Require(!boost.HasDrawBudget() && boost.DrawBudgetSeconds() == boost.BudgetSeconds(),
            "ClearDrawBudget did not restore default");

    // Native60Hz draw budget & block-slice budget + zero-draw background quantum.
    {
        Require(NativeLoadBoost::kDefaultNative60HzDrawBudgetMilliseconds == 2.0,
                "60 Hz native draw budget default mismatch");
        Require(NativeLoadBoost::kDefaultNative60HzPostPresentBudgetMilliseconds == 10.5,
                "60 Hz native post-present budget default mismatch");
        Require(NativeLoadBoost::kNative60HzActiveDrawBlockBudget == 2048U,
                "60 Hz native active draw block budget mismatch");
        Require(NativeLoadBoost::kDefaultBackgroundBlockQuantum == 10'000U &&
                    NativeLoadBoost::kZeroDrawLoadBackgroundBlockQuantum == 12'000U,
                "background block quantum constants mismatch");

        NativeLoadBoost native60Boost;
        native60Boost.SetBudgetMilliseconds(NativeLoadBoost::kDefaultBudgetMilliseconds);
        native60Boost.SetDrawBudgetMilliseconds(
            NativeLoadBoost::kDefaultNative60HzDrawBudgetMilliseconds);
        Require(!native60Boost.HasPostPresentBudget() &&
                    !native60Boost.AllowsPostPresent(true, 0.006, false),
                "post-present boost active before budget is set");
        native60Boost.SetPostPresentBudgetMilliseconds(
            NativeLoadBoost::kDefaultNative60HzPostPresentBudgetMilliseconds);
        Require(native60Boost.HasPostPresentBudget() &&
                    native60Boost.PostPresentBudgetSeconds() == 0.0105,
                "post-present budget not stored");
        Require(native60Boost.Allows(true, 0.0018, false, /*hadDraws=*/true),
                "60 Hz draw refresh inside 2.0 ms budget was blocked");
        Require(!native60Boost.Allows(true, 0.0021, false, /*hadDraws=*/true),
                "60 Hz draw refresh past 2.0 ms budget was boosted");
        Require(native60Boost.AllowsPostPresent(true, 0.007, false),
                "60 Hz post-present boost inside 10.5 ms budget was blocked");
        Require(!native60Boost.AllowsPostPresent(true, 0.0106, false),
                "60 Hz post-present boost past 10.5 ms budget was allowed");
        Require(!native60Boost.AllowsPostPresent(true, 0.005, /*catchingUp=*/true),
                "60 Hz post-present boost allowed during catch-up");
        Require(!native60Boost.AllowsPostPresent(false, 0.005, false),
                "60 Hz post-present boost allowed without background thread ready");
        native60Boost.RecordPostPresentBoost(true);
        Require(native60Boost.TotalBoostedRefreshes() == 1U,
                "RecordPostPresentBoost did not increment total count");
        native60Boost.RecordPostPresentBoost(false);
        Require(!native60Boost.Suspended(),
                "RecordPostPresentBoost(false) did not keep boost unsuspended");
        native60Boost.ClearPostPresentBudget();
        Require(!native60Boost.HasPostPresentBudget() &&
                    !native60Boost.AllowsPostPresent(true, 0.005, false),
                "ClearPostPresentBudget did not disable post-present boost");
        Require(native60Boost.Allows(true, 0.010, false, /*hadDraws=*/false),
                "60 Hz zero-draw loading screen was capped by draw budget");

        // Slice block budget: capped at 2048 during active draws on 60 Hz
        // native titles, 4096 on 30 Hz interpolated titles, and bounded to
        // 12,000 on zero-draw and 30 Hz pair-mode light loading screens.
        Require(NativeLoadBoost::kNative60HzForegroundResumeBackgroundQuantum == 256U,
                "60 Hz foreground resume background quantum mismatch");
        Require(NativeLoadBoost::kDefaultActiveDrawBudgetMilliseconds == 4.5,
                "30 Hz active draw budget default mismatch");
        {
            NativeLoadBoost worldMapBoost;
            worldMapBoost.SetBudgetMilliseconds(
                NativeLoadBoost::kDefaultBudgetMilliseconds);
            worldMapBoost.SetDrawBudgetMilliseconds(
                NativeLoadBoost::kDefaultActiveDrawBudgetMilliseconds);
            Require(worldMapBoost.Allows(true, 0.0040, /*catchingUp=*/false, /*hadDraws=*/true),
                    "30 Hz active-draw / World Map boost inside 4.5 ms cap was blocked");
            Require(!worldMapBoost.Allows(true, 0.0046, /*catchingUp=*/false, /*hadDraws=*/true),
                    "30 Hz active-draw / World Map boost past 4.5 ms cap was allowed");
            Require(worldMapBoost.Allows(true, 0.0105, /*catchingUp=*/false, /*hadDraws=*/false),
                    "30 Hz zero-draw loading screen must retain full 11 ms budget");
            Require(worldMapBoost.Allows(true, 0.0195, /*catchingUp=*/false, /*hadDraws=*/false,
                                         /*pair30HzLightLoad=*/true),
                    "30 Hz pair zero-draw loading screen must retain full 20 ms budget");
        }
        Require(NativeLoadBoost::kDefault30HzLoadScreenBudgetMilliseconds == 20.0,
                "30 Hz pair load-screen budget default mismatch");
        Require(NativeLoadBoost::kDefault30HzLightDrawLoadBudgetMilliseconds == 9.0,
                "30 Hz pair light-draw load budget default mismatch");
        Require(NativeLoadBoost::kActiveDrawForegroundResumeBackgroundQuantum == 2048U,
                "30 Hz foreground resume background quantum mismatch");
        Require(native60Boost.SliceBlockBudget(16384U, /*hadDraws=*/true, /*native60Hz=*/true) == 2048U,
                "60 Hz active draw slice was not capped to 2048");
        Require(native60Boost.SliceBlockBudget(1024U, /*hadDraws=*/true, /*native60Hz=*/true) == 1024U,
                "60 Hz active draw slice enlarged smaller caller budget");
        Require(native60Boost.SliceBlockBudget(16384U, /*hadDraws=*/true, /*native60Hz=*/false) == 4096U,
                "30 Hz active draw slice was not capped to 4096");
        Require(native60Boost.SliceBlockBudget(16384U, /*hadDraws=*/true, /*native60Hz=*/false,
                                               /*pair30HzLightLoad=*/true) == 12'000U,
                "30 Hz pair light-load slice was not bounded to 12,000");
        // Dark 0-draw 30 Hz loading screens keep the full 20 ms budget.
        Require(native60Boost.Allows(true, 0.018, /*catchingUp=*/false, /*hadDraws=*/false,
                                     /*pair30HzLightLoad=*/true),
                "30 Hz pair 0-draw load inside 20 ms budget was blocked");
        Require(!native60Boost.Allows(true, 0.021, /*catchingUp=*/false, /*hadDraws=*/false,
                                      /*pair30HzLightLoad=*/true),
                "30 Hz pair 0-draw load past 20 ms budget was allowed");
        // Light animated 30 Hz cards with draws (<= 32 draws, e.g. World Info)
        // cap at 9 ms so 60 Hz presentation is not starved into 21-29 ms hitches.
        Require(native60Boost.Allows(true, 0.0085, /*catchingUp=*/false, /*hadDraws=*/true,
                                     /*pair30HzLightLoad=*/true),
                "30 Hz pair light-draw load inside 9 ms budget was blocked");
        Require(!native60Boost.Allows(true, 0.0095, /*catchingUp=*/false, /*hadDraws=*/true,
                                      /*pair30HzLightLoad=*/true),
                "30 Hz pair light-draw load past 9 ms budget was allowed");
        Require(!native60Boost.Allows(true, 0.005, /*catchingUp=*/true, /*hadDraws=*/true,
                                      /*pair30HzLightLoad=*/true),
                "30 Hz pair light-load was allowed during catch-up");
        Require(native60Boost.SliceBlockBudget(16384U, /*hadDraws=*/false, /*native60Hz=*/true) == 12'000U,
                "zero-draw loading slice was not bounded to 12,000");
        Require(native60Boost.SliceBlockBudget(16384U, /*hadDraws=*/false, /*native60Hz=*/false) == 12'000U,
                "zero-draw loading slice on 30 Hz was not bounded to 12,000");
        Require(native60Boost.SliceBlockBudget(4096U, /*hadDraws=*/false, /*native60Hz=*/true) == 4096U,
                "zero-draw loading slice enlarged smaller caller budget");
        Require(native60Boost.SliceBlockBudget(0U, /*hadDraws=*/false, /*native60Hz=*/false) == 0U,
                "zero requested budget must remain zero");

        // ScopedNativeBackgroundBlockQuantum raises quantum cleanly and restores on exit.
        Require(Sm3dlNativeGame::NativeBackgroundBlockQuantum() == 10'000U,
                "default background block quantum must be 10,000");
        {
            Sm3dlNativeGame::ScopedNativeBackgroundBlockQuantum loadScope(
                NativeLoadBoost::kZeroDrawLoadBackgroundBlockQuantum);
            Require(Sm3dlNativeGame::NativeBackgroundBlockQuantum() == 12'000U,
                    "scoped zero-draw quantum did not apply");
            {
                Sm3dlNativeGame::ScopedNativeBackgroundBlockQuantum innerScope(4096U);
                Require(Sm3dlNativeGame::NativeBackgroundBlockQuantum() == 4096U,
                        "nested quantum scope did not apply");
            }
            Require(Sm3dlNativeGame::NativeBackgroundBlockQuantum() == 12'000U,
                    "nested quantum scope did not restore outer quantum");
        }
        Require(Sm3dlNativeGame::NativeBackgroundBlockQuantum() == 10'000U,
                "quantum scope did not restore default 10,000");
    }

    // Config text.
    Require(ParseLoadBoostMilliseconds("0", 11.0) == 0.0, "\"0\" does not turn the boost off");
    Require(ParseLoadBoostMilliseconds("8\n", 11.0) == 8.0 && ParseLoadBoostMilliseconds(" 14 ", 11.0) == 14.0,
            "a number of milliseconds is not read");
    Require(ParseLoadBoostMilliseconds("", 11.0) == 11.0 && ParseLoadBoostMilliseconds("on", 11.0) == 11.0 &&
                ParseLoadBoostMilliseconds("8ms", 11.0) == 11.0,
            "text that is not a number does not give the default");
    Require(ParseLoadBoostMilliseconds("0", -1.0) == 0.0 && ParseLoadBoostMilliseconds("3\n", -1.0) == 3.0 &&
                ParseLoadBoostMilliseconds("bad", -1.0) == -1.0,
            "optional config sentinel parsing failed");
    // Ref-counted Switch FastLoad tracker: nested scopes only toggle at 0 <-> 1.
    {
        Sm3dlNativeGame::SwitchFastLoadBoostTracker tracker;
        Require(!tracker.Active() && tracker.Count() == 0U, "tracker must start inactive");
        Require(tracker.Acquire(), "0->1 acquire must activate");
        Require(!tracker.Acquire(), "1->2 nested acquire must not re-activate");
        Require(tracker.Count() == 2U && tracker.Active(), "nested count mismatch");
        Require(!tracker.Release(), "2->1 release must keep boost active");
        Require(tracker.Active(), "tracker deactivated prematurely");
        Require(tracker.Release(), "1->0 release must deactivate");
        Require(!tracker.Active() && !tracker.Release(), "0->0 release must be a no-op");

        // Config file parsing defaults to ON unless file starts with '0'.
        const auto tmpDir = std::filesystem::temp_directory_path() / "sm3dl_cpu_boost_cfg_test";
        std::error_code ec;
        std::filesystem::remove_all(tmpDir, ec);
        std::filesystem::create_directories(tmpDir, ec);
        const auto cfgPath = tmpDir / "cpu_boost_load";
        Require(Sm3dlNativeGame::ReadSwitchCpuBoostLoadConfig(cfgPath), "missing config must default ON");
        { std::ofstream f(cfgPath); f << "0\n"; }
        Require(!Sm3dlNativeGame::ReadSwitchCpuBoostLoadConfig(cfgPath), "config '0' must disable");
        { std::ofstream f(cfgPath); f << "1\n"; }
        Require(Sm3dlNativeGame::ReadSwitchCpuBoostLoadConfig(cfgPath), "config '1' must enable");
        std::filesystem::remove_all(tmpDir, ec);

        // NativeLoadCpuBoost hysteresis: on after kOnAfterRefreshes, off on first non-load refresh.
        Sm3dlNativeGame::NativeLoadCpuBoost cpuBoost;
        cpuBoost.SetEnabled(true);
        for (uint32_t i = 0; i + 1U < Sm3dlNativeGame::NativeLoadCpuBoost::kOnAfterRefreshes; ++i) {
            Require(!cpuBoost.Observe(true), "cpu boost turned on too early");
        }
        Require(cpuBoost.Observe(true), "cpu boost did not activate at threshold");
        Require(!cpuBoost.Observe(false), "cpu boost did not turn off immediately on gameplay refresh");

        // Low-draw, high-guest-CPU loading spinner detector (e.g. MSR black Chozo spinner:
        // draws <= 16 and guest_ms >= 22 ms for >= 2 consecutive refreshes -> 1785 MHz FastLoad;
        // exits smoothly once draws > 24 or guest_ms < 14 ms).
        Sm3dlNativeGame::NativeLoadCpuBoost spinnerBoost;
        spinnerBoost.SetEnabled(true);
        // Fast 2D menus (draws = 8, guest_ms = 5 ms) must NEVER engage FastLoad.
        for (int i = 0; i < 5; ++i) {
            Require(!spinnerBoost.ObserveRefresh(true, false, false, 0.005, 0.011, true, false, 8U),
                    "fast low-draw 2D menu engaged FastLoad");
        }
        // Heavy 3D gameplay (draws = 100, guest_ms = 35 ms) must NEVER engage FastLoad.
        for (int i = 0; i < 5; ++i) {
            Require(!spinnerBoost.ObserveRefresh(true, false, false, 0.035, 0.011, true, false, 100U),
                    "heavy 3D scene engaged FastLoad");
        }
        // Sustained spinner load (draws = 8, guest_ms = 35 ms): frame 1 arms, frame 2 engages!
        Require(!spinnerBoost.ObserveRefresh(true, false, false, 0.035, 0.011, true, false, 8U),
                "spinner FastLoad engaged on single refresh before 2-frame threshold");
        Require(!spinnerBoost.IsSpinnerActive(),
                "spinner active flag must stay false before threshold");
        Require(spinnerBoost.ObserveRefresh(true, false, false, 0.035, 0.011, true, false, 8U),
                "spinner FastLoad did not engage on 2nd consecutive qualifying refresh");
        Require(spinnerBoost.IsSpinnerActive(),
                "spinner active flag must be true while spinner FastLoad is active");
        // While spinner FastLoad is active, incoming <= 24 spinner quads must NOT release
        // FastLoad early, while > 24 draws (3D scene) must immediately release!
        Require(!spinnerBoost.ShouldReleaseForTrackedDraws(0U) &&
                    !spinnerBoost.ShouldReleaseForTrackedDraws(8U) &&
                    !spinnerBoost.ShouldReleaseForTrackedDraws(24U) &&
                    spinnerBoost.ShouldReleaseForTrackedDraws(25U),
                "active spinner FastLoad must stay held for <= 24 draws and release on > 24 draws");
        // Pure zero-draw FastLoad (non-spinner) still releases immediately on even 1 draw.
        {
            Sm3dlNativeGame::NativeLoadCpuBoost zeroDrawBoost;
            zeroDrawBoost.SetEnabled(true);
            for (uint32_t i = 0U; i < Sm3dlNativeGame::NativeLoadCpuBoost::kOnAfterRefreshes; ++i) {
                (void)zeroDrawBoost.Observe(true);
            }
            Require(zeroDrawBoost.Wanted() && !zeroDrawBoost.IsSpinnerActive() &&
                        zeroDrawBoost.ShouldReleaseForTrackedDraws(1U),
                    "zero-draw FastLoad must release immediately on any draw > 0");
        }
        // Foreground spin-yielded spinner (13 ms host-frame wall cap): even when
        // elapsed guest time is capped at 13 ms (< 22 ms), 2 consecutive foregroundSpinYielded
        // refreshes with <= 16 draws engage spinner FastLoad and hold while yielded!
        {
            Sm3dlNativeGame::NativeLoadCpuBoost capSpinnerBoost;
            capSpinnerBoost.SetEnabled(true);
            Require(!capSpinnerBoost.ObserveRefresh(true, false, false, 0.013, 0.011, true, false, 8U, true),
                    "foreground-yielded spinner arms on frame 1");
            Require(capSpinnerBoost.ObserveRefresh(true, false, false, 0.013, 0.011, true, false, 8U, true) &&
                        capSpinnerBoost.IsSpinnerActive(),
                    "foreground-yielded spinner engages FastLoad on frame 2 even under 13 ms wall cap");
            Require(capSpinnerBoost.ObserveRefresh(true, false, false, 0.013, 0.011, true, false, 16U, true),
                    "foreground-yielded spinner holds FastLoad across capped spinner refreshes");
            Require(!capSpinnerBoost.ObserveRefresh(true, false, false, 0.010, 0.011, true, false, 8U, false) &&
                        !capSpinnerBoost.IsSpinnerActive(),
                    "spinner exits cleanly once foreground spin yield clears and guest_ms < 14 ms");
        }
        // Holds seamlessly across alternating 0..24 draws and guest_ms >= 14 ms.
        Require(spinnerBoost.ObserveRefresh(false, false, false, 0.015, 0.011, true, false, 0U),
                "spinner FastLoad dropped prematurely on 0-draw 15 ms refresh");
        Require(spinnerBoost.ObserveRefresh(true, false, false, 0.014, 0.011, true, false, 24U),
                "spinner FastLoad dropped prematurely at hold boundary (24 draws, 14 ms)");
        // Exits immediately once draws > 24 (3D level starts rendering).
        Require(!spinnerBoost.ObserveRefresh(true, false, false, 0.035, 0.011, true, false, 25U),
                "spinner FastLoad did not exit immediately when draws exceeded 24");
        // Re-engage, then verify immediate exit once guest_ms drops below 14 ms.
        Require(!spinnerBoost.ObserveRefresh(true, false, false, 0.022, 0.011, true, false, 16U),
                "spinner re-engage fired too early");
        Require(spinnerBoost.ObserveRefresh(true, false, false, 0.022, 0.011, true, false, 16U),
                "spinner did not re-engage at 16 draws / 22 ms");
        Require(!spinnerBoost.ObserveRefresh(true, false, false, 0.013, 0.011, true, false, 8U),
                "spinner FastLoad did not exit immediately when guest_ms dropped below 14 ms");
        // Respects 30 s maximum cap (kMaximumRefreshes) and locks out until non-spinner refresh.
        Require(!spinnerBoost.ObserveRefresh(true, false, false, 0.030, 0.011, true, false, 8U),
                "cap test frame 1");
        Require(spinnerBoost.ObserveRefresh(true, false, false, 0.030, 0.011, true, false, 8U),
                "cap test frame 2");
        for (uint32_t i = Sm3dlNativeGame::NativeLoadCpuBoost::kSpinnerOnAfterRefreshes;
             i < Sm3dlNativeGame::NativeLoadCpuBoost::kMaximumRefreshes; ++i) {
            Require(spinnerBoost.ObserveRefresh(true, false, false, 0.030, 0.011, true, false, 8U),
                    "spinner dropped before kMaximumRefreshes");
        }
        Require(!spinnerBoost.ObserveRefresh(true, false, false, 0.030, 0.011, true, false, 8U),
                "spinner did not stop at kMaximumRefreshes");
        Require(!spinnerBoost.ObserveRefresh(true, false, false, 0.030, 0.011, true, false, 8U),
                "spinner re-entered immediately after kMaximumRefreshes lockout");

        // Boot FastLoad lease publishes active state and release generation for DRS suppression.
        const uint64_t relBefore = Sm3dlNativeGame::SwitchFastLoadReleaseCount();
        Require(!Sm3dlNativeGame::IsSwitchFastLoadBoostActive(), "fast load must start inactive");
        Sm3dlNativeGame::BeginSwitchBootFastLoad(true);
        Require(Sm3dlNativeGame::IsSwitchFastLoadBoostActive(), "boot fast load did not set active flag");
        Sm3dlNativeGame::EndSwitchBootFastLoad();
        Require(!Sm3dlNativeGame::IsSwitchFastLoadBoostActive(), "boot fast load end did not clear active flag");
        Require(Sm3dlNativeGame::SwitchFastLoadReleaseCount() == relBefore + 1U,
                "boot fast load release did not increment release generation");
        // Idempotent second end must not alter generation or underflow.
        Sm3dlNativeGame::EndSwitchBootFastLoad();
        Require(!Sm3dlNativeGame::IsSwitchFastLoadBoostActive() &&
                    Sm3dlNativeGame::SwitchFastLoadReleaseCount() == relBefore + 1U,
                "second EndSwitchBootFastLoad was not idempotent");

        // Wave H6B-1: ReassertSwitchFastLoadBoostIfHeld returns false when unheld,
        // true while a ScopedSwitchFastLoadBoost lease is held, and false after release.
        Require(!Sm3dlNativeGame::ReassertSwitchFastLoadBoostIfHeld(),
                "ReassertSwitchFastLoadBoostIfHeld must return false when unheld");
        {
            const Sm3dlNativeGame::ScopedSwitchFastLoadBoost scopedGuard(true);
            Require(Sm3dlNativeGame::IsSwitchFastLoadBoostActive(),
                    "ScopedSwitchFastLoadBoost must activate FastLoad");
            Require(Sm3dlNativeGame::ReassertSwitchFastLoadBoostIfHeld(),
                    "ReassertSwitchFastLoadBoostIfHeld must return true while held");
            {
                const Sm3dlNativeGame::ScopedSwitchFastLoadBoost nestedGuard(true);
                Require(Sm3dlNativeGame::ReassertSwitchFastLoadBoostIfHeld(),
                        "ReassertSwitchFastLoadBoostIfHeld must return true while nested");
            }
            Require(Sm3dlNativeGame::ReassertSwitchFastLoadBoostIfHeld(),
                    "ReassertSwitchFastLoadBoostIfHeld must stay true after inner release");
        }
        Require(!Sm3dlNativeGame::IsSwitchFastLoadBoostActive(),
                "ScopedSwitchFastLoadBoost must deactivate after outer release");
        Require(!Sm3dlNativeGame::ReassertSwitchFastLoadBoostIfHeld(),
                "ReassertSwitchFastLoadBoostIfHeld must return false after release");
    }

    std::cout << "sm3dl_native_load_boost_tests: ok\n";
    return 0;
}
