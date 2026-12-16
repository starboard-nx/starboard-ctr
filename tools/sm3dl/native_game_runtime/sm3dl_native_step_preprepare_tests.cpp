#include "sm3dl_native_step_preprepare.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>

namespace {

void Require(bool condition, const char* message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        std::exit(1);
    }
}

void TestDefaultBudgetGuards() {
    Sm3dlNativeGame::VisualStepPrePreparePolicy policy;
    // Defaults: Prepare=2.5 ms, Sample=3.5 ms, Margin=1.5 ms.
    Require(std::abs(policy.WakeCutoffMs() - 4.0) < 1e-9,
            "default wake cutoff must be Prepare + Margin");
    Require(!policy.CanStartPrepare(3.99), "tight budget must skip Prepare");
    Require(policy.CanStartPrepare(4.01), "sufficient budget allows Prepare");
    Require(!policy.CanStartSample(4.99), "tight budget must skip Sample");
    Require(policy.CanStartSample(5.01), "sufficient budget allows Sample");
    Require(!policy.CanStartPrepare(std::numeric_limits<double>::quiet_NaN()),
            "NaN remainingMs rejected");
    Require(!policy.CanStartSample(-1.0), "negative remainingMs rejected");
}

void TestAdaptiveEmaTracking() {
    Sm3dlNativeGame::VisualStepPrePreparePolicy policy(1.5);
    // First observation snaps directly (within [0.25, 8.0] bounds).
    policy.ObservePrepare(2.0);
    Require(std::abs(policy.PrepareEstimateMs() - 2.0) < 1e-9,
            "first prepare sample sets EMA");
    Require(policy.CanStartPrepare(3.6), "adapted prepare threshold allows 3.6 ms");
    Require(!policy.CanStartPrepare(3.4), "adapted prepare threshold blocks 3.4 ms");

    // Outliers are clamped so one stall cannot permanently disable pre-prepare.
    policy.ObserveSample(50.0);
    Require(std::abs(policy.SampleEstimateMs() - 8.0) < 1e-9,
            "outlier sample clamped to max bound");
    for (int i = 0; i < 30; ++i) {
        policy.ObserveSample(2.5);
    }
    Require(policy.SampleEstimateMs() < 2.6,
            "EMA recovers smoothly after outlier");
    Require(policy.CanStartSample(4.2),
            "recovered sample threshold accepts normal budget");

    // NaN/negative inputs are ignored.
    const double prev = policy.PrepareEstimateMs();
    policy.ObservePrepare(-5.0);
    policy.ObservePrepare(std::numeric_limits<double>::infinity());
    Require(std::abs(policy.PrepareEstimateMs() - prev) < 1e-9,
            "invalid observations ignored");
}

void TestStagedSplitDecision() {
    // Models a Switch in-between frame where guest delivers completedFrame with
    // 5.8 ms left before vsync: Prepare (~2.0 ms) + Margin (1.5 ms) fits, then
    // 3.8 ms remains so Sample (~3.0 ms) + Margin (1.5 ms) = 4.5 ms is skipped
    // safely so the in-between swap never slips.
    Sm3dlNativeGame::VisualStepPrePreparePolicy policy(1.5);
    policy.ObservePrepare(2.0);
    policy.ObserveSample(3.0);

    double remainingMs = 5.8;
    Require(policy.CanStartPrepare(remainingMs), "stage 1 fits in 5.8 ms");
    remainingMs -= 2.0; // Prepare ran
    Require(!policy.CanStartSample(remainingMs),
            "stage 2 skipped when 3.8 ms < 3.0 + 1.5 ms");

    // With 8.7 ms remaining (steady W1-1 Switch console timing), both stages fit
    // with 3.7 ms left before vsync.
    remainingMs = 8.7;
    Require(policy.CanStartPrepare(remainingMs), "stage 1 fits in 8.7 ms");
    remainingMs -= 2.0;
    Require(policy.CanStartSample(remainingMs), "stage 2 fits in 6.7 ms");
}

} // namespace

int main() {
    TestDefaultBudgetGuards();
    TestAdaptiveEmaTracking();
    TestStagedSplitDecision();
    std::printf("sm3dl_native_step_preprepare_tests: PASS\n");
    return 0;
}
