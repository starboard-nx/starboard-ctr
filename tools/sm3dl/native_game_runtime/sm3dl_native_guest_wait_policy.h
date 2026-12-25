#pragma once

#include <chrono>
#include <cstdint>

namespace Sm3dlNativeGame {

inline constexpr std::chrono::milliseconds kForegroundSpinWallCap{14};

// Capture steady_clock::now() at the start of RunUntilGuestWait whenever
// either diagnostic timeout tracking or the foreground spin wall-clock cap
// can run. Leaving waitStart default-constructed (epoch 0) made
// (now - waitStart) >= 14 ms unconditionally true on the very first Yielded
// slice, collapsing ForegroundSpinSlices=64 to a single slice (~0.4 ms) and
// splitting multi-pass upper/lower frames into superseded=1 + thin_frame.
[[nodiscard]] constexpr bool ShouldCaptureGuestWaitStart(
    bool diagnoseWait,
    uint32_t foregroundSpinSlices) noexcept {
    return diagnoseWait || foregroundSpinSlices != 0U;
}

enum class GuestWaitYieldAction : uint8_t {
    Continue,
    BackgroundOnlyReady,
    SecondaryDeadlineYield,
    HostAttention,
    PauseDeadline,
    ForegroundSpinYield,
};

struct GuestWaitYieldInput {
    bool OnlyBackgroundThreadsReady = false;
    bool SecondaryDeadlineYielded = false;
    bool HostAttentionPending = false;
    bool PauseDeadlineReached = false;
    uint32_t ForegroundSpinSlicesLimit = 0U;
    uint32_t CompletedForegroundSlices = 0U;
    bool AllowForegroundSpinWallCap = true;
    std::chrono::nanoseconds ElapsedSinceWaitStart{0};
};

// Decide what RunUntilGuestWait should do after a Yielded return from
// NativeA32Process::Run().
//
// Priority order is load-bearing:
// 1. BackgroundOnlyReady / SecondaryDeadlineYield: foreground threads are
//    already waiting (or secondary workers exhausted their frame budget).
// 2. HostAttention: GX worker finished a job and needs immediate drain +
//    resume. Must precede foreground spin caps so GX wakeups never count as
//    spin slices or set gForegroundSpinYielded=true mid-frame.
// 3. PauseDeadline: half-step or load-boost slice deadline expired. Must also
//    precede foreground spin caps so half-step pauses are not misclassified as
//    wait boundaries.
// 4. ForegroundSpinYield: only after host wakeups/deadlines are clear, enforce
//    the slice cap (and the 14 ms wall cap when not mid-frame with a withheld
//    upper display transfer waiting for its lower-screen HUD pass).
[[nodiscard]] constexpr GuestWaitYieldAction EvaluateGuestWaitYieldAction(
    const GuestWaitYieldInput& input) noexcept {
    if (input.OnlyBackgroundThreadsReady) {
        return GuestWaitYieldAction::BackgroundOnlyReady;
    }
    if (input.SecondaryDeadlineYielded) {
        return GuestWaitYieldAction::SecondaryDeadlineYield;
    }
    if (input.HostAttentionPending) {
        return GuestWaitYieldAction::HostAttention;
    }
    if (input.PauseDeadlineReached) {
        return GuestWaitYieldAction::PauseDeadline;
    }
    if (input.ForegroundSpinSlicesLimit != 0U) {
        const bool hitSliceCap =
            input.CompletedForegroundSlices >= input.ForegroundSpinSlicesLimit;
        const bool hitWallCap =
            input.AllowForegroundSpinWallCap &&
            input.ElapsedSinceWaitStart >= kForegroundSpinWallCap;
        if (hitSliceCap || hitWallCap) {
            return GuestWaitYieldAction::ForegroundSpinYield;
        }
    }
    return GuestWaitYieldAction::Continue;
}

} // namespace Sm3dlNativeGame
