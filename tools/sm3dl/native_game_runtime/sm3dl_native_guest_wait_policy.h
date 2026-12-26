#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>

namespace Sm3dlNativeGame {

inline constexpr std::chrono::milliseconds kForegroundSpinWallCap{14};
// Shared per-host-frame guest wall budgets so blackout scene-cut decompression
// stays well below a 16.67 ms 60 Hz frame with smooth DSP audio while normal
// active gameplay frames retain generous headroom.
inline constexpr std::chrono::microseconds kBlackoutHostFrameGuestWallBudget{9500};
inline constexpr std::chrono::microseconds kActiveHostFrameGuestWallBudget{13000};
// Hard safety ceiling when an active frame withholds an upper transfer waiting
// for its lower pass (allows normal ~20 ms multi-pass active frames while
// preventing 80-193 ms decompression freezes).
inline constexpr std::chrono::milliseconds kWithheldTransferHardWallCap{28};

[[nodiscard]] constexpr std::chrono::microseconds
ComputeHostFrameGuestWallBudget(bool blackoutLoading) noexcept {
    return blackoutLoading ? kBlackoutHostFrameGuestWallBudget
                           : kActiveHostFrameGuestWallBudget;
}

[[nodiscard]] constexpr bool ShouldBreakGuestRefreshCatchupLoop(
    uint32_t guestRefreshIndex,
    uint32_t guestRefreshIterations,
    bool wallDeadlineActive,
    bool wallDeadlineReached) noexcept {
    return wallDeadlineActive && wallDeadlineReached &&
           (guestRefreshIndex + 1U < guestRefreshIterations);
}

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
    // Optional tighter per-host-frame wall cap (0 uses kForegroundSpinWallCap).
    std::chrono::nanoseconds ForegroundSpinWallCapOverride{0};
    // True during blackout / zero-draw loading screens: enforces the wall cap
    // even when an upper display transfer is withheld so blackout decompression
    // cannot freeze Core 0 for 80-193 ms.
    bool BlackoutLoadingActive = false;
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
//    the slice cap and wall cap (with a hard safety ceiling even when a
//    withheld upper display transfer suppresses the normal cap on active frames,
//    and the tight blackout cap on zero-draw blackout transitions).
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
        const std::chrono::nanoseconds effectiveWallCap =
            input.ForegroundSpinWallCapOverride > std::chrono::nanoseconds{0}
                ? input.ForegroundSpinWallCapOverride
                : std::chrono::duration_cast<std::chrono::nanoseconds>(
                      kForegroundSpinWallCap);
        bool hitWallCap = false;
        if (input.AllowForegroundSpinWallCap || input.BlackoutLoadingActive) {
            hitWallCap = input.ElapsedSinceWaitStart >= effectiveWallCap;
        } else {
            const std::chrono::nanoseconds hardCap = std::max(
                effectiveWallCap,
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    kWithheldTransferHardWallCap));
            hitWallCap = input.ElapsedSinceWaitStart >= hardCap;
        }
        if (hitSliceCap || hitWallCap) {
            return GuestWaitYieldAction::ForegroundSpinYield;
        }
    }
    return GuestWaitYieldAction::Continue;
}

} // namespace Sm3dlNativeGame
