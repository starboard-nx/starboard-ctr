#include "sm3dl_native_presentation_pacer.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <thread>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <Windows.h>
#endif

#ifdef __SWITCH__
#include <switch.h>
#endif

namespace Sm3dlNativeGame {
namespace {

// Owner-only accumulation into a counter others read.
void AddRelaxed(std::atomic<uint64_t>& counter, uint64_t value) noexcept {
    counter.store(counter.load(std::memory_order_relaxed) + value,
                  std::memory_order_relaxed);
}

uint64_t NanosecondsBetween(std::chrono::steady_clock::time_point from,
                            std::chrono::steady_clock::time_point to) noexcept {
    return to > from ? static_cast<uint64_t>(
                           std::chrono::duration_cast<std::chrono::nanoseconds>(
                               to - from)
                               .count())
                     : 0U;
}

#ifdef _WIN32
#ifndef CREATE_WAITABLE_TIMER_HIGH_RESOLUTION
constexpr DWORD CREATE_WAITABLE_TIMER_HIGH_RESOLUTION = 0x00000002;
#endif
#endif

} // namespace

NativePacerDeadlineAction ResolveNativePacerDeadlineAction(
    std::chrono::nanoseconds lateness,
    std::chrono::nanoseconds presentationPeriod,
    uint32_t maximumRecoverablePeriods) noexcept {
    if (lateness.count() < 0 || presentationPeriod.count() <= 0) {
        return NativePacerDeadlineAction::Wait;
    }
    const auto recoverablePeriods =
        std::max<uint32_t>(1U, maximumRecoverablePeriods);
    const auto maximumRecoverableLateness =
        presentationPeriod * recoverablePeriods;
    return lateness <= maximumRecoverableLateness
               ? NativePacerDeadlineAction::CarryDebt
               : NativePacerDeadlineAction::Resync;
}

NativeRealtimeRefreshPacer::NativeRealtimeRefreshPacer(
    bool pacingAllowed, uint32_t targetRateHz)
    : mPacingAllowed(pacingAllowed),
      mStart(std::chrono::steady_clock::now()),
      mNextDeadline(mStart) {
#ifdef _WIN32
    mHighResolutionTimer = CreateWaitableTimerExW(
        nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
        TIMER_MODIFY_STATE | SYNCHRONIZE);
#endif
    Configure(true, targetRateHz);
}

NativeRealtimeRefreshPacer::~NativeRealtimeRefreshPacer() {
#ifdef _WIN32
    if (mHighResolutionTimer != nullptr) {
        CloseHandle(static_cast<HANDLE>(mHighResolutionTimer));
    }
#endif
}

void NativeRealtimeRefreshPacer::Configure(
    bool enabled, uint32_t targetRateHz) noexcept {
    const bool resolvedEnabled =
        mPacingAllowed && enabled && targetRateHz != 0U;
    if (mEnabled == resolvedEnabled && mTargetRateHz == targetRateHz) {
        return;
    }
    mEnabled = resolvedEnabled;
    mThreadScheduling.Configure(mEnabled);
    mTargetRateHz = targetRateHz;
    ResetDeadline();
}

std::chrono::nanoseconds NativeRealtimeRefreshPacer::NextPeriod() noexcept {
    mNanosecondRemainder += 1'000'000'000ULL;
    const uint64_t nanoseconds = mNanosecondRemainder / mTargetRateHz;
    mNanosecondRemainder %= mTargetRateHz;
    return std::chrono::nanoseconds(nanoseconds);
}

void NativeRealtimeRefreshPacer::SleepUntil(
    std::chrono::steady_clock::time_point deadline) noexcept {
#ifdef _WIN32
    if (mHighResolutionTimer != nullptr) {
        const auto now = std::chrono::steady_clock::now();
        if (deadline <= now) {
            return;
        }
        const auto remaining =
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                deadline - now);
        LARGE_INTEGER dueTime{};
        dueTime.QuadPart = -std::max<int64_t>(
            1, (remaining.count() + 99) / 100);
        if (SetWaitableTimer(static_cast<HANDLE>(mHighResolutionTimer),
                             &dueTime, 0, nullptr, nullptr, FALSE) != FALSE) {
            WaitForSingleObject(static_cast<HANDLE>(mHighResolutionTimer),
                                INFINITE);
            return;
        }
    }
#endif
#ifdef __SWITCH__
    const auto now = std::chrono::steady_clock::now();
    if (deadline <= now) {
        return;
    }
    const int64_t remainingNs =
        std::chrono::duration_cast<std::chrono::nanoseconds>(deadline - now)
            .count();
    if (remainingNs > 0) {
        svcSleepThread(remainingNs);
    }
    return;
#endif
    std::this_thread::sleep_until(deadline);
}

void NativeRealtimeRefreshPacer::WaitForNextRefresh() {
    WaitForNextRefresh(1U, false);
}

void NativeRealtimeRefreshPacer::WaitForNextRefresh(uint32_t periods,
                                                    bool resyncWhenLate) {
    WaitForNextRefresh(periods, resyncWhenLate, nullptr, nullptr);
}

void NativeRealtimeRefreshPacer::WaitForNextRefresh(
    uint32_t periods, bool resyncWhenLate, DeadlineCallback beforeWait,
    void* user) {
    const auto announce = [&](std::chrono::steady_clock::time_point deadline) {
        if (beforeWait != nullptr) beforeWait(user, deadline);
    };
    if (!mEnabled) {
        announce(std::chrono::steady_clock::now());
        return;
    }
    if (!mStarted) {
        mStarted = true;
        mNextDeadline = std::chrono::steady_clock::now();
        announce(mNextDeadline);
        return;
    }

    VsyncClockSnapshot vsync;
    const bool anchored = mVsyncReader != nullptr &&
                          mVsyncReader(mVsyncUser, &vsync) && vsync.Valid &&
                          vsync.PeriodNs > 0.0;
    const bool wasValid = mVsyncWasValid;
    mVsyncWasValid = anchored;
    if (!anchored) {
        // Re-arm the one-shot lock drain whenever the vsync clock drops out of
        // lock (e.g. phase reset after dock/undock or Album/HOME) so the next
        // re-lock automatically drains the full swapchain back down to 1.
        mDrainArmed = true;
        mBacklogDrainPending = false;
    }
    uint32_t effectivePeriods = std::max(periods, 1U);
    if (mDrainArmed &&
        ShouldDrainFullSwapchainOnLock(mVsyncSource, mSwapchainImages,
                                       wasValid, anchored)) {
        // One-shot +1 period drain: lets nwindow scan out one queued frame
        // without enqueueing a replacement, reducing FIFO depth from 2 to 1.
        effectivePeriods += 1U;
        mDrainArmed = false;
        mBacklogDrainPending = false;
        AddRelaxed(mVsyncLockDrains, 1U);
    } else if (anchored && mBacklogDrainPending &&
               mVsyncSource != VsyncClockSource::None &&
               mSwapchainImages >= 3U) {
        effectivePeriods += 1U;
        mBacklogDrainPending = false;
        AddRelaxed(mVsyncLockDrains, 1U);
    }
    std::chrono::nanoseconds period{0};
    if (anchored) {
        // The display's period, and the deadline back on its grid: the
        // CPU clock's 1/60 s drifted against the display (~0.2% slower),
        // and every lap of the phase put one frame past a vsync.
        period = std::chrono::nanoseconds(static_cast<int64_t>(
            std::llround(vsync.PeriodNs * static_cast<double>(effectivePeriods))));
        mNextDeadline += period;
        const int64_t deadlineNs =
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                mNextDeadline.time_since_epoch())
                .count();
        // Snap cleanly onto the vsync grid on the very first anchored wait
        // after startup or ResetDeadline(), then smoothly slew at <= 150 us per
        // frame so mid-gameplay vsync re-locks or phase shifts never inject a
        // multi-millisecond single-frame hitch.
        const int64_t snappedNs =
            mVsyncGridLocked
                ? SlewDeadlineToVsync(deadlineNs, vsync.LastVsyncNs,
                                      vsync.PeriodNs,
                                      static_cast<double>(mVsyncOffset.count()),
                                      kDefaultMaxVsyncPhaseSlewNs)
                : SnapDeadlineToVsync(deadlineNs, vsync.LastVsyncNs,
                                      vsync.PeriodNs,
                                      static_cast<double>(mVsyncOffset.count()));
        mVsyncGridLocked = true;
        mNextDeadline = std::chrono::steady_clock::time_point(
            std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                std::chrono::nanoseconds(snappedNs)));
        const uint64_t snap = static_cast<uint64_t>(
            snappedNs > deadlineNs ? snappedNs - deadlineNs : deadlineNs - snappedNs);
        AddRelaxed(mVsyncAnchoredWaits, 1U);
        if (snap > mVsyncMaximumSnapNanoseconds.load(std::memory_order_relaxed)) {
            mVsyncMaximumSnapNanoseconds.store(snap, std::memory_order_relaxed);
        }
    } else {
        period = NextPeriod();
        for (uint32_t extra = 1U; extra < periods; ++extra) {
            period += NextPeriod();
        }
        mNextDeadline += period;
    }
    auto now = std::chrono::steady_clock::now();
    if (now >= mNextDeadline) {
        const auto latenessDuration =
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                now - mNextDeadline);
        const double lateness =
            std::chrono::duration<double>(latenessDuration).count();
        mStats.MaximumLatenessSeconds =
            std::max(mStats.MaximumLatenessSeconds, lateness);
        ++mStats.DeadlineMisses;
        // Presentation debt is bounded in refresh periods, not wall seconds:
        // a 250 ms window allowed 23 catch-up presentations at 90 Hz. Guest
        // simulation has its own elapsed-time clock and must not be rebased here.
        if (resyncWhenLate ||
            ResolveNativePacerDeadlineAction(
                latenessDuration, period) ==
            NativePacerDeadlineAction::Resync) {
            ++mStats.DeadlineResyncs;
            if (anchored) {
                const int64_t nowNs =
                    std::chrono::duration_cast<std::chrono::nanoseconds>(
                        now.time_since_epoch())
                        .count();
                const int64_t resyncBaseNs = SnapResyncBaseToVsync(
                    nowNs, vsync.LastVsyncNs, vsync.PeriodNs,
                    static_cast<double>(mVsyncOffset.count()));
                mNextDeadline = std::chrono::steady_clock::time_point(
                    std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                        std::chrono::nanoseconds(resyncBaseNs)));
            } else {
                mNextDeadline = now;
            }
            mNanosecondRemainder = 0;
        } else {
            ++mStats.CarriedDeadlineDebt;
        }
        announce(anchored ? mNextDeadline : now);
        return;
    }
    announce(mNextDeadline);
    now = std::chrono::steady_clock::now();

    const auto spinDuration = std::min(mMaximumSpin, period / 8);
    const auto coarseDeadline = mNextDeadline - spinDuration;
    if (now < coarseDeadline) {
        const auto sleepStart = now;
        SleepUntil(coarseDeadline);
        now = std::chrono::steady_clock::now();
        mStats.SleepSeconds +=
            std::chrono::duration<double>(now - sleepStart).count();
        const uint64_t oversleep = NanosecondsBetween(coarseDeadline, now);
        AddRelaxed(mTailOversleepNanoseconds, oversleep);
        if (oversleep >
            mTailMaximumOversleepNanoseconds.load(std::memory_order_relaxed)) {
            mTailMaximumOversleepNanoseconds.store(oversleep,
                                                   std::memory_order_relaxed);
        }
    }

    const auto spinStart = now;
    if (spinDuration.count() > 0) {
        while ((now = std::chrono::steady_clock::now()) < mNextDeadline) {
#if defined(__aarch64__)
            asm volatile("yield" ::: "memory");
#else
            std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
        }
    }
    mStats.SpinSeconds +=
        std::chrono::duration<double>(now - spinStart).count();
    AddRelaxed(mTailSpinNanoseconds, NanosecondsBetween(spinStart, now));
    AddRelaxed(mTailWaits, 1U);
    ++mStats.Waits;
}

void NativeRealtimeRefreshPacer::ObservePresentation(
    std::chrono::steady_clock::time_point presentationTime) noexcept {
    if (!mHasPresentationTime) {
        mHasPresentationTime = true;
        mLastPresentationTime = presentationTime;
        return;
    }
    const double interval =
        std::chrono::duration<double>(presentationTime -
                                      mLastPresentationTime)
            .count();
    mLastPresentationTime = presentationTime;
    if (!std::isfinite(interval) || interval < 0.0) {
        return;
    }
    ++mStats.PresentationIntervals;
    mStats.TotalIntervalSeconds += interval;
    if (mStats.PresentationIntervals == 1U) {
        mStats.MinimumIntervalSeconds = interval;
        mStats.MaximumIntervalSeconds = interval;
    } else {
        mStats.MinimumIntervalSeconds =
            std::min(mStats.MinimumIntervalSeconds, interval);
        mStats.MaximumIntervalSeconds =
            std::max(mStats.MaximumIntervalSeconds, interval);
    }
    if (mTargetRateHz != 0U) {
        const double target = 1.0 / static_cast<double>(mTargetRateHz);
        const double error = interval - target;
        mStats.MaximumIntervalErrorSeconds =
            std::max(mStats.MaximumIntervalErrorSeconds, std::abs(error));
        mStats.SquaredIntervalErrorSeconds += error * error;
    }
}

void NativeRealtimeRefreshPacer::ResetDeadline() noexcept {
    mStarted = false;
    mHasPresentationTime = false;
    mNextDeadline = std::chrono::steady_clock::now();
    mNanosecondRemainder = 0;
    mVsyncWasValid = false;
    mVsyncGridLocked = false;
    mDrainArmed = true;
    mBacklogDrainPending = false;
}

void NativeRealtimeRefreshPacer::SetMaximumSpin(
    std::chrono::nanoseconds spin) noexcept {
    mMaximumSpin = std::max(spin, std::chrono::nanoseconds::zero());
}

void NativeRealtimeRefreshPacer::SetVsyncAnchor(
    NativePacerVsyncReader reader, const void* user,
    std::chrono::nanoseconds offset) noexcept {
    mVsyncReader = reader;
    mVsyncUser = user;
    mVsyncOffset = offset;
}

void NativeRealtimeRefreshPacer::ConfigureVsyncLockDrain(
    VsyncClockSource source, uint32_t swapchainImages) noexcept {
    mVsyncSource = source;
    mSwapchainImages = swapchainImages;
}

NativePacerTailCounters NativeRealtimeRefreshPacer::TailCounters() const noexcept {
    NativePacerTailCounters counters;
    counters.VsyncAnchoredWaits =
        mVsyncAnchoredWaits.load(std::memory_order_relaxed);
    counters.MaximumVsyncSnapNanoseconds =
        mVsyncMaximumSnapNanoseconds.load(std::memory_order_relaxed);
    counters.Waits = mTailWaits.load(std::memory_order_relaxed);
    counters.SpinNanoseconds = mTailSpinNanoseconds.load(std::memory_order_relaxed);
    counters.OversleepNanoseconds =
        mTailOversleepNanoseconds.load(std::memory_order_relaxed);
    counters.MaximumOversleepNanoseconds =
        mTailMaximumOversleepNanoseconds.load(std::memory_order_relaxed);
    return counters;
}

uint64_t NativeRealtimeRefreshPacer::TakeMaximumOversleepNanoseconds() noexcept {
    // The owner may overwrite the reset with an older value: a perf window
    // then shows the previous window's maximum, never a wrong total.
    return mTailMaximumOversleepNanoseconds.exchange(0U, std::memory_order_relaxed);
}

bool NativeRealtimeRefreshPacer::Enabled() const noexcept {
    return mEnabled;
}

bool NativeRealtimeRefreshPacer::HighResolutionWaitAvailable() const noexcept {
#ifdef _WIN32
    return mHighResolutionTimer != nullptr;
#else
    return false;
#endif
}

uint32_t NativeRealtimeRefreshPacer::TargetRateHz() const noexcept {
    return mTargetRateHz;
}

double NativeRealtimeRefreshPacer::ElapsedSeconds() const noexcept {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                         mStart)
        .count();
}

double NativeRealtimeRefreshPacer::MeanIntervalSeconds() const noexcept {
    return mStats.PresentationIntervals == 0U
               ? 0.0
               : mStats.TotalIntervalSeconds /
                     static_cast<double>(mStats.PresentationIntervals);
}

double NativeRealtimeRefreshPacer::RmsIntervalErrorSeconds() const noexcept {
    return mStats.PresentationIntervals == 0U
               ? 0.0
               : std::sqrt(mStats.SquaredIntervalErrorSeconds /
                           static_cast<double>(mStats.PresentationIntervals));
}

const NativeRealtimeRefreshPacerStats&
NativeRealtimeRefreshPacer::Stats() const noexcept {
    return mStats;
}

} // namespace Sm3dlNativeGame
