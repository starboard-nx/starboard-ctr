#pragma once

// Load boost: the spare time of a guest refresh goes to the guest's
// low-priority threads.
//
// The frame loop runs the guest until its foreground threads wait (the main
// thread waits for the next vertical blank) and resumes it once per GX
// completion. A thread of lower priority than the main thread that is still
// ready then gets one small slice (10,000 blocks, NativeA32Process::
// DispatchBlockBudget) per resume, a handful per refresh. In Super Mario 3D
// Land no such thread is ready on the map or in a level, and during a level
// load two are (the loader threads) at every refresh: the load was limited by
// those slices, not by the processor (World 1-1: 484 refreshes, 8 seconds, on
// a laptop that is idle most of each refresh).
//
// With the boost a refresh that ends with a low-priority thread still ready
// goes on running the guest until the refresh has used its time budget. The
// guest sees a faster loader; its clocks advance per refresh as before.
//
// A thread that never waits (a polling loop) would use the budget of every
// refresh for nothing: after kMaximumBoostedRefreshes refreshes in a row the
// boost stops until a refresh ends with no low-priority thread ready.

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <string_view>

namespace Sm3dlNativeGame {

class NativeLoadBoost {
  public:
    // One minute of refreshes: longer than any load with the boost.
    static constexpr uint32_t kMaximumBoostedRefreshes = 3600U;
    // The default budget: a refresh is 16.7 ms and a presented frame is two
    // of them; this leaves a third of each for presenting and sound.
    static constexpr double kDefaultBudgetMilliseconds = 11.0;
    static constexpr double kMaximumBudgetMilliseconds = 15.0;
    // Tighter draw-refresh cap for 60 Hz native titles so active gameplay
    // frames stay inside 16.67 ms (secondary loaders still receive the full
    // 10.5 ms post-present idle Core 0 window) while zero-draw black loading
    // screens keep the full 11 ms budget.
    static constexpr double kDefaultNative60HzDrawBudgetMilliseconds = 2.0;
    // Post-present / input-delay idle window ceiling (total frame wall time
    // from the VSync boundary) for 60 Hz native titles: leaves >6 ms before
    // the 16.67 ms deadline while letting background streaming threads use
    // idle Core 0 time without adding render or input latency.
    static constexpr double kDefaultNative60HzPostPresentBudgetMilliseconds = 10.5;
    static constexpr double kDefaultActiveDrawBudgetMilliseconds = 9.0;
    // 30 Hz pair-mode loading/transition budgets (33.33 ms step window):
    // dark 0-draw loading screens spend up to 20 ms draining background loaders,
    // while light animated cards with draws (<= 32 draws, e.g. World Info) cap
    // at 9 ms so 60 Hz presentation is not starved into 21-29 ms hitches.
    static constexpr double kDefault30HzLoadScreenBudgetMilliseconds = 20.0;
    static constexpr double kDefault30HzLightDrawLoadBudgetMilliseconds = 9.0;
    static constexpr uint32_t kNative60HzForegroundResumeBackgroundQuantum = 256U;
    static constexpr uint32_t kActiveDrawForegroundResumeBackgroundQuantum = 2048U;
    static constexpr uint32_t kNative60HzActiveDrawBlockBudget = 2048U;
    static constexpr uint32_t kActiveDrawBlockBudget = 4096U;
    static constexpr uint32_t kDefaultBackgroundBlockQuantum = 10'000U;
    // Bounded per-slice block quantum for zero-draw loading/transition frames:
    // ~1.5-2.5 ms per slice on Switch Cortex-A57 so multi-slice loops still use
    // the full 11 ms loading budget while checking the wall-clock deadline and
    // never overrunning past 16.7 ms on room or world fades.
    static constexpr uint32_t kZeroDrawLoadBackgroundBlockQuantum = 12'000U;
    // Bounded per-dispatch block quantum for secondary threads running under a
    // wall-clock yield deadline (e.g. near-main-priority streaming/loader
    // threads on Native60Hz titles): ~0.35 ms per slice on Switch Cortex-A57 so
    // frame pacing and GX attention are checked promptly without blowing past
    // the 16.67 ms refresh deadline.
    static constexpr uint32_t kSecondaryForegroundBlockQuantum = 4'096U;

    // 0: off.
    void SetBudgetMilliseconds(double milliseconds) noexcept {
        if (!(milliseconds > 0.0)) milliseconds = 0.0;
        if (milliseconds > kMaximumBudgetMilliseconds) milliseconds = kMaximumBudgetMilliseconds;
        mBudgetSeconds = milliseconds / 1000.0;
    }
    // Optional smaller budget for refreshes that drew a frame (such as saving
    // on the world map, where the render thread still needs step headroom).
    // Never exceeds BudgetSeconds().
    void SetDrawBudgetMilliseconds(double milliseconds) noexcept {
        if (!(milliseconds > 0.0)) milliseconds = 0.0;
        if (milliseconds > kMaximumBudgetMilliseconds) milliseconds = kMaximumBudgetMilliseconds;
        mDrawBudgetSeconds = milliseconds / 1000.0;
        mHasDrawBudget = true;
    }
    void ClearDrawBudget() noexcept {
        mDrawBudgetSeconds = 0.0;
        mHasDrawBudget = false;
    }
    // Optional budget for background-only slices run during idle frame-delay
    // or post-present headroom on 60 Hz native titles. Never exceeds BudgetSeconds().
    void SetPostPresentBudgetMilliseconds(double milliseconds) noexcept {
        if (!(milliseconds > 0.0)) milliseconds = 0.0;
        if (milliseconds > kMaximumBudgetMilliseconds) milliseconds = kMaximumBudgetMilliseconds;
        mPostPresentBudgetSeconds = milliseconds / 1000.0;
        mHasPostPresentBudget = true;
    }
    void ClearPostPresentBudget() noexcept {
        mPostPresentBudgetSeconds = 0.0;
        mHasPostPresentBudget = false;
    }
    [[nodiscard]] double BudgetSeconds() const noexcept { return mBudgetSeconds; }
    [[nodiscard]] bool HasDrawBudget() const noexcept { return mHasDrawBudget; }
    [[nodiscard]] double DrawBudgetSeconds() const noexcept {
        return mHasDrawBudget ? std::min(mDrawBudgetSeconds, mBudgetSeconds) : mBudgetSeconds;
    }
    [[nodiscard]] bool HasPostPresentBudget() const noexcept { return mHasPostPresentBudget; }
    [[nodiscard]] double PostPresentBudgetSeconds() const noexcept {
        return mHasPostPresentBudget ? std::min(mPostPresentBudgetSeconds, mBudgetSeconds) : 0.0;
    }
    [[nodiscard]] bool Enabled() const noexcept { return mBudgetSeconds > 0.0; }

    [[nodiscard]] double EffectiveBudgetSeconds(bool hadDraws,
                                                bool pair30HzLightLoad = false) const noexcept {
        if (!Enabled()) return 0.0;
        if (pair30HzLightLoad) {
            if (hadDraws) {
                return std::max(DrawBudgetSeconds(),
                                kDefault30HzLightDrawLoadBudgetMilliseconds / 1000.0);
            }
            return std::max(mBudgetSeconds, kDefault30HzLoadScreenBudgetMilliseconds / 1000.0);
        }
        return hadDraws ? DrawBudgetSeconds() : mBudgetSeconds;
    }

    // The refresh may give a low-priority thread another slice:
    // lowPriorityReady = the guest came back with only such threads ready,
    // elapsedSeconds = time used by this host frame's guest pass so far,
    // catchingUp = this host frame is already running more than its expected
    //   refresh count (never burn extra time on background threads during catch-up),
    // hadDraws = this refresh already submitted native PICA draws,
    // pair30HzLightLoad = 30 Hz pair-mode light/zero-draw loading screen inside
    //   a 33.33 ms step window.
    [[nodiscard]] bool Allows(bool lowPriorityReady, double elapsedSeconds,
                              bool catchingUp = false,
                              bool hadDraws = false,
                              bool pair30HzLightLoad = false) const noexcept {
        const double limit = EffectiveBudgetSeconds(hadDraws, pair30HzLightLoad);
        return Enabled() && lowPriorityReady && !mSuspended && !catchingUp && elapsedSeconds < limit;
    }

    // Idle-window (input-delay sleep or post-present) background slice gate.
    [[nodiscard]] bool AllowsPostPresent(bool lowPriorityReady, double frameElapsedSeconds,
                                         bool catchingUp = false) const noexcept {
        return Enabled() && mHasPostPresentBudget && lowPriorityReady && !mSuspended &&
               !catchingUp && frameElapsedSeconds < PostPresentBudgetSeconds();
    }

    // Bookkeeping for idle-window background slices run outside RunGuestRefresh.
    void RecordPostPresentBoost(bool lowPriorityStillReady) noexcept {
        if (!lowPriorityStillReady) {
            mBoostedInARow = 0;
            mSuspended = false;
            return;
        }
        ++mTotalBoostedRefreshes;
        if (++mBoostedInARow >= kMaximumBoostedRefreshes) mSuspended = true;
    }

    // Per-slice block budget for load-boost execution:
    // - Zero-draw and 30 Hz pair-mode light-draw loading screens cap at
    //   kZeroDrawLoadBackgroundBlockQuantum so each slice checks the wall-clock
    //   deadline cleanly while sustaining full decompression throughput.
    // - Active gameplay draws cap to 2048 blocks on 60 Hz native titles and
    //   4096 blocks on 30 Hz interpolated titles.
    [[nodiscard]] uint32_t SliceBlockBudget(uint32_t requested,
                                            bool hadDraws,
                                            bool native60Hz,
                                            bool pair30HzLightLoad = false) const noexcept {
        if (requested == 0U) return 0U;
        if (!hadDraws || pair30HzLightLoad) {
            return std::min(requested, kZeroDrawLoadBackgroundBlockQuantum);
        }
        return std::min(requested,
                        native60Hz ? kNative60HzActiveDrawBlockBudget
                                   : kActiveDrawBlockBudget);
    }

    // Once at the end of every refresh. boosted: Allows was true at least
    // once in it; lowPriorityReady: such a thread is still ready.
    void FinishRefresh(bool boosted, bool lowPriorityReady) noexcept {
        if (!lowPriorityReady) {
            mBoostedInARow = 0;
            mSuspended = false;
            return;
        }
        if (!boosted) return;
        ++mTotalBoostedRefreshes;
        if (++mBoostedInARow >= kMaximumBoostedRefreshes) mSuspended = true;
    }

    [[nodiscard]] bool Suspended() const noexcept { return mSuspended; }
    [[nodiscard]] uint64_t TotalBoostedRefreshes() const noexcept { return mTotalBoostedRefreshes; }

  private:
    double mBudgetSeconds = 0.0;
    double mDrawBudgetSeconds = 0.0;
    double mPostPresentBudgetSeconds = 0.0;
    uint32_t mBoostedInARow = 0;
    uint64_t mTotalBoostedRefreshes = 0;
    bool mHasDrawBudget = false;
    bool mHasPostPresentBudget = false;
    bool mSuspended = false;
};

// The budget in a config file or an environment variable: a number of
// milliseconds ("0" = off). Anything that is not a number gives fallback.
[[nodiscard]] inline double ParseLoadBoostMilliseconds(std::string_view text, double fallback) noexcept {
    while (!text.empty() && (text.back() == '\n' || text.back() == '\r' || text.back() == ' ')) text.remove_suffix(1);
    while (!text.empty() && text.front() == ' ') text.remove_prefix(1);
    if (text.empty()) return fallback;
    unsigned whole = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), whole);
    if (error != std::errc{} || end != text.data() + text.size()) return fallback;
    return static_cast<double>(whole);
}

// Thread-local background-thread block quantum read by
// NativeA32Process::DispatchBlockBudget. Stays at 10,000 during normal
// gameplay for responsive frame pacing, and temporarily rises to 100,000
// while NativeLoadBoost runs pure zero-draw loading slices.
inline thread_local uint32_t gNativeBackgroundBlockQuantum =
    NativeLoadBoost::kDefaultBackgroundBlockQuantum;

[[nodiscard]] inline uint32_t NativeBackgroundBlockQuantum() noexcept {
    return gNativeBackgroundBlockQuantum;
}

class ScopedNativeBackgroundBlockQuantum final {
  public:
    explicit ScopedNativeBackgroundBlockQuantum(uint32_t quantum) noexcept
        : mPrevious(gNativeBackgroundBlockQuantum) {
        gNativeBackgroundBlockQuantum =
            quantum != 0U ? quantum : NativeLoadBoost::kDefaultBackgroundBlockQuantum;
    }
    ~ScopedNativeBackgroundBlockQuantum() noexcept {
        gNativeBackgroundBlockQuantum = mPrevious;
    }
    ScopedNativeBackgroundBlockQuantum(const ScopedNativeBackgroundBlockQuantum&) = delete;
    ScopedNativeBackgroundBlockQuantum& operator=(const ScopedNativeBackgroundBlockQuantum&) = delete;

  private:
    uint32_t mPrevious;
};

// Optional thread-local per-dispatch block cap for non-primary threads
// (0 = unbounded, preserving default full-budget service dispatch).
inline thread_local uint32_t gNativeSecondaryBlockQuantum = 0U;

[[nodiscard]] inline uint32_t NativeSecondaryBlockQuantum() noexcept {
    return gNativeSecondaryBlockQuantum;
}

class ScopedNativeSecondaryBlockQuantum final {
  public:
    explicit ScopedNativeSecondaryBlockQuantum(uint32_t quantum) noexcept
        : mPrevious(gNativeSecondaryBlockQuantum) {
        gNativeSecondaryBlockQuantum = quantum;
    }
    ~ScopedNativeSecondaryBlockQuantum() noexcept {
        gNativeSecondaryBlockQuantum = mPrevious;
    }
    ScopedNativeSecondaryBlockQuantum(const ScopedNativeSecondaryBlockQuantum&) = delete;
    ScopedNativeSecondaryBlockQuantum& operator=(const ScopedNativeSecondaryBlockQuantum&) = delete;

  private:
    uint32_t mPrevious;
};

// Thread-local flag indicating whether the currently executing guest thread is
// a peer/lower-priority secondary worker (id != 0 && Priority >= primary).
inline thread_local bool gNativeCurrentThreadIsSecondary = false;

[[nodiscard]] inline bool NativeCurrentThreadIsSecondary() noexcept {
    return gNativeCurrentThreadIsSecondary;
}

class ScopedNativeCurrentThreadSecondary final {
  public:
    explicit ScopedNativeCurrentThreadSecondary(bool isSecondary) noexcept
        : mPrevious(gNativeCurrentThreadIsSecondary) {
        gNativeCurrentThreadIsSecondary = isSecondary;
    }
    ~ScopedNativeCurrentThreadSecondary() noexcept {
        gNativeCurrentThreadIsSecondary = mPrevious;
    }
    ScopedNativeCurrentThreadSecondary(const ScopedNativeCurrentThreadSecondary&) = delete;
    ScopedNativeCurrentThreadSecondary& operator=(const ScopedNativeCurrentThreadSecondary&) = delete;

  private:
    bool mPrevious;
};

// Optional steady_clock nanosecond deadline for cooperatively preempting long
// native HLE loops (such as multi-MiB Yaz0 decompression) running on a
// secondary guest thread during active 60 Hz gameplay (0 = disabled).
inline thread_local int64_t gNativeSecondaryYieldDeadlineNs = 0;

[[nodiscard]] inline int64_t NativeSecondaryYieldDeadlineNs() noexcept {
    return gNativeSecondaryYieldDeadlineNs;
}

class ScopedNativeSecondaryYieldDeadline final {
  public:
    explicit ScopedNativeSecondaryYieldDeadline(int64_t deadlineNs) noexcept
        : mPrevious(gNativeSecondaryYieldDeadlineNs) {
        gNativeSecondaryYieldDeadlineNs = deadlineNs;
    }
    ~ScopedNativeSecondaryYieldDeadline() noexcept {
        gNativeSecondaryYieldDeadlineNs = mPrevious;
    }
    ScopedNativeSecondaryYieldDeadline(const ScopedNativeSecondaryYieldDeadline&) = delete;
    ScopedNativeSecondaryYieldDeadline& operator=(const ScopedNativeSecondaryYieldDeadline&) = delete;

  private:
    int64_t mPrevious;
};

} // namespace Sm3dlNativeGame
