#pragma once

// Clock of the display's real vsync (config/pacer_vsync, config/frame_spikes).
//
// The pacer followed the CPU clock (60.000 Hz) and the Switch display runs a
// little slower (~0.2%): the phase between the swap and the vsync drifts and, on each
// cycle, a frame falls on the wrong side of the vsync (periodic missed refresh, and
// the swapchain fills until the acquire blocks the render thread).
//
// VsyncClockModel (pure, tested on the host) receives the time of each vsync
// seen (ns, monotonic clock) and estimates:
//  - period: least squares of t against the vsync index over a long
//    window (the wake-up delay is noise with a ~constant mean: it goes into the
//    phase, not into the slope);
//  - phase: lower envelope (the wake-up is never before the vsync): a
//    negative residual pulls the phase at once, a positive one only by 1/16.
// Vsyncs missed by the thread (it woke up too late) only skip indices.
// A residual larger than 1/4 of a period (video mode change, suspend)
// restarts the estimate.
//
// SwitchVsyncClock (sm3dl_switch_vsync_clock.cpp): thread that waits for the
// display's vsync event (viGetDisplayVsyncEvent) and publishes the model.
//
// tour19 (pgo5n): the console returned rc 0x1272 (module 114 = vi, desc 9,
// not documented on switchbrew nor in the emulators) and the clock never
// existed (vsync_clock=0; pacer_vsync had no effect; spikes.txt counted the
// refreshes by the 60.000 Hz clock). The default libnx window
// (nwindowGetDefault, used by SDL/Mesa) had already opened the "Default" display in the
// same IApplicationDisplayService session and its handle is static in
// libnx (g_viDisplay, not accessible). Now:
//  1. tries the event (vi -> display -> event) and stores the step that failed
//     (StartStage: 1 viInitialize, 2 viOpenDefaultDisplay, 3
//     viGetDisplayVsyncEvent);
//  2. if that fails, fallback source: the return of the window's acquire (swapchain
//     dequeue) that blocked >= kAcquireVsyncMinWaitMs. With the queue full the
//     buffer only comes back at the vsync: the return is vsync + short latency, and the
//     model's lower envelope finds the phase (AcquireVsyncFilter).
// Clock: armGetSystemTick (cntpct_el0); never cntvct_el0 (Data Abort on
// Horizon).

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <string_view>

namespace Sm3dlNativeGame {

struct VsyncClockSnapshot {
  bool Valid = false;
  int64_t LastVsyncNs = 0; // phase: one vsync (caller's clock)
  double PeriodNs = 0.0;
  uint64_t Vsyncs = 0U;    // seen since the start
  uint64_t Resets = 0U;
};

class VsyncClockModel {
public:
  static constexpr uint32_t kMinimumSamples = 12U;
  static constexpr uint32_t kWindow = 1200U; // ~20 s: restarts the regression
  static constexpr uint32_t kOutlierResetStreak = 3U;

  explicit VsyncClockModel(double nominalPeriodNs = 1.0e9 / 60.0)
      : mNominalNs(nominalPeriodNs), mPeriodNs(nominalPeriodNs) {}

  void Observe(int64_t vsyncNs) {
    ++mVsyncs;
    if (!mStarted) {
      if (mValid) {
        mStarted = true;
        mPhaseNs = vsyncNs;
        mIndex = 0;
        mFitIndex0 = 0;
        mFitT0 = vsyncNs;
        mSx = mSy = mSxx = mSxy = 0.0;
        mN = 0U;
        mOutlierStreak = 0U;
        return;
      }
      Restart(vsyncNs);
      return;
    }
    const double since = static_cast<double>(vsyncNs - mPhaseNs);
    const double steps = std::round(since / mPeriodNs);
    if (steps < 1.0) {
      // Two wake-ups in the same vsync (or the clock went back): only the envelope.
      const double residual = since - steps * mPeriodNs;
      if (steps == 0.0 && residual < 0.0) mPhaseNs = vsyncNs;
      return;
    }
    const double residual = since - steps * mPeriodNs;
    if (steps > 600.0) {
      if (mValid) {
        // Long quiet gap while already locked (for example healthy 1-deep
        // Acquire FIFO with no blocked acquires for >10 s): keep the learned
        // period valid and re-anchor only phase and the regression window.
        mPhaseNs = vsyncNs;
        mIndex = 0;
        mFitIndex0 = 0;
        mFitT0 = vsyncNs;
        mSx = mSy = mSxx = mSxy = 0.0;
        mN = 0U;
        mOutlierStreak = 0U;
        return;
      }
      ++mResets;
      Restart(vsyncNs);
      return;
    }
    if (std::abs(residual) > 0.25 * mPeriodNs) {
      if (mValid && ++mOutlierStreak < kOutlierResetStreak) {
        // Reject isolated transient outlier acquires/wakeups while locked so
        // a single hitch does not discard a valid vsync lock for 30+ seconds.
        return;
      }
      ++mResets;
      Restart(vsyncNs);
      return;
    }
    mOutlierStreak = 0U;
    mIndex += static_cast<int64_t>(steps);
    const double base = static_cast<double>(mPhaseNs) + steps * mPeriodNs;
    mPhaseNs = static_cast<int64_t>(std::llround(
        residual < 0.0 ? base + residual : base + residual / 16.0));
    // Regression: x = index, y = t - anchor.
    const double x = static_cast<double>(mIndex - mFitIndex0);
    const double y = static_cast<double>(vsyncNs - mFitT0);
    mSx += x; mSy += y; mSxx += x * x; mSxy += x * y; ++mN;
    if (mN >= kMinimumSamples) {
      const double n = static_cast<double>(mN);
      const double den = n * mSxx - mSx * mSx;
      if (den > 0.0) {
        const double slope = (n * mSxy - mSx * mSy) / den;
        if (slope > 0.9 * mNominalNs && slope < 1.1 * mNominalNs) {
          mPeriodNs = slope;
          mValid = true;
        }
      }
    }
    if (mN >= kWindow) {
      // New window starting here, keeping the current period.
      mFitIndex0 = mIndex;
      mFitT0 = vsyncNs;
      mSx = mSy = mSxx = mSxy = 0.0;
      mN = 0U;
    }
  }

  // Drops stale phase after an Album/HOME/Sleep/applet pause while keeping a
  // previously learned panel refresh period intact so re-locking phase takes
  // only a single valid acquire instead of 12+ blocked acquires.
  void ResetPhaseKeepPeriod() noexcept {
    if (!mValid) {
      Reset();
      return;
    }
    mStarted = false;
    mPhaseNs = 0;
    mIndex = 0;
    mFitIndex0 = 0;
    mFitT0 = 0;
    mSx = mSy = mSxx = mSxy = 0.0;
    mN = 0U;
    mOutlierStreak = 0U;
    ++mResets;
  }

  void Reset() noexcept {
    mStarted = false;
    mValid = false;
    mPhaseNs = 0;
    mIndex = 0;
    mFitIndex0 = 0;
    mFitT0 = 0;
    mSx = mSy = mSxx = mSxy = 0.0;
    mN = 0U;
    mOutlierStreak = 0U;
    mPeriodNs = mNominalNs;
    ++mResets;
  }

  [[nodiscard]] VsyncClockSnapshot Snapshot() const {
    VsyncClockSnapshot snapshot;
    snapshot.Valid = mValid;
    snapshot.LastVsyncNs = mPhaseNs;
    snapshot.PeriodNs = mPeriodNs;
    snapshot.Vsyncs = mVsyncs;
    snapshot.Resets = mResets;
    return snapshot;
  }

private:
  void Restart(int64_t vsyncNs) {
    mStarted = true;
    mValid = false;
    mPhaseNs = vsyncNs;
    mIndex = 0;
    mFitIndex0 = 0;
    mFitT0 = vsyncNs;
    mSx = mSy = mSxx = mSxy = 0.0;
    mN = 0U;
    mOutlierStreak = 0U;
    mPeriodNs = mNominalNs;
  }

  double mNominalNs;
  double mPeriodNs;
  bool mStarted = false;
  bool mValid = false;
  int64_t mPhaseNs = 0;
  int64_t mIndex = 0;
  int64_t mFitIndex0 = 0;
  int64_t mFitT0 = 0;
  double mSx = 0.0, mSy = 0.0, mSxx = 0.0, mSxy = 0.0;
  uint32_t mN = 0U;
  uint32_t mOutlierStreak = 0U;
  uint64_t mVsyncs = 0U;
  uint64_t mResets = 0U;
};

// Pacer deadline anchored to the vsync: the time closest to `deadlineNs`
// on the grid lastVsync + k*period + offset. Supports negative pre-vsync
// offsets (e.g. -2.0 ms) cleanly across 60.00 Hz and 59.94 Hz without
// double-snapping or 53-bit double precision loss at large timestamps.
[[nodiscard]] inline int64_t SnapDeadlineToVsync(int64_t deadlineNs, int64_t lastVsyncNs,
                                                 double periodNs, double offsetNs) {
  if (!(periodNs > 0.0)) return deadlineNs;
  const double delta = static_cast<double>(deadlineNs - lastVsyncNs) - offsetNs;
  const double k = std::round(delta / periodNs);
  return lastVsyncNs + static_cast<int64_t>(std::llround(offsetNs + k * periodNs));
}

// Per-frame phase slew cap (150 us = 0.15 ms): outpaces 0.2% panel clock drift
// (~33 us/frame) by 4.5x while guaranteeing a phase shift or vsync re-lock
// never injects a multi-millisecond single-frame hitch (stage=pacer refreshes=2).
inline constexpr int64_t kDefaultMaxVsyncPhaseSlewNs = 150'000;

[[nodiscard]] inline int64_t SlewDeadlineToVsync(
    int64_t deadlineNs, int64_t lastVsyncNs, double periodNs, double offsetNs,
    int64_t maxSlewNs = kDefaultMaxVsyncPhaseSlewNs) noexcept {
  if (!(periodNs > 0.0)) return deadlineNs;
  const int64_t targetNs =
      SnapDeadlineToVsync(deadlineNs, lastVsyncNs, periodNs, offsetNs);
  if (maxSlewNs <= 0) return targetNs;
  const int64_t deltaNs = targetNs - deadlineNs;
  if (deltaNs > maxSlewNs) return deadlineNs + maxSlewNs;
  if (deltaNs < -maxSlewNs) return deadlineNs - maxSlewNs;
  return targetNs;
}

// Earliest vsync grid point (lastVsync + k*period + offset) at or after nowNs.
// Used when resyncing a late presentation so the next frame's deadline lands
// in the following scanout interval rather than doubling into the same vsync.
[[nodiscard]] inline int64_t SnapDeadlineToNextVsync(int64_t nowNs, int64_t lastVsyncNs,
                                                     double periodNs, double offsetNs) {
  if (!(periodNs > 0.0)) return nowNs;
  const double delta = static_cast<double>(nowNs - lastVsyncNs) - offsetNs;
  const double k = std::ceil(delta / periodNs);
  return lastVsyncNs + static_cast<int64_t>(std::llround(offsetNs + k * periodNs));
}

// Aligns the resync base deadline for a late frame onto the vsync grid so the
// next frame (at base + period) targets the following hardware vsync without
// skipping a scanout or swelling the swapchain FIFO.
// When offsetNs < 0 (pre-vsync deadline) and nowNs still precedes the imminent
// hardware vsync by at least swapMarginNs, the frame still beats that vsync,
// so base stays on the current grid point instead of forcing a 32 ms wait.
[[nodiscard]] inline int64_t SnapResyncBaseToVsync(
    int64_t nowNs, int64_t lastVsyncNs, double periodNs, double offsetNs,
    double swapMarginNs = 250'000.0) {
  if (!(periodNs > 0.0)) return nowNs;
  const double effectiveEdgeOffset =
      offsetNs < 0.0
          ? -std::min(std::abs(offsetNs), std::max(0.0, swapMarginNs))
          : offsetNs;
  const double delta =
      static_cast<double>(nowNs - lastVsyncNs) - effectiveEdgeOffset;
  const double k = std::ceil(delta / periodNs);
  return lastVsyncNs + static_cast<int64_t>(std::llround(offsetNs + k * periodNs));
}

// Lock-free publication (seqlock) of the snapshot: written by one thread,
// read by any thread.
class VsyncClockPublisher {
public:
  void Publish(const VsyncClockSnapshot &snapshot) {
    const uint32_t sequence = mSequence.load(std::memory_order_relaxed);
    mSequence.store(sequence + 1U, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);
    mValid.store(snapshot.Valid, std::memory_order_relaxed);
    mLast.store(snapshot.LastVsyncNs, std::memory_order_relaxed);
    mPeriod.store(snapshot.PeriodNs, std::memory_order_relaxed);
    mVsyncs.store(snapshot.Vsyncs, std::memory_order_relaxed);
    mResets.store(snapshot.Resets, std::memory_order_relaxed);
    mSequence.store(sequence + 2U, std::memory_order_release);
  }
  [[nodiscard]] VsyncClockSnapshot Read() const {
    VsyncClockSnapshot snapshot;
    for (int attempt = 0; attempt < 8; ++attempt) {
      const uint32_t before = mSequence.load(std::memory_order_acquire);
      if ((before & 1U) != 0U) continue;
      snapshot.Valid = mValid.load(std::memory_order_relaxed);
      snapshot.LastVsyncNs = mLast.load(std::memory_order_relaxed);
      snapshot.PeriodNs = mPeriod.load(std::memory_order_relaxed);
      snapshot.Vsyncs = mVsyncs.load(std::memory_order_relaxed);
      snapshot.Resets = mResets.load(std::memory_order_relaxed);
      std::atomic_thread_fence(std::memory_order_acquire);
      if (mSequence.load(std::memory_order_relaxed) == before) return snapshot;
    }
    return {};
  }

private:
  std::atomic<uint32_t> mSequence{0U};
  std::atomic<bool> mValid{false};
  std::atomic<int64_t> mLast{0};
  std::atomic<double> mPeriod{0.0};
  std::atomic<uint64_t> mVsyncs{0U};
  std::atomic<uint64_t> mResets{0U};
};

// An acquire that blocked between kAcquireVsyncMinWaitMs and
// kAcquireVsyncMaxWaitMs returned at a normal display vsync. Longer blocks
// (Album / HOME / Sleep return or shader compile stalls) are not clean vsync
// edges and must be ignored so they do not corrupt the phase estimate.
inline constexpr double kAcquireVsyncMinWaitMs = 1.5;
inline constexpr double kAcquireVsyncMaxWaitMs = 40.0;

// Fallback source: returns of the window's acquire -> vsync model. Only the
// ones that blocked (an acquire that did not wait returns at any time).
class AcquireVsyncFilter {
public:
  explicit AcquireVsyncFilter(double nominalPeriodNs = 1.0e9 / 60.0)
      : mModel(nominalPeriodNs) {}
  // true if the sample entered the model.
  bool Observe(int64_t returnNs, double waitMs) {
    if (!(waitMs >= kAcquireVsyncMinWaitMs && waitMs <= kAcquireVsyncMaxWaitMs)) {
      ++mIgnored;
      return false;
    }
    mModel.Observe(returnNs);
    ++mUsed;
    return true;
  }
  void Reset() noexcept { mModel.Reset(); }
  void ResetPhaseKeepPeriod() noexcept { mModel.ResetPhaseKeepPeriod(); }
  [[nodiscard]] VsyncClockSnapshot Snapshot() const { return mModel.Snapshot(); }
  [[nodiscard]] uint64_t Used() const { return mUsed; }
  [[nodiscard]] uint64_t Ignored() const { return mIgnored; }

private:
  VsyncClockModel mModel;
  uint64_t mUsed = 0U;
  uint64_t mIgnored = 0U;
};

enum class VsyncClockSource : uint8_t { None = 0, DisplayEvent = 1, Acquire = 2 };

// AcquireVsyncFilter only collects blocked-acquire samples once a 3+ image
// swapchain has filled to 2 queued frames. When the model transitions from
// unlocked to locked, performing a one-shot +1 period pacer extension drains
// one frame from the nwindow FIFO so steady-state occupancy drops to 1.
[[nodiscard]] inline bool ShouldDrainFullSwapchainOnLock(
    VsyncClockSource source, uint32_t swapchainImages,
    bool wasValid, bool nowValid) noexcept {
  return source == VsyncClockSource::Acquire && swapchainImages >= 3U &&
         !wasValid && nowValid;
}

// Detects a sustained 2-deep swapchain FIFO backlog while already anchored on
// a VSync source (e.g. after a boot/load stall or brief mid-gameplay hitch
// queues an extra frame into a 3-image swapchain).
// - Acquire source: drains after 16 consecutive frames of CPU acquire wait
//   (1.6..20.0 ms) with GPU busy < 14.0 ms.
// - DisplayEvent source: uses strict steady-backlog thresholds (60 consecutive
//   frames = 1.0 s of unbroken !tailFinishedBeforeSwap with GPU acquire wait
//   6.0..20.0 ms and GPU busy < 13.5 ms, 240-frame cooldown) so a boot/load
//   2-deep FIFO backlog drains once while transient hitches never false-fire.
class SwapchainBacklogDrainTracker {
public:
  static constexpr double kMinAcquireWaitMs = 1.6;
  static constexpr double kMaxAcquireWaitMs = 20.0;
  static constexpr double kMaxGpuBusyMs = 14.0;
  static constexpr uint32_t kConsecutiveFrames = 16U;
  static constexpr uint32_t kCooldownFrames = 120U;

  static constexpr double kDisplayEventMinGpuAcquireWaitMs = 6.0;
  static constexpr double kDisplayEventMaxGpuAcquireWaitMs = 20.0;
  static constexpr double kDisplayEventMaxGpuBusyMs = 13.5;
  static constexpr uint32_t kDisplayEventConsecutiveFrames = 60U;
  static constexpr uint32_t kDisplayEventCooldownFrames = 240U;

  [[nodiscard]] bool Observe(bool anchored, VsyncClockSource source,
                             uint32_t swapchainImages,
                             double cpuAcquireWaitMs,
                             double gpuBusyMs,
                             double gpuAcquireWaitMs = 0.0,
                             bool tailFinishedBeforeSwap = true) noexcept {
    if (!anchored || source == VsyncClockSource::None ||
        swapchainImages < 3U) {
      mStreak = 0U;
      mCooldown = 0U;
      return false;
    }
    if (mCooldown > 0U) {
      --mCooldown;
      mStreak = 0U;
      return false;
    }
    if (source == VsyncClockSource::Acquire) {
      const bool validAcquire =
          std::isfinite(cpuAcquireWaitMs) &&
          cpuAcquireWaitMs >= kMinAcquireWaitMs &&
          cpuAcquireWaitMs <= kMaxAcquireWaitMs;
      const bool gpuWithinBudget =
          std::isfinite(gpuBusyMs) && gpuBusyMs >= 0.0 &&
          gpuBusyMs < kMaxGpuBusyMs;
      if (validAcquire && gpuWithinBudget) {
        ++mStreak;
        if (mStreak >= kConsecutiveFrames) {
          mStreak = 0U;
          mCooldown = kCooldownFrames;
          return true;
        }
        return false;
      }
      mStreak = 0U;
      return false;
    }
    // DisplayEvent (hardware VSync): only drain a genuinely stuck 2-deep FIFO
    // where the tail consistently finishes after swap while the GPU is well
    // within frame budget.
    const bool validGpuAcquire =
        !tailFinishedBeforeSwap &&
        std::isfinite(gpuAcquireWaitMs) &&
        gpuAcquireWaitMs >= kDisplayEventMinGpuAcquireWaitMs &&
        gpuAcquireWaitMs <= kDisplayEventMaxGpuAcquireWaitMs;
    const bool gpuWithinBudget =
        std::isfinite(gpuBusyMs) && gpuBusyMs >= 0.0 &&
        gpuBusyMs < kDisplayEventMaxGpuBusyMs;
    if (validGpuAcquire && gpuWithinBudget) {
      ++mStreak;
      if (mStreak >= kDisplayEventConsecutiveFrames) {
        mStreak = 0U;
        mCooldown = kDisplayEventCooldownFrames;
        return true;
      }
      return false;
    }
    mStreak = 0U;
    return false;
  }

  void Reset() noexcept {
    mStreak = 0U;
    mCooldown = 0U;
  }

  [[nodiscard]] uint32_t Streak() const noexcept { return mStreak; }
  [[nodiscard]] uint32_t Cooldown() const noexcept { return mCooldown; }

private:
  uint32_t mStreak = 0U;
  uint32_t mCooldown = 0U;
};

// Vsync thread on the Switch (sm3dl_switch_vsync_clock.cpp; on the host, Start()
// returns false). Times on the std::chrono::steady_clock clock (ns).
class SwitchVsyncClock {
public:
  SwitchVsyncClock() = default;
  ~SwitchVsyncClock();
  SwitchVsyncClock(const SwitchVsyncClock &) = delete;
  SwitchVsyncClock &operator=(const SwitchVsyncClock &) = delete;

  // Opens the display and the event and starts the thread; false if it failed (the
  // reason is in StartResult()).
  bool Start();
  void Stop();
  [[nodiscard]] bool Running() const { return mRunning.load(std::memory_order_acquire); }
  [[nodiscard]] uint32_t StartResult() const { return mStartResult; }
  // Step that failed (0 none; 1 vi, 2 display, 3 event).
  [[nodiscard]] uint32_t StartStage() const { return mStartStage; }
  [[nodiscard]] VsyncClockSnapshot Read() const { return mPublisher.Read(); }

  // Fallback source (tour19): without the event, the return of the window's acquire.
  // StartAcquireFallback() turns it on; ObserveAcquire() comes from the render thread
  // (a single writer of the publisher, since the event thread does not exist).
  bool StartAcquireFallback() {
    if (Running()) return false;
    mSource.store(VsyncClockSource::Acquire, std::memory_order_release);
    return true;
  }
  void ObserveAcquire(int64_t returnNs, double waitMs) {
    if (mSource.load(std::memory_order_acquire) != VsyncClockSource::Acquire)
      return;
    if (mAcquire.Observe(returnNs, waitMs))
      mPublisher.Publish(mAcquire.Snapshot());
  }
  // Render thread: drops stale acquire-derived vsync phase after an Album,
  // HOME, Sleep, or applet suspend so the pacer re-locks cleanly on resume.
  void ResetAcquire() noexcept {
    if (mSource.load(std::memory_order_acquire) != VsyncClockSource::Acquire)
      return;
    mAcquire.ResetPhaseKeepPeriod();
    mPublisher.Publish(mAcquire.Snapshot());
  }
  [[nodiscard]] VsyncClockSource Source() const {
    return Running() ? VsyncClockSource::DisplayEvent
                     : mSource.load(std::memory_order_acquire);
  }
  [[nodiscard]] uint64_t AcquireSamples() const { return mAcquire.Used(); }

private:
  void Loop();
  VsyncClockPublisher mPublisher;
  AcquireVsyncFilter mAcquire;
  std::atomic<VsyncClockSource> mSource{VsyncClockSource::None};
  uint32_t mStartStage = 0U;
  std::atomic<bool> mRunning{false};
  std::atomic<bool> mStop{false};
  uint32_t mStartResult = 0U;
  void *mImpl = nullptr;
};

// config/pacer_vsync: on by default on Switch (absent = on with -2.75 ms
// pre-vsync offset so completed frames queue just before scanout instead of
// right after, leaving >1.2 ms headroom above p99 dk_present_ms ~1.5 ms so
// easy frames never cross VSync into 17.0-17.9 ms micro-hitches).
// "0", "off", or "false" disables for A/B comparison. A finite number in
// [-8.0, 16.0] (e.g. "-2.75", "0.0", "1.0") enables with that offset in
// milliseconds.
inline constexpr double kDefaultPacerVsyncOffsetMs = -2.75;
inline constexpr double kMinPacerVsyncOffsetMs = -8.0;
inline constexpr double kMaxPacerVsyncOffsetMs = 16.0;

[[nodiscard]] inline bool ParsePacerVsyncConfig(bool filePresent, std::string_view text,
                                                double *offsetMsOut = nullptr) {
  if (offsetMsOut != nullptr) *offsetMsOut = kDefaultPacerVsyncOffsetMs;
  if (!filePresent) return true;
  while (!text.empty() && (text.front() == ' ' || text.front() == '\t' ||
                           text.front() == '\r' || text.front() == '\n')) {
    text.remove_prefix(1U);
  }
  while (!text.empty() && (text.back() == ' ' || text.back() == '\t' ||
                           text.back() == '\r' || text.back() == '\n')) {
    text.remove_suffix(1U);
  }
  if (text.empty()) return true;
  std::string lower;
  lower.reserve(text.size());
  for (const char c : text) {
    lower.push_back((c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c);
  }
  if (lower == "0" || lower == "off" || lower == "false") {
    return false;
  }
  if (lower == "on" || lower == "true") {
    return true;
  }
  char *end = nullptr;
  const double parsed = std::strtod(lower.c_str(), &end);
  if (end != lower.c_str() && *end == '\0' && std::isfinite(parsed) &&
      parsed >= kMinPacerVsyncOffsetMs && parsed <= kMaxPacerVsyncOffsetMs) {
    if (offsetMsOut != nullptr) *offsetMsOut = parsed;
  }
  return true;
}

// The clock whose fallback source receives the acquires (window hook on the
// render thread); null without it.
inline std::atomic<SwitchVsyncClock *> gAcquireVsyncClock{nullptr};

} // namespace Sm3dlNativeGame
