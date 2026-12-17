#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>

namespace Sm3dlNativeGame {

// On-screen FPS counter (config/fps_counter). Counts the presented frames,
// including the fps60 interpolated ones, and closes an average every
// `windowSeconds`; the overlay displays the window's average frame period
// (`1000 / fps`) so locked 60 FPS reads `60.0 FPS  16.7 ms` while real frame
// drops still raise the readout. `WorstFrameMs()` remains available for tests
// and diagnostics.
class FpsCounter {
public:
  explicit FpsCounter(double windowSeconds = 0.5) : mWindowSeconds(windowSeconds) {}

  // Clears the running window (e.g. while the startup preparation screen is
  // visible so cold-boot frames never pollute the live FPS readout).
  void Reset() noexcept {
    mLastSeconds = -1.0;
    mWindowStartSeconds = 0.0;
    mWorstMs = 0.0;
    mFrames = 0U;
  }

  // A frame presented at `nowSeconds` (monotonic clock).
  // Returns true when a window closed and the text changed.
  bool Observe(double nowSeconds) {
    if (mLastSeconds < 0.0) {
      mLastSeconds = mWindowStartSeconds = nowSeconds;
      return false;
    }
    const double dt = nowSeconds - mLastSeconds;
    // Ignore discontinuous gaps (e.g. cold boot or Switch sleep/wake > 1 s) by
    // re-anchoring the window instead of displaying a multi-second spike.
    if (dt <= 0.0 || dt > 1.0) {
      mLastSeconds = mWindowStartSeconds = nowSeconds;
      mWorstMs = 0.0;
      mFrames = 0U;
      return false;
    }
    mWorstMs = std::max(mWorstMs, dt * 1000.0);
    mLastSeconds = nowSeconds;
    ++mFrames;
    const double elapsed = nowSeconds - mWindowStartSeconds;
    if (elapsed < mWindowSeconds) return false;
    mFps = static_cast<double>(mFrames) / elapsed;
    mShownAvgMs = (elapsed * 1000.0) / static_cast<double>(mFrames);
    mShownWorstMs = mWorstMs;
    mFrames = 0U;
    mWorstMs = 0.0;
    mWindowStartSeconds = nowSeconds;
    std::snprintf(mText, sizeof(mText), "%.1f FPS  %.1f ms", mFps, mShownAvgMs);
    return true;
  }

  double Fps() const { return mFps; }
  double AverageFrameMs() const { return mShownAvgMs; }
  double WorstFrameMs() const { return mShownWorstMs; }
  const char *Text() const { return mText; }

private:
  double mWindowSeconds;
  double mLastSeconds = -1.0;
  double mWindowStartSeconds = 0.0;
  double mWorstMs = 0.0;
  double mShownAvgMs = 0.0;
  double mShownWorstMs = 0.0;
  double mFps = 0.0;
  uint32_t mFrames = 0U;
  char mText[48] = "-- FPS";
};

} // namespace Sm3dlNativeGame
