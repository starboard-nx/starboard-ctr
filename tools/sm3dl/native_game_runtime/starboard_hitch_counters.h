#pragma once

#include <atomic>
#include <cstdint>

namespace Sm3dlNativeGame {

// File reads the game made from its own data (the read-only file system),
// running totals from whichever thread served them. Always on: two clock
// reads per read. Kept in its own tiny header so FS translation units do not
// pull in HitchRecorder or recompile when hitch diagnostics change.
struct HitchFileReadCounters {
  std::atomic<uint64_t> Calls{0U};
  std::atomic<uint64_t> Bytes{0U};
  std::atomic<uint64_t> Nanoseconds{0U};
  // Card reads made for a parked guest thread on the host's warm worker:
  // time the game loop did not wait for.
  std::atomic<uint64_t> BackgroundCalls{0U};
  std::atomic<uint64_t> BackgroundNanoseconds{0U};
  // Synchronous microSD/host-disk reads performed directly on the guest thread
  // (excluding RAM block-cache hits and async background warm worker reads).
  std::atomic<uint64_t> SyncDiskCalls{0U};
};

inline HitchFileReadCounters &GetHitchFileReadCounters() noexcept {
  static HitchFileReadCounters counters;
  return counters;
}

} // namespace Sm3dlNativeGame
