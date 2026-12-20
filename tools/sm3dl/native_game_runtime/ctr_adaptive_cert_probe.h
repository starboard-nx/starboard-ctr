#pragma once

#include <cstdint>

namespace Sm3dlNativeGame {

// Adaptive global write-certificate probe for asynchronous GX-worker threads.
//
// Core 0 increments NativeA32Memory::mRangeGeneration on every guest store.
// When the GX worker runs concurrently on Core 1, per-draw reads of
// mRangeGeneration bounce Core 0's dirty L1D cache line across the interconnect
// without matching LastVerifiedGlobalCert. Once a mid-batch certificate change
// or failed confirm is observed, back off exponentially (64 -> 128 -> ... ->
// 1024 draws) and verify directly via read-mostly per-page write generations.
// When guest writes pause (synchronous GX, menus, idle frames), a confirmed
// probe immediately resets the backoff so the O(1) certificate fast path
// resumes without delay.
class AdaptiveGlobalCertProbe {
  public:
    static constexpr uint32_t kInitialCooldown = 64U;
    static constexpr uint32_t kMaxCooldown = 1024U;

    void Reset() noexcept {
        mLastCert = 0U;
        mCooldown = 0U;
        mCooldownStep = kInitialCooldown;
        mHasLastCert = false;
    }

    void BeginBatch() noexcept { mHasLastCert = false; }

    [[nodiscard]] bool InCooldown() const noexcept { return mCooldown > 0U; }

    // Relaxed read skipped while in cooldown so Core 1 never touches Core 0's
    // hot mRangeGeneration cache line during active concurrent execution.
    template <typename MemoryT>
    [[nodiscard]] uint64_t TryPeekRelaxed(const MemoryT& memory) const noexcept {
        if (mCooldown > 0U) {
            return 0U;
        }
        return memory.GlobalWriteCertificate();
    }

    // Acquire a global write certificate for one draw/probe, respecting
    // exponential backoff. Returns 0 while in cooldown or when a mid-batch
    // certificate change indicates concurrent guest writes.
    template <typename MemoryT>
    [[nodiscard]] uint64_t TryAcquire(const MemoryT& memory,
                                      bool detectMidBatchChange = true) noexcept {
        if (mCooldown > 0U) {
            --mCooldown;
            return 0U;
        }
        const uint64_t cert = memory.GlobalWriteCertificateAcquire();
        if (cert == 0U) {
            return 0U;
        }
        if (detectMidBatchChange && mHasLastCert && cert != mLastCert) {
            mLastCert = cert;
            BackOff();
            return 0U;
        }
        mLastCert = cert;
        mHasLastCert = true;
        return cert;
    }

    // Confirm that no guest write occurred since `cert` was acquired.
    // On match, resets backoff step so synchronous/idle periods stay fast.
    // On mismatch, clears `cert` and enters exponential backoff.
    template <typename MemoryT>
    [[nodiscard]] bool Confirm(const MemoryT& memory, uint64_t& cert) noexcept {
        if (cert == 0U) {
            return false;
        }
        if (memory.GlobalWriteCertificateAcquire() == cert) {
            mCooldownStep = kInitialCooldown;
            return true;
        }
        cert = 0U;
        BackOff();
        return false;
    }

    [[nodiscard]] uint32_t CooldownRemaining() const noexcept { return mCooldown; }
    [[nodiscard]] uint32_t CurrentCooldownStep() const noexcept { return mCooldownStep; }

  private:
    void BackOff() noexcept {
        mCooldown = mCooldownStep;
        if (mCooldownStep < kMaxCooldown) {
            const uint32_t next = mCooldownStep << 1U;
            mCooldownStep = next > kMaxCooldown ? kMaxCooldown : next;
        }
    }

    uint64_t mLastCert = 0U;
    uint32_t mCooldown = 0U;
    uint32_t mCooldownStep = kInitialCooldown;
    bool mHasLastCert = false;
};

} // namespace Sm3dlNativeGame
