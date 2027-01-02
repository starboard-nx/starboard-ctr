#pragma once

// Ref-counted Nintendo Switch official FastLoad CPU boost controller.
//
// Horizon OS provides appletSetCpuBoostMode(ApmCpuBoostMode_FastLoad) as a
// first-party loading mode (1785 MHz CPU, 76.8 MHz GPU). Because boot,
// first-launch shader precompilation, and in-game area loads can overlap or
// exit early on errors, all callers share a single ref-counted lease so
// FastLoad is never dropped prematurely or left active into 3D gameplay.

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>

#if defined(__SWITCH__)
#include <switch.h>
#endif

namespace Sm3dlNativeGame {

class SwitchFastLoadBoostTracker {
  public:
    // Returns true when transitioning from inactive (0) to active (1).
    bool Acquire() noexcept {
        return mCount++ == 0U;
    }

    // Returns true when transitioning from active (1) to inactive (0).
    bool Release() noexcept {
        if (mCount == 0U) {
            return false;
        }
        return --mCount == 0U;
    }

    // Forces count to 0; returns true if previously active.
    bool Reset() noexcept {
        const bool wasActive = mCount != 0U;
        mCount = 0U;
        return wasActive;
    }

    [[nodiscard]] bool Active() const noexcept { return mCount != 0U; }
    [[nodiscard]] uint32_t Count() const noexcept { return mCount; }

  private:
    uint32_t mCount = 0U;
};

// Reads config/cpu_boost_load: on by default unless the file exists and starts
// with '0'.
inline bool ReadSwitchCpuBoostLoadConfig(const std::filesystem::path& configPath) {
    std::ifstream file(configPath);
    if (!file) {
        return true;
    }
    std::string text;
    std::getline(file, text);
    return text.empty() || text[0] != '0';
}

namespace Detail {

inline std::mutex& SwitchFastLoadMutex() noexcept {
    static std::mutex mutex;
    return mutex;
}

inline SwitchFastLoadBoostTracker& SwitchFastLoadTracker() noexcept {
    static SwitchFastLoadBoostTracker tracker;
    return tracker;
}

inline std::atomic<bool>& SwitchBootFastLoadHeld() noexcept {
    static std::atomic<bool> held{false};
    return held;
}

inline std::atomic<bool>& SwitchFastLoadActiveFlag() noexcept {
    static std::atomic<bool> active{false};
    return active;
}

inline std::atomic<uint64_t>& SwitchFastLoadReleaseGeneration() noexcept {
    static std::atomic<uint64_t> generation{0U};
    return generation;
}

} // namespace Detail

[[nodiscard]] inline bool IsSwitchFastLoadBoostActive() noexcept {
    return Detail::SwitchFastLoadActiveFlag().load(std::memory_order_acquire);
}

[[nodiscard]] inline uint64_t SwitchFastLoadReleaseCount() noexcept {
    return Detail::SwitchFastLoadReleaseGeneration().load(std::memory_order_acquire);
}

inline void AcquireSwitchFastLoadBoost() noexcept {
    std::scoped_lock lock(Detail::SwitchFastLoadMutex());
    if (Detail::SwitchFastLoadTracker().Acquire()) {
        Detail::SwitchFastLoadActiveFlag().store(true, std::memory_order_release);
#if defined(__SWITCH__)
        appletSetCpuBoostMode(ApmCpuBoostMode_FastLoad);
#endif
    }
}

inline void ReleaseSwitchFastLoadBoost() noexcept {
    std::scoped_lock lock(Detail::SwitchFastLoadMutex());
    if (Detail::SwitchFastLoadTracker().Release()) {
#if defined(__SWITCH__)
        appletSetCpuBoostMode(ApmCpuBoostMode_Normal);
#endif
        Detail::SwitchFastLoadActiveFlag().store(false, std::memory_order_release);
        Detail::SwitchFastLoadReleaseGeneration().fetch_add(1U, std::memory_order_release);
    }
}

// Re-asserts Horizon FastLoad strictly under SwitchFastLoadMutex ONLY while at
// least one lease is active (never racing ReleaseSwitchFastLoadBoost()). An APM
// performance-configuration change made while a lease is held drops the CPU
// back to the profile clock; calling this afterwards restores FastLoad.
inline bool ReassertSwitchFastLoadBoostIfHeld() noexcept {
    std::scoped_lock lock(Detail::SwitchFastLoadMutex());
    if (!Detail::SwitchFastLoadTracker().Active()) {
        return false;
    }
#if defined(__SWITCH__)
    (void)appletSetCpuBoostMode(ApmCpuBoostMode_FastLoad);
#endif
    return true;
}

inline void BeginSwitchBootFastLoad(bool enabled) noexcept {
    if (!enabled) {
        return;
    }
    if (!Detail::SwitchBootFastLoadHeld().exchange(true, std::memory_order_acq_rel)) {
        AcquireSwitchFastLoadBoost();
    }
}

inline void EndSwitchBootFastLoad() noexcept {
    if (!Detail::SwitchBootFastLoadHeld().load(std::memory_order_relaxed)) {
        return;
    }
    if (Detail::SwitchBootFastLoadHeld().exchange(false, std::memory_order_acq_rel)) {
        ReleaseSwitchFastLoadBoost();
    }
}

class ScopedSwitchFastLoadBoost {
  public:
    explicit ScopedSwitchFastLoadBoost(bool enabled = true) noexcept : mEnabled(enabled) {
        if (mEnabled) {
            AcquireSwitchFastLoadBoost();
        }
    }
    ~ScopedSwitchFastLoadBoost() noexcept {
        Release();
    }
    ScopedSwitchFastLoadBoost(const ScopedSwitchFastLoadBoost&) = delete;
    ScopedSwitchFastLoadBoost& operator=(const ScopedSwitchFastLoadBoost&) = delete;

    void Release() noexcept {
        if (mEnabled) {
            mEnabled = false;
            ReleaseSwitchFastLoadBoost();
        }
    }

  private:
    bool mEnabled = false;
};

class ScopedSwitchBootFastLoad {
  public:
    explicit ScopedSwitchBootFastLoad(bool enabled) noexcept {
        BeginSwitchBootFastLoad(enabled);
    }
    ~ScopedSwitchBootFastLoad() noexcept {
        EndSwitchBootFastLoad();
    }
    ScopedSwitchBootFastLoad(const ScopedSwitchBootFastLoad&) = delete;
    ScopedSwitchBootFastLoad& operator=(const ScopedSwitchBootFastLoad&) = delete;
};

} // namespace Sm3dlNativeGame
