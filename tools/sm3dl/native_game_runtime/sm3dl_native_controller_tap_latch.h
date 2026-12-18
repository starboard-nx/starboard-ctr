#pragma once

// Controller tap and release latch (enabled by default on desktop unless
// config/controller_tap_latch starts with '0' or SM3DL_INPUT_TAP_LATCH=0).
// SDL reports each button press, release, and trigger crossing as an event
// when it updates the controller. An event watch records both press and
// release edges here so StepButtonEdgeLatch never drops a brief tap or a
// rapid button mash (1 -> 0 -> 1) between polls. Buttons are numbered as
// ThreeDsRecomp::Input::GamepadButton (0-14 = SDL's controller buttons,
// 15 and 16 = the left and right triggers). Watchers run in the thread that
// produced the event, so the state is atomic.

#include <atomic>
#include <cstdint>

namespace Sm3dlNativeGame {

class ControllerTapLatch {
  public:
    static constexpr int kButtonCount = 15;
    static constexpr int kLeftTrigger = 15;
    static constexpr int kRightTrigger = 16;

    // The controller whose events count (SDL instance id; negative: none).
    void SetController(int32_t instanceId, int16_t triggerThreshold) noexcept {
        const int32_t previous =
            mInstance.exchange(instanceId, std::memory_order_relaxed);
        mTriggerThreshold.store(triggerThreshold, std::memory_order_relaxed);
        if (previous != instanceId) {
            mMask.store(0U, std::memory_order_relaxed);
            mReleaseMask.store(0U, std::memory_order_relaxed);
            mTriggerHeldMask.store(0U, std::memory_order_relaxed);
        }
    }

    // SDL_CONTROLLERBUTTONDOWN.
    void ObserveButtonDown(int32_t instanceId, int button) noexcept {
        if (!Counts(instanceId) || button < 0 || button >= kButtonCount) return;
        mMask.fetch_or(uint32_t{1} << static_cast<unsigned>(button), std::memory_order_relaxed);
    }

    // SDL_CONTROLLERBUTTONUP.
    void ObserveButtonUp(int32_t instanceId, int button) noexcept {
        if (!Counts(instanceId) || button < 0 || button >= kButtonCount) return;
        mReleaseMask.fetch_or(uint32_t{1} << static_cast<unsigned>(button), std::memory_order_relaxed);
    }

    // SDL_CONTROLLERAXISMOTION of a trigger.
    void ObserveTrigger(int32_t instanceId, bool left, int16_t value) noexcept {
        if (!Counts(instanceId)) return;
        const int bit = left ? kLeftTrigger : kRightTrigger;
        const uint32_t bitMask = uint32_t{1} << static_cast<unsigned>(bit);
        if (value > mTriggerThreshold.load(std::memory_order_relaxed)) {
            mTriggerHeldMask.fetch_or(bitMask, std::memory_order_relaxed);
            mMask.fetch_or(bitMask, std::memory_order_relaxed);
        } else {
            const uint32_t prev =
                mTriggerHeldMask.fetch_and(~bitMask, std::memory_order_relaxed);
            if ((prev & bitMask) != 0U) {
                mReleaseMask.fetch_or(bitMask, std::memory_order_relaxed);
            }
        }
    }

    // The presses recorded since the last Take; Take also clears them.
    [[nodiscard]] uint32_t Peek() const noexcept { return mMask.load(std::memory_order_relaxed); }
    [[nodiscard]] uint32_t Take() noexcept { return mMask.exchange(0U, std::memory_order_relaxed); }

    // The releases recorded since the last TakeReleases; TakeReleases also clears them.
    [[nodiscard]] uint32_t PeekReleases() const noexcept {
        return mReleaseMask.load(std::memory_order_relaxed);
    }
    [[nodiscard]] uint32_t TakeReleases() noexcept {
        return mReleaseMask.exchange(0U, std::memory_order_relaxed);
    }

    void Reset() noexcept {
        mMask.store(0U, std::memory_order_relaxed);
        mReleaseMask.store(0U, std::memory_order_relaxed);
        mTriggerHeldMask.store(0U, std::memory_order_relaxed);
    }

    [[nodiscard]] static bool Has(uint32_t mask, int button) noexcept {
        return button >= 0 && button <= kRightTrigger &&
               (mask & (uint32_t{1} << static_cast<unsigned>(button))) != 0U;
    }

  private:
    [[nodiscard]] bool Counts(int32_t instanceId) const noexcept {
        const int32_t selected = mInstance.load(std::memory_order_relaxed);
        return selected >= 0 && instanceId == selected;
    }

    std::atomic<uint32_t> mMask{0U};
    std::atomic<uint32_t> mReleaseMask{0U};
    std::atomic<uint32_t> mTriggerHeldMask{0U};
    std::atomic<int32_t> mInstance{-1};
    std::atomic<int16_t> mTriggerThreshold{0};
};

} // namespace Sm3dlNativeGame
