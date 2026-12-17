#pragma once

// Late controller read across presentation cadences (config/input_frame_delay;
// the comparison cycle's "framedelay" and the settings menu turn it).
//
// With frame pacing the game thread reads the controller, runs a pass, and
// blocks at the frame-ending submit until the render thread has presented the
// prior pass. Whatever time the pass leaves before that point is time the
// input waits for nothing. Reading the controller later by a conservative
// fraction of recent slack reduces latency without changing display cadence.
//
// Four independent cadence buckets track their own sliding windows so switching
// between paired presents, single-present step/non-step passes, and native 30
// FPS passes does not wipe out learned slack:
// - Pair:          paired 60 Hz presentation (capped at kCapMs = 12 ms)
// - SingleStep:    single-present game-step pass (capped at kSingleStepCapMs = 5 ms)
// - SingleNonStep: single-present non-step pass (capped at kCapMs = 12 ms)
// - Native30:      native 30 FPS cadence (capped at kCapMs = 12 ms)
//
// Each bucket measures slack as submitWaitMs + appliedDelayMs (so applied delay
// does not feed back into the measurement). The delay before the next read in
// that bucket is the smallest slack of its last kWindow passes minus kMarginMs,
// clamped to the bucket cap. A pass whose wait is under kNearMissMs triggers an
// independent kCooldownPasses backoff on that bucket alone.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace Sm3dlNativeGame {

class InputFrameDelay {
  public:
    enum class CadenceBucket : uint8_t {
        Pair = 0,
        SingleStep = 1,
        SingleNonStep = 2,
        Native30 = 3,
    };

    static constexpr size_t kBucketCount = 4U;
    static constexpr size_t kWindow = 32U;
    static constexpr double kMarginMs = 3.0;
    static constexpr double kCapMs = 12.0;
    static constexpr double kSingleStepCapMs = 5.0;
    static constexpr double kNearMissMs = 1.0;
    static constexpr uint32_t kCooldownPasses = 60U;

    [[nodiscard]] static constexpr double CapMsForBucket(CadenceBucket bucket) noexcept {
        return bucket == CadenceBucket::SingleStep ? kSingleStepCapMs : kCapMs;
    }

    // After the frame-ending submit of a pass in the specified cadence bucket.
    void Observe(CadenceBucket bucket, double submitWaitMs,
                 double appliedDelayMs = 0.0) noexcept {
        BucketState& state = mBuckets[BucketIndex(bucket)];
        if (!std::isfinite(submitWaitMs) || submitWaitMs < kNearMissMs) {
            state.Cooldown = kCooldownPasses;
            state.Count = 0U;
            return;
        }
        if (state.Cooldown > 0U) --state.Cooldown;
        const double wait = std::max(0.0, submitWaitMs);
        const double applied =
            (std::isfinite(appliedDelayMs) && appliedDelayMs > 0.0)
                ? appliedDelayMs
                : 0.0;
        state.Slack[state.Next] = wait + applied;
        state.Next = (state.Next + 1U) % kWindow;
        state.Count = std::min(state.Count + 1U, kWindow);
    }

    // Overload matching Observe(submitWaitMs, bucket[, appliedDelayMs]).
    void Observe(double submitWaitMs, CadenceBucket bucket,
                 double appliedDelayMs = 0.0) noexcept {
        Observe(bucket, submitWaitMs, appliedDelayMs);
    }

    // Backwards-compatible Pair-only overload: pairPass == true observes
    // CadenceBucket::Pair; pairPass == false resets the Pair bucket window.
    void Observe(bool pairPass, double submitWaitMs,
                 double appliedDelayMs = 0.0) noexcept {
        if (!pairPass) {
            mBuckets[BucketIndex(CadenceBucket::Pair)].Count = 0U;
            return;
        }
        Observe(CadenceBucket::Pair, submitWaitMs, appliedDelayMs);
    }

    // Backwards-compatible overload matching Observe(submitWaitMs, pairPass[, appliedDelayMs]).
    void Observe(double submitWaitMs, bool pairPass,
                 double appliedDelayMs = 0.0) noexcept {
        Observe(pairPass, submitWaitMs, appliedDelayMs);
    }

    // Before the controller read of the next pass in the given bucket: ms to wait.
    [[nodiscard]] double DelayMs(CadenceBucket bucket) const noexcept {
        const BucketState& state = mBuckets[BucketIndex(bucket)];
        if (state.Cooldown > 0U || state.Count < kWindow) return 0.0;
        double smallest = state.Slack[0];
        for (size_t index = 1U; index < kWindow; ++index) {
            smallest = std::min(smallest, state.Slack[index]);
        }
        return std::clamp(smallest - kMarginMs, 0.0, CapMsForBucket(bucket));
    }

    // Backwards-compatible query (defaults to CadenceBucket::Pair).
    [[nodiscard]] double NextDelayMs(CadenceBucket bucket = CadenceBucket::Pair) const noexcept {
        return DelayMs(bucket);
    }

    // Clears all cadence buckets (e.g. on focus resume or presentation mode switch).
    void Reset() noexcept {
        for (auto& state : mBuckets) {
            state = {};
        }
    }

    // Clears a single cadence bucket.
    void Reset(CadenceBucket bucket) noexcept {
        mBuckets[BucketIndex(bucket)] = {};
    }

  private:
    struct BucketState {
        std::array<double, kWindow> Slack{};
        size_t Next = 0U;
        size_t Count = 0U;
        uint32_t Cooldown = 0U;
    };

    [[nodiscard]] static constexpr size_t BucketIndex(CadenceBucket bucket) noexcept {
        const size_t idx = static_cast<size_t>(bucket);
        return idx < kBucketCount ? idx : 0U;
    }

    std::array<BucketState, kBucketCount> mBuckets{};
};

} // namespace Sm3dlNativeGame
