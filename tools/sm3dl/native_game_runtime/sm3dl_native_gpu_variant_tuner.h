#pragma once

// Chooses between two ways of drawing the same picture, A (the plain way) and
// B (for example the depth-only pass first, config/depth_prepass = auto), by
// the GPU time the console measures for each picture. The two give the same
// picture; which one is faster depends on the scene and the hardware, and the
// laptop cannot time the console's GPU, so the console decides:
//
// - Idle: A, as long as the GPU time per picture stays low (its running mean
//   under EnterMs). Nothing is tried in light scenes.
// - Trial: the pictures alternate between A and B in blocks of BlockPictures
//   until each has TrialPictures measured pictures; B is chosen when its mean
//   is lower than A's by at least MinGain.
// - Hold: the chosen way for HoldPictures measured pictures, then Idle again
//   when the GPU time fell under ExitMs, or another Trial (the scene may have
//   changed), or a Check when the choice was clear (below).
//
// What a trial costs (console run 4, World 3-2: 20.8 ms per picture without
// the depth pass against 14.3 with it): its A blocks are slow pictures, so a
// trial is cut short once the difference is clear (EarlyPictures pictures of
// each, a difference of EarlyGain or more), a clear choice is held
// LongHoldFactor times longer, and while holding, a GPU time that drifts
// from the trial's by DriftRetrial or more (a new scene) starts the next
// trial early (after MinimumHoldPictures).
//
// A choice that was clear is not tried in full again when its hold ends: one
// block of the other way is drawn (Check, CheckPictures pictures) and compared
// with the chosen way's pictures around it. While the other way is still
// slower by ConfirmGain or more, the choice stands and its next hold is twice
// as long (up to MaximumHoldFactor times HoldPictures); otherwise a full
// trial follows. In a scene where one way is clearly faster this costs
// CheckPictures slow pictures per hold instead of EarlyPictures or more.
//
// The GPU times arrive two or three pictures after the pictures were drawn,
// each with the way it was drawn (the caller tags each picture), so a picture
// is never counted for the wrong way. Pure, for the host tests; render thread.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace Sm3dlNativeGame {

class GpuVariantTuner {
  public:
    struct Config {
        double EnterMs = 12.5;
        double ExitMs = 9.5;
        uint32_t BlockPictures = 4U;
        uint32_t TrialPictures = 24U;
        uint32_t HoldPictures = 1800U;
        double MinGain = 0.03;
        uint32_t EarlyPictures = 6U;
        double EarlyGain = 0.15;
        uint32_t LongHoldFactor = 3U;
        uint32_t MinimumHoldPictures = 600U;
        double DriftRetrial = 0.25;
        // Check (0 pictures: a full trial after every hold, as before
        // 2026-12-01).
        uint32_t CheckPictures = 4U; // at most 16
        double ConfirmGain = 0.075;
        uint32_t MaximumHoldFactor = 12U;
        // Safety guards (0 / false disables, preserving legacy unit-test defaults):
        // - TrialAbortRegressFraction: abort a trial early to Hold(A) once A has
        //   BlockPictures and B has >= 2 pictures if B is slower by this fraction,
        //   or symmetrically to Hold(B) once B has BlockPictures and A has >= 2
        //   pictures if A is slower by this fraction (prevents slow trial frames).
        // - HoldBSpikeMs: while holding an unproven B, if two consecutive frames
        //   spike at or above this GPU ms (and >= 1.25x hold baseline), revert
        //   immediately to plain A (Idle) instead of holding a hurting prepass.
        // - LockProvenB: once a Trial or Check proves B faster by at least
        //   ProvenBGain (relative) or ProvenBGainMs (absolute), lock Hold(B) for
        //   the rest of the stage (until mMeanMs drops under ExitMs or a scene
        //   transition clears the lock), skipping HoldBSpikeMs, drift retrials,
        //   and hold-expiry off-probes.
        // - ProbeOffMaxMeanMs: while holding B, never probe plain A (Trial/Check)
        //   when mMeanMs exceeds this threshold so heavy scenes do not miss frame
        //   budget during an off-probe.
        double TrialAbortRegressFraction = 0.0;
        double HoldBSpikeMs = 0.0;
        bool LockProvenB = false;
        double ProvenBGain = 0.10;
        double ProvenBGainMs = 1.5;
        double ProbeOffMaxMeanMs = 0.0;
        // Start in Hold(B) from frame 0 (e.g. fillrate-heavy docked scenes) so
        // cold-boot frames never suffer a burst of plain-A GPU overruns before
        // the first trial. After the initial hold (MinimumHoldPictures), the
        // tuner either returns to Idle (< ExitMs) or runs a real A vs B Trial.
        bool StartWithB = false;
    };
    enum class State : uint8_t { Idle, Trial, Hold, Check };

    GpuVariantTuner() = default;
    explicit GpuVariantTuner(const Config& config) : mConfig(config) {
        if (mConfig.StartWithB) {
            mState = State::Hold;
            mChosenB = true;
            mChoiceClear = false;
            mHoldTarget = std::min(mConfig.HoldPictures,
                                   std::max<uint32_t>(mConfig.MinimumHoldPictures, 1U));
            mHoldMeanMs = 0.0;
        }
    }

    // The way to draw the next picture (true = B). Called once per picture.
    [[nodiscard]] bool NextPicture() noexcept {
        ++mPictures;
        switch (mState) {
        case State::Idle:
            return false;
        case State::Trial:
            return ((mPictures / mConfig.BlockPictures) % 2U) == 1U;
        case State::Hold:
            return mChosenB;
        case State::Check:
            // One block of the other way, then the chosen way while the
            // block's times come back.
            if (mCheckIssued < mConfig.CheckPictures) {
                ++mCheckIssued;
                return !mChosenB;
            }
            return mChosenB;
        }
        return false;
    }

    // Returns the held variant without advancing Trial/Check blocks (used while
    // GPU timing observations are suppressed on menus / World Map).
    [[nodiscard]] bool HeldVariant() const noexcept {
        return mState == State::Hold ? mChosenB : false;
    }

    // The measured GPU time of a picture drawn the way `usedB` says.
    void Observe(bool usedB, double gpuMs) noexcept {
        if (!(gpuMs > 0.0) || gpuMs > 1000.0) return;
        constexpr double kKeep = 0.95;
        mMeanMs = mHaveMean ? kKeep * mMeanMs + (1.0 - kKeep) * gpuMs : gpuMs;
        mHaveMean = true;
        switch (mState) {
        case State::Idle:
            if (!usedB) {
                if (gpuMs >= mConfig.EnterMs) {
                    ++mOverBudgetStreak;
                } else {
                    mOverBudgetStreak = 0U;
                }
                if (mMeanMs > mConfig.EnterMs || mOverBudgetStreak >= 2U) {
                    StartTrial();
                }
            }
            break;
        case State::Trial:
            if (usedB) {
                mSumB += gpuMs;
                ++mCountB;
            } else {
                mSumA += gpuMs;
                ++mCountA;
            }
            if (mCountB == 0U && mCountA >= mConfig.TrialPictures * 2U) {
                // Variant B produced zero eligible pictures across a full trial
                // window (e.g. scenes with no prepass-eligible draws): settle on
                // A cleanly instead of toggling Trial blocks indefinitely.
                const double meanA = mSumA / static_cast<double>(mCountA);
                mLastMeanA = meanA;
                mLastMeanB = 0.0;
                mChosenB = false;
                mChoiceClear = false;
                mProvenB = false;
                mHoldTarget = mConfig.HoldPictures;
                mHoldMeanMs = meanA;
                mState = State::Hold;
                mHeld = 0U;
                ++mTrials;
                break;
            }
            if (mConfig.TrialAbortRegressFraction > 0.0 &&
                mCountA >= mConfig.BlockPictures && mCountB >= 2U) {
                const double meanA = mSumA / static_cast<double>(mCountA);
                const double meanB = mSumB / static_cast<double>(mCountB);
                if (meanB >= meanA * (1.0 + mConfig.TrialAbortRegressFraction)) {
                    mLastMeanA = meanA;
                    mLastMeanB = meanB;
                    mChosenB = false;
                    mChoiceClear = true;
                    mProvenB = false;
                    mHoldTarget = mConfig.HoldPictures * mConfig.LongHoldFactor;
                    mHoldMeanMs = meanA;
                    mState = State::Hold;
                    mHeld = 0U;
                    ++mTrials;
                    break;
                }
            }
            if (mConfig.TrialAbortRegressFraction > 0.0 &&
                mCountB >= mConfig.BlockPictures && mCountA >= 2U) {
                const double meanA = mSumA / static_cast<double>(mCountA);
                const double meanB = mSumB / static_cast<double>(mCountB);
                if (meanA >= meanB * (1.0 + mConfig.TrialAbortRegressFraction)) {
                    mLastMeanA = meanA;
                    mLastMeanB = meanB;
                    mChosenB = true;
                    mChoiceClear = true;
                    mProvenB = mConfig.LockProvenB && IsProvenBWin(meanA, meanB);
                    mHoldTarget = mConfig.HoldPictures * mConfig.LongHoldFactor;
                    mHoldMeanMs = meanB;
                    mState = State::Hold;
                    mHeld = 0U;
                    ++mTrials;
                    ++mChoicesB;
                    break;
                }
            }
            if (mCountA >= mConfig.EarlyPictures && mCountB >= mConfig.EarlyPictures) {
                const double meanA = mSumA / static_cast<double>(mCountA);
                const double meanB = mSumB / static_cast<double>(mCountB);
                const bool full = mCountA >= mConfig.TrialPictures && mCountB >= mConfig.TrialPictures;
                const bool clear = std::abs(meanA - meanB) >= mConfig.EarlyGain * std::max(meanA, meanB);
                if (full || clear) {
                    mLastMeanA = meanA;
                    mLastMeanB = meanB;
                    mChosenB = mLastMeanB < mLastMeanA * (1.0 - mConfig.MinGain);
                    mProvenB = mChosenB && mConfig.LockProvenB && IsProvenBWin(meanA, meanB);
                    mHoldTarget = mConfig.HoldPictures;
                    mChoiceClear = clear || mProvenB;
                    if (mChoiceClear) mHoldTarget *= mConfig.LongHoldFactor;
                    mHoldMeanMs = mChosenB ? meanB : meanA;
                    mState = State::Hold;
                    mHeld = 0U;
                    ++mTrials;
                    if (mChosenB) ++mChoicesB;
                }
            }
            break;
        case State::Hold: {
            if (usedB != mChosenB) break; // a late result of the trial
            ++mHeld;
            if (mChosenB && mHoldMeanMs <= 0.0 && mHeld == 12U && mHaveMean) {
                mHoldMeanMs = mMeanMs;
            }
            const bool holdBProtected = mChosenB && mConfig.LockProvenB && mProvenB;
            const bool blockProbeOff =
                mChosenB && (holdBProtected ||
                             (mConfig.ProbeOffMaxMeanMs > 0.0 && mMeanMs > mConfig.ProbeOffMaxMeanMs));
            if (!mChosenB && mHeld >= 24U && gpuMs >= mConfig.EnterMs &&
                (mLastMeanA <= 0.0 || gpuMs >= mLastMeanA * 1.15)) {
                if (++mOverBudgetStreak >= 2U) {
                    StartTrial();
                    break;
                }
            } else if (mChosenB && !holdBProtected && mConfig.HoldBSpikeMs > 0.0 && mHeld >= 24U &&
                       gpuMs >= mConfig.HoldBSpikeMs &&
                       (mHoldMeanMs <= 0.0 || gpuMs >= mHoldMeanMs * 1.25)) {
                if (++mOverBudgetStreak >= 2U) {
                    mState = State::Idle;
                    mChosenB = false;
                    mProvenB = false;
                    mHeld = 0U;
                    mOverBudgetStreak = 0U;
                    break;
                }
            } else {
                mOverBudgetStreak = 0U;
            }
            if (mHeld >= mConfig.MinimumHoldPictures && mHoldMeanMs > 0.0 &&
                mMeanMs > mConfig.ExitMs && !blockProbeOff) {
                const bool driftedSlower =
                    mMeanMs >= mHoldMeanMs * (1.0 + mConfig.DriftRetrial);
                // Only re-probe on a faster-GPU drift when B (prepass) is active
                // and GPU time is still heavy enough to matter; panning from an
                // 11 ms angle to a light 8 ms angle must not start a mid-scene
                // 120-picture prepass oscillation trial.
                const bool driftedFasterHeavyB =
                    mChosenB && mMeanMs > mConfig.EnterMs + 1.5 &&
                    mMeanMs <= mHoldMeanMs * (1.0 - mConfig.DriftRetrial);
                if (driftedSlower || driftedFasterHeavyB) {
                    StartTrial();
                    break;
                }
            }
            if (mHeld >= mHoldTarget) {
                if (mMeanMs < mConfig.ExitMs) {
                    mState = State::Idle;
                    mChosenB = false;
                    mProvenB = false;
                } else if (blockProbeOff) {
                    mHeld = 0U;
                    mHoldMeanMs = mMeanMs;
                } else if (mChoiceClear && mConfig.CheckPictures != 0U) {
                    mState = State::Check;
                    mCheckIssued = 0U;
                    mCheckBaseMs = mMeanMs; // the chosen way's running mean, before the block
                    mCheckOtherCount = mCheckChosenCount = 0U;
                } else {
                    StartTrial();
                }
            }
            break;
        }
        case State::Check: {
            // The block's pictures and the chosen way's pictures around it,
            // compared by their medians: one hitch among four pictures (a
            // texture load as a new area comes in) must not decide.
            const bool other = usedB != mChosenB;
            auto& samples = other ? mCheckOther : mCheckChosen;
            uint32_t& count = other ? mCheckOtherCount : mCheckChosenCount;
            if (count < kCheckSamples) samples[count] = gpuMs;
            ++count;
            if (other && mCheckOtherCount > mConfig.CheckPictures) {
                // More pictures of the other way than the block has: they were
                // not drawn the way they were asked for (a scene without
                // anything for the pass, another switch turning it). A full
                // trial sorts it out.
                StartTrial();
                break;
            }
            if (mCheckOtherCount < mConfig.CheckPictures || mCheckChosenCount < mConfig.CheckPictures) {
                // The block's times never came back (pictures without a GPU
                // time, a block that was not drawn): a full trial rather than
                // holding for ever.
                if (mCheckChosenCount >= 16U * mConfig.CheckPictures) StartTrial();
                break;
            }
            const double chosenMean = Median(mCheckChosen, std::min(mCheckChosenCount, kCheckSamples));
            const double otherMean = Median(mCheckOther, std::min(mCheckOtherCount, kCheckSamples));
            ++mChecks;
            if (otherMean >= chosenMean * (1.0 + mConfig.ConfirmGain)) {
                // Still clearly the faster way: held again, twice as long.
                ++mChecksConfirmed;
                (mChosenB ? mLastMeanB : mLastMeanA) = chosenMean;
                (mChosenB ? mLastMeanA : mLastMeanB) = otherMean;
                if (mChosenB && mConfig.LockProvenB && IsProvenBWin(otherMean, chosenMean)) {
                    mProvenB = true;
                }
                // The drift rule compares with the running mean as it was
                // before the block (the block's own pictures raise it for a
                // while, and four pictures are a narrow sample).
                mHoldMeanMs = mCheckBaseMs > 0.0 ? mCheckBaseMs : chosenMean;
                const uint64_t longest = static_cast<uint64_t>(mConfig.HoldPictures) * mConfig.MaximumHoldFactor;
                mHoldTarget = static_cast<uint32_t>(std::min<uint64_t>(static_cast<uint64_t>(mHoldTarget) * 2U,
                                                                      std::max<uint64_t>(longest, mHoldTarget)));
                mState = State::Hold;
                mHeld = 0U;
            } else {
                StartTrial();
            }
            break;
        }
        }
    }

    // Resets a stale Hold(off) or Check when entering a new stage only when
    // GPU time is already near or above EnterMs; light/medium stages (e.g.
    // seamless 9-11 ms overworld tiles) keep their Hold(off) instead of
    // re-entering prepass trials on every tile boundary. Keeps Hold(on) active
    // across heavy stage transitions so already-protected scenes never drop frames,
    // while clearing the prior stage's ProvenB lock so a new stage can re-evaluate
    // if its workload changes.
    void NotifySceneTransition() noexcept {
        mOverBudgetStreak = 0U;
        mProvenB = false;
        if (mState == State::Check ||
            (mState == State::Hold && !mChosenB && (!mHaveMean || mMeanMs >= mConfig.EnterMs))) {
            mState = State::Idle;
            mChosenB = false;
            mHeld = 0U;
            mHaveMean = false;
            mMeanMs = 0.0;
        }
    }

    // Applies dock-mode threshold changes (handheld <-> docked) and clears any
    // prior hold (including a long Hold(off)) so the new mode's fill/vertex
    // balance runs a clean trial without waiting 1,800 pictures.
    void NotifyDockModeChange(const Config& newConfig) noexcept {
        mConfig = newConfig;
        mOverBudgetStreak = 0U;
        mProvenB = false;
        mChoiceClear = false;
        mHeld = 0U;
        mHaveMean = false;
        mMeanMs = 0.0;
        mSumA = mSumB = 0.0;
        mCountA = mCountB = 0U;
        mCheckOtherCount = mCheckChosenCount = mCheckIssued = 0U;
        if (mConfig.StartWithB) {
            mState = State::Hold;
            mChosenB = true;
            mHoldTarget = std::min(mConfig.HoldPictures,
                                   std::max<uint32_t>(mConfig.MinimumHoldPictures, 1U));
            mHoldMeanMs = 0.0;
        } else {
            mState = State::Idle;
            mChosenB = false;
            mHoldTarget = mConfig.HoldPictures;
            mHoldMeanMs = 0.0;
        }
    }

    [[nodiscard]] const Config& ActiveConfig() const noexcept { return mConfig; }
    [[nodiscard]] State CurrentState() const noexcept { return mState; }
    [[nodiscard]] bool InTrialOrCheck() const noexcept {
        return mState == State::Trial || mState == State::Check;
    }
    [[nodiscard]] bool ChosenB() const noexcept { return mChosenB; }
    [[nodiscard]] bool ProvenB() const noexcept { return mProvenB; }
    [[nodiscard]] uint64_t Trials() const noexcept { return mTrials; }
    [[nodiscard]] uint64_t ChoicesB() const noexcept { return mChoicesB; }
    // Checks made at the end of a hold, and those that kept the choice.
    [[nodiscard]] uint64_t Checks() const noexcept { return mChecks; }
    [[nodiscard]] uint64_t ChecksConfirmed() const noexcept { return mChecksConfirmed; }
    [[nodiscard]] double LastMeanA() const noexcept { return mLastMeanA; }
    [[nodiscard]] double LastMeanB() const noexcept { return mLastMeanB; }
    [[nodiscard]] double MeanMs() const noexcept { return mMeanMs; }

  private:
    static constexpr uint32_t kCheckSamples = 16U;
    // Median of the first `count` values (count >= 1); the mean of the two
    // middle ones for an even count.
    [[nodiscard]] static double Median(std::array<double, kCheckSamples> values, uint32_t count) noexcept {
        std::sort(values.begin(), values.begin() + count);
        return (count & 1U) != 0U ? values[count / 2U] : 0.5 * (values[count / 2U - 1U] + values[count / 2U]);
    }
    [[nodiscard]] bool IsProvenBWin(double meanA, double meanB) const noexcept {
        if (!(meanA > meanB)) {
            return false;
        }
        const bool msWin = mConfig.ProvenBGainMs > 0.0 && (meanA - meanB) >= mConfig.ProvenBGainMs;
        const bool relWin = mConfig.ProvenBGain > 0.0 && meanB <= meanA * (1.0 - mConfig.ProvenBGain);
        return msWin || relWin;
    }
    void StartTrial() noexcept {
        mState = State::Trial;
        mSumA = mSumB = 0.0;
        mCountA = mCountB = 0U;
        mOverBudgetStreak = 0U;
        mProvenB = false;
    }

    Config mConfig{};
    State mState = State::Idle;
    uint64_t mPictures = 0U;
    double mMeanMs = 0.0;
    bool mHaveMean = false;
    double mSumA = 0.0;
    double mSumB = 0.0;
    uint32_t mCountA = 0U;
    uint32_t mCountB = 0U;
    bool mChosenB = false;
    bool mProvenB = false;
    uint32_t mHeld = 0U;
    uint32_t mHoldTarget = 1800U;
    double mHoldMeanMs = 0.0;
    uint64_t mTrials = 0U;
    uint64_t mChoicesB = 0U;
    bool mChoiceClear = false;
    double mCheckBaseMs = 0.0;
    std::array<double, kCheckSamples> mCheckOther{};
    std::array<double, kCheckSamples> mCheckChosen{};
    uint32_t mCheckOtherCount = 0U;
    uint32_t mCheckChosenCount = 0U;
    uint32_t mCheckIssued = 0U;
    uint64_t mChecks = 0U;
    uint64_t mChecksConfirmed = 0U;
    double mLastMeanA = 0.0;
    double mLastMeanB = 0.0;
    uint32_t mOverBudgetStreak = 0U;
};

// Builds the shipping dock-aware auto depth-prepass tuner config:
//   - Handheld: EnterMs = 10.5 ms, MinGain = 0.04 (4% win = >= 0.42 ms at 10.5 ms)
//   - Docked:   EnterMs = 9.5 ms,  MinGain = 0.04 (4% win required, higher fill share)
[[nodiscard]] inline GpuVariantTuner::Config MakeDepthPrepassTunerConfig(
    bool docked, bool startWithB = false) noexcept {
    GpuVariantTuner::Config cfg;
    cfg.EnterMs = docked ? 9.5 : 10.5;
    cfg.MinGain = 0.04;
    cfg.TrialPictures = 12U;
    cfg.TrialAbortRegressFraction = 0.12;
    cfg.HoldBSpikeMs = 14.5;
    cfg.LockProvenB = true;
    cfg.ProvenBGain = 0.10;
    cfg.ProvenBGainMs = 1.5;
    cfg.ProbeOffMaxMeanMs = 10.5;
    cfg.StartWithB = startWithB;
    return cfg;
}

} // namespace Sm3dlNativeGame
