#pragma once

#include <cstdint>
#include <string>
#include <string_view>

#include "sm3dl_gameplay_time.h"
#include "sm3dl_native_cadence_governor.h"

namespace sm3dl::recomp::a32 {
class MemoryBus;
}

namespace Sm3dlNativeGame {

// GameState update interception point used by the temporary A32 adapter.
inline constexpr uint32_t kSm3dlGameStateUpdateEntry = 0x00417014U;
// Authoritative timing state recovered from GameState_Init (0x00416F60) and
// its store at 0x00417000. SkelAnime, Actor and Math helpers read this state.
inline constexpr uint32_t kSm3dlTimeStatePointerAddress = 0x0051B2F4U;
inline constexpr uint32_t kSm3dlTimeStateUpdateRateOffset = 0x110U;
// Frame limiter commit block in the native presentation root at 0x003FD27C.
inline constexpr uint32_t kSm3dlFramePacingBeginEntry = 0x003FD27CU;
inline constexpr uint32_t kSm3dlFramePacingDecisionEntry = 0x003FD3A8U;
inline constexpr uint32_t kSm3dlFramePacingCommitEntry = 0x003FD3B8U;
inline constexpr uint32_t kSm3dlFramePacingMaximumIntervalOffset = 0x84U;
inline constexpr uint32_t kSm3dlFramePacingIntervalOffset = 0x88U;
inline constexpr uint32_t kSm3dlFramePacingDeadlineOffset = 0x8CU;
inline constexpr uint32_t kSm3dlVsyncCounterAddress = 0x0054CC3CU;
inline constexpr uint32_t kSm3dlOriginalSimulationRateHz = 30U;
inline constexpr int16_t kSm3dlOriginalUpdateRate = 2;
inline constexpr uint32_t kSm3dlNativeTimeUnitsPerSecond =
    kSm3dlOriginalSimulationRateHz * kSm3dlOriginalUpdateRate;
// Guest refreshes advance at kSm3dlNativeTimeUnitsPerSecond (60 Hz) and the
// game steps once every two of them. The Switch presents at 30 Hz, so a cap
// of one refresh per presentation fed the game 30 refreshes a second and ran
// it at half speed on the console (slow motion; Eden hid it). Two per
// presentation keep real time at 30 Hz presentation.
// Four per presentation was tried on the Switch: with the render worker
// drawing costs the game thread almost nothing, so the console still ran the
// same ~43 refreshes/s, only grouped four to a picture (~11 fps instead of
// ~21 at the same game speed).
inline constexpr uint32_t kMaximumGuestRefreshesPerPresentation = 2U;
inline constexpr uint32_t kMaximumDeferredGuestRefreshes = 8U;

enum class GameplayTimingMode : uint8_t {
    Native30Interpolated,
    Native30NoInterpolation,
    Enhanced60,
};

const char* GameplayTimingModeName(GameplayTimingMode mode) noexcept;
bool ParseGameplayTimingMode(std::string_view value,
                             GameplayTimingMode* mode) noexcept;

struct NativeFrameRateContract {
    GameplayTimingMode Mode = GameplayTimingMode::Native30Interpolated;
    uint32_t SimulationRateHz = kSm3dlOriginalSimulationRateHz;
    uint32_t PresentationRateHz = 60U;
    bool PresentationRateUnlimited = false;
    double StepSeconds = 1.0 / kSm3dlOriginalSimulationRateHz;
    double NativeUpdateRate = kSm3dlOriginalUpdateRate;
    double NativeStepScale = 1.0;
    double LogicalFrameDelta = 1.0;
    int16_t A32UpdateRate = kSm3dlOriginalUpdateRate;
    bool A32UpdateRateExact = true;
    bool VisualInterpolationAllowed = true;
};

NativeFrameRateContract
ResolveNativeFrameRateContract(GameplayTimingMode mode,
                               uint32_t presentationRateHz);

// Compatibility resolver for existing launch scripts. Product-facing
// configuration is restricted to the semantic modes above.
NativeFrameRateContract
ResolveNativeFrameRateContract(uint32_t simulationRateHz,
                               uint32_t presentationRateHz);

bool ShouldUseNativeVisualInterpolation(
    const NativeFrameRateContract& contract,
    bool interpolationRequested) noexcept;

struct NativeGuestClockDeadlineResolution {
    uint64_t AdvanceTicks = 0;
    uint64_t OvershootTicks = 0;
};

// Resolves a display deadline without ever moving the guest clock backwards.
// A positive overshoot means the caller must deliver the overdue display event
// at the current tick and let subsequent deadlines catch up.
NativeGuestClockDeadlineResolution
ResolveNativeGuestClockDeadline(uint64_t currentTicks,
                                uint64_t deadlineTicks) noexcept;

struct NativeGameplayClockState {
    uint64_t SimulationTick = 0;
    double PreviousLogicalFrame = 0.0;
    double CurrentLogicalFrame = 0.0;
};

using Sm3dlTimeContext = sm3dl::gameplay::TimeContext;

class NativeGameplayClock {
  public:
    explicit NativeGameplayClock(NativeFrameRateContract contract);

    const Sm3dlTimeContext& Advance();
    void Reset();
    bool Restore(const NativeGameplayClockState& state,
                 std::string* error = nullptr);

    const Sm3dlTimeContext& Context() const;
    NativeGameplayClockState CaptureState() const;

  private:
    void ResolveContext();

    NativeFrameRateContract mContract;
    NativeGameplayClockState mState;
    Sm3dlTimeContext mContext;
};

// Visual interpolation intentionally presents one logical frame behind the
// simulation. A newly completed frame therefore starts its transition at
// zero; repeated presentation frames advance through that transition.
float ResolveDelayedVisualSampleAlpha(bool selectedNewVisualFrame,
                                      float schedulerInterpolationAlpha);

struct NativeVisualSampleCadenceStats {
    uint64_t NewSourceFrames = 0;
    uint64_t RepeatedSamples = 0;
    uint64_t ClampedRepeatedSamples = 0;
    uint8_t SampleOrdinal = 0;
};

// Fixed x2/x3 modes are ordinal contracts: each native transition receives
// exactly two or three presentation samples. Wall-clock phase remains the
// authority only for adaptive/uncapped presentation.
class NativeVisualSampleCadence {
  public:
    explicit NativeVisualSampleCadence(uint8_t fixedSampleMultiplier = 0U);

    void Configure(uint8_t fixedSampleMultiplier) noexcept;
    float Resolve(bool selectedNewVisualFrame,
                  float schedulerInterpolationAlpha) noexcept;
    void Reset() noexcept;

    [[nodiscard]] uint8_t FixedSampleMultiplier() const noexcept;
    [[nodiscard]] const NativeVisualSampleCadenceStats& Stats() const noexcept;

  private:
    uint8_t mFixedSampleMultiplier = 0U;
    bool mHasSourceFrame = false;
    NativeVisualSampleCadenceStats mStats;
};

struct NativePresentationStep {
    uint32_t GuestRefreshesDue = 0;
    uint32_t DeferredGuestRefreshes = 0;
    uint32_t DroppedGuestRefreshes = 0;
    double GuestRefreshPhase = 0.0;
    double VisualSamplePhase = 0.0;
    double InterpolationAlpha = 0.0;
};

struct NativePresentationSchedulerStats {
    uint64_t PresentationFrames = 0;
    uint64_t GuestRefreshes = 0;
    uint64_t DeferredGuestRefreshObservations = 0;
    uint64_t DroppedGuestRefreshes = 0;
    uint64_t BatchedPresentationFrames = 0;
    uint32_t MaximumGuestRefreshBatch = 0;
    uint32_t MaximumDeferredGuestRefreshes = 0;
};

struct NativePresentationSchedulerState {
    double GuestRefreshPhase = 0.0;
    double VisualSamplePhase = 0.0;
    bool Started = false;
};

enum class NativeSimulationCatchUpPolicy : uint8_t {
    DropExcess,
    PreserveBoundedDebt,
};

// Separates host presentation from the CTR 60 Hz display clock. Additional
// host frames cannot advance guest gameplay, audio or physics. A 30 Hz host
// frame may execute two complete CTR refreshes; longer catch-up is discarded
// so a slow frame cannot create an unbounded recovery loop.
class NativePresentationScheduler {
  public:
    explicit NativePresentationScheduler(
        uint32_t visualSampleRateHz = kSm3dlNativeTimeUnitsPerSecond,
        NativeSimulationCatchUpPolicy catchUpPolicy =
            NativeSimulationCatchUpPolicy::DropExcess,
        uint32_t maxGuestRefreshesPerPresentation =
            kMaximumGuestRefreshesPerPresentation);

    NativePresentationStep Advance(double elapsedSeconds);
    // config/fps60_mode (sm3dl_native_cadence_governor.h): the refreshes of
    // this host frame are chosen by `plan` from the owed phase (one per host
    // frame at 60 with a refresh of debt, or two at the locked 30) instead
    // of every owed refresh up to two.
    using RefreshPlanner =
        NativeCadenceRefreshDecision (*)(const NativeCadenceRefreshPlan&) noexcept;
    NativePresentationStep AdvancePlanned(double elapsedSeconds,
                                          RefreshPlanner plan);
    NativePresentationStep AdvanceWithDecision(double elapsedSeconds,
                                               NativeCadenceRefreshDecision decision);
    void Reset();
    bool Restore(const NativePresentationSchedulerState& state,
                 std::string* error = nullptr);
    NativePresentationSchedulerState CaptureState() const noexcept;

    const NativePresentationSchedulerStats& Stats() const;

  private:
    NativePresentationSchedulerStats mStats;
    uint32_t mVisualSampleRateHz = kSm3dlNativeTimeUnitsPerSecond;
    NativeSimulationCatchUpPolicy mCatchUpPolicy =
        NativeSimulationCatchUpPolicy::DropExcess;
    uint32_t mMaxGuestRefreshesPerPresentation =
        kMaximumGuestRefreshesPerPresentation;
    double mGuestRefreshPhase = 0.0;
    double mVisualSamplePhase = 0.0;
    bool mStarted = false;
};

struct NativeFrameRatePolicyStats {
    uint64_t GameStateUpdatesObserved = 0;
    uint64_t UpdateRateWrites = 0;
    uint64_t FramePacingCommitsObserved = 0;
    uint64_t FramePacingWrites = 0;
    uint64_t FramePacingFramesObserved = 0;
    uint64_t FramePacingDecisionsObserved = 0;
    uint64_t FramePacingDeadlineWrites = 0;
    uint64_t ReadFailures = 0;
    uint64_t WriteFailures = 0;
    uint32_t LastGameStateAddress = 0;
    uint32_t LastTimeStateAddress = 0;
    int16_t LastObservedUpdateRate = 0;
    bool HasObservedUpdateRate = false;
    uint32_t LastFramePacingStateAddress = 0;
    uint32_t LastObservedMaximumInterval = 0;
    uint32_t LastObservedInterval = 0;
    uint32_t LastObservedDeadline = 0;
    uint32_t LastObservedVsyncCounter = 0;
    bool HasObservedFramePacing = false;
};

struct NativeFrameRatePolicyTemporalState {
    uint32_t FramePacingStateAddress = 0;
    bool FramePacingDecisionPending = true;
};

// A narrow compatibility adapter for the still-A32 GameState ABI. Decompiled
// C++ can consume NativeFrameRateContract directly and is not coupled to these
// guest addresses.
class NativeFrameRatePolicy {
  public:
    explicit NativeFrameRatePolicy(NativeFrameRateContract contract);

    bool ApplyNativeTimeScaleAtGameStateUpdate(
        uint32_t gameStateAddress, sm3dl::recomp::a32::MemoryBus& memory);
    void BeginFramePacing(uint32_t framePacingStateAddress);
    bool ApplyFramePacingInterval(uint32_t framePacingStateAddress,
                                  sm3dl::recomp::a32::MemoryBus& memory);
    bool ApplyFramePacingDeadline(uint32_t framePacingStateAddress,
                                  sm3dl::recomp::a32::MemoryBus& memory);
    void ResetGameplayClock();
    // Presentation-only changes preserve the native simulation clock.
    bool RestoreGameplayClock(GameplayTimingMode sourceMode,
                              const NativeGameplayClockState& state);
    void ResetTemporalState() noexcept;
    bool RestoreTemporalState(
        const NativeFrameRatePolicyTemporalState& state,
        std::string* error = nullptr);
    NativeFrameRatePolicyTemporalState CaptureTemporalState() const noexcept;

    const NativeFrameRateContract& Contract() const;
    const NativeGameplayClock& GameplayClock() const;
    const NativeFrameRatePolicyStats& Stats() const;
    const std::string& LastError() const;

  private:
    NativeFrameRateContract mContract;
    NativeGameplayClock mGameplayClock;
    NativeFrameRatePolicyStats mStats;
    std::string mLastError;
    uint32_t mCurrentFramePacingStateAddress = 0;
    bool mFramePacingDecisionPending = true;
};

} // namespace Sm3dlNativeGame
