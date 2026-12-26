#include "sm3dl_native_frame_rate.h"
#include "sm3dl_native_launch_frame_rate.h"
#include "sm3dl_native_pair_cadence.h"
#include "sm3dl_native_presentation_pacer.h"
#include "fast/sm3dl/presentation_pacing_policy.h"

#include "a32_runtime.h"

#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <thread>

namespace {

class TestMemoryBus final : public sm3dl::recomp::a32::MemoryBus {
  public:
    bool Read32(uint32_t address, uint32_t* value) override {
        if (value == nullptr) {
            return false;
        }
        if (address == Sm3dlNativeGame::kSm3dlVsyncCounterAddress) {
            *value = VsyncCounter;
            return true;
        }
        if (address == Sm3dlNativeGame::kSm3dlTimeStatePointerAddress) {
            *value = TimeStateAddress;
            return true;
        }
        if (address + sizeof(uint32_t) > Bytes.size()) {
            return false;
        }
        *value = static_cast<uint32_t>(Bytes[address]) |
                 (static_cast<uint32_t>(Bytes[address + 1U]) << 8U) |
                 (static_cast<uint32_t>(Bytes[address + 2U]) << 16U) |
                 (static_cast<uint32_t>(Bytes[address + 3U]) << 24U);
        return true;
    }

    bool Write32(uint32_t address, uint32_t value) override {
        if (address == Sm3dlNativeGame::kSm3dlVsyncCounterAddress) {
            VsyncCounter = value;
            return true;
        }
        if (address == Sm3dlNativeGame::kSm3dlTimeStatePointerAddress) {
            TimeStateAddress = value;
            return true;
        }
        if (address + sizeof(uint32_t) > Bytes.size()) {
            return false;
        }
        for (uint32_t index = 0; index < sizeof(uint32_t); ++index) {
            Bytes[address + index] =
                static_cast<uint8_t>(value >> (index * 8U));
        }
        return true;
    }

    std::array<uint8_t, 0x400U> Bytes{};
    uint32_t VsyncCounter = 0;
    uint32_t TimeStateAddress = 0x40U;
};

void ExpectNear(double actual, double expected, const char* role) {
    if (std::abs(actual - expected) > 1.0e-12) {
        throw std::runtime_error(role);
    }
}

} // namespace

void RunNativeFrameRateTests() {
    using namespace std::chrono_literals;
    using Sm3dlNativeGame::NativePacerDeadlineAction;
    if (Sm3dlNativeGame::ResolveNativePacerDeadlineAction(
            -1ns, 16666667ns) != NativePacerDeadlineAction::Wait ||
        Sm3dlNativeGame::ResolveNativePacerDeadlineAction(
            8ms, 16666667ns) != NativePacerDeadlineAction::CarryDebt ||
        Sm3dlNativeGame::ResolveNativePacerDeadlineAction(
            34ms, 16666667ns) != NativePacerDeadlineAction::Resync ||
        Sm3dlNativeGame::ResolveNativePacerDeadlineAction(
            200ms, 16666667ns, 15U) !=
            NativePacerDeadlineAction::CarryDebt ||
        Sm3dlNativeGame::ResolveNativePacerDeadlineAction(
            300ms, 16666667ns, 15U) !=
            NativePacerDeadlineAction::Resync) {
        throw std::runtime_error(
            "presentation pacer bounded-debt policy mismatch");
    }

    const Sm3dlNativeGame::NativeFrameRateContract defaultContract;
    if (defaultContract.Mode !=
            Sm3dlNativeGame::GameplayTimingMode::Native30Interpolated ||
        defaultContract.SimulationRateHz !=
            Sm3dlNativeGame::kSm3dlOriginalSimulationRateHz ||
        defaultContract.PresentationRateHz != 60U ||
        defaultContract.A32UpdateRate !=
            Sm3dlNativeGame::kSm3dlOriginalUpdateRate ||
        !defaultContract.VisualInterpolationAllowed) {
        throw std::runtime_error(
            "default frame-rate contract must preserve native gameplay timing");
    }
    ExpectNear(defaultContract.StepSeconds, 1.0 / 30.0,
               "default frame-rate step mismatch");
    ExpectNear(defaultContract.NativeStepScale, 1.0,
               "default frame-rate scale mismatch");
    ExpectNear(defaultContract.LogicalFrameDelta, 1.0,
               "default logical-frame delta mismatch");

    Sm3dlNativeGame::GameplayTimingMode parsedMode{};
    if (!Sm3dlNativeGame::ParseGameplayTimingMode(
            "native30_interpolated", &parsedMode) ||
        parsedMode !=
            Sm3dlNativeGame::GameplayTimingMode::Native30Interpolated ||
        !Sm3dlNativeGame::ParseGameplayTimingMode("enhanced60",
                                                  &parsedMode) ||
        parsedMode != Sm3dlNativeGame::GameplayTimingMode::Enhanced60 ||
        Sm3dlNativeGame::ParseGameplayTimingMode("arbitrary120",
                                                 &parsedMode)) {
        throw std::runtime_error("gameplay timing mode parsing mismatch");
    }

    {
        // The Switch launch (config/fps60) must pace at its presentation
        // rate and interpolate; the plain launch keeps 30 Hz.
        using Fast::Sm3dl::FrameRateMode;
        using Sm3dlNativeGame::GameplayTimingMode;
        using Sm3dlNativeGame::ResolveLaunchFrameRateMode;
        const auto fps60 = ResolveLaunchFrameRateMode(
            GameplayTimingMode::Native30Interpolated, 60U);
        const auto fps30 = ResolveLaunchFrameRateMode(
            GameplayTimingMode::Native30NoInterpolation, 30U);
        if (fps60 != FrameRateMode::Interpolated2x ||
            fps30 != FrameRateMode::Original30 ||
            ResolveLaunchFrameRateMode(
                GameplayTimingMode::Native30Interpolated, 90U) !=
                FrameRateMode::Interpolated3x ||
            ResolveLaunchFrameRateMode(
                GameplayTimingMode::Native30Interpolated, 30U) !=
                FrameRateMode::Original30 ||
            ResolveLaunchFrameRateMode(
                GameplayTimingMode::Native30Interpolated, 0U) !=
                FrameRateMode::Uncapped ||
            ResolveLaunchFrameRateMode(
                GameplayTimingMode::Native30Interpolated, 75U)
                .has_value() ||
            ResolveLaunchFrameRateMode(GameplayTimingMode::Enhanced60, 60U) !=
                FrameRateMode::Interpolated2x) {
            throw std::runtime_error("launch frame-rate mapping mismatch");
        }
        const auto pacing60 = Fast::Sm3dl::ResolvePresentationPacingPolicy(*fps60);
        const auto pacing30 = Fast::Sm3dl::ResolvePresentationPacingPolicy(*fps30);
        if (!pacing60.Enabled || pacing60.TargetRateHz != 60U ||
            pacing60.Composition.Interpolation !=
                Fast::Sm3dl::NativeVisualInterpolationMode::Fixed2x ||
            pacing30.TargetRateHz != 30U ||
            pacing30.Composition.Interpolation !=
                Fast::Sm3dl::NativeVisualInterpolationMode::Disabled) {
            throw std::runtime_error("launch pacing policy mismatch");
        }
        // 60 Hz presentation runs one 60 Hz guest refresh per frame (the
        // game steps every second one) and alternates new and interpolated
        // samples.
        Sm3dlNativeGame::NativePresentationScheduler scheduler(
            Sm3dlNativeGame::kSm3dlOriginalSimulationRateHz);
        (void)scheduler.Advance(0.0);
        uint32_t refreshes = 0U;
        for (int frame = 0; frame < 60; ++frame) {
            const auto step = scheduler.Advance(1.0 / 60.0);
            if (step.GuestRefreshesDue > 1U) {
                throw std::runtime_error(
                    "60 Hz presentation batched guest refreshes");
            }
            refreshes += step.GuestRefreshesDue;
        }
        if (refreshes < 59U || refreshes > 60U) {
            throw std::runtime_error(
                "60 Hz presentation must keep 60 guest refreshes a second");
        }
        Sm3dlNativeGame::NativeVisualSampleCadence cadence(
            pacing60.Composition.FixedSampleMultiplier);
        if (cadence.Resolve(true, 0.0F) != 0.0F ||
            cadence.Resolve(false, 0.0F) != 0.5F) {
            throw std::runtime_error(
                "fixed 2x cadence must present the interpolated half step");
        }
    }

    const auto native30 =
        Sm3dlNativeGame::ResolveNativeFrameRateContract(
            Sm3dlNativeGame::GameplayTimingMode::Native30Interpolated, 60);
    if (!native30.A32UpdateRateExact || native30.A32UpdateRate != 2 ||
        !native30.VisualInterpolationAllowed ||
        !Sm3dlNativeGame::ShouldUseNativeVisualInterpolation(native30, true) ||
        Sm3dlNativeGame::ShouldUseNativeVisualInterpolation(native30, false)) {
        throw std::runtime_error("native 30 Hz frame-rate contract mismatch");
    }
    ExpectNear(native30.StepSeconds, 1.0 / 30.0, "native 30 Hz step mismatch");
    ExpectNear(native30.NativeStepScale, 1.0, "native 30 Hz scale mismatch");

    const auto native30Direct =
        Sm3dlNativeGame::ResolveNativeFrameRateContract(
            Sm3dlNativeGame::GameplayTimingMode::Native30NoInterpolation,
            120);
    if (native30Direct.VisualInterpolationAllowed ||
        Sm3dlNativeGame::ShouldUseNativeVisualInterpolation(native30Direct,
                                                            true)) {
        throw std::runtime_error(
            "native 30 Hz diagnostic mode enabled visual interpolation");
    }

    ExpectNear(
        Sm3dlNativeGame::ResolveDelayedVisualSampleAlpha(true, 1.0F), 0.0,
        "new visual frame must begin at the previous logical sample");
    ExpectNear(
        Sm3dlNativeGame::ResolveDelayedVisualSampleAlpha(false, 0.5F), 0.5,
        "repeated visual frame did not advance the delayed transition");
    ExpectNear(
        Sm3dlNativeGame::ResolveDelayedVisualSampleAlpha(false, -1.0F), 0.0,
        "delayed visual interpolation did not clamp its lower bound");
    ExpectNear(
        Sm3dlNativeGame::ResolveDelayedVisualSampleAlpha(false, 2.0F), 1.0,
        "delayed visual interpolation did not clamp its upper bound");

    Sm3dlNativeGame::NativeVisualSampleCadence x2Cadence(2U);
    ExpectNear(x2Cadence.Resolve(true, 0.91F), 0.0,
               "x2 cadence did not start from the previous source frame");
    ExpectNear(x2Cadence.Resolve(false, 0.13F), 0.5,
               "x2 cadence depended on wall-clock jitter");
    ExpectNear(x2Cadence.Resolve(false, 0.97F), 0.5,
               "x2 cadence advanced past its fixed sample lattice");
    Sm3dlNativeGame::NativeVisualSampleCadence x3Cadence(3U);
    constexpr std::array<float, 3> kExpectedX3Cadence{
        0.0F, 1.0F / 3.0F, 2.0F / 3.0F};
    ExpectNear(x3Cadence.Resolve(true, 0.44F), kExpectedX3Cadence[0],
               "x3 cadence source boundary mismatch");
    ExpectNear(x3Cadence.Resolve(false, 0.02F), kExpectedX3Cadence[1],
               "x3 cadence first intermediate mismatch");
    ExpectNear(x3Cadence.Resolve(false, 0.99F), kExpectedX3Cadence[2],
               "x3 cadence second intermediate mismatch");
    ExpectNear(x3Cadence.Resolve(true, 0.5F), 0.0,
               "x3 cadence did not reset on a new source frame");
    x3Cadence.Configure(2U);
    ExpectNear(x3Cadence.Resolve(true, 1.0F), 0.0,
               "fixed cadence mode change did not reset phase");
    ExpectNear(x3Cadence.Resolve(false, 0.0F), 0.5,
               "fixed cadence mode change retained the old multiplier");

    const auto native60 =
        Sm3dlNativeGame::ResolveNativeFrameRateContract(
            Sm3dlNativeGame::GameplayTimingMode::Enhanced60, 60);
    if (!native60.A32UpdateRateExact || native60.A32UpdateRate != 1 ||
        native60.VisualInterpolationAllowed) {
        throw std::runtime_error("native 60 Hz frame-rate contract mismatch");
    }
    ExpectNear(native60.StepSeconds, 1.0 / 60.0, "native 60 Hz step mismatch");
    ExpectNear(native60.NativeStepScale, 0.5, "native 60 Hz scale mismatch");
    ExpectNear(native60.LogicalFrameDelta, 0.5,
               "native 60 Hz logical-frame delta mismatch");
    if (Sm3dlNativeGame::ShouldUseNativeVisualInterpolation(native60, false) ||
        Sm3dlNativeGame::ShouldUseNativeVisualInterpolation(native60, true)) {
        throw std::runtime_error(
            "enhanced 60 Hz mode allowed renderer-driven interpolation");
    }

    const auto earlyDeadline =
        Sm3dlNativeGame::ResolveNativeGuestClockDeadline(100U, 140U);
    const auto exactDeadline =
        Sm3dlNativeGame::ResolveNativeGuestClockDeadline(140U, 140U);
    const auto lateDeadline =
        Sm3dlNativeGame::ResolveNativeGuestClockDeadline(165U, 140U);
    if (earlyDeadline.AdvanceTicks != 40U ||
        earlyDeadline.OvershootTicks != 0U ||
        exactDeadline.AdvanceTicks != 0U ||
        exactDeadline.OvershootTicks != 0U ||
        lateDeadline.AdvanceTicks != 0U ||
        lateDeadline.OvershootTicks != 25U) {
        throw std::runtime_error(
            "monotonic guest-clock deadline resolution mismatch");
    }

    try {
        (void)Sm3dlNativeGame::ResolveNativeFrameRateContract(120, 120);
        throw std::runtime_error("unsupported arbitrary timing rate accepted");
    } catch (const std::invalid_argument&) {
    }

    const auto unlimited60 =
        Sm3dlNativeGame::ResolveNativeFrameRateContract(
            Sm3dlNativeGame::GameplayTimingMode::Enhanced60, 0);
    if (!unlimited60.PresentationRateUnlimited ||
        unlimited60.VisualInterpolationAllowed ||
        unlimited60.PresentationRateHz != 0U) {
        throw std::runtime_error(
            "unlimited presentation frame-rate contract mismatch");
    }
    const auto unlimited30 =
        Sm3dlNativeGame::ResolveNativeFrameRateContract(
            Sm3dlNativeGame::GameplayTimingMode::Native30Interpolated, 0);
    if (!unlimited30.VisualInterpolationAllowed) {
        throw std::runtime_error(
            "native 30 Hz unlimited presentation lost interpolation");
    }

    Sm3dlNativeGame::NativePresentationScheduler presentationScheduler;
    auto presentationStep = presentationScheduler.Advance(0.0);
    if (presentationStep.GuestRefreshesDue != 1U ||
        presentationStep.DroppedGuestRefreshes != 0U ||
        presentationStep.InterpolationAlpha != 1.0) {
        throw std::runtime_error(
            "presentation scheduler did not prime the guest clock");
    }
    presentationStep = presentationScheduler.Advance(1.0 / 120.0);
    if (presentationStep.GuestRefreshesDue != 0U ||
        presentationStep.DroppedGuestRefreshes != 0U) {
        throw std::runtime_error(
            "120 Hz intermediate presentation advanced the guest clock");
    }
    ExpectNear(presentationStep.GuestRefreshPhase, 0.5,
               "120 Hz guest phase mismatch");
    ExpectNear(presentationStep.InterpolationAlpha, 0.5,
               "120 Hz interpolation alpha mismatch");
    presentationStep = presentationScheduler.Advance(1.0 / 120.0);
    if (presentationStep.GuestRefreshesDue != 1U ||
        presentationStep.DroppedGuestRefreshes != 0U) {
        throw std::runtime_error(
            "120 Hz presentation did not reach the next guest refresh");
    }
    ExpectNear(presentationStep.InterpolationAlpha, 1.0,
               "guest-refresh boundary interpolation mismatch");

    presentationStep = presentationScheduler.Advance(0.05);
    if (presentationStep.GuestRefreshesDue != 2U ||
        presentationStep.DroppedGuestRefreshes != 1U) {
        throw std::runtime_error(
            "presentation scheduler catch-up bound mismatch");
    }
    const auto& presentationStats = presentationScheduler.Stats();
    if (presentationStats.PresentationFrames != 4U ||
        presentationStats.GuestRefreshes != 4U ||
        presentationStats.DeferredGuestRefreshObservations != 0U ||
        presentationStats.DroppedGuestRefreshes != 1U ||
        presentationStats.BatchedPresentationFrames != 1U ||
        presentationStats.MaximumGuestRefreshBatch != 2U) {
        throw std::runtime_error(
            "presentation scheduler diagnostics mismatch");
    }

    Sm3dlNativeGame::NativePresentationScheduler debtPreservingScheduler(
        60U,
        Sm3dlNativeGame::NativeSimulationCatchUpPolicy::
            PreserveBoundedDebt);
    (void)debtPreservingScheduler.Advance(0.0);
    presentationStep = debtPreservingScheduler.Advance(0.05);
    if (presentationStep.GuestRefreshesDue != 2U ||
        presentationStep.DeferredGuestRefreshes != 1U ||
        presentationStep.DroppedGuestRefreshes != 0U) {
        throw std::runtime_error(
            "enhanced scheduler did not retain bounded simulation debt");
    }
    presentationStep = debtPreservingScheduler.Advance(0.0);
    if (presentationStep.GuestRefreshesDue != 1U ||
        presentationStep.DeferredGuestRefreshes != 0U ||
        presentationStep.DroppedGuestRefreshes != 0U) {
        throw std::runtime_error(
            "enhanced scheduler did not repay simulation debt");
    }
    presentationStep = debtPreservingScheduler.Advance(1.0);
    if (presentationStep.GuestRefreshesDue != 2U ||
        presentationStep.DeferredGuestRefreshes !=
            Sm3dlNativeGame::kMaximumDeferredGuestRefreshes ||
        presentationStep.DroppedGuestRefreshes !=
            60U - Sm3dlNativeGame::kMaximumGuestRefreshesPerPresentation -
                Sm3dlNativeGame::kMaximumDeferredGuestRefreshes) {
        throw std::runtime_error(
            "enhanced scheduler protective debt bound mismatch");
    }
    try {
        presentationScheduler.Advance(-0.001);
        throw std::runtime_error(
            "negative presentation elapsed time was accepted");
    } catch (const std::invalid_argument&) {
    }

    Sm3dlNativeGame::NativePresentationScheduler capped30Presentation;
    (void)capped30Presentation.Advance(0.0);
    presentationStep = capped30Presentation.Advance(1.0 / 30.0);
    if (presentationStep.GuestRefreshesDue != 2U ||
        presentationStep.DroppedGuestRefreshes != 0U) {
        throw std::runtime_error(
            "30 Hz presentation did not preserve both CTR refreshes");
    }

    // Native 60 Hz presentation capped to 1 refresh per host frame never
    // batches 2 refreshes into one frame on a stall, then resumes steady 1s.
    Sm3dlNativeGame::NativePresentationScheduler native60SingleRefresh(
        60U, Sm3dlNativeGame::NativeSimulationCatchUpPolicy::DropExcess, 1U);
    (void)native60SingleRefresh.Advance(0.0);
    presentationStep = native60SingleRefresh.Advance(0.035);
    if (presentationStep.GuestRefreshesDue != 1U ||
        presentationStep.DroppedGuestRefreshes != 1U) {
        throw std::runtime_error(
            "native 60 Hz single-refresh scheduler did not cap stall at 1 refresh");
    }
    presentationStep = native60SingleRefresh.Advance(1.0 / 60.0);
    if (presentationStep.GuestRefreshesDue != 1U ||
        presentationStep.DroppedGuestRefreshes != 0U) {
        throw std::runtime_error(
            "native 60 Hz single-refresh scheduler did not resume steady 1-refresh cadence");
    }

    Sm3dlNativeGame::NativePresentationScheduler native30Presentation(30U);
    presentationStep = native30Presentation.Advance(0.0);
    ExpectNear(presentationStep.InterpolationAlpha, 1.0,
               "30 Hz visual scheduler prime mismatch");
    constexpr std::array<double, 4> kExpected30HzAlphas{
        0.25, 0.5, 0.75, 1.0};
    for (const double expectedAlpha : kExpected30HzAlphas) {
        presentationStep = native30Presentation.Advance(1.0 / 120.0);
        ExpectNear(presentationStep.InterpolationAlpha, expectedAlpha,
                   "30-to-120 Hz visual interpolation phase mismatch");
    }

    Sm3dlNativeGame::NativePresentationScheduler native90Presentation(30U);
    (void)native90Presentation.Advance(0.0);
    constexpr std::array<double, 3> kExpected90HzAlphas{
        1.0 / 3.0, 2.0 / 3.0, 1.0};
    for (const double expectedAlpha : kExpected90HzAlphas) {
        const auto x3Step = native90Presentation.Advance(1.0 / 90.0);
        ExpectNear(x3Step.InterpolationAlpha, expectedAlpha,
                   "30-to-90 Hz visual interpolation phase mismatch");
    }
    presentationStep = native30Presentation.Advance(1.0 / 120.0);
    ExpectNear(presentationStep.InterpolationAlpha, 0.25,
               "30 Hz visual interpolation phase moved backwards");
    const auto capturedPresentationState =
        native30Presentation.CaptureState();
    Sm3dlNativeGame::NativePresentationScheduler restoredPresentation(30U);
    std::string presentationRestoreError;
    if (!restoredPresentation.Restore(capturedPresentationState,
                                      &presentationRestoreError)) {
        throw std::runtime_error(presentationRestoreError);
    }
    const auto uninterruptedStep =
        native30Presentation.Advance(1.0 / 120.0);
    const auto restoredStep =
        restoredPresentation.Advance(1.0 / 120.0);
    if (uninterruptedStep.GuestRefreshesDue !=
            restoredStep.GuestRefreshesDue ||
        uninterruptedStep.DroppedGuestRefreshes !=
            restoredStep.DroppedGuestRefreshes) {
        throw std::runtime_error(
            "restored presentation scheduler changed guest refresh timing");
    }
    ExpectNear(restoredStep.GuestRefreshPhase,
               uninterruptedStep.GuestRefreshPhase,
               "restored presentation guest phase mismatch");
    ExpectNear(restoredStep.VisualSamplePhase,
               uninterruptedStep.VisualSamplePhase,
               "restored presentation visual phase mismatch");
    ExpectNear(restoredStep.InterpolationAlpha,
               uninterruptedStep.InterpolationAlpha,
               "restored presentation interpolation mismatch");
    auto invalidPresentationState = capturedPresentationState;
    const auto beforeSuspension = restoredPresentation.CaptureState();
    for (unsigned attempt = 0; attempt < 120; ++attempt) {
        (void)restoredPresentation.Advance(1.0 / 60.0);
        if (!restoredPresentation.Restore(beforeSuspension)) {
            throw std::runtime_error("suspended frame clock restore failed");
        }
    }
    const auto resumed = restoredPresentation.Advance(1.0 / 120.0);
    const auto reference = native30Presentation.Advance(1.0 / 120.0);
    if (resumed.GuestRefreshesDue != reference.GuestRefreshesDue ||
        resumed.DroppedGuestRefreshes != reference.DroppedGuestRefreshes) {
        throw std::runtime_error("suspended frames advanced guest time");
    }
    ExpectNear(resumed.InterpolationAlpha, reference.InterpolationAlpha,
               "suspended frames changed interpolation phase");
    invalidPresentationState.VisualSamplePhase = 1.5;
    if (restoredPresentation.Restore(invalidPresentationState)) {
        throw std::runtime_error(
            "invalid presentation scheduler state was accepted");
    }
    try {
        Sm3dlNativeGame::NativePresentationScheduler invalidScheduler(0U);
        (void)invalidScheduler;
        throw std::runtime_error("zero visual sample rate was accepted");
    } catch (const std::invalid_argument&) {
    }

    TestMemoryBus memory;
    constexpr uint32_t gameState = 0x80U;
    constexpr uint32_t timeState = 0x40U;
    constexpr uint32_t updateRate =
        timeState + Sm3dlNativeGame::kSm3dlTimeStateUpdateRateOffset;
    constexpr uint32_t unrelatedGameStateField =
        gameState + Sm3dlNativeGame::kSm3dlTimeStateUpdateRateOffset;
    memory.Bytes[updateRate - 1U] = 0xA5U;
    memory.Bytes[updateRate] = 2U;
    memory.Bytes[updateRate + 1U] = 0U;
    memory.Bytes[updateRate + 2U] = 0x5AU;
    memory.Bytes[unrelatedGameStateField] = 0xC3U;
    memory.Bytes[unrelatedGameStateField + 1U] = 0x3CU;

    Sm3dlNativeGame::NativeFrameRatePolicy policy(native60);
    if (!policy.ApplyNativeTimeScaleAtGameStateUpdate(gameState, memory) ||
        memory.Bytes[updateRate] != 1U || memory.Bytes[updateRate + 1U] != 0U ||
        memory.Bytes[updateRate - 1U] != 0xA5U ||
        memory.Bytes[updateRate + 2U] != 0x5AU ||
        memory.Bytes[unrelatedGameStateField] != 0xC3U ||
        memory.Bytes[unrelatedGameStateField + 1U] != 0x3CU) {
        throw std::runtime_error(
            "A32 update-rate write corrupted guest memory");
    }
    if (!policy.ApplyNativeTimeScaleAtGameStateUpdate(gameState, memory)) {
        throw std::runtime_error("stable A32 update-rate application failed");
    }
    const auto enhancedClock = policy.GameplayClock().Context();
    if (enhancedClock.SimulationTick != 2U ||
        enhancedClock.LogicalFrameIndex != 1U ||
        !enhancedClock.CrossedLogicalFrame) {
        throw std::runtime_error(
            "enhanced 60 Hz gameplay clock did not preserve logical time");
    }
    ExpectNear(enhancedClock.PreviousLogicalFrame, 0.5,
               "enhanced clock previous logical frame mismatch");
    ExpectNear(enhancedClock.CurrentLogicalFrame, 1.0,
               "enhanced clock current logical frame mismatch");
    ExpectNear(enhancedClock.DeltaSeconds, 1.0 / 60.0,
               "enhanced clock delta mismatch");
    ExpectNear(enhancedClock.NativeUpdateRate, 1.0,
               "enhanced clock native update rate mismatch");

    const auto capturedClock = policy.GameplayClock().CaptureState();
    policy.ResetGameplayClock();
    if (policy.GameplayClock().Context().SimulationTick != 0U ||
        !policy.RestoreGameplayClock(native60.Mode, capturedClock) ||
        policy.GameplayClock().Context().SimulationTick != 2U) {
        throw std::runtime_error("gameplay clock state restore mismatch");
    }
    auto invalidClock = capturedClock;
    invalidClock.CurrentLogicalFrame =
        invalidClock.PreviousLogicalFrame + 1.0;
    if (policy.RestoreGameplayClock(native60.Mode, invalidClock)) {
        throw std::runtime_error("invalid gameplay clock state was accepted");
    }

    for (const auto sourceMode : {
             Sm3dlNativeGame::GameplayTimingMode::Native30NoInterpolation,
             Sm3dlNativeGame::GameplayTimingMode::Native30Interpolated}) {
        const auto destinationMode =
            sourceMode ==
                    Sm3dlNativeGame::GameplayTimingMode::Native30NoInterpolation
                ? Sm3dlNativeGame::GameplayTimingMode::Native30Interpolated
                : Sm3dlNativeGame::GameplayTimingMode::Native30NoInterpolation;
        Sm3dlNativeGame::NativeGameplayClock sourceClock(
            Sm3dlNativeGame::ResolveNativeFrameRateContract(sourceMode, 60U));
        sourceClock.Advance();
        sourceClock.Advance();
        Sm3dlNativeGame::NativeFrameRatePolicy restoredPolicy(
            Sm3dlNativeGame::ResolveNativeFrameRateContract(destinationMode, 60U));
        TestMemoryBus restoredMemory;
        restoredMemory.Bytes[updateRate] = 2U;
        if (!restoredPolicy.RestoreGameplayClock(
                sourceMode, sourceClock.CaptureState()) ||
            !restoredPolicy.ApplyNativeTimeScaleAtGameStateUpdate(
                gameState, restoredMemory)) {
            throw std::runtime_error(
                "presentation-only mode change failed to resume gameplay");
        }
        const auto& next = restoredPolicy.GameplayClock().Context();
        const auto& uninterrupted = sourceClock.Advance();
        if (next.SimulationTick != uninterrupted.SimulationTick ||
            next.CurrentLogicalFrame != uninterrupted.CurrentLogicalFrame ||
            next.DeltaSeconds != uninterrupted.DeltaSeconds ||
            restoredMemory.Bytes[updateRate] != 2U) {
            throw std::runtime_error(
                "presentation-only restore changed native gameplay progression");
        }
        const auto nativeState = restoredPolicy.GameplayClock().CaptureState();
        if (restoredPolicy.RestoreGameplayClock(native60.Mode, capturedClock) ||
            restoredPolicy.GameplayClock().Context().SimulationTick !=
                nativeState.SimulationTick ||
            restoredPolicy.GameplayClock().Context().CurrentLogicalFrame !=
                nativeState.CurrentLogicalFrame ||
            policy.RestoreGameplayClock(sourceMode, nativeState) ||
            policy.GameplayClock().Context().SimulationTick !=
                capturedClock.SimulationTick ||
            policy.GameplayClock().Context().CurrentLogicalFrame !=
                capturedClock.CurrentLogicalFrame) {
            throw std::runtime_error(
                "incompatible simulation restore changed a running clock");
        }
    }
    const auto& stats = policy.Stats();
    if (stats.GameStateUpdatesObserved != 2U || stats.UpdateRateWrites != 1U ||
        stats.ReadFailures != 0U || stats.WriteFailures != 0U ||
        stats.LastGameStateAddress != gameState ||
        stats.LastTimeStateAddress != timeState ||
        stats.LastObservedUpdateRate != 1) {
        throw std::runtime_error("A32 update-rate diagnostics mismatch");
    }

    memory.Bytes[updateRate] = 2U;
    Sm3dlNativeGame::NativeFrameRatePolicy native30Policy(native30);
    if (!native30Policy.ApplyNativeTimeScaleAtGameStateUpdate(gameState,
                                                              memory) ||
        memory.Bytes[updateRate] != 2U ||
        native30Policy.Stats().UpdateRateWrites != 0U ||
        native30Policy.GameplayClock().Context().SimulationTick != 1U ||
        native30Policy.GameplayClock().Context().LogicalFrameIndex != 1U ||
        !native30Policy.GameplayClock().Context().CrossedLogicalFrame) {
        throw std::runtime_error("native 30 Hz timing state was modified");
    }

    constexpr uint32_t pacingState = 0x20U;
    memory.Write32(pacingState +
                       Sm3dlNativeGame::kSm3dlFramePacingMaximumIntervalOffset,
                   2U);
    memory.Write32(
        pacingState + Sm3dlNativeGame::kSm3dlFramePacingIntervalOffset, 2U);
    memory.Write32(
        pacingState + Sm3dlNativeGame::kSm3dlFramePacingDeadlineOffset, 102U);
    memory.Write32(Sm3dlNativeGame::kSm3dlVsyncCounterAddress, 102U);
    if (!policy.ApplyFramePacingInterval(pacingState, memory)) {
        throw std::runtime_error("A32 frame-pacing policy failed");
    }
    uint32_t maximumInterval = 0;
    uint32_t interval = 0;
    memory.Read32(pacingState +
                      Sm3dlNativeGame::kSm3dlFramePacingMaximumIntervalOffset,
                  &maximumInterval);
    memory.Read32(pacingState +
                      Sm3dlNativeGame::kSm3dlFramePacingIntervalOffset,
                  &interval);
    if (maximumInterval != 1U || interval != 1U ||
        policy.Stats().FramePacingCommitsObserved != 1U ||
        policy.Stats().FramePacingWrites != 2U ||
        policy.Stats().LastObservedDeadline != 102U ||
        policy.Stats().LastObservedVsyncCounter != 102U) {
        throw std::runtime_error("A32 frame-pacing contract mismatch");
    }
    memory.Write32(
        pacingState + Sm3dlNativeGame::kSm3dlFramePacingDeadlineOffset, 104U);
    policy.BeginFramePacing(pacingState);
    if (!policy.ApplyFramePacingDeadline(pacingState, memory)) {
        throw std::runtime_error("A32 frame-pacing deadline policy failed");
    }
    uint32_t deadline = 0;
    memory.Read32(pacingState +
                      Sm3dlNativeGame::kSm3dlFramePacingDeadlineOffset,
                  &deadline);
    if (deadline != 102U || policy.Stats().FramePacingDecisionsObserved != 1U ||
        policy.Stats().FramePacingDeadlineWrites != 1U) {
        throw std::runtime_error("A32 frame-pacing deadline mismatch");
    }
    const auto capturedTemporalState = policy.CaptureTemporalState();
    Sm3dlNativeGame::NativeFrameRatePolicy restoredPolicy(native60);
    std::string temporalRestoreError;
    if (!restoredPolicy.RestoreTemporalState(capturedTemporalState,
                                             &temporalRestoreError)) {
        throw std::runtime_error(temporalRestoreError);
    }
    memory.Write32(
        pacingState + Sm3dlNativeGame::kSm3dlFramePacingDeadlineOffset, 103U);
    if (!restoredPolicy.ApplyFramePacingDeadline(pacingState, memory)) {
        throw std::runtime_error(
            "restored A32 frame-pacing decision failed");
    }
    memory.Read32(pacingState +
                      Sm3dlNativeGame::kSm3dlFramePacingDeadlineOffset,
                  &deadline);
    if (deadline != 103U) {
        throw std::runtime_error(
            "restored frame-pacing policy repeated a consumed decision");
    }
    auto invalidTemporalState = capturedTemporalState;
    invalidTemporalState.FramePacingStateAddress = 0U;
    if (restoredPolicy.RestoreTemporalState(invalidTemporalState)) {
        throw std::runtime_error(
            "invalid frame-rate policy temporal state was accepted");
    }
    memory.Write32(
        pacingState + Sm3dlNativeGame::kSm3dlFramePacingDeadlineOffset, 103U);
    if (!policy.ApplyFramePacingDeadline(pacingState, memory)) {
        throw std::runtime_error("A32 repeated frame-pacing decision failed");
    }
    memory.Read32(pacingState +
                      Sm3dlNativeGame::kSm3dlFramePacingDeadlineOffset,
                  &deadline);
    if (deadline != 103U || policy.Stats().FramePacingFramesObserved != 1U ||
        policy.Stats().FramePacingDecisionsObserved != 2U ||
        policy.Stats().FramePacingDeadlineWrites != 1U) {
        throw std::runtime_error(
            "A32 repeated frame-pacing decision was not stable");
    }

    // config/fps60_mode (sm3dl_native_cadence_governor.h): refreshes chosen
    // by a plan. At 60 a late host frame carries one refresh of debt instead
    // of running two; the locked 30 runs both refreshes of a step together
    // and may borrow one ahead, which a captured state never shows.
    {
        constexpr double kRefresh = 1.0 / 60.0;
        Sm3dlNativeGame::NativePresentationScheduler planned;
        (void)planned.AdvancePlanned(0.0, &Sm3dlNativeGame::PlanSixtyRefreshes);
        auto step = planned.AdvancePlanned(
            2.2 * kRefresh, &Sm3dlNativeGame::PlanSixtyRefreshes);
        if (step.GuestRefreshesDue != 1U || step.DroppedGuestRefreshes != 0U) {
            throw std::runtime_error("planned 60 batched a late host frame");
        }
        ExpectNear(step.GuestRefreshPhase, 1.2, "planned 60 debt");
        step = planned.AdvancePlanned(kRefresh,
                                      &Sm3dlNativeGame::PlanSixtyRefreshes);
        if (step.GuestRefreshesDue != 1U) {
            throw std::runtime_error("planned 60 skipped a refresh");
        }
        step = planned.AdvancePlanned(kRefresh,
                                      &Sm3dlNativeGame::PlanThirtyRefreshes);
        if (step.GuestRefreshesDue != 2U) {
            throw std::runtime_error("planned 30 did not run a pair");
        }
        step = planned.AdvancePlanned(1.5 * kRefresh,
                                      &Sm3dlNativeGame::PlanThirtyRefreshes);
        if (step.GuestRefreshesDue != 2U || !(step.GuestRefreshPhase < 0.0)) {
            throw std::runtime_error("planned 30 did not borrow");
        }
        if (planned.CaptureState().GuestRefreshPhase != 0.0) {
            throw std::runtime_error("a borrowed refresh reached the state");
        }
        // Back to the plain scheduler: the borrow is forgiven, not owed.
        step = planned.AdvancePlanned(kRefresh, nullptr);
        if (step.GuestRefreshesDue != 1U) {
            throw std::runtime_error("legacy after a borrow lost a refresh");
        }
        // A stall at 60 catches up as before (loading).
        step = planned.AdvancePlanned(6.0 * kRefresh,
                                      &Sm3dlNativeGame::PlanSixtyRefreshes);
        if (step.GuestRefreshesDue != 2U || step.DroppedGuestRefreshes != 4U) {
            throw std::runtime_error("planned 60 did not catch up a stall");
        }
    }
    {
        Sm3dlNativeGame::NativeRealtimeRefreshPacer pacer(true, 60U);
        pacer.SetMaximumSpin(0ns);
        pacer.WaitForNextRefresh();
        const auto start = std::chrono::steady_clock::now();
        pacer.WaitForNextRefresh(2U, false);
        const auto waited = std::chrono::steady_clock::now() - start;
        if (waited < 30ms) {
            throw std::runtime_error("two-period pacer wait was short");
        }
        // Late by more than a period with resync: the next deadline is a
        // whole period after now, not a carried catch-up.
        std::this_thread::sleep_for(45ms);
        pacer.WaitForNextRefresh(2U, true);
        const auto rebased = std::chrono::steady_clock::now();
        pacer.WaitForNextRefresh(1U, false);
        if (std::chrono::steady_clock::now() - rebased < 14ms) {
            throw std::runtime_error("late resync carried the debt");
        }
    }
    // NativePairCadenceController regression tests:
    //   1. Odd-parity 2-refresh catch-up never triggers pair mode, and parity
    //      tracking defers catch-up by 1 frame so due=2 lands on even parity.
    //   2. 60 Hz menu (2 steps in 2 refreshes) never triggers pair mode.
    //   3. 59.94 Hz TV refresh rate (10,000 frames) and 60 Hz +/- 1.5 ms random
    //      pacer jitter produce 0 due=0 freezes and 0 spurious due=2 jumps.
    //   4. Even-parity AND odd-parity 24 ms flower bursts in a full
    //      1-frame-in-flight pipeline produce 0 freezes and 0 jumps and cleanly
    //      return to (1, 1, 1, 1) at mid-bucket phase 0.5.
    {
        Sm3dlNativeGame::NativePairCadenceController ctrl;
        if (ctrl.InPairMode() || ctrl.ExitPending()) {
            throw std::runtime_error("pair cadence started active");
        }
        // Ineligible returns inactive plan.
        if (ctrl.PlanRefresh(false, 1.0, 0.5).Active) {
            throw std::runtime_error("ineligible PlanRefresh should be inactive");
        }
        // Odd parity: refresh 0 completed step, refresh 1 did not.
        if (ctrl.DecidePairPass(true, 2U, true, 1U, false, 20.0)) {
            throw std::runtime_error("odd-parity 2-refresh pass must not pair");
        }
        if (ctrl.InPairMode()) {
            throw std::runtime_error("odd-parity pass must not enter pair mode");
        }
        // Native 60 Hz scene: 2 steps completed in 2 refreshes.
        if (ctrl.DecidePairPass(true, 2U, true, 2U, true, 18.0)) {
            throw std::runtime_error("60 Hz 2-step pass must not pair");
        }
        // Loading screen (2+ consecutive non-step refreshes) clears odd-parity deferral.
        ctrl.Reset();
        (void)ctrl.DecidePairPass(true, 1U, false, 0U, false, 4.0);
        if (!ctrl.NextRefreshCompletesStep()) {
            throw std::runtime_error("single non-step refresh should arm odd-parity deferral");
        }
        const auto deferred = ctrl.PlanRefresh(true, 1.5, 0.5);
        if (!deferred.Active || deferred.Due != 1U) {
            throw std::runtime_error("odd-parity catch-up must defer to due=1 first");
        }
        (void)ctrl.DecidePairPass(true, 1U, false, 0U, false, 4.0);
        if (ctrl.NextRefreshCompletesStep()) {
            throw std::runtime_error("consecutive non-step loading frames must release deferral");
        }
        const auto loadingCatchUp = ctrl.PlanRefresh(true, 1.5, 0.5);
        if (!loadingCatchUp.Active || loadingCatchUp.Due != 2U) {
            throw std::runtime_error("loading stretch catch-up should allow due=2");
        }

        // Even-parity 30 Hz catch-up spike (e.g. W1-1 flowers 24 ms): enters pair mode.
        ctrl.Reset();
        if (!ctrl.DecidePairPass(true, 2U, true, 1U, true, 24.0) || !ctrl.InPairMode()) {
            throw std::runtime_error("even-parity 2-refresh spike did not enter pair mode");
        }
        // While in pair mode, overrides to 2 refreshes (balanced 2,2,2,2).
        const auto ov2 = ctrl.PlanRefresh(true, 1.0, 0.5);
        if (!ov2.Active || ov2.Due != 2U) {
            throw std::runtime_error("pair mode did not request 2 refreshes");
        }
        // Sustained fast steps trigger clean exit without pairing on the exit frame.
        bool exited = false;
        for (uint32_t i = 0U; i < Sm3dlNativeGame::NativePairCadenceController::kDefaultFastStreakToExit; ++i) {
            const auto ov = ctrl.PlanRefresh(true, 2.0, 0.5);
            if (!ov.Active || ov.Due != 2U) {
                throw std::runtime_error("pair mode dropped override before exit");
            }
            ctrl.ConsumePlannedOverride();
            const bool pair = ctrl.DecidePairPass(true, 2U, true, 1U, true, 10.5);
            if (i + 1U < Sm3dlNativeGame::NativePairCadenceController::kDefaultFastStreakToExit) {
                if (!pair) throw std::runtime_error("pair mode exited too early");
            } else {
                if (pair || !ctrl.ExitPending()) {
                    throw std::runtime_error("pair mode did not schedule clean exit");
                }
                exited = true;
            }
        }
        if (!exited) {
            throw std::runtime_error("pair mode never exited on fast steps");
        }
        // Exit frame requests exactly 1 refresh and lands mid-bucket (phase=0.5),
        // and PlanRefresh does not mutate until ConsumePlannedOverride().
        const auto exitPeek1 = ctrl.PlanRefresh(true, 2.0, 0.5);
        const auto exitPeek2 = ctrl.PlanRefresh(true, 2.0, 0.5);
        if (!exitPeek1.Active || exitPeek1.Due != 1U || exitPeek1.NextPhase != 0.5 ||
            !exitPeek2.Active || exitPeek2.Due != 1U || exitPeek2.NextPhase != 0.5) {
            throw std::runtime_error("exit peek did not stay stable at due=1, phase=0.5");
        }
        ctrl.ConsumePlannedOverride();
        if (ctrl.InPairMode() || ctrl.ExitPending()) {
            throw std::runtime_error("exit consume did not return to normal 1-refresh cadence");
        }

        // 59.94 Hz TV refresh rate for 10,000 consecutive frames (~2.8 min):
        // verify 0 due=0 freezes and 0 spurious due=2 jumps.
        {
            Sm3dlNativeGame::NativePresentationScheduler sched(60U);
            Sm3dlNativeGame::NativePairCadenceController tvCtrl;
            (void)sched.Advance(0.0);
            constexpr double kTvPeriodSec = 1001.0 / 60000.0; // 59.94005994 Hz
            uint32_t parity = 0U;
            for (int f = 0; f < 10000; ++f) {
                const auto state = sched.CaptureState();
                const auto plan = tvCtrl.PlanRefresh(true, kTvPeriodSec * 60.0, state.GuestRefreshPhase);
                const auto step = sched.AdvanceWithDecision(kTvPeriodSec, {plan.Due, 0U, plan.NextPhase});
                tvCtrl.ConsumePlannedOverride();
                if (step.GuestRefreshesDue != 1U) {
                    throw std::runtime_error("59.94 Hz TV drifted into non-1 refresh frame at f=" +
                                             std::to_string(f));
                }
                const bool completed = (parity == 1U);
                parity ^= 1U;
                if (tvCtrl.DecidePairPass(true, 1U, completed, completed ? 1U : 0U, completed, 8.0)) {
                    throw std::runtime_error("59.94 Hz steady TV unexpectedly paired");
                }
            }
        }

        // 60 Hz with +/- 1.5 ms deterministic swapchain/pacer jitter for 5,000 frames:
        // verify 0 due=0 freezes and 0 spurious due=2 jumps.
        {
            Sm3dlNativeGame::NativePresentationScheduler sched(60U);
            Sm3dlNativeGame::NativePairCadenceController jitCtrl;
            (void)sched.Advance(0.0);
            uint32_t rng = 0x12345678U;
            uint32_t parity = 0U;
            for (int f = 0; f < 5000; ++f) {
                rng = rng * 1664525U + 1013904223U;
                const double jitterMs =
                    (static_cast<double>(rng & 0xFFFFU) / 65535.0 - 0.5) * 3.0; // [-1.5, +1.5] ms
                const double elapsedSec = (1000.0 / 60.0 + jitterMs) / 1000.0;
                const auto state = sched.CaptureState();
                const auto plan = jitCtrl.PlanRefresh(true, elapsedSec * 60.0, state.GuestRefreshPhase);
                const auto step = sched.AdvanceWithDecision(elapsedSec, {plan.Due, 0U, plan.NextPhase});
                jitCtrl.ConsumePlannedOverride();
                if (step.GuestRefreshesDue != 1U) {
                    throw std::runtime_error("60 Hz +/- 1.5 ms jitter triggered non-1 refresh at f=" +
                                             std::to_string(f));
                }
                const bool completed = (parity == 1U);
                parity ^= 1U;
                (void)jitCtrl.DecidePairPass(true, 1U, completed, completed ? 1U : 0U, completed, 8.0);
            }
        }

        // Full 1-frame-in-flight pipeline simulation of W1-1 1-second 24 ms flower burst
        // on BOTH even-parity AND odd-parity spike entry, WITH 59.94 Hz display refresh:
        // verify 0 frozen pictures (delta == 0), 0 frame jumps (delta >= 1.0), and clean
        // return to 60 Hz host frames!
        for (const double spikeStartMs : {2000.0, 2016.7}) {
            constexpr double kP = 1001.0 / 60.0; // 59.94 Hz real Switch TV period
            double t = 0.0, lastPres = 0.0, renderBusy = 0.0, nextVb = kP;
            bool started = false;
            uint32_t parity = 0U;
            int stepNum = 1;
            double prevPose = -1.0;
            uint32_t freezes = 0U, jumps = 0U, finalPairs = 0U;
            Sm3dlNativeGame::NativePresentationScheduler simSched(60U);
            Sm3dlNativeGame::NativePairCadenceController simCtrl;
            while (t < 8000.0) {
                const double elapsedMs = started ? std::max(0.0, t - lastPres) : 0.0;
                started = true;
                lastPres = t;
                const auto state = simSched.CaptureState();
                const auto plan = simCtrl.PlanRefresh(state.Started, (elapsedMs / 1000.0) * 60.0,
                                                      state.GuestRefreshPhase);
                const auto schedStep =
                    plan.Active
                        ? simSched.AdvanceWithDecision(elapsedMs / 1000.0,
                                                       {plan.Due, 0U, plan.NextPhase})
                        : simSched.Advance(elapsedMs / 1000.0);
                const uint32_t due = schedStep.GuestRefreshesDue;
                simCtrl.ConsumePlannedOverride();
                uint32_t stepsThisPass = 0U;
                bool lastComp = false;
                double passWork = 0.0;
                for (uint32_t r = 0U; r < due; ++r) {
                    const double sMs = (t >= spikeStartMs && t <= spikeStartMs + 1000.0) ? 24.0 : 11.0;
                    const double dt = (parity == 0U) ? 2.75 : (sMs - 2.75);
                    if (parity == 0U) {
                        parity = 1U;
                        lastComp = false;
                    } else {
                        parity = 0U;
                        ++stepNum;
                        ++stepsThisPass;
                        lastComp = true;
                    }
                    t += dt;
                    passWork += dt;
                }
                const bool pair = simCtrl.DecidePairPass(true, due, stepsThisPass > 0U,
                                                         stepsThisPass, lastComp, passWork);
                if (t < renderBusy) t = renderBusy;
                const double rStart = std::max(t, renderBusy);
                while (nextVb < rStart + 8.0 - 1e-6) nextVb += kP;
                const double vb1 = nextVb;
                nextVb += kP;
                auto recordPose = [&](double pose) {
                    if (t >= 1500.0) {
                        if (prevPose >= 0.0) {
                            const double d = pose - prevPose;
                            if (std::fabs(d) < 1e-6) ++freezes;
                            if (d >= 0.99) ++jumps;
                        }
                        prevPose = pose;
                    }
                };
                recordPose(stepsThisPass > 0U ? (static_cast<double>(stepNum) - 0.5)
                                              : static_cast<double>(stepNum));
                if (pair) {
                    const double vb2 = nextVb;
                    nextVb += kP;
                    recordPose(static_cast<double>(stepNum));
                    renderBusy = vb2;
                    if (t >= 6000.0) ++finalPairs;
                } else {
                    renderBusy = vb1;
                }
            }
            if (freezes != 0U) {
                throw std::runtime_error("W1-1 flower spike produced frozen duplicate pictures: " +
                                         std::to_string(freezes));
            }
            if (jumps != 0U) {
                throw std::runtime_error("W1-1 flower spike produced frame jumps: " +
                                         std::to_string(jumps));
            }
            if (finalPairs != 0U || simCtrl.InPairMode()) {
                throw std::runtime_error("pair cadence did not cleanly return to 1-refresh mode after spike");
            }
        }

        // Sleep/Wake, HOME return, or Dock/Undock discontinuity (>= 100 ms gap):
        // must cleanly resync with 1 refresh at mid-bucket (0.5) from both normal
        // mode (never tripping pair mode) and active pair mode (cleanly exiting).
        {
            Sm3dlNativeGame::NativePairCadenceController sleepCtrl;
            const auto wakeNormal = sleepCtrl.PlanRefresh(true, 180.0, 0.5); // 3-second pause
            if (!wakeNormal.Active || wakeNormal.Due != 1U || wakeNormal.NextPhase != 0.5) {
                throw std::runtime_error("normal-mode sleep/wake did not resync cleanly to due=1, phase=0.5");
            }
            sleepCtrl.ConsumePlannedOverride();
            if (sleepCtrl.DecidePairPass(true, 1U, false, 0U, false, 8.0) || sleepCtrl.InPairMode()) {
                throw std::runtime_error("normal-mode sleep/wake falsely entered pair mode");
            }

            // Now enter pair mode on a real catch-up (2.0 refreshes on even parity),
            // then simulate a 1-second HOME/dock discontinuity (60 refreshes).
            const auto enterPlan = sleepCtrl.PlanRefresh(true, 2.0, 0.5);
            // Odd parity first (1 refresh completes step), then even parity catch-up.
            if (enterPlan.Due != 1U) {
                throw std::runtime_error("expected odd-parity deferral before pair entry");
            }
            sleepCtrl.ConsumePlannedOverride();
            (void)sleepCtrl.DecidePairPass(true, 1U, true, 1U, true, 24.0);
            const auto evenEnter = sleepCtrl.PlanRefresh(true, 2.0, 0.5);
            if (evenEnter.Due != 2U) {
                throw std::runtime_error("expected even-parity pair entry");
            }
            sleepCtrl.ConsumePlannedOverride();
            if (!sleepCtrl.DecidePairPass(true, 2U, true, 1U, true, 24.0) || !sleepCtrl.InPairMode()) {
                throw std::runtime_error("failed to enter pair mode before sleep test");
            }
            const auto wakePair = sleepCtrl.PlanRefresh(true, 60.0, 0.5);
            if (!wakePair.Active || wakePair.Due != 1U || wakePair.NextPhase != 0.5) {
                throw std::runtime_error("pair-mode sleep/wake did not resync cleanly to due=1, phase=0.5");
            }
            sleepCtrl.ConsumePlannedOverride();
            if (sleepCtrl.DecidePairPass(true, 1U, false, 0U, false, 8.0) || sleepCtrl.InPairMode()) {
                throw std::runtime_error("pair-mode sleep/wake remained stuck in pair mode");
            }
        }

        // Regression test (rc.13 W1-3 / Title Intro 3:2 collapse & 1.11x speedup):
        // When catch-up triggers with total = 1.90 refreshes on even parity, NextPhase
        // must conserve exact refreshes (clamp(total - 2.0, 0.0, 0.85) == 0.0), NOT
        // inject +0.50 phantom refreshes (which created a guest_fps=66.33 limit cycle).
        // And split 2-refresh parity (1 step completed + 1 trailing non-step refresh)
        // must set mNextRefreshCompletesStep = true so the next frame does not drift.
        {
            Sm3dlNativeGame::NativePairCadenceController catchUpCtrl;
            const auto p = catchUpCtrl.PlanRefresh(true, 1.40, 0.50);
            if (!p.Active || p.Due != 2U || p.NextPhase > 1e-6) {
                throw std::runtime_error("catch-up due=2 invented phantom phase instead of conserving refreshes");
            }
            catchUpCtrl.ConsumePlannedOverride();
            // Simulate a split 2-refresh pass where refresh 0 completed a step
            // and refresh 1 was the first half of the next step (lastRefreshCompletedStep=false).
            (void)catchUpCtrl.DecidePairPass(true, 2U, true, 1U, false, 15.0);
            // Next catch-up must recognise odd parity (1 refresh left to complete the step)
            // and defer to due=1 instead of running due=2 across step boundaries.
            const auto pNext = catchUpCtrl.PlanRefresh(true, 1.50, 0.50);
            if (!pNext.Active || pNext.Due != 1U) {
                throw std::runtime_error("split 2-refresh pass lost odd-parity tracking");
            }
        }

        // Regression test (proactive slow-step pair entry & low-latency single hold):
        // When a heavy 30 Hz stage takes 20.5 ms/step (3.5 + 17.0 ms) with fdel=0,
        // single-mode elapsed stays below 1.85 refreshes, so wall-clock catch-up
        // alone would trap it in Single mode. Proactive slow-step detection must
        // enter Pair mode cleanly on slow step #3 (zero skips, zero duplicates),
        // keep 12-14 ms single-refresh stages in low-latency Single mode, ignore
        // 60 Hz consecutive-step screens and loading stretches, and exit cleanly
        // back to Single mode after 15 fast steps (<= 16.5 ms).
        {
            Sm3dlNativeGame::NativePairCadenceController slowCtrl;
            // Steps 1 & 2: slow 30 Hz steps (3.5 + 17.0 = 20.5 ms) -> streak=1, 2, no pair yet.
            for (uint32_t s = 1U; s < Sm3dlNativeGame::NativePairCadenceController::kDefaultSlowStreakToEnter; ++s) {
                if (slowCtrl.DecidePairPass(true, 1U, false, 0U, false, 3.5) || slowCtrl.InPairMode()) {
                    throw std::runtime_error("non-step refresh must not enter pair mode");
                }
                if (slowCtrl.DecidePairPass(true, 1U, true, 1U, true, 17.0) || slowCtrl.InPairMode() ||
                    slowCtrl.SlowStreak() != s) {
                    throw std::runtime_error("early slow step should increment slowStreak without entering pair mode");
                }
            }
            // Step 3: third consecutive slow 30 Hz step -> enters pair mode on step-complete!
            if (slowCtrl.DecidePairPass(true, 1U, false, 0U, false, 3.5) || slowCtrl.InPairMode()) {
                throw std::runtime_error("third non-step refresh must keep streak and stay single");
            }
            if (!slowCtrl.DecidePairPass(true, 1U, true, 1U, true, 17.0) || !slowCtrl.InPairMode()) {
                throw std::runtime_error("third consecutive slow 30 Hz step must proactively enter pair mode");
            }
            // Next frame must plan even-parity due=2 with mid-bucket phase 0.5.
            const auto pairPlan = slowCtrl.PlanRefresh(true, 1.0, 0.5);
            if (!pairPlan.Active || pairPlan.Due != 2U || pairPlan.NextPhase != 0.5) {
                throw std::runtime_error("proactive pair mode must immediately plan due=2 at phase 0.5");
            }
            // Stay in pair mode while heavy, then cleanly exit after 15 fast steps
            // including medium stages whose 2-refresh sum is 15.5 ms (<= 16.5 ms).
            if (!slowCtrl.DecidePairPass(true, 2U, true, 1U, true, 20.5) || !slowCtrl.InPairMode()) {
                throw std::runtime_error("heavy pair step must stay in pair mode");
            }
            for (uint32_t i = 0U; i < Sm3dlNativeGame::NativePairCadenceController::kDefaultFastStreakToExit; ++i) {
                const bool paired = slowCtrl.DecidePairPass(true, 2U, true, 1U, true, 15.5);
                if (i + 1U < Sm3dlNativeGame::NativePairCadenceController::kDefaultFastStreakToExit) {
                    if (!paired || slowCtrl.ExitPending()) {
                        throw std::runtime_error("proactive pair mode exited prematurely");
                    }
                } else {
                    if (paired || !slowCtrl.ExitPending()) {
                        throw std::runtime_error("proactive pair mode did not request clean exit after fast streak");
                    }
                }
            }
            const auto exitPlan = slowCtrl.PlanRefresh(true, 1.0, 0.5);
            if (!exitPlan.Active || exitPlan.Due != 1U || exitPlan.NextPhase != 0.5) {
                throw std::runtime_error("proactive pair exit must return due=1 at phase 0.5");
            }
            slowCtrl.ConsumePlannedOverride();
            if (slowCtrl.InPairMode() || slowCtrl.ExitPending()) {
                throw std::runtime_error("proactive pair exit did not clear pair state");
            }

            // 60 Hz consecutive-step screen (every single refresh completes a step):
            // even with 20 ms work, must never enter 30 Hz pair mode.
            Sm3dlNativeGame::NativePairCadenceController sixtyCtrl;
            for (int i = 0; i < 10; ++i) {
                if (sixtyCtrl.DecidePairPass(true, 1U, true, 1U, true, 20.0) || sixtyCtrl.InPairMode()) {
                    throw std::runtime_error("60 Hz consecutive-step screen falsely entered 30 Hz pair mode");
                }
            }

            // Medium 12-14 ms single-refresh stages (4.0 + 13.5 = 17.5 ms across
            // two 16.67 ms frames) must stay in low-latency Single mode indefinitely,
            // while a single step refresh >= 16.0 ms (1.0 + 16.2 = 17.2 ms) enters
            // Pair mode cleanly after 3 consecutive steps.
            Sm3dlNativeGame::NativePairCadenceController borderCtrl;
            for (int i = 0; i < 10; ++i) {
                (void)borderCtrl.DecidePairPass(true, 1U, false, 0U, false, 4.0);
                if (borderCtrl.DecidePairPass(true, 1U, true, 1U, true, 13.5) || borderCtrl.InPairMode() ||
                    borderCtrl.SlowStreak() != 0U) {
                    throw std::runtime_error("17.5 ms medium step (13.5 ms single refresh) must stay in single mode");
                }
            }
            (void)borderCtrl.DecidePairPass(true, 1U, false, 0U, false, 1.0);
            if (borderCtrl.DecidePairPass(true, 1U, true, 1U, true, 16.2) || borderCtrl.InPairMode() ||
                borderCtrl.SlowStreak() != 1U) {
                throw std::runtime_error("first 16.2 ms step refresh should increment slow streak to 1");
            }
            (void)borderCtrl.DecidePairPass(true, 1U, false, 0U, false, 1.0);
            if (borderCtrl.DecidePairPass(true, 1U, true, 1U, true, 16.2) || borderCtrl.InPairMode() ||
                borderCtrl.SlowStreak() != 2U) {
                throw std::runtime_error("second 16.2 ms step refresh should increment slow streak to 2");
            }
            (void)borderCtrl.DecidePairPass(true, 1U, false, 0U, false, 1.0);
            if (!borderCtrl.DecidePairPass(true, 1U, true, 1U, true, 16.2) || !borderCtrl.InPairMode()) {
                throw std::runtime_error("third 16.2 ms step refresh must proactively enter pair mode");
            }

            // Loading stretch (2+ consecutive non-step refreshes) must clear slow accumulator.
            Sm3dlNativeGame::NativePairCadenceController loadCtrl;
            (void)loadCtrl.DecidePairPass(true, 1U, false, 0U, false, 4.0);
            (void)loadCtrl.DecidePairPass(true, 1U, true, 1U, true, 17.0); // streak=1
            (void)loadCtrl.DecidePairPass(true, 1U, false, 0U, false, 20.0);
            (void)loadCtrl.DecidePairPass(true, 1U, false, 0U, false, 20.0); // loading stretch resets streak
            if (loadCtrl.DecidePairPass(true, 1U, true, 1U, true, 20.0) || loadCtrl.InPairMode()) {
                throw std::runtime_error("loading stretch falsely triggered proactive pair mode");
            }
        }

        // Universal mid-bucket steady pacing (PlanSteadyPacedRefreshes):
        // Covers native 60 Hz titles, 30 FPS mode, early_frame_slot, and desktop 60/30 Hz.
        {
            // 1. Native 60 Hz across 10,000 frames on a 59.94 Hz docked TV:
            //    0 due=0 repeats and 0 due=2 superseded frames.
            Sm3dlNativeGame::NativePresentationScheduler tvSched(60U);
            (void)tvSched.Advance(0.0);
            constexpr double kTvPeriodSec = 1001.0 / 60000.0;
            for (int f = 0; f < 10000; ++f) {
                const auto state = tvSched.CaptureState();
                const auto plan = Sm3dlNativeGame::PlanSteadyPacedRefreshes(
                    60U, kTvPeriodSec * 60.0, state.GuestRefreshPhase);
                if (!plan.Active || plan.Due != 1U || plan.Dropped != 0U) {
                    throw std::runtime_error("steady 60 Hz TV drifted into non-1 refresh at f=" +
                                             std::to_string(f));
                }
                const auto step = tvSched.AdvanceWithDecision(
                    kTvPeriodSec, {plan.Due, plan.Dropped, plan.NextPhase});
                if (step.GuestRefreshesDue != 1U) {
                    throw std::runtime_error("steady 60 Hz TV scheduler emitted non-1 refresh");
                }
            }

            // 2. Native 60 Hz with handheld microsecond VSync slew jitter (16666.5..16666.8 us)
            //    and +/- 1.5 ms host sleep jitter, plus recovery right after a 21 ms / 34 ms hitch:
            //    reproduces the old 0-then-2 cliff oscillation and proves 0 repeats / 0 superseded.
            Sm3dlNativeGame::NativePresentationScheduler jitterSched(60U);
            (void)jitterSched.Advance(0.0);
            uint32_t rng = 0x51A7BEEFU;
            for (int f = 0; f < 10000; ++f) {
                rng = rng * 1664525U + 1013904223U;
                const double jitterMs =
                    (f < 2000)
                        ? ((static_cast<double>(rng & 0xFFFFU) / 65535.0 - 0.5) * 0.04) // +/- 20 us slew
                        : ((static_cast<double>(rng & 0xFFFFU) / 65535.0 - 0.5) * 3.0); // +/- 1.5 ms jitter
                const double elapsedSec = (1000.0 / 60.0 + jitterMs) / 1000.0;
                const auto state = jitterSched.CaptureState();
                const auto plan = Sm3dlNativeGame::PlanSteadyPacedRefreshes(
                    60U, elapsedSec * 60.0, state.GuestRefreshPhase);
                if (!plan.Active || plan.Due != 1U || plan.Dropped != 0U) {
                    throw std::runtime_error("steady 60 Hz jitter produced non-1 refresh at f=" +
                                             std::to_string(f));
                }
                (void)jitterSched.AdvanceWithDecision(
                    elapsedSec, {plan.Due, plan.Dropped, plan.NextPhase});
            }

            // 3. Recovery from a genuine 34 ms stall (elapsed=2.04 refreshes) must catch up once
            //    and immediately stay away from the 0.0 cliff (no subsequent 0-then-2 jitter).
            const auto hitchState = jitterSched.CaptureState();
            const auto hitchPlan = Sm3dlNativeGame::PlanSteadyPacedRefreshes(
                60U, 2.04, hitchState.GuestRefreshPhase);
            if (!hitchPlan.Active || hitchPlan.Due != 2U || hitchPlan.NextPhase < 0.0 ||
                hitchPlan.NextPhase > 0.85) {
                throw std::runtime_error("steady 60 Hz hitch catch-up returned invalid phase");
            }
            (void)jitterSched.AdvanceWithDecision(
                2.04 / 60.0, {hitchPlan.Due, hitchPlan.Dropped, hitchPlan.NextPhase});
            for (int f = 0; f < 200; ++f) {
                const double shortTickSec = 16.665 / 1000.0;
                const auto st = jitterSched.CaptureState();
                const auto pl = Sm3dlNativeGame::PlanSteadyPacedRefreshes(
                    60U, shortTickSec * 60.0, st.GuestRefreshPhase);
                if (!pl.Active || pl.Due != 1U) {
                    throw std::runtime_error("post-hitch 60 Hz recovery oscillated into non-1 refresh");
                }
                (void)jitterSched.AdvanceWithDecision(shortTickSec, {pl.Due, pl.Dropped, pl.NextPhase});
            }

            // 4. Paced 30 FPS mode (TargetRateHz == 30) across 5,000 frames on 59.94 Hz TV and
            //    +/- 3 ms jitter must always emit exactly 2 guest refreshes (never splitting a 30 Hz step).
            Sm3dlNativeGame::NativePresentationScheduler sched30(30U);
            (void)sched30.Advance(0.0);
            for (int f = 0; f < 5000; ++f) {
                rng = rng * 1664525U + 1013904223U;
                const double jitterMs =
                    (static_cast<double>(rng & 0xFFFFU) / 65535.0 - 0.5) * 6.0; // +/- 3.0 ms
                const double elapsedSec = (2002.0 / 60000.0) + jitterMs / 1000.0;
                const auto st = sched30.CaptureState();
                const auto pl = Sm3dlNativeGame::PlanSteadyPacedRefreshes(
                    30U, elapsedSec * 60.0, st.GuestRefreshPhase);
                if (!pl.Active || pl.Due != 2U || pl.Dropped != 0U) {
                    throw std::runtime_error("steady 30 Hz mode split step into non-2 refreshes at f=" +
                                             std::to_string(f));
                }
                (void)sched30.AdvanceWithDecision(elapsedSec, {pl.Due, pl.Dropped, pl.NextPhase});
            }

            // 5. Native 60 Hz titles (allowDoubleCatchUp=false) must never run
            //    2 refreshes in one 16.67 ms frame after a stage-load hitch; they
            //    drop excess debt once and immediately resume 1 refresh at mid-bucket.
            {
                const auto noDouble = Sm3dlNativeGame::PlanSteadyPacedRefreshes(
                    60U, 2.88, 0.5, /*allowDoubleCatchUp=*/false);
                if (!noDouble.Active || noDouble.Due != 1U || noDouble.Dropped != 2U ||
                    std::fabs(noDouble.NextPhase - 0.5) > 1.0e-9) {
                    throw std::runtime_error("native 60 Hz catch-up cap failed after 48 ms hitch");
                }
            }

            // 6. Higher refresh rates (120 Hz) and unlimited (0 Hz) stay inactive so raw scheduler handles them.
            if (Sm3dlNativeGame::PlanSteadyPacedRefreshes(120U, 0.5, 0.0).Active ||
                Sm3dlNativeGame::PlanSteadyPacedRefreshes(0U, 1.0, 0.0).Active) {
                throw std::runtime_error("PlanSteadyPacedRefreshes must only activate for 60/30 Hz");
            }
        }

        // 33.0 ms guest step timer vs 16.667 ms host VBlank drift in pair mode:
        // Across 50 steps (99 VBlanks), the ~0.333 ms/step drift causes refresh 0
        // to complete a step once every ~50 steps. Breaking the refresh loop after
        // refresh 0 and accepting that isolated 1-refresh slip whole step keeps
        // pairPass == true on ALL 50/50 steps with 0 cadence collapses and 0 vb=3 spikes.
        {
            Sm3dlNativeGame::NativePairCadenceController driftCtrl;
            // Enter pair mode on an even-parity slow step.
            if (!driftCtrl.DecidePairPass(true, 2U, true, 1U, true, 22.0) || !driftCtrl.InPairMode()) {
                throw std::runtime_error("drift simulation failed to enter pair mode");
            }
            constexpr double kVblankMs = 1000.0 / 60.0;
            constexpr double kGuestStepMs = 33.0;
            double guestTimerMs = 0.0;
            uint32_t slipSteps = 0U;
            uint32_t totalVblanksConsumed = 0U;
            // Run 101 steps (200 VBlanks, crossing 2 full 33.0ms parity-slip cycles
            // at steps 49 and 99, ending on a normal 2-refresh step 100).
            for (int stepIdx = 0; stepIdx < 101; ++stepIdx) {
                const auto plan = driftCtrl.PlanRefresh(true, 2.0, 0.5);
                if (!plan.Active || plan.Due != 2U) {
                    throw std::runtime_error("pair cadence collapsed during 33.0ms drift at step " +
                                             std::to_string(stepIdx));
                }
                driftCtrl.ConsumePlannedOverride();
                uint32_t refreshesRun = 0U;
                uint32_t stepsDone = 0U;
                bool lastCompleted = false;
                for (uint32_t r = 0U; r < plan.Due; ++r) {
                    ++refreshesRun;
                    ++totalVblanksConsumed;
                    guestTimerMs += kVblankMs;
                    const bool completed = (guestTimerMs + 1.0e-6 >= kGuestStepMs);
                    if (completed) {
                        guestTimerMs -= kGuestStepMs;
                        ++stepsDone;
                    }
                    lastCompleted = completed;
                    // Mirrors breakPairEarlyStep in the runtime refresh loop.
                    if (driftCtrl.InPairMode() && r == 0U && refreshesRun == 1U &&
                        stepsDone == 1U && lastCompleted && r + 1U < plan.Due) {
                        ++slipSteps;
                        break;
                    }
                }
                const double workMs = (refreshesRun == 1U) ? 14.0 : 21.0;
                const bool pairPass = driftCtrl.DecidePairPass(
                    true, refreshesRun, stepsDone > 0U, stepsDone, lastCompleted, workMs);
                if (!pairPass || !driftCtrl.InPairMode()) {
                    throw std::runtime_error("33.0ms drift broke pairPass at step " +
                                             std::to_string(stepIdx));
                }
                if (stepsDone != 1U) {
                    throw std::runtime_error("33.0ms drift ran unexpected step count at step " +
                                             std::to_string(stepIdx));
                }
            }
            if (slipSteps != 2U || totalVblanksConsumed != 200U) {
                throw std::runtime_error("33.0ms drift simulation expected 2 slip steps over 200 VBlanks");
            }
            // Two consecutive 1-refresh steps (genuine 60 Hz screen) must exit pair mode cleanly.
            if (!driftCtrl.DecidePairPass(true, 1U, true, 1U, true, 14.0) || !driftCtrl.InPairMode()) {
                throw std::runtime_error("first isolated 1-refresh slip step should stay in pair mode");
            }
            if (driftCtrl.DecidePairPass(true, 1U, true, 1U, true, 14.0) || driftCtrl.InPairMode()) {
                throw std::runtime_error("two consecutive 1-refresh steps must exit pair mode for 60 Hz");
            }
        }
    }
}
