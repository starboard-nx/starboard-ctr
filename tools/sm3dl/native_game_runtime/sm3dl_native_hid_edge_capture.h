#pragma once

// Zero-drop 200 Hz rapid button-mash capture and sub-frame FIFO edge extraction
// shared across all Starboard CTR titles (30 Hz and 60 Hz).
//
// Two pure, allocation-free primitives:
// 1. StepButtonEdgeLatch:
//    Bit-parallel 32-bit edge latch keyed to guest step commits (committed ONLY
//    when a host frame completes a guest step, so 30 Hz titles hold edges across
//    their non-step VBlank automatically while 60 Hz titles commit every VBlank).
//    - Never drops a brief tap (0 -> 1 -> 0) between steps.
//    - Never drops a rapid mash (1 -> 0 -> 1) between steps: when hid:USER
//      emits >= 2 sub-step ring samples per refresh, PendingRePressMask lets
//      the host inject 0 on earlier ring entries and 1 on the final entry so
//      every 30 Hz step observes a fresh rising edge (33.3 ms cycle = 30 Hz);
//      when < 2 ring samples are available, ResolveForRefresh falls back to
//      injecting a clean 0 release on the current step while keeping the
//      pending rise armed for the next step (15 Hz on 30 Hz titles).
//    - Leaves continuous holds (1, 1, 1, ...) and releases (1 -> 0) untouched.
// 2. ExtractChronologicalFifoEdges:
//    Scans a newest-first 16-entry hardware FIFO ring (samplingNumber, buttons)
//    chronologically since the previous sampling number, extracting rising/falling
//    edge masks plus up to 4 chronological sub-frame samples for shared_memory:hid,
//    while safely resetting on controller switch or sampling-number discontinuities.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace Sm3dlNativeGame {

class StepButtonEdgeLatch {
  public:
    void Reset(uint32_t physicalNow = 0U) noexcept {
        mPrevPhysical = physicalNow;
        mLastStepDelivered = physicalNow;
        mPendingRise = 0U;
        mPendingFall = 0U;
    }

    void ObservePoll(uint32_t physicalNow,
                     uint32_t fifoRising = 0U,
                     uint32_t fifoFalling = 0U) noexcept {
        mPendingRise |= fifoRising | (physicalNow & ~mPrevPhysical);
        mPendingFall |= fifoFalling | (~physicalNow & mPrevPhysical);
        mPrevPhysical = physicalNow;
    }

    [[nodiscard]] uint32_t ResolveForRefresh(uint32_t physicalNow,
                                             uint32_t eligibleMask) const noexcept {
        const uint32_t passthrough = physicalNow & ~eligibleMask;
        const uint32_t wasZero = eligibleMask & ~mLastStepDelivered;
        const uint32_t wasOne = eligibleMask & mLastStepDelivered;
        // Eligible bits last delivered as 0 deliver 1 if physically held now OR
        // if a rising edge occurred since the last committed step.
        const uint32_t outFromZero = wasZero & (physicalNow | mPendingRise);
        // Eligible bits last delivered as 1 stay 1 only while physically held
        // with no intervening fall; if a rapid release+repress occurred
        // (1 -> 0 -> 1), emit 0 this step so the guest observes the release edge.
        const uint32_t outFromOne = wasOne & physicalNow & ~mPendingFall;
        return passthrough | outFromZero | outFromOne;
    }

    // Eligible bits last delivered as 1 that are physically pressed again after
    // an intervening release (1 -> 0 -> 1). When hid:USER writes >= 2 ring
    // entries in the current refresh, the host injects 0 on earlier entries and
    // 1 on the final entry, then commits 1 so consecutive 30 Hz steps each
    // observe a fresh rising edge (33.3 ms cycle instead of 66.7 ms).
    [[nodiscard]] uint32_t PendingRePressMask(uint32_t physicalNow,
                                              uint32_t eligibleMask) const noexcept {
        const uint32_t wasOne = eligibleMask & mLastStepDelivered;
        return wasOne & physicalNow & mPendingFall;
    }

    void CommitStep(uint32_t deliveredMask, uint32_t eligibleMask) noexcept {
        const uint32_t deliveredEligible = deliveredMask & eligibleMask;
        const uint32_t clearedEligible = (~deliveredMask) & eligibleMask;
        mLastStepDelivered =
            (mLastStepDelivered & ~eligibleMask) | deliveredEligible;
        // Committing a 1 clears both pending rise and fall so a short 0->1->0
        // tap does not leave a stale fall that would bounce the next hold.
        mPendingRise &= ~deliveredEligible;
        mPendingFall &= ~deliveredEligible;
        // Committing a 0 clears pending fall, while keeping pending rise (and
        // arming it if the button is still physically held after an injected
        // release) so the very next step immediately delivers the re-press.
        mPendingFall &= ~clearedEligible;
        mPendingRise |= (clearedEligible & mPrevPhysical);
    }

    [[nodiscard]] uint32_t PrevPhysical() const noexcept { return mPrevPhysical; }
    [[nodiscard]] uint32_t LastStepDelivered() const noexcept { return mLastStepDelivered; }
    [[nodiscard]] uint32_t PendingRise() const noexcept { return mPendingRise; }
    [[nodiscard]] uint32_t PendingFall() const noexcept { return mPendingFall; }

  private:
    uint32_t mPrevPhysical = 0U;
    uint32_t mLastStepDelivered = 0U;
    uint32_t mPendingRise = 0U;
    uint32_t mPendingFall = 0U;
};

struct FifoButtonSample {
    uint64_t SamplingNumber = 0U;
    uint32_t Buttons = 0U;
};

struct FifoEdgeExtractResult {
    static constexpr size_t kMaxSubFrameSamples = 4U;

    uint32_t LatestButtons = 0U;
    uint32_t RisingEdges = 0U;
    uint32_t FallingEdges = 0U;
    std::array<uint32_t, kMaxSubFrameSamples> SubFrameSamples{};
    size_t SubFrameCount = 0U;
    bool HasSamples = false;
    bool DiscontinuityReset = false;
};

struct FifoEdgeCursor {
    bool HasLast = false;
    uint64_t LastSamplingNumber = 0U;
    uint32_t LastButtons = 0U;

    void Reset() noexcept {
        HasLast = false;
        LastSamplingNumber = 0U;
        LastButtons = 0U;
    }
};

// Scans a newest-first FIFO ring slice (index 0 = newest, size-1 = oldest)
// chronologically since cursor.LastSamplingNumber. Safely resets on initial
// seed, sampling-number wrap/decrease (controller switch), or huge jumps
// (> 2000 samples, e.g. > 10 s suspend).
[[nodiscard]] inline FifoEdgeExtractResult ExtractChronologicalFifoEdges(
    std::span<const FifoButtonSample> newestFirst,
    FifoEdgeCursor& cursor,
    bool advanceCursor = true) noexcept {
    constexpr uint64_t kMaxContinuousSamplingJump = 2000U;
    FifoEdgeExtractResult result{};
    if (newestFirst.empty()) {
        return result;
    }
    result.HasSamples = true;
    const auto& newest = newestFirst[0];
    if (!cursor.HasLast) {
        result.LatestButtons = newest.Buttons;
        result.SubFrameSamples[0] = newest.Buttons;
        result.SubFrameCount = 1U;
        if (advanceCursor) {
            cursor.HasLast = true;
            cursor.LastSamplingNumber = newest.SamplingNumber;
            cursor.LastButtons = newest.Buttons;
        }
        return result;
    }
    if (newest.SamplingNumber < cursor.LastSamplingNumber ||
        (newest.SamplingNumber - cursor.LastSamplingNumber) > kMaxContinuousSamplingJump) {
        result.DiscontinuityReset = true;
        result.LatestButtons = newest.Buttons;
        result.RisingEdges = newest.Buttons & ~cursor.LastButtons;
        result.FallingEdges = ~newest.Buttons & cursor.LastButtons;
        result.SubFrameSamples[0] = newest.Buttons;
        result.SubFrameCount = 1U;
        if (advanceCursor) {
            cursor.LastSamplingNumber = newest.SamplingNumber;
            cursor.LastButtons = newest.Buttons;
        }
        return result;
    }
    if (newest.SamplingNumber == cursor.LastSamplingNumber) {
        result.LatestButtons = newest.Buttons;
        result.SubFrameSamples[0] = newest.Buttons;
        result.SubFrameCount = 1U;
        return result;
    }

    std::array<uint32_t, 16> chronological{};
    size_t chronoCount = 0U;
    uint32_t runningButtons = cursor.LastButtons;
    uint64_t maxSeenSampling = cursor.LastSamplingNumber;
    for (size_t i = newestFirst.size(); i-- > 0U;) {
        const auto& sample = newestFirst[i];
        if (sample.SamplingNumber <= maxSeenSampling) {
            continue;
        }
        const uint32_t current = sample.Buttons;
        result.RisingEdges |= current & ~runningButtons;
        result.FallingEdges |= ~current & runningButtons;
        if (chronoCount < chronological.size()) {
            chronological[chronoCount++] = current;
        }
        runningButtons = current;
        maxSeenSampling = sample.SamplingNumber;
    }

    result.LatestButtons = runningButtons;
    if (chronoCount == 0U) {
        result.SubFrameSamples[0] = newest.Buttons;
        result.SubFrameCount = 1U;
    } else if (chronoCount <= FifoEdgeExtractResult::kMaxSubFrameSamples) {
        for (size_t i = 0U; i < chronoCount; ++i) {
            result.SubFrameSamples[i] = chronological[i];
        }
        result.SubFrameCount = chronoCount;
    } else {
        // Compress > 4 chronological samples into <= 4 entries while preserving
        // state transitions and guaranteeing the last entry is the newest state.
        std::array<uint32_t, 16> transitions{};
        size_t transCount = 0U;
        for (size_t i = 0U; i < chronoCount; ++i) {
            if (transCount == 0U || transitions[transCount - 1U] != chronological[i]) {
                transitions[transCount++] = chronological[i];
            }
        }
        if (transCount <= FifoEdgeExtractResult::kMaxSubFrameSamples) {
            for (size_t i = 0U; i < transCount; ++i) {
                result.SubFrameSamples[i] = transitions[i];
            }
            result.SubFrameCount = transCount;
        } else {
            for (size_t i = 0U; i + 1U < FifoEdgeExtractResult::kMaxSubFrameSamples; ++i) {
                result.SubFrameSamples[i] = transitions[i];
            }
            result.SubFrameSamples[FifoEdgeExtractResult::kMaxSubFrameSamples - 1U] =
                chronological[chronoCount - 1U];
            result.SubFrameCount = FifoEdgeExtractResult::kMaxSubFrameSamples;
        }
    }

    if (advanceCursor) {
        cursor.LastSamplingNumber = maxSeenSampling;
        cursor.LastButtons = runningButtons;
    }
    return result;
}

// Maps Switch libnx HidNpadButton physical bit positions (bits 0..15) into the
// ThreeDsRecomp::Input::GamepadButton bitmask (0..16, matching SDL2's label-order
// Switch controller mapping registered in ConnectedPhysicalDeviceManager.cpp).
// When crossShoulders is true, physical L/R map to Triggers and ZL/ZR to Shoulders;
// when false, L/R map to Shoulders and ZL/ZR to Triggers 1:1 by label.
[[nodiscard]] constexpr uint32_t MapSwitchNpadButtonsToGamepadMask(
    uint64_t npadButtons, bool crossShoulders = true) noexcept {
    // libnx HidNpadButton bits 0..15:
    //   0=A, 1=B, 2=X, 3=Y, 4=StickL, 5=StickR, 6=L, 7=R,
    //   8=ZL, 9=ZR, 10=Plus, 11=Minus, 12=Left, 13=Up, 14=Right, 15=Down.
    // GamepadButton indices 0..16:
    //   0=A, 1=B, 2=X, 3=Y, 4=Back, 5=Guide, 6=Start, 7=LeftStick, 8=RightStick,
    //   9=LeftShoulder, 10=RightShoulder, 11=DpadUp, 12=DpadDown,
    //   13=DpadLeft, 14=DpadRight, 15=LeftTrigger, 16=RightTrigger.
    uint32_t mask = 0U;
    if ((npadButtons & (uint64_t{1U} << 0U)) != 0U) mask |= (uint32_t{1U} << 0U);   // A -> A
    if ((npadButtons & (uint64_t{1U} << 1U)) != 0U) mask |= (uint32_t{1U} << 1U);   // B -> B
    if ((npadButtons & (uint64_t{1U} << 2U)) != 0U) mask |= (uint32_t{1U} << 2U);   // X -> X
    if ((npadButtons & (uint64_t{1U} << 3U)) != 0U) mask |= (uint32_t{1U} << 3U);   // Y -> Y
    if ((npadButtons & (uint64_t{1U} << 4U)) != 0U) mask |= (uint32_t{1U} << 7U);   // StickL -> LeftStick
    if ((npadButtons & (uint64_t{1U} << 5U)) != 0U) mask |= (uint32_t{1U} << 8U);   // StickR -> RightStick
    if (crossShoulders) {
        if ((npadButtons & (uint64_t{1U} << 6U)) != 0U) mask |= (uint32_t{1U} << 15U);  // L -> LeftTrigger
        if ((npadButtons & (uint64_t{1U} << 7U)) != 0U) mask |= (uint32_t{1U} << 16U);  // R -> RightTrigger
        if ((npadButtons & (uint64_t{1U} << 8U)) != 0U) mask |= (uint32_t{1U} << 9U);   // ZL -> LeftShoulder
        if ((npadButtons & (uint64_t{1U} << 9U)) != 0U) mask |= (uint32_t{1U} << 10U);  // ZR -> RightShoulder
    } else {
        if ((npadButtons & (uint64_t{1U} << 6U)) != 0U) mask |= (uint32_t{1U} << 9U);   // L -> LeftShoulder
        if ((npadButtons & (uint64_t{1U} << 7U)) != 0U) mask |= (uint32_t{1U} << 10U);  // R -> RightShoulder
        if ((npadButtons & (uint64_t{1U} << 8U)) != 0U) mask |= (uint32_t{1U} << 15U);  // ZL -> LeftTrigger
        if ((npadButtons & (uint64_t{1U} << 9U)) != 0U) mask |= (uint32_t{1U} << 16U);  // ZR -> RightTrigger
    }
    if ((npadButtons & (uint64_t{1U} << 10U)) != 0U) mask |= (uint32_t{1U} << 6U);  // Plus -> Start
    if ((npadButtons & (uint64_t{1U} << 11U)) != 0U) mask |= (uint32_t{1U} << 4U);  // Minus -> Back
    if ((npadButtons & (uint64_t{1U} << 12U)) != 0U) mask |= (uint32_t{1U} << 13U); // Left -> DpadLeft
    if ((npadButtons & (uint64_t{1U} << 13U)) != 0U) mask |= (uint32_t{1U} << 11U); // Up -> DpadUp
    if ((npadButtons & (uint64_t{1U} << 14U)) != 0U) mask |= (uint32_t{1U} << 14U); // Right -> DpadRight
    if ((npadButtons & (uint64_t{1U} << 15U)) != 0U) mask |= (uint32_t{1U} << 12U); // Down -> DpadDown
    return mask;
}

enum class SwitchNpadStyleKind : uint8_t {
    None = 0,
    Handheld,
    FullKey,
    JoyDual,
    JoyLeft,
    JoyRight,
};

struct SwitchNpadMappedStick {
    int16_t LeftX = 0;
    int16_t LeftY = 0;
    int16_t RightX = 0;
    int16_t RightY = 0;
};

[[nodiscard]] constexpr bool IsSwitchNpadSidewaysStyle(SwitchNpadStyleKind style) noexcept {
    return style == SwitchNpadStyleKind::JoyLeft || style == SwitchNpadStyleKind::JoyRight;
}

// Maps Switch libnx HidNpadButton bits for upright (Handheld/FullKey/JoyDual)
// and single sideways Joy-Con (JoyLeft/JoyRight) styles into the 17-bit
// GamepadButton mask (0..16). Single sideways Joy-Cons map SL/SR to L/R
// shoulders, their sole menu button (Minus on JoyLeft, Plus on JoyRight) to
// Start (Pause), and stick click (StickL/StickR) to LeftStick ONLY. On a
// single sideways Joy-Con the stick click is reserved for the Starboard
// Settings shortcut (with a second controller's stick click, or with Minus /
// Plus on a lone Joy-Con; see SettingsMenu::Buttons::SideStick) and is
// stripped from gameplay (StripSingleJoyConSettingsStick), so it never
// emits D-pad Up or any in-game action. Note: Horizon's HidNpadJoyHoldType_Horizontal only sets the
// system pairing UI orientation; hidGetNpadStatesJoyLeft/Right always deliver
// raw unrotated hardware bits and raw vertical stick axes, so sideways
// rotation is always applied unconditionally.
[[nodiscard]] constexpr uint32_t MapSwitchNpadStyleButtonsToGamepadMask(
    uint64_t npadButtons,
    SwitchNpadStyleKind style,
    bool crossShoulders = true,
    bool horizonHorizontalHold = false) noexcept {
    (void)horizonHorizontalHold;
    if (style == SwitchNpadStyleKind::None) {
        return 0U;
    }
    if (!IsSwitchNpadSidewaysStyle(style)) {
        return MapSwitchNpadButtonsToGamepadMask(npadButtons, crossShoulders);
    }
    uint32_t mask = 0U;
    if (style == SwitchNpadStyleKind::JoyLeft) {
        // Quarter-turn counter-clockwise (rail on top):
        // Down -> A (right), Left -> B (bottom), Right -> X (top), Up -> Y (left).
        if ((npadButtons & (uint64_t{1U} << 15U)) != 0U) mask |= (uint32_t{1U} << 0U);  // Down -> A
        if ((npadButtons & (uint64_t{1U} << 12U)) != 0U) mask |= (uint32_t{1U} << 1U);  // Left -> B
        if ((npadButtons & (uint64_t{1U} << 14U)) != 0U) mask |= (uint32_t{1U} << 2U);  // Right -> X
        if ((npadButtons & (uint64_t{1U} << 13U)) != 0U) mask |= (uint32_t{1U} << 3U);  // Up -> Y
    } else {
        // JoyRight quarter-turn clockwise (rail on top):
        // X -> A (right), A -> B (bottom), Y -> X (top), B -> Y (left).
        if ((npadButtons & (uint64_t{1U} << 2U)) != 0U) mask |= (uint32_t{1U} << 0U);   // X -> A
        if ((npadButtons & (uint64_t{1U} << 0U)) != 0U) mask |= (uint32_t{1U} << 1U);   // A -> B
        if ((npadButtons & (uint64_t{1U} << 3U)) != 0U) mask |= (uint32_t{1U} << 2U);   // Y -> X
        if ((npadButtons & (uint64_t{1U} << 1U)) != 0U) mask |= (uint32_t{1U} << 3U);   // B -> Y
    }
    const bool sl = (style == SwitchNpadStyleKind::JoyLeft)
                        ? ((npadButtons & (uint64_t{1U} << 24U)) != 0U)
                        : ((npadButtons & (uint64_t{1U} << 26U)) != 0U);
    const bool sr = (style == SwitchNpadStyleKind::JoyLeft)
                        ? ((npadButtons & (uint64_t{1U} << 25U)) != 0U)
                        : ((npadButtons & (uint64_t{1U} << 27U)) != 0U);
    if (sl) mask |= (uint32_t{1U} << 9U);   // LeftShoulder
    if (sr) mask |= (uint32_t{1U} << 10U);  // RightShoulder
    if (style == SwitchNpadStyleKind::JoyLeft) {
        if ((npadButtons & (uint64_t{1U} << 11U)) != 0U) mask |= (uint32_t{1U} << 6U);  // Minus -> Start (Pause)
        if ((npadButtons & (uint64_t{1U} << 4U)) != 0U) {
            mask |= (uint32_t{1U} << 7U);  // StickL -> LeftStick only (Settings shortcut)
        }
    } else {
        if ((npadButtons & (uint64_t{1U} << 10U)) != 0U) mask |= (uint32_t{1U} << 6U);  // Plus -> Start (Pause)
        if ((npadButtons & (uint64_t{1U} << 5U)) != 0U) {
            mask |= (uint32_t{1U} << 7U);  // StickR -> LeftStick only (Settings shortcut)
        }
    }
    return mask;
}

// GamepadButton::LeftStick bit: the stick click of a single sideways Joy-Con.
inline constexpr uint32_t kSingleJoyConSettingsStickGamepadBit = uint32_t{1U} << 7U;

// True while a single sideways Joy-Con (JoyLeft/JoyRight) holds its stick
// click in a mapped GamepadButton mask. Upright styles (Handheld, FullKey,
// JoyDual) never qualify, so L3 alone on a regular controller never opens
// Settings.
[[nodiscard]] constexpr bool SingleJoyConSettingsStickHeld(
    uint32_t gamepadMask, SwitchNpadStyleKind style) noexcept {
    return IsSwitchNpadSidewaysStyle(style) &&
           (gamepadMask & kSingleJoyConSettingsStickGamepadBit) != 0U;
}

// GamepadButton::Start bit: a single sideways Joy-Con's menu button (Minus on
// a left Joy-Con, Plus on a right one).
inline constexpr uint32_t kSingleJoyConMenuButtonGamepadBit = uint32_t{1U} << 6U;

// Removes the Settings-reserved stick click from a single sideways Joy-Con's
// mapped GamepadButton mask before gameplay bindings (and Button Mapping
// capture) see it. While the stick click is held the menu button is left out
// too: stick click + Minus / Plus is a lone Joy-Con's Settings shortcut and
// must not pause the game. Upright styles are returned unchanged.
[[nodiscard]] constexpr uint32_t StripSingleJoyConSettingsStick(
    uint32_t gamepadMask, SwitchNpadStyleKind style) noexcept {
    if (!IsSwitchNpadSidewaysStyle(style)) return gamepadMask;
    if ((gamepadMask & kSingleJoyConSettingsStickGamepadBit) == 0U) return gamepadMask;
    return gamepadMask & ~(kSingleJoyConSettingsStickGamepadBit | kSingleJoyConMenuButtonGamepadBit);
}

[[nodiscard]] constexpr SwitchNpadMappedStick MapSwitchNpadStyleSticks(
    int32_t lx, int32_t ly, int32_t rx, int32_t ry,
    SwitchNpadStyleKind style,
    bool horizonHorizontalHold = false) noexcept {
    (void)horizonHorizontalHold;
    const auto clampAxis = [](int32_t v) noexcept -> int16_t {
        if (v < -32767) return -32767;
        if (v > 32767) return 32767;
        return static_cast<int16_t>(v);
    };
    if (style == SwitchNpadStyleKind::JoyLeft) {
        return {clampAxis(-ly), clampAxis(lx), 0, 0};
    }
    if (style == SwitchNpadStyleKind::JoyRight) {
        return {clampAxis(ry), clampAxis(-rx), 0, 0};
    }
    return {clampAxis(lx), clampAxis(ly), clampAxis(rx), clampAxis(ry)};
}

// Converts the 17-bit GamepadButton mask (bits 0..14 standard buttons, bit 15 =
// LeftTrigger, bit 16 = RightTrigger) into PollNativeA32Input's rawPadButtons
// layout (bits 0..14 buttons, bit 30 = LeftTrigger, bit 31 = RightTrigger).
[[nodiscard]] constexpr uint32_t GamepadMaskToRawSdlButtons(uint32_t gamepadMask) noexcept {
    uint32_t raw = gamepadMask & 0x7FFFU;
    if ((gamepadMask & (uint32_t{1U} << 15U)) != 0U) {
        raw |= (uint32_t{1U} << 30U);
    }
    if ((gamepadMask & (uint32_t{1U} << 16U)) != 0U) {
        raw |= (uint32_t{1U} << 31U);
    }
    return raw;
}

// Game-thread-only runtime state bridging window_input.cpp and window_frame.cpp.
struct HidEdgeCaptureRuntime {
    StepButtonEdgeLatch Latch;
    uint32_t LastRawPhysicalButtons = 0U;
    uint32_t LastNonPadButtons = 0U;
    uint32_t LastDeliveredButtons = 0U;
    uint32_t LastSubStepRePressMask = 0U;
    uint32_t LastEligibleMask = 0U;
    std::array<uint32_t, FifoEdgeExtractResult::kMaxSubFrameSamples> SubFrameButtons{};
    size_t SubFrameCount = 0U;
    uint32_t ConsecutiveNonStepRefreshes = 0U;
    bool InterruptedRefreshValid = false;
    uint32_t InterruptedRefreshDeliveredButtons = 0U;
    uint32_t InterruptedRefreshSubStepRePressMask = 0U;
    uint32_t InterruptedRefreshEligibleMask = 0U;

    void Reset(uint32_t physicalNow = 0U) noexcept {
        Latch.Reset(physicalNow);
        LastRawPhysicalButtons = physicalNow;
        LastNonPadButtons = 0U;
        LastDeliveredButtons = physicalNow;
        LastSubStepRePressMask = 0U;
        LastEligibleMask = 0U;
        SubFrameCount = 0U;
        ConsecutiveNonStepRefreshes = 0U;
        InterruptedRefreshValid = false;
        InterruptedRefreshDeliveredButtons = 0U;
        InterruptedRefreshSubStepRePressMask = 0U;
        InterruptedRefreshEligibleMask = 0U;
    }

    void NoteInterruptedRefresh() noexcept {
        InterruptedRefreshValid = true;
        InterruptedRefreshDeliveredButtons = LastDeliveredButtons;
        InterruptedRefreshSubStepRePressMask = LastSubStepRePressMask;
        InterruptedRefreshEligibleMask = LastEligibleMask;
    }

    // Commits an interrupted refresh that finished in `continuedGuestRefresh`
    // using the exact buttons delivered when that refresh started (preserving
    // any newer physical presses polled for the upcoming refresh), and returns
    // the freshly resolved button mask for the upcoming refresh.
    [[nodiscard]] uint32_t CommitInterruptedStepAndReResolve(uint32_t currentFrameButtons) noexcept {
        const uint32_t commitDelivered = InterruptedRefreshValid
            ? (InterruptedRefreshDeliveredButtons | InterruptedRefreshSubStepRePressMask)
            : (LastDeliveredButtons | LastSubStepRePressMask);
        const uint32_t commitEligible = InterruptedRefreshValid
            ? InterruptedRefreshEligibleMask
            : LastEligibleMask;
        Latch.CommitStep(commitDelivered, commitEligible);
        InterruptedRefreshValid = false;
        InterruptedRefreshDeliveredButtons = 0U;
        InterruptedRefreshSubStepRePressMask = 0U;
        InterruptedRefreshEligibleMask = 0U;
        LastSubStepRePressMask = 0U;
        ConsecutiveNonStepRefreshes = 0U;
        if (LastEligibleMask == 0U) {
            return currentFrameButtons;
        }
        const uint32_t resolved = Latch.ResolveForRefresh(LastRawPhysicalButtons, LastEligibleMask);
        LastDeliveredButtons = (LastDeliveredButtons & ~LastEligibleMask) | (resolved & LastEligibleMask);
        return (currentFrameButtons & ~LastEligibleMask) | (resolved & LastEligibleMask);
    }
};

[[nodiscard]] inline HidEdgeCaptureRuntime& SharedHidEdgeCaptureRuntime() noexcept {
    static HidEdgeCaptureRuntime runtime;
    return runtime;
}

} // namespace Sm3dlNativeGame
