#include "starboard_hd_rumble.h"
#include "starboard_title_hooks.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <mutex>
#include <string>

#if defined(__SWITCH__)
#include <switch.h>
#endif

namespace StarboardCtr {
namespace {

constexpr float kPi = 3.14159265358979323846F;

struct PresetSample {
    float AmpLow = 0.0F;
    float FreqLow = HdRumbleMixer::kNeutralFreqLowHz;
    float AmpHigh = 0.0F;
    float FreqHigh = HdRumbleMixer::kNeutralFreqHighHz;
};

[[nodiscard]] float Lerp(float a, float b, float t) noexcept {
    return a + (b - a) * std::clamp(t, 0.0F, 1.0F);
}

[[nodiscard]] float PresetDurationSeconds(HdRumblePreset preset) noexcept {
    switch (preset) {
    case HdRumblePreset::None:            return 0.0F;
    case HdRumblePreset::MicroTick:       return 0.032F;
    case HdRumblePreset::CoinSparkle:     return 0.062F;
    case HdRumblePreset::LightTap:        return 0.044F;
    case HdRumblePreset::CrispSnap:       return 0.048F;
    case HdRumblePreset::MediumImpact:    return 0.064F;
    case HdRumblePreset::HeavyThud:       return 0.110F;
    case HdRumblePreset::BreakShatter:    return 0.095F;
    case HdRumblePreset::Explosion:       return 0.240F;
    case HdRumblePreset::DamageHit:       return 0.145F;
    case HdRumblePreset::PowerUpSweep:    return 0.200F;
    case HdRumblePreset::GoalFanfare:     return 0.280F;
    case HdRumblePreset::WallClink:       return 0.052F;
    case HdRumblePreset::WarpShimmer:     return 0.160F;
    case HdRumblePreset::SettingsConfirm: return 0.038F;
    case HdRumblePreset::SoftLand:        return 0.046F;
    }
    return 0.0F;
}

[[nodiscard]] PresetSample EvaluatePreset(HdRumblePreset preset,
                                          float elapsedSec,
                                          float durationSec) noexcept {
    if (durationSec <= 0.0F || elapsedSec < 0.0F || elapsedSec >= durationSec) {
        return {};
    }
    const float u = std::clamp(elapsedSec / durationSec, 0.0F, 1.0F);
    const float fadeOut = 1.0F - u;
    const float smoothDecay = fadeOut * fadeOut;

    switch (preset) {
    case HdRumblePreset::None:
        return {};

    case HdRumblePreset::MicroTick: {
        const float env = std::sin(u * kPi);
        return {0.09F * env, 165.0F, 0.19F * env, 330.0F};
    }

    case HdRumblePreset::CoinSparkle: {
        // Two crisp bright metallic pips mimicking a coin chime.
        if (u < 0.36F) {
            const float e = std::sin((u / 0.36F) * kPi);
            return {0.08F * e, 175.0F, 0.22F * e, 360.0F};
        }
        if (u < 0.46F) {
            return {};
        }
        const float e = std::sin(((u - 0.46F) / 0.54F) * kPi);
        return {0.11F * e, 195.0F, 0.28F * e, 480.0F};
    }

    case HdRumblePreset::LightTap: {
        const float env = (u < 0.20F) ? (u / 0.20F) : fadeOut / 0.80F;
        return {0.22F * env, Lerp(170.0F, 135.0F, u),
                0.15F * env, Lerp(310.0F, 240.0F, u)};
    }

    case HdRumblePreset::CrispSnap: {
        const float attack = (u < 0.15F) ? (u / 0.15F) : 1.0F;
        const float env = attack * std::pow(fadeOut, 1.35F);
        return {0.26F * env, Lerp(175.0F, 130.0F, u),
                0.36F * env, Lerp(410.0F, 250.0F, u)};
    }

    case HdRumblePreset::MediumImpact: {
        const float env = (u < 0.12F) ? (u / 0.12F) : std::pow(1.0F - (u - 0.12F) / 0.88F, 1.3F);
        return {0.52F * env, Lerp(150.0F, 105.0F, u),
                0.28F * env, Lerp(310.0F, 195.0F, u)};
    }

    case HdRumblePreset::HeavyThud: {
        const float env = (u < 0.10F) ? (u / 0.10F) : std::pow(1.0F - (u - 0.10F) / 0.90F, 1.4F);
        return {0.76F * env, Lerp(128.0F, 72.0F, u),
                0.32F * env, Lerp(250.0F, 135.0F, u)};
    }

    case HdRumblePreset::BreakShatter: {
        // Initial crack + brief textured rubble rattle.
        const float crack = (u < 0.38F) ? std::sin((u / 0.38F) * kPi) : 0.0F;
        const float rubble = (u >= 0.32F)
            ? std::pow(1.0F - (u - 0.32F) / 0.68F, 1.2F) *
                  (0.65F + 0.35F * std::sin(u * 6.0F * kPi))
            : 0.0F;
        const float lowEnv = std::max(0.58F * crack, 0.38F * rubble);
        const float highEnv = std::max(0.42F * crack, 0.34F * rubble);
        return {lowEnv, Lerp(145.0F, 95.0F, u),
                highEnv, Lerp(380.0F, 210.0F, u)};
    }

    case HdRumblePreset::Explosion: {
        const float env = (u < 0.08F) ? (u / 0.08F) : std::pow(1.0F - (u - 0.08F) / 0.92F, 1.55F);
        const float flutter = 0.85F + 0.15F * std::sin(u * 9.0F * kPi);
        return {0.88F * env * flutter, Lerp(100.0F, 54.0F, u),
                0.44F * env * flutter, Lerp(220.0F, 110.0F, u)};
    }

    case HdRumblePreset::DamageHit: {
        // Two jarring staccato pulses to signal player hit clearly.
        float env = 0.0F;
        if (u < 0.42F) {
            env = std::sin((u / 0.42F) * kPi);
        } else if (u >= 0.52F) {
            env = 0.85F * std::sin(((u - 0.52F) / 0.48F) * kPi);
        }
        return {0.68F * env, Lerp(115.0F, 82.0F, u),
                0.44F * env, Lerp(285.0F, 185.0F, u)};
    }

    case HdRumblePreset::PowerUpSweep: {
        const float env = std::sin(u * kPi);
        const float shimmer = 0.80F + 0.20F * std::sin(u * 8.0F * kPi);
        return {0.38F * env, Lerp(130.0F, 215.0F, u),
                0.34F * env * shimmer, Lerp(260.0F, 510.0F, u)};
    }

    case HdRumblePreset::GoalFanfare: {
        if (u < 0.28F) {
            const float e = std::sin((u / 0.28F) * kPi);
            return {0.56F * e, 140.0F, 0.32F * e, 300.0F};
        }
        if (u < 0.38F) {
            return {};
        }
        const float v = (u - 0.38F) / 0.62F;
        const float e = std::sin(v * kPi);
        return {0.44F * e, Lerp(145.0F, 210.0F, v),
                0.38F * e, Lerp(290.0F, 480.0F, v)};
    }

    case HdRumblePreset::WallClink: {
        return {0.24F * smoothDecay, 165.0F,
                0.38F * smoothDecay, Lerp(470.0F, 340.0F, u)};
    }

    case HdRumblePreset::WarpShimmer: {
        const float env = std::sin(u * kPi);
        const float wave = 0.5F + 0.5F * std::sin(u * 6.0F * kPi);
        return {0.30F * env * (0.7F + 0.3F * wave), Lerp(145.0F, 195.0F, u),
                0.26F * env * (0.6F + 0.4F * wave), Lerp(300.0F, 420.0F, u)};
    }

    case HdRumblePreset::SettingsConfirm: {
        const float env = std::sin(u * kPi);
        return {0.22F * env, 160.0F, 0.26F * env, 320.0F};
    }

    case HdRumblePreset::SoftLand: {
        const float env = (u < 0.14F)
                              ? (u / 0.14F)
                              : std::pow(1.0F - (u - 0.14F) / 0.86F, 1.35F);
        return {0.42F * env, Lerp(155.0F, 105.0F, u),
                0.24F * env, Lerp(290.0F, 180.0F, u)};
    }
    }
    return {};
}

[[nodiscard]] HdRumbleMotorValues SanitizeMotor(HdRumbleMotorValues v) noexcept {
    if (!std::isfinite(v.AmpLow) || v.AmpLow <= 0.002F) {
        v.AmpLow = 0.0F;
        v.FreqLow = HdRumbleMixer::kNeutralFreqLowHz;
    } else {
        v.AmpLow = std::clamp(v.AmpLow, 0.0F, 1.0F);
        v.FreqLow = std::isfinite(v.FreqLow)
            ? std::clamp(v.FreqLow, HdRumbleMixer::kMinFreqLowHz, HdRumbleMixer::kMaxFreqLowHz)
            : HdRumbleMixer::kNeutralFreqLowHz;
    }
    if (!std::isfinite(v.AmpHigh) || v.AmpHigh <= 0.002F) {
        v.AmpHigh = 0.0F;
        v.FreqHigh = HdRumbleMixer::kNeutralFreqHighHz;
    } else {
        v.AmpHigh = std::clamp(v.AmpHigh, 0.0F, 1.0F);
        v.FreqHigh = std::isfinite(v.FreqHigh)
            ? std::clamp(v.FreqHigh, HdRumbleMixer::kMinFreqHighHz, HdRumbleMixer::kMaxFreqHighHz)
            : HdRumbleMixer::kNeutralFreqHighHz;
    }
    return v;
}

[[nodiscard]] std::string ReadConfigLine(const char* file, const char* env) {
#if defined(__SWITCH__)
    (void)env;
    std::ifstream in(GetTitleHooks().Identity.SwitchConfigPath(file), std::ios::binary);
    if (!in) return {};
    std::string line;
    std::getline(in, line);
    return line;
#else
    (void)file;
    const char* value = env != nullptr ? std::getenv(env) : nullptr;
    return value != nullptr ? std::string(value) : std::string{};
#endif
}

struct RuntimeState {
    static constexpr size_t kMaxDspBatchEvents = 48U;

    std::mutex Mutex;
    HdRumbleMixer Mixer;
    std::atomic<uint8_t> StrengthAtomic{static_cast<uint8_t>(RumbleStrength::Normal)};
    std::atomic<int> DebugLevelAtomic{0};
    std::atomic<bool> GameplaySuppressedAtomic{false};
    std::atomic<uint64_t> DspFrameCounterAtomic{0U};
    // -1 = unknown, 0 = external No1 controller, 1 = handheld rails.
    std::atomic<int> PreferHandheldAtomic{-1};
    std::mutex DspBatchMutex;
    std::array<DspVoiceStartInfo, kMaxDspBatchEvents> PendingDspEvents{};
    std::atomic<size_t> PendingDspCount{0U};
    bool Configured = false;
    bool NeedsReinit = false;

#if defined(__SWITCH__)
    static constexpr uint32_t kReinitThrottleTicks = 30U;

    struct DeviceGroup {
        std::array<HidVibrationDeviceHandle, 2> Handles{};
        s32 Count = 0;
        bool Initialized = false;
        bool HasMotor = false;
        bool Active = false;
        uint32_t LastInitAttemptTick = 0U;
        bool HasAttemptedInit = false;
    };

    uint32_t SwitchTickCount = 0U;
    int LastOperationMode = -1;
    DeviceGroup Handheld{};
    DeviceGroup FullKey{};
    DeviceGroup JoyDual{};
    DeviceGroup JoyLeft{};
    DeviceGroup JoyRight{};
    int LastActiveGroup = -1;

    static void ResetGroupState(DeviceGroup& group) noexcept {
        group.Count = 0;
        group.Initialized = false;
        group.HasMotor = false;
        group.Active = false;
        group.HasAttemptedInit = false;
    }

    static bool IsHandheldConnected() noexcept {
        if ((hidGetNpadStyleSet(HidNpadIdType_Handheld) &
             HidNpadStyleTag_NpadHandheld) == 0U) {
            return false;
        }
        HidNpadHandheldState state{};
        return hidGetNpadStatesHandheld(HidNpadIdType_Handheld, &state, 1U) > 0U &&
               (state.attributes & static_cast<u32>(HidNpadAttribute_IsConnected)) != 0U;
    }

    static bool IsFullKeyConnected() noexcept {
        if ((hidGetNpadStyleSet(HidNpadIdType_No1) &
             HidNpadStyleTag_NpadFullKey) == 0U) {
            return false;
        }
        HidNpadFullKeyState state{};
        return hidGetNpadStatesFullKey(HidNpadIdType_No1, &state, 1U) > 0U &&
               (state.attributes & static_cast<u32>(HidNpadAttribute_IsConnected)) != 0U;
    }

    static bool IsJoyDualConnected() noexcept {
        if ((hidGetNpadStyleSet(HidNpadIdType_No1) &
             HidNpadStyleTag_NpadJoyDual) == 0U) {
            return false;
        }
        HidNpadJoyDualState state{};
        constexpr u32 kJoyDualConnectedMask =
            static_cast<u32>(HidNpadAttribute_IsConnected) |
            static_cast<u32>(HidNpadAttribute_IsLeftConnected) |
            static_cast<u32>(HidNpadAttribute_IsRightConnected);
        return hidGetNpadStatesJoyDual(HidNpadIdType_No1, &state, 1U) > 0U &&
               (state.attributes & kJoyDualConnectedMask) != 0U;
    }

    static bool IsJoyLeftConnected() noexcept {
        if ((hidGetNpadStyleSet(HidNpadIdType_No1) &
             HidNpadStyleTag_NpadJoyLeft) == 0U) {
            return false;
        }
        HidNpadJoyLeftState state{};
        return hidGetNpadStatesJoyLeft(HidNpadIdType_No1, &state, 1U) > 0U &&
               (state.attributes & static_cast<u32>(HidNpadAttribute_IsConnected)) != 0U;
    }

    static bool IsJoyRightConnected() noexcept {
        if ((hidGetNpadStyleSet(HidNpadIdType_No1) &
             HidNpadStyleTag_NpadJoyRight) == 0U) {
            return false;
        }
        HidNpadJoyRightState state{};
        return hidGetNpadStatesJoyRight(HidNpadIdType_No1, &state, 1U) > 0U &&
               (state.attributes & static_cast<u32>(HidNpadAttribute_IsConnected)) != 0U;
    }

    bool EnsureGroupReadyLocked(DeviceGroup& group, s32 count,
                                HidNpadIdType id, HidNpadStyleTag style) noexcept {
        if (group.Initialized && group.HasMotor) {
            return true;
        }
        if (group.HasAttemptedInit &&
            (SwitchTickCount - group.LastInitAttemptTick) < kReinitThrottleTicks) {
            return false;
        }
        group.HasAttemptedInit = true;
        group.LastInitAttemptTick = SwitchTickCount;
        group.Initialized = false;
        group.HasMotor = false;
        group.Count = 0;
        group.Active = false;

        if (R_FAILED(hidInitializeVibrationDevices(group.Handles.data(), count, id, style))) {
            return false;
        }
        bool hasMotor = false;
        for (s32 i = 0; i < count; ++i) {
            HidVibrationDeviceInfo info{};
            if (R_SUCCEEDED(hidGetVibrationDeviceInfo(
                    group.Handles[static_cast<size_t>(i)], &info)) &&
                info.type != static_cast<u32>(HidVibrationDeviceType_Unknown)) {
                hasMotor = true;
            }
        }
        if (!hasMotor) {
            return false;
        }
        group.Count = count;
        group.Initialized = true;
        group.HasMotor = true;
        group.Active = false;
        return true;
    }

    static HidVibrationValue ToLibnx(const HdRumbleMotorValues& m) noexcept {
        HidVibrationValue out{};
        out.amp_low = m.AmpLow;
        out.freq_low = m.FreqLow;
        out.amp_high = m.AmpHigh;
        out.freq_high = m.FreqHigh;
        return out;
    }

    static HidVibrationValue NeutralLibnx() noexcept {
        HidVibrationValue out{};
        out.amp_low = 0.0F;
        out.freq_low = HdRumbleMixer::kNeutralFreqLowHz;
        out.amp_high = 0.0F;
        out.freq_high = HdRumbleMixer::kNeutralFreqHighHz;
        return out;
    }

    static void ZeroGroup(DeviceGroup& group, bool force) noexcept {
        if (!group.Initialized || group.Count <= 0) return;
        if (!force && !group.Active) return;
        const HidVibrationValue zero = NeutralLibnx();
        const std::array<HidVibrationValue, 2> vals{zero, zero};
        const Result rc =
            hidSendVibrationValues(group.Handles.data(), vals.data(), group.Count);
        group.Active = false;
        if (R_FAILED(rc)) {
            group.Initialized = false;
            group.HasMotor = false;
        }
    }

    void ZeroAllGroupsLocked(bool force) noexcept {
        ZeroGroup(Handheld, force);
        ZeroGroup(FullKey, force);
        ZeroGroup(JoyDual, force);
        ZeroGroup(JoyLeft, force);
        ZeroGroup(JoyRight, force);
        LastActiveGroup = -1;
    }

    void SendToSwitchLocked(const HdRumbleFrame& frame) noexcept {
        ++SwitchTickCount;
        const int opMode = static_cast<int>(appletGetOperationMode());
        if (LastOperationMode == static_cast<int>(AppletOperationMode_Console) &&
            opMode == static_cast<int>(AppletOperationMode_Handheld)) {
            // Undocking resets controller preference so attached rails become
            // the default rumble target again until an external pad is used.
            PreferHandheldAtomic.store(-1, std::memory_order_relaxed);
        }
        LastOperationMode = opMode;

        if (NeedsReinit) {
            NeedsReinit = false;
            ResetGroupState(Handheld);
            ResetGroupState(FullKey);
            ResetGroupState(JoyDual);
            ResetGroupState(JoyLeft);
            ResetGroupState(JoyRight);
            LastActiveGroup = -1;
        }

        if (frame.IsSilent()) {
            if (LastActiveGroup != -1) {
                ZeroAllGroupsLocked(false);
            }
            return;
        }

        bool permitted = true;
        if (R_SUCCEEDED(hidIsVibrationPermitted(&permitted)) && !permitted) {
            ZeroAllGroupsLocked(false);
            return;
        }

        const bool hhConn = IsHandheldConnected();
        const bool fullKeyConn = IsFullKeyConnected();
        const bool joyDualConn = IsJoyDualConnected();
        const bool joyLeftConn = IsJoyLeftConnected();
        const bool joyRightConn = IsJoyRightConnected();

        // Clear cached handles for disconnected inactive controllers so
        // reattaching or re-pairing re-initializes cleanly on next active cue.
        if (!hhConn && !Handheld.Active) ResetGroupState(Handheld);
        if (!fullKeyConn && !FullKey.Active) ResetGroupState(FullKey);
        if (!joyDualConn && !JoyDual.Active) ResetGroupState(JoyDual);
        if (!joyLeftConn && !JoyLeft.Active) ResetGroupState(JoyLeft);
        if (!joyRightConn && !JoyRight.Active) ResetGroupState(JoyRight);

        int groupIdx = -1;
        DeviceGroup* target = nullptr;
        const auto tryHandheld = [&]() noexcept -> bool {
            if (hhConn &&
                EnsureGroupReadyLocked(Handheld, 2, HidNpadIdType_Handheld,
                                       HidNpadStyleTag_NpadHandheld)) {
                groupIdx = 0;
                target = &Handheld;
                return true;
            }
            return false;
        };
        const auto tryNo1 = [&]() noexcept -> bool {
            if (fullKeyConn &&
                EnsureGroupReadyLocked(FullKey, 2, HidNpadIdType_No1,
                                       HidNpadStyleTag_NpadFullKey)) {
                groupIdx = 1;
                target = &FullKey;
                return true;
            }
            if (joyDualConn &&
                EnsureGroupReadyLocked(JoyDual, 2, HidNpadIdType_No1,
                                       HidNpadStyleTag_NpadJoyDual)) {
                groupIdx = 2;
                target = &JoyDual;
                return true;
            }
            if (joyLeftConn &&
                EnsureGroupReadyLocked(JoyLeft, 1, HidNpadIdType_No1,
                                       HidNpadStyleTag_NpadJoyLeft)) {
                groupIdx = 3;
                target = &JoyLeft;
                return true;
            }
            if (joyRightConn &&
                EnsureGroupReadyLocked(JoyRight, 1, HidNpadIdType_No1,
                                       HidNpadStyleTag_NpadJoyRight)) {
                groupIdx = 4;
                target = &JoyRight;
                return true;
            }
            return false;
        };

        const int preferHandheld =
            PreferHandheldAtomic.load(std::memory_order_relaxed);
        if (preferHandheld == 1) {
            if (!tryHandheld()) {
                (void)tryNo1();
            }
        } else if (preferHandheld == 0) {
            if (!tryNo1()) {
                (void)tryHandheld();
            }
        } else {
            if (opMode == static_cast<int>(AppletOperationMode_Handheld) && hhConn) {
                if (!tryHandheld()) {
                    (void)tryNo1();
                }
            } else {
                if (!tryNo1()) {
                    (void)tryHandheld();
                }
            }
        }

        if (LastActiveGroup != -1 && LastActiveGroup != groupIdx) {
            ZeroAllGroupsLocked(false);
        }
        if (target == nullptr) {
            return;
        }

        Result sendRc = 0;
        if (target->Count == 2) {
            const std::array<HidVibrationValue, 2> vals{
                ToLibnx(frame.Left), ToLibnx(frame.Right)};
            sendRc = hidSendVibrationValues(target->Handles.data(), vals.data(), 2);
        } else {
            // Single Joy-Con: merge L/R magnitudes cleanly.
            HdRumbleMotorValues mono{};
            mono.AmpLow = std::max(frame.Left.AmpLow, frame.Right.AmpLow);
            mono.FreqLow = (frame.Left.AmpLow >= frame.Right.AmpLow)
                               ? frame.Left.FreqLow
                               : frame.Right.FreqLow;
            mono.AmpHigh = std::max(frame.Left.AmpHigh, frame.Right.AmpHigh);
            mono.FreqHigh = (frame.Left.AmpHigh >= frame.Right.AmpHigh)
                                ? frame.Left.FreqHigh
                                : frame.Right.FreqHigh;
            const HidVibrationValue val = ToLibnx(SanitizeMotor(mono));
            sendRc = hidSendVibrationValue(target->Handles[0], &val);
        }
        if (R_FAILED(sendRc)) {
            target->Initialized = false;
            target->HasMotor = false;
            target->Active = false;
            LastActiveGroup = -1;
            return;
        }
        target->Active = true;
        LastActiveGroup = groupIdx;
    }
#endif
};

RuntimeState& State() noexcept {
    static RuntimeState* s = new RuntimeState();
    return *s;
}

} // namespace

RumbleStrength ParseRumbleStrength(std::string_view text) noexcept {
    while (!text.empty() &&
           (text.front() == ' ' || text.front() == '\t' ||
            text.front() == '\r' || text.front() == '\n')) {
        text.remove_prefix(1U);
    }
    while (!text.empty() &&
           (text.back() == ' ' || text.back() == '\t' ||
            text.back() == '\r' || text.back() == '\n')) {
        text.remove_suffix(1U);
    }
    if (text.empty()) {
        return RumbleStrength::Normal;
    }
    const char c = text.front();
    if (c == '0' || c == 'o' || c == 'O') {
        return RumbleStrength::Off;
    }
    if (c == '1' || c == 'l' || c == 'L') {
        return RumbleStrength::Light;
    }
    if (c == '3' || c == 's' || c == 'S' || c == 'h' || c == 'H') {
        return RumbleStrength::Strong;
    }
    return RumbleStrength::Normal;
}

float RumbleStrengthGain(RumbleStrength strength) noexcept {
    switch (strength) {
    case RumbleStrength::Off:    return 0.0F;
    case RumbleStrength::Light:  return 0.30F;
    case RumbleStrength::Normal: return 0.55F;
    case RumbleStrength::Strong: return 0.88F;
    }
    return 0.55F;
}

const char* HdRumblePresetName(HdRumblePreset preset) noexcept {
    switch (preset) {
    case HdRumblePreset::None:            return "none";
    case HdRumblePreset::MicroTick:       return "micro_tick";
    case HdRumblePreset::CoinSparkle:     return "coin_sparkle";
    case HdRumblePreset::LightTap:        return "light_tap";
    case HdRumblePreset::CrispSnap:       return "crisp_snap";
    case HdRumblePreset::MediumImpact:    return "medium_impact";
    case HdRumblePreset::HeavyThud:       return "heavy_thud";
    case HdRumblePreset::BreakShatter:    return "break_shatter";
    case HdRumblePreset::Explosion:       return "explosion";
    case HdRumblePreset::DamageHit:       return "damage_hit";
    case HdRumblePreset::PowerUpSweep:    return "power_up_sweep";
    case HdRumblePreset::GoalFanfare:     return "goal_fanfare";
    case HdRumblePreset::WallClink:       return "wall_clink";
    case HdRumblePreset::WarpShimmer:     return "warp_shimmer";
    case HdRumblePreset::SettingsConfirm: return "settings_confirm";
    case HdRumblePreset::SoftLand:        return "soft_land";
    }
    return "unknown";
}

const DspHapticRule* LookupDspHapticRule(
    std::span<const DspHapticRule> rules,
    uint64_t waveformHash) noexcept {
    if (rules.empty() || waveformHash == 0U) {
        return nullptr;
    }
    // Fast binary search when sorted (the standard static constexpr table layout).
    if (rules.size() <= 8U) {
        for (const auto& rule : rules) {
            if (rule.WaveformHash == waveformHash) {
                return &rule;
            }
        }
        return nullptr;
    }
    size_t lo = 0U;
    size_t hi = rules.size();
    while (lo < hi) {
        const size_t mid = lo + (hi - lo) / 2U;
        if (rules[mid].WaveformHash < waveformHash) {
            lo = mid + 1U;
        } else {
            hi = mid;
        }
    }
    if (lo < rules.size() && rules[lo].WaveformHash == waveformHash) {
        return &rules[lo];
    }
    return nullptr;
}

bool ComputeStereoHapticGains(
    float dspGainLeft,
    float dspGainRight,
    float ruleGainScale,
    float* outLeft,
    float* outRight) noexcept {
    // Use magnitudes so phase-inverted negative 3DS surround gains stay active.
    const float gl = std::isfinite(dspGainLeft) ? std::fabs(dspGainLeft) : 0.0F;
    const float gr = std::isfinite(dspGainRight) ? std::fabs(dspGainRight) : 0.0F;
    const float peak = std::max(gl, gr);
    if (peak < 0.025F || !(ruleGainScale > 0.0F)) {
        if (outLeft != nullptr) *outLeft = 0.0F;
        if (outRight != nullptr) *outRight = 0.0F;
        return false;
    }
    // Distance attenuation curve calibrated for quadratic 3DS sound-archive
    // voice volumes: deliver crisp near-field punch while tapering distant SFX.
    const float distanceScale = std::clamp(std::sqrt(peak / 0.22F), 0.22F, 1.0F);
    // Preserve clear Left/Right tactile panning while keeping a subtle 0.35
    // cross-feed floor so handheld / Pro Controller feels cohesive.
    const float normL = gl / peak;
    const float normR = gr / peak;
    const float panL = 0.35F + 0.65F * normL;
    const float panR = 0.35F + 0.65F * normR;
    const float base = distanceScale * std::clamp(ruleGainScale, 0.1F, 1.5F);
    if (outLeft != nullptr) *outLeft = std::clamp(base * panL, 0.0F, 1.35F);
    if (outRight != nullptr) *outRight = std::clamp(base * panR, 0.0F, 1.35F);
    return true;
}

void HdRumbleMixer::SetStrength(RumbleStrength strength) noexcept {
    mStrength = strength;
    if (mStrength == RumbleStrength::Off) {
        StopAll();
    }
}

void HdRumbleMixer::SetPaused(bool paused) noexcept {
    mPaused = paused;
    if (mPaused) {
        mLandingArmed = false;
        for (auto& v : mVoices) {
            if (v.Active && !v.AllowWhilePaused) {
                v.Active = false;
            }
        }
    }
}

bool HdRumbleMixer::Trigger(HdRumblePreset preset,
                            float leftGain,
                            float rightGain,
                            uint64_t cooldownKey,
                            uint16_t cooldownMs,
                            bool allowWhilePaused,
                            double cooldownTimestampSec) noexcept {
    if (mStrength == RumbleStrength::Off || preset == HdRumblePreset::None) {
        return false;
    }
    if (mPaused && !allowWhilePaused) {
        return false;
    }
    const float duration = PresetDurationSeconds(preset);
    if (duration <= 0.0F) {
        return false;
    }
    const float l = std::isfinite(leftGain) ? std::clamp(leftGain, 0.0F, 1.5F) : 0.0F;
    const float r = std::isfinite(rightGain) ? std::clamp(rightGain, 0.0F, 1.5F) : 0.0F;
    if (l <= 0.001F && r <= 0.001F) {
        return false;
    }

    const double nowSec =
        (std::isfinite(cooldownTimestampSec) && cooldownTimestampSec >= 0.0)
            ? cooldownTimestampSec
            : mNowSeconds;
    if (cooldownKey != 0U && cooldownMs > 0U) {
        const double windowSec = static_cast<double>(cooldownMs) * 0.001;
        for (auto& slot : mCooldowns) {
            if (slot.Key == cooldownKey) {
                const double elapsed = nowSec - slot.LastTriggerSec;
                if (elapsed >= 0.0 && elapsed < windowSec - 1.0e-6) {
                    return false;
                }
                slot.LastTriggerSec = nowSec;
                goto allocate_voice;
            }
        }
        mCooldowns[mNextCooldownSlot] = {cooldownKey, nowSec};
        mNextCooldownSlot = (mNextCooldownSlot + 1U) % mCooldowns.size();
    }

allocate_voice:
    size_t target = mVoices.size();
    for (size_t i = 0; i < mVoices.size(); ++i) {
        if (!mVoices[i].Active) {
            target = i;
            break;
        }
    }
    if (target == mVoices.size()) {
        // Replace oldest voice when polyphony is full.
        target = 0U;
        for (size_t i = 1U; i < mVoices.size(); ++i) {
            if (mVoices[i].StartOrder < mVoices[target].StartOrder) {
                target = i;
            }
        }
    }
    auto& voice = mVoices[target];
    voice.Active = true;
    voice.AllowWhilePaused = allowWhilePaused;
    voice.Preset = preset;
    voice.ElapsedSec = 0.0F;
    voice.DurationSec = duration;
    voice.LeftGain = l;
    voice.RightGain = r;
    voice.StartOrder = mNextOrder++;
    return true;
}

bool HdRumbleMixer::TriggerDspRule(const DspHapticRule& rule,
                                   float leftGain,
                                   float rightGain,
                                   double dspTimestampSec) noexcept {
    const double nowSec =
        (std::isfinite(dspTimestampSec) && dspTimestampSec >= 0.0)
            ? dspTimestampSec
            : mNowSeconds;
    if ((rule.Flags & kDspHapticFlagDisarmLanding) != 0U) {
        if (rule.Preset == HdRumblePreset::None) {
            // Takeoff grace window: a trailing right footstep immediately after
            // jump takeoff must not disarm the freshly armed jump latch.
            const double sinceArm = nowSec - mLandingArmedSec;
            if (!mLandingArmed || sinceArm >= kLandingTakeoffGraceSec || sinceArm < 0.0) {
                mLandingArmed = false;
            }
            mLastFootstepSec = nowSec;
            return false;
        }
        mLandingArmed = false;
    }
    if ((rule.Flags & kDspHapticFlagConsumeLanding) != 0U) {
        const double sinceArm = nowSec - mLandingArmedSec;
        const bool armedValid = mLandingArmed &&
                                sinceArm >= kLandingMinAirtimeSec &&
                                sinceArm <= kLandingMaxAirtimeSec;
        if (!armedValid) {
            if (mLandingArmed && (sinceArm > kLandingMaxAirtimeSec || sinceArm < 0.0)) {
                mLandingArmed = false;
            }
            return false;
        }
        mLandingArmed = false;
    }
    if ((rule.Flags & kDspHapticFlagArmLanding) != 0U) {
        mLandingArmed = true;
        mLandingArmedSec = nowSec;
    }
    return Trigger(rule.Preset, leftGain, rightGain, rule.WaveformHash,
                   rule.CooldownMs, false, dspTimestampSec);
}

size_t HdRumbleMixer::ProcessDspTickBatch(std::span<const DspTickRuleEvent> events,
                                          double dspTimestampSec,
                                          uint64_t* outTriggeredMask) noexcept {
    if (outTriggeredMask != nullptr) {
        *outTriggeredMask = 0ULL;
    }
    if (events.empty()) {
        return 0U;
    }
    size_t started = 0U;
    bool heavyDisarmedThisTick = false;
    const auto dispatchPhase = [&](int phase) noexcept {
        for (size_t i = 0U; i < events.size(); ++i) {
            const auto& ev = events[i];
            const bool isHeavyDisarm =
                ev.Rule.Preset != HdRumblePreset::None &&
                (ev.Rule.Flags & kDspHapticFlagDisarmLanding) != 0U;
            const bool isConsume =
                (ev.Rule.Flags & kDspHapticFlagConsumeLanding) != 0U;
            const bool isSilentDisarm =
                ev.Rule.Preset == HdRumblePreset::None &&
                (ev.Rule.Flags & kDspHapticFlagDisarmLanding) != 0U;
            int eventPhase = 3;
            if (isHeavyDisarm) {
                eventPhase = 0;
            } else if (isConsume) {
                eventPhase = 1;
            } else if (isSilentDisarm) {
                eventPhase = 2;
            }
            if (eventPhase != phase) {
                continue;
            }
            if (phase == 0) {
                heavyDisarmedThisTick = true;
            }
            DspHapticRule effectiveRule = ev.Rule;
            if (phase == 3 && heavyDisarmedThisTick) {
                // Prevent a Ground Pound / heavy disarm on phase 0 from being
                // re-armed into a phantom SoftLand by a phase 3 cue on the same tick.
                effectiveRule.Flags &= static_cast<uint8_t>(~kDspHapticFlagArmLanding);
            }
            if (TriggerDspRule(effectiveRule, ev.LeftGain, ev.RightGain, dspTimestampSec)) {
                ++started;
                if (outTriggeredMask != nullptr && i < 64U) {
                    *outTriggeredMask |= (uint64_t{1U} << i);
                }
            }
        }
    };
    // Deterministic same-tick ordering:
    // 0: heavy disarms (e.g. Ground Pound supersedes SoftLand)
    // 1: ConsumeLanding (e.g. LandS runs BEFORE Preset::None footsteps disarm)
    // 2: Preset::None disarms (e.g. FootNoteR)
    // 3: ArmLanding jumps and all other normal cues
    for (int phase = 0; phase < 4; ++phase) {
        dispatchPhase(phase);
    }
    return started;
}

HdRumbleFrame HdRumbleMixer::Advance(float dtSeconds) noexcept {
    const float dt = (std::isfinite(dtSeconds) && dtSeconds > 0.0F)
                         ? std::min(dtSeconds, 0.1F)
                         : 0.0F;
    mNowSeconds += static_cast<double>(dt);

    if (mStrength == RumbleStrength::Off) {
        return {};
    }

    const float strengthGain = RumbleStrengthGain(mStrength);
    float leftLowMax = 0.0F, leftHighMax = 0.0F;
    float rightLowMax = 0.0F, rightHighMax = 0.0F;
    float leftLowFreq = kNeutralFreqLowHz, leftHighFreq = kNeutralFreqHighHz;
    float rightLowFreq = kNeutralFreqLowHz, rightHighFreq = kNeutralFreqHighHz;

    const float effectiveDt = (dt > 0.0F) ? dt : 0.016F;

    for (auto& voice : mVoices) {
        if (!voice.Active) {
            continue;
        }
        if (mPaused && !voice.AllowWhilePaused) {
            voice.Active = false;
            continue;
        }
        // Multi-point interior slice peak sampling so short pulses and multi-pip
        // envelopes cannot be skipped at 30 Hz, during frame hitches, or on a
        // 0-dt focus-resume tick.
        const float sliceStart = voice.ElapsedSec;
        const float sliceEnd =
            std::min(voice.ElapsedSec + effectiveDt, voice.DurationSec);
        PresetSample sample{};
        if (sliceEnd > sliceStart) {
            constexpr int kSliceSamples = 4;
            const float sliceSpan = sliceEnd - sliceStart;
            for (int s = 0; s < kSliceSamples; ++s) {
                const float frac =
                    (static_cast<float>(s) + 0.5F) / static_cast<float>(kSliceSamples);
                const float sampleTime = sliceStart + sliceSpan * frac;
                const PresetSample pt =
                    EvaluatePreset(voice.Preset, sampleTime, voice.DurationSec);
                if (pt.AmpLow > sample.AmpLow) {
                    sample.AmpLow = pt.AmpLow;
                    sample.FreqLow = pt.FreqLow;
                }
                if (pt.AmpHigh > sample.AmpHigh) {
                    sample.AmpHigh = pt.AmpHigh;
                    sample.FreqHigh = pt.FreqHigh;
                }
            }
        }

        const float ll = sample.AmpLow * voice.LeftGain * strengthGain;
        const float lh = sample.AmpHigh * voice.LeftGain * strengthGain;
        const float rl = sample.AmpLow * voice.RightGain * strengthGain;
        const float rh = sample.AmpHigh * voice.RightGain * strengthGain;

        if (ll > leftLowMax) {
            leftLowMax = ll;
            leftLowFreq = sample.FreqLow;
        }
        if (lh > leftHighMax) {
            leftHighMax = lh;
            leftHighFreq = sample.FreqHigh;
        }
        if (rl > rightLowMax) {
            rightLowMax = rl;
            rightLowFreq = sample.FreqLow;
        }
        if (rh > rightHighMax) {
            rightHighMax = rh;
            rightHighFreq = sample.FreqHigh;
        }

        voice.ElapsedSec += dt;
        if (voice.ElapsedSec >= voice.DurationSec) {
            voice.Active = false;
        }
    }

    // Gentle tactile LRA floor: lift non-trivial quiet cues uniformly so they
    // remain perceptible on hardware LRAs while preserving stereo balance,
    // strength monotonicity, and exact zero silence on inactive motors/tails.
    const float framePeak = std::max(
        std::max(leftLowMax, leftHighMax),
        std::max(rightLowMax, rightHighMax));
    const float floorThreshold = 0.015F * strengthGain;
    const float minTactile = 0.050F * strengthGain;
    if (framePeak > floorThreshold && framePeak < minTactile) {
        const float boost = minTactile / framePeak;
        leftLowMax *= boost;
        leftHighMax *= boost;
        rightLowMax *= boost;
        rightHighMax *= boost;
    }

    HdRumbleFrame out{};
    out.Left = SanitizeMotor({leftLowMax, leftLowFreq, leftHighMax, leftHighFreq});
    out.Right = SanitizeMotor({rightLowMax, rightLowFreq, rightHighMax, rightHighFreq});
    return out;
}

void HdRumbleMixer::StopAll() noexcept {
    mLandingArmed = false;
    for (auto& v : mVoices) {
        v.Active = false;
    }
}

size_t HdRumbleMixer::ActiveVoiceCount() const noexcept {
    size_t count = 0U;
    for (const auto& v : mVoices) {
        if (v.Active) ++count;
    }
    return count;
}

namespace HdRumble {

void ConfigureFromEnvironmentAndFiles() noexcept {
    auto& st = State();
    std::lock_guard lock(st.Mutex);
    if (st.Configured) return;
    st.Configured = true;

    const std::string rumbleText = ReadConfigLine("rumble", "SM3DL_RUMBLE");
    const RumbleStrength strength =
        rumbleText.empty() ? RumbleStrength::Normal : ParseRumbleStrength(rumbleText);
    st.Mixer.SetStrength(strength);
    st.StrengthAtomic.store(static_cast<uint8_t>(strength), std::memory_order_relaxed);

    const std::string debugText = ReadConfigLine("rumble_debug", "SM3DL_RUMBLE_DEBUG");
    int debugLevel = 0;
    if (!debugText.empty()) {
        if (debugText[0] == '2' || debugText[0] == 'a' || debugText[0] == 'A') {
            debugLevel = 2;
        } else if (debugText[0] != '0') {
            debugLevel = 1;
        }
    }
    st.DebugLevelAtomic.store(debugLevel, std::memory_order_relaxed);
}

void SetStrength(RumbleStrength strength) noexcept {
    auto& st = State();
    std::lock_guard lock(st.Mutex);
    st.Configured = true;
    st.Mixer.SetStrength(strength);
    st.StrengthAtomic.store(static_cast<uint8_t>(strength), std::memory_order_relaxed);
#if defined(__SWITCH__)
    if (strength == RumbleStrength::Off) {
        st.ZeroAllGroupsLocked(false);
    }
#endif
}

RumbleStrength Strength() noexcept {
    return static_cast<RumbleStrength>(State().StrengthAtomic.load(std::memory_order_relaxed));
}

void SetPaused(bool paused) noexcept {
    auto& st = State();
    std::lock_guard lock(st.Mutex);
    st.Mixer.SetPaused(paused);
#if defined(__SWITCH__)
    if (paused && st.Mixer.ActiveVoiceCount() == 0U) {
        st.ZeroAllGroupsLocked(false);
    }
#endif
}

void SetGameplaySuppressed(bool suppressed) noexcept {
    auto& st = State();
    const bool prev =
        st.GameplaySuppressedAtomic.exchange(suppressed, std::memory_order_acq_rel);
    if (suppressed && !prev) {
        {
            std::lock_guard batchLock(st.DspBatchMutex);
            st.PendingDspCount.store(0U, std::memory_order_release);
        }
        std::lock_guard lock(st.Mutex);
        st.Mixer.DisarmLanding();
    }
}

bool GameplaySuppressed() noexcept {
    const auto& st = State();
    if (st.GameplaySuppressedAtomic.load(std::memory_order_acquire)) {
        return true;
    }
    const auto& hooks = GetTitleHooks();
    return hooks.IsGameplayHapticsSuppressed != nullptr &&
           hooks.IsGameplayHapticsSuppressed();
}

void SetDebugLevel(int level) noexcept {
    State().DebugLevelAtomic.store(std::clamp(level, 0, 2), std::memory_order_relaxed);
}

int DebugLevel() noexcept {
    return State().DebugLevelAtomic.load(std::memory_order_relaxed);
}

bool ShouldObserveDspVoices() noexcept {
    const auto& st = State();
    if (st.DebugLevelAtomic.load(std::memory_order_relaxed) > 0) {
        return true;
    }
    if (static_cast<RumbleStrength>(st.StrengthAtomic.load(std::memory_order_relaxed)) ==
        RumbleStrength::Off) {
        return false;
    }
    if (GameplaySuppressed()) {
        return false;
    }
    return !GetTitleHooks().DspHaptics.empty();
}

void OnDspVoiceStart(const DspVoiceStartInfo& info) noexcept {
    const int debugLevel = State().DebugLevelAtomic.load(std::memory_order_relaxed);
    if (GameplaySuppressed()) {
        return;
    }
    const auto rules = GetTitleHooks().DspHaptics;
    const DspHapticRule* rule = LookupDspHapticRule(rules, info.WaveformHash);
    if (rule == nullptr) {
        if (debugLevel >= 2 && info.SampleLength > 0U && info.SampleLength <= 262144U) {
            std::fprintf(stderr,
                         "[hd_rumble] unmatched hash=0x%016llx fmt=%u len=%u loop=%u gL=%.2f gR=%.2f rate=%.2f\n",
                         static_cast<unsigned long long>(info.WaveformHash),
                         static_cast<unsigned>(info.Format),
                         static_cast<unsigned>(info.SampleLength),
                         info.IsLooping ? 1U : 0U,
                         info.GainLeft, info.GainRight, info.RateMultiplier);
        }
        return;
    }

    if (rule->Preset == HdRumblePreset::None) {
        if ((rule->Flags & (kDspHapticFlagDisarmLanding | kDspHapticFlagArmLanding)) != 0U) {
            auto& st = State();
            std::lock_guard lock(st.Mutex);
            (void)st.Mixer.TriggerDspRule(*rule, 0.0F, 0.0F, info.DspTimestampSec);
        }
        return;
    }

    float leftGain = 0.0F;
    float rightGain = 0.0F;
    if (!ComputeStereoHapticGains(info.GainLeft, info.GainRight, rule->GainScale,
                                  &leftGain, &rightGain)) {
        // Still arm landing on quiet/early jump voice frames even when the
        // jump voice itself is below the audible rumble threshold.
        if ((rule->Flags & kDspHapticFlagArmLanding) != 0U) {
            auto& st = State();
            std::lock_guard lock(st.Mutex);
            (void)st.Mixer.TriggerDspRule(*rule, 0.0F, 0.0F, info.DspTimestampSec);
        }
        return;
    }

    auto& st = State();
    bool triggered = false;
    {
        std::lock_guard lock(st.Mutex);
        triggered = st.Mixer.TriggerDspRule(*rule, leftGain, rightGain, info.DspTimestampSec);
    }
    if (debugLevel >= 1 && triggered) {
        std::fprintf(stderr,
                     "[hd_rumble] cue=%s hash=0x%016llx L=%.2f R=%.2f (gL=%.2f gR=%.2f len=%u)\n",
                     HdRumblePresetName(rule->Preset),
                     static_cast<unsigned long long>(info.WaveformHash),
                     leftGain, rightGain, info.GainLeft, info.GainRight,
                     static_cast<unsigned>(info.SampleLength));
    }
}

void OnDspVoiceEvent(const DspVoiceStartInfo& info) noexcept {
    auto& st = State();
    if (GameplaySuppressed() && st.DebugLevelAtomic.load(std::memory_order_relaxed) == 0) {
        return;
    }
    std::lock_guard lock(st.DspBatchMutex);
    const size_t idx = st.PendingDspCount.load(std::memory_order_relaxed);
    if (idx < st.PendingDspEvents.size()) {
        st.PendingDspEvents[idx] = info;
        st.PendingDspCount.store(idx + 1U, std::memory_order_release);
    }
}

void FlushDspTick() noexcept {
    auto& st = State();
    const uint64_t frameIndex =
        st.DspFrameCounterAtomic.fetch_add(1U, std::memory_order_relaxed) + 1U;
    if (st.PendingDspCount.load(std::memory_order_acquire) == 0U) {
        return;
    }

    std::array<DspVoiceStartInfo, RuntimeState::kMaxDspBatchEvents> localEvents{};
    size_t localCount = 0U;
    {
        std::lock_guard batchLock(st.DspBatchMutex);
        localCount = std::min(st.PendingDspCount.load(std::memory_order_relaxed),
                              localEvents.size());
        for (size_t i = 0U; i < localCount; ++i) {
            localEvents[i] = st.PendingDspEvents[i];
        }
        st.PendingDspCount.store(0U, std::memory_order_release);
    }
    if (localCount == 0U) {
        return;
    }

    if (GameplaySuppressed()) {
        std::lock_guard lock(st.Mutex);
        st.Mixer.DisarmLanding();
        return;
    }

    const int debugLevel = st.DebugLevelAtomic.load(std::memory_order_relaxed);
    const auto rules = GetTitleHooks().DspHaptics;
    std::array<DspTickRuleEvent, RuntimeState::kMaxDspBatchEvents> matched{};
    std::array<size_t, RuntimeState::kMaxDspBatchEvents> matchedSourceIdx{};
    size_t matchedCount = 0U;

    for (size_t i = 0U; i < localCount; ++i) {
        const auto& info = localEvents[i];
        const DspHapticRule* rule = LookupDspHapticRule(rules, info.WaveformHash);
        if (rule == nullptr) {
            if (debugLevel >= 2 && info.SampleLength > 0U && info.SampleLength <= 262144U) {
                std::fprintf(stderr,
                             "[hd_rumble] unmatched hash=0x%016llx fmt=%u len=%u loop=%u gL=%.2f gR=%.2f rate=%.2f\n",
                             static_cast<unsigned long long>(info.WaveformHash),
                             static_cast<unsigned>(info.Format),
                             static_cast<unsigned>(info.SampleLength),
                             info.IsLooping ? 1U : 0U,
                             info.GainLeft, info.GainRight, info.RateMultiplier);
            }
            continue;
        }
        if (rule->Preset == HdRumblePreset::None) {
            if ((rule->Flags & (kDspHapticFlagDisarmLanding | kDspHapticFlagArmLanding)) != 0U) {
                matched[matchedCount] = {*rule, 0.0F, 0.0F};
                matchedSourceIdx[matchedCount] = i;
                ++matchedCount;
            }
            continue;
        }
        float leftGain = 0.0F;
        float rightGain = 0.0F;
        if (ComputeStereoHapticGains(info.GainLeft, info.GainRight, rule->GainScale,
                                     &leftGain, &rightGain)) {
            matched[matchedCount] = {*rule, leftGain, rightGain};
            matchedSourceIdx[matchedCount] = i;
            ++matchedCount;
        } else if ((rule->Flags & kDspHapticFlagArmLanding) != 0U) {
            // Always arm landing even if jump voice gain is below audible threshold.
            matched[matchedCount] = {*rule, 0.0F, 0.0F};
            matchedSourceIdx[matchedCount] = i;
            ++matchedCount;
        }
    }

    if (matchedCount == 0U) {
        return;
    }

    const double dspTimestampSec =
        static_cast<double>(frameIndex) * HdRumbleMixer::kDspFrameSeconds;
    uint64_t triggeredMask = 0ULL;
    {
        std::lock_guard lock(st.Mutex);
        (void)st.Mixer.ProcessDspTickBatch(
            std::span<const DspTickRuleEvent>(matched.data(), matchedCount),
            dspTimestampSec, &triggeredMask);
    }

    if (debugLevel >= 1 && triggeredMask != 0ULL) {
        for (size_t i = 0U; i < matchedCount && i < 64U; ++i) {
            if ((triggeredMask & (uint64_t{1U} << i)) == 0ULL) {
                continue;
            }
            const auto& ev = matched[i];
            const auto& info = localEvents[matchedSourceIdx[i]];
            std::fprintf(stderr,
                         "[hd_rumble] cue=%s hash=0x%016llx L=%.2f R=%.2f (gL=%.2f gR=%.2f len=%u)\n",
                         HdRumblePresetName(ev.Rule.Preset),
                         static_cast<unsigned long long>(info.WaveformHash),
                         ev.LeftGain, ev.RightGain, info.GainLeft, info.GainRight,
                         static_cast<unsigned>(info.SampleLength));
        }
    }
}

double CurrentDspTimestampSeconds() noexcept {
    return static_cast<double>(
               State().DspFrameCounterAtomic.load(std::memory_order_relaxed)) *
           HdRumbleMixer::kDspFrameSeconds;
}

void TriggerPreset(HdRumblePreset preset,
                   float leftGain,
                   float rightGain,
                   bool allowWhilePaused) noexcept {
    auto& st = State();
    std::lock_guard lock(st.Mutex);
    (void)st.Mixer.Trigger(preset, leftGain, rightGain, 0U, 0U, allowWhilePaused);
}

void NotifyActiveInputHandheld(bool isHandheld) noexcept {
    State().PreferHandheldAtomic.store(isHandheld ? 1 : 0, std::memory_order_relaxed);
}

void NotifySwitchResume() noexcept {
    auto& st = State();
    std::lock_guard lock(st.Mutex);
    st.NeedsReinit = true;
}

void TickHostFrame(float dtSeconds) noexcept {
    auto& st = State();
    std::lock_guard lock(st.Mutex);
    const HdRumbleFrame frame = st.Mixer.Advance(dtSeconds);
#if defined(__SWITCH__)
    st.SendToSwitchLocked(frame);
#else
    (void)frame;
#endif
}

void SilenceForBlockingIo() noexcept {
    auto& st = State();
    {
        std::lock_guard batchLock(st.DspBatchMutex);
        st.PendingDspCount.store(0U, std::memory_order_release);
    }
    std::lock_guard lock(st.Mutex);
    st.Mixer.StopAll();
#if defined(__SWITCH__)
    st.ZeroAllGroupsLocked(true);
#endif
}

void Shutdown() noexcept {
    SilenceForBlockingIo();
}

} // namespace HdRumble
} // namespace StarboardCtr
