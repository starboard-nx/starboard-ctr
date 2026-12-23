#pragma once

// Shared Nintendo Switch HD Rumble engine and DSP voice-fingerprint haptics
// router for starboard-ctr.
//
// Design goals:
// - 100% generic across titles: each title supplies a static sorted table of
//   (64-bit DSP waveform hash -> tactile preset) rules via TitleHooks.
// - Zero effect on emulated DSP audio output or savestate determinism: DSP
//   voices are observed read-only when new waveform buffers are queued.
// - True Nintendo Switch LRA HD Rumble: dual-band (low/high frequency) sculpted
//   envelopes with stereo Left/Right Joy-Con panning and safe motor frequency
//   clamping, plus automatic zeroing on pause, menu open, focus loss, and exit.

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>

namespace StarboardCtr {

enum class RumbleStrength : uint8_t {
    Off = 0,
    Light = 1,
    Normal = 2,
    Strong = 3,
};

enum class HdRumblePreset : uint8_t {
    None = 0,
    MicroTick,
    CoinSparkle,
    LightTap,
    CrispSnap,
    MediumImpact,
    HeavyThud,
    BreakShatter,
    Explosion,
    DamageHit,
    PowerUpSweep,
    GoalFanfare,
    WallClink,
    WarpShimmer,
    SettingsConfirm,
    SoftLand,
};

// Player routing bitmasks for multi-player HD Rumble (1 = P1, 2 = P2, 3 = both).
inline constexpr uint8_t kHapticPlayer1 = 1U << 0U;
inline constexpr uint8_t kHapticPlayer2 = 1U << 1U;
inline constexpr uint8_t kHapticAllPlayers = kHapticPlayer1 | kHapticPlayer2;

// Optional behaviour flags on DspHapticRule for distinguishing grounded
// landings that share a waveform with footsteps from ordinary walking steps.
inline constexpr uint8_t kDspHapticFlagNone = 0U;
inline constexpr uint8_t kDspHapticFlagArmLanding = 1U << 0U;
inline constexpr uint8_t kDspHapticFlagConsumeLanding = 1U << 1U;
inline constexpr uint8_t kDspHapticFlagDisarmLanding = 1U << 2U;

struct DspHapticRule {
    uint64_t WaveformHash = 0U;
    HdRumblePreset Preset = HdRumblePreset::None;
    float GainScale = 1.0F;
    uint16_t CooldownMs = 45U;
    uint8_t Flags = kDspHapticFlagNone;
};

struct HdRumbleMotorValues {
    float AmpLow = 0.0F;
    float FreqLow = 160.0F;
    float AmpHigh = 0.0F;
    float FreqHigh = 320.0F;

    [[nodiscard]] constexpr bool IsSilent() const noexcept {
        return AmpLow <= 0.0F && AmpHigh <= 0.0F;
    }
};

struct HdRumbleFrame {
    HdRumbleMotorValues Left{};
    HdRumbleMotorValues Right{};

    [[nodiscard]] constexpr bool IsSilent() const noexcept {
        return Left.IsSilent() && Right.IsSilent();
    }
};

struct DspVoiceStartInfo {
    uint64_t WaveformHash = 0U;
    uint8_t Format = 0U;         // 0 = PCM8, 1 = PCM16, 2 = ADPCM
    uint32_t SampleLength = 0U;
    float GainLeft = 1.0F;
    float GainRight = 1.0F;
    float RateMultiplier = 1.0F;
    bool IsLooping = false;
    // Optional monotonic DSP clock timestamp in seconds (< 0 uses mixer clock).
    double DspTimestampSec = -1.0;
};

struct DspTickRuleEvent {
    DspHapticRule Rule{};
    float LeftGain = 0.0F;
    float RightGain = 0.0F;
};

// Region-independent 64-bit FNV-1a waveform fingerprint computed from
// (format, 16 little-endian ADPCM coefficients if format == ADPCM, first 64
// encoded waveform bytes). Matches NintendoWare CWAV sample headers directly.
[[nodiscard]] constexpr uint64_t ComputeDspWaveformHash(
    uint8_t format,
    const int16_t* adpcmCoeffs16,
    const uint8_t* sampleBytes,
    size_t sampleByteCount) noexcept {
    constexpr uint64_t kOffsetBasis = 14695981039346656037ULL;
    constexpr uint64_t kPrime = 1099511628211ULL;
    uint64_t h = kOffsetBasis;
    const auto feedByte = [&](uint8_t b) noexcept {
        h ^= static_cast<uint64_t>(b);
        h *= kPrime;
    };
    feedByte(format);
    if (format == 2U && adpcmCoeffs16 != nullptr) {
        for (size_t i = 0; i < 16U; ++i) {
            const uint16_t v = static_cast<uint16_t>(adpcmCoeffs16[i]);
            feedByte(static_cast<uint8_t>(v & 0xFFU));
            feedByte(static_cast<uint8_t>(v >> 8U));
        }
    }
    const size_t n = sampleByteCount < 64U ? sampleByteCount : 64U;
    if (sampleBytes != nullptr) {
        for (size_t i = 0; i < n; ++i) {
            feedByte(sampleBytes[i]);
        }
    }
    return h;
}

[[nodiscard]] RumbleStrength ParseRumbleStrength(std::string_view text) noexcept;
[[nodiscard]] float RumbleStrengthGain(RumbleStrength strength) noexcept;
[[nodiscard]] const char* HdRumblePresetName(HdRumblePreset preset) noexcept;

// Looks up a rule by WaveformHash. Uses O(log N) binary search when the table
// is sorted ascending by WaveformHash, and falls back to linear scan if not.
[[nodiscard]] const DspHapticRule* LookupDspHapticRule(
    std::span<const DspHapticRule> rules,
    uint64_t waveformHash) noexcept;

// Computes stereo Left/Right haptic multipliers from 3DS DSP front L/R gains.
// Keeps centred sounds balanced while preserving tactile stereo imaging and
// gently attenuating distant/quiet sources (returns false when below audible
// threshold).
[[nodiscard]] bool ComputeStereoHapticGains(
    float dspGainLeft,
    float dspGainRight,
    float ruleGainScale,
    float* outLeft,
    float* outRight) noexcept;

// Pure, deterministic, host-testable dual-motor Switch HD Rumble synthesizer.
class HdRumbleMixer {
  public:
    static constexpr size_t kMaxVoices = 8U;
    static constexpr size_t kCooldownSlots = 16U;
    static constexpr float kMinFreqLowHz = 40.875885F;
    static constexpr float kMaxFreqLowHz = 626.286133F;
    static constexpr float kMinFreqHighHz = 81.751770F;
    static constexpr float kMaxFreqHighHz = 1252.572266F;
    static constexpr float kNeutralFreqLowHz = 160.0F;
    static constexpr float kNeutralFreqHighHz = 320.0F;
    static constexpr double kDspFrameSeconds = 160.0 / 32728.0;
    static constexpr double kLandingMinAirtimeSec = 0.05;
    static constexpr double kLandingMaxAirtimeSec = 8.0;
    static constexpr double kLandingTakeoffGraceSec = 0.14;

    void SetStrength(RumbleStrength strength) noexcept;
    [[nodiscard]] RumbleStrength Strength() const noexcept { return mStrength; }

    void SetPaused(bool paused) noexcept;
    [[nodiscard]] bool Paused() const noexcept { return mPaused; }

    // Triggers a preset directly (or from a matched DSP rule). If cooldownKey
    // is non-zero and cooldownMs > 0, rapid retriggers of the same key within
    // the cooldown window are suppressed. When cooldownTimestampSec >= 0,
    // cooldown checks use that monotonic clock instead of host wall time.
    bool Trigger(HdRumblePreset preset,
                 float leftGain,
                 float rightGain,
                 uint64_t cooldownKey = 0U,
                 uint16_t cooldownMs = 0U,
                 bool allowWhilePaused = false,
                 double cooldownTimestampSec = -1.0) noexcept;

    // Applies optional landing-latch / footstep-suppression flags for a matched
    // DSP rule and triggers its preset when permitted. Returns true if a rumble
    // voice was started. When dspTimestampSec >= 0, cooldown and landing-latch
    // timing use that monotonic DSP clock instead of host frame time.
    bool TriggerDspRule(const DspHapticRule& rule,
                        float leftGain,
                        float rightGain,
                        double dspTimestampSec = -1.0) noexcept;

    // Processes all matched rules observed within a single DSP tick in
    // landing-safe order (non-None disarms -> ConsumeLanding -> Preset::None
    // disarms -> ArmLanding and normal cues). Returns number of voices started.
    size_t ProcessDspTickBatch(std::span<const DspTickRuleEvent> events,
                               double dspTimestampSec,
                               uint64_t* outTriggeredMask = nullptr) noexcept;

    void DisarmLanding() noexcept { mLandingArmed = false; }
    [[nodiscard]] bool LandingArmed() const noexcept { return mLandingArmed; }

    // Evaluates all active voices, advances internal time by dtSeconds, and
    // returns clamped Left/Right Switch LRA motor commands.
    [[nodiscard]] HdRumbleFrame Advance(float dtSeconds) noexcept;

    // Immediately silences all active voices (e.g. pause, focus loss, exit).
    void StopAll() noexcept;

    [[nodiscard]] size_t ActiveVoiceCount() const noexcept;
    [[nodiscard]] double ElapsedSeconds() const noexcept { return mNowSeconds; }

  private:
    struct Voice {
        bool Active = false;
        bool AllowWhilePaused = false;
        HdRumblePreset Preset = HdRumblePreset::None;
        float ElapsedSec = 0.0F;
        float DurationSec = 0.0F;
        float LeftGain = 0.0F;
        float RightGain = 0.0F;
        uint64_t StartOrder = 0U;
    };

    struct CooldownEntry {
        uint64_t Key = 0U;
        double LastTriggerSec = -1000.0;
    };

    RumbleStrength mStrength = RumbleStrength::Normal;
    bool mPaused = false;
    double mNowSeconds = 0.0;
    uint64_t mNextOrder = 1U;
    std::array<Voice, kMaxVoices> mVoices{};
    std::array<CooldownEntry, kCooldownSlots> mCooldowns{};
    size_t mNextCooldownSlot = 0U;
    bool mLandingArmed = false;
    double mLandingArmedSec = -1000.0;
    double mLastFootstepSec = -1000.0;
};

namespace HdRumble {

// Debug logging modes: 0 = off, 1 = log matched cues, 2 = log all short DSP
// voice starts (matched and unmatched) for authoring/verifying title tables.
void ConfigureFromEnvironmentAndFiles() noexcept;
void SetStrength(RumbleStrength strength) noexcept;
[[nodiscard]] RumbleStrength Strength() noexcept;
void SetPaused(bool paused) noexcept;
// Suppresses gameplay DSP haptics on non-course scenes (Title, File Select,
// World Map, Pause) while keeping direct UI presets (TriggerPreset) active.
void SetGameplaySuppressed(bool suppressed) noexcept;
[[nodiscard]] bool GameplaySuppressed() noexcept;
void SetDebugLevel(int level) noexcept;
[[nodiscard]] int DebugLevel() noexcept;

// Fast lock-free pre-check called inside DSP Tick before reading guest memory.
[[nodiscard]] bool ShouldObserveDspVoices() noexcept;

// Read-only DSP voice-start notification (safe to call from guest CPU thread).
// Immediate path retained for direct callers/tests; prefer OnDspVoiceEvent +
// FlushDspTick inside DSP HLE frames for monotonic DSP clock and same-tick
// landing-safe batch ordering.
void OnDspVoiceStart(const DspVoiceStartInfo& info) noexcept;

// Buffers a DSP voice event belonging to the current 160-sample DSP tick.
void OnDspVoiceEvent(const DspVoiceStartInfo& info) noexcept;

// Advances the monotonic DSP frame clock by one 160-sample frame (~4.888 ms)
// and dispatches any events buffered via OnDspVoiceEvent in landing-safe order.
void FlushDspTick() noexcept;

// Current monotonic DSP clock timestamp in seconds (DspFrameCounter * 160 / 32728).
[[nodiscard]] double CurrentDspTimestampSeconds() noexcept;

// Direct tactile trigger (e.g. Settings menu strength confirmation pulse).
void TriggerPreset(HdRumblePreset preset,
                   float leftGain = 1.0F,
                   float rightGain = 1.0F,
                   bool allowWhilePaused = false) noexcept;

// Explicit per-player tactile trigger (bit 0 = P1, bit 1 = P2, 3 = both).
void TriggerPresetForPlayer(uint8_t playerMask,
                            HdRumblePreset preset,
                            float leftGain = 1.0F,
                            float rightGain = 1.0F,
                            bool allowWhilePaused = false) noexcept;

// Atomic active haptic routing mask for DSP voice haptics (1 = P1, 2 = P2,
// 3 = both; default 1 in 1P). Setting this around a player's update scope
// routes DSP voice haptics triggered in that scope to the acting player.
void SetActiveHapticPlayerMask(uint8_t mask) noexcept;
[[nodiscard]] uint8_t ActiveHapticPlayerMask() noexcept;

// Configures the Switch Npad slot index (0..7 -> HidNpadIdType_No1..No8;
// default 0 = HidNpadIdType_No1) targeted by Player 1's external HD Rumble.
void SetPlayer1NpadSlot(uint32_t slotIndex) noexcept;

// Configures the Switch Npad slot index (0..7 -> HidNpadIdType_No1..No8;
// default 1 = HidNpadIdType_No2; 0 is valid when P1 uses Handheld rails or
// another slot) targeted by Player 2's HD Rumble channel.
void SetPlayer2NpadSlot(uint32_t slotIndex) noexcept;

// Host-testable inspection of active voice count per player channel
// (playerIndex: 0 = P1, 1 = P2).
[[nodiscard]] size_t ActiveVoiceCountForPlayer(uint8_t playerIndex) noexcept;

// Records whether the player's most recent button/stick input came from Switch
// Handheld rails (true) or an external Player 1 controller (false), so HD
// Rumble follows the controller actively in the player's hands.
void NotifyActiveInputHandheld(bool isHandheld) noexcept;

// Marks Switch vibration device handles for lazy re-initialization on the next
// active haptic cue (e.g. after sleep/wake or focus resume).
void NotifySwitchResume() noexcept;

// Advances envelopes and pushes Switch LRA vibration values (once per host
// frame). Safe no-op on desktop builds aside from advancing mixer state.
void TickHostFrame(float dtSeconds) noexcept;

// Immediately silences all active rumble voices, clears queued DSP cues, and
// zeroes Switch vibration handles unconditionally before blocking I/O (such as
// save-state capture or restore) so latching LRA motors never stay stuck on.
void SilenceForBlockingIo() noexcept;

// Stops all active effects and sends neutral zero values to all Switch motors.
void Shutdown() noexcept;

} // namespace HdRumble

} // namespace StarboardCtr
