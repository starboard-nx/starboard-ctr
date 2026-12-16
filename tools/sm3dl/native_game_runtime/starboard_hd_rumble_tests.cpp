#include "starboard_hd_rumble.h"
#include "starboard_title_hooks.h"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace {

using namespace StarboardCtr;

int gFailures = 0;

void Require(bool condition, const char* what) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++gFailures;
    }
}

void CheckMotorBounds(const HdRumbleMotorValues& m, const char* context) {
    Require(m.AmpLow >= 0.0F && m.AmpLow <= 1.0F, context);
    Require(m.AmpHigh >= 0.0F && m.AmpHigh <= 1.0F, context);
    if (m.AmpLow > 0.0F) {
        Require(m.FreqLow >= HdRumbleMixer::kMinFreqLowHz &&
                    m.FreqLow <= HdRumbleMixer::kMaxFreqLowHz,
                context);
    } else {
        Require(m.FreqLow == HdRumbleMixer::kNeutralFreqLowHz, context);
    }
    if (m.AmpHigh > 0.0F) {
        Require(m.FreqHigh >= HdRumbleMixer::kMinFreqHighHz &&
                    m.FreqHigh <= HdRumbleMixer::kMaxFreqHighHz,
                context);
    } else {
        Require(m.FreqHigh == HdRumbleMixer::kNeutralFreqHighHz, context);
    }
}

void TestWaveformHashing() {
    const std::array<int16_t, 16> coeffsA{
        100, -50, 200, -100, 300, -150, 400, -200,
        500, -250, 600, -300, 700, -350, 800, -400};
    auto coeffsB = coeffsA;
    coeffsB[7] = -201;

    std::array<uint8_t, 80> bytesA{};
    for (size_t i = 0; i < bytesA.size(); ++i) bytesA[i] = static_cast<uint8_t>(i * 7U + 3U);
    auto bytesB = bytesA;
    bytesB[63] ^= 0x01U;
    auto bytesTailChanged = bytesA;
    bytesTailChanged[70] ^= 0xFFU; // beyond 64-byte prefix

    const uint64_t hA = ComputeDspWaveformHash(2U, coeffsA.data(), bytesA.data(), bytesA.size());
    const uint64_t hADup = ComputeDspWaveformHash(2U, coeffsA.data(), bytesA.data(), 64U);
    const uint64_t hTail =
        ComputeDspWaveformHash(2U, coeffsA.data(), bytesTailChanged.data(), bytesTailChanged.size());
    const uint64_t hCoeff = ComputeDspWaveformHash(2U, coeffsB.data(), bytesA.data(), bytesA.size());
    const uint64_t hSample = ComputeDspWaveformHash(2U, coeffsA.data(), bytesB.data(), bytesB.size());
    const uint64_t hPcm16 = ComputeDspWaveformHash(1U, coeffsA.data(), bytesA.data(), bytesA.size());

    Require(hA != 0U, "waveform hash non-zero");
    Require(hA == hADup, "64-byte prefix matches longer buffer");
    Require(hA == hTail, "bytes past 64 do not perturb hash");
    Require(hA != hCoeff, "ADPCM coefficient change perturbs hash");
    Require(hA != hSample, "sample byte change perturbs hash");
    Require(hA != hPcm16, "format change perturbs hash");
}

void TestParseAndLookup() {
    Require(ParseRumbleStrength("off") == RumbleStrength::Off, "parse off");
    Require(ParseRumbleStrength("0") == RumbleStrength::Off, "parse 0");
    Require(ParseRumbleStrength(" light \n") == RumbleStrength::Light, "parse light");
    Require(ParseRumbleStrength("1") == RumbleStrength::Light, "parse 1");
    Require(ParseRumbleStrength("") == RumbleStrength::Normal, "parse empty -> normal");
    Require(ParseRumbleStrength("normal") == RumbleStrength::Normal, "parse normal");
    Require(ParseRumbleStrength("strong") == RumbleStrength::Strong, "parse strong");
    Require(ParseRumbleStrength("3") == RumbleStrength::Strong, "parse 3");

    constexpr std::array<DspHapticRule, 12> kRules{{
        {0x0100ULL, HdRumblePreset::MicroTick, 1.0F, 30U},
        {0x0200ULL, HdRumblePreset::CoinSparkle, 1.0F, 30U},
        {0x0300ULL, HdRumblePreset::LightTap, 1.0F, 30U},
        {0x0400ULL, HdRumblePreset::CrispSnap, 1.0F, 30U},
        {0x0500ULL, HdRumblePreset::MediumImpact, 1.0F, 30U},
        {0x0600ULL, HdRumblePreset::HeavyThud, 1.0F, 30U},
        {0x0700ULL, HdRumblePreset::BreakShatter, 1.0F, 30U},
        {0x0800ULL, HdRumblePreset::Explosion, 1.0F, 30U},
        {0x0900ULL, HdRumblePreset::DamageHit, 1.0F, 30U},
        {0x0A00ULL, HdRumblePreset::PowerUpSweep, 1.0F, 30U},
        {0x0B00ULL, HdRumblePreset::GoalFanfare, 1.0F, 30U},
        {0x0C00ULL, HdRumblePreset::WallClink, 1.0F, 30U},
    }};
    Require(LookupDspHapticRule(kRules, 0x0100ULL)->Preset == HdRumblePreset::MicroTick,
            "binary search first");
    Require(LookupDspHapticRule(kRules, 0x0700ULL)->Preset == HdRumblePreset::BreakShatter,
            "binary search middle");
    Require(LookupDspHapticRule(kRules, 0x0C00ULL)->Preset == HdRumblePreset::WallClink,
            "binary search last");
    Require(LookupDspHapticRule(kRules, 0x0550ULL) == nullptr, "binary search miss");
    Require(LookupDspHapticRule({}, 0x0100ULL) == nullptr, "empty span miss");
}

void TestStereoGains() {
    float l = 0.0F, r = 0.0F;
    Require(!ComputeStereoHapticGains(0.005F, 0.005F, 1.0F, &l, &r),
            "sub-threshold DSP gain suppressed");
    Require(ComputeStereoHapticGains(0.8F, 0.8F, 1.0F, &l, &r), "centered audible");
    Require(std::fabs(l - r) < 1e-4F && l > 0.9F, "centered gain balanced");

    Require(ComputeStereoHapticGains(0.8F, 0.0F, 1.0F, &l, &r), "hard-left audible");
    Require(l > r * 2.0F && r >= 0.30F, "hard-left favors left with cross-feed floor");

    float nearL = 0.0F, nearR = 0.0F, farL = 0.0F, farR = 0.0F;
    Require(ComputeStereoHapticGains(0.6F, 0.6F, 1.0F, &nearL, &nearR), "near audible");
    Require(ComputeStereoHapticGains(0.08F, 0.08F, 1.0F, &farL, &farR), "far audible");
    Require(farL < nearL * 0.7F, "distant SFX attenuated");
}

void TestAllPresetsAndBounds() {
    constexpr std::array<HdRumblePreset, 14> kPresets{
        HdRumblePreset::MicroTick,       HdRumblePreset::CoinSparkle,
        HdRumblePreset::LightTap,        HdRumblePreset::CrispSnap,
        HdRumblePreset::MediumImpact,    HdRumblePreset::HeavyThud,
        HdRumblePreset::BreakShatter,    HdRumblePreset::Explosion,
        HdRumblePreset::DamageHit,       HdRumblePreset::PowerUpSweep,
        HdRumblePreset::GoalFanfare,     HdRumblePreset::WallClink,
        HdRumblePreset::WarpShimmer,     HdRumblePreset::SettingsConfirm,
    };
    for (HdRumblePreset preset : kPresets) {
        HdRumbleMixer mixer;
        mixer.SetStrength(RumbleStrength::Strong);
        Require(mixer.Trigger(preset, 1.0F, 1.0F), "trigger preset");
        bool sawActive = false;
        for (int step = 0; step < 60; ++step) {
            const HdRumbleFrame f = mixer.Advance(0.008F);
            CheckMotorBounds(f.Left, HdRumblePresetName(preset));
            CheckMotorBounds(f.Right, HdRumblePresetName(preset));
            if (!f.IsSilent()) sawActive = true;
        }
        Require(sawActive, "preset emitted non-silent vibration");
        const HdRumbleFrame after = mixer.Advance(0.016F);
        Require(after.IsSilent() && mixer.ActiveVoiceCount() == 0U,
                "preset decayed cleanly to exact silence");
    }
}

void TestStrengthCooldownPauseAndPolyphony() {
    // Strength ordering.
    auto peakFor = [](RumbleStrength s) {
        HdRumbleMixer m;
        m.SetStrength(s);
        (void)m.Trigger(HdRumblePreset::HeavyThud, 1.0F, 1.0F);
        (void)m.Advance(0.012F);
        return m.Advance(0.012F).Left.AmpLow;
    };
    const float pOff = peakFor(RumbleStrength::Off);
    const float pLight = peakFor(RumbleStrength::Light);
    const float pNormal = peakFor(RumbleStrength::Normal);
    const float pStrong = peakFor(RumbleStrength::Strong);
    Require(pOff == 0.0F && pLight > 0.0F && pLight < pNormal && pNormal < pStrong,
            "strength scaling strictly monotonic");

    // Cooldown deduplication.
    HdRumbleMixer mixer;
    mixer.SetStrength(RumbleStrength::Normal);
    Require(mixer.Trigger(HdRumblePreset::CoinSparkle, 1.0F, 1.0F, 0x1234ULL, 50U),
            "first trigger succeeds");
    (void)mixer.Advance(0.020F);
    Require(!mixer.Trigger(HdRumblePreset::CoinSparkle, 1.0F, 1.0F, 0x1234ULL, 50U),
            "retrigger inside cooldown suppressed");
    (void)mixer.Advance(0.040F);
    Require(mixer.Trigger(HdRumblePreset::CoinSparkle, 1.0F, 1.0F, 0x1234ULL, 50U),
            "retrigger after cooldown allowed");

    // Pause silences gameplay voices but permits menu feedback pulses.
    mixer.StopAll();
    Require(mixer.Trigger(HdRumblePreset::Explosion, 1.0F, 1.0F), "explosion starts");
    mixer.SetPaused(true);
    Require(mixer.ActiveVoiceCount() == 0U, "pause clears gameplay voices");
    Require(!mixer.Trigger(HdRumblePreset::LightTap, 1.0F, 1.0F), "gameplay trigger blocked while paused");
    Require(mixer.Trigger(HdRumblePreset::SettingsConfirm, 1.0F, 1.0F, 0U, 0U, true),
            "settings confirmation pulse allowed while paused");
    const HdRumbleFrame confirmFrame = mixer.Advance(0.010F);
    Require(!confirmFrame.IsSilent() || !mixer.Advance(0.010F).IsSilent(),
            "settings confirmation pulse emits output while paused");
    mixer.SetPaused(false);

    // Polyphony saturation evicts oldest voice without crashing.
    mixer.StopAll();
    for (int i = 0; i < 16; ++i) {
        Require(mixer.Trigger(HdRumblePreset::MediumImpact, 0.8F, 0.4F), "polyphony trigger");
    }
    Require(mixer.ActiveVoiceCount() == HdRumbleMixer::kMaxVoices, "voice count capped at kMaxVoices");
    const HdRumbleFrame panFrame = mixer.Advance(0.012F);
    Require(panFrame.Left.AmpLow > panFrame.Right.AmpLow, "stereo panning preserved");
}

void TestRuntimeRoutingWithTitleHooks() {
    static constexpr std::array<DspHapticRule, 1> kTestTable{{
        {0xCAFEBABE12345678ULL, HdRumblePreset::MediumImpact, 1.0F, 20U},
    }};
    const TitleHooks previous = GetTitleHooks();
    TitleHooks hooks = previous;
    hooks.DspHaptics = {};
    SetTitleHooks(hooks);
    HdRumble::SetDebugLevel(0);
    HdRumble::SetStrength(RumbleStrength::Normal);
    Require(!HdRumble::ShouldObserveDspVoices(), "observer disabled when table empty");

    hooks.DspHaptics = kTestTable;
    SetTitleHooks(hooks);
    Require(HdRumble::ShouldObserveDspVoices(), "observer enabled when table non-empty");

    HdRumble::SetStrength(RumbleStrength::Off);
    Require(!HdRumble::ShouldObserveDspVoices(), "observer disabled when rumble off");

    HdRumble::SetStrength(RumbleStrength::Normal);
    HdRumble::SetPaused(false);
    DspVoiceStartInfo info{};
    info.WaveformHash = 0xCAFEBABE12345678ULL;
    info.Format = 2U;
    info.SampleLength = 4096U;
    info.GainLeft = 0.9F;
    info.GainRight = 0.9F;
    HdRumble::OnDspVoiceStart(info);
    HdRumble::TickHostFrame(0.016F);
    HdRumble::Shutdown();

    SetTitleHooks(previous);
}

} // namespace

int main() {
    TestWaveformHashing();
    TestParseAndLookup();
    TestStereoGains();
    TestAllPresetsAndBounds();
    TestStrengthCooldownPauseAndPolyphony();
    TestRuntimeRoutingWithTitleHooks();
    if (gFailures != 0) {
        std::fprintf(stderr, "starboard_hd_rumble_tests: %d failure(s)\n", gFailures);
        return EXIT_FAILURE;
    }
    std::printf("starboard_hd_rumble_tests: ok\n");
    return EXIT_SUCCESS;
}
