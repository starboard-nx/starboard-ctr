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

    // Negative phase-inverted surround gains must never be zeroed out.
    float posL = 0.0F, posR = 0.0F, negL = 0.0F, negR = 0.0F;
    Require(ComputeStereoHapticGains(0.35F, 0.35F, 1.0F, &posL, &posR), "positive surround audible");
    Require(ComputeStereoHapticGains(-0.35F, -0.35F, 1.0F, &negL, &negR),
            "negative phase-inverted surround audible");
    Require(std::fabs(posL - negL) < 1e-5F && std::fabs(posR - negR) < 1e-5F,
            "negative surround gain matches positive magnitude");

    Require(ComputeStereoHapticGains(-0.40F, 0.0F, 1.0F, &negL, &negR),
            "asymmetric negative surround audible");
    Require(negL > negR * 2.0F && negR >= 0.30F,
            "asymmetric negative surround preserves left panning and cross-feed");

    // Quadratic archive volume calibration: cutoff at 0.025, crisp near-field
    // punch around 0.09-0.25, and 0.22 floor for quiet audible cues.
    Require(!ComputeStereoHapticGains(0.020F, 0.020F, 1.0F, &l, &r),
            "below 0.025 cutoff suppressed");
    Require(ComputeStereoHapticGains(0.028F, 0.028F, 1.0F, &l, &r),
            "quiet 0.028 cue passes cutoff");
    Require(l >= 0.21F && r >= 0.21F, "quiet audible cue respects 0.22 distance floor");

    Require(ComputeStereoHapticGains(0.09F, 0.09F, 1.0F, &l, &r),
            "typical 0.09 quadratic volume audible");
    Require(l > 0.60F && r > 0.60F, "0.09 quadratic volume retains crisp punch");
}

void TestSlicePeakSamplingAndLowCadence() {
    constexpr std::array<HdRumblePreset, 15> kPresets{
        HdRumblePreset::MicroTick,       HdRumblePreset::CoinSparkle,
        HdRumblePreset::LightTap,        HdRumblePreset::CrispSnap,
        HdRumblePreset::MediumImpact,    HdRumblePreset::HeavyThud,
        HdRumblePreset::BreakShatter,    HdRumblePreset::Explosion,
        HdRumblePreset::DamageHit,       HdRumblePreset::PowerUpSweep,
        HdRumblePreset::GoalFanfare,     HdRumblePreset::WallClink,
        HdRumblePreset::WarpShimmer,     HdRumblePreset::SettingsConfirm,
        HdRumblePreset::SoftLand,
    };

    // 30 Hz cadence (dt = 33.3 ms): every preset must fire cleanly on frame 0
    // and decay to exact silence without skipping short envelopes.
    for (HdRumblePreset preset : kPresets) {
        HdRumbleMixer mixer;
        mixer.SetStrength(RumbleStrength::Normal);
        Require(mixer.Trigger(preset, 1.0F, 1.0F), "30 Hz trigger preset");
        const HdRumbleFrame first = mixer.Advance(0.0333F);
        CheckMotorBounds(first.Left, HdRumblePresetName(preset));
        CheckMotorBounds(first.Right, HdRumblePresetName(preset));
        Require(!first.IsSilent(), "30 Hz frame 0 never drops short preset");
        float peak = std::max(first.Left.AmpLow, first.Left.AmpHigh);
        for (int step = 0; step < 12; ++step) {
            const HdRumbleFrame f = mixer.Advance(0.0333F);
            CheckMotorBounds(f.Left, HdRumblePresetName(preset));
            CheckMotorBounds(f.Right, HdRumblePresetName(preset));
            peak = std::max(peak, std::max(f.Left.AmpLow, f.Left.AmpHigh));
        }
        Require(peak >= 0.06F, "30 Hz preset reaches felt peak amplitude");
        Require(mixer.Advance(0.0333F).IsSilent() && mixer.ActiveVoiceCount() == 0U,
                "30 Hz preset decays to exact silence");
    }

    // 60 ms frame hitch: even the shortest presets must emit strong output
    // instead of clamping midpoint sampling to u = 1.0 (zero).
    for (HdRumblePreset preset : kPresets) {
        HdRumbleMixer mixer;
        mixer.SetStrength(RumbleStrength::Normal);
        Require(mixer.Trigger(preset, 1.0F, 1.0F), "60 ms hitch trigger preset");
        const HdRumbleFrame hitch = mixer.Advance(0.060F);
        CheckMotorBounds(hitch.Left, HdRumblePresetName(preset));
        CheckMotorBounds(hitch.Right, HdRumblePresetName(preset));
        Require(!hitch.IsSilent(), "60 ms hitch never drops preset");
    }

    // Zero-dt tick (e.g. focus resume): emits immediate non-silent sample
    // without advancing voice time or dropping the voice.
    for (HdRumblePreset preset :
         {HdRumblePreset::MicroTick, HdRumblePreset::CoinSparkle,
          HdRumblePreset::SettingsConfirm}) {
        HdRumbleMixer mixer;
        mixer.SetStrength(RumbleStrength::Normal);
        Require(mixer.Trigger(preset, 1.0F, 1.0F), "0-dt trigger preset");
        const HdRumbleFrame zeroDt = mixer.Advance(0.0F);
        CheckMotorBounds(zeroDt.Left, HdRumblePresetName(preset));
        CheckMotorBounds(zeroDt.Right, HdRumblePresetName(preset));
        Require(!zeroDt.IsSilent(), "0-dt tick emits immediate attack");
        Require(mixer.ElapsedSeconds() == 0.0 && mixer.ActiveVoiceCount() == 1U,
                "0-dt tick does not advance mixer clock or expire voice");
    }

    // CoinSparkle at 30 Hz: must never land in the inter-pip silent gap and
    // must deliver both the first and brighter second metallic pips.
    {
        HdRumbleMixer mixer;
        mixer.SetStrength(RumbleStrength::Normal);
        Require(mixer.Trigger(HdRumblePreset::CoinSparkle, 1.0F, 1.0F),
                "CoinSparkle 30 Hz trigger");
        const HdRumbleFrame f0 = mixer.Advance(0.0333F);
        const HdRumbleFrame f1 = mixer.Advance(0.0333F);
        const HdRumbleFrame f2 = mixer.Advance(0.0333F);
        CheckMotorBounds(f0.Left, "CoinSparkle 30Hz f0");
        CheckMotorBounds(f1.Left, "CoinSparkle 30Hz f1");
        Require(f0.Left.AmpHigh >= 0.10F, "CoinSparkle 30 Hz frame 0 delivers first pip");
        Require(f1.Left.AmpHigh >= 0.13F, "CoinSparkle 30 Hz frame 1 delivers second pip");
        Require(f1.Left.FreqHigh > f0.Left.FreqHigh,
                "CoinSparkle 30 Hz second pip steps up to brighter frequency");
        Require(f2.IsSilent() && mixer.ActiveVoiceCount() == 0U,
                "CoinSparkle 30 Hz ends cleanly after second pip");
    }
}

void TestTactileFloorAndQuadraticPeakOutput() {
    // Low quadratic DSP peak (0.09F) must produce felt LRA output at 60 Hz & 30 Hz.
    float gL = 0.0F, gR = 0.0F;
    Require(ComputeStereoHapticGains(0.09F, 0.09F, 1.0F, &gL, &gR),
            "0.09 DSP peak passes stereo gain computation");
    for (const float dt : {0.016F, 0.0333F}) {
        HdRumbleMixer mixer;
        mixer.SetStrength(RumbleStrength::Normal);
        Require(mixer.Trigger(HdRumblePreset::MicroTick, gL, gR),
                "trigger low-peak MicroTick");
        const HdRumbleFrame f = mixer.Advance(dt);
        CheckMotorBounds(f.Left, "low-peak MicroTick");
        CheckMotorBounds(f.Right, "low-peak MicroTick");
        const float peak = std::max(f.Left.AmpLow, f.Left.AmpHigh);
        Require(peak >= 0.050F * RumbleStrengthGain(RumbleStrength::Normal) - 1e-4F,
                "0.09 quadratic peak produces felt tactile output");
    }

    // Tactile floor lifts quiet non-trivial cues while preserving stereo ratio,
    // exact zero on silent motors, and strict Off < Light < Normal < Strong order.
    auto quietPeakFor = [](RumbleStrength s, float rightGain, HdRumbleFrame* outFrame) {
        HdRumbleMixer m;
        m.SetStrength(s);
        (void)m.Trigger(HdRumblePreset::MicroTick, 0.15F, rightGain);
        const HdRumbleFrame f = m.Advance(0.016F);
        if (outFrame != nullptr) *outFrame = f;
        return std::max(f.Left.AmpLow, f.Left.AmpHigh);
    };
    HdRumbleFrame stereoFrame{};
    const float qOff = quietPeakFor(RumbleStrength::Off, 0.075F, nullptr);
    const float qLight = quietPeakFor(RumbleStrength::Light, 0.075F, nullptr);
    const float qNormal = quietPeakFor(RumbleStrength::Normal, 0.075F, &stereoFrame);
    const float qStrong = quietPeakFor(RumbleStrength::Strong, 0.075F, nullptr);
    Require(qOff == 0.0F && qLight > 0.014F && qLight < qNormal && qNormal < qStrong,
            "tactile-floored quiet cues stay strictly monotonic across strengths");
    Require(qNormal >= 0.050F * RumbleStrengthGain(RumbleStrength::Normal) - 1e-4F,
            "tactile floor lifts quiet active cue to felt minimum");
    Require(stereoFrame.Left.AmpHigh > stereoFrame.Right.AmpHigh * 1.8F,
            "tactile floor preserves stereo panning ratio");

    HdRumbleFrame oneSided{};
    (void)quietPeakFor(RumbleStrength::Normal, 0.0F, &oneSided);
    CheckMotorBounds(oneSided.Left, "one-sided tactile floor left");
    CheckMotorBounds(oneSided.Right, "one-sided tactile floor right");
    Require(oneSided.Left.AmpHigh >= 0.050F * RumbleStrengthGain(RumbleStrength::Normal) - 1e-4F &&
                oneSided.Right.IsSilent(),
            "tactile floor keeps silent motor strictly zero");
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
    HdRumble::NotifyActiveInputHandheld(true);
    HdRumble::NotifySwitchResume();
    DspVoiceStartInfo info{};
    info.WaveformHash = 0xCAFEBABE12345678ULL;
    info.Format = 2U;
    info.SampleLength = 4096U;
    info.GainLeft = -0.25F;
    info.GainRight = 0.25F;
    HdRumble::OnDspVoiceStart(info);
    HdRumble::TickHostFrame(0.016F);
    HdRumble::NotifyActiveInputHandheld(false);
    HdRumble::TickHostFrame(0.0333F);
    HdRumble::Shutdown();

    SetTitleHooks(previous);
}

} // namespace

void TestLandingLatchAndFootstepSuppression() {
    HdRumbleMixer mixer;
    mixer.SetStrength(RumbleStrength::Normal);
    const DspHapticRule jumpRule{0x1001ULL, HdRumblePreset::MicroTick, 0.55F, 80U, kDspHapticFlagArmLanding};
    const DspHapticRule landRule{0x1002ULL, HdRumblePreset::SoftLand, 0.85F, 70U, kDspHapticFlagConsumeLanding};
    const DspHapticRule footRRule{0x1003ULL, HdRumblePreset::None, 0.0F, 0U, kDspHapticFlagDisarmLanding};
    const DspHapticRule heavyRule{0x1004ULL, HdRumblePreset::HeavyThud, 1.00F, 90U, kDspHapticFlagDisarmLanding};

    // Walking without jumping: left-footstep/land waveform stays silent.
    Require(!mixer.TriggerDspRule(landRule, 0.9F, 0.9F), "unarmed landing/footstep stays silent");

    // Jump arms landing -> land 0.25s later fires SoftLand -> next left step stays silent.
    Require(mixer.TriggerDspRule(jumpRule, 0.55F, 0.55F), "jump fires MicroTick and arms landing");
    for (int i = 0; i < 15; ++i) (void)mixer.Advance(0.01667F);
    Require(mixer.TriggerDspRule(landRule, 0.85F, 0.85F), "armed landing fires SoftLand");
    const HdRumbleFrame landFrame = mixer.Advance(0.01667F);
    Require(landFrame.Left.AmpLow > 0.12F && landFrame.Right.AmpLow > 0.12F, "SoftLand emits grounded low-band pulse");
    for (int i = 0; i < 12; ++i) (void)mixer.Advance(0.01667F);
    Require(!mixer.TriggerDspRule(landRule, 0.85F, 0.85F), "second left footstep after landing stays silent");

    // Right footstep disarms stale jump latch so walking never triggers SoftLand.
    Require(mixer.TriggerDspRule(jumpRule, 0.55F, 0.55F), "second jump arms landing");
    for (int i = 0; i < 12; ++i) (void)mixer.Advance(0.01667F);
    Require(!mixer.TriggerDspRule(footRRule, 0.0F, 0.0F), "silent right footstep does not rumble");
    Require(!mixer.TriggerDspRule(landRule, 0.85F, 0.85F), "right footstep disarms landing latch");

    // Ground pound fires HeavyThud and disarms landing latch so SoftLand does not double-fire.
    Require(mixer.TriggerDspRule(jumpRule, 0.55F, 0.55F), "third jump arms landing");
    for (int i = 0; i < 12; ++i) (void)mixer.Advance(0.01667F);
    Require(mixer.TriggerDspRule(heavyRule, 1.0F, 1.0F), "ground pound fires HeavyThud");
    Require(!mixer.TriggerDspRule(landRule, 0.85F, 0.85F), "ground pound disarms soft-land follow-up");

    // Long jump glide (5.4s < 8.0s max airtime) still fires SoftLand.
    Require(mixer.TriggerDspRule(jumpRule, 0.55F, 0.55F), "fourth jump arms landing");
    for (int i = 0; i < 60; ++i) (void)mixer.Advance(0.09F); // 5.4s
    Require(mixer.TriggerDspRule(landRule, 0.85F, 0.85F), "long glide within 8.0s window triggers landing");

    // Expired jump (> 8.0s) does not fire stale landing.
    Require(mixer.TriggerDspRule(jumpRule, 0.55F, 0.55F), "fifth jump arms landing");
    for (int i = 0; i < 95; ++i) (void)mixer.Advance(0.09F); // 8.55s
    Require(!mixer.TriggerDspRule(landRule, 0.85F, 0.85F), "expired jump latch (>8s) does not trigger");

    // Takeoff grace window (0.14s): a right footstep fired shortly after jump takeoff
    // must NOT disarm the freshly armed jump latch.
    {
        HdRumbleMixer m;
        m.SetStrength(RumbleStrength::Normal);
        const double tJump = 1.00;
        Require(m.TriggerDspRule(jumpRule, 0.55F, 0.55F, tJump), "grace test jump arms");
        Require(m.LandingArmed(), "landing armed immediately after jump");
        Require(!m.TriggerDspRule(footRRule, 0.0F, 0.0F, tJump + 0.06), "footstep inside 0.14s grace silent");
        Require(m.LandingArmed(), "footstep inside 0.14s takeoff grace preserves landing latch");
        Require(m.TriggerDspRule(landRule, 0.85F, 0.85F, tJump + 0.28), "landing after grace-period footstep fires");

        // Outside grace window (> 0.14s), footstep disarms normally.
        Require(m.TriggerDspRule(jumpRule, 0.55F, 0.55F, 2.00), "post-grace jump arms");
        Require(!m.TriggerDspRule(footRRule, 0.0F, 0.0F, 2.20), "post-grace footstep silent");
        Require(!m.LandingArmed(), "footstep after 0.14s grace disarms landing latch");

        // Minimum airtime 0.05s: 0.03s blocked, 0.06s allowed.
        Require(m.TriggerDspRule(jumpRule, 0.55F, 0.55F, 3.00), "short hop jump arms");
        Require(!m.TriggerDspRule(landRule, 0.85F, 0.85F, 3.03), "landing before 0.05s min airtime ignored");
        Require(m.LandingArmed(), "too-early landing keeps latch armed");
        Require(m.TriggerDspRule(landRule, 0.85F, 0.85F, 3.06), "landing at 0.06s (>= 0.05s) fires SoftLand");
    }

    // Same-tick batch ordering: ConsumeLanding runs BEFORE Preset::None disarms,
    // while HeavyThud disarms run BEFORE ConsumeLanding.
    {
        HdRumbleMixer m;
        m.SetStrength(RumbleStrength::Normal);
        Require(m.TriggerDspRule(jumpRule, 0.55F, 0.55F, 1.00), "batch test jump 1");
        const std::array<DspTickRuleEvent, 2> footAndLand{{
            {footRRule, 0.0F, 0.0F},
            {landRule, 0.85F, 0.85F},
        }};
        const size_t fired1 = m.ProcessDspTickBatch(footAndLand, 1.35);
        Require(fired1 == 1U && !m.LandingArmed(),
                "same-tick FootNoteR + LandS fires SoftLand instead of disarming it");

        Require(m.TriggerDspRule(jumpRule, 0.55F, 0.55F, 2.00), "batch test jump 2");
        const std::array<DspTickRuleEvent, 2> poundAndLand{{
            {landRule, 0.85F, 0.85F},
            {heavyRule, 1.0F, 1.0F},
        }};
        const size_t fired2 = m.ProcessDspTickBatch(poundAndLand, 2.35);
        Require(fired2 == 1U && !m.LandingArmed(),
                "same-tick HeavyThud + LandS fires HeavyThud and disarms SoftLand");

        // Low-gain ArmLanding (below audible threshold) still arms landing without emitting takeoff rumble.
        const std::array<DspTickRuleEvent, 1> quietJump{{
            {jumpRule, 0.0F, 0.0F},
        }};
        Require(m.ProcessDspTickBatch(quietJump, 3.00) == 0U && m.LandingArmed(),
                "inaudible jump still arms landing latch");
        Require(m.TriggerDspRule(landRule, 0.85F, 0.85F, 3.30),
                "landing fires after inaudible jump arm");

        // Same-tick HeavyThud (phase 0) + ArmLanding (phase 3) must NOT leave
        // mLandingArmed set (prevents phantom Ground Pound landing re-arm).
        const std::array<DspTickRuleEvent, 2> poundAndArm{{
            {jumpRule, 0.0F, 0.0F},
            {heavyRule, 1.0F, 1.0F},
        }};
        const size_t firedPoundArm = m.ProcessDspTickBatch(poundAndArm, 4.00);
        Require(firedPoundArm == 1U && !m.LandingArmed(),
                "same-tick HeavyThud + ArmLanding suppresses phantom landing re-arm");
        Require(!m.TriggerDspRule(landRule, 0.85F, 0.85F, 4.35),
                "follow-up LandS after same-tick HeavyThud + ArmLanding stays silent");

        // Lifted SoftLand preset amplitude reaches crisp felt low/high peaks.
        {
            HdRumbleMixer softMixer;
            softMixer.SetStrength(RumbleStrength::Normal);
            Require(softMixer.Trigger(HdRumblePreset::SoftLand, 1.0F, 1.0F),
                    "trigger SoftLand peak check");
            float maxLow = 0.0F;
            float maxHigh = 0.0F;
            for (int step = 0; step < 8; ++step) {
                const HdRumbleFrame f = softMixer.Advance(0.016F);
                maxLow = std::max(maxLow, f.Left.AmpLow);
                maxHigh = std::max(maxHigh, f.Left.AmpHigh);
            }
            const float gain = RumbleStrengthGain(RumbleStrength::Normal);
            Require(maxLow >= 0.38F * gain && maxHigh >= 0.21F * gain,
                    "lifted SoftLand reaches crisp low and high peak amplitudes");
        }

        // SilenceForBlockingIo clears pending DSP events and active voices safely.
        HdRumble::SetStrength(RumbleStrength::Normal);
        HdRumble::SetPaused(false);
        HdRumble::SetGameplaySuppressed(false);
        HdRumble::TriggerPreset(HdRumblePreset::HeavyThud, 1.0F, 1.0F);
        HdRumble::SilenceForBlockingIo();
        HdRumble::TickHostFrame(0.016F);
    }
}

void TestMonotonicDspClockAndGameplaySuppression() {
    // 1. Monotonic DSP timestamps eliminate host-thread cadence jitter on 65 ms cooldowns.
    {
        HdRumbleMixer m;
        m.SetStrength(RumbleStrength::Normal);
        constexpr uint64_t kHash = 0x55AA1122ULL;
        constexpr uint32_t kCooldownMs = 65U;
        double dspClock = 0.0;
        int fired = 0;
        for (int pulse = 0; pulse < 4; ++pulse) {
            // Host thread does NOT advance uniformly between pulses (0 ms jitter),
            // yet 14 DSP frames (~68.44 ms > 65 ms) must let all 4 pulses fire cleanly!
            if (m.Trigger(HdRumblePreset::LightTap, 0.8F, 0.8F, kHash, kCooldownMs, false, dspClock)) {
                ++fired;
            }
            dspClock += 14.0 * HdRumbleMixer::kDspFrameSeconds;
        }
        Require(fired == 4, "4 pulses spaced 14 DSP frames apart all fire past 65 ms cooldown");

        // Inside 65 ms (12 DSP frames = ~58.7 ms) is cleanly deduplicated.
        Require(!m.Trigger(HdRumblePreset::LightTap, 0.8F, 0.8F, kHash, kCooldownMs, false,
                           dspClock - 2.0 * HdRumbleMixer::kDspFrameSeconds),
                "pulse inside 65 ms DSP-clock cooldown is suppressed");
    }

    // 2. Gameplay suppression via SetGameplaySuppressed and TitleHooks::IsGameplayHapticsSuppressed.
    {
        static bool sTitleSuppressed = false;
        static constexpr std::array<DspHapticRule, 1> kRule{{
            {0x777788889999AAAAULL, HdRumblePreset::MediumImpact, 1.0F, 20U},
        }};
        const TitleHooks saved = GetTitleHooks();
        TitleHooks hooks = saved;
        hooks.DspHaptics = kRule;
        hooks.IsGameplayHapticsSuppressed = []() noexcept -> bool { return sTitleSuppressed; };
        SetTitleHooks(hooks);

        HdRumble::SetStrength(RumbleStrength::Normal);
        HdRumble::SetPaused(false);
        HdRumble::SetGameplaySuppressed(false);
        sTitleSuppressed = false;
        Require(!HdRumble::GameplaySuppressed() && HdRumble::ShouldObserveDspVoices(),
                "gameplay haptics active by default");

        HdRumble::SetGameplaySuppressed(true);
        Require(HdRumble::GameplaySuppressed() && !HdRumble::ShouldObserveDspVoices(),
                "SetGameplaySuppressed(true) suppresses DSP voice observation");
        // UI presets still work cleanly while gameplay haptics are suppressed.
        HdRumble::TriggerPreset(HdRumblePreset::SettingsConfirm, 0.8F, 0.8F, true);
        HdRumble::TickHostFrame(0.016F);

        HdRumble::SetGameplaySuppressed(false);
        sTitleSuppressed = true;
        Require(HdRumble::GameplaySuppressed() && !HdRumble::ShouldObserveDspVoices(),
                "TitleHooks::IsGameplayHapticsSuppressed suppresses DSP voice observation");

        sTitleSuppressed = false;
        Require(!HdRumble::GameplaySuppressed() && HdRumble::ShouldObserveDspVoices(),
                "clearing title hook suppression restores DSP observation");

        // Verify FlushDspTick advances the monotonic DSP clock.
        const double beforeClock = HdRumble::CurrentDspTimestampSeconds();
        HdRumble::FlushDspTick();
        const double afterClock = HdRumble::CurrentDspTimestampSeconds();
        Require(std::fabs((afterClock - beforeClock) - HdRumbleMixer::kDspFrameSeconds) < 1e-6,
                "FlushDspTick advances monotonic DSP timestamp by one 160-sample frame");

        HdRumble::Shutdown();
        SetTitleHooks(saved);
    }
}

void TestPerPlayerRoutingAndDspScopeMask() {
    static constexpr std::array<DspHapticRule, 1> kTestTable{{
        {0x0123456789ABCDEFULL, HdRumblePreset::HeavyThud, 1.0F, 10U},
    }};
    const TitleHooks previous = GetTitleHooks();
    TitleHooks hooks = previous;
    hooks.DspHaptics = kTestTable;
    hooks.IsGameplayHapticsSuppressed = nullptr;
    SetTitleHooks(hooks);

    HdRumble::Shutdown();
    HdRumble::SetStrength(RumbleStrength::Normal);
    HdRumble::SetPaused(false);
    HdRumble::SetGameplaySuppressed(false);
    HdRumble::SetActiveHapticPlayerMask(kHapticPlayer1);
    Require(HdRumble::ActiveHapticPlayerMask() == kHapticPlayer1,
            "default active haptic player mask is P1");

    // Direct explicit TriggerPresetForPlayer routes cleanly to P1, P2, or both.
    HdRumble::TriggerPresetForPlayer(kHapticPlayer2, HdRumblePreset::MediumImpact, 0.8F, 0.8F);
    Require(HdRumble::ActiveVoiceCountForPlayer(0U) == 0U &&
                HdRumble::ActiveVoiceCountForPlayer(1U) == 1U,
            "TriggerPresetForPlayer(P2) activates only P2 mixer");
    HdRumble::SilenceForBlockingIo();
    Require(HdRumble::ActiveVoiceCountForPlayer(0U) == 0U &&
                HdRumble::ActiveVoiceCountForPlayer(1U) == 0U,
            "SilenceForBlockingIo stops both P1 and P2 mixers");

    HdRumble::TriggerPresetForPlayer(kHapticAllPlayers, HdRumblePreset::Explosion, 0.9F, 0.9F);
    Require(HdRumble::ActiveVoiceCountForPlayer(0U) == 1U &&
                HdRumble::ActiveVoiceCountForPlayer(1U) == 1U,
            "TriggerPresetForPlayer(both) activates P1 and P2 mixers");
    HdRumble::SilenceForBlockingIo();

    // Scoped DSP voice batch captures ActiveHapticPlayerMask at event time so
    // P2 voice events route strictly to P2 even after mask restores to P1 before FlushDspTick.
    DspVoiceStartInfo info{};
    info.WaveformHash = 0x0123456789ABCDEFULL;
    info.Format = 2U;
    info.SampleLength = 2048U;
    info.GainLeft = 0.5F;
    info.GainRight = 0.5F;
    HdRumble::SetActiveHapticPlayerMask(kHapticPlayer2);
    HdRumble::OnDspVoiceEvent(info);
    HdRumble::SetActiveHapticPlayerMask(kHapticPlayer1);
    HdRumble::FlushDspTick();
    Require(HdRumble::ActiveVoiceCountForPlayer(0U) == 0U &&
                HdRumble::ActiveVoiceCountForPlayer(1U) == 1U,
            "DSP batch routes P2-scoped voice strictly to P2 mixer");

    // Advance host frame past HeavyThud duration -> both channels decay to 0.
    for (int i = 0; i < 12; ++i) {
        HdRumble::TickHostFrame(0.016F);
    }
    Require(HdRumble::ActiveVoiceCountForPlayer(0U) == 0U &&
                HdRumble::ActiveVoiceCountForPlayer(1U) == 0U,
            "TickHostFrame advances and decays P2 mixer cleanly");

    // OnDspVoiceStart with both players mask triggers both channels.
    HdRumble::SetActiveHapticPlayerMask(kHapticAllPlayers);
    HdRumble::OnDspVoiceStart(info);
    Require(HdRumble::ActiveVoiceCountForPlayer(0U) == 1U &&
                HdRumble::ActiveVoiceCountForPlayer(1U) == 1U,
            "OnDspVoiceStart with P1|P2 mask activates both mixers");

    HdRumble::SetActiveHapticPlayerMask(kHapticPlayer1);
    HdRumble::SetPlayer2NpadSlot(1U);
    HdRumble::Shutdown();
    SetTitleHooks(previous);
}

int main() {
    TestWaveformHashing();
    TestParseAndLookup();
    TestStereoGains();
    TestAllPresetsAndBounds();
    TestSlicePeakSamplingAndLowCadence();
    TestTactileFloorAndQuadraticPeakOutput();
    TestStrengthCooldownPauseAndPolyphony();
    TestLandingLatchAndFootstepSuppression();
    TestMonotonicDspClockAndGameplaySuppression();
    TestRuntimeRoutingWithTitleHooks();
    TestPerPlayerRoutingAndDspScopeMask();
    if (gFailures != 0) {
        std::fprintf(stderr, "starboard_hd_rumble_tests: %d failure(s)\n", gFailures);
        return EXIT_FAILURE;
    }
    std::printf("starboard_hd_rumble_tests: ok\n");
    return EXIT_SUCCESS;
}
