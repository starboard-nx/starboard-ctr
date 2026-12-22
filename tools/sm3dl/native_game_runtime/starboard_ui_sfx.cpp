#include "starboard_ui_sfx.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <mutex>

namespace StarboardCtr {
namespace {

constexpr double kTwoPi = 6.28318530717958647692;
constexpr double kPi = 3.14159265358979323846;
constexpr double kStealFadeSec = 0.0025;
constexpr size_t kPendingCapacity = 16U;

struct PendingTrigger {
    UiSfxEvent Event = UiSfxEvent::None;
    float GainScale = 1.0F;
};

struct GlobalUiSfxState {
    std::mutex QueueMutex;
    std::array<PendingTrigger, kPendingCapacity> Queue{};
    size_t Head = 0U;
    size_t Count = 0U;
    std::atomic<bool> ActiveFlag{false};

    std::mutex MixMutex;
    UiSfxMixer Mixer{};

    std::mutex WakeMutex;
    const void* WakeOwner = nullptr;
    std::function<void()> WakeCallback;
};

GlobalUiSfxState& GlobalState() noexcept {
    static GlobalUiSfxState state{};
    return state;
}

// Smooth cosine attack + exponential decay envelope for warm acoustic chimes.
float NoteEnvelope(double localTime, double attackSec, double decayRate, double durationSec) noexcept {
    if (localTime < 0.0 || localTime >= durationSec) {
        return 0.0F;
    }
    double attack = 1.0;
    if (attackSec > 0.0 && localTime < attackSec) {
        attack = 0.5 - 0.5 * std::cos(kPi * (localTime / attackSec));
    }
    double decay = std::exp(-decayRate * localTime);
    const double tailStart = durationSec * 0.78;
    if (localTime > tailStart && durationSec > tailStart) {
        const double u = (localTime - tailStart) / (durationSec - tailStart);
        decay *= 0.5 + 0.5 * std::cos(kPi * std::clamp(u, 0.0, 1.0));
    }
    return static_cast<float>(attack * decay);
}

// Soft woody/bell harmonic tone: fundamental sine + decaying warm 2nd harmonic.
float WarmChimeSample(double phase, double localTime, float harmonic2, double harmonic2Decay) noexcept {
    const double s1 = std::sin(phase);
    if (harmonic2 <= 0.0F) {
        return static_cast<float>(s1);
    }
    const double h2Amp = static_cast<double>(harmonic2) * std::exp(-harmonic2Decay * std::max(0.0, localTime));
    return static_cast<float>((s1 + h2Amp * std::sin(phase * 2.0)) / (1.0 + static_cast<double>(harmonic2)));
}

int16_t ClampToS16(int32_t value) noexcept {
    return static_cast<int16_t>(std::clamp<int32_t>(value, -32768, 32767));
}

} // namespace

void UiSfxMixer::ConfigureVoice(Voice& voice, UiSfxEvent event, float gainScale,
                                uint64_t age) noexcept {
    voice = {};
    voice.Active = true;
    voice.Kind = event;
    voice.Gain = std::clamp(gainScale, 0.0F, 2.0F);
    voice.Age = age;
    switch (event) {
    case UiSfxEvent::Open:
        voice.DurationSec = 0.160;
        break;
    case UiSfxEvent::Close:
        voice.DurationSec = 0.145;
        break;
    case UiSfxEvent::Cursor:
        voice.DurationSec = 0.042;
        break;
    case UiSfxEvent::Tab:
        voice.DurationSec = 0.105;
        break;
    case UiSfxEvent::Confirm:
        voice.DurationSec = 0.125;
        break;
    case UiSfxEvent::Cancel:
        voice.DurationSec = 0.098;
        break;
    case UiSfxEvent::Equip:
        voice.DurationSec = 0.165;
        break;
    case UiSfxEvent::Tick:
        voice.DurationSec = 0.036;
        break;
    case UiSfxEvent::None:
    default:
        voice.Active = false;
        break;
    }
}

void UiSfxMixer::Trigger(UiSfxEvent event, float gainScale) noexcept {
    if (event == UiSfxEvent::None || gainScale <= 0.0F) {
        return;
    }
    if (event == UiSfxEvent::Cursor) {
        if (mCursorCooldownSec > 0.0) {
            return;
        }
        mCursorCooldownSec = 0.028;
        for (Voice& v : mVoices) {
            if (v.Active && v.Kind == UiSfxEvent::Cursor && v.FadeOutStartSec < 0.0) {
                v.FadeOutStartSec = v.ElapsedSec;
            }
        }
    } else if (event == UiSfxEvent::Tick) {
        if (mTickCooldownSec > 0.0) {
            return;
        }
        mTickCooldownSec = 0.025;
        for (Voice& v : mVoices) {
            if (v.Active && v.Kind == UiSfxEvent::Tick && v.FadeOutStartSec < 0.0) {
                v.FadeOutStartSec = v.ElapsedSec;
            }
        }
    }

    Voice* slot = nullptr;
    for (Voice& v : mVoices) {
        if (!v.Active) {
            slot = &v;
            break;
        }
    }
    if (slot == nullptr) {
        slot = &mVoices[0];
        for (size_t i = 1U; i < mVoices.size(); ++i) {
            if (mVoices[i].Age < slot->Age) {
                slot = &mVoices[i];
            }
        }
    }
    ConfigureVoice(*slot, event, gainScale, mNextAge++);
}

void UiSfxMixer::Clear() noexcept {
    for (Voice& v : mVoices) {
        v = {};
    }
    mCursorCooldownSec = 0.0;
    mTickCooldownSec = 0.0;
}

bool UiSfxMixer::Active() const noexcept {
    for (const Voice& v : mVoices) {
        if (v.Active) {
            return true;
        }
    }
    return false;
}

void UiSfxMixer::EvaluateVoice(Voice& voice, double dt, float& outLeft, float& outRight) noexcept {
    const double t = voice.ElapsedSec;
    float left = 0.0F;
    float right = 0.0F;

    switch (voice.Kind) {
    case UiSfxEvent::Open: {
        // Warm ascending fifth chime (E5 -> B5) that bridges the pause fade-out.
        const double t0 = t;
        const double t1 = t - 0.048;
        voice.Phase0 += kTwoPi * 659.25 * dt;
        const float n0 = NoteEnvelope(t0, 0.003, 22.0, 0.120) * WarmChimeSample(voice.Phase0, t0, 0.28F, 45.0);
        float n1 = 0.0F;
        if (t1 >= 0.0) {
            voice.Phase1 += kTwoPi * 987.77 * dt;
            n1 = NoteEnvelope(t1, 0.003, 19.0, 0.112) * WarmChimeSample(voice.Phase1, t1, 0.22F, 50.0);
        }
        left = (n0 * 0.21F + n1 * 0.17F);
        right = (n0 * 0.18F + n1 * 0.21F);
        break;
    }
    case UiSfxEvent::Close: {
        // Gentle descending resolve (A5 -> E5) that bridges resume fade-in.
        const double t0 = t;
        const double t1 = t - 0.042;
        voice.Phase0 += kTwoPi * 880.00 * dt;
        const float n0 = NoteEnvelope(t0, 0.003, 26.0, 0.100) * WarmChimeSample(voice.Phase0, t0, 0.20F, 55.0);
        float n1 = 0.0F;
        if (t1 >= 0.0) {
            voice.Phase1 += kTwoPi * 659.25 * dt;
            n1 = NoteEnvelope(t1, 0.003, 21.0, 0.103) * WarmChimeSample(voice.Phase1, t1, 0.24F, 45.0);
        }
        left = (n0 * 0.18F + n1 * 0.20F);
        right = (n0 * 0.20F + n1 * 0.17F);
        break;
    }
    case UiSfxEvent::Cursor: {
        // Crisp, subtle wooden navigation pip with slight upward pitch contour.
        const double freq = 670.0 + 90.0 * std::min(1.0, t / 0.025);
        voice.Phase0 += kTwoPi * freq * dt;
        const float env = NoteEnvelope(t, 0.0018, 68.0, 0.042);
        const float s = env * WarmChimeSample(voice.Phase0, t, 0.18F, 90.0) * 0.17F;
        left = s;
        right = s;
        break;
    }
    case UiSfxEvent::Tab: {
        // Light page-turn fifth lift (C5 -> G5).
        const double t0 = t;
        const double t1 = t - 0.028;
        voice.Phase0 += kTwoPi * 523.25 * dt;
        const float n0 = NoteEnvelope(t0, 0.0022, 36.0, 0.072) * WarmChimeSample(voice.Phase0, t0, 0.22F, 65.0);
        float n1 = 0.0F;
        if (t1 >= 0.0) {
            voice.Phase1 += kTwoPi * 783.99 * dt;
            n1 = NoteEnvelope(t1, 0.0022, 28.0, 0.077) * WarmChimeSample(voice.Phase1, t1, 0.20F, 60.0);
        }
        left = (n0 * 0.18F + n1 * 0.16F);
        right = (n0 * 0.16F + n1 * 0.19F);
        break;
    }
    case UiSfxEvent::Confirm: {
        // Warm confirmation double-bell (D5 -> A5 + gentle D6 shimmer).
        const double t0 = t;
        const double t1 = t - 0.032;
        voice.Phase0 += kTwoPi * 587.33 * dt;
        const float n0 = NoteEnvelope(t0, 0.0025, 28.0, 0.095) * WarmChimeSample(voice.Phase0, t0, 0.24F, 50.0);
        float n1 = 0.0F;
        if (t1 >= 0.0) {
            voice.Phase1 += kTwoPi * 880.00 * dt;
            voice.Phase2 += kTwoPi * 1174.66 * dt;
            n1 = NoteEnvelope(t1, 0.0025, 24.0, 0.093) *
                 (0.75F * WarmChimeSample(voice.Phase1, t1, 0.16F, 60.0) +
                  0.25F * static_cast<float>(std::sin(voice.Phase2)));
        }
        left = (n0 * 0.19F + n1 * 0.18F);
        right = (n0 * 0.17F + n1 * 0.20F);
        break;
    }
    case UiSfxEvent::Cancel: {
        // Soft descending wooden cancel (C5 -> G4).
        const double t0 = t;
        const double t1 = t - 0.028;
        voice.Phase0 += kTwoPi * 523.25 * dt;
        const float n0 = NoteEnvelope(t0, 0.0022, 38.0, 0.068) * WarmChimeSample(voice.Phase0, t0, 0.16F, 70.0);
        float n1 = 0.0F;
        if (t1 >= 0.0) {
            voice.Phase1 += kTwoPi * 392.00 * dt;
            n1 = NoteEnvelope(t1, 0.0022, 30.0, 0.070) * WarmChimeSample(voice.Phase1, t1, 0.18F, 60.0);
        }
        left = (n0 * 0.17F + n1 * 0.19F);
        right = (n0 * 0.19F + n1 * 0.17F);
        break;
    }
    case UiSfxEvent::Equip: {
        // Bright 3-note arpeggio chime (E5 -> B5 -> E6) for equipping items.
        const double t0 = t;
        const double t1 = t - 0.028;
        const double t2 = t - 0.056;
        voice.Phase0 += kTwoPi * 659.25 * dt;
        const float n0 = NoteEnvelope(t0, 0.0020, 32.0, 0.095) * WarmChimeSample(voice.Phase0, t0, 0.25F, 55.0);
        float n1 = 0.0F;
        float n2 = 0.0F;
        if (t1 >= 0.0) {
            voice.Phase1 += kTwoPi * 987.77 * dt;
            n1 = NoteEnvelope(t1, 0.0020, 26.0, 0.105) * WarmChimeSample(voice.Phase1, t1, 0.20F, 55.0);
        }
        if (t2 >= 0.0) {
            voice.Phase2 += kTwoPi * 1318.51 * dt;
            n2 = NoteEnvelope(t2, 0.0020, 20.0, 0.109) * WarmChimeSample(voice.Phase2, t2, 0.15F, 60.0);
        }
        left = (n0 * 0.17F + n1 * 0.15F + n2 * 0.15F);
        right = (n0 * 0.15F + n1 * 0.17F + n2 * 0.17F);
        break;
    }
    case UiSfxEvent::Tick: {
        // Short, clean wooden pop for slider ticks and volume auditioning.
        const double freq = 587.33 + 45.0 * std::min(1.0, t / 0.018);
        voice.Phase0 += kTwoPi * freq * dt;
        const float env = NoteEnvelope(t, 0.0015, 78.0, 0.036);
        const float s = env * WarmChimeSample(voice.Phase0, t, 0.15F, 95.0) * 0.16F;
        left = s;
        right = s;
        break;
    }
    case UiSfxEvent::None:
    default:
        break;
    }

    float stealFade = 1.0F;
    if (voice.FadeOutStartSec >= 0.0) {
        const double fadeElapsed = t - voice.FadeOutStartSec;
        if (fadeElapsed >= kStealFadeSec) {
            voice.Active = false;
            outLeft = 0.0F;
            outRight = 0.0F;
            return;
        }
        stealFade = static_cast<float>(1.0 - fadeElapsed / kStealFadeSec);
    }

    outLeft = left * voice.Gain * stealFade;
    outRight = right * voice.Gain * stealFade;

    voice.ElapsedSec += dt;
    if (voice.ElapsedSec >= voice.DurationSec) {
        voice.Active = false;
    }
}

void UiSfxMixer::Mix(int16_t* interleavedStereo, size_t frameCount, uint32_t sampleRate,
                     int32_t masterVolumePercent, int32_t sfxVolumePercent) noexcept {
    if (frameCount == 0U || sampleRate == 0U) {
        return;
    }
    const double dt = 1.0 / static_cast<double>(sampleRate);
    const double totalDt = dt * static_cast<double>(frameCount);
    if (mCursorCooldownSec > 0.0) {
        mCursorCooldownSec = std::max(0.0, mCursorCooldownSec - totalDt);
    }
    if (mTickCooldownSec > 0.0) {
        mTickCooldownSec = std::max(0.0, mTickCooldownSec - totalDt);
    }
    if (!Active()) {
        return;
    }

    const int32_t masterPct = std::clamp<int32_t>(masterVolumePercent, 0, 100);
    const int32_t sfxPct = std::clamp<int32_t>(sfxVolumePercent, 0, 100);
    const float gain =
        static_cast<float>(masterPct * sfxPct) * (32767.0F / 10000.0F);
    const bool audible = (interleavedStereo != nullptr && gain > 0.0F);

    for (size_t frame = 0U; frame < frameCount; ++frame) {
        float mixL = 0.0F;
        float mixR = 0.0F;
        bool anyActive = false;
        for (Voice& v : mVoices) {
            if (!v.Active) {
                continue;
            }
            float vl = 0.0F;
            float vr = 0.0F;
            EvaluateVoice(v, dt, vl, vr);
            mixL += vl;
            mixR += vr;
            anyActive = anyActive || v.Active;
        }
        if (audible) {
            const int32_t outL =
                static_cast<int32_t>(interleavedStereo[frame * 2U]) +
                static_cast<int32_t>(std::lrintf(mixL * gain));
            const int32_t outR =
                static_cast<int32_t>(interleavedStereo[frame * 2U + 1U]) +
                static_cast<int32_t>(std::lrintf(mixR * gain));
            interleavedStereo[frame * 2U] = ClampToS16(outL);
            interleavedStereo[frame * 2U + 1U] = ClampToS16(outR);
        }
        if (!anyActive) {
            break;
        }
    }
}

void TriggerUiSfx(UiSfxEvent event, float gainScale) noexcept {
    if (event == UiSfxEvent::None || gainScale <= 0.0F) {
        return;
    }
    GlobalUiSfxState& state = GlobalState();
    {
        std::lock_guard<std::mutex> lock(state.QueueMutex);
        if (state.Count == kPendingCapacity) {
            state.Head = (state.Head + 1U) % kPendingCapacity;
            --state.Count;
        }
        const size_t tail = (state.Head + state.Count) % kPendingCapacity;
        state.Queue[tail] = {event, gainScale};
        ++state.Count;
        state.ActiveFlag.store(true, std::memory_order_release);
    }
    std::function<void()> wake;
    {
        std::lock_guard<std::mutex> lock(state.WakeMutex);
        wake = state.WakeCallback;
    }
    if (wake) {
        wake();
    }
}

void ClearUiSfx() noexcept {
    GlobalUiSfxState& state = GlobalState();
    {
        std::lock_guard<std::mutex> lock(state.QueueMutex);
        state.Head = 0U;
        state.Count = 0U;
    }
    {
        std::lock_guard<std::mutex> lock(state.MixMutex);
        state.Mixer.Clear();
    }
    state.ActiveFlag.store(false, std::memory_order_release);
}

bool HasActiveUiSfx() noexcept {
    return GlobalState().ActiveFlag.load(std::memory_order_acquire);
}

void MixUiSfx(int16_t* interleavedStereo, size_t frameCount, uint32_t sampleRate,
              int32_t masterVolumePercent, int32_t sfxVolumePercent) noexcept {
    GlobalUiSfxState& state = GlobalState();
    if (!state.ActiveFlag.load(std::memory_order_acquire)) {
        return;
    }

    std::array<PendingTrigger, kPendingCapacity> pending{};
    size_t pendingCount = 0U;
    {
        std::lock_guard<std::mutex> lock(state.QueueMutex);
        pendingCount = state.Count;
        for (size_t i = 0U; i < pendingCount; ++i) {
            pending[i] = state.Queue[(state.Head + i) % kPendingCapacity];
        }
        state.Head = 0U;
        state.Count = 0U;
    }

    bool stillActive = false;
    {
        std::lock_guard<std::mutex> lock(state.MixMutex);
        for (size_t i = 0U; i < pendingCount; ++i) {
            state.Mixer.Trigger(pending[i].Event, pending[i].GainScale);
        }
        state.Mixer.Mix(interleavedStereo, frameCount, sampleRate, masterVolumePercent,
                        sfxVolumePercent);
        stillActive = state.Mixer.Active();
    }

    if (!stillActive) {
        std::lock_guard<std::mutex> lock(state.QueueMutex);
        if (state.Count == 0U) {
            state.ActiveFlag.store(false, std::memory_order_release);
        }
    }
}

void SetUiSfxWakeCallback(const void* owner, std::function<void()> wakeCallback) {
    GlobalUiSfxState& state = GlobalState();
    std::lock_guard<std::mutex> lock(state.WakeMutex);
    state.WakeOwner = owner;
    state.WakeCallback = std::move(wakeCallback);
}

void ClearUiSfxWakeCallback(const void* owner) {
    GlobalUiSfxState& state = GlobalState();
    std::lock_guard<std::mutex> lock(state.WakeMutex);
    if (state.WakeOwner == owner) {
        state.WakeOwner = nullptr;
        state.WakeCallback = nullptr;
    }
}

} // namespace StarboardCtr
