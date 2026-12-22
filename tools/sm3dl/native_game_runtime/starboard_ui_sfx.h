#pragma once

// Title-agnostic host UI sound effects synthesizer and mixer.
//
// Synthesizes soft, click-free Nintendo-style menu feedback chimes (open, close,
// cursor, tab, confirm, cancel, equip, slider tick) directly into the host
// stereo PCM16 stream so interactive pause menus and Starboard Settings provide
// tactile audio feedback even while the guest DSP is paused.

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>

namespace StarboardCtr {

enum class UiSfxEvent : uint8_t {
    None = 0,
    Open = 1,
    Close = 2,
    Cursor = 3,
    Tab = 4,
    Confirm = 5,
    Cancel = 6,
    Equip = 7,
    Tick = 8,
};

// Pure, allocation-free polyphonic UI SFX synthesizer (safe for deterministic
// host unit tests as well as the real-time audio worker thread).
class UiSfxMixer {
  public:
    static constexpr size_t kMaxVoices = 8U;

    void Trigger(UiSfxEvent event, float gainScale = 1.0F) noexcept;
    void Clear() noexcept;
    [[nodiscard]] bool Active() const noexcept;

    // Mixes active UI SFX voices additively (with saturating int16 clamp) into
    // `interleavedStereo` (`frameCount` stereo frames at `sampleRate` Hz).
    // Scaled by `(masterVolumePercent * sfxVolumePercent) / 10000`.
    void Mix(int16_t* interleavedStereo, size_t frameCount, uint32_t sampleRate,
             int32_t masterVolumePercent, int32_t sfxVolumePercent) noexcept;

  private:
    struct Voice {
        bool Active = false;
        UiSfxEvent Kind = UiSfxEvent::None;
        float Gain = 0.0F;
        double ElapsedSec = 0.0;
        double DurationSec = 0.0;
        double FadeOutStartSec = -1.0;
        double Phase0 = 0.0;
        double Phase1 = 0.0;
        double Phase2 = 0.0;
        uint64_t Age = 0U;
    };

    static void ConfigureVoice(Voice& voice, UiSfxEvent event, float gainScale,
                               uint64_t age) noexcept;
    static void EvaluateVoice(Voice& voice, double dt, float& outLeft, float& outRight) noexcept;

    std::array<Voice, kMaxVoices> mVoices{};
    uint64_t mNextAge = 1U;
    double mCursorCooldownSec = 0.0;
    double mTickCooldownSec = 0.0;
};

// Thread-safe global UI SFX queue consumed by the host audio stream.
void TriggerUiSfx(UiSfxEvent event, float gainScale = 1.0F) noexcept;
void ClearUiSfx() noexcept;
[[nodiscard]] bool HasActiveUiSfx() noexcept;
void MixUiSfx(int16_t* interleavedStereo, size_t frameCount, uint32_t sampleRate,
              int32_t masterVolumePercent, int32_t sfxVolumePercent) noexcept;

// Optional wake hook registered by the active HostAudioStream worker so UI SFX
// triggers wake the audio thread immediately (<1 ms latency).
void SetUiSfxWakeCallback(const void* owner, std::function<void()> wakeCallback);
void ClearUiSfxWakeCallback(const void* owner);

} // namespace StarboardCtr
