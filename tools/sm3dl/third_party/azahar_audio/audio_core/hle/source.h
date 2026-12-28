// Copyright Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the license.txt file included.

#pragma once

#include <array>
#include <deque>
#include <functional>
#include <string>
#include <vector>
#include <nlohmann/json_fwd.hpp>
#include <boost/serialization/array.hpp>
#include <boost/serialization/deque.hpp>
#include <boost/serialization/priority_queue.hpp>
#include <boost/serialization/vector.hpp>
#include <queue>
#include "audio_core/audio_types.h"
#include "audio_core/codec.h"
#include "audio_core/hle/common.h"
#include "audio_core/hle/filter.h"
#include "audio_core/interpolate.h"
#include "common/common_types.h"

namespace AudioCore::HLE {

/**
 * This module performs:
 * - Buffer management
 * - Decoding of buffers
 * - Buffer resampling and interpolation
 * - Per-source filtering (SimpleFilter, BiquadFilter)
 * - Per-source gain
 * - Other per-source processing
 */
class Source final {
public:
    explicit Source(std::size_t source_id_) : source_id(source_id_) {
        Reset();
    }

    /// Resets internal state.
    void Reset();

    void Sleep();
    void Wakeup();

    using PhysicalMemoryResolver = std::function<const u8*(PAddr, std::size_t)>;

    /// Resolves the complete encoded buffer for immediate, synchronous decoding.
    void SetMemoryResolver(PhysicalMemoryResolver resolver);

    /**
     * This is called once every audio frame. This performs per-source processing every frame.
     * @param config The new configuration we've got for this Source from the application.
     * @param adpcm_coeffs ADPCM coefficients to use if config tells us to use them (may contain
     * invalid values otherwise).
     * @return The current status of this Source. This is given back to the emulated application via
     * SharedMemory.
     */
    SourceStatus::Status Tick(SourceConfiguration::Configuration& config,
                              const s16_le (&adpcm_coeffs)[16]);

    /// Fast path when config.dirty_raw == 0: skips ParseConfig and only generates audio if enabled.
    [[nodiscard]] SourceStatus::Status TickNoConfigUpdate();

    /// Returns whether this voice is currently enabled.
    [[nodiscard]] bool IsEnabled() const noexcept {
        return state.enabled;
    }

    /// Generates a SourceStatus::Status based on our internal state (clearing buffer_update).
    [[nodiscard]] SourceStatus::Status GetCurrentStatus() noexcept {
        SourceStatus::Status ret{};
        // Applications depend on the correct emulation of
        // current_buffer_id_dirty and current_buffer_id to synchronise
        // audio with video.
        ret.is_enabled = static_cast<u8>(state.enabled ? 1U : 0U);
        ret.current_buffer_id_dirty = static_cast<u8>(state.buffer_update ? 1U : 0U);
        state.buffer_update = false;
        ret.sync_count = state.sync_count;
        ret.buffer_position = state.current_sample_number;
        ret.current_buffer_id = state.current_buffer_id;
        ret.last_buffer_id = state.last_buffer_id;
        return ret;
    }

    /**
     * Mix this source's output into dest, using the gains for the `intermediate_mix_id`-th
     * intermediate mixer.
     * @param dest The QuadFrame32 to mix into.
     * @param intermediate_mix_id The id of the intermediate mix whose gains we are using.
     */
    void MixInto(QuadFrame32& dest, std::size_t intermediate_mix_id, float scale = 1.0f) const;
    /// Sm3dl test-only reference: original 4-channel MixInto loop.
    void MixIntoReference(QuadFrame32& dest, std::size_t intermediate_mix_id) const;

    nlohmann::json CaptureState(bool binaryCurrentBuffer = false) const;
    bool RestoreState(const nlohmann::json& snapshot,
                      std::string* error = nullptr);

    // Read-only accessors for non-intrusive host observers (e.g. HD Rumble).
    SourceConfiguration::Configuration::Format CurrentFormat() const noexcept {
        return state.format;
    }
    float FrontLeftGain() const noexcept { return state.gain[0][0]; }
    float FrontRightGain() const noexcept { return state.gain[0][1]; }
    float RateMultiplier() const noexcept { return state.rate_multiplier; }
    const std::array<s16, 16>& AdpcmCoeffs() const noexcept {
        return state.adpcm_coeffs;
    }
    // True when this voice is actively playing from a multi-chunk non-looping
    // queued stream (e.g. BCSTM BGM via nw::snd::StrmPlayer), used to re-seed
    // Music/SFX classification after savestate restores without altering the
    // snapshot schema. Looping queued buffers belong to CWAV SFX with loop_start > 0.
    bool HasQueuedStreamingBuffers() const noexcept {
        return state.enabled && !state.input_queue.empty() &&
               state.input_queue.top().from_queue &&
               !state.input_queue.top().is_looping &&
               (state.input_queue.size() >= 2U || state.current_buffer_id >= 2U);
    }

private:
    const std::size_t source_id;
    PhysicalMemoryResolver memory_resolver;
    StereoFrame16 current_frame;
    StereoFrame16 backup_frame{}; // TODO(PabloMK7): Check if we actually need this

    using Format = SourceConfiguration::Configuration::Format;
    using InterpolationMode = SourceConfiguration::Configuration::InterpolationMode;
    using MonoOrStereo = SourceConfiguration::Configuration::MonoOrStereo;

    /// Internal representation of a buffer for our buffer queue
    struct Buffer {
        PAddr physical_address;
        u32 length;
        u8 adpcm_ps;
        std::array<u16, 2> adpcm_yn;
        bool adpcm_dirty;
        bool is_looping;
        u16 buffer_id;

        MonoOrStereo mono_or_stereo;
        Format format;

        bool from_queue;
        u32 play_position; // = 0;
        bool has_played;   // = false;

    private:
        template <class Archive>
        void serialize(Archive& ar, const unsigned int) {
            ar & physical_address;
            ar & length;
            ar & adpcm_ps;
            ar & adpcm_yn;
            ar & adpcm_dirty;
            ar & is_looping;
            ar & buffer_id;
            ar & mono_or_stereo;
            ar & format;
            ar & from_queue;
            ar & play_position;
            ar & has_played;
        }
        friend class boost::serialization::access;
    };

    struct BufferOrder {
        bool operator()(const Buffer& a, const Buffer& b) const {
            // Lower buffer_id comes first.
            return a.buffer_id > b.buffer_id;
        }
    };

    struct SourceState {

        // State variables

        bool enabled = false;
        u16 sync_count = 0;

        // Mixing

        std::array<std::array<float, 4>, 3> gain = {};

        // Buffer queue

        std::priority_queue<Buffer, std::vector<Buffer>, BufferOrder> input_queue = {};
        MonoOrStereo mono_or_stereo = MonoOrStereo::Mono;
        Format format = Format::ADPCM;

        // Current buffer

        u32 current_sample_number = 0;
        PAddr current_buffer_physical_address = 0;
        AudioInterp::StereoBuffer16 current_buffer = {};

        // buffer_id state

        bool buffer_update = false;
        u16 last_buffer_id = 0;
        u16 current_buffer_id = 0;

        // Decoding state

        std::array<s16, 16> adpcm_coeffs = {};
        Codec::ADPCMState adpcm_state = {};

        // Resampling state

        float rate_multiplier = 1.0;
        InterpolationMode interpolation_mode = InterpolationMode::Polyphase;
        AudioInterp::State interp_state = {};

        // Filter state

        SourceFilters filters = {};

    private:
        template <class Archive>
        void serialize(Archive& ar, const unsigned int) {
            ar & enabled;
            ar & sync_count;
            ar & gain;
            ar & input_queue;
            ar & mono_or_stereo;
            ar & format;
            ar & current_sample_number;
            ar & current_buffer_physical_address;
            // Preserve the donor archive's deque representation, but not its
            // per-sample allocation policy during playback.
            std::deque<std::array<s16, 2>> serialized;
            if constexpr (Archive::is_saving::value) {
                serialized.assign(current_buffer.begin(), current_buffer.end());
            }
            ar & serialized;
            if constexpr (Archive::is_loading::value) {
                current_buffer = AudioCore::StereoBuffer16(serialized.begin(), serialized.end());
            }
            ar & buffer_update;
            ar & current_buffer_id;
            ar & adpcm_coeffs;
            ar & rate_multiplier;
            ar & interpolation_mode;
        }
        friend class boost::serialization::access;
    };

    SourceState state;
    SourceState backup_state;

    // Internal functions

    /// INTERNAL: Update our internal state based on the current config.
    void ParseConfig(SourceConfiguration::Configuration& config, const s16_le (&adpcm_coeffs)[16]);
    /// INTERNAL: Generate the current audio output for this frame based on our internal state.
    void GenerateFrame();
    /// INTERNAL: Dequeues a buffer and does preprocessing on it (decoding, resampling). Puts it
    /// into current_buffer.
    bool DequeueBuffer();

    template <class Archive>
    void serialize(Archive& ar, const unsigned int) {
        ar & state;
        ar & backup_state;
        ar & current_frame;
        ar & backup_frame;
    }
    friend class boost::serialization::access;
};

} // namespace AudioCore::HLE
