// Copyright Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the license.txt file included.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <nlohmann/json.hpp>
#include <utility>
#include <vector>
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#elif defined(__SSE2__)
#include <emmintrin.h>
#endif
#include "audio_core/codec.h"
#include "audio_core/hle/common.h"
#include "audio_core/hle/source.h"
#include "audio_core/interpolate.h"
#include "common/assert.h"
#include "common/logging/log.h"

namespace AudioCore::HLE {

namespace {

constexpr std::size_t kMaximumSerializedSourceBuffers = 1U << 16U;
constexpr std::size_t kMaximumSerializedSourceSamples = 1U << 24U;

std::size_t EncodedSourceBytes(SourceConfiguration::Configuration::Format format,
                              SourceConfiguration::Configuration::MonoOrStereo channels,
                              u32 samples) {
    using Format = SourceConfiguration::Configuration::Format;
    const std::size_t count = samples;
    const std::size_t channel_count =
        channels == SourceConfiguration::Configuration::MonoOrStereo::Stereo ? 2U : 1U;
    switch (format) {
    case Format::PCM8: return count * channel_count;
    case Format::PCM16: return count * channel_count * sizeof(s16);
    case Format::ADPCM:
        // Codec consumes one header and two nibbles per encoded byte, including
        // the final odd sample. No pointer beyond this range is handed out.
        return count / 14U * 8U + (count % 14U ? 1U + (count % 14U + 1U) / 2U : 0U);
    default: return 0U;
    }
}

void SetStateError(std::string* error, const std::string& message) {
    if (error != nullptr) {
        *error = message;
    }
}

} // namespace

SourceStatus::Status Source::Tick(SourceConfiguration::Configuration& config,
                                  const s16_le (&adpcm_coeffs)[16]) {
    ParseConfig(config, adpcm_coeffs);

    if (state.enabled) {
        GenerateFrame();
    }

    return GetCurrentStatus();
}

void Source::MixInto(QuadFrame32& dest, std::size_t intermediate_mix_id, float scale) const {
    if (!state.enabled || scale <= 0.0f)
        return;

    const std::array<float, 4>& gains = state.gain.at(intermediate_mix_id);
    const float g0 = scale == 1.0f ? gains[0] : gains[0] * scale;
    const float g1 = scale == 1.0f ? gains[1] : gains[1] * scale;
    const float g2 = scale == 1.0f ? gains[2] : gains[2] * scale;
    const float g3 = scale == 1.0f ? gains[3] : gains[3] * scale;
    // Sm3dl (B31): a zero gain adds static_cast<s32>(±0.0f * sample) == 0 to every sample (the
    // sample is a finite s16), so zero front or back channel pairs can be skipped; non-zero paths
    // use exact IEEE-754 float multiply + truncate-to-s32 vector instructions (NEON / SSE2).
    const bool front_zero = (g0 == 0.0f && g1 == 0.0f);
    const bool back_zero = (g2 == 0.0f && g3 == 0.0f);
    if (front_zero && back_zero)
        return;

    auto* __restrict d = dest.data();
    const auto* __restrict src = current_frame.data();
    static_assert(samples_per_frame % 2 == 0);

    if (back_zero) {
#if defined(__aarch64__) && defined(__ARM_NEON)
        const float g_arr[4] = {g0, g1, g0, g1};
        const float32x4_t gv = vld1q_f32(g_arr);
        for (std::size_t i = 0; i < samples_per_frame; i += 2) {
            const int16x4_t s16 = vld1_s16(src[i].data());
            const int32x4_t prod = vcvtq_s32_f32(vmulq_f32(gv, vcvtq_f32_s32(vmovl_s16(s16))));
            vst1_s32(d[i].data(), vadd_s32(vld1_s32(d[i].data()), vget_low_s32(prod)));
            vst1_s32(d[i + 1].data(), vadd_s32(vld1_s32(d[i + 1].data()), vget_high_s32(prod)));
        }
#elif defined(__SSE2__)
        const __m128 gv = _mm_set_ps(g1, g0, g1, g0);
        for (std::size_t i = 0; i < samples_per_frame; i += 2) {
            const __m128i s16 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + i));
            const __m128i s32 = _mm_srai_epi32(_mm_unpacklo_epi16(s16, s16), 16);
            const __m128i prod = _mm_cvttps_epi32(_mm_mul_ps(gv, _mm_cvtepi32_ps(s32)));
            const __m128i d0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(d[i].data()));
            const __m128i d1 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(d[i + 1].data()));
            _mm_storel_epi64(reinterpret_cast<__m128i*>(d[i].data()), _mm_add_epi32(d0, prod));
            _mm_storel_epi64(reinterpret_cast<__m128i*>(d[i + 1].data()),
                             _mm_add_epi32(d1, _mm_srli_si128(prod, 8)));
        }
#else
        for (std::size_t i = 0; i < samples_per_frame; ++i) {
            d[i][0] += static_cast<s32>(g0 * src[i][0]);
            d[i][1] += static_cast<s32>(g1 * src[i][1]);
        }
#endif
        return;
    }

    if (front_zero) {
#if defined(__aarch64__) && defined(__ARM_NEON)
        const float g_arr[4] = {g2, g3, g2, g3};
        const float32x4_t gv = vld1q_f32(g_arr);
        for (std::size_t i = 0; i < samples_per_frame; i += 2) {
            const int16x4_t s16 = vld1_s16(src[i].data());
            const int32x4_t prod = vcvtq_s32_f32(vmulq_f32(gv, vcvtq_f32_s32(vmovl_s16(s16))));
            vst1_s32(d[i].data() + 2, vadd_s32(vld1_s32(d[i].data() + 2), vget_low_s32(prod)));
            vst1_s32(d[i + 1].data() + 2,
                     vadd_s32(vld1_s32(d[i + 1].data() + 2), vget_high_s32(prod)));
        }
#elif defined(__SSE2__)
        const __m128 gv = _mm_set_ps(g3, g2, g3, g2);
        for (std::size_t i = 0; i < samples_per_frame; i += 2) {
            const __m128i s16 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + i));
            const __m128i s32 = _mm_srai_epi32(_mm_unpacklo_epi16(s16, s16), 16);
            const __m128i prod = _mm_cvttps_epi32(_mm_mul_ps(gv, _mm_cvtepi32_ps(s32)));
            const __m128i d0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(d[i].data() + 2));
            const __m128i d1 =
                _mm_loadl_epi64(reinterpret_cast<const __m128i*>(d[i + 1].data() + 2));
            _mm_storel_epi64(reinterpret_cast<__m128i*>(d[i].data() + 2), _mm_add_epi32(d0, prod));
            _mm_storel_epi64(reinterpret_cast<__m128i*>(d[i + 1].data() + 2),
                             _mm_add_epi32(d1, _mm_srli_si128(prod, 8)));
        }
#else
        for (std::size_t i = 0; i < samples_per_frame; ++i) {
            d[i][2] += static_cast<s32>(g2 * src[i][0]);
            d[i][3] += static_cast<s32>(g3 * src[i][1]);
        }
#endif
        return;
    }

#if defined(__aarch64__) && defined(__ARM_NEON)
    const float scaled_gains[4] = {g0, g1, g2, g3};
    const float32x4_t gv = vld1q_f32(scaled_gains);
    for (std::size_t i = 0; i < samples_per_frame; i += 2) {
        const int16x4_t s16 = vld1_s16(src[i].data());
        const float32x4_t f = vcvtq_f32_s32(vmovl_s16(s16));
        const float32x2_t f_lo = vget_low_f32(f);
        const float32x2_t f_hi = vget_high_f32(f);
        const int32x4_t p0 = vcvtq_s32_f32(vmulq_f32(gv, vcombine_f32(f_lo, f_lo)));
        const int32x4_t p1 = vcvtq_s32_f32(vmulq_f32(gv, vcombine_f32(f_hi, f_hi)));
        vst1q_s32(d[i].data(), vaddq_s32(vld1q_s32(d[i].data()), p0));
        vst1q_s32(d[i + 1].data(), vaddq_s32(vld1q_s32(d[i + 1].data()), p1));
    }
#elif defined(__SSE2__)
    const float scaled_gains[4] = {g0, g1, g2, g3};
    const __m128 gv = _mm_loadu_ps(scaled_gains);
    for (std::size_t i = 0; i < samples_per_frame; i += 2) {
        const __m128i s16 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + i));
        const __m128i s32 = _mm_srai_epi32(_mm_unpacklo_epi16(s16, s16), 16);
        const __m128 f = _mm_cvtepi32_ps(s32);
        const __m128 f0 = _mm_shuffle_ps(f, f, _MM_SHUFFLE(1, 0, 1, 0));
        const __m128 f1 = _mm_shuffle_ps(f, f, _MM_SHUFFLE(3, 2, 3, 2));
        const __m128i p0 = _mm_cvttps_epi32(_mm_mul_ps(gv, f0));
        const __m128i p1 = _mm_cvttps_epi32(_mm_mul_ps(gv, f1));
        const __m128i d0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(d[i].data()));
        const __m128i d1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(d[i + 1].data()));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d[i].data()), _mm_add_epi32(d0, p0));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d[i + 1].data()), _mm_add_epi32(d1, p1));
    }
#else
    for (std::size_t i = 0; i < samples_per_frame; ++i) {
        const float l = static_cast<float>(src[i][0]);
        const float r = static_cast<float>(src[i][1]);
        d[i][0] += static_cast<s32>(g0 * l);
        d[i][1] += static_cast<s32>(g1 * r);
        d[i][2] += static_cast<s32>(g2 * l);
        d[i][3] += static_cast<s32>(g3 * r);
    }
#endif
}

void Source::MixIntoReference(QuadFrame32& dest, std::size_t intermediate_mix_id) const {
    if (!state.enabled)
        return;

    const std::array<float, 4>& gains = state.gain.at(intermediate_mix_id);
    for (std::size_t samplei = 0; samplei < samples_per_frame; samplei++) {
        dest[samplei][0] += static_cast<s32>(gains[0] * current_frame[samplei][0]);
        dest[samplei][1] += static_cast<s32>(gains[1] * current_frame[samplei][1]);
        dest[samplei][2] += static_cast<s32>(gains[2] * current_frame[samplei][0]);
        dest[samplei][3] += static_cast<s32>(gains[3] * current_frame[samplei][1]);
    }
}

nlohmann::json Source::CaptureState(bool binaryCurrentBuffer) const {
    const auto captureBuffer = [](const Buffer& buffer) {
        return nlohmann::json{
            {"physical_address", buffer.physical_address},
            {"length", buffer.length},
            {"adpcm_ps", buffer.adpcm_ps},
            {"adpcm_yn", buffer.adpcm_yn},
            {"adpcm_dirty", buffer.adpcm_dirty},
            {"is_looping", buffer.is_looping},
            {"buffer_id", buffer.buffer_id},
            {"mono_or_stereo", static_cast<uint32_t>(buffer.mono_or_stereo)},
            {"format", static_cast<uint32_t>(buffer.format)},
            {"from_queue", buffer.from_queue},
            {"play_position", buffer.play_position},
            {"has_played", buffer.has_played},
        };
    };
    const auto isAllZeroFrame = [](const StereoFrame16& frame) noexcept -> bool {
        for (const auto& sample : frame) {
            if (sample[0] != 0 || sample[1] != 0) {
                return false;
            }
        }
        return true;
    };
    const auto captureFrame =
        [binaryCurrentBuffer, &isAllZeroFrame](const StereoFrame16& frame) -> nlohmann::json {
        if (!binaryCurrentBuffer) {
            return frame;
        }
        nlohmann::json::binary_t packed;
        if (!isAllZeroFrame(frame)) {
            packed.resize(frame.size() * 4U);
            for (std::size_t i = 0; i < frame.size(); ++i) {
                const uint16_t left = static_cast<uint16_t>(frame[i][0]);
                const uint16_t right = static_cast<uint16_t>(frame[i][1]);
                const std::size_t off = i * 4U;
                packed[off + 0U] = static_cast<uint8_t>(left & 0xFFU);
                packed[off + 1U] = static_cast<uint8_t>((left >> 8U) & 0xFFU);
                packed[off + 2U] = static_cast<uint8_t>(right & 0xFFU);
                packed[off + 3U] = static_cast<uint8_t>((right >> 8U) & 0xFFU);
            }
        }
        return nlohmann::json::binary(std::move(packed));
    };
    const auto isDefaultSourceState = [](const SourceState& s) -> bool {
        if (s.enabled || s.sync_count != 0 || !s.input_queue.empty() ||
            s.mono_or_stereo != MonoOrStereo::Mono || s.format != Format::ADPCM ||
            s.current_sample_number != 0 || s.current_buffer_physical_address != 0 ||
            !s.current_buffer.empty() || s.buffer_update || s.last_buffer_id != 0 ||
            s.current_buffer_id != 0 || s.adpcm_state.yn1 != 0 || s.adpcm_state.yn2 != 0 ||
            s.rate_multiplier != 1.0f || s.interpolation_mode != InterpolationMode::Polyphase ||
            s.interp_state.xn1 != std::array<s16, 2>{} ||
            s.interp_state.xn2 != std::array<s16, 2>{} || s.interp_state.fposition != 0) {
            return false;
        }
        for (const auto& row : s.gain) {
            for (const float g : row) {
                if (g != 0.0f) {
                    return false;
                }
            }
        }
        for (const s16 coeff : s.adpcm_coeffs) {
            if (coeff != 0) {
                return false;
            }
        }
        for (const auto& h : s.interp_state.history) {
            if (h[0] != 0 || h[1] != 0) {
                return false;
            }
        }
        const SourceFilters defaultFilters{};
        return s.filters.CaptureState() == defaultFilters.CaptureState();
    };
    const auto captureSourceState = [&](const SourceState& sourceState) {
        nlohmann::json queue = nlohmann::json::array();
        auto remaining = sourceState.input_queue;
        while (!remaining.empty()) {
            queue.push_back(captureBuffer(remaining.top()));
            remaining.pop();
        }
        nlohmann::json encodedCurrentBuffer;
        bool encodedMono = false;
        std::size_t zeroSampleCount = 0U;
        if (!binaryCurrentBuffer) {
            encodedCurrentBuffer = sourceState.current_buffer.CopyRemaining();
        } else {
            const auto rem = sourceState.current_buffer.Remaining();
            bool allZero = !rem.empty();
            bool allMono = !rem.empty();
            if (sourceState.current_buffer.IsMono()) {
                for (const auto& sample : rem) {
                    if (sample[0] != 0) {
                        allZero = false;
                        break;
                    }
                }
            } else {
                for (const auto& sample : rem) {
                    if (sample[0] != sample[1]) {
                        allMono = false;
                        allZero = false;
                        break;
                    }
                    if (sample[0] != 0) {
                        allZero = false;
                    }
                }
            }
            nlohmann::json::binary_t packed;
            if (allZero) {
                zeroSampleCount = rem.size();
            } else if (allMono) {
                encodedMono = true;
                packed.resize(rem.size() * 2U);
                for (std::size_t i = 0; i < rem.size(); ++i) {
                    const uint16_t mono = static_cast<uint16_t>(rem[i][0]);
                    const std::size_t off = i * 2U;
                    packed[off + 0U] = static_cast<uint8_t>(mono & 0xFFU);
                    packed[off + 1U] = static_cast<uint8_t>((mono >> 8U) & 0xFFU);
                }
            } else {
                packed.resize(rem.size() * 4U);
                for (std::size_t i = 0; i < rem.size(); ++i) {
                    const uint16_t left = static_cast<uint16_t>(rem[i][0]);
                    const uint16_t right = static_cast<uint16_t>(rem[i][1]);
                    const std::size_t off = i * 4U;
                    packed[off + 0U] = static_cast<uint8_t>(left & 0xFFU);
                    packed[off + 1U] = static_cast<uint8_t>((left >> 8U) & 0xFFU);
                    packed[off + 2U] = static_cast<uint8_t>(right & 0xFFU);
                    packed[off + 3U] = static_cast<uint8_t>((right >> 8U) & 0xFFU);
                }
            }
            encodedCurrentBuffer = nlohmann::json::binary(std::move(packed));
        }
        nlohmann::json captured{
            {"enabled", sourceState.enabled},
            {"sync_count", sourceState.sync_count},
            {"gain", sourceState.gain},
            {"input_queue", std::move(queue)},
            {"mono_or_stereo",
             static_cast<uint32_t>(sourceState.mono_or_stereo)},
            {"format", static_cast<uint32_t>(sourceState.format)},
            {"current_sample_number", sourceState.current_sample_number},
            {"current_buffer_physical_address",
             sourceState.current_buffer_physical_address},
            {"current_buffer", std::move(encodedCurrentBuffer)},
            {"buffer_update", sourceState.buffer_update},
            {"last_buffer_id", sourceState.last_buffer_id},
            {"current_buffer_id", sourceState.current_buffer_id},
            {"adpcm_coeffs", sourceState.adpcm_coeffs},
            {"adpcm_state",
             {{"yn1", sourceState.adpcm_state.yn1},
              {"yn2", sourceState.adpcm_state.yn2}}},
            {"rate_multiplier", sourceState.rate_multiplier},
            {"interpolation_mode",
             static_cast<uint32_t>(sourceState.interpolation_mode)},
            {"interpolation_state",
             {{"xn1", sourceState.interp_state.xn1},
              {"xn2", sourceState.interp_state.xn2},
              {"fractional_position", sourceState.interp_state.fposition}}},
            {"filters", sourceState.filters.CaptureState()},
        };
        if (encodedMono) {
            captured["current_buffer_mono"] = true;
        }
        if (zeroSampleCount > 0U) {
            captured["current_buffer_zero_samples"] = zeroSampleCount;
        }
        // Sm3dl: extra history of the optional cubic/sinc interpolators. Always zero in the
        // original mode, where it is omitted so the snapshot schema stays unchanged.
        const auto& history = sourceState.interp_state.history;
        if (std::any_of(history.begin(), history.end(),
                        [](const auto& sample) { return sample[0] != 0 || sample[1] != 0; })) {
            captured["interpolation_state"]["history"] = history;
        }
        return captured;
    };

    return {
        {"schema", "azahar_hle_source_v1"},
        {"source_id", source_id},
        {"current_frame", captureFrame(current_frame)},
        {"backup_frame", captureFrame(backup_frame)},
        {"state", captureSourceState(state)},
        {"backup_state",
         (binaryCurrentBuffer && isDefaultSourceState(backup_state))
             ? nlohmann::json(nullptr)
             : captureSourceState(backup_state)},
    };
}

bool Source::RestoreState(const nlohmann::json& snapshot,
                          std::string* error) {
    try {
        if (!snapshot.is_object() ||
            snapshot.value("schema", std::string{}) !=
                "azahar_hle_source_v1" ||
            snapshot.at("source_id").get<std::size_t>() != source_id) {
            SetStateError(error, "invalid HLE source state identity");
            return false;
        }

        const auto decodeMonoOrStereo = [&](const nlohmann::json& value,
                                            MonoOrStereo& output) {
            const auto raw = value.get<uint32_t>();
            if (raw != static_cast<uint32_t>(MonoOrStereo::Mono) &&
                raw != static_cast<uint32_t>(MonoOrStereo::Stereo)) {
                SetStateError(error,
                              "invalid mono/stereo value in HLE source state");
                return false;
            }
            output = static_cast<MonoOrStereo>(raw);
            return true;
        };
        const auto decodeFormat = [&](const nlohmann::json& value,
                                      Format& output) {
            const auto raw = value.get<uint32_t>();
            if (raw > static_cast<uint32_t>(Format::ADPCM)) {
                SetStateError(error, "invalid format in HLE source state");
                return false;
            }
            output = static_cast<Format>(raw);
            return true;
        };
        const auto decodeInterpolation = [&](const nlohmann::json& value,
                                             InterpolationMode& output) {
            const auto raw = value.get<uint32_t>();
            if (raw > static_cast<uint32_t>(InterpolationMode::None)) {
                SetStateError(error,
                              "invalid interpolation mode in HLE source state");
                return false;
            }
            output = static_cast<InterpolationMode>(raw);
            return true;
        };
        const auto decodeBuffer = [&](const nlohmann::json& encoded,
                                      Buffer& buffer) {
            buffer.physical_address = encoded.at("physical_address").get<PAddr>();
            buffer.length = encoded.at("length").get<u32>();
            buffer.adpcm_ps = encoded.at("adpcm_ps").get<u8>();
            buffer.adpcm_yn =
                encoded.at("adpcm_yn").get<std::array<u16, 2>>();
            buffer.adpcm_dirty = encoded.at("adpcm_dirty").get<bool>();
            buffer.is_looping = encoded.at("is_looping").get<bool>();
            buffer.buffer_id = encoded.at("buffer_id").get<u16>();
            if (!decodeMonoOrStereo(encoded.at("mono_or_stereo"),
                                    buffer.mono_or_stereo) ||
                !decodeFormat(encoded.at("format"), buffer.format)) {
                return false;
            }
            buffer.from_queue = encoded.at("from_queue").get<bool>();
            buffer.play_position = encoded.at("play_position").get<u32>();
            buffer.has_played = encoded.at("has_played").get<bool>();
            return true;
        };
        const auto decodeSourceState = [&](const nlohmann::json& encoded,
                                           SourceState& output) {
            SourceState restored{};
            restored.enabled = encoded.at("enabled").get<bool>();
            restored.sync_count = encoded.at("sync_count").get<u16>();
            restored.gain = encoded.at("gain")
                                .get<std::array<std::array<float, 4>, 3>>();
            const auto& queue = encoded.at("input_queue");
            const auto& currentBuffer = encoded.at("current_buffer");
            const bool isMonoBinary = encoded.value("current_buffer_mono", false);
            const std::size_t zeroSampleCount =
                encoded.value("current_buffer_zero_samples", std::size_t{0U});
            if (!queue.is_array() ||
                queue.size() > kMaximumSerializedSourceBuffers ||
                zeroSampleCount > kMaximumSerializedSourceSamples) {
                SetStateError(error, "HLE source state exceeds size limits");
                return false;
            }
            if (currentBuffer.is_binary()) {
                const auto& packed = currentBuffer.get_binary();
                const std::size_t sampleStride = isMonoBinary ? 2U : 4U;
                if ((zeroSampleCount > 0U && !packed.empty()) ||
                    (packed.size() % sampleStride) != 0U ||
                    (packed.size() / sampleStride) > kMaximumSerializedSourceSamples) {
                    SetStateError(error, "HLE source binary buffer exceeds size limits");
                    return false;
                }
            } else if (!currentBuffer.is_array() ||
                       currentBuffer.size() > kMaximumSerializedSourceSamples) {
                SetStateError(error, "HLE source state exceeds size limits");
                return false;
            }
            for (const auto& encodedBuffer : queue) {
                Buffer buffer{};
                if (!decodeBuffer(encodedBuffer, buffer)) {
                    return false;
                }
                restored.input_queue.push(buffer);
            }
            if (!decodeMonoOrStereo(encoded.at("mono_or_stereo"),
                                    restored.mono_or_stereo) ||
                !decodeFormat(encoded.at("format"), restored.format)) {
                return false;
            }
            restored.current_sample_number =
                encoded.at("current_sample_number").get<u32>();
            restored.current_buffer_physical_address =
                encoded.at("current_buffer_physical_address").get<PAddr>();
            if (currentBuffer.is_binary()) {
                if (zeroSampleCount > 0U) {
                    auto* dst = restored.current_buffer.Overwrite(zeroSampleCount);
                    std::fill_n(dst, zeroSampleCount, std::array<s16, 2>{0, 0});
                    restored.current_buffer.SetMono(true);
                } else if (isMonoBinary) {
                    const auto& packed = currentBuffer.get_binary();
                    const std::size_t sampleCount = packed.size() / 2U;
                    auto* dst = restored.current_buffer.Overwrite(sampleCount);
                    for (std::size_t i = 0; i < sampleCount; ++i) {
                        const std::size_t off = i * 2U;
                        const s16 mono = static_cast<s16>(
                            static_cast<uint16_t>(packed[off + 0U]) |
                            (static_cast<uint16_t>(packed[off + 1U]) << 8U));
                        dst[i] = {mono, mono};
                    }
                    restored.current_buffer.SetMono(true);
                } else {
                    const auto& packed = currentBuffer.get_binary();
                    const std::size_t sampleCount = packed.size() / 4U;
                    auto* dst = restored.current_buffer.Overwrite(sampleCount);
                    for (std::size_t i = 0; i < sampleCount; ++i) {
                        const std::size_t off = i * 4U;
                        const uint16_t left =
                            static_cast<uint16_t>(packed[off + 0U]) |
                            (static_cast<uint16_t>(packed[off + 1U]) << 8U);
                        const uint16_t right =
                            static_cast<uint16_t>(packed[off + 2U]) |
                            (static_cast<uint16_t>(packed[off + 3U]) << 8U);
                        dst[i] = {static_cast<s16>(left), static_cast<s16>(right)};
                    }
                }
            } else {
                restored.current_buffer =
                    currentBuffer.get<AudioCore::StereoBuffer16>();
            }
            restored.buffer_update = encoded.at("buffer_update").get<bool>();
            restored.last_buffer_id = encoded.at("last_buffer_id").get<u16>();
            restored.current_buffer_id =
                encoded.at("current_buffer_id").get<u16>();
            restored.adpcm_coeffs =
                encoded.at("adpcm_coeffs").get<std::array<s16, 16>>();
            restored.adpcm_state.yn1 =
                encoded.at("adpcm_state").at("yn1").get<s16>();
            restored.adpcm_state.yn2 =
                encoded.at("adpcm_state").at("yn2").get<s16>();
            restored.rate_multiplier =
                encoded.at("rate_multiplier").get<float>();
            if (!(restored.rate_multiplier > 0.0F) ||
                !std::isfinite(restored.rate_multiplier) ||
                !decodeInterpolation(encoded.at("interpolation_mode"),
                                     restored.interpolation_mode)) {
                SetStateError(error,
                              "invalid sample rate in HLE source state");
                return false;
            }
            const auto& interpolation = encoded.at("interpolation_state");
            restored.interp_state.xn1 =
                interpolation.at("xn1").get<std::array<s16, 2>>();
            restored.interp_state.xn2 =
                interpolation.at("xn2").get<std::array<s16, 2>>();
            restored.interp_state.fposition =
                interpolation.at("fractional_position").get<u64>();
            if (const auto history = interpolation.find("history");
                history != interpolation.end()) {
                restored.interp_state.history =
                    history->get<decltype(restored.interp_state.history)>();
            }
            if (!restored.filters.RestoreState(encoded.at("filters"), error)) {
                return false;
            }
            output = std::move(restored);
            return true;
        };

        const auto decodeFrame = [&](const nlohmann::json& encodedFrame,
                                     StereoFrame16& outputFrame) -> bool {
            if (encodedFrame.is_binary()) {
                const auto& packed = encodedFrame.get_binary();
                if (packed.empty()) {
                    outputFrame.fill({0, 0});
                    return true;
                }
                if (packed.size() != outputFrame.size() * 4U) {
                    SetStateError(error, "invalid binary HLE source frame size");
                    return false;
                }
                for (std::size_t i = 0; i < outputFrame.size(); ++i) {
                    const std::size_t off = i * 4U;
                    const uint16_t left =
                        static_cast<uint16_t>(packed[off + 0U]) |
                        (static_cast<uint16_t>(packed[off + 1U]) << 8U);
                    const uint16_t right =
                        static_cast<uint16_t>(packed[off + 2U]) |
                        (static_cast<uint16_t>(packed[off + 3U]) << 8U);
                    outputFrame[i] = {static_cast<s16>(left), static_cast<s16>(right)};
                }
                return true;
            }
            outputFrame = encodedFrame.get<StereoFrame16>();
            return true;
        };

        SourceState restoredState{};
        SourceState restoredBackupState{};
        const auto& encodedBackupState = snapshot.at("backup_state");
        if (!decodeSourceState(snapshot.at("state"), restoredState)) {
            return false;
        }
        if (!encodedBackupState.is_null() &&
            !decodeSourceState(encodedBackupState, restoredBackupState)) {
            return false;
        }
        StereoFrame16 restoredCurrentFrame{};
        StereoFrame16 restoredBackupFrame{};
        if (!decodeFrame(snapshot.at("current_frame"), restoredCurrentFrame) ||
            !decodeFrame(snapshot.at("backup_frame"), restoredBackupFrame)) {
            return false;
        }

        state = std::move(restoredState);
        backup_state = std::move(restoredBackupState);
        current_frame = restoredCurrentFrame;
        backup_frame = restoredBackupFrame;
        return true;
    } catch (const std::exception& exception) {
        SetStateError(error,
                      std::string("invalid HLE source state: ") +
                          exception.what());
        return false;
    }
}

void Source::Reset() {
    current_frame.fill({});
    state = {};
}

void Source::Sleep() {
    backup_frame = current_frame;
    backup_state = state;
}

void Source::Wakeup() {
    current_frame = backup_frame;
    state = backup_state;
    backup_frame.fill({});
    backup_state = {};
}

void Source::SetMemoryResolver(PhysicalMemoryResolver resolver) {
    memory_resolver = std::move(resolver);
}

void Source::ParseConfig(SourceConfiguration::Configuration& config,
                         const s16_le (&adpcm_coeffs)[16]) {
    if (!config.dirty_raw) {
        return;
    }

    if (config.reset_flag) {
        config.reset_flag.Assign(0);
        Reset();
        LOG_TRACE(Audio_DSP, "source_id={} reset", source_id);
    }

    if (config.partial_reset_flag) {
        config.partial_reset_flag.Assign(0);
        state.input_queue = std::priority_queue<Buffer, std::vector<Buffer>, BufferOrder>{};
        LOG_TRACE(Audio_DSP, "source_id={} partial_reset", source_id);
    }

    if (config.enable_dirty) {
        config.enable_dirty.Assign(0);
        state.enabled = config.enable != 0;
        LOG_TRACE(Audio_DSP, "source_id={} enable={}", source_id, state.enabled);
    }

    if (config.sync_count_dirty) {
        config.sync_count_dirty.Assign(0);
        state.sync_count = config.sync_count;
        LOG_TRACE(Audio_DSP, "source_id={} sync={}", source_id, state.sync_count);
    }

    if (config.rate_multiplier_dirty) {
        config.rate_multiplier_dirty.Assign(0);
        state.rate_multiplier = config.rate_multiplier;
        LOG_TRACE(Audio_DSP, "source_id={} rate={}", source_id, state.rate_multiplier);

        if (state.rate_multiplier <= 0) {
            LOG_ERROR(Audio_DSP, "Was given an invalid rate multiplier: source_id={} rate={}",
                      source_id, state.rate_multiplier);
            state.rate_multiplier = 1.0f;
            // Note: Actual firmware starts producing garbage if this occurs.
        }
    }

    if (config.adpcm_coefficients_dirty) {
        config.adpcm_coefficients_dirty.Assign(0);
        std::transform(adpcm_coeffs, adpcm_coeffs + state.adpcm_coeffs.size(),
                       state.adpcm_coeffs.begin(),
                       [](const auto& coeff) { return static_cast<s16>(coeff); });
        LOG_TRACE(Audio_DSP, "source_id={} adpcm update", source_id);
    }

    if (config.gain_0_dirty) {
        config.gain_0_dirty.Assign(0);
        std::transform(config.gain[0], config.gain[0] + state.gain[0].size(), state.gain[0].begin(),
                       [](const auto& coeff) { return static_cast<float>(coeff); });
        LOG_TRACE(Audio_DSP, "source_id={} gain 0 update", source_id);
    }

    if (config.gain_1_dirty) {
        config.gain_1_dirty.Assign(0);
        std::transform(config.gain[1], config.gain[1] + state.gain[1].size(), state.gain[1].begin(),
                       [](const auto& coeff) { return static_cast<float>(coeff); });
        LOG_TRACE(Audio_DSP, "source_id={} gain 1 update", source_id);
    }

    if (config.gain_2_dirty) {
        config.gain_2_dirty.Assign(0);
        std::transform(config.gain[2], config.gain[2] + state.gain[2].size(), state.gain[2].begin(),
                       [](const auto& coeff) { return static_cast<float>(coeff); });
        LOG_TRACE(Audio_DSP, "source_id={} gain 2 update", source_id);
    }

    if (config.filters_enabled_dirty) {
        config.filters_enabled_dirty.Assign(0);
        state.filters.Enable(static_cast<bool>(config.simple_filter_enabled),
                             static_cast<bool>(config.biquad_filter_enabled));
        LOG_TRACE(Audio_DSP, "source_id={} enable_simple={} enable_biquad={}", source_id,
                  config.simple_filter_enabled.Value(), config.biquad_filter_enabled.Value());
    }

    if (config.simple_filter_dirty) {
        config.simple_filter_dirty.Assign(0);
        state.filters.Configure(config.simple_filter);
        LOG_TRACE(Audio_DSP, "source_id={} simple filter update", source_id);
    }

    if (config.biquad_filter_dirty) {
        config.biquad_filter_dirty.Assign(0);
        state.filters.Configure(config.biquad_filter);
        LOG_TRACE(Audio_DSP, "source_id={} biquad filter update", source_id);
    }

    if (config.interpolation_dirty) {
        config.interpolation_dirty.Assign(0);
        state.interpolation_mode = config.interpolation_mode;
        LOG_TRACE(Audio_DSP, "source_id={} interpolation_mode={}", source_id,
                  static_cast<std::size_t>(state.interpolation_mode));
    }

    if (config.format_dirty || config.embedded_buffer_dirty) {
        config.format_dirty.Assign(0);
        state.format = config.format;
        LOG_TRACE(Audio_DSP, "source_id={} format={}", source_id,
                  static_cast<std::size_t>(state.format));
    }

    if (config.mono_or_stereo_dirty || config.embedded_buffer_dirty) {
        config.mono_or_stereo_dirty.Assign(0);
        state.mono_or_stereo = config.mono_or_stereo;
        LOG_TRACE(Audio_DSP, "source_id={} mono_or_stereo={}", source_id,
                  static_cast<std::size_t>(state.mono_or_stereo));
    }

    // play_position applies only to the embedded buffer, and defaults to 0 w/o a dirty bit
    // This will be the starting sample for the first time the buffer is played.
    u32_dsp play_position = {};
    if (config.play_position_dirty) {
        config.play_position_dirty.Assign(0);
        play_position = config.play_position;
    }

    // TODO(xperia64): Is this in the correct spot in terms of the bit handling order?
    if (config.partial_embedded_buffer_dirty) {
        config.partial_embedded_buffer_dirty.Assign(0);

        // As this bit is set by the game, three config options are also updated:
        // buffer_id (after a check comparing the buffer_id to something, probably to make sure it's
        // the same buffer?), flags2_raw.is_looping, and length.

        // A quick and dirty way of extending the current buffer is to just read the whole thing
        // again with the new length. Note that this uses the latched physical address instead of
        // whatever is in config, because that may be invalid.
        const u8* const memory =
            memory_resolver
                ? memory_resolver(state.current_buffer_physical_address & 0xFFFFFFFC,
                                  EncodedSourceBytes(state.format, state.mono_or_stereo, config.length))
                : nullptr;

        // TODO(xperia64): This could potentially be optimized by only decoding the new data and
        // appending that to the buffer.
        if (memory) {
            const unsigned num_channels = state.mono_or_stereo == MonoOrStereo::Stereo ? 2 : 1;
            bool valid = false;
            switch (state.format) {
            case Format::PCM8:
                // TODO(xperia64): This may just work fine like PCM16, but I haven't tested and
                // couldn't find any test case games
                UNIMPLEMENTED_MSG("{} not handled for partial buffer updates", "PCM8");
                // state.current_buffer = Codec::DecodePCM8(num_channels, memory, config.length);
                break;
            case Format::PCM16:
                Codec::DecodePCM16Into(state.current_buffer.Overwrite(config.length), num_channels,
                                       memory, config.length);
                state.current_buffer.SetMono(num_channels == 1);
                valid = true;
                break;
            case Format::ADPCM:
                // TODO(xperia64): Are partial embedded buffer updates even valid for ADPCM? What
                // about the adpcm state?
                UNIMPLEMENTED_MSG("{} not handled for partial buffer updates", "ADPCM");
                /* state.current_buffer =
                    Codec::DecodeADPCM(memory, config.length, state.adpcm_coeffs,
                   state.adpcm_state); */
                break;
            default:
                UNIMPLEMENTED();
                break;
            }

            // Again, because our interpolation consumes samples instead of using an index, let's
            // just re-consume the samples up to the current sample number. There may be some
            // imprecision here with the current sample number, as Detective Pikachu sounds a little
            // rough at times.
            if (valid) {

                // TODO(xperia64): Tomodachi life apparently can decrease config.length when the
                // user skips dialog. I don't know the correct behavior, but to avoid crashing, just
                // reset the current sample number to 0 and don't try to truncate the buffer
                if (state.current_buffer.size() < state.current_sample_number) {
                    state.current_sample_number = 0;
                } else {
                    state.current_buffer.Consume(state.current_sample_number);
                }
            }
        }
        LOG_TRACE(Audio_DSP, "partially updating embedded buffer addr={:#010x} len={} id={}",
                  state.current_buffer_physical_address, static_cast<u32>(config.length),
                  config.buffer_id);
    }

    if (config.embedded_buffer_dirty) {
        config.embedded_buffer_dirty.Assign(0);
        // HACK
        // Luigi's Mansion Dark Moon configures the embedded buffer with an extremely large value
        // for length, causing the Dequeue method to allocate a buffer of that size, eating up all
        // of the users RAM. It appears that the game is calculating the length of the sample by
        // using some value from the DSP and subtracting another value, which causes it to
        // underflow. We need to investigate further into what value the game is reading from and
        // fix that, but as a stop gap, we can just prevent these underflowed values from playing in
        // the mean time
        if (static_cast<s32>(config.length) < 0) {
            LOG_ERROR(
                Audio_DSP,
                "Skipping embedded buffer sample! Application passed in improper value for length. "
                "addr {:X} length {:X}",
                static_cast<u32>(config.physical_address), static_cast<u32>(config.length));
        } else {
            state.input_queue.emplace(Buffer{
                config.physical_address,
                config.length,
                static_cast<u8>(config.adpcm_ps),
                {config.adpcm_yn[0], config.adpcm_yn[1]},
                static_cast<bool>(config.adpcm_dirty),
                static_cast<bool>(config.is_looping),
                config.buffer_id,
                state.mono_or_stereo,
                state.format,
                false,
                play_position,
                false,
            });
        }
        LOG_TRACE(Audio_DSP, "enqueuing embedded addr={:#010x} len={} id={} start={}",
                  static_cast<u32>(config.physical_address), static_cast<u32>(config.length),
                  config.buffer_id, static_cast<u32>(config.play_position));
    }

    if (config.loop_related_dirty && config.loop_related != 0) {
        config.loop_related_dirty.Assign(0);
        LOG_WARNING(Audio_DSP, "Unhandled complex loop with loop_related={:#010x}",
                    static_cast<u32>(config.loop_related));
    }

    if (config.buffer_queue_dirty) {
        config.buffer_queue_dirty.Assign(0);
        for (std::size_t i = 0; i < 4; i++) {
            if (config.buffers_dirty & (1 << i)) {
                const auto& b = config.buffers[i];
                if (static_cast<s32>(b.length) < 0) {
                    LOG_ERROR(Audio_DSP,
                              "Skipping buffer queue sample! Game passed in improper value for "
                              "length. addr {:X} length {:X}",
                              static_cast<u32>(b.physical_address), static_cast<u32>(b.length));
                } else {
                    state.input_queue.emplace(Buffer{
                        b.physical_address,
                        b.length,
                        static_cast<u8>(b.adpcm_ps),
                        {b.adpcm_yn[0], b.adpcm_yn[1]},
                        b.adpcm_dirty != 0,
                        b.is_looping != 0,
                        b.buffer_id,
                        state.mono_or_stereo,
                        state.format,
                        true,  // from_queue
                        0,     // play_position
                        false, // has_played
                    });
                }
                LOG_TRACE(Audio_DSP, "enqueuing queued {} addr={:#010x} len={} id={}", i,
                          static_cast<u32>(b.physical_address), static_cast<u32>(b.length),
                          b.buffer_id);
            }
        }
        config.buffers_dirty = 0;
    }

    if (config.dirty_raw) {
        LOG_DEBUG(Audio_DSP, "source_id={} remaining_dirty={:x}", source_id, config.dirty_raw);
    }

    config.dirty_raw = 0;
}

void Source::GenerateFrame() {
    if (state.current_buffer.empty()) {
        current_frame.fill({});
        // TODO(SachinV): Should dequeue happen at the end of the frame generation?
        if (DequeueBuffer()) {
            return;
        }
        state.enabled = false;
        state.buffer_update = true;
        state.last_buffer_id = state.current_buffer_id;
        state.current_buffer_id = 0;
        return;
    }

    std::size_t frame_position = 0;
    const AudioInterp::Quality quality = AudioInterp::ActiveQuality();
    while (frame_position < current_frame.size()) {
        if (state.current_buffer.empty() && !DequeueBuffer()) {
            break;
        }

        if (quality != AudioInterp::Quality::Original) {
            // Sm3dl option: same stepping, higher-quality sample values. None stays a
            // zero-order hold (the title asked for it) but keeps the history current.
            AudioInterp::HighQuality(quality, state.interpolation_mode == InterpolationMode::None,
                                     state.interp_state, state.current_buffer,
                                     state.rate_multiplier, current_frame, frame_position);
            continue;
        }

        switch (state.interpolation_mode) {
        case InterpolationMode::None:
            AudioInterp::None(state.interp_state, state.current_buffer, state.rate_multiplier,
                              current_frame, frame_position);
            break;
        case InterpolationMode::Linear:
            AudioInterp::Linear(state.interp_state, state.current_buffer, state.rate_multiplier,
                                current_frame, frame_position);
            break;
        case InterpolationMode::Polyphase:
            // TODO(merry): Implement polyphase interpolation
            AudioInterp::Linear(state.interp_state, state.current_buffer, state.rate_multiplier,
                                current_frame, frame_position);
            break;
        default:
            UNIMPLEMENTED();
            break;
        }
    }
    // Sm3dl: only the samples not generated above keep the zero the original filled the whole
    // frame with beforehand.
    std::fill(current_frame.begin() + frame_position, current_frame.end(),
              StereoFrame16::value_type{});

    // TODO(jroweboy): Keep track of frame_position independently so that it doesn't lose precision
    // over time
    state.current_sample_number += static_cast<u32>(frame_position * state.rate_multiplier);

    state.filters.ProcessFrame(current_frame);
}

bool Source::DequeueBuffer() {
    ASSERT_MSG(state.current_buffer.empty(),
               "Shouldn't dequeue; we still have data in current_buffer");

    if (state.input_queue.empty())
        return false;

    Buffer buf = state.input_queue.top();
    state.input_queue.pop();

    if (buf.adpcm_dirty) {
        state.adpcm_state.yn1 = buf.adpcm_yn[0];
        state.adpcm_state.yn2 = buf.adpcm_yn[1];
    }

    // This physical address masking occurs due to how the DSP DMA hardware is configured by the
    // firmware.
    const u8* const memory =
        memory_resolver
            ? memory_resolver(buf.physical_address & 0xFFFFFFFC,
                              EncodedSourceBytes(buf.format, buf.mono_or_stereo, buf.length))
            : nullptr;
    if (memory) {
        const unsigned num_channels = buf.mono_or_stereo == MonoOrStereo::Stereo ? 2 : 1;
        // Decoded into the queue's reused storage (Sm3dl): the same samples as the original
        // per-buffer vectors, without an allocation and a zero fill per dequeue.
        switch (buf.format) {
        case Format::PCM8:
            Codec::DecodePCM8Into(state.current_buffer.Overwrite(buf.length), num_channels, memory,
                                  buf.length);
            state.current_buffer.SetMono(num_channels == 1);
            break;
        case Format::PCM16:
            Codec::DecodePCM16Into(state.current_buffer.Overwrite(buf.length), num_channels,
                                   memory, buf.length);
            state.current_buffer.SetMono(num_channels == 1);
            break;
        case Format::ADPCM: {
            DEBUG_ASSERT(num_channels == 1);
            // A looping buffer coming round again with the same inputs and unchanged encoded
            // bytes: the samples still in the queue's storage are this decode's result.
            const std::size_t bytes = EncodedSourceBytes(buf.format, buf.mono_or_stereo, buf.length);
            const AudioInterp::StereoBuffer16::AdpcmOrigin origin{
                buf.physical_address, buf.length, state.adpcm_coeffs, state.adpcm_state.yn1,
                state.adpcm_state.yn2};
            if (!state.current_buffer.ReplayAdpcm(origin, memory, bytes, state.adpcm_state.yn1,
                                                  state.adpcm_state.yn2)) {
                Codec::DecodeADPCMInto(
                    state.current_buffer.Overwrite(Codec::ADPCMOutputSamples(buf.length)), memory,
                    buf.length, state.adpcm_coeffs, state.adpcm_state);
                state.current_buffer.SetMono(true);
                state.current_buffer.RememberAdpcm(origin, memory, bytes, state.adpcm_state.yn1,
                                                   state.adpcm_state.yn2);
            }
            break;
        }
        default:
            UNIMPLEMENTED();
            break;
        }
    } else {
        LOG_WARNING(Audio_DSP,
                    "source_id={} buffer_id={} length={}: Invalid physical address {:#010x}",
                    source_id, buf.buffer_id, buf.length, buf.physical_address);
        state.current_buffer.clear();
        return true;
    }

    // the first playthrough starts at play_position, loops start at the beginning of the buffer
    state.current_sample_number = (!buf.has_played) ? buf.play_position : 0;
    state.current_buffer_physical_address = buf.physical_address;
    state.current_buffer_id = buf.buffer_id;
    state.last_buffer_id = 0;
    state.buffer_update = buf.from_queue && !buf.has_played;

    if (buf.is_looping) {
        buf.has_played = true;
        state.input_queue.push(buf);
    }

    // Because our interpolation consumes samples instead of using an index,
    // let's just consume the samples up to the current sample number.
    state.current_buffer.Consume(state.current_sample_number);

    LOG_TRACE(Audio_DSP,
              "source_id={} buffer_id={} from_queue={} current_buffer.size()={}, "
              "buf.has_played={}, buf.play_position={}",
              source_id, buf.buffer_id, buf.from_queue, state.current_buffer.size(), buf.has_played,
              buf.play_position);
    return true;
}

SourceStatus::Status Source::GetCurrentStatus() {
    SourceStatus::Status ret;

    // Applications depend on the correct emulation of
    // current_buffer_id_dirty and current_buffer_id to synchronise
    // audio with video.
    ret.is_enabled = state.enabled;
    ret.current_buffer_id_dirty = state.buffer_update ? 1 : 0;
    state.buffer_update = false;
    ret.sync_count = state.sync_count;
    ret.buffer_position = state.current_sample_number;
    ret.current_buffer_id = state.current_buffer_id;
    ret.last_buffer_id = state.last_buffer_id;

    return ret;
}

} // namespace AudioCore::HLE
