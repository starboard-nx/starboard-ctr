#include "sm3dl_native_a32_dsp_hle.h"

#include "audio_core/hle/mixers.h"
#include "audio_core/hle/source.h"
#include "starboard_hd_rumble.h"
#include "starboard_title_hooks.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <nlohmann/json.hpp>
#include <span>
#include <utility>

namespace Sm3dlNativeGame {
namespace {

constexpr uint32_t kDspRegion0Address = 0x1FF50000U;
constexpr uint32_t kDspRegion1Address = 0x1FF70000U;

void SetError(std::string* error, const char* message) {
    if (error != nullptr) {
        *error = message;
    }
}

size_t CurrentRegionIndex(uint16_t frame0, uint16_t frame1) noexcept {
    if (frame0 == 0xFFFFU && frame1 != 0xFFFEU) {
        return 1U;
    }
    if (frame1 == 0xFFFFU && frame0 != 0xFFFEU) {
        return 0U;
    }
    return frame0 > frame1 ? 0U : 1U;
}

struct WriteOutputBlock {
    AudioCore::HLE::FinalMixSamples FinalSamples;
    AudioCore::HLE::SourceStatus SourceStatuses;
};
static_assert(offsetof(WriteOutputBlock, SourceStatuses) ==
              sizeof(AudioCore::HLE::FinalMixSamples));
static_assert(sizeof(WriteOutputBlock) ==
              sizeof(AudioCore::HLE::FinalMixSamples) +
                  sizeof(AudioCore::HLE::SourceStatus));
static_assert(offsetof(AudioCore::HLE::SharedMemory, source_statuses) ==
              offsetof(AudioCore::HLE::SharedMemory, final_samples) +
                  sizeof(AudioCore::HLE::FinalMixSamples));

} // namespace

struct NativeA32DspHle::Impl {
    explicit Impl(std::vector<NativeA32DspPhysicalRegion> regions)
        : PhysicalRegions(std::move(regions)) {
        Sources.reserve(AudioCore::HLE::num_sources);
        for (size_t index = 0; index < AudioCore::HLE::num_sources; ++index) {
            Sources.emplace_back(index);
            Sources.back().SetMemoryResolver([this](uint32_t address, size_t size) {
                return CurrentMemory != nullptr &&
                               CurrentMemory->ResolvePhysical != nullptr
                           ? CurrentMemory->ResolvePhysical(
                                 CurrentMemory->Context, address, size)
                           : nullptr;
            });
        }
    }

    std::vector<NativeA32DspPhysicalRegion> PhysicalRegions;
    std::vector<AudioCore::HLE::Source> Sources;
    AudioCore::HLE::Mixers Mixers;
    const FastMemoryAccess* CurrentMemory = nullptr;
    // Active slices of DSP shared memory reused across frames instead of
    // copying both full 32 KiB regions (128 KiB total) every DSP frame.
    AudioCore::HLE::DspConfiguration DspConfig{};
    AudioCore::HLE::SourceConfiguration SourceConfigs{};
    AudioCore::HLE::AdpcmCoefficients AdpcmCoeffs{};
    AudioCore::HLE::IntermediateMixSamples ReadMix{};
    AudioCore::HLE::IntermediateMixSamples WriteMix{};
    WriteOutputBlock OutputBlock{};
    std::array<AudioCore::QuadFrame32, 2> AuxScratch{};
    // Transient (non-serialized) per-source pending voice starts for engines
    // that enqueue a buffer 1-2 ticks before asserting source enable or ramping
    // voice volume above the audible threshold.
    struct PendingHapticStart {
        uint32_t PhysicalAddress = 0U;
        uint32_t SampleLength = 0U;
        bool IsLooping = false;
        uint8_t RemainingTicks = 0U;
    };
    struct DeferredHapticQueue {
        static constexpr size_t kCapacity = 4U;
        std::array<PendingHapticStart, kCapacity> Entries{};
        size_t Count = 0U;

        void Clear() noexcept { Count = 0U; }

        void Push(uint32_t physicalAddress, uint32_t sampleLength,
                  bool isLooping, uint8_t ttlTicks) noexcept {
            if (Count >= kCapacity) {
                for (size_t i = 1U; i < kCapacity; ++i) {
                    Entries[i - 1U] = Entries[i];
                }
                Count = kCapacity - 1U;
            }
            Entries[Count++] = {physicalAddress, sampleLength, isLooping, ttlTicks};
        }
    };
    std::array<DeferredHapticQueue, AudioCore::HLE::num_sources> DeferredHaptics{};
    // Transient (non-serialized) mirror of all 3 intermediate mix gain matrices
    // (front/rear L/R across main + aux buses) for read-only haptic observation.
    std::array<std::array<std::array<float, 4>, 3>, AudioCore::HLE::num_sources>
        VoiceGains{};
    // Transient (non-serialized) per-voice streaming music classification for
    // separate Music / SFX volume control (multi-chunk buffer_queue streams vs
    // one-shot or single-buffer SFX).
    std::array<uint32_t, AudioCore::HLE::num_sources> QueuedBufferSubmits{};
    std::array<bool, AudioCore::HLE::num_sources> SawLoopingBuffer{};
    std::array<bool, AudioCore::HLE::num_sources> IsStreamVoice{};
    std::array<bool, AudioCore::HLE::num_sources> IsMusicWaveVoice{};
    std::array<bool, AudioCore::HLE::num_sources> WasVoiceEnabled{};
};

NativeA32DspHle::NativeA32DspHle(
    std::vector<NativeA32DspPhysicalRegion> physicalRegions)
    : mImpl(std::make_unique<Impl>(std::move(physicalRegions))) {}

NativeA32DspHle::~NativeA32DspHle() = default;

std::span<const NativeA32DspPhysicalRegion>
NativeA32DspHle::PhysicalRegions() const {
    return mImpl->PhysicalRegions;
}

bool NativeA32DspHle::ProcessFrame(
    const NativeDspMemoryAccess& memory,
    std::vector<int16_t>& interleavedStereo, std::string* error) {
    if (!memory.Read || !memory.Write || !memory.ResolvePhysical) {
        SetError(error, "native DSP memory contract is incomplete");
        return false;
    }
    FastMemoryAccess fast{};
    fast.Context = const_cast<NativeDspMemoryAccess*>(&memory);
    fast.Read = [](void* rawCtx, uint32_t address, std::span<uint8_t> output) {
        return static_cast<const NativeDspMemoryAccess*>(rawCtx)->Read(address,
                                                                       output);
    };
    fast.Write = [](void* rawCtx, uint32_t address,
                    std::span<const uint8_t> input) {
        return static_cast<const NativeDspMemoryAccess*>(rawCtx)->Write(address,
                                                                        input);
    };
    fast.ResolvePhysical = [](void* rawCtx, uint32_t physicalAddress,
                              size_t size) {
        return static_cast<const NativeDspMemoryAccess*>(rawCtx)
            ->ResolvePhysical(physicalAddress, size);
    };
    return ProcessFrameInternal(fast, interleavedStereo, error);
}

bool NativeA32DspHle::ProcessFrameInternal(
    const FastMemoryAccess& memory,
    std::vector<int16_t>& interleavedStereo, std::string* error) {
    if (memory.Read == nullptr || memory.Write == nullptr ||
        memory.ResolvePhysical == nullptr) {
        SetError(error, "native DSP memory contract is incomplete");
        return false;
    }

    using AudioCore::HLE::DspConfiguration;
    using AudioCore::HLE::DspStatus;
    using AudioCore::HLE::IntermediateMixSamples;
    using AudioCore::HLE::SharedMemory;
    using AudioCore::HLE::SourceConfiguration;
    using SourceConfig = SourceConfiguration::Configuration;

    static_assert(kSharedMemoryRegionBytes == sizeof(SharedMemory));
    static_assert(offsetof(DspConfiguration, dirty_raw) == 0U);
    static_assert(offsetof(SourceConfig, dirty_raw) == 0U);
    static_assert(offsetof(DspStatus, unknown) == 0U);
    static_assert(offsetof(DspStatus, dropped_frames) == 2U);

    const auto readSlice = [&memory](uint32_t baseAddress, size_t offset,
                                     auto& dst) -> bool {
        return memory.Read(
            memory.Context, baseAddress + static_cast<uint32_t>(offset),
            std::span<uint8_t>(reinterpret_cast<uint8_t*>(&dst), sizeof(dst)));
    };
    const auto writeSlice = [&memory](uint32_t baseAddress, size_t offset,
                                      const auto& src) -> bool {
        return memory.Write(
            memory.Context, baseAddress + static_cast<uint32_t>(offset),
            std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(&src),
                                     sizeof(src)));
    };

    const bool hasDirectRegions =
        memory.Region0ReadPtr != nullptr && memory.Region1ReadPtr != nullptr;

    u16_le frame0{};
    u16_le frame1{};
    if (hasDirectRegions) {
        std::memcpy(&frame0,
                    memory.Region0ReadPtr + offsetof(SharedMemory, frame_counter),
                    sizeof(frame0));
        std::memcpy(&frame1,
                    memory.Region1ReadPtr + offsetof(SharedMemory, frame_counter),
                    sizeof(frame1));
    } else if (!readSlice(kDspRegion0Address,
                          offsetof(SharedMemory, frame_counter), frame0) ||
               !readSlice(kDspRegion1Address,
                          offsetof(SharedMemory, frame_counter), frame1)) {
        SetError(error, "native DSP shared memory is not mapped");
        return false;
    }

    const size_t readIndex = CurrentRegionIndex(frame0, frame1);
    const uint32_t readAddress =
        readIndex == 0U ? kDspRegion0Address : kDspRegion1Address;
    const uint32_t writeAddress =
        readIndex == 0U ? kDspRegion1Address : kDspRegion0Address;
    const uint8_t* const readRegionPtr =
        hasDirectRegions
            ? (readIndex == 0U ? memory.Region0ReadPtr : memory.Region1ReadPtr)
            : nullptr;

    DspConfiguration& dspConfig = mImpl->DspConfig;
    SourceConfiguration& sourceConfigs = mImpl->SourceConfigs;
    uint32_t dirtySourcesMask = 0U;
    uint32_t queueDirtyMask = 0U;
    uint32_t adpcmDirtyMask = 0U;
    bool dspConfigDirty = false;

    if (readRegionPtr != nullptr) {
        u32_le dspDirtyRaw = 0U;
        std::memcpy(&dspDirtyRaw,
                    readRegionPtr + offsetof(SharedMemory, dsp_configuration),
                    sizeof(dspDirtyRaw));
        dspConfigDirty = dspDirtyRaw != 0U;
        if (dspConfigDirty) {
            std::memcpy(&dspConfig,
                        readRegionPtr + offsetof(SharedMemory, dsp_configuration),
                        sizeof(DspConfiguration));
        } else {
            dspConfig.dirty_raw = 0U;
        }

        const uint8_t* const configsBase =
            readRegionPtr + offsetof(SharedMemory, source_configurations);
        for (size_t i = 0; i < AudioCore::HLE::num_sources; ++i) {
            u32_le dirtyRaw = 0U;
            std::memcpy(&dirtyRaw, configsBase + i * sizeof(SourceConfig),
                        sizeof(dirtyRaw));
            if (dirtyRaw != 0U) {
                SourceConfig& cfg = sourceConfigs.config[i];
                std::memcpy(&cfg, configsBase + i * sizeof(SourceConfig),
                            sizeof(SourceConfig));
                const uint32_t bit = uint32_t{1} << i;
                dirtySourcesMask |= bit;
                if (cfg.buffer_queue_dirty) {
                    queueDirtyMask |= bit;
                }
                if (cfg.adpcm_coefficients_dirty) {
                    adpcmDirtyMask |= bit;
                }
            }
        }
    } else {
        if (!readSlice(readAddress, offsetof(SharedMemory, dsp_configuration),
                       dspConfig) ||
            !readSlice(readAddress,
                       offsetof(SharedMemory, source_configurations),
                       sourceConfigs)) {
            SetError(error, "native DSP shared memory is not mapped");
            return false;
        }
        dspConfigDirty = dspConfig.dirty_raw != 0U;
        for (size_t i = 0; i < AudioCore::HLE::num_sources; ++i) {
            const SourceConfig& cfg = sourceConfigs.config[i];
            if (cfg.dirty_raw != 0U) {
                const uint32_t bit = uint32_t{1} << i;
                dirtySourcesMask |= bit;
                if (cfg.buffer_queue_dirty) {
                    queueDirtyMask |= bit;
                }
                if (cfg.adpcm_coefficients_dirty) {
                    adpcmDirtyMask |= bit;
                }
            }
        }
    }

    if (adpcmDirtyMask != 0U) {
        if (readRegionPtr != nullptr) {
            const uint8_t* const adpcmBase =
                readRegionPtr + offsetof(SharedMemory, adpcm_coefficients);
            for (uint32_t mask = adpcmDirtyMask; mask != 0U;
                 mask &= mask - 1U) {
                const size_t i = static_cast<size_t>(std::countr_zero(mask));
                std::memcpy(&mImpl->AdpcmCoeffs.coeff[i],
                            adpcmBase + i * sizeof(mImpl->AdpcmCoeffs.coeff[0]),
                            sizeof(mImpl->AdpcmCoeffs.coeff[0]));
            }
        } else if (std::popcount(adpcmDirtyMask) > 4) {
            if (!readSlice(readAddress,
                           offsetof(SharedMemory, adpcm_coefficients),
                           mImpl->AdpcmCoeffs)) {
                SetError(error, "native DSP shared memory is not mapped");
                return false;
            }
        } else {
            for (uint32_t mask = adpcmDirtyMask; mask != 0U;
                 mask &= mask - 1U) {
                const size_t i = static_cast<size_t>(std::countr_zero(mask));
                if (!readSlice(
                        readAddress,
                        offsetof(SharedMemory, adpcm_coefficients) +
                            i * sizeof(mImpl->AdpcmCoeffs.coeff[0]),
                        mImpl->AdpcmCoeffs.coeff[i])) {
                    SetError(error, "native DSP shared memory is not mapped");
                    return false;
                }
            }
        }
    }

    const bool aux0 =
        (dspConfigDirty && dspConfig.aux_bus_enable_0_dirty)
            ? (dspConfig.aux_bus_enable[0] != 0U)
            : mImpl->Mixers.AuxBusEnabled(0U);
    const bool aux1 =
        (dspConfigDirty && dspConfig.aux_bus_enable_1_dirty)
            ? (dspConfig.aux_bus_enable[1] != 0U)
            : mImpl->Mixers.AuxBusEnabled(1U);

    const IntermediateMixSamples* readMixPtr = &mImpl->ReadMix;
    if (readRegionPtr != nullptr) {
        if (aux0 || aux1) {
            const uint8_t* const mixBase =
                readRegionPtr + offsetof(SharedMemory, intermediate_mix_samples);
            if ((reinterpret_cast<uintptr_t>(mixBase) %
                 alignof(IntermediateMixSamples)) == 0U) {
                readMixPtr =
                    reinterpret_cast<const IntermediateMixSamples*>(mixBase);
            } else {
                if (aux0) {
                    std::memcpy(&mImpl->ReadMix.mix1,
                                mixBase + offsetof(IntermediateMixSamples, mix1),
                                sizeof(mImpl->ReadMix.mix1));
                }
                if (aux1) {
                    std::memcpy(&mImpl->ReadMix.mix2,
                                mixBase + offsetof(IntermediateMixSamples, mix2),
                                sizeof(mImpl->ReadMix.mix2));
                }
            }
        }
    } else {
        if (aux0 &&
            !readSlice(readAddress,
                       offsetof(SharedMemory, intermediate_mix_samples) +
                           offsetof(IntermediateMixSamples, mix1),
                       mImpl->ReadMix.mix1)) {
            SetError(error, "native DSP shared memory is not mapped");
            return false;
        }
        if (aux1 &&
            !readSlice(readAddress,
                       offsetof(SharedMemory, intermediate_mix_samples) +
                           offsetof(IntermediateMixSamples, mix2),
                       mImpl->ReadMix.mix2)) {
            SetError(error, "native DSP shared memory is not mapped");
            return false;
        }
    }

    mImpl->CurrentMemory = &memory;
    struct CurrentMemoryResetGuard {
        Impl* Target;
        ~CurrentMemoryResetGuard() { Target->CurrentMemory = nullptr; }
    } currentMemoryGuard{mImpl.get()};

    std::array<AudioCore::QuadFrame32*, 3> mixTargets{};
    mImpl->Mixers.BeginFrame(dspConfig, mixTargets, mImpl->AuxScratch);
    const int32_t musicPercent = DspMusicVolumePercent();
    const int32_t sfxPercent = DspSfxVolumePercent();
    const float musicScale = musicPercent >= 100 ? 1.0f : static_cast<float>(musicPercent) * 0.01f;
    const float sfxScale = sfxPercent >= 100 ? 1.0f : static_cast<float>(sfxPercent) * 0.01f;
    const bool observeHaptics = StarboardCtr::HdRumble::ShouldObserveDspVoices();
    const auto musicWaveHashes = StarboardCtr::GetTitleHooks().DspMusicWaveHashes;
    constexpr float kMinHapticGainPeak = 0.025F;
    // Hold newly queued zero-gain voices for up to ~78 ms (16 DSP ticks at
    // 4.89 ms/tick) so 30 Hz engines (such as Mercury Engine, which starts SFX
    // voices click-free at 0 gain on frame N and writes spatialized stereo gain
    // on frame N+1 ~33 ms / ~7 DSP ticks later) do not expire before gain
    // arrives. 60 Hz engines still emit immediately on the first non-zero tick.
    constexpr uint8_t kDeferredHapticTtlTicks = 16U;
    const auto computeVoiceHash = [&](size_t sourceIndex,
                                      uint32_t physicalAddress,
                                      uint32_t sampleLength,
                                      uint8_t* outFmt) -> uint64_t {
        const auto& src = mImpl->Sources[sourceIndex];
        const uint8_t fmt = static_cast<uint8_t>(src.CurrentFormat());
        if (outFmt != nullptr) *outFmt = fmt;
        size_t encodedBytes = 0U;
        if (fmt == 0U) {
            encodedBytes = sampleLength;
        } else if (fmt == 1U) {
            encodedBytes = static_cast<size_t>(sampleLength) * 2U;
        } else if (fmt == 2U) {
            const size_t n = sampleLength;
            encodedBytes = n / 14U * 8U + (n % 14U ? 1U + (n % 14U + 1U) / 2U : 0U);
        }
        const size_t probeBytes = std::min<size_t>(64U, encodedBytes);
        if (probeBytes == 0U) return 0ULL;
        const uint8_t* raw = memory.ResolvePhysical(
            memory.Context, physicalAddress & 0xFFFFFFFCU, probeBytes);
        if (raw == nullptr) return 0ULL;
        const auto& coeffs = src.AdpcmCoeffs();
        return StarboardCtr::ComputeDspWaveformHash(
            fmt, fmt == 2U ? coeffs.data() : nullptr, raw, probeBytes);
    };
    const auto isMusicWaveHash = [&](uint64_t hash) noexcept {
        return hash != 0ULL && !musicWaveHashes.empty() &&
               std::binary_search(musicWaveHashes.begin(), musicWaveHashes.end(), hash);
    };
    const auto computeVoiceGains = [&](size_t sourceIndex, float& outL,
                                       float& outR) noexcept {
        const auto& src = mImpl->Sources[sourceIndex];
        const auto& g = mImpl->VoiceGains[sourceIndex];
        const auto safeAbs = [](float v) noexcept {
            return std::isfinite(v) ? std::fabs(v) : 0.0F;
        };
        float gL = std::max(safeAbs(src.FrontLeftGain()), safeAbs(g[0][2]));
        float gR = std::max(safeAbs(src.FrontRightGain()), safeAbs(g[0][3]));
        if (std::max(gL, gR) < kMinHapticGainPeak) {
            for (size_t mix = 1U; mix < 3U; ++mix) {
                const float auxL = std::max(safeAbs(g[mix][0]), safeAbs(g[mix][2]));
                const float auxR = std::max(safeAbs(g[mix][1]), safeAbs(g[mix][3]));
                gL = std::max(gL, auxL);
                gR = std::max(gR, auxR);
            }
        }
        outL = gL;
        outR = gR;
    };
    const auto emitVoiceHaptic = [&](size_t sourceIndex,
                                     uint32_t physicalAddress,
                                     uint32_t sampleLength,
                                     bool isLooping,
                                     float gainL,
                                     float gainR) {
        uint8_t fmt = 0U;
        const uint64_t hash = computeVoiceHash(sourceIndex, physicalAddress, sampleLength, &fmt);
        if (hash == 0ULL) return;
        const auto& src = mImpl->Sources[sourceIndex];
        StarboardCtr::DspVoiceStartInfo info{};
        info.WaveformHash = hash;
        info.Format = fmt;
        info.SampleLength = sampleLength;
        info.GainLeft = gainL;
        info.GainRight = gainR;
        info.RateMultiplier = src.RateMultiplier();
        info.IsLooping = isLooping;
        StarboardCtr::HdRumble::OnDspVoiceEvent(info);
    };
    for (size_t sourceIndex = 0; sourceIndex < mImpl->Sources.size();
         ++sourceIndex) {
        const bool isDirty =
            (dirtySourcesMask & (uint32_t{1} << sourceIndex)) != 0U;
        auto& source = mImpl->Sources[sourceIndex];
        if (!isDirty && !source.IsEnabled()) {
            mImpl->OutputBlock.SourceStatuses.status[sourceIndex] =
                source.GetCurrentStatus();
            if (mImpl->WasVoiceEnabled[sourceIndex]) [[unlikely]] {
                mImpl->DeferredHaptics[sourceIndex].Clear();
                mImpl->QueuedBufferSubmits[sourceIndex] = 0U;
                mImpl->SawLoopingBuffer[sourceIndex] = false;
                mImpl->IsStreamVoice[sourceIndex] = false;
                mImpl->IsMusicWaveVoice[sourceIndex] = false;
                mImpl->WasVoiceEnabled[sourceIndex] = false;
            }
            if (mImpl->DeferredHaptics[sourceIndex].Count != 0U) [[unlikely]] {
                if (observeHaptics) {
                    auto& deferredQueue = mImpl->DeferredHaptics[sourceIndex];
                    size_t kept = 0U;
                    for (size_t d = 0U; d < deferredQueue.Count; ++d) {
                        auto& entry = deferredQueue.Entries[d];
                        if (entry.RemainingTicks > 1U) {
                            entry.RemainingTicks =
                                static_cast<uint8_t>(entry.RemainingTicks - 1U);
                            deferredQueue.Entries[kept++] = entry;
                        }
                    }
                    deferredQueue.Count = kept;
                } else {
                    mImpl->DeferredHaptics[sourceIndex].Clear();
                }
            }
            continue;
        }
        std::array<Impl::PendingHapticStart, 5> pendingStarts;
        size_t pendingCount = 0U;
        uint32_t musicProbeAddr = 0U;
        uint32_t musicProbeLen = 0U;
        if (isDirty) {
            const auto& cfg = sourceConfigs.config[sourceIndex];
            if (cfg.reset_flag) {
                mImpl->DeferredHaptics[sourceIndex].Clear();
                mImpl->VoiceGains[sourceIndex] = {};
                mImpl->QueuedBufferSubmits[sourceIndex] = 0U;
                mImpl->SawLoopingBuffer[sourceIndex] = false;
                mImpl->IsStreamVoice[sourceIndex] = false;
                mImpl->IsMusicWaveVoice[sourceIndex] = false;
            }
            if (cfg.partial_reset_flag) {
                mImpl->DeferredHaptics[sourceIndex].Clear();
                mImpl->QueuedBufferSubmits[sourceIndex] = 0U;
                mImpl->SawLoopingBuffer[sourceIndex] = false;
                mImpl->IsStreamVoice[sourceIndex] = false;
                mImpl->IsMusicWaveVoice[sourceIndex] = false;
            }
            if (cfg.enable_dirty && !cfg.enable) {
                mImpl->QueuedBufferSubmits[sourceIndex] = 0U;
                mImpl->SawLoopingBuffer[sourceIndex] = false;
                mImpl->IsStreamVoice[sourceIndex] = false;
                mImpl->IsMusicWaveVoice[sourceIndex] = false;
            }
            if (cfg.gain_0_dirty) {
                for (size_t ch = 0U; ch < 4U; ++ch) {
                    mImpl->VoiceGains[sourceIndex][0][ch] =
                        static_cast<float>(cfg.gain[0][ch]);
                }
            }
            if (cfg.gain_1_dirty) {
                for (size_t ch = 0U; ch < 4U; ++ch) {
                    mImpl->VoiceGains[sourceIndex][1][ch] =
                        static_cast<float>(cfg.gain[1][ch]);
                }
            }
            if (cfg.gain_2_dirty) {
                for (size_t ch = 0U; ch < 4U; ++ch) {
                    mImpl->VoiceGains[sourceIndex][2][ch] =
                        static_cast<float>(cfg.gain[2][ch]);
                }
            }
            if (cfg.embedded_buffer_dirty) {
                mImpl->IsStreamVoice[sourceIndex] = false;
                mImpl->IsMusicWaveVoice[sourceIndex] = false;
                const bool hasEmbedded =
                    static_cast<int32_t>(static_cast<u32>(cfg.length)) > 0;
                const bool embeddedLoop = hasEmbedded && (cfg.is_looping != 0U);
                mImpl->SawLoopingBuffer[sourceIndex] = embeddedLoop;
                // Count a non-looping embedded buffer as the first chunk of a
                // potential stream (nw::snd::StrmPlayer submits chunk 1 via
                // embedded_buffer_dirty and chunk 2+ via buffer_queue_dirty).
                mImpl->QueuedBufferSubmits[sourceIndex] =
                    (hasEmbedded && !embeddedLoop) ? 1U : 0U;
                if (hasEmbedded) {
                    if (!musicWaveHashes.empty()) {
                        musicProbeAddr = static_cast<uint32_t>(cfg.physical_address);
                        musicProbeLen = static_cast<uint32_t>(cfg.length);
                    }
                    if (observeHaptics) {
                        pendingStarts[pendingCount++] = {
                            static_cast<uint32_t>(cfg.physical_address),
                            static_cast<uint32_t>(cfg.length),
                            static_cast<bool>(cfg.is_looping),
                            kDeferredHapticTtlTicks};
                    }
                }
            }
            if (cfg.buffer_queue_dirty && cfg.buffers_dirty != 0U) {
                uint32_t nonLoopingAdded = 0U;
                uint32_t maxNonLoopingChunkLen = 0U;
                bool anyLooping = false;
                for (size_t q = 0; q < 4U; ++q) {
                    if ((cfg.buffers_dirty & (1U << q)) != 0U &&
                        static_cast<int32_t>(static_cast<u32>(cfg.buffers[q].length)) > 0) {
                        const uint32_t chunkLen = static_cast<uint32_t>(cfg.buffers[q].length);
                        const bool bufLoop = cfg.buffers[q].is_looping != 0U;
                        if (bufLoop) {
                            anyLooping = true;
                            mImpl->SawLoopingBuffer[sourceIndex] = true;
                            if (!musicWaveHashes.empty() && musicProbeLen == 0U) {
                                musicProbeAddr = static_cast<uint32_t>(cfg.buffers[q].physical_address);
                                musicProbeLen = chunkLen;
                            }
                        } else {
                            ++nonLoopingAdded;
                            maxNonLoopingChunkLen = std::max(maxNonLoopingChunkLen, chunkLen);
                        }
                        if (observeHaptics && pendingCount < pendingStarts.size()) {
                            pendingStarts[pendingCount++] = {
                                static_cast<uint32_t>(cfg.buffers[q].physical_address),
                                chunkLen,
                                bufLoop,
                                kDeferredHapticTtlTicks};
                        }
                    }
                }
                if (anyLooping) {
                    mImpl->SawLoopingBuffer[sourceIndex] = true;
                    mImpl->IsStreamVoice[sourceIndex] = false;
                }
                // Looping CWAV SFX with loop_start > 0 submit an embedded prefix
                // plus a queued looping tail (is_looping = 1), and short 2-part
                // non-looping SFX submit an embedded prefix plus 1 short queued
                // buffer. True BCSTM music streams never loop at the DSP buffer
                // level and submit >= 2 simultaneous queued buffers, >= 3 total
                // chunks, or >= 2 chunks with a stream-sized (>= 2048 sample)
                // queued buffer.
                if (!mImpl->SawLoopingBuffer[sourceIndex] && nonLoopingAdded > 0U) {
                    mImpl->QueuedBufferSubmits[sourceIndex] += nonLoopingAdded;
                    const bool simultaneousQueue = (nonLoopingAdded >= 2U);
                    const bool sustainedStream =
                        (mImpl->QueuedBufferSubmits[sourceIndex] >= 3U);
                    const bool largeStreamChunk =
                        (mImpl->QueuedBufferSubmits[sourceIndex] >= 2U &&
                         maxNonLoopingChunkLen >= 2048U);
                    if (simultaneousQueue || sustainedStream || largeStreamChunk) {
                        mImpl->IsStreamVoice[sourceIndex] = true;
                    }
                }
            }
        }
        const auto status =
            isDirty ? source.Tick(sourceConfigs.config[sourceIndex],
                                  mImpl->AdpcmCoeffs.coeff[sourceIndex])
                    : source.TickNoConfigUpdate();
        mImpl->OutputBlock.SourceStatuses.status[sourceIndex] = status;
        if (musicProbeLen != 0U && !mImpl->IsStreamVoice[sourceIndex]) {
            if (isMusicWaveHash(computeVoiceHash(sourceIndex, musicProbeAddr, musicProbeLen, nullptr))) {
                mImpl->IsMusicWaveVoice[sourceIndex] = true;
            }
        }
        if (mImpl->WasVoiceEnabled[sourceIndex] && !status.is_enabled) {
            mImpl->DeferredHaptics[sourceIndex].Clear();
            mImpl->QueuedBufferSubmits[sourceIndex] = 0U;
            mImpl->SawLoopingBuffer[sourceIndex] = false;
            mImpl->IsStreamVoice[sourceIndex] = false;
            mImpl->IsMusicWaveVoice[sourceIndex] = false;
        }
        mImpl->WasVoiceEnabled[sourceIndex] = status.is_enabled != 0U;
        if (observeHaptics) {
            auto& deferredQueue = mImpl->DeferredHaptics[sourceIndex];
            if (deferredQueue.Count != 0U || pendingCount != 0U) {
                float gainL = 0.0F;
                float gainR = 0.0F;
                computeVoiceGains(sourceIndex, gainL, gainR);
                const bool readyNow =
                    (status.is_enabled != 0U) &&
                    (std::max(gainL, gainR) >= kMinHapticGainPeak);
                if (readyNow) {
                    for (size_t d = 0U; d < deferredQueue.Count; ++d) {
                        const auto& entry = deferredQueue.Entries[d];
                        emitVoiceHaptic(sourceIndex, entry.PhysicalAddress,
                                        entry.SampleLength, entry.IsLooping,
                                        gainL, gainR);
                    }
                    deferredQueue.Clear();
                    for (size_t p = 0U; p < pendingCount; ++p) {
                        emitVoiceHaptic(sourceIndex,
                                        pendingStarts[p].PhysicalAddress,
                                        pendingStarts[p].SampleLength,
                                        pendingStarts[p].IsLooping,
                                        gainL, gainR);
                    }
                } else {
                    // Age deferred entries; if an entry expires while the voice
                    // is enabled, forward it at its actual gain so sub-threshold
                    // ArmLanding / DisarmLanding flags are never dropped.
                    size_t kept = 0U;
                    for (size_t d = 0U; d < deferredQueue.Count; ++d) {
                        auto& entry = deferredQueue.Entries[d];
                        if (entry.RemainingTicks > 1U) {
                            entry.RemainingTicks =
                                static_cast<uint8_t>(entry.RemainingTicks - 1U);
                            deferredQueue.Entries[kept++] = entry;
                        } else if (status.is_enabled != 0U) {
                            emitVoiceHaptic(sourceIndex, entry.PhysicalAddress,
                                            entry.SampleLength, entry.IsLooping,
                                            gainL, gainR);
                        }
                    }
                    deferredQueue.Count = kept;
                    for (size_t p = 0U; p < pendingCount; ++p) {
                        deferredQueue.Push(pendingStarts[p].PhysicalAddress,
                                           pendingStarts[p].SampleLength,
                                           pendingStarts[p].IsLooping,
                                           kDeferredHapticTtlTicks);
                    }
                }
            }
        } else if (mImpl->DeferredHaptics[sourceIndex].Count != 0U) {
            mImpl->DeferredHaptics[sourceIndex].Clear();
        }
        if (status.is_enabled) {
            const float voiceScale =
                (mImpl->IsStreamVoice[sourceIndex] || mImpl->IsMusicWaveVoice[sourceIndex])
                    ? musicScale
                    : sfxScale;
            for (size_t mix = 0; mix < mixTargets.size(); ++mix) {
                mImpl->Sources[sourceIndex].MixInto(*mixTargets[mix], mix, voiceScale);
            }
        }
    }
    StarboardCtr::HdRumble::FlushDspTick();

    const DspStatus dspStatus =
        mImpl->Mixers.FinishFrame(*readMixPtr, mImpl->WriteMix,
                                  mImpl->AuxScratch);
    // The mixer's frame is already interleaved stereo s16: both destinations
    // are byte copies (s16_le is the host order on every target).
    const AudioCore::StereoFrame16& output = mImpl->Mixers.Output();
    static_assert(sizeof(mImpl->OutputBlock.FinalSamples.pcm16) ==
                  sizeof(output));
    std::memcpy(&mImpl->OutputBlock.FinalSamples.pcm16, output.data(),
                sizeof(output));
    const size_t first = interleavedStereo.size();
    interleavedStereo.resize(first + output.size() * 2U);
    std::memcpy(interleavedStereo.data() + first, output.data(),
                sizeof(output));

    if (dspConfigDirty &&
        !writeSlice(readAddress, offsetof(SharedMemory, dsp_configuration),
                    dspConfig.dirty_raw)) {
        SetError(error, "native DSP shared memory is not writable");
        return false;
    }
    for (uint32_t mask = dirtySourcesMask; mask != 0U; mask &= mask - 1U) {
        const size_t i = static_cast<size_t>(std::countr_zero(mask));
        const size_t configOffset =
            offsetof(SharedMemory, source_configurations) +
            i * sizeof(SourceConfig);
        if (!writeSlice(readAddress, configOffset,
                        sourceConfigs.config[i].dirty_raw)) {
            SetError(error, "native DSP shared memory is not writable");
            return false;
        }
        if ((queueDirtyMask & (uint32_t{1} << i)) != 0U &&
            !writeSlice(readAddress,
                        configOffset + offsetof(SourceConfig, buffers_dirty),
                        sourceConfigs.config[i].buffers_dirty)) {
            SetError(error, "native DSP shared memory is not writable");
            return false;
        }
    }

    const std::array<u16_le, 2> statusHeader{dspStatus.unknown,
                                             dspStatus.dropped_frames};
    if (!writeSlice(writeAddress, offsetof(SharedMemory, dsp_status),
                    statusHeader) ||
        !writeSlice(writeAddress, offsetof(SharedMemory, final_samples),
                    mImpl->OutputBlock)) {
        SetError(error, "native DSP shared memory is not writable");
        return false;
    }
    if (aux0 &&
        !writeSlice(writeAddress,
                    offsetof(SharedMemory, intermediate_mix_samples) +
                        offsetof(IntermediateMixSamples, mix1),
                    mImpl->WriteMix.mix1)) {
        SetError(error, "native DSP shared memory is not writable");
        return false;
    }
    if (aux1 &&
        !writeSlice(writeAddress,
                    offsetof(SharedMemory, intermediate_mix_samples) +
                        offsetof(IntermediateMixSamples, mix2),
                    mImpl->WriteMix.mix2)) {
        SetError(error, "native DSP shared memory is not writable");
        return false;
    }
    return true;
}

struct NativeA32DspHle::RawStateSnapshot {
    std::vector<NativeA32DspPhysicalRegion> PhysicalRegions;
    std::vector<AudioCore::HLE::Source> Sources;
    AudioCore::HLE::Mixers Mixers;
};

std::shared_ptr<NativeA32DspHle::RawStateSnapshot>
NativeA32DspHle::CaptureRawStateSnapshot() const {
    auto snapshot = std::make_shared<RawStateSnapshot>();
    snapshot->PhysicalRegions = mImpl->PhysicalRegions;
    snapshot->Sources.reserve(mImpl->Sources.size());
    for (const auto& source : mImpl->Sources) {
        snapshot->Sources.emplace_back(source);
        snapshot->Sources.back().SetMemoryResolver({});
    }
    snapshot->Mixers = mImpl->Mixers;
    return snapshot;
}

bool NativeA32DspHle::CanRestoreRawStateSnapshot(
    const RawStateSnapshot& snapshot) const noexcept {
    return snapshot.Sources.size() == AudioCore::HLE::num_sources;
}

bool NativeA32DspHle::RestoreRawStateSnapshot(const RawStateSnapshot& snapshot) {
    if (!CanRestoreRawStateSnapshot(snapshot)) {
        return false;
    }
    mImpl->PhysicalRegions = snapshot.PhysicalRegions;
    mImpl->Sources.clear();
    mImpl->Sources.reserve(AudioCore::HLE::num_sources);
    for (size_t index = 0U; index < AudioCore::HLE::num_sources; ++index) {
        mImpl->Sources.emplace_back(snapshot.Sources[index]);
        mImpl->Sources.back().SetMemoryResolver([impl = mImpl.get()](
                                                    uint32_t address, size_t size) {
            return impl->CurrentMemory != nullptr &&
                           impl->CurrentMemory->ResolvePhysical != nullptr
                       ? impl->CurrentMemory->ResolvePhysical(
                             impl->CurrentMemory->Context, address, size)
                       : nullptr;
        });
        mImpl->DeferredHaptics[index].Clear();
    }
    mImpl->Mixers = snapshot.Mixers;
    mImpl->CurrentMemory = nullptr;
    return true;
}

nlohmann::json NativeA32DspHle::EncodeRawStateSnapshot(
    const RawStateSnapshot& snapshot, bool binaryCurrentBuffer) {
    nlohmann::json regions = nlohmann::json::array();
    for (const auto& region : snapshot.PhysicalRegions) {
        regions.push_back({
            {"physical_address", region.PhysicalAddress},
            {"virtual_address", region.VirtualAddress},
            {"size", region.Size},
        });
    }
    nlohmann::json sources = nlohmann::json::array();
    for (const auto& source : snapshot.Sources) {
        sources.push_back(source.CaptureState(binaryCurrentBuffer));
    }
    return {
        {"schema", "sm3dl_native_dsp_hle_v1"},
        {"physical_regions", std::move(regions)},
        {"sources", std::move(sources)},
        {"mixers", snapshot.Mixers.CaptureState()},
    };
}

nlohmann::json NativeA32DspHle::CaptureState(bool binaryCurrentBuffer) const {
    nlohmann::json regions = nlohmann::json::array();
    for (const auto& region : mImpl->PhysicalRegions) {
        regions.push_back({
            {"physical_address", region.PhysicalAddress},
            {"virtual_address", region.VirtualAddress},
            {"size", region.Size},
        });
    }
    nlohmann::json sources = nlohmann::json::array();
    for (const auto& source : mImpl->Sources) {
        sources.push_back(source.CaptureState(binaryCurrentBuffer));
    }
    return {
        {"schema", "sm3dl_native_dsp_hle_v1"},
        {"physical_regions", std::move(regions)},
        {"sources", std::move(sources)},
        {"mixers", mImpl->Mixers.CaptureState()},
    };
}

bool NativeA32DspHle::RestoreState(const nlohmann::json& state,
                                   std::string* error) {
    try {
        if (!state.is_object() ||
            state.value("schema", std::string{}) !=
                "sm3dl_native_dsp_hle_v1") {
            SetError(error, "invalid native DSP HLE state schema");
            return false;
        }
        const auto& regions = state.at("physical_regions");
        const auto& sources = state.at("sources");
        if (!regions.is_array() ||
            regions.size() != mImpl->PhysicalRegions.size() ||
            !sources.is_array() ||
            sources.size() != AudioCore::HLE::num_sources) {
            SetError(error, "native DSP HLE state layout mismatch");
            return false;
        }
        for (size_t index = 0; index < regions.size(); ++index) {
            const auto& encoded = regions[index];
            const auto& expected = mImpl->PhysicalRegions[index];
            const size_t encodedSize = encoded.at("size").get<size_t>();
            if (encoded.at("physical_address").get<uint32_t>() !=
                    expected.PhysicalAddress ||
                encoded.at("virtual_address").get<uint32_t>() !=
                    expected.VirtualAddress ||
                encodedSize == 0U || encodedSize > expected.Size) {
                SetError(error,
                         "native DSP HLE physical-memory layout mismatch");
                return false;
            }
        }

        std::vector<AudioCore::HLE::Source> restoredSources;
        restoredSources.reserve(AudioCore::HLE::num_sources);
        for (size_t index = 0; index < AudioCore::HLE::num_sources; ++index) {
            restoredSources.emplace_back(index);
            restoredSources.back().SetMemoryResolver([impl = mImpl.get()](
                                                          uint32_t address, size_t size) {
                return impl->CurrentMemory != nullptr &&
                               impl->CurrentMemory->ResolvePhysical != nullptr
                           ? impl->CurrentMemory->ResolvePhysical(
                                 impl->CurrentMemory->Context, address, size)
                           : nullptr;
            });
            if (!restoredSources.back().RestoreState(sources[index], error)) {
                return false;
            }
        }
        AudioCore::HLE::Mixers restoredMixers;
        if (!restoredMixers.RestoreState(state.at("mixers"), error)) {
            return false;
        }

        mImpl->Sources.swap(restoredSources);
        mImpl->Mixers = std::move(restoredMixers);
        mImpl->CurrentMemory = nullptr;
        for (size_t index = 0; index < AudioCore::HLE::num_sources; ++index) {
            mImpl->DeferredHaptics[index].Clear();
            mImpl->VoiceGains[index] = {};
            if (const auto stateIt = sources[index].find("state");
                stateIt != sources[index].end() && stateIt->is_object()) {
                if (const auto gainIt = stateIt->find("gain");
                    gainIt != stateIt->end()) {
                    mImpl->VoiceGains[index] =
                        gainIt->get<std::array<std::array<float, 4>, 3>>();
                }
            }
            const bool streaming = mImpl->Sources[index].HasQueuedStreamingBuffers();
            mImpl->IsStreamVoice[index] = streaming;
            mImpl->IsMusicWaveVoice[index] = false;
            mImpl->SawLoopingBuffer[index] = false;
            mImpl->QueuedBufferSubmits[index] = streaming ? 3U : 0U;
            mImpl->WasVoiceEnabled[index] = streaming;
        }
        return true;
    } catch (const std::exception& exception) {
        if (error != nullptr) {
            *error = std::string("invalid native DSP HLE state: ") +
                     exception.what();
        }
        return false;
    }
}

} // namespace Sm3dlNativeGame
