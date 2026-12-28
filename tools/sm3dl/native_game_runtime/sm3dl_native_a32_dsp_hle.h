#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>
#include <nlohmann/json_fwd.hpp>

namespace Sm3dlNativeGame {

namespace detail {
inline std::atomic<int32_t>& MutableDspMusicVolumePercent() noexcept {
    static std::atomic<int32_t> percent{100};
    return percent;
}
inline std::atomic<int32_t>& MutableDspSfxVolumePercent() noexcept {
    static std::atomic<int32_t> percent{100};
    return percent;
}
} // namespace detail

// Per-category DSP mix volumes (0..100, default 100). At 100%, voice mixing is
// bit-identical to unmodified DSP HLE output.
inline void SetDspMusicVolumePercent(int32_t percent) noexcept {
    detail::MutableDspMusicVolumePercent().store(
        std::clamp<int32_t>(percent, 0, 100), std::memory_order_relaxed);
}
[[nodiscard]] inline int32_t DspMusicVolumePercent() noexcept {
    return detail::MutableDspMusicVolumePercent().load(std::memory_order_relaxed);
}
inline void SetDspSfxVolumePercent(int32_t percent) noexcept {
    detail::MutableDspSfxVolumePercent().store(
        std::clamp<int32_t>(percent, 0, 100), std::memory_order_relaxed);
}
[[nodiscard]] inline int32_t DspSfxVolumePercent() noexcept {
    return detail::MutableDspSfxVolumePercent().load(std::memory_order_relaxed);
}

class NativeA32Memory;

struct NativeA32DspPhysicalRegion {
    uint32_t PhysicalAddress = 0;
    uint32_t VirtualAddress = 0;
    size_t Size = 0;
};

struct NativeDspMemoryAccess {
    std::function<bool(uint32_t, std::span<uint8_t>)> Read;
    std::function<bool(uint32_t, std::span<const uint8_t>)> Write;
    std::function<const uint8_t*(uint32_t, size_t)> ResolvePhysical;
};

class NativeA32DspHle {
  public:
    static constexpr uint32_t NativeSampleRate = 32728;
    static constexpr uint32_t SamplesPerFrame = 160;

    explicit NativeA32DspHle(
        std::vector<NativeA32DspPhysicalRegion> physicalRegions);
    ~NativeA32DspHle();

    NativeA32DspHle(const NativeA32DspHle&) = delete;
    NativeA32DspHle& operator=(const NativeA32DspHle&) = delete;

    bool ProcessFrame(NativeA32Memory& memory,
                      std::vector<int16_t>& interleavedStereo,
                      std::string* error = nullptr);
    bool ProcessFrame(const NativeDspMemoryAccess& memory,
                      std::vector<int16_t>& interleavedStereo,
                      std::string* error = nullptr);

    struct RawStateSnapshot;
    // Fast flat-struct copy of DSP state for zero-stutter auto-savestate
    // capture on Core 0; JSON serialization runs off Core 0 via
    // EncodeRawStateSnapshot().
    [[nodiscard]] std::shared_ptr<RawStateSnapshot> CaptureRawStateSnapshot() const;
    [[nodiscard]] bool CanRestoreRawStateSnapshot(const RawStateSnapshot& snapshot) const noexcept;
    bool RestoreRawStateSnapshot(const RawStateSnapshot& snapshot);
    [[nodiscard]] static nlohmann::json EncodeRawStateSnapshot(
        const RawStateSnapshot& snapshot, bool binaryCurrentBuffer = true);

    nlohmann::json CaptureState(bool binaryCurrentBuffer = false) const;
    bool RestoreState(const nlohmann::json& state,
                      std::string* error = nullptr);

    // The emulated memory's physical-to-virtual map (also used by savestates
    // to place render targets in VRAM).
    std::span<const NativeA32DspPhysicalRegion> PhysicalRegions() const;

  private:
    static constexpr size_t kSharedMemoryRegionBytes = 0x8000U;

    struct FastMemoryAccess {
        void* Context = nullptr;
        bool (*Read)(void* context, uint32_t address,
                     std::span<uint8_t> output) = nullptr;
        bool (*Write)(void* context, uint32_t address,
                      std::span<const uint8_t> input) = nullptr;
        const uint8_t* (*ResolvePhysical)(void* context,
                                          uint32_t physicalAddress,
                                          size_t size) = nullptr;
        const uint8_t* Region0ReadPtr = nullptr;
        const uint8_t* Region1ReadPtr = nullptr;
    };

    bool ProcessFrameInternal(const FastMemoryAccess& memory,
                              std::vector<int16_t>& interleavedStereo,
                              std::string* error);

    struct Impl;
    std::unique_ptr<Impl> mImpl;
};

} // namespace Sm3dlNativeGame
