#pragma once

// deko3d rendering backend (Switch): selected at run time by
// sdmc:/switch/sm3dl/config/renderer containing "deko3d". Without the file
// (or with "gl") the OpenGL/Mesa backend stays in use, unchanged.
// docs/DEKO3D_PROGRESSO.md has the design and the package status.

#include "gfx_deko3d_dirty_atlas_plan.h"

#include <atomic>
#include <cctype>
#include <cerrno>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#if !defined(_WIN32)
#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

struct ImDrawData;

namespace Fast {
class GfxRenderingAPI;

namespace Deko3d {
inline constexpr size_t kConfigSnapshotMaxCacheBytes = 4096U;
inline constexpr size_t kConfigSnapshotMaxReadBytes = 1U << 20;

enum class ConfigFileState : uint8_t {
    Absent = 0U,
    Empty = 1U,
    Text = 2U,
    Unreadable = 3U,
};

struct ConfigFileSnapshot {
    ConfigFileState State = ConfigFileState::Absent;
    std::string Content;

    [[nodiscard]] bool Present() const noexcept { return State != ConfigFileState::Absent; }
    [[nodiscard]] bool Readable() const noexcept {
        return State == ConfigFileState::Empty || State == ConfigFileState::Text;
    }
    [[nodiscard]] std::optional<std::string> FirstLine() const {
        if (State != ConfigFileState::Text) {
            return std::nullopt;
        }
        const size_t nl = Content.find('\n');
        return nl == std::string::npos ? Content : Content.substr(0U, nl);
    }
};

namespace detail {
inline std::string& MutableSwitchRootDir() {
    static std::string root = "sdmc:/switch/sm3dl";
    return root;
}
struct ConfigDirIndexState {
    std::mutex Mutex;
    std::string RootDir;
    uint64_t Generation = 0U;
    bool Populated = false;
    bool Valid = false;
    std::unordered_set<std::string> Entries;
    std::unordered_map<std::string, ConfigFileSnapshot> FileCache;
};
inline ConfigDirIndexState& SharedConfigDirIndex() noexcept {
    static ConfigDirIndexState state;
    return state;
}
inline std::atomic<bool>& TexturePackDetectedFlag() noexcept {
    static std::atomic<bool> detected{false};
    return detected;
}
inline std::atomic<bool>& TexturePackActiveNowFlag() noexcept {
    static std::atomic<bool> active{false};
    return active;
}
inline std::atomic<bool>& PendingReplacementUploadsFlag() noexcept {
    static std::atomic<bool> pending{false};
    return pending;
}
inline std::atomic<uint64_t>& CompletedReplacementUploadsValue() noexcept {
    static std::atomic<uint64_t> count{0U};
    return count;
}
inline std::atomic<uint64_t>& HdLateSwapsValue() noexcept {
    static std::atomic<uint64_t> count{0U};
    return count;
}
inline std::atomic<bool>& BootPrepDoneFlag() noexcept {
    static std::atomic<bool> done{false};
    return done;
}
struct ResidentReplacementHashState {
    std::mutex Mutex;
    std::atomic<uint64_t> Count{0U};
    std::unordered_map<uint64_t, uint32_t> RefCounts;
};
inline ResidentReplacementHashState& SharedResidentReplacementHashes() noexcept {
    static ResidentReplacementHashState state;
    return state;
}
inline std::atomic<uint8_t>& TexturePackDownscaleShiftValue() noexcept {
    static std::atomic<uint8_t> shift{0U};
    return shift;
}
inline std::atomic<bool>& UpscaleUnmipmappedWorldTexturesFlag() noexcept {
    static std::atomic<bool> enabled{false};
    return enabled;
}
inline std::atomic<bool>& GpuScaleForceWorldTexturesFlag() noexcept {
    static std::atomic<bool> enabled{false};
    return enabled;
}
inline std::atomic<bool>& GpuScaleForceLargeUnreplaced2dFlag() noexcept {
    static std::atomic<bool> enabled{false};
    return enabled;
}
inline std::atomic<bool>& GpuScaleForceDynamicDirtyActiveFlag() noexcept {
    static std::atomic<bool> active{false};
    return active;
}
inline std::atomic<bool>& HardwareEtc2PredecodeBypassActiveFlag() noexcept {
    static std::atomic<bool> active{false};
    return active;
}
inline std::atomic<uint8_t>& DefaultDeko3dMsaaModeValue() noexcept {
    static std::atomic<uint8_t> mode{0U};
    return mode;
}
inline std::atomic<int8_t>& LiveDeko3dMsaaModeOverrideValue() noexcept {
    static std::atomic<int8_t> mode{-1};
    return mode;
}
inline std::atomic<int8_t>& LiveDeko3dPostAaModeOverrideValue() noexcept {
    static std::atomic<int8_t> mode{-1};
    return mode;
}
inline std::atomic<int8_t>& DisplayBrightnessPercentValue() noexcept {
    static std::atomic<int8_t> percent{0};
    return percent;
}
inline std::atomic<uint8_t>& DisplayColorProfileValue() noexcept {
    static std::atomic<uint8_t> profile{0U};
    return profile;
}
inline std::atomic<uint8_t>& DisplayScreenScalePercentValue() noexcept {
    static std::atomic<uint8_t> percent{100U};
    return percent;
}
struct DynamicAtlasSubTileState {
    std::mutex Mutex;
    std::atomic<uint64_t> Revision{0U};
    std::vector<DynamicAtlasSubTileReplacement> Rules;
};
inline DynamicAtlasSubTileState& SharedDynamicAtlasSubTileState() noexcept {
    static DynamicAtlasSubTileState state;
    return state;
}
inline std::atomic<bool>& LastTailFinishedBeforeSwapFlag() noexcept {
    static std::atomic<bool> finished{false};
    return finished;
}
inline std::atomic<double>& LastGpuAcquireWaitMsValue() noexcept {
    static std::atomic<double> waitMs{0.0};
    return waitMs;
}
inline std::atomic<double>& LastCpuAcquireWaitMsValue() noexcept {
    static std::atomic<double> waitMs{0.0};
    return waitMs;
}
using GpuAcquireVsyncCallbackFn = void (*)(int64_t vsyncSteadyNs, double waitMs) noexcept;
inline std::atomic<GpuAcquireVsyncCallbackFn>& GpuAcquireVsyncCallbackSlot() noexcept {
    static std::atomic<GpuAcquireVsyncCallbackFn> fn{nullptr};
    return fn;
}
using PreSwapchainCreateCallbackFn = void (*)() noexcept;
inline std::atomic<PreSwapchainCreateCallbackFn>& PreSwapchainCreateCallbackSlot() noexcept {
    static std::atomic<PreSwapchainCreateCallbackFn> fn{nullptr};
    return fn;
}
inline std::atomic<uint32_t>& SwapchainImageCountValue() noexcept {
    static std::atomic<uint32_t> count{3U};
    return count;
}
inline std::atomic<bool>& OpaqueBlackoutActiveFlag() noexcept {
    static std::atomic<bool> active{false};
    return active;
}
inline std::atomic<bool>& CutoutPrepassActiveFlag() noexcept {
    static std::atomic<bool> active{false};
    return active;
}
inline std::atomic<bool>& CurtainHdDrainActiveFlag() noexcept {
    static std::atomic<bool> active{false};
    return active;
}
inline std::atomic<uint64_t>& CurtainHdDrainRemainingUsValue() noexcept {
    static std::atomic<uint64_t> remainingUs{0U};
    return remainingUs;
}
struct DepthPrepassCensusAtomics {
    std::atomic<uint64_t> Pictures{0U};
    std::atomic<uint64_t> Segments{0U};
    std::atomic<uint64_t> PostStencilSegments{0U};
    std::atomic<uint64_t> PostStencilPrepassDraws{0U};
    std::atomic<uint64_t> EligibleDraws{0U};
    std::atomic<uint64_t> EligibleVertices{0U};
    std::atomic<uint64_t> AfterStencilDraws{0U};
    std::atomic<uint64_t> AfterStencilVertices{0U};
    std::atomic<uint64_t> AlphaTestDraws{0U};
    std::atomic<uint64_t> AlphaTestVertices{0U};
    std::atomic<uint64_t> BlendDraws{0U};
    std::atomic<uint64_t> BlendVertices{0U};
    std::atomic<uint64_t> OtherTargetDraws{0U};
    std::atomic<uint64_t> OtherTargetVertices{0U};
    std::atomic<uint64_t> DiscardInShaderDraws{0U};
    std::atomic<uint64_t> DiscardInShaderVertices{0U};
    std::atomic<uint64_t> NoDepthWriteDraws{0U};
    std::atomic<uint64_t> NoDepthWriteVertices{0U};
    std::atomic<uint64_t> DepthFuncDraws{0U};
    std::atomic<uint64_t> DepthFuncVertices{0U};
    std::atomic<uint64_t> FarPlaneOrTinySkippedDraws{0U};
    std::atomic<uint64_t> FarPlaneOrTinySkippedVertices{0U};
};
inline DepthPrepassCensusAtomics& SharedDepthPrepassCensus() noexcept {
    static DepthPrepassCensusAtomics census;
    return census;
}
using DirectRttPortraitOverrideFn = bool (*)(uint32_t colorAddress,
                                             uint32_t sortedSlotIndex,
                                             uint64_t writeSerial,
                                             uint64_t cachedGeneration,
                                             uint32_t* outSize,
                                             uint64_t* outGeneration,
                                             std::vector<uint8_t>* outRgba8);
inline std::atomic<DirectRttPortraitOverrideFn>& DirectRttPortraitOverrideSlot() noexcept {
    static std::atomic<DirectRttPortraitOverrideFn> fn{nullptr};
    return fn;
}
} // namespace detail

using DirectRttPortraitOverrideFn = detail::DirectRttPortraitOverrideFn;

inline void SetDirectRttPortraitOverride(DirectRttPortraitOverrideFn fn) noexcept {
    detail::DirectRttPortraitOverrideSlot().store(fn, std::memory_order_release);
}

[[nodiscard]] inline DirectRttPortraitOverrideFn GetDirectRttPortraitOverride() noexcept {
    return detail::DirectRttPortraitOverrideSlot().load(std::memory_order_acquire);
}

inline void SetLastTailFinishedBeforeSwap(bool finished) noexcept {
    detail::LastTailFinishedBeforeSwapFlag().store(finished, std::memory_order_release);
}

inline void SetLastGpuAcquireWaitMs(double waitMs) noexcept {
    detail::LastGpuAcquireWaitMsValue().store(waitMs, std::memory_order_release);
}

inline void SetLastCpuAcquireWaitMs(double waitMs) noexcept {
    detail::LastCpuAcquireWaitMsValue().store(waitMs, std::memory_order_release);
}

using GpuAcquireVsyncCallbackFn = detail::GpuAcquireVsyncCallbackFn;

inline void SetGpuAcquireVsyncCallback(GpuAcquireVsyncCallbackFn fn) noexcept {
    detail::GpuAcquireVsyncCallbackSlot().store(fn, std::memory_order_release);
}

[[nodiscard]] inline GpuAcquireVsyncCallbackFn GetGpuAcquireVsyncCallback() noexcept {
    return detail::GpuAcquireVsyncCallbackSlot().load(std::memory_order_acquire);
}

using PreSwapchainCreateCallbackFn = detail::PreSwapchainCreateCallbackFn;

inline void SetPreSwapchainCreateCallback(PreSwapchainCreateCallbackFn fn) noexcept {
    detail::PreSwapchainCreateCallbackSlot().store(fn, std::memory_order_release);
}

[[nodiscard]] inline PreSwapchainCreateCallbackFn GetPreSwapchainCreateCallback() noexcept {
    return detail::PreSwapchainCreateCallbackSlot().load(std::memory_order_acquire);
}

[[nodiscard]] inline PreSwapchainCreateCallbackFn TakePreSwapchainCreateCallback() noexcept {
    return detail::PreSwapchainCreateCallbackSlot().exchange(nullptr, std::memory_order_acq_rel);
}

#if defined(__SWITCH__)
// Persistent early-boot Deko3D presentation for the Switch loading screen:
// initializes one DkDevice + DkSwapchain on nwindowGetDefault() at launch so
// Device::Create() adopts the exact same swapchain without ever calling
// framebufferClose() / bqDisconnect(), eliminating the 1-frame Horizon OS
// black flash across the loading -> game handoff.
bool EarlyBootStart(uint32_t canvasWidth, uint32_t canvasHeight) noexcept;
uint8_t* EarlyBootBeginFrame(uint32_t* outStrideBytes) noexcept;
void EarlyBootEndFrame() noexcept;
void EarlyBootStop(bool destroyIfUnadopted) noexcept;
[[nodiscard]] bool EarlyBootActive() noexcept;
#else
inline bool EarlyBootStart(uint32_t, uint32_t) noexcept { return false; }
inline uint8_t* EarlyBootBeginFrame(uint32_t*) noexcept { return nullptr; }
inline void EarlyBootEndFrame() noexcept {}
inline void EarlyBootStop(bool) noexcept {}
[[nodiscard]] inline bool EarlyBootActive() noexcept { return false; }
#endif

inline void SetSwapchainImageCount(uint32_t count) noexcept {
    detail::SwapchainImageCountValue().store(count, std::memory_order_release);
}

inline void SetTexturePackDetected(bool detected) noexcept {
    detail::TexturePackDetectedFlag().store(detected, std::memory_order_release);
}

[[nodiscard]] inline bool HasInstalledTexturePack() noexcept {
    return detail::TexturePackDetectedFlag().load(std::memory_order_acquire);
}

inline void SetTexturePackActiveNow(bool active) noexcept {
    detail::TexturePackActiveNowFlag().store(active, std::memory_order_release);
}

[[nodiscard]] inline bool TexturePackActiveNow() noexcept {
    return detail::TexturePackActiveNowFlag().load(std::memory_order_acquire);
}

inline void SetPendingReplacementUploads(bool pending) noexcept {
    detail::PendingReplacementUploadsFlag().store(pending, std::memory_order_release);
}

[[nodiscard]] inline bool HasPendingReplacementUploads() noexcept {
    return detail::PendingReplacementUploadsFlag().load(std::memory_order_acquire);
}

inline void RecordCompletedReplacementUpload() noexcept {
    detail::CompletedReplacementUploadsValue().fetch_add(1U, std::memory_order_release);
}

[[nodiscard]] inline uint64_t CompletedReplacementUploadsCount() noexcept {
    return detail::CompletedReplacementUploadsValue().load(std::memory_order_acquire);
}

inline void SetBootPrepDone(bool done) noexcept {
    detail::BootPrepDoneFlag().store(done, std::memory_order_release);
}

[[nodiscard]] inline bool IsBootPrepDone() noexcept {
    return detail::BootPrepDoneFlag().load(std::memory_order_acquire);
}

inline void RecordHdLateSwap() noexcept {
    if (IsBootPrepDone()) {
        detail::HdLateSwapsValue().fetch_add(1U, std::memory_order_release);
    }
}

[[nodiscard]] inline uint64_t HdLateSwapsCount() noexcept {
    return detail::HdLateSwapsValue().load(std::memory_order_acquire);
}

inline void ResetHdLateSwapsCount() noexcept {
    detail::HdLateSwapsValue().store(0U, std::memory_order_release);
}

// Thread-safe refcounted registry of HD texture-pack replacement hashes
// currently GPU-resident (either pre-uploaded or bound in the live texture
// cache) so title scene prewarmers can skip already-resident textures
// without re-decoding them on area re-entry.
inline void NoteReplacementHashGpuResident(uint64_t hash) noexcept {
    if (hash == 0U) {
        return;
    }
    try {
        auto& state = detail::SharedResidentReplacementHashes();
        std::scoped_lock lock(state.Mutex);
        auto& refs = state.RefCounts[hash];
        if (refs == 0U) {
            state.Count.fetch_add(1U, std::memory_order_release);
        }
        if (refs < UINT32_MAX) {
            ++refs;
        }
    } catch (...) {
    }
}

inline void ReleaseReplacementHashGpuResident(uint64_t hash) noexcept {
    if (hash == 0U) {
        return;
    }
    auto& state = detail::SharedResidentReplacementHashes();
    std::scoped_lock lock(state.Mutex);
    const auto it = state.RefCounts.find(hash);
    if (it == state.RefCounts.end()) {
        return;
    }
    if (it->second > 1U) {
        --it->second;
        return;
    }
    state.RefCounts.erase(it);
    const uint64_t prev = state.Count.load(std::memory_order_relaxed);
    state.Count.store(prev > 0U ? (prev - 1U) : 0U, std::memory_order_release);
}

inline void ClearReplacementHashesGpuResident() noexcept {
    auto& state = detail::SharedResidentReplacementHashes();
    std::scoped_lock lock(state.Mutex);
    state.RefCounts.clear();
    state.Count.store(0U, std::memory_order_release);
}

[[nodiscard]] inline bool IsReplacementHashGpuResident(uint64_t hash) noexcept {
    if (hash == 0U) {
        return false;
    }
    auto& state = detail::SharedResidentReplacementHashes();
    if (state.Count.load(std::memory_order_acquire) == 0U) {
        return false;
    }
    std::scoped_lock lock(state.Mutex);
    return state.RefCounts.find(hash) != state.RefCounts.end();
}

// Starboard-wide Black-Curtain HD Readiness Hold: during blackout/fade
// transitions (and the first 2 frames exiting blackout while HD pack work is
// pending), allows bounded synchronous decode draining and uncapped GPU
// replacement uploads up to kCurtainHdDrainCapMs per transition so frame 1 out
// of the curtain renders 100% HD textures. Active live gameplay keeps this off.
inline constexpr double kCurtainHdDrainCapMs = 200.0;
inline constexpr uint64_t kCurtainHdDrainCapUs = 200'000ULL;

inline void SetCurtainHdDrainActive(bool active) noexcept {
    detail::CurtainHdDrainActiveFlag().store(active, std::memory_order_release);
}

[[nodiscard]] inline bool CurtainHdDrainActive() noexcept {
    return detail::CurtainHdDrainActiveFlag().load(std::memory_order_acquire);
}

inline void ResetCurtainHdDrainBudget(uint64_t capUs = kCurtainHdDrainCapUs) noexcept {
    detail::CurtainHdDrainRemainingUsValue().store(capUs, std::memory_order_release);
}

[[nodiscard]] inline uint64_t CurtainHdDrainRemainingUs() noexcept {
    return detail::CurtainHdDrainRemainingUsValue().load(std::memory_order_acquire);
}

inline uint64_t ConsumeCurtainHdDrainUs(uint64_t elapsedUs) noexcept {
    auto& atom = detail::CurtainHdDrainRemainingUsValue();
    uint64_t cur = atom.load(std::memory_order_acquire);
    while (cur > 0U) {
        const uint64_t next = (elapsedUs >= cur) ? 0U : (cur - elapsedUs);
        if (atom.compare_exchange_weak(cur, next, std::memory_order_acq_rel, std::memory_order_acquire)) {
            return next;
        }
    }
    return 0U;
}

// HD texture pack downscale shift (0 = Full, 1 = Half, 2 = Quarter).
inline void SetTexturePackDownscaleShift(uint8_t shift) noexcept {
    detail::TexturePackDownscaleShiftValue().store(shift > 2U ? 2U : shift, std::memory_order_release);
}

[[nodiscard]] inline uint8_t TexturePackDownscaleShift() noexcept {
    return detail::TexturePackDownscaleShiftValue().load(std::memory_order_acquire);
}

// Title opt-in for async upscaling of static unmipmapped (mipLevels == 1)
// world/background/tileset textures (<= 512x512, capped at 1024x1024).
inline void SetUpscaleUnmipmappedWorldTextures(bool enabled) noexcept {
    detail::UpscaleUnmipmappedWorldTexturesFlag().store(enabled, std::memory_order_release);
}

[[nodiscard]] inline bool UpscaleUnmipmappedWorldTextures() noexcept {
    return detail::UpscaleUnmipmappedWorldTexturesFlag().load(std::memory_order_acquire);
}

// Title opt-in for real-time GPU single-pass xBRZ Freescale upscaling of
// non-UI world textures (16..1024 px, including dynamic atlases and 1.0x pack
// replacements).
inline void SetGpuScaleForceWorldTextures(bool enabled) noexcept {
    detail::GpuScaleForceWorldTexturesFlag().store(enabled, std::memory_order_release);
}

[[nodiscard]] inline bool GpuScaleForceWorldTextures() noexcept {
    return detail::GpuScaleForceWorldTexturesFlag().load(std::memory_order_acquire);
}

// Title opt-in for one-shot static GPU single-pass xBRZ Freescale upscaling of
// large (128..512 px) unreplaced non-font color 2D artwork (e.g. postcards,
// illustrations) without affecting fonts, tiny HUD icons, dynamic textures,
// render targets, or HD pack replacements.
inline void SetGpuScaleForceLargeUnreplaced2d(bool enabled) noexcept {
    detail::GpuScaleForceLargeUnreplaced2dFlag().store(enabled, std::memory_order_release);
}

[[nodiscard]] inline bool GpuScaleForceLargeUnreplaced2d() noexcept {
    return detail::GpuScaleForceLargeUnreplaced2dFlag().load(std::memory_order_acquire);
}

// Live status set by Deko3D when the incremental dirty-tile dynamic atlas path
// is active so the plan predecode worker skips redundant full-atlas decodes.
inline void SetGpuScaleForceDynamicDirtyActive(bool active) noexcept {
    detail::GpuScaleForceDynamicDirtyActiveFlag().store(active, std::memory_order_release);
}

[[nodiscard]] inline bool GpuScaleForceDynamicDirtyActive() noexcept {
    return detail::GpuScaleForceDynamicDirtyActiveFlag().load(std::memory_order_acquire);
}

// Live status set by Deko3D when hardware RGB_ETC2 uploads handle ETC1 / opaque
// ETC1A4 textures directly without needing a CPU RGBA8 predecode.
inline void SetHardwareEtc2PredecodeBypassActive(bool active) noexcept {
    detail::HardwareEtc2PredecodeBypassActiveFlag().store(active, std::memory_order_release);
}

[[nodiscard]] inline bool HardwareEtc2PredecodeBypassActive() noexcept {
    return detail::HardwareEtc2PredecodeBypassActiveFlag().load(std::memory_order_acquire);
}

// Title opt-in default hardware MSAA mode on deko3d (0 = off, 1 = auto
// [4x docked / 2x handheld], 2 = 2x, 4 = 4x). Overridden by config/deko3d_msaa.
inline void SetDefaultDeko3dMsaaMode(uint8_t mode) noexcept {
    detail::DefaultDeko3dMsaaModeValue().store(mode, std::memory_order_release);
}

[[nodiscard]] inline uint8_t DefaultDeko3dMsaaMode() noexcept {
    return detail::DefaultDeko3dMsaaModeValue().load(std::memory_order_acquire);
}

// Live runtime override set by the in-game Settings menu for Hardware MSAA
// (-1 = untouched since boot, -2 = Default [use title DefaultDeko3dMsaaMode],
//  0 = Off, 1 = Auto [4x/2x], 2 = 2x, 4 = 4x, 8 = 8x, 9 = Ultra [8x/4x]).
inline void SetLiveDeko3dMsaaModeOverride(int8_t mode) noexcept {
    detail::LiveDeko3dMsaaModeOverrideValue().store(mode, std::memory_order_release);
}

[[nodiscard]] inline int8_t LiveDeko3dMsaaModeOverride() noexcept {
    return detail::LiveDeko3dMsaaModeOverrideValue().load(std::memory_order_acquire);
}

// Live runtime override set by the in-game Settings menu for 1x Post AA
// (-1 = untouched since boot, -2 = Default [use title shipping default],
//  0 = Off, 1 = FXAA, 2 = SMAA).
inline void SetLiveDeko3dPostAaModeOverride(int8_t mode) noexcept {
    detail::LiveDeko3dPostAaModeOverrideValue().store(mode, std::memory_order_release);
}

[[nodiscard]] inline int8_t LiveDeko3dPostAaModeOverride() noexcept {
    return detail::LiveDeko3dPostAaModeOverrideValue().load(std::memory_order_acquire);
}

// Universal console Display settings (zero-GPU-overhead at default values):
// - DisplayBrightnessPercent: -20..+20 (5% steps, default 0).
// - DisplayColorProfile: 0=Default, 1=Vivid, 2=Warm, 3=Original 3DS.
// - DisplayScreenScalePercent: 92..100 (2% steps, default 100).
inline constexpr uint8_t kDisplayColorProfileDefault = 0U;
inline constexpr uint8_t kDisplayColorProfileVivid = 1U;
inline constexpr uint8_t kDisplayColorProfileWarm = 2U;
inline constexpr uint8_t kDisplayColorProfileOriginal3ds = 3U;

[[nodiscard]] constexpr int8_t ClampDisplayBrightnessPercent(int value) noexcept {
    const int clamped = value < -20 ? -20 : (value > 20 ? 20 : value);
    // Snap to nearest 5% step (-20, -15, -10, -5, 0, +5, +10, +15, +20).
    const int snapped = (clamped >= 0) ? ((clamped + 2) / 5) * 5 : ((clamped - 2) / 5) * 5;
    return static_cast<int8_t>(snapped < -20 ? -20 : (snapped > 20 ? 20 : snapped));
}

[[nodiscard]] constexpr uint8_t ClampDisplayColorProfile(uint8_t profile) noexcept {
    return profile <= kDisplayColorProfileOriginal3ds ? profile : kDisplayColorProfileDefault;
}

[[nodiscard]] constexpr uint8_t ClampDisplayScreenScalePercent(int value) noexcept {
    const int clamped = value < 92 ? 92 : (value > 100 ? 100 : value);
    // Snap to nearest 2% step (92, 94, 96, 98, 100).
    const int snapped = ((clamped + 1) / 2) * 2;
    return static_cast<uint8_t>(snapped < 92 ? 92 : (snapped > 100 ? 100 : snapped));
}

inline void SetDisplayBrightnessPercent(int8_t percent) noexcept {
    detail::DisplayBrightnessPercentValue().store(
        ClampDisplayBrightnessPercent(static_cast<int>(percent)), std::memory_order_release);
}

[[nodiscard]] inline int8_t DisplayBrightnessPercent() noexcept {
    return detail::DisplayBrightnessPercentValue().load(std::memory_order_acquire);
}

inline void SetDisplayColorProfile(uint8_t profile) noexcept {
    detail::DisplayColorProfileValue().store(ClampDisplayColorProfile(profile), std::memory_order_release);
}

[[nodiscard]] inline uint8_t DisplayColorProfile() noexcept {
    return detail::DisplayColorProfileValue().load(std::memory_order_acquire);
}

inline void SetDisplayScreenScalePercent(uint8_t percent) noexcept {
    detail::DisplayScreenScalePercentValue().store(
        ClampDisplayScreenScalePercent(static_cast<int>(percent)), std::memory_order_release);
}

[[nodiscard]] inline uint8_t DisplayScreenScalePercent() noexcept {
    return detail::DisplayScreenScalePercentValue().load(std::memory_order_acquire);
}

// Pure parsers for config/display_brightness, config/color_profile, config/screen_scale.
[[nodiscard]] inline int8_t ParseDisplayBrightnessPercent(std::string_view content) noexcept {
    const size_t newline = content.find_first_of("\r\n");
    if (newline != std::string_view::npos) {
        content = content.substr(0U, newline);
    }
    while (!content.empty() && std::isspace(static_cast<unsigned char>(content.front()))) {
        content.remove_prefix(1U);
    }
    while (!content.empty() &&
           (std::isspace(static_cast<unsigned char>(content.back())) || content.back() == '%')) {
        content.remove_suffix(1U);
    }
    if (content.empty()) {
        return 0;
    }
    int sign = 1;
    if (content.front() == '+') {
        content.remove_prefix(1U);
    } else if (content.front() == '-') {
        sign = -1;
        content.remove_prefix(1U);
    }
    if (content.empty()) {
        return 0;
    }
    int magnitude = 0;
    for (char ch : content) {
        if (ch < '0' || ch > '9') {
            return 0;
        }
        magnitude = magnitude * 10 + (ch - '0');
        if (magnitude > 100) {
            magnitude = 100;
        }
    }
    return ClampDisplayBrightnessPercent(sign * magnitude);
}

[[nodiscard]] inline uint8_t ParseDisplayColorProfile(std::string_view content) noexcept {
    const size_t newline = content.find_first_of("\r\n");
    if (newline != std::string_view::npos) {
        content = content.substr(0U, newline);
    }
    while (!content.empty() && std::isspace(static_cast<unsigned char>(content.front()))) {
        content.remove_prefix(1U);
    }
    while (!content.empty() && std::isspace(static_cast<unsigned char>(content.back()))) {
        content.remove_suffix(1U);
    }
    const auto is = [&](std::string_view name) noexcept {
        if (content.size() != name.size()) return false;
        for (size_t index = 0U; index < name.size(); ++index) {
            if (std::tolower(static_cast<unsigned char>(content[index])) != name[index]) return false;
        }
        return true;
    };
    if (is("vivid") || is("1")) {
        return kDisplayColorProfileVivid;
    }
    if (is("warm") || is("2")) {
        return kDisplayColorProfileWarm;
    }
    if (is("original") || is("original_3ds") || is("original3ds") || is("raw") || is("3")) {
        return kDisplayColorProfileOriginal3ds;
    }
    return kDisplayColorProfileDefault;
}

[[nodiscard]] inline uint8_t ParseDisplayScreenScalePercent(std::string_view content) noexcept {
    const size_t newline = content.find_first_of("\r\n");
    if (newline != std::string_view::npos) {
        content = content.substr(0U, newline);
    }
    while (!content.empty() && std::isspace(static_cast<unsigned char>(content.front()))) {
        content.remove_prefix(1U);
    }
    while (!content.empty() &&
           (std::isspace(static_cast<unsigned char>(content.back())) || content.back() == '%')) {
        content.remove_suffix(1U);
    }
    if (content.empty()) {
        return 100U;
    }
    int value = 0;
    for (char ch : content) {
        if (ch < '0' || ch > '9') {
            return 100U;
        }
        value = value * 10 + (ch - '0');
        if (value > 1000) {
            value = 1000;
        }
    }
    return ClampDisplayScreenScalePercent(value);
}

// Registers (or replaces) title-agnostic sub-tile HD pack compositing rules
// for dynamically rewritten VRAM atlases. Safe to call at startup or RomFS mount.
inline void SetDynamicAtlasSubTileReplacements(std::span<const DynamicAtlasSubTileReplacement> rules) {
    auto& state = detail::SharedDynamicAtlasSubTileState();
    std::lock_guard<std::mutex> lock(state.Mutex);
    state.Rules.assign(rules.begin(), rules.end());
    state.Revision.fetch_add(1U, std::memory_order_release);
}

[[nodiscard]] inline uint64_t DynamicAtlasSubTileReplacementsRevision() noexcept {
    return detail::SharedDynamicAtlasSubTileState().Revision.load(std::memory_order_acquire);
}

inline void CopyDynamicAtlasSubTileReplacements(std::vector<DynamicAtlasSubTileReplacement>& out) {
    auto& state = detail::SharedDynamicAtlasSubTileState();
    std::lock_guard<std::mutex> lock(state.Mutex);
    out = state.Rules;
}

// Pure parser for config/hd_texture_scale and SM3DL_HD_TEXTURE_SCALE:
// "half"/"1" -> 1, "quarter"/"2" -> 2, anything else -> 0 (Full).
[[nodiscard]] inline uint8_t ParseTexturePackDownscaleShift(std::string_view content) noexcept {
    const size_t newline = content.find_first_of("\r\n");
    if (newline != std::string_view::npos) {
        content = content.substr(0U, newline);
    }
    while (!content.empty() && std::isspace(static_cast<unsigned char>(content.front()))) {
        content.remove_prefix(1U);
    }
    while (!content.empty() && std::isspace(static_cast<unsigned char>(content.back()))) {
        content.remove_suffix(1U);
    }
    const auto is = [&](std::string_view name) noexcept {
        if (content.size() != name.size()) return false;
        for (size_t index = 0U; index < name.size(); ++index) {
            if (std::tolower(static_cast<unsigned char>(content[index])) != name[index]) return false;
        }
        return true;
    };
    if (is("half") || is("1")) {
        return 1U;
    }
    if (is("quarter") || is("2")) {
        return 2U;
    }
    return 0U;
}

// Switch SD root directory (e.g. "sdmc:/switch/sm3dl"). Set once at startup
// from StarboardCtr::GetTitleHooks().Identity.SwitchRootDir so the shared
// deko3d backend has zero hardcoded title folder names.
inline void InvalidateConfigDirIndex() noexcept {
    auto& state = detail::SharedConfigDirIndex();
    std::lock_guard<std::mutex> lock(state.Mutex);
    ++state.Generation;
    state.Populated = false;
    state.Valid = false;
    state.RootDir.clear();
    state.Entries.clear();
    state.FileCache.clear();
}

inline void NoteConfigFileChange(std::string_view pathOrName, bool exists,
                                 std::optional<std::string_view> updatedContent = std::nullopt) noexcept {
    try {
        auto& state = detail::SharedConfigDirIndex();
        std::lock_guard<std::mutex> lock(state.Mutex);
        const size_t slash = pathOrName.find_last_of("/\\");
        const std::string_view base =
            (slash == std::string_view::npos) ? pathOrName : pathOrName.substr(slash + 1U);
        if (base.empty()) {
            return;
        }
        ++state.Generation;
        const std::string key(base);
        if (state.Populated && state.Valid) {
            if (exists) {
                state.Entries.emplace(key);
            } else {
                state.Entries.erase(key);
            }
        }
        if (!exists) {
            state.FileCache[key] = ConfigFileSnapshot{ConfigFileState::Absent, {}};
        } else if (updatedContent.has_value() && updatedContent->size() <= kConfigSnapshotMaxCacheBytes) {
            ConfigFileSnapshot snap{};
            snap.State = updatedContent->empty() ? ConfigFileState::Empty : ConfigFileState::Text;
            snap.Content.assign(updatedContent->data(), updatedContent->size());
            state.FileCache[key] = std::move(snap);
        } else {
            state.FileCache.erase(key);
        }
    } catch (...) {
    }
}

inline void SetSwitchRootDir(std::string_view rootDir) {
    if (!rootDir.empty()) {
        detail::MutableSwitchRootDir().assign(rootDir.data(), rootDir.size());
        InvalidateConfigDirIndex();
    }
}

[[nodiscard]] inline std::string_view SwitchRootDir() noexcept {
    return detail::MutableSwitchRootDir();
}

[[nodiscard]] inline std::string SwitchPath(std::string_view rel) {
    const std::string_view root = SwitchRootDir();
    std::string out;
    out.reserve(root.size() + 1U + rel.size());
    out.append(root);
    out.push_back('/');
    out.append(rel);
    return out;
}

namespace detail {
inline void EnsureConfigDirIndexLocked(ConfigDirIndexState& state) {
    const std::string_view root = SwitchRootDir();
    if (state.Populated && state.RootDir == root) {
        return;
    }
    state.Entries.clear();
    state.FileCache.clear();
    ++state.Generation;
    state.RootDir.assign(root.data(), root.size());
    state.Populated = true;
    state.Valid = false;
    const std::string configDir = SwitchPath("config");
#if !defined(_WIN32)
    DIR* dir = ::opendir(configDir.c_str());
    if (dir != nullptr) {
        while (const dirent* ent = ::readdir(dir)) {
            const char* raw = ent->d_name;
            if (raw == nullptr || (raw[0] == '.' && (raw[1] == '\0' || (raw[1] == '.' && raw[2] == '\0')))) {
                continue;
            }
            state.Entries.emplace(raw);
        }
        ::closedir(dir);
        state.Valid = true;
    } else if (errno == ENOENT) {
        state.Valid = true;
    }
#else
    std::error_code ec;
    if (std::filesystem::is_directory(configDir, ec) && !ec) {
        for (std::filesystem::directory_iterator it(configDir, ec), end; !ec && it != end; it.increment(ec)) {
            state.Entries.insert(it->path().filename().string());
        }
        state.Valid = !ec;
    } else if (!ec) {
        state.Valid = true;
    }
#endif
}
} // namespace detail

// Single-scan cached membership check for files under <SwitchRootDir>/config/.
// Eliminates ~50 redundant microSD open-miss IPCs during Deko3D startup while
// falling back conservatively to true if the directory could not be read.
[[nodiscard]] inline bool ConfigFilePresent(std::string_view name) noexcept {
    if (name.starts_with("config/")) {
        name.remove_prefix(7U);
    }
    if (name.empty()) {
        return false;
    }
    try {
        auto& state = detail::SharedConfigDirIndex();
        std::lock_guard<std::mutex> lock(state.Mutex);
        detail::EnsureConfigDirIndexLocked(state);
        return !state.Valid || state.Entries.contains(std::string(name));
    } catch (...) {
        return true;
    }
}

// Single-read cached content snapshot for files under <SwitchRootDir>/config/.
// Small files (<= kConfigSnapshotMaxCacheBytes) are cached in RAM so repeated
// startup reads avoid duplicate microSD opens; larger files read directly
// without caching, and directories or non-regular files return Unreadable.
[[nodiscard]] inline ConfigFileSnapshot ReadConfigFileSnapshot(std::string_view name) noexcept {
    if (name.starts_with("config/")) {
        name.remove_prefix(7U);
    }
    if (name.empty()) {
        return {};
    }
    try {
        std::string filePath;
        std::string rootDir;
        uint64_t generation = 0U;
        const std::string key(name);
        {
            auto& state = detail::SharedConfigDirIndex();
            std::lock_guard<std::mutex> lock(state.Mutex);
            detail::EnsureConfigDirIndexLocked(state);
            if (state.Valid && !state.Entries.contains(key)) {
                return {ConfigFileState::Absent, {}};
            }
            if (const auto it = state.FileCache.find(key); it != state.FileCache.end()) {
                return it->second;
            }
            rootDir = state.RootDir;
            generation = state.Generation;
            filePath = SwitchPath("config/" + key);
        }
        // Disk I/O outside state.Mutex; generation guards cache insertion.
        ConfigFileSnapshot snap{};
        bool cacheable = true;
#if !defined(_WIN32)
        const int fd = ::open(filePath.c_str(), O_RDONLY);
        if (fd < 0) {
            snap.State = (errno == ENOENT) ? ConfigFileState::Absent : ConfigFileState::Unreadable;
        } else {
            struct stat st{};
            if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) {
                snap.State = ConfigFileState::Unreadable;
            } else if (st.st_size == 0) {
                snap.State = ConfigFileState::Empty;
            } else if (static_cast<uint64_t>(st.st_size) > kConfigSnapshotMaxReadBytes) {
                snap.State = ConfigFileState::Unreadable;
                cacheable = false;
            } else {
                const size_t bytes = static_cast<size_t>(st.st_size);
                cacheable = bytes <= kConfigSnapshotMaxCacheBytes;
                snap.Content.resize(bytes);
                size_t offset = 0U;
                bool readOk = true;
                while (offset < bytes) {
                    const ssize_t got = ::read(fd, snap.Content.data() + offset, bytes - offset);
                    if (got > 0) {
                        offset += static_cast<size_t>(got);
                    } else if (got < 0 && errno == EINTR) {
                        continue;
                    } else {
                        readOk = (got == 0 && offset > 0U);
                        break;
                    }
                }
                if (!readOk) {
                    snap.Content.clear();
                    snap.State = ConfigFileState::Unreadable;
                } else {
                    snap.Content.resize(offset);
                    snap.State = offset == 0U ? ConfigFileState::Empty : ConfigFileState::Text;
                }
            }
            ::close(fd);
        }
#else
        std::error_code ec;
        if (!std::filesystem::exists(filePath, ec) && !ec) {
            snap.State = ConfigFileState::Absent;
        } else if (!std::filesystem::is_regular_file(filePath, ec) || ec) {
            snap.State = ConfigFileState::Unreadable;
        } else {
            std::ifstream file(filePath, std::ios::binary | std::ios::ate);
            if (!file) {
                snap.State = ConfigFileState::Unreadable;
            } else {
                const std::streamoff sz = file.tellg();
                if (sz < 0 || static_cast<uint64_t>(sz) > kConfigSnapshotMaxReadBytes) {
                    snap.State = ConfigFileState::Unreadable;
                    cacheable = false;
                } else if (sz == 0) {
                    snap.State = ConfigFileState::Empty;
                } else {
                    const size_t bytes = static_cast<size_t>(sz);
                    cacheable = bytes <= kConfigSnapshotMaxCacheBytes;
                    file.seekg(0, std::ios::beg);
                    snap.Content.resize(bytes);
                    if (!file.read(snap.Content.data(), static_cast<std::streamsize>(bytes))) {
                        snap.Content.clear();
                        snap.State = ConfigFileState::Unreadable;
                    } else {
                        snap.State = ConfigFileState::Text;
                    }
                }
            }
        }
#endif
        if (cacheable) {
            auto& state = detail::SharedConfigDirIndex();
            std::lock_guard<std::mutex> lock(state.Mutex);
            if (state.Populated && state.Generation == generation && state.RootDir == rootDir) {
                state.FileCache.emplace(key, snap);
            }
        }
        return snap;
    } catch (...) {
        return {ConfigFileState::Unreadable, {}};
    }
}

[[nodiscard]] inline std::optional<std::string> ReadConfigFirstLineCached(
    std::string_view name, bool* outReadable = nullptr) noexcept {
    const ConfigFileSnapshot snap = ReadConfigFileSnapshot(name);
    if (outReadable != nullptr) {
        *outReadable = snap.Readable();
    }
    return snap.FirstLine();
}

struct DepthPrepassCensusSnapshot {
    uint64_t Pictures = 0U;
    uint64_t Segments = 0U;
    uint64_t PostStencilSegments = 0U;
    uint64_t PostStencilPrepassDraws = 0U;
    uint64_t EligibleDraws = 0U;
    uint64_t EligibleVertices = 0U;
    uint64_t AfterStencilDraws = 0U;
    uint64_t AfterStencilVertices = 0U;
    uint64_t AlphaTestDraws = 0U;
    uint64_t AlphaTestVertices = 0U;
    uint64_t BlendDraws = 0U;
    uint64_t BlendVertices = 0U;
    uint64_t OtherTargetDraws = 0U;
    uint64_t OtherTargetVertices = 0U;
    uint64_t DiscardInShaderDraws = 0U;
    uint64_t DiscardInShaderVertices = 0U;
    uint64_t NoDepthWriteDraws = 0U;
    uint64_t NoDepthWriteVertices = 0U;
    uint64_t DepthFuncDraws = 0U;
    uint64_t DepthFuncVertices = 0U;
    uint64_t FarPlaneOrTinySkippedDraws = 0U;
    uint64_t FarPlaneOrTinySkippedVertices = 0U;
};

inline void AddDepthPrepassCensus(const DepthPrepassCensusSnapshot& delta) noexcept {
    auto& dst = detail::SharedDepthPrepassCensus();
    dst.Pictures.fetch_add(delta.Pictures, std::memory_order_relaxed);
    dst.Segments.fetch_add(delta.Segments, std::memory_order_relaxed);
    dst.PostStencilSegments.fetch_add(delta.PostStencilSegments, std::memory_order_relaxed);
    dst.PostStencilPrepassDraws.fetch_add(delta.PostStencilPrepassDraws, std::memory_order_relaxed);
    dst.EligibleDraws.fetch_add(delta.EligibleDraws, std::memory_order_relaxed);
    dst.EligibleVertices.fetch_add(delta.EligibleVertices, std::memory_order_relaxed);
    dst.AfterStencilDraws.fetch_add(delta.AfterStencilDraws, std::memory_order_relaxed);
    dst.AfterStencilVertices.fetch_add(delta.AfterStencilVertices, std::memory_order_relaxed);
    dst.AlphaTestDraws.fetch_add(delta.AlphaTestDraws, std::memory_order_relaxed);
    dst.AlphaTestVertices.fetch_add(delta.AlphaTestVertices, std::memory_order_relaxed);
    dst.BlendDraws.fetch_add(delta.BlendDraws, std::memory_order_relaxed);
    dst.BlendVertices.fetch_add(delta.BlendVertices, std::memory_order_relaxed);
    dst.OtherTargetDraws.fetch_add(delta.OtherTargetDraws, std::memory_order_relaxed);
    dst.OtherTargetVertices.fetch_add(delta.OtherTargetVertices, std::memory_order_relaxed);
    dst.DiscardInShaderDraws.fetch_add(delta.DiscardInShaderDraws, std::memory_order_relaxed);
    dst.DiscardInShaderVertices.fetch_add(delta.DiscardInShaderVertices, std::memory_order_relaxed);
    dst.NoDepthWriteDraws.fetch_add(delta.NoDepthWriteDraws, std::memory_order_relaxed);
    dst.NoDepthWriteVertices.fetch_add(delta.NoDepthWriteVertices, std::memory_order_relaxed);
    dst.DepthFuncDraws.fetch_add(delta.DepthFuncDraws, std::memory_order_relaxed);
    dst.DepthFuncVertices.fetch_add(delta.DepthFuncVertices, std::memory_order_relaxed);
    dst.FarPlaneOrTinySkippedDraws.fetch_add(delta.FarPlaneOrTinySkippedDraws, std::memory_order_relaxed);
    dst.FarPlaneOrTinySkippedVertices.fetch_add(delta.FarPlaneOrTinySkippedVertices, std::memory_order_relaxed);
}

[[nodiscard]] inline DepthPrepassCensusSnapshot ReadDepthPrepassCensus() noexcept {
    const auto& src = detail::SharedDepthPrepassCensus();
    return {
        src.Pictures.load(std::memory_order_relaxed),
        src.Segments.load(std::memory_order_relaxed),
        src.PostStencilSegments.load(std::memory_order_relaxed),
        src.PostStencilPrepassDraws.load(std::memory_order_relaxed),
        src.EligibleDraws.load(std::memory_order_relaxed),
        src.EligibleVertices.load(std::memory_order_relaxed),
        src.AfterStencilDraws.load(std::memory_order_relaxed),
        src.AfterStencilVertices.load(std::memory_order_relaxed),
        src.AlphaTestDraws.load(std::memory_order_relaxed),
        src.AlphaTestVertices.load(std::memory_order_relaxed),
        src.BlendDraws.load(std::memory_order_relaxed),
        src.BlendVertices.load(std::memory_order_relaxed),
        src.OtherTargetDraws.load(std::memory_order_relaxed),
        src.OtherTargetVertices.load(std::memory_order_relaxed),
        src.DiscardInShaderDraws.load(std::memory_order_relaxed),
        src.DiscardInShaderVertices.load(std::memory_order_relaxed),
        src.NoDepthWriteDraws.load(std::memory_order_relaxed),
        src.NoDepthWriteVertices.load(std::memory_order_relaxed),
        src.DepthFuncDraws.load(std::memory_order_relaxed),
        src.DepthFuncVertices.load(std::memory_order_relaxed),
        src.FarPlaneOrTinySkippedDraws.load(std::memory_order_relaxed),
        src.FarPlaneOrTinySkippedVertices.load(std::memory_order_relaxed),
    };
}
} // namespace Deko3d

// Pure: the selection rule for the content of config/renderer (first line,
// surrounding blanks ignored, case-insensitive). Unit-tested on the host.
// Since 2026-12-08 20:00 (B56, the owner's choice) deko3d is the default: only
// "opengl" or "gl" selects OpenGL; "deko3d", an empty file or anything else
// selects deko3d (a missing file too: Deko3dRendererSelected).
inline bool Deko3dRendererConfigSelects(std::string_view content) {
    const size_t newline = content.find_first_of("\r\n");
    if (newline != std::string_view::npos) {
        content = content.substr(0, newline);
    }
    while (!content.empty() && std::isspace(static_cast<unsigned char>(content.front()))) {
        content.remove_prefix(1);
    }
    while (!content.empty() && std::isspace(static_cast<unsigned char>(content.back()))) {
        content.remove_suffix(1);
    }
    const auto is = [&](std::string_view name) {
        if (content.size() != name.size()) return false;
        for (size_t index = 0; index < name.size(); ++index) {
            if (std::tolower(static_cast<unsigned char>(content[index])) != name[index]) return false;
        }
        return true;
    };
    return !is("opengl") && !is("gl");
}

// Async rewind snapshot thumbnail target geometry (pure, host-tested).
inline constexpr uint32_t kDeko3dAsyncThumbWidth = 240U;
inline constexpr uint32_t kDeko3dAsyncThumbHeight = 135U;
inline constexpr uint32_t kDeko3dAsyncThumbRgbaBytes =
    kDeko3dAsyncThumbWidth * kDeko3dAsyncThumbHeight * 4U;

[[nodiscard]] constexpr uint32_t Deko3dAsyncThumbStagingBytes(uint32_t alignment) noexcept {
    const uint32_t align = alignment == 0U ? 4096U : alignment;
    return (kDeko3dAsyncThumbRgbaBytes + align - 1U) & ~(align - 1U);
}

// Build tag written at the top of logs/deko3d.txt: tells which NRO a log
// came from (a p3 log and a p5 log looked alike, 24/10).
inline constexpr const char* kDeko3dBuildTag = "p8a";

// Presented frames logged in logs/deko3d.txt: the first, then 60, 300 and
// 1800 (the PICA counters go with 300 and every 1800), then every 3600.
[[nodiscard]] constexpr bool Deko3dFrameLogDue(unsigned long long frame) noexcept {
    return frame == 1U || frame == 60U || frame == 300U || frame == 1800U || (frame != 0U && frame % 3600U == 0U);
}
[[nodiscard]] constexpr bool Deko3dPicaLogDue(unsigned long long frame) noexcept {
    return frame == 300U || (frame != 0U && frame % 1800U == 0U);
}

// True on the Switch when config/renderer selects deko3d (read once, at the
// first call). Always false on other platforms.
bool Deko3dRendererSelected();

// The deko3d GfxRenderingAPI (Switch only; nullptr elsewhere).
GfxRenderingAPI* CreateDeko3dRenderingApi();

// Draws ImGui's draw data on the deko3d window (FPS counter, windows), in
// renderer order: called on the render thread with a copy of the frame's
// data. Does nothing without an initialized deko3d backend.
void Deko3dRenderImGuiDrawData(const ImDrawData* data);

// Thread-safe custom RGBA8 texture registration for ImGui (e.g. Mii Picker
// portrait atlas). Call from any thread; actual GPU upload happens on the
// render thread at the start of the next ImGui draw. Returns 0 on non-Switch.
uint32_t Deko3dRegisterImGuiRgba8Texture(uint32_t existingKey,
                                         const uint8_t* rgba8,
                                         uint32_t width,
                                         uint32_t height);
uint32_t Deko3dRegisterImGuiRgba8TextureMove(uint32_t existingKey,
                                             std::vector<uint8_t>&& rgba8,
                                             uint32_t width,
                                             uint32_t height);
void Deko3dUnregisterImGuiTexture(uint32_t key);
// Lock-free GPU readiness query for a key returned by
// Deko3dRegisterImGuiRgba8Texture[Move]. Returns true iff the texture has
// finished uploading and has a live GPU descriptor handle for this frame.
[[nodiscard]] bool Deko3dIsImGuiTextureReady(uint32_t key) noexcept;

// Live deko3d swapchain dimensions (updated on Init and docked/handheld
// OnResize). Lock-free so the game thread's window/ImGui queries stay in sync
// with live dock transitions when SDL has no native window (mNoWindow).
bool Deko3dWindowDimensions(uint32_t* width, uint32_t* height) noexcept;

// The "dkperf ..." line of logs/perf.txt (the deko3d counterpart of glperf,
// tools/sm3dl/compare_backends.py): GPU time per presented frame since the
// last call, from timestamps at the start and the end of each frame. Empty
// without a deko3d device.
std::string Deko3dPerfReport(unsigned long long hostFrames);

// GPU busy time of one presented frame (the acquire wait left out), for the
// pacing governor and dynamic resolution, which on GL get it from
// NativeGpuFrameTimer. Render thread: Deko3dTagFrame before the frame's
// present names its kind and render-thread cost; Deko3dTakeGpuFrame returns
// the measured frames, oldest first, once their fence passed (two frames
// later). Nothing elsewhere or without a deko3d device.
struct Deko3dGpuFrame {
    uint8_t Kind = 0;
    // How the frame was drawn (the caller's tag; 1 = with the depth-only pass).
    uint8_t Variant = 0;
    // True when GPU work had not finished before dkQueuePresentImage and total
    // busy+idle span exceeded the light-frame filter (late_scene_frames).
    bool TailLate = false;
    // True whenever the armed early-tail fence had not signaled before swap
    // without a compositor display-release acquire stall (raw early_tail_late),
    // even if busy span was 11-15.4 ms (e.g. late GPU kickoff or CPU/prepass delay).
    bool RawTailMissedSwap = false;
    double Milliseconds = 0.0;
    double CpuMilliseconds = 0.0;
};
void Deko3dTagFrame(uint8_t kind, double cpuMilliseconds, uint8_t variant = 0);

// Render-thread CPU time of the last swap (FinishRender) and of its parts, for
// logs/spikes.txt (p6o: the swap took 12.7 ms in the frames that missed a
// refresh while fence, acquire and present were short). Zero elsewhere.
struct Deko3dSwapTimes {
    float FinishMs = 0.0F;  // the whole FinishRender
    float FenceMs = 0.0F;   // waiting for the frame in flight (BeginFrame)
    float SubmitMs = 0.0F;  // the frame's last submit (dkQueueSubmitCommands + flush)
    float PresentMs = 0.0F; // dkQueuePresentImage
    // Before the window acquire: wait for the present thread (the previous
    // frame's nwindowQueueBuffer), the acquire itself and how long that
    // nwindowQueueBuffer took (p6v: render_wait spikes).
    float WaitPresentMs = 0.0F;
    float AcquireMs = 0.0F;
    float QueueBufferMs = 0.0F;
};
Deko3dSwapTimes Deko3dLastSwapTimes();

// True when the most recent presented deko3d frame's early-tail fence had
// already signaled on the GPU before dkQueuePresentImage was issued (lock-free).
[[nodiscard]] inline bool Deko3dLastTailFinishedBeforeSwap() noexcept {
    return Deko3d::detail::LastTailFinishedBeforeSwapFlag().load(std::memory_order_acquire);
}

// Most recent GPU-side swapchain acquire fence wait in milliseconds (early-tail
// frames only, 0.0 when no GPU acquire stall occurred or early-tail is off).
[[nodiscard]] inline double Deko3dLastGpuAcquireWaitMs() noexcept {
    return Deko3d::detail::LastGpuAcquireWaitMsValue().load(std::memory_order_acquire);
}

// Most recent CPU-side dkQueueAcquireImage blocking wait in milliseconds.
// Healthy 2-deep GPU pipelining reports ~0.2 ms CPU wait even when the async
// GPU acquire fence waits 2-10 ms, so backlog draining watches this signal.
[[nodiscard]] inline double Deko3dLastCpuAcquireWaitMs() noexcept {
    return Deko3d::detail::LastCpuAcquireWaitMsValue().load(std::memory_order_acquire);
}

// Active deko3d swapchain image count (2-4; default 3). Lock-free.
[[nodiscard]] inline uint32_t Deko3dSwapchainImageCount() noexcept {
    return Deko3d::detail::SwapchainImageCountValue().load(std::memory_order_acquire);
}

// Solid opaque fullscreen blackout hint (non-blended or >=99% opacity fade
// covers). Lets deko3d skip wasted Bloom + Half-Res AO passes on black frames.
inline void SetDeko3dOpaqueBlackoutActive(bool active) noexcept {
    Deko3d::detail::OpaqueBlackoutActiveFlag().store(active, std::memory_order_relaxed);
}
[[nodiscard]] inline bool Deko3dOpaqueBlackoutActive() noexcept {
    return Deko3d::detail::OpaqueBlackoutActiveFlag().load(std::memory_order_relaxed);
}

// config/deko3d_cutout_prepass active flag. When enabled, the draw planner
// retains canonical fragment GLSL sources for alpha-tested depth-writing
// cutout candidates even on warm DKSH pack hits so deko3d can derive and
// cache the AlphaOnlyDiscard pass-1 stage.
inline void SetDeko3dCutoutPrepassActive(bool active) noexcept {
    Deko3d::detail::CutoutPrepassActiveFlag().store(active, std::memory_order_release);
}
[[nodiscard]] inline bool Deko3dCutoutPrepassActive() noexcept {
    return Deko3d::detail::CutoutPrepassActiveFlag().load(std::memory_order_acquire);
}

// config/grass (mod, off without the file): grass sources and placements on
// the Switch from the Graphics JSON the game hands at start (the product
// preset, sm3dl_product_graphics.inc). p7a: CPU side only, logged to
// logs/deko3d.txt; nothing is drawn yet.
void Deko3dConfigureGrass(std::string_view graphicsJson);
bool Deko3dTakeGpuFrame(Deko3dGpuFrame& frame);

#if defined(__SWITCH__)
// Cold-boot acceleration (Switch only):
//   - BeginPrefetchShaderPack() starts reading deko3d[-fast].pack on a
//     background worker thread early in main() so ShaderStore::Init() consumes
//     the bytes immediately without blocking InitWindow().
//   - ShutdownPrefetchShaderPack() joins any unclaimed prefetch thread on exit.
//   - BeginEarlyTexturePackInit() starts HD texture pack indexing & boot
//     prewarm in main() (~2 s earlier, overlapping plugin/context setup).
void Deko3dBeginPrefetchShaderPack() noexcept;
void Deko3dShutdownPrefetchShaderPack() noexcept;
void Deko3dBeginEarlyTexturePackInit() noexcept;
#else
inline void Deko3dBeginPrefetchShaderPack() noexcept {}
inline void Deko3dShutdownPrefetchShaderPack() noexcept {}
inline void Deko3dBeginEarlyTexturePackInit() noexcept {}
#endif
} // namespace Fast
