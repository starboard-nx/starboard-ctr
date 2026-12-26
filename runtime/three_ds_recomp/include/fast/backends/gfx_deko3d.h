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
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>
#if !defined(_WIN32)
#include <dirent.h>
#endif

struct ImDrawData;

namespace Fast {
class GfxRenderingAPI;

namespace Deko3d {
namespace detail {
inline std::string& MutableSwitchRootDir() {
    static std::string root = "sdmc:/switch/sm3dl";
    return root;
}
struct ConfigDirIndexState {
    std::mutex Mutex;
    std::string RootDir;
    bool Populated = false;
    bool Valid = false;
    std::unordered_set<std::string> Entries;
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
inline std::atomic<bool>& GpuScaleForceDynamicDirtyActiveFlag() noexcept {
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

// Live status set by Deko3D when the incremental dirty-tile dynamic atlas path
// is active so the plan predecode worker skips redundant full-atlas decodes.
inline void SetGpuScaleForceDynamicDirtyActive(bool active) noexcept {
    detail::GpuScaleForceDynamicDirtyActiveFlag().store(active, std::memory_order_release);
}

[[nodiscard]] inline bool GpuScaleForceDynamicDirtyActive() noexcept {
    return detail::GpuScaleForceDynamicDirtyActiveFlag().load(std::memory_order_acquire);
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
    state.Populated = false;
    state.Valid = false;
    state.RootDir.clear();
    state.Entries.clear();
}

inline void NoteConfigFileChange(std::string_view pathOrName, bool exists) noexcept {
    try {
        auto& state = detail::SharedConfigDirIndex();
        std::lock_guard<std::mutex> lock(state.Mutex);
        if (!state.Populated || !state.Valid) {
            return;
        }
        const size_t slash = pathOrName.find_last_of("/\\");
        const std::string_view base =
            (slash == std::string_view::npos) ? pathOrName : pathOrName.substr(slash + 1U);
        if (base.empty()) {
            return;
        }
        if (exists) {
            state.Entries.emplace(base.data(), base.size());
        } else {
            state.Entries.erase(std::string(base));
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
        const std::string_view root = SwitchRootDir();
        if (!state.Populated || state.RootDir != root) {
            state.Entries.clear();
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
        return !state.Valid || state.Entries.contains(std::string(name));
    } catch (...) {
        return true;
    }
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
    // True when GPU work had not finished before dkQueuePresentImage (early_tail_late).
    bool TailLate = false;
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
