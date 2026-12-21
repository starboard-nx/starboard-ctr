#pragma once

// deko3d rendering backend (Switch): selected at run time by
// sdmc:/switch/sm3dl/config/renderer containing "deko3d". Without the file
// (or with "gl") the OpenGL/Mesa backend stays in use, unchanged.
// docs/DEKO3D_PROGRESSO.md has the design and the package status.

#include <atomic>
#include <cctype>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

struct ImDrawData;

namespace Fast {
class GfxRenderingAPI;

namespace Deko3d {
namespace detail {
inline std::string& MutableSwitchRootDir() {
    static std::string root = "sdmc:/switch/sm3dl";
    return root;
}
inline std::atomic<bool>& TexturePackDetectedFlag() noexcept {
    static std::atomic<bool> detected{false};
    return detected;
}
inline std::atomic<uint8_t>& TexturePackDownscaleShiftValue() noexcept {
    static std::atomic<uint8_t> shift{0U};
    return shift;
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
inline std::atomic<uint32_t>& SwapchainImageCountValue() noexcept {
    static std::atomic<uint32_t> count{3U};
    return count;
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

inline void SetSwapchainImageCount(uint32_t count) noexcept {
    detail::SwapchainImageCountValue().store(count, std::memory_order_release);
}

inline void SetTexturePackDetected(bool detected) noexcept {
    detail::TexturePackDetectedFlag().store(detected, std::memory_order_release);
}

[[nodiscard]] inline bool HasInstalledTexturePack() noexcept {
    return detail::TexturePackDetectedFlag().load(std::memory_order_acquire);
}

// HD texture pack downscale shift (0 = Full, 1 = Half, 2 = Quarter).
inline void SetTexturePackDownscaleShift(uint8_t shift) noexcept {
    detail::TexturePackDownscaleShiftValue().store(shift > 2U ? 2U : shift, std::memory_order_release);
}

[[nodiscard]] inline uint8_t TexturePackDownscaleShift() noexcept {
    return detail::TexturePackDownscaleShiftValue().load(std::memory_order_acquire);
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
inline void SetSwitchRootDir(std::string_view rootDir) {
    if (!rootDir.empty()) {
        detail::MutableSwitchRootDir().assign(rootDir.data(), rootDir.size());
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
