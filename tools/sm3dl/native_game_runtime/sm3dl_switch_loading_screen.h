#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_set>
#include <thread>
#include <vector>

#if defined(__SWITCH__)
#include <switch.h>
#endif

namespace Sm3dlNativeGame {

// Shared palette and layout constants used by both the pre-renderer CPU
// framebuffer loading screen and the post-renderer ImGui phase so the handoff
// has no visual seam.
inline constexpr uint8_t kLoadingBgR8 = 14U;
inline constexpr uint8_t kLoadingBgG8 = 18U;
inline constexpr uint8_t kLoadingBgB8 = 26U;

inline constexpr float kLoadingBgR = static_cast<float>(kLoadingBgR8) / 255.0F;
inline constexpr float kLoadingBgG = static_cast<float>(kLoadingBgG8) / 255.0F;
inline constexpr float kLoadingBgB = static_cast<float>(kLoadingBgB8) / 255.0F;

inline constexpr uint8_t kLoadingTitleR8 = 238U;
inline constexpr uint8_t kLoadingTitleG8 = 242U;
inline constexpr uint8_t kLoadingTitleB8 = 248U;

inline constexpr uint8_t kLoadingDetailR8 = 154U;
inline constexpr uint8_t kLoadingDetailG8 = 168U;
inline constexpr uint8_t kLoadingDetailB8 = 190U;

inline constexpr uint8_t kLoadingTrackR8 = 36U;
inline constexpr uint8_t kLoadingTrackG8 = 45U;
inline constexpr uint8_t kLoadingTrackB8 = 61U;

inline constexpr uint8_t kLoadingTrackBorderR8 = 54U;
inline constexpr uint8_t kLoadingTrackBorderG8 = 68U;
inline constexpr uint8_t kLoadingTrackBorderB8 = 92U;

inline constexpr uint8_t kLoadingFillR8 = 90U;
inline constexpr uint8_t kLoadingFillG8 = 169U;
inline constexpr uint8_t kLoadingFillB8 = 255U;

inline constexpr uint8_t kLoadingFillTipR8 = 166U;
inline constexpr uint8_t kLoadingFillTipG8 = 212U;
inline constexpr uint8_t kLoadingFillTipB8 = 255U;

inline constexpr uint32_t kLoadingSpinnerDotCount = 8U;

struct LoadingStageInfo {
    const char* Key = "";
    const char* Label = "Starting up";
    float Fraction = 0.04F;
};

// Maps a boot stage key (WriteSwitchBootStage / RecordSwitchHostInitStage) to
// its plain-English description and monotonic progress fraction in [0, 1].
// Unknown keys return a sensible fallback without failing.
[[nodiscard]] LoadingStageInfo DescribeLoadingStage(std::string_view stageKey) noexcept;

struct LoadingScreenSnapshot {
    std::string StageKey = "startup";
    std::string Label = "Starting up";
    std::string Detail;
    float Fraction = 0.04F;
    double ElapsedSeconds = 0.0;
    bool FramebufferActive = false;
};

struct LoadingSpinnerDot {
    float CenterX = 0.0F;
    float CenterY = 0.0F;
    float Radius = 3.0F;
    uint8_t R = 220U;
    uint8_t G = 232U;
    uint8_t B = 248U;
    uint8_t A = 255U;
};

struct LoadingSpinnerBounds {
    uint32_t MinX = 0U;
    uint32_t MinY = 0U;
    uint32_t MaxX = 0U;
    uint32_t MaxY = 0U;
};

// Computes the 8 dots of the bottom-right rotating ring icon at the given
// surface dimensions and elapsed time (seconds). Shared between the CPU
// framebuffer renderer and the ImGui renderer.
void ComputeLoadingSpinnerDots(uint32_t width, uint32_t height, double elapsedSeconds,
                               LoadingSpinnerDot outDots[kLoadingSpinnerDotCount]) noexcept;

// Computes the tight pixel bounding box [MinX, MaxX) x [MinY, MaxY) covering
// all rotating spinner dots at any elapsed time for incremental dirty-rect
// repaints at 60 Hz.
[[nodiscard]] LoadingSpinnerBounds ComputeLoadingSpinnerBounds(uint32_t width,
                                                               uint32_t height) noexcept;

// Pure CPU RGBA8888 renderer for the loading screen. Used by the Switch libnx
// framebuffer thread and directly tested on the host (with and without TTF).
class LoadingScreenSoftwareRenderer {
  public:
    LoadingScreenSoftwareRenderer();
    ~LoadingScreenSoftwareRenderer();

    LoadingScreenSoftwareRenderer(const LoadingScreenSoftwareRenderer&) = delete;
    LoadingScreenSoftwareRenderer& operator=(const LoadingScreenSoftwareRenderer&) = delete;

    // Loads a TrueType font from memory (e.g. Horizon shared font or
    // config/menu_font.ttf). Returns false and keeps the built-in 8x8 fallback
    // if the data is empty or invalid.
    bool LoadTtfFromMemory(std::vector<uint8_t> ttfBytes, std::string sourceLabel);

    // Loads a TrueType font file from disk. Returns false on missing/invalid file.
    bool LoadTtfFromFile(const std::string& path);

    // On Switch, loads the console shared font (unless config/menu_system_font
    // starts with '0') and falls back to config/menu_font.ttf, then the built-in
    // 8x8 bitmap font. On desktop, keeps the built-in fallback unless a file is
    // loaded explicitly.
    void LoadPlatformFont();

    [[nodiscard]] bool UsingTtfFont() const noexcept;
    [[nodiscard]] const std::string& FontSource() const noexcept { return mFontSource; }

    // Frees raw TTF bytes and baked glyph caches once the loading screen closes.
    void ReleaseFontResources() noexcept;

    // Renders a full RGBA8888 frame (little-endian R,G,B,A bytes) into `pixels`.
    // `strideBytes` must be >= width * 4.
    void RenderRgba8888(uint8_t* pixels, uint32_t width, uint32_t height, uint32_t strideBytes,
                        const LoadingScreenSnapshot& snapshot);

    // Incremental RGBA8888 render for smooth 60 Hz animation over multi-buffered
    // framebuffers. Performs a full render whenever `pixels` has not yet been
    // painted for the current static state (stage/label/detail/fraction/font/size)
    // and repaints only the small bottom-right spinner dirty rect otherwise.
    // Returns true when the incremental spinner-only fast path was used.
    bool RenderRgba8888Incremental(uint8_t* pixels, uint32_t width, uint32_t height,
                                   uint32_t strideBytes, const LoadingScreenSnapshot& snapshot);

    // Clears the per-buffer incremental paint cache.
    void InvalidateIncrementalCache() noexcept;

    // Renders a clean centered notice card (used on Switch for applet-mode
    // warnings or startup errors before the GPU renderer is active).
    void RenderNoticeRgba8888(uint8_t* pixels, uint32_t width, uint32_t height, uint32_t strideBytes,
                              std::string_view title, std::string_view body,
                              std::string_view footer);

    // Fast FNV-1a 64-bit hash over visible pixel rows (useful for tests).
    [[nodiscard]] static uint64_t HashRgba8888(const uint8_t* pixels, uint32_t width,
                                               uint32_t height, uint32_t strideBytes) noexcept;

  private:
    struct Impl;
    Impl* mImpl = nullptr;
    std::string mFontSource = "bitmap8x8";
};

// Word-wraps notice body text into bounded lines so long paths or exception
// messages stay readable inside the 1280x720 notice card.
[[nodiscard]] std::vector<std::string> WrapNoticeText(std::string_view text,
                                                      size_t maxCharsPerLine,
                                                      size_t maxLines = 8U);

// Returns true on Nintendo Switch when launched in low-memory applet mode
// (e.g. via Album) instead of title override / application mode. Always false
// on desktop hosts.
[[nodiscard]] bool IsSwitchAppletMode() noexcept;

// Displays a centered notice on the Switch linear framebuffer (closing any
// active loading screen thread first). When `waitForDismiss` is true, waits
// for +, B, A, or HOME exit before closing the framebuffer. No-op on host.
bool ShowSwitchStartupNotice(std::string_view title, std::string_view body,
                             std::string_view footer, bool waitForDismiss = true);

// Process-wide loading screen controller.
// On Switch, Start() acquires a linear libnx Framebuffer on nwindowGetDefault()
// and animates smoothly at 60 fps (using dirty-rect spinner repaints) on a
// dedicated thread until StopAndClose() releases the framebuffer right before
// the GPU renderer creates its swapchain.
// After StopAndClose(), SetStage()/Snapshot() keep tracking stages and elapsed
// time so the ImGui loading and preparation frames continue seamlessly.
class SwitchLoadingScreen {
  public:
    using Clock = std::chrono::steady_clock;

    static SwitchLoadingScreen& Instance() noexcept;

    // Starts the Switch CPU framebuffer loading screen thread (no-op on host).
    // Safe to call once at startup; returns true if the framebuffer started.
    bool Start();

    // Stops the background thread and calls framebufferClose() (idempotent).
    // Safe to call even if Start() was never called or already closed.
    void StopAndClose() noexcept;

    // Updates the current startup stage from a boot stage key. Progress is
    // monotonic so out-of-order sub-stages never move the bar backwards.
    void SetStage(std::string_view stageKey, std::string_view detail = {});

    // Advances the progress bar monotonically within a long stage (such as the
    // initial guest wait) without changing the active stage key.
    void SetProgress(float fraction, std::string_view detail = {});

    // Resets state (intended for unit tests and test harnesses).
    void ResetForTest();

    [[nodiscard]] LoadingScreenSnapshot Snapshot() const;
    [[nodiscard]] bool FramebufferActive() const noexcept;
    [[nodiscard]] uint64_t FramesPresented() const noexcept {
        return mFramesPresented.load(std::memory_order_acquire);
    }
    [[nodiscard]] uint64_t LastFrameHash() const noexcept {
        return mLastFrameHash.load(std::memory_order_acquire);
    }
    [[nodiscard]] uint64_t DistinctFrameHashes() const noexcept {
        return mDistinctFrameHashes.load(std::memory_order_acquire);
    }
    [[nodiscard]] std::string FontSource() const;

  private:
    SwitchLoadingScreen() = default;
    ~SwitchLoadingScreen();

    SwitchLoadingScreen(const SwitchLoadingScreen&) = delete;
    SwitchLoadingScreen& operator=(const SwitchLoadingScreen&) = delete;

#if defined(__SWITCH__)
    void RenderThreadMain();
#endif

    mutable std::mutex mMutex;
    std::condition_variable mWakeCv;
    Clock::time_point mStartTime = Clock::now();
    std::string mStageKey = "startup";
    std::string mLabel = "Starting up";
    std::string mDetail;
    std::string mFontSource = "bitmap8x8";
    float mFraction = 0.04F;
    uint64_t mStateGeneration = 0U;
    bool mStopRequested = false;
    std::atomic<bool> mFramebufferActive{false};
    std::atomic<uint64_t> mFramesPresented{0U};
    std::atomic<uint64_t> mLastFrameHash{0U};
    std::atomic<uint64_t> mDistinctFrameHashes{0U};

#if defined(__SWITCH__)
    Framebuffer mFramebuffer{};
    bool mFramebufferInitialized = false;
    bool mUsingEarlyDeko3d = false;
    std::thread mRenderThread;
    LoadingScreenSoftwareRenderer mRenderer;
#endif
};

// Convenience hook called right before renderer swapchain creation.
void StopSwitchLoadingScreenFramebuffer() noexcept;

// Process-wide in-memory boot stage timeline (zero SD writes). Appends
// " <stage>:<ms>" on the first occurrence of each stage so boot-status.txt
// captures exact sub-stage timings (including host-init sub-stages) for free.
uint64_t RecordBootTimelineStage(std::string_view stage);
[[nodiscard]] std::string SnapshotBootTimeline();
void ResetBootTimelineForTest();

#if defined(__SWITCH__)
// Reads sdmc:/switch/<slug>/version.txt at most once per process, falling back
// to `fallbackVersion` when missing or empty.
[[nodiscard]] std::string ReadCachedSwitchAppVersion(std::string_view fallbackVersion = {});

// Process-wide single-scan index of sdmc:/switch/<slug>/config/ filenames so
// main(), window setup, demo host, and settings menu share one directory scan
// instead of scanning config/ three times during cold boot.
[[nodiscard]] bool SwitchBootConfigFilePresent(std::string_view name);
[[nodiscard]] std::optional<std::string> ReadSwitchBootConfigFirstLine(
    std::string_view name, bool* outReadable = nullptr);
void NoteSwitchBootConfigFileChange(std::string_view path, bool exists);
void InvalidateSwitchBootConfigDirIndex();

// Process-wide single-scan index of top-level entries in sdmc:/switch/<slug>/
// seeded from main()'s initial directory scan so subsequent checks (cheats/,
// cheats.txt, resources.o2r) avoid redundant microSD open-miss IPCs.
void SeedSwitchBootRootEntries(std::unordered_set<std::string> entries, bool valid = true);
[[nodiscard]] bool SwitchBootRootEntryPresent(std::string_view name);

// Serializes libnx pl:u shared-font initialization/query calls between the
// pre-window loading screen thread and the settings menu font preload worker.
[[nodiscard]] std::mutex& SwitchSharedFontServiceMutex() noexcept;
#endif

// RAII guard guaranteeing the framebuffer thread is stopped and closed on any
// early return or thrown exception.
class SwitchLoadingScreenScope {
  public:
    SwitchLoadingScreenScope() = default;
    ~SwitchLoadingScreenScope() { StopSwitchLoadingScreenFramebuffer(); }

    SwitchLoadingScreenScope(const SwitchLoadingScreenScope&) = delete;
    SwitchLoadingScreenScope& operator=(const SwitchLoadingScreenScope&) = delete;
};

} // namespace Sm3dlNativeGame
