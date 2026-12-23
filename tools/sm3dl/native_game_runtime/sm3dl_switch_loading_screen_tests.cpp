#include "sm3dl_switch_loading_screen.h"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace {

void Require(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "sm3dl_switch_loading_screen_tests: FAIL: " << message << '\n';
        std::exit(1);
    }
}

uint32_t CountNonBackgroundPixels(const std::vector<uint8_t>& buffer, uint32_t width, uint32_t height,
                                  uint32_t strideBytes, uint32_t x0, uint32_t y0, uint32_t x1,
                                  uint32_t y1) {
    uint32_t count = 0U;
    const uint32_t clampedX1 = std::min(width, x1);
    const uint32_t clampedY1 = std::min(height, y1);
    for (uint32_t y = y0; y < clampedY1; ++y) {
        const uint8_t* row = buffer.data() + static_cast<size_t>(y) * strideBytes;
        for (uint32_t x = x0; x < clampedX1; ++x) {
            const uint8_t* px = row + static_cast<size_t>(x) * 4U;
            if (px[0] != Sm3dlNativeGame::kLoadingBgR8 ||
                px[1] != Sm3dlNativeGame::kLoadingBgG8 ||
                px[2] != Sm3dlNativeGame::kLoadingBgB8) {
                ++count;
            }
        }
    }
    return count;
}

void TestStageTableAndMonotonicProgress() {
    using namespace Sm3dlNativeGame;
    const char* orderedStages[] = {
        "startup",
        "loading_title_plugin",
        "reading_game_files",
        "manifest_loaded",
        "process_image_mounted",
        "host_create_context",
        "host_base_services",
        "host_resources",
        "host_control_deck",
        "host_support_services",
        "host_window",
        "host_gamepads",
        "host_audio",
        "host_context_initialized",
        "opengl_renderer_initialized",
        "ui_runtime_initialized",
        "guest_callbacks_initialized",
        "audio_runtime_initialized",
        "initial_guest_dispatch",
        "initial_guest_wait",
        "runtime_loop",
        "runtime_running",
        "preparation_done",
    };

    float prevFraction = 0.0F;
    for (const char* key : orderedStages) {
        const LoadingStageInfo info = DescribeLoadingStage(key);
        Require(info.Label != nullptr && info.Label[0] != '\0', "stage label is empty");
        Require(info.Fraction >= prevFraction && info.Fraction <= 1.0F,
                "ordered stages must have monotonic progress fractions");
        prevFraction = info.Fraction;
    }
    Require(prevFraction == 1.0F, "final preparation_done stage must reach 1.0");

    const LoadingStageInfo unknown = DescribeLoadingStage("not_a_real_stage");
    Require(unknown.Label != nullptr && unknown.Label[0] != '\0',
            "unknown stage key must still produce a fallback label");

    auto& screen = SwitchLoadingScreen::Instance();
    screen.ResetForTest();
    screen.SetStage("manifest_loaded", "ExHeader verified");
    const auto s1 = screen.Snapshot();
    Require(s1.StageKey == "manifest_loaded", "stage key updated");
    Require(s1.Label == "Loading the game image", "stage label matches manifest_loaded");
    Require(s1.Detail == "ExHeader verified", "stage detail stored");

    // Out-of-order earlier stage must not move the progress bar backwards.
    screen.SetStage("startup");
    const auto s2 = screen.Snapshot();
    Require(s2.Fraction >= s1.Fraction, "progress bar moved backwards on earlier stage");

    screen.SetProgress(0.85F, "Initialising game engine (1.2 s)");
    const auto s3 = screen.Snapshot();
    Require(std::fabs(s3.Fraction - 0.85F) < 1e-5F, "SetProgress advances fraction");
    Require(s3.Detail == "Initialising game engine (1.2 s)", "SetProgress updates detail");

    screen.SetProgress(0.30F);
    Require(std::fabs(screen.Snapshot().Fraction - 0.85F) < 1e-5F,
            "SetProgress does not move backwards");
}

void TestSoftwareRenderingAndAnimation(const std::string& optionalTtfPath) {
    using namespace Sm3dlNativeGame;
    constexpr uint32_t kWidth = 1280U;
    constexpr uint32_t kHeight = 720U;
    // Use padded stride (like Tegra 256-byte row alignment) to verify stride handling.
    constexpr uint32_t kStride = ((kWidth * 4U + 255U) / 256U) * 256U;
    std::vector<uint8_t> frameA(static_cast<size_t>(kStride) * kHeight, 0U);
    std::vector<uint8_t> frameB(static_cast<size_t>(kStride) * kHeight, 0U);

    LoadingScreenSoftwareRenderer renderer;
    Require(!renderer.UsingTtfFont(), "starts with built-in 8x8 bitmap fallback");
    Require(renderer.FontSource() == "bitmap8x8", "fallback font source label");

    // Reject corrupt/tiny TTF payloads safely without crashing.
    Require(!renderer.LoadTtfFromMemory({1, 2, 3, 4}, "bad"), "rejects tiny TTF payload");
    Require(!renderer.LoadTtfFromMemory(std::vector<uint8_t>(64, 0xFF), "corrupt"),
            "rejects corrupt TTF payload");
    Require(!renderer.UsingTtfFont(), "remains on fallback after rejected TTF");

    if (!optionalTtfPath.empty()) {
        Require(renderer.LoadTtfFromFile(optionalTtfPath), "loads real TTF via imstb_truetype.h");
        Require(renderer.UsingTtfFont(), "TTF font active after LoadTtfFromFile");
    }

    LoadingScreenSnapshot snapLow;
    snapLow.StageKey = "reading_game_files";
    snapLow.Label = "Reading the game files";
    snapLow.Detail = "Checking manifest";
    snapLow.Fraction = 0.12F;
    snapLow.ElapsedSeconds = 0.0;
    renderer.RenderRgba8888(frameA.data(), kWidth, kHeight, kStride, snapLow);

    // Corner pixel (top-left) must match dark slate background with alpha 255.
    Require(frameA[0] == kLoadingBgR8 && frameA[1] == kLoadingBgG8 &&
                frameA[2] == kLoadingBgB8 && frameA[3] == 255U,
            "top-left pixel has expected background RGBA");

    // Title + detail text region around center must have drawn pixels.
    const uint32_t textPixels = CountNonBackgroundPixels(
        frameA, kWidth, kHeight, kStride, 280U, 290U, 1000U, 375U);
    Require(textPixels > 200U, "center text region must contain rendered glyphs");

    // Progress bar region around y = 388 must grow when fraction increases.
    const uint32_t barLowPixels = CountNonBackgroundPixels(
        frameA, kWidth, kHeight, kStride, 340U, 382U, 940U, 404U);

    // Bottom-right spinner region must contain rendered dots.
    const uint32_t spinnerPixelsA = CountNonBackgroundPixels(
        frameA, kWidth, kHeight, kStride, 1180U, 620U, 1270U, 710U);
    Require(spinnerPixelsA > 100U, "bottom-right spinner region must contain icon pixels");

    // Advancing time rotates the spinner and changes the rendered frame hash.
    LoadingScreenSnapshot snapLater = snapLow;
    snapLater.ElapsedSeconds = 0.375;
    renderer.RenderRgba8888(frameB.data(), kWidth, kHeight, kStride, snapLater);
    const uint64_t hashA = LoadingScreenSoftwareRenderer::HashRgba8888(
        frameA.data(), kWidth, kHeight, kStride);
    const uint64_t hashB = LoadingScreenSoftwareRenderer::HashRgba8888(
        frameB.data(), kWidth, kHeight, kStride);
    Require(hashA != 0U && hashB != 0U && hashA != hashB,
            "rotating spinner must produce distinct frame hashes over time");

    // Advancing progress increases filled bar pixel luminance/coverage.
    LoadingScreenSnapshot snapHigh = snapLow;
    snapHigh.StageKey = "initial_guest_wait";
    snapHigh.Label = "Waiting for the first frame";
    snapHigh.Fraction = 0.88F;
    renderer.RenderRgba8888(frameB.data(), kWidth, kHeight, kStride, snapHigh);
    const uint32_t barHighPixels = CountNonBackgroundPixels(
        frameB, kWidth, kHeight, kStride, 340U, 382U, 940U, 404U);
    Require(barLowPixels > 1000U && barHighPixels >= barLowPixels,
            "progress bar must be drawn");

    // Check specifically that fill-coloured pixels increase between 12% and 88%.
    auto countFillPixels = [&](const std::vector<uint8_t>& buf) {
        uint32_t n = 0U;
        for (uint32_t y = 386U; y < 400U; ++y) {
            const uint8_t* row = buf.data() + static_cast<size_t>(y) * kStride;
            for (uint32_t x = 350U; x < 930U; ++x) {
                const uint8_t* px = row + static_cast<size_t>(x) * 4U;
                if (px[2] > 180U && px[1] > 120U) ++n;
            }
        }
        return n;
    };
    const uint32_t fillLow = countFillPixels(frameA);
    const uint32_t fillHigh = countFillPixels(frameB);
    Require(fillHigh > fillLow * 4U,
            "progress bar fill pixels must grow substantially from 12% to 88%");
}

void TestConcurrentStageUpdatesAndSnapshots() {
    using namespace Sm3dlNativeGame;
    auto& screen = SwitchLoadingScreen::Instance();
    screen.ResetForTest();

    std::atomic<bool> done{false};
    std::thread reader([&] {
        LoadingScreenSoftwareRenderer renderer;
        constexpr uint32_t kW = 320U;
        constexpr uint32_t kH = 180U;
        std::vector<uint8_t> pixels(static_cast<size_t>(kW) * kH * 4U, 0U);
        float lastSeen = 0.0F;
        for (int i = 0; i < 60 && !done.load(std::memory_order_acquire); ++i) {
            const auto snap = screen.Snapshot();
            Require(snap.Fraction >= lastSeen, "concurrent snapshot progress stayed monotonic");
            lastSeen = snap.Fraction;
            renderer.RenderRgba8888(pixels.data(), kW, kH, kW * 4U, snap);
        }
    });

    const char* stages[] = {
        "reading_game_files", "manifest_loaded", "process_image_mounted",
        "host_create_context", "host_window", "opengl_renderer_initialized",
        "initial_guest_dispatch", "initial_guest_wait", "runtime_loop",
    };
    for (int round = 0; round < 20; ++round) {
        for (const char* stage : stages) {
            screen.SetStage(stage, "Concurrent update");
        }
        screen.SetProgress(0.92F, "Preparing shaders");
    }
    done.store(true, std::memory_order_release);
    reader.join();

    // StopAndClose must be idempotent even when Start() was never active.
    StopSwitchLoadingScreenFramebuffer();
    StopSwitchLoadingScreenFramebuffer();
    Require(!screen.FramebufferActive(), "framebuffer remains inactive after StopAndClose");
}

void TestNoticeWrappingAndRendering(const std::string& ttfPath) {
    using namespace Sm3dlNativeGame;
    Require(!IsSwitchAppletMode(), "IsSwitchAppletMode must be false on host");

    const auto wrapped = WrapNoticeText(
        "This port needs full memory and cannot run from the Album.\n\n"
        "Hold R while starting any installed game, or check sdmc:/switch/sm3dl/game/sm3dl_native_process_manifest.json.",
        32U, 5U);
    Require(!wrapped.empty() && wrapped.size() <= 5U, "wrapped notice lines stay within maxLines");
    for (const auto& line : wrapped) {
        Require(line.size() <= 32U, "every wrapped notice line fits within maxCharsPerLine");
    }
    Require(wrapped.back().size() >= 3U &&
                wrapped.back().substr(wrapped.back().size() - 3U) == "...",
            "overflowing notice text ends with ellipsis");

    LoadingScreenSoftwareRenderer renderer;
    if (!ttfPath.empty()) {
        Require(renderer.LoadTtfFromFile(ttfPath), "notice test TTF should load");
    }
    constexpr uint32_t kWidth = 1280U;
    constexpr uint32_t kHeight = 720U;
    constexpr uint32_t kStride = kWidth * 4U;
    std::vector<uint8_t> frameA(static_cast<size_t>(kStride) * kHeight, 0U);
    std::vector<uint8_t> frameB(static_cast<size_t>(kStride) * kHeight, 0U);

    renderer.RenderNoticeRgba8888(
        frameA.data(), kWidth, kHeight, kStride,
        "Full memory mode required",
        "Hold R while starting any installed game to open the Homebrew Menu in title override mode.",
        "Press + or B to return to the Homebrew Menu");
    renderer.RenderNoticeRgba8888(
        frameB.data(), kWidth, kHeight, kStride,
        "Could not start",
        "Missing game files in sdmc:/switch/sm3dl/. Copy the entire out/sd/switch folder.",
        "Press + or B to return to the Homebrew Menu");

    const uint64_t hashA = LoadingScreenSoftwareRenderer::HashRgba8888(
        frameA.data(), kWidth, kHeight, kStride);
    const uint64_t hashB = LoadingScreenSoftwareRenderer::HashRgba8888(
        frameB.data(), kWidth, kHeight, kStride);
    Require(hashA != 0U && hashB != 0U && hashA != hashB,
            "distinct notice messages must produce distinct rendered frames");
    const uint32_t cardPixels = CountNonBackgroundPixels(
        frameA, kWidth, kHeight, kStride, 200U, 150U, 1080U, 570U);
    Require(cardPixels > 100000U, "notice card and text must be drawn visibly");
}

} // namespace

int main() {
    TestStageTableAndMonotonicProgress();
    TestSoftwareRenderingAndAnimation("");
    TestNoticeWrappingAndRendering("");

    const char* ttfCandidates[] = {
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf",
    };
    bool testedTtf = false;
    for (const char* candidate : ttfCandidates) {
        if (std::filesystem::is_regular_file(candidate)) {
            TestSoftwareRenderingAndAnimation(candidate);
            TestNoticeWrappingAndRendering(candidate);
            testedTtf = true;
            break;
        }
    }

    TestConcurrentStageUpdatesAndSnapshots();

    // In-memory boot timeline recording (shared across host init and window stages).
    {
        using namespace Sm3dlNativeGame;
        ResetBootTimelineForTest();
        Require(SnapshotBootTimeline().empty(), "reset boot timeline starts empty");
        (void)RecordBootTimelineStage("manifest_loaded");
        (void)RecordBootTimelineStage("host_create_context");
        (void)RecordBootTimelineStage("host_window");
        (void)RecordBootTimelineStage("host_audio");
        const std::string firstSnap = SnapshotBootTimeline();
        Require(firstSnap.find(" manifest_loaded:") != std::string::npos &&
                    firstSnap.find(" host_create_context:") != std::string::npos &&
                    firstSnap.find(" host_window:") != std::string::npos &&
                    firstSnap.find(" host_audio:") != std::string::npos,
                "boot timeline records main and host-init sub-stages");
        // Duplicate stages are ignored (first timestamp kept).
        (void)RecordBootTimelineStage("host_window");
        Require(SnapshotBootTimeline() == firstSnap,
                "boot timeline deduplicates repeated stage keys");
        // Empty stage is ignored.
        (void)RecordBootTimelineStage("");
        Require(SnapshotBootTimeline() == firstSnap,
                "boot timeline ignores empty stage keys");
    }

    std::cout << "sm3dl_switch_loading_screen_tests: ok (ttf="
              << (testedTtf ? "tested" : "fallback-only") << ")\n";
    return 0;
}
