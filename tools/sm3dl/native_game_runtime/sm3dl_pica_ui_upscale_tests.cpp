// Host unit tests for built-in 2D UI & artwork upscaling (pica_ui_upscale.h).
#include "fast/sm3dl/pica_ui_upscale.h"

#include <cmath>
#include <chrono>
#include <cstdio>
#include <thread>
#include <cstdlib>
#include <vector>

namespace {

int gFailures = 0;

void Check(bool condition, const char* message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        ++gFailures;
    }
}

std::vector<uint8_t> MakeRgba(uint32_t w, uint32_t h, uint8_t r, uint8_t g, uint8_t b, uint8_t a) {
    std::vector<uint8_t> data(static_cast<size_t>(w) * h * 4U);
    for (size_t i = 0; i < static_cast<size_t>(w) * h; ++i) {
        data[i * 4U + 0U] = r;
        data[i * 4U + 1U] = g;
        data[i * 4U + 2U] = b;
        data[i * 4U + 3U] = a;
    }
    return data;
}

} // namespace

int main() {
    using namespace Fast::Sm3dl;

    // 1. Scale factor selection: mipmapped 3D textures and tiny/huge textures stay 1x.
    Check(PicaUiUpscaleFactor(64U, 64U, 4U) == 1U, "mipmapped texture stays 1x");
    Check(PicaUiUpscaleFactor(8U, 8U, 1U) == 1U, "8x8 fade strip stays 1x");
    Check(PicaUiUpscaleFactor(8U, 64U, 1U) == 1U, "8x64 wipe strip stays 1x");
    Check(PicaUiUpscaleFactor(1024U, 512U, 1U) == 1U, "oversized texture stays 1x");
    Check(PicaUiUpscaleFactor(16U, 16U, 1U) == 4U, "16x16 icon upscales 4x");
    Check(PicaUiUpscaleFactor(64U, 64U, 1U) == 4U, "64x64 HUD icon upscales 4x");
    Check(PicaUiUpscaleFactor(64U, 128U, 1U) == 4U, "64x128 sheet upscales 4x");
    Check(PicaUiUpscaleFactor(128U, 128U, 1U) == 4U, "128x128 sheet upscales 4x");
    Check(PicaUiUpscaleFactor(256U, 128U, 1U) == 2U, "256x128 UI/logo atlas upscales 2x");
    Check(PicaUiUpscaleFactor(256U, 256U, 1U) == 2U, "256x256 font atlas upscales 2x");
    Check(PicaUiUpscaleFactor(512U, 256U, 1U) == 2U, "512x256 postcard upscales 2x");

    // 2. Flat color preservation (zero drift, exact RGB/A).
    {
        const auto src = MakeRgba(16U, 16U, 240U, 180U, 40U, 255U);
        PicaUiUpscaleResult out;
        Check(UpscalePicaUiRgba8(src, 16U, 16U, 4U, false, false, out), "flat 4x upscale succeeds");
        Check(out.Width == 64U && out.Height == 64U && out.Rgba8.size() == 64U * 64U * 4U, "flat 4x dimensions");
        bool exact = true;
        for (size_t i = 0; i < 64U * 64U; ++i) {
            if (out.Rgba8[i * 4U + 0U] != 240U || out.Rgba8[i * 4U + 1U] != 180U ||
                out.Rgba8[i * 4U + 2U] != 40U || out.Rgba8[i * 4U + 3U] != 255U) {
                exact = false;
                break;
            }
        }
        Check(exact, "flat opaque texture preserved exactly");
    }

    // 3. Premultiplied alpha halo safety: bright yellow sprite over transparent black (0,0,0,0)
    // must NEVER pull dark gray/black into translucent edge pixels or adjacent bleed texels.
    {
        auto src = MakeRgba(16U, 16U, 0U, 0U, 0U, 0U);
        for (uint32_t y = 4U; y < 12U; ++y) {
            for (uint32_t x = 4U; x < 12U; ++x) {
                const size_t i = (static_cast<size_t>(y) * 16U + x) * 4U;
                src[i + 0U] = 255U;
                src[i + 1U] = 220U;
                src[i + 2U] = 32U;
                src[i + 3U] = 255U;
            }
        }
        PicaUiUpscaleResult out;
        Check(UpscalePicaUiRgba8(src, 16U, 16U, 2U, false, false, out), "alpha-border 2x upscale succeeds");
        bool noDarkFringe = true;
        int visibleCount = 0;
        int bledZeroAlphaCount = 0;
        for (size_t i = 0; i < 32U * 32U; ++i) {
            const uint8_t r = out.Rgba8[i * 4U + 0U];
            const uint8_t g = out.Rgba8[i * 4U + 1U];
            const uint8_t b = out.Rgba8[i * 4U + 2U];
            const uint8_t a = out.Rgba8[i * 4U + 3U];
            if (a > 0U) {
                ++visibleCount;
                if (r < 250U || g < 215U || b < 28U || b > 36U) {
                    noDarkFringe = false;
                    break;
                }
            } else if (r > 240U && g > 200U) {
                ++bledZeroAlphaCount;
            }
        }
        Check(noDarkFringe && visibleCount >= 16U * 16U, "no dark fringe on premultiplied sprite edges");
        Check(bledZeroAlphaCount > 0, "adjacent alpha=0 border texels receive RGB bleed for bilinear safety");
    }

    // 4. Centered UV symmetry: symmetric sprite centered in [4..11] stays centered in [8..23] (2x).
    {
        auto src = MakeRgba(16U, 16U, 0U, 0U, 0U, 0U);
        for (uint32_t y = 4U; y < 12U; ++y) {
            for (uint32_t x = 4U; x < 12U; ++x) {
                const size_t i = (static_cast<size_t>(y) * 16U + x) * 4U;
                src[i + 0U] = 255U;
                src[i + 1U] = 255U;
                src[i + 2U] = 255U;
                src[i + 3U] = 255U;
            }
        }
        PicaUiUpscaleResult out;
        Check(UpscalePicaUiRgba8(src, 16U, 16U, 2U, false, false, out), "centered symmetry 2x succeeds");
        bool symmetric = true;
        for (uint32_t y = 0U; y < 32U && symmetric; ++y) {
            for (uint32_t x = 0U; x < 32U; ++x) {
                const uint8_t a1 = out.Rgba8[(static_cast<size_t>(y) * 32U + x) * 4U + 3U];
                const uint8_t a2 = out.Rgba8[(static_cast<size_t>(y) * 32U + (31U - x)) * 4U + 3U];
                const uint8_t a3 = out.Rgba8[(static_cast<size_t>(31U - y) * 32U + x) * 4U + 3U];
                if (a1 != a2 || a1 != a3) {
                    symmetric = false;
                    break;
                }
            }
        }
        Check(symmetric, "centered sub-pixel evaluation preserves exact horizontal and vertical symmetry");
    }

    // 5. Diagonal 45-degree edge reconstruction: diagonal step stays smooth without jagged corner overhang.
    {
        auto src = MakeRgba(16U, 16U, 20U, 20U, 20U, 255U);
        for (uint32_t y = 0U; y < 16U; ++y) {
            for (uint32_t x = 0U; x <= y; ++x) {
                const size_t i = (static_cast<size_t>(y) * 16U + x) * 4U;
                src[i + 0U] = 240U;
                src[i + 1U] = 240U;
                src[i + 2U] = 240U;
            }
        }
        PicaUiUpscaleResult out;
        Check(UpscalePicaUiRgba8(src, 16U, 16U, 2U, false, false, out), "diagonal 2x succeeds");
        // At source corner (8, 8) (white), its upper-right quadrant (17, 16) sits
        // on the 45-degree boundary facing black neighbors (9, 8) and (8, 7):
        // edge-directed blending must pull it smoothly toward the midpoint (<200)
        // while keeping the lower-left interior quadrant (16, 17) bright (>225).
        const uint8_t cornerOut = out.Rgba8[(16U * 32U + 17U) * 4U];
        const uint8_t interiorOut = out.Rgba8[(17U * 32U + 16U) * 4U];
        Check(cornerOut < 205U && cornerOut > 70U && interiorOut > 225U,
              "45-degree diagonal corner smooths along edge while keeping interior crisp");
    }

    // 6. Setting parser checks.
    Check(ParsePicaUiUpscaleSetting("1\n", false) == true, "parse 1");
    Check(ParsePicaUiUpscaleSetting("0\n", true) == false, "parse 0");
    Check(ParsePicaUiUpscaleSetting("  \n", true) == true, "parse blank fallback");

    // 7. Async background worker: RGBA8 queue, deduplication, ready/take, encoded decode, and failed state.
    {
        PicaUiUpscaleWorker worker;
        const auto src = MakeRgba(16U, 16U, 40U, 120U, 220U, 255U);
        const PicaUiUpscaleKey k1{0x1122334455667788ULL, 16U, 16U, 2U, 0U};
        Check(worker.State(k1) == PicaUiUpscaleState::Missing, "worker starts missing");
        Check(worker.QueueRgba8(k1, src), "worker accepts new RGBA8 job");
        Check(!worker.QueueRgba8(k1, src), "worker deduplicates pending/ready job");
        const auto waitReady = [&](const PicaUiUpscaleKey& key) {
            for (int i = 0; i < 400; ++i) {
                const auto st = worker.State(key);
                if (st == PicaUiUpscaleState::Ready || st == PicaUiUpscaleState::Failed) {
                    return st;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            return worker.State(key);
        };
        Check(waitReady(k1) == PicaUiUpscaleState::Ready, "worker completes RGBA8 job asynchronously");
        Check(worker.PeekReadyBytes(k1) == 32U * 32U * 4U, "PeekReadyBytes reports exact upscaled byte count");
        PicaUiUpscaleResult res;
        Check(worker.TakeReady(k1, res) && res.Width == 32U && res.Height == 32U && res.Scale == 2U,
              "TakeReady returns upscaled image");
        Check(worker.State(k1) == PicaUiUpscaleState::Missing, "taken entry is removed from ready cache");

        // Encoded path with custom decoder callback.
        const PicaUiUpscaleKey k2{0x9988776655443322ULL, 16U, 16U, 2U, 3U};
        const std::vector<uint8_t> encodedStub{1U, 2U, 3U, 4U};
        const auto okDecoder = +[](uint8_t fmt, uint32_t w, uint32_t h, std::span<const uint8_t> bytes,
                                   std::vector<uint8_t>& outRgba8) -> bool {
            if (fmt != 12U || bytes.size() != 4U) return false;
            outRgba8 = MakeRgba(w, h, 200U, 100U, 50U, 255U);
            return true;
        };
        Check(worker.QueueEncoded(k2, 12U, encodedStub, okDecoder), "worker accepts encoded job");
        Check(waitReady(k2) == PicaUiUpscaleState::Ready, "worker decodes and upscales encoded job");
        PicaUiUpscaleResult res2;
        Check(worker.TakeReady(k2, res2) && res2.Width == 32U && res2.Height == 32U,
              "TakeReady returns decoded+upscaled image");

        // Failed decode is remembered as Failed so render thread does not retry every frame.
        const PicaUiUpscaleKey kFail{0xDEADBEEFULL, 16U, 16U, 2U, 0U};
        const auto failDecoder = +[](uint8_t, uint32_t, uint32_t, std::span<const uint8_t>,
                                     std::vector<uint8_t>&) -> bool { return false; };
        Check(worker.QueueEncoded(kFail, 12U, encodedStub, failDecoder), "worker accepts failing encoded job");
        Check(waitReady(kFail) == PicaUiUpscaleState::Failed, "failed decode transitions to Failed");
        Check(!worker.QueueEncoded(kFail, 12U, encodedStub, failDecoder), "failed key is not re-queued");
        worker.Clear();
        Check(worker.State(kFail) == PicaUiUpscaleState::Missing, "Clear resets failed keys");
    }

    if (gFailures != 0) {
        std::fprintf(stderr, "sm3dl_pica_ui_upscale_tests: %d failure(s)\n", gFailures);
        return 1;
    }
    std::puts("sm3dl_pica_ui_upscale_tests: ok");
    return 0;
}
