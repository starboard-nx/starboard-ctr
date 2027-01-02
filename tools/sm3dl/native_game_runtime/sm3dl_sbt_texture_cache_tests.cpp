#include "sm3dl/renderer/sbt_texture_cache.h"
#include "bcn.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <utime.h>
#endif

namespace {

int gFailures = 0;

void Require(bool condition, const char* message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        ++gFailures;
    }
}

double ComputeRgbPsnr(const std::vector<uint8_t>& origRgba, const std::vector<uint32_t>& decBgra,
                      uint32_t width, uint32_t height, bool ignoreTransparent = false) {
    double mse = 0.0;
    uint64_t count = 0U;
    const size_t n = static_cast<size_t>(width) * static_cast<size_t>(height);
    for (size_t i = 0U; i < n; ++i) {
        const uint8_t a = origRgba[i * 4U + 3U];
        if (ignoreTransparent && a == 0U) {
            continue;
        }
        const uint32_t px = decBgra[i];
        const int db = static_cast<int>(origRgba[i * 4U + 2U]) - static_cast<int>((px >> 0U) & 0xFFU);
        const int dg = static_cast<int>(origRgba[i * 4U + 1U]) - static_cast<int>((px >> 8U) & 0xFFU);
        const int dr = static_cast<int>(origRgba[i * 4U + 0U]) - static_cast<int>((px >> 16U) & 0xFFU);
        mse += static_cast<double>(dr * dr + dg * dg + db * db);
        count += 3U;
    }
    if (count == 0U || mse <= 0.0) {
        return 99.0;
    }
    mse /= static_cast<double>(count);
    return 10.0 * std::log10((255.0 * 255.0) / mse);
}

double ComputeAlphaPsnr(const std::vector<uint8_t>& origRgba, const std::vector<uint32_t>& decBgra,
                        uint32_t width, uint32_t height) {
    double mse = 0.0;
    const size_t n = static_cast<size_t>(width) * static_cast<size_t>(height);
    for (size_t i = 0U; i < n; ++i) {
        const uint32_t px = decBgra[i];
        const int da = static_cast<int>(origRgba[i * 4U + 3U]) - static_cast<int>((px >> 24U) & 0xFFU);
        mse += static_cast<double>(da * da);
    }
    if (n == 0U || mse <= 0.0) {
        return 99.0;
    }
    mse /= static_cast<double>(n);
    return 10.0 * std::log10((255.0 * 255.0) / mse);
}

void FillPseudoRandomRgba(std::vector<uint8_t>& rgba, uint32_t width, uint32_t height, bool withAlpha,
                          uint32_t seed) {
    rgba.resize(static_cast<size_t>(width) * height * 4U);
    uint32_t s = seed;
    auto nextByte = [&]() -> uint8_t {
        s = s * 1664525U + 1013904223U;
        return static_cast<uint8_t>((s >> 24U) & 0xFFU);
    };
    for (uint32_t y = 0U; y < height; ++y) {
        for (uint32_t x = 0U; x < width; ++x) {
            const size_t off = (static_cast<size_t>(y) * width + x) * 4U;
            // Smooth base + local noise to mimic textured 3D surfaces.
            const uint32_t gx = (x * 255U) / std::max<uint32_t>(1U, width - 1U);
            const uint32_t gy = (y * 255U) / std::max<uint32_t>(1U, height - 1U);
            rgba[off + 0U] = static_cast<uint8_t>((gx * 3U + nextByte()) / 4U);
            rgba[off + 1U] = static_cast<uint8_t>((gy * 3U + nextByte()) / 4U);
            rgba[off + 2U] = static_cast<uint8_t>(((255U - gx) * 3U + nextByte()) / 4U);
            rgba[off + 3U] = withAlpha ? nextByte() : 255U;
        }
    }
}

void TestBc1QualityAndParity() {
    using namespace Sm3dl::Renderer;

    // 1. Solid color block: exact 565 round-trip, c0 == c1, indices == 0.
    {
        std::vector<uint8_t> solid(16U * 16U * 4U);
        for (size_t i = 0U; i < 16U * 16U; ++i) {
            solid[i * 4U + 0U] = 132U;
            solid[i * 4U + 1U] = 200U;
            solid[i * 4U + 2U] = 44U;
            solid[i * 4U + 3U] = 255U;
        }
        Require(!Rgba8HasNonOpaqueAlphaScalar(solid.data(), 16U, 16U), "solid opaque scalar opacity check");
        Require(!Rgba8HasNonOpaqueAlphaNeon(solid.data(), 16U, 16U), "solid opaque neon opacity check");
        std::vector<uint8_t> encNeon, encScalar;
        Require(EncodeRgba8ToBc1(solid.data(), 16U, 16U, encNeon), "BC1 solid encode neon");
        Require(EncodeRgba8ToBc1Scalar(solid.data(), 16U, 16U, encScalar), "BC1 solid encode scalar");
        Require(encNeon == encScalar, "BC1 solid NEON vs scalar bit parity");
        Require(encNeon.size() == 16U * 8U, "BC1 solid output byte size");
        Require(encNeon[0] == encNeon[2] && encNeon[1] == encNeon[3] && encNeon[4] == 0U && encNeon[5] == 0U &&
                    encNeon[6] == 0U && encNeon[7] == 0U,
                "BC1 solid constant-block fast path emits c0==c1 and 0 indices");
        std::vector<uint32_t> dec(16U * 16U);
        Require(decode_bc1(encNeon.data(), 16, 16, dec.data()) == 1, "texture2ddecoder decode_bc1 solid");
        Require(ComputeRgbPsnr(solid, dec, 16U, 16U) >= 42.0, "BC1 solid PSNR >= 42 dB");
    }

    // 2. Smooth gradient + opposing diagonal correlations (negative RG, GB, RB covariance).
    {
        constexpr uint32_t kW = 64U;
        constexpr uint32_t kH = 64U;
        std::vector<uint8_t> grad(kW * kH * 4U);
        for (uint32_t y = 0U; y < kH; ++y) {
            for (uint32_t x = 0U; x < kW; ++x) {
                const size_t off = (static_cast<size_t>(y) * kW + x) * 4U;
                const uint8_t u = static_cast<uint8_t>((x * 255U) / (kW - 1U));
                const uint8_t v = static_cast<uint8_t>((y * 255U) / (kH - 1U));
                if (y < 16U) {
                    // Positive RG/GB correlation
                    grad[off + 0U] = u;
                    grad[off + 1U] = u;
                    grad[off + 2U] = v;
                } else if (y < 32U) {
                    // Negative RG correlation
                    grad[off + 0U] = static_cast<uint8_t>(255U - u);
                    grad[off + 1U] = u;
                    grad[off + 2U] = u;
                } else if (y < 48U) {
                    // Constant G, negative RB correlation
                    grad[off + 0U] = u;
                    grad[off + 1U] = 128U;
                    grad[off + 2U] = static_cast<uint8_t>(255U - u);
                } else {
                    // Mixed 2D gradient
                    grad[off + 0U] = u;
                    grad[off + 1U] = v;
                    grad[off + 2U] = static_cast<uint8_t>((u + 255U - v) / 2U);
                }
                grad[off + 3U] = 255U;
            }
        }
        std::vector<uint8_t> encNeon, encScalar;
        Require(EncodeRgba8ToBc1(grad.data(), kW, kH, encNeon), "BC1 gradient encode neon");
        Require(EncodeRgba8ToBc1Scalar(grad.data(), kW, kH, encScalar), "BC1 gradient encode scalar");
        Require(encNeon == encScalar, "BC1 gradient NEON vs scalar bit parity");
        std::vector<uint32_t> dec(kW * kH);
        Require(decode_bc1(encNeon.data(), kW, kH, dec.data()) == 1, "texture2ddecoder decode_bc1 gradient");
        const double psnr = ComputeRgbPsnr(grad, dec, kW, kH);
        Require(psnr >= 36.0, "BC1 gradient PSNR >= 36 dB");
    }

    // 3. Random textured blocks + 2x2 and 1x1 mip tails: strict bit parity + decode_bc1 verification.
    {
        for (const auto [w, h] : std::array<std::pair<uint32_t, uint32_t>, 4>{{{32U, 32U}, {4U, 4U}, {2U, 2U}, {1U, 1U}}}) {
            std::vector<uint8_t> img;
            FillPseudoRandomRgba(img, w, h, false, 0x12345678U ^ (w * 31U + h));
            std::vector<uint8_t> encNeon, encScalar;
            Require(EncodeRgba8ToBc1(img.data(), w, h, encNeon), "BC1 mip/tail encode neon");
            Require(EncodeRgba8ToBc1Scalar(img.data(), w, h, encScalar), "BC1 mip/tail encode scalar");
            Require(encNeon == encScalar, "BC1 mip/tail NEON vs scalar bit parity");
            Require(encNeon.size() == SbtMipLevelBytes(w, h, 8U), "BC1 mip/tail exact byte size");
            std::vector<uint32_t> dec(static_cast<size_t>(w) * h);
            Require(decode_bc1(encNeon.data(), static_cast<long>(w), static_cast<long>(h), dec.data()) == 1,
                    "texture2ddecoder decode_bc1 mip/tail");
            const double psnr = ComputeRgbPsnr(img, dec, w, h);
            if (w >= 32U) {
                Require(psnr >= 24.0, "BC1 32x32 noisy gradient PSNR >= 24 dB");
            } else if (w == 1U && h == 1U) {
                const uint32_t px = dec[0];
                const int dr = std::abs(static_cast<int>(img[0]) - static_cast<int>((px >> 16U) & 0xFFU));
                const int dg = std::abs(static_cast<int>(img[1]) - static_cast<int>((px >> 8U) & 0xFFU));
                const int db = std::abs(static_cast<int>(img[2]) - static_cast<int>((px >> 0U) & 0xFFU));
                Require(psnr >= 36.0 && dr <= 4 && dg <= 2 && db <= 4,
                        "BC1 1x1 tail matches closest RGB565 value");
            }
        }
        // Smooth 2x2 and 1x1 mip tails (correlated natural colors) verify exact edge-clamped encoding.
        const std::vector<uint8_t> mip2x2 = {
            40U, 120U, 200U, 255U, 60U, 140U, 220U, 255U,
            50U, 130U, 210U, 255U, 70U, 150U, 230U, 255U,
        };
        std::vector<uint8_t> enc2x2, enc2x2Scalar;
        Require(EncodeRgba8ToBc1(mip2x2.data(), 2U, 2U, enc2x2) &&
                    EncodeRgba8ToBc1Scalar(mip2x2.data(), 2U, 2U, enc2x2Scalar) && enc2x2 == enc2x2Scalar,
                "BC1 smooth 2x2 tail parity");
        std::vector<uint32_t> dec2x2(4U);
        Require(decode_bc1(enc2x2.data(), 2, 2, dec2x2.data()) == 1 &&
                    ComputeRgbPsnr(mip2x2, dec2x2, 2U, 2U) >= 40.0,
                "BC1 smooth 2x2 tail PSNR >= 40 dB");
    }
}

void TestBc3QualityAndParity() {
    using namespace Sm3dl::Renderer;

    // 1. Alpha cutout with exact 0, exact 255, and interior translucent fringes (6-alpha mode)
    //    plus garbage magenta RGB inside a==0 pixels (must NOT corrupt visible colors).
    {
        constexpr uint32_t kW = 32U;
        constexpr uint32_t kH = 32U;
        std::vector<uint8_t> cutout(kW * kH * 4U);
        for (uint32_t y = 0U; y < kH; ++y) {
            for (uint32_t x = 0U; x < kW; ++x) {
                const size_t off = (static_cast<size_t>(y) * kW + x) * 4U;
                const uint32_t bx = x & 3U;
                if (bx == 0U) {
                    // Transparent with hostile magenta RGB
                    cutout[off + 0U] = 255U;
                    cutout[off + 1U] = 0U;
                    cutout[off + 2U] = 255U;
                    cutout[off + 3U] = 0U;
                } else if (bx == 1U) {
                    cutout[off + 0U] = 40U;
                    cutout[off + 1U] = 180U;
                    cutout[off + 2U] = 60U;
                    cutout[off + 3U] = 96U;
                } else if (bx == 2U) {
                    cutout[off + 0U] = 50U;
                    cutout[off + 1U] = 200U;
                    cutout[off + 2U] = 70U;
                    cutout[off + 3U] = 176U;
                } else {
                    cutout[off + 0U] = 60U;
                    cutout[off + 1U] = 220U;
                    cutout[off + 2U] = 80U;
                    cutout[off + 3U] = 255U;
                }
            }
        }
        Require(Rgba8HasNonOpaqueAlphaScalar(cutout.data(), kW, kH), "cutout scalar detects non-opaque alpha");
        Require(Rgba8HasNonOpaqueAlphaNeon(cutout.data(), kW, kH), "cutout neon detects non-opaque alpha");

        std::vector<uint8_t> encNeon, encScalar;
        Require(EncodeRgba8ToBc3(cutout.data(), kW, kH, encNeon), "BC3 cutout encode neon");
        Require(EncodeRgba8ToBc3Scalar(cutout.data(), kW, kH, encScalar), "BC3 cutout encode scalar");
        Require(encNeon == encScalar, "BC3 cutout NEON vs scalar bit parity");
        // Verify 6-alpha mode (a0 <= a1) was chosen for exact 0/255 preservation.
        Require(encNeon[0] <= encNeon[1], "BC3 cutout selects 6-alpha mode for exact 0/255 + interior");

        std::vector<uint32_t> dec(kW * kH);
        Require(decode_bc3(encNeon.data(), kW, kH, dec.data()) == 1, "texture2ddecoder decode_bc3 cutout");
        for (uint32_t y = 0U; y < kH; ++y) {
            for (uint32_t x = 0U; x < kW; ++x) {
                const uint32_t px = dec[static_cast<size_t>(y) * kW + x];
                const uint8_t decA = static_cast<uint8_t>((px >> 24U) & 0xFFU);
                if ((x & 3U) == 0U) {
                    Require(decA == 0U, "BC3 cutout preserves exact alpha 0");
                } else if ((x & 3U) == 3U) {
                    Require(decA == 255U, "BC3 cutout preserves exact alpha 255");
                }
            }
        }
        const double rgbPsnr = ComputeRgbPsnr(cutout, dec, kW, kH, /*ignoreTransparent=*/true);
        const double alphaPsnr = ComputeAlphaPsnr(cutout, dec, kW, kH);
        Require(rgbPsnr >= 39.0, "BC3 visible RGB unaffected by transparent magenta texels (PSNR >= 39 dB)");
        Require(alphaPsnr >= 45.0, "BC3 cutout alpha PSNR >= 45 dB");
        for (uint32_t y = 0U; y < kH; ++y) {
            for (uint32_t x = 0U; x < kW; ++x) {
                const size_t idx = static_cast<size_t>(y) * kW + x;
                if (cutout[idx * 4U + 3U] == 0U) {
                    continue;
                }
                const uint32_t px = dec[idx];
                const int dr = std::abs(static_cast<int>(cutout[idx * 4U + 0U]) - static_cast<int>((px >> 16U) & 0xFFU));
                const int dg = std::abs(static_cast<int>(cutout[idx * 4U + 1U]) - static_cast<int>((px >> 8U) & 0xFFU));
                const int db = std::abs(static_cast<int>(cutout[idx * 4U + 2U]) - static_cast<int>((px >> 0U) & 0xFFU));
                Require(dr <= 8 && dg <= 8 && db <= 8, "BC3 visible texel RGB error <= 8 despite a==0 magenta");
            }
        }
    }

    // 2. Smooth alpha gradient + random RGBA + 2x2 / 1x1 mip tails.
    {
        for (const auto [w, h] : std::array<std::pair<uint32_t, uint32_t>, 4>{{{32U, 32U}, {4U, 4U}, {2U, 2U}, {1U, 1U}}}) {
            std::vector<uint8_t> img;
            FillPseudoRandomRgba(img, w, h, true, 0xCAFEBABEU ^ (w * 17U + h));
            std::vector<uint8_t> encNeon, encScalar;
            Require(EncodeRgba8ToBc3(img.data(), w, h, encNeon), "BC3 random/tail encode neon");
            Require(EncodeRgba8ToBc3Scalar(img.data(), w, h, encScalar), "BC3 random/tail encode scalar");
            Require(encNeon == encScalar, "BC3 random/tail NEON vs scalar bit parity");
            Require(encNeon.size() == SbtMipLevelBytes(w, h, 16U), "BC3 random/tail exact byte size");
            std::vector<uint32_t> dec(static_cast<size_t>(w) * h);
            Require(decode_bc3(encNeon.data(), static_cast<long>(w), static_cast<long>(h), dec.data()) == 1,
                    "texture2ddecoder decode_bc3 random/tail");
            Require(ComputeAlphaPsnr(img, dec, w, h) >= 25.0, "BC3 random/tail alpha PSNR >= 25 dB");
        }
    }

    // 3. Single non-opaque pixel at end of odd-sized buffer (exercises NEON scalar tail).
    {
        std::vector<uint8_t> tail(19U * 1U * 4U, 255U);
        Require(!Rgba8HasNonOpaqueAlphaNeon(tail.data(), 19U, 1U), "all-opaque 19px NEON tail");
        tail[18U * 4U + 3U] = 254U;
        Require(Rgba8HasNonOpaqueAlphaNeon(tail.data(), 19U, 1U), "non-opaque at 19th pixel NEON tail");
    }

    // 4. Material-mask texture carrying varying textured RGB under a==0 (matte rock/albedo)
    //    alongside a>0 specular texels: must preserve ALL RGB including a==0 texels.
    {
        constexpr uint32_t kW = 32U;
        constexpr uint32_t kH = 32U;
        std::vector<uint8_t> mat(kW * kH * 4U);
        for (uint32_t y = 0U; y < kH; ++y) {
            for (uint32_t x = 0U; x < kW; ++x) {
                const size_t off = (static_cast<size_t>(y) * kW + x) * 4U;
                mat[off + 0U] = static_cast<uint8_t>(120U + (x * 110U) / (kW - 1U));
                mat[off + 1U] = static_cast<uint8_t>(55U + (y * 80U) / (kH - 1U));
                mat[off + 2U] = static_cast<uint8_t>(20U + ((x + y) * 30U) / (kW + kH - 2U));
                mat[off + 3U] = ((x & 3U) == 3U && (y & 3U) == 3U) ? 180U : 0U;
            }
        }
        std::vector<uint8_t> encNeon, encScalar;
        Require(EncodeRgba8ToBc3(mat.data(), kW, kH, encNeon), "BC3 material-mask encode neon");
        Require(EncodeRgba8ToBc3Scalar(mat.data(), kW, kH, encScalar), "BC3 material-mask encode scalar");
        Require(encNeon == encScalar, "BC3 material-mask NEON vs scalar bit parity");
        std::vector<uint32_t> dec(kW * kH);
        Require(decode_bc3(encNeon.data(), kW, kH, dec.data()) == 1, "decode_bc3 material-mask");
        Require(ComputeRgbPsnr(mat, dec, kW, kH, /*ignoreTransparent=*/false) >= 34.0,
                "BC3 material-mask preserves textured RGB under a==0 (PSNR >= 34 dB)");
        Require(ComputeAlphaPsnr(mat, dec, kW, kH) >= 40.0,
                "BC3 material-mask preserves alpha channel (PSNR >= 40 dB)");
    }
}

void TestBc7QualityAndParity() {
    using namespace Sm3dl::Renderer;

    // 1. Solid blocks: mixed parity (even/odd channels), all-even, all-odd, and exact 0/255 alpha.
    {
        const std::array<std::array<uint8_t, 4>, 4> solidColors{{
            {132U, 201U, 44U, 255U}, // mixed parity opaque (0 error expected!)
            {64U, 128U, 192U, 254U}, // all even
            {65U, 129U, 193U, 255U}, // all odd
            {10U, 200U, 151U, 0U},   // fully transparent
        }};
        for (const auto& c : solidColors) {
            std::vector<uint8_t> solid(16U * 16U * 4U);
            for (size_t i = 0U; i < 16U * 16U; ++i) {
                solid[i * 4U + 0U] = c[0];
                solid[i * 4U + 1U] = c[1];
                solid[i * 4U + 2U] = c[2];
                solid[i * 4U + 3U] = c[3];
            }
            std::vector<uint8_t> encNeon, encScalar;
            Require(EncodeRgba8ToBc7(solid.data(), 16U, 16U, encNeon), "BC7 solid encode neon");
            Require(EncodeRgba8ToBc7Scalar(solid.data(), 16U, 16U, encScalar), "BC7 solid encode scalar");
            Require(encNeon == encScalar, "BC7 solid NEON vs scalar bit parity");
            Require(encNeon.size() == 16U * 16U, "BC7 solid output byte size");
            Require((encNeon[0] & 0x7FU) == 0x40U, "BC7 solid uses mode 6");
            std::vector<uint32_t> dec(16U * 16U);
            Require(decode_bc7(encNeon.data(), 16U, 16U, dec.data()) == 1, "texture2ddecoder decode_bc7 solid");
            if (c[3] > 0U) {
                Require(ComputeRgbPsnr(solid, dec, 16U, 16U) >= 55.0, "BC7 solid RGB PSNR >= 55 dB");
            }
            Require(ComputeAlphaPsnr(solid, dec, 16U, 16U) >= 55.0, "BC7 solid Alpha PSNR >= 55 dB");
            const uint32_t px = dec[0];
            Require(static_cast<uint8_t>((px >> 24U) & 0xFFU) == c[3], "BC7 solid preserves exact alpha");
            Require(static_cast<uint8_t>((px >> 16U) & 0xFFU) == c[0] &&
                        static_cast<uint8_t>((px >> 8U) & 0xFFU) == c[1] &&
                        static_cast<uint8_t>((px >> 0U) & 0xFFU) == c[2],
                    "BC7 solid constant block decodes with 0 error including a==0 RGB");
        }
    }

    // 2a. Smooth 1D RGB gradients across all 4 correlation directions: PSNR >= 48 dB + exact opaque alpha.
    {
        constexpr uint32_t kW = 64U;
        constexpr uint32_t kH = 64U;
        std::vector<uint8_t> grad1d(kW * kH * 4U);
        for (uint32_t y = 0U; y < kH; ++y) {
            for (uint32_t x = 0U; x < kW; ++x) {
                const size_t off = (static_cast<size_t>(y) * kW + x) * 4U;
                const uint8_t u = static_cast<uint8_t>((x * 255U) / (kW - 1U));
                if (y < 16U) {
                    // Positive RGB correlation
                    grad1d[off + 0U] = u;
                    grad1d[off + 1U] = static_cast<uint8_t>(u / 2U + 64U);
                    grad1d[off + 2U] = static_cast<uint8_t>(u / 3U + 120U);
                } else if (y < 32U) {
                    // Negative RG correlation
                    grad1d[off + 0U] = static_cast<uint8_t>(255U - u);
                    grad1d[off + 1U] = u;
                    grad1d[off + 2U] = u;
                } else if (y < 48U) {
                    // Constant G, negative RB correlation
                    grad1d[off + 0U] = u;
                    grad1d[off + 1U] = 128U;
                    grad1d[off + 2U] = static_cast<uint8_t>(255U - u);
                } else {
                    // Vertical shading ramp
                    const uint8_t v = static_cast<uint8_t>((y * 255U) / (kH - 1U));
                    grad1d[off + 0U] = v;
                    grad1d[off + 1U] = static_cast<uint8_t>(255U - v / 2U);
                    grad1d[off + 2U] = static_cast<uint8_t>(v / 2U + 32U);
                }
                grad1d[off + 3U] = 255U;
            }
        }
        std::vector<uint8_t> encNeon, encScalar;
        Require(EncodeRgba8ToBc7(grad1d.data(), kW, kH, encNeon), "BC7 1D gradient encode neon");
        Require(EncodeRgba8ToBc7Scalar(grad1d.data(), kW, kH, encScalar), "BC7 1D gradient encode scalar");
        Require(encNeon == encScalar, "BC7 1D gradient NEON vs scalar bit parity");
        std::vector<uint32_t> dec(kW * kH);
        Require(decode_bc7(encNeon.data(), kW, kH, dec.data()) == 1, "texture2ddecoder decode_bc7 1D gradient");
        const double psnr = ComputeRgbPsnr(grad1d, dec, kW, kH);
        Require(psnr >= 48.0, "BC7 smooth RGB gradient PSNR >= 48 dB");
        for (size_t i = 0U; i < dec.size(); ++i) {
            if (static_cast<uint8_t>((dec[i] >> 24U) & 0xFFU) != 255U) {
                Require(false, "BC7 opaque gradient preserves exact alpha 255");
                break;
            }
        }
    }

    // 2b. Smooth RGBA gradient (RGB + Alpha varying smoothly): RGB PSNR >= 45 dB, Alpha PSNR >= 48 dB.
    {
        constexpr uint32_t kW = 64U;
        constexpr uint32_t kH = 64U;
        std::vector<uint8_t> gradRgba(kW * kH * 4U);
        for (uint32_t y = 0U; y < kH; ++y) {
            for (uint32_t x = 0U; x < kW; ++x) {
                const size_t off = (static_cast<size_t>(y) * kW + x) * 4U;
                const uint8_t u = static_cast<uint8_t>((x * 255U) / (kW - 1U));
                gradRgba[off + 0U] = u;
                gradRgba[off + 1U] = static_cast<uint8_t>(255U - u / 2U);
                gradRgba[off + 2U] = static_cast<uint8_t>(64U + u / 2U);
                gradRgba[off + 3U] = u;
            }
        }
        std::vector<uint8_t> encNeon, encScalar;
        Require(EncodeRgba8ToBc7(gradRgba.data(), kW, kH, encNeon), "BC7 RGBA gradient encode neon");
        Require(EncodeRgba8ToBc7Scalar(gradRgba.data(), kW, kH, encScalar), "BC7 RGBA gradient encode scalar");
        Require(encNeon == encScalar, "BC7 RGBA gradient NEON vs scalar bit parity");
        std::vector<uint32_t> dec(kW * kH);
        Require(decode_bc7(encNeon.data(), kW, kH, dec.data()) == 1, "texture2ddecoder decode_bc7 RGBA gradient");
        Require(ComputeRgbPsnr(gradRgba, dec, kW, kH, /*ignoreTransparent=*/true) >= 45.0,
                "BC7 smooth RGBA gradient RGB PSNR >= 45 dB");
        Require(ComputeAlphaPsnr(gradRgba, dec, kW, kH) >= 48.0,
                "BC7 smooth RGBA gradient Alpha PSNR >= 48 dB");
    }

    // 3. Alpha cutout with hostile transparent magenta padding: visible RGB PSNR >= 45 dB, err <= 4, exact 0/255 alpha.
    {
        constexpr uint32_t kW = 32U;
        constexpr uint32_t kH = 32U;
        std::vector<uint8_t> cutout(kW * kH * 4U);
        for (uint32_t y = 0U; y < kH; ++y) {
            for (uint32_t x = 0U; x < kW; ++x) {
                const size_t off = (static_cast<size_t>(y) * kW + x) * 4U;
                const uint32_t bx = x & 3U;
                if (bx == 0U) {
                    // Transparent with hostile magenta RGB
                    cutout[off + 0U] = 255U;
                    cutout[off + 1U] = 0U;
                    cutout[off + 2U] = 255U;
                    cutout[off + 3U] = 0U;
                } else if (bx == 1U) {
                    cutout[off + 0U] = 40U;
                    cutout[off + 1U] = 180U;
                    cutout[off + 2U] = 60U;
                    cutout[off + 3U] = 96U;
                } else if (bx == 2U) {
                    cutout[off + 0U] = 50U;
                    cutout[off + 1U] = 200U;
                    cutout[off + 2U] = 70U;
                    cutout[off + 3U] = 176U;
                } else {
                    cutout[off + 0U] = 60U;
                    cutout[off + 1U] = 220U;
                    cutout[off + 2U] = 80U;
                    cutout[off + 3U] = 255U;
                }
            }
        }
        std::vector<uint8_t> encNeon, encScalar;
        Require(EncodeRgba8ToBc7(cutout.data(), kW, kH, encNeon), "BC7 cutout encode neon");
        Require(EncodeRgba8ToBc7Scalar(cutout.data(), kW, kH, encScalar), "BC7 cutout encode scalar");
        Require(encNeon == encScalar, "BC7 cutout NEON vs scalar bit parity");

        std::vector<uint32_t> dec(kW * kH);
        Require(decode_bc7(encNeon.data(), kW, kH, dec.data()) == 1, "texture2ddecoder decode_bc7 cutout");
        const double rgbPsnr = ComputeRgbPsnr(cutout, dec, kW, kH, /*ignoreTransparent=*/true);
        const double alphaPsnr = ComputeAlphaPsnr(cutout, dec, kW, kH);
        Require(rgbPsnr >= 45.0, "BC7 cutout visible RGB PSNR >= 45 dB");
        Require(alphaPsnr >= 34.0, "BC7 cutout sharp 4-step Alpha PSNR >= 34 dB");
        bool badVisible = false;
        bool badAlphaExtremes = false;
        for (uint32_t y = 0U; y < kH; ++y) {
            for (uint32_t x = 0U; x < kW; ++x) {
                const size_t idx = static_cast<size_t>(y) * kW + x;
                const uint32_t px = dec[idx];
                const uint8_t decA = static_cast<uint8_t>((px >> 24U) & 0xFFU);
                if ((x & 3U) == 0U && decA != 0U) {
                    badAlphaExtremes = true;
                }
                if ((x & 3U) == 3U && decA != 255U) {
                    badAlphaExtremes = true;
                }
                if (cutout[idx * 4U + 3U] == 0U) {
                    continue;
                }
                const int dr = std::abs(static_cast<int>(cutout[idx * 4U + 0U]) - static_cast<int>((px >> 16U) & 0xFFU));
                const int dg = std::abs(static_cast<int>(cutout[idx * 4U + 1U]) - static_cast<int>((px >> 8U) & 0xFFU));
                const int db = std::abs(static_cast<int>(cutout[idx * 4U + 2U]) - static_cast<int>((px >> 0U) & 0xFFU));
                if (dr > 4 || dg > 4 || db > 4) {
                    badVisible = true;
                }
            }
        }
        Require(!badAlphaExtremes, "BC7 cutout preserves exact 0 and 255 alpha");
        Require(!badVisible, "BC7 visible texel RGB error <= 4 despite a==0 magenta");
    }

    // 4. Random / multi-color RGBA + opaque blocks + 2x2 and 1x1 mip tails.
    {
        for (const bool withAlpha : {false, true}) {
            for (const auto [w, h] : std::array<std::pair<uint32_t, uint32_t>, 4>{{{32U, 32U}, {4U, 4U}, {2U, 2U}, {1U, 1U}}}) {
                std::vector<uint8_t> img;
                FillPseudoRandomRgba(img, w, h, withAlpha, 0xBEEF1234U ^ (w * 29U + h) ^ (withAlpha ? 0x5555U : 0U));
                std::vector<uint8_t> encNeon, encScalar;
                Require(EncodeRgba8ToBc7(img.data(), w, h, encNeon), "BC7 random/tail encode neon");
                Require(EncodeRgba8ToBc7Scalar(img.data(), w, h, encScalar), "BC7 random/tail encode scalar");
                Require(encNeon == encScalar, "BC7 random/tail NEON vs scalar bit parity");
                Require(encNeon.size() == SbtMipLevelBytes(w, h, 16U), "BC7 random/tail exact byte size");
                std::vector<uint32_t> dec(static_cast<size_t>(w) * h);
                Require(decode_bc7(encNeon.data(), w, h, dec.data()) == 1,
                        "texture2ddecoder decode_bc7 random/tail");
                if (w >= 32U && !withAlpha) {
                    std::vector<uint8_t> encBc1;
                    std::vector<uint32_t> decBc1(static_cast<size_t>(w) * h);
                    Require(EncodeRgba8ToBc1(img.data(), w, h, encBc1) &&
                                decode_bc1(encBc1.data(), static_cast<long>(w), static_cast<long>(h), decBc1.data()) == 1,
                            "BC1 baseline on 32x32 noisy block");
                    const double psnrBc7 = ComputeRgbPsnr(img, dec, w, h);
                    const double psnrBc1 = ComputeRgbPsnr(img, decBc1, w, h);
                    Require(psnrBc7 >= 25.0 && psnrBc7 > psnrBc1, "BC7 beats BC1 on 32x32 noisy opaque texture");
                }
                if (w == 1U && h == 1U) {
                    const uint32_t px = dec[0];
                    const int dr = std::abs(static_cast<int>(img[0]) - static_cast<int>((px >> 16U) & 0xFFU));
                    const int dg = std::abs(static_cast<int>(img[1]) - static_cast<int>((px >> 8U) & 0xFFU));
                    const int db = std::abs(static_cast<int>(img[2]) - static_cast<int>((px >> 0U) & 0xFFU));
                    const int da = std::abs(static_cast<int>(img[3]) - static_cast<int>((px >> 24U) & 0xFFU));
                    Require(dr <= 1 && dg <= 1 && db <= 1 && da <= 1, "BC7 1x1 tail error <= 1");
                }
            }
        }
        // Cooperative yield callback aborts cleanly.
        std::vector<uint8_t> img;
        FillPseudoRandomRgba(img, 32U, 512U, false, 0x13572468U);
        std::vector<uint8_t> aborted;
        auto abortAfterFirstCheck = [](void*) -> bool { return false; };
        Require(!EncodeRgba8ToBc7(img.data(), 32U, 512U, aborted, abortAfterFirstCheck, nullptr),
                "BC7 yield callback aborts encode cleanly");
    }

    // 5a. All-zero-alpha textured RGB blocks (opaque surface using alpha as zero specular/mask):
    //     must preserve full RGB detail (matching opaque RGB fidelity, never wiping to 0,0,0,0)
    //     with exact alpha==0 and NEON==scalar parity.
    {
        constexpr uint32_t kW = 32U;
        constexpr uint32_t kH = 32U;
        std::vector<uint8_t> zeroAlpha(kW * kH * 4U);
        std::vector<uint8_t> opaqueRef(kW * kH * 4U);
        for (uint32_t y = 0U; y < kH; ++y) {
            for (uint32_t x = 0U; x < kW; ++x) {
                const size_t off = (static_cast<size_t>(y) * kW + x) * 4U;
                const uint8_t r = static_cast<uint8_t>(96U + (x * 140U) / (kW - 1U));
                const uint8_t g = static_cast<uint8_t>(40U + (y * 90U) / (kH - 1U));
                const uint8_t b = static_cast<uint8_t>(16U + ((x + y) * 32U) / (kW + kH - 2U));
                zeroAlpha[off + 0U] = r;
                zeroAlpha[off + 1U] = g;
                zeroAlpha[off + 2U] = b;
                zeroAlpha[off + 3U] = 0U;
                opaqueRef[off + 0U] = r;
                opaqueRef[off + 1U] = g;
                opaqueRef[off + 2U] = b;
                opaqueRef[off + 3U] = 255U;
            }
        }
        std::vector<uint8_t> encNeon, encScalar, encOpaque;
        Require(EncodeRgba8ToBc7(zeroAlpha.data(), kW, kH, encNeon), "BC7 all-zero-alpha encode neon");
        Require(EncodeRgba8ToBc7Scalar(zeroAlpha.data(), kW, kH, encScalar), "BC7 all-zero-alpha encode scalar");
        Require(EncodeRgba8ToBc7(opaqueRef.data(), kW, kH, encOpaque), "BC7 opaque ref encode");
        Require(encNeon == encScalar, "BC7 all-zero-alpha NEON vs scalar bit parity");
        std::vector<uint32_t> dec(kW * kH), decOpaque(kW * kH);
        Require(decode_bc7(encNeon.data(), kW, kH, dec.data()) == 1, "decode_bc7 all-zero-alpha");
        Require(decode_bc7(encOpaque.data(), kW, kH, decOpaque.data()) == 1, "decode_bc7 opaque ref");
        const double psnrZero = ComputeRgbPsnr(zeroAlpha, dec, kW, kH, /*ignoreTransparent=*/false);
        const double psnrOpaque = ComputeRgbPsnr(opaqueRef, decOpaque, kW, kH, /*ignoreTransparent=*/false);
        Require(psnrZero >= 40.0 && std::fabs(psnrZero - psnrOpaque) <= 1.5,
                "BC7 all-zero-alpha textured RGB matches opaque RGB fidelity (PSNR >= 40 dB)");
        bool allZeroAlphaExact = true;
        for (const uint32_t px : dec) {
            if (((px >> 24U) & 0xFFU) != 0U) {
                allZeroAlphaExact = false;
                break;
            }
        }
        Require(allZeroAlphaExact, "BC7 all-zero-alpha preserves exact alpha==0 on every pixel");
    }

    // 5b. Mixed-alpha material-mask texture (varying albedo under a==0 + glossy highlights with a>0):
    //     must preserve BOTH a==0 and a>0 RGB cleanly with NEON==scalar parity.
    {
        constexpr uint32_t kW = 32U;
        constexpr uint32_t kH = 32U;
        std::vector<uint8_t> mixed(kW * kH * 4U);
        for (uint32_t y = 0U; y < kH; ++y) {
            for (uint32_t x = 0U; x < kW; ++x) {
                const size_t off = (static_cast<size_t>(y) * kW + x) * 4U;
                const bool glossy = ((x & 3U) == 3U && (y & 3U) == 3U);
                mixed[off + 0U] = static_cast<uint8_t>(110U + (x * 110U) / (kW - 1U));
                mixed[off + 1U] = static_cast<uint8_t>(48U + (y * 84U) / (kH - 1U));
                mixed[off + 2U] = static_cast<uint8_t>(18U + ((x + y) * 32U) / (kW + kH - 2U));
                mixed[off + 3U] = glossy ? 200U : 0U;
            }
        }
        std::vector<uint8_t> encNeon, encScalar;
        Require(EncodeRgba8ToBc7(mixed.data(), kW, kH, encNeon), "BC7 mixed material-mask encode neon");
        Require(EncodeRgba8ToBc7Scalar(mixed.data(), kW, kH, encScalar), "BC7 mixed material-mask encode scalar");
        Require(encNeon == encScalar, "BC7 mixed material-mask NEON vs scalar bit parity");
        std::vector<uint32_t> dec(kW * kH);
        Require(decode_bc7(encNeon.data(), kW, kH, dec.data()) == 1, "decode_bc7 mixed material-mask");
        Require(ComputeRgbPsnr(mixed, dec, kW, kH, /*ignoreTransparent=*/false) >= 36.0,
                "BC7 mixed material-mask preserves a==0 and a>0 RGB (PSNR >= 36 dB)");
        Require(ComputeAlphaPsnr(mixed, dec, kW, kH) >= 38.0,
                "BC7 mixed material-mask preserves alpha channel (PSNR >= 38 dB)");
    }
}

void TestSbtFormatAndDiskCache() {
    using namespace Sm3dl::Renderer;

    // Config parsers & canonical path hash.
    Require(ParseTextureCacheEnabled("") && ParseTextureCacheEnabled("1") && ParseTextureCacheEnabled("on"),
            "ParseTextureCacheEnabled truthy");
    Require(!ParseTextureCacheEnabled("0") && !ParseTextureCacheEnabled("off") && !ParseTextureCacheEnabled("false"),
            "ParseTextureCacheEnabled falsy");
    Require(ParseTextureCacheMaxBytes("") == kDefaultTextureCacheMaxBytes &&
                ParseTextureCacheMaxBytes("512") == (512ULL << 20) &&
                ParseTextureCacheMaxBytes("2048") == (2048ULL << 20),
            "ParseTextureCacheMaxBytes values");
    Require(SbtCanonicalPathHash("PackA\\Sub/Tex1_Foo.PNG") == SbtCanonicalPathHash("./packa/sub/tex1_foo.png"),
            "SbtCanonicalPathHash normalizes case, slashes, and leading ./");

    const auto suffix = std::chrono::steady_clock::now().time_since_epoch().count();
    const std::filesystem::path root =
        std::filesystem::temp_directory_path() / ("sm3dl_sbt_cache_test_" + std::to_string(suffix));
    std::filesystem::create_directories(root);

    // 1. Round-trip BC1 full mip chain (16x16 -> 5 mips: 16, 8, 4, 2, 1).
    const uint64_t pathHash = SbtCanonicalPathHash("world/grass_01.png");
    const uint32_t flags = MakeSbtEncodeFlags(true, 0U, 1024U, false);
    const uint32_t mipCount = SbtExpectedMipCount(16U, 16U, true);
    Require(mipCount == 5U, "16x16 mip count is 5");
    const uint64_t totalBytes = SbtTotalPayloadBytes(16U, 16U, mipCount, 8U);
    std::vector<uint8_t> payload(static_cast<size_t>(totalBytes));
    for (size_t i = 0U; i < payload.size(); ++i) {
        payload[i] = static_cast<uint8_t>((i * 29U + 7U) & 0xFFU);
    }

    SbtFileHeader hdr{};
    hdr.Format = kSbtFormatBc1Rgb;
    hdr.MipCount = static_cast<uint8_t>(mipCount);
    hdr.Width = 16U;
    hdr.Height = 16U;
    hdr.SrcFileSize = 123456ULL;
    hdr.SrcMtimeSec = 1700000000LL;
    hdr.SrcPathHash = pathHash;
    hdr.EncodeFlags = flags;
    hdr.PayloadBytes = payload.size();

    uint64_t writtenBytes = 0U;
    Require(WriteSbtFileAtomic(root, pathHash, hdr, payload, &writtenBytes), "WriteSbtFileAtomic succeeds");
    Require(writtenBytes == 64U + payload.size(), "WriteSbtFileAtomic reports exact byte count");
    const std::filesystem::path finalPath = root / SbtCacheFilename(pathHash);
    const std::filesystem::path tmpPath = root / (SbtCacheFilename(pathHash) + ".tmp");
    Require(std::filesystem::exists(finalPath) && !std::filesystem::exists(tmpPath),
            "WriteSbtFileAtomic leaves final .sbt and zero .sbt.tmp");

    SbtLoadedTexture loaded{};
    Require(TryLoadSbtFile(root, pathHash, 123456ULL, 1700000000LL, flags, true, loaded),
            "TryLoadSbtFile round-trip hit");
    Require(loaded.Format == kSbtFormatBc1Rgb && loaded.Width == 16U && loaded.Height == 16U &&
                loaded.BasePixels != nullptr && loaded.BasePixels->size() == 128U &&
                loaded.ExtraMips != nullptr && loaded.ExtraMips->size() == 4U &&
                (*loaded.ExtraMips)[3].size() == 8U,
            "TryLoadSbtFile slices base + 4 mips including 1x1 tail");

    // 2. Rejection on wrong size, wrong mtime, wrong flags.
    SbtLoadedTexture bad{};
    Require(!TryLoadSbtFile(root, pathHash, 999999ULL, 1700000000LL, flags, true, bad),
            "TryLoadSbtFile rejects SrcFileSize mismatch");
    Require(!TryLoadSbtFile(root, pathHash, 123456ULL, 1700000001LL, flags, true, bad),
            "TryLoadSbtFile rejects SrcMtimeSec mismatch");
    Require(!TryLoadSbtFile(root, pathHash, 123456ULL, 1700000000LL, MakeSbtEncodeFlags(true, 1U, 1024U), true, bad),
            "TryLoadSbtFile rejects DownscaleShift flag mismatch");
    Require(!TryLoadSbtFile(root, pathHash, 123456ULL, 1700000000LL, MakeSbtEncodeFlags(false, 0U, 1024U), true, bad),
            "TryLoadSbtFile rejects FlipPngFiles flag mismatch");
    Require(!TryLoadSbtFile(root, pathHash, 123456ULL, 1700000000LL, MakeSbtEncodeFlags(true, 0U, 512U), true, bad),
            "TryLoadSbtFile rejects MaxWorldDimension flag mismatch");

    // 3. PC-prebaked BC7 with SrcMtimeSec == 0 + kSbtFlagPcPrebaked accepted for any source mtime.
    {
        const uint64_t bc7Hash = SbtCanonicalPathHash("world/hero_bc7.png");
        const uint32_t bc7Flags = MakeSbtEncodeFlags(true, 0U, 1024U, /*pcPrebaked=*/true);
        const uint64_t bc7Bytes = SbtTotalPayloadBytes(16U, 16U, 5U, 16U);
        std::vector<uint8_t> bc7Payload(static_cast<size_t>(bc7Bytes), 0xA5U);
        SbtFileHeader bc7Hdr{};
        bc7Hdr.Format = kSbtFormatBc7Rgba;
        bc7Hdr.MipCount = 5U;
        bc7Hdr.Width = 16U;
        bc7Hdr.Height = 16U;
        bc7Hdr.SrcFileSize = 654321ULL;
        bc7Hdr.SrcMtimeSec = 0;
        bc7Hdr.SrcPathHash = bc7Hash;
        bc7Hdr.EncodeFlags = bc7Flags;
        Require(WriteSbtFileAtomic(root, bc7Hash, bc7Hdr, bc7Payload), "WriteSbtFileAtomic PC-prebaked BC7");
        SbtLoadedTexture loadedBc7{};
        Require(TryLoadSbtFile(root, bc7Hash, 654321ULL, 1799999999LL,
                               MakeSbtEncodeFlags(true, 0U, 1024U, false), true, loadedBc7),
                "PC-prebaked BC7 tolerates arbitrary SrcMtimeSec when kSbtFlagPcPrebaked set");
        Require(loadedBc7.Format == kSbtFormatBc7Rgba && loadedBc7.BasePixels->size() == 256U,
                "PC-prebaked BC7 format and base mip size");
    }

    // 3b. Legacy on-Switch BC1/BC3 .sbt (without kSbtFlagAutoCodecBc7) is automatically rejected
    //     for refresh while new on-Switch BC7 .sbt hits cleanly.
    {
        const uint64_t upgradeHash = SbtCanonicalPathHash("world/stone_brick.png");
        const uint32_t legacyFlags = MakeSbtEncodeFlags(true, 0U, 1024U, /*pcPrebaked=*/false, /*autoCodecBc7=*/false);
        const uint32_t bc7AutoFlags = MakeSbtEncodeFlags(true, 0U, 1024U);
        Require((legacyFlags & kSbtFlagAutoCodecBc7) == 0U && (bc7AutoFlags & kSbtFlagAutoCodecBc7) != 0U,
                "kSbtFlagAutoCodecBc7 distinguishes new BC7 auto-bake from legacy BC1/BC3 cache");

        std::vector<uint8_t> legacyPayload(static_cast<size_t>(SbtTotalPayloadBytes(16U, 16U, 5U, 8U)), 0x11U);
        SbtFileHeader legacyHdr{};
        legacyHdr.Format = kSbtFormatBc1Rgb;
        legacyHdr.MipCount = 5U;
        legacyHdr.Width = 16U;
        legacyHdr.Height = 16U;
        legacyHdr.SrcFileSize = 77777ULL;
        legacyHdr.SrcMtimeSec = 1711111111LL;
        legacyHdr.SrcPathHash = upgradeHash;
        legacyHdr.EncodeFlags = legacyFlags;
        Require(WriteSbtFileAtomic(root, upgradeHash, legacyHdr, legacyPayload), "write legacy BC1 .sbt");

        SbtLoadedTexture loadedLegacy{};
        Require(!TryLoadSbtFile(root, upgradeHash, 77777ULL, 1711111111LL, bc7AutoFlags, true, loadedLegacy),
                "stale legacy BC1 .sbt automatically misses under BC7 auto-bake flags");

        std::vector<uint8_t> newBc7Payload(static_cast<size_t>(SbtTotalPayloadBytes(16U, 16U, 5U, 16U)), 0x40U);
        SbtFileHeader newHdr = legacyHdr;
        newHdr.Format = kSbtFormatBc7Rgba;
        newHdr.EncodeFlags = bc7AutoFlags;
        Require(WriteSbtFileAtomic(root, upgradeHash, newHdr, newBc7Payload), "overwrite with auto-baked BC7 .sbt");

        SbtLoadedTexture loadedNew{};
        Require(TryLoadSbtFile(root, upgradeHash, 77777ULL, 1711111111LL, bc7AutoFlags, true, loadedNew),
                "auto-baked BC7 .sbt hits cleanly");
        Require(loadedNew.Format == kSbtFormatBc7Rgba && loadedNew.BasePixels->size() == 256U,
                "auto-baked BC7 .sbt format and base size");
    }

    // 3c. Stale world BC7 .sbt without kSbtFlagPreserveZeroAlphaRgb automatically misses
    //     under current world encode flags so old zero-alpha-wiped caches re-encode cleanly.
    {
        const uint64_t zeroAlphaHash = SbtCanonicalPathHash("world/cliff_material.png");
        const uint32_t oldWorldFlags = MakeSbtEncodeFlags(
            true, 0U, 1024U, false, true, false, false, false, /*preserveZeroAlphaRgb=*/false);
        const uint32_t curWorldFlags = MakeSbtEncodeFlags(true, 0U, 1024U);
        const uint32_t curUiFlags = MakeSbtEncodeFlags(
            true, 0U, 1024U, false, false, false, false, /*uiProcessed=*/true);
        Require((oldWorldFlags & kSbtFlagPreserveZeroAlphaRgb) == 0U &&
                    (curWorldFlags & kSbtFlagPreserveZeroAlphaRgb) != 0U &&
                    (curUiFlags & kSbtFlagPreserveZeroAlphaRgb) == 0U,
                "kSbtFlagPreserveZeroAlphaRgb is set for world flags and omitted for UI/legacy flags");

        std::vector<uint8_t> payloadBc7(static_cast<size_t>(SbtTotalPayloadBytes(16U, 16U, 5U, 16U)), 0x40U);
        SbtFileHeader oldHdr{};
        oldHdr.Format = kSbtFormatBc7Rgba;
        oldHdr.MipCount = 5U;
        oldHdr.Width = 16U;
        oldHdr.Height = 16U;
        oldHdr.SrcFileSize = 88888ULL;
        oldHdr.SrcMtimeSec = 1722222222LL;
        oldHdr.SrcPathHash = zeroAlphaHash;
        oldHdr.EncodeFlags = oldWorldFlags;
        Require(WriteSbtFileAtomic(root, zeroAlphaHash, oldHdr, payloadBc7), "write stale zero-alpha BC7 .sbt");
        SbtLoadedTexture loaded{};
        Require(!TryLoadSbtFile(root, zeroAlphaHash, 88888ULL, 1722222222LL, curWorldFlags, true, loaded),
                "stale world BC7 .sbt without kSbtFlagPreserveZeroAlphaRgb misses cleanly");
        oldHdr.EncodeFlags = curWorldFlags;
        Require(WriteSbtFileAtomic(root, zeroAlphaHash, oldHdr, payloadBc7) &&
                    TryLoadSbtFile(root, zeroAlphaHash, 88888ULL, 1722222222LL, curWorldFlags, true, loaded),
                "re-encoded world BC7 .sbt with kSbtFlagPreserveZeroAlphaRgb hits cleanly");
    }

    // 4. Corruption rejection: flip 1 bit in payload -> checksum fails.
    {
        std::fstream f(finalPath, std::ios::binary | std::ios::in | std::ios::out);
        f.seekg(80);
        char b = 0;
        f.read(&b, 1);
        b ^= 0x01;
        f.seekp(80);
        f.write(&b, 1);
        f.close();
        Require(!TryLoadSbtFile(root, pathHash, 123456ULL, 1700000000LL, flags, true, bad),
                "TryLoadSbtFile rejects corrupted payload checksum");
    }

    // 5. Orphaned *.sbt.tmp cleanup.
    {
        const std::filesystem::path orphan = root / "deadbeefdeadbeef.sbt.tmp";
        std::ofstream out(orphan, std::ios::binary);
        out << "partial";
        out.close();
        Require(std::filesystem::exists(orphan), "orphan .sbt.tmp created");
        CleanupOrphanedSbtTempFiles(root);
        Require(!std::filesystem::exists(orphan), "CleanupOrphanedSbtTempFiles removes orphan");
        Require(std::filesystem::exists(finalPath), "CleanupOrphanedSbtTempFiles preserves .sbt");
    }

    // 6. Quota eviction (oldest-mtime evicted first).
    {
        const std::filesystem::path qDir = root / "quota";
        std::filesystem::create_directories(qDir);
        const std::array<uint64_t, 3> hashes{111ULL, 222ULL, 333ULL};
        const std::array<time_t, 3> times{1700000100, 1700000200, 1700000300};
        std::vector<uint8_t> bigPayload(4096U, 0x3CU);
        for (size_t i = 0U; i < 3U; ++i) {
            SbtFileHeader qh{};
            qh.Format = kSbtFormatBc1Rgb;
            qh.MipCount = 1U;
            qh.Width = 64U;
            qh.Height = 64U;
            qh.SrcFileSize = 1000U;
            qh.SrcMtimeSec = 1000;
            qh.EncodeFlags = flags;
            Require(WriteSbtFileAtomic(qDir, hashes[i], qh, bigPayload), "quota file write");
#if !defined(_WIN32)
            struct utimbuf tb{times[i], times[i]};
            (void)::utime((qDir / SbtCacheFilename(hashes[i])).c_str(), &tb);
#endif
        }
        const uint64_t oneFileBytes = 64U + bigPayload.size();
        const uint64_t remaining = EnforceSbtCacheQuota(qDir, oneFileBytes * 2U);
        Require(remaining <= oneFileBytes * 2U, "EnforceSbtCacheQuota enforces maxBytes");
        Require(!std::filesystem::exists(qDir / SbtCacheFilename(hashes[0])),
                "EnforceSbtCacheQuota evicts oldest file");
        Require(std::filesystem::exists(qDir / SbtCacheFilename(hashes[1])) &&
                    std::filesystem::exists(qDir / SbtCacheFilename(hashes[2])),
                "EnforceSbtCacheQuota retains newer files");
    }

    std::error_code ec;
    std::filesystem::remove_all(root, ec);
}

void TestBc7AlphaOpaqueDetection() {
    using namespace Sm3dl::Renderer;

    // 1. Modes 0..3 have no alpha channel and must report opaque; zero-filled
    //    modes 4/5/7 (all alpha endpoints 0) and reserved mode 8 (0x00) must
    //    report non-opaque.
    for (uint8_t modeBit : std::array<uint8_t, 4>{0x01U, 0x02U, 0x04U, 0x08U}) {
        uint8_t blk[16] = {};
        blk[0] = modeBit;
        Require(Bc7BlockAlphaOpaque(blk), "BC7 modes 0-3 report opaque alpha");
    }
    for (uint8_t modeBit : std::array<uint8_t, 4>{0x00U, 0x10U, 0x20U, 0x80U}) {
        uint8_t blk[16] = {};
        blk[0] = modeBit;
        Require(!Bc7BlockAlphaOpaque(blk), "BC7 zeroed modes 4/5/7 and reserved 0 report non-opaque");
    }

    auto writeBits = [](uint8_t blk[16], uint32_t bitPos, uint32_t count, uint32_t val) {
        for (uint32_t b = 0U; b < count; ++b) {
            const uint32_t p = bitPos + b;
            const uint8_t mask = static_cast<uint8_t>(1U << (p & 7U));
            if (((val >> b) & 1U) != 0U) {
                blk[p >> 3U] |= mask;
            } else {
                blk[p >> 3U] &= static_cast<uint8_t>(~mask);
            }
        }
    };
    auto refBc7Opaque = [](const uint8_t blk[16]) -> bool {
        uint32_t dec[16] = {};
        decode_bc7(blk, 4U, 4U, dec);
        for (uint32_t i = 0U; i < 16U; ++i) {
            if (((dec[i] >> 24U) & 0xFFU) != 255U) {
                return false;
            }
        }
        return true;
    };
    auto refBc3Opaque = [](const uint8_t blk[16]) -> bool {
        uint32_t dec[16] = {};
        decode_bc3(blk, 4L, 4L, dec);
        for (uint32_t i = 0U; i < 16U; ++i) {
            if (((dec[i] >> 24U) & 0xFFU) != 255U) {
                return false;
            }
        }
        return true;
    };

    // 1b. BC7 Mode 4 (all 4 rotations x both idxSel: opaque endpoints, mixed endpoints,
    //     non-opaque index at anchor 0 and texel 15, non-255 endpoints).
    for (uint32_t rot = 0U; rot < 4U; ++rot) {
        for (uint32_t idxSel = 0U; idxSel < 2U; ++idxSel) {
            uint8_t blk[16] = {};
            writeBits(blk, 0U, 5U, 0x10U);
            writeBits(blk, 5U, 2U, rot);
            writeBits(blk, 7U, 1U, idxSel);
            const uint32_t epBase = (rot == 0U) ? 38U : (8U + (rot - 1U) * 10U);
            const uint32_t epBits = (rot == 0U) ? 6U : 5U;
            const uint32_t epMax = (1U << epBits) - 1U;
            // Both endpoints max -> 255 regardless of indices.
            writeBits(blk, epBase, epBits, epMax);
            writeBits(blk, epBase + epBits, epBits, epMax);
            Require(Bc7BlockAlphaOpaque(blk) && refBc7Opaque(blk),
                    "BC7 mode 4 max endpoints report opaque across all rotations and idxSel");
            // Mixed endpoints (255 and <255): all index 0 -> opaque; flip texel 15 -> non-opaque.
            writeBits(blk, epBase + epBits, epBits, epMax - 1U);
            Require(Bc7BlockAlphaOpaque(blk) == refBc7Opaque(blk) && Bc7BlockAlphaOpaque(blk),
                    "BC7 mode 4 mixed endpoints with all index 0 report opaque");
            const uint32_t useSet = (rot == 0U) ? (idxSel ^ 1U) : idxSel;
            const uint32_t idxStart = (useSet == 0U) ? 50U : 81U;
            const uint32_t idxBits = (useSet == 0U) ? 2U : 3U;
            // Flip anchor 0 index to 1 (not 255 for 2-bit w=21 on 255/251 or 255/247).
            writeBits(blk, idxStart, idxBits - 1U, 1U);
            Require(Bc7BlockAlphaOpaque(blk) == refBc7Opaque(blk),
                    "BC7 mode 4 anchor index flip matches reference decoder");
            writeBits(blk, idxStart, idxBits - 1U, 0U);
            // Flip texel 15 index to max -> endpoint 1 (<255) -> must be false.
            const uint32_t tex15Pos = idxStart + (idxBits - 1U) + 14U * idxBits;
            writeBits(blk, tex15Pos, idxBits, (1U << idxBits) - 1U);
            Require(!Bc7BlockAlphaOpaque(blk) && !refBc7Opaque(blk),
                    "BC7 mode 4 texel 15 selecting non-255 endpoint reports non-opaque");
            // Neither endpoint 255 -> must be false.
            writeBits(blk, epBase, epBits, epMax - 1U);
            writeBits(blk, tex15Pos, idxBits, 0U);
            Require(!Bc7BlockAlphaOpaque(blk) && !refBc7Opaque(blk),
                    "BC7 mode 4 both endpoints < 255 reports non-opaque");
        }
    }

    // 1c. BC7 Mode 5 (all 4 rotations: opaque, mixed, anchor/texel flips).
    for (uint32_t rot = 0U; rot < 4U; ++rot) {
        uint8_t blk[16] = {};
        writeBits(blk, 0U, 6U, 0x20U);
        writeBits(blk, 6U, 2U, rot);
        const uint32_t epBase = (rot == 0U) ? 50U : (8U + (rot - 1U) * 14U);
        const uint32_t epBits = (rot == 0U) ? 8U : 7U;
        const uint32_t epMax = (1U << epBits) - 1U;
        const uint32_t idxStart = (rot == 0U) ? 97U : 66U;
        writeBits(blk, epBase, epBits, epMax);
        writeBits(blk, epBase + epBits, epBits, epMax);
        Require(Bc7BlockAlphaOpaque(blk) && refBc7Opaque(blk),
                "BC7 mode 5 max endpoints report opaque across all rotations");
        // Mixed: e0=255, e1=254 (rot==0) or 253 (rot>0); index 0 -> 255, index 3 -> <255.
        writeBits(blk, epBase + epBits, epBits, epMax - 1U);
        Require(Bc7BlockAlphaOpaque(blk) && refBc7Opaque(blk),
                "BC7 mode 5 mixed endpoints with all index 0 report opaque");
        writeBits(blk, idxStart + 1U + 14U * 2U, 2U, 3U);
        Require(!Bc7BlockAlphaOpaque(blk) && !refBc7Opaque(blk),
                "BC7 mode 5 texel 15 selecting non-255 endpoint reports non-opaque");
    }

    // 1d. BC7 Mode 7 (all 64 2-subset partitions & anchors).
    for (uint32_t part = 0U; part < 64U; ++part) {
        uint8_t blk[16] = {};
        writeBits(blk, 0U, 8U, 0x80U);
        writeBits(blk, 8U, 6U, part);
        // Set all 4 alpha endpoints (bits 74..93) and all 4 P-bits (bits 94..97) to max -> 255.
        writeBits(blk, 74U, 20U, 0xFFFFFU);
        writeBits(blk, 94U, 4U, 0xFU);
        Require(Bc7BlockAlphaOpaque(blk) && refBc7Opaque(blk),
                "BC7 mode 7 all-255 endpoints report opaque for all 64 partitions");
        // Drop subset 1 endpoint 1 P-bit (bit 97) -> a3 = 251 < 255; all indices 0 -> still opaque!
        writeBits(blk, 97U, 1U, 0U);
        Require(Bc7BlockAlphaOpaque(blk) && refBc7Opaque(blk),
                "BC7 mode 7 mixed subset 1 with all index 0 reports opaque");
        // Set all 30 index bits (98..127) to 1s -> non-anchor texels get index 3 (subset 1 gets 251) -> false!
        writeBits(blk, 98U, 30U, 0x3FFFFFFFU);
        Require(Bc7BlockAlphaOpaque(blk) == refBc7Opaque(blk),
                "BC7 mode 7 non-zero index bits match reference decoder across all 64 partitions");
        // Drop subset 0 both P-bits -> a0=251, a1=251 -> must be false even with all indices 0.
        writeBits(blk, 94U, 2U, 0U);
        writeBits(blk, 98U, 30U, 0U);
        Require(!Bc7BlockAlphaOpaque(blk) && !refBc7Opaque(blk),
                "BC7 mode 7 subset 0 both endpoints < 255 reports non-opaque");
    }

    // 1e. Deterministic PRNG fuzz across 2,000 BC7 blocks (modes 0..8) against decode_bc7.
    {
        uint64_t rng = 0x9E3779B97F4A7C15ULL;
        auto nextU32 = [&]() -> uint32_t {
            rng ^= rng >> 12U;
            rng ^= rng << 25U;
            rng ^= rng >> 27U;
            return static_cast<uint32_t>((rng * 0x2545F4914F6CDD1DULL) >> 32U);
        };
        static constexpr uint8_t kModeHeads[9] = {
            0x01U, 0x02U, 0x04U, 0x08U, 0x10U, 0x20U, 0x40U, 0x80U, 0x00U,
        };
        for (uint32_t iter = 0U; iter < 2000U; ++iter) {
            uint8_t blk[16];
            for (uint32_t b = 0U; b < 16U; ++b) {
                const uint32_t r = nextU32();
                // Bias half the iterations toward high endpoint bits to exercise borderline 255/254 cases.
                blk[b] = ((iter & 1U) != 0U)
                             ? static_cast<uint8_t>(r | (nextU32() & 0xFCU))
                             : static_cast<uint8_t>(r & 0xFFU);
            }
            const uint8_t mh = kModeHeads[iter % 9U];
            if (mh == 0U || mh == 0x80U) {
                blk[0] = mh;
            } else {
                const uint8_t lowMask = static_cast<uint8_t>((mh << 1U) - 1U);
                blk[0] = static_cast<uint8_t>((blk[0] & static_cast<uint8_t>(~lowMask)) | mh);
            }
            Require(Bc7BlockAlphaOpaque(blk) == refBc7Opaque(blk),
                    "BC7 fuzz block opacity must match decode_bc7 bit-exactly");
        }
    }

    // 1f. BC3 opacity prover (8-value, 6-value including pal[6]=0 & pal[7]=255, multi-mip, and fuzz).
    {
        std::vector<uint8_t> opaqueGrad(8U * 8U * 4U, 255U);
        std::vector<uint8_t> transGrad(8U * 8U * 4U, 255U);
        transGrad[3U] = 254U;
        std::vector<uint8_t> bc3Opaque, bc3Trans;
        Require(EncodeRgba8ToBc3(opaqueGrad.data(), 8U, 8U, bc3Opaque), "BC3 opaque encode");
        Require(EncodeRgba8ToBc3(transGrad.data(), 8U, 8U, bc3Trans), "BC3 translucent encode");
        Require(Bc3LevelsAlphaOpaque(bc3Opaque, nullptr), "BC3 encoded opaque reports true");
        Require(!Bc3LevelsAlphaOpaque(bc3Trans, nullptr), "BC3 encoded alpha=254 reports false");
        const std::vector<std::vector<uint8_t>> mipsOk{bc3Opaque};
        const std::vector<std::vector<uint8_t>> mipsBad{bc3Trans};
        Require(Bc3LevelsAlphaOpaque(bc3Opaque, &mipsOk), "BC3 all-opaque multi-mip reports true");
        Require(!Bc3LevelsAlphaOpaque(bc3Opaque, &mipsBad), "BC3 translucent mip 1 reports false");
        const std::vector<uint8_t> badLen(15U, 0xFFU);
        Require(!Bc3LevelsAlphaOpaque({}, nullptr), "BC3 empty span reports false");
        Require(!Bc3LevelsAlphaOpaque(badLen, nullptr), "BC3 non-16B-aligned span reports false");

        // Soundness corner cases: a0=255, a1=255 takes 6-value branch where pal[6] == 0!
        uint8_t bc3Corner[16] = {};
        bc3Corner[0] = 255U;
        bc3Corner[1] = 255U;
        Require(Bc3BlockAlphaOpaque(bc3Corner) && refBc3Opaque(bc3Corner),
                "BC3 a0=255,a1=255 all index 0 reports opaque");
        bc3Corner[2] = 6U; // texel 0 -> index 6 -> alpha 0!
        Require(!Bc3BlockAlphaOpaque(bc3Corner) && !refBc3Opaque(bc3Corner),
                "BC3 a0=255,a1=255 with index 6 (pal[6]==0) MUST report non-opaque");
        bc3Corner[2] = 7U; // texel 0 -> index 7 -> alpha 255!
        Require(Bc3BlockAlphaOpaque(bc3Corner) && refBc3Opaque(bc3Corner),
                "BC3 a0=255,a1=255 with index 7 (pal[7]==255) reports opaque");

        // a0=0, a1=0 with all 16 indices == 7 (pal[7]==255) -> opaque; flip one to 0 -> false.
        std::memset(bc3Corner, 0, sizeof(bc3Corner));
        std::memset(bc3Corner + 2U, 0xFF, 6U); // all 48 index bits = 1 -> all 16 indices == 7
        Require(Bc3BlockAlphaOpaque(bc3Corner) && refBc3Opaque(bc3Corner),
                "BC3 a0=0,a1=0 with all indices 7 (pal[7]==255) reports opaque");
        bc3Corner[7] &= 0x1FU; // texel 15 -> index 0 (alpha 0)
        Require(!Bc3BlockAlphaOpaque(bc3Corner) && !refBc3Opaque(bc3Corner),
                "BC3 a0=0,a1=0 with texel 15 index 0 reports non-opaque");

        // a0=255, a1=254 (8-value branch): all index 0 -> opaque; index 2 -> 254 -> false.
        std::memset(bc3Corner, 0, sizeof(bc3Corner));
        bc3Corner[0] = 255U;
        bc3Corner[1] = 254U;
        Require(Bc3BlockAlphaOpaque(bc3Corner) && refBc3Opaque(bc3Corner),
                "BC3 a0=255,a1=254 all index 0 reports opaque");
        bc3Corner[2] = 2U;
        Require(!Bc3BlockAlphaOpaque(bc3Corner) && !refBc3Opaque(bc3Corner),
                "BC3 a0=255,a1=254 with index 2 (254) reports non-opaque");

        // 1,000-block BC3 PRNG fuzz against decode_bc3.
        uint64_t rng = 0xD1B54A32D192ED03ULL;
        auto nextU32 = [&]() -> uint32_t {
            rng ^= rng >> 12U;
            rng ^= rng << 25U;
            rng ^= rng >> 27U;
            return static_cast<uint32_t>((rng * 0x2545F4914F6CDD1DULL) >> 32U);
        };
        for (uint32_t iter = 0U; iter < 1000U; ++iter) {
            uint8_t blk[16] = {};
            const uint32_t modePick = iter % 5U;
            if (modePick == 0U) {
                blk[0] = 255U;
                blk[1] = static_cast<uint8_t>(253U + (nextU32() % 3U));
            } else if (modePick == 1U) {
                blk[0] = static_cast<uint8_t>(nextU32() & 0xFFU);
                blk[1] = 255U;
            } else if (modePick == 2U) {
                blk[0] = static_cast<uint8_t>(nextU32() & 0xFFU);
                blk[1] = static_cast<uint8_t>(nextU32() & 0xFFU);
            } else if (modePick == 3U) {
                blk[0] = 0U;
                blk[1] = 0U;
            } else {
                blk[0] = 255U;
                blk[1] = 255U;
            }
            for (uint32_t b = 2U; b < 8U; ++b) {
                blk[b] = (modePick == 3U) ? static_cast<uint8_t>(0xFFU ^ ((nextU32() & 31U) == 0U ? 1U : 0U))
                                          : static_cast<uint8_t>(nextU32() & 0xFFU);
            }
            Require(Bc3BlockAlphaOpaque(blk) == refBc3Opaque(blk),
                    "BC3 fuzz block opacity must match decode_bc3 bit-exactly");
        }
    }

    // 2. Mode 6 non-constant opaque (a0=255, a1=255): must report opaque.
    {
        std::vector<uint8_t> opaqueGrad(16U * 16U * 4U);
        for (uint32_t i = 0U; i < 16U * 16U; ++i) {
            opaqueGrad[i * 4U + 0U] = static_cast<uint8_t>((i * 11U) & 0xFFU);
            opaqueGrad[i * 4U + 1U] = static_cast<uint8_t>((i * 23U + 40U) & 0xFFU);
            opaqueGrad[i * 4U + 2U] = static_cast<uint8_t>((255U - i) & 0xFFU);
            opaqueGrad[i * 4U + 3U] = 255U;
        }
        std::vector<uint8_t> bc7;
        Require(EncodeRgba8ToBc7(opaqueGrad.data(), 16U, 16U, bc7), "BC7 opaque grad encode");
        Require(Bc7LevelsAlphaOpaque(bc7, nullptr), "BC7 non-constant opaque reports true");
    }

    // 3. Mode 6 constant block with even RGB channels (a0=255, a1=254, idx=7)
    //    and all-odd constant block (a0=255, a1=255, idx=0): both must report opaque.
    {
        std::vector<uint8_t> solidEven(4U * 4U * 4U);
        std::vector<uint8_t> solidOdd(4U * 4U * 4U);
        for (uint32_t i = 0U; i < 16U; ++i) {
            solidEven[i * 4U + 0U] = 132U;
            solidEven[i * 4U + 1U] = 200U;
            solidEven[i * 4U + 2U] = 44U;
            solidEven[i * 4U + 3U] = 255U;
            solidOdd[i * 4U + 0U] = 65U;
            solidOdd[i * 4U + 1U] = 129U;
            solidOdd[i * 4U + 2U] = 193U;
            solidOdd[i * 4U + 3U] = 255U;
        }
        std::vector<uint8_t> bc7Even, bc7Odd;
        Require(EncodeRgba8ToBc7(solidEven.data(), 4U, 4U, bc7Even), "BC7 solid even encode");
        Require(EncodeRgba8ToBc7(solidOdd.data(), 4U, 4U, bc7Odd), "BC7 solid odd encode");
        Require(bc7Even.size() == 16U && Bc7BlockAlphaOpaque(bc7Even.data()),
                "BC7 constant even-channel block (a0=255,a1=254,idx=7) reports opaque");
        Require(bc7Odd.size() == 16U && Bc7BlockAlphaOpaque(bc7Odd.data()),
                "BC7 constant odd-channel block reports opaque");

        // Flip texel 1's 4-bit index from 7 to 8 (bits 68..71 -> hi bits 4..7):
        // at a0=255, a1=254, weight[8]=34 decodes alpha to 254, so must report false.
        std::vector<uint8_t> tampered = bc7Even;
        tampered[8] = static_cast<uint8_t>((tampered[8] & 0x0FU) | (8U << 4U));
        Require(!Bc7BlockAlphaOpaque(tampered.data()),
                "BC7 mode 6 (a0=255,a1=254) with index 8 reports non-opaque");
    }

    // 4. Mode 6 translucent block and multi-mip chain with translucent mip 1.
    {
        std::vector<uint8_t> opaqueBase(8U * 8U * 4U, 255U);
        std::vector<uint8_t> opaqueMip1(4U * 4U * 4U, 255U);
        std::vector<uint8_t> transMip1(4U * 4U * 4U, 255U);
        transMip1[3U] = 128U;
        std::vector<uint8_t> bc7Base, bc7OpaqueMip, bc7TransMip;
        Require(EncodeRgba8ToBc7(opaqueBase.data(), 8U, 8U, bc7Base), "BC7 base encode");
        Require(EncodeRgba8ToBc7(opaqueMip1.data(), 4U, 4U, bc7OpaqueMip), "BC7 opaque mip encode");
        Require(EncodeRgba8ToBc7(transMip1.data(), 4U, 4U, bc7TransMip), "BC7 translucent mip encode");
        Require(!Bc7LevelsAlphaOpaque(bc7TransMip, nullptr), "BC7 translucent block reports false");
        const std::vector<std::vector<uint8_t>> mipsOpaque{bc7OpaqueMip};
        const std::vector<std::vector<uint8_t>> mipsTrans{bc7TransMip};
        Require(Bc7LevelsAlphaOpaque(bc7Base, &mipsOpaque), "BC7 all-opaque multi-mip reports true");
        Require(!Bc7LevelsAlphaOpaque(bc7Base, &mipsTrans),
                "BC7 multi-mip with translucent mip 1 reports false");
        const std::vector<uint8_t> badLen(15U, 0x01U);
        Require(!Bc7LevelsAlphaOpaque({}, nullptr), "BC7 empty span reports false");
        Require(!Bc7LevelsAlphaOpaque(badLen, nullptr), "BC7 non-16B-aligned span reports false");
    }
}

void TestUiRgba8SbtFormatAndCache() {
    using namespace Sm3dl::Renderer;
    Require(SbtFormatBlockBytes(kSbtFormatRgba8) == 4U, "kSbtFormatRgba8 block bytes is 4");
    Require(SbtFormatIsUncompressed(kSbtFormatRgba8), "kSbtFormatRgba8 is uncompressed");
    Require(!SbtFormatIsUncompressed(kSbtFormatBc1Rgb) &&
                !SbtFormatIsUncompressed(kSbtFormatBc3Rgba) &&
                !SbtFormatIsUncompressed(kSbtFormatBc7Rgba),
            "BC formats are not uncompressed");
    Require(SbtFormatBlockBytes(99U) == 0U, "unknown SBT format returns 0 block bytes");
    Require(SbtMipLevelBytes(257U, 131U, SbtFormatBlockBytes(kSbtFormatRgba8)) ==
                257ULL * 131ULL * 4ULL,
            "non-mul-4 RGBA8 mip bytes exact");
    Require(SbtTotalPayloadBytes(257U, 131U, 1U, 4U) == 257ULL * 131ULL * 4ULL,
            "non-mul-4 RGBA8 total payload bytes exact");

    const uint32_t worldFlags = MakeSbtEncodeFlags(true, 0U, 2048U);
    const uint32_t uiFlags = MakeSbtEncodeFlags(
        true, 0U, 2048U, false, false, false, false, /*uiProcessed=*/true);
    Require((worldFlags & kSbtEncodeFlagUiProcessed) == 0U, "world flags omit uiProcessed bit");
    Require((uiFlags & kSbtEncodeFlagUiProcessed) != 0U, "UI flags set uiProcessed bit");

    const uint64_t baseHash = SbtCanonicalPathHash("ui/hud_atlas.png");
    const uint64_t uiHashA = SbtUiCachePathHash(baseHash, 256U, 256U, 0U, 1024U, true, false);
    const uint64_t uiHashB = SbtUiCachePathHash(baseHash, 512U, 256U, 0U, 1024U, true, false);
    const uint64_t uiHashC = SbtUiCachePathHash(baseHash, 256U, 256U, 1U, 1024U, true, false);
    const uint64_t uiHashD = SbtUiCachePathHash(baseHash, 256U, 256U, 0U, 2048U, true, false);
    const uint64_t uiHashE = SbtUiCachePathHash(baseHash, 256U, 256U, 0U, 1024U, false, false);
    const uint64_t uiHashF = SbtUiCachePathHash(baseHash, 256U, 256U, 0U, 1024U, true, true);
    Require(uiHashA != baseHash, "UI cache hash isolated from world base path hash");
    Require(uiHashA != uiHashB && uiHashA != uiHashC && uiHashA != uiHashD &&
                uiHashA != uiHashE && uiHashA != uiHashF,
            "UI cache hash distinguishes native dims, format, cap, and mode");

    const std::filesystem::path tmpDir =
        std::filesystem::temp_directory_path() / "sm3dl_sbt_ui_rgba8_test";
    std::error_code ec;
    std::filesystem::remove_all(tmpDir, ec);
    std::filesystem::create_directories(tmpDir, ec);

    // Non-multiple-of-4 RGBA8 UI texture round-trip.
    constexpr uint32_t kW = 258U;
    constexpr uint32_t kH = 262U;
    std::vector<uint8_t> uiPixels;
    FillPseudoRandomRgba(uiPixels, kW, kH, true, 0x77AA3311U);
    SbtFileHeader hdr{};
    hdr.Format = kSbtFormatRgba8;
    hdr.MipCount = 1U;
    hdr.Width = kW;
    hdr.Height = kH;
    hdr.SrcFileSize = 123456U;
    hdr.SrcMtimeSec = 1700001111LL;
    hdr.SrcPathHash = uiHashA;
    hdr.EncodeFlags = uiFlags;
    hdr.PayloadBytes = uiPixels.size();

    uint64_t writtenBytes = 0U;
    Require(WriteSbtFileAtomic(tmpDir, uiHashA, hdr, uiPixels, &writtenBytes),
            "WriteSbtFileAtomic UI RGBA8 non-mul-4");
    Require(writtenBytes == 64ULL + uiPixels.size(), "UI RGBA8 written size exact");
    Require(HasFreshSbtHeader(tmpDir, uiHashA, hdr.SrcFileSize, hdr.SrcMtimeSec, uiFlags, false),
            "HasFreshSbtHeader accepts UI RGBA8 non-mul-4");
    Require(!HasFreshSbtHeader(tmpDir, uiHashA, hdr.SrcFileSize, hdr.SrcMtimeSec, worldFlags, false),
            "HasFreshSbtHeader rejects world flags on UI RGBA8 entry");

    SbtLoadedTexture loaded{};
    Require(TryLoadSbtFile(tmpDir, uiHashA, hdr.SrcFileSize, hdr.SrcMtimeSec, uiFlags, false, loaded),
            "TryLoadSbtFile loads UI RGBA8 non-mul-4");
    Require(loaded.Format == kSbtFormatRgba8 && loaded.Width == kW && loaded.Height == kH,
            "loaded UI RGBA8 metadata exact");
    Require(loaded.BasePixels != nullptr && *loaded.BasePixels == uiPixels,
            "loaded UI RGBA8 base pixels bit-exact");
    Require(loaded.ExtraMips == nullptr, "UI RGBA8 base-only load has no extra mips");

    // Verify unknown format ID (simulating an older reader encountering a newer format ID) is rejected.
    SbtFileHeader badFmtHdr = hdr;
    badFmtHdr.Format = 99U;
    const uint64_t badHash = SbtCanonicalPathHash("ui/bad_fmt.png");
    badFmtHdr.SrcPathHash = badHash;
    Require(WriteSbtFileAtomic(tmpDir, badHash, badFmtHdr, uiPixels), "write unknown format header");
    SbtLoadedTexture badLoaded{};
    Require(!HasFreshSbtHeader(tmpDir, badHash, hdr.SrcFileSize, hdr.SrcMtimeSec, uiFlags, false) &&
                !TryLoadSbtFile(tmpDir, badHash, hdr.SrcFileSize, hdr.SrcMtimeSec, uiFlags, false, badLoaded),
            "unknown format ID cleanly rejected");

    // Quick 1024x1024 RGBA8 write + read throughput sanity check.
    std::vector<uint8_t> bigUi;
    FillPseudoRandomRgba(bigUi, 1024U, 1024U, true, 0x11223344U);
    SbtFileHeader bigHdr{};
    bigHdr.Format = kSbtFormatRgba8;
    bigHdr.MipCount = 1U;
    bigHdr.Width = 1024U;
    bigHdr.Height = 1024U;
    bigHdr.SrcFileSize = 999999U;
    bigHdr.SrcMtimeSec = 1700002222LL;
    bigHdr.SrcPathHash = uiHashB;
    bigHdr.EncodeFlags = uiFlags;
    bigHdr.PayloadBytes = bigUi.size();
    const auto wt0 = std::chrono::steady_clock::now();
    Require(WriteSbtFileAtomic(tmpDir, uiHashB, bigHdr, bigUi), "write 1024x1024 UI RGBA8");
    const auto wt1 = std::chrono::steady_clock::now();
    SbtLoadedTexture bigLoaded{};
    Require(TryLoadSbtFile(tmpDir, uiHashB, bigHdr.SrcFileSize, bigHdr.SrcMtimeSec, uiFlags, false, bigLoaded),
            "read 1024x1024 UI RGBA8");
    const auto wt2 = std::chrono::steady_clock::now();
    Require(bigLoaded.BasePixels != nullptr && *bigLoaded.BasePixels == bigUi,
            "1024x1024 UI RGBA8 round-trip bit-exact");
    std::printf("sm3dl_sbt_texture_cache_tests: 1024x1024 UI RGBA8 write=%.2f ms, read=%.2f ms\n",
                std::chrono::duration<double, std::milli>(wt1 - wt0).count(),
                std::chrono::duration<double, std::milli>(wt2 - wt1).count());

    std::filesystem::remove_all(tmpDir, ec);
}

void TestEnforceSbtCacheQuotaProtectsSessionHashes() {
    using namespace Sm3dl::Renderer;
    const auto suffix = std::chrono::steady_clock::now().time_since_epoch().count();
    const std::filesystem::path tmpDir =
        std::filesystem::temp_directory_path() / ("sm3dl_sbt_quota_protect_" + std::to_string(suffix));
    std::error_code ec;
    std::filesystem::remove_all(tmpDir, ec);
    std::filesystem::create_directories(tmpDir, ec);

    const uint64_t hashOldestProtected = 0x1111222233334444ULL;
    const uint64_t hashMiddleEvict = 0x5555666677778888ULL;
    const uint64_t hashNewestKeep = 0x9999aaaabbbbccccULL;
    const std::filesystem::path pOldest = tmpDir / SbtCacheFilename(hashOldestProtected);
    const std::filesystem::path pMiddle = tmpDir / SbtCacheFilename(hashMiddleEvict);
    const std::filesystem::path pNewest = tmpDir / SbtCacheFilename(hashNewestKeep);

    const std::vector<char> blob(4096U, 'x');
    for (const auto& path : {pOldest, pMiddle, pNewest}) {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out.write(blob.data(), static_cast<std::streamsize>(blob.size()));
    }
    const auto now = std::filesystem::file_time_type::clock::now();
    std::filesystem::last_write_time(pOldest, now - std::chrono::seconds(300), ec);
    std::filesystem::last_write_time(pMiddle, now - std::chrono::seconds(200), ec);
    std::filesystem::last_write_time(pNewest, now - std::chrono::seconds(100), ec);

    const std::unordered_set<uint64_t> protectedHashes{hashOldestProtected};
    const uint64_t remaining = EnforceSbtCacheQuota(tmpDir, 8192U, &protectedHashes);
    Require(remaining == 8192U, "quota enforcement leaves 8192 bytes across protected + newest");
    Require(std::filesystem::exists(pOldest), "protected oldest session hash is never evicted");
    Require(!std::filesystem::exists(pMiddle), "oldest unprotected hash is evicted first");
    Require(std::filesystem::exists(pNewest), "newer unprotected hash stays within quota");

    const uint64_t remainingTight = EnforceSbtCacheQuota(tmpDir, 2048U, &protectedHashes);
    Require(remainingTight == 4096U, "tight quota evicts all unprotected entries while retaining protected");
    Require(std::filesystem::exists(pOldest) && !std::filesystem::exists(pNewest),
            "protected hash survives even when alone above maxBytes");

    std::filesystem::remove_all(tmpDir, ec);
}

void Benchmark1024x1024() {
    using namespace Sm3dl::Renderer;
    constexpr uint32_t kDim = 1024U;
    std::vector<uint8_t> imgOpaque, imgAlpha;
    FillPseudoRandomRgba(imgOpaque, kDim, kDim, false, 0xA1B2C3D4U);
    FillPseudoRandomRgba(imgAlpha, kDim, kDim, true, 0x56789ABCU);
    std::vector<uint8_t> outBc1, outBc3, outBc7, outBc1Scalar, outBc3Scalar, outBc7Scalar;

    const auto t0 = std::chrono::steady_clock::now();
    Require(EncodeRgba8ToBc1(imgOpaque.data(), kDim, kDim, outBc1), "bench 1024x1024 BC1");
    const auto t1 = std::chrono::steady_clock::now();
    Require(EncodeRgba8ToBc3(imgAlpha.data(), kDim, kDim, outBc3), "bench 1024x1024 BC3");
    const auto t2 = std::chrono::steady_clock::now();
    Require(EncodeRgba8ToBc7(imgOpaque.data(), kDim, kDim, outBc7), "bench 1024x1024 BC7");
    const auto t3 = std::chrono::steady_clock::now();
    Require(EncodeRgba8ToBc1Scalar(imgOpaque.data(), kDim, kDim, outBc1Scalar), "bench 1024x1024 BC1 scalar");
    const auto t4 = std::chrono::steady_clock::now();
    Require(EncodeRgba8ToBc3Scalar(imgAlpha.data(), kDim, kDim, outBc3Scalar), "bench 1024x1024 BC3 scalar");
    const auto t5 = std::chrono::steady_clock::now();
    Require(EncodeRgba8ToBc7Scalar(imgOpaque.data(), kDim, kDim, outBc7Scalar), "bench 1024x1024 BC7 scalar");
    const auto t6 = std::chrono::steady_clock::now();

    Require(outBc1 == outBc1Scalar, "1024x1024 BC1 NEON == scalar bit parity");
    Require(outBc3 == outBc3Scalar, "1024x1024 BC3 NEON == scalar bit parity");
    Require(outBc7 == outBc7Scalar, "1024x1024 BC7 NEON == scalar bit parity");

    const double bc1Ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double bc3Ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    const double bc7Ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
    const double bc1ScalarMs = std::chrono::duration<double, std::milli>(t4 - t3).count();
    const double bc3ScalarMs = std::chrono::duration<double, std::milli>(t5 - t4).count();
    const double bc7ScalarMs = std::chrono::duration<double, std::milli>(t6 - t5).count();
    std::printf("sm3dl_sbt_texture_cache_tests: 1024x1024 BC1=%.2f ms (scalar=%.2f ms), BC3=%.2f ms (scalar=%.2f ms), BC7=%.2f ms (scalar=%.2f ms)\n",
                bc1Ms, bc1ScalarMs, bc3Ms, bc3ScalarMs, bc7Ms, bc7ScalarMs);
}

} // namespace

int main() {
    TestBc1QualityAndParity();
    TestBc3QualityAndParity();
    TestBc7QualityAndParity();
    TestBc7AlphaOpaqueDetection();
    TestSbtFormatAndDiskCache();
    TestUiRgba8SbtFormatAndCache();
    TestEnforceSbtCacheQuotaProtectsSessionHashes();
    Benchmark1024x1024();
    if (gFailures != 0) {
        std::fprintf(stderr, "sm3dl_sbt_texture_cache_tests: %d failure(s)\n", gFailures);
        return 1;
    }
    std::puts("sm3dl_sbt_texture_cache_tests: ok");
    return 0;
}
