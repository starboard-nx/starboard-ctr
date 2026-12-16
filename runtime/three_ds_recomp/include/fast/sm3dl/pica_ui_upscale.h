#pragma once

// Built-in edge-directed upscaler for 3DS 2D UI, fonts, and full-screen 2D
// artwork (title screens, menus, postcards) when no custom HD texture pack
// supplies a replacement for that texture.
//
// Design goals:
// - Zero UV shift: evaluates output sub-pixels at exact centered quadrant
//   positions (x +- 0.25, y +- 0.25) so texture atlas cells and font glyphs
//   keep exact texel boundaries with zero seam bleed.
// - Halo-free alpha: operates in premultiplied RGBA, clamps bicubic values to
//   the local 2x2 min/max (anti-ringing), applies local-min/max-clamped
//   contrast-adaptive sharpening (CAS), and bleeds RGB into adjacent alpha=0
//   border texels so GPU bilinear magnification never pulls dark fringes.
// - Crisp diagonal reconstruction: detects both anti-diagonal corners and main
//   diagonal thin ridges (including alpha-only LA4/LA8 font glyphs) and blends
//   continuously along the detected edge without oil-painting blobs.
// - Fast on Switch Cortex-A57: runs once per unique texture on upload (never
//   per frame), uses a 2-texel padded scratch buffer (branchless inner loop),
//   and fast-paths fully transparent or flat 2x2 tiles.

#include <algorithm>
#include <array>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if defined(__SWITCH__)
#include "fast/backends/gfx_deko3d.h"
#include <switch.h>
#endif

namespace Fast::Sm3dl {

struct PicaUiUpscaleResult {
    uint32_t Width = 0;
    uint32_t Height = 0;
    uint32_t Scale = 1;
    std::vector<uint8_t> Rgba8;
};

// Choose a memory-safe integer scale factor (1, 2, or 4) for a 2D UI or
// artwork texture. Tiny utility ramps/wipes (<16 on either side) and already
// large (>512 or >128K texels) textures stay at 1x.
[[nodiscard]] inline uint32_t PicaUiUpscaleFactor(uint32_t width, uint32_t height, uint32_t mipLevels) noexcept {
    if (mipLevels > 1U || width < 16U || height < 16U || width > 512U || height > 512U) {
        return 1U;
    }
    const uint64_t texels = static_cast<uint64_t>(width) * static_cast<uint64_t>(height);
    if (texels > 131072ULL) {
        return 1U;
    }
    // Small and medium HUD icons, coins, buttons, UI sprite sheets (<=128x128 / 256x64):
    // 4x puts them at native 1080p density (64x64 -> 256x256 = 256 KiB,
    // 128x128 -> 512x512 = 1 MiB).
    if (texels <= 16384ULL && width <= 256U && height <= 256U) {
        return 4U;
    }
    // Larger UI atlases (256x128, 256x256) and 512x256 full-screen artwork (postcards):
    // 2x doubles resolution cleanly while staying fast and well within VRAM budget.
    return 2U;
}

[[nodiscard]] inline bool ParsePicaUiUpscaleSetting(const std::string& text, bool fallback) noexcept {
    for (const char c : text) {
        if (c == '1' || c == 'y' || c == 'Y' || c == 't' || c == 'T') {
            return true;
        }
        if (c == '0' || c == 'n' || c == 'N' || c == 'f' || c == 'F') {
            return false;
        }
        if (c != ' ' && c != '\t' && c != '\r' && c != '\n') {
            break;
        }
    }
    return fallback;
}

[[nodiscard]] inline bool PicaUiUpscaleConfigured() {
    static const bool enabled = [] {
#if defined(__SWITCH__)
        constexpr bool kDefault = true;
        std::ifstream file(Fast::Deko3d::SwitchPath("config/ui_upscale"));
        std::string text;
        if (!file || !std::getline(file, text)) {
            return kDefault;
        }
        return ParsePicaUiUpscaleSetting(text, kDefault);
#else
        const char* value = std::getenv("SM3DL_UI_UPSCALE");
        return value == nullptr ? true : ParsePicaUiUpscaleSetting(value, true);
#endif
    }();
    return enabled;
}

namespace Detail {

struct Px4 {
    float r = 0.0F;
    float g = 0.0F;
    float b = 0.0F;
    float a = 0.0F;
};

[[nodiscard]] inline Px4 operator+(Px4 x, Px4 y) noexcept {
    return {x.r + y.r, x.g + y.g, x.b + y.b, x.a + y.a};
}
[[nodiscard]] inline Px4 operator*(Px4 x, float s) noexcept {
    return {x.r * s, x.g * s, x.b * s, x.a * s};
}
[[nodiscard]] inline Px4 LerpPx(Px4 x, Px4 y, float t) noexcept {
    const float u = 1.0F - t;
    return {x.r * u + y.r * t, x.g * u + y.g * t, x.b * u + y.b * t, x.a * u + y.a * t};
}
[[nodiscard]] inline Px4 MinPx(Px4 x, Px4 y) noexcept {
    return {std::min(x.r, y.r), std::min(x.g, y.g), std::min(x.b, y.b), std::min(x.a, y.a)};
}
[[nodiscard]] inline Px4 MaxPx(Px4 x, Px4 y) noexcept {
    return {std::max(x.r, y.r), std::max(x.g, y.g), std::max(x.b, y.b), std::max(x.a, y.a)};
}
[[nodiscard]] inline Px4 ClampPx(Px4 v, Px4 lo, Px4 hi) noexcept {
    return {std::clamp(v.r, lo.r, hi.r), std::clamp(v.g, lo.g, hi.g), std::clamp(v.b, lo.b, hi.b),
            std::clamp(v.a, lo.a, hi.a)};
}

// Squared perceptual distance in premultiplied RGBA space (avoids sqrt in hot loops).
[[nodiscard]] inline float PerceptualDistSq(Px4 x, Px4 y) noexcept {
    const float dr = x.r - y.r;
    const float dg = x.g - y.g;
    const float db = x.b - y.b;
    const float da = x.a - y.a;
    const float dy = 0.299F * dr + 0.587F * dg + 0.114F * db;
    const float du = db - dy;
    const float dv = dr - dy;
    return dy * dy * 2.0F + du * du * 0.5F + dv * dv * 0.5F + da * da * 2.5F;
}

[[nodiscard]] inline float PerceptualDist(Px4 x, Px4 y) noexcept {
    return std::sqrt(PerceptualDistSq(x, y));
}

[[nodiscard]] inline bool NearlyEqualPx(Px4 x, Px4 y) noexcept {
    constexpr float kEps = 1.0F / 510.0F;
    return std::abs(x.r - y.r) <= kEps && std::abs(x.g - y.g) <= kEps &&
           std::abs(x.b - y.b) <= kEps && std::abs(x.a - y.a) <= kEps;
}

inline int32_t WrapOrClamp(int32_t coord, int32_t size, bool repeat) noexcept {
    if (repeat) {
        int32_t m = coord % size;
        return m < 0 ? m + size : m;
    }
    return std::clamp(coord, int32_t{0}, size - 1);
}

inline void BuildPaddedPremul(const std::vector<Px4>& src, uint32_t width, uint32_t height,
                              bool repeatS, bool repeatT, std::vector<Px4>& padded) {
    constexpr uint32_t kPad = 2U;
    const uint32_t pw = width + 2U * kPad;
    const uint32_t ph = height + 2U * kPad;
    padded.resize(static_cast<size_t>(pw) * ph);
    const auto iw = static_cast<int32_t>(width);
    const auto ih = static_cast<int32_t>(height);
    for (uint32_t py = 0U; py < ph; ++py) {
        const uint32_t sy = static_cast<uint32_t>(
            WrapOrClamp(static_cast<int32_t>(py) - static_cast<int32_t>(kPad), ih, repeatT));
        const Px4* srcRow = src.data() + static_cast<size_t>(sy) * width;
        Px4* dstRow = padded.data() + static_cast<size_t>(py) * pw;
        for (uint32_t px = 0U; px < kPad; ++px) {
            const uint32_t sx = static_cast<uint32_t>(
                WrapOrClamp(static_cast<int32_t>(px) - static_cast<int32_t>(kPad), iw, repeatS));
            dstRow[px] = srcRow[sx];
        }
        std::copy_n(srcRow, width, dstRow + kPad);
        for (uint32_t px = 0U; px < kPad; ++px) {
            const uint32_t sx = static_cast<uint32_t>(WrapOrClamp(iw + static_cast<int32_t>(px), iw, repeatS));
            dstRow[kPad + width + px] = srcRow[sx];
        }
    }
}

// One centered 2x edge-directed pass in premultiplied float RGBA.
// Output pixels lie at exact sub-pixel centers (x +- 0.25, y +- 0.25).
inline void Upscale2xPass(const std::vector<Px4>& src, uint32_t width, uint32_t height,
                          bool repeatS, bool repeatT, std::vector<Px4>& padded, std::vector<Px4>& dst) {
    BuildPaddedPremul(src, width, height, repeatS, repeatT, padded);
    constexpr int32_t kPad = 2;
    const int32_t pw = static_cast<int32_t>(width) + 2 * kPad;
    const uint32_t outW = width * 2U;
    const uint32_t outH = height * 2U;
    dst.resize(static_cast<size_t>(outW) * outH);

    // Exact Catmull-Rom 1D weights at t = 0.25 (sum = 128/128 = 1.0):
    //   w(-1) = -9/128, w(0) = 111/128, w(+1) = 29/128, w(+2) = -3/128.
    constexpr float kWm1 = -9.0F / 128.0F;
    constexpr float kW0 = 111.0F / 128.0F;
    constexpr float kWp1 = 29.0F / 128.0F;
    constexpr float kWp2 = -3.0F / 128.0F;

    for (uint32_t y = 0U; y < height; ++y) {
        const int32_t cy = static_cast<int32_t>(y) + kPad;
        Px4* outRow0 = dst.data() + static_cast<size_t>(y * 2U) * outW;
        Px4* outRow1 = outRow0 + outW;
        for (uint32_t x = 0U; x < width; ++x) {
            const int32_t cx = static_cast<int32_t>(x) + kPad;
            const Px4* center = padded.data() + static_cast<size_t>(cy) * pw + cx;
            const Px4 c00 = center[0];

            // Fast path: 3x3 neighborhood is fully transparent or flat.
            const Px4 nL = center[-1];
            const Px4 nR = center[1];
            const Px4 nU = center[-pw];
            const Px4 nD = center[pw];
            const Px4 nUL = center[-pw - 1];
            const Px4 nUR = center[-pw + 1];
            const Px4 nDL = center[pw - 1];
            const Px4 nDR = center[pw + 1];
            if (c00.a == 0.0F && nL.a == 0.0F && nR.a == 0.0F && nU.a == 0.0F && nD.a == 0.0F &&
                nUL.a == 0.0F && nUR.a == 0.0F && nDL.a == 0.0F && nDR.a == 0.0F) {
                outRow0[x * 2U] = {};
                outRow0[x * 2U + 1U] = {};
                outRow1[x * 2U] = {};
                outRow1[x * 2U + 1U] = {};
                continue;
            }
            if (NearlyEqualPx(c00, nL) && NearlyEqualPx(c00, nR) && NearlyEqualPx(c00, nU) &&
                NearlyEqualPx(c00, nD) && NearlyEqualPx(c00, nUL) && NearlyEqualPx(c00, nUR) &&
                NearlyEqualPx(c00, nDL) && NearlyEqualPx(c00, nDR)) {
                outRow0[x * 2U] = c00;
                outRow0[x * 2U + 1U] = c00;
                outRow1[x * 2U] = c00;
                outRow1[x * 2U + 1U] = c00;
                continue;
            }

            const auto evalQuadrant = [&](int32_t dx, int32_t dy) noexcept -> Px4 {
                const int32_t rowStep = dy * pw;
                const Px4* rM1 = center - rowStep;
                const Px4* r0 = center;
                const Px4* rP1 = center + rowStep;
                const Px4* rP2 = center + 2 * rowStep;

                const Px4 c10 = r0[dx];
                const Px4 c01 = rP1[0];
                const Px4 c11 = rP1[dx];

                // Anti-ringing 2x2 bounds.
                const Px4 lo = MinPx(MinPx(c00, c10), MinPx(c01, c11));
                const Px4 hi = MaxPx(MaxPx(c00, c10), MaxPx(c01, c11));

                // Separable Catmull-Rom at (dx*0.25, dy*0.25).
                const auto evalRow = [&](const Px4* r) noexcept -> Px4 {
                    return r[-dx] * kWm1 + r[0] * kW0 + r[dx] * kWp1 + r[2 * dx] * kWp2;
                };
                Px4 result = ClampPx(evalRow(rM1) * kWm1 + evalRow(r0) * kW0 +
                                     evalRow(rP1) * kWp1 + evalRow(rP2) * kWp2,
                                     lo, hi);

                // Directional diagonal edge reconstruction: smooths jagged 45 deg
                // contours and keeps thin 1px diagonal strokes unbroken.
                // Guard with cheap squared distance to skip sqrt on flat/axis-aligned edges.
                const float dHSq = PerceptualDistSq(c00, c10);
                const float dVSq = PerceptualDistSq(c00, c01);
                if (dHSq > 0.0049F && dVSq > 0.0049F) {
                    const float dAnti = PerceptualDist(c10, c01);
                    const float dMain = PerceptualDist(c00, c11);
                    if (dMain > dAnti + 0.04F) {
                        // Strong anti-diagonal boundary between c00 and (c10, c01).
                        const float ratio = (dMain - dAnti) / (dMain + dAnti + 1.0e-4F);
                        if (ratio > 0.28F) {
                            const Px4 diagColor = (c10 + c01) * 0.5F;
                            const Px4 dh = rM1[2 * dx];
                            const Px4 dv = rP2[-dx];
                            const float maxHV = std::sqrt(std::max(dHSq, dVSq)) + 1.0e-4F;
                            const float cont =
                                1.0F - std::min(1.0F, 0.5F * (PerceptualDist(diagColor, dh) +
                                                              PerceptualDist(diagColor, dv)) /
                                                          maxHV);
                            // Also require c11 to sit on the (c10, c01) side rather than
                            // forming an isolated 1px dot across a thin stroke.
                            const float fill =
                                1.0F - std::min(1.0F, PerceptualDist(diagColor, c11) / (dMain + 1.0e-4F));
                            // Exact geometric coverage of the (x+-0.25, y+-0.25) quadrant on a
                            // 45-degree boundary between c00 and (c10, c01) is the 50% midpoint.
                            const Px4 diagMid = (c00 + diagColor) * 0.5F;
                            const float blend =
                                std::clamp((ratio - 0.28F) * 1.45F, 0.0F, 0.90F) * (0.45F + 0.35F * cont + 0.20F * fill);
                            result = LerpPx(result, diagMid, blend);
                        }
                    } else if (dAnti > dMain + 0.04F) {
                        // Crisp main-diagonal ridge connecting c00 -> c11.
                        const float ratio = (dAnti - dMain) / (dAnti + dMain + 1.0e-4F);
                        if (ratio > 0.28F) {
                            const Px4 ridgeColor = LerpPx(c00, c11, 0.25F);
                            const float blend = std::clamp((ratio - 0.28F) * 1.20F, 0.0F, 0.78F);
                            result = LerpPx(result, ridgeColor, blend);
                        }
                    }
                }
                return ClampPx(result, lo, hi);
            };

            outRow0[x * 2U] = evalQuadrant(-1, -1);
            outRow0[x * 2U + 1U] = evalQuadrant(+1, -1);
            outRow1[x * 2U] = evalQuadrant(-1, +1);
            outRow1[x * 2U + 1U] = evalQuadrant(+1, +1);
        }
    }
}

// Directional shock-filter contour tightening (Kramer-Bruckner / Osher-Rudin):
// collapses blurry 4.5x magnification ramps across high-contrast UI outlines,
// glyphs, and ink lines into crisp ~1.2 px anti-aliased edges while leaving
// smooth painted shading gradients untouched (contrast guard) and keeping the
// exact edge centerline anti-aliased. Zero sqrt calls + fast flat-interior skip.
inline void ApplyEdgeShockStep(const std::vector<Px4>& src, uint32_t width, uint32_t height,
                               bool repeatS, bool repeatT, float stepScale, std::vector<Px4>& dst) {
    dst.resize(src.size());
    const auto iw = static_cast<int32_t>(width);
    const auto ih = static_cast<int32_t>(height);

    const auto processPixel = [&](Px4 e, Px4 tl, Px4 tc, Px4 tr, Px4 ml, Px4 mr, Px4 bl, Px4 bc,
                                  Px4 br) noexcept -> Px4 {
        // Fast flat-interior & smooth-gradient skip (~85-90% of pixels on UI sheets).
        const float dH = PerceptualDistSq(ml, mr);
        const float dV = PerceptualDistSq(tc, bc);
        const float dD1 = PerceptualDistSq(tl, br);
        const float dD2 = PerceptualDistSq(tr, bl);
        const float bestDiag = std::max(dD1, dD2) * 0.85F;
        if (std::max(std::max(dH, dV), bestDiag) <= 0.025F) {
            return e;
        }

        const Px4 mn = MinPx(MinPx(MinPx(tl, tc), MinPx(tr, ml)),
                             MinPx(MinPx(e, mr), MinPx(MinPx(bl, bc), br)));
        const Px4 mx = MaxPx(MaxPx(MaxPx(tl, tc), MaxPx(tr, ml)),
                             MaxPx(MaxPx(e, mr), MaxPx(MaxPx(bl, bc), br)));
        const float contrast = std::max({mx.r - mn.r, mx.g - mn.g, mx.b - mn.b, mx.a - mn.a});
        if (contrast <= 0.14F) {
            return e;
        }
        const float edgeStrength = std::clamp((contrast - 0.14F) * 2.2F, 0.0F, 1.0F);

        Px4 pA = ml;
        Px4 pB = mr;
        float bestSpanSq = dH;
        if (dV > bestSpanSq) {
            bestSpanSq = dV;
            pA = tc;
            pB = bc;
        }
        if (dD1 * 0.85F > bestSpanSq) {
            bestSpanSq = dD1 * 0.85F;
            pA = tl;
            pB = br;
        }
        if (dD2 * 0.85F > bestSpanSq) {
            bestSpanSq = dD2 * 0.85F;
            pA = tr;
            pB = bl;
        }

        const float distASq = PerceptualDistSq(e, pA);
        const float distBSq = PerceptualDistSq(e, pB);
        const float sumSq = distASq + distBSq + 1.0e-5F;
        // Squared-distance asymmetry has a natural flat zone near the 50% centerline
        // (preserving smooth 45-degree AA diagonals) while pulling blurry outer ramps
        // crisply into foreground/background with zero sqrt overhead.
        const float asym = std::abs(distASq - distBSq) / sumSq;
        const float asymPush = std::max(0.0F, (asym - 0.22F) / 0.78F);
        const float pull = std::clamp(stepScale * edgeStrength * asymPush, 0.0F, 0.62F);
        return distASq < distBSq ? LerpPx(e, pA, pull) : LerpPx(e, pB, pull);
    };

    for (uint32_t y = 0U; y < height; ++y) {
        const uint32_t ym1 = static_cast<uint32_t>(WrapOrClamp(static_cast<int32_t>(y) - 1, ih, repeatT));
        const uint32_t yp1 = static_cast<uint32_t>(WrapOrClamp(static_cast<int32_t>(y) + 1, ih, repeatT));
        const Px4* rowM = src.data() + static_cast<size_t>(ym1) * width;
        const Px4* rowC = src.data() + static_cast<size_t>(y) * width;
        const Px4* rowP = src.data() + static_cast<size_t>(yp1) * width;
        Px4* outRow = dst.data() + static_cast<size_t>(y) * width;

        // Left border pixel (x == 0).
        {
            const uint32_t xm1 = static_cast<uint32_t>(WrapOrClamp(-1, iw, repeatS));
            const uint32_t xp1 = width > 1U ? 1U : 0U;
            outRow[0] = processPixel(rowC[0], rowM[xm1], rowM[0], rowM[xp1], rowC[xm1], rowC[xp1],
                                     rowP[xm1], rowP[0], rowP[xp1]);
        }
        // Branchless hot interior loop (x = 1 .. width - 2).
        for (uint32_t x = 1U; x + 1U < width; ++x) {
            outRow[x] = processPixel(rowC[x], rowM[x - 1U], rowM[x], rowM[x + 1U], rowC[x - 1U], rowC[x + 1U],
                                     rowP[x - 1U], rowP[x], rowP[x + 1U]);
        }
        // Right border pixel (x == width - 1).
        if (width > 1U) {
            const uint32_t x = width - 1U;
            const uint32_t xp1 = static_cast<uint32_t>(WrapOrClamp(iw, iw, repeatS));
            outRow[x] = processPixel(rowC[x], rowM[x - 1U], rowM[x], rowM[xp1], rowC[x - 1U], rowC[xp1],
                                     rowP[x - 1U], rowP[x], rowP[xp1]);
        }
    }
}

// Local-min/max-clamped 5-tap Contrast-Adaptive Sharpening (zero ringing/halos).
inline void ApplyClampedCas(const std::vector<Px4>& src, uint32_t width, uint32_t height,
                            bool repeatS, bool repeatT, float strength, std::vector<Px4>& dst) {
    dst.resize(src.size());
    const float peak = -1.0F / std::lerp(8.0F, 5.0F, std::clamp(strength, 0.0F, 1.0F));
    const auto iw = static_cast<int32_t>(width);
    const auto ih = static_cast<int32_t>(height);

    const auto sharpenChannel = [&](float e, float b, float d, float f, float h) noexcept -> float {
        const float mn = std::min({e, b, d, f, h});
        const float mx = std::max({e, b, d, f, h});
        if (mx - mn <= 0.015F) {
            return e;
        }
        const float amp = std::sqrt(std::clamp(std::min(mn, 1.0F - mx) / std::max(mx, 1.0e-4F), 0.0F, 1.0F));
        const float w = amp * peak;
        const float denom = 1.0F + 4.0F * w;
        const float out = (e + w * (b + d + f + h)) / std::max(denom, 1.0e-4F);
        return std::clamp(out, mn, mx);
    };

    const auto processCas = [&](Px4 e, Px4 b, Px4 d, Px4 f, Px4 h) noexcept -> Px4 {
        if (PerceptualDistSq(e, b) + PerceptualDistSq(e, d) + PerceptualDistSq(e, f) + PerceptualDistSq(e, h) <=
            0.002F) {
            return e;
        }
        return {
            sharpenChannel(e.r, b.r, d.r, f.r, h.r),
            sharpenChannel(e.g, b.g, d.g, f.g, h.g),
            sharpenChannel(e.b, b.b, d.b, f.b, h.b),
            sharpenChannel(e.a, b.a, d.a, f.a, h.a),
        };
    };

    for (uint32_t y = 0U; y < height; ++y) {
        const uint32_t ym1 = static_cast<uint32_t>(WrapOrClamp(static_cast<int32_t>(y) - 1, ih, repeatT));
        const uint32_t yp1 = static_cast<uint32_t>(WrapOrClamp(static_cast<int32_t>(y) + 1, ih, repeatT));
        const Px4* rowM = src.data() + static_cast<size_t>(ym1) * width;
        const Px4* rowC = src.data() + static_cast<size_t>(y) * width;
        const Px4* rowP = src.data() + static_cast<size_t>(yp1) * width;
        Px4* outRow = dst.data() + static_cast<size_t>(y) * width;
        {
            const uint32_t xm1 = static_cast<uint32_t>(WrapOrClamp(-1, iw, repeatS));
            const uint32_t xp1 = width > 1U ? 1U : 0U;
            outRow[0] = processCas(rowC[0], rowM[0], rowC[xm1], rowC[xp1], rowP[0]);
        }
        for (uint32_t x = 1U; x + 1U < width; ++x) {
            outRow[x] = processCas(rowC[x], rowM[x], rowC[x - 1U], rowC[x + 1U], rowP[x]);
        }
        if (width > 1U) {
            const uint32_t x = width - 1U;
            const uint32_t xp1 = static_cast<uint32_t>(WrapOrClamp(iw, iw, repeatS));
            outRow[x] = processCas(rowC[x], rowM[x], rowC[x - 1U], rowC[xp1], rowP[x]);
        }
    }
}

[[nodiscard]] inline uint8_t FloatToByte(float v) noexcept {
    const float clamped = std::clamp(v, 0.0F, 1.0F);
    return static_cast<uint8_t>(clamped * 255.0F + 0.5F);
}

} // namespace Detail

// Upscale an RGBA8 2D UI or artwork texture by `scale` (2 or 4).
// Returns false on invalid dimensions or scale == 1.
inline bool UpscalePicaUiRgba8(std::span<const uint8_t> srcRgba8, uint32_t width, uint32_t height,
                               uint32_t scale, bool repeatS, bool repeatT, PicaUiUpscaleResult& out) {
    const size_t expectedBytes = static_cast<size_t>(width) * height * 4U;
    if ((scale != 2U && scale != 4U) || width == 0U || height == 0U || srcRgba8.size() < expectedBytes) {
        return false;
    }

    // Convert straight RGBA8 -> premultiplied float RGBA.
    std::vector<Detail::Px4> bufA(static_cast<size_t>(width) * height);
    constexpr float kInv255 = 1.0F / 255.0F;
    for (size_t i = 0U; i < bufA.size(); ++i) {
        const float a = static_cast<float>(srcRgba8[i * 4U + 3U]) * kInv255;
        bufA[i] = {
            static_cast<float>(srcRgba8[i * 4U + 0U]) * kInv255 * a,
            static_cast<float>(srcRgba8[i * 4U + 1U]) * kInv255 * a,
            static_cast<float>(srcRgba8[i * 4U + 2U]) * kInv255 * a,
            a,
        };
    }

    std::vector<Detail::Px4> padded;
    std::vector<Detail::Px4> bufB;
    Detail::Upscale2xPass(bufA, width, height, repeatS, repeatT, padded, bufB);
    uint32_t curW = width * 2U;
    uint32_t curH = height * 2U;
    std::vector<Detail::Px4>* finalPremul = &bufB;
    std::vector<Detail::Px4>* scratchOther = &bufA;

    if (scale == 4U) {
        // One shock step at 2x (4x fewer pixels) + 2x pass + two shock steps at 4x
        // achieves crisp 4x contour tightening in less than half the CPU time.
        Detail::ApplyEdgeShockStep(*finalPremul, curW, curH, repeatS, repeatT, 0.56F, *scratchOther);
        std::swap(finalPremul, scratchOther);
        Detail::Upscale2xPass(*finalPremul, curW, curH, repeatS, repeatT, padded, *scratchOther);
        curW *= 2U;
        curH *= 2U;
        std::swap(finalPremul, scratchOther);
        for (int step = 0; step < 2; ++step) {
            Detail::ApplyEdgeShockStep(*finalPremul, curW, curH, repeatS, repeatT, 0.62F, *scratchOther);
            std::swap(finalPremul, scratchOther);
        }
    } else {
        for (int step = 0; step < 2; ++step) {
            Detail::ApplyEdgeShockStep(*finalPremul, curW, curH, repeatS, repeatT, 0.58F, *scratchOther);
            std::swap(finalPremul, scratchOther);
        }
    }

    // Gentle clamped CAS pass to finish fine inner detail without ringing.
    Detail::ApplyClampedCas(*finalPremul, curW, curH, repeatS, repeatT, 0.50F, *scratchOther);
    const auto& sharpened = *scratchOther;

    // Un-premultiply back to straight RGBA8 and bleed RGB into adjacent alpha==0
    // texels so GPU bilinear filtering never pulls dark borders around UI edges.
    out.Width = curW;
    out.Height = curH;
    out.Scale = scale;
    out.Rgba8.resize(static_cast<size_t>(curW) * curH * 4U);

    for (size_t i = 0U; i < sharpened.size(); ++i) {
        const Detail::Px4 p = sharpened[i];
        const uint8_t aByte = Detail::FloatToByte(p.a);
        if (aByte == 0U) {
            out.Rgba8[i * 4U + 0U] = 0U;
            out.Rgba8[i * 4U + 1U] = 0U;
            out.Rgba8[i * 4U + 2U] = 0U;
            out.Rgba8[i * 4U + 3U] = 0U;
        } else {
            const float invA = 1.0F / std::max(p.a, 1.0e-4F);
            out.Rgba8[i * 4U + 0U] = Detail::FloatToByte(p.r * invA);
            out.Rgba8[i * 4U + 1U] = Detail::FloatToByte(p.g * invA);
            out.Rgba8[i * 4U + 2U] = Detail::FloatToByte(p.b * invA);
            out.Rgba8[i * 4U + 3U] = aByte;
        }
    }

    // 1-pixel alpha-border RGB bleed: copy average RGB of visible 4-neighbors
    // into adjacent alpha==0 texels (alpha stays 0).
    for (uint32_t y = 0U; y < curH; ++y) {
        for (uint32_t x = 0U; x < curW; ++x) {
            const size_t idx = (static_cast<size_t>(y) * curW + x) * 4U;
            if (out.Rgba8[idx + 3U] != 0U) {
                continue;
            }
            uint32_t sr = 0U, sg = 0U, sb = 0U, count = 0U;
            const auto accum = [&](uint32_t nx, uint32_t ny) noexcept {
                const size_t nidx = (static_cast<size_t>(ny) * curW + nx) * 4U;
                if (out.Rgba8[nidx + 3U] != 0U) {
                    sr += out.Rgba8[nidx + 0U];
                    sg += out.Rgba8[nidx + 1U];
                    sb += out.Rgba8[nidx + 2U];
                    ++count;
                }
            };
            if (x > 0U) accum(x - 1U, y);
            if (x + 1U < curW) accum(x + 1U, y);
            if (y > 0U) accum(x, y - 1U);
            if (y + 1U < curH) accum(x, y + 1U);
            if (count != 0U) {
                out.Rgba8[idx + 0U] = static_cast<uint8_t>((sr + count / 2U) / count);
                out.Rgba8[idx + 1U] = static_cast<uint8_t>((sg + count / 2U) / count);
                out.Rgba8[idx + 2U] = static_cast<uint8_t>((sb + count / 2U) / count);
            }
        }
    }
    return true;
}

struct PicaUiUpscaleKey {
    uint64_t ContentHash = 0U;
    uint16_t Width = 0U;
    uint16_t Height = 0U;
    uint8_t Scale = 1U;
    uint8_t WrapFlags = 0U; // bit 0 = repeatS, bit 1 = repeatT

    bool operator==(const PicaUiUpscaleKey&) const = default;
};

struct PicaUiUpscaleKeyHash {
    size_t operator()(const PicaUiUpscaleKey& key) const noexcept {
        uint64_t h = key.ContentHash;
        const uint64_t meta = (static_cast<uint64_t>(key.Width) << 32U) |
                              (static_cast<uint64_t>(key.Height) << 16U) |
                              (static_cast<uint64_t>(key.Scale) << 8U) | key.WrapFlags;
        h ^= meta + 0x9E3779B97F4A7C15ULL + (h << 6U) + (h >> 2U);
        return static_cast<size_t>(h);
    }
};

enum class PicaUiUpscaleState : uint8_t {
    Missing = 0,
    Pending = 1,
    Ready = 2,
    Failed = 3,
};

// Low-priority background worker that runs UpscalePicaUiRgba8 off the render
// thread so newly encountered 2D UI sheets, HUD icons, and artwork never stall
// frame pacing. Textures draw at native resolution on frame 0 and swap in as
// soon as the background upscale finishes.
class PicaUiUpscaleWorker {
  public:
    using BaseDecoderFn = bool (*)(uint8_t nativeFormat, uint32_t width, uint32_t height,
                                   std::span<const uint8_t> nativeBytes, std::vector<uint8_t>& outRgba8);

    static constexpr size_t kMaxPendingJobs = 64U;
    static constexpr size_t kMaxReadyBytes = 32ULL << 20;

    PicaUiUpscaleWorker() = default;
    ~PicaUiUpscaleWorker() { Shutdown(); }

    PicaUiUpscaleWorker(const PicaUiUpscaleWorker&) = delete;
    PicaUiUpscaleWorker& operator=(const PicaUiUpscaleWorker&) = delete;

    static PicaUiUpscaleWorker& Instance() {
        static PicaUiUpscaleWorker worker;
        return worker;
    }

    [[nodiscard]] PicaUiUpscaleState State(const PicaUiUpscaleKey& key) const {
        std::scoped_lock lock(mMutex);
        if (mReady.contains(key)) {
            return PicaUiUpscaleState::Ready;
        }
        if (mPendingKeys.contains(key)) {
            return PicaUiUpscaleState::Pending;
        }
        if (mFailedKeys.contains(key)) {
            return PicaUiUpscaleState::Failed;
        }
        return PicaUiUpscaleState::Missing;
    }

    [[nodiscard]] uint64_t PeekReadyBytes(const PicaUiUpscaleKey& key) const {
        std::scoped_lock lock(mMutex);
        if (const auto it = mReady.find(key); it != mReady.end()) {
            return static_cast<uint64_t>(it->second.Rgba8.size());
        }
        return 0U;
    }

    bool TakeReady(const PicaUiUpscaleKey& key, PicaUiUpscaleResult& out) {
        std::scoped_lock lock(mMutex);
        const auto it = mReady.find(key);
        if (it == mReady.end()) {
            return false;
        }
        const size_t bytes = it->second.Rgba8.size();
        out = std::move(it->second);
        mReady.erase(it);
        mReadyBytes -= std::min(mReadyBytes, bytes);
        return true;
    }

    bool QueueRgba8(const PicaUiUpscaleKey& key, std::span<const uint8_t> baseRgba8) {
        const size_t expected = static_cast<size_t>(key.Width) * key.Height * 4U;
        if (expected == 0U || baseRgba8.size() < expected || (key.Scale != 2U && key.Scale != 4U)) {
            return false;
        }
        std::scoped_lock lock(mMutex);
        if (mStopping || mReady.contains(key) || mPendingKeys.contains(key) || mFailedKeys.contains(key) ||
            mJobs.size() >= kMaxPendingJobs) {
            return false;
        }
        Job job;
        job.Key = key;
        job.Rgba8.assign(baseRgba8.begin(), baseRgba8.begin() + static_cast<std::ptrdiff_t>(expected));
        mPendingKeys.insert(key);
        mJobs.push_back(std::move(job));
        EnsureStartedLocked();
        mWorkAvailable.notify_one();
        return true;
    }

    bool QueueEncoded(const PicaUiUpscaleKey& key, uint8_t nativeFormat, std::span<const uint8_t> nativeBytes,
                      BaseDecoderFn decoder) {
        if (decoder == nullptr || nativeBytes.empty() || key.Width == 0U || key.Height == 0U ||
            (key.Scale != 2U && key.Scale != 4U)) {
            return false;
        }
        std::scoped_lock lock(mMutex);
        if (mStopping || mReady.contains(key) || mPendingKeys.contains(key) || mFailedKeys.contains(key) ||
            mJobs.size() >= kMaxPendingJobs) {
            return false;
        }
        Job job;
        job.Key = key;
        job.NativeFormat = nativeFormat;
        job.Decoder = decoder;
        job.NativeBytes.assign(nativeBytes.begin(), nativeBytes.end());
        mPendingKeys.insert(key);
        mJobs.push_back(std::move(job));
        EnsureStartedLocked();
        mWorkAvailable.notify_one();
        return true;
    }

    void Clear() {
        std::scoped_lock lock(mMutex);
        ++mGeneration;
        mJobs.clear();
        mPendingKeys.clear();
        mReady.clear();
        mReadyOrder.clear();
        mFailedKeys.clear();
        mReadyBytes = 0U;
    }

    void Shutdown() {
        std::thread worker;
        {
            std::scoped_lock lock(mMutex);
            mStopping = true;
            mJobs.clear();
            mPendingKeys.clear();
            mReady.clear();
            mReadyOrder.clear();
            mFailedKeys.clear();
            mReadyBytes = 0U;
            worker = std::move(mWorker);
        }
        mWorkAvailable.notify_all();
        if (worker.joinable()) {
            worker.join();
        }
    }

  private:
    struct Job {
        PicaUiUpscaleKey Key{};
        uint64_t Generation = 0U;
        uint8_t NativeFormat = 0U;
        BaseDecoderFn Decoder = nullptr;
        std::vector<uint8_t> Rgba8;
        std::vector<uint8_t> NativeBytes;
    };

    void EnsureStartedLocked() {
        if (!mWorker.joinable() && !mStopping) {
            mWorker = std::thread([this] { WorkerMain(); });
        }
    }

    void WorkerMain() {
#if defined(__SWITCH__)
        (void)svcSetThreadPriority(CUR_THREAD_HANDLE, 0x3B);
        (void)svcSetThreadCoreMask(CUR_THREAD_HANDLE, -1, 0x7);
#endif
        for (;;) {
            Job job;
            uint64_t activeGen = 0U;
            {
                std::unique_lock lock(mMutex);
                mWorkAvailable.wait(lock, [this] { return mStopping || !mJobs.empty(); });
                if (mStopping) {
                    return;
                }
                job = std::move(mJobs.front());
                mJobs.pop_front();
                activeGen = mGeneration;
            }

            bool ok = false;
            PicaUiUpscaleResult result;
            if (job.Rgba8.empty() && job.Decoder != nullptr) {
                if (job.Decoder(job.NativeFormat, job.Key.Width, job.Key.Height, job.NativeBytes, job.Rgba8)) {
                    job.NativeBytes.clear();
                    job.NativeBytes.shrink_to_fit();
                }
            }
            if (!job.Rgba8.empty()) {
                const bool repeatS = (job.Key.WrapFlags & 1U) != 0U;
                const bool repeatT = (job.Key.WrapFlags & 2U) != 0U;
                ok = UpscalePicaUiRgba8(job.Rgba8, job.Key.Width, job.Key.Height, job.Key.Scale, repeatS, repeatT,
                                        result);
            }

            std::scoped_lock lock(mMutex);
            mPendingKeys.erase(job.Key);
            if (mStopping || activeGen != mGeneration) {
                continue;
            }
            if (!ok || result.Rgba8.empty()) {
                if (mFailedKeys.size() < 512U) {
                    mFailedKeys.insert(job.Key);
                }
                continue;
            }
            const size_t resultBytes = result.Rgba8.size();
            while (mReadyBytes + resultBytes > kMaxReadyBytes && !mReadyOrder.empty()) {
                const PicaUiUpscaleKey oldest = mReadyOrder.front();
                mReadyOrder.pop_front();
                if (const auto ev = mReady.find(oldest); ev != mReady.end()) {
                    mReadyBytes -= std::min(mReadyBytes, ev->second.Rgba8.size());
                    mReady.erase(ev);
                }
            }
            const auto [it, inserted] = mReady.insert_or_assign(job.Key, std::move(result));
            if (inserted) {
                mReadyOrder.push_back(job.Key);
            }
            mReadyBytes += it->second.Rgba8.size();
        }
    }

    mutable std::mutex mMutex;
    std::condition_variable mWorkAvailable;
    std::thread mWorker;
    bool mStopping = false;
    uint64_t mGeneration = 0U;
    std::deque<Job> mJobs;
    std::unordered_set<PicaUiUpscaleKey, PicaUiUpscaleKeyHash> mPendingKeys;
    std::unordered_set<PicaUiUpscaleKey, PicaUiUpscaleKeyHash> mFailedKeys;
    std::unordered_map<PicaUiUpscaleKey, PicaUiUpscaleResult, PicaUiUpscaleKeyHash> mReady;
    std::deque<PicaUiUpscaleKey> mReadyOrder;
    size_t mReadyBytes = 0U;
};

} // namespace Fast::Sm3dl
