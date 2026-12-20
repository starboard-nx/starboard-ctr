#pragma once

// Built-in format-aware upscaler for 3DS 2D UI, .bcfnt fonts, and full-screen
// 2D artwork when no custom HD texture pack supplies a replacement.
//
// Design goals:
// - Zero UV shift: evaluates output sub-pixels at exact centered sub-pixel
//   positions (4x: {-0.375, -0.125, +0.125, +0.375}; 2x: {-0.25, +0.25}) so
//   texture atlas cells and font glyphs keep exact texel boundaries.
// - Compact GPU output formats: A4/A8 -> R8Alpha, L4/L8 -> R8Luminance,
//   LA4/LA8 -> Rg8LuminanceAlpha, and color formats -> Rgba8, plus an optional
//   2x2 box-filtered Mip1 level whenever mip0 + mip1 fit within 8 MiB.
// - Crisp 360-degree glyph contours: uses L1-cache-resident row-ring separable
//   Mitchell-Netravali (B=1/3, C=1/3) in Q14 integer arithmetic followed by
//   native-gradient-gated implicit-SDF smoothstep AA on scalar font/mask planes
//   so slanted strokes stay smooth while soft shadows, gradients, and thin
//   details stay intact.
// - Halo-free outlined glyphs and sprites: runs 2-pass alpha-weighted bleed of
//   straight luminance/RGB into alpha=0 texels before 4-tap Mitchell filtering,
//   isotropic 360-degree luminance-guided coupled RGB edge tightening on color
//   textures, and 1-pixel post-bleed into alpha=0 borders.

#include <algorithm>
#include <array>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(SM3DL_UI_UPSCALE_FORCE_SCALAR)
#include <arm_neon.h>
#define SM3DL_UI_UPSCALE_NEON 1
#else
#define SM3DL_UI_UPSCALE_NEON 0
#endif

#if defined(__SWITCH__)
#include "fast/backends/gfx_deko3d.h"
#include <switch.h>
#endif

namespace Fast::Sm3dl {

enum class PicaUiUpscaleFormat : uint8_t {
    Rgba8 = 0,
    R8Alpha = 1,
    R8Luminance = 2,
    Rg8LuminanceAlpha = 3,
};

struct PicaUiUpscaleResult {
    uint32_t Width = 0;
    uint32_t Height = 0;
    uint32_t Scale = 1;
    PicaUiUpscaleFormat Format = PicaUiUpscaleFormat::Rgba8;
    std::vector<uint8_t> Rgba8;
    std::vector<uint8_t> CompactPixels;
    uint32_t Mip1Width = 0;
    uint32_t Mip1Height = 0;
    std::vector<uint8_t> Mip1Pixels;

    [[nodiscard]] uint32_t BytesPerPixel() const noexcept {
        switch (Format) {
            case PicaUiUpscaleFormat::R8Alpha:
            case PicaUiUpscaleFormat::R8Luminance: return 1U;
            case PicaUiUpscaleFormat::Rg8LuminanceAlpha: return 2U;
            case PicaUiUpscaleFormat::Rgba8: break;
        }
        return 4U;
    }

    [[nodiscard]] std::span<const uint8_t> BasePixelSpan() const noexcept {
        return Format == PicaUiUpscaleFormat::Rgba8 ? std::span<const uint8_t>(Rgba8)
                                                    : std::span<const uint8_t>(CompactPixels);
    }

    [[nodiscard]] size_t TotalPixelBytes() const noexcept {
        return BasePixelSpan().size() + Mip1Pixels.size();
    }
};

constexpr uint64_t kPicaUiMaxOutputBytes = 8ULL << 20;

[[nodiscard]] constexpr bool IsPicaUiSingleChannelFormat(uint8_t nativeFormat) noexcept {
    // PICA200 native formats: L8 = 7, A8 = 8, L4 = 10, A4 = 11.
    return nativeFormat == 7U || nativeFormat == 8U || nativeFormat == 10U || nativeFormat == 11U;
}

[[nodiscard]] constexpr bool IsPicaUiTwoChannelFormat(uint8_t nativeFormat) noexcept {
    // PICA200 native formats: LA8 = 5, LA4 = 9.
    return nativeFormat == 5U || nativeFormat == 9U;
}

[[nodiscard]] constexpr PicaUiUpscaleFormat PicaUiUpscaleFormatForNative(uint8_t nativeFormat) noexcept {
    switch (nativeFormat) {
        case 8U:
        case 11U: return PicaUiUpscaleFormat::R8Alpha;
        case 7U:
        case 10U: return PicaUiUpscaleFormat::R8Luminance;
        case 5U:
        case 9U: return PicaUiUpscaleFormat::Rg8LuminanceAlpha;
        default: return PicaUiUpscaleFormat::Rgba8;
    }
}

// Choose a format-aware, memory-safe integer scale factor (1, 2, or 4) for a
// 2D UI, font, or artwork texture. Mipmapped 3D textures and tiny utility
// ramps (<16 on either side) stay at 1x. Every upscaled output fits <= 8 MiB.
[[nodiscard]] inline uint32_t PicaUiUpscaleFactor(uint32_t width, uint32_t height, uint32_t mipLevels,
                                                  uint8_t nativeFormat = 0U) noexcept {
    if (mipLevels > 1U || width < 16U || height < 16U) {
        return 1U;
    }
    const uint64_t pixels = static_cast<uint64_t>(width) * static_cast<uint64_t>(height);
    if (IsPicaUiSingleChannelFormat(nativeFormat)) {
        // 1-channel font/mask (A4/A8/L4/L8 -> R8, 1 Bpp): up to 512x1024 /
        // 1024x512 at 4x (<= 8 MiB R8 mip0), and up to 1024x1024 at 2x (<= 4 MiB).
        if (width <= 1024U && height <= 1024U && pixels <= 524288ULL) {
            return 4U;
        }
        if (width <= 1024U && height <= 1024U && pixels <= 1048576ULL) {
            return 2U;
        }
        return 1U;
    }
    if (IsPicaUiTwoChannelFormat(nativeFormat)) {
        // 2-channel outlined font/mask (LA4/LA8 -> RG8, 2 Bpp): up to 512x512
        // at 4x (<= 8 MiB RG8), and up to 1024x512 / 512x1024 at 2x (<= 4 MiB).
        if (width <= 512U && height <= 512U && pixels <= 262144ULL) {
            return 4U;
        }
        if (width <= 1024U && height <= 1024U && pixels <= 524288ULL) {
            return 2U;
        }
        return 1U;
    }
    // Color UI / outlined HUD sprites (RGBA8, RGB8, RGBA5551, RGB565, RGBA4444,
    // ETC1, ETC1A4, etc.): up to 256x256 at 4x (<= 4 MiB RGBA8) and up to
    // 512x512 at 2x (<= 4 MiB RGBA8).
    if (width <= 256U && height <= 256U && pixels <= 65536ULL) {
        return 4U;
    }
    if (width <= 512U && height <= 512U && pixels <= 262144ULL) {
        return 2U;
    }
    return 1U;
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

constexpr float kInv255 = 1.0F / 255.0F;
constexpr float kInv4080 = 1.0F / 4080.0F;
constexpr float kInvGradQ4 = 1.0F / 32640.0F; // 1 / (8 * 4080)

// Exact Q14 Mitchell-Netravali (B=1/3, C=1/3) 4-tap weights summing to 16384.
// Negative phases sample taps {i-2, i-1, i, i+1}; positive phases sample {i-1, i, i+1, i+2}.
constexpr std::array<int16_t, 4> kMitchell4xM375 = {-432, 6430, 10964, -578};
constexpr std::array<int16_t, 4> kMitchell4xM125 = {-73, 2281, 14089, 87};
constexpr std::array<int16_t, 4> kMitchell4xP125 = {87, 14089, 2281, -73};
constexpr std::array<int16_t, 4> kMitchell4xP375 = {-578, 10964, 6430, -432};

constexpr std::array<int16_t, 4> kMitchell2xM250 = {-242, 4196, 12814, -384};
constexpr std::array<int16_t, 4> kMitchell2xP250 = {-384, 12814, 4196, -242};

static_assert(kMitchell4xM375[0] + kMitchell4xM375[1] + kMitchell4xM375[2] + kMitchell4xM375[3] == 16384);
static_assert(kMitchell4xM125[0] + kMitchell4xM125[1] + kMitchell4xM125[2] + kMitchell4xM125[3] == 16384);
static_assert(kMitchell4xP125[0] + kMitchell4xP125[1] + kMitchell4xP125[2] + kMitchell4xP125[3] == 16384);
static_assert(kMitchell4xP375[0] + kMitchell4xP375[1] + kMitchell4xP375[2] + kMitchell4xP375[3] == 16384);
static_assert(kMitchell2xM250[0] + kMitchell2xM250[1] + kMitchell2xM250[2] + kMitchell2xM250[3] == 16384);
static_assert(kMitchell2xP250[0] + kMitchell2xP250[1] + kMitchell2xP250[2] + kMitchell2xP250[3] == 16384);

[[nodiscard]] inline int32_t WrapOrClamp(int32_t coord, int32_t size, bool repeat) noexcept {
    if (repeat) {
        int32_t m = coord % size;
        return m < 0 ? m + size : m;
    }
    return std::clamp(coord, int32_t{0}, size - 1);
}

[[nodiscard]] inline float Smoothstep(float edge0, float edge1, float x) noexcept {
    const float t = std::clamp((x - edge0) / (edge1 - edge0), 0.0F, 1.0F);
    return t * t * (3.0F - 2.0F * t);
}

[[nodiscard]] inline uint8_t FloatToByte(float v) noexcept {
    const float clamped = std::clamp(v, 0.0F, 1.0F);
    return static_cast<uint8_t>(clamped * 255.0F + 0.5F);
}

[[nodiscard]] inline bool IsRowAllZero(const uint8_t* row, uint32_t width) noexcept {
    uint32_t x = 0U;
    uint64_t acc = 0U;
    for (; x + 8U <= width; x += 8U) {
        uint64_t word = 0U;
        std::memcpy(&word, row + x, sizeof(word));
        acc |= word;
    }
    for (; x < width; ++x) {
        acc |= row[x];
    }
    return acc == 0U;
}

inline void FillPaddedRow(const uint8_t* srcRow, uint32_t width, bool repeatS, uint8_t* padded) noexcept {
    const auto iw = static_cast<int32_t>(width);
    padded[0] = srcRow[static_cast<uint32_t>(WrapOrClamp(-2, iw, repeatS))];
    padded[1] = srcRow[static_cast<uint32_t>(WrapOrClamp(-1, iw, repeatS))];
    std::memcpy(padded + 2U, srcRow, width);
    padded[width + 2U] = srcRow[static_cast<uint32_t>(WrapOrClamp(iw, iw, repeatS))];
    padded[width + 3U] = srcRow[static_cast<uint32_t>(WrapOrClamp(iw + 1, iw, repeatS))];
}

// Horizontal 4x Mitchell-Netravali pass: uint8_t padded[width + 4] -> int16_t Q4[width * 4].
inline void MitchellHorizRow4x(const uint8_t* padded, uint32_t width, int16_t* dst) noexcept {
    uint32_t x = 0U;
#if SM3DL_UI_UPSCALE_NEON
    const int32x4_t round = vdupq_n_s32(512);
    const auto evalPhase = [&](int16x8_t a, int16x8_t b, int16x8_t c, int16x8_t d,
                               const std::array<int16_t, 4>& w) noexcept -> int16x8_t {
        int32x4_t lo = vmlal_n_s16(round, vget_low_s16(a), w[0]);
        lo = vmlal_n_s16(lo, vget_low_s16(b), w[1]);
        lo = vmlal_n_s16(lo, vget_low_s16(c), w[2]);
        lo = vmlal_n_s16(lo, vget_low_s16(d), w[3]);
        int32x4_t hi = vmlal_high_n_s16(round, a, w[0]);
        hi = vmlal_high_n_s16(hi, b, w[1]);
        hi = vmlal_high_n_s16(hi, c, w[2]);
        hi = vmlal_high_n_s16(hi, d, w[3]);
        return vcombine_s16(vshrn_n_s32(lo, 10), vshrn_n_s32(hi, 10));
    };
    for (; x + 8U <= width; x += 8U) {
        const uint8_t* p = padded + x;
        const int16x8_t s0 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(p + 0U)));
        const int16x8_t s1 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(p + 1U)));
        const int16x8_t s2 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(p + 2U)));
        const int16x8_t s3 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(p + 3U)));
        const int16x8_t s4 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(p + 4U)));
        int16x8x4_t out;
        out.val[0] = evalPhase(s0, s1, s2, s3, kMitchell4xM375);
        out.val[1] = evalPhase(s0, s1, s2, s3, kMitchell4xM125);
        out.val[2] = evalPhase(s1, s2, s3, s4, kMitchell4xP125);
        out.val[3] = evalPhase(s1, s2, s3, s4, kMitchell4xP375);
        vst4q_s16(dst + x * 4U, out);
    }
#endif
    for (; x < width; ++x) {
        const int32_t p0 = padded[x + 0U];
        const int32_t p1 = padded[x + 1U];
        const int32_t p2 = padded[x + 2U];
        const int32_t p3 = padded[x + 3U];
        const int32_t p4 = padded[x + 4U];
        dst[x * 4U + 0U] = static_cast<int16_t>(
            (p0 * kMitchell4xM375[0] + p1 * kMitchell4xM375[1] + p2 * kMitchell4xM375[2] + p3 * kMitchell4xM375[3] +
             512) >>
            10);
        dst[x * 4U + 1U] = static_cast<int16_t>(
            (p0 * kMitchell4xM125[0] + p1 * kMitchell4xM125[1] + p2 * kMitchell4xM125[2] + p3 * kMitchell4xM125[3] +
             512) >>
            10);
        dst[x * 4U + 2U] = static_cast<int16_t>(
            (p1 * kMitchell4xP125[0] + p2 * kMitchell4xP125[1] + p3 * kMitchell4xP125[2] + p4 * kMitchell4xP125[3] +
             512) >>
            10);
        dst[x * 4U + 3U] = static_cast<int16_t>(
            (p1 * kMitchell4xP375[0] + p2 * kMitchell4xP375[1] + p3 * kMitchell4xP375[2] + p4 * kMitchell4xP375[3] +
             512) >>
            10);
    }
}

// Horizontal 2x Mitchell-Netravali pass: uint8_t padded[width + 4] -> int16_t Q4[width * 2].
inline void MitchellHorizRow2x(const uint8_t* padded, uint32_t width, int16_t* dst) noexcept {
    uint32_t x = 0U;
#if SM3DL_UI_UPSCALE_NEON
    const int32x4_t round = vdupq_n_s32(512);
    const auto evalPhase = [&](int16x8_t a, int16x8_t b, int16x8_t c, int16x8_t d,
                               const std::array<int16_t, 4>& w) noexcept -> int16x8_t {
        int32x4_t lo = vmlal_n_s16(round, vget_low_s16(a), w[0]);
        lo = vmlal_n_s16(lo, vget_low_s16(b), w[1]);
        lo = vmlal_n_s16(lo, vget_low_s16(c), w[2]);
        lo = vmlal_n_s16(lo, vget_low_s16(d), w[3]);
        int32x4_t hi = vmlal_high_n_s16(round, a, w[0]);
        hi = vmlal_high_n_s16(hi, b, w[1]);
        hi = vmlal_high_n_s16(hi, c, w[2]);
        hi = vmlal_high_n_s16(hi, d, w[3]);
        return vcombine_s16(vshrn_n_s32(lo, 10), vshrn_n_s32(hi, 10));
    };
    for (; x + 8U <= width; x += 8U) {
        const uint8_t* p = padded + x;
        const int16x8_t s0 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(p + 0U)));
        const int16x8_t s1 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(p + 1U)));
        const int16x8_t s2 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(p + 2U)));
        const int16x8_t s3 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(p + 3U)));
        const int16x8_t s4 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(p + 4U)));
        int16x8x2_t out;
        out.val[0] = evalPhase(s0, s1, s2, s3, kMitchell2xM250);
        out.val[1] = evalPhase(s1, s2, s3, s4, kMitchell2xP250);
        vst2q_s16(dst + x * 2U, out);
    }
#endif
    for (; x < width; ++x) {
        const int32_t p0 = padded[x + 0U];
        const int32_t p1 = padded[x + 1U];
        const int32_t p2 = padded[x + 2U];
        const int32_t p3 = padded[x + 3U];
        const int32_t p4 = padded[x + 4U];
        dst[x * 2U + 0U] = static_cast<int16_t>(
            (p0 * kMitchell2xM250[0] + p1 * kMitchell2xM250[1] + p2 * kMitchell2xM250[2] + p3 * kMitchell2xM250[3] +
             512) >>
            10);
        dst[x * 2U + 1U] = static_cast<int16_t>(
            (p1 * kMitchell2xP250[0] + p2 * kMitchell2xP250[1] + p3 * kMitchell2xP250[2] + p4 * kMitchell2xP250[3] +
             512) >>
            10);
    }
}

// Vertical Mitchell-Netravali pass: 4 Q4 int16_t rows -> 1 clamped Q4 uint16_t row [0..4080].
inline void MitchellVertRow(const int16_t* r0, const int16_t* r1, const int16_t* r2, const int16_t* r3,
                            const std::array<int16_t, 4>& w, uint16_t* dst, uint32_t outWidth) noexcept {
    uint32_t x = 0U;
#if SM3DL_UI_UPSCALE_NEON
    const int32x4_t round = vdupq_n_s32(8192);
    const int32x4_t zero = vdupq_n_s32(0);
    const int32x4_t maxVal = vdupq_n_s32(4080);
    for (; x + 8U <= outWidth; x += 8U) {
        const int16x8_t a0 = vld1q_s16(r0 + x);
        const int16x8_t a1 = vld1q_s16(r1 + x);
        const int16x8_t a2 = vld1q_s16(r2 + x);
        const int16x8_t a3 = vld1q_s16(r3 + x);
        int32x4_t lo = vmlal_n_s16(round, vget_low_s16(a0), w[0]);
        lo = vmlal_n_s16(lo, vget_low_s16(a1), w[1]);
        lo = vmlal_n_s16(lo, vget_low_s16(a2), w[2]);
        lo = vmlal_n_s16(lo, vget_low_s16(a3), w[3]);
        lo = vminq_s32(vmaxq_s32(vshrq_n_s32(lo, 14), zero), maxVal);
        int32x4_t hi = vmlal_high_n_s16(round, a0, w[0]);
        hi = vmlal_high_n_s16(hi, a1, w[1]);
        hi = vmlal_high_n_s16(hi, a2, w[2]);
        hi = vmlal_high_n_s16(hi, a3, w[3]);
        hi = vminq_s32(vmaxq_s32(vshrq_n_s32(hi, 14), zero), maxVal);
        vst1q_u16(dst + x, vcombine_u16(vqmovun_s32(lo), vqmovun_s32(hi)));
    }
#endif
    for (; x < outWidth; ++x) {
        const int32_t acc = static_cast<int32_t>(r0[x]) * w[0] + static_cast<int32_t>(r1[x]) * w[1] +
                            static_cast<int32_t>(r2[x]) * w[2] + static_cast<int32_t>(r3[x]) * w[3] + 8192;
        dst[x] = static_cast<uint16_t>(std::clamp(acc >> 14, 0, 4080));
    }
}

// Exact 2x2 box-filter Mip1 row helpers (identical rounding on NEON and scalar).
inline void DownscaleMip1RowR8(const uint8_t* row0, const uint8_t* row1, uint32_t dstWidth, uint8_t* dst) noexcept {
    uint32_t x = 0U;
#if SM3DL_UI_UPSCALE_NEON
    for (; x + 8U <= dstWidth; x += 8U) {
        const uint16x8_t s0 = vpaddlq_u8(vld1q_u8(row0 + x * 2U));
        const uint16x8_t s1 = vpaddlq_u8(vld1q_u8(row1 + x * 2U));
        vst1_u8(dst + x, vrshrn_n_u16(vaddq_u16(s0, s1), 2));
    }
#endif
    for (; x < dstWidth; ++x) {
        const uint32_t sx = x * 2U;
        const uint32_t sum = static_cast<uint32_t>(row0[sx]) + row0[sx + 1U] + row1[sx] + row1[sx + 1U];
        dst[x] = static_cast<uint8_t>((sum + 2U) >> 2U);
    }
}

inline void DownscaleMip1RowRg8(const uint8_t* row0, const uint8_t* row1, uint32_t dstWidth, uint8_t* dst) noexcept {
    uint32_t x = 0U;
#if SM3DL_UI_UPSCALE_NEON
    for (; x + 8U <= dstWidth; x += 8U) {
        const uint8x16x2_t a = vld2q_u8(row0 + x * 4U);
        const uint8x16x2_t b = vld2q_u8(row1 + x * 4U);
        uint8x8x2_t out;
        out.val[0] = vrshrn_n_u16(vaddq_u16(vpaddlq_u8(a.val[0]), vpaddlq_u8(b.val[0])), 2);
        out.val[1] = vrshrn_n_u16(vaddq_u16(vpaddlq_u8(a.val[1]), vpaddlq_u8(b.val[1])), 2);
        vst2_u8(dst + x * 2U, out);
    }
#endif
    for (; x < dstWidth; ++x) {
        const uint32_t sx = x * 4U;
        const uint32_t s0 = static_cast<uint32_t>(row0[sx + 0U]) + row0[sx + 2U] + row1[sx + 0U] + row1[sx + 2U];
        const uint32_t s1 = static_cast<uint32_t>(row0[sx + 1U]) + row0[sx + 3U] + row1[sx + 1U] + row1[sx + 3U];
        dst[x * 2U + 0U] = static_cast<uint8_t>((s0 + 2U) >> 2U);
        dst[x * 2U + 1U] = static_cast<uint8_t>((s1 + 2U) >> 2U);
    }
}

inline void DownscaleMip1RowRgba8(const uint8_t* row0, const uint8_t* row1, uint32_t dstWidth, uint8_t* dst,
                                  bool hasTranslucent) noexcept {
    uint32_t x = 0U;
    if (!hasTranslucent) {
#if SM3DL_UI_UPSCALE_NEON
        for (; x + 8U <= dstWidth; x += 8U) {
            const uint8x16x4_t a = vld4q_u8(row0 + x * 8U);
            const uint8x16x4_t b = vld4q_u8(row1 + x * 8U);
            uint8x8x4_t out;
            out.val[0] = vrshrn_n_u16(vaddq_u16(vpaddlq_u8(a.val[0]), vpaddlq_u8(b.val[0])), 2);
            out.val[1] = vrshrn_n_u16(vaddq_u16(vpaddlq_u8(a.val[1]), vpaddlq_u8(b.val[1])), 2);
            out.val[2] = vrshrn_n_u16(vaddq_u16(vpaddlq_u8(a.val[2]), vpaddlq_u8(b.val[2])), 2);
            out.val[3] = vdup_n_u8(255U);
            vst4_u8(dst + x * 4U, out);
        }
#endif
        for (; x < dstWidth; ++x) {
            const uint8_t* p00 = row0 + x * 8U;
            const uint8_t* p10 = p00 + 4U;
            const uint8_t* p01 = row1 + x * 8U;
            const uint8_t* p11 = p01 + 4U;
            dst[x * 4U + 0U] = static_cast<uint8_t>((static_cast<uint32_t>(p00[0]) + p10[0] + p01[0] + p11[0] + 2U) >> 2U);
            dst[x * 4U + 1U] = static_cast<uint8_t>((static_cast<uint32_t>(p00[1]) + p10[1] + p01[1] + p11[1] + 2U) >> 2U);
            dst[x * 4U + 2U] = static_cast<uint8_t>((static_cast<uint32_t>(p00[2]) + p10[2] + p01[2] + p11[2] + 2U) >> 2U);
            dst[x * 4U + 3U] = 255U;
        }
        return;
    }
    for (; x < dstWidth; ++x) {
        const uint8_t* p00 = row0 + x * 8U;
        const uint8_t* p10 = p00 + 4U;
        const uint8_t* p01 = row1 + x * 8U;
        const uint8_t* p11 = p01 + 4U;
        const uint32_t a00 = p00[3], a10 = p10[3], a01 = p01[3], a11 = p11[3];
        const uint32_t sumA = a00 + a10 + a01 + a11;
        if (sumA == 0U) {
            dst[x * 4U + 0U] = static_cast<uint8_t>((static_cast<uint32_t>(p00[0]) + p10[0] + p01[0] + p11[0] + 2U) >> 2U);
            dst[x * 4U + 1U] = static_cast<uint8_t>((static_cast<uint32_t>(p00[1]) + p10[1] + p01[1] + p11[1] + 2U) >> 2U);
            dst[x * 4U + 2U] = static_cast<uint8_t>((static_cast<uint32_t>(p00[2]) + p10[2] + p01[2] + p11[2] + 2U) >> 2U);
            dst[x * 4U + 3U] = 0U;
        } else {
            const uint32_t half = sumA >> 1U;
            dst[x * 4U + 0U] = static_cast<uint8_t>((p00[0] * a00 + p10[0] * a10 + p01[0] * a01 + p11[0] * a11 + half) / sumA);
            dst[x * 4U + 1U] = static_cast<uint8_t>((p00[1] * a00 + p10[1] * a10 + p01[1] * a01 + p11[1] * a11 + half) / sumA);
            dst[x * 4U + 2U] = static_cast<uint8_t>((p00[2] * a00 + p10[2] * a10 + p01[2] * a01 + p11[2] * a11 + half) / sumA);
            dst[x * 4U + 3U] = static_cast<uint8_t>((sumA + 2U) >> 2U);
        }
    }
}

// 2-pass alpha-weighted bleed for a single scalar plane (L in LA4/LA8) into
// A == 0 pixels using symmetric 3x3 weights [1, 2, 1; 2, 0, 2; 1, 2, 1].
inline void BleedPlaneIntoZeroAlpha(std::vector<uint8_t>& plane, const std::vector<uint8_t>& alpha, uint32_t width,
                                    uint32_t height, bool repeatS, bool repeatT) {
    const size_t count = static_cast<size_t>(width) * height;
    std::vector<uint8_t> weight(alpha.begin(), alpha.end());
    std::vector<uint8_t> nextPlane(count);
    std::vector<uint8_t> nextWeight(count);
    const auto iw = static_cast<int32_t>(width);
    const auto ih = static_cast<int32_t>(height);

    for (int pass = 0; pass < 2; ++pass) {
        bool anyFilled = false;
        for (uint32_t y = 0U; y < height; ++y) {
            const uint32_t ym1 = static_cast<uint32_t>(WrapOrClamp(static_cast<int32_t>(y) - 1, ih, repeatT));
            const uint32_t yp1 = static_cast<uint32_t>(WrapOrClamp(static_cast<int32_t>(y) + 1, ih, repeatT));
            const size_t rowM = static_cast<size_t>(ym1) * width;
            const size_t rowC = static_cast<size_t>(y) * width;
            const size_t rowP = static_cast<size_t>(yp1) * width;
            for (uint32_t x = 0U; x < width; ++x) {
                const size_t idx = rowC + x;
                if (weight[idx] != 0U) {
                    nextPlane[idx] = plane[idx];
                    nextWeight[idx] = weight[idx];
                    continue;
                }
                const uint32_t xm1 = static_cast<uint32_t>(WrapOrClamp(static_cast<int32_t>(x) - 1, iw, repeatS));
                const uint32_t xp1 = static_cast<uint32_t>(WrapOrClamp(static_cast<int32_t>(x) + 1, iw, repeatS));
                uint32_t sumVal = 0U;
                uint32_t sumW = 0U;
                uint32_t maxW = 0U;
                const auto accum = [&](size_t nidx, uint32_t kernelW) noexcept {
                    const uint32_t nw = weight[nidx];
                    if (nw != 0U) {
                        const uint32_t w = nw * kernelW;
                        sumVal += static_cast<uint32_t>(plane[nidx]) * w;
                        sumW += w;
                        if (nw > maxW) {
                            maxW = nw;
                        }
                    }
                };
                accum(rowM + xm1, 1U);
                accum(rowM + x, 2U);
                accum(rowM + xp1, 1U);
                accum(rowC + xm1, 2U);
                accum(rowC + xp1, 2U);
                accum(rowP + xm1, 1U);
                accum(rowP + x, 2U);
                accum(rowP + xp1, 1U);
                if (sumW != 0U) {
                    nextPlane[idx] = static_cast<uint8_t>((sumVal + (sumW >> 1U)) / sumW);
                    nextWeight[idx] = static_cast<uint8_t>(std::max<uint32_t>(1U, maxW));
                    anyFilled = true;
                } else {
                    nextPlane[idx] = plane[idx];
                    nextWeight[idx] = 0U;
                }
            }
        }
        plane.swap(nextPlane);
        weight.swap(nextWeight);
        if (!anyFilled) {
            break;
        }
    }
}

// 2-pass alpha-weighted bleed for straight R, G, B planes into A == 0 pixels.
inline void BleedRgbIntoZeroAlpha(std::vector<uint8_t>& rPlane, std::vector<uint8_t>& gPlane,
                                  std::vector<uint8_t>& bPlane, const std::vector<uint8_t>& alpha, uint32_t width,
                                  uint32_t height, bool repeatS, bool repeatT) {
    const size_t count = static_cast<size_t>(width) * height;
    std::vector<uint8_t> weight(alpha.begin(), alpha.end());
    std::vector<uint8_t> nextR(count), nextG(count), nextB(count), nextWeight(count);
    const auto iw = static_cast<int32_t>(width);
    const auto ih = static_cast<int32_t>(height);

    for (int pass = 0; pass < 2; ++pass) {
        bool anyFilled = false;
        for (uint32_t y = 0U; y < height; ++y) {
            const uint32_t ym1 = static_cast<uint32_t>(WrapOrClamp(static_cast<int32_t>(y) - 1, ih, repeatT));
            const uint32_t yp1 = static_cast<uint32_t>(WrapOrClamp(static_cast<int32_t>(y) + 1, ih, repeatT));
            const size_t rowM = static_cast<size_t>(ym1) * width;
            const size_t rowC = static_cast<size_t>(y) * width;
            const size_t rowP = static_cast<size_t>(yp1) * width;
            for (uint32_t x = 0U; x < width; ++x) {
                const size_t idx = rowC + x;
                if (weight[idx] != 0U) {
                    nextR[idx] = rPlane[idx];
                    nextG[idx] = gPlane[idx];
                    nextB[idx] = bPlane[idx];
                    nextWeight[idx] = weight[idx];
                    continue;
                }
                const uint32_t xm1 = static_cast<uint32_t>(WrapOrClamp(static_cast<int32_t>(x) - 1, iw, repeatS));
                const uint32_t xp1 = static_cast<uint32_t>(WrapOrClamp(static_cast<int32_t>(x) + 1, iw, repeatS));
                uint32_t sr = 0U, sg = 0U, sb = 0U, sumW = 0U, maxW = 0U;
                const auto accum = [&](size_t nidx, uint32_t kernelW) noexcept {
                    const uint32_t nw = weight[nidx];
                    if (nw != 0U) {
                        const uint32_t w = nw * kernelW;
                        sr += static_cast<uint32_t>(rPlane[nidx]) * w;
                        sg += static_cast<uint32_t>(gPlane[nidx]) * w;
                        sb += static_cast<uint32_t>(bPlane[nidx]) * w;
                        sumW += w;
                        if (nw > maxW) {
                            maxW = nw;
                        }
                    }
                };
                accum(rowM + xm1, 1U);
                accum(rowM + x, 2U);
                accum(rowM + xp1, 1U);
                accum(rowC + xm1, 2U);
                accum(rowC + xp1, 2U);
                accum(rowP + xm1, 1U);
                accum(rowP + x, 2U);
                accum(rowP + xp1, 1U);
                if (sumW != 0U) {
                    const uint32_t half = sumW >> 1U;
                    nextR[idx] = static_cast<uint8_t>((sr + half) / sumW);
                    nextG[idx] = static_cast<uint8_t>((sg + half) / sumW);
                    nextB[idx] = static_cast<uint8_t>((sb + half) / sumW);
                    nextWeight[idx] = static_cast<uint8_t>(std::max<uint32_t>(1U, maxW));
                    anyFilled = true;
                } else {
                    nextR[idx] = rPlane[idx];
                    nextG[idx] = gPlane[idx];
                    nextB[idx] = bPlane[idx];
                    nextWeight[idx] = 0U;
                }
            }
        }
        rPlane.swap(nextR);
        gPlane.swap(nextG);
        bPlane.swap(nextB);
        weight.swap(nextWeight);
        if (!anyFilled) {
            break;
        }
    }
}

// L1-cache-resident streaming 1-channel Smooth-Contour kernel:
// Native-scale edge confidence map -> 4-row horizontal Mitchell ring ->
// 3-row vertical Mitchell ring -> implicit-SDF smoothstep AA -> optional Mip1.
inline void UpscaleScalarContour(const uint8_t* src, uint32_t width, uint32_t height, uint32_t scale, bool repeatS,
                                 bool repeatT, uint8_t* dst, uint8_t* mip1Dst = nullptr) {
    const uint32_t outW = width * scale;
    const uint32_t outH = height * scale;
    const uint32_t mip1W = outW >> 1U;
    const auto iw = static_cast<int32_t>(width);
    const auto ih = static_cast<int32_t>(height);
    const auto iOutW = static_cast<int32_t>(outW);

    // 1. Identify all-zero source rows and build native-scale edge confidence map.
    std::vector<uint8_t> rowZero(height, 0U);
    bool allZero = true;
    for (uint32_t y = 0U; y < height; ++y) {
        const bool z = IsRowAllZero(src + static_cast<size_t>(y) * width, width);
        rowZero[y] = z ? 1U : 0U;
        allZero = allZero && z;
    }
    if (allZero) {
        std::memset(dst, 0, static_cast<size_t>(outW) * outH);
        if (mip1Dst != nullptr) {
            std::memset(mip1Dst, 0, static_cast<size_t>(mip1W) * (outH >> 1U));
        }
        return;
    }

    const size_t nativeCount = static_cast<size_t>(width) * height;
    std::vector<uint8_t> edgeConf(nativeCount, 0U);
    std::vector<uint8_t> localMinMap(nativeCount, 0U);
    std::vector<uint8_t> localMaxMap(nativeCount, 0U);
    constexpr float kNativeGradScale = 1.0F / (8.0F * 255.0F);

    for (uint32_t y = 0U; y < height; ++y) {
        const uint32_t ym1 = static_cast<uint32_t>(WrapOrClamp(static_cast<int32_t>(y) - 1, ih, repeatT));
        const uint32_t yp1 = static_cast<uint32_t>(WrapOrClamp(static_cast<int32_t>(y) + 1, ih, repeatT));
        if (rowZero[ym1] != 0U && rowZero[y] != 0U && rowZero[yp1] != 0U) {
            continue;
        }
        const uint8_t* rM = src + static_cast<size_t>(ym1) * width;
        const uint8_t* rC = src + static_cast<size_t>(y) * width;
        const uint8_t* rP = src + static_cast<size_t>(yp1) * width;
        const size_t rowOff = static_cast<size_t>(y) * width;
        for (uint32_t x = 0U; x < width; ++x) {
            const uint32_t xm1 = (x > 0U) ? (x - 1U) : static_cast<uint32_t>(WrapOrClamp(-1, iw, repeatS));
            const uint32_t xp1 = (x + 1U < width) ? (x + 1U) : static_cast<uint32_t>(WrapOrClamp(iw, iw, repeatS));
            const uint8_t p00 = rM[xm1], p01 = rM[x], p02 = rM[xp1];
            const uint8_t p10 = rC[xm1], p11 = rC[x], p12 = rC[xp1];
            const uint8_t p20 = rP[xm1], p21 = rP[x], p22 = rP[xp1];
            const uint8_t mn = std::min({p00, p01, p02, p10, p11, p12, p20, p21, p22});
            const uint8_t mx = std::max({p00, p01, p02, p10, p11, p12, p20, p21, p22});
            localMinMap[rowOff + x] = mn;
            localMaxMap[rowOff + x] = mx;
            // Fast skip when localMax <= 0.55 or (localMax - localMin) <= 0.24.
            if (mx <= 140U || static_cast<uint32_t>(mx - mn) <= 61U) {
                continue;
            }
            const int32_t gx = (static_cast<int32_t>(p02) + 2 * p12 + p22) - (static_cast<int32_t>(p00) + 2 * p10 + p20);
            const int32_t gy = (static_cast<int32_t>(p20) + 2 * p21 + p22) - (static_cast<int32_t>(p00) + 2 * p01 + p02);
            const float nativeGrad = std::sqrt(static_cast<float>(gx * gx + gy * gy)) * kNativeGradScale;
            if (nativeGrad <= 0.18F) {
                continue;
            }
            const float cMax = Smoothstep(0.55F, 0.78F, static_cast<float>(mx) * kInv255);
            const float cSpan = Smoothstep(0.24F, 0.48F, static_cast<float>(mx - mn) * kInv255);
            const float cGrad = Smoothstep(0.18F, 0.40F, nativeGrad);
            edgeConf[rowOff + x] = FloatToByte(cMax * cSpan * cGrad);
        }
    }

    // 2. Streaming row-ring buffers (4-row H-ring + 3-row V-ring, L1-resident).
    std::vector<uint8_t> paddedSrc(width + 4U);
    std::vector<int16_t> zeroHRow(outW, 0);
    std::vector<uint16_t> zeroVRow(outW, 0U);
    std::array<std::vector<int16_t>, 4> hRing;
    std::array<bool, 4> hZero{true, true, true, true};
    for (auto& r : hRing) {
        r.resize(outW);
    }
    std::array<std::vector<uint16_t>, 3> vRing;
    std::array<bool, 3> vZero{true, true, true};
    for (auto& r : vRing) {
        r.resize(outW);
    }
    std::vector<uint16_t> vRowFirst;
    bool vRowFirstZero = true;
    if (repeatT) {
        vRowFirst.resize(outW);
    }

    const auto computeHRow = [&](int32_t sy, uint32_t slot) noexcept {
        const uint32_t ry = static_cast<uint32_t>(WrapOrClamp(sy, ih, repeatT));
        if (rowZero[ry] != 0U) {
            hZero[slot] = true;
            return;
        }
        hZero[slot] = false;
        FillPaddedRow(src + static_cast<size_t>(ry) * width, width, repeatS, paddedSrc.data());
        if (scale == 4U) {
            MitchellHorizRow4x(paddedSrc.data(), width, hRing[slot].data());
        } else {
            MitchellHorizRow2x(paddedSrc.data(), width, hRing[slot].data());
        }
    };

    const auto computeVRow = [&](uint32_t s0, uint32_t s1, uint32_t s2, uint32_t s3,
                                 const std::array<int16_t, 4>& w, uint32_t vSlot) noexcept {
        if (hZero[s0] && hZero[s1] && hZero[s2] && hZero[s3]) {
            vZero[vSlot] = true;
            return;
        }
        vZero[vSlot] = false;
        MitchellVertRow(hZero[s0] ? zeroHRow.data() : hRing[s0].data(),
                        hZero[s1] ? zeroHRow.data() : hRing[s1].data(),
                        hZero[s2] ? zeroHRow.data() : hRing[s2].data(),
                        hZero[s3] ? zeroHRow.data() : hRing[s3].data(), w, vRing[vSlot].data(), outW);
    };

    const float invConfDenom = (scale == 4U) ? (1.0F / (64.0F * 255.0F)) : (1.0F / (16.0F * 255.0F));
    bool prevOutRowZero = false;

    const auto emitOutputRow = [&](uint32_t oy, const uint16_t* vM, bool zM, const uint16_t* vC, bool zC,
                                   const uint16_t* vP, bool zP) noexcept {
        uint8_t* outRow = dst + static_cast<size_t>(oy) * outW;
        if (zM && zC && zP) {
            std::memset(outRow, 0, outW);
            if (mip1Dst != nullptr && (oy & 1U) == 1U) {
                uint8_t* mipRow = mip1Dst + static_cast<size_t>(oy >> 1U) * mip1W;
                if (prevOutRowZero) {
                    std::memset(mipRow, 0, mip1W);
                } else {
                    DownscaleMip1RowR8(dst + static_cast<size_t>(oy - 1U) * outW, outRow, mip1W, mipRow);
                }
            }
            prevOutRowZero = true;
            return;
        }
        if (zM) vM = zeroVRow.data();
        if (zC) vC = zeroVRow.data();
        if (zP) vP = zeroVRow.data();

        uint32_t ny0 = 0U, ny1 = 0U, wy0 = 0U, wy1 = 0U;
        if (scale == 4U) {
            const uint32_t sy = oy >> 2U;
            const uint32_t subY = oy & 3U;
            if (subY == 0U) {
                ny0 = static_cast<uint32_t>(WrapOrClamp(static_cast<int32_t>(sy) - 1, ih, repeatT));
                ny1 = sy;
                wy0 = 3U;
                wy1 = 5U;
            } else if (subY == 1U) {
                ny0 = static_cast<uint32_t>(WrapOrClamp(static_cast<int32_t>(sy) - 1, ih, repeatT));
                ny1 = sy;
                wy0 = 1U;
                wy1 = 7U;
            } else if (subY == 2U) {
                ny0 = sy;
                ny1 = static_cast<uint32_t>(WrapOrClamp(static_cast<int32_t>(sy) + 1, ih, repeatT));
                wy0 = 7U;
                wy1 = 1U;
            } else {
                ny0 = sy;
                ny1 = static_cast<uint32_t>(WrapOrClamp(static_cast<int32_t>(sy) + 1, ih, repeatT));
                wy0 = 5U;
                wy1 = 3U;
            }
        } else {
            const uint32_t sy = oy >> 1U;
            if ((oy & 1U) == 0U) {
                ny0 = static_cast<uint32_t>(WrapOrClamp(static_cast<int32_t>(sy) - 1, ih, repeatT));
                ny1 = sy;
                wy0 = 1U;
                wy1 = 3U;
            } else {
                ny0 = sy;
                ny1 = static_cast<uint32_t>(WrapOrClamp(static_cast<int32_t>(sy) + 1, ih, repeatT));
                wy0 = 3U;
                wy1 = 1U;
            }
        }

        const uint8_t* ec0 = edgeConf.data() + static_cast<size_t>(ny0) * width;
        const uint8_t* ec1 = edgeConf.data() + static_cast<size_t>(ny1) * width;
        const uint8_t* mn0 = localMinMap.data() + static_cast<size_t>(ny0) * width;
        const uint8_t* mn1 = localMinMap.data() + static_cast<size_t>(ny1) * width;
        const uint8_t* mx0 = localMaxMap.data() + static_cast<size_t>(ny0) * width;
        const uint8_t* mx1 = localMaxMap.data() + static_cast<size_t>(ny1) * width;

        const auto evalSdfPixel = [&](uint32_t ox, float conf, float loClamp, float hiClamp) noexcept {
            const uint16_t cVal = vC[ox];
            if (conf <= 0.0F) {
                outRow[ox] = static_cast<uint8_t>((cVal + 8U) >> 4U);
                return;
            }
            const uint32_t oxM1 = (ox > 0U) ? (ox - 1U) : static_cast<uint32_t>(WrapOrClamp(-1, iOutW, repeatS));
            const uint32_t oxP1 =
                (ox + 1U < outW) ? (ox + 1U) : static_cast<uint32_t>(WrapOrClamp(iOutW, iOutW, repeatS));
            const int32_t igx = (static_cast<int32_t>(vM[oxP1]) + 2 * vC[oxP1] + vP[oxP1]) -
                                (static_cast<int32_t>(vM[oxM1]) + 2 * vC[oxM1] + vP[oxM1]);
            const int32_t igy = (static_cast<int32_t>(vP[oxM1]) + 2 * vP[ox] + vP[oxP1]) -
                                (static_cast<int32_t>(vM[oxM1]) + 2 * vM[ox] + vM[oxP1]);
            const float f = static_cast<float>(cVal) * kInv4080;
            const float gradMag = std::sqrt(static_cast<float>(igx * igx + igy * igy)) * kInvGradQ4;
            const float d = (f - 0.5F) / std::max(gradMag, 0.11F);
            constexpr float kHalfWidth = 0.68F;
            const float t = std::clamp((d + kHalfWidth) / (2.0F * kHalfWidth), 0.0F, 1.0F);
            float fSharp = t * t * (3.0F - 2.0F * t);
            fSharp = std::clamp(fSharp, loClamp, hiClamp);
            outRow[ox] = FloatToByte(f + (fSharp - f) * conf);
        };

        for (uint32_t sx = 0U; sx < width; ++sx) {
            const uint32_t nxL = (sx > 0U) ? (sx - 1U) : static_cast<uint32_t>(WrapOrClamp(-1, iw, repeatS));
            const uint32_t nxR = (sx + 1U < width) ? (sx + 1U) : static_cast<uint32_t>(WrapOrClamp(iw, iw, repeatS));
            if (scale == 4U) {
                const uint32_t oxBase = sx * 4U;
                // Left half (subX = 0, 1): bilinear between nxL and sx.
                {
                    const uint32_t e00 = ec0[nxL], e10 = ec0[sx], e01 = ec1[nxL], e11 = ec1[sx];
                    if ((e00 | e10 | e01 | e11) == 0U) {
                        outRow[oxBase + 0U] = static_cast<uint8_t>((vC[oxBase + 0U] + 8U) >> 4U);
                        outRow[oxBase + 1U] = static_cast<uint8_t>((vC[oxBase + 1U] + 8U) >> 4U);
                    } else {
                        const float loC = static_cast<float>(std::min({mn0[nxL], mn0[sx], mn1[nxL], mn1[sx]})) * kInv255;
                        const float hiC = static_cast<float>(std::max({mx0[nxL], mx0[sx], mx1[nxL], mx1[sx]})) * kInv255;
                        const float c0 =
                            static_cast<float>(wy0 * (3U * e00 + 5U * e10) + wy1 * (3U * e01 + 5U * e11)) * invConfDenom;
                        const float c1 =
                            static_cast<float>(wy0 * (1U * e00 + 7U * e10) + wy1 * (1U * e01 + 7U * e11)) * invConfDenom;
                        evalSdfPixel(oxBase + 0U, c0, loC, hiC);
                        evalSdfPixel(oxBase + 1U, c1, loC, hiC);
                    }
                }
                // Right half (subX = 2, 3): bilinear between sx and nxR.
                {
                    const uint32_t e00 = ec0[sx], e10 = ec0[nxR], e01 = ec1[sx], e11 = ec1[nxR];
                    if ((e00 | e10 | e01 | e11) == 0U) {
                        outRow[oxBase + 2U] = static_cast<uint8_t>((vC[oxBase + 2U] + 8U) >> 4U);
                        outRow[oxBase + 3U] = static_cast<uint8_t>((vC[oxBase + 3U] + 8U) >> 4U);
                    } else {
                        const float loC = static_cast<float>(std::min({mn0[sx], mn0[nxR], mn1[sx], mn1[nxR]})) * kInv255;
                        const float hiC = static_cast<float>(std::max({mx0[sx], mx0[nxR], mx1[sx], mx1[nxR]})) * kInv255;
                        const float c2 =
                            static_cast<float>(wy0 * (7U * e00 + 1U * e10) + wy1 * (7U * e01 + 1U * e11)) * invConfDenom;
                        const float c3 =
                            static_cast<float>(wy0 * (5U * e00 + 3U * e10) + wy1 * (5U * e01 + 3U * e11)) * invConfDenom;
                        evalSdfPixel(oxBase + 2U, c2, loC, hiC);
                        evalSdfPixel(oxBase + 3U, c3, loC, hiC);
                    }
                }
            } else {
                const uint32_t oxBase = sx * 2U;
                // Left subpixel (subX = 0): bilinear between nxL (1) and sx (3).
                {
                    const uint32_t e00 = ec0[nxL], e10 = ec0[sx], e01 = ec1[nxL], e11 = ec1[sx];
                    if ((e00 | e10 | e01 | e11) == 0U) {
                        outRow[oxBase + 0U] = static_cast<uint8_t>((vC[oxBase + 0U] + 8U) >> 4U);
                    } else {
                        const float loC = static_cast<float>(std::min({mn0[nxL], mn0[sx], mn1[nxL], mn1[sx]})) * kInv255;
                        const float hiC = static_cast<float>(std::max({mx0[nxL], mx0[sx], mx1[nxL], mx1[sx]})) * kInv255;
                        const float c0 =
                            static_cast<float>(wy0 * (1U * e00 + 3U * e10) + wy1 * (1U * e01 + 3U * e11)) * invConfDenom;
                        evalSdfPixel(oxBase + 0U, c0, loC, hiC);
                    }
                }
                // Right subpixel (subX = 1): bilinear between sx (3) and nxR (1).
                {
                    const uint32_t e00 = ec0[sx], e10 = ec0[nxR], e01 = ec1[sx], e11 = ec1[nxR];
                    if ((e00 | e10 | e01 | e11) == 0U) {
                        outRow[oxBase + 1U] = static_cast<uint8_t>((vC[oxBase + 1U] + 8U) >> 4U);
                    } else {
                        const float loC = static_cast<float>(std::min({mn0[sx], mn0[nxR], mn1[sx], mn1[nxR]})) * kInv255;
                        const float hiC = static_cast<float>(std::max({mx0[sx], mx0[nxR], mx1[sx], mx1[nxR]})) * kInv255;
                        const float c1 =
                            static_cast<float>(wy0 * (3U * e00 + 1U * e10) + wy1 * (3U * e01 + 1U * e11)) * invConfDenom;
                        evalSdfPixel(oxBase + 1U, c1, loC, hiC);
                    }
                }
            }
        }

        if (mip1Dst != nullptr && (oy & 1U) == 1U) {
            DownscaleMip1RowR8(dst + static_cast<size_t>(oy - 1U) * outW, outRow, mip1W,
                               mip1Dst + static_cast<size_t>(oy >> 1U) * mip1W);
        }
        prevOutRowZero = false;
    };

    const auto pushVRow = [&](uint32_t oy) noexcept {
        if (oy == 0U) {
            if (repeatT) {
                vRowFirstZero = vZero[0];
                if (!vRowFirstZero) {
                    std::memcpy(vRowFirst.data(), vRing[0].data(), static_cast<size_t>(outW) * sizeof(uint16_t));
                }
            }
            return;
        }
        if (oy == 1U) {
            const uint32_t prevSlot = repeatT ? 2U : 0U;
            emitOutputRow(0U, vRing[prevSlot].data(), vZero[prevSlot], vRing[0].data(), vZero[0], vRing[1].data(),
                          vZero[1]);
            return;
        }
        const uint32_t prevSlot = (oy - 2U) % 3U;
        const uint32_t curSlot = (oy - 1U) % 3U;
        const uint32_t nextSlot = oy % 3U;
        emitOutputRow(oy - 1U, vRing[prevSlot].data(), vZero[prevSlot], vRing[curSlot].data(), vZero[curSlot],
                      vRing[nextSlot].data(), vZero[nextSlot]);
    };

    // Prime initial 4-row H-ring for sy = -2, -1, 0, 1.
    computeHRow(-2, 0U);
    computeHRow(-1, 1U);
    computeHRow(0, 2U);
    computeHRow(1, 3U);

    // When repeatT is true, row -1 (which equals outH - 1) uses the exact same
    // H-rows {-2, -1, 0, 1} == {h-2, h-1, 0, 1} mod h with the last positive phase.
    if (repeatT) {
        computeVRow(0U, 1U, 2U, 3U, scale == 4U ? kMitchell4xP375 : kMitchell2xP250, 2U);
    }

    for (uint32_t y = 0U; y < height; ++y) {
        const uint32_t sM2 = (y + 0U) & 3U;
        const uint32_t sM1 = (y + 1U) & 3U;
        const uint32_t s0 = (y + 2U) & 3U;
        const uint32_t sP1 = (y + 3U) & 3U;
        if (scale == 4U) {
            const uint32_t oy0 = y * 4U;
            computeVRow(sM2, sM1, s0, sP1, kMitchell4xM375, oy0 % 3U);
            pushVRow(oy0);
            computeVRow(sM2, sM1, s0, sP1, kMitchell4xM125, (oy0 + 1U) % 3U);
            pushVRow(oy0 + 1U);
            computeHRow(static_cast<int32_t>(y) + 2, sM2);
            computeVRow(sM1, s0, sP1, sM2, kMitchell4xP125, (oy0 + 2U) % 3U);
            pushVRow(oy0 + 2U);
            computeVRow(sM1, s0, sP1, sM2, kMitchell4xP375, (oy0 + 3U) % 3U);
            pushVRow(oy0 + 3U);
        } else {
            const uint32_t oy0 = y * 2U;
            computeVRow(sM2, sM1, s0, sP1, kMitchell2xM250, oy0 % 3U);
            pushVRow(oy0);
            computeHRow(static_cast<int32_t>(y) + 2, sM2);
            computeVRow(sM1, s0, sP1, sM2, kMitchell2xP250, (oy0 + 1U) % 3U);
            pushVRow(oy0 + 1U);
        }
    }

    // Emit final row (outH - 1).
    const uint32_t prevSlot = (outH - 2U) % 3U;
    const uint32_t curSlot = (outH - 1U) % 3U;
    emitOutputRow(outH - 1U, vRing[prevSlot].data(), vZero[prevSlot], vRing[curSlot].data(), vZero[curSlot],
                  repeatT ? vRowFirst.data() : vRing[curSlot].data(), repeatT ? vRowFirstZero : vZero[curSlot]);
}

struct Rgb3 {
    float r = 0.0F;
    float g = 0.0F;
    float b = 0.0F;
};

[[nodiscard]] inline float PerceptualRgbDistSq(const Rgb3& a, const Rgb3& b) noexcept {
    const float dr = a.r - b.r;
    const float dg = a.g - b.g;
    const float db = a.b - b.b;
    const float dy = 0.299F * dr + 0.587F * dg + 0.114F * db;
    const float du = db - dy;
    const float dv = dr - dy;
    return dy * dy * 2.0F + du * du * 0.5F + dv * dv * 0.5F;
}

[[nodiscard]] inline Rgb3 SampleBilinear3x3(const Rgb3 c[3][3], float dx, float dy) noexcept {
    const int sx = dx >= 0.0F ? 2 : 0;
    const int sy = dy >= 0.0F ? 2 : 0;
    const float ax = std::abs(dx);
    const float ay = std::abs(dy);
    const float w00 = (1.0F - ax) * (1.0F - ay);
    const float w10 = ax * (1.0F - ay);
    const float w01 = (1.0F - ax) * ay;
    const float w11 = ax * ay;
    const Rgb3& p00 = c[1][1];
    const Rgb3& p10 = c[1][sx];
    const Rgb3& p01 = c[sy][1];
    const Rgb3& p11 = c[sy][sx];
    return {
        p00.r * w00 + p10.r * w10 + p01.r * w01 + p11.r * w11,
        p00.g * w00 + p10.g * w10 + p01.g * w01 + p11.g * w11,
        p00.b * w00 + p10.b * w10 + p01.b * w01 + p11.b * w11,
    };
}

// Color UI path:
// 1. Decoupled alpha via UpscaleScalarContour (skipped if fully opaque).
// 2. 2-pass alpha-weighted straight RGB bleed into A == 0.
// 3. Streaming separable Mitchell-Netravali 4x/2x on straight R, G, B ->
//    1 pass of isotropic 360-degree normal-coupled luminance-guided edge
//    tightening with contrast > 0.14 gate and local-min/max anti-ringing clamp.
// 4. 1-pixel alpha-weighted post-bleed into A == 0 borders.
// 5. Optional Mip1 generation when base + mip1 <= 8 MiB.
inline void UpscaleColorRgba8(std::span<const uint8_t> srcRgba8, uint32_t width, uint32_t height, uint32_t scale,
                              bool repeatS, bool repeatT, PicaUiUpscaleResult& out) {
    const uint32_t outW = width * scale;
    const uint32_t outH = height * scale;
    const size_t nativeCount = static_cast<size_t>(width) * height;
    const size_t outPixels = static_cast<size_t>(outW) * outH;
    const uint64_t baseBytes = static_cast<uint64_t>(outPixels) * 4ULL;
    const uint32_t mip1W = outW >> 1U;
    const uint32_t mip1H = outH >> 1U;
    const uint64_t mip1Bytes = static_cast<uint64_t>(mip1W) * mip1H * 4ULL;
    const bool genMip1 = outW >= 2U && outH >= 2U && (baseBytes + mip1Bytes) <= kPicaUiMaxOutputBytes;

    out.Width = outW;
    out.Height = outH;
    out.Scale = scale;
    out.Format = PicaUiUpscaleFormat::Rgba8;
    out.CompactPixels.clear();
    out.Rgba8.resize(static_cast<size_t>(baseBytes));
    if (genMip1) {
        out.Mip1Width = mip1W;
        out.Mip1Height = mip1H;
        out.Mip1Pixels.resize(static_cast<size_t>(mip1Bytes));
    } else {
        out.Mip1Width = 0U;
        out.Mip1Height = 0U;
        out.Mip1Pixels.clear();
    }

    std::vector<uint8_t> rPlane(nativeCount), gPlane(nativeCount), bPlane(nativeCount), aPlane(nativeCount);
    bool anyTranslucent = false;
    bool anyZeroAlpha = false;
    bool allZeroAlpha = true;
    for (size_t i = 0U; i < nativeCount; ++i) {
        rPlane[i] = srcRgba8[i * 4U + 0U];
        gPlane[i] = srcRgba8[i * 4U + 1U];
        bPlane[i] = srcRgba8[i * 4U + 2U];
        const uint8_t a = srcRgba8[i * 4U + 3U];
        aPlane[i] = a;
        if (a < 255U) {
            anyTranslucent = true;
        }
        if (a == 0U) {
            anyZeroAlpha = true;
        } else {
            allZeroAlpha = false;
        }
    }

    if (allZeroAlpha) {
        std::memset(out.Rgba8.data(), 0, out.Rgba8.size());
        if (genMip1) {
            std::memset(out.Mip1Pixels.data(), 0, out.Mip1Pixels.size());
        }
        return;
    }

    std::vector<uint8_t> outA;
    if (anyTranslucent) {
        outA.resize(outPixels);
        UpscaleScalarContour(aPlane.data(), width, height, scale, repeatS, repeatT, outA.data(), nullptr);
    }
    if (anyZeroAlpha) {
        BleedRgbIntoZeroAlpha(rPlane, gPlane, bPlane, aPlane, width, height, repeatS, repeatT);
    }

    // Streaming Mitchell rings for R, G, B (4-row H-ring + 3-row V-ring per channel).
    std::vector<uint8_t> paddedSrc(width + 4U);
    std::array<std::array<std::vector<int16_t>, 4>, 3> hRing;
    std::array<std::array<std::vector<uint16_t>, 3>, 3> vRing;
    std::array<std::vector<uint16_t>, 3> vRowFirst;
    for (int ch = 0; ch < 3; ++ch) {
        for (auto& r : hRing[ch]) {
            r.resize(outW);
        }
        for (auto& r : vRing[ch]) {
            r.resize(outW);
        }
        if (repeatT) {
            vRowFirst[ch].resize(outW);
        }
    }

    const uint8_t* planes[3] = {rPlane.data(), gPlane.data(), bPlane.data()};
    const auto ih = static_cast<int32_t>(height);
    const auto iOutW = static_cast<int32_t>(outW);

    const auto computeHRow = [&](int32_t sy, uint32_t slot) noexcept {
        const uint32_t ry = static_cast<uint32_t>(WrapOrClamp(sy, ih, repeatT));
        for (int ch = 0; ch < 3; ++ch) {
            FillPaddedRow(planes[ch] + static_cast<size_t>(ry) * width, width, repeatS, paddedSrc.data());
            if (scale == 4U) {
                MitchellHorizRow4x(paddedSrc.data(), width, hRing[ch][slot].data());
            } else {
                MitchellHorizRow2x(paddedSrc.data(), width, hRing[ch][slot].data());
            }
        }
    };

    const auto computeVRow = [&](uint32_t s0, uint32_t s1, uint32_t s2, uint32_t s3,
                                 const std::array<int16_t, 4>& w, uint32_t vSlot) noexcept {
        for (int ch = 0; ch < 3; ++ch) {
            MitchellVertRow(hRing[ch][s0].data(), hRing[ch][s1].data(), hRing[ch][s2].data(), hRing[ch][s3].data(), w,
                            vRing[ch][vSlot].data(), outW);
        }
    };

    const float stepStrength = (scale == 4U) ? 0.78F : 0.65F;

    const auto emitRgbRow = [&](uint32_t oy, const uint16_t* rM, const uint16_t* rC, const uint16_t* rP,
                                const uint16_t* gM, const uint16_t* gC, const uint16_t* gP, const uint16_t* bM,
                                const uint16_t* bC, const uint16_t* bP) noexcept {
        uint8_t* outRow = out.Rgba8.data() + static_cast<size_t>(oy) * outW * 4U;
        const uint8_t* aRow = anyTranslucent ? (outA.data() + static_cast<size_t>(oy) * outW) : nullptr;
        for (uint32_t ox = 0U; ox < outW; ++ox) {
            const uint8_t alpha = aRow != nullptr ? aRow[ox] : 255U;
            if (alpha == 0U) {
                outRow[ox * 4U + 0U] = 0U;
                outRow[ox * 4U + 1U] = 0U;
                outRow[ox * 4U + 2U] = 0U;
                outRow[ox * 4U + 3U] = 0U;
                continue;
            }
            const uint32_t xm1 = (ox > 0U) ? (ox - 1U) : static_cast<uint32_t>(WrapOrClamp(-1, iOutW, repeatS));
            const uint32_t xp1 =
                (ox + 1U < outW) ? (ox + 1U) : static_cast<uint32_t>(WrapOrClamp(iOutW, iOutW, repeatS));

            const uint16_t rMin = std::min({rM[xm1], rM[ox], rM[xp1], rC[xm1], rC[ox], rC[xp1], rP[xm1], rP[ox], rP[xp1]});
            const uint16_t rMax = std::max({rM[xm1], rM[ox], rM[xp1], rC[xm1], rC[ox], rC[xp1], rP[xm1], rP[ox], rP[xp1]});
            const uint16_t gMin = std::min({gM[xm1], gM[ox], gM[xp1], gC[xm1], gC[ox], gC[xp1], gP[xm1], gP[ox], gP[xp1]});
            const uint16_t gMax = std::max({gM[xm1], gM[ox], gM[xp1], gC[xm1], gC[ox], gC[xp1], gP[xm1], gP[ox], gP[xp1]});
            const uint16_t bMin = std::min({bM[xm1], bM[ox], bM[xp1], bC[xm1], bC[ox], bC[xp1], bP[xm1], bP[ox], bP[xp1]});
            const uint16_t bMax = std::max({bM[xm1], bM[ox], bM[xp1], bC[xm1], bC[ox], bC[xp1], bP[xm1], bP[ox], bP[xp1]});

            const uint16_t spanR = static_cast<uint16_t>(rMax - rMin);
            const uint16_t spanG = static_cast<uint16_t>(gMax - gMin);
            const uint16_t spanB = static_cast<uint16_t>(bMax - bMin);
            const uint16_t maxSpan = std::max({spanR, spanG, spanB});

            // Fast skip when 3x3 contrast <= 0.14 (571.2 in Q4): leaves flat areas
            // and smooth painted gradients completely untouched.
            if (maxSpan <= 571U) {
                outRow[ox * 4U + 0U] = static_cast<uint8_t>((rC[ox] + 8U) >> 4U);
                outRow[ox * 4U + 1U] = static_cast<uint8_t>((gC[ox] + 8U) >> 4U);
                outRow[ox * 4U + 2U] = static_cast<uint8_t>((bC[ox] + 8U) >> 4U);
                outRow[ox * 4U + 3U] = alpha;
                continue;
            }

            const float contrast = static_cast<float>(maxSpan) * kInv4080;
            const float edgeStrength = std::clamp((contrast - 0.14F) * 2.5F, 0.0F, 1.0F);

            const uint32_t xs[3] = {xm1, ox, xp1};
            Rgb3 patch[3][3];
            float yPatch[3][3];
            const uint16_t* rRows[3] = {rM, rC, rP};
            const uint16_t* gRows[3] = {gM, gC, gP};
            const uint16_t* bRows[3] = {bM, bC, bP};
            for (int ry = 0; ry < 3; ++ry) {
                for (int rx = 0; rx < 3; ++rx) {
                    const uint32_t xi = xs[rx];
                    const float rf = static_cast<float>(rRows[ry][xi]) * kInv4080;
                    const float gf = static_cast<float>(gRows[ry][xi]) * kInv4080;
                    const float bf = static_cast<float>(bRows[ry][xi]) * kInv4080;
                    patch[ry][rx] = {rf, gf, bf};
                    yPatch[ry][rx] = 0.299F * rf + 0.587F * gf + 0.114F * bf;
                }
            }

            float gx = (yPatch[0][2] + 2.0F * yPatch[1][2] + yPatch[2][2]) -
                       (yPatch[0][0] + 2.0F * yPatch[1][0] + yPatch[2][0]);
            float gy = (yPatch[2][0] + 2.0F * yPatch[2][1] + yPatch[2][2]) -
                       (yPatch[0][0] + 2.0F * yPatch[0][1] + yPatch[0][2]);
            float gradLenSq = gx * gx + gy * gy;

            // Fallback to dominant chroma channel Sobel for isoluminant colored edges.
            if (gradLenSq < 1.0e-5F) {
                const auto chVal = [&](int ry, int rx) noexcept -> float {
                    if (spanR >= spanG && spanR >= spanB) return patch[ry][rx].r;
                    if (spanG >= spanB) return patch[ry][rx].g;
                    return patch[ry][rx].b;
                };
                gx = (chVal(0, 2) + 2.0F * chVal(1, 2) + chVal(2, 2)) -
                     (chVal(0, 0) + 2.0F * chVal(1, 0) + chVal(2, 0));
                gy = (chVal(2, 0) + 2.0F * chVal(2, 1) + chVal(2, 2)) -
                     (chVal(0, 0) + 2.0F * chVal(0, 1) + chVal(0, 2));
                gradLenSq = gx * gx + gy * gy;
            }

            if (gradLenSq < 1.0e-5F) {
                outRow[ox * 4U + 0U] = static_cast<uint8_t>((rC[ox] + 8U) >> 4U);
                outRow[ox * 4U + 1U] = static_cast<uint8_t>((gC[ox] + 8U) >> 4U);
                outRow[ox * 4U + 2U] = static_cast<uint8_t>((bC[ox] + 8U) >> 4U);
                outRow[ox * 4U + 3U] = alpha;
                continue;
            }

            const float invLen = 1.0F / std::sqrt(gradLenSq);
            const float nx = gx * invLen;
            const float ny = gy * invLen;
            const Rgb3 pPlus = SampleBilinear3x3(patch, nx, ny);
            const Rgb3 pMinus = SampleBilinear3x3(patch, -nx, -ny);
            const Rgb3& e = patch[1][1];

            const float dPlusSq = PerceptualRgbDistSq(e, pPlus);
            const float dMinusSq = PerceptualRgbDistSq(e, pMinus);
            const float sumSq = dPlusSq + dMinusSq + 1.0e-5F;
            const float asym = std::abs(dPlusSq - dMinusSq) / sumSq;
            const float asymPush = std::max(0.0F, (asym - 0.18F) / 0.82F);
            const float pull = std::clamp(stepStrength * edgeStrength * asymPush, 0.0F, 0.72F);
            const Rgb3& target = dPlusSq < dMinusSq ? pPlus : pMinus;
            const float outR = std::clamp(e.r + (target.r - e.r) * pull, static_cast<float>(rMin) * kInv4080,
                                          static_cast<float>(rMax) * kInv4080);
            const float outG = std::clamp(e.g + (target.g - e.g) * pull, static_cast<float>(gMin) * kInv4080,
                                          static_cast<float>(gMax) * kInv4080);
            const float outB = std::clamp(e.b + (target.b - e.b) * pull, static_cast<float>(bMin) * kInv4080,
                                          static_cast<float>(bMax) * kInv4080);

            outRow[ox * 4U + 0U] = FloatToByte(outR);
            outRow[ox * 4U + 1U] = FloatToByte(outG);
            outRow[ox * 4U + 2U] = FloatToByte(outB);
            outRow[ox * 4U + 3U] = alpha;
        }
    };

    const auto pushVRow = [&](uint32_t oy) noexcept {
        if (oy == 0U) {
            if (repeatT) {
                for (int ch = 0; ch < 3; ++ch) {
                    std::memcpy(vRowFirst[ch].data(), vRing[ch][0].data(), static_cast<size_t>(outW) * sizeof(uint16_t));
                }
            }
            return;
        }
        if (oy == 1U) {
            const uint32_t prevSlot = repeatT ? 2U : 0U;
            emitRgbRow(0U, vRing[0][prevSlot].data(), vRing[0][0].data(), vRing[0][1].data(),
                       vRing[1][prevSlot].data(), vRing[1][0].data(), vRing[1][1].data(), vRing[2][prevSlot].data(),
                       vRing[2][0].data(), vRing[2][1].data());
            return;
        }
        const uint32_t prevSlot = (oy - 2U) % 3U;
        const uint32_t curSlot = (oy - 1U) % 3U;
        const uint32_t nextSlot = oy % 3U;
        emitRgbRow(oy - 1U, vRing[0][prevSlot].data(), vRing[0][curSlot].data(), vRing[0][nextSlot].data(),
                   vRing[1][prevSlot].data(), vRing[1][curSlot].data(), vRing[1][nextSlot].data(),
                   vRing[2][prevSlot].data(), vRing[2][curSlot].data(), vRing[2][nextSlot].data());
    };

    computeHRow(-2, 0U);
    computeHRow(-1, 1U);
    computeHRow(0, 2U);
    computeHRow(1, 3U);
    if (repeatT) {
        computeVRow(0U, 1U, 2U, 3U, scale == 4U ? kMitchell4xP375 : kMitchell2xP250, 2U);
    }

    for (uint32_t y = 0U; y < height; ++y) {
        const uint32_t sM2 = (y + 0U) & 3U;
        const uint32_t sM1 = (y + 1U) & 3U;
        const uint32_t s0 = (y + 2U) & 3U;
        const uint32_t sP1 = (y + 3U) & 3U;
        if (scale == 4U) {
            const uint32_t oy0 = y * 4U;
            computeVRow(sM2, sM1, s0, sP1, kMitchell4xM375, oy0 % 3U);
            pushVRow(oy0);
            computeVRow(sM2, sM1, s0, sP1, kMitchell4xM125, (oy0 + 1U) % 3U);
            pushVRow(oy0 + 1U);
            computeHRow(static_cast<int32_t>(y) + 2, sM2);
            computeVRow(sM1, s0, sP1, sM2, kMitchell4xP125, (oy0 + 2U) % 3U);
            pushVRow(oy0 + 2U);
            computeVRow(sM1, s0, sP1, sM2, kMitchell4xP375, (oy0 + 3U) % 3U);
            pushVRow(oy0 + 3U);
        } else {
            const uint32_t oy0 = y * 2U;
            computeVRow(sM2, sM1, s0, sP1, kMitchell2xM250, oy0 % 3U);
            pushVRow(oy0);
            computeHRow(static_cast<int32_t>(y) + 2, sM2);
            computeVRow(sM1, s0, sP1, sM2, kMitchell2xP250, (oy0 + 1U) % 3U);
            pushVRow(oy0 + 1U);
        }
    }

    const uint32_t prevSlot = (outH - 2U) % 3U;
    const uint32_t curSlot = (outH - 1U) % 3U;
    emitRgbRow(outH - 1U, vRing[0][prevSlot].data(), vRing[0][curSlot].data(),
               repeatT ? vRowFirst[0].data() : vRing[0][curSlot].data(), vRing[1][prevSlot].data(),
               vRing[1][curSlot].data(), repeatT ? vRowFirst[1].data() : vRing[1][curSlot].data(),
               vRing[2][prevSlot].data(), vRing[2][curSlot].data(),
               repeatT ? vRowFirst[2].data() : vRing[2][curSlot].data());

    // 1-pixel alpha-weighted RGB post-bleed into adjacent A == 0 border texels
    // (alpha stays 0; order-independent since only A == 0 pixels are written
    // and only A > 0 neighbors are read).
    if (anyTranslucent) {
        const auto iOutH = static_cast<int32_t>(outH);
        for (uint32_t y = 0U; y < outH; ++y) {
            const uint32_t ym1 = (y > 0U) ? (y - 1U) : static_cast<uint32_t>(WrapOrClamp(-1, iOutH, repeatT));
            const uint32_t yp1 =
                (y + 1U < outH) ? (y + 1U) : static_cast<uint32_t>(WrapOrClamp(iOutH, iOutH, repeatT));
            const uint8_t* rM = out.Rgba8.data() + static_cast<size_t>(ym1) * outW * 4U;
            uint8_t* rC = out.Rgba8.data() + static_cast<size_t>(y) * outW * 4U;
            const uint8_t* rP = out.Rgba8.data() + static_cast<size_t>(yp1) * outW * 4U;
            for (uint32_t x = 0U; x < outW; ++x) {
                if (rC[x * 4U + 3U] != 0U) {
                    continue;
                }
                const uint32_t xm1 = (x > 0U) ? (x - 1U) : static_cast<uint32_t>(WrapOrClamp(-1, iOutW, repeatS));
                const uint32_t xp1 =
                    (x + 1U < outW) ? (x + 1U) : static_cast<uint32_t>(WrapOrClamp(iOutW, iOutW, repeatS));
                uint32_t sr = 0U, sg = 0U, sb = 0U, sumW = 0U;
                const auto accum = [&](const uint8_t* row, uint32_t nx, uint32_t k) noexcept {
                    const uint32_t a = row[nx * 4U + 3U];
                    if (a != 0U) {
                        const uint32_t w = a * k;
                        sr += static_cast<uint32_t>(row[nx * 4U + 0U]) * w;
                        sg += static_cast<uint32_t>(row[nx * 4U + 1U]) * w;
                        sb += static_cast<uint32_t>(row[nx * 4U + 2U]) * w;
                        sumW += w;
                    }
                };
                accum(rM, xm1, 1U);
                accum(rM, x, 2U);
                accum(rM, xp1, 1U);
                accum(rC, xm1, 2U);
                accum(rC, xp1, 2U);
                accum(rP, xm1, 1U);
                accum(rP, x, 2U);
                accum(rP, xp1, 1U);
                if (sumW != 0U) {
                    const uint32_t half = sumW >> 1U;
                    rC[x * 4U + 0U] = static_cast<uint8_t>((sr + half) / sumW);
                    rC[x * 4U + 1U] = static_cast<uint8_t>((sg + half) / sumW);
                    rC[x * 4U + 2U] = static_cast<uint8_t>((sb + half) / sumW);
                }
            }
        }
    }

    if (genMip1) {
        for (uint32_t my = 0U; my < mip1H; ++my) {
            const uint8_t* r0 = out.Rgba8.data() + static_cast<size_t>(my * 2U) * outW * 4U;
            const uint8_t* r1 = r0 + static_cast<size_t>(outW) * 4U;
            DownscaleMip1RowRgba8(r0, r1, mip1W, out.Mip1Pixels.data() + static_cast<size_t>(my) * mip1W * 4U,
                                  anyTranslucent);
        }
    }
}

} // namespace Detail

// Upscale a decoded RGBA8 2D UI, font, or artwork texture using the
// format-specialized pipeline for `nativeFormat` by `scale` (2 or 4).
// Returns false on invalid dimensions or scale.
inline bool UpscalePicaUiForFormat(std::span<const uint8_t> srcRgba8, uint8_t nativeFormat, uint32_t width,
                                   uint32_t height, uint32_t scale, bool repeatS, bool repeatT,
                                   PicaUiUpscaleResult& out) {
    const size_t nativePixels = static_cast<size_t>(width) * height;
    const size_t expectedBytes = nativePixels * 4U;
    if ((scale != 2U && scale != 4U) || width == 0U || height == 0U || srcRgba8.size() < expectedBytes) {
        return false;
    }

    const PicaUiUpscaleFormat outFormat = PicaUiUpscaleFormatForNative(nativeFormat);
    if (outFormat == PicaUiUpscaleFormat::Rgba8) {
        Detail::UpscaleColorRgba8(srcRgba8, width, height, scale, repeatS, repeatT, out);
        return true;
    }

    const uint32_t outW = width * scale;
    const uint32_t outH = height * scale;
    const uint32_t mip1W = outW >> 1U;
    const uint32_t mip1H = outH >> 1U;
    const size_t outPixels = static_cast<size_t>(outW) * outH;

    out.Width = outW;
    out.Height = outH;
    out.Scale = scale;
    out.Format = outFormat;
    out.Rgba8.clear();

    if (outFormat == PicaUiUpscaleFormat::R8Alpha || outFormat == PicaUiUpscaleFormat::R8Luminance) {
        const uint64_t baseBytes = static_cast<uint64_t>(outPixels);
        const uint64_t mip1Bytes = static_cast<uint64_t>(mip1W) * mip1H;
        const bool genMip1 = outW >= 2U && outH >= 2U && (baseBytes + mip1Bytes) <= kPicaUiMaxOutputBytes;
        out.CompactPixels.resize(static_cast<size_t>(baseBytes));
        if (genMip1) {
            out.Mip1Width = mip1W;
            out.Mip1Height = mip1H;
            out.Mip1Pixels.resize(static_cast<size_t>(mip1Bytes));
        } else {
            out.Mip1Width = 0U;
            out.Mip1Height = 0U;
            out.Mip1Pixels.clear();
        }
        std::vector<uint8_t> plane(nativePixels);
        const size_t chOffset = (outFormat == PicaUiUpscaleFormat::R8Alpha) ? 3U : 0U;
        for (size_t i = 0U; i < nativePixels; ++i) {
            plane[i] = srcRgba8[i * 4U + chOffset];
        }
        Detail::UpscaleScalarContour(plane.data(), width, height, scale, repeatS, repeatT, out.CompactPixels.data(),
                                     genMip1 ? out.Mip1Pixels.data() : nullptr);
        return true;
    }

    // LA4 / LA8 -> Rg8LuminanceAlpha (2 bytes/px).
    const uint64_t baseBytes = static_cast<uint64_t>(outPixels) * 2ULL;
    const uint64_t mip1Bytes = static_cast<uint64_t>(mip1W) * mip1H * 2ULL;
    const bool genMip1 = outW >= 2U && outH >= 2U && (baseBytes + mip1Bytes) <= kPicaUiMaxOutputBytes;
    out.CompactPixels.resize(static_cast<size_t>(baseBytes));
    if (genMip1) {
        out.Mip1Width = mip1W;
        out.Mip1Height = mip1H;
        out.Mip1Pixels.resize(static_cast<size_t>(mip1Bytes));
    } else {
        out.Mip1Width = 0U;
        out.Mip1Height = 0U;
        out.Mip1Pixels.clear();
    }

    std::vector<uint8_t> lPlane(nativePixels);
    std::vector<uint8_t> aPlane(nativePixels);
    bool anyTranslucent = false;
    bool anyZeroAlpha = false;
    bool allZeroAlpha = true;
    for (size_t i = 0U; i < nativePixels; ++i) {
        lPlane[i] = srcRgba8[i * 4U + 0U];
        const uint8_t a = srcRgba8[i * 4U + 3U];
        aPlane[i] = a;
        if (a < 255U) {
            anyTranslucent = true;
        }
        if (a == 0U) {
            anyZeroAlpha = true;
        } else {
            allZeroAlpha = false;
        }
    }

    if (allZeroAlpha) {
        std::memset(out.CompactPixels.data(), 0, out.CompactPixels.size());
        if (genMip1) {
            std::memset(out.Mip1Pixels.data(), 0, out.Mip1Pixels.size());
        }
        return true;
    }

    if (anyZeroAlpha) {
        Detail::BleedPlaneIntoZeroAlpha(lPlane, aPlane, width, height, repeatS, repeatT);
    }

    std::vector<uint8_t> outL(outPixels);
    Detail::UpscaleScalarContour(lPlane.data(), width, height, scale, repeatS, repeatT, outL.data(), nullptr);

    std::vector<uint8_t> outA;
    if (anyTranslucent) {
        outA.resize(outPixels);
        Detail::UpscaleScalarContour(aPlane.data(), width, height, scale, repeatS, repeatT, outA.data(), nullptr);
    }

    // Interleave L and A into RG8 output.
    uint8_t* dst = out.CompactPixels.data();
    size_t i = 0U;
#if SM3DL_UI_UPSCALE_NEON
    if (anyTranslucent) {
        for (; i + 16U <= outPixels; i += 16U) {
            uint8x16x2_t pair;
            pair.val[0] = vld1q_u8(outL.data() + i);
            pair.val[1] = vld1q_u8(outA.data() + i);
            vst2q_u8(dst + i * 2U, pair);
        }
    } else {
        const uint8x16_t opaque = vdupq_n_u8(255U);
        for (; i + 16U <= outPixels; i += 16U) {
            uint8x16x2_t pair;
            pair.val[0] = vld1q_u8(outL.data() + i);
            pair.val[1] = opaque;
            vst2q_u8(dst + i * 2U, pair);
        }
    }
#endif
    if (anyTranslucent) {
        for (; i < outPixels; ++i) {
            dst[i * 2U + 0U] = outL[i];
            dst[i * 2U + 1U] = outA[i];
        }
    } else {
        for (; i < outPixels; ++i) {
            dst[i * 2U + 0U] = outL[i];
            dst[i * 2U + 1U] = 255U;
        }
    }

    if (genMip1) {
        for (uint32_t my = 0U; my < mip1H; ++my) {
            const uint8_t* r0 = dst + static_cast<size_t>(my * 2U) * outW * 2U;
            const uint8_t* r1 = r0 + static_cast<size_t>(outW) * 2U;
            Detail::DownscaleMip1RowRg8(r0, r1, mip1W, out.Mip1Pixels.data() + static_cast<size_t>(my) * mip1W * 2U);
        }
    }
    return true;
}

// Upscale an RGBA8 2D UI or artwork texture by `scale` (2 or 4) into RGBA8 output.
// Returns false on invalid dimensions or scale == 1.
inline bool UpscalePicaUiRgba8(std::span<const uint8_t> srcRgba8, uint32_t width, uint32_t height, uint32_t scale,
                               bool repeatS, bool repeatT, PicaUiUpscaleResult& out) {
    return UpscalePicaUiForFormat(srcRgba8, 0U, width, height, scale, repeatS, repeatT, out);
}

struct PicaUiUpscaleKey {
    uint64_t ContentHash = 0U;
    uint16_t Width = 0U;
    uint16_t Height = 0U;
    uint8_t Scale = 1U;
    uint8_t WrapFlags = 0U; // bit 0 = repeatS, bit 1 = repeatT
    uint8_t NativeFormat = 0U;

    bool operator==(const PicaUiUpscaleKey&) const = default;
};

struct PicaUiUpscaleKeyHash {
    size_t operator()(const PicaUiUpscaleKey& key) const noexcept {
        uint64_t h = key.ContentHash;
        const uint64_t meta = (static_cast<uint64_t>(key.Width) << 40U) |
                              (static_cast<uint64_t>(key.Height) << 24U) |
                              (static_cast<uint64_t>(key.Scale) << 16U) |
                              (static_cast<uint64_t>(key.WrapFlags) << 8U) |
                              static_cast<uint64_t>(key.NativeFormat);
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

// Low-priority background worker that runs UpscalePicaUiForFormat off the render
// thread so newly encountered 2D UI sheets, font pages, HUD icons, and artwork
// never stall frame pacing. Textures draw at native resolution on frame 0 and
// swap in as soon as the background upscale finishes.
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
            return static_cast<uint64_t>(it->second.TotalPixelBytes());
        }
        return 0U;
    }

    bool TakeReady(const PicaUiUpscaleKey& key, PicaUiUpscaleResult& out) {
        std::scoped_lock lock(mMutex);
        const auto it = mReady.find(key);
        if (it == mReady.end()) {
            return false;
        }
        const size_t bytes = it->second.TotalPixelBytes();
        out = std::move(it->second);
        mReady.erase(it);
        mReadyBytes -= std::min(mReadyBytes, bytes);
        return true;
    }

    bool QueueRgba8(const PicaUiUpscaleKey& key, std::span<const uint8_t> baseRgba8, uint8_t nativeFormat) {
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
        job.NativeFormat = nativeFormat;
        job.Rgba8.assign(baseRgba8.begin(), baseRgba8.begin() + static_cast<std::ptrdiff_t>(expected));
        mPendingKeys.insert(key);
        mJobs.push_back(std::move(job));
        EnsureStartedLocked();
        mWorkAvailable.notify_one();
        return true;
    }

    bool QueueRgba8(const PicaUiUpscaleKey& key, std::span<const uint8_t> baseRgba8) {
        return QueueRgba8(key, baseRgba8, key.NativeFormat);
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
        // Stay off core 0 so the game thread (0x2C) cannot preempt this worker
        // while it holds newlib's global malloc lock during image upscaling.
        (void)svcSetThreadCoreMask(CUR_THREAD_HANDLE, 1, 0x6);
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
                ok = UpscalePicaUiForFormat(job.Rgba8, job.NativeFormat, job.Key.Width, job.Key.Height, job.Key.Scale,
                                            repeatS, repeatT, result);
            }

            std::scoped_lock lock(mMutex);
            mPendingKeys.erase(job.Key);
            if (mStopping || activeGen != mGeneration) {
                continue;
            }
            if (!ok || result.BasePixelSpan().empty()) {
                if (mFailedKeys.size() < 512U) {
                    mFailedKeys.insert(job.Key);
                }
                continue;
            }
            const size_t resultBytes = result.TotalPixelBytes();
            while (mReadyBytes + resultBytes > kMaxReadyBytes && !mReadyOrder.empty()) {
                const PicaUiUpscaleKey oldest = mReadyOrder.front();
                mReadyOrder.pop_front();
                if (const auto ev = mReady.find(oldest); ev != mReady.end()) {
                    mReadyBytes -= std::min(mReadyBytes, ev->second.TotalPixelBytes());
                    mReady.erase(ev);
                }
            }
            const auto [it, inserted] = mReady.insert_or_assign(job.Key, std::move(result));
            if (inserted) {
                mReadyOrder.push_back(job.Key);
            }
            mReadyBytes += it->second.TotalPixelBytes();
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
