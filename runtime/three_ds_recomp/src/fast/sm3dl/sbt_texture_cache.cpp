#include "sm3dl/renderer/sbt_texture_cache.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

#if !defined(_WIN32)
#include <sys/stat.h>
#endif

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace Sm3dl::Renderer {

namespace {

inline constexpr uint64_t kFnvOffsetBasis = 0xCBF29CE484222325ULL;
inline constexpr uint64_t kFnvPrime = 0x100000001B3ULL;

constexpr void StoreLe16(uint8_t* dst, uint16_t v) noexcept {
    dst[0] = static_cast<uint8_t>(v & 0xFFU);
    dst[1] = static_cast<uint8_t>((v >> 8U) & 0xFFU);
}

constexpr void StoreLe32(uint8_t* dst, uint32_t v) noexcept {
    dst[0] = static_cast<uint8_t>(v & 0xFFU);
    dst[1] = static_cast<uint8_t>((v >> 8U) & 0xFFU);
    dst[2] = static_cast<uint8_t>((v >> 16U) & 0xFFU);
    dst[3] = static_cast<uint8_t>((v >> 24U) & 0xFFU);
}

constexpr void StoreLe64(uint8_t* dst, uint64_t v) noexcept {
    for (uint32_t i = 0U; i < 8U; ++i) {
        dst[i] = static_cast<uint8_t>((v >> (i * 8U)) & 0xFFU);
    }
}

[[nodiscard]] constexpr uint16_t LoadLe16(const uint8_t* src) noexcept {
    return static_cast<uint16_t>(src[0]) | (static_cast<uint16_t>(src[1]) << 8U);
}

[[nodiscard]] constexpr uint32_t LoadLe32(const uint8_t* src) noexcept {
    return static_cast<uint32_t>(src[0]) | (static_cast<uint32_t>(src[1]) << 8U) |
           (static_cast<uint32_t>(src[2]) << 16U) | (static_cast<uint32_t>(src[3]) << 24U);
}

[[nodiscard]] constexpr uint64_t LoadLe64(const uint8_t* src) noexcept {
    uint64_t out = 0U;
    for (uint32_t i = 0U; i < 8U; ++i) {
        out |= static_cast<uint64_t>(src[i]) << (i * 8U);
    }
    return out;
}

[[nodiscard]] inline uint16_t PackRgb565(uint8_t r, uint8_t g, uint8_t b) noexcept {
    const uint32_t r5 = (static_cast<uint32_t>(r) * 31U + 127U) / 255U;
    const uint32_t g6 = (static_cast<uint32_t>(g) * 63U + 127U) / 255U;
    const uint32_t b5 = (static_cast<uint32_t>(b) * 31U + 127U) / 255U;
    return static_cast<uint16_t>((r5 << 11U) | (g6 << 5U) | b5);
}

inline void ExpandRgb565(uint16_t c, uint8_t& r, uint8_t& g, uint8_t& b) noexcept {
    const uint32_t r5 = (c >> 11U) & 0x1FU;
    const uint32_t g6 = (c >> 5U) & 0x3FU;
    const uint32_t b5 = c & 0x1FU;
    r = static_cast<uint8_t>((r5 << 3U) | (r5 >> 2U));
    g = static_cast<uint8_t>((g6 << 2U) | (g6 >> 4U));
    b = static_cast<uint8_t>((b5 << 3U) | (b5 >> 2U));
}

inline void BuildBc1Palette4(uint16_t c0, uint16_t c1, uint8_t palR[4], uint8_t palG[4],
                             uint8_t palB[4]) noexcept {
    ExpandRgb565(c0, palR[0], palG[0], palB[0]);
    ExpandRgb565(c1, palR[1], palG[1], palB[1]);
    palR[2] = static_cast<uint8_t>((static_cast<uint32_t>(palR[0]) * 2U + palR[1]) / 3U);
    palG[2] = static_cast<uint8_t>((static_cast<uint32_t>(palG[0]) * 2U + palG[1]) / 3U);
    palB[2] = static_cast<uint8_t>((static_cast<uint32_t>(palB[0]) * 2U + palB[1]) / 3U);
    palR[3] = static_cast<uint8_t>((static_cast<uint32_t>(palR[0]) + static_cast<uint32_t>(palR[1]) * 2U) / 3U);
    palG[3] = static_cast<uint8_t>((static_cast<uint32_t>(palG[0]) + static_cast<uint32_t>(palG[1]) * 2U) / 3U);
    palB[3] = static_cast<uint8_t>((static_cast<uint32_t>(palB[0]) + static_cast<uint32_t>(palB[1]) * 2U) / 3U);
}

[[nodiscard]] inline uint8_t SolveLeastSquaresChannel(int64_t num, int64_t det) noexcept {
    if (num <= 0) {
        return 0U;
    }
    const int64_t value = (num * 6 + det) / (det * 2);
    if (value >= 255) {
        return 255U;
    }
    return static_cast<uint8_t>(value);
}

inline void FetchBlock4x4(const uint8_t* rgba8, uint32_t width, uint32_t height, uint32_t x0, uint32_t y0,
                          uint8_t dstRgba[64]) noexcept {
    const size_t rowStride = static_cast<size_t>(width) * 4U;
    if (x0 + 4U <= width && y0 + 4U <= height) {
        const uint8_t* rowPtr = rgba8 + static_cast<size_t>(y0) * rowStride + static_cast<size_t>(x0) * 4U;
        std::memcpy(dstRgba + 0U, rowPtr, 16U);
        std::memcpy(dstRgba + 16U, rowPtr + rowStride, 16U);
        std::memcpy(dstRgba + 32U, rowPtr + rowStride * 2U, 16U);
        std::memcpy(dstRgba + 48U, rowPtr + rowStride * 3U, 16U);
        return;
    }
    const uint32_t maxX = width - 1U;
    const uint32_t maxY = height - 1U;
    for (uint32_t by = 0U; by < 4U; ++by) {
        const uint32_t sy = std::min<uint32_t>(y0 + by, maxY);
        const uint8_t* rowPtr = rgba8 + static_cast<size_t>(sy) * rowStride;
        for (uint32_t bx = 0U; bx < 4U; ++bx) {
            const uint32_t sx = std::min<uint32_t>(x0 + bx, maxX);
            const size_t dstOff = (static_cast<size_t>(by) * 4U + bx) * 4U;
            std::memcpy(dstRgba + dstOff, rowPtr + static_cast<size_t>(sx) * 4U, 4U);
        }
    }
}

[[nodiscard]] inline uint32_t ScoreBc1PaletteScalar(const uint8_t r[16], const uint8_t g[16], const uint8_t b[16],
                                                    const uint8_t active[16], uint16_t c0, uint16_t c1,
                                                    uint8_t outIdx[16], uint32_t& outPacked) noexcept {
    if (c0 == c1) {
        uint8_t pr = 0U, pg = 0U, pb = 0U;
        ExpandRgb565(c0, pr, pg, pb);
        uint32_t totalErr = 0U;
        for (uint32_t i = 0U; i < 16U; ++i) {
            outIdx[i] = 0U;
            if (active[i] != 0U) {
                const int32_t dr = static_cast<int32_t>(r[i]) - static_cast<int32_t>(pr);
                const int32_t dg = static_cast<int32_t>(g[i]) - static_cast<int32_t>(pg);
                const int32_t db = static_cast<int32_t>(b[i]) - static_cast<int32_t>(pb);
                totalErr += static_cast<uint32_t>(2 * dr * dr + 4 * dg * dg + db * db);
            }
        }
        outPacked = 0U;
        return totalErr;
    }
    uint8_t palR[4], palG[4], palB[4];
    BuildBc1Palette4(c0, c1, palR, palG, palB);
    uint32_t totalErr = 0U;
    uint32_t packed = 0U;
    for (uint32_t i = 0U; i < 16U; ++i) {
        uint32_t bestErr = 0xFFFFFFFFU;
        uint32_t bestK = 0U;
        const int32_t ri = static_cast<int32_t>(r[i]);
        const int32_t gi = static_cast<int32_t>(g[i]);
        const int32_t bi = static_cast<int32_t>(b[i]);
        for (uint32_t k = 0U; k < 4U; ++k) {
            const int32_t dr = ri - static_cast<int32_t>(palR[k]);
            const int32_t dg = gi - static_cast<int32_t>(palG[k]);
            const int32_t db = bi - static_cast<int32_t>(palB[k]);
            const uint32_t err = static_cast<uint32_t>(2 * dr * dr + 4 * dg * dg + db * db);
            if (err < bestErr) {
                bestErr = err;
                bestK = k;
            }
        }
        outIdx[i] = static_cast<uint8_t>(bestK);
        packed |= (bestK << (i * 2U));
        if (active[i] != 0U) {
            totalErr += bestErr;
        }
    }
    outPacked = packed;
    return totalErr;
}

inline bool RefineBc1EndpointsLeastSquares(const uint8_t r[16], const uint8_t g[16], const uint8_t b[16],
                                           const uint8_t active[16], const uint8_t idx[16], uint16_t& outC0,
                                           uint16_t& outC1) noexcept {
    static constexpr int64_t kWeightA[4] = {3, 0, 2, 1};
    static constexpr int64_t kWeightB[4] = {0, 3, 1, 2};
    int64_t aa = 0;
    int64_t bb = 0;
    int64_t ab = 0;
    int64_t xr = 0, xg = 0, xb = 0;
    int64_t yr = 0, yg = 0, yb = 0;
    for (uint32_t i = 0U; i < 16U; ++i) {
        if (active[i] == 0U) {
            continue;
        }
        const int64_t wa = kWeightA[idx[i]];
        const int64_t wb = kWeightB[idx[i]];
        aa += wa * wa;
        bb += wb * wb;
        ab += wa * wb;
        const int64_t ri = static_cast<int64_t>(r[i]);
        const int64_t gi = static_cast<int64_t>(g[i]);
        const int64_t bi = static_cast<int64_t>(b[i]);
        xr += wa * ri;
        xg += wa * gi;
        xb += wa * bi;
        yr += wb * ri;
        yg += wb * gi;
        yb += wb * bi;
    }
    const int64_t det = aa * bb - ab * ab;
    if (det <= 0) {
        return false;
    }
    const uint8_t aR = SolveLeastSquaresChannel(bb * xr - ab * yr, det);
    const uint8_t aG = SolveLeastSquaresChannel(bb * xg - ab * yg, det);
    const uint8_t aB = SolveLeastSquaresChannel(bb * xb - ab * yb, det);
    const uint8_t bR = SolveLeastSquaresChannel(aa * yr - ab * xr, det);
    const uint8_t bG = SolveLeastSquaresChannel(aa * yg - ab * xg, det);
    const uint8_t bB = SolveLeastSquaresChannel(aa * yb - ab * xb, det);
    uint16_t nc0 = PackRgb565(aR, aG, aB);
    uint16_t nc1 = PackRgb565(bR, bG, bB);
    if (nc0 < nc1) {
        std::swap(nc0, nc1);
    }
    outC0 = nc0;
    outC1 = nc1;
    return true;
}

inline void EncodeBc3AlphaBlockScalar(const uint8_t a[16], uint8_t out8[8]) noexcept {
    uint8_t minA = 255U;
    uint8_t maxA = 0U;
    uint8_t minInt = 255U;
    uint8_t maxInt = 0U;
    bool hasExtreme = false;
    bool hasInterior = false;
    for (uint32_t i = 0U; i < 16U; ++i) {
        const uint8_t v = a[i];
        if (v < minA) minA = v;
        if (v > maxA) maxA = v;
        if (v == 0U || v == 255U) {
            hasExtreme = true;
        } else {
            hasInterior = true;
            if (v < minInt) minInt = v;
            if (v > maxInt) maxInt = v;
        }
    }
    if (minA == maxA) {
        out8[0] = minA;
        out8[1] = minA;
        std::memset(out8 + 2U, 0, 6U);
        return;
    }

    auto scoreAlphaPalette = [&](const uint8_t pal[8], uint64_t& outBits) noexcept -> uint32_t {
        uint32_t totalErr = 0U;
        uint64_t bits = 0U;
        for (uint32_t i = 0U; i < 16U; ++i) {
            const int32_t ai = static_cast<int32_t>(a[i]);
            uint32_t bestErr = 0xFFFFFFFFU;
            uint32_t bestK = 0U;
            for (uint32_t k = 0U; k < 8U; ++k) {
                const int32_t d = ai - static_cast<int32_t>(pal[k]);
                const uint32_t err = static_cast<uint32_t>(d * d);
                if (err < bestErr) {
                    bestErr = err;
                    bestK = k;
                }
            }
            totalErr += bestErr;
            bits |= static_cast<uint64_t>(bestK) << (i * 3U);
        }
        outBits = bits;
        return totalErr;
    };

    // 8-alpha interpolated mode (a0 > a1)
    uint8_t pal8[8];
    pal8[0] = maxA;
    pal8[1] = minA;
    pal8[2] = static_cast<uint8_t>((static_cast<uint32_t>(maxA) * 6U + minA) / 7U);
    pal8[3] = static_cast<uint8_t>((static_cast<uint32_t>(maxA) * 5U + static_cast<uint32_t>(minA) * 2U) / 7U);
    pal8[4] = static_cast<uint8_t>((static_cast<uint32_t>(maxA) * 4U + static_cast<uint32_t>(minA) * 3U) / 7U);
    pal8[5] = static_cast<uint8_t>((static_cast<uint32_t>(maxA) * 3U + static_cast<uint32_t>(minA) * 4U) / 7U);
    pal8[6] = static_cast<uint8_t>((static_cast<uint32_t>(maxA) * 2U + static_cast<uint32_t>(minA) * 5U) / 7U);
    pal8[7] = static_cast<uint8_t>((static_cast<uint32_t>(maxA) + static_cast<uint32_t>(minA) * 6U) / 7U);
    uint64_t bestBits = 0U;
    uint32_t bestErr = scoreAlphaPalette(pal8, bestBits);
    uint8_t bestA0 = maxA;
    uint8_t bestA1 = minA;

    // 6-alpha + exact 0/255 mode (a0 <= a1) when extremes and interior alphas coexist
    if (hasExtreme && hasInterior) {
        uint8_t pal6[8];
        pal6[0] = minInt;
        pal6[1] = maxInt;
        pal6[2] = static_cast<uint8_t>((static_cast<uint32_t>(minInt) * 4U + maxInt) / 5U);
        pal6[3] = static_cast<uint8_t>((static_cast<uint32_t>(minInt) * 3U + static_cast<uint32_t>(maxInt) * 2U) / 5U);
        pal6[4] = static_cast<uint8_t>((static_cast<uint32_t>(minInt) * 2U + static_cast<uint32_t>(maxInt) * 3U) / 5U);
        pal6[5] = static_cast<uint8_t>((static_cast<uint32_t>(minInt) + static_cast<uint32_t>(maxInt) * 4U) / 5U);
        pal6[6] = 0U;
        pal6[7] = 255U;
        uint64_t bits6 = 0U;
        const uint32_t err6 = scoreAlphaPalette(pal6, bits6);
        if (err6 < bestErr) {
            bestA0 = minInt;
            bestA1 = maxInt;
            bestBits = bits6;
        }
    }

    out8[0] = bestA0;
    out8[1] = bestA1;
    for (uint32_t b = 0U; b < 6U; ++b) {
        out8[2U + b] = static_cast<uint8_t>((bestBits >> (b * 8U)) & 0xFFU);
    }
}

inline constexpr uint8_t kBc7Weights2[4] = {0U, 21U, 43U, 64U};

inline constexpr uint8_t kBc7Weights3[8] = {0U, 9U, 18U, 27U, 37U, 46U, 55U, 64U};

inline constexpr uint8_t kBc7Weights4[16] = {
    0U, 4U, 9U, 13U, 17U, 21U, 26U, 30U,
    34U, 38U, 43U, 47U, 51U, 55U, 60U, 64U,
};

inline constexpr uint16_t kBc7Partition2[64] = {
    0xCCCCU, 0x8888U, 0xEEEEU, 0xECC8U, 0xC880U, 0xFEECU, 0xFEC8U, 0xEC80U,
    0xC800U, 0xFFECU, 0xFE80U, 0xE800U, 0xFFE8U, 0xFF00U, 0xFFF0U, 0xF000U,
    0xF710U, 0x008EU, 0x7100U, 0x08CEU, 0x008CU, 0x7310U, 0x3100U, 0x8CCEU,
    0x088CU, 0x3110U, 0x6666U, 0x366CU, 0x17E8U, 0x0FF0U, 0x718EU, 0x399CU,
    0xAAAAU, 0xF0F0U, 0x5A5AU, 0x33CCU, 0x3C3CU, 0x55AAU, 0x9696U, 0xA55AU,
    0x73CEU, 0x13C8U, 0x324CU, 0x3BDCU, 0x6996U, 0xC33CU, 0x9966U, 0x0660U,
    0x0272U, 0x04E4U, 0x4E40U, 0x2720U, 0xC936U, 0x936CU, 0x39C6U, 0x639CU,
    0x9336U, 0x9CC6U, 0x817EU, 0xE718U, 0xCCF0U, 0x0FCCU, 0x7744U, 0xEE22U,
};

inline constexpr uint8_t kBc7Anchor2[64] = {
    15U, 15U, 15U, 15U, 15U, 15U, 15U, 15U,
    15U, 15U, 15U, 15U, 15U, 15U, 15U, 15U,
    15U,  2U,  8U,  2U,  2U,  8U,  8U, 15U,
     2U,  8U,  2U,  2U,  8U,  8U,  2U,  2U,
    15U, 15U,  6U,  8U,  2U,  8U, 15U, 15U,
     2U,  8U,  2U,  2U,  2U, 15U, 15U,  6U,
     6U,  2U,  6U,  8U, 15U, 15U,  2U,  2U,
    15U, 15U, 15U, 15U, 15U,  2U,  2U, 15U,
};

[[nodiscard]] constexpr uint32_t ReadBc7Bits(uint64_t lo, uint64_t hi, uint32_t bitPos,
                                             uint32_t count) noexcept {
    const uint32_t mask = (1U << count) - 1U;
    if (bitPos + count <= 64U) {
        return static_cast<uint32_t>((lo >> bitPos) & mask);
    }
    if (bitPos >= 64U) {
        return static_cast<uint32_t>((hi >> (bitPos - 64U)) & mask);
    }
    const uint32_t loBits = 64U - bitPos;
    const uint64_t combined = (lo >> bitPos) | (hi << loBits);
    return static_cast<uint32_t>(combined & mask);
}

[[nodiscard]] constexpr uint32_t ExpandBc7Quantized(uint32_t v, uint32_t bits) noexcept {
    const uint32_t shifted = (v << (8U - bits)) & 0xFFU;
    return shifted | (shifted >> bits);
}

[[nodiscard]] inline uint32_t BuildBc7OpaqueIndexMask(uint32_t e0, uint32_t e1,
                                                      const uint8_t* weights,
                                                      uint32_t count) noexcept {
    uint32_t mask = 0U;
    for (uint32_t k = 0U; k < count; ++k) {
        const uint32_t w = weights[k];
        if ((((64U - w) * e0 + w * e1 + 32U) >> 6U) == 255U) {
            mask |= 1U << k;
        }
    }
    return mask;
}

[[nodiscard]] inline bool CheckBc7SingleSubsetOpaqueIndices(uint64_t lo, uint64_t hi,
                                                            uint32_t e0, uint32_t e1,
                                                            uint32_t idxBitStart,
                                                            uint32_t idxBits) noexcept {
    if (e0 == 255U && e1 == 255U) {
        return true;
    }
    if (e0 != 255U && e1 != 255U) {
        return false; // Interpolation never exceeds max(e0, e1).
    }
    const uint8_t* weights = idxBits == 2U ? kBc7Weights2 : (idxBits == 3U ? kBc7Weights3 : kBc7Weights4);
    const uint32_t opaqueIdx = BuildBc7OpaqueIndexMask(e0, e1, weights, 1U << idxBits);
    uint32_t bitPos = idxBitStart;
    const uint32_t anchorIdx = ReadBc7Bits(lo, hi, bitPos, idxBits - 1U);
    if (((opaqueIdx >> anchorIdx) & 1U) == 0U) {
        return false;
    }
    bitPos += idxBits - 1U;
    for (uint32_t i = 1U; i < 16U; ++i) {
        const uint32_t idx = ReadBc7Bits(lo, hi, bitPos, idxBits);
        if (((opaqueIdx >> idx) & 1U) == 0U) {
            return false;
        }
        bitPos += idxBits;
    }
    return true;
}

inline constexpr int32_t kBc7MidSum4[15] = {
    4, 13, 22, 30, 38, 47, 56, 64, 72, 81, 90, 98, 106, 115, 124,
};

[[nodiscard]] inline uint8_t SolveBc7LeastSquaresChannel(int64_t num, int64_t det) noexcept {
    if (num <= 0) {
        return 0U;
    }
    const int64_t value = (num * 128 + det) / (det * 2);
    if (value >= 255) {
        return 255U;
    }
    return static_cast<uint8_t>(value);
}

[[nodiscard]] inline uint8_t ChooseBc7EndpointPBit(uint8_t r, uint8_t g, uint8_t b, uint8_t a,
                                                   bool opaque) noexcept {
    if (opaque || a == 255U) {
        return 1U;
    }
    if (a == 0U) {
        return 0U;
    }
    const uint32_t oddScore = (r & 1U) + (g & 1U) + (b & 1U) + ((a & 1U) << 1U);
    return oddScore >= 3U ? 1U : 0U;
}

inline void QuantizeBc7Endpoint(uint8_t& r, uint8_t& g, uint8_t& b, uint8_t& a, uint8_t p) noexcept {
    if (p != 0U) {
        r |= 1U;
        g |= 1U;
        b |= 1U;
        a |= 1U;
    } else {
        r &= 0xFEU;
        g &= 0xFEU;
        b &= 0xFEU;
        a &= 0xFEU;
    }
}

inline void BuildBc7Palette16(uint8_t e0r, uint8_t e0g, uint8_t e0b, uint8_t e0a,
                              uint8_t e1r, uint8_t e1g, uint8_t e1b, uint8_t e1a,
                              uint8_t palR[16], uint8_t palG[16], uint8_t palB[16],
                              uint8_t palA[16]) noexcept {
    for (uint32_t k = 0U; k < 16U; ++k) {
        const uint32_t wb = kBc7Weights4[k];
        const uint32_t wa = 64U - wb;
        palR[k] = static_cast<uint8_t>((wa * e0r + wb * e1r + 32U) >> 6U);
        palG[k] = static_cast<uint8_t>((wa * e0g + wb * e1g + 32U) >> 6U);
        palB[k] = static_cast<uint8_t>((wa * e0b + wb * e1b + 32U) >> 6U);
        palA[k] = static_cast<uint8_t>((wa * e0a + wb * e1a + 32U) >> 6U);
    }
}

inline void PackBc7Mode6Block(uint8_t e0r, uint8_t e0g, uint8_t e0b, uint8_t e0a,
                              uint8_t e1r, uint8_t e1g, uint8_t e1b, uint8_t e1a,
                              const uint8_t idxIn[16], uint8_t out16[16]) noexcept {
    uint8_t idx[16];
    if (idxIn[0] >= 8U) {
        std::swap(e0r, e1r);
        std::swap(e0g, e1g);
        std::swap(e0b, e1b);
        std::swap(e0a, e1a);
        for (uint32_t i = 0U; i < 16U; ++i) {
            idx[i] = static_cast<uint8_t>(15U - idxIn[i]);
        }
    } else {
        std::memcpy(idx, idxIn, 16U);
    }

    const uint64_t p0 = static_cast<uint64_t>(e0r & 1U);
    const uint64_t p1 = static_cast<uint64_t>(e1r & 1U);
    uint64_t lo = 0x40ULL; // Mode 6 (bits 0..6 = 0b1000000)
    lo |= static_cast<uint64_t>(e0r >> 1U) << 7U;
    lo |= static_cast<uint64_t>(e1r >> 1U) << 14U;
    lo |= static_cast<uint64_t>(e0g >> 1U) << 21U;
    lo |= static_cast<uint64_t>(e1g >> 1U) << 28U;
    lo |= static_cast<uint64_t>(e0b >> 1U) << 35U;
    lo |= static_cast<uint64_t>(e1b >> 1U) << 42U;
    lo |= static_cast<uint64_t>(e0a >> 1U) << 49U;
    lo |= static_cast<uint64_t>(e1a >> 1U) << 56U;
    lo |= p0 << 63U;

    uint64_t hi = p1; // Bit 64
    hi |= static_cast<uint64_t>(idx[0] & 7U) << 1U; // Bits 65..67 (3-bit anchor index)
    for (uint32_t i = 1U; i < 16U; ++i) {
        hi |= static_cast<uint64_t>(idx[i] & 15U) << (i * 4U); // Bits 68..127
    }

    StoreLe64(out16 + 0U, lo);
    StoreLe64(out16 + 8U, hi);
}

inline void PackBc7ConstantBlock(uint8_t r, uint8_t g, uint8_t b, uint8_t a, uint8_t out16[16]) noexcept {
    const uint8_t p = r & 1U;
    if ((g & 1U) == p && (b & 1U) == p && (a & 1U) == p) {
        const uint8_t zeroIdx[16] = {};
        PackBc7Mode6Block(r, g, b, a, r, g, b, a, zeroIdx, out16);
        return;
    }
    const bool preferZeroExact = (a == 0U) || (r != 255U && g != 255U && b != 255U && a != 255U);
    auto splitChannel = [preferZeroExact](uint8_t v, uint8_t& e0, uint8_t& e1) noexcept {
        if (preferZeroExact) {
            if ((v & 1U) == 0U) {
                e0 = v;
                e1 = static_cast<uint8_t>(v + 1U);
            } else if (v < 255U) {
                e0 = static_cast<uint8_t>(v - 1U);
                e1 = static_cast<uint8_t>(v + 2U);
            } else {
                e0 = 254U;
                e1 = 255U;
            }
        } else {
            if ((v & 1U) != 0U) {
                e0 = v;
                e1 = static_cast<uint8_t>(v - 1U);
            } else if (v > 0U) {
                e0 = static_cast<uint8_t>(v + 1U);
                e1 = static_cast<uint8_t>(v - 2U);
            } else {
                e0 = 1U;
                e1 = 0U;
            }
        }
    };
    uint8_t e0r = 0U, e1r = 0U, e0g = 0U, e1g = 0U, e0b = 0U, e1b = 0U, e0a = 0U, e1a = 0U;
    splitChannel(r, e0r, e1r);
    splitChannel(g, e0g, e1g);
    splitChannel(b, e0b, e1b);
    splitChannel(a, e0a, e1a);
    const uint8_t idx7[16] = {7U, 7U, 7U, 7U, 7U, 7U, 7U, 7U, 7U, 7U, 7U, 7U, 7U, 7U, 7U, 7U};
    PackBc7Mode6Block(e0r, e0g, e0b, e0a, e1r, e1g, e1b, e1a, idx7, out16);
}

[[nodiscard]] inline uint32_t ScoreBc7Mode6Scalar(const uint8_t r[16], const uint8_t g[16],
                                                  const uint8_t b[16], const uint8_t a[16],
                                                  const uint8_t active[16], bool opaque, bool hasZeroAlpha,
                                                  uint8_t e0r, uint8_t e0g, uint8_t e0b, uint8_t e0a,
                                                  uint8_t e1r, uint8_t e1g, uint8_t e1b, uint8_t e1a,
                                                  uint8_t outIdx[16]) noexcept {
    const int32_t dR = static_cast<int32_t>(e1r) - static_cast<int32_t>(e0r);
    const int32_t dG = static_cast<int32_t>(e1g) - static_cast<int32_t>(e0g);
    const int32_t dB = static_cast<int32_t>(e1b) - static_cast<int32_t>(e0b);
    const int32_t dA = static_cast<int32_t>(e1a) - static_cast<int32_t>(e0a);
    const int32_t len2 = dR * dR + dG * dG + dB * dB + (opaque ? 0 : (2 * dA * dA));

    if (len2 == 0) {
        uint32_t totalErr = 0U;
        for (uint32_t i = 0U; i < 16U; ++i) {
            outIdx[i] = 0U;
            if (active[i] != 0U) {
                const int32_t er = static_cast<int32_t>(r[i]) - static_cast<int32_t>(e0r);
                const int32_t eg = static_cast<int32_t>(g[i]) - static_cast<int32_t>(e0g);
                const int32_t eb = static_cast<int32_t>(b[i]) - static_cast<int32_t>(e0b);
                totalErr += static_cast<uint32_t>(er * er + eg * eg + eb * eb);
            }
            if (!opaque) {
                const int32_t ea = static_cast<int32_t>(a[i]) - static_cast<int32_t>(e0a);
                totalErr += static_cast<uint32_t>(2 * ea * ea);
            }
        }
        return totalErr;
    }

    uint8_t palR[16], palG[16], palB[16], palA[16];
    BuildBc7Palette16(e0r, e0g, e0b, e0a, e1r, e1g, e1b, e1a, palR, palG, palB, palA);

    int32_t thresh[15];
    for (uint32_t m = 0U; m < 15U; ++m) {
        thresh[m] = kBc7MidSum4[m] * len2;
    }
    const uint8_t zeroAlphaIdx = (e0a <= e1a) ? 0U : 15U;
    const int32_t dA2 = opaque ? 0 : (dA * 2);

    uint32_t totalErr = 0U;
    for (uint32_t i = 0U; i < 16U; ++i) {
        uint32_t k = 0U;
        if (hasZeroAlpha && active[i] == 0U) {
            k = zeroAlphaIdx;
        } else {
            int32_t dot = (static_cast<int32_t>(r[i]) - static_cast<int32_t>(e0r)) * dR +
                          (static_cast<int32_t>(g[i]) - static_cast<int32_t>(e0g)) * dG +
                          (static_cast<int32_t>(b[i]) - static_cast<int32_t>(e0b)) * dB;
            if (!opaque) {
                dot += (static_cast<int32_t>(a[i]) - static_cast<int32_t>(e0a)) * dA2;
            }
            const int32_t dot128 = dot << 7;
            if (dot128 > thresh[7]) k += 8U;
            if (dot128 > thresh[k + 3U]) k += 4U;
            if (dot128 > thresh[k + 1U]) k += 2U;
            if (dot128 > thresh[k]) k += 1U;
        }
        outIdx[i] = static_cast<uint8_t>(k);
        if (active[i] != 0U) {
            const int32_t er = static_cast<int32_t>(r[i]) - static_cast<int32_t>(palR[k]);
            const int32_t eg = static_cast<int32_t>(g[i]) - static_cast<int32_t>(palG[k]);
            const int32_t eb = static_cast<int32_t>(b[i]) - static_cast<int32_t>(palB[k]);
            totalErr += static_cast<uint32_t>(er * er + eg * eg + eb * eb);
        }
        if (!opaque) {
            const int32_t ea = static_cast<int32_t>(a[i]) - static_cast<int32_t>(palA[k]);
            totalErr += static_cast<uint32_t>(2 * ea * ea);
        }
    }
    return totalErr;
}

// Returns true when alpha == 0 texels carry spatially varying non-black RGB
// (e.g. material/specular/gloss masks stored in the alpha channel, or
// edge-bled transparency), as opposed to constant transparent cutout padding.
[[nodiscard]] inline bool HasTexturedZeroAlphaRgb(const uint8_t* rgba8, uint32_t width, uint32_t height) noexcept {
    if (rgba8 == nullptr || width == 0U || height == 0U) {
        return false;
    }
    const size_t pixelCount = static_cast<size_t>(width) * static_cast<size_t>(height);
    uint8_t minR = 255U, maxR = 0U;
    uint8_t minG = 255U, maxG = 0U;
    uint8_t minB = 255U, maxB = 0U;
    bool anyNonBlack = false;
    for (size_t i = 0U; i < pixelCount; ++i) {
        const uint8_t* p = rgba8 + i * 4U;
        if (p[3] != 0U) {
            continue;
        }
        const uint8_t r = p[0];
        const uint8_t g = p[1];
        const uint8_t b = p[2];
        if (r > 4U || g > 4U || b > 4U) {
            anyNonBlack = true;
        }
        if (r < minR) minR = r;
        if (r > maxR) maxR = r;
        if (g < minG) minG = g;
        if (g > maxG) maxG = g;
        if (b < minB) minB = b;
        if (b > maxB) maxB = b;
        if (anyNonBlack &&
            (static_cast<uint32_t>(maxR - minR) + static_cast<uint32_t>(maxG - minG) +
             static_cast<uint32_t>(maxB - minB)) >= 16U) {
            return true;
        }
    }
    return false;
}

inline bool RefineBc7EndpointsLeastSquares(const uint8_t r[16], const uint8_t g[16], const uint8_t b[16],
                                           const uint8_t a[16], const uint8_t active[16], bool alphaFixed,
                                           uint8_t fixedAlphaValue, const uint8_t idx[16],
                                           uint8_t& ioE0r, uint8_t& ioE0g, uint8_t& ioE0b, uint8_t& ioE0a,
                                           uint8_t& ioE1r, uint8_t& ioE1g, uint8_t& ioE1b,
                                           uint8_t& ioE1a) noexcept {
    int64_t aaRgb = 0, bbRgb = 0, abRgb = 0;
    int64_t xr = 0, xg = 0, xb = 0;
    int64_t yr = 0, yg = 0, yb = 0;
    int64_t aaA = 0, bbA = 0, abA = 0;
    int64_t xa = 0, ya = 0;

    for (uint32_t i = 0U; i < 16U; ++i) {
        const int64_t wb = static_cast<int64_t>(kBc7Weights4[idx[i]]);
        const int64_t wa = 64 - wb;
        const int64_t w2a = wa * wa;
        const int64_t w2b = wb * wb;
        const int64_t wab = wa * wb;
        if (active[i] != 0U) {
            aaRgb += w2a;
            bbRgb += w2b;
            abRgb += wab;
            const int64_t ri = static_cast<int64_t>(r[i]);
            const int64_t gi = static_cast<int64_t>(g[i]);
            const int64_t bi = static_cast<int64_t>(b[i]);
            xr += wa * ri;
            xg += wa * gi;
            xb += wa * bi;
            yr += wb * ri;
            yg += wb * gi;
            yb += wb * bi;
        }
        if (!alphaFixed) {
            aaA += w2a;
            bbA += w2b;
            abA += wab;
            const int64_t ai = static_cast<int64_t>(a[i]);
            xa += wa * ai;
            ya += wb * ai;
        }
    }

    const int64_t detRgb = aaRgb * bbRgb - abRgb * abRgb;
    const int64_t detA = alphaFixed ? 0 : (aaA * bbA - abA * abA);
    if (detRgb <= 0 && detA <= 0) {
        return false;
    }

    uint8_t ne0r = ioE0r, ne0g = ioE0g, ne0b = ioE0b, ne0a = ioE0a;
    uint8_t ne1r = ioE1r, ne1g = ioE1g, ne1b = ioE1b, ne1a = ioE1a;
    if (detRgb > 0) {
        ne0r = SolveBc7LeastSquaresChannel(bbRgb * xr - abRgb * yr, detRgb);
        ne0g = SolveBc7LeastSquaresChannel(bbRgb * xg - abRgb * yg, detRgb);
        ne0b = SolveBc7LeastSquaresChannel(bbRgb * xb - abRgb * yb, detRgb);
        ne1r = SolveBc7LeastSquaresChannel(aaRgb * yr - abRgb * xr, detRgb);
        ne1g = SolveBc7LeastSquaresChannel(aaRgb * yg - abRgb * xg, detRgb);
        ne1b = SolveBc7LeastSquaresChannel(aaRgb * yb - abRgb * xb, detRgb);
    }
    if (alphaFixed) {
        ne0a = fixedAlphaValue;
        ne1a = fixedAlphaValue;
    } else if (detA > 0) {
        ne0a = SolveBc7LeastSquaresChannel(bbA * xa - abA * ya, detA);
        ne1a = SolveBc7LeastSquaresChannel(aaA * ya - abA * xa, detA);
    }

    const bool opaque = alphaFixed && fixedAlphaValue == 255U;
    const uint8_t p0 = ChooseBc7EndpointPBit(ne0r, ne0g, ne0b, ne0a, opaque);
    const uint8_t p1 = ChooseBc7EndpointPBit(ne1r, ne1g, ne1b, ne1a, opaque);
    QuantizeBc7Endpoint(ne0r, ne0g, ne0b, ne0a, p0);
    QuantizeBc7Endpoint(ne1r, ne1g, ne1b, ne1a, p1);

    if (ne0r == ioE0r && ne0g == ioE0g && ne0b == ioE0b && ne0a == ioE0a &&
        ne1r == ioE1r && ne1g == ioE1g && ne1b == ioE1b && ne1a == ioE1a) {
        return false;
    }
    ioE0r = ne0r;
    ioE0g = ne0g;
    ioE0b = ne0b;
    ioE0a = ne0a;
    ioE1r = ne1r;
    ioE1g = ne1g;
    ioE1b = ne1b;
    ioE1a = ne1a;
    return true;
}

#if defined(__aarch64__) && defined(__ARM_NEON)

[[nodiscard]] inline uint32_t NeonDotU8(uint8x16_t a, uint8x16_t b) noexcept {
    const uint16x8_t lo = vmull_u8(vget_low_u8(a), vget_low_u8(b));
    const uint16x8_t hi = vmull_u8(vget_high_u8(a), vget_high_u8(b));
    return vaddlvq_u16(lo) + vaddlvq_u16(hi);
}

[[nodiscard]] inline uint32_t ScoreBc1PaletteNeon(uint8x16_t vr, uint8x16_t vg, uint8x16_t vb, uint8x16_t vmask,
                                                  uint16_t c0, uint16_t c1, uint8_t outIdx[16],
                                                  uint32_t& outPacked) noexcept {
    const uint32x4_t m0 = vmovl_u16(vget_low_u16(vmovl_u8(vget_low_u8(vmask))));
    const uint32x4_t m1 = vmovl_u16(vget_high_u16(vmovl_u8(vget_low_u8(vmask))));
    const uint32x4_t m2 = vmovl_u16(vget_low_u16(vmovl_u8(vget_high_u8(vmask))));
    const uint32x4_t m3 = vmovl_u16(vget_high_u16(vmovl_u8(vget_high_u8(vmask))));
    const uint32x4_t zero32 = vdupq_n_u32(0U);
    const uint32x4_t am0 = vtstq_u32(m0, m0);
    const uint32x4_t am1 = vtstq_u32(m1, m1);
    const uint32x4_t am2 = vtstq_u32(m2, m2);
    const uint32x4_t am3 = vtstq_u32(m3, m3);

    auto evalEntryErr = [&](uint8_t pr, uint8_t pg, uint8_t pb, uint32x4_t& e0, uint32x4_t& e1, uint32x4_t& e2,
                            uint32x4_t& e3) noexcept {
        const uint8x16_t dr = vabdq_u8(vr, vdupq_n_u8(pr));
        const uint8x16_t dg = vabdq_u8(vg, vdupq_n_u8(pg));
        const uint8x16_t db = vabdq_u8(vb, vdupq_n_u8(pb));
        const uint16x8_t dr2Lo = vmull_u8(vget_low_u8(dr), vget_low_u8(dr));
        const uint16x8_t dr2Hi = vmull_u8(vget_high_u8(dr), vget_high_u8(dr));
        const uint16x8_t dg2Lo = vmull_u8(vget_low_u8(dg), vget_low_u8(dg));
        const uint16x8_t dg2Hi = vmull_u8(vget_high_u8(dg), vget_high_u8(dg));
        const uint16x8_t db2Lo = vmull_u8(vget_low_u8(db), vget_low_u8(db));
        const uint16x8_t db2Hi = vmull_u8(vget_high_u8(db), vget_high_u8(db));

        e0 = vaddq_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(dr2Lo)), 1),
                       vaddq_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(dg2Lo)), 2), vmovl_u16(vget_low_u16(db2Lo))));
        e1 = vaddq_u32(vshlq_n_u32(vmovl_u16(vget_high_u16(dr2Lo)), 1),
                       vaddq_u32(vshlq_n_u32(vmovl_u16(vget_high_u16(dg2Lo)), 2), vmovl_u16(vget_high_u16(db2Lo))));
        e2 = vaddq_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(dr2Hi)), 1),
                       vaddq_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(dg2Hi)), 2), vmovl_u16(vget_low_u16(db2Hi))));
        e3 = vaddq_u32(vshlq_n_u32(vmovl_u16(vget_high_u16(dr2Hi)), 1),
                       vaddq_u32(vshlq_n_u32(vmovl_u16(vget_high_u16(dg2Hi)), 2), vmovl_u16(vget_high_u16(db2Hi))));
    };

    if (c0 == c1) {
        uint8_t pr = 0U, pg = 0U, pb = 0U;
        ExpandRgb565(c0, pr, pg, pb);
        uint32x4_t e0, e1, e2, e3;
        evalEntryErr(pr, pg, pb, e0, e1, e2, e3);
        std::memset(outIdx, 0, 16U);
        outPacked = 0U;
        const uint32x4_t sum = vaddq_u32(vaddq_u32(vbslq_u32(am0, e0, zero32), vbslq_u32(am1, e1, zero32)),
                                         vaddq_u32(vbslq_u32(am2, e2, zero32), vbslq_u32(am3, e3, zero32)));
        return vaddvq_u32(sum);
    }

    uint8_t palR[4], palG[4], palB[4];
    BuildBc1Palette4(c0, c1, palR, palG, palB);

    uint32x4_t bErr0, bErr1, bErr2, bErr3;
    evalEntryErr(palR[0], palG[0], palB[0], bErr0, bErr1, bErr2, bErr3);
    uint32x4_t bIdx0 = zero32, bIdx1 = zero32, bIdx2 = zero32, bIdx3 = zero32;

    for (uint32_t k = 1U; k < 4U; ++k) {
        uint32x4_t e0, e1, e2, e3;
        evalEntryErr(palR[k], palG[k], palB[k], e0, e1, e2, e3);
        const uint32x4_t vk = vdupq_n_u32(k);
        const uint32x4_t c0m = vcltq_u32(e0, bErr0);
        const uint32x4_t c1m = vcltq_u32(e1, bErr1);
        const uint32x4_t c2m = vcltq_u32(e2, bErr2);
        const uint32x4_t c3m = vcltq_u32(e3, bErr3);
        bErr0 = vbslq_u32(c0m, e0, bErr0);
        bErr1 = vbslq_u32(c1m, e1, bErr1);
        bErr2 = vbslq_u32(c2m, e2, bErr2);
        bErr3 = vbslq_u32(c3m, e3, bErr3);
        bIdx0 = vbslq_u32(c0m, vk, bIdx0);
        bIdx1 = vbslq_u32(c1m, vk, bIdx1);
        bIdx2 = vbslq_u32(c2m, vk, bIdx2);
        bIdx3 = vbslq_u32(c3m, vk, bIdx3);
    }

    const uint16x8_t iLo = vcombine_u16(vmovn_u32(bIdx0), vmovn_u32(bIdx1));
    const uint16x8_t iHi = vcombine_u16(vmovn_u32(bIdx2), vmovn_u32(bIdx3));
    const uint8x16_t idxVec = vcombine_u8(vmovn_u16(iLo), vmovn_u16(iHi));
    vst1q_u8(outIdx, idxVec);

    uint32_t packed = 0U;
    for (uint32_t i = 0U; i < 16U; ++i) {
        packed |= static_cast<uint32_t>(outIdx[i]) << (i * 2U);
    }
    outPacked = packed;

    const uint32x4_t sum = vaddq_u32(vaddq_u32(vbslq_u32(am0, bErr0, zero32), vbslq_u32(am1, bErr1, zero32)),
                                     vaddq_u32(vbslq_u32(am2, bErr2, zero32), vbslq_u32(am3, bErr3, zero32)));
    return vaddvq_u32(sum);
}

inline void EncodeBc3AlphaBlockNeon(uint8x16_t va, uint8_t out8[8]) noexcept {
    const uint8_t minA = vminvq_u8(va);
    const uint8_t maxA = vmaxvq_u8(va);
    if (minA == maxA) {
        out8[0] = minA;
        out8[1] = minA;
        std::memset(out8 + 2U, 0, 6U);
        return;
    }

    auto scoreAlphaNeon = [&](const uint8_t pal[8], uint64_t& outBits) noexcept -> uint32_t {
        const uint8x16_t d0 = vabdq_u8(va, vdupq_n_u8(pal[0]));
        uint16x8_t bErrLo = vmull_u8(vget_low_u8(d0), vget_low_u8(d0));
        uint16x8_t bErrHi = vmull_u8(vget_high_u8(d0), vget_high_u8(d0));
        uint16x8_t bIdxLo = vdupq_n_u16(0U);
        uint16x8_t bIdxHi = vdupq_n_u16(0U);
        for (uint16_t k = 1U; k < 8U; ++k) {
            const uint8x16_t dk = vabdq_u8(va, vdupq_n_u8(pal[k]));
            const uint16x8_t eLo = vmull_u8(vget_low_u8(dk), vget_low_u8(dk));
            const uint16x8_t eHi = vmull_u8(vget_high_u8(dk), vget_high_u8(dk));
            const uint16x8_t cLo = vcltq_u16(eLo, bErrLo);
            const uint16x8_t cHi = vcltq_u16(eHi, bErrHi);
            const uint16x8_t vk = vdupq_n_u16(k);
            bErrLo = vbslq_u16(cLo, eLo, bErrLo);
            bErrHi = vbslq_u16(cHi, eHi, bErrHi);
            bIdxLo = vbslq_u16(cLo, vk, bIdxLo);
            bIdxHi = vbslq_u16(cHi, vk, bIdxHi);
        }
        alignas(16) uint8_t idx[16];
        vst1q_u8(idx, vcombine_u8(vmovn_u16(bIdxLo), vmovn_u16(bIdxHi)));
        uint64_t bits = 0U;
        for (uint32_t i = 0U; i < 16U; ++i) {
            bits |= static_cast<uint64_t>(idx[i]) << (i * 3U);
        }
        outBits = bits;
        return vaddlvq_u16(bErrLo) + vaddlvq_u16(bErrHi);
    };

    uint8_t pal8[8];
    pal8[0] = maxA;
    pal8[1] = minA;
    pal8[2] = static_cast<uint8_t>((static_cast<uint32_t>(maxA) * 6U + minA) / 7U);
    pal8[3] = static_cast<uint8_t>((static_cast<uint32_t>(maxA) * 5U + static_cast<uint32_t>(minA) * 2U) / 7U);
    pal8[4] = static_cast<uint8_t>((static_cast<uint32_t>(maxA) * 4U + static_cast<uint32_t>(minA) * 3U) / 7U);
    pal8[5] = static_cast<uint8_t>((static_cast<uint32_t>(maxA) * 3U + static_cast<uint32_t>(minA) * 4U) / 7U);
    pal8[6] = static_cast<uint8_t>((static_cast<uint32_t>(maxA) * 2U + static_cast<uint32_t>(minA) * 5U) / 7U);
    pal8[7] = static_cast<uint8_t>((static_cast<uint32_t>(maxA) + static_cast<uint32_t>(minA) * 6U) / 7U);
    uint64_t bestBits = 0U;
    uint32_t bestErr = scoreAlphaNeon(pal8, bestBits);
    uint8_t bestA0 = maxA;
    uint8_t bestA1 = minA;

    const bool hasExtreme = (minA == 0U) || (maxA == 255U);
    if (hasExtreme) {
        const uint8x16_t isInt = vandq_u8(vcgtq_u8(va, vdupq_n_u8(0U)), vcltq_u8(va, vdupq_n_u8(255U)));
        if (vmaxvq_u8(isInt) != 0U) {
            const uint8_t minInt = vminvq_u8(vbslq_u8(isInt, va, vdupq_n_u8(255U)));
            const uint8_t maxInt = vmaxvq_u8(vbslq_u8(isInt, va, vdupq_n_u8(0U)));
            uint8_t pal6[8];
            pal6[0] = minInt;
            pal6[1] = maxInt;
            pal6[2] = static_cast<uint8_t>((static_cast<uint32_t>(minInt) * 4U + maxInt) / 5U);
            pal6[3] = static_cast<uint8_t>((static_cast<uint32_t>(minInt) * 3U + static_cast<uint32_t>(maxInt) * 2U) / 5U);
            pal6[4] = static_cast<uint8_t>((static_cast<uint32_t>(minInt) * 2U + static_cast<uint32_t>(maxInt) * 3U) / 5U);
            pal6[5] = static_cast<uint8_t>((static_cast<uint32_t>(minInt) + static_cast<uint32_t>(maxInt) * 4U) / 5U);
            pal6[6] = 0U;
            pal6[7] = 255U;
            uint64_t bits6 = 0U;
            const uint32_t err6 = scoreAlphaNeon(pal6, bits6);
            if (err6 < bestErr) {
                bestA0 = minInt;
                bestA1 = maxInt;
                bestBits = bits6;
            }
        }
    }

    out8[0] = bestA0;
    out8[1] = bestA1;
    for (uint32_t b = 0U; b < 6U; ++b) {
        out8[2U + b] = static_cast<uint8_t>((bestBits >> (b * 8U)) & 0xFFU);
    }
}

[[nodiscard]] inline uint32_t ScoreBc7Mode6Neon(uint8x16_t vr, uint8x16_t vg, uint8x16_t vb, uint8x16_t va,
                                                uint8x16_t vmask, bool opaque, bool hasZeroAlpha,
                                                uint8_t e0r, uint8_t e0g, uint8_t e0b, uint8_t e0a,
                                                uint8_t e1r, uint8_t e1g, uint8_t e1b, uint8_t e1a,
                                                uint8_t outIdx[16]) noexcept {
    const int32_t dR = static_cast<int32_t>(e1r) - static_cast<int32_t>(e0r);
    const int32_t dG = static_cast<int32_t>(e1g) - static_cast<int32_t>(e0g);
    const int32_t dB = static_cast<int32_t>(e1b) - static_cast<int32_t>(e0b);
    const int32_t dA = static_cast<int32_t>(e1a) - static_cast<int32_t>(e0a);
    const int32_t len2 = dR * dR + dG * dG + dB * dB + (opaque ? 0 : (2 * dA * dA));

    if (len2 == 0) {
        std::memset(outIdx, 0, 16U);
        const uint8x16_t er = vandq_u8(vabdq_u8(vr, vdupq_n_u8(e0r)), vmask);
        const uint8x16_t eg = vandq_u8(vabdq_u8(vg, vdupq_n_u8(e0g)), vmask);
        const uint8x16_t eb = vandq_u8(vabdq_u8(vb, vdupq_n_u8(e0b)), vmask);
        uint32_t totalErr = NeonDotU8(er, er) + NeonDotU8(eg, eg) + NeonDotU8(eb, eb);
        if (!opaque) {
            const uint8x16_t ea = vabdq_u8(va, vdupq_n_u8(e0a));
            totalErr += NeonDotU8(ea, ea) * 2U;
        }
        return totalErr;
    }

    alignas(16) uint8_t palR[16], palG[16], palB[16], palA[16];
    BuildBc7Palette16(e0r, e0g, e0b, e0a, e1r, e1g, e1b, e1a, palR, palG, palB, palA);

    const int16x8_t ve0r = vdupq_n_s16(static_cast<int16_t>(e0r));
    const int16x8_t ve0g = vdupq_n_s16(static_cast<int16_t>(e0g));
    const int16x8_t ve0b = vdupq_n_s16(static_cast<int16_t>(e0b));
    const int16x8_t drLo = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(vr))), ve0r);
    const int16x8_t drHi = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(vr))), ve0r);
    const int16x8_t dgLo = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(vg))), ve0g);
    const int16x8_t dgHi = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(vg))), ve0g);
    const int16x8_t dbLo = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(vb))), ve0b);
    const int16x8_t dbHi = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(vb))), ve0b);

    const int16x4_t vdR = vdup_n_s16(static_cast<int16_t>(dR));
    const int16x4_t vdG = vdup_n_s16(static_cast<int16_t>(dG));
    const int16x4_t vdB = vdup_n_s16(static_cast<int16_t>(dB));

    int32x4_t dot0 = vmlal_s16(vmlal_s16(vmull_s16(vget_low_s16(drLo), vdR), vget_low_s16(dgLo), vdG),
                               vget_low_s16(dbLo), vdB);
    int32x4_t dot1 = vmlal_s16(vmlal_s16(vmull_s16(vget_high_s16(drLo), vdR), vget_high_s16(dgLo), vdG),
                               vget_high_s16(dbLo), vdB);
    int32x4_t dot2 = vmlal_s16(vmlal_s16(vmull_s16(vget_low_s16(drHi), vdR), vget_low_s16(dgHi), vdG),
                               vget_low_s16(dbHi), vdB);
    int32x4_t dot3 = vmlal_s16(vmlal_s16(vmull_s16(vget_high_s16(drHi), vdR), vget_high_s16(dgHi), vdG),
                               vget_high_s16(dbHi), vdB);

    if (!opaque) {
        const int16x8_t ve0a = vdupq_n_s16(static_cast<int16_t>(e0a));
        const int16x8_t daLo = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(va))), ve0a);
        const int16x8_t daHi = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(va))), ve0a);
        const int16x4_t vdA2 = vdup_n_s16(static_cast<int16_t>(dA * 2));
        dot0 = vmlal_s16(dot0, vget_low_s16(daLo), vdA2);
        dot1 = vmlal_s16(dot1, vget_high_s16(daLo), vdA2);
        dot2 = vmlal_s16(dot2, vget_low_s16(daHi), vdA2);
        dot3 = vmlal_s16(dot3, vget_high_s16(daHi), vdA2);
    }

    dot0 = vshlq_n_s32(dot0, 7);
    dot1 = vshlq_n_s32(dot1, 7);
    dot2 = vshlq_n_s32(dot2, 7);
    dot3 = vshlq_n_s32(dot3, 7);

    uint32x4_t idx0 = vdupq_n_u32(0U);
    uint32x4_t idx1 = vdupq_n_u32(0U);
    uint32x4_t idx2 = vdupq_n_u32(0U);
    uint32x4_t idx3 = vdupq_n_u32(0U);
    for (uint32_t m = 0U; m < 15U; ++m) {
        const int32x4_t vt = vdupq_n_s32(kBc7MidSum4[m] * len2);
        idx0 = vsubq_u32(idx0, vcgtq_s32(dot0, vt));
        idx1 = vsubq_u32(idx1, vcgtq_s32(dot1, vt));
        idx2 = vsubq_u32(idx2, vcgtq_s32(dot2, vt));
        idx3 = vsubq_u32(idx3, vcgtq_s32(dot3, vt));
    }

    const uint16x8_t iLo = vcombine_u16(vmovn_u32(idx0), vmovn_u32(idx1));
    const uint16x8_t iHi = vcombine_u16(vmovn_u32(idx2), vmovn_u32(idx3));
    uint8x16_t idxVec = vcombine_u8(vmovn_u16(iLo), vmovn_u16(iHi));
    if (hasZeroAlpha) {
        const uint8x16_t zeroIdx = vdupq_n_u8(e0a <= e1a ? 0U : 15U);
        idxVec = vbslq_u8(vmask, idxVec, zeroIdx);
    }
    vst1q_u8(outIdx, idxVec);

    const uint8x16_t pR = vqtbl1q_u8(vld1q_u8(palR), idxVec);
    const uint8x16_t pG = vqtbl1q_u8(vld1q_u8(palG), idxVec);
    const uint8x16_t pB = vqtbl1q_u8(vld1q_u8(palB), idxVec);
    const uint8x16_t er = vandq_u8(vabdq_u8(vr, pR), vmask);
    const uint8x16_t eg = vandq_u8(vabdq_u8(vg, pG), vmask);
    const uint8x16_t eb = vandq_u8(vabdq_u8(vb, pB), vmask);
    uint32_t totalErr = NeonDotU8(er, er) + NeonDotU8(eg, eg) + NeonDotU8(eb, eb);
    if (!opaque) {
        const uint8x16_t pA = vqtbl1q_u8(vld1q_u8(palA), idxVec);
        const uint8x16_t ea = vabdq_u8(va, pA);
        totalErr += NeonDotU8(ea, ea) * 2U;
    }
    return totalErr;
}

#endif // __aarch64__ && __ARM_NEON

} // namespace

uint64_t SbtFnv1a64(std::span<const uint8_t> data, uint64_t seed) noexcept {
    uint64_t h = seed;
    for (const uint8_t byte : data) {
        h ^= static_cast<uint64_t>(byte);
        h *= kFnvPrime;
    }
    return h;
}

uint64_t SbtCanonicalPathHash(std::string_view relativePath) noexcept {
    while (!relativePath.empty() &&
           (relativePath.front() == '/' || relativePath.front() == '\\' ||
            (relativePath.size() >= 2U && relativePath[0] == '.' &&
             (relativePath[1] == '/' || relativePath[1] == '\\')))) {
        if (relativePath[0] == '.') {
            relativePath.remove_prefix(2U);
        } else {
            relativePath.remove_prefix(1U);
        }
    }
    uint64_t h = kFnvOffsetBasis;
    for (char ch : relativePath) {
        if (ch == '\\') {
            ch = '/';
        } else if (ch >= 'A' && ch <= 'Z') {
            ch = static_cast<char>(ch - 'A' + 'a');
        }
        h ^= static_cast<uint8_t>(ch);
        h *= kFnvPrime;
    }
    return h;
}

uint64_t SbtUiCachePathHash(uint64_t basePathHash, uint16_t nativeWidth, uint16_t nativeHeight,
                            uint8_t nativeFormat, uint32_t maxUiDim, bool enforceSwitchLimits,
                            bool constrainedApplet) noexcept {
    std::array<uint8_t, 29> key{};
    static constexpr char kTag[11] = {'U', 'I', '-', 'R', 'G', 'B', 'A', '8', '-', 'v', '1'};
    std::memcpy(key.data(), kTag, sizeof(kTag));
    StoreLe64(key.data() + 11U, basePathHash);
    StoreLe16(key.data() + 19U, nativeWidth);
    StoreLe16(key.data() + 21U, nativeHeight);
    key[23U] = nativeFormat;
    StoreLe32(key.data() + 24U, maxUiDim);
    key[28U] = static_cast<uint8_t>((enforceSwitchLimits ? 1U : 0U) | (constrainedApplet ? 2U : 0U));
    return SbtFnv1a64(key);
}

std::string SbtCacheFilename(uint64_t srcPathHash) {
    char buf[24];
    std::snprintf(buf, sizeof(buf), "%016llx.sbt", static_cast<unsigned long long>(srcPathHash));
    return std::string(buf);
}

std::array<uint8_t, 64> SerializeSbtHeader(const SbtFileHeader& header) noexcept {
    std::array<uint8_t, 64> out{};
    StoreLe32(out.data() + 0U, header.Magic);
    StoreLe16(out.data() + 4U, header.Version);
    out[6U] = header.Format;
    out[7U] = header.MipCount;
    StoreLe32(out.data() + 8U, header.Width);
    StoreLe32(out.data() + 12U, header.Height);
    StoreLe64(out.data() + 16U, header.SrcFileSize);
    StoreLe64(out.data() + 24U, static_cast<uint64_t>(header.SrcMtimeSec));
    StoreLe64(out.data() + 32U, header.SrcPathHash);
    StoreLe32(out.data() + 40U, header.EncodeFlags);
    StoreLe32(out.data() + 44U, header.Reserved);
    StoreLe64(out.data() + 48U, header.PayloadBytes);
    StoreLe64(out.data() + 56U, header.Checksum);
    return out;
}

SbtFileHeader DeserializeSbtHeader(std::span<const uint8_t> bytes) noexcept {
    SbtFileHeader h{};
    if (bytes.size() < 64U) {
        h.Magic = 0U;
        return h;
    }
    const uint8_t* src = bytes.data();
    h.Magic = LoadLe32(src + 0U);
    h.Version = LoadLe16(src + 4U);
    h.Format = src[6U];
    h.MipCount = src[7U];
    h.Width = LoadLe32(src + 8U);
    h.Height = LoadLe32(src + 12U);
    h.SrcFileSize = LoadLe64(src + 16U);
    h.SrcMtimeSec = static_cast<int64_t>(LoadLe64(src + 24U));
    h.SrcPathHash = LoadLe64(src + 32U);
    h.EncodeFlags = LoadLe32(src + 40U);
    h.Reserved = LoadLe32(src + 44U);
    h.PayloadBytes = LoadLe64(src + 48U);
    h.Checksum = LoadLe64(src + 56U);
    return h;
}

uint64_t ComputeSbtChecksum(const SbtFileHeader& header, std::span<const uint8_t> payload) noexcept {
    const auto headerBytes = SerializeSbtHeader(header);
    const uint64_t h = SbtFnv1a64(std::span<const uint8_t>(headerBytes.data(), 56U));
    return SbtFnv1a64(payload, h);
}

bool QueryFileSizeAndMtime(const std::filesystem::path& path, uint64_t& outSize,
                           int64_t& outMtimeSec) noexcept {
    outSize = 0U;
    outMtimeSec = 0;
#if !defined(_WIN32)
    struct stat st{};
    if (::stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) {
        return false;
    }
    outSize = static_cast<uint64_t>(st.st_size);
    outMtimeSec = static_cast<int64_t>(st.st_mtime);
    return true;
#else
    std::error_code ec;
    const auto sz = std::filesystem::file_size(path, ec);
    if (ec || sz == 0U) {
        return false;
    }
    const auto wt = std::filesystem::last_write_time(path, ec);
    if (ec) {
        return false;
    }
    outSize = static_cast<uint64_t>(sz);
    outMtimeSec = static_cast<int64_t>(
        std::chrono::duration_cast<std::chrono::seconds>(wt.time_since_epoch()).count());
    return true;
#endif
}

bool Rgba8HasNonOpaqueAlphaScalar(const uint8_t* rgba8, uint32_t width, uint32_t height) noexcept {
    if (rgba8 == nullptr || width == 0U || height == 0U) {
        return false;
    }
    const size_t pixels = static_cast<size_t>(width) * static_cast<size_t>(height);
    for (size_t i = 0U; i < pixels; ++i) {
        if (rgba8[i * 4U + 3U] < 255U) {
            return true;
        }
    }
    return false;
}

bool Rgba8HasNonOpaqueAlphaNeon(const uint8_t* rgba8, uint32_t width, uint32_t height) noexcept {
#if defined(__aarch64__) && defined(__ARM_NEON)
    if (rgba8 == nullptr || width == 0U || height == 0U) {
        return false;
    }
    const size_t pixels = static_cast<size_t>(width) * static_cast<size_t>(height);
    size_t i = 0U;
    for (; i + 16U <= pixels; i += 16U) {
        const uint8x16x4_t px = vld4q_u8(rgba8 + i * 4U);
        if (vminvq_u8(px.val[3]) < 255U) {
            return true;
        }
    }
    for (; i < pixels; ++i) {
        if (rgba8[i * 4U + 3U] < 255U) {
            return true;
        }
    }
    return false;
#else
    return Rgba8HasNonOpaqueAlphaScalar(rgba8, width, height);
#endif
}

bool Rgba8HasNonOpaqueAlpha(const uint8_t* rgba8, uint32_t width, uint32_t height) noexcept {
#if defined(__aarch64__) && defined(__ARM_NEON)
    return Rgba8HasNonOpaqueAlphaNeon(rgba8, width, height);
#else
    return Rgba8HasNonOpaqueAlphaScalar(rgba8, width, height);
#endif
}

bool Bc7BlockAlphaOpaque(const uint8_t block[16]) noexcept {
    if (block == nullptr) {
        return false;
    }
    const uint8_t mode = block[0];
    if ((mode & 0x0FU) != 0U) {
        // Modes 0-3 have no alpha channel (decoder supplies exact 255).
        return true;
    }
    if (mode == 0U) {
        // Reserved mode 8 decodes to (0, 0, 0, 0).
        return false;
    }
    const uint64_t lo = LoadLe64(block);
    const uint64_t hi = LoadLe64(block + 8U);
    if ((mode & 0x7FU) == 0x40U) {
        // Mode 6: 1 subset, 7-bit RGBA + per-endpoint P-bit (8 bits), 4-bit indices.
        const uint32_t a0 =
            (static_cast<uint32_t>((lo >> 49U) & 0x7FU) << 1U) | static_cast<uint32_t>(lo >> 63U);
        const uint32_t a1 =
            (static_cast<uint32_t>((lo >> 56U) & 0x7FU) << 1U) | static_cast<uint32_t>(hi & 1U);
        if (a0 == 255U && a1 == 255U) {
            return true;
        }
        if (a0 != 255U && a1 != 255U) {
            return false; // Interpolation never exceeds max(a0, a1).
        }
        const uint32_t opaqueIdx = BuildBc7OpaqueIndexMask(a0, a1, kBc7Weights4, 16U);
        if (((opaqueIdx >> ((hi >> 1U) & 7U)) & 1U) == 0U) {
            return false; // Anchor texel (3-bit index).
        }
        for (uint32_t i = 1U; i < 16U; ++i) {
            if (((opaqueIdx >> ((hi >> (i * 4U)) & 15U)) & 1U) == 0U) {
                return false;
            }
        }
        return true;
    }
    if ((mode & 0x1FU) == 0x10U) {
        // Mode 4: 1 subset, 2-bit rotation (bits 5..6), 1-bit index selection (bit 7),
        // 5-bit RGB (bits 8..37), 6-bit A (bits 38..49),
        // index set 0 (2-bit, bits 50..80), index set 1 (3-bit, bits 81..127).
        const uint32_t rotation = ReadBc7Bits(lo, hi, 5U, 2U);
        const uint32_t idxSel = ReadBc7Bits(lo, hi, 7U, 1U);
        uint32_t e0 = 0U;
        uint32_t e1 = 0U;
        uint32_t useSet = 0U;
        if (rotation == 0U) {
            e0 = ExpandBc7Quantized(ReadBc7Bits(lo, hi, 38U, 6U), 6U);
            e1 = ExpandBc7Quantized(ReadBc7Bits(lo, hi, 44U, 6U), 6U);
            useSet = idxSel ^ 1U;
        } else {
            const uint32_t base = 8U + (rotation - 1U) * 10U;
            e0 = ExpandBc7Quantized(ReadBc7Bits(lo, hi, base, 5U), 5U);
            e1 = ExpandBc7Quantized(ReadBc7Bits(lo, hi, base + 5U, 5U), 5U);
            useSet = idxSel;
        }
        return CheckBc7SingleSubsetOpaqueIndices(lo, hi, e0, e1,
                                                 useSet == 0U ? 50U : 81U,
                                                 useSet == 0U ? 2U : 3U);
    }
    if ((mode & 0x3FU) == 0x20U) {
        // Mode 5: 1 subset, 2-bit rotation (bits 6..7), 7-bit RGB (bits 8..49),
        // 8-bit A (bits 50..65), index set 0 (2-bit, bits 66..96), index set 1 (2-bit, bits 97..127).
        const uint32_t rotation = ReadBc7Bits(lo, hi, 6U, 2U);
        uint32_t e0 = 0U;
        uint32_t e1 = 0U;
        uint32_t idxStart = 0U;
        if (rotation == 0U) {
            e0 = ReadBc7Bits(lo, hi, 50U, 8U);
            e1 = ReadBc7Bits(lo, hi, 58U, 8U);
            idxStart = 97U;
        } else {
            const uint32_t base = 8U + (rotation - 1U) * 14U;
            e0 = ExpandBc7Quantized(ReadBc7Bits(lo, hi, base, 7U), 7U);
            e1 = ExpandBc7Quantized(ReadBc7Bits(lo, hi, base + 7U, 7U), 7U);
            idxStart = 66U;
        }
        return CheckBc7SingleSubsetOpaqueIndices(lo, hi, e0, e1, idxStart, 2U);
    }
    // Mode 7 (mode == 0x80): 2 subsets, 6-bit partition (bits 8..13),
    // 5-bit RGB (bits 14..73), 5-bit A (bits 74..93), 4 endpoint P-bits (bits 94..97),
    // 2-bit indices with 2 anchors (bits 98..127).
    const uint32_t partition = ReadBc7Bits(lo, hi, 8U, 6U);
    const uint32_t a0 = ExpandBc7Quantized((ReadBc7Bits(lo, hi, 74U, 5U) << 1U) | ReadBc7Bits(lo, hi, 94U, 1U), 6U);
    const uint32_t a1 = ExpandBc7Quantized((ReadBc7Bits(lo, hi, 79U, 5U) << 1U) | ReadBc7Bits(lo, hi, 95U, 1U), 6U);
    const uint32_t a2 = ExpandBc7Quantized((ReadBc7Bits(lo, hi, 84U, 5U) << 1U) | ReadBc7Bits(lo, hi, 96U, 1U), 6U);
    const uint32_t a3 = ExpandBc7Quantized((ReadBc7Bits(lo, hi, 89U, 5U) << 1U) | ReadBc7Bits(lo, hi, 97U, 1U), 6U);
    if (a0 == 255U && a1 == 255U && a2 == 255U && a3 == 255U) {
        return true;
    }
    if ((a0 != 255U && a1 != 255U) || (a2 != 255U && a3 != 255U)) {
        return false; // Every 2-subset partition has at least one texel in each subset.
    }
    const uint32_t opaqueIdx[2] = {
        BuildBc7OpaqueIndexMask(a0, a1, kBc7Weights2, 4U),
        BuildBc7OpaqueIndexMask(a2, a3, kBc7Weights2, 4U),
    };
    const uint16_t partMask = kBc7Partition2[partition];
    const uint32_t anchor1 = kBc7Anchor2[partition];
    uint32_t bitPos = 98U;
    for (uint32_t i = 0U; i < 16U; ++i) {
        const uint32_t subset = (partMask >> i) & 1U;
        const uint32_t numBits = (i == 0U || i == anchor1) ? 1U : 2U;
        const uint32_t idx = ReadBc7Bits(lo, hi, bitPos, numBits);
        if (((opaqueIdx[subset] >> idx) & 1U) == 0U) {
            return false;
        }
        bitPos += numBits;
    }
    return true;
}

bool Bc7LevelsAlphaOpaque(std::span<const uint8_t> base,
                          const std::vector<std::vector<uint8_t>>* extraMips) noexcept {
    const auto levelOpaque = [](std::span<const uint8_t> level) noexcept {
        if (level.empty() || (level.size() % 16U) != 0U) {
            return false;
        }
        for (size_t off = 0U; off < level.size(); off += 16U) {
            if (!Bc7BlockAlphaOpaque(level.data() + off)) {
                return false;
            }
        }
        return true;
    };
    if (!levelOpaque(base)) {
        return false;
    }
    if (extraMips != nullptr) {
        for (const auto& mip : *extraMips) {
            if (!levelOpaque(mip)) {
                return false;
            }
        }
    }
    return true;
}

bool Bc3BlockAlphaOpaque(const uint8_t block[16]) noexcept {
    if (block == nullptr) {
        return false;
    }
    const uint32_t a0 = block[0];
    const uint32_t a1 = block[1];
    uint32_t pal[8];
    pal[0] = a0;
    pal[1] = a1;
    if (a0 > a1) {
        pal[2] = (a0 * 6U + a1 * 1U) / 7U;
        pal[3] = (a0 * 5U + a1 * 2U) / 7U;
        pal[4] = (a0 * 4U + a1 * 3U) / 7U;
        pal[5] = (a0 * 3U + a1 * 4U) / 7U;
        pal[6] = (a0 * 2U + a1 * 5U) / 7U;
        pal[7] = (a0 * 1U + a1 * 6U) / 7U;
    } else {
        pal[2] = (a0 * 4U + a1 * 1U) / 5U;
        pal[3] = (a0 * 3U + a1 * 2U) / 5U;
        pal[4] = (a0 * 2U + a1 * 3U) / 5U;
        pal[5] = (a0 * 1U + a1 * 4U) / 5U;
        pal[6] = 0U;
        pal[7] = 255U;
    }
    uint32_t opaqueMask = 0U;
    for (uint32_t k = 0U; k < 8U; ++k) {
        if (pal[k] == 255U) {
            opaqueMask |= 1U << k;
        }
    }
    if (opaqueMask == 0U) {
        return false;
    }
    uint64_t idxBits = LoadLe64(block) >> 16U;
    for (uint32_t i = 0U; i < 16U; ++i, idxBits >>= 3U) {
        if (((opaqueMask >> (idxBits & 7U)) & 1U) == 0U) {
            return false;
        }
    }
    return true;
}

bool Bc3LevelsAlphaOpaque(std::span<const uint8_t> base,
                          const std::vector<std::vector<uint8_t>>* extraMips) noexcept {
    const auto levelOpaque = [](std::span<const uint8_t> level) noexcept {
        if (level.empty() || (level.size() % 16U) != 0U) {
            return false;
        }
        for (size_t off = 0U; off < level.size(); off += 16U) {
            if (!Bc3BlockAlphaOpaque(level.data() + off)) {
                return false;
            }
        }
        return true;
    };
    if (!levelOpaque(base)) {
        return false;
    }
    if (extraMips != nullptr) {
        for (const auto& mip : *extraMips) {
            if (!levelOpaque(mip)) {
                return false;
            }
        }
    }
    return true;
}

void EncodeBc1BlockScalar(const uint8_t* rgba8, uint32_t width, uint32_t height, uint32_t x0, uint32_t y0,
                          uint8_t out8[8], bool weightByAlpha) noexcept {
    uint8_t block[64];
    FetchBlock4x4(rgba8, width, height, x0, y0, block);

    uint8_t r[16], g[16], b[16], active[16];
    uint32_t activeCount = 0U;
    for (uint32_t i = 0U; i < 16U; ++i) {
        r[i] = block[i * 4U + 0U];
        g[i] = block[i * 4U + 1U];
        b[i] = block[i * 4U + 2U];
        const uint8_t w = (!weightByAlpha || block[i * 4U + 3U] > 0U) ? 1U : 0U;
        active[i] = w;
        activeCount += w;
    }
    if (activeCount == 0U) {
        for (uint32_t i = 0U; i < 16U; ++i) {
            active[i] = 1U;
        }
        activeCount = 16U;
    }

    uint8_t minR = 255U, maxR = 0U;
    uint8_t minG = 255U, maxG = 0U;
    uint8_t minB = 255U, maxB = 0U;
    int32_t sumR = 0, sumG = 0, sumB = 0;
    int32_t sumRG = 0, sumRB = 0, sumGB = 0;
    for (uint32_t i = 0U; i < 16U; ++i) {
        if (active[i] == 0U) {
            continue;
        }
        const uint8_t ri = r[i];
        const uint8_t gi = g[i];
        const uint8_t bi = b[i];
        if (ri < minR) minR = ri;
        if (ri > maxR) maxR = ri;
        if (gi < minG) minG = gi;
        if (gi > maxG) maxG = gi;
        if (bi < minB) minB = bi;
        if (bi > maxB) maxB = bi;
        sumR += ri;
        sumG += gi;
        sumB += bi;
        sumRG += static_cast<int32_t>(ri) * static_cast<int32_t>(gi);
        sumRB += static_cast<int32_t>(ri) * static_cast<int32_t>(bi);
        sumGB += static_cast<int32_t>(gi) * static_cast<int32_t>(bi);
    }

    if (minR == maxR && minG == maxG && minB == maxB) {
        const uint16_t c = PackRgb565(minR, minG, minB);
        StoreLe16(out8 + 0U, c);
        StoreLe16(out8 + 2U, c);
        StoreLe32(out8 + 4U, 0U);
        return;
    }

    const uint8_t insetR = static_cast<uint8_t>((maxR - minR) >> 4U);
    const uint8_t insetG = static_cast<uint8_t>((maxG - minG) >> 4U);
    const uint8_t insetB = static_cast<uint8_t>((maxB - minB) >> 4U);
    uint8_t e0r = static_cast<uint8_t>(maxR - insetR);
    uint8_t e1r = static_cast<uint8_t>(minR + insetR);
    uint8_t e0g = static_cast<uint8_t>(maxG - insetG);
    uint8_t e1g = static_cast<uint8_t>(minG + insetG);
    uint8_t e0b = static_cast<uint8_t>(maxB - insetB);
    uint8_t e1b = static_cast<uint8_t>(minB + insetB);

    const int32_t n = static_cast<int32_t>(activeCount);
    const int32_t covRG = n * sumRG - sumR * sumG;
    const int32_t covRB = n * sumRB - sumR * sumB;
    const int32_t covGB = n * sumGB - sumG * sumB;
    if (maxG != minG) {
        if (covRG < 0) std::swap(e0r, e1r);
        if (covGB < 0) std::swap(e0b, e1b);
    } else {
        if (covRB < 0) std::swap(e0b, e1b);
    }

    uint16_t c0 = PackRgb565(e0r, e0g, e0b);
    uint16_t c1 = PackRgb565(e1r, e1g, e1b);
    if (c0 < c1) {
        std::swap(c0, c1);
    }
    if (c0 == c1) {
        StoreLe16(out8 + 0U, c0);
        StoreLe16(out8 + 2U, c1);
        StoreLe32(out8 + 4U, 0U);
        return;
    }

    uint8_t idx[16];
    uint32_t packed = 0U;
    uint32_t bestErr = ScoreBc1PaletteScalar(r, g, b, active, c0, c1, idx, packed);

    uint16_t nc0 = 0U;
    uint16_t nc1 = 0U;
    if (RefineBc1EndpointsLeastSquares(r, g, b, active, idx, nc0, nc1) && (nc0 != c0 || nc1 != c1)) {
        uint8_t refIdx[16];
        uint32_t refPacked = 0U;
        const uint32_t refErr = ScoreBc1PaletteScalar(r, g, b, active, nc0, nc1, refIdx, refPacked);
        if (refErr < bestErr) {
            c0 = nc0;
            c1 = nc1;
            packed = refPacked;
        }
    }

    StoreLe16(out8 + 0U, c0);
    StoreLe16(out8 + 2U, c1);
    StoreLe32(out8 + 4U, packed);
}

void EncodeBc1BlockNeon(const uint8_t* rgba8, uint32_t width, uint32_t height, uint32_t x0, uint32_t y0,
                        uint8_t out8[8], bool weightByAlpha) noexcept {
#if defined(__aarch64__) && defined(__ARM_NEON)
    alignas(16) uint8_t block[64];
    FetchBlock4x4(rgba8, width, height, x0, y0, block);
    const uint8x16x4_t px = vld4q_u8(block);
    const uint8x16_t vr = px.val[0];
    const uint8x16_t vg = px.val[1];
    const uint8x16_t vb = px.val[2];
    const uint8x16_t va = px.val[3];

    uint8x16_t vmask = vdupq_n_u8(0xFFU);
    uint32_t activeCount = 16U;
    if (weightByAlpha) {
        vmask = vcgtq_u8(va, vdupq_n_u8(0U));
        activeCount = vaddlvq_u8(vandq_u8(vmask, vdupq_n_u8(1U)));
        if (activeCount == 0U) {
            vmask = vdupq_n_u8(0xFFU);
            activeCount = 16U;
        }
    }

    const uint8x16_t v255 = vdupq_n_u8(255U);
    const uint8x16_t v0 = vdupq_n_u8(0U);
    const uint8_t minR = vminvq_u8(vbslq_u8(vmask, vr, v255));
    const uint8_t maxR = vmaxvq_u8(vbslq_u8(vmask, vr, v0));
    const uint8_t minG = vminvq_u8(vbslq_u8(vmask, vg, v255));
    const uint8_t maxG = vmaxvq_u8(vbslq_u8(vmask, vg, v0));
    const uint8_t minB = vminvq_u8(vbslq_u8(vmask, vb, v255));
    const uint8_t maxB = vmaxvq_u8(vbslq_u8(vmask, vb, v0));

    if (minR == maxR && minG == maxG && minB == maxB) {
        const uint16_t c = PackRgb565(minR, minG, minB);
        StoreLe16(out8 + 0U, c);
        StoreLe16(out8 + 2U, c);
        StoreLe32(out8 + 4U, 0U);
        return;
    }

    const uint8x16_t vrAct = vandq_u8(vr, vmask);
    const uint8x16_t vgAct = vandq_u8(vg, vmask);
    const uint8x16_t vbAct = vandq_u8(vb, vmask);
    const int32_t sumR = static_cast<int32_t>(vaddlvq_u8(vrAct));
    const int32_t sumG = static_cast<int32_t>(vaddlvq_u8(vgAct));
    const int32_t sumB = static_cast<int32_t>(vaddlvq_u8(vbAct));
    const int32_t sumRG = static_cast<int32_t>(NeonDotU8(vrAct, vgAct));
    const int32_t sumRB = static_cast<int32_t>(NeonDotU8(vrAct, vbAct));
    const int32_t sumGB = static_cast<int32_t>(NeonDotU8(vgAct, vbAct));

    const uint8_t insetR = static_cast<uint8_t>((maxR - minR) >> 4U);
    const uint8_t insetG = static_cast<uint8_t>((maxG - minG) >> 4U);
    const uint8_t insetB = static_cast<uint8_t>((maxB - minB) >> 4U);
    uint8_t e0r = static_cast<uint8_t>(maxR - insetR);
    uint8_t e1r = static_cast<uint8_t>(minR + insetR);
    uint8_t e0g = static_cast<uint8_t>(maxG - insetG);
    uint8_t e1g = static_cast<uint8_t>(minG + insetG);
    uint8_t e0b = static_cast<uint8_t>(maxB - insetB);
    uint8_t e1b = static_cast<uint8_t>(minB + insetB);

    const int32_t n = static_cast<int32_t>(activeCount);
    const int32_t covRG = n * sumRG - sumR * sumG;
    const int32_t covRB = n * sumRB - sumR * sumB;
    const int32_t covGB = n * sumGB - sumG * sumB;
    if (maxG != minG) {
        if (covRG < 0) std::swap(e0r, e1r);
        if (covGB < 0) std::swap(e0b, e1b);
    } else {
        if (covRB < 0) std::swap(e0b, e1b);
    }

    uint16_t c0 = PackRgb565(e0r, e0g, e0b);
    uint16_t c1 = PackRgb565(e1r, e1g, e1b);
    if (c0 < c1) {
        std::swap(c0, c1);
    }
    if (c0 == c1) {
        StoreLe16(out8 + 0U, c0);
        StoreLe16(out8 + 2U, c1);
        StoreLe32(out8 + 4U, 0U);
        return;
    }

    alignas(16) uint8_t idx[16];
    uint32_t packed = 0U;
    const uint32_t bestErr = ScoreBc1PaletteNeon(vr, vg, vb, vmask, c0, c1, idx, packed);

    alignas(16) uint8_t r[16], g[16], b[16], active[16];
    vst1q_u8(r, vr);
    vst1q_u8(g, vg);
    vst1q_u8(b, vb);
    vst1q_u8(active, vandq_u8(vmask, vdupq_n_u8(1U)));

    uint16_t nc0 = 0U;
    uint16_t nc1 = 0U;
    if (RefineBc1EndpointsLeastSquares(r, g, b, active, idx, nc0, nc1) && (nc0 != c0 || nc1 != c1)) {
        alignas(16) uint8_t refIdx[16];
        uint32_t refPacked = 0U;
        const uint32_t refErr = ScoreBc1PaletteNeon(vr, vg, vb, vmask, nc0, nc1, refIdx, refPacked);
        if (refErr < bestErr) {
            c0 = nc0;
            c1 = nc1;
            packed = refPacked;
        }
    }

    StoreLe16(out8 + 0U, c0);
    StoreLe16(out8 + 2U, c1);
    StoreLe32(out8 + 4U, packed);
#else
    EncodeBc1BlockScalar(rgba8, width, height, x0, y0, out8, weightByAlpha);
#endif
}

void EncodeBc3BlockScalar(const uint8_t* rgba8, uint32_t width, uint32_t height, uint32_t x0, uint32_t y0,
                          uint8_t out16[16], bool weightByAlpha = true) noexcept {
    uint8_t block[64];
    FetchBlock4x4(rgba8, width, height, x0, y0, block);
    uint8_t a[16];
    for (uint32_t i = 0U; i < 16U; ++i) {
        a[i] = block[i * 4U + 3U];
    }
    EncodeBc3AlphaBlockScalar(a, out16);
    EncodeBc1BlockScalar(block, 4U, 4U, 0U, 0U, out16 + 8U, weightByAlpha);
}

void EncodeBc3BlockNeon(const uint8_t* rgba8, uint32_t width, uint32_t height, uint32_t x0, uint32_t y0,
                        uint8_t out16[16], bool weightByAlpha = true) noexcept {
#if defined(__aarch64__) && defined(__ARM_NEON)
    alignas(16) uint8_t block[64];
    FetchBlock4x4(rgba8, width, height, x0, y0, block);
    const uint8x16x4_t px = vld4q_u8(block);
    EncodeBc3AlphaBlockNeon(px.val[3], out16);
    EncodeBc1BlockNeon(block, 4U, 4U, 0U, 0U, out16 + 8U, weightByAlpha);
#else
    EncodeBc3BlockScalar(rgba8, width, height, x0, y0, out16, weightByAlpha);
#endif
}

void EncodeBc7BlockScalar(const uint8_t* rgba8, uint32_t width, uint32_t height, uint32_t x0, uint32_t y0,
                          uint8_t out16[16], bool preserveZeroAlphaRgb = false) noexcept {
    uint8_t block[64];
    FetchBlock4x4(rgba8, width, height, x0, y0, block);

    uint8_t r[16], g[16], b[16], a[16], active[16];
    uint8_t minA = 255U, maxA = 0U;
    uint32_t activeCount = 0U;
    for (uint32_t i = 0U; i < 16U; ++i) {
        r[i] = block[i * 4U + 0U];
        g[i] = block[i * 4U + 1U];
        b[i] = block[i * 4U + 2U];
        const uint8_t ai = block[i * 4U + 3U];
        a[i] = ai;
        if (ai < minA) minA = ai;
        if (ai > maxA) maxA = ai;
        const uint8_t w = (ai > 0U) ? 1U : 0U;
        active[i] = w;
        activeCount += w;
    }

    const bool opaque = (minA == 255U && maxA == 255U);
    const bool allZeroAlpha = (maxA == 0U);
    const bool alphaFixed = opaque || allZeroAlpha;
    const uint8_t fixedAlphaValue = opaque ? 255U : 0U;
    const bool maskZeroAlpha = (minA == 0U && !allZeroAlpha && !preserveZeroAlphaRgb);
    if (!maskZeroAlpha) {
        for (uint32_t i = 0U; i < 16U; ++i) {
            active[i] = 1U;
        }
        activeCount = 16U;
    }

    uint8_t minR = 255U, maxR = 0U;
    uint8_t minG = 255U, maxG = 0U;
    uint8_t minB = 255U, maxB = 0U;
    int32_t sumR = 0, sumG = 0, sumB = 0, sumA = 0;
    int32_t sumRG = 0, sumRB = 0, sumGB = 0;
    int32_t sumRA = 0, sumGA = 0, sumBA = 0;
    for (uint32_t i = 0U; i < 16U; ++i) {
        if (active[i] == 0U) {
            continue;
        }
        const uint8_t ri = r[i];
        const uint8_t gi = g[i];
        const uint8_t bi = b[i];
        const uint8_t ai = a[i];
        if (ri < minR) minR = ri;
        if (ri > maxR) maxR = ri;
        if (gi < minG) minG = gi;
        if (gi > maxG) maxG = gi;
        if (bi < minB) minB = bi;
        if (bi > maxB) maxB = bi;
        sumR += ri;
        sumG += gi;
        sumB += bi;
        sumRG += static_cast<int32_t>(ri) * static_cast<int32_t>(gi);
        sumRB += static_cast<int32_t>(ri) * static_cast<int32_t>(bi);
        sumGB += static_cast<int32_t>(gi) * static_cast<int32_t>(bi);
        if (!alphaFixed) {
            sumA += ai;
            sumRA += static_cast<int32_t>(ri) * static_cast<int32_t>(ai);
            sumGA += static_cast<int32_t>(gi) * static_cast<int32_t>(ai);
            sumBA += static_cast<int32_t>(bi) * static_cast<int32_t>(ai);
        }
    }

    if (minR == maxR && minG == maxG && minB == maxB && minA == maxA) {
        PackBc7ConstantBlock(minR, minG, minB, minA, out16);
        return;
    }

    uint8_t e0r = minR, e1r = maxR;
    uint8_t e0g = minG, e1g = maxG;
    uint8_t e0b = minB, e1b = maxB;
    uint8_t e0a = minA, e1a = maxA;

    const int32_t n = static_cast<int32_t>(activeCount);
    const int32_t covRG = n * sumRG - sumR * sumG;
    const int32_t covRB = n * sumRB - sumR * sumB;
    const int32_t covGB = n * sumGB - sumG * sumB;
    const int32_t covRA = alphaFixed ? 0 : (n * sumRA - sumR * sumA);
    const int32_t covGA = alphaFixed ? 0 : (n * sumGA - sumG * sumA);
    const int32_t covBA = alphaFixed ? 0 : (n * sumBA - sumB * sumA);

    const uint32_t spanR = static_cast<uint32_t>(maxR - minR);
    const uint32_t spanG = static_cast<uint32_t>(maxG - minG);
    const uint32_t spanB = static_cast<uint32_t>(maxB - minB);
    const uint32_t spanA = alphaFixed ? 0U : static_cast<uint32_t>(maxA - minA);
    if (spanG >= spanR && spanG >= spanB && spanG >= spanA) {
        if (covRG < 0) std::swap(e0r, e1r);
        if (covGB < 0) std::swap(e0b, e1b);
        if (covGA < 0) std::swap(e0a, e1a);
    } else if (spanR >= spanB && spanR >= spanA) {
        if (covRG < 0) std::swap(e0g, e1g);
        if (covRB < 0) std::swap(e0b, e1b);
        if (covRA < 0) std::swap(e0a, e1a);
    } else if (spanB >= spanA) {
        if (covRB < 0) std::swap(e0r, e1r);
        if (covGB < 0) std::swap(e0g, e1g);
        if (covBA < 0) std::swap(e0a, e1a);
    } else {
        if (covRA < 0) std::swap(e0r, e1r);
        if (covGA < 0) std::swap(e0g, e1g);
        if (covBA < 0) std::swap(e0b, e1b);
    }

    const uint8_t p0 = ChooseBc7EndpointPBit(e0r, e0g, e0b, e0a, opaque);
    const uint8_t p1 = ChooseBc7EndpointPBit(e1r, e1g, e1b, e1a, opaque);
    QuantizeBc7Endpoint(e0r, e0g, e0b, e0a, p0);
    QuantizeBc7Endpoint(e1r, e1g, e1b, e1a, p1);

    uint8_t bestIdx[16];
    uint32_t bestErr = ScoreBc7Mode6Scalar(r, g, b, a, active, alphaFixed, maskZeroAlpha,
                                           e0r, e0g, e0b, e0a, e1r, e1g, e1b, e1a, bestIdx);

    for (uint32_t pass = 0U; pass < 2U && bestErr > 0U; ++pass) {
        uint8_t ne0r = e0r, ne0g = e0g, ne0b = e0b, ne0a = e0a;
        uint8_t ne1r = e1r, ne1g = e1g, ne1b = e1b, ne1a = e1a;
        if (!RefineBc7EndpointsLeastSquares(r, g, b, a, active, alphaFixed, fixedAlphaValue, bestIdx,
                                            ne0r, ne0g, ne0b, ne0a, ne1r, ne1g, ne1b, ne1a)) {
            break;
        }
        uint8_t refIdx[16];
        const uint32_t refErr = ScoreBc7Mode6Scalar(r, g, b, a, active, alphaFixed, maskZeroAlpha,
                                                    ne0r, ne0g, ne0b, ne0a, ne1r, ne1g, ne1b, ne1a, refIdx);
        if (refErr < bestErr) {
            bestErr = refErr;
            e0r = ne0r; e0g = ne0g; e0b = ne0b; e0a = ne0a;
            e1r = ne1r; e1g = ne1g; e1b = ne1b; e1a = ne1a;
            std::memcpy(bestIdx, refIdx, 16U);
        } else {
            break;
        }
    }

    PackBc7Mode6Block(e0r, e0g, e0b, e0a, e1r, e1g, e1b, e1a, bestIdx, out16);
}

void EncodeBc7BlockNeon(const uint8_t* rgba8, uint32_t width, uint32_t height, uint32_t x0, uint32_t y0,
                        uint8_t out16[16], bool preserveZeroAlphaRgb = false) noexcept {
#if defined(__aarch64__) && defined(__ARM_NEON)
    alignas(16) uint8_t block[64];
    FetchBlock4x4(rgba8, width, height, x0, y0, block);
    const uint8x16x4_t px = vld4q_u8(block);
    const uint8x16_t vr = px.val[0];
    const uint8x16_t vg = px.val[1];
    const uint8x16_t vb = px.val[2];
    const uint8x16_t va = px.val[3];

    const uint8_t minA = vminvq_u8(va);
    const uint8_t maxA = vmaxvq_u8(va);
    const bool opaque = (minA == 255U && maxA == 255U);
    const bool allZeroAlpha = (maxA == 0U);
    const bool alphaFixed = opaque || allZeroAlpha;
    const uint8_t fixedAlphaValue = opaque ? 255U : 0U;
    const bool maskZeroAlpha = (minA == 0U && !allZeroAlpha && !preserveZeroAlphaRgb);
    uint8x16_t vmask = vdupq_n_u8(0xFFU);
    uint32_t activeCount = 16U;
    if (maskZeroAlpha) {
        vmask = vcgtq_u8(va, vdupq_n_u8(0U));
        activeCount = vaddlvq_u8(vandq_u8(vmask, vdupq_n_u8(1U)));
    }

    const uint8x16_t v255 = vdupq_n_u8(255U);
    const uint8x16_t v0 = vdupq_n_u8(0U);
    const uint8_t minR = vminvq_u8(vbslq_u8(vmask, vr, v255));
    const uint8_t maxR = vmaxvq_u8(vbslq_u8(vmask, vr, v0));
    const uint8_t minG = vminvq_u8(vbslq_u8(vmask, vg, v255));
    const uint8_t maxG = vmaxvq_u8(vbslq_u8(vmask, vg, v0));
    const uint8_t minB = vminvq_u8(vbslq_u8(vmask, vb, v255));
    const uint8_t maxB = vmaxvq_u8(vbslq_u8(vmask, vb, v0));

    if (minR == maxR && minG == maxG && minB == maxB && minA == maxA) {
        PackBc7ConstantBlock(minR, minG, minB, minA, out16);
        return;
    }

    const uint8x16_t vrAct = vandq_u8(vr, vmask);
    const uint8x16_t vgAct = vandq_u8(vg, vmask);
    const uint8x16_t vbAct = vandq_u8(vb, vmask);
    const int32_t sumR = static_cast<int32_t>(vaddlvq_u8(vrAct));
    const int32_t sumG = static_cast<int32_t>(vaddlvq_u8(vgAct));
    const int32_t sumB = static_cast<int32_t>(vaddlvq_u8(vbAct));
    const int32_t sumRG = static_cast<int32_t>(NeonDotU8(vrAct, vgAct));
    const int32_t sumRB = static_cast<int32_t>(NeonDotU8(vrAct, vbAct));
    const int32_t sumGB = static_cast<int32_t>(NeonDotU8(vgAct, vbAct));

    int32_t sumA = 0, sumRA = 0, sumGA = 0, sumBA = 0;
    if (!alphaFixed) {
        const uint8x16_t vaAct = vandq_u8(va, vmask);
        sumA = static_cast<int32_t>(vaddlvq_u8(vaAct));
        sumRA = static_cast<int32_t>(NeonDotU8(vrAct, vaAct));
        sumGA = static_cast<int32_t>(NeonDotU8(vgAct, vaAct));
        sumBA = static_cast<int32_t>(NeonDotU8(vbAct, vaAct));
    }

    uint8_t e0r = minR, e1r = maxR;
    uint8_t e0g = minG, e1g = maxG;
    uint8_t e0b = minB, e1b = maxB;
    uint8_t e0a = minA, e1a = maxA;

    const int32_t n = static_cast<int32_t>(activeCount);
    const int32_t covRG = n * sumRG - sumR * sumG;
    const int32_t covRB = n * sumRB - sumR * sumB;
    const int32_t covGB = n * sumGB - sumG * sumB;
    const int32_t covRA = alphaFixed ? 0 : (n * sumRA - sumR * sumA);
    const int32_t covGA = alphaFixed ? 0 : (n * sumGA - sumG * sumA);
    const int32_t covBA = alphaFixed ? 0 : (n * sumBA - sumB * sumA);

    const uint32_t spanR = static_cast<uint32_t>(maxR - minR);
    const uint32_t spanG = static_cast<uint32_t>(maxG - minG);
    const uint32_t spanB = static_cast<uint32_t>(maxB - minB);
    const uint32_t spanA = alphaFixed ? 0U : static_cast<uint32_t>(maxA - minA);
    if (spanG >= spanR && spanG >= spanB && spanG >= spanA) {
        if (covRG < 0) std::swap(e0r, e1r);
        if (covGB < 0) std::swap(e0b, e1b);
        if (covGA < 0) std::swap(e0a, e1a);
    } else if (spanR >= spanB && spanR >= spanA) {
        if (covRG < 0) std::swap(e0g, e1g);
        if (covRB < 0) std::swap(e0b, e1b);
        if (covRA < 0) std::swap(e0a, e1a);
    } else if (spanB >= spanA) {
        if (covRB < 0) std::swap(e0r, e1r);
        if (covGB < 0) std::swap(e0g, e1g);
        if (covBA < 0) std::swap(e0a, e1a);
    } else {
        if (covRA < 0) std::swap(e0r, e1r);
        if (covGA < 0) std::swap(e0g, e1g);
        if (covBA < 0) std::swap(e0b, e1b);
    }

    const uint8_t p0 = ChooseBc7EndpointPBit(e0r, e0g, e0b, e0a, opaque);
    const uint8_t p1 = ChooseBc7EndpointPBit(e1r, e1g, e1b, e1a, opaque);
    QuantizeBc7Endpoint(e0r, e0g, e0b, e0a, p0);
    QuantizeBc7Endpoint(e1r, e1g, e1b, e1a, p1);

    alignas(16) uint8_t bestIdx[16];
    uint32_t bestErr = ScoreBc7Mode6Neon(vr, vg, vb, va, vmask, alphaFixed, maskZeroAlpha,
                                         e0r, e0g, e0b, e0a, e1r, e1g, e1b, e1a, bestIdx);

    if (bestErr > 0U) {
        alignas(16) uint8_t r[16], g[16], b[16], a[16], active[16];
        vst1q_u8(r, vr);
        vst1q_u8(g, vg);
        vst1q_u8(b, vb);
        vst1q_u8(a, va);
        vst1q_u8(active, vandq_u8(vmask, vdupq_n_u8(1U)));
        for (uint32_t pass = 0U; pass < 2U && bestErr > 0U; ++pass) {
            uint8_t ne0r = e0r, ne0g = e0g, ne0b = e0b, ne0a = e0a;
            uint8_t ne1r = e1r, ne1g = e1g, ne1b = e1b, ne1a = e1a;
            if (!RefineBc7EndpointsLeastSquares(r, g, b, a, active, alphaFixed, fixedAlphaValue, bestIdx,
                                                ne0r, ne0g, ne0b, ne0a, ne1r, ne1g, ne1b, ne1a)) {
                break;
            }
            alignas(16) uint8_t refIdx[16];
            const uint32_t refErr = ScoreBc7Mode6Neon(vr, vg, vb, va, vmask, alphaFixed, maskZeroAlpha,
                                                      ne0r, ne0g, ne0b, ne0a, ne1r, ne1g, ne1b, ne1a, refIdx);
            if (refErr < bestErr) {
                bestErr = refErr;
                e0r = ne0r; e0g = ne0g; e0b = ne0b; e0a = ne0a;
                e1r = ne1r; e1g = ne1g; e1b = ne1b; e1a = ne1a;
                std::memcpy(bestIdx, refIdx, 16U);
            } else {
                break;
            }
        }
    }

    PackBc7Mode6Block(e0r, e0g, e0b, e0a, e1r, e1g, e1b, e1a, bestIdx, out16);
#else
    EncodeBc7BlockScalar(rgba8, width, height, x0, y0, out16, preserveZeroAlphaRgb);
#endif
}

bool EncodeRgba8ToBc1(const uint8_t* rgba8, uint32_t width, uint32_t height, std::vector<uint8_t>& out,
                      SbtYieldCallback yieldCb, void* yieldUser) {
    if (rgba8 == nullptr || width == 0U || height == 0U) {
        return false;
    }
    const uint32_t blkW = (width + 3U) / 4U;
    const uint32_t blkH = (height + 3U) / 4U;
    out.resize(static_cast<size_t>(blkW) * static_cast<size_t>(blkH) * 8U);
    uint8_t* dst = out.data();
    for (uint32_t by = 0U; by < blkH; ++by) {
        if (yieldCb != nullptr && by > 0U && (by & 63U) == 0U) {
            if (!yieldCb(yieldUser)) {
                return false;
            }
        }
        const uint32_t y0 = by * 4U;
        for (uint32_t bx = 0U; bx < blkW; ++bx, dst += 8U) {
#if defined(__aarch64__) && defined(__ARM_NEON)
            EncodeBc1BlockNeon(rgba8, width, height, bx * 4U, y0, dst, false);
#else
            EncodeBc1BlockScalar(rgba8, width, height, bx * 4U, y0, dst, false);
#endif
        }
    }
    return true;
}

bool EncodeRgba8ToBc3(const uint8_t* rgba8, uint32_t width, uint32_t height, std::vector<uint8_t>& out,
                      SbtYieldCallback yieldCb, void* yieldUser) {
    if (rgba8 == nullptr || width == 0U || height == 0U) {
        return false;
    }
    const bool weightByAlpha = !HasTexturedZeroAlphaRgb(rgba8, width, height);
    const uint32_t blkW = (width + 3U) / 4U;
    const uint32_t blkH = (height + 3U) / 4U;
    out.resize(static_cast<size_t>(blkW) * static_cast<size_t>(blkH) * 16U);
    uint8_t* dst = out.data();
    for (uint32_t by = 0U; by < blkH; ++by) {
        if (yieldCb != nullptr && by > 0U && (by & 63U) == 0U) {
            if (!yieldCb(yieldUser)) {
                return false;
            }
        }
        const uint32_t y0 = by * 4U;
        for (uint32_t bx = 0U; bx < blkW; ++bx, dst += 16U) {
#if defined(__aarch64__) && defined(__ARM_NEON)
            EncodeBc3BlockNeon(rgba8, width, height, bx * 4U, y0, dst, weightByAlpha);
#else
            EncodeBc3BlockScalar(rgba8, width, height, bx * 4U, y0, dst, weightByAlpha);
#endif
        }
    }
    return true;
}

bool EncodeRgba8ToBc1Scalar(const uint8_t* rgba8, uint32_t width, uint32_t height, std::vector<uint8_t>& out) {
    if (rgba8 == nullptr || width == 0U || height == 0U) {
        return false;
    }
    const uint32_t blkW = (width + 3U) / 4U;
    const uint32_t blkH = (height + 3U) / 4U;
    out.resize(static_cast<size_t>(blkW) * static_cast<size_t>(blkH) * 8U);
    uint8_t* dst = out.data();
    for (uint32_t by = 0U; by < blkH; ++by) {
        const uint32_t y0 = by * 4U;
        for (uint32_t bx = 0U; bx < blkW; ++bx, dst += 8U) {
            EncodeBc1BlockScalar(rgba8, width, height, bx * 4U, y0, dst, false);
        }
    }
    return true;
}

bool EncodeRgba8ToBc3Scalar(const uint8_t* rgba8, uint32_t width, uint32_t height, std::vector<uint8_t>& out) {
    if (rgba8 == nullptr || width == 0U || height == 0U) {
        return false;
    }
    const bool weightByAlpha = !HasTexturedZeroAlphaRgb(rgba8, width, height);
    const uint32_t blkW = (width + 3U) / 4U;
    const uint32_t blkH = (height + 3U) / 4U;
    out.resize(static_cast<size_t>(blkW) * static_cast<size_t>(blkH) * 16U);
    uint8_t* dst = out.data();
    for (uint32_t by = 0U; by < blkH; ++by) {
        const uint32_t y0 = by * 4U;
        for (uint32_t bx = 0U; bx < blkW; ++bx, dst += 16U) {
            EncodeBc3BlockScalar(rgba8, width, height, bx * 4U, y0, dst, weightByAlpha);
        }
    }
    return true;
}

bool EncodeRgba8ToBc7(const uint8_t* rgba8, uint32_t width, uint32_t height, std::vector<uint8_t>& out,
                      SbtYieldCallback yieldCb, void* yieldUser) {
    if (rgba8 == nullptr || width == 0U || height == 0U) {
        return false;
    }
    const bool preserveZeroAlphaRgb = HasTexturedZeroAlphaRgb(rgba8, width, height);
    const uint32_t blkW = (width + 3U) / 4U;
    const uint32_t blkH = (height + 3U) / 4U;
    out.resize(static_cast<size_t>(blkW) * static_cast<size_t>(blkH) * 16U);
    uint8_t* dst = out.data();
    for (uint32_t by = 0U; by < blkH; ++by) {
        if (yieldCb != nullptr && by > 0U && (by & 63U) == 0U) {
            if (!yieldCb(yieldUser)) {
                return false;
            }
        }
        const uint32_t y0 = by * 4U;
        for (uint32_t bx = 0U; bx < blkW; ++bx, dst += 16U) {
#if defined(__aarch64__) && defined(__ARM_NEON)
            EncodeBc7BlockNeon(rgba8, width, height, bx * 4U, y0, dst, preserveZeroAlphaRgb);
#else
            EncodeBc7BlockScalar(rgba8, width, height, bx * 4U, y0, dst, preserveZeroAlphaRgb);
#endif
        }
    }
    return true;
}

bool EncodeRgba8ToBc7Scalar(const uint8_t* rgba8, uint32_t width, uint32_t height, std::vector<uint8_t>& out) {
    if (rgba8 == nullptr || width == 0U || height == 0U) {
        return false;
    }
    const bool preserveZeroAlphaRgb = HasTexturedZeroAlphaRgb(rgba8, width, height);
    const uint32_t blkW = (width + 3U) / 4U;
    const uint32_t blkH = (height + 3U) / 4U;
    out.resize(static_cast<size_t>(blkW) * static_cast<size_t>(blkH) * 16U);
    uint8_t* dst = out.data();
    for (uint32_t by = 0U; by < blkH; ++by) {
        const uint32_t y0 = by * 4U;
        for (uint32_t bx = 0U; bx < blkW; ++bx, dst += 16U) {
            EncodeBc7BlockScalar(rgba8, width, height, bx * 4U, y0, dst, preserveZeroAlphaRgb);
        }
    }
    return true;
}

bool HasFreshSbtHeader(const std::filesystem::path& cacheDir, uint64_t srcPathHash, uint64_t expectedSrcFileSize,
                       int64_t expectedSrcMtimeSec, uint32_t expectedEncodeFlags, bool generateMipmaps) noexcept {
    if (cacheDir.empty() || expectedSrcFileSize == 0U) {
        return false;
    }
    try {
        const std::filesystem::path path = cacheDir / SbtCacheFilename(srcPathHash);
        uint64_t fileSize = 0U;
        int64_t fileMtime = 0;
        if (!QueryFileSizeAndMtime(path, fileSize, fileMtime) || fileSize <= 64U) {
            return false;
        }
        std::FILE* fp = std::fopen(path.string().c_str(), "rb");
        if (fp == nullptr) {
            return false;
        }
        std::array<uint8_t, 64> rawHeader{};
        const size_t got = std::fread(rawHeader.data(), 1U, rawHeader.size(), fp);
        std::fclose(fp);
        if (got != rawHeader.size()) {
            return false;
        }
        const SbtFileHeader header = DeserializeSbtHeader(rawHeader);
        const uint32_t blockBytes = SbtFormatBlockBytes(header.Format);
        const bool uncompressed = SbtFormatIsUncompressed(header.Format);
        if (header.Magic != kSbtMagic || header.Version != kSbtVersion || blockBytes == 0U ||
            header.MipCount == 0U || header.MipCount > kSbtMaxMipLevels || header.Reserved != 0U ||
            header.Width == 0U || header.Height == 0U || header.Width > 4096U || header.Height > 4096U ||
            (!uncompressed && (header.Width < 4U || header.Height < 4U ||
                               (header.Width % 4U) != 0U || (header.Height % 4U) != 0U))) {
            return false;
        }
        if (header.SrcPathHash != srcPathHash || header.SrcFileSize != expectedSrcFileSize) {
            return false;
        }
        const bool pcPrebaked = (header.EncodeFlags & kSbtFlagPcPrebaked) != 0U;
        const uint32_t flagCompareMask = pcPrebaked
                                             ? ~(kSbtFlagPcPrebaked | kSbtFlagAutoCodecBc7)
                                             : ~kSbtFlagPcPrebaked;
        if ((header.EncodeFlags & flagCompareMask) != (expectedEncodeFlags & flagCompareMask)) {
            return false;
        }
        if (!pcPrebaked && header.SrcMtimeSec != expectedSrcMtimeSec) {
            return false;
        }
        const uint32_t neededMips = SbtExpectedMipCount(header.Width, header.Height, generateMipmaps);
        if (generateMipmaps && header.MipCount < neededMips) {
            return false;
        }
        const uint64_t expectedPayload = SbtTotalPayloadBytes(header.Width, header.Height, header.MipCount, blockBytes);
        return expectedPayload != 0U && header.PayloadBytes == expectedPayload &&
               expectedPayload <= (64ULL << 20) && fileSize == 64ULL + expectedPayload;
    } catch (...) {
        return false;
    }
}

bool TryLoadSbtFile(const std::filesystem::path& cacheDir, uint64_t srcPathHash, uint64_t expectedSrcFileSize,
                    int64_t expectedSrcMtimeSec, uint32_t expectedEncodeFlags, bool generateMipmaps,
                    SbtLoadedTexture& out) {
    if (cacheDir.empty() || expectedSrcFileSize == 0U) {
        return false;
    }
    const std::filesystem::path path = cacheDir / SbtCacheFilename(srcPathHash);
    std::FILE* fp = std::fopen(path.string().c_str(), "rb");
    if (fp == nullptr) {
        return false;
    }
    struct FileGuard {
        std::FILE* Fp = nullptr;
        ~FileGuard() {
            if (Fp != nullptr) {
                std::fclose(Fp);
            }
        }
    } guard{fp};

    std::array<uint8_t, 64> rawHeader{};
    if (std::fread(rawHeader.data(), 1U, rawHeader.size(), fp) != rawHeader.size()) {
        return false;
    }
    const SbtFileHeader header = DeserializeSbtHeader(rawHeader);
    const uint32_t blockBytes = SbtFormatBlockBytes(header.Format);
    const bool uncompressed = SbtFormatIsUncompressed(header.Format);
    if (header.Magic != kSbtMagic || header.Version != kSbtVersion || blockBytes == 0U ||
        header.MipCount == 0U || header.MipCount > kSbtMaxMipLevels || header.Reserved != 0U ||
        header.Width == 0U || header.Height == 0U || header.Width > 4096U || header.Height > 4096U ||
        (!uncompressed && (header.Width < 4U || header.Height < 4U ||
                           (header.Width % 4U) != 0U || (header.Height % 4U) != 0U))) {
        return false;
    }
    if (header.SrcPathHash != srcPathHash || header.SrcFileSize != expectedSrcFileSize) {
        return false;
    }
    const bool pcPrebaked = (header.EncodeFlags & kSbtFlagPcPrebaked) != 0U;
    const uint32_t flagCompareMask = pcPrebaked
                                         ? ~(kSbtFlagPcPrebaked | kSbtFlagAutoCodecBc7)
                                         : ~kSbtFlagPcPrebaked;
    if ((header.EncodeFlags & flagCompareMask) != (expectedEncodeFlags & flagCompareMask)) {
        return false;
    }
    if (!pcPrebaked && header.SrcMtimeSec != expectedSrcMtimeSec) {
        return false;
    }
    const uint32_t neededMips = SbtExpectedMipCount(header.Width, header.Height, generateMipmaps);
    if (generateMipmaps && header.MipCount < neededMips) {
        return false;
    }
    const uint64_t expectedPayload = SbtTotalPayloadBytes(header.Width, header.Height, header.MipCount, blockBytes);
    if (expectedPayload == 0U || header.PayloadBytes != expectedPayload ||
        expectedPayload > (64ULL << 20)) {
        return false;
    }

    std::vector<uint8_t> payload(static_cast<size_t>(expectedPayload));
    if (std::fread(payload.data(), 1U, payload.size(), fp) != payload.size()) {
        return false;
    }
    // Reject trailing garbage bytes so truncated/corrupted files never pass.
    uint8_t extraByte = 0U;
    if (std::fread(&extraByte, 1U, 1U, fp) != 0U) {
        return false;
    }

    const uint64_t computedChecksum = SbtFnv1a64(payload, SbtFnv1a64(std::span<const uint8_t>(rawHeader.data(), 56U)));
    if (computedChecksum != header.Checksum) {
        return false;
    }

    const uint32_t returnMips = std::min<uint32_t>(header.MipCount, neededMips);
    const size_t baseBytes = static_cast<size_t>(SbtMipLevelBytes(header.Width, header.Height, blockBytes));
    std::shared_ptr<std::vector<uint8_t>> basePixels;
    if (returnMips == 1U && baseBytes == payload.size()) {
        basePixels = std::make_shared<std::vector<uint8_t>>(std::move(payload));
    } else {
        basePixels = std::make_shared<std::vector<uint8_t>>(payload.begin(), payload.begin() + baseBytes);
    }
    std::shared_ptr<std::vector<std::vector<uint8_t>>> extraMips;
    if (returnMips > 1U) {
        extraMips = std::make_shared<std::vector<std::vector<uint8_t>>>();
        extraMips->reserve(returnMips - 1U);
        size_t offset = baseBytes;
        uint32_t w = std::max<uint32_t>(1U, header.Width >> 1U);
        uint32_t h = std::max<uint32_t>(1U, header.Height >> 1U);
        for (uint32_t level = 1U; level < returnMips; ++level) {
            const size_t levelBytes = static_cast<size_t>(SbtMipLevelBytes(w, h, blockBytes));
            if (offset + levelBytes > payload.size()) {
                return false;
            }
            extraMips->emplace_back(payload.begin() + offset, payload.begin() + offset + levelBytes);
            offset += levelBytes;
            w = std::max<uint32_t>(1U, w >> 1U);
            h = std::max<uint32_t>(1U, h >> 1U);
        }
    }

    out.Format = header.Format;
    out.Width = header.Width;
    out.Height = header.Height;
    out.BasePixels = std::move(basePixels);
    out.ExtraMips = std::move(extraMips);
    return true;
}

bool WriteSbtFileAtomic(const std::filesystem::path& cacheDir, uint64_t srcPathHash, const SbtFileHeader& headerIn,
                        std::span<const uint8_t> payload, uint64_t* outWrittenBytes) {
    if (outWrittenBytes != nullptr) {
        *outWrittenBytes = 0U;
    }
    if (cacheDir.empty() || payload.empty()) {
        return false;
    }
    std::error_code ec;
    std::filesystem::create_directories(cacheDir, ec);
    if (ec) {
        return false;
    }
    SbtFileHeader header = headerIn;
    header.Magic = kSbtMagic;
    header.Version = kSbtVersion;
    header.Reserved = 0U;
    header.SrcPathHash = srcPathHash;
    header.PayloadBytes = payload.size();
    header.Checksum = ComputeSbtChecksum(header, payload);
    const auto headerBytes = SerializeSbtHeader(header);

    const std::string filename = SbtCacheFilename(srcPathHash);
    const std::filesystem::path finalPath = cacheDir / filename;
    const std::filesystem::path tmpPath = cacheDir / (filename + ".tmp");

    std::FILE* fp = std::fopen(tmpPath.string().c_str(), "wb");
    if (fp == nullptr) {
        return false;
    }
    const bool writeOk =
        (std::fwrite(headerBytes.data(), 1U, headerBytes.size(), fp) == headerBytes.size()) &&
        (std::fwrite(payload.data(), 1U, payload.size(), fp) == payload.size()) &&
        (std::fflush(fp) == 0);
    const bool closeOk = (std::fclose(fp) == 0);
    if (!writeOk || !closeOk) {
        std::filesystem::remove(tmpPath, ec);
        return false;
    }

    // FAT32 / Horizon OS safe atomic replacement: remove existing final before rename.
    std::filesystem::remove(finalPath, ec);
    ec.clear();
    std::filesystem::rename(tmpPath, finalPath, ec);
    if (ec) {
        std::filesystem::remove(tmpPath, ec);
        return false;
    }
    if (outWrittenBytes != nullptr) {
        *outWrittenBytes = headerBytes.size() + payload.size();
    }
    return true;
}

void CleanupOrphanedSbtTempFiles(const std::filesystem::path& cacheDir) noexcept {
    if (cacheDir.empty()) {
        return;
    }
    std::error_code ec;
    if (!std::filesystem::exists(cacheDir, ec) || ec) {
        return;
    }
    for (const auto& entry : std::filesystem::directory_iterator(cacheDir, ec)) {
        if (ec) {
            break;
        }
        std::error_code entryEc;
        if (!entry.is_regular_file(entryEc) || entryEc) {
            continue;
        }
        const std::string name = entry.path().filename().string();
        if (name.ends_with(".sbt.tmp")) {
            std::filesystem::remove(entry.path(), entryEc);
        }
    }
}

uint64_t ScanSbtCacheBytes(const std::filesystem::path& cacheDir) noexcept {
    if (cacheDir.empty()) {
        return 0U;
    }
    std::error_code ec;
    if (!std::filesystem::exists(cacheDir, ec) || ec) {
        return 0U;
    }
    uint64_t total = 0U;
    for (const auto& entry : std::filesystem::directory_iterator(cacheDir, ec)) {
        if (ec) {
            break;
        }
        std::error_code entryEc;
        if (!entry.is_regular_file(entryEc) || entryEc) {
            continue;
        }
        const std::string name = entry.path().filename().string();
        if (!name.ends_with(".sbt")) {
            continue;
        }
        const auto sz = entry.file_size(entryEc);
        if (!entryEc) {
            total += static_cast<uint64_t>(sz);
        }
    }
    return total;
}

namespace {
[[nodiscard]] bool ParseSbtFilenameHash(std::string_view name, uint64_t& outHash) noexcept {
    if (name.size() != 20U || !name.ends_with(".sbt")) {
        return false;
    }
    uint64_t value = 0U;
    for (size_t i = 0U; i < 16U; ++i) {
        const char ch = name[i];
        uint64_t digit = 0U;
        if (ch >= '0' && ch <= '9') {
            digit = static_cast<uint64_t>(ch - '0');
        } else if (ch >= 'a' && ch <= 'f') {
            digit = static_cast<uint64_t>(10 + (ch - 'a'));
        } else if (ch >= 'A' && ch <= 'F') {
            digit = static_cast<uint64_t>(10 + (ch - 'A'));
        } else {
            return false;
        }
        value = (value << 4U) | digit;
    }
    outHash = value;
    return true;
}
} // namespace

uint64_t EnforceSbtCacheQuota(const std::filesystem::path& cacheDir, uint64_t maxBytes,
                              const std::unordered_set<uint64_t>* protectedSrcPathHashes) noexcept {
    if (cacheDir.empty() || maxBytes == 0U) {
        return 0U;
    }
    std::error_code ec;
    if (!std::filesystem::exists(cacheDir, ec) || ec) {
        return 0U;
    }
    struct Entry {
        std::filesystem::path Path;
        uint64_t Size = 0U;
        int64_t MtimeSec = 0;
    };
    std::vector<Entry> entries;
    uint64_t totalBytes = 0U;
    for (const auto& dirEntry : std::filesystem::directory_iterator(cacheDir, ec)) {
        if (ec) {
            break;
        }
        std::error_code entryEc;
        if (!dirEntry.is_regular_file(entryEc) || entryEc) {
            continue;
        }
        const std::string name = dirEntry.path().filename().string();
        if (!name.ends_with(".sbt")) {
            continue;
        }
        uint64_t sz = 0U;
        int64_t mtime = 0;
        if (QueryFileSizeAndMtime(dirEntry.path(), sz, mtime)) {
            totalBytes += sz;
            uint64_t fileHash = 0U;
            const bool isProtected =
                protectedSrcPathHashes != nullptr &&
                ParseSbtFilenameHash(name, fileHash) &&
                protectedSrcPathHashes->contains(fileHash);
            if (!isProtected) {
                entries.push_back({dirEntry.path(), sz, mtime});
            }
        }
    }
    if (totalBytes <= maxBytes) {
        return totalBytes;
    }
    std::sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) {
        if (a.MtimeSec != b.MtimeSec) {
            return a.MtimeSec < b.MtimeSec;
        }
        return a.Path < b.Path;
    });
    for (const Entry& e : entries) {
        if (totalBytes <= maxBytes) {
            break;
        }
        std::error_code rmEc;
        if (std::filesystem::remove(e.Path, rmEc) && !rmEc) {
            totalBytes -= std::min(totalBytes, e.Size);
        }
    }
    return totalBytes;
}

} // namespace Sm3dl::Renderer
