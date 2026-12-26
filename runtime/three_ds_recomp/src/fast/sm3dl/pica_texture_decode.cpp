#include "sm3dl/renderer/pica_texture_decode.h"
#if defined(__SWITCH__)
#include "fast/backends/gfx_deko3d.h"
#endif

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <stdexcept>

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define SM3DL_TEXTURE_DECODE_NEON 1
#elif defined(__SSE2__)
#include <emmintrin.h>
#define SM3DL_TEXTURE_DECODE_SSE2 1
#endif

namespace Sm3dl::Renderer {
namespace {

uint8_t Expand4To8(uint8_t value) {
    return static_cast<uint8_t>((value << 4U) | value);
}

uint8_t Expand5To8(uint8_t value) {
    return static_cast<uint8_t>((value << 3U) | (value >> 2U));
}

uint8_t Expand6To8(uint8_t value) {
    return static_cast<uint8_t>((value << 2U) | (value >> 4U));
}

int SignExtend(uint32_t value, uint32_t bits) {
    const uint32_t signBit = 1U << (bits - 1U);
    return static_cast<int>((value ^ signBit) - signBit);
}

uint8_t ClampU8(int value) {
    return static_cast<uint8_t>(std::clamp(value, 0, 255));
}

uint32_t Morton8(uint32_t x, uint32_t y) {
    return ((x & 0x1U) << 0U) | ((y & 0x1U) << 1U) |
           ((x & 0x2U) << 1U) | ((y & 0x2U) << 2U) |
           ((x & 0x4U) << 2U) | ((y & 0x4U) << 3U);
}

uint32_t AlignedTextureDimension(uint32_t value) {
    return std::max<uint32_t>(8U, (value + 7U) & ~7U);
}

uint16_t ReadU16Le(std::span<const uint8_t> bytes, size_t offset) {
    if (offset + 2U > bytes.size()) {
        throw std::runtime_error("texture data is truncated");
    }
    return static_cast<uint16_t>(bytes[offset]) |
           (static_cast<uint16_t>(bytes[offset + 1U]) << 8U);
}

uint64_t ReadU64Le(std::span<const uint8_t> bytes, size_t offset) {
    if (offset + 8U > bytes.size()) {
        throw std::runtime_error("ETC1 texture data is truncated");
    }
    uint64_t value = 0;
    for (size_t index = 0; index < 8U; ++index) {
        value |= static_cast<uint64_t>(bytes[offset + index])
                 << (index * 8U);
    }
    return value;
}

std::vector<uint8_t> Detile(
    std::span<const uint8_t> bytes, uint32_t width, uint32_t height,
    uint32_t bytesPerPixel) {
    const uint32_t alignedWidth = AlignedTextureDimension(width);
    std::vector<uint8_t> output(
        static_cast<size_t>(width) * height * bytesPerPixel);
    for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t x = 0; x < width; ++x) {
            const uint32_t tileIndex =
                (y / 8U) * (alignedWidth / 8U) + (x / 8U);
            const uint32_t sourcePixel =
                tileIndex * 64U + Morton8(x % 8U, y % 8U);
            const size_t source =
                static_cast<size_t>(sourcePixel) * bytesPerPixel;
            const size_t destination =
                (static_cast<size_t>(y) * width + x) * bytesPerPixel;
            if (source + bytesPerPixel > bytes.size()) {
                throw std::runtime_error(
                    "tiled texture data is truncated");
            }
            std::copy_n(
                bytes.begin() + static_cast<std::ptrdiff_t>(source),
                bytesPerPixel,
                output.begin() +
                    static_cast<std::ptrdiff_t>(destination));
        }
    }
    return output;
}

std::vector<uint8_t> Detile4Bpp(
    std::span<const uint8_t> bytes, uint32_t width, uint32_t height) {
    const uint32_t alignedWidth = AlignedTextureDimension(width);
    std::vector<uint8_t> output(static_cast<size_t>(width) * height);
    for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t x = 0; x < width; ++x) {
            const uint32_t sourcePixel =
                ((y / 8U) * (alignedWidth / 8U) + (x / 8U)) * 64U +
                Morton8(x % 8U, y % 8U);
            const size_t source = sourcePixel / 2U;
            if (source >= bytes.size()) {
                throw std::runtime_error(
                    "tiled 4bpp texture data is truncated");
            }
            const uint8_t packed = bytes[source];
            output[static_cast<size_t>(y) * width + x] =
                (sourcePixel & 1U) != 0U
                    ? static_cast<uint8_t>(packed >> 4U)
                    : static_cast<uint8_t>(packed & 0x0FU);
        }
    }
    return output;
}

void PushRgba(std::vector<uint8_t>& output, uint8_t red, uint8_t green,
              uint8_t blue, uint8_t alpha) {
    output.push_back(red);
    output.push_back(green);
    output.push_back(blue);
    output.push_back(alpha);
}

std::vector<uint8_t> DecodeRgb565(
    std::span<const uint8_t> bytes, uint32_t pixelCount) {
    std::vector<uint8_t> output;
    output.reserve(static_cast<size_t>(pixelCount) * 4U);
    for (uint32_t pixel = 0; pixel < pixelCount; ++pixel) {
        const uint16_t value = ReadU16Le(bytes, pixel * 2U);
        PushRgba(output, Expand5To8((value >> 11U) & 0x1FU),
                 Expand6To8((value >> 5U) & 0x3FU),
                 Expand5To8(value & 0x1FU), 255U);
    }
    return output;
}

std::vector<uint8_t> DecodeRgba4444(
    std::span<const uint8_t> bytes, uint32_t pixelCount) {
    std::vector<uint8_t> output;
    output.reserve(static_cast<size_t>(pixelCount) * 4U);
    for (uint32_t pixel = 0; pixel < pixelCount; ++pixel) {
        const uint16_t value = ReadU16Le(bytes, pixel * 2U);
        PushRgba(output, Expand4To8((value >> 12U) & 0x0FU),
                 Expand4To8((value >> 8U) & 0x0FU),
                 Expand4To8((value >> 4U) & 0x0FU),
                 Expand4To8(value & 0x0FU));
    }
    return output;
}

std::vector<uint8_t> DecodeLa8(
    std::span<const uint8_t> bytes, uint32_t pixelCount) {
    if (bytes.size() < static_cast<size_t>(pixelCount) * 2U) {
        throw std::runtime_error("LA8 texture data is truncated");
    }
    std::vector<uint8_t> output;
    output.reserve(static_cast<size_t>(pixelCount) * 4U);
    for (uint32_t pixel = 0; pixel < pixelCount; ++pixel) {
        const uint8_t alpha = bytes[pixel * 2U];
        const uint8_t luminance = bytes[pixel * 2U + 1U];
        PushRgba(output, luminance, luminance, luminance, alpha);
    }
    return output;
}

std::vector<uint8_t> DecodeL8(
    std::span<const uint8_t> bytes, uint32_t pixelCount) {
    if (bytes.size() < pixelCount) {
        throw std::runtime_error("L8 texture data is truncated");
    }
    std::vector<uint8_t> output;
    output.reserve(static_cast<size_t>(pixelCount) * 4U);
    for (uint32_t pixel = 0; pixel < pixelCount; ++pixel) {
        PushRgba(output, bytes[pixel], bytes[pixel], bytes[pixel], 255U);
    }
    return output;
}

std::vector<uint8_t> DecodeL4(
    std::span<const uint8_t> nibbles, uint32_t pixelCount) {
    if (nibbles.size() < pixelCount) {
        throw std::runtime_error("L4 texture data is truncated");
    }
    std::vector<uint8_t> output;
    output.reserve(static_cast<size_t>(pixelCount) * 4U);
    for (uint32_t pixel = 0; pixel < pixelCount; ++pixel) {
        const uint8_t value = Expand4To8(nibbles[pixel] & 0x0FU);
        PushRgba(output, value, value, value, 255U);
    }
    return output;
}

std::vector<uint8_t> DecodeLa4(
    std::span<const uint8_t> bytes, uint32_t pixelCount) {
    if (bytes.size() < pixelCount) {
        throw std::runtime_error("LA4 texture data is truncated");
    }
    std::vector<uint8_t> output;
    output.reserve(static_cast<size_t>(pixelCount) * 4U);
    for (uint32_t pixel = 0; pixel < pixelCount; ++pixel) {
        const uint8_t luminance = Expand4To8(bytes[pixel] >> 4U);
        const uint8_t alpha = Expand4To8(bytes[pixel] & 0x0FU);
        PushRgba(output, luminance, luminance, luminance, alpha);
    }
    return output;
}

constexpr std::array<std::array<int, 2>, 8> kEtc1ModifierTable{{
    {2, 8}, {5, 17}, {9, 29}, {13, 42},
    {18, 60}, {24, 80}, {33, 106}, {47, 183},
}};

std::array<uint8_t, 3> SampleEtc1(
    uint64_t raw, uint32_t x, uint32_t y) {
    const uint32_t texel = 4U * x + y;
    const bool flip = ((raw >> 32U) & 1U) != 0U;
    const bool differential = ((raw >> 33U) & 1U) != 0U;
    const uint32_t table2 = static_cast<uint32_t>((raw >> 34U) & 0x7U);
    const uint32_t table1 = static_cast<uint32_t>((raw >> 37U) & 0x7U);
    const uint32_t lookupX = flip ? y : x;

    int red = 0;
    int green = 0;
    int blue = 0;
    if (differential) {
        int baseRed = static_cast<int>((raw >> 59U) & 0x1FU);
        int baseGreen = static_cast<int>((raw >> 51U) & 0x1FU);
        int baseBlue = static_cast<int>((raw >> 43U) & 0x1FU);
        if (lookupX >= 2U) {
            baseRed += SignExtend(
                static_cast<uint32_t>((raw >> 56U) & 0x7U), 3U);
            baseGreen += SignExtend(
                static_cast<uint32_t>((raw >> 48U) & 0x7U), 3U);
            baseBlue += SignExtend(
                static_cast<uint32_t>((raw >> 40U) & 0x7U), 3U);
        }
        red = Expand5To8(static_cast<uint8_t>(baseRed & 0x1F));
        green = Expand5To8(static_cast<uint8_t>(baseGreen & 0x1F));
        blue = Expand5To8(static_cast<uint8_t>(baseBlue & 0x1F));
    } else if (lookupX < 2U) {
        red = Expand4To8(static_cast<uint8_t>((raw >> 60U) & 0x0FU));
        green = Expand4To8(static_cast<uint8_t>((raw >> 52U) & 0x0FU));
        blue = Expand4To8(static_cast<uint8_t>((raw >> 44U) & 0x0FU));
    } else {
        red = Expand4To8(static_cast<uint8_t>((raw >> 56U) & 0x0FU));
        green = Expand4To8(static_cast<uint8_t>((raw >> 48U) & 0x0FU));
        blue = Expand4To8(static_cast<uint8_t>((raw >> 40U) & 0x0FU));
    }

    const uint32_t table = lookupX < 2U ? table1 : table2;
    const uint32_t subIndex =
        static_cast<uint32_t>((raw >> texel) & 1U);
    int modifier = kEtc1ModifierTable[table][subIndex];
    if (((raw >> (16U + texel)) & 1U) != 0U) {
        modifier = -modifier;
    }
    return {ClampU8(red + modifier), ClampU8(green + modifier),
            ClampU8(blue + modifier)};
}

std::vector<uint8_t> DecodeEtc1(
    std::span<const uint8_t> bytes, uint32_t width, uint32_t height,
    bool hasAlpha) {
    const uint32_t subtileSize = hasAlpha ? 16U : 8U;
    const uint32_t tileSize = subtileSize * 4U;
    const uint32_t tilesX = std::max<uint32_t>(1U, (width + 7U) / 8U);
    std::vector<uint8_t> output(
        static_cast<size_t>(width) * height * 4U);
    for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t x = 0; x < width; ++x) {
            const uint32_t fineX = x % 8U;
            const uint32_t fineY = y % 8U;
            const uint32_t tileBase =
                ((y / 8U) * tilesX + (x / 8U)) * tileSize;
            const uint32_t subtileIndex =
                fineX / 4U + 2U * (fineY / 4U);
            const uint32_t subtileBase =
                tileBase + subtileIndex * subtileSize;
            const uint32_t localX = fineX % 4U;
            const uint32_t localY = fineY % 4U;

            uint8_t alpha = 255U;
            uint32_t etcBase = subtileBase;
            if (hasAlpha) {
                const uint64_t packedAlpha =
                    ReadU64Le(bytes, subtileBase);
                const uint32_t alphaNibble = static_cast<uint32_t>(
                    (packedAlpha >>
                     (4U * (localX * 4U + localY))) &
                    0x0FU);
                alpha = Expand4To8(static_cast<uint8_t>(alphaNibble));
                etcBase += 8U;
            }
            const auto rgb =
                SampleEtc1(ReadU64Le(bytes, etcBase), localX, localY);
            const size_t destination =
                (static_cast<size_t>(y) * width + x) * 4U;
            output[destination] = rgb[0];
            output[destination + 1U] = rgb[1];
            output[destination + 2U] = rgb[2];
            output[destination + 3U] = alpha;
        }
    }
    return output;
}

// ---- single-pass fast path ------------------------------------------------
//
// The same pixels as the reference path above (Decode), in one pass: each
// 8x8 tile is walked in its storage (Morton) order and every pixel is
// written straight to its place in the RGBA8 output, and an ETC1 block's
// colours and tables are decoded once for its 16 texels instead of once per
// texel. Taken only when the bytes hold every whole tile the texture's
// aligned size covers (then the reference path reads no byte this one does
// not and fails in no case this one passes); anything else returns nullopt
// and the reference path decodes it. Entering a level creates dozens of
// textures in one picture (fourth console run: the render thread decoded
// 36 of 61 itself in the emulator, 68 ms), mostly ETC1.

constexpr uint32_t PackRgba(uint8_t r, uint8_t g, uint8_t b, uint8_t a) noexcept {
    return static_cast<uint32_t>(r) | (static_cast<uint32_t>(g) << 8U) |
           (static_cast<uint32_t>(b) << 16U) | (static_cast<uint32_t>(a) << 24U);
}

inline uint16_t LoadU16LeFast(const uint8_t* p) noexcept {
    if constexpr (std::endian::native == std::endian::little) {
        uint16_t value = 0;
        std::memcpy(&value, p, sizeof(value));
        return value;
    } else {
        return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8U);
    }
}

inline uint32_t LoadU32LeFast(const uint8_t* p) noexcept {
    if constexpr (std::endian::native == std::endian::little) {
        uint32_t value = 0;
        std::memcpy(&value, p, sizeof(value));
        return value;
    } else {
        return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8U) |
               (static_cast<uint32_t>(p[2]) << 16U) | (static_cast<uint32_t>(p[3]) << 24U);
    }
}

inline uint64_t LoadU64LeFast(const uint8_t* p) noexcept {
    if constexpr (std::endian::native == std::endian::little) {
        uint64_t value = 0;
        std::memcpy(&value, p, sizeof(value));
        return value;
    } else {
        uint64_t value = 0;
        for (size_t index = 0; index < 8U; ++index) {
            value |= static_cast<uint64_t>(p[index]) << (index * 8U);
        }
        return value;
    }
}

inline void StoreU32Rgba(uint8_t* dst, uint32_t rgba) noexcept {
    if constexpr (std::endian::native == std::endian::little) {
        std::memcpy(dst, &rgba, sizeof(rgba));
    } else {
        dst[0] = static_cast<uint8_t>(rgba);
        dst[1] = static_cast<uint8_t>(rgba >> 8U);
        dst[2] = static_cast<uint8_t>(rgba >> 16U);
        dst[3] = static_cast<uint8_t>(rgba >> 24U);
    }
}

// Separable Morton offsets for an 8x8 tile: Morton8(x, y) == kMortonY[y] + kMortonX[x].
constexpr std::array<uint8_t, 8> kMortonRowBase{0U, 2U, 8U, 10U, 32U, 34U, 40U, 42U};

constexpr std::array<int8_t, 8> kSignExtend3{0, 1, 2, 3, -4, -3, -2, -1};

constexpr std::array<uint32_t, 16> MakeAlpha4ShiftedTable() {
    std::array<uint32_t, 16> table{};
    for (uint32_t i = 0; i < 16U; ++i) {
        table[i] = static_cast<uint32_t>((i << 4U) | i) << 24U;
    }
    return table;
}
constexpr auto kAlpha4Shifted = MakeAlpha4ShiftedTable();

constexpr std::array<uint32_t, 16> MakeL4Table() {
    std::array<uint32_t, 16> table{};
    for (uint32_t i = 0; i < 16U; ++i) {
        const uint8_t v = static_cast<uint8_t>((i << 4U) | i);
        table[i] = PackRgba(v, v, v, 255U);
    }
    return table;
}
constexpr auto kL4Table = MakeL4Table();

constexpr std::array<uint32_t, 256> MakeRgba4444HiTable() {
    std::array<uint32_t, 256> table{};
    for (uint32_t byte = 0; byte < 256U; ++byte) {
        const uint8_t r = static_cast<uint8_t>(((byte >> 4U) << 4U) | (byte >> 4U));
        const uint8_t g = static_cast<uint8_t>(((byte & 0x0FU) << 4U) | (byte & 0x0FU));
        table[byte] = static_cast<uint32_t>(r) | (static_cast<uint32_t>(g) << 8U);
    }
    return table;
}
constexpr auto kRgba4444Hi = MakeRgba4444HiTable();

constexpr std::array<uint32_t, 256> MakeRgba4444LoTable() {
    std::array<uint32_t, 256> table{};
    for (uint32_t byte = 0; byte < 256U; ++byte) {
        const uint8_t b = static_cast<uint8_t>(((byte >> 4U) << 4U) | (byte >> 4U));
        const uint8_t a = static_cast<uint8_t>(((byte & 0x0FU) << 4U) | (byte & 0x0FU));
        table[byte] = (static_cast<uint32_t>(b) << 16U) | (static_cast<uint32_t>(a) << 24U);
    }
    return table;
}
constexpr auto kRgba4444Lo = MakeRgba4444LoTable();

constexpr std::array<uint32_t, 256> MakeLa4Table() {
    std::array<uint32_t, 256> table{};
    for (uint32_t byte = 0; byte < 256U; ++byte) {
        const uint8_t l = static_cast<uint8_t>(((byte >> 4U) << 4U) | (byte >> 4U));
        const uint8_t a = static_cast<uint8_t>(((byte & 0x0FU) << 4U) | (byte & 0x0FU));
        table[byte] = PackRgba(l, l, l, a);
    }
    return table;
}
constexpr auto kLa4Table = MakeLa4Table();

constexpr std::array<uint8_t, 32> MakeExpand5Table() {
    std::array<uint8_t, 32> table{};
    for (uint32_t i = 0; i < 32U; ++i) {
        table[i] = static_cast<uint8_t>((i << 3U) | (i >> 2U));
    }
    return table;
}
constexpr auto kExpand5 = MakeExpand5Table();

constexpr std::array<uint8_t, 64> MakeExpand6Table() {
    std::array<uint8_t, 64> table{};
    for (uint32_t i = 0; i < 64U; ++i) {
        table[i] = static_cast<uint8_t>((i << 2U) | (i >> 4U));
    }
    return table;
}
constexpr auto kExpand6 = MakeExpand6Table();

// Two packed [m0,m0,m0,0, m1,m1,m1,0] modifier pairs per ETC1 table index (all
// modifiers are in [2, 183], so 8-bit unsigned saturating add/sub matches
// ClampU8(base +/- modifier) bit-for-bit).
constexpr std::array<uint64_t, 8> MakeEtc1ModPairs() {
    std::array<uint64_t, 8> table{};
    for (size_t i = 0; i < 8U; ++i) {
        const auto m0 = static_cast<uint8_t>(kEtc1ModifierTable[i][0]);
        const auto m1 = static_cast<uint8_t>(kEtc1ModifierTable[i][1]);
        const uint32_t lo = PackRgba(m0, m0, m0, 0U);
        const uint32_t hi = PackRgba(m1, m1, m1, 0U);
        table[i] = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32U);
    }
    return table;
}
constexpr auto kEtc1ModPairs = MakeEtc1ModPairs();

template <bool HasAlpha>
inline void DecodeEtc1BlockDirect(uint64_t raw, uint64_t alphas, uint8_t* dst,
                                  size_t rowStrideBytes) noexcept {
    uint8_t r0, g0, b0, r1, g1, b1;
    if (((raw >> 33U) & 1U) != 0U) {
        const uint32_t br = static_cast<uint32_t>((raw >> 59U) & 0x1FU);
        const uint32_t bg = static_cast<uint32_t>((raw >> 51U) & 0x1FU);
        const uint32_t bb = static_cast<uint32_t>((raw >> 43U) & 0x1FU);
        r0 = kExpand5[br];
        g0 = kExpand5[bg];
        b0 = kExpand5[bb];
        r1 = kExpand5[(br + static_cast<uint32_t>(kSignExtend3[(raw >> 56U) & 7U])) & 0x1FU];
        g1 = kExpand5[(bg + static_cast<uint32_t>(kSignExtend3[(raw >> 48U) & 7U])) & 0x1FU];
        b1 = kExpand5[(bb + static_cast<uint32_t>(kSignExtend3[(raw >> 40U) & 7U])) & 0x1FU];
    } else {
        const auto expand4 = [](uint32_t v) noexcept -> uint8_t {
            return static_cast<uint8_t>((v << 4U) | v);
        };
        r0 = expand4(static_cast<uint32_t>((raw >> 60U) & 0x0FU));
        g0 = expand4(static_cast<uint32_t>((raw >> 52U) & 0x0FU));
        b0 = expand4(static_cast<uint32_t>((raw >> 44U) & 0x0FU));
        r1 = expand4(static_cast<uint32_t>((raw >> 56U) & 0x0FU));
        g1 = expand4(static_cast<uint32_t>((raw >> 48U) & 0x0FU));
        b1 = expand4(static_cast<uint32_t>((raw >> 40U) & 0x0FU));
    }

    const uint32_t t0 = static_cast<uint32_t>((raw >> 37U) & 7U);
    const uint32_t t1 = static_cast<uint32_t>((raw >> 34U) & 7U);
    constexpr uint8_t kAlphaBase = HasAlpha ? 0U : 255U;

    // pal[0..1] = half0 (+m0, +m1), pal[2..3] = half1 (+m0, +m1),
    // pal[4..5] = half0 (-m0, -m1), pal[6..7] = half1 (-m0, -m1).
    alignas(16) uint32_t pal[8];
#if defined(SM3DL_TEXTURE_DECODE_NEON)
    if constexpr (std::endian::native == std::endian::little) {
        const uint32_t c0 = PackRgba(r0, g0, b0, kAlphaBase);
        const uint32_t c1 = PackRgba(r1, g1, b1, kAlphaBase);
        const uint64_t bp0 = static_cast<uint64_t>(c0) | (static_cast<uint64_t>(c0) << 32U);
        const uint64_t bp1 = static_cast<uint64_t>(c1) | (static_cast<uint64_t>(c1) << 32U);
        const uint8x16_t vBase =
            vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(bp0), vcreate_u64(bp1)));
        const uint8x16_t vMod = vreinterpretq_u8_u64(
            vcombine_u64(vcreate_u64(kEtc1ModPairs[t0]), vcreate_u64(kEtc1ModPairs[t1])));
        vst1q_u32(pal, vreinterpretq_u32_u8(vqaddq_u8(vBase, vMod)));
        vst1q_u32(pal + 4, vreinterpretq_u32_u8(vqsubq_u8(vBase, vMod)));
    } else
#elif defined(SM3DL_TEXTURE_DECODE_SSE2)
    if constexpr (std::endian::native == std::endian::little) {
        const uint32_t c0 = PackRgba(r0, g0, b0, kAlphaBase);
        const uint32_t c1 = PackRgba(r1, g1, b1, kAlphaBase);
        const uint64_t bp0 = static_cast<uint64_t>(c0) | (static_cast<uint64_t>(c0) << 32U);
        const uint64_t bp1 = static_cast<uint64_t>(c1) | (static_cast<uint64_t>(c1) << 32U);
        const __m128i vBase =
            _mm_set_epi64x(static_cast<long long>(bp1), static_cast<long long>(bp0));
        const __m128i vMod = _mm_set_epi64x(static_cast<long long>(kEtc1ModPairs[t1]),
                                            static_cast<long long>(kEtc1ModPairs[t0]));
        _mm_store_si128(reinterpret_cast<__m128i*>(pal), _mm_adds_epu8(vBase, vMod));
        _mm_store_si128(reinterpret_cast<__m128i*>(pal + 4), _mm_subs_epu8(vBase, vMod));
    } else
#endif
    {
        const auto fillHalf = [](uint8_t r, uint8_t g, uint8_t b, uint32_t table, uint32_t* posOut,
                                 uint32_t* negOut) noexcept {
            const int m0 = kEtc1ModifierTable[table][0];
            const int m1 = kEtc1ModifierTable[table][1];
            posOut[0] = PackRgba(ClampU8(r + m0), ClampU8(g + m0), ClampU8(b + m0), kAlphaBase);
            posOut[1] = PackRgba(ClampU8(r + m1), ClampU8(g + m1), ClampU8(b + m1), kAlphaBase);
            negOut[0] = PackRgba(ClampU8(r - m0), ClampU8(g - m0), ClampU8(b - m0), kAlphaBase);
            negOut[1] = PackRgba(ClampU8(r - m1), ClampU8(g - m1), ClampU8(b - m1), kAlphaBase);
        };
        fillHalf(r0, g0, b0, t0, pal, pal + 4);
        fillHalf(r1, g1, b1, t1, pal + 2, pal + 6);
    }

    const uint32_t lsb = static_cast<uint32_t>(raw & 0xFFFFU);
    const uint32_t msb = static_cast<uint32_t>((raw >> 16U) & 0xFFFFU);
    const uint32_t* const p0 = pal;
    const uint32_t* const p1 = pal + 2;

    const auto writeRow = [&](uint8_t* row, uint32_t ly, const uint32_t* leftPal,
                              const uint32_t* rightPal) noexcept {
        const uint32_t l = lsb >> ly;
        const uint32_t m = (msb >> ly) << 2U;
        uint32_t px0 = leftPal[(m & 4U) | (l & 1U)];
        uint32_t px1 = leftPal[((m >> 4U) & 4U) | ((l >> 4U) & 1U)];
        uint32_t px2 = rightPal[((m >> 8U) & 4U) | ((l >> 8U) & 1U)];
        uint32_t px3 = rightPal[((m >> 12U) & 4U) | ((l >> 12U) & 1U)];
        if constexpr (HasAlpha) {
            const uint64_t a = alphas >> (4U * ly);
            px0 |= kAlpha4Shifted[a & 0x0FU];
            px1 |= kAlpha4Shifted[(a >> 16U) & 0x0FU];
            px2 |= kAlpha4Shifted[(a >> 32U) & 0x0FU];
            px3 |= kAlpha4Shifted[(a >> 48U) & 0x0FU];
        }
        StoreU32Rgba(row, px0);
        StoreU32Rgba(row + 4U, px1);
        StoreU32Rgba(row + 8U, px2);
        StoreU32Rgba(row + 12U, px3);
    };

    if (((raw >> 32U) & 1U) != 0U) {
        writeRow(dst, 0U, p0, p0);
        writeRow(dst + rowStrideBytes, 1U, p0, p0);
        writeRow(dst + rowStrideBytes * 2U, 2U, p1, p1);
        writeRow(dst + rowStrideBytes * 3U, 3U, p1, p1);
    } else {
        writeRow(dst, 0U, p0, p1);
        writeRow(dst + rowStrideBytes, 1U, p0, p1);
        writeRow(dst + rowStrideBytes * 2U, 2U, p0, p1);
        writeRow(dst + rowStrideBytes * 3U, 3U, p0, p1);
    }
}

template <bool HasAlpha>
void DecodeEtc1TilesFast(const uint8_t* __restrict in, uint8_t* __restrict out,
                         uint32_t tilesX, uint32_t tilesY, uint32_t width) noexcept {
    constexpr size_t kBlockBytes = HasAlpha ? 16U : 8U;
    const size_t rowStride = static_cast<size_t>(width) * 4U;
    const uint8_t* block = in;
    for (uint32_t ty = 0; ty < tilesY; ++ty) {
        uint8_t* const tileRowTop = out + static_cast<size_t>(ty) * 8U * rowStride;
        uint8_t* const tileRowBot = tileRowTop + 4U * rowStride;
        for (uint32_t tx = 0; tx < tilesX; ++tx) {
            const size_t xOff = static_cast<size_t>(tx) * 32U;
            uint8_t* const dst0 = tileRowTop + xOff;
            uint8_t* const dst1 = dst0 + 16U;
            uint8_t* const dst2 = tileRowBot + xOff;
            uint8_t* const dst3 = dst2 + 16U;
            if constexpr (HasAlpha) {
                DecodeEtc1BlockDirect<true>(LoadU64LeFast(block + 8U), LoadU64LeFast(block), dst0, rowStride);
                block += kBlockBytes;
                DecodeEtc1BlockDirect<true>(LoadU64LeFast(block + 8U), LoadU64LeFast(block), dst1, rowStride);
                block += kBlockBytes;
                DecodeEtc1BlockDirect<true>(LoadU64LeFast(block + 8U), LoadU64LeFast(block), dst2, rowStride);
                block += kBlockBytes;
                DecodeEtc1BlockDirect<true>(LoadU64LeFast(block + 8U), LoadU64LeFast(block), dst3, rowStride);
                block += kBlockBytes;
            } else {
                DecodeEtc1BlockDirect<false>(LoadU64LeFast(block), 0U, dst0, rowStride);
                block += kBlockBytes;
                DecodeEtc1BlockDirect<false>(LoadU64LeFast(block), 0U, dst1, rowStride);
                block += kBlockBytes;
                DecodeEtc1BlockDirect<false>(LoadU64LeFast(block), 0U, dst2, rowStride);
                block += kBlockBytes;
                DecodeEtc1BlockDirect<false>(LoadU64LeFast(block), 0U, dst3, rowStride);
                block += kBlockBytes;
            }
        }
    }
}

template <size_t Bpp, typename PixelFn>
void DecodeMortonTilesFast(const uint8_t* __restrict in, uint8_t* __restrict out,
                           uint32_t tilesX, uint32_t tilesY, uint32_t width,
                           PixelFn&& decodePixel) noexcept {
    const size_t rowStride = static_cast<size_t>(width) * 4U;
    const uint8_t* tile = in;
    for (uint32_t ty = 0; ty < tilesY; ++ty) {
        uint8_t* const tileRow = out + static_cast<size_t>(ty) * 8U * rowStride;
        for (uint32_t tx = 0; tx < tilesX; ++tx) {
            uint8_t* row = tileRow + static_cast<size_t>(tx) * 32U;
            for (uint32_t y = 0; y < 8U; ++y) {
                const uint32_t base = kMortonRowBase[y];
                StoreU32Rgba(row, decodePixel(tile + base * Bpp));
                StoreU32Rgba(row + 4U, decodePixel(tile + (base + 1U) * Bpp));
                StoreU32Rgba(row + 8U, decodePixel(tile + (base + 4U) * Bpp));
                StoreU32Rgba(row + 12U, decodePixel(tile + (base + 5U) * Bpp));
                StoreU32Rgba(row + 16U, decodePixel(tile + (base + 16U) * Bpp));
                StoreU32Rgba(row + 20U, decodePixel(tile + (base + 17U) * Bpp));
                StoreU32Rgba(row + 24U, decodePixel(tile + (base + 20U) * Bpp));
                StoreU32Rgba(row + 28U, decodePixel(tile + (base + 21U) * Bpp));
                row += rowStride;
            }
            tile += 64U * Bpp;
        }
    }
}

template <bool AlphaOnly>
void DecodeMorton4BppTilesFast(const uint8_t* __restrict in, uint8_t* __restrict out,
                               uint32_t tilesX, uint32_t tilesY, uint32_t width) noexcept {
    const size_t rowStride = static_cast<size_t>(width) * 4U;
    const auto& lut = AlphaOnly ? kAlpha4Shifted : kL4Table;
    const uint8_t* tile = in;
    for (uint32_t ty = 0; ty < tilesY; ++ty) {
        uint8_t* const tileRow = out + static_cast<size_t>(ty) * 8U * rowStride;
        for (uint32_t tx = 0; tx < tilesX; ++tx) {
            uint8_t* row = tileRow + static_cast<size_t>(tx) * 32U;
            for (uint32_t y = 0; y < 8U; ++y) {
                const uint32_t b = kMortonRowBase[y] >> 1U;
                const uint8_t p0 = tile[b];
                const uint8_t p1 = tile[b + 2U];
                const uint8_t p2 = tile[b + 8U];
                const uint8_t p3 = tile[b + 10U];
                StoreU32Rgba(row, lut[p0 & 0x0FU]);
                StoreU32Rgba(row + 4U, lut[p0 >> 4U]);
                StoreU32Rgba(row + 8U, lut[p1 & 0x0FU]);
                StoreU32Rgba(row + 12U, lut[p1 >> 4U]);
                StoreU32Rgba(row + 16U, lut[p2 & 0x0FU]);
                StoreU32Rgba(row + 20U, lut[p2 >> 4U]);
                StoreU32Rgba(row + 24U, lut[p3 & 0x0FU]);
                StoreU32Rgba(row + 28U, lut[p3 >> 4U]);
                row += rowStride;
            }
            tile += 32U;
        }
    }
}

bool DecodeFastInto(uint8_t nativeFormat, uint32_t width, uint32_t height,
                    std::span<const uint8_t> bytes, std::vector<uint8_t>& output) {
    if (width == 0U || height == 0U || (width % 8U) != 0U || (height % 8U) != 0U) return false;
    const uint32_t tilesX = width / 8U;
    const uint32_t tilesY = height / 8U;
    const size_t tiles = static_cast<size_t>(tilesX) * tilesY;
    const uint8_t* const in = bytes.data();

    if (nativeFormat == 12U) {
        if (bytes.size() < tiles * 32U) return false;
        output.resize(static_cast<size_t>(width) * height * 4U);
        DecodeEtc1TilesFast<false>(in, output.data(), tilesX, tilesY, width);
        return true;
    }
    if (nativeFormat == 13U) {
        if (bytes.size() < tiles * 64U) return false;
        output.resize(static_cast<size_t>(width) * height * 4U);
        DecodeEtc1TilesFast<true>(in, output.data(), tilesX, tilesY, width);
        return true;
    }
    if (nativeFormat == 10U) {
        if (bytes.size() < tiles * 32U) return false;
        output.resize(static_cast<size_t>(width) * height * 4U);
        DecodeMorton4BppTilesFast<false>(in, output.data(), tilesX, tilesY, width);
        return true;
    }
    if (nativeFormat == 11U) {
        if (bytes.size() < tiles * 32U) return false;
        output.resize(static_cast<size_t>(width) * height * 4U);
        DecodeMorton4BppTilesFast<true>(in, output.data(), tilesX, tilesY, width);
        return true;
    }

    constexpr std::array<uint8_t, 10> kBytesPerPixel{4U, 3U, 2U, 2U, 2U, 2U, 2U, 1U, 1U, 1U};
    if (nativeFormat >= kBytesPerPixel.size()) return false;
    const size_t bpp = kBytesPerPixel[nativeFormat];
    if (bytes.size() < tiles * 64U * bpp) return false;
    output.resize(static_cast<size_t>(width) * height * 4U);
    uint8_t* const out = output.data();

    switch (nativeFormat) {
        case 0U:
            DecodeMortonTilesFast<4U>(in, out, tilesX, tilesY, width, [](const uint8_t* s) noexcept {
                const uint32_t abgr = LoadU32LeFast(s);
                return ((abgr & 0x000000FFU) << 24U) | ((abgr & 0x0000FF00U) << 8U) |
                       ((abgr & 0x00FF0000U) >> 8U) | ((abgr & 0xFF000000U) >> 24U);
            });
            return true;
        case 1U:
            DecodeMortonTilesFast<3U>(in, out, tilesX, tilesY, width, [](const uint8_t* s) noexcept {
                return PackRgba(s[2], s[1], s[0], 255U);
            });
            return true;
        case 2U:
            DecodeMortonTilesFast<2U>(in, out, tilesX, tilesY, width, [](const uint8_t* s) noexcept {
                const uint16_t v = LoadU16LeFast(s);
                return PackRgba(kExpand5[(v >> 11U) & 0x1FU], kExpand5[(v >> 6U) & 0x1FU],
                                kExpand5[(v >> 1U) & 0x1FU], (v & 1U) != 0U ? 255U : 0U);
            });
            return true;
        case 3U:
            DecodeMortonTilesFast<2U>(in, out, tilesX, tilesY, width, [](const uint8_t* s) noexcept {
                const uint16_t v = LoadU16LeFast(s);
                return PackRgba(kExpand5[(v >> 11U) & 0x1FU], kExpand6[(v >> 5U) & 0x3FU],
                                kExpand5[v & 0x1FU], 255U);
            });
            return true;
        case 4U:
            DecodeMortonTilesFast<2U>(in, out, tilesX, tilesY, width, [](const uint8_t* s) noexcept {
                return kRgba4444Hi[s[1]] | kRgba4444Lo[s[0]];
            });
            return true;
        case 5U:
            DecodeMortonTilesFast<2U>(in, out, tilesX, tilesY, width, [](const uint8_t* s) noexcept {
                return static_cast<uint32_t>(s[1]) * 0x00010101U | (static_cast<uint32_t>(s[0]) << 24U);
            });
            return true;
        case 6U:
            DecodeMortonTilesFast<2U>(in, out, tilesX, tilesY, width, [](const uint8_t* s) noexcept {
                return PackRgba(s[1], s[0], 0U, 255U);
            });
            return true;
        case 7U:
            DecodeMortonTilesFast<1U>(in, out, tilesX, tilesY, width, [](const uint8_t* s) noexcept {
                return static_cast<uint32_t>(s[0]) * 0x00010101U | 0xFF000000U;
            });
            return true;
        case 8U:
            DecodeMortonTilesFast<1U>(in, out, tilesX, tilesY, width, [](const uint8_t* s) noexcept {
                return static_cast<uint32_t>(s[0]) << 24U;
            });
            return true;
        case 9U:
            DecodeMortonTilesFast<1U>(in, out, tilesX, tilesY, width, [](const uint8_t* s) noexcept {
                return kLa4Table[s[0]];
            });
            return true;
        default:
            return false;
    }
}

// config/texture_decode_fast (desktop SM3DL_TEXTURE_DECODE_FAST): on
// unless it starts with 0 (the reference path for every texture then).
bool FastDecodeEnabled() {
    static const bool enabled = [] {
#if defined(__SWITCH__)
        const std::string fastPath = Fast::Deko3d::SwitchPath("config/texture_decode_fast");
        if (std::FILE* file = std::fopen(fastPath.c_str(), "rb")) {
            const int first = std::fgetc(file);
            std::fclose(file);
            return first != '0';
        }
        return true;
#else
        const char* value = std::getenv("SM3DL_TEXTURE_DECODE_FAST");
        return value == nullptr || value[0] != '0';
#endif
    }();
    return enabled;
}

std::vector<uint8_t> Decode(
    uint8_t nativeFormat, uint16_t width, uint16_t height,
    std::span<const uint8_t> bytes) {
    const uint32_t pixelCount = static_cast<uint32_t>(width) * height;
    if (width == 0U || height == 0U) {
        return {};
    }
    if (nativeFormat == 12U) {
        return DecodeEtc1(bytes, width, height, false);
    }
    if (nativeFormat == 13U) {
        return DecodeEtc1(bytes, width, height, true);
    }
    if (nativeFormat == 10U) {
        const auto detiled = Detile4Bpp(bytes, width, height);
        return DecodeL4(detiled, pixelCount);
    }
    if (nativeFormat == 11U) {
        const auto detiled = Detile4Bpp(bytes, width, height);
        std::vector<uint8_t> output;
        output.reserve(static_cast<size_t>(pixelCount) * 4U);
        for (const uint8_t value : detiled) {
            PushRgba(output, 0U, 0U, 0U,
                     Expand4To8(value & 0x0FU));
        }
        return output;
    }

    constexpr std::array<uint8_t, 10> kBytesPerPixel{
        4U, 3U, 2U, 2U, 2U, 2U, 2U, 1U, 1U, 1U};
    if (nativeFormat >= kBytesPerPixel.size()) {
        throw std::runtime_error(
            "unsupported native PICA texture format");
    }
    const auto detiled = Detile(
        bytes, width, height, kBytesPerPixel[nativeFormat]);
    switch (nativeFormat) {
        case 0U: {
            std::vector<uint8_t> output;
            output.reserve(static_cast<size_t>(pixelCount) * 4U);
            for (uint32_t pixel = 0; pixel < pixelCount; ++pixel) {
                const size_t offset = static_cast<size_t>(pixel) * 4U;
                PushRgba(output, detiled[offset + 3U],
                         detiled[offset + 2U],
                         detiled[offset + 1U], detiled[offset]);
            }
            return output;
        }
        case 1U: {
            std::vector<uint8_t> output;
            output.reserve(static_cast<size_t>(pixelCount) * 4U);
            for (uint32_t pixel = 0; pixel < pixelCount; ++pixel) {
                const size_t offset = static_cast<size_t>(pixel) * 3U;
                PushRgba(output, detiled[offset + 2U],
                         detiled[offset + 1U], detiled[offset], 255U);
            }
            return output;
        }
        case 2U: {
            std::vector<uint8_t> output;
            output.reserve(static_cast<size_t>(pixelCount) * 4U);
            for (uint32_t pixel = 0; pixel < pixelCount; ++pixel) {
                const uint16_t value = ReadU16Le(detiled, pixel * 2U);
                PushRgba(output,
                         Expand5To8((value >> 11U) & 0x1FU),
                         Expand5To8((value >> 6U) & 0x1FU),
                         Expand5To8((value >> 1U) & 0x1FU),
                         (value & 1U) != 0U ? 255U : 0U);
            }
            return output;
        }
        case 3U:
            return DecodeRgb565(detiled, pixelCount);
        case 4U:
            return DecodeRgba4444(detiled, pixelCount);
        case 5U:
            return DecodeLa8(detiled, pixelCount);
        case 6U: {
            std::vector<uint8_t> output;
            output.reserve(static_cast<size_t>(pixelCount) * 4U);
            for (uint32_t pixel = 0; pixel < pixelCount; ++pixel) {
                const size_t offset = static_cast<size_t>(pixel) * 2U;
                PushRgba(output, detiled[offset + 1U],
                         detiled[offset], 0U, 255U);
            }
            return output;
        }
        case 7U:
            return DecodeL8(detiled, pixelCount);
        case 8U: {
            std::vector<uint8_t> output;
            output.reserve(static_cast<size_t>(pixelCount) * 4U);
            for (const uint8_t alpha : detiled) {
                PushRgba(output, 0U, 0U, 0U, alpha);
            }
            return output;
        }
        case 9U:
            return DecodeLa4(detiled, pixelCount);
        default:
            throw std::runtime_error(
                "unsupported native PICA texture format");
    }
}

} // namespace

namespace {
bool DecodeChecked(
    uint8_t nativeFormat, uint16_t width, uint16_t height,
    std::span<const uint8_t> nativeBytes, std::vector<uint8_t>& rgba8,
    std::string* error, bool allowFast) {
    try {
        if (allowFast && FastDecodeEnabled()) {
            if (DecodeFastInto(nativeFormat, width, height, nativeBytes, rgba8)) {
                return true;
            }
        }
        rgba8.clear();
        rgba8 = Decode(nativeFormat, width, height, nativeBytes);
        if (rgba8.size() !=
            static_cast<size_t>(width) * height * 4U) {
            if (error != nullptr) {
                *error =
                    "native PICA texture did not decode to RGBA8";
            }
            rgba8.clear();
            return false;
        }
        return true;
    } catch (const std::exception& exception) {
        if (error != nullptr) {
            *error = exception.what();
        }
        rgba8.clear();
        return false;
    }
}
} // namespace

bool DecodePicaTextureRgba8(
    uint8_t nativeFormat, uint16_t width, uint16_t height,
    std::span<const uint8_t> nativeBytes, std::vector<uint8_t>& rgba8,
    std::string* error) {
    return DecodeChecked(nativeFormat, width, height, nativeBytes, rgba8, error, true);
}

bool DecodePicaTextureRgba8Reference(
    uint8_t nativeFormat, uint16_t width, uint16_t height,
    std::span<const uint8_t> nativeBytes, std::vector<uint8_t>& rgba8,
    std::string* error) {
    return DecodeChecked(nativeFormat, width, height, nativeBytes, rgba8, error, false);
}

namespace {

template <bool HasAlpha>
void DecodeEtc1SubRectFast(const uint8_t* __restrict in, uint8_t* __restrict out,
                           uint32_t fullTilesX, uint32_t tx0, uint32_t ty0,
                           uint32_t tw, uint32_t th, uint32_t rectWidth) noexcept {
    constexpr size_t kSubBlockBytes = HasAlpha ? 16U : 8U;
    constexpr size_t kTileBytes = kSubBlockBytes * 4U;
    const size_t rowStride = static_cast<size_t>(rectWidth) * 4U;
    for (uint32_t dy = 0U; dy < th; ++dy) {
        const uint8_t* const rowIn =
            in + (static_cast<size_t>(ty0 + dy) * fullTilesX + tx0) * kTileBytes;
        uint8_t* const tileRowTop = out + static_cast<size_t>(dy) * 8U * rowStride;
        uint8_t* const tileRowBot = tileRowTop + 4U * rowStride;
        for (uint32_t dx = 0U; dx < tw; ++dx) {
            const uint8_t* block = rowIn + static_cast<size_t>(dx) * kTileBytes;
            const size_t xOff = static_cast<size_t>(dx) * 32U;
            uint8_t* const dst0 = tileRowTop + xOff;
            uint8_t* const dst1 = dst0 + 16U;
            uint8_t* const dst2 = tileRowBot + xOff;
            uint8_t* const dst3 = dst2 + 16U;
            if constexpr (HasAlpha) {
                DecodeEtc1BlockDirect<true>(LoadU64LeFast(block + 8U), LoadU64LeFast(block), dst0, rowStride);
                block += kSubBlockBytes;
                DecodeEtc1BlockDirect<true>(LoadU64LeFast(block + 8U), LoadU64LeFast(block), dst1, rowStride);
                block += kSubBlockBytes;
                DecodeEtc1BlockDirect<true>(LoadU64LeFast(block + 8U), LoadU64LeFast(block), dst2, rowStride);
                block += kSubBlockBytes;
                DecodeEtc1BlockDirect<true>(LoadU64LeFast(block + 8U), LoadU64LeFast(block), dst3, rowStride);
            } else {
                DecodeEtc1BlockDirect<false>(LoadU64LeFast(block), 0U, dst0, rowStride);
                block += kSubBlockBytes;
                DecodeEtc1BlockDirect<false>(LoadU64LeFast(block), 0U, dst1, rowStride);
                block += kSubBlockBytes;
                DecodeEtc1BlockDirect<false>(LoadU64LeFast(block), 0U, dst2, rowStride);
                block += kSubBlockBytes;
                DecodeEtc1BlockDirect<false>(LoadU64LeFast(block), 0U, dst3, rowStride);
            }
        }
    }
}

template <size_t Bpp, typename PixelFn>
void DecodeMortonSubRectFast(const uint8_t* __restrict in, uint8_t* __restrict out,
                             uint32_t fullTilesX, uint32_t tx0, uint32_t ty0,
                             uint32_t tw, uint32_t th, uint32_t rectWidth,
                             PixelFn&& decodePixel) noexcept {
    constexpr size_t kTileBytes = 64U * Bpp;
    const size_t rowStride = static_cast<size_t>(rectWidth) * 4U;
    for (uint32_t dy = 0U; dy < th; ++dy) {
        const uint8_t* const rowIn =
            in + (static_cast<size_t>(ty0 + dy) * fullTilesX + tx0) * kTileBytes;
        uint8_t* const tileRow = out + static_cast<size_t>(dy) * 8U * rowStride;
        for (uint32_t dx = 0U; dx < tw; ++dx) {
            const uint8_t* const tile = rowIn + static_cast<size_t>(dx) * kTileBytes;
            uint8_t* row = tileRow + static_cast<size_t>(dx) * 32U;
            for (uint32_t y = 0U; y < 8U; ++y) {
                const uint32_t base = kMortonRowBase[y];
                StoreU32Rgba(row, decodePixel(tile + base * Bpp));
                StoreU32Rgba(row + 4U, decodePixel(tile + (base + 1U) * Bpp));
                StoreU32Rgba(row + 8U, decodePixel(tile + (base + 4U) * Bpp));
                StoreU32Rgba(row + 12U, decodePixel(tile + (base + 5U) * Bpp));
                StoreU32Rgba(row + 16U, decodePixel(tile + (base + 16U) * Bpp));
                StoreU32Rgba(row + 20U, decodePixel(tile + (base + 17U) * Bpp));
                StoreU32Rgba(row + 24U, decodePixel(tile + (base + 20U) * Bpp));
                StoreU32Rgba(row + 28U, decodePixel(tile + (base + 21U) * Bpp));
                row += rowStride;
            }
        }
    }
}

} // namespace

bool DecodePicaTextureSubRectRgba8(
    uint8_t nativeFormat, uint16_t fullWidth, uint16_t fullHeight,
    std::span<const uint8_t> nativeBytes, uint32_t rectX, uint32_t rectY,
    uint32_t rectW, uint32_t rectH, uint8_t* outRgba8,
    size_t outRgba8Bytes) noexcept {
    if (outRgba8 == nullptr || fullWidth == 0U || fullHeight == 0U || rectW == 0U || rectH == 0U ||
        (fullWidth % 8U) != 0U || (fullHeight % 8U) != 0U ||
        (rectX % 8U) != 0U || (rectY % 8U) != 0U || (rectW % 8U) != 0U || (rectH % 8U) != 0U ||
        rectX + rectW > fullWidth || rectY + rectH > fullHeight) {
        return false;
    }
    const uint64_t requiredOut = static_cast<uint64_t>(rectW) * static_cast<uint64_t>(rectH) * 4ULL;
    if (outRgba8Bytes < requiredOut) {
        return false;
    }
    const uint32_t fullTilesX = fullWidth / 8U;
    const uint32_t fullTilesY = fullHeight / 8U;
    const size_t fullTiles = static_cast<size_t>(fullTilesX) * fullTilesY;
    const uint32_t tx0 = rectX / 8U;
    const uint32_t ty0 = rectY / 8U;
    const uint32_t tw = rectW / 8U;
    const uint32_t th = rectH / 8U;
    const uint8_t* const in = nativeBytes.data();

    switch (nativeFormat) {
        case 12U:
            if (nativeBytes.size() < fullTiles * 32U) return false;
            DecodeEtc1SubRectFast<false>(in, outRgba8, fullTilesX, tx0, ty0, tw, th, rectW);
            return true;
        case 13U:
            if (nativeBytes.size() < fullTiles * 64U) return false;
            DecodeEtc1SubRectFast<true>(in, outRgba8, fullTilesX, tx0, ty0, tw, th, rectW);
            return true;
        case 0U:
            if (nativeBytes.size() < fullTiles * 256U) return false;
            DecodeMortonSubRectFast<4U>(in, outRgba8, fullTilesX, tx0, ty0, tw, th, rectW,
                                        [](const uint8_t* s) noexcept {
                                            const uint32_t abgr = LoadU32LeFast(s);
                                            return ((abgr & 0x000000FFU) << 24U) | ((abgr & 0x0000FF00U) << 8U) |
                                                   ((abgr & 0x00FF0000U) >> 8U) | ((abgr & 0xFF000000U) >> 24U);
                                        });
            return true;
        case 2U:
            if (nativeBytes.size() < fullTiles * 128U) return false;
            DecodeMortonSubRectFast<2U>(in, outRgba8, fullTilesX, tx0, ty0, tw, th, rectW,
                                        [](const uint8_t* s) noexcept {
                                            const uint16_t v = LoadU16LeFast(s);
                                            return PackRgba(kExpand5[(v >> 11U) & 0x1FU],
                                                            kExpand5[(v >> 6U) & 0x1FU],
                                                            kExpand5[(v >> 1U) & 0x1FU],
                                                            (v & 1U) != 0U ? 255U : 0U);
                                        });
            return true;
        case 3U:
            if (nativeBytes.size() < fullTiles * 128U) return false;
            DecodeMortonSubRectFast<2U>(in, outRgba8, fullTilesX, tx0, ty0, tw, th, rectW,
                                        [](const uint8_t* s) noexcept {
                                            const uint16_t v = LoadU16LeFast(s);
                                            return PackRgba(kExpand5[(v >> 11U) & 0x1FU],
                                                            kExpand6[(v >> 5U) & 0x3FU],
                                                            kExpand5[v & 0x1FU], 255U);
                                        });
            return true;
        case 4U:
            if (nativeBytes.size() < fullTiles * 128U) return false;
            DecodeMortonSubRectFast<2U>(in, outRgba8, fullTilesX, tx0, ty0, tw, th, rectW,
                                        [](const uint8_t* s) noexcept {
                                            return kRgba4444Hi[s[1]] | kRgba4444Lo[s[0]];
                                        });
            return true;
        default:
            return false;
    }
}

} // namespace Sm3dl::Renderer
