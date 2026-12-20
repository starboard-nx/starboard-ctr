#include "ctr_layout_image.h"

#include <algorithm>
#include <array>
#include <cstddef>

namespace Sm3dlNativeGame {
namespace {

constexpr size_t kFooterSize = 0x28U;
constexpr uint32_t kMaxDimension = 1024U;

enum Format : uint8_t {
    kL8 = 0,
    kA8 = 1,
    kLa4 = 2,
    kLa8 = 3,
    kHilo8 = 4,
    kRgb565 = 5,
    kRgb8 = 6,
    kRgb5A1 = 7,
    kRgba4 = 8,
    kRgba8 = 9,
    kEtc1 = 10,
    kEtc1A4 = 11,
    kL4 = 12,
    kA4 = 13,
    kL4Alt = 18,
    kA4Alt = 19,
};

struct Rgba {
    uint8_t R = 0U;
    uint8_t G = 0U;
    uint8_t B = 0U;
    uint8_t A = 0U;
};

// Bits one stored pixel takes; 0 for an unknown format.
[[nodiscard]] constexpr uint32_t BitsPerPixel(uint8_t format) noexcept {
    switch (format) {
    case kL8:
    case kA8:
    case kLa4:
    case kEtc1A4:
        return 8U;
    case kLa8:
    case kHilo8:
    case kRgb565:
    case kRgb5A1:
    case kRgba4:
        return 16U;
    case kRgb8:
        return 24U;
    case kRgba8:
        return 32U;
    case kEtc1:
    case kL4:
    case kA4:
    case kL4Alt:
    case kA4Alt:
        return 4U;
    default:
        return 0U;
    }
}

[[nodiscard]] constexpr uint32_t StoredExtent(uint32_t pixels) noexcept {
    uint32_t extent = 8U;
    while (extent < pixels) {
        extent *= 2U;
    }
    return extent;
}

// Pixel i of an 8 x 8 tile sits at (x, y): the bits of i interleaved.
[[nodiscard]] constexpr uint32_t MortonX(uint32_t i) noexcept {
    return (i & 1U) | ((i >> 1U) & 2U) | ((i >> 2U) & 4U);
}
[[nodiscard]] constexpr uint32_t MortonY(uint32_t i) noexcept {
    return ((i >> 1U) & 1U) | ((i >> 2U) & 2U) | ((i >> 3U) & 4U);
}

[[nodiscard]] constexpr uint8_t Expand4(uint32_t v) noexcept {
    return static_cast<uint8_t>((v & 0xFU) * 17U);
}
[[nodiscard]] constexpr uint8_t Expand5(uint32_t v) noexcept {
    v &= 0x1FU;
    return static_cast<uint8_t>((v << 3U) | (v >> 2U));
}
[[nodiscard]] constexpr uint8_t Expand6(uint32_t v) noexcept {
    v &= 0x3FU;
    return static_cast<uint8_t>((v << 2U) | (v >> 4U));
}

[[nodiscard]] uint64_t ReadLe64(const uint8_t* p) noexcept {
    uint64_t v = 0U;
    for (int i = 7; i >= 0; --i) {
        v = (v << 8U) | p[i];
    }
    return v;
}

[[nodiscard]] constexpr uint8_t ClampByte(int v) noexcept {
    return static_cast<uint8_t>(v < 0 ? 0 : (v > 255 ? 255 : v));
}

// One 4 x 4 ETC1 block into out[y * 4 + x] (alpha left untouched).
void DecodeEtc1Block(uint64_t block, std::array<Rgba, 16>& out) noexcept {
    static constexpr int kModifiers[8][2] = {{2, 8},   {5, 17},  {9, 29},   {13, 42},
                                             {18, 60}, {24, 80}, {33, 106}, {47, 183}};
    const bool differential = ((block >> 33U) & 1U) != 0U;
    const bool flip = ((block >> 32U) & 1U) != 0U;
    int base[2][3] = {};
    if (differential) {
        const auto delta = [](uint32_t d) { return (d & 4U) != 0U ? static_cast<int>(d) - 8 : static_cast<int>(d); };
        const int r = static_cast<int>((block >> 59U) & 31U);
        const int g = static_cast<int>((block >> 51U) & 31U);
        const int b = static_cast<int>((block >> 43U) & 31U);
        const int r2 = (r + delta(static_cast<uint32_t>((block >> 56U) & 7U))) & 31;
        const int g2 = (g + delta(static_cast<uint32_t>((block >> 48U) & 7U))) & 31;
        const int b2 = (b + delta(static_cast<uint32_t>((block >> 40U) & 7U))) & 31;
        base[0][0] = Expand5(static_cast<uint32_t>(r));
        base[0][1] = Expand5(static_cast<uint32_t>(g));
        base[0][2] = Expand5(static_cast<uint32_t>(b));
        base[1][0] = Expand5(static_cast<uint32_t>(r2));
        base[1][1] = Expand5(static_cast<uint32_t>(g2));
        base[1][2] = Expand5(static_cast<uint32_t>(b2));
    } else {
        base[0][0] = Expand4(static_cast<uint32_t>(block >> 60U));
        base[1][0] = Expand4(static_cast<uint32_t>(block >> 56U));
        base[0][1] = Expand4(static_cast<uint32_t>(block >> 52U));
        base[1][1] = Expand4(static_cast<uint32_t>(block >> 48U));
        base[0][2] = Expand4(static_cast<uint32_t>(block >> 44U));
        base[1][2] = Expand4(static_cast<uint32_t>(block >> 40U));
    }
    const uint32_t table[2] = {static_cast<uint32_t>((block >> 37U) & 7U), static_cast<uint32_t>((block >> 34U) & 7U)};
    for (uint32_t i = 0U; i < 16U; ++i) {
        const uint32_t x = i >> 2U;
        const uint32_t y = i & 3U;
        const uint32_t half = flip ? (y >= 2U ? 1U : 0U) : (x >= 2U ? 1U : 0U);
        int modifier = kModifiers[table[half]][(block >> i) & 1U];
        if (((block >> (16U + i)) & 1U) != 0U) {
            modifier = -modifier;
        }
        Rgba& pixel = out[y * 4U + x];
        pixel.R = ClampByte(base[half][0] + modifier);
        pixel.G = ClampByte(base[half][1] + modifier);
        pixel.B = ClampByte(base[half][2] + modifier);
    }
}

// Maps FLIM format byte to the corresponding PICA200 texture format (0..13),
// or 0xFF when unknown.
[[nodiscard]] constexpr uint8_t FlimFormatToPicaFormat(uint8_t format) noexcept {
    switch (format) {
    case kRgba8: return 0U;
    case kRgb8: return 1U;
    case kRgb5A1: return 2U;
    case kRgb565: return 3U;
    case kRgba4: return 4U;
    case kLa8: return 5U;
    case kHilo8: return 6U;
    case kL8: return 7U;
    case kA8: return 8U;
    case kLa4: return 9U;
    case kL4:
    case kL4Alt: return 10U;
    case kA4:
    case kA4Alt: return 11U;
    case kEtc1: return 12U;
    case kEtc1A4: return 13U;
    default: return 0xFFU;
    }
}

struct ParsedFlimInternal {
    CtrLayoutImageHeader Header;
    uint8_t FlimFormat = 0U;
};

[[nodiscard]] std::optional<ParsedFlimInternal> ParseFlimInternal(std::span<const uint8_t> flim) noexcept {
    if (flim.size() < kFooterSize) {
        return std::nullopt;
    }
    const uint8_t* footer = flim.data() + (flim.size() - kFooterSize);
    if (footer[0] != 'F' || footer[1] != 'L' || footer[2] != 'I' || footer[3] != 'M') {
        return std::nullopt;
    }
    const bool little = footer[4] == 0xFFU && footer[5] == 0xFEU;
    const uint8_t* image = footer + 0x14U;
    if (image[0] != 'i' || image[1] != 'm' || image[2] != 'a' || image[3] != 'g') {
        return std::nullopt;
    }
    const auto read16 = [little](const uint8_t* p) noexcept {
        return little ? static_cast<uint32_t>(p[0] | (p[1] << 8U)) : static_cast<uint32_t>(p[1] | (p[0] << 8U));
    };
    const uint32_t width = read16(image + 8U);
    const uint32_t height = read16(image + 10U);
    const uint8_t format = image[14U];
    const uint8_t orientation = image[15U];
    const uint32_t bits = BitsPerPixel(format);
    const uint8_t picaFormat = FlimFormatToPicaFormat(format);
    if (width == 0U || height == 0U || width > kMaxDimension || height > kMaxDimension || bits == 0U ||
        picaFormat == 0xFFU || (orientation != 0U && orientation != 4U && orientation != 8U)) {
        return std::nullopt;
    }
    // Orientation 4 (quarter turn) and 8 (transposed) store the picture with
    // its axes swapped.
    const bool swapped = orientation != 0U;
    const uint32_t storedWidth = StoredExtent(swapped ? height : width);
    const uint32_t storedHeight = StoredExtent(swapped ? width : height);
    const size_t storedBytes = static_cast<size_t>(storedWidth) * storedHeight * bits / 8U;
    if (flim.size() - kFooterSize < storedBytes) {
        return std::nullopt;
    }
    ParsedFlimInternal parsed{};
    parsed.Header.Width = width;
    parsed.Header.Height = height;
    parsed.Header.StoredWidth = storedWidth;
    parsed.Header.StoredHeight = storedHeight;
    parsed.Header.StoredBytes = storedBytes;
    parsed.Header.PicaFormat = picaFormat;
    parsed.Header.Orientation = orientation;
    parsed.FlimFormat = format;
    return parsed;
}

void DownscaleHalfRgba8(std::vector<uint8_t>& rgba, uint32_t& width, uint32_t& height) {
    const uint32_t nextW = std::max<uint32_t>(1U, width >> 1U);
    const uint32_t nextH = std::max<uint32_t>(1U, height >> 1U);
    std::vector<uint8_t> out(static_cast<size_t>(nextW) * nextH * 4U);
    for (uint32_t y = 0U; y < nextH; ++y) {
        const uint32_t sy0 = std::min(y * 2U, height - 1U);
        const uint32_t sy1 = std::min(sy0 + 1U, height - 1U);
        for (uint32_t x = 0U; x < nextW; ++x) {
            const uint32_t sx0 = std::min(x * 2U, width - 1U);
            const uint32_t sx1 = std::min(sx0 + 1U, width - 1U);
            const uint8_t* p00 = rgba.data() + (static_cast<size_t>(sy0) * width + sx0) * 4U;
            const uint8_t* p10 = rgba.data() + (static_cast<size_t>(sy0) * width + sx1) * 4U;
            const uint8_t* p01 = rgba.data() + (static_cast<size_t>(sy1) * width + sx0) * 4U;
            const uint8_t* p11 = rgba.data() + (static_cast<size_t>(sy1) * width + sx1) * 4U;
            uint8_t* dst = out.data() + (static_cast<size_t>(y) * nextW + x) * 4U;
            const uint32_t aSum = static_cast<uint32_t>(p00[3]) + p10[3] + p01[3] + p11[3];
            dst[3] = static_cast<uint8_t>((aSum + 2U) >> 2U);
            if (aSum == 0U) {
                dst[0] = dst[1] = dst[2] = 0U;
            } else {
                // Alpha-weighted average preserves crisp edges around transparent icons.
                for (uint32_t c = 0U; c < 3U; ++c) {
                    const uint32_t sum = static_cast<uint32_t>(p00[c]) * p00[3] +
                                         static_cast<uint32_t>(p10[c]) * p10[3] +
                                         static_cast<uint32_t>(p01[c]) * p01[3] +
                                         static_cast<uint32_t>(p11[c]) * p11[3];
                    dst[c] = static_cast<uint8_t>((sum + aSum / 2U) / aSum);
                }
            }
        }
    }
    rgba = std::move(out);
    width = nextW;
    height = nextH;
}

} // namespace

std::optional<CtrLayoutImageHeader> ParseCtrLayoutImageHeader(std::span<const uint8_t> flim) noexcept {
    const auto parsed = ParseFlimInternal(flim);
    if (!parsed.has_value()) {
        return std::nullopt;
    }
    return parsed->Header;
}

std::optional<CtrLayoutImage> DecodeCtrLayoutImageStored(std::span<const uint8_t> flim) {
    const auto parsed = ParseFlimInternal(flim);
    if (!parsed.has_value()) {
        return std::nullopt;
    }
    const uint8_t format = parsed->FlimFormat;
    const uint32_t storedWidth = parsed->Header.StoredWidth;
    const uint32_t storedHeight = parsed->Header.StoredHeight;

    CtrLayoutImage stored;
    stored.Width = storedWidth;
    stored.Height = storedHeight;
    stored.Rgba8.resize(static_cast<size_t>(storedWidth) * storedHeight * 4U);
    const auto putPixel = [&](uint32_t px, uint32_t py, const Rgba& pixel) noexcept {
        uint8_t* dst = stored.Rgba8.data() + (static_cast<size_t>(py) * storedWidth + px) * 4U;
        dst[0] = pixel.R;
        dst[1] = pixel.G;
        dst[2] = pixel.B;
        dst[3] = pixel.A;
    };
    const uint8_t* p = flim.data();
    std::array<Rgba, 16> block{};
    for (uint32_t tileY = 0U; tileY < storedHeight; tileY += 8U) {
        for (uint32_t tileX = 0U; tileX < storedWidth; tileX += 8U) {
            if (format == kEtc1 || format == kEtc1A4) {
                for (uint32_t sub = 0U; sub < 4U; ++sub) {
                    const uint32_t subX = tileX + (sub & 1U) * 4U;
                    const uint32_t subY = tileY + (sub >> 1U) * 4U;
                    uint64_t alpha = ~uint64_t{0};
                    if (format == kEtc1A4) {
                        alpha = ReadLe64(p);
                        p += 8;
                    }
                    DecodeEtc1Block(ReadLe64(p), block);
                    p += 8;
                    for (uint32_t y = 0U; y < 4U; ++y) {
                        for (uint32_t x = 0U; x < 4U; ++x) {
                            Rgba pixel = block[y * 4U + x];
                            pixel.A = Expand4(static_cast<uint32_t>(alpha >> ((x * 4U + y) * 4U)));
                            putPixel(subX + x, subY + y, pixel);
                        }
                    }
                }
                continue;
            }
            for (uint32_t i = 0U; i < 64U; ++i) {
                Rgba pixel{};
                switch (format) {
                case kL8:
                    pixel = {p[0], p[0], p[0], 255U};
                    p += 1;
                    break;
                case kA8:
                    pixel = {255U, 255U, 255U, p[0]};
                    p += 1;
                    break;
                case kLa4: {
                    const uint8_t l = Expand4(static_cast<uint32_t>(p[0]) >> 4U);
                    pixel = {l, l, l, Expand4(p[0])};
                    p += 1;
                    break;
                }
                case kLa8:
                    pixel = {p[1], p[1], p[1], p[0]};
                    p += 2;
                    break;
                case kHilo8:
                    pixel = {p[1], p[0], 0U, 255U};
                    p += 2;
                    break;
                case kRgb565: {
                    const uint32_t v = static_cast<uint32_t>(p[0] | (p[1] << 8U));
                    pixel = {Expand5(v >> 11U), Expand6(v >> 5U), Expand5(v), 255U};
                    p += 2;
                    break;
                }
                case kRgb5A1: {
                    const uint32_t v = static_cast<uint32_t>(p[0] | (p[1] << 8U));
                    pixel = {Expand5(v >> 11U), Expand5(v >> 6U), Expand5(v >> 1U),
                             static_cast<uint8_t>((v & 1U) != 0U ? 255U : 0U)};
                    p += 2;
                    break;
                }
                case kRgba4: {
                    const uint32_t v = static_cast<uint32_t>(p[0] | (p[1] << 8U));
                    pixel = {Expand4(v >> 12U), Expand4(v >> 8U), Expand4(v >> 4U), Expand4(v)};
                    p += 2;
                    break;
                }
                case kRgb8:
                    pixel = {p[2], p[1], p[0], 255U};
                    p += 3;
                    break;
                case kRgba8:
                    pixel = {p[3], p[2], p[1], p[0]};
                    p += 4;
                    break;
                default: { // 4-bit luminance or alpha, low nibble first
                    const uint32_t nibble = (i & 1U) == 0U ? (p[0] & 0xFU) : (static_cast<uint32_t>(p[0]) >> 4U);
                    const uint8_t v = Expand4(nibble);
                    pixel = (format == kL4 || format == kL4Alt) ? Rgba{v, v, v, 255U} : Rgba{255U, 255U, 255U, v};
                    if ((i & 1U) != 0U) {
                        p += 1;
                    }
                    break;
                }
                }
                putPixel(tileX + MortonX(i), tileY + MortonY(i), pixel);
            }
        }
    }
    return stored;
}

std::optional<CtrLayoutImage> ExtractCtrLayoutImageFromStoredRgba8(
    const CtrLayoutImageHeader& header, std::span<const uint8_t> storedRgba8,
    uint32_t storedWidth, uint32_t storedHeight, uint32_t maxExtent) {
    if (header.Width == 0U || header.Height == 0U || header.StoredWidth == 0U || header.StoredHeight == 0U ||
        storedWidth == 0U || storedHeight == 0U ||
        (header.Orientation != 0U && header.Orientation != 4U && header.Orientation != 8U) ||
        storedRgba8.size() < static_cast<size_t>(storedWidth) * storedHeight * 4U) {
        return std::nullopt;
    }
    const bool swapped = header.Orientation != 0U;
    const uint32_t usedStoredW =
        std::clamp(static_cast<uint32_t>((static_cast<uint64_t>(swapped ? header.Height : header.Width) * storedWidth +
                                          header.StoredWidth / 2U) /
                                         header.StoredWidth),
                   1U, storedWidth);
    const uint32_t usedStoredH =
        std::clamp(static_cast<uint32_t>((static_cast<uint64_t>(swapped ? header.Width : header.Height) * storedHeight +
                                          header.StoredHeight / 2U) /
                                         header.StoredHeight),
                   1U, storedHeight);
    const uint32_t outW = swapped ? usedStoredH : usedStoredW;
    const uint32_t outH = swapped ? usedStoredW : usedStoredH;
    if (outW == 0U || outH == 0U) {
        return std::nullopt;
    }
    CtrLayoutImage out;
    out.Width = outW;
    out.Height = outH;
    out.Rgba8.resize(static_cast<size_t>(outW) * outH * 4U);
    for (uint32_t y = 0U; y < outH; ++y) {
        for (uint32_t x = 0U; x < outW; ++x) {
            size_t source = 0U;
            if (header.Orientation == 4U) {
                source = static_cast<size_t>(x) * storedWidth + (usedStoredW - 1U - y);
            } else if (header.Orientation == 8U) {
                source = static_cast<size_t>(x) * storedWidth + y;
            } else {
                source = static_cast<size_t>(y) * storedWidth + x;
            }
            const uint8_t* src = storedRgba8.data() + source * 4U;
            uint8_t* dst = out.Rgba8.data() + (static_cast<size_t>(y) * outW + x) * 4U;
            dst[0] = src[0];
            dst[1] = src[1];
            dst[2] = src[2];
            dst[3] = src[3];
        }
    }
    if (maxExtent > 0U) {
        while ((out.Width > maxExtent || out.Height > maxExtent) && (out.Width > 1U || out.Height > 1U)) {
            DownscaleHalfRgba8(out.Rgba8, out.Width, out.Height);
        }
    }
    return out;
}

std::optional<CtrLayoutImage> DecodeCtrLayoutImage(std::span<const uint8_t> flim) {
    const auto header = ParseCtrLayoutImageHeader(flim);
    if (!header.has_value()) {
        return std::nullopt;
    }
    const auto stored = DecodeCtrLayoutImageStored(flim);
    if (!stored.has_value()) {
        return std::nullopt;
    }
    return ExtractCtrLayoutImageFromStoredRgba8(*header, stored->Rgba8, stored->Width, stored->Height);
}

} // namespace Sm3dlNativeGame
