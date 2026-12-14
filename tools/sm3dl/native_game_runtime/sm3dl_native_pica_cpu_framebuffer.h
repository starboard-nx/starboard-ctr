#pragma once

// CPU-written 3DS GSP framebuffer decoding and presentation placement.
//
// Some titles display a CPU- or DMA-written framebuffer directly in linear
// FCRAM or VRAM without issuing a PICA display transfer to that address
// (for example, static boot logos, loading splashes, or software-drawn screens).
// On 3DS hardware, GSP framebuffers are stored column-major (rotated 90 degrees
// counter-clockwise): each column holds `height` (240) pixels bottom-to-top,
// spaced by `stride` bytes, across `width` (400 top / 320 bottom) columns.

#include "sm3dl_native_a32_memory.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <span>
#include <vector>

namespace Sm3dlNativeGame {

struct Sm3dlCpuFramebufferViewport {
    int X = 0;
    int Y = 0;
    int Width = 0;
    int Height = 0;
};

[[nodiscard]] constexpr uint32_t Sm3dlCpuFramebufferBytesPerPixel(uint32_t format) noexcept {
    switch (format & 7U) {
        case 0U: return 4U; // RGBA8
        case 1U: return 3U; // BGR8
        case 2U:            // RGB565
        case 3U:            // RGB5A1
        case 4U: return 2U; // RGBA4
        default: return 0U;
    }
}

[[nodiscard]] constexpr uint64_t Sm3dlCpuFramebufferRequiredBytes(uint32_t width, uint32_t height, uint32_t stride,
                                                                  uint32_t format) noexcept {
    const uint32_t bpp = Sm3dlCpuFramebufferBytesPerPixel(format);
    if (width == 0U || height == 0U || bpp == 0U) return 0U;
    const uint64_t columnBytes = static_cast<uint64_t>(height) * bpp;
    if (stride < columnBytes) return 0U;
    return static_cast<uint64_t>(width - 1U) * stride + columnBytes;
}

[[nodiscard]] inline uint64_t Sm3dlHashCpuFramebufferBytes(std::span<const uint8_t> bytes,
                                                           bool* outHasNonZero = nullptr) noexcept {
    uint64_t hash = 14695981039346656037ULL;
    uint64_t nonZeroMask = 0U;
    const uint8_t* ptr = bytes.data();
    size_t remaining = bytes.size();
    while (remaining >= 8U) {
        uint64_t word = 0U;
        std::memcpy(&word, ptr, sizeof(word));
        nonZeroMask |= word;
        hash ^= word;
        hash *= 1099511628211ULL;
        ptr += 8U;
        remaining -= 8U;
    }
    while (remaining > 0U) {
        const uint8_t byte = *ptr++;
        nonZeroMask |= byte;
        hash ^= byte;
        hash *= 1099511628211ULL;
        --remaining;
    }
    if (outHasNonZero != nullptr) *outHasNonZero = (nonZeroMask != 0U);
    return hash;
}

// Reads the guest memory backing a CPU-written GSP framebuffer into `rawOut`
// and computes a content fingerprint. Tries `addressLeft` first, falling back
// to `addressRight` if `addressLeft` is zero or unmapped.
inline bool Sm3dlReadCpuFramebufferRaw(const NativeA32Memory& memory, uint32_t addressLeft, uint32_t addressRight,
                                       uint32_t stride, uint32_t format, uint32_t width, uint32_t height,
                                       std::vector<uint8_t>& rawOut, uint64_t* outFingerprint = nullptr,
                                       bool* outHasNonZero = nullptr) {
    const uint64_t required = Sm3dlCpuFramebufferRequiredBytes(width, height, stride, format);
    if (required == 0U || required > 0x01000000ULL) return false;
    const uint32_t byteCount = static_cast<uint32_t>(required);
    uint32_t address = addressLeft;
    if (address == 0U || !memory.IsMapped(address, byteCount)) {
        if (addressRight == 0U || addressRight == addressLeft ||
            !memory.IsMapped(addressRight, byteCount)) {
            return false;
        }
        address = addressRight;
    }
    rawOut.resize(byteCount);
    if (!memory.ReadBytes(address, rawOut)) {
        return false;
    }
    const uint64_t fingerprint = Sm3dlHashCpuFramebufferBytes(rawOut, outHasNonZero);
    if (outFingerprint != nullptr) *outFingerprint = fingerprint;
    return true;
}

// Decodes a 3DS column-major GSP framebuffer buffer into an upright RGBA8
// image (row 0 = top, opaque alpha = 0xFF as presented by the 3DS LCD).
inline bool Sm3dlDecodeCpuFramebufferRawToRgba8(std::span<const uint8_t> raw, uint32_t width, uint32_t height,
                                                uint32_t stride, uint32_t format, std::vector<uint8_t>& rgbaOut) {
    const uint32_t pixelFormat = format & 7U;
    const uint32_t bpp = Sm3dlCpuFramebufferBytesPerPixel(pixelFormat);
    const uint64_t required = Sm3dlCpuFramebufferRequiredBytes(width, height, stride, pixelFormat);
    if (required == 0U || raw.size() < required) return false;

    const auto expand4 = [](uint32_t v) noexcept -> uint8_t { return static_cast<uint8_t>((v << 4U) | v); };
    const auto expand5 = [](uint32_t v) noexcept -> uint8_t { return static_cast<uint8_t>((v << 3U) | (v >> 2U)); };
    const auto expand6 = [](uint32_t v) noexcept -> uint8_t { return static_cast<uint8_t>((v << 2U) | (v >> 4U)); };

    rgbaOut.resize(static_cast<size_t>(width) * static_cast<size_t>(height) * 4U);
    const uint8_t* const srcBase = raw.data();
    uint8_t* const dstBase = rgbaOut.data();
    const size_t dstRowBytes = static_cast<size_t>(width) * 4U;

    for (uint32_t x = 0U; x < width; ++x) {
        const uint8_t* col = srcBase + static_cast<size_t>(x) * stride;
        const size_t dstColOffset = static_cast<size_t>(x) * 4U;
        for (uint32_t y = 0U; y < height; ++y) {
            const uint8_t* px = col + static_cast<size_t>(y) * bpp;
            uint8_t r = 0U, g = 0U, b = 0U;
            switch (pixelFormat) {
                case 0U: // RGBA8 in memory: A, B, G, R
                    b = px[1];
                    g = px[2];
                    r = px[3];
                    break;
                case 1U: // BGR8 in memory: B, G, R
                    b = px[0];
                    g = px[1];
                    r = px[2];
                    break;
                case 2U: { // RGB565 LE
                    const uint16_t v = static_cast<uint16_t>(px[0]) | (static_cast<uint16_t>(px[1]) << 8U);
                    r = expand5((v >> 11U) & 0x1FU);
                    g = expand6((v >> 5U) & 0x3FU);
                    b = expand5(v & 0x1FU);
                    break;
                }
                case 3U: { // RGB5A1 LE
                    const uint16_t v = static_cast<uint16_t>(px[0]) | (static_cast<uint16_t>(px[1]) << 8U);
                    r = expand5((v >> 11U) & 0x1FU);
                    g = expand5((v >> 6U) & 0x1FU);
                    b = expand5((v >> 1U) & 0x1FU);
                    break;
                }
                case 4U: { // RGBA4 LE
                    const uint16_t v = static_cast<uint16_t>(px[0]) | (static_cast<uint16_t>(px[1]) << 8U);
                    r = expand4((v >> 12U) & 0xFU);
                    g = expand4((v >> 8U) & 0xFU);
                    b = expand4((v >> 4U) & 0xFU);
                    break;
                }
                default:
                    return false;
            }
            uint8_t* dst = dstBase + static_cast<size_t>(height - 1U - y) * dstRowBytes + dstColOffset;
            dst[0] = r;
            dst[1] = g;
            dst[2] = b;
            dst[3] = 0xFFU;
        }
    }
    return true;
}

// Centers a `contentWidth x contentHeight` picture inside `windowWidth x
// windowHeight` while preserving its aspect ratio.
[[nodiscard]] constexpr Sm3dlCpuFramebufferViewport Sm3dlPlanCpuFramebufferViewport(
    uint32_t windowWidth, uint32_t windowHeight, uint32_t contentWidth, uint32_t contentHeight) noexcept {
    if (windowWidth == 0U || windowHeight == 0U || contentWidth == 0U || contentHeight == 0U) {
        return {};
    }
    const uint64_t lhs = static_cast<uint64_t>(windowWidth) * contentHeight;
    const uint64_t rhs = static_cast<uint64_t>(windowHeight) * contentWidth;
    uint32_t dstW = windowWidth;
    uint32_t dstH = windowHeight;
    if (lhs > rhs) {
        dstW = static_cast<uint32_t>((rhs + contentHeight / 2U) / contentHeight);
    } else if (lhs < rhs) {
        dstH = static_cast<uint32_t>((lhs + contentWidth / 2U) / contentWidth);
    }
    dstW = std::clamp(dstW, 1U, windowWidth);
    dstH = std::clamp(dstH, 1U, windowHeight);
    return {
        static_cast<int>((windowWidth - dstW) / 2U),
        static_cast<int>((windowHeight - dstH) / 2U),
        static_cast<int>(dstW),
        static_cast<int>(dstH),
    };
}

} // namespace Sm3dlNativeGame
