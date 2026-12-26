#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace Sm3dl::Renderer {

bool DecodePicaTextureRgba8(
    uint8_t nativeFormat, uint16_t width, uint16_t height,
    std::span<const uint8_t> nativeBytes, std::vector<uint8_t>& rgba8,
    std::string* error = nullptr);

// The same decode by the per-pixel reference path only (no single-pass fast
// path): the host tests compare the two byte for byte.
bool DecodePicaTextureRgba8Reference(
    uint8_t nativeFormat, uint16_t width, uint16_t height,
    std::span<const uint8_t> nativeBytes, std::vector<uint8_t>& rgba8,
    std::string* error = nullptr);

// Decodes a tile-aligned sub-rectangle (rectX/Y/W/H all multiples of 8 inside
// fullWidth x fullHeight) of a PICA native texture directly into a tightly
// packed rectW * rectH * 4 RGBA8 buffer (row stride = rectW * 4) with zero
// heap allocations. Supports RGBA8 (0), RGB5A1 (2), RGB565 (3), RGBA4 (4),
// ETC1 (12), and ETC1A4 (13).
bool DecodePicaTextureSubRectRgba8(
    uint8_t nativeFormat, uint16_t fullWidth, uint16_t fullHeight,
    std::span<const uint8_t> nativeBytes, uint32_t rectX, uint32_t rectY,
    uint32_t rectW, uint32_t rectH, uint8_t* outRgba8,
    size_t outRgba8Bytes) noexcept;

} // namespace Sm3dl::Renderer
