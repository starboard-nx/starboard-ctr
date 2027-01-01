#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#if defined(__SWITCH__)
#include "fast/backends/gfx_deko3d.h"
#endif

namespace Fast::Sm3dl {

// PICA ETC1 (format 12) and ETC1A4 (format 13) re-laid as standard ETC1
// blocks, which GL_COMPRESSED_RGB8_ETC2 samples bit-exactly: the GPU reads
// 4 bits per texel instead of the 32 of the RGBA8 decode.
//
// PICA: 8x8 tiles in raster order, each four 4x4 blocks (Z order), each block
// a little-endian 64-bit word (ETC1A4: 64 alpha bits first). GL: 4x4 blocks
// in raster order, each the same 64-bit word big-endian. No vertical flip:
// DecodePicaTextureRgba8 keeps the PICA row order too.
//
// Refused (false: decode to RGBA8 as before) when:
// - a side is not a multiple of 8 (the tiled layout pads it);
// - a differential block overflows a 5-bit base: ETC1 leaves it undefined
//   (the decoder wraps) and ETC2 reads it as a T/H/planar block;
// - ETC1A4 has any alpha below 15: ETC2 RGB has no alpha.
inline bool TranscodePicaEtc1ToEtc2(std::span<const uint8_t> bytes,
                                    uint32_t width, uint32_t height,
                                    bool hasAlpha,
                                    std::vector<uint8_t>& output) {
    if (width == 0U || height == 0U || (width % 8U) != 0U ||
        (height % 8U) != 0U) {
        return false;
    }
    const size_t blockBytes = hasAlpha ? 16U : 8U;
    const uint32_t blocksX = width / 4U;
    const uint32_t blocksY = height / 4U;
    const size_t blockCount = static_cast<size_t>(blocksX) * blocksY;
    if (bytes.size() < blockCount * blockBytes) {
        return false;
    }
    output.resize(blockCount * 8U);
    const uint32_t tilesX = width / 8U;
    for (uint32_t by = 0U; by < blocksY; ++by) {
        for (uint32_t bx = 0U; bx < blocksX; ++bx) {
            const size_t tile = static_cast<size_t>(by / 2U) * tilesX + bx / 2U;
            const size_t source =
                (tile * 4U + (bx % 2U) + 2U * (by % 2U)) * blockBytes;
            const uint8_t* block = bytes.data() + source;
            if (hasAlpha) {
                uint64_t alphaWord = 0U;
                std::memcpy(&alphaWord, block, sizeof(alphaWord));
                if (alphaWord != ~uint64_t{0U}) {
                    return false;
                }
                block += 8U;
            }
            // block[7] is the most significant byte of the word.
            if ((block[4] & 0x02U) != 0U) {
                for (uint32_t channel = 0U; channel < 3U; ++channel) {
                    const uint8_t packed = block[7U - channel];
                    const int base = packed >> 3U;
                    const int delta = static_cast<int>(packed & 0x07U) -
                                      ((packed & 0x04U) != 0U ? 8 : 0);
                    if (base + delta < 0 || base + delta > 31) {
                        return false;
                    }
                }
            }
            uint8_t* destination =
                output.data() + (static_cast<size_t>(by) * blocksX + bx) * 8U;
            for (size_t index = 0U; index < 8U; ++index) {
                destination[index] = block[7U - index];
            }
        }
    }
    return true;
}

// Scans one mip level of PICA ETC1 (hasAlpha=false) or ETC1A4 (hasAlpha=true)
// blocks to determine whether every texel has full alpha (0xF). Returns true
// for ETC1, and for ETC1A4 iff dimensions are multiples of 8, byte count covers
// all 4x4 blocks, and every 64-bit alpha word equals ~0ULL.
[[nodiscard]] inline bool ScanPicaEtc1A4Opacity(std::span<const uint8_t> bytes,
                                                uint32_t width, uint32_t height,
                                                bool hasAlpha) noexcept {
    if (!hasAlpha) {
        return true;
    }
    if (width == 0U || height == 0U || (width % 8U) != 0U ||
        (height % 8U) != 0U) {
        return false;
    }
    const size_t blockCount =
        (static_cast<size_t>(width) / 4U) * (static_cast<size_t>(height) / 4U);
    if (bytes.size() < blockCount * 16U) {
        return false;
    }
    const uint8_t* ptr = bytes.data();
    for (size_t b = 0U; b < blockCount; ++b) {
        uint64_t alphaWord = 0U;
        std::memcpy(&alphaWord, ptr + b * 16U, sizeof(alphaWord));
        if (alphaWord != ~uint64_t{0U}) {
            return false;
        }
    }
    return true;
}

// Fast zero-allocation pre-check mirroring TranscodePicaEtc1ToEtc2 across all
// mip levels: returns true when hardware RGB_ETC2 upload will handle the
// texture directly so background RGBA8 predecoding can be skipped.
[[nodiscard]] inline bool CanPredecodeSkipForHardwareEtc2(
    uint8_t format, uint32_t width, uint32_t height, uint32_t levels,
    std::span<const uint8_t> bytes) noexcept {
    if ((format != 12U && format != 13U) || levels == 0U || width == 0U || height == 0U) {
        return false;
    }
    const bool hasAlpha = (format == 13U);
    const size_t blockBytes = hasAlpha ? 16U : 8U;
    size_t offset = 0U;
    for (uint32_t level = 0U; level < levels; ++level) {
        const uint32_t mw = (width >> level) > 0U ? (width >> level) : 1U;
        const uint32_t mh = (height >> level) > 0U ? (height >> level) : 1U;
        if ((mw % 8U) != 0U || (mh % 8U) != 0U) {
            return false;
        }
        const size_t blockCount = (static_cast<size_t>(mw) / 4U) * (static_cast<size_t>(mh) / 4U);
        const size_t levelBytes = blockCount * blockBytes;
        if (offset + levelBytes > bytes.size()) {
            return false;
        }
        const uint8_t* ptr = bytes.data() + offset;
        for (size_t b = 0U; b < blockCount; ++b) {
            const uint8_t* block = ptr + b * blockBytes;
            if (hasAlpha) {
                uint64_t alphaWord = 0U;
                std::memcpy(&alphaWord, block, sizeof(alphaWord));
                if (alphaWord != ~uint64_t{0U}) {
                    return false;
                }
                block += 8U;
            }
            if ((block[4] & 0x02U) != 0U) {
                for (uint32_t channel = 0U; channel < 3U; ++channel) {
                    const uint8_t packed = block[7U - channel];
                    const int base = packed >> 3U;
                    const int delta = static_cast<int>(packed & 0x07U) -
                                      ((packed & 0x04U) != 0U ? 8 : 0);
                    if (base + delta < 0 || base + delta > 31) {
                        return false;
                    }
                }
            }
        }
        offset += levelBytes;
    }
    return true;
}

// config/gl_etc2: "1" sends ETC1 textures as ETC2 (a886ca69). Off by default
// since 2026-10-23 (pgo5l): Mesa 20.1's nvc0 accepts ETC/ASTC only on GK20A
// (class 0xA297), not on the Switch's GM20B, so every ETC2 upload went through
// st/mesa's compressed fallback: a malloc'd copy of the compressed data per
// mip image (in the newlib heap shared with the game) and an ETC2 -> RGBA8
// decode on the render thread, against 4 bits per texel counted by the
// residency budget. Off, the texture takes the RGBA8 decode, predecoded on
// the PICA plan worker.
inline bool PicaEtc2UploadEnabled() {
    static const bool enabled = [] {
#if defined(__SWITCH__)
        std::ifstream file(Fast::Deko3d::SwitchPath("config/gl_etc2"));
        std::string text;
        if (!file || !std::getline(file, text)) {
            return false;
        }
        return !text.empty() && text[0] == '1';
#else
        const char* value = std::getenv("SM3DL_GL_ETC2");
        return value != nullptr && value[0] == '1';
#endif
    }();
    return enabled;
}

// Pure policy resolver for Deko3D hardware RGB_ETC2 uploads.
// Defaults ON on Deko3D (Maxwell GM20B natively samples DkImageFormat_RGB_ETC2
// at 4 bpp, cutting base ETC1 VRAM & TMU bandwidth by 8x) unless explicitly
// disabled by config/deko3d_etc2=0 or config/gl_etc2=0.
[[nodiscard]] constexpr bool ResolvePicaDeko3dEtc2Enabled(bool deko3dPresent, std::string_view deko3dText,
                                                           bool glPresent, std::string_view glText) noexcept {
    const auto parseFlag = [](std::string_view text) noexcept -> bool {
        while (!text.empty() &&
               (text.front() == ' ' || text.front() == '\t' || text.front() == '\r' || text.front() == '\n')) {
            text.remove_prefix(1U);
        }
        if (text.empty()) {
            return true;
        }
        const char c = text.front();
        return c != '0' && c != 'n' && c != 'N' && c != 'f' && c != 'F';
    };
    if (deko3dPresent) {
        return parseFlag(deko3dText);
    }
    if (glPresent) {
        return parseFlag(glText);
    }
    return true;
}

inline bool PicaDeko3dEtc2Enabled() {
    static const bool enabled = [] {
#if defined(__SWITCH__)
        std::string deko3dText;
        bool deko3dPresent = false;
        if (std::ifstream file(Fast::Deko3d::SwitchPath("config/deko3d_etc2")); file.good()) {
            deko3dPresent = true;
            std::getline(file, deko3dText);
        }
        std::string glText;
        bool glPresent = false;
        if (std::ifstream file(Fast::Deko3d::SwitchPath("config/gl_etc2")); file.good()) {
            glPresent = true;
            std::getline(file, glText);
        }
        return ResolvePicaDeko3dEtc2Enabled(deko3dPresent, deko3dText, glPresent, glText);
#else
        const char* deko3dEnv = std::getenv("SM3DL_DEKO3D_ETC2");
        const char* glEnv = std::getenv("SM3DL_GL_ETC2");
        return ResolvePicaDeko3dEtc2Enabled(deko3dEnv != nullptr, deko3dEnv != nullptr ? deko3dEnv : "",
                                            glEnv != nullptr, glEnv != nullptr ? glEnv : "");
#endif
    }();
    return enabled;
}

} // namespace Fast::Sm3dl
