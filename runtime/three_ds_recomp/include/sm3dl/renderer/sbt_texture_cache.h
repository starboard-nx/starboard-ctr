#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace Sm3dl::Renderer {

inline constexpr uint32_t kSbtMagic = 0x31544253U; // "SBT1" little-endian
inline constexpr uint16_t kSbtVersion = 1U;
inline constexpr uint8_t kSbtFormatBc1Rgb = 1U;
inline constexpr uint8_t kSbtFormatBc3Rgba = 2U;
inline constexpr uint8_t kSbtFormatBc7Rgba = 3U;
inline constexpr uint8_t kSbtFormatRgba8 = 4U;
inline constexpr uint32_t kSbtMaxMipLevels = 12U;

inline constexpr uint32_t kSbtFlagFlipPng = 1U << 0U;
inline constexpr uint32_t kSbtFlagDownscaleShiftPos = 1U;
inline constexpr uint32_t kSbtFlagDownscaleShiftMask = 3U << 1U;
inline constexpr uint32_t kSbtFlagMaxWorldDimPos = 4U;
inline constexpr uint32_t kSbtFlagMaxWorldDimMask = 0xFFFU << 4U;
inline constexpr uint32_t kSbtFlagPcPrebaked = 1U << 16U;
inline constexpr uint32_t kSbtFlagAutoCodecBc7 = 1U << 17U;
inline constexpr uint32_t kSbtFlagCrispWorldMips = 1U << 18U;
inline constexpr uint32_t kSbtFlagNativeAlphaRgbRepair = 1U << 19U;
inline constexpr uint32_t kSbtFlagUiProcessed = 1U << 20U;
inline constexpr uint32_t kSbtEncodeFlagUiProcessed = kSbtFlagUiProcessed;
inline constexpr uint32_t kSbtFlagPreserveZeroAlphaRgb = 1U << 21U;

inline constexpr uint64_t kDefaultTextureCacheMaxBytes = 1024ULL << 20; // 1024 MiB

struct SbtFileHeader {
    uint32_t Magic = kSbtMagic;
    uint16_t Version = kSbtVersion;
    uint8_t Format = 0U;
    uint8_t MipCount = 0U;
    uint32_t Width = 0U;
    uint32_t Height = 0U;
    uint64_t SrcFileSize = 0U;
    int64_t SrcMtimeSec = 0;
    uint64_t SrcPathHash = 0U;
    uint32_t EncodeFlags = 0U;
    uint32_t Reserved = 0U;
    uint64_t PayloadBytes = 0U;
    uint64_t Checksum = 0U;
};
static_assert(sizeof(SbtFileHeader) == 64U);

[[nodiscard]] constexpr uint32_t MakeSbtEncodeFlags(bool flipPngFiles, uint8_t downscaleShift,
                                                    uint32_t maxWorldDimension,
                                                    bool pcPrebaked = false,
                                                    bool autoCodecBc7 = true,
                                                    bool crispWorldMips = false,
                                                    bool nativeAlphaRgbRepair = true,
                                                    bool uiProcessed = false,
                                                    bool preserveZeroAlphaRgb = true) noexcept {
    const uint32_t clampedShift = std::min<uint32_t>(downscaleShift, 2U);
    const uint32_t clampedDim = std::min<uint32_t>(maxWorldDimension, 4096U);
    return (flipPngFiles ? kSbtFlagFlipPng : 0U) |
           ((clampedShift << kSbtFlagDownscaleShiftPos) & kSbtFlagDownscaleShiftMask) |
           (((clampedDim >> 4U) << kSbtFlagMaxWorldDimPos) & kSbtFlagMaxWorldDimMask) |
           (pcPrebaked ? kSbtFlagPcPrebaked : 0U) |
           ((!pcPrebaked && autoCodecBc7) ? kSbtFlagAutoCodecBc7 : 0U) |
           (crispWorldMips ? kSbtFlagCrispWorldMips : 0U) |
           (nativeAlphaRgbRepair ? kSbtFlagNativeAlphaRgbRepair : 0U) |
           (uiProcessed ? kSbtFlagUiProcessed : 0U) |
           ((!uiProcessed && preserveZeroAlphaRgb) ? kSbtFlagPreserveZeroAlphaRgb : 0U);
}

[[nodiscard]] constexpr bool SbtFormatIsUncompressed(uint8_t format) noexcept {
    return format == kSbtFormatRgba8;
}

[[nodiscard]] constexpr uint32_t SbtFormatBlockBytes(uint8_t format) noexcept {
    switch (format) {
        case kSbtFormatBc1Rgb: return 8U;
        case kSbtFormatBc3Rgba:
        case kSbtFormatBc7Rgba: return 16U;
        case kSbtFormatRgba8: return 4U;
        default: return 0U;
    }
}

[[nodiscard]] constexpr uint64_t SbtMipLevelBytes(uint32_t width, uint32_t height,
                                                  uint32_t blockBytes) noexcept {
    if (width == 0U || height == 0U || blockBytes == 0U) {
        return 0U;
    }
    if (blockBytes == 4U) {
        return static_cast<uint64_t>(width) * static_cast<uint64_t>(height) * 4ULL;
    }
    const uint64_t blkW = (static_cast<uint64_t>(width) + 3ULL) / 4ULL;
    const uint64_t blkH = (static_cast<uint64_t>(height) + 3ULL) / 4ULL;
    return blkW * blkH * static_cast<uint64_t>(blockBytes);
}

[[nodiscard]] constexpr uint32_t SbtExpectedMipCount(uint32_t width, uint32_t height,
                                                     bool generateMipmaps) noexcept {
    if (width == 0U || height == 0U) {
        return 0U;
    }
    if (!generateMipmaps) {
        return 1U;
    }
    uint32_t levels = 1U;
    uint32_t w = width;
    uint32_t h = height;
    while ((w > 1U || h > 1U) && levels < kSbtMaxMipLevels) {
        w = std::max<uint32_t>(1U, w >> 1U);
        h = std::max<uint32_t>(1U, h >> 1U);
        ++levels;
    }
    return levels;
}

[[nodiscard]] constexpr uint64_t SbtTotalPayloadBytes(uint32_t width, uint32_t height, uint32_t mipCount,
                                                      uint32_t blockBytes) noexcept {
    if (width == 0U || height == 0U || mipCount == 0U || mipCount > kSbtMaxMipLevels || blockBytes == 0U) {
        return 0U;
    }
    uint64_t total = 0U;
    uint32_t w = width;
    uint32_t h = height;
    for (uint32_t level = 0U; level < mipCount; ++level) {
        total += SbtMipLevelBytes(w, h, blockBytes);
        w = std::max<uint32_t>(1U, w >> 1U);
        h = std::max<uint32_t>(1U, h >> 1U);
    }
    return total;
}

[[nodiscard]] constexpr bool ParseTextureCacheEnabled(std::string_view text) noexcept {
    size_t start = 0U;
    while (start < text.size() &&
           (text[start] == ' ' || text[start] == '\t' || text[start] == '\r' || text[start] == '\n')) {
        ++start;
    }
    size_t end = text.size();
    while (end > start &&
           (text[end - 1U] == ' ' || text[end - 1U] == '\t' || text[end - 1U] == '\r' || text[end - 1U] == '\n')) {
        --end;
    }
    const std::string_view trimmed = text.substr(start, end - start);
    if (trimmed.empty()) {
        return true;
    }
    if (trimmed[0] == '0' || trimmed[0] == 'f' || trimmed[0] == 'F' || trimmed[0] == 'n' || trimmed[0] == 'N') {
        return false;
    }
    if (trimmed.size() >= 3U && (trimmed[0] == 'o' || trimmed[0] == 'O') &&
        (trimmed[1] == 'f' || trimmed[1] == 'F') && (trimmed[2] == 'f' || trimmed[2] == 'F')) {
        return false;
    }
    return true;
}

[[nodiscard]] constexpr uint64_t ParseTextureCacheMaxBytes(std::string_view text) noexcept {
    size_t start = 0U;
    while (start < text.size() &&
           (text[start] == ' ' || text[start] == '\t' || text[start] == '\r' || text[start] == '\n')) {
        ++start;
    }
    size_t end = text.size();
    while (end > start &&
           (text[end - 1U] == ' ' || text[end - 1U] == '\t' || text[end - 1U] == '\r' || text[end - 1U] == '\n')) {
        --end;
    }
    const std::string_view trimmed = text.substr(start, end - start);
    if (trimmed.empty()) {
        return kDefaultTextureCacheMaxBytes;
    }
    uint64_t mb = 0U;
    for (const char ch : trimmed) {
        if (ch < '0' || ch > '9') {
            return kDefaultTextureCacheMaxBytes;
        }
        mb = mb * 10ULL + static_cast<uint64_t>(ch - '0');
        if (mb > 16384ULL) {
            mb = 16384ULL;
        }
    }
    if (mb == 0U) {
        return kDefaultTextureCacheMaxBytes;
    }
    return std::clamp<uint64_t>(mb, 16ULL, 16384ULL) << 20U;
}

using SbtYieldCallback = bool (*)(void* userData);

struct SbtLoadedTexture {
    uint8_t Format = 0U;
    uint32_t Width = 0U;
    uint32_t Height = 0U;
    std::shared_ptr<std::vector<uint8_t>> BasePixels;
    std::shared_ptr<std::vector<std::vector<uint8_t>>> ExtraMips;
};

[[nodiscard]] uint64_t SbtFnv1a64(std::span<const uint8_t> data,
                                  uint64_t seed = 0xCBF29CE484222325ULL) noexcept;
[[nodiscard]] uint64_t SbtCanonicalPathHash(std::string_view relativePath) noexcept;
[[nodiscard]] uint64_t SbtUiCachePathHash(uint64_t basePathHash, uint16_t nativeWidth,
                                          uint16_t nativeHeight, uint8_t nativeFormat,
                                          uint32_t maxUiDim, bool enforceSwitchLimits,
                                          bool constrainedApplet) noexcept;
[[nodiscard]] std::string SbtCacheFilename(uint64_t srcPathHash);
[[nodiscard]] std::array<uint8_t, 64> SerializeSbtHeader(const SbtFileHeader& header) noexcept;
[[nodiscard]] SbtFileHeader DeserializeSbtHeader(std::span<const uint8_t> bytes) noexcept;
[[nodiscard]] uint64_t ComputeSbtChecksum(const SbtFileHeader& header,
                                          std::span<const uint8_t> payload) noexcept;
[[nodiscard]] bool QueryFileSizeAndMtime(const std::filesystem::path& path, uint64_t& outSize,
                                         int64_t& outMtimeSec) noexcept;

// Clean-room BC1 / BC3 / BC7 Mode 6 encoder (bit-identical scalar and ARM64 NEON implementations).
[[nodiscard]] bool Rgba8HasNonOpaqueAlphaScalar(const uint8_t* rgba8, uint32_t width, uint32_t height) noexcept;
[[nodiscard]] bool Rgba8HasNonOpaqueAlphaNeon(const uint8_t* rgba8, uint32_t width, uint32_t height) noexcept;
[[nodiscard]] bool Rgba8HasNonOpaqueAlpha(const uint8_t* rgba8, uint32_t width, uint32_t height) noexcept;
// True iff every texel in the BC7/BC3 block or mip chain decodes to exact
// alpha 255 (handles all BC7 modes 0-7 including channel rotation, index
// selection, and 2-subset partitions, plus both 8-value and 6-value BC3 alpha
// encodings).
[[nodiscard]] bool Bc7BlockAlphaOpaque(const uint8_t block[16]) noexcept;
[[nodiscard]] bool Bc7LevelsAlphaOpaque(
    std::span<const uint8_t> base,
    const std::vector<std::vector<uint8_t>>* extraMips = nullptr) noexcept;
[[nodiscard]] bool Bc3BlockAlphaOpaque(const uint8_t block[16]) noexcept;
[[nodiscard]] bool Bc3LevelsAlphaOpaque(
    std::span<const uint8_t> base,
    const std::vector<std::vector<uint8_t>>* extraMips = nullptr) noexcept;

void EncodeBc1BlockScalar(const uint8_t* rgba8, uint32_t width, uint32_t height, uint32_t x0, uint32_t y0,
                          uint8_t out8[8], bool weightByAlpha = false) noexcept;
void EncodeBc1BlockNeon(const uint8_t* rgba8, uint32_t width, uint32_t height, uint32_t x0, uint32_t y0,
                        uint8_t out8[8], bool weightByAlpha = false) noexcept;
void EncodeBc3BlockScalar(const uint8_t* rgba8, uint32_t width, uint32_t height, uint32_t x0, uint32_t y0,
                          uint8_t out16[16]) noexcept;
void EncodeBc3BlockNeon(const uint8_t* rgba8, uint32_t width, uint32_t height, uint32_t x0, uint32_t y0,
                        uint8_t out16[16]) noexcept;
void EncodeBc7BlockScalar(const uint8_t* rgba8, uint32_t width, uint32_t height, uint32_t x0, uint32_t y0,
                          uint8_t out16[16]) noexcept;
void EncodeBc7BlockNeon(const uint8_t* rgba8, uint32_t width, uint32_t height, uint32_t x0, uint32_t y0,
                        uint8_t out16[16]) noexcept;

[[nodiscard]] bool EncodeRgba8ToBc1(const uint8_t* rgba8, uint32_t width, uint32_t height,
                                    std::vector<uint8_t>& out, SbtYieldCallback yieldCb = nullptr,
                                    void* yieldUser = nullptr);
[[nodiscard]] bool EncodeRgba8ToBc3(const uint8_t* rgba8, uint32_t width, uint32_t height,
                                    std::vector<uint8_t>& out, SbtYieldCallback yieldCb = nullptr,
                                    void* yieldUser = nullptr);
[[nodiscard]] bool EncodeRgba8ToBc7(const uint8_t* rgba8, uint32_t width, uint32_t height,
                                    std::vector<uint8_t>& out, SbtYieldCallback yieldCb = nullptr,
                                    void* yieldUser = nullptr);
[[nodiscard]] bool EncodeRgba8ToBc1Scalar(const uint8_t* rgba8, uint32_t width, uint32_t height,
                                          std::vector<uint8_t>& out);
[[nodiscard]] bool EncodeRgba8ToBc3Scalar(const uint8_t* rgba8, uint32_t width, uint32_t height,
                                          std::vector<uint8_t>& out);
[[nodiscard]] bool EncodeRgba8ToBc7Scalar(const uint8_t* rgba8, uint32_t width, uint32_t height,
                                          std::vector<uint8_t>& out);

[[nodiscard]] bool HasFreshSbtHeader(const std::filesystem::path& cacheDir, uint64_t srcPathHash,
                                     uint64_t expectedSrcFileSize, int64_t expectedSrcMtimeSec,
                                     uint32_t expectedEncodeFlags, bool generateMipmaps) noexcept;
[[nodiscard]] bool TryLoadSbtFile(const std::filesystem::path& cacheDir, uint64_t srcPathHash,
                                  uint64_t expectedSrcFileSize, int64_t expectedSrcMtimeSec,
                                  uint32_t expectedEncodeFlags, bool generateMipmaps, SbtLoadedTexture& out);
[[nodiscard]] bool WriteSbtFileAtomic(const std::filesystem::path& cacheDir, uint64_t srcPathHash,
                                      const SbtFileHeader& header, std::span<const uint8_t> payload,
                                      uint64_t* outWrittenBytes = nullptr);
void CleanupOrphanedSbtTempFiles(const std::filesystem::path& cacheDir) noexcept;
[[nodiscard]] uint64_t ScanSbtCacheBytes(const std::filesystem::path& cacheDir) noexcept;
[[nodiscard]] uint64_t EnforceSbtCacheQuota(
    const std::filesystem::path& cacheDir, uint64_t maxBytes,
    const std::unordered_set<uint64_t>* protectedSrcPathHashes = nullptr) noexcept;

} // namespace Sm3dl::Renderer
