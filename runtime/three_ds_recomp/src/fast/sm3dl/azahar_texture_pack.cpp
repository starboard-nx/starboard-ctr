#include "sm3dl/renderer/azahar_texture_pack.h"
#include "sm3dl/renderer/texture_color_transform.h"
#include "fast/renderer/content_hash.h"
#include "azahar_pbr_materials.h"

#include <nlohmann/json.hpp>
#include <stb_image.h>
#include <zlib.h>
#if defined(SM3DL_HAVE_LIBPNG)
#include <png.h>
#include <csetjmp>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cctype>
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <iomanip>
#include <limits>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#if defined(__SWITCH__)
#include <switch.h>
#endif

namespace Sm3dl::Renderer {
namespace {


bool IsPowerOfTwo(uint32_t value) noexcept {
    return value != 0U && (value & (value - 1U)) == 0U;
}

uint32_t Morton8(uint32_t x, uint32_t y) noexcept {
    return ((x & 0x1U) << 0U) | ((y & 0x1U) << 1U) | ((x & 0x2U) << 1U) | ((y & 0x2U) << 2U) | ((x & 0x4U) << 2U) |
           ((y & 0x4U) << 3U);
}

uint32_t AlignedTextureDimension(uint32_t value) noexcept {
    return std::max<uint32_t>(8U, (value + 7U) & ~7U);
}

void FlipRows(std::span<uint8_t> pixels, uint32_t width, uint32_t height, uint32_t bytesPerPixel) {
    const size_t rowBytes = static_cast<size_t>(width) * bytesPerPixel;
    if (pixels.size() != rowBytes * height) {
        throw std::runtime_error("texture row flip received an invalid byte count");
    }
    for (uint32_t row = 0; row < height / 2U; ++row) {
        auto first = pixels.begin() + static_cast<std::ptrdiff_t>(row * rowBytes);
        auto second = pixels.begin() + static_cast<std::ptrdiff_t>((height - row - 1U) * rowBytes);
        std::swap_ranges(first, first + rowBytes, second);
    }
}

bool IsAlphaAtlasNativeFormat(uint8_t nativeFormat) noexcept {
    // PICA alpha / luminance-alpha formats commonly used for font and UI sheets:
    // 5 = LA8, 8 = A8, 9 = LA4, 11 = A4.
    return nativeFormat == 5U || nativeFormat == 8U || nativeFormat == 9U || nativeFormat == 11U;
}

bool DecodeNativeAlphaAtlas(uint8_t nativeFormat, uint16_t width, uint16_t height,
                            std::span<const uint8_t> nativeBytes,
                            std::vector<uint8_t>& outLum, std::vector<uint8_t>& outAlpha) noexcept {
    if (width == 0U || height == 0U || !IsAlphaAtlasNativeFormat(nativeFormat)) {
        return false;
    }
    const uint32_t alignedW = AlignedTextureDimension(width);
    const uint32_t tilesX = alignedW / 8U;
    const size_t pixelCount = static_cast<size_t>(width) * height;
    const size_t minTiledPixels = static_cast<size_t>(AlignedTextureDimension(height)) * alignedW;
    const size_t neededBytes = (nativeFormat == 5U)
                                   ? (minTiledPixels * 2U)
                                   : ((nativeFormat == 11U) ? ((minTiledPixels + 1U) / 2U) : minTiledPixels);
    if (nativeBytes.size() < neededBytes) {
        return false;
    }
    outLum.resize(pixelCount);
    outAlpha.resize(pixelCount);
    const auto expand4 = [](uint8_t v) noexcept -> uint8_t {
        return static_cast<uint8_t>((v << 4U) | v);
    };
    for (uint32_t y = 0U; y < height; ++y) {
        const uint32_t tileRow = (y / 8U) * tilesX;
        const uint32_t fineY = y & 7U;
        const size_t dstRow = static_cast<size_t>(y) * width;
        for (uint32_t x = 0U; x < width; ++x) {
            const uint32_t srcPixel = (tileRow + (x / 8U)) * 64U + Morton8(x & 7U, fineY);
            uint8_t lum = 0U;
            uint8_t alpha = 0U;
            if (nativeFormat == 11U) {
                const uint8_t byte = nativeBytes[srcPixel >> 1U];
                const uint8_t nib = (srcPixel & 1U) != 0U ? static_cast<uint8_t>(byte >> 4U)
                                                          : static_cast<uint8_t>(byte & 0x0FU);
                alpha = expand4(nib);
            } else if (nativeFormat == 9U) {
                const uint8_t byte = nativeBytes[srcPixel];
                lum = expand4(static_cast<uint8_t>(byte >> 4U));
                alpha = expand4(static_cast<uint8_t>(byte & 0x0FU));
            } else if (nativeFormat == 8U) {
                alpha = nativeBytes[srcPixel];
            } else {
                const size_t off = static_cast<size_t>(srcPixel) * 2U;
                alpha = nativeBytes[off];
                lum = nativeBytes[off + 1U];
            }
            outLum[dstRow + x] = lum;
            outAlpha[dstRow + x] = alpha;
        }
    }
    return true;
}

// Restores any individual glyphs or symbols that exist in the native 3DS
// alpha/LA atlas but were left blank in a custom HD texture pack. Operates
// strictly in memory on the decoded RGBA8 replacement; never alters pack files.
// Returns true when at least one missing glyph was restored.
bool PatchMissingAlphaAtlasGlyphs(uint8_t* hdRgba, uint32_t hdW, uint32_t hdH,
                                  uint8_t nativeFormat, uint16_t nativeW, uint16_t nativeH,
                                  std::span<const uint8_t> nativeBytes, bool flipPngFiles) {
    if (hdRgba == nullptr || nativeW < 32U || nativeH < 32U || nativeBytes.empty() ||
        !IsAlphaAtlasNativeFormat(nativeFormat) || hdW < static_cast<uint32_t>(nativeW) * 2U ||
        hdH < static_cast<uint32_t>(nativeH) * 2U || (hdW % nativeW) != 0U || (hdH % nativeH) != 0U) {
        return false;
    }
    std::vector<uint8_t> nativeLum;
    std::vector<uint8_t> nativeAlpha;
    if (!DecodeNativeAlphaAtlas(nativeFormat, nativeW, nativeH, nativeBytes, nativeLum, nativeAlpha)) {
        return false;
    }
    const uint32_t sx = hdW / nativeW;
    const uint32_t sy = hdH / nativeH;
    const size_t nativePixels = static_cast<size_t>(nativeW) * nativeH;

    // Detect the HD pack's opaque RGB convention (all-black A4/A8 vs all-white
    // font PNGs) so patched glyphs preserve compact R8Alpha / R8WhiteAlpha storage.
    bool sawOpaqueHd = false;
    bool allOpaqueZero = true;
    bool allOpaqueMax = true;
    uint8_t fallbackRgb = 0U;
    std::vector<uint8_t> hdHasAlpha(nativePixels, 0U);
    for (uint32_t ny = 0U; ny < nativeH; ++ny) {
        const uint32_t hdBlockY = (flipPngFiles ? ny : (nativeH - 1U - ny)) * sy;
        const size_t nRow = static_cast<size_t>(ny) * nativeW;
        for (uint32_t nx = 0U; nx < nativeW; ++nx) {
            uint8_t maxA = 0U;
            const uint32_t hdBlockX = nx * sx;
            for (uint32_t dy = 0U; dy < sy; ++dy) {
                const uint8_t* rowPtr = hdRgba + (static_cast<size_t>(hdBlockY + dy) * hdW + hdBlockX) * 4U;
                for (uint32_t dx = 0U; dx < sx; ++dx) {
                    const uint8_t a = rowPtr[dx * 4U + 3U];
                    if (a > maxA) {
                        maxA = a;
                    }
                    if (a > 32U) {
                        const uint8_t r = rowPtr[dx * 4U + 0U];
                        const uint8_t g = rowPtr[dx * 4U + 1U];
                        const uint8_t b = rowPtr[dx * 4U + 2U];
                        if (!sawOpaqueHd) {
                            sawOpaqueHd = true;
                            fallbackRgb = r;
                        }
                        if (r != 0U || g != 0U || b != 0U) {
                            allOpaqueZero = false;
                        }
                        if (r != 255U || g != 255U || b != 255U) {
                            allOpaqueMax = false;
                        }
                    }
                }
            }
            if (maxA > 8U) {
                hdHasAlpha[nRow + nx] = 1U;
            }
        }
    }

    // 8-connected components over native non-zero alpha pixels: any genuine
    // glyph (>= 8 opaque pixels) with < 6% HD overlap was omitted by the pack.
    std::vector<uint8_t> visited(nativePixels, 0U);
    std::vector<uint8_t> patchMask(nativePixels, 0U);
    std::vector<uint32_t> stack;
    std::vector<uint32_t> component;
    stack.reserve(512U);
    component.reserve(512U);
    bool anyMissing = false;

    for (uint32_t y = 0U; y < nativeH; ++y) {
        const size_t rowBase = static_cast<size_t>(y) * nativeW;
        for (uint32_t x = 0U; x < nativeW; ++x) {
            const uint32_t start = static_cast<uint32_t>(rowBase + x);
            if (nativeAlpha[start] == 0U || visited[start] != 0U) {
                continue;
            }
            stack.clear();
            component.clear();
            visited[start] = 1U;
            stack.push_back(start);
            uint32_t opaqueCount = 0U;
            uint32_t hdOverlap = 0U;
            while (!stack.empty()) {
                const uint32_t idx = stack.back();
                stack.pop_back();
                component.push_back(idx);
                if (nativeAlpha[idx] >= 64U) {
                    ++opaqueCount;
                    if (hdHasAlpha[idx] != 0U) {
                        ++hdOverlap;
                    }
                }
                const uint32_t cx = idx % nativeW;
                const uint32_t cy = idx / nativeW;
                const uint32_t yMin = cy > 0U ? cy - 1U : 0U;
                const uint32_t yMax = std::min<uint32_t>(nativeH - 1U, cy + 1U);
                const uint32_t xMin = cx > 0U ? cx - 1U : 0U;
                const uint32_t xMax = std::min<uint32_t>(nativeW - 1U, cx + 1U);
                for (uint32_t ny = yMin; ny <= yMax; ++ny) {
                    const uint32_t nRow = ny * nativeW;
                    for (uint32_t nx = xMin; nx <= xMax; ++nx) {
                        const uint32_t ni = nRow + nx;
                        if (nativeAlpha[ni] != 0U && visited[ni] == 0U) {
                            visited[ni] = 1U;
                            stack.push_back(ni);
                        }
                    }
                }
            }
            if (opaqueCount >= 8U && hdOverlap * 16U < opaqueCount) {
                anyMissing = true;
                for (const uint32_t idx : component) {
                    const uint32_t cx = idx % nativeW;
                    const uint32_t cy = idx / nativeW;
                    const uint32_t yMin = cy > 0U ? cy - 1U : 0U;
                    const uint32_t yMax = std::min<uint32_t>(nativeH - 1U, cy + 1U);
                    const uint32_t xMin = cx > 0U ? cx - 1U : 0U;
                    const uint32_t xMax = std::min<uint32_t>(nativeW - 1U, cx + 1U);
                    for (uint32_t ny = yMin; ny <= yMax; ++ny) {
                        const uint32_t nRow = ny * nativeW;
                        for (uint32_t nx = xMin; nx <= xMax; ++nx) {
                            patchMask[nRow + nx] = 1U;
                        }
                    }
                }
            }
        }
    }
    if (!anyMissing) {
        return false;
    }

    const bool alphaOnlyFormat = (nativeFormat == 8U || nativeFormat == 11U);
    const uint8_t alphaOnlyRgb =
        sawOpaqueHd ? (allOpaqueZero ? 0U : (allOpaqueMax ? 255U : fallbackRgb)) : 0U;
    const float invSx = 1.0F / static_cast<float>(sx);
    const float invSy = 1.0F / static_cast<float>(sy);
    const auto sampleBilinear = [&](const std::vector<uint8_t>& plane, float fx, float fy) noexcept -> float {
        const float cx = std::clamp(fx, 0.0F, static_cast<float>(nativeW - 1U));
        const float cy = std::clamp(fy, 0.0F, static_cast<float>(nativeH - 1U));
        const uint32_t x0 = static_cast<uint32_t>(cx);
        const uint32_t y0 = static_cast<uint32_t>(cy);
        const uint32_t x1 = std::min<uint32_t>(nativeW - 1U, x0 + 1U);
        const uint32_t y1 = std::min<uint32_t>(nativeH - 1U, y0 + 1U);
        const float tx = cx - static_cast<float>(x0);
        const float ty = cy - static_cast<float>(y0);
        const float v00 = static_cast<float>(plane[static_cast<size_t>(y0) * nativeW + x0]);
        const float v10 = static_cast<float>(plane[static_cast<size_t>(y0) * nativeW + x1]);
        const float v01 = static_cast<float>(plane[static_cast<size_t>(y1) * nativeW + x0]);
        const float v11 = static_cast<float>(plane[static_cast<size_t>(y1) * nativeW + x1]);
        const float top = v00 + (v10 - v00) * tx;
        const float bot = v01 + (v11 - v01) * tx;
        return top + (bot - top) * ty;
    };

    for (uint32_t ny = 0U; ny < nativeH; ++ny) {
        const size_t nRow = static_cast<size_t>(ny) * nativeW;
        const uint32_t hdBlockY = (flipPngFiles ? ny : (nativeH - 1U - ny)) * sy;
        for (uint32_t nx = 0U; nx < nativeW; ++nx) {
            if (patchMask[nRow + nx] == 0U) {
                continue;
            }
            const uint32_t hdBlockX = nx * sx;
            for (uint32_t dy = 0U; dy < sy; ++dy) {
                const uint32_t hy = hdBlockY + dy;
                const float rawFy = (static_cast<float>(hy) + 0.5F) * invSy - 0.5F;
                const float fy = flipPngFiles ? rawFy : (static_cast<float>(nativeH - 1U) - rawFy);
                uint8_t* dstRow = hdRgba + (static_cast<size_t>(hy) * hdW + hdBlockX) * 4U;
                for (uint32_t dx = 0U; dx < sx; ++dx) {
                    uint8_t* px = dstRow + dx * 4U;
                    if (px[3] > 8U) {
                        continue;
                    }
                    const uint32_t hx = hdBlockX + dx;
                    const float fx = (static_cast<float>(hx) + 0.5F) * invSx - 0.5F;
                    const float linA = sampleBilinear(nativeAlpha, fx, fy) * (1.0F / 255.0F);
                    const float s = std::clamp((linA - 0.18F) / 0.64F, 0.0F, 1.0F);
                    const float smooth = s * s * (3.0F - 2.0F * s);
                    const float shapedA = std::clamp(linA * 0.30F + smooth * 0.70F, 0.0F, 1.0F);
                    const uint8_t outA =
                        static_cast<uint8_t>(std::clamp(static_cast<int>(shapedA * 255.0F + 0.5F), 0, 255));
                    if (outA == 0U) {
                        continue;
                    }
                    uint8_t rgb = alphaOnlyRgb;
                    if (!alphaOnlyFormat) {
                        const float linL = sampleBilinear(nativeLum, fx, fy);
                        rgb = static_cast<uint8_t>(std::clamp(static_cast<int>(linL + 0.5F), 0, 255));
                    }
                    px[0] = rgb;
                    px[1] = rgb;
                    px[2] = rgb;
                    px[3] = outA;
                }
            }
        }
    }
    return true;
}

std::shared_ptr<AzaharTextureReplacement> ApplyDeferredAlphaAtlasPatch(
    const AzaharTextureReplacement& base, uint8_t nativeFormat, uint16_t nativeW, uint16_t nativeH,
    std::span<const uint8_t> nativeBytes, bool* outPatched = nullptr) {
    if (outPatched != nullptr) {
        *outPatched = false;
    }
    auto updated = std::make_shared<AzaharTextureReplacement>(base);
    updated->PendingAlphaGlyphPatch = false;
    if (base.Width == 0U || base.Height == 0U || nativeBytes.empty() ||
        !IsAlphaAtlasNativeFormat(nativeFormat) || nativeW < 32U || nativeH < 32U ||
        base.Width < static_cast<uint32_t>(nativeW) * 2U ||
        base.Height < static_cast<uint32_t>(nativeH) * 2U ||
        (base.Width % nativeW) != 0U || (base.Height % nativeH) != 0U) {
        return updated;
    }
    const size_t pixelCount = static_cast<size_t>(base.Width) * base.Height;
    std::vector<uint8_t> rgba(pixelCount * 4U, 0U);
    if (base.Format == AzaharTexturePixelFormat::Rgba8) {
        if (base.Rgba8 == nullptr || base.Rgba8->size() != rgba.size()) {
            return updated;
        }
        std::memcpy(rgba.data(), base.Rgba8->data(), rgba.size());
    } else {
        const uint32_t bpp = base.BytesPerPixel();
        if (base.CompactPixels == nullptr || base.CompactPixels->size() != pixelCount * bpp) {
            return updated;
        }
        const uint8_t* src = base.CompactPixels->data();
        for (size_t i = 0U; i < pixelCount; ++i) {
            uint8_t* dst = rgba.data() + i * 4U;
            switch (base.Format) {
                case AzaharTexturePixelFormat::R8Alpha:
                    dst[0] = 0U; dst[1] = 0U; dst[2] = 0U; dst[3] = src[i];
                    break;
                case AzaharTexturePixelFormat::R8WhiteAlpha:
                    dst[0] = 255U; dst[1] = 255U; dst[2] = 255U; dst[3] = src[i];
                    break;
                case AzaharTexturePixelFormat::R8Luminance:
                    dst[0] = src[i]; dst[1] = src[i]; dst[2] = src[i]; dst[3] = 255U;
                    break;
                case AzaharTexturePixelFormat::Rg8LuminanceAlpha:
                    dst[0] = src[i * 2U]; dst[1] = src[i * 2U]; dst[2] = src[i * 2U]; dst[3] = src[i * 2U + 1U];
                    break;
                default:
                    break;
            }
        }
    }
    // Stored pixels are already in top-down orientation (FlipRows ran if !FlipPngFiles).
    if (!PatchMissingAlphaAtlasGlyphs(rgba.data(), base.Width, base.Height, nativeFormat, nativeW, nativeH,
                                      nativeBytes, true)) {
        return updated;
    }
    const bool alphaOnlyNative = (nativeFormat == 8U || nativeFormat == 11U);
    AzaharTexturePixelFormat pixelFormat = AzaharTexturePixelFormat::Rgba8;
    std::shared_ptr<std::vector<uint8_t>> rgbaOut;
    std::shared_ptr<std::vector<uint8_t>> compactOut;
    if (base.CompactFormats) {
        pixelFormat = ClassifyRgba8CompactFormat(std::span<const uint8_t>(rgba), alphaOnlyNative);
    }
    if (pixelFormat != AzaharTexturePixelFormat::Rgba8) {
        compactOut = std::make_shared<std::vector<uint8_t>>();
        CompactRgba8ToFormat(std::span<const uint8_t>(rgba), pixelFormat, *compactOut);
    } else {
        rgbaOut = std::make_shared<std::vector<uint8_t>>(std::move(rgba));
    }
    const uint32_t bpp = pixelFormat == AzaharTexturePixelFormat::Rgba8
                             ? 4U
                             : (pixelFormat == AzaharTexturePixelFormat::Rg8LuminanceAlpha ? 2U : 1U);
    std::shared_ptr<std::vector<std::vector<uint8_t>>> extraMips;
    std::shared_ptr<std::vector<std::vector<uint8_t>>> compactExtraMips;
    if (base.GenerateMipmaps && (base.Width > 1U || base.Height > 1U)) {
        constexpr uint32_t kMaxReplacementMipLevels = 12U;
        auto mipsOut = std::make_shared<std::vector<std::vector<uint8_t>>>();
        const uint8_t* prevData = pixelFormat == AzaharTexturePixelFormat::Rgba8 ? rgbaOut->data() : compactOut->data();
        uint32_t prevW = base.Width;
        uint32_t prevH = base.Height;
        while ((prevW > 1U || prevH > 1U) && (1U + mipsOut->size()) < kMaxReplacementMipLevels) {
            const uint32_t nextW = std::max<uint32_t>(1U, prevW >> 1U);
            const uint32_t nextH = std::max<uint32_t>(1U, prevH >> 1U);
            std::vector<uint8_t> mip(static_cast<size_t>(nextW) * nextH * bpp);
            if (bpp == 4U) {
                DownscaleRgba8Half(prevData, prevW, prevH, mip.data());
            } else if (bpp == 2U) {
                DownscaleRg8Half(prevData, prevW, prevH, mip.data());
            } else {
                DownscaleR8Half(prevData, prevW, prevH, mip.data());
            }
            mipsOut->push_back(std::move(mip));
            prevData = mipsOut->back().data();
            prevW = nextW;
            prevH = nextH;
        }
        if (pixelFormat == AzaharTexturePixelFormat::Rgba8) {
            extraMips = std::move(mipsOut);
        } else {
            compactExtraMips = std::move(mipsOut);
        }
    }
    updated->Format = pixelFormat;
    updated->Rgba8 = std::move(rgbaOut);
    updated->ExtraMipsRgba8 = std::move(extraMips);
    updated->CompactPixels = std::move(compactOut);
    updated->CompactExtraMips = std::move(compactExtraMips);
    updated->SourceId ^= 0x9E3779B97F4A7C15ULL;
    if (outPatched != nullptr) {
        *outPatched = true;
    }
    return updated;
}

std::vector<uint8_t> MakeLegacyHashBytes(const AzaharTextureRequest& request) {
    if (request.Width == 0U || request.Height == 0U || request.NativeFormat > 13U) {
        throw std::runtime_error("legacy Azahar hash received invalid texture metadata");
    }

    if (request.NativeFormat >= 5U) {
        const size_t expected = static_cast<size_t>(request.Width) * request.Height * 4U;
        if (request.NativeRgba8.size() != expected) {
            throw std::runtime_error("legacy Azahar hash requires decoded RGBA8 bytes");
        }
        std::vector<uint8_t> decoded(request.NativeRgba8.begin(), request.NativeRgba8.end());
        // Azahar's legacy path hashes its OpenGL-oriented detiled buffer.
        FlipRows(decoded, request.Width, request.Height, 4U);
        return decoded;
    }

    constexpr std::array<uint8_t, 5> bytesPerPixel{ 4U, 3U, 2U, 2U, 2U };
    const uint32_t pixelBytes = bytesPerPixel[request.NativeFormat];
    const uint32_t alignedWidth = AlignedTextureDimension(request.Width);
    std::vector<uint8_t> output(static_cast<size_t>(request.Width) * request.Height * pixelBytes);
    for (uint32_t y = 0; y < request.Height; ++y) {
        for (uint32_t x = 0; x < request.Width; ++x) {
            const uint32_t tile = (y / 8U) * (alignedWidth / 8U) + (x / 8U);
            const size_t source = static_cast<size_t>(tile * 64U + Morton8(x % 8U, y % 8U)) * pixelBytes;
            const size_t destination = (static_cast<size_t>(request.Height - y - 1U) * request.Width + x) * pixelBytes;
            if (source + pixelBytes > request.NativeBytes.size()) {
                throw std::runtime_error("legacy Azahar hash source is truncated");
            }
            std::copy_n(request.NativeBytes.begin() + static_cast<std::ptrdiff_t>(source), pixelBytes,
                        output.begin() + static_cast<std::ptrdiff_t>(destination));
        }
    }
    return output;
}

std::string Hex16(uint64_t value) {
    std::ostringstream output;
    output << std::uppercase << std::hex << std::setw(16) << std::setfill('0') << value;
    return output.str();
}

bool IsAsciiSpace(char ch) noexcept {
    return ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n' || ch == '\v' || ch == '\f';
}

std::string_view TrimAscii(std::string_view text) noexcept {
    size_t begin = 0U;
    while (begin < text.size() && IsAsciiSpace(text[begin])) {
        ++begin;
    }
    size_t end = text.size();
    while (end > begin && IsAsciiSpace(text[end - 1U])) {
        --end;
    }
    return text.substr(begin, end - begin);
}

std::string Lowercase(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char character) { return static_cast<char>(std::tolower(character)); });
    return value;
}

std::string LowercaseView(std::string_view value) {
    return Lowercase(std::string(value));
}

bool IsIgnoredPackEntryName(std::string_view name) noexcept {
    return name.empty() || name[0] == '.' || name == "__MACOSX";
}

bool IsSupportedTextureExtension(std::string_view lowerExt) noexcept {
    return lowerExt == ".png" || lowerExt == ".dds" || lowerExt == ".ktx";
}

bool IsTitleIdHexFolder(std::string_view name) noexcept {
    if (name.size() != 16U) {
        return false;
    }
    for (const char ch : name) {
        const bool isHex =
            (ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f') || (ch >= 'A' && ch <= 'F');
        if (!isHex) {
            return false;
        }
    }
    return true;
}

bool IsBoilerplateAuthor(std::string_view text) {
    const std::string lower = LowercaseView(TrimAscii(text));
    return lower.empty() || lower == "citra";
}

bool IsBoilerplatePackText(std::string_view text) {
    const std::string lower = LowercaseView(TrimAscii(text));
    return lower.empty() || lower == "a graphics pack" || lower == "citra" || lower == "pack" ||
           lower == "custom textures";
}

std::filesystem::path ResolveDefaultUserDirectory() {
    if (const char* overridePath = std::getenv("SM3DL_AZAHAR_USER_DIRECTORY");
        overridePath != nullptr && *overridePath != '\0') {
        return std::filesystem::path(overridePath);
    }
#ifdef _WIN32
    if (const char* appData = std::getenv("APPDATA"); appData != nullptr && *appData != '\0') {
        return std::filesystem::path(appData) / "Azahar";
    }
#else
    if (const char* xdgData = std::getenv("XDG_DATA_HOME"); xdgData != nullptr && *xdgData != '\0') {
        return std::filesystem::path(xdgData) / "azahar";
    }
    if (const char* home = std::getenv("HOME"); home != nullptr && *home != '\0') {
        return std::filesystem::path(home) / ".local/share/azahar";
    }
#endif
    std::error_code error;
    const auto current = std::filesystem::current_path(error);
    return (error ? std::filesystem::path(".") : current) / "Azahar";
}

AzaharTexturePackConfiguration NormalizeConfiguration(AzaharTexturePackConfiguration configuration) {
    if (configuration.UserDirectory.empty()) {
        configuration.UserDirectory = ResolveDefaultUserDirectory();
    }
    configuration.UserDirectory = configuration.UserDirectory.lexically_normal();
    if (const char* loadDirectory = std::getenv("SM3DL_AZAHAR_LOAD_DIRECTORY");
        loadDirectory != nullptr && *loadDirectory != '\0') {
        configuration.LoadDirectory = std::filesystem::path(loadDirectory);
    }
    if (const char* dumpDirectory = std::getenv("SM3DL_AZAHAR_DUMP_DIRECTORY");
        dumpDirectory != nullptr && *dumpDirectory != '\0') {
        configuration.DumpDirectory = std::filesystem::path(dumpDirectory);
    }
    if (!configuration.LoadDirectory.empty()) {
        configuration.LoadDirectory = configuration.LoadDirectory.lexically_normal();
    }
    if (!configuration.DumpDirectory.empty()) {
        configuration.DumpDirectory = configuration.DumpDirectory.lexically_normal();
    }
    if (const char* titleId = std::getenv("SM3DL_AZAHAR_TITLE_ID"); titleId != nullptr && *titleId != '\0') {
        try {
            size_t parsed = 0;
            const uint64_t value = std::stoull(titleId, &parsed, 16);
            if (parsed == std::strlen(titleId)) {
                configuration.TitleId = value;
            }
        } catch (const std::exception&) {}
    }
    configuration.DownscaleShift = std::min<uint8_t>(configuration.DownscaleShift, 2U);
    return configuration;
}

std::vector<uint8_t> ReadBinaryFile(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input) {
        throw std::runtime_error("unable to open custom texture " + path.string());
    }
    const std::streamsize size = input.tellg();
    if (size <= 0 || static_cast<uint64_t>(size) > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
        throw std::runtime_error("custom texture has an invalid file size");
    }
    input.seekg(0);
    std::vector<uint8_t> bytes(static_cast<size_t>(size));
    if (!input.read(reinterpret_cast<char*>(bytes.data()), size)) {
        throw std::runtime_error("unable to read custom texture " + path.string());
    }
    return bytes;
}

void AppendBigEndian32(std::vector<uint8_t>& destination, uint32_t value) {
    destination.push_back(static_cast<uint8_t>(value >> 24U));
    destination.push_back(static_cast<uint8_t>(value >> 16U));
    destination.push_back(static_cast<uint8_t>(value >> 8U));
    destination.push_back(static_cast<uint8_t>(value));
}

void AppendPngChunk(std::vector<uint8_t>& png, const std::array<char, 4>& type, std::span<const uint8_t> payload) {
    if (payload.size() > std::numeric_limits<uint32_t>::max()) {
        throw std::runtime_error("PNG chunk is too large");
    }
    AppendBigEndian32(png, static_cast<uint32_t>(payload.size()));
    const size_t crcOffset = png.size();
    png.insert(png.end(), type.begin(), type.end());
    png.insert(png.end(), payload.begin(), payload.end());
    uLong crc =
        crc32(0L, reinterpret_cast<const Bytef*>(png.data() + crcOffset), static_cast<uInt>(4U + payload.size()));
    AppendBigEndian32(png, static_cast<uint32_t>(crc));
}

void WritePng(const std::filesystem::path& destination, uint32_t width, uint32_t height,
              std::span<const uint8_t> rgba8) {
    const uint64_t rowBytes = static_cast<uint64_t>(width) * 4U;
    const uint64_t filteredSize = (rowBytes + 1U) * height;
    if (width == 0U || height == 0U || rowBytes * height != rgba8.size() ||
        filteredSize > std::numeric_limits<uLong>::max() || filteredSize > std::numeric_limits<size_t>::max()) {
        throw std::runtime_error("PNG encoder received invalid RGBA8 data");
    }

    std::vector<uint8_t> filtered(static_cast<size_t>(filteredSize));
    for (uint32_t row = 0; row < height; ++row) {
        const size_t destinationRow = static_cast<size_t>(row) * (rowBytes + 1U);
        filtered[destinationRow] = 0U;
        std::copy_n(rgba8.begin() + static_cast<std::ptrdiff_t>(row * rowBytes), static_cast<size_t>(rowBytes),
                    filtered.begin() + static_cast<std::ptrdiff_t>(destinationRow + 1U));
    }

    uLongf compressedSize = compressBound(static_cast<uLong>(filtered.size()));
    std::vector<uint8_t> compressed(compressedSize);
    const int result = compress2(compressed.data(), &compressedSize, filtered.data(),
                                 static_cast<uLong>(filtered.size()), Z_BEST_SPEED);
    if (result != Z_OK) {
        throw std::runtime_error("zlib failed while encoding PNG");
    }
    compressed.resize(compressedSize);

    std::vector<uint8_t> png{ 0x89U, 0x50U, 0x4EU, 0x47U, 0x0DU, 0x0AU, 0x1AU, 0x0AU };
    std::vector<uint8_t> header;
    header.reserve(13U);
    AppendBigEndian32(header, width);
    AppendBigEndian32(header, height);
    header.insert(header.end(), { 8U, 6U, 0U, 0U, 0U });
    AppendPngChunk(png, { 'I', 'H', 'D', 'R' }, header);
    AppendPngChunk(png, { 'I', 'D', 'A', 'T' }, compressed);
    AppendPngChunk(png, { 'I', 'E', 'N', 'D' }, std::span<const uint8_t>{});

    std::error_code error;
    std::filesystem::create_directories(destination.parent_path(), error);
    if (error) {
        throw std::runtime_error("unable to create texture dump directory: " + error.message());
    }
    const auto temporary = std::filesystem::path(destination.string() + ".tmp");
    {
        std::ofstream output(temporary, std::ios::binary | std::ios::trunc);
        if (!output ||
            !output.write(reinterpret_cast<const char*>(png.data()), static_cast<std::streamsize>(png.size()))) {
            std::filesystem::remove(temporary, error);
            throw std::runtime_error("unable to write texture dump " + destination.string());
        }
    }
    std::filesystem::rename(temporary, destination, error);
    if (error) {
        std::error_code existsError;
        if (std::filesystem::exists(destination, existsError)) {
            std::filesystem::remove(temporary, error);
            return;
        }
        std::filesystem::remove(temporary, error);
        throw std::runtime_error("unable to publish texture dump: " + error.message());
    }
}

struct PackState {
    bool ConfigurationFound = false;
    bool SkipMipmaps = false;
    bool FlipPngFiles = true;
    bool UseNewHash = true;
    std::string Name;
    std::string Title;
    std::string Author;
    std::string Version;
    std::string Description;
    std::unordered_map<std::string, std::vector<uint64_t>> MappedHashes;
};

std::string ExtractPackNameFromDocs(const std::filesystem::path& packRoot) {
    std::error_code ec;
    if (packRoot.empty() || !std::filesystem::is_directory(packRoot, ec) || ec) {
        return {};
    }
    static constexpr std::array<std::string_view, 4> kDocNames{
        "readme.txt", "readme.md", "changelog.txt", "info.txt"};
    std::array<std::filesystem::path, 4> found{};
    for (std::filesystem::directory_iterator it(packRoot, std::filesystem::directory_options::skip_permission_denied, ec),
         end;
         it != end && !ec; it.increment(ec)) {
        if (!it->is_regular_file(ec) || ec) continue;
        const std::string lower = Lowercase(it->path().filename().string());
        for (size_t i = 0U; i < kDocNames.size(); ++i) {
            if (lower == kDocNames[i] && found[i].empty()) {
                found[i] = it->path();
            }
        }
    }
    for (const auto& docPath : found) {
        if (docPath.empty()) continue;
        std::ifstream input(docPath, std::ios::binary);
        if (!input) continue;
        char buf[512];
        input.read(buf, sizeof(buf));
        const std::streamsize n = input.gcount();
        if (n <= 0) continue;
        std::string_view text(buf, static_cast<size_t>(n));
        if (text.size() >= 3U && static_cast<unsigned char>(text[0]) == 0xEFU &&
            static_cast<unsigned char>(text[1]) == 0xBBU && static_cast<unsigned char>(text[2]) == 0xBFU) {
            text.remove_prefix(3U);
        }
        size_t pos = 0U;
        for (int lineNo = 0; lineNo < 6 && pos < text.size(); ++lineNo) {
            const size_t eol = text.find_first_of("\r\n", pos);
            std::string_view line = (eol == std::string_view::npos) ? text.substr(pos) : text.substr(pos, eol - pos);
            pos = (eol == std::string_view::npos) ? text.size() : text.find_first_not_of("\r\n", eol);
            line = TrimAscii(line);
            while (!line.empty() && (line.front() == '#' || line.front() == '=' || line.front() == '-' || line.front() == '*')) {
                line.remove_prefix(1U);
            }
            line = TrimAscii(line);
            if (line.empty()) continue;
            static constexpr std::array<std::string_view, 3> kPrefixes{
                "thank you for downloading ", "thanks for downloading ", "welcome to "};
            for (const std::string_view prefix : kPrefixes) {
                if (line.size() > prefix.size() && LowercaseView(line.substr(0U, prefix.size())) == prefix) {
                    line = TrimAscii(line.substr(prefix.size()));
                    break;
                }
            }
            while (!line.empty() && (line.back() == '!' || line.back() == '.' || line.back() == '=' ||
                                     line.back() == '-' || line.back() == '*' || line.back() == '#')) {
                line.remove_suffix(1U);
            }
            line = TrimAscii(line);
            static constexpr std::array<std::string_view, 2> kSuffixes{" changelog", " readme"};
            for (const std::string_view suffix : kSuffixes) {
                if (line.size() > suffix.size() &&
                    LowercaseView(line.substr(line.size() - suffix.size())) == suffix) {
                    line = TrimAscii(line.substr(0U, line.size() - suffix.size()));
                    break;
                }
            }
            if (line.size() < 4U || line.size() > 64U) continue;
            const std::string lowerLine = LowercaseView(line);
            if (lowerLine.find("http://") != std::string::npos ||
                lowerLine.find("https://") != std::string::npos ||
                lowerLine.find("installation") != std::string::npos) {
                continue;
            }
            bool allPrintableAscii = true;
            for (const unsigned char ch : line) {
                if (ch < 0x20U || ch > 0x7EU) {
                    allPrintableAscii = false;
                    break;
                }
            }
            if (allPrintableAscii && !IsBoilerplatePackText(line)) {
                return std::string(line);
            }
        }
    }
    return {};
}

std::string ExtractPackDisplayName(std::string_view id, const PackState& packState,
                                   const std::filesystem::path& packRoot = {}) {
    if (!IsBoilerplatePackText(packState.Name)) {
        return packState.Name;
    }
    if (!IsBoilerplatePackText(packState.Title)) {
        return packState.Title;
    }
    if (!IsBoilerplatePackText(packState.Description)) {
        std::string description = packState.Description;
        if (!packState.Author.empty()) {
            const std::string suffix = " by " + packState.Author;
            if (description.size() > suffix.size() &&
                LowercaseView(std::string_view(description).substr(description.size() - suffix.size())) ==
                    LowercaseView(suffix)) {
                description = std::string(
                    TrimAscii(std::string_view(description).substr(0U, description.size() - suffix.size())));
            }
        }
        if (!IsBoilerplatePackText(description)) {
            return description;
        }
    }
    if (id != "." && !IsTitleIdHexFolder(id)) {
        return std::string(id);
    }
    if (std::string docName = ExtractPackNameFromDocs(packRoot); !docName.empty()) {
        return docName;
    }
    if (!IsBoilerplatePackText(packState.Author)) {
        return packState.Author + " Texture Pack";
    }
    if (id == ".") {
        return "Base Texture Pack";
    }
    return "Texture Pack (" + std::string(id) + ")";
}

std::optional<std::filesystem::path> FindExistingPackJsonPath(const std::filesystem::path& directory) {
    const auto rootPack = directory / "pack.json";
    std::error_code ec;
    if (std::filesystem::is_regular_file(rootPack, ec) && !ec) {
        return rootPack;
    }
    if (!std::filesystem::is_directory(directory, ec) || ec) {
        return std::nullopt;
    }
    // Many Citra/Azahar HD texture packs are unpacked with their Title ID
    // directory intact (e.g. textures/0004000000054000/pack.json or
    // textures/user/load/textures/<TitleID>/pack.json). Locate the shallowest
    // nested pack.json (up to depth 4) so dropping the pack folder directly
    // into textures/ preserves options like use_new_hash and flip_png_files.
    std::vector<std::pair<int, std::filesystem::path>> candidates;
    std::error_code scanEc;
    for (std::filesystem::recursive_directory_iterator
             it(directory, std::filesystem::directory_options::skip_permission_denied, scanEc),
         end;
         it != end && !scanEc; it.increment(scanEc)) {
        const std::string name = it->path().filename().string();
        if (IsIgnoredPackEntryName(name)) {
            if (it->is_directory(ec)) {
                it.disable_recursion_pending();
            }
            continue;
        }
        const int depth = it.depth();
        if (it->is_directory(ec)) {
            if (depth >= 4) {
                it.disable_recursion_pending();
            }
            continue;
        }
        if (it->is_regular_file(ec) && !ec && Lowercase(name) == "pack.json") {
            candidates.emplace_back(depth, it->path());
        }
    }
    if (!candidates.empty()) {
        std::sort(candidates.begin(), candidates.end());
        return candidates.front().second;
    }
    return std::nullopt;
}

PackState ReadPackState(const std::filesystem::path& packPath, std::string* error) {
    PackState state;
    std::error_code existsError;
    if (!std::filesystem::exists(packPath, existsError) || existsError) {
        // These are Azahar's exact no-pack legacy defaults.
        state.SkipMipmaps = true;
        state.FlipPngFiles = true;
        state.UseNewHash = false;
        return state;
    }
    try {
        std::ifstream input(packPath);
        if (!input) {
            throw std::runtime_error("unable to open pack.json");
        }
        const nlohmann::json document = nlohmann::json::parse(input);
        if (!document.is_object()) {
            throw std::runtime_error("pack.json root is not an object");
        }
        state.ConfigurationFound = true;
        const auto readTrimmedString = [&](const char* key, std::string& destination) {
            if (const auto value = document.find(key); value != document.end() && value->is_string()) {
                destination = std::string(TrimAscii(value->get<std::string>()));
            }
        };
        readTrimmedString("name", state.Name);
        readTrimmedString("title", state.Title);
        readTrimmedString("author", state.Author);
        readTrimmedString("version", state.Version);
        readTrimmedString("description", state.Description);
        if (const auto options = document.find("options"); options != document.end() && options->is_object()) {
            if (const auto value = options->find("skip_mipmap"); value != options->end() && value->is_boolean()) {
                state.SkipMipmaps = value->get<bool>();
            }
            if (const auto value = options->find("flip_png_files"); value != options->end() && value->is_boolean()) {
                state.FlipPngFiles = value->get<bool>();
            }
            if (const auto value = options->find("use_new_hash"); value != options->end() && value->is_boolean()) {
                state.UseNewHash = value->get<bool>();
            }
        }
        if (const auto textures = document.find("textures"); textures != document.end() && textures->is_object()) {
            for (const auto& item : textures->items()) {
                try {
                    size_t parsed = 0;
                    const uint64_t hash = std::stoull(item.key(), &parsed, 16);
                    if (parsed != item.key().size()) {
                        continue;
                    }
                    const auto addMapping = [&](const std::string& path) {
                        const std::string filename = Lowercase(std::filesystem::path(path).filename().string());
                        if (!filename.empty()) {
                            state.MappedHashes[filename].push_back(hash);
                        }
                    };
                    if (item.value().is_string()) {
                        addMapping(item.value().get<std::string>());
                    } else if (item.value().is_array()) {
                        for (const auto& path : item.value()) {
                            if (path.is_string()) {
                                addMapping(path.get<std::string>());
                            }
                        }
                    }
                } catch (const std::exception&) {}
            }
        }
    } catch (const std::exception& exception) {
        if (error != nullptr) {
            *error = "unable to parse " + packPath.string() + ": " + exception.what();
        }
        state = {};
        state.SkipMipmaps = true;
        state.FlipPngFiles = true;
        state.UseNewHash = false;
    }
    return state;
}

void EnsureDumpPack(const std::filesystem::path& dumpDirectory, bool useNewHash) {
    std::error_code error;
    std::filesystem::create_directories(dumpDirectory, error);
    if (error) {
        throw std::runtime_error("unable to create Azahar dump directory: " + error.message());
    }
    const auto packPath = dumpDirectory / "pack.json";
    if (std::filesystem::exists(packPath, error)) {
        return;
    }
    if (error) {
        throw std::runtime_error("unable to inspect Azahar pack.json: " + error.message());
    }
    const nlohmann::ordered_json document{
        { "author", "citra" },
        { "version", "1.0.0" },
        { "description", "A graphics pack" },
        { "options",
          {
              { "skip_mipmap", false },
              { "flip_png_files", true },
              { "use_new_hash", useNewHash },
          } },
    };
    std::ofstream output(packPath);
    if (!output) {
        throw std::runtime_error("unable to create Azahar pack.json");
    }
    output << document.dump(4);
    if (!output) {
        throw std::runtime_error("unable to write Azahar pack.json");
    }
}

struct IndexedTexture {
    std::filesystem::path Path;
    bool FlipPngFiles = true;
    uint32_t Priority = 0U;
    bool UseNewHash = true;
    bool AcceptsModernHash = false;
};

struct IndexedMaterialEntry {
    IndexedAzaharPbrMaterial Definition;
    bool FlipPngFiles = true;
    bool UseNewHash = true;
    uint32_t Priority = 0U;
};

struct MultiPackIndexResult {
    std::vector<AzaharDiscoveredTexturePack> DiscoveredPacks;
    std::unordered_map<uint64_t, IndexedTexture> ModernIndex;
    std::unordered_map<uint64_t, IndexedTexture> LegacyIndex;
    std::unordered_map<uint64_t, IndexedMaterialEntry> Materials;
    size_t UnsupportedFiles = 0U;
    bool AnyConfigurationFound = false;
    bool EffectiveUseNewHash = false;
    bool HasAutoHashTextures = false;
    std::string PackWarning;
};

void CollectFilesRecursive(const std::filesystem::path& directory,
                           std::vector<std::filesystem::path>& outFiles,
                           std::string* error) {
    std::error_code entryEc;
    std::error_code scanEc;
    for (std::filesystem::recursive_directory_iterator
             iterator(directory, std::filesystem::directory_options::skip_permission_denied, scanEc),
         end;
         iterator != end && !scanEc; iterator.increment(scanEc)) {
        const std::string entryName = iterator->path().filename().string();
        if (IsIgnoredPackEntryName(entryName)) {
            if (iterator->is_directory(entryEc)) {
                iterator.disable_recursion_pending();
            }
            continue;
        }
        if (iterator->is_regular_file(entryEc) && !entryEc) {
            outFiles.push_back(iterator->path());
        }
    }
    if (scanEc && error != nullptr && error->empty()) {
        *error = "unable to scan Azahar texture pack: " + scanEc.message();
    }
}

bool HasPackAssetFiles(std::span<const std::filesystem::path> files) {
    for (const auto& path : files) {
        const std::string lowerName = Lowercase(path.filename().string());
        if (lowerName.empty() || lowerName[0] == '.') {
            continue;
        }
        if (lowerName.ends_with(".material.json")) {
            return true;
        }
        const std::string lowerExt = Lowercase(path.extension().string());
        if (IsSupportedTextureExtension(lowerExt)) {
            return true;
        }
    }
    return false;
}

// One pack found in the load directory, with its files read into hashes.
struct PackCandidate {
    std::string Id;
    std::filesystem::path Root;
    std::filesystem::path PackJsonPath;
    bool HasPackJson = false;
    std::vector<std::filesystem::path> Files;
    PackState State;
    std::vector<std::pair<uint64_t, std::filesystem::path>> UniqueTextures;
    std::unordered_map<uint64_t, IndexedAzaharPbrMaterial> Materials;
    size_t UnsupportedFiles = 0U;
};

// What one walk of the load directory found. It does not depend on the
// user's pack order or on which packs are enabled, so changing those merges
// the same scan again (IndexScannedPacks) without touching the storage.
struct PackScan {
    std::vector<PackCandidate> Candidates;
    std::string PackWarning;
};

PackScan ScanPackCandidates(const std::filesystem::path& loadDirectory, std::string* error) {
    PackScan scan;
    std::error_code directoryError;
    if (!std::filesystem::exists(loadDirectory, directoryError) || directoryError) {
        if (directoryError && error != nullptr) {
            *error = "unable to inspect Azahar texture pack: " + directoryError.message();
        }
        return scan;
    }
    if (!std::filesystem::is_directory(loadDirectory, directoryError) || directoryError) {
        return scan;
    }

    std::vector<std::filesystem::path> directFiles;
    std::vector<std::filesystem::path> directDirs;
    std::optional<std::filesystem::path> rootPackJson;
    std::error_code scanError;
    for (std::filesystem::directory_iterator
             iterator(loadDirectory, std::filesystem::directory_options::skip_permission_denied, scanError),
         end;
         iterator != end && !scanError; iterator.increment(scanError)) {
        const std::string entryName = iterator->path().filename().string();
        if (IsIgnoredPackEntryName(entryName)) {
            continue;
        }
        std::error_code entryEc;
        if (iterator->is_directory(entryEc) && !entryEc) {
            directDirs.push_back(iterator->path());
        } else if (iterator->is_regular_file(entryEc) && !entryEc) {
            directFiles.push_back(iterator->path());
            if (!rootPackJson.has_value() && Lowercase(entryName) == "pack.json") {
                rootPackJson = iterator->path();
            }
        }
    }
    if (scanError) {
        if (error != nullptr) {
            *error = "unable to scan Azahar texture pack: " + scanError.message();
        }
        return scan;
    }
    std::sort(directFiles.begin(), directFiles.end());
    std::sort(directDirs.begin(), directDirs.end());

    const auto indexCandidate = [&](PackCandidate& candidate) {
        if (candidate.HasPackJson) {
            std::string packErr;
            candidate.State = ReadPackState(candidate.PackJsonPath, &packErr);
            if (!packErr.empty() && scan.PackWarning.empty()) {
                scan.PackWarning = std::move(packErr);
            }
        } else {
            // Azahar no-pack legacy defaults.
            candidate.State.SkipMipmaps = true;
            candidate.State.FlipPngFiles = true;
            candidate.State.UseNewHash = false;
        }

        candidate.Materials = IndexAzaharPbrMaterials(candidate.Root, candidate.Files, candidate.State.MappedHashes);
        std::unordered_set<uint64_t> seenHashes;
        for (const auto& path : candidate.Files) {
            const std::string filename = Lowercase(path.filename().string());
            if (filename.empty() || filename[0] == '.') {
                continue;
            }
            const std::string extension = Lowercase(path.extension().string());
            if (!IsSupportedTextureExtension(extension)) {
                continue;
            }
            if (IsAzaharPbrSidecar(path)) {
                continue;
            }

            std::vector<uint64_t> hashes;
            if (const auto mapped = candidate.State.MappedHashes.find(filename);
                mapped != candidate.State.MappedHashes.end()) {
                hashes = mapped->second;
            }
            if (const auto parsed = ParseAzaharTextureFilenameHash(path);
                parsed.has_value() && std::find(hashes.begin(), hashes.end(), *parsed) == hashes.end()) {
                hashes.push_back(*parsed);
            }
            if (hashes.empty()) {
                continue;
            }
            if (extension != ".png") {
                ++candidate.UnsupportedFiles;
                continue;
            }
            for (const uint64_t hash : hashes) {
                if (seenHashes.insert(hash).second) {
                    candidate.UniqueTextures.emplace_back(hash, path);
                }
            }
        }
    };

    auto& candidates = scan.Candidates;
    if (rootPackJson.has_value()) {
        PackCandidate rootCandidate;
        rootCandidate.Id = ".";
        rootCandidate.Root = loadDirectory;
        rootCandidate.PackJsonPath = *rootPackJson;
        rootCandidate.HasPackJson = true;
        rootCandidate.Files = std::move(directFiles);

        std::vector<PackCandidate> childCandidates;
        for (const auto& childDir : directDirs) {
            const auto childPackJson = FindExistingPackJsonPath(childDir);
            if (childPackJson.has_value()) {
                PackCandidate child;
                child.Id = childDir.filename().string();
                child.Root = childDir;
                child.PackJsonPath = *childPackJson;
                child.HasPackJson = true;
                CollectFilesRecursive(childDir, child.Files, error);
                std::sort(child.Files.begin(), child.Files.end());
                indexCandidate(child);
                childCandidates.push_back(std::move(child));
            } else {
                CollectFilesRecursive(childDir, rootCandidate.Files, error);
            }
        }
        std::sort(rootCandidate.Files.begin(), rootCandidate.Files.end());
        indexCandidate(rootCandidate);

        const bool keepRoot = childCandidates.empty() || !rootCandidate.UniqueTextures.empty() ||
                              rootCandidate.UnsupportedFiles > 0U || !rootCandidate.Materials.empty();
        if (keepRoot) {
            candidates.push_back(std::move(rootCandidate));
        }
        for (auto& child : childCandidates) {
            candidates.push_back(std::move(child));
        }
    } else {
        for (const auto& childDir : directDirs) {
            std::vector<std::filesystem::path> childFiles;
            CollectFilesRecursive(childDir, childFiles, error);
            const auto childPackJson = FindExistingPackJsonPath(childDir);
            if (childPackJson.has_value() || HasPackAssetFiles(childFiles)) {
                PackCandidate child;
                child.Id = childDir.filename().string();
                child.Root = childDir;
                if (childPackJson.has_value()) {
                    child.PackJsonPath = *childPackJson;
                    child.HasPackJson = true;
                }
                std::sort(childFiles.begin(), childFiles.end());
                child.Files = std::move(childFiles);
                indexCandidate(child);
                candidates.push_back(std::move(child));
            }
        }
        if (HasPackAssetFiles(directFiles)) {
            PackCandidate rootOnly;
            rootOnly.Id = ".";
            rootOnly.Root = loadDirectory;
            rootOnly.HasPackJson = false;
            rootOnly.Files = std::move(directFiles);
            indexCandidate(rootOnly);
            candidates.push_back(std::move(rootOnly));
        }
    }
    // Only the hashes are kept: the file lists are not needed again.
    for (auto& candidate : candidates) {
        candidate.Files.clear();
        candidate.Files.shrink_to_fit();
    }
    return scan;
}

// The index of a scan under the user's pack order and enabled flags. Pure:
// the same scan can be merged again whenever the preferences change.
MultiPackIndexResult IndexScannedPacks(const PackScan& scan,
                                       const std::vector<AzaharTexturePackPreference>& preferences) {
    MultiPackIndexResult result;
    result.PackWarning = scan.PackWarning;
    const auto& candidates = scan.Candidates;

    // Apply user preference order first; remaining discovered packs follow
    // alphabetically with Enabled = true.
    struct OrderedPack {
        const PackCandidate* Pack = nullptr;
        bool Enabled = true;
    };
    std::vector<OrderedPack> ordered;
    ordered.reserve(candidates.size());
    std::vector<bool> placed(candidates.size(), false);
    for (const auto& pref : preferences) {
        for (size_t idx = 0U; idx < candidates.size(); ++idx) {
            if (!placed[idx] && candidates[idx].Id == pref.Id) {
                ordered.push_back({&candidates[idx], pref.Enabled});
                placed[idx] = true;
                break;
            }
        }
    }
    std::vector<OrderedPack> remaining;
    for (size_t idx = 0U; idx < candidates.size(); ++idx) {
        if (!placed[idx]) {
            remaining.push_back({&candidates[idx], true});
        }
    }
    std::sort(remaining.begin(), remaining.end(),
              [](const OrderedPack& a, const OrderedPack& b) { return a.Pack->Id < b.Pack->Id; });
    for (const auto& pack : remaining) {
        ordered.push_back(pack);
    }

    result.DiscoveredPacks.reserve(ordered.size());
    bool topPackUsesNewHash = false;
    bool foundEnabledPack = false;
    for (size_t idx = 0U; idx < ordered.size(); ++idx) {
        const PackCandidate& pack = *ordered[idx].Pack;
        const uint32_t priority = static_cast<uint32_t>(idx);
        result.AnyConfigurationFound |= pack.State.ConfigurationFound;

        AzaharDiscoveredTexturePack info;
        info.Id = pack.Id;
        info.DisplayName = ExtractPackDisplayName(pack.Id, pack.State, pack.Root);
        info.Author = IsBoilerplateAuthor(pack.State.Author) ? std::string{} : pack.State.Author;
        info.Version = pack.State.Version;
        info.TextureCount = pack.UniqueTextures.size();
        info.UseNewHash = pack.State.UseNewHash;
        info.Enabled = ordered[idx].Enabled;
        result.DiscoveredPacks.push_back(std::move(info));

        if (!ordered[idx].Enabled) {
            continue;
        }
        if (!foundEnabledPack) {
            topPackUsesNewHash = pack.State.UseNewHash;
            foundEnabledPack = true;
        }
        result.UnsupportedFiles += pack.UnsupportedFiles;
        const bool autoHash = !pack.State.ConfigurationFound;
        if (autoHash && !pack.UniqueTextures.empty()) {
            result.HasAutoHashTextures = true;
        }
        auto& targetIndex = pack.State.UseNewHash ? result.ModernIndex : result.LegacyIndex;
        for (const auto& [hash, path] : pack.UniqueTextures) {
            targetIndex.try_emplace(
                hash, IndexedTexture{path, pack.State.FlipPngFiles, priority, pack.State.UseNewHash, autoHash});
        }
        for (const auto& [hash, material] : pack.Materials) {
            result.Materials.try_emplace(
                hash, IndexedMaterialEntry{material, pack.State.FlipPngFiles, pack.State.UseNewHash, priority});
        }
    }
    if (!foundEnabledPack && !ordered.empty()) {
        topPackUsesNewHash = ordered.front().Pack->State.UseNewHash;
    }
    const bool hasModern = !result.ModernIndex.empty();
    const bool hasLegacy = !result.LegacyIndex.empty();
    result.EffectiveUseNewHash = hasLegacy ? false : (hasModern ? true : topPackUsesNewHash);
    return result;
}

// Scans the load directory, or reuses *cachedScan when it is set, and merges
// it under the preferences. A fresh scan is stored into *cachedScan (when
// given) only if it succeeded.
MultiPackIndexResult DiscoverAndIndexPacks(const std::filesystem::path& loadDirectory,
                                           const std::vector<AzaharTexturePackPreference>& preferences,
                                           std::string* error,
                                           std::shared_ptr<const PackScan>* cachedScan = nullptr) {
    if (cachedScan != nullptr && *cachedScan != nullptr) {
        return IndexScannedPacks(**cachedScan, preferences);
    }
    auto scan = std::make_shared<PackScan>(ScanPackCandidates(loadDirectory, error));
    if (error != nullptr && !error->empty()) {
        MultiPackIndexResult failed;
        failed.PackWarning = scan->PackWarning;
        return failed;
    }
    MultiPackIndexResult result = IndexScannedPacks(*scan, preferences);
    if (cachedScan != nullptr) {
        *cachedScan = std::move(scan);
    }
    return result;
}

// AzaharTextureReplacement::SourceId: never 0.
uint64_t ReplacementSourceId(const std::filesystem::path& path, bool flipPng, bool useNewHash,
                             bool generateMipmaps, bool compactFormats, uint8_t downscaleShift,
                             uint64_t scanEpoch) noexcept {
    uint64_t hash = 0xCBF29CE484222325ULL;
    const auto mix = [&hash](uint64_t value, unsigned bytes) noexcept {
        for (unsigned index = 0U; index < bytes; ++index) {
            hash = (hash ^ ((value >> (index * 8U)) & 0xFFU)) * 0x100000001B3ULL;
        }
    };
    for (const auto unit : path.native()) {
        mix(static_cast<uint64_t>(unit), static_cast<unsigned>(sizeof(unit)));
    }
    mix((flipPng ? 1U : 0U) | (useNewHash ? 2U : 0U) | (generateMipmaps ? 4U : 0U) | (compactFormats ? 8U : 0U),
        1U);
    mix(downscaleShift, 1U);
    mix(scanEpoch, 8U);
    return hash | 1ULL;
}

struct StbiImageDeleter {
    void operator()(stbi_uc* ptr) const noexcept { stbi_image_free(ptr); }
};

#if defined(SM3DL_HAVE_LIBPNG)
struct LibPngMemReader {
    const uint8_t* Data = nullptr;
    size_t Size = 0U;
    size_t Offset = 0U;
};

void LibPngReadCallback(png_structp png, png_bytep dst, png_size_t len) {
    auto* reader = static_cast<LibPngMemReader*>(png_get_io_ptr(png));
    if (reader == nullptr || len > reader->Size - reader->Offset) {
        png_error(png, "truncated PNG stream");
        return;
    }
    std::memcpy(dst, reader->Data + reader->Offset, len);
    reader->Offset += len;
}

bool DecodePngRgba8LibPngRaw(const uint8_t* inputData, size_t inputSize, int& outW, int& outH,
                             std::shared_ptr<std::vector<uint8_t>>& outPixels,
                             std::vector<png_bytep>& rows) {
    png_structp png = png_create_read_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
    if (png == nullptr) {
        return false;
    }
    png_infop info = png_create_info_struct(png);
    if (info == nullptr) {
        png_destroy_read_struct(&png, nullptr, nullptr);
        return false;
    }
    if (setjmp(png_jmpbuf(png))) {
        png_destroy_read_struct(&png, &info, nullptr);
        return false;
    }
    LibPngMemReader reader{inputData, inputSize, 0U};
    png_set_read_fn(png, &reader, LibPngReadCallback);
    png_read_info(png, info);

    const png_uint_32 w = png_get_image_width(png, info);
    const png_uint_32 h = png_get_image_height(png, info);
    const png_byte colorType = png_get_color_type(png, info);
    const png_byte bitDepth = png_get_bit_depth(png, info);
    if (w == 0U || h == 0U || w > 16384U || h > 16384U) {
        png_destroy_read_struct(&png, &info, nullptr);
        return false;
    }
    if (bitDepth == 16) {
        png_set_strip_16(png);
    }
    if (colorType == PNG_COLOR_TYPE_PALETTE) {
        png_set_palette_to_rgb(png);
    }
    if (colorType == PNG_COLOR_TYPE_GRAY && bitDepth < 8) {
        png_set_expand_gray_1_2_4_to_8(png);
    }
    if (png_get_valid(png, info, PNG_INFO_tRNS) != 0U) {
        png_set_tRNS_to_alpha(png);
    }
    if (colorType == PNG_COLOR_TYPE_GRAY || colorType == PNG_COLOR_TYPE_GRAY_ALPHA) {
        png_set_gray_to_rgb(png);
    }
    if (colorType == PNG_COLOR_TYPE_RGB || colorType == PNG_COLOR_TYPE_GRAY ||
        colorType == PNG_COLOR_TYPE_PALETTE) {
        png_set_filler(png, 0xFFU, PNG_FILLER_AFTER);
    }
    png_read_update_info(png, info);

    const uint64_t totalBytes = static_cast<uint64_t>(w) * static_cast<uint64_t>(h) * 4U;
    if (totalBytes > std::numeric_limits<size_t>::max()) {
        png_destroy_read_struct(&png, &info, nullptr);
        return false;
    }
    outPixels = std::make_shared<std::vector<uint8_t>>(static_cast<size_t>(totalBytes));
    rows.resize(h);
    const size_t stride = static_cast<size_t>(w) * 4U;
    for (png_uint_32 y = 0U; y < h; ++y) {
        rows[y] = outPixels->data() + static_cast<size_t>(y) * stride;
    }
    png_read_image(png, rows.data());
    png_read_end(png, nullptr);
    png_destroy_read_struct(&png, &info, nullptr);
    outW = static_cast<int>(w);
    outH = static_cast<int>(h);
    return true;
}

bool DecodePngRgba8LibPng(const std::vector<uint8_t>& input, int& outW, int& outH,
                          std::shared_ptr<std::vector<uint8_t>>& outPixels) {
    if (input.size() < 8U || png_sig_cmp(input.data(), 0, 8) != 0) {
        return false;
    }
    std::shared_ptr<std::vector<uint8_t>> pixels;
    std::vector<png_bytep> rows;
    if (!DecodePngRgba8LibPngRaw(input.data(), input.size(), outW, outH, pixels, rows)) {
        return false;
    }
    outPixels = std::move(pixels);
    return true;
}
#endif

std::shared_ptr<const AzaharTextureReplacement> DecodeReplacement(
    const IndexedTexture& indexed, uint64_t hash, uint64_t generation, bool generateMipmaps = false,
    uint8_t downscaleShift = 0U, uint16_t nativeWidth = 0U, uint16_t nativeHeight = 0U,
    bool compactFormats = false, uint64_t sourceId = 0U, uint8_t nativeFormat = 0xFFU,
    std::span<const uint8_t> nativeBytes = {}) {
    const auto input = ReadBinaryFile(indexed.Path);
    int width = 0;
    int height = 0;
    int channels = 0;
    std::shared_ptr<std::vector<uint8_t>> pixels;
    std::unique_ptr<stbi_uc, StbiImageDeleter> decoded;
#if defined(SM3DL_HAVE_LIBPNG)
    const bool decodedWithLibPng = DecodePngRgba8LibPng(input, width, height, pixels);
#else
    constexpr bool decodedWithLibPng = false;
#endif
    if (!decodedWithLibPng) {
        decoded.reset(
            stbi_load_from_memory(input.data(), static_cast<int>(input.size()), &width, &height, &channels, 4));
        if (decoded == nullptr || width <= 0 || height <= 0) {
            const std::string reason =
                stbi_failure_reason() != nullptr ? stbi_failure_reason() : "unknown PNG decode failure";
            throw std::runtime_error("unable to decode custom texture " + indexed.Path.string() + ": " + reason);
        }
    }
    const uint64_t byteCount = static_cast<uint64_t>(width) * height * 4U;
    if (byteCount > std::numeric_limits<size_t>::max()) {
        throw std::runtime_error("custom texture dimensions are too large");
    }
    uint32_t curW = static_cast<uint32_t>(width);
    uint32_t curH = static_cast<uint32_t>(height);

    // Perform the first 2x reduction directly from stbi's buffer and free it
    // immediately so peak RAM on memory-constrained targets stays minimal.
    const auto downscaleHalfOnce = [&]() {
        const uint32_t nextW = curW >> 1U;
        const uint32_t nextH = curH >> 1U;
        if (decoded != nullptr) {
            pixels = std::make_shared<std::vector<uint8_t>>(static_cast<size_t>(nextW) * nextH * 4U);
            DownscaleRgba8Half(decoded.get(), curW, curH, pixels->data());
            decoded.reset();
        } else {
            std::vector<uint8_t> down(static_cast<size_t>(nextW) * nextH * 4U);
            DownscaleRgba8Half(pixels->data(), curW, curH, down.data());
            *pixels = std::move(down);
        }
        curW = nextW;
        curH = nextH;
    };

    // User-requested downscale (0 = Full, 1 = Half, 2 = Quarter). Never shrink
    // a replacement below the native 3DS texture dimensions.
    const uint32_t clampedShift = std::min<uint32_t>(downscaleShift, 2U);
    const uint32_t minWidth = std::max<uint32_t>(1U, static_cast<uint32_t>(nativeWidth));
    const uint32_t minHeight = std::max<uint32_t>(1U, static_cast<uint32_t>(nativeHeight));
    for (uint32_t pass = 0U; pass < clampedShift; ++pass) {
        if (curW <= 1U || curH <= 1U || (curW / 2U) < minWidth || (curH / 2U) < minHeight) {
            break;
        }
        downscaleHalfOnce();
    }

#if defined(__SWITCH__)
    // Cap oversized HD pack PNG dimensions first (e.g. 4096x8192 -> 1024x2048)
    // before compact format classification so pure-alpha / greyscale sheets
    // keep sharper detail at 2x-4x lower VRAM and upload cost.
    constexpr uint32_t kSwitchMaxDim = 2048U;
    constexpr uint64_t kSwitchMaxBytes = 8ULL << 20;
    while ((curW > kSwitchMaxDim || curH > kSwitchMaxDim) && curW >= 2U && curH >= 2U) {
        downscaleHalfOnce();
    }
#endif

    if (!nativeBytes.empty() && IsAlphaAtlasNativeFormat(nativeFormat)) {
        uint8_t* hdPtr = decoded != nullptr ? decoded.get() : pixels->data();
        PatchMissingAlphaAtlasGlyphs(hdPtr, curW, curH, nativeFormat, nativeWidth, nativeHeight,
                                     nativeBytes, indexed.FlipPngFiles);
    }

    AzaharTexturePixelFormat pixelFormat = AzaharTexturePixelFormat::Rgba8;
    std::shared_ptr<std::vector<uint8_t>> compactPixels;
    if (compactFormats) {
        const size_t curRgbaBytes = static_cast<size_t>(curW) * curH * 4U;
        const uint8_t* rgbaPtr = decoded != nullptr ? decoded.get() : pixels->data();
        const bool alphaOnlyNative = (nativeFormat == 8U || nativeFormat == 11U);
        pixelFormat = ClassifyRgba8CompactFormat(
            std::span<const uint8_t>(rgbaPtr, curRgbaBytes), alphaOnlyNative);
        if (pixelFormat != AzaharTexturePixelFormat::Rgba8) {
            compactPixels = std::make_shared<std::vector<uint8_t>>();
            CompactRgba8ToFormat(std::span<const uint8_t>(rgbaPtr, curRgbaBytes), pixelFormat, *compactPixels);
            decoded.reset();
            pixels.reset();
        }
    }

    const uint32_t bpp = pixelFormat == AzaharTexturePixelFormat::Rgba8
                             ? 4U
                             : (pixelFormat == AzaharTexturePixelFormat::Rg8LuminanceAlpha ? 2U : 1U);

#if defined(__SWITCH__)
    while (static_cast<uint64_t>(curW) * curH * bpp > kSwitchMaxBytes && curW >= 2U && curH >= 2U) {
        if (pixelFormat == AzaharTexturePixelFormat::Rgba8) {
            downscaleHalfOnce();
        } else {
            const uint32_t nextW = curW >> 1U;
            const uint32_t nextH = curH >> 1U;
            std::vector<uint8_t> down(static_cast<size_t>(nextW) * nextH * bpp);
            if (bpp == 1U) {
                DownscaleR8Half(compactPixels->data(), curW, curH, down.data());
            } else {
                DownscaleRg8Half(compactPixels->data(), curW, curH, down.data());
            }
            *compactPixels = std::move(down);
            curW = nextW;
            curH = nextH;
        }
    }
#endif
    if (pixelFormat == AzaharTexturePixelFormat::Rgba8 && decoded != nullptr) {
        pixels = std::make_shared<std::vector<uint8_t>>(decoded.get(), decoded.get() + static_cast<size_t>(byteCount));
        decoded.reset();
    }
    width = static_cast<int>(curW);
    height = static_cast<int>(curH);

    // Azahar flips PNGs into its bottom-left OpenGL staging layout. The
    // native NRI/Vulkan decoder already matches the on-disk dump layout,
    // so only packs that explicitly disable Azahar's flip need conversion.
    if (!indexed.FlipPngFiles) {
        if (pixelFormat == AzaharTexturePixelFormat::Rgba8) {
            FlipRows(*pixels, curW, curH, 4U);
        } else {
            FlipRows(*compactPixels, curW, curH, bpp);
        }
    }

    std::shared_ptr<std::vector<std::vector<uint8_t>>> extraMips;
    std::shared_ptr<std::vector<std::vector<uint8_t>>> compactExtraMips;
    if (generateMipmaps && (curW > 1U || curH > 1U)) {
        constexpr uint32_t kMaxReplacementMipLevels = 12U;
        auto mipsOut = std::make_shared<std::vector<std::vector<uint8_t>>>();
        const uint8_t* prevData =
            pixelFormat == AzaharTexturePixelFormat::Rgba8 ? pixels->data() : compactPixels->data();
        uint32_t prevW = curW;
        uint32_t prevH = curH;
        while ((prevW > 1U || prevH > 1U) && (1U + mipsOut->size()) < kMaxReplacementMipLevels) {
            const uint32_t nextW = std::max<uint32_t>(1U, prevW >> 1U);
            const uint32_t nextH = std::max<uint32_t>(1U, prevH >> 1U);
            std::vector<uint8_t> mip(static_cast<size_t>(nextW) * nextH * bpp);
            if (bpp == 4U) {
                DownscaleRgba8Half(prevData, prevW, prevH, mip.data());
            } else if (bpp == 2U) {
                DownscaleRg8Half(prevData, prevW, prevH, mip.data());
            } else {
                DownscaleR8Half(prevData, prevW, prevH, mip.data());
            }
            mipsOut->push_back(std::move(mip));
            prevData = mipsOut->back().data();
            prevW = nextW;
            prevH = nextH;
        }
        if (pixelFormat == AzaharTexturePixelFormat::Rgba8) {
            extraMips = std::move(mipsOut);
        } else {
            compactExtraMips = std::move(mipsOut);
        }
    }

    auto replacement = std::make_shared<AzaharTextureReplacement>();
    replacement->Width = curW;
    replacement->Height = curH;
    replacement->NativeHash = hash;
    replacement->Format = pixelFormat;
#if defined(__SWITCH__)
    // Switch deko3d never inspects PixelContentHash; skip hashing up to 8 MiB per texture.
    replacement->PixelContentHash = 0U;
#else
    replacement->PixelContentHash =
        AzaharCityHash64(pixelFormat == AzaharTexturePixelFormat::Rgba8 ? std::span<const uint8_t>(*pixels)
                                                                        : std::span<const uint8_t>(*compactPixels));
#endif
    replacement->Generation = generation;
    replacement->UseNewHash = indexed.UseNewHash;
    replacement->PendingAlphaGlyphPatch = IsAlphaAtlasNativeFormat(nativeFormat) && nativeBytes.empty();
    replacement->GenerateMipmaps = generateMipmaps;
    replacement->CompactFormats = compactFormats;
    replacement->Rgba8 = std::move(pixels);
    replacement->ExtraMipsRgba8 = std::move(extraMips);
    replacement->CompactPixels = std::move(compactPixels);
    replacement->CompactExtraMips = std::move(compactExtraMips);
    replacement->SourcePath = indexed.Path;
    replacement->SourceId = sourceId;
    return replacement;
}

struct DumpJob {
    uint64_t Hash = 0;
    uint32_t Width = 0;
    uint32_t Height = 0;
    std::filesystem::path Destination;
    std::vector<uint8_t> Rgba8;
};

struct LoadJob {
    uint64_t Hash = 0;
    uint64_t Generation = 0;
    bool GenerateMipmaps = false;
    bool CompactFormats = false;
    bool UseNewHash = true;
    uint8_t DownscaleShift = 0U;
    uint16_t NativeWidth = 0U;
    uint16_t NativeHeight = 0U;
    uint8_t NativeFormat = 0xFFU;
    std::vector<uint8_t> NativeBytes;
    uint64_t SourceId = 0U;
    IndexedTexture Texture;
    bool MaterialFlipPngFiles = true;
    std::optional<IndexedAzaharPbrMaterial> Material;
    AzaharMaterialIdentity Identity;
    std::shared_ptr<std::promise<AzaharImageLoadResult>> EditorImage;
    std::shared_ptr<const AzaharTextureReplacement> DeferredPatchBase;
    bool IsBootPrewarm = false;
};

struct BootPrewarmEntry {
    uint64_t Hash = 0U;
    bool UseNewHash = true;
    uint16_t Width = 0U;
    uint16_t Height = 0U;
    uint8_t NativeFormat = 0xFFU;

    bool operator==(const BootPrewarmEntry&) const = default;
};

constexpr size_t kMaxBootPrewarmEntries = 160U;

std::vector<BootPrewarmEntry> ReadBootPrewarmManifest(const std::filesystem::path& path) noexcept {
    std::vector<BootPrewarmEntry> entries;
    if (path.empty()) {
        return entries;
    }
    try {
        std::ifstream in(path);
        if (!in) {
            return entries;
        }
        std::string header;
        if (!std::getline(in, header) || TrimAscii(header) != "v1") {
            return entries;
        }
        std::unordered_set<uint64_t> seen;
        std::string line;
        while (entries.size() < kMaxBootPrewarmEntries && std::getline(in, line)) {
            uint64_t hash = 0U;
            unsigned useNew = 1U;
            unsigned width = 0U;
            unsigned height = 0U;
            unsigned fmt = 0xFFU;
            if (std::sscanf(line.c_str(), "%llx %u %u %u %u",
                            reinterpret_cast<unsigned long long*>(&hash),
                            &useNew, &width, &height, &fmt) == 5 &&
                hash != 0U && seen.insert(hash).second) {
                entries.push_back({
                    hash,
                    useNew != 0U,
                    static_cast<uint16_t>(std::min<unsigned>(width, 65535U)),
                    static_cast<uint16_t>(std::min<unsigned>(height, 65535U)),
                    static_cast<uint8_t>(std::min<unsigned>(fmt, 255U)),
                });
            }
        }
    } catch (...) {
        entries.clear();
    }
    return entries;
}

void WriteBootPrewarmManifest(const std::filesystem::path& path,
                              const std::vector<BootPrewarmEntry>& entries) noexcept {
    if (path.empty() || entries.empty()) {
        return;
    }
    try {
        std::error_code ec;
        if (path.has_parent_path()) {
            std::filesystem::create_directories(path.parent_path(), ec);
        }
        std::filesystem::path tmp = path;
        tmp += ".tmp";
        {
            std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
            if (!out) {
                return;
            }
            out << "v1\n";
            char buf[96];
            for (const BootPrewarmEntry& e : entries) {
                const int n = std::snprintf(buf, sizeof(buf), "%016llx %u %u %u %u\n",
                                            static_cast<unsigned long long>(e.Hash),
                                            e.UseNewHash ? 1U : 0U,
                                            static_cast<unsigned>(e.Width),
                                            static_cast<unsigned>(e.Height),
                                            static_cast<unsigned>(e.NativeFormat));
                if (n > 0) {
                    out.write(buf, n);
                }
            }
            out.flush();
            if (!out) {
                return;
            }
        }
        std::filesystem::rename(tmp, path, ec);
        if (ec) {
            std::filesystem::remove(path, ec);
            ec.clear();
            std::filesystem::rename(tmp, path, ec);
        }
    } catch (...) {
    }
}

TextureColorTransformHooks& MutableTextureColorTransformHooks() noexcept {
    static TextureColorTransformHooks hooks{};
    return hooks;
}

} // namespace

void DownscaleRgba8Half(const uint8_t* src, uint32_t srcW, uint32_t srcH, uint8_t* dst) noexcept {
    if (src == nullptr || dst == nullptr || srcW == 0U || srcH == 0U) {
        return;
    }
    const uint32_t dstW = std::max<uint32_t>(1U, srcW >> 1U);
    const uint32_t dstH = std::max<uint32_t>(1U, srcH >> 1U);
    const size_t srcRowBytes = static_cast<size_t>(srcW) * 4U;
    const size_t dstRowBytes = static_cast<size_t>(dstW) * 4U;
    for (uint32_t y = 0U; y < dstH; ++y) {
        const uint32_t sy0 = std::min(y * 2U, srcH - 1U);
        const uint32_t sy1 = std::min(y * 2U + 1U, srcH - 1U);
        const uint8_t* row0 = src + static_cast<size_t>(sy0) * srcRowBytes;
        const uint8_t* row1 = src + static_cast<size_t>(sy1) * srcRowBytes;
        uint8_t* dstRow = dst + static_cast<size_t>(y) * dstRowBytes;
        uint32_t x = 0U;
#if defined(__aarch64__) && defined(__ARM_NEON)
        if (srcW >= 2U) {
            const uint32_t simdEnd = dstW & ~3U;
            for (; x < simdEnd; x += 4U) {
                const uint32x4x2_t r0 = vld2q_u32(reinterpret_cast<const uint32_t*>(row0 + static_cast<size_t>(x) * 8U));
                const uint32x4x2_t r1 = vld2q_u32(reinterpret_cast<const uint32_t*>(row1 + static_cast<size_t>(x) * 8U));
                const uint8x16_t a0 = vreinterpretq_u8_u32(r0.val[0]);
                const uint8x16_t a1 = vreinterpretq_u8_u32(r0.val[1]);
                const uint8x16_t b0 = vreinterpretq_u8_u32(r1.val[0]);
                const uint8x16_t b1 = vreinterpretq_u8_u32(r1.val[1]);
                const uint16x8_t sumLo = vaddq_u16(
                    vaddl_u8(vget_low_u8(a0), vget_low_u8(a1)),
                    vaddl_u8(vget_low_u8(b0), vget_low_u8(b1)));
                const uint16x8_t sumHi = vaddq_u16(
                    vaddl_high_u8(a0, a1),
                    vaddl_high_u8(b0, b1));
                const uint8x16_t avg = vcombine_u8(vrshrn_n_u16(sumLo, 2), vrshrn_n_u16(sumHi, 2));
                vst1q_u8(dstRow + static_cast<size_t>(x) * 4U, avg);
            }
        }
#endif
        for (; x < dstW; ++x) {
            const uint32_t sx0 = std::min(x * 2U, srcW - 1U);
            const uint32_t sx1 = std::min(x * 2U + 1U, srcW - 1U);
            const uint8_t* p00 = row0 + static_cast<size_t>(sx0) * 4U;
            const uint8_t* p10 = row0 + static_cast<size_t>(sx1) * 4U;
            const uint8_t* p01 = row1 + static_cast<size_t>(sx0) * 4U;
            const uint8_t* p11 = row1 + static_cast<size_t>(sx1) * 4U;
            uint8_t* out = dstRow + static_cast<size_t>(x) * 4U;
            for (uint32_t c = 0U; c < 4U; ++c) {
                out[c] = static_cast<uint8_t>(
                    (static_cast<uint32_t>(p00[c]) + p10[c] + p01[c] + p11[c] + 2U) >> 2U);
            }
        }
    }
}

void DownscaleR8Half(const uint8_t* src, uint32_t srcW, uint32_t srcH, uint8_t* dst) noexcept {
    if (src == nullptr || dst == nullptr || srcW == 0U || srcH == 0U) {
        return;
    }
    const uint32_t dstW = std::max<uint32_t>(1U, srcW >> 1U);
    const uint32_t dstH = std::max<uint32_t>(1U, srcH >> 1U);
    for (uint32_t y = 0U; y < dstH; ++y) {
        const uint32_t sy0 = std::min(y * 2U, srcH - 1U);
        const uint32_t sy1 = std::min(y * 2U + 1U, srcH - 1U);
        const uint8_t* row0 = src + static_cast<size_t>(sy0) * srcW;
        const uint8_t* row1 = src + static_cast<size_t>(sy1) * srcW;
        uint8_t* dstRow = dst + static_cast<size_t>(y) * dstW;
        uint32_t x = 0U;
#if defined(__aarch64__) && defined(__ARM_NEON)
        if (srcW >= 2U) {
            const uint32_t simdEnd = dstW & ~7U;
            for (; x < simdEnd; x += 8U) {
                const uint8x8x2_t r0 = vld2_u8(row0 + static_cast<size_t>(x) * 2U);
                const uint8x8x2_t r1 = vld2_u8(row1 + static_cast<size_t>(x) * 2U);
                const uint16x8_t sum = vaddq_u16(
                    vaddl_u8(r0.val[0], r0.val[1]),
                    vaddl_u8(r1.val[0], r1.val[1]));
                vst1_u8(dstRow + x, vrshrn_n_u16(sum, 2));
            }
        }
#endif
        for (; x < dstW; ++x) {
            const uint32_t sx0 = std::min(x * 2U, srcW - 1U);
            const uint32_t sx1 = std::min(x * 2U + 1U, srcW - 1U);
            dstRow[x] = static_cast<uint8_t>(
                (static_cast<uint32_t>(row0[sx0]) + row0[sx1] + row1[sx0] + row1[sx1] + 2U) >> 2U);
        }
    }
}

void DownscaleRg8Half(const uint8_t* src, uint32_t srcW, uint32_t srcH, uint8_t* dst) noexcept {
    if (src == nullptr || dst == nullptr || srcW == 0U || srcH == 0U) {
        return;
    }
    const uint32_t dstW = std::max<uint32_t>(1U, srcW >> 1U);
    const uint32_t dstH = std::max<uint32_t>(1U, srcH >> 1U);
    const size_t srcRowBytes = static_cast<size_t>(srcW) * 2U;
    const size_t dstRowBytes = static_cast<size_t>(dstW) * 2U;
    for (uint32_t y = 0U; y < dstH; ++y) {
        const uint32_t sy0 = std::min(y * 2U, srcH - 1U);
        const uint32_t sy1 = std::min(y * 2U + 1U, srcH - 1U);
        const uint8_t* row0 = src + static_cast<size_t>(sy0) * srcRowBytes;
        const uint8_t* row1 = src + static_cast<size_t>(sy1) * srcRowBytes;
        uint8_t* dstRow = dst + static_cast<size_t>(y) * dstRowBytes;
        uint32_t x = 0U;
#if defined(__aarch64__) && defined(__ARM_NEON)
        if (srcW >= 2U) {
            const uint32_t simdEnd = dstW & ~7U;
            for (; x < simdEnd; x += 8U) {
                const uint16x8x2_t r0 = vld2q_u16(reinterpret_cast<const uint16_t*>(row0 + static_cast<size_t>(x) * 4U));
                const uint16x8x2_t r1 = vld2q_u16(reinterpret_cast<const uint16_t*>(row1 + static_cast<size_t>(x) * 4U));
                const uint8x16_t a0 = vreinterpretq_u8_u16(r0.val[0]);
                const uint8x16_t a1 = vreinterpretq_u8_u16(r0.val[1]);
                const uint8x16_t b0 = vreinterpretq_u8_u16(r1.val[0]);
                const uint8x16_t b1 = vreinterpretq_u8_u16(r1.val[1]);
                const uint16x8_t sumLo = vaddq_u16(
                    vaddl_u8(vget_low_u8(a0), vget_low_u8(a1)),
                    vaddl_u8(vget_low_u8(b0), vget_low_u8(b1)));
                const uint16x8_t sumHi = vaddq_u16(
                    vaddl_high_u8(a0, a1),
                    vaddl_high_u8(b0, b1));
                vst1q_u8(dstRow + static_cast<size_t>(x) * 2U,
                         vcombine_u8(vrshrn_n_u16(sumLo, 2), vrshrn_n_u16(sumHi, 2)));
            }
        }
#endif
        for (; x < dstW; ++x) {
            const uint32_t sx0 = std::min(x * 2U, srcW - 1U);
            const uint32_t sx1 = std::min(x * 2U + 1U, srcW - 1U);
            const uint8_t* p00 = row0 + static_cast<size_t>(sx0) * 2U;
            const uint8_t* p10 = row0 + static_cast<size_t>(sx1) * 2U;
            const uint8_t* p01 = row1 + static_cast<size_t>(sx0) * 2U;
            const uint8_t* p11 = row1 + static_cast<size_t>(sx1) * 2U;
            uint8_t* out = dstRow + static_cast<size_t>(x) * 2U;
            out[0] = static_cast<uint8_t>(
                (static_cast<uint32_t>(p00[0]) + p10[0] + p01[0] + p11[0] + 2U) >> 2U);
            out[1] = static_cast<uint8_t>(
                (static_cast<uint32_t>(p00[1]) + p10[1] + p01[1] + p11[1] + 2U) >> 2U);
        }
    }
}

AzaharTexturePixelFormat ClassifyRgba8CompactFormat(std::span<const uint8_t> rgba8,
                                                    bool alphaOnlyNative) noexcept {
    if (rgba8.empty() || (rgba8.size() & 3U) != 0U) {
        return AzaharTexturePixelFormat::Rgba8;
    }
    const size_t pixelCount = rgba8.size() >> 2U;
    const uint8_t* ptr = rgba8.data();
    bool allRgbZero = true;
    bool allRgbMax = true;
    bool allAlphaOpaque = true;
    bool sawVisiblePixel = false;
    // Alpha-only native formats (A4 / A8) return RGB=(0,0,0) on hardware.
    // Upscaled HD pack PNGs often carry faint upscaler chroma jitter on low-alpha
    // fringe pixels (e.g. unpremultiply garbage at a<32) or near-black / near-white
    // strokes; tolerate those small deviations so alpha font atlases compact to
    // lossless 1-bpp R8Alpha / R8WhiteAlpha with clean mipmaps and zero RGB bleed.
    constexpr uint8_t kAlphaFringeThreshold = 32U;
    constexpr uint8_t kAlphaOnlyNearBlackMax = 32U;
    constexpr uint8_t kAlphaOnlyNearWhiteMin = 224U;
    constexpr uint8_t kAlphaOnlyChromaTolerance = 24U;
    for (size_t i = 0U; i < pixelCount; ++i) {
        const uint8_t r = ptr[0];
        const uint8_t g = ptr[1];
        const uint8_t b = ptr[2];
        const uint8_t a = ptr[3];
        ptr += 4U;
        if (a != 255U) {
            allAlphaOpaque = false;
        }
        if (alphaOnlyNative) {
            if (a < kAlphaFringeThreshold) {
                continue;
            }
            sawVisiblePixel = true;
            const uint8_t maxC = std::max({r, g, b});
            const uint8_t minC = std::min({r, g, b});
            if (static_cast<uint8_t>(maxC - minC) > kAlphaOnlyChromaTolerance) {
                return AzaharTexturePixelFormat::Rgba8;
            }
            if (maxC > kAlphaOnlyNearBlackMax) {
                allRgbZero = false;
            }
            if (minC < kAlphaOnlyNearWhiteMin) {
                allRgbMax = false;
            }
            if (!allRgbZero && !allRgbMax) {
                return AzaharTexturePixelFormat::Rgba8;
            }
            continue;
        }
        sawVisiblePixel = true;
        if (r != g || g != b) {
            return AzaharTexturePixelFormat::Rgba8;
        }
        if (r != 0U) {
            allRgbZero = false;
        }
        if (r != 255U) {
            allRgbMax = false;
        }
    }
    if (!sawVisiblePixel || allRgbZero) {
        return AzaharTexturePixelFormat::R8Alpha;
    }
    if (allRgbMax) {
        return AzaharTexturePixelFormat::R8WhiteAlpha;
    }
    if (allAlphaOpaque) {
        return AzaharTexturePixelFormat::R8Luminance;
    }
    return AzaharTexturePixelFormat::Rg8LuminanceAlpha;
}

void CompactRgba8ToFormat(std::span<const uint8_t> rgba8, AzaharTexturePixelFormat format,
                          std::vector<uint8_t>& out) {
    const size_t pixelCount = rgba8.size() >> 2U;
    const uint8_t* src = rgba8.data();
    switch (format) {
        case AzaharTexturePixelFormat::R8Alpha:
        case AzaharTexturePixelFormat::R8WhiteAlpha:
            out.resize(pixelCount);
            for (size_t i = 0U; i < pixelCount; ++i) {
                out[i] = src[i * 4U + 3U];
            }
            break;
        case AzaharTexturePixelFormat::R8Luminance:
            out.resize(pixelCount);
            for (size_t i = 0U; i < pixelCount; ++i) {
                out[i] = src[i * 4U];
            }
            break;
        case AzaharTexturePixelFormat::Rg8LuminanceAlpha:
            out.resize(pixelCount * 2U);
            for (size_t i = 0U; i < pixelCount; ++i) {
                out[i * 2U + 0U] = src[i * 4U];
                out[i * 2U + 1U] = src[i * 4U + 3U];
            }
            break;
        case AzaharTexturePixelFormat::Rgba8:
            out.assign(rgba8.begin(), rgba8.end());
            break;
    }
}

void SetTextureColorTransformHooks(TextureColorTransformHooks hooks) noexcept {
    MutableTextureColorTransformHooks() = hooks;
}

const TextureColorTransformHooks& GetTextureColorTransformHooks() noexcept {
    return MutableTextureColorTransformHooks();
}

uint64_t AzaharCityHash64(std::span<const uint8_t> bytes) noexcept {
    return ::Fast::Renderer::ContentHash64(bytes);
}

uint64_t ComputeAzaharTextureHash(const AzaharTextureRequest& request, bool useNewHash, std::string* error) {
    if (error != nullptr) {
        error->clear();
    }
    try {
        if (request.NativeBytes.empty()) {
            throw std::runtime_error("Azahar texture hash requires native PICA bytes");
        }
        if (useNewHash) {
            return AzaharCityHash64(request.NativeBytes);
        }
        const auto legacy = MakeLegacyHashBytes(request);
        return AzaharCityHash64(legacy);
    } catch (const std::exception& exception) {
        if (error != nullptr) {
            *error = exception.what();
        }
        return 0U;
    }
}

std::string MakeAzaharTextureFilename(uint16_t width, uint16_t height, uint64_t hash, uint8_t nativeFormat,
                                      uint32_t mipLevel) {
    return "tex1_" + std::to_string(width) + "x" + std::to_string(height) + "_" + Hex16(hash) + "_" +
           std::to_string(nativeFormat) + "_mip" + std::to_string(mipLevel) + ".png";
}

std::vector<AzaharTexturePackPreference> ParseTexturePackPreferences(std::string_view text) {
    std::vector<AzaharTexturePackPreference> preferences;
    std::unordered_set<std::string> seen;
    size_t pos = 0U;
    while (pos <= text.size()) {
        const size_t newline = text.find('\n', pos);
        const std::string_view rawLine =
            (newline == std::string_view::npos) ? text.substr(pos) : text.substr(pos, newline - pos);
        std::string_view line = TrimAscii(rawLine);
        if (!line.empty() && line.front() != '#') {
            bool enabled = true;
            if (line.front() == '-') {
                enabled = false;
                line = TrimAscii(line.substr(1U));
            } else if (line.front() == '+') {
                enabled = true;
                line = TrimAscii(line.substr(1U));
            }
            if (!line.empty()) {
                std::string id(line);
                if (seen.insert(id).second) {
                    preferences.push_back({std::move(id), enabled});
                }
            }
        }
        if (newline == std::string_view::npos) {
            break;
        }
        pos = newline + 1U;
    }
    return preferences;
}

std::string SerializeTexturePackPreferences(std::span<const AzaharTexturePackPreference> preferences) {
    std::string output;
    std::unordered_set<std::string> seen;
    for (const auto& pref : preferences) {
        const std::string_view id = TrimAscii(pref.Id);
        if (id.empty()) {
            continue;
        }
        if (!seen.emplace(id).second) {
            continue;
        }
        output.push_back(pref.Enabled ? '+' : '-');
        output.append(id);
        output.push_back('\n');
    }
    return output;
}

class AzaharTexturePackRuntime::Impl {
  public:
    Impl() {
        mWorker = std::thread([this] { WorkerMain(); });
#if defined(__SWITCH__)
        mDecodeWorker = std::thread([this] { DecodeWorkerMain(); });
#endif
    }
    ~Impl() {
        std::filesystem::path prewarmPathToFlush;
        std::vector<BootPrewarmEntry> prewarmEntriesToFlush;
        {
            std::scoped_lock lock(mMutex);
            mStopping = true;
            if (!mPrewarmCachePath.empty() && !mObservedBootPrewarm.empty() &&
                mObservedBootPrewarm != mSavedBootPrewarm) {
                prewarmPathToFlush = mPrewarmCachePath;
                prewarmEntriesToFlush = mObservedBootPrewarm;
                mSavedBootPrewarm = mObservedBootPrewarm;
                mPrewarmWriteRequested = false;
            }
        }
        mWorkAvailable.notify_all();
        if (mDecodeWorker.joinable()) {
            mDecodeWorker.join();
        }
        mWorker.join();
        if (!prewarmPathToFlush.empty() && !prewarmEntriesToFlush.empty()) {
            WriteBootPrewarmManifest(prewarmPathToFlush, prewarmEntriesToFlush);
        }
    }

    void Configure(AzaharTexturePackConfiguration configuration) {
        configuration = NormalizeConfiguration(std::move(configuration));
        std::scoped_lock lock(mMutex);
        if (mConfigured && configuration == mConfiguration) return;
        mConfiguration = std::move(configuration);
        mConfigured = true;
        mConfiguredAtomic.store(true, std::memory_order_release);
        mLoadCustomAtomic.store(mConfiguration.LoadCustomTextures, std::memory_order_release);
        if (mConfiguration.LoadCustomTextures) {
            mBootPrewarmPendingIndex.store(true, std::memory_order_release);
            mBootPrewarmTotal.store(0U, std::memory_order_release);
            mBootPrewarmDone.store(0U, std::memory_order_release);
        } else {
            mBootPrewarmPendingIndex.store(false, std::memory_order_release);
            mBootPrewarmTotal.store(0U, std::memory_order_release);
            mBootPrewarmDone.store(0U, std::memory_order_release);
        }
        BumpGenerationLocked();
        ++mMaterialRevision;
        mPreview.reset();
        mPreviewSeamStatus.clear();
        mIndexReady = false;
        mIndexReadyAtomic.store(false, std::memory_order_release);
        mHasModernTexturesAtomic.store(false, std::memory_order_release);
        mHasLegacyTexturesAtomic.store(false, std::memory_order_release);
        mHasIndexedTexturesAtomic.store(false, std::memory_order_release);
        mDiscoveredPacks.clear();
        mModernIndex.clear();
        mLegacyIndex.clear();
        mHasAutoHashTextures = false;
        mMaterialIndex.clear();
        mReplacementCache.clear();
        SyncLoadedTexturesLocked();
        mMaterialCache.clear();
        mPendingLoadGenerations.clear();
        mPendingAlphaPatchHashes.clear();
        mPendingMaterialGenerations.clear();
        mFailedLoadHashes.clear();
        mFailedMaterialHashes.clear();
        mDumpedHashes.clear();
        const auto title = Hex16(mConfiguration.TitleId);
        mLoadDirectory = mConfiguration.LoadDirectory.empty()
            ? mConfiguration.UserDirectory / "load" / "textures" / title : mConfiguration.LoadDirectory;
        mDumpDirectory = mConfiguration.DumpDirectory.empty()
            ? mConfiguration.UserDirectory / "dump" / "textures" / title : mConfiguration.DumpDirectory;
        if (mPrewarmCachePath != mConfiguration.PrewarmCachePath) {
            mPrewarmCachePath = mConfiguration.PrewarmCachePath;
            mObservedBootPrewarm.clear();
            mSavedBootPrewarm.clear();
            mBootPrewarmQueued = false;
            RebuildBootPrewarmHashSetLocked();
        }
        InvalidateScanLocked();
        RequestRebuildLocked();
    }

    void Reload() {
        std::scoped_lock lock(mMutex);
        if (mConfigured) {
            // The files may have changed: walk the folder again, and let no
            // texture pass as unchanged against the scan before.
            InvalidateScanLocked();
            RequestRebuildLocked();
        }
    }

    void SetDownscaleShift(uint8_t shift) {
        shift = std::min<uint8_t>(shift, 2U);
        std::scoped_lock lock(mMutex);
        if (mConfiguration.DownscaleShift == shift) return;
        mConfiguration.DownscaleShift = shift;
        BumpGenerationLocked();
        ++mMaterialRevision;
        mReplacementCache.clear();
        SyncLoadedTexturesLocked();
        mMaterialCache.clear();
        mPendingLoadGenerations.clear();
        mPendingAlphaPatchHashes.clear();
        mPendingMaterialGenerations.clear();
        mFailedLoadHashes.clear();
        mFailedMaterialHashes.clear();
    }

    uint8_t DownscaleShift() const {
        std::scoped_lock lock(mMutex);
        return mConfiguration.DownscaleShift;
    }

    void SetPackPreferences(std::vector<AzaharTexturePackPreference> preferences) {
        std::vector<AzaharTexturePackPreference> normalized;
        normalized.reserve(preferences.size());
        std::unordered_set<std::string> seen;
        for (auto& pref : preferences) {
            const std::string_view trimmed = TrimAscii(pref.Id);
            if (trimmed.empty()) {
                continue;
            }
            std::string id(trimmed);
            if (seen.insert(id).second) {
                normalized.push_back({std::move(id), pref.Enabled});
            }
        }
        std::scoped_lock lock(mMutex);
        if (normalized == mPackPreferences) return;
        mPackPreferences = std::move(normalized);
        ReorderDiscoveredPacksLocked();
        BumpGenerationLocked();
        ++mMaterialRevision;
        mReplacementCache.clear();
        SyncLoadedTexturesLocked();
        mMaterialCache.clear();
        mPendingLoadGenerations.clear();
        mPendingAlphaPatchHashes.clear();
        mPendingMaterialGenerations.clear();
        mFailedLoadHashes.clear();
        mFailedMaterialHashes.clear();
        if (mConfigured) {
            mIndexReady = false;
            mIndexReadyAtomic.store(false, std::memory_order_release);
            RequestRebuildLocked();
        }
    }

    std::vector<AzaharDiscoveredTexturePack> DiscoveredPacks() const {
        std::scoped_lock lock(mMutex);
        return mDiscoveredPacks;
    }

    void SetBootPrewarmSeeds(std::span<const AzaharBootPrewarmSeed> seeds) {
        std::vector<BootPrewarmEntry> entries;
        entries.reserve(std::min(seeds.size(), kMaxBootPrewarmEntries));
        std::unordered_set<uint64_t> seen;
        for (const auto& s : seeds) {
            if (entries.size() >= kMaxBootPrewarmEntries) break;
            if (s.Hash != 0U && seen.insert(s.Hash).second) {
                entries.push_back({s.Hash, s.UseNewHash, s.Width, s.Height, s.NativeFormat});
            }
        }
        std::scoped_lock lock(mMutex);
        mBootPrewarmSeeds = std::move(entries);
        RebuildBootPrewarmHashSetLocked();
    }

    bool IsBootPrewarmHash(uint64_t hash) const noexcept {
        if (hash == 0U || !mHasBootPrewarmHashesAtomic.load(std::memory_order_acquire)) {
            return false;
        }
        std::scoped_lock lock(mMutex);
        if (mBootPrewarmHashes.contains(hash)) {
            return true;
        }
        if (!mHashAliases.empty()) {
            if (const auto canonical = FindAliasLocked(hash); canonical.has_value()) {
                return mBootPrewarmHashes.contains(*canonical);
            }
        }
        return false;
    }

    bool BootPrewarmProgress(uint32_t& outDone, uint32_t& outTotal) const noexcept {
        if (!mConfiguredAtomic.load(std::memory_order_acquire) ||
            !mLoadCustomAtomic.load(std::memory_order_acquire)) {
            outDone = 0U;
            outTotal = 0U;
            return false;
        }
        if (mBootPrewarmPendingIndex.load(std::memory_order_acquire)) {
            outDone = 0U;
            outTotal = 1U;
            return true;
        }
        const uint32_t total = mBootPrewarmTotal.load(std::memory_order_acquire);
        const uint32_t done = mBootPrewarmDone.load(std::memory_order_acquire);
        if (total > 0U && done < total) {
            outDone = done;
            outTotal = total;
            return true;
        }
        outDone = total;
        outTotal = total;
        return false;
    }

    void SetHashAliases(std::span<const AzaharTextureHashAlias> aliases) {
        std::vector<AzaharTextureHashAlias> sorted(aliases.begin(), aliases.end());
        std::stable_sort(sorted.begin(), sorted.end(),
                         [](const AzaharTextureHashAlias& a, const AzaharTextureHashAlias& b) noexcept {
                             return a.SourceHash < b.SourceHash;
                         });
        sorted.erase(
            std::unique(sorted.begin(), sorted.end(),
                        [](const AzaharTextureHashAlias& a, const AzaharTextureHashAlias& b) noexcept {
                            return a.SourceHash == b.SourceHash;
                        }),
            sorted.end());
        std::scoped_lock lock(mMutex);
        mHashAliases = std::move(sorted);
        mHasHashAliasesAtomic.store(!mHashAliases.empty(), std::memory_order_release);
    }

    uint64_t ResolveHashAlias(uint64_t hash) const noexcept {
        if (!mHasHashAliasesAtomic.load(std::memory_order_acquire)) {
            return hash;
        }
        std::scoped_lock lock(mMutex);
        if (const auto canonical = FindAliasLocked(hash); canonical.has_value()) {
            return *canonical;
        }
        return hash;
    }

    std::shared_ptr<const AzaharTextureReplacement> ResolveOverlayRgba8(const AzaharTextureRequest& request) const {
        bool hasModern = false;
        bool hasLegacy = false;
        bool hasAutoHash = false;
        bool defaultUseNewHash = true;
        uint64_t generation = 0U;
        {
            std::scoped_lock lock(mMutex);
            if (!mConfigured || !mIndexReady || !mConfiguration.LoadCustomTextures) {
                return nullptr;
            }
            hasModern = !mModernIndex.empty();
            hasLegacy = !mLegacyIndex.empty();
            hasAutoHash = mHasAutoHashTextures;
            defaultUseNewHash = mUseNewHash;
            generation = mGeneration;
        }
        std::optional<uint64_t> modern;
        std::optional<uint64_t> legacy;
        const bool needModern = hasModern || hasAutoHash || (!hasLegacy && defaultUseNewHash);
        const bool canLegacy = !(request.NativeFormat >= 5U && request.NativeRgba8.empty());
        const bool needLegacy = canLegacy && (hasLegacy || (!hasModern && !defaultUseNewHash));
        if (needModern) {
            std::string err;
            const uint64_t h = ComputeAzaharTextureHash(request, true, &err);
            if (err.empty()) {
                modern = h;
            }
        }
        if (needLegacy) {
            std::string err;
            const uint64_t h = ComputeAzaharTextureHash(request, false, &err);
            if (err.empty()) {
                legacy = h;
            }
        }
        IndexedTexture chosenTexture{};
        uint64_t chosenHash = 0U;
        bool found = false;
        {
            std::scoped_lock lock(mMutex);
            if (generation != mGeneration || !mConfiguration.LoadCustomTextures) {
                return nullptr;
            }
            const auto lookupIn = [&](const std::unordered_map<uint64_t, IndexedTexture>& table,
                                      std::optional<uint64_t> rawHash) -> std::pair<uint64_t, const IndexedTexture*> {
                if (!rawHash.has_value() || table.empty()) {
                    return {0U, nullptr};
                }
                if (const auto it = table.find(*rawHash); it != table.end()) {
                    return {*rawHash, &it->second};
                }
                if (!mHashAliases.empty()) {
                    if (const auto canonical = FindAliasLocked(*rawHash); canonical.has_value()) {
                        if (const auto it = table.find(*canonical); it != table.end()) {
                            return {*canonical, &it->second};
                        }
                    }
                }
                return {0U, nullptr};
            };
            const auto consider = [&](std::pair<uint64_t, const IndexedTexture*> cand) {
                if (cand.second == nullptr) {
                    return;
                }
                if (!found || cand.second->Priority < chosenTexture.Priority) {
                    chosenHash = cand.first;
                    chosenTexture = *cand.second;
                    found = true;
                }
            };
            consider(lookupIn(mLegacyIndex, legacy));
            consider(lookupIn(mModernIndex, modern));
            if (hasAutoHash && modern.has_value()) {
                const auto cand = lookupIn(mLegacyIndex, modern);
                if (cand.second != nullptr && cand.second->AcceptsModernHash) {
                    consider(cand);
                }
            }
        }
        if (!found) {
            return nullptr;
        }
        try {
            return DecodeReplacement(chosenTexture, chosenHash, generation, false, 0U, request.Width, request.Height,
                                     false, 0U);
        } catch (...) {
            return nullptr;
        }
    }

    std::shared_ptr<const AzaharTextureReplacement> ResolveAndMaybeDump(const AzaharTextureRequest& request) {
        WaitForPendingLoads();
        const auto result = ResolveOrQueue(request);
        if (result.State == AzaharTextureResolveState::Ready) {
            return result.Replacement;
        }
        if (result.State != AzaharTextureResolveState::Pending) {
            return nullptr;
        }
        WaitForPendingLoads();
        return PollQueued(result.NativeHash).Replacement;
    }

    AzaharTextureResolveResult ResolveOrQueue(const AzaharTextureRequest& request) {
        bool dumpEnabled = false;
        bool loadEnabled = false;
        bool dumpUsesNewHash = true;
        bool defaultUseNewHash = true;
        bool hasModern = false;
        bool hasLegacy = false;
        bool hasAutoHash = false;
        uint64_t generation = 0U;
        std::filesystem::path dumpDirectory;
        {
            std::scoped_lock lock(mMutex);
            if (!mConfigured) return {};
            if (!mIndexReady) return {AzaharTextureResolveState::Pending, 0U, nullptr};
            dumpEnabled = mConfiguration.DumpTextures;
            loadEnabled = mConfiguration.LoadCustomTextures;
            dumpUsesNewHash = mDumpUsesNewHash;
            defaultUseNewHash = mUseNewHash;
            hasModern = !mModernIndex.empty();
            hasLegacy = !mLegacyIndex.empty();
            hasAutoHash = mHasAutoHashTextures;
            generation = mGeneration;
            if (dumpEnabled) dumpDirectory = mDumpDirectory;
        }
        std::string error;
        std::optional<uint64_t> modern, legacy;
        const auto computeHash = [&](bool modernMode, std::string* errOut) -> std::optional<uint64_t> {
            auto& slot = modernMode ? modern : legacy;
            if (!slot.has_value()) {
                std::string localError;
                const uint64_t computed = ComputeAzaharTextureHash(request, modernMode, &localError);
                if (!localError.empty()) {
                    if (errOut != nullptr) {
                        *errOut = std::move(localError);
                    }
                    return std::nullopt;
                }
                slot = computed;
            }
            return slot;
        };
        if (dumpEnabled) {
            const auto dumpHash = computeHash(dumpUsesNewHash, &error);
            if (dumpHash.has_value()) QueueDump(request, *dumpHash, generation, dumpDirectory);
        }
        if (!error.empty()) {
            SetError(std::move(error));
            return {AzaharTextureResolveState::Failed, 0U, nullptr};
        }
        if (!loadEnabled) {
            const auto hash = computeHash(defaultUseNewHash, &error);
            if (!error.empty() || !hash.has_value()) {
                SetError(std::move(error));
                return {AzaharTextureResolveState::Failed, 0U, nullptr};
            }
            return {AzaharTextureResolveState::Disabled, *hash, nullptr, true, defaultUseNewHash};
        }

        const bool needModern = hasModern || hasAutoHash || (!hasLegacy && defaultUseNewHash);
        const bool canLegacy = !(request.NativeFormat >= 5U && request.NativeRgba8.empty());
        const bool needLegacy = canLegacy && (hasLegacy || (!hasModern && !defaultUseNewHash));
        if (needModern) {
            (void)computeHash(true, &error);
            if (!error.empty()) {
                SetError(std::move(error));
                return {AzaharTextureResolveState::Failed, 0U, nullptr};
            }
        }
        if (needLegacy) {
            std::string legacyError;
            (void)computeHash(false, &legacyError);
            if (!legacyError.empty() && !modern.has_value()) {
                SetError(std::move(legacyError));
                return {AzaharTextureResolveState::Failed, 0U, nullptr};
            }
        }

        std::unique_lock lock(mMutex);
        if (generation != mGeneration || !mConfiguration.LoadCustomTextures) return {};

        struct LookupMatch {
            uint64_t LookupHash = 0U;
            const IndexedTexture* Indexed = nullptr;
        };
        const auto lookupIn = [&](const std::unordered_map<uint64_t, IndexedTexture>& table,
                                  std::optional<uint64_t> rawHash) -> LookupMatch {
            if (!rawHash.has_value() || table.empty()) {
                return {};
            }
            if (const auto it = table.find(*rawHash); it != table.end()) {
                return {*rawHash, &it->second};
            }
            if (!mHashAliases.empty()) {
                if (const auto canonical = FindAliasLocked(*rawHash); canonical.has_value()) {
                    if (const auto it = table.find(*canonical); it != table.end()) {
                        return {*canonical, &it->second};
                    }
                }
            }
            return {};
        };

        const LookupMatch modernMatch = lookupIn(mModernIndex, modern);
        const LookupMatch legacyMatch = lookupIn(mLegacyIndex, legacy);
        LookupMatch autoModernMatch;
        if (hasAutoHash && modern.has_value()) {
            const LookupMatch candidate = lookupIn(mLegacyIndex, modern);
            if (candidate.Indexed != nullptr && candidate.Indexed->AcceptsModernHash) {
                autoModernMatch = candidate;
            }
        }

        LookupMatch chosen;
        bool chosenUseNewHash = defaultUseNewHash;
        const auto consider = [&](const LookupMatch& candidate, bool useNewHash) noexcept {
            if (candidate.Indexed == nullptr) return;
            if (chosen.Indexed == nullptr || candidate.Indexed->Priority < chosen.Indexed->Priority) {
                chosen = candidate;
                chosenUseNewHash = useNewHash;
            }
        };
        consider(legacyMatch, false);
        consider(modernMatch, true);
        consider(autoModernMatch, true);

        if (chosen.Indexed == nullptr) {
            if (defaultUseNewHash && modern.has_value()) {
                return {AzaharTextureResolveState::Missing, *modern, nullptr, true, true};
            }
            if (!defaultUseNewHash && legacy.has_value()) {
                return {AzaharTextureResolveState::Missing, *legacy, nullptr, true, false};
            }
            if (modern.has_value()) {
                return {AzaharTextureResolveState::Missing, *modern, nullptr, true, true};
            }
            if (legacy.has_value()) {
                return {AzaharTextureResolveState::Missing, *legacy, nullptr, true, false};
            }
            return {AzaharTextureResolveState::Missing, 0U, nullptr, false, defaultUseNewHash};
        }

        const uint64_t lookupHash = chosen.LookupHash;
        const IndexedTexture& chosenTexture = *chosen.Indexed;
        if (mPreferSyncUiDecodeAtomic.load(std::memory_order_acquire) &&
            !mPrewarmCachePath.empty() &&
            mObservedBootPrewarm.size() < kMaxBootPrewarmEntries) {
            bool alreadySeen = false;
            for (const BootPrewarmEntry& existing : mObservedBootPrewarm) {
                if (existing.Hash == lookupHash) {
                    alreadySeen = true;
                    break;
                }
            }
            if (!alreadySeen) {
                mObservedBootPrewarm.push_back({
                    lookupHash,
                    chosenUseNewHash,
                    request.Width,
                    request.Height,
                    request.NativeFormat,
                });
            }
        }
        const uint64_t sourceId = ReplacementSourceId(
            chosenTexture.Path, chosenTexture.FlipPngFiles, chosenUseNewHash, mConfiguration.GenerateMipmaps,
            mConfiguration.CompactFormats, mConfiguration.DownscaleShift, mScanEpoch);
        if (request.LoadedSourceId != 0U && request.LoadedSourceId == sourceId) {
            // The packs were reordered or toggled, and this texture still
            // comes from the file the caller shows: nothing to decode.
            return {AzaharTextureResolveState::Unchanged, lookupHash, nullptr, true, chosenUseNewHash};
        }
        const auto cached = mReplacementCache.find(lookupHash);
        if ((cached == mReplacementCache.end() || cached->second->Generation != mGeneration ||
             cached->second->UseNewHash != chosenUseNewHash ||
             cached->second->SourcePath != chosenTexture.Path) &&
            !mFailedLoadHashes.contains(lookupHash) && !mPendingLoadGenerations.contains(lookupHash)) {
            mPendingLoadGenerations.emplace(lookupHash, PendingLoadInfo{mGeneration, chosenUseNewHash});
            LoadJob job;
            job.Hash = lookupHash;
            job.Generation = mGeneration;
            job.GenerateMipmaps = mConfiguration.GenerateMipmaps;
            job.CompactFormats = mConfiguration.CompactFormats;
            job.UseNewHash = chosenUseNewHash;
            job.DownscaleShift = mConfiguration.DownscaleShift;
            job.NativeWidth = request.Width;
            job.NativeHeight = request.Height;
            job.NativeFormat = request.NativeFormat;
            if (request.MipLevel == 0U && request.Width >= 32U && request.Height >= 32U &&
                IsAlphaAtlasNativeFormat(request.NativeFormat) && !request.NativeBytes.empty() &&
                request.NativeBytes.size() <= (2U << 20U)) {
                job.NativeBytes.assign(request.NativeBytes.begin(), request.NativeBytes.end());
            }
            job.SourceId = sourceId;
            job.Texture = chosenTexture;
            job.Texture.UseNewHash = chosenUseNewHash;
            if (request.PrioritizeFront) {
                mLoadJobs.push_front(std::move(job));
            } else {
                mLoadJobs.push_back(std::move(job));
            }
            ++mPendingLoads;
            SyncPendingLoadsLocked();
            mWorkAvailable.notify_all();
        }
        const bool allowSyncWait =
            request.SyncWaitMs > 0U &&
            (!request.SyncWaitBootPrewarmOnly || mBootPrewarmHashes.contains(lookupHash));
        if (allowSyncWait && mPendingLoadGenerations.contains(lookupHash)) {
            struct ScopedSyncWaiter {
                std::atomic<uint32_t>& Counter;
                explicit ScopedSyncWaiter(std::atomic<uint32_t>& c) noexcept : Counter(c) {
                    Counter.fetch_add(1U, std::memory_order_acq_rel);
                }
                ~ScopedSyncWaiter() noexcept {
                    Counter.fetch_sub(1U, std::memory_order_acq_rel);
                }
            } syncWaiter(mSyncWaiters);
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(request.SyncWaitMs);
            mIdle.wait_until(lock, deadline, [&] {
                return mStopping || mGeneration != generation || !mPendingLoadGenerations.contains(lookupHash);
            });
        }
        if (const auto readyIt = mReplacementCache.find(lookupHash);
            readyIt != mReplacementCache.end() && readyIt->second != nullptr &&
            readyIt->second->PendingAlphaGlyphPatch && request.MipLevel == 0U &&
            !request.NativeBytes.empty() && IsAlphaAtlasNativeFormat(request.NativeFormat) &&
            !mPendingAlphaPatchHashes.contains(lookupHash)) {
            mPendingAlphaPatchHashes.insert(lookupHash);
            LoadJob patchJob;
            patchJob.Hash = lookupHash;
            patchJob.Generation = mGeneration;
            patchJob.UseNewHash = chosenUseNewHash;
            patchJob.NativeWidth = request.Width;
            patchJob.NativeHeight = request.Height;
            patchJob.NativeFormat = request.NativeFormat;
            patchJob.NativeBytes.assign(request.NativeBytes.begin(), request.NativeBytes.end());
            patchJob.DeferredPatchBase = readyIt->second;
            mLoadJobs.push_front(std::move(patchJob));
            ++mPendingLoads;
            SyncPendingLoadsLocked();
            mWorkAvailable.notify_all();
        }
        return PollLocked(lookupHash);
    }

    AzaharTextureResolveResult PollQueued(uint64_t hash, uint32_t syncWaitMs = 0U) const {
        std::unique_lock lock(mMutex);
        if (syncWaitMs > 0U && mPendingLoadGenerations.contains(hash)) {
            const uint64_t generation = mGeneration;
            for (auto it = mLoadJobs.begin(); it != mLoadJobs.end(); ++it) {
                if (it->Hash == hash && it->Generation == generation) {
                    if (it != mLoadJobs.begin()) {
                        LoadJob prioritized = std::move(*it);
                        mLoadJobs.erase(it);
                        mLoadJobs.push_front(std::move(prioritized));
                    }
                    break;
                }
            }
            struct ScopedSyncWaiter {
                std::atomic<uint32_t>& Counter;
                explicit ScopedSyncWaiter(std::atomic<uint32_t>& c) noexcept : Counter(c) {
                    Counter.fetch_add(1U, std::memory_order_acq_rel);
                }
                ~ScopedSyncWaiter() noexcept {
                    Counter.fetch_sub(1U, std::memory_order_acq_rel);
                }
            } syncWaiter(mSyncWaiters);
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(syncWaitMs);
            mIdle.wait_until(lock, deadline, [&] {
                return mStopping || mGeneration != generation || !mPendingLoadGenerations.contains(hash);
            });
        }
        return PollLocked(hash);
    }

    bool WaitForIndexReady(uint32_t timeoutMs) const {
        if (mIndexReadyAtomic.load(std::memory_order_acquire)) {
            return true;
        }
        std::unique_lock lock(mMutex);
        if (!mConfigured || !mConfiguration.LoadCustomTextures || mIndexReady) {
            return mIndexReady;
        }
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeoutMs);
        return mIdle.wait_until(lock, deadline, [&] {
            return mStopping || !mConfigured || !mConfiguration.LoadCustomTextures || mIndexReady;
        }) && mIndexReady;
    }

    void ReleaseCachedReplacement(uint64_t hash) {
        std::scoped_lock lock(mMutex);
        const auto found = mReplacementCache.find(hash);
        if (found != mReplacementCache.end()) {
            mRetiredReplacements.push_back(std::move(found->second));
            mReplacementCache.erase(found);
            SyncLoadedTexturesLocked();
            mWorkAvailable.notify_all();
        }
    }

    void RetireReplacement(uint64_t hash, std::shared_ptr<const AzaharTextureReplacement> consumed) {
        bool wake = false;
        {
            std::scoped_lock lock(mMutex);
            const auto found = mReplacementCache.find(hash);
            if (found != mReplacementCache.end()) {
                mRetiredReplacements.push_back(std::move(found->second));
                mReplacementCache.erase(found);
                SyncLoadedTexturesLocked();
                wake = true;
            }
            if (consumed != nullptr) {
                mRetiredReplacements.push_back(std::move(consumed));
                wake = true;
            }
        }
        if (wake) {
            mWorkAvailable.notify_all();
        }
    }

    AzaharMaterialResolveResult ResolveMaterialOrQueue(uint64_t hash, uint64_t expectedGeneration) {
        std::scoped_lock lock(mMutex);
        if (!mConfiguration.LoadCustomTextures || expectedGeneration != mGeneration) return {};
        if (!mIndexReady) return {AzaharTextureResolveState::Pending, nullptr};
        uint64_t lookupHash = hash;
        auto indexed = mMaterialIndex.find(lookupHash);
        if (indexed == mMaterialIndex.end() && !mHashAliases.empty()) {
            if (const auto canonical = FindAliasLocked(hash); canonical.has_value()) {
                indexed = mMaterialIndex.find(*canonical);
                if (indexed != mMaterialIndex.end()) {
                    lookupHash = *canonical;
                }
            }
        }
        if (indexed == mMaterialIndex.end()) return {AzaharTextureResolveState::Missing, nullptr};
        const auto cached = mMaterialCache.find(lookupHash);
        if (!indexed->second.Definition.Error.empty()) {
            mFailedMaterialHashes.insert(lookupHash);
        } else if ((cached == mMaterialCache.end() || cached->second->Generation != mGeneration) &&
                   !mFailedMaterialHashes.contains(lookupHash) && !mPendingMaterialGenerations.contains(lookupHash)) {
            LoadJob job;
            job.Hash = lookupHash;
            job.Generation = mGeneration;
            job.UseNewHash = indexed->second.UseNewHash;
            job.DownscaleShift = mConfiguration.DownscaleShift;
            job.Texture.FlipPngFiles = indexed->second.FlipPngFiles;
            job.Texture.UseNewHash = indexed->second.UseNewHash;
            job.Texture.Priority = indexed->second.Priority;
            job.MaterialFlipPngFiles = indexed->second.FlipPngFiles;
            job.Material = indexed->second.Definition;
            job.Identity = {mConfiguration.TitleId, lookupHash, indexed->second.UseNewHash};
            const auto& colorIndex = indexed->second.UseNewHash ? mModernIndex : mLegacyIndex;
            if (const auto color = colorIndex.find(lookupHash); color != colorIndex.end()) {
                job.Texture = color->second;
            }
            if (!indexed->second.Definition.BaseColorTexture.empty()) {
                job.Texture.Path = indexed->second.Definition.BaseColorTexture;
                job.Texture.FlipPngFiles = indexed->second.FlipPngFiles;
                job.Texture.UseNewHash = indexed->second.UseNewHash;
            }
            mPendingMaterialGenerations.emplace(lookupHash, mGeneration);
            mLoadJobs.push_back(std::move(job));
            ++mPendingLoads;
            SyncPendingLoadsLocked();
            mWorkAvailable.notify_all();
        }
        if (cached != mMaterialCache.end())
            return {AzaharTextureResolveState::Ready, cached->second,
                    mPreview && mPreview->NativeHash == lookupHash
                        ? std::optional(mPreview->Parameters) : std::nullopt};
        return {mFailedMaterialHashes.contains(lookupHash) ? AzaharTextureResolveState::Failed : AzaharTextureResolveState::Pending, nullptr};
    }

    void ReportMaterialUploadFailure(uint64_t hash, uint64_t generation, std::string error) {
        std::scoped_lock lock(mMutex);
        if (generation != mGeneration) return;
        mFailedMaterialHashes.insert(hash);
        mLastError = std::move(error);
    }

    AzaharTexturePackStatus Snapshot() const {
        std::scoped_lock lock(mMutex);
        AzaharTexturePackStatus status;
        status.DumpTextures = mConfiguration.DumpTextures;
        status.LoadCustomTextures = mConfiguration.LoadCustomTextures;
        status.PackConfigurationFound = mPackConfigurationFound;
        status.PackUsesNewHash = mUseNewHash;
        status.Generation = mGeneration;
        status.IndexedTextures = mModernIndex.size() + mLegacyIndex.size();
        status.LoadedTextures = mReplacementCache.size();
        status.DumpedTextures = mDumpedCount;
        status.PendingDumps = mPendingDumps;
        status.PendingLoads = mPendingLoads;
        status.FailedLoads = mFailedLoadHashes.size();
        status.UnsupportedTextureFiles = mUnsupportedFiles;
        status.IndexPending = mRebuildRequested || mBuilding;
        status.IndexScanReuses = static_cast<size_t>(mScanReuses);
        status.IndexedMaterials = mMaterialIndex.size();
        status.LoadedMaterials = mMaterialCache.size();
        status.FailedMaterials = mFailedMaterialHashes.size();
        status.LoadDirectory = mLoadDirectory;
        status.DumpDirectory = mDumpDirectory;
        status.LastError = mLastError;
        return status;
    }
    uint64_t Generation() const {
        std::scoped_lock lock(mMutex);
        return mGeneration;
    }
    uint64_t PackGeneration() const noexcept {
        return mGenerationAtomic.load(std::memory_order_acquire);
    }
    bool IsIndexReady() const noexcept {
        return mIndexReadyAtomic.load(std::memory_order_acquire);
    }
    bool PackUsesNewHash() const noexcept {
        return mUseNewHashAtomic.load(std::memory_order_acquire);
    }
    bool PackHasLegacyTextures() const noexcept {
        return mHasLegacyTexturesAtomic.load(std::memory_order_acquire);
    }
    bool HasIndexedTextures() const noexcept {
        return mHasIndexedTexturesAtomic.load(std::memory_order_acquire);
    }
    uint64_t LoadedTexturesCount() const noexcept {
        return mLoadedTexturesAtomic.load(std::memory_order_acquire);
    }
    void SetPreferSyncUiPackDecode(bool enabled) noexcept {
        const bool prev = mPreferSyncUiDecodeAtomic.exchange(enabled, std::memory_order_acq_rel);
        if (prev && !enabled) {
            std::scoped_lock lock(mMutex);
            if (!mPrewarmCachePath.empty() && !mObservedBootPrewarm.empty()) {
                MergeBootPrewarmUnionLocked(mSavedBootPrewarm);
                if (mObservedBootPrewarm != mSavedBootPrewarm) {
                    mPendingPrewarmWrite = mObservedBootPrewarm;
                    mSavedBootPrewarm = mObservedBootPrewarm;
                    mPrewarmWriteRequested = true;
                    mWorkAvailable.notify_all();
                }
            }
        }
    }
    bool PreferSyncUiPackDecode() const noexcept {
        return mPreferSyncUiDecodeAtomic.load(std::memory_order_acquire);
    }
    bool HasPendingLoads() const noexcept {
        return mHasPendingLoadsAtomic.load(std::memory_order_acquire);
    }
    std::vector<AzaharMaterialCatalogEntry> MaterialCatalog() const {
        std::scoped_lock lock(mMutex);
        std::vector<AzaharMaterialCatalogEntry> result;
        result.reserve(mMaterialIndex.size());
        for (const auto& [hash, entry] : mMaterialIndex)
            result.push_back({hash, entry.Definition});
        std::sort(result.begin(), result.end(), [](const auto& a, const auto& b) { return a.NativeHash < b.NativeHash; });
        return result;
    }
    std::future<AzaharImageLoadResult> LoadEditorImage(std::filesystem::path path) {
        LoadJob job;
        job.Texture.Path = std::move(path);
        job.EditorImage = std::make_shared<std::promise<AzaharImageLoadResult>>();
        auto result = job.EditorImage->get_future();
        std::scoped_lock lock(mMutex);
        mLoadJobs.push_back(std::move(job));
        ++mPendingLoads;
        SyncPendingLoadsLocked();
        mWorkAvailable.notify_all();
        return result;
    }
    void SetMaterialPreview(std::optional<AzaharMaterialParameterPreview> preview) {
        std::scoped_lock lock(mMutex);
        if (mPreview == preview) return;
        mPreview = std::move(preview);
        mPreviewSeamStatus.clear();
        ++mMaterialRevision;
    }
    uint64_t MaterialRevision() const {
        std::scoped_lock lock(mMutex);
        return mMaterialRevision;
    }
    void ReportMaterialSeams(uint64_t hash, uint64_t generation, std::string_view status) {
        std::scoped_lock lock(mMutex);
        if (generation == mGeneration && mPreview && mPreview->NativeHash == hash &&
            mPreviewSeamStatus != status)
            mPreviewSeamStatus = status;
    }
    std::string MaterialSeamStatus(uint64_t hash) const {
        std::scoped_lock lock(mMutex);
        return mPreview && mPreview->NativeHash == hash && !mPreviewSeamStatus.empty()
            ? mPreviewSeamStatus : "Awaiting a native draw with this material";
    }
    void WaitForPendingDumps() {
        std::unique_lock lock(mMutex);
        mIdle.wait(lock, [&] { return !mBuilding && !mRebuildRequested && mPendingDumps == 0U; });
    }
    void WaitForPendingLoads() {
        std::unique_lock lock(mMutex);
        mIdle.wait(lock, [&] { return !mBuilding && !mRebuildRequested && mPendingLoads == 0U; });
    }

  private:
    struct PendingLoadInfo {
        uint64_t Generation = 0U;
        bool UseNewHash = true;
    };

    void BumpGenerationLocked() noexcept {
        ++mGeneration;
        mGenerationAtomic.store(mGeneration, std::memory_order_release);
    }
    void SyncLoadedTexturesLocked() noexcept {
        mLoadedTexturesAtomic.store(static_cast<uint64_t>(mReplacementCache.size()), std::memory_order_release);
    }
    void SyncPendingLoadsLocked() noexcept {
        mHasPendingLoadsAtomic.store(mPendingLoads != 0U, std::memory_order_release);
    }

    void ReorderDiscoveredPacksLocked() {
        if (mDiscoveredPacks.empty()) {
            return;
        }
        std::vector<AzaharDiscoveredTexturePack> ordered;
        ordered.reserve(mDiscoveredPacks.size());
        std::vector<bool> placed(mDiscoveredPacks.size(), false);
        for (const auto& pref : mPackPreferences) {
            for (size_t idx = 0U; idx < mDiscoveredPacks.size(); ++idx) {
                if (!placed[idx] && mDiscoveredPacks[idx].Id == pref.Id) {
                    mDiscoveredPacks[idx].Enabled = pref.Enabled;
                    ordered.push_back(std::move(mDiscoveredPacks[idx]));
                    placed[idx] = true;
                    break;
                }
            }
        }
        std::vector<AzaharDiscoveredTexturePack> remaining;
        for (size_t idx = 0U; idx < mDiscoveredPacks.size(); ++idx) {
            if (!placed[idx]) {
                mDiscoveredPacks[idx].Enabled = true;
                remaining.push_back(std::move(mDiscoveredPacks[idx]));
            }
        }
        std::sort(remaining.begin(), remaining.end(),
                  [](const AzaharDiscoveredTexturePack& a, const AzaharDiscoveredTexturePack& b) {
                      return a.Id < b.Id;
                  });
        for (auto& pack : remaining) {
            ordered.push_back(std::move(pack));
        }
        mDiscoveredPacks = std::move(ordered);
    }

    std::optional<uint64_t> FindAliasLocked(uint64_t hash) const noexcept {
        if (mHashAliases.empty()) {
            return std::nullopt;
        }
        const auto it = std::lower_bound(
            mHashAliases.begin(), mHashAliases.end(), hash,
            [](const AzaharTextureHashAlias& entry, uint64_t key) noexcept {
                return entry.SourceHash < key;
            });
        if (it != mHashAliases.end() && it->SourceHash == hash) {
            return it->CanonicalHash;
        }
        return std::nullopt;
    }

    AzaharTextureResolveResult PollLocked(uint64_t hash) const {
        if (!mConfigured || !mConfiguration.LoadCustomTextures) return {};
        if (const auto pending = mPendingLoadGenerations.find(hash); pending != mPendingLoadGenerations.end())
            return {AzaharTextureResolveState::Pending, hash, nullptr, mIndexReady, pending->second.UseNewHash};
        if (const auto cached = mReplacementCache.find(hash); cached != mReplacementCache.end())
            return {AzaharTextureResolveState::Ready, hash, cached->second, true, cached->second->UseNewHash};
        if (const auto failed = mFailedLoadHashes.find(hash); failed != mFailedLoadHashes.end())
            return {AzaharTextureResolveState::Failed, hash, nullptr, true, failed->second};
        if (!mIndexReady)
            return {AzaharTextureResolveState::Pending, hash, nullptr, false, mUseNewHash};
        return {AzaharTextureResolveState::Missing, hash, nullptr, true, mUseNewHash};
    }
    void RequestRebuildLocked() {
        ++mRebuildSerial;
        mRebuildRequested = true;
        mWorkAvailable.notify_all();
    }
    // The next rebuild walks the load directory again (Configure, Reload).
    // A change of pack order or of enabled packs keeps the scan: its rebuild
    // only merges it again, without reading the storage.
    void InvalidateScanLocked() noexcept {
        mCachedScan.reset();
        ++mScanEpoch;
    }
    void Rebuild(const AzaharTexturePackConfiguration& configuration, uint64_t serial,
                 const std::filesystem::path& loadDirectory, const std::filesystem::path& dumpDirectory,
                 const std::vector<AzaharTexturePackPreference>& packPreferences,
                 std::shared_ptr<const PackScan> scan, uint64_t scanEpoch,
                 const std::filesystem::path& prewarmCachePath, bool shouldLoadPrewarm) {
        MultiPackIndexResult indexed;
        bool dumpModern = true;
        std::string error;
        const bool reusedScan = scan != nullptr;
        std::vector<BootPrewarmEntry> prewarmEntries;
        try {
            indexed = DiscoverAndIndexPacks(loadDirectory, packPreferences, &error, &scan);
            if (!error.empty()) throw std::runtime_error(error);
            if (configuration.DumpTextures) {
                const auto dumpPack = ReadPackState(dumpDirectory / "pack.json", &error);
                if (!error.empty()) throw std::runtime_error(error);
                dumpModern = dumpPack.ConfigurationFound ? dumpPack.UseNewHash : true;
                EnsureDumpPack(dumpDirectory, dumpModern);
            }
            if (shouldLoadPrewarm && configuration.LoadCustomTextures && !prewarmCachePath.empty()) {
                prewarmEntries = ReadBootPrewarmManifest(prewarmCachePath);
            }
        } catch (const std::exception& exception) { error = exception.what(); }
        std::scoped_lock lock(mMutex);
        mBuilding = false;
        if (reusedScan) {
            ++mScanReuses;
        } else if (error.empty() && scan != nullptr && scanEpoch == mScanEpoch) {
            mCachedScan = std::move(scan);
        }
        if (serial == mRebuildSerial) {
            mLastError = !error.empty() ? error : indexed.PackWarning;
            if (error.empty() || !mIndexReady) {
                if (!error.empty()) {
                    indexed.ModernIndex.clear();
                    indexed.LegacyIndex.clear();
                    indexed.Materials.clear();
                    indexed.DiscoveredPacks.clear();
                }
                if (mIndexReady && indexed.EffectiveUseNewHash != mUseNewHash) {
                    mReplacementCache.clear();
                    mMaterialCache.clear();
                }
                mDiscoveredPacks = std::move(indexed.DiscoveredPacks);
                mModernIndex = std::move(indexed.ModernIndex);
                mLegacyIndex = std::move(indexed.LegacyIndex);
                mMaterialIndex = std::move(indexed.Materials);
                mPackConfigurationFound = indexed.AnyConfigurationFound;
                mHasAutoHashTextures = indexed.HasAutoHashTextures;
                mUseNewHash = indexed.EffectiveUseNewHash;
                mDumpUsesNewHash = dumpModern;
                mUnsupportedFiles = indexed.UnsupportedFiles;
                mIndexReady = true;
                mHasModernTexturesAtomic.store(!mModernIndex.empty(), std::memory_order_release);
                mHasLegacyTexturesAtomic.store(!mLegacyIndex.empty(), std::memory_order_release);
                mHasIndexedTexturesAtomic.store(!mModernIndex.empty() || !mLegacyIndex.empty(),
                                                std::memory_order_release);
                mUseNewHashAtomic.store(mUseNewHash, std::memory_order_release);
                BumpGenerationLocked();
                mIndexReadyAtomic.store(true, std::memory_order_release);
                mPreviewSeamStatus.clear();
                ++mMaterialRevision;
                mFailedLoadHashes.clear();
                mFailedMaterialHashes.clear();
                mPendingLoadGenerations.clear();
                mPendingAlphaPatchHashes.clear();
                mPendingMaterialGenerations.clear();
                std::erase_if(mReplacementCache, [&](const auto& entry) {
                    const IndexedTexture* winner = nullptr;
                    auto consider = [&](const std::unordered_map<uint64_t, IndexedTexture>& table, bool requireAuto) {
                        if (const auto it = table.find(entry.first); it != table.end()) {
                            if (requireAuto && !it->second.AcceptsModernHash) return;
                            if (winner == nullptr || it->second.Priority < winner->Priority) {
                                winner = &it->second;
                            }
                        }
                    };
                    if (entry.second->UseNewHash) {
                        consider(mModernIndex, false);
                        if (mHasAutoHashTextures) {
                            consider(mLegacyIndex, true);
                        }
                    } else {
                        consider(mLegacyIndex, false);
                    }
                    return winner == nullptr || winner->Path != entry.second->SourcePath;
                });
                SyncLoadedTexturesLocked();
                std::erase_if(mMaterialCache, [&](const auto& entry) {
                    const auto it = mMaterialIndex.find(entry.first);
                    return it == mMaterialIndex.end() || it->second.UseNewHash != entry.second->Identity.UseNewHash;
                });
                uint64_t firstError = std::numeric_limits<uint64_t>::max();
                for (const auto& [hash, material] : mMaterialIndex) {
                    if (material.Definition.Error.empty()) continue;
                    mFailedMaterialHashes.insert(hash);
                    if (hash <= firstError) {
                        firstError = hash;
                        mLastError = "PBR material " + Hex16(hash) + ": " + material.Definition.Error;
                    }
                }
                if (shouldLoadPrewarm && error.empty() && mConfiguration.LoadCustomTextures && !mBootPrewarmQueued) {
                    mBootPrewarmQueued = true;
                    // Merge persisted manifest with built-in title seeds so
                    // Boot #1 prewarms intro/title/File-Select textures too.
                    std::vector<BootPrewarmEntry> merged;
                    merged.reserve(std::min(prewarmEntries.size() + mBootPrewarmSeeds.size(), kMaxBootPrewarmEntries));
                    std::unordered_set<uint64_t> seenHashes;
                    for (const BootPrewarmEntry& e : prewarmEntries) {
                        if (merged.size() >= kMaxBootPrewarmEntries) break;
                        if (e.Hash != 0U && seenHashes.insert(e.Hash).second) {
                            merged.push_back(e);
                        }
                    }
                    for (const BootPrewarmEntry& e : mBootPrewarmSeeds) {
                        if (merged.size() >= kMaxBootPrewarmEntries) break;
                        if (e.Hash != 0U && seenHashes.insert(e.Hash).second) {
                            merged.push_back(e);
                        }
                    }
                    mSavedBootPrewarm = prewarmEntries;
                    MergeBootPrewarmUnionLocked(prewarmEntries);
                    RebuildBootPrewarmHashSetLocked();
                    uint32_t queuedPrewarm = 0U;
                    if (!merged.empty()) {
                        for (const BootPrewarmEntry& e : merged) {
                            const IndexedTexture* foundTex = nullptr;
                            if (e.UseNewHash) {
                                if (const auto it = mModernIndex.find(e.Hash); it != mModernIndex.end()) {
                                    foundTex = &it->second;
                                } else if (mHasAutoHashTextures) {
                                    if (const auto it2 = mLegacyIndex.find(e.Hash);
                                        it2 != mLegacyIndex.end() && it2->second.AcceptsModernHash) {
                                        foundTex = &it2->second;
                                    }
                                }
                            } else {
                                if (const auto it = mLegacyIndex.find(e.Hash); it != mLegacyIndex.end()) {
                                    foundTex = &it->second;
                                }
                            }
                            if (foundTex == nullptr) {
                                continue;
                            }
                            if (mReplacementCache.contains(e.Hash) || mPendingLoadGenerations.contains(e.Hash) ||
                                mFailedLoadHashes.contains(e.Hash)) {
                                continue;
                            }
                            const IndexedTexture& tex = *foundTex;
                            const uint64_t srcId = ReplacementSourceId(
                                tex.Path, tex.FlipPngFiles, e.UseNewHash, mConfiguration.GenerateMipmaps,
                                mConfiguration.CompactFormats, mConfiguration.DownscaleShift, mScanEpoch);
                            mPendingLoadGenerations.emplace(e.Hash, PendingLoadInfo{mGeneration, e.UseNewHash});
                            LoadJob job;
                            job.Hash = e.Hash;
                            job.Generation = mGeneration;
                            job.GenerateMipmaps = mConfiguration.GenerateMipmaps;
                            job.CompactFormats = mConfiguration.CompactFormats;
                            job.UseNewHash = e.UseNewHash;
                            job.DownscaleShift = mConfiguration.DownscaleShift;
                            job.NativeWidth = e.Width;
                            job.NativeHeight = e.Height;
                            job.NativeFormat = e.NativeFormat;
                            job.SourceId = srcId;
                            job.Texture = tex;
                            job.Texture.UseNewHash = e.UseNewHash;
                            job.IsBootPrewarm = true;
                            mLoadJobs.push_back(std::move(job));
                            ++mPendingLoads;
                            ++queuedPrewarm;
                        }
                        SyncPendingLoadsLocked();
                    }
                    mBootPrewarmTotal.store(queuedPrewarm, std::memory_order_release);
                    mBootPrewarmDone.store(0U, std::memory_order_release);
                    mBootPrewarmPendingIndex.store(false, std::memory_order_release);
                    if (queuedPrewarm > 0U) {
                        mWorkAvailable.notify_all();
                    }
                } else {
                    mBootPrewarmPendingIndex.store(false, std::memory_order_release);
                }
            } else {
                mBootPrewarmPendingIndex.store(false, std::memory_order_release);
            }
        } else {
            mBootPrewarmPendingIndex.store(false, std::memory_order_release);
        }
        mIdle.notify_all();
    }

    void QueueDump(const AzaharTextureRequest& request, uint64_t hash, uint64_t generation,
                   const std::filesystem::path& directory) {
        if (!IsPowerOfTwo(request.Width) || !IsPowerOfTwo(request.Height)) return;
        if (request.NativeRgba8.size() != static_cast<size_t>(request.Width) * request.Height * 4U) {
            SetError("Azahar texture dump requires decoded RGBA8 bytes");
            return;
        }
        std::scoped_lock lock(mMutex);
        if (generation != mGeneration || !mConfiguration.DumpTextures || !mDumpedHashes.insert(hash).second) return;
        DumpJob job;
        job.Hash = hash;
        job.Width = request.Width;
        job.Height = request.Height;
        job.Destination = directory / MakeAzaharTextureFilename(request.Width, request.Height, hash, request.NativeFormat, request.MipLevel);
        job.Rgba8.assign(request.NativeRgba8.begin(), request.NativeRgba8.end());
        mDumpJobs.push_back(std::move(job));
        ++mPendingDumps;
        mWorkAvailable.notify_all();
    }
    void SetError(std::string error) {
        std::scoped_lock lock(mMutex);
        mLastError = std::move(error);
    }
    void Load(const LoadJob& job) {
        if (job.EditorImage) {
            AzaharImageLoadResult result;
            try { result.Image = DecodeReplacement(job.Texture, 0, 0); }
            catch (const std::exception& exception) { result.Error = exception.what(); }
            job.EditorImage->set_value(std::move(result));
            std::scoped_lock lock(mMutex);
            --mPendingLoads;
            SyncPendingLoadsLocked();
            mIdle.notify_all();
            return;
        }
        if (job.DeferredPatchBase != nullptr) {
            std::shared_ptr<const AzaharTextureReplacement> patched;
            std::string failure;
            try {
                patched = ApplyDeferredAlphaAtlasPatch(
                    *job.DeferredPatchBase, job.NativeFormat, job.NativeWidth, job.NativeHeight, job.NativeBytes);
            } catch (const std::exception& exception) {
                failure = exception.what();
            }
            std::scoped_lock lock(mMutex);
            mPendingAlphaPatchHashes.erase(job.Hash);
            if (job.Generation == mGeneration && mConfiguration.LoadCustomTextures && patched != nullptr) {
                mReplacementCache.insert_or_assign(job.Hash, std::move(patched));
                SyncLoadedTexturesLocked();
            }
            if (!failure.empty()) {
                mLastError = std::move(failure);
            }
            --mPendingLoads;
            SyncPendingLoadsLocked();
            mIdle.notify_all();
            return;
        }
        std::shared_ptr<const AzaharTextureReplacement> replacement;
        std::shared_ptr<const AzaharPbrMaterial> material;
        std::string failure;
        try {
            if (job.Material) {
                auto decoded = std::make_shared<AzaharPbrMaterial>();
                decoded->Identity = job.Identity;
                decoded->Generation = job.Generation;
                decoded->Parameters = job.Material->Parameters;
                if (!job.Texture.Path.empty()) {
                    {
                        std::scoped_lock lock(mMutex);
                        const auto cached = mReplacementCache.find(job.Hash);
                        if (cached != mReplacementCache.end() && cached->second->Generation == job.Generation &&
                            cached->second->SourcePath == job.Texture.Path)
                            decoded->ColorReplacement = cached->second;
                    }
                    if (!decoded->ColorReplacement)
                        decoded->ColorReplacement =
                            DecodeReplacement(job.Texture, job.Hash, job.Generation, false, job.DownscaleShift);
                }
                for (size_t role = 0; role < decoded->Textures.size(); ++role) {
                    if (job.Material->Textures[role].empty()) continue;
                    decoded->Textures[role] = DecodeReplacement(
                        {job.Material->Textures[role], job.MaterialFlipPngFiles, job.Texture.Priority,
                         job.Identity.UseNewHash},
                        job.Hash, job.Generation, false, job.DownscaleShift);
                }
                material = std::move(decoded);
            } else {
                replacement = DecodeReplacement(job.Texture, job.Hash, job.Generation, job.GenerateMipmaps,
                                                job.DownscaleShift, job.NativeWidth, job.NativeHeight,
                                                job.CompactFormats, job.SourceId, job.NativeFormat,
                                                job.NativeBytes);
            }
        } catch (const std::exception& exception) { failure = exception.what(); }
        std::scoped_lock lock(mMutex);
        if (job.Material) {
            const auto found = mPendingMaterialGenerations.find(job.Hash);
            if (found != mPendingMaterialGenerations.end() && found->second == job.Generation) {
                if (job.Generation == mGeneration && mConfiguration.LoadCustomTextures) {
                    if (material && material->ColorReplacement && job.Material->BaseColorTexture.empty()) {
                        mReplacementCache.insert_or_assign(job.Hash, material->ColorReplacement);
                        SyncLoadedTexturesLocked();
                    }
                    if (material) {
                        mMaterialCache.insert_or_assign(job.Hash, std::move(material));
                    }
                    if (!failure.empty()) {
                        mFailedMaterialHashes.insert(job.Hash);
                        mLastError = std::move(failure);
                    }
                }
                mPendingMaterialGenerations.erase(found);
            }
        } else {
            const auto found = mPendingLoadGenerations.find(job.Hash);
            if (found != mPendingLoadGenerations.end() && found->second.Generation == job.Generation) {
                if (job.Generation == mGeneration && mConfiguration.LoadCustomTextures) {
                    if (replacement) {
                        mReplacementCache.insert_or_assign(job.Hash, std::move(replacement));
                        SyncLoadedTexturesLocked();
                    }
                    if (!failure.empty()) {
                        mFailedLoadHashes.insert_or_assign(job.Hash, job.UseNewHash);
                        mLastError = std::move(failure);
                    }
                }
                mPendingLoadGenerations.erase(found);
            }
        }
        if (job.IsBootPrewarm) {
            mBootPrewarmDone.fetch_add(1U, std::memory_order_acq_rel);
        }
        --mPendingLoads;
        SyncPendingLoadsLocked();
        mIdle.notify_all();
    }
#if defined(__SWITCH__)
    void DecodeWorkerMain() {
        int currentPriority = ResolveSwitchTexturePackWorkerPriority(false);
        (void)svcSetThreadPriority(CUR_THREAD_HANDLE, currentPriority);
        // Prefer core 1 (mask 1|2) away from the pinned render thread on core 2
        // and core 0 (game), and never raise priority to or above Render (0x2D).
        (void)svcSetThreadCoreMask(CUR_THREAD_HANDLE, 1, 0x6);
        for (;;) {
            LoadJob load;
            {
                std::unique_lock lock(mMutex);
                mWorkAvailable.wait(lock, [&] {
                    return mStopping || (!mBuilding && !mRebuildRequested && !mLoadJobs.empty());
                });
                if (mStopping) {
                    return;
                }
                if (mBuilding || mRebuildRequested || mLoadJobs.empty()) {
                    continue;
                }
                load = std::move(mLoadJobs.front());
                mLoadJobs.pop_front();
                if (!load.EditorImage && load.Generation != mGeneration) {
                    if (load.IsBootPrewarm) {
                        mBootPrewarmDone.fetch_add(1U, std::memory_order_acq_rel);
                    }
                    --mPendingLoads;
                    SyncPendingLoadsLocked();
                    mIdle.notify_all();
                    continue;
                }
            }
            const bool bootActive =
                mBootPrewarmTotal.load(std::memory_order_acquire) >
                mBootPrewarmDone.load(std::memory_order_acquire);
            const int targetPriority = ResolveSwitchTexturePackWorkerPriority(bootActive);
            if (targetPriority != currentPriority) {
                (void)svcSetThreadPriority(CUR_THREAD_HANDLE, targetPriority);
                currentPriority = targetPriority;
            }
            Load(load);
        }
    }
#endif
    void WorkerMain() {
#if defined(__SWITCH__)
        int currentPriority = ResolveSwitchTexturePackWorkerPriority(false);
        (void)svcSetThreadPriority(CUR_THREAD_HANDLE, currentPriority);
        // Stay off core 0 so the game thread (0x2C) cannot preempt this worker
        // while it holds newlib's global malloc lock during PNG/BC3 decoding.
        (void)svcSetThreadCoreMask(CUR_THREAD_HANDLE, 1, 0x6);
#endif
        for (;;) {
            LoadJob load;
            DumpJob dump;
            std::vector<std::shared_ptr<const AzaharTextureReplacement>> retired;
            AzaharTexturePackConfiguration configuration;
            std::filesystem::path loadDirectory, dumpDirectory, prewarmCachePath;
            std::vector<AzaharTexturePackPreference> packPreferences;
            std::vector<BootPrewarmEntry> prewarmToWrite;
            std::shared_ptr<const PackScan> scan;
            uint64_t scanEpoch = 0;
            uint64_t rebuild = 0;
            bool shouldLoadPrewarm = false;
            bool writingPrewarm = false;
            bool loading = false;
            {
                std::unique_lock lock(mMutex);
                mWorkAvailable.wait(lock, [&] {
                    return mStopping || mRebuildRequested || mPrewarmWriteRequested || !mLoadJobs.empty() ||
                           !mDumpJobs.empty() || !mRetiredReplacements.empty();
                });
                if (!mRetiredReplacements.empty()) {
                    retired.swap(mRetiredReplacements);
                }
                if (mStopping) {
                    if (mPrewarmWriteRequested) {
                        prewarmCachePath = mPrewarmCachePath;
                        prewarmToWrite.swap(mPendingPrewarmWrite);
                        mPrewarmWriteRequested = false;
                        writingPrewarm = true;
                    } else if (!mDumpJobs.empty()) {
                        dump = std::move(mDumpJobs.front());
                        mDumpJobs.pop_front();
                    } else {
                        lock.unlock();
                        retired.clear();
                        return;
                    }
                } else if (mRebuildRequested) {
                    rebuild = mRebuildSerial;
                    configuration = mConfiguration;
                    loadDirectory = mLoadDirectory;
                    dumpDirectory = mDumpDirectory;
                    prewarmCachePath = mPrewarmCachePath;
                    shouldLoadPrewarm = !mBootPrewarmQueued;
                    packPreferences = mPackPreferences;
                    scan = mCachedScan;
                    scanEpoch = mScanEpoch;
                    mRebuildRequested = false;
                    mBuilding = true;
                } else if (!mLoadJobs.empty()) {
                    load = std::move(mLoadJobs.front());
                    mLoadJobs.pop_front();
                    if (!load.EditorImage && load.Generation != mGeneration) {
                        if (load.IsBootPrewarm) {
                            mBootPrewarmDone.fetch_add(1U, std::memory_order_acq_rel);
                        }
                        --mPendingLoads;
                        SyncPendingLoadsLocked();
                        mIdle.notify_all();
                        lock.unlock();
                        retired.clear();
                        continue;
                    }
                    loading = true;
                } else if (mPrewarmWriteRequested) {
                    prewarmCachePath = mPrewarmCachePath;
                    prewarmToWrite.swap(mPendingPrewarmWrite);
                    mPrewarmWriteRequested = false;
                    writingPrewarm = true;
                } else if (!mDumpJobs.empty()) {
                    dump = std::move(mDumpJobs.front());
                    mDumpJobs.pop_front();
                } else {
                    lock.unlock();
                    retired.clear();
                    continue;
                }
            }
            // Drop retired large pixel buffers off the render thread and outside mMutex.
            retired.clear();
#if defined(__SWITCH__)
            {
                const bool bootActive =
                    mBootPrewarmPendingIndex.load(std::memory_order_acquire) ||
                    mBootPrewarmTotal.load(std::memory_order_acquire) >
                        mBootPrewarmDone.load(std::memory_order_acquire);
                const int targetPriority = ResolveSwitchTexturePackWorkerPriority(bootActive);
                if (targetPriority != currentPriority) {
                    (void)svcSetThreadPriority(CUR_THREAD_HANDLE, targetPriority);
                    currentPriority = targetPriority;
                }
            }
#endif
            if (rebuild != 0) {
                Rebuild(configuration, rebuild, loadDirectory, dumpDirectory, packPreferences, std::move(scan),
                        scanEpoch, prewarmCachePath, shouldLoadPrewarm);
                continue;
            }
            if (loading) { Load(load); continue; }
            if (writingPrewarm) {
                WriteBootPrewarmManifest(prewarmCachePath, prewarmToWrite);
                continue;
            }
            bool written = false;
            std::string failure;
            try {
                if (!std::filesystem::exists(dump.Destination)) {
                    WritePng(dump.Destination, dump.Width, dump.Height, dump.Rgba8);
                    written = true;
                }
            } catch (const std::exception& exception) { failure = exception.what(); }
            std::scoped_lock lock(mMutex);
            if (written) ++mDumpedCount;
            if (!failure.empty()) {
                mDumpedHashes.erase(dump.Hash);
                mLastError = std::move(failure);
            }
            --mPendingDumps;
            mIdle.notify_all();
        }
    }

    void RebuildBootPrewarmHashSetLocked() {
        mBootPrewarmHashes.clear();
        mBootPrewarmHashes.reserve(mBootPrewarmSeeds.size() + mSavedBootPrewarm.size());
        for (const BootPrewarmEntry& e : mBootPrewarmSeeds) {
            if (e.Hash != 0U) {
                mBootPrewarmHashes.insert(e.Hash);
            }
        }
        for (const BootPrewarmEntry& e : mSavedBootPrewarm) {
            if (e.Hash != 0U) {
                mBootPrewarmHashes.insert(e.Hash);
            }
        }
        mHasBootPrewarmHashesAtomic.store(!mBootPrewarmHashes.empty(), std::memory_order_release);
    }

    void MergeBootPrewarmUnionLocked(const std::vector<BootPrewarmEntry>& baseEntries) {
        if (baseEntries.empty()) {
            return;
        }
        std::vector<BootPrewarmEntry> combined;
        combined.reserve(std::min(baseEntries.size() + mObservedBootPrewarm.size(), kMaxBootPrewarmEntries));
        std::unordered_set<uint64_t> seen;
        for (const BootPrewarmEntry& e : baseEntries) {
            if (combined.size() >= kMaxBootPrewarmEntries) break;
            if (e.Hash != 0U && seen.insert(e.Hash).second) {
                combined.push_back(e);
            }
        }
        for (const BootPrewarmEntry& e : mObservedBootPrewarm) {
            if (combined.size() >= kMaxBootPrewarmEntries) break;
            if (e.Hash != 0U && seen.insert(e.Hash).second) {
                combined.push_back(e);
            }
        }
        mObservedBootPrewarm = std::move(combined);
    }

    mutable std::mutex mMutex;
    mutable std::condition_variable mWorkAvailable, mIdle;
    std::thread mWorker;
    std::thread mDecodeWorker;
    bool mStopping = false, mConfigured = false, mIndexReady = false;
    bool mRebuildRequested = false, mBuilding = false;
    std::atomic<bool> mConfiguredAtomic{false};
    std::atomic<bool> mLoadCustomAtomic{false};
    std::atomic<bool> mBootPrewarmPendingIndex{false};
    std::atomic<uint32_t> mBootPrewarmTotal{0U};
    std::atomic<uint32_t> mBootPrewarmDone{0U};
    // The last successful walk of the load directory (null: walk it again),
    // which walk it was, and how many rebuilds merged it without walking.
    std::shared_ptr<const PackScan> mCachedScan;
    uint64_t mScanEpoch = 1U;
    uint64_t mScanReuses = 0U;
    std::atomic<bool> mIndexReadyAtomic{false};
    std::atomic<bool> mUseNewHashAtomic{true};
    std::atomic<bool> mHasModernTexturesAtomic{false};
    std::atomic<bool> mHasLegacyTexturesAtomic{false};
    std::atomic<bool> mHasIndexedTexturesAtomic{false};
    std::atomic<uint64_t> mGenerationAtomic{1U};
    std::atomic<uint64_t> mLoadedTexturesAtomic{0U};
    std::atomic<bool> mHasPendingLoadsAtomic{false};
    std::atomic<bool> mPreferSyncUiDecodeAtomic{false};
    mutable std::atomic<uint32_t> mSyncWaiters{0U};
    std::atomic<bool> mHasHashAliasesAtomic{false};
    std::atomic<bool> mHasBootPrewarmHashesAtomic{false};
    std::vector<AzaharTextureHashAlias> mHashAliases;
    std::unordered_set<uint64_t> mBootPrewarmHashes;
    uint64_t mGeneration = 1U, mRebuildSerial = 0U;
    uint64_t mMaterialRevision = 1U;
    std::optional<AzaharMaterialParameterPreview> mPreview;
    std::string mPreviewSeamStatus;
    AzaharTexturePackConfiguration mConfiguration;
    std::filesystem::path mLoadDirectory, mDumpDirectory, mPrewarmCachePath;
    std::vector<BootPrewarmEntry> mBootPrewarmSeeds;
    std::vector<BootPrewarmEntry> mObservedBootPrewarm;
    std::vector<BootPrewarmEntry> mSavedBootPrewarm;
    std::vector<BootPrewarmEntry> mPendingPrewarmWrite;
    bool mBootPrewarmQueued = false;
    bool mPrewarmWriteRequested = false;
    std::vector<AzaharTexturePackPreference> mPackPreferences;
    std::vector<AzaharDiscoveredTexturePack> mDiscoveredPacks;
    bool mPackConfigurationFound = false;
    bool mHasAutoHashTextures = false;
    bool mUseNewHash = true;
    bool mDumpUsesNewHash = true;
    std::unordered_map<uint64_t, IndexedTexture> mModernIndex;
    std::unordered_map<uint64_t, IndexedTexture> mLegacyIndex;
    std::unordered_map<uint64_t, IndexedMaterialEntry> mMaterialIndex;
    std::unordered_map<uint64_t, std::shared_ptr<const AzaharTextureReplacement>> mReplacementCache;
    std::vector<std::shared_ptr<const AzaharTextureReplacement>> mRetiredReplacements;
    std::unordered_map<uint64_t, std::shared_ptr<const AzaharPbrMaterial>> mMaterialCache;
    std::unordered_map<uint64_t, PendingLoadInfo> mPendingLoadGenerations;
    mutable std::unordered_set<uint64_t> mPendingAlphaPatchHashes;
    std::unordered_map<uint64_t, uint64_t> mPendingMaterialGenerations;
    std::unordered_map<uint64_t, bool> mFailedLoadHashes;
    std::unordered_set<uint64_t> mFailedMaterialHashes, mDumpedHashes;
    mutable std::deque<LoadJob> mLoadJobs;
    std::deque<DumpJob> mDumpJobs;
    size_t mPendingLoads = 0U, mPendingDumps = 0U, mDumpedCount = 0U, mUnsupportedFiles = 0U;
    std::string mLastError;
};

AzaharTexturePackRuntime::AzaharTexturePackRuntime() : mImpl(std::make_unique<Impl>()) {
}

AzaharTexturePackRuntime::~AzaharTexturePackRuntime() = default;

AzaharTexturePackRuntime& AzaharTexturePackRuntime::Instance() {
    static AzaharTexturePackRuntime runtime;
    return runtime;
}

void AzaharTexturePackRuntime::Configure(AzaharTexturePackConfiguration configuration) {
    mImpl->Configure(std::move(configuration));
}

void AzaharTexturePackRuntime::Reload() {
    mImpl->Reload();
}

void AzaharTexturePackRuntime::SetDownscaleShift(uint8_t shift) {
    mImpl->SetDownscaleShift(shift);
}

uint8_t AzaharTexturePackRuntime::DownscaleShift() const {
    return mImpl->DownscaleShift();
}

void AzaharTexturePackRuntime::SetPreferSyncUiPackDecode(bool enabled) noexcept {
    mImpl->SetPreferSyncUiPackDecode(enabled);
}

bool AzaharTexturePackRuntime::PreferSyncUiPackDecode() const noexcept {
    return mImpl->PreferSyncUiPackDecode();
}

void AzaharTexturePackRuntime::SetPackPreferences(std::vector<AzaharTexturePackPreference> preferences) {
    mImpl->SetPackPreferences(std::move(preferences));
}

std::vector<AzaharDiscoveredTexturePack> AzaharTexturePackRuntime::DiscoveredPacks() const {
    return mImpl->DiscoveredPacks();
}

void AzaharTexturePackRuntime::SetHashAliases(std::span<const AzaharTextureHashAlias> aliases) {
    mImpl->SetHashAliases(aliases);
}

void AzaharTexturePackRuntime::SetBootPrewarmSeeds(std::span<const AzaharBootPrewarmSeed> seeds) {
    mImpl->SetBootPrewarmSeeds(seeds);
}

bool AzaharTexturePackRuntime::IsBootPrewarmHash(uint64_t hash) const noexcept {
    return mImpl->IsBootPrewarmHash(hash);
}

bool AzaharTexturePackRuntime::BootPrewarmProgress(uint32_t& outDone, uint32_t& outTotal) const noexcept {
    return mImpl->BootPrewarmProgress(outDone, outTotal);
}

uint64_t AzaharTexturePackRuntime::ResolveHashAlias(uint64_t hash) const noexcept {
    return mImpl->ResolveHashAlias(hash);
}

std::shared_ptr<const AzaharTextureReplacement>
AzaharTexturePackRuntime::ResolveAndMaybeDump(const AzaharTextureRequest& request) {
    return mImpl->ResolveAndMaybeDump(request);
}

std::shared_ptr<const AzaharTextureReplacement>
AzaharTexturePackRuntime::ResolveOverlayRgba8(const AzaharTextureRequest& request) const {
    return mImpl->ResolveOverlayRgba8(request);
}

AzaharTextureResolveResult
AzaharTexturePackRuntime::ResolveOrQueue(
    const AzaharTextureRequest& request) {
    return mImpl->ResolveOrQueue(request);
}

AzaharTextureResolveResult
AzaharTexturePackRuntime::PollQueued(
    uint64_t nativeHash, uint32_t syncWaitMs) const {
    return mImpl->PollQueued(nativeHash, syncWaitMs);
}

bool AzaharTexturePackRuntime::WaitForIndexReady(uint32_t timeoutMs) const {
    return mImpl->WaitForIndexReady(timeoutMs);
}

void AzaharTexturePackRuntime::ReleaseCachedReplacement(uint64_t nativeHash) {
    mImpl->ReleaseCachedReplacement(nativeHash);
}

void AzaharTexturePackRuntime::RetireReplacement(
    uint64_t nativeHash, std::shared_ptr<const AzaharTextureReplacement> consumed) {
    mImpl->RetireReplacement(nativeHash, std::move(consumed));
}

AzaharMaterialResolveResult AzaharTexturePackRuntime::ResolveMaterialOrQueue(
    uint64_t nativeHash, uint64_t expectedGeneration) {
    return mImpl->ResolveMaterialOrQueue(nativeHash, expectedGeneration);
}

void AzaharTexturePackRuntime::ReportMaterialUploadFailure(
    uint64_t nativeHash, uint64_t generation, std::string error) {
    mImpl->ReportMaterialUploadFailure(nativeHash, generation, std::move(error));
}

AzaharTexturePackStatus AzaharTexturePackRuntime::Snapshot() const {
    return mImpl->Snapshot();
}

uint64_t AzaharTexturePackRuntime::Generation() const {
    return mImpl->Generation();
}

bool AzaharTexturePackRuntime::IsIndexReady() const noexcept {
    return mImpl->IsIndexReady();
}

bool AzaharTexturePackRuntime::PackUsesNewHash() const noexcept {
    return mImpl->PackUsesNewHash();
}

bool AzaharTexturePackRuntime::PackHasLegacyTextures() const noexcept {
    return mImpl->PackHasLegacyTextures();
}

bool AzaharTexturePackRuntime::HasIndexedTextures() const noexcept {
    return mImpl->HasIndexedTextures();
}

uint64_t AzaharTexturePackRuntime::PackGeneration() const noexcept {
    return mImpl->PackGeneration();
}

uint64_t AzaharTexturePackRuntime::LoadedTexturesCount() const noexcept {
    return mImpl->LoadedTexturesCount();
}

bool AzaharTexturePackRuntime::HasPendingLoads() const noexcept {
    return mImpl->HasPendingLoads();
}

void AzaharTexturePackRuntime::WaitForPendingDumps() {
    mImpl->WaitForPendingDumps();
}

void AzaharTexturePackRuntime::WaitForPendingLoads() {
    mImpl->WaitForPendingLoads();
}

std::vector<AzaharMaterialCatalogEntry> AzaharTexturePackRuntime::MaterialCatalog() const {
    return mImpl->MaterialCatalog();
}

std::future<AzaharImageLoadResult> AzaharTexturePackRuntime::LoadEditorImage(std::filesystem::path path) {
    return mImpl->LoadEditorImage(std::move(path));
}

void AzaharTexturePackRuntime::SetMaterialPreview(std::optional<AzaharMaterialParameterPreview> preview) {
    mImpl->SetMaterialPreview(std::move(preview));
}

void AzaharTexturePackRuntime::ReportMaterialSeams(uint64_t hash, uint64_t generation, std::string_view status) {
    mImpl->ReportMaterialSeams(hash, generation, status);
}
std::string AzaharTexturePackRuntime::MaterialSeamStatus(uint64_t hash) const {
    return mImpl->MaterialSeamStatus(hash);
}

uint64_t AzaharTexturePackRuntime::MaterialRevision() const {
    return mImpl->MaterialRevision();
}

void WriteAzaharTexturePng(const std::filesystem::path& path, uint32_t width,
                          uint32_t height, std::span<const uint8_t> rgba8) {
    WritePng(path, width, height, rgba8);
}

} // namespace Sm3dl::Renderer
