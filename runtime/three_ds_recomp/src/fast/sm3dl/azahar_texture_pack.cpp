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
#if !defined(_WIN32)
#include <dirent.h>
#include <sys/stat.h>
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
    if (base.GenerateMipmaps && !base.UiTexture && (base.Width > 1U || base.Height > 1U)) {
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
                DownscaleRgba8HalfAlphaWeighted(prevData, prevW, prevH, mip.data());
            } else if (bpp == 2U) {
                DownscaleRg8HalfAlphaWeighted(prevData, prevW, prevH, mip.data());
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

uint64_t ComputeLegacyTextureHash(const AzaharTextureRequest& request) {
    if (request.Width == 0U || request.Height == 0U || request.NativeFormat > 13U) {
        throw std::runtime_error("legacy Azahar hash received invalid texture metadata");
    }

    if (request.NativeFormat >= 5U) {
        const size_t rowBytes = static_cast<size_t>(request.Width) * 4U;
        const size_t totalSize = rowBytes * static_cast<size_t>(request.Height);
        if (request.NativeRgba8.size() != totalSize) {
            throw std::runtime_error("legacy Azahar hash requires decoded RGBA8 bytes");
        }
        const uint8_t* const src = request.NativeRgba8.data();
        const uint32_t height = request.Height;

        // Azahar's legacy path hashes its OpenGL-oriented (bottom-up) detiled buffer.
        if (totalSize <= 64U) {
            std::array<uint8_t, 64> small{};
            for (uint32_t dstRow = 0U; dstRow < height; ++dstRow) {
                const uint32_t srcRow = height - 1U - dstRow;
                std::memcpy(small.data() + static_cast<size_t>(dstRow) * rowBytes,
                            src + static_cast<size_t>(srcRow) * rowBytes, rowBytes);
            }
            return ::Fast::Renderer::ContentHash64(std::span<const uint8_t>(small.data(), totalSize));
        }

        // Fast zero-alloc, zero-copy path when each row is 64-byte aligned
        // (every width divisible by 16, including 16..1024).
        if ((rowBytes & 63U) == 0U) {
            ::Fast::Renderer::ContentHashDetail::CityHash64BlockState state{};
            const char* const tail64 = reinterpret_cast<const char*>(src + rowBytes - 64U);
            state.Init(totalSize, tail64);
            const size_t blocksPerRow = rowBytes / 64U;
            for (uint32_t srcRow = height; srcRow-- > 0U && state.Remaining != 0U;) {
                const char* rowPtr = reinterpret_cast<const char*>(src + static_cast<size_t>(srcRow) * rowBytes);
                for (size_t b = 0U; b < blocksPerRow && state.Remaining != 0U; ++b) {
                    state.UpdateBlock64(rowPtr + b * 64U);
                }
            }
            return state.Finalize();
        }

        const auto copyFlippedRange = [&](size_t startOffset, uint8_t* dst, size_t count) noexcept {
            size_t copied = 0U;
            while (copied < count) {
                const size_t pos = startOffset + copied;
                const size_t dstRow = pos / rowBytes;
                const size_t col = pos % rowBytes;
                const size_t srcRow = static_cast<size_t>(height) - 1U - dstRow;
                const size_t chunk = std::min(count - copied, rowBytes - col);
                std::memcpy(dst + copied, src + srcRow * rowBytes + col, chunk);
                copied += chunk;
            }
        };
        std::array<uint8_t, 64> tail{};
        copyFlippedRange(totalSize - 64U, tail.data(), 64U);
        ::Fast::Renderer::ContentHashDetail::CityHash64BlockState state{};
        state.Init(totalSize, reinterpret_cast<const char*>(tail.data()));
        std::array<uint8_t, 64> blk{};
        for (size_t pos = 0U; state.Remaining != 0U; pos += 64U) {
            copyFlippedRange(pos, blk.data(), 64U);
            state.UpdateBlock64(reinterpret_cast<const char*>(blk.data()));
        }
        return state.Finalize();
    }

    constexpr std::array<uint8_t, 5> bytesPerPixel{ 4U, 3U, 2U, 2U, 2U };
    const uint32_t pixelBytes = bytesPerPixel[request.NativeFormat];
    const uint32_t width = request.Width;
    const uint32_t height = request.Height;
    const uint32_t alignedWidth = AlignedTextureDimension(width);
    const uint32_t tilesX = alignedWidth / 8U;
    // Morton8(x%8, y%8) and tile index are both strictly monotonic in x and y,
    // so the global maximum source offset is always at (width - 1, height - 1).
    const uint32_t maxTile = ((height - 1U) / 8U) * tilesX + ((width - 1U) / 8U);
    const size_t maxSource =
        static_cast<size_t>(maxTile * 64U + Morton8((width - 1U) % 8U, (height - 1U) % 8U)) * pixelBytes;
    if (maxSource + pixelBytes > request.NativeBytes.size()) {
        throw std::runtime_error("legacy Azahar hash source is truncated");
    }

    const size_t rowBytes = static_cast<size_t>(width) * pixelBytes;
    const size_t totalSize = rowBytes * static_cast<size_t>(height);
    const uint8_t* const nativeSrc = request.NativeBytes.data();

    const auto detileRow = [&](uint32_t srcY, uint8_t* dstRowBuf) noexcept {
        const uint32_t tileRow = (srcY / 8U) * tilesX;
        const uint32_t fineY = srcY & 7U;
        for (uint32_t x = 0U; x < width; ++x) {
            const uint32_t tile = tileRow + (x / 8U);
            const size_t source = static_cast<size_t>(tile * 64U + Morton8(x & 7U, fineY)) * pixelBytes;
            std::memcpy(dstRowBuf + static_cast<size_t>(x) * pixelBytes, nativeSrc + source, pixelBytes);
        }
    };

    if (totalSize <= 64U) {
        std::array<uint8_t, 64> small{};
        for (uint32_t dstRow = 0U; dstRow < height; ++dstRow) {
            detileRow(height - 1U - dstRow, small.data() + static_cast<size_t>(dstRow) * rowBytes);
        }
        return ::Fast::Renderer::ContentHash64(std::span<const uint8_t>(small.data(), totalSize));
    }

    // Reuse a tiny single-row thread_local scratch (<= 4 KiB for 1024px RGBA8)
    // instead of allocating a multi-megabyte full-frame copy per hash call.
    thread_local std::vector<uint8_t> rowScratch;
    if (rowScratch.size() < rowBytes) {
        rowScratch.resize(rowBytes);
    }

    std::array<uint8_t, 64> tail{};
    {
        size_t need = 64U;
        uint32_t srcRow = 0U;
        while (need > 0U && srcRow < height) {
            detileRow(srcRow, rowScratch.data());
            const size_t take = std::min(need, rowBytes);
            need -= take;
            std::memcpy(tail.data() + need, rowScratch.data() + (rowBytes - take), take);
            ++srcRow;
        }
    }

    ::Fast::Renderer::ContentHashDetail::CityHash64BlockState state{};
    state.Init(totalSize, reinterpret_cast<const char*>(tail.data()));

    if ((rowBytes & 63U) == 0U) {
        const size_t blocksPerRow = rowBytes / 64U;
        for (uint32_t srcRow = height; srcRow-- > 0U && state.Remaining != 0U;) {
            detileRow(srcRow, rowScratch.data());
            const char* rowPtr = reinterpret_cast<const char*>(rowScratch.data());
            for (size_t b = 0U; b < blocksPerRow && state.Remaining != 0U; ++b) {
                state.UpdateBlock64(rowPtr + b * 64U);
            }
        }
        return state.Finalize();
    }

    std::array<uint8_t, 64> carry{};
    size_t carryLen = 0U;
    for (uint32_t srcRow = height; srcRow-- > 0U && state.Remaining != 0U;) {
        detileRow(srcRow, rowScratch.data());
        size_t offset = 0U;
        while (offset < rowBytes && state.Remaining != 0U) {
            if (carryLen == 0U && rowBytes - offset >= 64U) {
                state.UpdateBlock64(reinterpret_cast<const char*>(rowScratch.data() + offset));
                offset += 64U;
            } else {
                const size_t take = std::min(64U - carryLen, rowBytes - offset);
                std::memcpy(carry.data() + carryLen, rowScratch.data() + offset, take);
                carryLen += take;
                offset += take;
                if (carryLen == 64U) {
                    state.UpdateBlock64(reinterpret_cast<const char*>(carry.data()));
                    carryLen = 0U;
                }
            }
        }
    }
    return state.Finalize();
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
    if (name.empty() || name[0] == '.' || name == "__MACOSX") {
        return true;
    }
    constexpr std::string_view kReshade = "reshade-shaders";
    if (name.size() == kReshade.size()) {
        bool eq = true;
        for (size_t i = 0U; i < kReshade.size(); ++i) {
            unsigned char ch = static_cast<unsigned char>(name[i]);
            if (ch >= 'A' && ch <= 'Z') {
                ch = static_cast<unsigned char>(ch + ('a' - 'A'));
            }
            if (static_cast<char>(ch) != kReshade[i]) {
                eq = false;
                break;
            }
        }
        if (eq) {
            return true;
        }
    }
    return false;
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
    uint16_t NativeWidth = 0U;
    uint16_t NativeHeight = 0U;
    uint8_t NativeFormat = 0xFFU;
};

struct IndexedMaterialEntry {
    IndexedAzaharPbrMaterial Definition;
    bool FlipPngFiles = true;
    bool UseNewHash = true;
    uint32_t Priority = 0U;
};

struct ParsedAzaharTextureFilename {
    uint16_t Width = 0U;
    uint16_t Height = 0U;
    uint64_t Hash = 0U;
    uint8_t Format = 0xFFU;
    uint32_t MipLevel = 0U;
};

constexpr uint64_t PackTextureShapeKey(uint16_t width, uint16_t height, uint8_t nativeFormat) noexcept {
    return (static_cast<uint64_t>(nativeFormat) << 32U) |
           (static_cast<uint64_t>(width) << 16U) |
           static_cast<uint64_t>(height);
}

std::optional<ParsedAzaharTextureFilename> ParseAzaharTextureFilenameInfo(const std::filesystem::path& path) {
    const std::string stem = Lowercase(path.stem().string());
    unsigned int width = 0U;
    unsigned int height = 0U;
    unsigned long long hash = 0ULL;
    unsigned int format = 0U;
    int consumed = 0;
    if (std::sscanf(stem.c_str(), "tex1_%ux%u_%llx_%u%n", &width, &height, &hash, &format, &consumed) != 4) {
        return std::nullopt;
    }
    ParsedAzaharTextureFilename info;
    info.Hash = static_cast<uint64_t>(hash);
    if (width > 0U && width <= 16384U && height > 0U && height <= 16384U && format <= 13U) {
        info.Width = static_cast<uint16_t>(width);
        info.Height = static_cast<uint16_t>(height);
        info.Format = static_cast<uint8_t>(format);
    }
    if (consumed > 0 && static_cast<size_t>(consumed) < stem.size()) {
        unsigned int mip = 0U;
        if (std::sscanf(stem.c_str() + consumed, "_mip%u", &mip) == 1) {
            info.MipLevel = mip;
        }
    }
    return info;
}

struct MultiPackIndexResult {
    std::vector<AzaharDiscoveredTexturePack> DiscoveredPacks;
    std::unordered_map<uint64_t, IndexedTexture> ModernIndex;
    std::unordered_map<uint64_t, IndexedTexture> LegacyIndex;
    std::unordered_map<uint64_t, IndexedMaterialEntry> Materials;
    std::unordered_set<uint64_t> ModernTextureShapes;
    bool ModernHasUnclassifiedShape = false;
    std::unordered_set<uint64_t> LegacyTextureShapes;
    bool LegacyHasUnclassifiedShape = false;
    size_t UnsupportedFiles = 0U;
    bool AnyConfigurationFound = false;
    bool EffectiveUseNewHash = false;
    bool HasAutoHashTextures = false;
    std::string PackWarning;
};

void CollectFilesRecursive(const std::filesystem::path& directory,
                           std::vector<std::filesystem::path>& outFiles,
                           std::string* error) {
#if !defined(_WIN32)
    std::vector<std::filesystem::path> stack;
    stack.push_back(directory);
    while (!stack.empty()) {
        const std::filesystem::path current = std::move(stack.back());
        stack.pop_back();
        DIR* dir = ::opendir(current.c_str());
        if (dir == nullptr) {
            continue;
        }
        while (const dirent* ent = ::readdir(dir)) {
            const char* rawName = ent->d_name;
            if (rawName == nullptr || (rawName[0] == '.' && (rawName[1] == '\0' || (rawName[1] == '.' && rawName[2] == '\0')))) {
                continue;
            }
            const std::string name(rawName);
            if (IsIgnoredPackEntryName(name)) {
                continue;
            }
            std::filesystem::path childPath = current / name;
            bool isDir = false;
            bool isReg = false;
#if defined(DT_DIR) && defined(DT_REG)
            if (ent->d_type == DT_DIR) {
                isDir = true;
            } else if (ent->d_type == DT_REG) {
                isReg = true;
            } else
#endif
            {
                struct stat st{};
                if (::stat(childPath.c_str(), &st) == 0) {
                    isDir = S_ISDIR(st.st_mode);
                    isReg = S_ISREG(st.st_mode);
                }
            }
            if (isDir) {
                stack.push_back(std::move(childPath));
            } else if (isReg) {
                outFiles.push_back(std::move(childPath));
            }
        }
        ::closedir(dir);
    }
    (void)error;
#else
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
#endif
}

std::optional<std::filesystem::path> FindPackJsonInCollectedFiles(
    const std::filesystem::path& directory,
    std::span<const std::filesystem::path> files) {
    const size_t baseComponents = static_cast<size_t>(std::distance(directory.begin(), directory.end()));
    std::optional<std::pair<int, std::filesystem::path>> best;
    for (const auto& path : files) {
        if (Lowercase(path.filename().string()) != "pack.json") {
            continue;
        }
        const size_t pathComponents = static_cast<size_t>(std::distance(path.begin(), path.end()));
        if (pathComponents <= baseComponents) {
            continue;
        }
        const int depth = static_cast<int>(pathComponents - baseComponents - 1U);
        if (depth == 0) {
            return path;
        }
        if (depth > 10) {
            continue;
        }
        if (!best.has_value() || depth < best->first || (depth == best->first && path < best->second)) {
            best = std::make_pair(depth, path);
        }
    }
    if (best.has_value()) {
        return std::move(best->second);
    }
    return std::nullopt;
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

struct PackCandidateTexture {
    uint64_t Hash = 0U;
    std::filesystem::path Path;
    uint16_t Width = 0U;
    uint16_t Height = 0U;
    uint8_t Format = 0xFFU;
};

// One pack found in the load directory, with its files read into hashes.
struct PackCandidate {
    std::string Id;
    std::filesystem::path Root;
    std::filesystem::path PackJsonPath;
    bool HasPackJson = false;
    std::vector<std::filesystem::path> Files;
    PackState State;
    std::vector<PackCandidateTexture> UniqueTextures;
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

constexpr uint32_t kPackIndexCacheMagic = 0x58504253U; // "SBPX"
constexpr uint32_t kPackIndexCacheVersion = 1U;

uint64_t PackCacheFnv1a64Update(uint64_t hash, const void* data, size_t size) noexcept {
    const auto* bytes = static_cast<const uint8_t*>(data);
    for (size_t i = 0U; i < size; ++i) {
        hash ^= bytes[i];
        hash *= 1099511628211ULL;
    }
    return hash;
}

void PackCacheHashString(uint64_t& hash, std::string_view text) noexcept {
    const uint64_t len = static_cast<uint64_t>(text.size());
    hash = PackCacheFnv1a64Update(hash, &len, sizeof(len));
    if (!text.empty()) {
        hash = PackCacheFnv1a64Update(hash, text.data(), text.size());
    }
}

bool IsPackFingerprintMetadataFilename(std::string_view lowerName) noexcept {
    return lowerName == "pack.json" ||
           lowerName.ends_with(".material.json") ||
           lowerName == "readme.txt" ||
           lowerName == "readme.md" ||
           lowerName == "changelog.txt" ||
           lowerName == "info.txt";
}

bool ComputePackTreeFingerprint(const std::filesystem::path& loadDirectory, uint64_t& fingerprintOut) noexcept {
    fingerprintOut = 0U;
    if (loadDirectory.empty()) {
        return false;
    }
    try {
        std::vector<std::string> dirEntries;
        std::vector<std::string> fileEntries;
        std::vector<std::pair<std::string, std::filesystem::path>> metaFiles;
#if !defined(_WIN32)
        {
            struct stat rootSt{};
            if (::stat(loadDirectory.c_str(), &rootSt) != 0 || !S_ISDIR(rootSt.st_mode)) {
                return false;
            }
        }
        std::vector<std::pair<std::filesystem::path, std::string>> stack;
        stack.emplace_back(loadDirectory, std::string{});
        while (!stack.empty()) {
            auto [current, relPrefix] = std::move(stack.back());
            stack.pop_back();
            DIR* dir = ::opendir(current.c_str());
            if (dir == nullptr) {
                continue;
            }
            while (const dirent* ent = ::readdir(dir)) {
                const char* rawName = ent->d_name;
                if (rawName == nullptr || (rawName[0] == '.' && (rawName[1] == '\0' || (rawName[1] == '.' && rawName[2] == '\0')))) {
                    continue;
                }
                const std::string name(rawName);
                if (IsIgnoredPackEntryName(name)) {
                    continue;
                }
                std::filesystem::path childPath = current / name;
                std::string relPath = relPrefix.empty() ? name : (relPrefix + "/" + name);
                bool isDir = false;
                bool isReg = false;
#if defined(DT_DIR) && defined(DT_REG)
                if (ent->d_type == DT_DIR) {
                    isDir = true;
                } else if (ent->d_type == DT_REG) {
                    isReg = true;
                } else
#endif
                {
                    struct stat st{};
                    if (::stat(childPath.c_str(), &st) == 0) {
                        isDir = S_ISDIR(st.st_mode);
                        isReg = S_ISREG(st.st_mode);
                    }
                }
                if (isDir) {
                    dirEntries.push_back(relPath);
                    stack.emplace_back(std::move(childPath), std::move(relPath));
                } else if (isReg) {
                    const std::string lowerName = Lowercase(name);
                    if (IsPackFingerprintMetadataFilename(lowerName)) {
                        metaFiles.emplace_back(relPath, std::move(childPath));
                    }
                    fileEntries.push_back(std::move(relPath));
                }
            }
            ::closedir(dir);
        }
#else
        std::error_code ec;
        if (!std::filesystem::is_directory(loadDirectory, ec) || ec) {
            return false;
        }
        for (std::filesystem::recursive_directory_iterator
                 it(loadDirectory, std::filesystem::directory_options::skip_permission_denied, ec),
             end;
             it != end && !ec; it.increment(ec)) {
            const std::string name = it->path().filename().string();
            std::error_code entryEc;
            if (IsIgnoredPackEntryName(name)) {
                if (it->is_directory(entryEc)) {
                    it.disable_recursion_pending();
                }
                continue;
            }
            const std::string relPath = it->path().lexically_relative(loadDirectory).generic_string();
            if (it->is_directory(entryEc) && !entryEc) {
                dirEntries.push_back(relPath);
            } else if (it->is_regular_file(entryEc) && !entryEc) {
                if (IsPackFingerprintMetadataFilename(Lowercase(name))) {
                    metaFiles.emplace_back(relPath, it->path());
                }
                fileEntries.push_back(relPath);
            }
        }
        if (ec) {
            return false;
        }
#endif
        std::sort(dirEntries.begin(), dirEntries.end());
        std::sort(fileEntries.begin(), fileEntries.end());
        std::sort(metaFiles.begin(), metaFiles.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });

        uint64_t hash = 14695981039346656037ULL;
        PackCacheHashString(hash, loadDirectory.generic_string());
        const uint64_t dirCount = static_cast<uint64_t>(dirEntries.size());
        const uint64_t fileCount = static_cast<uint64_t>(fileEntries.size());
        hash = PackCacheFnv1a64Update(hash, &dirCount, sizeof(dirCount));
        for (const auto& d : dirEntries) {
            PackCacheHashString(hash, d);
        }
        hash = PackCacheFnv1a64Update(hash, &fileCount, sizeof(fileCount));
        for (const auto& f : fileEntries) {
            PackCacheHashString(hash, f);
        }
        const uint64_t metaCount = static_cast<uint64_t>(metaFiles.size());
        hash = PackCacheFnv1a64Update(hash, &metaCount, sizeof(metaCount));
        for (const auto& [relPath, fullPath] : metaFiles) {
            PackCacheHashString(hash, relPath);
            uint64_t sz = 0U;
            int64_t mtimeSec = 0;
            int64_t mtimeNsec = 0;
#if !defined(_WIN32)
            struct stat st{};
            if (::stat(fullPath.c_str(), &st) == 0) {
                sz = static_cast<uint64_t>(st.st_size);
                mtimeSec = static_cast<int64_t>(st.st_mtime);
#if defined(__APPLE__)
                mtimeNsec = static_cast<int64_t>(st.st_mtimespec.tv_nsec);
#elif defined(__linux__) || defined(__SWITCH__)
                mtimeNsec = static_cast<int64_t>(st.st_mtim.tv_nsec);
#endif
            }
#else
            std::error_code statEc;
            sz = std::filesystem::file_size(fullPath, statEc);
            if (statEc) sz = 0U;
            statEc.clear();
            const auto wt = std::filesystem::last_write_time(fullPath, statEc);
            if (!statEc) {
                mtimeSec = static_cast<int64_t>(wt.time_since_epoch().count());
            }
#endif
            hash = PackCacheFnv1a64Update(hash, &sz, sizeof(sz));
            hash = PackCacheFnv1a64Update(hash, &mtimeSec, sizeof(mtimeSec));
            hash = PackCacheFnv1a64Update(hash, &mtimeNsec, sizeof(mtimeNsec));
        }
        fingerprintOut = hash;
        return true;
    } catch (...) {
        return false;
    }
}

std::filesystem::path DerivePackIndexCachePath(const std::filesystem::path& prewarmCachePath) {
    if (prewarmCachePath.empty()) {
        return {};
    }
    const auto parent = prewarmCachePath.parent_path();
    return parent.empty() ? std::filesystem::path("pack_index.v1.cache") : (parent / "pack_index.v1.cache");
}

struct PackBinaryWriter {
    std::vector<uint8_t> Data;

    template <typename T>
    void WritePod(const T& value) {
        static_assert(std::is_trivially_copyable_v<T>);
        const auto* ptr = reinterpret_cast<const uint8_t*>(&value);
        Data.insert(Data.end(), ptr, ptr + sizeof(T));
    }
    void WriteBool(bool value) {
        const uint8_t b = value ? 1U : 0U;
        WritePod(b);
    }
    void WriteString(std::string_view text) {
        const uint32_t len = static_cast<uint32_t>(text.size());
        WritePod(len);
        if (len > 0U) {
            const auto* ptr = reinterpret_cast<const uint8_t*>(text.data());
            Data.insert(Data.end(), ptr, ptr + len);
        }
    }
    void WritePath(const std::filesystem::path& p) {
        WriteString(p.generic_string());
    }
};

struct PackBinaryReader {
    const uint8_t* Ptr = nullptr;
    size_t Size = 0U;
    size_t Pos = 0U;

    template <typename T>
    bool ReadPod(T& out) noexcept {
        static_assert(std::is_trivially_copyable_v<T>);
        if (Pos > Size || sizeof(T) > Size - Pos) {
            return false;
        }
        std::memcpy(&out, Ptr + Pos, sizeof(T));
        Pos += sizeof(T);
        return true;
    }
    bool ReadBool(bool& out) noexcept {
        uint8_t b = 0U;
        if (!ReadPod(b) || b > 1U) {
            return false;
        }
        out = (b != 0U);
        return true;
    }
    bool ReadString(std::string& out, uint32_t maxLen = 1U << 20) {
        uint32_t len = 0U;
        if (!ReadPod(len) || len > maxLen || Pos > Size || len > Size - Pos) {
            return false;
        }
        out.assign(reinterpret_cast<const char*>(Ptr + Pos), len);
        Pos += len;
        return true;
    }
    bool ReadPath(std::filesystem::path& out) {
        std::string text;
        if (!ReadString(text, 4096U)) {
            return false;
        }
        out = std::filesystem::path(text);
        return true;
    }
};

bool SavePackScanDiskCache(const std::filesystem::path& cachePath,
                           uint64_t treeFingerprint,
                           const PackScan& scan) noexcept {
    if (cachePath.empty()) {
        return false;
    }
    try {
        PackBinaryWriter w;
        w.Data.reserve(64U * 1024U);
        w.WritePod(kPackIndexCacheMagic);
        w.WritePod(kPackIndexCacheVersion);
        w.WritePod(treeFingerprint);
        w.WriteString(scan.PackWarning);
        const uint32_t candCount = static_cast<uint32_t>(scan.Candidates.size());
        w.WritePod(candCount);
        for (const PackCandidate& cand : scan.Candidates) {
            w.WriteString(cand.Id);
            w.WritePath(cand.Root);
            w.WritePath(cand.PackJsonPath);
            w.WriteBool(cand.HasPackJson);
            w.WriteBool(cand.State.ConfigurationFound);
            w.WriteBool(cand.State.SkipMipmaps);
            w.WriteBool(cand.State.FlipPngFiles);
            w.WriteBool(cand.State.UseNewHash);
            w.WriteString(cand.State.Name);
            w.WriteString(cand.State.Title);
            w.WriteString(cand.State.Author);
            w.WriteString(cand.State.Version);
            w.WriteString(cand.State.Description);
            const uint64_t unsup = static_cast<uint64_t>(cand.UnsupportedFiles);
            w.WritePod(unsup);
            const uint32_t texCount = static_cast<uint32_t>(cand.UniqueTextures.size());
            w.WritePod(texCount);
            for (const PackCandidateTexture& tex : cand.UniqueTextures) {
                w.WritePod(tex.Hash);
                w.WritePath(tex.Path);
                w.WritePod(tex.Width);
                w.WritePod(tex.Height);
                w.WritePod(tex.Format);
            }
            const uint32_t matCount = static_cast<uint32_t>(cand.Materials.size());
            w.WritePod(matCount);
            for (const auto& [matHash, mat] : cand.Materials) {
                w.WritePod(matHash);
                const auto& p = mat.Parameters;
                for (float v : p.BaseColorFactor) w.WritePod(v);
                for (float v : p.EmissiveFactor) w.WritePod(v);
                w.WritePod(p.NormalScale);
                w.WritePod(p.NormalYSign);
                w.WritePod(p.OcclusionStrength);
                w.WritePod(p.RoughnessFactor);
                w.WritePod(p.MetallicFactor);
                w.WritePod(p.GlossinessStrength);
                w.WritePod(p.SpecularLevel);
                w.WritePod(p.SpecularWeight);
                w.WritePod(p.ScreenSpaceReflectionWeight);
                w.WriteBool(p.SeamSoftening);
                w.WritePod(p.SeamStrength);
                w.WritePod(p.SeamWidth);
                w.WritePod(p.SeamChannels);
                w.WritePod(p.MinimumRoughness);
                const uint8_t dbgView = static_cast<uint8_t>(p.DebugView);
                w.WritePod(dbgView);
                w.WritePod(p.HeightScale);
                w.WritePod(p.TextureSlot);
                const uint32_t roleCount = static_cast<uint32_t>(mat.Textures.size());
                w.WritePod(roleCount);
                for (const auto& rolePath : mat.Textures) {
                    w.WritePath(rolePath);
                }
                w.WritePath(mat.ConfigurationPath);
                w.WritePath(mat.BaseColorTexture);
                w.WriteString(mat.Error);
            }
        }
        const uint64_t checksum = PackCacheFnv1a64Update(14695981039346656037ULL, w.Data.data(), w.Data.size());
        w.WritePod(checksum);

        std::error_code dirEc;
        if (!cachePath.parent_path().empty()) {
            std::filesystem::create_directories(cachePath.parent_path(), dirEc);
        }
        std::filesystem::path tmp = cachePath;
        tmp += ".tmp";
        {
            std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
            if (!out) {
                return false;
            }
            out.write(reinterpret_cast<const char*>(w.Data.data()), static_cast<std::streamsize>(w.Data.size()));
            out.close();
            if (!out) {
                std::error_code rmEc;
                std::filesystem::remove(tmp, rmEc);
                return false;
            }
        }
        std::error_code ec;
        std::filesystem::remove(cachePath, ec);
        ec.clear();
        std::filesystem::rename(tmp, cachePath, ec);
        if (ec) {
            std::error_code rmEc;
            std::filesystem::remove(tmp, rmEc);
            return false;
        }
        return true;
    } catch (...) {
        return false;
    }
}

bool LoadPackScanDiskCache(const std::filesystem::path& cachePath,
                           uint64_t expectedFingerprint,
                           PackScan& scanOut) noexcept {
    scanOut = {};
    if (cachePath.empty()) {
        return false;
    }
    try {
        std::ifstream in(cachePath, std::ios::binary | std::ios::ate);
        if (!in) {
            return false;
        }
        const std::streamoff sz = in.tellg();
        constexpr size_t kMinBytes = sizeof(uint32_t) * 2U + sizeof(uint64_t) * 2U;
        constexpr size_t kMaxBytes = 32U * 1024U * 1024U;
        if (sz < static_cast<std::streamoff>(kMinBytes) || static_cast<size_t>(sz) > kMaxBytes) {
            return false;
        }
        std::vector<uint8_t> bytes(static_cast<size_t>(sz));
        in.seekg(0, std::ios::beg);
        if (!in.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()))) {
            return false;
        }
        const size_t payloadSize = bytes.size() - sizeof(uint64_t);
        uint64_t storedChecksum = 0U;
        std::memcpy(&storedChecksum, bytes.data() + payloadSize, sizeof(uint64_t));
        const uint64_t actualChecksum = PackCacheFnv1a64Update(14695981039346656037ULL, bytes.data(), payloadSize);
        if (storedChecksum != actualChecksum) {
            return false;
        }
        PackBinaryReader r{bytes.data(), payloadSize, 0U};
        uint32_t magic = 0U;
        uint32_t version = 0U;
        uint64_t fp = 0U;
        if (!r.ReadPod(magic) || !r.ReadPod(version) || !r.ReadPod(fp) ||
            magic != kPackIndexCacheMagic || version != kPackIndexCacheVersion || fp != expectedFingerprint) {
            return false;
        }
        PackScan parsed;
        if (!r.ReadString(parsed.PackWarning)) {
            return false;
        }
        uint32_t candCount = 0U;
        if (!r.ReadPod(candCount) || candCount > 256U) {
            return false;
        }
        parsed.Candidates.reserve(candCount);
        for (uint32_t c = 0U; c < candCount; ++c) {
            PackCandidate cand;
            uint64_t unsup = 0U;
            if (!r.ReadString(cand.Id, 4096U) ||
                !r.ReadPath(cand.Root) ||
                !r.ReadPath(cand.PackJsonPath) ||
                !r.ReadBool(cand.HasPackJson) ||
                !r.ReadBool(cand.State.ConfigurationFound) ||
                !r.ReadBool(cand.State.SkipMipmaps) ||
                !r.ReadBool(cand.State.FlipPngFiles) ||
                !r.ReadBool(cand.State.UseNewHash) ||
                !r.ReadString(cand.State.Name, 4096U) ||
                !r.ReadString(cand.State.Title, 4096U) ||
                !r.ReadString(cand.State.Author, 4096U) ||
                !r.ReadString(cand.State.Version, 4096U) ||
                !r.ReadString(cand.State.Description, 16384U) ||
                !r.ReadPod(unsup)) {
                return false;
            }
            cand.UnsupportedFiles = static_cast<size_t>(unsup);
            uint32_t texCount = 0U;
            if (!r.ReadPod(texCount) || texCount > 500000U) {
                return false;
            }
            cand.UniqueTextures.reserve(texCount);
            for (uint32_t t = 0U; t < texCount; ++t) {
                PackCandidateTexture tex;
                if (!r.ReadPod(tex.Hash) || !r.ReadPath(tex.Path) ||
                    !r.ReadPod(tex.Width) || !r.ReadPod(tex.Height) || !r.ReadPod(tex.Format)) {
                    return false;
                }
                cand.UniqueTextures.push_back(std::move(tex));
            }
            uint32_t matCount = 0U;
            if (!r.ReadPod(matCount) || matCount > 100000U) {
                return false;
            }
            cand.Materials.reserve(matCount);
            for (uint32_t m = 0U; m < matCount; ++m) {
                uint64_t matHash = 0U;
                IndexedAzaharPbrMaterial mat;
                auto& p = mat.Parameters;
                if (!r.ReadPod(matHash)) {
                    return false;
                }
                for (float& v : p.BaseColorFactor) {
                    if (!r.ReadPod(v)) return false;
                }
                for (float& v : p.EmissiveFactor) {
                    if (!r.ReadPod(v)) return false;
                }
                uint8_t dbgView = 0U;
                uint32_t roleCount = 0U;
                if (!r.ReadPod(p.NormalScale) || !r.ReadPod(p.NormalYSign) ||
                    !r.ReadPod(p.OcclusionStrength) || !r.ReadPod(p.RoughnessFactor) ||
                    !r.ReadPod(p.MetallicFactor) || !r.ReadPod(p.GlossinessStrength) ||
                    !r.ReadPod(p.SpecularLevel) || !r.ReadPod(p.SpecularWeight) ||
                    !r.ReadPod(p.ScreenSpaceReflectionWeight) || !r.ReadBool(p.SeamSoftening) ||
                    !r.ReadPod(p.SeamStrength) || !r.ReadPod(p.SeamWidth) ||
                    !r.ReadPod(p.SeamChannels) || !r.ReadPod(p.MinimumRoughness) ||
                    !r.ReadPod(dbgView) || !r.ReadPod(p.HeightScale) ||
                    !r.ReadPod(p.TextureSlot) || !r.ReadPod(roleCount) ||
                    roleCount != mat.Textures.size()) {
                    return false;
                }
                p.DebugView = static_cast<Fast::Renderer3ds::PicaPbrDebugView>(dbgView);
                for (auto& rolePath : mat.Textures) {
                    if (!r.ReadPath(rolePath)) return false;
                }
                if (!r.ReadPath(mat.ConfigurationPath) || !r.ReadPath(mat.BaseColorTexture) ||
                    !r.ReadString(mat.Error, 16384U)) {
                    return false;
                }
                cand.Materials.emplace(matHash, std::move(mat));
            }
            parsed.Candidates.push_back(std::move(cand));
        }
        if (r.Pos != payloadSize) {
            return false;
        }
        scanOut = std::move(parsed);
        return true;
    } catch (...) {
        return false;
    }
}

PackScan ScanPackCandidates(const std::filesystem::path& loadDirectory, std::string* error) {
    PackScan scan;
    std::vector<std::filesystem::path> directFiles;
    std::vector<std::filesystem::path> directDirs;
    std::optional<std::filesystem::path> rootPackJson;
#if !defined(_WIN32)
    {
        struct stat rootSt{};
        if (::stat(loadDirectory.c_str(), &rootSt) != 0) {
            return scan;
        }
        if (!S_ISDIR(rootSt.st_mode)) {
            return scan;
        }
        DIR* dir = ::opendir(loadDirectory.c_str());
        if (dir == nullptr) {
            if (error != nullptr) {
                *error = "unable to scan Azahar texture pack: opendir failed";
            }
            return scan;
        }
        while (const dirent* ent = ::readdir(dir)) {
            const char* rawName = ent->d_name;
            if (rawName == nullptr || (rawName[0] == '.' && (rawName[1] == '\0' || (rawName[1] == '.' && rawName[2] == '\0')))) {
                continue;
            }
            const std::string entryName(rawName);
            if (IsIgnoredPackEntryName(entryName)) {
                continue;
            }
            std::filesystem::path entryPath = loadDirectory / entryName;
            bool isDir = false;
            bool isReg = false;
#if defined(DT_DIR) && defined(DT_REG)
            if (ent->d_type == DT_DIR) {
                isDir = true;
            } else if (ent->d_type == DT_REG) {
                isReg = true;
            } else
#endif
            {
                struct stat st{};
                if (::stat(entryPath.c_str(), &st) == 0) {
                    isDir = S_ISDIR(st.st_mode);
                    isReg = S_ISREG(st.st_mode);
                }
            }
            if (isDir) {
                directDirs.push_back(std::move(entryPath));
            } else if (isReg) {
                if (!rootPackJson.has_value() && Lowercase(entryName) == "pack.json") {
                    rootPackJson = entryPath;
                }
                directFiles.push_back(std::move(entryPath));
            }
        }
        ::closedir(dir);
    }
#else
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
#endif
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
        // When two files of one pack name the same hash, the one nearer the
        // pack root wins, then path order (Files is sorted). Language or
        // region variant folders must not shadow the default file only
        // because their name sorts first: multi-region HD packs may keep
        // localized sheets in UI/PAL/GER/ under the same hash as the default
        // sheet in UI/, and "PAL" sorts before "tex1_".
        struct CandidateFileEntry {
            uint32_t MipLevel = 0U;
            size_t Depth = 0U;
            const std::filesystem::path* Path = nullptr;
            std::optional<ParsedAzaharTextureFilename> Parsed;
        };
        std::vector<CandidateFileEntry> orderedFiles;
        orderedFiles.reserve(candidate.Files.size());
        for (const auto& path : candidate.Files) {
            const auto parsed = ParseAzaharTextureFilenameInfo(path);
            const uint32_t mipLevel = parsed.has_value() ? parsed->MipLevel : 0U;
            orderedFiles.push_back(
                {mipLevel, static_cast<size_t>(std::distance(path.begin(), path.end())), &path, parsed});
        }
        std::stable_sort(orderedFiles.begin(), orderedFiles.end(),
                         [](const CandidateFileEntry& a, const CandidateFileEntry& b) {
                             if (a.MipLevel != b.MipLevel) {
                                 return a.MipLevel < b.MipLevel;
                             }
                             return a.Depth < b.Depth;
                         });
        std::unordered_set<uint64_t> seenHashes;
        seenHashes.reserve(orderedFiles.size());
        for (const auto& entry : orderedFiles) {
            const std::filesystem::path& path = *entry.Path;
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
            const auto& parsedInfo = entry.Parsed;
            if (parsedInfo.has_value()) {
                if (!(candidate.State.SkipMipmaps && parsedInfo->MipLevel > 0U) &&
                    std::find(hashes.begin(), hashes.end(), parsedInfo->Hash) == hashes.end()) {
                    hashes.push_back(parsedInfo->Hash);
                }
            } else if (const auto parsed = ParseAzaharTextureFilenameHash(path);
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
                    const bool fromFilename = parsedInfo.has_value() && hash == parsedInfo->Hash;
                    const uint16_t entryW = fromFilename ? parsedInfo->Width : 0U;
                    const uint16_t entryH = fromFilename ? parsedInfo->Height : 0U;
                    const uint8_t entryFmt = fromFilename ? parsedInfo->Format : 0xFFU;
                    candidate.UniqueTextures.push_back({hash, path, entryW, entryH, entryFmt});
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
            std::vector<std::filesystem::path> childFiles;
            CollectFilesRecursive(childDir, childFiles, error);
            const auto childPackJson = FindPackJsonInCollectedFiles(childDir, childFiles);
            if (childPackJson.has_value()) {
                PackCandidate child;
                child.Id = childDir.filename().string();
                child.Root = childDir;
                child.PackJsonPath = *childPackJson;
                child.HasPackJson = true;
                std::sort(childFiles.begin(), childFiles.end());
                child.Files = std::move(childFiles);
                indexCandidate(child);
                childCandidates.push_back(std::move(child));
            } else {
                rootCandidate.Files.insert(rootCandidate.Files.end(),
                                           std::make_move_iterator(childFiles.begin()),
                                           std::make_move_iterator(childFiles.end()));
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
            const auto childPackJson = FindPackJsonInCollectedFiles(childDir, childFiles);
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
        auto& targetShapes = pack.State.UseNewHash ? result.ModernTextureShapes : result.LegacyTextureShapes;
        bool& targetUnclassified =
            pack.State.UseNewHash ? result.ModernHasUnclassifiedShape : result.LegacyHasUnclassifiedShape;
        for (const auto& tex : pack.UniqueTextures) {
            const auto [it, inserted] = targetIndex.try_emplace(
                tex.Hash, IndexedTexture{tex.Path, pack.State.FlipPngFiles, priority, pack.State.UseNewHash, autoHash,
                                         tex.Width, tex.Height, tex.Format});
            if (inserted) {
                if (tex.Width > 0U && tex.Height > 0U && tex.Format <= 13U) {
                    targetShapes.insert(PackTextureShapeKey(tex.Width, tex.Height, tex.Format));
                } else {
                    targetUnclassified = true;
                }
            }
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
// it under the preferences. When a disk cache path is provided and not bypassed,
// validates a fast zero-stat directory-tree fingerprint against pack_index.v1.cache
// before falling back to a full scan and rewriting the cache.
MultiPackIndexResult DiscoverAndIndexPacks(const std::filesystem::path& loadDirectory,
                                           const std::vector<AzaharTexturePackPreference>& preferences,
                                           std::string* error,
                                           std::shared_ptr<const PackScan>* cachedScan = nullptr,
                                           const std::filesystem::path& diskCachePath = {},
                                           bool bypassDiskCache = false,
                                           bool* outDiskCacheHit = nullptr) {
    if (outDiskCacheHit != nullptr) {
        *outDiskCacheHit = false;
    }
    if (cachedScan != nullptr && *cachedScan != nullptr) {
        return IndexScannedPacks(**cachedScan, preferences);
    }
    uint64_t treeFingerprint = 0U;
    const bool haveFingerprint = !diskCachePath.empty() && ComputePackTreeFingerprint(loadDirectory, treeFingerprint);
    if (haveFingerprint && !bypassDiskCache) {
        PackScan cached;
        if (LoadPackScanDiskCache(diskCachePath, treeFingerprint, cached)) {
            auto scanPtr = std::make_shared<PackScan>(std::move(cached));
            MultiPackIndexResult result = IndexScannedPacks(*scanPtr, preferences);
            if (cachedScan != nullptr) {
                *cachedScan = std::move(scanPtr);
            }
            if (outDiskCacheHit != nullptr) {
                *outDiskCacheHit = true;
            }
            return result;
        }
    }
    auto scan = std::make_shared<PackScan>(ScanPackCandidates(loadDirectory, error));
    if (error != nullptr && !error->empty()) {
        MultiPackIndexResult failed;
        failed.PackWarning = scan->PackWarning;
        return failed;
    }
    if (haveFingerprint) {
        (void)SavePackScanDiskCache(diskCachePath, treeFingerprint, *scan);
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
                             uint64_t scanEpoch, bool uiTexture = false,
                             uint32_t maxWorldDimension = 0U) noexcept {
    uint64_t hash = 0xCBF29CE484222325ULL;
    const auto mix = [&hash](uint64_t value, unsigned bytes) noexcept {
        for (unsigned index = 0U; index < bytes; ++index) {
            hash = (hash ^ ((value >> (index * 8U)) & 0xFFU)) * 0x100000001B3ULL;
        }
    };
    for (const auto unit : path.native()) {
        mix(static_cast<uint64_t>(unit), static_cast<unsigned>(sizeof(unit)));
    }
    mix((flipPng ? 1U : 0U) | (useNewHash ? 2U : 0U) | (generateMipmaps ? 4U : 0U) | (compactFormats ? 8U : 0U) |
            (uiTexture ? 16U : 0U),
        1U);
    mix(downscaleShift, 1U);
    mix(maxWorldDimension, 4U);
    mix(scanEpoch, 8U);
    return hash | 1ULL;
}

struct StbiImageDeleter {
    void operator()(stbi_uc* ptr) const noexcept { stbi_image_free(ptr); }
};

#if defined(SM3DL_HAVE_LIBPNG)
// All C++ objects and FILE* live in DecodePngRgba8LibPngFile so no non-trivial
// destructors exist in this stack frame across libpng's setjmp/longjmp.
bool DecodePngRgba8LibPngStream(FILE* fp, png_structp png, png_infop info,
                                uint32_t maxDim, uint8_t downscaleShift, bool alphaWeighted,
                                uint32_t minW, uint32_t minH, int& outW, int& outH,
                                bool& outShiftApplied,
                                std::shared_ptr<std::vector<uint8_t>>& outPixels,
                                std::vector<png_bytep>& rows,
                                std::vector<uint8_t>& rowBuf,
                                std::vector<uint32_t>& accum) {
    if (setjmp(png_jmpbuf(png))) {
        return false;
    }
    png_init_io(png, fp);
    png_set_sig_bytes(png, 8);
    png_read_info(png, info);

    const png_uint_32 w = png_get_image_width(png, info);
    const png_uint_32 h = png_get_image_height(png, info);
    const png_byte colorType = png_get_color_type(png, info);
    const png_byte bitDepth = png_get_bit_depth(png, info);
    const int interlaceType = png_get_interlace_type(png, info);
    if (w == 0U || h == 0U || w > 16384U || h > 16384U) {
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
    if (png_get_rowbytes(png, info) != static_cast<size_t>(w) * 4U) {
        return false;
    }

    // Compute exact power-of-two downscale shift to stream row-by-row for
    // non-interlaced PNGs (cuts peak RAM for 8192x8192 HD pack textures from
    // 380+ MiB to <=16 MiB on Switch while matching DownscaleRgba8Half box filtering).
    uint32_t curW = w;
    uint32_t curH = h;
    uint32_t shift = 0U;
    if (interlaceType == PNG_INTERLACE_NONE) {
        const uint32_t clampedShift = std::min<uint32_t>(downscaleShift, 2U);
        for (uint32_t pass = 0U; pass < clampedShift; ++pass) {
            if (curW <= 1U || curH <= 1U || (curW / 2U) < minW || (curH / 2U) < minH) {
                break;
            }
            curW >>= 1U;
            curH >>= 1U;
            ++shift;
        }
        if (maxDim != 0U) {
            while ((curW > maxDim || curH > maxDim) && curW >= 2U && curH >= 2U) {
                curW >>= 1U;
                curH >>= 1U;
                ++shift;
            }
        }
    }

    if (shift > 0U && interlaceType == PNG_INTERLACE_NONE && shift <= 4U) {
        const uint32_t scale = 1U << shift;
        const uint32_t dstW = curW;
        const uint32_t dstH = curH;
        const uint64_t dstBytes = static_cast<uint64_t>(dstW) * static_cast<uint64_t>(dstH) * 4U;
        if (dstBytes > std::numeric_limits<size_t>::max()) {
            return false;
        }
        outPixels = std::make_shared<std::vector<uint8_t>>(static_cast<size_t>(dstBytes));
        rowBuf.resize(static_cast<size_t>(w) * 4U);
        // Alpha-weighted mode (2D UI art, alpha atlases) also accumulates
        // r*a, g*a, b*a so transparent texels cannot tint visible edges.
        // 255 * 255 * 256 (shift 4) still fits in uint32_t.
        const uint32_t accStride = alphaWeighted ? 7U : 4U;
        accum.resize(static_cast<size_t>(dstW) * accStride);
        const uint32_t area = scale * scale;
        const uint32_t halfArea = area >> 1U;
        const uint32_t areaShift = shift * 2U;
        uint32_t rowsRead = 0U;
        for (uint32_t dy = 0U; dy < dstH; ++dy) {
            std::fill(accum.begin(), accum.end(), 0U);
            for (uint32_t sy = 0U; sy < scale; ++sy) {
                png_read_row(png, rowBuf.data(), nullptr);
                ++rowsRead;
                const uint8_t* src = rowBuf.data();
                uint32_t* acc = accum.data();
                if (alphaWeighted) {
                    for (uint32_t dx = 0U; dx < dstW; ++dx) {
                        uint32_t r = 0U, g = 0U, b = 0U, a = 0U, wr = 0U, wg = 0U, wb = 0U;
                        for (uint32_t sx = 0U; sx < scale; ++sx) {
                            const uint32_t sa = src[3];
                            r += src[0];
                            g += src[1];
                            b += src[2];
                            a += sa;
                            wr += src[0] * sa;
                            wg += src[1] * sa;
                            wb += src[2] * sa;
                            src += 4;
                        }
                        acc[0] += r;
                        acc[1] += g;
                        acc[2] += b;
                        acc[3] += a;
                        acc[4] += wr;
                        acc[5] += wg;
                        acc[6] += wb;
                        acc += 7;
                    }
                    continue;
                }
                for (uint32_t dx = 0U; dx < dstW; ++dx) {
                    uint32_t r = 0U, g = 0U, b = 0U, a = 0U;
                    for (uint32_t sx = 0U; sx < scale; ++sx) {
                        r += src[0];
                        g += src[1];
                        b += src[2];
                        a += src[3];
                        src += 4;
                    }
                    acc[0] += r;
                    acc[1] += g;
                    acc[2] += b;
                    acc[3] += a;
                    acc += 4;
                }
            }
            uint8_t* dst = outPixels->data() + static_cast<size_t>(dy) * dstW * 4U;
            const uint32_t* acc = accum.data();
            for (uint32_t dx = 0U; dx < dstW; ++dx) {
                const uint32_t sumA = acc[3];
                if (alphaWeighted && sumA != 0U) {
                    const uint32_t halfA = sumA >> 1U;
                    dst[0] = static_cast<uint8_t>((acc[4] + halfA) / sumA);
                    dst[1] = static_cast<uint8_t>((acc[5] + halfA) / sumA);
                    dst[2] = static_cast<uint8_t>((acc[6] + halfA) / sumA);
                } else {
                    dst[0] = static_cast<uint8_t>((acc[0] + halfArea) >> areaShift);
                    dst[1] = static_cast<uint8_t>((acc[1] + halfArea) >> areaShift);
                    dst[2] = static_cast<uint8_t>((acc[2] + halfArea) >> areaShift);
                }
                dst[3] = static_cast<uint8_t>((sumA + halfArea) >> areaShift);
                dst += 4;
                acc += accStride;
            }
        }
        while (rowsRead < h) {
            png_read_row(png, rowBuf.data(), nullptr);
            ++rowsRead;
        }
        png_read_end(png, nullptr);
        outW = static_cast<int>(dstW);
        outH = static_cast<int>(dstH);
        outShiftApplied = true;
        return true;
    }

    const uint64_t totalBytes = static_cast<uint64_t>(w) * static_cast<uint64_t>(h) * 4U;
    if (totalBytes > std::numeric_limits<size_t>::max()) {
        return false;
    }
    if (maxDim > 0U && totalBytes > (64ULL << 20)) {
        // Interlaced PNGs cannot be row-streamed; refuse >64 MiB full-frame allocations on Switch.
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
    outW = static_cast<int>(w);
    outH = static_cast<int>(h);
    outShiftApplied = false;
    return true;
}

bool DecodePngRgba8LibPngFile(const std::filesystem::path& path,
                              uint32_t maxDim, uint8_t downscaleShift, bool alphaWeighted,
                              uint32_t minW, uint32_t minH, int& outW, int& outH,
                              bool& outShiftApplied,
                              std::shared_ptr<std::vector<uint8_t>>& outPixels) {
    struct FileCloser {
        FILE* Fp = nullptr;
        ~FileCloser() {
            if (Fp != nullptr) {
                std::fclose(Fp);
            }
        }
    };
    std::vector<char> ioBuf(64U * 1024U);
#if defined(_WIN32)
    FileCloser file{ _wfopen(path.c_str(), L"rb") };
#else
    FileCloser file{ std::fopen(path.c_str(), "rb") };
#endif
    if (file.Fp == nullptr) {
        return false;
    }
    std::setvbuf(file.Fp, ioBuf.data(), _IOFBF, ioBuf.size());

    png_byte sig[8]{};
    if (std::fread(sig, 1U, sizeof(sig), file.Fp) != sizeof(sig) || png_sig_cmp(sig, 0, 8) != 0) {
        return false;
    }
    struct PngGuard {
        png_structp Png = nullptr;
        png_infop Info = nullptr;
        ~PngGuard() {
            if (Png != nullptr) {
                png_destroy_read_struct(&Png, Info != nullptr ? &Info : nullptr, nullptr);
            }
        }
    };
    PngGuard guard{};
    guard.Png = png_create_read_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
    if (guard.Png == nullptr) {
        return false;
    }
    guard.Info = png_create_info_struct(guard.Png);
    if (guard.Info == nullptr) {
        return false;
    }

    std::shared_ptr<std::vector<uint8_t>> pixels;
    std::vector<png_bytep> rows;
    std::vector<uint8_t> rowBuf;
    std::vector<uint32_t> accum;
    if (!DecodePngRgba8LibPngStream(file.Fp, guard.Png, guard.Info, maxDim, downscaleShift, alphaWeighted,
                                    minW, minH, outW, outH, outShiftApplied, pixels, rows,
                                    rowBuf, accum)) {
        return false;
    }
    outPixels = std::move(pixels);
    return true;
}
#endif

#if defined(__SWITCH__)
constexpr bool kDefaultEnforceSwitchTextureLimits = true;
#else
constexpr bool kDefaultEnforceSwitchTextureLimits = false;
#endif

std::shared_ptr<const AzaharTextureReplacement> DecodeReplacement(
    const IndexedTexture& indexed, uint64_t hash, uint64_t generation, bool generateMipmaps = false,
    uint8_t downscaleShift = 0U, uint16_t nativeWidth = 0U, uint16_t nativeHeight = 0U,
    bool compactFormats = false, uint64_t sourceId = 0U, uint8_t nativeFormat = 0xFFU,
    std::span<const uint8_t> nativeBytes = {}, bool uiTexture = false, uint32_t maxWorldDimension = 0U,
    bool enforceSwitchLimits = kDefaultEnforceSwitchTextureLimits) {
    // 2D UI art and alpha/luminance atlases use opacity-correct filtering:
    // alpha-weighted box filters, plus colour bleed into fully transparent
    // texels, so HD UI keeps clean edges at every mip level. 3D textures keep
    // the plain filter because their alpha may not mean coverage.
    const bool alphaAware = uiTexture || IsAlphaAtlasNativeFormat(nativeFormat);
    const auto downscaleRgba8 = [alphaAware](const uint8_t* src, uint32_t w, uint32_t h, uint8_t* dst) noexcept {
        if (alphaAware) {
            DownscaleRgba8HalfAlphaWeighted(src, w, h, dst);
        } else {
            DownscaleRgba8Half(src, w, h, dst);
        }
    };
    const auto downscaleRg8 = [alphaAware](const uint8_t* src, uint32_t w, uint32_t h, uint8_t* dst) noexcept {
        if (alphaAware) {
            DownscaleRg8HalfAlphaWeighted(src, w, h, dst);
        } else {
            DownscaleRg8Half(src, w, h, dst);
        }
    };
    int width = 0;
    int height = 0;
    int channels = 0;
    const uint32_t minWidth = std::max<uint32_t>(1U, static_cast<uint32_t>(nativeWidth));
    const uint32_t minHeight = std::max<uint32_t>(1U, static_cast<uint32_t>(nativeHeight));
    AzaharSwitchTextureLimits switchLimits{};
    uint32_t streamMaxDim = 0U;
    if (enforceSwitchLimits) {
        switchLimits = ResolveSwitchTexturePackLimits(uiTexture, nativeWidth, nativeHeight, maxWorldDimension);
        streamMaxDim = ComputeAzaharStreamMaxDim(switchLimits, uiTexture, nativeWidth, nativeHeight);
    }
    std::shared_ptr<std::vector<uint8_t>> pixels;
    std::unique_ptr<stbi_uc, StbiImageDeleter> decoded;
    bool streamShiftApplied = false;
#if defined(SM3DL_HAVE_LIBPNG)
    const bool decodedWithLibPng = DecodePngRgba8LibPngFile(
        indexed.Path, streamMaxDim, downscaleShift, alphaAware, minWidth, minHeight,
        width, height, streamShiftApplied, pixels);
#else
    constexpr bool decodedWithLibPng = false;
#endif
    if (!decodedWithLibPng) {
        const auto input = ReadBinaryFile(indexed.Path);
#if defined(__SWITCH__)
        int infoW = 0;
        int infoH = 0;
        int infoComp = 0;
        if (stbi_info_from_memory(input.data(), static_cast<int>(input.size()), &infoW, &infoH, &infoComp) != 0 &&
            infoW > 0 && infoH > 0) {
            const uint64_t fallbackBytes = static_cast<uint64_t>(infoW) * static_cast<uint64_t>(infoH) * 4U;
            if (fallbackBytes > (64ULL << 20)) {
                throw std::runtime_error(
                    "custom texture exceeds Switch fallback memory budget (" +
                    std::to_string(infoW) + "x" + std::to_string(infoH) + "): " + indexed.Path.string());
            }
        }
#endif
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
            downscaleRgba8(decoded.get(), curW, curH, pixels->data());
            decoded.reset();
        } else {
            std::vector<uint8_t> down(static_cast<size_t>(nextW) * nextH * 4U);
            downscaleRgba8(pixels->data(), curW, curH, down.data());
            *pixels = std::move(down);
        }
        curW = nextW;
        curH = nextH;
    };

    // User-requested downscale (0 = Full, 1 = Half, 2 = Quarter). Never shrink
    // a replacement below the native 3DS texture dimensions.
    if (!streamShiftApplied) {
        const uint32_t clampedShift = std::min<uint32_t>(downscaleShift, 2U);
        for (uint32_t pass = 0U; pass < clampedShift; ++pass) {
            if (curW <= 1U || curH <= 1U || (curW / 2U) < minWidth || (curH / 2U) < minHeight) {
                break;
            }
            downscaleHalfOnce();
        }
    }

    if (enforceSwitchLimits && streamMaxDim != 0U) {
        // Cap oversized HD pack PNG dimensions to streamMaxDim (respecting
        // UiKeepScale up to 4096px for 2D UI/fonts) before compact format
        // classification so pure-alpha / greyscale sheets keep sharper detail
        // at 2x-4x lower VRAM and upload cost.
        while ((curW > streamMaxDim || curH > streamMaxDim) && curW >= 2U && curH >= 2U) {
            downscaleHalfOnce();
        }
    }

    if (!nativeBytes.empty() && IsAlphaAtlasNativeFormat(nativeFormat)) {
        uint8_t* hdPtr = decoded != nullptr ? decoded.get() : pixels->data();
        PatchMissingAlphaAtlasGlyphs(hdPtr, curW, curH, nativeFormat, nativeWidth, nativeHeight,
                                     nativeBytes, indexed.FlipPngFiles);
    }
    const bool alphaOnlyNativeFormat = (nativeFormat == 8U || nativeFormat == 11U);
    if (uiTexture && !alphaOnlyNativeFormat) {
        // Bilinear filtering and mips blend RGB from fully transparent texels
        // (often stray white/black in pack PNGs) into visible edges. Extend
        // edge colours a few texels into the transparent area first.
        uint8_t* rgbaPtr = decoded != nullptr ? decoded.get() : pixels->data();
        (void)BleedTransparentRgba8(rgbaPtr, curW, curH, 4U);
    }

    const auto& ctHooks = GetTextureColorTransformHooks();
    bool wantColorTransform = false;
    uint64_t ctNativeHash = 0U;
    uint64_t ctLegacyHash = 0U;
    uint64_t ctAppliedRevision = 0U;
    if (ctHooks.ShouldTransform() && (!ctHooks.NeedsLegacyHash || !indexed.UseNewHash)) {
        const uint64_t candNative = indexed.UseNewHash ? hash : 0U;
        const uint64_t candLegacy = indexed.UseNewHash ? 0U : hash;
        if (ctHooks.MatchesTexture(candNative, candLegacy)) {
            wantColorTransform = true;
            ctNativeHash = candNative;
            ctLegacyHash = candLegacy;
            ctAppliedRevision = ctHooks.Revision();
        }
    }

    AzaharTexturePixelFormat pixelFormat = AzaharTexturePixelFormat::Rgba8;
    std::shared_ptr<std::vector<uint8_t>> compactPixels;
    if (compactFormats && !wantColorTransform) {
        const size_t curRgbaBytes = static_cast<size_t>(curW) * curH * 4U;
        const uint8_t* rgbaPtr = decoded != nullptr ? decoded.get() : pixels->data();
        pixelFormat = ClassifyRgba8CompactFormat(
            std::span<const uint8_t>(rgbaPtr, curRgbaBytes), alphaOnlyNativeFormat);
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

    if (enforceSwitchLimits) {
        // 2D UI is magnified far more than world textures on a 1080p single
        // screen (icon/font atlases reach ~4 output px per native texel), so
        // UI keeps up to 4x native detail within a 16 MiB level-0 cap using
        // the compacted GPU pixel size (1 B/px R8Alpha, 2 B/px RG8, 4 B/px RGBA8).
        while (ShouldDownscaleForSwitchByteCap(curW, curH, bpp, uiTexture, minWidth, minHeight, switchLimits) &&
               curW >= 2U && curH >= 2U) {
            if (pixelFormat == AzaharTexturePixelFormat::Rgba8) {
                downscaleHalfOnce();
            } else {
                const uint32_t nextW = curW >> 1U;
                const uint32_t nextH = curH >> 1U;
                std::vector<uint8_t> down(static_cast<size_t>(nextW) * nextH * bpp);
                if (bpp == 1U) {
                    DownscaleR8Half(compactPixels->data(), curW, curH, down.data());
                } else {
                    downscaleRg8(compactPixels->data(), curW, curH, down.data());
                }
                *compactPixels = std::move(down);
                curW = nextW;
                curH = nextH;
            }
        }
    }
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

    bool colorTransformApplied = false;
    uint64_t colorTransformRevision = 0U;
    if (wantColorTransform && pixelFormat == AzaharTexturePixelFormat::Rgba8 && pixels != nullptr) {
        ctHooks.TransformRgba8(ctNativeHash, ctLegacyHash, curW, curH, pixels->data());
        colorTransformApplied = true;
        colorTransformRevision = ctAppliedRevision;
    }

    std::shared_ptr<std::vector<std::vector<uint8_t>>> extraMips;
    std::shared_ptr<std::vector<std::vector<uint8_t>>> compactExtraMips;
    // 2D UI textures are sampled near 1:1 with level-0 transparent-edge bleed;
    // skip multi-level CPU mipmap chains so large UI atlases decode without
    // stalling the background worker core.
    if (generateMipmaps && !uiTexture && (curW > 1U || curH > 1U)) {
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
                downscaleRgba8(prevData, prevW, prevH, mip.data());
            } else if (bpp == 2U) {
                downscaleRg8(prevData, prevW, prevH, mip.data());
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
    replacement->UiTexture = uiTexture;
    replacement->ColorTransformApplied = colorTransformApplied;
    replacement->ColorTransformRevision = colorTransformRevision;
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
    uint32_t MaxWorldDimension = 0U;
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
    bool IsBootPrewarmBlocking = false;
    bool IsProactivePrewarm = false;
    bool UiTexture = false;
};

uint64_t ReplacementDecodedBytes(const AzaharTextureReplacement& repl) noexcept {
    uint64_t bytes = 0U;
    if (repl.Rgba8 != nullptr) {
        bytes += repl.Rgba8->size();
    }
    if (repl.ExtraMipsRgba8 != nullptr) {
        for (const auto& mip : *repl.ExtraMipsRgba8) {
            bytes += mip.size();
        }
    }
    if (repl.CompactPixels != nullptr) {
        bytes += repl.CompactPixels->size();
    }
    if (repl.CompactExtraMips != nullptr) {
        for (const auto& mip : *repl.CompactExtraMips) {
            bytes += mip.size();
        }
    }
    return bytes;
}

bool IsAsciiAlphaNum(char ch) noexcept {
    return (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9');
}

char ToLowerAscii(char ch) noexcept {
    return (ch >= 'A' && ch <= 'Z') ? static_cast<char>(ch - 'A' + 'a') : ch;
}

bool MatchesUiToken(std::string_view token) noexcept {
    return token == "ui" || token == "gui" || token == "hud" || token == "menu" || token == "menus" ||
           token == "font" || token == "fonts" || token == "icon" || token == "icons" || token == "title" ||
           token == "file" || token == "files" || token == "fileselect" || token == "select" ||
           token == "button" || token == "buttons" || token == "text" || token == "2d" || token == "layout" ||
           token == "layouts" || token == "cursor" || token == "badge" || token == "map" || token == "minimap";
}

static constexpr size_t kMaxBlockingBootPrewarmEntries = 64U;

struct BootPrewarmEntry {
    uint64_t Hash = 0U;
    bool UseNewHash = true;
    uint16_t Width = 0U;
    uint16_t Height = 0U;
    uint8_t NativeFormat = 0xFFU;
    bool UiTexture = false;
    bool Blocking = true;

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
            unsigned ui = 0U;
            // Optional 6th field (UI texture class); older manifests have 5.
            if (std::sscanf(line.c_str(), "%llx %u %u %u %u %u",
                            reinterpret_cast<unsigned long long*>(&hash),
                            &useNew, &width, &height, &fmt, &ui) >= 5 &&
                hash != 0U && seen.insert(hash).second) {
                entries.push_back({
                    hash,
                    useNew != 0U,
                    static_cast<uint16_t>(std::min<unsigned>(width, 65535U)),
                    static_cast<uint16_t>(std::min<unsigned>(height, 65535U)),
                    static_cast<uint8_t>(std::min<unsigned>(fmt, 255U)),
                    ui != 0U,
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
                const int n = std::snprintf(buf, sizeof(buf), "%016llx %u %u %u %u %u\n",
                                            static_cast<unsigned long long>(e.Hash),
                                            e.UseNewHash ? 1U : 0U,
                                            static_cast<unsigned>(e.Width),
                                            static_cast<unsigned>(e.Height),
                                            static_cast<unsigned>(e.NativeFormat),
                                            e.UiTexture ? 1U : 0U);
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

namespace {
// One alpha-weighted 2x2 (or 2x1 / 1x2 with duplicated texels) average of
// `channels`-byte texels whose last channel is alpha.
inline void AlphaWeightedAverage4(const uint8_t* p00, const uint8_t* p10, const uint8_t* p01,
                                  const uint8_t* p11, uint32_t channels, uint8_t* out) noexcept {
    const uint32_t alphaIndex = channels - 1U;
    const uint32_t a0 = p00[alphaIndex];
    const uint32_t a1 = p10[alphaIndex];
    const uint32_t a2 = p01[alphaIndex];
    const uint32_t a3 = p11[alphaIndex];
    const uint32_t sumA = a0 + a1 + a2 + a3;
    const bool uniform = a0 == a1 && a1 == a2 && a2 == a3;
    for (uint32_t c = 0U; c < alphaIndex; ++c) {
        if (uniform || sumA == 0U) {
            out[c] = static_cast<uint8_t>(
                (static_cast<uint32_t>(p00[c]) + p10[c] + p01[c] + p11[c] + 2U) >> 2U);
        } else {
            const uint32_t weighted = static_cast<uint32_t>(p00[c]) * a0 + static_cast<uint32_t>(p10[c]) * a1 +
                                      static_cast<uint32_t>(p01[c]) * a2 + static_cast<uint32_t>(p11[c]) * a3;
            out[c] = static_cast<uint8_t>((weighted + (sumA >> 1U)) / sumA);
        }
    }
    out[alphaIndex] = static_cast<uint8_t>((sumA + 2U) >> 2U);
}

void DownscaleHalfAlphaWeighted(const uint8_t* src, uint32_t srcW, uint32_t srcH, uint32_t channels,
                                uint8_t* dst) noexcept {
    if (src == nullptr || dst == nullptr || srcW == 0U || srcH == 0U) {
        return;
    }
    const uint32_t dstW = std::max<uint32_t>(1U, srcW >> 1U);
    const uint32_t dstH = std::max<uint32_t>(1U, srcH >> 1U);
    const size_t srcRowBytes = static_cast<size_t>(srcW) * channels;
    const size_t dstRowBytes = static_cast<size_t>(dstW) * channels;
    for (uint32_t y = 0U; y < dstH; ++y) {
        const uint32_t sy0 = std::min(y * 2U, srcH - 1U);
        const uint32_t sy1 = std::min(y * 2U + 1U, srcH - 1U);
        const uint8_t* row0 = src + static_cast<size_t>(sy0) * srcRowBytes;
        const uint8_t* row1 = src + static_cast<size_t>(sy1) * srcRowBytes;
        uint8_t* dstRow = dst + static_cast<size_t>(y) * dstRowBytes;
        for (uint32_t x = 0U; x < dstW; ++x) {
            const uint32_t sx0 = std::min(x * 2U, srcW - 1U);
            const uint32_t sx1 = std::min(x * 2U + 1U, srcW - 1U);
            AlphaWeightedAverage4(row0 + static_cast<size_t>(sx0) * channels,
                                  row0 + static_cast<size_t>(sx1) * channels,
                                  row1 + static_cast<size_t>(sx0) * channels,
                                  row1 + static_cast<size_t>(sx1) * channels, channels,
                                  dstRow + static_cast<size_t>(x) * channels);
        }
    }
}
} // namespace

void DownscaleRgba8HalfAlphaWeighted(const uint8_t* src, uint32_t srcW, uint32_t srcH, uint8_t* dst) noexcept {
    DownscaleHalfAlphaWeighted(src, srcW, srcH, 4U, dst);
}

void DownscaleRg8HalfAlphaWeighted(const uint8_t* src, uint32_t srcW, uint32_t srcH, uint8_t* dst) noexcept {
    DownscaleHalfAlphaWeighted(src, srcW, srcH, 2U, dst);
}

bool BleedTransparentRgba8(uint8_t* rgba8, uint32_t width, uint32_t height, uint32_t passes) {
    if (rgba8 == nullptr || width == 0U || height == 0U || passes == 0U) {
        return false;
    }
    const size_t pixelCount = static_cast<size_t>(width) * height;
    // Cheap reject: nothing to do unless some texel is fully transparent and
    // some texel is visible.
    bool anyTransparent = false;
    bool anyVisible = false;
    for (size_t i = 0U; i < pixelCount && !(anyTransparent && anyVisible); ++i) {
        if (rgba8[i * 4U + 3U] == 0U) {
            anyTransparent = true;
        } else {
            anyVisible = true;
        }
    }
    if (!anyTransparent || !anyVisible) {
        return false;
    }
    // state: 0 = transparent and unfilled; 255 = source (visible); k = filled
    // during pass k (a source only for later passes).
    std::vector<uint8_t> state(pixelCount);
    for (size_t i = 0U; i < pixelCount; ++i) {
        state[i] = rgba8[i * 4U + 3U] != 0U ? 255U : 0U;
    }
    bool changed = false;
    const uint32_t clampedPasses = std::min<uint32_t>(passes, 254U);
    for (uint32_t pass = 1U; pass <= clampedPasses; ++pass) {
        bool passChanged = false;
        for (uint32_t y = 0U; y < height; ++y) {
            const uint32_t y0 = y > 0U ? y - 1U : 0U;
            const uint32_t y1 = std::min(y + 1U, height - 1U);
            for (uint32_t x = 0U; x < width; ++x) {
                const size_t idx = static_cast<size_t>(y) * width + x;
                if (state[idx] != 0U) {
                    continue;
                }
                const uint32_t x0 = x > 0U ? x - 1U : 0U;
                const uint32_t x1 = std::min(x + 1U, width - 1U);
                uint32_t sumW = 0U;
                uint32_t sumR = 0U;
                uint32_t sumG = 0U;
                uint32_t sumB = 0U;
                for (uint32_t ny = y0; ny <= y1; ++ny) {
                    for (uint32_t nx = x0; nx <= x1; ++nx) {
                        const size_t n = static_cast<size_t>(ny) * width + nx;
                        const uint8_t st = state[n];
                        if (st == 0U || st == pass) {
                            continue;
                        }
                        // Visible neighbours weigh by their alpha; previously
                        // filled ones count like a faint visible texel.
                        const uint32_t w = st == 255U ? rgba8[n * 4U + 3U] : 1U;
                        sumW += w;
                        sumR += rgba8[n * 4U + 0U] * w;
                        sumG += rgba8[n * 4U + 1U] * w;
                        sumB += rgba8[n * 4U + 2U] * w;
                    }
                }
                if (sumW == 0U) {
                    continue;
                }
                uint8_t* px = rgba8 + idx * 4U;
                px[0] = static_cast<uint8_t>((sumR + (sumW >> 1U)) / sumW);
                px[1] = static_cast<uint8_t>((sumG + (sumW >> 1U)) / sumW);
                px[2] = static_cast<uint8_t>((sumB + (sumW >> 1U)) / sumW);
                state[idx] = static_cast<uint8_t>(pass);
                passChanged = true;
            }
        }
        if (!passChanged) {
            break;
        }
        changed = true;
    }
    return changed;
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
        return ComputeLegacyTextureHash(request);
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
        mTransitionDecodeWorker = std::thread([this] { TransitionDecodeWorkerMain(); });
#endif
    }
    ~Impl() {
        Shutdown();
    }

    void Shutdown() {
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
        mIdle.notify_all();
        if (mTransitionDecodeWorker.joinable()) {
            mTransitionDecodeWorker.join();
        }
        if (mDecodeWorker.joinable()) {
            mDecodeWorker.join();
        }
        if (mWorker.joinable()) {
            mWorker.join();
        }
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
            mBootPrewarmBlockingTotal.store(0U, std::memory_order_release);
            mBootPrewarmBlockingDone.store(0U, std::memory_order_release);
        } else {
            mBootPrewarmPendingIndex.store(false, std::memory_order_release);
            mBootPrewarmTotal.store(0U, std::memory_order_release);
            mBootPrewarmDone.store(0U, std::memory_order_release);
            mBootPrewarmBlockingTotal.store(0U, std::memory_order_release);
            mBootPrewarmBlockingDone.store(0U, std::memory_order_release);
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
        mModernTextureShapes.clear();
        mModernHasUnclassifiedShape = false;
        mLegacyTextureShapes.clear();
        mLegacyHasUnclassifiedShape = false;
        mHasAutoHashTextures = false;
        mMaterialIndex.clear();
        mReplacementCache.clear();
        mProactivePrewarmJobs.clear();
        mProactiveResidentSizes.clear();
        mProactiveResidentBytes = 0U;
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
            // The files may have changed: walk the folder again, bypass the
            // persistent disk index cache, and let no texture pass as unchanged.
            mBypassDiskIndexCache = true;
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
        mProactivePrewarmJobs.clear();
        mProactiveResidentSizes.clear();
        mProactiveResidentBytes = 0U;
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
        mProactivePrewarmJobs.clear();
        mProactiveResidentSizes.clear();
        mProactiveResidentBytes = 0U;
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
        std::unordered_map<uint64_t, size_t> seenIndex;
        for (const auto& s : seeds) {
            if (s.Hash == 0U) continue;
            if (const auto it = seenIndex.find(s.Hash); it != seenIndex.end()) {
                entries[it->second].UiTexture = entries[it->second].UiTexture || s.UiTexture;
                entries[it->second].Blocking = entries[it->second].Blocking || s.Blocking;
                continue;
            }
            if (entries.size() >= kMaxBootPrewarmEntries) break;
            seenIndex.emplace(s.Hash, entries.size());
            entries.push_back({s.Hash, s.UseNewHash, s.Width, s.Height, s.NativeFormat, s.UiTexture, s.Blocking});
        }
        std::scoped_lock lock(mMutex);
        mBootPrewarmSeeds = std::move(entries);
        RebuildBootPrewarmHashSetLocked();
        if (mConfigured && mConfiguration.LoadCustomTextures && mIndexReady && mBootPrewarmQueued) {
            EnqueueLateBootPrewarmSeedsLocked();
        }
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
        const uint32_t total = mBootPrewarmBlockingTotal.load(std::memory_order_acquire);
        const uint32_t done = mBootPrewarmBlockingDone.load(std::memory_order_acquire);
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
        bool shapeInModern = false;
        bool shapeInLegacy = false;
        uint64_t generation = 0U;
        const bool validShape = request.Width > 0U && request.Height > 0U && request.NativeFormat <= 13U;
        const uint64_t shapeKey =
            validShape ? PackTextureShapeKey(request.Width, request.Height, request.NativeFormat) : 0U;
        {
            std::scoped_lock lock(mMutex);
            if (!mConfigured || !mIndexReady || !mConfiguration.LoadCustomTextures) {
                return nullptr;
            }
            hasModern = !mModernIndex.empty();
            hasLegacy = !mLegacyIndex.empty();
            hasAutoHash = mHasAutoHashTextures;
            defaultUseNewHash = mUseNewHash;
            const bool bypassShapeFilter = !validShape || !mHashAliases.empty();
            shapeInModern = hasModern && (bypassShapeFilter || mModernHasUnclassifiedShape ||
                                          mModernTextureShapes.contains(shapeKey));
            shapeInLegacy = hasLegacy && (bypassShapeFilter || mLegacyHasUnclassifiedShape ||
                                          mLegacyTextureShapes.contains(shapeKey));
            generation = mGeneration;
        }
        if (!shapeInModern && !shapeInLegacy) {
            return nullptr;
        }
        std::optional<uint64_t> modern;
        std::optional<uint64_t> legacy;
        const bool needModern = shapeInModern || (hasAutoHash && shapeInLegacy);
        const bool canLegacy = !(request.NativeFormat >= 5U && request.NativeRgba8.empty());
        const bool legacyInModern = request.LegacyHashFallback && shapeInModern;
        const bool needLegacy = canLegacy && (shapeInLegacy || legacyInModern);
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
            const auto legacyMatch = lookupIn(mLegacyIndex, legacy);
            const auto modernMatch = lookupIn(mModernIndex, modern);
            consider(legacyMatch);
            consider(modernMatch);
            if (hasAutoHash && modern.has_value()) {
                const auto cand = lookupIn(mLegacyIndex, modern);
                if (cand.second != nullptr && cand.second->AcceptsModernHash) {
                    consider(cand);
                }
            }
            if (legacyInModern && modernMatch.second == nullptr && legacy.has_value()) {
                consider(lookupIn(mModernIndex, legacy));
            }
        }
        if (!found) {
            return nullptr;
        }
        try {
            return DecodeReplacement(chosenTexture, chosenHash, generation, false, 0U, request.Width, request.Height,
                                     false, 0U, request.NativeFormat, request.NativeBytes, request.UiTexture);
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
        bool hasMaterials = false;
        bool shapeInModern = false;
        bool shapeInLegacy = false;
        uint64_t generation = 0U;
        std::filesystem::path dumpDirectory;
        const bool validShape = request.Width > 0U && request.Height > 0U && request.NativeFormat <= 13U;
        const uint64_t shapeKey =
            validShape ? PackTextureShapeKey(request.Width, request.Height, request.NativeFormat) : 0U;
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
            hasMaterials = !mMaterialIndex.empty();
            const bool bypassShapeFilter = !validShape || hasMaterials || !mHashAliases.empty();
            shapeInModern = hasModern && (bypassShapeFilter || mModernHasUnclassifiedShape ||
                                          mModernTextureShapes.contains(shapeKey));
            shapeInLegacy = hasLegacy && (bypassShapeFilter || mLegacyHasUnclassifiedShape ||
                                          mLegacyTextureShapes.contains(shapeKey));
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

        // O(1) shape filter: when no active pack (modern or legacy) contains
        // any texture with this (width, height, format) and no PBR materials,
        // hash aliases, or unclassified filenames are active, skip hashing
        // completely (avoiding multi-megabyte legacy CPU detiling on dynamic
        // atlases such as NSMB2's 1024x1024 RGBA8 tileset).
        if (!hasMaterials && validShape && !shapeInModern && !shapeInLegacy) {
            return {AzaharTextureResolveState::Missing, 0U, nullptr, false, defaultUseNewHash};
        }

        const bool needModern =
            shapeInModern || (hasAutoHash && shapeInLegacy) ||
            ((!validShape || hasMaterials) && (hasModern || hasAutoHash || (!hasLegacy && defaultUseNewHash)));
        const bool canLegacy = !(request.NativeFormat >= 5U && request.NativeRgba8.empty());
        const bool legacyInModern = request.LegacyHashFallback && shapeInModern;
        const bool needLegacy =
            canLegacy &&
            (shapeInLegacy || legacyInModern ||
             ((!validShape || hasMaterials) &&
              (hasLegacy || (!hasModern && !defaultUseNewHash) || (request.LegacyHashFallback && hasModern))));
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

        // A legacy-named file inside a use_new_hash pack, tried only when the
        // modern hash found nothing (the file is decoded as the pack's own).
        LookupMatch legacyInModernMatch;
        if (legacyInModern && modernMatch.Indexed == nullptr && legacy.has_value()) {
            legacyInModernMatch = lookupIn(mModernIndex, legacy);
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
        consider(legacyInModernMatch, true);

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
        const bool preferSyncActive = mPreferSyncUiDecodeAtomic.load(std::memory_order_acquire);
        const bool persistUi = request.UiTexture || preferSyncActive;
        if (persistUi && !mPrewarmCachePath.empty()) {
            bool alreadySeen = false;
            for (BootPrewarmEntry& existing : mObservedBootPrewarm) {
                if (existing.Hash == lookupHash) {
                    alreadySeen = true;
                    existing.UiTexture = existing.UiTexture || persistUi;
                    break;
                }
            }
            if (!alreadySeen) {
                const BootPrewarmEntry entry{
                    lookupHash,
                    chosenUseNewHash,
                    request.Width,
                    request.Height,
                    request.NativeFormat,
                    persistUi,
                };
                if (mObservedBootPrewarm.size() < kMaxBootPrewarmEntries) {
                    mObservedBootPrewarm.push_back(entry);
                } else {
                    // Preserve learned Title/File Select/UI textures by evicting
                    // the last non-UI entry if the manifest cap is already full.
                    for (auto it = mObservedBootPrewarm.rbegin(); it != mObservedBootPrewarm.rend(); ++it) {
                        if (!it->UiTexture) {
                            *it = entry;
                            break;
                        }
                    }
                }
            }
        }
        const uint64_t sourceId = ReplacementSourceId(
            chosenTexture.Path, chosenTexture.FlipPngFiles, chosenUseNewHash, mConfiguration.GenerateMipmaps,
            mConfiguration.CompactFormats, mConfiguration.DownscaleShift, mScanEpoch, request.UiTexture,
            mConfiguration.MaxWorldDimension);
        // A UI-quality decode also satisfies a non-UI request for the same file.
        const uint64_t uiSourceId =
            request.UiTexture ? sourceId
                              : ReplacementSourceId(chosenTexture.Path, chosenTexture.FlipPngFiles, chosenUseNewHash,
                                                    mConfiguration.GenerateMipmaps, mConfiguration.CompactFormats,
                                                    mConfiguration.DownscaleShift, mScanEpoch, true,
                                                    mConfiguration.MaxWorldDimension);
        if (request.LoadedSourceId != 0U &&
            (request.LoadedSourceId == sourceId || request.LoadedSourceId == uiSourceId)) {
            // The packs were reordered or toggled, and this texture still
            // comes from the file the caller shows: nothing to decode.
            return {AzaharTextureResolveState::Unchanged, lookupHash, nullptr, true, chosenUseNewHash};
        }
        const auto cached = mReplacementCache.find(lookupHash);
        const bool cachedStale =
            cached == mReplacementCache.end() || cached->second->Generation != mGeneration ||
            cached->second->UseNewHash != chosenUseNewHash ||
            cached->second->SourcePath != chosenTexture.Path ||
            (request.UiTexture && !cached->second->UiTexture) ||
            IsReplacementColorTransformStale(*cached->second);
        if (cachedStale &&
            !mFailedLoadHashes.contains(lookupHash) && !mPendingLoadGenerations.contains(lookupHash)) {
            mPendingLoadGenerations.emplace(lookupHash, PendingLoadInfo{mGeneration, chosenUseNewHash});
            LoadJob job;
            job.Hash = lookupHash;
            job.Generation = mGeneration;
            job.GenerateMipmaps = mConfiguration.GenerateMipmaps;
            job.CompactFormats = mConfiguration.CompactFormats;
            job.UseNewHash = chosenUseNewHash;
            job.DownscaleShift = mConfiguration.DownscaleShift;
            job.MaxWorldDimension = mConfiguration.MaxWorldDimension;
            job.NativeWidth = request.Width;
            job.NativeHeight = request.Height;
            job.NativeFormat = request.NativeFormat;
            job.UiTexture = request.UiTexture;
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
        } else if (request.UiTexture && mPendingLoadGenerations.contains(lookupHash)) {
            // A 3D-class (or boot prewarm) decode of this file is still
            // queued: upgrade it to UI quality before a worker takes it.
            for (LoadJob& queued : mLoadJobs) {
                if (queued.Hash == lookupHash && queued.Generation == mGeneration && !queued.UiTexture &&
                    !queued.Material.has_value() && queued.DeferredPatchBase == nullptr &&
                    queued.EditorImage == nullptr && queued.Texture.Path == chosenTexture.Path) {
                    queued.UiTexture = true;
                    queued.SourceId = sourceId;
                    break;
                }
            }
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

    AzaharTextureResolveResult ResolveByHashOrQueue(uint64_t packHash, uint16_t nativeWidth,
                                                    uint16_t nativeHeight, uint8_t nativeFormat,
                                                    bool prioritizeFront) {
        if (packHash == 0U) {
            return {AzaharTextureResolveState::Missing, 0U, nullptr};
        }
        std::unique_lock lock(mMutex);
        if (!mConfigured || !mConfiguration.LoadCustomTextures) {
            return {};
        }
        if (!mIndexReady) {
            return {AzaharTextureResolveState::Pending, packHash, nullptr};
        }
        struct LookupMatch {
            uint64_t LookupHash = 0U;
            const IndexedTexture* Indexed = nullptr;
        };
        const auto lookupIn = [&](const std::unordered_map<uint64_t, IndexedTexture>& table) -> LookupMatch {
            if (table.empty()) {
                return {};
            }
            if (const auto it = table.find(packHash); it != table.end()) {
                return {packHash, &it->second};
            }
            if (!mHashAliases.empty()) {
                if (const auto canonical = FindAliasLocked(packHash); canonical.has_value()) {
                    if (const auto it = table.find(*canonical); it != table.end()) {
                        return {*canonical, &it->second};
                    }
                }
            }
            return {};
        };
        const LookupMatch modernMatch = lookupIn(mModernIndex);
        const LookupMatch legacyMatch = lookupIn(mLegacyIndex);
        LookupMatch chosen{};
        bool chosenUseNewHash = mUseNewHash;
        const auto consider = [&](const LookupMatch& candidate, bool useNewHash) noexcept {
            if (candidate.Indexed == nullptr) return;
            if (chosen.Indexed == nullptr || candidate.Indexed->Priority < chosen.Indexed->Priority) {
                chosen = candidate;
                chosenUseNewHash = useNewHash;
            }
        };
        consider(legacyMatch, false);
        consider(modernMatch, true);
        if (chosen.Indexed == nullptr) {
            return {AzaharTextureResolveState::Missing, packHash, nullptr, true, mUseNewHash};
        }
        const uint64_t lookupHash = chosen.LookupHash;
        const IndexedTexture& chosenTexture = *chosen.Indexed;
        const uint64_t sourceId = ReplacementSourceId(
            chosenTexture.Path, chosenTexture.FlipPngFiles, chosenUseNewHash, mConfiguration.GenerateMipmaps,
            mConfiguration.CompactFormats, mConfiguration.DownscaleShift, mScanEpoch, /*uiTexture=*/false,
            mConfiguration.MaxWorldDimension);
        const auto cached = mReplacementCache.find(lookupHash);
        const bool cachedStale =
            cached == mReplacementCache.end() || cached->second->Generation != mGeneration ||
            cached->second->UseNewHash != chosenUseNewHash ||
            cached->second->SourcePath != chosenTexture.Path ||
            IsReplacementColorTransformStale(*cached->second);
        if (cachedStale &&
            !mFailedLoadHashes.contains(lookupHash) && !mPendingLoadGenerations.contains(lookupHash)) {
            mPendingLoadGenerations.emplace(lookupHash, PendingLoadInfo{mGeneration, chosenUseNewHash});
            LoadJob job;
            job.Hash = lookupHash;
            job.Generation = mGeneration;
            job.GenerateMipmaps = mConfiguration.GenerateMipmaps;
            job.CompactFormats = mConfiguration.CompactFormats;
            job.UseNewHash = chosenUseNewHash;
            job.DownscaleShift = mConfiguration.DownscaleShift;
            job.MaxWorldDimension = mConfiguration.MaxWorldDimension;
            job.NativeWidth = nativeWidth;
            job.NativeHeight = nativeHeight;
            job.NativeFormat = nativeFormat;
            job.UiTexture = false;
            job.SourceId = sourceId;
            job.Texture = chosenTexture;
            job.Texture.UseNewHash = chosenUseNewHash;
            if (prioritizeFront) {
                mLoadJobs.push_front(std::move(job));
            } else {
                mLoadJobs.push_back(std::move(job));
            }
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
            ReleaseProactiveResidentAccountingLocked(hash);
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
                ReleaseProactiveResidentAccountingLocked(hash);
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
        status.DiskIndexCacheHits = static_cast<size_t>(mDiskIndexCacheHits);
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

    bool MayHaveModernTexture(uint16_t width, uint16_t height, uint8_t nativeFormat) const noexcept {
        if (!mHasModernTexturesAtomic.load(std::memory_order_acquire) || width == 0U || height == 0U ||
            nativeFormat > 13U) {
            return false;
        }
        std::scoped_lock lock(mMutex);
        if (mModernHasUnclassifiedShape || !mHashAliases.empty()) {
            return true;
        }
        return mModernTextureShapes.contains(PackTextureShapeKey(width, height, nativeFormat));
    }
    bool MayHaveAnyTexture(uint16_t width, uint16_t height, uint8_t nativeFormat) const noexcept {
        if (width == 0U || height == 0U || nativeFormat > 13U) {
            return false;
        }
        if (!mIndexReadyAtomic.load(std::memory_order_acquire)) {
            return true;
        }
        std::scoped_lock lock(mMutex);
        if (!mIndexReady) {
            return true;
        }
        if (mModernIndex.empty() && mLegacyIndex.empty() && mMaterialIndex.empty()) {
            return false;
        }
        if (!mMaterialIndex.empty() || !mHashAliases.empty() ||
            mModernHasUnclassifiedShape || mLegacyHasUnclassifiedShape) {
            return true;
        }
        const uint64_t key = PackTextureShapeKey(width, height, nativeFormat);
        return mModernTextureShapes.contains(key) || mLegacyTextureShapes.contains(key);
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
    void SetSceneTransitionSync(bool enabled, bool allowBlockingWait, bool allowUploadBoost) noexcept {
        const bool prev = mSceneTransitionSyncAtomic.exchange(enabled, std::memory_order_acq_rel);
        mSceneTransitionBlockingWaitAtomic.store(enabled && allowBlockingWait, std::memory_order_release);
        mSceneTransitionUploadBoostAtomic.store(enabled && allowUploadBoost, std::memory_order_release);
        if (enabled && !prev) {
            std::scoped_lock lock(mMutex);
            mWorkAvailable.notify_all();
        }
    }
    bool SceneTransitionSync() const noexcept {
        return mSceneTransitionSyncAtomic.load(std::memory_order_acquire);
    }
    bool SceneTransitionBlockingWait() const noexcept {
        return mSceneTransitionBlockingWaitAtomic.load(std::memory_order_acquire);
    }
    bool SceneTransitionUploadBoost() const noexcept {
        return mSceneTransitionUploadBoostAtomic.load(std::memory_order_acquire);
    }
    void SetTransitionCurtainDrainActive(bool active) noexcept {
        const bool prev = mTransitionCurtainDrainAtomic.exchange(active, std::memory_order_acq_rel);
        if (active && !prev) {
            std::scoped_lock lock(mMutex);
            mWorkAvailable.notify_all();
        }
    }
    bool TransitionCurtainDrainActive() const noexcept {
        return mTransitionCurtainDrainAtomic.load(std::memory_order_acquire);
    }
    bool HasPendingLoads() const noexcept {
        return mHasPendingLoadsAtomic.load(std::memory_order_acquire);
    }
    uint32_t PendingLoadsCount() const noexcept {
        return mPendingLoadsCountAtomic.load(std::memory_order_acquire);
    }
    size_t ProactivePrewarmLoadedCount() const noexcept {
        return mProactivePrewarmLoadedCount.load(std::memory_order_acquire);
    }
    uint64_t ProactivePrewarmResidentBytes() const noexcept {
        std::scoped_lock lock(mMutex);
        return mProactiveResidentBytes;
    }
    void SetProactivePrewarmBudgetBytesForTest(uint64_t budgetBytes) noexcept {
        std::scoped_lock lock(mMutex);
        mProactiveBudgetBytes = budgetBytes;
        mWorkAvailable.notify_all();
    }
    void SetEnforceSwitchTextureLimitsForTest(bool enabled) noexcept {
        mEnforceSwitchLimits.store(enabled, std::memory_order_release);
    }
    void WaitForProactivePrewarm() {
        std::unique_lock lock(mMutex);
        mIdle.wait(lock, [&] {
            return mStopping ||
                   (!mBuilding && !mRebuildRequested && mPendingLoads == 0U && mProactiveInFlight == 0U &&
                    (mProactivePrewarmJobs.empty() || mProactiveResidentBytes >= mProactiveBudgetBytes));
        });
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
        mIdle.wait(lock, [&] { return mStopping || (!mBuilding && !mRebuildRequested && mPendingDumps == 0U); });
    }
    void WaitForPendingLoads() {
        std::unique_lock lock(mMutex);
        mIdle.wait(lock, [&] { return mStopping || (!mBuilding && !mRebuildRequested && mPendingLoads == 0U); });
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
        mPendingLoadsCountAtomic.store(
            static_cast<uint32_t>(std::min<size_t>(mPendingLoads, UINT32_MAX)),
            std::memory_order_release);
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

    static bool IsReplacementColorTransformStale(const AzaharTextureReplacement& replacement) noexcept {
        if (!replacement.ColorTransformApplied) {
            return false;
        }
        const auto& ct = GetTextureColorTransformHooks();
        return !ct.ShouldTransform() || ct.Revision() != replacement.ColorTransformRevision;
    }

    AzaharTextureResolveResult PollLocked(uint64_t hash) const {
        if (!mConfigured || !mConfiguration.LoadCustomTextures) return {};
        if (const auto pending = mPendingLoadGenerations.find(hash); pending != mPendingLoadGenerations.end()) {
            // If an already-decoded same-generation HD replacement exists (e.g.
            // upgrading from UiTexture=false to UiTexture=true), keep returning
            // the cached HD replacement with UpgradePending=true so the blurry
            // native texture never flashes while the upgrade decodes.
            if (const auto cached = mReplacementCache.find(hash);
                cached != mReplacementCache.end() && cached->second != nullptr &&
                cached->second->Generation == mGeneration &&
                !IsReplacementColorTransformStale(*cached->second)) {
                return {AzaharTextureResolveState::Ready, hash, cached->second, true, cached->second->UseNewHash, true};
            }
            return {AzaharTextureResolveState::Pending, hash, nullptr, mIndexReady, pending->second.UseNewHash, false};
        }
        if (const auto cached = mReplacementCache.find(hash);
            cached != mReplacementCache.end() && cached->second != nullptr &&
            !IsReplacementColorTransformStale(*cached->second))
            return {AzaharTextureResolveState::Ready, hash, cached->second, true, cached->second->UseNewHash, false};
        if (const auto failed = mFailedLoadHashes.find(hash); failed != mFailedLoadHashes.end())
            return {AzaharTextureResolveState::Failed, hash, nullptr, true, failed->second, false};
        if (!mIndexReady)
            return {AzaharTextureResolveState::Pending, hash, nullptr, false, mUseNewHash, false};
        return {AzaharTextureResolveState::Missing, hash, nullptr, true, mUseNewHash, false};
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
                 const std::filesystem::path& prewarmCachePath, bool shouldLoadPrewarm,
                 bool bypassDiskIndexCache) {
        MultiPackIndexResult indexed;
        bool dumpModern = true;
        std::string error;
        const bool reusedScan = scan != nullptr;
        bool diskCacheHit = false;
        std::vector<BootPrewarmEntry> prewarmEntries;
        try {
            const std::filesystem::path diskCachePath = DerivePackIndexCachePath(prewarmCachePath);
            indexed = DiscoverAndIndexPacks(loadDirectory, packPreferences, &error, &scan,
                                            diskCachePath, bypassDiskIndexCache, &diskCacheHit);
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
        if (diskCacheHit) {
            ++mDiskIndexCacheHits;
        }
        if (serial == mRebuildSerial) {
            mLastError = !error.empty() ? error : indexed.PackWarning;
            if (error.empty() || !mIndexReady) {
                if (!error.empty()) {
                    indexed.ModernIndex.clear();
                    indexed.LegacyIndex.clear();
                    indexed.ModernTextureShapes.clear();
                    indexed.ModernHasUnclassifiedShape = false;
                    indexed.LegacyTextureShapes.clear();
                    indexed.LegacyHasUnclassifiedShape = false;
                    indexed.Materials.clear();
                    indexed.DiscoveredPacks.clear();
                }
                if (mIndexReady && indexed.EffectiveUseNewHash != mUseNewHash) {
                    mReplacementCache.clear();
                    mProactiveResidentSizes.clear();
                    mProactiveResidentBytes = 0U;
                    mMaterialCache.clear();
                }
                mDiscoveredPacks = std::move(indexed.DiscoveredPacks);
                mModernIndex = std::move(indexed.ModernIndex);
                mLegacyIndex = std::move(indexed.LegacyIndex);
                mModernTextureShapes = std::move(indexed.ModernTextureShapes);
                mModernHasUnclassifiedShape = indexed.ModernHasUnclassifiedShape;
                mLegacyTextureShapes = std::move(indexed.LegacyTextureShapes);
                mLegacyHasUnclassifiedShape = indexed.LegacyHasUnclassifiedShape;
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
                    const bool evicted = (winner == nullptr || winner->Path != entry.second->SourcePath);
                    if (evicted) {
                        ReleaseProactiveResidentAccountingLocked(entry.first);
                    }
                    return evicted;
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
                    // Partition boot prewarm into a blocking critical set
                    // (matched UI seeds + matched learned UI textures + remaining
                    // matched title seeds, capped at kMaxBlockingBootPrewarmEntries)
                    // queued first, followed by non-blocking background 3D textures.
                    // Check index membership BEFORE counting against caps so
                    // unmatched seeds never starve real pack textures, and enqueue
                    // learned UI entries ahead of non-UI seeds so 64 non-UI seeds
                    // can never crowd out learned Title/File Select/HUD sheets.
                    const auto findIndexedTexture = [&](const BootPrewarmEntry& e) -> const IndexedTexture* {
                        return FindIndexedBootPrewarmTextureLocked(e);
                    };
                    struct QueuedPrewarmItem {
                        BootPrewarmEntry Entry;
                        const IndexedTexture* FoundTex = nullptr;
                        bool Blocking = false;
                    };
                    std::vector<QueuedPrewarmItem> blockingItems;
                    std::vector<QueuedPrewarmItem> backgroundItems;
                    blockingItems.reserve(kMaxBlockingBootPrewarmEntries);
                    backgroundItems.reserve(std::min(prewarmEntries.size() + mBootPrewarmSeeds.size(), kMaxBootPrewarmEntries));
                    std::unordered_set<uint64_t> seenHashes;
                    auto totalQueued = [&]() noexcept {
                        return blockingItems.size() + backgroundItems.size();
                    };
                    auto enqueueEntry = [&](const BootPrewarmEntry& e, bool allowBlocking) {
                        if (totalQueued() >= kMaxBootPrewarmEntries || e.Hash == 0U) {
                            return;
                        }
                        const IndexedTexture* foundTex = findIndexedTexture(e);
                        if (foundTex == nullptr) {
                            return;
                        }
                        if (!seenHashes.insert(e.Hash).second) {
                            return;
                        }
                        if (allowBlocking && blockingItems.size() < kMaxBlockingBootPrewarmEntries) {
                            blockingItems.push_back({e, foundTex, true});
                        } else {
                            backgroundItems.push_back({e, foundTex, false});
                        }
                    };
                    // 1a. Matched built-in blocking UI title seeds first.
                    for (const BootPrewarmEntry& e : mBootPrewarmSeeds) {
                        if (e.UiTexture && e.Blocking) {
                            enqueueEntry(e, true);
                        }
                    }
                    // 1b. Matched persisted manifest UI textures next (guaranteed
                    //     never crowded out by non-UI seeds).
                    for (const BootPrewarmEntry& e : prewarmEntries) {
                        if (e.UiTexture) {
                            enqueueEntry(e, true);
                        }
                    }
                    // 1c. Remaining matched built-in blocking non-UI title seeds
                    //     fill any remaining blocking slots, then overflow to background.
                    for (const BootPrewarmEntry& e : mBootPrewarmSeeds) {
                        if (!e.UiTexture && e.Blocking) {
                            enqueueEntry(e, true);
                        }
                    }
                    // 2a. Explicit non-blocking title seeds (e.g. world textures)
                    //     decode asynchronously in the background after boot starts.
                    for (const BootPrewarmEntry& e : mBootPrewarmSeeds) {
                        if (!e.Blocking) {
                            enqueueEntry(e, false);
                        }
                    }
                    // 2b. Remaining matched persisted manifest 3D/world textures
                    //     decode asynchronously in the background after boot starts.
                    for (const BootPrewarmEntry& e : prewarmEntries) {
                        if (!e.UiTexture) {
                            enqueueEntry(e, false);
                        }
                    }
                    std::vector<QueuedPrewarmItem> merged;
                    merged.reserve(totalQueued());
                    for (auto& item : blockingItems) {
                        merged.push_back(std::move(item));
                    }
                    for (auto& item : backgroundItems) {
                        merged.push_back(std::move(item));
                    }
                    mSavedBootPrewarm = prewarmEntries;
                    MergeBootPrewarmUnionLocked(prewarmEntries);
                    RebuildBootPrewarmHashSetLocked();
                    uint32_t queuedPrewarm = 0U;
                    uint32_t queuedBlocking = 0U;
                    if (!merged.empty()) {
                        for (const QueuedPrewarmItem& item : merged) {
                            const BootPrewarmEntry& e = item.Entry;
                            const IndexedTexture* foundTex = item.FoundTex;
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
                                mConfiguration.CompactFormats, mConfiguration.DownscaleShift, mScanEpoch,
                                e.UiTexture, mConfiguration.MaxWorldDimension);
                            mPendingLoadGenerations.emplace(e.Hash, PendingLoadInfo{mGeneration, e.UseNewHash});
                            LoadJob job;
                            job.Hash = e.Hash;
                            job.Generation = mGeneration;
                            job.GenerateMipmaps = mConfiguration.GenerateMipmaps;
                            job.CompactFormats = mConfiguration.CompactFormats;
                            job.UseNewHash = e.UseNewHash;
                            job.DownscaleShift = mConfiguration.DownscaleShift;
                            job.MaxWorldDimension = mConfiguration.MaxWorldDimension;
                            job.NativeWidth = e.Width;
                            job.NativeHeight = e.Height;
                            job.NativeFormat = e.NativeFormat;
                            job.UiTexture = e.UiTexture;
                            job.SourceId = srcId;
                            job.Texture = tex;
                            job.Texture.UseNewHash = e.UseNewHash;
                            job.IsBootPrewarm = true;
                            job.IsBootPrewarmBlocking = item.Blocking;
                            mLoadJobs.push_back(std::move(job));
                            ++mPendingLoads;
                            ++queuedPrewarm;
                            if (item.Blocking) {
                                ++queuedBlocking;
                            }
                        }
                        SyncPendingLoadsLocked();
                    }
                    mBootPrewarmTotal.store(queuedPrewarm, std::memory_order_release);
                    mBootPrewarmDone.store(0U, std::memory_order_release);
                    mBootPrewarmBlockingTotal.store(queuedBlocking, std::memory_order_release);
                    mBootPrewarmBlockingDone.store(0U, std::memory_order_release);
                    mBootPrewarmPendingIndex.store(false, std::memory_order_release);
                    EnqueueProactivePrewarmLocked(prewarmEntries);
                    if (queuedPrewarm > 0U || !mProactivePrewarmJobs.empty()) {
                        mWorkAvailable.notify_all();
                    }
                } else {
                    mBootPrewarmPendingIndex.store(false, std::memory_order_release);
                    if (error.empty() && mConfiguration.LoadCustomTextures) {
                        EnqueueProactivePrewarmLocked(mObservedBootPrewarm);
                        if (!mProactivePrewarmJobs.empty()) {
                            mWorkAvailable.notify_all();
                        }
                    } else {
                        mProactivePrewarmJobs.clear();
                    }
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
        if (job.IsProactivePrewarm) {
            if (mHasPendingLoadsAtomic.load(std::memory_order_acquire) ||
                mSyncWaiters.load(std::memory_order_acquire) != 0U) {
                // Immediately yield proactive work back to the queue whenever
                // visible on-demand loads arrive so title/menu/live draws are
                // never starved behind background predecoding.
                std::scoped_lock lock(mMutex);
                if (mProactiveInFlight > 0U) {
                    --mProactiveInFlight;
                }
                if (job.Generation == mGeneration && mConfiguration.LoadCustomTextures &&
                    !mReplacementCache.contains(job.Hash) && !mPendingLoadGenerations.contains(job.Hash) &&
                    !mFailedLoadHashes.contains(job.Hash)) {
                    mProactivePrewarmJobs.push_front(job);
                }
                mIdle.notify_all();
                return;
            }
            std::shared_ptr<const AzaharTextureReplacement> replacement;
            try {
                replacement = DecodeReplacement(job.Texture, job.Hash, job.Generation, job.GenerateMipmaps,
                                                job.DownscaleShift, job.NativeWidth, job.NativeHeight,
                                                job.CompactFormats, job.SourceId, job.NativeFormat,
                                                job.NativeBytes, job.UiTexture, job.MaxWorldDimension,
                                                mEnforceSwitchLimits.load(std::memory_order_acquire));
            } catch (const std::exception&) {
                replacement.reset();
            }
            std::scoped_lock lock(mMutex);
            if (mProactiveInFlight > 0U) {
                --mProactiveInFlight;
            }
            if (replacement != nullptr && job.Generation == mGeneration && mConfiguration.LoadCustomTextures &&
                !mReplacementCache.contains(job.Hash) && !mFailedLoadHashes.contains(job.Hash)) {
                const uint64_t bytes = ReplacementDecodedBytes(*replacement);
                if (mProactiveResidentBytes + bytes <= mProactiveBudgetBytes) {
                    mReplacementCache.insert_or_assign(job.Hash, std::move(replacement));
                    mProactiveResidentSizes.insert_or_assign(job.Hash, bytes);
                    mProactiveResidentBytes += bytes;
                    mProactivePrewarmLoadedCount.fetch_add(1U, std::memory_order_acq_rel);
                    SyncLoadedTexturesLocked();
                } else {
                    // Budget reached: drop remaining proactive queue entries cleanly.
                    mRetiredReplacements.push_back(std::move(replacement));
                    mProactivePrewarmJobs.clear();
                }
            } else if (replacement != nullptr) {
                mRetiredReplacements.push_back(std::move(replacement));
            }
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
                                                job.NativeBytes, job.UiTexture, job.MaxWorldDimension,
                                                mEnforceSwitchLimits.load(std::memory_order_acquire));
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
            if (job.IsBootPrewarmBlocking) {
                mBootPrewarmBlockingDone.fetch_add(1U, std::memory_order_acq_rel);
            }
        }
        --mPendingLoads;
        SyncPendingLoadsLocked();
        mIdle.notify_all();
    }
#if defined(__SWITCH__)
    void DecodeWorkerMain() {
        int currentPriority = ResolveSwitchTexturePackWorkerPriority(false);
        (void)svcSetThreadPriority(CUR_THREAD_HANDLE, currentPriority);
        // Spread decode workers across cores 1 (mWorker) and 2 (mDecodeWorker)
        // with mask 0x6 (cores 1|2) so parallel PNG decoding scales across both
        // background cores during boot while staying strictly below Render (0x2D)
        // and off core 0 (game thread).
        (void)svcSetThreadCoreMask(CUR_THREAD_HANDLE, 2, 0x6);
        for (;;) {
            LoadJob load;
            {
                std::unique_lock lock(mMutex);
                mWorkAvailable.wait(lock, [&] {
                    return mStopping ||
                           (!mBuilding && !mRebuildRequested &&
                            (!mLoadJobs.empty() || CanRunProactivePrewarmLocked()));
                });
                if (mStopping) {
                    return;
                }
                if (mBuilding || mRebuildRequested) {
                    continue;
                }
                if (!mLoadJobs.empty()) {
                    load = std::move(mLoadJobs.front());
                    mLoadJobs.pop_front();
                    if (!load.EditorImage && load.Generation != mGeneration) {
                        if (load.IsBootPrewarm) {
                            mBootPrewarmDone.fetch_add(1U, std::memory_order_acq_rel);
                            if (load.IsBootPrewarmBlocking) {
                                mBootPrewarmBlockingDone.fetch_add(1U, std::memory_order_acq_rel);
                            }
                        }
                        --mPendingLoads;
                        SyncPendingLoadsLocked();
                        mIdle.notify_all();
                        continue;
                    }
                } else if (TryPopProactivePrewarmLocked(load)) {
                    // Low-priority proactive UI/HUD/small texture decode.
                } else {
                    continue;
                }
            }
            const bool bootBlockingActive =
                mBootPrewarmBlockingTotal.load(std::memory_order_acquire) >
                mBootPrewarmBlockingDone.load(std::memory_order_acquire);
            const bool transitionActive =
                mSceneTransitionSyncAtomic.load(std::memory_order_acquire);
            const bool preferSyncActive =
                mPreferSyncUiDecodeAtomic.load(std::memory_order_acquire);
            const bool onDemandWork =
                !load.IsProactivePrewarm || mHasPendingLoadsAtomic.load(std::memory_order_acquire);
            const int targetPriority = ResolveSwitchTexturePackWorkerPriority(
                bootBlockingActive || transitionActive || preferSyncActive || onDemandWork);
            if (targetPriority != currentPriority) {
                (void)svcSetThreadPriority(CUR_THREAD_HANDLE, targetPriority);
                currentPriority = targetPriority;
            }
            Load(load);
        }
    }
    void TransitionDecodeWorkerMain() {
        int currentPriority = ResolveSwitchTransitionDecodeWorkerPriority(false);
        (void)svcSetThreadPriority(CUR_THREAD_HANDLE, currentPriority);
        // 3rd auxiliary decode worker restricted to cores 1|2 at priority 0x34
        // (strictly below Audio 0x2B, Render 0x2C, GX 0x2D, Plan 0x2E, and
        // primary pack decoders 0x32). Only drains on-demand mLoadJobs during
        // boot prewarm or black-curtain / scene transition bursts so microSD
        // read stalls overlap with PNG zlib inflation with zero gameplay cost.
        (void)svcSetThreadCoreMask(CUR_THREAD_HANDLE, 1, 0x6);
        auto assistActive = [&]() noexcept -> bool {
            return mTransitionCurtainDrainAtomic.load(std::memory_order_acquire) ||
                   mSceneTransitionSyncAtomic.load(std::memory_order_acquire) ||
                   (mBootPrewarmBlockingTotal.load(std::memory_order_acquire) >
                    mBootPrewarmBlockingDone.load(std::memory_order_acquire));
        };
        for (;;) {
            LoadJob load;
            {
                std::unique_lock lock(mMutex);
                mWorkAvailable.wait(lock, [&] {
                    return mStopping ||
                           (!mBuilding && !mRebuildRequested && !mLoadJobs.empty() && assistActive());
                });
                if (mStopping) {
                    return;
                }
                if (mBuilding || mRebuildRequested || mLoadJobs.empty() || !assistActive()) {
                    continue;
                }
                load = std::move(mLoadJobs.front());
                mLoadJobs.pop_front();
                if (!load.EditorImage && load.Generation != mGeneration) {
                    if (load.IsBootPrewarm) {
                        mBootPrewarmDone.fetch_add(1U, std::memory_order_acq_rel);
                        if (load.IsBootPrewarmBlocking) {
                            mBootPrewarmBlockingDone.fetch_add(1U, std::memory_order_acq_rel);
                        }
                    }
                    --mPendingLoads;
                    SyncPendingLoadsLocked();
                    mIdle.notify_all();
                    continue;
                }
            }
            const int targetPriority = ResolveSwitchTransitionDecodeWorkerPriority(assistActive());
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
            bool bypassDiskIndexCache = false;
            bool writingPrewarm = false;
            bool loading = false;
            {
                std::unique_lock lock(mMutex);
                mWorkAvailable.wait(lock, [&] {
                    return mStopping || mRebuildRequested || mPrewarmWriteRequested || !mLoadJobs.empty() ||
                           !mDumpJobs.empty() || !mRetiredReplacements.empty() ||
                           (!mBuilding && CanRunProactivePrewarmLocked());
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
                    bypassDiskIndexCache = mBypassDiskIndexCache;
                    mBypassDiskIndexCache = false;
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
                            if (load.IsBootPrewarmBlocking) {
                                mBootPrewarmBlockingDone.fetch_add(1U, std::memory_order_acq_rel);
                            }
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
                } else if (!mBuilding && TryPopProactivePrewarmLocked(load)) {
                    loading = true;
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
                const bool bootBlockingActive =
                    mBootPrewarmPendingIndex.load(std::memory_order_acquire) ||
                    mBootPrewarmBlockingTotal.load(std::memory_order_acquire) >
                        mBootPrewarmBlockingDone.load(std::memory_order_acquire);
                const bool transitionActive =
                    mSceneTransitionSyncAtomic.load(std::memory_order_acquire);
                const bool preferSyncActive =
                    mPreferSyncUiDecodeAtomic.load(std::memory_order_acquire);
                const bool onDemandWork =
                    (loading && !load.IsProactivePrewarm) || rebuild != 0 ||
                    mHasPendingLoadsAtomic.load(std::memory_order_acquire);
                const int targetPriority = ResolveSwitchTexturePackWorkerPriority(
                    bootBlockingActive || transitionActive || preferSyncActive || onDemandWork);
                if (targetPriority != currentPriority) {
                    (void)svcSetThreadPriority(CUR_THREAD_HANDLE, targetPriority);
                    currentPriority = targetPriority;
                }
            }
#endif
            if (rebuild != 0) {
                Rebuild(configuration, rebuild, loadDirectory, dumpDirectory, packPreferences, std::move(scan),
                        scanEpoch, prewarmCachePath, shouldLoadPrewarm, bypassDiskIndexCache);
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

    void ReleaseProactiveResidentAccountingLocked(uint64_t hash) noexcept {
        if (const auto it = mProactiveResidentSizes.find(hash); it != mProactiveResidentSizes.end()) {
            mProactiveResidentBytes -= std::min(mProactiveResidentBytes, it->second);
            mProactiveResidentSizes.erase(it);
        }
    }

    [[nodiscard]] bool CanRunProactivePrewarmLocked() const noexcept {
        return !mProactivePrewarmJobs.empty() && mLoadJobs.empty() &&
               mSyncWaiters.load(std::memory_order_acquire) == 0U &&
               mProactiveResidentBytes < mProactiveBudgetBytes;
    }

    bool TryPopProactivePrewarmLocked(LoadJob& outJob) {
        if (!mLoadJobs.empty() || mSyncWaiters.load(std::memory_order_acquire) != 0U) {
            return false;
        }
        while (!mProactivePrewarmJobs.empty()) {
            if (!mLoadJobs.empty() || mSyncWaiters.load(std::memory_order_acquire) != 0U) {
                return false;
            }
            if (mProactiveResidentBytes >= mProactiveBudgetBytes) {
                mProactivePrewarmJobs.clear();
                mIdle.notify_all();
                return false;
            }
            LoadJob candidate = std::move(mProactivePrewarmJobs.front());
            mProactivePrewarmJobs.pop_front();
            if (candidate.Generation != mGeneration || !mConfiguration.LoadCustomTextures ||
                mReplacementCache.contains(candidate.Hash) || mPendingLoadGenerations.contains(candidate.Hash) ||
                mFailedLoadHashes.contains(candidate.Hash)) {
                continue;
            }
            ++mProactiveInFlight;
            outJob = std::move(candidate);
            return true;
        }
        mIdle.notify_all();
        return false;
    }

    void EnqueueProactivePrewarmLocked(const std::vector<BootPrewarmEntry>& manifestEntries) {
        mProactivePrewarmJobs.clear();
        if (!mConfiguration.LoadCustomTextures || mProactiveBudgetBytes == 0U ||
            (mModernIndex.empty() && mLegacyIndex.empty())) {
            return;
        }
        struct ProactiveCandidate {
            uint64_t Hash = 0U;
            const IndexedTexture* Tex = nullptr;
            bool UseNewHash = true;
            bool UiTexture = false;
            uint16_t NativeWidth = 0U;
            uint16_t NativeHeight = 0U;
            uint8_t NativeFormat = 0xFFU;
            uint8_t Tier = 2U; // 0 = learned UI manifest, 1 = UI/HUD path, 2 = small <= 512x512
            uint64_t Area = 0U;
        };
        std::vector<ProactiveCandidate> candidates;
        std::unordered_set<uint64_t> seen;
        const auto alreadyHandled = [&](uint64_t hash) {
            return hash == 0U || mReplacementCache.contains(hash) || mPendingLoadGenerations.contains(hash) ||
                   mFailedLoadHashes.contains(hash);
        };
        const auto addCandidate = [&](uint64_t hash, const IndexedTexture& tex, bool useNewHash, bool uiTexture,
                                      uint16_t w, uint16_t h, uint8_t fmt, uint8_t tier) {
            if (alreadyHandled(hash) || !seen.insert(hash).second) {
                return;
            }
            const uint64_t area = (w > 0U && h > 0U)
                                      ? static_cast<uint64_t>(w) * static_cast<uint64_t>(h)
                                      : (uint64_t{512U} * 512U);
            candidates.push_back({hash, &tex, useNewHash, uiTexture, w, h, fmt, tier, area});
        };
        // Tier 0: Learned UiTexture=true entries from persisted manifest beyond blocking cap.
        for (const BootPrewarmEntry& e : manifestEntries) {
            if (!e.UiTexture || e.Hash == 0U) continue;
            const auto& table = e.UseNewHash ? mModernIndex : mLegacyIndex;
            if (const auto it = table.find(e.Hash); it != table.end()) {
                addCandidate(e.Hash, it->second, e.UseNewHash, true,
                             e.Width != 0U ? e.Width : it->second.NativeWidth,
                             e.Height != 0U ? e.Height : it->second.NativeHeight,
                             e.NativeFormat != 0xFFU ? e.NativeFormat : it->second.NativeFormat, 0U);
            }
        }
        // Tier 1 only: explicit UI/HUD/menu/font/icon/title/file-select paths.
        // Do NOT flood flat packs with Tier-2 small world textures, which would
        // occupy decode workers and starve on-demand Title/File Select loads.
        const auto scanIndex = [&](const std::unordered_map<uint64_t, IndexedTexture>& table, bool useNewHash) {
            for (const auto& [hash, tex] : table) {
                if (alreadyHandled(hash)) continue;
                const std::string relStr =
                    !mLoadDirectory.empty()
                        ? tex.Path.lexically_relative(mLoadDirectory).generic_string()
                        : tex.Path.generic_string();
                const bool uiPath = IsProactiveUiTexturePath(relStr.empty() ? tex.Path.generic_string() : relStr);
                if (uiPath) {
                    addCandidate(hash, tex, useNewHash, true, tex.NativeWidth, tex.NativeHeight, tex.NativeFormat, 1U);
                }
            }
        };
        scanIndex(mModernIndex, true);
        scanIndex(mLegacyIndex, false);
        std::sort(candidates.begin(), candidates.end(), [](const ProactiveCandidate& a, const ProactiveCandidate& b) {
            if (a.Tier != b.Tier) return a.Tier < b.Tier;
            if (a.Area != b.Area) return a.Area < b.Area;
            if (a.Tex->Priority != b.Tex->Priority) return a.Tex->Priority < b.Tex->Priority;
            return a.Hash < b.Hash;
        });
        constexpr size_t kMaxProactiveQueueEntries = 512U;
        const size_t limit = std::min(candidates.size(), kMaxProactiveQueueEntries);
        for (size_t i = 0U; i < limit; ++i) {
            const ProactiveCandidate& c = candidates[i];
            const IndexedTexture& tex = *c.Tex;
            const uint64_t srcId = ReplacementSourceId(
                tex.Path, tex.FlipPngFiles, c.UseNewHash, mConfiguration.GenerateMipmaps,
                mConfiguration.CompactFormats, mConfiguration.DownscaleShift, mScanEpoch,
                c.UiTexture, mConfiguration.MaxWorldDimension);
            LoadJob job;
            job.Hash = c.Hash;
            job.Generation = mGeneration;
            job.GenerateMipmaps = mConfiguration.GenerateMipmaps;
            job.CompactFormats = mConfiguration.CompactFormats;
            job.UseNewHash = c.UseNewHash;
            job.DownscaleShift = mConfiguration.DownscaleShift;
            job.MaxWorldDimension = mConfiguration.MaxWorldDimension;
            job.NativeWidth = c.NativeWidth;
            job.NativeHeight = c.NativeHeight;
            job.NativeFormat = c.NativeFormat;
            job.UiTexture = c.UiTexture;
            job.SourceId = srcId;
            job.Texture = tex;
            job.Texture.UseNewHash = c.UseNewHash;
            job.IsProactivePrewarm = true;
            mProactivePrewarmJobs.push_back(std::move(job));
        }
    }

    const IndexedTexture* FindIndexedBootPrewarmTextureLocked(const BootPrewarmEntry& e) const noexcept {
        if (e.Hash == 0U) {
            return nullptr;
        }
        if (e.UseNewHash) {
            if (const auto it = mModernIndex.find(e.Hash); it != mModernIndex.end()) {
                return &it->second;
            }
            if (mHasAutoHashTextures) {
                if (const auto it2 = mLegacyIndex.find(e.Hash);
                    it2 != mLegacyIndex.end() && it2->second.AcceptsModernHash) {
                    return &it2->second;
                }
            }
            return nullptr;
        }
        if (const auto it = mLegacyIndex.find(e.Hash); it != mLegacyIndex.end()) {
            return &it->second;
        }
        return nullptr;
    }

    void EnqueueLateBootPrewarmSeedsLocked() {
        if (!mConfigured || !mConfiguration.LoadCustomTextures || !mIndexReady || !mBootPrewarmQueued ||
            mBootPrewarmSeeds.empty()) {
            return;
        }
        struct LatePrewarmItem {
            BootPrewarmEntry Entry;
            const IndexedTexture* FoundTex = nullptr;
            bool Blocking = false;
        };
        const uint32_t existingBlocking = mBootPrewarmBlockingTotal.load(std::memory_order_acquire);
        const size_t remainingBlockingSlots =
            existingBlocking < kMaxBlockingBootPrewarmEntries
                ? (kMaxBlockingBootPrewarmEntries - existingBlocking)
                : 0U;
        std::vector<LatePrewarmItem> blockingItems;
        std::vector<LatePrewarmItem> backgroundItems;
        blockingItems.reserve(std::min(mBootPrewarmSeeds.size(), remainingBlockingSlots));
        backgroundItems.reserve(mBootPrewarmSeeds.size());
        std::unordered_set<uint64_t> seenHashes;
        auto addSeed = [&](const BootPrewarmEntry& e, bool allowBlocking) {
            if (e.Hash == 0U || mReplacementCache.contains(e.Hash) ||
                mPendingLoadGenerations.contains(e.Hash) || mFailedLoadHashes.contains(e.Hash)) {
                return;
            }
            const IndexedTexture* foundTex = FindIndexedBootPrewarmTextureLocked(e);
            if (foundTex == nullptr || !seenHashes.insert(e.Hash).second) {
                return;
            }
            if (allowBlocking && blockingItems.size() < remainingBlockingSlots) {
                blockingItems.push_back({e, foundTex, true});
            } else {
                backgroundItems.push_back({e, foundTex, false});
            }
        };
        for (const BootPrewarmEntry& e : mBootPrewarmSeeds) {
            if (e.UiTexture && e.Blocking) {
                addSeed(e, true);
            }
        }
        for (const BootPrewarmEntry& e : mBootPrewarmSeeds) {
            if (!e.UiTexture && e.Blocking) {
                addSeed(e, true);
            }
        }
        for (const BootPrewarmEntry& e : mBootPrewarmSeeds) {
            if (!e.Blocking) {
                addSeed(e, false);
            }
        }
        if (blockingItems.empty() && backgroundItems.empty()) {
            return;
        }
        auto makeJob = [&](const LatePrewarmItem& item) -> LoadJob {
            const BootPrewarmEntry& e = item.Entry;
            const IndexedTexture& tex = *item.FoundTex;
            const uint64_t srcId = ReplacementSourceId(
                tex.Path, tex.FlipPngFiles, e.UseNewHash, mConfiguration.GenerateMipmaps,
                mConfiguration.CompactFormats, mConfiguration.DownscaleShift, mScanEpoch,
                e.UiTexture, mConfiguration.MaxWorldDimension);
            mPendingLoadGenerations.emplace(e.Hash, PendingLoadInfo{mGeneration, e.UseNewHash});
            LoadJob job;
            job.Hash = e.Hash;
            job.Generation = mGeneration;
            job.GenerateMipmaps = mConfiguration.GenerateMipmaps;
            job.CompactFormats = mConfiguration.CompactFormats;
            job.UseNewHash = e.UseNewHash;
            job.DownscaleShift = mConfiguration.DownscaleShift;
            job.MaxWorldDimension = mConfiguration.MaxWorldDimension;
            job.NativeWidth = e.Width != 0U ? e.Width : tex.NativeWidth;
            job.NativeHeight = e.Height != 0U ? e.Height : tex.NativeHeight;
            job.NativeFormat = e.NativeFormat != 0xFFU ? e.NativeFormat : tex.NativeFormat;
            job.UiTexture = e.UiTexture;
            job.SourceId = srcId;
            job.Texture = tex;
            job.Texture.UseNewHash = e.UseNewHash;
            job.IsBootPrewarm = true;
            job.IsBootPrewarmBlocking = item.Blocking;
            return job;
        };
        uint32_t queuedPrewarm = 0U;
        uint32_t queuedBlocking = 0U;
        for (auto it = blockingItems.rbegin(); it != blockingItems.rend(); ++it) {
            mLoadJobs.push_front(makeJob(*it));
            ++mPendingLoads;
            ++queuedPrewarm;
            ++queuedBlocking;
        }
        for (const LatePrewarmItem& item : backgroundItems) {
            mLoadJobs.push_back(makeJob(item));
            ++mPendingLoads;
            ++queuedPrewarm;
        }
        mBootPrewarmTotal.fetch_add(queuedPrewarm, std::memory_order_acq_rel);
        if (queuedBlocking > 0U) {
            mBootPrewarmBlockingTotal.fetch_add(queuedBlocking, std::memory_order_acq_rel);
        }
        SyncPendingLoadsLocked();
        mWorkAvailable.notify_all();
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
        std::unordered_map<uint64_t, size_t> seenIndex;
        const auto mergeEntry = [&](const BootPrewarmEntry& e) {
            if (e.Hash == 0U) return;
            if (const auto it = seenIndex.find(e.Hash); it != seenIndex.end()) {
                BootPrewarmEntry& existing = combined[it->second];
                existing.UiTexture = existing.UiTexture || e.UiTexture;
                if (existing.Width == 0U) existing.Width = e.Width;
                if (existing.Height == 0U) existing.Height = e.Height;
                if (existing.NativeFormat == 0xFFU) existing.NativeFormat = e.NativeFormat;
                return;
            }
            if (combined.size() >= kMaxBootPrewarmEntries) return;
            seenIndex.emplace(e.Hash, combined.size());
            combined.push_back(e);
        };
        for (const BootPrewarmEntry& e : baseEntries) {
            mergeEntry(e);
        }
        for (const BootPrewarmEntry& e : mObservedBootPrewarm) {
            mergeEntry(e);
        }
        mObservedBootPrewarm = std::move(combined);
    }

    mutable std::mutex mMutex;
    mutable std::condition_variable mWorkAvailable, mIdle;
    std::thread mWorker;
    std::thread mDecodeWorker;
    std::thread mTransitionDecodeWorker;
    bool mStopping = false, mConfigured = false, mIndexReady = false;
    bool mRebuildRequested = false, mBuilding = false;
    std::atomic<bool> mConfiguredAtomic{false};
    std::atomic<bool> mLoadCustomAtomic{false};
    std::atomic<bool> mBootPrewarmPendingIndex{false};
    std::atomic<uint32_t> mBootPrewarmTotal{0U};
    std::atomic<uint32_t> mBootPrewarmDone{0U};
    std::atomic<uint32_t> mBootPrewarmBlockingTotal{0U};
    std::atomic<uint32_t> mBootPrewarmBlockingDone{0U};
    // The last successful walk of the load directory (null: walk it again),
    // which walk it was, and how many rebuilds merged it without walking.
    std::shared_ptr<const PackScan> mCachedScan;
    uint64_t mScanEpoch = 1U;
    uint64_t mScanReuses = 0U;
    uint64_t mDiskIndexCacheHits = 0U;
    bool mBypassDiskIndexCache = false;
    std::atomic<bool> mIndexReadyAtomic{false};
    std::atomic<bool> mUseNewHashAtomic{true};
    std::atomic<bool> mHasModernTexturesAtomic{false};
    std::atomic<bool> mHasLegacyTexturesAtomic{false};
    std::atomic<bool> mHasIndexedTexturesAtomic{false};
    std::atomic<uint64_t> mGenerationAtomic{1U};
    std::atomic<uint64_t> mLoadedTexturesAtomic{0U};
    std::atomic<bool> mHasPendingLoadsAtomic{false};
    std::atomic<uint32_t> mPendingLoadsCountAtomic{0U};
    std::atomic<bool> mPreferSyncUiDecodeAtomic{false};
    std::atomic<bool> mSceneTransitionSyncAtomic{false};
    std::atomic<bool> mSceneTransitionBlockingWaitAtomic{false};
    std::atomic<bool> mSceneTransitionUploadBoostAtomic{false};
    std::atomic<bool> mTransitionCurtainDrainAtomic{false};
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
    std::unordered_set<uint64_t> mModernTextureShapes;
    bool mModernHasUnclassifiedShape = false;
    std::unordered_set<uint64_t> mLegacyTextureShapes;
    bool mLegacyHasUnclassifiedShape = false;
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
    std::deque<LoadJob> mProactivePrewarmJobs;
    std::unordered_map<uint64_t, uint64_t> mProactiveResidentSizes;
    uint64_t mProactiveResidentBytes = 0U;
    uint64_t mProactiveBudgetBytes = kAzaharProactivePrewarmBudgetBytes;
    std::atomic<bool> mEnforceSwitchLimits{kDefaultEnforceSwitchTextureLimits};
    size_t mProactiveInFlight = 0U;
    std::atomic<size_t> mProactivePrewarmLoadedCount{0U};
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

void AzaharTexturePackRuntime::SetSceneTransitionSync(bool enabled, bool allowBlockingWait,
                                                      bool allowUploadBoost) noexcept {
    mImpl->SetSceneTransitionSync(enabled, allowBlockingWait, allowUploadBoost);
}

bool AzaharTexturePackRuntime::SceneTransitionSync() const noexcept {
    return mImpl->SceneTransitionSync();
}

bool AzaharTexturePackRuntime::SceneTransitionBlockingWait() const noexcept {
    return mImpl->SceneTransitionBlockingWait();
}

bool AzaharTexturePackRuntime::SceneTransitionUploadBoost() const noexcept {
    return mImpl->SceneTransitionUploadBoost();
}

void AzaharTexturePackRuntime::SetTransitionCurtainDrainActive(bool active) noexcept {
    mImpl->SetTransitionCurtainDrainActive(active);
}

bool AzaharTexturePackRuntime::TransitionCurtainDrainActive() const noexcept {
    return mImpl->TransitionCurtainDrainActive();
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
AzaharTexturePackRuntime::ResolveByHashOrQueue(
    uint64_t packHash, uint16_t nativeWidth, uint16_t nativeHeight,
    uint8_t nativeFormat, bool prioritizeFront) {
    return mImpl->ResolveByHashOrQueue(packHash, nativeWidth, nativeHeight, nativeFormat, prioritizeFront);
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

bool AzaharTexturePackRuntime::MayHaveModernTexture(uint16_t width, uint16_t height,
                                                    uint8_t nativeFormat) const noexcept {
    return mImpl->MayHaveModernTexture(width, height, nativeFormat);
}

bool AzaharTexturePackRuntime::MayHaveAnyTexture(uint16_t width, uint16_t height,
                                                 uint8_t nativeFormat) const noexcept {
    return mImpl->MayHaveAnyTexture(width, height, nativeFormat);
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

uint32_t AzaharTexturePackRuntime::PendingLoadsCount() const noexcept {
    return mImpl->PendingLoadsCount();
}

size_t AzaharTexturePackRuntime::ProactivePrewarmLoadedCount() const noexcept {
    return mImpl->ProactivePrewarmLoadedCount();
}

uint64_t AzaharTexturePackRuntime::ProactivePrewarmResidentBytes() const noexcept {
    return mImpl->ProactivePrewarmResidentBytes();
}

void AzaharTexturePackRuntime::SetProactivePrewarmBudgetBytesForTest(uint64_t budgetBytes) noexcept {
    mImpl->SetProactivePrewarmBudgetBytesForTest(budgetBytes);
}

void AzaharTexturePackRuntime::SetEnforceSwitchTextureLimitsForTest(bool enabled) noexcept {
    mImpl->SetEnforceSwitchTextureLimitsForTest(enabled);
}

void AzaharTexturePackRuntime::WaitForProactivePrewarm() {
    mImpl->WaitForProactivePrewarm();
}

bool IsProactiveUiTexturePath(std::string_view genericPath) noexcept {
    size_t i = 0U;
    const size_t n = genericPath.size();
    while (i < n) {
        while (i < n && !IsAsciiAlphaNum(genericPath[i])) {
            ++i;
        }
        const size_t start = i;
        while (i < n && IsAsciiAlphaNum(genericPath[i])) {
            ++i;
        }
        const size_t len = i - start;
        if (len >= 2U && len <= 16U) {
            char lower[16];
            for (size_t k = 0U; k < len; ++k) {
                lower[k] = ToLowerAscii(genericPath[start + k]);
            }
            if (MatchesUiToken(std::string_view(lower, len))) {
                return true;
            }
        }
    }
    return false;
}

void AzaharTexturePackRuntime::WaitForPendingDumps() {
    mImpl->WaitForPendingDumps();
}

void AzaharTexturePackRuntime::WaitForPendingLoads() {
    mImpl->WaitForPendingLoads();
}

void AzaharTexturePackRuntime::Shutdown() {
    mImpl->Shutdown();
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
