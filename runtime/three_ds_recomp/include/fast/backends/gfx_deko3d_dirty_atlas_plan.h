#pragma once

// Pure, host-testable dirty-tile incremental dynamic atlas planner and
// title-agnostic sub-tile HD texture-pack compositing rules for deko3d.
//
// Zero deko3d/Switch headers and zero title-specific identifiers: compiles on
// both host unit tests (sm3dl_deko3d_backend_tests) and Switch aarch64.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <vector>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace Fast::Deko3d {

inline constexpr uint32_t kDirtyAtlasTileSize = 8U;
inline constexpr uint32_t kDirtyAtlasHaloTexels = 2U; // xBRZ Freescale 5x5 diamond tap radius
inline constexpr size_t kDirtyAtlasMaxRects = 16U;
inline constexpr uint32_t kDirtyAtlasFullRefreshDivisor = 4U; // > totalTiles / 4 -> full refresh

struct DirtyAtlasRect {
    uint32_t X = 0U;
    uint32_t Y = 0U;
    uint32_t W = 0U;
    uint32_t H = 0U;

    constexpr bool operator==(const DirtyAtlasRect&) const noexcept = default;

    [[nodiscard]] constexpr bool Empty() const noexcept {
        return W == 0U || H == 0U;
    }

    [[nodiscard]] constexpr uint64_t Area() const noexcept {
        return static_cast<uint64_t>(W) * static_cast<uint64_t>(H);
    }

    [[nodiscard]] constexpr bool Intersects(const DirtyAtlasRect& other) const noexcept {
        return !Empty() && !other.Empty() &&
               X < other.X + other.W && other.X < X + W &&
               Y < other.Y + other.H && other.Y < Y + H;
    }
};

// Bytes occupied by one 8x8 PICA swizzled/compressed tile for formats
// supported by the incremental dirty-tile dynamic atlas path. Returns 0 for
// unsupported formats (falling back to the regular full-upload path).
[[nodiscard]] constexpr uint32_t DirtyTileBytesPer8x8Block(uint8_t nativeFormat) noexcept {
    switch (nativeFormat) {
        case 0U:  return 256U; // RGBA8  (64 * 4 B)
        case 2U:  return 128U; // RGB5A1 (64 * 2 B)
        case 3U:  return 128U; // RGB565 (64 * 2 B)
        case 4U:  return 128U; // RGBA4  (64 * 2 B)
        case 12U: return 32U;  // ETC1   (4 * 8 B)
        case 13U: return 64U;  // ETC1A4 (4 * 16 B)
        default:  return 0U;
    }
}

[[nodiscard]] constexpr bool IsDirtyTileAtlasFormatSupported(uint8_t nativeFormat) noexcept {
    return DirtyTileBytesPer8x8Block(nativeFormat) != 0U;
}

[[nodiscard]] constexpr size_t DirtyTileBaseLevelBytes(uint8_t nativeFormat, uint32_t width,
                                                       uint32_t height) noexcept {
    const uint32_t tileBytes = DirtyTileBytesPer8x8Block(nativeFormat);
    if (tileBytes == 0U || width < kDirtyAtlasTileSize || height < kDirtyAtlasTileSize ||
        (width % kDirtyAtlasTileSize) != 0U || (height % kDirtyAtlasTileSize) != 0U) {
        return 0U;
    }
    const uint64_t tilesX = width / kDirtyAtlasTileSize;
    const uint64_t tilesY = height / kDirtyAtlasTileSize;
    const uint64_t total = tilesX * tilesY * static_cast<uint64_t>(tileBytes);
    if (total > 0x7FFFFFFFULL) {
        return 0U;
    }
    return static_cast<size_t>(total);
}

// Fast 8x8 PICA tile equality check. tileBytes is always a multiple of 32
// (32 for ETC1, 64 for ETC1A4, 128 for 16bpp, 256 for RGBA8).
[[nodiscard]] inline bool IsDirtyAtlasTileEqual(const uint8_t* a, const uint8_t* b,
                                                size_t tileBytes) noexcept {
#if defined(__aarch64__) && defined(__ARM_NEON)
    uint8x16_t acc = vdupq_n_u8(0U);
    for (size_t offset = 0U; offset < tileBytes; offset += 16U) {
        const uint8x16_t va = vld1q_u8(a + offset);
        const uint8x16_t vb = vld1q_u8(b + offset);
        acc = vorrq_u8(acc, veorq_u8(va, vb));
    }
    return vmaxvq_u32(vreinterpretq_u32_u8(acc)) == 0U;
#else
    uint64_t diff = 0U;
    for (size_t offset = 0U; offset < tileBytes; offset += 8U) {
        uint64_t wa = 0U;
        uint64_t wb = 0U;
        std::memcpy(&wa, a + offset, sizeof(wa));
        std::memcpy(&wb, b + offset, sizeof(wb));
        diff |= (wa ^ wb);
    }
    return diff == 0U;
#endif
}

// Copies only the raw 8x8 tiles inside `rect` (source texels, multiple of 8)
// from `srcRaw` into `dstRaw` so incremental shadow updates touch only dirty
// tiles rather than copying the entire atlas.
inline bool CopyDirtyAtlasRectRawTiles(std::span<const uint8_t> srcRaw, std::span<uint8_t> dstRaw,
                                       uint32_t atlasWidth, uint32_t atlasHeight, uint8_t nativeFormat,
                                       const DirtyAtlasRect& rect) noexcept {
    const uint32_t tileBytes = DirtyTileBytesPer8x8Block(nativeFormat);
    const size_t expectedBytes = DirtyTileBaseLevelBytes(nativeFormat, atlasWidth, atlasHeight);
    if (tileBytes == 0U || expectedBytes == 0U || srcRaw.size() < expectedBytes || dstRaw.size() < expectedBytes ||
        rect.Empty() || (rect.X % kDirtyAtlasTileSize) != 0U || (rect.Y % kDirtyAtlasTileSize) != 0U ||
        (rect.W % kDirtyAtlasTileSize) != 0U || (rect.H % kDirtyAtlasTileSize) != 0U ||
        rect.X + rect.W > atlasWidth || rect.Y + rect.H > atlasHeight) {
        return false;
    }
    const uint32_t tilesX = atlasWidth / kDirtyAtlasTileSize;
    const uint32_t tx0 = rect.X / kDirtyAtlasTileSize;
    const uint32_t ty0 = rect.Y / kDirtyAtlasTileSize;
    const uint32_t tw = rect.W / kDirtyAtlasTileSize;
    const uint32_t th = rect.H / kDirtyAtlasTileSize;
    const size_t rowCopyBytes = static_cast<size_t>(tw) * tileBytes;
    for (uint32_t dy = 0U; dy < th; ++dy) {
        const size_t rowOffset = (static_cast<size_t>(ty0 + dy) * tilesX + tx0) * tileBytes;
        std::memcpy(dstRaw.data() + rowOffset, srcRaw.data() + rowOffset, rowCopyBytes);
    }
    return true;
}

enum class DirtyAtlasUpdateMode : uint8_t {
    NoOp = 0,        // Zero dirty tiles: reuse existing upscaled target with 0 CPU/GPU work.
    Incremental = 1, // 1..25% dirty tiles: partial CPU decode + sub-upload + scissored xBRZ.
    FullRefresh = 2, // >25% dirty tiles or initial/invalidated shadow: full decode + full xBRZ.
};

struct DirtyAtlasUpdatePlan {
    DirtyAtlasUpdateMode Mode = DirtyAtlasUpdateMode::FullRefresh;
    uint32_t TotalTiles = 0U;
    uint32_t DirtyTiles = 0U;
    std::vector<DirtyAtlasRect> DirtyRects;          // tile-aligned source rects (CPU decode + CopyBufferToImage)
    std::vector<DirtyAtlasRect> HaloSourceRects;     // 2-texel halo-expanded source rects (xBRZ tap footprint)
    std::vector<DirtyAtlasRect> UpscaleScissorRects; // HaloSourceRects scaled into output pixels

    void Clear() noexcept {
        Mode = DirtyAtlasUpdateMode::FullRefresh;
        TotalTiles = 0U;
        DirtyTiles = 0U;
        DirtyRects.clear();
        HaloSourceRects.clear();
        UpscaleScissorRects.clear();
    }
};

namespace detail {

[[nodiscard]] constexpr DirtyAtlasRect UnionRect(const DirtyAtlasRect& a, const DirtyAtlasRect& b) noexcept {
    const uint32_t x0 = std::min(a.X, b.X);
    const uint32_t y0 = std::min(a.Y, b.Y);
    const uint32_t x1 = std::max(a.X + a.W, b.X + b.W);
    const uint32_t y1 = std::max(a.Y + a.H, b.Y + b.H);
    return {x0, y0, x1 - x0, y1 - y0};
}

// Collapses overlapping rectangles and greedily merges minimum-waste pairs
// until `rects.size() <= maxRects`.
inline void CoalesceRectsToLimit(std::vector<DirtyAtlasRect>& rects, size_t maxRects) {
    bool mergedOverlap = true;
    while (mergedOverlap) {
        mergedOverlap = false;
        for (size_t i = 0U; i < rects.size() && !mergedOverlap; ++i) {
            for (size_t j = i + 1U; j < rects.size(); ++j) {
                if (rects[i].Intersects(rects[j])) {
                    rects[i] = UnionRect(rects[i], rects[j]);
                    rects.erase(rects.begin() + static_cast<std::ptrdiff_t>(j));
                    mergedOverlap = true;
                    break;
                }
            }
        }
    }
    while (rects.size() > maxRects) {
        size_t bestI = 0U;
        size_t bestJ = 1U;
        uint64_t bestWaste = ~0ULL;
        uint64_t bestUnionArea = ~0ULL;
        for (size_t i = 0U; i < rects.size(); ++i) {
            for (size_t j = i + 1U; j < rects.size(); ++j) {
                const DirtyAtlasRect u = UnionRect(rects[i], rects[j]);
                const uint64_t unionArea = u.Area();
                const uint64_t sumArea = rects[i].Area() + rects[j].Area();
                const uint64_t waste = unionArea > sumArea ? (unionArea - sumArea) : 0ULL;
                if (waste < bestWaste || (waste == bestWaste && unionArea < bestUnionArea)) {
                    bestWaste = waste;
                    bestUnionArea = unionArea;
                    bestI = i;
                    bestJ = j;
                }
            }
        }
        rects[bestI] = UnionRect(rects[bestI], rects[bestJ]);
        rects.erase(rects.begin() + static_cast<std::ptrdiff_t>(bestJ));
        // Absorb any third rect now overlapped by the merged bounding box.
        for (size_t k = 0U; k < rects.size();) {
            if (k != bestI && rects[bestI].Intersects(rects[k])) {
                rects[bestI] = UnionRect(rects[bestI], rects[k]);
                if (k < bestI) {
                    --bestI;
                }
                rects.erase(rects.begin() + static_cast<std::ptrdiff_t>(k));
            } else {
                ++k;
            }
        }
    }
}

inline void FillFullRefreshPlan(uint32_t srcW, uint32_t srcH, uint32_t scaleFactor, uint32_t totalTiles,
                                uint32_t dirtyTiles, DirtyAtlasUpdatePlan& outPlan) {
    outPlan.Mode = DirtyAtlasUpdateMode::FullRefresh;
    outPlan.TotalTiles = totalTiles;
    outPlan.DirtyTiles = dirtyTiles;
    outPlan.DirtyRects.clear();
    outPlan.HaloSourceRects.clear();
    outPlan.UpscaleScissorRects.clear();
    if (srcW > 0U && srcH > 0U && scaleFactor > 0U) {
        const DirtyAtlasRect fullSrc{0U, 0U, srcW, srcH};
        outPlan.DirtyRects.push_back(fullSrc);
        outPlan.HaloSourceRects.push_back(fullSrc);
        outPlan.UpscaleScissorRects.push_back({0U, 0U, srcW * scaleFactor, srcH * scaleFactor});
    }
}

} // namespace detail

// Computes an incremental dirty-tile update plan by diffing `curRaw` against
// `prevRaw` at 8x8 PICA tile granularity, coalescing dirty runs into compact
// bounding rectangles, expanding by the 2-texel xBRZ halo clamped to
// [0..srcW, 0..srcH], and scaling into output pixel scissor rects.
inline void PlanDirtyTileAtlasUpdate(uint8_t nativeFormat, uint32_t srcW, uint32_t srcH, uint32_t scaleFactor,
                                     std::span<const uint8_t> prevRaw, std::span<const uint8_t> curRaw,
                                     DirtyAtlasUpdatePlan& outPlan, bool wrapRepeatS = false,
                                     bool wrapRepeatT = false) {
    outPlan.Clear();
    const uint32_t tileBytes = DirtyTileBytesPer8x8Block(nativeFormat);
    const size_t expectedBytes = DirtyTileBaseLevelBytes(nativeFormat, srcW, srcH);
    if (tileBytes == 0U || expectedBytes == 0U || scaleFactor == 0U) {
        detail::FillFullRefreshPlan(srcW, srcH, scaleFactor, 0U, 0U, outPlan);
        return;
    }
    const uint32_t tilesX = srcW / kDirtyAtlasTileSize;
    const uint32_t tilesY = srcH / kDirtyAtlasTileSize;
    const uint32_t totalTiles = tilesX * tilesY;
    if (prevRaw.size() < expectedBytes || curRaw.size() < expectedBytes) {
        detail::FillFullRefreshPlan(srcW, srcH, scaleFactor, totalTiles, totalTiles, outPlan);
        return;
    }

    const uint32_t maxIncrementalTiles = std::max<uint32_t>(1U, totalTiles / kDirtyAtlasFullRefreshDivisor);
    const uint8_t* const prevBase = prevRaw.data();
    const uint8_t* const curBase = curRaw.data();
    const size_t rowTileBytes = static_cast<size_t>(tilesX) * tileBytes;

    std::vector<DirtyAtlasRect> tileRects;
    tileRects.reserve(kDirtyAtlasMaxRects * 2U);
    uint32_t dirtyTiles = 0U;

    for (uint32_t ty = 0U; ty < tilesY; ++ty) {
        const uint8_t* const prevRow = prevBase + static_cast<size_t>(ty) * rowTileBytes;
        const uint8_t* const curRow = curBase + static_cast<size_t>(ty) * rowTileBytes;
        uint32_t tx = 0U;
        while (tx < tilesX) {
            if (IsDirtyAtlasTileEqual(prevRow + static_cast<size_t>(tx) * tileBytes,
                                      curRow + static_cast<size_t>(tx) * tileBytes, tileBytes)) {
                ++tx;
                continue;
            }
            const uint32_t runStart = tx;
            ++tx;
            while (tx < tilesX && !IsDirtyAtlasTileEqual(prevRow + static_cast<size_t>(tx) * tileBytes,
                                                         curRow + static_cast<size_t>(tx) * tileBytes, tileBytes)) {
                ++tx;
            }
            const uint32_t runWidth = tx - runStart;
            dirtyTiles += runWidth;
            if (dirtyTiles > maxIncrementalTiles) {
                detail::FillFullRefreshPlan(srcW, srcH, scaleFactor, totalTiles, dirtyTiles, outPlan);
                return;
            }
            bool mergedUp = false;
            for (size_t idx = tileRects.size(); idx > 0U; --idx) {
                DirtyAtlasRect& prev = tileRects[idx - 1U];
                if (prev.Y + prev.H < ty) {
                    break;
                }
                if (prev.Y + prev.H == ty && prev.X == runStart && prev.W == runWidth) {
                    ++prev.H;
                    mergedUp = true;
                    break;
                }
            }
            if (!mergedUp) {
                tileRects.push_back({runStart, ty, runWidth, 1U});
            }
        }
    }

    outPlan.TotalTiles = totalTiles;
    outPlan.DirtyTiles = dirtyTiles;
    if (dirtyTiles == 0U) {
        outPlan.Mode = DirtyAtlasUpdateMode::NoOp;
        return;
    }

    detail::CoalesceRectsToLimit(tileRects, kDirtyAtlasMaxRects);

    uint64_t coveredTiles = 0U;
    for (const DirtyAtlasRect& tr : tileRects) {
        coveredTiles += tr.Area();
    }
    if (coveredTiles > static_cast<uint64_t>(totalTiles) / 2ULL) {
        detail::FillFullRefreshPlan(srcW, srcH, scaleFactor, totalTiles, dirtyTiles, outPlan);
        return;
    }

    outPlan.Mode = DirtyAtlasUpdateMode::Incremental;
    outPlan.DirtyRects.reserve(tileRects.size());
    outPlan.HaloSourceRects.reserve(tileRects.size());
    for (const DirtyAtlasRect& tr : tileRects) {
        const DirtyAtlasRect srcRect{
            tr.X * kDirtyAtlasTileSize,
            tr.Y * kDirtyAtlasTileSize,
            tr.W * kDirtyAtlasTileSize,
            tr.H * kDirtyAtlasTileSize,
        };
        outPlan.DirtyRects.push_back(srcRect);

        const uint32_t hx0 = srcRect.X > kDirtyAtlasHaloTexels ? (srcRect.X - kDirtyAtlasHaloTexels) : 0U;
        const uint32_t hy0 = srcRect.Y > kDirtyAtlasHaloTexels ? (srcRect.Y - kDirtyAtlasHaloTexels) : 0U;
        const uint32_t hx1 = std::min<uint32_t>(srcW, srcRect.X + srcRect.W + kDirtyAtlasHaloTexels);
        const uint32_t hy1 = std::min<uint32_t>(srcH, srcRect.Y + srcRect.H + kDirtyAtlasHaloTexels);
        const DirtyAtlasRect haloRect{hx0, hy0, hx1 - hx0, hy1 - hy0};
        outPlan.HaloSourceRects.push_back(haloRect);

        // Preserve seamless edges when a repeating/mirrored dynamic texture
        // mutates tiles within the 2-texel xBRZ tap halo of a wrap boundary.
        if (wrapRepeatS) {
            if (srcRect.X < kDirtyAtlasHaloTexels && srcW > kDirtyAtlasHaloTexels) {
                outPlan.HaloSourceRects.push_back(
                    {srcW - kDirtyAtlasHaloTexels, hy0, kDirtyAtlasHaloTexels, hy1 - hy0});
            }
            if (srcRect.X + srcRect.W + kDirtyAtlasHaloTexels > srcW && srcW > kDirtyAtlasHaloTexels) {
                outPlan.HaloSourceRects.push_back({0U, hy0, kDirtyAtlasHaloTexels, hy1 - hy0});
            }
        }
        if (wrapRepeatT) {
            if (srcRect.Y < kDirtyAtlasHaloTexels && srcH > kDirtyAtlasHaloTexels) {
                outPlan.HaloSourceRects.push_back(
                    {hx0, srcH - kDirtyAtlasHaloTexels, hx1 - hx0, kDirtyAtlasHaloTexels});
            }
            if (srcRect.Y + srcRect.H + kDirtyAtlasHaloTexels > srcH && srcH > kDirtyAtlasHaloTexels) {
                outPlan.HaloSourceRects.push_back({hx0, 0U, hx1 - hx0, kDirtyAtlasHaloTexels});
            }
        }
    }

    detail::CoalesceRectsToLimit(outPlan.HaloSourceRects, kDirtyAtlasMaxRects);
    outPlan.UpscaleScissorRects.reserve(outPlan.HaloSourceRects.size());
    for (const DirtyAtlasRect& hr : outPlan.HaloSourceRects) {
        outPlan.UpscaleScissorRects.push_back({
            hr.X * scaleFactor,
            hr.Y * scaleFactor,
            hr.W * scaleFactor,
            hr.H * scaleFactor,
        });
    }
}

// ---- Progressive band-sliced full-atlas refresh planner --------------------
//
// Full-atlas 4x xBRZ shading on a 1024x1024 -> 4096x4096 dynamic atlas shades
// 16.78M pixels, which would exceed a 16.67 ms frame on 307 MHz handheld if run
// in one shot on area/stage entry. Instead, Frame 0 seeds the full target via a
// ~0.2 ms 2D linear blit (zero garbage/stale pixels anywhere) and shades Band 0
// (~2.1M px handheld / ~4.2M px docked); Frames 1..N-1 advance one horizontal
// strip per frame until all N bands complete cleanly in 4..8 frames (66..133 ms).

inline constexpr uint64_t kProgressiveAtlasBandThresholdPixels = 2048ULL * 2048ULL;
inline constexpr uint64_t kProgressiveAtlasBandTargetPixelsDocked = 4ULL * 1024ULL * 1024ULL;
inline constexpr uint64_t kProgressiveAtlasBandTargetPixelsHandheld = 2ULL * 1024ULL * 1024ULL;
inline constexpr uint32_t kProgressiveAtlasMinBands = 2U;
inline constexpr uint32_t kProgressiveAtlasMaxBands = 16U;

[[nodiscard]] constexpr uint32_t ComputeProgressiveAtlasBandCount(uint32_t srcW, uint32_t srcH,
                                                                  uint32_t scaleFactor,
                                                                  bool docked) noexcept {
    if (srcW == 0U || srcH < kDirtyAtlasTileSize * 2U || scaleFactor == 0U) {
        return 1U;
    }
    const uint64_t dstPixels =
        static_cast<uint64_t>(srcW) * scaleFactor * static_cast<uint64_t>(srcH) * scaleFactor;
    if (dstPixels < kProgressiveAtlasBandThresholdPixels) {
        return 1U;
    }
    const uint64_t targetBandPixels =
        docked ? kProgressiveAtlasBandTargetPixelsDocked : kProgressiveAtlasBandTargetPixelsHandheld;
    const uint64_t rawBands = (dstPixels + targetBandPixels - 1ULL) / targetBandPixels;
    const uint32_t clamped = static_cast<uint32_t>(
        std::clamp<uint64_t>(rawBands, kProgressiveAtlasMinBands, kProgressiveAtlasMaxBands));
    const uint32_t maxTileBands = srcH / kDirtyAtlasTileSize;
    return std::max<uint32_t>(1U, std::min<uint32_t>(clamped, maxTileBands));
}

struct ProgressiveAtlasBand {
    uint32_t BandIndex = 0U;
    uint32_t BandCount = 1U;
    DirtyAtlasRect SrcRect{};
    DirtyAtlasRect DstRect{};
    bool NeedsSeedBlit = false; // true only on Band 0 of a multi-band progressive refresh

    constexpr bool operator==(const ProgressiveAtlasBand&) const noexcept = default;
};

struct ProgressiveAtlasRefreshState {
    uint32_t SrcWidth = 0U;
    uint32_t SrcHeight = 0U;
    uint32_t ScaleFactor = 0U;
    uint32_t BandCount = 0U;
    uint32_t NextBand = 0U;
    uint64_t LastBandFrame = ~0ULL;

    constexpr void Reset() noexcept {
        SrcWidth = 0U;
        SrcHeight = 0U;
        ScaleFactor = 0U;
        BandCount = 0U;
        NextBand = 0U;
        LastBandFrame = ~0ULL;
    }

    [[nodiscard]] constexpr bool Active() const noexcept {
        return BandCount > 1U && NextBand < BandCount;
    }

    [[nodiscard]] constexpr bool CanAdvanceOnFrame(uint64_t frame) const noexcept {
        return Active() && LastBandFrame != frame;
    }

    // Starts a full refresh and returns Band 0 (or the full atlas as a single
    // 1-of-1 band with NeedsSeedBlit=false when below the threshold).
    [[nodiscard]] constexpr ProgressiveAtlasBand Begin(uint32_t srcW, uint32_t srcH, uint32_t scaleFactor,
                                                       bool docked, uint64_t frame) noexcept {
        Reset();
        const uint32_t bands = ComputeProgressiveAtlasBandCount(srcW, srcH, scaleFactor, docked);
        if (bands <= 1U) {
            return {0U, 1U, {0U, 0U, srcW, srcH}, {0U, 0U, srcW * scaleFactor, srcH * scaleFactor}, false};
        }
        SrcWidth = srcW;
        SrcHeight = srcH;
        ScaleFactor = scaleFactor;
        BandCount = bands;
        NextBand = 0U;
        LastBandFrame = ~0ULL;
        ProgressiveAtlasBand out{};
        (void)AdvanceBand(frame, out);
        return out;
    }

    // Advances to the next horizontal strip (at most once per host frame).
    // Returns false when inactive or already advanced on `frame`.
    [[nodiscard]] constexpr bool AdvanceBand(uint64_t frame, ProgressiveAtlasBand& outBand) noexcept {
        outBand = {};
        if (!CanAdvanceOnFrame(frame)) {
            return false;
        }
        const uint32_t k = NextBand;
        const uint32_t srcY0 = (SrcHeight * k) / BandCount;
        const uint32_t srcY1 = (SrcHeight * (k + 1U)) / BandCount;
        outBand.BandIndex = k;
        outBand.BandCount = BandCount;
        outBand.SrcRect = {0U, srcY0, SrcWidth, srcY1 - srcY0};
        outBand.DstRect = {0U, srcY0 * ScaleFactor, SrcWidth * ScaleFactor, (srcY1 - srcY0) * ScaleFactor};
        outBand.NeedsSeedBlit = (k == 0U);
        ++NextBand;
        LastBandFrame = frame;
        if (NextBand >= BandCount) {
            BandCount = 0U;
            NextBand = 0U;
        }
        return true;
    }
};

// ---- Title-agnostic sub-tile HD texture-pack compositing API --------------

struct DynamicAtlasSubTileReplacement {
    uint32_t AtlasWidth = 0U;        // e.g. 1024
    uint32_t AtlasHeight = 0U;       // e.g. 1024
    uint8_t AtlasFormat = 0U;        // e.g. 13 (ETC1A4)
    uint16_t CellX = 0U;             // destination cell top-left in source texels (multiple of 8)
    uint16_t CellY = 0U;
    uint16_t CellW = 0U;             // destination cell size in source texels (multiple of 8)
    uint16_t CellH = 0U;
    uint64_t RawTileHash = 0U;       // 64-bit FNV-1a of the cell's raw 8x8 PICA blocks in row-major tile order
    uint32_t PackSourceWidth = 0U;   // native texture key width in AzaharTexturePackRuntime
    uint32_t PackSourceHeight = 0U;  // native texture key height in AzaharTexturePackRuntime
    uint8_t PackSourceFormat = 0U;   // native texture key format
    uint64_t PackSourceHash = 0U;    // Azahar texture pack hash of the source sprite/tile sheet
    uint16_t PackSrcX = 0U;          // crop top-left in native (PackSourceWidth x PackSourceHeight) coordinates
    uint16_t PackSrcY = 0U;
    uint16_t PackSrcW = 0U;          // crop size in native coordinates (scaled automatically to decoded PNG size)
    uint16_t PackSrcH = 0U;

    constexpr bool operator==(const DynamicAtlasSubTileReplacement&) const noexcept = default;
};

inline constexpr uint64_t kSubTileFnv1aOffset = 14695981039346656037ULL;
inline constexpr uint64_t kSubTileFnv1aPrime = 1099511628211ULL;

// Deterministic 64-bit FNV-1a over a contiguous sequence of raw 8x8 PICA tile
// blocks in row-major tile order. Title hooks extracting a sub-tile directly
// from a RomFS sheet hash the exact same byte sequence as HashSubTileRawBlocks.
// Never returns 0 for non-empty input (0 is reserved for invalid/unset).
[[nodiscard]] inline uint64_t HashRawTileBlockBytes(std::span<const uint8_t> contiguousTileBlocks) noexcept {
    if (contiguousTileBlocks.empty()) {
        return 0U;
    }
    uint64_t hash = kSubTileFnv1aOffset;
    for (const uint8_t b : contiguousTileBlocks) {
        hash ^= static_cast<uint64_t>(b);
        hash *= kSubTileFnv1aPrime;
    }
    return hash == 0U ? 1ULL : hash;
}

// Deterministic 64-bit FNV-1a of the raw 8x8 PICA blocks inside
// [cellX..cellX+cellW, cellY..cellY+cellH) of a native atlas buffer, visited
// in row-major 8x8 tile order (ty ascending, tx ascending).
[[nodiscard]] inline uint64_t HashSubTileRawBlocks(std::span<const uint8_t> atlasRawBytes, uint32_t atlasWidth,
                                                   uint32_t atlasHeight, uint8_t atlasFormat, uint16_t cellX,
                                                   uint16_t cellY, uint16_t cellW, uint16_t cellH) noexcept {
    const uint32_t tileBytes = DirtyTileBytesPer8x8Block(atlasFormat);
    const size_t expectedBytes = DirtyTileBaseLevelBytes(atlasFormat, atlasWidth, atlasHeight);
    if (tileBytes == 0U || expectedBytes == 0U || atlasRawBytes.size() < expectedBytes || cellW == 0U || cellH == 0U ||
        (cellX % kDirtyAtlasTileSize) != 0U || (cellY % kDirtyAtlasTileSize) != 0U ||
        (cellW % kDirtyAtlasTileSize) != 0U || (cellH % kDirtyAtlasTileSize) != 0U ||
        static_cast<uint32_t>(cellX) + cellW > atlasWidth || static_cast<uint32_t>(cellY) + cellH > atlasHeight) {
        return 0U;
    }
    const uint32_t tilesX = atlasWidth / kDirtyAtlasTileSize;
    const uint32_t tx0 = cellX / kDirtyAtlasTileSize;
    const uint32_t ty0 = cellY / kDirtyAtlasTileSize;
    const uint32_t tw = cellW / kDirtyAtlasTileSize;
    const uint32_t th = cellH / kDirtyAtlasTileSize;
    const size_t rowSpanBytes = static_cast<size_t>(tw) * tileBytes;
    const uint8_t* const base = atlasRawBytes.data();
    uint64_t hash = kSubTileFnv1aOffset;
    for (uint32_t dy = 0U; dy < th; ++dy) {
        const uint8_t* const rowPtr = base + (static_cast<size_t>(ty0 + dy) * tilesX + tx0) * tileBytes;
        for (size_t i = 0U; i < rowSpanBytes; ++i) {
            hash ^= static_cast<uint64_t>(rowPtr[i]);
            hash *= kSubTileFnv1aPrime;
        }
    }
    return hash == 0U ? 1ULL : hash;
}

struct SubTileBlitPlan {
    DirtyAtlasRect SrcRect{};
    DirtyAtlasRect DstRect{};
    bool UseLinearFilter = false;

    constexpr bool operator==(const SubTileBlitPlan&) const noexcept = default;
};

// Maps a matched DynamicAtlasSubTileReplacement rule from native pack coords
// into actual decoded HD pack PNG pixels and upscaled target atlas pixels.
[[nodiscard]] constexpr bool ComputeSubTileBlitPlan(const DynamicAtlasSubTileReplacement& rule, uint32_t packActualW,
                                                    uint32_t packActualH, uint32_t targetScale, uint32_t targetDstW,
                                                    uint32_t targetDstH, SubTileBlitPlan& out) noexcept {
    out = {};
    if (rule.AtlasWidth == 0U || rule.AtlasHeight == 0U || rule.CellW == 0U || rule.CellH == 0U ||
        rule.PackSourceWidth == 0U || rule.PackSourceHeight == 0U || rule.PackSrcW == 0U || rule.PackSrcH == 0U ||
        packActualW == 0U || packActualH == 0U || targetScale == 0U) {
        return false;
    }
    if (static_cast<uint32_t>(rule.CellX) + rule.CellW > rule.AtlasWidth ||
        static_cast<uint32_t>(rule.CellY) + rule.CellH > rule.AtlasHeight ||
        static_cast<uint32_t>(rule.PackSrcX) + rule.PackSrcW > rule.PackSourceWidth ||
        static_cast<uint32_t>(rule.PackSrcY) + rule.PackSrcH > rule.PackSourceHeight) {
        return false;
    }
    const uint64_t sx0 = (static_cast<uint64_t>(rule.PackSrcX) * packActualW) / rule.PackSourceWidth;
    const uint64_t sy0 = (static_cast<uint64_t>(rule.PackSrcY) * packActualH) / rule.PackSourceHeight;
    const uint64_t sx1 =
        (static_cast<uint64_t>(rule.PackSrcX + rule.PackSrcW) * packActualW) / rule.PackSourceWidth;
    const uint64_t sy1 =
        (static_cast<uint64_t>(rule.PackSrcY + rule.PackSrcH) * packActualH) / rule.PackSourceHeight;
    const uint64_t dx = static_cast<uint64_t>(rule.CellX) * targetScale;
    const uint64_t dy = static_cast<uint64_t>(rule.CellY) * targetScale;
    const uint64_t dw = static_cast<uint64_t>(rule.CellW) * targetScale;
    const uint64_t dh = static_cast<uint64_t>(rule.CellH) * targetScale;
    if (sx1 <= sx0 || sy1 <= sy0 || sx1 > packActualW || sy1 > packActualH ||
        dx + dw > targetDstW || dy + dh > targetDstH) {
        return false;
    }
    const uint32_t sw = static_cast<uint32_t>(sx1 - sx0);
    const uint32_t sh = static_cast<uint32_t>(sy1 - sy0);
    out.SrcRect = {static_cast<uint32_t>(sx0), static_cast<uint32_t>(sy0), sw, sh};
    out.DstRect = {static_cast<uint32_t>(dx), static_cast<uint32_t>(dy), static_cast<uint32_t>(dw),
                   static_cast<uint32_t>(dh)};
    out.UseLinearFilter = (sw != out.DstRect.W || sh != out.DstRect.H);
    return true;
}

// Fast grouped cell index over DynamicAtlasSubTileReplacement rules.
// Computes HashSubTileRawBlocks at most ONCE per unique touched cell rect even
// when dozens of animation frames share the same (CellX, CellY, CellW, CellH).
class DynamicAtlasSubTileIndex {
  public:
    void Build(std::span<const DynamicAtlasSubTileReplacement> rules) {
        mRules.clear();
        mAtlases.clear();
        if (rules.empty()) {
            return;
        }
        mRules.reserve(rules.size());
        for (const DynamicAtlasSubTileReplacement& r : rules) {
            if (r.AtlasWidth == 0U || r.AtlasHeight == 0U || !IsDirtyTileAtlasFormatSupported(r.AtlasFormat) ||
                r.CellW == 0U || r.CellH == 0U || (r.CellX % kDirtyAtlasTileSize) != 0U ||
                (r.CellY % kDirtyAtlasTileSize) != 0U || (r.CellW % kDirtyAtlasTileSize) != 0U ||
                (r.CellH % kDirtyAtlasTileSize) != 0U ||
                static_cast<uint32_t>(r.CellX) + r.CellW > r.AtlasWidth ||
                static_cast<uint32_t>(r.CellY) + r.CellH > r.AtlasHeight ||
                r.RawTileHash == 0U || r.PackSourceWidth == 0U || r.PackSourceHeight == 0U ||
                r.PackSourceHash == 0U || r.PackSrcW == 0U || r.PackSrcH == 0U) {
                continue;
            }
            const uint32_t ruleIdx = static_cast<uint32_t>(mRules.size());
            mRules.push_back(r);

            AtlasGroup* group = nullptr;
            for (AtlasGroup& existing : mAtlases) {
                if (existing.Width == r.AtlasWidth && existing.Height == r.AtlasHeight &&
                    existing.Format == r.AtlasFormat) {
                    group = &existing;
                    break;
                }
            }
            if (group == nullptr) {
                mAtlases.push_back({r.AtlasWidth, r.AtlasHeight, r.AtlasFormat, {}});
                group = &mAtlases.back();
            }

            const DirtyAtlasRect cellRect{r.CellX, r.CellY, r.CellW, r.CellH};
            CellGroup* cell = nullptr;
            for (CellGroup& existingCell : group->Cells) {
                if (existingCell.Rect == cellRect) {
                    cell = &existingCell;
                    break;
                }
            }
            if (cell == nullptr) {
                group->Cells.push_back({cellRect, {}});
                cell = &group->Cells.back();
            }
            cell->Entries.push_back({r.RawTileHash, ruleIdx});
        }
        for (AtlasGroup& group : mAtlases) {
            for (CellGroup& cell : group.Cells) {
                std::sort(cell.Entries.begin(), cell.Entries.end(),
                          [](const HashEntry& a, const HashEntry& b) noexcept {
                              return a.Hash < b.Hash;
                          });
            }
        }
    }

    [[nodiscard]] bool Empty() const noexcept { return mRules.empty(); }
    [[nodiscard]] size_t RuleCount() const noexcept { return mRules.size(); }

    [[nodiscard]] bool HasRulesForAtlas(uint32_t atlasWidth, uint32_t atlasHeight,
                                        uint8_t atlasFormat) const noexcept {
        for (const AtlasGroup& group : mAtlases) {
            if (group.Width == atlasWidth && group.Height == atlasHeight && group.Format == atlasFormat) {
                return !group.Cells.empty();
            }
        }
        return false;
    }

    // Evaluates all unique cells belonging to (atlasWidth, atlasHeight,
    // atlasFormat) that intersect any rectangle in `touchedSourceRects`.
    // Pass `HaloSourceRects` (not just `DirtyRects`) so any HD-composited cell
    // whose border was overlapped by an adjacent dirty tile's 2-texel xBRZ
    // halo is cleanly re-composited.
    void MatchTouchedCells(uint32_t atlasWidth, uint32_t atlasHeight, uint8_t atlasFormat,
                           std::span<const uint8_t> atlasRawBytes,
                           std::span<const DirtyAtlasRect> touchedSourceRects,
                           std::vector<const DynamicAtlasSubTileReplacement*>& outMatches) const {
        outMatches.clear();
        if (mAtlases.empty() || touchedSourceRects.empty()) {
            return;
        }
        const AtlasGroup* group = nullptr;
        for (const AtlasGroup& candidate : mAtlases) {
            if (candidate.Width == atlasWidth && candidate.Height == atlasHeight &&
                candidate.Format == atlasFormat) {
                group = &candidate;
                break;
            }
        }
        if (group == nullptr) {
            return;
        }
        for (const CellGroup& cell : group->Cells) {
            bool touched = false;
            for (const DirtyAtlasRect& r : touchedSourceRects) {
                if (cell.Rect.Intersects(r)) {
                    touched = true;
                    break;
                }
            }
            if (!touched) {
                continue;
            }
            const uint64_t h = HashSubTileRawBlocks(
                atlasRawBytes, atlasWidth, atlasHeight, atlasFormat, static_cast<uint16_t>(cell.Rect.X),
                static_cast<uint16_t>(cell.Rect.Y), static_cast<uint16_t>(cell.Rect.W),
                static_cast<uint16_t>(cell.Rect.H));
            if (h == 0U) {
                continue;
            }
            const auto it = std::lower_bound(cell.Entries.begin(), cell.Entries.end(), h,
                                             [](const HashEntry& entry, uint64_t key) noexcept {
                                                 return entry.Hash < key;
                                             });
            if (it != cell.Entries.end() && it->Hash == h) {
                outMatches.push_back(&mRules[it->RuleIndex]);
            }
        }
    }

  private:
    struct HashEntry {
        uint64_t Hash = 0U;
        uint32_t RuleIndex = 0U;
    };
    struct CellGroup {
        DirtyAtlasRect Rect{};
        std::vector<HashEntry> Entries;
    };
    struct AtlasGroup {
        uint32_t Width = 0U;
        uint32_t Height = 0U;
        uint8_t Format = 0U;
        std::vector<CellGroup> Cells;
    };

    std::vector<DynamicAtlasSubTileReplacement> mRules;
    std::vector<AtlasGroup> mAtlases;
};

} // namespace Fast::Deko3d
