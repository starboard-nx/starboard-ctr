// deko3d PICA resources (Switch). See gfx_deko3d_pica_resources.h.
#if defined(__SWITCH__)
#include "gfx_deko3d_pica_resources.h"
#include "fast/backends/gfx_deko3d_memory_policy.h"
#include "fast/backends/gfx_deko3d_pica_pipeline.h"
#include "fast/backends/gfx_deko3d.h"
#include "fast/backends/pica_ab_cycle.h"

#include "fast/sm3dl/gl_widescreen_menu_policy.h"
#include "fast/sm3dl/pica_etc1_transcode.h"
#include "fast/sm3dl/pica_texture_predecode.h"
#include "fast/sm3dl/pica_ui_upscale.h"
#include "fast/sm3dl/pica_uniform_layout.h"
#include "sm3dl/renderer/sbt_texture_cache.h"
#include "gfx_opengl_pica_residency.h"
#include "gfx_opengl_pica_uniform_trim.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <string>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace Fast::Deko3d {
namespace {
constexpr uint32_t kDescriptorBytes = 32U;
constexpr uint32_t kStagingAlignment = 256U;
// Pooled CPU-cached staging threshold: uploads larger than 256 KiB (every
// medium/large HD replacement and 4x UI font sheet) use AcquireLargeStaging's
// warm CpuCached pool for full Cortex-A57 memcpy/expand bandwidth instead of
// slow CpuUncached Stream writes or growing per-slot Stream blocks.
constexpr uint32_t kTempStagingThresholdBytes = 256U << 10;
// Pack images are big (4x a native one); upload budgets are paced by
// EffectiveReplacementBytesPerFrame() (4 MiB/frame during gameplay, expanded
// to 32 MiB/frame while Settings live preview boost is active; at least one
// texture still uploads when mReplacementBytesThisFrame == 0).
constexpr uint64_t kUpscaleBytesPerFrame = 4ULL << 20;

void AccountTextureRetirement(PicaResourceStats& stats, PicaTextureRetirementReason reason) noexcept {
    if (CountsAsVramTextureEviction(reason)) {
        ++stats.TexturesEvicted;
    }
}

template <typename DrawView>
[[nodiscard]] constexpr bool DrawFragmentUniformBytesFrameStable(const DrawView& draw) noexcept {
    if constexpr (requires(const DrawView& d) { d.FragmentUniformBytesFrameStable; }) {
        return static_cast<bool>(draw.FragmentUniformBytesFrameStable);
    } else {
        (void)draw;
        return false;
    }
}

[[nodiscard]] bool UiUpscaleActive() {
    return Sm3dl::PicaUiUpscaleConfigured() != Fast::PicaAbCycle::Toggled(Fast::PicaAbCycle::kUiUpscale);
}

bool DecodeBaseLevelForUpscale(uint8_t nativeFormat, uint32_t width, uint32_t height,
                               std::span<const uint8_t> nativeBytes, std::vector<uint8_t>& outRgba8) {
    auto decoded = Sm3dl::DecodePicaTextureMips(nativeFormat, width, height, 0U, nativeBytes);
    if (decoded == nullptr || decoded->Mips.empty()) {
        return false;
    }
    outRgba8 = std::move(decoded->Mips[0]);
    return true;
}

[[nodiscard]] bool Is2dUiOrArtworkDraw(const GfxNativePicaDrawView& draw) noexcept {
    return IsPica2dUiOrArtworkDrawPlan(draw);
}

// Bytes of the base level in the native PICA encoding (the pack hashes only these).
size_t PicaBaseLevelBytes(uint8_t format, uint32_t width, uint32_t height) {
    return Sm3dl::PicaTextureEncodedMipSize(format, width, height).value_or(0U);
}

// Largest non-UI texture (texels) whose base level is decoded on the CPU just
// to compute its legacy pack hash after a modern miss (64x64: a few tens of
// microseconds, once per texture).
constexpr uint32_t kPackLegacyFallbackMaxTexels = 64U * 64U;

// Collects 8x8-aligned source-texel rectangles covered by ready HD sub-tile
// blits so dirty-tile passes can subtract 100%-covered cells BEFORE CPU decode,
// staging copy, and GPU xBRZ/EASU upscaling.
void CollectCoveredSubTileSourceRects(std::span<const PicaResources::PendingSubTileBlit> blits,
                                      uint32_t scale,
                                      std::vector<DirtyAtlasRect>& outCovered) {
    outCovered.clear();
    if (blits.empty() || scale == 0U) {
        return;
    }
    outCovered.reserve(blits.size());
    for (const auto& b : blits) {
        if ((b.DstRect.X % scale) != 0U || (b.DstRect.Y % scale) != 0U ||
            (b.DstRect.W % scale) != 0U || (b.DstRect.H % scale) != 0U) {
            continue;
        }
        const DirtyAtlasRect sr{
            b.DstRect.X / scale,
            b.DstRect.Y / scale,
            b.DstRect.W / scale,
            b.DstRect.H / scale,
        };
        if (!sr.Empty() && (sr.X % kDirtyAtlasTileSize) == 0U && (sr.Y % kDirtyAtlasTileSize) == 0U &&
            (sr.W % kDirtyAtlasTileSize) == 0U && (sr.H % kDirtyAtlasTileSize) == 0U) {
            outCovered.push_back(sr);
        }
    }
}

// Exact 2D rectangle subtraction: removes every rectangle in `covered` from
// `inputRects`, leaving only the residual uncovered rectangles in `outUncovered`.
void SubtractCoveredSourceRects(std::span<const DirtyAtlasRect> inputRects,
                                std::span<const DirtyAtlasRect> covered,
                                std::vector<DirtyAtlasRect>& outUncovered) {
    outUncovered.assign(inputRects.begin(), inputRects.end());
    if (covered.empty() || outUncovered.empty()) {
        return;
    }
    std::vector<DirtyAtlasRect> next;
    next.reserve(outUncovered.size() * 2U);
    for (const DirtyAtlasRect& cut : covered) {
        if (cut.Empty() || outUncovered.empty()) {
            continue;
        }
        next.clear();
        const uint32_t cx0 = cut.X;
        const uint32_t cy0 = cut.Y;
        const uint32_t cx1 = cut.X + cut.W;
        const uint32_t cy1 = cut.Y + cut.H;
        for (const DirtyAtlasRect& r : outUncovered) {
            if (!r.Intersects(cut)) {
                next.push_back(r);
                continue;
            }
            const uint32_t rx0 = r.X;
            const uint32_t ry0 = r.Y;
            const uint32_t rx1 = r.X + r.W;
            const uint32_t ry1 = r.Y + r.H;
            const uint32_t ix0 = std::max(rx0, cx0);
            const uint32_t iy0 = std::max(ry0, cy0);
            const uint32_t ix1 = std::min(rx1, cx1);
            const uint32_t iy1 = std::min(ry1, cy1);
            if (iy0 > ry0) {
                next.push_back({rx0, ry0, rx1 - rx0, iy0 - ry0});
            }
            if (ry1 > iy1) {
                next.push_back({rx0, iy1, rx1 - rx0, ry1 - iy1});
            }
            if (ix0 > rx0) {
                next.push_back({rx0, iy0, ix0 - rx0, iy1 - iy0});
            }
            if (rx1 > ix1) {
                next.push_back({ix1, iy0, rx1 - ix1, iy1 - iy0});
            }
        }
        outUncovered.swap(next);
        if (outUncovered.size() > 64U) {
            detail::CoalesceRectsToLimit(outUncovered, kDirtyAtlasMaxRects);
        }
    }
    if (outUncovered.size() > kDirtyAtlasMaxRects) {
        detail::CoalesceRectsToLimit(outUncovered, kDirtyAtlasMaxRects);
    }
}

void BuildHaloAndScissorRects(std::span<const DirtyAtlasRect> srcRects, uint32_t srcW, uint32_t srcH,
                              uint32_t scale, bool wrapRepeatS, bool wrapRepeatT,
                              std::vector<DirtyAtlasRect>& outHaloSrc,
                              std::vector<DirtyAtlasRect>& outScissorDst) {
    outHaloSrc.clear();
    outScissorDst.clear();
    if (srcRects.empty() || srcW == 0U || srcH == 0U || scale == 0U) {
        return;
    }
    outHaloSrc.reserve(srcRects.size() * 2U);
    for (const DirtyAtlasRect& srcRect : srcRects) {
        if (srcRect.Empty()) {
            continue;
        }
        const uint32_t hx0 = srcRect.X > kDirtyAtlasHaloTexels ? (srcRect.X - kDirtyAtlasHaloTexels) : 0U;
        const uint32_t hy0 = srcRect.Y > kDirtyAtlasHaloTexels ? (srcRect.Y - kDirtyAtlasHaloTexels) : 0U;
        const uint32_t hx1 = std::min<uint32_t>(srcW, srcRect.X + srcRect.W + kDirtyAtlasHaloTexels);
        const uint32_t hy1 = std::min<uint32_t>(srcH, srcRect.Y + srcRect.H + kDirtyAtlasHaloTexels);
        outHaloSrc.push_back({hx0, hy0, hx1 - hx0, hy1 - hy0});
        if (wrapRepeatS) {
            if (srcRect.X < kDirtyAtlasHaloTexels && srcW > kDirtyAtlasHaloTexels) {
                outHaloSrc.push_back({srcW - kDirtyAtlasHaloTexels, hy0, kDirtyAtlasHaloTexels, hy1 - hy0});
            }
            if (srcRect.X + srcRect.W + kDirtyAtlasHaloTexels > srcW && srcW > kDirtyAtlasHaloTexels) {
                outHaloSrc.push_back({0U, hy0, kDirtyAtlasHaloTexels, hy1 - hy0});
            }
        }
        if (wrapRepeatT) {
            if (srcRect.Y < kDirtyAtlasHaloTexels && srcH > kDirtyAtlasHaloTexels) {
                outHaloSrc.push_back({hx0, srcH - kDirtyAtlasHaloTexels, hx1 - hx0, kDirtyAtlasHaloTexels});
            }
            if (srcRect.Y + srcRect.H + kDirtyAtlasHaloTexels > srcH && srcH > kDirtyAtlasHaloTexels) {
                outHaloSrc.push_back({hx0, 0U, hx1 - hx0, kDirtyAtlasHaloTexels});
            }
        }
    }
    detail::CoalesceRectsToLimit(outHaloSrc, kDirtyAtlasMaxRects);
    outScissorDst.reserve(outHaloSrc.size());
    for (const DirtyAtlasRect& hr : outHaloSrc) {
        outScissorDst.push_back({hr.X * scale, hr.Y * scale, hr.W * scale, hr.H * scale});
    }
}

[[nodiscard]] constexpr PicaSamplerKey MakeScaleForceSourceSamplerKeyFromWrapFlags(uint8_t wrapFlags) noexcept {
    const auto wrapFromCode = [](uint8_t code) constexpr noexcept -> PicaWrap {
        if (code == 1U) {
            return PicaWrap::Repeat;
        }
        if (code == 2U) {
            return PicaWrap::MirroredRepeat;
        }
        return PicaWrap::ClampToEdge;
    };
    PicaSamplerKey key{};
    key.MinLinear = false;
    key.MagLinear = false;
    key.Mip = PicaMipFilter::None;
    key.WrapS = wrapFromCode(wrapFlags & 3U);
    key.WrapT = wrapFromCode((wrapFlags >> 2U) & 3U);
    key.MinLevel = 0U;
    key.MaxLevel = 0U;
    return key;
}

// Re-entrant render-thread texture creation/resolve timer feeding
// mStats.TextureCreateNanoseconds (the hitch log's tex_ms) without double-counting
// nested calls such as AcquireSubTilePackImage inside TryResolveDirtyTileDynamicAtlas
// or UploadReplacement inside tryResolvePendingPack / native creation.
struct ScopedTextureCreateTimer {
    bool& Active;
    uint64_t& Total;
    uint64_t* FrameNativeNs = nullptr;
    bool CountAsNative = false;
    bool Owns = false;
    std::chrono::steady_clock::time_point Start{};

    ScopedTextureCreateTimer(bool& active, uint64_t& total, uint64_t* frameNativeNs = nullptr) noexcept
        : Active(active), Total(total), FrameNativeNs(frameNativeNs), CountAsNative(frameNativeNs != nullptr) {
        if (!Active) {
            Active = true;
            Owns = true;
            Start = std::chrono::steady_clock::now();
        }
    }
    ~ScopedTextureCreateTimer() {
        if (!Owns) {
            return;
        }
        const uint64_t elapsed = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - Start).count());
        Total += elapsed;
        if (CountAsNative && FrameNativeNs != nullptr) {
            *FrameNativeNs += elapsed;
        }
        Active = false;
    }
};

struct ColorTransformMatch {
    uint64_t NativeHash = 0U;
    uint64_t LegacyHash = 0U;
    bool Matched = false;
};

ColorTransformMatch MatchColorTransform(const Renderer3ds::PicaTextureView& view,
                                        std::span<const uint8_t> decodedBaseRgba8,
                                        uint64_t knownModernHash = 0U,
                                        uint64_t knownLegacyHash = 0U,
                                        uint64_t extraCandidateHash = 0U) {
    const auto& ct = ::Sm3dl::Renderer::GetTextureColorTransformHooks();
    if (!ct.Active()) {
        return {};
    }
    const size_t baseBytes = PicaBaseLevelBytes(view.NativeFormat, view.Width, view.Height);
    uint64_t nativeHash = knownModernHash;
    if (nativeHash == 0U && baseBytes != 0U && baseBytes <= view.NativeBytes.size()) {
        nativeHash = ::Sm3dl::Renderer::AzaharCityHash64(view.NativeBytes.first(baseBytes));
    }
    uint64_t legacyHash = knownLegacyHash;
    if (legacyHash == 0U && ct.NeedsLegacyHash && baseBytes != 0U && baseBytes <= view.NativeBytes.size()) {
        if (view.NativeFormat < 5U ||
            decodedBaseRgba8.size() == static_cast<size_t>(view.Width) * view.Height * 4U) {
            legacyHash = ::Sm3dl::Renderer::ComputeAzaharTextureHash(
                {
                    .Width = static_cast<uint16_t>(view.Width),
                    .Height = static_cast<uint16_t>(view.Height),
                    .NativeFormat = view.NativeFormat,
                    .MipLevel = 0U,
                    .NativeBytes = view.NativeBytes.first(baseBytes),
                    .NativeRgba8 = decodedBaseRgba8,
                },
                false);
        }
    }
    if ((nativeHash != 0U || legacyHash != 0U) && ct.MatchesTexture(nativeHash, legacyHash)) {
        return {nativeHash, legacyHash, true};
    }
    if (extraCandidateHash != 0U && extraCandidateHash != nativeHash && extraCandidateHash != legacyHash) {
        if (ct.MatchesTexture(extraCandidateHash, legacyHash)) {
            return {extraCandidateHash, legacyHash, true};
        }
        if (ct.MatchesTexture(nativeHash, extraCandidateHash)) {
            return {nativeHash, extraCandidateHash, true};
        }
    }
    if (nativeHash != 0U) {
        const uint64_t canonical =
            ::Sm3dl::Renderer::AzaharTexturePackRuntime::Instance().ResolveHashAlias(nativeHash);
        if (canonical != nativeHash && canonical != extraCandidateHash &&
            ct.MatchesTexture(canonical, legacyHash)) {
            return {canonical, legacyHash, true};
        }
    }
    return {nativeHash, legacyHash, false};
}

uint64_t HashBytes(std::span<const uint8_t> bytes) {
    uint64_t hash = 1469598103934665603ULL;
    for (const uint8_t byte : bytes) {
        hash ^= byte;
        hash *= 1099511628211ULL;
    }
    return hash;
}

DkWrapMode ToDkWrap(PicaWrap wrap) {
    switch (wrap) {
        case PicaWrap::ClampToBorder: return DkWrapMode_ClampToBorder;
        case PicaWrap::Repeat: return DkWrapMode_Repeat;
        case PicaWrap::MirroredRepeat: return DkWrapMode_MirroredRepeat;
        case PicaWrap::ClampToEdge:
        case PicaWrap::Unsupported: break;
    }
    return DkWrapMode_ClampToEdge;
}

DkMipFilter ToDkMipFilter(PicaMipFilter filter) {
    switch (filter) {
        case PicaMipFilter::Nearest: return DkMipFilter_Nearest;
        case PicaMipFilter::Linear: return DkMipFilter_Linear;
        case PicaMipFilter::None: break;
    }
    return DkMipFilter_None;
}

void ExpandCompactR8Rg8ToRgba8(::Sm3dl::Renderer::AzaharTexturePixelFormat fmt, const uint8_t* src,
                               uint64_t count, uint8_t* dst) noexcept {
    // Write packed 32-bit RGBA8 pixels so streaming into CpuUncached staging
    // issues 1 store per pixel instead of 4 byte writes.
    auto* dst32 = reinterpret_cast<uint32_t*>(dst);
    switch (fmt) {
        case ::Sm3dl::Renderer::AzaharTexturePixelFormat::R8Alpha:
            for (uint64_t i = 0U; i < count; ++i) {
                dst32[i] = static_cast<uint32_t>(src[i]) << 24U;
            }
            break;
        case ::Sm3dl::Renderer::AzaharTexturePixelFormat::R8WhiteAlpha:
            for (uint64_t i = 0U; i < count; ++i) {
                dst32[i] = 0x00FFFFFFU | (static_cast<uint32_t>(src[i]) << 24U);
            }
            break;
        case ::Sm3dl::Renderer::AzaharTexturePixelFormat::R8Luminance:
            for (uint64_t i = 0U; i < count; ++i) {
                dst32[i] = 0xFF000000U | (static_cast<uint32_t>(src[i]) * 0x00010101U);
            }
            break;
        case ::Sm3dl::Renderer::AzaharTexturePixelFormat::Rg8LuminanceAlpha:
            for (uint64_t i = 0U; i < count; ++i) {
                const uint32_t l = static_cast<uint32_t>(src[i * 2U + 0U]);
                const uint32_t a = static_cast<uint32_t>(src[i * 2U + 1U]);
                dst32[i] = (a << 24U) | (l * 0x00010101U);
            }
            break;
        case ::Sm3dl::Renderer::AzaharTexturePixelFormat::Bc1Rgb:
        case ::Sm3dl::Renderer::AzaharTexturePixelFormat::Bc3Rgba:
        case ::Sm3dl::Renderer::AzaharTexturePixelFormat::Bc7Rgba:
        case ::Sm3dl::Renderer::AzaharTexturePixelFormat::Rgba8: break;
    }
}

static_assert(static_cast<uint32_t>(DkImageFormat_RGB_BC1) == kDkImageFormatRgbBc1);
static_assert(static_cast<uint32_t>(DkImageFormat_RGBA_BC1) == kDkImageFormatRgbaBc1);
static_assert(static_cast<uint32_t>(DkImageFormat_RGBA_BC3) == kDkImageFormatRgbaBc3);
static_assert(static_cast<uint32_t>(DkImageFormat_RGBA_BC7_Unorm) == kDkImageFormatRgbaBc7Unorm);
static_assert(static_cast<uint32_t>(DkImageFormat_RGB_ETC2) == kDkImageFormatRgbEtc2);

PicaSamplerKey NearestClampKey() {
    return {};
}
// config/texture_pack first line -> pack load directory (see
// ResolveTexturePackDirSetting): bare pack folder names resolve under
// <root>/textures instead of the process working directory.
::Sm3dl::Renderer::TexturePackDirSetting ResolveTexturePackSettingLine(std::string_view line) {
    return ::Sm3dl::Renderer::ResolveTexturePackDirSetting(
        line, SwitchRootDir(), [](const std::filesystem::path& dir) {
            std::error_code ec;
            return std::filesystem::is_directory(dir, ec) && !ec;
        });
}
} // namespace

bool PicaResources::Init(Device& device) {
    mShuttingDown = false;
    mDevice = &device;
    const uint32_t descriptorBytes = (kMaxImages + kMaxSamplers) * kDescriptorBytes;
    mDescriptors = device.MakeBlock(descriptorBytes, DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached,
                                    "descriptors");
    if (mDescriptors == nullptr) {
        return false;
    }
    auto* cpu = static_cast<uint8_t*>(dkMemBlockGetCpuAddr(mDescriptors));
    std::memset(cpu, 0, descriptorBytes);
    mImageDescriptors = reinterpret_cast<DkImageDescriptor*>(cpu);
    mSamplerDescriptors = reinterpret_cast<DkSamplerDescriptor*>(cpu + kMaxImages * kDescriptorBytes);
    mImageDescriptorsGpu = dkMemBlockGetGpuAddr(mDescriptors);
    mSamplerDescriptorsGpu = mImageDescriptorsGpu + kMaxImages * kDescriptorBytes;

    // Fallback images (filled by the first frame) and the constant vertex
    // attribute (0, 0, 0, 1).
    mFixed = device.MakeBlock(64U << 10, DkMemBlockFlags_GpuCached | DkMemBlockFlags_Image, "fallback images");
    if (mFixed == nullptr) {
        return false;
    }
    uint32_t offset = 0U;
    const auto place = [&](DkImage& image, DkImageFormat format) {
        DkImageLayoutMaker maker;
        dkImageLayoutMakerDefaults(&maker, device.Handle());
        maker.format = format;
        maker.dimensions[0] = 1U;
        maker.dimensions[1] = 1U;
        DkImageLayout layout;
        dkImageLayoutInitialize(&layout, &maker);
        offset = AlignUp(offset, dkImageLayoutGetAlignment(&layout));
        dkImageInitialize(&image, &layout, mFixed, offset);
        offset += static_cast<uint32_t>(dkImageLayoutGetSize(&layout));
    };
    place(mFallbackColor, DkImageFormat_RGBA8_Unorm);
    place(mFallbackInteger, DkImageFormat_R32_Uint);
    place(mFallbackFloatLut, DkImageFormat_RG16_Float);
    // The constant attribute every absent vertex attribute reads (GL: a
    // disabled array reads (0, 0, 0, 1)). CPU-visible: the image block above
    // has no CPU address.
    mConstant = device.MakeBlock(DK_MEMBLOCK_ALIGNMENT, DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached,
                                 "constant attribute");
    if (mConstant == nullptr) {
        return false;
    }
    const float constant[4] = {0.0F, 0.0F, 0.0F, 1.0F};
    std::memcpy(dkMemBlockGetCpuAddr(mConstant), constant, sizeof(constant));
    mConstantGpu = dkMemBlockGetGpuAddr(mConstant);
    WriteImageDescriptor(kFallbackColorImage, mFallbackColor);
    WriteImageDescriptor(kFallbackIntegerImage, mFallbackInteger);
    WriteImageDescriptor(kFallbackFloatLutImage, mFallbackFloatLut);
    if (SamplerSlot(NearestClampKey()) != kNearestSampler) {
        return false;
    }
    // Query total process RAM once so full title-override sessions (~3.2 GiB)
    // pre-warm and retain the full steady-state working reserve (4 image slabs
    // = 64 MiB, 9 CpuCached geometry slabs = 144 MiB, covering the 128 MiB live
    // budget with headroom so overworld transitions never trigger mid-frame
    // 16 MiB dkMemBlockCreate kernel stalls) while applet mode stays lean.
    // The reserve is memalign()ed from the newlib heap, so the tier follows
    // the heap capacity, not the process total (gfx_deko3d_memory_policy.h:
    // a 1536 MiB heap in a 3285 MiB process ran docked 1080p out of memory).
    const uint64_t heapCapacity = MemoryPolicy::QueryHeapCapacityBytes();
    const uint64_t totalProcessMemory = MemoryPolicy::QueryProcessTotalBytes();
    const bool fullTitleOverrideRam = MemoryPolicy::IsFullRam(totalProcessMemory, heapCapacity);
    const MemoryPolicy::WarmReserve warmReserve = MemoryPolicy::ComputeWarmReserve(fullTitleOverrideRam);
    mWarmImageSlabs = warmReserve.ImageSlabs;
    mWarmLargeImageSlabs = warmReserve.LargeImageSlabs;
    mWarmHugeImageSlabs = fullTitleOverrideRam ? 1U : 0U;
    mWarmGeometrySlabs = warmReserve.GeometrySlabs;
    Log("resources: warm reserve %s (heap %llu MiB, process %llu MiB)", fullTitleOverrideRam ? "full" : "lean",
        static_cast<unsigned long long>(heapCapacity >> 20),
        static_cast<unsigned long long>(totalProcessMemory >> 20));

    mPendingWarmStagingBytes.clear();
    mWarmTopUpExhausted = false;
    // Allocate immediate boot slabs synchronously (1x 8 MiB large staging, up
    // to 2 image slabs, up to 2 geometry slabs = 5 dkMemBlockCreate ioctls)
    // and top up the remaining steady-state warm reserve incrementally (1 slab
    // per frame in BeginFrame() during loading/logo frames). Cuts ~150-200 ms
    // off host_window while reaching the full warm reserve before gameplay.
    {
        DkMemBlock block = device.MakeBlock(
            8U << 20, DkMemBlockFlags_CpuCached | DkMemBlockFlags_GpuUncached,
            "prewarm large staging");
        if (block != nullptr) {
            mLargeStagingPool.push_back({block, 8U << 20, kLargeStagingNeverUsedFrame, 0U});
        }
        mPendingWarmStagingBytes.push_back(warmReserve.HdPackExtraStaging ? (8U << 20) : (4U << 20));
    }
    const size_t initialImageSlabs = std::min<size_t>(mWarmImageSlabs, 2U);
    for (size_t i = 0U; i < initialImageSlabs; ++i) {
        DkMemBlock slab = device.MakeBlock(kImageSlabBytes, DkMemBlockFlags_GpuCached | DkMemBlockFlags_Image,
                                           "prewarm image slab");
        if (slab == nullptr) {
            break;
        }
        const uint32_t slabIdx = mImageSlabPool.AddSlab(kImageSlabBytes);
        if (slabIdx < mImageSlabs.size()) {
            mImageSlabs[slabIdx] = slab;
            mImageSlabEmptySince[slabIdx] = ~0ULL;
        } else {
            mImageSlabs.push_back(slab);
            mImageSlabEmptySince.push_back(~0ULL);
        }
    }
    const size_t initialGeometrySlabs = std::min<size_t>(mWarmGeometrySlabs, 2U);
    for (size_t i = 0U; i < initialGeometrySlabs; ++i) {
        DkMemBlock geomSlab =
            device.MakeBlock(kGeometrySlabBytes, DkMemBlockFlags_CpuCached | DkMemBlockFlags_GpuCached,
                             "prewarm geometry slab");
        if (geomSlab == nullptr) {
            break;
        }
        const uint32_t slabIdx = mGeometrySlabPool.AddSlab(kGeometrySlabBytes);
        const GeometrySlabInfo info{geomSlab, static_cast<uint8_t*>(dkMemBlockGetCpuAddr(geomSlab)),
                                    dkMemBlockGetGpuAddr(geomSlab), ~0ULL, {}};
        if (slabIdx < mGeometrySlabs.size()) {
            mGeometrySlabs[slabIdx] = info;
        } else {
            mGeometrySlabs.push_back(info);
        }
    }

    {
        bool enablePack = false;
        std::filesystem::path packDir;
        bool autoDetected = false;
        if (ConfigFilePresent("texture_pack")) {
            if (std::ifstream pack(SwitchPath("config/texture_pack")); pack) {
                std::string folder;
                std::getline(pack, folder);
                const auto setting = ResolveTexturePackSettingLine(folder);
                enablePack = setting.Enabled;
                packDir = setting.Directory;
            }
        } else {
            const std::filesystem::path defaultDir(SwitchPath("textures"));
            std::error_code ec;
            if (std::filesystem::is_directory(defaultDir, ec) && !ec) {
                for (std::filesystem::directory_iterator it(defaultDir, ec), end; !ec && it != end; it.increment(ec)) {
                    const std::string name = it->path().filename().string();
                    if (!name.empty() && name[0] != '.' && name != "__MACOSX") {
                        enablePack = true;
                        packDir = defaultDir;
                        autoDetected = true;
                        break;
                    }
                }
            }
            if (!enablePack) {
                for (const auto& extraDir :
                     ::Sm3dl::Renderer::AzaharTexturePackRuntime::Instance().AdditionalLoadDirectories()) {
                    std::error_code extraEc;
                    if (!std::filesystem::is_directory(extraDir, extraEc) || extraEc) {
                        continue;
                    }
                    for (std::filesystem::directory_iterator it(extraDir, extraEc), end; !extraEc && it != end;
                         it.increment(extraEc)) {
                        const std::string name = it->path().filename().string();
                        if (!name.empty() && name[0] != '.' && name != "__MACOSX") {
                            enablePack = true;
                            packDir = defaultDir;
                            autoDetected = true;
                            break;
                        }
                    }
                    if (enablePack) {
                        break;
                    }
                }
            }
        }
        if (enablePack) {
            mTexturePack = true;
            mTexturePackDir = std::move(packDir);
        }
        if (ConfigFilePresent("hd_textures")) {
            if (std::ifstream hdCfg(SwitchPath("config/hd_textures")); hdCfg) {
                std::string line;
                if (std::getline(hdCfg, line) && !line.empty() && line[0] == '0') {
                    mTexturePackConfigured = false;
                }
            }
        }
        uint8_t downscaleShift = 0U;
        if (ConfigFilePresent("hd_texture_scale")) {
            if (std::ifstream scaleCfg(SwitchPath("config/hd_texture_scale")); scaleCfg) {
                std::string line;
                if (std::getline(scaleCfg, line)) {
                    downscaleShift = ParseTexturePackDownscaleShift(line);
                }
            }
        } else if (const char* scaleEnv = std::getenv("SM3DL_HD_TEXTURE_SCALE");
                   scaleEnv != nullptr && *scaleEnv != '\0') {
            downscaleShift = ParseTexturePackDownscaleShift(scaleEnv);
        }
        SetTexturePackDownscaleShift(downscaleShift);
        mLastTexturePackDownscaleShift = TexturePackDownscaleShift();
        SetTexturePackDetected(mTexturePack);
        mLastTexturePackActive = TexturePackActive();
        // HD texture packs commonly hold 80-140 MiB of live GPU textures across
        // 6-10 image slabs. Record the full warm target now and let BeginFrame()
        // top up the extra slabs incrementally during boot/intro frames.
        if (warmReserve.HdPackImageSlabs != 0U && mTexturePack && mTexturePackConfigured) {
            const size_t kHdPackWarmImageSlabs = warmReserve.HdPackImageSlabs;
            if (mWarmImageSlabs < kHdPackWarmImageSlabs) {
                mWarmImageSlabs = kHdPackWarmImageSlabs;
            }
            if (warmReserve.HdPackExtraStaging) {
                mPendingWarmStagingBytes.push_back(8U << 20);
            }
        }
        mStripStagingBlock = nullptr;
        mStripStagingCpu = nullptr;
        mStripStagingGpu = DK_GPU_ADDR_INVALID;
        mStripStagingTotalBytes = kPicaStripStagingRingSlots * kPicaStripStagingSlotBytes;
        mStripStagingFailed = false;
        mStripStagingTracker.Reset();
        mStripStagingToken = mDevice->RequestBlockAsync(
            mStripStagingTotalBytes, DkMemBlockFlags_CpuCached | DkMemBlockFlags_GpuUncached,
            "strip staging ring");
        StartSlabPrewarmer(fullTitleOverrideRam);
        if (mTexturePack) {
            // Always index discovered packs asynchronously on the pack worker
            // even when hd_textures starts Off so Settings > HD texture packs
            // can list, toggle, and reorder installed packs immediately. No
            // PNGs are decoded or uploaded until packActive is true.
            EnsureTexturePackConfigured();
            Log("resources: texture pack %sfrom %s (%s, scale shift %u)", autoDetected ? "(auto) " : "",
                mTexturePackDir.string().c_str(), mLastTexturePackActive ? "on" : "off",
                static_cast<unsigned>(mLastTexturePackDownscaleShift));
        }
        const auto& ct = ::Sm3dl::Renderer::GetTextureColorTransformHooks();
        mLastColorTransformRevision = ct.Active() ? ct.Revision() : 0U;
    }
    std::string deko3dBudgetText;
    if (ConfigFilePresent("deko3d_tex_budget_mb")) {
        if (std::ifstream budget(SwitchPath("config/deko3d_tex_budget_mb")); budget) {
            deko3dBudgetText.assign((std::istreambuf_iterator<char>(budget)), std::istreambuf_iterator<char>());
        }
    }
    std::string glBudgetText;
    if (ConfigFilePresent("gl_texture_budget_mb")) {
        if (std::ifstream budget(SwitchPath("config/gl_texture_budget_mb")); budget) {
            glBudgetText.assign((std::istreambuf_iterator<char>(budget)), std::istreambuf_iterator<char>());
        }
    }
    const bool gpuScaleForceDefault = GpuScaleForceWorldTextures();
    if (ConfigFilePresent("gpu_scaleforce")) {
        if (std::ifstream sfCfg(SwitchPath("config/gpu_scaleforce")); sfCfg) {
            std::string line;
            std::getline(sfCfg, line);
            mGpuScaleForceConfigPresent = true;
            mGpuScaleForceConfigValue = ResolveGpuScaleForceWorldTextures(gpuScaleForceDefault, true, line);
        }
    }
    const bool gpuScaleForceLarge2dDefault = GpuScaleForceLargeUnreplaced2d();
    if (ConfigFilePresent("gpu_scaleforce_2d")) {
        if (std::ifstream sf2dCfg(SwitchPath("config/gpu_scaleforce_2d")); sf2dCfg) {
            std::string line;
            std::getline(sf2dCfg, line);
            mGpuScaleForceLarge2dConfigPresent = true;
            mGpuScaleForceLarge2dConfigValue =
                ResolveGpuScaleForceLargeUnreplaced2d(gpuScaleForceLarge2dDefault, true, line);
        }
    }
    mGpuScaleForceScaleOverride = 0U;
    if (ConfigFilePresent("gpu_scaleforce_scale")) {
        if (std::ifstream sfScaleCfg(SwitchPath("config/gpu_scaleforce_scale")); sfScaleCfg) {
            std::string line;
            std::getline(sfScaleCfg, line);
            mGpuScaleForceScaleOverride = ParseGpuScaleForceScaleOverride(line);
        }
    }
    const bool gpuScaleForceEffective =
        (mGpuScaleForceConfigPresent ? mGpuScaleForceConfigValue : gpuScaleForceDefault) ||
        (mGpuScaleForceLarge2dConfigPresent ? mGpuScaleForceLarge2dConfigValue : gpuScaleForceLarge2dDefault);
    // Plan the Deko3D texture residency budget from effective Switch RAM
    // (min(process total, newlib heap cap)), active texture mode, and optional
    // config/deko3d_tex_budget_mb or config/gl_texture_budget_mb overrides.
    const MemoryPolicy::TextureBudgetPlan budgetPlan = MemoryPolicy::PlanTextureCacheBudget({
        .ProcessTotalBytes = totalProcessMemory,
        .HeapCapacityBytes = heapCapacity,
        .HasTexturePack = mTexturePack,
        .UpscaleOrScaleForce = UpscaleUnmipmappedWorldTextures() || gpuScaleForceEffective,
        .BaseDefaultBudgetBytes = PicaGlResidency::Policy{}.BudgetBytes,
        .Deko3dOverrideText = deko3dBudgetText,
        .GlOverrideText = glBudgetText,
    });
    mBudgetBytes = budgetPlan.BudgetBytes;
    if (ConfigFilePresent("gl_uniform_trim")) {
        if (std::ifstream trim(SwitchPath("config/gl_uniform_trim")); trim) {
            std::string line;
            if (std::getline(trim, line) && !line.empty() && line[0] == '0') {
                mUniformTrim = false;
            }
        }
    }
    if (ConfigFilePresent("deko3d_aniso")) {
        if (std::FILE* aniso = std::fopen(SwitchPath("config/deko3d_aniso").c_str(), "rb")) {
            char anisoText[16] = {};
            const size_t got = std::fread(anisoText, 1, sizeof(anisoText), aniso);
            std::fclose(aniso);
            mMaxAnisotropy = ParsePicaAnisotropyLevel(std::string_view(anisoText, got));
        }
    }
    if (ConfigFilePresent("deko3d_aniso_classes")) {
        if (std::FILE* f = std::fopen(SwitchPath("config/deko3d_aniso_classes").c_str(), "rb")) {
            char buf[64] = {};
            const size_t got = std::fread(buf, 1, sizeof(buf), f);
            std::fclose(f);
            mSamplerPolicy.Handheld =
                ParsePicaAnisoClassesConfig(std::string_view(buf, got), mSamplerPolicy.Handheld);
        }
    }
    if (ConfigFilePresent("deko3d_aniso_classes_docked")) {
        if (std::FILE* f = std::fopen(SwitchPath("config/deko3d_aniso_classes_docked").c_str(), "rb")) {
            char buf[64] = {};
            const size_t got = std::fread(buf, 1, sizeof(buf), f);
            std::fclose(f);
            mSamplerPolicy.Docked =
                ParsePicaAnisoClassesConfig(std::string_view(buf, got), mSamplerPolicy.Docked);
        }
    }
    if (ConfigFilePresent("deko3d_world_lod_bias_quarters")) {
        if (std::FILE* f = std::fopen(SwitchPath("config/deko3d_world_lod_bias_quarters").c_str(), "rb")) {
            char buf[64] = {};
            const size_t got = std::fread(buf, 1, sizeof(buf), f);
            std::fclose(f);
            const auto parsedBias = ParsePicaWorldLodBiasQuartersConfig(
                std::string_view(buf, got),
                {mSamplerPolicy.WorldLodBiasQuarters, mSamplerPolicy.MediumWorldLodBiasQuarters});
            mSamplerPolicy.WorldLodBiasQuarters = parsedBias.first;
            mSamplerPolicy.MediumWorldLodBiasQuarters = parsedBias.second;
        }
    }
    if (ConfigFilePresent("texture_pack_trace")) {
        if (std::FILE* trace = std::fopen(SwitchPath("config/texture_pack_trace").c_str(), "rb")) {
            const int first = std::fgetc(trace);
            std::fclose(trace);
            mTexturePackTrace = first != '0';
        }
    }
    if (mTexturePackTrace) {
        ::Sm3dl::Renderer::AzaharTexturePackRuntime::Instance().SetTraceCallback(
            [](const char* line) { Log("%s", line); });
    }
    if (ConfigFilePresent("dump_textures")) {
        if (std::FILE* dump = std::fopen(SwitchPath("config/dump_textures").c_str(), "rb")) {
            const int first = std::fgetc(dump);
            std::fclose(dump);
            mDumpTextures = first != '0';
        }
    }
    if (ConfigFilePresent("texture_pack_legacy_fallback")) {
        if (std::FILE* legacy = std::fopen(SwitchPath("config/texture_pack_legacy_fallback").c_str(), "rb")) {
            const int first = std::fgetc(legacy);
            std::fclose(legacy);
            mTexturePackLegacyFallback = first != '0';
        }
    }
    device.SetPreSubmitCallback(&PicaResources::PreSubmitFlushCallback, this);
    const uint8_t configuredAniso = static_cast<uint8_t>(std::clamp(mMaxAnisotropy, 0.0F, 16.0F));
    Log("resources: %u image / %u sampler descriptors, texture budget %llu MiB (%s), uniform trim %d, "
        "aniso ceil %ux hh[%u,%u,%u,%u] dk[%u,%u,%u,%u] world_lod_q[%d,%d], gpu_scaleforce %d%s",
        kMaxImages, kMaxSamplers, static_cast<unsigned long long>(mBudgetBytes >> 20),
        MemoryPolicy::TextureBudgetTierName(budgetPlan.Tier), mUniformTrim ? 1 : 0,
        static_cast<unsigned>(configuredAniso),
        static_cast<unsigned>(mSamplerPolicy.Handheld[0]),
        static_cast<unsigned>(mSamplerPolicy.Handheld[1]),
        static_cast<unsigned>(mSamplerPolicy.Handheld[2]),
        static_cast<unsigned>(mSamplerPolicy.Handheld[3]),
        static_cast<unsigned>(mSamplerPolicy.Docked[0]),
        static_cast<unsigned>(mSamplerPolicy.Docked[1]),
        static_cast<unsigned>(mSamplerPolicy.Docked[2]),
        static_cast<unsigned>(mSamplerPolicy.Docked[3]),
        static_cast<int>(mSamplerPolicy.WorldLodBiasQuarters),
        static_cast<int>(mSamplerPolicy.MediumWorldLodBiasQuarters),
        gpuScaleForceEffective ? 1 : 0,
        mGpuScaleForceConfigPresent ? " (config)" : "");
    return true;
}

void PicaResources::PreSubmitFlushCallback(void* user) noexcept {
    if (user != nullptr) {
        static_cast<PicaResources*>(user)->FlushDirtyGeometrySlabs();
    }
}

void PicaResources::FlushDirtyGeometrySlabs() noexcept {
    if (!mAnyGeometrySlabDirty) [[likely]] {
        return;
    }
    mAnyGeometrySlabDirty = false;
    for (GeometrySlabInfo& slab : mGeometrySlabs) {
        if (slab.Block == nullptr) {
            slab.Dirty.Reset();
            continue;
        }
        if (slab.Dirty.Dirty()) {
            slab.Dirty.FlushAndReset([&](uint32_t offset, uint32_t size) noexcept {
                dkMemBlockFlushCpuCache(slab.Block, offset, size);
            });
        }
    }
}

void PicaResources::ClearGeometryCache(bool keepWarmSlab) noexcept {
    for (auto& [id, entry] : mGeometryGpu) {
        if (entry.DedicatedMemory != nullptr) {
            Device::DestroyBlock(entry.DedicatedMemory);
        }
    }
    for (auto& [version, shared] : mSharedVertexGpu) {
        if (shared.DedicatedMemory != nullptr) {
            Device::DestroyBlock(shared.DedicatedMemory);
        }
    }
    for (const RetiredGeometry& retired : mRetiredGeometry) {
        if (retired.DedicatedMemory != nullptr) {
            Device::DestroyBlock(retired.DedicatedMemory);
        }
    }
    InvalidateGeometryL1();
    ++mDepthPrepassGeoEpoch;
    mDepthPrepassGeoReuse.Reset();
    mGeometryGpu.clear();
    mSharedVertexGpu.clear();
    mRetiredGeometry.clear();
    mGeometryRegistry.Clear();
    std::vector<GeometrySlabInfo> keptSlabs;
    if (keepWarmSlab) {
        keptSlabs.reserve(mWarmGeometrySlabs);
    }
    for (const GeometrySlabInfo& slab : mGeometrySlabs) {
        if (slab.Block == nullptr) {
            continue;
        }
        if (keepWarmSlab && keptSlabs.size() < mWarmGeometrySlabs) {
            GeometrySlabInfo kept = slab;
            kept.EmptySinceFrame = ~0ULL;
            kept.Dirty.Reset();
            keptSlabs.push_back(kept);
        } else {
            Device::DestroyBlock(slab.Block);
        }
    }
    mAnyGeometrySlabDirty = false;
    mGeometrySlabs.clear();
    mGeometrySlabPool.Clear();
    for (const GeometrySlabInfo& kept : keptSlabs) {
        const uint32_t slabIdx = mGeometrySlabPool.AddSlab(kGeometrySlabBytes);
        if (slabIdx < mGeometrySlabs.size()) {
            mGeometrySlabs[slabIdx] = kept;
        } else {
            mGeometrySlabs.push_back(kept);
        }
        mGeometryUploaded = true;
    }
    mDedicatedGeometryBytes = 0U;
}

uint32_t PicaResources::InternVertexLayoutId(
    uint64_t hash,
    const std::array<DkVtxAttribState, kPicaVertexAttributeCount>& attribs,
    const std::array<DkVtxBufferState, kPicaVertexAttributeCount>& buffers,
    uint32_t bufferCount) {
    for (size_t idx = 0U; idx < mVertexLayouts.size(); ++idx) {
        const VertexLayoutEntry& existing = mVertexLayouts[idx];
        if (existing.Hash == hash && existing.BufferCount == bufferCount &&
            std::memcmp(existing.Attribs.data(), attribs.data(), sizeof(attribs)) == 0 &&
            std::memcmp(existing.Buffers.data(), buffers.data(),
                        static_cast<size_t>(bufferCount) * sizeof(DkVtxBufferState)) == 0) {
            return static_cast<uint32_t>(idx + 1U);
        }
    }
    VertexLayoutEntry entry;
    entry.Hash = hash;
    entry.BufferCount = bufferCount;
    entry.Attribs = attribs;
    if (bufferCount != 0U) {
        std::memcpy(entry.Buffers.data(), buffers.data(),
                    static_cast<size_t>(bufferCount) * sizeof(DkVtxBufferState));
    }
    mVertexLayouts.push_back(entry);
    return static_cast<uint32_t>(mVertexLayouts.size());
}

void PicaResources::Shutdown() noexcept {
    mShuttingDown = true;
    if (mDevice != nullptr) {
        mDevice->SetPreSubmitCallback(nullptr, nullptr);
        if (mWarmTopUpToken != 0U) {
            mDevice->AbandonBlockAsync(mWarmTopUpToken);
            mWarmTopUpToken = 0U;
        }
        if (mStripStagingToken != 0U) {
            mDevice->AbandonBlockAsync(mStripStagingToken);
            mStripStagingToken = 0U;
        }
    }
    mWarmTopUpKind = 0U;
    mWarmTopUpBytes = 0U;
    ClearPendingStripUploads(/*retireForGpu=*/false);
    if (mStripStagingBlock != nullptr) {
        Device::DestroyBlock(mStripStagingBlock);
        mStripStagingBlock = nullptr;
        mStripStagingCpu = nullptr;
        mStripStagingGpu = DK_GPU_ADDR_INVALID;
    }
    mStripStagingTotalBytes = 0U;
    mStripStagingFailed = false;
    mStripStagingTracker.Reset();
    InvalidateL1Caches();
    mLastVertexUniforms.Reset();
    mLastStreamedVertexUniforms.Invalidate();
    mLastFragmentUniforms.Reset();
    mFragmentGenFast.fill({});
    for (auto& [key, texture] : mTextures) {
        Destroy(texture);
    }
    mTextures.clear();
    ClearPreUploadedReplacements(/*retireForGpu=*/false);
    ClearReplacementHashesGpuResident();
    mPreUploadedReplacementScratch.clear();
    mPendingScaleForceJobs.clear();
    for (ScaleForceTarget& slot : mScaleForceDynamicSlots) {
        DestroyScaleForceTarget(slot);
    }
    for (ScaleForceDynamicSource& src : mScaleForceDynamicSources) {
        DestroyDynamicSourceImage(src);
    }
    mScaleForceDynamicPool.Reset();
    mScaleForceDynamicBytes = 0U;
    mScaleForceDynamicSourceBytes = 0U;
    ClearSubTilePackImages(/*retireForGpu=*/false);
    mDirtyAtlasPlanScratch.Clear();
    mSubTileMatchScratch.clear();
    mSubTileIndex.Build({});
    mSubTileRuleRevision = 0U;
    for (auto& [key, sfTex] : mScaleForceStatic) {
        DestroyScaleForceTarget(sfTex);
    }
    mScaleForceStatic.clear();
    mScaleForceStaticEvictions.clear();
    mScaleForceStaticBytes = 0U;
    mStats.ScaleForceStaticEntries = 0U;
    mStats.ScaleForceBytes = 0U;
    mGpuScaleForceShadersReady = false;
    mGpuScaleForceConfigPresent = false;
    mGpuScaleForceConfigValue = false;
    mGpuScaleForceScaleOverride = 0U;
    mFrameGpuScaleForceActive = false;
    SetGpuScaleForceDynamicDirtyActive(false);
    SetHardwareEtc2PredecodeBypassActive(false);
    mAddressVersions.clear();
    mAddressStability.clear();
    mPackMissQuarantine.Reset();
    mLastSceneTransitionSync = false;
    for (auto& [key, lut] : mLuts) {
        Destroy(lut);
    }
    mLuts.clear();
    mLutBytes = 0U;
    for (auto& [key, lut] : mFloatLuts) {
        Destroy(lut);
    }
    mFloatLuts.clear();
    mFloatLutEvictions.clear();
    mFloatLutBytes = 0U;
    mLastFloatLutValid = false;
    mLastFloatLutEntry = nullptr;
    mLastFloatLutFogHashValid = false;
    mLastFloatLutFogPtr = nullptr;
    for (const RetiredImage& retired : mRetiredImages) {
        FreeImageBlock(retired.Allocation);
        FreeImageSlot(retired.ImageSlot);
    }
    mRetiredImages.clear();
    for (const LargeStagingEntry& entry : mLargeStagingPool) {
        if (entry.Block != nullptr) {
            Device::DestroyBlock(entry.Block);
        }
    }
    mLargeStagingPool.clear();
    mSamplers.clear();
    mLastSamplerValid = false;
    mLastSamplerKey = {};
    mLastSamplerSlot = kNearestSampler;
    ClearGeometryCache(/*keepWarmSlab=*/false);
    mVertexLayouts.clear();
    for (DkMemBlock slab : mImageSlabs) {
        if (slab != nullptr) {
            Device::DestroyBlock(slab);
        }
    }
    mImageSlabs.clear();
    mImageSlabEmptySince.clear();
    mImageSlabPool.Clear();
    for (DkMemBlock slab : mLargeImageSlabs) {
        if (slab != nullptr) {
            Device::DestroyBlock(slab);
        }
    }
    mLargeImageSlabs.clear();
    mLargeImageSlabEmptySince.clear();
    mLargeImageSlabPool.Clear();
    for (DkMemBlock slab : mHugeImageSlabs) {
        if (slab != nullptr) {
            Device::DestroyBlock(slab);
        }
    }
    mHugeImageSlabs.clear();
    mHugeImageSlabEmptySince.clear();
    mHugeImageSlabPool.Clear();
    StopSlabPrewarmer();
    if (mFixed != nullptr) {
        Device::DestroyBlock(mFixed);
        mFixed = nullptr;
    }
    if (mConstant != nullptr) {
        Device::DestroyBlock(mConstant);
        mConstant = nullptr;
        mConstantGpu = DK_GPU_ADDR_INVALID;
    }
    if (mDescriptors != nullptr) {
        Device::DestroyBlock(mDescriptors);
        mDescriptors = nullptr;
    }
    mTexturePack = false;
    mTexturePackConfigured = true;
    mTexturePackRuntimeConfigured = false;
    mLastTexturePackActive = false;
    mLastTexturePackDownscaleShift = 0U;
    mLastTexturePackGeneration = 0U;
    mLastColorTransformRevision = 0U;
    mDrsLodBiasQuarters = 0;
    mTexturePackDir.clear();
    SetTexturePackDetected(false);
    SetTexturePackActiveNow(false);
    SetPendingReplacementUploads(false);
    SetTexturePackDownscaleShift(0U);
    SetTexturePackLivePreviewBoost(false);
    mHadPicaDrawThisFrame = false;
    mAnyPackPendingThisFrame = false;
    mReplacementUploadDeferredThisFrame = false;
    mPreUploadCheckedThisFrame = false;
    mPendingWarmStagingBytes.clear();
    mWarmTopUpExhausted = false;
    mToppedUpWarmSlabThisFrame = false;
    Sm3dl::PicaUiUpscaleWorker::Instance().Clear();
    mDevice = nullptr;
}

bool PicaResources::TopUpOneWarmSlab() noexcept {
    if (mWarmTopUpExhausted || mDevice == nullptr) {
        return false;
    }
    auto kickNext = [&]() noexcept {
        if (mWarmTopUpToken != 0U || mWarmTopUpExhausted) {
            return;
        }
        if (!mPendingWarmStagingBytes.empty()) {
            const uint32_t blockBytes = mPendingWarmStagingBytes.back();
            mPendingWarmStagingBytes.pop_back();
            mWarmTopUpKind = 1U;
            mWarmTopUpBytes = blockBytes;
            mWarmTopUpToken = mDevice->RequestBlockAsync(
                blockBytes, DkMemBlockFlags_CpuCached | DkMemBlockFlags_GpuUncached,
                "prewarm deferred staging");
        } else if (mImageSlabs.size() < mWarmImageSlabs) {
            mWarmTopUpKind = 2U;
            mWarmTopUpBytes = kImageSlabBytes;
            mWarmTopUpToken = mDevice->RequestBlockAsync(
                kImageSlabBytes, DkMemBlockFlags_GpuCached | DkMemBlockFlags_Image,
                "prewarm deferred image slab");
        } else if (mLargeImageSlabs.size() < mWarmLargeImageSlabs) {
            mWarmTopUpKind = 3U;
            mWarmTopUpBytes = kImageSlabBytes;
            mWarmTopUpToken = mDevice->RequestBlockAsync(
                kImageSlabBytes, DkMemBlockFlags_GpuCached | DkMemBlockFlags_Image,
                "prewarm deferred large image slab");
        } else if (mGeometrySlabs.size() < mWarmGeometrySlabs) {
            mWarmTopUpKind = 4U;
            mWarmTopUpBytes = kGeometrySlabBytes;
            mWarmTopUpToken = mDevice->RequestBlockAsync(
                kGeometrySlabBytes, DkMemBlockFlags_CpuCached | DkMemBlockFlags_GpuCached,
                "prewarm deferred geometry slab");
        } else {
            mWarmTopUpKind = 0U;
            mWarmTopUpBytes = 0U;
        }
    };
    if (mWarmTopUpToken != 0U) {
        const auto polled = mDevice->PollBlockAsync(mWarmTopUpToken);
        if (polled.State == PicaBlockRequestState::Pending) {
            return false;
        }
        const uint8_t kind = mWarmTopUpKind;
        const uint32_t bytes = mWarmTopUpBytes;
        mWarmTopUpToken = 0U;
        mWarmTopUpKind = 0U;
        mWarmTopUpBytes = 0U;
        if (polled.State != PicaBlockRequestState::Ready || polled.Block == nullptr) {
            mPendingWarmStagingBytes.clear();
            mWarmTopUpExhausted = true;
            return false;
        }
        DkMemBlock block = polled.Block;
        if (kind == 1U) {
            mLargeStagingPool.push_back({block, bytes, kLargeStagingNeverUsedFrame, 0U});
        } else if (kind == 2U) {
            const uint32_t slabIdx = mImageSlabPool.AddSlab(kImageSlabBytes);
            if (slabIdx < mImageSlabs.size()) {
                mImageSlabs[slabIdx] = block;
                mImageSlabEmptySince[slabIdx] = ~0ULL;
            } else {
                mImageSlabs.push_back(block);
                mImageSlabEmptySince.push_back(~0ULL);
            }
        } else if (kind == 3U) {
            const uint32_t slabIdx = mLargeImageSlabPool.AddSlab(kImageSlabBytes);
            if (slabIdx < mLargeImageSlabs.size()) {
                mLargeImageSlabs[slabIdx] = block;
                mLargeImageSlabEmptySince[slabIdx] = ~0ULL;
            } else {
                mLargeImageSlabs.push_back(block);
                mLargeImageSlabEmptySince.push_back(~0ULL);
            }
        } else if (kind == 4U) {
            const uint32_t slabIdx = mGeometrySlabPool.AddSlab(kGeometrySlabBytes);
            const GeometrySlabInfo info{block, static_cast<uint8_t*>(dkMemBlockGetCpuAddr(block)),
                                        dkMemBlockGetGpuAddr(block), ~0ULL, {}};
            if (slabIdx < mGeometrySlabs.size()) {
                mGeometrySlabs[slabIdx] = info;
            } else {
                mGeometrySlabs.push_back(info);
            }
        } else {
            ReleaseMemBlock(block);
        }
        kickNext();
        return false; // async install took <0.01 ms; do not block post-image prewarm
    }
    kickNext();
    return false;
}

uint32_t ReadTexturePackWorldMaxDimConfig() {
    if (ConfigFilePresent("hd_texture_max_dim")) {
        if (std::ifstream cfg(SwitchPath("config/hd_texture_max_dim")); cfg) {
            std::string line;
            if (std::getline(cfg, line)) {
                return ::Sm3dl::Renderer::ParseAzaharTextureMaxDimension(line);
            }
        }
    }
    if (const char* env = std::getenv("SM3DL_HD_TEXTURE_MAX_DIM"); env != nullptr && *env != '\0') {
        return ::Sm3dl::Renderer::ParseAzaharTextureMaxDimension(env);
    }
    return 0U;
}

bool ReadTextureCacheEnabledConfig() {
    if (ConfigFilePresent("texcache")) {
        if (std::ifstream cfg(SwitchPath("config/texcache")); cfg) {
            std::string line;
            if (std::getline(cfg, line)) {
                return ::Sm3dl::Renderer::ParseTextureCacheEnabled(line);
            }
        }
    }
    if (const char* env = std::getenv("SM3DL_TEXCACHE"); env != nullptr && *env != '\0') {
        return ::Sm3dl::Renderer::ParseTextureCacheEnabled(env);
    }
    return true;
}

bool ReadTexturePackFontsEnabledConfig() {
    if (ConfigFilePresent("hd_pack_fonts")) {
        if (std::ifstream cfg(SwitchPath("config/hd_pack_fonts")); cfg) {
            std::string line;
            if (std::getline(cfg, line)) {
                return ::Sm3dl::Renderer::ParseAzaharPackFontsEnabled(line);
            }
        }
    }
    if (const char* env = std::getenv("SM3DL_HD_PACK_FONTS"); env != nullptr && *env != '\0') {
        return ::Sm3dl::Renderer::ParseAzaharPackFontsEnabled(env);
    }
    return true;
}

uint64_t ReadTextureCacheMaxBytesConfig() {
    if (ConfigFilePresent("texcache_max_mb")) {
        if (std::ifstream cfg(SwitchPath("config/texcache_max_mb")); cfg) {
            std::string line;
            if (std::getline(cfg, line)) {
                return ::Sm3dl::Renderer::ParseTextureCacheMaxBytes(line);
            }
        }
    }
    if (const char* env = std::getenv("SM3DL_TEXCACHE_MAX_MB"); env != nullptr && *env != '\0') {
        return ::Sm3dl::Renderer::ParseTextureCacheMaxBytes(env);
    }
    return ::Sm3dl::Renderer::kDefaultTextureCacheMaxBytes;
}

void PicaResources::EnsureTexturePackConfigured() {
    if (!mTexturePack || mTexturePackRuntimeConfigured || mTexturePackDir.empty()) {
        return;
    }
    auto& packRuntime = ::Sm3dl::Renderer::AzaharTexturePackRuntime::Instance();
    if (ConfigFilePresent("texture_packs")) {
        if (std::ifstream prefsFile(SwitchPath("config/texture_packs")); prefsFile) {
            const std::string text((std::istreambuf_iterator<char>(prefsFile)), std::istreambuf_iterator<char>());
            packRuntime.SetPackPreferences(::Sm3dl::Renderer::ParseTexturePackPreferences(text));
        }
    }
    ::Sm3dl::Renderer::AzaharTexturePackConfiguration configuration;
    configuration.LoadCustomTextures = true;
    configuration.LoadPackFonts = ReadTexturePackFontsEnabledConfig();
    configuration.GenerateMipmaps = true;
    configuration.CompactFormats = true;
    configuration.DownscaleShift = TexturePackDownscaleShift();
    configuration.MaxWorldDimension = ReadTexturePackWorldMaxDimConfig();
    configuration.LoadDirectory = mTexturePackDir;
    configuration.TextureCacheEnabled = ReadTextureCacheEnabledConfig();
    configuration.TextureCacheDirectory = SwitchPath("texcache");
    configuration.TextureCacheMaxBytes = ReadTextureCacheMaxBytesConfig();
    if (mTexturePackConfigured) {
        configuration.PrewarmCachePath = SwitchPath("shadercache/pack_boot_prewarm.txt");
    }
    // Init reaches here before it reads config/dump_textures further down;
    // read it now, or this Configure() would turn off the dumps the early
    // pack init (Deko3dBeginEarlyTexturePackInit) had turned on.
    if (ConfigFilePresent("dump_textures")) {
        if (std::FILE* dump = std::fopen(SwitchPath("config/dump_textures").c_str(), "rb")) {
            const int first = std::fgetc(dump);
            std::fclose(dump);
            mDumpTextures = first != '0';
        }
    }
    if (mDumpTextures) {
        configuration.DumpTextures = true;
        configuration.DumpDirectory = SwitchPath("dump/textures");
    }
    packRuntime.Configure(configuration);
    mTexturePackRuntimeConfigured = true;
    mLastTexturePackDownscaleShift = configuration.DownscaleShift;
}

::Sm3dl::Renderer::AzaharTextureResolveResult PicaResources::RetryPackWithLegacyHash(
    ::Sm3dl::Renderer::AzaharTexturePackRuntime& packRuntime,
    const ::Sm3dl::Renderer::AzaharTextureRequest& firstRequest, const Renderer3ds::PicaTextureView& view,
    bool uiTexture, std::span<const uint8_t> decodedBaseRgba8,
    const ::Sm3dl::Renderer::AzaharTextureResolveResult& missed,
    bool deferLargeNonUiDecode, bool* outDeferred) {
    if (outDeferred != nullptr) {
        *outDeferred = false;
    }
    if (!mTexturePackLegacyFallback || missed.State != ::Sm3dl::Renderer::AzaharTextureResolveState::Missing ||
        !packRuntime.PackUsesNewHash()) {
        return missed;
    }
    const uint32_t texels = static_cast<uint32_t>(view.Width) * static_cast<uint32_t>(view.Height);
    std::shared_ptr<Sm3dl::PicaPredecodedTexture> decoded;
    std::span<const uint8_t> rgba = decodedBaseRgba8;
    if (view.NativeFormat >= 5U && rgba.empty()) {
        if (!packRuntime.MayHaveModernTexture(static_cast<uint16_t>(view.Width),
                                              static_cast<uint16_t>(view.Height),
                                              view.NativeFormat)) {
            return missed;
        }
        if (deferLargeNonUiDecode) {
            // Standard RGBA8 path: SharedPicaPredecodeCache().Take() runs
            // immediately after this check and supplies decoded->Mips[0] with
            // zero render-thread CPU decode. Always defer formats >= 5 there.
            if (outDeferred != nullptr) {
                *outDeferred = true;
            }
            return missed;
        }
        if (!uiTexture && texels > kPackLegacyFallbackMaxTexels) {
            return missed;
        }
        decoded = Sm3dl::DecodePicaTextureMips(view.NativeFormat, view.Width, view.Height, 0U, view.NativeBytes);
        if (decoded == nullptr || decoded->Mips.empty() ||
            decoded->Mips[0].size() != static_cast<size_t>(texels) * 4U) {
            return missed;
        }
        rgba = std::span<const uint8_t>(decoded->Mips[0]);
    }
    ::Sm3dl::Renderer::AzaharTextureRequest request = firstRequest;
    request.NativeRgba8 = rgba;
    request.LegacyHashFallback = true;
    const auto retried = packRuntime.ResolveOrQueue(request);
    if (retried.State == ::Sm3dl::Renderer::AzaharTextureResolveState::Missing ||
        retried.State == ::Sm3dl::Renderer::AzaharTextureResolveState::Failed ||
        retried.State == ::Sm3dl::Renderer::AzaharTextureResolveState::Disabled) {
        return missed;
    }
    ++mStats.TexturePackLegacyFallbackHits;
    if (mTexturePackTrace) {
        Log("texpack-legacy: %ux%u fmt=%u ui=%d modern=%016llX legacy=%016llX", view.Width, view.Height,
            view.NativeFormat, uiTexture ? 1 : 0, static_cast<unsigned long long>(missed.NativeHash),
            static_cast<unsigned long long>(retried.NativeHash));
    }
    return retried;
}

void PicaResources::TraceTexturePackResolve(const Renderer3ds::PicaTextureView& view, bool ui,
                                            const ::Sm3dl::Renderer::AzaharTextureResolveResult& resolved) {
    if (!mTexturePackTrace || resolved.NativeHash == 0U || !mTexturePackTraced.insert(resolved.NativeHash).second) {
        return;
    }
    static constexpr const char* kStateNames[] = {"disabled", "missing", "pending", "ready", "failed", "unchanged"};
    const auto stateIndex = static_cast<size_t>(resolved.State);
    const auto* repl = resolved.Replacement.get();
    Log("texpack: %ux%u fmt=%u ui=%d hash=%016llX state=%s repl=%ux%u rfmt=%u levels=%u src=%s",
        static_cast<unsigned>(view.Width), static_cast<unsigned>(view.Height),
        static_cast<unsigned>(view.NativeFormat), ui ? 1 : 0, static_cast<unsigned long long>(resolved.NativeHash),
        stateIndex < std::size(kStateNames) ? kStateNames[stateIndex] : "?",
        repl != nullptr ? static_cast<unsigned>(repl->Width) : 0U,
        repl != nullptr ? static_cast<unsigned>(repl->Height) : 0U,
        repl != nullptr ? static_cast<unsigned>(repl->Format) : 0U, repl != nullptr ? repl->MipLevelCount() : 0U,
        repl != nullptr ? repl->SourcePath.filename().string().c_str() : "-");
}

namespace {
bool DetectEarlyTexturePackDir(std::filesystem::path& packDirOut) {
    packDirOut.clear();
    if (ConfigFilePresent("texture_pack")) {
        if (std::ifstream pack(SwitchPath("config/texture_pack")); pack) {
            std::string folder;
            std::getline(pack, folder);
            const auto setting = ResolveTexturePackSettingLine(folder);
            if (!setting.Enabled) {
                return false;
            }
            packDirOut = setting.Directory;
            return true;
        }
    }
    const std::filesystem::path defaultDir(SwitchPath("textures"));
    std::error_code ec;
    if (std::filesystem::is_directory(defaultDir, ec) && !ec) {
        for (std::filesystem::directory_iterator it(defaultDir, ec), end; !ec && it != end; it.increment(ec)) {
            const std::string name = it->path().filename().string();
            if (!name.empty() && name[0] != '.' && name != "__MACOSX") {
                packDirOut = defaultDir;
                return true;
            }
        }
    }
    for (const auto& extraDir :
         ::Sm3dl::Renderer::AzaharTexturePackRuntime::Instance().AdditionalLoadDirectories()) {
        std::error_code extraEc;
        if (!std::filesystem::is_directory(extraDir, extraEc) || extraEc) {
            continue;
        }
        for (std::filesystem::directory_iterator it(extraDir, extraEc), end; !extraEc && it != end;
             it.increment(extraEc)) {
            const std::string name = it->path().filename().string();
            if (!name.empty() && name[0] != '.' && name != "__MACOSX") {
                packDirOut = defaultDir;
                return true;
            }
        }
    }
    return false;
}
} // namespace

void PicaResources::StartSlabPrewarmer(bool fullRam) noexcept {
    StopSlabPrewarmer();
    if (mDevice == nullptr) {
        return;
    }
    mTargetReadySmallSlabs = fullRam ? 2U : 1U;
    mTargetReadyHugeSlabs = fullRam ? 1U : 0U;
    mTargetReadyGeomSlabs = fullRam ? 1U : 0U;
    mSmallSlabPrewarmFailed = false;
    mHugeSlabPrewarmFailed = false;
    mGeomSlabPrewarmFailed = false;
    PollAsyncSlabPrewarms();
}

void PicaResources::StopSlabPrewarmer() noexcept {
    if (mDevice != nullptr) {
        if (mSmallSlabPrewarmToken != 0U) {
            mDevice->AbandonBlockAsync(mSmallSlabPrewarmToken);
            mSmallSlabPrewarmToken = 0U;
        }
        if (mHugeSlabPrewarmToken != 0U) {
            mDevice->AbandonBlockAsync(mHugeSlabPrewarmToken);
            mHugeSlabPrewarmToken = 0U;
        }
        if (mGeomSlabPrewarmToken != 0U) {
            mDevice->AbandonBlockAsync(mGeomSlabPrewarmToken);
            mGeomSlabPrewarmToken = 0U;
        }
    }
    for (DkMemBlock b : mReadySmallImageSlabs) {
        if (b != nullptr) {
            Device::DestroyBlock(b);
        }
    }
    mReadySmallImageSlabs.clear();
    for (DkMemBlock b : mReadyHugeImageSlabs) {
        if (b != nullptr) {
            Device::DestroyBlock(b);
        }
    }
    mReadyHugeImageSlabs.clear();
    for (DkMemBlock b : mReadyGeometrySlabs) {
        if (b != nullptr) {
            Device::DestroyBlock(b);
        }
    }
    mReadyGeometrySlabs.clear();
    mTargetReadySmallSlabs = 0U;
    mTargetReadyHugeSlabs = 0U;
    mTargetReadyGeomSlabs = 0U;
    mSmallSlabPrewarmFailed = false;
    mHugeSlabPrewarmFailed = false;
    mGeomSlabPrewarmFailed = false;
}

void PicaResources::PollAsyncSlabPrewarms() noexcept {
    if (mDevice == nullptr || mShuttingDown) {
        return;
    }
    const size_t targetSmallSlabs = EffectiveTargetReadySmallSlabs();
    const size_t targetHugeSlabs = EffectiveTargetReadyHugeSlabs();
    if (mSmallSlabPrewarmToken != 0U) {
        const auto polled = mDevice->PollBlockAsync(mSmallSlabPrewarmToken);
        if (polled.State == PicaBlockRequestState::Ready) {
            mSmallSlabPrewarmToken = 0U;
            if (polled.Block != nullptr) {
                if (mReadySmallImageSlabs.size() < targetSmallSlabs) {
                    mReadySmallImageSlabs.push_back(polled.Block);
                } else {
                    ReleaseMemBlock(polled.Block);
                }
            }
        } else if (polled.State == PicaBlockRequestState::Failed ||
                   polled.State == PicaBlockRequestState::Invalid) {
            mSmallSlabPrewarmToken = 0U;
            mSmallSlabPrewarmFailed = true;
        }
    }
    if (mHugeSlabPrewarmToken != 0U) {
        const auto polled = mDevice->PollBlockAsync(mHugeSlabPrewarmToken);
        if (polled.State == PicaBlockRequestState::Ready) {
            mHugeSlabPrewarmToken = 0U;
            if (polled.Block != nullptr) {
                if (mReadyHugeImageSlabs.size() < targetHugeSlabs) {
                    mReadyHugeImageSlabs.push_back(polled.Block);
                } else {
                    ReleaseMemBlock(polled.Block);
                }
            }
        } else if (polled.State == PicaBlockRequestState::Failed ||
                   polled.State == PicaBlockRequestState::Invalid) {
            mHugeSlabPrewarmToken = 0U;
            mHugeSlabPrewarmFailed = true;
        }
    }
    if (mGeomSlabPrewarmToken != 0U) {
        const auto polled = mDevice->PollBlockAsync(mGeomSlabPrewarmToken);
        if (polled.State == PicaBlockRequestState::Ready) {
            mGeomSlabPrewarmToken = 0U;
            if (polled.Block != nullptr) {
                if (mReadyGeometrySlabs.size() < mTargetReadyGeomSlabs) {
                    mReadyGeometrySlabs.push_back(polled.Block);
                } else {
                    ReleaseMemBlock(polled.Block);
                }
            }
        } else if (polled.State == PicaBlockRequestState::Failed ||
                   polled.State == PicaBlockRequestState::Invalid) {
            mGeomSlabPrewarmToken = 0U;
            mGeomSlabPrewarmFailed = true;
        }
    }
    if (!mSmallSlabPrewarmFailed && mSmallSlabPrewarmToken == 0U &&
        mReadySmallImageSlabs.size() < targetSmallSlabs) {
        mSmallSlabPrewarmToken = mDevice->RequestBlockAsync(
            kImageSlabBytes, DkMemBlockFlags_GpuCached | DkMemBlockFlags_Image,
            "bg prewarm image slab");
    }
    if (!mHugeSlabPrewarmFailed && mHugeSlabPrewarmToken == 0U &&
        mReadyHugeImageSlabs.size() < targetHugeSlabs) {
        mHugeSlabPrewarmToken = mDevice->RequestBlockAsync(
            kHugeImageSlabBytes, DkMemBlockFlags_GpuCached | DkMemBlockFlags_Image,
            "bg prewarm huge image slab");
    }
    if (!mGeomSlabPrewarmFailed && mGeomSlabPrewarmToken == 0U &&
        mReadyGeometrySlabs.size() < mTargetReadyGeomSlabs &&
        mGeometrySlabs.size() >= mWarmGeometrySlabs) {
        mGeomSlabPrewarmToken = mDevice->RequestBlockAsync(
            kGeometrySlabBytes, DkMemBlockFlags_CpuCached | DkMemBlockFlags_GpuCached,
            "bg prewarm geometry slab");
    }
}

void PicaResources::NotifySlabPrewarmer() noexcept {
    mSmallSlabPrewarmFailed = false;
    mHugeSlabPrewarmFailed = false;
    mGeomSlabPrewarmFailed = false;
    PollAsyncSlabPrewarms();
}

DkMemBlock PicaResources::TryTakePrewarmedImageSlab(uint8_t tier) noexcept {
    PollAsyncSlabPrewarms();
    auto& q = tier == 2U ? mReadyHugeImageSlabs : mReadySmallImageSlabs;
    DkMemBlock block = nullptr;
    if (!q.empty()) {
        block = q.back();
        q.pop_back();
    }
    return block;
}

DkMemBlock PicaResources::TryTakePrewarmedGeometrySlab() noexcept {
    PollAsyncSlabPrewarms();
    DkMemBlock block = nullptr;
    if (!mReadyGeometrySlabs.empty()) {
        block = mReadyGeometrySlabs.back();
        mReadyGeometrySlabs.pop_back();
    }
    return block;
}

void PicaResources::ReleaseMemBlock(DkMemBlock block) noexcept {
    if (block == nullptr) {
        return;
    }
    if (!mShuttingDown && mDevice != nullptr) {
        mDevice->DeferDestroyBlock(block);
    } else {
        Device::DestroyBlock(block);
    }
}

PicaResources::ImageSlabBlock PicaResources::TryAllocateImageBlockNonBlocking(
    uint32_t bytes, uint32_t alignment) noexcept {
    if (mDevice == nullptr || bytes == 0U || bytes > kImageSlabMaxAlloc) {
        return {};
    }
    alignment = std::max<uint32_t>(alignment, 256U);
    const uint8_t tier = bytes > kHugeImageThreshold ? 2U : (bytes >= kLargeImageThreshold ? 1U : 0U);
    const uint32_t slabBytes = tier == 2U ? kHugeImageSlabBytes : kImageSlabBytes;
    const auto poolFor = [&](uint8_t t) noexcept -> SlabPool& {
        return t == 2U ? mHugeImageSlabPool : (t == 1U ? mLargeImageSlabPool : mImageSlabPool);
    };
    const auto slabsFor = [&](uint8_t t) noexcept -> std::vector<DkMemBlock>& {
        return t == 2U ? mHugeImageSlabs : (t == 1U ? mLargeImageSlabs : mImageSlabs);
    };
    const auto emptyFor = [&](uint8_t t) noexcept -> std::vector<uint64_t>& {
        return t == 2U ? mHugeImageSlabEmptySince : (t == 1U ? mLargeImageSlabEmptySince : mImageSlabEmptySince);
    };
    auto& pool = poolFor(tier);
    auto& slabs = slabsFor(tier);
    auto& emptySince = emptyFor(tier);
    SlabAllocation alloc = pool.TryAllocate(bytes, alignment);
    if (!alloc.Valid()) {
        DkMemBlock slab = nullptr;
        if (tier < 2U) {
            const uint8_t otherTier = tier == 0U ? 1U : 0U;
            auto& otherPool = poolFor(otherTier);
            auto& otherSlabs = slabsFor(otherTier);
            auto& otherEmptySince = emptyFor(otherTier);
            const size_t otherWarm = otherTier == 0U ? mWarmImageSlabs : mWarmLargeImageSlabs;
            if (otherPool.ActiveSlabCount() > otherWarm) {
                for (uint32_t i = 0U; i < otherSlabs.size(); ++i) {
                    if (otherSlabs[i] == nullptr || !otherPool.IsSlabEmpty(i)) continue;
                    bool inRetired = false;
                    for (const RetiredImage& retired : mRetiredImages) {
                        if (retired.Allocation.PoolTier == otherTier &&
                            retired.Allocation.Slab.Valid() &&
                            retired.Allocation.Slab.SlabIndex == i) {
                            inRetired = true;
                            break;
                        }
                    }
                    if (!inRetired && otherPool.ReclaimEmptySlab(i)) {
                        slab = otherSlabs[i];
                        otherSlabs[i] = nullptr;
                        otherEmptySince[i] = ~0ULL;
                        break;
                    }
                }
            }
        }
        if (slab == nullptr) {
            slab = TryTakePrewarmedImageSlab(tier);
            if (slab != nullptr) {
                ++mStats.ImageSlabsAdoptedAsync;
            }
        }
        if (slab != nullptr) {
            const uint32_t slabIdx = pool.AddSlab(slabBytes);
            if (slabIdx < slabs.size()) {
                slabs[slabIdx] = slab;
                emptySince[slabIdx] = ~0ULL;
            } else {
                slabs.push_back(slab);
                emptySince.push_back(~0ULL);
            }
            alloc = pool.TryAllocate(bytes, alignment);
            NotifySlabPrewarmer();
        } else {
            NotifySlabPrewarmer();
        }
    }
    if (alloc.Valid()) {
        if (alloc.SlabIndex < emptySince.size()) {
            emptySince[alloc.SlabIndex] = ~0ULL;
        }
        // Proactive low-water spare slab check: as soon as remaining free space
        // drops below 25% or 8 MiB, poll/request 1 async spare slab in the
        // background so subsequent texture creates adopt it without MakeBlock.
        const auto& readyPool = tier == 2U ? mReadyHugeImageSlabs : mReadySmallImageSlabs;
        if (readyPool.empty() &&
            ShouldPreRequestSpareImageSlab(pool.TotalCapacityBytes(), pool.LiveBytes())) {
            PollAsyncSlabPrewarms();
        }
        return {slabs[alloc.SlabIndex], alloc, tier};
    }
    return {};
}

PicaResources::ImageSlabBlock PicaResources::AllocateImageBlock(uint32_t bytes, uint32_t alignment, const char* what) {
    if (mDevice == nullptr || bytes == 0U) {
        return {};
    }
    alignment = std::max<uint32_t>(alignment, 256U);
    if (bytes <= kImageSlabMaxAlloc) {
        if (ImageSlabBlock nonBlocking = TryAllocateImageBlockNonBlocking(bytes, alignment); nonBlocking.Valid()) {
            return nonBlocking;
        }
        const uint8_t tier = bytes > kHugeImageThreshold ? 2U : (bytes >= kLargeImageThreshold ? 1U : 0U);
        const uint32_t slabBytes = tier == 2U ? kHugeImageSlabBytes : kImageSlabBytes;
        auto& pool = tier == 2U ? mHugeImageSlabPool : (tier == 1U ? mLargeImageSlabPool : mImageSlabPool);
        auto& slabs = tier == 2U ? mHugeImageSlabs : (tier == 1U ? mLargeImageSlabs : mImageSlabs);
        auto& emptySince =
            tier == 2U ? mHugeImageSlabEmptySince : (tier == 1U ? mLargeImageSlabEmptySince : mImageSlabEmptySince);
        const char* label = tier == 2U ? "huge image slab"
                                       : (tier == 1U ? "large image slab" : "image slab");
        DkMemBlock slab = mDevice->MakeBlock(slabBytes, DkMemBlockFlags_GpuCached | DkMemBlockFlags_Image, label);
        ++mStats.ImageSlabsSyncMakeBlock;
        NotifySlabPrewarmer();
        if (slab != nullptr) {
            const uint32_t slabIdx = pool.AddSlab(slabBytes);
            if (slabIdx < slabs.size()) {
                slabs[slabIdx] = slab;
                emptySince[slabIdx] = ~0ULL;
            } else {
                slabs.push_back(slab);
                emptySince.push_back(~0ULL);
            }
            const SlabAllocation alloc = pool.TryAllocate(bytes, alignment);
            if (alloc.Valid()) {
                if (alloc.SlabIndex < emptySince.size()) {
                    emptySince[alloc.SlabIndex] = ~0ULL;
                }
                return {slabs[alloc.SlabIndex], alloc, tier};
            }
        }
    }
    DkMemBlock dedicated = mDevice->MakeBlock(bytes, DkMemBlockFlags_GpuCached | DkMemBlockFlags_Image, what);
    ++mStats.ImageSlabsSyncMakeBlock;
    return {dedicated, {}, 0U};
}

void PicaResources::FreeImageBlock(const ImageSlabBlock& block) noexcept {
    if (block.Slab.Valid()) {
        if (block.PoolTier == 2U) {
            mHugeImageSlabPool.Free(block.Slab);
        } else if (block.PoolTier == 1U) {
            mLargeImageSlabPool.Free(block.Slab);
        } else {
            mImageSlabPool.Free(block.Slab);
        }
    } else if (block.Memory != nullptr) {
        ReleaseMemBlock(block.Memory);
    }
}

void PicaResources::WriteImageDescriptor(uint32_t slot, const DkImage& image, bool forceAlphaOne) {
    DkImageView view;
    dkImageViewDefaults(&view, &image);
    if (forceAlphaOne) {
        view.swizzle[3] = DkImageSwizzle_One;
    }
    DkImageDescriptor descriptor;
    dkImageDescriptorInitialize(&descriptor, &view, false, false);
    std::memcpy(&mImageDescriptors[slot], &descriptor, sizeof(descriptor));
    mDescriptorWritten = true;
}

void PicaResources::SetDocked(bool docked) noexcept {
    if (mDocked == docked) {
        return;
    }
    mDocked = docked;
    InvalidateTextureL1();
    if (mSamplerDescriptors != nullptr && !mSamplers.empty()) {
        for (const auto& [key, slot] : mSamplers) {
            if (slot < kMaxSamplers) {
                WriteSamplerDescriptor(slot, key);
            }
        }
    }
}

void PicaResources::WriteSamplerDescriptor(uint32_t slot, const PicaSamplerKey& key) noexcept {
    DkSampler sampler;
    dkSamplerDefaults(&sampler);
    sampler.minFilter = key.MinLinear ? DkFilter_Linear : DkFilter_Nearest;
    sampler.magFilter = key.MagLinear ? DkFilter_Linear : DkFilter_Nearest;
    sampler.mipFilter = ToDkMipFilter(key.Mip);
    sampler.wrapMode[0] = ToDkWrap(key.WrapS);
    sampler.wrapMode[1] = ToDkWrap(key.WrapT);
    sampler.wrapMode[2] = DkWrapMode_ClampToEdge;
    if (key.WrapS == PicaWrap::ClampToBorder || key.WrapT == PicaWrap::ClampToBorder) {
        const auto border = DecodePicaBorderColor(key.BorderColor);
        for (size_t i = 0U; i < 4U; ++i) {
            sampler.borderColor[i].value_f = border[i];
        }
    }
    const float configuredCeiling = std::clamp(mMaxAnisotropy, 1.0F, 16.0F);
    sampler.maxAnisotropy = PicaSamplerMaxAnisotropy(key, configuredCeiling, mDocked, mSamplerPolicy);
    // The image view starts at MinLevel (GL_TEXTURE_BASE_LEVEL), so the LOD
    // range is relative to it, as in GL.
    sampler.lodClampMin = 0.0F;
    sampler.lodClampMax = static_cast<float>(key.MaxLevel - key.MinLevel);
    // The fragment shader already passes fragment_uniforms.texture_lod_bias[N]
    // to texture(..., bias) / textureLod(...). Multi-mip alpha-atlas font sheets
    // and dynamic ScaleForce atlases opt into -0.75 (-3 quarters), static world
    // 4x ScaleForce targets opt into -1.00 (-4 quarters), and multi-mip HD pack
    // world replacements and native bump/normal maps opt into -0.50 (-2 quarters)
    // so 720p handheld and oblique surfaces keep crisp detail instead of dropping
    // early into blurry mips.
    sampler.lodBias = std::clamp(static_cast<float>(key.DrsLodBiasQuarters) * 0.25F, -1.0F, 4.0F);
    DkSamplerDescriptor descriptor;
    dkSamplerDescriptorInitialize(&descriptor, &sampler);
    std::memcpy(&mSamplerDescriptors[slot], &descriptor, sizeof(descriptor));
    mDescriptorWritten = true;
}

uint32_t PicaResources::SamplerSlot(const PicaSamplerKey& key) {
    if (mLastSamplerValid && mLastSamplerKey == key) {
        return mLastSamplerSlot;
    }
    if (const auto found = mSamplers.find(key); found != mSamplers.end()) {
        mLastSamplerValid = true;
        mLastSamplerKey = key;
        mLastSamplerSlot = found->second;
        return found->second;
    }
    const auto slot = static_cast<uint32_t>(mSamplers.size());
    if (slot >= kMaxSamplers) {
        if (mStats.TextureFailures++ < 10U) {
            Log("resources: sampler descriptors full (%u)", kMaxSamplers);
        }
        return kNearestSampler;
    }
    WriteSamplerDescriptor(slot, key);
    mSamplers.emplace(key, slot);
    mLastSamplerValid = true;
    mLastSamplerKey = key;
    mLastSamplerSlot = slot;
    mStats.Samplers = mSamplers.size();
    return slot;
}

void PicaResources::BuildImageLayout(DkImageFormat format, uint32_t width, uint32_t height, uint32_t levels,
                                     DkImageLayout& layoutOut) const noexcept {
    DkImageLayoutMaker maker;
    dkImageLayoutMakerDefaults(&maker, mDevice->Handle());
    maker.format = format;
    maker.dimensions[0] = width;
    maker.dimensions[1] = height;
    maker.mipLevels = levels;
    if (format == DkImageFormat_RGBA8_Unorm) {
        maker.flags |= DkImageFlags_Usage2DEngine;
    }
    // Heights 6 to 8 (rows of 4x4 blocks for ETC2/BC1/BC3/BC7): the block
    // deko3d sizes the image with (PicaDekoTileHeightShift).
    const uint32_t rows =
        IsBlockCompressed4x4DkFormat(static_cast<uint32_t>(format)) ? (height + 3U) / 4U : height;
    if (PicaDekoTileHeightShift(rows) != PicaDekoDefaultTileHeightShift(rows)) {
        maker.flags |= DkImageFlags_CustomTileSize;
        maker.tileSize = static_cast<DkTileSize>(PicaDekoTileHeightShift(rows));
    }
    dkImageLayoutInitialize(&layoutOut, &maker);
}

void PicaResources::WriteReplacementImageDescriptor(
    const Texture& texture, ::Sm3dl::Renderer::AzaharTexturePixelFormat format,
    bool expandToRgba8) noexcept {
    DkImageView imageView;
    dkImageViewDefaults(&imageView, &texture.Image);
    imageView.mipLevelOffset = 0U;
    imageView.mipLevelCount = texture.MipLevels;
    if (!expandToRgba8) {
        switch (format) {
            case ::Sm3dl::Renderer::AzaharTexturePixelFormat::R8Alpha:
                imageView.swizzle[0] = DkImageSwizzle_Zero;
                imageView.swizzle[1] = DkImageSwizzle_Zero;
                imageView.swizzle[2] = DkImageSwizzle_Zero;
                imageView.swizzle[3] = DkImageSwizzle_Red;
                break;
            case ::Sm3dl::Renderer::AzaharTexturePixelFormat::R8WhiteAlpha:
                imageView.swizzle[0] = DkImageSwizzle_One;
                imageView.swizzle[1] = DkImageSwizzle_One;
                imageView.swizzle[2] = DkImageSwizzle_One;
                imageView.swizzle[3] = DkImageSwizzle_Red;
                break;
            case ::Sm3dl::Renderer::AzaharTexturePixelFormat::R8Luminance:
                imageView.swizzle[0] = DkImageSwizzle_Red;
                imageView.swizzle[1] = DkImageSwizzle_Red;
                imageView.swizzle[2] = DkImageSwizzle_Red;
                imageView.swizzle[3] = DkImageSwizzle_One;
                break;
            case ::Sm3dl::Renderer::AzaharTexturePixelFormat::Rg8LuminanceAlpha:
                imageView.swizzle[0] = DkImageSwizzle_Red;
                imageView.swizzle[1] = DkImageSwizzle_Red;
                imageView.swizzle[2] = DkImageSwizzle_Red;
                imageView.swizzle[3] = DkImageSwizzle_Green;
                break;
            case ::Sm3dl::Renderer::AzaharTexturePixelFormat::Bc1Rgb:
            case ::Sm3dl::Renderer::AzaharTexturePixelFormat::Bc3Rgba:
            case ::Sm3dl::Renderer::AzaharTexturePixelFormat::Bc7Rgba:
            case ::Sm3dl::Renderer::AzaharTexturePixelFormat::Rgba8: break;
        }
    }
    DkImageDescriptor descriptor;
    dkImageDescriptorInitialize(&descriptor, &imageView, false, false);
    std::memcpy(&mImageDescriptors[texture.ImageSlot], &descriptor, sizeof(descriptor));
    mDescriptorWritten = true;
}

bool PicaResources::CreateImage(Texture& texture, DkImageFormat format, uint32_t width, uint32_t height,
                                uint32_t levels) {
    DkImageLayout layout;
    BuildImageLayout(format, width, height, levels, layout);
    const uint64_t size = dkImageLayoutGetSize(&layout);
    const uint32_t alignment = dkImageLayoutGetAlignment(&layout);
    if (size > 0xFFFFFFFFULL - DK_MEMBLOCK_ALIGNMENT) {
        return false;
    }
    texture.Allocation = AllocateImageBlock(static_cast<uint32_t>(size), alignment, "texture");
    if (!texture.Allocation.Valid()) {
        return false;
    }
    dkImageInitialize(&texture.Image, &layout, texture.Allocation.Memory, texture.Allocation.Offset());
    texture.Format = format;
    texture.Width = static_cast<uint16_t>(std::min<uint32_t>(width, 65535U));
    texture.Height = static_cast<uint16_t>(std::min<uint32_t>(height, 65535U));
    texture.MipLevels = static_cast<uint8_t>(std::min<uint32_t>(levels, 255U));
    texture.ImageSlot = mImageSlots.Allocate();
    if (texture.ImageSlot >= kMaxImages) {
        FreeImageBlock(texture.Allocation);
        texture.Allocation = {};
        return false;
    }
    texture.Bytes = texture.Allocation.Slab.Valid()
                        ? texture.Allocation.Slab.Size
                        : AlignUp(static_cast<uint32_t>(size), DK_MEMBLOCK_ALIGNMENT);
    return true;
}

void PicaResources::UploadLevelRect(const Texture& texture, uint32_t level, uint32_t xOffset, uint32_t yOffset,
                                    uint32_t width, uint32_t height, DkGpuAddr source) {
    DkImageView view;
    dkImageViewDefaults(&view, &texture.Image);
    view.mipLevelOffset = static_cast<uint8_t>(level);
    view.mipLevelCount = 1U;
    const DkCopyBuf copy = {source, 0U, 0U};
    const DkImageRect rect = {xOffset, yOffset, 0U, width, height, 1U};
    dkCmdBufCopyBufferToImage(mDevice->Cmd(), &copy, &view, &rect, 0U);
    mImageUploaded = true;
    mDevice->Checkpoint("texture", (static_cast<uint64_t>(width) << 16U) | height, level);
}

void PicaResources::UploadLevel(const Texture& texture, uint32_t level, uint32_t width, uint32_t height,
                                DkGpuAddr source) {
    UploadLevelRect(texture, level, 0U, 0U, width, height, source);
}

void PicaResources::Destroy(Texture& texture) noexcept {
    ReleaseReplacementGpuResident(texture);
    FreeImageBlock(texture.Allocation);
    texture.Allocation = {};
    if (texture.ImageSlot >= kReservedImages && texture.ImageSlot < kMaxImages) {
        mImageSlots.Free(texture.ImageSlot);
    }
    texture.ImageSlot = 0U;
}

void PicaResources::RetireImage(Texture& texture, uint64_t retiredFrame) {
    ReleaseReplacementGpuResident(texture);
    if (texture.Allocation.Valid() ||
        (texture.ImageSlot >= kReservedImages && texture.ImageSlot < kMaxImages)) {
        mRetiredImages.push_back({texture.Allocation, texture.ImageSlot, retiredFrame});
        texture.Allocation = {};
        texture.ImageSlot = 0U;
    }
}

bool PicaResources::AcquireLargeStaging(uint32_t bytes, const char* what, void*& outCpu, DkGpuAddr& outGpu,
                                        DkMemBlock& outBlock, uint32_t* outFlushOffset) {
    outCpu = nullptr;
    outGpu = DK_GPU_ADDR_INVALID;
    outBlock = nullptr;
    if (outFlushOffset != nullptr) {
        *outFlushOffset = 0U;
    }
    if (mDevice == nullptr || bytes == 0U) {
        return false;
    }
    mLargeStagingMetaScratch.clear();
    mLargeStagingMetaScratch.reserve(mLargeStagingPool.size());
    for (const LargeStagingEntry& entry : mLargeStagingPool) {
        mLargeStagingMetaScratch.push_back({entry.Bytes, entry.LastUsedFrame, entry.UsedBytes});
    }
    uint32_t bumpOffset = 0U;
    const size_t bumpIdx =
        SelectIntraFrameLargeStagingSlot(mLargeStagingMetaScratch, bytes, kStagingAlignment, mFrame, bumpOffset);
    if (bumpIdx < mLargeStagingPool.size()) {
        LargeStagingEntry& entry = mLargeStagingPool[bumpIdx];
        entry.UsedBytes = bumpOffset + bytes;
        outCpu = static_cast<uint8_t*>(dkMemBlockGetCpuAddr(entry.Block)) + bumpOffset;
        outGpu = dkMemBlockGetGpuAddr(entry.Block) + bumpOffset;
        outBlock = entry.Block;
        if (outFlushOffset != nullptr) {
            *outFlushOffset = bumpOffset;
        }
        return true;
    }
    const size_t reuseIdx = SelectReusableLargeStagingSlot(mLargeStagingMetaScratch, bytes, mFrame, kFramesInFlight);
    if (reuseIdx < mLargeStagingPool.size()) {
        LargeStagingEntry& entry = mLargeStagingPool[reuseIdx];
        entry.LastUsedFrame = mFrame;
        entry.UsedBytes = bytes;
        outCpu = dkMemBlockGetCpuAddr(entry.Block);
        outGpu = dkMemBlockGetGpuAddr(entry.Block);
        outBlock = entry.Block;
        return true;
    }
    const uint32_t alignedBytes =
        RoundLargeStagingAllocationBytes(AlignUp(bytes, DK_MEMBLOCK_ALIGNMENT));
    // CPU-cached staging gives full Cortex-A57 memory bandwidth for multi-MiB
    // HD texture copies and skips Horizon's uncached page-attribute remap;
    // GPU-uncached ensures the copy engine reads fresh flushed bytes from DRAM
    // without stale L2 lines on block reuse or L2 cache pollution.
    DkMemBlock block =
        mDevice->MakeBlock(alignedBytes, DkMemBlockFlags_CpuCached | DkMemBlockFlags_GpuUncached, what);
    if (block == nullptr && ReleaseGpuFreeLargeStaging() != 0U) {
        // The heap is full (large HD pack uploads on a 1536 MiB heap): give the
        // pool's idle blocks back and try once more before the caller draws
        // the native texture this frame and retries in a later one.
        block = mDevice->MakeBlock(alignedBytes, DkMemBlockFlags_CpuCached | DkMemBlockFlags_GpuUncached, what);
    }
    if (block == nullptr) {
        return false;
    }
    if (mLargeStagingPool.size() >= kMaxLargeStagingBlocks) {
        const size_t replaceIdx = SelectReplaceableLargeStagingSlot(mLargeStagingMetaScratch, mFrame, kFramesInFlight);
        if (replaceIdx < mLargeStagingPool.size()) {
            if (mLargeStagingPool[replaceIdx].Block != nullptr) {
                ReleaseMemBlock(mLargeStagingPool[replaceIdx].Block);
            }
            mLargeStagingPool[replaceIdx] = {block, alignedBytes, mFrame, bytes};
        } else {
            mLargeStagingPool.push_back({block, alignedBytes, mFrame, bytes});
        }
    } else {
        mLargeStagingPool.push_back({block, alignedBytes, mFrame, bytes});
    }
    outCpu = dkMemBlockGetCpuAddr(block);
    outGpu = dkMemBlockGetGpuAddr(block);
    outBlock = block;
    return true;
}

size_t PicaResources::ReleaseGpuFreeLargeStaging() {
    size_t released = 0U;
    auto keep = mLargeStagingPool.begin();
    for (auto it = mLargeStagingPool.begin(); it != mLargeStagingPool.end(); ++it) {
        if (IsLargeStagingSlotGpuFree(it->LastUsedFrame, mFrame, kFramesInFlight)) {
            if (it->Block != nullptr) {
                ReleaseMemBlock(it->Block);
            }
            ++released;
        } else {
            *keep++ = *it;
        }
    }
    mLargeStagingPool.erase(keep, mLargeStagingPool.end());
    mLargeStagingMetaScratch.clear();
    for (const LargeStagingEntry& entry : mLargeStagingPool) {
        mLargeStagingMetaScratch.push_back({entry.Bytes, entry.LastUsedFrame});
    }
    return released;
}

void PicaResources::CollectRetiredImages(uint64_t frame) {
    auto keep = mRetiredImages.begin();
    for (auto it = mRetiredImages.begin(); it != mRetiredImages.end(); ++it) {
        if (it->Frame + kFramesInFlight <= frame) {
            FreeImageBlock(it->Allocation);
            FreeImageSlot(it->ImageSlot);
        } else {
            *keep++ = *it;
        }
    }
    mRetiredImages.erase(keep, mRetiredImages.end());
    mLargeStagingMetaScratch.clear();
    mLargeStagingMetaScratch.reserve(mLargeStagingPool.size());
    for (const LargeStagingEntry& entry : mLargeStagingPool) {
        mLargeStagingMetaScratch.push_back({entry.Bytes, entry.LastUsedFrame});
    }
    const size_t retainedWarmIdx = SelectRetainedWarmLargeStagingSlot(mLargeStagingMetaScratch);
    auto keepStaging = mLargeStagingPool.begin();
    for (size_t idx = 0U; idx < mLargeStagingPool.size(); ++idx) {
        auto& entry = mLargeStagingPool[idx];
        if (idx != retainedWarmIdx &&
            IsLargeStagingSlotGpuFree(entry.LastUsedFrame, frame, kFramesInFlight) &&
            IsLargeStagingSlotIdleExpired(entry.LastUsedFrame, frame, kLargeStagingIdleFrames)) {
            if (entry.Block != nullptr) {
                ReleaseMemBlock(entry.Block);
            }
        } else {
            *keepStaging++ = entry;
        }
    }
    mLargeStagingPool.erase(keepStaging, mLargeStagingPool.end());
    while (mLargeStagingPool.size() > kMaxLargeStagingBlocks) {
        mLargeStagingMetaScratch.clear();
        mLargeStagingMetaScratch.reserve(mLargeStagingPool.size());
        for (const LargeStagingEntry& entry : mLargeStagingPool) {
            mLargeStagingMetaScratch.push_back({entry.Bytes, entry.LastUsedFrame});
        }
        const size_t evictIdx = SelectReplaceableLargeStagingSlot(mLargeStagingMetaScratch, frame, kFramesInFlight);
        if (evictIdx >= mLargeStagingPool.size()) {
            break;
        }
        if (mLargeStagingPool[evictIdx].Block != nullptr) {
            ReleaseMemBlock(mLargeStagingPool[evictIdx].Block);
        }
        mLargeStagingPool.erase(mLargeStagingPool.begin() + static_cast<std::ptrdiff_t>(evictIdx));
    }
}

void PicaResources::ReleaseSharedVertexBackings(GeometryGpuEntry& entry) noexcept {
    for (uint8_t i = 0U; i < entry.SharedVertexBackingCount; ++i) {
        const uint64_t version = entry.SharedVertexBackings[i];
        const auto it = mSharedVertexGpu.find(version);
        if (it == mSharedVertexGpu.end()) {
            continue;
        }
        if (it->second.RefCount > 1U) {
            --it->second.RefCount;
            continue;
        }
        if (it->second.Slab.Valid() || it->second.DedicatedMemory != nullptr) {
            mRetiredGeometry.push_back(
                {it->second.Slab, it->second.DedicatedMemory, it->second.DedicatedBytes, mFrame});
        }
        mSharedVertexGpu.erase(it);
    }
    entry.SharedVertexBackingCount = 0U;
}

void PicaResources::RetireGeometryEntry(GeometryGpuEntry& entry) {
    ReleaseSharedVertexBackings(entry);
    if (entry.Slab.Valid() || entry.DedicatedMemory != nullptr) {
        mRetiredGeometry.push_back({entry.Slab, entry.DedicatedMemory, entry.DedicatedBytes, mFrame});
        entry.Slab = {};
        entry.DedicatedMemory = nullptr;
        entry.DedicatedBytes = 0U;
    }
}

bool PicaResources::AllocateGeometryStorage(uint32_t byteSize, SlabAllocation& slabOut, DkMemBlock& dedicatedOut,
                                            uint32_t& dedicatedBytesOut, uint8_t*& cpuOut, DkGpuAddr& gpuOut,
                                            DkMemBlock& blockOut, uint32_t& offsetOut, uint32_t& blockBytesOut) {
    // 64-byte cache-line alignment isolates every mesh's CpuCached range from
    // neighbouring live meshes in the same slab so dkMemBlockFlushCpuCache
    // flushes only newly written lines with zero false sharing.
    constexpr uint32_t kGeometryCacheLineAlign =
        kPicaVertexStreamAlignment > 64U ? kPicaVertexStreamAlignment : 64U;
    slabOut = {};
    dedicatedOut = nullptr;
    dedicatedBytesOut = 0U;
    cpuOut = nullptr;
    gpuOut = DK_GPU_ADDR_INVALID;
    blockOut = nullptr;
    offsetOut = 0U;
    blockBytesOut = 0U;
    if (byteSize <= kGeometrySlabMaxAlloc) {
        slabOut = mGeometrySlabPool.TryAllocate(byteSize, kGeometryCacheLineAlign);
        if (!slabOut.Valid()) {
            DkMemBlock slab = TryTakePrewarmedGeometrySlab();
            const bool tookPrewarmed = (slab != nullptr);
            if (slab == nullptr) {
                slab = mDevice->MakeBlock(kGeometrySlabBytes, DkMemBlockFlags_CpuCached | DkMemBlockFlags_GpuCached,
                                          "geometry slab");
            }
            if (tookPrewarmed) {
                NotifySlabPrewarmer();
            }
            if (slab != nullptr) {
                const uint32_t slabIdx = mGeometrySlabPool.AddSlab(kGeometrySlabBytes);
                const GeometrySlabInfo info{
                    slab, static_cast<uint8_t*>(dkMemBlockGetCpuAddr(slab)), dkMemBlockGetGpuAddr(slab), ~0ULL, {}};
                if (slabIdx < mGeometrySlabs.size()) {
                    mGeometrySlabs[slabIdx] = info;
                } else {
                    mGeometrySlabs.push_back(info);
                }
                slabOut = mGeometrySlabPool.TryAllocate(byteSize, kGeometryCacheLineAlign);
            }
        }
        if (slabOut.Valid()) {
            GeometrySlabInfo& slab = mGeometrySlabs[slabOut.SlabIndex];
            slab.EmptySinceFrame = ~0ULL;
            cpuOut = slab.Cpu + slabOut.Offset;
            gpuOut = slab.Gpu + slabOut.Offset;
            blockOut = slab.Block;
            offsetOut = slabOut.Offset;
            blockBytesOut = kGeometrySlabBytes;
            return true;
        }
    }
    dedicatedOut =
        mDevice->MakeBlock(byteSize, DkMemBlockFlags_CpuCached | DkMemBlockFlags_GpuCached, "geometry");
    if (dedicatedOut == nullptr) {
        return false;
    }
    dedicatedBytesOut = AlignUp(byteSize, DK_MEMBLOCK_ALIGNMENT);
    mDedicatedGeometryBytes += dedicatedBytesOut;
    cpuOut = static_cast<uint8_t*>(dkMemBlockGetCpuAddr(dedicatedOut));
    gpuOut = dkMemBlockGetGpuAddr(dedicatedOut);
    blockOut = dedicatedOut;
    offsetOut = 0U;
    blockBytesOut = dedicatedBytesOut;
    return true;
}

void PicaResources::FlushGeometryStorage(const SlabAllocation& slab, DkMemBlock block, uint32_t offset,
                                         uint32_t blockBytes, uint32_t byteSize) noexcept {
    const uint32_t flushOff = offset & ~63U;
    const uint32_t flushEnd = std::min<uint32_t>(blockBytes, AlignUp(offset + byteSize, 64U));
    if (flushEnd > flushOff) {
        if (slab.Valid()) {
            mGeometrySlabs[slab.SlabIndex].Dirty.Mark(flushOff, flushEnd);
            mAnyGeometrySlabDirty = true;
        } else {
            dkMemBlockFlushCpuCache(block, flushOff, flushEnd - flushOff);
        }
    }
    mGeometryUploaded = true;
}

void PicaResources::CollectRetiredGeometry(uint64_t frame) {
    auto keep = mRetiredGeometry.begin();
    for (auto it = mRetiredGeometry.begin(); it != mRetiredGeometry.end(); ++it) {
        if (it->Frame + kFramesInFlight <= frame) {
            if (it->Slab.Valid()) {
                mGeometrySlabPool.Free(it->Slab);
            }
            if (it->DedicatedMemory != nullptr) {
                ReleaseMemBlock(it->DedicatedMemory);
                mDedicatedGeometryBytes -= std::min<uint64_t>(mDedicatedGeometryBytes, it->DedicatedBytes);
            }
        } else {
            *keep++ = *it;
        }
    }
    mRetiredGeometry.erase(keep, mRetiredGeometry.end());
}

void PicaResources::BeginFrame(uint64_t frame, uint64_t recentGpuBusyNs) {
    mFrame = frame;
    mToppedUpWarmSlabThisFrame = TopUpOneWarmSlab();
    PollAsyncSlabPrewarms();
    PollStripStagingRing();
    mLastVertexUniforms.ClearExternalPointers();
    mLastStreamedVertexUniforms.Invalidate();
    mLastFragmentUniforms.ClearExternalPointers();
    mLastFloatLutFogHashValid = false;
    mLastFloatLutFogPtr = nullptr;
    if (mOptionalUploadDeferredThisFrame) {
        ++mConsecutiveOptionalDeferFrames;
    } else {
        mConsecutiveOptionalDeferFrames = 0U;
    }
    mOptionalUploadDeferredThisFrame = false;
    PublishPendingReplacementUploads();
    mHadPicaDrawThisFrame = false;
    mAnyPackPendingThisFrame = false;
    mReplacementUploadDeferredThisFrame = false;
    mPreUploadCheckedThisFrame = false;
    mReplacementBytesThisFrame = 0U;
    mUpscaleBytesThisFrame = 0U;
    mReplacementUploadNsThisFrame = 0U;
    mSyncPackWaitUsedNsThisFrame = 0U;
    mNativeTexCreateNsThisFrame = 0U;
    mGeometryUploadBytesThisFrame = 0U;
    mPackResolvesThisFrame = 0U;
    mFrameUseNewCaches = PicaAbCycle::UseNewCaches();
    mFrameUiUpscaleActive = UiUpscaleActive();
    const bool gpuScaleForceWanted =
        mGpuScaleForceConfigPresent ? mGpuScaleForceConfigValue : GpuScaleForceWorldTextures();
    const bool gpuScaleForceLarge2dWanted =
        mGpuScaleForceLarge2dConfigPresent ? mGpuScaleForceLarge2dConfigValue : GpuScaleForceLargeUnreplaced2d();
    mFrameGpuScaleForceActive = mGpuScaleForceShadersReady && gpuScaleForceWanted;
    mFrameGpuScaleForceLarge2dActive = mGpuScaleForceShadersReady && gpuScaleForceLarge2dWanted;
    auto& packRuntime = ::Sm3dl::Renderer::AzaharTexturePackRuntime::Instance();
    const bool hiddenTransitionSync = ShouldResetPackMissQuarantineForTransition(
        packRuntime.SceneTransitionUploadBoost(), packRuntime.TransitionCurtainDrainActive());
    const bool scaleForceBlackoutBudget = ShouldUseScaleForceBlackoutBudget(
        Deko3dOpaqueBlackoutActive(), packRuntime.TransitionCurtainDrainActive());
    mScaleForceBudget.BeginFrame(mDocked, scaleForceBlackoutBudget, recentGpuBusyNs);
    SetGpuScaleForceDynamicDirtyActive(mFrameGpuScaleForceActive);
    mFrameWorldUpscaleActive =
        mFrameUiUpscaleActive && UpscaleUnmipmappedWorldTextures() && !mFrameGpuScaleForceActive;
    mDrsLodBiasQuarters = 0;
    const bool packActive = TexturePackActive();
    mFrameTexturePackActive = packActive;
    SetTexturePackActiveNow(packActive);
    const auto& ctHooks = ::Sm3dl::Renderer::GetTextureColorTransformHooks();
    const bool packBlocksEtc2Predecode =
        packActive &&
        (!packRuntime.IsIndexReady() ||
         (packRuntime.HasIndexedTextures() &&
          (mDumpTextures || !packRuntime.PackUsesNewHash() || packRuntime.PackHasLegacyTextures())));
    SetHardwareEtc2PredecodeBypassActive(ShouldEnableHardwareEtc2Predecode(
        Sm3dl::PicaDeko3dEtc2Enabled(), packBlocksEtc2Predecode, ctHooks.Active(),
        ctHooks.NeedsLegacyHash, mFrameUiUpscaleActive, mFrameGpuScaleForceActive));
    RefreshSubTileRuleIndex();
    if (packActive != mLastTexturePackActive) {
        mLastTexturePackActive = packActive;
        mPackMissQuarantine.Reset();
        InvalidateTextureL1();
        if (packActive) {
            EnsureTexturePackConfigured();
            for (auto& [key, tex] : mTextures) {
                if (!key.IsReplacement && tex.ImageSlot != kFallbackColorImage) {
                    tex.PackPending = true;
                    tex.PackNeedsResolve = true;
                }
            }
        } else {
            for (auto it = mTextures.begin(); it != mTextures.end();) {
                if (it->first.IsReplacement) {
                    mTextureBytes -= std::min(mTextureBytes, it->second.Bytes);
                    RetireImage(it->second, std::min(it->second.LastUsedFrame, mFrame));
                    it = mTextures.erase(it);
                    AccountTextureRetirement(mStats, PicaTextureRetirementReason::PackToggleOff);
                } else {
                    it->second.PackPending = false;
                    it->second.PackNeedsResolve = false;
                    ++it;
                }
            }
            ClearPendingStripUploads(/*retireForGpu=*/true);
            ClearPreUploadedReplacements(/*retireForGpu=*/true);
            for (auto it = mScaleForceStatic.begin(); it != mScaleForceStatic.end();) {
                if (it->first.PackSourceId != 0U) {
                    mScaleForceStaticBytes -= std::min(mScaleForceStaticBytes, it->second.Bytes);
                    RetireScaleForceTarget(it->second, std::min(it->second.LastUsedFrame, mFrame));
                    it = mScaleForceStatic.erase(it);
                } else {
                    ++it;
                }
            }
            ClearSubTilePackImages(/*retireForGpu=*/true);
            for (size_t i = 0U; i < kPicaScaleForceDynamicMaxSlots; ++i) {
                if (mScaleForceDynamicPool.Slot(i).Allocated &&
                    (mScaleForceDynamicPool.Slot(i).LastPackSourceId != 0U ||
                     mScaleForceDynamicSources[i].LastSubTileHadMatches)) {
                    mScaleForceDynamicSlots[i].Rendered = false;
                    mScaleForceDynamicSlots[i].BandCount = 0U;
                    mScaleForceDynamicSlots[i].NextBand = 0U;
                    mScaleForceDynamicSlots[i].LastBandFrame = ~0ULL;
                    mScaleForceDynamicSources[i].LastRawValid = false;
                    mScaleForceDynamicSources[i].PendingSubTilePackRetry = false;
                    mScaleForceDynamicSources[i].LastSubTileHadMatches = false;
                    mScaleForceDynamicSources[i].ProgressiveRefresh.Reset();
                    mScaleForceDynamicSources[i].DeferredDirtyXbrzSrcRects.clear();
                    mScaleForceDynamicPool.InvalidateSlotContent(i);
                }
            }
            mStats.ScaleForceStaticEntries = mScaleForceStatic.size();
            mStats.ScaleForceBytes = mScaleForceDynamicBytes + mScaleForceDynamicSourceBytes +
                                     mScaleForceStaticBytes + mSubTilePackImageBytes;
            mStats.TextureBytes = mTextureBytes;
        }
        Log("resources: HD texture packs toggled %s at frame %llu", packActive ? "on" : "off",
            static_cast<unsigned long long>(frame));
    }
    if (hiddenTransitionSync && !mLastSceneTransitionSync) {
        mPackMissQuarantine.Reset();
    }
    mLastSceneTransitionSync = hiddenTransitionSync;
    const uint8_t downscaleShift = TexturePackDownscaleShift();
    if (packActive && downscaleShift != mLastTexturePackDownscaleShift) {
        mLastTexturePackDownscaleShift = downscaleShift;
        mPackMissQuarantine.Reset();
        packRuntime.SetDownscaleShift(downscaleShift);
        if (packRuntime.IsIndexReady() && mLastTexturePackGeneration != 0U) {
            mLastTexturePackGeneration = packRuntime.PackGeneration();
        }
        InvalidateTextureL1();
        ClearPendingStripUploads(/*retireForGpu=*/true);
        ClearPreUploadedReplacements(/*retireForGpu=*/true);
        ClearSubTilePackImages(/*retireForGpu=*/true);
        for (auto& [key, tex] : mTextures) {
            if (tex.ImageSlot != kFallbackColorImage) {
                ReleaseReplacementGpuResident(tex);
                tex.PackPending = true;
                tex.PackNeedsResolve = true;
            }
        }
        Log("resources: HD texture pack scale shift changed to %u at frame %llu",
            static_cast<unsigned>(downscaleShift), static_cast<unsigned long long>(frame));
    }
    if (packActive && packRuntime.IsIndexReady()) {
        const uint64_t packGen = packRuntime.PackGeneration();
        if (mLastTexturePackGeneration != 0U && packGen != mLastTexturePackGeneration) {
            mPackMissQuarantine.Reset();
            InvalidateTextureL1();
            ClearPendingStripUploads(/*retireForGpu=*/true);
            ClearPreUploadedReplacements(/*retireForGpu=*/true);
            ClearSubTilePackImages(/*retireForGpu=*/true);
            // Keep existing replacement GPU images bound while the newly selected
            // pack resolves/decodes asynchronously so switching from Pack A to
            // Pack B transitions directly without flashing base textures first.
            for (auto& [key, tex] : mTextures) {
                if (tex.ImageSlot != kFallbackColorImage) {
                    ReleaseReplacementGpuResident(tex);
                    tex.PackPending = true;
                    tex.PackNeedsResolve = true;
                }
            }
            Log("resources: HD texture packs reloaded (gen %llu) at frame %llu, %llu unchanged images kept so far",
                static_cast<unsigned long long>(packGen), static_cast<unsigned long long>(frame),
                static_cast<unsigned long long>(mStats.TexturePackUnchangedKeeps));
        }
        mLastTexturePackGeneration = packGen;
    }
    const auto& ct = ::Sm3dl::Renderer::GetTextureColorTransformHooks();
    if (ct.Active()) {
        const uint64_t rev = ct.Revision();
        if (rev != mLastColorTransformRevision) {
            mLastColorTransformRevision = rev;
            InvalidateTextureL1();
            ClearPendingStripUploads(/*retireForGpu=*/true);
            ClearPreUploadedReplacements(/*retireForGpu=*/true);
            size_t evicted = 0U;
            for (auto it = mTextures.begin(); it != mTextures.end();) {
                if (it->second.ColorTransformMatched) {
                    mTextureBytes -= std::min(mTextureBytes, it->second.Bytes);
                    RetireImage(it->second, std::min(it->second.LastUsedFrame, mFrame));
                    if (!it->first.IsReplacement && !it->first.IsUpscaled && it->first.Levels != 0U) {
                        Sm3dl::SharedPicaPredecodeCache().Forget(
                            {it->first.ContentHash, it->first.Width, it->first.Height, it->first.Format,
                             it->first.Levels});
                    }
                    it = mTextures.erase(it);
                    AccountTextureRetirement(mStats, PicaTextureRetirementReason::ColorTransformReload);
                    ++evicted;
                } else {
                    ++it;
                }
            }
            for (auto it = mScaleForceStatic.begin(); it != mScaleForceStatic.end();) {
                if (it->second.ColorTransformMatched) {
                    mScaleForceStaticBytes -= std::min(mScaleForceStaticBytes, it->second.Bytes);
                    RetireScaleForceTarget(it->second, std::min(it->second.LastUsedFrame, mFrame));
                    it = mScaleForceStatic.erase(it);
                } else {
                    ++it;
                }
            }
            for (size_t i = 0U; i < kPicaScaleForceDynamicMaxSlots; ++i) {
                if (mScaleForceDynamicPool.Slot(i).Allocated && mScaleForceDynamicSlots[i].ColorTransformMatched) {
                    mScaleForceDynamicSlots[i].Rendered = false;
                    mScaleForceDynamicSlots[i].BandCount = 0U;
                    mScaleForceDynamicSlots[i].NextBand = 0U;
                    mScaleForceDynamicSlots[i].LastBandFrame = ~0ULL;
                    mScaleForceDynamicSources[i].LastRawValid = false;
                    mScaleForceDynamicSources[i].ProgressiveRefresh.Reset();
                    mScaleForceDynamicSources[i].DeferredDirtyXbrzSrcRects.clear();
                    mScaleForceDynamicPool.InvalidateSlotContent(i);
                }
            }
            mStats.ScaleForceStaticEntries = mScaleForceStatic.size();
            mStats.ScaleForceBytes = mScaleForceDynamicBytes + mScaleForceDynamicSourceBytes +
                                     mScaleForceStaticBytes + mSubTilePackImageBytes;
            mStats.TextureBytes = mTextureBytes;
            if (evicted != 0U) {
                Log("resources: colour transform revision %llu evicted %zu textures at frame %llu",
                    static_cast<unsigned long long>(rev), evicted, static_cast<unsigned long long>(frame));
            }
        }
    }
    if (!mPreUploadedReplacements.empty() || !mPendingStripUploads.empty()) {
        PruneStaleScenePreUploadedReplacements(packRuntime.CurrentScenePrewarmEpoch());
    }
    if (!mPreUploadedReplacements.empty()) {
        constexpr uint64_t kPreUploadExpireFrames = 3600U;
        for (auto it = mPreUploadedReplacements.begin(); it != mPreUploadedReplacements.end();) {
            if (mFrame > it->second.Tex.LastUsedFrame + kPreUploadExpireFrames) {
                mTextureBytes -= std::min(mTextureBytes, it->second.Tex.Bytes);
                RetireImage(it->second.Tex, std::min(it->second.Tex.LastUsedFrame, mFrame));
                it = mPreUploadedReplacements.erase(it);
                mStats.TextureBytes = mTextureBytes;
            } else {
                ++it;
            }
        }
    }
    CollectRetiredGeometry(frame);
    CollectRetiredImages(frame);
    if (!mFallbacksUploaded) {
        // Fallback contents: white RGBA8, empty Shadow2D R32UI, and identity (1.0h, 0.0h) RG16F LUT.
        const StreamSpan staging = mDevice->Stream(3U * kStagingAlignment, kStagingAlignment);
        if (staging.Cpu != nullptr) {
            const uint32_t white = 0xFFFFFFFFU;
            const uint32_t identityFloatLut = kPicaFloatLutIdentityTexel;
            std::memcpy(staging.Cpu, &white, sizeof(white));
            std::memcpy(static_cast<uint8_t*>(staging.Cpu) + kStagingAlignment, &white, sizeof(white));
            std::memcpy(static_cast<uint8_t*>(staging.Cpu) + 2U * kStagingAlignment, &identityFloatLut,
                        sizeof(identityFloatLut));
            Texture color;
            color.Image = mFallbackColor;
            UploadLevel(color, 0U, 1U, 1U, staging.Gpu);
            Texture integer;
            integer.Image = mFallbackInteger;
            UploadLevel(integer, 0U, 1U, 1U, staging.Gpu + kStagingAlignment);
            Texture floatLut;
            floatLut.Image = mFallbackFloatLut;
            UploadLevel(floatLut, 0U, 1U, 1U, staging.Gpu + 2U * kStagingAlignment);
            mFallbacksUploaded = true;
        }
    }
    DkCmdBuf cmd = mDevice->Cmd();
    dkCmdBufBindImageDescriptorSet(cmd, mImageDescriptorsGpu, kMaxImages);
    dkCmdBufBindSamplerDescriptorSet(cmd, mSamplerDescriptorsGpu, kMaxSamplers);
    mBeginFrameInvalidate = true;
    if (mTextureBytes > mBudgetBytes || (mLutBytes + mFloatLutBytes) > (8ULL << 20) ||
        mScaleForceStaticBytes > kPicaScaleForceStaticBudgetBytes ||
        mScaleForceStatic.size() > kPicaScaleForceStaticMaxEntries || (frame % 30U) == 0U) {
        Evict();
    }
    if (!mPendingStripUploads.empty() && mFrameTexturePackActive) {
        const bool curtainOpaque = Deko3dOpaqueBlackoutActive() || packRuntime.TransitionCurtainDrainActive();
        const bool stripBoosted = TexturePackLivePreviewBoost() || curtainOpaque || hiddenTransitionSync;
        const uint64_t stripBudgetNs =
            curtainOpaque ? kPicaStripFrameCurtainBudgetNs
                          : (stripBoosted ? kPicaStripFrameBoostBudgetNs : kPicaStripFrameBudgetNs);
        const uint32_t stripMaxLarge =
            curtainOpaque ? kPicaStripMaxLargeStripsCurtain
                          : (stripBoosted ? kPicaStripMaxLargeStripsBoost : kPicaStripMaxLargeStripsPerFrame);
        AdvancePendingStripUploads(stripBudgetNs, stripMaxLarge, /*allowBootEntries=*/true,
                                   /*boosted=*/stripBoosted);
    }
    // Pre-pass dynamic ScaleForce hoist: advance one active progressive band
    // (or pending HD sub-tile pack retry) at Frame Start so EnsureFrame() runs
    // it BEFORE the first 3D draw binds/opens the 2x MSAA CBC render target.
    if (mFrameGpuScaleForceActive && mPendingScaleForceJobs.empty()) {
        RefreshSubTileRuleIndex();
        const uint64_t packGen =
            mFrameTexturePackActive ? ::Sm3dl::Renderer::AzaharTexturePackRuntime::Instance().PackGeneration() : 0U;
        // Invalidate texture L1 entries pointing to any active progressive
        // dynamic slot so Draw 0 of this frame always checks live state while
        // subsequent draws on the same frame still hit L1 cleanly.
        for (size_t slotIdx = 0U; slotIdx < kPicaScaleForceDynamicMaxSlots; ++slotIdx) {
            if (mScaleForceDynamicSources[slotIdx].ProgressiveRefresh.Active() ||
                !mScaleForceDynamicSources[slotIdx].DeferredDirtyXbrzSrcRects.empty()) {
                InvalidateTextureL1ForExtraFrame(mScaleForceDynamicPool.MutableLastUsedFrame(slotIdx));
            }
        }
        for (size_t slotIdx = 0U; slotIdx < kPicaScaleForceDynamicMaxSlots; ++slotIdx) {
            const PicaScaleForceDynamicSlotMeta& meta = mScaleForceDynamicPool.Slot(slotIdx);
            ScaleForceTarget& slot = mScaleForceDynamicSlots[slotIdx];
            ScaleForceDynamicSource& src = mScaleForceDynamicSources[slotIdx];
            const uint64_t lastUsed = std::max(slot.LastUsedFrame, meta.LastUsedFrame);
            if (!meta.Allocated || !meta.Rendered || !slot.Allocation.Valid() || !slot.Rendered ||
                !src.Allocation.Valid() || !src.LastRawValid || src.LastRawBytes.empty() ||
                frame > lastUsed + 1U || src.Width == 0U || src.Height == 0U ||
                slot.DstWidth == 0U || slot.DstHeight == 0U ||
                (slot.DstWidth % src.Width) != 0U || (slot.DstHeight % src.Height) != 0U ||
                meta.Key.NativeFormat != src.Format ||
                src.LastRawBytes.size() != DirtyTileBaseLevelBytes(src.Format, src.Width, src.Height) ||
                meta.DstWidth != slot.DstWidth || meta.DstHeight != slot.DstHeight ||
                meta.MipLevels != slot.MipLevels ||
                src.LastSubTilePackGeneration != packGen ||
                src.LastSubTileRuleRevision != mSubTileRuleRevision) {
                continue;
            }
            const uint32_t scale = slot.DstWidth / src.Width;
            if (scale == 0U || (slot.DstHeight / src.Height) != scale) {
                continue;
            }
            const uint32_t desiredScale = ResolveGpuScaleForceFactor(
                src.Width, src.Height, mDocked, mGpuScaleForceScaleOverride, /*dirtyTileEligible=*/true);
            if (scale != desiredScale) {
                continue;
            }
            const PicaSamplerKey srcSamplerKey = MakeScaleForceSourceSamplerKeyFromWrapFlags(meta.LastWrapFlags);
            const bool wrapRepeatS = srcSamplerKey.WrapS != PicaWrap::ClampToEdge;
            const bool wrapRepeatT = srcSamplerKey.WrapT != PicaWrap::ClampToEdge;
            const std::span<const uint8_t> rawSpan(src.LastRawBytes);
            if (src.ProgressiveRefresh.SeedPending() &&
                src.ProgressiveRefresh.ScaleFactor == scale &&
                src.ProgressiveRefresh.SrcWidth == src.Width &&
                src.ProgressiveRefresh.SrcHeight == src.Height &&
                src.ProgressiveRefresh.CanAdvanceSeedOnFrame(frame) &&
                mScaleForceBudget.MaxPasses() > 0U &&
                mScaleForceBudget.UsedPasses() == 0U && mScaleForceBudget.UsedPixels() == 0U) {
                ProgressiveSeedStrip strip{};
                if (src.ProgressiveRefresh.AdvanceSeedStrip(frame, strip)) {
                    InvalidateTextureL1ForExtraFrame(mScaleForceDynamicPool.MutableLastUsedFrame(slotIdx));
                    PendingScaleForceJob job{};
                    job.SrcImageSlot = src.ImageSlot;
                    job.SrcSamplerSlot = SamplerSlot(srcSamplerKey);
                    job.SrcWidth = src.Width;
                    job.SrcHeight = src.Height;
                    job.DstWidth = slot.DstWidth;
                    job.DstHeight = slot.DstHeight;
                    job.MipLevels = slot.MipLevels;
                    job.IsDynamicSlot = true;
                    job.SkipUpscale = true;
                    job.SeedBlitFromDynamicSource = true;
                    job.DynamicSlotIndex = slotIdx;
                    job.SeedSrcRect = strip.SrcRect;
                    job.SeedDstRect = strip.DstRect;
                    const uint64_t stripPx = strip.DstRect.Area();
                    mScaleForceBudget.RecordProgressiveDynamicPixels(std::max<uint64_t>(
                        mScaleForceBudget.MaxPixels(),
                        stripPx + ComputePicaScaleForceAreaMipPixels(stripPx, slot.MipLevels)));
                    mPendingScaleForceJobs.push_back(std::move(job));
                    ++mStats.ScaleForceIncrementalPasses;
                    break;
                }
            } else if (src.ProgressiveRefresh.Active() &&
                src.ProgressiveRefresh.ScaleFactor == scale &&
                src.ProgressiveRefresh.SrcWidth == src.Width &&
                src.ProgressiveRefresh.SrcHeight == src.Height &&
                src.ProgressiveRefresh.CanAdvanceOnFrame(frame) &&
                !(src.LastDirtyFrame != ~0ULL && frame <= src.LastDirtyFrame + 1U) &&
                CanAdvanceProgressiveScaleForceBand(
                    mScaleForceBudget, /*dirtyPixels=*/0U,
                    src.ProgressiveRefresh.NextBandDstPixels(
                        ComputeProgressiveBandMaxPixelsForFrame(mScaleForceBudget, /*dirtyPixels=*/0U,
                                                                slot.MipLevels)))) {
                const uint64_t maxBandPx = ComputeProgressiveBandMaxPixelsForFrame(
                    mScaleForceBudget, /*dirtyPixels=*/0U, slot.MipLevels);
                // Skip up to 4 consecutive all-zero empty chunks without
                // queueing a GPU job or barrier (linear seed already matches).
                bool queuedBandJob = false;
                for (uint32_t emptySkip = 0U; emptySkip < 4U && src.ProgressiveRefresh.Active(); ++emptySkip) {
                    ProgressiveAtlasBand band{};
                    if (!src.ProgressiveRefresh.AdvanceBand(frame, band, /*allowSameFrame=*/emptySkip > 0U,
                                                            maxBandPx)) {
                        break;
                    }
                    std::vector<PendingSubTileBlit> blits;
                    bool anyPending = false;
                    bool anyMatched = false;
                    const std::array<DirtyAtlasRect, 1U> bandSpan{band.SrcRect};
                    CollectSubTileBlits(src.Width, src.Height, src.Format, scale, slot.DstWidth, slot.DstHeight,
                                        rawSpan, bandSpan, blits, anyPending, anyMatched,
                                        /*clipToTouchedRects=*/true);
                    src.PendingSubTilePackRetry = src.PendingSubTilePackRetry || anyPending;
                    if (anyMatched) {
                        src.LastSubTileHadMatches = true;
                    }
                    std::vector<DirtyAtlasRect> coveredSrcRects;
                    CollectCoveredSubTileSourceRects(blits, scale, coveredSrcRects);
                    std::vector<DirtyAtlasRect> uncoveredBandRects;
                    SubtractCoveredSourceRects(bandSpan, coveredSrcRects, uncoveredBandRects);
                    std::vector<DirtyAtlasRect> trimmedBandSrcRects;
                    BuildNonZeroProgressiveBandSourceRects(src.Format, src.Width, src.Height, rawSpan,
                                                           uncoveredBandRects, trimmedBandSrcRects, wrapRepeatS,
                                                           wrapRepeatT);
                    if (trimmedBandSrcRects.empty() && blits.empty()) {
                        continue;
                    }
                    InvalidateTextureL1ForExtraFrame(mScaleForceDynamicPool.MutableLastUsedFrame(slotIdx));
                    PendingScaleForceJob job{};
                    job.SrcImageSlot = src.ImageSlot;
                    job.SrcSamplerSlot = SamplerSlot(srcSamplerKey);
                    job.SrcWidth = src.Width;
                    job.SrcHeight = src.Height;
                    job.DstWidth = slot.DstWidth;
                    job.DstHeight = slot.DstHeight;
                    job.MipLevels = slot.MipLevels;
                    job.IsDynamicSlot = true;
                    job.DynamicSlotIndex = slotIdx;
                    if (trimmedBandSrcRects.empty()) {
                        job.SkipUpscale = true;
                    } else {
                        uint64_t bandArea = 0U;
                        job.ScissorRects.reserve(trimmedBandSrcRects.size());
                        for (const DirtyAtlasRect& ur : trimmedBandSrcRects) {
                            const DirtyAtlasRect dstR{ur.X * scale, ur.Y * scale, ur.W * scale, ur.H * scale};
                            bandArea += dstR.Area();
                            job.ScissorRects.push_back(dstR);
                        }
                        mScaleForceBudget.RecordProgressiveDynamicPixels(
                            bandArea + ComputePicaScaleForceAreaMipPixels(bandArea, slot.MipLevels));
                        ++mStats.ScaleForcePassesQueued;
                    }
                    job.SubTileBlits = std::move(blits);
                    mPendingScaleForceJobs.push_back(std::move(job));
                    ++mStats.ScaleForceIncrementalPasses;
                    queuedBandJob = true;
                    break;
                }
                if (queuedBandJob) {
                    break;
                }
            } else if (!src.ProgressiveRefresh.SeedPending() &&
                       !src.DeferredDirtyXbrzSrcRects.empty() &&
                       !(src.LastDirtyFrame != ~0ULL && frame <= src.LastDirtyFrame + 1U)) {
                const uint64_t maxDeferredPx =
                    ComputeDynamicDirtyXbrzBudgetPixels(mScaleForceBudget, slot.MipLevels);
                if (maxDeferredPx > 0U) {
                    std::vector<DirtyAtlasRect> immediateSrc;
                    std::vector<DirtyAtlasRect> remainingSrc;
                    PartitionDynamicDirtyXbrzRects(src.DeferredDirtyXbrzSrcRects, scale, maxDeferredPx,
                                                   immediateSrc, remainingSrc, kDirtyAtlasHaloTexels);
                    if (!immediateSrc.empty()) {
                        src.DeferredDirtyXbrzSrcRects = std::move(remainingSrc);
                        std::vector<DirtyAtlasRect> haloSubTileRects;
                        std::vector<DirtyAtlasRect> scissorRects;
                        BuildHaloAndScissorRects(immediateSrc, src.Width, src.Height, scale, wrapRepeatS,
                                                 wrapRepeatT, haloSubTileRects, scissorRects);
                        std::vector<PendingSubTileBlit> blits;
                        bool anyPending = false;
                        bool anyMatched = false;
                        CollectSubTileBlits(src.Width, src.Height, src.Format, scale, slot.DstWidth,
                                            slot.DstHeight, rawSpan, haloSubTileRects, blits, anyPending,
                                            anyMatched, /*clipToTouchedRects=*/true,
                                            /*appendToOutBlits=*/true);
                        src.PendingSubTilePackRetry = src.PendingSubTilePackRetry || anyPending;
                        if (anyMatched) {
                            src.LastSubTileHadMatches = true;
                        }
                        uint64_t area = 0U;
                        for (const DirtyAtlasRect& r : scissorRects) {
                            area += r.Area();
                        }
                        InvalidateTextureL1ForExtraFrame(mScaleForceDynamicPool.MutableLastUsedFrame(slotIdx));
                        PendingScaleForceJob job{};
                        job.SrcImageSlot = src.ImageSlot;
                        job.SrcSamplerSlot = SamplerSlot(srcSamplerKey);
                        job.SrcWidth = src.Width;
                        job.SrcHeight = src.Height;
                        job.DstWidth = slot.DstWidth;
                        job.DstHeight = slot.DstHeight;
                        job.MipLevels = slot.MipLevels;
                        job.IsDynamicSlot = true;
                        job.DynamicSlotIndex = slotIdx;
                        mScaleForceBudget.RecordPixels(
                            area + ComputePicaScaleForceAreaMipPixels(area, slot.MipLevels));
                        job.ScissorRects = std::move(scissorRects);
                        job.SubTileBlits = std::move(blits);
                        mPendingScaleForceJobs.push_back(std::move(job));
                        ++mStats.ScaleForcePassesQueued;
                        ++mStats.ScaleForceIncrementalPasses;
                        break;
                    }
                }
            } else if (!src.ProgressiveRefresh.Active() && src.PendingSubTilePackRetry && mFrameTexturePackActive) {
                std::vector<PendingSubTileBlit> blits;
                bool anyPending = false;
                bool anyMatched = false;
                const std::array<DirtyAtlasRect, 1U> fullSpan{{0U, 0U, src.Width, src.Height}};
                CollectSubTileBlits(src.Width, src.Height, src.Format, scale, slot.DstWidth, slot.DstHeight,
                                    rawSpan, fullSpan, blits, anyPending, anyMatched);
                src.PendingSubTilePackRetry = anyPending;
                src.LastSubTileHadMatches = anyMatched;
                if (!blits.empty()) {
                    InvalidateTextureL1ForExtraFrame(mScaleForceDynamicPool.MutableLastUsedFrame(slotIdx));
                    PendingScaleForceJob blitJob{};
                    blitJob.SrcImageSlot = src.ImageSlot;
                    blitJob.SrcSamplerSlot = SamplerSlot(srcSamplerKey);
                    blitJob.SrcWidth = src.Width;
                    blitJob.SrcHeight = src.Height;
                    blitJob.DstWidth = slot.DstWidth;
                    blitJob.DstHeight = slot.DstHeight;
                    blitJob.MipLevels = slot.MipLevels;
                    blitJob.IsDynamicSlot = true;
                    blitJob.SkipUpscale = true;
                    blitJob.DynamicSlotIndex = slotIdx;
                    blitJob.SubTileBlits = std::move(blits);
                    mPendingScaleForceJobs.push_back(std::move(blitJob));
                    break;
                }
            }
        }
    }
}

void PicaResources::Evict() {
    // Keep decoded images resident while both VRAM usage is within mBudgetBytes
    // and fewer than three quarters of the image descriptors are taken: a
    // 5-minute idle timeout evicted map/level textures while only 20-36 MiB of
    // 96 MiB were used, causing 25 ms decode stalls when returning to the map
    // (run9 frame 69629). Above mBudgetBytes the least recently used images go
    // first; above 3/4 of the descriptor slots the 30 s idle trim returns.
    PicaGlResidency::Policy policy{mBudgetBytes};
    const size_t totalLutEntries = mLuts.size() + mFloatLuts.size();
    if (mTextures.size() + totalLutEntries < (kMaxImages / 4U) * 3U) {
        policy.MaxIdleFrames = std::numeric_limits<uint64_t>::max();
    }
    // Whatever the bytes and idle times: keep 1/8 of the image descriptors
    // free for targets, displays and copies (textures changing every frame
    // could otherwise take all 4096 and every new one would draw white).
    // Console runs peaked at 1198 textures, so this only acts on runaway growth.
    constexpr uint64_t kTextureSlotCap = (kMaxImages / 8U) * 7U;
    policy.MaxEntries = kTextureSlotCap > totalLutEntries ? kTextureSlotCap - totalLutEntries : 0U;
    const bool needsTextureEvictionCheck =
        mTextureBytes > policy.BudgetBytes ||
        mTextures.size() > policy.MaxEntries ||
        policy.MaxIdleFrames != std::numeric_limits<uint64_t>::max();
    if (needsTextureEvictionCheck) {
        PicaGlResidency::CollectEvictions(mTextures, mFrame, mTextureBytes, policy, mTextureEvictions);
    } else {
        mTextureEvictions.clear();
    }
    if (!mTextureEvictions.empty()) {
        InvalidateTextureL1();
    }
    for (const auto& key : mTextureEvictions) {
        const auto found = mTextures.find(key);
        if (found == mTextures.end()) {
            continue;
        }
        mTextureBytes -= std::min(mTextureBytes, found->second.Bytes);
        RetireImage(found->second, std::min(found->second.LastUsedFrame, mFrame));
        mTextures.erase(found);
        AccountTextureRetirement(mStats, PicaTextureRetirementReason::BudgetEviction);
        if (!key.IsReplacement && key.Levels != 0U) {
            Sm3dl::SharedPicaPredecodeCache().Forget(
                {key.ContentHash, key.Width, key.Height, key.Format, key.Levels});
        }
    }
    PicaGlResidency::Policy lutPolicy;
    lutPolicy.BudgetBytes = 8ULL << 20;
    PicaGlResidency::CollectEvictions(mLuts, mFrame, mLutBytes, lutPolicy, mLutEvictions);
    if (!mLutEvictions.empty()) {
        InvalidateLutL1();
    }
    for (const uint64_t key : mLutEvictions) {
        const auto found = mLuts.find(key);
        if (found == mLuts.end()) {
            continue;
        }
        mLutBytes -= std::min(mLutBytes, found->second.Bytes);
        RetireImage(found->second, std::min(found->second.LastUsedFrame, mFrame));
        mLuts.erase(found);
    }
    PicaGlResidency::CollectEvictions(mFloatLuts, mFrame, mFloatLutBytes, lutPolicy, mFloatLutEvictions);
    if (!mFloatLutEvictions.empty()) {
        mLastFloatLutValid = false;
        mLastFloatLutEntry = nullptr;
    }
    for (const uint64_t key : mFloatLutEvictions) {
        const auto found = mFloatLuts.find(key);
        if (found == mFloatLuts.end()) {
            continue;
        }
        mFloatLutBytes -= std::min(mFloatLutBytes, found->second.Bytes);
        RetireImage(found->second, std::min(found->second.LastUsedFrame, mFrame));
        mFloatLuts.erase(found);
    }
    EvictScaleForceStatic();
    CollectRetiredImages(mFrame);
    // Bound long-session GPU geometry residency (128 MiB soft cap on full
    // Title Override sessions with 5 warm slabs, 64 MiB in applet mode; only
    // evicting entries idle for >= 120 frames so active scene meshes never thrash).
    const uint64_t geometryLiveBudgetBytes = (mWarmGeometrySlabs >= 5U ? 128ULL : 64ULL) << 20;
    if (GeometryBufferBytes() > geometryLiveBudgetBytes) {
        if (mGeometryRegistry.EvictOldest(256U, mFrame, 120U) != 0U) {
            for (const uint64_t evictedId : mGeometryRegistry.TakeEvictedIdentities()) {
                if (const auto it = mGeometryGpu.find(evictedId); it != mGeometryGpu.end()) {
                    InvalidateGeometryL1Entry(evictedId);
                    ++mDepthPrepassGeoEpoch;
                    RetireGeometryEntry(it->second);
                    mGeometryGpu.erase(it);
                }
            }
            CollectRetiredGeometry(mFrame);
        }
    }
    // Reclaim completely empty image/geometry slabs after idle hysteresis while
    // keeping the warm reserve, recycling into ready prewarm pools first (0
    // kernel ioctls) and capping actual async destroys to <= 1 slab per frame
    // so Evict never bursts dkMemBlockDestroy against gMemBlockMutex.
    constexpr uint64_t kSlabReclaimIdleFrames = 180U;
    uint32_t slabDestroysThisFrame = 0U;
    const auto reclaimTier = [&](uint8_t tier, std::vector<DkMemBlock>& slabs,
                                 std::vector<uint64_t>& emptySince, SlabPool& pool,
                                 size_t warmReserve, uint64_t idleFrames,
                                 std::vector<DkMemBlock>& readyPool, size_t targetReady,
                                 uint64_t& prewarmToken) {
        for (uint32_t i = 0U; i < slabs.size(); ++i) {
            if (slabs[i] == nullptr) {
                continue;
            }
            if (!pool.IsSlabEmpty(i)) {
                emptySince[i] = ~0ULL;
                continue;
            }
            if (emptySince[i] == ~0ULL) {
                emptySince[i] = mFrame;
                continue;
            }
            bool inRetired = false;
            for (const RetiredImage& retired : mRetiredImages) {
                if (retired.Allocation.PoolTier == tier && retired.Allocation.Slab.Valid() &&
                    retired.Allocation.Slab.SlabIndex == i) {
                    inRetired = true;
                    break;
                }
            }
            const auto action = PlanPicaIdleSlabReclaim(
                pool.ActiveSlabCount(), warmReserve, mFrame, emptySince[i], idleFrames,
                inRetired, readyPool.size(), targetReady, slabDestroysThisFrame);
            if (action == PicaIdleSlabReclaimAction::Keep) {
                continue;
            }
            if (pool.ReclaimEmptySlab(i)) {
                if (action == PicaIdleSlabReclaimAction::RecycleReady) {
                    readyPool.push_back(slabs[i]);
                    if (readyPool.size() >= targetReady && prewarmToken != 0U && mDevice != nullptr) {
                        mDevice->AbandonBlockAsync(prewarmToken);
                        prewarmToken = 0U;
                    }
                } else {
                    ReleaseMemBlock(slabs[i]);
                    ++slabDestroysThisFrame;
                }
                slabs[i] = nullptr;
                emptySince[i] = ~0ULL;
            }
        }
    };
    const size_t targetSmallReady = EffectiveTargetReadySmallSlabs();
    const size_t targetHugeReady = EffectiveTargetReadyHugeSlabs();
    reclaimTier(0U, mImageSlabs, mImageSlabEmptySince, mImageSlabPool, mWarmImageSlabs, kSlabReclaimIdleFrames,
                mReadySmallImageSlabs, targetSmallReady, mSmallSlabPrewarmToken);
    reclaimTier(1U, mLargeImageSlabs, mLargeImageSlabEmptySince, mLargeImageSlabPool, mWarmLargeImageSlabs,
                kSlabReclaimIdleFrames, mReadySmallImageSlabs, targetSmallReady, mSmallSlabPrewarmToken);
    reclaimTier(2U, mHugeImageSlabs, mHugeImageSlabEmptySince, mHugeImageSlabPool, mWarmHugeImageSlabs,
                kSlabReclaimIdleFrames, mReadyHugeImageSlabs, targetHugeReady, mHugeSlabPrewarmToken);
    for (uint32_t i = 0U; i < mGeometrySlabs.size(); ++i) {
        if (mGeometrySlabs[i].Block == nullptr) {
            continue;
        }
        if (!mGeometrySlabPool.IsSlabEmpty(i)) {
            mGeometrySlabs[i].EmptySinceFrame = ~0ULL;
            continue;
        }
        if (mGeometrySlabs[i].EmptySinceFrame == ~0ULL) {
            mGeometrySlabs[i].EmptySinceFrame = mFrame;
            continue;
        }
        bool inRetired = false;
        for (const RetiredGeometry& retired : mRetiredGeometry) {
            if (retired.Slab.Valid() && retired.Slab.SlabIndex == i) {
                inRetired = true;
                break;
            }
        }
        const auto action = PlanPicaIdleSlabReclaim(
            mGeometrySlabPool.ActiveSlabCount(), mWarmGeometrySlabs, mFrame,
            mGeometrySlabs[i].EmptySinceFrame, kSlabReclaimIdleFrames, inRetired,
            mReadyGeometrySlabs.size(), mTargetReadyGeomSlabs, slabDestroysThisFrame);
        if (action == PicaIdleSlabReclaimAction::Keep) {
            continue;
        }
        if (mGeometrySlabPool.ReclaimEmptySlab(i)) {
            if (action == PicaIdleSlabReclaimAction::RecycleReady) {
                mReadyGeometrySlabs.push_back(mGeometrySlabs[i].Block);
                if (mReadyGeometrySlabs.size() >= mTargetReadyGeomSlabs && mGeomSlabPrewarmToken != 0U &&
                    mDevice != nullptr) {
                    mDevice->AbandonBlockAsync(mGeomSlabPrewarmToken);
                    mGeomSlabPrewarmToken = 0U;
                }
            } else {
                ReleaseMemBlock(mGeometrySlabs[i].Block);
                ++slabDestroysThisFrame;
            }
            mGeometrySlabs[i] = {};
        }
    }
    if (mAddressVersions.size() > mTextures.size() * 2U + 256U) {
        for (auto it = mAddressVersions.begin(); it != mAddressVersions.end();) {
            auto& history = it->second;
            history.erase(std::remove_if(history.begin(), history.end(),
                                         [&](const PicaImageKey& k) { return mTextures.find(k) == mTextures.end(); }),
                          history.end());
            if (history.empty()) {
                it = mAddressVersions.erase(it);
            } else {
                ++it;
            }
        }
    }
    if (mAddressStability.size() > mTextures.size() * 2U + 256U) {
        for (auto it = mAddressStability.begin(); it != mAddressStability.end();) {
            if (mFrame >= it->second.LastSeenFrame + 1800U) {
                it = mAddressStability.erase(it);
            } else {
                ++it;
            }
        }
    }
    mStats.TextureBytes = mTextureBytes;
}

void PicaResources::TrackAndSupersedeDynamicAddress(const PicaTextureAddressKey& addrKey, const PicaImageKey& imageKey,
                                                    uint64_t entryBytes) {
    if (addrKey.PhysicalAddress == 0U || imageKey.IsReplacement || imageKey.IsUpscaled) {
        return;
    }
    auto& history = mAddressVersions[addrKey];
    history.erase(std::remove_if(history.begin(), history.end(),
                                 [&](const PicaImageKey& k) {
                                     return k == imageKey || mTextures.find(k) == mTextures.end();
                                 }),
                  history.end());
    const uint32_t maxKeep = PicaDynamicAddressMaxVersions(entryBytes, mBudgetBytes);
    while (history.size() >= maxKeep) {
        size_t victimIdx = history.size();
        for (size_t i = 0U; i < history.size(); ++i) {
            const auto found = mTextures.find(history[i]);
            if (found == mTextures.end()) {
                victimIdx = i;
                break;
            }
            if (CanSupersedeDynamicTextureVersion(found->first.IsReplacement, found->first.IsUpscaled,
                                                  found->second.LastPhysicalAddress, addrKey.PhysicalAddress,
                                                  found->second.LastUsedFrame, mFrame)) {
                victimIdx = i;
                break;
            }
        }
        if (victimIdx >= history.size()) {
            break;
        }
        const PicaImageKey victimKey = history[victimIdx];
        history.erase(history.begin() + static_cast<std::ptrdiff_t>(victimIdx));
        if (const auto found = mTextures.find(victimKey); found != mTextures.end()) {
            mTextureBytes -= std::min(mTextureBytes, found->second.Bytes);
            InvalidateTextureL1ForEntry(&found->second);
            RetireImage(found->second, std::min(found->second.LastUsedFrame, mFrame));
            if (!victimKey.IsReplacement && !victimKey.IsUpscaled && victimKey.Levels != 0U) {
                Sm3dl::SharedPicaPredecodeCache().Forget(
                    {victimKey.ContentHash, victimKey.Width, victimKey.Height, victimKey.Format, victimKey.Levels});
            }
            mTextures.erase(found);
            AccountTextureRetirement(mStats, PicaTextureRetirementReason::DynamicAddressSupersede);
        }
    }
    history.push_back(imageKey);
    mStats.TextureBytes = mTextureBytes;
}

bool PicaResources::CreateScaleForceTarget(ScaleForceTarget& target, uint32_t dstWidth, uint32_t dstHeight,
                                           uint32_t mipLevels) {
    if (mDevice == nullptr || dstWidth == 0U || dstHeight == 0U) {
        return false;
    }
    const uint32_t safeMips = std::clamp<uint32_t>(mipLevels, 1U, kMaxPicaMipLevels);
    DkImageLayoutMaker maker;
    dkImageLayoutMakerDefaults(&maker, mDevice->Handle());
    // Uncompressed RGBA8 render target + 2D engine usage (strictly no
    // HwCompression so shared mImageSlabs never mix compressed page kinds).
    maker.flags = DkImageFlags_UsageRender | DkImageFlags_Usage2DEngine;
    maker.format = DkImageFormat_RGBA8_Unorm;
    maker.dimensions[0] = dstWidth;
    maker.dimensions[1] = dstHeight;
    maker.mipLevels = safeMips;
    if (safeMips == 1U && PicaDekoTileHeightShift(dstHeight) != PicaDekoDefaultTileHeightShift(dstHeight)) {
        maker.flags |= DkImageFlags_CustomTileSize;
        maker.tileSize = static_cast<DkTileSize>(PicaDekoTileHeightShift(dstHeight));
    }
    DkImageLayout layout;
    dkImageLayoutInitialize(&layout, &maker);
    const uint64_t size = dkImageLayoutGetSize(&layout);
    const uint32_t alignment = dkImageLayoutGetAlignment(&layout);
    if (size == 0U || size > 0xFFFFFFFFULL - DK_MEMBLOCK_ALIGNMENT) {
        return false;
    }
    target.Allocation = AllocateImageBlock(static_cast<uint32_t>(size), alignment, "scaleforce target");
    if (!target.Allocation.Valid()) {
        return false;
    }
    dkImageInitialize(&target.Image, &layout, target.Allocation.Memory, target.Allocation.Offset());
    target.ImageSlot = mImageSlots.Allocate();
    if (target.ImageSlot >= kMaxImages) {
        FreeImageBlock(target.Allocation);
        target.Allocation = {};
        target.ImageSlot = 0U;
        return false;
    }
    WriteImageDescriptor(target.ImageSlot, target.Image);
    target.DstWidth = dstWidth;
    target.DstHeight = dstHeight;
    target.MipLevels = static_cast<uint8_t>(safeMips);
    target.BandCount = 0U;
    target.NextBand = 0U;
    target.LastBandFrame = ~0ULL;
    target.Bytes = target.Allocation.Slab.Valid()
                       ? target.Allocation.Slab.Size
                       : AlignUp(static_cast<uint32_t>(size), DK_MEMBLOCK_ALIGNMENT);
    return true;
}

bool PicaResources::BuildPendingScaleForceRenderView(const PendingScaleForceJob& job,
                                                     DkImageView& outView,
                                                     uint32_t mipLevel) const noexcept {
    const ScaleForceTarget* target = nullptr;
    if (job.IsDynamicSlot) {
        if (job.DynamicSlotIndex >= kPicaScaleForceDynamicMaxSlots) {
            return false;
        }
        target = &mScaleForceDynamicSlots[job.DynamicSlotIndex];
    } else {
        const auto found = mScaleForceStatic.find(job.StaticKey);
        if (found == mScaleForceStatic.end()) {
            return false;
        }
        target = &found->second;
    }
    if (!target->Allocation.Valid() || target->DstWidth != job.DstWidth || target->DstHeight != job.DstHeight ||
        mipLevel >= target->MipLevels) {
        return false;
    }
    dkImageViewDefaults(&outView, &target->Image);
    outView.mipLevelOffset = mipLevel;
    outView.mipLevelCount = 1U;
    return true;
}

bool PicaResources::BuildPendingScaleForceSourceView(const PendingScaleForceJob& job,
                                                     DkImageView& outView,
                                                     uint32_t mipLevel) const noexcept {
    if (job.IsDynamicSlot || !job.HasSrcImageKey) {
        return false;
    }
    const auto found = mTextures.find(job.SrcImageKey);
    if (found == mTextures.end()) {
        return false;
    }
    const Texture& src = found->second;
    if (!src.Allocation.Valid() || src.Format != DkImageFormat_RGBA8_Unorm ||
        src.Width != job.SrcWidth || src.Height != job.SrcHeight || mipLevel >= src.MipLevels) {
        return false;
    }
    dkImageViewDefaults(&outView, &src.Image);
    outView.mipLevelOffset = mipLevel;
    outView.mipLevelCount = 1U;
    return true;
}

bool PicaResources::BuildDynamicSourceView(size_t slotIndex, DkImageView& outView) const noexcept {
    if (slotIndex >= kPicaScaleForceDynamicMaxSlots) {
        return false;
    }
    const ScaleForceDynamicSource& source = mScaleForceDynamicSources[slotIndex];
    if (!source.Allocation.Valid()) {
        return false;
    }
    dkImageViewDefaults(&outView, &source.Image);
    outView.mipLevelOffset = 0U;
    outView.mipLevelCount = 1U;
    return true;
}

bool PicaResources::BuildSubTilePackView(const PendingSubTilePackKey& packKey,
                                         DkImageView& outView) const noexcept {
    const auto found = mSubTilePackImages.find(packKey);
    if (found == mSubTilePackImages.end() || !found->second.Allocation.Valid()) {
        return false;
    }
    dkImageViewDefaults(&outView, &found->second.Image);
    outView.mipLevelOffset = 0U;
    outView.mipLevelCount = 1U;
    return true;
}

bool PicaResources::CreateDynamicSourceImage(ScaleForceDynamicSource& source, uint32_t srcWidth, uint32_t srcHeight) {
    if (mDevice == nullptr || srcWidth == 0U || srcHeight == 0U) {
        return false;
    }
    DkImageLayoutMaker maker;
    dkImageLayoutMakerDefaults(&maker, mDevice->Handle());
    maker.flags = DkImageFlags_Usage2DEngine;
    maker.format = DkImageFormat_RGBA8_Unorm;
    maker.dimensions[0] = srcWidth;
    maker.dimensions[1] = srcHeight;
    maker.mipLevels = 1U;
    if (PicaDekoTileHeightShift(srcHeight) != PicaDekoDefaultTileHeightShift(srcHeight)) {
        maker.flags |= DkImageFlags_CustomTileSize;
        maker.tileSize = static_cast<DkTileSize>(PicaDekoTileHeightShift(srcHeight));
    }
    DkImageLayout layout;
    dkImageLayoutInitialize(&layout, &maker);
    const uint64_t size = dkImageLayoutGetSize(&layout);
    const uint32_t alignment = dkImageLayoutGetAlignment(&layout);
    if (size == 0U || size > 0xFFFFFFFFULL - DK_MEMBLOCK_ALIGNMENT) {
        return false;
    }
    source.Allocation = AllocateImageBlock(static_cast<uint32_t>(size), alignment, "dynamic atlas src");
    if (!source.Allocation.Valid()) {
        return false;
    }
    dkImageInitialize(&source.Image, &layout, source.Allocation.Memory, source.Allocation.Offset());
    source.ImageSlot = mImageSlots.Allocate();
    if (source.ImageSlot >= kMaxImages) {
        FreeImageBlock(source.Allocation);
        source.Allocation = {};
        source.ImageSlot = 0U;
        return false;
    }
    WriteImageDescriptor(source.ImageSlot, source.Image);
    source.Width = srcWidth;
    source.Height = srcHeight;
    source.Bytes = source.Allocation.Slab.Valid()
                       ? source.Allocation.Slab.Size
                       : AlignUp(static_cast<uint32_t>(size), DK_MEMBLOCK_ALIGNMENT);
    source.LastRawValid = false;
    source.PendingSubTilePackRetry = false;
    source.LastSubTileHadMatches = false;
    source.LastDirtyFrame = ~0ULL;
    source.ProgressiveRefresh.Reset();
    source.DeferredDirtyXbrzSrcRects.clear();
    mScaleForceDynamicSourceBytes += source.Bytes;
    mStats.ScaleForceBytes =
        mScaleForceDynamicBytes + mScaleForceDynamicSourceBytes + mScaleForceStaticBytes + mSubTilePackImageBytes;
    return true;
}

void PicaResources::DestroyDynamicSourceImage(ScaleForceDynamicSource& source) noexcept {
    mScaleForceDynamicSourceBytes -= std::min(mScaleForceDynamicSourceBytes, source.Bytes);
    FreeImageBlock(source.Allocation);
    source.Allocation = {};
    if (source.ImageSlot >= kReservedImages && source.ImageSlot < kMaxImages) {
        mImageSlots.Free(source.ImageSlot);
    }
    source.ImageSlot = 0U;
    source.Width = 0U;
    source.Height = 0U;
    source.Format = 0U;
    source.Bytes = 0U;
    source.LastRawBytes.clear();
    source.Last4KPageHashes.clear();
    source.LastRawValid = false;
    source.LastSubTileRuleRevision = 0U;
    source.LastSubTilePackGeneration = 0U;
    source.PendingSubTilePackRetry = false;
    source.LastSubTileHadMatches = false;
    source.LastDirtyFrame = ~0ULL;
    source.ProgressiveRefresh.Reset();
    source.DeferredDirtyXbrzSrcRects.clear();
}

void PicaResources::RetireDynamicSourceImage(ScaleForceDynamicSource& source, uint64_t retiredFrame) {
    mScaleForceDynamicSourceBytes -= std::min(mScaleForceDynamicSourceBytes, source.Bytes);
    if (source.Allocation.Valid() ||
        (source.ImageSlot >= kReservedImages && source.ImageSlot < kMaxImages)) {
        mRetiredImages.push_back({source.Allocation, source.ImageSlot, retiredFrame});
        source.Allocation = {};
        source.ImageSlot = 0U;
    }
    source.Width = 0U;
    source.Height = 0U;
    source.Format = 0U;
    source.Bytes = 0U;
    source.LastRawBytes.clear();
    source.Last4KPageHashes.clear();
    source.LastRawValid = false;
    source.LastSubTileRuleRevision = 0U;
    source.LastSubTilePackGeneration = 0U;
    source.PendingSubTilePackRetry = false;
    source.LastSubTileHadMatches = false;
    source.LastDirtyFrame = ~0ULL;
    source.ProgressiveRefresh.Reset();
    source.DeferredDirtyXbrzSrcRects.clear();
    mStats.ScaleForceBytes =
        mScaleForceDynamicBytes + mScaleForceDynamicSourceBytes + mScaleForceStaticBytes + mSubTilePackImageBytes;
}

void PicaResources::ClearSubTilePackImages(bool retireForGpu) {
    for (auto& [key, entry] : mSubTilePackImages) {
        if (retireForGpu) {
            if (entry.Allocation.Valid()) {
                mRetiredImages.push_back({entry.Allocation, kMaxImages, std::min(entry.LastUsedFrame, mFrame)});
            }
        } else {
            FreeImageBlock(entry.Allocation);
        }
        entry.Allocation = {};
    }
    mSubTilePackImages.clear();
    mSubTilePackImageBytes = 0U;
    mStats.ScaleForceBytes =
        mScaleForceDynamicBytes + mScaleForceDynamicSourceBytes + mScaleForceStaticBytes + mSubTilePackImageBytes;
}

void PicaResources::RefreshSubTileRuleIndex() {
    const uint64_t rev = DynamicAtlasSubTileReplacementsRevision();
    if (rev == mSubTileRuleRevision) {
        return;
    }
    std::vector<DynamicAtlasSubTileReplacement> rules;
    CopyDynamicAtlasSubTileReplacements(rules);
    mSubTileIndex.Build(rules);
    mSubTileRuleRevision = rev;
}

bool PicaResources::AcquireSubTilePackImage(const DynamicAtlasSubTileReplacement& rule, uint32_t targetScale,
                                            uint32_t& outPackW, uint32_t& outPackH, bool& outPending) {
    outPackW = 0U;
    outPackH = 0U;
    outPending = false;
    if (mDevice == nullptr || !mFrameTexturePackActive || rule.PackSourceHash == 0U ||
        rule.PackSourceWidth == 0U || rule.PackSourceHeight == 0U || targetScale == 0U) {
        return false;
    }
    const PendingSubTilePackKey packKey{
        rule.PackSourceHash, rule.PackSourceWidth, rule.PackSourceHeight, rule.PackSourceFormat,
    };
    if (const auto found = mSubTilePackImages.find(packKey); found != mSubTilePackImages.end()) {
        if (!IsSubTilePackResolutionEligible(found->second.Width, found->second.Height, rule.PackSourceWidth,
                                             rule.PackSourceHeight, targetScale)) {
            return false;
        }
        found->second.LastUsedFrame = mFrame;
        outPackW = found->second.Width;
        outPackH = found->second.Height;
        return true;
    }
    ScopedTextureCreateTimer subTileTimer{mTextureCreateTimerActive, mStats.TextureCreateNanoseconds};
    auto& packRuntime = ::Sm3dl::Renderer::AzaharTexturePackRuntime::Instance();
    if (!packRuntime.IsIndexReady()) {
        outPending = true;
        return false;
    }
    bool usedFallback = false;
    auto resolved = packRuntime.ResolveByHashOrQueue(
        rule.PackSourceHash, static_cast<uint16_t>(rule.PackSourceWidth),
        static_cast<uint16_t>(rule.PackSourceHeight), rule.PackSourceFormat, /*prioritizeFront=*/false,
        /*allowTexCache=*/false);
    if (resolved.State == ::Sm3dl::Renderer::AzaharTextureResolveState::Pending) {
        outPending = true;
        return false;
    }
    if ((resolved.State != ::Sm3dl::Renderer::AzaharTextureResolveState::Ready || resolved.Replacement == nullptr) &&
        rule.FallbackPackSourceHash != 0U) {
        resolved = packRuntime.ResolveByHashOrQueue(
            rule.FallbackPackSourceHash, static_cast<uint16_t>(rule.PackSourceWidth),
            static_cast<uint16_t>(rule.PackSourceHeight), rule.PackSourceFormat, /*prioritizeFront=*/false,
            /*allowTexCache=*/false);
        if (resolved.State == ::Sm3dl::Renderer::AzaharTextureResolveState::Pending) {
            outPending = true;
            return false;
        }
        usedFallback = true;
    }
    if (resolved.State != ::Sm3dl::Renderer::AzaharTextureResolveState::Ready || resolved.Replacement == nullptr) {
        return false;
    }
    const auto& replacement = *resolved.Replacement;
    if (replacement.IsBlockCompressed() ||
        !IsSubTilePackResolutionEligible(replacement.Width, replacement.Height, rule.PackSourceWidth,
                                         rule.PackSourceHeight, targetScale)) {
        return false;
    }
    const std::span<const uint8_t> srcPixels = replacement.BasePixelSpan();
    const uint64_t pixelCount = static_cast<uint64_t>(replacement.Width) * static_cast<uint64_t>(replacement.Height);
    const uint64_t srcBytes = pixelCount * replacement.BytesPerPixel();
    const uint64_t rgbaBytes = pixelCount * 4ULL;
    if (replacement.Width == 0U || replacement.Height == 0U || srcPixels.size() < srcBytes ||
        rgbaBytes == 0U || rgbaBytes > kSubTilePackImageBudgetBytes) {
        return false;
    }

    // Evict oldest idle sub-tile pack images if budget or entry cap would be exceeded.
    while (!mSubTilePackImages.empty() &&
           (mSubTilePackImages.size() >= kSubTilePackImageMaxEntries ||
            mSubTilePackImageBytes + rgbaBytes > kSubTilePackImageBudgetBytes)) {
        auto victim = mSubTilePackImages.end();
        uint64_t oldestFrame = ~0ULL;
        for (auto it = mSubTilePackImages.begin(); it != mSubTilePackImages.end(); ++it) {
            if (it->second.LastUsedFrame < mFrame && it->second.LastUsedFrame < oldestFrame) {
                oldestFrame = it->second.LastUsedFrame;
                victim = it;
            }
        }
        if (victim == mSubTilePackImages.end()) {
            return false;
        }
        mSubTilePackImageBytes -= std::min(mSubTilePackImageBytes, victim->second.Bytes);
        if (victim->second.Allocation.Valid()) {
            mRetiredImages.push_back({victim->second.Allocation, kMaxImages,
                                      std::min(victim->second.LastUsedFrame, mFrame)});
        }
        mSubTilePackImages.erase(victim);
    }

    DkImageLayoutMaker maker;
    dkImageLayoutMakerDefaults(&maker, mDevice->Handle());
    maker.flags = DkImageFlags_Usage2DEngine;
    maker.format = DkImageFormat_RGBA8_Unorm;
    maker.dimensions[0] = replacement.Width;
    maker.dimensions[1] = replacement.Height;
    maker.mipLevels = 1U;
    if (PicaDekoTileHeightShift(replacement.Height) != PicaDekoDefaultTileHeightShift(replacement.Height)) {
        maker.flags |= DkImageFlags_CustomTileSize;
        maker.tileSize = static_cast<DkTileSize>(PicaDekoTileHeightShift(replacement.Height));
    }
    DkImageLayout layout;
    dkImageLayoutInitialize(&layout, &maker);
    const uint64_t imgSize = dkImageLayoutGetSize(&layout);
    const uint32_t imgAlign = dkImageLayoutGetAlignment(&layout);
    if (imgSize == 0U || imgSize > 0xFFFFFFFFULL - DK_MEMBLOCK_ALIGNMENT) {
        return false;
    }

    const uint32_t stagingBytes = static_cast<uint32_t>(rgbaBytes);
    void* stagingCpu = nullptr;
    DkGpuAddr stagingGpu = DK_GPU_ADDR_INVALID;
    DkMemBlock stagingBlock = nullptr;
    uint32_t stagingFlushOffset = 0U;
    if (stagingBytes > kTempStagingThresholdBytes) {
        if (!AcquireLargeStaging(stagingBytes, "subtile pack staging", stagingCpu, stagingGpu, stagingBlock,
                                 &stagingFlushOffset)) {
            return false;
        }
    } else {
        const StreamSpan span = mDevice->Stream(stagingBytes, kStagingAlignment);
        if (span.Cpu == nullptr) {
            ++mStats.StreamFailures;
            return false;
        }
        stagingCpu = span.Cpu;
        stagingGpu = span.Gpu;
    }

    const auto [inserted, emplaced] = mSubTilePackImages.try_emplace(packKey);
    if (!emplaced) {
        return false;
    }
    SubTilePackGpuImage& entry = inserted->second;
    entry.Allocation = AllocateImageBlock(static_cast<uint32_t>(imgSize), imgAlign, "subtile pack img");
    if (!entry.Allocation.Valid()) {
        mSubTilePackImages.erase(inserted);
        return false;
    }
    dkImageInitialize(&entry.Image, &layout, entry.Allocation.Memory, entry.Allocation.Offset());
    entry.Width = replacement.Width;
    entry.Height = replacement.Height;
    entry.SourceId = replacement.SourceId;
    entry.Bytes = entry.Allocation.Slab.Valid()
                      ? entry.Allocation.Slab.Size
                      : AlignUp(static_cast<uint32_t>(imgSize), DK_MEMBLOCK_ALIGNMENT);
    entry.LastUsedFrame = mFrame;

    if (replacement.Format == ::Sm3dl::Renderer::AzaharTexturePixelFormat::Rgba8) {
        std::memcpy(stagingCpu, srcPixels.data(), stagingBytes);
    } else {
        ExpandCompactR8Rg8ToRgba8(replacement.Format, srcPixels.data(), pixelCount,
                                  static_cast<uint8_t*>(stagingCpu));
    }
    if (usedFallback) {
        ApplySubTileHsvRecolorRgba8(
            std::span<uint8_t>(static_cast<uint8_t*>(stagingCpu), stagingBytes),
            rule.FallbackHueShiftDeg, rule.FallbackSatScale, rule.FallbackValScale);
    }
    if (stagingBlock != nullptr) {
        const uint32_t blockSize = dkMemBlockGetSize(stagingBlock);
        const uint32_t maxFlush = blockSize > stagingFlushOffset ? (blockSize - stagingFlushOffset) : 0U;
        const uint32_t flushBytes = std::min<uint32_t>(AlignUp(stagingBytes, 64U), maxFlush);
        if (flushBytes != 0U) {
            dkMemBlockFlushCpuCache(stagingBlock, stagingFlushOffset, flushBytes);
        }
    }
    DkImageView dstView;
    dkImageViewDefaults(&dstView, &entry.Image);
    dstView.mipLevelOffset = 0U;
    dstView.mipLevelCount = 1U;
    const DkCopyBuf copy = {stagingGpu, 0U, 0U};
    const DkImageRect rect = {0U, 0U, 0U, entry.Width, entry.Height, 1U};
    dkCmdBufCopyBufferToImage(mDevice->Cmd(), &copy, &dstView, &rect, 0U);
    mImageUploaded = true;
    mStats.TextureUploadBytes += stagingBytes;
    mSubTilePackImageBytes += entry.Bytes;
    mStats.ScaleForceBytes =
        mScaleForceDynamicBytes + mScaleForceDynamicSourceBytes + mScaleForceStaticBytes + mSubTilePackImageBytes;
    outPackW = entry.Width;
    outPackH = entry.Height;
    if (!usedFallback) {
        packRuntime.RetireReplacement(resolved.NativeHash, std::move(resolved.Replacement));
    }
    return true;
}

void PicaResources::CollectSubTileBlits(uint32_t atlasW, uint32_t atlasH, uint8_t atlasFormat, uint32_t targetScale,
                                        uint32_t dstW, uint32_t dstH, std::span<const uint8_t> rawSpan,
                                        std::span<const DirtyAtlasRect> touchedSourceRects,
                                        std::vector<PendingSubTileBlit>& outBlits, bool& outAnyPending,
                                        bool& outAnyMatched, bool clipToTouchedRects, bool appendToOutBlits,
                                        std::span<const DirtyAtlasRect> skipFullCells) {
    if (!appendToOutBlits) {
        outBlits.clear();
        outAnyPending = false;
        outAnyMatched = false;
    }
    if (!mFrameTexturePackActive || mSubTileIndex.Empty() || touchedSourceRects.empty()) {
        return;
    }
    mSubTileIndex.MatchTouchedCells(atlasW, atlasH, atlasFormat, rawSpan, touchedSourceRects, mSubTileMatchScratch);
    if (mSubTileMatchScratch.empty()) {
        return;
    }
    outAnyMatched = true;
    outBlits.reserve(outBlits.size() + mSubTileMatchScratch.size());
    for (const DynamicAtlasSubTileReplacement* rule : mSubTileMatchScratch) {
        if (rule == nullptr) {
            continue;
        }
        if (!skipFullCells.empty()) {
            const DirtyAtlasRect cellRect{rule->CellX, rule->CellY, rule->CellW, rule->CellH};
            bool alreadyCovered = false;
            for (const DirtyAtlasRect& sr : skipFullCells) {
                if (sr == cellRect) {
                    alreadyCovered = true;
                    break;
                }
            }
            if (alreadyCovered) {
                continue;
            }
        }
        uint32_t packW = 0U;
        uint32_t packH = 0U;
        bool pending = false;
        if (!AcquireSubTilePackImage(*rule, targetScale, packW, packH, pending)) {
            if (pending) {
                outAnyPending = true;
            }
            continue;
        }
        SubTileBlitPlan fullPlan{};
        if (!ComputeSubTileBlitPlan(*rule, packW, packH, targetScale, dstW, dstH, fullPlan)) {
            continue;
        }
        const PendingSubTilePackKey packKey{
            rule->PackSourceHash, rule->PackSourceWidth, rule->PackSourceHeight, rule->PackSourceFormat,
        };
        if (!clipToTouchedRects) {
            outBlits.push_back({packKey, fullPlan.SrcRect, fullPlan.DstRect, fullPlan.UseLinearFilter});
            continue;
        }
        bool emittedFull = false;
        for (const DirtyAtlasRect& clipRect : touchedSourceRects) {
            SubTileBlitPlan clipped{};
            if (!ClipSubTileBlitPlanToSourceRect(*rule, packW, packH, targetScale, clipRect, fullPlan, clipped)) {
                continue;
            }
            if (clipped == fullPlan) {
                if (emittedFull) {
                    continue;
                }
                emittedFull = true;
            }
            outBlits.push_back({packKey, clipped.SrcRect, clipped.DstRect, clipped.UseLinearFilter});
        }
    }
}

void PicaResources::DestroyScaleForceTarget(ScaleForceTarget& target) noexcept {
    FreeImageBlock(target.Allocation);
    target.Allocation = {};
    if (target.ImageSlot >= kReservedImages && target.ImageSlot < kMaxImages) {
        mImageSlots.Free(target.ImageSlot);
    }
    target.ImageSlot = 0U;
    target.DstWidth = 0U;
    target.DstHeight = 0U;
    target.Bytes = 0U;
    target.BandCount = 0U;
    target.NextBand = 0U;
    target.LastBandFrame = ~0ULL;
    target.Rendered = false;
    target.ColorTransformMatched = false;
}

void PicaResources::RetireScaleForceTarget(ScaleForceTarget& target, uint64_t retiredFrame) {
    if (target.Allocation.Valid() ||
        (target.ImageSlot >= kReservedImages && target.ImageSlot < kMaxImages)) {
        mRetiredImages.push_back({target.Allocation, target.ImageSlot, retiredFrame});
        target.Allocation = {};
        target.ImageSlot = 0U;
    }
    target.DstWidth = 0U;
    target.DstHeight = 0U;
    target.Bytes = 0U;
    target.BandCount = 0U;
    target.NextBand = 0U;
    target.LastBandFrame = ~0ULL;
    target.Rendered = false;
    target.ColorTransformMatched = false;
}

void PicaResources::EvictScaleForceStatic() {
    if (mScaleForceStatic.empty()) {
        return;
    }
    PicaGlResidency::Policy policy;
    policy.BudgetBytes = kPicaScaleForceStaticBudgetBytes;
    policy.MaxEntries = kPicaScaleForceStaticMaxEntries;
    policy.MinIdleFrames = kFramesInFlight;
    policy.MaxIdleFrames =
        (mTextures.size() + mLuts.size() + mFloatLuts.size() + mScaleForceStatic.size() < (kMaxImages / 4U) * 3U)
            ? std::numeric_limits<uint64_t>::max()
            : 1800U;
    if (mScaleForceStaticBytes <= policy.BudgetBytes && mScaleForceStatic.size() <= policy.MaxEntries &&
        policy.MaxIdleFrames == std::numeric_limits<uint64_t>::max()) {
        return;
    }
    PicaGlResidency::CollectEvictions(mScaleForceStatic, mFrame, mScaleForceStaticBytes, policy,
                                      mScaleForceStaticEvictions);
    if (mScaleForceStaticEvictions.empty()) {
        return;
    }
    InvalidateTextureL1();
    for (const PicaScaleForceStaticKey& key : mScaleForceStaticEvictions) {
        const auto found = mScaleForceStatic.find(key);
        if (found == mScaleForceStatic.end()) {
            continue;
        }
        mScaleForceStaticBytes -= std::min(mScaleForceStaticBytes, found->second.Bytes);
        RetireScaleForceTarget(found->second, std::min(found->second.LastUsedFrame, mFrame));
        mScaleForceStatic.erase(found);
    }
    mStats.ScaleForceStaticEntries = mScaleForceStatic.size();
    mStats.ScaleForceBytes =
        mScaleForceDynamicBytes + mScaleForceDynamicSourceBytes + mScaleForceStaticBytes + mSubTilePackImageBytes;
}

void PicaResources::InvalidatePendingScaleForceJob(const PendingScaleForceJob& job) noexcept {
    if (job.IsDynamicSlot) {
        if (job.DynamicSlotIndex < kPicaScaleForceDynamicMaxSlots) {
            mScaleForceDynamicSlots[job.DynamicSlotIndex].Rendered = false;
            mScaleForceDynamicSlots[job.DynamicSlotIndex].BandCount = 0U;
            mScaleForceDynamicSlots[job.DynamicSlotIndex].NextBand = 0U;
            mScaleForceDynamicSlots[job.DynamicSlotIndex].LastBandFrame = ~0ULL;
            mScaleForceDynamicSources[job.DynamicSlotIndex].LastRawValid = false;
            mScaleForceDynamicSources[job.DynamicSlotIndex].Last4KPageHashes.clear();
            mScaleForceDynamicSources[job.DynamicSlotIndex].PendingSubTilePackRetry = false;
            mScaleForceDynamicSources[job.DynamicSlotIndex].LastDirtyFrame = ~0ULL;
            mScaleForceDynamicSources[job.DynamicSlotIndex].ProgressiveRefresh.Reset();
            mScaleForceDynamicSources[job.DynamicSlotIndex].DeferredDirtyXbrzSrcRects.clear();
            mScaleForceDynamicPool.InvalidateSlotContent(job.DynamicSlotIndex);
            InvalidateTextureL1ForExtraFrame(
                mScaleForceDynamicPool.MutableLastUsedFrame(job.DynamicSlotIndex));
        }
    } else if (const auto found = mScaleForceStatic.find(job.StaticKey); found != mScaleForceStatic.end()) {
        found->second.Rendered = false;
        found->second.BandCount = 0U;
        found->second.NextBand = 0U;
        found->second.LastBandFrame = ~0ULL;
        InvalidateTextureL1ForExtraFrame(&found->second.LastUsedFrame);
    }
}

void PicaResources::DiscardPendingScaleForceJobs() noexcept {
    if (mPendingScaleForceJobs.empty()) {
        return;
    }
    for (const PendingScaleForceJob& job : mPendingScaleForceJobs) {
        InvalidatePendingScaleForceJob(job);
    }
    mPendingScaleForceJobs.clear();
}

DkResHandle PicaResources::TryResolveDirtyTileDynamicAtlas(const Renderer3ds::PicaTextureView& view,
                                                           uint64_t contentHash, size_t l1Slot,
                                                           const PicaTextureKey& l1Key,
                                                           bool allowColdPackProbe,
                                                           bool* multiLevelOut,
                                                           int8_t* samplerLodBiasQuartersOut,
                                                           PicaAnisoClass anisoClass) {
    if (mDevice == nullptr || view.Width < kPicaScaleForceMinDim || view.Height < kPicaScaleForceMinDim ||
        view.Width > kPicaScaleForceMaxDim || view.Height > kPicaScaleForceMaxDim ||
        (view.Width % kDirtyAtlasTileSize) != 0U || (view.Height % kDirtyAtlasTileSize) != 0U ||
        !IsDirtyTileAtlasFormatSupported(view.NativeFormat)) {
        return 0U;
    }
    const size_t baseBytes = DirtyTileBaseLevelBytes(view.NativeFormat, view.Width, view.Height);
    if (baseBytes == 0U || view.NativeBytes.size() < baseBytes) {
        return 0U;
    }
    ScopedTextureCreateTimer dirtyTimer{mTextureCreateTimerActive, mStats.TextureCreateNanoseconds};
    const std::span<const uint8_t> rawSpan = view.NativeBytes.first(baseBytes);
    RefreshSubTileRuleIndex();

    const uint32_t scale = ResolveGpuScaleForceFactor(
        view.Width, view.Height, mDocked, mGpuScaleForceScaleOverride, /*dirtyTileEligible=*/true);
    const uint32_t dstW = static_cast<uint32_t>(view.Width) * scale;
    const uint32_t dstH = static_cast<uint32_t>(view.Height) * scale;
    const uint32_t mipLevels = ResolveScaleForceDynamicAtlasMipLevels(/*dirtyTileDynamicAtlas=*/true, dstW, dstH);
    const PicaSamplerKey srcSamplerKey = MakeScaleForceSourceSamplerKey(view);
    const uint8_t wrapFlags = PicaScaleForceWrapFlags(srcSamplerKey.WrapS, srcSamplerKey.WrapT);
    const PicaSamplerKey outSamplerKey = MakeScaleForceOutputSamplerKey(
        view, dstW, dstH, mipLevels, /*dynamicAtlasLodBias=*/true, /*alphaTestCutout=*/false,
        mSamplerPolicy, anisoClass);

    DkImageLayoutMaker sizeMaker;
    dkImageLayoutMakerDefaults(&sizeMaker, mDevice->Handle());
    sizeMaker.flags = DkImageFlags_UsageRender | DkImageFlags_Usage2DEngine;
    sizeMaker.format = DkImageFormat_RGBA8_Unorm;
    sizeMaker.dimensions[0] = dstW;
    sizeMaker.dimensions[1] = dstH;
    sizeMaker.mipLevels = mipLevels;
    if (mipLevels == 1U && PicaDekoTileHeightShift(dstH) != PicaDekoDefaultTileHeightShift(dstH)) {
        sizeMaker.flags |= DkImageFlags_CustomTileSize;
        sizeMaker.tileSize = static_cast<DkTileSize>(PicaDekoTileHeightShift(dstH));
    }
    DkImageLayout sizeLayout;
    dkImageLayoutInitialize(&sizeLayout, &sizeMaker);
    const uint64_t rawTargetBytes = dkImageLayoutGetSize(&sizeLayout);
    const uint64_t requiredBytes =
        rawTargetBytes > kImageSlabMaxAlloc
            ? static_cast<uint64_t>(AlignUp(static_cast<uint32_t>(rawTargetBytes), DK_MEMBLOCK_ALIGNMENT))
            : rawTargetBytes;

    const PicaScaleForceDynamicKey dynKey{view.PhysicalAddress, view.Width, view.Height, view.NativeFormat};
    // Inspect existing slot metadata BEFORE Acquire() mutates LastContentHash/Key
    // so we know whether this slot already holds a valid shadow for the same atlas.
    size_t existingSlotIdx = kPicaScaleForceDynamicMaxSlots;
    bool prevMatchedSameKey = false;
    uint8_t prevWrapFlags = 0U;
    for (size_t i = 0U; i < kPicaScaleForceDynamicMaxSlots; ++i) {
        const PicaScaleForceDynamicSlotMeta& meta = mScaleForceDynamicPool.Slot(i);
        if (meta.Allocated && meta.Key == dynKey && meta.DstWidth == dstW && meta.DstHeight == dstH &&
            meta.MipLevels == mipLevels && meta.Rendered) {
            existingSlotIdx = i;
            prevMatchedSameKey = true;
            prevWrapFlags = meta.LastWrapFlags;
            break;
        }
    }

    PicaScaleForceSlotDecision decision = mScaleForceDynamicPool.Acquire(
        dynKey, contentHash, /*packSourceId=*/0U, wrapFlags, mFrame, dstW, dstH, requiredBytes,
        static_cast<uint8_t>(mipLevels));
    while (decision.Action == PicaScaleForceSlotAction::Unavailable &&
           requiredBytes <= mScaleForceDynamicPool.BudgetBytes() &&
           mScaleForceDynamicPool.TotalBytes() > mScaleForceDynamicPool.BudgetBytes() - requiredBytes) {
        const size_t evictIdx = mScaleForceDynamicPool.FindEvictableIdleSlot(mFrame);
        if (evictIdx >= kPicaScaleForceDynamicMaxSlots) {
            break;
        }
        InvalidateTextureL1ForExtraFrame(mScaleForceDynamicPool.MutableLastUsedFrame(evictIdx));
        const uint64_t evictFrame = std::min(mScaleForceDynamicPool.Slot(evictIdx).LastUsedFrame, mFrame);
        mScaleForceDynamicBytes -= std::min(mScaleForceDynamicBytes, mScaleForceDynamicSlots[evictIdx].Bytes);
        RetireScaleForceTarget(mScaleForceDynamicSlots[evictIdx], evictFrame);
        RetireDynamicSourceImage(mScaleForceDynamicSources[evictIdx], evictFrame);
        mScaleForceDynamicPool.ReleaseSlot(evictIdx);
        decision = mScaleForceDynamicPool.Acquire(
            dynKey, contentHash, /*packSourceId=*/0U, wrapFlags, mFrame, dstW, dstH, requiredBytes,
            static_cast<uint8_t>(mipLevels));
    }
    if (decision.Action == PicaScaleForceSlotAction::Unavailable ||
        decision.SlotIndex >= kPicaScaleForceDynamicMaxSlots) {
        return 0U;
    }

    const size_t slotIdx = decision.SlotIndex;
    ScaleForceTarget& slot = mScaleForceDynamicSlots[slotIdx];
    ScaleForceDynamicSource& src = mScaleForceDynamicSources[slotIdx];
    uint64_t* const slotLastUsedPtr = mScaleForceDynamicPool.MutableLastUsedFrame(slotIdx);

    if (decision.Action == PicaScaleForceSlotAction::AllocateNew) {
        if (decision.ReplacesExistingAllocation) {
            InvalidateTextureL1ForExtraFrame(slotLastUsedPtr);
            const uint64_t evictFrame = std::min(mScaleForceDynamicPool.Slot(slotIdx).LastUsedFrame, mFrame);
            mScaleForceDynamicBytes -= std::min(mScaleForceDynamicBytes, slot.Bytes);
            RetireScaleForceTarget(slot, evictFrame);
            if (src.Allocation.Valid() && (src.Width != view.Width || src.Height != view.Height)) {
                RetireDynamicSourceImage(src, evictFrame);
            } else {
                src.LastRawValid = false;
                src.Last4KPageHashes.clear();
                src.LastDirtyFrame = ~0ULL;
                src.ProgressiveRefresh.Reset();
                src.DeferredDirtyXbrzSrcRects.clear();
            }
        }
        if (!CreateScaleForceTarget(slot, dstW, dstH, mipLevels)) {
            if (decision.ReplacesExistingAllocation) {
                mScaleForceDynamicPool.ReleaseSlot(slotIdx);
                mStats.ScaleForceBytes = mScaleForceDynamicBytes + mScaleForceDynamicSourceBytes +
                                         mScaleForceStaticBytes + mSubTilePackImageBytes;
            }
            return 0U;
        }
        mScaleForceDynamicBytes += slot.Bytes;
        mScaleForceDynamicPool.CommitAllocation(slotIdx, dynKey, contentHash, /*packSourceId=*/0U, wrapFlags, mFrame,
                                                dstW, dstH, slot.Bytes, slot.MipLevels);
        mStats.ScaleForceBytes = mScaleForceDynamicBytes + mScaleForceDynamicSourceBytes + mScaleForceStaticBytes +
                                 mSubTilePackImageBytes;
    }

    if (!src.Allocation.Valid() || src.Width != view.Width || src.Height != view.Height) {
        if (src.Allocation.Valid()) {
            RetireDynamicSourceImage(src, std::min(slot.LastUsedFrame, mFrame));
        }
        if (!CreateDynamicSourceImage(src, view.Width, view.Height)) {
            mScaleForceDynamicPool.InvalidateSlotContent(slotIdx);
            slot.Rendered = false;
            return 0U;
        }
    }

    const uint64_t packGen =
        mFrameTexturePackActive ? ::Sm3dl::Renderer::AzaharTexturePackRuntime::Instance().PackGeneration() : 0U;
    bool forceFullRefresh = false;
    if (src.LastSubTilePackGeneration != packGen || src.LastSubTileRuleRevision != mSubTileRuleRevision) {
        if (src.LastSubTileHadMatches || mSubTileIndex.HasRulesForAtlas(view.Width, view.Height, view.NativeFormat)) {
            forceFullRefresh = true;
        }
        src.LastSubTilePackGeneration = packGen;
        src.LastSubTileRuleRevision = mSubTileRuleRevision;
    }

    slot.LastUsedFrame = mFrame;
    slot.ColorTransformMatched = false;
    slot.Rendered = true;
    const bool isMultiLevel = slot.MipLevels > 1U;
    const int8_t outLodBiasQuarters = isMultiLevel ? outSamplerKey.DrsLodBiasQuarters : int8_t{0};
    const DkResHandle outHandle = dkMakeTextureHandle(slot.ImageSlot, SamplerSlot(outSamplerKey));
    const DirtyAtlasRect fullSrcRect{0U, 0U, view.Width, view.Height};
    const auto returnSlotOrDynamicSource = [&]() -> DkResHandle {
        if (src.ProgressiveRefresh.SeedPending()) {
            const PicaSamplerKey fallbackSamplerKey = MakeScaleForceOutputSamplerKey(
                view, view.Width, view.Height, /*mipLevels=*/1U, /*dynamicAtlasLodBias=*/false,
                /*alphaTestCutout=*/false, mSamplerPolicy, anisoClass);
            return dkMakeTextureHandle(src.ImageSlot, SamplerSlot(fallbackSamplerKey));
        }
        if (multiLevelOut != nullptr && isMultiLevel) {
            *multiLevelOut = true;
        }
        if (samplerLodBiasQuartersOut != nullptr && isMultiLevel) {
            *samplerLodBiasQuartersOut = outLodBiasQuarters;
        }
        return outHandle;
    };
    const auto queueSeedStripJob = [&](const ProgressiveSeedStrip& strip) {
        InvalidateTextureL1ForExtraFrame(slotLastUsedPtr);
        PendingScaleForceJob job{};
        job.SrcImageSlot = src.ImageSlot;
        job.SrcSamplerSlot = SamplerSlot(srcSamplerKey);
        job.SrcWidth = view.Width;
        job.SrcHeight = view.Height;
        job.DstWidth = dstW;
        job.DstHeight = dstH;
        job.MipLevels = slot.MipLevels;
        job.IsDynamicSlot = true;
        job.SkipUpscale = true;
        job.SeedBlitFromDynamicSource = true;
        job.DynamicSlotIndex = slotIdx;
        job.SeedSrcRect = strip.SrcRect;
        job.SeedDstRect = strip.DstRect;
        const uint64_t stripPx = strip.DstRect.Area();
        const uint64_t seedCharge = std::max<uint64_t>(
            mScaleForceBudget.MaxPixels(),
            stripPx + ComputePicaScaleForceAreaMipPixels(stripPx, slot.MipLevels));
        if (strip.StripIndex == 0U) {
            // Strip 0 shares Frame 0 with a full 4 MiB atlas decode + upload:
            // saturate shared budget so static world passes defer to Frame 1+.
            mScaleForceBudget.RecordPixels(seedCharge);
        } else {
            mScaleForceBudget.RecordProgressiveDynamicPixels(seedCharge);
        }
        mPendingScaleForceJobs.push_back(std::move(job));
        ++mStats.ScaleForceIncrementalPasses;
    };

    auto finishNoOp = [&](bool countDirtyNoOp) -> DkResHandle {
        if (src.ProgressiveRefresh.SeedPending()) {
            if (mScaleForceBudget.MaxPasses() > 0U && src.ProgressiveRefresh.CanAdvanceSeedOnFrame(mFrame)) {
                ProgressiveSeedStrip strip{};
                if (src.ProgressiveRefresh.AdvanceSeedStrip(mFrame, strip)) {
                    queueSeedStripJob(strip);
                    return returnSlotOrDynamicSource();
                }
            }
            ++mStats.ScaleForceCacheHits;
            return returnSlotOrDynamicSource();
        }
        if (src.ProgressiveRefresh.Active()) {
            const uint64_t maxBandPx = ComputeProgressiveBandMaxPixelsForFrame(
                mScaleForceBudget, /*dirtyPixels=*/0U, slot.MipLevels);
            const uint64_t nextBandPx = src.ProgressiveRefresh.NextBandDstPixels(maxBandPx);
            const bool wrapRepeatS = srcSamplerKey.WrapS != PicaWrap::ClampToEdge;
            const bool wrapRepeatT = srcSamplerKey.WrapT != PicaWrap::ClampToEdge;
            if (src.ProgressiveRefresh.CanAdvanceOnFrame(mFrame) &&
                CanAdvanceProgressiveScaleForceBand(mScaleForceBudget, /*dirtyPixels=*/0U, nextBandPx)) {
                for (uint32_t emptySkip = 0U; emptySkip < 4U && src.ProgressiveRefresh.Active(); ++emptySkip) {
                    ProgressiveAtlasBand band{};
                    if (!src.ProgressiveRefresh.AdvanceBand(mFrame, band, /*allowSameFrame=*/emptySkip > 0U,
                                                            maxBandPx)) {
                        break;
                    }
                    std::vector<PendingSubTileBlit> blits;
                    bool anyPending = false;
                    bool anyMatched = false;
                    const std::array<DirtyAtlasRect, 1U> bandSpan{band.SrcRect};
                    CollectSubTileBlits(view.Width, view.Height, view.NativeFormat, scale, dstW, dstH, rawSpan,
                                        bandSpan, blits, anyPending, anyMatched, /*clipToTouchedRects=*/true);
                    src.PendingSubTilePackRetry = src.PendingSubTilePackRetry || anyPending;
                    if (anyMatched) {
                        src.LastSubTileHadMatches = true;
                    }
                    std::vector<DirtyAtlasRect> coveredSrcRects;
                    CollectCoveredSubTileSourceRects(blits, scale, coveredSrcRects);
                    std::vector<DirtyAtlasRect> uncoveredBandRects;
                    SubtractCoveredSourceRects(bandSpan, coveredSrcRects, uncoveredBandRects);
                    std::vector<DirtyAtlasRect> trimmedBandSrcRects;
                    BuildNonZeroProgressiveBandSourceRects(view.NativeFormat, view.Width, view.Height, rawSpan,
                                                           uncoveredBandRects, trimmedBandSrcRects, wrapRepeatS,
                                                           wrapRepeatT);
                    if (trimmedBandSrcRects.empty() && blits.empty()) {
                        continue;
                    }
                    InvalidateTextureL1ForExtraFrame(slotLastUsedPtr);
                    PendingScaleForceJob job{};
                    job.SrcImageSlot = src.ImageSlot;
                    job.SrcSamplerSlot = SamplerSlot(srcSamplerKey);
                    job.SrcWidth = view.Width;
                    job.SrcHeight = view.Height;
                    job.DstWidth = dstW;
                    job.DstHeight = dstH;
                    job.MipLevels = slot.MipLevels;
                    job.IsDynamicSlot = true;
                    job.DynamicSlotIndex = slotIdx;
                    if (trimmedBandSrcRects.empty()) {
                        job.SkipUpscale = true;
                    } else {
                        uint64_t bandArea = 0U;
                        job.ScissorRects.reserve(trimmedBandSrcRects.size());
                        for (const DirtyAtlasRect& ur : trimmedBandSrcRects) {
                            const DirtyAtlasRect dstR{ur.X * scale, ur.Y * scale, ur.W * scale, ur.H * scale};
                            bandArea += dstR.Area();
                            job.ScissorRects.push_back(dstR);
                        }
                        mScaleForceBudget.RecordProgressiveDynamicPixels(
                            bandArea + ComputePicaScaleForceAreaMipPixels(bandArea, slot.MipLevels));
                        ++mStats.ScaleForcePassesQueued;
                    }
                    job.SubTileBlits = std::move(blits);
                    mPendingScaleForceJobs.push_back(std::move(job));
                    ++mStats.ScaleForceIncrementalPasses;
                    break;
                }
                if (!src.PendingSubTilePackRetry && !src.ProgressiveRefresh.SeedPending() &&
                    src.DeferredDirtyXbrzSrcRects.empty()) {
                    InsertTextureL1(l1Slot, contentHash, l1Key, outHandle, nullptr, slotLastUsedPtr, isMultiLevel,
                                    outLodBiasQuarters);
                }
                return returnSlotOrDynamicSource();
            }
            ++mStats.ScaleForceCacheHits;
            if (!src.PendingSubTilePackRetry && !src.ProgressiveRefresh.SeedPending() &&
                src.DeferredDirtyXbrzSrcRects.empty()) {
                InsertTextureL1(l1Slot, contentHash, l1Key, outHandle, nullptr, slotLastUsedPtr, isMultiLevel,
                                outLodBiasQuarters);
            }
            return returnSlotOrDynamicSource();
        }
        if (!src.DeferredDirtyXbrzSrcRects.empty()) {
            const uint64_t maxDeferredPx =
                ComputeDynamicDirtyXbrzBudgetPixels(mScaleForceBudget, slot.MipLevels);
            if (maxDeferredPx > 0U) {
                std::vector<DirtyAtlasRect> immediateSrc;
                std::vector<DirtyAtlasRect> remainingSrc;
                PartitionDynamicDirtyXbrzRects(src.DeferredDirtyXbrzSrcRects, scale, maxDeferredPx,
                                               immediateSrc, remainingSrc, kDirtyAtlasHaloTexels);
                if (!immediateSrc.empty()) {
                    src.DeferredDirtyXbrzSrcRects = std::move(remainingSrc);
                    const bool wrapRepeatS = srcSamplerKey.WrapS != PicaWrap::ClampToEdge;
                    const bool wrapRepeatT = srcSamplerKey.WrapT != PicaWrap::ClampToEdge;
                    std::vector<DirtyAtlasRect> haloSubTileRects;
                    std::vector<DirtyAtlasRect> scissorRects;
                    BuildHaloAndScissorRects(immediateSrc, view.Width, view.Height, scale, wrapRepeatS,
                                             wrapRepeatT, haloSubTileRects, scissorRects);
                    std::vector<PendingSubTileBlit> blits;
                    bool anyPending = false;
                    bool anyMatched = false;
                    CollectSubTileBlits(view.Width, view.Height, view.NativeFormat, scale, dstW, dstH,
                                        rawSpan, haloSubTileRects, blits, anyPending, anyMatched,
                                        /*clipToTouchedRects=*/true, /*appendToOutBlits=*/true);
                    src.PendingSubTilePackRetry = src.PendingSubTilePackRetry || anyPending;
                    if (anyMatched) {
                        src.LastSubTileHadMatches = true;
                    }
                    uint64_t area = 0U;
                    for (const DirtyAtlasRect& r : scissorRects) {
                        area += r.Area();
                    }
                    InvalidateTextureL1ForExtraFrame(slotLastUsedPtr);
                    PendingScaleForceJob job{};
                    job.SrcImageSlot = src.ImageSlot;
                    job.SrcSamplerSlot = SamplerSlot(srcSamplerKey);
                    job.SrcWidth = view.Width;
                    job.SrcHeight = view.Height;
                    job.DstWidth = dstW;
                    job.DstHeight = dstH;
                    job.MipLevels = slot.MipLevels;
                    job.IsDynamicSlot = true;
                    job.DynamicSlotIndex = slotIdx;
                    mScaleForceBudget.RecordPixels(
                        area + ComputePicaScaleForceAreaMipPixels(area, slot.MipLevels));
                    job.ScissorRects = std::move(scissorRects);
                    job.SubTileBlits = std::move(blits);
                    mPendingScaleForceJobs.push_back(std::move(job));
                    ++mStats.ScaleForcePassesQueued;
                    ++mStats.ScaleForceIncrementalPasses;
                    if (countDirtyNoOp) {
                        ++mStats.ScaleForceDirtyNoOps;
                    }
                    ++mStats.ScaleForceCacheHits;
                    if (!src.PendingSubTilePackRetry && src.DeferredDirtyXbrzSrcRects.empty()) {
                        InsertTextureL1(l1Slot, contentHash, l1Key, outHandle, nullptr, slotLastUsedPtr,
                                        isMultiLevel, outLodBiasQuarters);
                    }
                    return returnSlotOrDynamicSource();
                }
            }
        }
        if (countDirtyNoOp) {
            ++mStats.ScaleForceDirtyNoOps;
        }
        ++mStats.ScaleForceCacheHits;
        if (src.PendingSubTilePackRetry) {
            std::vector<PendingSubTileBlit> blits;
            bool anyPending = false;
            bool anyMatched = false;
            const std::array<DirtyAtlasRect, 1U> fullSpan{fullSrcRect};
            CollectSubTileBlits(view.Width, view.Height, view.NativeFormat, scale, dstW, dstH, rawSpan, fullSpan,
                                blits, anyPending, anyMatched);
            src.PendingSubTilePackRetry = anyPending;
            src.LastSubTileHadMatches = anyMatched;
            if (!blits.empty()) {
                PendingScaleForceJob blitJob{};
                blitJob.SrcImageSlot = src.ImageSlot;
                blitJob.SrcSamplerSlot = SamplerSlot(srcSamplerKey);
                blitJob.SrcWidth = view.Width;
                blitJob.SrcHeight = view.Height;
                blitJob.DstWidth = dstW;
                blitJob.DstHeight = dstH;
                blitJob.MipLevels = slot.MipLevels;
                blitJob.IsDynamicSlot = true;
                blitJob.SkipUpscale = true;
                blitJob.DynamicSlotIndex = slotIdx;
                blitJob.SubTileBlits = std::move(blits);
                mPendingScaleForceJobs.push_back(std::move(blitJob));
            }
        }
        if (!src.PendingSubTilePackRetry && src.DeferredDirtyXbrzSrcRects.empty()) {
            InsertTextureL1(l1Slot, contentHash, l1Key, outHandle, nullptr, slotLastUsedPtr, isMultiLevel,
                            outLodBiasQuarters);
        }
        return returnSlotOrDynamicSource();
    };

    if (decision.Action == PicaScaleForceSlotAction::HitClean && src.LastRawValid && !forceFullRefresh) {
        return finishNoOp(/*countDirtyNoOp=*/false);
    }

    const bool canIncremental =
        decision.Action == PicaScaleForceSlotAction::ReuseInPlace && prevMatchedSameKey &&
        existingSlotIdx == slotIdx && prevWrapFlags == wrapFlags && !forceFullRefresh && src.LastRawValid &&
        src.Format == view.NativeFormat && src.LastRawBytes.size() == baseBytes;

    if (canIncremental) {
        const bool wrapRepeatS = srcSamplerKey.WrapS != PicaWrap::ClampToEdge;
        const bool wrapRepeatT = srcSamplerKey.WrapT != PicaWrap::ClampToEdge;
        const size_t baseFullPages = baseBytes >> 12U;
        const std::span<const uint64_t> curBasePageHashes =
            (baseFullPages > 0U && view.Native4KPageHashes.size() >= baseFullPages)
                ? view.Native4KPageHashes.first(baseFullPages)
                : std::span<const uint64_t>{};
        PlanDirtyTileAtlasUpdate(view.NativeFormat, view.Width, view.Height, scale, src.LastRawBytes, rawSpan,
                                 mDirtyAtlasPlanScratch, wrapRepeatS, wrapRepeatT, src.Last4KPageHashes,
                                 curBasePageHashes);
        if (mDirtyAtlasPlanScratch.Mode == DirtyAtlasUpdateMode::NoOp) {
            if (!curBasePageHashes.empty()) {
                src.Last4KPageHashes.assign(curBasePageHashes.begin(), curBasePageHashes.end());
            } else {
                src.Last4KPageHashes.clear();
            }
            return finishNoOp(/*countDirtyNoOp=*/true);
        }
        if (mDirtyAtlasPlanScratch.Mode == DirtyAtlasUpdateMode::Incremental &&
            !mDirtyAtlasPlanScratch.DirtyRects.empty() && !mDirtyAtlasPlanScratch.UpscaleScissorRects.empty()) {
            src.LastDirtyFrame = mFrame;
            if (src.ProgressiveRefresh.SeedPending()) {
                // While banded seeding is still populating slot.Image, the scene
                // is sampling DynamicSource (src.Image) directly: keep src.Image
                // 100% up-to-date with the dirty rects, mirror any dirty rect in
                // already-seeded rows into slot.Image, and advance 1 seed strip.
                const std::span<const DirtyAtlasRect> dirtyRects(mDirtyAtlasPlanScratch.DirtyRects);
                uint64_t totalStagingBytes = 0U;
                for (const DirtyAtlasRect& r : dirtyRects) {
                    totalStagingBytes =
                        (totalStagingBytes + kStagingAlignment - 1ULL) & ~static_cast<uint64_t>(kStagingAlignment - 1U);
                    totalStagingBytes += r.Area() * 4ULL;
                }
                if (totalStagingBytes > 0U && totalStagingBytes <= 0x7FFFFFFFULL) {
                    const uint32_t stagingSize = static_cast<uint32_t>(totalStagingBytes);
                    void* stagingCpu = nullptr;
                    DkGpuAddr stagingGpu = DK_GPU_ADDR_INVALID;
                    DkMemBlock stagingBlock = nullptr;
                    uint32_t stagingFlushOffset = 0U;
                    bool stagingOk = false;
                    if (stagingSize > kTempStagingThresholdBytes) {
                        stagingOk = AcquireLargeStaging(stagingSize, "dirty atlas seed staging", stagingCpu, stagingGpu,
                                                        stagingBlock, &stagingFlushOffset);
                    } else {
                        const StreamSpan span = mDevice->Stream(stagingSize, kStagingAlignment);
                        if (span.Cpu != nullptr) {
                            stagingCpu = span.Cpu;
                            stagingGpu = span.Gpu;
                            stagingOk = true;
                        } else {
                            ++mStats.StreamFailures;
                        }
                    }
                    if (stagingOk) {
                        DkImageView srcView;
                        dkImageViewDefaults(&srcView, &src.Image);
                        srcView.mipLevelOffset = 0U;
                        srcView.mipLevelCount = 1U;
                        uint32_t offset = 0U;
                        bool decodeOk = true;
                        for (const DirtyAtlasRect& r : dirtyRects) {
                            offset = AlignUp(offset, kStagingAlignment);
                            const uint32_t rectBytes = static_cast<uint32_t>(r.Area() * 4ULL);
                            if (!::Sm3dl::Renderer::DecodePicaTextureSubRectRgba8(
                                    view.NativeFormat, view.Width, view.Height, rawSpan, r.X, r.Y, r.W, r.H,
                                    static_cast<uint8_t*>(stagingCpu) + offset, rectBytes)) {
                                decodeOk = false;
                                break;
                            }
                            offset += rectBytes;
                        }
                        if (decodeOk) {
                            if (stagingBlock != nullptr) {
                                const uint32_t blockSize = dkMemBlockGetSize(stagingBlock);
                                const uint32_t maxFlush =
                                    blockSize > stagingFlushOffset ? (blockSize - stagingFlushOffset) : 0U;
                                const uint32_t flushBytes = std::min<uint32_t>(AlignUp(stagingSize, 64U), maxFlush);
                                if (flushBytes != 0U) {
                                    dkMemBlockFlushCpuCache(stagingBlock, stagingFlushOffset, flushBytes);
                                }
                            }
                            dkCmdBufBarrier(mDevice->Cmd(), DkBarrier_Full, 0U);
                            mDevice->ClearRenderTargetDirty();
                            mDevice->ClearCompressedTargetDirty();
                            offset = 0U;
                            for (const DirtyAtlasRect& r : dirtyRects) {
                                offset = AlignUp(offset, kStagingAlignment);
                                const uint32_t rectBytes = static_cast<uint32_t>(r.Area() * 4ULL);
                                const DkCopyBuf copy = {stagingGpu + offset, 0U, 0U};
                                const DkImageRect imgRect = {r.X, r.Y, 0U, r.W, r.H, 1U};
                                dkCmdBufCopyBufferToImage(mDevice->Cmd(), &copy, &srcView, &imgRect, 0U);
                                mStats.TextureUploadBytes += rectBytes;
                                offset += rectBytes;
                            }
                            for (const DirtyAtlasRect& r : dirtyRects) {
                                (void)CopyDirtyAtlasRectRawTiles(rawSpan, src.LastRawBytes, view.Width, view.Height,
                                                                 view.NativeFormat, r);
                            }
                            mImageUploaded = true;
                            if (!curBasePageHashes.empty()) {
                                src.Last4KPageHashes.assign(curBasePageHashes.begin(), curBasePageHashes.end());
                            } else {
                                src.Last4KPageHashes.clear();
                            }
                            const uint32_t seededRows = src.ProgressiveRefresh.SeededSrcRows();
                            for (const DirtyAtlasRect& r : dirtyRects) {
                                if (r.Y >= seededRows || r.Empty()) {
                                    continue;
                                }
                                const uint32_t clippedH = std::min<uint32_t>(r.Y + r.H, seededRows) - r.Y;
                                if (clippedH == 0U) {
                                    continue;
                                }
                                PendingScaleForceJob patchJob{};
                                patchJob.SrcImageSlot = src.ImageSlot;
                                patchJob.SrcSamplerSlot = SamplerSlot(srcSamplerKey);
                                patchJob.SrcWidth = view.Width;
                                patchJob.SrcHeight = view.Height;
                                patchJob.DstWidth = dstW;
                                patchJob.DstHeight = dstH;
                                patchJob.MipLevels = slot.MipLevels;
                                patchJob.IsDynamicSlot = true;
                                patchJob.SkipUpscale = true;
                                patchJob.SeedBlitFromDynamicSource = true;
                                patchJob.DynamicSlotIndex = slotIdx;
                                patchJob.SeedSrcRect = {r.X, r.Y, r.W, clippedH};
                                patchJob.SeedDstRect = {r.X * scale, r.Y * scale, r.W * scale, clippedH * scale};
                                mPendingScaleForceJobs.push_back(std::move(patchJob));
                            }
                            if (src.ProgressiveRefresh.CanAdvanceSeedOnFrame(mFrame)) {
                                ProgressiveSeedStrip strip{};
                                if (src.ProgressiveRefresh.AdvanceSeedStrip(mFrame, strip)) {
                                    queueSeedStripJob(strip);
                                }
                            }
                            ++mStats.ScaleForceDynamicReuses;
                            return returnSlotOrDynamicSource();
                        }
                    }
                }
            }
            // SubTile-First Bypass: match ready HD sub-tile blits directly from
            // raw encoded bytes BEFORE CPU decode, staging upload, and GPU
            // xBRZ/EASU upscaling, then subtract 100%-covered dirty cells.
            std::vector<PendingSubTileBlit> blits;
            bool anyPending = false;
            bool anyMatched = false;
            const bool retryFullAtlas = src.PendingSubTilePackRetry && !src.ProgressiveRefresh.Active();
            if (retryFullAtlas) {
                const std::array<DirtyAtlasRect, 1U> fullSpan{fullSrcRect};
                CollectSubTileBlits(view.Width, view.Height, view.NativeFormat, scale, dstW, dstH, rawSpan,
                                    fullSpan, blits, anyPending, anyMatched);
            } else {
                CollectSubTileBlits(view.Width, view.Height, view.NativeFormat, scale, dstW, dstH, rawSpan,
                                    mDirtyAtlasPlanScratch.DirtyRects, blits, anyPending, anyMatched);
            }
            std::vector<DirtyAtlasRect> coveredSrcRects;
            CollectCoveredSubTileSourceRects(blits, scale, coveredSrcRects);
            std::vector<DirtyAtlasRect> uncoveredDirtyRects;
            SubtractCoveredSourceRects(mDirtyAtlasPlanScratch.DirtyRects, coveredSrcRects, uncoveredDirtyRects);

            if (uncoveredDirtyRects.empty() && !blits.empty()) {
                // 100% of dirty cells are covered by ready HD sub-tile blits:
                // skip CPU ETC1A4 decode, staging upload, CopyBufferToImage,
                // and GPU xBRZ/EASU shading (keeping src.LastRawBytes & page
                // hashes synchronized for next frame's dirty diff).
                for (const DirtyAtlasRect& r : mDirtyAtlasPlanScratch.DirtyRects) {
                    (void)CopyDirtyAtlasRectRawTiles(rawSpan, src.LastRawBytes, view.Width, view.Height,
                                                     view.NativeFormat, r);
                }
                if (!curBasePageHashes.empty()) {
                    src.Last4KPageHashes.assign(curBasePageHashes.begin(), curBasePageHashes.end());
                } else {
                    src.Last4KPageHashes.clear();
                }
                if (!src.DeferredDirtyXbrzSrcRects.empty() && !coveredSrcRects.empty()) {
                    std::vector<DirtyAtlasRect> remainingDeferred;
                    SubtractCoveredSourceRects(src.DeferredDirtyXbrzSrcRects, coveredSrcRects, remainingDeferred);
                    src.DeferredDirtyXbrzSrcRects = std::move(remainingDeferred);
                }
                std::vector<DirtyAtlasRect> scissorRects;
                bool advancedBand = false;
                uint64_t bandArea = 0U;
                const uint64_t maxBypassBandPx = ComputeProgressiveBandMaxPixelsForFrame(
                    mScaleForceBudget, /*dirtyPixels=*/0U, slot.MipLevels);
                if (src.ProgressiveRefresh.CanAdvanceOnFrame(mFrame) &&
                    CanAdvanceProgressiveScaleForceBand(
                        mScaleForceBudget, /*dirtyPixels=*/0U,
                        src.ProgressiveRefresh.NextBandDstPixels(maxBypassBandPx))) {
                    for (uint32_t emptySkip = 0U; emptySkip < 4U && src.ProgressiveRefresh.Active(); ++emptySkip) {
                        ProgressiveAtlasBand extraBand{};
                        if (!src.ProgressiveRefresh.AdvanceBand(mFrame, extraBand,
                                                                /*allowSameFrame=*/emptySkip > 0U,
                                                                maxBypassBandPx)) {
                            break;
                        }
                        const std::array<DirtyAtlasRect, 1U> extraBandSpan{extraBand.SrcRect};
                        std::vector<PendingSubTileBlit> bandBlits;
                        if (!retryFullAtlas) {
                            bool bandPending = false;
                            bool bandMatched = false;
                            CollectSubTileBlits(view.Width, view.Height, view.NativeFormat, scale, dstW, dstH, rawSpan,
                                                extraBandSpan, bandBlits, bandPending, bandMatched,
                                                /*clipToTouchedRects=*/true, /*appendToOutBlits=*/false,
                                                coveredSrcRects);
                            anyPending = anyPending || bandPending;
                            anyMatched = anyMatched || bandMatched;
                        }
                        std::vector<DirtyAtlasRect> bandCoveredSrc;
                        CollectCoveredSubTileSourceRects(bandBlits, scale, bandCoveredSrc);
                        bandCoveredSrc.insert(bandCoveredSrc.end(), coveredSrcRects.begin(), coveredSrcRects.end());
                        std::vector<DirtyAtlasRect> uncoveredBand;
                        SubtractCoveredSourceRects(extraBandSpan, bandCoveredSrc, uncoveredBand);
                        std::vector<DirtyAtlasRect> trimmedBand;
                        BuildNonZeroProgressiveBandSourceRects(view.NativeFormat, view.Width, view.Height, rawSpan,
                                                               uncoveredBand, trimmedBand, wrapRepeatS, wrapRepeatT);
                        for (auto& bb : bandBlits) {
                            blits.push_back(std::move(bb));
                        }
                        if (trimmedBand.empty()) {
                            if (!bandBlits.empty()) {
                                break;
                            }
                            continue;
                        }
                        for (const DirtyAtlasRect& ur : trimmedBand) {
                            const DirtyAtlasRect dstR{ur.X * scale, ur.Y * scale, ur.W * scale, ur.H * scale};
                            bandArea += dstR.Area();
                            scissorRects.push_back(dstR);
                        }
                        advancedBand = true;
                        break;
                    }
                }
                bool drainedDeferredInBypass = false;
                if (!advancedBand && !src.ProgressiveRefresh.SeedPending() && !src.DeferredDirtyXbrzSrcRects.empty()) {
                    const uint64_t maxDeferredPx =
                        ComputeDynamicDirtyXbrzBudgetPixels(mScaleForceBudget, slot.MipLevels);
                    if (maxDeferredPx > 0U) {
                        std::vector<DirtyAtlasRect> immediateSrc;
                        std::vector<DirtyAtlasRect> remainingSrc;
                        PartitionDynamicDirtyXbrzRects(src.DeferredDirtyXbrzSrcRects, scale, maxDeferredPx,
                                                       immediateSrc, remainingSrc, kDirtyAtlasHaloTexels);
                        if (!immediateSrc.empty()) {
                            src.DeferredDirtyXbrzSrcRects = std::move(remainingSrc);
                            std::vector<DirtyAtlasRect> haloSubTileRects;
                            BuildHaloAndScissorRects(immediateSrc, view.Width, view.Height, scale, wrapRepeatS,
                                                     wrapRepeatT, haloSubTileRects, scissorRects);
                            if (!retryFullAtlas && !haloSubTileRects.empty()) {
                                CollectSubTileBlits(view.Width, view.Height, view.NativeFormat, scale, dstW, dstH,
                                                    rawSpan, haloSubTileRects, blits, anyPending, anyMatched,
                                                    /*clipToTouchedRects=*/true, /*appendToOutBlits=*/true,
                                                    coveredSrcRects);
                            }
                            for (const DirtyAtlasRect& sr : scissorRects) {
                                bandArea += sr.Area();
                            }
                            drainedDeferredInBypass = !scissorRects.empty();
                        }
                    }
                }
                src.PendingSubTilePackRetry = retryFullAtlas ? anyPending : (src.PendingSubTilePackRetry || anyPending);
                if (anyMatched) {
                    src.LastSubTileHadMatches = true;
                }
                InvalidateTextureL1ForExtraFrame(slotLastUsedPtr);
                PendingScaleForceJob job{};
                job.SrcImageSlot = src.ImageSlot;
                job.SrcSamplerSlot = SamplerSlot(srcSamplerKey);
                job.SrcWidth = view.Width;
                job.SrcHeight = view.Height;
                job.DstWidth = dstW;
                job.DstHeight = dstH;
                job.MipLevels = slot.MipLevels;
                job.IsDynamicSlot = true;
                job.SkipUpscale = !(advancedBand || drainedDeferredInBypass);
                job.DynamicSlotIndex = slotIdx;
                if (advancedBand) {
                    mScaleForceBudget.RecordProgressiveDynamicPixels(
                        bandArea + ComputePicaScaleForceAreaMipPixels(bandArea, slot.MipLevels));
                    job.ScissorRects = std::move(scissorRects);
                    ++mStats.ScaleForcePassesQueued;
                } else if (drainedDeferredInBypass) {
                    mScaleForceBudget.RecordPixels(
                        bandArea + ComputePicaScaleForceAreaMipPixels(bandArea, slot.MipLevels));
                    job.ScissorRects = std::move(scissorRects);
                    ++mStats.ScaleForcePassesQueued;
                }
                job.SubTileBlits = std::move(blits);
                mPendingScaleForceJobs.push_back(std::move(job));
                ++mStats.ScaleForceIncrementalPasses;
                ++mStats.ScaleForceDynamicReuses;
                if (!src.PendingSubTilePackRetry && !src.ProgressiveRefresh.SeedPending() &&
                    src.DeferredDirtyXbrzSrcRects.empty()) {
                    InsertTextureL1(l1Slot, contentHash, l1Key, outHandle, nullptr, slotLastUsedPtr, isMultiLevel,
                                    outLodBiasQuarters);
                }
                return returnSlotOrDynamicSource();
            }

            const std::span<const DirtyAtlasRect> uploadRects(uncoveredDirtyRects);
            uint64_t totalStagingBytes = 0U;
            for (const DirtyAtlasRect& r : uploadRects) {
                totalStagingBytes =
                    (totalStagingBytes + kStagingAlignment - 1ULL) & ~static_cast<uint64_t>(kStagingAlignment - 1U);
                totalStagingBytes += r.Area() * 4ULL;
            }
            if (totalStagingBytes > 0U && totalStagingBytes <= 0x7FFFFFFFULL) {
                const uint32_t stagingSize = static_cast<uint32_t>(totalStagingBytes);
                void* stagingCpu = nullptr;
                DkGpuAddr stagingGpu = DK_GPU_ADDR_INVALID;
                DkMemBlock stagingBlock = nullptr;
                uint32_t stagingFlushOffset = 0U;
                bool stagingOk = false;
                if (stagingSize > kTempStagingThresholdBytes) {
                    stagingOk = AcquireLargeStaging(stagingSize, "dirty atlas staging", stagingCpu, stagingGpu,
                                                    stagingBlock, &stagingFlushOffset);
                } else {
                    const StreamSpan span = mDevice->Stream(stagingSize, kStagingAlignment);
                    if (span.Cpu != nullptr) {
                        stagingCpu = span.Cpu;
                        stagingGpu = span.Gpu;
                        stagingOk = true;
                    } else {
                        ++mStats.StreamFailures;
                    }
                }
                if (stagingOk) {
                    DkImageView srcView;
                    dkImageViewDefaults(&srcView, &src.Image);
                    srcView.mipLevelOffset = 0U;
                    srcView.mipLevelCount = 1U;
                    uint32_t offset = 0U;
                    bool decodeOk = true;
                    for (const DirtyAtlasRect& r : uploadRects) {
                        offset = AlignUp(offset, kStagingAlignment);
                        const uint32_t rectBytes = static_cast<uint32_t>(r.Area() * 4ULL);
                        if (!::Sm3dl::Renderer::DecodePicaTextureSubRectRgba8(
                                view.NativeFormat, view.Width, view.Height, rawSpan, r.X, r.Y, r.W, r.H,
                                static_cast<uint8_t*>(stagingCpu) + offset, rectBytes)) {
                            decodeOk = false;
                            break;
                        }
                        offset += rectBytes;
                    }
                    if (decodeOk) {
                        if (stagingBlock != nullptr) {
                            const uint32_t blockSize = dkMemBlockGetSize(stagingBlock);
                            const uint32_t maxFlush =
                                blockSize > stagingFlushOffset ? (blockSize - stagingFlushOffset) : 0U;
                            const uint32_t flushBytes = std::min<uint32_t>(AlignUp(stagingSize, 64U), maxFlush);
                            if (flushBytes != 0U) {
                                dkMemBlockFlushCpuCache(stagingBlock, stagingFlushOffset, flushBytes);
                            }
                        }
                        // Order Subch-4 copy-engine writes behind any in-flight
                        // Subch-0 TEX reads on this live dynamic source image
                        // (Frame N-1 ScaleForce pass may still be sampling it).
                        dkCmdBufBarrier(mDevice->Cmd(), DkBarrier_Full, 0U);
                        mDevice->ClearRenderTargetDirty();
                        mDevice->ClearCompressedTargetDirty();
                        offset = 0U;
                        for (const DirtyAtlasRect& r : uploadRects) {
                            offset = AlignUp(offset, kStagingAlignment);
                            const uint32_t rectBytes = static_cast<uint32_t>(r.Area() * 4ULL);
                            const DkCopyBuf copy = {stagingGpu + offset, 0U, 0U};
                            const DkImageRect imgRect = {r.X, r.Y, 0U, r.W, r.H, 1U};
                            dkCmdBufCopyBufferToImage(mDevice->Cmd(), &copy, &srcView, &imgRect, 0U);
                            mStats.TextureUploadBytes += rectBytes;
                            offset += rectBytes;
                        }
                        for (const DirtyAtlasRect& r : mDirtyAtlasPlanScratch.DirtyRects) {
                            (void)CopyDirtyAtlasRectRawTiles(rawSpan, src.LastRawBytes, view.Width, view.Height,
                                                             view.NativeFormat, r);
                        }
                        mImageUploaded = true;
                        if (!curBasePageHashes.empty()) {
                            src.Last4KPageHashes.assign(curBasePageHashes.begin(), curBasePageHashes.end());
                        } else {
                            src.Last4KPageHashes.clear();
                        }

                        // Drop any queued deferred rects superseded by this frame's
                        // HD sub-tile blits or fresh dirty writes before budgeting
                        // so animated cells are never shaded twice.
                        if (!src.DeferredDirtyXbrzSrcRects.empty()) {
                            std::vector<DirtyAtlasRect> removeRects;
                            removeRects.reserve(coveredSrcRects.size() + uploadRects.size());
                            removeRects.insert(removeRects.end(), coveredSrcRects.begin(), coveredSrcRects.end());
                            removeRects.insert(removeRects.end(), uploadRects.begin(), uploadRects.end());
                            if (!removeRects.empty()) {
                                std::vector<DirtyAtlasRect> remainingDeferred;
                                SubtractCoveredSourceRects(src.DeferredDirtyXbrzSrcRects, removeRects,
                                                           remainingDeferred);
                                src.DeferredDirtyXbrzSrcRects = std::move(remainingDeferred);
                            }
                        }
                        const uint64_t maxDirtyXbrzPx =
                            ComputeDynamicDirtyXbrzBudgetPixels(mScaleForceBudget, slot.MipLevels);
                        std::vector<DirtyAtlasRect> immediateSrcRects;
                        std::vector<DirtyAtlasRect> overflowSrcRects;
                        PartitionDynamicDirtyXbrzRects(uploadRects, scale, maxDirtyXbrzPx, immediateSrcRects,
                                                       overflowSrcRects, kDirtyAtlasHaloTexels);
                        bool drainedDeferred = false;
                        if (overflowSrcRects.empty() && !src.DeferredDirtyXbrzSrcRects.empty() &&
                            maxDirtyXbrzPx > 0U) {
                            const uint64_t usedImmediatePx = ComputeDynamicDirtyXbrzHaloDstPixels(
                                immediateSrcRects, scale, kDirtyAtlasHaloTexels);
                            if (maxDirtyXbrzPx == ~0ULL || usedImmediatePx < maxDirtyXbrzPx) {
                                const uint64_t leftoverPx =
                                    (maxDirtyXbrzPx == ~0ULL) ? ~0ULL : (maxDirtyXbrzPx - usedImmediatePx);
                                std::vector<DirtyAtlasRect> extraImmediate;
                                std::vector<DirtyAtlasRect> remainingDeferred;
                                PartitionDynamicDirtyXbrzRects(src.DeferredDirtyXbrzSrcRects, scale, leftoverPx,
                                                               extraImmediate, remainingDeferred,
                                                               kDirtyAtlasHaloTexels);
                                if (!extraImmediate.empty()) {
                                    src.DeferredDirtyXbrzSrcRects = std::move(remainingDeferred);
                                    immediateSrcRects.insert(immediateSrcRects.end(), extraImmediate.begin(),
                                                             extraImmediate.end());
                                    drainedDeferred = true;
                                }
                            }
                        }
                        if (!overflowSrcRects.empty()) {
                            for (const DirtyAtlasRect& ov : overflowSrcRects) {
                                PendingScaleForceJob linJob{};
                                linJob.SrcImageSlot = src.ImageSlot;
                                linJob.SrcSamplerSlot = SamplerSlot(srcSamplerKey);
                                linJob.SrcWidth = view.Width;
                                linJob.SrcHeight = view.Height;
                                linJob.DstWidth = dstW;
                                linJob.DstHeight = dstH;
                                linJob.MipLevels = slot.MipLevels;
                                linJob.IsDynamicSlot = true;
                                linJob.SkipUpscale = true;
                                linJob.SeedBlitFromDynamicSource = true;
                                linJob.DynamicSlotIndex = slotIdx;
                                linJob.SeedSrcRect = ov;
                                linJob.SeedDstRect = {ov.X * scale, ov.Y * scale, ov.W * scale, ov.H * scale};
                                mPendingScaleForceJobs.push_back(std::move(linJob));
                            }
                            MergeDeferredDirtyXbrzRects(src.DeferredDirtyXbrzSrcRects, overflowSrcRects);
                        }

                        std::vector<DirtyAtlasRect> haloSubTileRects;
                        std::vector<DirtyAtlasRect> scissorRects;
                        if (overflowSrcRects.empty() && coveredSrcRects.empty() && !drainedDeferred) {
                            scissorRects = mDirtyAtlasPlanScratch.UpscaleScissorRects;
                            haloSubTileRects = mDirtyAtlasPlanScratch.HaloSourceRects;
                        } else if (!immediateSrcRects.empty()) {
                            BuildHaloAndScissorRects(immediateSrcRects, view.Width, view.Height, scale, wrapRepeatS,
                                                     wrapRepeatT, haloSubTileRects, scissorRects);
                        }
                        uint64_t dirtyPixels = 0U;
                        for (const DirtyAtlasRect& r : scissorRects) {
                            dirtyPixels += r.Area();
                        }
                        const uint64_t dirtyWithMips =
                            dirtyPixels + ComputePicaScaleForceAreaMipPixels(dirtyPixels, slot.MipLevels);
                        bool advancedExtraBand = false;
                        const uint64_t maxExtraBandPx = ComputeProgressiveBandMaxPixelsForFrame(
                            mScaleForceBudget, dirtyWithMips, slot.MipLevels);
                        if (overflowSrcRects.empty() && src.ProgressiveRefresh.CanAdvanceOnFrame(mFrame) &&
                            CanAdvanceProgressiveScaleForceBand(
                                mScaleForceBudget, dirtyWithMips,
                                src.ProgressiveRefresh.NextBandDstPixels(maxExtraBandPx))) {
                            for (uint32_t emptySkip = 0U; emptySkip < 4U && src.ProgressiveRefresh.Active();
                                 ++emptySkip) {
                                ProgressiveAtlasBand extraBand{};
                                if (!src.ProgressiveRefresh.AdvanceBand(mFrame, extraBand,
                                                                        /*allowSameFrame=*/emptySkip > 0U,
                                                                        maxExtraBandPx)) {
                                    break;
                                }
                                const std::array<DirtyAtlasRect, 1U> extraBandSpan{extraBand.SrcRect};
                                std::vector<PendingSubTileBlit> bandBlits;
                                if (!retryFullAtlas) {
                                    bool bandPending = false;
                                    bool bandMatched = false;
                                    CollectSubTileBlits(view.Width, view.Height, view.NativeFormat, scale, dstW, dstH,
                                                        rawSpan, extraBandSpan, bandBlits, bandPending, bandMatched,
                                                        /*clipToTouchedRects=*/true, /*appendToOutBlits=*/false,
                                                        coveredSrcRects);
                                    anyPending = anyPending || bandPending;
                                    anyMatched = anyMatched || bandMatched;
                                }
                                std::vector<DirtyAtlasRect> bandCoveredSrc;
                                CollectCoveredSubTileSourceRects(bandBlits, scale, bandCoveredSrc);
                                bandCoveredSrc.insert(bandCoveredSrc.end(), coveredSrcRects.begin(),
                                                      coveredSrcRects.end());
                                std::vector<DirtyAtlasRect> uncoveredBand;
                                SubtractCoveredSourceRects(extraBandSpan, bandCoveredSrc, uncoveredBand);
                                std::vector<DirtyAtlasRect> trimmedBand;
                                BuildNonZeroProgressiveBandSourceRects(view.NativeFormat, view.Width, view.Height,
                                                                       rawSpan, uncoveredBand, trimmedBand,
                                                                       wrapRepeatS, wrapRepeatT);
                                for (auto& bb : bandBlits) {
                                    blits.push_back(std::move(bb));
                                }
                                if (trimmedBand.empty()) {
                                    if (!bandBlits.empty()) {
                                        break;
                                    }
                                    continue;
                                }
                                for (const DirtyAtlasRect& ur : trimmedBand) {
                                    const DirtyAtlasRect dstR{ur.X * scale, ur.Y * scale, ur.W * scale, ur.H * scale};
                                    dirtyPixels += dstR.Area();
                                    scissorRects.push_back(dstR);
                                }
                                advancedExtraBand = true;
                                break;
                            }
                        }

                        if (!retryFullAtlas && !haloSubTileRects.empty()) {
                            // Restore only the 2-texel halo borders touched by
                            // uncovered dirty rects without re-hashing or
                            // re-blitting full cells already collected in Call 1.
                            CollectSubTileBlits(view.Width, view.Height, view.NativeFormat, scale, dstW, dstH, rawSpan,
                                                haloSubTileRects, blits, anyPending, anyMatched,
                                                /*clipToTouchedRects=*/true, /*appendToOutBlits=*/true,
                                                coveredSrcRects);
                            src.PendingSubTilePackRetry = src.PendingSubTilePackRetry || anyPending;
                        } else if (retryFullAtlas) {
                            src.PendingSubTilePackRetry = anyPending;
                        }
                        if (anyMatched) {
                            src.LastSubTileHadMatches = true;
                        }

                        InvalidateTextureL1ForExtraFrame(slotLastUsedPtr);
                        if (!scissorRects.empty() || !blits.empty()) {
                            PendingScaleForceJob job{};
                            job.SrcImageSlot = src.ImageSlot;
                            job.SrcSamplerSlot = SamplerSlot(srcSamplerKey);
                            job.SrcWidth = view.Width;
                            job.SrcHeight = view.Height;
                            job.DstWidth = dstW;
                            job.DstHeight = dstH;
                            job.MipLevels = slot.MipLevels;
                            job.IsDynamicSlot = true;
                            job.SkipUpscale = scissorRects.empty();
                            job.DynamicSlotIndex = slotIdx;
                            if (!scissorRects.empty()) {
                                const uint64_t dirtyCharge =
                                    dirtyPixels + ComputePicaScaleForceAreaMipPixels(dirtyPixels, slot.MipLevels);
                                if (advancedExtraBand) {
                                    mScaleForceBudget.RecordProgressiveDynamicPixels(dirtyCharge);
                                } else {
                                    mScaleForceBudget.RecordPixels(dirtyCharge);
                                }
                                ++mStats.ScaleForcePassesQueued;
                            }
                            job.ScissorRects = std::move(scissorRects);
                            job.SubTileBlits = std::move(blits);
                            mPendingScaleForceJobs.push_back(std::move(job));
                        }
                        ++mStats.ScaleForceIncrementalPasses;
                        ++mStats.ScaleForceDynamicReuses;
                        if (!src.PendingSubTilePackRetry && !src.ProgressiveRefresh.SeedPending() &&
                            src.DeferredDirtyXbrzSrcRects.empty()) {
                            InsertTextureL1(l1Slot, contentHash, l1Key, outHandle, nullptr, slotLastUsedPtr,
                                            isMultiLevel, outLodBiasQuarters);
                        }
                        return returnSlotOrDynamicSource();
                    }
                }
            }
        }
    }

    // Full refresh path (first frame, >25% dirty tiles, dock/undock resize,
    // level transition, wrap change, or pack generation change).
    const uint32_t fullBytes = static_cast<uint32_t>(static_cast<uint64_t>(view.Width) * view.Height * 4ULL);
    const bool doColdPackProbe =
        allowColdPackProbe && !src.LastRawValid && mFrameTexturePackActive && !mDumpTextures;
    void* stagingCpu = nullptr;
    DkGpuAddr stagingGpu = DK_GPU_ADDR_INVALID;
    DkMemBlock stagingBlock = nullptr;
    uint32_t stagingFlushOffset = 0U;
    if (fullBytes >= kTempStagingThresholdBytes || doColdPackProbe) {
        if (!AcquireLargeStaging(fullBytes, "dynamic atlas full staging", stagingCpu, stagingGpu, stagingBlock,
                                 &stagingFlushOffset)) {
            mScaleForceDynamicPool.InvalidateSlotContent(slotIdx);
            slot.Rendered = false;
            src.LastRawValid = false;
            src.ProgressiveRefresh.Reset();
            src.DeferredDirtyXbrzSrcRects.clear();
            return 0U;
        }
    } else {
        const StreamSpan span = mDevice->Stream(fullBytes, kStagingAlignment);
        if (span.Cpu == nullptr) {
            ++mStats.StreamFailures;
            mScaleForceDynamicPool.InvalidateSlotContent(slotIdx);
            slot.Rendered = false;
            src.LastRawValid = false;
            src.ProgressiveRefresh.Reset();
            src.DeferredDirtyXbrzSrcRects.clear();
            return 0U;
        }
        stagingCpu = span.Cpu;
        stagingGpu = span.Gpu;
    }
    if (!::Sm3dl::Renderer::DecodePicaTextureSubRectRgba8(
            view.NativeFormat, view.Width, view.Height, rawSpan, 0U, 0U, view.Width, view.Height,
            static_cast<uint8_t*>(stagingCpu), fullBytes)) {
        mScaleForceDynamicPool.InvalidateSlotContent(slotIdx);
        slot.Rendered = false;
        src.LastRawValid = false;
        src.ProgressiveRefresh.Reset();
        src.DeferredDirtyXbrzSrcRects.clear();
        return 0U;
    }
    if (doColdPackProbe) {
        auto& packRuntime = ::Sm3dl::Renderer::AzaharTexturePackRuntime::Instance();
        const PicaPackQuarantineKey qKey{
            view.PhysicalAddress, static_cast<uint16_t>(view.Width), static_cast<uint16_t>(view.Height),
            view.NativeFormat,
        };
        const ::Sm3dl::Renderer::AzaharTextureRequest coldReq{
            .Width = static_cast<uint16_t>(view.Width),
            .Height = static_cast<uint16_t>(view.Height),
            .NativeFormat = view.NativeFormat,
            .MipLevel = 0U,
            .NativeBytes = rawSpan,
            .NativeRgba8 = std::span<const uint8_t>(static_cast<const uint8_t*>(stagingCpu), fullBytes),
            .PrioritizeFront = false,
            .UiTexture = false,
            .SyncWaitMs = 0U,
        };
        auto coldRes = packRuntime.ResolveOrQueue(coldReq);
        coldRes = RetryPackWithLegacyHash(packRuntime, coldReq, view, /*uiTexture=*/false, coldReq.NativeRgba8,
                                          coldRes);
        TraceTexturePackResolve(view, /*ui=*/false, coldRes);
        if (coldRes.State == ::Sm3dl::Renderer::AzaharTextureResolveState::Ready ||
            coldRes.State == ::Sm3dl::Renderer::AzaharTextureResolveState::Pending ||
            coldRes.State == ::Sm3dl::Renderer::AzaharTextureResolveState::Unchanged) {
            mPackMissQuarantine.RecordHit(qKey);
            mScaleForceDynamicPool.InvalidateSlotContent(slotIdx);
            slot.Rendered = false;
            src.LastRawValid = false;
            src.ProgressiveRefresh.Reset();
            src.DeferredDirtyXbrzSrcRects.clear();
            return 0U;
        }
        mPackMissQuarantine.QuarantineImmediate(qKey, contentHash, mFrame);
    }
    if (stagingBlock != nullptr) {
        const uint32_t blockSize = dkMemBlockGetSize(stagingBlock);
        const uint32_t maxFlush = blockSize > stagingFlushOffset ? (blockSize - stagingFlushOffset) : 0U;
        const uint32_t flushBytes = std::min<uint32_t>(AlignUp(fullBytes, 64U), maxFlush);
        if (flushBytes != 0U) {
            dkMemBlockFlushCpuCache(stagingBlock, stagingFlushOffset, flushBytes);
        }
    }
    static_assert(kPicaScaleForceDynamicIdleFrames == kFramesInFlight,
                  "ScaleForce dynamic slot retirement must match Device::kFramesInFlight");
    // Drain prior Subch-0 TEX reads on this live dynamic source image before
    // Subch-4 copy-engine overwrites it in place.
    dkCmdBufBarrier(mDevice->Cmd(), DkBarrier_Full, 0U);
    mDevice->ClearRenderTargetDirty();
    mDevice->ClearCompressedTargetDirty();
    DkImageView srcView;
    dkImageViewDefaults(&srcView, &src.Image);
    srcView.mipLevelOffset = 0U;
    srcView.mipLevelCount = 1U;
    const DkCopyBuf copy = {stagingGpu, 0U, 0U};
    const DkImageRect fullImgRect = {0U, 0U, 0U, view.Width, view.Height, 1U};
    dkCmdBufCopyBufferToImage(mDevice->Cmd(), &copy, &srcView, &fullImgRect, 0U);
    mImageUploaded = true;
    mStats.TextureUploadBytes += fullBytes;

    src.LastRawBytes.assign(rawSpan.begin(), rawSpan.end());
    const size_t fullRefreshBasePages = baseBytes >> 12U;
    if (fullRefreshBasePages > 0U && view.Native4KPageHashes.size() >= fullRefreshBasePages) {
        src.Last4KPageHashes.assign(view.Native4KPageHashes.begin(),
                                    view.Native4KPageHashes.begin() +
                                        static_cast<std::ptrdiff_t>(fullRefreshBasePages));
    } else {
        src.Last4KPageHashes.clear();
    }
    src.Format = view.NativeFormat;
    src.LastRawValid = true;
    src.LastDirtyFrame = ~0ULL;
    src.DeferredDirtyXbrzSrcRects.clear();

    const bool opaqueBlackout = mScaleForceBudget.HiddenTransition();
    const uint32_t plannedBands = ComputeProgressiveAtlasBandCount(
        view.Width, view.Height, scale, mDocked, opaqueBlackout,
        opaqueBlackout ? 0U : mScaleForceBudget.MaxPixels());
    // For multi-band dynamic atlases (e.g. 1024x1024 -> 4096x4096), Frame 0
    // ALWAYS defers Band 0 GPU upscale and slices the 84 MiB Mip0..2 seed blit
    // across mip-aligned ~10.5 MiB strips (8 frames for 4096x4096) while
    // binding the already-complete 1024x1024 DynamicSource image until the
    // final seed strip completes, saturating each seed frame's ScaleForce
    // budget so static world ScaleForce passes defer cleanly.
    const bool deferBand0Upscale = plannedBands > 1U;

    InvalidateTextureL1ForExtraFrame(slotLastUsedPtr);
    if (deferBand0Upscale) {
        const ProgressiveSeedStrip strip0 =
            src.ProgressiveRefresh.BeginBandedSeed(view.Width, view.Height, scale, plannedBands, mFrame);
        src.PendingSubTilePackRetry = false;
        src.LastSubTileHadMatches = false;
        queueSeedStripJob(strip0);
    } else {
        const ProgressiveAtlasBand band0 =
            src.ProgressiveRefresh.Begin(view.Width, view.Height, scale, mDocked, mFrame, opaqueBlackout);
        std::vector<PendingSubTileBlit> blits;
        bool anyPending = false;
        bool anyMatched = false;
        const std::array<DirtyAtlasRect, 1U> bandSpan{band0.SrcRect};
        CollectSubTileBlits(view.Width, view.Height, view.NativeFormat, scale, dstW, dstH, rawSpan, bandSpan, blits,
                            anyPending, anyMatched);
        src.PendingSubTilePackRetry = anyPending;
        src.LastSubTileHadMatches = anyMatched;
        const uint64_t fullArea = static_cast<uint64_t>(dstW) * static_cast<uint64_t>(dstH);
        const uint64_t maxSingleFullXbrzPx =
            ComputeDynamicDirtyXbrzBudgetPixels(mScaleForceBudget, slot.MipLevels);
        if (!opaqueBlackout && band0.BandCount <= 1U && fullArea > maxSingleFullXbrzPx) {
            // Visible-frame full refresh of a medium dynamic atlas (e.g.
            // 256x256 -> 1024x1024 = 1 MiPx) that exceeds the live per-frame
            // xBRZ pixel cap: populate Mip 0..2 immediately via fast 2D linear
            // seed blit + HD sub-tiles (zero stale/black pixels), then upgrade
            // uncovered regions to crisp xBRZ progressively within budget.
            PendingScaleForceJob seedJob{};
            seedJob.SrcImageSlot = src.ImageSlot;
            seedJob.SrcSamplerSlot = SamplerSlot(srcSamplerKey);
            seedJob.SrcWidth = view.Width;
            seedJob.SrcHeight = view.Height;
            seedJob.DstWidth = dstW;
            seedJob.DstHeight = dstH;
            seedJob.MipLevels = slot.MipLevels;
            seedJob.IsDynamicSlot = true;
            seedJob.SkipUpscale = true;
            seedJob.SeedBlitFromDynamicSource = true;
            seedJob.DynamicSlotIndex = slotIdx;
            seedJob.SeedSrcRect = fullSrcRect;
            seedJob.SeedDstRect = {0U, 0U, dstW, dstH};
            mPendingScaleForceJobs.push_back(std::move(seedJob));
            std::vector<DirtyAtlasRect> coveredSrc;
            CollectCoveredSubTileSourceRects(blits, scale, coveredSrc);
            std::vector<DirtyAtlasRect> uncoveredFull;
            SubtractCoveredSourceRects(bandSpan, coveredSrc, uncoveredFull);
            MergeDeferredDirtyXbrzRects(src.DeferredDirtyXbrzSrcRects, uncoveredFull);
            if (!blits.empty()) {
                PendingScaleForceJob blitJob{};
                blitJob.SrcImageSlot = src.ImageSlot;
                blitJob.SrcSamplerSlot = SamplerSlot(srcSamplerKey);
                blitJob.SrcWidth = view.Width;
                blitJob.SrcHeight = view.Height;
                blitJob.DstWidth = dstW;
                blitJob.DstHeight = dstH;
                blitJob.MipLevels = slot.MipLevels;
                blitJob.IsDynamicSlot = true;
                blitJob.SkipUpscale = true;
                blitJob.DynamicSlotIndex = slotIdx;
                blitJob.SubTileBlits = std::move(blits);
                mPendingScaleForceJobs.push_back(std::move(blitJob));
            }
            mScaleForceBudget.RecordPixels(std::min(fullArea, mScaleForceBudget.MaxPixels()));
            ++mStats.ScaleForceIncrementalPasses;
        } else {
            PendingScaleForceJob job{};
            job.SrcImageSlot = src.ImageSlot;
            job.SrcSamplerSlot = SamplerSlot(srcSamplerKey);
            job.SrcWidth = view.Width;
            job.SrcHeight = view.Height;
            job.DstWidth = dstW;
            job.DstHeight = dstH;
            job.MipLevels = slot.MipLevels;
            job.IsDynamicSlot = true;
            job.DynamicSlotIndex = slotIdx;
            job.SeedBlitFromDynamicSource = band0.NeedsSeedBlit;
            if (band0.BandCount > 1U) {
                job.ScissorRects.push_back(band0.DstRect);
                const uint64_t bandArea = band0.DstRect.Area();
                mScaleForceBudget.RecordProgressiveDynamicPixels(
                    bandArea + ComputePicaScaleForceAreaMipPixels(bandArea, slot.MipLevels));
                ++mStats.ScaleForceIncrementalPasses;
            } else {
                mScaleForceBudget.RecordPixels(
                    fullArea + ComputePicaScaleForceMipPyramidPixels(dstW, dstH, slot.MipLevels));
            }
            job.SubTileBlits = std::move(blits);
            ++mStats.ScaleForcePassesQueued;
            mPendingScaleForceJobs.push_back(std::move(job));
        }
    }
    if (decision.Action == PicaScaleForceSlotAction::ReuseInPlace) {
        ++mStats.ScaleForceDynamicReuses;
    }
    if (!src.PendingSubTilePackRetry && !src.ProgressiveRefresh.Active() &&
        src.DeferredDirtyXbrzSrcRects.empty()) {
        InsertTextureL1(l1Slot, contentHash, l1Key, outHandle, nullptr, slotLastUsedPtr, isMultiLevel,
                        outLodBiasQuarters);
    }
    return returnSlotOrDynamicSource();
}

DkResHandle PicaResources::TryResolveGpuScaleForce(const Renderer3ds::PicaTextureView& view, uint64_t contentHash,
                                                   uint32_t srcImageSlot, uint64_t packSourceId,
                                                   bool colorTransformMatched, bool isReplacement, bool addrDynamic,
                                                   uint64_t** outLastUsedFrame, bool* outDeferred, bool is2dUi,
                                                   bool* multiLevelOut, bool smooth2dArtwork,
                                                   int8_t* samplerLodBiasQuartersOut,
                                                   const PicaImageKey* srcImageKey, uint8_t srcMipLevels,
                                                   bool srcImageCompressed, bool alphaTestCutout,
                                                   PicaAnisoClass anisoClass) {
    if (outLastUsedFrame != nullptr) {
        *outLastUsedFrame = nullptr;
    }
    if (outDeferred != nullptr) {
        *outDeferred = false;
    }
    if (mDevice == nullptr || srcImageSlot < kReservedImages || srcImageSlot >= kMaxImages ||
        view.Width < kPicaScaleForceMinDim || view.Height < kPicaScaleForceMinDim ||
        view.Width > kPicaScaleForceMaxDim || view.Height > kPicaScaleForceMaxDim) {
        return 0U;
    }
    const uint32_t scale =
        ResolveGpuScaleForceFactor(view.Width, view.Height, mDocked, mGpuScaleForceScaleOverride);
    const uint32_t dstW = static_cast<uint32_t>(view.Width) * scale;
    const uint32_t dstH = static_cast<uint32_t>(view.Height) * scale;
    const PicaSamplerKey srcSamplerKey = MakeScaleForceSourceSamplerKey(view);
    const uint8_t wrapFlags = PicaScaleForceWrapFlags(srcSamplerKey.WrapS, srcSamplerKey.WrapT);
    const bool useDynamicPool =
        view.Width > kPicaScaleForceDynamicDimThreshold || view.Height > kPicaScaleForceDynamicDimThreshold ||
        (addrDynamic && !isReplacement &&
         static_cast<uint32_t>(view.Width) * static_cast<uint32_t>(view.Height) >= 256U * 256U);
    const bool smoothWorld =
        ShouldUseSmoothWorldScaleForce(useDynamicPool, smooth2dArtwork, isReplacement, is2dUi);
    const uint32_t targetMipLevels =
        useDynamicPool ? 1U : ResolveScaleForceStaticMipLevels(dstW, dstH, is2dUi);
    const PicaSamplerKey outSamplerKey = MakeScaleForceOutputSamplerKey(
        view, dstW, dstH, targetMipLevels, /*dynamicAtlasLodBias=*/false, alphaTestCutout,
        mSamplerPolicy, anisoClass);
    if (multiLevelOut != nullptr && targetMipLevels > 1U) {
        *multiLevelOut = true;
    }
    if (samplerLodBiasQuartersOut != nullptr && targetMipLevels > 1U) {
        *samplerLodBiasQuartersOut = outSamplerKey.DrsLodBiasQuarters;
    }

    // Advances a single budgeted xBRZ pass (full target or one horizontal band
    // when the target exceeds the per-frame pixel budget). Returns true once
    // the final band is queued (ready to bind sfHandle), or false when deferred
    // so the caller draws the crisp native texture and retries next frame.
    const auto advanceTargetBands = [&](ScaleForceTarget& target, bool isDynamicSlot, size_t dynamicSlotIdx,
                                        const PicaScaleForceStaticKey& staticKey) -> bool {
        if (target.Rendered) {
            return true;
        }
        if (target.LastBandFrame == mFrame) {
            if (outDeferred != nullptr) {
                *outDeferred = true;
            }
            return false;
        }
        const bool isStaticWorld = !isDynamicSlot && !smooth2dArtwork;
        if (isStaticWorld &&
            ShouldDeferVisibleStaticScaleForce(mDocked, mScaleForceBudget.HiddenTransition(),
                                               mNativeTexCreateNsThisFrame, mGeometryUploadBytesThisFrame)) {
            if (outDeferred != nullptr) {
                *outDeferred = true;
            }
            return false;
        }
        const uint64_t maxBandPixels =
            isStaticWorld ? mScaleForceBudget.MaxStaticWorldPixels() : mScaleForceBudget.MaxPixels();
        uint32_t bandCount = target.BandCount;
        uint32_t nextBand = target.NextBand;
        if (bandCount == 0U || nextBand >= bandCount) {
            bandCount = ComputePicaScaleForceBandCount(dstW, dstH, scale, maxBandPixels);
            nextBand = 0U;
        }
        const PicaScaleForceBandRect rect = ComputePicaScaleForceBandRect(dstW, dstH, scale, nextBand, bandCount);
        const uint32_t completedBand = nextBand + 1U;
        const uint64_t mipPixels =
            (completedBand >= bandCount && target.MipLevels > 1U)
                ? ComputePicaScaleForceMipPyramidPixels(dstW, dstH, target.MipLevels)
                : 0U;
        const uint64_t passPixels = rect.Pixels() + mipPixels;
        const bool consumed = isStaticWorld ? mScaleForceBudget.TryConsumeStaticWorld(passPixels)
                                            : mScaleForceBudget.TryConsume(passPixels);
        if (!consumed) {
            if (outDeferred != nullptr) {
                *outDeferred = true;
            }
            return false;
        }
        PendingScaleForceJob job{};
        job.SrcImageSlot = srcImageSlot;
        job.SrcSamplerSlot = SamplerSlot(srcSamplerKey);
        job.SrcWidth = view.Width;
        job.SrcHeight = view.Height;
        job.DstWidth = dstW;
        job.DstHeight = dstH;
        job.Scale = static_cast<uint8_t>(scale);
        job.SrcMipLevels = srcMipLevels > 0U ? srcMipLevels : 1U;
        job.IsDynamicSlot = isDynamicSlot;
        job.Smooth2dArtwork = !isDynamicSlot && smooth2dArtwork;
        job.SmoothWorld = !isDynamicSlot && smoothWorld;
        job.HasSrcImageKey = (!isDynamicSlot && srcImageKey != nullptr);
        job.SrcImageCompressed = (!isDynamicSlot && srcImageCompressed);
        job.DynamicSlotIndex = dynamicSlotIdx;
        job.StaticKey = staticKey;
        if (job.HasSrcImageKey) {
            job.SrcImageKey = *srcImageKey;
        }
        if (bandCount > 1U) {
            job.ScissorRects.push_back({rect.X, rect.Y, rect.W, rect.H});
        }
        if (completedBand >= bandCount) {
            job.MipLevels = target.MipLevels;
            if (!isDynamicSlot && scale == 4U && job.MipLevels > 2U && job.SrcImageCompressed) {
                PicaSamplerKey nearestMip{};
                nearestMip.Mip = job.SrcMipLevels > 1U ? PicaMipFilter::Nearest : PicaMipFilter::None;
                nearestMip.MinLevel = 0U;
                nearestMip.MaxLevel = static_cast<uint8_t>(job.SrcMipLevels - 1U);
                job.SrcNearestMipSamplerSlot = SamplerSlot(nearestMip);
            }
        }
        mPendingScaleForceJobs.push_back(std::move(job));
        ++mStats.ScaleForcePassesQueued;
        target.LastBandFrame = mFrame;
        if (completedBand >= bandCount) {
            target.Rendered = true;
            target.BandCount = 0U;
            target.NextBand = 0U;
            return true;
        }
        target.BandCount = bandCount;
        target.NextBand = completedBand;
        if (outDeferred != nullptr) {
            *outDeferred = true;
        }
        return false;
    };

    const bool isStaticWorldTarget = !useDynamicPool && !smooth2dArtwork;
    const uint64_t initialMaxBandPixels =
        isStaticWorldTarget ? mScaleForceBudget.MaxStaticWorldPixels() : mScaleForceBudget.MaxPixels();
    const uint32_t initialBandCount =
        ComputePicaScaleForceBandCount(dstW, dstH, scale, initialMaxBandPixels);
    const uint64_t initialBandMipPixels =
        (initialBandCount <= 1U && targetMipLevels > 1U)
            ? ComputePicaScaleForceMipPyramidPixels(dstW, dstH, targetMipLevels)
            : 0U;
    const uint64_t initialBandPixels =
        ComputePicaScaleForceBandRect(dstW, dstH, scale, 0U, initialBandCount).Pixels() + initialBandMipPixels;

    if (useDynamicPool) {
        DkImageLayoutMaker sizeMaker;
        dkImageLayoutMakerDefaults(&sizeMaker, mDevice->Handle());
        sizeMaker.flags = DkImageFlags_UsageRender | DkImageFlags_Usage2DEngine;
        sizeMaker.format = DkImageFormat_RGBA8_Unorm;
        sizeMaker.dimensions[0] = dstW;
        sizeMaker.dimensions[1] = dstH;
        sizeMaker.mipLevels = 1U;
        if (PicaDekoTileHeightShift(dstH) != PicaDekoDefaultTileHeightShift(dstH)) {
            sizeMaker.flags |= DkImageFlags_CustomTileSize;
            sizeMaker.tileSize = static_cast<DkTileSize>(PicaDekoTileHeightShift(dstH));
        }
        DkImageLayout sizeLayout;
        dkImageLayoutInitialize(&sizeLayout, &sizeMaker);
        const uint64_t rawBytes = dkImageLayoutGetSize(&sizeLayout);
        const uint64_t requiredBytes =
            rawBytes > kImageSlabMaxAlloc
                ? static_cast<uint64_t>(AlignUp(static_cast<uint32_t>(rawBytes), DK_MEMBLOCK_ALIGNMENT))
                : rawBytes;
        const PicaScaleForceDynamicKey dynKey{view.PhysicalAddress, view.Width, view.Height, view.NativeFormat};
        // Fast check: if this dynamic texture is not already a clean cache hit
        // and the per-frame xBRZ pixel/pass budget is already full, defer
        // cleanly before mutating or allocating any dynamic slot.
        bool alreadyHitClean = false;
        for (size_t i = 0U; i < kPicaScaleForceDynamicMaxSlots; ++i) {
            const PicaScaleForceDynamicSlotMeta& meta = mScaleForceDynamicPool.Slot(i);
            if (meta.Allocated && meta.Key == dynKey && meta.DstWidth == dstW && meta.DstHeight == dstH &&
                meta.Rendered && meta.LastContentHash == contentHash && meta.LastPackSourceId == packSourceId &&
                meta.LastWrapFlags == wrapFlags && mScaleForceDynamicSlots[i].Rendered) {
                alreadyHitClean = true;
                break;
            }
        }
        if (!alreadyHitClean && !mScaleForceBudget.CanConsume(initialBandPixels)) {
            if (outDeferred != nullptr) {
                *outDeferred = true;
            }
            return 0U;
        }
        std::array<PicaScaleForceDynamicKey, kPicaScaleForceDynamicMaxSlots> prevKeys{};
        for (size_t i = 0U; i < kPicaScaleForceDynamicMaxSlots; ++i) {
            prevKeys[i] = mScaleForceDynamicPool.Slot(i).Key;
        }
        PicaScaleForceSlotDecision decision = mScaleForceDynamicPool.Acquire(
            dynKey, contentHash, packSourceId, wrapFlags, mFrame, dstW, dstH, requiredBytes);
        while (decision.Action == PicaScaleForceSlotAction::Unavailable &&
               requiredBytes <= mScaleForceDynamicPool.BudgetBytes() &&
               mScaleForceDynamicPool.TotalBytes() > mScaleForceDynamicPool.BudgetBytes() - requiredBytes) {
            const size_t evictIdx = mScaleForceDynamicPool.FindEvictableIdleSlot(mFrame);
            if (evictIdx >= kPicaScaleForceDynamicMaxSlots) {
                break;
            }
            InvalidateTextureL1ForExtraFrame(mScaleForceDynamicPool.MutableLastUsedFrame(evictIdx));
            const uint64_t evictFrame = std::min(mScaleForceDynamicPool.Slot(evictIdx).LastUsedFrame, mFrame);
            mScaleForceDynamicBytes -= std::min(mScaleForceDynamicBytes, mScaleForceDynamicSlots[evictIdx].Bytes);
            RetireScaleForceTarget(mScaleForceDynamicSlots[evictIdx], evictFrame);
            RetireDynamicSourceImage(mScaleForceDynamicSources[evictIdx], evictFrame);
            mScaleForceDynamicPool.ReleaseSlot(evictIdx);
            decision = mScaleForceDynamicPool.Acquire(dynKey, contentHash, packSourceId, wrapFlags, mFrame, dstW, dstH,
                                                      requiredBytes);
        }
        if (decision.Action == PicaScaleForceSlotAction::Unavailable ||
            decision.SlotIndex >= kPicaScaleForceDynamicMaxSlots) {
            if (outDeferred != nullptr) {
                *outDeferred = true;
            }
            return 0U;
        }
        ScaleForceTarget& slot = mScaleForceDynamicSlots[decision.SlotIndex];
        if (decision.Action == PicaScaleForceSlotAction::HitClean) {
            slot.LastUsedFrame = mFrame;
            if (!slot.Rendered) {
                if (!advanceTargetBands(slot, /*isDynamicSlot=*/true, decision.SlotIndex, {})) {
                    return 0U;
                }
            } else {
                ++mStats.ScaleForceCacheHits;
            }
            if (outLastUsedFrame != nullptr) {
                *outLastUsedFrame = mScaleForceDynamicPool.MutableLastUsedFrame(decision.SlotIndex);
            }
            return dkMakeTextureHandle(slot.ImageSlot, SamplerSlot(outSamplerKey));
        }
        if (decision.Action == PicaScaleForceSlotAction::ReuseInPlace) {
            InvalidateTextureL1ForExtraFrame(mScaleForceDynamicPool.MutableLastUsedFrame(decision.SlotIndex));
            // Only clear dirty-tile shadow state when a different atlas takes
            // over this slot; never wipe an active same-key dirty-tile shadow.
            if (!(prevKeys[decision.SlotIndex] == dynKey)) {
                mScaleForceDynamicSources[decision.SlotIndex].LastRawValid = false;
                mScaleForceDynamicSources[decision.SlotIndex].ProgressiveRefresh.Reset();
                mScaleForceDynamicSources[decision.SlotIndex].DeferredDirtyXbrzSrcRects.clear();
            }
            slot.LastUsedFrame = mFrame;
            slot.ColorTransformMatched = colorTransformMatched;
            slot.Rendered = false;
            slot.BandCount = 0U;
            slot.NextBand = 0U;
            slot.LastBandFrame = ~0ULL;
            ++mStats.ScaleForceDynamicReuses;
            if (!advanceTargetBands(slot, /*isDynamicSlot=*/true, decision.SlotIndex, {})) {
                return 0U;
            }
            if (outLastUsedFrame != nullptr) {
                *outLastUsedFrame = mScaleForceDynamicPool.MutableLastUsedFrame(decision.SlotIndex);
            }
            return dkMakeTextureHandle(slot.ImageSlot, SamplerSlot(outSamplerKey));
        }
        if (decision.ReplacesExistingAllocation) {
            InvalidateTextureL1ForExtraFrame(mScaleForceDynamicPool.MutableLastUsedFrame(decision.SlotIndex));
            const uint64_t evictFrame = std::min(mScaleForceDynamicPool.Slot(decision.SlotIndex).LastUsedFrame, mFrame);
            mScaleForceDynamicBytes -= std::min(mScaleForceDynamicBytes, slot.Bytes);
            RetireScaleForceTarget(slot, evictFrame);
            RetireDynamicSourceImage(mScaleForceDynamicSources[decision.SlotIndex], evictFrame);
        }
        // Construct in-place inside fixed std::array mScaleForceDynamicSlots so
        // slot.Image keeps an immutable address for its entire lifetime.
        if (!CreateScaleForceTarget(slot, dstW, dstH)) {
            if (decision.ReplacesExistingAllocation) {
                mScaleForceDynamicPool.ReleaseSlot(decision.SlotIndex);
                mStats.ScaleForceBytes = mScaleForceDynamicBytes + mScaleForceDynamicSourceBytes +
                                         mScaleForceStaticBytes + mSubTilePackImageBytes;
            }
            return 0U;
        }
        mScaleForceDynamicSources[decision.SlotIndex].LastRawValid = false;
        slot.LastUsedFrame = mFrame;
        slot.ColorTransformMatched = colorTransformMatched;
        slot.Rendered = false;
        mScaleForceDynamicBytes += slot.Bytes;
        mScaleForceDynamicPool.CommitAllocation(decision.SlotIndex, dynKey, contentHash, packSourceId, wrapFlags,
                                                mFrame, dstW, dstH, slot.Bytes);
        mStats.ScaleForceBytes = mScaleForceDynamicBytes + mScaleForceDynamicSourceBytes + mScaleForceStaticBytes +
                                 mSubTilePackImageBytes;
        if (!advanceTargetBands(slot, /*isDynamicSlot=*/true, decision.SlotIndex, {})) {
            return 0U;
        }
        if (outLastUsedFrame != nullptr) {
            *outLastUsedFrame = mScaleForceDynamicPool.MutableLastUsedFrame(decision.SlotIndex);
        }
        return dkMakeTextureHandle(slot.ImageSlot, SamplerSlot(outSamplerKey));
    }

    const PicaScaleForceStaticKey staticKey{
        contentHash, packSourceId, view.Width, view.Height, view.NativeFormat, wrapFlags,
        static_cast<uint8_t>(scale), smooth2dArtwork, smoothWorld,
    };
    if (const auto found = mScaleForceStatic.find(staticKey); found != mScaleForceStatic.end()) {
        ScaleForceTarget& entry = found->second;
        entry.LastUsedFrame = mFrame;
        if (!entry.Rendered) {
            entry.ColorTransformMatched = colorTransformMatched;
            if (!advanceTargetBands(entry, /*isDynamicSlot=*/false, 0U, staticKey)) {
                return 0U;
            }
        } else {
            ++mStats.ScaleForceCacheHits;
        }
        if (outLastUsedFrame != nullptr) {
            *outLastUsedFrame = &entry.LastUsedFrame;
        }
        return dkMakeTextureHandle(entry.ImageSlot, SamplerSlot(outSamplerKey));
    }

    if (isStaticWorldTarget &&
        ShouldDeferVisibleStaticScaleForce(mDocked, mScaleForceBudget.HiddenTransition(),
                                           mNativeTexCreateNsThisFrame, mGeometryUploadBytesThisFrame)) {
        if (outDeferred != nullptr) {
            *outDeferred = true;
        }
        return 0U;
    }

    const bool canConsumeStaticInitial = isStaticWorldTarget
                                             ? mScaleForceBudget.CanConsumeStaticWorld(initialBandPixels)
                                             : mScaleForceBudget.CanConsume(initialBandPixels);
    if (!canConsumeStaticInitial) {
        if (outDeferred != nullptr) {
            *outDeferred = true;
        }
        return 0U;
    }

    const uint64_t estBytes =
        static_cast<uint64_t>(dstW) * static_cast<uint64_t>(dstH) * (targetMipLevels > 1U ? 6ULL : 4ULL);
    if (mScaleForceStaticBytes + estBytes > kPicaScaleForceStaticBudgetBytes ||
        mScaleForceStatic.size() >= kPicaScaleForceStaticMaxEntries) {
        EvictScaleForceStatic();
        if (mScaleForceStaticBytes + estBytes > kPicaScaleForceStaticBudgetBytes ||
            mScaleForceStatic.size() >= kPicaScaleForceStaticMaxEntries) {
            if (outDeferred != nullptr) {
                *outDeferred = true;
            }
            return 0U;
        }
    }
    // Construct in-place inside node-based std::unordered_map mScaleForceStatic
    // so inserted->second.Image stays pointer-stable across future insertions.
    const auto [inserted, emplaced] = mScaleForceStatic.try_emplace(staticKey);
    if (!emplaced) {
        return 0U;
    }
    if (!CreateScaleForceTarget(inserted->second, dstW, dstH, targetMipLevels)) {
        mScaleForceStatic.erase(inserted);
        return 0U;
    }
    inserted->second.LastUsedFrame = mFrame;
    inserted->second.ColorTransformMatched = colorTransformMatched;
    inserted->second.Rendered = false;
    mScaleForceStaticBytes += inserted->second.Bytes;
    mStats.ScaleForceStaticEntries = mScaleForceStatic.size();
    mStats.ScaleForceBytes = mScaleForceDynamicBytes + mScaleForceDynamicSourceBytes + mScaleForceStaticBytes +
                             mSubTilePackImageBytes;
    if (!advanceTargetBands(inserted->second, /*isDynamicSlot=*/false, 0U, staticKey)) {
        return 0U;
    }
    if (outLastUsedFrame != nullptr) {
        *outLastUsedFrame = &inserted->second.LastUsedFrame;
    }
    return dkMakeTextureHandle(inserted->second.ImageSlot, SamplerSlot(outSamplerKey));
}

DkResHandle PicaResources::TextureHandle(const Renderer3ds::PicaTextureView& view, bool is2dUi,
                                         bool allowWorldUpscale, bool* multiLevelReplacementOut,
                                         bool isBumpMap, bool isSoftTranslucentVfx,
                                         bool isAlphaTestDissolve,
                                         int8_t* samplerLodBiasQuartersOut,
                                         bool* opaqueAlphaOut) {
    if (multiLevelReplacementOut != nullptr) {
        *multiLevelReplacementOut = false;
    }
    if (samplerLodBiasQuartersOut != nullptr) {
        *samplerLodBiasQuartersOut = 0;
    }
    if (opaqueAlphaOut != nullptr) {
        *opaqueAlphaOut = false;
    }
    const auto publishOpaque = [&](bool textureOpaque) noexcept {
        if (opaqueAlphaOut != nullptr) {
            *opaqueAlphaOut =
                IsPicaSampledTextureAlphaOpaque(textureOpaque, view.NativeWrapS, view.NativeWrapT, view.BorderColor);
        }
    };
    const DkResHandle fallback = dkMakeTextureHandle(kFallbackColorImage, kNearestSampler);
    const uint64_t contentHash = view.NativeContentHashAvailable ? view.NativeContentHash : HashBytes(view.NativeBytes);
    const uint32_t levels = Sm3dl::PicaTextureMipCount(view.Width, view.Height, view.MaxMipLevel);
    const PicaWrap wrapS = MapPicaWrap(view.NativeWrapS);
    const PicaWrap wrapT = MapPicaWrap(view.NativeWrapT);
    const bool unsupportedWrap = (wrapS == PicaWrap::Unsupported || wrapT == PicaWrap::Unsupported);
    const bool isPointSampled = !view.MinLinear && !view.MagLinear;
    const bool allowLargeUnreplaced2d =
        mFrameGpuScaleForceLarge2dActive && levels == 1U && view.MinMipLevel == 0U && !unsupportedWrap;
    const bool wantGpuScaleForceBase = ShouldGpuScaleForceTexture(
        mFrameGpuScaleForceActive && view.MinMipLevel == 0U, is2dUi, /*isRenderTarget=*/false, view.Width, view.Height,
        /*hasReplacement=*/false, 0U, 0U, allowLargeUnreplaced2d, view.NativeFormat, /*isDynamic=*/false, levels,
        isBumpMap, isSoftTranslucentVfx, isAlphaTestDissolve, isPointSampled);
    const bool smooth2dArtworkBase = ShouldUseSmooth2dArtworkScaleForce(
        mFrameGpuScaleForceActive && view.MinMipLevel == 0U, is2dUi, /*isRenderTarget=*/false, view.Width, view.Height,
        /*hasReplacement=*/false, allowLargeUnreplaced2d, view.NativeFormat, /*isDynamic=*/false, levels, isBumpMap,
        isPointSampled);
    uint32_t upscaleFactor = 1U;
    bool isWorldUpscale = false;
    if (mFrameUiUpscaleActive && !isBumpMap && !unsupportedWrap && !(is2dUi && wantGpuScaleForceBase)) {
        if (is2dUi) {
            if (!isPointSampled) {
                upscaleFactor = Sm3dl::PicaUiUpscaleFactor(view.Width, view.Height, levels, view.NativeFormat);
            }
        } else if (allowWorldUpscale && view.PhysicalAddress != 0U) {
            upscaleFactor = Sm3dl::PicaWorldUpscaleFactor(view.Width, view.Height, levels, view.NativeFormat);
            isWorldUpscale = upscaleFactor > 1U;
        }
    }
    const bool wantUpscale = upscaleFactor > 1U;
    const bool wantUiUpscale = wantUpscale && !isWorldUpscale;
    const bool isAlphaAtlas = IsPicaAlphaAtlasFormat(view.NativeFormat);
    const PicaAnisoClass anisoClass = ClassifyPicaAniso(
        view.Slot, is2dUi, isAlphaTestDissolve, isSoftTranslucentVfx, isAlphaAtlas,
        std::min<uint32_t>(view.Width, view.Height));
    const auto effectiveCutout = [&](bool opaqueAlpha) noexcept -> bool {
        return EffectivePicaAlphaTestCutout(isAlphaTestDissolve, opaqueAlpha);
    };
    const auto effectiveAniso = [&](bool opaqueAlpha) noexcept -> PicaAnisoClass {
        return PromotePicaAnisoForOpaqueAlpha(anisoClass, view.Slot, isAlphaTestDissolve, opaqueAlpha);
    };
    const uint8_t upscaleModeCode =
        wantGpuScaleForceBase ? 3U : (wantUpscale ? (isWorldUpscale ? 2U : 1U) : 0U);
    const bool nativeBumpMipBoost = isBumpMap && levels > 1U;
    const uint8_t textureKeyUpscaleMode = PackPicaTextureKeyMode(
        upscaleModeCode, anisoClass, smooth2dArtworkBase, nativeBumpMipBoost, isAlphaTestDissolve, is2dUi);
    const PicaTextureKey key = MakePicaTextureKey(view, contentHash, textureKeyUpscaleMode);
    const size_t l1Slot = TextureL1Index(contentHash, key);
    {
        TextureL1Set& set = mTextureL1[l1Slot];
        for (size_t w = 0U; w < kTextureL1Ways; ++w) {
            if (set.Hashes[w] == contentHash && set.Ways[w].Valid && set.Ways[w].Key == key) {
                if (set.Ways[w].Entry != nullptr) {
                    set.Ways[w].Entry->LastUsedFrame = mFrame;
                    if (set.Ways[w].Entry->PackSourceId != 0U && set.Ways[w].Entry->ReplacementLevels > 1U) {
                        if (multiLevelReplacementOut != nullptr) {
                            *multiLevelReplacementOut = true;
                        }
                        if (samplerLodBiasQuartersOut != nullptr) {
                            *samplerLodBiasQuartersOut = set.Ways[w].MultiLevel
                                ? set.Ways[w].SamplerLodBiasQuarters
                                : (set.Ways[w].Entry->LastSamplerValid
                                       ? set.Ways[w].Entry->LastSamplerKey.DrsLodBiasQuarters
                                       : int8_t{0});
                        }
                    }
                }
                if (set.Ways[w].MultiLevel) {
                    if (multiLevelReplacementOut != nullptr) {
                        *multiLevelReplacementOut = true;
                    }
                    if (samplerLodBiasQuartersOut != nullptr) {
                        *samplerLodBiasQuartersOut = set.Ways[w].SamplerLodBiasQuarters;
                    }
                }
                if (set.Ways[w].ExtraLastUsedFrame != nullptr) {
                    *set.Ways[w].ExtraLastUsedFrame = mFrame;
                }
                publishOpaque(set.Ways[w].OpaqueAlpha);
                return set.Ways[w].Handle;
            }
        }
    }
    const bool packActive = mFrameTexturePackActive;
    const PicaSamplerKey samplerKey = MakePicaNativeSamplerKey(view, levels, isBumpMap, anisoClass);
    const PicaImageKey imageKey = MakePicaImageKey(view, contentHash, levels, samplerKey.MinLevel, samplerKey.MaxLevel);
    const PicaTextureAddressKey addrKey =
        MakePicaTextureAddressKey(view, levels, samplerKey.MinLevel, samplerKey.MaxLevel);
    bool worldAddrDynamic = false;
    bool worldAddrStable = false;
    const bool trackMediumScaleForceDynamic =
        wantGpuScaleForceBase && view.PhysicalAddress != 0U && view.Width <= kPicaScaleForceDynamicDimThreshold &&
        view.Height <= kPicaScaleForceDynamicDimThreshold &&
        (is2dUi || static_cast<uint32_t>(view.Width) * static_cast<uint32_t>(view.Height) >= 256U * 256U);
    if (isWorldUpscale || trackMediumScaleForceDynamic) {
        auto& stability = mAddressStability[addrKey];
        ObservePicaAddressStability(stability, contentHash, mFrame);
        worldAddrDynamic = IsPicaAddressDynamic(stability, mFrame);
        worldAddrStable = IsPicaAddressStableForWorldUpscale(stability, contentHash, mFrame);
    }
    auto maybeScaleForceReplacement = [&](Texture& replTex, DkResHandle replHandle, bool canInsertL1) -> DkResHandle {
        if (replHandle == 0U) {
            return 0U;
        }
        const bool replMultiLevel = replTex.PackSourceId != 0U && replTex.ReplacementLevels > 1U;
        const int8_t replLodBiasQuarters =
            (replMultiLevel && replTex.LastSamplerValid) ? replTex.LastSamplerKey.DrsLodBiasQuarters : int8_t{0};
        if (replMultiLevel) {
            if (multiLevelReplacementOut != nullptr) {
                *multiLevelReplacementOut = true;
            }
            if (samplerLodBiasQuartersOut != nullptr) {
                *samplerLodBiasQuartersOut = replLodBiasQuarters;
            }
        }
        bool sfDeferred = false;
        const bool effCutout = effectiveCutout(replTex.OpaqueAlpha);
        const PicaAnisoClass effAniso = effectiveAniso(replTex.OpaqueAlpha);
        if (ShouldGpuScaleForceTexture(mFrameGpuScaleForceActive && view.MinMipLevel == 0U, is2dUi,
                                       /*isRenderTarget=*/false, view.Width, view.Height, /*hasReplacement=*/true,
                                       replTex.ReplacementWidth, replTex.ReplacementHeight,
                                       allowLargeUnreplaced2d, view.NativeFormat, /*isDynamic=*/false, levels,
                                       isBumpMap, isSoftTranslucentVfx, effCutout, isPointSampled)) {
            uint64_t* sfLastUsed = nullptr;
            bool sfMultiLevel = false;
            int8_t sfLodBiasQuarters = 0;
            const PicaImageKey replSrcKey = MakePicaReplacementImageKey(view, contentHash);
            const uint8_t replSrcMips = replTex.MipLevels > 0U ? replTex.MipLevels : 1U;
            const bool replSrcCompressed = (replTex.Format != DkImageFormat_RGBA8_Unorm);
            if (const DkResHandle sfHandle = TryResolveGpuScaleForce(
                    view, contentHash, replTex.ImageSlot, replTex.PackSourceId, replTex.ColorTransformMatched,
                    /*isReplacement=*/true, /*addrDynamic=*/false, &sfLastUsed, &sfDeferred, is2dUi,
                    &sfMultiLevel, /*smooth2dArtwork=*/false, &sfLodBiasQuarters,
                    &replSrcKey, replSrcMips, replSrcCompressed, effCutout, effAniso)) {
                if (sfMultiLevel) {
                    if (multiLevelReplacementOut != nullptr) {
                        *multiLevelReplacementOut = true;
                    }
                    if (samplerLodBiasQuartersOut != nullptr) {
                        *samplerLodBiasQuartersOut = sfLodBiasQuarters;
                    }
                }
                if (canInsertL1 && !(packActive && replTex.PackPending)) {
                    InsertTextureL1(l1Slot, contentHash, key, sfHandle, &replTex, sfLastUsed, sfMultiLevel,
                                    sfMultiLevel ? sfLodBiasQuarters : int8_t{0});
                }
                publishOpaque(replTex.OpaqueAlpha);
                return sfHandle;
            }
        }
        if (canInsertL1 && !sfDeferred && !(packActive && replTex.PackPending)) {
            InsertTextureL1(l1Slot, contentHash, key, replHandle, &replTex, nullptr, replMultiLevel,
                            replLodBiasQuarters);
        }
        publishOpaque(replTex.OpaqueAlpha);
        return replHandle;
    };
    auto maybeScaleForceNative = [&](Texture& nativeTex, DkResHandle nativeHandle) -> DkResHandle {
        bool sfDeferred = false;
        if (wantGpuScaleForceBase && !(is2dUi && worldAddrDynamic) &&
            !(packActive && nativeTex.PackPending) &&
            nativeTex.ImageSlot != kFallbackColorImage) {
            uint64_t* sfLastUsed = nullptr;
            bool sfMultiLevel = false;
            int8_t sfLodBiasQuarters = 0;
            const uint8_t nativeSrcMips = static_cast<uint8_t>(std::min<uint32_t>(
                nativeTex.MipLevels > 0U ? nativeTex.MipLevels : levels,
                static_cast<uint32_t>(samplerKey.MaxLevel - samplerKey.MinLevel + 1U)));
            const bool nativeSrcCompressed = (nativeTex.Format != DkImageFormat_RGBA8_Unorm);
            if (const DkResHandle sfHandle = TryResolveGpuScaleForce(
                    view, contentHash, nativeTex.ImageSlot, /*packSourceId=*/0U, nativeTex.ColorTransformMatched,
                    /*isReplacement=*/false, worldAddrDynamic, &sfLastUsed, &sfDeferred, is2dUi,
                    &sfMultiLevel, smooth2dArtworkBase, &sfLodBiasQuarters,
                    &imageKey, nativeSrcMips, nativeSrcCompressed, effectiveCutout(nativeTex.OpaqueAlpha),
                    effectiveAniso(nativeTex.OpaqueAlpha))) {
                if (sfMultiLevel) {
                    if (multiLevelReplacementOut != nullptr) {
                        *multiLevelReplacementOut = true;
                    }
                    if (samplerLodBiasQuartersOut != nullptr) {
                        *samplerLodBiasQuartersOut = sfLodBiasQuarters;
                    }
                }
                InsertTextureL1(l1Slot, contentHash, key, sfHandle, &nativeTex, sfLastUsed, sfMultiLevel,
                                sfMultiLevel ? sfLodBiasQuarters : int8_t{0});
                publishOpaque(nativeTex.OpaqueAlpha);
                return sfHandle;
            }
        }
        if (nativeBumpMipBoost) {
            if (multiLevelReplacementOut != nullptr) {
                *multiLevelReplacementOut = true;
            }
            if (samplerLodBiasQuartersOut != nullptr) {
                *samplerLodBiasQuartersOut = samplerKey.DrsLodBiasQuarters;
            }
        }
        if (!sfDeferred && !(packActive && nativeTex.PackPending) &&
            (!wantUpscale || nativeTex.UpscaleFailed || worldAddrDynamic)) {
            InsertTextureL1(l1Slot, contentHash, key, nativeHandle, &nativeTex, nullptr,
                            nativeBumpMipBoost, nativeBumpMipBoost ? samplerKey.DrsLodBiasQuarters : int8_t{0});
        }
        publishOpaque(nativeTex.OpaqueAlpha);
        return nativeHandle;
    };
    // The handle of an entry that already holds a pack replacement.
    auto replacementEntryHandle = [&](Texture& entry) -> DkResHandle {
        const PicaSamplerKey replSamplerKey = MakePicaReplacementSamplerKey(
            view, entry.ReplacementWidth, entry.ReplacementHeight, entry.ReplacementLevels, mSamplerPolicy,
            effectiveAniso(entry.OpaqueAlpha), effectiveCutout(entry.OpaqueAlpha), is2dUi);
        uint32_t samplerSlot = 0U;
        if (entry.LastSamplerValid && entry.LastSamplerKey == replSamplerKey) {
            samplerSlot = entry.LastSamplerSlot;
        } else {
            samplerSlot = SamplerSlot(replSamplerKey);
            entry.LastSamplerKey = replSamplerKey;
            entry.LastSamplerSlot = samplerSlot;
            entry.LastSamplerValid = true;
        }
        return maybeScaleForceReplacement(entry, dkMakeTextureHandle(entry.ImageSlot, samplerSlot),
                                          /*canInsertL1=*/false);
    };
    const PicaPackQuarantineKey packQuarantineKey{
        view.PhysicalAddress, static_cast<uint16_t>(view.Width), static_cast<uint16_t>(view.Height),
        view.NativeFormat,
    };
    const auto recordPackOutcome = [&](const ::Sm3dl::Renderer::AzaharTextureResolveResult& res) noexcept {
        if (mDumpTextures) {
            return;
        }
        if (res.State == ::Sm3dl::Renderer::AzaharTextureResolveState::Missing ||
            res.State == ::Sm3dl::Renderer::AzaharTextureResolveState::Failed) {
            mPackMissQuarantine.RecordMiss(packQuarantineKey, contentHash, mFrame);
        } else if (res.State == ::Sm3dl::Renderer::AzaharTextureResolveState::Ready ||
                   res.State == ::Sm3dl::Renderer::AzaharTextureResolveState::Pending ||
                   res.State == ::Sm3dl::Renderer::AzaharTextureResolveState::Unchanged) {
            mPackMissQuarantine.RecordHit(packQuarantineKey);
        }
    };
    // Incremental dirty-tile dynamic atlas fast path: intercepts large (>512)
    // and rapidly mutating unmipmapped atlases BEFORE full-atlas CPU decode
    // and 4 MiB DkImage churn, decoding/uploading/xBRZ-shading ONLY dirty 8x8
    // tiles (with 2-texel halo) and compositing any matched HD pack sub-tiles.
    {
        const auto& ctHooks = ::Sm3dl::Renderer::GetTextureColorTransformHooks();
        const bool ctActiveForDynamic =
            ctHooks.Active() && (ctHooks.HasActiveTransform == nullptr || ctHooks.HasActiveTransform());
        const bool dirtyDynamicEligible =
            wantGpuScaleForceBase && !unsupportedWrap && !mDumpTextures && !ctActiveForDynamic &&
            ClassifyPicaTexture(view) == PicaTextureUse::Color && levels == 1U && view.PhysicalAddress != 0U &&
            IsDirtyTileAtlasFormatSupported(view.NativeFormat) && (view.Width % kDirtyAtlasTileSize) == 0U &&
            (view.Height % kDirtyAtlasTileSize) == 0U &&
            (view.Width > kPicaScaleForceDynamicDimThreshold || view.Height > kPicaScaleForceDynamicDimThreshold ||
             (worldAddrDynamic &&
              static_cast<uint32_t>(view.Width) * static_cast<uint32_t>(view.Height) >= 256U * 256U));
        if (dirtyDynamicEligible) {
            const PicaScaleForceDynamicKey dynKey{
                view.PhysicalAddress, static_cast<uint16_t>(view.Width), static_cast<uint16_t>(view.Height),
                view.NativeFormat,
            };
            bool hasActiveDirtySlot = false;
            for (size_t i = 0U; i < kPicaScaleForceDynamicMaxSlots; ++i) {
                const PicaScaleForceDynamicSlotMeta& meta = mScaleForceDynamicPool.Slot(i);
                const ScaleForceDynamicSource& dsrc = mScaleForceDynamicSources[i];
                if (meta.Allocated && meta.Key == dynKey &&
                    ((dsrc.LastRawValid && dsrc.Width == view.Width && dsrc.Height == view.Height &&
                      dsrc.Format == view.NativeFormat) ||
                     meta.Rendered)) {
                    hasActiveDirtySlot = true;
                    break;
                }
            }
            const bool alreadyHasFullReplacement =
                packActive && !hasActiveDirtySlot &&
                mTextures.find(MakePicaReplacementImageKey(view, contentHash)) != mTextures.end();
            if (!alreadyHasFullReplacement) {
                DirtyTilePackGateContext gateCtx{};
                gateCtx.PackActive = packActive;
                gateCtx.HasActiveDirtySlot = hasActiveDirtySlot;
                gateCtx.HasSubTileRules =
                    mSubTileIndex.HasRulesForAtlas(view.Width, view.Height, view.NativeFormat);
                gateCtx.IsLargeUnmipmappedAtlas =
                    (view.Width >= 1024U && view.Height >= 1024U && levels == 1U);
                gateCtx.AddrSeenMutating = worldAddrDynamic;
                if (packActive) {
                    auto& packRuntime = ::Sm3dl::Renderer::AzaharTexturePackRuntime::Instance();
                    gateCtx.PackIndexReady = packRuntime.IsIndexReady();
                    if (gateCtx.PackIndexReady) {
                        gateCtx.PackHasIndexedTextures = packRuntime.HasIndexedTextures();
                        gateCtx.PackMayHaveAnyTexture =
                            gateCtx.PackHasIndexedTextures &&
                            packRuntime.MayHaveAnyTexture(static_cast<uint16_t>(view.Width),
                                                          static_cast<uint16_t>(view.Height), view.NativeFormat);
                        gateCtx.PackModernOnly =
                            packRuntime.PackUsesNewHash() && !packRuntime.PackHasLegacyTextures();
                        gateCtx.QuarantineSkipsLookup =
                            mPackMissQuarantine.ShouldSkipPackLookup(packQuarantineKey, mFrame);
                    }
                }
                const DirtyTilePackGateDecision gate = PlanDirtyTileAtlasPackGate(gateCtx);
                bool enterDirty = false;
                bool coldProbe = false;
                if (gate == DirtyTilePackGateDecision::EnterDirtyTileDirect) {
                    enterDirty = true;
                } else if (gate == DirtyTilePackGateDecision::EnterDirtyTileWithColdProbe) {
                    enterDirty = true;
                    coldProbe = true;
                } else if (gate == DirtyTilePackGateDecision::ProbeModernThenDirtyTile) {
                    auto& packRuntime = ::Sm3dl::Renderer::AzaharTexturePackRuntime::Instance();
                    const size_t baseBytes = PicaBaseLevelBytes(view.NativeFormat, view.Width, view.Height);
                    if (baseBytes != 0U && baseBytes <= view.NativeBytes.size()) {
                        const ::Sm3dl::Renderer::AzaharTextureRequest probeReq{
                            .Width = static_cast<uint16_t>(view.Width),
                            .Height = static_cast<uint16_t>(view.Height),
                            .NativeFormat = view.NativeFormat,
                            .MipLevel = 0U,
                            .NativeBytes = view.NativeBytes.first(baseBytes),
                            .NativeRgba8 = {},
                            .PrioritizeFront = false,
                            .UiTexture = false,
                            .SyncWaitMs = 0U,
                        };
                        const auto probeRes = packRuntime.ResolveOrQueue(probeReq);
                        if (probeRes.State == ::Sm3dl::Renderer::AzaharTextureResolveState::Missing ||
                            probeRes.State == ::Sm3dl::Renderer::AzaharTextureResolveState::Failed) {
                            if (gateCtx.IsLargeUnmipmappedAtlas || gateCtx.AddrSeenMutating) {
                                mPackMissQuarantine.QuarantineImmediate(packQuarantineKey, contentHash, mFrame);
                            } else {
                                recordPackOutcome(probeRes);
                            }
                            enterDirty = true;
                        } else {
                            recordPackOutcome(probeRes);
                        }
                    }
                }
                if (enterDirty) {
                    if (const DkResHandle dirtyHandle = TryResolveDirtyTileDynamicAtlas(
                            view, contentHash, l1Slot, key, coldProbe, multiLevelReplacementOut,
                            samplerLodBiasQuartersOut, anisoClass)) {
                        return dirtyHandle;
                    }
                }
            }
        }
    }
    auto tryResolvePendingPack = [&](Texture& entry) -> DkResHandle {
        if (!packActive || !entry.PackPending) {
            return 0U;
        }
        ScopedTextureCreateTimer packTimer{mTextureCreateTimerActive, mStats.TextureCreateNanoseconds};
        auto& packRuntime = ::Sm3dl::Renderer::AzaharTexturePackRuntime::Instance();
        const bool opaqueBlackout = Deko3dOpaqueBlackoutActive();
        const bool curtainHdDrain = CurtainHdDrainActive() && opaqueBlackout;
        const bool curtainDrain = packRuntime.TransitionCurtainDrainActive();
        const bool hiddenTransitionSync = packRuntime.SceneTransitionUploadBoost();
        const bool transitionSync = hiddenTransitionSync || curtainDrain || curtainHdDrain;
        const bool transitionBlockingWait = !curtainDrain && packRuntime.SceneTransitionBlockingWait();
        const bool preferSyncPack = packRuntime.PreferSyncUiPackDecode();
        const bool syncWaitBootPrewarmOnly = false;
        if (entry.PackNeedsResolve) {
            if (!packRuntime.IsIndexReady()) {
                NotePackPendingThisFrame();
                return 0U;
            }
            if (!packRuntime.HasIndexedTextures() ||
                (!mDumpTextures &&
                 (!packRuntime.MayHaveAnyTexture(static_cast<uint16_t>(view.Width),
                                                 static_cast<uint16_t>(view.Height),
                                                 view.NativeFormat) ||
                  mPackMissQuarantine.ShouldSkipPackLookup(packQuarantineKey, mFrame)))) {
                entry.PackNeedsResolve = false;
                entry.PackPending = false;
                return 0U;
            }
            // Pace deferred texture-pack hashing across frames so finishing
            // background pack indexing never stalls rendering with a burst of
            // synchronous base-level decodes on one frame. Modern hash-only
            // packs hash raw PICA bytes in microseconds without CPU decode.
            const bool modernOnlyPack =
                packRuntime.PackUsesNewHash() && !packRuntime.PackHasLegacyTextures() && !mDumpTextures;
            const uint32_t maxPackResolvesPerFrame = ResolveTransitionPackResolvesPerFrame(
                curtainHdDrain, curtainDrain, hiddenTransitionSync, preferSyncPack, modernOnlyPack,
                EffectivePackResolvesPerFrame());
            if (mPackResolvesThisFrame >= maxPackResolvesPerFrame) {
                NotePackPendingThisFrame();
                return 0U;
            }
            ++mPackResolvesThisFrame;
            const size_t baseBytes = PicaBaseLevelBytes(view.NativeFormat, view.Width, view.Height);
            if (baseBytes == 0U || baseBytes > view.NativeBytes.size()) {
                entry.PackNeedsResolve = false;
                entry.PackPending = false;
                return 0U;
            }
            const uint32_t baseSyncWaitMs = EffectiveSyncPackWaitBudgetMs(
                transitionBlockingWait, preferSyncPack, is2dUi, mSyncPackWaitUsedNsThisFrame);
            const uint32_t curtainWaitMs =
                EffectiveCurtainHdSyncWaitMs(curtainHdDrain, CurtainHdDrainRemainingUs(),
                                             opaqueBlackout, mSyncPackWaitUsedNsThisFrame);
            const uint32_t syncWaitMs = std::max(baseSyncWaitMs, curtainWaitMs);
            const auto waitStart =
                syncWaitMs != 0U ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            ::Sm3dl::Renderer::AzaharTextureResolveResult resolved;
            if (modernOnlyPack) {
                const ::Sm3dl::Renderer::AzaharTextureRequest packRequest{
                    .Width = static_cast<uint16_t>(view.Width),
                    .Height = static_cast<uint16_t>(view.Height),
                    .NativeFormat = view.NativeFormat,
                    .MipLevel = 0U,
                    .NativeBytes = view.NativeBytes.first(baseBytes),
                    .NativeRgba8 = {},
                    .LoadedSourceId = entry.PackSourceId,
                    .PrioritizeFront = is2dUi || preferSyncPack || transitionSync,
                    .UiTexture = is2dUi,
                    .SyncWaitMs = syncWaitMs,
                    .SyncWaitBootPrewarmOnly = syncWaitBootPrewarmOnly,
                };
                resolved = packRuntime.ResolveOrQueue(packRequest);
                resolved = RetryPackWithLegacyHash(packRuntime, packRequest, view, is2dUi, {}, resolved);
            } else {
                auto baseDecoded =
                    Sm3dl::DecodePicaTextureMips(view.NativeFormat, view.Width, view.Height, 0U, view.NativeBytes);
                if (baseDecoded != nullptr && !baseDecoded->Mips.empty()) {
                    const ::Sm3dl::Renderer::AzaharTextureRequest packRequest{
                        .Width = static_cast<uint16_t>(view.Width),
                        .Height = static_cast<uint16_t>(view.Height),
                        .NativeFormat = view.NativeFormat,
                        .MipLevel = 0U,
                        .NativeBytes = view.NativeBytes.first(baseBytes),
                        .NativeRgba8 = std::span<const uint8_t>(baseDecoded->Mips[0]),
                        .LoadedSourceId = entry.PackSourceId,
                        .PrioritizeFront = is2dUi || preferSyncPack || transitionSync,
                        .UiTexture = is2dUi,
                        .SyncWaitMs = syncWaitMs,
                        .SyncWaitBootPrewarmOnly = syncWaitBootPrewarmOnly,
                    };
                    resolved = packRuntime.ResolveOrQueue(packRequest);
                    resolved = RetryPackWithLegacyHash(packRuntime, packRequest, view, is2dUi,
                                                       packRequest.NativeRgba8, resolved);
                }
            }
            if (syncWaitMs != 0U) {
                const uint64_t waitNs = static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - waitStart)
                        .count());
                mSyncPackWaitUsedNsThisFrame += waitNs;
                if (curtainHdDrain) {
                    (void)ConsumeCurtainHdDrainUs((waitNs + 999ULL) / 1000ULL);
                }
            }
            if (curtainHdDrain &&
                resolved.State == ::Sm3dl::Renderer::AzaharTextureResolveState::Pending &&
                resolved.NativeHashAvailable) {
                const uint32_t remWaitMs =
                    EffectiveCurtainHdSyncWaitMs(true, CurtainHdDrainRemainingUs(),
                                                 opaqueBlackout, mSyncPackWaitUsedNsThisFrame);
                if (remWaitMs != 0U) {
                    const auto remStart = std::chrono::steady_clock::now();
                    auto polled = packRuntime.PollQueued(resolved.NativeHash, remWaitMs);
                    const uint64_t remNs = static_cast<uint64_t>(
                        std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now() - remStart)
                            .count());
                    mSyncPackWaitUsedNsThisFrame += remNs;
                    (void)ConsumeCurtainHdDrainUs((remNs + 999ULL) / 1000ULL);
                    if (polled.State == ::Sm3dl::Renderer::AzaharTextureResolveState::Ready &&
                        polled.Replacement != nullptr) {
                        resolved = std::move(polled);
                    }
                }
            }
            entry.PackNeedsResolve = false;
            entry.PackHash = resolved.NativeHash;
            recordPackOutcome(resolved);
            TraceTexturePackResolve(view, is2dUi, resolved);
            if (resolved.State == ::Sm3dl::Renderer::AzaharTextureResolveState::Unchanged) {
                // Packs were toggled or reordered and this texture still comes
                // from the file this image was made from: keep the image.
                entry.PackPending = false;
                MarkReplacementGpuResident(entry);
                ++mStats.TexturePackUnchangedKeeps;
                return replacementEntryHandle(entry);
            }
            if (resolved.State == ::Sm3dl::Renderer::AzaharTextureResolveState::Ready &&
                resolved.Replacement != nullptr) {
                const PicaImageKey replacementKey = MakePicaReplacementImageKey(view, contentHash);
                Texture* storedRepl = nullptr;
                bool uploadDeferred = false;
                if (const DkResHandle handle =
                        UploadReplacement(view, replacementKey, resolved.Replacement, is2dUi,
                                          /*alreadyTimed=*/true, resolved.UpgradePending, &storedRepl,
                                          isAlphaTestDissolve, anisoClass, &uploadDeferred)) {
                    entry.PackPending = false;
                    return storedRepl != nullptr
                               ? maybeScaleForceReplacement(*storedRepl, handle, /*canInsertL1=*/true)
                               : handle;
                }
                entry.PackPending =
                    ResolvePicaPackPendingAfterReadyUpload(/*uploadSucceeded=*/false, uploadDeferred);
            } else if (resolved.State != ::Sm3dl::Renderer::AzaharTextureResolveState::Pending) {
                entry.PackPending = false;
            }
            if (entry.PackPending) {
                if (is2dUi && !transitionBlockingWait && !preferSyncPack && baseSyncWaitMs != 0U &&
                    entry.PackPendingWaitLastFrame != mFrame) {
                    entry.PackPendingWaitLastFrame = mFrame;
                    if (entry.PackPendingWaitFrames < 255U) {
                        ++entry.PackPendingWaitFrames;
                    }
                }
                NotePackPendingThisFrame();
            } else {
                entry.PackPendingWaitFrames = 0U;
                entry.PackPendingWaitLastFrame = ~0ULL;
            }
            return 0U;
        }
        // Wait cleanly for confirmed HD replacements in Title/File Select/Menus,
        // the first 2 pending frames of live 2D UI textures, or true opaque
        // transitions so native low-res art never flashes before fast HD decodes
        // while slow cold PNGs never stall live gameplay indefinitely.
        const bool alreadyHasReplacement = (entry.PackSourceId != 0U && entry.ReplacementWidth != 0U);
        const bool liveUiWaitCapped =
            !alreadyHasReplacement && !transitionBlockingWait && !preferSyncPack && is2dUi &&
            !AllowsLive2dUiSyncWait(entry.PackPendingWaitFrames);
        const uint32_t basePollWaitMs =
            (alreadyHasReplacement || liveUiWaitCapped)
                ? kLiveFrameSyncPackWaitBudgetMs
                : EffectiveSyncPackWaitBudgetMs(transitionBlockingWait, preferSyncPack, is2dUi,
                                                mSyncPackWaitUsedNsThisFrame);
        const uint32_t curtainPollWaitMs =
            (!alreadyHasReplacement && curtainHdDrain)
                ? EffectiveCurtainHdSyncWaitMs(true, CurtainHdDrainRemainingUs(),
                                               opaqueBlackout, mSyncPackWaitUsedNsThisFrame)
                : 0U;
        const uint32_t pollWaitMs = std::max(basePollWaitMs, curtainPollWaitMs);
        if (!alreadyHasReplacement && !transitionBlockingWait && !preferSyncPack && is2dUi &&
            basePollWaitMs != 0U && entry.PackPendingWaitLastFrame != mFrame) {
            entry.PackPendingWaitLastFrame = mFrame;
            if (entry.PackPendingWaitFrames < 255U) {
                ++entry.PackPendingWaitFrames;
            }
        }
        const auto pollWaitStart =
            pollWaitMs != 0U ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        auto polled = packRuntime.PollQueued(entry.PackHash, pollWaitMs);
        if (pollWaitMs != 0U) {
            const uint64_t pollNs = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - pollWaitStart)
                    .count());
            mSyncPackWaitUsedNsThisFrame += pollNs;
            if (curtainHdDrain) {
                (void)ConsumeCurtainHdDrainUs((pollNs + 999ULL) / 1000ULL);
            }
        }
        if (polled.State == ::Sm3dl::Renderer::AzaharTextureResolveState::Ready && polled.Replacement != nullptr) {
            if (alreadyHasReplacement &&
                (polled.Replacement->PendingAlphaGlyphPatch ||
                 polled.Replacement->PendingNativeAlphaRgbRepair ||
                 (polled.UpgradePending && polled.Replacement->SourceId == entry.PackSourceId))) {
                return replacementEntryHandle(entry);
            }
            if (alreadyHasReplacement && polled.Replacement->SourceId == entry.PackSourceId) {
                entry.PackPending = false;
                entry.PackPendingWaitFrames = 0U;
                entry.PackPendingWaitLastFrame = ~0ULL;
                packRuntime.RetireReplacement(entry.PackHash, std::move(polled.Replacement));
                return replacementEntryHandle(entry);
            }
            const PicaImageKey replacementKey = MakePicaReplacementImageKey(view, contentHash);
            Texture* storedRepl = nullptr;
            bool uploadDeferred = false;
            if (const DkResHandle handle =
                    UploadReplacement(view, replacementKey, polled.Replacement, is2dUi,
                                      /*alreadyTimed=*/true, polled.UpgradePending, &storedRepl,
                                      isAlphaTestDissolve, anisoClass, &uploadDeferred)) {
                if (!alreadyHasReplacement) {
                    entry.PackPending = false; // emplace may rehash: the reference stays valid, `found` not
                    entry.PackPendingWaitFrames = 0U;
                    entry.PackPendingWaitLastFrame = ~0ULL;
                }
                return storedRepl != nullptr
                           ? maybeScaleForceReplacement(*storedRepl, handle, /*canInsertL1=*/true)
                           : handle;
            }
            if (!ResolvePicaPackPendingAfterReadyUpload(/*uploadSucceeded=*/false, uploadDeferred)) {
                entry.PackPending = false;
                entry.PackPendingWaitFrames = 0U;
                entry.PackPendingWaitLastFrame = ~0ULL;
                if (alreadyHasReplacement) {
                    return replacementEntryHandle(entry);
                }
            }
        } else if (polled.State != ::Sm3dl::Renderer::AzaharTextureResolveState::Pending) {
            entry.PackPending = false;
            entry.PackPendingWaitFrames = 0U;
            entry.PackPendingWaitLastFrame = ~0ULL;
            if (alreadyHasReplacement) {
                return replacementEntryHandle(entry);
            }
        } else {
            NotePackPendingThisFrame();
            if (alreadyHasReplacement) {
                return replacementEntryHandle(entry);
            }
        }
        if (entry.PackPending) {
            NotePackPendingThisFrame();
        }
        return 0U;
    };
    if (packActive) {
        const PicaImageKey replacementKey = MakePicaReplacementImageKey(view, contentHash);
        if (const auto found = mTextures.find(replacementKey); found != mTextures.end()) {
            found->second.LastUsedFrame = mFrame;
            if (found->second.PackPending) {
                if (const DkResHandle replaced = tryResolvePendingPack(found->second)) {
                    return replaced;
                }
                // Re-lookup in case mTextures changed; if the newly selected pack
                // does not override this texture (!PackPending after resolve),
                // retire the stale Pack A replacement now and fall through to base.
                if (const auto refreshed = mTextures.find(replacementKey);
                    refreshed != mTextures.end() && !refreshed->second.PackPending) {
                    mTextureBytes -= std::min(mTextureBytes, refreshed->second.Bytes);
                    RetireImage(refreshed->second, std::min(refreshed->second.LastUsedFrame, mFrame));
                    mTextures.erase(refreshed);
                    AccountTextureRetirement(mStats, PicaTextureRetirementReason::PackSwitchFallback);
                    mStats.TextureBytes = mTextureBytes;
                    InvalidateTextureL1();
                } else if (refreshed != mTextures.end()) {
                    const PicaSamplerKey replSamplerKey = MakePicaReplacementSamplerKey(
                        view, refreshed->second.ReplacementWidth, refreshed->second.ReplacementHeight,
                        refreshed->second.ReplacementLevels, mSamplerPolicy,
                        effectiveAniso(refreshed->second.OpaqueAlpha),
                        effectiveCutout(refreshed->second.OpaqueAlpha), is2dUi);
                    uint32_t samplerSlot = 0U;
                    if (refreshed->second.LastSamplerValid && refreshed->second.LastSamplerKey == replSamplerKey) {
                        samplerSlot = refreshed->second.LastSamplerSlot;
                    } else {
                        samplerSlot = SamplerSlot(replSamplerKey);
                        refreshed->second.LastSamplerKey = replSamplerKey;
                        refreshed->second.LastSamplerSlot = samplerSlot;
                        refreshed->second.LastSamplerValid = true;
                    }
                    return maybeScaleForceReplacement(
                        refreshed->second, dkMakeTextureHandle(refreshed->second.ImageSlot, samplerSlot),
                        /*canInsertL1=*/false);
                }
            } else {
                const PicaSamplerKey replSamplerKey = MakePicaReplacementSamplerKey(
                    view, found->second.ReplacementWidth, found->second.ReplacementHeight,
                    found->second.ReplacementLevels, mSamplerPolicy,
                    effectiveAniso(found->second.OpaqueAlpha),
                    effectiveCutout(found->second.OpaqueAlpha), is2dUi);
                uint32_t samplerSlot = 0U;
                if (found->second.LastSamplerValid && found->second.LastSamplerKey == replSamplerKey) {
                    samplerSlot = found->second.LastSamplerSlot;
                } else {
                    samplerSlot = SamplerSlot(replSamplerKey);
                    found->second.LastSamplerKey = replSamplerKey;
                    found->second.LastSamplerSlot = samplerSlot;
                    found->second.LastSamplerValid = true;
                }
                return maybeScaleForceReplacement(found->second,
                                                  dkMakeTextureHandle(found->second.ImageSlot, samplerSlot),
                                                  /*canInsertL1=*/true);
            }
        }
    }
    const auto toUpscaleWrap = [](PicaWrap wrap) noexcept -> Sm3dl::PicaUiWrapMode {
        if (wrap == PicaWrap::Repeat) {
            return Sm3dl::PicaUiWrapMode::Repeat;
        }
        if (wrap == PicaWrap::MirroredRepeat) {
            return Sm3dl::PicaUiWrapMode::MirroredRepeat;
        }
        return Sm3dl::PicaUiWrapMode::Clamp;
    };
    const Sm3dl::PicaUiUpscaleMode upscaleMode =
        isWorldUpscale ? Sm3dl::PicaUiUpscaleMode::WorldArtwork : Sm3dl::PicaUiUpscaleMode::Ui;
    const uint8_t upscaleWrapFlags =
        Sm3dl::MakePicaUiUpscaleFlags(toUpscaleWrap(wrapS), toUpscaleWrap(wrapT), upscaleMode);
    const PicaImageKey upscaledKey =
        MakePicaUpscaledImageKey(view, contentHash, upscaleWrapFlags, static_cast<uint8_t>(upscaleFactor));
    const Sm3dl::PicaUiUpscaleKey upscaleJobKey{
        contentHash,
        static_cast<uint16_t>(view.Width),
        static_cast<uint16_t>(view.Height),
        static_cast<uint8_t>(upscaleFactor),
        upscaleWrapFlags,
        view.NativeFormat,
    };
    auto tryTakeReadyUpscale = [&]() -> DkResHandle {
        auto& worker = Sm3dl::PicaUiUpscaleWorker::Instance();
        const uint64_t readyBytes = worker.PeekReadyBytes(upscaleJobKey);
        if (readyBytes == 0U) {
            return 0U;
        }
        auto& packRuntime = ::Sm3dl::Renderer::AzaharTexturePackRuntime::Instance();
        const bool uiSyncTransition =
            (packRuntime.PreferSyncUiPackDecode() && is2dUi) ||
            packRuntime.SceneTransitionUploadBoost() ||
            packRuntime.TransitionCurtainDrainActive();
        if (ShouldDeferOptionalTextureUpload(/*boosted=*/uiSyncTransition, mNativeTexCreateNsThisFrame,
                                             mGeometryUploadBytesThisFrame, mConsecutiveOptionalDeferFrames)) {
            mOptionalUploadDeferredThisFrame = true;
            return 0U;
        }
        if (!AllowsReplacementTextureUpload(mReplacementBytesThisFrame + mUpscaleBytesThisFrame, readyBytes,
                                            kUpscaleBytesPerFrame,
                                            mReplacementUploadNsThisFrame + mNativeTexCreateNsThisFrame,
                                            EffectiveReplacementUploadBudgetNs(false))) {
            return 0U;
        }
        Sm3dl::PicaUiUpscaleResult ready;
        if (!worker.TakeReady(upscaleJobKey, ready)) {
            return 0U;
        }
        Texture* stored = nullptr;
        if (const DkResHandle handle = UploadUpscaledResult(view, upscaledKey, ready, &stored, isAlphaTestDissolve,
                                                            is2dUi, anisoClass)) {
            if (stored != nullptr) {
                InsertTextureL1(l1Slot, contentHash, key, handle, stored);
                publishOpaque(stored->OpaqueAlpha);
            }
            return handle;
        }
        return 0U;
    };
    if (wantUpscale && !worldAddrDynamic) {
        if (const auto found = mTextures.find(upscaledKey); found != mTextures.end()) {
            Texture& upscaled = found->second;
            upscaled.LastUsedFrame = mFrame;
            if (const DkResHandle replaced = tryResolvePendingPack(upscaled)) {
                return replaced;
            }
            const PicaSamplerKey upSamplerKey = MakePicaReplacementSamplerKey(
                view, upscaled.ReplacementWidth, upscaled.ReplacementHeight, upscaled.ReplacementLevels,
                mSamplerPolicy, effectiveAniso(upscaled.OpaqueAlpha), effectiveCutout(upscaled.OpaqueAlpha), is2dUi);
            uint32_t samplerSlot = 0U;
            if (upscaled.LastSamplerValid && upscaled.LastSamplerKey == upSamplerKey) {
                samplerSlot = upscaled.LastSamplerSlot;
            } else {
                samplerSlot = SamplerSlot(upSamplerKey);
                upscaled.LastSamplerKey = upSamplerKey;
                upscaled.LastSamplerSlot = samplerSlot;
                upscaled.LastSamplerValid = true;
            }
            const DkResHandle handle = dkMakeTextureHandle(upscaled.ImageSlot, samplerSlot);
            if (!(packActive && upscaled.PackPending)) {
                InsertTextureL1(l1Slot, contentHash, key, handle, &upscaled);
            }
            publishOpaque(upscaled.OpaqueAlpha);
            return handle;
        }
    }
    if (const auto found = mTextures.find(imageKey); found != mTextures.end()) {
        Texture& native = found->second;
        native.LastUsedFrame = mFrame;
        native.LastPhysicalAddress = view.PhysicalAddress;
        if (const DkResHandle replaced = tryResolvePendingPack(native)) {
            return replaced;
        }
        // Poll or enqueue the background upscaler at most once per frame so
        // the render thread never stalls on CPU upscaling or decoding. World
        // textures additionally wait until their guest address has settled
        // unchanged across multiple frames, excluding dynamic VRAM atlases.
        const bool upscaleReadyToQueue = !isWorldUpscale || worldAddrStable;
        if (wantUpscale && !worldAddrDynamic && upscaleReadyToQueue && !native.UpscaleFailed &&
            !(packActive && native.PackPending) && native.ImageSlot != kFallbackColorImage &&
            native.UpscalePollFrame != mFrame) {
            native.UpscalePollFrame = mFrame;
            if (const DkResHandle handle = tryTakeReadyUpscale()) {
                return handle;
            }
            auto& worker = Sm3dl::PicaUiUpscaleWorker::Instance();
            const auto st = worker.State(upscaleJobKey);
            if (st == Sm3dl::PicaUiUpscaleState::Missing) {
                const size_t baseBytes = PicaBaseLevelBytes(view.NativeFormat, view.Width, view.Height);
                if (baseBytes != 0U && baseBytes <= view.NativeBytes.size()) {
                    (void)worker.QueueEncoded(upscaleJobKey, view.NativeFormat, view.NativeBytes.first(baseBytes),
                                              &DecodeBaseLevelForUpscale);
                }
            } else if (st == Sm3dl::PicaUiUpscaleState::Failed) {
                native.UpscaleFailed = true;
            }
        }
        uint32_t samplerSlot = kNearestSampler;
        if (native.ImageSlot != kFallbackColorImage) {
            PicaSamplerKey nativeSamplerKey = samplerKey;
            nativeSamplerKey.Aniso = effectiveAniso(native.OpaqueAlpha);
            if (native.LastSamplerValid && native.LastSamplerKey == nativeSamplerKey) [[likely]] {
                samplerSlot = native.LastSamplerSlot;
            } else {
                samplerSlot = SamplerSlot(nativeSamplerKey);
                native.LastSamplerKey = nativeSamplerKey;
                native.LastSamplerSlot = samplerSlot;
                native.LastSamplerValid = true;
            }
        }
        const DkResHandle handle = dkMakeTextureHandle(native.ImageSlot, samplerSlot);
        return maybeScaleForceNative(native, handle);
    }
    // Render-thread time of a new texture (the hitch log's tex_ms).
    ScopedTextureCreateTimer createTimer{mTextureCreateTimerActive, mStats.TextureCreateNanoseconds,
                                         &mNativeTexCreateNsThisFrame};
    std::array<PicaMipPlan, kMaxPicaMipLevels> mips{};
    const uint32_t stagingBytes = PlanPicaRgba8Mips(view.Width, view.Height, levels, kStagingAlignment, mips);
    // A texture that cannot decode is remembered as the fallback (no new
    // decode attempt every draw); it leaves with the usual eviction.
    const auto rememberFallback = [&] {
        Texture failed;
        failed.ImageSlot = kFallbackColorImage;
        failed.SamplerSlot = kNearestSampler;
        failed.LastUsedFrame = mFrame;
        mTextures.emplace(imageKey, failed);
        return fallback;
    };
    if (stagingBytes == 0U) {
        ++mStats.TextureFailures;
        return rememberFallback();
    }
    // Modern packs (use_new_hash=true) hash only the raw native PICA bytes, so
    // check them before decoding native mips on the CPU. That lets ready pack
    // hits skip native decoding completely and lets misses/pending ETC1
    // textures take the fast hardware ETC2 upload path.
    ::Sm3dl::Renderer::AzaharTextureResolveResult pack;
    bool packChecked = false;
    bool packNeedsResolve = false;
    bool packLegacyDeferred = false;
    bool packUploadDeferred = false;
    ::Sm3dl::Renderer::AzaharTextureRequest deferredPackRequest{};
    if (packActive && ClassifyPicaTexture(view) == PicaTextureUse::Color) {
        auto& packRuntime = ::Sm3dl::Renderer::AzaharTexturePackRuntime::Instance();
        const bool opaqueBlackout = Deko3dOpaqueBlackoutActive();
        const bool curtainHdDrain = CurtainHdDrainActive() && opaqueBlackout;
        const bool transitionSync =
            packRuntime.SceneTransitionUploadBoost() || packRuntime.TransitionCurtainDrainActive() || curtainHdDrain;
        const bool transitionBlockingWait = packRuntime.SceneTransitionBlockingWait();
        const bool preferSyncPack = packRuntime.PreferSyncUiPackDecode();
        const bool syncWaitBootPrewarmOnly = false;
        if (!packRuntime.IsIndexReady()) {
            pack.State = ::Sm3dl::Renderer::AzaharTextureResolveState::Pending;
            packChecked = true;
            packNeedsResolve = true;
        } else if (!packRuntime.HasIndexedTextures() ||
                   (!mDumpTextures &&
                    (!packRuntime.MayHaveAnyTexture(static_cast<uint16_t>(view.Width),
                                                    static_cast<uint16_t>(view.Height),
                                                    view.NativeFormat) ||
                     mPackMissQuarantine.ShouldSkipPackLookup(packQuarantineKey, mFrame)))) {
            pack.State = ::Sm3dl::Renderer::AzaharTextureResolveState::Missing;
            packChecked = true;
        } else if (packRuntime.PackUsesNewHash() && !packRuntime.PackHasLegacyTextures() && !mDumpTextures) {
            const size_t baseBytes = PicaBaseLevelBytes(view.NativeFormat, view.Width, view.Height);
            if (baseBytes != 0U && baseBytes <= view.NativeBytes.size()) {
                const uint32_t baseSyncWaitMs = EffectiveSyncPackWaitBudgetMs(
                    transitionBlockingWait, preferSyncPack, is2dUi, mSyncPackWaitUsedNsThisFrame);
                const uint32_t curtainWaitMs =
                    EffectiveCurtainHdSyncWaitMs(curtainHdDrain, CurtainHdDrainRemainingUs(),
                                                 opaqueBlackout, mSyncPackWaitUsedNsThisFrame);
                const uint32_t syncWaitMs = std::max(baseSyncWaitMs, curtainWaitMs);
                const auto waitStart =
                    syncWaitMs != 0U ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                const ::Sm3dl::Renderer::AzaharTextureRequest packRequest{
                    .Width = static_cast<uint16_t>(view.Width),
                    .Height = static_cast<uint16_t>(view.Height),
                    .NativeFormat = view.NativeFormat,
                    .MipLevel = 0U,
                    .NativeBytes = view.NativeBytes.first(baseBytes),
                    .NativeRgba8 = {},
                    .PrioritizeFront = is2dUi || preferSyncPack || transitionSync,
                    .UiTexture = is2dUi,
                    .SyncWaitMs = syncWaitMs,
                    .SyncWaitBootPrewarmOnly = syncWaitBootPrewarmOnly,
                };
                const bool mayBypassCpuDecodeViaEtc2 =
                    !wantUiUpscale && (view.NativeFormat == 12U || view.NativeFormat == 13U) &&
                    Sm3dl::PicaDeko3dEtc2Enabled();
                pack = packRuntime.ResolveOrQueue(packRequest);
                pack = RetryPackWithLegacyHash(packRuntime, packRequest, view, is2dUi, {}, pack,
                                               !mayBypassCpuDecodeViaEtc2, &packLegacyDeferred);
                if (packLegacyDeferred) {
                    deferredPackRequest = packRequest;
                }
                if (syncWaitMs != 0U) {
                    const uint64_t waitNs = static_cast<uint64_t>(
                        std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now() - waitStart)
                            .count());
                    mSyncPackWaitUsedNsThisFrame += waitNs;
                    if (curtainHdDrain) {
                        (void)ConsumeCurtainHdDrainUs((waitNs + 999ULL) / 1000ULL);
                    }
                }
                if (curtainHdDrain &&
                    pack.State == ::Sm3dl::Renderer::AzaharTextureResolveState::Pending &&
                    pack.NativeHashAvailable) {
                    const uint32_t remWaitMs =
                        EffectiveCurtainHdSyncWaitMs(true, CurtainHdDrainRemainingUs(),
                                                     opaqueBlackout, mSyncPackWaitUsedNsThisFrame);
                    if (remWaitMs != 0U) {
                        const auto remStart = std::chrono::steady_clock::now();
                        auto polled = packRuntime.PollQueued(pack.NativeHash, remWaitMs);
                        const uint64_t remNs = static_cast<uint64_t>(
                            std::chrono::duration_cast<std::chrono::nanoseconds>(
                                std::chrono::steady_clock::now() - remStart)
                                .count());
                        mSyncPackWaitUsedNsThisFrame += remNs;
                        (void)ConsumeCurtainHdDrainUs((remNs + 999ULL) / 1000ULL);
                        if (polled.State == ::Sm3dl::Renderer::AzaharTextureResolveState::Ready &&
                            polled.Replacement != nullptr) {
                            pack = std::move(polled);
                        }
                    }
                }
                packChecked = true;
                if (!packLegacyDeferred) {
                    recordPackOutcome(pack);
                }
                TraceTexturePackResolve(view, is2dUi, pack);
                if (pack.State == ::Sm3dl::Renderer::AzaharTextureResolveState::Ready && pack.Replacement != nullptr) {
                    const PicaImageKey replacementKey = MakePicaReplacementImageKey(view, contentHash);
                    Texture* storedRepl = nullptr;
                    packUploadDeferred = false;
                    if (const DkResHandle handle =
                            UploadReplacement(view, replacementKey, pack.Replacement, is2dUi,
                                              /*alreadyTimed=*/true, pack.UpgradePending, &storedRepl,
                                              isAlphaTestDissolve, anisoClass, &packUploadDeferred)) {
                        createTimer.CountAsNative = false;
                        return storedRepl != nullptr
                                   ? maybeScaleForceReplacement(*storedRepl, handle, /*canInsertL1=*/true)
                                   : handle;
                    }
                }
            }
        }
    }
    const bool preDecodePackPending =
        packNeedsResolve || pack.State == ::Sm3dl::Renderer::AzaharTextureResolveState::Pending ||
        (pack.State == ::Sm3dl::Renderer::AzaharTextureResolveState::Ready &&
         ResolvePicaPackPendingAfterReadyUpload(/*uploadSucceeded=*/false, packUploadDeferred));
    const auto& ct = ::Sm3dl::Renderer::GetTextureColorTransformHooks();
    ColorTransformMatch ctMatch{};
    bool ctNeedsPostDecodeMatch = false;
    if (ct.Active() && ClassifyPicaTexture(view) == PicaTextureUse::Color) {
        if (ct.NeedsLegacyHash && view.NativeFormat >= 5U &&
            !(pack.NativeHashAvailable && !pack.UseNewHash)) {
            ctNeedsPostDecodeMatch = true;
        } else {
            const uint64_t knownModern =
                (pack.NativeHashAvailable && pack.UseNewHash &&
                 pack.State == ::Sm3dl::Renderer::AzaharTextureResolveState::Missing)
                    ? pack.NativeHash
                    : 0U;
            const uint64_t knownLegacy =
                (pack.NativeHashAvailable && !pack.UseNewHash) ? pack.NativeHash : 0U;
            const uint64_t extraHash =
                (pack.NativeHashAvailable && pack.UseNewHash &&
                 pack.State != ::Sm3dl::Renderer::AzaharTextureResolveState::Missing)
                    ? pack.NativeHash
                    : 0U;
            ctMatch = MatchColorTransform(view, {}, knownModern, knownLegacy, extraHash);
        }
    }
    // Deko3D hardware RGB_ETC2 (on by default; config/deko3d_etc2=0 or
    // config/gl_etc2=0 disables) without a legacy-hash pack check pending:
    // consume predecoded ETC2 blocks from the background worker when ready
    // (or transcode inline on miss); refused textures fall through to RGBA8
    // below without losing any predecoded RGBA8 fallback from the worker.
    const Sm3dl::PicaPredecodeKey predecodeKey{
        contentHash, view.Width, view.Height, view.NativeFormat, static_cast<uint8_t>(levels)};
    std::shared_ptr<Sm3dl::PicaPredecodedTexture> decoded;
    bool predecodeTaken = false;
    if ((!packActive || packChecked) && !wantUiUpscale && !ctMatch.Matched && !ctNeedsPostDecodeMatch &&
        (view.NativeFormat == 12U || view.NativeFormat == 13U) && Sm3dl::PicaDeko3dEtc2Enabled()) {
        Texture* stored = nullptr;
        PicaSamplerKey etc2SamplerKey = samplerKey;
        etc2SamplerKey.Aniso = effectiveAniso(/*opaqueAlpha=*/true);
        if (const DkResHandle handle =
                UploadEtc2(view, imageKey, etc2SamplerKey, levels, &stored,
                           &predecodeKey, &decoded, &predecodeTaken)) {
            if (preDecodePackPending) {
                NotePackPendingThisFrame();
            }
            if (stored != nullptr) {
                stored->PackHash = pack.NativeHash;
                stored->PackPending = preDecodePackPending;
                stored->PackNeedsResolve = packNeedsResolve;
                return maybeScaleForceNative(*stored, handle);
            }
            return handle;
        }
    }
    if (!predecodeTaken) {
        decoded = Sm3dl::SharedPicaPredecodeCache().Take(predecodeKey);
        predecodeTaken = true;
    }
    if (decoded != nullptr && decoded->IsEtc2) {
        // Need RGBA8 pixels here (pack/color-transform/upscale or ETC2 stream
        // fallback); do not feed compressed ETC2 blocks into the RGBA8 path.
        decoded.reset();
    }
    if (decoded != nullptr) {
        ++mStats.TexturesPredecoded;
    } else {
        ++mStats.TexturesDecodedOnRenderThread;
        decoded = Sm3dl::DecodePicaTextureMips(view.NativeFormat, view.Width, view.Height, view.MaxMipLevel,
                                               view.NativeBytes);
    }
    if (decoded == nullptr || decoded->Mips.size() != levels) {
        if (mStats.TextureFailures++ < 10U) {
            Log("resources: texture %ux%u format %u did not decode", view.Width, view.Height, view.NativeFormat);
        }
        return rememberFallback();
    }
    if (packActive && packChecked && packLegacyDeferred &&
        pack.State == ::Sm3dl::Renderer::AzaharTextureResolveState::Missing &&
        ClassifyPicaTexture(view) == PicaTextureUse::Color) {
        auto& packRuntime = ::Sm3dl::Renderer::AzaharTexturePackRuntime::Instance();
        const auto retried = RetryPackWithLegacyHash(
            packRuntime, deferredPackRequest, view, is2dUi,
            std::span<const uint8_t>(decoded->Mips[0]), pack);
        if (retried.State != ::Sm3dl::Renderer::AzaharTextureResolveState::Missing) {
            pack = retried;
            recordPackOutcome(pack);
            TraceTexturePackResolve(view, is2dUi, pack);
            if (pack.State == ::Sm3dl::Renderer::AzaharTextureResolveState::Ready && pack.Replacement != nullptr) {
                const PicaImageKey replacementKey = MakePicaReplacementImageKey(view, contentHash);
                Texture* storedRepl = nullptr;
                packUploadDeferred = false;
                if (const DkResHandle handle =
                        UploadReplacement(view, replacementKey, pack.Replacement, is2dUi,
                                          /*alreadyTimed=*/true, pack.UpgradePending, &storedRepl,
                                          isAlphaTestDissolve, anisoClass, &packUploadDeferred)) {
                    createTimer.CountAsNative = false;
                    return storedRepl != nullptr
                               ? maybeScaleForceReplacement(*storedRepl, handle, /*canInsertL1=*/true)
                               : handle;
                }
            }
        } else {
            recordPackOutcome(pack);
        }
    }
    if (packActive && !packChecked && ClassifyPicaTexture(view) == PicaTextureUse::Color) {
        const size_t baseBytes = PicaBaseLevelBytes(view.NativeFormat, view.Width, view.Height);
        if (baseBytes != 0U && baseBytes <= view.NativeBytes.size()) {
            auto& packRuntime = ::Sm3dl::Renderer::AzaharTexturePackRuntime::Instance();
            const bool opaqueBlackout = Deko3dOpaqueBlackoutActive();
            const bool curtainHdDrain = CurtainHdDrainActive() && opaqueBlackout;
            const bool transitionSync =
                packRuntime.SceneTransitionUploadBoost() || packRuntime.TransitionCurtainDrainActive() ||
                curtainHdDrain;
            const bool transitionBlockingWait = packRuntime.SceneTransitionBlockingWait();
            const bool preferSyncPack = packRuntime.PreferSyncUiPackDecode();
            const bool syncWaitBootPrewarmOnly = false;
            const uint32_t baseSyncWaitMs = EffectiveSyncPackWaitBudgetMs(
                transitionBlockingWait, preferSyncPack, is2dUi, mSyncPackWaitUsedNsThisFrame);
            const uint32_t curtainWaitMs =
                EffectiveCurtainHdSyncWaitMs(curtainHdDrain, CurtainHdDrainRemainingUs(),
                                             opaqueBlackout, mSyncPackWaitUsedNsThisFrame);
            const uint32_t syncWaitMs = std::max(baseSyncWaitMs, curtainWaitMs);
            const auto waitStart =
                syncWaitMs != 0U ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            const ::Sm3dl::Renderer::AzaharTextureRequest packRequest{
                .Width = static_cast<uint16_t>(view.Width),
                .Height = static_cast<uint16_t>(view.Height),
                .NativeFormat = view.NativeFormat,
                .MipLevel = 0U,
                .NativeBytes = view.NativeBytes.first(baseBytes),
                .NativeRgba8 = std::span<const uint8_t>(decoded->Mips[0]),
                .PrioritizeFront = is2dUi || preferSyncPack || transitionSync,
                .UiTexture = is2dUi,
                .SyncWaitMs = syncWaitMs,
                .SyncWaitBootPrewarmOnly = syncWaitBootPrewarmOnly,
            };
            pack = packRuntime.ResolveOrQueue(packRequest);
            pack = RetryPackWithLegacyHash(packRuntime, packRequest, view, is2dUi, packRequest.NativeRgba8, pack);
            if (syncWaitMs != 0U) {
                const uint64_t waitNs = static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - waitStart)
                        .count());
                mSyncPackWaitUsedNsThisFrame += waitNs;
                if (curtainHdDrain) {
                    (void)ConsumeCurtainHdDrainUs((waitNs + 999ULL) / 1000ULL);
                }
            }
            if (curtainHdDrain &&
                pack.State == ::Sm3dl::Renderer::AzaharTextureResolveState::Pending &&
                pack.NativeHashAvailable) {
                const uint32_t remWaitMs =
                    EffectiveCurtainHdSyncWaitMs(true, CurtainHdDrainRemainingUs(),
                                                 opaqueBlackout, mSyncPackWaitUsedNsThisFrame);
                if (remWaitMs != 0U) {
                    const auto remStart = std::chrono::steady_clock::now();
                    auto polled = packRuntime.PollQueued(pack.NativeHash, remWaitMs);
                    const uint64_t remNs = static_cast<uint64_t>(
                        std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now() - remStart)
                            .count());
                    mSyncPackWaitUsedNsThisFrame += remNs;
                    (void)ConsumeCurtainHdDrainUs((remNs + 999ULL) / 1000ULL);
                    if (polled.State == ::Sm3dl::Renderer::AzaharTextureResolveState::Ready &&
                        polled.Replacement != nullptr) {
                        pack = std::move(polled);
                    }
                }
            }
            recordPackOutcome(pack);
            TraceTexturePackResolve(view, is2dUi, pack);
            if (pack.State == ::Sm3dl::Renderer::AzaharTextureResolveState::Pending && !pack.NativeHashAvailable) {
                packNeedsResolve = true;
            }
            if (pack.State == ::Sm3dl::Renderer::AzaharTextureResolveState::Ready && pack.Replacement != nullptr) {
                const PicaImageKey replacementKey = MakePicaReplacementImageKey(view, contentHash);
                Texture* storedRepl = nullptr;
                packUploadDeferred = false;
                if (const DkResHandle handle =
                        UploadReplacement(view, replacementKey, pack.Replacement, is2dUi,
                                          /*alreadyTimed=*/true, pack.UpgradePending, &storedRepl,
                                          isAlphaTestDissolve, anisoClass, &packUploadDeferred)) {
                    createTimer.CountAsNative = false;
                    return storedRepl != nullptr
                               ? maybeScaleForceReplacement(*storedRepl, handle, /*canInsertL1=*/true)
                               : handle;
                }
            }
        }
    }
    const bool finalPackPending =
        packNeedsResolve || pack.State == ::Sm3dl::Renderer::AzaharTextureResolveState::Pending ||
        (pack.State == ::Sm3dl::Renderer::AzaharTextureResolveState::Ready &&
         ResolvePicaPackPendingAfterReadyUpload(/*uploadSucceeded=*/false, packUploadDeferred));
    if (finalPackPending) {
        NotePackPendingThisFrame();
    }
    if (ctNeedsPostDecodeMatch ||
        (ct.Active() && !ctMatch.Matched && pack.NativeHashAvailable && !pack.UseNewHash &&
         ClassifyPicaTexture(view) == PicaTextureUse::Color)) {
        const uint64_t knownModern =
            (pack.NativeHashAvailable && pack.UseNewHash &&
             pack.State == ::Sm3dl::Renderer::AzaharTextureResolveState::Missing)
                ? pack.NativeHash
                : 0U;
        const uint64_t knownLegacy =
            (pack.NativeHashAvailable && !pack.UseNewHash) ? pack.NativeHash : 0U;
        const uint64_t extraHash =
            (pack.NativeHashAvailable && pack.UseNewHash &&
             pack.State != ::Sm3dl::Renderer::AzaharTextureResolveState::Missing)
                ? pack.NativeHash
                : 0U;
        ctMatch = MatchColorTransform(view, std::span<const uint8_t>(decoded->Mips[0]),
                                      knownModern, knownLegacy, extraHash);
    }
    // Built-in 2D UI & opt-in static world-artwork upscaler: runs
    // asynchronously off the render thread when no user HD texture pack
    // supplies a ready or pending replacement. Frame 0 draws native immediately
    // and swaps in once ready; world textures wait for address stability first.
    if (wantUpscale && !worldAddrDynamic && (!isWorldUpscale || worldAddrStable) && !finalPackPending) {
        if (const DkResHandle handle = tryTakeReadyUpscale()) {
            return handle;
        }
        (void)Sm3dl::PicaUiUpscaleWorker::Instance().QueueRgba8(upscaleJobKey, decoded->Mips[0], view.NativeFormat);
    }
    // Deko3D hardware RGB_ETC2 with a legacy-hash pack: after the texture pack
    // had its look (its legacy hash needs the decoded pixels), ETC1 goes as ETC2.
    if (((packActive && !packChecked) || ctNeedsPostDecodeMatch) && !wantUiUpscale && !ctMatch.Matched &&
        (view.NativeFormat == 12U || view.NativeFormat == 13U) && Sm3dl::PicaDeko3dEtc2Enabled() &&
        !finalPackPending) {
        Texture* stored = nullptr;
        PicaSamplerKey etc2SamplerKey = samplerKey;
        etc2SamplerKey.Aniso = effectiveAniso(/*opaqueAlpha=*/true);
        if (const DkResHandle handle =
                UploadEtc2(view, imageKey, etc2SamplerKey, levels, &stored,
                           &predecodeKey, &decoded, &predecodeTaken)) {
            if (stored != nullptr) {
                return maybeScaleForceNative(*stored, handle);
            }
            return handle;
        }
    }
    const StreamSpan staging = mDevice->Stream(stagingBytes, kStagingAlignment);
    if (staging.Cpu == nullptr) {
        ++mStats.StreamFailures;
        return fallback;
    }
    Texture texture;
    texture.PackHash = pack.NativeHash;
    texture.PackPending = finalPackPending;
    texture.PackNeedsResolve = packNeedsResolve;
    if (!CreateImage(texture, DkImageFormat_RGBA8_Unorm, view.Width, view.Height, levels)) {
        if (mStats.TextureFailures++ < 10U) {
            Log("resources: no memory/slot for a %ux%u texture (%llu MiB live)", view.Width, view.Height,
                static_cast<unsigned long long>(mTextureBytes >> 20));
        }
        return fallback;
    }
    if (ctMatch.Matched) {
        texture.ColorTransformMatched = true;
        if (ct.ShouldTransform()) {
            const auto& mip0 = mips[0];
            auto& baseMip = decoded->Mips[0];
            if (baseMip.size() >= static_cast<size_t>(mip0.Width) * mip0.Height * 4U) {
                ct.TransformRgba8(ctMatch.NativeHash, ctMatch.LegacyHash, mip0.Width, mip0.Height, baseMip.data());
                for (uint32_t level = 1U; level < levels; ++level) {
                    const auto& prevMip = mips[level - 1U];
                    const auto& curMip = mips[level];
                    const size_t expected = static_cast<size_t>(curMip.Width) * curMip.Height * 4U;
                    if (decoded->Mips[level].size() < expected) {
                        decoded->Mips[level].resize(expected);
                    }
                    ::Sm3dl::Renderer::DownscaleRgba8Half(
                        decoded->Mips[level - 1U].data(), prevMip.Width, prevMip.Height,
                        decoded->Mips[level].data());
                }
            }
        }
    }
    bool nativeOpaqueAlpha =
        !Renderer3ds::PicaTextureFormatCarriesAlpha(view.NativeFormat) &&
        !(ctMatch.Matched && ct.ShouldTransform());
    if (!nativeOpaqueAlpha) {
        if (decoded->OpaqueAlphaKnown && !(ctMatch.Matched && ct.ShouldTransform())) {
            nativeOpaqueAlpha = decoded->OpaqueAlpha;
        } else {
            nativeOpaqueAlpha = true;
            for (uint32_t level = 0U; level < levels; ++level) {
                const auto& mip = mips[level];
                const auto& bytes = decoded->Mips[level];
                if (bytes.size() < mip.Bytes ||
                    ::Sm3dl::Renderer::Rgba8HasNonOpaqueAlpha(bytes.data(), mip.Width, mip.Height)) {
                    nativeOpaqueAlpha = false;
                    break;
                }
            }
        }
    }
    texture.OpaqueAlpha = nativeOpaqueAlpha;
    for (uint32_t level = 0U; level < levels; ++level) {
        const auto& mip = mips[level];
        const auto& bytes = decoded->Mips[level];
        std::memcpy(static_cast<uint8_t*>(staging.Cpu) + mip.Offset, bytes.data(),
                    std::min<size_t>(bytes.size(), mip.Bytes));
        UploadLevel(texture, level, mip.Width, mip.Height, staging.Gpu + mip.Offset);
    }
    if (samplerKey.WrapS == PicaWrap::Unsupported || samplerKey.WrapT == PicaWrap::Unsupported) {
        ++mStats.UnsupportedWraps;
    }
    PicaSamplerKey nativeSamplerKey = samplerKey;
    nativeSamplerKey.Aniso = effectiveAniso(nativeOpaqueAlpha);
    const uint32_t samplerSlot = SamplerSlot(nativeSamplerKey);
    texture.SamplerSlot = samplerSlot;
    texture.LastSamplerKey = nativeSamplerKey;
    texture.LastSamplerSlot = samplerSlot;
    texture.LastSamplerValid = true;
    // The view starts at GL_TEXTURE_BASE_LEVEL and ends at GL_TEXTURE_MAX_LEVEL.
    DkImageView imageView;
    dkImageViewDefaults(&imageView, &texture.Image);
    imageView.mipLevelOffset = samplerKey.MinLevel;
    imageView.mipLevelCount = static_cast<uint8_t>(samplerKey.MaxLevel - samplerKey.MinLevel + 1U);
    DkImageDescriptor descriptor;
    dkImageDescriptorInitialize(&descriptor, &imageView, false, false);
    std::memcpy(&mImageDescriptors[texture.ImageSlot], &descriptor, sizeof(descriptor));
    mDescriptorWritten = true;
    texture.LastUsedFrame = mFrame;
    texture.LastPhysicalAddress = view.PhysicalAddress;
    mTextureBytes += texture.Bytes;
    mStats.TextureBytes = mTextureBytes;
    mStats.TextureUploadBytes += stagingBytes;
    ++mStats.TexturesCreated;
    const auto inserted = mTextures.emplace(imageKey, texture).first;
    Texture* insertedTex = &inserted->second;
    TrackAndSupersedeDynamicAddress(addrKey, imageKey, insertedTex->Bytes);
    const DkResHandle handle = dkMakeTextureHandle(insertedTex->ImageSlot, samplerSlot);
    return maybeScaleForceNative(*insertedTex, handle);
}

DkResHandle PicaResources::UploadEtc2(const Renderer3ds::PicaTextureView& view, const PicaImageKey& key,
                                      const PicaSamplerKey& samplerKey, uint32_t levels, Texture** storedOut,
                                      const Sm3dl::PicaPredecodeKey* predecodeKey,
                                      std::shared_ptr<Sm3dl::PicaPredecodedTexture>* predecodedInOut,
                                      bool* predecodeTakenInOut) {
    if (levels == 0U || levels > kMaxPicaMipLevels) {
        return 0U;
    }
    // Check background predecode worker first (consuming its result once so
    // any RGBA8 fallback stays available to TextureHandle if ETC2 is refused).
    std::shared_ptr<Sm3dl::PicaPredecodedTexture> localPredecoded;
    std::shared_ptr<Sm3dl::PicaPredecodedTexture>* predecodedPtr = predecodedInOut;
    if (predecodeKey != nullptr) {
        if (predecodedInOut != nullptr && predecodeTakenInOut != nullptr) {
            if (!*predecodeTakenInOut) {
                *predecodedInOut = Sm3dl::SharedPicaPredecodeCache().Take(*predecodeKey);
                *predecodeTakenInOut = true;
            }
        } else {
            localPredecoded = Sm3dl::SharedPicaPredecodeCache().Take(*predecodeKey);
            predecodedPtr = &localPredecoded;
        }
    }
    const Sm3dl::PicaPredecodedTexture* predecoded =
        predecodedPtr != nullptr ? predecodedPtr->get() : nullptr;
    if (predecoded != nullptr && !predecoded->IsEtc2 && predecoded->Etc2Refused) {
        // Worker already proved at least one mip refuses ETC2 and decoded RGBA8.
        return 0U;
    }
    const bool usePredecodedEtc2 =
        predecoded != nullptr && predecoded->IsEtc2 && predecoded->Mips.size() == levels;

    // The PICA's ETC1 re-laid as standard blocks (pica_etc1_transcode.h); a
    // level it refuses (a side not a multiple of 8, an undefined differential
    // block, alpha in ETC1A4) leaves the texture to the RGBA8 path.
    auto& blocks = mEtc2Scratch;
    std::array<uint32_t, kMaxPicaMipLevels> offsets{};
    uint64_t total = 0U;
    if (usePredecodedEtc2) {
        for (uint32_t level = 0U; level < levels; ++level) {
            total = (total + kStagingAlignment - 1U) / kStagingAlignment * kStagingAlignment;
            offsets[level] = static_cast<uint32_t>(total);
            total += predecoded->Mips[level].size();
        }
    } else {
        size_t source = 0U;
        for (uint32_t level = 0U; level < levels; ++level) {
            const uint32_t width = std::max(1U, static_cast<uint32_t>(view.Width) >> level);
            const uint32_t height = std::max(1U, static_cast<uint32_t>(view.Height) >> level);
            const auto encoded = Sm3dl::PicaTextureEncodedMipSize(view.NativeFormat, width, height);
            if (!encoded.has_value() || source + *encoded > view.NativeBytes.size() ||
                !Sm3dl::TranscodePicaEtc1ToEtc2(view.NativeBytes.subspan(source, *encoded), width, height,
                                               view.NativeFormat == 13U, blocks[level])) {
                return 0U;
            }
            source += *encoded;
            total = (total + kStagingAlignment - 1U) / kStagingAlignment * kStagingAlignment;
            offsets[level] = static_cast<uint32_t>(total);
            total += blocks[level].size();
        }
    }
    if (total == 0U || total > 0xFFFFFFFFULL) {
        return 0U;
    }
    const StreamSpan staging = mDevice->Stream(static_cast<uint32_t>(total), kStagingAlignment);
    if (staging.Cpu == nullptr) {
        ++mStats.StreamFailures;
        return 0U;
    }
    Texture texture;
    if (!CreateImage(texture, DkImageFormat_RGB_ETC2, view.Width, view.Height, levels)) {
        return 0U;
    }
    for (uint32_t level = 0U; level < levels; ++level) {
        const auto& srcBlocks = usePredecodedEtc2 ? predecoded->Mips[level] : blocks[level];
        std::memcpy(static_cast<uint8_t*>(staging.Cpu) + offsets[level], srcBlocks.data(), srcBlocks.size());
        UploadLevel(texture, level, std::max(1U, static_cast<uint32_t>(view.Width) >> level),
                    std::max(1U, static_cast<uint32_t>(view.Height) >> level), staging.Gpu + offsets[level]);
    }
    if (samplerKey.WrapS == PicaWrap::Unsupported || samplerKey.WrapT == PicaWrap::Unsupported) {
        ++mStats.UnsupportedWraps;
    }
    const uint32_t samplerSlot = SamplerSlot(samplerKey);
    texture.SamplerSlot = samplerSlot;
    texture.LastSamplerKey = samplerKey;
    texture.LastSamplerSlot = samplerSlot;
    texture.LastSamplerValid = true;
    DkImageView imageView;
    dkImageViewDefaults(&imageView, &texture.Image);
    imageView.mipLevelOffset = samplerKey.MinLevel;
    imageView.mipLevelCount = static_cast<uint8_t>(samplerKey.MaxLevel - samplerKey.MinLevel + 1U);
    DkImageDescriptor descriptor;
    dkImageDescriptorInitialize(&descriptor, &imageView, false, false);
    std::memcpy(&mImageDescriptors[texture.ImageSlot], &descriptor, sizeof(descriptor));
    mDescriptorWritten = true;
    texture.LastUsedFrame = mFrame;
    texture.LastPhysicalAddress = view.PhysicalAddress;
    texture.OpaqueAlpha = usePredecodedEtc2 && predecoded->OpaqueAlphaKnown ? predecoded->OpaqueAlpha : true;
    mTextureBytes += texture.Bytes;
    mStats.TextureBytes = mTextureBytes;
    mStats.TextureUploadBytes += total;
    ++mStats.TexturesCreated;
    ++mStats.TexturesEtc2;
    if (usePredecodedEtc2) {
        ++mStats.TexturesEtc2Predecoded;
        ++mStats.TexturesPredecoded;
    } else {
        ++mStats.TexturesEtc2Inline;
    }
    const auto inserted = mTextures.emplace(key, texture).first;
    Texture* insertedTex = &inserted->second;
    TrackAndSupersedeDynamicAddress(
        MakePicaTextureAddressKey(view, levels, samplerKey.MinLevel, samplerKey.MaxLevel), key,
        insertedTex->Bytes);
    if (storedOut != nullptr) {
        *storedOut = insertedTex;
    }
    return dkMakeTextureHandle(insertedTex->ImageSlot, samplerSlot);
}

void PicaResources::PollStripStagingRing() noexcept {
    if (mDevice == nullptr || mShuttingDown || mStripStagingBlock != nullptr || mStripStagingFailed) {
        return;
    }
    if (mStripStagingToken != 0U) {
        const auto polled = mDevice->PollBlockAsync(mStripStagingToken);
        if (polled.State == PicaBlockRequestState::Ready) {
            mStripStagingToken = 0U;
            if (polled.Block != nullptr) {
                mStripStagingBlock = polled.Block;
                mStripStagingCpu = static_cast<uint8_t*>(dkMemBlockGetCpuAddr(mStripStagingBlock));
                mStripStagingGpu = dkMemBlockGetGpuAddr(mStripStagingBlock);
                mStripStagingTracker.Reset();
            } else {
                mStripStagingFailed = true;
                ClearPendingStripUploads(/*retireForGpu=*/true);
            }
        } else if (polled.State == PicaBlockRequestState::Failed ||
                   polled.State == PicaBlockRequestState::Invalid) {
            mStripStagingToken = 0U;
            mStripStagingFailed = true;
            ClearPendingStripUploads(/*retireForGpu=*/true);
        }
        return;
    }
    if (mStripStagingTotalBytes == 0U) {
        mStripStagingTotalBytes = kPicaStripStagingRingSlots * kPicaStripStagingSlotBytes;
    }
    mStripStagingToken = mDevice->RequestBlockAsync(
        mStripStagingTotalBytes, DkMemBlockFlags_CpuCached | DkMemBlockFlags_GpuUncached,
        "strip staging ring");
    if (mStripStagingToken == 0U) {
        mStripStagingFailed = true;
    }
}

bool PicaResources::TryAcquireStripStagingSlice(uint32_t bytes, uint8_t*& cpuOut, DkGpuAddr& gpuOut,
                                                DkMemBlock& blockOut, uint32_t& blockOffsetOut) noexcept {
    cpuOut = nullptr;
    gpuOut = DK_GPU_ADDR_INVALID;
    blockOut = nullptr;
    blockOffsetOut = 0U;
    if (mDevice == nullptr || mShuttingDown || bytes == 0U || bytes > kPicaStripStagingSlotBytes) {
        return false;
    }
    PollStripStagingRing();
    if (mStripStagingBlock == nullptr || mStripStagingCpu == nullptr || mStripStagingGpu == DK_GPU_ADDR_INVALID) {
        return false;
    }
    uint32_t ringSlot = 0U;
    if (!mStripStagingTracker.AcquireSlotForFrame(mFrame, kFramesInFlight, ringSlot)) {
        return false;
    }
    const uint32_t used = mStripStagingTracker.SlotUsedBytes(ringSlot);
    const uint32_t aligned = AlignUp(used, kPicaStripStagingAlignment);
    if (aligned < used || aligned > kPicaStripStagingSlotBytes || bytes > kPicaStripStagingSlotBytes - aligned) {
        return false;
    }
    const uint32_t blockOffset = ringSlot * kPicaStripStagingSlotBytes + aligned;
    const uint32_t blockSize = dkMemBlockGetSize(mStripStagingBlock);
    if (blockOffset > blockSize || bytes > blockSize - blockOffset) {
        return false;
    }
    mStripStagingTracker.NoteSlotUsedBytes(ringSlot, aligned + bytes);
    cpuOut = mStripStagingCpu + blockOffset;
    gpuOut = mStripStagingGpu + blockOffset;
    blockOut = mStripStagingBlock;
    blockOffsetOut = blockOffset;
    return true;
}

void PicaResources::AbandonPendingStripUpload(PendingStripUpload& entry, bool retireForGpu) noexcept {
    if (entry.BlockToken != 0U && mDevice != nullptr) {
        mDevice->AbandonBlockAsync(entry.BlockToken);
        entry.BlockToken = 0U;
    }
    if (entry.Tex.Allocation.Valid() ||
        (entry.Tex.ImageSlot >= kReservedImages && entry.Tex.ImageSlot < kMaxImages)) {
        mTextureBytes -= std::min(mTextureBytes, entry.Tex.Bytes);
        mStats.TextureBytes = mTextureBytes;
        // If any strip was already submitted to the GPU on a previous frame,
        // retire the image for kFramesInFlight so in-flight CopyBufferToImage
        // commands never touch freed memory.
        if (retireForGpu && entry.Cursor.StripsSubmitted != 0U) {
            RetireImage(entry.Tex, mFrame);
        } else {
            Destroy(entry.Tex);
        }
    }
    entry.Replacement.reset();
    entry.Phase = PicaStripUploadPhase::Abandoned;
    ++mStats.StripUploadsAbandoned;
}

void PicaResources::ClearPendingStripUploads(bool retireForGpu) noexcept {
    for (PendingStripUpload& entry : mPendingStripUploads) {
        AbandonPendingStripUpload(entry, retireForGpu);
    }
    mPendingStripUploads.clear();
}

void PicaResources::AbandonPendingStripUploadBySourceId(uint64_t sourceId, bool retireForGpu) noexcept {
    if (sourceId == 0U || mPendingStripUploads.empty()) {
        return;
    }
    for (size_t i = 0U; i < mPendingStripUploads.size();) {
        if (mPendingStripUploads[i].SourceId == sourceId) {
            AbandonPendingStripUpload(mPendingStripUploads[i], retireForGpu);
            mPendingStripUploads.erase(mPendingStripUploads.begin() + static_cast<std::ptrdiff_t>(i));
        } else {
            ++i;
        }
    }
}

bool PicaResources::EnqueuePendingStripUpload(
    const std::shared_ptr<const ::Sm3dl::Renderer::AzaharTextureReplacement>& replacementPtr,
    DkImageFormat dkFormat, uint32_t levels, uint32_t elemBytes, bool isBootPreUpload,
    bool fromScenePrewarm, uint64_t scenePrewarmEpoch) {
    if (replacementPtr == nullptr || mDevice == nullptr || mStripStagingFailed) {
        return false;
    }
    const auto& replacement = *replacementPtr;
    if (replacement.SourceId == 0U || replacement.Width == 0U || replacement.Height == 0U || levels == 0U) {
        return false;
    }
    const uint8_t replacementFormat = static_cast<uint8_t>(replacement.Format);
    for (auto it = mPendingStripUploads.begin(); it != mPendingStripUploads.end(); ++it) {
        if (it->SourceId == replacement.SourceId) {
            if (it->Generation == replacement.Generation && it->Width == replacement.Width &&
                it->Height == replacement.Height && it->Levels == levels &&
                it->ReplacementFormat == replacementFormat) {
                it->LastRequestedFrame = mFrame;
                if (!isBootPreUpload) {
                    it->IsBootPreUpload = false;
                    it->FromScenePrewarm = false;
                    it->ScenePrewarmEpoch = 0U;
                } else if (fromScenePrewarm && it->FromScenePrewarm) {
                    it->ScenePrewarmEpoch = scenePrewarmEpoch;
                } else if (!fromScenePrewarm) {
                    it->FromScenePrewarm = false;
                    it->ScenePrewarmEpoch = 0U;
                }
                return true;
            }
            AbandonPendingStripUpload(*it, /*retireForGpu=*/true);
            mPendingStripUploads.erase(it);
            break;
        }
    }
    if (mPendingStripUploads.size() >= kPicaMaxPendingStripUploads) {
        if (!isBootPreUpload) {
            for (auto it = mPendingStripUploads.begin(); it != mPendingStripUploads.end(); ++it) {
                if (it->IsBootPreUpload) {
                    AbandonPendingStripUpload(*it, /*retireForGpu=*/true);
                    mPendingStripUploads.erase(it);
                    break;
                }
            }
        }
        if (mPendingStripUploads.size() >= kPicaMaxPendingStripUploads) {
            return false;
        }
    }

    PendingStripUpload entry{};
    if (!entry.Cursor.Init(replacement.Width, replacement.Height, levels, replacement.IsBlockCompressed(),
                           elemBytes, kPicaStripUploadBaseRows, kPicaStripStagingSlotBytes)) {
        return false;
    }
    BuildImageLayout(dkFormat, replacement.Width, replacement.Height, levels, entry.Layout);
    const uint64_t imageSize64 = dkImageLayoutGetSize(&entry.Layout);
    const uint32_t imageAlign = dkImageLayoutGetAlignment(&entry.Layout);
    if (imageSize64 == 0U || imageSize64 > 0xFFFFFFFFULL - DK_MEMBLOCK_ALIGNMENT) {
        return false;
    }
    entry.SourceId = replacement.SourceId;
    entry.Generation = replacement.Generation;
    entry.NativeHash = replacement.NativeHash;
    entry.Replacement = replacementPtr;
    entry.DkFormat = dkFormat;
    entry.ImageBytes = static_cast<uint32_t>(imageSize64);
    entry.ImageAlignment = std::max<uint32_t>(imageAlign, 256U);
    entry.Width = replacement.Width;
    entry.Height = replacement.Height;
    entry.Levels = levels;
    entry.ReplacementFormat = replacementFormat;
    entry.IsBlockCompressed = replacement.IsBlockCompressed();
    entry.IsBootPreUpload = isBootPreUpload;
    entry.FromScenePrewarm = isBootPreUpload && fromScenePrewarm;
    entry.ScenePrewarmEpoch = entry.FromScenePrewarm ? scenePrewarmEpoch : 0U;
    entry.ColorTransformApplied = replacement.ColorTransformApplied;
    entry.OpaqueAlpha = replacement.OpaqueAlpha;
    entry.FirstRequestedFrame = mFrame;
    entry.LastRequestedFrame = mFrame;

    const auto initTexFromAlloc = [&](const ImageSlabBlock& alloc) noexcept -> bool {
        const uint32_t slot = mImageSlots.Allocate();
        if (slot >= kMaxImages) {
            FreeImageBlock(alloc);
            return false;
        }
        entry.Tex = {};
        entry.Tex.Allocation = alloc;
        dkImageInitialize(&entry.Tex.Image, &entry.Layout, alloc.Memory, alloc.Offset());
        entry.Tex.Format = dkFormat;
        entry.Tex.Width = static_cast<uint16_t>(std::min<uint32_t>(entry.Width, 65535U));
        entry.Tex.Height = static_cast<uint16_t>(std::min<uint32_t>(entry.Height, 65535U));
        entry.Tex.MipLevels = static_cast<uint8_t>(std::min<uint32_t>(entry.Levels, 255U));
        entry.Tex.ImageSlot = slot;
        entry.Tex.Bytes = alloc.Slab.Valid() ? alloc.Slab.Size : AlignUp(entry.ImageBytes, DK_MEMBLOCK_ALIGNMENT);
        entry.Tex.ReplacementWidth = entry.Width;
        entry.Tex.ReplacementHeight = entry.Height;
        entry.Tex.ReplacementLevels = static_cast<uint8_t>(entry.Levels);
        entry.Tex.PackSourceId = entry.SourceId;
        entry.Tex.PackHash = entry.NativeHash;
        entry.Tex.ColorTransformMatched = entry.ColorTransformApplied;
        entry.Tex.OpaqueAlpha = entry.OpaqueAlpha;
        entry.Tex.LastUsedFrame = mFrame;
        mTextureBytes += entry.Tex.Bytes;
        mStats.TextureBytes = mTextureBytes;
        return true;
    };

    if (entry.ImageBytes <= kImageSlabMaxAlloc) {
        if (ImageSlabBlock alloc = TryAllocateImageBlockNonBlocking(entry.ImageBytes, entry.ImageAlignment);
            alloc.Valid()) {
            if (!initTexFromAlloc(alloc)) {
                return false;
            }
            entry.Phase = PicaStripUploadPhase::Uploading;
        } else {
            const uint8_t tier =
                entry.ImageBytes > kHugeImageThreshold ? 2U : (entry.ImageBytes >= kLargeImageThreshold ? 1U : 0U);
            const bool canWaitOnSlab = CanWaitOnImageSlabPrewarm(entry.ImageBytes);
            if (canWaitOnSlab) {
                entry.DedicatedBlock = false;
                entry.SlabTier = tier;
                entry.Phase = PicaStripUploadPhase::WaitingForSlab;
                NotifySlabPrewarmer();
            } else {
                entry.DedicatedBlock = true;
                entry.BlockToken = mDevice->RequestBlockAsync(
                    AlignUp(entry.ImageBytes, DK_MEMBLOCK_ALIGNMENT),
                    DkMemBlockFlags_GpuCached | DkMemBlockFlags_Image, "async replacement image");
                if (entry.BlockToken == 0U) {
                    return false;
                }
                entry.Phase = PicaStripUploadPhase::WaitingForBlock;
            }
        }
    } else {
        entry.DedicatedBlock = true;
        entry.BlockToken = mDevice->RequestBlockAsync(
            AlignUp(entry.ImageBytes, DK_MEMBLOCK_ALIGNMENT),
            DkMemBlockFlags_GpuCached | DkMemBlockFlags_Image, "async replacement image");
        if (entry.BlockToken == 0U) {
            return false;
        }
        entry.Phase = PicaStripUploadPhase::WaitingForBlock;
    }

    PollStripStagingRing();
    mPendingStripUploads.push_back(std::move(entry));
    ++mStats.StripUploadsStarted;
    return true;
}

void PicaResources::AdvancePendingStripUploads(uint64_t budgetNs, uint32_t maxLargeStrips, bool allowBootEntries,
                                               bool boosted) {
    if (mPendingStripUploads.empty() || mDevice == nullptr || !mDevice->FrameOpen() || budgetNs == 0U) {
        return;
    }
    PollStripStagingRing();
    PollAsyncSlabPrewarms();

    // 1. Prune stale/idle entries and promote WaitingForBlock/WaitingForSlab -> Uploading.
    for (size_t i = 0U; i < mPendingStripUploads.size();) {
        PendingStripUpload& entry = mPendingStripUploads[i];
        const bool idleExpired =
            entry.IsBootPreUpload ? (mFrame > entry.FirstRequestedFrame + 600U)
                                  : (mFrame > entry.LastRequestedFrame + kPicaStripAbandonIdleFrames);
        if (idleExpired || entry.Replacement == nullptr) {
            AbandonPendingStripUpload(entry, /*retireForGpu=*/true);
            mPendingStripUploads.erase(mPendingStripUploads.begin() + static_cast<std::ptrdiff_t>(i));
            continue;
        }
        if (entry.Phase == PicaStripUploadPhase::WaitingForBlock) {
            const auto polled = mDevice->PollBlockAsync(entry.BlockToken);
            if (polled.State == PicaBlockRequestState::Ready) {
                entry.BlockToken = 0U;
                if (polled.Block == nullptr) {
                    AbandonPendingStripUpload(entry, /*retireForGpu=*/false);
                    mPendingStripUploads.erase(mPendingStripUploads.begin() + static_cast<std::ptrdiff_t>(i));
                    continue;
                }
                const uint32_t slot = mImageSlots.Allocate();
                if (slot >= kMaxImages) {
                    ReleaseMemBlock(polled.Block);
                    AbandonPendingStripUpload(entry, /*retireForGpu=*/false);
                    mPendingStripUploads.erase(mPendingStripUploads.begin() + static_cast<std::ptrdiff_t>(i));
                    continue;
                }
                entry.Tex = {};
                entry.Tex.Allocation = {polled.Block, {}, 0U};
                dkImageInitialize(&entry.Tex.Image, &entry.Layout, polled.Block, 0U);
                entry.Tex.Format = entry.DkFormat;
                entry.Tex.Width = static_cast<uint16_t>(std::min<uint32_t>(entry.Width, 65535U));
                entry.Tex.Height = static_cast<uint16_t>(std::min<uint32_t>(entry.Height, 65535U));
                entry.Tex.MipLevels = static_cast<uint8_t>(std::min<uint32_t>(entry.Levels, 255U));
                entry.Tex.ImageSlot = slot;
                entry.Tex.Bytes = AlignUp(entry.ImageBytes, DK_MEMBLOCK_ALIGNMENT);
                entry.Tex.ReplacementWidth = entry.Width;
                entry.Tex.ReplacementHeight = entry.Height;
                entry.Tex.ReplacementLevels = static_cast<uint8_t>(entry.Levels);
                entry.Tex.PackSourceId = entry.SourceId;
                entry.Tex.PackHash = entry.NativeHash;
                entry.Tex.ColorTransformMatched = entry.ColorTransformApplied;
                entry.Tex.OpaqueAlpha = entry.OpaqueAlpha;
                entry.Tex.LastUsedFrame = mFrame;
                mTextureBytes += entry.Tex.Bytes;
                mStats.TextureBytes = mTextureBytes;
                entry.Phase = PicaStripUploadPhase::Uploading;
            } else if (polled.State == PicaBlockRequestState::Failed ||
                       polled.State == PicaBlockRequestState::Invalid) {
                entry.BlockToken = 0U;
                AbandonPendingStripUpload(entry, /*retireForGpu=*/false);
                mPendingStripUploads.erase(mPendingStripUploads.begin() + static_cast<std::ptrdiff_t>(i));
                continue;
            }
        } else if (entry.Phase == PicaStripUploadPhase::WaitingForSlab) {
            if (ImageSlabBlock alloc = TryAllocateImageBlockNonBlocking(entry.ImageBytes, entry.ImageAlignment);
                alloc.Valid()) {
                const uint32_t slot = mImageSlots.Allocate();
                if (slot >= kMaxImages) {
                    FreeImageBlock(alloc);
                    AbandonPendingStripUpload(entry, /*retireForGpu=*/false);
                    mPendingStripUploads.erase(mPendingStripUploads.begin() + static_cast<std::ptrdiff_t>(i));
                    continue;
                }
                entry.Tex = {};
                entry.Tex.Allocation = alloc;
                dkImageInitialize(&entry.Tex.Image, &entry.Layout, alloc.Memory, alloc.Offset());
                entry.Tex.Format = entry.DkFormat;
                entry.Tex.Width = static_cast<uint16_t>(std::min<uint32_t>(entry.Width, 65535U));
                entry.Tex.Height = static_cast<uint16_t>(std::min<uint32_t>(entry.Height, 65535U));
                entry.Tex.MipLevels = static_cast<uint8_t>(std::min<uint32_t>(entry.Levels, 255U));
                entry.Tex.ImageSlot = slot;
                entry.Tex.Bytes = alloc.Slab.Size;
                entry.Tex.ReplacementWidth = entry.Width;
                entry.Tex.ReplacementHeight = entry.Height;
                entry.Tex.ReplacementLevels = static_cast<uint8_t>(entry.Levels);
                entry.Tex.PackSourceId = entry.SourceId;
                entry.Tex.PackHash = entry.NativeHash;
                entry.Tex.ColorTransformMatched = entry.ColorTransformApplied;
                entry.Tex.OpaqueAlpha = entry.OpaqueAlpha;
                entry.Tex.LastUsedFrame = mFrame;
                mTextureBytes += entry.Tex.Bytes;
                mStats.TextureBytes = mTextureBytes;
                entry.Phase = PicaStripUploadPhase::Uploading;
            } else if ((entry.SlabTier < 2U && mSmallSlabPrewarmFailed) ||
                       (entry.SlabTier == 2U && mHugeSlabPrewarmFailed)) {
                AbandonPendingStripUpload(entry, /*retireForGpu=*/false);
                mPendingStripUploads.erase(mPendingStripUploads.begin() + static_cast<std::ptrdiff_t>(i));
                continue;
            }
        }
        ++i;
    }

    if (mPendingStripUploads.empty() || mStripStagingBlock == nullptr || mStripStagingCpu == nullptr) {
        return;
    }
    uint32_t ringSlot = 0U;
    if (!mStripStagingTracker.AcquireSlotForFrame(mFrame, kFramesInFlight, ringSlot)) {
        return;
    }
    const uint32_t slotBaseOffset = ringSlot * kPicaStripStagingSlotBytes;
    const uint32_t blockSize = dkMemBlockGetSize(mStripStagingBlock);
    PicaStripFrameBudget frameBudget{};
    frameBudget.Reset(boosted, budgetNs, kPicaStripStagingSlotBytes,
                      mStripStagingTracker.SlotUsedBytes(ringSlot), maxLargeStrips);

    // 2. Advance live-demand entries first (pass 0), then boot pre-uploads (pass 1).
    for (int pass = 0; pass < (allowBootEntries ? 2 : 1); ++pass) {
        const bool wantBoot = (pass == 1);
        for (size_t i = 0U; i < mPendingStripUploads.size();) {
            PendingStripUpload& entry = mPendingStripUploads[i];
            if (entry.Phase != PicaStripUploadPhase::Uploading || entry.IsBootPreUpload != wantBoot) {
                ++i;
                continue;
            }
            bool budgetExhausted = false;
            bool entryFailed = false;
            PicaTextureStripSlice strip{};
            while (entry.Cursor.PeekNextStrip(strip)) {
                uint32_t sliceOffset = 0U;
                if (!frameBudget.CanRecordStrip(strip.ByteSize, sliceOffset)) {
                    budgetExhausted = true;
                    break;
                }
                std::span<const uint8_t> srcSpan;
                if (strip.MipLevel == 0U) {
                    srcSpan = entry.Replacement->BasePixelSpan();
                } else {
                    const auto* extraMips = entry.Replacement->ExtraMipsPtr();
                    if (extraMips != nullptr && (strip.MipLevel - 1U) < extraMips->size()) {
                        srcSpan = (*extraMips)[strip.MipLevel - 1U];
                    }
                }
                if (strip.SrcByteOffset > srcSpan.size() ||
                    strip.ByteSize > srcSpan.size() - strip.SrcByteOffset) {
                    entryFailed = true;
                    break;
                }
                const auto stripStart = std::chrono::steady_clock::now();
                const uint32_t absOffset = slotBaseOffset + sliceOffset;
                std::memcpy(mStripStagingCpu + absOffset, srcSpan.data() + strip.SrcByteOffset, strip.ByteSize);
                const uint32_t maxFlush = blockSize > absOffset ? (blockSize - absOffset) : 0U;
                const uint32_t flushBytes = std::min<uint32_t>(AlignUp(strip.ByteSize, 64U), maxFlush);
                if (flushBytes != 0U) {
                    dkMemBlockFlushCpuCache(mStripStagingBlock, absOffset, flushBytes);
                }
                UploadLevelRect(entry.Tex, strip.MipLevel, 0U, strip.YOffset, strip.MipWidth, strip.Height,
                                mStripStagingGpu + absOffset);
                const uint64_t elapsedNs = static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - stripStart)
                        .count());
                frameBudget.RecordStrip(sliceOffset, strip.ByteSize, elapsedNs);
                mStripStagingTracker.NoteSlotUsedBytes(ringSlot, frameBudget.UsedBytes);
                mReplacementUploadNsThisFrame += elapsedNs;
                if (!mTextureCreateTimerActive) {
                    mStats.TextureCreateNanoseconds += elapsedNs;
                }
                mReplacementBytesThisFrame += strip.ByteSize;
                mStats.TextureUploadBytes += strip.ByteSize;
                mStats.TextureReplacementBytes += strip.ByteSize;
                ++mStats.StripsRecorded;
                entry.Cursor.CommitStrip(strip);
            }
            if (entryFailed) {
                AbandonPendingStripUpload(entry, /*retireForGpu=*/true);
                mPendingStripUploads.erase(mPendingStripUploads.begin() + static_cast<std::ptrdiff_t>(i));
                continue;
            }
            if (entry.Cursor.IsReadyToPublish()) {
                // Atomic publish gate: only write descriptor and insert into
                // mPreUploadedReplacements AFTER the final strip completes.
                WriteReplacementImageDescriptor(
                    entry.Tex, static_cast<::Sm3dl::Renderer::AzaharTexturePixelFormat>(entry.ReplacementFormat),
                    /*expandToRgba8=*/false);
                entry.Tex.LastUsedFrame = mFrame;
                if (const auto oldIt = mPreUploadedReplacements.find(entry.SourceId);
                    oldIt != mPreUploadedReplacements.end()) {
                    mTextureBytes -= std::min(mTextureBytes, oldIt->second.Tex.Bytes);
                    RetireImage(oldIt->second.Tex, std::min(oldIt->second.Tex.LastUsedFrame, mFrame));
                    mPreUploadedReplacements.erase(oldIt);
                    mStats.TextureBytes = mTextureBytes;
                }
                MarkReplacementGpuResident(entry.Tex);
                mPreUploadedReplacements.emplace(
                    entry.SourceId,
                    PreUploadedReplacement{entry.Tex, entry.Generation, entry.ReplacementFormat,
                                           entry.ColorTransformApplied, entry.ScenePrewarmEpoch,
                                           entry.FromScenePrewarm});
                entry.Tex.GpuResidentRegisteredHash = 0U;
                entry.Tex.Allocation = {};
                entry.Tex.ImageSlot = 0U;
                entry.Replacement.reset();
                entry.Phase = PicaStripUploadPhase::Completed;
                ++mStats.StripUploadsCompleted;
                RecordCompletedReplacementUpload();
                mPendingStripUploads.erase(mPendingStripUploads.begin() + static_cast<std::ptrdiff_t>(i));
                continue;
            }
            if (budgetExhausted) {
                break;
            }
            ++i;
        }
    }
    if (HasLivePendingStripUploads()) {
        NoteReplacementUploadDeferredThisFrame();
    }
}

void PicaResources::PruneStaleScenePreUploadedReplacements(uint64_t currentSceneEpoch) noexcept {
    if (currentSceneEpoch == mLastPrunedPreUploadEpoch) {
        return;
    }
    mLastPrunedPreUploadEpoch = currentSceneEpoch;
    if (!mPreUploadedReplacements.empty()) {
        for (auto it = mPreUploadedReplacements.begin(); it != mPreUploadedReplacements.end();) {
            if (ShouldEvictPreUploadedReplacementForEpoch(
                    it->second.FromScenePrewarm, it->second.ScenePrewarmEpoch, currentSceneEpoch)) {
                mTextureBytes -= std::min(mTextureBytes, it->second.Tex.Bytes);
                RetireImage(it->second.Tex, std::min(it->second.Tex.LastUsedFrame, mFrame));
                it = mPreUploadedReplacements.erase(it);
                mStats.TextureBytes = mTextureBytes;
            } else {
                ++it;
            }
        }
    }
    if (!mPendingStripUploads.empty()) {
        for (size_t i = 0U; i < mPendingStripUploads.size();) {
            PendingStripUpload& entry = mPendingStripUploads[i];
            if (entry.IsBootPreUpload &&
                ShouldEvictPreUploadedReplacementForEpoch(
                    entry.FromScenePrewarm, entry.ScenePrewarmEpoch, currentSceneEpoch)) {
                AbandonPendingStripUpload(entry, /*retireForGpu=*/true);
                mPendingStripUploads.erase(mPendingStripUploads.begin() + static_cast<std::ptrdiff_t>(i));
            } else {
                ++i;
            }
        }
    }
}

uint64_t PicaResources::MakePreUploadVramRoom(
    const PreUploadVramHeadroomPlan& plan,
    const ::Sm3dl::Renderer::AzaharTexturePackRuntime& packRuntime) {
    if (!plan.NeedsEviction || mTextureBytes <= plan.TargetBudgetBytes) {
        return 0U;
    }
    const auto isProtected = [&](const PicaImageKey& /*key*/, const Texture& tex) noexcept -> bool {
        if (tex.ImageSlot == kFallbackColorImage) {
            return true;
        }
        if (tex.PackHash != 0U &&
            (packRuntime.IsBootPrewarmHash(tex.PackHash) ||
             packRuntime.IsCurrentScenePrewarmHash(tex.PackHash))) {
            return true;
        }
        return false;
    };
    const uint64_t plannedBytes = CollectPreUploadLruEvictions(
        mTextures, mFrame, mTextureBytes, plan.TargetBudgetBytes, plan.MinIdleFrames,
        isProtected, mTextureEvictions);
    if (mTextureEvictions.empty()) {
        return 0U;
    }
    InvalidateTextureL1();
    uint64_t freedBytes = 0U;
    for (const auto& key : mTextureEvictions) {
        const auto found = mTextures.find(key);
        if (found == mTextures.end()) {
            continue;
        }
        const uint64_t dec = std::min(mTextureBytes, found->second.Bytes);
        mTextureBytes -= dec;
        freedBytes += dec;
        RetireImage(found->second, std::min(found->second.LastUsedFrame, mFrame));
        mTextures.erase(found);
        AccountTextureRetirement(mStats, PicaTextureRetirementReason::BudgetEviction);
        if (!key.IsReplacement && key.Levels != 0U) {
            Sm3dl::SharedPicaPredecodeCache().Forget(
                {key.ContentHash, key.Width, key.Height, key.Format, key.Levels});
        }
    }
    mTextureEvictions.clear();
    mStats.TextureBytes = mTextureBytes;
    // Evicted entries have idleFrames >= kPreUploadEvictMinIdleFrames (30) >>
    // kFramesInFlight (3), so CollectRetiredImages safely returns their slab
    // memory and descriptor slots immediately on this frame for CreateImage().
    CollectRetiredImages(mFrame);
    (void)plannedBytes;
    return freedBytes;
}

bool PicaResources::EvictOldestUnusedBootPreUploadedReplacement() noexcept {
    if (mPreUploadedReplacements.empty()) {
        return false;
    }
    auto oldest = mPreUploadedReplacements.end();
    for (auto it = mPreUploadedReplacements.begin(); it != mPreUploadedReplacements.end(); ++it) {
        if (it->second.FromScenePrewarm) {
            continue;
        }
        const uint64_t lastUsed = it->second.Tex.LastUsedFrame;
        const uint64_t idleFrames = mFrame > lastUsed ? (mFrame - lastUsed) : 0U;
        if (idleFrames < kPreUploadEvictMinIdleFrames) {
            continue;
        }
        if (oldest == mPreUploadedReplacements.end() || lastUsed < oldest->second.Tex.LastUsedFrame) {
            oldest = it;
        }
    }
    if (oldest == mPreUploadedReplacements.end()) {
        return false;
    }
    mTextureBytes -= std::min(mTextureBytes, oldest->second.Tex.Bytes);
    RetireImage(oldest->second.Tex, std::min(oldest->second.Tex.LastUsedFrame, mFrame));
    mPreUploadedReplacements.erase(oldest);
    mStats.TextureBytes = mTextureBytes;
    CollectRetiredImages(mFrame);
    return true;
}

void PicaResources::ClearPreUploadedReplacements(bool retireForGpu) noexcept {
    for (auto& [sourceId, entry] : mPreUploadedReplacements) {
        mTextureBytes -= std::min(mTextureBytes, entry.Tex.Bytes);
        if (retireForGpu) {
            RetireImage(entry.Tex, std::min(entry.Tex.LastUsedFrame, mFrame));
        } else {
            Destroy(entry.Tex);
        }
    }
    mPreUploadedReplacements.clear();
    mPreUploadAttemptedSourceIds.clear();
    mPreUploadGeneration = 0U;
    mLastPrunedPreUploadEpoch = 0U;
    mLastTrickledSceneReadyRev = 0U;
    mStats.TextureBytes = mTextureBytes;
}

void PicaResources::PreUploadBootReplacements(uint64_t budgetNs, uint64_t budgetBytes,
                                              bool includeScenePrewarm, bool bypassStripQueue,
                                              bool publishDeferred) {
    if (!mFrameTexturePackActive || mDevice == nullptr || !mDevice->FrameOpen() || budgetNs == 0U ||
        budgetBytes == 0U) {
        return;
    }
    const bool isLiveTrickle = includeScenePrewarm && !bypassStripQueue && !publishDeferred;
    if (includeScenePrewarm && publishDeferred) {
        mPreUploadCheckedThisFrame = true;
    }
    auto& packRuntime = ::Sm3dl::Renderer::AzaharTexturePackRuntime::Instance();
    if (!packRuntime.IsIndexReady() || !packRuntime.HasIndexedTextures()) {
        return;
    }
    const uint64_t packGen = packRuntime.PackGeneration();
    if (packGen == 0U) {
        return;
    }
    if (mPreUploadGeneration != 0U && mPreUploadGeneration != packGen) {
        ClearPendingStripUploads(/*retireForGpu=*/true);
        ClearPreUploadedReplacements(/*retireForGpu=*/true);
    }
    mPreUploadGeneration = packGen;
    const uint64_t currentSceneEpoch = packRuntime.CurrentScenePrewarmEpoch();
    const uint64_t sceneReadyRev = includeScenePrewarm ? packRuntime.CurrentScenePrewarmReadyRevision() : 0U;
    PruneStaleScenePreUploadedReplacements(currentSceneEpoch);
    constexpr size_t kMaxPreUploadedTextures = 256U;
    constexpr uint64_t kMaxSinglePreUploadBytes = 24ULL << 20;
    if (includeScenePrewarm) {
        while (mPreUploadedReplacements.size() >= kMaxPreUploadedTextures &&
               EvictOldestUnusedBootPreUploadedReplacement()) {
        }
        const PreUploadVramHeadroomPlan entryHeadroom = PlanPreUploadVramHeadroom(
            mTextureBytes, mBudgetBytes, /*incomingBytes=*/0U, includeScenePrewarm, bypassStripQueue);
        if (entryHeadroom.NeedsEviction) {
            (void)MakePreUploadVramRoom(entryHeadroom, packRuntime);
        }
    }
    if (mPreUploadedReplacements.size() >= kMaxPreUploadedTextures ||
        mTextureBytes + kPreUploadMinHeadroomBytes > mBudgetBytes) {
        if (isLiveTrickle && sceneReadyRev != 0U) {
            mLastTrickledSceneReadyRev = sceneReadyRev;
        }
        return;
    }
    const uint64_t priorFrameUploadNs = mReplacementUploadNsThisFrame + mNativeTexCreateNsThisFrame;
    if (!includeScenePrewarm && priorFrameUploadNs >= budgetNs) {
        return;
    }
    if (includeScenePrewarm) {
        packRuntime.CollectReadyPrewarmReplacements(packGen, mPreUploadedReplacementScratch, kMaxPreUploadedTextures);
    } else {
        packRuntime.CollectReadyBootPrewarmReplacements(packGen, mPreUploadedReplacementScratch,
                                                        kMaxPreUploadedTextures);
    }
    if (mPreUploadedReplacementScratch.empty()) {
        if (includeScenePrewarm && sceneReadyRev != 0U) {
            mLastTrickledSceneReadyRev = sceneReadyRev;
        }
        return;
    }
    const auto& ct = ::Sm3dl::Renderer::GetTextureColorTransformHooks();
    const bool ctActiveTransform = ct.Active() && ct.ShouldTransform();
    const auto startTime = std::chrono::steady_clock::now();
    uint64_t uploadedBytes = 0U;
    uint32_t uploadedCount = 0U;
    uint32_t stripEnqueuedCount = 0U;
    bool deferredRemaining = false;
    const uint64_t maxDirectBytes = bypassStripQueue ? kMaxSinglePreUploadBytes : (16ULL << 20);
    for (const auto& replacementPtr : mPreUploadedReplacementScratch) {
        if (replacementPtr == nullptr) {
            break;
        }
        if (mPreUploadedReplacements.size() >= kMaxPreUploadedTextures) {
            if (!includeScenePrewarm || !EvictOldestUnusedBootPreUploadedReplacement()) {
                break;
            }
        }
        if (!includeScenePrewarm && mTextureBytes + kPreUploadMinHeadroomBytes > mBudgetBytes) {
            break;
        }
        const auto& replacement = *replacementPtr;
        if (replacement.SourceId == 0U || replacement.Generation != packGen ||
            replacement.PendingAlphaGlyphPatch || replacement.PendingNativeAlphaRgbRepair) {
            continue;
        }
        if (mPreUploadedReplacements.contains(replacement.SourceId)) {
            continue;
        }
        if (!bypassStripQueue && HasPendingStripUploadSourceId(replacement.SourceId)) {
            continue;
        }
        const bool isCurrentSceneHash =
            includeScenePrewarm && currentSceneEpoch != 0U &&
            packRuntime.IsCurrentScenePrewarmHash(replacement.NativeHash);
        if (ShouldSkipAttemptedPreUpload(isCurrentSceneHash,
                                         mPreUploadAttemptedSourceIds.contains(replacement.SourceId))) {
            continue;
        }
        if (includeScenePrewarm && IsReplacementHashGpuResident(replacement.NativeHash)) {
            continue;
        }
        if (ctActiveTransform && !replacement.ColorTransformApplied) {
            continue;
        }
        const std::span<const uint8_t> basePixels = replacement.BasePixelSpan();
        const bool isBlockCompressed = replacement.IsBlockCompressed();
        const uint32_t srcBpp = replacement.BytesPerPixel();
        const uint32_t srcBlockBytes = replacement.BlockBytes();
        const uint64_t srcBaseBytes = replacement.ExpectedLevelBytes(replacement.Width, replacement.Height);
        if (basePixels.empty() || basePixels.size() < srcBaseBytes || srcBaseBytes == 0U || srcBaseBytes > UINT32_MAX) {
            if (!isCurrentSceneHash) {
                mPreUploadAttemptedSourceIds.insert(replacement.SourceId);
            }
            continue;
        }
        DkImageFormat dkFormat = DkImageFormat_RGBA8_Unorm;
        switch (replacement.Format) {
            case ::Sm3dl::Renderer::AzaharTexturePixelFormat::R8Alpha:
            case ::Sm3dl::Renderer::AzaharTexturePixelFormat::R8WhiteAlpha:
            case ::Sm3dl::Renderer::AzaharTexturePixelFormat::R8Luminance: dkFormat = DkImageFormat_R8_Unorm; break;
            case ::Sm3dl::Renderer::AzaharTexturePixelFormat::Rg8LuminanceAlpha:
                dkFormat = DkImageFormat_RG8_Unorm;
                break;
            case ::Sm3dl::Renderer::AzaharTexturePixelFormat::Bc1Rgb: dkFormat = DkImageFormat_RGB_BC1; break;
            case ::Sm3dl::Renderer::AzaharTexturePixelFormat::Bc3Rgba: dkFormat = DkImageFormat_RGBA_BC3; break;
            case ::Sm3dl::Renderer::AzaharTexturePixelFormat::Bc7Rgba: dkFormat = DkImageFormat_RGBA_BC7_Unorm; break;
            case ::Sm3dl::Renderer::AzaharTexturePixelFormat::Rgba8: break;
        }
        const uint32_t availableLevels = std::min<uint32_t>(replacement.MipLevelCount(), kMaxPicaMipLevels);
        uint32_t levels = availableLevels;
        if (replacement.UiTexture) {
            levels = srcBaseBytes <= (8ULL << 20) ? std::min<uint32_t>(availableLevels, 3U) : 1U;
        }
        std::array<PicaMipPlan, kMaxPicaMipLevels> mips{};
        auto planPreUploadMips = [&](uint32_t mipLevels) {
            return isBlockCompressed
                       ? PlanPicaBlockCompressedMips(replacement.Width, replacement.Height, mipLevels, srcBlockBytes,
                                                     kStagingAlignment, mips)
                       : PlanPicaPackedMips(replacement.Width, replacement.Height, mipLevels, srcBpp,
                                            kStagingAlignment, mips);
        };
        uint32_t stagingBytes = planPreUploadMips(levels);
        if (stagingBytes == 0U) {
            if (!isCurrentSceneHash) {
                mPreUploadAttemptedSourceIds.insert(replacement.SourceId);
            }
            continue;
        }
        const auto* extraMips = replacement.ExtraMipsPtr();
        if (levels > 1U) {
            if (extraMips == nullptr || extraMips->size() < static_cast<size_t>(levels - 1U)) {
                levels = 1U;
                stagingBytes = planPreUploadMips(1U);
            } else {
                for (uint32_t level = 1U; level < levels; ++level) {
                    const uint64_t expectedSrcMip =
                        replacement.ExpectedLevelBytes(mips[level].Width, mips[level].Height);
                    if ((*extraMips)[level - 1U].size() < expectedSrcMip) {
                        levels = level;
                        stagingBytes = planPreUploadMips(levels);
                        break;
                    }
                }
            }
        }
        if (stagingBytes == 0U || stagingBytes > kMaxSinglePreUploadBytes) {
            if (!isCurrentSceneHash) {
                mPreUploadAttemptedSourceIds.insert(replacement.SourceId);
            }
            continue;
        }
        if (includeScenePrewarm) {
            const PreUploadVramHeadroomPlan itemHeadroom = PlanPreUploadVramHeadroom(
                mTextureBytes, mBudgetBytes, stagingBytes, includeScenePrewarm, bypassStripQueue);
            if (itemHeadroom.NeedsEviction) {
                (void)MakePreUploadVramRoom(itemHeadroom, packRuntime);
            }
            if (mTextureBytes + stagingBytes + kPreUploadMinHeadroomBytes > mBudgetBytes) {
                if (mTextureBytes + kPreUploadMinHeadroomBytes >= mBudgetBytes) {
                    // No further idle LRU textures remain evictable under the
                    // live headroom guard; stop cleanly without stalling curtains.
                    break;
                }
                continue;
            }
        }
        const bool entryFromScenePrewarm =
            isCurrentSceneHash && !packRuntime.IsBootPrewarmHash(replacement.NativeHash);
        const uint64_t entrySceneEpoch = entryFromScenePrewarm ? currentSceneEpoch : 0U;
        if (!bypassStripQueue && !mStripStagingFailed &&
            ShouldUsePicaStripReplacementUpload(replacement.Width, replacement.Height, stagingBytes,
                                                /*hasRenderThreadTransform=*/false, /*expandToRgba8=*/false,
                                                replacement.SourceId, replacement.UiTexture)) {
            if (isLiveTrickle &&
                (stripEnqueuedCount >= 1U ||
                 mPendingStripUploads.size() >= kLiveScenePrewarmTrickleMaxPendingStrips)) {
                deferredRemaining = true;
                break;
            }
            if (EnqueuePendingStripUpload(replacementPtr, dkFormat, levels,
                                          isBlockCompressed ? srcBlockBytes : srcBpp,
                                          /*isBootPreUpload=*/true, entryFromScenePrewarm,
                                          entrySceneEpoch)) {
                ++stripEnqueuedCount;
                if (!isCurrentSceneHash) {
                    mPreUploadAttemptedSourceIds.insert(replacement.SourceId);
                }
            } else if (includeScenePrewarm) {
                deferredRemaining = true;
                break;
            }
            continue;
        }
        if (stagingBytes > maxDirectBytes) {
            if (!isCurrentSceneHash) {
                mPreUploadAttemptedSourceIds.insert(replacement.SourceId);
            }
            continue;
        }
        const uint64_t elapsedNs = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - startTime).count());
        if ((uploadedCount == 0U && priorFrameUploadNs >= budgetNs) ||
            (uploadedCount > 0U &&
             (priorFrameUploadNs + elapsedNs >= budgetNs || uploadedBytes + stagingBytes > budgetBytes))) {
            deferredRemaining = true;
            break;
        }
        if (!isCurrentSceneHash) {
            mPreUploadAttemptedSourceIds.insert(replacement.SourceId);
        }
        Texture texture;
        bool imageCreated = CreateImage(texture, dkFormat, replacement.Width, replacement.Height, levels);
        if (!imageCreated && includeScenePrewarm && ReleaseGpuFreeLargeStaging() != 0U) {
            imageCreated = CreateImage(texture, dkFormat, replacement.Width, replacement.Height, levels);
        }
        if (!imageCreated) {
            deferredRemaining = true;
            break;
        }
        void* stagingCpu = nullptr;
        DkGpuAddr stagingGpu = DK_GPU_ADDR_INVALID;
        DkMemBlock stagingBlock = nullptr;
        uint32_t stagingFlushOffset = 0U;
        if (stagingBytes > kTempStagingThresholdBytes) {
            if (!AcquireLargeStaging(stagingBytes, "preupload staging", stagingCpu, stagingGpu, stagingBlock,
                                     &stagingFlushOffset)) {
                Destroy(texture);
                ++mStats.StreamFailures;
                deferredRemaining = true;
                break;
            }
        } else {
            const StreamSpan staging = mDevice->Stream(stagingBytes, kStagingAlignment);
            if (staging.Cpu == nullptr) {
                Destroy(texture);
                ++mStats.StreamFailures;
                deferredRemaining = true;
                break;
            }
            stagingCpu = staging.Cpu;
            stagingGpu = staging.Gpu;
        }
        auto* stagingBytesPtr = static_cast<uint8_t*>(stagingCpu);
        std::memcpy(stagingBytesPtr + mips[0].Offset, basePixels.data(), mips[0].Bytes);
        for (uint32_t level = 1U; level < levels; ++level) {
            const auto& mipData = (*extraMips)[level - 1U];
            std::memcpy(stagingBytesPtr + mips[level].Offset, mipData.data(), mips[level].Bytes);
        }
        if (stagingBlock != nullptr) {
            const uint32_t blockSize = dkMemBlockGetSize(stagingBlock);
            const uint32_t maxFlush = blockSize > stagingFlushOffset ? (blockSize - stagingFlushOffset) : 0U;
            const uint32_t flushBytes = std::min<uint32_t>(AlignUp(stagingBytes, 64U), maxFlush);
            if (flushBytes != 0U) {
                dkMemBlockFlushCpuCache(stagingBlock, stagingFlushOffset, flushBytes);
            }
        }
        for (uint32_t level = 0U; level < levels; ++level) {
            UploadLevel(texture, level, mips[level].Width, mips[level].Height, stagingGpu + mips[level].Offset);
        }
        if (bypassStripQueue) {
            AbandonPendingStripUploadBySourceId(replacement.SourceId, /*retireForGpu=*/true);
        }
        WriteReplacementImageDescriptor(texture, replacement.Format, /*expandToRgba8=*/false);
        texture.ReplacementWidth = replacement.Width;
        texture.ReplacementHeight = replacement.Height;
        texture.ReplacementLevels = static_cast<uint8_t>(levels);
        texture.PackSourceId = replacement.SourceId;
        texture.PackHash = replacement.NativeHash;
        texture.ColorTransformMatched = replacement.ColorTransformApplied;
        texture.OpaqueAlpha = replacement.OpaqueAlpha;
        texture.LastUsedFrame = mFrame;
        MarkReplacementGpuResident(texture);
        mTextureBytes += texture.Bytes;
        mStats.TextureBytes = mTextureBytes;
        mStats.TextureUploadBytes += stagingBytes;
        mStats.TextureReplacementBytes += stagingBytes;
        mPreUploadedReplacements.emplace(
            replacement.SourceId,
            PreUploadedReplacement{texture, packGen, static_cast<uint8_t>(replacement.Format),
                                   replacement.ColorTransformApplied, entrySceneEpoch,
                                   entryFromScenePrewarm});
        RecordCompletedReplacementUpload();
        uploadedBytes += stagingBytes;
        ++uploadedCount;
    }
    mPreUploadedReplacementScratch.clear();
    if (includeScenePrewarm) {
        if (publishDeferred && deferredRemaining) {
            NoteReplacementUploadDeferredThisFrame();
        }
        if (!deferredRemaining && sceneReadyRev != 0U) {
            mLastTrickledSceneReadyRev = sceneReadyRev;
        }
    }
    if (!mPendingStripUploads.empty() && !isLiveTrickle) {
        const uint64_t elapsedNs = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - startTime).count());
        if (priorFrameUploadNs + elapsedNs < budgetNs) {
            const uint64_t stripCapNs = bypassStripQueue ? kPicaStripFrameCurtainBudgetNs : kPicaStripFrameBudgetNs;
            const uint32_t stripMaxLarge =
                bypassStripQueue ? kPicaStripMaxLargeStripsCurtain : kPicaStripMaxLargeStripsPerFrame;
            const uint64_t remainingNs = std::min<uint64_t>(budgetNs - (priorFrameUploadNs + elapsedNs), stripCapNs);
            AdvancePendingStripUploads(remainingNs, stripMaxLarge, /*allowBootEntries=*/true,
                                       /*boosted=*/bypassStripQueue);
        }
    }
}

DkResHandle PicaResources::UploadReplacement(
    const Renderer3ds::PicaTextureView& view, const PicaImageKey& key,
    std::shared_ptr<const ::Sm3dl::Renderer::AzaharTextureReplacement>& replacementPtr, bool is2dUi,
    bool alreadyTimed, bool upgradePending, Texture** storedOut, bool alphaTestCutout,
    PicaAnisoClass anisoClass, bool* deferredOut) {
    if (storedOut != nullptr) {
        *storedOut = nullptr;
    }
    if (deferredOut != nullptr) {
        *deferredOut = false;
    }
    if (replacementPtr == nullptr) {
        return 0U;
    }
    const bool livePreviewBoosted = TexturePackLivePreviewBoost();
    auto& packRuntime = ::Sm3dl::Renderer::AzaharTexturePackRuntime::Instance();
    const bool opaqueBlackout = Deko3dOpaqueBlackoutActive();
    const bool curtainHdDrain = !livePreviewBoosted && CurtainHdDrainActive() && opaqueBlackout;
    const bool curtainDrain = !livePreviewBoosted && packRuntime.TransitionCurtainDrainActive();
    if (curtainHdDrain &&
        (replacementPtr->PendingAlphaGlyphPatch || replacementPtr->PendingNativeAlphaRgbRepair || upgradePending)) {
        const uint32_t waitMs = EffectiveCurtainHdSyncWaitMs(
            true, CurtainHdDrainRemainingUs(), opaqueBlackout, mSyncPackWaitUsedNsThisFrame);
        if (waitMs != 0U) {
            const auto waitStart = std::chrono::steady_clock::now();
            auto polled = packRuntime.PollQueued(replacementPtr->NativeHash, waitMs);
            const uint64_t waitNs = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - waitStart)
                    .count());
            mSyncPackWaitUsedNsThisFrame += waitNs;
            (void)ConsumeCurtainHdDrainUs((waitNs + 999ULL) / 1000ULL);
            if (polled.State == ::Sm3dl::Renderer::AzaharTextureResolveState::Ready &&
                polled.Replacement != nullptr) {
                replacementPtr = std::move(polled.Replacement);
                upgradePending = polled.UpgradePending;
            }
        }
    }
    const auto& replacement = *replacementPtr;
    const std::span<const uint8_t> basePixels = replacement.BasePixelSpan();
    const bool isBlockCompressed = replacement.IsBlockCompressed();
    const uint32_t srcBpp = replacement.BytesPerPixel();
    const uint32_t srcBlockBytes = replacement.BlockBytes();
    const uint64_t pixelCount = static_cast<uint64_t>(replacement.Width) * replacement.Height;
    const uint64_t srcBaseBytes = replacement.ExpectedLevelBytes(replacement.Width, replacement.Height);
    if (basePixels.empty() || basePixels.size() < srcBaseBytes || srcBaseBytes == 0U || srcBaseBytes > UINT32_MAX) {
        return 0U;
    }
    // Compute color-transform matching, RGBA8 expansion, format, and mip plan
    // ONCE up front so mPreUploadedReplacements adoption and async strip upload
    // evaluate the exact same (runRenderThreadColorTransform, expandToRgba8,
    // levels) invariants and a completed strip upload can never fail adoption.
    const auto& ct = ::Sm3dl::Renderer::GetTextureColorTransformHooks();
    ColorTransformMatch ctMatch{};
    if (ct.Active()) {
        const bool packUsesNewHash = replacement.UseNewHash;
        if (ct.NeedsLegacyHash && packUsesNewHash && view.NativeFormat >= 5U) {
            std::vector<uint8_t> nativeBaseRgba;
            const size_t nativeBaseBytes = PicaBaseLevelBytes(view.NativeFormat, view.Width, view.Height);
            if (nativeBaseBytes != 0U && nativeBaseBytes <= view.NativeBytes.size()) {
                (void)DecodeBaseLevelForUpscale(view.NativeFormat, view.Width, view.Height, view.NativeBytes,
                                                nativeBaseRgba);
            }
            ctMatch = MatchColorTransform(view, nativeBaseRgba, 0U, 0U, replacement.NativeHash);
        } else {
            ctMatch = MatchColorTransform(view, {}, 0U, packUsesNewHash ? 0U : replacement.NativeHash,
                                          packUsesNewHash ? replacement.NativeHash : 0U);
        }
    }

    const bool applyColorTransform = ctMatch.Matched && ct.ShouldTransform();
    const bool preTransformedByWorker =
        replacement.ColorTransformApplied && applyColorTransform &&
        replacement.ColorTransformRevision == ct.Revision();
    if (replacement.ColorTransformApplied && !preTransformedByWorker) {
        // Color transform setting changed while this pre-transformed decode was
        // in flight: retire the stale entry so the worker re-decodes cleanly.
        packRuntime.RetireReplacement(replacement.NativeHash, std::move(replacementPtr));
        if (deferredOut != nullptr) {
            *deferredOut = true;
        }
        return 0U;
    }
    const bool runRenderThreadColorTransform = applyColorTransform && !preTransformedByWorker;
    if (isBlockCompressed && runRenderThreadColorTransform) {
        packRuntime.RetireReplacement(replacement.NativeHash, std::move(replacementPtr));
        return 0U;
    }
    const PicaWrap wrapS = MapPicaWrap(view.NativeWrapS);
    const PicaWrap wrapT = MapPicaWrap(view.NativeWrapT);
    const bool nonZeroBorder =
        (wrapS == PicaWrap::ClampToBorder || wrapT == PicaWrap::ClampToBorder) && view.BorderColor != 0U;
    const bool isRgba8 = replacement.Format == ::Sm3dl::Renderer::AzaharTexturePixelFormat::Rgba8;
    const bool expandToRgba8 = NeedsPicaReplacementRgba8Expansion(
        isBlockCompressed, isRgba8, runRenderThreadColorTransform, nonZeroBorder);

    DkImageFormat dkFormat = DkImageFormat_RGBA8_Unorm;
    uint32_t uploadBpp = 4U;
    if (!expandToRgba8) {
        switch (replacement.Format) {
            case ::Sm3dl::Renderer::AzaharTexturePixelFormat::R8Alpha:
            case ::Sm3dl::Renderer::AzaharTexturePixelFormat::R8WhiteAlpha:
            case ::Sm3dl::Renderer::AzaharTexturePixelFormat::R8Luminance:
                dkFormat = DkImageFormat_R8_Unorm;
                uploadBpp = 1U;
                break;
            case ::Sm3dl::Renderer::AzaharTexturePixelFormat::Rg8LuminanceAlpha:
                dkFormat = DkImageFormat_RG8_Unorm;
                uploadBpp = 2U;
                break;
            case ::Sm3dl::Renderer::AzaharTexturePixelFormat::Bc1Rgb:
                dkFormat = DkImageFormat_RGB_BC1;
                uploadBpp = 0U;
                break;
            case ::Sm3dl::Renderer::AzaharTexturePixelFormat::Bc3Rgba:
                dkFormat = DkImageFormat_RGBA_BC3;
                uploadBpp = 0U;
                break;
            case ::Sm3dl::Renderer::AzaharTexturePixelFormat::Bc7Rgba:
                dkFormat = DkImageFormat_RGBA_BC7_Unorm;
                uploadBpp = 0U;
                break;
            case ::Sm3dl::Renderer::AzaharTexturePixelFormat::Rgba8: break;
        }
    }
    const uint64_t uploadBaseBytes = expandToRgba8 ? (pixelCount * 4ULL) : srcBaseBytes;
    if (uploadBaseBytes == 0U || uploadBaseBytes > UINT32_MAX) {
        return 0U;
    }

    // Upload the full worker-generated mipmap chain for 3D textures to improve
    // Tegra X1 texture cache hit rates and eliminate distance shimmer. For 2D
    // UI atlases, allow up to 3 levels (Mip0..2, up to 8 MiB base so 2x/4x
    // R8Alpha font sheets retain clean Mip1/Mip2) so downscaled dialogue text
    // minifies cleanly without jagged aliasing or gutter bleed.
    const uint32_t availableLevels = std::min<uint32_t>(replacement.MipLevelCount(), kMaxPicaMipLevels);
    uint32_t levels = availableLevels;
    if (is2dUi) {
        levels = uploadBaseBytes <= (8ULL << 20) ? std::min<uint32_t>(availableLevels, 3U) : 1U;
    }
    std::array<PicaMipPlan, kMaxPicaMipLevels> mips{};
    auto planUploadMips = [&](uint32_t mipLevels) {
        return isBlockCompressed
                   ? PlanPicaBlockCompressedMips(replacement.Width, replacement.Height, mipLevels, srcBlockBytes,
                                                 kStagingAlignment, mips)
                   : PlanPicaPackedMips(replacement.Width, replacement.Height, mipLevels, uploadBpp,
                                        kStagingAlignment, mips);
    };
    uint32_t stagingBytes = planUploadMips(levels);
    if (stagingBytes == 0U) {
        return 0U;
    }
    const auto* extraMips = replacement.ExtraMipsPtr();
    if (levels > 1U) {
        if (extraMips == nullptr || extraMips->size() < static_cast<size_t>(levels - 1U)) {
            levels = 1U;
            stagingBytes = planUploadMips(1U);
        } else {
            for (uint32_t level = 1U; level < levels; ++level) {
                const uint64_t expectedSrcMip =
                    replacement.ExpectedLevelBytes(mips[level].Width, mips[level].Height);
                if ((*extraMips)[level - 1U].size() < expectedSrcMip) {
                    levels = level;
                    stagingBytes = planUploadMips(levels);
                    break;
                }
            }
        }
    }

    // Fast-path adoption of idle-boot pre-uploaded or strip-completed HD
    // textures (0 bytes staged, ~0.005 ms bind, bypassing per-frame caps).
    if (!mPreUploadedReplacements.empty() && replacement.SourceId != 0U) {
        if (const auto preIt = mPreUploadedReplacements.find(replacement.SourceId);
            preIt != mPreUploadedReplacements.end() &&
            CanAdoptPicaPreUploadedReplacement(
                preIt->second.Generation, replacement.Generation,
                preIt->second.Format, static_cast<uint8_t>(replacement.Format),
                preIt->second.Tex.ReplacementWidth, replacement.Width,
                preIt->second.Tex.ReplacementHeight, replacement.Height,
                preIt->second.Tex.ReplacementLevels, levels,
                preIt->second.ColorTransformApplied, replacement.ColorTransformApplied,
                runRenderThreadColorTransform, expandToRgba8)) {
            Texture texture = preIt->second.Tex;
            mPreUploadedReplacements.erase(preIt);
            const PicaSamplerKey replSamplerKey = MakePicaReplacementSamplerKey(
                view, replacement.Width, replacement.Height, levels, mSamplerPolicy,
                PromotePicaAnisoForOpaqueAlpha(anisoClass, view.Slot, alphaTestCutout, texture.OpaqueAlpha),
                EffectivePicaAlphaTestCutout(alphaTestCutout, texture.OpaqueAlpha), is2dUi);
            const uint32_t samplerSlot = SamplerSlot(replSamplerKey);
            texture.SamplerSlot = samplerSlot;
            texture.LastSamplerKey = replSamplerKey;
            texture.LastSamplerSlot = samplerSlot;
            texture.LastSamplerValid = true;
            texture.LastUsedFrame = mFrame;
            const uint64_t retiredHash = replacement.NativeHash;
            const bool keepPending =
                replacement.PendingAlphaGlyphPatch || replacement.PendingNativeAlphaRgbRepair || upgradePending;
            texture.PackHash = retiredHash;
            MarkReplacementGpuResident(texture);
            texture.PackNeedsResolve = false;
            texture.PackPending = keepPending;
            ++mStats.TextureReplacements;
            uint32_t finalImageSlot = texture.ImageSlot;
            Texture* storedPtr = nullptr;
            if (const auto existing = mTextures.find(key); existing != mTextures.end()) {
                if (existing->second.ReplacementWidth == 0U &&
                    !opaqueBlackout && !curtainDrain && !curtainHdDrain && !livePreviewBoosted) {
                    RecordHdLateSwap();
                }
                mTextureBytes -= std::min(mTextureBytes, existing->second.Bytes);
                RetireImage(existing->second, std::min(existing->second.LastUsedFrame, mFrame));
                existing->second = texture;
                storedPtr = &existing->second;
                finalImageSlot = existing->second.ImageSlot;
                AccountTextureRetirement(mStats, PicaTextureRetirementReason::InPlaceReplacementUpgrade);
                mStats.TextureBytes = mTextureBytes;
            } else {
                const auto inserted = mTextures.emplace(key, texture).first;
                storedPtr = &inserted->second;
                finalImageSlot = inserted->second.ImageSlot;
            }
            if (storedOut != nullptr) {
                *storedOut = storedPtr;
            }
            InvalidateTextureL1();
            if (!keepPending) {
                ::Sm3dl::Renderer::AzaharTexturePackRuntime::Instance().RetireReplacement(
                    retiredHash, std::move(replacementPtr));
            }
            return dkMakeTextureHandle(finalImageSlot, samplerSlot);
        }
    }
    const bool curtainOpaque = !livePreviewBoosted && opaqueBlackout;
    const bool curtainFastUpload = curtainDrain || curtainHdDrain || curtainOpaque;
    const bool transitionUploadBoost =
        !livePreviewBoosted && (packRuntime.SceneTransitionUploadBoost() || curtainFastUpload);
    const bool preferSyncPack = packRuntime.PreferSyncUiPackDecode();
    const bool preferSyncUi = preferSyncPack && is2dUi;
    // Account for mandatory native texture creation and sync-pack wait time on
    // this frame so HD replacement bursts never stack on top of heavy native
    // decode frames during room entries or seamless area crossings; cap
    // consecutive deferrals for guaranteed forward progress.
    const bool starvationRescue =
        mConsecutiveOptionalDeferFrames >= kMaxConsecutiveOptionalUploadDefers &&
        mReplacementBytesThisFrame == 0U && mReplacementUploadNsThisFrame == 0U;
    const uint64_t usedUploadNsThisFrame = ComputeReplacementUploadUsedNsThisFrame(
        starvationRescue, is2dUi, mReplacementUploadNsThisFrame,
        mNativeTexCreateNsThisFrame, mSyncPackWaitUsedNsThisFrame);
    const uint64_t replacementBytesPerFrame =
        livePreviewBoosted
            ? kBoostedReplacementBytesPerFrame
            : (curtainFastUpload
                   ? kTransitionCurtainDrainPackBytesPerFrame
                   : (transitionUploadBoost ? kTransitionSyncPackBytesPerFrame
                                            : (preferSyncUi ? kPreferSyncUiPackBytesPerFrame
                                                            : kNormalReplacementBytesPerFrame)));
    const uint64_t replacementUploadBudgetNs =
        livePreviewBoosted
            ? kBoostedReplacementUploadBudgetNs
            : (curtainFastUpload
                   ? kTransitionCurtainDrainPackUploadBudgetNs
                   : (transitionUploadBoost ? kTransitionSyncPackUploadBudgetNs
                                            : (preferSyncUi ? kPreferSyncUiPackUploadBudgetNs
                                                            : kNormalReplacementUploadBudgetNs)));
    // Large replacements (>= 512x512, or >= 512 KiB 2D UI / >= 256 KiB 3D world)
    // stream incrementally via multi-frame horizontal strips + async block
    // allocation during visible gameplay. During opaque blackouts / curtain
    // drains, bypass the 2 MiB/frame strip queue and upload directly via pooled
    // large staging under the 32 MiB / 10 ms per-frame curtain budget so every
    // room texture finishes before the curtain lifts.
    const bool bypassStripForCurtain =
        ShouldBypassPicaStripUploadForCurtain(curtainDrain, curtainHdDrain, opaqueBlackout);
    const bool wouldUseStripUpload =
        !mStripStagingFailed &&
        ShouldUsePicaStripReplacementUpload(replacement.Width, replacement.Height, stagingBytes,
                                            runRenderThreadColorTransform, expandToRgba8,
                                            replacement.SourceId, is2dUi);
    const bool useStripUpload = wouldUseStripUpload && !bypassStripForCurtain;
    if (useStripUpload) {
        if (mTexturePackTrace && mTexturePackUploadTraced.insert(replacement.NativeHash).second) {
            Log("texpack-up: hash=%016llX native=%ux%u repl=%ux%u rfmt=%u levels=%u ui=%d",
                static_cast<unsigned long long>(replacement.NativeHash), static_cast<unsigned>(view.Width),
                static_cast<unsigned>(view.Height), static_cast<unsigned>(replacement.Width),
                static_cast<unsigned>(replacement.Height), static_cast<unsigned>(replacement.Format), levels,
                is2dUi ? 1 : 0);
        }
        (void)EnqueuePendingStripUpload(replacementPtr, dkFormat, levels,
                                        isBlockCompressed ? srcBlockBytes : uploadBpp,
                                        /*isBootPreUpload=*/false);
        NoteReplacementUploadDeferredThisFrame();
        if (deferredOut != nullptr) {
            *deferredOut = true;
        }
        return 0U;
    }
    const bool bypassUploadCap =
        (curtainHdDrain && !wouldUseStripUpload) ||
        ShouldBypassReplacementUploadCap(livePreviewBoosted, preferSyncPack, curtainDrain, is2dUi, stagingBytes,
                                         usedUploadNsThisFrame);
    const uint64_t usedBytesFull =
        (bypassUploadCap || transitionUploadBoost)
            ? mReplacementBytesThisFrame
            : (mReplacementBytesThisFrame + mUpscaleBytesThisFrame);
    if (!bypassUploadCap &&
        ShouldDeferOptionalTextureUpload(/*boosted=*/transitionUploadBoost, mNativeTexCreateNsThisFrame,
                                         mGeometryUploadBytesThisFrame, mConsecutiveOptionalDeferFrames)) {
        mOptionalUploadDeferredThisFrame = true;
        NoteReplacementUploadDeferredThisFrame();
        if (deferredOut != nullptr) {
            *deferredOut = true;
        }
        return 0U;
    }
    if (!bypassUploadCap &&
        !AllowsReplacementTextureUpload(usedBytesFull, stagingBytes, replacementBytesPerFrame,
                                        usedUploadNsThisFrame, replacementUploadBudgetNs)) {
        if (mReplacementBytesThisFrame == 0U && mReplacementUploadNsThisFrame == 0U) {
            mOptionalUploadDeferredThisFrame = true;
        }
        NoteReplacementUploadDeferredThisFrame();
        if (deferredOut != nullptr) {
            *deferredOut = true;
        }
        return 0U; // the native texture is drawn this frame; the next frames upload it
    }
    if (mTexturePackTrace && mTexturePackUploadTraced.insert(replacement.NativeHash).second) {
        Log("texpack-up: hash=%016llX native=%ux%u repl=%ux%u rfmt=%u levels=%u ui=%d",
            static_cast<unsigned long long>(replacement.NativeHash), static_cast<unsigned>(view.Width),
            static_cast<unsigned>(view.Height), static_cast<unsigned>(replacement.Width),
            static_cast<unsigned>(replacement.Height), static_cast<unsigned>(replacement.Format), levels,
            is2dUi ? 1 : 0);
    }
    // Track both per-frame upload time budget and TextureCreateNanoseconds
    // telemetry (tex_ms) for replacement uploads.
    struct ScopedUploadTimer {
        uint64_t& FrameNs;
        uint64_t* TotalStats = nullptr;
        std::chrono::steady_clock::time_point Start = std::chrono::steady_clock::now();
        ScopedUploadTimer(uint64_t& frameNs, uint64_t* totalStats) : FrameNs(frameNs), TotalStats(totalStats) {}
        ~ScopedUploadTimer() {
            const uint64_t elapsed = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - Start)
                    .count());
            FrameNs += elapsed;
            if (TotalStats != nullptr) {
                *TotalStats += elapsed;
            }
        }
    } uploadTimer{mReplacementUploadNsThisFrame,
                  (alreadyTimed || mTextureCreateTimerActive) ? nullptr : &mStats.TextureCreateNanoseconds};

    Texture texture;
    if (!CreateImage(texture, dkFormat, replacement.Width, replacement.Height, levels)) {
        NoteReplacementUploadDeferredThisFrame();
        if (deferredOut != nullptr) {
            *deferredOut = true;
        }
        return 0U;
    }
    // Reuse a warm pooled CPU-cached large staging block for >2 MiB uploads so
    // large HD textures copy at full cached CPU bandwidth without growing Stream.
    void* stagingCpu = nullptr;
    DkGpuAddr stagingGpu = DK_GPU_ADDR_INVALID;
    DkMemBlock stagingBlock = nullptr;
    uint32_t stagingFlushOffset = 0U;
    if (stagingBytes > kTempStagingThresholdBytes) {
        if (!AcquireLargeStaging(stagingBytes, "replacement staging", stagingCpu, stagingGpu, stagingBlock,
                                 &stagingFlushOffset)) {
            Destroy(texture);
            ++mStats.StreamFailures;
            NoteReplacementUploadDeferredThisFrame();
            if (deferredOut != nullptr) {
                *deferredOut = true;
            }
            return 0U;
        }
    } else {
        const StreamSpan staging = mDevice->Stream(stagingBytes, kStagingAlignment);
        if (staging.Cpu == nullptr) {
            Destroy(texture);
            ++mStats.StreamFailures;
            NoteReplacementUploadDeferredThisFrame();
            if (deferredOut != nullptr) {
                *deferredOut = true;
            }
            return 0U;
        }
        stagingCpu = staging.Cpu;
        stagingGpu = staging.Gpu;
    }
    auto* stagingBytesPtr = static_cast<uint8_t*>(stagingCpu);
    texture.ColorTransformMatched = ctMatch.Matched;
    texture.OpaqueAlpha = runRenderThreadColorTransform ? false : replacement.OpaqueAlpha;
    if (runRenderThreadColorTransform) {
        auto& prevMip = mColorTransformScratchA;
        auto& nextMip = mColorTransformScratchB;
        prevMip.resize(mips[0].Bytes);
        if (expandToRgba8) {
            ExpandCompactR8Rg8ToRgba8(replacement.Format, basePixels.data(), pixelCount, prevMip.data());
        } else {
            std::memcpy(prevMip.data(), basePixels.data(), mips[0].Bytes);
        }
        ct.TransformRgba8(ctMatch.NativeHash, ctMatch.LegacyHash, mips[0].Width, mips[0].Height, prevMip.data());
        std::memcpy(stagingBytesPtr + mips[0].Offset, prevMip.data(), mips[0].Bytes);
        for (uint32_t level = 1U; level < levels; ++level) {
            nextMip.resize(mips[level].Bytes);
            ::Sm3dl::Renderer::DownscaleRgba8Half(prevMip.data(), mips[level - 1U].Width, mips[level - 1U].Height,
                                                  nextMip.data());
            std::memcpy(stagingBytesPtr + mips[level].Offset, nextMip.data(), mips[level].Bytes);
            prevMip.swap(nextMip);
        }
        if (prevMip.capacity() > (8U << 20)) {
            std::vector<uint8_t>().swap(prevMip);
        }
        if (nextMip.capacity() > (8U << 20)) {
            std::vector<uint8_t>().swap(nextMip);
        }
    } else if (expandToRgba8) {
        ExpandCompactR8Rg8ToRgba8(replacement.Format, basePixels.data(), pixelCount, stagingBytesPtr + mips[0].Offset);
        for (uint32_t level = 1U; level < levels; ++level) {
            const auto& mipData = (*extraMips)[level - 1U];
            const uint64_t mipPixels = static_cast<uint64_t>(mips[level].Width) * mips[level].Height;
            ExpandCompactR8Rg8ToRgba8(replacement.Format, mipData.data(), mipPixels,
                                      stagingBytesPtr + mips[level].Offset);
        }
    } else {
        std::memcpy(stagingBytesPtr + mips[0].Offset, basePixels.data(), mips[0].Bytes);
        for (uint32_t level = 1U; level < levels; ++level) {
            const auto& mipData = (*extraMips)[level - 1U];
            std::memcpy(stagingBytesPtr + mips[level].Offset, mipData.data(), mips[level].Bytes);
        }
    }
    if (stagingBlock != nullptr) {
        const uint32_t blockSize = dkMemBlockGetSize(stagingBlock);
        const uint32_t maxFlush = blockSize > stagingFlushOffset ? (blockSize - stagingFlushOffset) : 0U;
        const uint32_t flushBytes = std::min<uint32_t>(AlignUp(stagingBytes, 64U), maxFlush);
        if (flushBytes != 0U) {
            dkMemBlockFlushCpuCache(stagingBlock, stagingFlushOffset, flushBytes);
        }
    }
    for (uint32_t level = 0U; level < levels; ++level) {
        UploadLevel(texture, level, mips[level].Width, mips[level].Height, stagingGpu + mips[level].Offset);
    }
    if (bypassStripForCurtain) {
        AbandonPendingStripUploadBySourceId(replacement.SourceId, /*retireForGpu=*/true);
    }
    const PicaSamplerKey replSamplerKey = MakePicaReplacementSamplerKey(
        view, replacement.Width, replacement.Height, levels, mSamplerPolicy,
        PromotePicaAnisoForOpaqueAlpha(anisoClass, view.Slot, alphaTestCutout, texture.OpaqueAlpha),
        EffectivePicaAlphaTestCutout(alphaTestCutout, texture.OpaqueAlpha), is2dUi);
    const uint32_t samplerSlot = SamplerSlot(replSamplerKey);
    texture.SamplerSlot = samplerSlot;
    texture.LastSamplerKey = replSamplerKey;
    texture.LastSamplerSlot = samplerSlot;
    texture.LastSamplerValid = true;
    texture.ReplacementWidth = replacement.Width;
    texture.ReplacementHeight = replacement.Height;
    texture.ReplacementLevels = static_cast<uint8_t>(levels);
    texture.PackSourceId = replacement.SourceId;
    WriteReplacementImageDescriptor(texture, replacement.Format, expandToRgba8);
    texture.LastUsedFrame = mFrame;
    mTextureBytes += texture.Bytes;
    mReplacementBytesThisFrame += stagingBytes;
    mStats.TextureBytes = mTextureBytes;
    mStats.TextureUploadBytes += stagingBytes;
    mStats.TextureReplacementBytes += stagingBytes;
    ++mStats.TextureReplacements;
    const uint64_t retiredHash = replacement.NativeHash;
    const bool pendingAlphaPatch =
        replacement.PendingAlphaGlyphPatch || replacement.PendingNativeAlphaRgbRepair;
    const bool keepPending = pendingAlphaPatch || upgradePending;
    texture.PackHash = retiredHash;
    MarkReplacementGpuResident(texture);
    texture.PackNeedsResolve = false;
    texture.PackPending = keepPending;
    RecordCompletedReplacementUpload();
    uint32_t finalImageSlot = texture.ImageSlot;
    Texture* storedPtr = nullptr;
    if (const auto existing = mTextures.find(key); existing != mTextures.end()) {
        if (existing->second.ReplacementWidth == 0U &&
            !opaqueBlackout && !curtainDrain && !curtainHdDrain && !livePreviewBoosted) {
            RecordHdLateSwap();
        }
        mTextureBytes -= std::min(mTextureBytes, existing->second.Bytes);
        RetireImage(existing->second, std::min(existing->second.LastUsedFrame, mFrame));
        existing->second = texture;
        storedPtr = &existing->second;
        finalImageSlot = existing->second.ImageSlot;
        AccountTextureRetirement(mStats, PicaTextureRetirementReason::InPlaceReplacementUpgrade);
        mStats.TextureBytes = mTextureBytes;
    } else {
        const auto inserted = mTextures.emplace(key, texture).first;
        storedPtr = &inserted->second;
        finalImageSlot = inserted->second.ImageSlot;
    }
    if (storedOut != nullptr) {
        *storedOut = storedPtr;
    }
    InvalidateTextureL1();
    if (!keepPending) {
        ::Sm3dl::Renderer::AzaharTexturePackRuntime::Instance().RetireReplacement(
            retiredHash, std::move(replacementPtr));
    }
    return dkMakeTextureHandle(finalImageSlot, samplerSlot);
}

DkResHandle PicaResources::UploadUpscaledResult(const Renderer3ds::PicaTextureView& view, const PicaImageKey& key,
                                                const Sm3dl::PicaUiUpscaleResult& upscaled, Texture** storedOut,
                                                bool alphaTestCutout, bool is2dUi, PicaAnisoClass anisoClass) {
    if (upscaled.Width == 0U || upscaled.Height == 0U) {
        return 0U;
    }
    const std::span<const uint8_t> baseSpan = upscaled.BasePixelSpan();
    const uint32_t srcBpp = upscaled.BytesPerPixel();
    const uint64_t pixelCount = static_cast<uint64_t>(upscaled.Width) * upscaled.Height;
    const uint64_t srcMip0Bytes = pixelCount * srcBpp;
    if (srcMip0Bytes == 0U || baseSpan.size() < srcMip0Bytes) {
        return 0U;
    }

    const auto& ct = ::Sm3dl::Renderer::GetTextureColorTransformHooks();
    ColorTransformMatch ctMatch{};
    if (ct.Active() && ClassifyPicaTexture(view) == PicaTextureUse::Color) {
        if (ct.NeedsLegacyHash && view.NativeFormat >= 5U) {
            std::vector<uint8_t> nativeBaseRgba;
            const size_t nativeBaseBytes = PicaBaseLevelBytes(view.NativeFormat, view.Width, view.Height);
            if (nativeBaseBytes != 0U && nativeBaseBytes <= view.NativeBytes.size()) {
                (void)DecodeBaseLevelForUpscale(view.NativeFormat, view.Width, view.Height, view.NativeBytes,
                                                nativeBaseRgba);
            }
            ctMatch = MatchColorTransform(view, nativeBaseRgba);
        } else {
            ctMatch = MatchColorTransform(view, {});
        }
    }

    const bool applyColorTransform = ctMatch.Matched && ct.ShouldTransform();
    const PicaWrap wrapS = MapPicaWrap(view.NativeWrapS);
    const PicaWrap wrapT = MapPicaWrap(view.NativeWrapT);
    const bool nonZeroBorder =
        (wrapS == PicaWrap::ClampToBorder || wrapT == PicaWrap::ClampToBorder) && view.BorderColor != 0U;
    const bool expandToRgba8 =
        (upscaled.Format != Sm3dl::PicaUiUpscaleFormat::Rgba8) && (applyColorTransform || nonZeroBorder);

    DkImageFormat dkFormat = DkImageFormat_RGBA8_Unorm;
    uint32_t uploadBpp = 4U;
    if (!expandToRgba8) {
        switch (upscaled.Format) {
            case Sm3dl::PicaUiUpscaleFormat::R8Alpha:
            case Sm3dl::PicaUiUpscaleFormat::R8Luminance:
                dkFormat = DkImageFormat_R8_Unorm;
                uploadBpp = 1U;
                break;
            case Sm3dl::PicaUiUpscaleFormat::Rg8LuminanceAlpha:
                dkFormat = DkImageFormat_RG8_Unorm;
                uploadBpp = 2U;
                break;
            case Sm3dl::PicaUiUpscaleFormat::Rgba8: break;
        }
    }

    const uint64_t mip0Bytes = pixelCount * uploadBpp;
    if (mip0Bytes == 0U || mip0Bytes > UINT32_MAX) {
        return 0U;
    }

    const uint32_t mip1W = std::max(1U, upscaled.Width >> 1U);
    const uint32_t mip1H = std::max(1U, upscaled.Height >> 1U);
    const uint64_t mip1Pixels = static_cast<uint64_t>(mip1W) * mip1H;
    const uint64_t srcMip1Bytes = mip1Pixels * srcBpp;
    const uint64_t uploadMip1Bytes = mip1Pixels * uploadBpp;
    const uint64_t alignedMip1Offset =
        (mip0Bytes + static_cast<uint64_t>(kStagingAlignment) - 1ULL) & ~(static_cast<uint64_t>(kStagingAlignment) - 1ULL);
    const uint64_t totalWithMip1 = alignedMip1Offset + uploadMip1Bytes;
    const bool hasValidMip1 = upscaled.Width >= 2U && upscaled.Height >= 2U && upscaled.Mip1Width == mip1W &&
                              upscaled.Mip1Height == mip1H && upscaled.Mip1Pixels.size() >= srcMip1Bytes;
    // Allow up to 12 MiB packed mip0+mip1 so 4x 2048x4096 R8 font sheets
    // (8 MiB + 2 MiB) retain Mip1 and minify cleanly without aliasing.
    const bool useMip1 = hasValidMip1 && totalWithMip1 <= (12ULL << 20);
    const uint32_t levels = useMip1 ? 2U : 1U;
    const uint64_t stagingBytes64 = useMip1 ? totalWithMip1 : mip0Bytes;
    if (stagingBytes64 == 0U || stagingBytes64 > UINT32_MAX) {
        return 0U;
    }
    const uint32_t stagingBytes = static_cast<uint32_t>(stagingBytes64);

    struct ScopedUpscaleUploadTimer {
        uint64_t& FrameNs;
        std::chrono::steady_clock::time_point Start = std::chrono::steady_clock::now();
        explicit ScopedUpscaleUploadTimer(uint64_t& frameNs) : FrameNs(frameNs) {}
        ~ScopedUpscaleUploadTimer() {
            FrameNs += static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - Start)
                    .count());
        }
    } uploadTimer{mReplacementUploadNsThisFrame};

    Texture texture;
    if (!CreateImage(texture, dkFormat, upscaled.Width, upscaled.Height, levels)) {
        return 0U;
    }

    // Reuse a warm pooled CPU-cached large staging block for >2 MiB uploads so
    // large 4x font sheets copy fast without growing per-slot Stream blocks.
    void* stagingCpu = nullptr;
    DkGpuAddr stagingGpu = DK_GPU_ADDR_INVALID;
    DkMemBlock stagingBlock = nullptr;
    uint32_t stagingFlushOffset = 0U;
    if (stagingBytes > kTempStagingThresholdBytes) {
        if (!AcquireLargeStaging(stagingBytes, "upscale staging", stagingCpu, stagingGpu, stagingBlock,
                                 &stagingFlushOffset)) {
            Destroy(texture);
            ++mStats.StreamFailures;
            return 0U;
        }
    } else {
        const StreamSpan staging = mDevice->Stream(stagingBytes, kStagingAlignment);
        if (staging.Cpu == nullptr) {
            Destroy(texture);
            ++mStats.StreamFailures;
            return 0U;
        }
        stagingCpu = staging.Cpu;
        stagingGpu = staging.Gpu;
    }

    const auto expandCompactToRgba8 = [](Sm3dl::PicaUiUpscaleFormat fmt, const uint8_t* src, uint64_t count,
                                         uint8_t* dst) noexcept {
        switch (fmt) {
            case Sm3dl::PicaUiUpscaleFormat::R8Alpha:
                ExpandCompactR8Rg8ToRgba8(::Sm3dl::Renderer::AzaharTexturePixelFormat::R8Alpha, src, count, dst);
                break;
            case Sm3dl::PicaUiUpscaleFormat::R8Luminance:
                ExpandCompactR8Rg8ToRgba8(::Sm3dl::Renderer::AzaharTexturePixelFormat::R8Luminance, src, count, dst);
                break;
            case Sm3dl::PicaUiUpscaleFormat::Rg8LuminanceAlpha:
                ExpandCompactR8Rg8ToRgba8(::Sm3dl::Renderer::AzaharTexturePixelFormat::Rg8LuminanceAlpha, src, count,
                                          dst);
                break;
            case Sm3dl::PicaUiUpscaleFormat::Rgba8: break;
        }
    };

    auto* stagingBytesPtr = static_cast<uint8_t*>(stagingCpu);
    texture.ColorTransformMatched = ctMatch.Matched;
    bool upscaledOpaque = false;
    if (!applyColorTransform) {
        if (upscaled.Format == Sm3dl::PicaUiUpscaleFormat::R8Luminance) {
            upscaledOpaque = true;
        } else if (upscaled.Format == Sm3dl::PicaUiUpscaleFormat::Rgba8 &&
                   !Renderer3ds::PicaTextureFormatCarriesAlpha(view.NativeFormat)) {
            upscaledOpaque =
                !::Sm3dl::Renderer::Rgba8HasNonOpaqueAlpha(baseSpan.data(), upscaled.Width, upscaled.Height) &&
                (!useMip1 || !::Sm3dl::Renderer::Rgba8HasNonOpaqueAlpha(upscaled.Mip1Pixels.data(), mip1W, mip1H));
        }
    }
    texture.OpaqueAlpha = upscaledOpaque;
    if (applyColorTransform) {
        std::vector<uint8_t> workBuf(static_cast<size_t>(mip0Bytes));
        if (expandToRgba8) {
            expandCompactToRgba8(upscaled.Format, baseSpan.data(), pixelCount, workBuf.data());
        } else {
            std::memcpy(workBuf.data(), baseSpan.data(), static_cast<size_t>(mip0Bytes));
        }
        ct.TransformRgba8(ctMatch.NativeHash, ctMatch.LegacyHash, upscaled.Width, upscaled.Height, workBuf.data());
        std::memcpy(stagingBytesPtr, workBuf.data(), static_cast<size_t>(mip0Bytes));
        if (useMip1) {
            std::vector<uint8_t> mip1Work(static_cast<size_t>(uploadMip1Bytes));
            ::Sm3dl::Renderer::DownscaleRgba8Half(workBuf.data(), upscaled.Width, upscaled.Height, mip1Work.data());
            std::memcpy(stagingBytesPtr + alignedMip1Offset, mip1Work.data(), static_cast<size_t>(uploadMip1Bytes));
        }
    } else if (expandToRgba8) {
        expandCompactToRgba8(upscaled.Format, baseSpan.data(), pixelCount, stagingBytesPtr);
        if (useMip1) {
            expandCompactToRgba8(upscaled.Format, upscaled.Mip1Pixels.data(), mip1Pixels,
                                 stagingBytesPtr + alignedMip1Offset);
        }
    } else {
        std::memcpy(stagingBytesPtr, baseSpan.data(), static_cast<size_t>(mip0Bytes));
        if (useMip1) {
            std::memcpy(stagingBytesPtr + alignedMip1Offset, upscaled.Mip1Pixels.data(),
                        static_cast<size_t>(uploadMip1Bytes));
        }
    }

    if (stagingBlock != nullptr) {
        const uint32_t blockSize = dkMemBlockGetSize(stagingBlock);
        const uint32_t maxFlush = blockSize > stagingFlushOffset ? (blockSize - stagingFlushOffset) : 0U;
        const uint32_t flushBytes = std::min<uint32_t>(AlignUp(stagingBytes, 64U), maxFlush);
        if (flushBytes != 0U) {
            dkMemBlockFlushCpuCache(stagingBlock, stagingFlushOffset, flushBytes);
        }
    }

    UploadLevel(texture, 0U, upscaled.Width, upscaled.Height, stagingGpu);
    if (useMip1) {
        UploadLevel(texture, 1U, mip1W, mip1H, stagingGpu + static_cast<uint32_t>(alignedMip1Offset));
    }

    const PicaSamplerKey upSamplerKey = MakePicaReplacementSamplerKey(
        view, upscaled.Width, upscaled.Height, levels, mSamplerPolicy,
        PromotePicaAnisoForOpaqueAlpha(anisoClass, view.Slot, alphaTestCutout, texture.OpaqueAlpha),
        EffectivePicaAlphaTestCutout(alphaTestCutout, texture.OpaqueAlpha), is2dUi);
    const uint32_t samplerSlot = SamplerSlot(upSamplerKey);
    texture.SamplerSlot = samplerSlot;
    texture.LastSamplerKey = upSamplerKey;
    texture.LastSamplerSlot = samplerSlot;
    texture.LastSamplerValid = true;
    texture.ReplacementWidth = upscaled.Width;
    texture.ReplacementHeight = upscaled.Height;
    texture.ReplacementLevels = static_cast<uint8_t>(levels);
    DkImageView imageView;
    dkImageViewDefaults(&imageView, &texture.Image);
    imageView.mipLevelOffset = 0U;
    imageView.mipLevelCount = static_cast<uint8_t>(levels);
    if (!expandToRgba8) {
        switch (upscaled.Format) {
            case Sm3dl::PicaUiUpscaleFormat::R8Alpha:
                imageView.swizzle[0] = DkImageSwizzle_Zero;
                imageView.swizzle[1] = DkImageSwizzle_Zero;
                imageView.swizzle[2] = DkImageSwizzle_Zero;
                imageView.swizzle[3] = DkImageSwizzle_Red;
                break;
            case Sm3dl::PicaUiUpscaleFormat::R8Luminance:
                imageView.swizzle[0] = DkImageSwizzle_Red;
                imageView.swizzle[1] = DkImageSwizzle_Red;
                imageView.swizzle[2] = DkImageSwizzle_Red;
                imageView.swizzle[3] = DkImageSwizzle_One;
                break;
            case Sm3dl::PicaUiUpscaleFormat::Rg8LuminanceAlpha:
                imageView.swizzle[0] = DkImageSwizzle_Red;
                imageView.swizzle[1] = DkImageSwizzle_Red;
                imageView.swizzle[2] = DkImageSwizzle_Red;
                imageView.swizzle[3] = DkImageSwizzle_Green;
                break;
            case Sm3dl::PicaUiUpscaleFormat::Rgba8: break;
        }
    }
    DkImageDescriptor descriptor;
    dkImageDescriptorInitialize(&descriptor, &imageView, false, false);
    std::memcpy(&mImageDescriptors[texture.ImageSlot], &descriptor, sizeof(descriptor));
    mDescriptorWritten = true;
    texture.LastUsedFrame = mFrame;
    mTextureBytes += texture.Bytes;
    mUpscaleBytesThisFrame += stagingBytes;
    mStats.TextureBytes = mTextureBytes;
    mStats.TextureUploadBytes += stagingBytes;
    ++mStats.TexturesCreated;
    const auto inserted = mTextures.emplace(key, texture).first;
    if (storedOut != nullptr) {
        *storedOut = &inserted->second;
    }
    return dkMakeTextureHandle(inserted->second.ImageSlot, samplerSlot);
}

DkResHandle PicaResources::LightingLutHandle(const Renderer3ds::PicaLightingLutView& lut) {
    const DkResHandle fallback = dkMakeTextureHandle(kFallbackIntegerImage, kNearestSampler);
    if (!lut.Valid()) {
        return fallback;
    }
    LutL1Set& l1Set = mLutL1[LutL1Index(lut.ContentHash)];
    for (size_t w = 0U; w < kLutL1Ways; ++w) {
        if (l1Set.Ways[w].Valid && l1Set.Ways[w].Hash == lut.ContentHash) {
            l1Set.Ways[w].Entry->LastUsedFrame = mFrame;
            return l1Set.Ways[w].Handle;
        }
    }
    const auto insertLutL1 = [&](uint64_t hash, DkResHandle handle, Texture* entry) noexcept {
        size_t pos = kLutL1Ways - 1U;
        for (size_t w = 0U; w < kLutL1Ways; ++w) {
            if (!l1Set.Ways[w].Valid || l1Set.Ways[w].Hash == hash) {
                pos = w;
                break;
            }
        }
        for (size_t j = pos; j > 0U; --j) {
            l1Set.Ways[j] = l1Set.Ways[j - 1U];
        }
        l1Set.Ways[0] = {true, hash, handle, entry};
    };
    if (const auto found = mLuts.find(lut.ContentHash); found != mLuts.end()) {
        found->second.LastUsedFrame = mFrame;
        const DkResHandle handle = dkMakeTextureHandle(found->second.ImageSlot, kNearestSampler);
        insertLutL1(lut.ContentHash, handle, &found->second);
        return handle;
    }
    const uint32_t bytes = static_cast<uint32_t>(lut.PackedEntries.size_bytes());
    const StreamSpan staging = mDevice->Stream(bytes, kStagingAlignment);
    if (staging.Cpu == nullptr) {
        ++mStats.StreamFailures;
        return fallback;
    }
    Texture texture;
    if (!CreateImage(texture, DkImageFormat_R32_Uint, 256U, 24U, 1U)) {
        ++mStats.TextureFailures;
        return fallback;
    }
    std::memcpy(staging.Cpu, lut.PackedEntries.data(), bytes);
    UploadLevel(texture, 0U, 256U, 24U, staging.Gpu);
    WriteImageDescriptor(texture.ImageSlot, texture.Image);
    texture.SamplerSlot = kNearestSampler;
    texture.LastUsedFrame = mFrame;
    mLutBytes += texture.Bytes;
    ++mStats.LutsCreated;
    const auto inserted = mLuts.emplace(lut.ContentHash, texture).first;
    const DkResHandle handle = dkMakeTextureHandle(inserted->second.ImageSlot, kNearestSampler);
    insertLutL1(lut.ContentHash, handle, &inserted->second);
    return handle;
}

DkResHandle PicaResources::FloatLutHandle(const Renderer3ds::PicaLightingLutView& lighting,
                                          const Renderer3ds::PicaFogLutView& fog) {
    static_assert(kPicaFloatLutSafeRecycleFrames >= kFramesInFlight + 2U,
                  "FloatLut recycle window must exceed GPU frames in flight");
    const DkResHandle fallback = dkMakeTextureHandle(kFallbackFloatLutImage, kNearestSampler);
    const bool lightingValid = lighting.Valid();
    const bool fogHasEntries = fog.Entries.size() == Renderer3ds::kPicaFogLutFloatCount;
    const bool fogValid = fogHasEntries && (fog.IdentityAvailable || !fog.Entries.empty());
    if (!lightingValid && !fogValid) {
        return fallback;
    }
    // Always key by content hash of the 256 fog floats so identical tables
    // (even from distinct monotonic snapshots) share a single GPU DkImage.
    uint64_t fogContentHash = 0ULL;
    if (fogValid) {
        if (fog.IdentityAvailable && mLastFloatLutFogHashValid &&
            mLastFloatLutFogRawIdentity == fog.Identity &&
            mLastFloatLutFogPtr == fog.Entries.data()) [[likely]] {
            fogContentHash = mLastFloatLutFogContentHash;
        } else {
            fogContentHash = ComputePicaFogLutContentHash(fog.Entries);
            if (fog.IdentityAvailable) {
                mLastFloatLutFogRawIdentity = fog.Identity;
                mLastFloatLutFogPtr = fog.Entries.data();
                mLastFloatLutFogContentHash = fogContentHash;
                mLastFloatLutFogHashValid = true;
            }
        }
    }
    const uint64_t key = ComputePicaFloatLutCacheKey(
        lightingValid ? lighting.ContentHash : 0ULL, lightingValid,
        fogContentHash, fogValid);
    if (mLastFloatLutValid && mLastFloatLutKey == key) [[likely]] {
        if (mLastFloatLutEntry->LastUsedFrame != mFrame) {
            mLastFloatLutEntry->LastUsedFrame = mFrame;
            if (mLastFloatLutEntry->DistinctFramesUsed < std::numeric_limits<uint32_t>::max()) {
                ++mLastFloatLutEntry->DistinctFramesUsed;
            }
        }
        return mLastFloatLutHandle;
    }
    if (const auto found = mFloatLuts.find(key); found != mFloatLuts.end()) {
        if (found->second.LastUsedFrame != mFrame) {
            found->second.LastUsedFrame = mFrame;
            if (found->second.DistinctFramesUsed < std::numeric_limits<uint32_t>::max()) {
                ++found->second.DistinctFramesUsed;
            }
        }
        const DkResHandle handle = dkMakeTextureHandle(found->second.ImageSlot, kNearestSampler);
        mLastFloatLutValid = true;
        mLastFloatLutKey = key;
        mLastFloatLutHandle = handle;
        mLastFloatLutEntry = &found->second;
        return handle;
    }
    const StreamSpan staging = mDevice->Stream(kPicaFloatLutByteSize, kStagingAlignment);
    if (staging.Cpu == nullptr) {
        ++mStats.StreamFailures;
        return fallback;
    }
    // For animated fog / transient dynamic LUTs, recycle an inactive DkImage
    // in-place via UploadLevel once it is >= kPicaFloatLutSafeRecycleFrames old
    // (guaranteed idle on the GPU) while keeping static LUTs resident.
    if (mFloatLuts.size() >= kPicaFloatLutSoftCap) {
        mFloatLutRecycleMetaScratch.clear();
        mFloatLutRecycleKeyScratch.clear();
        mFloatLutRecycleMetaScratch.reserve(mFloatLuts.size());
        mFloatLutRecycleKeyScratch.reserve(mFloatLuts.size());
        for (const auto& [entryKey, entryTex] : mFloatLuts) {
            mFloatLutRecycleMetaScratch.push_back(
                {entryTex.LastUsedFrame, entryTex.DistinctFramesUsed});
            mFloatLutRecycleKeyScratch.push_back(entryKey);
        }
        if (const auto victimIdx =
                SelectPicaFloatLutRecycleVictim(mFloatLutRecycleMetaScratch, mFrame);
            victimIdx.has_value()) {
            const uint64_t victimKey = mFloatLutRecycleKeyScratch[*victimIdx];
            if (const auto victimIt = mFloatLuts.find(victimKey); victimIt != mFloatLuts.end()) {
                mLastFloatLutValid = false;
                mLastFloatLutEntry = nullptr;
                auto node = mFloatLuts.extract(victimIt);
                node.key() = key;
                Texture& reused = node.mapped();
                EncodePicaFloatLut256x25(
                    lightingValid ? lighting.PackedEntries : std::span<const uint32_t>{},
                    fogValid ? fog.Entries : std::span<const float>{},
                    static_cast<uint32_t*>(staging.Cpu));
                UploadLevel(reused, 0U, kPicaFloatLutWidth, kPicaFloatLutHeight, staging.Gpu);
                reused.LastUsedFrame = mFrame;
                reused.DistinctFramesUsed = 1U;
                const auto inserted = mFloatLuts.insert(std::move(node)).position;
                const DkResHandle handle = dkMakeTextureHandle(inserted->second.ImageSlot, kNearestSampler);
                mLastFloatLutValid = true;
                mLastFloatLutKey = key;
                mLastFloatLutHandle = handle;
                mLastFloatLutEntry = &inserted->second;
                return handle;
            }
        }
    }
    Texture texture;
    if (!CreateImage(texture, DkImageFormat_RG16_Float, kPicaFloatLutWidth, kPicaFloatLutHeight, 1U)) {
        ++mStats.TextureFailures;
        return fallback;
    }
    EncodePicaFloatLut256x25(
        lightingValid ? lighting.PackedEntries : std::span<const uint32_t>{},
        fogValid ? fog.Entries : std::span<const float>{},
        static_cast<uint32_t*>(staging.Cpu));
    UploadLevel(texture, 0U, kPicaFloatLutWidth, kPicaFloatLutHeight, staging.Gpu);
    WriteImageDescriptor(texture.ImageSlot, texture.Image);
    texture.SamplerSlot = kNearestSampler;
    texture.LastUsedFrame = mFrame;
    texture.DistinctFramesUsed = 1U;
    mFloatLutBytes += texture.Bytes;
    ++mStats.LutsCreated;
    const auto inserted = mFloatLuts.emplace(key, texture).first;
    const DkResHandle handle = dkMakeTextureHandle(inserted->second.ImageSlot, kNearestSampler);
    mLastFloatLutValid = true;
    mLastFloatLutKey = key;
    mLastFloatLutHandle = handle;
    mLastFloatLutEntry = &inserted->second;
    return handle;
}

namespace {
[[nodiscard]] inline bool SourceAttributesEqual(const Renderer3ds::PicaVertexAttributeView* a,
                                                const Renderer3ds::PicaVertexAttributeView* b,
                                                uint8_t count) noexcept {
    static_assert(sizeof(Renderer3ds::PicaVertexAttributeView) == 6U);
    if (count == 0U) {
        return true;
    }
    const auto* pa = reinterpret_cast<const uint8_t*>(a);
    const auto* pb = reinterpret_cast<const uint8_t*>(b);
    if (count == kPicaVertexAttributeCount) [[likely]] {
#if defined(__aarch64__) && defined(__ARM_NEON)
        static_assert(kPicaVertexAttributeCount * 6U == 96U);
        const uint8x16_t d0 = veorq_u8(vld1q_u8(pa), vld1q_u8(pb));
        const uint8x16_t d1 = veorq_u8(vld1q_u8(pa + 16U), vld1q_u8(pb + 16U));
        const uint8x16_t d2 = veorq_u8(vld1q_u8(pa + 32U), vld1q_u8(pb + 32U));
        const uint8x16_t d3 = veorq_u8(vld1q_u8(pa + 48U), vld1q_u8(pb + 48U));
        const uint8x16_t d4 = veorq_u8(vld1q_u8(pa + 64U), vld1q_u8(pb + 64U));
        const uint8x16_t d5 = veorq_u8(vld1q_u8(pa + 80U), vld1q_u8(pb + 80U));
        return vmaxvq_u32(vreinterpretq_u32_u8(
                   vorrq_u8(vorrq_u8(vorrq_u8(d0, d1), vorrq_u8(d2, d3)),
                            vorrq_u8(d4, d5)))) == 0U;
#else
        uint64_t diff = 0U;
        for (size_t offset = 0U; offset < kPicaVertexAttributeCount * 6U; offset += 8U) {
            uint64_t wa = 0U;
            uint64_t wb = 0U;
            std::memcpy(&wa, pa + offset, 8U);
            std::memcpy(&wb, pb + offset, 8U);
            diff |= (wa ^ wb);
        }
        return diff == 0U;
#endif
    }
    const size_t bytes = static_cast<size_t>(count) * 6U;
    if (bytes < 8U) {
        uint32_t a0 = 0U, b0 = 0U;
        uint16_t a1 = 0U, b1 = 0U;
        std::memcpy(&a0, pa, 4U);
        std::memcpy(&b0, pb, 4U);
        std::memcpy(&a1, pa + 4U, 2U);
        std::memcpy(&b1, pb + 4U, 2U);
        return ((a0 ^ b0) | (static_cast<uint32_t>(a1) ^ static_cast<uint32_t>(b1))) == 0U;
    }
    uint64_t diff = 0U;
    for (size_t offset = 0U; offset + 8U <= bytes; offset += 8U) {
        uint64_t wa = 0U;
        uint64_t wb = 0U;
        std::memcpy(&wa, pa + offset, 8U);
        std::memcpy(&wb, pb + offset, 8U);
        diff |= (wa ^ wb);
    }
    if ((bytes & 7U) != 0U) {
        uint64_t wa = 0U;
        uint64_t wb = 0U;
        std::memcpy(&wa, pa + (bytes - 8U), 8U);
        std::memcpy(&wb, pb + (bytes - 8U), 8U);
        diff |= (wa ^ wb);
    }
    return diff == 0U;
}
} // namespace

bool PicaResources::TryPrepareCachedGeometryFast(const GfxNativePicaDrawView& draw, PicaDrawResources& out) {
    if (!draw.GeometryIdentityAvailable || draw.GeometryIdentity == 0U || draw.GeometryContentVersion == 0U) {
        return false;
    }
    const size_t l1Idx = GeometryL1Index(draw.GeometryIdentity);
    const GeometryL1Set& l1Set = mGeometryL1[l1Idx];
    const GeometryGpuEntry* cachedPtr = nullptr;
    for (size_t w = 0U; w < kGeometryL1Ways; ++w) {
        if (l1Set.Ways[w].Identity == draw.GeometryIdentity) {
            cachedPtr = l1Set.Ways[w].Entry;
            break;
        }
    }
    if (cachedPtr == nullptr) {
        const auto gpuIt = mGeometryGpu.find(draw.GeometryIdentity);
        if (gpuIt == mGeometryGpu.end()) {
            return false;
        }
        cachedPtr = &gpuIt->second;
        InsertGeometryL1(l1Idx, draw.GeometryIdentity, cachedPtr);
    }
    const GeometryGpuEntry& cached = *cachedPtr;
    if (!cached.FastMatchEligible || cached.ContentVersion != draw.GeometryContentVersion ||
        cached.BaseGpu == DK_GPU_ADDR_INVALID || cached.Indexed != draw.Indexed ||
        cached.IndicesAre16Bit != draw.IndicesAre16Bit || cached.VertexCount != draw.VertexCount ||
        cached.SourceIndexBytes != draw.IndexBytes.size() ||
        cached.SourceBindingCount != draw.VertexBindings.size() ||
        cached.SourceAttributeCount != draw.VertexAttributes.size()) {
        return false;
    }
    for (const auto& b : draw.VertexBindings) {
        if (b.Binding >= kPicaConstantVertexBinding ||
            (cached.Vertices.BindingMask & (1U << b.Binding)) == 0U ||
            cached.Vertices.BindingStride[b.Binding] != b.ByteStride ||
            cached.Vertices.BindingPerInstance[b.Binding] != b.PerInstance ||
            cached.BindingByteSizes[b.Binding] != b.Bytes.size()) {
            return false;
        }
    }
    if (!SourceAttributesEqual(cached.SourceAttributes.data(), draw.VertexAttributes.data(),
                               cached.SourceAttributeCount)) {
        return false;
    }
    // EvictOldest only reclaims entries idle for >= 120 frames under the 64 MiB
    // budget, so refreshing the registry LRU every 16 frames (or immediately
    // when the cache grows large) keeps active meshes well within the idle
    // window while cutting per-frame registry hash/LRU traffic by ~94%.
    const bool needRegistryTouch =
        cached.LastTouchedFrame == 0U || mFrame < cached.LastTouchedFrame ||
        (mFrame - cached.LastTouchedFrame) >= 16U || mGeometryGpu.size() >= 8192U;
    if (needRegistryTouch) {
        if (!mGeometryRegistry.TouchHit(draw.GeometryIdentity, draw.GeometryContentVersion, mFrame)) {
            return false;
        }
        cached.LastTouchedFrame = mFrame;
    }
    out.CachedGeometry = &cached;
    out.VertexStream = cached.BaseGpu;
    if (draw.Indexed) {
        out.IndexStream = cached.BaseGpu + cached.IndexOffset;
        out.IndexBlockBase = cached.IndexBlockBase;
        out.IndexBytes = cached.IndexBytes;
        out.IndexIs16Bit = true;
    }
    ++mStats.GeometryPersistentDraws;
    return true;
}

bool PicaResources::PrepareCachedGeometry(const GfxNativePicaDrawView& draw, PicaDrawResources& out) {
    if (!draw.GeometryIdentityAvailable || draw.GeometryIdentity == 0U || draw.GeometryContentVersion == 0U) {
        return false;
    }
    const auto toScalar = [](Renderer3ds::PicaVertexFormat fmt) {
        switch (fmt) {
            case Renderer3ds::PicaVertexFormat::SignedByte: return Sm3dl::PicaNriVertexScalar::SignedByte;
            case Renderer3ds::PicaVertexFormat::UnsignedByte: return Sm3dl::PicaNriVertexScalar::UnsignedByte;
            case Renderer3ds::PicaVertexFormat::SignedShort: return Sm3dl::PicaNriVertexScalar::SignedShort;
            case Renderer3ds::PicaVertexFormat::Float: break;
        }
        return Sm3dl::PicaNriVertexScalar::Float;
    };
    mScratchStreams.clear();
    mScratchStreams.reserve(draw.VertexBindings.size());
    for (const auto& b : draw.VertexBindings) {
        mScratchStreams.push_back({{b.Binding, b.ByteStride, b.PerInstance}, b.Bytes});
    }
    mScratchAttributes.clear();
    mScratchAttributes.reserve(draw.VertexAttributes.size());
    for (const auto& a : draw.VertexAttributes) {
        mScratchAttributes.push_back({a.Location, a.Binding, toScalar(a.Format), a.ComponentCount, a.ByteOffset});
    }
    Sm3dl::PicaGeometryRequest request;
    request.Identity = draw.GeometryIdentity;
    request.ContentVersion = draw.GeometryContentVersion;
    request.IdentityAvailable = true;
    request.FrameId = mFrame;
    request.VertexStreams = mScratchStreams;
    request.VertexAttributes = mScratchAttributes;
    request.IndexBytes = draw.IndexBytes;
    request.Indexed = draw.Indexed;
    request.IndicesAre16Bit = draw.IndicesAre16Bit;
    request.VertexCount = draw.VertexCount;
    request.BuildPackedStreams = false;
    request.SkipPayload = true;

    const auto resolved = mGeometryRegistry.Resolve(request);
    for (const uint64_t evictedId : mGeometryRegistry.TakeEvictedIdentities()) {
        if (const auto it = mGeometryGpu.find(evictedId); it != mGeometryGpu.end()) {
            InvalidateGeometryL1Entry(evictedId);
            ++mDepthPrepassGeoEpoch;
            RetireGeometryEntry(it->second);
            mGeometryGpu.erase(it);
        }
    }
    if (!resolved.Cacheable || resolved.Geometry == nullptr) {
        return false;
    }
    const auto& prepared = *resolved.Geometry;
    auto gpuIt = mGeometryGpu.find(draw.GeometryIdentity);
    if (resolved.CacheHit && gpuIt != mGeometryGpu.end() && gpuIt->second.ContentVersion == prepared.ContentVersion &&
        gpuIt->second.StructuralSignature == prepared.StructuralSignature &&
        gpuIt->second.BaseGpu != DK_GPU_ADDR_INVALID) {
        gpuIt->second.LastTouchedFrame = mFrame;
        const auto& cached = gpuIt->second;
        InsertGeometryL1(GeometryL1Index(draw.GeometryIdentity), draw.GeometryIdentity, &cached);
        out.CachedGeometry = &cached;
        out.VertexStream = cached.BaseGpu;
        if (draw.Indexed) {
            out.IndexStream = cached.BaseGpu + cached.IndexOffset;
            out.IndexBlockBase = cached.IndexBlockBase;
            out.IndexBytes = cached.IndexBytes;
            out.IndexIs16Bit = true;
        }
        ++mStats.GeometryPersistentDraws;
        return true;
    }
    if (prepared.PayloadBytes == 0U || prepared.PayloadBytes > 0x7FFFFFFFULL ||
        prepared.SourceBindings.size() != draw.VertexBindings.size()) {
        return false;
    }

    // Defer retiring the previous entry until after the replacement acquires its
    // shared backing references so a single-user draw whose index buffer changes
    // keeps its shared vertex backing resident without a redundant re-upload.
    std::optional<GeometryGpuEntry> previousEntry;
    if (gpuIt != mGeometryGpu.end()) {
        InvalidateGeometryL1Entry(draw.GeometryIdentity);
        ++mDepthPrepassGeoEpoch;
        previousEntry = std::move(gpuIt->second);
        mGeometryGpu.erase(gpuIt);
    }
    struct RetirePreviousGuard {
        PicaResources* Self;
        std::optional<GeometryGpuEntry>* Entry;
        ~RetirePreviousGuard() {
            if (Entry->has_value()) {
                Self->RetireGeometryEntry(**Entry);
                Entry->reset();
            }
        }
    } retirePrevious{this, &previousEntry};

    const auto payloadBytes = static_cast<uint32_t>(prepared.PayloadBytes);
    GeometryGpuEntry entry;
    entry.CacheRevision = mNextGeometryRevision++;
    entry.ContentVersion = prepared.ContentVersion;
    entry.StructuralSignature = prepared.StructuralSignature;
    entry.LastTouchedFrame = mFrame;
    entry.Vertices = out.Vertices;
    entry.Indexed = draw.Indexed;
    entry.IndicesAre16Bit = draw.IndicesAre16Bit;
    entry.VertexCount = draw.VertexCount;
    entry.SourceIndexBytes = draw.IndexBytes.size();
    entry.SourceBindingCount = static_cast<uint8_t>(std::min<size_t>(draw.VertexBindings.size(), 255U));
    entry.SourceAttributeCount = static_cast<uint8_t>(std::min<size_t>(draw.VertexAttributes.size(), 255U));
    entry.FastMatchEligible =
        draw.VertexBindings.size() <= 255U && draw.VertexAttributes.size() <= kPicaVertexAttributeCount &&
        draw.VertexBindings.size() == static_cast<size_t>(std::popcount(entry.Vertices.BindingMask)) &&
        draw.VertexAttributes.size() == static_cast<size_t>(std::popcount(entry.Vertices.AttributeMask));
    if (entry.FastMatchEligible && !draw.VertexAttributes.empty()) {
        std::memcpy(entry.SourceAttributes.data(), draw.VertexAttributes.data(),
                    draw.VertexAttributes.size() * sizeof(Renderer3ds::PicaVertexAttributeView));
    }
    for (const auto& b : draw.VertexBindings) {
        if (b.Binding < kPicaConstantVertexBinding) {
            if (b.Bytes.size() > UINT32_MAX) {
                entry.FastMatchEligible = false;
            } else {
                entry.BindingByteSizes[b.Binding] = static_cast<uint32_t>(b.Bytes.size());
            }
        }
    }
    // Resolve coalesced shared backing vertex buffers once per BackingVersion so
    // hundreds of NW4C/BCH sub-meshes sharing one vertex buffer upload it a
    // single time instead of duplicating overlapping slices into VRAM.
    std::array<DkGpuAddr, 16> sharedBindingGpu{};
    sharedBindingGpu.fill(DK_GPU_ADDR_INVALID);
    uint64_t uploadedBytesThisCall = 0U;
    bool hasAnySharedBinding = false;
    DkGpuAddr firstSharedGpu = DK_GPU_ADDR_INVALID;
    for (size_t i = 0U; i < draw.VertexBindings.size(); ++i) {
        const auto& b = draw.VertexBindings[i];
        if (b.BackingVersion == 0U || b.BackingBytes.empty() ||
            b.BackingBytes.size() > 0x7FFFFFFFULL ||
            b.Binding >= kPicaConstantVertexBinding ||
            (b.BackingByteOffset & 3U) != 0U ||
            static_cast<uint64_t>(b.BackingByteOffset) + b.Bytes.size() > b.BackingBytes.size()) {
            continue;
        }
        auto sharedIt = mSharedVertexGpu.find(b.BackingVersion);
        if (sharedIt == mSharedVertexGpu.end()) {
            SharedVertexGpuEntry shared{};
            const auto backingBytes = static_cast<uint32_t>(b.BackingBytes.size());
            uint8_t* sharedCpu = nullptr;
            DkMemBlock sharedBlock = nullptr;
            uint32_t sharedOff = 0U;
            uint32_t sharedBlockBytes = 0U;
            if (!AllocateGeometryStorage(backingBytes, shared.Slab, shared.DedicatedMemory, shared.DedicatedBytes,
                                         sharedCpu, shared.BaseGpu, sharedBlock, sharedOff, sharedBlockBytes)) {
                ReleaseSharedVertexBackings(entry);
                return false;
            }
            std::memcpy(sharedCpu, b.BackingBytes.data(), backingBytes);
            FlushGeometryStorage(shared.Slab, sharedBlock, sharedOff, sharedBlockBytes, backingBytes);
            shared.ByteSize = backingBytes;
            shared.RefCount = 0U;
            sharedIt = mSharedVertexGpu.emplace(b.BackingVersion, shared).first;
            uploadedBytesThisCall += backingBytes;
        }
        bool alreadyReferenced = false;
        for (uint8_t r = 0U; r < entry.SharedVertexBackingCount; ++r) {
            if (entry.SharedVertexBackings[r] == b.BackingVersion) {
                alreadyReferenced = true;
                break;
            }
        }
        if (!alreadyReferenced && entry.SharedVertexBackingCount < entry.SharedVertexBackings.size()) {
            entry.SharedVertexBackings[entry.SharedVertexBackingCount++] = b.BackingVersion;
            ++sharedIt->second.RefCount;
        }
        const DkGpuAddr sliceGpu = sharedIt->second.BaseGpu + b.BackingByteOffset;
        sharedBindingGpu[i] = sliceGpu;
        if (firstSharedGpu == DK_GPU_ADDR_INVALID) {
            firstSharedGpu = sliceGpu;
        }
        hasAnySharedBinding = true;
    }

    // Compute per-draw local payload: when shared vertex backings are used,
    // pack only non-shared vertex streams + the draw's own index buffer.
    std::array<uint32_t, 16> localBindingOffsets{};
    uint64_t localStreamCursor = 0U;
    uint64_t localIndexOffset = 0U;
    uint32_t localPayloadBytes = 0U;
    if (!hasAnySharedBinding) {
        localPayloadBytes = payloadBytes;
        for (size_t i = 0U; i < draw.VertexBindings.size(); ++i) {
            localBindingOffsets[i] = static_cast<uint32_t>(prepared.SourceBindings[i].Offset);
        }
        localIndexOffset = prepared.IndexOffset;
    } else {
        for (size_t i = 0U; i < draw.VertexBindings.size(); ++i) {
            if (sharedBindingGpu[i] != DK_GPU_ADDR_INVALID) {
                continue;
            }
            localStreamCursor = AlignUp(localStreamCursor, kPicaVertexStreamAlignment);
            localBindingOffsets[i] = static_cast<uint32_t>(localStreamCursor);
            localStreamCursor += draw.VertexBindings[i].Bytes.size();
        }
        if (prepared.Indexed) {
            localStreamCursor = AlignUp(localStreamCursor, kPicaVertexStreamAlignment);
            localIndexOffset = localStreamCursor;
            localStreamCursor += static_cast<uint64_t>(prepared.VertexOrIndexCount) * sizeof(uint16_t);
        }
        if (localStreamCursor > 0x7FFFFFFFULL) {
            ReleaseSharedVertexBackings(entry);
            return false;
        }
        localPayloadBytes = static_cast<uint32_t>(localStreamCursor);
    }

    if (localPayloadBytes > 0U) {
        uint8_t* dstBytes = nullptr;
        DkMemBlock targetBlock = nullptr;
        uint32_t targetOffset = 0U;
        uint32_t targetBlockBytes = 0U;
        if (!AllocateGeometryStorage(localPayloadBytes, entry.Slab, entry.DedicatedMemory, entry.DedicatedBytes,
                                     dstBytes, entry.BaseGpu, targetBlock, targetOffset, targetBlockBytes)) {
            ReleaseSharedVertexBackings(entry);
            return false;
        }
        // Single-pass direct copy into CpuCached VRAM (zero intermediate heap
        // staging vector, zero double-copy, NEON-widened 8->16 bit index expand).
        uint64_t writtenEnd = 0U;
        for (size_t i = 0U; i < draw.VertexBindings.size(); ++i) {
            if (sharedBindingGpu[i] != DK_GPU_ADDR_INVALID) {
                continue;
            }
            const uint64_t offset = localBindingOffsets[i];
            const auto& bytes = draw.VertexBindings[i].Bytes;
            if (offset > writtenEnd) {
                std::memset(dstBytes + writtenEnd, 0, static_cast<size_t>(offset - writtenEnd));
            }
            std::memcpy(dstBytes + offset, bytes.data(), bytes.size());
            writtenEnd = offset + bytes.size();
        }
        if (prepared.Indexed) {
            if (localIndexOffset > writtenEnd) {
                std::memset(dstBytes + writtenEnd, 0, static_cast<size_t>(localIndexOffset - writtenEnd));
            }
            if (draw.IndicesAre16Bit) {
                std::memcpy(dstBytes + localIndexOffset, draw.IndexBytes.data(), draw.IndexBytes.size());
            } else {
                auto* dstIndices = reinterpret_cast<uint16_t*>(dstBytes + localIndexOffset);
                const uint8_t* srcIndices = draw.IndexBytes.data();
                const size_t count = draw.IndexBytes.size();
                size_t idx = 0U;
#if defined(__aarch64__) && defined(__ARM_NEON)
                for (; idx + 16U <= count; idx += 16U) {
                    const uint8x16_t v = vld1q_u8(srcIndices + idx);
                    vst1q_u16(dstIndices + idx, vmovl_u8(vget_low_u8(v)));
                    vst1q_u16(dstIndices + idx + 8U, vmovl_high_u8(v));
                }
#endif
                for (; idx < count; ++idx) {
                    dstIndices[idx] = srcIndices[idx];
                }
            }
        }
        FlushGeometryStorage(entry.Slab, targetBlock, targetOffset, targetBlockBytes, localPayloadBytes);
        uploadedBytesThisCall += localPayloadBytes;
        if (prepared.Indexed) {
            entry.IndexBlockBase = entry.BaseGpu - targetOffset;
        }
    } else {
        entry.BaseGpu = firstSharedGpu;
    }
    for (size_t i = 0U; i < draw.VertexBindings.size(); ++i) {
        const uint8_t binding = draw.VertexBindings[i].Binding;
        if (binding < kPicaConstantVertexBinding && sharedBindingGpu[i] == DK_GPU_ADDR_INVALID) {
            entry.Vertices.BindingOffset[binding] = localBindingOffsets[i];
        }
    }
    entry.Vertices.StreamBytes =
        prepared.Indexed ? static_cast<uint32_t>(localIndexOffset) : localPayloadBytes;
    if (prepared.Indexed) {
        entry.IndexOffset = localIndexOffset;
        entry.IndexBytes = prepared.VertexOrIndexCount * sizeof(uint16_t);
    }
    entry.DkBufferCount = FillDkVertexInputState(entry.Vertices, entry.BaseGpu, mConstantGpu, entry.DkAttribs,
                                                 entry.DkBuffers, entry.DkExtents);
    if (hasAnySharedBinding) {
        for (size_t i = 0U; i < draw.VertexBindings.size(); ++i) {
            if (sharedBindingGpu[i] != DK_GPU_ADDR_INVALID) {
                const uint8_t binding = draw.VertexBindings[i].Binding;
                if (binding < entry.DkBufferCount) {
                    entry.DkExtents[binding] = {sharedBindingGpu[i],
                                                static_cast<uint32_t>(draw.VertexBindings[i].Bytes.size())};
                }
            }
        }
    }
    entry.DkLayoutHash = ComputeDkVertexInputLayoutHash(entry.DkAttribs, entry.DkBuffers, entry.DkBufferCount);
    entry.DkLayoutId = InternVertexLayoutId(entry.DkLayoutHash, entry.DkAttribs, entry.DkBuffers, entry.DkBufferCount);

    const auto& stored = mGeometryGpu.emplace(draw.GeometryIdentity, entry).first->second;
    InsertGeometryL1(GeometryL1Index(draw.GeometryIdentity), draw.GeometryIdentity, &stored);
    out.CachedGeometry = &stored;
    out.VertexStream = stored.BaseGpu;
    if (draw.Indexed) {
        out.IndexStream = stored.BaseGpu + stored.IndexOffset;
        out.IndexBlockBase = stored.IndexBlockBase;
        out.IndexBytes = stored.IndexBytes;
        out.IndexIs16Bit = true;
    }
    ++mStats.GeometryPersistentDraws;
    ++mStats.GeometryPersistentUploads;
    mStats.GeometryPersistentUploadBytes += uploadedBytesThisCall;
    mGeometryUploadBytesThisFrame += uploadedBytesThisCall;
    return true;
}

bool PicaResources::Prepare(const GfxNativePicaDrawView& draw, PicaDrawResources& out, std::string* error,
                            const std::array<DkResHandle, 3>* preResolvedTextures, bool geometryCacheEnabled,
                            size_t vertexUsedBytes, size_t fragmentUsedBytes, bool need2dUiClass, bool* is2dUiOut,
                            bool skipFragment, bool useFloatLut, bool compactFragmentUbo,
                            const std::array<bool, 3>* preResolvedTextureOpaque) {
    mHadPicaDrawThisFrame = true;
    const auto fail = [&](const char* why) {
        if (error != nullptr) {
            *error = why;
        }
        return false;
    };
    out.TextureOpaqueAlpha.fill(false);
    out.CachedGeometry = nullptr;
    out.VertexStream = DK_GPU_ADDR_INVALID;
    out.IndexStream = DK_GPU_ADDR_INVALID;
    out.IndexBlockBase = DK_GPU_ADDR_INVALID;
    out.IndexBytes = 0U;
    out.IndexIs16Bit = false;
    out.VertexUniforms = DK_GPU_ADDR_INVALID;
    out.VertexUniformBytes = 0U;
    out.FragmentUniforms = DK_GPU_ADDR_INVALID;
    out.FragmentUniformBytes = 0U;

    const uint64_t geoId = draw.GeometryIdentityAvailable ? draw.GeometryIdentity : 0U;
    const uint64_t geoVer = draw.GeometryIdentityAvailable ? draw.GeometryContentVersion : 0U;
    bool prepassGeoReused = false;
    if (!draw.DepthOnly && draw.VertexUniformBytesFrameStable) {
        if (const auto* reused = mDepthPrepassGeoReuse.Find(
                mFrame, mDepthPrepassGeoEpoch, geometryCacheEnabled, geoId, geoVer,
                draw.VertexBindings, draw.VertexAttributes, draw.Indexed,
                draw.IndicesAre16Bit, draw.IndexBytes);
            reused != nullptr) {
            out.CachedGeometry = static_cast<const PicaCachedGeometry*>(reused->CachedGeometry);
            if (out.CachedGeometry == nullptr) {
                out.Vertices = reused->Vertices;
            }
            out.VertexStream = reused->VertexStream;
            out.IndexStream = reused->IndexStream;
            out.IndexBlockBase = reused->IndexBlockBase;
            out.IndexBytes = reused->IndexBytes;
            out.IndexIs16Bit = reused->IndexIs16Bit;
            if (out.CachedGeometry != nullptr) {
                ++mStats.GeometryPersistentDraws;
            } else {
                ++mStats.GeometryStreamingDraws;
            }
            prepassGeoReused = true;
        }
    }
    const bool fastGeometryHit = prepassGeoReused || (geometryCacheEnabled && TryPrepareCachedGeometryFast(draw, out));
    if (!fastGeometryHit && !PlanPicaVertices(draw.VertexBindings, draw.VertexAttributes, out.Vertices)) {
        return fail(out.Vertices.Error);
    }
    // Textures first: an unsupported one rejects the draw before any upload.
    const bool noFragment = draw.DepthOnly || skipFragment;
    uint8_t multiLevelReplacementMask = 0U;
    std::array<int8_t, 3> samplerLodBiasQuarters{0, 0, 0};
    if (!noFragment) {
        // Classify 2D UI draws whenever UI upscaling or an HD pack is live: pack
        // replacements for UI use opacity-correct filtering (UiTexture).
        const bool is2dUi =
            (need2dUiClass ||
             ((mFrameUiUpscaleActive || mFrameTexturePackActive || mFrameGpuScaleForceActive ||
               mFrameGpuScaleForceLarge2dActive) &&
              !draw.Textures.empty()))
                ? Is2dUiOrArtworkDraw(draw)
                : false;
        const bool allowWorldUpscale =
            !draw.Textures.empty() && IsPicaWorldUpscaleDrawPlan(draw, is2dUi, mFrameWorldUpscaleActive);
        if (is2dUiOut != nullptr) {
            *is2dUiOut = is2dUi;
        }
        uint8_t bumpTextureMask = static_cast<uint8_t>(draw.BumpTextureSlotMask & 0x07U);
        if (bumpTextureMask == 0U) {
            bumpTextureMask = ComputePicaBumpTextureSlotMask(draw.FragmentFeatures);
        }
        const bool isSoftTranslucentVfx =
            !is2dUi && !draw.DepthWriteEnabled && !Renderer3ds::PicaBlendReplacesDestination(draw.Blend);
        const bool isAlphaTestDissolve =
            !is2dUi && draw.AlphaTestEnabled && draw.AlphaCompare != Renderer3ds::PicaCompareFunction::Always;
        out.Textures.fill(dkMakeTextureHandle(kFallbackColorImage, kNearestSampler));
        for (const auto& texture : draw.Textures) {
            if (texture.Slot >= out.Textures.size()) {
                return fail("PICA texture slot is invalid");
            }
            if (preResolvedTextures != nullptr && (*preResolvedTextures)[texture.Slot] != 0U) {
                out.Textures[texture.Slot] = (*preResolvedTextures)[texture.Slot];
                const bool copyOpaque =
                    preResolvedTextureOpaque != nullptr && (*preResolvedTextureOpaque)[texture.Slot];
                out.TextureOpaqueAlpha[texture.Slot] = IsPicaSampledTextureAlphaOpaque(
                    copyOpaque, texture.NativeWrapS, texture.NativeWrapT, texture.BorderColor);
                continue;
            }
            switch (ClassifyPicaTexture(texture)) {
                case PicaTextureUse::Unsupported: return fail("PICA texture type is unsupported");
                case PicaTextureUse::Disabled: break;
                case PicaTextureUse::Shadow2D:
                    ++mStats.ShadowFallbacks;
                    out.Textures[texture.Slot] = dkMakeTextureHandle(kFallbackIntegerImage, kNearestSampler);
                    break;
                case PicaTextureUse::Color: {
                    bool isMultiLevelReplacement = false;
                    int8_t slotLodBiasQuarters = 0;
                    const bool isBumpMap = (bumpTextureMask & static_cast<uint8_t>(1U << texture.Slot)) != 0U;
                    // Skip GPU ScaleForce on provably 0%-weight second-unit
                    // textures (e.g. stereoscopic depth-of-field sheets when
                    // TEV blend weight is 0.0) while still binding cleanly at
                    // 1x so any future draw with non-zero weight upscales.
                    const bool skipZeroWeightScaleForce =
                        !isBumpMap && IsPicaTevTextureUnitProvablyZeroWeight(draw, texture.Slot);
                    struct ScopedDisableUpscale {
                        bool& ScaleForce;
                        bool& ScaleForceLarge2d;
                        bool& UiUpscale;
                        bool PrevScaleForce;
                        bool PrevScaleForceLarge2d;
                        bool PrevUiUpscale;
                        bool Active;
                        ScopedDisableUpscale(bool& sf, bool& sf2d, bool& ui, bool disable) noexcept
                            : ScaleForce(sf),
                              ScaleForceLarge2d(sf2d),
                              UiUpscale(ui),
                              PrevScaleForce(sf),
                              PrevScaleForceLarge2d(sf2d),
                              PrevUiUpscale(ui),
                              Active(disable) {
                            if (Active) {
                                ScaleForce = false;
                                ScaleForceLarge2d = false;
                                UiUpscale = false;
                            }
                        }
                        ~ScopedDisableUpscale() noexcept {
                            if (Active) {
                                ScaleForce = PrevScaleForce;
                                ScaleForceLarge2d = PrevScaleForceLarge2d;
                                UiUpscale = PrevUiUpscale;
                            }
                        }
                    } disableUpscaleGuard(mFrameGpuScaleForceActive, mFrameGpuScaleForceLarge2dActive,
                                          mFrameUiUpscaleActive, skipZeroWeightScaleForce);
                    out.Textures[texture.Slot] = TextureHandle(
                        texture, is2dUi, allowWorldUpscale && !skipZeroWeightScaleForce,
                        &isMultiLevelReplacement, isBumpMap,
                        isSoftTranslucentVfx, isAlphaTestDissolve, &slotLodBiasQuarters,
                        &out.TextureOpaqueAlpha[texture.Slot]);
                    if (isMultiLevelReplacement) {
                        multiLevelReplacementMask |= static_cast<uint8_t>(1U << texture.Slot);
                        samplerLodBiasQuarters[texture.Slot] = slotLodBiasQuarters;
                    }
                    break;
                }
            }
        }
        if (useFloatLut) {
            out.LightingLut = (!draw.LightingLut.Valid() && !draw.FogLut.Valid())
                                  ? dkMakeTextureHandle(kFallbackFloatLutImage, kNearestSampler)
                                  : FloatLutHandle(draw.LightingLut, draw.FogLut);
        } else {
            out.LightingLut = draw.LightingLut.PackedEntries.empty()
                                  ? dkMakeTextureHandle(kFallbackIntegerImage, kNearestSampler)
                                  : LightingLutHandle(draw.LightingLut);
        }
    } else {
        if (is2dUiOut != nullptr) {
            *is2dUiOut = false;
        }
    }

    // Persistent geometry cache first; dynamic/transient draws stream per frame.
    if (!fastGeometryHit && !(geometryCacheEnabled && PrepareCachedGeometry(draw, out))) {
        ++mStats.GeometryStreamingDraws;
        if (out.Vertices.StreamBytes != 0U) {
            const StreamSpan stream = mDevice->Stream(out.Vertices.StreamBytes, kPicaVertexStreamAlignment);
            if (stream.Cpu == nullptr) {
                ++mStats.StreamFailures;
                return fail("deko3d vertex stream memory");
            }
            for (const auto& binding : draw.VertexBindings) {
                std::memcpy(static_cast<uint8_t*>(stream.Cpu) + out.Vertices.BindingOffset[binding.Binding],
                            binding.Bytes.data(), binding.Bytes.size());
            }
            out.VertexStream = stream.Gpu;
            mStats.VertexBytes += out.Vertices.StreamBytes;
            ++mStats.GeometryStreamingUploads;
            mStats.GeometryStreamingUploadBytes += out.Vertices.StreamBytes;
        }
        if (draw.Indexed && !draw.IndexBytes.empty()) {
            const StreamSpan stream = mDevice->Stream(static_cast<uint32_t>(draw.IndexBytes.size()), 4U);
            if (stream.Cpu == nullptr) {
                ++mStats.StreamFailures;
                return fail("deko3d index stream memory");
            }
            std::memcpy(stream.Cpu, draw.IndexBytes.data(), draw.IndexBytes.size());
            out.IndexStream = stream.Gpu;
            out.IndexBlockBase = stream.BlockGpu;
            out.IndexBytes = static_cast<uint32_t>(draw.IndexBytes.size());
            out.IndexIs16Bit = draw.IndicesAre16Bit;
            mStats.IndexBytes += out.IndexBytes;
            mStats.GeometryStreamingUploadBytes += out.IndexBytes;
        }
    }
    if (draw.DepthOnly && draw.VertexUniformBytesFrameStable) {
        PicaDepthPrepassGeoReuseCache::PreparedGeo prepared{};
        if (out.CachedGeometry == nullptr) {
            prepared.Vertices = out.Vertices;
        }
        prepared.VertexStream = out.VertexStream;
        prepared.IndexStream = out.IndexStream;
        prepared.IndexBlockBase = out.IndexBlockBase;
        prepared.IndexBytes = out.IndexBytes;
        prepared.IndexIs16Bit = out.IndexIs16Bit;
        prepared.CachedGeometry = out.CachedGeometry;
        mDepthPrepassGeoReuse.Remember(mFrame, mDepthPrepassGeoEpoch, geometryCacheEnabled, geoId, geoVer,
                                       draw.VertexBindings, draw.VertexAttributes, draw.Indexed,
                                       draw.IndicesAre16Bit, draw.IndexBytes, prepared);
    }

    // Uniform blocks: trim to the prefix each shader stage actually reads
    // (config/gl_uniform_trim, default on) and deduplicate over that prefix.
    const auto prepareVertexUniforms = [&]() -> bool {
        const std::span<const uint8_t> bytes = draw.VertexUniformBytes;
        if (bytes.empty()) {
            return true;
        }
        const size_t send = PicaGlUniformTrim::SendBytes(mUniformTrim, vertexUsedBytes, bytes.size());
        const uint32_t maxBind = PicaUniformBindBytes(bytes.size());
        uint32_t size = std::min<uint32_t>(maxBind, PicaUniformBindBytes(std::max<size_t>(send, 1U)));
        const bool borrowExternalPtr = draw.VertexUniformBytesFrameStable;
        VertexPtrFastEntry* vertexFastEntry = nullptr;
        if (borrowExternalPtr) {
            const uintptr_t ptrKey = reinterpret_cast<uintptr_t>(bytes.data());
            const size_t slot = ((ptrKey >> 6U) ^ (ptrKey >> 15U)) & (kVertexPtrFastSlots - 1U);
            vertexFastEntry = &mVertexPtrFast[slot];
            if (vertexFastEntry->Frame == mFrame && vertexFastEntry->Epoch == mVertexPtrEpoch &&
                vertexFastEntry->Data == bytes.data() && vertexFastEntry->BlockBytes == bytes.size() &&
                vertexFastEntry->SentBytes >= send && vertexFastEntry->BoundSize >= size) [[likely]] {
                out.VertexUniforms = vertexFastEntry->Address;
                out.VertexUniformBytes = vertexFastEntry->BoundSize;
                ++mStats.UniformReuses;
                return true;
            }
        }
        PicaVertexUniform2WayCache<32U>::ProbeWords probes{};
        if (mLastVertexUniforms.HasEntriesForFrame(mFrame)) {
            if (const auto hit = mLastVertexUniforms.Find(mFrame, DK_GPU_ADDR_INVALID, bytes.size(), bytes, send, size,
                                                          borrowExternalPtr ? &probes : nullptr);
                hit.Found) {
                out.VertexUniforms = hit.Address;
                out.VertexUniformBytes = hit.BoundSize;
                if (vertexFastEntry != nullptr) {
                    *vertexFastEntry = {mFrame, mVertexPtrEpoch, bytes.data(), hit.Address,
                                        bytes.size(), static_cast<uint32_t>(send), hit.BoundSize};
                }
                ++mStats.UniformReuses;
                return true;
            }
        }
        // Wave C5: a block without a frame-stable pointer (built in scratch
        // storage) is compared, byte for byte, with the owned copies of the
        // last such blocks streamed this frame.
        if (!borrowExternalPtr) {
            if (const auto hit = mLastStreamedVertexUniforms.Find(mFrame, bytes.size(), bytes, send, size, &probes);
                hit.Found) {
                out.VertexUniforms = hit.Address;
                out.VertexUniformBytes = hit.BoundSize;
                ++mStats.UniformReuses;
                return true;
            }
        }
        const StreamSpan stream = mDevice->Stream(size, kDekoUniformAlignment);
        if (stream.Cpu == nullptr) {
            ++mStats.StreamFailures;
            return false;
        }
        const size_t copy = std::min<size_t>(send, size);
        if (copy != 0U) {
            std::memcpy(stream.Cpu, bytes.data(), copy);
        }
        out.VertexUniforms = stream.Gpu;
        out.VertexUniformBytes = size;
        if (borrowExternalPtr) {
            mLastVertexUniforms.Remember(mFrame, stream.Gpu, size, bytes.size(), bytes, copy,
                                         copy == send ? &probes : nullptr, /*borrowExternalPtr=*/true);
            if (vertexFastEntry != nullptr) {
                *vertexFastEntry = {mFrame, mVertexPtrEpoch, bytes.data(), stream.Gpu,
                                    bytes.size(), static_cast<uint32_t>(copy), size};
            }
        } else if (copy == send) {
            mLastStreamedVertexUniforms.Remember(mFrame, stream.Gpu, size, bytes.size(), bytes, copy, &probes);
        }
        ++mStats.UniformUploads;
        mStats.UniformBytes += copy;
        return true;
    };

    const auto prepareFragmentUniforms = [&]() -> bool {
        const std::span<const uint8_t> rawBytes = draw.FragmentUniformBytes;
        if (rawBytes.empty()) {
            return true;
        }
        const bool alreadyCompact =
            draw.FragmentUniformBytesCompact &&
            rawBytes.size() >= Sm3dl::kPicaPackedFragmentCompactUniformSize;
        const bool useCompact =
            alreadyCompact ||
            (compactFragmentUbo && rawBytes.size() >= Sm3dl::kPicaPackedFragmentLegacyUniformSize);
        const size_t logicalBlockBytes =
            useCompact ? Sm3dl::kPicaPackedFragmentCompactUniformSize : rawBytes.size();
        const size_t send = PicaGlUniformTrim::SendBytes(mUniformTrim, fragmentUsedBytes, logicalBlockBytes);
        const uint32_t maxBind = PicaUniformBindBytes(logicalBlockBytes);
        uint32_t size = std::min<uint32_t>(maxBind, PicaUniformBindBytes(std::max<size_t>(send, 1U)));
        const uint64_t contentGen = draw.FragmentUniformGeneration;
        const uint8_t replMask = static_cast<uint8_t>(multiLevelReplacementMask & 0x07U);
        const uint16_t replLodKey = PackPicaReplacementLodKey(replMask, samplerLodBiasQuarters);
        FragmentGenFastEntry* fastEntry = nullptr;
        if (contentGen != 0U) {
            const size_t fastSlot =
                static_cast<size_t>(contentGen ^
                                    ((static_cast<uint64_t>(replLodKey) | (useCompact ? 4096ULL : 0ULL)) *
                                     0x9e3779b97f4a7c15ULL)) &
                (kFragmentGenFastSlots - 1U);
            fastEntry = &mFragmentGenFast[fastSlot];
            if (fastEntry->Frame == mFrame && fastEntry->Generation == contentGen &&
                fastEntry->ReplacementLodKey == replLodKey && fastEntry->Compact == useCompact &&
                fastEntry->BlockBytes == logicalBlockBytes &&
                fastEntry->SentBytes >= send && fastEntry->BoundSize >= size) [[likely]] {
                out.FragmentUniforms = fastEntry->Address;
                out.FragmentUniformBytes = fastEntry->BoundSize;
                ++mStats.UniformReuses;
                return true;
            }
        }
        std::array<float, 4> clampedLodBias{};
        const size_t sourceLodBiasOffset =
            alreadyCompact ? Sm3dl::kPicaPackedFragmentCompactTextureLodBiasOffset
                           : Sm3dl::kPicaPackedFragmentTextureLodBiasOffset;
        const bool clampFragmentLodBias =
            replMask != 0U &&
            ClampPicaReplacementFragmentLodBias(rawBytes, replMask, clampedLodBias, samplerLodBiasQuarters,
                                                sourceLodBiasOffset);
        std::span<const uint8_t> bytes = rawBytes;
        bool borrowExternalPtr = DrawFragmentUniformBytesFrameStable(draw);
        if (alreadyCompact) {
            const size_t compactBytes =
                std::min<size_t>(rawBytes.size(), Sm3dl::kPicaPackedFragmentCompactUniformSize);
            if (clampFragmentLodBias && send > Sm3dl::kPicaPackedFragmentCompactTextureLodBiasOffset) {
                const size_t copyLen = std::min<size_t>(send, compactBytes);
                std::memcpy(mCompactFragmentUniformScratch.data(), rawBytes.data(), copyLen);
                const size_t lodEnd = std::min<size_t>(
                    copyLen, Sm3dl::kPicaPackedFragmentCompactTextureLodBiasOffset + sizeof(clampedLodBias));
                if (lodEnd > Sm3dl::kPicaPackedFragmentCompactTextureLodBiasOffset) {
                    std::memcpy(mCompactFragmentUniformScratch.data() +
                                    Sm3dl::kPicaPackedFragmentCompactTextureLodBiasOffset,
                                clampedLodBias.data(),
                                lodEnd - Sm3dl::kPicaPackedFragmentCompactTextureLodBiasOffset);
                }
                bytes = std::span<const uint8_t>(mCompactFragmentUniformScratch.data(), copyLen);
                borrowExternalPtr = false;
            } else {
                bytes = rawBytes.subspan(0U, compactBytes);
            }
        } else if (useCompact) {
            static_assert(Sm3dl::kPicaPackedFragmentCompactTextureLodBiasOffset >=
                          Sm3dl::kPicaPackedFragmentCompactPrefixBytes);
            if (send > Sm3dl::kPicaPackedFragmentCompactPrefixBytes) {
                const size_t packed = PackCompactPicaFragmentUniforms(
                    rawBytes, mCompactFragmentUniformScratch.data(), send,
                    clampFragmentLodBias ? &clampedLodBias : nullptr);
                bytes = std::span<const uint8_t>(mCompactFragmentUniformScratch.data(), packed);
                borrowExternalPtr = false;
            } else {
                const size_t prefixBytes = std::min<size_t>(rawBytes.size(), logicalBlockBytes);
                if (clampFragmentLodBias && send > Sm3dl::kPicaPackedFragmentCompactTextureLodBiasOffset &&
                    prefixBytes >= Sm3dl::kPicaPackedFragmentCompactTextureLodBiasOffset + sizeof(clampedLodBias)) {
                    mClampedFragmentUniformScratch.assign(
                        rawBytes.begin(), rawBytes.begin() + static_cast<std::ptrdiff_t>(prefixBytes));
                    std::memcpy(mClampedFragmentUniformScratch.data() +
                                    Sm3dl::kPicaPackedFragmentCompactTextureLodBiasOffset,
                                clampedLodBias.data(), sizeof(clampedLodBias));
                    bytes = std::span<const uint8_t>(mClampedFragmentUniformScratch);
                    borrowExternalPtr = false;
                } else {
                    bytes = rawBytes.subspan(0U, prefixBytes);
                }
            }
        } else if (clampFragmentLodBias) {
            mClampedFragmentUniformScratch.assign(rawBytes.begin(), rawBytes.end());
            std::memcpy(mClampedFragmentUniformScratch.data() + Sm3dl::kPicaPackedFragmentTextureLodBiasOffset,
                        clampedLodBias.data(), sizeof(clampedLodBias));
            bytes = std::span<const uint8_t>(mClampedFragmentUniformScratch);
            borrowExternalPtr = false;
        }
        PicaUniformDedupCache<64U, 2560U, 6144U>::ProbeWords probes{};
        if (const auto hit = mLastFragmentUniforms.Find(mFrame, DK_GPU_ADDR_INVALID, logicalBlockBytes, bytes, send,
                                                        size, /*multiSlot=*/true, /*allowPrefixScan=*/false, &probes);
            hit.Found) {
            out.FragmentUniforms = hit.Address;
            out.FragmentUniformBytes = hit.BoundSize;
            if (fastEntry != nullptr) {
                *fastEntry = {mFrame, contentGen, hit.Address, logicalBlockBytes,
                              static_cast<uint32_t>(send), hit.BoundSize, replLodKey, useCompact};
            }
            ++mStats.UniformReuses;
            return true;
        }
        const StreamSpan stream = mDevice->Stream(size, kDekoUniformAlignment);
        if (stream.Cpu == nullptr) {
            ++mStats.StreamFailures;
            return false;
        }
        const size_t copy = std::min<size_t>(send, std::min<size_t>(size, bytes.size()));
        if (copy != 0U) {
            std::memcpy(stream.Cpu, bytes.data(), copy);
        }
        out.FragmentUniforms = stream.Gpu;
        out.FragmentUniformBytes = size;
        mLastFragmentUniforms.Remember(mFrame, stream.Gpu, size, logicalBlockBytes, bytes, copy, /*multiSlot=*/true,
                                       copy == send ? &probes : nullptr, borrowExternalPtr,
                                       borrowExternalPtr ? draw.FragmentUniformGenerationPtr : nullptr,
                                       borrowExternalPtr ? contentGen : 0U);
        if (fastEntry != nullptr) {
            *fastEntry = {mFrame, contentGen, stream.Gpu, logicalBlockBytes,
                          static_cast<uint32_t>(copy), size, replLodKey, useCompact};
        }
        ++mStats.UniformUploads;
        mStats.UniformBytes += copy;
        return true;
    };

    if (!prepareVertexUniforms() || (!noFragment && !prepareFragmentUniforms())) {
        return fail("deko3d uniform stream memory");
    }
    return true;
}

bool IsPica2dUiOrArtworkDraw(const GfxNativePicaDrawView& draw) noexcept {
    return Is2dUiOrArtworkDraw(draw);
}

} // namespace Fast::Deko3d

namespace Fast {

void Deko3dBeginEarlyTexturePackInit() noexcept {
    if (!Deko3dRendererSelected()) {
        return;
    }
    try {
        std::filesystem::path packDir;
        if (!Deko3d::DetectEarlyTexturePackDir(packDir)) {
            return;
        }
        bool hdTexturesEnabled = true;
        if (Deko3d::ConfigFilePresent("hd_textures")) {
            if (std::ifstream hdCfg(Deko3d::SwitchPath("config/hd_textures")); hdCfg) {
                std::string line;
                if (std::getline(hdCfg, line) && !line.empty() && line[0] == '0') {
                    hdTexturesEnabled = false;
                }
            }
        }
        uint8_t downscaleShift = 0U;
        if (Deko3d::ConfigFilePresent("hd_texture_scale")) {
            if (std::ifstream scaleCfg(Deko3d::SwitchPath("config/hd_texture_scale")); scaleCfg) {
                std::string line;
                if (std::getline(scaleCfg, line)) {
                    downscaleShift = Deko3d::ParseTexturePackDownscaleShift(line);
                }
            }
        } else if (const char* scaleEnv = std::getenv("SM3DL_HD_TEXTURE_SCALE");
                   scaleEnv != nullptr && *scaleEnv != '\0') {
            downscaleShift = Deko3d::ParseTexturePackDownscaleShift(scaleEnv);
        }
        Deko3d::SetTexturePackDownscaleShift(downscaleShift);
        auto& packRuntime = ::Sm3dl::Renderer::AzaharTexturePackRuntime::Instance();
        if (Deko3d::ConfigFilePresent("texture_packs")) {
            if (std::ifstream prefsFile(Deko3d::SwitchPath("config/texture_packs")); prefsFile) {
                const std::string text((std::istreambuf_iterator<char>(prefsFile)), std::istreambuf_iterator<char>());
                packRuntime.SetPackPreferences(::Sm3dl::Renderer::ParseTexturePackPreferences(text));
            }
        }
        ::Sm3dl::Renderer::AzaharTexturePackConfiguration configuration;
        configuration.LoadCustomTextures = true;
        configuration.LoadPackFonts = Deko3d::ReadTexturePackFontsEnabledConfig();
        configuration.GenerateMipmaps = true;
        configuration.CompactFormats = true;
        configuration.DownscaleShift = Deko3d::TexturePackDownscaleShift();
        configuration.MaxWorldDimension = Deko3d::ReadTexturePackWorldMaxDimConfig();
        configuration.LoadDirectory = std::move(packDir);
        configuration.TextureCacheEnabled = Deko3d::ReadTextureCacheEnabledConfig();
        configuration.TextureCacheDirectory = Deko3d::SwitchPath("texcache");
        configuration.TextureCacheMaxBytes = Deko3d::ReadTextureCacheMaxBytesConfig();
        if (hdTexturesEnabled) {
            configuration.PrewarmCachePath = Deko3d::SwitchPath("shadercache/pack_boot_prewarm.txt");
        }
        if (Deko3d::ConfigFilePresent("dump_textures")) {
            if (std::FILE* dump = std::fopen(Deko3d::SwitchPath("config/dump_textures").c_str(), "rb")) {
                const int first = std::fgetc(dump);
                std::fclose(dump);
                if (first != '0') {
                    configuration.DumpTextures = true;
                    configuration.DumpDirectory = Deko3d::SwitchPath("dump/textures");
                }
            }
        }
        packRuntime.Configure(configuration);
    } catch (...) {
    }
}

} // namespace Fast
#endif
