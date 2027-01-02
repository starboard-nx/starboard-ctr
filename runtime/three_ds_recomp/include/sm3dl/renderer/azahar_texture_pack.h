#pragma once

#include "fast/renderer3ds/pica_pbr_material.h"

#include <algorithm>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <memory>
#include <future>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace Sm3dl::Renderer {

inline constexpr uint64_t kSm3dlEuropeanTitleId = 0x0004000000053F00ULL;

enum class AzaharTexturePixelFormat : uint8_t {
    Rgba8 = 0,
    R8Alpha = 1,
    R8Luminance = 2,
    Rg8LuminanceAlpha = 3,
    R8WhiteAlpha = 4,
    Bc1Rgb = 5,
    Bc3Rgba = 6,
    Bc7Rgba = 7,
};

[[nodiscard]] constexpr bool IsBlockCompressedAzaharFormat(AzaharTexturePixelFormat format) noexcept {
    return format == AzaharTexturePixelFormat::Bc1Rgb || format == AzaharTexturePixelFormat::Bc3Rgba ||
           format == AzaharTexturePixelFormat::Bc7Rgba;
}

[[nodiscard]] constexpr uint32_t AzaharFormatBlockBytes(AzaharTexturePixelFormat format) noexcept {
    switch (format) {
        case AzaharTexturePixelFormat::Bc1Rgb: return 8U;
        case AzaharTexturePixelFormat::Bc3Rgba:
        case AzaharTexturePixelFormat::Bc7Rgba: return 16U;
        default: return 0U;
    }
}

struct AzaharSwitchTextureLimits {
    uint32_t MaxDimension = 2048U;
    uint64_t MaxBytes = 16ULL << 20;
    uint64_t UiKeepMaxBytes = 16ULL << 20;
    uint32_t UiKeepScale = 4U;

    bool operator==(const AzaharSwitchTextureLimits&) const = default;
};

inline constexpr uint32_t kAzaharSwitchDefaultWorldMaxDim = 1024U;
inline constexpr uint32_t kAzaharSwitchTexCacheWorldMaxDim = 2048U;
inline constexpr uint32_t kAzaharSwitchDefaultLargeNativeThreshold = 512U;

[[nodiscard]] constexpr uint32_t ParseAzaharTextureMaxDimension(std::string_view text) noexcept {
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
    if (trimmed.empty() || trimmed == "0" || trimmed == "auto") {
        return 0U;
    }
    uint32_t value = 0U;
    for (const char ch : trimmed) {
        if (ch < '0' || ch > '9') {
            return 0U;
        }
        value = value * 10U + static_cast<uint32_t>(ch - '0');
        if (value > 4096U) {
            return 4096U;
        }
    }
    if (value == 0U) {
        return 0U;
    }
    return std::clamp<uint32_t>(value, 256U, 4096U);
}

// Switch 1080p HD texture pack budget policy:
// - 2D UI / fonts / icons and large native panoramas/maps (>= 512px) keep the
//   full 2048px / 16 MiB budget so 2048x2048 HD artwork never halves to 1024px.
// - 3D world textures (< 512px native, typically 32..256px) default to 1024px /
//   4 MiB level-0 when uncompressed (TextureCacheEnabled == false) or in
//   constrained Switch Applet Mode.
// - When TextureCacheEnabled is true (BC7 1 B/px) outside constrained Applet
//   Mode, 3D world textures allow 2048px (4 MiB in BC7, identical GPU footprint
//   to 1024px RGBA8; 16 MiB transient byte cap during first-pass RGBA8 decode).
// - Explicit configuredWorldMaxDim (config/hd_texture_max_dim) overrides the
//   3D world cap (e.g. 2048 for uncapped 4K, 512 for bandwidth-constrained runs).
[[nodiscard]] constexpr AzaharSwitchTextureLimits ResolveSwitchTexturePackLimits(
    bool uiTexture, uint16_t nativeWidth, uint16_t nativeHeight,
    uint32_t configuredWorldMaxDim = 0U,
    bool textureCacheEnabled = false,
    bool constrainedAppletMode = false) noexcept {
    AzaharSwitchTextureLimits limits{};
    if (uiTexture) {
        return limits;
    }
    if (configuredWorldMaxDim == 0U &&
        (nativeWidth >= kAzaharSwitchDefaultLargeNativeThreshold ||
         nativeHeight >= kAzaharSwitchDefaultLargeNativeThreshold ||
         (nativeWidth == 0U && nativeHeight == 0U))) {
        return limits;
    }
    if (configuredWorldMaxDim != 0U && configuredWorldMaxDim <= 1024U &&
        (nativeWidth >= kAzaharSwitchDefaultLargeNativeThreshold ||
         nativeHeight >= kAzaharSwitchDefaultLargeNativeThreshold)) {
        return limits;
    }
    const uint32_t autoWorldDim =
        (textureCacheEnabled && !constrainedAppletMode)
            ? kAzaharSwitchTexCacheWorldMaxDim
            : kAzaharSwitchDefaultWorldMaxDim;
    const uint32_t worldDim = configuredWorldMaxDim != 0U
        ? std::clamp<uint32_t>(configuredWorldMaxDim, 256U, 4096U)
        : autoWorldDim;
    limits.MaxDimension = worldDim;
    if (worldDim <= 512U) {
        limits.MaxBytes = 1ULL << 20;
    } else if (worldDim <= 1024U) {
        limits.MaxBytes = 4ULL << 20;
    } else {
        // Explicit >=2048px world override or BC7 texcache-backed 2048px sheet
        // (4 MiB in BC7) needs 16 MiB transiently during RGBA8 decode so it is
        // not halved back down to 1024x1024 by the post-decode byte cap.
        limits.MaxBytes = 16ULL << 20;
    }
    return limits;
}

inline constexpr uint32_t kAzaharSwitchUiStreamHardMaxDim = 4096U;

// PICA alpha / luminance-alpha formats commonly used for font and UI sheets:
// 5 = LA8, 8 = A8, 9 = LA4, 11 = A4.
[[nodiscard]] constexpr bool IsAlphaAtlasNativeFormat(uint8_t nativeFormat) noexcept {
    return nativeFormat == 5U || nativeFormat == 8U || nativeFormat == 9U || nativeFormat == 11U;
}

// PICA color+alpha formats whose 3D textures may carry material masks or
// translucent alpha channels alongside RGB color:
// 0 = RGBA8, 2 = RGB5A1, 4 = RGBA4, 13 = ETC1A4.
[[nodiscard]] constexpr bool IsColorAlphaNativeFormat(uint8_t nativeFormat) noexcept {
    return nativeFormat == 0U || nativeFormat == 2U || nativeFormat == 4U || nativeFormat == 13U;
}

// Parses config/hd_pack_fonts ("0"/"off"/"false" skips Azahar pack replacement
// for .bcfnt alpha-atlas font formats so Starboard's gutter-clamped native
// contour upscaler handles all fonts while keeping 100% of world/UI pack art;
// absent/empty/"1"/"on"/"true" enables pack fonts, default true).
[[nodiscard]] constexpr bool ParseAzaharPackFontsEnabled(std::string_view text) noexcept {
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
    if (trimmed[0] == '0' || trimmed == "off" || trimmed == "OFF" || trimmed == "Off" ||
        trimmed == "false" || trimmed == "FALSE" || trimmed == "False") {
        return false;
    }
    return true;
}

// Computes the streaming decode dimension ceiling for libpng and post-decode
// dimension capping. For 2D UI / fonts, preserves up to native * UiKeepScale
// (capped at 4096px) BEFORE format compaction so 1024x1024 A4 fonts stay
// 4096x4096 R8Alpha (16 MiB <= UiKeepMaxBytes) instead of being prematurely
// downscaled to 2048x2048 during streaming. Single-channel alpha-atlas font
// sheets (A4/A8/LA4/LA8) also retain up to 4096px whenever their compacted
// 1 B/px budget fits comfortably (<= 16 MiB, e.g. 256x256 -> 4096x4096 R8Alpha
// = 16 MiB). Full-color 4096x4096 RGBA8 UI (64 MiB) or 2 B/px RG8 (32 MiB) is
// then cleanly reduced to 2048x2048 by ShouldDownscaleForSwitchByteCap using
// its actual compacted bytes-per-pixel.
[[nodiscard]] constexpr uint32_t ComputeAzaharStreamMaxDim(
    const AzaharSwitchTextureLimits& limits, bool uiTexture,
    uint16_t nativeWidth, uint16_t nativeHeight, uint8_t nativeFormat = 0U) noexcept {
    if (IsAlphaAtlasNativeFormat(nativeFormat)) {
        const uint64_t capBytes =
            limits.UiKeepMaxBytes > limits.MaxBytes ? limits.UiKeepMaxBytes : limits.MaxBytes;
        if (capBytes >= 4096ULL * 4096ULL) {
            return kAzaharSwitchUiStreamHardMaxDim;
        }
    }
    if (!uiTexture) {
        return limits.MaxDimension;
    }
    const uint32_t nativeMax = std::max<uint32_t>(nativeWidth, nativeHeight);
    const uint32_t scale = std::max<uint32_t>(limits.UiKeepScale, 1U);
    const uint32_t uiTarget = nativeMax <= (kAzaharSwitchUiStreamHardMaxDim / scale)
        ? (nativeMax * scale)
        : kAzaharSwitchUiStreamHardMaxDim;
    return std::min<uint32_t>(kAzaharSwitchUiStreamHardMaxDim,
                              std::max<uint32_t>(limits.MaxDimension, uiTarget));
}

// Evaluates the Switch level-0 byte budget after compact format classification
// using actual GPU pixel size (1 B/px for R8Alpha/R8, 2 B/px for RG8, 4 B/px
// for RGBA8).
[[nodiscard]] constexpr bool ShouldDownscaleForSwitchByteCap(
    uint32_t curW, uint32_t curH, uint32_t bytesPerPixel, bool uiTexture,
    uint32_t minWidth, uint32_t minHeight, const AzaharSwitchTextureLimits& limits) noexcept {
    const uint64_t bytes = static_cast<uint64_t>(curW) * static_cast<uint64_t>(curH) * bytesPerPixel;
    if (bytes <= limits.MaxBytes) {
        return false;
    }
    if (uiTexture && bytes <= limits.UiKeepMaxBytes &&
        ((curW >> 1U) < minWidth * limits.UiKeepScale ||
         (curH >> 1U) < minHeight * limits.UiKeepScale)) {
        return false;
    }
    return true;
}

struct AzaharTexturePackConfiguration {
    bool DumpTextures = false;
    bool LoadCustomTextures = false;
    bool LoadPackFonts = true;
    bool GenerateMipmaps = false;
    bool CompactFormats = false;
    uint8_t DownscaleShift = 0U; // 0 = Full, 1 = Half, 2 = Quarter
    uint32_t MaxWorldDimension = 0U; // 0 = platform auto (1024px for <512px 3D world textures on Switch)
    uint64_t TitleId = kSm3dlEuropeanTitleId;
    std::filesystem::path UserDirectory;
    std::filesystem::path LoadDirectory;
    // Optional extra discovery roots scanned alongside LoadDirectory (e.g.
    // code-patch-scoped companion texture packs when a code patch is active).
    std::vector<std::filesystem::path> ExtraLoadDirectories;
    std::filesystem::path DumpDirectory;
    // Optional path for persisting hashes observed while PreferSyncUiPackDecode()
    // is active so subsequent boots pre-decode intro/title/menu textures in the
    // background as soon as the pack index is ready.
    std::filesystem::path PrewarmCachePath;
    // Automatic persistent hardware-compressed texture cache (texcache/*.sbt).
    bool TextureCacheEnabled = false;
#if defined(__SWITCH__)
    bool TextureCacheIdleConvert = true;
#else
    bool TextureCacheIdleConvert = false;
#endif
    std::filesystem::path TextureCacheDirectory;
    uint64_t TextureCacheMaxBytes = 1024ULL << 20;
    // Defer startup texcache preclean and background .sbt writes until
    // NotifyBootPreparationDone() so cold boot avoids microSD contention.
    // Default false preserves eager host-test and desktop behavior.
    bool DeferTexCachePrecleanUntilBootDone = false;

    bool operator==(const AzaharTexturePackConfiguration&) const = default;
};

struct AzaharTextureRequest {
    uint16_t Width = 0;
    uint16_t Height = 0;
    uint8_t NativeFormat = 0;
    uint32_t MipLevel = 0;
    std::span<const uint8_t> NativeBytes;
    std::span<const uint8_t> NativeRgba8;
    // AzaharTextureReplacement::SourceId of the replacement the caller still
    // shows for this texture (0 = none). When the packs now choose that same
    // source, ResolveOrQueue answers Unchanged and decodes nothing.
    uint64_t LoadedSourceId = 0;
    // Place newly queued loads ahead of background 3D textures (used for 2D UI).
    bool PrioritizeFront = false;
    // The texture is sampled by a 2D UI / artwork draw, where alpha is always
    // opacity: the replacement is downscaled with alpha-weighted filtering,
    // its fully transparent texels take the colour of their visible
    // neighbours (no bilinear fringes), and large atlases keep at least 4x
    // the native resolution (up to 16 MiB) on Switch.
    bool UiTexture = false;
    // Optional bounded wait (ms) for a newly queued or pending decode to finish
    // on the worker thread (used only on non-gameplay title/menu screens).
    uint32_t SyncWaitMs = 0;
    // When true, only block for SyncWaitMs if the resolved texture hash is in
    // the boot-prewarm set (seeds or loaded manifest); all other textures
    // return immediately while keeping PrioritizeFront ordering.
    bool SyncWaitBootPrewarmOnly = false;
    // Also look the legacy hash (needs NativeRgba8 for formats >= 5) up in
    // use_new_hash packs. Some third-party 4K packs hold files
    // named by the legacy hash next to modern ones although their pack.json
    // says use_new_hash; the caller sets this only after a modern-hash miss.
    bool LegacyHashFallback = false;
    // Opt-in for ResolveOverlayRgba8: when true on a small non-alpha 2D UI
    // texture (native <= kAzaharOverlayCacheMaxNativeDim), also cache the
    // decoded replacement in the runtime's renderer cache (within bounded byte
    // limits) so the first live GPU draw resolves synchronously with zero
    // disk I/O or native-to-HD pop-in.
    bool CacheForRenderer = false;
};

struct AzaharTextureReplacement {
    uint32_t Width = 0;
    uint32_t Height = 0;
    uint64_t NativeHash = 0;
    uint64_t PixelContentHash = 0;
    uint64_t Generation = 0;
    bool UseNewHash = true;
    // True when an alpha/LA atlas was boot-prewarmed before guest VRAM bytes
    // were available, so the first live Resolve() applies missing-glyph patching.
    bool PendingAlphaGlyphPatch = false;
    // True when a 3D color+alpha replacement was prewarmed without native guest
    // bytes and contained near-black zero-alpha pixels that require
    // premultiplied-alpha RGB inspection/repair on first live bind.
    bool PendingNativeAlphaRgbRepair = false;
    bool GenerateMipmaps = false;
    bool CompactFormats = false;
    // Decoded with the 2D UI policy (see AzaharTextureRequest::UiTexture).
    bool UiTexture = false;
    // True when TextureColorTransformHooks::TransformRgba8 (and downstream
    // mipmap generation) was already applied off-thread by the decode worker
    // at ColorTransformRevision, so backends upload directly with zero stall.
    bool ColorTransformApplied = false;
    uint64_t ColorTransformRevision = 0U;
    // True ONLY when every texel across every uploaded mip level is provably
    // opaque (alpha == 255): e.g. BC1 RGB, R8Luminance (swizzled A=1), or an
    // RGBA8 replacement scanned clean off-thread on the decode worker.
    bool OpaqueAlpha = false;
    AzaharTexturePixelFormat Format = AzaharTexturePixelFormat::Rgba8;
    std::shared_ptr<const std::vector<uint8_t>> Rgba8;
    // Optional pre-generated mip levels 1..N-1 (level 0 is Rgba8).
    std::shared_ptr<const std::vector<std::vector<uint8_t>>> ExtraMipsRgba8;
    // Compact 1-bpp / 2-bpp storage populated when CompactFormats is enabled
    // and pixels are pure-alpha or greyscale (Format != Rgba8).
    std::shared_ptr<const std::vector<uint8_t>> CompactPixels;
    std::shared_ptr<const std::vector<std::vector<uint8_t>>> CompactExtraMips;
    std::filesystem::path SourcePath;
    // Identity of what was decoded: the file, how it was read (flip, hash
    // mode) and how it was processed (mipmaps, compact formats, downscale),
    // within one scan of the pack folder. Never 0 for a pack texture.
    uint64_t SourceId = 0;

    [[nodiscard]] constexpr bool IsBlockCompressed() const noexcept {
        return IsBlockCompressedAzaharFormat(Format);
    }

    [[nodiscard]] constexpr uint32_t BlockBytes() const noexcept {
        return AzaharFormatBlockBytes(Format);
    }

    [[nodiscard]] constexpr uint32_t BytesPerPixel() const noexcept {
        switch (Format) {
            case AzaharTexturePixelFormat::R8Alpha:
            case AzaharTexturePixelFormat::R8Luminance:
            case AzaharTexturePixelFormat::R8WhiteAlpha: return 1U;
            case AzaharTexturePixelFormat::Rg8LuminanceAlpha: return 2U;
            case AzaharTexturePixelFormat::Bc1Rgb:
            case AzaharTexturePixelFormat::Bc3Rgba:
            case AzaharTexturePixelFormat::Bc7Rgba: return 0U;
            case AzaharTexturePixelFormat::Rgba8: break;
        }
        return 4U;
    }

    [[nodiscard]] constexpr uint64_t ExpectedLevelBytes(uint32_t w, uint32_t h) const noexcept {
        if (w == 0U || h == 0U) {
            return 0U;
        }
        if (IsBlockCompressed()) {
            const uint64_t blkW = (static_cast<uint64_t>(w) + 3ULL) / 4ULL;
            const uint64_t blkH = (static_cast<uint64_t>(h) + 3ULL) / 4ULL;
            return blkW * blkH * static_cast<uint64_t>(BlockBytes());
        }
        return static_cast<uint64_t>(w) * static_cast<uint64_t>(h) * static_cast<uint64_t>(BytesPerPixel());
    }

    [[nodiscard]] std::span<const uint8_t> BasePixelSpan() const noexcept {
        const auto& pixels = Format == AzaharTexturePixelFormat::Rgba8 ? Rgba8 : CompactPixels;
        if (pixels == nullptr) {
            return {};
        }
        return std::span<const uint8_t>(*pixels);
    }

    [[nodiscard]] const std::vector<std::vector<uint8_t>>* ExtraMipsPtr() const noexcept {
        const auto& mips = Format == AzaharTexturePixelFormat::Rgba8 ? ExtraMipsRgba8 : CompactExtraMips;
        return mips.get();
    }

    [[nodiscard]] uint32_t MipLevelCount() const noexcept {
        const auto* mips = ExtraMipsPtr();
        return 1U + (mips != nullptr ? static_cast<uint32_t>(mips->size()) : 0U);
    }
};

struct AzaharDiscoveredTexturePack {
    std::string Id;
    std::string DisplayName;
    std::string Author;
    std::string Version;
    size_t TextureCount = 0;
    bool UseNewHash = true;
    bool Enabled = true;

    bool operator==(const AzaharDiscoveredTexturePack&) const = default;
};

struct AzaharTexturePackPreference {
    std::string Id;
    bool Enabled = true;

    bool operator==(const AzaharTexturePackPreference&) const = default;
};

// Selection made by the first line of config/texture_pack (surrounding
// blanks ignored): "0..." disables packs; an empty line or "1" loads every
// pack under <root>/textures; an absolute path ("sdmc:/...", "/...") is used
// as is. Anything else is a pack folder name or a path relative to the title
// root: <root>/textures/<value> is tried first, then <root>/<value>; when
// neither is a directory the whole <root>/textures folder is loaded instead of
// a path relative to the process working directory (which silently loads
// nothing). `isDirectory` is injected so the rule stays host-testable.
struct TexturePackDirSetting {
    bool Enabled = false;
    std::filesystem::path Directory;
};
template <typename IsDirectory>
[[nodiscard]] TexturePackDirSetting ResolveTexturePackDirSetting(std::string_view firstLine,
                                                                 std::string_view switchRoot,
                                                                 IsDirectory&& isDirectory) {
    while (!firstLine.empty() && (firstLine.back() == '\r' || firstLine.back() == '\n' ||
                                  firstLine.back() == ' ' || firstLine.back() == '\t')) {
        firstLine.remove_suffix(1U);
    }
    while (!firstLine.empty() && (firstLine.front() == ' ' || firstLine.front() == '\t')) {
        firstLine.remove_prefix(1U);
    }
    TexturePackDirSetting out;
    if (!firstLine.empty() && firstLine.front() == '0') {
        return out;
    }
    std::string root(switchRoot);
    while (!root.empty() && root.back() == '/') {
        root.pop_back();
    }
    const std::filesystem::path texturesRoot(root + "/textures");
    out.Enabled = true;
    if (firstLine.empty() || firstLine == "1") {
        out.Directory = texturesRoot;
        return out;
    }
    if (firstLine.front() == '/' || firstLine.starts_with("sdmc:")) {
        out.Directory = std::filesystem::path(std::string(firstLine));
        return out;
    }
    std::string_view rel = firstLine;
    while (rel.starts_with("./")) {
        rel.remove_prefix(2U);
    }
    if (rel.starts_with("textures/")) {
        rel.remove_prefix(9U);
    }
    while (!rel.empty() && rel.back() == '/') {
        rel.remove_suffix(1U);
    }
    if (rel.empty() || rel == "textures") {
        out.Directory = texturesRoot;
        return out;
    }
    const std::filesystem::path inTextures = texturesRoot / std::string(rel);
    if (isDirectory(inTextures)) {
        out.Directory = inTextures;
        return out;
    }
    const std::filesystem::path inRoot = std::filesystem::path(root) / std::string(rel);
    if (isDirectory(inRoot)) {
        out.Directory = inRoot;
        return out;
    }
    out.Directory = texturesRoot;
    return out;
}

// Parses/serializes config/texture_packs (one entry per line, highest priority
// first: "+id" or "id" = enabled, "-id" = disabled).
[[nodiscard]] std::vector<AzaharTexturePackPreference>
ParseTexturePackPreferences(std::string_view text);
[[nodiscard]] std::string
SerializeTexturePackPreferences(std::span<const AzaharTexturePackPreference> preferences);

enum class AzaharTextureResolveState : uint8_t {
    Disabled = 0,
    Missing,
    Pending,
    Ready,
    Failed,
    // The request named the source it already shows (LoadedSourceId) and the
    // packs still choose it: the caller keeps its image.
    Unchanged,
};

struct AzaharTextureResolveResult {
    AzaharTextureResolveState State = AzaharTextureResolveState::Disabled;
    uint64_t NativeHash = 0;
    std::shared_ptr<const AzaharTextureReplacement> Replacement;
    bool NativeHashAvailable = false;
    bool UseNewHash = true;
    // True when State == Ready returns an already-decoded HD replacement while
    // a higher-quality upgrade (e.g. UiTexture=false -> true) is still decoding
    // in the background, so callers keep showing HD and hot-swap on completion.
    bool UpgradePending = false;
};

struct AzaharMaterialIdentity {
    uint64_t TitleId = 0;
    uint64_t NativeHash = 0;
    bool UseNewHash = true;

    bool operator==(const AzaharMaterialIdentity&) const = default;
};

struct AzaharPbrMaterial {
    AzaharMaterialIdentity Identity;
    uint64_t Generation = 0;
    Fast::Renderer3ds::PicaPbrMaterialParameters Parameters;
    std::array<std::shared_ptr<const AzaharTextureReplacement>, Fast::Renderer3ds::kPicaPbrTextureCount> Textures;
    std::shared_ptr<const AzaharTextureReplacement> ColorReplacement;
};
struct IndexedAzaharPbrMaterial {
    Fast::Renderer3ds::PicaPbrMaterialParameters Parameters;
    std::array<std::filesystem::path, Fast::Renderer3ds::kPicaPbrTextureCount> Textures;
    std::filesystem::path ConfigurationPath;
    std::filesystem::path BaseColorTexture;
    std::string Error;
};

struct AzaharMaterialCatalogEntry {
    uint64_t NativeHash = 0;
    IndexedAzaharPbrMaterial Definition;
};

struct AzaharImageLoadResult {
    std::shared_ptr<const AzaharTextureReplacement> Image;
    std::string Error;
};

struct AzaharMaterialParameterPreview {
    uint64_t NativeHash = 0;
    Fast::Renderer3ds::PicaPbrMaterialParameters Parameters;
    bool operator==(const AzaharMaterialParameterPreview&) const = default;
};

struct AzaharMaterialResolveResult {
    AzaharTextureResolveState State = AzaharTextureResolveState::Disabled;
    std::shared_ptr<const AzaharPbrMaterial> Material;
    std::optional<Fast::Renderer3ds::PicaPbrMaterialParameters> Preview;
};

struct AzaharTexturePackStatus {
    bool DumpTextures = false;
    bool LoadCustomTextures = false;
    bool PackConfigurationFound = false;
    bool PackUsesNewHash = true;
    uint64_t Generation = 1;
    size_t IndexedTextures = 0;
    size_t LoadedTextures = 0;
    size_t DumpedTextures = 0;
    size_t PendingDumps = 0;
    size_t PendingLoads = 0;
    size_t FailedLoads = 0;
    size_t UnsupportedTextureFiles = 0;
    bool IndexPending = false;
    // Index rebuilds that merged the previous walk of the load directory
    // (a change of pack order or of enabled packs) instead of walking it.
    size_t IndexScanReuses = 0;
    // Index rebuilds that loaded a validated pack_index.v1.cache snapshot
    // from disk instead of parsing pack.json / materials / texture filenames.
    size_t DiskIndexCacheHits = 0;
    size_t TexCacheHits = 0;
    size_t TexCacheEncoded = 0;
    size_t IndexedMaterials = 0;
    size_t LoadedMaterials = 0;
    size_t FailedMaterials = 0;
    std::filesystem::path LoadDirectory;
    std::filesystem::path DumpDirectory;
    std::string LastError;
};

// Azahar's modern custom-texture identity is CityHash64 over the untouched
// native PICA upload bytes.
[[nodiscard]] uint64_t AzaharCityHash64(std::span<const uint8_t> bytes) noexcept;

// Computes either Azahar's modern native-byte hash or its legacy detiled hash.
[[nodiscard]] uint64_t ComputeAzaharTextureHash(const AzaharTextureRequest& request, bool useNewHash,
                                                std::string* error = nullptr);

[[nodiscard]] std::string MakeAzaharTextureFilename(uint16_t width, uint16_t height, uint64_t hash,
                                                    uint8_t nativeFormat, uint32_t mipLevel);

struct AzaharTextureHashAlias {
    uint64_t SourceHash = 0;
    uint64_t CanonicalHash = 0;
};

struct AzaharBootPrewarmSeed {
    uint64_t Hash = 0;
    bool UseNewHash = true;
    uint16_t Width = 0;
    uint16_t Height = 0;
    uint8_t NativeFormat = 0xFFU;
    bool UiTexture = false;
    bool Blocking = true;
};

// Uses the same lossless PNG encoder as native texture dumps.
void WriteAzaharTexturePng(const std::filesystem::path& path, uint32_t width,
                          uint32_t height, std::span<const uint8_t> rgba8);

// Halves an RGBA8, R8, or RG8 image using a rounded 2x2 box filter.
// Output dimensions are max(1, srcW >> 1) by max(1, srcH >> 1).
void DownscaleRgba8Half(const uint8_t* src, uint32_t srcW, uint32_t srcH, uint8_t* dst) noexcept;
// Halves an RGBA8 image using a crisp separable 4-tap [-1, 9, 9, -1] / 16
// Catmull-Rom/Lanczos-like filter with safe [0, 255] clamping and
// premultiplied-alpha handling so world Mip 1/2 retain crisp detail without
// edge halos on semi-transparent borders.
void DownscaleRgba8HalfCrisp(const uint8_t* src, uint32_t srcW, uint32_t srcH, uint8_t* dst) noexcept;
void DownscaleR8Half(const uint8_t* src, uint32_t srcW, uint32_t srcH, uint8_t* dst) noexcept;
void DownscaleRg8Half(const uint8_t* src, uint32_t srcW, uint32_t srcH, uint8_t* dst) noexcept;
// Alpha-weighted (premultiplied-correct) variants for textures whose alpha is
// opacity: colour = sum(c * a) / sum(a), alpha = rounded mean; a fully
// transparent block keeps the plain mean of its colours. Blocks of uniform
// alpha give exactly the plain box filter result.
void DownscaleRgba8HalfAlphaWeighted(const uint8_t* src, uint32_t srcW, uint32_t srcH, uint8_t* dst) noexcept;
void DownscaleRg8HalfAlphaWeighted(const uint8_t* src, uint32_t srcW, uint32_t srcH, uint8_t* dst) noexcept;
// Gives fully transparent texels next to visible ones (up to `passes` texels
// away) the alpha-weighted mean colour of their visible / already filled
// 8-neighbours, so bilinear filtering and mip levels never pull the arbitrary
// colour of invisible texels into the edges of UI art. Alpha is unchanged.
// Returns true when any texel changed.
bool BleedTransparentRgba8(uint8_t* rgba8, uint32_t width, uint32_t height, uint32_t passes = 2U);
// Repairs premultiplied-alpha RGB wiping (A == 0 zeroed to black and low-alpha
// quantization spikes) in 3D color+alpha HD replacements using the native PICA
// base texture's RGB while preserving HD alpha verbatim and leaving A >= 96
// high-resolution detail untouched. Operates in native top-down row layout.
[[nodiscard]] bool RepairPremultipliedAlphaRgb(
    uint8_t* hdRgba, uint32_t hdW, uint32_t hdH,
    uint8_t nativeFormat, uint16_t nativeW, uint16_t nativeH,
    std::span<const uint8_t> nativeBytes) noexcept;

// Classifies an RGBA8 buffer for lossless compact GPU storage (early-exits on
// the first coloured pixel).
[[nodiscard]] AzaharTexturePixelFormat ClassifyRgba8CompactFormat(
    std::span<const uint8_t> rgba8, bool alphaOnlyNative = false) noexcept;
void CompactRgba8ToFormat(std::span<const uint8_t> rgba8, AzaharTexturePixelFormat format,
                          std::vector<uint8_t>& out);

[[nodiscard]] constexpr int ResolveSwitchTexturePackWorkerPriority(bool highPriorityDecode) noexcept {
    // Horizon OS does not time-slice below 0x3B. Render runs at 0x2C,
    // PicaFrontend at 0x2D, and PicaPlan / StepPrePrepare at 0x2E, so
    // texture-pack workers must stay strictly below 0x2E (>= 0x32). Boost to
    // 0x32 during boot prewarm, scene transitions, preferSyncPack UI screens,
    // and visible on-demand loads so workers never starve behind background CPU
    // tasks; drop to time-sliced 0x3B when idle or running proactive prewarm.
    return highPriorityDecode ? 0x32 : 0x3B;
}

// Priority for the 3rd auxiliary decode worker on Switch (Core 1|2 only), which
// overlaps microSD read stalls with zlib PNG decoding during boot prewarm,
// black-curtain transition drains, or live foreground demand backlogs (>= 3
// pending demand loads) without starving gameplay rendering (0x2C..0x2E).
inline constexpr uint32_t kSwitchDemandAssistBacklogThreshold = 3U;

[[nodiscard]] constexpr bool ShouldActivateSwitchTransitionDecodeAssist(
    bool curtainDrain, bool sceneTransitionUploadBoost, bool bootBlockingActive,
    uint32_t pendingDemandLoads) noexcept {
    return curtainDrain || sceneTransitionUploadBoost || bootBlockingActive ||
           pendingDemandLoads >= kSwitchDemandAssistBacklogThreshold;
}

[[nodiscard]] constexpr int ResolveSwitchTransitionDecodeWorkerPriority(bool drainActive) noexcept {
    return drainActive ? 0x34 : 0x3B;
}

#if defined(__SWITCH__)
inline constexpr uint64_t kAzaharProactivePrewarmBudgetBytes = 48ULL << 20;
inline constexpr uint64_t kAzaharBackgroundPrewarmBudgetBytes = 48ULL << 20;
#else
inline constexpr uint64_t kAzaharProactivePrewarmBudgetBytes = 64ULL << 20;
inline constexpr uint64_t kAzaharBackgroundPrewarmBudgetBytes = 64ULL << 20;
#endif
inline constexpr uint16_t kAzaharProactiveSmallMaxDimension = 512U;
inline constexpr uint16_t kAzaharOverlayCacheMaxNativeDim = 128U;
// Transient CPU cache limits for small overlay-decoded 2D UI icons: each entry
// is freed immediately via RetireReplacement() on its first GPU upload, so
// sizing for 1024x1024 single icons (8 MiB) and full 50-65 icon atlases (64 MiB)
// eliminates late-table icon eviction without inflating steady-state RAM.
inline constexpr uint64_t kAzaharOverlayCacheMaxSingleBytes = 8ULL << 20;
inline constexpr uint64_t kAzaharOverlayCacheBudgetBytes = 64ULL << 20;

// Matches HD texture pack paths belonging to UI/HUD/menu/font/icon/title/file
// folders or filenames (word-boundary aware so world names like "fluid" or
// "fruit" are not misclassified). Used to prioritize proactive background
// predecoding so File Select, menus, and HUD icons resolve in 0 ms without
// live-frame stalls or native-before-HD pop-in.
[[nodiscard]] bool IsProactiveUiTexturePath(std::string_view genericPath) noexcept;

struct AzaharTexCacheQueueStatsForTest {
    size_t InRamJobs = 0;
    size_t InRamHighPriorityJobs = 0;
    uint64_t InRamQueuedBytes = 0;
    size_t SpilloverJobs = 0;
    size_t SpilloverDemotions = 0;
    size_t SpilloverRehydrations = 0;
};

class AzaharTexturePackRuntime final {
  public:
    AzaharTexturePackRuntime();
    ~AzaharTexturePackRuntime();

    AzaharTexturePackRuntime(const AzaharTexturePackRuntime&) = delete;
    AzaharTexturePackRuntime& operator=(const AzaharTexturePackRuntime&) = delete;

    static AzaharTexturePackRuntime& Instance();

    // Indexing and decoding run on the pack worker. Reload retains valid
    // resources until replacements are ready; generation changes are atomic.
    void Configure(AzaharTexturePackConfiguration configuration);
    void Reload();
    // Live resolution scale change (0 = Full, 1 = Half, 2 = Quarter) without
    // rescanning the pack directory; bumps generation and clears decoded caches.
    void SetDownscaleShift(uint8_t shift);
    [[nodiscard]] uint8_t DownscaleShift() const;
    // Live toggle for the persistent hardware-compressed texture cache (texcache/).
    void SetTextureCacheEnabled(bool enabled);
    [[nodiscard]] bool TextureCacheEnabled() const;
    // Live toggle for config/hd_pack_fonts (true = use HD pack alpha-atlas font
    // replacements; false = skip pack lookup for IsAlphaAtlasNativeFormat so
    // Starboard's native contour upscaler handles fonts while world/UI packs stay active).
    void SetLoadPackFonts(bool enabled);
    [[nodiscard]] bool LoadPackFonts() const;
    // Hints that non-gameplay title/menu screens are active so 2D UI pack
    // textures may wait briefly for first-frame HD readiness.
    void SetPreferSyncUiPackDecode(bool enabled) noexcept;
    [[nodiscard]] bool PreferSyncUiPackDecode() const noexcept;
    // Hints that a scene/room transition (fade, RomFS load burst, stage change)
    // is active so newly loaded 3D and UI pack textures drain rapidly without
    // polluting pack_boot_prewarm.txt. allowBlockingWait is true only while the
    // screen is hidden behind an opaque fade or loading phase; allowUploadBoost
    // expands per-frame GPU upload budgets strictly during hidden transitions
    // (UpperFadeActive / LoadingPhase / curtain drain) rather than live visible
    // seamless area crossings.
    void SetSceneTransitionSync(bool enabled, bool allowBlockingWait = false,
                                bool allowUploadBoost = false) noexcept;
    [[nodiscard]] bool SceneTransitionSync() const noexcept;
    [[nodiscard]] bool SceneTransitionBlockingWait() const noexcept;
    [[nodiscard]] bool SceneTransitionUploadBoost() const noexcept;
    // Hints that the presentation black-curtain drain is actively holding the
    // reveal so the GPU upload budget expands to 8 ms/frame and the 3rd
    // auxiliary Switch decode worker assists on-demand loads.
    void SetTransitionCurtainDrainActive(bool active) noexcept;
    [[nodiscard]] bool TransitionCurtainDrainActive() const noexcept;
    // Releases deferred texcache preclean and background .sbt encoding once
    // cold-boot preparation finishes. Safe to call multiple times.
    void NotifyBootPreparationDone() noexcept;
    // Sets preferred priority order (highest priority first) and per-pack
    // enabled/disabled flags by pack ID (as returned by DiscoveredPacks()).
    // Unlisted packs default to enabled and follow alphabetically.
    // Triggers a live index rebuild when already configured.
    void SetPackPreferences(std::vector<AzaharTexturePackPreference> preferences);
    // Sets optional runtime-scoped extra discovery roots (merged with
    // AzaharTexturePackConfiguration::ExtraLoadDirectories, deduplicated) so
    // code-patch-scoped companion texture packs appear only when active.
    void SetAdditionalLoadDirectories(std::vector<std::filesystem::path> directories);
    [[nodiscard]] std::vector<std::filesystem::path> AdditionalLoadDirectories() const;
    [[nodiscard]] std::vector<AzaharDiscoveredTexturePack> DiscoveredPacks() const;
    // Registers optional alternate -> canonical 64-bit texture hash aliases.
    // Exact pack entries always take precedence over aliases; dumps stay unaliased.
    void SetHashAliases(std::span<const AzaharTextureHashAlias> aliases);
    [[nodiscard]] uint64_t ResolveHashAlias(uint64_t hash) const noexcept;
    // Registers built-in title-specific boot/intro/title/menu texture hashes
    // to prewarm in parallel as soon as the pack index is ready (even on the
    // very first launch before a persisted prewarm manifest exists).
    void SetBootPrewarmSeeds(std::span<const AzaharBootPrewarmSeed> seeds);
    // Returns true when `hash` belongs to the active boot-prewarm set
    // (built-in seeds or the loaded prewarm manifest).
    [[nodiscard]] bool IsBootPrewarmHash(uint64_t hash) const noexcept;
    // Returns true while an active texture pack is indexing or decoding its
    // critical blocking boot prewarm batch (title seeds and UI textures),
    // reporting progress via outDone / outTotal. Non-UI 3D prewarm entries
    // continue decoding asynchronously in the background without blocking boot.
    [[nodiscard]] bool BootPrewarmProgress(uint32_t& outDone, uint32_t& outTotal) const noexcept;
    // Collects up to `maxCount` already-decoded boot-prewarm replacements in
    // `expectedGeneration` (excluding entries awaiting native alpha-glyph
    // patching) so GPU backends can pre-upload them across idle early boot
    // frames without blocking or touching disk.
    void CollectReadyBootPrewarmReplacements(
        uint64_t expectedGeneration,
        std::vector<std::shared_ptr<const AzaharTextureReplacement>>& out,
        size_t maxCount = 64U) const;
    // Collects up to `maxCount` already-decoded replacements in
    // `expectedGeneration` prioritized strictly as:
    //   1) active destination scene-prewarm hashes (current epoch),
    //   2) built-in boot-prewarm seeds,
    //   3) persisted boot-prewarm manifest entries
    // (falling back to the full cache only when all three lists are empty),
    // excluding entries awaiting native alpha-glyph patching or alpha-RGB
    // repair, so GPU backends pre-upload active scene textures during blackouts
    // without wasting VRAM or curtain frames on stale scenes.
    void CollectReadyPrewarmReplacements(
        uint64_t expectedGeneration,
        std::vector<std::shared_ptr<const AzaharTextureReplacement>>& out,
        size_t maxCount = 128U) const;
    // Advances the active scene-prewarm epoch, clears the previous scene's
    // prewarm hash set, and immediately prunes any unstarted queued
    // scene-prewarm decode jobs from older epochs without cancelling live
    // demand loads. Returns the new monotonically increasing epoch (> 0).
    [[nodiscard]] uint64_t AdvanceScenePrewarmEpoch() noexcept;
    // Lock-free query of the active scene-prewarm epoch (0 before first advance).
    [[nodiscard]] uint64_t CurrentScenePrewarmEpoch() const noexcept;
    // Lock-free monotonic revision bumped whenever a texture belonging to the
    // current scene-prewarm epoch becomes ready in the CPU replacement cache,
    // enabling O(1) zero-lock short-circuiting of live VRAM pre-upload trickles.
    [[nodiscard]] uint64_t CurrentScenePrewarmReadyRevision() const noexcept;
    // Returns true when `hash` belongs to the active scene-prewarm epoch's
    // hash set recorded via PrewarmSceneTextureByHash().
    [[nodiscard]] bool IsCurrentScenePrewarmHash(uint64_t hash) const noexcept;

    [[nodiscard]] std::shared_ptr<const AzaharTextureReplacement>
    ResolveAndMaybeDump(const AzaharTextureRequest& request);
    // Synchronous RGBA8 lookup for title-overlay icons and UI atlases: resolves
    // directly from the active pack index without queueing worker loads or
    // compacting formats. When request.CacheForRenderer is set on a small
    // non-alpha 2D UI icon, the decoded entry is also cached for ResolveOrQueue
    // within kAzaharOverlayCacheBudgetBytes. Returns nullptr when packs are
    // disabled, indexing, or have no replacement for this texture.
    [[nodiscard]] std::shared_ptr<const AzaharTextureReplacement>
    ResolveOverlayRgba8(const AzaharTextureRequest& request);
    // The renderer uses the non-blocking path: native SM3DL pixels remain
    // valid while a matching replacement is decoded by the pack worker.
    [[nodiscard]] AzaharTextureResolveResult
    ResolveOrQueue(const AzaharTextureRequest& request);
    // Non-blocking lookup and async decode enqueue by precomputed Azahar pack
    // hash (modern or legacy index) without hashing raw native bytes. Used by
    // dynamic-atlas sub-tile HD pack compositing.
    [[nodiscard]] AzaharTextureResolveResult
    ResolveByHashOrQueue(uint64_t packHash, uint16_t nativeWidth, uint16_t nativeHeight,
                         uint8_t nativeFormat, bool prioritizeFront = false, bool allowTexCache = true);
    // Epoch-tagged scene-prewarm decode enqueue by precomputed pack hash.
    // Drops stale requests when `sceneEpoch == 0` or `sceneEpoch` does not
    // match the current epoch returned by AdvanceScenePrewarmEpoch(). Tracks
    // queued/in-flight jobs separately under PendingScenePrewarmLoadsCount()
    // (never inflating PendingDemandLoadsCount()) and records matched hashes
    // for CollectReadyPrewarmReplacements().
    [[nodiscard]] AzaharTextureResolveResult
    PrewarmSceneTextureByHash(uint64_t packHash, uint16_t nativeWidth, uint16_t nativeHeight,
                              uint8_t nativeFormat, uint64_t sceneEpoch, bool allowTexCache = true);
    [[nodiscard]] AzaharTextureResolveResult
    PollQueued(uint64_t nativeHash, uint32_t syncWaitMs = 0U) const;
    // Waits briefly for the initial pack index scan to finish during non-gameplay
    // boot/title/file-select frames so first-frame HD UI renders without pop-in.
    [[nodiscard]] bool WaitForIndexReady(uint32_t timeoutMs) const;
    // Releases the CPU pixel copy once the GPU backend has uploaded it so
    // memory-constrained targets (Switch) do not hold both CPU and GPU copies.
    void ReleaseCachedReplacement(uint64_t nativeHash);
    // Same as ReleaseCachedReplacement, also deferring destruction of the
    // caller's shared_ptr onto the pack worker thread off the render thread.
    void RetireReplacement(uint64_t nativeHash, std::shared_ptr<const AzaharTextureReplacement> consumed);
    [[nodiscard]] AzaharMaterialResolveResult
    ResolveMaterialOrQueue(uint64_t nativeHash, uint64_t expectedGeneration);
    void ReportMaterialUploadFailure(uint64_t nativeHash, uint64_t generation, std::string error);
    [[nodiscard]] AzaharTexturePackStatus Snapshot() const;
    [[nodiscard]] uint64_t Generation() const;
    // Lock-free fast-path queries for renderer hot paths.
    [[nodiscard]] bool IsIndexReady() const noexcept;
    [[nodiscard]] bool PackUsesNewHash() const noexcept;
    [[nodiscard]] bool PackHasLegacyTextures() const noexcept;
    [[nodiscard]] bool HasIndexedTextures() const noexcept;
    // Fast check: returns true if the active modern index contains any
    // texture whose filename matches (width, height, nativeFormat) or any
    // custom-mapped entry with an unknown shape. Gates on-demand CPU
    // decoding for legacy-hash fallback without a fixed texel ceiling.
    [[nodiscard]] bool MayHaveModernTexture(uint16_t width, uint16_t height,
                                            uint8_t nativeFormat) const noexcept;
    // Fast check: returns true if ANY active pack index (modern or legacy)
    // may contain a texture matching (width, height, nativeFormat), or if
    // indexing is not ready / PBR materials / hash aliases / unclassified
    // shapes are present. Skips expensive legacy detile+hash on absent shapes.
    [[nodiscard]] bool MayHaveAnyTexture(uint16_t width, uint16_t height,
                                         uint8_t nativeFormat) const noexcept;
    [[nodiscard]] uint64_t PackGeneration() const noexcept;
    [[nodiscard]] uint64_t LoadedTexturesCount() const noexcept;
    [[nodiscard]] bool HasPendingLoads() const noexcept;
    // True only when foreground on-demand texture/material/editor loads or
    // blocking boot prewarm items are queued (excludes low-priority background
    // boot prewarm and proactive prewarm so RomFS warming is never starved).
    [[nodiscard]] bool HasPendingDemandLoads() const noexcept;
    [[nodiscard]] uint32_t PendingLoadsCount() const noexcept;
    [[nodiscard]] uint32_t PendingDemandLoadsCount() const noexcept;
    [[nodiscard]] uint32_t PendingScenePrewarmLoadsCount() const noexcept;
    [[nodiscard]] size_t ProactivePrewarmLoadedCount() const noexcept;
    [[nodiscard]] uint64_t ProactivePrewarmResidentBytes() const noexcept;
    [[nodiscard]] uint64_t BackgroundPrewarmResidentBytes() const noexcept;
    void SetProactivePrewarmBudgetBytesForTest(uint64_t budgetBytes) noexcept;
    void SetBackgroundPrewarmBudgetBytesForTest(uint64_t budgetBytes) noexcept;
    void SetEnforceSwitchTextureLimitsForTest(bool enabled) noexcept;
    void SetTexCacheQueueLimitsForTest(size_t maxJobs, uint64_t maxBytes) noexcept;
    [[nodiscard]] AzaharTexCacheQueueStatsForTest TexCacheQueueStatsForTest() const noexcept;
    // Optional diagnostic trace sink (zero cost when null; wired by backends
    // when config/texture_pack_trace is enabled).
    void SetTraceCallback(void (*callback)(const char* line)) noexcept;
    void WaitForProactivePrewarm();
    [[nodiscard]] std::vector<AzaharMaterialCatalogEntry> MaterialCatalog() const;
    // Image imports share the existing pack worker; no file decoding in UI/frame code.
    [[nodiscard]] std::future<AzaharImageLoadResult> LoadEditorImage(std::filesystem::path path);
    void SetMaterialPreview(std::optional<AzaharMaterialParameterPreview> preview);
    [[nodiscard]] uint64_t MaterialRevision() const;
    // Diagnostics only for the selected live material preview; no saved state.
    void ReportMaterialSeams(uint64_t nativeHash, uint64_t generation, std::string_view status);
    [[nodiscard]] std::string MaterialSeamStatus(uint64_t nativeHash) const;

    // Intended for deterministic tests and orderly shutdown, not frame code.
    void WaitForPendingDumps();
    void WaitForPendingLoads();
    // Bounded wait for queued index builds and replacement decodes to finish.
    // Returns true when drained (zero pending loads), false if maxWaitMs elapsed.
    [[nodiscard]] bool WaitForPendingLoads(double maxWaitMs);
    // Intended for deterministic tests: waits for background .sbt encodes to drain.
    void WaitForPendingTexCacheEncodes();
    void Shutdown();

  private:
    class Impl;
    std::unique_ptr<Impl> mImpl;
};

// Multi-tier FIFO job queue for async texture-pack decode requests:
// - mPriority: urgent small UI (front), live 2D UI / PrioritizeFront / blocking
//   boot prewarm (back).
// - mNormal: live on-demand 3D world textures (FIFO).
// - mBackground: non-blocking boot prewarm, popped only when both foreground
//   tiers are empty so boot prewarm never starves live world textures.
template <typename T>
class AzaharTwoTierPriorityQueue {
  public:
    void PushPriority(T&& item) {
        mPriority.push_back(std::move(item));
    }

    void PushUrgentFront(T&& item) {
        mPriority.push_front(std::move(item));
    }

    void PushNormal(T&& item) {
        mNormal.push_back(std::move(item));
    }

    void PushBackground(T&& item) {
        mBackground.push_back(std::move(item));
    }

    [[nodiscard]] bool Empty() const noexcept {
        return mPriority.empty() && mNormal.empty() && mBackground.empty();
    }

    [[nodiscard]] bool ForegroundEmpty() const noexcept {
        return mPriority.empty() && mNormal.empty();
    }

    [[nodiscard]] size_t Size() const noexcept {
        return mPriority.size() + mNormal.size() + mBackground.size();
    }

    [[nodiscard]] size_t PrioritySize() const noexcept {
        return mPriority.size();
    }

    [[nodiscard]] size_t NormalSize() const noexcept {
        return mNormal.size();
    }

    [[nodiscard]] size_t BackgroundSize() const noexcept {
        return mBackground.size();
    }

    bool Pop(T& out) {
        if (!mPriority.empty()) {
            out = std::move(mPriority.front());
            mPriority.pop_front();
            return true;
        }
        if (!mNormal.empty()) {
            out = std::move(mNormal.front());
            mNormal.pop_front();
            return true;
        }
        if (!mBackground.empty()) {
            out = std::move(mBackground.front());
            mBackground.pop_front();
            return true;
        }
        return false;
    }

    bool PopWorldFirst(T& out) {
        if (!mNormal.empty()) {
            out = std::move(mNormal.front());
            mNormal.pop_front();
            return true;
        }
        if (!mPriority.empty()) {
            out = std::move(mPriority.front());
            mPriority.pop_front();
            return true;
        }
        if (!mBackground.empty()) {
            out = std::move(mBackground.front());
            mBackground.pop_front();
            return true;
        }
        return false;
    }

    bool PopForeground(T& out) {
        if (!mPriority.empty()) {
            out = std::move(mPriority.front());
            mPriority.pop_front();
            return true;
        }
        if (!mNormal.empty()) {
            out = std::move(mNormal.front());
            mNormal.pop_front();
            return true;
        }
        return false;
    }

    bool PopForegroundWorldFirst(T& out) {
        if (!mNormal.empty()) {
            out = std::move(mNormal.front());
            mNormal.pop_front();
            return true;
        }
        if (!mPriority.empty()) {
            out = std::move(mPriority.front());
            mPriority.pop_front();
            return true;
        }
        return false;
    }

    template <typename Pred>
    bool PromoteFront(Pred&& pred) {
        for (auto it = mPriority.begin(); it != mPriority.end(); ++it) {
            if (pred(*it)) {
                if (it != mPriority.begin()) {
                    T item = std::move(*it);
                    mPriority.erase(it);
                    mPriority.push_front(std::move(item));
                }
                return true;
            }
        }
        for (auto it = mNormal.begin(); it != mNormal.end(); ++it) {
            if (pred(*it)) {
                T item = std::move(*it);
                mNormal.erase(it);
                mPriority.push_front(std::move(item));
                return true;
            }
        }
        for (auto it = mBackground.begin(); it != mBackground.end(); ++it) {
            if (pred(*it)) {
                T item = std::move(*it);
                mBackground.erase(it);
                mPriority.push_front(std::move(item));
                return true;
            }
        }
        return false;
    }

    template <typename Pred>
    bool PromoteToPriority(Pred&& pred) {
        for (const auto& item : mPriority) {
            if (pred(item)) {
                return true;
            }
        }
        for (auto it = mNormal.begin(); it != mNormal.end(); ++it) {
            if (pred(*it)) {
                T item = std::move(*it);
                mNormal.erase(it);
                mPriority.push_back(std::move(item));
                return true;
            }
        }
        for (auto it = mBackground.begin(); it != mBackground.end(); ++it) {
            if (pred(*it)) {
                T item = std::move(*it);
                mBackground.erase(it);
                mPriority.push_back(std::move(item));
                return true;
            }
        }
        return false;
    }

    template <typename Pred>
    bool PromoteToNormal(Pred&& pred) {
        for (const auto& item : mPriority) {
            if (pred(item)) {
                return true;
            }
        }
        for (const auto& item : mNormal) {
            if (pred(item)) {
                return true;
            }
        }
        for (auto it = mBackground.begin(); it != mBackground.end(); ++it) {
            if (pred(*it)) {
                T item = std::move(*it);
                mBackground.erase(it);
                mNormal.push_back(std::move(item));
                return true;
            }
        }
        return false;
    }

    template <typename Fn>
    void ForEach(Fn&& fn) {
        for (auto& item : mPriority) {
            if (!fn(item)) {
                return;
            }
        }
        for (auto& item : mNormal) {
            if (!fn(item)) {
                return;
            }
        }
        for (auto& item : mBackground) {
            if (!fn(item)) {
                return;
            }
        }
    }

    template <typename Pred, typename OnErased>
    void EraseIf(Pred&& pred, OnErased&& onErased) {
        auto pruneDeque = [&](std::deque<T>& q) {
            for (auto it = q.begin(); it != q.end();) {
                if (pred(*it)) {
                    T item = std::move(*it);
                    it = q.erase(it);
                    onErased(item);
                } else {
                    ++it;
                }
            }
        };
        pruneDeque(mPriority);
        pruneDeque(mNormal);
        pruneDeque(mBackground);
    }

    template <typename Fn>
    void ClearBackground(Fn&& onDropped) {
        while (!mBackground.empty()) {
            T item = std::move(mBackground.front());
            mBackground.pop_front();
            onDropped(item);
        }
    }

    void Clear() noexcept {
        mPriority.clear();
        mNormal.clear();
        mBackground.clear();
    }

  private:
    std::deque<T> mPriority;
    std::deque<T> mNormal;
    std::deque<T> mBackground;
};

} // namespace Sm3dl::Renderer
