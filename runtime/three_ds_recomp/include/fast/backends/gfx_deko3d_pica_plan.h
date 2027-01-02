#pragma once

// Package 4 of the deko3d backend (docs/DEKO3D_PROGRESSO.md): what a PICA
// draw uploads, as plain decisions free of deko3d so the host checks them
// (sm3dl_deko3d_backend_tests). The console side (gfx_deko3d_pica_resources.cpp)
// turns them into DkImage/DkSampler descriptors, stream memory and vertex
// state.
//
// Every rule mirrors the GL backend (gfx_opengl_pica.cpp) so both backends
// sample and fetch the same values: ToPicaGlWrap, PicaGlMinFilter, the
// sampler LOD range, the vertex validation and glVertexAttribPointer with
// normalized = false.

#include "fast/renderer3ds/pica_native_state.h"
#include "fast/renderer3ds/pica_render_backend.h"
#include "fast/sm3dl/gl_widescreen_menu_policy.h"
#include "fast/sm3dl/pica_uniform_layout.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace Fast::Deko3d {

// ---- samplers -------------------------------------------------------------

enum class PicaWrap : uint8_t {
    ClampToEdge,
    ClampToBorder,
    Repeat,
    MirroredRepeat,
    Unsupported, // asymmetric and invalid modes (GL throws)
};

[[nodiscard]] constexpr PicaWrap MapPicaWrap(uint8_t wrap) noexcept {
    switch (wrap) {
        case 0U: return PicaWrap::ClampToEdge;
        case 1U:
        case 5U: return PicaWrap::ClampToBorder;
        case 2U:
        case 6U:
        case 7U: return PicaWrap::Repeat;
        case 3U: return PicaWrap::MirroredRepeat;
        default: return PicaWrap::Unsupported;
    }
}

[[nodiscard]] constexpr std::array<float, 4> DecodePicaBorderColor(uint32_t packed) noexcept {
    return {
        static_cast<float>(packed & 0xFFU) / 255.0F,
        static_cast<float>((packed >> 8U) & 0xFFU) / 255.0F,
        static_cast<float>((packed >> 16U) & 0xFFU) / 255.0F,
        static_cast<float>((packed >> 24U) & 0xFFU) / 255.0F,
    };
}

enum class PicaMipFilter : uint8_t { None, Nearest, Linear };

// Per-draw texture anisotropy classes for GM20B bandwidth savings with zero
// visible sharpness loss on primary surfaces:
// - Primary:   main opaque 3D world textures on unit 0 (4x handheld / 8x docked)
// - Secondary: alpha-test cutouts or multi-texturing units 1/2 (2x / 4x)
// - Soft:      soft translucent VFX > 32px (2x / 2x)
// - Off:       2D UI, alpha/font atlases, tiny <= 32px translucent VFX (1x / 1x)
enum class PicaAnisoClass : uint8_t {
    Primary = 0,
    Secondary = 1,
    Soft = 2,
    Off = 3,
};

struct PicaSamplerPolicy {
    std::array<uint8_t, 4> Handheld{4U, 2U, 2U, 1U};
    std::array<uint8_t, 4> Docked{8U, 4U, 2U, 1U};
    int8_t WorldLodBiasQuarters = 0;       // large (>512px) multi-mip opaque world replacements
    int8_t MediumWorldLodBiasQuarters = 0; // <=512px multi-mip opaque world replacements

    constexpr bool operator==(const PicaSamplerPolicy&) const noexcept = default;
};

[[nodiscard]] constexpr PicaAnisoClass ClassifyPicaAniso(
    uint8_t slot, bool is2dUi, bool isAlphaTestCutout, bool isSoftTranslucent,
    bool isAlphaAtlas, uint32_t minNativeDim) noexcept {
    if (is2dUi || isAlphaAtlas || (isSoftTranslucent && minNativeDim <= 32U)) {
        return PicaAnisoClass::Off;
    }
    if (isSoftTranslucent) {
        return PicaAnisoClass::Soft;
    }
    if (isAlphaTestCutout || slot != 0U) {
        return PicaAnisoClass::Secondary;
    }
    return PicaAnisoClass::Primary;
}

// When a texture's mip chain is provably 100% opaque (alpha == 255 everywhere),
// an engine-wide AlphaTestEnabled state cannot create transparent cutout edges
// on that texture. Preserve Primary anisotropy on unit 0 (when not 2D UI, soft
// VFX, or an alpha atlas) and honor world LOD bias instead of demoting solid
// ground/wall surfaces to Secondary 2x/4x cutout filtering.
[[nodiscard]] constexpr bool EffectivePicaAlphaTestCutout(
    bool alphaTestCutout, bool textureOpaqueAlpha) noexcept {
    return alphaTestCutout && !textureOpaqueAlpha;
}

[[nodiscard]] constexpr PicaAnisoClass PromotePicaAnisoForOpaqueAlpha(
    PicaAnisoClass baseClass, uint8_t slot, bool alphaTestCutout,
    bool textureOpaqueAlpha) noexcept {
    if (alphaTestCutout && textureOpaqueAlpha && slot == 0U &&
        baseClass == PicaAnisoClass::Secondary) {
        return PicaAnisoClass::Primary;
    }
    return baseClass;
}

struct PicaSamplerKey {
    bool MinLinear = false;
    bool MagLinear = false;
    PicaMipFilter Mip = PicaMipFilter::None;
    PicaWrap WrapS = PicaWrap::ClampToEdge;
    PicaWrap WrapT = PicaWrap::ClampToEdge;
    int16_t LodBiasRaw = 0; // 1/256 units, as the GL backend's GL_TEXTURE_LOD_BIAS
    uint8_t MinLevel = 0;   // GL_TEXTURE_BASE_LEVEL
    uint8_t MaxLevel = 0;   // GL_TEXTURE_MAX_LEVEL (clamped to the uploaded chain)
    int8_t DrsLodBiasQuarters = 0; // [-4..0]: -0.25 mip steps applied to multi-mip replacements / ScaleForce / bump maps
    PicaAnisoClass Aniso = PicaAnisoClass::Primary;
    uint32_t BorderColor = 0; // packed RGBA8 when WrapS/WrapT == ClampToBorder, else 0

    bool operator==(const PicaSamplerKey&) const = default;
};

struct PicaSamplerKeyHash {
    size_t operator()(const PicaSamplerKey& key) const noexcept {
        uint64_t value = static_cast<uint64_t>(key.MinLinear) | (static_cast<uint64_t>(key.MagLinear) << 1U) |
                         (static_cast<uint64_t>(key.Mip) << 2U) | (static_cast<uint64_t>(key.WrapS) << 4U) |
                         (static_cast<uint64_t>(key.WrapT) << 7U) |
                         (static_cast<uint64_t>(static_cast<uint16_t>(key.LodBiasRaw)) << 10U) |
                         (static_cast<uint64_t>(key.MinLevel) << 26U) | (static_cast<uint64_t>(key.MaxLevel) << 34U) |
                         (static_cast<uint64_t>(static_cast<uint8_t>(key.DrsLodBiasQuarters)) << 42U) |
                         (static_cast<uint64_t>(static_cast<uint8_t>(key.Aniso) & 0x3U) << 50U);
        value ^= static_cast<uint64_t>(key.BorderColor) + 0x9E3779B97F4A7C15ULL + (value << 6U) + (value >> 2U);
        value *= 0x9E3779B97F4A7C15ULL;
        return static_cast<size_t>(value ^ (value >> 32U));
    }
};

constexpr uint32_t kMaxPicaMipLevels = 16U;
inline constexpr int8_t kPicaMinDrsLodBiasQuarters = -3; // -0.75 mip levels max
inline constexpr float kPicaDrsMaxAnisotropy = 4.0F;

// Negative DRS mip LOD bias is disabled globally: real Switch hardware traces
// proved -0.75 negative bias at DRS 2.50x caused sparkling/shimmering grass and
// floors AND L1/L2 texture cache thrashing on 4K packs (+2-4 ms draw_ms).
[[nodiscard]] inline int8_t ComputePicaDrsLodBiasQuarters(float currentNominalScale,
                                                          float allocNominalScale) noexcept {
    (void)currentNominalScale;
    (void)allocNominalScale;
    return 0;
}

// Packs the 2-bit upscale mode (0..3), 2-bit PicaAnisoClass (bits 2..3),
// smooth-2D-artwork flag (bit 4), native multi-mip bump-map flag (bit 5),
// alpha-test cutout flag (bit 6), and 2D UI texture flag (bit 7) into
// PicaTextureKey::UpscaleMode without growing the 32-byte L1 key.
[[nodiscard]] constexpr uint8_t PackPicaTextureKeyMode(uint8_t upscaleMode,
                                                       PicaAnisoClass anisoClass = PicaAnisoClass::Primary,
                                                       bool smooth2dArtwork = false,
                                                       bool bumpMapMipBoost = false,
                                                       bool alphaTestCutout = false,
                                                       bool uiTexture = false) noexcept {
    const uint8_t anisoCode = static_cast<uint8_t>(anisoClass) & 0x3U;
    return static_cast<uint8_t>((upscaleMode & 0x3U) | (anisoCode << 2U) | (smooth2dArtwork ? 0x10U : 0U) |
                                (bumpMapMipBoost ? 0x20U : 0U) | (alphaTestCutout ? 0x40U : 0U) |
                                (uiTexture ? 0x80U : 0U));
}

// Hardware anisotropic filtering (config/deko3d_aniso: "0" off, "2"/"4"/"8"/
// "16" a global ceiling, anything else the default). Only filtered samplers
// with a mip chain get it, capped per PicaAnisoClass via PicaSamplerPolicy
// (config/deko3d_aniso_classes and config/deko3d_aniso_classes_docked).
inline constexpr float kPicaDefaultMaxAnisotropy = 8.0F;

[[nodiscard]] constexpr float ParsePicaAnisotropyLevel(std::string_view text) noexcept {
    if (text.empty()) {
        return kPicaDefaultMaxAnisotropy;
    }
    if (text[0] == '0') {
        return 1.0F;
    }
    if (text.starts_with("16")) {
        return 16.0F;
    }
    switch (text[0]) {
    case '2':
        return 2.0F;
    case '4':
        return 4.0F;
    case '8':
        return 8.0F;
    default:
        return kPicaDefaultMaxAnisotropy;
    }
}

// Parses 4 comma-separated non-negative integers for {Primary, Secondary, Soft, Off}
// anisotropy caps (e.g. "4,2,2,1" or "8,4,2,1"); 0 maps to 1x, values clamp to [1, 16].
// Returns fallback unchanged on empty or malformed input.
[[nodiscard]] constexpr std::array<uint8_t, 4> ParsePicaAnisoClassesConfig(
    std::string_view text, std::array<uint8_t, 4> fallback) noexcept {
    std::array<uint8_t, 4> out{};
    size_t pos = 0U;
    for (size_t i = 0U; i < 4U; ++i) {
        while (pos < text.size() &&
               (text[pos] == ' ' || text[pos] == '\t' || text[pos] == '\r' || text[pos] == '\n')) {
            ++pos;
        }
        if (pos >= text.size() || text[pos] < '0' || text[pos] > '9') {
            return fallback;
        }
        uint32_t value = 0U;
        while (pos < text.size() && text[pos] >= '0' && text[pos] <= '9') {
            value = value * 10U + static_cast<uint32_t>(text[pos] - '0');
            if (value > 16U) {
                value = 16U;
            }
            ++pos;
        }
        out[i] = static_cast<uint8_t>(value <= 1U ? 1U : value);
        while (pos < text.size() && (text[pos] == ' ' || text[pos] == '\t')) {
            ++pos;
        }
        if (i < 3U) {
            if (pos >= text.size() || text[pos] != ',') {
                return fallback;
            }
            ++pos;
        }
    }
    return out;
}

// Parses 2 comma-separated signed integers "large,medium" for world replacement
// LOD bias in quarter-mip steps (clamped to [-4, 4], e.g. "0,0" or "-2,-2").
// Returns fallback unchanged on empty or malformed input.
[[nodiscard]] constexpr std::pair<int8_t, int8_t> ParsePicaWorldLodBiasQuartersConfig(
    std::string_view text, std::pair<int8_t, int8_t> fallback) noexcept {
    std::array<int8_t, 2> out{};
    size_t pos = 0U;
    for (size_t i = 0U; i < 2U; ++i) {
        while (pos < text.size() &&
               (text[pos] == ' ' || text[pos] == '\t' || text[pos] == '\r' || text[pos] == '\n')) {
            ++pos;
        }
        if (pos >= text.size()) {
            return fallback;
        }
        bool neg = false;
        if (text[pos] == '-') {
            neg = true;
            ++pos;
        } else if (text[pos] == '+') {
            ++pos;
        }
        if (pos >= text.size() || text[pos] < '0' || text[pos] > '9') {
            return fallback;
        }
        int value = 0;
        while (pos < text.size() && text[pos] >= '0' && text[pos] <= '9') {
            if (value < 100) {
                value = value * 10 + static_cast<int>(text[pos] - '0');
            }
            ++pos;
        }
        const int signedVal = neg ? -value : value;
        out[i] = static_cast<int8_t>(std::clamp<int>(signedVal, -4, 4));
        while (pos < text.size() && (text[pos] == ' ' || text[pos] == '\t')) {
            ++pos;
        }
        if (i == 0U) {
            if (pos >= text.size() || text[pos] != ',') {
                return fallback;
            }
            ++pos;
        }
    }
    return {out[0], out[1]};
}

[[nodiscard]] constexpr uint8_t EffectiveDeko3dAnisotropy(uint8_t configuredAniso, bool docked) noexcept {
    return docked ? configuredAniso : std::min<uint8_t>(configuredAniso, 8U);
}

[[nodiscard]] constexpr float PicaSamplerMaxAnisotropy(
    const PicaSamplerKey& key, float configuredCeiling, bool docked = true,
    const PicaSamplerPolicy& policy = {}) noexcept {
    if (configuredCeiling <= 1.0F || !key.MinLinear || !key.MagLinear || key.Mip == PicaMipFilter::None ||
        key.MaxLevel <= key.MinLevel) {
        return 1.0F;
    }
    const size_t cls = std::min<size_t>(static_cast<size_t>(key.Aniso), 3U);
    const uint8_t classCap = docked ? policy.Docked[cls] : policy.Handheld[cls];
    const float cap = std::min<float>(configuredCeiling, static_cast<float>(classCap));
    if (cap <= 1.0F) {
        return 1.0F;
    }
    return cap < 16.0F ? cap : 16.0F;
}

// mipLevels: levels actually uploaded (PicaTextureMipCount).
[[nodiscard]] constexpr PicaSamplerKey MakePicaSamplerKey(const Renderer3ds::PicaTextureView& texture,
                                                          uint32_t mipLevels) noexcept {
    PicaSamplerKey key;
    key.MinLinear = texture.MinLinear;
    key.MagLinear = texture.MagLinear;
    key.Mip = mipLevels <= 1U ? PicaMipFilter::None
                              : (texture.MipLinear ? PicaMipFilter::Linear : PicaMipFilter::Nearest);
    key.WrapS = MapPicaWrap(texture.NativeWrapS);
    key.WrapT = MapPicaWrap(texture.NativeWrapT);
    key.LodBiasRaw = texture.LodBiasRaw;
    const uint32_t top = mipLevels == 0U ? 0U : mipLevels - 1U;
    key.MaxLevel = static_cast<uint8_t>(std::min<uint32_t>(texture.MaxMipLevel, top));
    key.MinLevel = static_cast<uint8_t>(std::min<uint32_t>(texture.MinMipLevel, key.MaxLevel));
    key.BorderColor = (key.WrapS == PicaWrap::ClampToBorder || key.WrapT == PicaWrap::ClampToBorder)
                          ? texture.BorderColor
                          : 0U;
    return key;
}

// Moderate negative LOD bias (-0.50 = -2 quarters) for native multi-mip
// bump/normal maps so oblique 3D surfaces keep crisp normal detail instead of
// snapping early into flattened lower mips.
inline constexpr int8_t kPicaNativeBumpMapMipLodBiasQuarters = -2;

[[nodiscard]] constexpr PicaSamplerKey MakePicaNativeSamplerKey(
    const Renderer3ds::PicaTextureView& texture, uint32_t mipLevels, bool isBumpMap = false,
    PicaAnisoClass anisoClass = PicaAnisoClass::Primary) noexcept {
    PicaSamplerKey key = MakePicaSamplerKey(texture, mipLevels);
    key.Aniso = anisoClass;
    if (isBumpMap && mipLevels > 1U) {
        if (key.MinLinear && key.MagLinear) {
            key.Mip = PicaMipFilter::Linear;
        }
        key.DrsLodBiasQuarters =
            std::min<int8_t>(key.DrsLodBiasQuarters, kPicaNativeBumpMapMipLodBiasQuarters);
    }
    return key;
}

// PICA alpha / luminance-alpha formats commonly used for font and UI atlases:
// 5 = LA8, 8 = A8, 9 = LA4, 11 = A4.
[[nodiscard]] constexpr bool IsPicaAlphaAtlasFormat(uint8_t nativeFormat) noexcept {
    return nativeFormat == 5U || nativeFormat == 8U || nativeFormat == 9U || nativeFormat == 11U;
}

// Negative LOD bias (-0.75 = -3 quarters, safely inside WriteSamplerDescriptor's
// [-1.0, 4.0] clamp) for multi-mip alpha-atlas font sheets so 720p dialogue and
// intro text samples crisp Mip0 instead of 2x2 box-blurred Mip1/Mip2.
inline constexpr int8_t kPicaAlphaAtlasMipLodBiasQuarters = -3;
// Negative LOD bias (-0.75 = -3 quarters, matching alpha-atlas font sheets) for
// multi-mip upscaled 2D color UI atlases so downscaled or relocated 4K HUD and
// menu sheets sample crisp Mip0 instead of 2x2 box-blurred sRGB Mip1/Mip2.
inline constexpr int8_t kPicaReplacementUiMipLodBiasQuarters = -3;
// Neutral LOD bias (0.00 = 0 quarters) for multi-mip opaque upscaled HD pack
// world textures (both > 512px and <= 512px): with >= 4x hardware anisotropy,
// 0.00 avoids -0.50 shimmer and L1 cache thrashing while staying overridable
// via config/deko3d_world_lod_bias_quarters.
inline constexpr int8_t kPicaReplacementWorldMipLodBiasQuarters = 0;
inline constexpr int8_t kPicaReplacementMediumWorldMipLodBiasQuarters = 0;
inline constexpr uint32_t kPicaMediumWorldMipLodBiasMaxDim = 512U;

// Custom texture-pack replacements upload either a single level or a full
// pre-generated mip chain. Upscaled HD sheets promote Nearest to Linear so
// non-integer scaling does not skip texels, and multi-level replacements
// enable linear mip filtering with UI/world-aware (and cutout-safe 0) LOD bias.
[[nodiscard]] constexpr PicaSamplerKey MakePicaReplacementSamplerKey(
    const Renderer3ds::PicaTextureView& texture, uint32_t replacementWidth, uint32_t replacementHeight,
    uint32_t replacementMipLevels = 1U, const PicaSamplerPolicy& policy = {},
    PicaAnisoClass anisoClass = PicaAnisoClass::Primary, bool alphaTestCutout = false,
    bool uiTexture = false) noexcept {
    const uint32_t mipLevels = std::clamp<uint32_t>(replacementMipLevels, 1U, kMaxPicaMipLevels);
    PicaSamplerKey key = MakePicaSamplerKey(texture, mipLevels);
    key.Aniso = anisoClass;
    const bool isUpscaledReplacement =
        replacementWidth > texture.Width || replacementHeight > texture.Height;
    if (isUpscaledReplacement) {
        key.MinLinear = true;
        key.MagLinear = true;
    }
    if (mipLevels > 1U) {
        key.Mip = PicaMipFilter::Linear;
        key.MinLevel = 0U;
        key.MaxLevel = static_cast<uint8_t>(mipLevels - 1U);
        // Clamp guest PICA LOD bias (both positive blur and negative sharpen
        // authored for tiny native 3DS textures) to 0 on multi-level HD pack
        // replacements. Multi-mip alpha-atlas font sheets and upscaled 2D UI
        // color atlases apply -0.75 LOD bias (-3 quarters), non-cutout opaque
        // upscaled world replacements use policy's world bias (default 0.00),
        // while 3D alpha-test cutouts and non-upscaled 1:1 replacements stay 0.
        key.LodBiasRaw = 0;
        if (IsPicaAlphaAtlasFormat(texture.NativeFormat)) {
            key.DrsLodBiasQuarters = kPicaAlphaAtlasMipLodBiasQuarters;
        } else if (isUpscaledReplacement) {
            if (uiTexture) {
                key.DrsLodBiasQuarters = kPicaReplacementUiMipLodBiasQuarters;
            } else {
                const bool mediumOpaqueWorld = !alphaTestCutout &&
                                               replacementWidth <= kPicaMediumWorldMipLodBiasMaxDim &&
                                               replacementHeight <= kPicaMediumWorldMipLodBiasMaxDim;
                key.DrsLodBiasQuarters = alphaTestCutout
                                             ? int8_t{0}
                                             : (mediumOpaqueWorld ? policy.MediumWorldLodBiasQuarters
                                                                  : policy.WorldLodBiasQuarters);
            }
        } else {
            key.DrsLodBiasQuarters = 0;
        }
    }
    return key;
}

// Minimum combined effective LOD bias (sampler.lodBias + guest fragment bias)
// on multi-level HD pack / ScaleForce world textures so modest game-authored
// sharpen biases (e.g. -0.102 on lava) remain intact when sampler bias is 0.0F,
// while world samplers that already carry -0.50F (-2 quarters) never stack with
// negative guest bias down to -1.0F and cause Nyquist foliage shimmer.
inline constexpr float kPicaReplacementMinFragmentLodBias = -0.5F;

// Clamps guest fragment_uniforms.texture_lod_bias[slot] lanes for texture slots
// (bits 0..2) bound to multi-level HD pack, ScaleForce, or native bump-map
// textures so positive guest blur (> 0.0F) never cancels our negative sampler
// bias while negative guest sharpen bias never double-stacks below
// min(samplerBias, -0.5F):
// - When samplerLodBiasQuarters[slot] == 0 (0.0F): clamps guest bias to
//   [-0.5F, 0.0F].
// - When samplerLodBiasQuarters[slot] <= -2 (-0.50F..-1.00F): clamps both
//   negative and positive guest bias to 0.0F so neither Nyquist foliage shimmer
//   nor positive blur cancels the sampler LOD bias.
// - Native non-bump textures (bit == 0) remain untouched.
// Returns true iff any lane changed and writes the 4 resulting float lanes to
// patchedOut.
[[nodiscard]] inline bool ClampPicaReplacementFragmentLodBias(
    std::span<const uint8_t> fragmentUniformBytes, uint8_t multiLevelReplacementMask,
    std::array<float, 4>& patchedOut,
    std::array<int8_t, 3> samplerLodBiasQuarters = {0, 0, 0},
    size_t lodBiasOffset = Sm3dl::kPicaPackedFragmentTextureLodBiasOffset) noexcept {
    if ((multiLevelReplacementMask & 0x7U) == 0U) {
        return false;
    }
    if (fragmentUniformBytes.size() < lodBiasOffset + sizeof(patchedOut)) {
        return false;
    }
    std::memcpy(patchedOut.data(), fragmentUniformBytes.data() + lodBiasOffset, sizeof(patchedOut));
    bool changed = false;
    for (size_t slot = 0U; slot < 3U; ++slot) {
        if ((multiLevelReplacementMask & (1U << slot)) == 0U) {
            continue;
        }
        const float samplerBias = std::clamp(
            static_cast<float>(samplerLodBiasQuarters[slot]) * 0.25F, -1.0F, 4.0F);
        const float minGuestBias = std::min(0.0F, kPicaReplacementMinFragmentLodBias - samplerBias);
        const float maxGuestBias = 0.0F;
        if (patchedOut[slot] > maxGuestBias) {
            patchedOut[slot] = maxGuestBias;
            changed = true;
        } else if (patchedOut[slot] < minGuestBias) {
            patchedOut[slot] = minGuestBias;
            changed = true;
        }
    }
    return changed;
}

// Packs the 3-bit multi-level replacement mask (bits 0..2) plus three 3-bit
// negative sampler LOD bias magnitudes (0..4 quarters = 0.00..-1.00 mip levels
// per slot in bits 3..11) into a collision-free 12-bit key for mFragmentGenFast.
[[nodiscard]] constexpr uint16_t PackPicaReplacementLodKey(
    uint8_t replMask, std::array<int8_t, 3> samplerLodBiasQuarters) noexcept {
    const uint8_t masked = static_cast<uint8_t>(replMask & 0x07U);
    uint16_t key = static_cast<uint16_t>(masked);
    if (masked != 0U) {
        for (size_t slot = 0U; slot < 3U; ++slot) {
            if ((masked & (1U << slot)) != 0U) {
                const uint16_t negQ = static_cast<uint16_t>(
                    std::clamp<int>(-static_cast<int>(samplerLodBiasQuarters[slot]), 0, 4));
                key |= static_cast<uint16_t>(negQ << (3U + slot * 3U));
            }
        }
    }
    return key;
}

// Parses config/trace_lighting_frames (diagnostic lighting trace to deko3d.txt).
// Absent or "0"/"off"/"false" returns 0 (zero overhead); empty file defaults to
// 60 frames; numeric values clamp to [1, 600].
[[nodiscard]] constexpr uint32_t ParseTraceLightingFramesConfig(
    bool present, std::string_view firstLine) noexcept {
    if (!present) {
        return 0U;
    }
    size_t start = 0U;
    while (start < firstLine.size() &&
           (firstLine[start] == ' ' || firstLine[start] == '\t' ||
            firstLine[start] == '\r' || firstLine[start] == '\n')) {
        ++start;
    }
    size_t end = firstLine.size();
    while (end > start &&
           (firstLine[end - 1U] == ' ' || firstLine[end - 1U] == '\t' ||
            firstLine[end - 1U] == '\r' || firstLine[end - 1U] == '\n')) {
        --end;
    }
    const std::string_view trimmed = firstLine.substr(start, end - start);
    if (trimmed.empty()) {
        return 60U;
    }
    if (trimmed == "off" || trimmed == "OFF" || trimmed == "false" || trimmed == "FALSE") {
        return 0U;
    }
    uint64_t value = 0U;
    bool digits = false;
    for (const char c : trimmed) {
        if (c < '0' || c > '9') {
            break;
        }
        digits = true;
        value = value * 10ULL + static_cast<uint64_t>(c - '0');
        if (value >= 600ULL) {
            return 600U;
        }
    }
    if (!digits) {
        return 60U;
    }
    return static_cast<uint32_t>(value);
}

[[nodiscard]] constexpr uint32_t TraceLightingMaxLinesPerFrame(
    uint32_t maxFrames, uint32_t maxTotalLines = 200U) noexcept {
    if (maxFrames == 0U || maxTotalLines == 0U) {
        return 0U;
    }
    const uint32_t perFrame = maxTotalLines / maxFrames;
    if (perFrame < 1U) {
        return 1U;
    }
    return perFrame > 4U ? 4U : perFrame;
}

// ---- textures -------------------------------------------------------------

// Same identity as the GL backend's PicaGlTextureKey: content, placement,
// format and sampler state (the sampler is part of the GL texture object).
struct PicaTextureKey {
    uint64_t ContentHash = 0;
    uint32_t PhysicalAddress = 0;
    uint16_t Width = 0;
    uint16_t Height = 0;
    uint8_t Format = 0;
    uint8_t Type = 0;
    uint8_t WrapS = 0;
    uint8_t WrapT = 0;
    bool MinLinear = false;
    bool MagLinear = false;
    bool MipLinear = false;
    uint8_t UpscaleMode = 0; // 0 = native, 1 = 2D UI upscale, 2 = 2D world artwork upscale, 3 = GPU ScaleForce
    int16_t LodBiasRaw = 0;
    uint8_t MinMipLevel = 0;
    uint8_t MaxMipLevel = 0;
    uint32_t BorderColor = 0;

    constexpr bool operator==(const PicaTextureKey& other) const noexcept {
        if (ContentHash != other.ContentHash) {
            return false;
        }
        if (!std::is_constant_evaluated()) {
            static_assert(offsetof(PicaTextureKey, PhysicalAddress) == 8U &&
                          offsetof(PicaTextureKey, Height) == 14U &&
                          offsetof(PicaTextureKey, Format) == 16U &&
                          offsetof(PicaTextureKey, WrapT) == 19U &&
                          offsetof(PicaTextureKey, LodBiasRaw) == 24U &&
                          offsetof(PicaTextureKey, MaxMipLevel) == 27U &&
                          offsetof(PicaTextureKey, BorderColor) == 28U &&
                          sizeof(PicaTextureKey) == 32U);
            uint64_t a1 = 0U, b1 = 0U, a3 = 0U, b3 = 0U;
            uint32_t a2 = 0U, b2 = 0U;
            std::memcpy(&a1, reinterpret_cast<const char*>(this) + 8U, 8U);
            std::memcpy(&b1, reinterpret_cast<const char*>(&other) + 8U, 8U);
            std::memcpy(&a2, reinterpret_cast<const char*>(this) + 16U, 4U);
            std::memcpy(&b2, reinterpret_cast<const char*>(&other) + 16U, 4U);
            std::memcpy(&a3, reinterpret_cast<const char*>(this) + 24U, 8U);
            std::memcpy(&b3, reinterpret_cast<const char*>(&other) + 24U, 8U);
            const uint64_t diff =
                (a1 ^ b1) |
                (a3 ^ b3) |
                static_cast<uint64_t>(a2 ^ b2) |
                static_cast<uint64_t>(
                    (static_cast<uint32_t>(MinLinear) ^ static_cast<uint32_t>(other.MinLinear)) |
                    (static_cast<uint32_t>(MagLinear) ^ static_cast<uint32_t>(other.MagLinear)) |
                    (static_cast<uint32_t>(MipLinear) ^ static_cast<uint32_t>(other.MipLinear)) |
                    (static_cast<uint32_t>(UpscaleMode) ^ static_cast<uint32_t>(other.UpscaleMode)));
            return diff == 0U;
        }
        const uint32_t diff =
            (PhysicalAddress ^ other.PhysicalAddress) |
            (static_cast<uint32_t>(Width) ^ static_cast<uint32_t>(other.Width)) |
            (static_cast<uint32_t>(Height) ^ static_cast<uint32_t>(other.Height)) |
            (static_cast<uint32_t>(Format) ^ static_cast<uint32_t>(other.Format)) |
            (static_cast<uint32_t>(Type) ^ static_cast<uint32_t>(other.Type)) |
            (static_cast<uint32_t>(WrapS) ^ static_cast<uint32_t>(other.WrapS)) |
            (static_cast<uint32_t>(WrapT) ^ static_cast<uint32_t>(other.WrapT)) |
            (static_cast<uint32_t>(MinLinear) ^ static_cast<uint32_t>(other.MinLinear)) |
            (static_cast<uint32_t>(MagLinear) ^ static_cast<uint32_t>(other.MagLinear)) |
            (static_cast<uint32_t>(MipLinear) ^ static_cast<uint32_t>(other.MipLinear)) |
            (static_cast<uint32_t>(UpscaleMode) ^ static_cast<uint32_t>(other.UpscaleMode)) |
            (static_cast<uint32_t>(static_cast<uint16_t>(LodBiasRaw)) ^
             static_cast<uint32_t>(static_cast<uint16_t>(other.LodBiasRaw))) |
            (static_cast<uint32_t>(MinMipLevel) ^ static_cast<uint32_t>(other.MinMipLevel)) |
            (static_cast<uint32_t>(MaxMipLevel) ^ static_cast<uint32_t>(other.MaxMipLevel)) |
            (BorderColor ^ other.BorderColor);
        return diff == 0U;
    }
};

struct PicaTextureKeyHash {
    size_t operator()(const PicaTextureKey& key) const noexcept {
        uint64_t value = key.ContentHash;
        const auto mix = [&](uint64_t part) {
            value ^= part + 0x9E3779B97F4A7C15ULL + (value << 6U) + (value >> 2U);
        };
        mix(key.PhysicalAddress);
        mix((static_cast<uint64_t>(key.Width) << 16U) | key.Height);
        mix((static_cast<uint64_t>(key.Format) << 24U) | (static_cast<uint64_t>(key.Type) << 16U) |
            (static_cast<uint64_t>(key.WrapS) << 8U) | key.WrapT);
        mix((static_cast<uint64_t>(key.UpscaleMode) << 3U) | (static_cast<uint64_t>(key.MinLinear) << 2U) |
            (static_cast<uint64_t>(key.MagLinear) << 1U) | static_cast<uint64_t>(key.MipLinear));
        mix((static_cast<uint64_t>(key.BorderColor) << 32U) |
            (static_cast<uint64_t>(static_cast<uint16_t>(key.LodBiasRaw)) << 16U) |
            (static_cast<uint64_t>(key.MinMipLevel) << 8U) | key.MaxMipLevel);
        return static_cast<size_t>(value);
    }
};

[[nodiscard]] constexpr PicaTextureKey MakePicaTextureKey(const Renderer3ds::PicaTextureView& texture,
                                                          uint64_t contentHash,
                                                          uint8_t upscaleMode = 0U) noexcept {
    const uint32_t borderColor =
        (MapPicaWrap(texture.NativeWrapS) == PicaWrap::ClampToBorder ||
         MapPicaWrap(texture.NativeWrapT) == PicaWrap::ClampToBorder)
            ? texture.BorderColor
            : 0U;
    return {contentHash,         texture.PhysicalAddress, texture.Width,     texture.Height,
            texture.NativeFormat, texture.NativeType,     texture.NativeWrapS, texture.NativeWrapT,
            texture.MinLinear,   texture.MagLinear,       texture.MipLinear, upscaleMode,
            texture.LodBiasRaw,  texture.MinMipLevel,     texture.MaxMipLevel, borderColor};
}

// Identity of a GPU DkImage + DkImageView in deko3d. Unlike OpenGL, deko3d
// binds image and sampler descriptors separately, so draws sampling the same
// content with different wrap/filter/LOD-bias or reloaded at another PICA
// physical address share one decoded GPU image instead of re-decoding and
// duplicating VRAM.
struct PicaImageKey {
    uint64_t ContentHash = 0;
    uint16_t Width = 0;
    uint16_t Height = 0;
    uint8_t Format = 0;
    uint8_t Type = 0;
    uint8_t Levels = 0;
    uint8_t MinLevel = 0;
    uint8_t MaxLevel = 0;
    bool IsReplacement = false;
    bool IsUpscaled = false;

    bool operator==(const PicaImageKey&) const = default;
};

struct PicaImageKeyHash {
    size_t operator()(const PicaImageKey& key) const noexcept {
        uint64_t value = key.ContentHash;
        const auto mix = [&](uint64_t part) {
            value ^= part + 0x9E3779B97F4A7C15ULL + (value << 6U) + (value >> 2U);
        };
        mix((static_cast<uint64_t>(key.Width) << 16U) | key.Height);
        mix((static_cast<uint64_t>(key.Format) << 32U) | (static_cast<uint64_t>(key.Type) << 24U) |
            (static_cast<uint64_t>(key.Levels) << 16U) | (static_cast<uint64_t>(key.MinLevel) << 8U) |
            static_cast<uint64_t>(key.MaxLevel) | (static_cast<uint64_t>(key.IsReplacement) << 40U) |
            (static_cast<uint64_t>(key.IsUpscaled) << 41U));
        return static_cast<size_t>(value);
    }
};

[[nodiscard]] constexpr PicaImageKey MakePicaImageKey(const Renderer3ds::PicaTextureView& texture,
                                                      uint64_t contentHash, uint32_t levels,
                                                      uint8_t minLevel, uint8_t maxLevel) noexcept {
    return {contentHash,
            texture.Width,
            texture.Height,
            texture.NativeFormat,
            texture.NativeType,
            static_cast<uint8_t>(levels),
            minLevel,
            maxLevel,
            false,
            false};
}

[[nodiscard]] constexpr PicaImageKey MakePicaReplacementImageKey(const Renderer3ds::PicaTextureView& texture,
                                                                 uint64_t contentHash) noexcept {
    return {contentHash, texture.Width, texture.Height, texture.NativeFormat, texture.NativeType,
            1U,          0U,            0U,             true,                 false};
}

[[nodiscard]] constexpr PicaImageKey MakePicaUpscaledImageKey(const Renderer3ds::PicaTextureView& texture,
                                                              uint64_t contentHash,
                                                              uint8_t upscaleFlags = 0U,
                                                              uint8_t upscaleScale = 0U) noexcept {
    return {contentHash, texture.Width, texture.Height, texture.NativeFormat, texture.NativeType,
            1U,          upscaleFlags,  upscaleScale,   false,                true};
}

// Identity of one guest VRAM/FCRAM texture slot independent of its pixel bytes.
// Used to recognize in-place animated/rewritten textures (such as a 4 MiB
// 1024x1024 course tileset atlas) so stale previous frames can be retired
// immediately rather than accumulating dead copies until the 96 MiB LRU budget
// fills up and evicts live scene textures.
struct PicaTextureAddressKey {
    uint32_t PhysicalAddress = 0;
    uint16_t Width = 0;
    uint16_t Height = 0;
    uint8_t Format = 0;
    uint8_t Type = 0;
    uint8_t Levels = 0;
    uint8_t MinLevel = 0;
    uint8_t MaxLevel = 0;

    bool operator==(const PicaTextureAddressKey&) const = default;
};

struct PicaTextureAddressKeyHash {
    size_t operator()(const PicaTextureAddressKey& key) const noexcept {
        uint64_t value = static_cast<uint64_t>(key.PhysicalAddress) * 0x9E3779B97F4A7C15ULL;
        const auto mix = [&](uint64_t part) {
            value ^= part + 0x9E3779B97F4A7C15ULL + (value << 6U) + (value >> 2U);
        };
        mix((static_cast<uint64_t>(key.Width) << 16U) | key.Height);
        mix((static_cast<uint64_t>(key.Format) << 32U) | (static_cast<uint64_t>(key.Type) << 24U) |
            (static_cast<uint64_t>(key.Levels) << 16U) | (static_cast<uint64_t>(key.MinLevel) << 8U) |
            static_cast<uint64_t>(key.MaxLevel));
        return static_cast<size_t>(value ^ (value >> 32U));
    }
};

[[nodiscard]] constexpr PicaTextureAddressKey MakePicaTextureAddressKey(const Renderer3ds::PicaTextureView& texture,
                                                                        uint32_t levels, uint8_t minLevel,
                                                                        uint8_t maxLevel) noexcept {
    return {texture.PhysicalAddress,
            texture.Width,
            texture.Height,
            texture.NativeFormat,
            texture.NativeType,
            static_cast<uint8_t>(levels),
            minLevel,
            maxLevel};
}

// Per-address version budget for native textures rewritten in place:
// - Small animated textures (e.g. 32x32..256x256 cycling over a few frames)
//   keep up to 8 distinct hashes within 2 MiB so short animation loops stay
//   100% cache-resident with zero re-decodes.
// - Large dynamic textures (>= 2 MiB, e.g. 1024x1024 RGBA8 = 4 MiB) keep only
//   the latest version so rewritten frames retire as soon as their GPU slot
//   completes instead of bloating VRAM and thrashing LRU eviction.
inline constexpr uint64_t kPicaDynamicAddressKeepBytes = 2ULL << 20;
inline constexpr uint64_t kPicaDynamicAddressKeepBytesLargeBudget = 32ULL << 20;
inline constexpr uint64_t kPicaDynamicAddressLargeBudgetThreshold = 256ULL << 20;
inline constexpr uint32_t kPicaDynamicAddressMaxVersions = 8U;

[[nodiscard]] constexpr uint32_t PicaDynamicAddressMaxVersions(
    uint64_t entryBytes, uint64_t textureBudgetBytes = 0ULL) noexcept {
    if (entryBytes == 0U) {
        return kPicaDynamicAddressMaxVersions;
    }
    const uint64_t keepBytes = (textureBudgetBytes >= kPicaDynamicAddressLargeBudgetThreshold)
        ? kPicaDynamicAddressKeepBytesLargeBudget
        : kPicaDynamicAddressKeepBytes;
    if (entryBytes >= keepBytes) {
        return 1U;
    }
    const uint64_t fit = keepBytes / entryBytes;
    return static_cast<uint32_t>(std::min<uint64_t>(fit, kPicaDynamicAddressMaxVersions));
}

// A cached native image at `entryPhysicalAddress` may be superseded by a newer
// version at `targetPhysicalAddress` only if it is a native image, has not been
// shared/claimed by another guest address, and was not already used in the
// current frame (older frames remain GPU-safe via RetireImage + kFramesInFlight).
[[nodiscard]] constexpr bool CanSupersedeDynamicTextureVersion(bool isReplacement, bool isUpscaled,
                                                               uint32_t entryPhysicalAddress,
                                                               uint32_t targetPhysicalAddress,
                                                               uint64_t lastUsedFrame,
                                                               uint64_t currentFrame) noexcept {
    return !isReplacement && !isUpscaled && targetPhysicalAddress != 0U &&
           entryPhysicalAddress == targetPhysicalAddress && lastUsedFrame < currentFrame;
}

// Why a resident PICA texture entry is being retired from mTextures.
// Only genuine VRAM-budget / descriptor-cap / LRU evictions increment
// TexturesEvicted; intentional in-place HD pack / alpha-glyph font upgrades,
// pack toggles/switches, colour-transform reloads, and dynamic VRAM address
// superseding must not be misreported as VRAM pressure evictions.
enum class PicaTextureRetirementReason : uint8_t {
    BudgetEviction,
    InPlaceReplacementUpgrade,
    PackToggleOff,
    PackSwitchFallback,
    ColorTransformReload,
    DynamicAddressSupersede,
};

[[nodiscard]] constexpr bool CountsAsVramTextureEviction(PicaTextureRetirementReason reason) noexcept {
    return reason == PicaTextureRetirementReason::BudgetEviction;
}

// Per-address stability tracking for title-opt-in 2D world texture upscaling:
// - Waits until a world texture stays unchanged across multiple distinct frames
//   before queuing async CPU upscaling, so 1-frame transient or per-frame
//   rewritten animated VRAM atlases never enter the upscaler queue.
// - Marks an address dynamically rewritten whenever its content hash changes
//   again within kPicaWorldDynamicRewriteWindowFrames, excluding it until it
//   remains static across kPicaWorldDynamicCooldownFrames (allowing clean
//   recovery after level/area transitions that reuse the same guest address).
inline constexpr uint64_t kPicaWorldUpscaleMinStableFrames = 6U;
inline constexpr uint32_t kPicaWorldUpscaleMinObservedFrames = 4U;
inline constexpr uint64_t kPicaWorldDynamicRewriteWindowFrames = 90U;
inline constexpr uint64_t kPicaWorldDynamicCooldownFrames = 180U;

struct PicaAddressStability {
    uint64_t LastHash = 0U;
    uint64_t FirstSeenFrame = 0U;
    uint64_t LastSeenFrame = 0U;
    uint64_t LastChangeFrame = 0U;
    uint32_t ObservedFrames = 0U;
    uint32_t RapidChanges = 0U;
    bool Valid = false;
};

constexpr void ObservePicaAddressStability(PicaAddressStability& state, uint64_t contentHash,
                                           uint64_t frame) noexcept {
    if (!state.Valid) {
        state.Valid = true;
        state.LastHash = contentHash;
        state.FirstSeenFrame = frame;
        state.LastSeenFrame = frame;
        state.LastChangeFrame = frame;
        state.ObservedFrames = 1U;
        state.RapidChanges = 0U;
        return;
    }
    if (state.LastHash == contentHash) {
        if (frame > state.LastSeenFrame) {
            state.LastSeenFrame = frame;
            if (state.ObservedFrames < 0xFFFFFFFFU) {
                ++state.ObservedFrames;
            }
            if (state.RapidChanges > 0U && frame >= state.LastChangeFrame + kPicaWorldDynamicCooldownFrames) {
                state.RapidChanges = 0U;
            }
        }
        return;
    }
    if (frame <= state.LastChangeFrame + kPicaWorldDynamicRewriteWindowFrames) {
        if (state.RapidChanges < 0xFFFFFFFFU) {
            ++state.RapidChanges;
        }
    } else {
        state.RapidChanges = 0U;
    }
    state.LastHash = contentHash;
    state.FirstSeenFrame = frame;
    state.LastSeenFrame = frame;
    state.LastChangeFrame = frame;
    state.ObservedFrames = 1U;
}

[[nodiscard]] constexpr bool IsPicaAddressDynamic(const PicaAddressStability& state, uint64_t frame) noexcept {
    return state.Valid && state.RapidChanges > 0U &&
           frame < state.LastChangeFrame + kPicaWorldDynamicCooldownFrames;
}

[[nodiscard]] constexpr bool IsPicaAddressStableForWorldUpscale(const PicaAddressStability& state,
                                                                uint64_t contentHash, uint64_t frame) noexcept {
    if (!state.Valid || state.LastHash != contentHash || IsPicaAddressDynamic(state, frame)) {
        return false;
    }
    return state.ObservedFrames >= kPicaWorldUpscaleMinObservedFrames &&
           frame >= state.FirstSeenFrame + kPicaWorldUpscaleMinStableFrames;
}

// Dynamic high-churn texture-pack miss quarantine.
// Large guest VRAM atlases (e.g. an animated 1024x1024 ETC1A4 tileset)
// rewrite the same physical address with changing texels dozens of times per
// second. When a texture pack happens to hold even one static file with the
// same (width, height, format), the O(1) shape filter cannot reject it and
// every upload would otherwise force a full CPU decode + 4 MiB legacy hash.
// After >= kPicaPackQuarantineMissThreshold consecutive pack misses with
// changing content hashes inside kPicaPackQuarantineWindowFrames, quarantine
// that (PhysicalAddress, Width, Height, NativeFormat) key until Reset() (scene
// transition / pack reload) or a periodic kPicaPackQuarantineReprobeFrames
// safety probe.
inline constexpr uint32_t kPicaPackQuarantineMinTexels = 256U * 256U;
inline constexpr uint32_t kPicaPackQuarantineMissThreshold = 6U;
inline constexpr uint64_t kPicaPackQuarantineWindowFrames = 60U;
inline constexpr uint64_t kPicaPackQuarantineReprobeFrames = 300U;
inline constexpr size_t kPicaPackQuarantineCapacity = 64U;

struct PicaPackQuarantineKey {
    uint32_t PhysicalAddress = 0U;
    uint16_t Width = 0U;
    uint16_t Height = 0U;
    uint8_t NativeFormat = 0U;

    bool operator==(const PicaPackQuarantineKey&) const noexcept = default;
};

struct PicaPackQuarantineEntry {
    PicaPackQuarantineKey Key{};
    uint64_t LastContentHash = 0U;
    uint64_t WindowStartFrame = 0U;
    uint64_t LastMissFrame = 0U;
    uint64_t LastProbeFrame = 0U;
    uint32_t ConsecutiveMisses = 0U;
    bool Quarantined = false;
    bool Valid = false;
};

struct PicaPackMissQuarantine {
    std::array<PicaPackQuarantineEntry, kPicaPackQuarantineCapacity> Entries{};

    static constexpr bool Eligible(const PicaPackQuarantineKey& key) noexcept {
        return key.PhysicalAddress != 0U &&
               static_cast<uint32_t>(key.Width) * static_cast<uint32_t>(key.Height) >=
                   kPicaPackQuarantineMinTexels;
    }

    constexpr void Reset() noexcept {
        Entries.fill({});
    }

    [[nodiscard]] constexpr bool ShouldSkipPackLookup(const PicaPackQuarantineKey& key,
                                                      uint64_t frame) const noexcept {
        if (!Eligible(key)) {
            return false;
        }
        for (const PicaPackQuarantineEntry& entry : Entries) {
            if (entry.Valid && entry.Key == key) {
                if (!entry.Quarantined) {
                    return false;
                }
                return frame < entry.LastProbeFrame + kPicaPackQuarantineReprobeFrames;
            }
        }
        return false;
    }

    constexpr void RecordHit(const PicaPackQuarantineKey& key) noexcept {
        if (!Eligible(key)) {
            return;
        }
        for (PicaPackQuarantineEntry& entry : Entries) {
            if (entry.Valid && entry.Key == key) {
                entry = {};
                return;
            }
        }
    }

    constexpr void RecordMiss(const PicaPackQuarantineKey& key, uint64_t contentHash,
                              uint64_t frame) noexcept {
        if (!Eligible(key)) {
            return;
        }
        size_t targetIdx = kPicaPackQuarantineCapacity;
        size_t freeIdx = kPicaPackQuarantineCapacity;
        size_t lruIdx = 0U;
        uint64_t lruFrame = ~0ULL;
        for (size_t i = 0U; i < kPicaPackQuarantineCapacity; ++i) {
            const PicaPackQuarantineEntry& entry = Entries[i];
            if (!entry.Valid) {
                if (freeIdx == kPicaPackQuarantineCapacity) {
                    freeIdx = i;
                }
                continue;
            }
            if (entry.Key == key) {
                targetIdx = i;
                break;
            }
            if (entry.LastMissFrame < lruFrame) {
                lruFrame = entry.LastMissFrame;
                lruIdx = i;
            }
        }
        if (targetIdx == kPicaPackQuarantineCapacity) {
            targetIdx = (freeIdx < kPicaPackQuarantineCapacity) ? freeIdx : lruIdx;
            Entries[targetIdx] = PicaPackQuarantineEntry{
                key, contentHash, frame, frame, frame, 1U, false, true,
            };
            return;
        }
        PicaPackQuarantineEntry& entry = Entries[targetIdx];
        if (entry.Quarantined) {
            entry.LastContentHash = contentHash;
            entry.LastMissFrame = frame;
            entry.LastProbeFrame = frame;
            return;
        }
        if (entry.LastContentHash == contentHash) {
            entry.LastMissFrame = frame;
            return;
        }
        entry.LastContentHash = contentHash;
        entry.LastMissFrame = frame;
        if (frame <= entry.WindowStartFrame + kPicaPackQuarantineWindowFrames) {
            if (entry.ConsecutiveMisses < 0xFFFFFFFFU) {
                ++entry.ConsecutiveMisses;
            }
            if (entry.ConsecutiveMisses >= kPicaPackQuarantineMissThreshold) {
                entry.Quarantined = true;
                entry.LastProbeFrame = frame;
            }
        } else {
            entry.WindowStartFrame = frame;
            entry.ConsecutiveMisses = 1U;
        }
    }

    // Immediately quarantines a confirmed dynamic atlas key (e.g. after a
    // single cold full-refresh pack miss on a large >= 1024x1024 unmipmapped
    // atlas) so area/stage entries never burn 6 consecutive full-atlas passes.
    constexpr void QuarantineImmediate(const PicaPackQuarantineKey& key, uint64_t contentHash,
                                       uint64_t frame) noexcept {
        if (!Eligible(key)) {
            return;
        }
        size_t targetIdx = kPicaPackQuarantineCapacity;
        size_t freeIdx = kPicaPackQuarantineCapacity;
        size_t lruIdx = 0U;
        uint64_t lruFrame = ~0ULL;
        for (size_t i = 0U; i < kPicaPackQuarantineCapacity; ++i) {
            const PicaPackQuarantineEntry& entry = Entries[i];
            if (!entry.Valid) {
                if (freeIdx == kPicaPackQuarantineCapacity) {
                    freeIdx = i;
                }
                continue;
            }
            if (entry.Key == key) {
                targetIdx = i;
                break;
            }
            if (entry.LastMissFrame < lruFrame) {
                lruFrame = entry.LastMissFrame;
                lruIdx = i;
            }
        }
        if (targetIdx == kPicaPackQuarantineCapacity) {
            targetIdx = (freeIdx < kPicaPackQuarantineCapacity) ? freeIdx : lruIdx;
        }
        Entries[targetIdx] = PicaPackQuarantineEntry{
            key, contentHash, frame, frame, frame, kPicaPackQuarantineMissThreshold, true, true,
        };
    }
};

// Pure pack-lookup gate for dirty-tile-eligible dynamic atlases.
// Guarantees that:
// 1) An already-active dirty-tile dynamic atlas is NEVER kicked out of
//    TryResolveDirtyTileDynamicAtlas for a periodic 300-frame quarantine
//    reprobe (avoiding back-to-back full-atlas GPU xBRZ stalls and LastRawValid
//    wipes every 5 seconds).
// 2) Sub-tile-ruled atlases enter dirty-tile directly on Frame 0 (per-cell HD
//    pack compositing replaces sub-tiles inside the dynamic atlas).
// 3) Large (>= 1024x1024) unmipmapped atlases or addresses already seen
//    mutating enter dirty-tile immediately on Frame 0, probing a legacy pack
//    at most ONCE on cold full refresh using the already-decoded RGBA8 staging
//    buffer instead of burning 6 consecutive full-atlas misses on area entry.
struct DirtyTilePackGateContext {
    bool PackActive = false;
    bool PackIndexReady = false;
    bool PackHasIndexedTextures = false;
    bool PackMayHaveAnyTexture = false;
    bool PackModernOnly = false;
    bool QuarantineSkipsLookup = false;
    bool HasActiveDirtySlot = false;
    bool HasSubTileRules = false;
    bool IsLargeUnmipmappedAtlas = false;
    bool AddrSeenMutating = false;
};

enum class DirtyTilePackGateDecision : uint8_t {
    EnterDirtyTileDirect = 0,
    ProbeModernThenDirtyTile = 1,
    EnterDirtyTileWithColdProbe = 2,
    FallbackStandardPackPath = 3,
};

[[nodiscard]] constexpr DirtyTilePackGateDecision PlanDirtyTileAtlasPackGate(
    const DirtyTilePackGateContext& ctx) noexcept {
    if (ctx.HasActiveDirtySlot) {
        return DirtyTilePackGateDecision::EnterDirtyTileDirect;
    }
    if (!ctx.PackActive) {
        return DirtyTilePackGateDecision::EnterDirtyTileDirect;
    }
    if (!ctx.PackIndexReady) {
        return ctx.HasSubTileRules
                   ? DirtyTilePackGateDecision::EnterDirtyTileDirect
                   : DirtyTilePackGateDecision::FallbackStandardPackPath;
    }
    if (!ctx.PackHasIndexedTextures || !ctx.PackMayHaveAnyTexture || ctx.QuarantineSkipsLookup) {
        return DirtyTilePackGateDecision::EnterDirtyTileDirect;
    }
    if (ctx.PackModernOnly) {
        return DirtyTilePackGateDecision::ProbeModernThenDirtyTile;
    }
    if (ctx.IsLargeUnmipmappedAtlas || ctx.AddrSeenMutating || ctx.HasSubTileRules) {
        return DirtyTilePackGateDecision::EnterDirtyTileWithColdProbe;
    }
    return DirtyTilePackGateDecision::FallbackStandardPackPath;
}

enum class PicaTextureUse : uint8_t {
    Color,       // RGBA8 image from the decoded mips
    Shadow2D,    // integer Shadow2D image: not in the first version (fallback)
    Disabled,    // PICA200 unit-0 disabled type (5..7): shader returns vec4(0.0)
    Unsupported, // a type the GL backend rejects too
};

[[nodiscard]] constexpr PicaTextureUse ClassifyPicaTexture(const Renderer3ds::PicaTextureView& texture) noexcept {
    if (texture.NativeType == 0U) {
        return PicaTextureUse::Color;
    }
    if (texture.Slot == 0U) {
        if (texture.NativeType == 2U) {
            return PicaTextureUse::Shadow2D;
        }
        if (texture.NativeType == 3U) {
            return PicaTextureUse::Color;
        }
        if (texture.NativeType >= 5U) {
            return PicaTextureUse::Disabled;
        }
    }
    return PicaTextureUse::Unsupported;
}

// The block height (in GOBs of 8 rows, as a power of two: DkTileSize) of a
// 2D block-linear image of `height` rows that deko3d's own size computation
// uses for level 0. dkImageLayoutInitialize picks the block from 1.5 times
// the height (8 rows: 12, two GOBs) and keeps it in the layout, but
// ImageLayout::calcLevelOffset shrinks it to the level's height (one GOB)
// when it sizes the storage, while copies (ImageInfo::fromImageView) and
// descriptors of level 0 use the unshrunk block. For heights 6 to 8 the two
// differ: the image's second column of GOBs (pixels 16 to 31 of RGBA8) lies
// past its storage, where the next image in the slab overwrites it. The world
// map's selected tab base (32x8) lost its right half that way. Passing this
// value as DkImageFlags_CustomTileSize makes all three use the same block; for
// every other height it equals deko3d's own choice.
[[nodiscard]] constexpr uint32_t PicaDekoTileHeightShift(uint32_t height) noexcept {
    const uint32_t gobs = (height + height / 2U + 7U) / 8U;
    uint32_t shift = gobs >= 16U ? 4U : gobs >= 8U ? 3U : gobs >= 4U ? 2U : gobs >= 2U ? 1U : 0U;
    while (shift > 0U && (8U << (shift - 1U)) >= height) {
        --shift;
    }
    return shift;
}

// deko3d's unshrunk choice (dkImageLayoutInitialize), for the tests.
[[nodiscard]] constexpr uint32_t PicaDekoDefaultTileHeightShift(uint32_t height) noexcept {
    const uint32_t gobs = (height + height / 2U + 7U) / 8U;
    return gobs >= 16U ? 4U : gobs >= 8U ? 3U : gobs >= 4U ? 2U : gobs >= 2U ? 1U : 0U;
}

struct PicaMipPlan {
    uint32_t Width = 0;
    uint32_t Height = 0;
    uint32_t Offset = 0; // in the staging block
    uint32_t Bytes = 0;
};

// Packed staging layout of a mip chain with `bytesPerPixel` in {1, 2, 4}, each
// level `alignment`-aligned. Returns total bytes (0 for invalid or oversized).
[[nodiscard]] inline uint32_t PlanPicaPackedMips(uint32_t width, uint32_t height, uint32_t levels,
                                                 uint32_t bytesPerPixel, uint32_t alignment,
                                                 std::array<PicaMipPlan, kMaxPicaMipLevels>& out) {
    if (width == 0U || height == 0U || levels == 0U || levels > kMaxPicaMipLevels || alignment == 0U ||
        (bytesPerPixel != 1U && bytesPerPixel != 2U && bytesPerPixel != 4U)) {
        return 0U;
    }
    uint64_t offset = 0U;
    for (uint32_t level = 0U; level < levels; ++level) {
        auto& mip = out[level];
        mip.Width = std::max(1U, width >> level);
        mip.Height = std::max(1U, height >> level);
        offset = (offset + alignment - 1U) / alignment * alignment;
        const uint64_t levelBytes = static_cast<uint64_t>(mip.Width) * mip.Height * bytesPerPixel;
        if (offset > 0xFFFFFFFFULL || levelBytes > 0xFFFFFFFFULL || offset + levelBytes > 0xFFFFFFFFULL) {
            return 0U;
        }
        mip.Offset = static_cast<uint32_t>(offset);
        mip.Bytes = static_cast<uint32_t>(levelBytes);
        offset += levelBytes;
    }
    return static_cast<uint32_t>(offset);
}

// deko3d DkImageFormat values for 4x4 block-compressed textures (verified by
// static_assert in gfx_deko3d_pica_resources.cpp against libnx deko3d.h).
inline constexpr uint32_t kDkImageFormatRgbBc1 = 56U;
inline constexpr uint32_t kDkImageFormatRgbaBc1 = 57U;
inline constexpr uint32_t kDkImageFormatRgbaBc3 = 59U;
inline constexpr uint32_t kDkImageFormatRgbBc1Srgb = 60U;
inline constexpr uint32_t kDkImageFormatRgbaBc1Srgb = 61U;
inline constexpr uint32_t kDkImageFormatRgbaBc3Srgb = 63U;
inline constexpr uint32_t kDkImageFormatRgbaBc7Unorm = 68U;
inline constexpr uint32_t kDkImageFormatRgbaBc7UnormSrgb = 69U;
inline constexpr uint32_t kDkImageFormatRgbEtc2 = 124U;
inline constexpr uint32_t kDkImageFormatRgbPtaEtc2 = 125U;
inline constexpr uint32_t kDkImageFormatRgbaEtc2 = 126U;
inline constexpr uint32_t kDkImageFormatRgbEtc2Srgb = 127U;
inline constexpr uint32_t kDkImageFormatRgbPtaEtc2Srgb = 128U;
inline constexpr uint32_t kDkImageFormatRgbaEtc2Srgb = 129U;

// True for 4x4 block-compressed DkImageFormat values where block-linear GOB
// height selection (PicaDekoTileHeightShift) operates on block rows
// `(height + 3) / 4` rather than texel rows `height`.
[[nodiscard]] constexpr bool IsBlockCompressed4x4DkFormat(uint32_t dkFormat) noexcept {
    switch (dkFormat) {
        case kDkImageFormatRgbBc1:
        case kDkImageFormatRgbaBc1:
        case kDkImageFormatRgbaBc3:
        case kDkImageFormatRgbBc1Srgb:
        case kDkImageFormatRgbaBc1Srgb:
        case kDkImageFormatRgbaBc3Srgb:
        case kDkImageFormatRgbaBc7Unorm:
        case kDkImageFormatRgbaBc7UnormSrgb:
        case kDkImageFormatRgbEtc2:
        case kDkImageFormatRgbPtaEtc2:
        case kDkImageFormatRgbaEtc2:
        case kDkImageFormatRgbEtc2Srgb:
        case kDkImageFormatRgbPtaEtc2Srgb:
        case kDkImageFormatRgbaEtc2Srgb: return true;
        default: return false;
    }
}

// Block-compressed (4x4) staging layout of a mip chain with `bytesPerBlock`
// in {8, 16} (BC1/ETC2 = 8 B, BC3/BC7 = 16 B), each level `alignment`-aligned.
// Returns total bytes (0 for invalid or oversized).
[[nodiscard]] inline uint32_t PlanPicaBlockCompressedMips(uint32_t width, uint32_t height, uint32_t levels,
                                                          uint32_t bytesPerBlock, uint32_t alignment,
                                                          std::array<PicaMipPlan, kMaxPicaMipLevels>& out) {
    if (width == 0U || height == 0U || levels == 0U || levels > kMaxPicaMipLevels || alignment == 0U ||
        (bytesPerBlock != 8U && bytesPerBlock != 16U)) {
        return 0U;
    }
    uint64_t offset = 0U;
    for (uint32_t level = 0U; level < levels; ++level) {
        auto& mip = out[level];
        mip.Width = std::max(1U, width >> level);
        mip.Height = std::max(1U, height >> level);
        offset = (offset + alignment - 1U) / alignment * alignment;
        const uint64_t blkW = (static_cast<uint64_t>(mip.Width) + 3ULL) / 4ULL;
        const uint64_t blkH = (static_cast<uint64_t>(mip.Height) + 3ULL) / 4ULL;
        const uint64_t levelBytes = blkW * blkH * static_cast<uint64_t>(bytesPerBlock);
        if (offset > 0xFFFFFFFFULL || levelBytes > 0xFFFFFFFFULL || offset + levelBytes > 0xFFFFFFFFULL) {
            return 0U;
        }
        mip.Offset = static_cast<uint32_t>(offset);
        mip.Bytes = static_cast<uint32_t>(levelBytes);
        offset += levelBytes;
    }
    return static_cast<uint32_t>(offset);
}

// RGBA8 staging layout of a mip chain, each level `alignment`-aligned.
// Returns the total bytes (0 for an empty or oversized chain).
[[nodiscard]] inline uint32_t PlanPicaRgba8Mips(uint32_t width, uint32_t height, uint32_t levels,
                                                uint32_t alignment, std::array<PicaMipPlan, kMaxPicaMipLevels>& out) {
    return PlanPicaPackedMips(width, height, levels, 4U, alignment, out);
}

// ---- descriptor slots -----------------------------------------------------

// Indices of a descriptor array. Slots below `reserved` are fixed (fallback
// images); freed slots are reused LIFO. A slot is freed only once nothing in
// flight can still read it (the caller's eviction keeps two frames).
template <uint32_t Capacity> class DescriptorSlots {
  public:
    explicit constexpr DescriptorSlots(uint32_t reserved = 0U) noexcept : mNext(std::min(reserved, Capacity)) {}

    // Capacity when full. Allocates fresh slots before recycling freed ones
    // in FIFO order so TIC descriptor slots have maximum reuse cooldown across
    // in-flight command buffers.
    [[nodiscard]] uint32_t Allocate() noexcept {
        if (mNext < Capacity) {
            return mNext++;
        }
        if (mFreeCount != 0U) {
            const uint32_t slot = mFree[mFreeHead];
            mFreeHead = (mFreeHead + 1U) % Capacity;
            --mFreeCount;
            return slot;
        }
        return Capacity;
    }

    void Free(uint32_t slot) noexcept {
        if (slot < mNext && mFreeCount < Capacity) {
            mFree[(mFreeHead + mFreeCount) % Capacity] = slot;
            ++mFreeCount;
        }
    }

    [[nodiscard]] uint32_t Live() const noexcept {
        return mNext - mFreeCount;
    }

  private:
    std::array<uint32_t, Capacity> mFree{};
    uint32_t mFreeHead = 0;
    uint32_t mFreeCount = 0;
    uint32_t mNext = 0;
};

// ---- slab sub-allocator ---------------------------------------------------

struct SlabAllocation {
    uint32_t SlabIndex = UINT32_MAX;
    uint32_t Offset = 0;
    uint32_t Size = 0;

    [[nodiscard]] constexpr bool Valid() const noexcept {
        return SlabIndex != UINT32_MAX && Size != 0U;
    }
};

// Sub-allocates aligned byte ranges out of fixed-size GPU memory slabs and
// coalesces freed neighbours on eviction so textures, LUTs, copy surfaces and
// cached geometry do not hit nvdrv/nvmap IPC per allocation.
class SlabPool {
  public:
    struct Range {
        uint32_t Offset = 0;
        uint32_t Size = 0;
    };

    explicit SlabPool(uint32_t defaultSlabBytes = 16U << 20) noexcept
        : mDefaultSlabBytes(std::max<uint32_t>(defaultSlabBytes, 4096U)) {}

    [[nodiscard]] uint32_t DefaultSlabBytes() const noexcept { return mDefaultSlabBytes; }
    [[nodiscard]] size_t SlabCount() const noexcept { return mSlabs.size(); }
    [[nodiscard]] size_t ActiveSlabCount() const noexcept { return mActiveSlabs; }
    [[nodiscard]] uint64_t LiveBytes() const noexcept { return mLiveBytes; }
    [[nodiscard]] uint64_t TotalCapacityBytes() const noexcept { return mTotalCapacityBytes; }
    [[nodiscard]] uint64_t FreeBytes() const noexcept {
        return mTotalCapacityBytes > mLiveBytes ? (mTotalCapacityBytes - mLiveBytes) : 0U;
    }

    [[nodiscard]] bool IsSlabActive(uint32_t slabIndex) const noexcept {
        return slabIndex < mSlabs.size() && mSlabs[slabIndex].Active;
    }

    [[nodiscard]] bool IsSlabEmpty(uint32_t slabIndex) const noexcept {
        if (slabIndex >= mSlabs.size()) {
            return false;
        }
        const Slab& slab = mSlabs[slabIndex];
        return slab.Active && slab.Free.size() == 1U &&
               slab.Free[0].Offset == 0U && slab.Free[0].Size == slab.Capacity;
    }

    bool ReclaimEmptySlab(uint32_t slabIndex) noexcept {
        if (!IsSlabEmpty(slabIndex)) {
            return false;
        }
        Slab& slab = mSlabs[slabIndex];
        mTotalCapacityBytes -= std::min<uint64_t>(mTotalCapacityBytes, slab.Capacity);
        slab.Active = false;
        slab.Capacity = 0U;
        slab.Free.clear();
        if (mActiveSlabs != 0U) {
            --mActiveSlabs;
        }
        return true;
    }

    uint32_t AddSlab(uint32_t slabBytes = 0U) {
        const uint32_t capacity = slabBytes != 0U ? slabBytes : mDefaultSlabBytes;
        for (uint32_t slabIndex = 0U; slabIndex < mSlabs.size(); ++slabIndex) {
            if (!mSlabs[slabIndex].Active) {
                Slab& slab = mSlabs[slabIndex];
                slab.Active = true;
                slab.Capacity = capacity;
                slab.Free.clear();
                slab.Free.push_back({0U, capacity});
                ++mActiveSlabs;
                mTotalCapacityBytes += capacity;
                return slabIndex;
            }
        }
        Slab slab;
        slab.Active = true;
        slab.Capacity = capacity;
        slab.Free.push_back({0U, capacity});
        mSlabs.push_back(std::move(slab));
        ++mActiveSlabs;
        mTotalCapacityBytes += capacity;
        return static_cast<uint32_t>(mSlabs.size() - 1U);
    }

    [[nodiscard]] SlabAllocation TryAllocate(uint32_t size, uint32_t alignment) {
        if (size == 0U) {
            return {};
        }
        alignment = std::max<uint32_t>(alignment, 1U);
        for (uint32_t slabIndex = 0U; slabIndex < mSlabs.size(); ++slabIndex) {
            if (!mSlabs[slabIndex].Active) {
                continue;
            }
            auto& freeList = mSlabs[slabIndex].Free;
            for (size_t i = 0U; i < freeList.size(); ++i) {
                const Range range = freeList[i];
                const uint64_t aligned =
                    (static_cast<uint64_t>(range.Offset) + alignment - 1U) / alignment * alignment;
                const uint64_t end = static_cast<uint64_t>(range.Offset) + range.Size;
                if (aligned + size > end) {
                    continue;
                }
                const uint32_t headPad = static_cast<uint32_t>(aligned - range.Offset);
                const uint32_t tailRem = static_cast<uint32_t>(end - (aligned + size));
                if (headPad != 0U && tailRem != 0U) {
                    freeList[i] = {range.Offset, headPad};
                    freeList.insert(freeList.begin() + static_cast<std::ptrdiff_t>(i + 1U),
                                    {static_cast<uint32_t>(aligned + size), tailRem});
                } else if (headPad != 0U) {
                    freeList[i] = {range.Offset, headPad};
                } else if (tailRem != 0U) {
                    freeList[i] = {static_cast<uint32_t>(aligned + size), tailRem};
                } else {
                    freeList.erase(freeList.begin() + static_cast<std::ptrdiff_t>(i));
                }
                mLiveBytes += size;
                return {slabIndex, static_cast<uint32_t>(aligned), size};
            }
        }
        return {};
    }

    void Free(SlabAllocation alloc) {
        if (!alloc.Valid() || alloc.SlabIndex >= mSlabs.size()) {
            return;
        }
        mLiveBytes -= std::min<uint64_t>(mLiveBytes, alloc.Size);
        auto& freeList = mSlabs[alloc.SlabIndex].Free;
        const auto pos = std::lower_bound(
            freeList.begin(), freeList.end(), alloc.Offset,
            [](const Range& r, uint32_t offset) { return r.Offset < offset; });
        auto inserted = freeList.insert(pos, {alloc.Offset, alloc.Size});
        if (inserted != freeList.begin()) {
            auto prev = inserted - 1;
            if (prev->Offset + prev->Size == inserted->Offset) {
                prev->Size += inserted->Size;
                inserted = freeList.erase(inserted) - 1;
            }
        }
        if (inserted + 1 != freeList.end()) {
            auto next = inserted + 1;
            if (inserted->Offset + inserted->Size == next->Offset) {
                inserted->Size += next->Size;
                freeList.erase(next);
            }
        }
    }

    void Clear() noexcept {
        mSlabs.clear();
        mActiveSlabs = 0U;
        mLiveBytes = 0U;
        mTotalCapacityBytes = 0U;
    }

  private:
    struct Slab {
        bool Active = false;
        uint32_t Capacity = 0;
        std::vector<Range> Free;
    };
    uint32_t mDefaultSlabBytes = 16U << 20;
    std::vector<Slab> mSlabs;
    size_t mActiveSlabs = 0U;
    uint64_t mLiveBytes = 0U;
    uint64_t mTotalCapacityBytes = 0U;
};

// Coalesces per-mesh CPU cache flushes within a CpuCached geometry slab into
// one flush per contiguous dirty chunk run before queue submit, avoiding
// hundreds of redundant full data synchronization barriers on area-load bursts
// while still skipping large clean gaps between disjoint allocations.
template <uint32_t kSlabBytes = 16U << 20, uint32_t kChunkShift = 16U>
class SlabDirtyTracker {
  public:
    static constexpr uint32_t kChunkBytes = 1U << kChunkShift;
    static constexpr uint32_t kChunkCount = kSlabBytes >> kChunkShift;
    static constexpr size_t kWordCount = (kChunkCount + 63U) / 64U;
    static_assert((kSlabBytes & (kChunkBytes - 1U)) == 0U && kChunkCount > 0U);

    void Mark(uint32_t offset, uint32_t end) noexcept {
        if (offset >= kSlabBytes) {
            return;
        }
        const uint32_t clampedEnd = std::min<uint32_t>(end, kSlabBytes);
        if (clampedEnd <= offset) {
            return;
        }
        const uint32_t firstChunk = offset >> kChunkShift;
        const uint32_t lastChunk = (clampedEnd - 1U) >> kChunkShift;
        for (uint32_t chunk = firstChunk; chunk <= lastChunk; ++chunk) {
            mChunkBits[chunk >> 6U] |= (1ULL << (chunk & 63U));
        }
        if (offset < mDirtyMin) {
            mDirtyMin = offset;
        }
        if (clampedEnd > mDirtyMax) {
            mDirtyMax = clampedEnd;
        }
    }

    [[nodiscard]] bool Dirty() const noexcept { return mDirtyMin < mDirtyMax; }

    void Reset() noexcept {
        mChunkBits.fill(0U);
        mDirtyMin = ~0U;
        mDirtyMax = 0U;
    }

    template <typename FlushFn>
    void FlushAndReset(FlushFn&& flushSpan) noexcept(noexcept(flushSpan(0U, 0U))) {
        if (mDirtyMin >= mDirtyMax) {
            Reset();
            return;
        }
        const uint32_t dirtyMin = mDirtyMin;
        const uint32_t dirtyMax = mDirtyMax;
        uint32_t runStart = kChunkCount;
        for (uint32_t chunk = 0U; chunk <= kChunkCount; ++chunk) {
            const bool set =
                chunk < kChunkCount && ((mChunkBits[chunk >> 6U] & (1ULL << (chunk & 63U))) != 0U);
            if (set) {
                if (runStart == kChunkCount) {
                    runStart = chunk;
                }
            } else if (runStart < kChunkCount) {
                const uint32_t rawStart = runStart * kChunkBytes;
                const uint32_t rawEnd = chunk * kChunkBytes;
                const uint32_t start = std::max(rawStart, dirtyMin);
                const uint32_t end = std::min(rawEnd, dirtyMax);
                if (end > start) {
                    flushSpan(start, end - start);
                }
                runStart = kChunkCount;
            }
        }
        Reset();
    }

  private:
    std::array<uint64_t, kWordCount> mChunkBits{};
    uint32_t mDirtyMin = ~0U;
    uint32_t mDirtyMax = 0U;
};

// ---- vertices -------------------------------------------------------------

constexpr uint32_t kPicaVertexAttributeCount = 16U;
// Vertex buffer slot of the constant (0, 0, 0, 1) every absent attribute
// reads, like a disabled GL attribute array; PICA bindings stay below it.
constexpr uint32_t kPicaConstantVertexBinding = 15U;

// Words deko3d 0.5.0's dkCmdBufBindVtxBuffers writes past what it reserved
// (reserve(5 * n), two 3-word commands per buffer).
[[nodiscard]] constexpr uint32_t DekoBindVtxBuffersOverrunWords(uint32_t buffers) noexcept {
    return buffers * 6U - buffers * 5U;
}
// Left unused after every piece of command memory fed to the command buffer.
// deko3d 0.5.0's dkCmdBufBindVtxBuffers reserves 5 words per buffer and writes
// 6 (two 3-word commands), and a user DkCmdBuf has no reserved words: binding
// our 16 buffers near the end of a chunk wrote up to 16 words past it, into
// the start of the next chunk, which later commands then overwrote. The GPU
// read those (p6d-p6j: "GPU rejected command list", and a method error on
// VertexArrayLimit[14] whose value was an IndependentBlend header).
constexpr uint32_t kCommandGuardBytes = 4U << 10;
static_assert(kCommandGuardBytes >= DekoBindVtxBuffersOverrunWords(kPicaVertexAttributeCount) * 4U);

constexpr uint32_t kPicaVertexStreamAlignment = 16U;

enum class PicaAttributeKind : uint8_t {
    Constant, // absent: the constant buffer
    SignedByte,
    UnsignedByte,
    SignedShort,
    Float,
};

struct PicaAttributePlan {
    PicaAttributeKind Kind = PicaAttributeKind::Constant;
    uint8_t Components = 4;
    uint8_t Binding = kPicaConstantVertexBinding;
    uint16_t Offset = 0;
};

struct PicaVertexPlan {
    std::array<PicaAttributePlan, kPicaVertexAttributeCount> Attributes{};
    // Offset of each binding's bytes in the draw's stream block.
    std::array<uint32_t, kPicaVertexAttributeCount> BindingOffset{};
    std::array<uint16_t, kPicaVertexAttributeCount> BindingStride{};
    std::array<bool, kPicaVertexAttributeCount> BindingPerInstance{};
    uint16_t BindingMask = 0;
    uint16_t AttributeMask = 0;
    // Compact constant-attribute slot right after the highest active binding
    // so RecordPicaDraw binds ActiveBufferCount (typically 2-3) instead of 16.
    uint8_t CompactConstantBinding = 0;
    uint8_t ActiveBufferCount = 1;
    uint32_t StreamBytes = 0;
    const char* Error = nullptr;
};

[[nodiscard]] constexpr PicaAttributeKind ToPicaAttributeKind(Renderer3ds::PicaVertexFormat format) noexcept {
    switch (format) {
        case Renderer3ds::PicaVertexFormat::SignedByte: return PicaAttributeKind::SignedByte;
        case Renderer3ds::PicaVertexFormat::UnsignedByte: return PicaAttributeKind::UnsignedByte;
        case Renderer3ds::PicaVertexFormat::SignedShort: return PicaAttributeKind::SignedShort;
        case Renderer3ds::PicaVertexFormat::Float: return PicaAttributeKind::Float;
    }
    return PicaAttributeKind::Constant;
}

// False (with Error) on what the GL backend rejects as invalid.
[[nodiscard]] inline bool PlanPicaVertices(std::span<const Renderer3ds::PicaVertexBindingView> bindings,
                                           std::span<const Renderer3ds::PicaVertexAttributeView> attributes,
                                           PicaVertexPlan& plan) {
    plan = {};
    uint64_t offset = 0U;
    for (const auto& binding : bindings) {
        if (binding.Binding >= kPicaConstantVertexBinding || binding.ByteStride == 0U || binding.Bytes.empty()) {
            plan.Error = "PICA vertex binding is invalid";
            return false;
        }
        // A repeated binding keeps its last bytes, as in the GL backend.
        plan.BindingMask |= static_cast<uint16_t>(1U << binding.Binding);
        offset = (offset + kPicaVertexStreamAlignment - 1U) / kPicaVertexStreamAlignment * kPicaVertexStreamAlignment;
        plan.BindingOffset[binding.Binding] = static_cast<uint32_t>(offset);
        plan.BindingStride[binding.Binding] = binding.ByteStride;
        plan.BindingPerInstance[binding.Binding] = binding.PerInstance;
        offset += binding.Bytes.size();
        if (offset > 0x7FFFFFFFULL) {
            plan.Error = "PICA vertex streams too large";
            return false;
        }
    }
    plan.StreamBytes = static_cast<uint32_t>(offset);
    for (const auto& attribute : attributes) {
        if (attribute.Location >= kPicaVertexAttributeCount || attribute.Binding >= kPicaVertexAttributeCount ||
            attribute.ComponentCount == 0U || attribute.ComponentCount > 4U) {
            plan.Error = "PICA vertex attribute is invalid";
            return false;
        }
        if ((plan.BindingMask & (1U << attribute.Binding)) == 0U) {
            plan.Error = "PICA vertex attribute has no binding";
            return false;
        }
        // DkVtxAttribState::offset has 14 bits.
        if (attribute.ByteOffset >= (1U << 14U)) {
            plan.Error = "PICA vertex attribute offset too large";
            return false;
        }
        auto& slot = plan.Attributes[attribute.Location];
        slot.Kind = ToPicaAttributeKind(attribute.Format);
        slot.Components = attribute.ComponentCount;
        slot.Binding = attribute.Binding;
        slot.Offset = attribute.ByteOffset;
        plan.AttributeMask |= static_cast<uint16_t>(1U << attribute.Location);
    }
    const uint32_t nextBinding = plan.BindingMask == 0U
                                     ? 0U
                                     : (32U - static_cast<uint32_t>(std::countl_zero(uint32_t{plan.BindingMask})));
    plan.CompactConstantBinding = static_cast<uint8_t>(std::min<uint32_t>(nextBinding, kPicaConstantVertexBinding));
    const bool allAttributesPresent = (plan.AttributeMask & 0xFFFFU) == 0xFFFFU;
    plan.ActiveBufferCount = static_cast<uint8_t>(
        allAttributesPresent ? std::max<uint32_t>(nextBinding, 1U) : (uint32_t{plan.CompactConstantBinding} + 1U));
    return true;
}

// ---- uniforms -------------------------------------------------------------

// deko3d uniform buffers: 256-byte aligned addresses, at most 64 KiB bound.
constexpr uint32_t kDekoUniformAlignment = 0x100U;
constexpr uint32_t kDekoUniformMaxBytes = 0x10000U;

[[nodiscard]] constexpr uint32_t PicaUniformBindBytes(size_t bytes) noexcept {
    const uint64_t aligned = (static_cast<uint64_t>(bytes) + kDekoUniformAlignment - 1U) / kDekoUniformAlignment *
                             kDekoUniformAlignment;
    return static_cast<uint32_t>(std::min<uint64_t>(aligned, kDekoUniformMaxBytes));
}

// ---- window swapchain and present latency defaults -------------------------

// Default Switch swapchain depth (3 images instead of 4 cuts one full frame of
// worst-case nwindow FIFO queue depth). Existing SD cards that still hold the
// legacy kit default "4" in config/deko3d_swapchain_images automatically adopt
// 3 unless config/deko3d_swapchain_4 explicitly opts back into 4 images for A/B
// comparison. Explicit "2" or "3" in config/deko3d_swapchain_images is always
// honoured.
constexpr uint32_t kDefaultDeko3dSwapchainImages = 3U;
constexpr uint32_t kMinDeko3dSwapchainImages = 2U;
constexpr uint32_t kMaxDeko3dSwapchainImages = 4U;

[[nodiscard]] constexpr std::string_view TrimAsciiWhitespace(std::string_view text) noexcept {
    while (!text.empty() &&
           (text.front() == ' ' || text.front() == '\t' || text.front() == '\r' || text.front() == '\n')) {
        text.remove_prefix(1U);
    }
    while (!text.empty() &&
           (text.back() == ' ' || text.back() == '\t' || text.back() == '\r' || text.back() == '\n')) {
        text.remove_suffix(1U);
    }
    return text;
}

[[nodiscard]] constexpr uint32_t ResolveDeko3dSwapchainImages(bool countPresent, std::string_view countText,
                                                              bool forceFourPresent, std::string_view forceFourText,
                                                              bool* ignoredLegacyFourOut = nullptr) noexcept {
    if (ignoredLegacyFourOut != nullptr) {
        *ignoredLegacyFourOut = false;
    }
    if (forceFourPresent) {
        const std::string_view trimmedForce = TrimAsciiWhitespace(forceFourText);
        if (trimmedForce.empty() || trimmedForce.front() != '0') {
            return kMaxDeko3dSwapchainImages;
        }
    }
    if (countPresent) {
        const std::string_view trimmed = TrimAsciiWhitespace(countText);
        uint32_t count = 0U;
        bool hasDigits = false;
        for (const char c : trimmed) {
            if (c < '0' || c > '9') {
                break;
            }
            hasDigits = true;
            count = count * 10U + static_cast<uint32_t>(c - '0');
            if (count > 100U) {
                break;
            }
        }
        if (hasDigits) {
            if (count >= kMinDeko3dSwapchainImages && count <= kDefaultDeko3dSwapchainImages) {
                return count;
            }
            if (count == kMaxDeko3dSwapchainImages) {
                if (ignoredLegacyFourOut != nullptr) {
                    *ignoredLegacyFourOut = true;
                }
                return kDefaultDeko3dSwapchainImages;
            }
        }
    }
    return kDefaultDeko3dSwapchainImages;
}

// config/deko3d_window_compression: off by default so dkQueuePresentImage skips
// its hidden full-screen GPU decompression pass after the frame's last
// timestamp; "1" re-enables for A/B comparison.
[[nodiscard]] constexpr bool ResolveDeko3dWindowCompression(bool filePresent, std::string_view text) noexcept {
    if (!filePresent) {
        return false;
    }
    const std::string_view trimmed = TrimAsciiWhitespace(text);
    return !trimmed.empty() && trimmed.front() == '1';
}

// config/deko3d_fb_compression: lossless Maxwell GM20B ROP CBC compression for
// dedicated-DkMemBlock top-screen targets (never shared mImageSlabs). After
// unified DkBarrier_Full + Image GPU-only ROP->TEX barriers (zero L2Cache
// flush) and unconditional pre-submit WFI, lossless CBC incurs zero extra
// barrier overhead on handheld 1x while cutting 720p/SMAA/FXAA/post-FX DRAM
// bandwidth alongside docked and MSAA.
// - absent / "1" / empty: DockedOnly (default enabled for all dedicated
//   top-screen Color, FxaaAlt, and non-sampled Depth targets across docked,
//   handheld MSAA, and handheld 1x; MailboxImage remains docked-or-MSAA).
// - "0": Off (explicit disable everywhere).
// - "force" / "all" / "2": ForceAll (also forces MailboxImage on handheld 1x).
enum class Deko3dFbCompressionMode : uint8_t {
    Off = 0,
    DockedOnly = 1,
    ForceAll = 2,
};

[[nodiscard]] constexpr Deko3dFbCompressionMode ParseDeko3dFbCompressionMode(bool filePresent,
                                                                             std::string_view text) noexcept {
    if (!filePresent) {
        return Deko3dFbCompressionMode::DockedOnly;
    }
    const std::string_view trimmed = TrimAsciiWhitespace(text);
    if (trimmed.empty()) {
        return Deko3dFbCompressionMode::DockedOnly;
    }
    if (trimmed.front() == '0') {
        return Deko3dFbCompressionMode::Off;
    }
    if (trimmed.front() == '1') {
        return Deko3dFbCompressionMode::DockedOnly;
    }
    if (trimmed.front() == '2' || trimmed == "force" || trimmed == "all" ||
        trimmed == "FORCE" || trimmed == "ALL") {
        return Deko3dFbCompressionMode::ForceAll;
    }
    return Deko3dFbCompressionMode::Off;
}

[[nodiscard]] constexpr bool ResolveDeko3dFbCompression(bool filePresent, std::string_view text) noexcept {
    return ParseDeko3dFbCompressionMode(filePresent, text) != Deko3dFbCompressionMode::Off;
}

// Surface allocation role for GM20B HwCompression eligibility. Shared-slab
// surfaces (mImageSlabs) must NEVER enable HwCompression so nvAddressSpaceModify
// never aliases 0xDB (C32_2CRA) and 0xFE (Generic_16BX2) physical pages inside
// one slab. Only dedicated-DkMemBlock top-screen Color/FxaaAlt targets (and
// dedicated-block mailbox images when explicitly opted in) are eligible.
enum class Deko3dImageSurfaceRole : uint8_t {
    TopScreenDedicatedTarget = 0,
    TopScreenDedicatedFxaaAlt = 1,
    NonTopDedicatedTarget = 2,
    SharedSlabDisplay = 3,
    SharedSlabDirectRttSnapshot = 4,
    SharedSlabCopySurface = 5,
    MailboxImage = 6,
};

[[nodiscard]] constexpr bool ResolveDeko3dSurfaceHwCompression(Deko3dFbCompressionMode mode,
                                                               bool docked,
                                                               bool abCycleToggled,
                                                               Deko3dImageSurfaceRole role,
                                                               uint8_t msaaSamples = 1U) noexcept {
    switch (role) {
    case Deko3dImageSurfaceRole::TopScreenDedicatedTarget:
    case Deko3dImageSurfaceRole::TopScreenDedicatedFxaaAlt: {
        if (mode == Deko3dFbCompressionMode::ForceAll) {
            return !abCycleToggled;
        }
        const bool base = mode == Deko3dFbCompressionMode::DockedOnly;
        return base != abCycleToggled;
    }
    case Deko3dImageSurfaceRole::MailboxImage:
        return mode == Deko3dFbCompressionMode::ForceAll ||
               (mode == Deko3dFbCompressionMode::DockedOnly && (docked || msaaSamples > 1U));
    case Deko3dImageSurfaceRole::NonTopDedicatedTarget:
    case Deko3dImageSurfaceRole::SharedSlabDisplay:
    case Deko3dImageSurfaceRole::SharedSlabDirectRttSnapshot:
    case Deko3dImageSurfaceRole::SharedSlabCopySurface:
        return false;
    }
    return false;
}

// Dedicated top-screen Z24S8 depth / DepthMsaa HwCompression policy:
// Maxwell CBC depth compression (Z24S8_2CZ / Z24S8_MS4_2CZ) cuts MSAA depth
// clear and bandwidth cost dramatically, and is safe whenever the depth target
// is never sampled via TEX (i.e. !depthSamplingEnabled: no Depth AO and no
// depth-attenuated CAS). Any runtime toggle that enables depth sampling retires
// compressed depth targets and recreates them uncompressed before TEX binds.
[[nodiscard]] constexpr bool ResolveDeko3dDepthHwCompression(Deko3dFbCompressionMode mode,
                                                             bool docked,
                                                             bool abCycleToggled,
                                                             bool depthSamplingEnabled,
                                                             bool isTopScreenTarget,
                                                             uint8_t msaaSamples = 1U) noexcept {
    if (!isTopScreenTarget || depthSamplingEnabled) {
        return false;
    }
    return ResolveDeko3dSurfaceHwCompression(mode, docked, abCycleToggled,
                                             Deko3dImageSurfaceRole::TopScreenDedicatedTarget,
                                             msaaSamples);
}

// Boot-time HD texture pack prewarm hold policy for the main render loop.
// Early pack indexing & decoding already run concurrently during host/renderer
// init (~1.5-2.0 s before the first main-loop frame). Once the pack index is
// ready, bound any extra blocking hold to <= 250 ms so large 4K packs never
// stall cold boot for 2.5 s; remaining blocking/background UI seeds continue
// decoding at high worker priority across Switch cores 1|2 during the guest's
// own boot/logo sequence before Title/File Select draws. While the pack index
// itself is still finishing (cold uncached scan), allow up to 600 ms.
inline constexpr int64_t kBootPackPrewarmMaxHoldMs = 250;
inline constexpr int64_t kBootPackPrewarmIndexMaxHoldMs = 600;

[[nodiscard]] constexpr bool ShouldHoldBootForTexturePackPrewarm(int64_t elapsedMs,
                                                                 bool prewarmInProgress,
                                                                 uint32_t packDone,
                                                                 uint32_t packTotal,
                                                                 bool indexReady) noexcept {
    if (!prewarmInProgress) {
        return false;
    }
    const int64_t budgetMs = indexReady ? kBootPackPrewarmMaxHoldMs : kBootPackPrewarmIndexMaxHoldMs;
    return elapsedMs < budgetMs && (packTotal == 0U || packDone < packTotal);
}

// Fixed-capacity, allocation-free ring buffer recording recent Deko3D GPU
// checkpoints so first-time queue error-state detection logs an exact trail of
// recent operations without needing sync_check enabled.
struct Deko3dCheckpointEntry {
    const char* What = nullptr;
    uint64_t A = 0U;
    uint64_t B = 0U;
    uint64_t Frame = 0U;
    uint64_t Submit = 0U;
};

template <size_t Capacity = 16U>
class Deko3dCheckpointRing {
  public:
    static_assert(Capacity > 0U && (Capacity & (Capacity - 1U)) == 0U, "Capacity must be a power of two");

    constexpr void Reset() noexcept {
        mEntries = {};
        mWriteCount = 0U;
    }

    constexpr void Push(const char* what, uint64_t a, uint64_t b, uint64_t frame, uint64_t submit) noexcept {
        mEntries[mWriteCount & (Capacity - 1U)] = {what, a, b, frame, submit};
        ++mWriteCount;
    }

    [[nodiscard]] constexpr size_t Size() const noexcept {
        return mWriteCount < Capacity ? static_cast<size_t>(mWriteCount) : Capacity;
    }

    [[nodiscard]] constexpr uint64_t TotalCount() const noexcept { return mWriteCount; }

    // 0 = oldest retained entry, Size() - 1 = most recent entry.
    [[nodiscard]] constexpr Deko3dCheckpointEntry At(size_t index) const noexcept {
        const size_t count = Size();
        if (index >= count) {
            return {};
        }
        const uint64_t start = mWriteCount - count;
        return mEntries[(start + index) & (Capacity - 1U)];
    }

  private:
    std::array<Deko3dCheckpointEntry, Capacity> mEntries{};
    uint64_t mWriteCount = 0U;
};

// GM20B ROP -> TEX barrier mode: ALWAYS upgrade to DkBarrier_Full + Image | L2Cache.
// Hardware traces proved that even with HwCompression OFF, libdeko3d's
// DkBarrier_Fragments + L2Cache emits an un-WFI'd Subch-6 MemOpB(L2SysmemInvalidate)
// that races live 3D ROP writes in exact 128/256-texel Maxwell L2/GOB tiles.
[[nodiscard]] constexpr bool ShouldUseFullRopToTexBarrier(bool targetHwCompressed,
                                                          bool extraFullReason) noexcept {
    (void)targetHwCompressed;
    (void)extraFullReason;
    return true;
}

// Pre-submit WFI guard: emit DkBarrier_Full unconditionally before
// dkCmdBufFinishList / dkQueueFlush whenever ANY 3D draw or render-target clear
// occurred since the last full barrier (compressed OR uncompressed), so
// libdeko3d Queue::postSubmitFlush()'s un-WFI'd Subch-6 MemOpB(L2SysmemInvalidate)
// can never race live Maxwell 3D ROP writes.
[[nodiscard]] constexpr bool ShouldEmitPreSubmitRenderBarrier(bool renderTargetDirty) noexcept {
    return renderTargetDirty;
}

[[nodiscard]] constexpr bool ShouldEmitPreSubmitCompressedBarrier(bool compressedTargetDirty) noexcept {
    return ShouldEmitPreSubmitRenderBarrier(compressedTargetDirty);
}

// Any DRS change (shrink OR grow) must full-clear FxaaAltView behind
// DkBarrier_Full so compressed CBC tags and unaligned edge bands stay coherent
// across Color <-> FxaaAlt ping-pong swaps.
[[nodiscard]] constexpr bool ShouldClearFxaaAltOnDrsChange(float chosenScale,
                                                           float previousScale,
                                                           bool hasFxaaAlt) noexcept {
    return hasFxaaAlt && chosenScale != previousScale;
}

// 2D engine (FERMI_TWOD_A, Subch 3) blits reading a 3D ROP target (Subch 0)
// always emit DkBarrier_Full + Image | L2Cache unconditionally on GM20B so
// cross-subchannel reads never race live ROP writes on uncompressed or
// compressed targets.
[[nodiscard]] constexpr bool ShouldEmit2dBlitPreBarrier(bool sourceHwCompressed,
                                                        bool blitBarrierConfig) noexcept {
    (void)sourceHwCompressed;
    (void)blitBarrierConfig;
    return true;
}

// Mirror of deko3d.h DkBarrier / DkInvalidateFlags values used by PICA
// resource-upload invalidation barriers (static_asserted on __SWITCH__).
inline constexpr uint32_t kDekoBarrierNone = 0U;
inline constexpr uint32_t kDekoBarrierFragments = 2U;
inline constexpr uint32_t kDekoBarrierPrimitives = 3U;
inline constexpr uint32_t kDekoBarrierFull = 4U;

inline constexpr uint32_t kDekoInvalidateImage = 1U << 0;
inline constexpr uint32_t kDekoInvalidateShader = 1U << 1;
inline constexpr uint32_t kDekoInvalidateDescriptors = 1U << 2;
inline constexpr uint32_t kDekoInvalidateZcull = 1U << 3;
inline constexpr uint32_t kDekoInvalidateL2Cache = 1U << 4;

// Default invalidation flags for mid-frame texture/LUT uploads and descriptor
// updates: mDevice->Stream and mDescriptors are CpuUncached|GpuCached (4 image
// or sampler descriptors share each 128B GM20B L2 cache line) and
// dkCmdBufCopyBufferToImage writes GpuCached images on the 2D/copy engine, so
// L2Cache MUST be invalidated alongside Image/Descriptors/Shader before any 3D
// draw samples newly uploaded textures or lighting LUTs.
inline constexpr uint32_t kDefaultPicaImageBarrierFlags =
    kDekoInvalidateImage | kDekoInvalidateDescriptors | kDekoInvalidateShader | kDekoInvalidateL2Cache;

struct PicaInvalidationBarrierPlan {
    uint32_t Mode = kDekoBarrierNone;
    uint32_t Flags = 0U;
};

[[nodiscard]] constexpr PicaInvalidationBarrierPlan PlanPicaInvalidationBarrier(
    bool leanBarriers, uint32_t imageBarrierMode, uint32_t imageBarrierFlags, bool beginFrame, bool descWritten,
    bool imageUploaded, bool geometryUploaded, bool codeWritten) noexcept {
    PicaInvalidationBarrierPlan plan{};
    if (!leanBarriers) {
        if (beginFrame || descWritten || imageUploaded) {
            plan.Mode = imageBarrierMode;
            plan.Flags |= imageBarrierFlags;
            if (beginFrame) {
                // Drain prior-frame TEX/scanout reads and L2 cache lines before
                // Frame N's first ROP clear/draw touches render targets.
                plan.Mode = kDekoBarrierFull;
                plan.Flags |= kDekoInvalidateImage | kDekoInvalidateL2Cache;
            }
        }
    } else {
        if (beginFrame) {
            // Drain prior-frame TEX/scanout/2D reads before this frame's ROP
            // writes/clears touch HwCompression render targets (once per frame).
            plan.Mode = kDekoBarrierFull;
            plan.Flags |= kDekoInvalidateImage | kDekoInvalidateDescriptors | kDekoInvalidateShader |
                          kDekoInvalidateL2Cache;
        }
        if (descWritten) {
            // Descriptor blocks are CpuUncached|GpuCached (4 descriptors per
            // 128B L2 line): invalidate L2 alongside TIC/TSC descriptor caches.
            plan.Flags |= kDekoInvalidateImage | kDekoInvalidateDescriptors | kDekoInvalidateL2Cache;
        }
        if (imageUploaded) {
            if (imageBarrierMode > plan.Mode) {
                plan.Mode = imageBarrierMode;
            }
            plan.Flags |= imageBarrierFlags;
        }
    }
    if (geometryUploaded) {
        plan.Flags |= kDekoInvalidateL2Cache;
    }
    if (codeWritten) {
        plan.Flags |= kDekoInvalidateShader | kDekoInvalidateL2Cache;
    }
    // Never pair DkBarrier_None with L2Cache, Shader, or Descriptor invalidation:
    // on GM20B, an un-barriered Subch-6 MemOpB(L2SysmemInvalidate) or shader/TIC
    // invalidate races with in-flight ROP/2D/TEX/shader work (for example when
    // cold-compile uber fallback or async compile completion loads code mid-frame).
    if ((plan.Flags & (kDekoInvalidateL2Cache | kDekoInvalidateShader | kDekoInvalidateDescriptors)) != 0U &&
        plan.Mode < kDekoBarrierFull) {
        plan.Mode = kDekoBarrierFull;
    }
    return plan;
}

// Non-aliasing 3-image bloom pipeline indices: Pass 0 (bright extract) -> [0],
// Pass 1 (horizontal blur) [0] -> [1], Pass 2 (vertical blur) [1] -> [2].
// Combined with per-frame-in-flight double buffering, raw >1.0 fp16 extracts
// can never alias or race with Pass 2 or final post-FX sampling on GM20B.
inline constexpr uint32_t kPicaBloomImageCount = 3U;
inline constexpr uint32_t kPicaBloomResultIndex = 2U;
inline constexpr std::array<uint32_t, 3> kPicaBloomPassOutputIndices = {0U, 1U, 2U};
// Optional non-aliasing 2-image 1/16 wide atmospheric halo pair (allocated
// lazily per frame-in-flight slot only when bloomwide > 0):
// Pass 3 (wide H-blur) [2] -> Wide[0], Pass 4 (wide V-blur) Wide[0] -> Wide[1],
// Pass 5 (ConstAlpha hardware blend) Wide[1] -> [2].
inline constexpr uint32_t kPicaBloomWideImageCount = 2U;

// Pure barrier planner for GPU-only ROP -> TEX post-FX transitions
// (RenderPicaBloom, RenderPicaHalfResAo, ApplyTargetFxaa, direct scanout).
// On Maxwell GM20B, ROP and TEX share the unified L2 cache: emitting
// DkInvalidateFlags_L2Cache on a GPU-only ROP -> TEX barrier triggers
// cross-subchannel Subch-6 MemOpB(L2SysmemInvalidate), which can discard dirty
// GPU-only RGBA16F L2 lines (1 KiB 2-GOB partition checkerboard flash).
// Steady-state GPU-only barriers emit ONLY DkBarrier_Full + Image (never
// L2Cache). When CPU descriptor/code/image writes occurred before the pass,
// EmitPreWfi=true instructs the caller to emit a standalone WFI
// (DkBarrier_Full, 0U) first so GM20B drains all ROP writes to L2 before
// Subch-6 invalidates sysmem lines.
struct PicaPostFxBarrierPlan {
    bool EmitPreWfi = false;
    uint32_t Mode = kDekoBarrierFull;
    uint32_t Flags = kDekoInvalidateImage;
};

[[nodiscard]] constexpr PicaPostFxBarrierPlan PlanPicaPostFxBarrier(
    bool descriptorWritten, bool codeWritten, bool imageUploaded = false) noexcept {
    if (!descriptorWritten && !codeWritten && !imageUploaded) {
        return {false, kDekoBarrierFull, kDekoInvalidateImage};
    }
    uint32_t flags = kDekoInvalidateImage | kDekoInvalidateL2Cache;
    if (descriptorWritten) {
        flags |= kDekoInvalidateDescriptors;
    }
    if (codeWritten) {
        flags |= kDekoInvalidateShader;
    }
    return {true, kDekoBarrierFull, flags};
}

struct PicaOptionalPostFxBarrierPlan {
    bool EmitBarrier = true;
    PicaPostFxBarrierPlan Barrier{};
};

// Pre-pass barrier for RenderPicaHalfResAo. Half-res AO reads ONLY the scene
// depth target (2D or 2DMS) and writes ONLY mTargets.Ao() (disjoint from Bloom
// and SMAA surfaces). When an earlier pass in ApplyTargetFxaa (RenderPicaBloom,
// RenderPicaSmaa, interleaved SMAA+Bloom, or ResolvePicaDepthMsaaForSampling)
// already drained the depth target with DkBarrier_Full + Image and no new
// descriptors or shader code were written since, the second DkBarrier_Full WFI
// is redundant and eliding it lets GM20B overlap Bloom/SMAA tail work with AO.
[[nodiscard]] constexpr PicaOptionalPostFxBarrierPlan PlanPicaHalfResAoPreBarrier(
    bool depthAlreadyDrained, bool descriptorWritten, bool codeWritten) noexcept {
    if (depthAlreadyDrained && !descriptorWritten && !codeWritten) {
        return {false, {false, kDekoBarrierFull, kDekoInvalidateImage}};
    }
    return {true, PlanPicaPostFxBarrier(descriptorWritten, codeWritten)};
}

// ---- Wave C2: barriers between passes of one GPU-only post-FX chain --------
//
// Covers the barriers INSIDE RenderPicaBloom, RenderPicaSmaa and
// RenderPicaSmaaAndBloomInterleaved (wave N renders an image, wave N+1 samples
// it). The barrier that OPENS each chain stays PlanPicaPostFxBarrier.
//
// Default (LeanBarriers == false) is exactly PlanPicaPostFxBarrier:
// DkBarrier_Full + Image. The between-pass barrier of RenderPicaBloom was
// DkBarrier_Fragments + Image until the GM20B tile-blowout fix raised every
// ROP -> TEX barrier to DkBarrier_Full, so the lighter mode is NOT proven
// over-strict on hardware and must not become the default without a console
// A/B run.
//
// config/deko3d_lean_barriers opts in to DkBarrier_Fragments + Image (the
// libdeko3d fragment-ordering barrier, already used by the uncompressed pure
// Subch-0 scale-force upscale path) only when every one of these holds; any
// single hazard keeps the strict plan:
//   - no CBC (HwCompression) surface is written by the previous wave or bound
//     by the next one (compressed tags rely on the full drain);
//   - the previous wave did not write or clear a depth/stencil attachment
//     (Z24S8 / S8) and the next wave samples no depth/stencil image;
//   - no Subch-3 2D-engine work is adjacent and the next reader is known (a
//     trailing barrier may feed scanout or a 2D blit);
//   - no descriptor / shader-code / image upload is pending (those need the
//     pre-WFI + L2Cache plan; L2Cache, Descriptors and Shader invalidation are
//     never paired with a mode below DkBarrier_Full).
// DkBarrier_Fragments is not a WFI: callers must leave RenderTargetDirty and
// CompressedTargetDirty set (PicaPostBarrierDrainsRop) so the pre-submit and
// pre-L2-invalidate WFI guards still fire.
struct PicaPostBetweenPassesInputs {
    bool LeanBarriers = false;          // config/deko3d_lean_barriers (hardware A/B opt-in)
    bool AnyTargetHwCompressed = false; // CBC surface written by the previous wave or bound by the next
    bool DepthStencilWritten = false;   // previous wave wrote or cleared a depth/stencil attachment
    bool SamplesDepthStencil = false;   // next wave samples a depth/stencil image through TEX
    bool Used2dEngine = false;          // Subch-3 2D/copy engine work adjacent to this barrier
    bool ConsumerUnknown = false;       // trailing barrier: next reader may be scanout or a 2D blit
    bool DescriptorWritten = false;
    bool CodeWritten = false;
    bool ImageUploaded = false;
};

[[nodiscard]] constexpr PicaPostFxBarrierPlan PlanPicaPostBetweenPassesBarrier(
    const PicaPostBetweenPassesInputs& in) noexcept {
    const PicaPostFxBarrierPlan strict =
        PlanPicaPostFxBarrier(in.DescriptorWritten, in.CodeWritten, in.ImageUploaded);
    if (!in.LeanBarriers || strict.EmitPreWfi || in.AnyTargetHwCompressed || in.DepthStencilWritten ||
        in.SamplesDepthStencil || in.Used2dEngine || in.ConsumerUnknown) {
        return strict;
    }
    return {false, kDekoBarrierFragments, kDekoInvalidateImage};
}

// Only DkBarrier_Full drains ROP, so only it may clear the dirty-target
// trackers that arm the pre-submit and pre-L2-invalidate WFI guards.
[[nodiscard]] constexpr bool PicaPostBarrierDrainsRop(const PicaPostFxBarrierPlan& plan) noexcept {
    return plan.Mode == kDekoBarrierFull;
}

// Color-only wave -> next wave (bloom blur chain, SMAA weights -> blend).
[[nodiscard]] constexpr PicaPostFxBarrierPlan PlanPicaPostColorChainBarrier(
    bool leanBarriers, bool anyTargetHwCompressed) noexcept {
    PicaPostBetweenPassesInputs in{};
    in.LeanBarriers = leanBarriers;
    in.AnyTargetHwCompressed = anyTargetHwCompressed;
    return PlanPicaPostBetweenPassesBarrier(in);
}

// Between-pass barrier inside the strictly uncompressed, depthless,
// non-aliasing, Subch-0-only RGBA16F bloom blur chain (Pass 0 -> Pass 1 ->
// Pass 2, plus optional Wide Passes 2 -> 3 -> 4 -> 5). Uses the leanest valid
// Maxwell ROP -> TEX barrier (DkBarrier_Fragments | DkInvalidateFlags_Image),
// keeping RenderTargetDirty set while falling back to strict DkBarrier_Full on
// any compression, descriptor, shader-code, or image-upload hazard.
[[nodiscard]] constexpr PicaPostFxBarrierPlan PlanPicaBloomBetweenPassesBarrier(
    bool anyTargetHwCompressed = false, bool descriptorWritten = false,
    bool codeWritten = false, bool imageUploaded = false) noexcept {
    PicaPostBetweenPassesInputs in{};
    in.LeanBarriers = true;
    in.AnyTargetHwCompressed = anyTargetHwCompressed;
    in.DescriptorWritten = descriptorWritten;
    in.CodeWritten = codeWritten;
    in.ImageUploaded = imageUploaded;
    return PlanPicaPostBetweenPassesBarrier(in);
}

// Wave that cleared/wrote a stencil plane the next wave tests against (SMAA
// edge detection -> blend weights): always the strict plan.
[[nodiscard]] constexpr PicaPostFxBarrierPlan PlanPicaPostStencilWaveBarrier(
    bool leanBarriers, bool anyTargetHwCompressed) noexcept {
    PicaPostBetweenPassesInputs in{};
    in.LeanBarriers = leanBarriers;
    in.AnyTargetHwCompressed = anyTargetHwCompressed;
    in.DepthStencilWritten = true;
    return PlanPicaPostBetweenPassesBarrier(in);
}

// Trailing barrier of a chain with no post-FX pass after it: the next reader
// (scanout, 2D blit, later draw) is unknown, so always the strict plan.
[[nodiscard]] constexpr PicaPostFxBarrierPlan PlanPicaPostTrailingBarrier() noexcept {
    PicaPostBetweenPassesInputs in{};
    in.ConsumerUnknown = true;
    return PlanPicaPostBetweenPassesBarrier(in);
}

// MSAA depth resolve / deferred 1x depth clear -> TEX: a Z24S8 write (CBC
// eligible) that also folds the Zcull invalidate. Always DkBarrier_Full +
// Image (+ Zcull when ZCULL is on), never L2Cache.
[[nodiscard]] constexpr PicaPostFxBarrierPlan PlanPicaDepthResolveBarrier(bool zcullEnabled) noexcept {
    return {false, kDekoBarrierFull, kDekoInvalidateImage | (zcullEnabled ? kDekoInvalidateZcull : 0U)};
}

// ZCULL Fix A: folds kDekoInvalidateZcull into an already-scheduled draining
// post-FX barrier (e.g., right after SMAA stencil-tested weights) so the
// tracker clears PendingInvalidate with zero extra barriers. Returns true iff
// ZCULL is enabled and the barrier actually drains ROP.
[[nodiscard]] constexpr bool FoldPicaZcullIntoPostBarrier(PicaPostFxBarrierPlan& plan,
                                                          bool zcullEnabled) noexcept {
    if (!zcullEnabled || !PicaPostBarrierDrainsRop(plan)) {
        return false;
    }
    plan.Flags |= kDekoInvalidateZcull;
    return true;
}

// End-of-3D post pass (fused MSAA resolve+post, standalone MSAA exit resolve,
// or non-SMAA post pass): fold kDekoInvalidateZcull into an already-scheduled
// draining barrier when ZCULL is enabled and either PendingInvalidate is armed
// or ZCULL is currently populated (!CleanSinceInvalidate). Preserves
// CleanSinceInvalidate = true across OnFrameBoundary() so the next frame's
// first depth bind from unbound elides its redundant Target(unb) barrier.
[[nodiscard]] constexpr bool FoldPicaZcullIntoEndOf3dPostBarrier(
    PicaPostFxBarrierPlan& plan, bool zcullEnabled,
    bool pendingInvalidate, bool cleanSinceInvalidate) noexcept {
    if (!pendingInvalidate && cleanSinceInvalidate) {
        return false;
    }
    return FoldPicaZcullIntoPostBarrier(plan, zcullEnabled);
}

// Whenever an L2Cache invalidation (Subch-6 MemOpB) is issued while 3D ROP
// writes are still dirty, emit a standalone DkBarrier_Full(0U) WFI first so
// dirty GPU-only L2 cache lines drain before sysmem invalidation runs.
[[nodiscard]] constexpr bool ShouldEmitPreL2InvalidateWfi(uint32_t invalidateFlags,
                                                          bool renderTargetDirty) noexcept {
    return (invalidateFlags & kDekoInvalidateL2Cache) != 0U && renderTargetDirty;
}

// Mid-frame invalidations (newly loaded shader code from uber fallback or
// async compiles, descriptor writes, geometry uploads, or dirty render/compressed
// targets) must drain all active GM20B 3D/2D/TEX/CBC pipelines via a standalone
// WFI before Subch-6 MemOpB(L2SysmemInvalidate), even right after an early
// scene-part submit or 2D blit cleared RenderTargetDirty.
[[nodiscard]] constexpr bool ShouldEmitInvalidationPreL2Wfi(uint32_t invalidateFlags, bool renderTargetDirty,
                                                            bool compressedTargetDirty, bool beginFrame,
                                                            bool descWritten, bool geometryUploaded,
                                                            bool codeWritten) noexcept {
    if ((invalidateFlags & kDekoInvalidateL2Cache) == 0U) {
        return false;
    }
    return renderTargetDirty || compressedTargetDirty || codeWritten ||
           (!beginFrame && (descWritten || geometryUploaded));
}

// Skip full-res AO, Bloom, and FXAA/Post/Grade passes during verified solid
// opaque screen blackouts (fade covers with >= 99% opacity or non-blended solid
// covers) or opaque fullscreen overlays covering 100% of the viewport, avoiding
// wasted post-FX passes + barriers when no 3D pixels are visible.
[[nodiscard]] constexpr bool ShouldSkipBlackoutPostEffects(bool solidBlackoutActive,
                                                           bool opaqueFullscreenOverlay = false) noexcept {
    return solidBlackoutActive || opaqueFullscreenOverlay;
}

// Exact color-fill deduplication: if a colour target was already cleared to the
// exact same RGBA value over at least [0, nextW) x [0, nextH) with zero draws
// or writes since, repeating the identical clear is a lossless no-op.
[[nodiscard]] inline bool CanDedupePicaColorFill(bool valid, const std::array<float, 4>& prevRgba,
                                                 const std::array<float, 4>& nextRgba,
                                                 uint32_t prevW, uint32_t prevH,
                                                 uint32_t nextW, uint32_t nextH) noexcept {
    if (!valid || prevW < nextW || prevH < nextH) {
        return false;
    }
    return std::memcmp(prevRgba.data(), nextRgba.data(), sizeof(prevRgba)) == 0;
}

// Background compiled-DKSH RAM preload pacing: defer SD reads until title
// startup settles (hostFrame >= 240) and yield 2 ms between files so background
// preloading never collides with title-stage asset streaming on microSD.
inline constexpr uint64_t kShaderPreloadDeferHostFrames = 240U;
inline constexpr uint32_t kShaderPreloadInterFileYieldMs = 2U;

[[nodiscard]] constexpr bool ShouldRunShaderBackgroundPreload(
    uint64_t hostFrame, bool hasCompileJobs, bool hasDiskWrites,
    bool hasMetaWrites, size_t pendingPreloads) noexcept {
    return pendingPreloads != 0U && hostFrame >= kShaderPreloadDeferHostFrames &&
           !hasCompileJobs && !hasDiskWrites && !hasMetaWrites;
}

// config/deko3d_early_tail: on by default so scanout + overlay are submitted to
// the GPU before the pacer's wait instead of after it; "0" disables for A/B
// comparison.
[[nodiscard]] constexpr bool ResolveDeko3dEarlyTail(bool filePresent, std::string_view text) noexcept {
    if (!filePresent) {
        return true;
    }
    const std::string_view trimmed = TrimAsciiWhitespace(text);
    return trimmed.empty() || trimmed.front() != '0';
}

// Whether an early-tail frame actually missed its GPU deadline before swap.
// On triple-buffered Switch swapchains with SubmitTail() enabled, dkQueueAcquireImage
// queues an async display-release wait on the GPU. When the scene finishes well
// ahead of VSync and the GPU waits >= 1.5 ms for the display compositor to release
// the next swapchain image before running a normal (< 8 ms) scanout tail, TailFence
// naturally signals after EndFrame() even on light 4-7 ms frames and must not be
// misclassified as GPU-late (which would spam hitches.txt and penalise DRS).
constexpr uint64_t kEarlyTailDisplayReleaseWaitNs = 1'500'000ULL;
constexpr uint64_t kEarlyTailNormalTailCeilingNs = 8'000'000ULL;
// Any frame whose total GPU busy work finishes under 15.4 ms with a normal scanout
// tail fits comfortably inside a 16.67 ms refresh and must not be misclassified as
// GPU-late (which caused healthy 14.1-15.4 ms frames to trigger false DRS bounces
// despite 0 dropped frames).
constexpr uint64_t kEarlyTailLightFrameBusyCeilingNs = 15'400'000ULL;

[[nodiscard]] constexpr bool Deko3dIsEarlyTailLate(bool tailFinishedBeforeSwap,
                                                   uint64_t gpuAcquireWaitNs,
                                                   uint64_t tailNs,
                                                   uint64_t totalBusyNs = ~0ULL) noexcept {
    if (tailFinishedBeforeSwap) {
        return false;
    }
    if (gpuAcquireWaitNs >= kEarlyTailDisplayReleaseWaitNs &&
        tailNs < kEarlyTailNormalTailCeilingNs) {
        return false;
    }
    if (totalBusyNs < kEarlyTailLightFrameBusyCeilingNs &&
        tailNs < kEarlyTailNormalTailCeilingNs) {
        return false;
    }
    return true;
}

// config/deko3d_alpha_zero_drop: on by default so alpha-blended draws that
// write neither depth nor stencil drop alpha==0 fragments before blending;
// "0" disables for A/B comparison.
[[nodiscard]] constexpr bool ResolveDeko3dAlphaZeroDrop(bool filePresent, std::string_view text) noexcept {
    if (!filePresent) {
        return true;
    }
    const std::string_view trimmed = TrimAsciiWhitespace(text);
    return trimmed.empty() || trimmed.front() != '0';
}

// config/deko3d_zcull: on by default on the main graphics queue now that all
// Maxwell GM20B ZCULL invalidation invariants are tracked per draw/clear;
// "0" disables hardware ZCULL as a clean kill-switch.
[[nodiscard]] constexpr bool ResolveDeko3dZcull(bool filePresent, std::string_view text) noexcept {
    if (!filePresent) {
        return true;
    }
    const std::string_view trimmed = TrimAsciiWhitespace(text);
    return trimmed.empty() || trimmed.front() != '0';
}

// ---- hardware ZCULL state machine (Maxwell GM20B) --------------------------

// Maps a DkCompareOp (1..8) to its ZCULL monotonic compare direction:
//   -1 for Less(2) / Lequal(4)
//   +1 for Greater(5) / Gequal(7)
//    0 for Never(1) / Equal(3) / NotEqual(6) / Always(8)
[[nodiscard]] constexpr int8_t PicaZcullCompareDirection(uint8_t dkCompareOp) noexcept {
    if (dkCompareOp == 2U || dkCompareOp == 4U) {
        return -1;
    }
    if (dkCompareOp == 5U || dkCompareOp == 7U) {
        return 1;
    }
    return 0;
}

struct PicaZcullDrawInfo {
    bool ZcullEnabled = false;
    bool HasBoundDepth = false;
    uint64_t DepthImageId = 0U;
    bool DepthIsMsaa = false;
    bool DepthTestEnabled = false;
    bool DepthWriteEnabled = false;
    uint8_t DkDepthCompareOp = 8U; // DkCompareOp_Always
    bool ShaderWritesFragDepth = false;
    bool StencilEnabled = false;
    uint8_t StencilWriteMask = 0U;
    bool StencilFailOrDepthFailModifies = false;
    // Opt-in (config/deko3d_zcull_flip_ro_skip=1, default off until silicon
    // zcull_flip_calib passes): skip ZCULL invalidation on read-only compare
    // direction flips (!DepthWriteEnabled) while keeping LastCompareDir intact.
    bool AllowReadOnlyFlipSkip = false;
};

// Why a standalone ZCULL invalidation barrier was emitted (or, for an elided
// one, why the barrier would have been needed). One reason per barrier.
enum class PicaZcullBarrierReason : uint8_t {
    None = 0,
    Clear,     // scissored/partial or mid-range depth clear (DkBarrier_None, clear path)
    Target,    // depth image view / 1x<->MSAA switch that was not immediately full-cleared
    Pending,   // deferred post-draw invalidation of an earlier hazard, on an otherwise clean draw
    FragDepth, // fragment shader writes gl_FragDepth (W-buffer, shadow, out-of-range depth)
    Stencil,   // stencil Fail/DepthFail != Keep with writeMask != 0
    Flip,      // monotonic compare direction flip (<0 <-> >0)
};

struct PicaZcullDrawActions {
    // Emit DkBarrier_Fragments | DkInvalidateFlags_Zcull before the draw.
    bool InvalidateBefore = false;
    // The hazard rules asked for that barrier, but ZCULL is still invalidated
    // from an earlier barrier (PicaZcullTracker::CleanSinceInvalidate), so it
    // was skipped. Never set together with InvalidateBefore.
    bool Elided = false;
    // Primary hazard behind InvalidateBefore or Elided (None when neither).
    // Priority: Target > FragDepth > Stencil > Flip > Pending.
    PicaZcullBarrierReason Reason = PicaZcullBarrierReason::None;
    // Census split context flags (sub-classification of Target / Pending / Flip).
    bool TargetFromUnbound = false;
    bool TargetMsaaSwitch = false;
    bool PendingFromExternal = false;
    bool FlipReadOnly = false;
    // Deferred Pending invalidation across a depth-untested (!DepthTest or Always)
    // non-stencil draw on the same depth image so consecutive Always writes coalesce
    // into a single barrier before the next depth/stencil-testing draw.
    bool DeferredPending = false;

    bool operator==(const PicaZcullDrawActions&) const = default;
};

// Per-reason census of the standalone ZCULL barriers (deko3d.txt "pica census").
struct PicaZcullBarrierCensus {
    uint64_t Clear = 0U;
    uint64_t Target = 0U;
    uint64_t TargetUnbound = 0U;   // subset of Target: prev depth image was unbound (0)
    uint64_t TargetMsaa = 0U;      // subset of Target: prev != 0 and 1x<->MSAA switch
    uint64_t Pending = 0U;
    uint64_t PendingExternal = 0U; // subset of Pending: armed by external write/resolve/SMAA
    uint64_t FragDepth = 0U;
    uint64_t Stencil = 0U;
    uint64_t Flip = 0U;
    uint64_t FlipRo = 0U;          // subset of Flip: read-only (!DepthWriteEnabled) compare flip
    uint64_t Elided = 0U;          // barriers skipped because ZCULL was still invalidated

    // Barriers actually recorded into the command buffer.
    [[nodiscard]] constexpr uint64_t Emitted() const noexcept {
        return Clear + Target + Pending + FragDepth + Stencil + Flip;
    }

    // The clear path emitted DkBarrier_None + DkInvalidateFlags_Zcull.
    constexpr void NoteClearBarrier() noexcept { ++Clear; }

    // Accounts for one PicaZcullTracker::PrepareDraw() result.
    constexpr void NoteDraw(const PicaZcullDrawActions& actions) noexcept {
        if (actions.Elided) {
            ++Elided;
            return;
        }
        if (!actions.InvalidateBefore) {
            return;
        }
        switch (actions.Reason) {
        case PicaZcullBarrierReason::Clear: ++Clear; break;
        case PicaZcullBarrierReason::Target:
            ++Target;
            if (actions.TargetFromUnbound) ++TargetUnbound;
            if (actions.TargetMsaaSwitch) ++TargetMsaa;
            break;
        case PicaZcullBarrierReason::FragDepth: ++FragDepth; break;
        case PicaZcullBarrierReason::Stencil: ++Stencil; break;
        case PicaZcullBarrierReason::Flip:
            ++Flip;
            if (actions.FlipReadOnly) ++FlipRo;
            break;
        case PicaZcullBarrierReason::Pending:
            ++Pending;
            if (actions.PendingFromExternal) ++PendingExternal;
            break;
        case PicaZcullBarrierReason::None: break;
        }
    }
};

// True when a draw may start repopulating an invalidated ZCULL: it writes
// depth on the early-Z path. A draw whose fragment shader writes gl_FragDepth
// runs late-Z and never updates ZCULL, whatever its depth/stencil write state.
// Stencil-only writes whose Fail/DepthFail ops are Keep are counted as
// repopulating too, out of caution (they are never elision candidates
// themselves, so this can only add a barrier, never remove one).
[[nodiscard]] constexpr bool PicaZcullDrawRepopulates(const PicaZcullDrawInfo& info) noexcept {
    if (info.ShaderWritesFragDepth) {
        return false;
    }
    if (info.DepthWriteEnabled) {
        return true;
    }
    return info.StencilEnabled && info.StencilWriteMask != 0U && !info.StencilFailOrDepthFailModifies;
}

// Pure per-frame Maxwell GM20B ZCULL hazard tracker.
// Enforces all safety invariants without ever invalidating on depth_bias
// changes (preserving ZCULL coherence immediately after depth prepass):
//   1. Binding a different depth image view (including 1x<->MSAA switches and
//      recreated images after dock/scale change) that was not immediately
//      full-cleared invalidates ZCULL before the draw.
//   2. Any depth write with Always (!depthTest && depthWrite -> Always),
//      NotEqual, or opposite compare direction arms a deferred post-draw
//      invalidation; any compare direction flip (<0 <-> >0) invalidates before.
//   3. Draws whose fragment shader writes gl_FragDepth (including all uber
//      programs) invalidate before; they arm deferred post-draw invalidation
//      only when DepthWriteEnabled is true (read-only-Z FragDepth draws never
//      modify depth/stencil). Stencil draws with writeMask != 0 and
//      Fail != Keep || DepthFail != Keep invalidate before and arm deferred
//      post-draw invalidation.
//   4. Deferred post-draw invalidations fire lazily right before the next
//      depth/stencil-using draw (coalescing back-to-back hazards into a single
//      barrier and getting absorbed for free by full-alloc extremal depth
//      clears or frame resets).
//   5. Depth MSAA resolve, depth blit/upload, scissored/partial depth clear,
//      or mid-range (non-0.0/1.0) depth clear invalidate cleanly; full-alloc
//      extremal clears reset CompareDir to 0 without an extra barrier.
//   6. CleanSinceInvalidate elision. Rules 2-4 only ever need ZCULL to be
//      INVALID at the draw; they do not need a fresh barrier. The tracker
//      therefore remembers whether ZCULL is still invalidated:
//        CleanSinceInvalidate == true  <=>  this tracker's last ZCULL event was
//        its own DkBarrier_Fragments | DkInvalidateFlags_Zcull or a caller's
//        folded draining barrier with DkInvalidateFlags_Zcull (pipeline
//        drained, ZCULL invalid) and nothing since could have repopulated it.
//      Set by:     a barrier PrepareDraw() itself returns (InvalidateBefore),
//                  or OnDepthResolveOrExternalWrite(true) when the caller
//                  already folded DkInvalidateFlags_Zcull into a draining
//                  post-pass barrier.
//      Cleared by: any draw for which PicaZcullDrawRepopulates() holds (early-Z
//                  depth write), every depth clear (a full extremal clear
//                  repopulates ZCULL; a partial/mid-range one is only followed
//                  by DkBarrier_None, which does not drain in-flight
//                  fragments), an un-invalidated resolve/blit/upload/external
//                  write (OnDepthResolveOrExternalWrite(false)), a depth-using
//                  draw on an untracked (id 0) image, ResetFrame().
//      Kept by:    gl_FragDepth draws (late-Z, no ZCULL update, even with
//                  DepthWriteEnabled), read-only depth/stencil draws, unsafe
//                  stencil draws that do not write depth, inert draws.
//      While it holds, the FragDepth / Stencil / Flip / Pending barriers and
//      Target-from-unbound (prevDepthImageId == 0) barriers are elided
//      (PicaZcullDrawActions::Elided). Switching between two live non-zero
//      depth images (or 1x<->MSAA) is never elided.
//      Every other piece of state (LastDepthImageId, LastCompareDir,
//      PendingInvalidate) evolves exactly as it did before elision existed, so
//      the emitted barriers are always a subset of the pre-elision ones and
//      each skipped barrier would have invalidated an already-invalid ZCULL.
//      In particular a gl_FragDepth + DepthWrite draw still arms
//      PendingInvalidate, but that draw ran with ZCULL invalid and did not
//      update it, so the next normal early-Z draw needs no barrier: it tests
//      against the real depth buffer and repopulates ZCULL from its own writes.
//      An unsafe-stencil draw that DOES write depth repopulates ZCULL, so its
//      deferred invalidation still fires.
//      Hardware premises (GM20B; not checkable on the host): an invalidated
//      ZCULL is repopulated only by depth clears and early-Z depth writes, and
//      a shader depth output forces late-Z with ZCULL updates disabled.
struct PicaZcullTracker {
    uint64_t LastDepthImageId = 0U;
    bool LastDepthIsMsaa = false;
    int8_t LastCompareDir = 0;
    bool PendingInvalidate = false;
    bool PendingFromExternal = false;
    bool CleanSinceInvalidate = false;
    bool InvalidatedForCurrentDraw = false;

    constexpr void ResetFrame() noexcept {
        LastDepthImageId = 0U;
        LastDepthIsMsaa = false;
        LastCompareDir = 0;
        PendingInvalidate = false;
        PendingFromExternal = false;
        CleanSinceInvalidate = false;
        InvalidatedForCurrentDraw = false;
    }

    // Called at host command-buffer / frame boundaries on the same DkQueue.
    // Unlike ResetFrame() (used on device init/resize/reset and probes), if the
    // preceding frame already executed a draining ZCULL-invalidating barrier
    // (such as SMAA or depth resolve with folded DkInvalidateFlags_Zcull) and
    // nothing since could have repopulated ZCULL (CleanSinceInvalidate &&
    // !PendingInvalidate), hardware ZCULL remains provably invalid into the
    // next frame, allowing the first depth draw from unbound to elide its
    // redundant Target(unb) barrier.
    constexpr void OnFrameBoundary() noexcept {
        const bool keepClean = CleanSinceInvalidate && !PendingInvalidate;
        LastDepthImageId = 0U;
        LastDepthIsMsaa = false;
        LastCompareDir = 0;
        PendingInvalidate = false;
        PendingFromExternal = false;
        CleanSinceInvalidate = keepClean;
        InvalidatedForCurrentDraw = false;
    }

    // Called after a depth clear is recorded on (imageId, isMsaa). Returns
    // true if the caller must emit DkBarrier_None + DkInvalidateFlags_Zcull
    // immediately after the clear (scissored/partial clear or mid-range clear).
    [[nodiscard]] constexpr bool OnDepthClear(bool zcullEnabled, uint64_t imageId, bool isMsaa,
                                              bool isFullAlloc, float clearDepthValue) noexcept {
        LastDepthImageId = imageId;
        LastDepthIsMsaa = isMsaa;
        LastCompareDir = 0;
        InvalidatedForCurrentDraw = false;
        // A full extremal clear repopulates ZCULL; a partial/mid-range one is
        // followed by DkBarrier_None only (no fragment drain). Neither leaves
        // ZCULL provably invalid.
        CleanSinceInvalidate = false;
        if (!zcullEnabled) {
            PendingInvalidate = false;
            PendingFromExternal = false;
            return false;
        }
        const bool extremal = (clearDepthValue == 0.0F || clearDepthValue == 1.0F);
        if (isFullAlloc && extremal) {
            PendingInvalidate = false;
            PendingFromExternal = false;
            return false;
        }
        // Keep PendingInvalidate/PendingFromExternal intact if a prior draw or
        // external write deferred a DkBarrier_Fragments | Zcull drain, because
        // the caller's immediate partial/mid-range clear barrier uses DkBarrier_None.
        return true;
    }

    // Called after a depth MSAA resolve, depth blit, or depth upload.
    // If alreadyInvalidatedByBarrier is true, the caller already folded
    // DkInvalidateFlags_Zcull into its post-pass barrier.
    constexpr void OnDepthResolveOrExternalWrite(bool alreadyInvalidatedByBarrier) noexcept {
        LastDepthImageId = 0U;
        LastDepthIsMsaa = false;
        LastCompareDir = 0;
        PendingInvalidate = !alreadyInvalidatedByBarrier;
        PendingFromExternal = !alreadyInvalidatedByBarrier;
        // When the caller already folded DkInvalidateFlags_Zcull into a
        // draining post-pass barrier, hardware ZCULL is already drained and
        // invalid, so the next depth draw from unbound (prevDepthImageId == 0)
        // can elide its redundant Target(unb) barrier.
        CleanSinceInvalidate = alreadyInvalidatedByBarrier;
        InvalidatedForCurrentDraw = false;
    }

    [[nodiscard]] constexpr PicaZcullDrawActions PrepareDraw(const PicaZcullDrawInfo& info) noexcept {
        InvalidatedForCurrentDraw = false;
        if (!info.ZcullEnabled || !info.HasBoundDepth) {
            return {};
        }
        if (!info.DepthTestEnabled && !info.DepthWriteEnabled && !info.StencilEnabled) {
            return {};
        }
        if (info.DepthImageId == 0U) {
            // Untracked depth image: no barrier (as before), but its writes may
            // repopulate ZCULL behind the tracker's back.
            CleanSinceInvalidate = false;
            return {};
        }
        const bool pending = PendingInvalidate;
        const bool pendingExternal = PendingFromExternal;
        bool needsPostInvalidate = false;

        const uint64_t prevDepthImageId = LastDepthImageId;
        const bool prevDepthIsMsaa = LastDepthIsMsaa;
        const bool depthImageChanged =
            (prevDepthImageId != info.DepthImageId) || (prevDepthIsMsaa != info.DepthIsMsaa);
        if (depthImageChanged) {
            LastCompareDir = 0;
        }

        const uint8_t effCompareOp = info.DepthTestEnabled ? info.DkDepthCompareOp : 8U;
        const int8_t dir = PicaZcullCompareDirection(effCompareOp);
        const bool compareFlipped = (dir != 0 && LastCompareDir != 0 && dir != LastCompareDir);
        const bool readOnlyFlipSkipped =
            compareFlipped && !info.DepthWriteEnabled && info.AllowReadOnlyFlipSkip;
        const bool flipRequiresBarrier = compareFlipped && !readOnlyFlipSkipped;

        const bool stencilUnsafe =
            info.StencilEnabled && info.StencilWriteMask != 0U && info.StencilFailOrDepthFailModifies;
        if ((info.ShaderWritesFragDepth && info.DepthWriteEnabled) || stencilUnsafe) {
            needsPostInvalidate = true;
        }

        if (info.DepthWriteEnabled) {
            const bool writeBreaksZcull =
                !info.DepthTestEnabled || effCompareOp == 8U /* Always */ ||
                effCompareOp == 6U /* NotEqual */ || compareFlipped;
            if (writeBreaksZcull) {
                needsPostInvalidate = true;
            }
        }

        // The hazard that needs ZCULL to be invalid at this draw, if any.
        PicaZcullBarrierReason reason = PicaZcullBarrierReason::None;
        if (depthImageChanged) {
            reason = PicaZcullBarrierReason::Target;
        } else if (info.ShaderWritesFragDepth) {
            reason = PicaZcullBarrierReason::FragDepth;
        } else if (stencilUnsafe) {
            reason = PicaZcullBarrierReason::Stencil;
        } else if (flipRequiresBarrier) {
            reason = PicaZcullBarrierReason::Flip;
        } else if (pending) {
            reason = PicaZcullBarrierReason::Pending;
        }
        // A draw that does not test depth (!DepthTestEnabled or Always) and does
        // not enable stencil cannot suffer a false ZCULL rejection. On the same
        // depth image with a non-external in-pass Pending hazard (e.g. back-to-back
        // Always sky/backdrop depth writes), defer the Pending barrier across this
        // draw while keeping PendingInvalidate armed for the next draw that tests
        // depth or stencil.
        const bool testsDepthOrStencil =
            (info.DepthTestEnabled && effCompareOp != 8U /* Always */) || info.StencilEnabled;
        const bool deferPending =
            (reason == PicaZcullBarrierReason::Pending && !CleanSinceInvalidate &&
             !testsDepthOrStencil && !pendingExternal);
        if (deferPending) {
            reason = PicaZcullBarrierReason::None;
        }
        const bool wantsInvalid = reason != PicaZcullBarrierReason::None;
        const bool fromUnbound = depthImageChanged && prevDepthImageId == 0U;
        // ZCULL is still invalidated: a second barrier would invalidate
        // nothing. A switch between two live depth images always pays its
        // barrier, whereas binding from unbound right after a folded
        // ZCULL-invalidating barrier elides it.
        const bool elided = wantsInvalid && CleanSinceInvalidate &&
                            (!depthImageChanged || fromUnbound);
        const bool invBefore = wantsInvalid && !elided;

        LastDepthImageId = info.DepthImageId;
        LastDepthIsMsaa = info.DepthIsMsaa;
        InvalidatedForCurrentDraw = invBefore;
        if (needsPostInvalidate || deferPending) {
            PendingInvalidate = true;
            PendingFromExternal = false;
            LastCompareDir = 0;
        } else {
            PendingInvalidate = false;
            PendingFromExternal = false;
            if (dir != 0 && !readOnlyFlipSkipped) {
                LastCompareDir = dir;
            }
        }
        if (invBefore) {
            CleanSinceInvalidate = true;
        }
        if (PicaZcullDrawRepopulates(info)) {
            CleanSinceInvalidate = false;
        }
        PicaZcullDrawActions actions{};
        actions.InvalidateBefore = invBefore;
        actions.Elided = elided;
        actions.Reason = reason;
        actions.TargetFromUnbound = (reason == PicaZcullBarrierReason::Target && prevDepthImageId == 0U);
        actions.TargetMsaaSwitch =
            (reason == PicaZcullBarrierReason::Target && prevDepthImageId != 0U && prevDepthIsMsaa != info.DepthIsMsaa);
        actions.PendingFromExternal = (reason == PicaZcullBarrierReason::Pending && pendingExternal);
        actions.FlipReadOnly = (reason == PicaZcullBarrierReason::Flip && !info.DepthWriteEnabled);
        actions.DeferredPending = deferPending;
        return actions;
    }
};

// ---- safe in-range affine depth_scale / depth_offset viewport folding ------

// Maximum |NearPlane| for folding PICA polygon-offset draws (DepthRange == -1,
// small non-zero NearPlane) into hardware dkCmdBufSetDepthBias on Z24S8.
// Calibrated on real GM20B Tegra X1 silicon (depth_bias_calib=PASS):
// dkCmdBufSetDepthBias constantFactor U=+1024 shifts Z24S8 depth by exactly
// +2048 ULPs (samples[n-1=0 n=4096 n+1=0], r = 2^-23 = 2 Z24 ULPs, same sign
// as gl_FragCoord.z + NearPlane) and clamps out-of-range depth to [0, 1]
// instead of discarding (z0 U=-1024 eq=4096, z1 U=+1024 eq=4096).
// DepthBiasUnits stores the exact Z24S8 ULP offset (nearPlane * 2^24), and
// multiplying by kDefaultDeko3dDepthBiasScale (0.5F) produces the exact GM20B
// constantFactor = nearPlane * 2^23 for 1:1 Z24S8 ULP equivalence.
inline constexpr float kPicaMaxFoldedDepthBiasNearPlane =
    Renderer3ds::kPicaMaxFoldedDepthBiasNearPlane;
inline constexpr float kPicaZ24DepthBiasUnitsPerUnit =
    Renderer3ds::kPicaZ24DepthBiasUnitsPerUnit;
inline constexpr uint8_t kDefaultDeko3dDepthBiasFoldMode = 1U;
inline constexpr float kDefaultDeko3dDepthBiasScale = 0.5F;

struct PicaViewportDepthPlan {
    bool Folded = false;
    float Near = 0.0F;
    float Far = 1.0F;
    bool UseDepthBias = false;
    float DepthBiasUnits = 0.0F;

    bool operator==(const PicaViewportDepthPlan&) const = default;
};

// Computes the exact constantFactor passed to dkCmdBufSetDepthBias from a
// PicaViewportDepthPlan, the calibrated GM20B scale (default 0.5F), and
// optional depth-only prepass bias.
[[nodiscard]] constexpr float ComputeDeko3dDepthBiasConstantFactor(
    const PicaViewportDepthPlan& plan, float scale, bool depthOnly = false) noexcept {
    return (plan.UseDepthBias ? plan.DepthBiasUnits * scale : 0.0F) +
           (depthOnly ? Renderer3ds::kPicaDepthOnlyBiasUnits : 0.0F);
}

// Folds PICA affine Z-buffer transform (pica_depth = -u * depthRange + nearPlane,
// u = -z/w in [0, 1]) into DkViewport::near = nearPlane, far = nearPlane - depthRange
// strictly when:
//   1. zBuffering is true (never W-buffering) and fragmentOperationMode != 3
//   2. Default (-1.0, 0.0) always folds to [0, 1] (bit-identical to gl_FragCoord.z)
//   3. Non-default folds ONLY when allowNonDefaultFold is true,
//      !usesBeforeDepthHook, and either:
//      a) both near and far are finite and in [0.0, 1.0], OR
//      b) allowDepthBiasFold is true, z24DepthFormat is true, depthRange == -1.0F,
//         and 0 < |nearPlane| <= kPicaMaxFoldedDepthBiasNearPlane, in which case
//         viewport stays [0, 1] and hardware depth bias applies nearPlane * 2^24.
[[nodiscard]] inline PicaViewportDepthPlan PlanPicaViewportDepth(
    float depthRange, float nearPlane, bool zBuffering, uint8_t fragmentOperationMode,
    bool fogEnabled, bool usesBeforeDepthHook, bool allowNonDefaultFold,
    bool z24DepthFormat = true, bool allowDepthBiasFold = false) noexcept {
    (void)fogEnabled;
    if (fragmentOperationMode == 3U || !zBuffering) {
        return {false, 0.0F, 1.0F, false, 0.0F};
    }
    if (depthRange == -1.0F && nearPlane == 0.0F) {
        return {true, 0.0F, 1.0F, false, 0.0F};
    }
    if (!allowNonDefaultFold || usesBeforeDepthHook) {
        return {false, 0.0F, 1.0F, false, 0.0F};
    }
    if (!std::isfinite(depthRange) || !std::isfinite(nearPlane)) {
        return {false, 0.0F, 1.0F, false, 0.0F};
    }
    const float nearZ = nearPlane;
    const float farZ = nearPlane - depthRange;
    if (std::isfinite(farZ) && nearZ >= 0.0F && nearZ <= 1.0F && farZ >= 0.0F && farZ <= 1.0F) {
        return {true, nearZ, farZ, false, 0.0F};
    }
    if (allowDepthBiasFold && z24DepthFormat && depthRange == -1.0F && nearPlane != 0.0F &&
        std::fabs(nearPlane) <= kPicaMaxFoldedDepthBiasNearPlane) {
        return {true, 0.0F, 1.0F, true, nearPlane * kPicaZ24DepthBiasUnitsPerUnit};
    }
    return {false, 0.0F, 1.0F, false, 0.0F};
}

// ---- exact 256-entry ROP alpha-test threshold table & planner --------------

// Builds the exact IEEE-754 float32 threshold table where table[0] = 0.0F and
// for every k in 1..255, table[k] is the smallest float32 t >= 0.0F such that
// static_cast<int>(t * 255.0F) >= k. Avoids fl(fl(k / 255.0F) * 255.0F) < k
// truncation errors that naive k / 255.0F suffers from.
[[nodiscard]] inline const std::array<float, 256>& PicaRopAlphaThresholdTable() noexcept {
    static const std::array<float, 256> kTable = []() noexcept {
        std::array<float, 256> table{};
        table[0] = 0.0F;
        for (uint32_t k = 1U; k < 256U; ++k) {
            float t = static_cast<float>(k) / 255.0F;
            while (static_cast<int>(t * 255.0F) < static_cast<int>(k)) {
                t = std::nextafterf(t, 2.0F);
            }
            while (t > 0.0F) {
                const float prev = std::nextafterf(t, 0.0F);
                if (static_cast<int>(prev * 255.0F) >= static_cast<int>(k)) {
                    t = prev;
                } else {
                    break;
                }
            }
            table[k] = t;
        }
        return table;
    }();
    return kTable;
}

struct PicaRopAlphaTestPlan {
    bool HandledByRop = false;
    uint8_t DkAlphaCompareOp = 8U; // DkCompareOp_Always
    float AlphaRef = 0.0F;
};

// Plans Maxwell fixed-function ROP alpha testing for read-only-Z/S draws whose
// fragment shader omitted `discard;` in favor of `early_fragment_tests`.
// When alphaAlwaysPass is true, PICA alpha test is provably always-pass so ROP
// alpha testing stays disabled (DkCompareOp_Always, unless alphaZeroDrop wants
// Greater(0)). When shaderHasNoDiscard is false (e.g. depth/stencil-writing
// cutout, legacy v7/v8 shader, or uber fallback), leaves ROP alpha test to
// alphaZeroDrop only.
[[nodiscard]] inline PicaRopAlphaTestPlan PlanPicaRopAlphaTest(
    bool shaderHasNoDiscard, bool alphaTestEnabled, Renderer3ds::PicaCompareFunction alphaCompare,
    uint8_t alphaReference, bool depthWriteEnabled, bool stencilWrites, uint8_t fragmentOperationMode,
    bool alphaZeroDropActive, bool postModifiesAlpha = false, bool glyphOutlineActive = false,
    bool alphaAlwaysPass = false) noexcept {
    using C = Renderer3ds::PicaCompareFunction;
    const auto fallbackAlphaZero = [&]() noexcept -> PicaRopAlphaTestPlan {
        if (alphaZeroDropActive) {
            return {false, 5U /* DkCompareOp_Greater */, 0.0F};
        }
        return {false, 8U /* DkCompareOp_Always */, 0.0F};
    };
    if (alphaAlwaysPass) {
        return fallbackAlphaZero();
    }
    if (!shaderHasNoDiscard || !alphaTestEnabled || depthWriteEnabled || stencilWrites ||
        fragmentOperationMode != 0U || postModifiesAlpha || glyphOutlineActive) {
        return fallbackAlphaZero();
    }
    const bool isLessOrLequal = alphaCompare == C::Less || alphaCompare == C::LessOrEqual;
    const bool isSupportedOp =
        isLessOrLequal || alphaCompare == C::Greater || alphaCompare == C::GreaterOrEqual;
    if (!isSupportedOp || (alphaZeroDropActive && isLessOrLequal)) {
        return fallbackAlphaZero();
    }
    const auto& table = PicaRopAlphaThresholdTable();
    switch (alphaCompare) {
        case C::Greater:
            if (alphaReference == 255U) {
                return {true, 1U /* DkCompareOp_Never */, 0.0F};
            }
            return {true, 7U /* DkCompareOp_Gequal */, table[static_cast<size_t>(alphaReference) + 1U]};
        case C::GreaterOrEqual:
            if (alphaReference == 0U) {
                return {true, alphaZeroDropActive ? uint8_t{5U} : uint8_t{8U}, 0.0F};
            }
            return {true, 7U /* DkCompareOp_Gequal */, table[alphaReference]};
        case C::Less:
            if (alphaReference == 0U) {
                return {true, 1U /* DkCompareOp_Never */, 0.0F};
            }
            return {true, 2U /* DkCompareOp_Less */, table[alphaReference]};
        case C::LessOrEqual:
            if (alphaReference == 255U) {
                return {true, 8U /* DkCompareOp_Always */, 0.0F};
            }
            return {true, 2U /* DkCompareOp_Less */, table[static_cast<size_t>(alphaReference) + 1U]};
        default:
            return fallbackAlphaZero();
    }
}

// ---- early submit and the scene's GPU marks -------------------------------

// config/deko3d_early_submit (and config/deko3d_early_submit_draws):
// Enabled by default (40U) so Part 1 starts GM20B early while carrying enough
// shaded work to avoid mid-frame GPU idle holes on prepass and non-prepass
// scenes alike (and still kicks on ~75-draw courses where 40 + 32 <= 75).
// Explicit config files remain supported ("0" off; empty/"1"/"on" -> 40; N -> 4..512).
constexpr uint32_t kEarlySubmitDefaultDraws = 40U;
constexpr uint32_t kEarlySubmitMinDraws = 4U;
constexpr uint32_t kEarlySubmitMaxDraws = 512U;

[[nodiscard]] constexpr uint32_t ParseEarlySubmitDraws(bool present, std::string_view firstLine) noexcept {
    if (!present) {
        return kEarlySubmitDefaultDraws;
    }
    uint64_t value = 0U;
    bool digits = false;
    for (const char c : firstLine) {
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == ',') {
            if (digits) break;
            continue;
        }
        if (c < '0' || c > '9') {
            // Not a number: any other content counts as "on".
            return kEarlySubmitDefaultDraws;
        }
        digits = true;
        value = std::min<uint64_t>(value * 10U + static_cast<uint64_t>(c - '0'), 1U << 20U);
    }
    if (!digits || value == 1U) {
        return kEarlySubmitDefaultDraws;
    }
    if (value == 0U) {
        return 0U;
    }
    return static_cast<uint32_t>(std::clamp<uint64_t>(value, kEarlySubmitMinDraws, kEarlySubmitMaxDraws));
}

[[nodiscard]] constexpr uint32_t ResolveDeko3dEarlySubmitDraws(bool present, std::string_view firstLine) noexcept {
    return ParseEarlySubmitDraws(present, firstLine);
}

constexpr uint32_t kEarlySubmitMaxPartsPerFrame = 2U;
constexpr uint32_t kEarlySubmitAutoMaxPartsPerFrame = 3U;
constexpr uint32_t kEarlySubmitDefaultMaxPartsPerFrame = 1U;

// The optional second token of the same line (separated by whitespace or ',')
// overrides the steady-state early parts of a frame: absent or no second token
// defaults to `defaultParts` (1 = single kickoff at 64 draws, avoiding mid-frame
// WFI barrier stalls on heavy scenes), while "64 2" or "64,2" opts into the
// heavy-frame part 2. Anything that is not a number leaves the default; numbers
// are clamped to 1..`maxParts` (off is the first token's "0").
[[nodiscard]] constexpr uint32_t ParseEarlySubmitMaxParts(
    bool present, std::string_view firstLine,
    uint32_t maxParts = kEarlySubmitMaxPartsPerFrame,
    uint32_t defaultParts = kEarlySubmitDefaultMaxPartsPerFrame) noexcept {
    const uint32_t fallback = std::min(defaultParts, maxParts);
    if (!present || maxParts == 0U) {
        return fallback;
    }
    const auto isSep = [](char c) constexpr noexcept {
        return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == ',';
    };
    size_t at = 0U;
    while (at < firstLine.size() && isSep(firstLine[at])) ++at;  // leading separator
    while (at < firstLine.size() && !isSep(firstLine[at])) ++at; // first token
    while (at < firstLine.size() && isSep(firstLine[at])) ++at;  // separator
    if (at >= firstLine.size()) {
        return fallback;
    }
    uint64_t value = 0U;
    for (; at < firstLine.size() && !isSep(firstLine[at]); ++at) {
        const char c = firstLine[at];
        if (c < '0' || c > '9') {
            return fallback;
        }
        value = std::min<uint64_t>(value * 10U + static_cast<uint64_t>(c - '0'), 1U << 20U);
    }
    return static_cast<uint32_t>(std::clamp<uint64_t>(value, 1U, maxParts));
}

// The comparison cycle and the settings menu turn the switch around: on
// becomes off, and off becomes on with the default part size.
[[nodiscard]] constexpr uint32_t EffectiveEarlySubmitDraws(uint32_t configured, bool toggled) noexcept {
    if (!toggled) {
        return configured;
    }
    return configured != 0U ? 0U : kEarlySubmitDefaultDraws;
}

// Parts per frame are limited. Each Device::SubmitScenePart costs one
// unconditional DkBarrier_Full(0U) WFI drain plus one dkQueueFlush (~0.04 ms
// of nvhost IPC), so the steady-state schedule is an exact piecewise function
// of the recorded draw count `d` of the frame, the previous frame's draw count
// `prev`, the configured kickoff `perPart` (default 64) and the draw `p1` of
// the frame's last flush:
//
//   part 1 (GPU wakeup):  first draw with  d >= perPart, unless a similarly
//                         sized frame is about to end (d <= prev and
//                         d + perPart / 2 >= prev). Unchanged.
//   part 2 (heavy frame): first draw with  d >= PlanEarlySubmitSecondPartDraw
//                         = max(160, p1 + max(80, (prev - p1) / 2 if prev >= 180))
//                         and at least 80 draws since the last flush, unless
//                         the predicted tail is short
//                         (prev - 32 < d < prev + 32, prev != 0).
//   final part:           EndFrame, always.
//
// With the default perPart == 64 and a steady scene (prev == frame draws):
//   draws <  64          0 early parts          (1 flush per frame)
//   draws  64..96        0 early parts          (part 1 skipped: tail <= 32)
//   draws  97..191       1 early part  at 64    (part 2 skipped: tail < 32)
//   draws 192..256       2 early parts at 64, 160
//   draws 257..          2 early parts at 64, 64 + (draws - 64) / 2
//                        (300 -> 182, 350 -> 207, 380 -> 222, 400 -> 232)
// so a frame below 160 draws never pays a second flush, and a heavy frame no
// longer parks draws 65..N behind the EndFrame flush while the GPU sits idle
// after part 1. kEarlySubmitMaxPartsPerFrame is the hard steady-state cap that
// Device::SubmitScenePart enforces as well; the second token of
// config/deko3d_early_submit_draws lowers it (ParseEarlySubmitMaxParts).
//
// During cold-burst transition frames (e.g. 2D dialog -> 1st 3D frame uploading
// 70+ textures and growing a single open command list past >= 192 KiB or filling
// > 75% of the frame's 1 MiB command slice), a command-memory pressure safety
// valve allows up to kEarlySubmitSafetyMaxPartsPerFrame (12) emergency flushes
// so GPFIFO / nvGpuChannelKickoff never overflows. Even when
// deko3d_early_submit=0 disables steady-state early submit, an emergency flush
// still fires every kEarlySubmitDisabledEmergencyDraws (256) draws on huge cold
// room loads. Emergency flushes count as parts, so a frame that took one before
// part 1 gets at most one more steady-state part.
constexpr uint32_t kEarlySubmitSecondPartHeavyPreviousDraws = 180U; // legacy prev that predicts a heavy frame
constexpr uint32_t kEarlySubmitSecondPartMinFrameDraws = 160U;      // legacy floor (64-draw kickoff)
// Balanced floor/stride/tail used only by EarlySubmitPartsMode::Auto when a
// >= 96-draw scene has sustained GPU idle between part 1 and EndFrame: splits
// medium-heavy frames evenly (e.g. 40 | 33 | 34 at 107 draws, 40 | 57 | 58 at
// 155 draws, 40 | 82 | 83 at 205 draws) while keeping Fixed and explicit
// Aligned modes on the legacy >= 180-draw schedule.
constexpr uint32_t kEarlySubmitSecondPartBalancedPreviousDraws = 96U;
constexpr uint32_t kEarlySubmitSecondPartBalancedMinFrameDraws = 72U;
constexpr uint32_t kEarlySubmitSecondPartBalancedMinStrideDraws = 32U;
constexpr uint32_t kEarlySubmitSecondPartBalancedMinTailDraws = 24U;
constexpr uint32_t kEarlySubmitThirdPartMinStrideDraws = 28U;
constexpr uint32_t kEarlySubmitThirdPartMinTailDraws = 24U;
constexpr uint32_t kEarlySubmitSecondPartMinStrideDraws = 80U;      // legacy draws since the last flush
constexpr uint32_t kEarlySubmitSecondPartMinTailDraws = 32U;        // legacy predicted draws left after part 2
constexpr uint32_t kEarlySubmitSafetyMaxPartsPerFrame = 12U;
constexpr uint32_t kEarlySubmitPressureChunkThreshold = 3U; // >= 192 KiB open cmd list
constexpr uint32_t kEarlySubmitDisabledEmergencyDraws = 256U;
constexpr uint32_t kEarlySubmitCommandSliceBytes = 1U << 20;
constexpr uint32_t kEarlySubmitSlicePressureNumerator = 3U;
constexpr uint32_t kEarlySubmitSlicePressureDenominator = 4U; // > 75% of slice

[[nodiscard]] constexpr bool IsEarlySubmitSliceSpaceTight(
    uint32_t commandSliceUsedBytes,
    uint32_t commandSliceTotalBytes = kEarlySubmitCommandSliceBytes) noexcept {
    if (commandSliceTotalBytes == 0U) {
        return false;
    }
    return static_cast<uint64_t>(commandSliceUsedBytes) * kEarlySubmitSlicePressureDenominator >
           static_cast<uint64_t>(commandSliceTotalBytes) * kEarlySubmitSlicePressureNumerator;
}

[[nodiscard]] constexpr bool IsEarlySubmitCommandPressureHigh(
    uint32_t commandChunksSinceSubmit, uint32_t perPart, uint32_t drawsSincePart,
    uint32_t commandSliceUsedBytes = 0U,
    uint32_t commandSliceTotalBytes = kEarlySubmitCommandSliceBytes) noexcept {
    return commandChunksSinceSubmit >= kEarlySubmitPressureChunkThreshold ||
           IsEarlySubmitSliceSpaceTight(commandSliceUsedBytes, commandSliceTotalBytes) ||
           (perPart == 0U && drawsSincePart >= kEarlySubmitDisabledEmergencyDraws);
}

// Draws before the early kickoff: returns the configured draw count (default
// 40) when enabled so the GPU wakes up promptly at start of frame, and 0 when
// disabled.
[[nodiscard]] constexpr uint32_t EarlySubmitPartDraws(uint32_t configured,
                                                      [[maybe_unused]] uint32_t previousFrameDraws) noexcept {
    return configured;
}

// Minimum shaded draws before Part 1 kickoff after a depth prepass has already
// accumulated command-list work. Kept substantial (>= 24) because sliced
// PositionOnly depth prepasses finish rapidly on GM20B, so a tiny Part 1 would
// drain before Part 2 is recorded and starve the GPU.
constexpr uint32_t kEarlySubmitPrepassMinShadedDraws = 24U;

// Credits recorded depth-only prepass draws toward Part 1's wakeup threshold so
// GM20B starts executing the prepass + leading shaded draws earlier while still
// feeding enough shaded GPU work to cover Core 2 recording until Part 2 arrives.
// Unchanged when prepassDrawsThisFrame == 0.
[[nodiscard]] constexpr uint32_t AdjustEarlySubmitPart1ForPrepass(
    uint32_t perPart, uint32_t prepassDrawsThisFrame) noexcept {
    if (perPart == 0U || prepassDrawsThisFrame == 0U) {
        return perPart;
    }
    const uint32_t credit = prepassDrawsThisFrame / 4U;
    const uint32_t reduced = credit >= perPart ? 0U : (perPart - credit);
    const uint32_t floorDraws = std::min<uint32_t>(perPart, kEarlySubmitPrepassMinShadedDraws);
    return std::max<uint32_t>(floorDraws, reduced);
}

// The draw of the frame (1-based count of recorded draws) from which part 2
// may go out, given the draw `lastPartDraw` of the frame's last flush: halfway
// through the draws the previous frame predicts are left when that frame was
// heavy (prev >= 180), never closer than 80 draws to the last flush and never
// before draw 160. Monotonic in both arguments; saturates instead of wrapping.
[[nodiscard]] constexpr uint32_t PlanEarlySubmitSecondPartDraw(uint32_t lastPartDraw,
                                                               uint32_t previousFrameDraws,
                                                               bool balancedFloor = false) noexcept {
    const bool useBalanced =
        balancedFloor && previousFrameDraws >= kEarlySubmitSecondPartBalancedPreviousDraws;
    const uint32_t minFrameDraws =
        useBalanced ? kEarlySubmitSecondPartBalancedMinFrameDraws : kEarlySubmitSecondPartMinFrameDraws;
    const uint32_t minStrideDraws =
        useBalanced ? kEarlySubmitSecondPartBalancedMinStrideDraws : kEarlySubmitSecondPartMinStrideDraws;
    uint64_t stride = minStrideDraws;
    if ((useBalanced || previousFrameDraws >= kEarlySubmitSecondPartHeavyPreviousDraws) &&
        previousFrameDraws > lastPartDraw) {
        stride = std::max<uint64_t>(stride, (previousFrameDraws - lastPartDraw) / 2U);
    }
    const uint64_t at =
        std::max<uint64_t>(minFrameDraws, static_cast<uint64_t>(lastPartDraw) + stride);
    return static_cast<uint32_t>(std::min<uint64_t>(at, ~uint32_t{0}));
}

// Part 2 would be followed by fewer than the minimum tail draws of a similarly
// sized frame (the EndFrame flush is about to take them anyway), or the frame
// has only just outgrown the previous one (jitter of a steady scene, not a
// jump).
[[nodiscard]] constexpr bool IsEarlySubmitSecondPartTailShort(uint32_t drawsThisFrame,
                                                              uint32_t previousFrameDraws,
                                                              bool balancedFloor = false) noexcept {
    if (previousFrameDraws == 0U) {
        return false; // no prediction
    }
    const uint32_t minTail =
        (balancedFloor && previousFrameDraws >= kEarlySubmitSecondPartBalancedPreviousDraws)
            ? kEarlySubmitSecondPartBalancedMinTailDraws
            : kEarlySubmitSecondPartMinTailDraws;
    const uint64_t draws = drawsThisFrame;
    const uint64_t previous = previousFrameDraws;
    return draws + minTail > previous && draws < previous + minTail;
}

// Part 2 and later steady-state parts (only part 2 exists while
// kEarlySubmitMaxPartsPerFrame == 2): heavy frames only.
[[nodiscard]] constexpr bool ShouldSubmitSecondScenePart(uint32_t drawsThisFrame, uint32_t drawsSincePart,
                                                         uint32_t previousFrameDraws,
                                                         bool balancedFloor = false) noexcept {
    if (drawsSincePart == 0U || drawsSincePart > drawsThisFrame) {
        return false; // nothing recorded since the last flush / inconsistent counters
    }
    const bool useBalanced =
        balancedFloor && previousFrameDraws >= kEarlySubmitSecondPartBalancedPreviousDraws;
    const uint32_t minFrameDraws =
        useBalanced ? kEarlySubmitSecondPartBalancedMinFrameDraws : kEarlySubmitSecondPartMinFrameDraws;
    const uint32_t minStrideDraws =
        useBalanced ? kEarlySubmitSecondPartBalancedMinStrideDraws : kEarlySubmitSecondPartMinStrideDraws;
    if (drawsThisFrame < minFrameDraws || drawsSincePart < minStrideDraws) {
        return false;
    }
    if (drawsThisFrame < PlanEarlySubmitSecondPartDraw(drawsThisFrame - drawsSincePart, previousFrameDraws,
                                                       balancedFloor)) {
        return false;
    }
    return !IsEarlySubmitSecondPartTailShort(drawsThisFrame, previousFrameDraws, balancedFloor);
}

// Plans Part 2 or Part 3 in adaptive 3-part Auto mode:
// - Part 2 (partsSubmitted == 1): splits remaining draws into thirds
//   (last + max(28, (prev - last) / 3)), falling back to 2-part midpoint if
//   the predicted remaining frame cannot support both Part 2 and Part 3.
// - Part 3 (partsSubmitted == 2): splits remaining draws in half
//   (last + max(28, (prev - last) / 2)) while leaving >= 24 draws for EndFrame.
[[nodiscard]] constexpr uint32_t PlanEarlySubmitThirdModePartDraw(
    uint32_t lastPartDraw, uint32_t previousFrameDraws, uint32_t partsSubmittedThisFrame) noexcept {
    const uint32_t divisor = (partsSubmittedThisFrame <= 1U) ? 3U : 2U;
    uint64_t stride = kEarlySubmitThirdPartMinStrideDraws;
    if (previousFrameDraws > lastPartDraw) {
        stride = std::max<uint64_t>(stride, (previousFrameDraws - lastPartDraw) / divisor);
    }
    const uint64_t at = static_cast<uint64_t>(lastPartDraw) + stride;
    return static_cast<uint32_t>(std::min<uint64_t>(at, ~uint32_t{0}));
}

[[nodiscard]] constexpr bool ShouldSubmitThirdModeScenePart(
    uint32_t drawsThisFrame, uint32_t drawsSincePart, uint32_t partsSubmittedThisFrame,
    uint32_t previousFrameDraws) noexcept {
    if (drawsSincePart == 0U || drawsSincePart > drawsThisFrame) {
        return false;
    }
    const uint32_t lastPartDraw = drawsThisFrame - drawsSincePart;
    if (partsSubmittedThisFrame == 1U) {
        // Require enough remaining predicted draws for Part 2 + Part 3 + tail
        // when previousFrameDraws is known; otherwise fall back cleanly to the
        // balanced 2-part schedule so medium frames never split into tiny slices.
        if (previousFrameDraws > 0U &&
            static_cast<uint64_t>(lastPartDraw) + kEarlySubmitThirdPartMinStrideDraws * 2U +
                    kEarlySubmitThirdPartMinTailDraws >
                previousFrameDraws) {
            return ShouldSubmitSecondScenePart(drawsThisFrame, drawsSincePart, previousFrameDraws, true);
        }
        if (drawsSincePart < kEarlySubmitThirdPartMinStrideDraws) {
            return false;
        }
        if (drawsThisFrame < PlanEarlySubmitThirdModePartDraw(lastPartDraw, previousFrameDraws, 1U)) {
            return false;
        }
        if (previousFrameDraws > 0U &&
            static_cast<uint64_t>(drawsThisFrame) + kEarlySubmitThirdPartMinStrideDraws +
                    kEarlySubmitThirdPartMinTailDraws >
                previousFrameDraws &&
            drawsThisFrame < previousFrameDraws + kEarlySubmitThirdPartMinTailDraws) {
            return false;
        }
        return true;
    }
    if (partsSubmittedThisFrame == 2U) {
        if (drawsSincePart < kEarlySubmitThirdPartMinStrideDraws) {
            return false;
        }
        if (drawsThisFrame < PlanEarlySubmitThirdModePartDraw(lastPartDraw, previousFrameDraws, 2U)) {
            return false;
        }
        return !IsEarlySubmitSecondPartTailShort(drawsThisFrame, previousFrameDraws, true);
    }
    return false;
}

// Decides whether to submit the current partial scene to the GPU (the schedule
// above). Steady state: part 1 at `perPart` (~40) draws to wake the GPU
// promptly, skipped when a similarly sized previous frame ended within
// `perPart / 2` draws so short frames go in one final flush; then, on heavy
// frames only, part 2 (and part 3 in Auto 3-part mode), up to
// min(maxParts, kEarlySubmitMaxPartsPerFrame) in Fixed mode or
// min(maxParts, kEarlySubmitAutoMaxPartsPerFrame) when balancedSecondPart is true.
// When `commandPressureHigh` is true (>= 3 open command chunks, > 75% command
// slice used, or perPart == 0 with >= 256 draws), allows emergency safety flushes
// up to kEarlySubmitSafetyMaxPartsPerFrame. Never true with no draw since the
// last flush, so no part is ever empty.
[[nodiscard]] constexpr bool ShouldSubmitEarlyScenePart(
    uint32_t perPart, uint32_t drawsThisFrame, uint32_t drawsSincePart, uint32_t partsSubmittedThisFrame,
    uint32_t previousFrameDraws, bool commandPressureHigh = false,
    uint32_t maxParts = kEarlySubmitDefaultMaxPartsPerFrame,
    bool balancedSecondPart = false) noexcept {
    if (commandPressureHigh) {
        return partsSubmittedThisFrame < kEarlySubmitSafetyMaxPartsPerFrame && drawsSincePart > 0U;
    }
    if (perPart == 0U) {
        return drawsSincePart >= kEarlySubmitDisabledEmergencyDraws &&
               partsSubmittedThisFrame < kEarlySubmitSafetyMaxPartsPerFrame;
    }
    const uint32_t capLimit =
        balancedSecondPart ? kEarlySubmitAutoMaxPartsPerFrame : kEarlySubmitMaxPartsPerFrame;
    const uint32_t effectiveCap = std::min(maxParts, capLimit);
    if (partsSubmittedThisFrame >= effectiveCap) {
        return false;
    }
    if (partsSubmittedThisFrame != 0U) {
        if (balancedSecondPart && effectiveCap >= kEarlySubmitAutoMaxPartsPerFrame) {
            return ShouldSubmitThirdModeScenePart(drawsThisFrame, drawsSincePart, partsSubmittedThisFrame,
                                                  previousFrameDraws);
        }
        return ShouldSubmitSecondScenePart(drawsThisFrame, drawsSincePart, previousFrameDraws, balancedSecondPart);
    }
    if (drawsSincePart < perPart) {
        return false;
    }
    // Only skip the first kickoff near the end of a similarly sized frame; if
    // draw count jumped above a short previous frame (e.g. 2D dialog -> 3D),
    // previousFrameDraws is stale and must not starve the first kickoff.
    if (previousFrameDraws > 0U && drawsThisFrame <= previousFrameDraws &&
        drawsThisFrame + (perPart / 2U) >= previousFrameDraws) {
        return false;
    }
    return true;
}

// ---- Track 3 Wave D2a: boundary-aligned part 2 and the adaptive cap --------
//
// Part 2 of the schedule above goes out after a recorded draw, where the
// render target is dirty by definition, so Device::Submit() has to put a
// DkBarrier_Full(0U) WFI drain in the middle of the pass. That stall is why
// two parts were worse than one on GM20B. A drained boundary is the start of
// a draw at which a DkBarrier_Full is already the last thing recorded (no
// render target write since: Device::RenderTargetDirty() is false), so a
// submit there adds one dkQueueFlush and no barrier.
//
// The second token of config/deko3d_early_submit(_draws) picks how the parts
// of a frame are capped:
//   a number   Fixed: that many steady-state parts, part 2 after a draw as
//              before ("64 1", "64 2" keep their exact old meaning).
//   "aligned"  Aligned (diagnosis): part 2 always allowed, only at a drained
//              boundary.
//   "auto"     Auto: part 2 only at a drained boundary and only while the
//              adaptive controller below holds the cap at 2.
// No file, no second token or other text: kEarlySubmitDefaultPartsMode. The
// keywords are also read from the first token ("auto" alone: 64 draws, Auto).
enum class EarlySubmitPartsMode : uint8_t { Fixed = 0, Auto = 1, Aligned = 2 };
constexpr EarlySubmitPartsMode kEarlySubmitDefaultPartsMode = EarlySubmitPartsMode::Auto;

struct EarlySubmitPartsPolicy {
    EarlySubmitPartsMode Mode = kEarlySubmitDefaultPartsMode;
    // Fixed: the steady-state parts of a frame. Otherwise the cap of the parts
    // that go out after a draw (the kickoff), which is 1.
    uint32_t FixedParts = kEarlySubmitDefaultMaxPartsPerFrame;
    [[nodiscard]] constexpr bool operator==(const EarlySubmitPartsPolicy&) const noexcept = default;
};

[[nodiscard]] constexpr bool EarlySubmitTokenIs(std::string_view token, std::string_view lowerWord) noexcept {
    if (token.size() != lowerWord.size()) {
        return false;
    }
    for (size_t i = 0U; i < token.size(); ++i) {
        const char c = token[i];
        const char lower = (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
        if (lower != lowerWord[i]) {
            return false;
        }
    }
    return true;
}

[[nodiscard]] constexpr EarlySubmitPartsPolicy ParseEarlySubmitPartsPolicy(
    bool present, std::string_view firstLine, uint32_t maxParts = kEarlySubmitMaxPartsPerFrame) noexcept {
    const uint32_t kickoffParts = std::min(kEarlySubmitDefaultMaxPartsPerFrame, maxParts);
    const EarlySubmitPartsPolicy fallback{kEarlySubmitDefaultPartsMode, kickoffParts};
    if (!present) {
        return fallback;
    }
    const auto isSep = [](char c) constexpr noexcept {
        return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == ',';
    };
    const auto nextToken = [&](size_t& at) constexpr noexcept {
        while (at < firstLine.size() && isSep(firstLine[at])) ++at;
        const size_t begin = at;
        while (at < firstLine.size() && !isSep(firstLine[at])) ++at;
        return firstLine.substr(begin, at - begin);
    };
    const auto keyword = [&](std::string_view token, EarlySubmitPartsPolicy& out) constexpr noexcept {
        if (EarlySubmitTokenIs(token, "auto")) {
            out = {EarlySubmitPartsMode::Auto, kickoffParts};
            return true;
        }
        if (EarlySubmitTokenIs(token, "aligned")) {
            out = {EarlySubmitPartsMode::Aligned, kickoffParts};
            return true;
        }
        return false;
    };
    size_t at = 0U;
    const std::string_view first = nextToken(at);
    const std::string_view second = nextToken(at);
    EarlySubmitPartsPolicy policy = fallback;
    if (second.empty()) {
        (void)keyword(first, policy);
        return policy;
    }
    if (keyword(second, policy)) {
        return policy;
    }
    for (const char c : second) {
        if (c < '0' || c > '9') {
            (void)keyword(first, policy);
            return policy; // other text leaves the default
        }
    }
    return {EarlySubmitPartsMode::Fixed, ParseEarlySubmitMaxParts(true, firstLine, maxParts)};
}

// Depth-only prepass draws execute ~10x faster on Tegra X1 than shaded draws
// (no fragment shader or texture fetches). Excluding them from steady-state
// early-submit draw counters prevents part 1 from firing mid-prepass with
// < 0.3 ms of GPU work and starving the GPU while shaded draws are recorded;
// command-buffer pressure safety still tracks every recorded draw.
[[nodiscard]] constexpr bool EarlySubmitCountsDrawInSteadyState(bool depthOnly) noexcept {
    return !depthOnly;
}

// Excludes both depth-only prepass copies and alpha-zero-drop draws from
// consuming Part 1's initial kickoff draw budget so Part 1 does not flush early
// on discarded transparent particle quads before substantial opaque work is recorded.
[[nodiscard]] constexpr bool EarlySubmitCountsDrawForPart1(bool depthOnly, bool alphaZeroDrop) noexcept {
    return !depthOnly && !alphaZeroDrop;
}

// Wave D2b: the aligned part 2 is asked at the START of a draw and flushes only
// the draws recorded before it, so the kind of the draw that follows does not
// change what the part holds. A depth-only prepass segment is emitted right
// after the fills, transfers and stencil runs that end the previous segment,
// which makes its first copy the usual place of a drained boundary: skipping
// depth-only draws there (as the post-draw kickoff must) lets the copies dirty
// the target before the first shaded draw looks, the window expires, and the
// frame is counted as an aligned miss (feeding the unaligned fallback and its
// mid-pass barrier). The window itself still counts shaded draws only.
[[nodiscard]] constexpr bool EarlySubmitAlignedBoundaryChecksDraw([[maybe_unused]] bool depthOnly) noexcept {
    return true;
}

// What a frame does with the policy: the cap handed to
// ShouldSubmitEarlyScenePart (parts after a draw) and whether part 2 is looked
// for at drained boundaries (PlanAlignedSecondScenePart). `adaptiveMaxParts`
// is EarlySubmitAdaptiveController::MaxParts() and `unalignedFallback` is
// EarlySubmitAdaptiveController::UnalignedFallback().
struct EarlySubmitFrameParts {
    uint32_t PostDrawMaxParts = kEarlySubmitDefaultMaxPartsPerFrame;
    bool AlignedSecondPart = false;
    bool BalancedSecondPart = false;
    [[nodiscard]] constexpr bool operator==(const EarlySubmitFrameParts&) const noexcept = default;
};
[[nodiscard]] constexpr EarlySubmitFrameParts PlanEarlySubmitFrameParts(const EarlySubmitPartsPolicy& policy,
                                                                        uint32_t adaptiveMaxParts,
                                                                        bool unalignedFallback = false) noexcept {
    switch (policy.Mode) {
        case EarlySubmitPartsMode::Fixed:
            return {policy.FixedParts, false, false};
        case EarlySubmitPartsMode::Aligned:
            return {std::min(policy.FixedParts, 1U), policy.FixedParts != 0U, false};
        case EarlySubmitPartsMode::Auto:
        default:
            if (policy.FixedParts != 0U && adaptiveMaxParts >= kEarlySubmitAutoMaxPartsPerFrame) {
                return {kEarlySubmitAutoMaxPartsPerFrame, false, true};
            }
            if (policy.FixedParts != 0U && adaptiveMaxParts >= 2U && unalignedFallback) {
                return {kEarlySubmitMaxPartsPerFrame, false, true};
            }
            return {std::min(policy.FixedParts, 1U), policy.FixedParts != 0U && adaptiveMaxParts >= 2U,
                    policy.FixedParts != 0U && adaptiveMaxParts >= 2U};
    }
}

// Part 2 at a drained boundary. Asked at the start of a draw, before anything
// of it that writes a render target is recorded, with the draws recorded so
// far. The window opens at the draw the unaligned schedule would have used
// (PlanEarlySubmitSecondPartDraw, with its 160-draw floor and 80-draw stride)
// and stays open for kEarlySubmitAlignedWindowDraws more draws; the first
// drained boundary in it takes the part. No drained boundary in the window:
// no part 2 in this frame (Expired), never a barrier of its own.
constexpr uint32_t kEarlySubmitAlignedWindowDraws = 24U;

enum class EarlySubmitAlignedStep : uint8_t {
    NotArmed = 0, // off, no kickoff yet, the frame's parts are used up
    Early = 1,    // before the window
    Waiting = 2,  // in the window, the boundary is not drained
    TailShort = 3, // in the window, the frame is about to end
    Submit = 4,   // in the window at a drained boundary
    Expired = 5,  // past the window
};

[[nodiscard]] constexpr EarlySubmitAlignedStep PlanAlignedSecondScenePart(
    uint32_t perPart, uint32_t drawsRecorded, uint32_t drawsSincePart, uint32_t partsSubmittedThisFrame,
    uint32_t previousFrameDraws, bool boundaryDrained, bool balancedFloor = false) noexcept {
    if (perPart == 0U || partsSubmittedThisFrame == 0U || partsSubmittedThisFrame >= kEarlySubmitMaxPartsPerFrame) {
        return EarlySubmitAlignedStep::NotArmed;
    }
    if (drawsSincePart == 0U || drawsSincePart > drawsRecorded) {
        return EarlySubmitAlignedStep::NotArmed; // nothing since the last flush / inconsistent counters
    }
    const bool useBalanced =
        balancedFloor && previousFrameDraws >= kEarlySubmitSecondPartBalancedPreviousDraws;
    const uint32_t minFrameDraws =
        useBalanced ? kEarlySubmitSecondPartBalancedMinFrameDraws : kEarlySubmitSecondPartMinFrameDraws;
    const uint32_t minStrideDraws =
        useBalanced ? kEarlySubmitSecondPartBalancedMinStrideDraws : kEarlySubmitSecondPartMinStrideDraws;
    if (drawsRecorded < minFrameDraws || drawsSincePart < minStrideDraws) {
        return EarlySubmitAlignedStep::Early;
    }
    const uint32_t planned =
        PlanEarlySubmitSecondPartDraw(drawsRecorded - drawsSincePart, previousFrameDraws, balancedFloor);
    if (drawsRecorded < planned) {
        return EarlySubmitAlignedStep::Early;
    }
    const uint32_t windowDraws =
        (useBalanced && previousFrameDraws > planned + 1U)
            ? std::min<uint32_t>(kEarlySubmitAlignedWindowDraws, previousFrameDraws - planned - 2U)
            : kEarlySubmitAlignedWindowDraws;
    if (drawsRecorded - planned > windowDraws) {
        if (IsEarlySubmitSecondPartTailShort(planned, previousFrameDraws, balancedFloor) &&
            IsEarlySubmitSecondPartTailShort(drawsRecorded, previousFrameDraws, balancedFloor)) {
            return EarlySubmitAlignedStep::TailShort;
        }
        return EarlySubmitAlignedStep::Expired;
    }
    if (IsEarlySubmitSecondPartTailShort(drawsRecorded, previousFrameDraws, balancedFloor)) {
        return EarlySubmitAlignedStep::TailShort;
    }
    return boundaryDrained ? EarlySubmitAlignedStep::Submit : EarlySubmitAlignedStep::Waiting;
}

// One finished frame as the GPU timed it (Device::CollectTimestamps): the
// waits between its submitted parts, its busy time (scene without the waits,
// plus the tail), the time of its GpuMark::Barrier runs and its recorded draws.
struct EarlySubmitGpuSample {
    uint32_t Draws = 0;
    uint64_t IdleNs = 0;
    uint64_t BusyNs = 0;
    uint64_t BarrierNs = 0;
    bool AlignedPartMissed = false;
    bool HadPrepass = false;
};

// The adaptive cap of Auto: 1 part (the kickoff) or 2 (kickoff + aligned part
// 2), decided from windows of heavy frames.
//
// Heavy frame: >= 96 recorded draws (the smallest steady frame the balanced
// Auto schedule gives a part 2: 72-draw floor + 24-draw minimum tail). Lighter
// frames are not counted; a frame busy for more than two refreshes (a hitch, a
// cold burst) is not counted either.
//
//   1 -> 2  A window of 32 heavy frames whose mean idle is >= 0.50 ms, with
//           half of its frames or more at >= 0.50 ms each. No busy cap: a GPU
//           that is busy 13 ms and idle 1 ms is the frame that misses its
//           refresh because of the wait. The window's means are the baseline.
//   2 -> 1  Every later window of 32 heavy frames is checked, in this order:
//           barrier  mean barrier > reference barrier + 0.25 ms;
//           idle     mean idle did not drop below the baseline idle by
//                    max(0.20 ms, a quarter of the baseline idle);
//           busy     mean busy > reference busy + max(0.50 ms, half of the
//                    idle that was saved).
//           The reference is the baseline for the first window after the raise
//           (the probe) and the last window that passed after that. A failed
//           check drops the cap to 1 and holds it there for 300 frames, twice
//           as long after every further failure (up to 9600); 8 windows that
//           pass in a row end the doubling.
//   120 light frames in a row at cap 2: back to 1 without a holdoff (the next
//   heavy scene gets a baseline of its own).
//
// The 4 frames after every change of the cap are skipped: they were recorded,
// or were in flight, under the old cap.
constexpr uint32_t kEarlySubmitAdaptiveWindowFrames = 32U;
constexpr uint32_t kEarlySubmitAdaptiveSettleFrames = 4U;
constexpr uint32_t kEarlySubmitAdaptiveMinFrameDraws =
    kEarlySubmitSecondPartBalancedMinFrameDraws + kEarlySubmitSecondPartBalancedMinTailDraws;
constexpr uint64_t kEarlySubmitAdaptiveRaiseIdleNs = 500'000U;
constexpr uint64_t kEarlySubmitAdaptiveRaiseThirdPartIdleNs = 750'000U;
constexpr uint32_t kEarlySubmitAdaptiveThirdPartMinFrameDraws = 120U;
constexpr uint64_t kEarlySubmitAdaptiveMaxSampleBusyNs = 33'333'333U;
constexpr uint64_t kEarlySubmitAdaptiveBarrierSlackNs = 250'000U;
// Unaligned mid-scene splits incur one extra flush/sync barrier (~0.25-0.35 ms)
// that is already included in BusyNs. During the initial unaligned probe window,
// allow up to half the realized idle savings (capped at 0.60 ms) while still
// enforcing the full BusyNs net-win guard; steady-state windows keep strict
// kEarlySubmitAdaptiveBarrierSlackNs (0.25 ms).
constexpr uint64_t kEarlySubmitAdaptiveUnalignedBarrierCapNs = 600'000U;
constexpr uint64_t kEarlySubmitAdaptiveBusySlackNs = 500'000U;
constexpr uint64_t kEarlySubmitAdaptiveMinIdleGainNs = 200'000U;
constexpr uint64_t kEarlySubmitAdaptiveMaxIdleGainNs = 500'000U;
constexpr uint64_t kEarlySubmitAdaptiveMinTotalGainNs = 250'000U;
constexpr uint64_t kEarlySubmitAdaptiveWarmupBaselineIdleNs = 5'000'000U;
constexpr uint32_t kEarlySubmitAdaptiveHoldoffBaseFrames = 300U;
constexpr uint32_t kEarlySubmitAdaptiveHoldoffMaxShift = 5U;
constexpr uint32_t kEarlySubmitAdaptiveStableWindows = 8U;
constexpr uint32_t kEarlySubmitAdaptiveLightResetFrames = 120U;
// Require consecutive failing steady-state windows before rolling a confirmed
// 2-part scene back to 1 part on idle drift alone (probing, barrier spikes, and
// busy regressions still roll back immediately on a single window).
constexpr uint8_t kEarlySubmitAdaptiveSteadyIdleMissLimit = 2U;

enum class EarlySubmitAdaptiveEvent : uint8_t {
    None = 0,
    Raised = 1,                  // 1 -> 2
    Confirmed = 2,               // the probe window passed
    Kept = 3,                    // a later window passed
    RollbackBarrier = 4,         // 2 -> 1
    RollbackIdle = 5,            // 2 -> 1
    RollbackBusy = 6,            // 2 -> 1
    LightReset = 7,              // 2/3 -> 1 without a holdoff
    FallbackUnaligned = 8,       // aligned part 2 missed >= 50% of window while idle >= 0.5 ms -> probe unaligned part 2
    RaisedThirdPart = 9,         // 2 -> 3 (Auto only, when 2-part confirmed still has >= 0.75 ms idle)
    RollbackThirdPartBarrier = 10, // 3 -> 2
    RollbackThirdPartIdle = 11,    // 3 -> 2
    RollbackThirdPartBusy = 12,    // 3 -> 2
};

[[nodiscard]] constexpr bool IsEarlySubmitAdaptiveRollback(EarlySubmitAdaptiveEvent event) noexcept {
    return event == EarlySubmitAdaptiveEvent::RollbackBarrier || event == EarlySubmitAdaptiveEvent::RollbackIdle ||
           event == EarlySubmitAdaptiveEvent::RollbackBusy ||
           event == EarlySubmitAdaptiveEvent::RollbackThirdPartBarrier ||
           event == EarlySubmitAdaptiveEvent::RollbackThirdPartIdle ||
           event == EarlySubmitAdaptiveEvent::RollbackThirdPartBusy;
}

[[nodiscard]] constexpr const char* EarlySubmitAdaptiveEventName(EarlySubmitAdaptiveEvent event) noexcept {
    switch (event) {
        case EarlySubmitAdaptiveEvent::Raised: return "raised to 2 parts";
        case EarlySubmitAdaptiveEvent::Confirmed: return "parts confirmed";
        case EarlySubmitAdaptiveEvent::Kept: return "parts kept";
        case EarlySubmitAdaptiveEvent::RollbackBarrier: return "back to 1 part: barrier time rose";
        case EarlySubmitAdaptiveEvent::RollbackIdle: return "back to 1 part: idle time did not drop";
        case EarlySubmitAdaptiveEvent::RollbackBusy: return "back to 1 part: busy time rose";
        case EarlySubmitAdaptiveEvent::LightReset: return "back to 1 part: light scene";
        case EarlySubmitAdaptiveEvent::FallbackUnaligned: return "falling back to unaligned 2 parts";
        case EarlySubmitAdaptiveEvent::RaisedThirdPart: return "raised to 3 parts";
        case EarlySubmitAdaptiveEvent::RollbackThirdPartBarrier: return "back to 2 parts: barrier time rose";
        case EarlySubmitAdaptiveEvent::RollbackThirdPartIdle: return "back to 2 parts: idle time did not drop";
        case EarlySubmitAdaptiveEvent::RollbackThirdPartBusy: return "back to 2 parts: busy time rose";
        case EarlySubmitAdaptiveEvent::None:
        default: return "none";
    }
}

class EarlySubmitAdaptiveController {
  public:
    struct Means {
        uint64_t IdleNs = 0;
        uint64_t BusyNs = 0;
        uint64_t BarrierNs = 0;
        [[nodiscard]] constexpr bool operator==(const Means&) const noexcept = default;
    };

    // One finished frame, in the order the frames were recorded.
    constexpr EarlySubmitAdaptiveEvent Observe(const EarlySubmitGpuSample& sample) noexcept {
        const bool modeChangedBeforeObserve = std::exchange(mModeChangedSinceObserve, false);
        const bool prepassFlipped = mHaveSamplePrepass && (sample.HadPrepass != mLastSamplePrepass);
        mHaveSamplePrepass = true;
        mLastSamplePrepass = sample.HadPrepass;
        if (prepassFlipped && !modeChangedBeforeObserve) {
            NotePipelineModeChanged();
            mModeChangedSinceObserve = false;
        }
        if (mHoldoffFrames != 0U) {
            --mHoldoffFrames;
        }
        if (mThirdPartHoldoffFrames != 0U) {
            --mThirdPartHoldoffFrames;
        }
        if (mSettleFrames != 0U) {
            --mSettleFrames;
            return EarlySubmitAdaptiveEvent::None;
        }
        if (sample.Draws < kEarlySubmitAdaptiveMinFrameDraws) {
            if (++mLightRun < kEarlySubmitAdaptiveLightResetFrames) {
                return EarlySubmitAdaptiveEvent::None;
            }
            mLightRun = 0U;
            ClearWindow();
            if (mMaxParts < 2U) {
                return EarlySubmitAdaptiveEvent::None;
            }
            DropToOnePart();
            return EarlySubmitAdaptiveEvent::LightReset;
        }
        mLightRun = 0U;
        if (sample.BusyNs > kEarlySubmitAdaptiveMaxSampleBusyNs) {
            return EarlySubmitAdaptiveEvent::None;
        }
        if (mMaxParts < 2U && mHoldoffFrames != 0U) {
            ClearWindow();
            return EarlySubmitAdaptiveEvent::None;
        }
        mSum.IdleNs += sample.IdleNs;
        mSum.BusyNs += sample.BusyNs;
        mSum.BarrierNs += sample.BarrierNs;
        mWindowDrawsSum += sample.Draws;
        if (sample.IdleNs >= kEarlySubmitAdaptiveRaiseIdleNs) {
            ++mWindowIdleFrames;
        }
        if (sample.IdleNs >= kEarlySubmitAdaptiveRaiseThirdPartIdleNs) {
            ++mWindowThirdPartIdleFrames;
        }
        if (sample.AlignedPartMissed) {
            ++mWindowAlignedMisses;
        }
        if (sample.HadPrepass) {
            ++mWindowPrepassFrames;
        }
        if (++mWindowFrames < kEarlySubmitAdaptiveWindowFrames) {
            return EarlySubmitAdaptiveEvent::None;
        }
        const Means means{mSum.IdleNs / kEarlySubmitAdaptiveWindowFrames,
                          mSum.BusyNs / kEarlySubmitAdaptiveWindowFrames,
                          mSum.BarrierNs / kEarlySubmitAdaptiveWindowFrames};
        const uint32_t meanDraws = static_cast<uint32_t>(mWindowDrawsSum / kEarlySubmitAdaptiveWindowFrames);
        const uint32_t idleFrames = mWindowIdleFrames;
        const uint32_t thirdPartIdleFrames = mWindowThirdPartIdleFrames;
        const uint32_t alignedMisses = mWindowAlignedMisses;
        const uint32_t prepassFrames = mWindowPrepassFrames;
        ClearWindow();
        mLastWindow = means;
        if (mMaxParts < 2U) {
            if (means.IdleNs < kEarlySubmitAdaptiveRaiseIdleNs ||
                idleFrames * 2U < kEarlySubmitAdaptiveWindowFrames) {
                return EarlySubmitAdaptiveEvent::None;
            }
            mBaseline = means;
            mReference = means;
            mMaxParts = 2U;
            mUnalignedFallback = false;
            mBaselineFromPartialSplit = false;
            mProbe = true;
            mPassedWindows = 0U;
            mSteadyIdleMisses = 0U;
            mSettleFrames = kEarlySubmitAdaptiveSettleFrames;
            ++mRaises;
            return EarlySubmitAdaptiveEvent::Raised;
        }
        if (mMaxParts >= kEarlySubmitAutoMaxPartsPerFrame) {
            if (mReReferenceNextWindow) {
                mReReferenceNextWindow = false;
                mReference.BusyNs = means.BusyNs;
                mReference.BarrierNs = means.BarrierNs;
                mThirdPartBaseline.BusyNs = means.BusyNs;
                mThirdPartBaseline.BarrierNs = means.BarrierNs;
                mTwoPartBaseline.BusyNs = means.BusyNs;
                mTwoPartBaseline.BarrierNs = means.BarrierNs;
                mTwoPartReference.BusyNs = means.BusyNs;
                mTwoPartReference.BarrierNs = means.BarrierNs;
                return EarlySubmitAdaptiveEvent::Kept;
            }
            const uint64_t needGain3 = std::clamp(
                mThirdPartBaseline.IdleNs / 4U, kEarlySubmitAdaptiveMinIdleGainNs, kEarlySubmitAdaptiveMaxIdleGainNs);
            const uint64_t baseTotal3 = mThirdPartBaseline.IdleNs + mThirdPartBaseline.BusyNs;
            const uint64_t winTotal3 = means.IdleNs + means.BusyNs;
            const uint64_t idleGain3 =
                (mThirdPartBaseline.IdleNs > means.IdleNs) ? (mThirdPartBaseline.IdleNs - means.IdleNs) : 0U;
            const bool netWin3 = (winTotal3 + kEarlySubmitAdaptiveMinTotalGainNs <= baseTotal3);
            const bool idleOk3 =
                (means.IdleNs + needGain3 <= mThirdPartBaseline.IdleNs) || netWin3 ||
                (!mProbe && winTotal3 <= baseTotal3);
            const uint64_t gain3 = idleOk3 ? idleGain3 : 0U;
            uint64_t barrierSlack3 = kEarlySubmitAdaptiveBarrierSlackNs;
            if (idleOk3) {
                const uint64_t proportionalCap =
                    std::min(kEarlySubmitAdaptiveUnalignedBarrierCapNs, gain3 / 2U);
                if (proportionalCap > barrierSlack3) {
                    barrierSlack3 = proportionalCap;
                }
            }
            if (means.BarrierNs > mReference.BarrierNs + barrierSlack3 && !netWin3) {
                return RollBackToTwoParts(EarlySubmitAdaptiveEvent::RollbackThirdPartBarrier);
            }
            if (!idleOk3) {
                return RollBackToTwoParts(EarlySubmitAdaptiveEvent::RollbackThirdPartIdle);
            }
            const uint64_t busyRef3 = std::max(mReference.BusyNs, mThirdPartBaseline.BusyNs);
            if (means.BusyNs > busyRef3 + std::max(kEarlySubmitAdaptiveBusySlackNs, gain3 / 2U) && !netWin3) {
                return RollBackToTwoParts(EarlySubmitAdaptiveEvent::RollbackThirdPartBusy);
            }
            mReference.BusyNs = means.BusyNs;
            mReference.BarrierNs = means.BarrierNs;
            if (++mThirdPartPassedWindows >= kEarlySubmitAdaptiveStableWindows) {
                mThirdPartPassedWindows = kEarlySubmitAdaptiveStableWindows;
                mThirdPartHoldoffLevel = 0U;
            }
            const bool probe = std::exchange(mProbe, false);
            return probe ? EarlySubmitAdaptiveEvent::Confirmed : EarlySubmitAdaptiveEvent::Kept;
        }
        // If single-render-target scenes never expose a drained mid-pass
        // boundary (>= 50% aligned misses) and GPU idle remains >= 0.50 ms,
        // probe unaligned part 2 against the true 1-part baseline under the
        // exact same barrier/idle/busy rollback guards. Preserve a valid
        // steady-state 1-part baseline (<= 5 ms idle) whenever partial aligned
        // splits occurred OR the aligned-miss window had equal/worse idle; when
        // replacing a warmup-polluted (> 5 ms) or prior baseline with the
        // aligned-2-part window, flag mBaselineFromPartialSplit so genuine net
        // GPU wins in the unaligned probe are not falsely rolled back.
        if (!mUnalignedFallback && alignedMisses * 2U >= kEarlySubmitAdaptiveWindowFrames &&
            means.IdleNs >= kEarlySubmitAdaptiveRaiseIdleNs) {
            const bool preserveTrueOnePartBaseline =
                mBaseline.IdleNs <= kEarlySubmitAdaptiveWarmupBaselineIdleNs &&
                (alignedMisses < kEarlySubmitAdaptiveWindowFrames ||
                 means.IdleNs >= mBaseline.IdleNs);
            if (preserveTrueOnePartBaseline) {
                if (alignedMisses < kEarlySubmitAdaptiveWindowFrames) {
                    mBaseline.IdleNs = std::max(mBaseline.IdleNs, means.IdleNs);
                    mBaseline.BusyNs = std::max(mBaseline.BusyNs, means.BusyNs);
                    mBaseline.BarrierNs = std::min(mBaseline.BarrierNs, means.BarrierNs);
                }
                mBaselineFromPartialSplit = false;
            } else {
                mBaseline = means;
                mBaselineFromPartialSplit = true;
            }
            mReference = means;
            mUnalignedFallback = true;
            mProbe = true;
            mReReferenceNextWindow = false;
            mPassedWindows = 0U;
            mSteadyIdleMisses = 0U;
            mSettleFrames = kEarlySubmitAdaptiveSettleFrames;
            return EarlySubmitAdaptiveEvent::FallbackUnaligned;
        }
        const uint64_t needGain = std::clamp(
            mBaseline.IdleNs / 4U, kEarlySubmitAdaptiveMinIdleGainNs, kEarlySubmitAdaptiveMaxIdleGainNs);
        const uint64_t baselineTotalNs = mBaseline.IdleNs + mBaseline.BusyNs;
        const uint64_t windowTotalNs = means.IdleNs + means.BusyNs;
        // After a DRS, dock, or prepass mode change, re-reference busy & barrier
        // on the first full window at the new pipeline mode instead of rolling
        // back across mode transitions. (mBaseline.IdleNs stays preserved so
        // 2-part idle savings remain measured against the 1-part baseline.)
        if (mReReferenceNextWindow) {
            mReReferenceNextWindow = false;
            mReference.BusyNs = means.BusyNs;
            mReference.BarrierNs = means.BarrierNs;
            mBaseline.BusyNs = means.BusyNs;
            mBaseline.BarrierNs = means.BarrierNs;
            return EarlySubmitAdaptiveEvent::Kept;
        }
        const bool idleDroppedQuarter = (means.IdleNs + needGain <= mBaseline.IdleNs);
        const uint64_t idleGain = (mBaseline.IdleNs > means.IdleNs) ? (mBaseline.IdleNs - means.IdleNs) : 0U;
        const uint64_t needTotalGain = std::max(needGain, kEarlySubmitAdaptiveMinTotalGainNs);
        const bool netGpuTotalWin =
            idleGain >= kEarlySubmitAdaptiveMinIdleGainNs &&
            means.BusyNs < mBaseline.BusyNs &&
            (windowTotalNs + needTotalGain <= baselineTotalNs);
        // Note: BusyNs (GpuSceneSplit::Busy() + tail) already includes BarrierNs,
        // so windowTotalNs and baselineTotalNs represent exact total GPU time
        // without double-counting barriers.
        const bool netAnyTotalWin =
            (windowTotalNs + kEarlySubmitAdaptiveMinTotalGainNs <= baselineTotalNs);
        const bool netSteadyTotalWin = !mProbe && netAnyTotalWin;
        // When FallbackUnaligned had to replace a warmup-spike (> 5 ms)
        // baseline using a window that already included aligned 2-part splits,
        // mBaseline.IdleNs understates true 1-part idle (e.g. 0.50-1.90 ms).
        // Accept genuine relative drops (>= 25% without the 0.20 ms floor),
        // already-low idle (<= 0.40 ms), net total GPU wins (>= 0.25 ms), or
        // steady-state windows whose total GPU time remains <= baselineTotalNs.
        const bool partialSplitIdleOk =
            mBaselineFromPartialSplit &&
            ((!mProbe && windowTotalNs <= baselineTotalNs) ||
             (means.IdleNs <= mBaseline.IdleNs &&
              (means.IdleNs * 4U <= mBaseline.IdleNs * 3U ||
               means.IdleNs <= 400'000ULL ||
               netAnyTotalWin ||
               (!mProbe && means.IdleNs < mBaseline.IdleNs))));
        const bool idleDroppedEnough =
            idleDroppedQuarter || netGpuTotalWin || netSteadyTotalWin || partialSplitIdleOk;
        const uint64_t gain = idleDroppedEnough ? idleGain : 0U;
        uint64_t barrierSlack = kEarlySubmitAdaptiveBarrierSlackNs;
        if (mUnalignedFallback && idleDroppedEnough) {
            const uint64_t proportionalCap =
                std::min(kEarlySubmitAdaptiveUnalignedBarrierCapNs, gain / 2U);
            if (proportionalCap > barrierSlack) {
                barrierSlack = proportionalCap;
            }
        }
        if (means.BarrierNs > mReference.BarrierNs + barrierSlack && !netSteadyTotalWin) {
            return RollBack(EarlySubmitAdaptiveEvent::RollbackBarrier);
        }
        // Guard busy regression against max(mReference.BusyNs, mBaseline.BusyNs)
        // so transient light windows never ratchet the reference below the true
        // 1-part baseline and trigger false rollbacks while still faster than 1 part.
        // Never roll back a window (probe or steady) whose net total GPU time
        // (busy + idle) remains at least 0.25 ms faster than the 1-part baseline.
        const uint64_t busyRef = std::max(mReference.BusyNs, mBaseline.BusyNs);
        if (!idleDroppedEnough) {
            if (means.BusyNs > busyRef + kEarlySubmitAdaptiveBusySlackNs && !netAnyTotalWin) {
                return RollBack(EarlySubmitAdaptiveEvent::RollbackBusy);
            }
            if (mProbe || ++mSteadyIdleMisses >= kEarlySubmitAdaptiveSteadyIdleMissLimit) {
                return RollBack(EarlySubmitAdaptiveEvent::RollbackIdle);
            }
            return EarlySubmitAdaptiveEvent::Kept;
        }
        mSteadyIdleMisses = 0U;
        if (means.BusyNs > busyRef + std::max(kEarlySubmitAdaptiveBusySlackNs, gain / 2U) &&
            !netAnyTotalWin) {
            return RollBack(EarlySubmitAdaptiveEvent::RollbackBusy);
        }
        mReference.BusyNs = means.BusyNs;
        mReference.BarrierNs = means.BarrierNs;
        if (++mPassedWindows >= kEarlySubmitAdaptiveStableWindows) {
            mPassedWindows = kEarlySubmitAdaptiveStableWindows;
            mHoldoffLevel = 0U;
        }
        const bool probe = std::exchange(mProbe, false);
        if (!probe && mThirdPartHoldoffFrames == 0U &&
            means.IdleNs >= kEarlySubmitAdaptiveRaiseThirdPartIdleNs &&
            thirdPartIdleFrames * 2U >= kEarlySubmitAdaptiveWindowFrames &&
            (meanDraws >= kEarlySubmitAdaptiveThirdPartMinFrameDraws ||
             prepassFrames * 2U >= kEarlySubmitAdaptiveWindowFrames)) {
            mTwoPartBaseline = mBaseline;
            mTwoPartReference = mReference;
            mTwoPartUnalignedFallback = mUnalignedFallback;
            mTwoPartBaselineFromPartialSplit = mBaselineFromPartialSplit;
            mThirdPartBaseline = means;
            mReference = means;
            mMaxParts = kEarlySubmitAutoMaxPartsPerFrame;
            mProbe = true;
            mThirdPartPassedWindows = 0U;
            mSettleFrames = kEarlySubmitAdaptiveSettleFrames;
            ++mRaises;
            return EarlySubmitAdaptiveEvent::RaisedThirdPart;
        }
        return probe ? EarlySubmitAdaptiveEvent::Confirmed : EarlySubmitAdaptiveEvent::Kept;
    }

    // Called on DRS scale steps and dock transitions: discard the mixed-scale
    // partial window, settle for kEarlySubmitAdaptiveSettleFrames, and re-reference
    // busy & barrier on the first full window at the new resolution scale.
    constexpr void NoteRenderScaleChanged() noexcept {
        ClearWindow();
        mModeChangedSinceObserve = true;
        mSteadyIdleMisses = 0U;
        if (mMaxParts >= 2U) {
            mSettleFrames = kEarlySubmitAdaptiveSettleFrames;
            if (!mProbe) {
                mReReferenceNextWindow = true;
            }
        }
    }

    // Called when a pipeline mode (such as DepthPrepass 0 <-> 1) flips: discard
    // the mixed partial window, settle for kEarlySubmitAdaptiveSettleFrames, and
    // re-reference busy & barrier on the first full window at the new mode
    // (including during a probe window so prepass trials never cause false
    // busy/barrier rollbacks).
    constexpr void NotePipelineModeChanged() noexcept {
        ClearWindow();
        mModeChangedSinceObserve = true;
        mSteadyIdleMisses = 0U;
        if (mMaxParts >= 2U) {
            mSettleFrames = kEarlySubmitAdaptiveSettleFrames;
            mReReferenceNextWindow = true;
        }
    }

    [[nodiscard]] constexpr uint32_t MaxParts() const noexcept { return mMaxParts; }
    [[nodiscard]] constexpr bool UnalignedFallback() const noexcept { return mUnalignedFallback; }
    [[nodiscard]] constexpr bool Probing() const noexcept { return mProbe; }
    [[nodiscard]] constexpr bool ReReferencePending() const noexcept { return mReReferenceNextWindow; }
    [[nodiscard]] constexpr uint32_t HoldoffFrames() const noexcept { return mHoldoffFrames; }
    [[nodiscard]] constexpr uint32_t HoldoffLevel() const noexcept { return mHoldoffLevel; }
    [[nodiscard]] constexpr uint32_t ThirdPartHoldoffFrames() const noexcept { return mThirdPartHoldoffFrames; }
    [[nodiscard]] constexpr uint32_t Raises() const noexcept { return mRaises; }
    [[nodiscard]] constexpr uint32_t Rollbacks() const noexcept { return mRollbacks; }
    [[nodiscard]] constexpr const Means& Baseline() const noexcept { return mBaseline; }
    [[nodiscard]] constexpr const Means& LastWindow() const noexcept { return mLastWindow; }
    constexpr void Reset() noexcept { *this = EarlySubmitAdaptiveController{}; }

  private:
    constexpr void ClearWindow() noexcept {
        mSum = {};
        mWindowDrawsSum = 0U;
        mWindowFrames = 0U;
        mWindowIdleFrames = 0U;
        mWindowThirdPartIdleFrames = 0U;
        mWindowAlignedMisses = 0U;
        mWindowPrepassFrames = 0U;
    }
    constexpr void DropToOnePart() noexcept {
        mMaxParts = 1U;
        mUnalignedFallback = false;
        mBaselineFromPartialSplit = false;
        mProbe = false;
        mReReferenceNextWindow = false;
        mPassedWindows = 0U;
        mSteadyIdleMisses = 0U;
        mThirdPartPassedWindows = 0U;
        mSettleFrames = kEarlySubmitAdaptiveSettleFrames;
    }
    constexpr EarlySubmitAdaptiveEvent RollBack(EarlySubmitAdaptiveEvent reason) noexcept {
        DropToOnePart();
        mHoldoffFrames = kEarlySubmitAdaptiveHoldoffBaseFrames << mHoldoffLevel;
        mHoldoffLevel = std::min(mHoldoffLevel + 1U, kEarlySubmitAdaptiveHoldoffMaxShift);
        ++mRollbacks;
        return reason;
    }
    constexpr EarlySubmitAdaptiveEvent RollBackToTwoParts(EarlySubmitAdaptiveEvent reason) noexcept {
        mMaxParts = 2U;
        mBaseline = mTwoPartBaseline;
        mReference = mTwoPartReference;
        mUnalignedFallback = mTwoPartUnalignedFallback;
        mBaselineFromPartialSplit = mTwoPartBaselineFromPartialSplit;
        mProbe = false;
        mReReferenceNextWindow = false;
        mSteadyIdleMisses = 0U;
        mThirdPartPassedWindows = 0U;
        mSettleFrames = kEarlySubmitAdaptiveSettleFrames;
        mThirdPartHoldoffFrames = kEarlySubmitAdaptiveHoldoffBaseFrames << mThirdPartHoldoffLevel;
        mThirdPartHoldoffLevel = std::min(mThirdPartHoldoffLevel + 1U, kEarlySubmitAdaptiveHoldoffMaxShift);
        ++mRollbacks;
        return reason;
    }

    uint32_t mMaxParts = kEarlySubmitDefaultMaxPartsPerFrame;
    bool mUnalignedFallback = false;
    bool mBaselineFromPartialSplit = false;
    bool mProbe = false;
    bool mReReferenceNextWindow = false;
    bool mHaveSamplePrepass = false;
    bool mLastSamplePrepass = false;
    bool mModeChangedSinceObserve = false;
    bool mTwoPartUnalignedFallback = false;
    bool mTwoPartBaselineFromPartialSplit = false;
    uint32_t mWindowFrames = 0;
    uint32_t mWindowIdleFrames = 0;
    uint32_t mWindowThirdPartIdleFrames = 0;
    uint32_t mWindowAlignedMisses = 0;
    uint32_t mWindowPrepassFrames = 0;
    uint64_t mWindowDrawsSum = 0;
    uint32_t mSettleFrames = 0;
    uint32_t mLightRun = 0;
    uint32_t mHoldoffFrames = 0;
    uint32_t mHoldoffLevel = 0;
    uint32_t mPassedWindows = 0;
    uint8_t mSteadyIdleMisses = 0;
    uint32_t mThirdPartHoldoffFrames = 0;
    uint32_t mThirdPartHoldoffLevel = 0;
    uint32_t mThirdPartPassedWindows = 0;
    uint32_t mRaises = 0;
    uint32_t mRollbacks = 0;
    Means mSum{};
    Means mBaseline{};
    Means mReference{};
    Means mLastWindow{};
    Means mTwoPartBaseline{};
    Means mTwoPartReference{};
    Means mThirdPartBaseline{};
};

// A GPU timestamp inside a frame's scene: taken when the work recorded
// before it has finished, labelled with the kind of work that was.
struct GpuSceneMark {
    uint8_t Kind = 0;
    uint64_t At = 0; // GPU ticks
};

// Mark kinds (Device::GpuMark). Idle: the time between the end of a submitted
// part of the scene and the arrival of the next part (the GPU was waiting for
// the render thread). It is not GPU work and is left out of the busy time.
constexpr uint8_t kGpuMarkDraws = 0U;
constexpr uint8_t kGpuMarkIdle = 4U;
constexpr uint32_t kGpuMarkKindCount = 5U;

struct GpuSceneSplit {
    std::array<uint64_t, kGpuMarkKindCount> Ticks{}; // per kind, Idle included
    [[nodiscard]] constexpr uint64_t Idle() const noexcept { return Ticks[kGpuMarkIdle]; }
    [[nodiscard]] constexpr uint64_t Busy() const noexcept {
        uint64_t busy = 0U;
        for (uint32_t kind = 0U; kind < kGpuMarkKindCount; ++kind) {
            if (kind != kGpuMarkIdle) busy += Ticks[kind];
        }
        return busy;
    }
};

// Splits [start, end] at the marks. A mark before the running position or
// after the end is ignored (a mark of work that was queued behind the
// previous frame; a report the GPU has not written). What follows the last
// mark is draws. Busy() + Idle() == end - start whenever end >= start.
[[nodiscard]] constexpr GpuSceneSplit SplitGpuScene(uint64_t start, uint64_t end,
                                                    std::span<const GpuSceneMark> marks) noexcept {
    GpuSceneSplit split;
    if (end <= start) {
        return split;
    }
    uint64_t from = start;
    for (const GpuSceneMark& mark : marks) {
        if (mark.At < from || mark.At > end) {
            continue;
        }
        split.Ticks[mark.Kind % kGpuMarkKindCount] += mark.At - from;
        from = mark.At;
    }
    split.Ticks[kGpuMarkDraws] += end - from;
    return split;
}

// Whether a part may be submitted now: both of its marks (the end of the
// work before it and the end of the wait after it) must fit, or the wait
// would be counted as GPU work.
[[nodiscard]] constexpr bool EarlySubmitMarksFit(uint32_t marksUsed, uint32_t marksMax) noexcept {
    return marksUsed + 2U <= marksMax;
}
[[nodiscard]] constexpr bool EarlySubmitPartAllowed(uint32_t partsThisFrame, uint32_t marksUsed,
                                                    uint32_t marksMax, bool timestamps,
                                                    bool commandPressureHigh = false,
                                                    uint32_t steadyMaxParts = kEarlySubmitMaxPartsPerFrame) noexcept {
    const uint32_t clampedSteady = std::min(steadyMaxParts, kEarlySubmitAutoMaxPartsPerFrame);
    const uint32_t maxParts =
        commandPressureHigh ? kEarlySubmitSafetyMaxPartsPerFrame : clampedSteady;
    return partsThisFrame < maxParts &&
           (!timestamps || EarlySubmitMarksFit(marksUsed, marksMax));
}

// Tracks the largest shaded VertexUsedBytes observed per VertexShaderKey so
// paired DepthOnly prepass draws with frame-stable uniform pointers upload the
// full shaded prefix once, letting the subsequent shaded draw hit the O(1)
// vertex-uniform fast cache with zero duplicate ring allocation or memcpy.
class PicaShadedVertexUsedBytesCache {
  public:
    static constexpr size_t kSlots = 64U;

    constexpr void Remember(uint64_t vertexShaderKey, size_t usedBytes) noexcept {
        if (vertexShaderKey == 0U) {
            return;
        }
        auto& slot = mSlots[SlotOf(vertexShaderKey)];
        if (slot.Key == vertexShaderKey) {
            if (usedBytes == static_cast<size_t>(-1) ||
                (slot.UsedBytes != static_cast<size_t>(-1) && usedBytes > slot.UsedBytes)) {
                slot.UsedBytes = usedBytes;
            }
            return;
        }
        slot.Key = vertexShaderKey;
        slot.UsedBytes = usedBytes;
    }

    [[nodiscard]] constexpr size_t ExpandForDepthPrepass(uint64_t vertexShaderKey,
                                                         size_t prepassUsedBytes) const noexcept {
        if (vertexShaderKey == 0U || prepassUsedBytes == static_cast<size_t>(-1)) {
            return prepassUsedBytes;
        }
        const auto& slot = mSlots[SlotOf(vertexShaderKey)];
        if (slot.Key != vertexShaderKey) {
            return prepassUsedBytes;
        }
        if (slot.UsedBytes == static_cast<size_t>(-1)) {
            return slot.UsedBytes;
        }
        return std::max(prepassUsedBytes, slot.UsedBytes);
    }

    constexpr void Reset() noexcept { mSlots = {}; }

  private:
    struct Entry {
        uint64_t Key = 0U;
        size_t UsedBytes = 0U;
    };
    [[nodiscard]] static constexpr size_t SlotOf(uint64_t key) noexcept {
        return static_cast<size_t>((key ^ (key >> 17U) ^ (key >> 33U)) & (kSlots - 1U));
    }
    std::array<Entry, kSlots> mSlots{};
};

// Same-frame exact-identity reuse cache from DepthOnly prepass draws to their
// paired shaded draws. Stores prepared PicaVertexPlan + GPU vertex/index stream
// addresses + CachedGeometry handle; a shaded draw reuses the entry ONLY when
// frame, epoch, geometry-cache mode, every binding (slot, rate, stride, pointer,
// size), every attribute (location, binding, format, count, offset), and index
// span match verbatim.
class PicaDepthPrepassGeoReuseCache {
  public:
    static constexpr size_t kSlots = 128U;

    struct BindingId {
        const uint8_t* Data = nullptr;
        uint32_t Size = 0U;
        uint16_t ByteStride = 0U;
        uint8_t Binding = 0U;
        bool PerInstance = false;
    };
    struct AttributeId {
        uint16_t ByteOffset = 0U;
        uint8_t Location = 0U;
        uint8_t Binding = 0U;
        uint8_t Format = 0U;
        uint8_t ComponentCount = 0U;
    };
    struct PreparedGeo {
        PicaVertexPlan Vertices{};
        uint64_t VertexStream = ~uint64_t{0};
        uint64_t IndexStream = ~uint64_t{0};
        uint64_t IndexBlockBase = ~uint64_t{0};
        uint32_t IndexBytes = 0U;
        bool IndexIs16Bit = false;
        const void* CachedGeometry = nullptr;
    };

    void Remember(uint64_t frame, uint64_t epoch, bool geometryCacheEnabled,
                  uint64_t geometryIdentity, uint64_t geometryContentVersion,
                  std::span<const Renderer3ds::PicaVertexBindingView> bindings,
                  std::span<const Renderer3ds::PicaVertexAttributeView> attributes,
                  bool indexed, bool indicesAre16Bit, std::span<const uint8_t> indexBytes,
                  const PreparedGeo& prepared) noexcept {
        if (bindings.empty() || bindings.size() > kPicaVertexAttributeCount ||
            attributes.size() > kPicaVertexAttributeCount) {
            return;
        }
        auto& slot = mSlots[SlotOf(bindings, attributes, indexed, indexBytes)];
        slot.Frame = frame;
        slot.Epoch = epoch;
        slot.GeometryIdentity = geometryIdentity;
        slot.GeometryContentVersion = geometryContentVersion;
        slot.GeometryCacheEnabled = geometryCacheEnabled;
        slot.Indexed = indexed;
        slot.IndicesAre16Bit = indicesAre16Bit;
        slot.IndexData = indexed ? indexBytes.data() : nullptr;
        slot.IndexSize = indexed ? static_cast<uint32_t>(indexBytes.size()) : 0U;
        slot.BindingCount = static_cast<uint8_t>(bindings.size());
        for (size_t i = 0U; i < bindings.size(); ++i) {
            slot.Bindings[i] = {
                bindings[i].Bytes.data(),
                static_cast<uint32_t>(bindings[i].Bytes.size()),
                bindings[i].ByteStride,
                bindings[i].Binding,
                bindings[i].PerInstance,
            };
        }
        slot.AttributeCount = static_cast<uint8_t>(attributes.size());
        for (size_t i = 0U; i < attributes.size(); ++i) {
            slot.Attributes[i] = {
                attributes[i].ByteOffset,
                attributes[i].Location,
                attributes[i].Binding,
                static_cast<uint8_t>(attributes[i].Format),
                attributes[i].ComponentCount,
            };
        }
        slot.Prepared = prepared;
    }

    [[nodiscard]] const PreparedGeo* Find(
        uint64_t frame, uint64_t epoch, bool geometryCacheEnabled,
        uint64_t geometryIdentity, uint64_t geometryContentVersion,
        std::span<const Renderer3ds::PicaVertexBindingView> bindings,
        std::span<const Renderer3ds::PicaVertexAttributeView> attributes,
        bool indexed, bool indicesAre16Bit, std::span<const uint8_t> indexBytes) const noexcept {
        if (bindings.empty() || bindings.size() > kPicaVertexAttributeCount ||
            attributes.size() > kPicaVertexAttributeCount) {
            return nullptr;
        }
        const auto& slot = mSlots[SlotOf(bindings, attributes, indexed, indexBytes)];
        if (slot.Frame != frame || slot.Epoch != epoch ||
            slot.GeometryCacheEnabled != geometryCacheEnabled ||
            slot.GeometryIdentity != geometryIdentity ||
            slot.GeometryContentVersion != geometryContentVersion ||
            slot.Indexed != indexed || slot.IndicesAre16Bit != indicesAre16Bit ||
            slot.BindingCount != bindings.size() || slot.AttributeCount != attributes.size()) {
            return nullptr;
        }
        if (indexed &&
            (slot.IndexData != indexBytes.data() || slot.IndexSize != indexBytes.size())) {
            return nullptr;
        }
        for (size_t i = 0U; i < bindings.size(); ++i) {
            const auto& id = slot.Bindings[i];
            if (id.Data != bindings[i].Bytes.data() || id.Size != bindings[i].Bytes.size() ||
                id.ByteStride != bindings[i].ByteStride || id.Binding != bindings[i].Binding ||
                id.PerInstance != bindings[i].PerInstance) {
                return nullptr;
            }
        }
        for (size_t i = 0U; i < attributes.size(); ++i) {
            const auto& id = slot.Attributes[i];
            if (id.ByteOffset != attributes[i].ByteOffset || id.Location != attributes[i].Location ||
                id.Binding != attributes[i].Binding ||
                id.Format != static_cast<uint8_t>(attributes[i].Format) ||
                id.ComponentCount != attributes[i].ComponentCount) {
                return nullptr;
            }
        }
        return &slot.Prepared;
    }

    void Reset() noexcept {
        for (auto& slot : mSlots) {
            slot.Frame = ~uint64_t{0};
        }
    }

  private:
    struct Entry {
        uint64_t Frame = ~uint64_t{0};
        uint64_t Epoch = 0U;
        uint64_t GeometryIdentity = 0U;
        uint64_t GeometryContentVersion = 0U;
        const uint8_t* IndexData = nullptr;
        uint32_t IndexSize = 0U;
        uint8_t BindingCount = 0U;
        uint8_t AttributeCount = 0U;
        bool GeometryCacheEnabled = false;
        bool Indexed = false;
        bool IndicesAre16Bit = false;
        std::array<BindingId, kPicaVertexAttributeCount> Bindings{};
        std::array<AttributeId, kPicaVertexAttributeCount> Attributes{};
        PreparedGeo Prepared{};
    };

    [[nodiscard]] static size_t SlotOf(
        std::span<const Renderer3ds::PicaVertexBindingView> bindings,
        std::span<const Renderer3ds::PicaVertexAttributeView> attributes,
        bool indexed, std::span<const uint8_t> indexBytes) noexcept {
        uint64_t h = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(bindings[0].Bytes.data()));
        h ^= static_cast<uint64_t>(bindings[0].Bytes.size()) * 0x9e3779b97f4a7c15ULL;
        h ^= static_cast<uint64_t>(bindings.size() | (attributes.size() << 8U)) * 0xbf58476d1ce4e5b9ULL;
        if (indexed) {
            h ^= static_cast<uint64_t>(reinterpret_cast<uintptr_t>(indexBytes.data())) * 0x94d049bb133111ebULL;
            h ^= static_cast<uint64_t>(indexBytes.size());
        }
        h ^= h >> 30U;
        h *= 0xbf58476d1ce4e5b9ULL;
        h ^= h >> 27U;
        return static_cast<size_t>(h & (kSlots - 1U));
    }

    std::array<Entry, kSlots> mSlots{};
};

// Per-frame multi-slot uniform deduplication cache. Keeps 64-byte slot
// metadata (including head, offset-80 probe, mid, and tail words) separate from
// payload buffers so misses reject in metadata cache lines without touching
// payload memory or calling memcmp. Checks the most recently hit slot first,
// then a 2-way direct-mapped hash index for O(1) exact-size lookup across
// larger rings (Slots > 4), and supports shorter-prefix reuse when
// SentBytes >= send and BoundSize >= size.
// Optional OverflowMaxBytes adds a single lazily allocated slot for rare larger
// blocks (e.g., ProcTex fragment uniforms) without bloating the main ring.
template <size_t Slots, size_t MaxBytes = 6144U, size_t OverflowMaxBytes = 0U>
class PicaUniformDedupCache {
  public:
    static_assert(Slots >= 1U && Slots <= 128U && (Slots & (Slots - 1U)) == 0U);
    static_assert(OverflowMaxBytes == 0U || OverflowMaxBytes >= MaxBytes);

    struct Match {
        uint64_t Address = UINT64_MAX;
        uint32_t BoundSize = 0U;
        bool Found = false;
    };

    struct ProbeWords {
        uint64_t Head = 0U;
        uint64_t Probe = 0U;
        uint64_t Mid = 0U;
        uint64_t Tail = 0U;
        bool Valid = false;
    };

    [[nodiscard]] static ProbeWords ExtractProbes(const uint8_t* data, size_t len) noexcept {
        ProbeWords p;
        p.Valid = true;
        if (len >= 8U) {
            std::memcpy(&p.Head, data, 8U);
            std::memcpy(&p.Tail, data + (len - 8U), 8U);
            if (len >= 24U) {
                std::memcpy(&p.Mid, data + ((len >> 1U) & ~size_t{7U}), 8U);
                if (len >= 40U) {
                    uint64_t quarter = 0U;
                    std::memcpy(&quarter, data + ((len >> 2U) & ~size_t{7U}), 8U);
                    p.Mid ^= std::rotl(quarter, 17);
                }
                if (len >= 64U) {
                    // Same 64-byte L1 cache line [0..63] as `data + 0`: differentiates
                    // fragment TEV constants c1..c3 without extra cache-line fetches, and
                    // keeps `p.Head` strictly `data[0..7]` for shorter prefix matches.
                    uint64_t t1 = 0U;
                    uint64_t t2 = 0U;
                    uint64_t t3 = 0U;
                    std::memcpy(&t1, data + 16U, 8U);
                    std::memcpy(&t2, data + 32U, 8U);
                    std::memcpy(&t3, data + 48U, 8U);
                    p.Mid ^= std::rotl(t1, 13) ^ std::rotl(t2, 29) ^ std::rotl(t3, 47);
                }
            }
            if (len >= 88U) {
                std::memcpy(&p.Probe, data + 80U, 8U);
                if (len >= 128U) {
                    // Vertex uniforms pack 4x3 world-view matrix rows in c0..c2 ([80..127]),
                    // all on the same 64-byte L1 cache line `[64..127]` already loaded by `data + 80`.
                    // Mixing the translation column (`c0.w`, `c1.w`, `c2.w`) into `p.Mid` prevents
                    // axis-aligned rigid objects from colliding on `(Head, Probe, Mid, Tail)`.
                    uint64_t p1 = 0U;
                    uint64_t p2 = 0U;
                    uint64_t p3 = 0U;
                    std::memcpy(&p1, data + 88U, 8U);
                    std::memcpy(&p2, data + 104U, 8U);
                    std::memcpy(&p3, data + 120U, 8U);
                    p.Mid ^= std::rotl(p1, 7) ^ std::rotl(p2, 23) ^ std::rotl(p3, 41);
                }
                if (len >= 192U && len <= 1664U) {
                    // When c0..c3 holds a shared projection matrix, c4..c6 ([144..191], one L1
                    // cache line [128..191]) carries the per-object model-view transform.
                    uint64_t m1 = 0U;
                    uint64_t m2 = 0U;
                    uint64_t m3 = 0U;
                    std::memcpy(&m1, data + 152U, 8U);
                    std::memcpy(&m2, data + 168U, 8U);
                    std::memcpy(&m3, data + 184U, 8U);
                    p.Mid ^= std::rotl(m1, 11) ^ std::rotl(m2, 31) ^ std::rotl(m3, 53);
                } else if (len >= 2120U) {
                    // Fragment uniform blocks (> 1664 B): mix TevProgram start (2112) and
                    // FragmentControl (2480) to keep distinct materials out of the same bucket.
                    uint64_t tev0 = 0U;
                    std::memcpy(&tev0, data + 2112U, 8U);
                    p.Mid ^= std::rotl(tev0, 19);
                    if (len >= 2488U) {
                        uint64_t ctrl0 = 0U;
                        std::memcpy(&ctrl0, data + 2480U, 8U);
                        p.Mid ^= std::rotl(ctrl0, 37);
                    }
                }
            }
        }
        return p;
    }

    [[nodiscard]] static bool UniformBytesEqual(const uint8_t* a, const uint8_t* b, size_t len) noexcept {
#if defined(__aarch64__) && defined(__ARM_NEON)
        size_t off = 0U;
        while (off + 64U <= len) {
            const uint32x4_t d0 = veorq_u32(vld1q_u32(reinterpret_cast<const uint32_t*>(a + off)),
                                            vld1q_u32(reinterpret_cast<const uint32_t*>(b + off)));
            const uint32x4_t d1 = veorq_u32(vld1q_u32(reinterpret_cast<const uint32_t*>(a + off + 16U)),
                                            vld1q_u32(reinterpret_cast<const uint32_t*>(b + off + 16U)));
            const uint32x4_t d2 = veorq_u32(vld1q_u32(reinterpret_cast<const uint32_t*>(a + off + 32U)),
                                            vld1q_u32(reinterpret_cast<const uint32_t*>(b + off + 32U)));
            const uint32x4_t d3 = veorq_u32(vld1q_u32(reinterpret_cast<const uint32_t*>(a + off + 48U)),
                                            vld1q_u32(reinterpret_cast<const uint32_t*>(b + off + 48U)));
            if (vmaxvq_u32(vorrq_u32(vorrq_u32(d0, d1), vorrq_u32(d2, d3))) != 0U) {
                return false;
            }
            off += 64U;
        }
        while (off + 16U <= len) {
            const uint32x4_t d = veorq_u32(vld1q_u32(reinterpret_cast<const uint32_t*>(a + off)),
                                           vld1q_u32(reinterpret_cast<const uint32_t*>(b + off)));
            if (vmaxvq_u32(d) != 0U) {
                return false;
            }
            off += 16U;
        }
        if (off < len) {
            return std::memcmp(a + off, b + off, len - off) == 0;
        }
        return true;
#else
        return std::memcmp(a, b, len) == 0;
#endif
    }

    PicaUniformDedupCache() noexcept {
        mHash.fill(kEmptyBucket);
        mSlotPos.fill(kEmptySlotPos);
    }

    void Reset() noexcept {
        for (auto& meta : mMeta) {
            meta.Frame = ~0ULL;
            meta.Address = UINT64_MAX;
            meta.SentBytes = 0U;
        }
        if (mOverflow != nullptr) {
            mOverflow->Meta.Frame = ~0ULL;
            mOverflow->Meta.Address = UINT64_MAX;
            mOverflow->Meta.SentBytes = 0U;
        }
        mExternalPtrs.fill(nullptr);
        mExternalGenPtrs.fill(nullptr);
        mExternalGens.fill(0U);
        mHasExternalPtr = false;
        mHash.fill(kEmptyBucket);
        mSlotPos.fill(kEmptySlotPos);
        mHashFrame = ~0ULL;
        mFrameMaxSentBytes = 0U;
        mLastHit = 0U;
        mNext = 0U;
    }

    void ClearExternalPointers() noexcept {
        if (!mHasExternalPtr) {
            return;
        }
        bool anyOwnedLive = false;
        for (size_t i = 0U; i < Slots; ++i) {
            if (mExternalPtrs[i] != nullptr) {
                mExternalPtrs[i] = nullptr;
                mExternalGenPtrs[i] = nullptr;
                mExternalGens[i] = 0U;
                mMeta[i].Frame = ~0ULL;
                mMeta[i].Address = UINT64_MAX;
                mMeta[i].SentBytes = 0U;
            } else if (mMeta[i].Frame == mHashFrame) {
                anyOwnedLive = true;
            }
        }
        mHasExternalPtr = false;
        if constexpr (Slots > 4U) {
            mHash.fill(kEmptyBucket);
            mSlotPos.fill(kEmptySlotPos);
            if (!anyOwnedLive) {
                mHashFrame = ~0ULL;
            } else {
                for (size_t i = 0U; i < Slots; ++i) {
                    const SlotMeta& meta = mMeta[i];
                    if (meta.Frame != mHashFrame) {
                        continue;
                    }
                    const size_t nat = ExactBucket(meta.BlockBytes, meta.SentBytes, meta.HeadWord,
                                                   meta.ProbeWord, meta.ExactMidWord, meta.ExactTailWord);
                    size_t pos = nat;
                    while (mHash[pos] != kEmptyBucket) {
                        pos = (pos + 1U) & (kHashBuckets - 1U);
                    }
                    mHash[pos] = static_cast<uint8_t>(i);
                    mSlotPos[i] = static_cast<uint16_t>(pos);
                    mSlotNaturalBucket[i] = static_cast<uint16_t>(nat);
                }
            }
        }
    }

    [[nodiscard]] bool HasOwnedPayloadStorage() const noexcept {
        return mPayloads != nullptr;
    }

    [[nodiscard]] Match Find(uint64_t frame, uint64_t invalidAddress, size_t blockBytes,
                             std::span<const uint8_t> bytes, size_t send, uint32_t size,
                             bool multiSlot = true, bool allowPrefixScan = true,
                             ProbeWords* probesOut = nullptr) noexcept {
        if (send > bytes.size()) {
            return {};
        }
        const bool checkMain = send <= MaxBytes && (mPayloads != nullptr || mHasExternalPtr) && mHashFrame == frame;
        bool checkOverflow = false;
        if constexpr (OverflowMaxBytes > 0U) {
            checkOverflow = send <= OverflowMaxBytes && mOverflow != nullptr && mOverflow->Meta.Frame == frame;
        }
        if (!checkMain && !checkOverflow) {
            return {};
        }
        if (!multiSlot && !checkOverflow) {
            const SlotMeta& meta = mMeta[0];
            if (meta.Frame != frame || meta.Address == invalidAddress || meta.BlockBytes != blockBytes ||
                meta.SentBytes < send || meta.BoundSize < size) {
                return {};
            }
        }
        // O(1) pointer-identity fast hit across the 1-cache-line external
        // pointer table before touching payload cache lines for ExtractProbes.
        if (checkMain && mHasExternalPtr && bytes.data() != nullptr) {
            const uint8_t* const targetPtr = bytes.data();
            const size_t hotIdx = multiSlot ? mLastHit : 0U;
            if (mExternalPtrs[hotIdx] == targetPtr && ExternalPtrAlive(hotIdx)) {
                const SlotMeta& meta = mMeta[hotIdx];
                if (meta.Frame == frame && meta.Address != invalidAddress && meta.BlockBytes == blockBytes &&
                    meta.SentBytes >= send && meta.BoundSize >= size) {
                    return {meta.Address, meta.BoundSize, true};
                }
            }
            if (multiSlot) {
                for (size_t idx = 0U; idx < Slots; ++idx) {
                    if (idx == hotIdx || mExternalPtrs[idx] != targetPtr || !ExternalPtrAlive(idx)) {
                        continue;
                    }
                    const SlotMeta& meta = mMeta[idx];
                    if (meta.Frame == frame && meta.Address != invalidAddress && meta.BlockBytes == blockBytes &&
                        meta.SentBytes >= send && meta.BoundSize >= size) {
                        mLastHit = idx;
                        return {meta.Address, meta.BoundSize, true};
                    }
                }
            }
        }
        const ProbeWords probes = ExtractProbes(bytes.data(), send);
        if (probesOut != nullptr) {
            *probesOut = probes;
        }
        const uint64_t headB = probes.Head;
        const uint64_t probeB = probes.Probe;
        const uint64_t midB = probes.Mid;
        const uint64_t tailB = probes.Tail;
        const auto matches = [&](const SlotMeta& meta, const uint8_t* payload) noexcept -> bool {
            if (meta.Frame != frame || meta.Address == invalidAddress || meta.BlockBytes != blockBytes ||
                meta.SentBytes < send || meta.BoundSize < size) {
                return false;
            }
            if (send == 0U) {
                return true;
            }
            if (payload == nullptr) {
                return false;
            }
            if (payload == bytes.data()) {
                return true;
            }
            if (send >= 8U) {
                if (meta.HeadWord != headB) {
                    return false;
                }
                if (send >= 88U && meta.ProbeWord != probeB) {
                    return false;
                }
                if (meta.SentBytes == send) {
                    if (meta.ExactTailWord != tailB) {
                        return false;
                    }
                    if (send >= 24U && meta.ExactMidWord != midB) {
                        return false;
                    }
                } else {
                    uint64_t prefixTailA = 0U;
                    std::memcpy(&prefixTailA, payload + (send - 8U), 8U);
                    if (prefixTailA != tailB) {
                        return false;
                    }
                }
            }
            return UniformBytesEqual(payload, bytes.data(), send);
        };
        if (checkMain) {
            const auto slotPayload = [&](size_t idx) noexcept -> const uint8_t* {
                if (mExternalPtrs[idx] != nullptr) {
                    return ExternalPtrAlive(idx) ? mExternalPtrs[idx] : nullptr;
                }
                return mPayloads != nullptr ? (*mPayloads)[idx].data() : nullptr;
            };
            if (!multiSlot) {
                if (matches(mMeta[0], slotPayload(0U))) {
                    return {mMeta[0].Address, mMeta[0].BoundSize, true};
                }
            } else {
                if (matches(mMeta[mLastHit], slotPayload(mLastHit))) {
                    return {mMeta[mLastHit].Address, mMeta[mLastHit].BoundSize, true};
                }
                if constexpr (Slots <= 4U) {
                    for (size_t offset = 1U; offset < Slots; ++offset) {
                        const size_t idx = (mLastHit + offset) & (Slots - 1U);
                        if (matches(mMeta[idx], slotPayload(idx))) {
                            mLastHit = idx;
                            return {mMeta[idx].Address, mMeta[idx].BoundSize, true};
                        }
                    }
                } else {
                    size_t pos = ExactBucket(blockBytes, send, headB, probeB, midB, tailB);
                    while (true) {
                        const uint8_t idx = mHash[pos];
                        if (idx == kEmptyBucket) {
                            break;
                        }
                        if (idx != mLastHit && mMeta[idx].SentBytes == send &&
                            matches(mMeta[idx], slotPayload(idx))) {
                            mLastHit = idx;
                            return {mMeta[idx].Address, mMeta[idx].BoundSize, true};
                        }
                        pos = (pos + 1U) & (kHashBuckets - 1U);
                    }
                    if (allowPrefixScan && send < mFrameMaxSentBytes) {
                        for (size_t idx = 0U; idx < Slots; ++idx) {
                            if (idx != mLastHit && mMeta[idx].SentBytes > send &&
                                matches(mMeta[idx], slotPayload(idx))) {
                                mLastHit = idx;
                                return {mMeta[idx].Address, mMeta[idx].BoundSize, true};
                            }
                        }
                    }
                }
            }
        }
        if constexpr (OverflowMaxBytes > 0U) {
            if (checkOverflow && matches(mOverflow->Meta, mOverflow->Bytes.data())) {
                return {mOverflow->Meta.Address, mOverflow->Meta.BoundSize, true};
            }
        }
        return {};
    }

    void Remember(uint64_t frame, uint64_t address, uint32_t boundSize, size_t blockBytes,
                  std::span<const uint8_t> bytes, size_t copy, bool multiSlot = true,
                  const ProbeWords* precomputedProbes = nullptr, bool borrowExternalPtr = false,
                  const uint64_t* externalGenPtr = nullptr, uint64_t externalGen = 0U) {
        if (copy > bytes.size()) {
            return;
        }
        const auto fillMeta = [&](SlotMeta& meta) noexcept {
            meta.Frame = frame;
            meta.Address = address;
            meta.BoundSize = boundSize;
            meta.SentBytes = static_cast<uint32_t>(copy);
            meta.BlockBytes = blockBytes;
            const ProbeWords probes = (precomputedProbes != nullptr && precomputedProbes->Valid)
                                          ? *precomputedProbes
                                          : ExtractProbes(bytes.data(), copy);
            meta.HeadWord = probes.Head;
            meta.ProbeWord = probes.Probe;
            meta.ExactMidWord = probes.Mid;
            meta.ExactTailWord = probes.Tail;
        };
        if (copy <= MaxBytes) {
            const bool canBorrow = borrowExternalPtr && copy != 0U && bytes.data() != nullptr &&
                                   (externalGenPtr == nullptr || *externalGenPtr == externalGen);
            if (!canBorrow && mPayloads == nullptr) [[unlikely]] {
                mPayloads = std::make_unique<std::array<std::array<uint8_t, MaxBytes>, Slots>>();
            }
            if (mHashFrame != frame) {
                if (mHasExternalPtr) {
                    mExternalPtrs.fill(nullptr);
                    mExternalGenPtrs.fill(nullptr);
                    mExternalGens.fill(0U);
                    mHasExternalPtr = false;
                }
                if constexpr (Slots > 4U) {
                    mHash.fill(kEmptyBucket);
                    mSlotPos.fill(kEmptySlotPos);
                }
                mHashFrame = frame;
                mFrameMaxSentBytes = 0U;
            }
            if (static_cast<uint32_t>(copy) > mFrameMaxSentBytes) {
                mFrameMaxSentBytes = static_cast<uint32_t>(copy);
            }
            size_t idx = 0U;
            if (multiSlot) {
                idx = mNext & (Slots - 1U);
                if constexpr (Slots > 1U) {
                    if (idx == mLastHit && mMeta[idx].Frame == frame) {
                        ++mNext;
                        idx = mNext & (Slots - 1U);
                    }
                }
                ++mNext;
            }
            if constexpr (Slots > 4U) {
                // Backward-shift remove the previous hash entry for `idx` (if live this frame)
                // so the open-addressed table never accumulates tombstones.
                if (mSlotPos[idx] != kEmptySlotPos) {
                    size_t hole = mSlotPos[idx];
                    size_t scan = (hole + 1U) & (kHashBuckets - 1U);
                    while (mHash[scan] != kEmptyBucket) {
                        const uint8_t s = mHash[scan];
                        const size_t nat = mSlotNaturalBucket[s];
                        if (((hole - nat) & (kHashBuckets - 1U)) < ((scan - nat) & (kHashBuckets - 1U))) {
                            mHash[hole] = s;
                            mSlotPos[s] = static_cast<uint16_t>(hole);
                            hole = scan;
                        }
                        scan = (scan + 1U) & (kHashBuckets - 1U);
                    }
                    mHash[hole] = kEmptyBucket;
                    mSlotPos[idx] = kEmptySlotPos;
                }
            }
            SlotMeta& meta = mMeta[idx];
            fillMeta(meta);
            if (canBorrow) {
                mExternalPtrs[idx] = bytes.data();
                mExternalGenPtrs[idx] = externalGenPtr;
                mExternalGens[idx] = externalGen;
                mHasExternalPtr = true;
            } else {
                mExternalPtrs[idx] = nullptr;
                mExternalGenPtrs[idx] = nullptr;
                mExternalGens[idx] = 0U;
                if (copy != 0U) {
                    std::memcpy((*mPayloads)[idx].data(), bytes.data(), copy);
                }
            }
            if constexpr (Slots > 4U) {
                const size_t nat = ExactBucket(blockBytes, copy, meta.HeadWord, meta.ProbeWord,
                                               meta.ExactMidWord, meta.ExactTailWord);
                size_t pos = nat;
                while (mHash[pos] != kEmptyBucket) {
                    pos = (pos + 1U) & (kHashBuckets - 1U);
                }
                mHash[pos] = static_cast<uint8_t>(idx);
                mSlotPos[idx] = static_cast<uint16_t>(pos);
                mSlotNaturalBucket[idx] = static_cast<uint16_t>(nat);
            }
            mLastHit = idx;
            return;
        }
        if constexpr (OverflowMaxBytes > 0U) {
            if (copy <= OverflowMaxBytes) {
                if (mOverflow == nullptr) [[unlikely]] {
                    mOverflow = std::make_unique<OverflowSlot>();
                }
                fillMeta(mOverflow->Meta);
                std::memcpy(mOverflow->Bytes.data(), bytes.data(), copy);
            }
        }
    }

  private:
    static constexpr size_t kHashBuckets = Slots > 4U ? (Slots * 4U) : 8U;
    static constexpr uint8_t kEmptyBucket = 0xFFU;
    static constexpr uint16_t kEmptySlotPos = 0xFFFFU;
    static_assert(kHashBuckets <= 512U);

    [[nodiscard]] static size_t ExactBucket(size_t blockBytes, size_t send, uint64_t headB, uint64_t probeB,
                                            uint64_t midB, uint64_t tailB) noexcept {
        uint64_t h = headB ^ std::rotl(tailB, 19) ^ std::rotl(midB, 37) ^ std::rotl(probeB, 51);
        h ^= (static_cast<uint64_t>(blockBytes) << 16U) ^ static_cast<uint64_t>(send);
        h ^= h >> 33U;
        h *= 0xff51afd7ed558ccdULL;
        h ^= h >> 33U;
        return static_cast<size_t>(h) & (kHashBuckets - 1U);
    }

    struct SlotMeta {
        uint64_t Frame = ~0ULL;
        uint64_t Address = UINT64_MAX;
        uint32_t BoundSize = 0U;
        uint32_t SentBytes = 0U;
        size_t BlockBytes = 0U;
        uint64_t HeadWord = 0U;
        uint64_t ProbeWord = 0U;
        uint64_t ExactMidWord = 0U;
        uint64_t ExactTailWord = 0U;
    };
    static_assert(sizeof(SlotMeta) == 64U);

    struct OverflowSlot {
        SlotMeta Meta{};
        std::array<uint8_t, OverflowMaxBytes == 0U ? 1U : OverflowMaxBytes> Bytes{};
    };

    [[nodiscard]] bool ExternalPtrAlive(size_t idx) const noexcept {
        const uint64_t* const genPtr = mExternalGenPtrs[idx];
        return genPtr == nullptr || *genPtr == mExternalGens[idx];
    }

    std::array<SlotMeta, Slots> mMeta{};
    std::array<const uint8_t*, Slots> mExternalPtrs{};
    std::array<const uint64_t*, Slots> mExternalGenPtrs{};
    std::array<uint64_t, Slots> mExternalGens{};
    std::array<uint8_t, kHashBuckets> mHash{};
    std::array<uint16_t, Slots> mSlotPos{};
    std::array<uint16_t, Slots> mSlotNaturalBucket{};
    std::unique_ptr<std::array<std::array<uint8_t, MaxBytes>, Slots>> mPayloads;
    std::unique_ptr<OverflowSlot> mOverflow;
    uint64_t mHashFrame = ~0ULL;
    uint32_t mFrameMaxSentBytes = 0U;
    size_t mLastHit = 0U;
    size_t mNext = 0U;
    bool mHasExternalPtr = false;
};

// Fast O(1) 2-way set-associative vertex uniform dedup cache.
// Borrows frame-stable external pointers directly with ZERO owned payload copies,
// ZERO 64-slot linear scans, and ZERO open-addressed backward-shift evictions.
// Non-frame-stable (`!borrowExternalPtr`) uploads bypass `Remember` completely
// and stream directly to GPU ring memory without any second memcpy.
template <size_t Sets = 32U>
class PicaVertexUniform2WayCache {
  public:
    static_assert(Sets >= 1U && Sets <= 256U && (Sets & (Sets - 1U)) == 0U);
    using DedupHelper = PicaUniformDedupCache<4U, 1664U>;
    using Match = DedupHelper::Match;
    using ProbeWords = DedupHelper::ProbeWords;

    void Reset() noexcept {
        mFrame = ~0ULL;
        ++mEpoch;
        if (mEpoch == 0U) {
            mEpoch = 1U;
            for (auto& set : mSets) {
                set[0].Epoch = 0U;
                set[1].Epoch = 0U;
            }
        }
        mHasEntriesThisFrame = false;
    }

    void ClearExternalPointers() noexcept {
        if (!mHasEntriesThisFrame) {
            return;
        }
        Reset();
    }

    [[nodiscard]] bool HasEntriesForFrame(uint64_t frame) const noexcept {
        return mHasEntriesThisFrame && mFrame == frame;
    }

    [[nodiscard]] Match Find(uint64_t frame, uint64_t invalidAddress, size_t blockBytes,
                             std::span<const uint8_t> bytes, size_t send, uint32_t size,
                             ProbeWords* probesOut = nullptr) noexcept {
        if (send > bytes.size() || !mHasEntriesThisFrame || mFrame != frame) {
            return {};
        }
        const ProbeWords probes = DedupHelper::ExtractProbes(bytes.data(), send);
        if (probesOut != nullptr) {
            *probesOut = probes;
        }
        const size_t setIdx = SetIndex(blockBytes, send, probes);
        auto& ways = mSets[setIdx];
        const auto matches = [&](const Way& w) noexcept -> bool {
            if (w.Epoch != mEpoch || w.Frame != frame || w.Address == invalidAddress ||
                w.BlockBytes != blockBytes || w.SentBytes != send || w.BoundSize < size) {
                return false;
            }
            if (send == 0U) {
                return true;
            }
            if (w.ExternalPtr == nullptr) {
                return false;
            }
            if (w.ExternalPtr == bytes.data()) {
                return true;
            }
            if (send >= 8U) {
                if (w.HeadWord != probes.Head || w.ExactTailWord != probes.Tail) {
                    return false;
                }
                if (send >= 88U && w.ProbeWord != probes.Probe) {
                    return false;
                }
                if (send >= 24U && w.ExactMidWord != probes.Mid) {
                    return false;
                }
            }
            return DedupHelper::UniformBytesEqual(w.ExternalPtr, bytes.data(), send);
        };
        if (matches(ways[0])) {
            return {ways[0].Address, ways[0].BoundSize, true};
        }
        if (matches(ways[1])) {
            std::swap(ways[0], ways[1]);
            return {ways[0].Address, ways[0].BoundSize, true};
        }
        return {};
    }

    void Remember(uint64_t frame, uint64_t address, uint32_t boundSize, size_t blockBytes,
                  std::span<const uint8_t> bytes, size_t copy,
                  const ProbeWords* precomputedProbes = nullptr, bool borrowExternalPtr = false) noexcept {
        if (!borrowExternalPtr || copy == 0U || copy > bytes.size() || bytes.data() == nullptr) {
            return;
        }
        if (mFrame != frame) {
            mFrame = frame;
            mHasEntriesThisFrame = false;
        }
        const ProbeWords probes = (precomputedProbes != nullptr && precomputedProbes->Valid)
                                      ? *precomputedProbes
                                      : DedupHelper::ExtractProbes(bytes.data(), copy);
        const size_t setIdx = SetIndex(blockBytes, copy, probes);
        auto& ways = mSets[setIdx];
        ways[1] = ways[0];
        Way& dst = ways[0];
        dst.Frame = frame;
        dst.Epoch = mEpoch;
        dst.Address = address;
        dst.BoundSize = boundSize;
        dst.SentBytes = static_cast<uint32_t>(copy);
        dst.BlockBytes = blockBytes;
        dst.HeadWord = probes.Head;
        dst.ProbeWord = probes.Probe;
        dst.ExactMidWord = probes.Mid;
        dst.ExactTailWord = probes.Tail;
        dst.ExternalPtr = bytes.data();
        mHasEntriesThisFrame = true;
    }

  private:
    struct Way {
        uint64_t Frame = ~0ULL;
        uint64_t Epoch = 0U;
        uint64_t Address = UINT64_MAX;
        const uint8_t* ExternalPtr = nullptr;
        size_t BlockBytes = 0U;
        uint32_t BoundSize = 0U;
        uint32_t SentBytes = 0U;
        uint64_t HeadWord = 0U;
        uint64_t ProbeWord = 0U;
        uint64_t ExactMidWord = 0U;
        uint64_t ExactTailWord = 0U;
    };

    [[nodiscard]] static size_t SetIndex(size_t blockBytes, size_t send, const ProbeWords& p) noexcept {
        uint64_t h = p.Head ^ std::rotl(p.Tail, 19) ^ std::rotl(p.Mid, 37) ^ std::rotl(p.Probe, 51);
        h ^= (static_cast<uint64_t>(blockBytes) << 16U) ^ static_cast<uint64_t>(send);
        h ^= h >> 33U;
        h *= 0xff51afd7ed558ccdULL;
        h ^= h >> 33U;
        return static_cast<size_t>(h) & (Sets - 1U);
    }

    std::array<std::array<Way, 2U>, Sets> mSets{};
    uint64_t mFrame = ~0ULL;
    uint64_t mEpoch = 1U;
    bool mHasEntriesThisFrame = false;
};

// ---- texture pack live preview boost --------------------------------------

namespace detail {
inline std::atomic<bool>& TexturePackLivePreviewBoostFlag() noexcept {
    static std::atomic<bool> active{false};
    return active;
}
} // namespace detail

// When the Settings menu pauses gameplay in live preview, expand the per-frame
// texture-pack resolve and upload budgets so visible textures swap behind the
// menu in a few frames instead of pacing slowly at gameplay budgets.
inline void SetTexturePackLivePreviewBoost(bool active) noexcept {
    detail::TexturePackLivePreviewBoostFlag().store(active, std::memory_order_release);
}

[[nodiscard]] inline bool TexturePackLivePreviewBoost() noexcept {
    return detail::TexturePackLivePreviewBoostFlag().load(std::memory_order_acquire);
}

constexpr uint32_t kNormalPackResolvesPerFrame = 16U;
// Modern packs (use_new_hash=true, no legacy textures) hash raw PICA bytes in
// ~5 us without CPU pixel decode, so queueing an entire newly entered room on
// frame 0 avoids multi-frame trickle pop-in while keeping legacy packs paced.
constexpr uint32_t kNormalModernPackResolvesPerFrame = 32U;
constexpr uint32_t kUiMenuPackResolvesPerFrame = 24U;
constexpr uint32_t kTransitionSyncPackResolvesPerFrame = 64U;
constexpr uint32_t kTransitionCurtainDrainPackResolvesPerFrame = 128U;
constexpr uint32_t kBoostedPackResolvesPerFrame = 16U;
constexpr uint64_t kNormalReplacementBytesPerFrame = 8ULL << 20;
constexpr uint64_t kPreferSyncUiPackBytesPerFrame = 32ULL << 20;
constexpr uint64_t kTransitionSyncPackBytesPerFrame = 12ULL << 20;
constexpr uint64_t kTransitionCurtainDrainPackBytesPerFrame = 32ULL << 20;
constexpr uint64_t kBoostedReplacementBytesPerFrame = 64ULL << 20;
// Live 3D world gameplay textures decode asynchronously without blocking (0 ms).
// Mid-gameplay 2D UI draws cap synchronous waits to <= 2 ms so active 60 FPS
// gameplay never stalls on SD PNG decoding. Dedicated Title / File Select / Menu
// screens (preferSyncPack=true) cap sync waits to <= 3 ms per texture / 4 ms
// per frame and uploads to <= 4 ms per frame so animated slides stay locked
// 60 FPS while cached/prewarmed small UI sheets still resolve same-frame.
// Opaque fullscreen blackouts (UpperSolidBlackoutActive / curtain drains)
// strictly time-slice per-frame uploads (<= 10 ms, <= 32 MiB) and sync waits
// (<= 6 ms) so EVERY fade/curtain frame stays under 16.67 ms (60 Hz) and DSP
// audio never conceals or glitches while workers drain replacements rapidly
// across consecutive 16.7 ms frames.
constexpr uint32_t kLiveFrameSyncPackWaitBudgetMs = 0U;
constexpr uint32_t kLive2dUiPackWaitBudgetMs = 2U;
constexpr uint64_t kLive2dUiPackFrameWaitBudgetNs = 2'000'000ULL;
// Bound live-gameplay 2D UI synchronous wait to the first 2 pending frames per
// texture entry so a slow cold PNG decode never stalls gameplay indefinitely.
constexpr uint8_t kMaxLive2dUiSyncWaitFrames = 2U;
constexpr uint32_t kPreferSyncUiPackWaitBudgetMs = 3U;
constexpr uint64_t kPreferSyncUiPackFrameWaitBudgetNs = 4'000'000ULL;
constexpr uint32_t kTransitionSyncPackWaitBudgetMs = 6U;
constexpr uint64_t kTransitionSyncPackFrameWaitBudgetNs = 6'000'000ULL;
constexpr uint64_t kTransitionShaderCompileWaitBudgetNs = 6'000'000ULL;
// Cap cumulative render-thread time spent uploading HD texture replacements
// per frame so bursts of large textures spread cleanly across 60 Hz frames.
constexpr uint64_t kNormalReplacementUploadBudgetNs = 2'000'000ULL;
constexpr uint64_t kPreferSyncUiPackUploadBudgetNs = 4'000'000ULL;
constexpr uint64_t kTransitionSyncPackUploadBudgetNs = 2'500'000ULL;
constexpr uint64_t kTransitionCurtainDrainPackUploadBudgetNs = 10'000'000ULL;
constexpr uint64_t kBoostedReplacementUploadBudgetNs = 20'000'000ULL;

[[nodiscard]] constexpr bool AllowsLive2dUiSyncWait(uint8_t waitedFrames) noexcept {
    return waitedFrames < kMaxLive2dUiSyncWaitFrames;
}

// Live-UI sync waits are only charged against 2D UI upload pacing, never
// against non-UI 3D world replacement upload budgets.
[[nodiscard]] constexpr uint64_t ComputeReplacementUploadUsedNsThisFrame(
    bool starvationRescue, bool is2dUi, uint64_t replacementUploadNsThisFrame,
    uint64_t nativeTexCreateNsThisFrame, uint64_t syncPackWaitUsedNsThisFrame) noexcept {
    if (starvationRescue) {
        return replacementUploadNsThisFrame;
    }
    return replacementUploadNsThisFrame + nativeTexCreateNsThisFrame +
           (is2dUi ? syncPackWaitUsedNsThisFrame : 0ULL);
}

[[nodiscard]] constexpr uint32_t RemainingSyncPackWaitBudgetMs(uint64_t usedWaitNsThisFrame) noexcept {
    if (usedWaitNsThisFrame >= kPreferSyncUiPackFrameWaitBudgetNs) {
        return 0U;
    }
    const uint64_t remainingNs = kPreferSyncUiPackFrameWaitBudgetNs - usedWaitNsThisFrame;
    const uint32_t remainingMs = static_cast<uint32_t>((remainingNs + 999'999ULL) / 1'000'000ULL);
    return std::min(remainingMs, kPreferSyncUiPackWaitBudgetMs);
}

[[nodiscard]] constexpr uint32_t RemainingLive2dUiPackWaitBudgetMs(uint64_t usedWaitNsThisFrame) noexcept {
    if (usedWaitNsThisFrame >= kLive2dUiPackFrameWaitBudgetNs) {
        return 0U;
    }
    const uint64_t remainingNs = kLive2dUiPackFrameWaitBudgetNs - usedWaitNsThisFrame;
    const uint32_t remainingMs = static_cast<uint32_t>((remainingNs + 999'999ULL) / 1'000'000ULL);
    return std::min(remainingMs, kLive2dUiPackWaitBudgetMs);
}

[[nodiscard]] constexpr uint32_t RemainingTransitionSyncPackWaitBudgetMs(uint64_t usedWaitNsThisFrame) noexcept {
    if (usedWaitNsThisFrame >= kTransitionSyncPackFrameWaitBudgetNs) {
        return 0U;
    }
    const uint64_t remainingNs = kTransitionSyncPackFrameWaitBudgetNs - usedWaitNsThisFrame;
    const uint32_t remainingMs = static_cast<uint32_t>((remainingNs + 999'999ULL) / 1'000'000ULL);
    return std::min(remainingMs, kTransitionSyncPackWaitBudgetMs);
}

[[nodiscard]] constexpr uint32_t EffectiveSyncPackWaitBudgetMs(bool transitionBlockingWait,
                                                               bool preferSyncPack,
                                                               bool is2dUi,
                                                               uint64_t usedWaitNsThisFrame) noexcept {
    if (transitionBlockingWait) {
        return RemainingTransitionSyncPackWaitBudgetMs(usedWaitNsThisFrame);
    }
    if (preferSyncPack && is2dUi) {
        return RemainingSyncPackWaitBudgetMs(usedWaitNsThisFrame);
    }
    if (is2dUi) {
        return RemainingLive2dUiPackWaitBudgetMs(usedWaitNsThisFrame);
    }
    return kLiveFrameSyncPackWaitBudgetMs;
}

// Small live 2D UI replacements (<= 1 MiB) upload immediately without flashing
// up to a 3 ms per-frame live safety ceiling; larger 4-8 MiB non-curtain 2D
// atlases, curtain-covered room transitions (curtainDrain holds black until all
// pending uploads finish), and all live 3D world textures pace cleanly under
// the per-frame upload budget so every frame stays under 16.67 ms.
inline constexpr uint64_t kSmallLive2dUiBypassMaxBytes = 1ULL << 20;
inline constexpr uint64_t kSmallLive2dUiBypassBudgetNs = 3'000'000ULL;

[[nodiscard]] constexpr bool ShouldBypassReplacementUploadCap(bool livePreviewBoosted,
                                                              bool preferSyncPack,
                                                              bool curtainDrain,
                                                              bool is2dUi,
                                                              uint64_t uploadBytes,
                                                              uint64_t usedUploadNsThisFrame = 0U) noexcept {
    if (livePreviewBoosted) {
        return true;
    }
    if (!is2dUi) {
        return false;
    }
    if (preferSyncPack) {
        return usedUploadNsThisFrame < kPreferSyncUiPackUploadBudgetNs;
    }
    if (curtainDrain) {
        return false;
    }
    return uploadBytes <= kSmallLive2dUiBypassMaxBytes &&
           usedUploadNsThisFrame < kSmallLive2dUiBypassBudgetNs;
}

[[nodiscard]] constexpr uint64_t RemainingTransitionShaderWaitNs(uint64_t spentNs) noexcept {
    return spentNs >= kTransitionShaderCompileWaitBudgetNs ? 0U
                                                           : (kTransitionShaderCompileWaitBudgetNs - spentNs);
}

// Tracks scene/room transition windows (opaque fades, RomFS load bursts, stage
// or mode switches, initial boot/load) so the renderer synchronously drains
// newly loaded 4K pack textures and missing shader stages behind transitions
// instead of flashing low-res 3DS assets or invisible models on frame 1.
struct SceneTransitionSyncSignals {
    bool UpperFadeActive = false;
    bool LoadingPhase = false;
    bool StageChanged = false;
    bool ModeChanged = false;
    uint64_t FsReadBytesDelta = 0U;
    uint64_t FsReadCallsDelta = 0U;
};

class SceneTransitionSyncTracker {
  public:
    static constexpr uint32_t kHoldFrames = 8U;
    static constexpr uint32_t kMaxBlockingFramesPerTransition = 2U;
    static constexpr uint64_t kFsBurstBytesThreshold = 128ULL << 10;
    static constexpr uint64_t kFsBurstCallsThreshold = 12U;

    [[nodiscard]] bool Observe(const SceneTransitionSyncSignals& signals) noexcept {
        const bool fsBurst = signals.FsReadBytesDelta >= kFsBurstBytesThreshold ||
                             signals.FsReadCallsDelta >= kFsBurstCallsThreshold;
        const bool triggered = signals.UpperFadeActive || signals.LoadingPhase ||
                               signals.StageChanged || signals.ModeChanged || fsBurst;
        if (triggered) {
            mHoldFrames = kHoldFrames;
        } else if (mHoldFrames > 0U) {
            --mHoldFrames;
        }
        // Only allow bounded blocking waits on entry to an opaque fade or
        // loading phase (at most kMaxBlockingFramesPerTransition consecutive
        // frames at <= 16 ms each) so multi-frame cutscene fades never stall
        // VSync or starve DSP audio while async transition draining continues.
        // Likewise, only boost per-frame GPU upload caps while hidden behind an
        // opaque fade or loading phase (never on live visible seamless area
        // crossings where tripling upload caps causes frame hitches).
        const bool blockingSignal = signals.UpperFadeActive || signals.LoadingPhase;
        mHiddenTransitionActive = blockingSignal;
        if (blockingSignal) {
            if (!mPrevBlockingSignal) {
                mBlockingWaitFramesUsed = 0U;
            }
            if (mBlockingWaitFramesUsed < kMaxBlockingFramesPerTransition) {
                ++mBlockingWaitFramesUsed;
                mBlockingWaitActive = true;
            } else {
                mBlockingWaitActive = false;
            }
        } else {
            mBlockingWaitFramesUsed = 0U;
            mBlockingWaitActive = false;
        }
        mPrevBlockingSignal = blockingSignal;
        return mHoldFrames > 0U;
    }

    void Trigger() noexcept { mHoldFrames = kHoldFrames; }
    void Reset() noexcept {
        mHoldFrames = 0U;
        mBlockingWaitFramesUsed = 0U;
        mPrevBlockingSignal = false;
        mBlockingWaitActive = false;
        mHiddenTransitionActive = false;
    }
    [[nodiscard]] bool Active() const noexcept { return mHoldFrames > 0U; }
    [[nodiscard]] bool BlockingWaitActive() const noexcept { return mBlockingWaitActive; }
    [[nodiscard]] bool HiddenTransitionActive() const noexcept { return mHiddenTransitionActive; }
    [[nodiscard]] uint32_t RemainingHoldFrames() const noexcept { return mHoldFrames; }

  private:
    uint32_t mHoldFrames = 0U;
    uint32_t mBlockingWaitFramesUsed = 0U;
    bool mPrevBlockingSignal = false;
    bool mBlockingWaitActive = false;
    bool mHiddenTransitionActive = false;
};

// Pure gating helpers for SceneTransitionSync bursts: quarantine wipes,
// 64/frame pack resolve bursts, and the 3rd auxiliary transition decode worker
// activate strictly during hidden transitions (UpperFadeActive || LoadingPhase
// || black-curtain drain) rather than visible mid-gameplay stage/FS crossings.
[[nodiscard]] constexpr bool ShouldResetPackMissQuarantineForTransition(
    bool hiddenTransitionActive, bool curtainDrainActive) noexcept {
    return hiddenTransitionActive || curtainDrainActive;
}

[[nodiscard]] constexpr uint32_t ResolveTransitionPackResolvesPerFrame(
    bool curtainHdDrain, bool curtainDrainActive, bool hiddenTransitionActive,
    bool preferSyncPack, bool modernOnlyPack, uint32_t normalResolves) noexcept {
    if (curtainHdDrain) {
        return UINT32_MAX;
    }
    if (curtainDrainActive) {
        return kTransitionCurtainDrainPackResolvesPerFrame;
    }
    if (hiddenTransitionActive) {
        return kTransitionSyncPackResolvesPerFrame;
    }
    if (preferSyncPack) {
        return kUiMenuPackResolvesPerFrame;
    }
    if (modernOnlyPack) {
        return normalResolves > kNormalModernPackResolvesPerFrame
                   ? normalResolves
                   : kNormalModernPackResolvesPerFrame;
    }
    return normalResolves;
}

[[nodiscard]] constexpr bool ShouldWakeTransitionDecodeWorker(
    bool curtainDrainActive, bool hiddenTransitionActive, bool bootPrewarmBlocking) noexcept {
    return curtainDrainActive || hiddenTransitionActive || bootPrewarmBlocking;
}

// Smooth 60 FPS black-curtain hold for draining pending HD texture-pack decodes
// and GPU replacement uploads across blackout scene/stage transitions without
// blocking Core 0 or stuttering DSP audio.
struct TransitionCurtainDrainSignals {
    bool UpperBlackout = false;      // UpperFadeAlpha >= 0.99F or solid blackout cover
    bool StageOrModeChanged = false; // StageChanged || ModeChanged
    bool LoadingPhase = false;       // Boot preparation screen or savestate-load hold
    bool PackActive = false;         // Active HD texture pack with indexed textures
    uint32_t PendingPackLoads = 0U;  // Async pack decode jobs currently in flight
    bool PendingGpuUploads = false;  // Decoded pack replacements still draining to GPU
    bool UpperFading = false;        // Translucent fade-in/out (>= 0.15F): keep drain boost active
    bool Upper3dSceneSeen = true;    // Current upper frame drew 3D scene geometry (false on 0-draw/clear-only gaps)
    uint64_t CompletedGpuUploads = 0U; // Monotonic count of completed HD GPU replacement uploads
};

struct TransitionCurtainDrainResult {
    bool HoldBlackCurtain = false; // Cover swapchain with solid black curtain this frame
    bool DrainBoostActive = false; // Boost GPU upload budget (10 ms/frame) & extra decode worker
    float CurtainAlpha = 0.0F;     // 1.0 during solid hold; smoothly ramps to 0.0 on lift
};

class TransitionCurtainDrainState {
  public:
    static constexpr float kBlackoutFadeAlphaThreshold = 0.99F;
    static constexpr uint32_t kMinBlackoutFrames = 2U;         // >= 2 truly opaque black frames qualify
    static constexpr uint32_t kDefaultMaxHoldFrames = 36U;     // 600 ms at 60 Hz when stalled / no progress
    static constexpr uint32_t kExtendedMaxHoldFrames = 45U;    // 750 ms for 0-draw gap or stalled-after-progress
    static constexpr uint32_t kActiveDrainMaxHoldFrames = 120U; // 2.0 s hard cap while actively decoding/uploading
    static constexpr uint32_t kMaxDrainStallFrames = 24U;      // 400 ms without decode/GPU progress -> stalled cap
    static constexpr uint32_t kCleanReadyFramesRequired = 2U;  // Require 2 consecutive clean 3D frames before lifting
    static constexpr uint32_t kLiftFadeFrames = 4U;            // 66 ms smooth reveal once drained
    static constexpr uint32_t kCooldownFrames = 20U;

    // True when a qualified opaque blackout has been observed and the next
    // non-opaque frame may arm the curtain if its PICA pass has pending pack work.
    [[nodiscard]] constexpr bool PendingBlackoutExit() const noexcept {
        return mSawBlackout && !mHolding && mCooldown == 0U &&
               ((mBlackoutFrames >= kMinBlackoutFrames) || mSawStageOrModeDuringBlackout);
    }

    [[nodiscard]] constexpr TransitionCurtainDrainResult Observe(
        const TransitionCurtainDrainSignals& sig) noexcept {
        const bool anyPending = sig.PackActive && (sig.PendingPackLoads > 0U || sig.PendingGpuUploads);
        if (!sig.PackActive || sig.LoadingPhase) {
            Reset();
            return {};
        }

        // 1) Guest upper screen is currently opaque black: arm transition tracking.
        if (sig.UpperBlackout) {
            mSawBlackout = true;
            if (sig.StageOrModeChanged) {
                mSawStageOrModeDuringBlackout = true;
            }
            if (mBlackoutFrames < 0xFFFFU) {
                ++mBlackoutFrames;
            }
            mLiftRemaining = 0U;
            mHolding = false;
            mHeldFrames = 0U;
            mCleanReadyFrames = 0U;
            mGapHoldFrames = 0U;
            mCooldown = 0U;
            mLastPendingLoads = sig.PendingPackLoads;
            mLastCompletedGpuUploads = sig.CompletedGpuUploads;
            mDrainingProgressFrames = 0U;
            mStallFrames = 0U;
            return {false, anyPending, 0.0F};
        }

        // 2) Smooth curtain reveal fade after releasing hold.
        if (mLiftRemaining > 0U) {
            --mLiftRemaining;
            const float alpha = static_cast<float>(mLiftRemaining) / static_cast<float>(kLiftFadeFrames);
            return {false, sig.UpperFading && anyPending, alpha};
        }

        // 3) Active black-curtain hold: keep 60 Hz loop & audio running while
        //    draining pending HD pack loads and GPU uploads. Require
        //    kCleanReadyFramesRequired consecutive clean 3D frames before
        //    lifting so Frame 1's async ETC1/ETC1A4 pack loads & GPU uploads
        //    are 100% resident before fade-in reveals the room.
        if (mHolding) {
            if (sig.StageOrModeChanged) {
                mSawStageOrModeDuringBlackout = true;
            }
            if (!anyPending && sig.Upper3dSceneSeen) {
                ++mCleanReadyFrames;
                if (mCleanReadyFrames >= kCleanReadyFramesRequired) {
                    mLastPendingAtLift = 0U;
                    mHolding = false;
                    mSawBlackout = false;
                    mSawStageOrModeDuringBlackout = false;
                    mBlackoutFrames = 0U;
                    mCleanReadyFrames = 0U;
                    mGapHoldFrames = 0U;
                    mStallFrames = 0U;
                    mCooldown = kCooldownFrames;
                    mLiftRemaining = kLiftFadeFrames > 1U ? (kLiftFadeFrames - 1U) : 0U;
                    const float alpha = static_cast<float>(mLiftRemaining) / static_cast<float>(kLiftFadeFrames);
                    return {false, false, alpha};
                }
            } else {
                mCleanReadyFrames = 0U;
            }
            const bool madeProgress =
                (sig.PendingPackLoads < mLastPendingLoads) ||
                (sig.CompletedGpuUploads > mLastCompletedGpuUploads);
            if (madeProgress) {
                ++mDrainingProgressFrames;
                mStallFrames = 0U;
            } else {
                ++mStallFrames;
            }
            mLastPendingLoads = sig.PendingPackLoads;
            mLastCompletedGpuUploads = sig.CompletedGpuUploads;
            ++mHeldFrames;
            const uint32_t cap =
                (mDrainingProgressFrames >= 2U && mStallFrames < kMaxDrainStallFrames)
                    ? kActiveDrainMaxHoldFrames
                    : ((mDrainingProgressFrames >= 2U) ? kExtendedMaxHoldFrames : kDefaultMaxHoldFrames);
            if (mHeldFrames >= cap) {
                ++mCapLifts;
                const uint32_t pendingNow = sig.PendingPackLoads + (sig.PendingGpuUploads ? 1U : 0U);
                mLastPendingAtLift = pendingNow;
                mPendingAtLiftTotal += pendingNow;
                mHolding = false;
                mSawBlackout = false;
                mSawStageOrModeDuringBlackout = false;
                mBlackoutFrames = 0U;
                mCleanReadyFrames = 0U;
                mGapHoldFrames = 0U;
                mStallFrames = 0U;
                mCooldown = kCooldownFrames;
                mLiftRemaining = kLiftFadeFrames > 1U ? (kLiftFadeFrames - 1U) : 0U;
                const float alpha = static_cast<float>(mLiftRemaining) / static_cast<float>(kLiftFadeFrames);
                return {false, false, alpha};
            }
            return {true, true, 1.0F};
        }

        // 4) Blackout just lifted:
        //    - If the upper pass has not drawn 3D scene geometry yet (0-draw /
        //      clear-only pure-black loading screen between rooms), keep
        //      mSawBlackout armed and hold the black curtain (bounded by
        //      kExtendedMaxHoldFrames so a pure-2D menu can never stick black).
        //    - Once 3D scene geometry draws, arm the active drain hold whenever
        //      pending pack loads or GPU uploads are in flight (or confirm 2
        //      clean 3D frames after a held 0-draw gap). Zero-pending fades
        //      without a held gap stay untouched.
        if (mSawBlackout) {
            if (sig.StageOrModeChanged) {
                mSawStageOrModeDuringBlackout = true;
            }
            const bool qualifiedBlackout =
                (mBlackoutFrames >= kMinBlackoutFrames) || mSawStageOrModeDuringBlackout;
            if (qualifiedBlackout && mCooldown == 0U && !sig.Upper3dSceneSeen) {
                ++mGapHoldFrames;
                if (mGapHoldFrames < kExtendedMaxHoldFrames) {
                    return {true, true, 1.0F};
                }
                if (anyPending) {
                    ++mCapLifts;
                    const uint32_t pendingNow = sig.PendingPackLoads + (sig.PendingGpuUploads ? 1U : 0U);
                    mLastPendingAtLift = pendingNow;
                    mPendingAtLiftTotal += pendingNow;
                } else {
                    mLastPendingAtLift = 0U;
                }
                mSawBlackout = false;
                mSawStageOrModeDuringBlackout = false;
                mBlackoutFrames = 0U;
                mGapHoldFrames = 0U;
                mCleanReadyFrames = 0U;
                mStallFrames = 0U;
                mCooldown = kCooldownFrames;
                mLiftRemaining = kLiftFadeFrames > 1U ? (kLiftFadeFrames - 1U) : 0U;
                const float alpha = static_cast<float>(mLiftRemaining) / static_cast<float>(kLiftFadeFrames);
                return {false, false, alpha};
            }
            if (qualifiedBlackout && mCooldown == 0U && (anyPending || mGapHoldFrames > 0U)) {
                mHolding = true;
                mHeldFrames = 1U;
                mCleanReadyFrames = (!anyPending && sig.Upper3dSceneSeen) ? 1U : 0U;
                mGapHoldFrames = 0U;
                mLastPendingLoads = sig.PendingPackLoads;
                mLastCompletedGpuUploads = sig.CompletedGpuUploads;
                mDrainingProgressFrames = 0U;
                mStallFrames = 0U;
                return {true, true, 1.0F};
            }
            mSawBlackout = false;
            mSawStageOrModeDuringBlackout = false;
            mBlackoutFrames = 0U;
            mGapHoldFrames = 0U;
            mCleanReadyFrames = 0U;
            mStallFrames = 0U;
        }

        if (mCooldown > 0U) {
            --mCooldown;
        }
        return {false, sig.UpperFading && anyPending, 0.0F};
    }

    constexpr void Reset() noexcept {
        mSawBlackout = false;
        mSawStageOrModeDuringBlackout = false;
        mHolding = false;
        mBlackoutFrames = 0U;
        mHeldFrames = 0U;
        mCleanReadyFrames = 0U;
        mGapHoldFrames = 0U;
        mLiftRemaining = 0U;
        mCooldown = 0U;
        mLastPendingLoads = 0U;
        mLastCompletedGpuUploads = 0U;
        mDrainingProgressFrames = 0U;
        mStallFrames = 0U;
    }

    [[nodiscard]] constexpr bool Holding() const noexcept { return mHolding; }
    [[nodiscard]] constexpr uint32_t HeldFrames() const noexcept { return mHeldFrames; }
    [[nodiscard]] constexpr uint64_t CapLifts() const noexcept { return mCapLifts; }
    [[nodiscard]] constexpr uint64_t PendingAtLiftTotal() const noexcept { return mPendingAtLiftTotal; }
    [[nodiscard]] constexpr uint32_t LastPendingAtLift() const noexcept { return mLastPendingAtLift; }
    constexpr void ResetTelemetry() noexcept {
        mCapLifts = 0U;
        mPendingAtLiftTotal = 0U;
        mLastPendingAtLift = 0U;
    }

  private:
    bool mSawBlackout = false;
    bool mSawStageOrModeDuringBlackout = false;
    bool mHolding = false;
    uint32_t mBlackoutFrames = 0U;
    uint32_t mHeldFrames = 0U;
    uint32_t mCleanReadyFrames = 0U;
    uint32_t mGapHoldFrames = 0U;
    uint32_t mLiftRemaining = 0U;
    uint32_t mCooldown = 0U;
    uint32_t mLastPendingLoads = 0U;
    uint64_t mLastCompletedGpuUploads = 0U;
    uint32_t mDrainingProgressFrames = 0U;
    uint32_t mStallFrames = 0U;
    uint64_t mCapLifts = 0U;
    uint64_t mPendingAtLiftTotal = 0U;
    uint32_t mLastPendingAtLift = 0U;
};

// Starboard-wide Black-Curtain HD Readiness Hold tracker: active strictly
// during genuine opaque solid-black frames (never on translucent fade-ins or
// visible post-blackout frames), bounded by kDefaultCapMs (200 ms) per
// transition and time-sliced per frame (<= 6 ms render wait) so live gameplay
// and animated level starts never freeze and DSP audio never underruns.
struct CurtainHdReadinessSignals {
    bool OpaqueBlackout = false;
    bool UpperFadeActive = false;
    bool PackActive = false;
    bool HasPendingLoads = false;
    bool HasPendingGpuUploads = false;
};

struct CurtainHdReadinessDecision {
    bool Active = false;
    bool ResetBudget = false;
    bool ExitGraceFrame = false;
    double RemainingBudgetMs = 0.0;
};

class CurtainHdReadinessTracker {
  public:
    static constexpr double kDefaultCapMs = 200.0;
    static constexpr uint32_t kExitGraceFrames = 0U;

    [[nodiscard]] constexpr CurtainHdReadinessDecision Observe(
        const CurtainHdReadinessSignals& sig) noexcept {
        if (!sig.PackActive) {
            Reset();
            return {};
        }
        if (sig.OpaqueBlackout) {
            bool resetBudget = false;
            if (!mWasInCurtain) {
                mRemainingBudgetMs = kDefaultCapMs;
                resetBudget = true;
            }
            mWasInCurtain = true;
            mExitFramesRemaining = 0U;
            const bool active = mRemainingBudgetMs > 0.0;
            return {active, resetBudget, false, mRemainingBudgetMs};
        }
        // Immediately disarm as soon as opaque blackout ends so visible frames
        // animating in (e.g. level start or fade-in) never block synchronously.
        mWasInCurtain = false;
        mExitFramesRemaining = 0U;
        mRemainingBudgetMs = 0.0;
        return {false, false, false, 0.0};
    }

    constexpr void ConsumeMs(double elapsedMs) noexcept {
        if (!(elapsedMs > 0.0)) {
            return;
        }
        mRemainingBudgetMs = (elapsedMs >= mRemainingBudgetMs) ? 0.0 : (mRemainingBudgetMs - elapsedMs);
    }

    constexpr void SyncRemainingMs(double remainingMs) noexcept {
        if (remainingMs < mRemainingBudgetMs) {
            mRemainingBudgetMs = remainingMs > 0.0 ? remainingMs : 0.0;
        }
    }

    constexpr void Reset() noexcept {
        mWasInCurtain = false;
        mExitFramesRemaining = 0U;
        mRemainingBudgetMs = 0.0;
    }

    [[nodiscard]] constexpr double RemainingBudgetMs() const noexcept { return mRemainingBudgetMs; }
    [[nodiscard]] constexpr uint32_t ExitFramesRemaining() const noexcept { return mExitFramesRemaining; }

  private:
    bool mWasInCurtain = false;
    uint32_t mExitFramesRemaining = 0U;
    double mRemainingBudgetMs = 0.0;
};

inline constexpr uint32_t kCurtainHdDrainPerFrameWaitCapMs = 6U;
inline constexpr uint64_t kCurtainHdDrainPerFrameWaitCapNs = 6'000'000ULL;
inline constexpr uint64_t kCurtainHdDrainPerFrameWaitCapUs = 6'000ULL;
inline constexpr uint64_t kCurtainHdDrainPrePresentCapUs = 4'000ULL;

[[nodiscard]] constexpr uint32_t EffectiveCurtainHdSyncWaitMs(
    bool curtainHdDrainActive, uint64_t remainingUs,
    bool opaqueBlackoutActive = true, uint64_t usedWaitNsThisFrame = 0U) noexcept {
    if (!curtainHdDrainActive || !opaqueBlackoutActive || remainingUs == 0U ||
        usedWaitNsThisFrame >= kCurtainHdDrainPerFrameWaitCapNs) {
        return 0U;
    }
    const uint64_t remainingTransitionMs = (remainingUs + 999ULL) / 1000ULL;
    const uint64_t remainingFrameNs = kCurtainHdDrainPerFrameWaitCapNs - usedWaitNsThisFrame;
    const uint64_t remainingFrameMs = (remainingFrameNs + 999'999ULL) / 1'000'000ULL;
    const uint64_t boundedMs = std::min<uint64_t>(
        std::min<uint64_t>(remainingTransitionMs, remainingFrameMs),
        static_cast<uint64_t>(kCurtainHdDrainPerFrameWaitCapMs));
    return static_cast<uint32_t>(boundedMs);
}

[[nodiscard]] inline uint32_t EffectivePackResolvesPerFrame(bool boosted = TexturePackLivePreviewBoost()) noexcept {
    return boosted ? kBoostedPackResolvesPerFrame : kNormalPackResolvesPerFrame;
}

[[nodiscard]] inline uint64_t EffectiveReplacementBytesPerFrame(bool boosted = TexturePackLivePreviewBoost()) noexcept {
    return boosted ? kBoostedReplacementBytesPerFrame : kNormalReplacementBytesPerFrame;
}

[[nodiscard]] inline uint64_t EffectiveReplacementUploadBudgetNs(bool boosted = TexturePackLivePreviewBoost()) noexcept {
    return boosted ? kBoostedReplacementUploadBudgetNs : kNormalReplacementUploadBudgetNs;
}

// Combined per-frame byte budget gate for large HD texture uploads (always
// permits at least one upload when nothing has uploaded on this frame yet).
[[nodiscard]] constexpr bool AllowsLargeTextureUpload(uint64_t usedBytesThisFrame, uint64_t uploadBytes,
                                                      uint64_t budgetBytes) noexcept {
    return usedBytesThisFrame == 0U || usedBytesThisFrame + uploadBytes <= budgetBytes;
}

// Combined per-frame byte and render-thread time budget gate for HD uploads.
// Permits at least one upload on an empty frame for forward progress, then
// defers further uploads once either the byte or time budget is exhausted.
[[nodiscard]] constexpr bool AllowsReplacementTextureUpload(uint64_t usedBytesThisFrame, uint64_t uploadBytes,
                                                            uint64_t budgetBytes, uint64_t usedNsThisFrame,
                                                            uint64_t budgetNs) noexcept {
    if (usedBytesThisFrame == 0U && usedNsThisFrame == 0U) {
        return true;
    }
    return usedBytesThisFrame + uploadBytes <= budgetBytes && usedNsThisFrame < budgetNs;
}

// Defer optional (non-boosted) HD replacement and UI-upscale uploads by one
// frame whenever the current frame already spent significant budget on
// mandatory native texture creation or large persistent geometry bursts (e.g.
// region crossings). Native textures still draw immediately on that frame, and
// a 2-frame consecutive cap guarantees forward progress under sustained loads.
constexpr uint64_t kDeferOptionalUploadNativeTexNs = 1'500'000ULL;
constexpr uint64_t kDeferOptionalUploadGeometryBytes = 512ULL << 10;
constexpr uint32_t kMaxConsecutiveOptionalUploadDefers = 2U;

[[nodiscard]] constexpr bool ShouldDeferOptionalTextureUpload(bool boosted, uint64_t nativeTexCreateNsThisFrame,
                                                              uint64_t geometryUploadBytesThisFrame,
                                                              uint32_t consecutiveDeferFrames) noexcept {
    if (boosted || consecutiveDeferFrames >= kMaxConsecutiveOptionalUploadDefers) {
        return false;
    }
    return nativeTexCreateNsThisFrame >= kDeferOptionalUploadNativeTexNs ||
           geometryUploadBytesThisFrame >= kDeferOptionalUploadGeometryBytes;
}

// Defer static-world GPU ScaleForce passes on visible handheld frames that
// already spent >= kDeferOptionalUploadNativeTexNs creating mandatory native
// textures (or uploaded a large geometry burst), so cold scene-entry frames
// do not stack ScaleForce + mip pyramids on top of native texture uploads.
[[nodiscard]] constexpr bool ShouldDeferVisibleStaticScaleForce(
    bool docked, bool hiddenTransition, uint64_t nativeTexCreateNsThisFrame,
    uint64_t geometryUploadBytesThisFrame = 0U) noexcept {
    if (docked || hiddenTransition) {
        return false;
    }
    return nativeTexCreateNsThisFrame >= kDeferOptionalUploadNativeTexNs ||
           geometryUploadBytesThisFrame >= kDeferOptionalUploadGeometryBytes;
}

// ---- reusable large staging pool policy -----------------------------------

constexpr uint64_t kLargeStagingIdleFrames = 3600U;
constexpr uint32_t kLargeStagingMaxPermanentWarmBytes = 16U << 20;

struct PicaLargeStagingSlotMeta {
    uint32_t Bytes = 0;
    uint64_t LastUsedFrame = 0;
    uint32_t UsedBytes = 0;
};

// Picks the single largest pooled staging slot within `maxBytes` to keep warm
// across idle stretches so region-crossing HD texture uploads avoid repeat
// dkMemBlockCreate kernel stalls on the render thread.
[[nodiscard]] inline size_t SelectRetainedWarmLargeStagingSlot(
    std::span<const PicaLargeStagingSlotMeta> slots,
    uint32_t maxBytes = kLargeStagingMaxPermanentWarmBytes) noexcept {
    size_t bestIdx = slots.size();
    uint32_t bestBytes = 0U;
    for (size_t i = 0U; i < slots.size(); ++i) {
        if (slots[i].Bytes > bestBytes && slots[i].Bytes <= maxBytes) {
            bestBytes = slots[i].Bytes;
            bestIdx = i;
        }
    }
    return bestIdx;
}

// Rounds large staging block sizes into coarse tiers so slightly larger
// uploads reuse a warm block instead of churning dkMemBlockCreate/Destroy.
[[nodiscard]] constexpr uint32_t RoundLargeStagingAllocationBytes(uint32_t alignedBytes) noexcept {
    if (alignedBytes == 0U) {
        return 0U;
    }
    if (alignedBytes <= (4U << 20)) {
        return 4U << 20;
    }
    if (alignedBytes <= (6U << 20)) {
        return 6U << 20;
    }
    if (alignedBytes <= (12U << 20)) {
        return 12U << 20;
    }
    if (alignedBytes <= (16U << 20)) {
        return 16U << 20;
    }
    if (alignedBytes <= (24U << 20)) {
        return 24U << 20;
    }
    return alignedBytes;
}

constexpr uint64_t kLargeStagingNeverUsedFrame = ~0ULL;

[[nodiscard]] constexpr bool IsLargeStagingSlotGpuFree(uint64_t lastUsedFrame, uint64_t currentFrame,
                                                       uint64_t framesInFlight) noexcept {
    if (lastUsedFrame == kLargeStagingNeverUsedFrame) {
        return true;
    }
    return currentFrame >= lastUsedFrame && (currentFrame - lastUsedFrame) >= framesInFlight;
}

[[nodiscard]] constexpr bool IsLargeStagingSlotIdleExpired(uint64_t lastUsedFrame, uint64_t currentFrame,
                                                           uint64_t idleFrames = kLargeStagingIdleFrames) noexcept {
    if (lastUsedFrame == kLargeStagingNeverUsedFrame) {
        return false;
    }
    return currentFrame >= lastUsedFrame && (currentFrame - lastUsedFrame) >= idleFrames;
}

// Sub-allocates `requiredBytes` (aligned to `alignment`, a power of two >= 64)
// from a staging slot already claimed by `currentFrame`, packing multiple
// same-frame HD texture uploads into one warm CpuCached DkMemBlock with zero
// extra dkMemBlockCreate kernel calls. Picks the tightest-fitting slot.
[[nodiscard]] inline size_t SelectIntraFrameLargeStagingSlot(std::span<const PicaLargeStagingSlotMeta> slots,
                                                             uint32_t requiredBytes, uint32_t alignment,
                                                             uint64_t currentFrame, uint32_t& outOffset) noexcept {
    outOffset = 0U;
    if (requiredBytes == 0U || currentFrame == kLargeStagingNeverUsedFrame) {
        return slots.size();
    }
    const uint32_t align = alignment < 64U ? 64U : alignment;
    size_t bestIdx = slots.size();
    uint32_t bestRemaining = UINT32_MAX;
    uint32_t bestOffset = 0U;
    for (size_t i = 0U; i < slots.size(); ++i) {
        if (slots[i].LastUsedFrame != currentFrame || slots[i].Bytes < requiredBytes) {
            continue;
        }
        const uint64_t aligned64 =
            (static_cast<uint64_t>(slots[i].UsedBytes) + (align - 1U)) & ~static_cast<uint64_t>(align - 1U);
        if (aligned64 > slots[i].Bytes || requiredBytes > slots[i].Bytes - static_cast<uint32_t>(aligned64)) {
            continue;
        }
        const uint32_t offset = static_cast<uint32_t>(aligned64);
        const uint32_t remaining = slots[i].Bytes - (offset + requiredBytes);
        if (remaining < bestRemaining) {
            bestRemaining = remaining;
            bestIdx = i;
            bestOffset = offset;
        }
    }
    if (bestIdx < slots.size()) {
        outOffset = bestOffset;
    }
    return bestIdx;
}

// Picks the smallest GPU-free slot whose capacity covers `requiredBytes`, or
// `slots.size()` when none is available.
[[nodiscard]] inline size_t SelectReusableLargeStagingSlot(std::span<const PicaLargeStagingSlotMeta> slots,
                                                           uint32_t requiredBytes, uint64_t currentFrame,
                                                           uint64_t framesInFlight) noexcept {
    size_t bestIdx = slots.size();
    uint32_t bestBytes = UINT32_MAX;
    for (size_t i = 0U; i < slots.size(); ++i) {
        if (slots[i].Bytes >= requiredBytes &&
            IsLargeStagingSlotGpuFree(slots[i].LastUsedFrame, currentFrame, framesInFlight) &&
            slots[i].Bytes < bestBytes) {
            bestIdx = i;
            bestBytes = slots[i].Bytes;
        }
    }
    return bestIdx;
}

// When no slot fits `requiredBytes` and the pool is at capacity, picks the
// smallest GPU-free slot to replace, or `slots.size()` if all slots are busy.
[[nodiscard]] inline size_t SelectReplaceableLargeStagingSlot(std::span<const PicaLargeStagingSlotMeta> slots,
                                                              uint64_t currentFrame, uint64_t framesInFlight) noexcept {
    size_t bestIdx = slots.size();
    uint32_t bestBytes = UINT32_MAX;
    for (size_t i = 0U; i < slots.size(); ++i) {
        if (IsLargeStagingSlotGpuFree(slots[i].LastUsedFrame, currentFrame, framesInFlight) &&
            slots[i].Bytes < bestBytes) {
            bestIdx = i;
            bestBytes = slots[i].Bytes;
        }
    }
    return bestIdx;
}

// ---- 2D UI / artwork draw classification ----------------------------------

// Pure classification shared between 3D-only FXAA boundary detection and built-in
// 2D UI texture upscaling. WidescreenPlacement == 2 always marks a native-aspect
// 2D UI canvas; WidescreenPlacement == 1 stretches across the widened axis for
// both perspective 3D world draws and full-width 2D artwork/text. PICA register
// 0x0107 with depth_test=0 and leftover depth_write=1 (0x1F40) is decoded as
// DepthTestEnabled=true with DepthCompare=Always, so only an active depth
// comparison (DepthTestEnabled && DepthCompare != Always) indicates 3D depth
// testing.
[[nodiscard]] inline bool IsPica2dUiOrArtworkDrawPlan(const Renderer3ds::PicaDrawView& draw) noexcept {
    if (draw.CompositionDomain == Renderer3ds::PicaCompositionDomain::Ui ||
        draw.CompositionDomain == Renderer3ds::PicaCompositionDomain::Screen ||
        draw.Composition.Layer == Renderer3ds::PicaCompositionLayer::Ui) {
        return true;
    }
    if (draw.Composition.Layer == Renderer3ds::PicaCompositionLayer::OpaqueWorld ||
        draw.Composition.Layer == Renderer3ds::PicaCompositionLayer::TransparentWorld ||
        draw.Composition.Layer == Renderer3ds::PicaCompositionLayer::Atmosphere) {
        return false;
    }
    if (draw.FramebufferWidth < 240U || draw.FramebufferHeight < 320U) {
        return false;
    }
    // Stencil-tested passes without an explicit UI domain/layer (such as
    // SM3DL's orthographic shadow-volume darken quad, which can carry
    // WidescreenPlacement == 2 when measured as a sub-fullscreen quad) belong
    // to the 3D scene pass and must never trigger premature MSAA resolve /
    // 3D-to-2D post split (which would bind empty 1x stencil instead of
    // DepthMsaaView and erase all stencil shadows).
    if (draw.Stencil.Enabled) {
        return false;
    }
    const auto hasProjectionShapeAt = [&](size_t rowOffset, Sm3dl::GlProjectionShape wanted) noexcept -> bool {
        const size_t byteOffset = Sm3dl::kPicaPackedVertexFloatOffset + rowOffset * Sm3dl::kPicaPackedVec4Bytes;
        if (draw.VertexUniformBytes.size() < byteOffset + 4U * Sm3dl::kPicaPackedVec4Bytes) {
            return false;
        }
        const uint8_t* matPtr = draw.VertexUniformBytes.data() + byteOffset;
        // Fast reject on row 3 (w-row) before copying all 64 bytes or calling std::hypot:
        // DecodeGlProjection classifies Orthographic only when |r12|,|r13|,|r14| <= 1e-6 and r15 > 1e-6,
        // and Perspective only when |r12|,|r13|,|r15| <= 1e-6 and |r14| > 1e-6.
        float wRow[4]{};
        std::memcpy(wRow, matPtr + 48U, sizeof(wRow));
        constexpr float kProjEpsilon = 1.0e-6F;
        if (!(std::abs(wRow[0]) <= kProjEpsilon && std::abs(wRow[1]) <= kProjEpsilon)) {
            return false;
        }
        if (wanted == Sm3dl::GlProjectionShape::Orthographic) {
            if (!(std::abs(wRow[2]) <= kProjEpsilon && wRow[3] > kProjEpsilon)) {
                return false;
            }
        } else if (wanted == Sm3dl::GlProjectionShape::Perspective) {
            if (!(std::abs(wRow[2]) > kProjEpsilon && std::abs(wRow[3]) <= kProjEpsilon)) {
                return false;
            }
        } else {
            return false;
        }
        std::array<float, 16> rows{};
        std::memcpy(rows.data(), matPtr, sizeof(rows));
        return Sm3dl::DecodeGlProjection(rows).Shape == wanted;
    };
    const bool effectiveDepthTest =
        draw.DepthTestEnabled && draw.DepthCompare != Renderer3ds::PicaCompareFunction::Always;
    if (draw.WidescreenPlacement == 2U) {
        return true;
    }
    const bool hasPersp04 =
        hasProjectionShapeAt(0U, Sm3dl::GlProjectionShape::Perspective) ||
        hasProjectionShapeAt(4U, Sm3dl::GlProjectionShape::Perspective);
    const bool hasOrtho04 =
        hasProjectionShapeAt(0U, Sm3dl::GlProjectionShape::Orthographic) ||
        hasProjectionShapeAt(4U, Sm3dl::GlProjectionShape::Orthographic);
    // NW4C 3D shaders store their perspective projection at c86..c89 (row 86).
    // Guard against sticky/stale c86..c89 left over on subsequent 2D draws by
    // rejecting draws that carry an orthographic matrix in c0..c7 or whose
    // prewarmed shader UBO range does not reach row 89.
    constexpr size_t kNw4cProjEndBytes =
        Sm3dl::kPicaPackedVertexFloatOffset + 90U * Sm3dl::kPicaPackedVec4Bytes;
    const bool shaderCanReadRow86 =
        draw.PrewarmedVertexUsedUniformBytes == 0U ||
        draw.PrewarmedVertexUsedUniformBytes >= kNw4cProjEndBytes;
    const bool hasNw4cPersp86 =
        !hasOrtho04 && shaderCanReadRow86 &&
        hasProjectionShapeAt(86U, Sm3dl::GlProjectionShape::Perspective);
    if (draw.WidescreenPlacement == 1U) {
        if (effectiveDepthTest) {
            return false;
        }
        // Depthless 3D perspective sky/cloud/atmosphere draws carry a perspective
        // projection matrix and belong to the 3D scene rather than 2D UI.
        if (hasPersp04 || hasNw4cPersp86) {
            return false;
        }
        return true;
    }
    // Check Perspective before Orthographic: a 3D draw with Perspective in c0..c3
    // and an affine 4x4 modelview matrix in c4..c7 (w-row 0,0,0,1) is 3D geometry,
    // even when depth testing is off (sky/cloud/atmosphere passes).
    if (hasPersp04 || hasNw4cPersp86) {
        return false;
    }
    if (hasOrtho04) {
        return true;
    }
    return !effectiveDepthTest;
}

// Pure draw-level gate for title-opt-in async upscaling of static unmipmapped
// world/background/tileset textures. Separate from IsPica2dUiOrArtworkDrawPlan
// so 3D-only FXAA/post-pass classification and HD texture pack UI flags stay
// completely unchanged.
[[nodiscard]] inline bool IsPicaWorldUpscaleDrawPlan(const Renderer3ds::PicaDrawView& draw, bool is2dUi,
                                                     bool worldUpscaleEnabled) noexcept {
    if (!worldUpscaleEnabled || is2dUi || draw.DepthOnly) {
        return false;
    }
    if (draw.FramebufferWidth < 240U || draw.FramebufferHeight < 320U) {
        return false;
    }
    return true;
}

// ---- GPU Single-Pass 2x/4x xBRZ Freescale world texture upscaling policy ---

inline constexpr uint32_t kPicaScaleForceMinDim = 8U;
inline constexpr uint32_t kPicaScaleForceMaxDim = 1024U;
inline constexpr uint32_t kPicaScaleForceDynamicDimThreshold = 512U;
inline constexpr size_t kPicaScaleForceDynamicMaxSlots = 8U;
inline constexpr uint64_t kPicaScaleForceDynamicBudgetBytes = 256ULL << 20;
inline constexpr uint64_t kPicaScaleForceStaticBudgetBytes = 160ULL << 20;
inline constexpr uint32_t kPicaScaleForceStaticMaxEntries = 768U;

// Runtime toggle resolution for GPU ScaleForce: config/gpu_scaleforce ("0"
// disables, "1" or empty enables) overrides the TitleHooks default.
[[nodiscard]] constexpr bool ResolveGpuScaleForceWorldTextures(bool titleHookDefault, bool configPresent,
                                                               std::string_view configText) noexcept {
    if (!configPresent) {
        return titleHookDefault;
    }
    const std::string_view trimmed = TrimAsciiWhitespace(configText);
    return trimmed.empty() || trimmed.front() != '0';
}

// Optional config/gpu_scaleforce_scale override ("2" forces 2x, "4" forces 4x,
// anything else / absent returns 0 for auto).
[[nodiscard]] constexpr uint32_t ParseGpuScaleForceScaleOverride(std::string_view configText) noexcept {
    const std::string_view trimmed = TrimAsciiWhitespace(configText);
    if (trimmed == "2") {
        return 2U;
    }
    if (trimmed == "4") {
        return 4U;
    }
    return 0U;
}

// Target upscale factor for GPU single-pass xBRZ Freescale:
// - Textures <= 512x512 always upscale 4x (max 2048x2048 = 16 MiB).
// - Dirty-tile-eligible dynamic atlases (e.g. 1024x1024 stage tile atlases)
//   upscale 4x (4096x4096 with Mip0..2) in both docked and handheld so 4x HD
//   sub-tile pack strips composite 1:1 without downsampling and unreplaced
//   tiles get full 4x xBRZ sharpness, while progressive band slicing and
//   dirty-rect Mip0..2 keep frame times and handheld L2/DRAM bandwidth low.
// - Non-dirty-tile > 512 textures remain 4x docked / 2x handheld.
[[nodiscard]] constexpr uint32_t ResolveGpuScaleForceFactor(uint32_t width, uint32_t height, bool docked,
                                                            uint32_t configOverride = 0U,
                                                            bool dirtyTileEligible = false) noexcept {
    if (configOverride == 2U || configOverride == 4U) {
        return configOverride;
    }
    if (width <= kPicaScaleForceDynamicDimThreshold && height <= kPicaScaleForceDynamicDimThreshold) {
        return 4U;
    }
    if (dirtyTileEligible) {
        return 4U;
    }
    return docked ? 4U : 2U;
}

inline constexpr uint32_t kPicaScaleForceDynamicAtlasMipLevels = 3U;
inline constexpr uint32_t kPicaScaleForceStaticMaxMipLevels = 5U;

// Large dirty-tile dynamic atlases (>= 2048x2048, e.g. 4x 4096x4096 stage
// atlases) allocate Mip0..2 (3 levels: 4096 -> 2048 -> 1024) updated via fast
// dirty-rect 2D linear blits so handheld 720p sampling hits Mip 0/1 with zero
// minification shimmer and lower Tegra X1 L2/DRAM bandwidth.
[[nodiscard]] constexpr uint32_t ResolveScaleForceDynamicAtlasMipLevels(bool dirtyTileDynamicAtlas,
                                                                        uint32_t dstWidth,
                                                                        uint32_t dstHeight) noexcept {
    if (dirtyTileDynamicAtlas && dstWidth >= 2048U && dstHeight >= 2048U) {
        return kPicaScaleForceDynamicAtlasMipLevels;
    }
    return 1U;
}

// Static 3D world ScaleForce textures allocate a hardware mipmap pyramid
// down to >= 32 px on the minor axis (up to 5 levels, generated once on the GPU
// when xBRZ finishes) so distant foliage, pillars, and ground eliminate
// minification shimmer and cut Tegra X1 L1 texture-cache thrashing at 0.00 ms
// steady-state cost. 2D UI artwork keeps 1 mip level for razor-sharp 1:1 edges.
[[nodiscard]] constexpr uint32_t ResolveScaleForceStaticMipLevels(uint32_t dstWidth, uint32_t dstHeight,
                                                                  bool is2dUi) noexcept {
    if (is2dUi || dstWidth < 64U || dstHeight < 64U) {
        return 1U;
    }
    uint32_t levels = 1U;
    uint32_t w = dstWidth;
    uint32_t h = dstHeight;
    while (levels < kPicaScaleForceStaticMaxMipLevels && w >= 64U && h >= 64U) {
        w >>= 1U;
        h >>= 1U;
        ++levels;
    }
    return levels;
}

// Runtime config/gpu_scaleforce_2d ("0" disables, "1" or empty enables)
// overrides the TitleHooks::GpuScaleForceLargeUnreplaced2d default.
[[nodiscard]] constexpr bool ResolveGpuScaleForceLargeUnreplaced2d(bool titleHookDefault, bool configPresent,
                                                                   std::string_view configText) noexcept {
    if (!configPresent) {
        return titleHookDefault;
    }
    const std::string_view trimmed = TrimAsciiWhitespace(configText);
    return trimmed.empty() || trimmed.front() != '0';
}

inline constexpr uint32_t kPicaScaleForceLarge2dMinDim = 128U;
inline constexpr uint32_t kPicaScaleForceLarge2dMaxDim = 512U;

// PICA200 single- and two-channel font/glyph/mask formats (LA8=5, L8=7, A8=8,
// LA4=9, L4=10, A4=11) stay on the alpha-aware UI upscaler on 2D UI draws.
[[nodiscard]] constexpr bool IsPicaScaleForceFontOrMaskFormat(uint8_t nativeFormat) noexcept {
    return nativeFormat == 5U || nativeFormat == 7U || nativeFormat == 8U ||
           nativeFormat == 9U || nativeFormat == 10U || nativeFormat == 11U;
}

// Pure alpha/glyph mask formats (A8=8, LA4=9, A4=11) never run xBRZ ScaleForce
// even when drawn outside 2D-UI classification, whereas 3D world grayscale stone
// / metal / prop textures (L8=7, L4=10, LA8=5) stay eligible on 3D draws.
[[nodiscard]] constexpr bool IsPicaScaleForcePureGlyphMaskFormat(uint8_t nativeFormat) noexcept {
    return nativeFormat == 8U || nativeFormat == 9U || nativeFormat == 11U;
}

// Non-color data formats such as HILO8 (6), used for 2-channel tangent-space
// normal/bump maps, must never be sharpened or contour-snapped by upscalers.
[[nodiscard]] constexpr bool IsPicaScaleForceNonColorDataFormat(uint8_t nativeFormat) noexcept {
    return nativeFormat == 6U;
}

// Extracts the bitmask of texture slots (bits 0..2) bound as PICA fragment-
// lighting bump or tangent maps from PicaFragmentFeatureView.
[[nodiscard]] inline uint8_t ComputePicaBumpTextureSlotMask(
    const Renderer3ds::PicaFragmentFeatureView& features) noexcept {
    if (!features.FragmentLightingEnabled || !features.FragmentLighting.Available()) {
        return 0U;
    }
    if (features.FragmentLighting.BumpMode != Renderer3ds::PicaFragmentLightingBumpMode::None &&
        features.FragmentLighting.BumpTextureUnit < 3U) {
        return static_cast<uint8_t>(1U << features.FragmentLighting.BumpTextureUnit);
    }
    return 0U;
}

// Pure eligibility gate for real-time GPU single-pass 12-tap EASU ScaleForce
// texture upscaling:
// - Excludes render-target/framebuffer textures, bump/normal maps, and HILO8
//   non-color data textures unconditionally (including 1.0x pack replacements).
// - For 2D UI/artwork draws: disabled by default unless allowLargeUnreplaced2d
//   is opted in, and even then strictly accepts static, unreplaced (or 1.0x
//   same-resolution pack), non-font color artwork in [128..512] on both axes
//   (0.00 ms per-frame after one-shot static upscale), allowing 1.0x 2D/ortho
//   world backdrops to upscale cleanly while >=2x HD pack art stays untouched.
// - For 3D world/prop/atlas draws: requires enabled (default false), accepts
//   native textures in [8..1024] on both axes and 1.0x same-resolution pack
//   replacements, while >= 2x HD pack replacements bypass ScaleForce untouched.
// - When world ScaleForce is enabled, mipmapped (>1 level) or panoramic (>512
//   non-dynamic) non-font color textures that fall into fallback 2D-UI
//   classification (e.g. depthless background layers that the CPU UI upscaler
//   skips) remain eligible for ScaleForce rather than falling back to blurry 1x.
// - Excludes tiny unreplaced soft translucent VFX sprites/particles (depth-write
//   disabled + blended, <=32x32) and tiny AlphaTest dissolve heightmaps (min
//   axis <=32) while allowing >=64px blended lava/floor decals, >=64x64
//   alpha-cutout foliage/fences, opaque world textures, 2D UI, and HD packs to
//   upscale smoothly via continuous 12-tap EASU without staircases.
[[nodiscard]] constexpr bool ShouldGpuScaleForceTexture(bool enabled, bool is2dUi, bool isRenderTarget,
                                                        uint32_t nativeWidth, uint32_t nativeHeight,
                                                        bool hasReplacement = false, uint32_t replacementWidth = 0U,
                                                        uint32_t replacementHeight = 0U,
                                                        bool allowLargeUnreplaced2d = false,
                                                        uint8_t nativeFormat = 0U,
                                                        bool isDynamic = false,
                                                        uint32_t nativeMipLevels = 1U,
                                                        bool isBumpMap = false,
                                                        bool isSoftTranslucentVfx = false,
                                                        bool isAlphaTestDissolve = false,
                                                        bool isPointSampled = false) noexcept {
    if (isRenderTarget || isBumpMap || IsPicaScaleForceNonColorDataFormat(nativeFormat)) {
        return false;
    }
    // Unreplaced pure alpha/glyph mask atlases (A8/LA4/A4) never run GPU
    // ScaleForce even outside 2D-UI classification; 2D UI also keeps L8/L4/LA8
    // on the alpha-aware UI upscaler, while 3D world L8/L4/LA8 textures remain
    // eligible so grayscale rocks/statues/metal props do not stay raw 1x.
    if (!hasReplacement && IsPicaScaleForcePureGlyphMaskFormat(nativeFormat)) {
        return false;
    }
    const bool is1xReplacement =
        hasReplacement && replacementWidth == nativeWidth && replacementHeight == nativeHeight;
    const bool worldBackdropOnFallback2d =
        enabled && is2dUi && !isPointSampled && !IsPicaScaleForceFontOrMaskFormat(nativeFormat) &&
        (nativeMipLevels > 1U ||
         (!isDynamic && (nativeWidth > kPicaScaleForceDynamicDimThreshold ||
                         nativeHeight > kPicaScaleForceDynamicDimThreshold)));
    const bool effectiveIs2dUi = is2dUi && !worldBackdropOnFallback2d;
    if (effectiveIs2dUi) {
        if (!allowLargeUnreplaced2d || isPointSampled || (hasReplacement && !is1xReplacement) || isDynamic ||
            IsPicaScaleForceFontOrMaskFormat(nativeFormat)) {
            return false;
        }
        return nativeWidth >= kPicaScaleForceLarge2dMinDim &&
               nativeHeight >= kPicaScaleForceLarge2dMinDim &&
               nativeWidth <= kPicaScaleForceLarge2dMaxDim &&
               nativeHeight <= kPicaScaleForceLarge2dMaxDim;
    }
    if (!enabled) {
        return false;
    }
    if (nativeWidth < kPicaScaleForceMinDim || nativeHeight < kPicaScaleForceMinDim ||
        nativeWidth > kPicaScaleForceMaxDim || nativeHeight > kPicaScaleForceMaxDim) {
        return false;
    }
    if (hasReplacement) {
        return is1xReplacement;
    }
    if (isSoftTranslucentVfx && std::min(nativeWidth, nativeHeight) <= 32U &&
        std::max(nativeWidth, nativeHeight) <= 64U) {
        return false;
    }
    if (isAlphaTestDissolve && std::min(nativeWidth, nativeHeight) <= 32U) {
        return false;
    }
    return true;
}

// Routes large unreplaced 2D artwork (postcards, illustrated 2D panels) that
// enter GPU ScaleForce through the effectiveIs2dUi (allowLargeUnreplaced2d)
// path onto the dedicated crisp 2D artwork shader while leaving 3D world /
// tileset textures and panoramic backdrops on xBRZ Freescale.
[[nodiscard]] constexpr bool ShouldUseSmooth2dArtworkScaleForce(
    bool enabled, bool is2dUi, bool isRenderTarget, uint32_t nativeWidth, uint32_t nativeHeight,
    bool hasReplacement = false, bool allowLargeUnreplaced2d = false, uint8_t nativeFormat = 0U,
    bool isDynamic = false, uint32_t nativeMipLevels = 1U, bool isBumpMap = false,
    bool isPointSampled = false) noexcept {
    if (isRenderTarget || isBumpMap || IsPicaScaleForceNonColorDataFormat(nativeFormat) || !is2dUi ||
        !allowLargeUnreplaced2d || isPointSampled || hasReplacement || isDynamic ||
        IsPicaScaleForceFontOrMaskFormat(nativeFormat)) {
        return false;
    }
    const bool worldBackdropOnFallback2d =
        enabled && is2dUi && !IsPicaScaleForceFontOrMaskFormat(nativeFormat) &&
        (nativeMipLevels > 1U ||
         (!isDynamic && (nativeWidth > kPicaScaleForceDynamicDimThreshold ||
                         nativeHeight > kPicaScaleForceDynamicDimThreshold)));
    if (worldBackdropOnFallback2d) {
        return false;
    }
    return nativeWidth >= kPicaScaleForceLarge2dMinDim &&
           nativeHeight >= kPicaScaleForceLarge2dMinDim &&
           nativeWidth <= kPicaScaleForceLarge2dMaxDim &&
           nativeHeight <= kPicaScaleForceLarge2dMaxDim;
}

[[nodiscard]] constexpr uint8_t PicaScaleForceWrapCode(PicaWrap wrap) noexcept {
    if (wrap == PicaWrap::Repeat) {
        return 1U;
    }
    if (wrap == PicaWrap::MirroredRepeat) {
        return 2U;
    }
    return 0U;
}

[[nodiscard]] constexpr uint8_t PicaScaleForceWrapFlags(PicaWrap wrapS, PicaWrap wrapT) noexcept {
    return static_cast<uint8_t>(PicaScaleForceWrapCode(wrapS) | (PicaScaleForceWrapCode(wrapT) << 2U));
}

// Nearest mip-0 sampler used by single-pass xBRZ Freescale for pica_source so
// Repeat and MirroredRepeat textures stay seamless across tile boundaries.
[[nodiscard]] constexpr PicaSamplerKey MakeScaleForceSourceSamplerKey(
    const Renderer3ds::PicaTextureView& texture) noexcept {
    PicaSamplerKey key{};
    key.MinLinear = false;
    key.MagLinear = false;
    key.Mip = PicaMipFilter::None;
    const PicaWrap wrapS = MapPicaWrap(texture.NativeWrapS);
    const PicaWrap wrapT = MapPicaWrap(texture.NativeWrapT);
    key.WrapS = (wrapS == PicaWrap::Repeat || wrapS == PicaWrap::MirroredRepeat) ? wrapS : PicaWrap::ClampToEdge;
    key.WrapT = (wrapT == PicaWrap::Repeat || wrapT == PicaWrap::MirroredRepeat) ? wrapT : PicaWrap::ClampToEdge;
    key.MinLevel = 0U;
    key.MaxLevel = 0U;
    return key;
}

// Negative sampler LOD bias (-0.75) for multi-mip 4x xBRZ dynamic atlases
// (4096x4096 Mip0..2): at 720p handheld (~48px tile over 96px Mip0 tile),
// natural LOD is +1.00..+1.13 which otherwise samples 100% box-blurred Mip1/2
// and 0% crisp Mip0. Biasing by -0.75 keeps ~75% Mip0 sharpness at 720p while
// still transitioning smoothly to Mip1/Mip2 on zoomed-out cameras.
inline constexpr int8_t kScaleForceDynamicAtlasLodBiasQuarters = -3;
// Gentle negative sampler LOD bias (-0.25 = -1 quarter) for large (> 512px)
// multi-mip opaque static 4x ScaleForce 3D world textures: preserves crisp
// grain/strata detail on 720p handheld and oblique surfaces while preventing
// Nyquist shimmer on fine ground foliage and grass.
inline constexpr int8_t kScaleForceStaticWorldLodBiasQuarters = -1;
// Moderate negative sampler LOD bias (-0.50 = -2 quarters) for <= 512x512
// multi-mip opaque static ScaleForce 3D world textures: offsets Maxwell L2
// hardware LOD (+0.50 mip levels above PICA200 L_inf) so medium rock/soil
// surfaces stay on crisp Mip0/Mip1 while > 512px targets keep -0.25 and static
// alpha-test cutouts stay strictly at 0.
inline constexpr int8_t kScaleForceStaticMediumWorldLodBiasQuarters = -2;
// Neutral sampler LOD bias (0.00 = 0 quarters) for multi-mip alpha-tested
// cutout textures so pure trilinear mip selection avoids binary cutout shimmer.
inline constexpr int8_t kScaleForceStaticWorldAlphaTestLodBiasQuarters = 0;

enum class ScaleForceMipSource : uint8_t {
    DownsamplePrevMip,
    CopyNativeSourceMip,
};

struct ScaleForceStaticMipStep {
    ScaleForceMipSource Source = ScaleForceMipSource::DownsamplePrevMip;
    uint32_t SourceMipLevel = 0U;
    uint32_t Width = 0U;
    uint32_t Height = 0U;
};

// Plans one mip-generation step for a static ScaleForce texture:
// - Mip 1 always linearly downsamples from the 4x EASU Mip 0.
// - For 4x ScaleForce targets, Mip 2 copies 1:1 from native source Mip 0 and
//   Mip 3+ copies 1:1 from native source Mip (dstLevel - 2) whenever that
//   native level exists with exact matching dimensions (avoiding cascaded 2x2
//   box-blur over 4x upscaled output); otherwise falls back to linear 2x2
//   downsampling from dstLevel - 1.
[[nodiscard]] constexpr ScaleForceStaticMipStep PlanScaleForceStaticMipStep(
    uint32_t dstLevel, uint32_t srcWidth, uint32_t srcHeight, uint32_t srcMipLevels,
    uint32_t dstWidth, uint32_t dstHeight, bool hasSourceImage) noexcept {
    const uint32_t curW = dstLevel < 32U ? std::max<uint32_t>(1U, dstWidth >> dstLevel) : 1U;
    const uint32_t curH = dstLevel < 32U ? std::max<uint32_t>(1U, dstHeight >> dstLevel) : 1U;
    ScaleForceStaticMipStep step{};
    step.Width = curW;
    step.Height = curH;
    const bool is4x =
        srcWidth > 0U && srcHeight > 0U && dstWidth == srcWidth * 4U && dstHeight == srcHeight * 4U;
    if (hasSourceImage && is4x && dstLevel >= 2U) {
        const uint32_t srcLevel = dstLevel - 2U;
        if (srcLevel < srcMipLevels) {
            const uint32_t srcMipW = srcLevel < 32U ? std::max<uint32_t>(1U, srcWidth >> srcLevel) : 1U;
            const uint32_t srcMipH = srcLevel < 32U ? std::max<uint32_t>(1U, srcHeight >> srcLevel) : 1U;
            if (srcMipW == curW && srcMipH == curH) {
                step.Source = ScaleForceMipSource::CopyNativeSourceMip;
                step.SourceMipLevel = srcLevel;
                return step;
            }
        }
    }
    step.Source = ScaleForceMipSource::DownsamplePrevMip;
    step.SourceMipLevel = dstLevel > 0U ? dstLevel - 1U : 0U;
    return step;
}

// Output sampler for a 2x/4x ScaleForce RGBA8 target: preserves the source
// texture's wrap modes and border color while enabling smooth bilinear
// filtering (and linear mipmap filtering across Mip0..N-1 when mipLevels > 1)
// for non-integer 720p/1080p presentation.
[[nodiscard]] constexpr PicaSamplerKey MakeScaleForceOutputSamplerKey(
    const Renderer3ds::PicaTextureView& texture, uint32_t dstWidth, uint32_t dstHeight,
    uint32_t mipLevels = 1U, bool dynamicAtlasLodBias = true, bool alphaTestCutout = false,
    const PicaSamplerPolicy& policy = {}, PicaAnisoClass anisoClass = PicaAnisoClass::Primary) noexcept {
    PicaSamplerKey key = MakePicaReplacementSamplerKey(
        texture, dstWidth, dstHeight, mipLevels, policy, anisoClass, alphaTestCutout, /*uiTexture=*/false);
    if (mipLevels > 1U) {
        const bool mediumStaticOpaque =
            dstWidth <= kPicaMediumWorldMipLodBiasMaxDim && dstHeight <= kPicaMediumWorldMipLodBiasMaxDim;
        key.DrsLodBiasQuarters =
            dynamicAtlasLodBias
                ? kScaleForceDynamicAtlasLodBiasQuarters
                : (alphaTestCutout
                       ? kScaleForceStaticWorldAlphaTestLodBiasQuarters
                       : (mediumStaticOpaque ? kScaleForceStaticMediumWorldLodBiasQuarters
                                             : kScaleForceStaticWorldLodBiasQuarters));
    }
    return key;
}

// Routes unreplaced static 3D world textures (<= 512px, non-dynamic,
// non-2D-artwork) through the smooth edge-directed ScaleForce shader variant
// so close-up world surfaces stay smooth without hard-edged xBRZ square mosaics
// while keeping static-world budget and cache keys distinct from Smooth2dArtwork.
[[nodiscard]] constexpr bool ShouldUseSmoothWorldScaleForce(
    bool useDynamicPool, bool smooth2dArtwork, bool isReplacement, bool is2dUi) noexcept {
    return !useDynamicPool && !smooth2dArtwork && !isReplacement && !is2dUi;
}

// Resolves the next PackPending state when a texture-pack replacement is Ready
// and UploadReplacement returned either a live handle or 0U. Temporary budget /
// strip-upload deferral keeps PackPending armed for a subsequent frame; a hard
// upload failure clears PackPending so ScaleForce is unblocked and the failing
// upload is not retried every frame.
[[nodiscard]] constexpr bool ResolvePicaPackPendingAfterReadyUpload(
    bool uploadSucceeded, bool uploadDeferred) noexcept {
    return !uploadSucceeded && uploadDeferred;
}

// Uniform block matching tools/sm3dl/deko3d_scanout/scanout_xbrz_freescale_fsh.glsl.
struct PicaScaleForcePassParams {
    float SrcWidth = 1.0F;
    float SrcHeight = 1.0F;
    float InvSrcWidth = 1.0F;
    float InvSrcHeight = 1.0F;
    float DstWidth = 1.0F;
    float DstHeight = 1.0F;
    float Scale = 1.0F;
    float FlipY = 0.0F;
};
static_assert(sizeof(PicaScaleForcePassParams) == 32U);

[[nodiscard]] constexpr PicaScaleForcePassParams BuildPicaScaleForcePassParams(uint32_t srcWidth, uint32_t srcHeight,
                                                                               uint32_t dstWidth, uint32_t dstHeight,
                                                                               bool flipY) noexcept {
    const float sw = srcWidth > 0U ? static_cast<float>(srcWidth) : 1.0F;
    const float sh = srcHeight > 0U ? static_cast<float>(srcHeight) : 1.0F;
    const float dw = dstWidth > 0U ? static_cast<float>(dstWidth) : sw;
    const float dh = dstHeight > 0U ? static_cast<float>(dstHeight) : sh;
    const float scale = dw / sw;
    return {sw, sh, 1.0F / sw, 1.0F / sh, dw, dh, scale, flipY ? 1.0F : 0.0F};
}

// Cache key for static (<= 512x512) GPU 2x/4x ScaleForce targets. Distinguishes
// unreplaced native textures (PackSourceId == 0) from 1.0x pack replacements
// (PackSourceId != 0), Repeat/Mirror wrap variants, scale factor, 2D artwork
// smooth mode, and unreplaced static world smooth mode vs 3D xBRZ Freescale.
struct PicaScaleForceStaticKey {
    uint64_t ContentHash = 0U;
    uint64_t PackSourceId = 0U;
    uint16_t Width = 0U;
    uint16_t Height = 0U;
    uint8_t Format = 0U;
    uint8_t WrapFlags = 0U;
    uint8_t ScaleFactor = 4U;
    bool Smooth2dArtwork = false;
    bool SmoothWorld = false;

    constexpr bool operator==(const PicaScaleForceStaticKey&) const noexcept = default;
};

struct PicaScaleForceStaticKeyHash {
    size_t operator()(const PicaScaleForceStaticKey& key) const noexcept {
        uint64_t value = key.ContentHash;
        const auto mix = [&](uint64_t part) noexcept {
            value ^= part + 0x9E3779B97F4A7C15ULL + (value << 6U) + (value >> 2U);
        };
        mix(key.PackSourceId);
        mix((static_cast<uint64_t>(key.Width) << 40U) | (static_cast<uint64_t>(key.Height) << 24U) |
            (static_cast<uint64_t>(key.Format) << 16U) | (static_cast<uint64_t>(key.WrapFlags) << 8U) |
            static_cast<uint64_t>(key.ScaleFactor & 0x3FU) | (key.Smooth2dArtwork ? 0x80ULL : 0ULL) |
            (key.SmoothWorld ? 0x40ULL : 0ULL));
        return static_cast<size_t>(value ^ (value >> 32U));
    }
};

// Reusable slot key for large (> 512 px, e.g. 1024x1024) and high-churn dynamic
// VRAM atlases so repeated animation-strip mutations reuse the exact same GPU
// RGBA8 render target in place with zero memory churn.
struct PicaScaleForceDynamicKey {
    uint32_t PhysicalAddress = 0U;
    uint16_t Width = 0U;
    uint16_t Height = 0U;
    uint8_t NativeFormat = 0U;

    constexpr bool operator==(const PicaScaleForceDynamicKey&) const noexcept = default;
};

struct PicaScaleForceDynamicSlotMeta {
    PicaScaleForceDynamicKey Key{};
    uint64_t LastContentHash = 0U;
    uint64_t LastPackSourceId = 0U;
    uint8_t LastWrapFlags = 0U;
    uint64_t LastUsedFrame = 0U;
    uint32_t DstWidth = 0U;
    uint32_t DstHeight = 0U;
    uint8_t MipLevels = 1U;
    uint64_t Bytes = 0U;
    bool Allocated = false;
    bool Rendered = false;
};

enum class PicaScaleForceSlotAction : uint8_t {
    HitClean = 0,     // Exact content already rendered in this slot (0 GPU passes).
    ReuseInPlace = 1, // Reuses existing GPU DkImage of identical 2x extent (0 allocs).
    AllocateNew = 2,  // Caller allocates a new GPU DkImage (retiring previous if ReplacesExisting).
    Unavailable = 3,  // Budget/slots busy this frame; caller falls back to native/1x.
};

struct PicaScaleForceSlotDecision {
    size_t SlotIndex = kPicaScaleForceDynamicMaxSlots;
    PicaScaleForceSlotAction Action = PicaScaleForceSlotAction::Unavailable;
    bool ReplacesExistingAllocation = false;
};

// Minimum completed host frames before a dynamic ScaleForce slot may be taken
// over by a different atlas or evicted/replaced (matches Device::kFramesInFlight
// so in-flight Frame N-1 Subch-0 TEX reads can never race slot reuse or free).
inline constexpr uint64_t kPicaScaleForceDynamicIdleFrames = 2U;

// Pure fixed-capacity dynamic ScaleForce slot pool planner (host-unit-tested).
// Guarantees zero per-mutation DkMemBlock churn for animated 1024x1024 atlases
// and reuses same-size idle slots across level transitions.
class PicaScaleForceDynamicSlotPool {
  public:
    [[nodiscard]] static constexpr bool IsSlotIdleForReuse(uint64_t lastUsedFrame, uint64_t currentFrame) noexcept {
        return currentFrame >= kPicaScaleForceDynamicIdleFrames &&
               lastUsedFrame <= currentFrame - kPicaScaleForceDynamicIdleFrames;
    }

    explicit constexpr PicaScaleForceDynamicSlotPool(
        uint64_t budgetBytes = kPicaScaleForceDynamicBudgetBytes) noexcept
        : mBudgetBytes(budgetBytes) {}

    constexpr void Reset() noexcept {
        mSlots.fill({});
        mTotalBytes = 0U;
        mAllocatedSlots = 0U;
    }

    [[nodiscard]] constexpr uint64_t BudgetBytes() const noexcept { return mBudgetBytes; }
    [[nodiscard]] constexpr uint64_t TotalBytes() const noexcept { return mTotalBytes; }
    [[nodiscard]] constexpr size_t AllocatedSlots() const noexcept { return mAllocatedSlots; }
    [[nodiscard]] constexpr const PicaScaleForceDynamicSlotMeta& Slot(size_t index) const noexcept {
        return mSlots[index];
    }

    [[nodiscard]] constexpr PicaScaleForceSlotDecision Acquire(const PicaScaleForceDynamicKey& key,
                                                               uint64_t contentHash, uint64_t packSourceId,
                                                               uint8_t wrapFlags, uint64_t frame, uint32_t dstW,
                                                               uint32_t dstH, uint64_t requiredBytes,
                                                               uint8_t mipLevels = 1U) noexcept {
        const uint8_t safeMips = mipLevels > 0U ? mipLevels : 1U;
        // 1) Exact (PhysicalAddress, Width, Height, NativeFormat, DstWidth, DstHeight, MipLevels) hit:
        //    reuse slot in place across repeated dynamic mutations with zero allocations.
        for (size_t i = 0U; i < kPicaScaleForceDynamicMaxSlots; ++i) {
            PicaScaleForceDynamicSlotMeta& slot = mSlots[i];
            if (!slot.Allocated || !(slot.Key == key) || slot.DstWidth != dstW || slot.DstHeight != dstH ||
                slot.MipLevels != safeMips) {
                continue;
            }
            slot.LastUsedFrame = frame;
            if (slot.Rendered && slot.LastContentHash == contentHash && slot.LastPackSourceId == packSourceId &&
                slot.LastWrapFlags == wrapFlags) {
                return {i, PicaScaleForceSlotAction::HitClean, false};
            }
            slot.LastContentHash = contentHash;
            slot.LastPackSourceId = packSourceId;
            slot.LastWrapFlags = wrapFlags;
            slot.Rendered = true;
            return {i, PicaScaleForceSlotAction::ReuseInPlace, false};
        }
        // 2) Reuse an idle allocated slot with matching output dimensions and mip count (e.g. a
        //    new level's 1024x1024 tileset loaded at a new guest address).
        size_t bestSameDim = kPicaScaleForceDynamicMaxSlots;
        uint64_t oldestSameDimFrame = ~0ULL;
        for (size_t i = 0U; i < kPicaScaleForceDynamicMaxSlots; ++i) {
            const PicaScaleForceDynamicSlotMeta& slot = mSlots[i];
            if (slot.Allocated && slot.DstWidth == dstW && slot.DstHeight == dstH && slot.MipLevels == safeMips &&
                IsSlotIdleForReuse(slot.LastUsedFrame, frame) && slot.LastUsedFrame < oldestSameDimFrame) {
                oldestSameDimFrame = slot.LastUsedFrame;
                bestSameDim = i;
            }
        }
        if (bestSameDim < kPicaScaleForceDynamicMaxSlots) {
            PicaScaleForceDynamicSlotMeta& slot = mSlots[bestSameDim];
            slot.Key = key;
            slot.LastContentHash = contentHash;
            slot.LastPackSourceId = packSourceId;
            slot.LastWrapFlags = wrapFlags;
            slot.LastUsedFrame = frame;
            slot.Rendered = true;
            return {bestSameDim, PicaScaleForceSlotAction::ReuseInPlace, false};
        }
        // 3) Allocate into an empty slot when within the dynamic byte budget.
        size_t freeIdx = kPicaScaleForceDynamicMaxSlots;
        for (size_t i = 0U; i < kPicaScaleForceDynamicMaxSlots; ++i) {
            if (!mSlots[i].Allocated) {
                freeIdx = i;
                break;
            }
        }
        if (freeIdx < kPicaScaleForceDynamicMaxSlots && requiredBytes <= mBudgetBytes &&
            mTotalBytes <= mBudgetBytes - requiredBytes) {
            return {freeIdx, PicaScaleForceSlotAction::AllocateNew, false};
        }
        // 4) Replace the oldest idle slot whose freed storage makes room.
        size_t lruIdx = kPicaScaleForceDynamicMaxSlots;
        uint64_t oldestFrame = ~0ULL;
        for (size_t i = 0U; i < kPicaScaleForceDynamicMaxSlots; ++i) {
            const PicaScaleForceDynamicSlotMeta& slot = mSlots[i];
            if (!slot.Allocated || !IsSlotIdleForReuse(slot.LastUsedFrame, frame)) {
                continue;
            }
            const uint64_t afterFree = mTotalBytes >= slot.Bytes ? (mTotalBytes - slot.Bytes) : 0U;
            if (requiredBytes <= mBudgetBytes && afterFree <= mBudgetBytes - requiredBytes &&
                slot.LastUsedFrame < oldestFrame) {
                oldestFrame = slot.LastUsedFrame;
                lruIdx = i;
            }
        }
        if (lruIdx < kPicaScaleForceDynamicMaxSlots) {
            return {lruIdx, PicaScaleForceSlotAction::AllocateNew, true};
        }
        return {};
    }

    constexpr void CommitAllocation(size_t slotIndex, const PicaScaleForceDynamicKey& key, uint64_t contentHash,
                                    uint64_t packSourceId, uint8_t wrapFlags, uint64_t frame, uint32_t dstWidth,
                                    uint32_t dstHeight, uint64_t actualBytes, uint8_t mipLevels = 1U) noexcept {
        if (slotIndex >= kPicaScaleForceDynamicMaxSlots) {
            return;
        }
        PicaScaleForceDynamicSlotMeta& slot = mSlots[slotIndex];
        if (slot.Allocated) {
            mTotalBytes -= std::min(mTotalBytes, slot.Bytes);
        } else {
            ++mAllocatedSlots;
        }
        slot.Key = key;
        slot.LastContentHash = contentHash;
        slot.LastPackSourceId = packSourceId;
        slot.LastWrapFlags = wrapFlags;
        slot.LastUsedFrame = frame;
        slot.DstWidth = dstWidth;
        slot.DstHeight = dstHeight;
        slot.MipLevels = mipLevels > 0U ? mipLevels : 1U;
        slot.Bytes = actualBytes;
        slot.Allocated = true;
        slot.Rendered = true;
        mTotalBytes += actualBytes;
    }

    constexpr void ReleaseSlot(size_t slotIndex) noexcept {
        if (slotIndex >= kPicaScaleForceDynamicMaxSlots || !mSlots[slotIndex].Allocated) {
            return;
        }
        mTotalBytes -= std::min(mTotalBytes, mSlots[slotIndex].Bytes);
        if (mAllocatedSlots != 0U) {
            --mAllocatedSlots;
        }
        mSlots[slotIndex] = {};
    }

    [[nodiscard]] constexpr size_t FindEvictableIdleSlot(uint64_t frame) const noexcept {
        size_t best = kPicaScaleForceDynamicMaxSlots;
        uint64_t oldest = ~0ULL;
        for (size_t i = 0U; i < kPicaScaleForceDynamicMaxSlots; ++i) {
            if (mSlots[i].Allocated && IsSlotIdleForReuse(mSlots[i].LastUsedFrame, frame) &&
                mSlots[i].LastUsedFrame < oldest) {
                oldest = mSlots[i].LastUsedFrame;
                best = i;
            }
        }
        return best;
    }

    constexpr void InvalidateSlotContent(size_t slotIndex) noexcept {
        if (slotIndex < kPicaScaleForceDynamicMaxSlots && mSlots[slotIndex].Allocated) {
            mSlots[slotIndex].Rendered = false;
            mSlots[slotIndex].LastContentHash = 0U;
        }
    }

    constexpr void TouchSlot(size_t slotIndex, uint64_t frame) noexcept {
        if (slotIndex < kPicaScaleForceDynamicMaxSlots && mSlots[slotIndex].Allocated) {
            mSlots[slotIndex].LastUsedFrame = frame;
        }
    }

    [[nodiscard]] constexpr uint64_t* MutableLastUsedFrame(size_t slotIndex) noexcept {
        return slotIndex < kPicaScaleForceDynamicMaxSlots ? &mSlots[slotIndex].LastUsedFrame : nullptr;
    }

  private:
    uint64_t mBudgetBytes = kPicaScaleForceDynamicBudgetBytes;
    uint64_t mTotalBytes = 0U;
    size_t mAllocatedSlots = 0U;
    std::array<PicaScaleForceDynamicSlotMeta, kPicaScaleForceDynamicMaxSlots> mSlots{};
};

// Per-frame GPU ScaleForce xBRZ pass and output-pixel budget plus horizontal
// band-slicing for large (> budget) static/dynamic textures so texture bursts
// and 2048x2048+ upscales stay within ~2.5-3.5 ms GPU headroom per live frame
// (both 1080p 2x MSAA docked and 720p 2x MSAA handheld) instead of spiking
// 30-312 ms during area/stage transitions.
inline constexpr uint32_t kPicaScaleForceMaxPassesHandheld = 4U;
inline constexpr uint32_t kPicaScaleForceMaxPassesDocked = 6U;
inline constexpr uint32_t kPicaScaleForceMaxPassesBlackout = 8U;
inline constexpr uint64_t kPicaScaleForceMaxPixelsHandheld = 256ULL * 1024ULL;
inline constexpr uint64_t kPicaScaleForceMaxPixelsDocked = 384ULL * 1024ULL;
inline constexpr uint64_t kPicaScaleForceMaxPixelsBlackoutHandheld = 256ULL * 1024ULL;
inline constexpr uint64_t kPicaScaleForceMaxPixelsBlackoutDocked = 512ULL * 1024ULL;
// Tight visible-gameplay cap for new static 3D world ScaleForce textures so
// level-start bursts stream smoothly (~1-1.5 ms GPU/frame max) without 18-23 ms
// hitches (1 pass / 128 Kpx on visible handheld, 2 passes / 256 Kpx on docked),
// while hidden transitions keep full blackout speed and dynamic-atlas dirty
// updates + smooth 2D artwork panels keep full per-frame responsiveness.
inline constexpr uint32_t kPicaScaleForceVisibleStaticMaxPassesHandheld = 1U;
inline constexpr uint64_t kPicaScaleForceVisibleStaticMaxPixelsHandheld = 128ULL * 1024ULL;
inline constexpr uint32_t kPicaScaleForceVisibleStaticMaxPasses = 2U;
inline constexpr uint64_t kPicaScaleForceVisibleStaticMaxPixels = 256ULL * 1024ULL;
// Reserved single-pass static-world allowance admitted alongside an active
// progressive dynamic-atlas seed/band refresh so small 1x world/cloud textures
// (e.g. 128x32 -> 512x128 or 128x64 -> 512x256 + mips <= 192 Kpx) upscale
// immediately instead of starving for the entire multi-frame atlas refresh.
inline constexpr uint32_t kPicaScaleForceReservedStaticMaxPasses = 1U;
inline constexpr uint64_t kPicaScaleForceReservedStaticMaxPixels = 192ULL * 1024ULL;
inline constexpr uint32_t kPicaScaleForceMaxBands = 64U;
// Small per-frame animated tile mutations (e.g. a few spinning coins <= 64 Kpx)
// may piggyback one progressive atlas band on an otherwise untouched frame so
// active animated atlases never starve progressive completion on handheld.
inline constexpr uint64_t kPicaScaleForceProgressiveDirtyPiggybackMaxPixels = 64ULL * 1024ULL;

// GPU-busy adaptive pacing for live visible frames (opaque blackout curtains
// always retain full blackout throughput):
// - < 6.5 ms: full default budget (menus, boot, light 2D scenes unchanged).
// - [6.5 .. 9.5 ms): cap to 1 pass and 64 Kpx handheld (192 Kpx general /
//   128 Kpx static docked) so 7-9 ms 60 Hz gameplay courses stay <= ~1.5 ms
//   ScaleForce per frame without 6 ms bursts or EWMA sawtooth oscillation.
// - [9.5 .. 12.5 ms): cap to 1 pass and 48 Kpx handheld (128 Kpx general /
//   96 Kpx static docked) so ~10 ms scenes stay <= ~1.1 ms ScaleForce.
// - >= 12.5 ms: cap to 1 small pass (32 Kpx handheld, 96 Kpx general /
//   64 Kpx static docked) so heavy scenes stay under the 16.67 ms refresh budget.
// - >= 14.5 ms after an active ScaleForce frame: insert 1 zero-pass cooldown
//   frame so the GPU queue drains completely while guaranteeing forward
//   progress every <= 2 frames.
inline constexpr uint64_t kPicaScaleForceModerateBusyNs = 6'500'000ULL;
inline constexpr uint64_t kPicaScaleForceHighBusyNs = 9'500'000ULL;
inline constexpr uint64_t kPicaScaleForceHeavyBusyNs = 12'500'000ULL;
inline constexpr uint64_t kPicaScaleForceCooldownBusyNs = 14'500'000ULL;
inline constexpr uint64_t kPicaScaleForceModerateMaxPixelsHandheld = 64ULL * 1024ULL;
inline constexpr uint64_t kPicaScaleForceModerateMaxPixelsDocked = 192ULL * 1024ULL;
inline constexpr uint64_t kPicaScaleForceModerateStaticPixelsHandheld = 64ULL * 1024ULL;
inline constexpr uint64_t kPicaScaleForceModerateStaticPixelsDocked = 128ULL * 1024ULL;
inline constexpr uint64_t kPicaScaleForceHighMaxPixelsHandheld = 48ULL * 1024ULL;
inline constexpr uint64_t kPicaScaleForceHighMaxPixelsDocked = 128ULL * 1024ULL;
inline constexpr uint64_t kPicaScaleForceHighStaticPixelsHandheld = 48ULL * 1024ULL;
inline constexpr uint64_t kPicaScaleForceHighStaticPixelsDocked = 96ULL * 1024ULL;
inline constexpr uint64_t kPicaScaleForceHeavyMaxPixelsHandheld = 32ULL * 1024ULL;
inline constexpr uint64_t kPicaScaleForceHeavyMaxPixelsDocked = 96ULL * 1024ULL;
inline constexpr uint64_t kPicaScaleForceHeavyStaticPixelsHandheld = 32ULL * 1024ULL;
inline constexpr uint64_t kPicaScaleForceHeavyStaticPixelsDocked = 64ULL * 1024ULL;

// Fast-rise, gentle-decay EWMA of recent per-frame GPU busy time (ns).
// Ignores zero samples and > 2-refresh cold/load outliers.
[[nodiscard]] constexpr uint64_t UpdateRecentGpuBusyNs(uint64_t currentNs,
                                                       uint64_t sampleBusyNs) noexcept {
    if (sampleBusyNs == 0U || sampleBusyNs > kEarlySubmitAdaptiveMaxSampleBusyNs) {
        return currentNs;
    }
    if (currentNs == 0U) {
        return sampleBusyNs;
    }
    if (sampleBusyNs > currentNs) {
        return (currentNs + sampleBusyNs) / 2U;
    }
    return (currentNs * 3U + sampleBusyNs) / 4U;
}

struct ScaleForceFrameBudgetPlan {
    uint32_t MaxPasses = kPicaScaleForceMaxPassesHandheld;
    uint64_t MaxPixels = kPicaScaleForceMaxPixelsHandheld;
    uint32_t MaxStaticWorldPasses = kPicaScaleForceVisibleStaticMaxPassesHandheld;
    uint64_t MaxStaticWorldPixels = kPicaScaleForceVisibleStaticMaxPixelsHandheld;
    bool PausedForCooldown = false;
    [[nodiscard]] constexpr bool operator==(const ScaleForceFrameBudgetPlan&) const noexcept = default;
};

// True only when the display is genuinely hidden behind a solid opaque
// blackout or active transition curtain drain -- never from a generic
// SceneTransitionUploadBoost() hint alone, so visible 3D gameplay cannot
// bypass GPU-busy ScaleForce pacing/cooldown or double progressive band sizes.
[[nodiscard]] constexpr bool ShouldUseScaleForceBlackoutBudget(
    bool opaqueBlackoutActive, bool transitionCurtainDrainActive) noexcept {
    return opaqueBlackoutActive || transitionCurtainDrainActive;
}

[[nodiscard]] constexpr ScaleForceFrameBudgetPlan PlanScaleForceFrameBudget(
    bool docked, bool opaqueBlackout, uint64_t recentGpuBusyNs = 0U,
    bool prevFrameUsedScaleForce = false) noexcept {
    ScaleForceFrameBudgetPlan plan{};
    if (opaqueBlackout) {
        plan.MaxPasses = kPicaScaleForceMaxPassesBlackout;
        plan.MaxPixels = docked ? kPicaScaleForceMaxPixelsBlackoutDocked
                                : kPicaScaleForceMaxPixelsBlackoutHandheld;
        plan.MaxStaticWorldPasses = plan.MaxPasses;
        plan.MaxStaticWorldPixels = plan.MaxPixels;
        return plan;
    }
    if (recentGpuBusyNs >= kPicaScaleForceHeavyBusyNs) {
        const bool pause = prevFrameUsedScaleForce && recentGpuBusyNs >= kPicaScaleForceCooldownBusyNs;
        plan.MaxPasses = pause ? 0U : 1U;
        plan.MaxPixels = docked ? kPicaScaleForceHeavyMaxPixelsDocked
                                : kPicaScaleForceHeavyMaxPixelsHandheld;
        plan.MaxStaticWorldPasses = pause ? 0U : 1U;
        plan.MaxStaticWorldPixels = std::min(
            plan.MaxPixels,
            docked ? kPicaScaleForceHeavyStaticPixelsDocked
                   : kPicaScaleForceHeavyStaticPixelsHandheld);
        plan.PausedForCooldown = pause;
        return plan;
    }
    if (recentGpuBusyNs >= kPicaScaleForceHighBusyNs) {
        plan.MaxPasses = 1U;
        plan.MaxPixels = docked ? kPicaScaleForceHighMaxPixelsDocked
                                : kPicaScaleForceHighMaxPixelsHandheld;
        plan.MaxStaticWorldPasses = 1U;
        plan.MaxStaticWorldPixels = std::min(
            plan.MaxPixels,
            docked ? kPicaScaleForceHighStaticPixelsDocked
                   : kPicaScaleForceHighStaticPixelsHandheld);
        return plan;
    }
    if (recentGpuBusyNs >= kPicaScaleForceModerateBusyNs) {
        plan.MaxPasses = 1U;
        plan.MaxPixels = docked ? kPicaScaleForceModerateMaxPixelsDocked
                                : kPicaScaleForceModerateMaxPixelsHandheld;
        plan.MaxStaticWorldPasses = 1U;
        plan.MaxStaticWorldPixels = std::min(
            plan.MaxPixels,
            docked ? kPicaScaleForceModerateStaticPixelsDocked
                   : kPicaScaleForceModerateStaticPixelsHandheld);
        return plan;
    }
    plan.MaxPasses = docked ? kPicaScaleForceMaxPassesDocked : kPicaScaleForceMaxPassesHandheld;
    plan.MaxPixels = docked ? kPicaScaleForceMaxPixelsDocked : kPicaScaleForceMaxPixelsHandheld;
    plan.MaxStaticWorldPasses =
        docked ? kPicaScaleForceVisibleStaticMaxPasses : kPicaScaleForceVisibleStaticMaxPassesHandheld;
    plan.MaxStaticWorldPixels = std::min(
        plan.MaxPixels,
        docked ? kPicaScaleForceVisibleStaticMaxPixels : kPicaScaleForceVisibleStaticMaxPixelsHandheld);
    return plan;
}

struct PicaScaleForceBandRect {
    uint32_t X = 0U;
    uint32_t Y = 0U;
    uint32_t W = 0U;
    uint32_t H = 0U;

    [[nodiscard]] constexpr uint64_t Pixels() const noexcept {
        return static_cast<uint64_t>(W) * static_cast<uint64_t>(H);
    }

    constexpr bool operator==(const PicaScaleForceBandRect&) const noexcept = default;
};

[[nodiscard]] constexpr uint32_t ComputePicaScaleForceBandCount(uint32_t dstW, uint32_t dstH,
                                                                uint32_t scaleFactor,
                                                                uint64_t maxPixelsPerFrame) noexcept {
    if (dstW == 0U || dstH == 0U || maxPixelsPerFrame == 0U) {
        return 1U;
    }
    const uint64_t totalPixels = static_cast<uint64_t>(dstW) * static_cast<uint64_t>(dstH);
    if (totalPixels <= maxPixelsPerFrame) {
        return 1U;
    }
    const uint32_t safeScale = scaleFactor > 0U ? scaleFactor : 1U;
    const uint32_t srcRows = dstH / safeScale;
    if (srcRows < 2U) {
        return 1U;
    }
    const uint64_t rawBands = (totalPixels + maxPixelsPerFrame - 1ULL) / maxPixelsPerFrame;
    const uint32_t maxBands = std::min<uint32_t>(kPicaScaleForceMaxBands, srcRows);
    return static_cast<uint32_t>(std::clamp<uint64_t>(rawBands, 2ULL, static_cast<uint64_t>(maxBands)));
}

[[nodiscard]] constexpr PicaScaleForceBandRect ComputePicaScaleForceBandRect(uint32_t dstW, uint32_t dstH,
                                                                             uint32_t scaleFactor,
                                                                             uint32_t bandIndex,
                                                                             uint32_t bandCount) noexcept {
    if (dstW == 0U || dstH == 0U) {
        return {};
    }
    if (bandCount <= 1U) {
        return {0U, 0U, dstW, dstH};
    }
    const uint32_t clampedIdx = std::min(bandIndex, bandCount - 1U);
    const uint32_t safeScale = scaleFactor > 0U ? scaleFactor : 1U;
    const uint32_t srcRows = dstH / safeScale;
    if (srcRows < bandCount) {
        const uint32_t y0 = (dstH * clampedIdx) / bandCount;
        const uint32_t y1 = (clampedIdx + 1U == bandCount) ? dstH : ((dstH * (clampedIdx + 1U)) / bandCount);
        return {0U, y0, dstW, y1 > y0 ? (y1 - y0) : 0U};
    }
    const uint32_t srcY0 = (srcRows * clampedIdx) / bandCount;
    const uint32_t srcY1 = (clampedIdx + 1U == bandCount) ? srcRows : ((srcRows * (clampedIdx + 1U)) / bandCount);
    const uint32_t y0 = srcY0 * safeScale;
    const uint32_t y1 = (clampedIdx + 1U == bandCount) ? dstH : (srcY1 * safeScale);
    return {0U, y0, dstW, y1 > y0 ? (y1 - y0) : 0U};
}

class PicaScaleForceFrameBudget {
  public:
    constexpr void BeginFrame(bool docked, bool opaqueBlackout, uint64_t recentGpuBusyNs = 0U) noexcept {
        const bool prevFrameUsedScaleForce = (mUsedPasses > 0U);
        mHiddenTransition = opaqueBlackout;
        mUsedPasses = 0U;
        mUsedPixels = 0U;
        mUsedStaticWorldPasses = 0U;
        mUsedStaticWorldPixels = 0U;
        mUsedProgressiveDynamicPasses = 0U;
        mUsedProgressiveDynamicPixels = 0U;
        const ScaleForceFrameBudgetPlan plan =
            PlanScaleForceFrameBudget(docked, opaqueBlackout, recentGpuBusyNs, prevFrameUsedScaleForce);
        mMaxPasses = plan.MaxPasses;
        mMaxPixels = plan.MaxPixels;
        mMaxStaticWorldPasses = plan.MaxStaticWorldPasses;
        mMaxStaticWorldPixels = plan.MaxStaticWorldPixels;
        mPausedForCooldown = plan.PausedForCooldown;
    }

    [[nodiscard]] constexpr bool CanConsume(uint64_t pixels) const noexcept {
        if (pixels == 0U) {
            return true;
        }
        if (mUsedPasses >= mMaxPasses) {
            return false;
        }
        if (mUsedPixels + pixels <= mMaxPixels) {
            return true;
        }
        // Guarantee forward progress for a single max-banded strip when nothing
        // has spent GPU ScaleForce budget yet this frame.
        return mUsedPasses == 0U && mUsedPixels == 0U;
    }

    [[nodiscard]] constexpr bool TryConsume(uint64_t pixels) noexcept {
        if (!CanConsume(pixels)) {
            return false;
        }
        if (pixels > 0U) {
            ++mUsedPasses;
            mUsedPixels += pixels;
        }
        return true;
    }

    [[nodiscard]] constexpr bool CanConsumeStaticWorld(uint64_t pixels) const noexcept {
        if (pixels == 0U) {
            return true;
        }
        if (mUsedPasses >= mMaxPasses) {
            return false;
        }
        if (mHiddenTransition) {
            if (CanConsume(pixels)) {
                return true;
            }
        } else {
            if (mUsedStaticWorldPasses >= mMaxStaticWorldPasses) {
                return false;
            }
            if (mUsedPixels + pixels <= mMaxStaticWorldPixels) {
                return true;
            }
            // Guarantee forward progress for a single banded strip or mipmapped
            // static texture when nothing has spent GPU ScaleForce budget yet.
            if (mUsedPasses == 0U && mUsedPixels == 0U) {
                return true;
            }
        }
        // Reserved static-world allowance: when progressive dynamic-atlas work
        // (alone or with a small <= 64 Kpx animated dirty-tile piggyback)
        // already consumed the shared per-frame budget, still admit at most 1
        // small static world pass (<= 192 Kpx) per frame so 1x world textures
        // do not starve while a multi-frame dynamic atlas converges.
        return mUsedProgressiveDynamicPasses > 0U &&
               mUsedPixels >= mUsedProgressiveDynamicPixels &&
               (mUsedPixels - mUsedProgressiveDynamicPixels) <=
                   kPicaScaleForceProgressiveDirtyPiggybackMaxPixels &&
               mUsedStaticWorldPasses < kPicaScaleForceReservedStaticMaxPasses &&
               mUsedStaticWorldPixels == 0U &&
               pixels <= kPicaScaleForceReservedStaticMaxPixels;
    }

    [[nodiscard]] constexpr bool TryConsumeStaticWorld(uint64_t pixels) noexcept {
        if (!CanConsumeStaticWorld(pixels)) {
            return false;
        }
        if (pixels > 0U) {
            RecordStaticWorldPixels(pixels);
        }
        return true;
    }

    constexpr void RecordPixels(uint64_t pixels) noexcept {
        if (pixels > 0U) {
            ++mUsedPasses;
            mUsedPixels += pixels;
        }
    }

    constexpr void RecordStaticWorldPixels(uint64_t pixels) noexcept {
        if (pixels > 0U) {
            ++mUsedPasses;
            ++mUsedStaticWorldPasses;
            mUsedPixels += pixels;
            mUsedStaticWorldPixels += pixels;
        }
    }

    constexpr void RecordProgressiveDynamicPixels(uint64_t pixels) noexcept {
        if (pixels > 0U) {
            ++mUsedPasses;
            ++mUsedProgressiveDynamicPasses;
            mUsedPixels += pixels;
            mUsedProgressiveDynamicPixels += pixels;
        }
    }

    [[nodiscard]] constexpr bool HiddenTransition() const noexcept { return mHiddenTransition; }
    [[nodiscard]] constexpr bool PausedForCooldown() const noexcept { return mPausedForCooldown; }
    [[nodiscard]] constexpr uint32_t MaxPasses() const noexcept { return mMaxPasses; }
    [[nodiscard]] constexpr uint64_t MaxPixels() const noexcept { return mMaxPixels; }
    [[nodiscard]] constexpr uint32_t MaxStaticWorldPasses() const noexcept { return mMaxStaticWorldPasses; }
    [[nodiscard]] constexpr uint64_t MaxStaticWorldPixels() const noexcept { return mMaxStaticWorldPixels; }
    [[nodiscard]] constexpr uint32_t UsedPasses() const noexcept { return mUsedPasses; }
    [[nodiscard]] constexpr uint32_t UsedStaticWorldPasses() const noexcept { return mUsedStaticWorldPasses; }
    [[nodiscard]] constexpr uint64_t UsedStaticWorldPixels() const noexcept { return mUsedStaticWorldPixels; }
    [[nodiscard]] constexpr uint32_t UsedProgressiveDynamicPasses() const noexcept {
        return mUsedProgressiveDynamicPasses;
    }
    [[nodiscard]] constexpr uint64_t UsedProgressiveDynamicPixels() const noexcept {
        return mUsedProgressiveDynamicPixels;
    }
    [[nodiscard]] constexpr uint64_t UsedPixels() const noexcept { return mUsedPixels; }
    [[nodiscard]] constexpr uint64_t RemainingPixels() const noexcept {
        return mMaxPixels > mUsedPixels ? (mMaxPixels - mUsedPixels) : 0U;
    }

  private:
    bool mHiddenTransition = false;
    bool mPausedForCooldown = false;
    uint32_t mMaxPasses = kPicaScaleForceMaxPassesHandheld;
    uint64_t mMaxPixels = kPicaScaleForceMaxPixelsHandheld;
    uint32_t mMaxStaticWorldPasses = kPicaScaleForceVisibleStaticMaxPasses;
    uint64_t mMaxStaticWorldPixels = kPicaScaleForceVisibleStaticMaxPixels;
    uint32_t mUsedPasses = 0U;
    uint32_t mUsedStaticWorldPasses = 0U;
    uint64_t mUsedStaticWorldPixels = 0U;
    uint32_t mUsedProgressiveDynamicPasses = 0U;
    uint64_t mUsedProgressiveDynamicPixels = 0U;
    uint64_t mUsedPixels = 0U;
};

// Exact mip-pyramid pixel cost (sum of Mip 1..mipLevels-1, ~pixels / 3 for
// full pyramids) charged to PicaScaleForceFrameBudget so sudden region bursts
// of mipmapped 4x ScaleForce textures cannot overrun a frame's GPU budget.
[[nodiscard]] constexpr uint64_t ComputePicaScaleForceMipPyramidPixels(
    uint32_t dstW, uint32_t dstH, uint32_t mipLevels) noexcept {
    if (dstW == 0U || dstH == 0U || mipLevels <= 1U) {
        return 0U;
    }
    uint64_t total = 0U;
    uint32_t w = dstW;
    uint32_t h = dstH;
    for (uint32_t lv = 1U; lv < mipLevels; ++lv) {
        w = w > 1U ? (w >> 1U) : 1U;
        h = h > 1U ? (h >> 1U) : 1U;
        total += static_cast<uint64_t>(w) * static_cast<uint64_t>(h);
    }
    return total;
}

// Area-based mip-chain pixel cost for partial/banded dynamic atlas updates.
[[nodiscard]] constexpr uint64_t ComputePicaScaleForceAreaMipPixels(
    uint64_t basePixels, uint32_t mipLevels) noexcept {
    if (basePixels == 0U || mipLevels <= 1U) {
        return 0U;
    }
    uint64_t total = 0U;
    uint64_t levelPixels = basePixels;
    for (uint32_t lv = 1U; lv < mipLevels && levelPixels > 0U; ++lv) {
        levelPixels >>= 2U;
        total += levelPixels;
    }
    return total;
}

// Pure selector for the lean <= 24-GPR fused SMAA 1x + CAS + Grade (unit gamma)
// + Bloom/GI fragment shader (scanout_post_smaa_lean_fsh.glsl) when AO / convex
// shine, Lightroom, depth-attenuated CAS (casfar), non-unit gamma, and debug
// views are all inactive.
[[nodiscard]] constexpr bool CanUseLeanSmaaPostPass(
    bool aoActive, bool lightroomActive, float casFarFade, float gamma,
    bool hasLeanShader, float aoDebug = 0.0F) noexcept {
    return hasLeanShader && !aoActive && !lightroomActive &&
           casFarFade <= 0.0F && gamma == 1.0F && aoDebug == 0.0F;
}

template <typename PostParamsT>
[[nodiscard]] constexpr bool CanUseLeanSmaaPostPass(
    const PostParamsT& params, bool hasLeanShader) noexcept {
    const bool aoActive = params.AoStrength > 0.0F || params.AoShine > 0.0F;
    const bool lightroomActive = params.Lightroom != 0.0F;
    return CanUseLeanSmaaPostPass(aoActive, lightroomActive, params.CasFarFade,
                                  params.Gamma, hasLeanShader, params.AoDebug);
}

// Specialized fused SMAA 1x + 3D post permutations compiled from
// tools/sm3dl/deko3d_scanout/scanout_post_smaa_fsh.glsl (plus the existing
// lean fallback). Every variant is bit-identical to the full shader for the
// uniform subspace it handles while stripping dead branches to maximize GM20B
// SM warp occupancy.
enum class FusedSmaaPostVariant : uint8_t {
    Full = 0U,     // AO / Debug / Far-CAS / Lightroom / Gamma / Dynamic GI
    NoAo = 1U,     // AO=0, Debug=0, FarCas=0 (supports Lightroom, Gamma, Dynamic GI)
    Lean = 2U,     // AO=0, Debug=0, LR=0, FarCas=0, Gamma=1, Dynamic GI
    FastNoGi = 3U, // AO=0, Debug=0, LR=0, FarCas=0, Gamma=1, GI=0
    FastGi1 = 4U,  // AO=0, Debug=0, LR=0, FarCas=0, Gamma=1, GI=1 (additive)
    FastGi2 = 5U,  // AO=0, Debug=0, LR=0, FarCas=0, Gamma=1, GI=2 (Glamayre)
};

struct FusedSmaaPostAvailableShaders {
    bool Full = false;
    bool NoAo = false;
    bool Lean = false;
    bool FastNoGi = false;
    bool FastGi1 = false;
    bool FastGi2 = false;
};

[[nodiscard]] constexpr bool FusedSmaaPostVariantUsesDepthOrAo(
    FusedSmaaPostVariant variant) noexcept {
    return variant == FusedSmaaPostVariant::Full;
}

template <typename PostParamsT>
[[nodiscard]] constexpr FusedSmaaPostVariant SelectFusedSmaaPostVariant(
    const PostParamsT& params, const FusedSmaaPostAvailableShaders& available) noexcept {
    const bool aoActive = params.AoStrength > 0.0F || params.AoShine > 0.0F;
    const bool debugActive = params.AoDebug != 0.0F;
    const bool farCasActive = params.CasFarFade > 0.0F;
    if (aoActive || debugActive || farCasActive) {
        return FusedSmaaPostVariant::Full;
    }
    const bool lightroomActive = params.Lightroom != 0.0F;
    const bool unitGamma = params.Gamma == 1.0F;
    if (!lightroomActive && unitGamma) {
        if (params.GiContrast > 0.0F) {
            if (available.FastGi2) {
                return FusedSmaaPostVariant::FastGi2;
            }
        } else if (params.GiStrength > 0.0F) {
            if (available.FastGi1) {
                return FusedSmaaPostVariant::FastGi1;
            }
        } else if (available.FastNoGi) {
            return FusedSmaaPostVariant::FastNoGi;
        }
        if (available.Lean) {
            return FusedSmaaPostVariant::Lean;
        }
    }
    if (available.NoAo) {
        return FusedSmaaPostVariant::NoAo;
    }
    return FusedSmaaPostVariant::Full;
}

// Computes the maximum base-level (Mip 0) xBRZ destination pixels that a
// dynamic dirty-tile atlas may spend on the current frame without blowing the
// per-frame GPU budget. Overflow dirty rects are updated immediately via fast
// 2D linear blit from DynamicSource (zero stale animation frames) and upgraded
// to crisp xBRZ on subsequent calm frame(s).
[[nodiscard]] constexpr uint64_t ComputeDynamicDirtyXbrzBudgetPixels(
    const PicaScaleForceFrameBudget& budget, uint32_t mipLevels) noexcept {
    if (budget.HiddenTransition()) {
        return ~uint64_t{0};
    }
    if (budget.MaxPasses() == 0U || budget.UsedPasses() >= budget.MaxPasses()) {
        return 0U;
    }
    const uint64_t rem = budget.RemainingPixels();
    if (rem == 0U) {
        return 0U;
    }
    if (mipLevels > 1U) {
        // Reserve 5/16 of the remaining pixel budget for Mip 1 + Mip 2 blits
        // (1 + 1/4 + 1/16 = 21/16) so base xBRZ + mip generation stay inside rem.
        return (rem * 16ULL) / 21ULL;
    }
    return rem;
}

// Computes the per-frame destination pixel cap handed to
// ProgressiveAtlasRefreshState::AdvanceBand / NextBandDstPixels so wide dynamic
// atlases (e.g. 4096x32 = 128 Kpx rows) sub-slice horizontally inside the live
// GPU-paced budget instead of dumping 128-192 Kpx in one frame. Returns 0 when
// full-width bands are allowed (blackout or unpaced light scenes).
[[nodiscard]] constexpr uint64_t ComputeProgressiveBandMaxPixelsForFrame(
    const PicaScaleForceFrameBudget& budget, uint64_t dirtyPixels, uint32_t mipLevels) noexcept {
    if (budget.HiddenTransition() || budget.MaxPasses() > 1U) {
        return 0U;
    }
    if (budget.MaxPasses() == 0U || budget.UsedPasses() >= budget.MaxPasses()) {
        return 0U;
    }
    const uint64_t rem = budget.RemainingPixels();
    if (dirtyPixels >= rem) {
        return 0U;
    }
    const uint64_t avail = rem - dirtyPixels;
    return mipLevels > 1U ? ((avail * 16ULL) / 21ULL) : avail;
}

// Pure gate deciding whether a progressive dynamic-atlas band (bandPixels) may
// run on the current frame alongside `dirtyPixels` (0 for no-op frames, >0 for
// incremental dirty-tile frames) without stacking multiple atlases/bursts or
// starving animated atlases that mutate a few tiles every frame.
[[nodiscard]] constexpr bool CanAdvanceProgressiveScaleForceBand(
    const PicaScaleForceFrameBudget& budget, uint64_t dirtyPixels, uint64_t bandPixels) noexcept {
    if (bandPixels == 0U) {
        return false;
    }
    if (budget.UsedPasses() >= budget.MaxPasses()) {
        return false;
    }
    if (dirtyPixels == 0U) {
        return budget.CanConsume(bandPixels);
    }
    if (dirtyPixels + bandPixels <= budget.RemainingPixels()) {
        return true;
    }
    // On GPU-paced frames (MaxPasses == 1, recent busy >= 9.0 ms), never bypass
    // RemainingPixels() to piggyback an oversized band onto dirty tiles.
    if (budget.MaxPasses() <= 1U) {
        return false;
    }
    return budget.UsedPasses() == 0U && budget.UsedPixels() == 0U &&
           dirtyPixels <= kPicaScaleForceProgressiveDirtyPiggybackMaxPixels;
}

// Mathematically conservative proof that texture unit `unit` has exact 0.0
// weight in the PICA TEV combiner for every fragment (scoped strictly to unit
// 1, e.g. stereoscopic depth-of-field second-unit textures when the blend
// factor selects 100% unit 0). Returns true only when stage 0 eliminates Tex1
// via Combine::Interpolate (op 4) using a constant alpha / one-minus-alpha
// factor equal to exact 1.0 or 0.0, the other stage-0 channel either also
// eliminates Tex1 or does not reference it, and stages 1..5 never reference
// Tex1 in any active RGB or alpha source.
[[nodiscard]] constexpr bool IsPicaTevTextureUnitProvablyZeroWeight(
    const std::array<std::array<uint32_t, 4>, 6>& tevStages,
    const std::array<std::array<float, 4>, 6>& tevConstants,
    uint32_t unit) noexcept {
    if (unit != 1U) {
        return false;
    }
    constexpr uint32_t kTex1Source = 4U;
    constexpr uint32_t kConstantSource = 14U;
    constexpr uint32_t kPreviousSource = 15U;
    constexpr uint32_t kCombineInterpolate = 4U;
    constexpr uint32_t kCombineDot3Rgba = 7U;

    const auto isFiniteExact = [](float v, float expected) noexcept -> bool {
        if (!std::is_constant_evaluated()) {
            if (!std::isfinite(v)) {
                return false;
            }
        } else if (!(v == v) || !((v - v) == 0.0F)) {
            return false;
        }
        return v == expected;
    };
    const auto activeInputsForOp = [](uint32_t op, bool isAlpha) noexcept -> uint32_t {
        if (op > 9U) {
            return 0U;
        }
        if (isAlpha && (op == 6U || op == 7U)) {
            return 0U;
        }
        if (op == 0U) {
            return 1U;
        }
        if (op == 4U || op == 8U || op == 9U) {
            return 3U;
        }
        return 2U;
    };
    const auto resolveSrc = [](uint32_t srcWord, size_t stage, bool isAlpha, uint32_t input) noexcept -> uint32_t {
        const uint32_t baseShift = isAlpha ? 16U : 0U;
        uint32_t src = (srcWord >> (baseShift + input * 4U)) & 0xFU;
        // Native stage-0 PREVIOUS aliases source C for inputs A and B.
        if (stage == 0U && input < 2U && src == kPreviousSource) {
            src = (srcWord >> (baseShift + 8U)) & 0xFU;
        }
        return src;
    };

    enum class Stage0ChannelStatus : uint8_t {
        ReferencedNonZero = 0U,
        NotReferenced = 1U,
        EliminatedByInterpolate = 2U,
    };

    const auto classifyStage0Channel = [&](bool isAlpha) noexcept -> Stage0ChannelStatus {
        const auto& words = tevStages[0];
        const uint32_t colorOp = words[2] & 0xFU;
        if (isAlpha && colorOp == kCombineDot3Rgba) {
            return Stage0ChannelStatus::NotReferenced;
        }
        const uint32_t op = isAlpha ? ((words[2] >> 16U) & 0xFU) : colorOp;
        const uint32_t inputs = activeInputsForOp(op, isAlpha);
        if (inputs == 0U) {
            return Stage0ChannelStatus::ReferencedNonZero;
        }
        std::array<uint32_t, 3> src{};
        bool referencesTex1 = false;
        for (uint32_t i = 0U; i < inputs; ++i) {
            src[i] = resolveSrc(words[0], 0U, isAlpha, i);
            if (src[i] == kTex1Source) {
                referencesTex1 = true;
            }
        }
        if (!referencesTex1) {
            return Stage0ChannelStatus::NotReferenced;
        }
        if (op != kCombineInterpolate || src[2] != kConstantSource) {
            return Stage0ChannelStatus::ReferencedNonZero;
        }
        const uint32_t op2 = isAlpha ? ((words[1] >> 20U) & 7U) : ((words[1] >> 8U) & 0xFU);
        const uint32_t alphaOpCode = isAlpha ? 0U : 2U;
        const uint32_t oneMinusAlphaOpCode = isAlpha ? 1U : 3U;
        if (op2 != alphaOpCode && op2 != oneMinusAlphaOpCode) {
            return Stage0ChannelStatus::ReferencedNonZero;
        }
        const bool inverted = (op2 == oneMinusAlphaOpCode);
        const float constAlpha = tevConstants[0][3];
        const bool factorIsOne =
            inverted ? isFiniteExact(constAlpha, 0.0F) : isFiniteExact(constAlpha, 1.0F);
        const bool factorIsZero =
            inverted ? isFiniteExact(constAlpha, 1.0F) : isFiniteExact(constAlpha, 0.0F);
        if (factorIsOne && src[0] != kTex1Source && src[1] == kTex1Source) {
            return Stage0ChannelStatus::EliminatedByInterpolate;
        }
        if (factorIsZero && src[1] != kTex1Source && src[0] == kTex1Source) {
            return Stage0ChannelStatus::EliminatedByInterpolate;
        }
        return Stage0ChannelStatus::ReferencedNonZero;
    };

    const Stage0ChannelStatus rgbStatus = classifyStage0Channel(/*isAlpha=*/false);
    const Stage0ChannelStatus alphaStatus = classifyStage0Channel(/*isAlpha=*/true);
    if (rgbStatus == Stage0ChannelStatus::ReferencedNonZero ||
        alphaStatus == Stage0ChannelStatus::ReferencedNonZero) {
        return false;
    }
    if (rgbStatus != Stage0ChannelStatus::EliminatedByInterpolate &&
        alphaStatus != Stage0ChannelStatus::EliminatedByInterpolate) {
        return false;
    }

    for (size_t stage = 1U; stage < tevStages.size(); ++stage) {
        const auto& words = tevStages[stage];
        const uint32_t colorOp = words[2] & 0xFU;
        const uint32_t rgbInputs = activeInputsForOp(colorOp, /*isAlpha=*/false);
        if (rgbInputs == 0U) {
            return false;
        }
        for (uint32_t i = 0U; i < rgbInputs; ++i) {
            if (resolveSrc(words[0], stage, /*isAlpha=*/false, i) == kTex1Source) {
                return false;
            }
        }
        if (colorOp != kCombineDot3Rgba) {
            const uint32_t alphaOp = (words[2] >> 16U) & 0xFU;
            const uint32_t alphaInputs = activeInputsForOp(alphaOp, /*isAlpha=*/true);
            if (alphaInputs == 0U) {
                return false;
            }
            for (uint32_t i = 0U; i < alphaInputs; ++i) {
                if (resolveSrc(words[0], stage, /*isAlpha=*/true, i) == kTex1Source) {
                    return false;
                }
            }
        }
    }
    return true;
}

[[nodiscard]] inline bool IsPicaTevTextureUnitProvablyZeroWeight(
    const Renderer3ds::PicaTevProgram& program,
    const std::array<std::array<float, 4>, 6>& tevConstants,
    uint32_t unit) noexcept {
    return IsPicaTevTextureUnitProvablyZeroWeight(program.Stages, tevConstants, unit);
}

[[nodiscard]] inline bool IsPicaTevTextureUnitProvablyZeroWeight(
    const Renderer3ds::PicaTevProgram& program,
    std::span<const uint8_t> fragmentUniformBytes,
    uint32_t unit) noexcept {
    if (unit != 1U) {
        return false;
    }
    constexpr uint32_t kCombineInterpolate = 4U;
    const uint32_t stage0Ops = program.Stages[0][2];
    if ((stage0Ops & 0xFU) != kCombineInterpolate &&
        ((stage0Ops >> 16U) & 0xFU) != kCombineInterpolate) {
        return false;
    }
    constexpr size_t kMinBytes =
        Sm3dl::kPicaPackedFragmentTevConstantsOffset + Sm3dl::kPicaPackedVec4Bytes;
    if (fragmentUniformBytes.size() < kMinBytes) {
        return false;
    }
    std::array<std::array<float, 4>, 6> tevConstants{};
    std::memcpy(tevConstants[0].data(),
                fragmentUniformBytes.data() + Sm3dl::kPicaPackedFragmentTevConstantsOffset,
                sizeof(tevConstants[0]));
    return IsPicaTevTextureUnitProvablyZeroWeight(program, tevConstants, unit);
}

[[nodiscard]] inline bool IsPicaTevTextureUnitProvablyZeroWeight(
    const Renderer3ds::PicaDrawView& draw,
    uint32_t unit) noexcept {
    if (unit != 1U) {
        return false;
    }
    if (draw.TevProgram != nullptr) {
        return IsPicaTevTextureUnitProvablyZeroWeight(*draw.TevProgram, draw.FragmentUniformBytes, unit);
    }
    constexpr size_t kTevEnd =
        Sm3dl::kPicaPackedFragmentTevProgramOffset + sizeof(Renderer3ds::PicaTevProgram);
    if (!draw.FragmentUniformBytesCompact && draw.FragmentUniformBytes.size() >= kTevEnd) {
        Renderer3ds::PicaTevProgram tev{};
        std::memcpy(&tev,
                    draw.FragmentUniformBytes.data() + Sm3dl::kPicaPackedFragmentTevProgramOffset,
                    sizeof(tev));
        return IsPicaTevTextureUnitProvablyZeroWeight(tev, draw.FragmentUniformBytes, unit);
    }
    return false;
}

// Pure 3D-world draw detector for 3D-only FXAA triggering. Never marks 2D UI
// draws, framebuffer-copy wipe quads (anyCopyReference), or DepthCompare::Always
// draws (such as 0x1F40 layout panes) as 3D world geometry.
[[nodiscard]] inline bool IsPica3dWorldDrawForFxaa(const Renderer3ds::PicaDrawView& draw, bool is2dUi,
                                                   bool anyCopyReference) noexcept {
    if (is2dUi || anyCopyReference) {
        return false;
    }
    const bool effectiveDepthTest =
        draw.DepthTestEnabled && draw.DepthCompare != Renderer3ds::PicaCompareFunction::Always;
    return draw.Composition.Layer == Renderer3ds::PicaCompositionLayer::OpaqueWorld ||
           draw.Composition.Layer == Renderer3ds::PicaCompositionLayer::TransparentWorld ||
           draw.Composition.Layer == Renderer3ds::PicaCompositionLayer::Atmosphere ||
           effectiveDepthTest;
}

// A scene composite: a copy-referencing draw that samples a 3D scene the
// 3D-only post pass has not run on yet (copySourceUnprocessed3d: a raw copy
// of, or a direct sample of, a target that saw 3D draws and no post pass) and
// whose viewport covers at least 90% of the target in both axes. Engines that
// render the world into one target and composite it into the presented one
// (deferred/post-composite engines) draw only this over the presented target;
// it arms the post pass like a 3D draw. Partial copies (wipe patches,
// icons) and copies of already post-processed pictures do not, so the pass
// still runs at most once on any pixel.
inline constexpr float kPicaSceneCompositeMinCoverage = 0.9F;

[[nodiscard]] inline bool IsPicaSceneCompositeDrawForPost(bool anyCopyReference, bool copySourceUnprocessed3d,
                                                          bool depthOnly, int32_t viewportX, int32_t viewportY,
                                                          int32_t viewportWidth, int32_t viewportHeight,
                                                          uint32_t targetWidth, uint32_t targetHeight) noexcept {
    if (!anyCopyReference || !copySourceUnprocessed3d || depthOnly || targetWidth == 0U || targetHeight == 0U ||
        viewportWidth <= 0 || viewportHeight <= 0) {
        return false;
    }
    const auto covered = [](int64_t begin, int64_t size, int64_t extent) {
        const int64_t lo = std::max<int64_t>(begin, 0);
        const int64_t hi = std::min<int64_t>(begin + size, extent);
        return hi > lo ? static_cast<float>(hi - lo) / static_cast<float>(extent) : 0.0F;
    };
    return covered(viewportX, viewportWidth, targetWidth) >= kPicaSceneCompositeMinCoverage &&
           covered(viewportY, viewportHeight, targetHeight) >= kPicaSceneCompositeMinCoverage;
}

// Pure detector for fullscreen 3D post-process passes drawn onto a top-screen
// target after 3D world geometry (native bloom/blur/DoF RTT composites,
// additive screen glows, destination-alpha post passes, and alpha-only masks).
// These belong to the 3D world pass and must complete before ApplyTargetFxaa
// runs; subsequent sub-fullscreen 2D HUD/UI draws still trigger the post pass
// so HUD widgets remain crisp and ungraded.
[[nodiscard]] inline bool IsPicaPostProcessDrawForFxaa(
    const Renderer3ds::PicaDrawView& draw, uint8_t colorWriteMask, bool anyCopyReference,
    int32_t viewportX, int32_t viewportY, int32_t viewportWidth, int32_t viewportHeight,
    uint32_t scissorWidth, uint32_t scissorHeight,
    uint32_t targetWidth, uint32_t targetHeight) noexcept {
    if (draw.DepthOnly || targetWidth == 0U || targetHeight == 0U ||
        viewportWidth <= 0 || viewportHeight <= 0) {
        return false;
    }
    // Alpha-only writes (R/G/B all masked off) never draw visible 2D HUD.
    if ((colorWriteMask & 0x7U) == 0U) {
        return true;
    }
    // Explicit native UI canvas or explicit Ui layer always splits before UI.
    if (draw.WidescreenPlacement == 2U ||
        draw.Composition.Layer == Renderer3ds::PicaCompositionLayer::Ui) {
        return false;
    }
    if (draw.Composition.Layer == Renderer3ds::PicaCompositionLayer::OpaqueWorld ||
        draw.Composition.Layer == Renderer3ds::PicaCompositionLayer::TransparentWorld ||
        draw.Composition.Layer == Renderer3ds::PicaCompositionLayer::Atmosphere) {
        return true;
    }
    const auto covered = [](int64_t begin, int64_t size, int64_t extent) noexcept {
        const int64_t lo = std::max<int64_t>(begin, 0);
        const int64_t hi = std::min<int64_t>(begin + size, extent);
        return hi > lo ? static_cast<float>(hi - lo) / static_cast<float>(extent) : 0.0F;
    };
    const bool fullViewport =
        covered(viewportX, viewportWidth, targetWidth) >= kPicaSceneCompositeMinCoverage &&
        covered(viewportY, viewportHeight, targetHeight) >= kPicaSceneCompositeMinCoverage;
    const bool fullScissor =
        static_cast<float>(scissorWidth) / static_cast<float>(targetWidth) >= kPicaSceneCompositeMinCoverage &&
        static_cast<float>(scissorHeight) / static_cast<float>(targetHeight) >= kPicaSceneCompositeMinCoverage;
    if (!fullViewport || !fullScissor) {
        return false;
    }
    if (draw.CompositionDomain == Renderer3ds::PicaCompositionDomain::Ui) {
        return false;
    }
    // Any full-viewport non-UI draw after 3D sampling a live PICA color RTT or
    // raw-copy texture (native blur/bloom/DoF/glow pyramid) is 3D post-processing.
    if (anyCopyReference) {
        return true;
    }
    // Fullscreen additive blend (dstRgb == One) or destination-alpha blend on a
    // stretched or untextured post-3D quad is a 3D screen effect, never 2D HUD.
    if (draw.Blend.Enabled) {
        const bool additiveBlend =
            draw.Blend.DestRgb == Renderer3ds::NativeBlendFactor::One &&
            draw.Blend.EquationRgb == Renderer3ds::NativeBlendEquation::Add;
        const bool destAlphaBlend =
            draw.Blend.DestRgb == Renderer3ds::NativeBlendFactor::DestAlpha ||
            draw.Blend.DestRgb == Renderer3ds::NativeBlendFactor::OneMinusDestAlpha;
        if ((additiveBlend || destAlphaBlend) &&
            (draw.WidescreenPlacement == 1U || draw.Textures.empty())) {
            return true;
        }
    }
    return false;
}

// config/post_repaint: whether a draw repaints a target that already had the
// post pass with a copy of its picture. Some engines redraw the whole top
// screen after their own bloom composite from one copy-assembled texture
// (a 256x512 copy over the full 240x400 native viewport; float24 rounding
// gives 240.1x400.2, hence the half-pixel tolerance) whose producers predate
// the pass, so the pass output is painted over and never shown (a magenta
// clear after the pass never reaches the screen). Such a repaint owes the
// pass again to the repainted picture; the HUD after it stays out of it.
[[nodiscard]] constexpr bool IsFullViewportPicaCopyRepaint(bool copySampled, size_t textureCount, float viewportX,
                                                           float viewportY, float viewportWidth, float viewportHeight,
                                                           uint32_t framebufferWidth, uint32_t framebufferHeight) noexcept {
    return copySampled && textureCount == 1U && framebufferWidth != 0U &&
           framebufferHeight != 0U && viewportX > -0.5F && viewportX < 0.5F && viewportY > -0.5F &&
           viewportY < 0.5F && viewportWidth > static_cast<float>(framebufferWidth) - 0.5F &&
           viewportWidth < static_cast<float>(framebufferWidth) + 1.0F &&
           viewportHeight > static_cast<float>(framebufferHeight) - 0.5F &&
           viewportHeight < static_cast<float>(framebufferHeight) + 1.0F;
}

[[nodiscard]] constexpr bool RepaintsPassedPicaScene(bool copySampled, size_t textureCount, float viewportX,
                                                     float viewportY, float viewportWidth, float viewportHeight,
                                                     uint32_t framebufferWidth, uint32_t framebufferHeight,
                                                     bool targetSaw3d, bool targetPassed) noexcept {
    return targetSaw3d && targetPassed &&
           IsFullViewportPicaCopyRepaint(copySampled, textureCount, viewportX, viewportY, viewportWidth,
                                         viewportHeight, framebufferWidth, framebufferHeight);
}

// Under config/post_repaint, once a target has recently received one or more
// full-viewport copy repaints, suppress any pre-repaint ApplyTargetFxaa pass
// that would be overwritten by a subsequent repaint quad; ApplyTargetFxaa then
// runs once per frame after the final expected repaint (or at no-HUD transfer).
[[nodiscard]] constexpr bool ShouldDeferPicaPostPassUntilRepaint(
    bool postRepaintEnabled, bool repaintedSinceClear,
    uint64_t currentFrame, uint64_t lastRepaintFrame,
    uint8_t repaintsSinceClear = 0U, uint8_t expectedRepaintsPerFrame = 1U) noexcept {
    constexpr uint64_t kRepaintExpectWindowFrames = 2U;
    if (!postRepaintEnabled || lastRepaintFrame == 0U ||
        currentFrame > lastRepaintFrame + kRepaintExpectWindowFrames) {
        return false;
    }
    const uint8_t required = expectedRepaintsPerFrame > 0U ? expectedRepaintsPerFrame : 1U;
    if (required > 1U) {
        return repaintsSinceClear < required;
    }
    return !repaintedSinceClear;
}

// A sibling colour target sharing the same (namespace, physical address)
// keeps ColorAddressShared active only while it was touched within the
// multi-screen recency window, preventing a transient boot/transition target
// from latching permanent copy-on-write display snapshots after it goes idle.
[[nodiscard]] constexpr bool IsPicaColorAddressSiblingActive(
    uint64_t currentFrame, uint64_t siblingLastUsedFrame) noexcept {
    constexpr uint64_t kSiblingExpiryFrames = 30U;
    return currentFrame < kSiblingExpiryFrames ||
           (siblingLastUsedFrame <= currentFrame &&
            (currentFrame - siblingLastUsedFrame) <= kSiblingExpiryFrames);
}

// Under config/post_repaint, never allocate FxaaAlt or run ApplyTargetFxaa on
// an offscreen intermediate bloom/composite target that is never transferred
// to the top LCD directly.
[[nodiscard]] constexpr bool ShouldSkipOffscreenPicaPostPass(
    bool postRepaintEnabled, bool hasPrimaryTopTransfer,
    bool postArmedByComposite, bool namespaceHasPrimaryTopTarget) noexcept {
    return postRepaintEnabled && !hasPrimaryTopTransfer &&
           (postArmedByComposite || namespaceHasPrimaryTopTarget);
}

// ---- compiled DKSH RAM preload cache --------------------------------------

// Thread-safe bounded in-memory cache for precompiled shadercache/compiled/*.dksh
// binaries preloaded at boot so first-draw shader loads hit RAM without
// synchronous microSD I/O stalls on the render thread.
class CompiledDkshRamCache {
  public:
    static constexpr size_t kDefaultMaxBytes = 24U << 20;

    explicit CompiledDkshRamCache(size_t maxBytes = kDefaultMaxBytes) noexcept : mMaxBytes(maxBytes) {}

    [[nodiscard]] size_t MaxBytes() const noexcept { return mMaxBytes; }

    [[nodiscard]] size_t TotalBytes() const noexcept {
        std::lock_guard lock(mMutex);
        return mTotalBytes;
    }

    [[nodiscard]] size_t Count() const noexcept {
        std::lock_guard lock(mMutex);
        return mEntries.size();
    }

    void Clear() noexcept {
        std::lock_guard lock(mMutex);
        mEntries.clear();
        mTotalBytes = 0U;
    }

    bool Put(uint64_t key, std::vector<uint8_t> bytes) {
        if (bytes.empty() || bytes.size() > mMaxBytes) {
            return false;
        }
        std::lock_guard lock(mMutex);
        if (const auto it = mEntries.find(key); it != mEntries.end()) {
            const size_t oldSize = it->second.size();
            const size_t baseBytes = mTotalBytes >= oldSize ? (mTotalBytes - oldSize) : 0U;
            if (bytes.size() > mMaxBytes - baseBytes) {
                return false;
            }
            mTotalBytes = baseBytes + bytes.size();
            it->second = std::move(bytes);
            return true;
        }
        if (bytes.size() > mMaxBytes - mTotalBytes) {
            return false;
        }
        mTotalBytes += bytes.size();
        mEntries.emplace(key, std::move(bytes));
        return true;
    }

    bool Take(uint64_t key, std::vector<uint8_t>& out) {
        std::lock_guard lock(mMutex);
        const auto it = mEntries.find(key);
        if (it == mEntries.end()) {
            return false;
        }
        mTotalBytes -= std::min(mTotalBytes, it->second.size());
        out = std::move(it->second);
        mEntries.erase(it);
        return true;
    }

    void Erase(uint64_t key) noexcept {
        std::lock_guard lock(mMutex);
        const auto it = mEntries.find(key);
        if (it != mEntries.end()) {
            mTotalBytes -= std::min(mTotalBytes, it->second.size());
            mEntries.erase(it);
        }
    }

  private:
    size_t mMaxBytes = kDefaultMaxBytes;
    mutable std::mutex mMutex;
    std::unordered_map<uint64_t, std::vector<uint8_t>> mEntries;
    size_t mTotalBytes = 0U;
};

// Persistent early-boot Deko3D swapchain: initializes one DkDevice + DkSwapchain
// at SwitchLoadingScreen::Start() and hands it directly to Device::Create()
// without ever calling framebufferClose() / bqDisconnect(), permanently
// eliminating the 1-frame Horizon OS black flash across the loading -> game
// renderer handoff. Disabled automatically when config/deko3d_present_thread is
// present or config/deko3d_early_boot contains "0".
[[nodiscard]] constexpr bool ResolveDeko3dEarlyBootSwapchain(bool deko3dSelected,
                                                             bool presentThreadConfigured,
                                                             bool earlyBootConfigPresent,
                                                             std::string_view earlyBootConfigText) noexcept {
    if (!deko3dSelected || presentThreadConfigured) {
        return false;
    }
    if (!earlyBootConfigPresent) {
        return true;
    }
    for (const char ch : earlyBootConfigText) {
        if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') {
            continue;
        }
        return ch != '0';
    }
    return true;
}

// ---- ImGui ortho projection transform -------------------------------------

// Row-major 4x4 projection matrix for the deko3d textured UI vertex shader
// (`ui_position * ui_transform`), mapping ImGui display-space pixel coordinates
// (origin upper-left at DisplayPos) into GL clip space before `ui_params.x`
// (`UiClipYScale(false) = -1.0F`) flips Y for OriginUpperLeft.
[[nodiscard]] constexpr std::array<float, 16> MakeImGuiOrthoTransform(
    float displayX, float displayY, float displayWidth, float displayHeight) noexcept {
    const float w = displayWidth > 0.0F ? displayWidth : 1.0F;
    const float h = displayHeight > 0.0F ? displayHeight : 1.0F;
    const float sx = 2.0F / w;
    const float sy = -2.0F / h;
    return {
        sx,   0.0F, 0.0F, -1.0F - displayX * sx,
        0.0F, sy,   0.0F,  1.0F - displayY * sy,
        0.0F, 0.0F, 1.0F,  0.0F,
        0.0F, 0.0F, 0.0F,  1.0F,
    };
}

// ---- hardware MSAA planner (Tegra X1 GM20B) -------------------------------

inline constexpr uint8_t kDeko3dMsaaModeOff = 0U;
inline constexpr uint8_t kDeko3dMsaaModeAuto = 1U;
inline constexpr uint8_t kDeko3dMsaaMode2x = 2U;
inline constexpr uint8_t kDeko3dMsaaMode4x = 4U;
inline constexpr uint8_t kDeko3dMsaaMode8x = 8U;
inline constexpr uint8_t kDeko3dMsaaModeAutoUltra = 9U;
inline constexpr uint8_t kDeko3dMsaaModeDocked2x = 10U;

[[nodiscard]] constexpr uint8_t SanitizeDeko3dMsaaMode(uint8_t mode) noexcept {
    return (mode == kDeko3dMsaaModeAuto || mode == kDeko3dMsaaMode2x || mode == kDeko3dMsaaMode4x ||
            mode == kDeko3dMsaaMode8x || mode == kDeko3dMsaaModeAutoUltra ||
            mode == kDeko3dMsaaModeDocked2x)
               ? mode
               : kDeko3dMsaaModeOff;
}

// Pure parser for config/deko3d_msaa:
//   "0" / "off" / "false" / "none"               -> 0 (off)
//   "1" / "auto" / "on" / ""                     -> 1 (auto: 4x docked, 2x handheld)
//   "2" / "2x"                                   -> 2 (2x)
//   "4" / "4x"                                   -> 4 (4x)
//   "8" / "8x"                                   -> 8 (8x)
//   "9" / "ultra" / "auto-ultra" / "auto_ultra"  -> 9 (auto-ultra: 8x docked, 4x handheld)
// Missing file or unrecognized content falls back to sanitized titleDefaultMode.
[[nodiscard]] constexpr uint8_t ParseDeko3dMsaaConfig(uint8_t titleDefaultMode,
                                                      bool configPresent,
                                                      std::string_view content) noexcept {
    const uint8_t fallback = SanitizeDeko3dMsaaMode(titleDefaultMode);
    if (!configPresent) {
        return fallback;
    }
    const size_t newline = content.find_first_of("\r\n");
    if (newline != std::string_view::npos) {
        content = content.substr(0U, newline);
    }
    while (!content.empty() && (content.front() == ' ' || content.front() == '\t')) {
        content.remove_prefix(1U);
    }
    while (!content.empty() && (content.back() == ' ' || content.back() == '\t')) {
        content.remove_suffix(1U);
    }
    if (content.empty()) {
        return kDeko3dMsaaModeAuto;
    }
    const auto is = [&](std::string_view token) noexcept -> bool {
        if (content.size() != token.size()) {
            return false;
        }
        for (size_t i = 0U; i < token.size(); ++i) {
            const char c = content[i];
            const char lower = (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
            if (lower != token[i]) {
                return false;
            }
        }
        return true;
    };
    if (is("0") || is("off") || is("false") || is("none") || is("1x")) {
        return kDeko3dMsaaModeOff;
    }
    if (is("1") || is("auto") || is("on")) {
        return kDeko3dMsaaModeAuto;
    }
    if (is("2") || is("2x")) {
        return kDeko3dMsaaMode2x;
    }
    if (is("4") || is("4x")) {
        return kDeko3dMsaaMode4x;
    }
    if (is("8") || is("8x")) {
        return kDeko3dMsaaMode8x;
    }
    if (is("9") || is("ultra") || is("auto-ultra") || is("auto_ultra")) {
        return kDeko3dMsaaModeAutoUltra;
    }
    if (is("10") || is("docked") || is("docked2x") || is("docked-2x") || is("docked_2x")) {
        return kDeko3dMsaaModeDocked2x;
    }
    return fallback;
}

// Live runtime override sentinel values for Deko3D hardware MSAA:
//   -1 = untouched since boot (use bootConfigMode resolved from config/deko3d_msaa)
//   -2 = player chose "Default" in Settings (use titleDefaultMode live)
//  >=0 = explicit mode chosen in Settings (0=off, 1=auto, 2=2x, 4=4x, 8=8x, 9=ultra)
inline constexpr int8_t kDeko3dLiveMsaaOverrideUnset = -1;
inline constexpr int8_t kDeko3dLiveMsaaOverrideUseTitleDefault = -2;

[[nodiscard]] constexpr uint8_t EffectiveDeko3dMsaaMode(uint8_t bootConfigMode,
                                                        uint8_t titleDefaultMode,
                                                        int8_t liveOverride) noexcept {
    if (liveOverride >= 0) {
        return SanitizeDeko3dMsaaMode(static_cast<uint8_t>(liveOverride));
    }
    if (liveOverride == kDeko3dLiveMsaaOverrideUseTitleDefault) {
        return SanitizeDeko3dMsaaMode(titleDefaultMode);
    }
    return SanitizeDeko3dMsaaMode(bootConfigMode);
}

// Post-processing anti-aliasing mode for 1x targets (config/fxaa):
//   0 = Off
//   1 = FXAA (default when config/fxaa is absent)
//   2 = SMAA (clean-room analytical 3-pass morphological anti-aliasing)
inline constexpr uint8_t kDeko3dPostAaModeOff = 0U;
inline constexpr uint8_t kDeko3dPostAaModeFxaa = 1U;
inline constexpr uint8_t kDeko3dPostAaModeSmaa = 2U;
inline constexpr int8_t kDeko3dLivePostAaOverrideUnset = -1;
inline constexpr int8_t kDeko3dLivePostAaOverrideUseTitleDefault = -2;

[[nodiscard]] constexpr uint8_t SanitizeDeko3dPostAaMode(uint8_t mode) noexcept {
    return mode <= kDeko3dPostAaModeSmaa ? mode : kDeko3dPostAaModeFxaa;
}

[[nodiscard]] constexpr uint8_t ParseDeko3dPostAaConfig(bool configPresent,
                                                        std::string_view content) noexcept {
    if (!configPresent) {
        return kDeko3dPostAaModeFxaa;
    }
    const size_t newline = content.find_first_of("\r\n");
    if (newline != std::string_view::npos) {
        content = content.substr(0U, newline);
    }
    while (!content.empty() && (content.front() == ' ' || content.front() == '\t')) {
        content.remove_prefix(1U);
    }
    while (!content.empty() && (content.back() == ' ' || content.back() == '\t')) {
        content.remove_suffix(1U);
    }
    if (content.empty()) {
        return kDeko3dPostAaModeFxaa;
    }
    const auto is = [&](std::string_view token) noexcept -> bool {
        if (content.size() != token.size()) {
            return false;
        }
        for (size_t i = 0U; i < token.size(); ++i) {
            const char c = content[i];
            const char lower = (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
            if (lower != token[i]) {
                return false;
            }
        }
        return true;
    };
    if (is("0") || is("off") || is("false") || is("none")) {
        return kDeko3dPostAaModeOff;
    }
    if (is("2") || is("smaa") || is("smaa1x")) {
        return kDeko3dPostAaModeSmaa;
    }
    return kDeko3dPostAaModeFxaa;
}

[[nodiscard]] constexpr uint8_t EffectiveDeko3dPostAaMode(
    uint8_t bootConfigMode,
    int8_t liveOverride,
    bool abCycleFxaaToggled = false,
    uint8_t titleDefaultMode = kDeko3dPostAaModeFxaa) noexcept {
    if (liveOverride >= 0) {
        return SanitizeDeko3dPostAaMode(static_cast<uint8_t>(liveOverride));
    }
    if (liveOverride == kDeko3dLivePostAaOverrideUseTitleDefault) {
        return SanitizeDeko3dPostAaMode(titleDefaultMode);
    }
    const uint8_t base = SanitizeDeko3dPostAaMode(bootConfigMode);
    if (!abCycleFxaaToggled) {
        return base;
    }
    return base == kDeko3dPostAaModeOff ? kDeko3dPostAaModeFxaa : kDeko3dPostAaModeOff;
}

// Resolves the active hardware MSAA sample count (0 = off / 1x, 2 = DkMsMode_2x,
// 4 = DkMsMode_4x, 8 = DkMsMode_8x) for primary top-screen 3D render targets.
// Hardware 2DMS -> 2D depth resolve allows MSAA to stay active simultaneously
// with depth-sampling post effects (Depth AO / depth-attenuated CAS).
[[nodiscard]] constexpr uint8_t ResolveDeko3dMsaaSamples(uint8_t configMode,
                                                         bool isDocked,
                                                         bool depthSamplingNeeded) noexcept {
    (void)depthSamplingNeeded;
    switch (configMode) {
    case kDeko3dMsaaModeAuto:
        return isDocked ? 4U : 2U;
    case kDeko3dMsaaMode2x:
        return 2U;
    case kDeko3dMsaaMode4x:
        return 4U;
    case kDeko3dMsaaMode8x:
        return 8U;
    case kDeko3dMsaaModeAutoUltra:
        return isDocked ? 8U : 4U;
    case kDeko3dMsaaModeDocked2x:
        return isDocked ? 2U : 0U;
    case kDeko3dMsaaModeOff:
    default:
        return 0U;
    }
}

// Restricts hardware MSAA allocation strictly to primary full-size top-screen
// render targets (Height > 320, Width >= 240). Offscreen RTTs, shadow maps,
// lower-screen targets, and dynamic texture atlases stay 1x.
[[nodiscard]] constexpr bool IsPicaTargetMsaaEligible(uint32_t width,
                                                      uint32_t height,
                                                      uint32_t topWidth = 240U,
                                                      uint32_t topHeight = 400U,
                                                      bool secondaryLowerScreen = false) noexcept {
    if (secondaryLowerScreen || width < 240U || height <= 320U) {
        return false;
    }
    if (width == topWidth && height == topHeight) {
        return true;
    }
    return topWidth == 240U && topHeight == 400U &&
           (width == 240U || width == 256U) && (height == 400U || height == 416U);
}

// Pure host-testable state machine for per-target MSAA write/resolve transitions.
struct PicaTargetMsaaState {
    uint8_t Samples = 1U;
    bool Active = false;
    bool ColorDirty = false;
    bool PresentedSinceRearm = false;
    bool Saw1xColorDrawSinceExit = false;
    bool RawCopy1xPending = false;
};

[[nodiscard]] constexpr bool PicaTargetMsaaNeedsResolve(const PicaTargetMsaaState& state) noexcept {
    return state.ColorDirty && state.Samples > 1U;
}

constexpr void PicaTargetMsaaNoteClearOrDraw(PicaTargetMsaaState& state, bool writesColor) noexcept {
    if (!writesColor || state.Samples <= 1U) {
        return;
    }
    if (state.Active) {
        state.ColorDirty = true;
    } else {
        state.Saw1xColorDrawSinceExit = true;
    }
}

// Consumes a pending MSAA color resolve. Returns true iff dkCmdBufResolveImage
// must be emitted; clears ColorDirty and optionally exits MSAA mode so
// subsequent post-processing and 2D HUD draws run at 1x on the resolved target.
[[nodiscard]] constexpr bool PicaTargetMsaaConsumeResolve(PicaTargetMsaaState& state,
                                                          bool exitMsaaAfterResolve) noexcept {
    const bool resolve = PicaTargetMsaaNeedsResolve(state);
    state.ColorDirty = false;
    if (exitMsaaAfterResolve) {
        if (state.Active) {
            state.Saw1xColorDrawSinceExit = false;
        }
        state.Active = false;
    }
    return resolve;
}

constexpr void PicaTargetMsaaRearm(PicaTargetMsaaState& state) noexcept {
    state.Active = state.Samples > 1U;
    state.PresentedSinceRearm = false;
    state.Saw1xColorDrawSinceExit = false;
    state.RawCopy1xPending = false;
}

constexpr void PicaTargetMsaaNotePrimaryTransfer(PicaTargetMsaaState& state) noexcept {
    state.PresentedSinceRearm = true;
}

constexpr void PicaTargetMsaaNoteRawCopy1x(PicaTargetMsaaState& state) noexcept {
    state.Active = false;
    state.ColorDirty = false;
    state.RawCopy1xPending = true;
}

// Skybox / depth-only-clear frame re-arm predicate: returns true iff a paired
// primary top-screen colour target whose MSAA exited at the previous frame's
// HUD split (or HUD-less post pass) should re-arm MSAA when a depth clear fires
// on its paired depth buffer without an intervening colour clear. Preserves 1x
// mode for mid-frame post-HUD 3D overlays (before display transfer) and for
// targets carrying an un-cleared 1x raw-copy backdrop.
[[nodiscard]] constexpr bool PicaTargetMsaaShouldRearmOnDepthClear(
    uint8_t msaaSamples, bool hasMsaaSurface, bool msaaActive,
    bool secondaryLowerScreen, bool rawCopy1xPending,
    bool presentedSinceLastRearm, bool saw1xColorDrawSinceMsaaExit) noexcept {
    return msaaSamples > 1U && hasMsaaSurface && !msaaActive &&
           !secondaryLowerScreen && !rawCopy1xPending &&
           (presentedSinceLastRearm || !saw1xColorDrawSinceMsaaExit);
}

// Re-arm predicate for the first 3D scene draw after a primary top-screen
// display transfer when the new frame skips both colour and depth clears.
[[nodiscard]] constexpr bool PicaTargetMsaaShouldRearmOnPostTransfer3dDraw(
    uint8_t msaaSamples, bool hasMsaaSurface, bool msaaActive,
    bool secondaryLowerScreen, bool rawCopy1xPending,
    bool presentedSinceLastRearm) noexcept {
    return msaaSamples > 1U && hasMsaaSurface && !msaaActive &&
           !secondaryLowerScreen && !rawCopy1xPending &&
           presentedSinceLastRearm;
}

// Re-arm predicate for 1x (non-MSAA) primary top-screen targets when a second
// guest frame begins drawing 3D inside the same host frame after a prior
// primary top-screen display transfer already settled its post-pass (titles
// that never issue colour/depth MemoryFills or clears, so catch-up steps
// otherwise skip SMAA/GI/bloom/grade and flash raw 3D for one frame).
[[nodiscard]] constexpr bool PicaTargetPostPassShouldRearmOnPostTransfer3dDraw(
    bool secondaryLowerScreen, bool fxaaAppliedSinceClear,
    bool presentedSinceLastRearm, bool framePostPassActive) noexcept {
    return !secondaryLowerScreen && fxaaAppliedSinceClear &&
           presentedSinceLastRearm && framePostPassActive;
}

[[nodiscard]] constexpr bool PicaTargetMsaaTryRearmOnDepthClear(
    PicaTargetMsaaState& state, bool secondaryLowerScreen = false) noexcept {
    if (!PicaTargetMsaaShouldRearmOnDepthClear(
            state.Samples, state.Samples > 1U, state.Active, secondaryLowerScreen,
            state.RawCopy1xPending, state.PresentedSinceRearm,
            state.Saw1xColorDrawSinceExit)) {
        return false;
    }
    PicaTargetMsaaRearm(state);
    return true;
}

[[nodiscard]] constexpr bool PicaTargetMsaaTryRearmOnPostTransfer3dDraw(
    PicaTargetMsaaState& state, bool secondaryLowerScreen = false) noexcept {
    if (!PicaTargetMsaaShouldRearmOnPostTransfer3dDraw(
            state.Samples, state.Samples > 1U, state.Active, secondaryLowerScreen,
            state.RawCopy1xPending, state.PresentedSinceRearm)) {
        return false;
    }
    PicaTargetMsaaRearm(state);
    return true;
}

// Gate for lazy 3D hardware MSAA activation: MSAA activates strictly when the
// first 3D world draw (or 3D depth prepass) targets a primary top-screen
// viewport (framebufferHeight > 320 and viewportHeight > 320.5). Clear-only
// wipes, pure 2D screens, and <=320-height lower-screen passes on shared
// top+bottom targets (e.g. 256x320 inside a 256x416 buffer) stay 1x with zero
// MSAA clears, draws, or resolves.
[[nodiscard]] constexpr bool PicaTargetMsaaShouldActivateOnDraw(uint8_t msaaSamples,
                                                                bool hasMsaaSurface,
                                                                bool msaaPendingActivation,
                                                                bool is3dOrDepthPrepass,
                                                                uint32_t framebufferHeight,
                                                                float viewportHeight) noexcept {
    return msaaSamples > 1U && hasMsaaSurface && msaaPendingActivation && is3dOrDepthPrepass &&
           framebufferHeight > 320U && viewportHeight > 320.5F;
}

// True when a draw into a shared top+bottom target belongs to a <=320-height
// lower-screen pass before any top-screen 3D/MSAA pass has started on it (or
// after the top-screen pass already presented on a fills=0 shared target).
[[nodiscard]] constexpr bool IsPicaSharedTargetLowerScreenDraw(uint32_t framebufferHeight,
                                                               float viewportHeight,
                                                               bool msaaActive,
                                                               bool saw3dDrawSinceClear,
                                                               bool presentedSinceLastRearm = false) noexcept {
    return framebufferHeight > 320U && viewportHeight > 0.0F && viewportHeight <= 320.5F &&
           !msaaActive && (!saw3dDrawSinceClear || presentedSinceLastRearm);
}

// True when a 1x colour draw on an MSAA-capable target belongs to the top
// screen (not a shared-target <=320 lower-screen pass) and should either mark a
// 1x backdrop before 3D MSAA activation or note a post-exit 1x colour draw.
[[nodiscard]] constexpr bool PicaTargetMsaaShouldRecord1xDraw(bool isLowerPass, bool msaaActive,
                                                             uint8_t msaaSamples, bool hasMsaaSurface,
                                                             uint8_t colorMask) noexcept {
    return !isLowerPass && !msaaActive && msaaSamples > 1U && hasMsaaSurface && colorMask != 0U;
}

// True when PlanRawCopy may skip re-capturing a raw TextureCopy with a matching
// ProducerKey/CompletionId: only when the captured copy surface still exists
// and its live source render target has not advanced to a newer Version (e.g.
// an In-Between 60 FPS interpolated replay re-rendering the source buffer).
[[nodiscard]] constexpr bool ShouldSkipRawCopyForSourceVersion(
    bool surfaceFound, bool liveSourceFound,
    uint64_t liveSourceVersion, uint64_t capturedSourceVersion) noexcept {
    return surfaceFound && (!liveSourceFound || liveSourceVersion == capturedSourceVersion);
}

// True when a non-lower-screen draw tests or writes the bound depth/stencil
// buffer (including full-screen colour+depth clear quads with DepthCompare ==
// Always and read-only depth/stencil tests) or is an active depth/stencil
// prepass with colour writes disabled, and therefore must activate hardware
// MSAA so DepthMsaaView stays coherent with subsequent 3D MSAA draws instead
// of binding stale 1x DepthView.
[[nodiscard]] constexpr bool PicaDrawRequiresMsaaForDepthOrStencil(
    bool hasDepthTarget, bool depthOnly, uint8_t colorMask,
    bool depthWriteEnabled, bool stencilWrites, bool depthStencilInert) noexcept {
    if (hasDepthTarget && (!depthStencilInert || depthWriteEnabled || stencilWrites)) {
        return true;
    }
    return (depthOnly || colorMask == 0U) && !depthStencilInert;
}

// Any draw actively comparing against the 3D depth or stencil buffer
// (effectiveDepthTest or stencilEnabled) belongs to the active 3D MSAA
// depth/stencil pass and must never trigger a mid-frame 3D->2D MSAA exit split
// (which would bind an unresolved/stale 1x DepthView lacking DepthMsaaView),
// even when widescreen placement or UI heuristics tagged it as 2D (e.g. an
// orthographic depth-tested skybox/backdrop or stencil darken quad). Explicit
// UI draws with DepthCompare == Always and no stencil (such as 0x1F40 layout
// panes) still split normally so 2D HUD stays crisp and ungraded at 1x.
[[nodiscard]] constexpr bool PicaDrawBlocksMsaaExitSplit(
    bool hasDepthTarget, bool depthOnly, uint8_t colorMask,
    bool depthWriteEnabled, bool stencilEnabled, bool depthStencilInert,
    Renderer3ds::PicaCompositionDomain compositionDomain,
    Renderer3ds::PicaCompositionLayer compositionLayer,
    uint8_t widescreenPlacement,
    bool effectiveDepthTest = false) noexcept {
    if (hasDepthTarget && (effectiveDepthTest || stencilEnabled)) {
        return true;
    }
    if (compositionDomain == Renderer3ds::PicaCompositionDomain::Ui ||
        compositionDomain == Renderer3ds::PicaCompositionDomain::Screen ||
        compositionLayer == Renderer3ds::PicaCompositionLayer::Ui ||
        widescreenPlacement == 2U) {
        return false;
    }
    if (hasDepthTarget && !depthStencilInert) {
        return true;
    }
    return PicaDrawRequiresMsaaForDepthOrStencil(
        hasDepthTarget, depthOnly, colorMask, depthWriteEnabled,
        stencilEnabled, depthStencilInert);
}

// True when a draw reads or writes 3D depth/stencil state (active depth
// comparison, stencil test/write, or a non-UI depth write) and therefore must
// bind DepthMsaaView whenever the shared depth surface's authoritative contents
// live in MSAA. Excludes depthless 2D HUD and 0x1F40 layout panes (is2dUi with
// DepthCompare == Always and no stencil).
[[nodiscard]] constexpr bool PicaDrawRequiresAuthoritativeMsaaDepth(
    bool effectiveDepthTest, bool stencilEnabled, bool depthWriteEnabled,
    bool is2dUi) noexcept {
    return effectiveDepthTest || stencilEnabled || (!is2dUi && depthWriteEnabled);
}

// True when a non-lower-screen draw on an MSAA-capable colour target whose MSAA
// pass already exited must re-enter MSAA (seeding ColorMsaaView from ColorView)
// so it pairs with the authoritative DepthMsaaView instead of testing against
// an unresolved/stale 1x DepthView.
[[nodiscard]] constexpr bool PicaTargetMsaaShouldReenterForAuthoritativeDepth(
    bool isLowerPass, bool targetSecondaryLowerScreen,
    uint8_t targetMsaaSamples, bool targetHasMsaaSurface,
    bool targetMsaaActive, bool targetMsaaPendingActivation,
    bool hasDepthTarget, uint8_t depthMsaaSamples, bool depthHasMsaaSurface,
    bool depthMsaaAuthoritative,
    bool effectiveDepthTest, bool stencilEnabled, bool depthWriteEnabled,
    bool is2dUi) noexcept {
    return !isLowerPass && !targetSecondaryLowerScreen &&
           targetMsaaSamples > 1U && targetHasMsaaSurface &&
           !targetMsaaActive && !targetMsaaPendingActivation &&
           hasDepthTarget && depthMsaaSamples == targetMsaaSamples &&
           depthHasMsaaSurface && depthMsaaAuthoritative &&
           PicaDrawRequiresAuthoritativeMsaaDepth(
               effectiveDepthTest, stencilEnabled, depthWriteEnabled, is2dUi);
}

// True when an MSAA-capable colour target still in PendingActivation (e.g. a
// secondary top-screen colour target or sub-viewport pass sharing a depth
// buffer already populated in MSAA) must activate MSAA so it pairs with the
// authoritative DepthMsaaView rather than binding stale 1x DepthView.
[[nodiscard]] constexpr bool PicaTargetMsaaShouldActivateForAuthoritativeDepth(
    bool isLowerPass, bool targetSecondaryLowerScreen,
    uint8_t targetMsaaSamples, bool targetHasMsaaSurface,
    bool targetMsaaActive, bool targetMsaaPendingActivation,
    bool hasDepthTarget, uint8_t depthMsaaSamples, bool depthHasMsaaSurface,
    bool depthMsaaAuthoritative,
    bool effectiveDepthTest, bool stencilEnabled, bool depthWriteEnabled,
    bool is2dUi) noexcept {
    return !isLowerPass && !targetSecondaryLowerScreen &&
           targetMsaaSamples > 1U && targetHasMsaaSurface &&
           !targetMsaaActive && targetMsaaPendingActivation &&
           hasDepthTarget && depthMsaaSamples == targetMsaaSamples &&
           depthHasMsaaSurface && depthMsaaAuthoritative &&
           PicaDrawRequiresAuthoritativeMsaaDepth(
               effectiveDepthTest, stencilEnabled, depthWriteEnabled, is2dUi);
}

// Self-calibrating per-target guard against premature mid-scene 3D->2D post /
// MSAA exit splits. When a non-explicit-UI depthless draw splits a 3D pass
// (e.g. a sky/cloud/glare/backdrop quad drawn mid-scene) and full-viewport
// depth-tested 3D geometry continues drawing into the same target afterward,
// advances GuardMin3dDraws past that split point so subsequent frames keep
// hardware MSAA active through the mid-scene draw and run ApplyTargetFxaa +
// MSAA resolve once at the true end of the 3D scene (0 mid-frame re-entries).
// Self-heals on scene transitions: resets immediately if a deferred candidate
// overshoots the real end-of-frame HUD, or after kUnusedDecayFrames unused frames.
struct PicaTargetPostSplitGuard {
    static constexpr uint8_t kUnusedDecayFrames = 8U;
    static constexpr uint8_t kOvershootResetFrames = 3U;
    static constexpr uint32_t kMinPostSplit3dDraws = 2U;
    static constexpr uint32_t kMaxPostSplitFloor = 32U;

    uint32_t GuardMin3dDraws = 0U;      // calibrated minimum 3D draws before a non-explicit-UI split
    uint32_t MinPostSplitFloor = kMinPostSplit3dDraws; // hysteresis floor raised when trailing 3D < DeferredDraws
    uint32_t Frame3dDraws = 0U;         // 3D world draws recorded on this target since last rearm
    uint32_t SplitAt3dDraws = 0U;       // Frame3dDraws when this frame's first draw split fired
    uint32_t MaxDeferredAt3dDraws = 0U; // highest Frame3dDraws where a split candidate was deferred
    uint32_t DeferredDraws = 0U;        // number of split-candidate draws deferred this frame
    uint32_t PostSplit3dDraws = 0U;     // primary-viewport depth/stencil 3D draws seen after split
    uint8_t UnusedFrames = 0U;          // consecutive active frames with GuardMin3dDraws > 0 and no defer
    uint8_t OvershootFrames = 0U;       // consecutive overshoot frames before resetting GuardMin3dDraws
    uint8_t CleanFloorDecayFrames = 0U; // consecutive active frames with 0 post-split 3D draws to decay floor
    bool SplitHappened = false;         // a draw-triggered 3D->2D split fired this frame
    bool SplitWasExplicitUi = false;    // that split carried explicit Ui/Screen domain or Ui layer
    bool DeferredThisFrame = false;     // at least one split candidate was deferred this frame

    constexpr void ResetAll() noexcept {
        *this = {};
    }

    constexpr void Note3dDraw(bool primaryTopViewport, bool effectiveDepthTest, bool is2dUi) noexcept {
        ++Frame3dDraws;
        if (SplitHappened && !SplitWasExplicitUi && primaryTopViewport && effectiveDepthTest && !is2dUi) {
            ++PostSplit3dDraws;
        }
    }

    // Records a primary-viewport depth/stencil 3D draw after a draw-triggered
    // split even when needFxaaClass became false (e.g. under 1x SMAA once
    // FxaaAppliedSinceClear latched, or on the first draw before MSAA re-entry).
    constexpr void NotePostSplitDepth3dDraw(bool primaryTopViewport, bool is2dUi) noexcept {
        if (SplitHappened && !SplitWasExplicitUi && primaryTopViewport && !is2dUi) {
            ++PostSplit3dDraws;
        }
    }

    [[nodiscard]] constexpr bool ShouldDeferSplit(bool explicitUi) noexcept {
        if (explicitUi || GuardMin3dDraws == 0U || Frame3dDraws >= GuardMin3dDraws) {
            return false;
        }
        DeferredThisFrame = true;
        ++DeferredDraws;
        if (Frame3dDraws > MaxDeferredAt3dDraws) {
            MaxDeferredAt3dDraws = Frame3dDraws;
        }
        return true;
    }

    constexpr void NoteDrawSplit(bool explicitUi) noexcept {
        if (!SplitHappened) {
            SplitHappened = true;
            SplitWasExplicitUi = explicitUi;
            SplitAt3dDraws = Frame3dDraws;
        }
    }

    constexpr void OnFrameRearm() noexcept {
        const bool hadActivity = Frame3dDraws > 0U || SplitHappened || DeferredThisFrame;
        if (hadActivity) {
            const uint32_t postDefer3d =
                Frame3dDraws > MaxDeferredAt3dDraws ? (Frame3dDraws - MaxDeferredAt3dDraws) : 0U;
            const bool isOvershoot =
                DeferredThisFrame && !SplitHappened &&
                (postDefer3d == 0U || postDefer3d < DeferredDraws);
            if (SplitHappened && !SplitWasExplicitUi && PostSplit3dDraws >= MinPostSplitFloor) {
                const uint32_t nextMin = SplitAt3dDraws + 1U;
                if (nextMin > GuardMin3dDraws) {
                    GuardMin3dDraws = nextMin;
                }
                MinPostSplitFloor = kMinPostSplit3dDraws;
                UnusedFrames = 0U;
                OvershootFrames = 0U;
                CleanFloorDecayFrames = 0U;
            } else if (isOvershoot) {
                UnusedFrames = 0U;
                if (++OvershootFrames >= kOvershootResetFrames) {
                    GuardMin3dDraws = 0U;
                    OvershootFrames = 0U;
                    if (postDefer3d > 0U) {
                        const uint32_t raised = std::min<uint32_t>(postDefer3d + 1U, kMaxPostSplitFloor);
                        if (raised > MinPostSplitFloor) {
                            MinPostSplitFloor = raised;
                        }
                        CleanFloorDecayFrames = 0U;
                    }
                }
            } else {
                OvershootFrames = 0U;
                if (GuardMin3dDraws > 0U) {
                    if (DeferredThisFrame) {
                        UnusedFrames = 0U;
                    } else if (++UnusedFrames >= kUnusedDecayFrames) {
                        GuardMin3dDraws = 0U;
                        UnusedFrames = 0U;
                    }
                }
                if (MinPostSplitFloor > kMinPostSplit3dDraws) {
                    if (PostSplit3dDraws == 0U) {
                        if (++CleanFloorDecayFrames >= kUnusedDecayFrames) {
                            MinPostSplitFloor = kMinPostSplit3dDraws;
                            CleanFloorDecayFrames = 0U;
                        }
                    } else {
                        CleanFloorDecayFrames = 0U;
                    }
                }
            }
        }
        Frame3dDraws = 0U;
        SplitAt3dDraws = 0U;
        MaxDeferredAt3dDraws = 0U;
        DeferredDraws = 0U;
        PostSplit3dDraws = 0U;
        SplitHappened = false;
        SplitWasExplicitUi = false;
        DeferredThisFrame = false;
    }
};

// Host-testable model of lazy 3D hardware MSAA activation + deferred color
// clear lifecycle (mirrors PicaTarget + GfxRenderingAPIDeko3d transitions).
struct PicaTargetLazyMsaaState {
    uint8_t Samples = 1U;
    bool Active = false;
    bool PendingActivation = false;
    bool ColorDirty = false;
    bool PendingMsaaClear = false;
    bool Pending1xClear = false;
    bool Has1xBackdrop = false;
    bool PresentedSinceRearm = false;
    uint32_t MsaaClearCount = 0U;
    uint32_t Color1xClearCount = 0U;
    uint32_t SeedBlitCount = 0U;
    uint32_t ResolveCount = 0U;
};

constexpr void PicaTargetLazyMsaaRearm(PicaTargetLazyMsaaState& state) noexcept {
    state.Active = false;
    state.PendingActivation = state.Samples > 1U;
    state.Has1xBackdrop = false;
    state.PresentedSinceRearm = false;
}

constexpr void PicaTargetLazyMsaaNoteColorClear(PicaTargetLazyMsaaState& state) noexcept {
    state.Active = false;
    state.ColorDirty = false;
    state.Has1xBackdrop = false;
    state.PresentedSinceRearm = false;
    state.PendingActivation = state.Samples > 1U;
    state.PendingMsaaClear = state.Samples > 1U;
    state.Pending1xClear = true;
}

constexpr void PicaTargetLazyMsaaOnDraw(PicaTargetLazyMsaaState& state,
                                        bool is3dWorld,
                                        uint32_t framebufferHeight,
                                        float viewportHeight,
                                        bool writesColor = true,
                                        bool writesDepthOrStencil = false) noexcept {
    if (IsPicaSharedTargetLowerScreenDraw(framebufferHeight, viewportHeight, state.Active, false)) {
        if (state.Pending1xClear) {
            state.Pending1xClear = false;
            ++state.Color1xClearCount;
        }
        // Lower-screen passes on a shared top+bottom target (e.g. 256x320 inside
        // 256x416) render strictly to 1x ColorView and must never clear
        // PendingMsaaClear or falsely arm Has1xBackdrop for the top screen.
        return;
    }
    const bool triggersMsaa = is3dWorld || writesDepthOrStencil;
    const bool primaryTopViewport = framebufferHeight > 320U && viewportHeight > 320.5F;
    if (triggersMsaa && primaryTopViewport &&
        PicaTargetMsaaShouldRearmOnPostTransfer3dDraw(
            state.Samples, state.Samples > 1U, state.Active || state.PendingActivation,
            false, false, state.PresentedSinceRearm)) {
        PicaTargetLazyMsaaRearm(state);
    }
    if (PicaTargetMsaaShouldActivateOnDraw(state.Samples, state.Samples > 1U, state.PendingActivation,
                                           triggersMsaa, framebufferHeight, viewportHeight)) {
        state.PendingActivation = false;
        state.Active = true;
        if (state.PendingMsaaClear) {
            state.PendingMsaaClear = false;
            state.Pending1xClear = false;
            state.Has1xBackdrop = false;
            state.ColorDirty = true;
            ++state.MsaaClearCount;
        } else if (state.Has1xBackdrop) {
            state.Has1xBackdrop = false;
            state.ColorDirty = true;
            ++state.SeedBlitCount;
        }
    }
    if (state.Active) {
        if (writesColor) {
            state.ColorDirty = true;
        }
        return;
    }
    if (state.Pending1xClear) {
        state.Pending1xClear = false;
        ++state.Color1xClearCount;
    }
    if (writesColor && state.PendingActivation) {
        state.PendingMsaaClear = false;
        state.Has1xBackdrop = true;
    }
}

constexpr bool PicaTargetLazyMsaaConsumeResolveOrClear(PicaTargetLazyMsaaState& state,
                                                       bool exitMsaa) noexcept {
    bool resolved = false;
    if (state.ColorDirty && state.Samples > 1U) {
        state.ColorDirty = false;
        state.Pending1xClear = false;
        ++state.ResolveCount;
        resolved = true;
    } else if (state.Pending1xClear) {
        state.Pending1xClear = false;
        ++state.Color1xClearCount;
    }
    if (exitMsaa) {
        state.Active = false;
        state.PendingActivation = false;
        state.PendingMsaaClear = false;
        state.Has1xBackdrop = false;
    }
    return resolved;
}

// ---- reusable copy-surface & derived-copy GPU image pool policy ------------

inline constexpr size_t kPicaCopyImagePoolMaxEntries = 36U;
inline constexpr uint64_t kPicaCopyImagePoolMaxBytes = 96ULL << 20;
inline constexpr uint64_t kPicaCopyImagePoolIdleFrames = 120U;
inline constexpr uint32_t kPicaCopyImagePoolLargeBytes = 4U << 20;
inline constexpr uint64_t kPicaCopyImagePoolLargeIdleFrames = 8U;

struct PicaCopyImagePoolMeta {
    uint32_t Width = 0U;
    uint32_t Height = 0U;
    bool OpaqueAlpha = false;
    uint32_t Bytes = 0U;
    uint64_t RetiredFrame = 0U;
    // True when pixels outside [WrittenMinX..WrittenMaxX) x [WrittenMinY..WrittenMaxY)
    // are guaranteed to still hold the initial zero-colour / CleanBackgroundOpaqueAlpha
    // clear from a previous derived-copy clear pass.
    bool CleanBackground = false;
    bool CleanBackgroundOpaqueAlpha = false;
    uint32_t WrittenMinX = 0U;
    uint32_t WrittenMinY = 0U;
    uint32_t WrittenMaxX = 0U;
    uint32_t WrittenMaxY = 0U;
};

[[nodiscard]] constexpr bool CanReusePooledCopyImage(const PicaCopyImagePoolMeta& entry, uint32_t width,
                                                     uint32_t height, bool opaqueAlpha, uint64_t currentFrame,
                                                     uint64_t framesInFlight) noexcept {
    return entry.Width == width && entry.Height == height && entry.OpaqueAlpha == opaqueAlpha &&
           entry.RetiredFrame + framesInFlight <= currentFrame;
}

[[nodiscard]] constexpr bool CanSkipPooledDerivedCopyClear(const PicaCopyImagePoolMeta& entry, bool opaqueAlpha,
                                                           bool singleSolidRegion, uint32_t writeMinX,
                                                           uint32_t writeMinY, uint32_t writeMaxX,
                                                           uint32_t writeMaxY) noexcept {
    return entry.CleanBackground && entry.CleanBackgroundOpaqueAlpha == opaqueAlpha && singleSolidRegion &&
           writeMaxX > writeMinX && writeMaxY > writeMinY &&
           writeMinX <= entry.WrittenMinX && writeMinY <= entry.WrittenMinY &&
           writeMaxX >= entry.WrittenMaxX && writeMaxY >= entry.WrittenMaxY;
}

[[nodiscard]] constexpr bool ShouldAgeOutPooledCopyImage(const PicaCopyImagePoolMeta& entry, uint64_t currentFrame,
                                                         uint64_t framesInFlight) noexcept {
    const uint64_t idleFrames = entry.Bytes >= kPicaCopyImagePoolLargeBytes
                                    ? kPicaCopyImagePoolLargeIdleFrames
                                    : kPicaCopyImagePoolIdleFrames;
    return entry.RetiredFrame + framesInFlight <= currentFrame &&
           entry.RetiredFrame + idleFrames < currentFrame;
}

// A missing PICA color source during a display transfer can occur transiently
// after live target recreation (MSAA/compression/dock changes) or mid-loading
// transitions before the guest redraws that physical color address. Skip it
// gracefully instead of returning a fatal error that exits the runtime loop.
[[nodiscard]] constexpr bool ShouldTreatMissingTransferSourceAsFatal(bool allowMissingSourceAfterReset,
                                                                     bool hasPreservedDisplay) noexcept {
    (void)allowMissingSourceAfterReset;
    (void)hasPreservedDisplay;
    return false;
}

// ---- Wave 23 v10 RG16F combined Lighting+Fog LUT & compact fragment UBO ----

// Fixed Deko3D image descriptor slots:
//   0: fallback color RGBA8 1x1 white
//   1: fallback integer R32UI 1x1 0xFFFFFFFF (Shadow2D & legacy usampler2D LUT)
//   2: fallback float LUT RG16F 1x1 (1.0h, 0.0h) (v10 sampler2D LUT)
inline constexpr uint32_t kPicaFallbackColorImageSlot = 0U;
inline constexpr uint32_t kPicaFallbackIntegerImageSlot = 1U;
inline constexpr uint32_t kPicaFallbackFloatLutImageSlot = 2U;
inline constexpr uint32_t kPicaReservedImageSlots = 3U;

inline constexpr uint32_t kPicaFloatLutWidth = 256U;
inline constexpr uint32_t kPicaFloatLutLightingRows = 24U;
inline constexpr uint32_t kPicaFloatLutFogRow = 24U;
inline constexpr uint32_t kPicaFloatLutHeight = 25U;
inline constexpr uint32_t kPicaFloatLutTexelCount = kPicaFloatLutWidth * kPicaFloatLutHeight;
inline constexpr uint32_t kPicaFloatLutByteSize = kPicaFloatLutTexelCount * 4U;
inline constexpr uint16_t kPicaHalfOneBits = 0x3C00U;
inline constexpr uint16_t kPicaHalfZeroBits = 0x0000U;
// Packed RG16F texel (r = 1.0h, g = 0.0h): identity for both lighting and fog.
inline constexpr uint32_t kPicaFloatLutIdentityTexel =
    static_cast<uint32_t>(kPicaHalfOneBits) | (static_cast<uint32_t>(kPicaHalfZeroBits) << 16U);

// Exact IEEE-754 binary32 -> binary16 conversion (round to nearest even,
// non-finite clamped safely so GPU sampling never observes NaN/Inf).
[[nodiscard]] inline uint16_t FloatToHalfBits(float value) noexcept {
    if (!std::isfinite(value)) {
        return 0U;
    }
#if defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE)
    const __fp16 h = static_cast<__fp16>(std::clamp(value, -65504.0F, 65504.0F));
    uint16_t bits = 0U;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
#else
    uint32_t f = 0U;
    std::memcpy(&f, &value, sizeof(f));
    const uint32_t sign = (f >> 16U) & 0x8000U;
    const uint32_t exp = (f >> 23U) & 0xFFU;
    const uint32_t frac = f & 0x007FFFFFU;
    const int32_t halfExp = static_cast<int32_t>(exp) - 127 + 15;
    if (halfExp >= 31) {
        return static_cast<uint16_t>(sign | 0x7BFFU);
    }
    if (halfExp <= 0) {
        if (halfExp < -10) {
            return static_cast<uint16_t>(sign);
        }
        const uint32_t mant = frac | 0x00800000U;
        const uint32_t shift = static_cast<uint32_t>(14 - halfExp);
        const uint32_t roundBit = uint32_t{1U} << (shift - 1U);
        const uint32_t sticky = mant & (roundBit - 1U);
        uint32_t halfMant = mant >> shift;
        if ((mant & roundBit) != 0U && (sticky != 0U || (halfMant & 1U) != 0U)) {
            ++halfMant;
        }
        return static_cast<uint16_t>(sign | halfMant);
    }
    uint32_t halfMant = frac >> 13U;
    const uint32_t rem = frac & 0x1FFFU;
    if (rem > 0x1000U || (rem == 0x1000U && (halfMant & 1U) != 0U)) {
        ++halfMant;
        if (halfMant == 0x400U) {
            halfMant = 0U;
            if (halfExp + 1 >= 31) {
                return static_cast<uint16_t>(sign | 0x7BFFU);
            }
            return static_cast<uint16_t>(sign | (static_cast<uint32_t>(halfExp + 1) << 10U));
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(halfExp) << 10U) | halfMant);
#endif
}

[[nodiscard]] inline float HalfBitsToFloat(uint16_t bits) noexcept {
    const uint32_t sign = static_cast<uint32_t>(bits & 0x8000U) << 16U;
    const uint32_t exp = (bits >> 10U) & 0x1FU;
    const uint32_t mant = bits & 0x03FFU;
    uint32_t outBits = 0U;
    if (exp == 0U) {
        if (mant == 0U) {
            outBits = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400U) == 0U) {
                m <<= 1U;
                --e;
            }
            m &= 0x03FFU;
            outBits = sign | (static_cast<uint32_t>(e + 127) << 23U) | (m << 13U);
        }
    } else if (exp == 0x1FU) {
        outBits = sign | 0x7F800000U | (mant << 13U);
    } else {
        outBits = sign | ((exp + 112U) << 23U) | (mant << 13U);
    }
    float out = 0.0F;
    std::memcpy(&out, &outBits, sizeof(out));
    return out;
}

[[nodiscard]] inline uint32_t PackRg16FloatTexel(float r, float g) noexcept {
    return static_cast<uint32_t>(FloatToHalfBits(r)) |
           (static_cast<uint32_t>(FloatToHalfBits(g)) << 16U);
}

// Deterministic 64-bit content hash over the 256 fog LUT floats (128 value/diff
// pairs = 1,024 B). Returns 0 iff every bit is zero so all-zero fog tables map
// to identity 0; otherwise returns a non-zero hash distinct from UINT64_MAX.
[[nodiscard]] inline uint64_t ComputePicaFogLutContentHash(std::span<const float> entries) noexcept {
    if (entries.empty()) {
        return 0ULL;
    }
    const auto* bytes = reinterpret_cast<const uint8_t*>(entries.data());
    const size_t totalBytes = entries.size() * sizeof(float);
    uint64_t accOr = 0ULL;
    uint64_t h0 = 0x9E3779B97F4A7C15ULL ^ static_cast<uint64_t>(totalBytes);
    uint64_t h1 = 0xBF58476D1CE4E5B9ULL;
    size_t offset = 0U;
    for (; offset + 16U <= totalBytes; offset += 16U) {
        uint64_t w0 = 0ULL;
        uint64_t w1 = 0ULL;
        std::memcpy(&w0, bytes + offset, 8U);
        std::memcpy(&w1, bytes + offset + 8U, 8U);
        accOr |= w0 | w1;
        h0 = (h0 ^ w0) * 0x9E3779B97F4A7C15ULL;
        h0 ^= h0 >> 29U;
        h1 = (h1 ^ w1) * 0xBF58476D1CE4E5B9ULL;
        h1 ^= h1 >> 31U;
    }
    for (; offset + 8U <= totalBytes; offset += 8U) {
        uint64_t w0 = 0ULL;
        std::memcpy(&w0, bytes + offset, 8U);
        accOr |= w0;
        h0 = (h0 ^ w0) * 0x9E3779B97F4A7C15ULL;
        h0 ^= h0 >> 29U;
    }
    for (; offset < totalBytes; ++offset) {
        accOr |= bytes[offset];
        h0 = (h0 ^ bytes[offset]) * 0x9E3779B97F4A7C15ULL;
    }
    if (accOr == 0ULL) {
        return 0ULL;
    }
    uint64_t h = h0 ^ (h1 * 0x94D049BB133111EBULL);
    h ^= h >> 30U;
    h *= 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 27U;
    h *= 0x94D049BB133111EBULL;
    h ^= h >> 31U;
    if (h == 0ULL || h == std::numeric_limits<uint64_t>::max()) {
        h = 1ULL;
    }
    return h;
}

// In-place FloatLut DkImage recycling policy for animated fog / dynamic LUTs.
// kPicaFloatLutSafeRecycleFrames (>= 4, strictly above kFramesInFlight == 2)
// guarantees no in-flight GPU draw can sample an overwritten LUT image.
inline constexpr uint64_t kPicaFloatLutSafeRecycleFrames = 4U;
inline constexpr size_t kPicaFloatLutSoftCap = 64U;
inline constexpr size_t kPicaFloatLutHardCap = 128U;
inline constexpr uint32_t kPicaFloatLutTransientMaxFrames = 2U;
inline constexpr uint64_t kPicaFloatLutStaticIdleFrames = 16U;

struct PicaFloatLutSlotMeta {
    uint64_t LastUsedFrame = 0U;
    uint32_t DistinctFramesUsed = 1U;
};

[[nodiscard]] constexpr bool IsPicaFloatLutSlotSafeToRecycle(
    uint64_t lastUsedFrame, uint64_t currentFrame,
    uint64_t safeFrames = kPicaFloatLutSafeRecycleFrames) noexcept {
    return currentFrame > lastUsedFrame && (currentFrame - lastUsedFrame) >= safeFrames;
}

// Selects an inactive FloatLut DkImage slot to recycle in-place via UploadLevel
// when the cache reaches softCap. Strongly prefers transient animated entries
// (DistinctFramesUsed <= transientMaxFrames) oldest-first so persistent static
// scene LUTs stay cached without thrashing. Returns std::nullopt when no entry
// is safely past safeFrames (or below softCap), preserving zero-hazard growth.
[[nodiscard]] inline std::optional<size_t> SelectPicaFloatLutRecycleVictim(
    std::span<const PicaFloatLutSlotMeta> slots, uint64_t currentFrame,
    size_t softCap = kPicaFloatLutSoftCap, size_t hardCap = kPicaFloatLutHardCap,
    uint64_t safeFrames = kPicaFloatLutSafeRecycleFrames,
    uint32_t transientMaxFrames = kPicaFloatLutTransientMaxFrames,
    uint64_t staticIdleFrames = kPicaFloatLutStaticIdleFrames) noexcept {
    if (slots.size() < softCap) {
        return std::nullopt;
    }
    bool foundTransient = false;
    size_t bestTransientIdx = 0U;
    uint64_t bestTransientFrame = std::numeric_limits<uint64_t>::max();
    bool foundStatic = false;
    size_t bestStaticIdx = 0U;
    uint64_t bestStaticFrame = std::numeric_limits<uint64_t>::max();
    const bool atHardCap = slots.size() >= hardCap;
    for (size_t i = 0U; i < slots.size(); ++i) {
        const auto& slot = slots[i];
        if (!IsPicaFloatLutSlotSafeToRecycle(slot.LastUsedFrame, currentFrame, safeFrames)) {
            continue;
        }
        if (slot.DistinctFramesUsed <= transientMaxFrames) {
            if (!foundTransient || slot.LastUsedFrame < bestTransientFrame) {
                foundTransient = true;
                bestTransientIdx = i;
                bestTransientFrame = slot.LastUsedFrame;
            }
        } else if (atHardCap || (currentFrame - slot.LastUsedFrame) >= staticIdleFrames) {
            if (!foundStatic || slot.LastUsedFrame < bestStaticFrame) {
                foundStatic = true;
                bestStaticIdx = i;
                bestStaticFrame = slot.LastUsedFrame;
            }
        }
    }
    if (foundTransient) {
        return bestTransientIdx;
    }
    if (foundStatic) {
        return bestStaticIdx;
    }
    return std::nullopt;
}

[[nodiscard]] constexpr uint64_t ComputePicaFloatLutCacheKey(uint64_t lightingHash, bool lightingValid,
                                                             uint64_t fogIdentity, bool fogValid) noexcept {
    const uint64_t tag = (lightingValid ? 1ULL : 0ULL) | (fogValid ? 2ULL : 0ULL);
    uint64_t h = (lightingValid ? lightingHash : 0ULL) ^
                 ((fogValid ? fogIdentity : 0ULL) * 0x9E3779B97F4A7C15ULL) ^
                 (tag * 0xBF58476D1CE4E5B9ULL);
    h ^= h >> 30U;
    h *= 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 27U;
    h *= 0x94D049BB133111EBULL;
    h ^= h >> 31U;
    return h == 0ULL ? 1ULL : h;
}

// Encodes the combined 256x25 RG16F LUT texture sequentially into dstRg16f
// (6,400 uint32_t texels, write-only so write-combined staging buffers never
// stall on readbacks):
//   Rows 0..23: 24 PICA lighting LUT tables x 256 entries, pre-decoded to (value, diff)
//               (or identity (1.0h, 0.0h) when lightingEntries is empty).
//   Row 24:     128 PICA fog LUT entries at cols 0..127 (replicated entry 127
//               at cols 128..255), holding [0, 1] value and [-2.001, +2.001]
//               slope with zero clamping (or identity (1.0h, 0.0h) when empty).
inline void EncodePicaFloatLut256x25(std::span<const uint32_t> lightingEntries,
                                     std::span<const float> fogEntries,
                                     uint32_t* dstRg16f) noexcept {
    if (dstRg16f == nullptr) {
        return;
    }
    constexpr size_t kLightingCount = kPicaFloatLutWidth * kPicaFloatLutLightingRows;
    if (lightingEntries.size() == kLightingCount) {
        for (size_t i = 0U; i < kLightingCount; ++i) {
            const uint32_t raw = lightingEntries[i];
            const float value = static_cast<float>(raw & 0xFFFU) / 4095.0F;
            const float mag = static_cast<float>((raw >> 12U) & 0x7FFU) / 2047.0F;
            const float diff = (raw & 0x800000U) != 0U ? -mag : mag;
            dstRg16f[i] = PackRg16FloatTexel(value, diff);
        }
    } else {
        for (size_t i = 0U; i < kLightingCount; ++i) {
            dstRg16f[i] = kPicaFloatLutIdentityTexel;
        }
    }
    uint32_t* fogRow = dstRg16f + kLightingCount;
    if (fogEntries.size() == 128U * 2U) {
        uint32_t lastTexel = kPicaFloatLutIdentityTexel;
        for (size_t col = 0U; col < 128U; ++col) {
            lastTexel = PackRg16FloatTexel(fogEntries[col * 2U], fogEntries[col * 2U + 1U]);
            fogRow[col] = lastTexel;
        }
        for (size_t col = 128U; col < kPicaFloatLutWidth; ++col) {
            fogRow[col] = lastTexel;
        }
    } else {
        for (size_t col = 0U; col < kPicaFloatLutWidth; ++col) {
            fogRow[col] = kPicaFloatLutIdentityTexel;
        }
    }
}

// Compacts a legacy packed PICA fragment uniform block (with fog_lut[64] at
// [144..1168)) into the v10 compact layout ([0..144) + [1168..1168+tail)),
// optionally patching multi-level HD pack texture_lod_bias at compact offset 144.
[[nodiscard]] inline size_t PackCompactPicaFragmentUniforms(
    std::span<const uint8_t> legacyBytes, uint8_t* dst, size_t copyBytes,
    const std::array<float, 4>* clampedLodBias = nullptr) noexcept {
    if (dst == nullptr || copyBytes == 0U) {
        return 0U;
    }
    constexpr size_t kPrefix = Sm3dl::kPicaPackedFragmentCompactPrefixBytes;
    constexpr size_t kTailSrc = Sm3dl::kPicaPackedFragmentTextureLodBiasOffset;
    const size_t maxLegacyTail =
        legacyBytes.size() > kTailSrc
            ? std::min<size_t>(legacyBytes.size() - kTailSrc,
                               Sm3dl::kPicaPackedFragmentCompactUniformSize - kPrefix)
            : 0U;
    const size_t availCompact = std::min<size_t>(legacyBytes.size(), kPrefix) + maxLegacyTail;
    const size_t outBytes = std::min<size_t>(copyBytes, availCompact);
    const size_t prefixCopy = std::min<size_t>(outBytes, kPrefix);
    if (prefixCopy != 0U) {
        std::memcpy(dst, legacyBytes.data(), prefixCopy);
    }
    if (outBytes > kPrefix) {
        const size_t tailCopy = outBytes - kPrefix;
        std::memcpy(dst + kPrefix, legacyBytes.data() + kTailSrc, tailCopy);
        if (clampedLodBias != nullptr) {
            std::memcpy(dst + kPrefix, clampedLodBias->data(), std::min<size_t>(tailCopy, sizeof(*clampedLodBias)));
        }
    }
    return outBytes;
}

// ---- normquat alignment geometry shader (config/deko3d_normquat_gs) ---------

inline constexpr uint8_t kDeko3dNormquatGsModeOff = 0U;
inline constexpr uint8_t kDeko3dNormquatGsModeAuto = 1U;
inline constexpr uint8_t kDeko3dNormquatGsModeBumpOnly = 2U;
inline constexpr uint8_t kDeko3dNormquatGsModeAllLit = 3U;

[[nodiscard]] constexpr const char* Deko3dNormquatGsModeName(uint8_t mode) noexcept {
    switch (mode) {
        case kDeko3dNormquatGsModeOff: return "off";
        case kDeko3dNormquatGsModeAuto: return "auto";
        case kDeko3dNormquatGsModeBumpOnly: return "bump";
        case kDeko3dNormquatGsModeAllLit: return "all";
        default: return "unknown";
    }
}

[[nodiscard]] constexpr uint8_t ParseDeko3dNormquatGsConfig(bool configPresent,
                                                            std::string_view content) noexcept {
    if (!configPresent) {
        return kDeko3dNormquatGsModeAuto;
    }
    const size_t newline = content.find_first_of("\r\n");
    if (newline != std::string_view::npos) {
        content = content.substr(0U, newline);
    }
    while (!content.empty() && (content.front() == ' ' || content.front() == '\t')) {
        content.remove_prefix(1U);
    }
    while (!content.empty() && (content.back() == ' ' || content.back() == '\t')) {
        content.remove_suffix(1U);
    }
    if (content.empty()) {
        return kDeko3dNormquatGsModeAuto;
    }
    const auto is = [&](std::string_view token) noexcept -> bool {
        if (content.size() != token.size()) {
            return false;
        }
        for (size_t i = 0U; i < token.size(); ++i) {
            const char c = content[i];
            const char lower = (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
            if (lower != token[i]) {
                return false;
            }
        }
        return true;
    };
    if (is("0") || is("off") || is("false") || is("none")) {
        return kDeko3dNormquatGsModeOff;
    }
    if (is("2") || is("bump") || is("bumponly") || is("bump_only")) {
        return kDeko3dNormquatGsModeBumpOnly;
    }
    if (is("3") || is("all") || is("alllit") || is("all_lit") || is("lit")) {
        return kDeko3dNormquatGsModeAllLit;
    }
    if (is("1") || is("auto") || is("on") || is("true")) {
        return kDeko3dNormquatGsModeAuto;
    }
    return kDeko3dNormquatGsModeAuto;
}

[[nodiscard]] constexpr bool IsPicaTriangleTopologyForNormquatGs(
    Renderer3ds::PicaTopology topology) noexcept {
    // DekoPrimitive() maps all four PICA topologies to triangle primitives
    // (TriangleStrip, TriangleFan, or Triangles -- including PICA's
    // GeometryShader topology 3, which NW4C games routinely set on standard
    // triangle lists when no PICA geometry shader is active, and any real PICA
    // GS has already been expanded into TriangleList by the frontend).
    return topology == Renderer3ds::PicaTopology::TriangleList ||
           topology == Renderer3ds::PicaTopology::TriangleStrip ||
           topology == Renderer3ds::PicaTopology::TriangleFan ||
           topology == Renderer3ds::PicaTopology::GeometryShader;
}

// Decides whether a PICA draw should bind the embedded Deko3D geometry shader
// that aligns per-triangle pica_normquat hemispheres to vertex 0 before
// rasterization:
//   - 0 (Off): never bind
//   - 1 (Auto, default): bind on uncanonicalized lit triangle draws and any
//     lit bump-mapped triangle draw (bumpTextureSlotMask != 0)
//   - 2 (BumpOnly): bind only on lit bump-mapped triangle draws
//   - 3 (AllLit): bind on all lit triangle draws
// Requires a real color-shaded non-UI non-outline lit triangle draw.
//
// Why a lit PICA draw bound (or skipped) that geometry shader. One reason per
// lit draw; None for draws that never rasterize a lit pica_normquat (no color
// shader / position-only vertex stage, depth-only, 2D UI, unlit, glyph
// outline).
enum class PicaNormquatGsReason : uint8_t {
    None = 0,
    // Geometry shader bound:
    Forced,  // AllLit mode put it on a canonicalized non-bump draw that Auto would have skipped
    Bump,    // bump/tangent-mapped lit draw (bumpTextureSlotMask != 0); kept by Auto, BumpOnly and AllLit
    Uncanon, // non-bump lit draw whose vertex shader did not canonicalize pica_normquat
    // Geometry shader skipped:
    SkippedCanon,       // non-bump lit draw whose vertex shader canonicalized pica_normquat
    SkippedOff,         // the configured mode suppressed it: Off (or no GS loaded), an unknown mode, or
                        // BumpOnly on an uncanonicalized non-bump draw that Auto would have bound
    SkippedNonTriangle, // topology the geometry shader cannot consume
};

[[nodiscard]] constexpr bool PicaNormquatGsReasonBindsShader(PicaNormquatGsReason reason) noexcept {
    return reason == PicaNormquatGsReason::Forced || reason == PicaNormquatGsReason::Bump ||
           reason == PicaNormquatGsReason::Uncanon;
}

// Classifies one draw. The single source of truth behind
// ShouldUsePicaNormquatAlignGeometryShader() and PicaNormquatGsCensus.
//
// Audit of the Auto-mode Uncanon class, i.e. non-bump lit draws that still pay
// for the geometry shader although the title enables
// CanonicalizeVertexNormalQuaternion (the default):
//   1. normquatCanonicalized is GfxNativePicaDrawView::NormquatCanonicalized:
//      the per-draw canonicalize_normquat vertex uniform the bridge packs from
//      ShouldCanonicalizePicaVertexNormalQuaternion(). There is no separate
//      per-shader "vertex shader canonicalizes" flag that could fall out of
//      sync with it. Under the title flag the frontend keys and builds every
//      full vertex stage with kShaderDialectCanonicalizeNormquat (runtime
//      generation, warm DKSH lookup, blueprint, PICA-GS passthrough stage; the
//      Switch precompiler follows the title flag and host packs emit both
//      dialects), and the uniform alone gates the canonicalization per draw.
//      No draw lands in Uncanon because of a runtime/precompiled shader-variant
//      mismatch.
//   2. With the title flag on, a non-bump lit draw is Uncanon only when:
//      (a) its lighting consumes the interpolated tangent (environment config
//          8 with an enabled CosinePhi LUT sampler, see
//          PicaLightingProgramNeedsTangent()). The canonical quaternion keeps
//          the normal only, so canonicalizing would corrupt the tangent;
//      (b) the lighting program selects a bump mode but no bump texture slot
//          0..2 is reported (procedural unit 3, or no lighting detail): really
//          a bump draw, counted here because bumpTextureSlotMask == 0;
//      (c) neither a lighting program revision nor lighting feature detail is
//          available, so tangent use cannot be disproved.
//      Each needs the hemisphere alignment that fixed the real-hardware
//      bump-map crease seams, and (a)/(c) could only shed the geometry shader
//      through a new tangent-preserving vertex variant, which would force a
//      shader-cache rebuild. So there is no safe zero-rebuild reduction of
//      Uncanon; the census exists to show on device how much it costs.
//   3. Upgrader pre-canonicalization fallback (older v2..v11 shader packs):
//      when a canonicalizing vertex stage is missing from the pack,
//      ResolvePicaStage() binds the pre-canonicalization fallback vertex stage
//      (until the primary finishes compiling, or permanently if compiling is
//      disabled/fails). That stage ignores canonicalize_normquat while
//      NormquatCanonicalized stays true, so PicaStageEntry propagates
//      UsedPreCanonFallback through PicaProgram into
//      vertexStageUsedPreCanonFallback here, treating the draw as
//      uncanonicalized (Uncanon) so the alignment GS stays bound with zero
//      lighting seams and no shader-pack rebuild.
[[nodiscard]] constexpr PicaNormquatGsReason ClassifyPicaNormquatAlignGeometryShader(
    uint8_t mode, bool noColorShader, bool depthOnly, bool is2dUi,
    bool fragmentLightingEnabled, bool normquatCanonicalized,
    uint8_t bumpTextureSlotMask, Renderer3ds::PicaTopology topology,
    float glyphOutline = 0.0F,
    bool vertexStageUsedPreCanonFallback = false) noexcept {
    if (noColorShader || depthOnly || is2dUi || !fragmentLightingEnabled || !(glyphOutline == 0.0F)) {
        return PicaNormquatGsReason::None;
    }
    if (mode == kDeko3dNormquatGsModeOff) {
        return PicaNormquatGsReason::SkippedOff;
    }
    if (!IsPicaTriangleTopologyForNormquatGs(topology)) {
        return PicaNormquatGsReason::SkippedNonTriangle;
    }
    // Bump-mapped draws keep the alignment in every enabled mode.
    if ((bumpTextureSlotMask & 0x07U) != 0U) {
        return (mode == kDeko3dNormquatGsModeAuto || mode == kDeko3dNormquatGsModeBumpOnly ||
                mode == kDeko3dNormquatGsModeAllLit)
                   ? PicaNormquatGsReason::Bump
                   : PicaNormquatGsReason::SkippedOff;
    }
    const bool effectiveNormquatCanonicalized =
        normquatCanonicalized && !vertexStageUsedPreCanonFallback;
    switch (mode) {
        case kDeko3dNormquatGsModeAuto:
            return effectiveNormquatCanonicalized ? PicaNormquatGsReason::SkippedCanon : PicaNormquatGsReason::Uncanon;
        case kDeko3dNormquatGsModeBumpOnly:
            return effectiveNormquatCanonicalized ? PicaNormquatGsReason::SkippedCanon
                                                  : PicaNormquatGsReason::SkippedOff;
        case kDeko3dNormquatGsModeAllLit:
            return effectiveNormquatCanonicalized ? PicaNormquatGsReason::Forced : PicaNormquatGsReason::Uncanon;
        default:
            return PicaNormquatGsReason::SkippedOff;
    }
}

[[nodiscard]] constexpr bool ShouldUsePicaNormquatAlignGeometryShader(
    uint8_t mode, bool noColorShader, bool depthOnly, bool is2dUi,
    bool fragmentLightingEnabled, bool normquatCanonicalized,
    uint8_t bumpTextureSlotMask, Renderer3ds::PicaTopology topology,
    float glyphOutline = 0.0F,
    bool vertexStageUsedPreCanonFallback = false) noexcept {
    return PicaNormquatGsReasonBindsShader(ClassifyPicaNormquatAlignGeometryShader(
        mode, noColorShader, depthOnly, is2dUi, fragmentLightingEnabled, normquatCanonicalized,
        bumpTextureSlotMask, topology, glyphOutline, vertexStageUsedPreCanonFallback));
}

// Per-reason census of the normquat-alignment geometry shader decision on lit
// draws (deko3d.txt "pica census").
struct PicaNormquatGsCensus {
    uint64_t Forced = 0U;
    uint64_t Bump = 0U;
    uint64_t Uncanon = 0U;
    uint64_t SkippedCanon = 0U;
    uint64_t SkippedOff = 0U;
    uint64_t SkippedNonTriangle = 0U;

    // Draws that bound the geometry shader.
    [[nodiscard]] constexpr uint64_t Bound() const noexcept { return Forced + Bump + Uncanon; }

    // Lit draws that went without it.
    [[nodiscard]] constexpr uint64_t Skipped() const noexcept {
        return SkippedCanon + SkippedOff + SkippedNonTriangle;
    }

    // Accounts for one ClassifyPicaNormquatAlignGeometryShader() result.
    constexpr void NoteDraw(PicaNormquatGsReason reason) noexcept {
        switch (reason) {
        case PicaNormquatGsReason::Forced: ++Forced; break;
        case PicaNormquatGsReason::Bump: ++Bump; break;
        case PicaNormquatGsReason::Uncanon: ++Uncanon; break;
        case PicaNormquatGsReason::SkippedCanon: ++SkippedCanon; break;
        case PicaNormquatGsReason::SkippedOff: ++SkippedOff; break;
        case PicaNormquatGsReason::SkippedNonTriangle: ++SkippedNonTriangle; break;
        case PicaNormquatGsReason::None: break;
        }
    }
};

// Parses config/deko3d_depth_bias_fold (first line, case-insensitive):
//   "0" / "off" / "false" / "no" / "disable" / "disabled" -> 0 (off)
//   absent / empty / "1" / "on" / "true" / "yes" / "fold" -> 1 (fold + drop ZCULL barrier, default)
//   "2" / "barrier" / "keep_barrier" -> 2 (fold + keep ZCULL barrier for A/B)
[[nodiscard]] constexpr uint8_t ParseDeko3dDepthBiasFoldConfig(
    bool filePresent, std::string_view text) noexcept {
    if (!filePresent) {
        return kDefaultDeko3dDepthBiasFoldMode;
    }
    std::string_view line = TrimAsciiWhitespace(text);
    const size_t newline = line.find_first_of("\r\n");
    if (newline != std::string_view::npos) {
        line = TrimAsciiWhitespace(line.substr(0U, newline));
    }
    if (line.empty()) {
        return kDefaultDeko3dDepthBiasFoldMode;
    }
    const auto is = [&](std::string_view token) noexcept -> bool {
        if (line.size() != token.size()) {
            return false;
        }
        for (size_t i = 0U; i < token.size(); ++i) {
            const char c = line[i];
            const char lower = (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
            if (lower != token[i]) {
                return false;
            }
        }
        return true;
    };
    if (is("2") || is("barrier") || is("keep_barrier")) {
        return 2U;
    }
    if (is("0") || is("off") || is("false") || is("no") || is("disable") || is("disabled")) {
        return 0U;
    }
    if (is("1") || is("on") || is("true") || is("yes") || is("enable") || is("enabled") || is("fold")) {
        return 1U;
    }
    return kDefaultDeko3dDepthBiasFoldMode;
}

// Parses config/deko3d_depth_bias_scale (default 0.5F, GM20B Z24 calibrated;
// finite non-zero float in [-16, 16]).
[[nodiscard]] inline float ParseDeko3dDepthBiasScaleConfig(
    bool filePresent, std::string_view text) noexcept {
    if (!filePresent) {
        return kDefaultDeko3dDepthBiasScale;
    }
    std::string_view line = TrimAsciiWhitespace(text);
    const size_t newline = line.find_first_of("\r\n");
    if (newline != std::string_view::npos) {
        line = TrimAsciiWhitespace(line.substr(0U, newline));
    }
    if (line.empty() || line.size() >= 64U) {
        return kDefaultDeko3dDepthBiasScale;
    }
    char buf[64]{};
    std::memcpy(buf, line.data(), line.size());
    char* endPtr = nullptr;
    const float parsed = std::strtof(buf, &endPtr);
    if (endPtr == buf || !std::isfinite(parsed) || parsed == 0.0F || std::fabs(parsed) > 16.0F) {
        return kDefaultDeko3dDepthBiasScale;
    }
    return parsed;
}

// Formats a compact ParseExtraFragmentStateLine-compatible PICA register string
// directly from PicaDrawView on fragment shader pack misses (pure, host-tested).
[[nodiscard]] inline std::string FormatFragmentPackMissRegs(
    const Renderer3ds::PicaDrawView* draw, std::string_view canonical, bool explicitDepth = false) {
    if (draw == nullptr) {
        return {};
    }
    std::string out;
    out.reserve(256U);
    char buf[48];
    const auto emitReg = [&](uint32_t reg, uint32_t val) {
        std::snprintf(buf, sizeof(buf), "%03x=%x", reg, val);
        if (!out.empty()) {
            out.push_back(' ');
        }
        out.append(buf);
    };
    uint32_t reg080 = 0U;
    uint8_t tex0Type = 0U;
    for (const auto& tex : draw->Textures) {
        if (tex.Slot < 3U && tex.Width != 0U && tex.Height != 0U) {
            reg080 |= (1U << tex.Slot);
            if (tex.Slot == 0U) {
                tex0Type = tex.NativeType;
            }
        }
    }
    if (canonical.find("pica_tex2_coord1") != std::string_view::npos ||
        canonical.find("texture(pica_tex2, pica_texcoord1") != std::string_view::npos ||
        canonical.find("pica_sample_tex2(pica_texcoord1") != std::string_view::npos) {
        reg080 |= (1U << 13U);
    }
    emitReg(0x080U, reg080);
    const bool lit = draw->FragmentLightingEnabled ||
                     draw->FragmentFeatures.FragmentLightingEnabled ||
                     canonical.find("pica_primary_fragment") != std::string_view::npos ||
                     canonical.find("pica_lighting_normal") != std::string_view::npos ||
                     canonical.find("pica_lighting_lut_lookup") != std::string_view::npos ||
                     canonical.find("pica_lighting_lut_unsigned") != std::string_view::npos ||
                     canonical.find("pica_lighting_lut_signed") != std::string_view::npos;
    if (lit) {
        emitReg(0x08FU, 1U);
    }
    uint32_t reg0E0 = (draw->TevProgram != nullptr) ? (draw->TevProgram->Control[0] & 0xFF00U) : 0U;
    const bool fogActive = draw->FogEnabled ||
                           draw->FragmentFeatures.FogEnabled ||
                           canonical.find("pica_fog") != std::string_view::npos ||
                           canonical.find("fog_index") != std::string_view::npos ||
                           canonical.find("fog_entry") != std::string_view::npos ||
                           canonical.find("fog_factor") != std::string_view::npos ||
                           canonical.find("fragment_uniforms.fog_lut[") != std::string_view::npos ||
                           canonical.find("texelFetch(fog_lut") != std::string_view::npos ||
                           canonical.find("mix(fragment_uniforms.fog_color") != std::string_view::npos ||
                           canonical.find("mix(fog_color") != std::string_view::npos;
    if (fogActive) {
        reg0E0 |= 5U;
        if (draw->FragmentFeatures.FogFlip ||
            canonical.find("1.0 - pica_depth") != std::string_view::npos ||
            canonical.find("fog_flip") != std::string_view::npos) {
            reg0E0 |= (1U << 16U);
        }
    }
    if (reg0E0 != 0U) {
        emitReg(0x0E0U, reg0E0);
    }
    const uint32_t reg100 = static_cast<uint32_t>(draw->FragmentOperationMode) & 3U;
    if (reg100 != 0U) {
        emitReg(0x100U, reg100);
    }
    const uint32_t alphaCompareBits = static_cast<uint32_t>(draw->AlphaCompare) & 7U;
    if (draw->AlphaTestEnabled || alphaCompareBits != 0U) {
        const uint32_t reg104 = (draw->AlphaTestEnabled ? 1U : 0U) | (alphaCompareBits << 4U) |
                                (static_cast<uint32_t>(draw->AlphaReference) << 8U);
        emitReg(0x104U, reg104);
    }
    if (draw->TevProgram != nullptr) {
        constexpr std::array<uint32_t, 6> kStageBases = {0x0C0U, 0x0C8U, 0x0D0U, 0x0D8U, 0x0F0U, 0x0F8U};
        for (size_t i = 0U; i < kStageBases.size(); ++i) {
            const uint32_t base = kStageBases[i];
            const auto& words = draw->TevProgram->Stages[i];
            emitReg(base + 0U, words[0]);
            if (words[1] != 0U) emitReg(base + 1U, words[1]);
            if (words[2] != 0U) emitReg(base + 2U, words[2]);
            if (words[3] != 0U) emitReg(base + 4U, words[3]);
        }
    }
    if (tex0Type != 0U) {
        std::snprintf(buf, sizeof(buf), " tex0_type=%u", static_cast<unsigned>(tex0Type));
        out.append(buf);
    }
    if ((draw->ColorWriteMask & 0x0FU) != 0x0FU) {
        std::snprintf(buf, sizeof(buf), " color_mask=0x%x", static_cast<unsigned>(draw->ColorWriteMask & 0x0FU));
        out.append(buf);
    }
    if (draw->FramebufferColorFormat != 0U) {
        std::snprintf(buf, sizeof(buf), " color_format=%u", static_cast<unsigned>(draw->FramebufferColorFormat));
        out.append(buf);
    }
    if (!draw->DepthWriteEnabled) {
        out.append(" depth_write=0");
    }
    if (explicitDepth) {
        out.append(" explicit_depth=1");
    }
    return out;
}

// ---- two-pass early-Z alpha-cutout prepass (config/deko3d_cutout_prepass) ---
//
// A lit, depth-writing alpha cutout runs its whole fragment stage (lighting
// and every TEV stage) late-Z, because its `discard` must come before the
// depth write. The two-pass prepass splits such a draw:
//   pass 1: the AlphaOnlyDiscard stage (BuildPicaAlphaOnlyDiscardFragmentSource,
//           gfx_deko3d_shader_pack.h), color mask 0, the draw's own depth
//           test and depth write. Cheap: alpha only, no lighting.
//   pass 2: the draw's precompiled no-discard early-Z color stage, depth write
//           off, depth compare EQUAL, and the exact 256-entry ROP alpha test
//           (PlanPicaRopAlphaTest) standing in for the `discard`.
// Both passes use the same vertex stage, geometry stage, viewport and depth
// bias, so they rasterize bit-identical depth.
//
// Off by default. The file opts in: empty, "1", "on", "true", "yes",
// "enable", "enabled" (first line, case-insensitive). Anything else, and a
// missing file, keeps every draw single-pass.
[[nodiscard]] constexpr bool ResolveDeko3dCutoutPrepass(bool filePresent, std::string_view text) noexcept {
    if (!filePresent) {
        return false;
    }
    std::string_view line = TrimAsciiWhitespace(text);
    const size_t newline = line.find_first_of("\r\n");
    if (newline != std::string_view::npos) {
        line = TrimAsciiWhitespace(line.substr(0U, newline));
    }
    if (line.empty()) {
        return true;
    }
    const auto is = [&](std::string_view token) noexcept -> bool {
        if (line.size() != token.size()) {
            return false;
        }
        for (size_t i = 0U; i < token.size(); ++i) {
            const char c = line[i];
            const char lower = (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
            if (lower != token[i]) {
                return false;
            }
        }
        return true;
    };
    return is("1") || is("on") || is("true") || is("yes") || is("enable") || is("enabled");
}

// Whether a canonical no-discard fragment stage writes the alpha the PICA
// alpha test looks at (combiner_output.a, unrounded) to the color output, so
// the ROP alpha test of pass 2 kills what the `discard` of pass 1 killed. A
// stage that forces alpha to 1.0 or byte-rounds it does not qualify, and
// neither does an unknown (empty) text.
[[nodiscard]] constexpr bool PicaNoDiscardFragmentKeepsTestAlpha(std::string_view canonical) noexcept {
    constexpr size_t npos = std::string_view::npos;
    if (canonical.empty() || canonical.find("discard") != npos || canonical.find("gl_FragDepth") != npos) {
        return false;
    }
    return canonical.find("    pica_color = vec4(combiner_output.rgb, combiner_output.a);\n") != npos ||
           canonical.find("    pica_color = vec4(byteround3(combiner_output.rgb), combiner_output.a);\n") != npos;
}

// Why a depth-writing alpha cutout was split in two passes (or was not). One
// reason per candidate draw; None for a draw that is no candidate: no color
// shader, no effective alpha test (off, Always, or proven always-pass), no
// depth buffer, or no depth write.
enum class PicaCutoutTwoPassReason : uint8_t {
    None = 0,
    TwoPass,          // split: depth-only alpha pass, then early-Z color pass
    SkippedOff,       // config/deko3d_cutout_prepass is off (the default)
    SkippedUnlit,     // no fragment lighting: the single pass is already cheap
    SkippedProgram,   // uber/unspecialized program, or a stage without discard, with gl_FragDepth or an image store
    SkippedState,     // stencil, blending, a logic op, color mask 0, a fragment operation mode, glyph outline,
                      // or MSAA alpha-to-coverage
    SkippedDepthFunc, // depth compare is not LessOrEqual / GreaterOrEqual (or the depth test is off)
    SkippedAlphaFunc, // alpha compare has no exact ROP threshold (Equal, NotEqual, Never, degenerate references)
    SkippedNoShader,  // the AlphaOnlyDiscard stage or the no-discard color stage is not ready (yet)
};

struct PicaCutoutTwoPassInfo {
    bool Enabled = false;       // config/deko3d_cutout_prepass
    bool NoColorShader = false; // depth-only copy or the empty depth-only fragment stage
    bool HasDepth = false;      // the draw is bound with a depth buffer
    bool DepthTestEnabled = false;
    bool DepthWriteEnabled = false;
    Renderer3ds::PicaCompareFunction DepthCompare = Renderer3ds::PicaCompareFunction::Always;
    bool AlphaTestEnabled = false;
    Renderer3ds::PicaCompareFunction AlphaCompare = Renderer3ds::PicaCompareFunction::Always;
    uint8_t AlphaReference = 0U;
    bool AlphaAlwaysPass = false; // the alpha test is proven always-pass for this draw
    bool FragmentLightingEnabled = false;
    bool ProgramSpecialized = false; // PicaProgramPick::Specialized (not the uber fallback)
    // The draw's own single-pass fragment stage:
    bool ShaderHasDiscard = false;
    bool ShaderWritesFragDepth = false;
    bool ShaderStoresImage = false;
    bool StencilEnabled = false;
    bool BlendEnable = false;
    bool LogicOpIsCopy = false;
    uint8_t ColorMask = 0U;
    uint8_t FragmentOperationMode = 0U;
    bool GlyphOutlineActive = false;
    bool AlphaToCoverage = false;
    bool AllowStrictDepthStencilTag = false; // depth target stencil bit 0x80 is known clean (0)
    bool AlphaOnlyStageReady = false; // pass 1 stage loaded and compatible with the prepared draw resources
    bool ColorStageReady = false;     // pass 2 stage loaded, alpha-preserving and compatible
};

inline constexpr uint8_t kPicaCutoutPass2DkDepthCompareOp = 3U; // DkCompareOp_Equal
inline constexpr uint8_t kPicaCutoutStencilTagBit = 0x80U;

struct PicaCutoutTwoPassPlan {
    bool Use = false;
    bool UseStencilTag = false; // strict Less/Greater: pass 1 tags stencil bit 0x80, pass 2 requires & clears it
    PicaCutoutTwoPassReason Reason = PicaCutoutTwoPassReason::None;
    // Pass 1: color mask 0, depth test + write with the draw's own compare.
    uint8_t Pass1DkDepthCompareOp = 8U; // DkCompareOp_Always
    // Pass 2: the draw's color mask, depth write off.
    uint8_t Pass2DkDepthCompareOp = 8U;
    uint8_t Pass2DkAlphaCompareOp = 8U;
    float Pass2AlphaRef = 0.0F;

    bool operator==(const PicaCutoutTwoPassPlan&) const = default;
};

// Plans one draw. The split is taken only where it is exact:
//   - Depth compare LessOrEqual / GreaterOrEqual. Per pixel, the single pass
//     ends with the depth m = the extreme of the old depth and of the
//     surviving fragments, and with the color of the last surviving fragment
//     at depth m. Pass 1 leaves the same m, and pass 2 (EQUAL, alpha test)
//     passes exactly the surviving fragments at depth m, in the same order.
//     With a strict compare an equal depth that was already in the buffer
//     would pass EQUAL although the single pass rejects it: not split.
//   - Pass 2 keeps an alpha test. A killed fragment that is coplanar with a
//     surviving one (or with an earlier pass of the same mesh) would pass
//     EQUAL otherwise. Only compares with an exact ROP threshold are split.
//   - No stencil (its ops would run twice), no blending or logic op (the
//     single pass blends every passing fragment, pass 2 only the last), no
//     alpha-to-coverage (pass 1 writes alpha 0), no fragment operation mode,
//     no gl_FragDepth, no image store.
[[nodiscard]] inline PicaCutoutTwoPassPlan PlanPicaCutoutTwoPass(const PicaCutoutTwoPassInfo& info) noexcept {
    using C = Renderer3ds::PicaCompareFunction;
    using R = PicaCutoutTwoPassReason;
    const auto skipped = [](R reason) noexcept {
        PicaCutoutTwoPassPlan plan;
        plan.Reason = reason;
        return plan;
    };
    const bool effectiveAlphaTest =
        info.AlphaTestEnabled && info.AlphaCompare != C::Always && !info.AlphaAlwaysPass;
    if (info.NoColorShader || !effectiveAlphaTest || !info.HasDepth || !info.DepthWriteEnabled) {
        return skipped(R::None);
    }
    if (!info.Enabled) {
        return skipped(R::SkippedOff);
    }
    if (!info.FragmentLightingEnabled) {
        return skipped(R::SkippedUnlit);
    }
    if (!info.ProgramSpecialized || !info.ShaderHasDiscard || info.ShaderWritesFragDepth ||
        info.ShaderStoresImage) {
        return skipped(R::SkippedProgram);
    }
    if (info.StencilEnabled || info.BlendEnable || !info.LogicOpIsCopy || info.ColorMask == 0U ||
        info.FragmentOperationMode != 0U || info.GlyphOutlineActive || info.AlphaToCoverage) {
        return skipped(R::SkippedState);
    }
    uint8_t pass1DepthCompare = 8U;
    bool useStencilTag = false;
    if (info.DepthTestEnabled && info.DepthCompare == C::LessOrEqual) {
        pass1DepthCompare = 4U; // DkCompareOp_Lequal
    } else if (info.DepthTestEnabled && info.DepthCompare == C::GreaterOrEqual) {
        pass1DepthCompare = 7U; // DkCompareOp_Gequal
    } else if (info.DepthTestEnabled && info.AllowStrictDepthStencilTag &&
               info.DepthCompare == C::Less) {
        // Strict Less with clean stencil bit 0x80: pass 1 writes depth + sets
        // stencil bit 0x80 (Fail/DepthFail=Keep -> zero ZCULL hazard), and
        // pass 2 tests Depth=Equal + StencilEqual(0x80) with StencilPassOp=Zero
        // so prior-draw Z-ties are rejected and intra-draw coplanar ties match
        // single-pass Less while leaving stencil bit 0x80 cleared to 0.
        pass1DepthCompare = 2U; // DkCompareOp_Less
        useStencilTag = true;
    } else if (info.DepthTestEnabled && info.AllowStrictDepthStencilTag &&
               info.DepthCompare == C::Greater) {
        pass1DepthCompare = 5U; // DkCompareOp_Greater
        useStencilTag = true;
    } else {
        return skipped(R::SkippedDepthFunc);
    }
    // Pass 2 is a read-only-Z draw of a no-discard stage: the ROP alpha test.
    const PicaRopAlphaTestPlan rop = PlanPicaRopAlphaTest(
        /*shaderHasNoDiscard=*/true, /*alphaTestEnabled=*/true, info.AlphaCompare, info.AlphaReference,
        /*depthWriteEnabled=*/false, /*stencilWrites=*/false, /*fragmentOperationMode=*/0U,
        /*alphaZeroDropActive=*/false);
    if (!rop.HandledByRop ||
        (rop.DkAlphaCompareOp != 2U /* Less */ && rop.DkAlphaCompareOp != 7U /* Gequal */)) {
        return skipped(R::SkippedAlphaFunc);
    }
    if (!info.AlphaOnlyStageReady || !info.ColorStageReady) {
        return skipped(R::SkippedNoShader);
    }
    PicaCutoutTwoPassPlan plan;
    plan.Use = true;
    plan.UseStencilTag = useStencilTag;
    plan.Reason = R::TwoPass;
    plan.Pass1DkDepthCompareOp = pass1DepthCompare;
    plan.Pass2DkDepthCompareOp = kPicaCutoutPass2DkDepthCompareOp;
    plan.Pass2DkAlphaCompareOp = rop.DkAlphaCompareOp;
    plan.Pass2AlphaRef = rop.AlphaRef;
    return plan;
}

// Dry-run eligibility check for two-pass cutout prepass (ignores Enabled and
// stage readiness so logs/deko3d.txt reports how many draws would qualify when
// config/deko3d_cutout_prepass is off).
[[nodiscard]] inline PicaCutoutTwoPassReason ClassifyPicaCutoutTwoPassDryRun(
    const PicaCutoutTwoPassInfo& info) noexcept {
    PicaCutoutTwoPassInfo probe = info;
    probe.Enabled = true;
    probe.AlphaOnlyStageReady = true;
    probe.ColorStageReady = true;
    return PlanPicaCutoutTwoPass(probe).Reason;
}

// Per-reason census of the two-pass cutout decision on depth-writing alpha
// cutouts (deko3d.txt "pica census"). With the config off every candidate
// counts as SkippedOff, while DryRunEligible tracks how many of those
// candidates pass every non-shader gate (lit, specialized, state, depth/alpha).
struct PicaCutoutTwoPassCensus {
    uint64_t TwoPass = 0U;
    uint64_t TwoPassVertices = 0U;
    uint64_t SkippedOff = 0U;
    uint64_t DryRunEligible = 0U;
    uint64_t DryRunEligibleVertices = 0U;
    uint64_t SkippedUnlit = 0U;
    uint64_t SkippedProgram = 0U;
    uint64_t SkippedState = 0U;
    uint64_t SkippedDepthFunc = 0U;
    uint64_t SkippedAlphaFunc = 0U;
    uint64_t SkippedNoShader = 0U;

    // Candidates that stayed single-pass.
    [[nodiscard]] constexpr uint64_t Skipped() const noexcept {
        return SkippedOff + SkippedUnlit + SkippedProgram + SkippedState + SkippedDepthFunc + SkippedAlphaFunc +
               SkippedNoShader;
    }

    // Depth-writing alpha cutouts seen.
    [[nodiscard]] constexpr uint64_t Candidates() const noexcept { return TwoPass + Skipped(); }

    // Accounts for one PlanPicaCutoutTwoPass() result.
    constexpr void NoteDraw(PicaCutoutTwoPassReason reason, uint64_t vertexCount = 0U,
                            bool dryRunEligible = false) noexcept {
        switch (reason) {
        case PicaCutoutTwoPassReason::TwoPass:
            ++TwoPass;
            TwoPassVertices += vertexCount;
            break;
        case PicaCutoutTwoPassReason::SkippedOff:
            ++SkippedOff;
            if (dryRunEligible) {
                ++DryRunEligible;
                DryRunEligibleVertices += vertexCount;
            }
            break;
        case PicaCutoutTwoPassReason::SkippedUnlit: ++SkippedUnlit; break;
        case PicaCutoutTwoPassReason::SkippedProgram: ++SkippedProgram; break;
        case PicaCutoutTwoPassReason::SkippedState: ++SkippedState; break;
        case PicaCutoutTwoPassReason::SkippedDepthFunc: ++SkippedDepthFunc; break;
        case PicaCutoutTwoPassReason::SkippedAlphaFunc: ++SkippedAlphaFunc; break;
        case PicaCutoutTwoPassReason::SkippedNoShader: ++SkippedNoShader; break;
        case PicaCutoutTwoPassReason::None: break;
        }
    }
};

// ---------------------------------------------------------------------------
// Wave C3: redundant per-draw state elision of RecordPicaDraw.
//
// Every dkCmdBufBind* / dkCmdBufSet* of the draw path costs CPU on the render
// thread and words in the command chunk. What follows are the pure parts of
// the draw state cache: canonical state keys (two draws share a key exactly
// when they bind the same hardware state) and slot planners that rebind only
// the vertex-buffer / texture slots whose contents changed.
// ---------------------------------------------------------------------------

// A run of consecutive binding slots [First, First + Count).
struct PicaSlotRun {
    uint32_t First = 0U;
    uint32_t Count = 0U;
    [[nodiscard]] constexpr bool operator==(const PicaSlotRun&) const noexcept = default;
};

// Takes the lowest run of consecutive set bits out of a dirty-slot mask.
// Count == 0 when the mask is empty.
[[nodiscard]] constexpr PicaSlotRun TakePicaLowestSlotRun(uint32_t& mask) noexcept {
    if (mask == 0U) {
        return {};
    }
    const auto first = static_cast<uint32_t>(std::countr_zero(mask));
    const auto count = static_cast<uint32_t>(std::countr_one(mask >> first));
    const uint32_t runBits = count >= 32U ? ~uint32_t{0} : ((uint32_t{1} << count) - 1U);
    mask &= ~(runBits << first);
    return {first, count};
}

// The smallest span of slots that covers every slot whose wanted value differs
// from the bound one (one bind call: the per-call overhead outweighs a gap).
// Everything when the bound values are unknown, nothing when all slots match.
template <typename T, size_t N>
[[nodiscard]] constexpr PicaSlotRun PlanPicaSlotSpanRebind(bool boundValid, const std::array<T, N>& bound,
                                                           const std::array<T, N>& wanted) noexcept {
    if (!boundValid) {
        return {0U, static_cast<uint32_t>(N)};
    }
    size_t first = 0U;
    while (first < N && bound[first] == wanted[first]) {
        ++first;
    }
    if (first == N) {
        return {};
    }
    size_t last = N - 1U;
    while (last > first && bound[last] == wanted[last]) {
        --last;
    }
    return {static_cast<uint32_t>(first), static_cast<uint32_t>(last - first + 1U)};
}

struct PicaBufferExtentKey {
    uint64_t Addr = 0U;
    uint32_t Size = 0U;
    [[nodiscard]] constexpr bool operator==(const PicaBufferExtentKey&) const noexcept = default;
};

// What dkCmdBufBindVtxBuffers left in each vertex-buffer slot. A slot keeps its
// address and size until it is bound again, so only the slots that differ go
// into the command buffer (the constant-attribute slot and a re-used stream do
// not). A default-constructed cache knows nothing: every slot rebinds.
struct PicaVertexExtentCache {
    uint32_t ValidMask = 0U;
    std::array<PicaBufferExtentKey, kPicaVertexAttributeCount> Slots{};

    // Something else bound vertex buffers; nothing is known any more.
    constexpr void Invalidate() noexcept { ValidMask = 0U; }

    // Bit i set: slot i of wanted[0 .. wantedCount) has to be bound.
    // TExtent is DkBufExtents on the console ({addr, size}).
    template <typename TExtent>
    [[nodiscard]] constexpr uint32_t PlanRebindMask(const TExtent* wanted, uint32_t wantedCount) const noexcept {
        const uint32_t count = std::min<uint32_t>(wantedCount, kPicaVertexAttributeCount);
        uint32_t dirty = 0U;
        for (uint32_t slot = 0U; slot < count; ++slot) {
            const bool same = ((ValidMask >> slot) & 1U) != 0U && Slots[slot].Addr == wanted[slot].addr &&
                              Slots[slot].Size == wanted[slot].size;
            if (!same) {
                dirty |= uint32_t{1} << slot;
            }
        }
        return dirty;
    }

    // The slots of boundMask now hold wanted[slot].
    template <typename TExtent>
    constexpr void NoteBound(const TExtent* wanted, uint32_t boundMask) noexcept {
        boundMask &= (uint32_t{1} << kPicaVertexAttributeCount) - 1U;
        for (uint32_t rest = boundMask; rest != 0U; rest &= rest - 1U) {
            const auto slot = static_cast<uint32_t>(std::countr_zero(rest));
            Slots[slot].Addr = wanted[slot].addr;
            Slots[slot].Size = wanted[slot].size;
        }
        ValidMask |= boundMask;
    }

    // Slots [0 .. count) were all bound to wanted (an unconditional bind).
    template <typename TExtent>
    constexpr void NoteAllBound(const TExtent* wanted, uint32_t count) noexcept {
        const uint32_t clamped = std::min<uint32_t>(count, kPicaVertexAttributeCount);
        NoteBound(wanted, (uint32_t{1} << clamped) - 1U);
    }
};

// ---- Wave C4: the binds C3 left paired, per-address or outside the cache ----

// The viewport dkCmdBufSetViewports last wrote, as bit patterns. It lives in
// the one function every viewport goes through (ApplyDkViewport), so it is what
// the hardware holds no matter which path set it: a path that forgets to
// invalidate cannot leave a stale viewport behind, and a viewport that is
// already in place is not written again. Bit patterns, not float compares:
// -0.0 after +0.0 is written again, a repeated NaN is not.
struct PicaViewportEmitCache {
    bool Valid = false;
    std::array<uint32_t, 6> Bits{};

    // The command stream may hold another viewport now (new frame, state reset).
    constexpr void Invalidate() noexcept { Valid = false; }

    // True: this viewport has to be written, and counts as written from now on.
    // False: it is the viewport already in place.
    [[nodiscard]] constexpr bool ShouldEmit(float x, float y, float width, float height, float nearZ,
                                            float farZ) noexcept {
        const std::array<uint32_t, 6> want = {std::bit_cast<uint32_t>(x),      std::bit_cast<uint32_t>(y),
                                              std::bit_cast<uint32_t>(width),  std::bit_cast<uint32_t>(height),
                                              std::bit_cast<uint32_t>(nearZ),  std::bit_cast<uint32_t>(farZ)};
        if (Valid && want == Bits) {
            return false;
        }
        Bits = want;
        Valid = true;
        return true;
    }
};

// dkCmdBufBindVtxAttribState and dkCmdBufBindVtxBufferState write disjoint
// state (attribute formats / buffer strides and divisors), so each is bound
// only when its own half changed. Two layouts that differ in one half (same
// strides with other attribute formats or constant-attribute mapping, or the
// reverse) no longer rebind the half they share.
struct PicaVertexInputRebindPlan {
    bool BindAttribs = true;
    bool BindBuffers = true;
    [[nodiscard]] constexpr bool operator==(const PicaVertexInputRebindPlan&) const noexcept = default;
};

// boundValid: the cache knows both halves. attribsEqual: all attribute states
// match. sameBufferCount / buffersEqual: the buffer-state call has the same
// count and the same first `count` entries.
[[nodiscard]] constexpr PicaVertexInputRebindPlan PlanPicaVertexInputRebind(bool boundValid, bool attribsEqual,
                                                                            bool sameBufferCount,
                                                                            bool buffersEqual) noexcept {
    if (!boundValid) {
        return {true, true};
    }
    return {!attribsEqual, !sameBufferCount || !buffersEqual};
}

// dkCmdBufBindIdxBuffer takes an address and no size, and dkCmdBufDrawIndexed
// reads index firstIndex + i at address + (firstIndex + i) * indexSize. A draw
// whose indices sit at or above the bound address, a whole number of indices
// away, reads the same bytes through firstIndex without a new bind; streamed
// indices move up with every draw, so most indexed draws qualify. First index
// plus count stays within kPicaIndexBaseReuseMaxIndex.
inline constexpr uint64_t kPicaIndexBaseReuseMaxIndex = 0x0FFFFFFFU;

struct PicaIndexBindPlan {
    bool Rebind = true;       // dkCmdBufBindIdxBuffer(format, wantAddr); the base becomes wantAddr
    uint32_t FirstIndex = 0U; // firstIndex of dkCmdBufDrawIndexed
    [[nodiscard]] constexpr bool operator==(const PicaIndexBindPlan&) const noexcept = default;
};

[[nodiscard]] constexpr bool PicaIndexBlocksMatch(uint64_t boundBlockBase, uint64_t wantBlockBase,
                                                  uint64_t invalidAddr) noexcept {
    return boundBlockBase != invalidAddr && wantBlockBase != invalidAddr &&
           boundBlockBase == wantBlockBase;
}

// reuseEnabled false is the pre-C4 rule: rebind unless address, format, and
// owning DkMemBlock are the bound ones, firstIndex 0. indexSize is the size of
// one index in bytes. sameBlock must be false whenever the bound base and
// wantAddr belong to different DkMemBlocks (e.g. per-frame stream ring vs a
// geometry slab, or two distinct geometry slabs) so firstIndex never crosses
// a DkMemBlock allocation boundary.
[[nodiscard]] constexpr PicaIndexBindPlan PlanPicaIndexBind(bool reuseEnabled, bool boundValid, uint64_t boundBase,
                                                            bool sameFormat, uint64_t wantAddr, uint32_t indexSize,
                                                            uint32_t indexCount, bool sameBlock = true) noexcept {
    if (!boundValid || !sameFormat || !sameBlock) {
        return {true, 0U};
    }
    if (wantAddr == boundBase) {
        return {false, 0U};
    }
    if (!reuseEnabled || indexSize == 0U || wantAddr < boundBase) {
        return {true, 0U};
    }
    const uint64_t deltaBytes = wantAddr - boundBase;
    if (deltaBytes % indexSize != 0U) {
        return {true, 0U};
    }
    const uint64_t firstIndex = deltaBytes / indexSize;
    if (firstIndex > kPicaIndexBaseReuseMaxIndex || indexCount > kPicaIndexBaseReuseMaxIndex - firstIndex) {
        return {true, 0U};
    }
    return {false, static_cast<uint32_t>(firstIndex)};
}

// config/deko3d_index_base_reuse: on unless the file starts with '0' (hardware
// A/B of PlanPicaIndexBind against one bind per index address).
[[nodiscard]] constexpr bool ResolveDeko3dIndexBaseReuse(bool filePresent, std::string_view text) noexcept {
    if (!filePresent) {
        return true;
    }
    for (const char c : text) {
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
            continue;
        }
        return c != '0';
    }
    return true;
}

// Key of dkCmdBufBindBlendState: the two equations and four factors, one byte
// each (the PICA enumerators; their Dk translation is a function of them).
[[nodiscard]] constexpr uint64_t PackPicaBlendStateKey(uint8_t equationRgb, uint8_t equationAlpha,
                                                       uint8_t sourceRgb, uint8_t destRgb, uint8_t sourceAlpha,
                                                       uint8_t destAlpha) noexcept {
    return static_cast<uint64_t>(equationRgb) | (static_cast<uint64_t>(equationAlpha) << 8U) |
           (static_cast<uint64_t>(sourceRgb) << 16U) | (static_cast<uint64_t>(destRgb) << 24U) |
           (static_cast<uint64_t>(sourceAlpha) << 32U) | (static_cast<uint64_t>(destAlpha) << 40U);
}

// Key of dkCmdBufBindColorState. A blending draw leaves DkColorState::logicOp
// at its default, so the logic op of the draw is not part of its state: two
// blending draws that differ only there bind the same DkColorState.
[[nodiscard]] constexpr uint32_t PackPicaColorStateKey(bool blendEnable, uint8_t dkLogicOp,
                                                       uint8_t dkAlphaCompareOp) noexcept {
    return (blendEnable ? 1U : 0U) | (blendEnable ? 0U : (static_cast<uint32_t>(dkLogicOp) << 8U)) |
           (static_cast<uint32_t>(dkAlphaCompareOp) << 16U);
}

inline constexpr uint8_t kPicaDkCompareOpAlways = 8U; // DkCompareOp_Always

struct PicaDepthStencilStateInfo {
    bool DepthTestEnable = false;  // DkDepthStencilState::depthTestEnable of the draw
    bool DepthWriteEnable = false;
    uint8_t DkDepthCompareOp = kPicaDkCompareOpAlways;
    bool StencilEnable = false;
    // PICA enumerators (the Dk ops are a function of them); read only when StencilEnable.
    uint8_t StencilFail = 0U;
    uint8_t StencilDepthFail = 0U;
    uint8_t StencilPass = 0U;
    uint8_t StencilCompare = 0U;
};

// The DkDepthStencilState to bind and its cache key.
struct PicaDepthStencilStatePlan {
    bool DepthTestEnable = false;
    bool DepthWriteEnable = false;
    uint8_t DkDepthCompareOp = kPicaDkCompareOpAlways;
    bool StencilEnable = false;
    uint64_t Key = 0U;
};

// Canonical depth/stencil state. Without the depth test there is no depth
// write and no depth comparison (RecordPicaDraw only gets there with no depth
// target, or with both already off), so those two collapse to write off and
// ALWAYS: draws that differ only in them share one key and do not rebind.
// The stencil ops are part of the key only while the stencil test is on.
[[nodiscard]] constexpr PicaDepthStencilStatePlan PlanPicaDepthStencilState(
    const PicaDepthStencilStateInfo& info) noexcept {
    PicaDepthStencilStatePlan plan{};
    plan.DepthTestEnable = info.DepthTestEnable;
    plan.DepthWriteEnable = info.DepthTestEnable && info.DepthWriteEnable;
    plan.DkDepthCompareOp = info.DepthTestEnable ? info.DkDepthCompareOp : kPicaDkCompareOpAlways;
    plan.StencilEnable = info.StencilEnable;
    plan.Key = (plan.DepthTestEnable ? 1ULL : 0ULL) | (plan.DepthWriteEnable ? 2ULL : 0ULL) |
               (static_cast<uint64_t>(plan.DkDepthCompareOp) << 2U) | (plan.StencilEnable ? (1ULL << 10U) : 0ULL);
    if (plan.StencilEnable) {
        plan.Key |= (static_cast<uint64_t>(info.StencilFail) << 16U) |
                    (static_cast<uint64_t>(info.StencilDepthFail) << 24U) |
                    (static_cast<uint64_t>(info.StencilPass) << 32U) |
                    (static_cast<uint64_t>(info.StencilCompare) << 40U);
    }
    return plan;
}

// ---- Wave C5: uniform buffer binds and uniform stream reuse -----------------
//
// A PICA draw binds two uniform buffers: the vertex block (DkStage_Vertex,
// slot 0) and the fragment block (DkStage_Fragment, slot 4). Both are keyed
// by the stream address the block was written to, so equal blocks have to
// reach the same address before a bind can be left out. Three pieces:
//
//   PicaUniformBindSlot          what dkCmdBufBindUniformBuffer last wrote to
//                                one (stage, slot); an equal (address, bytes)
//                                pair is not written again.
//   PicaUniformStreamReuseCache  owned copies of the blocks streamed without a
//                                frame-stable source pointer (blocks built in
//                                scratch storage), which no other cache keeps.
//   PicaConstantStreamCache      the stream address of data that is the same
//                                bytes on every use.
//
// None of them hashes anything. A reuse is decided by comparing every byte
// that was sent (or, for the bind slot, the full address and size), so two
// different blocks can never be taken for each other.

// The buffer bound to one uniform buffer slot of one shader stage. Everything
// else that binds the slot (UI, post, a solid helper pipeline) must call
// Invalidate() or rebind what the slot says.
struct PicaUniformBindSlot {
    bool Valid = false;
    uint64_t Gpu = 0U;
    uint32_t Bytes = 0U;

    // True when (gpu, bytes) has to be written; the slot then holds the pair.
    [[nodiscard]] constexpr bool ShouldBind(uint64_t gpu, uint32_t bytes) noexcept {
        if (Valid && Gpu == gpu && Bytes == bytes) {
            return false;
        }
        Valid = true;
        Gpu = gpu;
        Bytes = bytes;
        return true;
    }

    constexpr void Invalidate() noexcept { Valid = false; }
};

// Where constant data (the same bytes on every use, guaranteed by the caller)
// was streamed. A stream address is only good for the device frame it was
// handed out in, so the frame is part of the key; `gpuOut` is written on a
// hit only.
struct PicaConstantStreamCache {
    bool Valid = false;
    uint64_t Frame = 0U;
    uint64_t Gpu = 0U;
    uint32_t Bytes = 0U;

    [[nodiscard]] constexpr bool Find(uint64_t frame, uint32_t bytes, uint64_t& gpuOut) const noexcept {
        if (!Valid || Frame != frame || Bytes != bytes) {
            return false;
        }
        gpuOut = Gpu;
        return true;
    }

    constexpr void Remember(uint64_t frame, uint64_t gpu, uint32_t bytes) noexcept {
        Valid = true;
        Frame = frame;
        Gpu = gpu;
        Bytes = bytes;
    }

    constexpr void Invalidate() noexcept { Valid = false; }
};

// The last `Ways` uniform blocks that were streamed from a source that does
// not outlive the draw. Each way owns a copy of the bytes that were sent, so
// nothing here points at caller memory.
//
// Find() reports a block as already streamed only when all of these hold:
//   - same frame (a stream address is not reused within one frame),
//   - same logical block size and same number of sent bytes,
//   - the streamed range is at least as large as the range asked for,
//   - every sent byte equals the owned copy (std::memcmp over `send` bytes).
// The bytes past `send` are not read by the shader stage (uniform trim), and
// they are not compared.
template <size_t MaxBytes = 1664U, size_t Ways = 2U>
class PicaUniformStreamReuseCache {
  public:
    static_assert(MaxBytes >= 1U && MaxBytes <= 0xFFFFFFFFULL && Ways >= 1U && Ways <= 8U);
    using DedupHelper = PicaUniformDedupCache<4U, 1664U>;
    using ProbeWords = DedupHelper::ProbeWords;

    struct Match {
        uint64_t Address = 0U;
        uint32_t BoundSize = 0U;
        bool Found = false;
    };

    void Invalidate() noexcept {
        for (Way& way : mWays) {
            way.Valid = false;
        }
        mMru = 0U;
    }

    [[nodiscard]] Match Find(uint64_t frame, size_t blockBytes, std::span<const uint8_t> bytes, size_t send,
                             uint32_t size, ProbeWords* probesOut = nullptr) noexcept {
        if (send == 0U || send > bytes.size() || send > MaxBytes) {
            return {};
        }
        const ProbeWords probes = DedupHelper::ExtractProbes(bytes.data(), send);
        if (probesOut != nullptr) {
            *probesOut = probes;
        }
        for (size_t index = 0U; index < Ways; ++index) {
            const Way& way = mWays[index];
            if (!way.Valid || way.Frame != frame || way.BlockBytes != blockBytes || way.SentBytes != send ||
                way.BoundSize < size) {
                continue;
            }
            if (send >= 8U) {
                if (way.HeadWord != probes.Head || way.TailWord != probes.Tail) {
                    continue;
                }
                if (send >= 16U && way.MidWord != probes.Mid) {
                    continue;
                }
                if (send >= 88U && way.ProbeWord != probes.Probe) {
                    continue;
                }
            }
            if (!DedupHelper::UniformBytesEqual(way.Payload.data(), bytes.data(), send)) {
                continue;
            }
            mMru = index;
            return {way.Address, way.BoundSize, true};
        }
        return {};
    }

    // `copy` bytes of `bytes` were written to `address` (a range of
    // `boundSize` bytes). Blocks that do not fit a way are not kept.
    void Remember(uint64_t frame, uint64_t address, uint32_t boundSize, size_t blockBytes,
                  std::span<const uint8_t> bytes, size_t copy,
                  const ProbeWords* precomputedProbes = nullptr) noexcept {
        if (copy == 0U || copy > bytes.size() || copy > MaxBytes || copy > boundSize) {
            return;
        }
        // A way that holds nothing usable for this frame goes first, then the
        // way after the most recently used one.
        size_t victim = (mMru + 1U) % Ways;
        for (size_t index = 0U; index < Ways; ++index) {
            if (!mWays[index].Valid || mWays[index].Frame != frame) {
                victim = index;
                break;
            }
        }
        const ProbeWords probes = (precomputedProbes != nullptr && precomputedProbes->Valid)
                                      ? *precomputedProbes
                                      : DedupHelper::ExtractProbes(bytes.data(), copy);
        Way& way = mWays[victim];
        way.Valid = true;
        way.Frame = frame;
        way.Address = address;
        way.BlockBytes = blockBytes;
        way.BoundSize = boundSize;
        way.SentBytes = static_cast<uint32_t>(copy);
        way.HeadWord = probes.Head;
        way.ProbeWord = probes.Probe;
        way.MidWord = probes.Mid;
        way.TailWord = probes.Tail;
        std::memcpy(way.Payload.data(), bytes.data(), copy);
        mMru = victim;
    }

  private:
    struct Way {
        bool Valid = false;
        uint64_t Frame = 0U;
        uint64_t Address = 0U;
        size_t BlockBytes = 0U;
        uint32_t BoundSize = 0U;
        uint32_t SentBytes = 0U;
        uint64_t HeadWord = 0U;
        uint64_t ProbeWord = 0U;
        uint64_t MidWord = 0U;
        uint64_t TailWord = 0U;
        std::array<uint8_t, MaxBytes> Payload{};
    };

    std::array<Way, Ways> mWays{};
    size_t mMru = 0U;
};

// ---- Wave 31A: async block service queue & multi-frame strip upload planner ----

enum class PicaBlockRequestState : uint8_t {
    Invalid = 0U,
    Pending = 1U,
    Ready = 2U,
    Failed = 3U,
};

struct PicaBlockServiceStats {
    uint64_t Requested = 0U;
    uint64_t Completed = 0U;
    uint64_t Failed = 0U;
    uint64_t Abandoned = 0U;
    uint64_t DeferredDestroys = 0U;
    uint64_t DestroysCompleted = 0U;
};

// Thread-safe queue decoupling GPU memory block creation and destruction from
// the main render thread. The mutex is only ever held for O(1) queue/map
// updates (never across dkMemBlockCreate / dkMemBlockDestroy).
//
// Invariants:
//   - Deferred destroys always run ahead of new allocations on the worker so
//     freed address space and heap capacity are reclaimed first.
//   - AbandonBlock on a Pending request before pickup skips allocation entirely;
//     AbandonBlock on an in-flight request instructs CompleteRequest to return
//     false so the worker destroys the block immediately on the background thread;
//     AbandonBlock on a Ready request moves the block into the destroy queue so
//     the caller thread never blocks on block teardown.
//   - DrainRemainingForShutdown collects every queued destroy and unclaimed
//     ready block after the worker thread stops so teardown leaks zero blocks.
template <typename BlockHandle>
class PicaBlockServiceQueue {
  public:
    struct RequestDesc {
        uint64_t Token = 0U;
        uint32_t Bytes = 0U;
        uint32_t Flags = 0U;
        const char* Label = nullptr;
    };

    struct PollResult {
        PicaBlockRequestState State = PicaBlockRequestState::Invalid;
        BlockHandle Block{};
    };

    struct WorkItem {
        enum class Kind : uint8_t { None = 0U, Destroy = 1U, Allocate = 2U };
        Kind Action = Kind::None;
        BlockHandle BlockToDestroy{};
        RequestDesc Alloc{};
    };

    uint64_t RequestBlock(uint32_t bytes, uint32_t flags, const char* label = nullptr) {
        if (bytes == 0U) {
            return 0U;
        }
        uint64_t token = 0U;
        {
            std::lock_guard<std::mutex> lock(mMutex);
            if (mStopped) {
                return 0U;
            }
            token = ++mNextToken;
            if (token == 0U) {
                token = ++mNextToken;
            }
            Entry entry{};
            entry.Desc = {token, bytes, flags, label};
            entry.State = PicaBlockRequestState::Pending;
            mEntries.emplace(token, entry);
            mPendingOrder.push_back(token);
            ++mStats.Requested;
        }
        mCv.notify_one();
        return token;
    }

    PollResult PollBlock(uint64_t token) {
        if (token == 0U) {
            return {PicaBlockRequestState::Invalid, BlockHandle{}};
        }
        std::lock_guard<std::mutex> lock(mMutex);
        const auto it = mEntries.find(token);
        if (it == mEntries.end() || it->second.Abandoned) {
            return {PicaBlockRequestState::Invalid, BlockHandle{}};
        }
        if (it->second.State == PicaBlockRequestState::Pending) {
            return {PicaBlockRequestState::Pending, BlockHandle{}};
        }
        if (it->second.State == PicaBlockRequestState::Ready) {
            BlockHandle block = it->second.Block;
            mEntries.erase(it);
            return {PicaBlockRequestState::Ready, block};
        }
        mEntries.erase(it);
        return {PicaBlockRequestState::Failed, BlockHandle{}};
    }

    void AbandonBlock(uint64_t token) {
        if (token == 0U) {
            return;
        }
        bool notifyWorker = false;
        {
            std::lock_guard<std::mutex> lock(mMutex);
            const auto it = mEntries.find(token);
            if (it == mEntries.end()) {
                return;
            }
            if (it->second.State == PicaBlockRequestState::Ready) {
                if (it->second.Block != BlockHandle{}) {
                    mDestroyQueue.push_back(it->second.Block);
                    ++mStats.DeferredDestroys;
                    notifyWorker = true;
                }
                ++mStats.Abandoned;
                mEntries.erase(it);
            } else if (it->second.State == PicaBlockRequestState::Failed) {
                mEntries.erase(it);
            } else if (!it->second.Abandoned) {
                it->second.Abandoned = true;
                ++mStats.Abandoned;
                if (!it->second.InFlight) {
                    // Worker will skip this token when popping mPendingOrder.
                    notifyWorker = true;
                }
            }
        }
        if (notifyWorker) {
            mCv.notify_one();
        }
    }

    void DeferDestroy(BlockHandle block) {
        if (block == BlockHandle{}) {
            return;
        }
        {
            std::lock_guard<std::mutex> lock(mMutex);
            mDestroyQueue.push_back(block);
            ++mStats.DeferredDestroys;
        }
        mCv.notify_one();
    }

    bool TryPopWork(WorkItem& out) {
        std::lock_guard<std::mutex> lock(mMutex);
        return PopWorkLocked(out);
    }

    bool WaitForWork(WorkItem& out) {
        std::unique_lock<std::mutex> lock(mMutex);
        while (true) {
            if (PopWorkLocked(out)) {
                return true;
            }
            if (mStopped) {
                out = {};
                return false;
            }
            mCv.wait(lock);
        }
    }

    // Called by the worker after allocating a block for `token`.
    // Returns true if the queue stored the result; returns false if the request
    // was abandoned or stopped while in flight, in which case the worker MUST
    // immediately destroy `block` (if non-null) and call NoteDestroyCompleted().
    bool CompleteRequest(uint64_t token, BlockHandle block) {
        std::lock_guard<std::mutex> lock(mMutex);
        const auto it = mEntries.find(token);
        if (it == mEntries.end()) {
            if (block != BlockHandle{}) {
                ++mStats.DeferredDestroys;
            }
            return false;
        }
        if (it->second.Abandoned || mStopped) {
            mEntries.erase(it);
            if (block != BlockHandle{}) {
                ++mStats.DeferredDestroys;
            }
            return false;
        }
        it->second.InFlight = false;
        if (block != BlockHandle{}) {
            it->second.State = PicaBlockRequestState::Ready;
            it->second.Block = block;
            ++mStats.Completed;
        } else {
            it->second.State = PicaBlockRequestState::Failed;
            ++mStats.Failed;
        }
        return true;
    }

    void NoteDestroyCompleted() {
        std::lock_guard<std::mutex> lock(mMutex);
        ++mStats.DestroysCompleted;
    }

    void RequestStop() {
        {
            std::lock_guard<std::mutex> lock(mMutex);
            mStopped = true;
        }
        mCv.notify_all();
    }

    void DrainRemainingForShutdown(std::vector<BlockHandle>& blocksToDestroy) {
        std::lock_guard<std::mutex> lock(mMutex);
        while (!mDestroyQueue.empty()) {
            if (mDestroyQueue.front() != BlockHandle{}) {
                blocksToDestroy.push_back(mDestroyQueue.front());
            }
            mDestroyQueue.pop_front();
        }
        for (auto& [token, entry] : mEntries) {
            (void)token;
            if (entry.State == PicaBlockRequestState::Ready && entry.Block != BlockHandle{}) {
                blocksToDestroy.push_back(entry.Block);
            }
        }
        mEntries.clear();
        mPendingOrder.clear();
    }

    void Reset() {
        std::lock_guard<std::mutex> lock(mMutex);
        mStopped = false;
        mEntries.clear();
        mPendingOrder.clear();
        mDestroyQueue.clear();
        mStats = {};
    }

    [[nodiscard]] PicaBlockServiceStats Stats() const {
        std::lock_guard<std::mutex> lock(mMutex);
        return mStats;
    }

    [[nodiscard]] size_t PendingDestroyCount() const {
        std::lock_guard<std::mutex> lock(mMutex);
        return mDestroyQueue.size();
    }

    [[nodiscard]] size_t ActiveRequestCount() const {
        std::lock_guard<std::mutex> lock(mMutex);
        return mEntries.size();
    }

  private:
    struct Entry {
        RequestDesc Desc{};
        PicaBlockRequestState State = PicaBlockRequestState::Pending;
        BlockHandle Block{};
        bool InFlight = false;
        bool Abandoned = false;
    };

    bool PopWorkLocked(WorkItem& out) {
        out = {};
        if (!mDestroyQueue.empty()) {
            out.Action = WorkItem::Kind::Destroy;
            out.BlockToDestroy = mDestroyQueue.front();
            mDestroyQueue.pop_front();
            return true;
        }
        while (!mPendingOrder.empty()) {
            const uint64_t token = mPendingOrder.front();
            mPendingOrder.pop_front();
            const auto it = mEntries.find(token);
            if (it == mEntries.end()) {
                continue;
            }
            if (it->second.Abandoned || mStopped) {
                mEntries.erase(it);
                continue;
            }
            it->second.InFlight = true;
            out.Action = WorkItem::Kind::Allocate;
            out.Alloc = it->second.Desc;
            return true;
        }
        return false;
    }

    mutable std::mutex mMutex;
    std::condition_variable mCv;
    std::unordered_map<uint64_t, Entry> mEntries;
    std::deque<uint64_t> mPendingOrder;
    std::deque<BlockHandle> mDestroyQueue;
    uint64_t mNextToken = 0U;
    bool mStopped = false;
    PicaBlockServiceStats mStats{};
};

// Large replacement textures (>= 512x512 or >= 512 KiB staged) stream via
// bounded horizontal row strips into a reusable staging ring; small textures
// (< 512 KiB and smaller than 512x512, e.g. UI icons / small sprites) stay on
// the immediate single-shot upload path so UI renders on Frame 1.
inline constexpr uint32_t kPicaStripUploadMinDim = 512U;
inline constexpr uint64_t kPicaStripUploadMinBytes = 512ULL << 10;
// Non-2D-UI 3D world HD textures route to the async strip ring starting at
// 256 KiB so seamless live overworld crossings never stack synchronous
// mid-size uploads and slab allocations onto a single render-thread frame.
inline constexpr uint64_t kPicaWorldStripUploadMinBytes = 256ULL << 10;
inline constexpr uint32_t kPicaStripUploadBaseRows = 256U;
inline constexpr uint32_t kPicaStripStagingSlotBytes = 2U << 20;
inline constexpr uint32_t kPicaStripStagingRingSlots = 3U;
inline constexpr uint32_t kPicaStripStagingAlignment = 256U;
inline constexpr uint64_t kPicaStripFrameBudgetNs = 1'000'000ULL;
inline constexpr uint64_t kPicaStripFrameBoostBudgetNs = 2'000'000ULL;
inline constexpr uint64_t kPicaStripFrameCurtainBudgetNs = 8'000'000ULL;
inline constexpr uint32_t kPicaStripMaxLargeStripsPerFrame = 2U;
inline constexpr uint32_t kPicaStripMaxLargeStripsBoost = 4U;
inline constexpr uint32_t kPicaStripMaxLargeStripsCurtain = 16U;
inline constexpr uint32_t kPicaStripLargeStripBytes = 512U << 10;
inline constexpr uint32_t kPicaStripMaxTotalStripsPerFrame = 16U;
inline constexpr uint64_t kPicaStripAbandonIdleFrames = 180U;
inline constexpr size_t kPicaMaxPendingStripUploads = 8U;

// True when a replacement texture requires CPU-side render-thread RGBA8
// expansion (either for render-thread color transform or for non-zero border
// color on swizzled R8/RG8 formats where image-view swizzle overrides border
// channels on Maxwell). Rgba8 and BC1/BC3/BC7 never need RGBA8 expansion for
// nonZeroBorder because their sampler border color works natively.
[[nodiscard]] constexpr bool NeedsPicaReplacementRgba8Expansion(
    bool isBlockCompressed, bool isRgba8,
    bool runRenderThreadColorTransform, bool nonZeroBorder) noexcept {
    return !isBlockCompressed && !isRgba8 &&
           (runRenderThreadColorTransform || nonZeroBorder);
}

// Single source of truth shared by mPreUploadedReplacements adoption AND
// ShouldUsePicaStripReplacementUpload: both must agree so a completed async
// strip upload can never be rejected on adoption and re-enqueued infinitely.
[[nodiscard]] constexpr bool CanUsePicaPreUploadedOrStripReplacement(
    bool runRenderThreadColorTransform, bool expandToRgba8) noexcept {
    return !runRenderThreadColorTransform && !expandToRgba8;
}

[[nodiscard]] constexpr bool CanAdoptPicaPreUploadedReplacement(
    uint64_t preGeneration, uint64_t replGeneration,
    uint8_t preFormat, uint8_t replFormat,
    uint32_t preWidth, uint32_t replWidth,
    uint32_t preHeight, uint32_t replHeight,
    uint32_t preLevels, uint32_t expectedLevels,
    bool preColorTransformApplied, bool replColorTransformApplied,
    bool runRenderThreadColorTransform, bool expandToRgba8) noexcept {
    return CanUsePicaPreUploadedOrStripReplacement(runRenderThreadColorTransform, expandToRgba8) &&
           preGeneration == replGeneration &&
           preFormat == replFormat &&
           preWidth == replWidth &&
           preHeight == replHeight &&
           preLevels == expectedLevels &&
           preColorTransformApplied == replColorTransformApplied;
}

[[nodiscard]] constexpr bool ShouldUsePicaStripReplacementUpload(
    uint32_t width, uint32_t height, uint64_t totalStagingBytes,
    bool hasRenderThreadTransform, bool expandToRgba8, uint64_t sourceId,
    bool is2dUi = true) noexcept {
    if (sourceId == 0U || width == 0U || height == 0U || totalStagingBytes == 0U ||
        !CanUsePicaPreUploadedOrStripReplacement(hasRenderThreadTransform, expandToRgba8)) {
        return false;
    }
    const uint64_t minBytes = is2dUi ? kPicaStripUploadMinBytes : kPicaWorldStripUploadMinBytes;
    return totalStagingBytes >= minBytes ||
           (width >= kPicaStripUploadMinDim && height >= kPicaStripUploadMinDim);
}

// During opaque blackouts or transition curtain drains, bypass the 2 MiB/frame
// multi-frame strip queue and upload directly via pooled large staging under
// the expanded 32 MiB / 10 ms per-frame curtain budget so HD room textures
// finish uploading before the curtain lifts.
[[nodiscard]] constexpr bool ShouldBypassPicaStripUploadForCurtain(
    bool curtainDrain, bool curtainHdDrain, bool opaqueBlackout) noexcept {
    return curtainDrain || curtainHdDrain || opaqueBlackout;
}

// Epoch-scoped eviction predicate for unused mPreUploadedReplacements and
// prewarm strip entries: evicts stale off-camera scene-prewarm textures when
// the active scene epoch advances while never touching boot/UI seeds or
// current-epoch entries.
[[nodiscard]] constexpr bool ShouldEvictPreUploadedReplacementForEpoch(
    bool fromScenePrewarm, uint64_t entrySceneEpoch, uint64_t currentSceneEpoch) noexcept {
    return fromScenePrewarm && entrySceneEpoch != 0U && entrySceneEpoch != currentSceneEpoch;
}

// Non-scene boot/UI prewarm entries (e.g. Title / File Select seeds) must only
// be pre-uploaded once per pack generation (tracked in mPreUploadAttemptedSourceIds)
// so unused boot seeds that expire after kPreUploadExpireFrames are never
// re-uploaded during later gameplay door transitions or already-resident room
// re-entries. Active scene-epoch entries bypass attempted-sourceId filtering so
// re-entering an evicted room always pre-uploads cleanly.
[[nodiscard]] constexpr bool ShouldSkipAttemptedPreUpload(
    bool isCurrentSceneHash, bool alreadyAttemptedSourceId) noexcept {
    return !isCurrentSceneHash && alreadyAttemptedSourceId;
}

// Long-session VRAM headroom policy for scene-prewarm pre-uploads: once a
// multi-room session fills mTextures near mBudgetBytes, proactively evict the
// oldest unused LRU textures (idle >= kPreUploadEvictMinIdleFrames, never
// touching active/in-flight frames, boot/UI seeds, or destination-scene hashes)
// so curtain and live-trickle pre-uploads keep working across long sessions.
inline constexpr uint64_t kPreUploadMinHeadroomBytes = 8ULL << 20;
inline constexpr uint64_t kPreUploadEvictMinIdleFrames = 30U;
inline constexpr uint64_t kPreUploadCurtainEvictHeadroomBytes = 32ULL << 20;
inline constexpr uint64_t kPreUploadTrickleEvictHeadroomBytes = 12ULL << 20;

struct PreUploadVramHeadroomPlan {
    bool NeedsEviction = false;
    uint64_t TargetBudgetBytes = 0U;
    uint64_t MinIdleFrames = kPreUploadEvictMinIdleFrames;
};

[[nodiscard]] constexpr PreUploadVramHeadroomPlan PlanPreUploadVramHeadroom(
    uint64_t currentTextureBytes, uint64_t budgetBytes, uint64_t incomingBytes,
    bool includeScenePrewarm, bool bypassStripQueue) noexcept {
    PreUploadVramHeadroomPlan plan{};
    if (!includeScenePrewarm || budgetBytes <= kPreUploadMinHeadroomBytes) {
        return plan;
    }
    const uint64_t reserve =
        (incomingBytes <= std::numeric_limits<uint64_t>::max() - kPreUploadMinHeadroomBytes)
            ? (incomingBytes + kPreUploadMinHeadroomBytes)
            : std::numeric_limits<uint64_t>::max();
    if (reserve < budgetBytes && currentTextureBytes <= budgetBytes - reserve) {
        return plan;
    }
    const uint64_t trickleFloor =
        (incomingBytes <= std::numeric_limits<uint64_t>::max() - (4ULL << 20))
            ? (incomingBytes + (4ULL << 20))
            : std::numeric_limits<uint64_t>::max();
    const uint64_t desiredCushion =
        bypassStripQueue
            ? (reserve > kPreUploadCurtainEvictHeadroomBytes ? reserve : kPreUploadCurtainEvictHeadroomBytes)
            : (trickleFloor > kPreUploadTrickleEvictHeadroomBytes
                   ? trickleFloor
                   : kPreUploadTrickleEvictHeadroomBytes);
    const uint64_t cappedReserve = reserve < budgetBytes ? reserve : budgetBytes;
    const uint64_t halfBudget = budgetBytes / 2U;
    const uint64_t maxCushion = halfBudget > cappedReserve ? halfBudget : cappedReserve;
    const uint64_t clampedCushion = desiredCushion < maxCushion ? desiredCushion : maxCushion;
    plan.NeedsEviction = true;
    plan.TargetBudgetBytes = budgetBytes > clampedCushion ? (budgetBytes - clampedCushion) : 0U;
    plan.MinIdleFrames = kPreUploadEvictMinIdleFrames;
    return plan;
}

// Collects the oldest idle, non-protected entries from `entries` (a map whose
// values expose `Bytes` and `LastUsedFrame`) until `totalBytes` drops to or
// below `targetBudgetBytes`. Returns total bytes planned for reclamation.
template <typename Map, typename ProtectedFn>
[[nodiscard]] inline uint64_t CollectPreUploadLruEvictions(
    const Map& entries, uint64_t currentFrame, uint64_t totalBytes,
    uint64_t targetBudgetBytes, uint64_t minIdleFrames,
    ProtectedFn&& isProtected, std::vector<typename Map::key_type>& outKeys) {
    outKeys.clear();
    if (totalBytes <= targetBudgetBytes) {
        return 0U;
    }
    std::vector<std::pair<uint64_t, const typename Map::value_type*>> candidates;
    candidates.reserve(entries.size());
    for (const auto& entry : entries) {
        const uint64_t lastUsed = entry.second.LastUsedFrame;
        const uint64_t idleFrames = currentFrame > lastUsed ? (currentFrame - lastUsed) : 0U;
        if (idleFrames < minIdleFrames || entry.second.Bytes == 0U ||
            isProtected(entry.first, entry.second)) {
            continue;
        }
        candidates.emplace_back(lastUsed, &entry);
    }
    if (candidates.empty()) {
        return 0U;
    }
    std::sort(candidates.begin(), candidates.end(),
              [](const auto& a, const auto& b) noexcept { return a.first < b.first; });
    uint64_t remaining = totalBytes;
    uint64_t freed = 0U;
    for (const auto& [lastUsed, entry] : candidates) {
        (void)lastUsed;
        if (remaining <= targetBudgetBytes) {
            break;
        }
        outKeys.push_back(entry->first);
        const uint64_t dec = std::min(remaining, entry->second.Bytes);
        remaining -= dec;
        freed += dec;
    }
    return freed;
}

// Zero-hitch live-gameplay VRAM trickle budgets for off-camera scene-prewarm
// textures that finish decoding during seamless transitions or after a black
// curtain lifts. Large textures route through the non-hitching strip queue
// (bypassStripQueue=false) strictly when both CPU and GPU have headroom.
inline constexpr uint64_t kLiveScenePrewarmTrickleBudgetNs = 600'000ULL;
inline constexpr uint64_t kLiveScenePrewarmTrickleBytesPerFrame = 2ULL << 20;
inline constexpr uint64_t kLiveScenePrewarmTrickleMaxPriorUploadNs = 400'000ULL;
inline constexpr uint64_t kLiveScenePrewarmTrickleMaxGpuBusyNs = 12'500'000ULL;
inline constexpr size_t kLiveScenePrewarmTrickleMaxPendingStrips = 2U;

[[nodiscard]] constexpr bool ShouldRunLiveScenePrewarmTrickle(
    bool curtainPreupload,
    uint64_t readyRevision,
    uint64_t lastTrickledRevision,
    uint64_t priorFrameUploadNs,
    bool replacementUploadDeferredThisFrame,
    uint64_t recentGpuBusyNs,
    size_t pendingStripUploadsCount) noexcept {
    if (curtainPreupload || readyRevision == 0U || readyRevision == lastTrickledRevision) {
        return false;
    }
    if (replacementUploadDeferredThisFrame ||
        priorFrameUploadNs >= kLiveScenePrewarmTrickleMaxPriorUploadNs) {
        return false;
    }
    if (recentGpuBusyNs > kLiveScenePrewarmTrickleMaxGpuBusyNs) {
        return false;
    }
    return pendingStripUploadsCount < kLiveScenePrewarmTrickleMaxPendingStrips;
}

// Computes the horizontal strip height (in texel rows) for a single mip level:
//   - Always <= baseStripRows (default 256) and sized so one strip fits in
//     maxStripBytes (default 2 MiB, >= 1 row or >= 4 rows for BC).
//   - Always a non-zero multiple of 4 rows for 4x4 block-compressed formats
//     (BC1/BC3/BC7/ETC2), matching the 7/7 bit-exact strip_copy_probe pattern
//     verified on GM20B Tegra X1 silicon.
[[nodiscard]] inline uint32_t ComputePicaMipStripHeight(
    uint32_t mipWidth, uint32_t mipHeight, bool isBlockCompressed, uint32_t elemBytes,
    uint32_t baseStripRows = kPicaStripUploadBaseRows,
    uint32_t maxStripBytes = kPicaStripStagingSlotBytes) noexcept {
    if (mipWidth == 0U || mipHeight == 0U || elemBytes == 0U) {
        return 0U;
    }
    const uint64_t rowStride = isBlockCompressed
                                   ? (((static_cast<uint64_t>(mipWidth) + 3ULL) / 4ULL) *
                                      static_cast<uint64_t>(elemBytes))
                                   : (static_cast<uint64_t>(mipWidth) * static_cast<uint64_t>(elemBytes));
    if (rowStride == 0U) {
        return 0U;
    }
    uint32_t stripRows = std::max<uint32_t>(isBlockCompressed ? 4U : 1U, baseStripRows);
    if (isBlockCompressed) {
        stripRows = (stripRows + 3U) & ~3U;
        const uint64_t maxBlockRows =
            std::max<uint64_t>(1ULL, static_cast<uint64_t>(maxStripBytes) / rowStride);
        const uint64_t maxPixelRows = maxBlockRows * 4ULL;
        if (static_cast<uint64_t>(stripRows) > maxPixelRows) {
            stripRows = static_cast<uint32_t>(maxPixelRows);
        }
    } else {
        const uint64_t maxPixelRows =
            std::max<uint64_t>(1ULL, static_cast<uint64_t>(maxStripBytes) / rowStride);
        if (static_cast<uint64_t>(stripRows) > maxPixelRows) {
            stripRows = static_cast<uint32_t>(maxPixelRows);
        }
    }
    return std::max<uint32_t>(isBlockCompressed ? 4U : 1U, stripRows);
}

struct PicaTextureStripSlice {
    uint32_t MipLevel = 0U;
    uint32_t MipWidth = 0U;
    uint32_t MipHeight = 0U;
    uint32_t YOffset = 0U;
    uint32_t Height = 0U;
    uint32_t SrcByteOffset = 0U;
    uint32_t ByteSize = 0U;
    uint32_t RowStride = 0U;
    bool IsLastOfMip = false;
    bool IsFinalStrip = false;
};

enum class PicaStripUploadPhase : uint8_t {
    WaitingForBlock = 0U,
    WaitingForSlab = 1U,
    Uploading = 2U,
    Completed = 3U,
    Abandoned = 4U,
    Failed = 5U,
};

struct PicaStripUploadCursor {
    uint32_t BaseWidth = 0U;
    uint32_t BaseHeight = 0U;
    uint32_t MipLevels = 0U;
    uint32_t ElemBytes = 0U;
    bool IsBlockCompressed = false;
    uint32_t BaseStripRows = kPicaStripUploadBaseRows;
    uint32_t MaxStripBytes = kPicaStripStagingSlotBytes;

    uint32_t NextMip = 0U;
    uint32_t NextY = 0U;
    uint32_t StripsSubmitted = 0U;
    uint64_t BytesUploaded = 0U;
    bool Completed = false;

    bool Init(uint32_t width, uint32_t height, uint32_t mipLevels, bool isBlockCompressed,
              uint32_t elemBytes, uint32_t baseStripRows = kPicaStripUploadBaseRows,
              uint32_t maxStripBytes = kPicaStripStagingSlotBytes) noexcept {
        if (width == 0U || height == 0U || mipLevels == 0U || mipLevels > kMaxPicaMipLevels ||
            elemBytes == 0U || maxStripBytes == 0U) {
            *this = {};
            return false;
        }
        if (isBlockCompressed && elemBytes != 8U && elemBytes != 16U) {
            *this = {};
            return false;
        }
        if (!isBlockCompressed && elemBytes != 1U && elemBytes != 2U && elemBytes != 4U) {
            *this = {};
            return false;
        }
        BaseWidth = width;
        BaseHeight = height;
        MipLevels = mipLevels;
        ElemBytes = elemBytes;
        IsBlockCompressed = isBlockCompressed;
        BaseStripRows = std::max<uint32_t>(isBlockCompressed ? 4U : 1U, baseStripRows);
        MaxStripBytes = maxStripBytes;
        NextMip = 0U;
        NextY = 0U;
        StripsSubmitted = 0U;
        BytesUploaded = 0U;
        Completed = false;
        return true;
    }

    [[nodiscard]] bool PeekNextStrip(PicaTextureStripSlice& out) const noexcept {
        out = {};
        if (Completed || MipLevels == 0U || NextMip >= MipLevels || BaseWidth == 0U || BaseHeight == 0U) {
            return false;
        }
        const uint32_t mw = std::max<uint32_t>(1U, BaseWidth >> NextMip);
        const uint32_t mh = std::max<uint32_t>(1U, BaseHeight >> NextMip);
        if (NextY >= mh) {
            return false;
        }
        const uint64_t rowStride64 =
            IsBlockCompressed
                ? (((static_cast<uint64_t>(mw) + 3ULL) / 4ULL) * static_cast<uint64_t>(ElemBytes))
                : (static_cast<uint64_t>(mw) * static_cast<uint64_t>(ElemBytes));
        const uint32_t stripH =
            ComputePicaMipStripHeight(mw, mh, IsBlockCompressed, ElemBytes, BaseStripRows, MaxStripBytes);
        if (rowStride64 == 0U || rowStride64 > UINT32_MAX || stripH == 0U) {
            return false;
        }
        const uint32_t sh = std::min<uint32_t>(stripH, mh - NextY);
        const uint64_t srcRowIndex = IsBlockCompressed ? (static_cast<uint64_t>(NextY) / 4ULL)
                                                       : static_cast<uint64_t>(NextY);
        const uint64_t stripRowCount = IsBlockCompressed ? ((static_cast<uint64_t>(sh) + 3ULL) / 4ULL)
                                                         : static_cast<uint64_t>(sh);
        const uint64_t srcOffset64 = srcRowIndex * rowStride64;
        const uint64_t byteSize64 = stripRowCount * rowStride64;
        if (srcOffset64 > UINT32_MAX || byteSize64 == 0U || byteSize64 > UINT32_MAX) {
            return false;
        }
        out.MipLevel = NextMip;
        out.MipWidth = mw;
        out.MipHeight = mh;
        out.YOffset = NextY;
        out.Height = sh;
        out.SrcByteOffset = static_cast<uint32_t>(srcOffset64);
        out.ByteSize = static_cast<uint32_t>(byteSize64);
        out.RowStride = static_cast<uint32_t>(rowStride64);
        out.IsLastOfMip = (NextY + sh >= mh);
        out.IsFinalStrip = out.IsLastOfMip && (NextMip + 1U >= MipLevels);
        return true;
    }

    void CommitStrip(const PicaTextureStripSlice& strip) noexcept {
        if (Completed) {
            return;
        }
        ++StripsSubmitted;
        BytesUploaded += strip.ByteSize;
        if (strip.IsLastOfMip) {
            ++NextMip;
            NextY = 0U;
            if (NextMip >= MipLevels) {
                Completed = true;
            }
        } else {
            NextY = strip.YOffset + strip.Height;
        }
    }

    // Strictly false until every strip of every mip level has been committed so
    // no half-uploaded texture is ever published to the descriptor table.
    [[nodiscard]] bool IsReadyToPublish() const noexcept { return Completed; }
};

struct PicaStripFrameBudget {
    uint64_t MaxNs = kPicaStripFrameBudgetNs;
    uint32_t MaxBytes = kPicaStripStagingSlotBytes;
    uint32_t MaxLargeStrips = kPicaStripMaxLargeStripsPerFrame;
    uint32_t MaxTotalStrips = kPicaStripMaxTotalStripsPerFrame;
    uint32_t LargeStripBytes = kPicaStripLargeStripBytes;
    uint32_t Alignment = kPicaStripStagingAlignment;

    uint64_t UsedNs = 0U;
    uint32_t UsedBytes = 0U;
    uint32_t LargeStripsDone = 0U;
    uint32_t TotalStripsDone = 0U;

    void Reset(bool boosted = false, uint64_t customMaxNs = 0U, uint32_t customMaxBytes = 0U,
               uint32_t initialUsedBytes = 0U, uint32_t customMaxLargeStrips = 0U) noexcept {
        MaxNs = customMaxNs != 0U ? customMaxNs
                                  : (boosted ? kPicaStripFrameBoostBudgetNs : kPicaStripFrameBudgetNs);
        MaxBytes = customMaxBytes != 0U ? customMaxBytes : kPicaStripStagingSlotBytes;
        MaxLargeStrips = customMaxLargeStrips != 0U
                             ? customMaxLargeStrips
                             : (boosted ? kPicaStripMaxLargeStripsBoost : kPicaStripMaxLargeStripsPerFrame);
        MaxTotalStrips = boosted ? (kPicaStripMaxTotalStripsPerFrame * 2U) : kPicaStripMaxTotalStripsPerFrame;
        UsedNs = 0U;
        UsedBytes = initialUsedBytes;
        LargeStripsDone = 0U;
        TotalStripsDone = 0U;
    }

    [[nodiscard]] bool CanRecordStrip(uint32_t stripBytes, uint32_t& outAlignedOffset) const noexcept {
        if (stripBytes == 0U || Alignment == 0U) {
            return false;
        }
        const uint64_t aligned = (static_cast<uint64_t>(UsedBytes) + (Alignment - 1U)) &
                                 ~static_cast<uint64_t>(Alignment - 1U);
        if (aligned > MaxBytes || stripBytes > MaxBytes - static_cast<uint32_t>(aligned)) {
            return false;
        }
        if (TotalStripsDone > 0U) {
            if (UsedNs >= MaxNs || TotalStripsDone >= MaxTotalStrips) {
                return false;
            }
            if (stripBytes >= LargeStripBytes && LargeStripsDone >= MaxLargeStrips) {
                return false;
            }
        }
        outAlignedOffset = static_cast<uint32_t>(aligned);
        return true;
    }

    void RecordStrip(uint32_t alignedOffset, uint32_t stripBytes, uint64_t elapsedNs) noexcept {
        UsedBytes = alignedOffset + stripBytes;
        UsedNs += elapsedNs;
        ++TotalStripsDone;
        if (stripBytes >= LargeStripBytes) {
            ++LargeStripsDone;
        }
    }
};

// Tracks multi-frame GPU-safe ownership of the fixed-size strip staging ring
// slots (kPicaStripStagingRingSlots >= kFramesInFlight + 1).
template <uint32_t RingSlots = kPicaStripStagingRingSlots>
class PicaStripStagingRingTracker {
  public:
    static_assert(RingSlots >= 2U);

    void Reset() noexcept {
        for (auto& slot : mSlots) {
            slot = {};
        }
    }

    [[nodiscard]] bool AcquireSlotForFrame(uint64_t frame, uint64_t framesInFlight,
                                           uint32_t& outSlotIndex) noexcept {
        for (uint32_t i = 0U; i < RingSlots; ++i) {
            if (mSlots[i].Used && mSlots[i].LastUsedFrame == frame) {
                outSlotIndex = i;
                return true;
            }
        }
        for (uint32_t i = 0U; i < RingSlots; ++i) {
            if (!mSlots[i].Used || (mSlots[i].LastUsedFrame + framesInFlight <= frame)) {
                mSlots[i].Used = true;
                mSlots[i].LastUsedFrame = frame;
                mSlots[i].UsedBytes = 0U;
                outSlotIndex = i;
                return true;
            }
        }
        return false;
    }

    [[nodiscard]] uint32_t SlotUsedBytes(uint32_t slotIndex) const noexcept {
        return slotIndex < RingSlots ? mSlots[slotIndex].UsedBytes : 0U;
    }

    void NoteSlotUsedBytes(uint32_t slotIndex, uint32_t usedBytes) noexcept {
        if (slotIndex < RingSlots) {
            mSlots[slotIndex].UsedBytes = usedBytes;
        }
    }

  private:
    struct SlotState {
        bool Used = false;
        uint64_t LastUsedFrame = 0U;
        uint32_t UsedBytes = 0U;
    };

    std::array<SlotState, RingSlots> mSlots{};
};

// Per-frame cap on async slab destructions queued from PicaResources::Evict()
// so idle-slab expiry never bursts dkMemBlockDestroy calls across Core 1 while
// the render thread allocates or prewarms slabs (eliminating ~100 ms
// gMemBlockMutex priority-inversion spikes).
inline constexpr uint32_t kPicaMaxSlabDestroysPerEvict = 1U;

enum class PicaIdleSlabReclaimAction : uint8_t {
    Keep = 0U,          // busy, within warm reserve/hysteresis, or destroy budget exhausted
    RecycleReady = 1U,  // move empty slab directly into warm ready pool (0 kernel ioctls)
    DeferDestroy = 2U,  // queue async ReleaseMemBlock (<= kPicaMaxSlabDestroysPerEvict/frame)
};

[[nodiscard]] constexpr PicaIdleSlabReclaimAction PlanPicaIdleSlabReclaim(
    size_t activeSlabs, size_t warmReserve, uint64_t frame, uint64_t emptySinceFrame,
    uint64_t idleFrames, bool inRetired, size_t readyPoolSize, size_t targetReadyPoolSize,
    uint32_t destroysThisFrame,
    uint32_t maxDestroysPerFrame = kPicaMaxSlabDestroysPerEvict) noexcept {
    if (inRetired || activeSlabs <= warmReserve || emptySinceFrame == ~0ULL ||
        frame < emptySinceFrame + idleFrames) {
        return PicaIdleSlabReclaimAction::Keep;
    }
    if (readyPoolSize < targetReadyPoolSize) {
        return PicaIdleSlabReclaimAction::RecycleReady;
    }
    if (destroysThisFrame >= maxDestroysPerFrame) {
        return PicaIdleSlabReclaimAction::Keep;
    }
    return PicaIdleSlabReclaimAction::DeferDestroy;
}

// Low-water mark for proactive background spare image slab allocation:
// pre-request 1 spare slab whenever remaining free space across active slabs
// drops below 25% of total active capacity or below 8 MiB.
inline constexpr uint64_t kPicaSpareImageSlabLowWaterBytes = 8ULL << 20;
inline constexpr uint32_t kPicaSpareImageSlabLowWaterDivisor = 4U;

[[nodiscard]] constexpr bool ShouldPreRequestSpareImageSlab(
    uint64_t activeCapacityBytes, uint64_t activeLiveBytes,
    uint64_t minFreeBytes = kPicaSpareImageSlabLowWaterBytes) noexcept {
    if (activeCapacityBytes == 0U) {
        return false;
    }
    const uint64_t freeBytes =
        activeCapacityBytes > activeLiveBytes ? (activeCapacityBytes - activeLiveBytes) : 0U;
    return freeBytes < minFreeBytes ||
           (freeBytes * kPicaSpareImageSlabLowWaterDivisor) < activeCapacityBytes;
}

// Pure host-testable controller coordinating an active SlabPool with 1
// background-allocated spare slab via PicaBlockServiceQueue::PollBlock so live
// texture bursts adopt the spare non-blocking without stalling in MakeBlock.
template <typename BlockHandle>
class PicaSpareImageSlabController {
  public:
    struct AllocationResult {
        BlockHandle Memory{};
        SlabAllocation Slab{};
        bool AdoptedAsyncSpare = false;
        bool UsedSyncFallback = false;

        [[nodiscard]] bool Valid() const noexcept { return Memory != BlockHandle{} && Slab.Valid(); }
    };

    explicit PicaSpareImageSlabController(
        uint32_t slabBytes = 16U << 20,
        uint64_t lowWaterMinFreeBytes = kPicaSpareImageSlabLowWaterBytes) noexcept
        : mPool(slabBytes), mLowWaterMinFreeBytes(lowWaterMinFreeBytes) {}

    void AddInitialSlab(BlockHandle block, uint32_t slabBytes = 0U) {
        if (block == BlockHandle{}) {
            return;
        }
        const uint32_t effectiveBytes = slabBytes != 0U ? slabBytes : mPool.DefaultSlabBytes();
        const uint32_t idx = mPool.AddSlab(effectiveBytes);
        if (idx < mSlabs.size()) {
            mSlabs[idx] = block;
        } else {
            mSlabs.push_back(block);
        }
    }

    void PollAndPreRequest(PicaBlockServiceQueue<BlockHandle>& service, uint32_t flags,
                           const char* label, bool forceRequest = false) {
        if (mSpareToken != 0U) {
            const auto polled = service.PollBlock(mSpareToken);
            if (polled.State == PicaBlockRequestState::Ready) {
                mSpareToken = 0U;
                if (polled.Block != BlockHandle{}) {
                    if (mReadySpare == BlockHandle{}) {
                        mReadySpare = polled.Block;
                    } else {
                        service.DeferDestroy(polled.Block);
                    }
                }
            } else if (polled.State == PicaBlockRequestState::Failed ||
                       polled.State == PicaBlockRequestState::Invalid) {
                mSpareToken = 0U;
                mSpareFailed = true;
            }
        }
        const bool needSpare =
            forceRequest ||
            ShouldPreRequestSpareImageSlab(mPool.TotalCapacityBytes(), mPool.LiveBytes(),
                                           mLowWaterMinFreeBytes);
        if (!mSpareFailed && mSpareToken == 0U && mReadySpare == BlockHandle{} && needSpare) {
            mSpareToken = service.RequestBlock(mPool.DefaultSlabBytes(), flags, label);
            if (mSpareToken != 0U) {
                ++mLowWaterRequests;
            }
        }
    }

    template <typename SyncMakeFn>
    AllocationResult Allocate(uint32_t bytes, uint32_t alignment,
                              PicaBlockServiceQueue<BlockHandle>& service, uint32_t flags,
                              const char* label, SyncMakeFn&& makeSyncBlock) {
        if (bytes == 0U || bytes > mPool.DefaultSlabBytes()) {
            return {};
        }
        alignment = std::max<uint32_t>(alignment, 256U);
        SlabAllocation alloc = mPool.TryAllocate(bytes, alignment);
        if (alloc.Valid()) {
            PollAndPreRequest(service, flags, label, /*forceRequest=*/false);
            return {mSlabs[alloc.SlabIndex], alloc, /*AdoptedAsyncSpare=*/false,
                    /*UsedSyncFallback=*/false};
        }
        // Active slabs full: poll any in-flight spare non-blocking and adopt it.
        PollAndPreRequest(service, flags, label, /*forceRequest=*/true);
        if (mReadySpare != BlockHandle{}) {
            const BlockHandle adopted = mReadySpare;
            mReadySpare = BlockHandle{};
            const uint32_t idx = mPool.AddSlab(mPool.DefaultSlabBytes());
            if (idx < mSlabs.size()) {
                mSlabs[idx] = adopted;
            } else {
                mSlabs.push_back(adopted);
            }
            ++mAsyncAdoptions;
            alloc = mPool.TryAllocate(bytes, alignment);
            mSpareFailed = false;
            PollAndPreRequest(service, flags, label, /*forceRequest=*/false);
            if (alloc.Valid()) {
                return {mSlabs[alloc.SlabIndex], alloc, /*AdoptedAsyncSpare=*/true,
                        /*UsedSyncFallback=*/false};
            }
        }
        // Fallback: massive burst exhausted active + spare before async finished.
        BlockHandle syncSlab = makeSyncBlock(mPool.DefaultSlabBytes());
        ++mSyncMakeBlocks;
        mSpareFailed = false;
        PollAndPreRequest(service, flags, label, /*forceRequest=*/false);
        if (syncSlab == BlockHandle{}) {
            return {};
        }
        const uint32_t idx = mPool.AddSlab(mPool.DefaultSlabBytes());
        if (idx < mSlabs.size()) {
            mSlabs[idx] = syncSlab;
        } else {
            mSlabs.push_back(syncSlab);
        }
        alloc = mPool.TryAllocate(bytes, alignment);
        if (!alloc.Valid()) {
            return {};
        }
        return {mSlabs[alloc.SlabIndex], alloc, /*AdoptedAsyncSpare=*/false,
                /*UsedSyncFallback=*/true};
    }

    void Free(SlabAllocation alloc) { mPool.Free(alloc); }

    template <typename DestroyFn>
    void Shutdown(PicaBlockServiceQueue<BlockHandle>& service, DestroyFn&& destroyBlock) {
        if (mSpareToken != 0U) {
            service.AbandonBlock(mSpareToken);
            mSpareToken = 0U;
        }
        if (mReadySpare != BlockHandle{}) {
            destroyBlock(mReadySpare);
            mReadySpare = BlockHandle{};
        }
        for (BlockHandle& b : mSlabs) {
            if (b != BlockHandle{}) {
                destroyBlock(b);
                b = BlockHandle{};
            }
        }
        mSlabs.clear();
        mPool.Clear();
        mSpareFailed = false;
    }

    [[nodiscard]] size_t ActiveSlabCount() const noexcept { return mPool.ActiveSlabCount(); }
    [[nodiscard]] uint64_t TotalCapacityBytes() const noexcept { return mPool.TotalCapacityBytes(); }
    [[nodiscard]] uint64_t LiveBytes() const noexcept { return mPool.LiveBytes(); }
    [[nodiscard]] uint64_t FreeBytes() const noexcept { return mPool.FreeBytes(); }
    [[nodiscard]] bool HasReadySpare() const noexcept { return mReadySpare != BlockHandle{}; }
    [[nodiscard]] bool HasInFlightSpare() const noexcept { return mSpareToken != 0U; }
    [[nodiscard]] uint64_t AsyncAdoptionCount() const noexcept { return mAsyncAdoptions; }
    [[nodiscard]] uint64_t SyncMakeBlockCount() const noexcept { return mSyncMakeBlocks; }
    [[nodiscard]] uint64_t LowWaterRequestCount() const noexcept { return mLowWaterRequests; }

  private:
    SlabPool mPool;
    uint64_t mLowWaterMinFreeBytes = kPicaSpareImageSlabLowWaterBytes;
    std::vector<BlockHandle> mSlabs;
    BlockHandle mReadySpare{};
    uint64_t mSpareToken = 0U;
    bool mSpareFailed = false;
    uint64_t mAsyncAdoptions = 0U;
    uint64_t mSyncMakeBlocks = 0U;
    uint64_t mLowWaterRequests = 0U;
};

// Decides whether the background predecode worker should transcode ETC1/ETC1A4
// textures directly into hardware RGB_ETC2 blocks instead of decoding RGBA8.
// Active color-transform hooks that match purely by modern native-byte hash
// (!colorTransformNeedsLegacyHash) check for matches before UploadEtc2 and fall
// through cleanly to RGBA8 only for the small set of matched textures, so
// off-thread ETC2 predecoding remains safe and beneficial for all other textures.
[[nodiscard]] constexpr bool ShouldEnableHardwareEtc2Predecode(
    bool etc2Enabled, bool packBlocksEtc2Predecode, bool colorTransformActive,
    bool colorTransformNeedsLegacyHash, bool uiUpscaleActive,
    bool gpuScaleForceActive) noexcept {
    if (!etc2Enabled || packBlocksEtc2Predecode) {
        return false;
    }
    if (colorTransformActive && colorTransformNeedsLegacyHash) {
        return false;
    }
    return !uiUpscaleActive || gpuScaleForceActive;
}

} // namespace Fast::Deko3d
