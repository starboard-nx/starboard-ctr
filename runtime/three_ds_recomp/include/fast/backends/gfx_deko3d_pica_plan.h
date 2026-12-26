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
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <span>
#include <string_view>
#include <type_traits>
#include <unordered_map>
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

struct PicaSamplerKey {
    bool MinLinear = false;
    bool MagLinear = false;
    PicaMipFilter Mip = PicaMipFilter::None;
    PicaWrap WrapS = PicaWrap::ClampToEdge;
    PicaWrap WrapT = PicaWrap::ClampToEdge;
    int16_t LodBiasRaw = 0; // 1/256 units, as the GL backend's GL_TEXTURE_LOD_BIAS
    uint8_t MinLevel = 0;   // GL_TEXTURE_BASE_LEVEL
    uint8_t MaxLevel = 0;   // GL_TEXTURE_MAX_LEVEL (clamped to the uploaded chain)
    int8_t DrsLodBiasQuarters = 0; // [-3..0]: -0.25 mip steps applied when DRS dips below native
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
                         (static_cast<uint64_t>(static_cast<uint8_t>(key.DrsLodBiasQuarters)) << 42U);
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

// Packs the 2-bit upscale mode (0..3) and 2-bit DRS LOD bias magnitude (0..3)
// into PicaTextureKey::UpscaleMode without growing the 32-byte L1 key.
[[nodiscard]] constexpr uint8_t PackPicaTextureKeyMode(uint8_t upscaleMode, int8_t drsLodBiasQuarters) noexcept {
    const int clamped = std::clamp<int>(drsLodBiasQuarters, static_cast<int>(kPicaMinDrsLodBiasQuarters), 0);
    const uint8_t biasCode = static_cast<uint8_t>(-clamped) & 0x3U;
    return static_cast<uint8_t>((upscaleMode & 0x3U) | (biasCode << 2U));
}

// Hardware anisotropic filtering (config/deko3d_aniso: "0" off, "2"/"4"/"8"/
// "16" a level, anything else the default). Only filtered samplers with a
// mip chain get it: surfaces seen at an angle (ground, walls, the texture
// pack's 4K mip chains) stay sharp instead of blurring to a lower level.
// Point-sampled and single-level samplers (pixel art, render-target copies,
// UI without a chain) keep 1x, and a screen-aligned 2D quad samples the
// same texels with or without it (its footprint is isotropic).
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

[[nodiscard]] constexpr float PicaSamplerMaxAnisotropy(const PicaSamplerKey& key, float level) noexcept {
    if (level <= 1.0F || !key.MinLinear || !key.MagLinear || key.Mip == PicaMipFilter::None ||
        key.MaxLevel <= key.MinLevel) {
        return 1.0F;
    }
    float effective = level < 16.0F ? level : 16.0F;
    // When DRS has lowered resolution to relieve GPU bandwidth, cap anisotropy
    // at 4x (cutting texture-unit fetch amplification in half) while keeping
    // full configured anisotropy at native resolution.
    if (key.DrsLodBiasQuarters < 0 && effective > kPicaDrsMaxAnisotropy) {
        effective = kPicaDrsMaxAnisotropy;
    }
    return effective;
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

// Custom texture-pack replacements upload either a single level or a full
// pre-generated mip chain. Upscaled HD sheets promote Nearest to Linear so
// non-integer scaling does not skip texels, and multi-level replacements
// enable linear mip filtering with non-positive LOD bias for sharp 3D sampling.
[[nodiscard]] constexpr PicaSamplerKey MakePicaReplacementSamplerKey(const Renderer3ds::PicaTextureView& texture,
                                                                     uint32_t replacementWidth,
                                                                     uint32_t replacementHeight,
                                                                     uint32_t replacementMipLevels = 1U,
                                                                     int8_t drsLodBiasQuarters = 0) noexcept {
    const uint32_t mipLevels = std::clamp<uint32_t>(replacementMipLevels, 1U, kMaxPicaMipLevels);
    PicaSamplerKey key = MakePicaSamplerKey(texture, mipLevels);
    if (replacementWidth > texture.Width || replacementHeight > texture.Height) {
        key.MinLinear = true;
        key.MagLinear = true;
    }
    if (mipLevels > 1U) {
        key.Mip = PicaMipFilter::Linear;
        key.MinLevel = 0U;
        key.MaxLevel = static_cast<uint8_t>(mipLevels - 1U);
        // Clamp guest PICA LOD bias (both positive blur and negative sharpen
        // authored for tiny native 3DS textures) to 0 on multi-level HD pack
        // replacements so high-res ground/moss textures never shimmer.
        key.LodBiasRaw = 0;
        key.DrsLodBiasQuarters = static_cast<int8_t>(
            std::clamp<int>(drsLodBiasQuarters, static_cast<int>(kPicaMinDrsLodBiasQuarters), 0));
    }
    return key;
}

// Clamps negative guest fragment_uniforms.texture_lod_bias[slot] lanes to 0.0F
// for texture slots (bits 0..2) bound to multi-level HD pack replacements.
// Native 3DS textures (bit == 0) remain untouched. Returns true iff any lane
// changed and writes the 4 resulting float lanes to patchedOut.
[[nodiscard]] inline bool ClampPicaReplacementFragmentLodBias(
    std::span<const uint8_t> fragmentUniformBytes, uint8_t multiLevelReplacementMask,
    std::array<float, 4>& patchedOut) noexcept {
    if ((multiLevelReplacementMask & 0x7U) == 0U) {
        return false;
    }
    constexpr size_t kOffset = Sm3dl::kPicaPackedFragmentTextureLodBiasOffset;
    if (fragmentUniformBytes.size() < kOffset + sizeof(patchedOut)) {
        return false;
    }
    std::memcpy(patchedOut.data(), fragmentUniformBytes.data() + kOffset, sizeof(patchedOut));
    bool changed = false;
    for (size_t slot = 0U; slot < 3U; ++slot) {
        if ((multiLevelReplacementMask & (1U << slot)) != 0U && patchedOut[slot] < 0.0F) {
            patchedOut[slot] = 0.0F;
            changed = true;
        }
    }
    return changed;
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
// Used to recognize in-place animated/rewritten textures (such as NSMB2's 4 MiB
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
// Large guest VRAM atlases (e.g. NSMB2's animated 1024x1024 ETC1A4 tileset)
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
    if (!ctx.PackActive || ctx.HasSubTileRules) {
        return DirtyTilePackGateDecision::EnterDirtyTileDirect;
    }
    if (!ctx.PackIndexReady) {
        return DirtyTilePackGateDecision::FallbackStandardPackPath;
    }
    if (!ctx.PackHasIndexedTextures || !ctx.PackMayHaveAnyTexture || ctx.QuarantineSkipsLookup) {
        return DirtyTilePackGateDecision::EnterDirtyTileDirect;
    }
    if (ctx.PackModernOnly) {
        return DirtyTilePackGateDecision::ProbeModernThenDirtyTile;
    }
    if (ctx.IsLargeUnmipmappedAtlas || ctx.AddrSeenMutating) {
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
                return slabIndex;
            }
        }
        Slab slab;
        slab.Active = true;
        slab.Capacity = capacity;
        slab.Free.push_back({0U, capacity});
        mSlabs.push_back(std::move(slab));
        ++mActiveSlabs;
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

// config/deko3d_fb_compression: off by default on Tegra X1 Maxwell until
// docked A/B verification passes with all 4 GM20B sync & slab hazards closed.
// - absent / "0" / empty: Off (default).
// - "1": DockedOnly (dedicated top-screen Color + FxaaAlt only when docked;
//   handheld stays uncompressed where real-hardware A/B proved it +0.16 ms slower).
// - "force" / "all" / "2": ForceAll (explicit diagnostic override for handheld A/B).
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
                                                               Deko3dImageSurfaceRole role) noexcept {
    switch (role) {
    case Deko3dImageSurfaceRole::TopScreenDedicatedTarget:
    case Deko3dImageSurfaceRole::TopScreenDedicatedFxaaAlt: {
        if (mode == Deko3dFbCompressionMode::ForceAll) {
            return !abCycleToggled;
        }
        if (!docked) {
            return false;
        }
        const bool base = mode == Deko3dFbCompressionMode::DockedOnly;
        return base != abCycleToggled;
    }
    case Deko3dImageSurfaceRole::MailboxImage:
        return mode == Deko3dFbCompressionMode::ForceAll ||
               (mode == Deko3dFbCompressionMode::DockedOnly && docked);
    case Deko3dImageSurfaceRole::NonTopDedicatedTarget:
    case Deko3dImageSurfaceRole::SharedSlabDisplay:
    case Deko3dImageSurfaceRole::SharedSlabDirectRttSnapshot:
    case Deko3dImageSurfaceRole::SharedSlabCopySurface:
        return false;
    }
    return false;
}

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
// Any frame whose total GPU busy work finishes under 14.0 ms with a normal scanout
// tail fits comfortably inside a 16.67 ms refresh and must not be misclassified as
// GPU-late (which caused single 13 ms transition frames to panic-drop handheld 720p
// to blurry 660p for several seconds despite 0 dropped frames).
constexpr uint64_t kEarlyTailLightFrameBusyCeilingNs = 14'000'000ULL;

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

// ---- early submit and the scene's GPU marks -------------------------------

// config/deko3d_early_submit (and config/deko3d_early_submit_draws):
// Enabled by default (64U) now that Device::Submit() unconditionally drains
// dirty 3D ROP writes with DkBarrier_Full(0U) before dkQueueFlush() and
// GPU-only post-FX barriers never emit un-WFI'd L2Cache invalidation.
// Explicit config files remain supported ("0" off; empty/"1"/"on" -> 64; N -> 4..512).
constexpr uint32_t kEarlySubmitDefaultDraws = 64U;
constexpr uint32_t kEarlySubmitMinDraws = 4U;
constexpr uint32_t kEarlySubmitMaxDraws = 512U;

[[nodiscard]] constexpr uint32_t ParseEarlySubmitDraws(bool present, std::string_view firstLine) noexcept {
    if (!present) {
        return kEarlySubmitDefaultDraws;
    }
    uint64_t value = 0U;
    bool digits = false;
    for (const char c : firstLine) {
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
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

// The comparison cycle and the settings menu turn the switch around: on
// becomes off, and off becomes on with the default part size.
[[nodiscard]] constexpr uint32_t EffectiveEarlySubmitDraws(uint32_t configured, bool toggled) noexcept {
    if (!toggled) {
        return configured;
    }
    return configured != 0U ? 0U : kEarlySubmitDefaultDraws;
}

// Parts per frame are limited. Each submitted list takes control memory of
// the command buffer (32 bytes, 48 when it crosses a command chunk), and
// deko3d's dkCmdBufClear puts back only the newest chunk of control memory
// (1 KiB each): a frame that needs a second chunk would lose the first one
// for good, every frame. 12 parts are 384 to 576 bytes on top of the 150 to
// 250 bytes a frame used before, inside one chunk.
constexpr uint32_t kEarlySubmitMaxPartsPerFrame = 12U;

// Draws per part for this frame: the configured size, or more when the
// previous frame had so many draws that the parts would run out before its
// end (the parts then spread over the whole frame).
[[nodiscard]] constexpr uint32_t EarlySubmitPartDraws(uint32_t configured, uint32_t previousFrameDraws) noexcept {
    if (configured == 0U) {
        return 0U;
    }
    // floor(draws / size) <= max parts  <=>  size > draws / (max parts + 1).
    const uint32_t spread = previousFrameDraws / (kEarlySubmitMaxPartsPerFrame + 1U) + 1U;
    return std::max(configured, spread);
}

// Decides whether to submit the current partial scene to the GPU. The first
// part kicks at `perPart` draws so the GPU begins work early; subsequent parts
// double the batch interval (2 * perPart) to cut Horizon OS nvgpu IOCTL
// overhead once the GPU is busy, and any kick within `perPart / 2` draws of
// the previous frame's end is skipped so the final submit carries the tail.
[[nodiscard]] constexpr bool ShouldSubmitEarlyScenePart(uint32_t perPart, uint32_t drawsThisFrame,
                                                        uint32_t drawsSincePart,
                                                        uint32_t partsSubmittedThisFrame,
                                                        uint32_t previousFrameDraws) noexcept {
    if (perPart == 0U || partsSubmittedThisFrame >= kEarlySubmitMaxPartsPerFrame) {
        return false;
    }
    const uint32_t threshold = partsSubmittedThisFrame == 0U ? perPart : (perPart * 2U);
    if (drawsSincePart < threshold) {
        return false;
    }
    if (previousFrameDraws > 0U && drawsThisFrame + (perPart / 2U) >= previousFrameDraws) {
        return false;
    }
    return true;
}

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
                                                    uint32_t marksMax, bool timestamps) noexcept {
    return partsThisFrame < kEarlySubmitMaxPartsPerFrame &&
           (!timestamps || EarlySubmitMarksFit(marksUsed, marksMax));
}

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
            if (mExternalPtrs[hotIdx] == targetPtr) {
                const SlotMeta& meta = mMeta[hotIdx];
                if (meta.Frame == frame && meta.Address != invalidAddress && meta.BlockBytes == blockBytes &&
                    meta.SentBytes >= send && meta.BoundSize >= size) {
                    return {meta.Address, meta.BoundSize, true};
                }
            }
            if (multiSlot) {
                for (size_t idx = 0U; idx < Slots; ++idx) {
                    if (idx == hotIdx || mExternalPtrs[idx] != targetPtr) {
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
                    return mExternalPtrs[idx];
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
                  const ProbeWords* precomputedProbes = nullptr, bool borrowExternalPtr = false) {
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
            const bool canBorrow = borrowExternalPtr && copy != 0U && bytes.data() != nullptr;
            if (!canBorrow && mPayloads == nullptr) [[unlikely]] {
                mPayloads = std::make_unique<std::array<std::array<uint8_t, MaxBytes>, Slots>>();
            }
            if (mHashFrame != frame) {
                if (mHasExternalPtr) {
                    mExternalPtrs.fill(nullptr);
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
                mHasExternalPtr = true;
            } else {
                mExternalPtrs[idx] = nullptr;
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

    std::array<SlotMeta, Slots> mMeta{};
    std::array<const uint8_t*, Slots> mExternalPtrs{};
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
constexpr uint64_t kTransitionSyncPackBytesPerFrame = 24ULL << 20;
constexpr uint64_t kTransitionCurtainDrainPackBytesPerFrame = 48ULL << 20;
constexpr uint64_t kBoostedReplacementBytesPerFrame = 64ULL << 20;
// Live 3D world gameplay textures decode asynchronously without blocking (0 ms).
// Mid-gameplay 2D UI draws cap synchronous waits to <= 2 ms so active 60 FPS
// gameplay never stalls on SD PNG decoding. Dedicated Title / File Select / Menu
// screens (preferSyncPack=true) restore the v0.2.0 45 ms per-texture / 60 ms
// per-frame sync wait budgets (and 32 MiB / 32 ms upload budgets) so first-frame
// HD title logos and File Select cards render crisply with zero blurry flash.
// Opaque fullscreen blackouts (UpperOpaqueFullscreenFadeActive) and loading
// phases strictly cap per-frame sync waits to <= 6 ms (and upload budget to
// <= 4 ms, shader wait to <= 6 ms) so EVERY fade/loading frame stays under
// 16.67 ms (60 Hz) and DSP audio never conceals or glitches while 0x32 workers
// drain replacements smoothly across consecutive 16.7 ms frames.
constexpr uint32_t kLiveFrameSyncPackWaitBudgetMs = 0U;
constexpr uint32_t kLive2dUiPackWaitBudgetMs = 2U;
constexpr uint64_t kLive2dUiPackFrameWaitBudgetNs = 2'000'000ULL;
constexpr uint32_t kPreferSyncUiPackWaitBudgetMs = 45U;
constexpr uint64_t kPreferSyncUiPackFrameWaitBudgetNs = 60'000'000ULL;
constexpr uint32_t kTransitionSyncPackWaitBudgetMs = 6U;
constexpr uint64_t kTransitionSyncPackFrameWaitBudgetNs = 6'000'000ULL;
constexpr uint64_t kTransitionShaderCompileWaitBudgetNs = 6'000'000ULL;
// Cap cumulative render-thread time spent uploading HD texture replacements
// per frame so bursts of large textures spread cleanly across 60 Hz frames.
constexpr uint64_t kNormalReplacementUploadBudgetNs = 2'500'000ULL;
constexpr uint64_t kPreferSyncUiPackUploadBudgetNs = 32'000'000ULL;
constexpr uint64_t kTransitionSyncPackUploadBudgetNs = 4'000'000ULL;
constexpr uint64_t kTransitionCurtainDrainPackUploadBudgetNs = 8'000'000ULL;
constexpr uint64_t kBoostedReplacementUploadBudgetNs = 20'000'000ULL;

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

// Small live 2D UI replacements (<= 1 MiB) upload immediately without flashing;
// larger 4-8 MiB non-curtain 2D atlases and all live 3D world textures pace
// cleanly under the per-frame upload budget so live frames stay under 16.67 ms.
inline constexpr uint64_t kSmallLive2dUiBypassMaxBytes = 1ULL << 20;

[[nodiscard]] constexpr bool ShouldBypassReplacementUploadCap(bool livePreviewBoosted,
                                                              bool preferSyncPack,
                                                              bool curtainDrain,
                                                              bool is2dUi,
                                                              uint64_t uploadBytes) noexcept {
    if (livePreviewBoosted) {
        return true;
    }
    if (!is2dUi) {
        return false;
    }
    return preferSyncPack || curtainDrain || uploadBytes <= kSmallLive2dUiBypassMaxBytes;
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
};

struct TransitionCurtainDrainResult {
    bool HoldBlackCurtain = false; // Cover swapchain with solid black curtain this frame
    bool DrainBoostActive = false; // Boost GPU upload budget (8 ms/frame) & extra decode worker
    float CurtainAlpha = 0.0F;     // 1.0 during solid hold; smoothly ramps to 0.0 on lift
};

class TransitionCurtainDrainState {
  public:
    static constexpr float kBlackoutFadeAlphaThreshold = 0.99F;
    static constexpr uint32_t kMinBlackoutFrames = 2U;      // >= 2 truly opaque black frames qualify
    static constexpr uint32_t kDefaultMaxHoldFrames = 36U;  // 600 ms at 60 Hz
    static constexpr uint32_t kExtendedMaxHoldFrames = 45U; // 750 ms when pending is actively draining
    static constexpr uint32_t kLiftFadeFrames = 4U;         // 66 ms smooth reveal once drained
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
            mCooldown = 0U;
            mLastPendingLoads = sig.PendingPackLoads;
            mDrainingProgressFrames = 0U;
            return {false, anyPending, 0.0F};
        }

        // 2) Smooth curtain reveal fade after releasing hold.
        if (mLiftRemaining > 0U) {
            --mLiftRemaining;
            const float alpha = static_cast<float>(mLiftRemaining) / static_cast<float>(kLiftFadeFrames);
            return {false, false, alpha};
        }

        // 3) Active black-curtain hold: keep 60 Hz loop & audio running while
        //    draining pending HD pack loads and GPU uploads.
        if (mHolding) {
            if (!anyPending) {
                mHolding = false;
                mSawBlackout = false;
                mSawStageOrModeDuringBlackout = false;
                mBlackoutFrames = 0U;
                mCooldown = kCooldownFrames;
                mLiftRemaining = kLiftFadeFrames > 1U ? (kLiftFadeFrames - 1U) : 0U;
                const float alpha = static_cast<float>(mLiftRemaining) / static_cast<float>(kLiftFadeFrames);
                return {false, false, alpha};
            }
            if (sig.PendingPackLoads < mLastPendingLoads) {
                ++mDrainingProgressFrames;
            }
            mLastPendingLoads = sig.PendingPackLoads;
            ++mHeldFrames;
            const uint32_t cap =
                (mDrainingProgressFrames >= 4U && sig.PendingPackLoads > 0U)
                    ? kExtendedMaxHoldFrames
                    : kDefaultMaxHoldFrames;
            if (mHeldFrames >= cap) {
                mHolding = false;
                mSawBlackout = false;
                mSawStageOrModeDuringBlackout = false;
                mBlackoutFrames = 0U;
                mCooldown = kCooldownFrames;
                mLiftRemaining = kLiftFadeFrames > 1U ? (kLiftFadeFrames - 1U) : 0U;
                const float alpha = static_cast<float>(mLiftRemaining) / static_cast<float>(kLiftFadeFrames);
                return {false, false, alpha};
            }
            return {true, true, 1.0F};
        }

        // 4) Blackout just lifted: arm curtain ONLY after a real opaque blackout
        //    transition (>= kMinBlackoutFrames opaque frames or stage/mode switch
        //    during blackout) AND ONLY when pending pack loads or GPU replacement
        //    uploads are actually in flight. Zero-pending fades stay untouched.
        if (mSawBlackout) {
            const bool qualifiedBlackout =
                (mBlackoutFrames >= kMinBlackoutFrames) || mSawStageOrModeDuringBlackout;
            if (qualifiedBlackout && mCooldown == 0U && anyPending) {
                mHolding = true;
                mHeldFrames = 1U;
                mLastPendingLoads = sig.PendingPackLoads;
                mDrainingProgressFrames = 0U;
                return {true, true, 1.0F};
            }
            mSawBlackout = false;
            mSawStageOrModeDuringBlackout = false;
            mBlackoutFrames = 0U;
        }

        if (mCooldown > 0U) {
            --mCooldown;
        }
        return {};
    }

    constexpr void Reset() noexcept {
        mSawBlackout = false;
        mSawStageOrModeDuringBlackout = false;
        mHolding = false;
        mBlackoutFrames = 0U;
        mHeldFrames = 0U;
        mLiftRemaining = 0U;
        mCooldown = 0U;
        mLastPendingLoads = 0U;
        mDrainingProgressFrames = 0U;
    }

    [[nodiscard]] constexpr bool Holding() const noexcept { return mHolding; }
    [[nodiscard]] constexpr uint32_t HeldFrames() const noexcept { return mHeldFrames; }

  private:
    bool mSawBlackout = false;
    bool mSawStageOrModeDuringBlackout = false;
    bool mHolding = false;
    uint32_t mBlackoutFrames = 0U;
    uint32_t mHeldFrames = 0U;
    uint32_t mLiftRemaining = 0U;
    uint32_t mCooldown = 0U;
    uint32_t mLastPendingLoads = 0U;
    uint32_t mDrainingProgressFrames = 0U;
};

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

// ---- reusable large staging pool policy -----------------------------------

constexpr uint64_t kLargeStagingIdleFrames = 3600U;
constexpr uint32_t kLargeStagingMaxPermanentWarmBytes = 16U << 20;

struct PicaLargeStagingSlotMeta {
    uint32_t Bytes = 0;
    uint64_t LastUsedFrame = 0;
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
    const bool effectiveDepthTest =
        draw.DepthTestEnabled && draw.DepthCompare != Renderer3ds::PicaCompareFunction::Always;
    if (draw.WidescreenPlacement == 2U) {
        return true;
    }
    if (draw.WidescreenPlacement == 1U) {
        if (draw.Stencil.Enabled) {
            return false;
        }
        return !effectiveDepthTest;
    }
    const auto hasOrthoAt = [&](size_t rowOffset) noexcept -> bool {
        const size_t byteOffset = Sm3dl::kPicaPackedVertexFloatOffset + rowOffset * Sm3dl::kPicaPackedVec4Bytes;
        if (draw.VertexUniformBytes.size() < byteOffset + 4U * Sm3dl::kPicaPackedVec4Bytes) {
            return false;
        }
        const uint8_t* matPtr = draw.VertexUniformBytes.data() + byteOffset;
        // Fast reject on row 3 (w-row) before copying all 64 bytes or calling std::hypot:
        // DecodeGlProjection classifies a matrix as Orthographic only when
        // |r12| <= 1e-6, |r13| <= 1e-6, |r14| <= 1e-6, and r15 > 1e-6.
        float wRow[4]{};
        std::memcpy(wRow, matPtr + 48U, sizeof(wRow));
        constexpr float kOrthoEpsilon = 1.0e-6F;
        if (!(std::abs(wRow[0]) <= kOrthoEpsilon && std::abs(wRow[1]) <= kOrthoEpsilon &&
              std::abs(wRow[2]) <= kOrthoEpsilon && wRow[3] > kOrthoEpsilon)) {
            return false;
        }
        std::array<float, 16> rows{};
        std::memcpy(rows.data(), matPtr, sizeof(rows));
        return Sm3dl::DecodeGlProjection(rows).Shape == Sm3dl::GlProjectionShape::Orthographic;
    };
    if (hasOrthoAt(0U) || hasOrthoAt(4U)) {
        return true;
    }
    if (draw.Stencil.Enabled) {
        return false;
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

inline constexpr uint32_t kPicaScaleForceMinDim = 16U;
inline constexpr uint32_t kPicaScaleForceMaxDim = 1024U;
inline constexpr uint32_t kPicaScaleForceDynamicDimThreshold = 512U;
inline constexpr size_t kPicaScaleForceDynamicMaxSlots = 8U;
inline constexpr uint64_t kPicaScaleForceDynamicBudgetBytes = 72ULL << 20;
inline constexpr uint64_t kPicaScaleForceStaticBudgetBytes = 96ULL << 20;
inline constexpr uint32_t kPicaScaleForceStaticMaxEntries = 512U;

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
// - Dirty-tile-eligible dynamic atlases (e.g. 1024x1024 unmipmapped atlases
//   using incremental dirty-tile updates + progressive band-sliced full
//   refresh) use full 4x (4096x4096 = 64 MiB) in BOTH docked AND handheld
//   because incremental dirty-tile updates shade ~0.3% of pixels (~0.4 ms
//   even on 307 MHz handheld) and progressive bands eliminate area-entry spikes.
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

// Pure eligibility gate for real-time GPU 2-Pass ScaleForce texture upscaling:
// - Requires opt-in enabled (default false so titles without opt-in stay untouched).
// - Excludes 2D UI/HUD textures and render-target/framebuffer textures.
// - Accepts native textures in [16..1024] on both axes (both unmipmapped
//   dynamic tileset atlases and mipmapped 3D actor textures).
// - Accepts 1.0x same-resolution texture-pack replacements (e.g. denoised-only
//   pack files) so they upscale cleanly, while >= 2x HD pack replacements
//   bypass ScaleForce untouched.
[[nodiscard]] constexpr bool ShouldGpuScaleForceTexture(bool enabled, bool is2dUi, bool isRenderTarget,
                                                        uint32_t nativeWidth, uint32_t nativeHeight,
                                                        bool hasReplacement = false, uint32_t replacementWidth = 0U,
                                                        uint32_t replacementHeight = 0U) noexcept {
    if (!enabled || is2dUi || isRenderTarget) {
        return false;
    }
    if (nativeWidth < kPicaScaleForceMinDim || nativeHeight < kPicaScaleForceMinDim ||
        nativeWidth > kPicaScaleForceMaxDim || nativeHeight > kPicaScaleForceMaxDim) {
        return false;
    }
    if (hasReplacement) {
        return replacementWidth == nativeWidth && replacementHeight == nativeHeight;
    }
    return true;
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

// Output sampler for a 2x/4x xBRZ Freescale RGBA8 target: preserves the source
// texture's wrap modes and border color while enabling smooth bilinear
// filtering for non-integer 720p/1080p presentation.
[[nodiscard]] constexpr PicaSamplerKey MakeScaleForceOutputSamplerKey(const Renderer3ds::PicaTextureView& texture,
                                                                      uint32_t dstWidth,
                                                                      uint32_t dstHeight) noexcept {
    return MakePicaReplacementSamplerKey(texture, dstWidth, dstHeight, 1U, 0);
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
// (PackSourceId != 0), Repeat/Mirror wrap variants, and scale factor.
struct PicaScaleForceStaticKey {
    uint64_t ContentHash = 0U;
    uint64_t PackSourceId = 0U;
    uint16_t Width = 0U;
    uint16_t Height = 0U;
    uint8_t Format = 0U;
    uint8_t WrapFlags = 0U;
    uint8_t ScaleFactor = 4U;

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
            key.ScaleFactor);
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

// Pure fixed-capacity dynamic ScaleForce slot pool planner (host-unit-tested).
// Guarantees zero per-mutation DkMemBlock churn for animated 1024x1024 atlases
// and reuses same-size idle slots across level transitions.
class PicaScaleForceDynamicSlotPool {
  public:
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
                                                               uint32_t dstH, uint64_t requiredBytes) noexcept {
        // 1) Exact (PhysicalAddress, Width, Height, NativeFormat, DstWidth, DstHeight) hit:
        //    reuse slot in place across repeated dynamic mutations with zero allocations.
        for (size_t i = 0U; i < kPicaScaleForceDynamicMaxSlots; ++i) {
            PicaScaleForceDynamicSlotMeta& slot = mSlots[i];
            if (!slot.Allocated || !(slot.Key == key) || slot.DstWidth != dstW || slot.DstHeight != dstH) {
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
        // 2) Reuse an idle allocated slot with matching 2x dimensions (e.g. a
        //    new level's 1024x1024 tileset loaded at a new guest address).
        size_t bestSameDim = kPicaScaleForceDynamicMaxSlots;
        uint64_t oldestSameDimFrame = ~0ULL;
        for (size_t i = 0U; i < kPicaScaleForceDynamicMaxSlots; ++i) {
            const PicaScaleForceDynamicSlotMeta& slot = mSlots[i];
            if (slot.Allocated && slot.DstWidth == dstW && slot.DstHeight == dstH && slot.LastUsedFrame < frame &&
                slot.LastUsedFrame < oldestSameDimFrame) {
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
            if (!slot.Allocated || slot.LastUsedFrame >= frame) {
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
                                    uint32_t dstHeight, uint64_t actualBytes) noexcept {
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
            if (mSlots[i].Allocated && mSlots[i].LastUsedFrame < frame && mSlots[i].LastUsedFrame < oldest) {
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
[[nodiscard]] constexpr bool RepaintsPassedPicaScene(bool copySampled, size_t textureCount, float viewportX,
                                                     float viewportY, float viewportWidth, float viewportHeight,
                                                     uint32_t framebufferWidth, uint32_t framebufferHeight,
                                                     bool targetSaw3d, bool targetPassed) noexcept {
    return copySampled && textureCount == 1U && targetSaw3d && targetPassed && framebufferWidth != 0U &&
           framebufferHeight != 0U && viewportX > -0.5F && viewportX < 0.5F && viewportY > -0.5F &&
           viewportY < 0.5F && viewportWidth > static_cast<float>(framebufferWidth) - 0.5F &&
           viewportWidth < static_cast<float>(framebufferWidth) + 1.0F &&
           viewportHeight > static_cast<float>(framebufferHeight) - 0.5F &&
           viewportHeight < static_cast<float>(framebufferHeight) + 1.0F;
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

[[nodiscard]] constexpr uint8_t SanitizeDeko3dMsaaMode(uint8_t mode) noexcept {
    return (mode == kDeko3dMsaaModeAuto || mode == kDeko3dMsaaMode2x || mode == kDeko3dMsaaMode4x ||
            mode == kDeko3dMsaaMode8x || mode == kDeko3dMsaaModeAutoUltra)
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
};

[[nodiscard]] constexpr bool PicaTargetMsaaNeedsResolve(const PicaTargetMsaaState& state) noexcept {
    return state.ColorDirty && state.Samples > 1U;
}

constexpr void PicaTargetMsaaNoteClearOrDraw(PicaTargetMsaaState& state, bool writesColor) noexcept {
    if (state.Active && state.Samples > 1U && writesColor) {
        state.ColorDirty = true;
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
        state.Active = false;
    }
    return resolve;
}

constexpr void PicaTargetMsaaRearm(PicaTargetMsaaState& state) noexcept {
    state.Active = state.Samples > 1U;
}

// ---- reusable copy-surface & derived-copy GPU image pool policy ------------

inline constexpr size_t kPicaCopyImagePoolMaxEntries = 24U;
inline constexpr uint64_t kPicaCopyImagePoolMaxBytes = 32ULL << 20;
inline constexpr uint64_t kPicaCopyImagePoolIdleFrames = 120U;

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
    return entry.RetiredFrame + framesInFlight <= currentFrame &&
           entry.RetiredFrame + kPicaCopyImagePoolIdleFrames < currentFrame;
}

} // namespace Fast::Deko3d
