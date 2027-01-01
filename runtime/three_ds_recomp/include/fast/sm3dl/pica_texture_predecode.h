#pragma once

#include "fast/sm3dl/pica_etc1_transcode.h"
#include "sm3dl/renderer/pica_texture_decode.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace Fast::Sm3dl {

// Mip levels the GL backend uploads for a PICA texture: halves while both
// sides stay above 8, capped by the sampler's max level.
inline uint32_t PicaTextureMipCount(uint32_t width, uint32_t height,
                                    uint8_t maxMipLevel) {
    if (width == 0U || height == 0U) {
        return 0U;
    }
    uint32_t levels = 1U;
    while (width > 8U && height > 8U) {
        ++levels;
        width >>= 1U;
        height >>= 1U;
    }
    return std::min(levels, static_cast<uint32_t>(maxMipLevel) + 1U);
}

// Bytes of one encoded (tiled) mip level.
inline std::optional<size_t> PicaTextureEncodedMipSize(
    uint8_t format, uint32_t width, uint32_t height) {
    static constexpr std::array<uint8_t, 14> kNibblesPerPixel{
        8U, 6U, 4U, 4U, 4U, 4U, 4U,
        2U, 2U, 2U, 1U, 1U, 1U, 2U};
    if (format >= kNibblesPerPixel.size() || width == 0U || height == 0U) {
        return std::nullopt;
    }
    const uint64_t tiledWidth = (std::max(8U, width) + 7U) & ~7ULL;
    const uint64_t tiledHeight = (std::max(8U, height) + 7U) & ~7ULL;
    const uint64_t bytes =
        (tiledWidth * tiledHeight * kNibblesPerPixel[format] + 1U) / 2U;
    if (bytes > std::numeric_limits<size_t>::max()) {
        return std::nullopt;
    }
    return static_cast<size_t>(bytes);
}

// Identity of a decoded texture: same content, format and size decode to the
// same RGBA8 mips whatever the sampler state.
struct PicaPredecodeKey {
    uint64_t ContentHash = 0U;
    uint16_t Width = 0U;
    uint16_t Height = 0U;
    uint8_t Format = 0U;
    uint8_t MipLevels = 0U;

    bool operator==(const PicaPredecodeKey&) const = default;
};

struct PicaPredecodeKeyHash {
    size_t operator()(const PicaPredecodeKey& key) const noexcept {
        uint64_t value = key.ContentHash;
        value ^= (static_cast<uint64_t>(key.Width) << 48U) ^
                 (static_cast<uint64_t>(key.Height) << 32U) ^
                 (static_cast<uint64_t>(key.Format) << 8U) ^ key.MipLevels;
        value *= 0x9E3779B97F4A7C15ULL;
        return static_cast<size_t>(value ^ (value >> 32U));
    }
};

struct PicaPredecodedTexture {
    // RGBA8 bytes when !IsEtc2, or standard big-endian RGB_ETC2 4x4 blocks when
    // IsEtc2 is true; level 0 first.
    std::vector<std::vector<uint8_t>> Mips;
    size_t Bytes = 0U;
    bool IsEtc2 = false;
    // Set when an ETC1/ETC1A4 texture was checked for hardware ETC2 upload and
    // at least one mip level was refused (non-multiple-of-8 extent, differential
    // overflow, or non-opaque ETC1A4 alpha), so Mips holds the RGBA8 fallback.
    bool Etc2Refused = false;
    bool OpaqueAlphaKnown = false;
    bool OpaqueAlpha = false;
};

namespace detail {

[[nodiscard]] inline bool PredecodeFormatCarriesAlpha(uint8_t format) noexcept {
    switch (format) {
        case 1U:
        case 3U:
        case 6U:
        case 7U:
        case 10U:
        case 12U:
            return false;
        default:
            return true;
    }
}

[[nodiscard]] inline bool Rgba8MipAllOpaque(std::span<const uint8_t> rgba8) noexcept {
    const size_t size = rgba8.size();
    const uint8_t* ptr = rgba8.data();
    for (size_t i = 3U; i < size; i += 4U) {
        if (ptr[i] != 0xFFU) {
            return false;
        }
    }
    return true;
}

} // namespace detail

// Transcodes every uploaded mip of a PICA ETC1 (format 12) or opaque ETC1A4
// (format 13) texture into standard RGB_ETC2 blocks off the render thread,
// matching UploadEtc2's mip loop and refusal rules bit-for-bit. Returns nullptr
// if any mip level is refused or truncated.
inline std::shared_ptr<PicaPredecodedTexture> TranscodePicaTextureMipsToEtc2(
    uint8_t format, uint16_t width, uint16_t height, uint8_t maxMipLevel,
    std::span<const uint8_t> nativeBytes) {
    if (format != 12U && format != 13U) {
        return nullptr;
    }
    const uint32_t levels = PicaTextureMipCount(width, height, maxMipLevel);
    if (levels == 0U) {
        return nullptr;
    }
    const bool hasAlpha = (format == 13U);
    auto decoded = std::make_shared<PicaPredecodedTexture>();
    decoded->Mips.resize(levels);
    size_t offset = 0U;
    for (uint32_t level = 0U; level < levels; ++level) {
        const uint32_t mipWidth = std::max(1U, uint32_t{width} >> level);
        const uint32_t mipHeight = std::max(1U, uint32_t{height} >> level);
        const auto encoded = PicaTextureEncodedMipSize(format, mipWidth, mipHeight);
        if (!encoded || offset + *encoded > nativeBytes.size() ||
            !TranscodePicaEtc1ToEtc2(nativeBytes.subspan(offset, *encoded),
                                     mipWidth, mipHeight, hasAlpha,
                                     decoded->Mips[level])) {
            return nullptr;
        }
        decoded->Bytes += decoded->Mips[level].size();
        offset += *encoded;
    }
    decoded->IsEtc2 = true;
    decoded->Etc2Refused = false;
    decoded->OpaqueAlphaKnown = true;
    decoded->OpaqueAlpha = true;
    return decoded;
}

// Decodes every uploaded mip of one texture to RGBA8 and precomputes its
// opaque-alpha flag; nullptr when the bytes are truncated or the format is not
// decodable (the render thread then reports the error through its own decode).
inline std::shared_ptr<PicaPredecodedTexture> DecodePicaTextureMips(
    uint8_t format, uint16_t width, uint16_t height, uint8_t maxMipLevel,
    std::span<const uint8_t> nativeBytes) {
    const uint32_t levels = PicaTextureMipCount(width, height, maxMipLevel);
    if (levels == 0U) {
        return nullptr;
    }
    auto decoded = std::make_shared<PicaPredecodedTexture>();
    decoded->Mips.resize(levels);
    const bool checkAlpha = detail::PredecodeFormatCarriesAlpha(format);
    bool allOpaque = true;
    size_t offset = 0U;
    for (uint32_t level = 0U; level < levels; ++level) {
        const uint32_t mipWidth = std::max(1U, uint32_t{width} >> level);
        const uint32_t mipHeight = std::max(1U, uint32_t{height} >> level);
        const auto encoded = PicaTextureEncodedMipSize(format, mipWidth, mipHeight);
        if (!encoded || offset + *encoded > nativeBytes.size() ||
            !::Sm3dl::Renderer::DecodePicaTextureRgba8(
                format, static_cast<uint16_t>(mipWidth),
                static_cast<uint16_t>(mipHeight),
                nativeBytes.subspan(offset, *encoded), decoded->Mips[level])) {
            return nullptr;
        }
        if (checkAlpha && allOpaque &&
            !detail::Rgba8MipAllOpaque(decoded->Mips[level])) {
            allOpaque = false;
        }
        decoded->Bytes += decoded->Mips[level].size();
        offset += *encoded;
    }
    decoded->IsEtc2 = false;
    decoded->Etc2Refused = false;
    decoded->OpaqueAlphaKnown = true;
    decoded->OpaqueAlpha = allOpaque;
    return decoded;
}

// Background worker entry point: when preferEtc2 is true and the texture is
// ETC1/ETC1A4, pre-transcodes every mip to RGB_ETC2 blocks (with opaque alpha
// verified across all levels). If any mip is refused by ETC2, falls back to
// RGBA8 predecode off the render thread and marks Etc2Refused=true so the
// render thread skips redundant inline ETC2 refusal checks.
inline std::shared_ptr<PicaPredecodedTexture> PredecodePicaTextureMips(
    uint8_t format, uint16_t width, uint16_t height, uint8_t maxMipLevel,
    std::span<const uint8_t> nativeBytes, bool preferEtc2) {
    if (preferEtc2 && (format == 12U || format == 13U)) {
        if (auto etc2 = TranscodePicaTextureMipsToEtc2(
                format, width, height, maxMipLevel, nativeBytes)) {
            return etc2;
        }
        auto rgba = DecodePicaTextureMips(format, width, height, maxMipLevel,
                                          nativeBytes);
        if (rgba != nullptr) {
            rgba->Etc2Refused = true;
        }
        return rgba;
    }
    return DecodePicaTextureMips(format, width, height, maxMipLevel,
                                 nativeBytes);
}

// Textures decoded ahead of time by the PICA plan worker (core 1) so the
// render thread only uploads them: entering a new area creates dozens of
// textures in one frame, and decoding them on the render thread was the main
// cause of the 30 FPS hitches on the console. Thread-safe; capped in bytes
// (oldest first out). Each entry is handed out once: the GL texture created
// from it is cached by the backend.
class PicaPredecodeCache {
  public:
    explicit PicaPredecodeCache(size_t budgetBytes = 24U << 20U)
        : mBudget(budgetBytes) {}

    // Worker: true when this content was never decoded nor uploaded yet, and
    // claims it (the next call for the same key returns false).
    bool Claim(const PicaPredecodeKey& key) {
        std::lock_guard lock(mMutex);
        if (!ClaimLocked(key)) {
            return false;
        }
        mInFlight.insert(key);
        return true;
    }

    // Worker: true while a previously claimed key has not yet been decoded
    // or superseded by a render-thread miss. Calling this right before
    // DecodePicaTextureMips avoids wasting CPU cycles decoding textures the
    // render thread already decoded synchronously during a scene-load burst.
    [[nodiscard]] bool IsClaimedPending(const PicaPredecodeKey& key) const {
        std::lock_guard lock(mMutex);
        return mInFlight.contains(key);
    }

    void Put(const PicaPredecodeKey& key,
             std::shared_ptr<PicaPredecodedTexture> texture) {
        if (texture == nullptr || texture->Bytes > mBudget) {
            return;
        }
        std::lock_guard lock(mMutex);
        const bool wasInFlight = mInFlight.erase(key) > 0U;
        if (!wasInFlight && mSeen.contains(key)) {
            // Render thread already missed and decoded this texture directly;
            // do not retain an unreachable dead entry in the predecode budget.
            return;
        }
        auto [it, inserted] = mEntries.try_emplace(key, std::move(texture));
        if (!inserted) {
            return;
        }
        mBytes += it->second->Bytes;
        // Drop keys already taken from the front so the queue stays bounded.
        while (!mOrder.empty() && !mEntries.contains(mOrder.front())) {
            mOrder.pop_front();
        }
        mOrder.push_back(key);
        while (mBytes > mBudget && !mOrder.empty()) {
            EraseLocked(mOrder.front());
            mOrder.pop_front();
            ++mEvicted;
        }
    }

    // Render thread, when it creates a texture: the decoded mips if the
    // worker got there first. Either way the content counts as seen, so the
    // worker will not decode it again.
    std::shared_ptr<PicaPredecodedTexture> Take(const PicaPredecodeKey& key) {
        std::lock_guard lock(mMutex);
        (void)ClaimLocked(key);
        mInFlight.erase(key);
        auto it = mEntries.find(key);
        if (it == mEntries.end()) {
            ++mMisses;
            return nullptr;
        }
        auto texture = std::move(it->second);
        mBytes -= texture->Bytes;
        mEntries.erase(it);
        ++mHits;
        return texture;
    }

    // Backend, when a GPU texture is evicted: forget its key so the plan
    // worker predecodes it again if the game draws it later.
    void Forget(const PicaPredecodeKey& key) {
        std::lock_guard lock(mMutex);
        mSeen.erase(key);
        mInFlight.erase(key);
        mSeenGeneration.fetch_add(1U, std::memory_order_release);
    }

    // Monotonic generation incremented whenever keys are removed from mSeen
    // (Forget() or kSeenLimit wrap), allowing callers to keep a lock-free L1
    // already-handled filter without missing evictions.
    [[nodiscard]] uint64_t SeenGeneration() const noexcept {
        return mSeenGeneration.load(std::memory_order_acquire);
    }

    struct Stats {
        uint64_t Hits = 0U, Misses = 0U, Evicted = 0U;
        size_t Bytes = 0U, Entries = 0U;
    };
    Stats Snapshot() const {
        std::lock_guard lock(mMutex);
        return {mHits, mMisses, mEvicted, mBytes, mEntries.size()};
    }

  private:
    // Remembered contents; forgotten wholesale past this (worst case one
    // extra decode of a texture still in use).
    static constexpr size_t kSeenLimit = 16384U;

    bool ClaimLocked(const PicaPredecodeKey& key) {
        if (mSeen.size() >= kSeenLimit) {
            mSeen.clear();
            mInFlight.clear();
            mSeenGeneration.fetch_add(1U, std::memory_order_release);
        }
        return mSeen.insert(key).second;
    }

    void EraseLocked(const PicaPredecodeKey& key) {
        auto it = mEntries.find(key);
        if (it != mEntries.end()) {
            mBytes -= it->second->Bytes;
            mEntries.erase(it);
        }
    }

    mutable std::mutex mMutex;
    size_t mBudget;
    size_t mBytes = 0U;
    std::unordered_map<PicaPredecodeKey, std::shared_ptr<PicaPredecodedTexture>,
                       PicaPredecodeKeyHash> mEntries;
    std::deque<PicaPredecodeKey> mOrder; // may hold keys already taken
    std::unordered_set<PicaPredecodeKey, PicaPredecodeKeyHash> mSeen;
    std::unordered_set<PicaPredecodeKey, PicaPredecodeKeyHash> mInFlight;
    uint64_t mHits = 0U, mMisses = 0U, mEvicted = 0U;
    std::atomic<uint64_t> mSeenGeneration{1U};
};

// The one cache shared by the plan worker and the GL backend.
inline PicaPredecodeCache& SharedPicaPredecodeCache() {
    static PicaPredecodeCache cache;
    return cache;
}

} // namespace Fast::Sm3dl
