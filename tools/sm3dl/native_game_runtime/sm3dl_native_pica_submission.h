#pragma once

#include "ctr_adaptive_cert_probe.h"
#include "sm3dl_native_pica_draw_state.h"

#include "fast/renderer3ds/pica_native_state.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#if defined(__ARM_FEATURE_CRC32) && (defined(__aarch64__) || defined(_M_ARM64))
#include <arm_acle.h>
#endif

#include <nlohmann/json_fwd.hpp>

namespace Sm3dlNativeGame {

namespace detail {

[[nodiscard]] constexpr std::array<uint32_t, 256U> MakeReflectedCrc32Table(
    uint32_t polynomial) noexcept {
    std::array<uint32_t, 256U> table{};
    for (uint32_t i = 0U; i < 256U; ++i) {
        uint32_t crc = i;
        for (int bit = 0; bit < 8; ++bit) {
            crc = (crc >> 1U) ^ (polynomial & (0U - (crc & 1U)));
        }
        table[i] = crc;
    }
    return table;
}

inline constexpr std::array<uint32_t, 256U> kPicaSnapshotCrc32Table =
    MakeReflectedCrc32Table(0xEDB88320U);
inline constexpr std::array<uint32_t, 256U> kPicaSnapshotCrc32cTable =
    MakeReflectedCrc32Table(0x82F63B78U);

[[nodiscard]] constexpr uint32_t Gf2MatVec32(
    const std::array<uint32_t, 32U>& mat, uint32_t vec) noexcept {
    uint32_t out = 0U;
    for (uint32_t bit = 0U; bit < 32U; ++bit) {
        if ((vec & (1U << bit)) != 0U) {
            out ^= mat[bit];
        }
    }
    return out;
}

[[nodiscard]] constexpr std::array<std::array<uint32_t, 16U>, 8U>
MakeReflectedCrc32ZeroExtend4KNibbles(uint32_t polynomial) noexcept {
    std::array<uint32_t, 32U> mat{};
    for (uint32_t bit = 0U; bit < 32U; ++bit) {
        uint32_t crc = 1U << bit;
        for (int step = 0; step < 8; ++step) {
            crc = (crc >> 1U) ^ (polynomial & (0U - (crc & 1U)));
        }
        mat[bit] = crc;
    }
    // Square 12 times: M^(2^12) = M^4096 bytes.
    for (int sq = 0; sq < 12; ++sq) {
        std::array<uint32_t, 32U> next{};
        for (uint32_t bit = 0U; bit < 32U; ++bit) {
            next[bit] = Gf2MatVec32(mat, mat[bit]);
        }
        mat = next;
    }
    std::array<std::array<uint32_t, 16U>, 8U> nibbles{};
    for (uint32_t n = 0U; n < 8U; ++n) {
        for (uint32_t v = 0U; v < 16U; ++v) {
            nibbles[n][v] = Gf2MatVec32(mat, v << (n * 4U));
        }
    }
    return nibbles;
}

inline constexpr std::array<std::array<uint32_t, 16U>, 8U>
    kPicaSnapshotCrc32ZeroExtend4K =
        MakeReflectedCrc32ZeroExtend4KNibbles(0xEDB88320U);
inline constexpr std::array<std::array<uint32_t, 16U>, 8U>
    kPicaSnapshotCrc32cZeroExtend4K =
        MakeReflectedCrc32ZeroExtend4KNibbles(0x82F63B78U);

[[nodiscard]] inline uint32_t ApplyCrc32ZeroExtend4K(
    const std::array<std::array<uint32_t, 16U>, 8U>& nibbles,
    uint32_t crc) noexcept {
    return nibbles[0][crc & 0xFU] ^ nibbles[1][(crc >> 4U) & 0xFU] ^
           nibbles[2][(crc >> 8U) & 0xFU] ^ nibbles[3][(crc >> 12U) & 0xFU] ^
           nibbles[4][(crc >> 16U) & 0xFU] ^ nibbles[5][(crc >> 20U) & 0xFU] ^
           nibbles[6][(crc >> 24U) & 0xFU] ^ nibbles[7][(crc >> 28U) & 0xFU];
}

} // namespace detail

inline constexpr size_t kSm3dlPicaSnapshotHashPageBytes = 4096U;

inline constexpr uint64_t kSm3dlPicaSnapshotHashSeed = 0x9E3779B97F4A7C15ULL;

// Streaming-associative 64-bit snapshot hash combining independent IEEE CRC32
// (0xEDB88320) and Castagnoli CRC32C (0x82F63B78) states. Uses single-cycle
// ARMv8 hardware CRC32/CRC32C instructions on Switch/ARM64 (~25x faster than
// scalar FNV-1a on area-load texture bursts) with a bit-identical portable
// lookup-table fallback elsewhere.
inline uint64_t ContinueSm3dlPicaSnapshotHash(uint64_t hash, std::span<const uint8_t> bytes) noexcept {
    uint32_t c1 = static_cast<uint32_t>(hash);
    uint32_t c2 = static_cast<uint32_t>(hash >> 32U);
    const uint8_t* ptr = bytes.data();
    size_t remaining = bytes.size();
#if defined(__ARM_FEATURE_CRC32) && (defined(__aarch64__) || defined(_M_ARM64))
    while (remaining >= 16U) {
        uint64_t w0 = 0U;
        uint64_t w1 = 0U;
        std::memcpy(&w0, ptr, 8U);
        std::memcpy(&w1, ptr + 8U, 8U);
        c1 = __crc32d(c1, w0);
        c2 = __crc32cd(c2, w0);
        c1 = __crc32d(c1, w1);
        c2 = __crc32cd(c2, w1);
        ptr += 16U;
        remaining -= 16U;
    }
    if (remaining >= 8U) {
        uint64_t w = 0U;
        std::memcpy(&w, ptr, 8U);
        c1 = __crc32d(c1, w);
        c2 = __crc32cd(c2, w);
        ptr += 8U;
        remaining -= 8U;
    }
    if (remaining >= 4U) {
        uint32_t w = 0U;
        std::memcpy(&w, ptr, 4U);
        c1 = __crc32w(c1, w);
        c2 = __crc32cw(c2, w);
        ptr += 4U;
        remaining -= 4U;
    }
    if (remaining >= 2U) {
        uint16_t w = 0U;
        std::memcpy(&w, ptr, 2U);
        c1 = __crc32h(c1, w);
        c2 = __crc32ch(c2, w);
        ptr += 2U;
        remaining -= 2U;
    }
    if (remaining != 0U) {
        c1 = __crc32b(c1, *ptr);
        c2 = __crc32cb(c2, *ptr);
    }
#else
    const auto& t1 = detail::kPicaSnapshotCrc32Table;
    const auto& t2 = detail::kPicaSnapshotCrc32cTable;
    while (remaining-- > 0U) {
        const uint8_t b = *ptr++;
        c1 = (c1 >> 8U) ^ t1[(c1 ^ b) & 0xFFU];
        c2 = (c2 >> 8U) ^ t2[(c2 ^ b) & 0xFFU];
    }
#endif
    return (static_cast<uint64_t>(c2) << 32U) | static_cast<uint64_t>(c1);
}

inline uint64_t HashSm3dlPicaSnapshot(std::span<const uint8_t> bytes) noexcept {
    return ContinueSm3dlPicaSnapshotHash(kSm3dlPicaSnapshotHashSeed, bytes);
}

inline uint64_t HashSm3dlPicaSnapshotZeroSeed(
    std::span<const uint8_t> bytes) noexcept {
    return ContinueSm3dlPicaSnapshotHash(0ULL, bytes);
}

inline uint64_t CombineSm3dlPicaSnapshot4KPageHash(
    uint64_t runningHash, uint64_t pageZeroHash) noexcept {
    const uint32_t c1 =
        detail::ApplyCrc32ZeroExtend4K(detail::kPicaSnapshotCrc32ZeroExtend4K,
                                       static_cast<uint32_t>(runningHash)) ^
        static_cast<uint32_t>(pageZeroHash);
    const uint32_t c2 =
        detail::ApplyCrc32ZeroExtend4K(
            detail::kPicaSnapshotCrc32cZeroExtend4K,
            static_cast<uint32_t>(runningHash >> 32U)) ^
        static_cast<uint32_t>(pageZeroHash >> 32U);
    return (static_cast<uint64_t>(c2) << 32U) | static_cast<uint64_t>(c1);
}

inline uint64_t CombineSm3dlPicaSnapshot4KPages(
    std::span<const uint64_t> pageZeroHashes,
    std::span<const uint8_t> tailBytes = {}) noexcept {
    uint64_t hash = kSm3dlPicaSnapshotHashSeed;
    for (const uint64_t pageZeroHash : pageZeroHashes) {
        hash = CombineSm3dlPicaSnapshot4KPageHash(hash, pageZeroHash);
    }
    if (!tailBytes.empty()) {
        hash = ContinueSm3dlPicaSnapshotHash(hash, tailBytes);
    }
    return hash;
}

// Fast O(1) sampled 64-bit fingerprint used ONLY as a lookup key into bounded
// relocation alias indices. Callers MUST verify every byte of any candidate
// match with std::memcmp before reusing bytes, hashes, or content versions.
[[nodiscard]] inline uint64_t ComputeSm3dlPicaContentFingerprint(
    std::span<const uint8_t> bytes) noexcept {
    const auto mix64 = [](uint64_t x) noexcept -> uint64_t {
        x ^= x >> 33U;
        x *= 0xff51afd7ed558ccdULL;
        x ^= x >> 33U;
        x *= 0xc4ceb9fe1a85ec53ULL;
        return x ^ (x >> 33U);
    };
    const size_t size = bytes.size();
    uint64_t h = mix64(static_cast<uint64_t>(size) ^ 0x9E3779B97F4A7C15ULL);
    if (size == 0U) {
        return h;
    }
    const uint8_t* const data = bytes.data();
    if (size <= 32U) {
        size_t off = 0U;
        while (off + 8U <= size) {
            uint64_t w = 0U;
            std::memcpy(&w, data + off, 8U);
            h = mix64(h ^ w);
            off += 8U;
        }
        if (off < size) {
            uint64_t tail = 0U;
            std::memcpy(&tail, data + off, size - off);
            h = mix64(h ^ tail);
        }
        return h;
    }
    const size_t third = size / 3U;
    const std::array<size_t, 4> offsets = {
        0U,
        third & ~size_t{7U},
        (third * 2U) & ~size_t{7U},
        size - 8U,
    };
    for (const size_t off : offsets) {
        uint64_t w = 0U;
        std::memcpy(&w, data + off, 8U);
        h = mix64(h ^ w);
    }
    return h;
}

class NativeA32Memory;

// FCRAM and the linear window it is seen through (Old 3DS, 128 MiB).
inline constexpr uint32_t kPicaFcramPhysicalAddress = 0x20000000U;
inline constexpr uint32_t kPicaLinearWindowGuestAddress = 0x14000000U;
inline constexpr size_t kPicaLinearWindowSize = 0x08000000U;

struct Sm3dlPicaPhysicalMemoryRegion {
    uint32_t PhysicalBaseAddress = 0;
    uint32_t GuestBaseAddress = 0;
    size_t Size = 0;
};

class Sm3dlPicaPhysicalMemoryView {
  public:
    using ReadView = std::function<std::span<const uint8_t>(
        uint32_t guestAddress, size_t size)>;
    using WriteGeneration = std::function<std::optional<uint64_t>(
        uint32_t guestAddress, size_t size)>;
    using MappingCheck = std::function<bool(uint32_t guestAddress, size_t size)>;
    using GuestAliasVisitor = std::function<bool(uint32_t guestAddress, size_t size)>;

    Sm3dlPicaPhysicalMemoryView(
        const NativeA32Memory& memory,
        std::vector<Sm3dlPicaPhysicalMemoryRegion> regions);
    Sm3dlPicaPhysicalMemoryView(
        std::vector<Sm3dlPicaPhysicalMemoryRegion> regions,
        ReadView readView, WriteGeneration writeGeneration = {},
        MappingCheck mappingCheck = {}, bool stableViews = false);

    [[nodiscard]] bool HasStableViews() const noexcept { return mStableViews; }
    std::optional<uint32_t> Translate(uint32_t physicalAddress,
                                      size_t size) const;
    std::optional<uint32_t> TranslateGuest(uint32_t guestAddress,
                                           size_t size) const;
    // Visit every mapped alias without allocating. False means no alias exists
    // or a visitor rejected one; observation must cover every alias.
    bool ForEachGuestAlias(uint32_t physicalAddress, size_t size,
                           const GuestAliasVisitor& visitor) const;
    // Longest mapped segment starting at guestAddress: a guest write may cross
    // the boundary between two mapped views, and each segment still has to be
    // attributed to its own physical range.
    std::optional<std::pair<uint32_t, size_t>> GuestSegment(
        uint32_t guestAddress, size_t size) const;
    // Mirror a completed CPU write through its physical aliases before GPU
    // ownership is invalidated. Never reads the untouched device-owned bytes.
    bool SynchronizeGuestWrite(NativeA32Memory& memory,
                               uint32_t guestAddress, size_t size) const;
    [[nodiscard]] bool HasNativeMemory() const noexcept {
        return mNativeMemory != nullptr;
    }
    [[nodiscard]] bool HasPhysicalAliases() const noexcept {
        return mHasPhysicalAliases;
    }
    std::optional<std::span<const uint8_t>> View(
        uint32_t physicalAddress, size_t size) const;
    std::optional<std::pair<std::span<const uint8_t>, uint32_t>> ViewWithGuest(
        uint32_t physicalAddress, size_t size) const;
    std::optional<uint64_t> RangeWriteGeneration(uint32_t physicalAddress,
                                                 size_t size) const;
    [[nodiscard]] bool TranslateSingleGuest(uint32_t physicalAddress,
                                            size_t size,
                                            uint32_t& guestOut) const noexcept {
        if (mNativeMemory == nullptr || mHasPhysicalAliases || size == 0U) {
            return false;
        }
        for (const auto& region : mValidRegions) {
            const uint32_t offset = physicalAddress - region.PhysicalBaseAddress;
            if (offset < region.Size && size <= region.Size - offset) {
                guestOut = region.GuestBaseAddress + offset;
                return true;
            }
        }
        return false;
    }
    [[nodiscard]] std::optional<uint64_t> RangeWriteGenerationGuest(
        uint32_t guestAddress, size_t size) const noexcept {
        return mNativeMemory != nullptr
                   ? NativeRangeWriteGeneration(guestAddress, size)
                   : std::nullopt;
    }
    [[nodiscard]] bool ReadRangePageWriteGenerationsGuest(
        uint32_t guestAddress, size_t size,
        std::vector<uint64_t>& pageGenerations,
        uint64_t& minGenerationOut,
        uint64_t& maxGenerationOut) const;
    uint64_t GlobalWriteCertificate() const noexcept;
    uint64_t GlobalWriteCertificateAcquire() const noexcept;
    uint64_t GpuRegisteredPagesWriteGen() const noexcept;
    uint64_t GpuRegisteredPagesWriteGenAcquire() const noexcept;
    bool RegisterGpuPagesGuest(uint32_t guestAddress,
                               size_t size) const noexcept;
    bool Read(uint32_t physicalAddress, std::span<uint8_t> output) const;
    bool ReadWithGuest(uint32_t physicalAddress, std::span<uint8_t> output,
                       uint32_t& guestAddressOut) const;
    bool ReadGuest(uint32_t guestAddress,
                   std::span<uint8_t> output) const;
    std::span<const uint8_t> ViewGuest(uint32_t address, size_t size) const {
        if (mNativeMemory != nullptr) {
            const auto view = NativeReadView(address, size);
            return view.size() == size ? view : std::span<const uint8_t>{};
        }
        if (!mReadView) return {};
        const auto view = mReadView(address, size);
        return view.size() == size ? view : std::span<const uint8_t>{};
    }

  private:
    std::span<const uint8_t> NativeReadView(uint32_t guestAddress,
                                            size_t size) const;
    bool NativeReadBytes(uint32_t guestAddress,
                         std::span<uint8_t> output) const;
    std::optional<uint64_t> NativeRangeWriteGeneration(
        uint32_t guestAddress, size_t size) const noexcept;
    bool NativeIsMapped(uint32_t guestAddress, size_t size) const noexcept;

    std::vector<Sm3dlPicaPhysicalMemoryRegion> mRegions;
    std::vector<Sm3dlPicaPhysicalMemoryRegion> mValidRegions;
    ReadView mReadView;
    WriteGeneration mWriteGeneration;
    MappingCheck mMappingCheck;
    const NativeA32Memory* mNativeMemory = nullptr;
    bool mStableViews = false;
    bool mHasPhysicalAliases = false;
};

// Frontend CMDBUF_JUMP0/1 reader over this view: physical address -> words
// and guest address. The view must outlive the frontend.
Sm3dlPicaCommandBufferReader MakeSm3dlPicaCommandBufferReader(
    const Sm3dlPicaPhysicalMemoryView& view);
Sm3dlPicaCommandBufferViewReader MakeSm3dlPicaCommandBufferViewReader(
    const Sm3dlPicaPhysicalMemoryView& view);

enum class Sm3dlPicaResourceKind : uint8_t {
    IndexBuffer,
    VertexLoader,
    Texture,
};

struct Sm3dlPicaResourceSnapshot {
    Sm3dlPicaResourceSnapshot() noexcept = default;

    // Fast-hit constructor for cached geometry snapshots (avoids zeroing
    // fields and overwriting them immediately after).
    Sm3dlPicaResourceSnapshot(
        Sm3dlPicaResourceKind kind, uint8_t slot, uint32_t physicalAddress,
        uint32_t firstElement,
        const std::shared_ptr<const std::vector<uint8_t>>& sharedBytes,
        uint64_t contentVersion, uint32_t sharedByteOffset = 0U,
        uint32_t sharedByteSize = 0U, uint64_t sharedBackingVersion = 0U) noexcept
        : SharedBytes(sharedBytes),
          SharedBackingVersion(sharedBackingVersion),
          ContentVersion(contentVersion),
          PhysicalAddress(physicalAddress),
          FirstElement(firstElement),
          SharedByteOffset(sharedByteOffset),
          SharedByteSize(sharedByteSize),
          Kind(kind),
          Slot(slot),
          ContentVersionAvailable(true) {}

    // Fast-hit constructor for cached texture snapshots.
    Sm3dlPicaResourceSnapshot(
        Sm3dlPicaResourceKind kind, uint8_t slot, uint32_t physicalAddress,
        const std::shared_ptr<const std::vector<uint8_t>>& sharedBytes,
        uint64_t contentHash, uint64_t baseLevelContentHash) noexcept
        : SharedBytes(sharedBytes),
          ContentHash(contentHash),
          BaseLevelContentHash(baseLevelContentHash),
          PhysicalAddress(physicalAddress),
          Kind(kind),
          Slot(slot),
          ContentHashAvailable(true),
          BaseLevelContentHashAvailable(true) {}

    std::vector<uint8_t> Bytes;
    std::shared_ptr<const std::vector<uint8_t>> SharedBytes;
    // Optional per-4 KiB zero-seeded CRC32/CRC32C hashes for large dynamic
    // textures (>= 128 KiB), reused by downstream dirty-tile atlas diffing.
    std::shared_ptr<const std::vector<uint64_t>> SharedPageHashes;
    // Explicit GPU producers of this immutable snapshot. Referenced bytes are
    // not CPU payload: their slots in ResolvedBytes are zeroed and must be
    // replaced by the immutable GPU version. Only uncovered bytes come from RAM.
    std::vector<Fast::Renderer3ds::PicaTextureCopyReference> CopyReferences;
    uint64_t SharedBackingVersion = 0;
    uint64_t ContentHash = 0;
    uint64_t ContentVersion = 0;
    uint64_t BaseLevelContentHash = 0;
    uint32_t PhysicalAddress = 0;
    uint32_t FirstElement = 0;
    uint32_t SharedByteOffset = 0;
    uint32_t SharedByteSize = 0;
    // Optional presentation texture extent; native decoded PICA state stays intact.
    uint16_t ReplacementWidth = 0;
    uint16_t ReplacementHeight = 0;
    Sm3dlPicaResourceKind Kind = Sm3dlPicaResourceKind::VertexLoader;
    uint8_t Slot = 0;
    bool ContentHashAvailable = false;
    bool ContentVersionAvailable = false;
    bool BaseLevelContentHashAvailable = false;

    [[nodiscard]] std::span<const uint8_t> ResolvedBytes() const noexcept {
        if (SharedBytes != nullptr) {
            if (SharedByteSize != 0U) {
                return std::span<const uint8_t>(
                    SharedBytes->data() + SharedByteOffset, SharedByteSize);
            }
            return std::span<const uint8_t>(*SharedBytes);
        }
        return std::span<const uint8_t>(Bytes);
    }
};
static_assert(std::is_nothrow_move_constructible_v<Sm3dlPicaResourceSnapshot>);

// Inline-storage small vector for non-trivial elements: holds up to InlineCap
// entries inside the object with no heap allocation or zero-initialization of
// unused slots, spilling to a heap allocation when a draw exceeds InlineCap.
template <typename T, size_t InlineCap>
class Sm3dlPicaSmallVector {
    static_assert(InlineCap > 0U);
    static_assert(std::is_nothrow_move_constructible_v<T>);
    static_assert(std::is_nothrow_move_assignable_v<T>);

  public:
    using value_type = T;
    using size_type = size_t;
    using iterator = T*;
    using const_iterator = const T*;

    Sm3dlPicaSmallVector() noexcept
        : mData(InlinePtr()), mSize(0U), mCapacity(InlineCap) {}

    ~Sm3dlPicaSmallVector() noexcept {
        std::destroy_n(mData, mSize);
        if (!IsInline()) {
            std::allocator<T>{}.deallocate(mData, mCapacity);
        }
    }

    Sm3dlPicaSmallVector(const Sm3dlPicaSmallVector& other)
        : mData(InlinePtr()), mSize(0U), mCapacity(InlineCap) {
        if (other.mSize > InlineCap) {
            mData = std::allocator<T>{}.allocate(other.mSize);
            mCapacity = other.mSize;
        }
        try {
            std::uninitialized_copy_n(other.mData, other.mSize, mData);
            mSize = other.mSize;
        } catch (...) {
            if (!IsInline()) {
                std::allocator<T>{}.deallocate(mData, mCapacity);
                mData = InlinePtr();
                mCapacity = InlineCap;
            }
            throw;
        }
    }

    Sm3dlPicaSmallVector& operator=(const Sm3dlPicaSmallVector& other) {
        if (this == &other) return *this;
        clear();
        if (other.mSize > mCapacity) {
            reserve(other.mSize);
        }
        std::uninitialized_copy_n(other.mData, other.mSize, mData);
        mSize = other.mSize;
        return *this;
    }

    Sm3dlPicaSmallVector(Sm3dlPicaSmallVector&& other) noexcept {
        if (!other.IsInline()) {
            mData = other.mData;
            mSize = other.mSize;
            mCapacity = other.mCapacity;
            other.mData = other.InlinePtr();
            other.mSize = 0U;
            other.mCapacity = InlineCap;
        } else {
            mData = InlinePtr();
            mCapacity = InlineCap;
            mSize = other.mSize;
            if (mSize != 0U) {
                std::uninitialized_move_n(other.mData, mSize, mData);
                std::destroy_n(other.mData, mSize);
                other.mSize = 0U;
            }
        }
    }

    Sm3dlPicaSmallVector& operator=(Sm3dlPicaSmallVector&& other) noexcept {
        if (this == &other) return *this;
        if (mSize != 0U) {
            std::destroy_n(mData, mSize);
            mSize = 0U;
        }
        if (!other.IsInline()) {
            if (!IsInline()) {
                std::allocator<T>{}.deallocate(mData, mCapacity);
            }
            mData = other.mData;
            mSize = other.mSize;
            mCapacity = other.mCapacity;
            other.mData = other.InlinePtr();
            other.mSize = 0U;
            other.mCapacity = InlineCap;
        } else if (other.mSize != 0U) {
            mSize = other.mSize;
            std::uninitialized_move_n(other.mData, mSize, mData);
            std::destroy_n(other.mData, mSize);
            other.mSize = 0U;
        }
        return *this;
    }

    void reserve(size_t newCap) {
        if (newCap <= mCapacity) return;
        GrowTo(newCap);
    }

    void clear() noexcept {
        if (mSize != 0U) {
            std::destroy_n(mData, mSize);
            mSize = 0U;
        }
    }

    void resize(size_t newSize) {
        if (newSize < mSize) {
            std::destroy_n(mData + newSize, mSize - newSize);
            mSize = newSize;
            return;
        }
        if (newSize > mSize) {
            if (newSize > mCapacity) {
                GrowTo(newSize);
            }
            std::uninitialized_value_construct_n(mData + mSize, newSize - mSize);
            mSize = newSize;
        }
    }

    void shrink_to_fit() noexcept {
        if (mSize == 0U && !IsInline()) {
            std::allocator<T>{}.deallocate(mData, mCapacity);
            mData = InlinePtr();
            mCapacity = InlineCap;
        }
    }

    template <typename... Args>
    T& emplace_back(Args&&... args) {
        if (mSize == mCapacity) [[unlikely]] {
            GrowTo(mCapacity * 2U);
        }
        T* slot = ::new (static_cast<void*>(mData + mSize))
            T(std::forward<Args>(args)...);
        ++mSize;
        return *slot;
    }

    void push_back(const T& value) { (void)emplace_back(value); }
    void push_back(T&& value) { (void)emplace_back(std::move(value)); }

    void pop_back() noexcept {
        --mSize;
        std::destroy_at(mData + mSize);
    }

    iterator erase(const_iterator pos) noexcept {
        const size_t idx = static_cast<size_t>(pos - mData);
        for (size_t i = idx + 1U; i < mSize; ++i) {
            mData[i - 1U] = std::move(mData[i]);
        }
        --mSize;
        std::destroy_at(mData + mSize);
        return mData + idx;
    }

    [[nodiscard]] T* data() noexcept { return mData; }
    [[nodiscard]] const T* data() const noexcept { return mData; }
    [[nodiscard]] size_t size() const noexcept { return mSize; }
    [[nodiscard]] size_t capacity() const noexcept { return mCapacity; }
    [[nodiscard]] bool empty() const noexcept { return mSize == 0U; }
    [[nodiscard]] iterator begin() noexcept { return mData; }
    [[nodiscard]] iterator end() noexcept { return mData + mSize; }
    [[nodiscard]] const_iterator begin() const noexcept { return mData; }
    [[nodiscard]] const_iterator end() const noexcept { return mData + mSize; }
    [[nodiscard]] T& front() noexcept { return mData[0]; }
    [[nodiscard]] const T& front() const noexcept { return mData[0]; }
    [[nodiscard]] T& back() noexcept { return mData[mSize - 1U]; }
    [[nodiscard]] const T& back() const noexcept { return mData[mSize - 1U]; }
    [[nodiscard]] T& operator[](size_t index) noexcept { return mData[index]; }
    [[nodiscard]] const T& operator[](size_t index) const noexcept {
        return mData[index];
    }

  private:
    [[nodiscard]] T* InlinePtr() noexcept {
        return std::launder(reinterpret_cast<T*>(mInline));
    }
    [[nodiscard]] const T* InlinePtr() const noexcept {
        return std::launder(reinterpret_cast<const T*>(mInline));
    }
    [[nodiscard]] bool IsInline() const noexcept { return mData == InlinePtr(); }

    [[gnu::noinline]] void GrowTo(size_t newCap) {
        T* const next = std::allocator<T>{}.allocate(newCap);
        std::uninitialized_move_n(mData, mSize, next);
        std::destroy_n(mData, mSize);
        if (!IsInline()) {
            std::allocator<T>{}.deallocate(mData, mCapacity);
        }
        mData = next;
        mCapacity = newCap;
    }

    T* mData;
    size_t mSize;
    size_t mCapacity;
    alignas(T) std::byte mInline[InlineCap * sizeof(T)];
};

struct Sm3dlPicaDrawSubmission {
    Sm3dlPicaDrawSubmission() = default;

    Sm3dlPicaDrawSubmission(uint64_t id,
                            const Sm3dlPicaDrawPacket& packet)
        : Id(id), Packet(packet) {
    }

    Sm3dlPicaDrawSubmission(uint64_t id,
                            const Sm3dlPicaDrawPacketSource& source)
        : Id(id), Packet(source) {
    }

    Sm3dlPicaDrawSubmission(uint64_t id,
                            const Sm3dlPicaDrawPacket& packet,
                            Sm3dlPicaUninitializedTag tag)
        : Id(id), Packet(packet), State(tag) {
    }

    Sm3dlPicaDrawSubmission(uint64_t id,
                            const Sm3dlPicaDrawPacketSource& source,
                            Sm3dlPicaUninitializedTag tag)
        : Id(id), Packet(source), State(tag) {
    }

    Sm3dlPicaDrawSubmission(uint64_t id,
                            const Sm3dlPicaDrawPacket& packet,
                            const Sm3dlPicaDecodedDrawState& predecodedState)
        : Id(id), Packet(packet), State(predecodedState) {
    }

    Sm3dlPicaDrawSubmission(uint64_t id,
                            const Sm3dlPicaDrawPacketSource& source,
                            const Sm3dlPicaDecodedDrawState& predecodedState)
        : Id(id), Packet(source), State(predecodedState) {
    }

    uint64_t Id = 0;
    Sm3dlPicaDrawPacket Packet;
    Sm3dlPicaDecodedDrawState State;
    uint32_t MinimumVertexIndex = 0;
    uint32_t MaximumVertexIndex = 0;
    Sm3dlPicaSmallVector<Sm3dlPicaResourceSnapshot, 8> Resources;
};
static_assert(std::is_nothrow_move_constructible_v<Sm3dlPicaDrawSubmission>);

struct Sm3dlPicaCompletionSubmission {
    uint64_t Id = 0;
    uint64_t AfterDrawSubmissionId = 0;
    Sm3dlPicaInterruptId Interrupt = Sm3dlPicaInterruptId::P3d;
};

struct Sm3dlPicaDisplayTransferSubmission {
    uint64_t CompletionId = 0;
    uint64_t AfterDrawSubmissionId = 0;
    uint32_t InputPhysicalAddress = 0;
    uint32_t OutputPhysicalAddress = 0;
    Sm3dlPicaDisplayTransfer Transfer;
    // A restored render target may need one GPU replay after its portable CPU
    // fallback already delivered the guest PPF interrupt.
    bool SignalInterrupt = true;
    // Native lines from the start of the render target at
    // InputPhysicalAddress to the transfer's source (SetSubRectDisplayTransfers).
    uint16_t InputLineOffset = 0;
    // SetGpuRawCopyDisplayTransfers: the ordered raw-copy versions that own
    // the source bytes; non-empty means the GPU derives the source from them.
    std::vector<Fast::Renderer3ds::PicaTextureCopyReference> InputCopyReferences;
    // Visible LCD sub-rectangle inside a padded display transfer output
    // (portrait coordinates, post-scaling). All zeros mean the full transfer.
    uint16_t ScanoutCropX = 0;
    uint16_t ScanoutCropY = 0;
    uint16_t ScanoutCropWidth = 0;
    uint16_t ScanoutCropHeight = 0;
    // The shown rectangle again, in parts of a pixel (same coordinates as
    // ScanoutCrop*; unused while the width or height is zero). It may reach
    // past the transfer, where the edge pixels repeat. A presenter that
    // reads it lets a region that follows something glide instead of
    // stepping a pixel at a time; one that does not shows ScanoutCrop*.
    float ScanoutSourceX = 0.0F;
    float ScanoutSourceY = 0.0F;
    float ScanoutSourceWidth = 0.0F;
    float ScanoutSourceHeight = 0.0F;
    // Optional PiP height fraction (0 = default 1/3 of window height).
    float PictureInPictureHeightFraction = 0.0F;
    // Optional normalized [0..1] window presentation rectangle (origin top-left).
    // Non-positive width or height uses the default placement for PresentationMode.
    float PresentRectX = 0.0F;
    float PresentRectY = 0.0F;
    float PresentRectWidth = 0.0F;
    float PresentRectHeight = 0.0F;
    // > 0: the picture shows through a circle inscribed in the presentation
    // rectangle (soft edge), blended over what is already presented.
    float PresentRoundMask = 0.0F;
    // SetGpuRawCopyDisplayTransfers: true for a tiled -> tiled display transfer
    // directly out of a live GPU color render target whose output is registered
    // as a GPU copy producer (no CPU round trip).
    bool DirectTargetCopy = false;

    [[nodiscard]] bool IsCopyProducerTransfer() const noexcept {
        return Transfer.TextureCopyBytes != 0U || !InputCopyReferences.empty() || DirectTargetCopy;
    }
};

struct Sm3dlPicaMemoryFillSubmission {
    uint64_t CompletionId = 0;
    uint64_t BeforeDrawSubmissionId = 0;
    uint32_t StartPhysicalAddress = 0;
    uint32_t EndPhysicalAddress = 0;
    uint32_t Value = 0;
    uint16_t Control = 0;
    std::optional<Sm3dlPicaInterruptId> Interrupt;
    // Monotonic completion-stream watermark captured when this fill was
    // submitted, used to preserve exact fill vs. display-transfer ordering when
    // zero draws occur between them (e.g. a cleared blank screen sharing VRAM).
    uint64_t OrderCompletionId = 0;
};

struct Sm3dlPicaSubmissionBatch {
    std::vector<Sm3dlPicaDrawSubmission> Draws;
    std::vector<Sm3dlPicaCompletionSubmission> Completions;
    std::vector<Sm3dlPicaDisplayTransferSubmission> DisplayTransfers;
    std::vector<Sm3dlPicaMemoryFillSubmission> MemoryFills;

    bool Empty() const noexcept {
        return Draws.empty() && Completions.empty() &&
               DisplayTransfers.empty() && MemoryFills.empty();
    }
};

struct Sm3dlPicaSubmissionRuntimeProfile {
    uint64_t DrawCalls = 0;
    uint64_t TotalNanoseconds = 0;
    uint64_t PacketCopyNanoseconds = 0;
    uint64_t DecodeNanoseconds = 0;
    uint64_t VertexCaptureNanoseconds = 0;
    uint64_t TextureCaptureNanoseconds = 0;
    uint64_t EnqueueNanoseconds = 0;
    uint64_t IndexBytes = 0;
    uint64_t VertexBytes = 0;
    uint64_t TextureBytes = 0;
    uint64_t TextureSnapshotCacheHits = 0;
    uint64_t TextureSnapshotCacheMisses = 0;
    uint64_t TextureSnapshotComparedBytes = 0;
    uint64_t TextureSnapshotCopiedBytes = 0;
    uint64_t GeometrySnapshotCacheHits = 0;
    uint64_t GeometrySnapshotCacheMisses = 0;
    uint64_t GeometrySnapshotVersionHits = 0;
    uint64_t GeometrySnapshotVersionMisses = 0;
    uint64_t GeometrySnapshotComparedBytes = 0;
    uint64_t GeometrySnapshotCopiedBytes = 0;
    uint64_t TextureCopyReferences = 0;
    uint64_t TextureCopyReferencedBytes = 0;
};

class Sm3dlNativePicaSubmissionQueue final : public Sm3dlPicaPacketSink {
  public:
    using TexturePayloadTransform =
        std::function<void(const Sm3dlPicaTextureState&,
                           std::span<std::uint8_t>)>;
    using TextureSnapshotTransform = std::function<void(
        const Sm3dlPicaTextureState&, Sm3dlPicaResourceSnapshot&)>;
    void SetTextureSnapshotTransform(TextureSnapshotTransform transform) {
        mTextureSnapshotTransform = std::move(transform);
    }

    explicit Sm3dlNativePicaSubmissionQueue(
        Sm3dlPicaPhysicalMemoryView memory,
        bool deferGpuBackedDisplayTransfers = false);
    ~Sm3dlNativePicaSubmissionQueue() override;
    void SetRuntimeProfilingEnabled(bool enabled);
    // config/offload_capture: texture hashes in one pass over the bytes,
    // geometry content hashes only when a savestate needs them, index
    // ranges remembered with the cached index bytes. Same snapshots, same
    // hashes; false keeps the previous passes.
    void SetLeanCapture(bool enabled) noexcept { mLeanCapture = enabled; }
    // A display transfer from inside a known color target, at the start of
    // one of its tile rows, is that target's sub-rectangle and goes to the
    // GPU with InputLineOffset (SM3DL draws its bottom screen into the lower
    // lines of the top target). Off: such a source stays on the CPU path.
    void SetSubRectDisplayTransfers(bool enabled) noexcept { mSubRectDisplayTransfers = enabled; }
    // Raw texture copies out of a GPU render target (TextureCopyBytes != 0)
    // need a backend that keeps the copy on the GPU and pins its versions
    // (SetPinnedPicaTextureCopies: Vulkan only). Disabled, the copy stays on
    // the CPU path and reads the guest bytes of the source, which are stale
    // relative to the GPU render (a captured-screen transition shows the old
    // bytes instead of the frame).
    void SetGpuRawTextureCopies(bool enabled) noexcept { mGpuRawTextureCopies = enabled; }
    // A tiled -> tiled display transfer (an optional 2x1/2x2 box downscale)
    // whose source bytes are owned by GPU raw copies runs on the GPU too: its
    // output becomes one more raw-copy producer and the guest gets its PPF at
    // once, as from the CPU path. Off, such a transfer reads the copy back
    // through a lazy guest-memory readback (a render-thread sync per span).
    // Needs SetGpuRawTextureCopies and a backend that resolves
    // PicaDisplayTransferView::InputCopyReferences (deko3d).
    void SetGpuRawCopyDisplayTransfers(bool enabled) noexcept { mGpuRawCopyDisplayTransfers = enabled; }
    [[nodiscard]] bool HasRawCopyProducers() const noexcept {
        return mHasRawCopyProducers.load(std::memory_order_acquire);
    }
    [[nodiscard]] uint64_t RawCopyCaptureCount() const noexcept {
        return mRawCopyCaptures.load(std::memory_order_relaxed);
    }
    [[nodiscard]] uint64_t RawCopyB2lCaptureCount() const noexcept {
        return mRawCopyB2lCaptures.load(std::memory_order_relaxed);
    }
    [[nodiscard]] bool DefersGpuBackedDisplayTransfers() const noexcept {
        return mDeferGpuBackedDisplayTransfers;
    }
    [[nodiscard]] bool DefersRawTextureCopies() const noexcept {
        return mDeferGpuBackedDisplayTransfers && mGpuRawTextureCopies && HasGuestWriteObservation();
    }
    // Single-screen composition (ctr_single_screen.h). The next submitted draw
    // takes this viewport instead of the one its registers decode to (the
    // PICA viewport corner is unsigned 10-bit; a relocated element may need a
    // corner outside the target).
    void SetNextDrawViewport(const Sm3dlPicaViewportState& viewport) {
        mNextDrawViewport = viewport;
        mNextDrawOverrideMask |= kOverrideViewport;
    }
    // With SetNextDrawViewport: a rectangle of the draw's own framebuffer
    // (pixels, inclusive, before the move) outside which the draw shows
    // nothing: the element's measured bounds. Used by the tight clip
    // (config/single_screen_clip containing 2).
    void SetNextDrawSourceClip(const Sm3dlPicaScissorState& clip, bool force = false) {
        mNextDrawSourceClip = clip;
        mNextDrawOverrideMask |= kOverrideSourceClip;
        if (force) {
            mNextDrawOverrideMask |= kOverrideForceSourceClip;
        }
    }
    // The next submitted draw is clipped to this rectangle of the target it
    // is drawn to (PICA framebuffer pixels, inclusive), whatever its own
    // scissor and viewport give: a piece of a full-screen draw (the world
    // map's fade, ctr_single_screen.cpp).
    void SetNextDrawTargetClip(const Sm3dlPicaScissorState& clip) {
        mNextDrawTargetClip = clip;
        mNextDrawOverrideMask |= kOverrideTargetClip;
    }
    // Widescreen (ctr_single_screen.h). The next submitted draw carries this
    // placement on the widened top-screen target
    // (Sm3dlPicaViewportState::WidePlacement), with or without a viewport of
    // SetNextDrawViewport.
    // The next submitted draw carries these row facts
    // (Sm3dlPicaDecodedDrawState::FlatRows, config/interp_flat).
    void SetNextDrawFlatRows(const Sm3dlPicaFlatRowFacts& facts) noexcept {
        mNextDrawFlatRows = facts;
        mNextDrawOverrideMask |= kOverrideFlatRows;
    }
    void SetNextDrawWidescreen(uint8_t placement, float canvasShift) noexcept {
        mNextDrawWidePlacement = placement;
        mNextDrawWideCanvasShift = canvasShift;
        mNextDrawOverrideMask |= kOverrideWidescreen;
    }
    void SetNextDrawCompositionDomain(Sm3dlPicaCompositionDomain domain) noexcept {
        mNextDrawCompositionDomain = domain;
        mNextDrawOverrideMask |= kOverrideCompositionDomain;
    }
    void SetNextDrawCompositionLayer(Sm3dlPicaCompositionLayer layer) noexcept {
        mNextDrawCompositionLayer = layer;
        mNextDrawOverrideMask |= kOverrideCompositionLayer;
    }
    void SetNextDrawTemporalIdentity(const Fast::Renderer3ds::PicaTemporalIdentity& id) noexcept {
        mNextDrawTemporalIdentity = id;
        mNextDrawOverrideMask |= kOverrideTemporalIdentity;
    }
    // The next submitted draw has this row of its vertex shader's float
    // uniforms multiplied by `scale` in the packet the queue keeps (a
    // perspective projection's row of the presented horizontal axis, widened
    // for a wider target). The frontend's own state is not changed.
    void ScaleNextDrawVertexUniformRow(uint8_t row, float scale) noexcept {
        mNextDrawUniformRow = row;
        mNextDrawUniformRowScale = scale;
        mNextDrawOverrideMask |= kOverrideUniformRow;
    }
    // Transforms a 4-row perspective projection block (firstRow..firstRow+3)
    // in the next submitted draw's vertex float uniforms:
    //   row[firstRow + 0] = row[firstRow + 0] * scaleRow0 + pitchAddRow0FromRow3 * row[firstRow + 3]
    //   row[firstRow + 1] = row[firstRow + 1] * scaleRow1 + biasAddRow1FromRow3 * row[firstRow + 3]
    // Used for optional course camera zoom, vertical frustum tilt, and
    // sub-pixel HUD pulse transforms while leaving the single-row fast path
    // untouched at default settings.
    void TransformNextDrawProjectionRows(uint8_t firstRow, float scaleRow0,
                                         float pitchAddRow0FromRow3,
                                         float scaleRow1,
                                         float biasAddRow1FromRow3 = 0.0F) noexcept {
        mNextDrawProjFirstRow = firstRow;
        mNextDrawProjScaleRow0 = scaleRow0;
        mNextDrawProjPitchRow0 = pitchAddRow0FromRow3;
        mNextDrawProjScaleRow1 = scaleRow1;
        mNextDrawProjBiasRow1 = biasAddRow1FromRow3;
        mNextDrawOverrideMask |= kOverrideProjectionRows;
    }
    // The next submitted draw has these values added to its vertex shader's
    // float uniform rows firstRow to firstRow + 6, before the scale above
    // (the title demo's parallax sway: the camera rows c86-c92).
    void AddToNextDrawVertexUniformRows(uint8_t firstRow, const std::array<std::array<float, 4>, 7>& values) noexcept {
        mNextDrawRowAddFirst = firstRow;
        mNextDrawRowAdd = values;
        mNextDrawOverrideMask |= kOverrideRowAdd;
    }
    // The next submitted draw has the listed float uniform components (per
    // component x, y, z, w: bit n for row n) multiplied by `scale` (the title
    // prompt's alpha, faded with the lower screen's fade layer).
    void ScaleNextDrawVertexUniformComponents(const std::array<std::array<uint64_t, 2>, 4>& components,
                                              float scale) noexcept {
        mNextDrawScaledComponents = components;
        mNextDrawComponentScale = scale;
        mNextDrawOverrideMask |= kOverrideScaledComponents;
    }
    // The next submitted draw multiplies the destination colour by (r, g, b)
    // via fixed-function constant-colour blending (zero * src + const * dst)
    // with depth test/writes disabled. Used for smooth Pause scrim dimming
    // without altering the fragment shader key.
    void SetNextDrawBlendDim(float r, float g, float b) noexcept {
        mNextDrawBlendDim = {r, g, b, 1.0F};
        mNextDrawOverrideMask |= kOverrideBlendDim;
    }
    // Draws a smooth translucent dark cinema gradient scrim across the bottom
    // fraction of the active PICA color target strictly BEFORE the next draw
    // executes, keeping lifted caption glyphs on top at full brightness.
    void SetNextDrawBottomScrim(float alpha, float heightFrac) noexcept {
        mNextDrawBottomScrimAlpha = alpha;
        mNextDrawBottomScrimHeightFrac = heightFrac;
        mNextDrawOverrideMask |= kOverrideBottomScrim;
    }
    // The next submitted draw gets a dark outline of `guestPixels` drawn
    // under it from its own alpha (see Sm3dlPicaViewportState::GlyphOutline).
    void SetNextDrawGlyphOutline(float guestPixels, float gain = 1.0F) noexcept {
        mNextDrawGlyphOutline = guestPixels;
        mNextDrawGlyphOutlineGain = gain;
        mNextDrawOverrideMask |= kOverrideGlyphOutline;
    }
    // Redirects the next submitted draw to write into a different physical
    // colour target address (used when preserving a secondary screen into a
    // dedicated target while lifting HUD widgets onto a shared primary target).
    void SetNextDrawColorTarget(uint32_t colorPhysicalAddress) noexcept {
        mNextDrawColorTarget = colorPhysicalAddress;
        mNextDrawOverrideMask |= kOverrideColorTarget;
    }
    // Restricts the next non-indexed draw to a contiguous vertex subrange
    // [VertexOffset + vertexOffsetAdd, VertexOffset + vertexOffsetAdd + vertexCount).
    void SetNextDrawVertexSlice(uint32_t vertexOffsetAdd, uint32_t vertexCount) noexcept {
        mNextDrawVertexOffsetAdd = vertexOffsetAdd;
        mNextDrawVertexCount = vertexCount;
        mNextDrawOverrideMask |= kOverrideVertexSlice;
    }
    // Overrides the decoded framebuffer height of the next submitted draw
    // (used when lifting a 240x320 lower-screen HUD/subtitle draw onto a
    // shared 240x400 upper render target).
    void SetNextDrawFramebufferHeight(uint16_t height) noexcept {
        mNextDrawFramebufferHeight = height;
        mNextDrawOverrideMask |= kOverrideFramebufferHeight;
    }
    // Adds a fractional native-pixel offset to the next draw's viewport origin
    // without touching scissor state (used to recenter subpixel-nudged
    // fullscreen post-process/dim quads at high resolution scales).
    void SetNextDrawViewportSubpixelShift(float shiftX, float shiftY) noexcept {
        mNextDrawViewportSubpixelShiftX = shiftX;
        mNextDrawViewportSubpixelShiftY = shiftY;
        mNextDrawOverrideMask |= kOverrideViewportSubpixelShift;
    }
    // The next submitted draw reuses this already-decoded state (produced by
    // the single-screen composer from the exact same registers and Indexed
    // flag) instead of running DecodeSm3dlPicaDrawState a second time.
    // Consumed on the next SubmitDrawPacket/SubmitDrawPacketSource call.
    void SetNextDrawDecodedState(const Sm3dlPicaDecodedDrawState* state) noexcept {
        mNextDrawDecodedState = state;
    }
    // The next display transfer raises no guest interrupt when it executes:
    // the guest already had one for it (a transfer the single-screen composer
    // withheld and then submitted after all). Covers exactly one call.
    void SetNextDisplayTransferSilent() noexcept { mNextDisplayTransferSilent = true; }
    // Overrides the source physical address of the next display transfer
    // (paired with SetNextDrawColorTarget when preserving a secondary screen
    // into a dedicated target). Covers exactly one call.
    void SetNextDisplayTransferInputPhysical(uint32_t inputPhysicalAddress) noexcept {
        mNextDisplayTransferInputPhysical = inputPhysicalAddress;
    }
    // The next memory fill command does not queue the clear of the buffer that
    // starts at this guest address. The queue holds that clear instead and
    // queues the interrupt it would have raised, so the guest sees the fill
    // complete either way. The caller then decides, before the next draw is
    // submitted: DiscardHeldColorFill() keeps the buffer's contents,
    // RestoreHeldColorFill() queues the clear after all (ahead of the next
    // draw, without a second interrupt). Nothing is held when no draw was
    // submitted yet or when the command does not fill that address.
    void HoldNextColorFill(uint32_t guestStartAddress, bool holdPairedFill = false) {
        mHoldFillGuestStart = guestStartAddress;
        mHoldPairedFill = holdPairedFill;
    }
    void HoldNextAuxFill(uint32_t guestStartAddress) { mHoldAuxFillGuestStart = guestStartAddress; }
    [[nodiscard]] bool HasHeldColorFill() const;
    void DiscardHeldColorFill();
    void RestoreHeldColorFill();
    void RedirectHeldColorFill(uint32_t newStartPhysicalAddress);
    [[nodiscard]] bool LeanCapture() const noexcept { return mLeanCapture; }
    // Always counted, cumulative (logs/perf.txt): time inside the draw
    // submissions (the guest's GX command, on the guest thread) and the bytes
    // copied into snapshots and hashed there.
    struct CaptureCounters {
        uint64_t Draws = 0;
        uint64_t Nanoseconds = 0;
        uint64_t CopiedBytes = 0;
        uint64_t HashedBytes = 0;
        uint64_t IndexRangeReuses = 0;
    };
    [[nodiscard]] CaptureCounters Counters() const noexcept;
    [[nodiscard]] bool IsDynamicVertexBase(uint32_t baseAddress);
    [[nodiscard]] bool IsLockedByCurrentThread() const noexcept;
    void SetTexturePayloadTransform(TexturePayloadTransform transform);
    Sm3dlPicaSubmissionRuntimeProfile RuntimeProfile() const noexcept;

    // Guest-write observation for raw copy destinations. `registrar` traps
    // future writes into [guestAddress, guestAddress + byteCount) and returns
    // false when an escaped mutable pointer makes that range unobservable.
    // Without a registrar a raw copy cannot be assigned to the GPU: the queue
    // reports the failure instead of assuming ownership.
    using GuestWriteRegistrar =
        std::function<bool(uint32_t guestAddress, size_t byteCount)>;
    void BindGuestWriteObservation(GuestWriteRegistrar registrar);
    [[nodiscard]] bool HasGuestWriteObservation() const noexcept;
    // Entry point for the process memory's write observer. A guest write into a
    // producer's owned subrange removes exactly the bytes it covers, including a
    // same-value write, so a later snapshot never samples stale GPU bytes. Must
    // not be reached from the renderer's own materialization: that scope is
    // suppressed by the memory object.
    void NotifyGuestWrite(uint32_t guestAddress, size_t byteCount);
    // Invalidates any GPU raw-copy producer owning bytes in
    // [physicalAddress, physicalAddress + byteCount) when a higher-level filter
    // suppresses a right-eye TextureCopy/DisplayTransfer so a stale prior-frame
    // producer can never be attached to a subsequent transfer.
    void InvalidateRawCopyRange(uint32_t physicalAddress, size_t byteCount);
    // Appends the producers that still own copy destination bytes right now:
    // the versions a future snapshot can reference. The caller combines them
    // with the references of retained plans to pin the versions the backend
    // must keep alive; a superseded or CPU-overwritten producer is absent.
    void CollectLiveCopyReferences(
        std::vector<Fast::Renderer3ds::PicaTextureCopyReference>& out) const;
    // True when completionId still owns at least one physical span in
    // mRawCopyProducers (not yet superseded by a later GPU draw, memory fill,
    // newer copy, or CPU write).
    [[nodiscard]] bool HasLiveRawCopyProducer(uint64_t completionId) const;
    // Drains physical ranges whose raw-copy ownership was invalidated by a GPU
    // draw, GPU memory fill, or filter suppression so the guest thread can
    // discard obsolete deferred writes on NativeA32Memory.
    void TakeInvalidatedRawCopyRanges(
        std::vector<std::pair<uint32_t, size_t>>& out);
    // True when physicalAddress overlaps an active GPU raw-copy producer and is
    // not a known colour render target (so a DisplayTransfer reading from it is
    // an offscreen copy-display-transfer rather than an LCD scanout transfer).
    [[nodiscard]] bool IsNonRenderTargetRawCopyInput(
        uint32_t physicalAddress) const noexcept;

    bool SubmitHardwareRegisterWrite(
        const Sm3dlPicaHardwareRegisterWrite& write,
        std::string* error = nullptr) override;
    bool SubmitDrawPacket(const Sm3dlPicaDrawPacket& packet,
                          std::string* error = nullptr) override;
    // The packet is constructed in the queue's own submission (one copy of
    // the frontend state instead of two).
    bool SubmitDrawPacketSource(const Sm3dlPicaDrawPacketSource& source,
                                std::string* error = nullptr) override;
    bool QueuesInterruptsAfterGpuWork() const noexcept override {
        return true;
    }
    bool SubmitInterruptAfterGpuWork(
        Sm3dlPicaInterruptId interrupt,
        std::string* error = nullptr) override;
    bool SubmitDisplayTransfer(
        const Sm3dlPicaDisplayTransfer& transfer, bool* deferredToGpu,
        std::string* error = nullptr,
        bool* cpuCopySuppressed = nullptr) override;
    bool SubmitMemoryFill(
        const Sm3dlPicaMemoryFillCommand& command, bool* deferredToGpu,
        std::string* error = nullptr) override;
    void BeginCommandListBatch() override;
    void EndCommandListBatch() override;
    void SetNextRawCopyPreObserved(bool preObserved) noexcept override {
        mNextRawCopyPreObserved = preObserved;
    }

    std::span<const Sm3dlPicaDrawSubmission> PendingDraws() const;
    // Enabled texture units drawn as disabled because they have no texels
    // (zero width or height, format 14 or 15).
    uint64_t InvalidTexturesDisabled() const noexcept { return mInvalidTexturesDisabled; }
    std::vector<Sm3dlPicaDrawSubmission> TakePendingDraws();
    void TakePendingDraws(
        std::vector<Sm3dlPicaDrawSubmission>& destination);
    std::span<const Sm3dlPicaCompletionSubmission> PendingCompletions() const;
    // All four pending lists in one step: with the GX worker adding to the
    // queue from its own thread, separate takes could split a draw from the
    // completion or transfer that follows it.
    void TakePendingAll(
        std::vector<Sm3dlPicaDrawSubmission>& draws,
        std::vector<Sm3dlPicaCompletionSubmission>& completions,
        std::vector<Sm3dlPicaDisplayTransferSubmission>& displayTransfers,
        std::vector<Sm3dlPicaMemoryFillSubmission>& memoryFills);
    std::vector<Sm3dlPicaCompletionSubmission> TakePendingCompletions();
    std::span<const Sm3dlPicaDisplayTransferSubmission>
    PendingDisplayTransfers() const;
    std::vector<Sm3dlPicaDisplayTransferSubmission>
    TakePendingDisplayTransfers();
    std::span<const Sm3dlPicaMemoryFillSubmission> PendingMemoryFills() const;
    std::vector<Sm3dlPicaMemoryFillSubmission> TakePendingMemoryFills();
    Sm3dlPicaSubmissionBatch TakePendingBatch();
    bool IsQuiescent() const noexcept;
    [[nodiscard]] uint64_t LastSubmittedDrawId() const;
    // Updates the viewport CornerX (and re-maps any included scissor) of a
    // draw still staged or pending in this queue (identified by SubmissionId).
    // Used by CtrWidescreenFilter to finalize same-pass bottom-aligned
    // subtitle placement before the lower pass finishes without 1-frame lag.
    bool PatchQueuedDrawViewportCornerX(uint64_t submissionId, int16_t newCornerX,
                                        const Sm3dlPicaViewportState& guestViewport,
                                        const Sm3dlPicaScissorState& guestClip);
    void RestoreGpuColorRenderTargetOwnership(
        std::span<const uint32_t> colorPhysicalAddresses);
    bool RenderTargetWrittenSinceDraw(uint32_t physicalAddress) const;
    struct RawStateSnapshot;
    std::shared_ptr<const RawStateSnapshot> CaptureRawStateSnapshot(
        bool includeSoftCaches = true) const;
    static nlohmann::json EncodeRawStateSnapshot(const RawStateSnapshot& raw);
    nlohmann::json CaptureState(bool includeSoftCaches = true) const;
    bool RestoreState(const nlohmann::json& state,
                      std::string* error = nullptr);

  private:
    static constexpr uint64_t MixSnapshotKey64(uint64_t x) noexcept {
      x ^= x >> 33U;
      x *= 0xff51afd7ed558ccdULL;
      x ^= x >> 33U;
      x *= 0xc4ceb9fe1a85ec53ULL;
      return x ^ (x >> 33U);
    }

    struct GeometrySnapshotKey {
      Sm3dlPicaResourceKind Kind = Sm3dlPicaResourceKind::VertexLoader;
      uint8_t Slot = 0;
      uint32_t PhysicalAddress = 0;
      size_t Size = 0;

      [[nodiscard]] uint64_t PackedHeader() const noexcept {
        return (static_cast<uint64_t>(PhysicalAddress) << 32U) |
               (static_cast<uint64_t>(Slot) << 8U) |
               static_cast<uint64_t>(static_cast<uint8_t>(Kind));
      }

      [[nodiscard]] bool operator==(const GeometrySnapshotKey &rhs) const noexcept {
        return ((PackedHeader() ^ rhs.PackedHeader()) | (Size ^ rhs.Size)) == 0U;
      }
    };

    struct GeometrySnapshotKeyHash {
      size_t operator()(const GeometrySnapshotKey &key) const noexcept {
        return static_cast<size_t>(MixSnapshotKey64(
            key.PackedHeader() ^ (static_cast<uint64_t>(key.Size) * 0x9e3779b97f4a7c15ULL)));
      }
    };

    struct GeometrySnapshotCacheEntry {
      std::shared_ptr<const std::vector<uint8_t>> Bytes;
      uint64_t SharedBackingVersion = 0;
      uint32_t SharedByteOffset = 0;
      uint32_t SharedByteSize = 0;
      uint32_t VertexBaseAddress = 0;
      mutable uint64_t ContentHash = 0;
      // Lean capture: the hash of Bytes is computed when first needed
      // (savestate); a restored entry without bytes always has it.
      mutable bool ContentHashValid = true;
      // Index range of Bytes read as 8- or 16-bit indices (lean capture):
      // 0 = not computed, 1 = 8-bit, 2 = 16-bit.
      uint8_t IndexRangeKind = 0;
      uint32_t IndexMinimum = 0;
      uint32_t IndexMaximum = 0;
      uint64_t ContentVersion = 0;
      uint64_t SourceWriteGeneration = 0;
      uint64_t LastVerifiedGlobalCert = 0;
      uint64_t LastFalseShareEpoch = 0;
      uint64_t LastUsedSequence = 0;
      uint64_t LastTouchEpoch = ~0ULL;
      uint32_t CachedGuestAddress = 0;
      uint8_t RecentFalseShares = 0;
      bool HasCachedGuestAddress = false;
      // Intrusive doubly-linked LRU pointers (GeometrySnapshotCacheMap::value_type*).
      void* LruPrev = nullptr;
      void* LruNext = nullptr;

      [[nodiscard]] std::span<const uint8_t> ResolvedSpan() const noexcept {
        if (Bytes == nullptr) return {};
        if (SharedByteSize != 0U) {
          return std::span<const uint8_t>(Bytes->data() + SharedByteOffset,
                                          SharedByteSize);
        }
        return std::span<const uint8_t>(*Bytes);
      }
    };

    // Coalesced backing vertex buffer span shared by sub-meshes of the same
    // base vertex buffer (NW4C/BCH models reuse one base vertex array across
    // dozens of sub-mesh draws with overlapping index ranges).
    struct VertexSpanEntry {
      uint32_t StartAddress = 0;
      uint32_t ByteSize = 0;
      uint32_t BackingOffset = 0;
      uint32_t BaseRelativeOffset = 0;
      std::shared_ptr<const std::vector<uint8_t>> Bytes;
      uint64_t ContentVersion = 0;
      uint64_t SharedBackingVersion = 0;
      uint64_t SourceWriteGeneration = 0;
      uint64_t LastUsedSequence = 0;
      uint32_t CachedGuestAddress = 0;
      bool HasCachedGuestAddress = false;
    };

    struct GeometryContentIndexKey {
      size_t ByteCount = 0U;
      uint64_t Fingerprint = 0U;

      [[nodiscard]] bool operator==(
          const GeometryContentIndexKey& rhs) const noexcept = default;
    };

    struct GeometryContentIndexKeyHash {
      size_t operator()(const GeometryContentIndexKey& key) const noexcept {
        return static_cast<size_t>(MixSnapshotKey64(
            key.Fingerprint ^
            (static_cast<uint64_t>(key.ByteCount) * 0x9e3779b97f4a7c15ULL)));
      }
    };

    struct GeometryContentAlias {
      std::shared_ptr<const std::vector<uint8_t>> Bytes;
      uint32_t SharedByteOffset = 0U;
      uint32_t SharedByteSize = 0U;
      uint64_t SharedBackingVersion = 0U;
      uint64_t ContentVersion = 0U;
      uint64_t ContentHash = 0U;
      uint8_t IndexRangeKind = 0U;
      uint32_t IndexMinimum = 0U;
      uint32_t IndexMaximum = 0U;
      bool ContentHashValid = false;
      uint64_t LastUsedSequence = 0U;

      [[nodiscard]] std::span<const uint8_t> ResolvedSpan() const noexcept {
        if (Bytes == nullptr) return {};
        if (SharedByteSize != 0U) {
          return std::span<const uint8_t>(Bytes->data() + SharedByteOffset,
                                          SharedByteSize);
        }
        return std::span<const uint8_t>(*Bytes);
      }
    };

    struct TextureContentIndexKey {
      size_t ByteCount = 0U;
      size_t BaseLevelBytes = 0U;
      uint64_t Fingerprint = 0U;
      uint8_t Format = 0U;

      [[nodiscard]] bool operator==(
          const TextureContentIndexKey& rhs) const noexcept = default;
    };

    struct TextureContentIndexKeyHash {
      size_t operator()(const TextureContentIndexKey& key) const noexcept {
        return static_cast<size_t>(MixSnapshotKey64(
            key.Fingerprint ^
            (static_cast<uint64_t>(key.ByteCount) * 0x9e3779b97f4a7c15ULL) ^
            (static_cast<uint64_t>(key.BaseLevelBytes) * 0xbf58476d1ce4e5b9ULL) ^
            (static_cast<uint64_t>(key.Format) << 56U)));
      }
    };

    struct TextureContentAlias {
      std::shared_ptr<const std::vector<uint8_t>> Bytes;
      std::shared_ptr<const std::vector<uint64_t>> PageHashes;
      uint64_t SourceHash = 0U;
      uint64_t ContentHash = 0U;
      uint64_t BaseLevelContentHash = 0U;
      uint64_t LastUsedSequence = 0U;
    };

    struct DeferredVertexCapture {
      size_t StagedDrawIndex = 0;
      size_t ResourceIndex = 0;
      uint32_t BaseAddress = 0;
      uint32_t PhysicalAddress = 0;
      uint32_t ByteSize = 0;
      uint32_t FirstElement = 0;
      uint8_t Slot = 0;
    };

    struct TextureSnapshotKey {
      uint32_t PhysicalAddress = 0;
      uint16_t Width = 0;
      uint16_t Height = 0;
      int16_t LodBiasRaw = 0;
      uint8_t Format = 0;
      uint8_t Type = 0;
      uint8_t WrapS = 0;
      uint8_t WrapT = 0;
      uint8_t MinMipLevel = 0;
      uint8_t MaxMipLevel = 0;
      bool MinLinear = false;
      bool MagLinear = false;
      bool MipLinear = false;
      uint8_t Pad = 0;

      [[nodiscard]] bool operator==(const TextureSnapshotKey &rhs) const noexcept {
        static_assert(sizeof(TextureSnapshotKey) == 20U);
        uint64_t a0 = 0U, b0 = 0U, a1 = 0U, b1 = 0U;
        uint32_t a2 = 0U, b2 = 0U;
        std::memcpy(&a0, this, 8U);
        std::memcpy(&b0, &rhs, 8U);
        std::memcpy(&a1, reinterpret_cast<const char *>(this) + 8U, 8U);
        std::memcpy(&b1, reinterpret_cast<const char *>(&rhs) + 8U, 8U);
        std::memcpy(&a2, reinterpret_cast<const char *>(this) + 16U, 4U);
        std::memcpy(&b2, reinterpret_cast<const char *>(&rhs) + 16U, 4U);
        return ((a0 ^ b0) | (a1 ^ b1) | static_cast<uint64_t>(a2 ^ b2)) == 0U;
      }
    };

    struct TextureSnapshotKeyHash {
        size_t operator()(const TextureSnapshotKey& key) const noexcept {
            static_assert(sizeof(TextureSnapshotKey) == 20U);
            uint64_t w0 = 0U, w1 = 0U;
            uint32_t w2 = 0U;
            std::memcpy(&w0, &key, 8U);
            std::memcpy(&w1, reinterpret_cast<const char*>(&key) + 8U, 8U);
            std::memcpy(&w2, reinterpret_cast<const char*>(&key) + 16U, 4U);
            return static_cast<size_t>(MixSnapshotKey64(
                w0 ^ MixSnapshotKey64(
                         w1 ^ (static_cast<uint64_t>(w2) *
                               0x9e3779b97f4a7c15ULL))));
        }
    };

    struct TextureSnapshotCacheEntry {
        struct RecycledBufferSlot {
            std::shared_ptr<std::vector<uint8_t>> Bytes;
            std::vector<uint64_t> PageGens;
        };
        std::shared_ptr<const std::vector<uint8_t>> SourceBytes;
        std::shared_ptr<const std::vector<uint8_t>> ResolvedBytes;
        std::vector<uint64_t> PageGens;
        std::shared_ptr<const std::vector<uint64_t>> PageHashes;
        std::vector<RecycledBufferSlot> RecycledPool;
        uint64_t SourceHash = 0;
        uint64_t ContentHash = 0;
        uint64_t BaseLevelContentHash = 0;
        uint64_t SourceWriteGeneration = 0;
        uint64_t LastVerifiedGlobalCert = 0;
        uint64_t LastVerifiedRawCopyEpoch = 0;
        uint64_t LastFalseShareEpoch = 0;
        uint64_t LastUsedSequence = 0;
        uint32_t CachedGuestAddress = 0;
        uint8_t RecentFalseShares = 0;
        bool HasCachedGuestAddress = false;
    };

    // Ordered raw-copy producer: the physical destination subranges it still
    // owns, in registration order. A newer copy truncates an older producer's
    // overlapping subranges and a guest write truncates the bytes it covers, so
    // the newest registration is always the owner of every byte it holds.
    struct RawCopySpan {
        uint32_t Address = 0;
        uint32_t ByteCount = 0;
    };

    struct RawCopyProducer {
        uint64_t CompletionId = 0;
        uint64_t AfterDrawSubmissionId = 0;
        uint32_t MinAddress = 0;
        uint64_t MaxEnd = 0;
        bool OutputLinear = false;
        std::vector<RawCopySpan> Owned;

        bool operator==(const RawCopyProducer& other) const noexcept {
            return CompletionId == other.CompletionId &&
                   AfterDrawSubmissionId == other.AfterDrawSubmissionId &&
                   OutputLinear == other.OutputLinear &&
                   Owned.size() == other.Owned.size() &&
                   std::equal(Owned.begin(), Owned.end(), other.Owned.begin(),
                              [](const RawCopySpan& a, const RawCopySpan& b) {
                                  return a.Address == b.Address &&
                                         a.ByteCount == b.ByteCount;
                              });
        }
    };

    // Removes [address, address + byteCount) from every span, keeping the parts
    // a write or a newer copy did not touch.
    static void SubtractOwnedSpan(std::vector<RawCopySpan>& spans,
                                  uint32_t address, size_t byteCount);
    static void NormalizeSortedOwnedSpans(std::vector<RawCopySpan>& spans,
                                          uint32_t& minAddress,
                                          uint64_t& maxEnd);
    void SubtractSortedOwnedSpans(std::vector<RawCopySpan>& spans,
                                  std::span<const RawCopySpan> removed,
                                  uint32_t& minAddress,
                                  uint64_t& maxEnd);
    std::shared_ptr<const std::vector<uint8_t>> GetZeroCopyBaseBuffer(
        size_t byteCount);
    struct CopyBaseCacheKey {
        uint32_t PhysicalAddress = 0;
        size_t ByteCount = 0;
        uint64_t LayoutHash = 0;
        bool operator==(const CopyBaseCacheKey&) const = default;
    };
    struct CopyBaseCacheEntry {
        CopyBaseCacheKey Key;
        std::shared_ptr<const std::vector<uint8_t>> Bytes;
        uint64_t SourceWriteGeneration = 0;
        uint64_t LastVerifiedGlobalCert = 0;
        uint64_t LastFalseShareEpoch = 0;
        uint64_t LastUsedSequence = 0;
        uint32_t CachedGuestAddress = 0;
        uint8_t RecentFalseShares = 0;
        bool HasCachedGuestAddress = false;
    };
    // Certify all aliases, including pointers that escaped since the last draw.
    bool ObservePhysicalWriteSpan(uint32_t address, size_t byteCount);
    std::optional<uint64_t> SnapshotWriteGeneration(uint32_t address, size_t byteCount);
    void ResetSnapshotObservation();
    bool RegisterRawCopyProducer(uint64_t completionId,
                                 uint64_t afterDrawSubmissionId,
                                 std::span<const RawCopySpan> destinations,
                                 std::string* error,
                                 bool outputLinear = false);
    void InvalidateRawCopyOwnership(uint32_t physicalAddress,
                                    size_t byteCount,
                                    bool recordDeferredDiscard = false);
    void RefreshRawCopySpanCache();
    [[nodiscard]] bool OverlapsAnyRawCopyProducer(uint32_t physicalAddress,
                                                  size_t byteCount) const noexcept;
    void CollectCopyReferences(
        uint64_t drawSubmissionId, uint32_t physicalAddress, size_t byteCount,
        std::vector<Fast::Renderer3ds::PicaTextureCopyReference>& out) const;
    // SetGpuRawCopyDisplayTransfers: queues an eligible display transfer for
    // the GPU (handled = true) or leaves it to the caller's CPU path.
    bool TrySubmitRawCopyDisplayTransfer(const Sm3dlPicaDisplayTransfer& transfer,
                                         uint32_t inputPhysical, bool& handled,
                                         std::string* error);
    // SetGpuRawCopyDisplayTransfers: queues an eligible tiled -> tiled display
    // transfer directly out of a live GPU color render target as a GPU copy
    // producer (handled = true), or falls back to the existing transfer path.
    bool TrySubmitDirectTargetCopyDisplayTransfer(const Sm3dlPicaDisplayTransfer& transfer,
                                                  uint32_t inputTarget, uint16_t inputLineOffset,
                                                  bool& handled, std::string* error);

    struct CertStampBatch {
        std::array<uint64_t*, 16> Targets{};
        uint8_t Count = 0U;

        void Add(uint64_t* target) noexcept {
            if (Count < Targets.size()) {
                Targets[Count++] = target;
            }
        }
    };

    bool ConfirmGlobalCert(uint64_t& drawGlobalCert) noexcept;
    bool RegisterGpuCertPagesLocked(uint32_t physicalAddress, size_t byteCount,
                                    bool hasResolvedGuestAddr,
                                    uint32_t resolvedGuestAddr) const noexcept;
    bool CaptureIndexAndVertexResources(Sm3dlPicaDrawSubmission &submission,
                                        uint64_t &drawGlobalCert,
                                        size_t l1SetMask,
                                        CertStampBatch &certStamps,
                                        std::string *error);
    bool CaptureGeometryResource(
        Sm3dlPicaResourceKind kind, uint8_t slot, uint32_t physicalAddress,
        uint32_t firstElement, size_t byteCount, uint64_t &drawGlobalCert,
        size_t l1SetMask, CertStampBatch &certStamps,
        Sm3dlPicaSmallVector<Sm3dlPicaResourceSnapshot, 8> &resources,
        std::string *error, GeometrySnapshotCacheEntry **entry = nullptr,
        uint32_t vertexBaseAddress = 0U, bool allowDefer = false,
        size_t stagedDrawIndex = 0U);
    bool TryHitVertexSpanCacheLocked(
        uint32_t baseAddress, uint8_t slot, uint32_t physicalAddress,
        uint32_t firstElement, size_t byteCount, size_t l1SetMask,
        Sm3dlPicaSmallVector<Sm3dlPicaResourceSnapshot, 8> &resources);
    void ResolveDeferredVertexCapturesLocked();
    [[nodiscard]] bool IsDynamicVertexBaseLocked(uint32_t baseAddress) noexcept;
    void RecordVertexBaseMutationLocked(uint32_t baseAddress);
    [[nodiscard]] bool IsCertFalseSharingLocked(uint64_t lastEpoch,
                                                uint8_t recentCount) const noexcept;
    void RecordCertFalseShareLocked(uint64_t &lastEpoch,
                                    uint8_t &recentCount) const noexcept;
    void InvalidateVertexSpanForRangeLocked(uint32_t baseAddress,
                                            uint32_t physicalAddress,
                                            size_t byteCount) noexcept;
    void EvictVertexSpanCacheIfNeededLocked() noexcept;
    void InsertGeometrySnapshotFromSpanLocked(
        uint8_t slot, uint32_t baseAddress, uint32_t physicalAddress,
        size_t byteCount, const VertexSpanEntry &span,
        uint32_t backingByteOffset, uint64_t sliceContentVersion,
        std::optional<uint64_t> sourceWriteGen, size_t l1SetMask,
        bool hasCachedGuestAddr, uint32_t cachedGuestAddr,
        bool registerCertPages);
    GeometryContentAlias* FindGeometryContentAliasLocked(
        std::span<const uint8_t> source) noexcept;
    void RecordGeometryContentAliasLocked(const GeometryContentAlias& alias);
    void UpdateGeometryContentAliasIndexRangeLocked(
        std::span<const uint8_t> bytes, uint8_t rangeKind,
        uint32_t minIdx, uint32_t maxIdx) noexcept;
    void EvictGeometryContentIndexIfNeededLocked() noexcept;
    void ClearGeometryContentIndexLocked() noexcept;
    uint64_t ResolveSpanSliceContentVersionLocked(
        const VertexSpanEntry& span, uint32_t sliceOffset, uint32_t byteSize);
    bool FindVertexSpanRelocationLocked(uint32_t baseAddr, uint32_t spanStart,
                                        std::span<const uint8_t> source,
                                        VertexSpanEntry& outSpan);
    TextureContentAlias* FindTextureContentAliasLocked(
        uint8_t format, size_t baseLevelBytes,
        std::span<const uint8_t> source) noexcept;
    void RecordTextureContentAliasLocked(uint8_t format, size_t baseLevelBytes,
                                         const TextureContentAlias& alias);
    void EraseTextureContentAliasByBytesLocked(
        uint8_t format, size_t baseLevelBytes,
        const std::vector<uint8_t>& bytes) noexcept;
    void EvictTextureContentIndexIfNeededLocked() noexcept;
    void ClearTextureContentIndexLocked() noexcept;
    bool SubmitDrawLocked(
        Sm3dlPicaDrawSubmission& submission, bool statePredecoded,
        const std::array<uint32_t, 0x300>* rawRegisters, std::string* error);
    void FlushPendingRenderTargetStampsLocked();
    struct RenderTargetGenerationMemo;
    std::optional<uint64_t> RenderTargetGenerationLocked(
        uint32_t address, size_t byteCount, RenderTargetGenerationMemo& memo);
    void MoveStagedDrawsToPendingLocked();
    void FlushStagedDrawsLocked();
    void UpdatePendingFlagLocked() noexcept;
    void PublishCountersLocked() noexcept;
    bool CaptureTextureResources(Sm3dlPicaDrawSubmission &submission,
                                 uint64_t &drawGlobalCert,
                                 size_t l1SetMask,
                                 CertStampBatch &certStamps,
                                 std::string *error);

    static constexpr uint32_t kOverrideViewport = 1U << 0U;
    static constexpr uint32_t kOverrideSourceClip = 1U << 1U;
    static constexpr uint32_t kOverrideTargetClip = 1U << 2U;
    static constexpr uint32_t kOverrideFlatRows = 1U << 3U;
    static constexpr uint32_t kOverrideWidescreen = 1U << 4U;
    static constexpr uint32_t kOverrideUniformRow = 1U << 5U;
    static constexpr uint32_t kOverrideRowAdd = 1U << 6U;
    static constexpr uint32_t kOverrideScaledComponents = 1U << 7U;
    static constexpr uint32_t kOverrideProjectionRows = 1U << 8U;
    static constexpr uint32_t kOverrideBlendDim = 1U << 9U;
    static constexpr uint32_t kOverrideBottomScrim = 1U << 10U;
    static constexpr uint32_t kOverrideColorTarget = 1U << 11U;
    static constexpr uint32_t kOverrideGlyphOutline = 1U << 12U;
    static constexpr uint32_t kOverrideForceSourceClip = 1U << 13U;
    static constexpr uint32_t kOverrideVertexSlice = 1U << 14U;
    static constexpr uint32_t kOverrideFramebufferHeight = 1U << 15U;
    static constexpr uint32_t kOverrideViewportSubpixelShift = 1U << 16U;
    static constexpr uint32_t kOverrideCompositionDomain = 1U << 17U;
    static constexpr uint32_t kOverrideCompositionLayer = 1U << 18U;
    static constexpr uint32_t kOverrideTemporalIdentity = 1U << 19U;
    static constexpr uint32_t kOverrideUniformMask =
        kOverrideUniformRow | kOverrideRowAdd | kOverrideScaledComponents |
        kOverrideProjectionRows;
    static constexpr uint32_t kOverrideStateMask =
        kOverrideViewport | kOverrideTargetClip | kOverrideFlatRows |
        kOverrideWidescreen | kOverrideBlendDim | kOverrideBottomScrim |
        kOverrideColorTarget | kOverrideGlyphOutline | kOverrideVertexSlice |
        kOverrideFramebufferHeight | kOverrideViewportSubpixelShift |
        kOverrideCompositionDomain | kOverrideCompositionLayer |
        kOverrideTemporalIdentity;

    Sm3dlPicaPhysicalMemoryView mMemory;
    mutable std::mutex mQueueMutex;
    // Protects only mPendingDraws/Completions/DisplayTransfers/MemoryFills.
    // Strict lock order: mQueueMutex -> mPendingMutex (never reverse).
    mutable std::mutex mPendingMutex;
    std::atomic<bool> mHasPending{false};
    std::atomic<bool> mHasRawCopyProducers{false};
    // Leaf mutex (never acquires another mutex) protecting
    // mInvalidatedRawCopyRanges so InvalidateRawCopyOwnership can safely record
    // ranges regardless of whether mPendingMutex is already held.
    mutable std::mutex mInvalidatedRawCopyMutex;
    std::atomic<bool> mHasInvalidatedRawCopyRanges{false};
    std::vector<std::pair<uint32_t, size_t>> mInvalidatedRawCopyRanges;
    std::atomic<uint64_t> mRawCopyCaptures{0U};
    std::atomic<uint64_t> mRawCopyB2lCaptures{0U};
    std::vector<Sm3dlPicaHardwareRegisterWrite> mHardwareWrites;
    std::vector<Sm3dlPicaDrawSubmission> mStagedDraws;
    std::vector<Sm3dlPicaDrawSubmission> mPendingDraws;
    std::vector<Sm3dlPicaCompletionSubmission> mPendingCompletions;
    std::vector<Sm3dlPicaDisplayTransferSubmission> mPendingDisplayTransfers;
    std::vector<Sm3dlPicaMemoryFillSubmission> mPendingMemoryFills;
    std::unordered_set<uint32_t> mKnownColorRenderTargets;
    std::unordered_set<uint32_t> mInvalidatedColorRenderTargets;
    // Write generation of each color/depth target at its last draw. A save
    // writes GPU targets back over guest memory; a target the CPU wrote since
    // then was abandoned and its memory reused (SM3DL W1-1, 2026-11-06).
    struct RenderTargetStamp {
        size_t ByteCount = 0;
        std::optional<uint64_t> Generation;
        uint32_t Width = 0;
        uint32_t BytesPerPixel = 0;
    };
    std::unordered_map<uint32_t, RenderTargetStamp> mRenderTargetStamps;
    std::vector<Sm3dlPicaDisplayTransferSubmission>
        mRestoredDisplayTransfersAwaitingTarget;
    std::vector<RawCopyProducer> mRawCopyProducers;
    std::vector<RawCopySpan> mRawCopyFlatSpans;
    std::vector<RawCopySpan> mSpanSubtractScratch;
    std::vector<std::shared_ptr<const std::vector<uint8_t>>> mZeroCopyBaseCache;
    std::vector<CopyBaseCacheEntry> mCopyBaseCache;
    size_t mCopyBaseCacheBytes = 0U;
    uint64_t mCopyBaseCacheSequence = 0U;
    bool mNextRawCopyPreObserved = false;
    uint32_t mRawCopyMinPhys = std::numeric_limits<uint32_t>::max();
    uint64_t mRawCopyMaxPhysEnd = 0U;
    uint64_t mRawCopyNewCoverageEpoch = 1U;
    GuestWriteRegistrar mGuestWriteRegistrar;
    bool mDeferGpuBackedDisplayTransfers = false;
    bool mSubRectDisplayTransfers = false;
    bool mGpuRawTextureCopies = true;
    bool mGpuRawCopyDisplayTransfers = false;
    uint32_t mNextDrawOverrideMask = 0U;
    Sm3dlPicaViewportState mNextDrawViewport{};
    Sm3dlPicaScissorState mNextDrawSourceClip{};
    Sm3dlPicaScissorState mNextDrawTargetClip{};
    uint8_t mNextDrawWidePlacement = 0;
    Sm3dlPicaFlatRowFacts mNextDrawFlatRows;
    float mNextDrawWideCanvasShift = 0.0F;
    uint8_t mNextDrawUniformRow = 0xFFU;
    uint8_t mNextDrawRowAddFirst = 0xFFU;
    uint8_t mNextDrawProjFirstRow = 0xFFU;
    std::array<std::array<float, 4>, 7> mNextDrawRowAdd{};
    float mNextDrawUniformRowScale = 1.0F;
    float mNextDrawProjScaleRow0 = 1.0F;
    float mNextDrawProjPitchRow0 = 0.0F;
    float mNextDrawProjScaleRow1 = 1.0F;
    float mNextDrawProjBiasRow1 = 0.0F;
    std::array<std::array<uint64_t, 2>, 4> mNextDrawScaledComponents{};
    float mNextDrawComponentScale = 1.0F;
    std::array<float, 4> mNextDrawBlendDim{1.0F, 1.0F, 1.0F, 1.0F};
    float mNextDrawBottomScrimAlpha = 0.0F;
    float mNextDrawBottomScrimHeightFrac = 0.0F;
    float mNextDrawGlyphOutline = 0.0F;
    float mNextDrawGlyphOutlineGain = 1.0F;
    uint32_t mNextDrawColorTarget = 0U;
    uint32_t mNextDrawVertexOffsetAdd = 0U;
    uint32_t mNextDrawVertexCount = 0U;
    uint16_t mNextDrawFramebufferHeight = 0U;
    float mNextDrawViewportSubpixelShiftX = 0.0F;
    float mNextDrawViewportSubpixelShiftY = 0.0F;
    Sm3dlPicaCompositionDomain mNextDrawCompositionDomain = Sm3dlPicaCompositionDomain::Unknown;
    Sm3dlPicaCompositionLayer mNextDrawCompositionLayer = Sm3dlPicaCompositionLayer::Unknown;
    Fast::Renderer3ds::PicaTemporalIdentity mNextDrawTemporalIdentity{};
    const Sm3dlPicaDecodedDrawState* mNextDrawDecodedState = nullptr;
    bool mNextDisplayTransferSilent = false;
    uint32_t mNextDisplayTransferInputPhysical = 0U;
    std::optional<uint32_t> mHoldFillGuestStart;
    bool mHoldPairedFill = false;
    std::optional<uint32_t> mHoldAuxFillGuestStart;
    std::optional<Sm3dlPicaMemoryFillSubmission> mHeldColorFill;
    std::optional<Sm3dlPicaMemoryFillSubmission> mHeldPairedFill;
    bool mRuntimeProfilingEnabled = false;
    bool mLeanCapture = false;
    CaptureCounters mCounters;
    uint64_t mCountersTicks = 0;
    struct AtomicCaptureCounters {
        std::atomic<uint64_t> Draws{0};
        std::atomic<uint64_t> NanosecondsOrTicks{0};
        std::atomic<uint64_t> CopiedBytes{0};
        std::atomic<uint64_t> HashedBytes{0};
        std::atomic<uint64_t> IndexRangeReuses{0};
    } mAtomicCounters;
    bool mTimingCaptureActive = false;
    TexturePayloadTransform mTexturePayloadTransform;
    TextureSnapshotTransform mTextureSnapshotTransform;
    static constexpr size_t kSnapshotL1Sets = 256U;
    static constexpr size_t kSnapshotL1LegacySets = 64U;
    using TextureSnapshotCacheMap =
        std::unordered_map<TextureSnapshotKey, TextureSnapshotCacheEntry,
                           TextureSnapshotKeyHash>;
    using GeometrySnapshotCacheMap =
        std::unordered_map<GeometrySnapshotKey, GeometrySnapshotCacheEntry,
                           GeometrySnapshotKeyHash>;
    template <typename Entry>
    struct LazySnapshotL1 {
        static constexpr size_t kWays = 4U;
        struct alignas(32) Set {
            std::array<Entry*, kWays> Ways{};
        };
        std::unique_ptr<std::array<Set, kSnapshotL1Sets>> Sets;

        void clear() noexcept {
            if (Sets != nullptr) {
                Sets->fill(Set{});
            }
        }
        template <typename Key>
        Entry* Find(size_t setIndex, const Key& key) noexcept {
            if (Sets == nullptr) [[unlikely]] {
                return nullptr;
            }
            Set& set = (*Sets)[setIndex];
            if (set.Ways[0] != nullptr && set.Ways[0]->first == key) {
                return set.Ways[0];
            }
            for (size_t w = 1U; w < kWays; ++w) {
                Entry* candidate = set.Ways[w];
                if (candidate == nullptr) {
                    return nullptr;
                }
                if (candidate->first == key) {
                    for (size_t j = w; j > 0U; --j) {
                        set.Ways[j] = set.Ways[j - 1U];
                    }
                    set.Ways[0] = candidate;
                    return candidate;
                }
            }
            return nullptr;
        }
        void Insert(size_t setIndex, Entry* node) {
            if (Sets == nullptr) [[unlikely]] {
                Sets = std::make_unique<std::array<Set, kSnapshotL1Sets>>();
            }
            Set& set = (*Sets)[setIndex];
            if (set.Ways[0] == node) {
                return;
            }
            size_t pos = kWays - 1U;
            for (size_t w = 1U; w < kWays; ++w) {
                if (set.Ways[w] == node || set.Ways[w] == nullptr) {
                    pos = w;
                    break;
                }
            }
            for (size_t j = pos; j > 0U; --j) {
                set.Ways[j] = set.Ways[j - 1U];
            }
            set.Ways[0] = node;
        }
        void Erase(size_t hash, Entry* node) noexcept {
            if (Sets == nullptr) {
                return;
            }
            auto clearSet = [&](size_t idx) noexcept {
                Set& set = (*Sets)[idx];
                for (size_t w = 0U; w < kWays; ++w) {
                    if (set.Ways[w] == node) {
                        for (size_t j = w + 1U; j < kWays; ++j) {
                            set.Ways[j - 1U] = set.Ways[j];
                        }
                        set.Ways[kWays - 1U] = nullptr;
                        break;
                    }
                }
            };
            clearSet(hash & (kSnapshotL1Sets - 1U));
            clearSet(hash & (kSnapshotL1LegacySets - 1U));
        }
    };
    TextureSnapshotCacheMap mTextureSnapshotCache;
    GeometrySnapshotCacheMap mGeometrySnapshotCache;
    static constexpr size_t kTextureSnapshotCacheMaxBytes = 32U << 20;
    static constexpr size_t kTextureSnapshotCacheMaxEntries = 2048U;
    size_t mTextureSnapshotCacheBytes = 0U;
    uint64_t mTextureSnapshotSequence = 0U;
    void EvictTextureSnapshotCacheIfNeeded();
    static constexpr size_t kVertexSpanMergeGapBytes = 4096U;
    static constexpr size_t kMaxVertexSpanBytes = 6U << 20;
    static constexpr size_t kMaxVertexSpanCacheBytes = 32U << 20;
    static constexpr uint32_t kDynamicVertexBaseThreshold = 3U;
    static constexpr uint64_t kDynamicVertexMutationWindowEpochs = 8U;
    static constexpr uint64_t kDynamicVertexRecoveryEpochs = 16U;
    static constexpr uint8_t kCertFalseShareThreshold = 3U;
    static constexpr uint64_t kCertFalseShareWindowEpochs = 8U;
    static constexpr uint64_t kCertFalseShareRecoveryEpochs = 16U;
    static constexpr size_t kSeenStaticVertexBoundsLimit = 4096U;
    struct DynamicVertexBaseState {
        uint64_t LastMutationEpoch = 0U;
        uint32_t RecentMutations = 0U;
    };
    struct SeenStaticVertexRange {
        uint32_t MinAddress = 0U;
        uint32_t MaxAddress = 0U;
    };
    std::unordered_map<uint32_t, std::vector<VertexSpanEntry>> mVertexSpanCache;
    std::unordered_map<uint32_t, DynamicVertexBaseState> mDynamicVertexBases;
    std::unordered_map<uint32_t, SeenStaticVertexRange> mSeenStaticVertexBounds;
    std::vector<DeferredVertexCapture> mDeferredVertexCaptures;
    std::vector<uint64_t> mSpanPageWriteGenerations;
    std::vector<uint64_t> mTexturePageWriteGenerations;
    size_t mVertexSpanCacheBytes = 0U;
    uint64_t mVertexSpanSequence = 0U;
    static constexpr size_t kGeometryContentIndexMaxBucketEntries = 4U;
    static constexpr size_t kGeometryContentIndexMaxEntries = 2048U;
    static constexpr size_t kGeometryContentIndexMaxBytes = 24U << 20;
    static constexpr size_t kTextureContentIndexMaxBucketEntries = 4U;
    static constexpr size_t kTextureContentIndexMaxEntries = 1024U;
    static constexpr size_t kTextureContentIndexMaxBytes = 24U << 20;
    std::unordered_map<GeometryContentIndexKey,
                       std::vector<GeometryContentAlias>,
                       GeometryContentIndexKeyHash>
        mGeometryContentIndex;
    size_t mGeometryContentIndexEntries = 0U;
    size_t mGeometryContentIndexBytes = 0U;
    uint64_t mGeometryContentIndexSequence = 0U;
    std::unordered_map<TextureContentIndexKey,
                       std::vector<TextureContentAlias>,
                       TextureContentIndexKeyHash>
        mTextureContentIndex;
    size_t mTextureContentIndexEntries = 0U;
    size_t mTextureContentIndexBytes = 0U;
    uint64_t mTextureContentIndexSequence = 0U;
    uint64_t mSubmitEpoch = 0U;
    GeometrySnapshotCacheMap::value_type* mGeometryLruHead = nullptr;
    GeometrySnapshotCacheMap::value_type* mGeometryLruTail = nullptr;
    bool mGeometryLruDirty = false;
    void UnlinkGeometryLru(GeometrySnapshotCacheMap::value_type* node) noexcept;
    void AppendGeometryLruTail(GeometrySnapshotCacheMap::value_type* node) noexcept;
    void TouchGeometryLru(GeometrySnapshotCacheMap::value_type* node) noexcept;
    void RebuildGeometryLru();
    LazySnapshotL1<TextureSnapshotCacheMap::value_type> mTextureSnapshotL1;
    LazySnapshotL1<GeometrySnapshotCacheMap::value_type> mGeometrySnapshotL1;
    Sm3dlPicaSubmissionRuntimeProfile mRuntimeProfile;
    uint64_t mNextGeometryContentVersion = 1;
    uint64_t mGeometrySnapshotSequence = 0;
    uint64_t mNextSubmissionId = 1;
    uint64_t mNextCompletionId = 1;
    uint64_t mInvalidTexturesDisabled = 0;
    bool mInvalidTextureLogged = false;
    bool mUnmappedTextureLogged = false;
    struct ScaledUniformPageCache {
        uint64_t SlabId = 0;
        size_t Page = 0;
        uint16_t SrcSlot = 0;
        uint16_t DstSlot = 0;
        uint8_t Row = 0xFFU;
        float Scale = 1.0F;
    };
    ScaledUniformPageCache mLastScaledUniformPage{};
    std::optional<uint32_t> mLastKnownColorRenderTarget;
    struct CachedRenderTargetStamp {
        uint32_t Address = 0U;
        RenderTargetStamp* Entry = nullptr;
    };
    CachedRenderTargetStamp mLastColorStamp{};
    CachedRenderTargetStamp mLastDepthStamp{};
    struct PendingRenderTargetStamp {
        uint32_t Address = 0U;
        size_t ByteCount = 0U;
        RenderTargetStamp* Entry = nullptr;
    };
    uint32_t mCommandListBatchDepth = 0U;
    const Sm3dlNativePicaSubmissionQueue* mPrevBatchLockedQueue = nullptr;
    // Adaptive GPU-registered-page write certificate cooldown (64 -> 1024):
    // tracks only pages previously captured as GPU geometry/textures so
    // unrelated Core 0 CPU stack/heap writes never knock submission off the
    // O(1) certificate fast path.
    AdaptiveGpuPageCertProbe mGlobalCertProbe;
    PendingRenderTargetStamp mPendingColorStamp{};
    PendingRenderTargetStamp mPendingDepthStamp{};
    bool mLastBatchStampedFbValid = false;
    uint32_t mLastBatchStampedColor = 0U;
    uint32_t mLastBatchStampedDepth = 0U;
    uint16_t mLastBatchStampedWidth = 0U;
    uint16_t mLastBatchStampedHeight = 0U;
    decltype(Sm3dlPicaFramebufferState::ColorFormat) mLastBatchStampedColorFormat{};
    decltype(Sm3dlPicaFramebufferState::DepthFormat) mLastBatchStampedDepthFormat{};
    size_t mLastBatchDrawCount = 0U;
    // The last generation computed for the color and depth target stamps, with
    // the global write certificate sampled before it (RenderTargetGenerationLocked).
    struct RenderTargetGenerationMemo {
        uint64_t Certificate = 0U;
        uint32_t Address = 0U;
        size_t ByteCount = 0U;
        std::optional<uint64_t> Generation;
    };
    RenderTargetGenerationMemo mColorGenerationMemo{};
    RenderTargetGenerationMemo mDepthGenerationMemo{};
    // Per-frame / recyclable bump arena for geometry snapshot misses. Each
    // chunk is a fixed-size vector whose address never reallocates, so disjoint
    // slices held via shared_ptr across queued frames are race-free without a
    // per-draw malloc/free or atomic control-block allocation.
    struct GeometryBumpArena {
        static constexpr size_t kAlign = 16U;
        size_t ChunkCapacity = 131072U;
        size_t MaxSliceBytes = 32768U;
        size_t MaxPooledChunks = 16U;
        std::shared_ptr<std::vector<uint8_t>> ActiveChunk;
        size_t ActiveOffset = 0U;
        std::vector<std::shared_ptr<std::vector<uint8_t>>> Pool;

        struct Allocation {
            std::shared_ptr<const std::vector<uint8_t>> Bytes;
            uint32_t Offset = 0U;
            uint32_t Size = 0U;
        };

        static std::shared_ptr<const std::vector<uint8_t>> EmptySharedBytes() {
            static const auto kEmpty =
                std::make_shared<const std::vector<uint8_t>>();
            return kEmpty;
        }

        Allocation Allocate(std::span<const uint8_t> source) {
            const size_t size = source.size();
            if (size == 0U) {
                return {EmptySharedBytes(), 0U, 0U};
            }
            if (size > MaxSliceBytes ||
                size > std::numeric_limits<uint32_t>::max()) {
                return {std::make_shared<const std::vector<uint8_t>>(
                            source.begin(), source.end()),
                        0U, 0U};
            }
            const size_t alignedOffset =
                (ActiveOffset + (kAlign - 1U)) & ~(kAlign - 1U);
            if (ActiveChunk == nullptr ||
                alignedOffset + size > ChunkCapacity) {
                AcquireChunk();
            }
            const size_t offset =
                (ActiveOffset + (kAlign - 1U)) & ~(kAlign - 1U);
            std::memcpy(ActiveChunk->data() + offset, source.data(), size);
            ActiveOffset = offset + size;
            return {ActiveChunk, static_cast<uint32_t>(offset),
                    static_cast<uint32_t>(size)};
        }

        void Reset() noexcept {
            ActiveChunk.reset();
            ActiveOffset = 0U;
            Pool.clear();
        }

      private:
        void AcquireChunk() {
            if (ActiveChunk != nullptr) {
                if (ActiveChunk.use_count() == 1) {
                    std::atomic_thread_fence(std::memory_order_acquire);
                    ActiveOffset = 0U;
                    return;
                }
                if (Pool.size() < MaxPooledChunks) {
                    Pool.push_back(std::move(ActiveChunk));
                } else {
                    ActiveChunk.reset();
                }
            }
            for (size_t i = 0U; i < Pool.size(); ++i) {
                if (Pool[i].use_count() == 1) {
                    std::atomic_thread_fence(std::memory_order_acquire);
                    ActiveChunk = std::move(Pool[i]);
                    Pool[i] = std::move(Pool.back());
                    Pool.pop_back();
                    ActiveOffset = 0U;
                    return;
                }
            }
            auto chunk = std::make_shared<std::vector<uint8_t>>();
            chunk->resize(ChunkCapacity);
            ActiveChunk = std::move(chunk);
            ActiveOffset = 0U;
        }
    };
    GeometryBumpArena mDynamicGeometryArena{131072U, 32768U, 16U};
    GeometryBumpArena mStaticGeometryArena{32768U, 8192U, 8U};
    Sm3dlPicaDecodedDrawState mCachedDecodedState{};
    std::array<uint64_t, 8> mCachedDecodedPageIds{};
    bool mCachedDecodedStateValid = false;
};

struct Sm3dlPicaDrainBoundaryPlan {
    uint64_t InitialBoundaryDrawId = 0U;
    uint64_t AdvancedLastSubmittedDrawId = 0U;
};

// Synchronizes the window session's lastSubmittedDrawId with the submission
// queue's restored draw watermark (mNextSubmissionId - 1) so pre-e3fa3b25 and
// graphics-free savestates never leave lastSubmittedDrawId behind the queue
// when a 0-draw P3D completion arrives immediately after restore.
[[nodiscard]] constexpr uint64_t SynchronizeRestoredPicaLastSubmittedDrawId(
    uint64_t restoredVisualDrawId,
    uint64_t queueLastSubmittedDrawId) noexcept {
    return queueLastSubmittedDrawId != 0U ? queueLastSubmittedDrawId
                                          : restoredVisualDrawId;
}

// Computes a safe pre-draw drain boundary for DrainSubmittedPicaWork. When a
// legacy restore or caller leaves lastSubmittedDrawId behind already-issued
// queue draw IDs, advances the initial boundary only up to work strictly before
// the first draw in this batch (or up to queueLastSubmittedDrawId for a 0-draw
// batch), while still rejecting out-of-range completions past the queue
// watermark.
[[nodiscard]] constexpr Sm3dlPicaDrainBoundaryPlan
PlanSm3dlPicaInitialDrainBoundary(uint64_t lastSubmittedDrawId,
                                  uint64_t firstBatchDrawId,
                                  uint64_t queueLastSubmittedDrawId,
                                  uint64_t maxQueuedAfterDrawId) noexcept {
    uint64_t boundary = lastSubmittedDrawId;
    if (firstBatchDrawId > 1U) {
        const uint64_t preBatchCeiling = firstBatchDrawId - 1U;
        if (boundary < preBatchCeiling) {
            boundary = preBatchCeiling;
        }
    } else if (firstBatchDrawId == 0U && maxQueuedAfterDrawId > boundary &&
               maxQueuedAfterDrawId <= queueLastSubmittedDrawId) {
        boundary = maxQueuedAfterDrawId;
    }
    return {boundary, boundary};
}

} // namespace Sm3dlNativeGame
