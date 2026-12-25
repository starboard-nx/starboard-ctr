#pragma once

#include "sm3dl_native_a32_savestate.h"
#include "sm3dl_native_a32_dsp_hle.h"
#include "fast/renderer3ds/pica_guest_extent_snapshot.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

#include <nlohmann/json.hpp>

namespace Sm3dlNativeGame::SavestateInternal {

constexpr std::array<uint8_t, 8> kStateMagic{
    'O', 'O', 'T', '3', 'D', 'S', 'V', 0};
// Version 1 stores the msgpack document as is. Version 2 stores it as one
// Zstandard frame; the size and checksum describe the stored bytes and the
// last header word holds the document size. Version 3 stores a streaming
// Zstandard frame of [u32 metaLen][metaMsgpack][region0Bytes]...[regionNBytes];
// the checksum is FNV-1a-64 of the uncompressed stream and the last header word
// holds the total uncompressed stream size. Version 4 stores a 64-byte header
// followed by two independent Zstandard frames (level -4, XXH64 checksum):
// Frame 1 is the msgpack metadata document (validated before touching live
// memory) and Frame 2 is sparse 4 KiB-paged guest RAM (per-region page bitset
// + non-zero pages only), enabling single-pass in-place restore.
constexpr uint32_t kUncompressedStateContainerVersion = 1U;
constexpr uint32_t kStateContainerVersion = 2U;
constexpr uint32_t kStateVersionStreaming = 3U;
constexpr uint32_t kStateVersionFastStreaming = 4U;
constexpr uint32_t kStateHeaderSize = 40U;
constexpr uint32_t kStateV4HeaderSize = 64U;
constexpr uint32_t kStateV4FlagSparsePages = 1U;
constexpr uint32_t kStateV4FlagSkipReadOnlyRegions = 1U << 1U;
constexpr uint32_t kStateV4SupportedFlagsMask =
    kStateV4FlagSparsePages | kStateV4FlagSkipReadOnlyRegions;
constexpr uint32_t kStateV4PageSize = 4096U;
constexpr int kStateFastCompressionLevel = -4;
constexpr size_t kSavestateIoBufferBytes = 2U << 20U;
constexpr uint64_t kMaxHotSavestateCacheBytes = 64ULL << 20U;
#if defined(__SWITCH__)
constexpr int kStateCompressionLevel = 1;
#else
constexpr int kStateCompressionLevel = 3;
#endif
constexpr uint64_t kMaximumStatePayloadBytes = 1ULL << 30U;
constexpr uint64_t kMaximumStreamingMetadataBytes = 64ULL << 20U;
constexpr size_t kStreamingChunkBytes = 256U << 10U;
constexpr uint64_t kHangWatchTickIntervalBytes = 4ULL << 20U;
constexpr uint64_t kMaximumSaveDataFormatTextBytes = 64ULL << 10U;
constexpr uint64_t kMaximumPicaVisualReplayStateBytes = 256ULL << 20U;
constexpr size_t kMaximumPicaTextureCacheEntryCount = 4096U;
constexpr uint64_t kMaximumPicaTextureCacheBytes = 512ULL << 20U;
constexpr size_t kMaximumPicaColorTargetCount = 64U;
constexpr uint64_t kMaximumPicaColorTargetBytes = 512ULL << 20U;
constexpr size_t kMaximumPicaDisplayImageCount = 64U;
constexpr uint64_t kMaximumPicaDisplayImageBytes = 512ULL << 20U;

using PicaTextureSnapshotIdentity =
    std::tuple<uint64_t, uint64_t, uint32_t, uint16_t, uint16_t,
               uint8_t, uint8_t, uint8_t, uint8_t, bool, bool, bool,
               int16_t, uint8_t, uint8_t, bool>;

inline std::optional<uint64_t> PicaDecodedMipChainBytes(
    uint32_t width, uint32_t height, uint32_t levels) {
    if (width == 0U || height == 0U || levels == 0U || levels > 32U) {
        return std::nullopt;
    }
    uint64_t bytes = 0U;
    for (uint32_t level = 0U; level < levels; ++level) {
        const uint64_t pixels =
            static_cast<uint64_t>(std::max(1U, width >> level)) *
            std::max(1U, height >> level);
        if (pixels > (std::numeric_limits<uint64_t>::max() - bytes) / 4U) {
            return std::nullopt;
        }
        bytes += pixels * 4U;
    }
    return bytes;
}

inline bool ValidCopyProducer(const Sm3dl::Renderer::PicaTextureCacheEntrySnapshot& texture) {
    if (!texture.HasCopyProducer) return true;
    const auto& producer = texture.CopyProducer;
    if (producer.CompletionId == 0U || producer.SourceWidth == 0U ||
        producer.SourceHeight == 0U || producer.SourceWidth > UINT16_MAX ||
        producer.SourceHeight > UINT16_MAX || producer.SourceNativeFormat > 4U ||
        producer.Spans.empty() || producer.Spans.size() > 4096U ||
        producer.ColorEncoding > 2U || texture.MipLevels != 1U ||
        texture.ImageFormat != Sm3dl::Renderer::PicaTextureSnapshotFormat::Rgba8) {
        return false;
    }
    const uint32_t bytesPerPixel = producer.SourceNativeFormat == 0U ? 4U :
                                  producer.SourceNativeFormat == 1U ? 3U : 2U;
    const uint64_t sourceEnd = uint64_t{producer.SourcePhysicalAddress} +
        uint64_t{producer.SourceWidth} * producer.SourceHeight * bytesPerPixel;
    if (sourceEnd > (uint64_t{1} << 32U)) return false;
    uint64_t previousDestinationEnd = 0U;
    for (const auto& span : producer.Spans) {
        const uint64_t destinationEnd = uint64_t{span.DestinationAddress} + span.ByteCount;
        if (span.ByteCount == 0U || span.SourceAddress < producer.SourcePhysicalAddress ||
            uint64_t{span.SourceAddress} + span.ByteCount > sourceEnd ||
            span.DestinationAddress < previousDestinationEnd ||
            destinationEnd > (uint64_t{1} << 32U)) {
            return false;
        }
        previousDestinationEnd = destinationEnd;
    }
    return true;
}

inline void SetError(std::string* error, const std::string& message) {
    if (error != nullptr) {
        *error = message;
    }
}

inline bool IsGuestExtentPicaColorTarget(
    const Sm3dl::Renderer::PicaRenderTargetColorSnapshot& target) {
    return target.RenderScalePermille ==
           Fast::Renderer3ds::kPicaGuestExtentRenderScalePermille;
}

// A target saved at the guest extent carries no enhancement guides or shadow
// mask (they belong to the restoring renderer's settings); a legacy target
// saved at a renderer's internal extent carries all of them.
inline bool PicaColorTargetGuidesValid(
    const Sm3dl::Renderer::PicaRenderTargetColorSnapshot& target) {
    if (IsGuestExtentPicaColorTarget(target)) {
        return target.ImageWidth == target.FramebufferWidth &&
               target.ImageHeight == target.FramebufferHeight &&
               target.NormalGuideRgba8.empty() &&
               target.MaterialGuideRgba8.empty() &&
               target.RigidMotionGuideRgba16FloatLe.empty() &&
               target.AmbientGuideRgba8.empty() &&
               target.ShadowR32UintLe.empty();
    }
    const uint64_t pixels =
        static_cast<uint64_t>(target.ImageWidth) * target.ImageHeight;
    return target.NormalGuideRgba8.size() == pixels * 4U &&
           target.MaterialGuideRgba8.size() == pixels * 4U &&
           target.RigidMotionGuideRgba16FloatLe.size() == pixels * 8U &&
           target.AmbientGuideRgba8.size() == pixels * 4U &&
           target.ShadowR32UintLe.size() == pixels * 4U;
}

constexpr uint64_t kFnv1a64OffsetBasis = 14695981039346656037ULL;
constexpr uint64_t kFnv1a64Prime = 1099511628211ULL;

inline void UpdateFnv1a64(uint64_t& hash, std::span<const uint8_t> bytes) noexcept {
    for (const uint8_t byte : bytes) {
        hash ^= byte;
        hash *= kFnv1a64Prime;
    }
}

inline uint64_t Fnv1a64(std::span<const uint8_t> bytes) {
    uint64_t hash = kFnv1a64OffsetBasis;
    UpdateFnv1a64(hash, bytes);
    return hash;
}

struct StateContainerHeader {
    uint32_t Version = 0;
    uint32_t HeaderSize = 0;
    // v1/v2/v3 fields:
    uint64_t PayloadSize = 0;
    uint64_t Checksum = 0;
    uint64_t UncompressedSize = 0;
    // v4 fast-streaming fields:
    uint32_t Flags = 0;
    uint32_t PageSize = 0;
    uint32_t RamRegionCount = 0;
    uint32_t Reserved = 0;
    uint64_t MetaRawSize = 0;
    uint64_t MetaCompSize = 0;
    uint64_t RamCompSize = 0;
    uint64_t TotalRawRamBytes = 0;
};

struct SavestateByteSource {
    std::span<const uint8_t> Memory;
    size_t MemoryOffset = 0U;
    std::ifstream* Stream = nullptr;

    bool Read(uint8_t* dst, size_t len) {
        if (len == 0U) {
            return true;
        }
        if (!Memory.empty()) {
            if (len > Memory.size() - MemoryOffset) {
                return false;
            }
            std::memcpy(dst, Memory.data() + MemoryOffset, len);
            MemoryOffset += len;
            return true;
        }
        return Stream != nullptr &&
               static_cast<bool>(Stream->read(
                   reinterpret_cast<char*>(dst),
                   static_cast<std::streamsize>(len)));
    }
};

constexpr size_t kMaxHotSavestateCacheEntries = 10U;
#if defined(__SWITCH__)
constexpr uint64_t kMaxHotSavestateCacheTotalBytes = 256ULL << 20U;
#else
constexpr uint64_t kMaxHotSavestateCacheTotalBytes = 128ULL << 20U;
#endif

struct HotSavestateCacheEntry {
    std::filesystem::path NormalizedPath;
    uint64_t FileSize = 0U;
    int64_t LastWriteTimeTicks = 0;
    std::shared_ptr<const std::vector<uint8_t>> FileBytes;
};

struct HotSavestateCache {
    std::mutex Mutex;
    std::vector<HotSavestateCacheEntry> Entries;
    uint64_t TotalBytes = 0U;
    uint64_t MaxTotalBytes = kMaxHotSavestateCacheTotalBytes;

    static bool StatFileKey(const std::filesystem::path& path,
                            std::filesystem::path& normalized,
                            uint64_t& fileSize,
                            int64_t& mtimeTicks) {
        std::error_code ec;
        const uint64_t sz = std::filesystem::file_size(path, ec);
        if (ec) {
            return false;
        }
        const auto mtime = std::filesystem::last_write_time(path, ec);
        if (ec) {
            return false;
        }
        normalized = path.lexically_normal();
        fileSize = sz;
        mtimeTicks = mtime.time_since_epoch().count();
        return true;
    }

    std::shared_ptr<const std::vector<uint8_t>> Lookup(
        const std::filesystem::path& path) {
        std::filesystem::path norm;
        uint64_t sz = 0U;
        int64_t mtimeTicks = 0;
        if (!StatFileKey(path, norm, sz, mtimeTicks)) {
            return nullptr;
        }
        std::scoped_lock lock(Mutex);
        for (size_t i = 0U; i < Entries.size(); ++i) {
            if (Entries[i].NormalizedPath != norm) {
                continue;
            }
            if (Entries[i].FileSize != sz ||
                Entries[i].LastWriteTimeTicks != mtimeTicks ||
                !Entries[i].FileBytes || Entries[i].FileBytes->size() != sz) {
                TotalBytes -= std::min(TotalBytes, Entries[i].FileSize);
                Entries.erase(Entries.begin() + static_cast<std::ptrdiff_t>(i));
                return nullptr;
            }
            auto hit = Entries[i].FileBytes;
            if (i + 1U < Entries.size()) {
                HotSavestateCacheEntry moved = std::move(Entries[i]);
                Entries.erase(Entries.begin() + static_cast<std::ptrdiff_t>(i));
                Entries.push_back(std::move(moved));
            }
            return hit;
        }
        return nullptr;
    }

    void Store(const std::filesystem::path& path,
               std::shared_ptr<const std::vector<uint8_t>> bytes) {
        if (!bytes || bytes->empty() ||
            bytes->size() > kMaxHotSavestateCacheBytes) {
            return;
        }
        std::filesystem::path norm;
        uint64_t sz = 0U;
        int64_t mtimeTicks = 0;
        if (!StatFileKey(path, norm, sz, mtimeTicks) || sz != bytes->size()) {
            return;
        }
        std::scoped_lock lock(Mutex);
        if (sz > MaxTotalBytes) {
            return;
        }
        for (size_t i = 0U; i < Entries.size(); ++i) {
            if (Entries[i].NormalizedPath == norm) {
                TotalBytes -= std::min(TotalBytes, Entries[i].FileSize);
                Entries.erase(Entries.begin() + static_cast<std::ptrdiff_t>(i));
                break;
            }
        }
        while (!Entries.empty() &&
               (Entries.size() >= kMaxHotSavestateCacheEntries ||
                TotalBytes + sz > MaxTotalBytes)) {
            TotalBytes -= std::min(TotalBytes, Entries.front().FileSize);
            Entries.erase(Entries.begin());
        }
        TotalBytes += sz;
        Entries.push_back(HotSavestateCacheEntry{
            std::move(norm),
            sz,
            mtimeTicks,
            std::move(bytes),
        });
    }

    void Invalidate(const std::filesystem::path& path) {
        const auto norm = path.lexically_normal();
        std::scoped_lock lock(Mutex);
        for (size_t i = 0U; i < Entries.size(); ++i) {
            if (Entries[i].NormalizedPath == norm) {
                TotalBytes -= std::min(TotalBytes, Entries[i].FileSize);
                Entries.erase(Entries.begin() + static_cast<std::ptrdiff_t>(i));
                return;
            }
        }
    }

    void Clear() {
        std::scoped_lock lock(Mutex);
        Entries.clear();
        TotalBytes = 0U;
    }

    [[nodiscard]] size_t EntryCount() {
        std::scoped_lock lock(Mutex);
        return Entries.size();
    }

    [[nodiscard]] uint64_t CachedBytes() {
        std::scoped_lock lock(Mutex);
        return TotalBytes;
    }
};

HotSavestateCache& GlobalHotSavestateCache() noexcept;

inline double SecondsSince(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                         start)
        .count();
}

// Uninitialized byte slab (malloc/free) so sparse RAM capture never pays a
// 70+ MiB zero-fill memset before memcpy overwrites every single byte.
struct UninitializedByteSlab {
    uint8_t* Ptr = nullptr;
    size_t Size = 0U;
    size_t Capacity = 0U;

    UninitializedByteSlab() noexcept = default;
    ~UninitializedByteSlab() noexcept { Reset(); }
    UninitializedByteSlab(const UninitializedByteSlab&) = delete;
    UninitializedByteSlab& operator=(const UninitializedByteSlab&) = delete;
    UninitializedByteSlab(UninitializedByteSlab&& other) noexcept
        : Ptr(other.Ptr), Size(other.Size), Capacity(other.Capacity) {
        other.Ptr = nullptr;
        other.Size = 0U;
        other.Capacity = 0U;
    }
    UninitializedByteSlab& operator=(UninitializedByteSlab&& other) noexcept {
        if (this != &other) {
            Reset();
            Ptr = other.Ptr;
            Size = other.Size;
            Capacity = other.Capacity;
            other.Ptr = nullptr;
            other.Size = 0U;
            other.Capacity = 0U;
        }
        return *this;
    }

    static uint8_t* AllocAligned(size_t bytes) noexcept {
#if !defined(_WIN32)
        const size_t aligned = (bytes + 63U) & ~size_t{63U};
        if (void* ptr = std::aligned_alloc(64U, aligned)) {
            return static_cast<uint8_t*>(ptr);
        }
#endif
        return static_cast<uint8_t*>(std::malloc(bytes));
    }

    bool Allocate(size_t bytes) noexcept {
        Reset();
        if (bytes == 0U) {
            return true;
        }
        Ptr = AllocAligned(bytes);
        if (Ptr == nullptr) {
            return false;
        }
        Size = bytes;
        Capacity = bytes;
        return true;
    }

    // Reuses the existing heap allocation whenever capacity already fits so
    // periodic auto-savestate captures avoid repeated multi-MiB malloc/free.
    bool ReserveAndResize(size_t bytes, bool* outAllocated = nullptr) noexcept {
        if (outAllocated != nullptr) {
            *outAllocated = false;
        }
        if (bytes == 0U) {
            Size = 0U;
            return true;
        }
        if (Ptr != nullptr && bytes <= Capacity) {
            Size = bytes;
            return true;
        }
        uint8_t* fresh = AllocAligned(bytes);
        if (fresh == nullptr) {
            return false;
        }
        if (Ptr != nullptr) {
            std::free(Ptr);
        }
        Ptr = fresh;
        Size = bytes;
        Capacity = bytes;
        if (outAllocated != nullptr) {
            *outAllocated = true;
        }
        return true;
    }

    void SetSizeWithoutRealloc(size_t usedBytes) noexcept {
        Size = std::min(usedBytes, Capacity);
    }

    void Truncate(size_t usedBytes) noexcept {
        if (usedBytes == 0U) {
            Reset();
            return;
        }
        if (usedBytes < Size && Ptr != nullptr) {
            if (void* shrunk = std::realloc(Ptr, usedBytes); shrunk != nullptr) {
                Ptr = static_cast<uint8_t*>(shrunk);
                Capacity = usedBytes;
            }
            Size = usedBytes;
        }
    }

    void Reset() noexcept {
        if (Ptr != nullptr) {
            std::free(Ptr);
            Ptr = nullptr;
        }
        Size = 0U;
        Capacity = 0U;
    }

    [[nodiscard]] const uint8_t* data() const noexcept { return Ptr; }
    [[nodiscard]] uint8_t* data() noexcept { return Ptr; }
    [[nodiscard]] size_t size() const noexcept { return Size; }
    [[nodiscard]] size_t capacity() const noexcept { return Capacity; }
};

struct PackedByteSegment {
    size_t Offset = 0U;
    size_t Length = 0U;
};

struct CapturedV4RegionSnapshot {
    bool ReadOnlyOmitted = false;
    bool RawUnpacked = false;
    uint64_t RegionHash64 = 0U;
    size_t RegionSize = 0U;
    std::vector<uint8_t> Bitset;
    UninitializedByteSlab NonZeroPageBytes;
    // Optional disjoint packed byte ranges inside NonZeroPageBytes produced by
    // single-pass multi-core work-stealing sparse capture (zero Core-0 memmove).
    // PackedSegmentCount == 0 means the single contiguous range [0, NonZeroPageBytes.size()).
    std::vector<PackedByteSegment> PackedSegments;
    size_t PackedSegmentCount = 0U;

    [[nodiscard]] size_t PackedTotalBytes() const noexcept {
        if (PackedSegmentCount == 0U) {
            return NonZeroPageBytes.size();
        }
        size_t total = 0U;
        for (size_t i = 0U; i < PackedSegmentCount && i < PackedSegments.size(); ++i) {
            total += PackedSegments[i].Length;
        }
        return total;
    }
};

struct RawSavestateCapture;

struct CapturedV4SavestateSnapshot {
    nlohmann::json DeferredDocument;
    std::shared_ptr<const RawSavestateCapture> DeferredRawCapture;
    std::shared_ptr<const CtrSaveDataSnapshot> DeferredSaveDataSnapshot;
    std::shared_ptr<const NativeA32DspHle::RawStateSnapshot> DeferredDspState;
    std::vector<uint8_t> MetaBytes;
    uint64_t MetaRawSize = 0U;
    uint64_t MetaHash64 = 0U;
    uint64_t TotalRawRamBytes = 0U;
    uint32_t RamRegionCount = 0U;
    bool AnyReadOnlyOmitted = false;
    std::vector<CapturedV4RegionSnapshot> Regions;
};

constexpr size_t kMaxHotRawSavestateBytes = size_t{72U} << 20U;

inline size_t SnapshotStoredRamBytes(
    const CapturedV4SavestateSnapshot& snapshot) noexcept {
    size_t total = snapshot.MetaBytes.size();
    for (const auto& region : snapshot.Regions) {
        total += region.Bitset.size() + region.PackedTotalBytes();
    }
    return total;
}

struct HotRawSavestateCacheEntry {
    std::filesystem::path NormalizedPath;
    bool FlushPending = false;
    uint64_t FileSize = 0U;
    int64_t LastWriteTimeTicks = 0;
    std::shared_ptr<const CapturedV4SavestateSnapshot> Snapshot;
};

struct HotRawSavestateCache {
    std::mutex Mutex;
    std::optional<HotRawSavestateCacheEntry> Slot;

    bool StorePending(
        const std::filesystem::path& path,
        std::shared_ptr<const CapturedV4SavestateSnapshot> snapshot) {
        if (!snapshot ||
            SnapshotStoredRamBytes(*snapshot) > kMaxHotRawSavestateBytes) {
            return false;
        }
        auto norm = path.lexically_normal();
        std::scoped_lock lock(Mutex);
        Slot = HotRawSavestateCacheEntry{
            std::move(norm),
            true,
            0U,
            0,
            std::move(snapshot),
        };
        return true;
    }

    bool StoreFlushed(
        const std::filesystem::path& path,
        std::shared_ptr<const CapturedV4SavestateSnapshot> snapshot,
        bool onlyIfMatchingPending) {
        if (!snapshot ||
            SnapshotStoredRamBytes(*snapshot) > kMaxHotRawSavestateBytes) {
            return false;
        }
        std::filesystem::path norm;
        uint64_t sz = 0U;
        int64_t mtimeTicks = 0;
        if (!HotSavestateCache::StatFileKey(path, norm, sz, mtimeTicks)) {
            return false;
        }
        std::scoped_lock lock(Mutex);
        if (onlyIfMatchingPending) {
            if (!Slot.has_value() || Slot->Snapshot.get() != snapshot.get() ||
                Slot->NormalizedPath != norm) {
                return false;
            }
        }
        Slot = HotRawSavestateCacheEntry{
            std::move(norm),
            false,
            sz,
            mtimeTicks,
            std::move(snapshot),
        };
        return true;
    }

    void InvalidateIfMatching(
        const std::filesystem::path& path,
        const std::shared_ptr<const CapturedV4SavestateSnapshot>& snapshot) {
        const auto norm = path.lexically_normal();
        std::scoped_lock lock(Mutex);
        if (Slot.has_value() && Slot->NormalizedPath == norm &&
            Slot->Snapshot.get() == snapshot.get()) {
            Slot.reset();
        }
    }

    std::shared_ptr<const CapturedV4SavestateSnapshot> LookupPending(
        const std::filesystem::path& path) {
        const auto norm = path.lexically_normal();
        std::scoped_lock lock(Mutex);
        if (!Slot.has_value() || !Slot->FlushPending ||
            Slot->NormalizedPath != norm || !Slot->Snapshot) {
            return nullptr;
        }
        return Slot->Snapshot;
    }

    std::shared_ptr<const CapturedV4SavestateSnapshot> Lookup(
        const std::filesystem::path& path, uint64_t* outFileSize = nullptr) {
        std::filesystem::path norm;
        uint64_t sz = 0U;
        int64_t mtimeTicks = 0;
        if (!HotSavestateCache::StatFileKey(path, norm, sz, mtimeTicks)) {
            return nullptr;
        }
        std::scoped_lock lock(Mutex);
        if (!Slot.has_value() || Slot->FlushPending ||
            Slot->NormalizedPath != norm || Slot->FileSize != sz ||
            Slot->LastWriteTimeTicks != mtimeTicks || !Slot->Snapshot) {
            return nullptr;
        }
        if (outFileSize != nullptr) {
            *outFileSize = sz;
        }
        return Slot->Snapshot;
    }

    void Invalidate(const std::filesystem::path& path) {
        const auto norm = path.lexically_normal();
        std::scoped_lock lock(Mutex);
        if (Slot.has_value() && Slot->NormalizedPath == norm) {
            Slot.reset();
        }
    }

    void Clear() {
        std::scoped_lock lock(Mutex);
        Slot.reset();
    }
};

HotRawSavestateCache& GlobalHotRawSavestateCache() noexcept;

} // namespace Sm3dlNativeGame::SavestateInternal
