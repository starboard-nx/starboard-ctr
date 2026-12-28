#pragma once

#include "recomp/a32_runtime.h"
#include "sm3dl_guest_fp_environment.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include <nlohmann/json_fwd.hpp>

// Hot/cold attributes for the typed AOT memory paths. Only GCC gets the
// forced inline: its unit-growth limits otherwise leave nearly every
// generated access as an out-of-line call. Other compilers keep their own
// inlining decisions (measured separately on Windows).
#ifndef SM3DL_AOT_HOT
#if defined(__GNUC__) && !defined(__clang__)
#define SM3DL_AOT_HOT inline __attribute__((always_inline))
#define SM3DL_AOT_COLD __attribute__((noinline, cold))
#else
#define SM3DL_AOT_HOT inline
#define SM3DL_AOT_COLD
#endif
#endif

namespace Sm3dlNativeGame {

// Typed guest accesses and type-based alias analysis (GCC).
//
// A guest store written as std::memcpy into uint8_t* is an access of the
// "any type" alias set: GCC must assume it may modify every object, so after
// each inlined guest store it reloads the guest registers it had in host
// registers (Sm3dlAotArchitecturalState::R, the lazy flags), the block
// budget, the memory object pointer, the page-table group pointers and the
// generation counter. A guest load written as std::memcpy is a read of the
// same set, so every pending store to that state has to be completed before
// it and cannot be merged or dropped across it.
//
// The inline fast paths therefore access guest bytes through GuestCell, a
// packed union of enum types that exist only here:
//  - a member access to a union uses the alias set of the union, so loads and
//    stores of all four sizes share one alias set and stay ordered among
//    themselves (overlapping or unaligned STR/STRB/LDRH keep their order and
//    value forwarding);
//  - enum classes, unlike char/unsigned char/std::byte, do not alias
//    everything, and the union contains no character type, so its alias set
//    is disjoint from the host state (uint32_t/uint64_t/bool/pointer fields);
//  - every other path to guest bytes (slow paths, WriteBytes/ReadBytes,
//    spans, regions, native helpers) uses std::memcpy or character pointers,
//    which alias everything and so stay ordered with the cell accesses.
//
// Contract: in a function that inlines ReadFast/WriteFast/ReadWordsFast/
// WriteWordsFast, guest bytes may be accessed only through these helpers,
// std::memcpy, character types or std::byte, never through other typed
// lvalues (a uint32_t* or float* into guest memory, for example), which GCC
// would consider unrelated to the cell. Calls that are not inlined are
// unaffected. Other compilers, or SM3DL_GUEST_ACCESS_MEMCPY, use
// std::memcpy for every access.
#if defined(__GNUC__) && !defined(__clang__) && !defined(SM3DL_GUEST_ACCESS_MEMCPY)
#define SM3DL_GUEST_ACCESS_CELL 1
enum class GuestCell8 : uint8_t {};
enum class GuestCell16 : uint16_t {};
enum class GuestCell32 : uint32_t {};
enum class GuestCell64 : uint64_t {};
union __attribute__((packed)) GuestCell {
    GuestCell8 U8;
    GuestCell16 U16;
    GuestCell32 U32;
    GuestCell64 U64;
};
static_assert(sizeof(GuestCell) == 8U && alignof(GuestCell) == 1U);
#endif

// Stores `value` (little endian, any alignment) at `destination`: the same
// bytes as std::memcpy(destination, &value, sizeof(T)).
template <typename T>
SM3DL_AOT_HOT void StoreGuestValue(uint8_t* destination, T value) noexcept {
    static_assert(std::is_integral_v<T> && std::is_unsigned_v<T>);
    static_assert(std::endian::native == std::endian::little);
#if defined(SM3DL_GUEST_ACCESS_CELL)
    auto* cell = reinterpret_cast<GuestCell*>(destination);
    if constexpr (sizeof(T) == 1U) {
        cell->U8 = static_cast<GuestCell8>(value);
    } else if constexpr (sizeof(T) == 2U) {
        cell->U16 = static_cast<GuestCell16>(value);
    } else if constexpr (sizeof(T) == 4U) {
        cell->U32 = static_cast<GuestCell32>(value);
    } else {
        static_assert(sizeof(T) == 8U);
        cell->U64 = static_cast<GuestCell64>(value);
    }
#else
    std::memcpy(destination, &value, sizeof(T));
#endif
}

// Loads a T (little endian, any alignment) from `source`: the same value as
// std::memcpy(&value, source, sizeof(T)).
template <typename T>
SM3DL_AOT_HOT T LoadGuestValue(const uint8_t* source) noexcept {
    static_assert(std::is_integral_v<T> && std::is_unsigned_v<T>);
    static_assert(std::endian::native == std::endian::little);
#if defined(SM3DL_GUEST_ACCESS_CELL)
    const auto* cell = reinterpret_cast<const GuestCell*>(source);
    if constexpr (sizeof(T) == 1U) {
        return static_cast<T>(cell->U8);
    } else if constexpr (sizeof(T) == 2U) {
        return static_cast<T>(cell->U16);
    } else if constexpr (sizeof(T) == 4U) {
        return static_cast<T>(cell->U32);
    } else {
        static_assert(sizeof(T) == 8U);
        return static_cast<T>(cell->U64);
    }
#else
    T value;
    std::memcpy(&value, source, sizeof(T));
    return value;
#endif
}

struct NativeA32MemoryRegionConfig {
    std::string Name;
    uint32_t BaseAddress = 0;
    size_t Size = 0;
    bool Writable = false;
    bool Executable = false;
    std::span<const uint8_t> InitialBytes;
};

// A mapped region as the guest's memory map shows it (svcQueryMemory).
struct NativeA32MemoryRegionInfo {
    std::string_view Name;
    uint32_t BaseAddress = 0;
    size_t Size = 0;
    bool Writable = false;
    bool Executable = false;
};

// Owned region metadata for streaming savestate capture and validation.
struct NativeA32MemoryRegionMeta {
    std::string Name;
    uint32_t BaseAddress = 0;
    size_t Size = 0;
    bool Writable = false;
    bool Executable = false;
};

class alignas(64) NativeA32Memory final : public sm3dl::recomp::a32::MemoryBus {
  public:
    NativeA32Memory() = default;
    NativeA32Memory(const NativeA32Memory& other);
    NativeA32Memory& operator=(const NativeA32Memory& other);
    NativeA32Memory(NativeA32Memory&& other) noexcept;
    NativeA32Memory& operator=(NativeA32Memory&& other) noexcept;

    bool MapRegion(const NativeA32MemoryRegionConfig& config,
                   std::string* error = nullptr);
    bool IsMapped(uint32_t address, size_t size) const;
    bool IsWritable(uint32_t address, size_t size) const;
    bool IsExecutable(uint32_t address, size_t size) const;
    size_t RegionCount() const;
    // Every mapped region, by ascending address; the names stay valid until
    // the next region is mapped.
    std::vector<NativeA32MemoryRegionInfo> Regions() const;
    uint64_t WriteGeneration() const;
    uint64_t ExclusiveTokenForAddress(uint32_t address) const noexcept;
    // Fast global snapshot certificate: returns non-zero mRangeGeneration when
    // per-page write versions are valid and no writable pointers have escaped.
    // Two equal non-zero tokens prove zero writes occurred anywhere in guest RAM
    // between the two samples, so previously verified RangeWriteGeneration values
    // are guaranteed unchanged without walking page tables.
    uint64_t GlobalWriteCertificate() const noexcept {
        if (!mRangeVersionsValid || !mEscapedWritePointers.empty()) [[unlikely]] {
            return 0U;
        }
#if defined(__GNUC__) || defined(__clang__)
        return __atomic_load_n(&mRangeGeneration, __ATOMIC_RELAXED);
#else
        return mRangeGeneration;
#endif
    }
    uint64_t GlobalWriteCertificateAcquire() const noexcept {
        if (!mRangeVersionsValid || !mEscapedWritePointers.empty()) [[unlikely]] {
            return 0U;
        }
#if defined(__GNUC__) || defined(__clang__)
        return __atomic_load_n(&mRangeGeneration, __ATOMIC_ACQUIRE);
#else
        return mRangeGeneration;
#endif
    }
    // Monotonic write generation bumped ONLY when a guest write touches a page
    // previously registered by GPU geometry/texture capture (or on memory
    // reset/map/unmap/clear/restore). Unrelated Core 0 CPU stack/heap writes
    // leave this read-mostly cache line untouched so Core 1's cert probe stays
    // in its O(1) fast path without cache-line bouncing against mRangeGeneration.
    uint64_t GpuRegisteredPagesWriteGen() const noexcept {
        if (!mRangeVersionsValid || !mEscapedWritePointers.empty() ||
            mGpuPageTrack == nullptr) [[unlikely]] {
            return 0U;
        }
        return mGpuPageTrack->WriteGen.load(std::memory_order_relaxed);
    }
    uint64_t GpuRegisteredPagesWriteGenAcquire() const noexcept {
        if (!mRangeVersionsValid || !mEscapedWritePointers.empty() ||
            mGpuPageTrack == nullptr) [[unlikely]] {
            return 0U;
        }
        return mGpuPageTrack->WriteGen.load(std::memory_order_acquire);
    }
    // Registers [guestAddress, guestAddress + size) as GPU-tracked pages.
    // Returns true iff every page in the range is armed right now (so a cert
    // acquired on GpuRegisteredPagesWriteGenAcquire() will be invalidated by
    // any future write to those pages). On the async GX worker thread, un-armed
    // pages are queued for Core 0 to arm in DrainPendingGpuPageRegistrations()
    // and this returns false until Core 0 has armed them.
    bool RegisterGpuPages(uint32_t guestAddress, size_t size) const noexcept;
    void DrainPendingGpuPageRegistrations() noexcept;
    void ClearGpuRegisteredPages() noexcept;

    // Copy-on-Write 4 KiB page rollback journal for speculative 60 Hz runahead.
    // Stored inside heap-allocated GpuPageTrackState so sizeof(NativeA32Memory)
    // and every AOT plugin ABI offset remain bit-identical.
    struct RollbackStats {
        size_t SavedPages = 0U;
        size_t MaxPages = 0U;
        bool Active = false;
        bool Aborted = false;
        bool Overflowed = false;
    };
    bool BeginRollbackCheckpoint(size_t maxPages = 4096U);
    void CommitRollbackCheckpoint();
    // O(dirty) persistent-speculation fast path: commits the speculative step
    // and re-traps only the dirty pages for the next checkpoint without
    // sweeping all mapped writable pages.
    bool CommitAndRearmRollbackCheckpoint();
    [[nodiscard]] bool CanRollback() const noexcept;
    bool RollbackToCheckpoint();
    [[nodiscard]] bool RollbackCheckpointActive() const noexcept;
    [[nodiscard]] bool RollbackCheckpointAborted() const noexcept;
    [[nodiscard]] RollbackStats CurrentRollbackStats() const noexcept;
    std::optional<uint64_t> RangeWriteGeneration(uint32_t address,
                                                 size_t size) const noexcept;
    bool ReadRangePageWriteGenerations(uint32_t address, size_t size,
                                       std::vector<uint64_t>& pageGenerations,
                                       uint64_t& minGenerationOut,
                                       uint64_t& maxGenerationOut) const;
    // Fast read-only query of one 4 KiB guest page's WriteGeneration (0 if
    // untracked or unmapped). Used by incremental auto-savestate mirroring.
    [[nodiscard]] uint64_t GuestPageWriteGeneration(size_t guestPage) const noexcept {
        if (!mRangeVersionsValid || guestPage >= PageCount) [[unlikely]] {
            return 0U;
        }
        const FastPage* group =
            mFastPageGroups[guestPage >> (FastGroupShift - PageShift)].get();
        if (group == nullptr) [[unlikely]] {
            return 0U;
        }
        return group[guestPage & FastGroupPageMask].WriteGeneration;
    }
    // Fast read-only query of one 4 KiB guest page's WriteGeneration (0 if
    // untracked, unmapped, or if writable pointers have escaped).
    [[nodiscard]] uint64_t FastPageWriteGeneration(size_t guestPage) const noexcept {
        if (!mRangeVersionsValid || !mEscapedWritePointers.empty() ||
            guestPage >= PageCount) [[unlikely]] {
            return 0U;
        }
        const FastPage* group =
            mFastPageGroups[guestPage >> (FastGroupShift - PageShift)].get();
        if (group == nullptr) [[unlikely]] {
            return 0U;
        }
        return group[guestPage & FastGroupPageMask].WriteGeneration;
    }
    [[nodiscard]] bool HasDeferredWrites() const noexcept {
        return !mDeferredWrites.empty();
    }
    [[nodiscard]] bool IsGuestPageDeferred(size_t guestPage) const noexcept {
        return !mDeferredPages.empty() &&
               std::binary_search(mDeferredPages.begin(), mDeferredPages.end(),
                                  guestPage);
    }
    void EnableWriteTraceFingerprint(bool enabled) noexcept;
    uint64_t WriteTraceFingerprint() noexcept;
    uint64_t FastReadMismatchCount() const noexcept;
    uint32_t LastFastReadMismatchAddress() const noexcept;
    uint64_t LastFastReadMismatchValue() const noexcept;
    uint64_t LastCheckedReadMismatchValue() const noexcept;

    // GPU ownership is invalidated by writes, including same-value writes.
    // ObserveWrites traps only write fast-path entries for registered ranges.
    using WriteObserver = std::function<void(uint32_t, size_t)>;
    static constexpr uint32_t WriteObservationAbiVersion() noexcept { return 3U; }
    void SetWriteObserver(WriteObserver observer);
    bool ObserveWrites(uint32_t address, size_t size);
    bool HasEscapedWritePointer(uint32_t address, size_t size) const noexcept;
    void PreserveAccessObserversFrom(const NativeA32Memory& memory);

    // A completed device write is logically visible immediately. Backing RAM
    // is populated only when a CPU reader or a state snapshot needs its bytes.
    // The reader owns the immutable producer until its last range is consumed
    // or overwritten. All ranges are validated before publishing any write.
    using DeferredRead = std::function<bool(uint32_t, std::span<uint8_t>)>;
    using DeferredBatchRead = std::function<bool(
        std::span<const std::pair<uint32_t, std::span<uint8_t>>>)>;
    bool DeferWrites(std::span<const std::pair<uint32_t, size_t>> ranges,
                     DeferredRead reader);
    bool DeferWritesBatch(std::span<const std::pair<uint32_t, size_t>> ranges,
                          DeferredBatchRead reader);
    bool MaterializeDeferredWrites() const;
    // Synchronous, read-only view: callers must finish consuming it before
    // executing guest code, device work, or another memory operation.
    std::span<const uint8_t> SynchronousReadView(uint32_t address, size_t size) const;
    // Synchronous, writable view for zero-copy HLE bulk writes (e.g. Yaz0).
    // Returns empty if the range is not a single writable region, is traced or
    // watched, or cannot materialize deferred writes. Callers MUST finish
    // writing before any other memory/guest/device operation and call
    // CommitSynchronousWrite(address, bytesWritten) for the written prefix.
    std::span<uint8_t> SynchronousWriteView(uint32_t address, size_t size);
    void CommitSynchronousWrite(uint32_t address, size_t size);
    bool AllowsUnobservedAccess() const noexcept {
        return !mTraceWriteFingerprint && !mWatchActive &&
               mObservedWriteRanges.empty() && mDeferredWrites.empty();
    }

    // Diagnostic guest-access watch for a small number of address ranges
    // (whole-AOT raw TextureCopy destinations, for example). Watched pages lose
    // their fast entry, so typed accesses issued by the title module - compiled
    // against this header, including the precompiled module - take the checked
    // path, where they are counted. Reads and writes return and store exactly
    // the same bytes, so enabling the watch never changes behaviour; with no
    // range set the fast path is untouched and the branches below are a single
    // predictable bool test.
    struct RangeWatchCounters {
        uint64_t TypedReads = 0;   // ReadFast/Read8..64 fallback
        uint64_t TypedWrites = 0;  // WriteFast/Write8..64 fallback
        uint64_t ByteReads = 0;    // ReadBytes
        uint64_t PointerReads = 0; // GetReadPointer: a live pointer, invisible
                                   // after it is handed out
        uint64_t ByteWrites = 0;   // WriteBytes from a guest or a service
        // The renderer's own materialization of the same bytes, kept apart so
        // a run where nothing else touches the range still proves the trap is
        // live (one writeback span per written row).
        uint64_t SuppressedByteWrites = 0;
        // Host-service write paths that do not go through the guest bus.
        uint64_t HostByteWrites = 0;
        uint64_t Fills = 0;
        uint64_t PointerWrites = 0; // GetWritePointer: same, for writes
        uint32_t FirstReadAddress = 0;
        uint8_t FirstReadSize = 0;
        uint32_t FirstWriteAddress = 0;
        uint8_t FirstWriteSize = 0;
        bool FirstReadRecorded = false;
        bool FirstWriteRecorded = false;
    };
    // Ranges are half-open [begin, end). Setting them rebuilds the page table
    // only when the trapped pages change, so the same destination seen once per
    // frame costs nothing after the first time.
    void SetRangeWatch(std::span<const std::pair<uint32_t, uint32_t>> ranges);
    void ClearRangeWatch();
    [[nodiscard]] bool RangeWatchActive() const noexcept {
        return mWatchActive;
    }
    [[nodiscard]] const RangeWatchCounters& WatchCounters() const noexcept {
        return mWatchCounters;
    }
    [[nodiscard]] size_t WatchedRangeCount() const noexcept {
        return mWatchRanges.size();
    }
    // The renderer materializes a raw copy into the same bytes it is watching,
    // through the byte API; suppression keeps that self-traffic out of the
    // guest-access counts without changing what is written.
    void SetRangeWatchSuppressed(bool suppressed) noexcept {
        mWatchSuppressed = suppressed;
    }
    // True when the inline read table (mFlatRead) agrees with the page
    // table for every page. For tests and SM3DL_VERIFY_FLAT_READ.
    [[nodiscard]] bool FlatReadTableConsistent() const noexcept;
    // The inline read table: one entry per 4 KiB page, the host address of a
    // byte minus its guest address, 0 for a page that reads do not reach
    // directly. The hang report reads guest memory through it without locks.
    [[nodiscard]] const uintptr_t* FlatReadEntries() const noexcept { return mFlatRead.get(); }
    uint64_t ContentFingerprint() const;
    uint64_t RawContentFingerprintNoMaterialize() const noexcept;
    uint64_t StateFingerprint() const;
    nlohmann::json CaptureState() const;
    bool RestoreState(const nlohmann::json& state,
                      std::string* error = nullptr);
    struct RawMetadataSnapshot {
        uint64_t WriteGeneration = 0U;
        std::vector<NativeA32MemoryRegionInfo> Regions;
    };
    RawMetadataSnapshot CaptureRawMetadata(bool materializeDeferred = true) const;
    static nlohmann::json EncodeRawMetadata(const RawMetadataSnapshot& raw);
    nlohmann::json CaptureMetadata() const;
    bool ForEachRegionBytes(
        const std::function<bool(size_t index,
                                 const NativeA32MemoryRegionInfo& info,
                                 std::span<const uint8_t> bytes)>& visitor) const;
    // Non-materializing backing-store view for incremental shadow mirroring,
    // which skips any page where IsGuestPageDeferred() is true instead of
    // forcing synchronous GPU readbacks mid-gameplay.
    bool ForEachRegionRawBytesWithoutMaterialize(
        const std::function<bool(size_t index,
                                 const NativeA32MemoryRegionInfo& info,
                                 std::span<const uint8_t> bytes)>& visitor) const;
    static bool ValidateMetadata(
        const nlohmann::json& meta,
        std::vector<NativeA32MemoryRegionMeta>* outRegions,
        uint64_t* outWriteGeneration,
        std::string* error = nullptr);
    bool PrepareInPlaceRestore(
        const std::vector<NativeA32MemoryRegionMeta>& regions,
        std::string* error = nullptr);
    bool WriteInPlaceRestoreSlice(size_t regionIndex, size_t offset,
                                  std::span<const uint8_t> bytes,
                                  std::string* error = nullptr);
    bool ZeroInPlaceRestoreSlice(size_t regionIndex, size_t offset,
                                 size_t byteCount,
                                 std::string* error = nullptr);
    bool FinishInPlaceRestore(uint64_t writeGeneration,
                              std::string* error = nullptr);

    bool ReadBytes(uint32_t address, std::span<uint8_t> bytes) const;
    const uint8_t* GetReadPointer(uint32_t address, size_t size = 1) const;
    uint8_t* GetWritePointer(uint32_t address, size_t size = 1);
    std::optional<uint32_t>
    GetGuestAddress(const void* pointer, size_t size = 1) const noexcept;
    bool WriteBytes(uint32_t address, std::span<const uint8_t> bytes);
    // The bytes of [address, address + size) are known to equal what a
    // WriteBytes would write (the same fill of a range nothing has written
    // since): everything a write does except the copy. False: the caller
    // writes the bytes (a watch or the write trace wants to see them).
    bool RestampUnchangedBytes(uint32_t address, size_t size);
    bool Fill(uint32_t address, size_t size, uint8_t value);

    // Service-owned shared memory remains host-writable even when the guest
    // maps it read-only.
    bool WriteHostBytes(uint32_t address, std::span<const uint8_t> bytes);
    template <typename T>
    bool WriteHost(uint32_t address, T value) {
        static_assert(std::is_integral_v<T> && std::is_unsigned_v<T>);
        static_assert(sizeof(T) == 1 || sizeof(T) == 2 || sizeof(T) == 4 ||
                      sizeof(T) == 8);
        static_assert(std::endian::native == std::endian::little);
        return WriteHostBytes(
            address,
            std::span<const uint8_t>(
                reinterpret_cast<const uint8_t*>(&value), sizeof(value)));
    }

    // AOT code uses these non-virtual typed paths. Fully mapped guest pages
    // become one indexed host load; boundaries and protected pages preserve
    // the exact checked-memory behavior.
    //
    // Hot/cold split: the inline part handles only an access that lies wholly
    // inside one fast page. Everything else (null value, page boundary,
    // unmapped/protected/watched page, write-trace fingerprinting) goes to
    // ReadFastSlow/WriteFastSlow, which are the complete original bodies, so
    // values, faults, traces and generations are unchanged.
    //
    // Lean entries: write-trace fingerprinting is encoded in the page table
    // instead of being tested on every access. While it is enabled every
    // typed Read/Write entry is null (FastPage::Bytes keeps the page bytes for
    // the slow path and the span helpers), so the inline paths need no flag
    // test and a traced access still reaches the exact traced body.
    template <typename T>
    SM3DL_AOT_HOT bool ReadFast(uint32_t address, T* value,
                                uint32_t* faultAddress = nullptr) const noexcept {
        static_assert(std::is_integral_v<T> && std::is_unsigned_v<T>);
        static_assert(sizeof(T) == 1 || sizeof(T) == 2 || sizeof(T) == 4 ||
                      sizeof(T) == 8);
        static_assert(std::endian::native == std::endian::little);
        // One table load (mFlatRead mirrors FastPage::Read): the entry plus
        // the guest address is the byte.
        const size_t offset = address & PageMask;
        const uintptr_t biased = mFlatRead[size_t{address} >> PageShift];
        if (value != nullptr && offset <= PageSize - sizeof(T) &&
            biased != 0U) [[likely]] {
            *value = LoadGuestValue<T>(
                reinterpret_cast<const uint8_t*>(biased + address));
            return true;
        }
        return ReadFastSlow<T>(address, value, faultAddress);
    }

    template <typename T>
    SM3DL_AOT_HOT bool WriteFast(uint32_t address, T value,
                                 uint32_t* faultAddress = nullptr) noexcept {
        static_assert(std::is_integral_v<T> && std::is_unsigned_v<T>);
        static_assert(sizeof(T) == 1 || sizeof(T) == 2 || sizeof(T) == 4 ||
                      sizeof(T) == 8);
        static_assert(std::endian::native == std::endian::little);
        const size_t offset = address & PageMask;
        FastPage* group = mFastPageGroups[size_t{address} >> FastGroupShift].get();
        if (offset <= PageSize - sizeof(T) && group != nullptr) [[likely]] {
            auto& entry = group[(address >> PageShift) & FastGroupPageMask];
            uint8_t* destination = entry.Write;
            if (destination != nullptr) [[likely]] {
                StoreGuestValue<T>(destination + offset, value);
                // One counter carries both the architectural generation and
                // the certificate epoch (see mRangeGeneration).
                const uint64_t generation = ++mRangeGeneration;
                entry.WriteGeneration = generation;
                if (generation == 0U) [[unlikely]] mRangeVersionsValid = false;
                return true;
            }
        }
        return WriteFastSlow<T>(address, value, faultAddress);
    }

    // Multi-word guest transfers (LDM/STM). True only when every word lies on
    // one fast page (traced pages have no typed entry); the effect is then exactly that of `count`
    // consecutive ReadFast<uint32_t>/WriteFast<uint32_t> calls at ascending
    // addresses: the same bytes, the generation advanced by `count` and the
    // page stamped with the generation of the last word. False means nothing
    // was read or written; the caller then uses the per-word path, which keeps
    // the exact fault order and partial-write behavior.
    SM3DL_AOT_HOT bool ReadWordsFast(uint32_t address, uint32_t* values,
                                     uint32_t count) const noexcept {
        const size_t offset = address & PageMask;
        const size_t bytes = size_t{count} * 4U;
        const uintptr_t biased = mFlatRead[size_t{address} >> PageShift];
        if (bytes > PageSize || offset > PageSize - bytes || biased == 0U) [[unlikely]] {
            return false;
        }
        const uint8_t* source =
            reinterpret_cast<const uint8_t*>(biased + address);
        // Word loads (see LoadGuestValue); `count` is a literal at every
        // generated call site.
        for (uint32_t index = 0; index < count; ++index) {
            values[index] =
                LoadGuestValue<uint32_t>(source + size_t{index} * 4U);
        }
        return true;
    }

    SM3DL_AOT_HOT bool WriteWordsFast(uint32_t address, const uint32_t* values,
                                      uint32_t count) noexcept {
        const size_t offset = address & PageMask;
        const size_t bytes = size_t{count} * 4U;
        FastPage* group = mFastPageGroups[size_t{address} >> FastGroupShift].get();
        if (count == 0U || bytes > PageSize || offset > PageSize - bytes ||
            group == nullptr) [[unlikely]] {
            return false;
        }
        auto& entry = group[(address >> PageShift) & FastGroupPageMask];
        uint8_t* destination = entry.Write;
        if (destination == nullptr) [[unlikely]] {
            return false;
        }
        // Word stores (see StoreGuestValue); `count` is a literal at every
        // generated call site.
        for (uint32_t index = 0; index < count; ++index) {
            StoreGuestValue<uint32_t>(destination + offset + size_t{index} * 4U,
                                      values[index]);
        }
        // Word-by-word writes stamp start+1 .. start+count; if any of those
        // wraps to zero, range versions become invalid, as in WriteFast.
        const uint64_t start = mRangeGeneration;
        mRangeGeneration += count;
        entry.WriteGeneration = mRangeGeneration;
        if (start > UINT64_MAX - uint64_t{count}) [[unlikely]] {
            mRangeVersionsValid = false;
        }
        return true;
    }

    // Complete original typed-access bodies, reached only when the inline
    // fast path declines.
    template <typename T>
    SM3DL_AOT_COLD bool ReadFastSlow(uint32_t address, T* value,
                                     uint32_t* faultAddress) const noexcept {
        static_assert(std::is_integral_v<T> && std::is_unsigned_v<T>);
        static_assert(sizeof(T) == 1 || sizeof(T) == 2 || sizeof(T) == 4 ||
                      sizeof(T) == 8);
        static_assert(std::endian::native == std::endian::little);
        if (value == nullptr) {
            return false;
        }
        const size_t group = address >> FastGroupShift;
        const size_t page = (address >> PageShift) & FastGroupPageMask;
        const size_t offset = address & PageMask;
        if (offset <= PageSize - sizeof(T) &&
            mFastPageGroups[group] != nullptr) {
            // Bytes, not Read: a traced page keeps its bytes here and the
            // fast/checked cross-check below still runs exactly as before.
            const uint8_t* source = mFastPageGroups[group][page].Bytes;
            if (source != nullptr) {
                std::memcpy(value, source + offset, sizeof(T));
                if (mTraceWriteFingerprint) [[unlikely]] {
                    uint64_t checked = 0;
                    if (ReadSized(address, static_cast<uint8_t>(sizeof(T)),
                                  &checked, nullptr) &&
                        *value != static_cast<T>(checked)) {
                        ++mFastReadMismatchCount;
                        mLastFastReadMismatchAddress = address;
                        mLastFastReadMismatchValue = *value;
                        mLastCheckedReadMismatchValue = checked;
                    }
                }
                return true;
            }
        }
        // Device and service handlers run under the host FPCR; the guest's
        // FPCR and accumulated FPSR flags are restored afterwards.
        const Sm3dlNativeGame::Sm3dlGuestFpSlowPathScope hostFp;
        uint64_t decoded = 0;
        if (!ReadSized(address, static_cast<uint8_t>(sizeof(T)), &decoded,
                       faultAddress)) {
            return false;
        }
        *value = static_cast<T>(decoded);
        return true;
    }

    template <typename T>
    SM3DL_AOT_COLD bool WriteFastSlow(uint32_t address, T value,
                                      uint32_t* faultAddress) noexcept {
        static_assert(std::is_integral_v<T> && std::is_unsigned_v<T>);
        static_assert(sizeof(T) == 1 || sizeof(T) == 2 || sizeof(T) == 4 ||
                      sizeof(T) == 8);
        static_assert(std::endian::native == std::endian::little);
        const size_t group = address >> FastGroupShift;
        const size_t page = (address >> PageShift) & FastGroupPageMask;
        const size_t offset = address & PageMask;
        if (offset <= PageSize - sizeof(T) &&
            mFastPageGroups[group] != nullptr) {
            auto& entry = mFastPageGroups[group][page];
            // Null on every page while write tracing is enabled: a traced
            // write then takes WriteSized, which records the same trace bytes,
            // advances the generation and stamps the page identically.
            uint8_t* destination = entry.Write;
            if (destination != nullptr) {
                std::memcpy(destination + offset, &value, sizeof(T));
                const uint64_t generation = ++mRangeGeneration;
                entry.WriteGeneration = generation;
                if (generation == 0U) [[unlikely]] mRangeVersionsValid = false;
                return true;
            }
        }
        const Sm3dlNativeGame::Sm3dlGuestFpSlowPathScope hostFp;
        return WriteSized(address, static_cast<uint8_t>(sizeof(T)), value,
                          faultAddress);
    }

    bool RangeWatched(uint32_t address, size_t size) const noexcept {
        return Watches(address, size);
    }

    // Exact single-page equivalents of IsMapped/IsWritable, ReadBytes and
    // WriteBytes for host-native title helpers. A fast page lies wholly in one
    // region and is neither watched nor deferred; a fast write page is also
    // writable and unobserved. On such a page the checked calls reduce to a
    // copy plus, for writes, one generation step. False means the span needs
    // the checked path, and then nothing was read or written.
    bool SpanOnFastReadPage(uint32_t address, size_t size) const noexcept {
        return FastPageFor(address, size) != nullptr &&
               FastPageFor(address, size)->Bytes != nullptr;
    }
    bool SpanOnFastWritePage(uint32_t address, size_t size) const noexcept {
        return !mTraceWriteFingerprint && FastPageFor(address, size) != nullptr &&
               FastPageFor(address, size)->Write != nullptr;
    }
    bool ReadBytesFast(uint32_t address, std::span<uint8_t> bytes) const noexcept {
        const FastPage* page = FastPageFor(address, bytes.size());
        if (page == nullptr || page->Bytes == nullptr) {
            return false;
        }
        std::memcpy(bytes.data(), page->Bytes + (address & PageMask), bytes.size());
        return true;
    }
    bool WriteBytesFast(uint32_t address, std::span<const uint8_t> bytes) noexcept {
        FastPage* page = const_cast<FastPage*>(FastPageFor(address, bytes.size()));
        if (mTraceWriteFingerprint || page == nullptr || page->Write == nullptr) {
            return false;
        }
        std::memcpy(page->Write + (address & PageMask), bytes.data(), bytes.size());
        page->WriteGeneration = ++mRangeGeneration;
        if (page->WriteGeneration == 0U) [[unlikely]] mRangeVersionsValid = false;
        return true;
    }

    // Native AOT library bulk memory and string helpers. Single-page fast paths
    // touch only FastPage::Read/Write directly; multi-page, watched, traced, or
    // deferred spans use the checked region path with exact observation/faults.
    bool CopyGuestBytes(uint32_t dst, uint32_t src, size_t size, bool allowOverlap,
                        uint32_t* faultAddress = nullptr);
    bool FillGuestBytes(uint32_t dst, size_t size, uint8_t value,
                        uint32_t* faultAddress = nullptr);
    bool StrlenGuest(uint32_t src, uint32_t* outLen,
                     uint32_t* faultAddress = nullptr) const;
    bool StrcmpGuest(uint32_t a, uint32_t b, int32_t* outCmp,
                     uint32_t* faultAddress = nullptr) const;
    bool StreqGuest(uint32_t a, uint32_t b, uint32_t* outEq,
                    uint32_t* faultAddress = nullptr) const;

    bool Read8(uint32_t address, uint8_t* value) override;
    bool Read16(uint32_t address, uint16_t* value) override;
    bool Read32(uint32_t address, uint32_t* value) override;
    bool Read64(uint32_t address, uint64_t* value,
                uint32_t* faultAddress) override;
    bool Write8(uint32_t address, uint8_t value) override;
    bool Write16(uint32_t address, uint16_t value) override;
    bool Write32(uint32_t address, uint32_t value) override;
    bool Write64(uint32_t address, uint64_t value,
                 uint32_t* faultAddress) override;
    bool LoadExclusive(uint32_t address, uint8_t size, uint64_t* value,
                       uint64_t* token, uint32_t* faultAddress) override;
    sm3dl::recomp::a32::ExclusiveStoreResult StoreExclusive(
        uint32_t address, uint8_t size, uint64_t value, uint64_t token,
        uint32_t* faultAddress) override;
    bool AtomicSwap(uint32_t address, uint8_t size, uint32_t replacement,
                    uint32_t* previous, uint32_t* faultAddress) override;

  private:
    // A call-free AOT region may retain views until its next observable exit.
    // This does not change the memory object layout or the title-module ABI.
    friend class NativeA32UnobservedMemory;
    struct Region {
        std::string Name;
        uint32_t BaseAddress = 0;
        std::vector<uint8_t> Bytes;
        bool Writable = false;
        bool Executable = false;
    };

    // Read/Write are the typed fast-path entries; both are null while write
    // tracing is enabled. Bytes is the page's backing store whenever the page
    // is directly addressable (mapped wholly by one region, not watched, not
    // deferred), whatever the trace state: it is what Read used to be for the
    // checked slow path and the span helpers. 32 bytes, so an entry index is
    // a single shift.
    struct FastPage {
        const uint8_t* Read = nullptr;
        uint8_t* Write = nullptr;
        uint64_t WriteGeneration = 0;
        const uint8_t* Bytes = nullptr;
    };
    static_assert(sizeof(void*) != 8U || sizeof(FastPage) == 32U);

    Region* FindRegion(uint32_t address, size_t size);
    const Region* FindRegion(uint32_t address, size_t size) const;
    // Null for empty spans and spans that leave their first page.
    const FastPage* FastPageFor(uint32_t address, size_t size) const noexcept {
        const size_t offset = address & PageMask;
        if (size == 0U || size > PageSize - offset) {
            return nullptr;
        }
        const auto& group = mFastPageGroups[address >> FastGroupShift];
        return group ? &group[(address >> PageShift) & FastGroupPageMask] : nullptr;
    }
    void RebuildPageTable();
    void RefreshHotRegions() noexcept;
    // Typed entries of one directly addressable page (bytes non-null) under
    // the current trace and observation state.
    void AssignFastPointers(size_t page, FastPage& entry, const uint8_t* bytes,
                            bool writable) const noexcept;
    // Re-derives Read/Write of every directly addressable page after the
    // trace state changed. Generations and stamps are not touched.
    void RefreshFastPointers() noexcept;
    [[nodiscard]] bool Watches(uint32_t address, size_t size) const noexcept {
        if (!mWatchActive) {
            return false;
        }
        const uint64_t end = static_cast<uint64_t>(address) + size;
        for (const auto& range : mWatchRanges) {
            if (static_cast<uint64_t>(address) < range.second &&
                end > range.first) {
                return true;
            }
        }
        return false;
    }
    // Both raise only when a watch is active, and both are reached only after
    // the range was actually accessed. Counting here, in the checked path,
    // covers every compiled variant: a trapped access from the precompiled
    // title module lands here, not in the inline fast path above.
    void NoteWatchedRead(uint32_t address, uint8_t size) const noexcept {
        ++mWatchCounters.TypedReads;
        if (!mWatchCounters.FirstReadRecorded) {
            mWatchCounters.FirstReadRecorded = true;
            mWatchCounters.FirstReadAddress = address;
            mWatchCounters.FirstReadSize = size;
        }
    }
    void NoteWatchedWrite(uint32_t address, uint8_t size) const noexcept {
        ++mWatchCounters.TypedWrites;
        if (!mWatchCounters.FirstWriteRecorded) {
            mWatchCounters.FirstWriteRecorded = true;
            mWatchCounters.FirstWriteAddress = address;
            mWatchCounters.FirstWriteSize = size;
        }
    }
    bool ReadSized(uint32_t address, uint8_t size, uint64_t* value,
                   uint32_t* faultAddress) const;
    bool WriteSized(uint32_t address, uint8_t size, uint64_t value,
                    uint32_t* faultAddress);
    void RecordTracedWrite(uint32_t address,
                           std::span<const uint8_t> bytes) noexcept;
    void FlushTracedPointerWrites() noexcept;
    static void SetError(std::string* error, std::string_view message);
    void NotifyObservedWrite(uint32_t address, size_t size);
    uint64_t CurrentRangeGeneration() const noexcept {
        return mRangeGeneration;
    }
    void MarkRangeWritten(uint32_t address, size_t size, uint64_t generation) noexcept {
        if (generation == 0U || generation < CurrentRangeGeneration()) [[unlikely]]
            mRangeVersionsValid = false;
        const size_t first = address >> PageShift;
        const size_t last = (uint64_t{address} + size - 1U) >> PageShift;
        for (size_t page = first; page <= last; ++page) {
            auto& group = mFastPageGroups[page / FastGroupPageCount];
            if (group) group[page & FastGroupPageMask].WriteGeneration = generation;
        }
        if (mGpuPageTrack != nullptr &&
            mGpuPageTrack->HasAnyRegistered.load(std::memory_order_relaxed)) [[unlikely]] {
            OnGpuTrackedRangeWritten(first, last);
        }
    }
    void OnGpuTrackedRangeWritten(size_t firstPage, size_t lastPage) noexcept;
    void RestoreFastWriteAfterGpuUntrap(size_t page) noexcept;
    void ResetGpuRegisteredPages() noexcept;
    [[nodiscard]] bool IsGpuRegisteredPage(size_t page) const noexcept;
    [[nodiscard]] bool IsRollbackTrappedPage(size_t page) const noexcept;
    void RecordRollbackRangeBeforeWrite(uint32_t address, size_t size) const noexcept;
    void AbortRollbackCheckpoint() const noexcept;
    void RestoreWritableFastPointersAfterRollback(
        const std::vector<size_t>& previousDeferredPages) noexcept;

    static constexpr uint32_t PageShift = 12U;
    static constexpr size_t PageSize = size_t{1} << PageShift;
    static constexpr size_t PageMask = PageSize - 1U;
    static constexpr size_t PageCount = size_t{1} << (32U - PageShift);
    static constexpr uint32_t FastGroupShift = 20U;
    static constexpr size_t FastGroupCount =
        size_t{1} << (32U - FastGroupShift);
    static constexpr size_t FastGroupPageCount =
        size_t{1} << (FastGroupShift - PageShift);
    static constexpr size_t FastGroupPageMask = FastGroupPageCount - 1U;
    static constexpr uint16_t AmbiguousPage = 0xFFFFU;
    // Keep mRangeGeneration at ABI offset 56 (end of cache line 0) while moving
    // read-mostly mRegions/mPageRegions past mFastPageGroups so concurrent GX
    // worker RangeWriteGeneration()/SynchronousReadView() calls never share a
    // cache line with the game thread's per-store mRangeGeneration writes.
    uint8_t mCacheLinePadBeforeGen[48]{};
    // Certificate generation: the architectural write/exclusive generation
    // (WriteGeneration()) plus mRangeGenerationBias, kept as one counter so a
    // fast write advances and stamps it with a single load/add/store. Declared
    // before the 32 KiB group table so the inline write reaches it with an
    // immediate offset.
    uint64_t mRangeGeneration = 1;
    // Cache certificates are not serialized. Replacing an image advances the
    // certificate epoch without changing the architectural generation, which
    // is mRangeGeneration - mRangeGenerationBias (modulo 2^64).
    uint64_t mRangeGenerationBias = 0;
    bool mRangeVersionsValid = true;
    // Mirror of FastPage::Read for the inline typed reads, one entry per
    // page: the page's bytes minus the page's guest address (entry + guest
    // address = the byte), or 0 where FastPage::Read is null or the page has
    // no group. Every change of a Read pointer goes through SetFlatRead;
    // FlatReadTableConsistent() checks the two tables against each other.
    // Allocated zeroed (calloc: untouched pages cost nothing).
    struct FlatReadFree {
        void operator()(uintptr_t* table) const noexcept { std::free(table); }
    };
    using FlatReadTable = std::unique_ptr<uintptr_t[], FlatReadFree>;
    static FlatReadTable MakeFlatReadTable() {
        auto* table = static_cast<uintptr_t*>(
            std::calloc(PageCount, sizeof(uintptr_t)));
        if (table == nullptr) throw std::bad_alloc();
        return FlatReadTable(table);
    }
    FlatReadTable mFlatRead = MakeFlatReadTable();
    void SetFlatRead(size_t page, const uint8_t* read) const noexcept {
        mFlatRead[page] =
            read != nullptr ? reinterpret_cast<uintptr_t>(read) -
                                  (static_cast<uintptr_t>(page) << PageShift)
                            : uintptr_t{0};
    }
    // Zeroes the entries of every page that has a group (the only ones that
    // can be set).
    void ClearFlatRead() const noexcept {
        for (size_t group = 0; group < FastGroupCount; ++group) {
            if (mFastPageGroups[group]) {
                std::fill_n(mFlatRead.get() + group * FastGroupPageCount,
                            FastGroupPageCount, uintptr_t{0});
            }
        }
    }
    std::array<std::unique_ptr<FastPage[]>, FastGroupCount> mFastPageGroups;
    mutable std::vector<Region> mRegions;
    std::vector<uint16_t> mPageRegions;
    uint64_t mWriteTraceFingerprint = 14695981039346656037ULL;
    mutable uint64_t mFastReadMismatchCount = 0;
    mutable uint32_t mLastFastReadMismatchAddress = 0;
    mutable uint64_t mLastFastReadMismatchValue = 0;
    mutable uint64_t mLastCheckedReadMismatchValue = 0;
    std::vector<std::pair<uint32_t, size_t>> mPendingTracedPointerWrites;
    // Diagnostic watch state. Empty and inactive in normal runs.
    std::vector<std::pair<uint32_t, uint32_t>> mWatchRanges;
  public:
    // Scoped suppression for the renderer's own materialization: it must not be
    // possible to leave the watch suppressed by returning early.
    class RangeWatchSuppression {
      public:
        explicit RangeWatchSuppression(NativeA32Memory& memory) noexcept
            : mMemory(&memory), mPrevious(memory.mWatchSuppressed) {
            memory.mWatchSuppressed = true;
        }
        ~RangeWatchSuppression() { mMemory->mWatchSuppressed = mPrevious; }
        RangeWatchSuppression(const RangeWatchSuppression&) = delete;
        RangeWatchSuppression& operator=(const RangeWatchSuppression&) = delete;

      private:
        NativeA32Memory* mMemory = nullptr;
        bool mPrevious = false;
    };

  private:
    std::vector<size_t> mTrappedPages;
    mutable RangeWatchCounters mWatchCounters;
    bool mWatchActive = false;
    bool mWatchSuppressed = false;
    bool mTraceWriteFingerprint = false;
    WriteObserver mWriteObserver;
    std::vector<std::pair<uint32_t, size_t>> mObservedWriteRanges;
    std::vector<size_t> mObservedWritePages;
    // Mutable pointers have no release contract. Their ranges cannot become
    // GPU-owned again until the memory image is replaced.
    std::vector<std::pair<uint32_t, size_t>> mEscapedWritePointers;
    mutable std::vector<std::pair<uint32_t, size_t>> mEscapedReadPointers;
    struct DeferredWrite {
        uint32_t Address = 0;
        size_t Size = 0;
        std::shared_ptr<const DeferredRead> Reader;
        std::shared_ptr<const DeferredBatchRead> BatchReader;
    };
    bool DeferWritesInternal(std::span<const std::pair<uint32_t, size_t>> ranges,
                             std::shared_ptr<const DeferredRead> reader,
                             std::shared_ptr<const DeferredBatchRead> batchReader);
    mutable std::vector<DeferredWrite> mDeferredWrites;
    mutable std::vector<size_t> mDeferredPages;
    // Top-3 largest mapped regions (sorted descending by byte size) packed into
    // trailing class alignment padding (30 bytes; sizeof(NativeA32Memory) stays
    // 33344U) so hot FindRegion/IsMapped/RangeWriteGeneration checks resolve in
    // registers without touching the 2 MiB mPageRegions table.
    struct HotRegions {
        static constexpr size_t kCount = 3U;
        uint32_t Base[kCount]{};
        uint32_t Size[kCount]{};
        uint16_t Index[kCount]{};
    };
    HotRegions mHotRegions{};
    struct alignas(64) GpuPageTrackState {
        static constexpr size_t kBitmapWords = PageCount / 64U;
        alignas(64) std::atomic<uint64_t> WriteGen{1U};
        alignas(64) std::atomic<bool> HasAnyRegistered{false};
        std::atomic<bool> HasPending{false};
        std::atomic<std::atomic<uint64_t>*> RegisteredBitmap{nullptr};
        std::unique_ptr<std::atomic<uint64_t>[]> OwnedBitmap;
        std::mutex PendingMutex;
        std::vector<std::pair<size_t, size_t>> PendingRanges;

        struct SavedPageEntry {
            size_t Page = 0U;
            uint8_t* BackingBytes = nullptr;
            uint32_t ArenaSlot = 0U;
            uint16_t CopyBytes = static_cast<uint16_t>(PageSize);
        };
        struct RollbackJournalState {
            bool Active = false;
            bool Aborted = false;
            bool Overflowed = false;
            size_t MaxPages = 0U;
            uint64_t SavedRegionEpoch = 0U;
            std::unique_ptr<uint64_t[]> SavedBitmap;
            std::vector<uint8_t> PageArena;
            std::vector<SavedPageEntry> SavedPages;
            std::vector<DeferredWrite> SavedDeferredWrites;
            std::vector<size_t> SavedDeferredPages;
        };
        uint64_t RegionEpoch = 1U;
        RollbackJournalState Rollback;
    };
    mutable std::unique_ptr<GpuPageTrackState> mGpuPageTrack =
        std::make_unique<GpuPageTrackState>();
    bool ResolveDeferredRead(uint32_t address, size_t size) const;
    void DiscardDeferredWrites(uint32_t address, size_t size) const;
    void ReleaseDeferredPageTraps() const;
};

} // namespace Sm3dlNativeGame
