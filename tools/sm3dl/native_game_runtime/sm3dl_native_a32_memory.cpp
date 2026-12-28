#include "sm3dl_native_a32_memory.h"
#include "sm3dl_native_deferred_read_stats.h"

#include "sm3dl_native_guest_memory_exclusive.h"

#include <algorithm>
#include <atomic>
#include <limits>
#include <stdexcept>

#include <nlohmann/json.hpp>

namespace Sm3dlNativeGame {
namespace {

bool RangeFits(uint32_t baseAddress, size_t size) {
    return size != 0 &&
           static_cast<uint64_t>(baseAddress) + static_cast<uint64_t>(size) <=
               static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) + 1U;
}

bool RangesOverlap(uint32_t leftBase, size_t leftSize, uint32_t rightBase,
                   size_t rightSize) {
    const uint64_t leftEnd = static_cast<uint64_t>(leftBase) + leftSize;
    const uint64_t rightEnd = static_cast<uint64_t>(rightBase) + rightSize;
    return static_cast<uint64_t>(leftBase) < rightEnd &&
           static_cast<uint64_t>(rightBase) < leftEnd;
}

bool IsSupportedSize(uint8_t size) {
    return size == 1 || size == 2 || size == 4 || size == 8;
}

void AddWriteRange(std::vector<std::pair<uint32_t, size_t>>& ranges,
                   uint32_t address, size_t size) {
    uint64_t begin = address, end = begin + size;
    auto first = std::lower_bound(ranges.begin(), ranges.end(), begin,
        [](const auto& range, uint64_t value) {
            return uint64_t{range.first} + range.second < value;
        });
    auto last = first;
    while (last != ranges.end() && last->first <= end) {
        begin = std::min(begin, uint64_t{last->first});
        end = std::max(end, uint64_t{last->first} + last->second);
        ++last;
    }
    const auto position = ranges.erase(first, last);
    ranges.insert(position, {static_cast<uint32_t>(begin), static_cast<size_t>(end - begin)});
}

} // namespace

namespace {
std::atomic<GuestMemoryTableChangeHook> gTableChangeHook{nullptr};
std::atomic<void*> gTableChangeHookUser{nullptr};
thread_local bool gOnPicaGxWorkerThread = false;
} // namespace

void SetOnPicaGxWorkerThread(bool onWorker) noexcept {
    gOnPicaGxWorkerThread = onWorker;
}

bool IsOnPicaGxWorkerThread() noexcept {
    return gOnPicaGxWorkerThread;
}

void SetGuestMemoryTableChangeHook(GuestMemoryTableChangeHook hook,
                                   void* user) noexcept {
    gTableChangeHook.store(nullptr, std::memory_order_release);
    gTableChangeHookUser.store(user, std::memory_order_release);
    gTableChangeHook.store(hook, std::memory_order_release);
}

void GuestMemoryBeforeTableChange() noexcept {
    if (const auto hook = gTableChangeHook.load(std::memory_order_acquire)) {
        hook(gTableChangeHookUser.load(std::memory_order_acquire));
    }
}

NativeA32Memory::NativeA32Memory(const NativeA32Memory& other)
    : mRangeGeneration(other.WriteGeneration()),
      mRegions((other.MaterializeDeferredWrites()
                    ? other.mRegions
                    : throw std::runtime_error("cannot copy deferred guest memory"))),
    mWriteTraceFingerprint(other.mWriteTraceFingerprint),
    mFastReadMismatchCount(other.mFastReadMismatchCount),
    mLastFastReadMismatchAddress(other.mLastFastReadMismatchAddress),
    mLastFastReadMismatchValue(other.mLastFastReadMismatchValue),
    mLastCheckedReadMismatchValue(other.mLastCheckedReadMismatchValue),
    mTraceWriteFingerprint(other.mTraceWriteFingerprint) {
    RebuildPageTable();
}

NativeA32Memory& NativeA32Memory::operator=(const NativeA32Memory& other) {
    if (this != &other) {
        if (!other.MaterializeDeferredWrites())
            throw std::runtime_error("cannot copy deferred guest memory");
        GuestMemoryBeforeTableChange();
        if (mGpuPageTrack != nullptr) {
            auto& rb = mGpuPageTrack->Rollback;
            if (rb.SavedBitmap != nullptr) {
                for (const auto& saved : rb.SavedPages) {
                    rb.SavedBitmap[saved.Page >> 6U] &=
                        ~(uint64_t{1} << (saved.Page & 63U));
                }
            }
            rb.SavedPages.clear();
            rb.SavedDeferredWrites.clear();
            rb.SavedDeferredPages.clear();
            rb.Active = false;
            rb.Aborted = false;
            rb.Overflowed = false;
            ++mGpuPageTrack->RegionEpoch;
        }
        const auto nextRangeGeneration = CurrentRangeGeneration() + 1U;
        mDeferredWrites.clear();
        mDeferredPages.clear();
        mEscapedReadPointers.clear();
        mEscapedWritePointers.clear();
        mRegions = other.mRegions;
        mRangeGeneration = nextRangeGeneration;
        mRangeGenerationBias = nextRangeGeneration - other.WriteGeneration();
        mRangeVersionsValid = mRangeVersionsValid && nextRangeGeneration != 0U;
        mWriteTraceFingerprint = other.mWriteTraceFingerprint;
        mTraceWriteFingerprint = other.mTraceWriteFingerprint;
        mFastReadMismatchCount = other.mFastReadMismatchCount;
        mLastFastReadMismatchAddress = other.mLastFastReadMismatchAddress;
        mLastFastReadMismatchValue = other.mLastFastReadMismatchValue;
        mLastCheckedReadMismatchValue = other.mLastCheckedReadMismatchValue;
        RebuildPageTable();
    }
    return *this;
}

NativeA32Memory::NativeA32Memory(NativeA32Memory&& other) noexcept {
    *this = std::move(other);
}

NativeA32Memory& NativeA32Memory::operator=(NativeA32Memory&& other) noexcept {
    if (this == &other) return *this;
    GuestMemoryBeforeTableChange();
    const auto nextRangeGeneration = CurrentRangeGeneration() + 1U;
    const bool versionsValid =
        mRangeVersionsValid && other.mRangeVersionsValid && nextRangeGeneration != 0U;
    mRegions = std::move(other.mRegions);
    mPageRegions = std::move(other.mPageRegions);
    // The read table follows the page table it mirrors; the moved-from
    // image, left without groups, gets this one's table with every entry
    // zeroed.
    ClearFlatRead();
    std::swap(mFlatRead, other.mFlatRead);
    mFastPageGroups = std::move(other.mFastPageGroups);
    mRangeGenerationBias = nextRangeGeneration - other.WriteGeneration();
    mRangeGeneration = nextRangeGeneration;
    mRangeVersionsValid = versionsValid;
    mWriteTraceFingerprint = other.mWriteTraceFingerprint;
    mTraceWriteFingerprint = other.mTraceWriteFingerprint;
    mFastReadMismatchCount = other.mFastReadMismatchCount;
    mLastFastReadMismatchAddress = other.mLastFastReadMismatchAddress;
    mLastFastReadMismatchValue = other.mLastFastReadMismatchValue;
    mLastCheckedReadMismatchValue = other.mLastCheckedReadMismatchValue;
    mPendingTracedPointerWrites = std::move(other.mPendingTracedPointerWrites);
    mWatchRanges = std::move(other.mWatchRanges);
    mTrappedPages = std::move(other.mTrappedPages);
    mWatchCounters = other.mWatchCounters;
    mWatchActive = other.mWatchActive;
    mWatchSuppressed = other.mWatchSuppressed;
    mWriteObserver = std::move(other.mWriteObserver);
    mObservedWriteRanges = std::move(other.mObservedWriteRanges);
    mObservedWritePages = std::move(other.mObservedWritePages);
    mEscapedWritePointers = std::move(other.mEscapedWritePointers);
    mEscapedReadPointers = std::move(other.mEscapedReadPointers);
    mDeferredWrites = std::move(other.mDeferredWrites);
    mDeferredPages = std::move(other.mDeferredPages);
    mHotRegions = other.mHotRegions;
    other.mHotRegions = {};
    // Transfer GPU page tracking state and advance WriteGen monotonically so
    // any certificate sampled before this move is strictly invalidated while
    // keeping FastPage::Write traps aligned with the transferred page table.
    const uint64_t prevThisGpuGen =
        mGpuPageTrack != nullptr ? mGpuPageTrack->WriteGen.load(std::memory_order_acquire) : 1U;
    const uint64_t prevOtherGpuGen =
        other.mGpuPageTrack != nullptr ? other.mGpuPageTrack->WriteGen.load(std::memory_order_acquire) : 1U;
    mGpuPageTrack = std::move(other.mGpuPageTrack);
    if (mGpuPageTrack == nullptr) {
        mGpuPageTrack = std::make_unique<GpuPageTrackState>();
    }
    const uint64_t nextGpuGen = std::max(prevThisGpuGen, prevOtherGpuGen) + 1U;
    mGpuPageTrack->WriteGen.store(nextGpuGen == 0U ? 1U : nextGpuGen, std::memory_order_release);
    other.mGpuPageTrack = std::make_unique<GpuPageTrackState>();
    other.mGpuPageTrack->WriteGen.store(nextGpuGen + 1U, std::memory_order_release);
    // Backing allocations and their fast pointers move together. Only the
    // destination's certificate epoch changes; no page-table allocation.
    for (auto& group : mFastPageGroups) {
        if (!group) continue;
        for (size_t page = 0; page < FastGroupPageCount; ++page)
            group[page].WriteGeneration = nextRangeGeneration;
    }
    // A reused moved-from image must not revive its old certificates either.
    other.mRangeVersionsValid = false;
    return *this;
}

void NativeA32Memory::SetError(std::string* error, std::string_view message) {
    if (error != nullptr) {
        *error = message;
    }
}

bool NativeA32Memory::MapRegion(const NativeA32MemoryRegionConfig& config,
                                std::string* error) {
    if (config.Name.empty()) {
        SetError(error, "guest memory region has no name");
        return false;
    }
    if (!RangeFits(config.BaseAddress, config.Size)) {
        SetError(error, "guest memory region has an invalid address range");
        return false;
    }
    if (config.InitialBytes.size() > config.Size) {
        SetError(error, "guest memory initial image exceeds its region");
        return false;
    }
    if (mRegions.size() >= AmbiguousPage - 1U) {
        SetError(error, "guest memory has too many regions for its page table");
        return false;
    }
    for (const auto& region : mRegions) {
        if (RangesOverlap(config.BaseAddress, config.Size, region.BaseAddress,
                          region.Bytes.size())) {
            SetError(error, "guest memory regions overlap");
            return false;
        }
    }

    GuestMemoryBeforeTableChange();
    AbortRollbackCheckpoint();
    Region region;
    region.Name = config.Name;
    region.BaseAddress = config.BaseAddress;
    if (config.InitialBytes.size() == config.Size) {
        region.Bytes.assign(config.InitialBytes.begin(),
                            config.InitialBytes.end());
    } else {
        region.Bytes.resize(config.Size);
        if (!config.InitialBytes.empty()) {
            std::copy(config.InitialBytes.begin(), config.InitialBytes.end(),
                      region.Bytes.begin());
        }
        std::fill(region.Bytes.begin() +
                      static_cast<std::ptrdiff_t>(config.InitialBytes.size()),
                  region.Bytes.end(), uint8_t{0});
    }
    region.Writable = config.Writable;
    region.Executable = config.Executable;
    const auto insertPos = std::lower_bound(
        mRegions.begin(), mRegions.end(), region.BaseAddress,
        [](const Region& existing, uint32_t baseAddress) {
            return existing.BaseAddress < baseAddress;
        });
    const size_t insertIndex = static_cast<size_t>(insertPos - mRegions.begin());
    mRegions.insert(insertPos, std::move(region));

    // Incrementally update mPageRegions / mFastPageGroups / mFlatRead instead
    // of zeroing the entire 2 MiB page table on every mapped region.
    if (mPageRegions.size() != PageCount) {
        if (mRegions.size() > 1U) {
            RebuildPageTable();
            return true;
        }
        mPageRegions.assign(PageCount, 0U);
        ClearFlatRead();
        for (auto& group : mFastPageGroups) {
            group.reset();
        }
    } else if (insertIndex + 1U < mRegions.size()) {
        // Inserting before existing regions shifts their 1-based page-table
        // indices up by 1; update only their mapped pages (existing FastPage
        // pointers remain valid because moving std::vector keeps heap buffers).
        for (size_t rIdx = insertIndex + 1U; rIdx < mRegions.size(); ++rIdx) {
            const auto& shifted = mRegions[rIdx];
            const uint64_t shiftedLast =
                static_cast<uint64_t>(shifted.BaseAddress) +
                shifted.Bytes.size() - 1U;
            const size_t firstPage = shifted.BaseAddress >> PageShift;
            const size_t lastPage = static_cast<size_t>(shiftedLast >> PageShift);
            const uint16_t shiftedValue = static_cast<uint16_t>(rIdx + 1U);
            for (size_t page = firstPage; page <= lastPage; ++page) {
                if (mPageRegions[page] != AmbiguousPage) {
                    mPageRegions[page] = shiftedValue;
                }
            }
        }
    }

    const auto& inserted = mRegions[insertIndex];
    const uint64_t lastAddress =
        static_cast<uint64_t>(inserted.BaseAddress) +
        inserted.Bytes.size() - 1U;
    const size_t firstPage = inserted.BaseAddress >> PageShift;
    const size_t lastPage = static_cast<size_t>(lastAddress >> PageShift);
    const uint16_t pageValue = static_cast<uint16_t>(insertIndex + 1U);
    const uint64_t regionEnd =
        static_cast<uint64_t>(inserted.BaseAddress) + inserted.Bytes.size();
    const uint64_t currentGen = CurrentRangeGeneration();
    for (size_t page = firstPage; page <= lastPage; ++page) {
        auto& entry = mPageRegions[page];
        if (entry == 0U) {
            entry = pageValue;
        } else if (entry != pageValue) {
            entry = AmbiguousPage;
        }
        auto& group = mFastPageGroups[page / FastGroupPageCount];
        if (!group) group = std::make_unique<FastPage[]>(FastGroupPageCount);
        auto& fastPage = group[page & FastGroupPageMask];
        fastPage.WriteGeneration = currentGen;

        const uint64_t pageAddress = static_cast<uint64_t>(page) << PageShift;
        if (pageAddress >= inserted.BaseAddress &&
            pageAddress + PageSize <= regionEnd) {
            const size_t offset =
                static_cast<size_t>(pageAddress - inserted.BaseAddress);
            const bool trapped =
                std::binary_search(mTrappedPages.begin(), mTrappedPages.end(),
                                   page) ||
                std::binary_search(mDeferredPages.begin(), mDeferredPages.end(),
                                   page);
            if (!trapped) {
                AssignFastPointers(page, fastPage,
                                   inserted.Bytes.data() + offset,
                                   inserted.Writable);
            }
        }
    }
    RefreshHotRegions();
    if (mGpuPageTrack != nullptr) {
        ++mGpuPageTrack->RegionEpoch;
        if (mGpuPageTrack->Rollback.Active) {
            mGpuPageTrack->Rollback.Aborted = true;
        }
        mGpuPageTrack->WriteGen.fetch_add(1U, std::memory_order_release);
    }
    return true;
}

void NativeA32Memory::RefreshHotRegions() noexcept {
    mHotRegions = {};
    // Prioritize writable regions (Linear FCRAM, Heap, VRAM) over read-only
    // code regions so hot PICA texture, vertex, and render-target range checks
    // resolve in registers without touching the 2 MiB mPageRegions table.
    uint64_t slotScore[HotRegions::kCount]{};
    for (size_t idx = 0U; idx < mRegions.size(); ++idx) {
        const auto& r = mRegions[idx];
        const size_t sz = r.Bytes.size();
        if (sz == 0U || sz > std::numeric_limits<uint32_t>::max() ||
            idx > std::numeric_limits<uint16_t>::max()) {
            continue;
        }
        const uint32_t sz32 = static_cast<uint32_t>(sz);
        const uint64_t score =
            (r.Writable ? (uint64_t{1} << 32U) : uint64_t{0}) | uint64_t{sz32};
        for (size_t slot = 0U; slot < HotRegions::kCount; ++slot) {
            if (score > slotScore[slot]) {
                for (size_t shift = HotRegions::kCount - 1U; shift > slot; --shift) {
                    slotScore[shift] = slotScore[shift - 1U];
                    mHotRegions.Base[shift] = mHotRegions.Base[shift - 1U];
                    mHotRegions.Size[shift] = mHotRegions.Size[shift - 1U];
                    mHotRegions.Index[shift] = mHotRegions.Index[shift - 1U];
                }
                slotScore[slot] = score;
                mHotRegions.Base[slot] = r.BaseAddress;
                mHotRegions.Size[slot] = sz32;
                mHotRegions.Index[slot] = static_cast<uint16_t>(idx);
                break;
            }
        }
    }
}

void NativeA32Memory::RebuildPageTable() {
    GuestMemoryBeforeTableChange();
    ResetGpuRegisteredPages();
    mPageRegions.assign(PageCount, 0U);
    ClearFlatRead();
    for (auto& group : mFastPageGroups) {
        group.reset();
    }
    for (size_t regionIndex = 0; regionIndex < mRegions.size();
         ++regionIndex) {
        auto& region = mRegions[regionIndex];
        const uint64_t lastAddress =
            static_cast<uint64_t>(region.BaseAddress) +
            region.Bytes.size() - 1U;
        const size_t firstPage = region.BaseAddress >> PageShift;
        const size_t lastPage = static_cast<size_t>(lastAddress >> PageShift);
        const uint16_t pageValue =
            static_cast<uint16_t>(regionIndex + 1U);
        for (size_t page = firstPage; page <= lastPage; ++page) {
            auto& entry = mPageRegions[page];
            if (entry == 0U) {
                entry = pageValue;
            } else if (entry != pageValue) {
                entry = AmbiguousPage;
            }
            auto& group = mFastPageGroups[page / FastGroupPageCount];
            if (!group) group = std::make_unique<FastPage[]>(FastGroupPageCount);
            auto& fastPage = group[page & FastGroupPageMask];
            fastPage.WriteGeneration = CurrentRangeGeneration();

            const uint64_t pageAddress =
                static_cast<uint64_t>(page) << PageShift;
            const uint64_t regionEnd =
                static_cast<uint64_t>(region.BaseAddress) +
                region.Bytes.size();
            if (pageAddress >= region.BaseAddress &&
                pageAddress + PageSize <= regionEnd) {
                const size_t offset = static_cast<size_t>(
                    pageAddress - region.BaseAddress);
                // Watched pages keep no fast entry: typed accesses then take
                // the checked path, which reads and writes the same bytes.
                const bool trapped =
                    std::binary_search(mTrappedPages.begin(), mTrappedPages.end(), page) ||
                    std::binary_search(mDeferredPages.begin(), mDeferredPages.end(), page);
                if (trapped) {
                    continue;
                }
                AssignFastPointers(page, fastPage, region.Bytes.data() + offset,
                                   region.Writable);
            }
        }
    }
    RefreshHotRegions();
}

bool NativeA32Memory::FlatReadTableConsistent() const noexcept {
    for (size_t page = 0; page < PageCount; ++page) {
        const auto& group = mFastPageGroups[page / FastGroupPageCount];
        const uint8_t* read =
            group ? group[page & FastGroupPageMask].Read : nullptr;
        const uintptr_t expected =
            read != nullptr ? reinterpret_cast<uintptr_t>(read) -
                                  (static_cast<uintptr_t>(page) << PageShift)
                            : uintptr_t{0};
        if (mFlatRead[page] != expected) {
            return false;
        }
    }
    return true;
}

void NativeA32Memory::AssignFastPointers(size_t page, FastPage& entry,
                                         const uint8_t* bytes,
                                         bool writable) const noexcept {
    entry.Bytes = bytes;
    // While write tracing is enabled no typed access may complete inline:
    // reads must be cross-checked and writes recorded by the slow path.
    entry.Read = mTraceWriteFingerprint ? nullptr : bytes;
    SetFlatRead(page, entry.Read);
    entry.Write = !mTraceWriteFingerprint && writable &&
                          !IsGpuRegisteredPage(page) &&
                          !IsRollbackTrappedPage(page) &&
                          !std::binary_search(mObservedWritePages.begin(),
                                              mObservedWritePages.end(), page)
                      ? const_cast<uint8_t*>(bytes) : nullptr;
}

bool NativeA32Memory::IsRollbackTrappedPage(size_t page) const noexcept {
    if (mGpuPageTrack == nullptr || !mGpuPageTrack->Rollback.Active ||
        page >= PageCount) [[likely]] {
        return false;
    }
    const auto* bitmap = mGpuPageTrack->Rollback.SavedBitmap.get();
    if (bitmap == nullptr) {
        return true;
    }
    return (bitmap[page >> 6U] & (uint64_t{1} << (page & 63U))) == 0U;
}

void NativeA32Memory::AbortRollbackCheckpoint() const noexcept {
    if (mGpuPageTrack != nullptr && mGpuPageTrack->Rollback.Active) {
        mGpuPageTrack->Rollback.Aborted = true;
    }
}

bool NativeA32Memory::BeginRollbackCheckpoint(size_t maxPages) {
    if (mGpuPageTrack == nullptr || mGpuPageTrack->Rollback.Active ||
        mTraceWriteFingerprint || !mEscapedWritePointers.empty() ||
        !mRangeVersionsValid || maxPages == 0U) {
        return false;
    }
    GuestMemoryBeforeTableChange();
    auto& rb = mGpuPageTrack->Rollback;
    if (!rb.SavedBitmap) {
        rb.SavedBitmap = std::make_unique<uint64_t[]>(GpuPageTrackState::kBitmapWords);
        std::memset(rb.SavedBitmap.get(), 0,
                    GpuPageTrackState::kBitmapWords * sizeof(uint64_t));
    }
    const size_t arenaBytes = maxPages * PageSize;
    if (rb.PageArena.size() < arenaBytes) {
        rb.PageArena.resize(arenaBytes);
    }
    rb.SavedPages.clear();
    if (rb.SavedPages.capacity() < maxPages) {
        rb.SavedPages.reserve(maxPages);
    }
    rb.MaxPages = maxPages;
    rb.SavedRegionEpoch = mGpuPageTrack->RegionEpoch;
    rb.SavedDeferredWrites = mDeferredWrites;
    rb.SavedDeferredPages = mDeferredPages;
    rb.Aborted = false;
    rb.Overflowed = false;
    rb.Active = true;
    // Trap every mapped writable page's fast write pointer so the first write
    // to any page captures its original 4 KiB image before mutating bytes.
    for (const auto& region : mRegions) {
        if (!region.Writable || region.Bytes.empty()) {
            continue;
        }
        const size_t firstPage = region.BaseAddress >> PageShift;
        const size_t lastPage = static_cast<size_t>(
            (static_cast<uint64_t>(region.BaseAddress) + region.Bytes.size() - 1U) >>
            PageShift);
        for (size_t page = firstPage; page <= lastPage; ++page) {
            auto& group = mFastPageGroups[page / FastGroupPageCount];
            if (group) {
                group[page & FastGroupPageMask].Write = nullptr;
            }
        }
    }
    return true;
}

void NativeA32Memory::RecordRollbackRangeBeforeWrite(
    uint32_t address, size_t size) const noexcept {
    if (size == 0U || mGpuPageTrack == nullptr ||
        !mGpuPageTrack->Rollback.Active) [[likely]] {
        return;
    }
    auto& rb = mGpuPageTrack->Rollback;
    if (rb.Aborted || rb.Overflowed) [[unlikely]] {
        return;
    }
    const size_t firstPage = address >> PageShift;
    const size_t lastPage = static_cast<size_t>(
        (static_cast<uint64_t>(address) + size - 1U) >> PageShift);
    uint64_t* const bitmap = rb.SavedBitmap.get();
    for (size_t page = firstPage; page <= lastPage && page < PageCount; ++page) {
        const size_t wordIdx = page >> 6U;
        const uint64_t bit = uint64_t{1} << (page & 63U);
        if ((bitmap[wordIdx] & bit) != 0U) {
            continue;
        }
        auto& group = mFastPageGroups[page / FastGroupPageCount];
        FastPage* entry = group ? &group[page & FastGroupPageMask] : nullptr;
        if (entry != nullptr && entry->Bytes != nullptr) {
            if (rb.SavedPages.size() >= rb.MaxPages) {
                rb.Overflowed = true;
                rb.Aborted = true;
                return;
            }
            const uint32_t slot = static_cast<uint32_t>(rb.SavedPages.size());
            std::memcpy(rb.PageArena.data() + static_cast<size_t>(slot) * PageSize,
                        entry->Bytes, PageSize);
            bitmap[wordIdx] |= bit;
            rb.SavedPages.push_back({page, const_cast<uint8_t*>(entry->Bytes), slot,
                                     static_cast<uint16_t>(PageSize)});
        } else {
            const uint32_t pageAddr = static_cast<uint32_t>(page << PageShift);
            const uint64_t pageEnd = static_cast<uint64_t>(pageAddr) + PageSize;
            bool savedAnySlice = false;
            for (auto& region : mRegions) {
                const uint64_t regBegin = region.BaseAddress;
                const uint64_t regEnd = regBegin + region.Bytes.size();
                if (regEnd <= pageAddr || regBegin >= pageEnd) {
                    continue;
                }
                const uint64_t overlapBegin = std::max<uint64_t>(regBegin, pageAddr);
                const uint64_t overlapEnd = std::min<uint64_t>(regEnd, pageEnd);
                if (overlapEnd > overlapBegin) {
                    if (rb.SavedPages.size() >= rb.MaxPages) {
                        rb.Overflowed = true;
                        rb.Aborted = true;
                        return;
                    }
                    const uint32_t slot = static_cast<uint32_t>(rb.SavedPages.size());
                    const uint16_t copyBytes =
                        static_cast<uint16_t>(overlapEnd - overlapBegin);
                    uint8_t* backing = region.Bytes.data() + (overlapBegin - regBegin);
                    std::memcpy(rb.PageArena.data() + static_cast<size_t>(slot) * PageSize,
                                backing, copyBytes);
                    rb.SavedPages.push_back({page, backing, slot, copyBytes});
                    savedAnySlice = true;
                }
            }
            if (!savedAnySlice) {
                continue;
            }
            bitmap[wordIdx] |= bit;
        }
        if (entry != nullptr && entry->Bytes != nullptr &&
            entry->Write == nullptr && !mTraceWriteFingerprint &&
            !IsGpuRegisteredPage(page) &&
            !std::binary_search(mObservedWritePages.begin(),
                                mObservedWritePages.end(), page) &&
            !std::binary_search(mTrappedPages.begin(), mTrappedPages.end(), page) &&
            !std::binary_search(mDeferredPages.begin(), mDeferredPages.end(), page)) {
            const uint32_t pageAddr = static_cast<uint32_t>(page << PageShift);
            const auto* region = FindRegion(pageAddr, PageSize);
            if (region != nullptr && region->Writable) {
                entry->Write = const_cast<uint8_t*>(entry->Bytes);
            }
        }
    }
}

void NativeA32Memory::RestoreWritableFastPointersAfterRollback(
    const std::vector<size_t>& previousDeferredPages) noexcept {
    if (previousDeferredPages != mDeferredPages) {
        for (const size_t page : previousDeferredPages) {
            if (std::binary_search(mDeferredPages.begin(), mDeferredPages.end(), page) ||
                std::binary_search(mTrappedPages.begin(), mTrappedPages.end(), page)) {
                continue;
            }
            auto& group = mFastPageGroups[page / FastGroupPageCount];
            if (!group) {
                continue;
            }
            const uint32_t address = static_cast<uint32_t>(page << PageShift);
            const auto* region = FindRegion(address, PageSize);
            if (region == nullptr) {
                continue;
            }
            auto& entry = group[page & FastGroupPageMask];
            const uint8_t* bytes =
                region->Bytes.data() + (address - region->BaseAddress);
            AssignFastPointers(page, entry, bytes, region->Writable);
        }
        for (const size_t page : mDeferredPages) {
            auto& group = mFastPageGroups[page / FastGroupPageCount];
            if (!group) {
                continue;
            }
            auto& entry = group[page & FastGroupPageMask];
            if (entry.Read != nullptr || entry.Write != nullptr || entry.Bytes != nullptr) {
                entry.Read = nullptr;
                SetFlatRead(page, nullptr);
                entry.Write = nullptr;
                entry.Bytes = nullptr;
            }
        }
    }
    if (mTraceWriteFingerprint) {
        return;
    }
    const bool hasGpuTracked =
        mGpuPageTrack != nullptr &&
        mGpuPageTrack->HasAnyRegistered.load(std::memory_order_relaxed);
    const bool hasObserved = !mObservedWritePages.empty();
    for (const auto& region : mRegions) {
        if (!region.Writable || region.Bytes.empty()) {
            continue;
        }
        const size_t firstPage = region.BaseAddress >> PageShift;
        const size_t lastPage = static_cast<size_t>(
            (static_cast<uint64_t>(region.BaseAddress) + region.Bytes.size() - 1U) >>
            PageShift);
        for (size_t page = firstPage; page <= lastPage; ++page) {
            auto& group = mFastPageGroups[page / FastGroupPageCount];
            if (!group) {
                continue;
            }
            auto& entry = group[page & FastGroupPageMask];
            if (entry.Bytes == nullptr || entry.Write != nullptr) {
                continue;
            }
            if (hasGpuTracked && IsGpuRegisteredPage(page)) {
                continue;
            }
            if (hasObserved &&
                std::binary_search(mObservedWritePages.begin(),
                                   mObservedWritePages.end(), page)) {
                continue;
            }
            entry.Write = const_cast<uint8_t*>(entry.Bytes);
        }
    }
}

void NativeA32Memory::CommitRollbackCheckpoint() {
    if (mGpuPageTrack == nullptr || !mGpuPageTrack->Rollback.Active) {
        return;
    }
    GuestMemoryBeforeTableChange();
    auto& rb = mGpuPageTrack->Rollback;
    uint64_t* const bitmap = rb.SavedBitmap.get();
    if (bitmap != nullptr) {
        for (const auto& saved : rb.SavedPages) {
            bitmap[saved.Page >> 6U] &= ~(uint64_t{1} << (saved.Page & 63U));
        }
    }
    rb.SavedPages.clear();
    rb.SavedDeferredWrites.clear();
    rb.SavedDeferredPages.clear();
    rb.Aborted = false;
    rb.Overflowed = false;
    rb.Active = false;
    RestoreWritableFastPointersAfterRollback(mDeferredPages);
}

bool NativeA32Memory::CommitAndRearmRollbackCheckpoint() {
    if (mGpuPageTrack == nullptr || !mGpuPageTrack->Rollback.Active) {
        return false;
    }
    if (!mEscapedWritePointers.empty()) {
        CommitRollbackCheckpoint();
        return false;
    }
    GuestMemoryBeforeTableChange();
    auto& rb = mGpuPageTrack->Rollback;
    if (rb.Aborted || rb.Overflowed ||
        rb.SavedRegionEpoch != mGpuPageTrack->RegionEpoch) {
        const size_t maxPages = rb.MaxPages;
        CommitRollbackCheckpoint();
        return BeginRollbackCheckpoint(maxPages);
    }
    // O(dirty) fast path: untouched writable pages are already write-trapped
    // (Write == nullptr), so only clear SavedBitmap and re-trap the dirty pages.
    uint64_t* const bitmap = rb.SavedBitmap.get();
    for (const auto& saved : rb.SavedPages) {
        if (bitmap != nullptr) {
            bitmap[saved.Page >> 6U] &= ~(uint64_t{1} << (saved.Page & 63U));
        }
        auto& group = mFastPageGroups[saved.Page / FastGroupPageCount];
        if (group) {
            group[saved.Page & FastGroupPageMask].Write = nullptr;
        }
    }
    rb.SavedPages.clear();
    rb.SavedRegionEpoch = mGpuPageTrack->RegionEpoch;
    rb.SavedDeferredWrites = mDeferredWrites;
    rb.SavedDeferredPages = mDeferredPages;
    rb.Aborted = false;
    rb.Overflowed = false;
    return true;
}

bool NativeA32Memory::CanRollback() const noexcept {
    if (mGpuPageTrack == nullptr) {
        return false;
    }
    const auto& rb = mGpuPageTrack->Rollback;
    return rb.Active && !rb.Aborted && !rb.Overflowed &&
           rb.SavedRegionEpoch == mGpuPageTrack->RegionEpoch;
}

bool NativeA32Memory::RollbackToCheckpoint() {
    if (mGpuPageTrack == nullptr || !mGpuPageTrack->Rollback.Active) {
        return false;
    }
    GuestMemoryBeforeTableChange();
    auto& rb = mGpuPageTrack->Rollback;
    const bool valid = !rb.Aborted && !rb.Overflowed &&
                       rb.SavedRegionEpoch == mGpuPageTrack->RegionEpoch;
    uint64_t* const bitmap = rb.SavedBitmap.get();
    if (!valid) {
        if (bitmap != nullptr) {
            for (const auto& saved : rb.SavedPages) {
                bitmap[saved.Page >> 6U] &= ~(uint64_t{1} << (saved.Page & 63U));
            }
        }
        rb.SavedPages.clear();
        rb.SavedDeferredWrites.clear();
        rb.SavedDeferredPages.clear();
        rb.Active = false;
        RestoreWritableFastPointersAfterRollback(mDeferredPages);
        return false;
    }
    const uint64_t nextGen = ++mRangeGeneration;
    if (nextGen == 0U) {
        mRangeVersionsValid = false;
    }
    const bool hasGpuTracked =
        mGpuPageTrack->HasAnyRegistered.load(std::memory_order_relaxed);
    const bool hasWriteObserver = static_cast<bool>(mWriteObserver) && !mWatchSuppressed;
    for (const auto& saved : rb.SavedPages) {
        std::memcpy(saved.BackingBytes,
                    rb.PageArena.data() +
                        static_cast<size_t>(saved.ArenaSlot) * PageSize,
                    saved.CopyBytes);
        if (bitmap != nullptr) {
            bitmap[saved.Page >> 6U] &= ~(uint64_t{1} << (saved.Page & 63U));
        }
        auto& group = mFastPageGroups[saved.Page / FastGroupPageCount];
        if (group) {
            group[saved.Page & FastGroupPageMask].WriteGeneration = nextGen;
        }
        if (hasGpuTracked) {
            OnGpuTrackedRangeWritten(saved.Page, saved.Page);
        }
        if (hasWriteObserver) {
            const uint32_t pageAddr = static_cast<uint32_t>(saved.Page << PageShift);
            const auto overlap = std::lower_bound(
                mObservedWriteRanges.begin(), mObservedWriteRanges.end(), pageAddr,
                [](const auto& range, uint32_t value) {
                    return uint64_t{range.first} + range.second <= value;
                });
            if (overlap != mObservedWriteRanges.end() &&
                overlap->first < uint64_t{pageAddr} + saved.CopyBytes) {
                mWriteObserver(pageAddr, saved.CopyBytes);
            }
        }
    }
    if (!rb.SavedPages.empty()) {
        mGpuPageTrack->WriteGen.fetch_add(1U, std::memory_order_release);
    }
    std::vector<size_t> previousDeferredPages = std::move(mDeferredPages);
    mDeferredWrites = std::move(rb.SavedDeferredWrites);
    mDeferredPages = std::move(rb.SavedDeferredPages);
    rb.SavedPages.clear();
    rb.SavedDeferredWrites.clear();
    rb.SavedDeferredPages.clear();
    rb.Aborted = false;
    rb.Overflowed = false;
    rb.Active = false;
    RestoreWritableFastPointersAfterRollback(previousDeferredPages);
    return true;
}

bool NativeA32Memory::RollbackCheckpointActive() const noexcept {
    return mGpuPageTrack != nullptr && mGpuPageTrack->Rollback.Active;
}

bool NativeA32Memory::RollbackCheckpointAborted() const noexcept {
    return mGpuPageTrack != nullptr && mGpuPageTrack->Rollback.Aborted;
}

NativeA32Memory::RollbackStats
NativeA32Memory::CurrentRollbackStats() const noexcept {
    RollbackStats stats{};
    if (mGpuPageTrack != nullptr) {
        const auto& rb = mGpuPageTrack->Rollback;
        stats.SavedPages = rb.SavedPages.size();
        stats.MaxPages = rb.MaxPages;
        stats.Active = rb.Active;
        stats.Aborted = rb.Aborted;
        stats.Overflowed = rb.Overflowed;
    }
    return stats;
}

bool NativeA32Memory::IsGpuRegisteredPage(size_t page) const noexcept {
    if (mGpuPageTrack == nullptr ||
        !mGpuPageTrack->HasAnyRegistered.load(std::memory_order_relaxed) ||
        page >= PageCount) {
        return false;
    }
    const auto* bitmap = mGpuPageTrack->RegisteredBitmap.load(std::memory_order_acquire);
    if (bitmap == nullptr) {
        return false;
    }
    return (bitmap[page >> 6U].load(std::memory_order_acquire) &
            (uint64_t{1} << (page & 63U))) != 0U;
}

void NativeA32Memory::ResetGpuRegisteredPages() noexcept {
    if (mGpuPageTrack == nullptr) {
        return;
    }
    {
        std::lock_guard lock(mGpuPageTrack->PendingMutex);
        mGpuPageTrack->PendingRanges.clear();
        mGpuPageTrack->HasPending.store(false, std::memory_order_release);
    }
    if (mGpuPageTrack->HasAnyRegistered.exchange(false, std::memory_order_acq_rel)) {
        auto* bitmap = mGpuPageTrack->RegisteredBitmap.load(std::memory_order_acquire);
        if (bitmap != nullptr) {
            for (size_t i = 0U; i < GpuPageTrackState::kBitmapWords; ++i) {
                bitmap[i].store(0U, std::memory_order_relaxed);
            }
        }
    }
    mGpuPageTrack->WriteGen.fetch_add(1U, std::memory_order_release);
}

void NativeA32Memory::ClearGpuRegisteredPages() noexcept {
    GuestMemoryBeforeTableChange();
    ResetGpuRegisteredPages();
    RefreshFastPointers();
}

void NativeA32Memory::RestoreFastWriteAfterGpuUntrap(size_t page) noexcept {
    auto& group = mFastPageGroups[page / FastGroupPageCount];
    if (!group) {
        return;
    }
    FastPage& entry = group[page & FastGroupPageMask];
    if (entry.Bytes == nullptr || entry.Write != nullptr || mTraceWriteFingerprint) {
        return;
    }
    if (IsRollbackTrappedPage(page) ||
        std::binary_search(mObservedWritePages.begin(), mObservedWritePages.end(), page) ||
        std::binary_search(mTrappedPages.begin(), mTrappedPages.end(), page) ||
        std::binary_search(mDeferredPages.begin(), mDeferredPages.end(), page)) {
        return;
    }
    const uint32_t address = static_cast<uint32_t>(page << PageShift);
    const auto* region = FindRegion(address, PageSize);
    if (region != nullptr && region->Writable) {
        entry.Write = const_cast<uint8_t*>(entry.Bytes);
    }
}

void NativeA32Memory::OnGpuTrackedRangeWritten(size_t firstPage, size_t lastPage) noexcept {
    if (mGpuPageTrack == nullptr) {
        return;
    }
    auto* bitmap = mGpuPageTrack->RegisteredBitmap.load(std::memory_order_acquire);
    if (bitmap == nullptr) {
        return;
    }
    size_t inlineCleared[32];
    size_t inlineCount = 0U;
    bool overflowed = false;
    bool hitAny = false;
    for (size_t page = firstPage; page <= lastPage && page < PageCount; ++page) {
        const size_t wordIdx = page >> 6U;
        const uint64_t bit = uint64_t{1} << (page & 63U);
        if ((bitmap[wordIdx].load(std::memory_order_relaxed) & bit) != 0U) {
            const uint64_t prev = bitmap[wordIdx].fetch_and(~bit, std::memory_order_acq_rel);
            if ((prev & bit) != 0U) {
                hitAny = true;
                if (inlineCount < 32U) {
                    inlineCleared[inlineCount++] = page;
                } else {
                    overflowed = true;
                }
            }
        }
    }
    if (!hitAny) {
        return;
    }
    // Bump WriteGen BEFORE restoring FastPage::Write so any concurrent reader
    // that observes the old WriteGen sees the cleared bit (or observes the new
    // WriteGen after the bit was cleared).
    mGpuPageTrack->WriteGen.fetch_add(1U, std::memory_order_release);
    if (!overflowed) {
        for (size_t i = 0U; i < inlineCount; ++i) {
            RestoreFastWriteAfterGpuUntrap(inlineCleared[i]);
        }
    } else {
        for (size_t page = firstPage; page <= lastPage && page < PageCount; ++page) {
            if (!IsGpuRegisteredPage(page)) {
                RestoreFastWriteAfterGpuUntrap(page);
            }
        }
    }
}

bool NativeA32Memory::RegisterGpuPages(uint32_t guestAddress, size_t size) const noexcept {
    if (size == 0U || !mRangeVersionsValid || !mEscapedWritePointers.empty() ||
        mGpuPageTrack == nullptr ||
        uint64_t{guestAddress} + size > (uint64_t{1} << 32U)) {
        return false;
    }
    const size_t firstPage = guestAddress >> PageShift;
    const size_t lastPage = static_cast<size_t>((uint64_t{guestAddress} + size - 1U) >> PageShift);
    auto* bitmap = mGpuPageTrack->RegisteredBitmap.load(std::memory_order_acquire);
    if (bitmap != nullptr) {
        bool allArmed = true;
        for (size_t page = firstPage; page <= lastPage; ++page) {
            if ((bitmap[page >> 6U].load(std::memory_order_acquire) &
                 (uint64_t{1} << (page & 63U))) == 0U) {
                allArmed = false;
                break;
            }
        }
        if (allArmed) {
            return true;
        }
    }
    if (IsOnPicaGxWorkerThread()) {
        std::lock_guard lock(mGpuPageTrack->PendingMutex);
        if (mGpuPageTrack->PendingRanges.size() < 4096U) {
            mGpuPageTrack->PendingRanges.emplace_back(firstPage, lastPage);
            mGpuPageTrack->HasPending.store(true, std::memory_order_release);
        }
        return false;
    }
    if (bitmap == nullptr) {
        try {
            auto owned = std::make_unique<std::atomic<uint64_t>[]>(GpuPageTrackState::kBitmapWords);
            for (size_t i = 0U; i < GpuPageTrackState::kBitmapWords; ++i) {
                owned[i].store(0U, std::memory_order_relaxed);
            }
            bitmap = owned.get();
            mGpuPageTrack->OwnedBitmap = std::move(owned);
            mGpuPageTrack->RegisteredBitmap.store(bitmap, std::memory_order_release);
        } catch (...) {
            return false;
        }
    }
    for (size_t page = firstPage; page <= lastPage; ++page) {
        const auto& group = mFastPageGroups[page / FastGroupPageCount];
        if (!group) {
            return false;
        }
        group[page & FastGroupPageMask].Write = nullptr;
        bitmap[page >> 6U].fetch_or(uint64_t{1} << (page & 63U), std::memory_order_release);
    }
    mGpuPageTrack->HasAnyRegistered.store(true, std::memory_order_release);
    return true;
}

void NativeA32Memory::DrainPendingGpuPageRegistrations() noexcept {
    if (mGpuPageTrack == nullptr ||
        !mGpuPageTrack->HasPending.load(std::memory_order_acquire)) [[likely]] {
        return;
    }
    std::vector<std::pair<size_t, size_t>> ranges;
    {
        std::lock_guard lock(mGpuPageTrack->PendingMutex);
        ranges.swap(mGpuPageTrack->PendingRanges);
        mGpuPageTrack->HasPending.store(false, std::memory_order_release);
    }
    if (ranges.empty()) {
        return;
    }
    auto* bitmap = mGpuPageTrack->RegisteredBitmap.load(std::memory_order_acquire);
    if (bitmap == nullptr) {
        try {
            auto owned = std::make_unique<std::atomic<uint64_t>[]>(GpuPageTrackState::kBitmapWords);
            for (size_t i = 0U; i < GpuPageTrackState::kBitmapWords; ++i) {
                owned[i].store(0U, std::memory_order_relaxed);
            }
            bitmap = owned.get();
            mGpuPageTrack->OwnedBitmap = std::move(owned);
            mGpuPageTrack->RegisteredBitmap.store(bitmap, std::memory_order_release);
        } catch (...) {
            return;
        }
    }
    bool armedAny = false;
    for (const auto& [firstPage, lastPage] : ranges) {
        for (size_t page = firstPage; page <= lastPage && page < PageCount; ++page) {
            const auto& group = mFastPageGroups[page / FastGroupPageCount];
            if (!group) {
                continue;
            }
            group[page & FastGroupPageMask].Write = nullptr;
            bitmap[page >> 6U].fetch_or(uint64_t{1} << (page & 63U), std::memory_order_release);
            armedAny = true;
        }
    }
    if (armedAny) {
        mGpuPageTrack->HasAnyRegistered.store(true, std::memory_order_release);
    }
}

void NativeA32Memory::RefreshFastPointers() noexcept {
    for (size_t groupIndex = 0; groupIndex < FastGroupCount; ++groupIndex) {
        auto& group = mFastPageGroups[groupIndex];
        if (!group) continue;
        for (size_t index = 0; index < FastGroupPageCount; ++index) {
            auto& entry = group[index];
            if (entry.Bytes == nullptr) continue;
            const size_t page = groupIndex * FastGroupPageCount + index;
            const auto* region = FindRegion(
                static_cast<uint32_t>(page << PageShift), PageSize);
            AssignFastPointers(page, entry, entry.Bytes,
                               region != nullptr && region->Writable);
        }
    }
}

NativeA32Memory::Region* NativeA32Memory::FindRegion(uint32_t address,
                                                     size_t size) {
    return const_cast<Region*>(
        static_cast<const NativeA32Memory*>(this)->FindRegion(address, size));
}

namespace {

template <typename RegionT>
[[gnu::noinline]] const RegionT* FindRegionSlow(
    const std::vector<RegionT>& regions, uint32_t address,
    uint64_t end) noexcept {
    auto found = std::upper_bound(
        regions.begin(), regions.end(), address,
        [](uint32_t candidate, const RegionT& region) {
            return candidate < region.BaseAddress;
        });
    if (found == regions.begin()) {
        return nullptr;
    }
    const auto& region = *(found - 1);
    if (address >= region.BaseAddress &&
        end <= static_cast<uint64_t>(region.BaseAddress) +
                   region.Bytes.size()) {
        return &region;
    }
    return nullptr;
}

template <typename RegionT, typename HotRegionsT>
[[gnu::always_inline]] inline const RegionT* FindRegionFast(
    const std::vector<RegionT>& regions,
    const HotRegionsT& hotRegions,
    const std::vector<uint16_t>& pageRegions,
    uint32_t address, size_t size, uint32_t pageShift,
    uint16_t ambiguousPage) noexcept {
    if (!RangeFits(address, size)) [[unlikely]] {
        return nullptr;
    }
    for (size_t slot = 0U; slot < HotRegionsT::kCount; ++slot) {
        const uint32_t hotSize = hotRegions.Size[slot];
        if (hotSize == 0U) {
            break;
        }
        const uint32_t hotBase = hotRegions.Base[slot];
        if (address >= hotBase &&
            static_cast<uint64_t>(address - hotBase) + size <= hotSize) {
            return &regions[hotRegions.Index[slot]];
        }
    }
    const uint64_t end = static_cast<uint64_t>(address) + size;
    if (!pageRegions.empty()) [[likely]] {
        const uint16_t pageEntry = pageRegions[address >> pageShift];
        if (pageEntry != 0U && pageEntry != ambiguousPage) [[likely]] {
            const size_t index = pageEntry - 1U;
            if (index < regions.size()) [[likely]] {
                const auto& region = regions[index];
                if (address >= region.BaseAddress &&
                    end <= static_cast<uint64_t>(region.BaseAddress) +
                               region.Bytes.size()) [[likely]] {
                    return &region;
                }
            }
        }
    }
    return FindRegionSlow(regions, address, end);
}

} // namespace

const NativeA32Memory::Region* NativeA32Memory::FindRegion(
    uint32_t address, size_t size) const {
    return FindRegionFast(mRegions, mHotRegions, mPageRegions, address, size,
                          PageShift, AmbiguousPage);
}

bool NativeA32Memory::IsMapped(uint32_t address, size_t size) const {
    return FindRegionFast(mRegions, mHotRegions, mPageRegions, address, size,
                          PageShift, AmbiguousPage) != nullptr;
}

bool NativeA32Memory::IsWritable(uint32_t address, size_t size) const {
    const auto* region = FindRegionFast(mRegions, mHotRegions, mPageRegions,
                                        address, size, PageShift,
                                        AmbiguousPage);
    return region != nullptr && region->Writable;
}

bool NativeA32Memory::IsExecutable(uint32_t address, size_t size) const {
    const auto* region = FindRegionFast(mRegions, mHotRegions, mPageRegions,
                                        address, size, PageShift,
                                        AmbiguousPage);
    return region != nullptr && region->Executable;
}

size_t NativeA32Memory::RegionCount() const {
    return mRegions.size();
}

std::vector<NativeA32MemoryRegionInfo> NativeA32Memory::Regions() const {
    std::vector<NativeA32MemoryRegionInfo> regions;
    regions.reserve(mRegions.size());
    for (const auto& region : mRegions) {
        regions.push_back({region.Name, region.BaseAddress, region.Bytes.size(),
                           region.Writable, region.Executable});
    }
    std::sort(regions.begin(), regions.end(), [](const auto& left, const auto& right) {
        return left.BaseAddress < right.BaseAddress;
    });
    return regions;
}

uint64_t NativeA32Memory::WriteGeneration() const {
    return mRangeGeneration - mRangeGenerationBias;
}

std::optional<uint64_t>
NativeA32Memory::RangeWriteGeneration(uint32_t address,
                                      size_t size) const noexcept {
  if (!mRangeVersionsValid || !RangeFits(address, size)) [[unlikely]] {
      return std::nullopt;
  }
  const size_t firstPage = address >> PageShift;
  const size_t lastPage = (uint64_t{address} + size - 1U) >> PageShift;
  if (firstPage == lastPage) [[likely]] {
      if (mEscapedWritePointers.empty()) [[likely]] {
          const FastPage* pages =
              mFastPageGroups[firstPage >> (FastGroupShift - PageShift)].get();
          if (pages != nullptr) [[likely]] {
              const FastPage& entry = pages[firstPage & FastGroupPageMask];
              // A non-null Bytes pointer is assigned only when the whole 4 KiB
              // page lies inside a single mapped Region (RebuildPageTable), so
              // any non-empty span within that page is mapped without touching
              // the 2 MiB mPageRegions table.
              if (entry.Bytes != nullptr) [[likely]] {
                  const uint64_t wg = entry.WriteGeneration;
                  return wg != 0U ? std::optional<uint64_t>(wg) : std::nullopt;
              }
          }
      }
      if (FindRegionFast(mRegions, mHotRegions, mPageRegions, address, size,
                         PageShift, AmbiguousPage) == nullptr ||
          (!mEscapedWritePointers.empty() &&
           HasEscapedWritePointer(address, size))) {
          return std::nullopt;
      }
      const FastPage* pages =
          mFastPageGroups[firstPage >> (FastGroupShift - PageShift)].get();
      if (pages == nullptr) [[unlikely]] return std::nullopt;
      const uint64_t wg = pages[firstPage & FastGroupPageMask].WriteGeneration;
      return wg != 0U ? std::optional<uint64_t>(wg) : std::nullopt;
  }
  if (FindRegionFast(mRegions, mHotRegions, mPageRegions, address, size,
                     PageShift, AmbiguousPage) == nullptr ||
      (!mEscapedWritePointers.empty() && HasEscapedWritePointer(address, size))) {
      return std::nullopt;
  }
  uint64_t generation = 0;
  const size_t firstGroup = firstPage >> (FastGroupShift - PageShift);
  const size_t lastGroup = lastPage >> (FastGroupShift - PageShift);
  for (size_t groupIndex = firstGroup; groupIndex <= lastGroup; ++groupIndex) {
      const FastPage* pages = mFastPageGroups[groupIndex].get();
      if (pages == nullptr) [[unlikely]] return std::nullopt;
      const size_t start = groupIndex == firstGroup ? (firstPage & FastGroupPageMask) : 0U;
      const size_t end = groupIndex == lastGroup ? (lastPage & FastGroupPageMask) : FastGroupPageMask;
      const FastPage* const cur = pages + start;
      const FastPage* const limit = pages + end + 1U;
      // Single-pass 4-way unrolled branchless min/max scan over FastPage[]
      // avoids a second pass over the span whenever pages carry differing
      // write generations (e.g. partial texture/VB pool or render-target writes).
      const uint64_t first = cur->WriteGeneration;
      if (first == 0U) [[unlikely]] return std::nullopt;
      uint64_t min0 = first;
      uint64_t min1 = first;
      uint64_t max0 = first > generation ? first : generation;
      uint64_t max1 = max0;
      const FastPage* p = cur + 1U;
      for (; p + 4U <= limit; p += 4U) {
          const uint64_t w0 = p[0].WriteGeneration;
          const uint64_t w1 = p[1].WriteGeneration;
          const uint64_t w2 = p[2].WriteGeneration;
          const uint64_t w3 = p[3].WriteGeneration;
          const uint64_t lo01 = w0 < w1 ? w0 : w1;
          const uint64_t hi01 = w0 > w1 ? w0 : w1;
          const uint64_t lo23 = w2 < w3 ? w2 : w3;
          const uint64_t hi23 = w2 > w3 ? w2 : w3;
          min0 = lo01 < min0 ? lo01 : min0;
          max0 = hi01 > max0 ? hi01 : max0;
          min1 = lo23 < min1 ? lo23 : min1;
          max1 = hi23 > max1 ? hi23 : max1;
      }
      for (; p < limit; ++p) {
          const uint64_t w = p->WriteGeneration;
          min0 = w < min0 ? w : min0;
          max0 = w > max0 ? w : max0;
      }
      if ((min0 < min1 ? min0 : min1) == 0U) [[unlikely]] return std::nullopt;
      generation = max0 > max1 ? max0 : max1;
  }
  return generation;
}

bool NativeA32Memory::ReadRangePageWriteGenerations(
    uint32_t address, size_t size, std::vector<uint64_t>& pageGenerations,
    uint64_t& minGenerationOut, uint64_t& maxGenerationOut) const {
  pageGenerations.clear();
  minGenerationOut = 0U;
  maxGenerationOut = 0U;
  if (!mRangeVersionsValid || !RangeFits(address, size)) [[unlikely]] {
      return false;
  }
  if (FindRegionFast(mRegions, mHotRegions, mPageRegions, address, size,
                     PageShift, AmbiguousPage) == nullptr ||
      (!mEscapedWritePointers.empty() && HasEscapedWritePointer(address, size))) {
      return false;
  }
  const size_t firstPage = address >> PageShift;
  const size_t lastPage = (uint64_t{address} + size - 1U) >> PageShift;
  const size_t pageCount = lastPage - firstPage + 1U;
  pageGenerations.resize(pageCount);
  uint64_t minGen = std::numeric_limits<uint64_t>::max();
  uint64_t maxGen = 0U;
  size_t outIndex = 0U;
  const size_t firstGroup = firstPage >> (FastGroupShift - PageShift);
  const size_t lastGroup = lastPage >> (FastGroupShift - PageShift);
  for (size_t groupIndex = firstGroup; groupIndex <= lastGroup; ++groupIndex) {
      const FastPage* pages = mFastPageGroups[groupIndex].get();
      if (pages == nullptr) [[unlikely]] {
          pageGenerations.clear();
          return false;
      }
      const size_t start = groupIndex == firstGroup ? (firstPage & FastGroupPageMask) : 0U;
      const size_t end = groupIndex == lastGroup ? (lastPage & FastGroupPageMask) : FastGroupPageMask;
      for (size_t p = start; p <= end; ++p) {
          const uint64_t w = pages[p].WriteGeneration;
          if (w == 0U) [[unlikely]] {
              pageGenerations.clear();
              return false;
          }
          pageGenerations[outIndex++] = w;
          if (w < minGen) minGen = w;
          if (w > maxGen) maxGen = w;
      }
  }
  minGenerationOut = minGen;
  maxGenerationOut = maxGen;
  return true;
}

void NativeA32Memory::EnableWriteTraceFingerprint(bool enabled) noexcept {
    const bool changed = mTraceWriteFingerprint != enabled;
    mTraceWriteFingerprint = enabled;
    mWriteTraceFingerprint = 14695981039346656037ULL;
    mPendingTracedPointerWrites.clear();
    // The trace state lives in the typed page entries (see FastPage).
    if (changed) RefreshFastPointers();
}

uint64_t NativeA32Memory::WriteTraceFingerprint() noexcept {
    FlushTracedPointerWrites();
    return mWriteTraceFingerprint;
}

uint64_t NativeA32Memory::FastReadMismatchCount() const noexcept {
    return mFastReadMismatchCount;
}

uint32_t NativeA32Memory::LastFastReadMismatchAddress() const noexcept {
    return mLastFastReadMismatchAddress;
}

uint64_t NativeA32Memory::LastFastReadMismatchValue() const noexcept {
    return mLastFastReadMismatchValue;
}

uint64_t NativeA32Memory::LastCheckedReadMismatchValue() const noexcept {
    return mLastCheckedReadMismatchValue;
}

void NativeA32Memory::RecordTracedWrite(
    uint32_t address, std::span<const uint8_t> bytes) noexcept {
    if (!mTraceWriteFingerprint) {
        return;
    }
    const auto append = [&](uint8_t byte) {
        mWriteTraceFingerprint ^= byte;
        mWriteTraceFingerprint *= 1099511628211ULL;
    };
    for (size_t index = 0; index < sizeof(address); ++index) {
        append(static_cast<uint8_t>(address >> (index * 8U)));
    }
    const uint64_t size = bytes.size();
    for (size_t index = 0; index < sizeof(size); ++index) {
        append(static_cast<uint8_t>(size >> (index * 8U)));
    }
    for (const uint8_t byte : bytes) {
        append(byte);
    }
}

void NativeA32Memory::FlushTracedPointerWrites() noexcept {
    for (const auto& [address, size] : mPendingTracedPointerWrites) {
        const auto* region = FindRegion(address, size);
        if (region == nullptr) {
            continue;
        }
        const size_t offset =
            static_cast<size_t>(address - region->BaseAddress);
        RecordTracedWrite(
            address,
            std::span<const uint8_t>(region->Bytes.data() + offset, size));
    }
    mPendingTracedPointerWrites.clear();
}

uint64_t NativeA32Memory::ContentFingerprint() const {
    if (!MaterializeDeferredWrites())
        throw std::runtime_error("cannot fingerprint deferred guest memory");
    uint64_t hash = 14695981039346656037ULL;
    const auto append = [&](const void* data, size_t size) {
        const auto* bytes = static_cast<const uint8_t*>(data);
        for (size_t index = 0; index < size; ++index) {
            hash ^= bytes[index];
            hash *= 1099511628211ULL;
        }
    };
    for (const auto& region : mRegions) {
        append(region.Name.data(), region.Name.size());
        append(&region.BaseAddress, sizeof(region.BaseAddress));
        append(&region.Writable, sizeof(region.Writable));
        append(&region.Executable, sizeof(region.Executable));
        if (!region.Bytes.empty()) {
            append(region.Bytes.data(), region.Bytes.size());
        }
    }
    return hash;
}

uint64_t NativeA32Memory::RawContentFingerprintNoMaterialize() const noexcept {
    uint64_t hash = 14695981039346656037ULL;
    const auto append = [&](const void* data, size_t size) {
        const auto* bytes = static_cast<const uint8_t*>(data);
        for (size_t index = 0; index < size; ++index) {
            hash ^= bytes[index];
            hash *= 1099511628211ULL;
        }
    };
    for (const auto& region : mRegions) {
        append(region.Name.data(), region.Name.size());
        append(&region.BaseAddress, sizeof(region.BaseAddress));
        append(&region.Writable, sizeof(region.Writable));
        append(&region.Executable, sizeof(region.Executable));
        if (!region.Bytes.empty()) {
            append(region.Bytes.data(), region.Bytes.size());
        }
    }
    const size_t deferredCount = mDeferredWrites.size();
    append(&deferredCount, sizeof(deferredCount));
    for (const auto& dw : mDeferredWrites) {
        append(&dw.Address, sizeof(dw.Address));
        append(&dw.Size, sizeof(dw.Size));
    }
    return hash;
}

uint64_t NativeA32Memory::StateFingerprint() const {
    if (!MaterializeDeferredWrites())
        throw std::runtime_error("cannot fingerprint deferred guest memory");
    uint64_t hash = 14695981039346656037ULL;
    const auto append = [&](const void* data, size_t size) {
        const auto* bytes = static_cast<const uint8_t*>(data);
        for (size_t index = 0; index < size; ++index) {
            hash ^= bytes[index];
            hash *= 1099511628211ULL;
        }
    };
    const uint64_t writeGeneration = WriteGeneration();
    append(&writeGeneration, sizeof(writeGeneration));
    for (const auto& region : mRegions) {
        append(region.Name.data(), region.Name.size());
        append(&region.BaseAddress, sizeof(region.BaseAddress));
        append(&region.Writable, sizeof(region.Writable));
        append(&region.Executable, sizeof(region.Executable));
        if (!region.Bytes.empty()) {
            append(region.Bytes.data(), region.Bytes.size());
        }
    }
    return hash;
}

nlohmann::json NativeA32Memory::CaptureState() const {
    if (!MaterializeDeferredWrites())
        throw std::runtime_error("cannot capture deferred guest memory");
    nlohmann::json regions = nlohmann::json::array();
    for (const auto& region : mRegions) {
        regions.push_back({
            {"name", region.Name},
            {"base_address", region.BaseAddress},
            {"writable", region.Writable},
            {"executable", region.Executable},
            {"bytes", nlohmann::json::binary(region.Bytes)},
        });
    }
    return {
        {"format", "sm3dl_native_a32_memory_state_v1"},
        {"write_generation", WriteGeneration()},
        {"regions", std::move(regions)},
    };
}

bool NativeA32Memory::RestoreState(const nlohmann::json& state,
                                   std::string* error) {
    try {
        if (!state.is_object() ||
            state.value("format", std::string{}) !=
                "sm3dl_native_a32_memory_state_v1" ||
            !state.contains("regions") || !state["regions"].is_array()) {
            SetError(error, "native A32 memory state format is invalid");
            return false;
        }
        NativeA32Memory staged;
        for (const auto& encoded : state["regions"]) {
            if (!encoded.is_object() || !encoded.contains("bytes") ||
                !encoded["bytes"].is_binary()) {
                SetError(error, "native A32 memory region state is invalid");
                return false;
            }
            const auto& bytes = encoded["bytes"].get_binary();
            NativeA32MemoryRegionConfig config;
            config.Name = encoded.at("name").get<std::string>();
            config.BaseAddress = encoded.at("base_address").get<uint32_t>();
            config.Size = bytes.size();
            config.Writable = encoded.at("writable").get<bool>();
            config.Executable = encoded.at("executable").get<bool>();
            config.InitialBytes = std::span<const uint8_t>(bytes.data(),
                                                           bytes.size());
            if (!staged.MapRegion(config, error)) {
                return false;
            }
        }
        // A fresh image has no bias: its range generation is architectural.
        staged.mRangeGeneration =
            state.at("write_generation").get<uint64_t>();
        if (staged.mRangeGeneration == 0U) {
            SetError(error,
                     "native A32 memory write generation is invalid");
            return false;
        }
        staged.mTraceWriteFingerprint = mTraceWriteFingerprint;
        staged.PreserveAccessObserversFrom(*this);
        *this = std::move(staged);
        return true;
    } catch (const std::exception& exception) {
        if (error != nullptr) {
            *error = std::string("native A32 memory state decode failed: ") +
                     exception.what();
        }
        return false;
    }
}

namespace {

constexpr uint64_t kMaximumTotalMemoryBytes = 512ULL << 20U;

bool ParseUnsignedU64(const nlohmann::json& value, uint64_t& out) noexcept {
    if (value.is_number_unsigned()) {
        out = value.get<uint64_t>();
        return true;
    }
    if (value.is_number_integer()) {
        const int64_t signedValue = value.get<int64_t>();
        if (signedValue < 0) {
            return false;
        }
        out = static_cast<uint64_t>(signedValue);
        return true;
    }
    return false;
}

bool ValidateRegionMetaList(
    const std::vector<NativeA32MemoryRegionMeta>& regions,
    size_t maxRegionCount, std::string* error) {
    if (regions.size() >= maxRegionCount) {
        if (error != nullptr) {
            *error = "guest memory has too many regions for its page table";
        }
        return false;
    }
    uint64_t totalBytes = 0U;
    std::vector<std::pair<uint32_t, size_t>> spans;
    spans.reserve(regions.size());
    for (const auto& region : regions) {
        if (region.Name.empty()) {
            if (error != nullptr) {
                *error = "guest memory region has no name";
            }
            return false;
        }
        if (!RangeFits(region.BaseAddress, region.Size)) {
            if (error != nullptr) {
                *error = "guest memory region has an invalid address range";
            }
            return false;
        }
        if (region.Size > kMaximumTotalMemoryBytes - totalBytes) {
            if (error != nullptr) {
                *error = "guest memory total size exceeds supported limit";
            }
            return false;
        }
        totalBytes += region.Size;
        spans.emplace_back(region.BaseAddress, region.Size);
    }
    std::sort(spans.begin(), spans.end(),
              [](const auto& left, const auto& right) {
                  return left.first < right.first;
              });
    for (size_t index = 1U; index < spans.size(); ++index) {
        const uint64_t previousEnd =
            static_cast<uint64_t>(spans[index - 1U].first) +
            spans[index - 1U].second;
        if (previousEnd > spans[index].first) {
            if (error != nullptr) {
                *error = "guest memory regions overlap";
            }
            return false;
        }
    }
    return true;
}

} // namespace

NativeA32Memory::RawMetadataSnapshot NativeA32Memory::CaptureRawMetadata(
    bool materializeDeferred) const {
    if (materializeDeferred && !MaterializeDeferredWrites()) {
        throw std::runtime_error("cannot capture deferred guest memory");
    }
    RawMetadataSnapshot raw;
    raw.WriteGeneration = WriteGeneration();
    raw.Regions.reserve(mRegions.size());
    for (const auto& region : mRegions) {
        raw.Regions.push_back({
            region.Name,
            region.BaseAddress,
            region.Bytes.size(),
            region.Writable,
            region.Executable,
        });
    }
    return raw;
}

nlohmann::json NativeA32Memory::EncodeRawMetadata(const RawMetadataSnapshot& raw) {
    nlohmann::json regions = nlohmann::json::array();
    for (const auto& region : raw.Regions) {
        regions.push_back({
            {"name", region.Name},
            {"base_address", region.BaseAddress},
            {"size", region.Size},
            {"writable", region.Writable},
            {"executable", region.Executable},
        });
    }
    return {
        {"format", "sm3dl_native_a32_memory_meta_v1"},
        {"write_generation", raw.WriteGeneration},
        {"regions", std::move(regions)},
    };
}

nlohmann::json NativeA32Memory::CaptureMetadata() const {
    return EncodeRawMetadata(CaptureRawMetadata());
}

bool NativeA32Memory::ForEachRegionBytes(
    const std::function<bool(size_t index,
                             const NativeA32MemoryRegionInfo& info,
                             std::span<const uint8_t> bytes)>& visitor) const {
    if (!visitor || !MaterializeDeferredWrites()) {
        return false;
    }
    return ForEachRegionRawBytesWithoutMaterialize(visitor);
}

bool NativeA32Memory::ForEachRegionRawBytesWithoutMaterialize(
    const std::function<bool(size_t index,
                             const NativeA32MemoryRegionInfo& info,
                             std::span<const uint8_t> bytes)>& visitor) const {
    if (!visitor) {
        return false;
    }
    for (size_t index = 0U; index < mRegions.size(); ++index) {
        const auto& region = mRegions[index];
        const NativeA32MemoryRegionInfo info{
            region.Name,
            region.BaseAddress,
            region.Bytes.size(),
            region.Writable,
            region.Executable,
        };
        if (!visitor(index, info,
                     std::span<const uint8_t>(region.Bytes.data(),
                                              region.Bytes.size()))) {
            return false;
        }
    }
    return true;
}

bool NativeA32Memory::ValidateMetadata(
    const nlohmann::json& meta,
    std::vector<NativeA32MemoryRegionMeta>* outRegions,
    uint64_t* outWriteGeneration, std::string* error) {
    try {
        if (!meta.is_object() ||
            meta.value("format", std::string{}) !=
                "sm3dl_native_a32_memory_meta_v1" ||
            !meta.contains("write_generation") ||
            !meta.contains("regions") || !meta["regions"].is_array()) {
            SetError(error, "native A32 memory metadata format is invalid");
            return false;
        }
        uint64_t writeGeneration = 0U;
        if (!ParseUnsignedU64(meta.at("write_generation"), writeGeneration) ||
            writeGeneration == 0U) {
            SetError(error, "native A32 memory write generation is invalid");
            return false;
        }
        const auto& encodedRegions = meta.at("regions");
        if (encodedRegions.size() >= AmbiguousPage - 1U) {
            SetError(error,
                     "guest memory has too many regions for its page table");
            return false;
        }
        std::vector<NativeA32MemoryRegionMeta> parsed;
        parsed.reserve(encodedRegions.size());
        for (const auto& encoded : encodedRegions) {
            if (!encoded.is_object() ||
                !encoded.contains("name") || !encoded["name"].is_string() ||
                !encoded.contains("base_address") ||
                !encoded.contains("size") ||
                !encoded.contains("writable") ||
                !encoded["writable"].is_boolean() ||
                !encoded.contains("executable") ||
                !encoded["executable"].is_boolean()) {
                SetError(error, "native A32 memory region metadata is invalid");
                return false;
            }
            uint64_t baseAddress64 = 0U;
            uint64_t size64 = 0U;
            if (!ParseUnsignedU64(encoded.at("base_address"), baseAddress64) ||
                baseAddress64 > std::numeric_limits<uint32_t>::max() ||
                !ParseUnsignedU64(encoded.at("size"), size64) ||
                size64 > std::numeric_limits<size_t>::max()) {
                SetError(error, "native A32 memory region metadata is invalid");
                return false;
            }
            NativeA32MemoryRegionMeta region;
            region.Name = encoded.at("name").get<std::string>();
            region.BaseAddress = static_cast<uint32_t>(baseAddress64);
            region.Size = static_cast<size_t>(size64);
            region.Writable = encoded.at("writable").get<bool>();
            region.Executable = encoded.at("executable").get<bool>();
            parsed.push_back(std::move(region));
        }
        if (!ValidateRegionMetaList(parsed, AmbiguousPage - 1U, error)) {
            return false;
        }
        if (outRegions != nullptr) {
            *outRegions = std::move(parsed);
        }
        if (outWriteGeneration != nullptr) {
            *outWriteGeneration = writeGeneration;
        }
        return true;
    } catch (const std::exception& exception) {
        if (error != nullptr) {
            *error = std::string("native A32 memory metadata decode failed: ") +
                     exception.what();
        }
        return false;
    }
}

bool NativeA32Memory::PrepareInPlaceRestore(
    const std::vector<NativeA32MemoryRegionMeta>& regions,
    std::string* error) {
    if (!ValidateRegionMetaList(regions, AmbiguousPage - 1U, error)) {
        return false;
    }
    GuestMemoryBeforeTableChange();
    if (mGpuPageTrack != nullptr) {
        ++mGpuPageTrack->RegionEpoch;
        if (mGpuPageTrack->Rollback.Active) {
            mGpuPageTrack->Rollback.Aborted = true;
        }
    }
    mDeferredWrites.clear();
    mDeferredPages.clear();
    mEscapedWritePointers.clear();
    mEscapedReadPointers.clear();
    mPendingTracedPointerWrites.clear();
    mWriteTraceFingerprint = 14695981039346656037ULL;
    mFastReadMismatchCount = 0U;
    mLastFastReadMismatchAddress = 0U;
    mLastFastReadMismatchValue = 0U;
    mLastCheckedReadMismatchValue = 0U;

    bool layoutMatches = mRegions.size() == regions.size();
    for (size_t index = 0U; layoutMatches && index < regions.size(); ++index) {
        const auto& current = mRegions[index];
        const auto& target = regions[index];
        layoutMatches = current.BaseAddress == target.BaseAddress &&
                        current.Bytes.size() == target.Size &&
                        current.Writable == target.Writable &&
                        current.Executable == target.Executable;
    }
    if (layoutMatches) {
        // Fast zero-alloc in-place path: keep existing region backing stores
        // untouched on the heap so zero extra guest RAM is allocated.
        for (size_t index = 0U; index < regions.size(); ++index) {
            mRegions[index].Name = regions[index].Name;
        }
        return true;
    }

    // Fallback path: preserve immutable read-only regions whose identity
    // (base, size, executable flag) already matches so compact v4 savestates
    // that omit read-only segments keep verified .text/.rodata intact even when
    // dynamic region counts differ. Release writable regions before allocating
    // replacements so two full guest RAM copies never coexist simultaneously.
    std::vector<Region> preservedReadOnly;
    for (auto& existing : mRegions) {
        if (!existing.Writable) {
            preservedReadOnly.push_back(std::move(existing));
        }
    }
    ClearFlatRead();
    for (auto& group : mFastPageGroups) {
        group.reset();
    }
    mPageRegions.clear();
    mHotRegions = {};
    std::vector<Region>{}.swap(mRegions);

    try {
        mRegions.reserve(regions.size());
        for (const auto& target : regions) {
            Region region;
            region.Name = target.Name;
            region.BaseAddress = target.BaseAddress;
            region.Writable = target.Writable;
            region.Executable = target.Executable;
            bool reusedReadOnly = false;
            if (!target.Writable) {
                for (auto& candidate : preservedReadOnly) {
                    if (!candidate.Bytes.empty() &&
                        candidate.BaseAddress == target.BaseAddress &&
                        candidate.Bytes.size() == target.Size &&
                        candidate.Executable == target.Executable) {
                        region.Bytes = std::move(candidate.Bytes);
                        reusedReadOnly = true;
                        break;
                    }
                }
            }
            if (!reusedReadOnly) {
                region.Bytes.assign(target.Size, 0U);
            }
            mRegions.push_back(std::move(region));
        }
        return true;
    } catch (const std::exception& exception) {
        std::vector<Region>{}.swap(mRegions);
        if (error != nullptr) {
            *error = std::string("guest memory restore allocation failed: ") +
                     exception.what();
        }
        return false;
    }
}

bool NativeA32Memory::WriteInPlaceRestoreSlice(
    size_t regionIndex, size_t offset, std::span<const uint8_t> bytes,
    std::string* error) {
    if (regionIndex >= mRegions.size()) {
        SetError(error, "guest memory restore region index is out of range");
        return false;
    }
    auto& region = mRegions[regionIndex];
    if (offset > region.Bytes.size() ||
        bytes.size() > region.Bytes.size() - offset) {
        SetError(error, "guest memory restore slice exceeds region bounds");
        return false;
    }
    if (!bytes.empty()) {
        std::memcpy(region.Bytes.data() + offset, bytes.data(), bytes.size());
    }
    return true;
}

bool NativeA32Memory::ZeroInPlaceRestoreSlice(
    size_t regionIndex, size_t offset, size_t byteCount, std::string* error) {
    if (regionIndex >= mRegions.size()) {
        SetError(error, "guest memory restore region index is out of range");
        return false;
    }
    auto& region = mRegions[regionIndex];
    if (offset > region.Bytes.size() ||
        byteCount > region.Bytes.size() - offset) {
        SetError(error, "guest memory restore zero slice exceeds region bounds");
        return false;
    }
    if (byteCount != 0U) {
        std::memset(region.Bytes.data() + offset, 0, byteCount);
    }
    return true;
}

bool NativeA32Memory::FinishInPlaceRestore(uint64_t writeGeneration,
                                           std::string* error) {
    if (writeGeneration == 0U) {
        SetError(error, "native A32 memory write generation is invalid");
        return false;
    }
    if (!std::is_sorted(mRegions.begin(), mRegions.end(),
                        [](const Region& left, const Region& right) {
                            return left.BaseAddress < right.BaseAddress;
                        })) {
        std::sort(mRegions.begin(), mRegions.end(),
                  [](const Region& left, const Region& right) {
                      return left.BaseAddress < right.BaseAddress;
                  });
    }
    // Advance the certificate epoch while preserving the architectural write
    // generation via mRangeGenerationBias, matching operator=(NativeA32Memory&&).
    // RebuildPageTable() stamps every mapped page with CurrentRangeGeneration()
    // and re-arms preserved watch and write-observation page traps.
    const uint64_t nextRangeGeneration = CurrentRangeGeneration() + 1U;
    mRangeGenerationBias = nextRangeGeneration - writeGeneration;
    mRangeGeneration = nextRangeGeneration;
    mRangeVersionsValid = mRangeVersionsValid && nextRangeGeneration != 0U;
    RebuildPageTable();
    return true;
}

void NativeA32Memory::SetRangeWatch(
    std::span<const std::pair<uint32_t, uint32_t>> ranges) {
    mWatchRanges.assign(ranges.begin(), ranges.end());
    mWatchActive = !mWatchRanges.empty();
    std::vector<size_t> trapped;
    for (const auto& range : mWatchRanges) {
        if (range.second <= range.first) {
            continue;
        }
        const size_t firstPage = range.first >> PageShift;
        const size_t lastPage = static_cast<size_t>(
            (static_cast<uint64_t>(range.second) - 1U) >> PageShift);
        for (size_t page = firstPage; page <= lastPage; ++page) {
            trapped.push_back(page);
        }
    }
    std::sort(trapped.begin(), trapped.end());
    trapped.erase(std::unique(trapped.begin(), trapped.end()), trapped.end());
    // Trapping costs a page-table rebuild, so rebuild only when the trapped
    // page set changes: the same destination every frame costs nothing after
    // the first time.
    if (trapped != mTrappedPages) {
        mTrappedPages = std::move(trapped);
        RebuildPageTable();
    }
}

void NativeA32Memory::ClearRangeWatch() {
    if (mWatchRanges.empty() && mTrappedPages.empty() && !mWatchActive) {
        return;
    }
    mWatchRanges.clear();
    mWatchActive = false;
    if (!mTrappedPages.empty()) {
        mTrappedPages.clear();
        RebuildPageTable();
    }
}


void NativeA32Memory::SetWriteObserver(WriteObserver observer) {
    mWriteObserver = std::move(observer);
    if (!mWriteObserver && !mObservedWritePages.empty()) {
        mObservedWriteRanges.clear();
        mObservedWritePages.clear();
        RebuildPageTable();
    }
}

bool NativeA32Memory::HasEscapedWritePointer(uint32_t address, size_t size) const noexcept {
    return std::any_of(mEscapedWritePointers.begin(), mEscapedWritePointers.end(),
        [&](const auto& range) { return RangesOverlap(address, size, range.first, range.second); });
}

bool NativeA32Memory::ObserveWrites(uint32_t address, size_t size) {
    if (!mWriteObserver || !RangeFits(address, size) ||
        !IsMapped(address, size) || HasEscapedWritePointer(address, size)) return false;
    const auto covered = std::lower_bound(mObservedWriteRanges.begin(), mObservedWriteRanges.end(),
        address, [](const auto& range, uint32_t value) {
            return uint64_t{range.first} + range.second <= value;
        });
    if (covered != mObservedWriteRanges.end() && covered->first <= address &&
        uint64_t{covered->first} + covered->second >= uint64_t{address} + size) return true;
    AddWriteRange(mObservedWriteRanges, address, size);
    const size_t first = address >> PageShift;
    const size_t last = (uint64_t{address} + size - 1) >> PageShift;
    for (size_t page = first; page <= last; ++page) {
        const auto position = std::lower_bound(mObservedWritePages.begin(), mObservedWritePages.end(), page);
        if (position == mObservedWritePages.end() || *position != page)
            mObservedWritePages.insert(position, page);
        auto& group = mFastPageGroups[page / FastGroupPageCount];
        if (group) group[page & FastGroupPageMask].Write = nullptr;
    }
    return true;
}

void NativeA32Memory::NotifyObservedWrite(uint32_t address, size_t size) {
    DiscardDeferredWrites(address, size);
    if (!mWriteObserver || mWatchSuppressed) return;
    const auto overlap = std::lower_bound(mObservedWriteRanges.begin(), mObservedWriteRanges.end(),
        address, [](const auto& range, uint32_t value) {
            return uint64_t{range.first} + range.second <= value;
        });
    if (overlap != mObservedWriteRanges.end() && overlap->first < uint64_t{address} + size)
        mWriteObserver(address, size);
}

void NativeA32Memory::PreserveAccessObserversFrom(const NativeA32Memory& memory) {
    mWriteObserver = memory.mWriteObserver;
    mObservedWriteRanges = memory.mObservedWriteRanges;
    mObservedWritePages = memory.mObservedWritePages;
    mWatchRanges = memory.mWatchRanges;
    mTrappedPages = memory.mTrappedPages;
    mWatchCounters = memory.mWatchCounters;
    mWatchActive = memory.mWatchActive;
    // Escaped pointers referred to the replaced allocation, not this image.
    RebuildPageTable();
}

void NativeA32Memory::ReleaseDeferredPageTraps() const {
    if (!mDeferredWrites.empty()) return;
    for (const size_t page : mDeferredPages) {
        auto& group = mFastPageGroups[page / FastGroupPageCount];
        if (!group || std::binary_search(mTrappedPages.begin(), mTrappedPages.end(), page))
            continue;
        const uint32_t address = static_cast<uint32_t>(page << PageShift);
        const auto* region = FindRegion(address, PageSize);
        if (!region) continue;
        auto& entry = group[page & FastGroupPageMask];
        auto* bytes = region->Bytes.data() + (address - region->BaseAddress);
        AssignFastPointers(page, entry, bytes, region->Writable);
    }
    mDeferredPages.clear();
}

void NativeA32Memory::DiscardDeferredWrites(uint32_t address, size_t size) const {
    if (mDeferredWrites.empty() || size == 0U) return;
    const uint64_t end = uint64_t{address} + size;
    // As in ResolveDeferredRead: a range that touches no page of
    // mDeferredPages overlaps no deferred write, so nothing changes (and
    // the page traps stay, because the list is not empty).
    {
        const size_t firstPage = address >> PageShift;
        const size_t lastPage = static_cast<size_t>((end - 1U) >> PageShift);
        const auto at = std::lower_bound(mDeferredPages.begin(), mDeferredPages.end(), firstPage);
        if (at == mDeferredPages.end() || *at > lastPage) return;
    }
    // mDeferredWrites is sorted by Address and pairwise non-overlapping.
    auto it = std::lower_bound(mDeferredWrites.begin(), mDeferredWrites.end(), address,
        [](const DeferredWrite& write, uint32_t target) {
            return uint64_t{write.Address} + write.Size <= target;
        });
    if (it == mDeferredWrites.end() || it->Address >= end) return;
    GuestMemoryBeforeTableChange();
    size_t index = static_cast<size_t>(it - mDeferredWrites.begin());
    while (index < mDeferredWrites.size()) {
        auto& write = mDeferredWrites[index];
        if (write.Address >= end) break;
        const uint64_t writeEnd = uint64_t{write.Address} + write.Size;
        if (write.Address < address && writeEnd > end) {
            DeferredWrite right{static_cast<uint32_t>(end),
                                static_cast<size_t>(writeEnd - end),
                                write.Reader, write.BatchReader};
            write.Size = address - write.Address;
            mDeferredWrites.insert(mDeferredWrites.begin() + index + 1, std::move(right));
            break;
        } else if (write.Address < address) {
            write.Size = address - write.Address;
            ++index;
        } else if (writeEnd > end) {
            write.Address = static_cast<uint32_t>(end);
            write.Size = static_cast<size_t>(writeEnd - end);
            break;
        } else {
            mDeferredWrites.erase(mDeferredWrites.begin() + index);
        }
    }
    ReleaseDeferredPageTraps();
}

bool NativeA32Memory::DeferWrites(
    std::span<const std::pair<uint32_t, size_t>> ranges, DeferredRead reader) {
    if (!reader) return false;
    return DeferWritesInternal(
        ranges, std::make_shared<const DeferredRead>(std::move(reader)), nullptr);
}

bool NativeA32Memory::DeferWritesBatch(
    std::span<const std::pair<uint32_t, size_t>> ranges, DeferredBatchRead reader) {
    if (!reader) return false;
    return DeferWritesInternal(
        ranges, nullptr, std::make_shared<const DeferredBatchRead>(std::move(reader)));
}

bool NativeA32Memory::DeferWritesInternal(
    std::span<const std::pair<uint32_t, size_t>> ranges,
    std::shared_ptr<const DeferredRead> owner,
    std::shared_ptr<const DeferredBatchRead> batchOwner) {
    if ((!owner && !batchOwner) || ranges.empty() || mTraceWriteFingerprint) return false;
    GuestMemoryBeforeTableChange();
    for (const auto& [address, size] : ranges) {
        if (!RangeFits(address, size) || !IsWritable(address, size) ||
            HasEscapedWritePointer(address, size) ||
            std::any_of(mEscapedReadPointers.begin(), mEscapedReadPointers.end(),
                [&](const auto& escaped) {
                    return RangesOverlap(address, size, escaped.first, escaped.second);
                })) return false;
    }
    // Sort and coalesce incoming ranges so we merge with sorted mDeferredWrites
    // in one O(N + M) pass instead of N separate erase/shift loops.
    std::vector<std::pair<uint32_t, size_t>> incoming(ranges.begin(), ranges.end());
    bool incomingSorted = true;
    for (size_t i = 1U; i < incoming.size(); ++i) {
        if (incoming[i].first < uint64_t{incoming[i - 1U].first} + incoming[i - 1U].second) {
            incomingSorted = false;
            break;
        }
    }
    if (!incomingSorted) {
        std::sort(incoming.begin(), incoming.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
        size_t out = 0U;
        for (const auto& r : incoming) {
            if (out > 0U) {
                auto& prev = incoming[out - 1U];
                const uint64_t prevEnd = uint64_t{prev.first} + prev.second;
                const uint64_t curEnd = uint64_t{r.first} + r.second;
                if (r.first <= prevEnd) {
                    if (curEnd > prevEnd) {
                        prev.second = static_cast<size_t>(curEnd - prev.first);
                    }
                    continue;
                }
            }
            incoming[out++] = r;
        }
        incoming.resize(out);
    }

    // Build merged sorted non-overlapping mDeferredWrites in a single pass.
    std::vector<DeferredWrite> merged;
    merged.reserve(mDeferredWrites.size() + incoming.size() + 2U);
    size_t incIdx = 0U;
    size_t oldIdx = 0U;
    while (oldIdx < mDeferredWrites.size() || incIdx < incoming.size()) {
        if (incIdx >= incoming.size()) {
            merged.push_back(std::move(mDeferredWrites[oldIdx++]));
            continue;
        }
        if (oldIdx >= mDeferredWrites.size()) {
            const auto& r = incoming[incIdx++];
            merged.push_back({r.first, r.second, owner, batchOwner});
            continue;
        }
        auto& oldW = mDeferredWrites[oldIdx];
        const uint64_t oldLow = oldW.Address;
        const uint64_t oldHigh = oldLow + oldW.Size;
        const uint64_t newLow = incoming[incIdx].first;
        const uint64_t newHigh = newLow + incoming[incIdx].second;
        if (oldHigh <= newLow) {
            merged.push_back(std::move(oldW));
            ++oldIdx;
        } else if (newHigh <= oldLow) {
            merged.push_back({incoming[incIdx].first, incoming[incIdx].second, owner, batchOwner});
            ++incIdx;
        } else {
            // Overlap: emit any prefix of oldW strictly before newLow, emit
            // incoming[incIdx] once all overlapping parts before it are cut,
            // and trim or discard oldW.
            if (oldLow < newLow) {
                merged.push_back({static_cast<uint32_t>(oldLow),
                                  static_cast<size_t>(newLow - oldLow),
                                  oldW.Reader, oldW.BatchReader});
            }
            if (oldHigh > newHigh) {
                // oldW extends past newHigh: emit new range now, trim oldW to suffix.
                merged.push_back({incoming[incIdx].first, incoming[incIdx].second, owner, batchOwner});
                oldW.Address = static_cast<uint32_t>(newHigh);
                oldW.Size = static_cast<size_t>(oldHigh - newHigh);
                ++incIdx;
            } else {
                // oldW is completely covered through oldHigh; keep incIdx to
                // also cut any subsequent oldW overlapping [oldHigh, newHigh).
                ++oldIdx;
            }
        }
    }
    mDeferredWrites = std::move(merged);

    // Batch-update mDeferredPages and page traps in one pass, bumping
    // mRangeGeneration once for the entire atomic device-write batch.
    bool addedAnyPage = false;
    ++mRangeGeneration;
    const uint64_t batchGen = CurrentRangeGeneration();
    for (const auto& [address, size] : incoming) {
        const size_t firstPage = address >> PageShift;
        const size_t lastPage = (uint64_t{address} + size - 1U) >> PageShift;
        auto it = std::lower_bound(mDeferredPages.begin(), mDeferredPages.end(), firstPage);
        for (size_t page = firstPage; page <= lastPage; ++page) {
            while (it != mDeferredPages.end() && *it < page) ++it;
            if (it == mDeferredPages.end() || *it != page) {
                mDeferredPages.push_back(page);
                addedAnyPage = true;
                it = mDeferredPages.end();
            }
            auto& group = mFastPageGroups[page / FastGroupPageCount];
            if (group) {
                auto& entry = group[page & FastGroupPageMask];
                if (entry.Read != nullptr || entry.Write != nullptr || entry.Bytes != nullptr) {
                    entry.Read = nullptr;
                    SetFlatRead(page, nullptr);
                    entry.Write = nullptr;
                    entry.Bytes = nullptr;
                }
            }
        }
        MarkRangeWritten(address, size, batchGen);
    }
    if (addedAnyPage) {
        std::sort(mDeferredPages.begin(), mDeferredPages.end());
        mDeferredPages.erase(std::unique(mDeferredPages.begin(), mDeferredPages.end()),
                             mDeferredPages.end());
    }
    return true;
}

namespace {
std::atomic<uint64_t> gDeferredReadResolves{0U};
} // namespace

uint64_t NativeA32DeferredReadResolves() noexcept {
    return gDeferredReadResolves.load(std::memory_order_relaxed);
}

bool NativeA32Memory::ResolveDeferredRead(uint32_t address, size_t size) const {
    if (mDeferredWrites.empty() || size == 0U) return true;
    const uint64_t end = uint64_t{address} + size;
    // Every deferred write lies inside the pages of mDeferredPages (sorted;
    // DeferWrites adds a range's pages, a discard only shrinks or splits
    // ranges, and the pages are cleared only when no write is left). A
    // read that touches none of those pages overlaps no deferred write.
    {
        const size_t firstPage = address >> PageShift;
        const size_t lastPage = static_cast<size_t>((end - 1U) >> PageShift);
        const auto at = std::lower_bound(mDeferredPages.begin(), mDeferredPages.end(), firstPage);
        if (at == mDeferredPages.end() || *at > lastPage) return true;
    }
    try {
        for (;;) {
            const auto found = std::lower_bound(
                mDeferredWrites.begin(), mDeferredWrites.end(), address,
                [](const DeferredWrite& write, uint32_t target) {
                    return uint64_t{write.Address} + write.Size <= target;
                });
            if (found == mDeferredWrites.end() || found->Address >= end) return true;
            if (found->BatchReader != nullptr) {
                const auto batchReader = found->BatchReader;
                std::vector<std::pair<uint32_t, std::span<uint8_t>>> batchSpans;
                batchSpans.reserve(mDeferredWrites.size());
                for (const auto& entry : mDeferredWrites) {
                    if (entry.BatchReader != batchReader) continue;
                    auto* region = const_cast<NativeA32Memory*>(this)->FindRegion(
                        entry.Address, entry.Size);
                    if (!region) return false;
                    batchSpans.emplace_back(
                        entry.Address,
                        std::span<uint8_t>(
                            region->Bytes.data() + (entry.Address - region->BaseAddress),
                            entry.Size));
                }
                gDeferredReadResolves.fetch_add(1U, std::memory_order_relaxed);
                for (const auto& [spanAddr, spanBytes] : batchSpans) {
                    RecordRollbackRangeBeforeWrite(spanAddr, spanBytes.size());
                }
                if (!(*batchReader)(batchSpans)) return false;
                GuestMemoryBeforeTableChange();
                std::erase_if(mDeferredWrites, [&](const DeferredWrite& entry) {
                    return entry.BatchReader == batchReader;
                });
                ReleaseDeferredPageTraps();
                continue;
            }
            const uint32_t low = std::max(address, found->Address);
            const size_t count = static_cast<size_t>(
                std::min(end, uint64_t{found->Address} + found->Size) - low);
            const auto reader = found->Reader;
            gDeferredReadResolves.fetch_add(1U, std::memory_order_relaxed);
            auto* region = const_cast<NativeA32Memory*>(this)->FindRegion(low, count);
            if (region != nullptr) {
                RecordRollbackRangeBeforeWrite(low, count);
            }
            if (!region || !(*reader)(low, std::span<uint8_t>(
                    region->Bytes.data() + (low - region->BaseAddress), count)))
                return false;
            DiscardDeferredWrites(low, count);
        }
    } catch (...) {
        // The typed AOT bus is noexcept: fail the memory access, never expose
        // stale bytes or let a renderer exception cross the title ABI.
        return false;
    }
}

bool NativeA32Memory::MaterializeDeferredWrites() const {
    while (!mDeferredWrites.empty()) {
        const auto address = mDeferredWrites.front().Address;
        const auto size = mDeferredWrites.front().Size;
        if (!ResolveDeferredRead(address, size)) return false;
    }
    return true;
}

std::span<const uint8_t> NativeA32Memory::SynchronousReadView(
    uint32_t address, size_t size) const {
    const auto* region = FindRegionFast(mRegions, mHotRegions, mPageRegions, address, size,
                                        PageShift, AmbiguousPage);
    if (region == nullptr ||
        (!mDeferredWrites.empty() && !ResolveDeferredRead(address, size))) {
        return {};
    }
    return {region->Bytes.data() + (address - region->BaseAddress), size};
}

std::span<uint8_t> NativeA32Memory::SynchronousWriteView(
    uint32_t address, size_t size) {
    if (size == 0U || mTraceWriteFingerprint) {
        return {};
    }
    auto* region = const_cast<Region*>(FindRegionFast(
        mRegions, mHotRegions, mPageRegions, address, size, PageShift, AmbiguousPage));
    if (region == nullptr || !region->Writable || Watches(address, size) ||
        (!mDeferredWrites.empty() && !ResolveDeferredRead(address, size))) {
        return {};
    }
    RecordRollbackRangeBeforeWrite(address, size);
    return {region->Bytes.data() + (address - region->BaseAddress), size};
}

void NativeA32Memory::CommitSynchronousWrite(uint32_t address, size_t size) {
    if (size == 0U) {
        return;
    }
    ++mRangeGeneration;
    MarkRangeWritten(address, size, CurrentRangeGeneration());
    NotifyObservedWrite(address, size);
}

bool NativeA32Memory::ReadBytes(uint32_t address,
                                std::span<uint8_t> bytes) const {
    if (bytes.empty()) {
        return true;
    }
    const auto* region = FindRegionFast(mRegions, mHotRegions, mPageRegions, address,
                                        bytes.size(), PageShift, AmbiguousPage);
    if (region == nullptr) {
        return false;
    }
    if (!mDeferredWrites.empty() && !ResolveDeferredRead(address, bytes.size())) {
        return false;
    }
    const size_t offset = static_cast<size_t>(address - region->BaseAddress);
    std::copy_n(region->Bytes.begin() + static_cast<std::ptrdiff_t>(offset),
                bytes.size(), bytes.begin());
    if (!mWatchSuppressed && Watches(address, bytes.size())) [[unlikely]] {
        ++mWatchCounters.ByteReads;
    }
    return true;
}

const uint8_t* NativeA32Memory::GetReadPointer(uint32_t address,
                                               size_t size) const {
    const auto* region = FindRegionFast(mRegions, mHotRegions, mPageRegions, address, size,
                                        PageShift, AmbiguousPage);
    if (region == nullptr) {
        return nullptr;
    }
    if (!mDeferredWrites.empty() && !ResolveDeferredRead(address, size)) {
        return nullptr;
    }
    GuestMemoryBeforeTableChange();
    AddWriteRange(mEscapedReadPointers, address, size);
    if (!mWatchSuppressed && Watches(address, size)) [[unlikely]] {
        // Handing out a live pointer ends observability for this range: every
        // later read through it happens outside any hook we own.
        ++mWatchCounters.PointerReads;
    }
    return region->Bytes.data() +
           static_cast<size_t>(address - region->BaseAddress);
}

uint8_t* NativeA32Memory::GetWritePointer(uint32_t address, size_t size) {
    auto* region = const_cast<Region*>(FindRegionFast(
        mRegions, mHotRegions, mPageRegions, address, size, PageShift, AmbiguousPage));
    if (region == nullptr || !region->Writable) {
        return nullptr;
    }
    if (!mDeferredWrites.empty() && !ResolveDeferredRead(address, size)) {
        return nullptr;
    }
    if (!mWatchSuppressed && Watches(address, size)) [[unlikely]] {
        ++mWatchCounters.PointerWrites;
    }
    uint8_t* destination = region->Bytes.data() +
                           static_cast<size_t>(address - region->BaseAddress);
    if (mTraceWriteFingerprint) {
        mPendingTracedPointerWrites.emplace_back(address, size);
    }
    GuestMemoryBeforeTableChange();
    AbortRollbackCheckpoint();
    AddWriteRange(mEscapedWritePointers, address, size);
    NotifyObservedWrite(address, size);
    ++mRangeGeneration;
    MarkRangeWritten(address, size, CurrentRangeGeneration());
    return destination;
}

std::optional<uint32_t>
NativeA32Memory::GetGuestAddress(const void* pointer,
                                 size_t size) const noexcept {
    if (pointer == nullptr || size == 0U) {
        return std::nullopt;
    }
    const uintptr_t candidate = reinterpret_cast<uintptr_t>(pointer);
    for (const auto& region : mRegions) {
        const uintptr_t base =
            reinterpret_cast<uintptr_t>(region.Bytes.data());
        if (candidate < base) {
            continue;
        }
        const uintptr_t rawOffset = candidate - base;
        if (rawOffset > region.Bytes.size()) {
            continue;
        }
        const size_t offset = static_cast<size_t>(rawOffset);
        if (size > region.Bytes.size() - offset) {
            continue;
        }
        const uint64_t guestAddress =
            static_cast<uint64_t>(region.BaseAddress) + offset;
        if (guestAddress <= std::numeric_limits<uint32_t>::max()) {
            return static_cast<uint32_t>(guestAddress);
        }
    }
    return std::nullopt;
}

bool NativeA32Memory::WriteBytes(uint32_t address,
                                 std::span<const uint8_t> bytes) {
    if (bytes.empty()) {
        return true;
    }
    auto* region = const_cast<Region*>(FindRegionFast(
        mRegions, mHotRegions, mPageRegions, address, bytes.size(), PageShift,
        AmbiguousPage));
    if (region == nullptr || !region->Writable) {
        return false;
    }
    RecordRollbackRangeBeforeWrite(address, bytes.size());
    const size_t offset = static_cast<size_t>(address - region->BaseAddress);
    std::copy(bytes.begin(), bytes.end(),
              region->Bytes.begin() + static_cast<std::ptrdiff_t>(offset));
    if (Watches(address, bytes.size())) [[unlikely]] {
        // Counted apart from typed writes. The renderer suppresses itself
        // around its own materialization of these bytes: that traffic lands in
        // SuppressedByteWrites, which doubles as the control that the trap is
        // live in a run where no guest or service touched the range.
        if (mWatchSuppressed) {
            ++mWatchCounters.SuppressedByteWrites;
        } else {
            ++mWatchCounters.ByteWrites;
        }
    }
    if (mTraceWriteFingerprint) [[unlikely]] {
        RecordTracedWrite(address, bytes);
    }
    ++mRangeGeneration;
    MarkRangeWritten(address, bytes.size(), CurrentRangeGeneration());
    NotifyObservedWrite(address, bytes.size());
    return true;
}

bool NativeA32Memory::RestampUnchangedBytes(uint32_t address, size_t size) {
    if (size == 0U) {
        return true;
    }
    const auto* region = FindRegionFast(mRegions, mHotRegions, mPageRegions, address, size,
                                        PageShift, AmbiguousPage);
    if (region == nullptr || !region->Writable || mTraceWriteFingerprint ||
        Watches(address, size)) {
        return false;
    }
    ++mRangeGeneration;
    MarkRangeWritten(address, size, CurrentRangeGeneration());
    NotifyObservedWrite(address, size);
    return true;
}

bool NativeA32Memory::WriteHostBytes(
    uint32_t address, std::span<const uint8_t> bytes) {
    if (bytes.empty()) {
        return true;
    }
    auto* region = const_cast<Region*>(FindRegionFast(
        mRegions, mHotRegions, mPageRegions, address, bytes.size(), PageShift,
        AmbiguousPage));
    if (region == nullptr) {
        return false;
    }
    RecordRollbackRangeBeforeWrite(address, bytes.size());
    const size_t offset = static_cast<size_t>(address - region->BaseAddress);
    std::copy(bytes.begin(), bytes.end(),
              region->Bytes.begin() + static_cast<std::ptrdiff_t>(offset));
    if (mTraceWriteFingerprint) [[unlikely]] {
        RecordTracedWrite(address, bytes);
    }
    ++mRangeGeneration;
    MarkRangeWritten(address, bytes.size(), CurrentRangeGeneration());
    if (!mWatchSuppressed && Watches(address, bytes.size())) [[unlikely]] {
        ++mWatchCounters.HostByteWrites;
    }
    NotifyObservedWrite(address, bytes.size());
    return true;
}

bool NativeA32Memory::Fill(uint32_t address, size_t size, uint8_t value) {
    if (size == 0) {
        return true;
    }
    auto* region = const_cast<Region*>(FindRegionFast(
        mRegions, mHotRegions, mPageRegions, address, size, PageShift, AmbiguousPage));
    if (region == nullptr || !region->Writable) {
        return false;
    }
    RecordRollbackRangeBeforeWrite(address, size);
    const size_t offset = static_cast<size_t>(address - region->BaseAddress);
    std::memset(region->Bytes.data() + offset, value, size);
    if (mTraceWriteFingerprint) [[unlikely]] {
        RecordTracedWrite(
            address,
            std::span<const uint8_t>(region->Bytes.data() + offset, size));
    }
    ++mRangeGeneration;
    MarkRangeWritten(address, size, CurrentRangeGeneration());
    if (!mWatchSuppressed && Watches(address, size)) [[unlikely]] {
        ++mWatchCounters.Fills;
    }
    NotifyObservedWrite(address, size);
    return true;
}

bool NativeA32Memory::CopyGuestBytes(uint32_t dst, uint32_t src, size_t size,
                                     bool allowOverlap,
                                     uint32_t* faultAddress) {
    static_assert(offsetof(FastPage, Read) == 0U);
    static_assert(offsetof(FastPage, Write) == 8U);
    static_assert(offsetof(FastPage, WriteGeneration) == 16U);
    static_assert(offsetof(FastPage, Bytes) == 24U);
    static_assert(sizeof(void*) != 8U ||
                  (offsetof(NativeA32Memory, mFastPageGroups) -
                   offsetof(NativeA32Memory, mRangeGeneration)) == 32U);
    static_assert(sizeof(void*) != 8U ||
                  (offsetof(NativeA32Memory, mFastPageGroups) -
                   offsetof(NativeA32Memory, mRangeGenerationBias)) == 24U);
    static_assert(sizeof(void*) != 8U ||
                  (offsetof(NativeA32Memory, mFastPageGroups) -
                   offsetof(NativeA32Memory, mRangeVersionsValid)) == 16U);
    static_assert(sizeof(void*) != 8U ||
                  (offsetof(NativeA32Memory, mFastPageGroups) -
                   offsetof(NativeA32Memory, mFlatRead)) == 8U);
    if (size == 0U) {
        return true;
    }
    // Single-page fast path: both spans lie inside one directly-addressable
    // 4 KiB page that is not watched, deferred, write-traced, or observed.
    const FastPage* srcPage = FastPageFor(src, size);
    FastPage* dstPage = const_cast<FastPage*>(FastPageFor(dst, size));
    if (!mTraceWriteFingerprint && srcPage != nullptr && srcPage->Read != nullptr &&
        dstPage != nullptr && dstPage->Write != nullptr) [[likely]] {
        const uint8_t* const s = srcPage->Read + (src & PageMask);
        uint8_t* const d = dstPage->Write + (dst & PageMask);
        if (allowOverlap) {
            std::memmove(d, s, size);
        } else {
            std::memcpy(d, s, size);
        }
        dstPage->WriteGeneration = ++mRangeGeneration;
        if (dstPage->WriteGeneration == 0U) [[unlikely]] {
            mRangeVersionsValid = false;
        }
        return true;
    }

    if (uint64_t{src} + size > (uint64_t{1} << 32U)) {
        if (faultAddress != nullptr) *faultAddress = src;
        return false;
    }
    if (uint64_t{dst} + size > (uint64_t{1} << 32U)) {
        if (faultAddress != nullptr) *faultAddress = dst;
        return false;
    }

    // Multi-page single-region fast path (covers large bulk transfers at full
    // host memcpy/memmove bandwidth with a single dirty-page range stamp).
    const Region* srcRegion = FindRegionFast(
        mRegions, mHotRegions, mPageRegions, src, size, PageShift, AmbiguousPage);
    auto* dstRegion = const_cast<Region*>(FindRegionFast(
        mRegions, mHotRegions, mPageRegions, dst, size, PageShift, AmbiguousPage));
    if (srcRegion != nullptr && dstRegion != nullptr && dstRegion->Writable) [[likely]] {
        if (!mDeferredWrites.empty() && !ResolveDeferredRead(src, size)) {
            if (faultAddress != nullptr) *faultAddress = src;
            return false;
        }
        RecordRollbackRangeBeforeWrite(dst, size);
        const uint8_t* const s =
            srcRegion->Bytes.data() + static_cast<size_t>(src - srcRegion->BaseAddress);
        uint8_t* const d =
            dstRegion->Bytes.data() + static_cast<size_t>(dst - dstRegion->BaseAddress);
        std::memmove(d, s, size);
        if (!mWatchSuppressed && Watches(src, size)) [[unlikely]] {
            ++mWatchCounters.ByteReads;
        }
        if (Watches(dst, size)) [[unlikely]] {
            if (mWatchSuppressed) {
                ++mWatchCounters.SuppressedByteWrites;
            } else {
                ++mWatchCounters.ByteWrites;
            }
        }
        if (mTraceWriteFingerprint) [[unlikely]] {
            RecordTracedWrite(dst, std::span<const uint8_t>(d, size));
        }
        ++mRangeGeneration;
        MarkRangeWritten(dst, size, CurrentRangeGeneration());
        NotifyObservedWrite(dst, size);
        return true;
    }

    // Rare cross-region or fault-reporting fallback.
    if (allowOverlap) {
        std::vector<uint8_t> tmp(size);
        for (size_t i = 0U; i < size; ++i) {
            if (!ReadFast<uint8_t>(src + static_cast<uint32_t>(i), &tmp[i], faultAddress)) {
                return false;
            }
        }
        for (size_t i = 0U; i < size; ++i) {
            if (!WriteFast<uint8_t>(dst + static_cast<uint32_t>(i), tmp[i], faultAddress)) {
                return false;
            }
        }
        return true;
    }
    for (size_t i = 0U; i < size; ++i) {
        uint8_t b = 0U;
        if (!ReadFast<uint8_t>(src + static_cast<uint32_t>(i), &b, faultAddress)) {
            return false;
        }
        if (!WriteFast<uint8_t>(dst + static_cast<uint32_t>(i), b, faultAddress)) {
            return false;
        }
    }
    return true;
}

bool NativeA32Memory::FillGuestBytes(uint32_t dst, size_t size, uint8_t value,
                                     uint32_t* faultAddress) {
    if (size == 0U) {
        return true;
    }
    FastPage* dstPage = const_cast<FastPage*>(FastPageFor(dst, size));
    if (!mTraceWriteFingerprint && dstPage != nullptr && dstPage->Write != nullptr) [[likely]] {
        std::memset(dstPage->Write + (dst & PageMask), value, size);
        dstPage->WriteGeneration = ++mRangeGeneration;
        if (dstPage->WriteGeneration == 0U) [[unlikely]] {
            mRangeVersionsValid = false;
        }
        return true;
    }
    if (uint64_t{dst} + size > (uint64_t{1} << 32U)) {
        if (faultAddress != nullptr) *faultAddress = dst;
        return false;
    }
    if (Fill(dst, size, value)) [[likely]] {
        return true;
    }
    for (size_t i = 0U; i < size; ++i) {
        if (!WriteFast<uint8_t>(dst + static_cast<uint32_t>(i), value, faultAddress)) {
            return false;
        }
    }
    return true;
}

bool NativeA32Memory::StrlenGuest(uint32_t src, uint32_t* outLen,
                                  uint32_t* faultAddress) const {
    uint32_t len = 0U;
    uint32_t cur = src;
    for (;;) {
        const FastPage* page = FastPageFor(cur, 1U);
        if (page != nullptr && page->Bytes != nullptr) [[likely]] {
            const size_t offset = cur & PageMask;
            const size_t avail = PageSize - offset;
            const uint8_t* const base = page->Bytes + offset;
            if (const void* nul = std::memchr(base, 0, avail)) {
                len += static_cast<uint32_t>(static_cast<const uint8_t*>(nul) - base);
                if (outLen != nullptr) *outLen = len;
                return true;
            }
            const uint32_t step = static_cast<uint32_t>(avail);
            if (cur > std::numeric_limits<uint32_t>::max() - step) {
                if (faultAddress != nullptr) *faultAddress = 0U;
                return false;
            }
            len += step;
            cur += step;
        } else {
            uint8_t b = 0U;
            if (!ReadFast<uint8_t>(cur, &b, faultAddress)) {
                return false;
            }
            if (b == 0U) {
                if (outLen != nullptr) *outLen = len;
                return true;
            }
            if (cur == std::numeric_limits<uint32_t>::max()) {
                if (faultAddress != nullptr) *faultAddress = 0U;
                return false;
            }
            ++len;
            ++cur;
        }
    }
}

bool NativeA32Memory::StrcmpGuest(uint32_t a, uint32_t b, int32_t* outCmp,
                                  uint32_t* faultAddress) const {
    uint32_t curA = a;
    uint32_t curB = b;
    for (;;) {
        const FastPage* pageA = FastPageFor(curA, 1U);
        const FastPage* pageB = FastPageFor(curB, 1U);
        if (pageA != nullptr && pageA->Bytes != nullptr &&
            pageB != nullptr && pageB->Bytes != nullptr) [[likely]] {
            const size_t offA = curA & PageMask;
            const size_t offB = curB & PageMask;
            const size_t avail = std::min(PageSize - offA, PageSize - offB);
            const uint8_t* const pa = pageA->Bytes + offA;
            const uint8_t* const pb = pageB->Bytes + offB;
            for (size_t i = 0U; i < avail; ++i) {
                const uint8_t ca = pa[i];
                const uint8_t cb = pb[i];
                if (ca != cb || ca == 0U) {
                    if (outCmp != nullptr) {
                        *outCmp = static_cast<int32_t>(ca) - static_cast<int32_t>(cb);
                    }
                    return true;
                }
            }
            const uint32_t step = static_cast<uint32_t>(avail);
            if (curA > std::numeric_limits<uint32_t>::max() - step ||
                curB > std::numeric_limits<uint32_t>::max() - step) {
                if (faultAddress != nullptr) *faultAddress = 0U;
                return false;
            }
            curA += step;
            curB += step;
        } else {
            uint8_t ca = 0U;
            uint8_t cb = 0U;
            if (!ReadFast<uint8_t>(curA, &ca, faultAddress) ||
                !ReadFast<uint8_t>(curB, &cb, faultAddress)) {
                return false;
            }
            if (ca != cb || ca == 0U) {
                if (outCmp != nullptr) {
                    *outCmp = static_cast<int32_t>(ca) - static_cast<int32_t>(cb);
                }
                return true;
            }
            if (curA == std::numeric_limits<uint32_t>::max() ||
                curB == std::numeric_limits<uint32_t>::max()) {
                if (faultAddress != nullptr) *faultAddress = 0U;
                return false;
            }
            ++curA;
            ++curB;
        }
    }
}

bool NativeA32Memory::StreqGuest(uint32_t a, uint32_t b, uint32_t* outEq,
                                 uint32_t* faultAddress) const {
    int32_t cmp = 0;
    if (!StrcmpGuest(a, b, &cmp, faultAddress)) {
        return false;
    }
    if (outEq != nullptr) {
        *outEq = (cmp == 0) ? 1U : 0U;
    }
    return true;
}

bool NativeA32Memory::ReadSized(uint32_t address, uint8_t size,
                                uint64_t* value,
                                uint32_t* faultAddress) const {
    if (value == nullptr || !IsSupportedSize(size)) {
        if (faultAddress != nullptr) {
            *faultAddress = address;
        }
        return false;
    }
    const auto* region = FindRegionFast(mRegions, mHotRegions, mPageRegions, address, size,
                                        PageShift, AmbiguousPage);
    if (region == nullptr) {
        if (faultAddress != nullptr) {
            *faultAddress = address;
        }
        return false;
    }
    if (!mDeferredWrites.empty() && !ResolveDeferredRead(address, size)) {
        if (faultAddress) *faultAddress = address;
        return false;
    }
    const size_t offset = static_cast<size_t>(address - region->BaseAddress);
    uint64_t decoded = 0;
    for (uint8_t index = 0; index < size; ++index) {
        decoded |= static_cast<uint64_t>(region->Bytes[offset + index])
                   << (index * 8U);
    }
    *value = decoded;
    if (Watches(address, size)) [[unlikely]] {
        NoteWatchedRead(address, size);
    }
    return true;
}

bool NativeA32Memory::WriteSized(uint32_t address, uint8_t size,
                                 uint64_t value, uint32_t* faultAddress) {
    if (!IsSupportedSize(size)) {
        if (faultAddress != nullptr) {
            *faultAddress = address;
        }
        return false;
    }
    auto* region = const_cast<Region*>(FindRegionFast(
        mRegions, mHotRegions, mPageRegions, address, size, PageShift, AmbiguousPage));
    if (region == nullptr || !region->Writable) {
        if (faultAddress != nullptr) {
            *faultAddress = address;
        }
        return false;
    }
    RecordRollbackRangeBeforeWrite(address, size);
    const size_t offset = static_cast<size_t>(address - region->BaseAddress);
    switch (size) {
    case 1: std::memcpy(region->Bytes.data() + offset, &value, 1); break;
    case 2: std::memcpy(region->Bytes.data() + offset, &value, 2); break;
    case 4: std::memcpy(region->Bytes.data() + offset, &value, 4); break;
    case 8: std::memcpy(region->Bytes.data() + offset, &value, 8); break;
    }
    if (mTraceWriteFingerprint) [[unlikely]] {
        RecordTracedWrite(
            address,
            std::span<const uint8_t>(region->Bytes.data() + offset, size));
    }
    ++mRangeGeneration;
    MarkRangeWritten(address, size, CurrentRangeGeneration());
    if (Watches(address, size)) [[unlikely]] {
        NoteWatchedWrite(address, size);
    }
    NotifyObservedWrite(address, size);
    return true;
}

bool NativeA32Memory::Read8(uint32_t address, uint8_t* value) {
    return ReadFast(address, value);
}

bool NativeA32Memory::Read16(uint32_t address, uint16_t* value) {
    return ReadFast(address, value);
}

bool NativeA32Memory::Read32(uint32_t address, uint32_t* value) {
    return ReadFast(address, value);
}

bool NativeA32Memory::Read64(uint32_t address, uint64_t* value,
                             uint32_t* faultAddress) {
    return ReadFast(address, value, faultAddress);
}

bool NativeA32Memory::Write8(uint32_t address, uint8_t value) {
    return WriteFast(address, value);
}

bool NativeA32Memory::Write16(uint32_t address, uint16_t value) {
    return WriteFast(address, value);
}

bool NativeA32Memory::Write32(uint32_t address, uint32_t value) {
    return WriteFast(address, value);
}

bool NativeA32Memory::Write64(uint32_t address, uint64_t value,
                             uint32_t* faultAddress) {
    return WriteFast(address, value, faultAddress);
}

uint64_t NativeA32Memory::ExclusiveTokenForAddress(uint32_t address) const noexcept {
    if (mRangeVersionsValid) {
        const FastPage* pages =
            mFastPageGroups[size_t{address} >> FastGroupShift].get();
        if (pages != nullptr) {
            const uint64_t wg =
                pages[(size_t{address} >> PageShift) & FastGroupPageMask]
                    .WriteGeneration;
            if (wg != 0U) {
                return wg - mRangeGenerationBias;
            }
        }
    }
    return WriteGeneration();
}

bool NativeA32Memory::LoadExclusive(uint32_t address, uint8_t size,
                                    uint64_t* value, uint64_t* token,
                                    uint32_t* faultAddress) {
    if (token == nullptr || !ReadSized(address, size, value, faultAddress)) {
        return false;
    }
    *token = ExclusiveTokenForAddress(address);
    return true;
}

sm3dl::recomp::a32::ExclusiveStoreResult NativeA32Memory::StoreExclusive(
    uint32_t address, uint8_t size, uint64_t value, uint64_t token,
    uint32_t* faultAddress) {
    if (token != ExclusiveTokenForAddress(address)) {
        return sm3dl::recomp::a32::ExclusiveStoreResult::ReservationLost;
    }
    if (!WriteSized(address, size, value, faultAddress)) {
        return sm3dl::recomp::a32::ExclusiveStoreResult::MemoryFault;
    }
    return sm3dl::recomp::a32::ExclusiveStoreResult::Success;
}

bool NativeA32Memory::AtomicSwap(uint32_t address, uint8_t size,
                                 uint32_t replacement, uint32_t* previous,
                                 uint32_t* faultAddress) {
    uint64_t oldValue = 0;
    if (previous == nullptr || !ReadSized(address, size, &oldValue, faultAddress) ||
        !WriteSized(address, size, replacement, faultAddress)) {
        return false;
    }
    *previous = static_cast<uint32_t>(oldValue);
    return true;
}

} // namespace Sm3dlNativeGame
