// CTR host services: the fs:USER session and RomFS files.
#include "sm3dl_native_a32_ctr_host_internal.h"
#include "starboard_hitch_counters.h"
#include "sm3dl_native_a32_ctr_system_archives.h"
#include "sm3dl_native_a32_ctr_save_safety.h"
#include "starboard_mii_bridge.h"

#include <array>
#include <vector>
#include <iterator>
#include <cstring>
#include <algorithm>
#include <cstdio>
#include <fstream>

namespace Sm3dlNativeGame {

namespace {

// Default gamecoin.dat of the shared extdata 0xF000000B, as Azahar's PTM
// (default_game_coin): magic 0x4F00, 42 Play Coins, 0 coins on the day,
// steps 0/0, date 2014-12-29. 0x14 bytes, little-endian.
constexpr uint16_t kDefaultPlayCoins = 42U;

bool CreateDefaultPlayCoinsExtData(const std::filesystem::path& directory,
                                   std::vector<uint8_t>* outGameCoinBytes = nullptr) {
    if (outGameCoinBytes != nullptr) outGameCoinBytes->clear();
    std::error_code error;
    std::filesystem::create_directories(directory, error);
    if (error) return false;
    std::array<uint8_t, 0x14> data{};
    const auto put = [&data](size_t offset, uint32_t value, size_t bytes) {
        for (size_t index = 0; index < bytes; ++index)
            data[offset + index] = static_cast<uint8_t>(value >> (8U * index));
    };
    put(0x00, 0x4F00U, 4);           // magic
    put(0x04, kDefaultPlayCoins, 2); // total coins
    put(0x06, 0U, 2);                // coins obtained on the date below
    put(0x08, 0U, 4);                // steps when the last coin was earned
    put(0x0C, 0U, 4);                // steps on the day of the last coin
    put(0x10, 2014U, 2);             // year
    data[0x12] = 12U;                // month
    data[0x13] = 29U;                // day
    std::ofstream output(directory / "gamecoin.dat", std::ios::binary | std::ios::trunc);
    output.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
    if (!output) return false;
    if (outGameCoinBytes != nullptr) {
        outGameCoinBytes->assign(data.begin(), data.end());
    }
    return true;
}

// Binary path of ExtSaveData/SharedExtSaveData: u32 media, u32 low id, u32 high id.
bool ReadExtDataLowPath(NativeA32Memory& memory, uint32_t type, uint32_t size, uint32_t address,
                        uint32_t* media, uint32_t* low, uint32_t* high) {
    return type == 2U && size == 12U && memory.Read32(address, media) &&
           memory.Read32(address + 4U, low) && memory.Read32(address + 8U, high);
}

constexpr size_t kMaxExtDataRamCacheFileBytes = 512U * 1024U;
constexpr size_t kMaxExtDataRamCacheEntries = 64U;
constexpr size_t kMaxExtDataRamCacheTotalBytes = 8U * 1024U * 1024U;

bool IsCflDatabaseLeaf(const std::filesystem::path& path) {
    std::string leaf = path.filename().string();
    std::transform(leaf.begin(), leaf.end(), leaf.begin(), [](unsigned char c) {
        return static_cast<char>(c >= 'a' && c <= 'z' ? c - 'a' + 'A' : c);
    });
    return leaf == "CFL_DB.DAT";
}

std::string NormalizeExtDataCacheKey(const std::filesystem::path& path) {
    return path.lexically_normal().generic_string();
}

class CachedRomFsCtrFile final : public NativeA32CtrFile {
  public:
    CachedRomFsCtrFile(std::shared_ptr<CtrRomFsBlockCache> backing, uint64_t size,
                       bool skipSyncReadAhead = false)
        : mBacking(std::move(backing)),
          mSize(size),
          mSkipSyncReadAhead(skipSyncReadAhead) {}

    bool Read(uint64_t offset, std::span<uint8_t> destination,
              uint32_t* returnedSize) override {
        if (returnedSize != nullptr) {
            *returnedSize = 0U;
        }
        if (!mBacking) {
            return false;
        }
        if (offset >= mSize) {
            return true;
        }
        const uint64_t available = mSize - offset;
        const size_t toRead = static_cast<size_t>(
            std::min<uint64_t>(destination.size(), available));
        if (toRead == 0U) {
            return true;
        }
        bool opened = false;
        bool hitDisk = false;
        if (!mBacking->ReadWithSink(
                offset, toRead,
                [&](size_t dstOffset, std::span<const uint8_t> chunk) {
                    std::memcpy(destination.data() + dstOffset, chunk.data(), chunk.size());
                    return true;
                },
                &opened, nullptr, &hitDisk, mSkipSyncReadAhead)) {
            return false;
        }
        mLastReadHitDisk.store(hitDisk, std::memory_order_relaxed);
        if (returnedSize != nullptr) {
            *returnedSize = static_cast<uint32_t>(toRead);
        }
        return true;
    }

    bool Write(uint64_t, std::span<const uint8_t>,
               uint32_t* writtenSize) override {
        if (writtenSize != nullptr) {
            *writtenSize = 0U;
        }
        return false;
    }

    bool Resize(uint64_t) override { return false; }

    uint64_t Size() const noexcept override { return mSize; }

    bool NeedsAsyncWarm(uint64_t offset, size_t size,
                        size_t minAsyncBytes) const override {
        return mBacking && size >= minAsyncBytes && mBacking->NeedsWarm(offset, size);
    }

    bool WarmRange(uint64_t offset, size_t size) override {
        return mBacking && mBacking->Warm(offset, size);
    }

    bool PlanPostReadPrefetch(uint64_t readEnd, uint64_t& outOffset,
                              size_t& outSize) const override {
        if (!mBacking) {
            return false;
        }
        if (mBacking->PlanSequentialPrefetch(readEnd, outOffset, outSize)) {
            return true;
        }
        return mSkipSyncReadAhead &&
               mLastReadHitDisk.exchange(false, std::memory_order_relaxed) &&
               mBacking->PlanPostMissPrefetch(readEnd, outOffset, outSize);
    }

  private:
    std::shared_ptr<CtrRomFsBlockCache> mBacking;
    uint64_t mSize = 0U;
    bool mSkipSyncReadAhead = false;
    mutable std::atomic<bool> mLastReadHitDisk{false};
};

} // namespace

std::shared_ptr<NativeA32CtrFile>
WrapCtrRomFsBackingFile(std::shared_ptr<CtrRomFsBlockCache> backing,
                        bool skipSyncReadAhead) {
    if (!backing || !backing->EnsureOpen()) {
        return nullptr;
    }
    const uint64_t fileSize = backing->FileSizeBytes();
    return std::make_shared<CachedRomFsCtrFile>(std::move(backing), fileSize,
                                                skipSyncReadAhead);
}

std::shared_ptr<NativeA32CtrFile>
CreateCachedCtrRomFsBackingFile(const std::filesystem::path& path,
                                bool skipSyncReadAhead) {
    if (path.empty()) {
        return nullptr;
    }
    return WrapCtrRomFsBackingFile(std::make_shared<CtrRomFsBlockCache>(path),
                                   skipSyncReadAhead);
}

std::shared_ptr<NativeA32CtrHostServices::RomFsBackingFile>
NativeA32CtrHostServices::SharedRomFsBacking(const std::filesystem::path& path) {
    const std::string key = path.generic_string();
    auto& entry = mSharedRomFsBackings[key];
    if (!entry) {
        entry = std::make_shared<RomFsBackingFile>(path);
        entry->SetCardReadDelay(std::chrono::microseconds(mConfig.FileReadDelayMicroseconds));
    }
    return entry;
}

std::shared_ptr<NativeA32CtrFile>
NativeA32CtrHostServices::SharedRomFsBackingFile(const std::filesystem::path& path) {
    if (path.empty()) {
        return nullptr;
    }
    return WrapCtrRomFsBackingFile(SharedRomFsBacking(path),
                                   mConfig.AsyncBackgroundFileReads);
}

CtrBootRomFsWarmSummary NativeA32CtrHostServices::StartBootRomFsBackgroundWarm(
    const std::filesystem::path& path,
    std::span<const CtrRomFsWarmRange> ranges,
    uint64_t syncPrefixBytes,
    size_t maxCachedBlocksCap) {
    CtrBootRomFsWarmSummary summary{};
    if (path.empty() || ranges.empty()) {
        return summary;
    }
    auto backing = SharedRomFsBacking(path);
    if (!backing || !backing->EnsureOpen()) {
        return summary;
    }
    const uint64_t fileSize = backing->FileSizeBytes();
    if (fileSize == 0U) {
        return summary;
    }
    const size_t effectiveCap =
        maxCachedBlocksCap != 0U
            ? maxCachedBlocksCap
            : std::max<size_t>(1U, (CtrRomFsBlockCache::kMaxCachedBlocks * 7U) / 8U);

    std::vector<CtrRomFsWarmRange> asyncRanges;
    asyncRanges.reserve(ranges.size());
    for (const auto& raw : ranges) {
        if (raw.Size == 0U || raw.Offset >= fileSize) {
            continue;
        }
        const uint64_t clampedSize = std::min<uint64_t>(raw.Size, fileSize - raw.Offset);
        uint64_t curOffset = raw.Offset;
        uint64_t curSize = clampedSize;
        if (syncPrefixBytes > summary.SyncBytes &&
            backing->CachedBlockCount() < effectiveCap) {
            const uint64_t syncBudget = syncPrefixBytes - summary.SyncBytes;
            const uint64_t syncBytes = std::min<uint64_t>(curSize, syncBudget);
            if (syncBytes > 0U) {
                (void)backing->Warm(curOffset, static_cast<size_t>(syncBytes));
                ++summary.SyncRanges;
                summary.SyncBytes += syncBytes;
                curOffset += syncBytes;
                curSize -= syncBytes;
            }
        }
        if (curSize > 0U) {
            asyncRanges.push_back(CtrRomFsWarmRange{curOffset, curSize});
            ++summary.AsyncRanges;
            summary.AsyncBytes += curSize;
        }
    }
    if (!asyncRanges.empty()) {
        if (!mRomFsWarmWorker) {
            mRomFsWarmWorker = std::make_shared<CtrRomFsWarmWorker>();
        }
        mRomFsWarmWorker->SetBackgroundWarmDeferred(mBootRomFsWarmDeferred);
        mRomFsWarmWorker->SetBackgroundWarmFastMode(mBootRomFsWarmFastMode);
        mRomFsWarmWorker->SubmitBackgroundWarmRanges(
            std::move(backing), asyncRanges, effectiveCap);
    }
    return summary;
}

void NativeA32CtrHostServices::SetBootRomFsWarmDeferred(bool deferred) {
    if (mBootRomFsWarmDeferred == deferred) {
        return;
    }
    mBootRomFsWarmDeferred = deferred;
    if (mRomFsWarmWorker) {
        mRomFsWarmWorker->SetBackgroundWarmDeferred(deferred);
    }
}

void NativeA32CtrHostServices::SetBootRomFsWarmFastMode(bool fastMode) {
    if (mBootRomFsWarmFastMode == fastMode) {
        return;
    }
    mBootRomFsWarmFastMode = fastMode;
    if (mRomFsWarmWorker) {
        mRomFsWarmWorker->SetBackgroundWarmFastMode(fastMode);
    }
}

void NativeA32CtrHostServices::WaitForBootRomFsWarmForTesting() {
    if (mRomFsWarmWorker) {
        mRomFsWarmWorker->DrainAll();
    }
}

bool NativeA32CtrHostServices::IsBootRomFsWarmPending() const {
    return mRomFsWarmWorker && mRomFsWarmWorker->BackgroundWarmPending();
}

struct NativeA32CtrHostServices::ExtDataSmallFileCache {
    struct Entry {
        std::vector<uint8_t> Bytes;
        uint64_t MiiBridgeGen = 0U;
        uint64_t LastUse = 0U;
        bool IsCflDb = false;
    };

    mutable std::mutex Mutex;
    std::unordered_map<std::string, Entry> Entries;
    size_t TotalBytes = 0U;
    uint64_t Clock = 0U;

    bool IsEntryFreshLocked(const Entry& entry) const noexcept {
        return !entry.IsCflDb ||
               entry.MiiBridgeGen == StarboardCtr::MiiBridge::DatabaseWriteGeneration();
    }

    void EraseLocked(std::unordered_map<std::string, Entry>::iterator it) noexcept {
        TotalBytes -= it->second.Bytes.size();
        Entries.erase(it);
    }

    void EvictForCapacityLocked(size_t incomingBytes) {
        while (!Entries.empty() &&
               (Entries.size() >= kMaxExtDataRamCacheEntries ||
                TotalBytes + incomingBytes > kMaxExtDataRamCacheTotalBytes)) {
            auto victim = Entries.begin();
            for (auto it = Entries.begin(); it != Entries.end(); ++it) {
                if (it->second.LastUse < victim->second.LastUse) {
                    victim = it;
                }
            }
            EraseLocked(victim);
        }
    }
};

bool NativeA32CtrHostServices::IsCacheableExtDataPath(const std::filesystem::path& path) const {
    return mConfig.Filesystem == nullptr && !mConfig.SaveDataDirectory.empty() && !path.empty() &&
           CtrPathWithin(CtrExtDataBaseDirectory(mConfig.SaveDataDirectory), path);
}

bool NativeA32CtrHostServices::TryGetExtDataCachedSize(const std::filesystem::path& path,
                                                       uint64_t* outSize) const {
    if (!mExtDataFileCache || outSize == nullptr) return false;
    const std::string key = NormalizeExtDataCacheKey(path);
    std::lock_guard lock(mExtDataFileCache->Mutex);
    const auto it = mExtDataFileCache->Entries.find(key);
    if (it == mExtDataFileCache->Entries.end()) return false;
    if (!mExtDataFileCache->IsEntryFreshLocked(it->second)) {
        mExtDataFileCache->EraseLocked(it);
        return false;
    }
    it->second.LastUse = ++mExtDataFileCache->Clock;
    *outSize = it->second.Bytes.size();
    return true;
}

bool NativeA32CtrHostServices::TryReadExtDataCached(const std::filesystem::path& path,
                                                    uint64_t offset,
                                                    std::span<uint8_t> dst,
                                                    uint32_t* returned) const {
    if (!mExtDataFileCache || returned == nullptr) return false;
    const std::string key = NormalizeExtDataCacheKey(path);
    std::lock_guard lock(mExtDataFileCache->Mutex);
    const auto it = mExtDataFileCache->Entries.find(key);
    if (it == mExtDataFileCache->Entries.end()) return false;
    if (!mExtDataFileCache->IsEntryFreshLocked(it->second)) {
        mExtDataFileCache->EraseLocked(it);
        return false;
    }
    it->second.LastUse = ++mExtDataFileCache->Clock;
    const auto& bytes = it->second.Bytes;
    if (offset >= bytes.size() || dst.empty()) {
        *returned = 0U;
        return true;
    }
    const size_t avail = bytes.size() - static_cast<size_t>(offset);
    const size_t toCopy = std::min(dst.size(), avail);
    std::memcpy(dst.data(), bytes.data() + static_cast<size_t>(offset), toCopy);
    *returned = static_cast<uint32_t>(toCopy);
    return true;
}

void NativeA32CtrHostServices::StoreExtDataCacheEntry(const std::filesystem::path& path,
                                                      std::vector<uint8_t> bytes,
                                                      uint64_t miiBridgeGen) {
    if (bytes.size() > kMaxExtDataRamCacheFileBytes) {
        InvalidateExtDataCachePath(path);
        return;
    }
    if (!mExtDataFileCache) {
        mExtDataFileCache = std::make_shared<ExtDataSmallFileCache>();
    }
    const std::string key = NormalizeExtDataCacheKey(path);
    const bool isCflDb = IsCflDatabaseLeaf(path);
    std::lock_guard lock(mExtDataFileCache->Mutex);
    if (const auto it = mExtDataFileCache->Entries.find(key);
        it != mExtDataFileCache->Entries.end()) {
        mExtDataFileCache->EraseLocked(it);
    }
    mExtDataFileCache->EvictForCapacityLocked(bytes.size());
    const size_t storedSize = bytes.size();
    ExtDataSmallFileCache::Entry entry;
    entry.Bytes = std::move(bytes);
    entry.MiiBridgeGen = miiBridgeGen;
    entry.LastUse = ++mExtDataFileCache->Clock;
    entry.IsCflDb = isCflDb;
    mExtDataFileCache->Entries.emplace(key, std::move(entry));
    mExtDataFileCache->TotalBytes += storedSize;
}

void NativeA32CtrHostServices::UpdateExtDataCacheOnWrite(const std::filesystem::path& path,
                                                         uint64_t offset,
                                                         std::span<const uint8_t> bytes,
                                                         uint64_t newFileSize) {
    if (IsCflDatabaseLeaf(path)) {
        StarboardCtr::MiiBridge::InvalidateDatabaseSyncCache(path);
    }
    if (!mExtDataFileCache) return;
    const std::string key = NormalizeExtDataCacheKey(path);
    std::lock_guard lock(mExtDataFileCache->Mutex);
    const auto it = mExtDataFileCache->Entries.find(key);
    if (it == mExtDataFileCache->Entries.end()) return;
    if (!mExtDataFileCache->IsEntryFreshLocked(it->second) ||
        newFileSize > kMaxExtDataRamCacheFileBytes ||
        offset > newFileSize ||
        bytes.size() > newFileSize - offset) {
        mExtDataFileCache->EraseLocked(it);
        return;
    }
    const size_t oldSize = it->second.Bytes.size();
    const size_t targetSize = static_cast<size_t>(newFileSize);
    if (targetSize != std::max<size_t>(oldSize, static_cast<size_t>(offset) + bytes.size())) {
        mExtDataFileCache->EraseLocked(it);
        return;
    }
    if (targetSize > oldSize) {
        const size_t delta = targetSize - oldSize;
        if (mExtDataFileCache->TotalBytes + delta > kMaxExtDataRamCacheTotalBytes) {
            mExtDataFileCache->EraseLocked(it);
            return;
        }
        it->second.Bytes.resize(targetSize, 0U);
        mExtDataFileCache->TotalBytes += delta;
    }
    if (!bytes.empty()) {
        std::memcpy(it->second.Bytes.data() + static_cast<size_t>(offset),
                    bytes.data(), bytes.size());
    }
    it->second.MiiBridgeGen = StarboardCtr::MiiBridge::DatabaseWriteGeneration();
    it->second.LastUse = ++mExtDataFileCache->Clock;
}

void NativeA32CtrHostServices::UpdateExtDataCacheOnResize(const std::filesystem::path& path,
                                                          uint64_t newFileSize) {
    if (IsCflDatabaseLeaf(path)) {
        StarboardCtr::MiiBridge::InvalidateDatabaseSyncCache(path);
    }
    if (!mExtDataFileCache) return;
    const std::string key = NormalizeExtDataCacheKey(path);
    std::lock_guard lock(mExtDataFileCache->Mutex);
    const auto it = mExtDataFileCache->Entries.find(key);
    if (it == mExtDataFileCache->Entries.end()) return;
    if (!mExtDataFileCache->IsEntryFreshLocked(it->second) ||
        newFileSize > kMaxExtDataRamCacheFileBytes) {
        mExtDataFileCache->EraseLocked(it);
        return;
    }
    const size_t oldSize = it->second.Bytes.size();
    const size_t targetSize = static_cast<size_t>(newFileSize);
    if (targetSize > oldSize &&
        mExtDataFileCache->TotalBytes + (targetSize - oldSize) > kMaxExtDataRamCacheTotalBytes) {
        mExtDataFileCache->EraseLocked(it);
        return;
    }
    it->second.Bytes.resize(targetSize, 0U);
    mExtDataFileCache->TotalBytes = (mExtDataFileCache->TotalBytes - oldSize) + targetSize;
    it->second.MiiBridgeGen = StarboardCtr::MiiBridge::DatabaseWriteGeneration();
    it->second.LastUse = ++mExtDataFileCache->Clock;
}

void NativeA32CtrHostServices::InvalidateExtDataCachePath(const std::filesystem::path& path) {
    if (IsCflDatabaseLeaf(path)) {
        StarboardCtr::MiiBridge::InvalidateDatabaseSyncCache(path);
    }
    if (!mExtDataFileCache) return;
    const std::string key = NormalizeExtDataCacheKey(path);
    std::lock_guard lock(mExtDataFileCache->Mutex);
    if (const auto it = mExtDataFileCache->Entries.find(key);
        it != mExtDataFileCache->Entries.end()) {
        mExtDataFileCache->EraseLocked(it);
    }
}

void NativeA32CtrHostServices::InvalidateExtDataCacheDirectory(
    const std::filesystem::path& directory) {
    StarboardCtr::MiiBridge::InvalidateDatabaseSyncCache({});
    if (!mExtDataFileCache) return;
    const std::filesystem::path normalizedDir = CtrLexicalDirectory(directory);
    std::lock_guard lock(mExtDataFileCache->Mutex);
    for (auto it = mExtDataFileCache->Entries.begin();
         it != mExtDataFileCache->Entries.end();) {
        if (CtrPathWithin(normalizedDir, std::filesystem::path(it->first))) {
            mExtDataFileCache->TotalBytes -= it->second.Bytes.size();
            it = mExtDataFileCache->Entries.erase(it);
        } else {
            ++it;
        }
    }
}

bool NativeA32CtrHostServices::PreloadSmallExtDataFileToCache(const std::filesystem::path& path) {
    if (!IsCacheableExtDataPath(path)) return false;
    uint64_t cachedSize = 0U;
    if (TryGetExtDataCachedSize(path, &cachedSize)) return true;
    const uint64_t miiGenBeforeRead = StarboardCtr::MiiBridge::DatabaseWriteGeneration();
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    const std::streampos endPos = stream ? stream.tellg() : std::streampos(-1);
    if (!stream || endPos < std::streampos(0) ||
        static_cast<uint64_t>(endPos) > kMaxExtDataRamCacheFileBytes) {
        return false;
    }
    const size_t fullSize = static_cast<size_t>(endPos);
    std::vector<uint8_t> fullBytes(fullSize);
    stream.seekg(0, std::ios::beg);
    if (fullSize > 0U) {
        stream.read(reinterpret_cast<char*>(fullBytes.data()),
                    static_cast<std::streamsize>(fullSize));
    }
    if (stream.bad() || (fullSize > 0U && static_cast<size_t>(stream.gcount()) != fullSize)) {
        return false;
    }
    StoreExtDataCacheEntry(path, std::move(fullBytes), miiGenBeforeRead);
    return true;
}

void NativeA32CtrHostServices::CompleteParkedFileRead(ParkedFileRead& read) {
    auto* state = read.Process->ThreadState(read.ThreadId);
    const auto status = read.Process->ThreadStatus(read.ThreadId);
    if (state == nullptr || status == NativeA32ThreadStatus::Empty ||
        status == NativeA32ThreadStatus::Terminated || status == NativeA32ThreadStatus::Faulted) {
        return; // the thread is gone: nothing to answer
    }
    auto& memory = read.Process->Memory();
    const auto start = RuntimeProfileClock::now();
    bool targetWriteFailed = false;
    bool success = false;
    uint32_t returned = 0U;
    if (read.FileBackend != nullptr) {
        const std::span<uint8_t> directDst =
            read.Requested != 0U ? memory.SynchronousWriteView(read.Address, read.Requested)
                                 : std::span<uint8_t>{};
        if (directDst.size() == read.Requested && read.Requested != 0U) {
            success = read.FileBackend->Read(read.BackingOffset, directDst, &returned) &&
                      returned <= read.Requested;
            if (success && returned != 0U) {
                memory.CommitSynchronousWrite(read.Address, returned);
            }
        } else {
            std::array<uint8_t, 4096> stackReadBuf{};
            std::vector<uint8_t> heapReadBuf;
            std::span<uint8_t> readStorage;
            if (read.Requested <= stackReadBuf.size()) {
                readStorage = std::span<uint8_t>(stackReadBuf.data(), read.Requested);
            } else {
                heapReadBuf.resize(read.Requested);
                readStorage = heapReadBuf;
            }
            success = read.FileBackend->Read(read.BackingOffset, readStorage, &returned) &&
                      returned <= read.Requested;
            if (success && returned != 0U &&
                !memory.WriteBytes(read.Address, std::span<const uint8_t>(readStorage.data(), returned))) {
                targetWriteFailed = true;
                success = false;
            }
        }
        if (success && mConfig.AsyncBackgroundFileReads && returned != 0U) {
            uint64_t prefetchOffset = 0U;
            size_t prefetchSize = 0U;
            if (read.FileBackend->PlanPostReadPrefetch(
                    read.BackingOffset + returned, prefetchOffset, prefetchSize)) {
                if (!mRomFsWarmWorker) mRomFsWarmWorker = std::make_shared<CtrRomFsWarmWorker>();
                mRomFsWarmWorker->SubmitBackendPrefetch(
                    read.FileBackend, prefetchOffset, prefetchSize);
            }
        }
    } else {
        success = read.Backing->ReadWithSink(
            read.BackingOffset, read.Requested,
            [&](size_t dstOffset, std::span<const uint8_t> chunk) {
                return memory.WriteBytes(read.Address + static_cast<uint32_t>(dstOffset), chunk);
            },
            nullptr, &targetWriteFailed);
        returned = success ? read.Requested : 0U;
        if (success && mConfig.AsyncBackgroundFileReads && read.Requested != 0U) {
            uint64_t prefetchOffset = 0U;
            size_t prefetchSize = 0U;
            if (read.Backing->PlanSequentialPrefetch(
                    read.BackingOffset + read.Requested, prefetchOffset, prefetchSize)) {
                if (!mRomFsWarmWorker) mRomFsWarmWorker = std::make_shared<CtrRomFsWarmWorker>();
                mRomFsWarmWorker->SubmitPrefetch(read.Backing, prefetchOffset, prefetchSize);
            }
        }
    }
    auto& hitchReads = GetHitchFileReadCounters();
    hitchReads.Calls.fetch_add(1U, std::memory_order_relaxed);
    hitchReads.Bytes.fetch_add(success ? returned : 0U, std::memory_order_relaxed);
    hitchReads.Nanoseconds.fetch_add(RuntimeProfileElapsedNanoseconds(start),
                                     std::memory_order_relaxed);
    const std::string_view parkedSession =
        read.SessionType ? std::string_view(*read.SessionType) : std::string_view{};
    if (!success) {
        static_cast<void>(FailFsRequest(
            *state, memory, read.CommandBuffer, parkedSession, std::move(read.Event),
            targetWriteFailed ? kInvalidBufferDescriptor : kFsBackendFailure,
            targetWriteFailed ? "target-write-failed" : "backend-read-failed",
            read.FileOffset, read.Length));
    } else if (memory.Write32(read.CommandBuffer, kFileReadResponse) &&
               memory.Write32(read.CommandBuffer + 4U, kResultSuccess) &&
               memory.Write32(read.CommandBuffer + 8U, returned) &&
               memory.Write32(read.CommandBuffer + 12U, read.Descriptor) &&
               memory.Write32(read.CommandBuffer + 16U, read.Address)) {
        state->r[0] = kResultSuccess;
        read.Event.Name += ":Read:completed";
        read.Event.Handled = true;
        mSvcEvents.push_back(std::move(read.Event));
    } else {
        static_cast<void>(FailFsRequest(*state, memory, read.CommandBuffer, parkedSession,
                                        std::move(read.Event), kFsBackendFailure,
                                        "reply-write-failed", read.FileOffset, read.Length));
    }
    if (status == NativeA32ThreadStatus::Waiting) {
        read.Process->ResumeThread(read.ThreadId);
    }
}

void NativeA32CtrHostServices::CompleteParkedFileReads() {
    for (auto read = mParkedFileReads.begin(); read != mParkedFileReads.end();) {
        if (!read->Job->Done.load(std::memory_order_acquire)) {
            ++read;
            continue;
        }
        CompleteParkedFileRead(*read);
        read = mParkedFileReads.erase(read);
    }
}

void NativeA32CtrHostServices::DrainParkedFileReads() {
    if (mRomFsWarmWorker) {
        mRomFsWarmWorker->Drain();
    }
    CompleteParkedFileReads();
}

CtrSaveJournal* NativeA32CtrHostServices::SaveJournal() {
    if (mConfig.Filesystem != nullptr || mConfig.SaveDataDirectory.empty()) return nullptr;
    const auto lexicalRoot = CtrLexicalDirectory(mConfig.SaveDataDirectory);
    if (!mSaveJournal || mSaveJournal->Directory() != lexicalRoot) {
        mSaveJournal = std::make_shared<CtrSaveJournal>(mConfig.SaveDataDirectory);
        mSaveJournal->SetAsyncBufferedCommit(mConfig.AsyncSaveCommits);
        // First access to the save in this run (OpenArchive, OpenFile, I/O,
        // GetFormatInfo, savestate restore): finishes an interrupted swap
        // before any read.
        mSaveJournal->RecoverOnce();
    }
    return mSaveJournal.get();
}

void NativeA32CtrHostServices::PrepareSessionSaveBackup() {
    if (auto* journal = SaveJournal(); journal != nullptr) {
        journal->PrepareSessionBackup();
    }
}

uint64_t NativeA32CtrHostServices::SaveDataMutationGeneration() const noexcept {
    return mSaveMutationGeneration +
           (mSaveJournal != nullptr ? mSaveJournal->MutationGeneration() : 0U);
}

void NativeA32CtrHostServices::SyncHostSaveMemosWithJournal(
    const CtrSaveJournal* journal) noexcept {
    if (journal == nullptr) return;
    const uint64_t gen = journal->ExternalRestoreGeneration();
    if (gen != mObservedSaveRestoreGen) {
        mObservedSaveRestoreGen = gen;
        mSaveRootConfirmed = false;
        mSaveSlotMiisSyncedFromBoot = false;
        mCachedSaveFormatInfo.reset();
    }
}

void NativeA32CtrHostServices::PrewarmExtDataAndMiiSync(bool warmMiiBridge) {
    if (mConfig.Filesystem != nullptr || mConfig.SaveDataDirectory.empty()) {
        return;
    }
    if (auto* journal = SaveJournal(); journal != nullptr) {
        SyncHostSaveMemosWithJournal(journal);
    }
    // 1. Confirm SaveData root, cache savedata.format, and parse GameData.bin
    //    from SaveJournal's RAM cache so Mii portrait pre-rendering starts
    //    before frame 0 (seconds before the title screen displays save slots).
    std::error_code ec;
    std::filesystem::create_directories(mConfig.SaveDataDirectory, ec);
    if (!ec) {
        mSaveRootConfirmed = true;
        if (auto* journal = SaveJournal(); journal != nullptr) {
            journal->RecoverOnce();
            if (mConfig.BackupSaveDataOnOpen) journal->PrepareSessionBackup();
            if (warmMiiBridge) {
                const auto gameDataPath = mConfig.SaveDataDirectory / "GameData.bin";
                std::vector<uint8_t> cachedGameData;
                if (journal->TryReadCachedBytes(gameDataPath, &cachedGameData)) {
                    StarboardCtr::MiiBridge::SyncSaveSlotMiisFromBytes(cachedGameData);
                } else {
                    StarboardCtr::MiiBridge::SyncSaveSlotMiisFromFile(gameDataPath);
                }
                mSaveSlotMiisSyncedFromBoot = true;
            }
        }
        const std::filesystem::path formatPath = CtrSaveFormatPath(mConfig.SaveDataDirectory);
        std::array<uint32_t, 4> formatInfo{};
        if (std::ifstream input(formatPath);
            input >> formatInfo[0] >> formatInfo[1] >> formatInfo[2] >> formatInfo[3]) {
            mCachedSaveFormatInfo = formatInfo;
        }
    }

    // 2. Ensure SharedExtSaveData 0xF000000B (Play Coins + CFL_DB.dat) exists,
    //    sync active Switch Miis into CFL_DB.dat off the gameplay loop, and
    //    populate the in-RAM extdata cache so title-screen OpenArchive/OpenFile/
    //    Read calls avoid synchronous microSD stalls.
    const auto playCoinsDir = CtrExtDataDirectory(mConfig.SaveDataDirectory, 0U, kPlayCoinsExtDataLow, 0U);
    const auto gameCoinPath = playCoinsDir / "gamecoin.dat";
    const auto cflPath = playCoinsDir / "CFL_DB.dat";
    ec.clear();
    if (!std::filesystem::exists(playCoinsDir, ec) && !ec) {
        std::vector<uint8_t> defaultGameCoin;
        if (CreateDefaultPlayCoinsExtData(playCoinsDir, &defaultGameCoin)) {
            StoreExtDataCacheEntry(gameCoinPath, std::move(defaultGameCoin),
                                   StarboardCtr::MiiBridge::DatabaseWriteGeneration());
        }
    }
    ec.clear();
    if (std::filesystem::is_directory(playCoinsDir, ec) && !ec) {
        mPlayCoinsExtDataReady = true;
        (void)PreloadSmallExtDataFileToCache(gameCoinPath);
        if (warmMiiBridge) {
            StarboardCtr::MiiBridge::SetDatabasePath(cflPath);
            if (StarboardCtr::MiiBridge::HasBridgeMiis()) {
                std::vector<uint8_t> cflBytes;
                uint64_t cflGen = 0U;
                if (StarboardCtr::MiiBridge::SyncActiveDatabaseFile(
                        cflPath, nullptr, &cflBytes, &cflGen) &&
                    !cflBytes.empty()) {
                    StoreExtDataCacheEntry(cflPath, std::move(cflBytes), cflGen);
                } else {
                    (void)PreloadSmallExtDataFileToCache(cflPath);
                }
            } else {
                (void)PreloadSmallExtDataFileToCache(cflPath);
            }
        } else {
            (void)PreloadSmallExtDataFileToCache(cflPath);
        }
    }
}

void NativeA32CtrHostServices::WriteFsRequestSummary() const {
    std::fprintf(stderr, "SM3DL_FS_REQUEST_SUMMARY unserved=%llu\n",
                 static_cast<unsigned long long>(mRuntimeProfile.FsUnservedRequests));
}

NativeA32HostResult NativeA32CtrHostServices::FailFsRequest(
    sm3dl::recomp::a32::GuestState& state, NativeA32Memory& memory,
    uint32_t commandBuffer, std::string_view sessionType,
    NativeA32CtrSvcEvent event, uint32_t result, std::string_view reason,
    uint64_t offset, uint64_t length) {
    const uint32_t header = event.Detail;
    const auto* handle = LookupHandle(state.r[0]);
    std::string path = handle ? handle->Object->FilePath.generic_string() : "";
    if (sessionType == "client_session:fs:USER") {
        uint32_t typeOffset = 0U, addressOffset = 0U;
        switch (header) {
        case kFsOpenFileRequest: typeOffset = 16U; addressOffset = 36U; break;
        case kFsCreateFileRequest: typeOffset = 16U; addressOffset = 40U; break;
        case kFsDeleteFileRequest: typeOffset = 16U; addressOffset = 28U; break;
        case kFsOpenFileDirectlyRequest: typeOffset = 20U; addressOffset = 48U; break;
        case kFsOpenArchiveRequest: typeOffset = 8U; addressOffset = 20U; break;
        case kFsOpenDirectoryRequest: typeOffset = 12U; addressOffset = 24U; break;
        case kFsCreateDirectoryRequest: typeOffset = 16U; addressOffset = 32U; break;
        case kFsDeleteDirectoryRequest: typeOffset = 16U; addressOffset = 28U; break;
        case kFsRenameFileRequest: typeOffset = 16U; addressOffset = 44U; break;
        default: break;
        }
        uint32_t type = 0U, size = 0U, address = 0U;
        if (typeOffset && memory.Read32(commandBuffer + typeOffset, &type) &&
            memory.Read32(commandBuffer + typeOffset + 4U, &size) &&
            memory.Read32(commandBuffer + addressOffset, &address))
            path = DescribeLowPath(memory, type, size, address);
    }
    const uint64_t count = ++mRuntimeProfile.FsUnservedRequests;
    // First 8, then powers of two: bounded output even if the title retries.
    if (count <= 8U || (count & (count - 1U)) == 0U) {
        std::ostringstream diagnostic;
        diagnostic << "SM3DL_FS_REQUEST_UNSERVED count=" << count
                   << " session=" << (sessionType.empty() ? std::string_view("invalid") : sessionType)
                   << " header=0x" << std::hex << header
                   << " handle=0x" << state.r[0] << " pc=0x" << event.Pc
                   << std::dec << " thread=" << event.ThreadId
                   << " path=" << std::quoted(path)
                   << " offset=" << offset << " length=" << length
                   << " size=" << (handle ? handle->Object->FileSize : 0U)
                   << " result=0x" << std::hex << result
                   << " reason=" << reason << " request=" << std::quoted(event.Name);
        std::fprintf(stderr, "%s\n", diagnostic.str().c_str());
    }
    event.Name += ":Unserved:" + std::string(reason);
    event.Handled = true;
    event.Detail = result;
    mSvcEvents.push_back(std::move(event));
    // Descriptor/handle validation belongs to SendSyncRequest, not FS IPC.
    if (result == kInvalidBufferDescriptor || result == kInvalidSessionHandle ||
        result == kSessionClosed) {
        state.r[0] = result;
        return {NativeA32HostAction::Resume};
    }
    std::array<uint32_t, 5> reply{(header & 0xFFFF0000U) | 0x40U, result};
    size_t words = 2U;
    const bool file = sessionType.starts_with("client_session:file:");
    if (file && (header == kFileReadRequest || header == kFileWriteRequest)) {
        const uint32_t descriptorOffset = header == kFileReadRequest ? 16U : 20U;
        reply[0] = (header & 0xFFFF0000U) | 0x82U;
        words = 5U;
        if (!memory.Read32(commandBuffer + descriptorOffset, &reply[3]) ||
            !memory.Read32(commandBuffer + descriptorOffset + 4U, &reply[4])) {
            return {NativeA32HostAction::Fault, std::nullopt, 0U,
                    "FS error reply has an unreadable mapped-buffer descriptor"};
        }
    } else if ((file && header == kFileGetSizeRequest) ||
               (!file && header == kFsOpenArchiveRequest)) {
        reply[0] = (header & 0xFFFF0000U) | 0xC0U;
        words = 4U;
    } else if (!file && (header == kFsOpenFileRequest || header == kFsOpenFileDirectlyRequest ||
                         header == kFsOpenDirectoryRequest)) {
        reply[0] = (header & 0xFFFF0000U) | 0x42U;
        reply[2] = kMoveHandleDescriptor;
        words = 4U;
    }
    if (!memory.IsWritable(commandBuffer, words * sizeof(uint32_t))) {
        return {NativeA32HostAction::Fault, std::nullopt, 0U,
                "FS reply command buffer is not writable"};
    }
    for (size_t i = 0; i < words; ++i) {
        if (!memory.Write32(commandBuffer + static_cast<uint32_t>(i * 4U), reply[i])) {
            return {NativeA32HostAction::Fault, std::nullopt, 0U, "FS reply write failed"};
        }
    }
    state.r[0] = kResultSuccess;
    return {NativeA32HostAction::Resume};
}


// SendSyncRequest on a client session of a RomFS file or archive session.
NativeA32HostResult NativeA32CtrHostServices::HandleRomFsRequest(
    sm3dl::recomp::a32::GuestState& state, NativeA32Memory& memory,
    NativeA32HostContext& context, std::string_view sessionType,
    uint32_t commandBuffer, NativeA32CtrSvcEvent event) {
    const auto* fileHandle = LookupHandle(state.r[0]);
    const auto fail = [&](uint32_t result, std::string_view reason,
                          uint64_t offset = 0U, uint64_t length = 0U) {
        return FailFsRequest(state, memory, commandBuffer, sessionType, event,
                             result, reason, offset, length);
    };
    if (!fileHandle || fileHandle->Object->FilePath.empty()) {
        return fail(kInvalidSessionHandle, "invalid-file-handle");
    }
    auto& file = *fileHandle->Object;
    if (file.FileClosed) {
        return fail(kSessionClosed, "closed-file");
    }
    const bool exefs = sessionType == kExeFsSectionFileType;
    const bool romfs = sessionType == "client_session:file:romfs" ||
                       sessionType == kCtrSystemArchiveFileType || exefs;
    // Save file in the folder backend (Switch NRO and PC): the I/O goes
    // through the journal (sm3dl_native_a32_ctr_save_safety.h). The first
    // write copies the file to <name>.sm3dl-tmp, which receives the writes and
    // the reads. The Flush/Close of the last handle that wrote commits, or
    // ControlArchive; a read-only handle does not commit; a failed write
    // prevents the commit. Extdata is written directly.
    CtrSaveJournal* journal = !romfs && !file.FileBackend && sessionType == "client_session:file:savedata"
                                  ? SaveJournal() : nullptr;
    if (journal != nullptr && !journal->Covers(file.FilePath)) journal = nullptr;
    const auto diskPath = [&]() { return journal ? journal->ActivePath(file.FilePath) : file.FilePath; };
    if (event.Detail == kFileOpenLinkFileRequest) {
        // A second handle to the same file. It gets its own copy of the file object, so
        // FSFILE_Close on one handle leaves the other readable, as on the console; the
        // backing stream and RomFS backing are shared.
        if (!memory.IsWritable(commandBuffer, 16U)) {
            return fail(kFsBackendFailure, "unwritable-command-buffer");
        }
        auto linked = std::make_shared<KernelObject>(file);
        linked->SaveJournalWriter = 0U;  // a save writer is per handle: the link has not written
        const uint32_t link = CreateHandle(linked);
        if (link == 0U) {
            return fail(kFsBackendFailure, "no-free-handle");
        }
        if (!memory.Write32(commandBuffer, kFileOpenLinkFileResponse) ||
            !memory.Write32(commandBuffer + 4U, kResultSuccess) ||
            !memory.Write32(commandBuffer + 8U, kMoveHandleDescriptor) ||
            !memory.Write32(commandBuffer + 12U, link)) {
            CloseHandle(link);
            return fail(kFsBackendFailure, "reply-write-failed");
        }
        state.r[0] = kResultSuccess;
        event.Name += ":OpenLinkFile";
        event.Handled = true;
        mSvcEvents.push_back(std::move(event));
        return {NativeA32HostAction::Resume};
    }
    // Validate the reply BEFORE any disk mutation or backend allocation.
    const uint32_t replyBytes = event.Detail == kFileReadRequest || event.Detail == kFileWriteRequest
                                    ? 20U : event.Detail == kFileGetSizeRequest ? 16U : 8U;
    if (!memory.IsWritable(commandBuffer, replyBytes)) {
        return fail(kFsBackendFailure, "unwritable-command-buffer");
    }
    const auto reply = [&](uint32_t header, std::string_view name,
                           uint64_t value = 0U, uint32_t descriptor = 0U,
                           uint32_t address = 0U) -> NativeA32HostResult {
        bool written = memory.Write32(commandBuffer, header) &&
                       memory.Write32(commandBuffer + 4U, kResultSuccess);
        if (header == kFileGetSizeResponse) {
            written = written && memory.Write64(commandBuffer + 8U, value, nullptr);
        } else if (header == kFileReadResponse || header == kFileWriteResponse) {
            written = written && memory.Write32(commandBuffer + 8U, static_cast<uint32_t>(value)) &&
                      memory.Write32(commandBuffer + 12U, descriptor) &&
                      memory.Write32(commandBuffer + 16U, address);
        }
        if (!written) return fail(kFsBackendFailure, "reply-write-failed");
        state.r[0] = kResultSuccess;
        event.Name += ":" + std::string(name);
        event.Handled = true;
        mSvcEvents.push_back(std::move(event));
        return {NativeA32HostAction::Resume};
    };
    if (event.Detail == kFileSetPriorityRequest) {
        uint32_t priority = 0U;
        if (!memory.Read32(commandBuffer + 4U, &priority)) {
            return fail(kInvalidBufferDescriptor, "unreadable-priority");
        }
        file.FilePriority = priority;
        return reply(kFileSetPriorityResponse, "SetPriority");
    }
    if (event.Detail == kFileGetPriorityRequest) {
        if (!memory.IsWritable(commandBuffer, 12U) ||
            !memory.Write32(commandBuffer + 8U, file.FilePriority)) {
            return fail(kFsBackendFailure, "unwritable-command-buffer");
        }
        return reply(kFileGetPriorityResponse, "GetPriority");
    }
    const bool needsCurrentSize =
        event.Detail != kFileFlushRequest && event.Detail != kFileCloseRequest;
    const bool extDataCacheable =
        !romfs && !file.FileBackend && journal == nullptr &&
        IsCacheableExtDataPath(file.FilePath);
    if (!romfs && needsCurrentSize) {
        uint64_t cachedSize = 0U;
        if (file.FileBackend) {
            file.FileSize = file.FileBackend->Size();
        } else if (journal != nullptr) {
            uint64_t size = 0U;
            if (!journal->FileSize(file.FilePath, &size)) {
                return fail(kFsBackendFailure, "stat-failed");
            }
            file.FileSize = size;
        } else if (extDataCacheable &&
                   TryGetExtDataCachedSize(file.FilePath, &cachedSize)) {
            file.FileSize = cachedSize;
        } else {
            std::error_code error;
            const auto size = std::filesystem::file_size(file.FilePath, error);
            if (error) return fail(kFsBackendFailure, "stat-failed");
            file.FileSize = size;
        }
    }
    if (event.Detail == kFileGetSizeRequest) {
        return reply(kFileGetSizeResponse, "GetSize", file.FileSize);
    }
    if (event.Detail == kFileReadRequest || event.Detail == kFileWriteRequest) {
        const bool writing = event.Detail == kFileWriteRequest;
        uint64_t offset = 0U;
        uint32_t length = 0U, flags = 0U, descriptor = 0U, address = 0U;
        const uint32_t descriptorOffset = writing ? 20U : 16U;
        if (!memory.Read64(commandBuffer + 4U, &offset, nullptr) ||
            !memory.Read32(commandBuffer + 12U, &length) ||
            (writing && !memory.Read32(commandBuffer + 16U, &flags)) ||
            !memory.Read32(commandBuffer + descriptorOffset, &descriptor) ||
            !memory.Read32(commandBuffer + descriptorOffset + 4U, &address)) {
            return fail(kInvalidBufferDescriptor, "unreadable-request");
        }
        const uint32_t permission = descriptor & 0xFU;
        if ((writing ? (permission != 0xAU && permission != 0xEU)
                     : (permission != 0xCU && permission != 0xEU)) ||
            (descriptor >> 4U) < length ||
            (length != 0U && (writing ? !memory.IsMapped(address, length)
                                     : !memory.IsWritable(address, length)))) {
            return fail(kInvalidBufferDescriptor, "invalid-mapped-buffer", offset, length);
        }
        // Azahar ExeFSSectionFile: the section is read whole, in one go, from
        // offset 0; a write is UnsupportedOpenFlags.
        if (exefs && (writing || offset != 0U)) {
            return fail(kFsUnsupportedOpenFlags, writing ? "exefs-write" : "exefs-offset",
                        offset, length);
        }
        if (exefs && length != file.FileSize) {
            return fail(kFsIncorrectExeFsReadSize, "exefs-read-size", offset, length);
        }
        if ((writing && (romfs || (file.FileOpenMode & 2U) == 0U)) ||
            (!writing && !romfs && (file.FileOpenMode & 1U) == 0U)) {
            return fail(kFsInvalidOpenFlags, "open-mode", offset, length);
        }
        const uint64_t maximum = static_cast<uint64_t>(std::numeric_limits<std::streamoff>::max());
        if (offset > maximum || length > maximum - offset ||
            file.FileOffset > maximum - offset) {
            return fail(kFsOutOfRange, "offset-overflow", offset, length);
        }
        if (writing) {
            std::array<uint8_t, 4096> stackWriteBuf{};
            std::vector<uint8_t> heapWriteBuf;
            std::span<uint8_t> writeStorage;
            if (length <= stackWriteBuf.size()) {
                writeStorage = std::span<uint8_t>(stackWriteBuf.data(), length);
            } else {
                heapWriteBuf.resize(length);
                writeStorage = heapWriteBuf;
            }
            if (length && !memory.ReadBytes(address, writeStorage)) {
                return fail(kInvalidBufferDescriptor, "source-read-failed", offset, length);
            }
            const std::span<const uint8_t> writeBytes(writeStorage.data(), writeStorage.size());
            bool success = false;
            uint32_t written = 0U;
            if (file.FileBackend) {
                success = file.FileBackend->Write(offset, writeBytes, &written) && written == length;
                if (success) {
                    file.FileSize = file.FileBackend->Size();
                    NoteSaveDataMutation();
                }
            } else if (journal != nullptr) {
                // SaveData writes coalesce in CtrSaveJournal's RAM mirror and
                // commit atomically on Flush/Close/ControlArchive.
                const auto saveWriteStart = std::chrono::steady_clock::now();
                uint64_t newSize = file.FileSize;
                success = journal->WriteFile(file.FilePath, file.SaveJournalWriter,
                                             offset, writeBytes, &newSize);
                if (success) {
                    file.FileSize = newSize;
                    written = length;
                    NoteSaveDataMutation();
                }
                RecordCtrSaveWrite(static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - saveWriteStart)
                        .count()));
            } else {
                // Non-journal folder archive (extdata / SDMC): write directly.
                std::fstream stream(file.FilePath, std::ios::binary | std::ios::in | std::ios::out);
                stream.seekp(static_cast<std::streamoff>(offset));
                if (length) {
                    stream.write(reinterpret_cast<const char*>(writeBytes.data()),
                                 static_cast<std::streamsize>(length));
                }
                stream.flush();
                stream.seekp(0, std::ios::end);
                const auto endPos = stream.tellp();
                success = static_cast<bool>(stream) && endPos >= std::streampos(0);
                stream.close();
                success = success && !stream.fail();
                if (success) {
                    file.FileSize = static_cast<uint64_t>(endPos);
                    written = length;
                    NoteSaveDataMutation();
                    if (extDataCacheable) {
                        UpdateExtDataCacheOnWrite(file.FilePath, offset, writeBytes, file.FileSize);
                    }
                } else if (extDataCacheable) {
                    InvalidateExtDataCachePath(file.FilePath);
                }
            }
            if (!success) return fail(kFsBackendFailure, "backend-write-failed", offset, length);
            return reply(kFileWriteResponse, "Write", written, descriptor, address);
        }
        // A read across EOF is a successful short read. For the RomFS service
        // view, do not expose bytes past its configured slice of the image.
        const uint32_t requested = romfs
            ? static_cast<uint32_t>(offset >= file.FileSize ? 0U :
                  std::min<uint64_t>(length, file.FileSize - offset)) : length;
        uint32_t returned = 0U;
        bool success = false;
        bool targetWriteFailed = false;
        // A large read of data that is still on the card (or a cold lazy virtual
        // RomFS synthesis), by a thread other than the main one: the worker warms
        // it and only this thread waits (NativeA32CtrHostConfig::AsyncBackgroundFileReads).
        // The reply is written by CompleteParkedFileRead; nothing of the guest
        // changes here.
        if (mConfig.AsyncBackgroundFileReads && context.CanPark && context.ThreadId != 0U &&
            romfs && !exefs && requested != 0U) {
            if (file.FileBackend != nullptr) {
                if (file.FileBackend->NeedsAsyncWarm(
                        file.FileOffset + offset, requested,
                        mConfig.AsyncBackgroundFileReadMinimumBytes)) {
                    if (!mRomFsWarmWorker) mRomFsWarmWorker = std::make_shared<CtrRomFsWarmWorker>();
                    ParkedFileRead parked;
                    parked.Process = &context.Process;
                    parked.ThreadId = context.ThreadId;
                    parked.FileBackend = file.FileBackend;
                    parked.Job = mRomFsWarmWorker->SubmitBackend(
                        file.FileBackend, file.FileOffset + offset, requested);
                    parked.BackingOffset = file.FileOffset + offset;
                    parked.FileOffset = offset;
                    parked.Requested = requested;
                    parked.Length = length;
                    parked.CommandBuffer = commandBuffer;
                    parked.Descriptor = descriptor;
                    parked.Address = address;
                    parked.SessionType = std::string(sessionType);
                    auto parkedEvent = event;
                    parkedEvent.Name += ":Read:parked";
                    parkedEvent.Handled = true;
                    mSvcEvents.push_back(std::move(parkedEvent));
                    parked.Event = std::move(event);
                    mParkedFileReads.push_back(std::move(parked));
                    return {NativeA32HostAction::Wait};
                }
            } else if (requested >= mConfig.AsyncBackgroundFileReadMinimumBytes) {
                if (!file.RomFsBacking) file.RomFsBacking = SharedRomFsBacking(file.FilePath);
                if (file.RomFsBacking->NeedsWarm(file.FileOffset + offset, requested)) {
                    if (!mRomFsWarmWorker) mRomFsWarmWorker = std::make_shared<CtrRomFsWarmWorker>();
                    ParkedFileRead parked;
                    parked.Process = &context.Process;
                    parked.ThreadId = context.ThreadId;
                    parked.Backing = file.RomFsBacking;
                    parked.Job = mRomFsWarmWorker->Submit(file.RomFsBacking,
                                                          file.FileOffset + offset, requested);
                    parked.BackingOffset = file.FileOffset + offset;
                    parked.FileOffset = offset;
                    parked.Requested = requested;
                    parked.Length = length;
                    parked.CommandBuffer = commandBuffer;
                    parked.Descriptor = descriptor;
                    parked.Address = address;
                    parked.SessionType = std::string(sessionType);
                    // The dispatcher lets a thread wait only for a request with a
                    // handled event of its own (not whatever came before it).
                    auto parkedEvent = event;
                    parkedEvent.Name += ":Read:parked";
                    parkedEvent.Handled = true;
                    mSvcEvents.push_back(std::move(parkedEvent));
                    parked.Event = std::move(event);
                    mParkedFileReads.push_back(std::move(parked));
                    return {NativeA32HostAction::Wait};
                }
            }
        }
        const auto start = romfs ? RuntimeProfileClock::now() : RuntimeProfileClock::time_point{};
        if (mConfig.ProfileRuntime && romfs) ++mRuntimeProfile.RomFsReadCalls;
        bool syncDiskRead = false;
        if (!file.FileBackend && romfs) {
            if (!file.RomFsBacking) file.RomFsBacking = SharedRomFsBacking(file.FilePath);
            bool opened = false;
            const bool skipSyncReadAhead = mConfig.AsyncBackgroundFileReads;
            success = file.RomFsBacking->ReadWithSink(
                file.FileOffset + offset, requested,
                [&](size_t dstOffset, std::span<const uint8_t> chunk) {
                    return memory.WriteBytes(address + static_cast<uint32_t>(dstOffset), chunk);
                },
                &opened, &targetWriteFailed, &syncDiskRead, skipSyncReadAhead);
            returned = success ? requested : 0U;
            if (success && (mConfig.AsyncBackgroundFileReads || mConfig.BackgroundRomFsPrefetch) &&
                requested != 0U) {
                uint64_t prefetchOffset = 0U;
                size_t prefetchSize = 0U;
                const uint64_t readEnd = file.FileOffset + offset + requested;
                const bool havePrefetch =
                    file.RomFsBacking->PlanSequentialPrefetch(readEnd, prefetchOffset, prefetchSize) ||
                    (syncDiskRead &&
                     file.RomFsBacking->PlanPostMissPrefetch(readEnd, prefetchOffset, prefetchSize));
                if (havePrefetch) {
                    if (!mRomFsWarmWorker) mRomFsWarmWorker = std::make_shared<CtrRomFsWarmWorker>();
                    mRomFsWarmWorker->SubmitPrefetch(
                        file.RomFsBacking, prefetchOffset, prefetchSize);
                }
            }
            if (mConfig.ProfileRuntime && opened) ++mRuntimeProfile.RomFsStreamOpenCalls;
        } else if (!file.FileBackend && journal != nullptr) {
            struct MemorySinkContext {
                NativeA32Memory* Memory = nullptr;
                uint32_t BaseAddress = 0U;
            } sinkCtx{&memory, address};
            const auto writeSink = [](void* rawCtx, size_t dstOffset,
                                      std::span<const uint8_t> chunk) -> bool {
                auto* ctx = static_cast<MemorySinkContext*>(rawCtx);
                return ctx->Memory->WriteBytes(
                    ctx->BaseAddress + static_cast<uint32_t>(dstOffset), chunk);
            };
            success = journal->ReadFile(file.FilePath, file.FileOffset + offset, requested,
                                        writeSink, &sinkCtx, &returned, &targetWriteFailed);
        } else {
            const std::span<uint8_t> directDst =
                requested != 0U ? memory.SynchronousWriteView(address, requested)
                                : std::span<uint8_t>{};
            const bool directWrite = (requested != 0U && directDst.size() == requested);
            std::array<uint8_t, 4096> stackReadBuf{};
            std::vector<uint8_t> heapReadBuf;
            std::span<uint8_t> readStorage;
            if (directWrite) {
                readStorage = directDst;
            } else if (requested <= stackReadBuf.size()) {
                readStorage = std::span<uint8_t>(stackReadBuf.data(), requested);
            } else {
                heapReadBuf.resize(requested);
                readStorage = heapReadBuf;
            }
            if (file.FileBackend) {
                success = file.FileBackend->Read(file.FileOffset + offset, readStorage, &returned) &&
                          returned <= requested;
                if (success && romfs &&
                    (mConfig.AsyncBackgroundFileReads || mConfig.BackgroundRomFsPrefetch) &&
                    returned != 0U) {
                    uint64_t prefetchOffset = 0U;
                    size_t prefetchSize = 0U;
                    if (file.FileBackend->PlanPostReadPrefetch(
                            file.FileOffset + offset + returned, prefetchOffset, prefetchSize)) {
                        if (!mRomFsWarmWorker) mRomFsWarmWorker = std::make_shared<CtrRomFsWarmWorker>();
                        mRomFsWarmWorker->SubmitBackendPrefetch(
                            file.FileBackend, prefetchOffset, prefetchSize);
                    }
                }
            } else if (extDataCacheable &&
                       TryReadExtDataCached(file.FilePath, file.FileOffset + offset,
                                            readStorage, &returned)) {
                success = true;
            } else {
                syncDiskRead = true;
                const auto pathToRead = diskPath();
                if (extDataCacheable) {
                    const uint64_t miiGenBeforeRead =
                        StarboardCtr::MiiBridge::DatabaseWriteGeneration();
                    std::ifstream stream(pathToRead, std::ios::binary | std::ios::ate);
                    const std::streampos endPos = stream ? stream.tellg() : std::streampos(-1);
                    if (stream && endPos >= std::streampos(0) &&
                        static_cast<uint64_t>(endPos) <= kMaxExtDataRamCacheFileBytes) {
                        const size_t fullSize = static_cast<size_t>(endPos);
                        std::vector<uint8_t> fullBytes(fullSize);
                        stream.seekg(0, std::ios::beg);
                        if (fullSize > 0U) {
                            stream.read(reinterpret_cast<char*>(fullBytes.data()),
                                        static_cast<std::streamsize>(fullSize));
                        }
                        success = !stream.bad() &&
                                  (fullSize == 0U ||
                                   static_cast<size_t>(stream.gcount()) == fullSize);
                        if (success) {
                            const uint64_t readOff = file.FileOffset + offset;
                            if (readOff < fullBytes.size() && requested != 0U) {
                                const size_t avail =
                                    fullBytes.size() - static_cast<size_t>(readOff);
                                const size_t toCopy = std::min<size_t>(requested, avail);
                                std::memcpy(readStorage.data(),
                                            fullBytes.data() + static_cast<size_t>(readOff),
                                            toCopy);
                                returned = static_cast<uint32_t>(toCopy);
                            } else {
                                returned = 0U;
                            }
                            StoreExtDataCacheEntry(file.FilePath, std::move(fullBytes),
                                                   miiGenBeforeRead);
                        }
                    } else if (stream && endPos >= std::streampos(0)) {
                        stream.seekg(static_cast<std::streamoff>(file.FileOffset + offset));
                        success = static_cast<bool>(stream);
                        if (success && requested) {
                            stream.read(reinterpret_cast<char*>(readStorage.data()),
                                        static_cast<std::streamsize>(requested));
                            returned = static_cast<uint32_t>(stream.gcount());
                            success = !stream.bad() && (stream.good() || stream.eof());
                        }
                    }
                } else {
                    std::ifstream stream(pathToRead, std::ios::binary);
                    stream.seekg(static_cast<std::streamoff>(file.FileOffset + offset));
                    success = static_cast<bool>(stream);
                    if (success && requested) {
                        stream.read(reinterpret_cast<char*>(readStorage.data()),
                                    static_cast<std::streamsize>(requested));
                        returned = static_cast<uint32_t>(stream.gcount());
                        success = !stream.bad() && (stream.good() || stream.eof());
                    }
                }
            }
            if (success && returned != 0U) {
                if (directWrite) {
                    memory.CommitSynchronousWrite(address, returned);
                } else if (!memory.WriteBytes(address, std::span<const uint8_t>(readStorage.data(), returned))) {
                    targetWriteFailed = true;
                    success = false;
                }
            }
        }
        if (romfs) {
            const uint64_t readNanoseconds = RuntimeProfileElapsedNanoseconds(start);
            auto& hitchReads = GetHitchFileReadCounters();
            hitchReads.Calls.fetch_add(1U, std::memory_order_relaxed);
            if (syncDiskRead) {
                hitchReads.SyncDiskCalls.fetch_add(1U, std::memory_order_relaxed);
            }
            hitchReads.Bytes.fetch_add(success ? returned : 0U, std::memory_order_relaxed);
            hitchReads.Nanoseconds.fetch_add(readNanoseconds, std::memory_order_relaxed);
            if (mConfig.ProfileRuntime) {
                mRuntimeProfile.RomFsReadBytes += success ? returned : 0U;
                mRuntimeProfile.RomFsReadNanoseconds += readNanoseconds;
            }
        }
        if (targetWriteFailed) {
            return fail(kInvalidBufferDescriptor, "target-write-failed", offset, length);
        }
        if (!success) return fail(kFsBackendFailure, "backend-read-failed", offset, length);
        return reply(kFileReadResponse, "Read", returned, descriptor, address);
    }
    if (event.Detail == kFileSetSizeRequest) {
        uint64_t size = 0U;
        if (!memory.Read64(commandBuffer + 4U, &size, nullptr))
            return fail(kInvalidBufferDescriptor, "unreadable-size");
        if (romfs || (file.FileOpenMode & 2U) == 0U)
            return fail(kFsInvalidOpenFlags, "open-mode", 0U, size);
        if (size > static_cast<uint64_t>(std::numeric_limits<std::streamoff>::max()))
            return fail(kFsOutOfRange, "size-overflow", 0U, size);
        bool resized = false;
        if (file.FileBackend) {
            resized = file.FileBackend->Resize(size);
        } else if (journal != nullptr) {
            resized = journal->ResizeFile(file.FilePath, file.SaveJournalWriter, size);
        } else {
            std::error_code error;
            std::filesystem::resize_file(file.FilePath, size, error);
            resized = !error;
            if (extDataCacheable) {
                if (resized) {
                    UpdateExtDataCacheOnResize(file.FilePath, size);
                } else {
                    InvalidateExtDataCachePath(file.FilePath);
                }
            }
        }
        if (!resized) return fail(kFsBackendFailure, "backend-resize-failed", 0U, size);
        NoteSaveDataMutation();
        file.FileSize = size;
        return reply(kFileSetSizeResponse, "SetSize");
    }
    if (event.Detail == kFileFlushRequest) {
        // RootedFilesystemBackendV1::Write flushes before returning success.
        // Folder backend: commits the save transaction (atomic swap).
        if (journal != nullptr && !journal->Flush(file.FilePath, file.SaveJournalWriter))
            return fail(kFsBackendFailure, "save-commit-failed");
        return reply(kFileFlushResponse, "Flush");
    }
    if (event.Detail == kFileCloseRequest) {
        // FSFILE_Close releases the backing stream. svcCloseHandle separately
        // releases the session handle; keep it valid until that SVC arrives.
        const bool committed = journal == nullptr || journal->Close(file.FilePath, file.SaveJournalWriter);
        file.FileBackend.reset();
        file.RomFsBacking.reset();
        file.FileClosed = true;
        if (!committed) return fail(kFsBackendFailure, "save-commit-failed");
        return reply(kFileCloseResponse, "Close");
    }
    return fail(kFsNotImplemented, "unsupported-file-command");
}

// OpenFileDirectly(archive NCCH 0x2345678A): archive path = {title id u64,
// media u32, reserved u32}; file path = 20 bytes {open type, content index,
// path type, ExeFS name[8]}, all zero = RomFS of content 0. Only the system
// data archives with a built-in replacement exist; the other titles (or
// ExeFS) answer "not found", as Azahar without NAND.
NativeA32HostResult NativeA32CtrHostServices::OpenCtrSystemArchiveRomFs(
    sm3dl::recomp::a32::GuestState& state, NativeA32Memory& memory,
    uint32_t commandBuffer, std::string_view sessionType,
    NativeA32CtrSvcEvent event, const std::array<uint32_t, 12>& words) {
    std::array<uint8_t, 16> archivePath{};
    std::array<uint8_t, 20> filePath{};
    const bool wellFormed =
        words[2] == 2U && words[3] == archivePath.size() &&
        words[4] == 2U && words[5] == filePath.size() &&
        (words[8] & 0xFU) == 2U && (words[8] >> 14U) == words[3] &&
        (words[10] & 0xFU) == 2U && (words[10] >> 14U) == words[5] &&
        memory.ReadBytes(words[9], archivePath) && memory.ReadBytes(words[11], filePath);
    if (!wellFormed) {
        return FailFsRequest(state, memory, commandBuffer, sessionType, event,
                             kFsInvalidPath, "unsupported-ncch-archive-path");
    }
    uint64_t titleId = 0;
    std::memcpy(&titleId, archivePath.data(), sizeof(titleId));
    const bool romfs = std::all_of(filePath.begin(), filePath.end(),
                                   [](uint8_t byte) { return byte == 0U; });
    const auto archive = romfs ? FindCtrSystemArchive(titleId) : std::nullopt;
    if (!archive) {
        return FailFsRequest(state, memory, commandBuffer, sessionType, event,
                             0xC8804464U, romfs ? "ncch-title-not-found" : "ncch-exefs-unsupported");
    }
    auto file = std::make_shared<KernelObject>();
    file->Type = std::string(kCtrSystemArchiveFileType);
    file->FilePath = CtrSystemArchiveFilePath(titleId);
    file->FileOffset = 0U;
    file->FileSize = archive->RomFs.size();
    file->FileOpenMode = 1U;
    file->FileBackend = std::make_shared<NativeA32CtrMemoryFile>(archive->RomFs);
    const uint32_t handle = CreateHandle(file);
    if (handle != 0U &&
        memory.Write32(commandBuffer, kFsOpenFileDirectlyResponse) &&
        memory.Write32(commandBuffer + 4U, kResultSuccess) &&
        memory.Write32(commandBuffer + 8U, kMoveHandleDescriptor) &&
        memory.Write32(commandBuffer + 12U, handle)) {
        if (archive->Substitute) {
            std::fprintf(stderr,
                         "SM3DL_SYSTEM_ARCHIVE title=%016llx: no CHN/KOR/TWN font; "
                         "serving the JPN/EUR/USA substitute (the region's ideographs are missing)\n",
                         static_cast<unsigned long long>(titleId));
        }
        event.Name += ":SystemArchive:" + std::string(archive->Name);
        state.r[0] = kResultSuccess;
        event.Handled = true;
        mSvcEvents.push_back(std::move(event));
        return {NativeA32HostAction::Resume};
    }
    if (handle != 0U) CloseHandle(handle);
    return FailFsRequest(state, memory, commandBuffer, sessionType, event,
                         kFsBackendFailure, "system-archive-open-failed");
}

uint32_t NativeA32CtrHostServices::OpenTitleRomFsFile() {
    if (mConfig.RomFsOverride != nullptr) {
        if (mConfig.RomFsOverride->Size() == 0U) {
            return 0U;
        }
        auto file = std::make_shared<KernelObject>();
        file->Type = "client_session:file:romfs";
        file->FilePath = !mConfig.RomFsImagePath.empty()
                             ? mConfig.RomFsImagePath
                             : (!mConfig.RomFsContentPath.empty()
                                    ? std::filesystem::path(mConfig.RomFsContentPath)
                                    : std::filesystem::path("layered_romfs"));
        file->FileOffset = 0U;
        file->FileSize = mConfig.RomFsOverride->Size();
        file->FileBackend = mConfig.RomFsOverride;
        return CreateHandle(file);
    }
    if (mConfig.RomFsImageSize == 0U ||
        (mConfig.Filesystem == nullptr && mConfig.RomFsImagePath.empty())) {
        return 0U;
    }
    auto file = std::make_shared<KernelObject>();
    file->Type = "client_session:file:romfs";
    file->FileOffset = mConfig.RomFsImageOffset;
    file->FileSize = mConfig.RomFsImageSize;
    bool opened = false;
    if (mConfig.Filesystem != nullptr) {
        file->FilePath = mConfig.RomFsContentPath;
        opened = mConfig.Filesystem->Open(NativeA32CtrFilesystemRoot::Content,
                                          mConfig.RomFsContentPath,
                                          NativeA32CtrFileOpenRead,
                                          &file->FileBackend) &&
                 file->FileBackend != nullptr &&
                 file->FileOffset <= file->FileBackend->Size() &&
                 file->FileSize <= file->FileBackend->Size() - file->FileOffset;
    } else {
        file->FilePath = mConfig.RomFsImagePath;
        file->RomFsBacking = SharedRomFsBacking(file->FilePath);
        opened = true;
    }
    return opened ? CreateHandle(file) : 0U;
}

std::optional<std::vector<uint8_t>> ReadCtrExeFsSection(const std::filesystem::path& directory,
                                                        std::string_view name) {
    if (directory.empty()) return std::nullopt;
    const auto filePath = directory / std::string(name);
    std::error_code error;
    if (!std::filesystem::is_regular_file(filePath, error) || error) return std::nullopt;
    std::ifstream input(filePath, std::ios::binary | std::ios::ate);
    if (!input) return std::nullopt;
    const std::streampos endPos = input.tellg();
    if (endPos < std::streampos(0)) return std::nullopt;
    const size_t size = static_cast<size_t>(endPos);
    std::vector<uint8_t> bytes(size);
    input.seekg(0, std::ios::beg);
    if (!input) return std::nullopt;
    if (size > 0U && !input.read(reinterpret_cast<char*>(bytes.data()),
                                 static_cast<std::streamsize>(size))) {
        return std::nullopt;
    }
    if (input.bad()) return std::nullopt;
    return bytes;
}

std::optional<std::vector<uint8_t>>
NativeA32CtrHostServices::ReadCtrExeFsSection(std::string_view name) const {
    for (const auto& overrideDir : mConfig.ExeFsOverrideDirectories) {
        if (auto bytes = Sm3dlNativeGame::ReadCtrExeFsSection(overrideDir, name); bytes) {
            return bytes;
        }
    }
    return Sm3dlNativeGame::ReadCtrExeFsSection(mConfig.ExeFsDirectory, name);
}

NativeA32HostResult NativeA32CtrHostServices::OpenSelfNcchFile(
    sm3dl::recomp::a32::GuestState& state, NativeA32Memory& memory, uint32_t commandBuffer,
    NativeA32CtrSvcEvent event, uint32_t pathType, uint32_t pathSize, uint32_t pathAddress) {
    // FS:OpenFile reply; an Azahar error returns a null handle.
    const auto reply = [&](uint32_t result, uint32_t handle,
                           const std::string& name) -> NativeA32HostResult {
        if (!memory.Write32(commandBuffer, kFsOpenFileResponse) ||
            !memory.Write32(commandBuffer + 4U, result) ||
            !memory.Write32(commandBuffer + 8U, kMoveHandleDescriptor) ||
            !memory.Write32(commandBuffer + 12U, handle)) {
            if (handle != 0U) CloseHandle(handle);
            return {NativeA32HostAction::Fault, std::nullopt, 0U,
                    "FS:OpenFile(SelfNCCH) reply write failed"};
        }
        state.r[0] = kResultSuccess;
        event.Name += ":OpenFile:SelfNCCH:" + name;
        event.Detail = result;
        event.Handled = true;
        mSvcEvents.push_back(std::move(event));
        return {NativeA32HostAction::Resume};
    };
    std::array<uint8_t, 12> path{};
    if (pathType != 2U || pathSize != path.size() || !memory.ReadBytes(pathAddress, path)) {
        return reply(kFsInvalidPath, 0U, "invalid-path");
    }
    uint32_t type = 0;
    std::memcpy(&type, path.data(), sizeof(type));
    switch (type) {
    case 0U:   // title RomFS
    case 5U: { // update RomFS: with no update installed, the title's own RomFS
               // (Azahar AppLoader_NCCH::ReadUpdateRomFS falls back to the base NCCH).
        const char* const name = type == 0U ? "RomFS" : "UpdateRomFS(base)";
        const uint32_t handle = OpenTitleRomFsFile();
        return handle != 0U ? reply(kResultSuccess, handle, name)
                            : reply(kFsRomFsNotFound, 0U, std::string(name) + ":NotFound");
    }
    case 1U: // .code: Azahar refuses (only through archive 0x2345678E).
        return reply(kFsCommandNotAllowed, 0U, "Code:NotAllowed");
    case 2U: { // ExeFS
        const auto end = std::find(path.begin() + 4, path.end(), uint8_t{0});
        const std::string name(path.begin() + 4, end);
        if (name != "icon" && name != "banner" && name != "logo") {
            return reply(kFsInvalidPath, 0U, "ExeFS:Unknown");
        }
        auto bytes = ReadCtrExeFsSection(name);
        if (!bytes) {
            return reply(kFsExeFsSectionNotFound, 0U, "ExeFS:" + name + ":NotFound");
        }
        auto file = std::make_shared<KernelObject>();
        file->Type = std::string(kExeFsSectionFileType);
        file->FilePath = "exefs/" + name;
        file->FileOffset = 0U;
        file->FileSize = bytes->size();
        file->FileOpenMode = 1U;
        file->FileBackend = std::make_shared<NativeA32CtrOwnedMemoryFile>(std::move(*bytes));
        const uint32_t handle = CreateHandle(file);
        if (handle == 0U) {
            return FailFsRequest(state, memory, commandBuffer, "client_session:fs:USER", event,
                                 kFsBackendFailure, "exefs-handle-failed");
        }
        return reply(kResultSuccess, handle, "ExeFS:" + name);
    }
    default:
        return reply(kFsInvalidPath, 0U, "type=" + std::to_string(type));
    }
}

// SendSyncRequest on a client session of fs:USER.
NativeA32HostResult NativeA32CtrHostServices::HandleFsRequest(
    sm3dl::recomp::a32::GuestState& state, NativeA32Memory& memory,
    NativeA32HostContext& context, std::string_view sessionType,
    uint32_t commandBuffer, NativeA32CtrSvcEvent event) {
    // Validate before opening, creating, deleting, or resizing host files.
    const uint32_t replyBytes = event.Detail == kFsOpenFileRequest ||
                                event.Detail == kFsOpenFileDirectlyRequest ||
                                event.Detail == kFsOpenDirectoryRequest ||
                                event.Detail == kFsOpenArchiveRequest ? 16U : 8U;
    if (!memory.IsWritable(commandBuffer, replyBytes)) {
        return FailFsRequest(state, memory, commandBuffer, sessionType, event,
                             kFsBackendFailure, "unwritable-command-buffer");
    }
    if (event.Detail == kFsInitializeRequest) {
        uint32_t descriptor = 0;
        if (memory.Read32(commandBuffer + 4U, &descriptor) &&
            descriptor == kCallingPidDescriptor &&
            memory.Write32(commandBuffer, kFsInitializeResponse) &&
            memory.Write32(commandBuffer + 4U, kResultSuccess)) {
            state.r[0] = kResultSuccess;
            event.Name += ":Initialize";
            event.Handled = true;
            mSvcEvents.push_back(std::move(event));
            return {NativeA32HostAction::Resume};
        }
    }
    // They only answer success, as in Azahar (fs_user.cpp); some titles call
    // both at boot and fail if they are unimplemented.
    if (event.Detail == kFsInitializeWithSdkVersionRequest) {
        uint32_t descriptor = 0;
        if (memory.Read32(commandBuffer + 8U, &descriptor) &&
            descriptor == kCallingPidDescriptor &&
            memory.Write32(commandBuffer, kFsInitializeWithSdkVersionResponse) &&
            memory.Write32(commandBuffer + 4U, kResultSuccess)) {
            state.r[0] = kResultSuccess;
            event.Name += ":InitializeWithSdkVersion";
            event.Handled = true;
            mSvcEvents.push_back(std::move(event));
            return {NativeA32HostAction::Resume};
        }
    }
    uint32_t priority = 0;
    if (event.Detail == kFsSetPriorityRequest &&
        memory.Read32(commandBuffer + 4U, &priority) &&
        memory.Write32(commandBuffer, kFsSetPriorityResponse) &&
        memory.Write32(commandBuffer + 4U, kResultSuccess)) {
        mFsPriority = priority;
        state.r[0] = kResultSuccess;
        event.Name += ":SetPriority";
        event.Handled = true;
        mSvcEvents.push_back(std::move(event));
        return {NativeA32HostAction::Resume};
    }
    if (event.Detail == kFsGetPriorityRequest &&
        memory.IsWritable(commandBuffer, 12U) &&
        memory.Write32(commandBuffer, kFsGetPriorityResponse) &&
        memory.Write32(commandBuffer + 4U, kResultSuccess) &&
        memory.Write32(commandBuffer + 8U, mFsPriority)) {
        state.r[0] = kResultSuccess;
        event.Name += ":GetPriority";
        event.Handled = true;
        mSvcEvents.push_back(std::move(event));
        return {NativeA32HostAction::Resume};
    }
    if (event.Detail == kFsOpenDirectoryRequest) {
        return OpenFsDirectory(state, memory, sessionType, commandBuffer, std::move(event));
    }
    if (event.Detail == kFsCreateDirectoryRequest) {
        return CreateFsDirectory(state, memory, sessionType, commandBuffer, std::move(event));
    }
    if (event.Detail == kFsDeleteDirectoryRequest) {
        return DeleteFsDirectory(state, memory, sessionType, commandBuffer, std::move(event));
    }
    if (event.Detail == kFsRenameFileRequest) {
        return RenameFsFile(state, memory, sessionType, commandBuffer, std::move(event));
    }
    // GetArchiveResource: Azahar's fixed answer (512-byte sectors, 16 KiB
    // clusters, 8 GiB capacity, all free). IsSdmcDetected/IsSdmcWritable:
    // true, as Azahar's default virtual SD (extdata lives there).
    if (event.Detail == kFsGetArchiveResourceRequest && memory.IsWritable(commandBuffer, 24U) &&
        memory.Write32(commandBuffer, kFsGetArchiveResourceResponse) &&
        memory.Write32(commandBuffer + 4U, kResultSuccess) &&
        memory.Write32(commandBuffer + 8U, 512U) &&
        memory.Write32(commandBuffer + 12U, 0x4000U) &&
        memory.Write32(commandBuffer + 16U, 0x80000U) &&
        memory.Write32(commandBuffer + 20U, 0x80000U)) {
        state.r[0] = kResultSuccess;
        event.Name += ":GetArchiveResource";
        event.Handled = true;
        mSvcEvents.push_back(std::move(event));
        return {NativeA32HostAction::Resume};
    }
    if (event.Detail == kFsGetFreeBytesRequest) {
        uint64_t archiveHandle = 0;
        uint32_t faultAddress = 0;
        if (memory.Read64(commandBuffer + 4U, &archiveHandle, &faultAddress) &&
            memory.IsWritable(commandBuffer, 16U)) {
            const auto archive = std::find_if(
                mArchives.begin(), mArchives.end(),
                [archiveHandle](const ArchiveRecord& record) {
                    return record.Handle == archiveHandle;
                });
            const uint32_t result = archive == mArchives.end()
                                        ? kFsInvalidArchiveHandle
                                        : kResultSuccess;
            uint64_t freeBytes = 0U;
            if (result == kResultSuccess) {
                // Match Azahar's virtual archive free space: 0 for read-only
                // RomFS/SelfNCCH, 32 MiB for SaveData, 1 GiB for SD/extdata.
                if (archive->Id == 3U || archive->Id == 0x2345678AU) {
                    freeBytes = 0U;
                } else if (archive->Id == 4U) {
                    freeBytes = 32ULL * 1024ULL * 1024ULL;
                } else {
                    freeBytes = 1024ULL * 1024ULL * 1024ULL;
                }
            }
            if (memory.Write32(commandBuffer, kFsGetFreeBytesResponse) &&
                memory.Write32(commandBuffer + 4U, result) &&
                memory.Write64(commandBuffer + 8U, freeBytes, &faultAddress)) {
                state.r[0] = kResultSuccess;
                event.Name += ":GetFreeBytes";
                event.Detail = result;
                event.Handled = true;
                mSvcEvents.push_back(std::move(event));
                return {NativeA32HostAction::Resume};
            }
        }
    }
    if ((event.Detail == kFsIsSdmcDetectedRequest || event.Detail == kFsIsSdmcWritableRequest) &&
        memory.IsWritable(commandBuffer, 12U)) {
        const bool detected = event.Detail == kFsIsSdmcDetectedRequest;
        if (memory.Write32(commandBuffer, detected ? kFsIsSdmcDetectedResponse : kFsIsSdmcWritableResponse) &&
            memory.Write32(commandBuffer + 4U, kResultSuccess) && memory.Write32(commandBuffer + 8U, 1U)) {
            state.r[0] = kResultSuccess;
            event.Name += detected ? ":IsSdmcDetected" : ":IsSdmcWritable";
            event.Handled = true;
            mSvcEvents.push_back(std::move(event));
            return {NativeA32HostAction::Resume};
        }
    }
    if (event.Detail == kFsOpenFileDirectlyRequest) {
        std::array<uint32_t, 12> words{};
        bool readable = true;
        for (size_t index = 0; index < words.size(); ++index) {
            readable =
                readable &&
                memory.Read32(commandBuffer + 4U +
                                  static_cast<uint32_t>(index * 4U),
                              &words[index]);
        }
        if (readable) {
            event.Name += ":OpenFileDirectly:archive=0x";
            std::ostringstream request;
            request
                << std::hex << std::setw(8) << std::setfill('0')
                << words[1] << ":archive_path="
                << DescribeLowPath(memory, words[2], words[3], words[9])
                << "(type=" << words[2] << ",size=" << words[3]
                << ",desc=0x" << words[8] << ")"
                << ":file_path="
                << DescribeLowPath(memory, words[4], words[5],
                                   words[11])
                << "(type=" << words[4] << ",size=" << words[5]
                << ",desc=0x" << words[10] << ")"
                << ":mode=0x" << words[6] << ":attrs=0x" << words[7];
            event.Name += request.str();
            uint32_t pathType = 0;
            uint32_t pathReserved0 = 0;
            uint32_t pathReserved1 = 0;
            const bool requestsRomFs =
                words[1] == 3U && words[2] == 1U && words[3] == 1U &&
                words[4] == 2U && words[5] == 12U && words[6] == 1U &&
                (words[8] & 0xFU) == 2U &&
                (words[8] >> 14U) == words[3] &&
                (words[10] & 0xFU) == 2U &&
                (words[10] >> 14U) == words[5] &&
                memory.Read32(words[11], &pathType) &&
                memory.Read32(words[11] + 4U, &pathReserved0) &&
                memory.Read32(words[11] + 8U, &pathReserved1) &&
                // 0: RomFS; 5: update RomFS, the title's own one with no
                // update installed (some titles open it directly at boot).
                (pathType == 0U || pathType == 5U) && pathReserved0 == 0U &&
                pathReserved1 == 0U;
            const bool opensRomFs = requestsRomFs &&
                                    ((mConfig.RomFsOverride != nullptr &&
                                      mConfig.RomFsOverride->Size() != 0U) ||
                                     (mConfig.RomFsImageSize != 0U &&
                                      (mConfig.Filesystem != nullptr ||
                                       !mConfig.RomFsImagePath.empty())));
            if (words[1] == kCtrNcchArchiveId) {
                return OpenCtrSystemArchiveRomFs(state, memory, commandBuffer, sessionType,
                                                 std::move(event), words);
            }
            if (!requestsRomFs) {
                return FailFsRequest(state, memory, commandBuffer, sessionType, event,
                                     kFsInvalidPath, "unsupported-romfs-path");
            }
            if (!opensRomFs) {
                return FailFsRequest(state, memory, commandBuffer, sessionType, event,
                                     0xC8804464U, "romfs-unavailable");
            }
            if (opensRomFs) {
                const uint32_t handle = OpenTitleRomFsFile();
                if (handle != 0U &&
                    memory.Write32(commandBuffer,
                                   kFsOpenFileDirectlyResponse) &&
                    memory.Write32(commandBuffer + 4U,
                                   kResultSuccess) &&
                    memory.Write32(commandBuffer + 8U,
                                   kMoveHandleDescriptor) &&
                    memory.Write32(commandBuffer + 12U, handle)) {
                    state.r[0] = kResultSuccess;
                    event.Handled = true;
                    mSvcEvents.push_back(std::move(event));
                    return {NativeA32HostAction::Resume};
                }
                if (handle != 0U) {
                    CloseHandle(handle);
                }
                return FailFsRequest(state, memory, commandBuffer, sessionType, event,
                                     kFsBackendFailure, "romfs-open-failed");
            }
        }
    }
    if (event.Detail == kFsDeleteFileRequest) {
        uint64_t archiveHandle = 0;
        uint32_t pathType = 0, pathSize = 0, descriptor = 0, pathAddress = 0;
        uint32_t result = kFsInvalidPath;
        const bool readable =
            memory.Read64(commandBuffer + 8U, &archiveHandle, nullptr) &&
            memory.Read32(commandBuffer + 16U, &pathType) &&
            memory.Read32(commandBuffer + 20U, &pathSize) &&
            memory.Read32(commandBuffer + 24U, &descriptor) &&
            memory.Read32(commandBuffer + 28U, &pathAddress) &&
            (descriptor & 0x3FFFU) == 2U && (descriptor >> 14U) == pathSize &&
            memory.IsWritable(commandBuffer, 8U);
        if (readable) {
            const auto archive = std::find_if(mArchives.begin(), mArchives.end(),
                [archiveHandle](const ArchiveRecord& record) {
                    return record.Handle == archiveHandle;
                });
            const auto relative = DecodeArchiveRelativePath(memory, pathType, pathSize, pathAddress);
            if (archive == mArchives.end()) {
                result = kFsInvalidArchiveHandle;
            } else if (relative) {
                bool removed = false;
                bool success = false;
                if (archive->Id == kFsSaveDataArchiveId && mConfig.Filesystem) {
                    success = mConfig.Filesystem->RemoveFile(relative->generic_string(), &removed);
                    if (success && removed) {
                        NoteSaveDataMutation();
                    }
                } else if (IsCtrFolderArchiveId(archive->Id)) {
                    // Lexical containment: with a "sdmc:/..." root, canonical
                    // and weakly_canonical prepend the cwd on devkitA64 and
                    // the file erase answered CommandNotAllowed on the Switch.
                    std::error_code error;
                    const auto target = archive->Root / *relative;
                    if (CtrArchivePathContained(archive->Root, *relative)) {
                        const auto status = std::filesystem::symlink_status(target, error);
                        auto* journal = archive->Id == kFsSaveDataArchiveId ? SaveJournal() : nullptr;
                        if (status.type() == std::filesystem::file_type::not_found &&
                            (!error || error == std::errc::no_such_file_or_directory)) {
                            if (journal != nullptr && journal->HasFile(target)) {
                                if (journal->PrepareDelete(target)) {
                                    removed = true;
                                    success = true;
                                    NoteSaveDataMutation();
                                    if (archive->Id == kFsSaveDataArchiveId) {
                                        mSaveSlotMiisSyncedFromBoot = false;
                                    }
                                }
                            } else {
                                success = true;
                            }
                        } else if (!error && std::filesystem::is_regular_file(status) &&
                                   (journal == nullptr || journal->PrepareDelete(target))) {
                            // The deleted file is kept in <save>-backups (PrepareDelete).
                            removed = std::filesystem::remove(target, error);
                            success = !error;
                            if (removed) {
                                NoteSaveDataMutation();
                            }
                            if (IsCtrExtDataArchiveId(archive->Id)) {
                                InvalidateExtDataCachePath(target);
                            } else if (archive->Id == kFsSaveDataArchiveId) {
                                mSaveSlotMiisSyncedFromBoot = false;
                            }
                        }
                    }
                }
                result = success ? (removed ? kResultSuccess : kFsFileNotFound) : kFsCommandNotAllowed;
            }
        }
        if (memory.Write32(commandBuffer, kFsDeleteFileResponse) &&
            memory.Write32(commandBuffer + 4U, result)) {
            state.r[0] = kResultSuccess;
            event.Name += ":DeleteFile:" + DescribeLowPath(memory, pathType, pathSize, pathAddress);
            event.Detail = result;
            event.Handled = true;
            mSvcEvents.push_back(std::move(event));
            return {NativeA32HostAction::Resume};
        }
    }
    if (event.Detail == kFsCreateFileRequest) {
        uint64_t archiveHandle = 0;
        uint32_t pathType = 0;
        uint32_t pathSize = 0;
        uint32_t attributes = 0;
        uint64_t fileSize = 0;
        uint32_t descriptor = 0;
        uint32_t pathAddress = 0;
        uint32_t faultAddress = 0;
        const bool readable =
            memory.Read64(commandBuffer + 8U, &archiveHandle,
                          &faultAddress) &&
            memory.Read32(commandBuffer + 16U, &pathType) &&
            memory.Read32(commandBuffer + 20U, &pathSize) &&
            memory.Read32(commandBuffer + 24U, &attributes) &&
            memory.Read64(commandBuffer + 28U, &fileSize,
                          &faultAddress) &&
            memory.Read32(commandBuffer + 36U, &descriptor) &&
            memory.Read32(commandBuffer + 40U, &pathAddress) &&
            (descriptor & 0x3FFU) == 2U &&
            (descriptor >> 14U) == pathSize;
        if (readable) {
            const auto archive = std::find_if(
                mArchives.begin(), mArchives.end(),
                [archiveHandle](const ArchiveRecord& record) {
                    return record.Handle == archiveHandle;
                });
            const auto relativePath = DecodeArchiveRelativePath(
                memory, pathType, pathSize, pathAddress);
            uint32_t result = archive == mArchives.end() ? kFsInvalidArchiveHandle : kFsInvalidPath;
            if (archive != mArchives.end() &&
                relativePath.has_value()) {
                result = kFsBackendFailure;
                if (!IsCtrFolderArchiveId(archive->Id))
                    result = kFsCommandNotAllowed;
                else if (fileSize > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) result = kFsOutOfRange;
                else if (mConfig.Filesystem != nullptr) {
                    const std::string logicalPath =
                        relativePath->generic_string();
                    std::shared_ptr<NativeA32CtrFile> existing;
                    if (mConfig.Filesystem->Open(
                            NativeA32CtrFilesystemRoot::Save,
                            logicalPath, NativeA32CtrFileOpenRead,
                            &existing)) {
                        result = kFsFileAlreadyExists;
                    } else if (fileSize <=
                               static_cast<uint64_t>(
                                   std::numeric_limits<
                                       std::int64_t>::max())) {
                        std::shared_ptr<NativeA32CtrFile> created;
                        if (mConfig.Filesystem->Open(
                                NativeA32CtrFilesystemRoot::Save,
                                logicalPath,
                                NativeA32CtrFileOpenRead |
                                    NativeA32CtrFileOpenWrite |
                                    NativeA32CtrFileOpenCreate |
                                    NativeA32CtrFileOpenTruncate,
                                &created) &&
                            created != nullptr &&
                            created->Resize(fileSize)) {
                            result = kResultSuccess;
                        }
                    }
                } else {
                    const auto filePath = archive->Root / *relativePath;
                    auto* journal = archive->Id == kFsSaveDataArchiveId ? SaveJournal() : nullptr;
                    if (journal != nullptr && !journal->Covers(filePath)) journal = nullptr;
                    std::error_code fileError;
                    const bool alreadyExists =
                        journal != nullptr ? journal->HasFile(filePath)
                                           : std::filesystem::exists(filePath, fileError);
                    if (alreadyExists) {
                        result = kFsFileAlreadyExists;
                    } else if (!fileError &&
                               fileSize <=
                                   static_cast<uint64_t>(
                                       std::numeric_limits<
                                           std::int64_t>::max())) {
                        std::ofstream create(filePath,
                                             std::ios::binary |
                                                 std::ios::trunc);
                        if (create.good()) {
                            create.close();
                            std::filesystem::resize_file(
                                filePath, fileSize, fileError);
                            if (!fileError) {
                                NoteSaveDataMutation();
                                if (journal != nullptr) {
                                    journal->NotifyFileCreated(filePath, fileSize);
                                } else if (IsCtrExtDataArchiveId(archive->Id)) {
                                    InvalidateExtDataCachePath(filePath);
                                }
                                result = kResultSuccess;
                            }
                        }
                    }
                }
            }
            if (result != kResultSuccess && result != kFsFileAlreadyExists) {
                event.Name += ":CreateFile:" + DescribeLowPath(memory, pathType, pathSize, pathAddress);
                return FailFsRequest(state, memory, commandBuffer, sessionType, event,
                                     result, "create-file-failed", 0U, fileSize);
            }
            if (memory.Write32(commandBuffer, kFsCreateFileResponse) &&
                memory.Write32(commandBuffer + 4U, result)) {
                state.r[0] = kResultSuccess;
                event.Name += ":CreateFile:" +
                              DescribeLowPath(memory, pathType,
                                              pathSize, pathAddress) +
                              ":size=" + std::to_string(fileSize) +
                              ":attrs=" + std::to_string(attributes);
                event.Detail = result;
                event.Handled = true;
                mSvcEvents.push_back(std::move(event));
                return {NativeA32HostAction::Resume};
            }
        }
    }
    if (event.Detail == kFsOpenFileRequest) {
        uint32_t transaction = 0;
        uint64_t archiveHandle = 0;
        uint32_t pathType = 0;
        uint32_t pathSize = 0;
        uint32_t openMode = 0;
        uint32_t attributes = 0;
        uint32_t descriptor = 0;
        uint32_t pathAddress = 0;
        uint32_t faultAddress = 0;
        const bool readable =
            memory.Read32(commandBuffer + 4U, &transaction) &&
            memory.Read64(commandBuffer + 8U, &archiveHandle,
                          &faultAddress) &&
            memory.Read32(commandBuffer + 16U, &pathType) &&
            memory.Read32(commandBuffer + 20U, &pathSize) &&
            memory.Read32(commandBuffer + 24U, &openMode) &&
            memory.Read32(commandBuffer + 28U, &attributes) &&
            memory.Read32(commandBuffer + 32U, &descriptor) &&
            memory.Read32(commandBuffer + 36U, &pathAddress) &&
            (descriptor & 0x3FFU) == 2U &&
            (descriptor >> 14U) == pathSize;
        if (readable) {
            const auto archive = std::find_if(
                mArchives.begin(), mArchives.end(),
                [archiveHandle](const ArchiveRecord& record) {
                    return record.Handle == archiveHandle;
                });
            if (archive != mArchives.end() && archive->Id == kFsSelfNcchArchiveId) {
                return OpenSelfNcchFile(state, memory, commandBuffer, std::move(event),
                                        pathType, pathSize, pathAddress);
            }
            const auto relativePath = DecodeArchiveRelativePath(
                memory, pathType, pathSize, pathAddress);
            uint32_t result = archive == mArchives.end() ? kFsInvalidArchiveHandle : kFsInvalidPath;
            uint32_t fileSession = 0;
            if (archive != mArchives.end() &&
                relativePath.has_value()) {
                result = kFsFileNotFound;
                const bool establishWritableSaveFile =
                    archive->Id == kFsSaveDataArchiveId &&
                    (openMode & 2U) != 0U;
                if (mConfig.Filesystem != nullptr) {
                    uint32_t backendFlags = 0U;
                    backendFlags |= (openMode & 1U) != 0U
                                        ? NativeA32CtrFileOpenRead
                                        : 0U;
                    backendFlags |= (openMode & 2U) != 0U
                                        ? NativeA32CtrFileOpenWrite
                                        : 0U;
                    backendFlags |= ((openMode & 4U) != 0U ||
                                     establishWritableSaveFile)
                                        ? NativeA32CtrFileOpenCreate
                                        : 0U;
                    auto file = std::make_shared<KernelObject>();
                    file->Type = "client_session:file:savedata";
                    file->FilePath = *relativePath;
                    file->FileOffset = 0;
                    file->FileOpenMode = openMode;
                    if (mConfig.Filesystem->Open(
                            NativeA32CtrFilesystemRoot::Save,
                            relativePath->generic_string(),
                            backendFlags, &file->FileBackend) &&
                        file->FileBackend != nullptr) {
                        file->FileSize = file->FileBackend->Size();
                        fileSession = CreateHandle(file);
                        result = kResultSuccess;
                    }
                } else {
                    const auto filePath = archive->Root / *relativePath;
                    // Bridge Switch / user-supplied Miis into 3DS CFL_DB.dat on demand.
                    if (archive->Id == kFsSharedExtSaveDataArchiveId) {
                        std::string leaf = relativePath->filename().string();
                        std::transform(leaf.begin(), leaf.end(), leaf.begin(), [](unsigned char c) {
                            return static_cast<char>(c >= 'a' && c <= 'z' ? c - 'a' + 'A' : c);
                        });
                        if (leaf == "CFL_DB.DAT") {
                            StarboardCtr::MiiBridge::SetDatabasePath(filePath);
                            if (StarboardCtr::MiiBridge::HasBridgeMiis()) {
                                std::vector<uint8_t> cflBytes;
                                uint64_t cflGen = 0U;
                                if (StarboardCtr::MiiBridge::SyncActiveDatabaseFile(
                                        filePath, nullptr, &cflBytes, &cflGen) &&
                                    !cflBytes.empty()) {
                                    StoreExtDataCacheEntry(filePath, std::move(cflBytes), cflGen);
                                }
                            }
                        }
                    }
                    // Journal before looking at the disk: recovers an
                    // interrupted swap and sees the .sm3dl-new that is not
                    // in place yet (never recreates the empty file over it).
                    auto* journal = archive->Id == kFsSaveDataArchiveId ? SaveJournal() : nullptr;
                    if (journal != nullptr && !journal->Covers(filePath)) journal = nullptr;
                    uint64_t openedSize = 0U;
                    bool haveSize = false;
                    std::error_code fileError;
                    bool exists = false;
                    if (journal != nullptr && journal->TryGetCachedFileSize(filePath, &openedSize)) {
                        exists = true;
                        haveSize = true;
                    } else if (journal == nullptr && IsCtrExtDataArchiveId(archive->Id) &&
                               TryGetExtDataCachedSize(filePath, &openedSize)) {
                        exists = true;
                        haveSize = true;
                    } else {
                        const auto diskPath =
                            journal != nullptr ? journal->ActivePath(filePath) : filePath;
                        exists = std::filesystem::is_regular_file(diskPath, fileError);
                        if (!exists &&
                            fileError == std::errc::no_such_file_or_directory) {
                            fileError.clear();
                        }
                        if (!exists && !fileError &&
                            ((openMode & 4U) != 0U || establishWritableSaveFile)) {
                            std::ofstream create(filePath, std::ios::binary | std::ios::app);
                            exists = create.good();
                            if (exists) {
                                openedSize = 0U;
                                haveSize = true;
                                NoteSaveDataMutation();
                                if (journal != nullptr) {
                                    journal->NotifyFileCreated(filePath, 0U);
                                } else if (IsCtrExtDataArchiveId(archive->Id)) {
                                    InvalidateExtDataCachePath(filePath);
                                }
                            }
                        }
                        if (exists && !fileError && !haveSize) {
                            openedSize = std::filesystem::file_size(diskPath, fileError);
                            haveSize = !fileError;
                        }
                    }
                    if (exists && !fileError && haveSize) {
                        auto file = std::make_shared<KernelObject>();
                        file->Type = "client_session:file:savedata";
                        file->FilePath = filePath;
                        file->FileOffset = 0;
                        file->FileSize = openedSize;
                        file->FileOpenMode = openMode;
                        fileSession = CreateHandle(file);
                        result = kResultSuccess;
                    }
                }
                if (fileSession == 0U &&
                    result == kFsInvalidArchiveHandle) {
                    result = kFsFileNotFound;
                }
            }
            if (memory.Write32(commandBuffer, kFsOpenFileResponse) &&
                memory.Write32(commandBuffer + 4U, result) &&
                memory.Write32(commandBuffer + 8U,
                               kMoveHandleDescriptor) &&
                memory.Write32(commandBuffer + 12U, fileSession)) {
                state.r[0] = kResultSuccess;
                event.Name += ":OpenFile:" +
                              DescribeLowPath(memory, pathType,
                                              pathSize, pathAddress);
                std::ostringstream openDetail;
                openDetail << ":mode=0x" << std::hex << openMode
                           << ":attrs=0x" << attributes;
                event.Name += openDetail.str();
                event.Detail = result;
                event.Handled = true;
                mSvcEvents.push_back(std::move(event));
                return {NativeA32HostAction::Resume};
            }
            if (fileSession != 0U) {
                CloseHandle(fileSession);
            }
        }
    }
    if (event.Detail == kFsOpenArchiveRequest) {
        uint32_t archiveId = 0;
        uint32_t pathType = 0;
        uint32_t pathSize = 0;
        uint32_t descriptor = 0;
        uint32_t pathAddress = 0;
        const bool validStaticBuffer =
            memory.Read32(commandBuffer + 4U, &archiveId) &&
            memory.Read32(commandBuffer + 8U, &pathType) &&
            memory.Read32(commandBuffer + 12U, &pathSize) &&
            memory.Read32(commandBuffer + 16U, &descriptor) &&
            memory.Read32(commandBuffer + 20U, &pathAddress) &&
            (descriptor & 0x3FFU) == 2U &&
            (descriptor >> 14U) == pathSize &&
            memory.IsMapped(pathAddress, pathSize);
        // SDMC: the title's SD folder, created on first open (Azahar opens its
        // virtual SD for any title). Only in the folder backend.
        if (validStaticBuffer && archiveId == kFsSdmcArchiveId && pathType == 1U &&
            mConfig.Filesystem == nullptr && !mConfig.SaveDataDirectory.empty()) {
            event.Name += ":OpenArchive:SDMC";
            const auto directory = CtrSdmcDirectory(mConfig.SaveDataDirectory);
            std::error_code error;
            std::filesystem::create_directories(directory, error);
            if (!std::filesystem::is_directory(directory, error) || error) {
                return FailFsRequest(state, memory, commandBuffer, sessionType, event,
                                     kFsBackendFailure, "sdmc-folder-create-failed");
            }
            const uint64_t archiveHandle = mNextArchiveHandle++;
            mArchives.push_back({archiveHandle, archiveId, directory});
            uint32_t faultAddress = 0;
            if (memory.Write32(commandBuffer, kFsOpenArchiveResponse) &&
                memory.Write32(commandBuffer + 4U, kResultSuccess) &&
                memory.Write64(commandBuffer + 8U, archiveHandle, &faultAddress)) {
                state.r[0] = kResultSuccess;
                event.Handled = true;
                mSvcEvents.push_back(std::move(event));
                return {NativeA32HostAction::Resume};
            }
            mArchives.pop_back();
            return FailFsRequest(state, memory, commandBuffer, sessionType, event,
                                 kFsBackendFailure, "sdmc-reply-failed");
        }
        // ExtSaveData / SharedExtSaveData: only in the folder backend, one
        // folder per (media, id). 0xF000000B (Play Coins) starts with the
        // default gamecoin.dat, as PTM does on the console/Azahar.
        if (validStaticBuffer && IsCtrExtDataArchiveId(archiveId)) {
            const bool shared = archiveId == kFsSharedExtSaveDataArchiveId;
            event.Name += shared ? ":OpenArchive:SharedExtSaveData:" : ":OpenArchive:ExtSaveData:";
            event.Name += DescribeLowPath(memory, pathType, pathSize, pathAddress);
            uint32_t media = 0, low = 0, high = 0;
            if (!ReadExtDataLowPath(memory, pathType, pathSize, pathAddress, &media, &low, &high)) {
                return FailFsRequest(state, memory, commandBuffer, sessionType, event,
                                     kFsInvalidPath, "unsupported-extdata-path");
            }
            if (mConfig.Filesystem != nullptr) {
                return FailFsRequest(state, memory, commandBuffer, sessionType, event,
                                     kFsExtDataNotFound, "extdata-unsupported-on-switch-backend");
            }
            if (mConfig.SaveDataDirectory.empty()) {
                return FailFsRequest(state, memory, commandBuffer, sessionType, event,
                                     kFsExtDataNotFound, "extdata-without-save-directory");
            }
            const auto directory = CtrExtDataDirectory(mConfig.SaveDataDirectory, media, low, high);
            std::error_code error;
            const bool isPlayCoinsShared =
                shared && media == 0U && low == kPlayCoinsExtDataLow && high == 0U;
            if (isPlayCoinsShared) {
                const auto cflPath = directory / "CFL_DB.dat";
                StarboardCtr::MiiBridge::SetDatabasePath(cflPath);
                if (!mPlayCoinsExtDataReady && !std::filesystem::exists(directory, error) && !error) {
                    std::vector<uint8_t> defaultGameCoin;
                    if (!CreateDefaultPlayCoinsExtData(directory, &defaultGameCoin)) {
                        return FailFsRequest(state, memory, commandBuffer, sessionType, event,
                                             kFsBackendFailure, "play-coins-extdata-create-failed");
                    }
                    StoreExtDataCacheEntry(directory / "gamecoin.dat", std::move(defaultGameCoin),
                                           StarboardCtr::MiiBridge::DatabaseWriteGeneration());
                }
                if (StarboardCtr::MiiBridge::HasBridgeMiis()) {
                    std::vector<uint8_t> cflBytes;
                    uint64_t cflGen = 0U;
                    if (StarboardCtr::MiiBridge::SyncActiveDatabaseFile(
                            cflPath, nullptr, &cflBytes, &cflGen) &&
                        !cflBytes.empty()) {
                        StoreExtDataCacheEntry(cflPath, std::move(cflBytes), cflGen);
                    }
                }
            }
            const bool exists = (isPlayCoinsShared && mPlayCoinsExtDataReady) ||
                                (std::filesystem::is_directory(directory, error) && !error);
            const uint32_t result = exists ? kResultSuccess : kFsExtDataNotFound;
            const uint64_t archiveHandle = exists ? mNextArchiveHandle++ : 0U;
            if (exists) mArchives.push_back({archiveHandle, archiveId, directory});
            uint32_t faultAddress = 0;
            if (memory.Write32(commandBuffer, kFsOpenArchiveResponse) &&
                memory.Write32(commandBuffer + 4U, result) &&
                memory.Write64(commandBuffer + 8U, archiveHandle, &faultAddress)) {
                state.r[0] = kResultSuccess;
                if (!exists) event.Name += ":NotFound";
                event.Detail = result;
                event.Handled = true;
                mSvcEvents.push_back(std::move(event));
                return {NativeA32HostAction::Resume};
            }
            if (exists) mArchives.pop_back();
            return FailFsRequest(state, memory, commandBuffer, sessionType, event,
                                 kFsBackendFailure, "extdata-reply-failed");
        }
        // OtherSaveDataPermitted and OtherSaveDataGeneral, as Azahar
        // (archive_other_savedata.cpp): a 12-byte binary path {media, ...};
        // only SD (1) and game card (2) media, and the game card answers
        // GamecardNotInserted. On the SD, the running title's own save is its
        // SaveData archive (Azahar keeps every save on the SD); no other
        // title's save exists here (NotFormatted). Titles may query
        // their own unique ID or another title's unique ID at boot.
        bool ownSaveThroughOtherArchive = false;
        if (validStaticBuffer && (archiveId == kFsOtherSaveDataPermittedArchiveId ||
                                  archiveId == kFsOtherSaveDataGeneralArchiveId)) {
            const bool permitted = archiveId == kFsOtherSaveDataPermittedArchiveId;
            event.Name += permitted ? ":OpenArchive:OtherSaveDataPermitted:" : ":OpenArchive:OtherSaveDataGeneral:";
            event.Name += DescribeLowPath(memory, pathType, pathSize, pathAddress);
            uint32_t words[3] = {};
            const bool binary = pathType == 2U && pathSize == 12U && memory.Read32(pathAddress, &words[0]) &&
                                memory.Read32(pathAddress + 4U, &words[1]) && memory.Read32(pathAddress + 8U, &words[2]);
            uint32_t result = kResultSuccess;
            if (!binary) {
                result = kFsInvalidPath;
            } else if (words[0] != 1U && words[0] != 2U) {
                result = kFsUnsupportedOpenFlags;  // verified on a console (Azahar)
            } else if (words[0] == 2U) {
                result = kFsGamecardNotInserted;
            } else {
                // Permitted: unique id << 8 in 32 bits, as Azahar computes it.
                const uint64_t programId =
                    permitted ? (0x0004000000000000ULL | static_cast<uint32_t>(words[1] << 8U))
                              : (words[1] | (static_cast<uint64_t>(words[2]) << 32U));
                ownSaveThroughOtherArchive = mConfig.TitleId == programId;
                if (!ownSaveThroughOtherArchive) result = kFsNotFormatted;
            }
            if (!ownSaveThroughOtherArchive) {
                uint32_t faultAddress = 0;
                if (memory.Write32(commandBuffer, kFsOpenArchiveResponse) &&
                    memory.Write32(commandBuffer + 4U, result) &&
                    memory.Write64(commandBuffer + 8U, 0U, &faultAddress)) {
                    std::ostringstream resultDetail;
                    resultDetail << ":result=0x" << std::hex << result;
                    event.Name += resultDetail.str();
                    state.r[0] = kResultSuccess;
                    event.Detail = result;
                    event.Handled = true;
                    mSvcEvents.push_back(std::move(event));
                    return {NativeA32HostAction::Resume};
                }
                return FailFsRequest(state, memory, commandBuffer, sessionType, event,
                                     kFsBackendFailure, "other-savedata-reply-failed");
            }
        }
        if (validStaticBuffer &&
            (ownSaveThroughOtherArchive ||
             (archiveId == kFsSaveDataArchiveId && pathType == 1U && pathSize == 1U)) &&
            (mConfig.Filesystem != nullptr ||
             !mConfig.SaveDataDirectory.empty())) {
            bool openedSaveRoot = false;
            if (mConfig.Filesystem != nullptr) {
                openedSaveRoot = mConfig.Filesystem->EnsureSaveRoot();
            } else {
                auto* journal = SaveJournal();
                SyncHostSaveMemosWithJournal(journal);
                if (mSaveRootConfirmed) {
                    openedSaveRoot = true;
                } else {
                    std::error_code directoryError;
                    std::filesystem::create_directories(
                        mConfig.SaveDataDirectory, directoryError);
                    openedSaveRoot = !directoryError;
                }
                // First open in this run: finishes an interrupted swap and
                // moves the uncommitted write out of the save.
                if (openedSaveRoot) {
                    journal->RecoverOnce();
                    if (mConfig.BackupSaveDataOnOpen) journal->PrepareSessionBackup();
                    if (mSaveSlotMiisSyncedFromBoot) {
                        // Boot prewarm already synced GameData.bin before frame 0;
                        // consume once so subsequent in-session opens re-sync writes.
                        mSaveSlotMiisSyncedFromBoot = false;
                    } else {
                        const auto gameDataPath = mConfig.SaveDataDirectory / "GameData.bin";
                        std::vector<uint8_t> cachedGameData;
                        if (journal->TryReadCachedBytes(gameDataPath, &cachedGameData)) {
                            StarboardCtr::MiiBridge::SyncSaveSlotMiisFromBytes(cachedGameData);
                        } else {
                            StarboardCtr::MiiBridge::SyncSaveSlotMiisFromFile(gameDataPath);
                        }
                    }
                }
            }
            if (openedSaveRoot) {
                const uint64_t archiveHandle = mNextArchiveHandle++;
                mArchives.push_back({archiveHandle, kFsSaveDataArchiveId,
                                     mConfig.Filesystem != nullptr
                                         ? std::filesystem::path("save")
                                         : mConfig.SaveDataDirectory});
                uint32_t faultAddress = 0;
                if (memory.Write32(commandBuffer,
                                   kFsOpenArchiveResponse) &&
                    memory.Write32(commandBuffer + 4U,
                                   kResultSuccess) &&
                    memory.Write64(commandBuffer + 8U, archiveHandle,
                                   &faultAddress)) {
                    state.r[0] = kResultSuccess;
                    event.Name += ":OpenArchive:SaveData";
                    event.Detail = archiveId;
                    event.Handled = true;
                    mSvcEvents.push_back(std::move(event));
                    return {NativeA32HostAction::Resume};
                }
                mArchives.pop_back();
            }
            return FailFsRequest(state, memory, commandBuffer, sessionType, event,
                                 kFsBackendFailure, "save-root-open-failed");
        }
        // SelfNCCH: Azahar ignores the path (ArchiveFactory_SelfNCCH::Open).
        if (validStaticBuffer && archiveId == kFsSelfNcchArchiveId) {
            const uint64_t archiveHandle = mNextArchiveHandle++;
            mArchives.push_back({archiveHandle, archiveId, {}});
            uint32_t faultAddress = 0;
            if (memory.Write32(commandBuffer, kFsOpenArchiveResponse) &&
                memory.Write32(commandBuffer + 4U, kResultSuccess) &&
                memory.Write64(commandBuffer + 8U, archiveHandle, &faultAddress)) {
                state.r[0] = kResultSuccess;
                event.Name += ":OpenArchive:SelfNCCH";
                event.Detail = archiveId;
                event.Handled = true;
                mSvcEvents.push_back(std::move(event));
                return {NativeA32HostAction::Resume};
            }
            mArchives.pop_back();
            return FailFsRequest(state, memory, commandBuffer, sessionType, event,
                                 kFsBackendFailure, "selfncch-reply-failed");
        }
        if (validStaticBuffer) {
            std::ostringstream archiveDetail;
            archiveDetail << ":OpenArchive:id=0x" << std::hex << archiveId;
            event.Name += archiveDetail.str();
            return FailFsRequest(state, memory, commandBuffer, sessionType, event,
                                 kFsInvalidPath, "unsupported-archive-path");
        }
    }
    if (event.Detail == kFsControlArchiveRequest) {
        uint64_t archiveHandle = 0;
        uint32_t action = 0;
        uint32_t inputSize = 0;
        uint32_t outputSize = 0;
        uint32_t inputDescriptor = 0;
        uint32_t inputAddress = 0;
        uint32_t outputDescriptor = 0;
        uint32_t outputAddress = 0;
        uint32_t faultAddress = 0;
        const bool readable =
            memory.Read64(commandBuffer + 4U, &archiveHandle,
                          &faultAddress) &&
            memory.Read32(commandBuffer + 12U, &action) &&
            memory.Read32(commandBuffer + 16U, &inputSize) &&
            memory.Read32(commandBuffer + 20U, &outputSize) &&
            memory.Read32(commandBuffer + 24U, &inputDescriptor) &&
            memory.Read32(commandBuffer + 28U, &inputAddress) &&
            memory.Read32(commandBuffer + 32U, &outputDescriptor) &&
            memory.Read32(commandBuffer + 36U, &outputAddress) &&
            inputDescriptor == ((inputSize << 4U) | 0xAU) &&
            outputDescriptor == ((outputSize << 4U) | 0xCU) &&
            memory.IsMapped(inputAddress, inputSize) &&
            memory.IsMapped(outputAddress, outputSize);
        if (readable) {
            const auto archive = std::find_if(
                mArchives.begin(), mArchives.end(),
                [archiveHandle](const ArchiveRecord& record) {
                    return record.Handle == archiveHandle;
                });
            uint32_t result = archive == mArchives.end()
                                  ? kFsInvalidArchiveHandle
                                  : kResultSuccess;
            // ControlArchive on the save (SM3DL calls it when saving): commits
            // the journal's pending writes.
            if (archive != mArchives.end() && archive->Id == kFsSaveDataArchiveId) {
                if (auto* journal = SaveJournal(); journal != nullptr) {
                    if (!journal->CommitAll()) {
                        result = kFsBackendFailure;
                    } else if (!mConfig.SaveDataDirectory.empty()) {
                        const auto gameDataPath = mConfig.SaveDataDirectory / "GameData.bin";
                        std::vector<uint8_t> mirrored;
                        uint32_t readBytes = 0U;
                        bool sinkErr = false;
                        const auto sink = [](void* rawCtx, size_t dstOff,
                                             std::span<const uint8_t> chunk) -> bool {
                            auto* vec = static_cast<std::vector<uint8_t>*>(rawCtx);
                            if (dstOff + chunk.size() > vec->size()) {
                                vec->resize(dstOff + chunk.size());
                            }
                            std::memcpy(vec->data() + dstOff, chunk.data(), chunk.size());
                            return true;
                        };
                        if (journal->ReadFile(gameDataPath, 0U, 65536U, sink, &mirrored, &readBytes, &sinkErr) &&
                            readBytes > 0U) {
                            StarboardCtr::MiiBridge::SyncSaveSlotMiisFromBytes(
                                std::span<const uint8_t>(mirrored.data(), readBytes));
                        }
                    }
                }
            }
            const bool outputInitialized =
                result != kResultSuccess || outputSize == 0U ||
                memory.Fill(outputAddress, outputSize, 0U);
            if (outputInitialized &&
                memory.Write32(commandBuffer,
                               kFsControlArchiveResponse) &&
                memory.Write32(commandBuffer + 4U, result)) {
                state.r[0] = kResultSuccess;
                event.Name += ":ControlArchive:handle=0x";
                std::ostringstream controlDetail;
                controlDetail
                    << std::hex << archiveHandle << ":action=0x"
                    << action << std::dec << ":input=" << inputSize
                    << ":output=" << outputSize << ":result=0x"
                    << std::hex << result;
                event.Name += controlDetail.str();
                event.Detail = result;
                event.Handled = true;
                mSvcEvents.push_back(std::move(event));
                return {NativeA32HostAction::Resume};
            }
        }
    }
    if (event.Detail == kFsCloseArchiveRequest) {
        uint64_t archiveHandle = 0;
        uint32_t faultAddress = 0;
        if (memory.Read64(commandBuffer + 4U, &archiveHandle,
                          &faultAddress)) {
            const auto archive = std::find_if(
                mArchives.begin(), mArchives.end(),
                [archiveHandle](const ArchiveRecord& record) {
                    return record.Handle == archiveHandle;
                });
            const uint32_t result = archive == mArchives.end()
                                        ? kFsInvalidArchiveHandle
                                        : kResultSuccess;
            if (memory.Write32(commandBuffer,
                               kFsCloseArchiveResponse) &&
                memory.Write32(commandBuffer + 4U, result)) {
                if (archive != mArchives.end()) {
                    mArchives.erase(archive);
                }
                state.r[0] = kResultSuccess;
                event.Name += ":CloseArchive:handle=0x";
                std::ostringstream handleDetail;
                handleDetail << std::hex << archiveHandle
                             << ":result=0x" << result;
                event.Name += handleDetail.str();
                event.Detail = result;
                event.Handled = true;
                mSvcEvents.push_back(std::move(event));
                return {NativeA32HostAction::Resume};
            }
        }
    }
    // GetFormatInfo of ExtSaveData/SharedExtSaveData (folder backend): the
    // layout requested in CreateExtSaveData is kept in <folder>.format;
    // extdata without that file (e.g. Play Coins created by the host) answers
    // zeros.
    if (event.Detail == kFsGetFormatInfoRequest && sessionType == "client_session:fs:USER") {
        uint32_t archiveId = 0, pathType = 0, pathSize = 0, descriptor = 0, pathAddress = 0;
        uint32_t media = 0, low = 0, high = 0;
        if (memory.Read32(commandBuffer + 4U, &archiveId) && IsCtrExtDataArchiveId(archiveId) &&
            memory.Read32(commandBuffer + 8U, &pathType) &&
            memory.Read32(commandBuffer + 12U, &pathSize) &&
            memory.Read32(commandBuffer + 16U, &descriptor) &&
            memory.Read32(commandBuffer + 20U, &pathAddress) &&
            (descriptor & 0x3FFU) == 2U && (descriptor >> 14U) == pathSize &&
            ReadExtDataLowPath(memory, pathType, pathSize, pathAddress, &media, &low, &high)) {
            event.Name += ":GetFormatInfo:ExtData:" +
                          DescribeLowPath(memory, pathType, pathSize, pathAddress);
            if (mConfig.Filesystem != nullptr || mConfig.SaveDataDirectory.empty()) {
                return FailFsRequest(state, memory, commandBuffer, sessionType, event,
                                     kFsExtDataNotFound, "extdata-unsupported-on-this-backend");
            }
            const auto directory = CtrExtDataDirectory(mConfig.SaveDataDirectory, media, low, high);
            std::error_code error;
            const bool exists = std::filesystem::is_directory(directory, error) && !error;
            std::array<uint32_t, 4> info{};
            if (exists) {
                std::ifstream input(directory.string() + ".format");
                if (!(input >> info[0] >> info[1] >> info[2] >> info[3])) info = {};
            }
            const uint32_t result = exists ? kResultSuccess : kFsExtDataNotFound;
            bool written = memory.Write32(commandBuffer, kFsGetFormatInfoResponse) &&
                           memory.Write32(commandBuffer + 4U, result);
            for (size_t index = 0; index < info.size(); ++index)
                written = written && memory.Write32(commandBuffer + 8U + 4U * index, info[index]);
            if (written) {
                state.r[0] = kResultSuccess;
                event.Detail = result;
                event.Handled = true;
                mSvcEvents.push_back(std::move(event));
                return {NativeA32HostAction::Resume};
            }
        }
    }
    // CreateExtSaveData (folder backend): ExtSaveDataInfo (u8 media, u8, u16,
    // u64 id, u32), dirs, files, u64 limit, icon size + mapped buffer.
    if (event.Detail == kFsCreateExtSaveDataRequest && sessionType == "client_session:fs:USER") {
        std::array<uint32_t, 12> words{};
        bool readable = true;
        for (size_t index = 0; index < words.size(); ++index)
            readable = readable && memory.Read32(commandBuffer + 4U * index, &words[index]);
        const uint32_t media = words[1] & 0xFFU, low = words[2], high = words[3];
        const uint32_t iconSize = words[9];
        readable = readable && words[10] == ((iconSize << 4U) | 0xAU) &&
                   memory.IsMapped(words[11], iconSize) && iconSize <= 0x10000U;
        if (readable) {
            if (mConfig.Filesystem != nullptr || mConfig.SaveDataDirectory.empty()) {
                return FailFsRequest(state, memory, commandBuffer, sessionType, event,
                                     kFsNotImplemented, "create-extdata-unsupported-on-this-backend");
            }
            const auto directory = CtrExtDataDirectory(mConfig.SaveDataDirectory, media, low, high);
            std::error_code error;
            std::filesystem::create_directories(directory, error);
            std::vector<uint8_t> icon(iconSize);
            bool ok = !error && (iconSize == 0U || memory.ReadBytes(words[11], icon));
            if (ok) {
                const uint64_t sizeLimit = words[7] | (static_cast<uint64_t>(words[8]) << 32U);
                std::ofstream format(directory.string() + ".format", std::ios::trunc);
                format << static_cast<uint32_t>(std::min<uint64_t>(sizeLimit, 0xFFFFFFFFU)) << ' '
                       << words[5] << ' ' << words[6] << " 0\n";
                std::ofstream iconFile(directory.string() + ".icon", std::ios::binary | std::ios::trunc);
                iconFile.write(reinterpret_cast<const char*>(icon.data()),
                               static_cast<std::streamsize>(icon.size()));
                ok = static_cast<bool>(format) && static_cast<bool>(iconFile);
            }
            const uint32_t result = ok ? kResultSuccess : kFsBackendFailure;
            if (memory.Write32(commandBuffer, kFsCreateExtSaveDataResponse) &&
                memory.Write32(commandBuffer + 4U, result) &&
                memory.Write32(commandBuffer + 8U, words[10]) &&
                memory.Write32(commandBuffer + 12U, words[11])) {
                state.r[0] = kResultSuccess;
                std::ostringstream detail;
                detail << ":CreateExtSaveData:media=" << media << ":id=0x" << std::hex
                       << high << '_' << low;
                event.Name += detail.str();
                event.Detail = result;
                event.Handled = true;
                mSvcEvents.push_back(std::move(event));
                return {NativeA32HostAction::Resume};
            }
        }
    }
    // DeleteExtSaveData (folder backend): the folder and its .format/.icon move
    // to <extdata>-backups/delete-<media>-<high>-<low>-<date> instead of being
    // erased; a missing extdata is success, as in Azahar.
    if (event.Detail == kFsDeleteExtSaveDataRequest && sessionType == "client_session:fs:USER") {
        std::array<uint32_t, 5> words{};
        bool readable = memory.IsWritable(commandBuffer, 8U);
        for (size_t index = 0; index < words.size(); ++index)
            readable = readable && memory.Read32(commandBuffer + 4U * index, &words[index]);
        if (readable) {
            if (mConfig.Filesystem != nullptr || mConfig.SaveDataDirectory.empty()) {
                return FailFsRequest(state, memory, commandBuffer, sessionType, event,
                                     kFsNotImplemented, "delete-extdata-unsupported-on-this-backend");
            }
            const uint32_t media = words[1] & 0xFFU, low = words[2], high = words[3];
            const auto directory = CtrExtDataDirectory(mConfig.SaveDataDirectory, media, low, high);
            const auto base = CtrExtDataBaseDirectory(mConfig.SaveDataDirectory);
            char name[48];
            std::snprintf(name, sizeof(name), "delete-%u-%08x-%08x", media, high, low);
            std::filesystem::path aside;
            const bool ok = media <= 1U && CtrMoveDirectoryAside(directory, CtrSaveBackupRoot(base), name,
                                                                 {".format", ".icon"}, &aside);
            if (ok) {
                InvalidateExtDataCacheDirectory(directory);
                if (media == 0U && low == kPlayCoinsExtDataLow && high == 0U) {
                    mPlayCoinsExtDataReady = false;
                }
            }
            if (!aside.empty())
                std::fprintf(stderr, "SM3DL_EXTDATA_DELETE extdata moved to %s\n", aside.string().c_str());
            const uint32_t result = ok ? kResultSuccess : kFsBackendFailure;
            if (memory.Write32(commandBuffer, kFsDeleteExtSaveDataResponse) &&
                memory.Write32(commandBuffer + 4U, result)) {
                state.r[0] = kResultSuccess;
                event.Name += std::string(":DeleteExtSaveData:") + name;
                event.Detail = result;
                event.Handled = true;
                mSvcEvents.push_back(std::move(event));
                return {NativeA32HostAction::Resume};
            }
        }
    }
    // GetFormatInfo / FormatSaveData of the title's own save (Super Mario
    // 3D Land asks whether the save is formatted before opening it and
    // formats it the first time). The format is kept in <save>.format, next to
    // the folder (CtrSaveFormatPath: no trailing slash, never inside the
    // save). The Switch NRO uses this same folder backend on the sdmc.
    // Different from Azahar on purpose: a legacy save (folder with files and
    // without .format, such as a pre-existing Switch save or an imported save)
    // answers a synthesized format instead of NotFormatted, so the game is
    // never led to format; and FormatSaveData moves the folder to
    // <save>-backups/format-<date> instead of deleting it.
    if ((event.Detail == kFsGetFormatInfoRequest ||
         event.Detail == kFsFormatSaveDataRequest) &&
        sessionType == "client_session:fs:USER" && mConfig.Filesystem == nullptr &&
        !mConfig.SaveDataDirectory.empty()) {
        const bool format = event.Detail == kFsFormatSaveDataRequest;
        uint32_t archiveId = 0, pathType = 0, pathSize = 0;
        std::array<uint32_t, 6> values{};  // block size, dirs, files, buckets x2, duplicate
        bool readable = memory.Read32(commandBuffer + 4U, &archiveId) &&
                        memory.Read32(commandBuffer + 8U, &pathType) &&
                        memory.Read32(commandBuffer + 12U, &pathSize);
        for (size_t index = 0; format && index < values.size(); ++index) {
            readable = readable && memory.Read32(commandBuffer + 16U + 4U * index, &values[index]);
        }
        if (readable && archiveId == kFsSaveDataArchiveId && pathType == 1U) {
            const std::filesystem::path formatPath = CtrSaveFormatPath(mConfig.SaveDataDirectory);
            auto* journal = SaveJournal();
            SyncHostSaveMemosWithJournal(journal);
            uint32_t result = kResultSuccess;
            std::array<uint32_t, 4> info{};  // total size, dirs, files, duplicate
            std::error_code error;
            if (format) {
                mCachedSaveFormatInfo.reset();
                mSaveRootConfirmed = false;
                mSaveSlotMiisSyncedFromBoot = false;
                info = {values[0] * 512U, values[1], values[2], values[5] & 0xFFU};
                if (!journal->MoveSaveAsideForFormat()) {
                    result = kFsBackendFailure;  // no safe copy, does not format
                } else {
                    std::filesystem::create_directories(mConfig.SaveDataDirectory, error);
                    std::ofstream output(formatPath, std::ios::trunc);
                    output << info[0] << ' ' << info[1] << ' ' << info[2] << ' ' << info[3] << '\n';
                    if (error || !output) {
                        result = kFsBackendFailure;
                    } else {
                        mSaveRootConfirmed = true;
                        mCachedSaveFormatInfo = info;
                        NoteSaveDataMutation();
                        if (journal != nullptr) {
                            journal->NoteMutation();
                        }
                    }
                }
            } else if (mCachedSaveFormatInfo.has_value()) {
                info = *mCachedSaveFormatInfo;
            } else if (std::ifstream input(formatPath);
                       !(input >> info[0] >> info[1] >> info[2] >> info[3])) {
                if (const auto legacy = CtrLegacySaveFormatInfo(mConfig.SaveDataDirectory)) {
                    info = *legacy;
                    std::fprintf(stderr,
                                 "SM3DL_FS_SAVE_ADOPTED %s without .format: format synthesized "
                                 "(%u bytes, %u directories, %u files)\n",
                                 mConfig.SaveDataDirectory.string().c_str(), info[0], info[1], info[2]);
                } else {
                    result = kFsNotFormatted;
                }
            }
            bool written = memory.Write32(commandBuffer, format ? kFsFormatSaveDataResponse
                                                                : kFsGetFormatInfoResponse) &&
                           memory.Write32(commandBuffer + 4U, result);
            for (size_t index = 0; !format && index < info.size(); ++index) {
                written = written && memory.Write32(commandBuffer + 8U + 4U * index,
                                                    result == kResultSuccess ? info[index] : 0U);
            }
            if (written) {
                state.r[0] = kResultSuccess;
                event.Name += format ? ":FormatSaveData" : ":GetFormatInfo";
                event.Detail = result;
                event.Handled = true;
                mSvcEvents.push_back(std::move(event));
                return {NativeA32HostAction::Resume};
            }
        }
    }
    const uint32_t id = event.Detail >> 16U;
    const bool knownCommand = id == 0x801U || id == 0x802U || id == 0x803U ||
                              id == 0x804U || id == 0x808U || id == 0x80CU ||
                              id == 0x80DU || id == 0x80EU || id == 0x861U;
    return FailFsRequest(state, memory, commandBuffer, sessionType, event,
                         knownCommand ? kInvalidBufferDescriptor : kFsNotImplemented,
                         knownCommand ? "malformed-fs-request" : "unsupported-fs-command");
}

} // namespace Sm3dlNativeGame
