#pragma once

#include "sm3dl_native_a32_ctr_host.h"
#include "starboard_title_hooks.h"

#include <array>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace Sm3dlNativeGame {

// Describes a discovered enabled mod directory under the mods root.
struct CtrModDescriptor {
    std::string Name;
    std::filesystem::path RootDirectory;
    std::filesystem::path RomFsDirectory;  // Empty if <mod>/romfs does not exist.
    std::filesystem::path ExeFsDirectory;  // Empty if <mod>/exefs does not exist.
};

// Build options for DiscoverAndBuildCtrMods / CtrLayeredRomFs.
struct CtrLayeredRomFsBuildOptions {
    std::filesystem::path BaseRomFsPath;
    uint64_t BaseRomFsOffset = 0;
    uint64_t BaseRomFsSize = 0;  // 0 uses the remainder of BaseRomFsPath from BaseRomFsOffset.
    std::filesystem::path ModsDirectory;
    std::filesystem::path ModsConfigPath;  // Optional config/mods.json.
    // Optional low-priority companion RomFS overlay directory (e.g., an active
    // side-by-side code patch's romfs/ directory), applied after BuildVirtualFiles
    // and strictly below user ModsDirectory so user mods always win.
    std::filesystem::path BaseOverlayRomFsDirectory;
    // Optional pre-opened base RomFS file (takes precedence over BaseRomFsPath I/O).
    std::shared_ptr<NativeA32CtrFile> BaseRomFsFile;
    // Optional cached backing file installed on the built CtrLayeredRomFs for
    // runtime BaseRomFs reads (kept separate from BaseRomFsFile so Build() scans
    // sequentially without polluting the runtime block cache while sharing one
    // unified block cache with NativeA32CtrHostServices background warming).
    std::shared_ptr<NativeA32CtrFile> RuntimeBaseRomFsFile;
    // Optional title-provided virtual RomFS overlay builder (applied before user mods).
    std::function<void(const StarboardCtr::TitleRomFsReader& reader,
                       std::vector<StarboardCtr::TitleVirtualRomFsFile>& outFiles)>
        BuildVirtualFiles;
    // Optional fast metadata-only boot RomFS warm planner invoked on the parsed
    // Level-3 tree (zero file payload reads on the boot critical path).
    std::function<void(const StarboardCtr::TitleRomFsReader& reader,
                       std::vector<StarboardCtr::TitleRomFsWarmRange>& outRanges,
                       uint64_t* outSyncPrefixBytes)>
        PlanBootWarmRanges;
    // Optional byte cap for the lazy virtual RomFS buffer LRU cache (0 uses
    // CtrLayeredRomFs::kDefaultLazyBufferCacheMaxBytes).
    uint64_t LazyBufferCacheMaxBytes = 0U;
};

class CtrLayeredRomFs;

// Full discovery result, including ExeFS override directories even when no
// enabled mod overrides any RomFS entries (in which case RomFs is nullptr).
struct CtrLayeredRomFsDiscoveryResult {
    std::shared_ptr<CtrLayeredRomFs> RomFs;
    std::vector<std::filesystem::path> ExeFsOverrideDirectories;  // Highest priority first.
    std::vector<std::string> ActiveModNames;                      // Apply order (lowest -> highest).
    uint64_t Fingerprint = 0;
    std::vector<StarboardCtr::TitleRomFsWarmRange> BootWarmRanges;
    uint64_t BootWarmSyncPrefixBytes = 0U;
};

// Computes the CTR IVFC Level-3 RomFS path hash for a directory or file entry.
uint32_t CalcCtrRomFsPathHash(uint32_t parentOffset, std::u16string_view name) noexcept;

// Computes the standard CTR RomFS hash table bucket count for `entryCount` entries.
uint32_t CalcCtrRomFsHashBucketCount(uint32_t entryCount) noexcept;

// Standard IEEE 802.3 CRC-32 (used for BPS patch validation).
uint32_t CalcCtrCrc32(std::span<const uint8_t> data) noexcept;

// Applies an IPS ("PATCH", 24-bit offsets) or IPS32 ("IPS32", 32-bit offsets)
// binary patch (including RLE records and optional truncation tail) to `source`.
bool ApplyIpsPatch(std::span<const uint8_t> source, std::span<const uint8_t> patch,
                   std::vector<uint8_t>* output, std::string* error = nullptr);

// Applies a BPS ("BPS1") binary patch to `source`, verifying patch, source, and
// target CRC-32 checksums.
bool ApplyBpsPatch(std::span<const uint8_t> source, std::span<const uint8_t> patch,
                   std::vector<uint8_t>* output, std::string* error = nullptr);

// Discovers enabled mods from `modsRoot` and optional `modsConfigPath`.
//
// Priority order (apply order, lowest -> highest; later entries override earlier):
// - When `modsConfigPath` exists as a regular file, reads JSON:
//     * `{"enabled": ["modA", "modB"]}` -> applies modA, then modB (modB wins).
//     * `{"mods": [{"name": "modA", "enabled": true}, ...]}` -> applies enabled
//       entries in listed order (later entry wins).
//     * Optional `"mods_enabled": false` disables all mods.
// - When `modsConfigPath` is empty or does not exist, enables all non-hidden
//   subdirectories of `modsRoot` sorted lexicographically (later entry wins).
std::vector<CtrModDescriptor> DiscoverCtrMods(const std::filesystem::path& modsRoot,
                                              const std::filesystem::path& modsConfigPath = {},
                                              std::string* error = nullptr);

// Collects existing `<mod>/exefs` directories ordered highest priority first
// (reverse of apply order), suitable for NativeA32CtrHostConfig::ExeFsOverrideDirectories.
std::vector<std::filesystem::path>
CollectCtrExeFsOverrideDirectories(const std::vector<CtrModDescriptor>& enabledMods);

// Virtual IVFC Level-3 RomFS backing file that overlays loose mod files,
// sidecar .ips/.bps patches, and .delete markers on top of a base CTR RomFS
// without copying or repacking unmodified file payloads.
//
// Reads in [0, MetadataSize()) are served directly from the rebuilt Level-3
// header/hash/metadata buffer; reads in [MetadataSize(), Size()) are dispatched
// via binary search over 16-byte-aligned extents (base RomFS, host overlay
// files via an 8-slot LRU stream cache, or in-memory patched buffers) with
// alignment padding zero-filled.
class CtrLayeredRomFs final : public NativeA32CtrFile {
  public:
    enum class ExtentSource : uint8_t {
        BaseRomFs,
        HostFile,
        MemoryBuffer,
        LazyMemory,
    };

    struct RomFsExtent {
        uint64_t VirtualOffset = 0;
        uint64_t Length = 0;
        ExtentSource Source = ExtentSource::BaseRomFs;
        uint64_t SourceOffset = 0;  // BaseRomFs: absolute byte offset in base image.
        size_t SourceIndex = 0;     // HostFile / MemoryBuffer index.
    };

    ~CtrLayeredRomFs() override;

    // Builds a layered RomFS directly from explicit options and an already
    // discovered enabled mod list. Returns nullptr without error if no enabled
    // mod contains any romfs/ entries (fast-path bypass).
    static std::shared_ptr<CtrLayeredRomFs>
    Build(const CtrLayeredRomFsBuildOptions& options,
          const std::vector<CtrModDescriptor>& enabledMods,
          std::string* error = nullptr);

    // Same as Build(), also optionally populating `outWarmRanges` and
    // `outWarmSyncPrefixBytes` from options.PlanBootWarmRanges in the same
    // single IVFC Level-3 header parse (even when returning nullptr on bypass).
    static std::shared_ptr<CtrLayeredRomFs>
    BuildWithWarmPlan(const CtrLayeredRomFsBuildOptions& options,
                      const std::vector<CtrModDescriptor>& enabledMods,
                      std::vector<StarboardCtr::TitleRomFsWarmRange>* outWarmRanges,
                      uint64_t* outWarmSyncPrefixBytes,
                      std::string* error = nullptr);

    bool Read(uint64_t offset, std::span<uint8_t> destination,
              uint32_t* returnedSize) override;
    bool Write(uint64_t offset, std::span<const uint8_t> data,
               uint32_t* writtenSize) override;
    bool Resize(uint64_t size) override;
    uint64_t Size() const noexcept override { return mTotalSize; }
    bool NeedsAsyncWarm(uint64_t offset, size_t size,
                        size_t minAsyncBytes) const override;
    bool WarmRange(uint64_t offset, size_t size) override;
    bool PlanPostReadPrefetch(uint64_t readEnd, uint64_t& outOffset,
                              size_t& outSize) const override;

    // FNV-1a-64 fingerprint over active mod names, relative paths, sizes, and mtimes.
    uint64_t Fingerprint() const noexcept { return mFingerprint; }

    // Checks enabled mods' `exefs/<sectionName>` in reverse priority order
    // (highest priority first) for standard ExeFS sections ("icon", "banner", "logo").
    std::optional<std::filesystem::path>
    ResolveExeFsOverride(std::string_view sectionName) const;

    // Existing `<mod>/exefs` directories ordered highest priority first.
    const std::vector<std::filesystem::path>& ExeFsOverrideDirectories() const noexcept {
        return mExeFsOverrideDirectories;
    }

    const std::vector<std::string>& ActiveModNames() const noexcept {
        return mActiveModNames;
    }

    size_t ActiveModCount() const noexcept { return mActiveModNames.size(); }
    size_t OverriddenFileCount() const noexcept { return mOverriddenFileCount; }
    size_t AddedFileCount() const noexcept { return mAddedFileCount; }
    size_t DeletedFileCount() const noexcept { return mDeletedFileCount; }
    size_t PatchedFileCount() const noexcept { return mPatchedFileCount; }
    size_t MetadataSize() const noexcept { return mMetadata.size(); }
    size_t ExtentCount() const noexcept { return mExtents.size(); }
    uint64_t LazyBufferCacheBytes() const noexcept;
    uint64_t LazyBufferCacheMaxBytes() const noexcept { return mLazyBufferCacheMaxBytes; }
    size_t LazyBufferCacheEntryCount() const noexcept;
    void SetLazyPrefetchSettleDelay(std::chrono::milliseconds delay) noexcept;
    std::chrono::milliseconds LazyPrefetchSettleDelay() const noexcept;

    static constexpr size_t kLazyBufferCacheSlots = 32U;
    static constexpr uint64_t kDefaultLazyBufferCacheMaxBytes = 128ULL * 1024ULL * 1024ULL;
    static constexpr size_t kMaxLazyPrefetchNeighbors = 8U;
#if defined(__SWITCH__)
    static constexpr uint32_t kDefaultLazyPrefetchSettleDelayMs = 150U;
#else
    static constexpr uint32_t kDefaultLazyPrefetchSettleDelayMs = 0U;
#endif

  private:
    CtrLayeredRomFs() = default;

    bool ReadBaseRomFsBytes(uint64_t absoluteOffset, std::span<uint8_t> dst);
    bool ReadHostFileBytes(size_t pathIndex, uint64_t fileOffset,
                           std::span<uint8_t> dst);
    bool ReadOrCacheLazyBuffer(size_t generatorIndex, uint64_t expectedLength,
                               uint64_t fileOffset, std::span<uint8_t> dst,
                               bool copyOut, bool isDemandRead,
                               bool triggerPrefetch, uint64_t prefetchEpoch = 0U);
    bool CanAdmitPrefetchLocked(uint64_t incomingBytes, uint64_t prefetchEpoch) const noexcept;
    void EvictLazyBuffersForLocked(uint64_t incomingBytes, bool isDemandRead,
                                   uint64_t prefetchEpoch) noexcept;
    bool EnsureLazyBufferCached(size_t generatorIndex, uint64_t expectedLength,
                                bool triggerPrefetch = true);
    bool ReadLazyMemoryBytes(size_t generatorIndex, uint64_t fileOffset,
                             uint64_t expectedLength, std::span<uint8_t> dst);
    void EnqueueLazyPrefetchFollowers(size_t generatorIndex);
    void LazyPrefetchWorkerMain();

    struct CachedHostStream {
        size_t PathIndex = static_cast<size_t>(-1);
        uint64_t LastUse = 0;
        std::ifstream Stream;
    };
    static constexpr size_t kHostStreamCacheSlots = 8U;

    struct CachedLazyBuffer {
        size_t GeneratorIndex = static_cast<size_t>(-1);
        uint64_t LastUse = 0;
        uint64_t PrefetchEpoch = 0;
        std::vector<uint8_t> Data;
    };

    struct LazyPrefetchMeta {
        uint64_t ExpectedLength = 0U;
        uint32_t Group = 0U;
        uint32_t GroupIndex = 0U;
        uint32_t PositionInGroup = 0U;
        std::vector<size_t> NeighborGenerators;
    };

    struct PrefetchWorkItem {
        size_t GeneratorIndex = 0U;
        uint64_t Epoch = 0U;
    };

    using LazyGeneratorFn = std::function<bool(const StarboardCtr::TitleRomFsReadRangeFn&,
                                               std::vector<uint8_t>&)>;

    std::filesystem::path mBaseRomFsPath;
    std::shared_ptr<NativeA32CtrFile> mBaseRomFsFile;
    std::ifstream mBaseStream;
    std::mutex mBaseStreamMutex;

    std::vector<uint8_t> mMetadata;
    std::vector<RomFsExtent> mExtents;
    uint64_t mTotalSize = 0;

    std::vector<std::filesystem::path> mHostFilePaths;
    std::vector<std::vector<uint8_t>> mMemoryBuffers;
    std::vector<LazyGeneratorFn> mLazyGenerators;
    std::vector<LazyPrefetchMeta> mLazyPrefetchMeta;
    std::vector<std::vector<size_t>> mLazyPrefetchGroups;

    std::array<CachedHostStream, kHostStreamCacheSlots> mHostStreamCache{};
    uint64_t mHostStreamUseCounter = 0;
    std::mutex mHostStreamMutex;

    std::array<CachedLazyBuffer, kLazyBufferCacheSlots> mLazyBufferCache{};
    std::vector<uint8_t> mLazyInFlight;
    uint64_t mLazyBufferUseCounter = 0;
    uint64_t mLazyBufferCacheBytes = 0;
    uint64_t mLazyBufferCacheMaxBytes = kDefaultLazyBufferCacheMaxBytes;
    size_t mLastDemandGenerator = static_cast<size_t>(-1);
    uint64_t mPrefetchEpoch = 0;
    size_t mLastPrefetchSource = static_cast<size_t>(-1);
    mutable std::mutex mLazyBufferMutex;
    std::condition_variable mLazyBufferCv;

    mutable std::mutex mPrefetchMutex;
    std::condition_variable mPrefetchCv;
    std::deque<PrefetchWorkItem> mPrefetchQueue;
    std::chrono::milliseconds mPrefetchSettleDelay{kDefaultLazyPrefetchSettleDelayMs};
    std::chrono::steady_clock::time_point mPrefetchNotBefore{};
    bool mPrefetchStop = false;
    bool mPrefetchStarted = false;
    std::thread mPrefetchThread;

    std::vector<std::string> mActiveModNames;
    std::vector<std::filesystem::path> mExeFsOverrideDirectories;
    uint64_t mFingerprint = 0;
    size_t mOverriddenFileCount = 0;
    size_t mAddedFileCount = 0;
    size_t mDeletedFileCount = 0;
    size_t mPatchedFileCount = 0;
};

// Discovers enabled mods and builds the virtual IVFC Level-3 LayeredFS if any
// enabled mod modifies romfs/. Returns nullptr on fast-path bypass (no romfs/
// mod entries) or on error (check `error`).
std::shared_ptr<CtrLayeredRomFs> DiscoverAndBuildCtrLayeredRomFs(
    const std::filesystem::path& baseRomFsPath, uint64_t baseRomFsOffset,
    uint64_t baseRomFsSize, const std::filesystem::path& modsRoot,
    const std::filesystem::path& modsConfigPath = {},
    std::string* error = nullptr,
    std::vector<std::filesystem::path>* exeFsOverrideDirectoriesOut = nullptr);

// Full discovery + build entrypoint returning both RomFS override (or nullptr
// on fast-path bypass) and ExeFS override directories (even for ExeFS-only mods).
CtrLayeredRomFsDiscoveryResult
DiscoverAndBuildCtrMods(const CtrLayeredRomFsBuildOptions& options,
                        std::string* error = nullptr);

// Parses only the base RomFS IVFC Level-3 metadata (zero payload reads) and
// invokes options.PlanBootWarmRanges to collect priority-ordered byte ranges
// for non-blocking background warming.
bool PlanCtrBootRomFsWarmRanges(
    const CtrLayeredRomFsBuildOptions& options,
    std::vector<StarboardCtr::TitleRomFsWarmRange>& outRanges,
    uint64_t* outSyncPrefixBytes = nullptr,
    std::string* error = nullptr);

} // namespace Sm3dlNativeGame
