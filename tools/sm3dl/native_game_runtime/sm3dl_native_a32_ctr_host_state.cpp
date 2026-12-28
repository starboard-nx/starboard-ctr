// CTR host services: savestate capture and restore of the host service state.
#include "sm3dl_native_a32_ctr_host_internal.h"
#include "sm3dl_native_a32_ctr_system_archives.h"
#include "sm3dl_native_a32_ctr_save_safety.h"

#include <cstdio>
#include <set>

namespace Sm3dlNativeGame {

namespace {

// Portable savestate: files and archives of save/extdata (folder backend)
// are stored relative to the root ("savedata" or "extdata"), not as an absolute
// host path, and rebound to the configured folder on restore (a savestate
// from the PC restores on the Switch). Older states (absolute path) are still
// accepted through the usual path.
std::optional<std::pair<std::string, std::string>> PortableCtrSavePath(
    const std::filesystem::path& saveDirectory, const std::filesystem::path& path) {
    if (saveDirectory.empty() || path.empty()) return std::nullopt;
    const std::pair<const char*, std::filesystem::path> roots[] = {
        {"savedata", CtrLexicalDirectory(saveDirectory)},
        {"extdata", CtrExtDataBaseDirectory(saveDirectory)}};
    for (const auto& [base, root] : roots) {
        if (CtrLexicalDirectory(path) == root)
            return std::make_pair(std::string(base), std::string("."));
        if (CtrPathWithin(root, path))
            return std::make_pair(std::string(base),
                                  path.lexically_normal().lexically_relative(root).generic_string());
    }
    return std::nullopt;
}

std::filesystem::path RebindCtrSavePath(const std::filesystem::path& saveDirectory, const std::string& base,
                                        const std::string& encoded) {
    const std::filesystem::path relative(encoded);
    if (saveDirectory.empty() || relative.empty() || relative.has_root_name() ||
        relative.has_root_directory() ||
        std::any_of(relative.begin(), relative.end(), [](const auto& part) { return part == ".."; })) {
        throw std::runtime_error("relative save path is invalid");
    }
    std::filesystem::path root;
    if (base == "savedata") root = saveDirectory;
    else if (base == "extdata") root = CtrExtDataBaseDirectory(saveDirectory);
    else throw std::runtime_error("relative save path base is unknown");
    return relative == "." ? root : root / relative;
}

constexpr const char* kIncompatibleRomFsSavestateMessage =
    "RomFS layout changed (mods or update); savestate incompatible";

struct ConciseRestoreError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

std::filesystem::path NormalizedAbsolutePath(const std::filesystem::path& path) {
    return std::filesystem::absolute(path).lexically_normal();
}

bool PathIsWithinRoot(const std::filesystem::path& root,
                      const std::filesystem::path& candidate) {
    if (root.empty() || candidate.empty()) {
        return false;
    }
    const auto normalizedRoot = NormalizedAbsolutePath(root);
    const auto normalizedCandidate = NormalizedAbsolutePath(candidate);
    if (normalizedRoot == normalizedCandidate) {
        return true;
    }
    const auto relative =
        normalizedCandidate.lexically_relative(normalizedRoot);
    return !relative.empty() && !relative.is_absolute() &&
           *relative.begin() != "..";
}

bool IsValidCtrKernelFilePath(const NativeA32CtrHostConfig& config,
                              const std::filesystem::path& path) {
    if (path.empty()) {
        return true;
    }
    // Extdata (<save parent>/extdata) as well: with an extdata
    // file open (Play Coins) the restore failed.
    return (!config.RomFsImagePath.empty() &&
            NormalizedAbsolutePath(path) ==
                NormalizedAbsolutePath(config.RomFsImagePath)) ||
           PathIsWithinRoot(config.SaveDataDirectory, path) ||
           (!config.SaveDataDirectory.empty() &&
            PathIsWithinRoot(CtrExtDataBaseDirectory(config.SaveDataDirectory),
                             path));
}

uint64_t QueryBaseRomFsFileSize(const NativeA32CtrHostConfig& config) {
    if (config.Filesystem != nullptr) {
        std::shared_ptr<NativeA32CtrFile> baseFile;
        if (config.Filesystem->Open(NativeA32CtrFilesystemRoot::Content,
                                    config.RomFsContentPath,
                                    NativeA32CtrFileOpenRead, &baseFile) &&
            baseFile != nullptr) {
            return baseFile->Size();
        }
        return 0U;
    }
    if (!config.RomFsImagePath.empty()) {
        std::error_code ec;
        const auto fileSize = std::filesystem::file_size(config.RomFsImagePath, ec);
        if (!ec) {
            return static_cast<uint64_t>(fileSize);
        }
    }
    return 0U;
}

std::shared_ptr<NativeA32CtrFile> ResolveRestoredRomFsBinding(
    const NativeA32CtrHostConfig& config, uint64_t fileOffset,
    uint64_t fileSize, std::filesystem::path& filePath) {
    if (config.RomFsOverride != nullptr && fileOffset == 0U &&
        fileSize == config.RomFsOverride->Size()) {
        return config.RomFsOverride;
    }
    const bool hasBaseRomFs =
        config.Filesystem != nullptr || !config.RomFsImagePath.empty();
    if (hasBaseRomFs) {
        const bool matchesConfiguredImage =
            fileOffset == config.RomFsImageOffset &&
            fileSize == config.RomFsImageSize;
        bool matchesBaseFileFallback = false;
        if (!matchesConfiguredImage && config.RomFsImageOffset == 0U &&
            fileOffset == 0U) {
            const uint64_t baseRomFsFileSize = QueryBaseRomFsFileSize(config);
            matchesBaseFileFallback =
                baseRomFsFileSize != 0U && fileSize == baseRomFsFileSize;
        }
        if (matchesConfiguredImage || matchesBaseFileFallback) {
            // Pre-override savestates (for example from an earlier version
            // before built-in virtual RomFS overlays existed) cache the base
            // RomFS metadata table in guest RAM. Bind their restored file
            // handle to the unmodified base RomFS so existing savestates
            // continue to load cleanly.
            filePath = config.Filesystem != nullptr
                           ? std::filesystem::path(config.RomFsContentPath)
                           : config.RomFsImagePath;
            return nullptr;
        }
    }
    if (fileOffset == 0U && config.ResolveLegacyRomFsOverride != nullptr) {
        if (auto legacy = config.ResolveLegacyRomFsOverride(fileSize);
            legacy != nullptr && legacy->Size() == fileSize) {
            return legacy;
        }
    }
    // The state's RomFS is the layered one of the build that wrote it (mods
    // plus the title's virtual files): a size that no current layout gives
    // means another build's overlay, not a damaged file. Name the sizes so
    // the mismatch can be traced without decoding the state.
    std::fprintf(stderr,
                 "SM3DL_SAVESTATE romfs_mismatch state_offset=%llu state_size=%llu image_offset=%llu "
                 "image_size=%llu base_file_size=%llu override_size=%llu legacy_resolver=%d\n",
                 static_cast<unsigned long long>(fileOffset), static_cast<unsigned long long>(fileSize),
                 static_cast<unsigned long long>(config.RomFsImageOffset),
                 static_cast<unsigned long long>(config.RomFsImageSize),
                 static_cast<unsigned long long>(QueryBaseRomFsFileSize(config)),
                 static_cast<unsigned long long>(config.RomFsOverride != nullptr ? config.RomFsOverride->Size() : 0U),
                 config.ResolveLegacyRomFsOverride != nullptr ? 1 : 0);
    throw ConciseRestoreError(kIncompatibleRomFsSavestateMessage);
}

void ValidateRestoredArchiveRoot(const NativeA32CtrHostConfig& config,
                                 uint32_t archiveId,
                                 const std::filesystem::path& archiveRoot) {
    const auto expectedRoot = config.Filesystem != nullptr
                                  ? std::filesystem::path("save")
                                  : config.SaveDataDirectory;
    // Extdata (folder backend): root <extdata>/<media>/<high id>/<low id>.
    const auto extDataRelative =
        archiveRoot.lexically_normal().lexically_relative(
            CtrExtDataBaseDirectory(config.SaveDataDirectory));
    const bool extDataRoot =
        IsCtrExtDataArchiveId(archiveId) && config.Filesystem == nullptr &&
        !config.SaveDataDirectory.empty() &&
        std::distance(extDataRelative.begin(), extDataRelative.end()) == 3 &&
        std::none_of(extDataRelative.begin(), extDataRelative.end(),
                     [](const auto& part) { return part == ".." || part == "."; });
    // SelfNCCH has no root on the host.
    const bool selfNcch =
        archiveId == kFsSelfNcchArchiveId && archiveRoot.empty();
    if (!extDataRoot && !selfNcch &&
        archiveRoot.lexically_normal() != expectedRoot.lexically_normal()) {
        throw std::runtime_error("archive root is incompatible");
    }
}

} // namespace

struct NativeA32CtrHostServices::RawStateSnapshot {
    struct RawKernelObject {
        uint32_t Id = 0U;
        std::string Type;
        KernelObjectKind Kind = KernelObjectKind::Other;
        KernelServiceKind Service = KernelServiceKind::None;
        std::optional<uint32_t> ThreadId;
        std::optional<uint32_t> OwnerThreadId;
        uint32_t RecursionCount = 0U;
        int64_t AvailableCount = 0;
        uint32_t ResetType = 0U;
        std::filesystem::path FilePath;
        uint64_t FileOffset = 0U;
        uint64_t FileSize = 0U;
        uint32_t FileOpenMode = 0U;
        uint32_t FilePriority = 0U;
        bool FileClosed = false;
        uint64_t SaveJournalWriter = 0U;
        std::shared_ptr<NativeA32CtrFile> FileBackend;
        std::shared_ptr<RomFsBackingFile> RomFsBacking;
        std::optional<uint32_t> MappedAddress;
        int64_t MaximumCount = 0;
        bool TimerArmed = false;
        uint64_t TimerNextTick = 0U;
        uint64_t TimerIntervalTicks = 0U;
    };
    struct RawHandle {
        uint32_t Value = 0U;
        uint32_t ObjectId = 0U;
    };
    struct RawArbiterWaiter {
        uint32_t ArbiterId = 0U;
        uint32_t ThreadId = 0U;
        uint32_t Address = 0U;
    };
    struct RawSyncWaiter {
        std::vector<uint32_t> ObjectIds;
        uint32_t ThreadId = 0U;
        bool WaitAll = false;
        bool SingleObject = false;
        std::optional<uint64_t> DeadlineTick;
    };
    struct RawSleepWaiter {
        uint32_t ThreadId = 0U;
        uint64_t WakeTick = 0U;
    };
    struct RawAptParameter {
        uint32_t Sender = 0U;
        uint32_t Destination = 0U;
        uint32_t Signal = 0U;
        uint32_t ObjectId = 0U;
        std::vector<uint8_t> Buffer;
    };

    bool UsesFolderFilesystem = false;
    std::filesystem::path SaveDataDirectory;
    std::vector<RawKernelObject> Objects;
    std::vector<RawHandle> Handles;
    std::vector<RawArbiterWaiter> ArbiterWaiters;
    std::vector<RawSyncWaiter> SyncWaiters;
    std::vector<RawSleepWaiter> SleepWaiters;
    std::vector<ArchiveRecord> Archives;
    uint16_t NextSlot = 0U;
    uint16_t NextGeneration = 1U;
    uint32_t FallbackPc = 0U;
    sm3dl::recomp::a32::FallbackReason FallbackReason = sm3dl::recomp::a32::FallbackReason::None;
    uint32_t FallbackRawOperation = 0U;
    uint32_t LinearHeapCursor = 0U;
    uint32_t AllocationIndex = 0U;
    std::vector<CtrMemoryRange> MemoryOverrides;
    std::vector<MemoryAlias> MemoryAliases;
    uint64_t NextArchiveHandle = 1U;
    uint64_t SystemTicks = 0U;
    uint64_t NextDateTimeUpdateTick = 0U;
    bool DateTimePublished = false;
    uint32_t AptLockId = 0U;
    uint32_t AptNotificationEventId = 0U;
    uint32_t AptParameterEventId = 0U;
    uint32_t GpuRightOwnerId = 0U;
    uint32_t GspInterruptEventId = 0U;
    uint32_t GspSharedMemoryId = 0U;
    uint32_t GspThreadId = 0U;
    uint32_t GspPriority = 0U;
    uint32_t FsPriority = 0xFFFFFFFFU;
    uint32_t GspPriorityWithRights = 0U;
    std::array<GspScreenState, 2> GspScreens{};
    std::map<uint32_t, uint32_t> GspHardwareRegisters;
    bool LcdForceBlack = true;
    uint32_t AptApplicationId = 0U;
    bool AptWakeupPending = false;
    std::vector<uint8_t> AptCaptureBufferInfo;
    uint32_t AptCpuTimeLimit = 0U;
    uint32_t AptScreenCapturePostPermission = 0U;
    std::optional<RawAptParameter> AptParam;
    AptLibraryApplet AptApplet{};
    std::vector<uint8_t> DspComponent;
    uint16_t DspProgramMask = 0U;
    uint16_t DspDataMask = 0U;
    uint16_t DspSemaphoreMask = 0U;
    uint16_t DspSemaphoreValue = 0U;
    bool DspAudioRunning = false;
    uint64_t NextDspAudioFrameTick = 0U;
    uint32_t PendingDspAudioFrames = 0U;
    std::array<std::array<uint32_t, 8>, 3> DspInterruptEventIds{};
    uint32_t DspSemaphoreEventId = 0U;
    uint32_t Y2rCompletionEventId = 0U;
    CtrServices::Y2rState Y2r{};
    std::array<std::vector<uint8_t>, 8> DspPipeOutput;
    uint32_t HidSharedMemoryId = 0U;
    std::array<uint32_t, 5> HidEventIds{};
    NativeA32CtrHidRuntimeProfile HidRuntimeProfile{};
    uint64_t NextHidPadTick = 0U;
    uint64_t NextHidAccelerometerTick = 0U;
    uint64_t NextHidGyroscopeTick = 0U;
    uint32_t NextHidPadIndex = 0U;
    uint32_t NextHidTouchIndex = 0U;
    uint32_t NextHidAccelerometerIndex = 0U;
    uint32_t NextHidGyroscopeIndex = 0U;
    bool HidScheduleInitialized = false;
    bool HidAccelerometerScheduleInitialized = false;
    bool HidGyroscopeScheduleInitialized = false;
    uint32_t HidAccelerometerEnableCount = 0U;
    uint32_t HidGyroscopeEnableCount = 0U;
    bool NdmSchedulerSuspended = false;
    bool NdmSchedulerRunsInBackground = false;
    bool IncludeIrRst = false;
    uint32_t IrRstSharedMemoryId = 0U;
    uint32_t IrRstEventId = 0U;
    bool IrRstEnabled = false;
    bool IrRstRawCStick = false;
    uint32_t IrRstUpdatePeriodMs = 10U;
    bool IrRstScheduleInitialized = false;
    uint64_t NextIrRstTick = 0U;
    uint32_t NextIrRstIndex = 0U;
    bool IncludeIrUser = false;
    uint32_t IrUserSharedMemoryId = 0U;
    uint32_t IrUserReceiveEventId = 0U;
    uint32_t IrUserSendEventId = 0U;
    uint32_t IrUserConnStatusEventId = 0U;
    uint32_t IrUserRecvMaxPackets = 0U;
    uint32_t IrUserRecvMaxDataSize = 0U;
    uint32_t IrUserRecvBegin = 0U;
    uint32_t IrUserRecvEnd = 0U;
    uint32_t IrUserRecvCount = 0U;
    uint32_t IrUserPollPeriodMs = 10U;
    bool IrUserConnected = false;
    bool IrUserPollingEnabled = false;
    bool IrUserScheduleInitialized = false;
    uint64_t NextIrUserTick = 0U;
    std::vector<uint32_t> KernelTimerIds;
    CtrStickDirectionFilterState CirclePadDirectionState{};
    CtrStickDirectionFilterState CStickDirectionState{};
};

std::shared_ptr<const NativeA32CtrHostServices::RawStateSnapshot>
NativeA32CtrHostServices::CaptureRawStateSnapshot() const {
    auto raw = std::make_shared<RawStateSnapshot>();
    raw->UsesFolderFilesystem = (mConfig.Filesystem == nullptr);
    raw->SaveDataDirectory = mConfig.SaveDataDirectory;

    std::unordered_map<const KernelObject*, uint32_t> objectIds;
    std::vector<const KernelObject*> objects;
    const auto registerObject =
        [&](const std::shared_ptr<KernelObject>& object) -> uint32_t {
            if (!object) {
                return 0U;
            }
            const auto found = objectIds.find(object.get());
            if (found != objectIds.end()) {
                return found->second;
            }
            const uint32_t id = static_cast<uint32_t>(objects.size()) + 1U;
            objectIds.emplace(object.get(), id);
            objects.push_back(object.get());
            return id;
        };
    for (const auto& handle : mHandles) {
        registerObject(handle.Object);
    }
    for (const auto& waiter : mArbiterWaiters) {
        registerObject(waiter.Arbiter);
    }
    for (const auto& waiter : mSynchronizationWaiters) {
        for (const auto& object : waiter.Objects) {
            registerObject(object);
        }
    }
    for (const auto& object :
         {mAptLock, mAptNotificationEvent, mAptParameterEvent, mGpuRightOwner,
          mGspInterruptEvent, mGspSharedMemory, mDspSemaphoreEvent,
          mHidSharedMemory, mIrRstSharedMemory, mIrRstEvent,
          mIrUserSharedMemory, mIrUserReceiveEvent, mIrUserSendEvent,
          mIrUserConnStatusEvent, mY2rCompletionEvent}) {
        registerObject(object);
    }
    if (mAptParameter) {
        registerObject(mAptParameter->Object);
    }
    for (const auto& type : mDspInterruptEvents) {
        for (const auto& object : type) {
            registerObject(object);
        }
    }
    for (const auto& object : mHidEvents) {
        registerObject(object);
    }
    for (const auto& object : mKernelTimers) {
        registerObject(object);
    }
    const auto objectId = [&](const std::shared_ptr<KernelObject>& object) -> uint32_t {
        return object ? objectIds.at(object.get()) : 0U;
    };

    raw->Objects.reserve(objects.size());
    for (size_t index = 0; index < objects.size(); ++index) {
        const auto& obj = *objects[index];
        raw->Objects.push_back({
            static_cast<uint32_t>(index + 1U),
            obj.Type,
            obj.Kind,
            obj.Service,
            obj.ThreadId,
            obj.OwnerThreadId,
            obj.RecursionCount,
            obj.AvailableCount,
            obj.ResetType,
            obj.FilePath,
            obj.FileOffset,
            obj.FileSize,
            obj.FileOpenMode,
            obj.FilePriority,
            obj.FileClosed,
            obj.SaveJournalWriter,
            obj.FileBackend,
            obj.RomFsBacking,
            obj.MappedAddress,
            obj.MaximumCount,
            obj.TimerArmed,
            obj.TimerNextTick,
            obj.TimerIntervalTicks,
        });
    }
    raw->Handles.reserve(mHandles.size());
    for (const auto& handle : mHandles) {
        raw->Handles.push_back({handle.Value, objectId(handle.Object)});
    }
    raw->ArbiterWaiters.reserve(mArbiterWaiters.size());
    for (const auto& waiter : mArbiterWaiters) {
        raw->ArbiterWaiters.push_back({objectId(waiter.Arbiter), waiter.ThreadId, waiter.Address});
    }
    raw->SyncWaiters.reserve(mSynchronizationWaiters.size());
    for (const auto& waiter : mSynchronizationWaiters) {
        RawStateSnapshot::RawSyncWaiter copy;
        copy.ObjectIds.reserve(waiter.Objects.size());
        for (const auto& object : waiter.Objects) {
            copy.ObjectIds.push_back(objectId(object));
        }
        copy.ThreadId = waiter.ThreadId;
        copy.WaitAll = waiter.WaitAll;
        copy.SingleObject = waiter.SingleObject;
        copy.DeadlineTick = waiter.DeadlineTick;
        raw->SyncWaiters.push_back(std::move(copy));
    }
    raw->SleepWaiters.reserve(mSleepWaiters.size());
    for (const auto& waiter : mSleepWaiters) {
        raw->SleepWaiters.push_back({waiter.ThreadId, waiter.WakeTick});
    }
    raw->Archives = mArchives;
    raw->NextSlot = mNextSlot;
    raw->NextGeneration = mNextGeneration;
    raw->FallbackPc = mFallbackPc;
    raw->FallbackReason = mFallbackReason;
    raw->FallbackRawOperation = mFallbackRawOperation;
    raw->LinearHeapCursor = mLinearHeapCursor;
    raw->AllocationIndex = mAllocationIndex;
    raw->MemoryOverrides = mMemoryOverrides;
    raw->MemoryAliases = mMemoryAliases;
    raw->NextArchiveHandle = mNextArchiveHandle;
    raw->SystemTicks = mSystemTicks;
    raw->NextDateTimeUpdateTick = mNextDateTimeUpdateTick;
    raw->DateTimePublished = mDateTimePublished;
    raw->AptLockId = objectId(mAptLock);
    raw->AptNotificationEventId = objectId(mAptNotificationEvent);
    raw->AptParameterEventId = objectId(mAptParameterEvent);
    raw->GpuRightOwnerId = objectId(mGpuRightOwner);
    raw->GspInterruptEventId = objectId(mGspInterruptEvent);
    raw->GspSharedMemoryId = objectId(mGspSharedMemory);
    raw->GspThreadId = mGspThreadId;
    raw->GspPriority = mGspPriority;
    raw->FsPriority = mFsPriority;
    raw->GspPriorityWithRights = mGspPriorityWithRights;
    raw->GspScreens = mGspScreens;
    raw->GspHardwareRegisters = mGspHardwareRegisters;
    raw->LcdForceBlack = mLcdForceBlack;
    raw->AptApplicationId = mAptApplicationId;
    raw->AptWakeupPending = mAptWakeupPending;
    raw->AptCaptureBufferInfo = mAptCaptureBufferInfo;
    raw->AptCpuTimeLimit = mAptCpuTimeLimit;
    raw->AptScreenCapturePostPermission = mAptScreenCapturePostPermission;
    if (mAptParameter) {
        raw->AptParam = RawStateSnapshot::RawAptParameter{
            mAptParameter->Sender,
            mAptParameter->Destination,
            mAptParameter->Signal,
            objectId(mAptParameter->Object),
            mAptParameter->Buffer,
        };
    }
    raw->AptApplet = mAptLibraryApplet;
    raw->DspComponent = mDspComponent;
    raw->DspProgramMask = mDspProgramMask;
    raw->DspDataMask = mDspDataMask;
    raw->DspSemaphoreMask = mDspSemaphoreMask;
    raw->DspSemaphoreValue = mDspSemaphoreValue;
    raw->DspAudioRunning = mDspAudioRunning;
    raw->NextDspAudioFrameTick = mNextDspAudioFrameTick;
    raw->PendingDspAudioFrames = mPendingDspAudioFrames;
    for (size_t t = 0U; t < mDspInterruptEvents.size(); ++t) {
        for (size_t c = 0U; c < mDspInterruptEvents[t].size(); ++c) {
            raw->DspInterruptEventIds[t][c] = objectId(mDspInterruptEvents[t][c]);
        }
    }
    raw->DspSemaphoreEventId = objectId(mDspSemaphoreEvent);
    raw->Y2rCompletionEventId = objectId(mY2rCompletionEvent);
    raw->Y2r = mY2r;
    raw->DspPipeOutput = mDspPipeOutput;
    raw->HidSharedMemoryId = objectId(mHidSharedMemory);
    for (size_t i = 0U; i < mHidEvents.size(); ++i) {
        raw->HidEventIds[i] = objectId(mHidEvents[i]);
    }
    raw->HidRuntimeProfile = mHidRuntimeProfile;
    raw->NextHidPadTick = mNextHidPadTick;
    raw->NextHidAccelerometerTick = mNextHidAccelerometerTick;
    raw->NextHidGyroscopeTick = mNextHidGyroscopeTick;
    raw->NextHidPadIndex = mNextHidPadIndex;
    raw->NextHidTouchIndex = mNextHidTouchIndex;
    raw->NextHidAccelerometerIndex = mNextHidAccelerometerIndex;
    raw->NextHidGyroscopeIndex = mNextHidGyroscopeIndex;
    raw->HidScheduleInitialized = mHidScheduleInitialized;
    raw->HidAccelerometerScheduleInitialized = mHidAccelerometerScheduleInitialized;
    raw->HidGyroscopeScheduleInitialized = mHidGyroscopeScheduleInitialized;
    raw->HidAccelerometerEnableCount = mHidAccelerometerEnableCount;
    raw->HidGyroscopeEnableCount = mHidGyroscopeEnableCount;
    raw->NdmSchedulerSuspended = mNdmSchedulerSuspended;
    raw->NdmSchedulerRunsInBackground = mNdmSchedulerRunsInBackground;
    raw->IncludeIrRst =
        static_cast<bool>(mIrRstSharedMemory) || static_cast<bool>(mIrRstEvent) ||
        mIrRstEnabled || mHidRuntimeProfile.IrRstSamplesWritten != 0U;
    if (raw->IncludeIrRst) {
        raw->IrRstSharedMemoryId = objectId(mIrRstSharedMemory);
        raw->IrRstEventId = objectId(mIrRstEvent);
        raw->IrRstEnabled = mIrRstEnabled;
        raw->IrRstRawCStick = mIrRstRawCStick;
        raw->IrRstUpdatePeriodMs = mIrRstUpdatePeriodMs;
        raw->IrRstScheduleInitialized = mIrRstScheduleInitialized;
        raw->NextIrRstTick = mNextIrRstTick;
        raw->NextIrRstIndex = mNextIrRstIndex;
    }
    raw->IncludeIrUser =
        static_cast<bool>(mIrUserSharedMemory) || static_cast<bool>(mIrUserReceiveEvent) ||
        static_cast<bool>(mIrUserSendEvent) || static_cast<bool>(mIrUserConnStatusEvent) ||
        mIrUserConnected || mIrUserPollingEnabled ||
        mHidRuntimeProfile.IrUserSamplesWritten != 0U;
    if (raw->IncludeIrUser) {
        raw->IrUserSharedMemoryId = objectId(mIrUserSharedMemory);
        raw->IrUserReceiveEventId = objectId(mIrUserReceiveEvent);
        raw->IrUserSendEventId = objectId(mIrUserSendEvent);
        raw->IrUserConnStatusEventId = objectId(mIrUserConnStatusEvent);
        raw->IrUserRecvMaxPackets = mIrUserRecvMaxPackets;
        raw->IrUserRecvMaxDataSize = mIrUserRecvMaxDataSize;
        raw->IrUserRecvBegin = mIrUserRecvBegin;
        raw->IrUserRecvEnd = mIrUserRecvEnd;
        raw->IrUserRecvCount = mIrUserRecvCount;
        raw->IrUserPollPeriodMs = mIrUserPollPeriodMs;
        raw->IrUserConnected = mIrUserConnected;
        raw->IrUserPollingEnabled = mIrUserPollingEnabled;
        raw->IrUserScheduleInitialized = mIrUserScheduleInitialized;
        raw->NextIrUserTick = mNextIrUserTick;
    }
    raw->KernelTimerIds.reserve(mKernelTimers.size());
    for (const auto& timer : mKernelTimers) {
        if (const uint32_t id = objectId(timer); id != 0U) {
            raw->KernelTimerIds.push_back(id);
        }
    }
    raw->CirclePadDirectionState = mCirclePadDirectionState;
    raw->CStickDirectionState = mCStickDirectionState;
    return raw;
}

bool NativeA32CtrHostServices::CanRestoreRawStateSnapshot(
    const RawStateSnapshot& raw) const noexcept {
    if (!mParkedFileReads.empty()) {
        return false;
    }
    const size_t objectCount = raw.Objects.size();
    for (const auto& h : raw.Handles) {
        if (h.ObjectId == 0U || h.ObjectId > objectCount) {
            return false;
        }
    }
    for (const auto& w : raw.SyncWaiters) {
        for (const uint32_t id : w.ObjectIds) {
            if (id == 0U || id > objectCount) {
                return false;
            }
        }
    }
    return true;
}

bool NativeA32CtrHostServices::RestoreRawStateSnapshot(
    const RawStateSnapshot& raw, NativeA32Process& process) {
    if (!CanRestoreRawStateSnapshot(raw)) {
        return false;
    }
    NativeA32CtrHostServices staged(mConfig);
    std::vector<std::shared_ptr<KernelObject>> objects;
    objects.reserve(raw.Objects.size());
    for (const auto& src : raw.Objects) {
        auto obj = std::make_shared<KernelObject>();
        obj->Type = src.Type;
        obj->Kind = src.Kind;
        obj->Service = src.Service;
        obj->ThreadId = src.ThreadId;
        obj->OwnerThreadId = src.OwnerThreadId;
        obj->RecursionCount = src.RecursionCount;
        obj->AvailableCount = src.AvailableCount;
        obj->ResetType = src.ResetType;
        obj->FilePath = src.FilePath;
        obj->FileOffset = src.FileOffset;
        obj->FileSize = src.FileSize;
        obj->FileOpenMode = src.FileOpenMode;
        obj->FilePriority = src.FilePriority;
        obj->FileClosed = src.FileClosed;
        obj->SaveJournalWriter = src.SaveJournalWriter;
        obj->FileBackend = src.FileBackend;
        obj->RomFsBacking = src.RomFsBacking;
        obj->MappedAddress = src.MappedAddress;
        obj->MaximumCount = src.MaximumCount;
        obj->TimerArmed = src.TimerArmed;
        obj->TimerNextTick = src.TimerNextTick;
        obj->TimerIntervalTicks = src.TimerIntervalTicks;
        objects.push_back(std::move(obj));
    }
    const auto resolveObj = [&](uint32_t id) -> std::shared_ptr<KernelObject> {
        if (id == 0U || id > objects.size()) {
            return {};
        }
        return objects[id - 1U];
    };
    staged.mKernelTimers.reserve(raw.KernelTimerIds.size());
    for (const uint32_t id : raw.KernelTimerIds) {
        if (auto timer = resolveObj(id)) {
            staged.mKernelTimers.push_back(std::move(timer));
        }
    }
    staged.mHandles.reserve(raw.Handles.size());
    for (const auto& h : raw.Handles) {
        auto obj = resolveObj(h.ObjectId);
        if (!obj) {
            return false;
        }
        staged.mHandles.push_back({h.Value, std::move(obj)});
    }
    staged.RebuildHandleIndex();
    staged.mArbiterWaiters.reserve(raw.ArbiterWaiters.size());
    for (const auto& w : raw.ArbiterWaiters) {
        staged.mArbiterWaiters.push_back(
            {resolveObj(w.ArbiterId), &process, w.ThreadId, w.Address});
    }
    staged.mSynchronizationWaiters.reserve(raw.SyncWaiters.size());
    for (const auto& w : raw.SyncWaiters) {
        SynchronizationWaiter waiter;
        waiter.Process = &process;
        waiter.ThreadId = w.ThreadId;
        waiter.WaitAll = w.WaitAll;
        waiter.SingleObject = w.SingleObject;
        waiter.DeadlineTick = w.DeadlineTick;
        if (waiter.DeadlineTick.has_value()) {
            ++staged.mTimedSynchronizationWaiters;
        }
        waiter.Objects.reserve(w.ObjectIds.size());
        for (const uint32_t id : w.ObjectIds) {
            auto obj = resolveObj(id);
            if (!obj) {
                return false;
            }
            waiter.Objects.push_back(std::move(obj));
        }
        staged.mSynchronizationWaiters.push_back(std::move(waiter));
    }
    staged.mSleepWaiters.reserve(raw.SleepWaiters.size());
    for (const auto& w : raw.SleepWaiters) {
        staged.mSleepWaiters.push_back({&process, w.ThreadId, w.WakeTick});
    }
    staged.mArchives = raw.Archives;
    staged.mNextSlot = raw.NextSlot;
    staged.mNextGeneration = raw.NextGeneration;
    staged.mFallbackPc = raw.FallbackPc;
    staged.mFallbackReason = raw.FallbackReason;
    staged.mFallbackRawOperation = raw.FallbackRawOperation;
    staged.mLinearHeapCursor = raw.LinearHeapCursor;
    staged.mAllocationIndex = raw.AllocationIndex;
    staged.mMemoryOverrides = raw.MemoryOverrides;
    staged.mMemoryAliases = raw.MemoryAliases;
    staged.mNextArchiveHandle = raw.NextArchiveHandle;
    staged.mSystemTicks = raw.SystemTicks;
    staged.mNextDateTimeUpdateTick = raw.NextDateTimeUpdateTick;
    staged.mDateTimePublished = raw.DateTimePublished;
    staged.mAptLock = resolveObj(raw.AptLockId);
    staged.mAptNotificationEvent = resolveObj(raw.AptNotificationEventId);
    staged.mAptParameterEvent = resolveObj(raw.AptParameterEventId);
    staged.mGpuRightOwner = resolveObj(raw.GpuRightOwnerId);
    staged.mGspInterruptEvent = resolveObj(raw.GspInterruptEventId);
    staged.mGspSharedMemory = resolveObj(raw.GspSharedMemoryId);
    staged.mGspThreadId = raw.GspThreadId;
    staged.mGspPriority = raw.GspPriority;
    staged.mFsPriority = raw.FsPriority;
    staged.mGspPriorityWithRights = raw.GspPriorityWithRights;
    staged.mGspScreens = raw.GspScreens;
    staged.mGspHardwareRegisters = raw.GspHardwareRegisters;
    staged.mLcdForceBlack = raw.LcdForceBlack;
    staged.mAptApplicationId = raw.AptApplicationId;
    staged.mAptWakeupPending = raw.AptWakeupPending;
    staged.mAptCaptureBufferInfo = raw.AptCaptureBufferInfo;
    staged.mAptCpuTimeLimit = raw.AptCpuTimeLimit;
    staged.mAptScreenCapturePostPermission = raw.AptScreenCapturePostPermission;
    if (raw.AptParam.has_value()) {
        staged.mAptParameter = AptParameter{
            raw.AptParam->Sender,
            raw.AptParam->Destination,
            raw.AptParam->Signal,
            resolveObj(raw.AptParam->ObjectId),
            raw.AptParam->Buffer,
        };
    }
    staged.mAptLibraryApplet = raw.AptApplet;
    staged.mDspComponent = raw.DspComponent;
    staged.mDspProgramMask = raw.DspProgramMask;
    staged.mDspDataMask = raw.DspDataMask;
    staged.mDspSemaphoreMask = raw.DspSemaphoreMask;
    staged.mDspSemaphoreValue = raw.DspSemaphoreValue;
    staged.mDspAudioRunning = raw.DspAudioRunning;
    staged.mNextDspAudioFrameTick = raw.NextDspAudioFrameTick;
    staged.mPendingDspAudioFrames = raw.PendingDspAudioFrames;
    for (size_t t = 0U; t < staged.mDspInterruptEvents.size(); ++t) {
        for (size_t c = 0U; c < staged.mDspInterruptEvents[t].size(); ++c) {
            staged.mDspInterruptEvents[t][c] = resolveObj(raw.DspInterruptEventIds[t][c]);
        }
    }
    staged.mDspSemaphoreEvent = resolveObj(raw.DspSemaphoreEventId);
    staged.mY2rCompletionEvent = resolveObj(raw.Y2rCompletionEventId);
    staged.mY2r = raw.Y2r;
    staged.mDspPipeOutput = raw.DspPipeOutput;
    staged.mHidSharedMemory = resolveObj(raw.HidSharedMemoryId);
    for (size_t i = 0U; i < staged.mHidEvents.size(); ++i) {
        staged.mHidEvents[i] = resolveObj(raw.HidEventIds[i]);
    }
    staged.mHidRuntimeProfile = raw.HidRuntimeProfile;
    staged.mNextHidPadTick = raw.NextHidPadTick;
    staged.mNextHidAccelerometerTick = raw.NextHidAccelerometerTick;
    staged.mNextHidGyroscopeTick = raw.NextHidGyroscopeTick;
    staged.mNextHidPadIndex = raw.NextHidPadIndex;
    staged.mNextHidTouchIndex = raw.NextHidTouchIndex;
    staged.mNextHidAccelerometerIndex = raw.NextHidAccelerometerIndex;
    staged.mNextHidGyroscopeIndex = raw.NextHidGyroscopeIndex;
    staged.mHidScheduleInitialized = raw.HidScheduleInitialized;
    staged.mHidAccelerometerScheduleInitialized = raw.HidAccelerometerScheduleInitialized;
    staged.mHidGyroscopeScheduleInitialized = raw.HidGyroscopeScheduleInitialized;
    staged.mHidAccelerometerEnableCount = raw.HidAccelerometerEnableCount;
    staged.mHidGyroscopeEnableCount = raw.HidGyroscopeEnableCount;
    staged.mNdmSchedulerSuspended = raw.NdmSchedulerSuspended;
    staged.mNdmSchedulerRunsInBackground = raw.NdmSchedulerRunsInBackground;
    if (raw.IncludeIrRst) {
        staged.mIrRstSharedMemory = resolveObj(raw.IrRstSharedMemoryId);
        staged.mIrRstEvent = resolveObj(raw.IrRstEventId);
        staged.mIrRstEnabled = raw.IrRstEnabled;
        staged.mIrRstRawCStick = raw.IrRstRawCStick;
        staged.mIrRstUpdatePeriodMs = raw.IrRstUpdatePeriodMs;
        staged.mIrRstScheduleInitialized = raw.IrRstScheduleInitialized;
        staged.mNextIrRstTick = raw.NextIrRstTick;
        staged.mNextIrRstIndex = raw.NextIrRstIndex;
    }
    if (raw.IncludeIrUser) {
        staged.mIrUserSharedMemory = resolveObj(raw.IrUserSharedMemoryId);
        staged.mIrUserReceiveEvent = resolveObj(raw.IrUserReceiveEventId);
        staged.mIrUserSendEvent = resolveObj(raw.IrUserSendEventId);
        staged.mIrUserConnStatusEvent = resolveObj(raw.IrUserConnStatusEventId);
        staged.mIrUserRecvMaxPackets = raw.IrUserRecvMaxPackets;
        staged.mIrUserRecvMaxDataSize = raw.IrUserRecvMaxDataSize;
        staged.mIrUserRecvBegin = raw.IrUserRecvBegin;
        staged.mIrUserRecvEnd = raw.IrUserRecvEnd;
        staged.mIrUserRecvCount = raw.IrUserRecvCount;
        staged.mIrUserPollPeriodMs = raw.IrUserPollPeriodMs;
        staged.mIrUserConnected = raw.IrUserConnected;
        staged.mIrUserPollingEnabled = raw.IrUserPollingEnabled;
        staged.mIrUserScheduleInitialized = raw.IrUserScheduleInitialized;
        staged.mNextIrUserTick = raw.NextIrUserTick;
    }
    staged.mCirclePadDirectionState = raw.CirclePadDirectionState;
    staged.mCStickDirectionState = raw.CStickDirectionState;
    staged.mRuntimeProfile = mRuntimeProfile;
    staged.mStubServiceCallCounts = std::move(mStubServiceCallCounts);
    staged.mDormantMappings = std::move(mDormantMappings);
    staged.mRomFsWarmWorker = std::move(mRomFsWarmWorker);
    staged.mSharedRomFsBackings = std::move(mSharedRomFsBackings);
    staged.mExtDataFileCache = std::move(mExtDataFileCache);
    staged.mSaveJournal = std::move(mSaveJournal);
    staged.mSoftwareKeyboardHandler = std::move(mSoftwareKeyboardHandler);
    staged.mGspDmaScratch = std::move(mGspDmaScratch);
    staged.mGspSyncCommandListScratch = std::move(mGspSyncCommandListScratch);
    staged.mInteractiveMiiSelectorEnabled = mInteractiveMiiSelectorEnabled;
    staged.mObservedSaveRestoreGen = mObservedSaveRestoreGen;
    staged.mSaveMutationGeneration = mSaveMutationGeneration;
    staged.mSaveRootConfirmed = mSaveRootConfirmed;
    staged.mSaveSlotMiisSyncedFromBoot = mSaveSlotMiisSyncedFromBoot;
    staged.mPlayCoinsExtDataReady = mPlayCoinsExtDataReady;
    staged.mBootRomFsWarmDeferred = mBootRomFsWarmDeferred;
    staged.mBootRomFsWarmFastMode = mBootRomFsWarmFastMode;
    staged.mCachedSaveFormatInfo = mCachedSaveFormatInfo;
    *this = std::move(staged);
    return true;
}

nlohmann::json NativeA32CtrHostServices::EncodeRawStateSnapshot(
    const RawStateSnapshot& raw) {
    nlohmann::json encodedObjects = nlohmann::json::array();
    for (const auto& object : raw.Objects) {
        auto& encodedObject = encodedObjects.emplace_back(nlohmann::json{
            {"id", object.Id},
            {"type", object.Type},
            {"thread_id", object.ThreadId.has_value()
                              ? nlohmann::json(*object.ThreadId)
                              : nlohmann::json(nullptr)},
            {"owner_thread_id", object.OwnerThreadId.has_value()
                                    ? nlohmann::json(*object.OwnerThreadId)
                                    : nlohmann::json(nullptr)},
            {"recursion_count", object.RecursionCount},
            {"available_count", object.AvailableCount},
            {"reset_type", object.ResetType},
            {"file_path", object.FilePath.string()},
            {"file_offset", object.FileOffset},
            {"file_size", object.FileSize},
            {"file_open_mode", object.FileOpenMode},
            {"file_closed", object.FileClosed},
            {"mapped_address", object.MappedAddress.has_value()
                                   ? nlohmann::json(*object.MappedAddress)
                                   : nlohmann::json(nullptr)},
        });
        if (raw.UsesFolderFilesystem &&
            (object.Type == "client_session:file:savedata" || object.Type == kFsDirectoryType)) {
            if (const auto portable = PortableCtrSavePath(raw.SaveDataDirectory, object.FilePath)) {
                encodedObject["file_path"] = portable->second;
                encodedObject["file_path_base"] = portable->first;
            }
            if (object.SaveJournalWriter != 0U) {
                encodedObject["save_journal_writer"] = object.SaveJournalWriter;
            }
        }
        if (object.FilePriority != 0U) {
            encodedObject["file_priority"] = object.FilePriority;
        }
        if (object.MaximumCount != 0) {
            encodedObject["maximum_count"] = object.MaximumCount;
        }
        if (object.Type.starts_with("timer:")) {
            encodedObject["timer_armed"] = object.TimerArmed;
            encodedObject["timer_next_tick"] = object.TimerNextTick;
            encodedObject["timer_interval_ticks"] = object.TimerIntervalTicks;
        }
    }
    nlohmann::json handles = nlohmann::json::array();
    for (const auto& handle : raw.Handles) {
        handles.push_back({{"value", handle.Value}, {"object", handle.ObjectId}});
    }
    nlohmann::json arbiterWaiters = nlohmann::json::array();
    for (const auto& waiter : raw.ArbiterWaiters) {
        arbiterWaiters.push_back({
            {"arbiter", waiter.ArbiterId},
            {"thread_id", waiter.ThreadId},
            {"address", waiter.Address},
        });
    }
    nlohmann::json synchronizationWaiters = nlohmann::json::array();
    for (const auto& waiter : raw.SyncWaiters) {
        nlohmann::json waiterObjects = nlohmann::json::array();
        for (const uint32_t objId : waiter.ObjectIds) {
            waiterObjects.push_back(objId);
        }
        auto& encodedWaiter = synchronizationWaiters.emplace_back(nlohmann::json{
            {"objects", std::move(waiterObjects)},
            {"thread_id", waiter.ThreadId},
            {"wait_all", waiter.WaitAll},
        });
        if (waiter.SingleObject) {
            encodedWaiter["single_object"] = true;
        }
        if (waiter.DeadlineTick.has_value()) {
            encodedWaiter["deadline_tick"] = *waiter.DeadlineTick;
        }
    }
    nlohmann::json sleepWaiters = nlohmann::json::array();
    for (const auto& waiter : raw.SleepWaiters) {
        sleepWaiters.push_back({
            {"thread_id", waiter.ThreadId},
            {"wake_tick", waiter.WakeTick},
        });
    }
    nlohmann::json archives = nlohmann::json::array();
    for (const auto& archive : raw.Archives) {
        auto& encodedArchive = archives.emplace_back(nlohmann::json{
            {"handle", archive.Handle},
            {"id", archive.Id},
            {"root", archive.Root.string()},
        });
        if (raw.UsesFolderFilesystem) {
            if (const auto portable = PortableCtrSavePath(raw.SaveDataDirectory, archive.Root)) {
                encodedArchive["root"] = portable->second;
                encodedArchive["root_base"] = portable->first;
            }
        }
    }
    nlohmann::json screens = nlohmann::json::array();
    for (const auto& screen : raw.GspScreens) {
        nlohmann::json slots = nlohmann::json::array();
        for (const auto& slot : screen.Slots) {
            slots.push_back({
                {"address_left", slot.AddressLeft},
                {"address_right", slot.AddressRight},
                {"stride", slot.Stride},
                {"format", slot.Format},
                {"configured", slot.Configured},
            });
        }
        screens.push_back({{"slots", std::move(slots)},
                           {"shown_buffer", screen.ShownBuffer}});
    }
    nlohmann::json dspInterruptEvents = nlohmann::json::array();
    for (const auto& type : raw.DspInterruptEventIds) {
        nlohmann::json channels = nlohmann::json::array();
        for (const uint32_t objId : type) {
            channels.push_back(objId);
        }
        dspInterruptEvents.push_back(std::move(channels));
    }
    nlohmann::json dspPipeOutput = nlohmann::json::array();
    for (const auto& pipe : raw.DspPipeOutput) {
        dspPipeOutput.push_back(nlohmann::json::binary(pipe));
    }
    nlohmann::json hidEvents = nlohmann::json::array();
    for (const uint32_t objId : raw.HidEventIds) {
        hidEvents.push_back(objId);
    }

    nlohmann::json encoded{
        {"format", "sm3dl_native_a32_ctr_host_state_v1"},
        {"kernel_objects", std::move(encodedObjects)},
        {"handles", std::move(handles)},
        {"arbiter_waiters", std::move(arbiterWaiters)},
        {"synchronization_waiters", std::move(synchronizationWaiters)},
        {"sleep_waiters", std::move(sleepWaiters)},
        {"archives", std::move(archives)},
        {"next_slot", raw.NextSlot},
        {"next_generation", raw.NextGeneration},
        {"fallback_pc", raw.FallbackPc},
        {"fallback_reason", static_cast<uint32_t>(raw.FallbackReason)},
        {"fallback_raw_operation", raw.FallbackRawOperation},
        {"linear_heap_cursor", raw.LinearHeapCursor},
        {"allocation_index", raw.AllocationIndex},
        {"memory_overrides",
         [&] {
             nlohmann::json ranges = nlohmann::json::array();
             for (const auto& range : raw.MemoryOverrides) {
                 ranges.push_back({range.BaseAddress, range.Size, range.Permissions, range.State});
             }
             return ranges;
         }()},
        {"memory_aliases",
         [&] {
             nlohmann::json aliases = nlohmann::json::array();
             for (const auto& alias : raw.MemoryAliases) {
                 aliases.push_back({alias.Target, alias.Source, alias.Size});
             }
             return aliases;
         }()},
        {"next_archive_handle", raw.NextArchiveHandle},
        {"system_ticks", raw.SystemTicks},
        {"apt_lock", raw.AptLockId},
        {"apt_notification_event", raw.AptNotificationEventId},
        {"apt_parameter_event", raw.AptParameterEventId},
        {"gpu_right_owner", raw.GpuRightOwnerId},
        {"gsp_interrupt_event", raw.GspInterruptEventId},
        {"gsp_shared_memory", raw.GspSharedMemoryId},
        {"gsp_thread_id", raw.GspThreadId},
        {"gsp_priority", raw.GspPriority},
        {"fs_priority", raw.FsPriority},
        {"gsp_priority_with_rights", raw.GspPriorityWithRights},
        {"gsp_screens", std::move(screens)},
        {"lcd_force_black", raw.LcdForceBlack},
        {"apt_application_id", raw.AptApplicationId},
        {"apt_wakeup_pending", raw.AptWakeupPending},
        {"apt_capture_buffer_info", raw.AptCaptureBufferInfo},
        {"apt_cpu_time_limit", raw.AptCpuTimeLimit},
        {"apt_screen_capture_post_permission", raw.AptScreenCapturePostPermission},
        {"apt_parameter",
         raw.AptParam
             ? nlohmann::json{{"sender", raw.AptParam->Sender},
                              {"destination", raw.AptParam->Destination},
                              {"signal", raw.AptParam->Signal},
                              {"object", raw.AptParam->ObjectId},
                              {"buffer", nlohmann::json::binary(raw.AptParam->Buffer)}}
             : nlohmann::json(nullptr)},
        {"apt_library_applet", [&] {
             nlohmann::json applet{{"applet_id", raw.AptApplet.AppletId},
                                   {"parent", raw.AptApplet.Parent},
                                   {"registered", raw.AptApplet.Registered},
                                   {"loaded", raw.AptApplet.Loaded}};
             if (raw.AptApplet.AwaitingCallback) {
                 applet["awaiting_callback"] = true;
                 applet["text_address"] = raw.AptApplet.TextAddress;
             }
             return applet;
         }()},
        {"dsp_component", nlohmann::json::binary(raw.DspComponent)},
        {"dsp_program_mask", raw.DspProgramMask},
        {"dsp_data_mask", raw.DspDataMask},
        {"dsp_semaphore_mask", raw.DspSemaphoreMask},
        {"dsp_semaphore_value", raw.DspSemaphoreValue},
        {"dsp_audio_running", raw.DspAudioRunning},
        {"next_dsp_audio_frame_tick", raw.NextDspAudioFrameTick},
        {"pending_dsp_audio_frames", raw.PendingDspAudioFrames},
        {"dsp_interrupt_events", std::move(dspInterruptEvents)},
        {"dsp_semaphore_event", raw.DspSemaphoreEventId},
        {"y2r_completion_event", raw.Y2rCompletionEventId},
        {"y2r", {{"input", raw.Y2r.Input}, {"output", raw.Y2r.Output},
                 {"rotation", raw.Y2r.Rotation}, {"tiled", raw.Y2r.Tiled},
                 {"width", raw.Y2r.Width}, {"height", raw.Y2r.Height},
                 {"alpha", raw.Y2r.Alpha}, {"spatial_dither", raw.Y2r.SpatialDither},
                 {"temporal_dither", raw.Y2r.TemporalDither}, {"interrupt", raw.Y2r.Interrupt},
                 {"coefficients", raw.Y2r.Coefficients}, {"weights", raw.Y2r.DitherWeights},
                 {"buffers", raw.Y2r.Buffers}}},
        {"dsp_pipe_output", std::move(dspPipeOutput)},
        {"hid_shared_memory", raw.HidSharedMemoryId},
        {"hid_events", std::move(hidEvents)},
        {"hid_runtime_profile",
         {{"shared_memory_mapped", raw.HidRuntimeProfile.SharedMemoryMapped},
          {"samples_written", raw.HidRuntimeProfile.SamplesWritten},
          {"accelerometer_samples_written",
           raw.HidRuntimeProfile.AccelerometerSamplesWritten},
          {"gyroscope_samples_written",
           raw.HidRuntimeProfile.GyroscopeSamplesWritten},
          {"event_batches_signaled", raw.HidRuntimeProfile.EventBatchesSignaled},
          {"last_sample_tick", raw.HidRuntimeProfile.LastSampleTick},
          {"last_buttons", raw.HidRuntimeProfile.LastButtons},
          {"last_additions", raw.HidRuntimeProfile.LastAdditions},
          {"last_removals", raw.HidRuntimeProfile.LastRemovals},
          {"last_circle_pad_x", raw.HidRuntimeProfile.LastCirclePadX},
          {"last_circle_pad_y", raw.HidRuntimeProfile.LastCirclePadY},
          {"last_accelerometer", raw.HidRuntimeProfile.LastAccelerometer},
          {"last_gyroscope", raw.HidRuntimeProfile.LastGyroscope},
          {"next_pad_index", raw.HidRuntimeProfile.NextPadIndex},
          {"next_accelerometer_index",
           raw.HidRuntimeProfile.NextAccelerometerIndex},
          {"next_gyroscope_index", raw.HidRuntimeProfile.NextGyroscopeIndex}}},
        {"next_hid_pad_tick", raw.NextHidPadTick},
        {"next_hid_accelerometer_tick", raw.NextHidAccelerometerTick},
        {"next_hid_gyroscope_tick", raw.NextHidGyroscopeTick},
        {"next_hid_pad_index", raw.NextHidPadIndex},
        {"next_hid_touch_index", raw.NextHidTouchIndex},
        {"next_hid_accelerometer_index", raw.NextHidAccelerometerIndex},
        {"next_hid_gyroscope_index", raw.NextHidGyroscopeIndex},
        {"hid_schedule_initialized", raw.HidScheduleInitialized},
        {"hid_accelerometer_schedule_initialized",
         raw.HidAccelerometerScheduleInitialized},
        {"hid_gyroscope_schedule_initialized",
         raw.HidGyroscopeScheduleInitialized},
        {"hid_accelerometer_enable_count", raw.HidAccelerometerEnableCount},
        {"hid_gyroscope_enable_count", raw.HidGyroscopeEnableCount},
        {"ndm_scheduler_suspended", raw.NdmSchedulerSuspended},
        {"ndm_scheduler_runs_in_background", raw.NdmSchedulerRunsInBackground},
    };
    if (raw.IncludeIrRst) {
        encoded["ir_rst"] = {
            {"shared_memory", raw.IrRstSharedMemoryId},
            {"event", raw.IrRstEventId},
            {"enabled", raw.IrRstEnabled},
            {"raw_c_stick", raw.IrRstRawCStick},
            {"update_period_ms", raw.IrRstUpdatePeriodMs},
            {"schedule_initialized", raw.IrRstScheduleInitialized},
            {"next_tick", raw.NextIrRstTick},
            {"next_index", raw.NextIrRstIndex},
            {"samples_written", raw.HidRuntimeProfile.IrRstSamplesWritten},
            {"last_buttons", raw.HidRuntimeProfile.LastIrRstButtons},
            {"last_c_stick_x", raw.HidRuntimeProfile.LastCStickX},
            {"last_c_stick_y", raw.HidRuntimeProfile.LastCStickY},
        };
    }
    if (raw.IncludeIrUser) {
        encoded["ir_user"] = {
            {"shared_memory", raw.IrUserSharedMemoryId},
            {"receive_event", raw.IrUserReceiveEventId},
            {"send_event", raw.IrUserSendEventId},
            {"conn_status_event", raw.IrUserConnStatusEventId},
            {"recv_max_packets", raw.IrUserRecvMaxPackets},
            {"recv_max_data_size", raw.IrUserRecvMaxDataSize},
            {"recv_begin", raw.IrUserRecvBegin},
            {"recv_end", raw.IrUserRecvEnd},
            {"recv_count", raw.IrUserRecvCount},
            {"poll_period_ms", raw.IrUserPollPeriodMs},
            {"connected", raw.IrUserConnected},
            {"polling_enabled", raw.IrUserPollingEnabled},
            {"schedule_initialized", raw.IrUserScheduleInitialized},
            {"next_tick", raw.NextIrUserTick},
            {"samples_written", raw.HidRuntimeProfile.IrUserSamplesWritten},
        };
    }
    return encoded;
}

nlohmann::json NativeA32CtrHostServices::CaptureState() const {
    return EncodeRawStateSnapshot(*CaptureRawStateSnapshot());
}

bool NativeA32CtrHostServices::ValidateSavestateCompatibility(
    const nlohmann::json& state, std::string* error) const {
    try {
        if (!state.is_object() || state.value("format", std::string{}) !=
                                      "sm3dl_native_a32_ctr_host_state_v1") {
            if (error != nullptr) {
                *error = "native CTR host state format is invalid";
            }
            return false;
        }
        const auto& encodedObjects = state.at("kernel_objects");
        if (!encodedObjects.is_array()) {
            throw std::runtime_error("kernel object list is invalid");
        }
        for (size_t index = 0U; index < encodedObjects.size(); ++index) {
            const auto& encoded = encodedObjects[index];
            if (encoded.at("id").get<size_t>() != index + 1U) {
                throw std::runtime_error("kernel object ID is invalid");
            }
            const std::string type = encoded.at("type").get<std::string>();
            if (type.empty()) {
                throw std::runtime_error("kernel object type is empty");
            }
            std::filesystem::path filePath(
                encoded.at("file_path").get<std::string>());
            if (const auto base = encoded.value("file_path_base", std::string{});
                !base.empty()) {
                if (mConfig.Filesystem != nullptr) {
                    throw std::runtime_error(
                        "relative save path on a module backend");
                }
                filePath = RebindCtrSavePath(
                    mConfig.SaveDataDirectory, base,
                    encoded.at("file_path").get<std::string>());
            }
            const bool isRomFsFile = type == "client_session:file:romfs";
            const bool isSaveFile = type == "client_session:file:savedata";
            if (isRomFsFile) {
                if (mConfig.RomFsOverride == nullptr &&
                    mConfig.Filesystem == nullptr &&
                    mConfig.RomFsImagePath.empty()) {
                    throw std::runtime_error(
                        "RomFS kernel object has no configured image");
                }
                if (mConfig.RomFsOverride != nullptr) {
                    filePath =
                        !mConfig.RomFsImagePath.empty()
                            ? mConfig.RomFsImagePath
                            : (!mConfig.RomFsContentPath.empty()
                                   ? std::filesystem::path(
                                         mConfig.RomFsContentPath)
                                   : std::filesystem::path("layered_romfs"));
                } else {
                    filePath =
                        mConfig.Filesystem != nullptr
                            ? std::filesystem::path(mConfig.RomFsContentPath)
                            : mConfig.RomFsImagePath;
                }
            }
            std::optional<CtrSystemArchive> systemArchive;
            if (type == kCtrSystemArchiveFileType) {
                const auto titleId =
                    ParseCtrSystemArchiveFilePath(filePath.generic_string());
                systemArchive =
                    titleId ? FindCtrSystemArchive(*titleId) : std::nullopt;
                if (!systemArchive) {
                    throw std::runtime_error(
                        "system archive kernel object is unknown");
                }
            }
            std::optional<std::vector<uint8_t>> exeFsSection;
            if (type == kExeFsSectionFileType) {
                const std::string path = filePath.generic_string();
                const std::string name =
                    path.starts_with("exefs/") ? path.substr(6) : "";
                if (name == "icon" || name == "banner" || name == "logo") {
                    exeFsSection = ReadCtrExeFsSection(name);
                }
                if (!exeFsSection) {
                    throw std::runtime_error(
                        "ExeFS section kernel object is unknown");
                }
            }
            if (mConfig.Filesystem == nullptr && !systemArchive &&
                !exeFsSection &&
                !(isRomFsFile && mConfig.RomFsOverride != nullptr) &&
                !IsValidCtrKernelFilePath(mConfig, filePath)) {
                throw std::runtime_error(
                    "kernel object file path is incompatible");
            }
            const uint64_t fileOffset = encoded.at("file_offset").get<uint64_t>();
            const uint64_t fileSize = encoded.at("file_size").get<uint64_t>();
            const uint32_t fileOpenMode =
                encoded.at("file_open_mode").get<uint32_t>();
            const bool fileClosed = encoded.value("file_closed", false);
            std::shared_ptr<NativeA32CtrFile> romFsOverrideBackend;
            if (isRomFsFile) {
                romFsOverrideBackend = ResolveRestoredRomFsBinding(
                    mConfig, fileOffset, fileSize, filePath);
            }
            if (exeFsSection) {
                if (fileOffset != 0U || fileSize != exeFsSection->size()) {
                    throw std::runtime_error(
                        "restored ExeFS section is incompatible");
                }
            } else if (systemArchive) {
                if (fileOffset != 0U ||
                    fileSize != systemArchive->RomFs.size()) {
                    throw std::runtime_error(
                        "restored system archive view is incompatible");
                }
            } else if (isRomFsFile && romFsOverrideBackend != nullptr) {
                const uint64_t overrideSize = romFsOverrideBackend->Size();
                if (fileOffset > overrideSize ||
                    fileSize > overrideSize - fileOffset) {
                    throw std::runtime_error(
                        "restored RomFS range exceeds its layered backing file");
                }
            } else if (!fileClosed && mConfig.Filesystem != nullptr &&
                       (isRomFsFile || isSaveFile)) {
                uint32_t openFlags = 0U;
                if (isRomFsFile || (fileOpenMode & 1U) != 0U) {
                    openFlags |= NativeA32CtrFileOpenRead;
                }
                if (isSaveFile && (fileOpenMode & 2U) != 0U) {
                    openFlags |= NativeA32CtrFileOpenWrite;
                }
                std::shared_ptr<NativeA32CtrFile> backend;
                if (!mConfig.Filesystem->Open(
                        isRomFsFile ? NativeA32CtrFilesystemRoot::Content
                                    : NativeA32CtrFilesystemRoot::Save,
                        filePath.generic_string(), openFlags, &backend) ||
                    backend == nullptr) {
                    throw std::runtime_error(
                        "kernel object backing file could not be restored");
                }
                if (isRomFsFile &&
                    (fileOffset > backend->Size() ||
                     fileSize > backend->Size() - fileOffset)) {
                    throw std::runtime_error(
                        "restored RomFS range exceeds its backing file");
                }
            }
        }
        const auto& encodedArchives = state.at("archives");
        if (!encodedArchives.is_array()) {
            throw std::runtime_error("archive list is invalid");
        }
        for (const auto& encoded : encodedArchives) {
            const uint32_t archiveId = encoded.at("id").get<uint32_t>();
            std::filesystem::path archiveRoot(
                encoded.at("root").get<std::string>());
            if (const auto base = encoded.value("root_base", std::string{});
                !base.empty()) {
                if (mConfig.Filesystem != nullptr) {
                    throw std::runtime_error(
                        "relative archive root on a module backend");
                }
                archiveRoot = RebindCtrSavePath(
                    mConfig.SaveDataDirectory, base,
                    encoded.at("root").get<std::string>());
            }
            ValidateRestoredArchiveRoot(mConfig, archiveId, archiveRoot);
        }
        const uint16_t nextGeneration =
            state.at("next_generation").get<uint16_t>();
        if (nextGeneration == 0U || nextGeneration >= (1U << 15U)) {
            throw std::runtime_error("handle generation is invalid");
        }
        const uint32_t fallbackReason =
            state.at("fallback_reason").get<uint32_t>();
        if (fallbackReason >
            static_cast<uint32_t>(
                sm3dl::recomp::a32::FallbackReason::MissingBlock)) {
            throw std::runtime_error("fallback reason is invalid");
        }
        const auto& screens = state.at("gsp_screens");
        if (!screens.is_array() || screens.size() != mGspScreens.size()) {
            throw std::runtime_error("GSP screen count is invalid");
        }
        return true;
    } catch (const ConciseRestoreError& exception) {
        if (error != nullptr) {
            *error = exception.what();
        }
        return false;
    } catch (const std::exception& exception) {
        if (error != nullptr) {
            *error = std::string("native CTR host state decode failed: ") +
                     exception.what();
        }
        return false;
    }
}

bool NativeA32CtrHostServices::RestoreState(const nlohmann::json& state,
                                            NativeA32Process& process,
                                            std::string* error) {
    // The threads of the state being replaced: their parked reads end here.
    if (mRomFsWarmWorker) {
        mRomFsWarmWorker->Drain();
    }
    mParkedFileReads.clear();
    try {
        if (!state.is_object() || state.value("format", std::string{}) !=
                                      "sm3dl_native_a32_ctr_host_state_v1") {
            if (error != nullptr) {
                *error = "native CTR host state format is invalid";
            }
            return false;
        }
        // The first access to the save can be this restore: the journal
        // recovery (interrupted swap) runs before the files are rebound.
        SaveJournal();
        NativeA32CtrHostServices staged(mConfig);
        // Preserve already-warmed immutable RomFS block caches and the warm
        // worker across savestate restore so restored RomFS handles immediately
        // hit RAM without duplicating caches or cancelling boot warming.
        staged.mSharedRomFsBackings = mSharedRomFsBackings;
        staged.mRomFsWarmWorker = mRomFsWarmWorker;
        std::vector<std::shared_ptr<KernelObject>> objects;
        const auto& encodedObjects = state.at("kernel_objects");
        objects.reserve(encodedObjects.size());
        for (size_t index = 0; index < encodedObjects.size(); ++index) {
            const auto& encoded = encodedObjects[index];
            if (encoded.at("id").get<size_t>() != index + 1U) {
                throw std::runtime_error("kernel object ID is invalid");
            }
            auto object = std::make_shared<KernelObject>();
            object->Type = encoded.at("type").get<std::string>();
            ClassifyKernelObject(*object);
            if (object->Type.empty()) {
                throw std::runtime_error("kernel object type is empty");
            }
            if (!encoded.at("thread_id").is_null()) {
                object->ThreadId = encoded.at("thread_id").get<uint32_t>();
            }
            if (!encoded.at("owner_thread_id").is_null()) {
                object->OwnerThreadId =
                    encoded.at("owner_thread_id").get<uint32_t>();
            }
            object->RecursionCount =
                encoded.at("recursion_count").get<uint32_t>();
            object->AvailableCount =
                encoded.at("available_count").get<int64_t>();
            object->ResetType = encoded.at("reset_type").get<uint32_t>();
            object->FilePath = std::filesystem::path(
                encoded.at("file_path").get<std::string>());
            if (const auto base = encoded.value("file_path_base", std::string{}); !base.empty()) {
                if (mConfig.Filesystem != nullptr)
                    throw std::runtime_error("relative save path on a module backend");
                object->FilePath = RebindCtrSavePath(mConfig.SaveDataDirectory, base,
                                                     encoded.at("file_path").get<std::string>());
            }
            const bool isRomFsFile =
                object->Type == "client_session:file:romfs";
            const bool isSaveFile =
                object->Type == "client_session:file:savedata";
            if (isRomFsFile) {
                if (mConfig.RomFsOverride == nullptr &&
                    mConfig.Filesystem == nullptr &&
                    mConfig.RomFsImagePath.empty()) {
                    throw std::runtime_error(
                        "RomFS kernel object has no configured image");
                }
                // Savestates may originate on another host OS. The serialized
                // RomFS path is an identity hint, not authority to open an
                // arbitrary host file; bind this object to the configured
                // process image before applying the normal path validation.
                if (mConfig.RomFsOverride != nullptr) {
                    object->FilePath =
                        !mConfig.RomFsImagePath.empty()
                            ? mConfig.RomFsImagePath
                            : (!mConfig.RomFsContentPath.empty()
                                   ? std::filesystem::path(mConfig.RomFsContentPath)
                                   : std::filesystem::path("layered_romfs"));
                } else {
                    object->FilePath =
                        mConfig.Filesystem != nullptr
                            ? std::filesystem::path(mConfig.RomFsContentPath)
                            : mConfig.RomFsImagePath;
                }
            }
            // Replacement system data archive: the path only identifies the title;
            // the bytes come from the binary, never from disk.
            std::optional<CtrSystemArchive> systemArchive;
            if (object->Type == kCtrSystemArchiveFileType) {
                const auto titleId =
                    ParseCtrSystemArchiveFilePath(object->FilePath.generic_string());
                systemArchive = titleId ? FindCtrSystemArchive(*titleId) : std::nullopt;
                if (!systemArchive) {
                    throw std::runtime_error("system archive kernel object is unknown");
                }
            }
            // ExeFS section (SelfNCCH): the path only names the section; the bytes
            // come from ExeFsOverrideDirectories (highest priority first) or
            // NativeA32CtrHostConfig::ExeFsDirectory.
            std::optional<std::vector<uint8_t>> exeFsSection;
            if (object->Type == kExeFsSectionFileType) {
                const std::string path = object->FilePath.generic_string();
                const std::string name = path.starts_with("exefs/") ? path.substr(6) : "";
                if (name == "icon" || name == "banner" || name == "logo")
                    exeFsSection = ReadCtrExeFsSection(name);
                if (!exeFsSection) {
                    throw std::runtime_error("ExeFS section kernel object is unknown");
                }
            }
            if (mConfig.Filesystem == nullptr && !systemArchive && !exeFsSection &&
                !(isRomFsFile && mConfig.RomFsOverride != nullptr) &&
                !IsValidCtrKernelFilePath(mConfig, object->FilePath)) {
                throw std::runtime_error(
                    "kernel object file path is incompatible");
            }
            object->FileOffset = encoded.at("file_offset").get<uint64_t>();
            object->FileSize = encoded.at("file_size").get<uint64_t>();
            object->FileOpenMode = encoded.at("file_open_mode").get<uint32_t>();
            object->FileClosed = encoded.value("file_closed", false);
            object->SaveJournalWriter = encoded.value("save_journal_writer", uint64_t{0});
            object->FilePriority = encoded.value("file_priority", uint32_t{0});
            std::shared_ptr<NativeA32CtrFile> romFsOverrideBackend;
            if (isRomFsFile) {
                romFsOverrideBackend = ResolveRestoredRomFsBinding(
                    mConfig, object->FileOffset, object->FileSize,
                    object->FilePath);
            }
            if (exeFsSection) {
                if (object->FileOffset != 0U || object->FileSize != exeFsSection->size()) {
                    throw std::runtime_error("restored ExeFS section is incompatible");
                }
                if (!object->FileClosed) {
                    object->FileBackend =
                        std::make_shared<NativeA32CtrOwnedMemoryFile>(std::move(*exeFsSection));
                }
            } else if (systemArchive) {
                if (object->FileOffset != 0U || object->FileSize != systemArchive->RomFs.size()) {
                    throw std::runtime_error("restored system archive view is incompatible");
                }
                if (!object->FileClosed) {
                    object->FileBackend =
                        std::make_shared<NativeA32CtrMemoryFile>(systemArchive->RomFs);
                }
            } else if (isRomFsFile && romFsOverrideBackend != nullptr) {
                const uint64_t overrideSize = romFsOverrideBackend->Size();
                if (object->FileOffset > overrideSize ||
                    object->FileSize > overrideSize - object->FileOffset) {
                    throw std::runtime_error(
                        "restored RomFS range exceeds its layered backing file");
                }
                if (!object->FileClosed) {
                    object->FileBackend = std::move(romFsOverrideBackend);
                }
            } else if (!object->FileClosed && mConfig.Filesystem != nullptr && (isRomFsFile || isSaveFile)) {
                uint32_t openFlags = 0U;
                if (isRomFsFile || (object->FileOpenMode & 1U) != 0U) {
                    openFlags |= NativeA32CtrFileOpenRead;
                }
                if (isSaveFile && (object->FileOpenMode & 2U) != 0U) {
                    openFlags |= NativeA32CtrFileOpenWrite;
                }
                if (!mConfig.Filesystem->Open(
                        isRomFsFile ? NativeA32CtrFilesystemRoot::Content
                                    : NativeA32CtrFilesystemRoot::Save,
                        object->FilePath.generic_string(), openFlags,
                        &object->FileBackend) ||
                    object->FileBackend == nullptr) {
                    throw std::runtime_error(
                        "kernel object backing file could not be restored");
                }
                if (isRomFsFile &&
                    (object->FileOffset > object->FileBackend->Size() ||
                     object->FileSize >
                         object->FileBackend->Size() - object->FileOffset)) {
                    throw std::runtime_error(
                        "restored RomFS range exceeds its backing file");
                }
            } else if (isRomFsFile && !object->FileClosed) {
                object->RomFsBacking = SharedRomFsBacking(object->FilePath);
            }
            if (!encoded.at("mapped_address").is_null()) {
                object->MappedAddress =
                    encoded.at("mapped_address").get<uint32_t>();
            }
            object->MaximumCount = encoded.value("maximum_count", int64_t{0});
            if (object->Type.starts_with("timer:")) {
                object->TimerArmed = encoded.value("timer_armed", false);
                object->TimerNextTick =
                    encoded.value("timer_next_tick", uint64_t{0});
                object->TimerIntervalTicks =
                    encoded.value("timer_interval_ticks", uint64_t{0});
                staged.mKernelTimers.push_back(object);
            }
            objects.push_back(std::move(object));
        }
        const auto object = [&](uint32_t id) -> std::shared_ptr<KernelObject> {
            if (id == 0U) {
                return {};
            }
            if (id > objects.size()) {
                throw std::runtime_error("kernel object reference is invalid");
            }
            return objects[id - 1U];
        };
        const auto validThread = [&](uint32_t threadId) {
            return process.ThreadState(threadId) != nullptr;
        };
        for (const auto& encoded : state.at("handles")) {
            auto referenced = object(encoded.at("object").get<uint32_t>());
            if (!referenced) {
                throw std::runtime_error("handle has no kernel object");
            }
            staged.mHandles.push_back(
                {encoded.at("value").get<uint32_t>(), std::move(referenced)});
        }
        staged.RebuildHandleIndex();
        for (const auto& encoded : state.at("arbiter_waiters")) {
            const uint32_t threadId = encoded.at("thread_id").get<uint32_t>();
            if (!validThread(threadId)) {
                throw std::runtime_error("arbiter waiter thread is invalid");
            }
            staged.mArbiterWaiters.push_back(
                {object(encoded.at("arbiter").get<uint32_t>()), &process,
                 threadId, encoded.at("address").get<uint32_t>()});
        }
        for (const auto& encoded : state.at("synchronization_waiters")) {
            SynchronizationWaiter waiter;
            waiter.Process = &process;
            waiter.ThreadId = encoded.at("thread_id").get<uint32_t>();
            waiter.WaitAll = encoded.at("wait_all").get<bool>();
            waiter.SingleObject = encoded.value("single_object", false);
            if (const auto deadline = encoded.find("deadline_tick");
                deadline != encoded.end()) {
                waiter.DeadlineTick = deadline->get<uint64_t>();
                ++staged.mTimedSynchronizationWaiters;
            }
            if (!validThread(waiter.ThreadId)) {
                throw std::runtime_error(
                    "synchronization waiter thread is invalid");
            }
            for (const auto& id : encoded.at("objects")) {
                auto referenced = object(id.get<uint32_t>());
                if (!referenced) {
                    throw std::runtime_error(
                        "synchronization waiter object is invalid");
                }
                waiter.Objects.push_back(std::move(referenced));
            }
            staged.mSynchronizationWaiters.push_back(std::move(waiter));
        }
        for (const auto& encoded : state.at("sleep_waiters")) {
            const uint32_t threadId = encoded.at("thread_id").get<uint32_t>();
            if (!validThread(threadId)) {
                throw std::runtime_error("sleep waiter thread is invalid");
            }
            staged.mSleepWaiters.push_back(
                {&process, threadId, encoded.at("wake_tick").get<uint64_t>()});
        }
        for (const auto& encoded : state.at("archives")) {
            ArchiveRecord archive{
                encoded.at("handle").get<uint64_t>(),
                encoded.at("id").get<uint32_t>(),
                std::filesystem::path(encoded.at("root").get<std::string>())};
            if (const auto base = encoded.value("root_base", std::string{}); !base.empty()) {
                if (mConfig.Filesystem != nullptr)
                    throw std::runtime_error("relative archive root on a module backend");
                archive.Root = RebindCtrSavePath(mConfig.SaveDataDirectory, base,
                                                 encoded.at("root").get<std::string>());
            }
            ValidateRestoredArchiveRoot(mConfig, archive.Id, archive.Root);
            staged.mArchives.push_back(std::move(archive));
        }
        staged.mNextSlot = state.at("next_slot").get<uint16_t>();
        staged.mNextGeneration = state.at("next_generation").get<uint16_t>();
        if (staged.mNextGeneration == 0U ||
            staged.mNextGeneration >= (1U << 15U)) {
            throw std::runtime_error("handle generation is invalid");
        }
        staged.mFallbackPc = state.at("fallback_pc").get<uint32_t>();
        const uint32_t fallbackReason =
            state.at("fallback_reason").get<uint32_t>();
        if (fallbackReason >
            static_cast<uint32_t>(
                sm3dl::recomp::a32::FallbackReason::MissingBlock)) {
            throw std::runtime_error("fallback reason is invalid");
        }
        staged.mFallbackReason =
            static_cast<sm3dl::recomp::a32::FallbackReason>(fallbackReason);
        staged.mFallbackRawOperation =
            state.at("fallback_raw_operation").get<uint32_t>();
        staged.mLinearHeapCursor =
            state.at("linear_heap_cursor").get<uint32_t>();
        staged.mAllocationIndex = state.at("allocation_index").get<uint32_t>();
        // Older states have neither list: no range was freed or mapped then.
        staged.mMemoryOverrides.clear();
        for (const auto& range : state.value("memory_overrides", nlohmann::json::array())) {
            staged.mMemoryOverrides.push_back({range.at(0).get<uint32_t>(), range.at(1).get<uint32_t>(),
                                               range.at(2).get<uint32_t>(), range.at(3).get<uint32_t>()});
        }
        staged.mMemoryAliases.clear();
        for (const auto& alias : state.value("memory_aliases", nlohmann::json::array())) {
            staged.mMemoryAliases.push_back(
                {alias.at(0).get<uint32_t>(), alias.at(1).get<uint32_t>(), alias.at(2).get<uint32_t>()});
        }
        staged.mNextArchiveHandle =
            state.at("next_archive_handle").get<uint64_t>();
        staged.mSystemTicks = state.at("system_ticks").get<uint64_t>();
        staged.mAptLock = object(state.at("apt_lock").get<uint32_t>());
        staged.mAptNotificationEvent =
            object(state.at("apt_notification_event").get<uint32_t>());
        staged.mAptParameterEvent =
            object(state.at("apt_parameter_event").get<uint32_t>());
        staged.mGpuRightOwner =
            object(state.at("gpu_right_owner").get<uint32_t>());
        staged.mGspInterruptEvent =
            object(state.at("gsp_interrupt_event").get<uint32_t>());
        staged.mGspSharedMemory =
            object(state.at("gsp_shared_memory").get<uint32_t>());
        staged.mGspThreadId = state.at("gsp_thread_id").get<uint32_t>();
        staged.mGspPriority = state.at("gsp_priority").get<uint32_t>();
        staged.mFsPriority = state.value("fs_priority", 0xFFFFFFFFU);
        staged.mGspPriorityWithRights =
            state.at("gsp_priority_with_rights").get<uint32_t>();
        const auto& screens = state.at("gsp_screens");
        if (screens.size() != staged.mGspScreens.size()) {
            throw std::runtime_error("GSP screen count is invalid");
        }
        for (size_t screenIndex = 0; screenIndex < staged.mGspScreens.size();
             ++screenIndex) {
            const auto& encodedScreen = screens[screenIndex];
            const auto& slots = encodedScreen.at("slots");
            if (slots.size() != staged.mGspScreens[screenIndex].Slots.size()) {
                throw std::runtime_error(
                    "GSP framebuffer slot count is invalid");
            }
            for (size_t slotIndex = 0;
                 slotIndex < staged.mGspScreens[screenIndex].Slots.size();
                 ++slotIndex) {
                const auto& encodedSlot = slots[slotIndex];
                auto& slot = staged.mGspScreens[screenIndex].Slots[slotIndex];
                slot.AddressLeft =
                    encodedSlot.at("address_left").get<uint32_t>();
                slot.AddressRight =
                    encodedSlot.at("address_right").get<uint32_t>();
                slot.Stride = encodedSlot.at("stride").get<uint32_t>();
                slot.Format = encodedSlot.at("format").get<uint32_t>();
                slot.Configured = encodedSlot.at("configured").get<bool>();
            }
            staged.mGspScreens[screenIndex].ShownBuffer =
                encodedScreen.at("shown_buffer").get<uint32_t>();
            if (staged.mGspScreens[screenIndex].ShownBuffer >=
                staged.mGspScreens[screenIndex].Slots.size()) {
                throw std::runtime_error("GSP shown framebuffer is invalid");
            }
        }
        staged.mLcdForceBlack = state.at("lcd_force_black").get<bool>();
        staged.mAptApplicationId =
            state.at("apt_application_id").get<uint32_t>();
        staged.mAptWakeupPending = state.at("apt_wakeup_pending").get<bool>();
        // Older states have neither: nothing stored, no limit set.
        staged.mAptCaptureBufferInfo =
            state.value("apt_capture_buffer_info", nlohmann::json::array()).get<std::vector<uint8_t>>();
        staged.mAptCpuTimeLimit = state.value("apt_cpu_time_limit", 0U);
        staged.mAptScreenCapturePostPermission = state.value("apt_screen_capture_post_permission", 0U);
        // Library applet (05/11): older savestates do not have the keys.
        staged.mAptParameter.reset();
        if (const auto parameter = state.find("apt_parameter");
            parameter != state.end() && !parameter->is_null()) {
            const auto& buffer = parameter->at("buffer");
            if (!buffer.is_binary()) {
                throw std::runtime_error("APT parameter buffer is invalid");
            }
            staged.mAptParameter = AptParameter{
                parameter->at("sender").get<uint32_t>(),
                parameter->at("destination").get<uint32_t>(),
                parameter->at("signal").get<uint32_t>(),
                object(parameter->at("object").get<uint32_t>()),
                {buffer.get_binary().begin(), buffer.get_binary().end()}};
        }
        staged.mAptLibraryApplet = {};
        if (const auto applet = state.find("apt_library_applet"); applet != state.end()) {
            staged.mAptLibraryApplet = {applet->at("applet_id").get<uint32_t>(),
                                        applet->at("parent").get<uint32_t>(),
                                        applet->at("registered").get<bool>(),
                                        applet->at("loaded").get<bool>(),
                                        applet->value("awaiting_callback", false),
                                        applet->value("text_address", uint32_t{0})};
        }
        const auto& dspComponent = state.at("dsp_component");
        if (!dspComponent.is_binary()) {
            throw std::runtime_error("DSP component state is invalid");
        }
        staged.mDspComponent.assign(dspComponent.get_binary().begin(),
                                    dspComponent.get_binary().end());
        staged.mDspProgramMask = state.at("dsp_program_mask").get<uint16_t>();
        staged.mDspDataMask = state.at("dsp_data_mask").get<uint16_t>();
        staged.mDspSemaphoreMask =
            state.at("dsp_semaphore_mask").get<uint16_t>();
        staged.mDspSemaphoreValue =
            state.at("dsp_semaphore_value").get<uint16_t>();
        staged.mDspAudioRunning = state.at("dsp_audio_running").get<bool>();
        staged.mNextDspAudioFrameTick =
            state.at("next_dsp_audio_frame_tick").get<uint64_t>();
        staged.mPendingDspAudioFrames =
            state.at("pending_dsp_audio_frames").get<uint32_t>();
        const auto& dspInterrupts = state.at("dsp_interrupt_events");
        if (dspInterrupts.size() != staged.mDspInterruptEvents.size()) {
            throw std::runtime_error("DSP interrupt type count is invalid");
        }
        for (size_t type = 0; type < staged.mDspInterruptEvents.size();
             ++type) {
            if (dspInterrupts[type].size() !=
                staged.mDspInterruptEvents[type].size()) {
                throw std::runtime_error(
                    "DSP interrupt channel count is invalid");
            }
            for (size_t channel = 0;
                 channel < staged.mDspInterruptEvents[type].size(); ++channel) {
                staged.mDspInterruptEvents[type][channel] =
                    object(dspInterrupts[type][channel].get<uint32_t>());
            }
        }
        staged.mDspSemaphoreEvent =
            object(state.at("dsp_semaphore_event").get<uint32_t>());
        staged.mY2rCompletionEvent = object(state.value("y2r_completion_event", 0U));
        if (state.contains("y2r")) {
            const auto& y2r = state.at("y2r");
            auto& s = staged.mY2r;
            s.Input = y2r.at("input"); s.Output = y2r.at("output");
            s.Rotation = y2r.at("rotation"); s.Tiled = y2r.at("tiled");
            s.Width = y2r.at("width"); s.Height = y2r.at("height");
            s.Alpha = y2r.at("alpha"); s.SpatialDither = y2r.at("spatial_dither");
            s.TemporalDither = y2r.at("temporal_dither"); s.Interrupt = y2r.at("interrupt");
            s.Coefficients = y2r.at("coefficients").get<decltype(s.Coefficients)>();
            s.DitherWeights = y2r.at("weights").get<decltype(s.DitherWeights)>();
            s.Buffers = y2r.at("buffers").get<decltype(s.Buffers)>();
        }
        const auto& pipes = state.at("dsp_pipe_output");
        if (pipes.size() != staged.mDspPipeOutput.size()) {
            throw std::runtime_error("DSP pipe count is invalid");
        }
        for (size_t index = 0; index < staged.mDspPipeOutput.size(); ++index) {
            if (!pipes[index].is_binary()) {
                throw std::runtime_error("DSP pipe state is invalid");
            }
            staged.mDspPipeOutput[index].assign(
                pipes[index].get_binary().begin(),
                pipes[index].get_binary().end());
        }
        staged.mHidSharedMemory =
            object(state.at("hid_shared_memory").get<uint32_t>());
        const auto& hidEvents = state.at("hid_events");
        if (hidEvents.size() != staged.mHidEvents.size()) {
            throw std::runtime_error("HID event count is invalid");
        }
        for (size_t index = 0; index < staged.mHidEvents.size(); ++index) {
            staged.mHidEvents[index] = object(hidEvents[index].get<uint32_t>());
        }
        const auto& hid = state.at("hid_runtime_profile");
        staged.mHidRuntimeProfile.SharedMemoryMapped =
            hid.at("shared_memory_mapped").get<bool>();
        staged.mHidRuntimeProfile.SamplesWritten =
            hid.at("samples_written").get<uint64_t>();
        staged.mHidRuntimeProfile.AccelerometerSamplesWritten =
            hid.value("accelerometer_samples_written", 0ULL);
        staged.mHidRuntimeProfile.GyroscopeSamplesWritten =
            hid.value("gyroscope_samples_written", 0ULL);
        staged.mHidRuntimeProfile.EventBatchesSignaled =
            hid.at("event_batches_signaled").get<uint64_t>();
        staged.mHidRuntimeProfile.LastSampleTick =
            hid.at("last_sample_tick").get<uint64_t>();
        staged.mHidRuntimeProfile.LastButtons =
            hid.at("last_buttons").get<uint32_t>();
        staged.mHidRuntimeProfile.LastAdditions =
            hid.at("last_additions").get<uint32_t>();
        staged.mHidRuntimeProfile.LastRemovals =
            hid.at("last_removals").get<uint32_t>();
        staged.mHidRuntimeProfile.LastCirclePadX =
            hid.at("last_circle_pad_x").get<int16_t>();
        staged.mHidRuntimeProfile.LastCirclePadY =
            hid.at("last_circle_pad_y").get<int16_t>();
        if (hid.contains("last_accelerometer")) {
            staged.mHidRuntimeProfile.LastAccelerometer =
                hid.at("last_accelerometer").get<std::array<int16_t, 3>>();
        }
        if (hid.contains("last_gyroscope")) {
            staged.mHidRuntimeProfile.LastGyroscope =
                hid.at("last_gyroscope").get<std::array<int16_t, 3>>();
        }
        staged.mHidRuntimeProfile.NextPadIndex =
            hid.at("next_pad_index").get<uint32_t>();
        staged.mHidRuntimeProfile.NextAccelerometerIndex =
            hid.value("next_accelerometer_index", 0U);
        staged.mHidRuntimeProfile.NextGyroscopeIndex =
            hid.value("next_gyroscope_index", 0U);
        staged.mNextHidPadTick = state.at("next_hid_pad_tick").get<uint64_t>();
        staged.mNextHidAccelerometerTick =
            state.value("next_hid_accelerometer_tick", 0ULL);
        staged.mNextHidGyroscopeTick =
            state.value("next_hid_gyroscope_tick", 0ULL);
        staged.mNextHidPadIndex =
            state.at("next_hid_pad_index").get<uint32_t>();
        staged.mNextHidTouchIndex =
            state.at("next_hid_touch_index").get<uint32_t>();
        staged.mNextHidAccelerometerIndex =
            state.value("next_hid_accelerometer_index", 0U);
        staged.mNextHidGyroscopeIndex =
            state.value("next_hid_gyroscope_index", 0U);
        staged.mHidScheduleInitialized =
            state.at("hid_schedule_initialized").get<bool>();
        staged.mHidAccelerometerScheduleInitialized =
            state.value("hid_accelerometer_schedule_initialized", false);
        staged.mHidGyroscopeScheduleInitialized =
            state.value("hid_gyroscope_schedule_initialized", false);
        staged.mHidAccelerometerEnableCount =
            state.at("hid_accelerometer_enable_count").get<uint32_t>();
        staged.mHidGyroscopeEnableCount =
            state.at("hid_gyroscope_enable_count").get<uint32_t>();
        if (state.contains("ir_rst")) {
            const auto& irRst = state.at("ir_rst");
            staged.mIrRstSharedMemory = object(irRst.value("shared_memory", 0U));
            staged.mIrRstEvent = object(irRst.value("event", 0U));
            staged.mIrRstEnabled = irRst.value("enabled", false);
            staged.mIrRstRawCStick = irRst.value("raw_c_stick", false);
            staged.mIrRstUpdatePeriodMs = std::clamp(
                irRst.value("update_period_ms", kIrRstDefaultUpdatePeriodMs),
                1U, kIrRstMaxUpdatePeriodMs);
            staged.mIrRstScheduleInitialized =
                irRst.value("schedule_initialized", false);
            staged.mNextIrRstTick = irRst.value("next_tick", 0ULL);
            staged.mNextIrRstIndex = irRst.value("next_index", 0U) % 8U;
            staged.mHidRuntimeProfile.IrRstSamplesWritten =
                irRst.value("samples_written", 0ULL);
            staged.mHidRuntimeProfile.LastIrRstButtons =
                irRst.value("last_buttons", 0U);
            staged.mHidRuntimeProfile.LastCStickX =
                irRst.value("last_c_stick_x", int16_t{0});
            staged.mHidRuntimeProfile.LastCStickY =
                irRst.value("last_c_stick_y", int16_t{0});
            staged.mHidRuntimeProfile.NextIrRstIndex = staged.mNextIrRstIndex;
        }
        if (state.contains("ir_user")) {
            const auto& irUser = state.at("ir_user");
            staged.mIrUserSharedMemory = object(irUser.value("shared_memory", 0U));
            staged.mIrUserReceiveEvent = object(irUser.value("receive_event", 0U));
            staged.mIrUserSendEvent = object(irUser.value("send_event", 0U));
            staged.mIrUserConnStatusEvent =
                object(irUser.value("conn_status_event", 0U));
            staged.mIrUserRecvMaxPackets = irUser.value("recv_max_packets", 0U);
            staged.mIrUserRecvMaxDataSize = irUser.value("recv_max_data_size", 0U);
            staged.mIrUserRecvBegin = irUser.value("recv_begin", 0U);
            staged.mIrUserRecvEnd = irUser.value("recv_end", 0U);
            staged.mIrUserRecvCount = irUser.value("recv_count", 0U);
            if (staged.mIrUserRecvMaxPackets == 0U || staged.mIrUserRecvMaxDataSize == 0U) {
                if (staged.mIrUserRecvBegin != 0U || staged.mIrUserRecvEnd != 0U ||
                    staged.mIrUserRecvCount != 0U) {
                    throw std::runtime_error("ir:USER receive ring indices require non-zero capacity");
                }
            } else {
                const uint64_t tableBytes =
                    static_cast<uint64_t>(staged.mIrUserRecvMaxPackets) * kIrUserPacketInfoSize;
                const uint64_t ringEnd = static_cast<uint64_t>(kIrUserPacketsOffset) +
                                         tableBytes + staged.mIrUserRecvMaxDataSize;
                if (staged.mIrUserRecvBegin >= staged.mIrUserRecvMaxPackets ||
                    staged.mIrUserRecvEnd >= staged.mIrUserRecvMaxPackets ||
                    staged.mIrUserRecvCount > staged.mIrUserRecvMaxPackets ||
                    (staged.mIrUserSharedMemory && staged.mIrUserSharedMemory->FileSize != 0U &&
                     ringEnd > staged.mIrUserSharedMemory->FileSize)) {
                    throw std::runtime_error("ir:USER receive ring state is out of bounds");
                }
            }
            staged.mIrUserPollPeriodMs = std::clamp(
                irUser.value("poll_period_ms", kIrUserDefaultPollPeriodMs), 1U,
                kIrUserMaxPollPeriodMs);
            staged.mIrUserConnected = irUser.value("connected", false);
            staged.mIrUserPollingEnabled = irUser.value("polling_enabled", false);
            staged.mIrUserScheduleInitialized =
                irUser.value("schedule_initialized", false);
            staged.mNextIrUserTick = irUser.value("next_tick", 0ULL);
            staged.mHidRuntimeProfile.IrUserSamplesWritten =
                irUser.value("samples_written", 0ULL);
        }
        staged.mNdmSchedulerSuspended =
            state.at("ndm_scheduler_suspended").get<bool>();
        staged.mNdmSchedulerRunsInBackground =
            state.at("ndm_scheduler_runs_in_background").get<bool>();

        staged.mRuntimeProfile.FsUnservedRequests = mRuntimeProfile.FsUnservedRequests;
        // The save journal belongs to the execution, not to the savestate: pending writes,
        // backups already made and the recovery remain valid.
        staged.mSaveJournal = mSaveJournal;
        if (mSaveJournal) {
            // Pending writers that do not exist in the restored state must not
            // hold the confirmation forever.
            std::set<uint64_t> writers;
            for (const auto& record : staged.mHandles)
                if (record.Object && record.Object->SaveJournalWriter != 0U && !record.Object->FileClosed)
                    writers.insert(record.Object->SaveJournalWriter);
            mSaveJournal->RetainWriters(writers);
        }
        // Preserve host-UI applet hooks across savestate restore while clearing
        // any in-flight interactive MiiSelector modal state.
        staged.mSoftwareKeyboardHandler = mSoftwareKeyboardHandler;
        staged.mInteractiveMiiSelectorEnabled = mInteractiveMiiSelectorEnabled;
        staged.mPendingMiiSelector = false;
        staged.mPendingMiiSelectorAppletId = 0U;
        staged.mPendingMiiSelectorParent = 0U;
        staged.mPendingMiiSelectorRequest = {};
        staged.mSaveMutationGeneration = mSaveMutationGeneration + 1U;
        *this = std::move(staged);
        return true;
    } catch (const ConciseRestoreError& exception) {
        if (error != nullptr) {
            *error = exception.what();
        }
        return false;
    } catch (const std::exception& exception) {
        if (error != nullptr) {
            *error = std::string("native CTR host state decode failed: ") +
                     exception.what();
        }
        return false;
    }
}

} // namespace Sm3dlNativeGame
