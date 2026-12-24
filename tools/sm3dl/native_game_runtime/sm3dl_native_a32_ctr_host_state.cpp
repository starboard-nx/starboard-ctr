// CTR host services: savestate capture and restore of the host service state.
#include "sm3dl_native_a32_ctr_host_internal.h"
#include "sm3dl_native_a32_ctr_system_archives.h"
#include "sm3dl_native_a32_ctr_save_safety.h"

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

nlohmann::json NativeA32CtrHostServices::CaptureState() const {
    std::unordered_map<const KernelObject*, uint32_t> objectIds;
    std::vector<std::shared_ptr<KernelObject>> objects;
    const auto registerObject =
        [&](const std::shared_ptr<KernelObject>& object) {
            if (!object) {
                return 0U;
            }
            const auto found = objectIds.find(object.get());
            if (found != objectIds.end()) {
                return found->second;
            }
            const uint32_t id = static_cast<uint32_t>(objects.size()) + 1U;
            objectIds.emplace(object.get(), id);
            objects.push_back(object);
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
    const auto objectId = [&](const std::shared_ptr<KernelObject>& object) {
        return object ? objectIds.at(object.get()) : 0U;
    };

    nlohmann::json encodedObjects = nlohmann::json::array();
    for (size_t index = 0; index < objects.size(); ++index) {
        const auto& object = *objects[index];
        auto& encodedObject = encodedObjects.emplace_back(nlohmann::json{
            {"id", index + 1U},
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
        if (mConfig.Filesystem == nullptr &&
            (object.Type == "client_session:file:savedata" || object.Type == kFsDirectoryType)) {
            if (const auto portable = PortableCtrSavePath(mConfig.SaveDataDirectory, object.FilePath)) {
                encodedObject["file_path"] = portable->second;
                encodedObject["file_path_base"] = portable->first;
            }
            // Writer handle in the save journal (commit per handle).
            if (object.SaveJournalWriter != 0U) encodedObject["save_journal_writer"] = object.SaveJournalWriter;
        }
        // Only objects created by the guest of another title have these fields; the
        // SM3DL state keeps the same keys.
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
    for (const auto& handle : mHandles) {
        handles.push_back(
            {{"value", handle.Value}, {"object", objectId(handle.Object)}});
    }
    nlohmann::json arbiterWaiters = nlohmann::json::array();
    for (const auto& waiter : mArbiterWaiters) {
        arbiterWaiters.push_back({
            {"arbiter", objectId(waiter.Arbiter)},
            {"thread_id", waiter.ThreadId},
            {"address", waiter.Address},
        });
    }
    nlohmann::json synchronizationWaiters = nlohmann::json::array();
    for (const auto& waiter : mSynchronizationWaiters) {
        nlohmann::json waiterObjects = nlohmann::json::array();
        for (const auto& object : waiter.Objects) {
            waiterObjects.push_back(objectId(object));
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
    for (const auto& waiter : mSleepWaiters) {
        sleepWaiters.push_back({
            {"thread_id", waiter.ThreadId},
            {"wake_tick", waiter.WakeTick},
        });
    }
    nlohmann::json archives = nlohmann::json::array();
    for (const auto& archive : mArchives) {
        auto& encodedArchive = archives.emplace_back(nlohmann::json{
            {"handle", archive.Handle},
            {"id", archive.Id},
            {"root", archive.Root.string()},
        });
        if (mConfig.Filesystem == nullptr) {
            if (const auto portable = PortableCtrSavePath(mConfig.SaveDataDirectory, archive.Root)) {
                encodedArchive["root"] = portable->second;
                encodedArchive["root_base"] = portable->first;
            }
        }
    }
    nlohmann::json screens = nlohmann::json::array();
    for (const auto& screen : mGspScreens) {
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
    for (const auto& type : mDspInterruptEvents) {
        nlohmann::json channels = nlohmann::json::array();
        for (const auto& object : type) {
            channels.push_back(objectId(object));
        }
        dspInterruptEvents.push_back(std::move(channels));
    }
    nlohmann::json dspPipeOutput = nlohmann::json::array();
    for (const auto& pipe : mDspPipeOutput) {
        dspPipeOutput.push_back(nlohmann::json::binary(pipe));
    }
    nlohmann::json hidEvents = nlohmann::json::array();
    for (const auto& object : mHidEvents) {
        hidEvents.push_back(objectId(object));
    }

    nlohmann::json encoded{
        {"format", "sm3dl_native_a32_ctr_host_state_v1"},
        {"kernel_objects", std::move(encodedObjects)},
        {"handles", std::move(handles)},
        {"arbiter_waiters", std::move(arbiterWaiters)},
        {"synchronization_waiters", std::move(synchronizationWaiters)},
        {"sleep_waiters", std::move(sleepWaiters)},
        {"archives", std::move(archives)},
        {"next_slot", mNextSlot},
        {"next_generation", mNextGeneration},
        {"fallback_pc", mFallbackPc},
        {"fallback_reason", static_cast<uint32_t>(mFallbackReason)},
        {"fallback_raw_operation", mFallbackRawOperation},
        {"linear_heap_cursor", mLinearHeapCursor},
        {"allocation_index", mAllocationIndex},
        {"memory_overrides",
         [&] {
             nlohmann::json ranges = nlohmann::json::array();
             for (const auto& range : mMemoryOverrides) {
                 ranges.push_back({range.BaseAddress, range.Size, range.Permissions, range.State});
             }
             return ranges;
         }()},
        {"memory_aliases",
         [&] {
             nlohmann::json aliases = nlohmann::json::array();
             for (const auto& alias : mMemoryAliases) {
                 aliases.push_back({alias.Target, alias.Source, alias.Size});
             }
             return aliases;
         }()},
        {"next_archive_handle", mNextArchiveHandle},
        {"system_ticks", mSystemTicks},
        {"apt_lock", objectId(mAptLock)},
        {"apt_notification_event", objectId(mAptNotificationEvent)},
        {"apt_parameter_event", objectId(mAptParameterEvent)},
        {"gpu_right_owner", objectId(mGpuRightOwner)},
        {"gsp_interrupt_event", objectId(mGspInterruptEvent)},
        {"gsp_shared_memory", objectId(mGspSharedMemory)},
        {"gsp_thread_id", mGspThreadId},
        {"gsp_priority", mGspPriority},
        {"fs_priority", mFsPriority},
        {"gsp_priority_with_rights", mGspPriorityWithRights},
        {"gsp_screens", std::move(screens)},
        {"lcd_force_black", mLcdForceBlack},
        {"apt_application_id", mAptApplicationId},
        {"apt_wakeup_pending", mAptWakeupPending},
        {"apt_capture_buffer_info", mAptCaptureBufferInfo},
        {"apt_cpu_time_limit", mAptCpuTimeLimit},
        {"apt_screen_capture_post_permission", mAptScreenCapturePostPermission},
        {"apt_parameter",
         mAptParameter
             ? nlohmann::json{{"sender", mAptParameter->Sender},
                              {"destination", mAptParameter->Destination},
                              {"signal", mAptParameter->Signal},
                              {"object", objectId(mAptParameter->Object)},
                              {"buffer", nlohmann::json::binary(mAptParameter->Buffer)}}
             : nlohmann::json(nullptr)},
        {"apt_library_applet", [&] {
             nlohmann::json applet{{"applet_id", mAptLibraryApplet.AppletId},
                                   {"parent", mAptLibraryApplet.Parent},
                                   {"registered", mAptLibraryApplet.Registered},
                                   {"loaded", mAptLibraryApplet.Loaded}};
             // Only while a keyboard waits for its callback (older states stay as they were).
             if (mAptLibraryApplet.AwaitingCallback) {
                 applet["awaiting_callback"] = true;
                 applet["text_address"] = mAptLibraryApplet.TextAddress;
             }
             return applet;
         }()},
        {"dsp_component", nlohmann::json::binary(mDspComponent)},
        {"dsp_program_mask", mDspProgramMask},
        {"dsp_data_mask", mDspDataMask},
        {"dsp_semaphore_mask", mDspSemaphoreMask},
        {"dsp_semaphore_value", mDspSemaphoreValue},
        {"dsp_audio_running", mDspAudioRunning},
        {"next_dsp_audio_frame_tick", mNextDspAudioFrameTick},
        {"pending_dsp_audio_frames", mPendingDspAudioFrames},
        {"dsp_interrupt_events", std::move(dspInterruptEvents)},
        {"dsp_semaphore_event", objectId(mDspSemaphoreEvent)},
        {"y2r_completion_event", objectId(mY2rCompletionEvent)},
        {"y2r", {{"input", mY2r.Input}, {"output", mY2r.Output},
                 {"rotation", mY2r.Rotation}, {"tiled", mY2r.Tiled},
                 {"width", mY2r.Width}, {"height", mY2r.Height},
                 {"alpha", mY2r.Alpha}, {"spatial_dither", mY2r.SpatialDither},
                 {"temporal_dither", mY2r.TemporalDither}, {"interrupt", mY2r.Interrupt},
                 {"coefficients", mY2r.Coefficients}, {"weights", mY2r.DitherWeights},
                 {"buffers", mY2r.Buffers}}},
        {"dsp_pipe_output", std::move(dspPipeOutput)},
        {"hid_shared_memory", objectId(mHidSharedMemory)},
        {"hid_events", std::move(hidEvents)},
        {"hid_runtime_profile",
         {{"shared_memory_mapped", mHidRuntimeProfile.SharedMemoryMapped},
          {"samples_written", mHidRuntimeProfile.SamplesWritten},
          {"accelerometer_samples_written",
           mHidRuntimeProfile.AccelerometerSamplesWritten},
          {"gyroscope_samples_written",
           mHidRuntimeProfile.GyroscopeSamplesWritten},
          {"event_batches_signaled", mHidRuntimeProfile.EventBatchesSignaled},
          {"last_sample_tick", mHidRuntimeProfile.LastSampleTick},
          {"last_buttons", mHidRuntimeProfile.LastButtons},
          {"last_additions", mHidRuntimeProfile.LastAdditions},
          {"last_removals", mHidRuntimeProfile.LastRemovals},
          {"last_circle_pad_x", mHidRuntimeProfile.LastCirclePadX},
          {"last_circle_pad_y", mHidRuntimeProfile.LastCirclePadY},
          {"last_accelerometer", mHidRuntimeProfile.LastAccelerometer},
          {"last_gyroscope", mHidRuntimeProfile.LastGyroscope},
          {"next_pad_index", mHidRuntimeProfile.NextPadIndex},
          {"next_accelerometer_index",
           mHidRuntimeProfile.NextAccelerometerIndex},
          {"next_gyroscope_index", mHidRuntimeProfile.NextGyroscopeIndex}}},
        {"next_hid_pad_tick", mNextHidPadTick},
        {"next_hid_accelerometer_tick", mNextHidAccelerometerTick},
        {"next_hid_gyroscope_tick", mNextHidGyroscopeTick},
        {"next_hid_pad_index", mNextHidPadIndex},
        {"next_hid_touch_index", mNextHidTouchIndex},
        {"next_hid_accelerometer_index", mNextHidAccelerometerIndex},
        {"next_hid_gyroscope_index", mNextHidGyroscopeIndex},
        {"hid_schedule_initialized", mHidScheduleInitialized},
        {"hid_accelerometer_schedule_initialized",
         mHidAccelerometerScheduleInitialized},
        {"hid_gyroscope_schedule_initialized",
         mHidGyroscopeScheduleInitialized},
        {"hid_accelerometer_enable_count", mHidAccelerometerEnableCount},
        {"hid_gyroscope_enable_count", mHidGyroscopeEnableCount},
        {"ndm_scheduler_suspended", mNdmSchedulerSuspended},
        {"ndm_scheduler_runs_in_background", mNdmSchedulerRunsInBackground},
    };
    if (mIrRstSharedMemory || mIrRstEvent || mIrRstEnabled ||
        mHidRuntimeProfile.IrRstSamplesWritten != 0U) {
        encoded["ir_rst"] = {
            {"shared_memory", objectId(mIrRstSharedMemory)},
            {"event", objectId(mIrRstEvent)},
            {"enabled", mIrRstEnabled},
            {"raw_c_stick", mIrRstRawCStick},
            {"update_period_ms", mIrRstUpdatePeriodMs},
            {"schedule_initialized", mIrRstScheduleInitialized},
            {"next_tick", mNextIrRstTick},
            {"next_index", mNextIrRstIndex},
            {"samples_written", mHidRuntimeProfile.IrRstSamplesWritten},
            {"last_buttons", mHidRuntimeProfile.LastIrRstButtons},
            {"last_c_stick_x", mHidRuntimeProfile.LastCStickX},
            {"last_c_stick_y", mHidRuntimeProfile.LastCStickY},
        };
    }
    if (mIrUserSharedMemory || mIrUserReceiveEvent || mIrUserSendEvent ||
        mIrUserConnStatusEvent || mIrUserConnected || mIrUserPollingEnabled ||
        mHidRuntimeProfile.IrUserSamplesWritten != 0U) {
        encoded["ir_user"] = {
            {"shared_memory", objectId(mIrUserSharedMemory)},
            {"receive_event", objectId(mIrUserReceiveEvent)},
            {"send_event", objectId(mIrUserSendEvent)},
            {"conn_status_event", objectId(mIrUserConnStatusEvent)},
            {"recv_max_packets", mIrUserRecvMaxPackets},
            {"recv_max_data_size", mIrUserRecvMaxDataSize},
            {"recv_begin", mIrUserRecvBegin},
            {"recv_end", mIrUserRecvEnd},
            {"recv_count", mIrUserRecvCount},
            {"poll_period_ms", mIrUserPollPeriodMs},
            {"connected", mIrUserConnected},
            {"polling_enabled", mIrUserPollingEnabled},
            {"schedule_initialized", mIrUserScheduleInitialized},
            {"next_tick", mNextIrUserTick},
            {"samples_written", mHidRuntimeProfile.IrUserSamplesWritten},
        };
    }
    return encoded;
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
