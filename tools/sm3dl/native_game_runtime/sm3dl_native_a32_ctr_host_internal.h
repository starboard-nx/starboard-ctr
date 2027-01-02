#pragma once

// Private to the sm3dl_native_a32_ctr_host*.cpp units: their includes, the service constants and
// helpers they share (file-local to each unit) and the RomFS backing file.
#include "sm3dl_native_a32_ctr_host.h"
#include "ctr_frame_boundary.h"
#include "sm3dl_cpu_phase_probe.h"
#include "starboard_hitch_counters.h"

#if !defined(SM3DL_CTR_HOST_SERVICE_PICA_ONLY)
#include "sm3dl_native_pica_frontend.h"
#endif
#include "sm3dl_native_pica_transfer.h"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <memory>
#include <thread>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <mutex>
#include <optional>
#include <sstream>
#include <string_view>
#include <unordered_map>
#include <utility>

#include <nlohmann/json.hpp>
#if defined(__SWITCH__)
#include <switch.h>
#endif

namespace Sm3dlNativeGame {

namespace {

// Same text as `std::hex << std::setw(8) << std::setfill('0') << value`,
// without constructing a stream: the event names of frequent SVCs are built
// on every call.
void AppendHex8(std::string& out, uint32_t value) {
    constexpr char kDigits[] = "0123456789abcdef";
    for (int shift = 28; shift >= 0; shift -= 4) {
        out.push_back(kDigits[(value >> shift) & 0xFU]);
    }
}

inline void AppendDec(std::string& out, uint32_t value) {
    char digits[10];
    const auto [ptr, ec] = std::to_chars(digits, digits + sizeof(digits), value);
    if (ec == std::errc{}) {
        out.append(digits, static_cast<size_t>(ptr - digits));
    }
}

inline void AppendHex(std::string& out, uint32_t value) {
    char digits[8];
    const auto [ptr, ec] = std::to_chars(digits, digits + sizeof(digits), value, 16);
    if (ec == std::errc{}) {
        out.append(digits, static_cast<size_t>(ptr - digits));
    }
}

constexpr uint32_t kResultSuccess = 0;
using RuntimeProfileClock = std::chrono::steady_clock;

uint64_t
RuntimeProfileElapsedNanoseconds(RuntimeProfileClock::time_point start) {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            RuntimeProfileClock::now() - start)
            .count());
}

class RuntimeProfileScope {
  public:
    RuntimeProfileScope(bool enabled, uint64_t& accumulator)
        : mAccumulator(enabled ? &accumulator : nullptr),
          mStart(enabled ? RuntimeProfileClock::now()
                         : RuntimeProfileClock::time_point{}) {}

    ~RuntimeProfileScope() {
        if (mAccumulator != nullptr) {
            *mAccumulator += RuntimeProfileElapsedNanoseconds(mStart);
        }
    }

  private:
    uint64_t* mAccumulator;
    RuntimeProfileClock::time_point mStart;
};

constexpr uint32_t kCurrentProcessHandle = 0xFFFF8001U;
constexpr uint32_t kCurrentThreadHandle = 0xFFFF8000U;
constexpr size_t kResourceAddressArbiter = 8;
constexpr size_t kResourceCommit = 1;
constexpr size_t kResourceEvent = 3;
constexpr size_t kResourceSemaphore = 5;
constexpr size_t kResourceMutex = 4;
constexpr size_t kResourceTimer = 6;
// Kernel results (Azahar svc.cpp / errors.h).
constexpr uint32_t kResultTimeout = 0x09401BFEU;
// GetProcessId / GetThreadId: a single application process.
constexpr uint32_t kApplicationProcessId = 0x28U;
constexpr uint32_t kFirstThreadId = 0x100U;
constexpr uint32_t kResultOutOfRangeKernel = 0xD8E007FDU;
constexpr uint32_t kResultInvalidCombinationKernel = 0xE0E01BEEU;
constexpr uint32_t kResultInvalidAddress = 0xE0E01BF5U;
constexpr uint32_t kResultInvalidEnumValueKernel = 0xD8E007EDU;
constexpr uint32_t kResultInvalidHandleKernel = 0xD8E007F7U;
constexpr uint32_t kResultNotImplementedOs = 0xE0E01BF4U;
// Physical address of FCRAM, where the linear heap starts (Azahar Memory::FCRAM_PADDR).
constexpr uint32_t kCtrFcramPhysicalAddress = 0x20000000U;
constexpr size_t kResourceThread = 2;
constexpr uint32_t kMemoryOperationMask = 0xFFU;
constexpr uint32_t kMemoryOperationCommit = 3U;
constexpr uint32_t kMemoryOperationLinear = 0x10000U;
// The other ControlMemory operations and their results (Azahar svc.cpp,
// process.cpp and errors.h).
constexpr uint32_t kMemoryOperationFree = 1U;
constexpr uint32_t kMemoryOperationMap = 4U;
constexpr uint32_t kMemoryOperationUnmap = 5U;
constexpr uint32_t kMemoryOperationProtect = 6U;
constexpr uint32_t kResultMisalignedAddress = 0xE0E01BF1U;
constexpr uint32_t kResultMisalignedSize = 0xE0E01BF2U;
constexpr uint32_t kResultInvalidAddressState = 0xE0A01BF5U;
// Heap virtual range of an application (Azahar Memory::HEAP_VADDR, _END).
constexpr uint32_t kCtrHeapVirtualAddress = 0x08000000U;
constexpr uint32_t kCtrHeapVirtualEnd = 0x10000000U;
constexpr uint64_t kCtrArm11TicksPerSecond = 268111856ULL;
constexpr uint64_t kNanosecondsPerSecond = 1'000'000'000ULL;
constexpr uint32_t kSrvRegisterClientRequest = 0x00010002U;
constexpr uint32_t kSrvRegisterClientResponse = 0x00010040U;
constexpr uint32_t kSrvEnableNotificationRequest = 0x00020000U;
constexpr uint32_t kSrvEnableNotificationResponse = 0x00020042U;
constexpr uint32_t kSrvGetServiceHandleRequest = 0x00050100U;
// Subscribe / Unsubscribe(notification id): no notification is ever published.
constexpr uint32_t kSrvSubscribeRequest = 0x00090040U;
constexpr uint32_t kSrvUnsubscribeRequest = 0x000A0040U;
constexpr uint32_t kSrvGetServiceHandleResponse = 0x00050042U;
constexpr uint32_t kAptGetLockHandleRequest = 0x00010040U;
constexpr uint32_t kAptGetLockHandleResponse = 0x000100C2U;
constexpr uint32_t kAptInitializeRequest = 0x00020080U;
constexpr uint32_t kAptInitializeResponse = 0x00020043U;
constexpr uint32_t kAptEnableRequest = 0x00030040U;
constexpr uint32_t kAptEnableResponse = 0x00030040U;
constexpr uint32_t kAptNotifyToWaitRequest = 0x00430040U;
constexpr uint32_t kAptNotifyToWaitResponse = 0x00430040U;
constexpr uint32_t kAptReceiveParameterRequest = 0x000D0080U;
constexpr uint32_t kAptReceiveParameterResponse = 0x000D0104U;
// Library applet (Azahar apt.cpp/applet_manager.cpp).
constexpr uint32_t kAptGetAppletInfoRequest = 0x00060040U;
constexpr uint32_t kAptGetAppletInfoResponse = 0x000601C0U;
constexpr uint32_t kAptIsRegisteredRequest = 0x00090040U;
constexpr uint32_t kAptIsRegisteredResponse = 0x00090080U;
constexpr uint32_t kAptSendParameterRequest = 0x000C0104U;
constexpr uint32_t kAptGlanceParameterRequest = 0x000E0080U;
constexpr uint32_t kAptGlanceParameterResponse = 0x000E0104U;
constexpr uint32_t kAptPreloadLibraryAppletRequest = 0x00160040U;
constexpr uint32_t kAptFinishPreloadingLibraryAppletRequest = 0x00170040U;
constexpr uint32_t kAptPrepareToStartLibraryAppletRequest = 0x00180040U;
constexpr uint32_t kAptStartLibraryAppletRequest = 0x001E0084U;
constexpr uint32_t kAptSignalWakeup = 0x1U;
constexpr uint32_t kAptSignalRequest = 0x2U;
constexpr uint32_t kAptSignalResponse = 0x3U;
constexpr uint32_t kAptSignalMessage = 0x5U;
constexpr uint32_t kAptSignalWakeupByExit = 0xAU;
constexpr uint32_t kAptSignalWakeupByCancel = 0xCU;
// Result: description | Applet module (51) << 10 | summary << 21 | level << 27.
constexpr uint32_t kAptResultNotFound = 0xC880CFFAU;       // NotFound/NotFound/Status
constexpr uint32_t kAptResultAlreadyExists = 0xC8A0CFFCU;  // AlreadyExists/InvalidState
constexpr uint32_t kAptResultNoData = 0xC8A0CFEFU;         // NoData/InvalidState
constexpr uint32_t kAptResultParameterPresent = 0xC8A0CC02U;
constexpr uint32_t kAptResultAppletNotSupported = 0xD8C0CFFAU;  // NotSupported/Permanent
constexpr uint32_t kAptAppletUtilityRequest = 0x004B00C2U;
constexpr uint32_t kAptAppletUtilityResponse = 0x004B0082U;
constexpr uint32_t kAptUtilitySleepIfShellClosed = 4U;
constexpr uint32_t kAptUtilityUnlockTransition = 7U;
// Sleep query reply, capture buffer info, CPU time limit and screen capture
// post permission (Azahar apt.cpp).
constexpr uint32_t kAptReplySleepQueryRequest = 0x003E0080U;
constexpr uint32_t kAptSendCaptureBufferInfoRequest = 0x00400042U;
constexpr uint32_t kAptReceiveCaptureBufferInfoRequest = 0x00410040U;
constexpr uint32_t kAptReceiveCaptureBufferInfoResponse = 0x00410082U;
constexpr uint32_t kAptSetAppCpuTimeLimitRequest = 0x004F0080U;
constexpr uint32_t kAptGetAppCpuTimeLimitRequest = 0x00500040U;
constexpr uint32_t kAptGetAppCpuTimeLimitResponse = 0x00500080U;
constexpr uint32_t kAptSetScreenCapturePostPermissionRequest = 0x00550040U;
// GetTargetPlatform (3dbrew: CheckNew3DSApp), CheckNew3DS and
// GetApplicationRunningMode (Azahar apt_u.cpp, applet_manager.cpp, ptm.cpp).
constexpr uint32_t kAptGetTargetPlatformRequest = 0x01010000U;
constexpr uint32_t kAptGetTargetPlatformResponse = 0x01010080U;
constexpr uint32_t kAptCheckNew3dsRequest = 0x01020000U;
constexpr uint32_t kAptCheckNew3dsResponse = 0x01020080U;
constexpr uint32_t kAptGetApplicationRunningModeRequest = 0x01030000U;
constexpr uint32_t kAptGetApplicationRunningModeResponse = 0x01030080U;
// APPMEMTYPE in the shared config page: 6 and 7 are New 3DS memory types.
constexpr uint32_t kConfigAppMemTypeAddress = 0x1FF80030U;
constexpr uint32_t kAptGetScreenCapturePostPermissionRequest = 0x00560000U;
constexpr uint32_t kAptGetScreenCapturePostPermissionResponse = 0x00560080U;
constexpr uint32_t kAptWrapRequest = 0x00460104U;
constexpr uint32_t kAptWrapResponse = 0x00460044U;
constexpr uint32_t kAptUnwrapRequest = 0x00470104U;
constexpr uint32_t kAptUnwrapResponse = 0x00470044U;
// Azahar's Unwrap failure: description 1, module PS (65), WrongArgument, Status.
constexpr uint32_t kAptUnwrapMacMismatch = 0xC9010401U;
constexpr uint32_t kFsInitializeRequest = 0x08010002U;
constexpr uint32_t kFsInitializeResponse = 0x08010040U;
constexpr uint32_t kFsInitializeWithSdkVersionRequest = 0x08610042U;
constexpr uint32_t kFsInitializeWithSdkVersionResponse = 0x08610040U;
constexpr uint32_t kFsSetPriorityRequest = 0x08620040U;
constexpr uint32_t kFsSetPriorityResponse = 0x08620040U;
constexpr uint32_t kFsGetPriorityRequest = 0x08630000U;
constexpr uint32_t kFsGetPriorityResponse = 0x08630080U;
constexpr uint32_t kFsOpenFileRequest = 0x080201C2U;
constexpr uint32_t kFsOpenFileResponse = 0x08020042U;
constexpr uint32_t kFsOpenFileDirectlyRequest = 0x08030204U;
constexpr uint32_t kFsOpenFileDirectlyResponse = 0x08030042U;
constexpr uint32_t kFsCreateFileRequest = 0x08080202U;
constexpr uint32_t kFsDeleteFileRequest = 0x08040142U;
constexpr uint32_t kFsDeleteFileResponse = 0x08040040U;
constexpr uint32_t kFsInvalidPath = 0xE0E046BEU;
constexpr uint32_t kFsCommandNotAllowed = 0xD9004676U;
constexpr uint32_t kFsCreateFileResponse = 0x08080040U;
constexpr uint32_t kFsOpenDirectoryRequest = 0x080B0102U;
constexpr uint32_t kFsOpenDirectoryResponse = 0x080B0042U;
// CreateDirectory(transaction, archive, path type, path size, attributes, path).
constexpr uint32_t kFsCreateDirectoryRequest = 0x08090182U;
constexpr uint32_t kFsCreateDirectoryResponse = 0x08090040U;
constexpr uint32_t kFsDirectoryAlreadyExists = 0xC82044B9U;
// DeleteDirectory(transaction, archive, path type, path size, path): only an
// empty directory, as Azahar's SaveDataArchive.
constexpr uint32_t kFsDeleteDirectoryRequest = 0x08060142U;
constexpr uint32_t kFsDeleteDirectoryResponse = 0x08060040U;
constexpr uint32_t kFsDirectoryNotEmpty = 0xC92044F0U;
// RenameFile(transaction, source archive, type, size, destination archive,
// type, size, source path in static buffer 0, destination path in buffer 1).
constexpr uint32_t kFsRenameFileRequest = 0x08050244U;
constexpr uint32_t kFsRenameFileResponse = 0x08050040U;
// GetArchiveResource(media): sector size, cluster size, capacity and free
// clusters. IsSdmcDetected / IsSdmcWritable: a bool after the result.
constexpr uint32_t kFsGetArchiveResourceRequest = 0x08490040U;
constexpr uint32_t kFsGetArchiveResourceResponse = 0x08490140U;
constexpr uint32_t kFsGetFreeBytesRequest = 0x08120080U;
constexpr uint32_t kFsGetFreeBytesResponse = 0x081200C0U;
constexpr uint32_t kFsIsSdmcDetectedRequest = 0x08170000U;
constexpr uint32_t kFsIsSdmcDetectedResponse = 0x08170080U;
constexpr uint32_t kFsIsSdmcWritableRequest = 0x08180000U;
constexpr uint32_t kFsIsSdmcWritableResponse = 0x08180080U;
constexpr uint32_t kDirectoryReadRequest = 0x08010042U;
constexpr uint32_t kDirectoryReadResponse = 0x08010082U;
constexpr uint32_t kDirectoryCloseRequest = 0x08020000U;
constexpr uint32_t kDirectoryCloseResponse = 0x08020040U;
// FS directory entry (Azahar file_sys/directory_backend.h).
constexpr uint32_t kDirectoryEntrySize = 0x228U;
constexpr uint32_t kFsPathNotFound = 0xC8804471U;
constexpr uint32_t kFsUnexpectedFileOrDirectory = 0xE0C04702U;
constexpr std::string_view kFsDirectoryType = "client_session:directory";
constexpr uint32_t kFsOpenArchiveRequest = 0x080C00C2U;
constexpr uint32_t kFsOpenArchiveResponse = 0x080C00C0U;
constexpr uint32_t kFsControlArchiveRequest = 0x080D0144U;
constexpr uint32_t kFsControlArchiveResponse = 0x080D0040U;
constexpr uint32_t kFsCloseArchiveRequest = 0x080E0080U;
constexpr uint32_t kFsGetFormatInfoRequest = 0x084500C2U;
constexpr uint32_t kFsGetFormatInfoResponse = 0x08450140U;
constexpr uint32_t kFsFormatSaveDataRequest = 0x084C0242U;
constexpr uint32_t kFsFormatSaveDataResponse = 0x084C0040U;
constexpr uint32_t kFsNotFormatted = 0xC8A04554U;
// Azahar's ArchiveIdCode::OtherSaveDataGeneral and OtherSaveDataPermitted, and
// ResultGamecardNotInserted (file_sys/errors.h).
constexpr uint32_t kFsOtherSaveDataGeneralArchiveId = 0x567890B2U;
constexpr uint32_t kFsOtherSaveDataPermittedArchiveId = 0x567890B4U;
constexpr uint32_t kFsGamecardNotInserted = 0xC880448DU;
constexpr uint32_t kFsCloseArchiveResponse = 0x080E0040U;
constexpr uint32_t kFsInvalidArchiveHandle = 0xC8804465U;
constexpr uint32_t kFsFileNotFound = 0xC8804470U;
constexpr uint32_t kFsFileAlreadyExists = 0xC82044B4U;
// CTR result fields: level / summary / module / description. Known FS
// errors follow the FS service contract; the bool backend API cannot retain
// a device-specific failure reason, so use an explicit FS/Internal result.
constexpr uint32_t kFsBackendFailure = 0xD9604400U;
constexpr uint32_t kFsInvalidOpenFlags = 0xC92044E6U;
constexpr uint32_t kFsOutOfRange = 0xE0E046C1U;
constexpr uint32_t kFsNotImplemented = 0xD8C047F4U;
constexpr uint32_t kInvalidBufferDescriptor = 0xD9001830U;
constexpr uint32_t kInvalidSessionHandle = 0xD8E007F7U;
constexpr uint32_t kSessionClosed = 0xC920181AU;
constexpr uint32_t kFsSaveDataArchiveId = 4U;
// SelfNCCH: RomFS and ExeFS (icon/banner/logo) of the title itself. Azahar
// results (file_sys/errors.h) for OpenFile/Read on this archive.
constexpr uint32_t kFsSelfNcchArchiveId = 3U;
constexpr std::string_view kExeFsSectionFileType = "client_session:file:exefs";
constexpr uint32_t kFsRomFsNotFound = 0xC8804464U;
constexpr uint32_t kFsExeFsSectionNotFound = 0xC8804637U;
constexpr uint32_t kFsUnsupportedOpenFlags = 0xE0C046F8U;
constexpr uint32_t kFsIncorrectExeFsReadSize = 0xE0C046F9U;
// ExtSaveData (6, the title's own) and SharedExtSaveData (7, the system's: Play
// Coins 0xF000000B etc.). Folder backend: <save parent>/extdata/<media>/
// <high id>/<low id>/ (CtrExtDataDirectory). 12-byte binary path:
// u32 media, u32 low id, u32 high id (as in Azahar).
constexpr uint32_t kFsExtSaveDataArchiveId = 6U;
constexpr uint32_t kFsSharedExtSaveDataArchiveId = 7U;
constexpr uint32_t kFsExtDataNotFound = 0xC8804478U;
constexpr uint32_t kFsCreateExtSaveDataRequest = 0x08510242U;
constexpr uint32_t kFsCreateExtSaveDataResponse = 0x08510042U;
// DeleteExtSaveData(ExtSaveDataInfo: u8 media, u8, u16, u32 low, u32 high, u32).
constexpr uint32_t kFsDeleteExtSaveDataRequest = 0x08520100U;
constexpr uint32_t kFsDeleteExtSaveDataResponse = 0x08520040U;
constexpr uint32_t kPlayCoinsExtDataLow = 0xF000000BU;

inline bool IsCtrExtDataArchiveId(uint32_t id) {
    return id == kFsExtSaveDataArchiveId || id == kFsSharedExtSaveDataArchiveId;
}

// SDMC (id 9, empty path): the SD card, as Azahar's virtual SD for any title.
// Folder backend: <save parent>/sdmc/ (CtrSdmcDirectory), created on open.
constexpr uint32_t kFsSdmcArchiveId = 9U;

// Archives whose files and directories live in a host folder (folder backend).
inline bool IsCtrFolderArchiveId(uint32_t id) {
    return id == kFsSaveDataArchiveId || IsCtrExtDataArchiveId(id) || id == kFsSdmcArchiveId;
}

inline std::filesystem::path CtrExtDataBaseDirectory(const std::filesystem::path& saveDirectory) {
    auto normal = saveDirectory.lexically_normal();
    if (!normal.has_filename()) normal = normal.parent_path();
    return normal.parent_path() / "extdata";
}

inline std::filesystem::path CtrSdmcDirectory(const std::filesystem::path& saveDirectory) {
    return CtrExtDataBaseDirectory(saveDirectory).parent_path() / "sdmc";
}

inline std::filesystem::path CtrExtDataDirectory(const std::filesystem::path& saveDirectory,
                                                 uint32_t media, uint32_t low, uint32_t high) {
    char highText[9], lowText[9];
    std::snprintf(highText, sizeof(highText), "%08x", high);
    std::snprintf(lowText, sizeof(lowText), "%08x", low);
    return CtrExtDataBaseDirectory(saveDirectory) / std::to_string(media) / highText / lowText;
}
// OpenLinkFile: a second handle to the same file (used for concurrent RomFS reads).
constexpr uint32_t kFileOpenLinkFileRequest = 0x080C0000U;
constexpr uint32_t kFileOpenLinkFileResponse = 0x080C0042U;
constexpr uint32_t kFileReadRequest = 0x080200C2U;
constexpr uint32_t kFileReadResponse = 0x08020082U;
constexpr uint32_t kFileWriteRequest = 0x08030102U;
constexpr uint32_t kFileWriteResponse = 0x08030082U;
constexpr uint32_t kFileGetSizeRequest = 0x08040000U;
constexpr uint32_t kFileGetSizeResponse = 0x080400C0U;
constexpr uint32_t kFileSetSizeRequest = 0x08050080U;
constexpr uint32_t kFileSetSizeResponse = 0x08050040U;
constexpr uint32_t kFileCloseRequest = 0x08080000U;
constexpr uint32_t kFileCloseResponse = 0x08080040U;
constexpr uint32_t kFileFlushRequest = 0x08090000U;
// FSFILE SetPriority / GetPriority (title file I/O priority requests).
constexpr uint32_t kFileSetPriorityRequest = 0x080A0040U;
constexpr uint32_t kFileSetPriorityResponse = 0x080A0040U;
constexpr uint32_t kFileGetPriorityRequest = 0x080B0000U;
constexpr uint32_t kFileGetPriorityResponse = 0x080B0080U;
constexpr uint32_t kFileFlushResponse = 0x08090040U;
constexpr uint32_t kGspAcquireRightRequest = 0x00160042U;
constexpr uint32_t kGspAcquireRightResponse = 0x00160040U;
constexpr uint32_t kGspReleaseRightRequest = 0x00170000U;
constexpr uint32_t kGspReleaseRightResponse = 0x00170040U;
constexpr uint32_t kGspImportDisplayCaptureInfoRequest = 0x00180000U;
constexpr uint32_t kGspImportDisplayCaptureInfoResponse = 0x00180240U;
constexpr uint32_t kGspSaveVramSysAreaRequest = 0x00190000U;
constexpr uint32_t kGspSaveVramSysAreaResponse = 0x00190040U;
constexpr uint32_t kGspRestoreVramSysAreaRequest = 0x001A0000U;
constexpr uint32_t kGspRestoreVramSysAreaResponse = 0x001A0040U;
constexpr uint32_t kGspSetAxiConfigQoSModeRequest = 0x00100040U;
constexpr uint32_t kGspSetAxiConfigQoSModeResponse = 0x00100040U;
constexpr uint32_t kGspSetLedForceOffRequest = 0x001C0040U;
constexpr uint32_t kGspSetLedForceOffResponse = 0x001C0040U;
constexpr uint32_t kGspWriteHwRegsRequest = 0x00010082U;
constexpr uint32_t kGspWriteHwRegsResponse = 0x00010040U;
constexpr uint32_t kGspWriteHwRegsWithMaskRequest = 0x00020084U;
constexpr uint32_t kGspWriteHwRegsWithMaskResponse = 0x00020040U;
constexpr uint32_t kGspReadHwRegsRequest = 0x00040080U;
constexpr uint32_t kGspReadHwRegsResponse = 0x00040042U;
constexpr uint32_t kGspReadHwRegsErrorResponse = 0x00040040U;
// Azahar's gsp_gpu.cpp: ResultRegsOutOfRangeOrMisaligned, ResultRegsMisaligned.
constexpr uint32_t kGspResultRegsOutOfRangeOrMisaligned = 0xE0E02A01U;
constexpr uint32_t kGspResultRegsMisaligned = 0xE0E02BF2U;
constexpr uint32_t kGspSetBufferSwapRequest = 0x00050200U;
constexpr uint32_t kGspSetBufferSwapResponse = 0x00050040U;
constexpr uint32_t kGspTriggerCommandQueueRequest = 0x000C0000U;
constexpr uint32_t kGspTriggerCommandQueueResponse = 0x000C0040U;
constexpr uint32_t kGspRegisterInterruptRelayQueueRequest = 0x00130042U;
constexpr uint32_t kGspRegisterInterruptRelayQueueResponse = 0x00130082U;
constexpr uint32_t kGspFirstInitialization = 0x00002A07U;
constexpr uint32_t kGspSetInternalPrioritiesRequest = 0x001E0080U;
constexpr uint32_t kGspSetInternalPrioritiesResponse = 0x001E0040U;
constexpr uint32_t kGspFlushDataCacheRequest = 0x00080082U;
constexpr uint32_t kGspFlushDataCacheResponse = 0x00080040U;
constexpr uint32_t kGspInvalidateDataCacheRequest = 0x00090082U;
constexpr uint32_t kGspInvalidateDataCacheResponse = 0x00090040U;
// StoreDataCache(address, size, process handle): the same check as FlushDataCache.
constexpr uint32_t kGspStoreDataCacheRequest = 0x001F0082U;
constexpr uint32_t kGspStoreDataCacheResponse = 0x001F0040U;
constexpr uint32_t kGspSetLcdForceBlackRequest = 0x000B0040U;
constexpr uint32_t kGspSetLcdForceBlackResponse = 0x000B0040U;
constexpr uint32_t kDspLoadComponentRequest = 0x001100C2U;
constexpr uint32_t kDspLoadComponentResponse = 0x00110082U;
constexpr uint32_t kDspRegisterInterruptEventsRequest = 0x00150082U;
constexpr uint32_t kDspRegisterInterruptEventsResponse = 0x00150040U;
constexpr uint32_t kDspGetSemaphoreEventHandleRequest = 0x00160000U;
constexpr uint32_t kDspGetSemaphoreEventHandleResponse = 0x00160042U;
constexpr uint32_t kDspSetSemaphoreMaskRequest = 0x00170040U;
constexpr uint32_t kDspSetSemaphoreMaskResponse = 0x00170040U;
constexpr uint32_t kDspWriteProcessPipeRequest = 0x000D0082U;
constexpr uint32_t kDspWriteProcessPipeResponse = 0x000D0040U;
constexpr uint32_t kDspSetSemaphoreRequest = 0x00070040U;
constexpr uint32_t kDspSetSemaphoreResponse = 0x00070040U;
constexpr uint32_t kDspReadPipeIfPossibleRequest = 0x001000C0U;
constexpr uint32_t kDspReadPipeIfPossibleResponse = 0x00100082U;
constexpr uint32_t kDspConvertProcessAddressRequest = 0x000C0040U;
constexpr uint32_t kDspConvertProcessAddressResponse = 0x000C0080U;
constexpr uint32_t kDspGetHeadphoneStatusRequest = 0x001F0000U;
constexpr uint32_t kDspGetHeadphoneStatusResponse = 0x001F0080U;
// FlushDataCache / InvalidateDataCache(address, size, process handle): the
// host has no data cache to flush, as in Azahar.
constexpr uint32_t kDspFlushDataCacheRequest = 0x00130082U;
constexpr uint32_t kDspInvalidateDataCacheRequest = 0x00140082U;
constexpr uint32_t kDspRamVirtualAddress = 0x1FF00000U;
constexpr uint32_t kDspRamArmWindowOffset = 0x00040000U;
constexpr uint32_t kDspAudioPipe = 2U;
constexpr std::array<uint16_t, 15> kDspHleAudioStructAddresses{
    0xBFFF, 0x9E92, 0x8680, 0xA792, 0x9430, 0x8400, 0x8540, 0x9492,
    0x8710, 0x8410, 0xA912, 0xAA12, 0xAAD2, 0xAC52, 0xAC5C,
};
constexpr uint32_t kCopyHandleDescriptor = 0x00000000U;
constexpr uint32_t kTwoCopyHandlesDescriptor = 0x04000000U;
constexpr uint32_t kMoveHandleDescriptor = 0x10U;
constexpr uint32_t kTwoMoveHandlesDescriptor = 0x04000010U;
// err:f ThrowFatalError: header + the 0x80-byte ERRF_FatalErrInfo.
constexpr uint32_t kErrfThrowFatalErrorRequest = 0x00010800U;
constexpr uint32_t kCallingPidDescriptor = 0x20U;
// The console user name: the cfg:u username block and the text the software
// keyboard returns (Azahar's default keyboard returns the username).
constexpr std::u16string_view kDefaultConsoleUsername = u"Player";
constexpr uint32_t kCfgGetConfigRequest = 0x00010082U;
constexpr uint32_t kCfgGetConfigResponse = 0x00010042U;
constexpr uint32_t kCfgSoundOutputModeBlockId = 0x00070001U;
constexpr uint32_t kCfgLanguageBlockId = 0x000A0002U;
constexpr uint32_t kCfgStereoCameraSettingsBlockId = 0x00050005U;
constexpr uint32_t kCfgGetRegionRequest = 0x00020000U;
constexpr uint32_t kCfgGetRegionResponse = 0x00020080U;
constexpr uint32_t kCfgGetTransferableIdRequest = 0x00030040U;
constexpr uint32_t kCfgGetTransferableIdResponse = 0x000300C0U;
constexpr uint32_t kCfgIsCoppacsSupportedRequest = 0x00040000U;
constexpr uint32_t kCfgIsCoppacsSupportedResponse = 0x00040080U;
// frd:u / frd:a (Azahar service/frd): the console is never logged in to the
// friend server and has no friends; the user is the console user name with
// Azahar's standard Mii.
constexpr uint32_t kFrdHasLoggedInRequest = 0x00010000U;
constexpr uint32_t kFrdIsOnlineRequest = 0x00020000U;
constexpr uint32_t kFrdGetMyFriendKeyRequest = 0x00050000U;
constexpr uint32_t kFrdGetMyPreferenceRequest = 0x00060000U;
constexpr uint32_t kFrdGetMyProfileRequest = 0x00070000U;
constexpr uint32_t kFrdGetMyPresenceRequest = 0x00080000U;
constexpr uint32_t kFrdGetMyScreenNameRequest = 0x00090000U;
constexpr uint32_t kFrdGetMyMiiRequest = 0x000A0000U;
constexpr uint32_t kFrdGetFriendKeyListRequest = 0x00110080U;
constexpr uint32_t kFrdUpdateGameModeDescriptionRequest = 0x001D0002U;
constexpr uint32_t kFrdAttachToEventNotificationRequest = 0x00200002U;
constexpr uint32_t kFrdSetNotificationMaskRequest = 0x00210040U;
constexpr uint32_t kFrdGetLastResponseResultRequest = 0x00230000U;
constexpr uint32_t kFrdSetClientSdkVersionRequest = 0x00320042U;
constexpr uint32_t kFrdMyPresenceSize = 0x12CU;
constexpr uint32_t kFrdFriendKeySize = 0x10U;
// ptm:u (Azahar service/ptm): shell open, battery full and not charging,
// pedometer off, no steps.
constexpr uint32_t kPtmGetAdapterStateRequest = 0x00050000U;
constexpr uint32_t kPtmGetShellStateRequest = 0x00060000U;
constexpr uint32_t kPtmGetBatteryLevelRequest = 0x00070000U;
constexpr uint32_t kPtmGetBatteryChargeStateRequest = 0x00080000U;
constexpr uint32_t kPtmGetPedometerStateRequest = 0x00090000U;
constexpr uint32_t kPtmGetStepHistoryRequest = 0x000B00C2U;
constexpr uint32_t kPtmGetStepHistoryResponse = 0x000B0042U;
constexpr uint32_t kPtmGetTotalStepCountRequest = 0x000C0000U;
constexpr uint32_t kPtmBatteryLevelFull = 5U;
constexpr uint32_t kHidGetIpcHandlesRequest = 0x000A0000U;
constexpr uint32_t kHidGetIpcHandlesResponse = 0x000A0047U;
constexpr uint32_t kSixCopyHandlesDescriptor = 0x14000000U;
constexpr uint32_t kHidEnableAccelerometerRequest = 0x00110000U;
constexpr uint32_t kHidEnableAccelerometerResponse = 0x00110040U;
constexpr uint32_t kHidDisableAccelerometerRequest = 0x00120000U;
constexpr uint32_t kHidDisableAccelerometerResponse = 0x00120040U;
constexpr uint32_t kHidEnableGyroscopeRequest = 0x00130000U;
constexpr uint32_t kHidEnableGyroscopeResponse = 0x00130040U;
constexpr uint32_t kHidDisableGyroscopeRequest = 0x00140000U;
constexpr uint32_t kHidDisableGyroscopeResponse = 0x00140040U;
constexpr uint32_t kHidGetGyroscopeCoefficientRequest = 0x00150000U;
constexpr uint32_t kHidGetGyroscopeCoefficientResponse = 0x00150080U;
constexpr uint32_t kHidGetGyroscopeCalibrationRequest = 0x00160000U;
constexpr uint32_t kHidGetGyroscopeCalibrationResponse = 0x00160180U;
constexpr uint32_t kHidPadIndexResetTicksOffset = 0x00U;
constexpr uint32_t kHidPadIndexResetTicksPreviousOffset = 0x08U;
constexpr uint32_t kHidPadIndexOffset = 0x10U;
constexpr uint32_t kHidPadCurrentStateOffset = 0x1CU;
constexpr uint32_t kHidPadEntriesOffset = 0x28U;
constexpr uint32_t kHidPadEntrySize = 0x10U;
constexpr uint32_t kHidTouchIndexResetTicksOffset = 0xA8U;
constexpr uint32_t kHidTouchIndexResetTicksPreviousOffset = 0xB0U;
constexpr uint32_t kHidTouchIndexOffset = 0xB8U;
constexpr uint32_t kHidTouchEntriesOffset = 0xC8U;
constexpr uint32_t kHidTouchEntrySize = 0x08U;
constexpr uint32_t kHidAccelerometerIndexResetTicksOffset = 0x108U;
constexpr uint32_t kHidAccelerometerIndexResetTicksPreviousOffset = 0x110U;
constexpr uint32_t kHidAccelerometerIndexOffset = 0x118U;
constexpr uint32_t kHidAccelerometerRawEntryOffset = 0x120U;
constexpr uint32_t kHidAccelerometerEntriesOffset = 0x128U;
constexpr uint32_t kHidAccelerometerEntrySize = 0x06U;
// CTR/libctru gyro section begins after all eight 6-byte accel records.
// Starting four bytes early aliases the final accel sample and shifts every
// gyro field from the native consumer, even though host calibration looks OK.
constexpr uint32_t kHidGyroscopeIndexResetTicksOffset =
    kHidAccelerometerEntriesOffset + 8U * kHidAccelerometerEntrySize;
constexpr uint32_t kHidGyroscopeIndexResetTicksPreviousOffset = kHidGyroscopeIndexResetTicksOffset + 8U;
constexpr uint32_t kHidGyroscopeIndexOffset = kHidGyroscopeIndexResetTicksOffset + 0x10U;
constexpr uint32_t kHidGyroscopeRawEntryOffset = kHidGyroscopeIndexResetTicksOffset + 0x18U;
constexpr uint32_t kHidGyroscopeEntriesOffset = kHidGyroscopeIndexResetTicksOffset + 0x20U;
constexpr uint32_t kHidGyroscopeEntrySize = 0x06U;
static_assert(kHidGyroscopeIndexResetTicksOffset == 0x158U);
static_assert(kHidGyroscopeEntriesOffset == 0x178U);
constexpr uint32_t kHidCircleRight = 1U << 28U;
constexpr uint32_t kHidCircleLeft = 1U << 29U;
constexpr uint32_t kHidCircleUp = 1U << 30U;
constexpr uint32_t kHidCircleDown = 1U << 31U;
// ir:rst (New 3DS C-Stick + ZL/ZR, Azahar service/ir/ir_rst.{h,cpp}).
constexpr uint32_t kIrRstGetHandlesRequest = 0x00010000U;
constexpr uint32_t kIrRstGetHandlesResponse = 0x00010043U;
constexpr uint32_t kIrRstInitializeRequest = 0x00020080U;
constexpr uint32_t kIrRstInitializeResponse = 0x00020040U;
constexpr uint32_t kIrRstShutdownRequest = 0x00030000U;
constexpr uint32_t kIrRstShutdownResponse = 0x00030040U;
constexpr uint32_t kIrRstIndexResetTicksOffset = 0x00U;
constexpr uint32_t kIrRstIndexResetTicksPreviousOffset = 0x08U;
constexpr uint32_t kIrRstIndexOffset = 0x10U;
constexpr uint32_t kIrRstEntriesOffset = 0x18U;
constexpr uint32_t kIrRstEntrySize = 0x10U;
constexpr uint32_t kIrRstCStickRight = 1U << 24U;
constexpr uint32_t kIrRstCStickLeft = 1U << 25U;
constexpr uint32_t kIrRstCStickUp = 1U << 26U;
constexpr uint32_t kIrRstCStickDown = 1U << 27U;
constexpr uint32_t kIrRstDefaultUpdatePeriodMs = 10U;
constexpr uint32_t kIrRstMaxUpdatePeriodMs = 1000U;
// ir:USER (Circle Pad Pro / New 3DS ExtraHID over IR shared memory).
constexpr uint32_t kIrUserFinalizeIrNopRequest = 0x00020000U;
constexpr uint32_t kIrUserFinalizeIrNopResponse = 0x00020040U;
constexpr uint32_t kIrUserClearReceiveBufferRequest = 0x00030000U;
constexpr uint32_t kIrUserClearReceiveBufferResponse = 0x00030040U;
constexpr uint32_t kIrUserClearSendBufferRequest = 0x00040000U;
constexpr uint32_t kIrUserClearSendBufferResponse = 0x00040040U;
constexpr uint32_t kIrUserRequireConnectionRequest = 0x00060040U;
constexpr uint32_t kIrUserRequireConnectionResponse = 0x00060040U;
constexpr uint32_t kIrUserDisconnectRequest = 0x00090000U;
constexpr uint32_t kIrUserDisconnectResponse = 0x00090040U;
constexpr uint32_t kIrUserGetReceiveEventRequest = 0x000A0000U;
constexpr uint32_t kIrUserGetReceiveEventResponse = 0x000A0042U;
constexpr uint32_t kIrUserGetSendEventRequest = 0x000B0000U;
constexpr uint32_t kIrUserGetSendEventResponse = 0x000B0042U;
constexpr uint32_t kIrUserGetConnectionStatusEventRequest = 0x000C0000U;
constexpr uint32_t kIrUserGetConnectionStatusEventResponse = 0x000C0042U;
constexpr uint32_t kIrUserSendIrNopRequest = 0x000D0042U;
constexpr uint32_t kIrUserSendIrNopResponse = 0x000D0040U;
constexpr uint32_t kIrUserGetConnectionStatusRequest = 0x00130000U;
constexpr uint32_t kIrUserGetConnectionStatusResponse = 0x00130080U;
constexpr uint32_t kIrUserGetTryingToConnectStatusRequest = 0x00140000U;
constexpr uint32_t kIrUserGetTryingToConnectStatusResponse = 0x00140080U;
constexpr uint32_t kIrUserGetConnectionRoleRequest = 0x00170000U;
constexpr uint32_t kIrUserGetConnectionRoleResponse = 0x00170080U;
constexpr uint32_t kIrUserInitializeIrNopSharedRequest = 0x00180182U;
constexpr uint32_t kIrUserInitializeIrNopSharedResponse = 0x00180040U;
constexpr uint32_t kIrUserReleaseReceivedDataRequest = 0x00190040U;
constexpr uint32_t kIrUserReleaseReceivedDataResponse = 0x00190040U;
constexpr uint32_t kIrUserSharedHeaderSize = 0x10U;
constexpr uint32_t kIrUserBufferInfoOffset = 0x10U;
constexpr uint32_t kIrUserPacketsOffset = 0x20U;
constexpr uint32_t kIrUserPacketInfoSize = 0x08U;
constexpr uint32_t kIrUserDefaultPollPeriodMs = 10U;
constexpr uint32_t kIrUserMaxPollPeriodMs = 1000U;
constexpr uint32_t kIrUserResultNotConnected = 0xC8A0CC0DU;
constexpr uint32_t kIrUserResultNoData = 0xC880CC0EU;

inline uint8_t ComputeIrUserCrc8(std::span<const uint8_t> data) noexcept {
    uint8_t crc = 0U;
    for (const uint8_t byte : data) {
        crc ^= byte;
        for (int bit = 0; bit < 8; ++bit) {
            crc = (crc & 0x80U) != 0U ? static_cast<uint8_t>((crc << 1U) ^ 0x07U)
                                      : static_cast<uint8_t>(crc << 1U);
        }
    }
    return crc;
}
constexpr uint32_t kNdmSuspendSchedulerRequest = 0x00080040U;
constexpr uint32_t kNdmSuspendSchedulerResponse = 0x00080040U;
constexpr uint32_t kNdmResumeSchedulerRequest = 0x00090000U;
constexpr uint32_t kNdmResumeSchedulerResponse = 0x00090040U;
// SuspendDaemons, ResumeDaemons, OverrideDefaultDaemons(daemon bit mask, 4 bits):
// there are no daemons; the mask is checked and the call succeeds.
constexpr uint32_t kNdmSuspendDaemonsRequest = 0x00060040U;
constexpr uint32_t kNdmResumeDaemonsRequest = 0x00070040U;
constexpr uint32_t kNdmOverrideDefaultDaemonsRequest = 0x00140040U;

// Synthesized digital stick direction flags (kHidCircleUp/Down/Left/Right and
// kIrRstCStickUp/Down/Left/Right). Analog gameplay reads raw CirclePadX/Y
// directly; 3DS menus read these digital flags.
// - Schmitt-trigger hysteresis (60/156 = 38.5% assert, 32/156 = 20.5% release)
//   eliminates deadzone-edge chatter.
// - Opposite-direction snap-back suppression (~85 ms after > 75% deflection)
//   prevents Switch Joy-Con / Pro Controller spring rebound from triggering
//   the opposite direction when releasing the stick in vertical menus.
// - Minor-axis diagonal gating (>= 70% of major axis to assert, >= 55% to hold)
//   keeps slightly off-vertical menu flicks purely vertical while preserving
//   intentional 8-way diagonals.
constexpr int32_t kStickDirAssertThreshold = 60;
constexpr int32_t kStickDirReleaseThreshold = 32;
constexpr int32_t kStickDirSnapBackArmThreshold = 117;
constexpr int32_t kStickDirDiagonalAssertPercent = 70;
constexpr int32_t kStickDirDiagonalReleasePercent = 55;
constexpr uint64_t kStickDirSnapBackSuppressTicks =
    (kCtrArm11TicksPerSecond * 85ULL) / 1000ULL;

inline uint32_t ApplyStickDirections(uint32_t buttons, int16_t x, int16_t y,
                                     uint32_t rightBit, uint32_t leftBit,
                                     uint32_t upBit, uint32_t downBit,
                                     CtrStickDirectionFilterState& filterState,
                                     uint64_t sampleTick) noexcept {
    const auto updateSnapBack = [&](CtrStickDirectionAxisState& axis,
                                    int32_t value) noexcept {
        if (axis.SuppressPosActive &&
            (sampleTick >= axis.SuppressPosUntilTick ||
             sampleTick < axis.SuppressPosArmedTick)) {
            axis.SuppressPosActive = false;
        }
        if (axis.SuppressNegActive &&
            (sampleTick >= axis.SuppressNegUntilTick ||
             sampleTick < axis.SuppressNegArmedTick)) {
            axis.SuppressNegActive = false;
        }
        const uint64_t untilTick =
            sampleTick > std::numeric_limits<uint64_t>::max() -
                             kStickDirSnapBackSuppressTicks
                ? std::numeric_limits<uint64_t>::max()
                : sampleTick + kStickDirSnapBackSuppressTicks;
        if (value <= -kStickDirSnapBackArmThreshold && !axis.SuppressNegActive) {
            axis.SuppressPosActive = true;
            axis.SuppressPosArmedTick = sampleTick;
            axis.SuppressPosUntilTick = untilTick;
        } else if (value >= kStickDirSnapBackArmThreshold &&
                   !axis.SuppressPosActive) {
            axis.SuppressNegActive = true;
            axis.SuppressNegArmedTick = sampleTick;
            axis.SuppressNegUntilTick = untilTick;
        }
    };

    const int32_t x32 = x;
    const int32_t y32 = y;
    const int32_t absX = std::abs(x32);
    const int32_t absY = std::abs(y32);
    updateSnapBack(filterState.X, x32);
    updateSnapBack(filterState.Y, y32);

    const auto evaluateAxis = [&](CtrStickDirectionAxisState& axis,
                                  int32_t value, int32_t absVal,
                                  int32_t absOther) noexcept -> int8_t {
        const int8_t sign =
            value > 0 ? int8_t{1} : (value < 0 ? int8_t{-1} : int8_t{0});
        const bool suppressed =
            (sign > 0 && axis.SuppressPosActive) ||
            (sign < 0 && axis.SuppressNegActive);
        const bool isMinor = absOther > absVal;

        if (axis.ActiveSign != 0 && sign == axis.ActiveSign) {
            const bool withinReleaseMag = absVal >= kStickDirReleaseThreshold;
            const bool withinReleaseDiag =
                !isMinor ||
                (absVal * 100 >= kStickDirDiagonalReleasePercent * absOther);
            return (withinReleaseMag && withinReleaseDiag) ? axis.ActiveSign
                                                           : int8_t{0};
        }
        if (sign == 0 || suppressed || absVal < kStickDirAssertThreshold) {
            return 0;
        }
        if (isMinor &&
            absVal * 100 < kStickDirDiagonalAssertPercent * absOther) {
            return 0;
        }
        return sign;
    };

    filterState.X.ActiveSign = evaluateAxis(filterState.X, x32, absX, absY);
    filterState.Y.ActiveSign = evaluateAxis(filterState.Y, y32, absY, absX);

    if (filterState.X.ActiveSign > 0) {
        buttons |= rightBit;
    } else if (filterState.X.ActiveSign < 0) {
        buttons |= leftBit;
    }
    if (filterState.Y.ActiveSign > 0) {
        buttons |= upBit;
    } else if (filterState.Y.ActiveSign < 0) {
        buttons |= downBit;
    }
    return buttons;
}

inline uint32_t ApplyCirclePadDirections(
    uint32_t buttons, int16_t x, int16_t y,
    CtrStickDirectionFilterState& filterState, uint64_t sampleTick) noexcept {
    return ApplyStickDirections(buttons, x, y, kHidCircleRight, kHidCircleLeft,
                                kHidCircleUp, kHidCircleDown, filterState,
                                sampleTick);
}

inline uint32_t ApplyCStickDirections(
    uint32_t buttons, int16_t x, int16_t y,
    CtrStickDirectionFilterState& filterState, uint64_t sampleTick) noexcept {
    return ApplyStickDirections(buttons, x, y, kIrRstCStickRight,
                                kIrRstCStickLeft, kIrRstCStickUp,
                                kIrRstCStickDown, filterState, sampleTick);
}

int16_t QuantizeHidSensor(float value, float scale) {
    if (!std::isfinite(value)) {
        return 0;
    }
    return static_cast<int16_t>(std::lround(
        std::clamp(static_cast<double>(value) * static_cast<double>(scale),
                   static_cast<double>(std::numeric_limits<int16_t>::min()),
                   static_cast<double>(std::numeric_limits<int16_t>::max()))));
}

int16_t SaturatingSensorMultiply(int16_t value, int32_t factor) {
    return static_cast<int16_t>(
        std::clamp(static_cast<int32_t>(value) * factor,
                   static_cast<int32_t>(std::numeric_limits<int16_t>::min()),
                   static_cast<int32_t>(std::numeric_limits<int16_t>::max())));
}

bool WriteHidSensorVector(NativeA32Memory& memory, uint32_t address,
                          const std::array<int16_t, 3>& value) {
    return memory.WriteHost<uint16_t>(address,
                                      static_cast<uint16_t>(value[0])) &&
           memory.WriteHost<uint16_t>(address + 2U,
                                      static_cast<uint16_t>(value[1])) &&
           memory.WriteHost<uint16_t>(address + 4U,
                                      static_cast<uint16_t>(value[2]));
}

std::optional<std::string> ReadGuestCString(NativeA32Memory& memory,
                                            uint32_t address,
                                            size_t maximumLength) {
    std::string result;
    for (size_t index = 0; index <= maximumLength; ++index) {
        uint8_t value = 0;
        if (!memory.Read8(address + static_cast<uint32_t>(index), &value)) {
            return std::nullopt;
        }
        if (value == 0) {
            return result;
        }
        if (index == maximumLength) {
            return std::nullopt;
        }
        result.push_back(static_cast<char>(value));
    }
    return std::nullopt;
}

std::string DescribeLowPath(NativeA32Memory& memory, uint32_t type,
                            uint32_t size, uint32_t address) {
    if (type == 1U) {
        return "empty";
    }
    if (size > 0x1000U) {
        return "oversize";
    }
    std::vector<uint8_t> bytes(size);
    if (size != 0 && !memory.ReadBytes(address, bytes)) {
        return "unmapped";
    }
    if (type == 3U) {
        std::string text;
        for (const uint8_t value : bytes) {
            if (value == 0) {
                break;
            }
            text.push_back(value >= 0x20U && value < 0x7FU
                               ? static_cast<char>(value)
                               : '?');
        }
        return "char:" + text;
    }
    if (type == 4U) {
        std::string text;
        for (size_t index = 0; index + 1U < bytes.size(); index += 2U) {
            const uint16_t value = static_cast<uint16_t>(bytes[index]) |
                                   static_cast<uint16_t>(bytes[index + 1U])
                                       << 8U;
            if (value == 0) {
                break;
            }
            text.push_back(value >= 0x20U && value < 0x7FU
                               ? static_cast<char>(value)
                               : '?');
        }
        return "wchar:" + text;
    }
    std::ostringstream result;
    result << "type" << type << ":";
    const size_t shown = std::min<size_t>(bytes.size(), 16U);
    for (size_t index = 0; index < shown; ++index) {
        result << std::hex << std::setw(2) << std::setfill('0')
               << static_cast<uint32_t>(bytes[index]);
    }
    return result.str();
}

// allowRoot: "/" becomes the empty path (the root of the archive itself), as
// OpenDirectory accepts; files still require a name.
std::optional<std::filesystem::path>
DecodeArchiveRelativePath(NativeA32Memory& memory, uint32_t type, uint32_t size,
                          uint32_t address, bool allowRoot = false) {
    if ((type != 3U && type != 4U) || size == 0U || size > 0x1000U ||
        (type == 4U && (size & 1U) != 0U)) {
        return std::nullopt;
    }
    std::vector<uint8_t> bytes(size);
    if (!memory.ReadBytes(address, bytes)) {
        return std::nullopt;
    }
    std::filesystem::path path;
    if (type == 3U) {
        std::string text;
        for (const uint8_t value : bytes) {
            if (value == 0U) {
                break;
            }
            text.push_back(static_cast<char>(value));
        }
        path = std::filesystem::path(text);
    } else {
        std::u16string text;
        for (size_t index = 0; index + 1U < bytes.size(); index += 2U) {
            const char16_t value = static_cast<char16_t>(bytes[index]) |
                                   static_cast<char16_t>(bytes[index + 1U])
                                       << 8U;
            if (value == 0U) {
                break;
            }
            text.push_back(value);
        }
        path = std::filesystem::path(text);
    }
    const bool rooted = path.has_root_directory();
    while (path.has_root_directory()) {
        path = path.relative_path();
    }
    path = path.lexically_normal();
    if (allowRoot && rooted && (path.empty() || path == ".")) {
        return std::filesystem::path{};
    }
    if (path.empty() || path.has_root_name() || path.has_root_directory()) {
        return std::nullopt;
    }
    for (const auto& component : path) {
        if (component == "..") {
            return std::nullopt;
        }
    }
    return path;
}

uint64_t NanosecondsToCtrTicks(uint64_t nanoseconds) {
    const uint64_t seconds = nanoseconds / kNanosecondsPerSecond;
    const uint64_t remainder = nanoseconds % kNanosecondsPerSecond;
    if (seconds >
        std::numeric_limits<uint64_t>::max() / kCtrArm11TicksPerSecond) {
        return std::numeric_limits<uint64_t>::max();
    }
    const uint64_t wholeTicks = seconds * kCtrArm11TicksPerSecond;
    const uint64_t fractionalTicks =
        (remainder * kCtrArm11TicksPerSecond + (kNanosecondsPerSecond - 1U)) /
        kNanosecondsPerSecond;
    if (fractionalTicks > std::numeric_limits<uint64_t>::max() - wholeTicks) {
        return std::numeric_limits<uint64_t>::max();
    }
    return std::max<uint64_t>(wholeTicks + fractionalTicks, 1U);
}

} // namespace

// ChecksummedMiiData (0x60 bytes) of Azahar's standard Mii, as the Mii
// selector returns it (sm3dl_native_a32_ctr_host_applet.cpp).
std::vector<uint8_t> CtrStandardMiiData();
// <directory>/<name> (icon, banner or logo); nullopt = the section does not exist.
std::optional<std::vector<uint8_t>> ReadCtrExeFsSection(const std::filesystem::path& directory,
                                                        std::string_view name);

struct CtrRomFsBlockCache {
    static constexpr size_t kBlockShift = 16U;
    static constexpr size_t kBlockBytes = size_t{1U} << kBlockShift; // 64 KiB aligned blocks
#if defined(__SWITCH__)
    static constexpr size_t kMaxCachedBlocks = 3072U; // 192 MiB lazy RAM read-ahead + reuse cache
    static constexpr size_t kMinMissReadBlocks = 4U;  // 256 KiB cold read grabs sibling RomFS archives
    static constexpr size_t kMaxReadAheadBlocks = 8U; // up to 512 KiB sequential read-ahead
    static constexpr size_t kPrefetchLeadBlocks = 2U; // trigger background prefetch 128 KiB before frontier
    static constexpr size_t kPrefetchRunBlocks = 8U;  // background prefetch 512 KiB per sequential/cluster stream
#else
    static constexpr size_t kMaxCachedBlocks = 64U; // 4 MiB cache on desktop/tests
    static constexpr size_t kMinMissReadBlocks = 1U;
    static constexpr size_t kMaxReadAheadBlocks = 4U; // up to 256 KiB sequential read-ahead
    static constexpr size_t kPrefetchLeadBlocks = 2U;
    static constexpr size_t kPrefetchRunBlocks = 2U;
#endif
    static constexpr size_t kMaxCoalescedBlocks = 16U; // up to 1 MiB per coalesced sync read
    static constexpr size_t kMaxWarmChunkBlocks = 2U;  // cap background warm chunks to 128 KiB so live reads never stall behind 1 MiB microSD transfers
    static constexpr size_t kSequentialStreamSlots = 16U;

    explicit CtrRomFsBlockCache(std::filesystem::path path)
        : Path(std::move(path)) {}

    bool EnsureOpen(bool* openedStream = nullptr) {
        if (openedStream != nullptr) {
            *openedStream = false;
        }
        {
            std::scoped_lock lock(Mutex);
            if (FileSizeReady) {
                return true;
            }
        }
        std::scoped_lock streamLock(StreamMutex);
        return EnsureOpenStreamLocked(openedStream);
    }

    uint64_t FileSizeBytes() const {
        std::scoped_lock lock(Mutex);
        return FileSize;
    }

    uint64_t StreamReadCallCount() const {
        std::scoped_lock lock(Mutex);
        return StreamReadCalls;
    }

    size_t CachedBlockCount() const {
        std::scoped_lock lock(Mutex);
        return BlockIndexToSlot.size();
    }

    bool Read(uint64_t offset, std::span<uint8_t> bytes, bool* openedStream = nullptr) {
        return ReadInto(offset, bytes.data(), bytes.size(), openedStream);
    }

    // Extra time every card read takes (diagnostics and tests: a slow card).
    void SetCardReadDelay(std::chrono::microseconds delay) noexcept {
        CardReadDelayMicroseconds.store(static_cast<int64_t>(delay.count()),
                                        std::memory_order_relaxed);
    }

    // True while a synchronous guest read on StreamMutex is actively reading
    // from the backing file so background warm jobs can yield microSD bandwidth.
    [[nodiscard]] bool HasActiveSyncRead() const noexcept {
        return ActiveSyncReads.load(std::memory_order_acquire) != 0U;
    }

    // True when a read of [offset, offset + size) would go to the card and
    // Warm can fill it: the range is valid, small enough for the cache and
    // at least one of its blocks is missing.
    bool NeedsWarm(uint64_t offset, size_t size) {
        if (!EnsureOpen()) {
            return false;
        }
        std::scoped_lock lock(Mutex);
        if (size == 0U || offset > FileSize ||
            size > FileSize - offset || size > (kMaxCachedBlocks / 2U) * kBlockBytes) {
            return false;
        }
        const uint64_t lastBlock = (offset + size - 1U) >> kBlockShift;
        for (uint64_t block = offset >> kBlockShift; block <= lastBlock; ++block) {
            if (!BlockIndexToSlot.contains(block)) {
                return true;
            }
        }
        return false;
    }

    // Plans a proactive non-blocking sequential prefetch ahead of a completed
    // sequential stream read (such as BGM .bcstm streaming) before the guest
    // hits the uncached frontier. Returns true with a deduplicated byte range
    // for CtrRomFsWarmWorker::SubmitPrefetch.
    bool PlanSequentialPrefetch(uint64_t readEndOffset, uint64_t& outOffset,
                                size_t& outSize) {
        std::scoped_lock lock(Mutex);
        if (!FileSizeReady || FileSize == 0U || readEndOffset == 0U ||
            readEndOffset >= FileSize) {
            return false;
        }
        SequentialStream* matchedCursor = nullptr;
        for (auto& cursor : StreamCursors) {
            if (cursor.EndOffset == readEndOffset && cursor.SequentialHits > 0U) {
                matchedCursor = &cursor;
                break;
            }
        }
        if (matchedCursor == nullptr) {
            return false;
        }
        const uint64_t totalFileBlocks = (FileSize + kBlockBytes - 1U) >> kBlockShift;
        const uint64_t curBlock = (readEndOffset - 1U) >> kBlockShift;
        uint64_t firstMissing = std::numeric_limits<uint64_t>::max();
        for (uint64_t lead = 1U; lead <= kPrefetchLeadBlocks; ++lead) {
            const uint64_t probe = curBlock + lead;
            if (probe >= totalFileBlocks) {
                break;
            }
            if (!BlockIndexToSlot.contains(probe)) {
                firstMissing = probe;
                break;
            }
        }
        if (firstMissing == std::numeric_limits<uint64_t>::max() ||
            firstMissing == matchedCursor->LastPrefetchStartBlock) {
            return false;
        }
        matchedCursor->LastPrefetchStartBlock = firstMissing;
        outOffset = firstMissing << kBlockShift;
        outSize = static_cast<size_t>(std::min<uint64_t>(
            static_cast<uint64_t>(kPrefetchRunBlocks) * kBlockBytes,
            FileSize - outOffset));
        return outSize != 0U;
    }

    // Plans a proactive non-blocking prefetch immediately after a latency-sensitive
    // synchronous cold miss (where synchronous read-ahead was skipped to keep the
    // game thread under 16.6 ms). Returns true with a deduplicated range for
    // CtrRomFsWarmWorker::SubmitPrefetch.
    bool PlanPostMissPrefetch(uint64_t readEndOffset, uint64_t& outOffset,
                              size_t& outSize) {
        std::scoped_lock lock(Mutex);
        if (!FileSizeReady || FileSize == 0U || readEndOffset == 0U ||
            readEndOffset >= FileSize) {
            return false;
        }
        const uint64_t totalFileBlocks = (FileSize + kBlockBytes - 1U) >> kBlockShift;
        const uint64_t nextBlock = ((readEndOffset - 1U) >> kBlockShift) + 1U;
        if (nextBlock >= totalFileBlocks || BlockIndexToSlot.contains(nextBlock)) {
            return false;
        }
        outOffset = nextBlock << kBlockShift;
        outSize = static_cast<size_t>(std::min<uint64_t>(
            static_cast<uint64_t>(kPrefetchRunBlocks) * kBlockBytes,
            FileSize - outOffset));
        return outSize != 0U;
    }

    // Fills the missing blocks of [offset, offset + size) through a second
    // stream of the same file. The card read runs without the cache lock (a
    // reader of cached blocks on another thread is not held up); the lock is
    // taken only to copy the blocks in. One warm at a time.
    // When `cancel` becomes true, returns false before starting the next chunk.
    bool Warm(uint64_t offset, size_t size,
              const std::atomic<bool>* cancel = nullptr) {
        if (cancel != nullptr && cancel->load(std::memory_order_acquire)) {
            return false;
        }
        if (!EnsureOpen()) {
            return false;
        }
        uint64_t fileSize = 0U;
        {
            std::scoped_lock lock(Mutex);
            fileSize = FileSize;
        }
        if (size == 0U || offset >= fileSize) {
            return true;
        }
        size = static_cast<size_t>(std::min<uint64_t>(size, fileSize - offset));
        std::scoped_lock warmLock(WarmMutex);
        if (!WarmStream.is_open()) {
            WarmStream.clear();
            WarmStream.open(Path, std::ios::binary);
            if (!WarmStream.is_open()) {
                return false;
            }
        }
        const uint64_t totalFileBlocks = (fileSize + kBlockBytes - 1U) >> kBlockShift;
        const uint64_t firstBlock = offset >> kBlockShift;
        const uint64_t lastBlock = (offset + size - 1U) >> kBlockShift;
        uint64_t block = firstBlock;
        while (block <= lastBlock) {
            if (cancel != nullptr && cancel->load(std::memory_order_acquire)) {
                return false;
            }
            size_t runCount = 0U;
            {
                std::scoped_lock lock(Mutex);
                while (block <= lastBlock && BlockIndexToSlot.contains(block)) {
                    ++block;
                }
                while (runCount < kMaxWarmChunkBlocks && block + runCount <= lastBlock &&
                       !BlockIndexToSlot.contains(block + runCount)) {
                    ++runCount;
                }
                if (runCount > 0U && runCount < kMinMissReadBlocks) {
                    const size_t minRun = std::min(kMinMissReadBlocks, kMaxWarmChunkBlocks);
                    while (runCount < minRun && block + runCount < totalFileBlocks &&
                           !BlockIndexToSlot.contains(block + runCount)) {
                        ++runCount;
                    }
                }
            }
            if (runCount == 0U) {
                break;
            }
            const uint64_t runStart = block << kBlockShift;
            const size_t readBytes = static_cast<size_t>(std::min<uint64_t>(
                static_cast<uint64_t>(runCount) * kBlockBytes, fileSize - runStart));
            if (WarmBuffer.size() < readBytes) {
                WarmBuffer.resize(readBytes);
            }
            // Yield SDMMC bandwidth whenever a live synchronous guest read is
            // active on the main thread (eliminates concurrent SD bus spikes).
            for (uint32_t waitStep = 0U;
                 waitStep < 50U && ActiveSyncReads.load(std::memory_order_acquire) != 0U;
                 ++waitStep) {
                if (cancel != nullptr && cancel->load(std::memory_order_acquire)) {
                    return false;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            if (cancel != nullptr && cancel->load(std::memory_order_acquire)) {
                return false;
            }
            DelayCardRead();
            WarmStream.clear();
            WarmStream.seekg(static_cast<std::streamoff>(runStart), std::ios::beg);
            if (!WarmStream) {
                return false;
            }
            WarmStream.read(reinterpret_cast<char*>(WarmBuffer.data()),
                            static_cast<std::streamsize>(readBytes));
            const std::streamsize got = WarmStream.gcount();
            if (WarmStream.bad() || got <= 0) {
                return false;
            }
            const size_t totalGot = static_cast<size_t>(got);
            {
                std::scoped_lock lock(Mutex);
                ++StreamReadCalls;
                for (size_t b = 0U; b < runCount; ++b) {
                    const size_t sliceStart = b * kBlockBytes;
                    if (sliceStart >= totalGot) {
                        break;
                    }
                    if (BlockIndexToSlot.contains(block + b)) {
                        continue; // read meanwhile by the guest's own thread
                    }
                    const size_t sliceLen = std::min(kBlockBytes, totalGot - sliceStart);
                    const size_t slotIndex = AllocateSlotLocked(firstBlock, lastBlock);
                    auto& slot = Slots[slotIndex];
                    std::memcpy(slot.Data.data(), WarmBuffer.data() + sliceStart, sliceLen);
                    slot.BlockIndex = block + b;
                    slot.ValidBytes = sliceLen;
                    slot.Referenced = true;
                    BlockIndexToSlot.emplace(block + b, slotIndex);
                }
            }
            block += runCount;
        }
        return true;
    }

    bool ReadInto(uint64_t offset, uint8_t* dst, size_t size,
                  bool* openedStream = nullptr) {
        if (size > (kMaxCachedBlocks / 2U) * kBlockBytes && dst != nullptr) {
            return ReadDirectBypass(offset, dst, size, openedStream);
        }
        return ReadWithSink(
            offset, size,
            [dst](size_t dstOffset, std::span<const uint8_t> chunk) noexcept {
                std::memcpy(dst + dstOffset, chunk.data(), chunk.size());
                return true;
            },
            openedStream);
    }

    // Delivers requested byte ranges directly from cached block spans to `sink`
    // (signature: bool(size_t dstOffset, std::span<const uint8_t> chunk)) with
    // zero per-read heap allocations and zero intermediate buffer copies.
    template <typename Sink>
    bool ReadWithSink(uint64_t offset, size_t size, Sink&& sink,
                      bool* openedStream = nullptr,
                      bool* sinkFailed = nullptr,
                      bool* hitDisk = nullptr,
                      bool skipSyncReadAhead = false) {
        if (openedStream != nullptr) {
            *openedStream = false;
        }
        if (sinkFailed != nullptr) {
            *sinkFailed = false;
        }
        if (hitDisk != nullptr) {
            *hitDisk = false;
        }
        const uint64_t maxOff =
            static_cast<uint64_t>(std::numeric_limits<std::streamoff>::max());
        if (offset > maxOff ||
            size > static_cast<size_t>(std::numeric_limits<std::streamsize>::max()) ||
            size > maxOff - offset) {
            return false;
        }

        if (!EnsureOpen(openedStream)) {
            return false;
        }
        if (size == 0U) {
            return true;
        }
        uint64_t fileSize = 0U;
        bool isSequential = false;
        {
            std::scoped_lock lock(Mutex);
            fileSize = FileSize;
            if (offset > fileSize || size > fileSize - offset) {
                return false;
            }
            isSequential = ObserveSequentialReadLocked(offset, size);
        }

        // Very large single reads (> half cache capacity) stream directly to avoid
        // thrashing the warm block cache while reusing CoalesceBuffer. Never hold
        // Mutex across blocking card I/O.
        if (size > (kMaxCachedBlocks / 2U) * kBlockBytes) {
            std::scoped_lock streamLock(StreamMutex);
            if (!EnsureOpenStreamLocked(nullptr)) {
                return false;
            }
            constexpr size_t kDirectChunkBytes = 4U * kBlockBytes; // 256 KiB reusable scratch
            if (CoalesceBuffer.size() < kDirectChunkBytes) {
                CoalesceBuffer.resize(kDirectChunkBytes);
            }
            Stream.clear();
            if (StreamCursor != offset) {
                Stream.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
                if (!Stream) {
                    StreamCursor = std::numeric_limits<uint64_t>::max();
                    return false;
                }
            }
            size_t copied = 0U;
            while (copied < size) {
                const size_t chunk = std::min(size - copied, kDirectChunkBytes);
                if (hitDisk != nullptr) {
                    *hitDisk = true;
                }
                DelayCardRead();
                ActiveSyncReads.fetch_add(1U, std::memory_order_acq_rel);
                Stream.read(reinterpret_cast<char*>(CoalesceBuffer.data()),
                            static_cast<std::streamsize>(chunk));
                ActiveSyncReads.fetch_sub(1U, std::memory_order_release);
                const std::streamsize got = Stream.gcount();
                {
                    std::scoped_lock lock(Mutex);
                    ++StreamReadCalls;
                }
                if (Stream.bad() || static_cast<size_t>(got) != chunk) {
                    StreamCursor = std::numeric_limits<uint64_t>::max();
                    return false;
                }
                if (!sink(copied, std::span<const uint8_t>(CoalesceBuffer.data(), chunk))) {
                    StreamCursor = offset + copied + chunk;
                    if (sinkFailed != nullptr) {
                        *sinkFailed = true;
                    }
                    return false;
                }
                copied += chunk;
            }
            StreamCursor = offset + size;
            return true;
        }

        const uint64_t firstBlock = offset >> kBlockShift;
        const uint64_t lastBlock = (offset + size - 1U) >> kBlockShift;
        const uint64_t totalFileBlocks = (fileSize + kBlockBytes - 1U) >> kBlockShift;

        size_t copied = 0U;
        uint64_t curOffset = offset;
        while (copied < size) {
            const uint64_t blockIndex = curOffset >> kBlockShift;
            const size_t inBlockOffset = static_cast<size_t>(curOffset & (kBlockBytes - 1U));
            const size_t want = std::min(size - copied, kBlockBytes - inBlockOffset);

            // Fast path: check RAM block cache under Mutex without touching StreamMutex.
            size_t runCount = 0U;
            {
                std::scoped_lock lock(Mutex);
                const auto found = BlockIndexToSlot.find(blockIndex);
                if (found != BlockIndexToSlot.end()) {
                    auto& slot = Slots[found->second];
                    slot.Referenced = true;
                    if (inBlockOffset >= slot.ValidBytes ||
                        (slot.ValidBytes - inBlockOffset) < want) {
                        return false;
                    }
                    if (!sink(copied,
                              std::span<const uint8_t>(slot.Data.data() + inBlockOffset, want))) {
                        if (sinkFailed != nullptr) {
                            *sinkFailed = true;
                        }
                        return false;
                    }
                    copied += want;
                    curOffset += want;
                    continue;
                }
                // Miss: plan coalesced missing run + optional sequential read-ahead,
                // then release Mutex before performing blocking SD card I/O.
                runCount = 1U;
                while (runCount < kMaxCoalescedBlocks &&
                       (blockIndex + runCount) <= lastBlock &&
                       !BlockIndexToSlot.contains(blockIndex + runCount)) {
                    ++runCount;
                }
                if (!skipSyncReadAhead) {
                    while (runCount < kMinMissReadBlocks &&
                           runCount < kMaxCoalescedBlocks &&
                           (blockIndex + runCount) < totalFileBlocks &&
                           !BlockIndexToSlot.contains(blockIndex + runCount)) {
                        ++runCount;
                    }
                    if (isSequential && (blockIndex + runCount) > lastBlock) {
                        size_t readAhead = 0U;
                        while (readAhead < kMaxReadAheadBlocks &&
                               runCount < kMaxCoalescedBlocks &&
                               (blockIndex + runCount) < totalFileBlocks &&
                               !BlockIndexToSlot.contains(blockIndex + runCount)) {
                            ++runCount;
                            ++readAhead;
                        }
                    }
                }
            }

            const uint64_t runStartOffset = blockIndex << kBlockShift;
            if (runStartOffset > maxOff || runStartOffset >= fileSize) {
                return false;
            }
            const uint64_t availableFromRun = fileSize - runStartOffset;
            const size_t readBytes = static_cast<size_t>(std::min<uint64_t>(
                static_cast<uint64_t>(runCount) * kBlockBytes, availableFromRun));
            const uint64_t protectStart = firstBlock;
            const uint64_t protectEnd = std::max(lastBlock, blockIndex + runCount - 1U);

            // Lock ordering: strictly StreamMutex -> Mutex (never reversed).
            // Blocking Stream.read() runs while Mutex is unlocked so cached hits
            // and Warm() never stall behind an in-flight SD read.
            std::scoped_lock streamLock(StreamMutex);
            if (!EnsureOpenStreamLocked(nullptr)) {
                return false;
            }
            if (CoalesceBuffer.size() < readBytes) {
                CoalesceBuffer.resize(readBytes);
            }
            Stream.clear();
            if (StreamCursor != runStartOffset) {
                Stream.seekg(static_cast<std::streamoff>(runStartOffset), std::ios::beg);
                if (!Stream) {
                    StreamCursor = std::numeric_limits<uint64_t>::max();
                    return false;
                }
            }
            if (hitDisk != nullptr) {
                *hitDisk = true;
            }
            DelayCardRead();
            ActiveSyncReads.fetch_add(1U, std::memory_order_acq_rel);
            Stream.read(reinterpret_cast<char*>(CoalesceBuffer.data()),
                        static_cast<std::streamsize>(readBytes));
            ActiveSyncReads.fetch_sub(1U, std::memory_order_release);
            const std::streamsize got = Stream.gcount();
            if (Stream.bad() || got <= 0) {
                StreamCursor = std::numeric_limits<uint64_t>::max();
                std::scoped_lock lock(Mutex);
                ++StreamReadCalls;
                return false;
            }
            const size_t totalGot = static_cast<size_t>(got);
            StreamCursor = (!Stream.eof() && !Stream.fail())
                               ? (runStartOffset + totalGot)
                               : std::numeric_limits<uint64_t>::max();

            std::scoped_lock lock(Mutex);
            ++StreamReadCalls;
            size_t slotIndex = 0U;
            bool haveSlot = false;
            for (size_t b = 0U; b < runCount; ++b) {
                const size_t sliceStart = b * kBlockBytes;
                if (sliceStart >= totalGot) {
                    break;
                }
                const uint64_t curBlockIdx = blockIndex + b;
                const auto existing = BlockIndexToSlot.find(curBlockIdx);
                if (existing != BlockIndexToSlot.end()) {
                    if (b == 0U) {
                        slotIndex = existing->second;
                        haveSlot = true;
                    }
                    continue;
                }
                const size_t sliceLen = std::min(kBlockBytes, totalGot - sliceStart);
                const size_t dstSlotIdx = AllocateSlotLocked(protectStart, protectEnd);
                auto& dstSlot = Slots[dstSlotIdx];
                std::memcpy(dstSlot.Data.data(),
                            CoalesceBuffer.data() + sliceStart, sliceLen);
                dstSlot.BlockIndex = curBlockIdx;
                dstSlot.ValidBytes = sliceLen;
                dstSlot.Referenced = (curBlockIdx <= lastBlock);
                BlockIndexToSlot.emplace(curBlockIdx, dstSlotIdx);
                if (b == 0U) {
                    slotIndex = dstSlotIdx;
                    haveSlot = true;
                }
            }
            if (!haveSlot) {
                return false;
            }
            const auto& slot = Slots[slotIndex];
            if (inBlockOffset >= slot.ValidBytes || (slot.ValidBytes - inBlockOffset) < want) {
                return false;
            }
            if (!sink(copied,
                      std::span<const uint8_t>(slot.Data.data() + inBlockOffset, want))) {
                if (sinkFailed != nullptr) {
                    *sinkFailed = true;
                }
                return false;
            }
            copied += want;
            curOffset += want;
        }
        return true;
    }

  private:
    void DelayCardRead() const {
        const int64_t delay = CardReadDelayMicroseconds.load(std::memory_order_relaxed);
        if (delay > 0) {
            std::this_thread::sleep_for(std::chrono::microseconds(delay));
        }
    }

    bool ObserveSequentialReadLocked(uint64_t offset, size_t size) noexcept {
        const uint64_t endOffset = offset + size;
        size_t bestIdx = kSequentialStreamSlots;
        uint64_t bestGap = std::numeric_limits<uint64_t>::max();
        for (size_t i = 0U; i < StreamCursors.size(); ++i) {
            const auto& cursor = StreamCursors[i];
            if (cursor.EndOffset != std::numeric_limits<uint64_t>::max() &&
                offset >= cursor.EndOffset &&
                (offset - cursor.EndOffset) <= kBlockBytes) {
                const uint64_t gap = offset - cursor.EndOffset;
                if (gap < bestGap) {
                    bestGap = gap;
                    bestIdx = i;
                }
            }
        }
        if (bestIdx < StreamCursors.size()) {
            auto& cursor = StreamCursors[bestIdx];
            cursor.EndOffset = endOffset;
            ++cursor.SequentialHits;
            cursor.Stamp = ++SequentialStamp;
            return true;
        }
        size_t oldestIdx = 0U;
        for (size_t i = 1U; i < StreamCursors.size(); ++i) {
            if (StreamCursors[i].Stamp < StreamCursors[oldestIdx].Stamp) {
                oldestIdx = i;
            }
        }
        StreamCursors[oldestIdx] = {endOffset, 0U, ++SequentialStamp};
        return false;
    }

    bool EnsureOpenStreamLocked(bool* openedStream) {
        if (Stream.is_open()) {
            return true;
        }
        Stream.clear();
        Stream.open(Path, std::ios::binary | std::ios::ate);
        if (!Stream.is_open()) {
            return false;
        }
        const std::streampos endPos = Stream.tellg();
        if (endPos < std::streampos(0)) {
            Stream.close();
            return false;
        }
        const uint64_t measuredSize = static_cast<uint64_t>(endPos);
        StreamCursor = measuredSize;
        {
            std::scoped_lock lock(Mutex);
            FileSize = measuredSize;
            FileSizeReady = true;
        }
        if (openedStream != nullptr) {
            *openedStream = true;
        }
        return true;
    }

    bool ReadDirectBypass(uint64_t offset, uint8_t* dst, size_t size,
                          bool* openedStream) {
        if (openedStream != nullptr) {
            *openedStream = false;
        }
        const uint64_t maxOff =
            static_cast<uint64_t>(std::numeric_limits<std::streamoff>::max());
        if (offset > maxOff ||
            size > static_cast<size_t>(std::numeric_limits<std::streamsize>::max()) ||
            size > maxOff - offset) {
            return false;
        }
        std::scoped_lock streamLock(StreamMutex);
        if (!EnsureOpenStreamLocked(openedStream)) {
            return false;
        }
        if (size == 0U) {
            return true;
        }
        uint64_t fileSize = 0U;
        {
            std::scoped_lock lock(Mutex);
            fileSize = FileSize;
        }
        if (offset > fileSize || size > fileSize - offset) {
            return false;
        }
        Stream.clear();
        if (StreamCursor != offset) {
            Stream.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
            if (!Stream) {
                StreamCursor = std::numeric_limits<uint64_t>::max();
                return false;
            }
        }
        DelayCardRead();
        ActiveSyncReads.fetch_add(1U, std::memory_order_acq_rel);
        Stream.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(size));
        ActiveSyncReads.fetch_sub(1U, std::memory_order_release);
        const std::streamsize got = Stream.gcount();
        const bool ok = !Stream.bad() && static_cast<size_t>(got) == size;
        StreamCursor = ok ? (offset + size) : std::numeric_limits<uint64_t>::max();
        {
            std::scoped_lock lock(Mutex);
            ++StreamReadCalls;
            if (ok) {
                (void)ObserveSequentialReadLocked(offset, size);
            }
        }
        return ok;
    }

    size_t AllocateSlotLocked(uint64_t protectStart, uint64_t protectEnd) {
        if (Slots.size() < kMaxCachedBlocks) {
            const size_t idx = Slots.size();
            Slots.emplace_back();
            Slots[idx].Data.resize(kBlockBytes);
            return idx;
        }
        while (true) {
            auto& candidate = Slots[ClockHand];
            const bool validBlock =
                candidate.BlockIndex != std::numeric_limits<uint64_t>::max();
            const bool protectedBlock =
                validBlock && candidate.BlockIndex >= protectStart &&
                candidate.BlockIndex <= protectEnd;
            if (candidate.Referenced || protectedBlock) {
                candidate.Referenced = false;
                ClockHand = (ClockHand + 1U) % Slots.size();
                continue;
            }
            const size_t idx = ClockHand;
            ClockHand = (ClockHand + 1U) % Slots.size();
            if (validBlock) {
                BlockIndexToSlot.erase(candidate.BlockIndex);
            }
            candidate.BlockIndex = std::numeric_limits<uint64_t>::max();
            candidate.ValidBytes = 0U;
            return idx;
        }
    }

    struct CacheSlot {
        uint64_t BlockIndex = std::numeric_limits<uint64_t>::max();
        size_t ValidBytes = 0U;
        bool Referenced = false;
        std::vector<uint8_t> Data;
    };

    struct SequentialStream {
        uint64_t EndOffset = std::numeric_limits<uint64_t>::max();
        uint32_t SequentialHits = 0U;
        uint64_t Stamp = 0U;
        uint64_t LastPrefetchStartBlock = std::numeric_limits<uint64_t>::max();
    };

    std::filesystem::path Path;
    std::mutex StreamMutex;
    std::ifstream Stream;
    uint64_t StreamCursor = std::numeric_limits<uint64_t>::max();
    std::vector<uint8_t> CoalesceBuffer;
    uint64_t FileSize = 0U;
    bool FileSizeReady = false;
    std::array<SequentialStream, kSequentialStreamSlots> StreamCursors{};
    uint64_t SequentialStamp = 0U;
    uint64_t StreamReadCalls = 0U;
    std::vector<CacheSlot> Slots;
    std::unordered_map<uint64_t, size_t> BlockIndexToSlot;
    size_t ClockHand = 0U;
    mutable std::mutex Mutex;
    // Warm: its own stream and buffer, so the card read needs no cache lock.
    std::mutex WarmMutex;
    std::ifstream WarmStream;
    std::vector<uint8_t> WarmBuffer;
    std::atomic<uint32_t> ActiveSyncReads{0U};
    std::atomic<int64_t> CardReadDelayMicroseconds{0};
};

// One job of the warm worker: fill a range of a backing file's cache.
struct CtrRomFsWarmJob {
    std::shared_ptr<CtrRomFsBlockCache> Cache;
    std::shared_ptr<NativeA32CtrFile> FileBackend;
    uint64_t Offset = 0U;
    size_t Size = 0U;
    std::atomic<bool> Done{false};
};

// Host thread that reads from the card for guest threads that are parked on
// a file read (NativeA32CtrHostConfig::AsyncBackgroundFileReads), so the
// other guest threads keep running meanwhile. Started on the first job.
class CtrRomFsWarmWorker {
  public:
    CtrRomFsWarmWorker() = default;
    CtrRomFsWarmWorker(const CtrRomFsWarmWorker&) = delete;
    CtrRomFsWarmWorker& operator=(const CtrRomFsWarmWorker&) = delete;
    ~CtrRomFsWarmWorker() {
        mStopAtomic.store(true, std::memory_order_release);
        {
            std::scoped_lock lock(mMutex);
            mStop = true;
            mBackgroundWarmJobs.clear();
        }
        mWake.notify_all();
        if (mThread.joinable()) {
            mThread.join();
        }
    }

    std::shared_ptr<CtrRomFsWarmJob> Submit(std::shared_ptr<CtrRomFsBlockCache> cache,
                                            uint64_t offset, size_t size) {
        auto job = std::make_shared<CtrRomFsWarmJob>();
        job->Cache = std::move(cache);
        job->Offset = offset;
        job->Size = size;
        {
            std::scoped_lock lock(mMutex);
            mJobs.push_back(job);
            if (!mThread.joinable()) {
                mThread = std::thread([this] { Loop(); });
            }
        }
        mWake.notify_all();
        return job;
    }

    std::shared_ptr<CtrRomFsWarmJob> SubmitBackend(std::shared_ptr<NativeA32CtrFile> backend,
                                                   uint64_t offset, size_t size) {
        auto job = std::make_shared<CtrRomFsWarmJob>();
        job->FileBackend = std::move(backend);
        job->Offset = offset;
        job->Size = size;
        {
            std::scoped_lock lock(mMutex);
            mJobs.push_back(job);
            if (!mThread.joinable()) {
                mThread = std::thread([this] { Loop(); });
            }
        }
        mWake.notify_all();
        return job;
    }

    // Best-effort low-priority background prefetch (drained after parked reads).
    void SubmitPrefetch(std::shared_ptr<CtrRomFsBlockCache> cache,
                        uint64_t offset, size_t size) {
        if (!cache || size == 0U) {
            return;
        }
        constexpr size_t kMaxQueuedPrefetches = 4U;
        {
            std::scoped_lock lock(mMutex);
            if (mPrefetchJobs.size() >= kMaxQueuedPrefetches) {
                return;
            }
            for (const auto& existing : mPrefetchJobs) {
                if (existing->Cache == cache && existing->Offset == offset) {
                    return;
                }
            }
            auto job = std::make_shared<CtrRomFsWarmJob>();
            job->Cache = std::move(cache);
            job->Offset = offset;
            job->Size = size;
            mPrefetchJobs.push_back(std::move(job));
            if (!mThread.joinable()) {
                mThread = std::thread([this] { Loop(); });
            }
        }
        mWake.notify_all();
    }

    void SubmitBackendPrefetch(std::shared_ptr<NativeA32CtrFile> backend,
                               uint64_t offset, size_t size) {
        if (!backend || size == 0U) {
            return;
        }
        constexpr size_t kMaxQueuedPrefetches = 4U;
        {
            std::scoped_lock lock(mMutex);
            if (mPrefetchJobs.size() >= kMaxQueuedPrefetches) {
                return;
            }
            for (const auto& existing : mPrefetchJobs) {
                if (existing->FileBackend == backend && existing->Offset == offset) {
                    return;
                }
            }
            auto job = std::make_shared<CtrRomFsWarmJob>();
            job->FileBackend = std::move(backend);
            job->Offset = offset;
            job->Size = size;
            mPrefetchJobs.push_back(std::move(job));
            if (!mThread.joinable()) {
                mThread = std::thread([this] { Loop(); });
            }
        }
        mWake.notify_all();
    }

    // Lowest-priority preemptible boot background warm queue. Preserves caller
    // priority order while coalescing consecutive adjacent/overlapping ranges
    // within one cache block (64 KiB). Each worker tick warms at most one
    // kMaxWarmChunkBlocks slice (128 KiB), so live parked reads, sequential
    // prefetches, savestate Drain(), and shutdown preempt within <= 128 KiB.
    void SubmitBackgroundWarmRanges(std::shared_ptr<CtrRomFsBlockCache> cache,
                                    std::span<const CtrRomFsWarmRange> ranges,
                                    size_t maxCachedBlocksCap = 0U) {
        if (!cache || ranges.empty()) {
            return;
        }
        std::vector<CtrRomFsWarmRange> coalesced;
        coalesced.reserve(ranges.size());
        constexpr uint64_t kCoalesceGapBytes = CtrRomFsBlockCache::kBlockBytes;
        for (const auto& r : ranges) {
            if (r.Size == 0U) {
                continue;
            }
            if (!coalesced.empty()) {
                auto& prev = coalesced.back();
                const uint64_t prevSizeLimit =
                    std::numeric_limits<uint64_t>::max() - prev.Offset;
                const uint64_t prevSizeClamped = std::min(prev.Size, prevSizeLimit);
                const uint64_t mergeSpan =
                    prevSizeClamped <= std::numeric_limits<uint64_t>::max() - kCoalesceGapBytes
                        ? (prevSizeClamped + kCoalesceGapBytes)
                        : std::numeric_limits<uint64_t>::max();
                if (r.Offset >= prev.Offset && (r.Offset - prev.Offset) <= mergeSpan) {
                    const uint64_t rSizeLimit =
                        std::numeric_limits<uint64_t>::max() - r.Offset;
                    const uint64_t rEnd = r.Offset + std::min(r.Size, rSizeLimit);
                    const uint64_t prevEnd = prev.Offset + prevSizeClamped;
                    if (rEnd > prevEnd) {
                        prev.Size = rEnd - prev.Offset;
                    }
                    continue;
                }
            }
            coalesced.push_back(r);
        }
        if (coalesced.empty()) {
            return;
        }
        const size_t effectiveCap =
            maxCachedBlocksCap != 0U
                ? maxCachedBlocksCap
                : std::max<size_t>(1U, (CtrRomFsBlockCache::kMaxCachedBlocks * 7U) / 8U);
        {
            std::scoped_lock lock(mMutex);
            if (mStop) {
                return;
            }
            BackgroundWarmBatch batch;
            batch.Id = ++mNextBackgroundBatchId;
            batch.Cache = std::move(cache);
            batch.Ranges = std::move(coalesced);
            batch.MaxCachedBlocksCap = effectiveCap;
            mBackgroundWarmJobs.push_back(std::move(batch));
            if (!mThread.joinable()) {
                mThread = std::thread([this] { Loop(); });
            }
        }
        mWake.notify_all();
    }

    // Returns once all high-priority parked reads and sequential prefetches
    // finish (and any single in-flight <= 128 KiB background slice finishes).
    // Does not wait for queued low-priority boot background warm batches.
    void Drain() {
        std::unique_lock lock(mMutex);
        ++mDrainWaiters;
        mIdle.wait(lock, [this] {
            return mJobs.empty() && mPrefetchJobs.empty() && !mBusy;
        });
        --mDrainWaiters;
        if (mDrainWaiters == 0U && !mBackgroundWarmJobs.empty()) {
            mWake.notify_all();
        }
    }

    // Waits until every queue, including low-priority boot background warm
    // batches, is completely drained (intended for deterministic tests).
    void DrainAll() {
        std::unique_lock lock(mMutex);
        mIdle.wait(lock, [this] {
            return mJobs.empty() && mPrefetchJobs.empty() &&
                   mBackgroundWarmJobs.empty() && !mBusy;
        });
    }

    static constexpr std::chrono::milliseconds kDefaultBackgroundChunkPace{8};
    static constexpr std::chrono::milliseconds kFastBackgroundChunkPace{2};
    static constexpr uint64_t kFastBackgroundSliceBytes = 256ULL * 1024ULL;
    static constexpr std::chrono::milliseconds kDefaultUrgentReadBackoff{50};

    void SetBackgroundPacingForTest(std::chrono::milliseconds chunkPace,
                                    std::chrono::milliseconds urgentBackoff) {
        {
            std::scoped_lock lock(mMutex);
            mBackgroundChunkPace = std::max(std::chrono::milliseconds::zero(), chunkPace);
            mUrgentReadBackoff = std::max(std::chrono::milliseconds::zero(), urgentBackoff);
        }
        mWake.notify_all();
    }

    void SetBackgroundWarmFastMode(bool fastMode) {
        if (mBackgroundWarmFastMode.load(std::memory_order_acquire) == fastMode) {
            return;
        }
        const bool prev = mBackgroundWarmFastMode.exchange(fastMode, std::memory_order_acq_rel);
        if (!prev && fastMode) {
            std::scoped_lock lock(mMutex);
            mWake.notify_all();
        }
    }

    [[nodiscard]] bool BackgroundWarmFastMode() const noexcept {
        return mBackgroundWarmFastMode.load(std::memory_order_acquire);
    }

    void SetBackgroundWarmDeferred(bool deferred) {
        if (mBackgroundWarmDeferred.load(std::memory_order_acquire) == deferred) {
            return;
        }
        const bool prev = mBackgroundWarmDeferred.exchange(deferred, std::memory_order_acq_rel);
        if (prev && !deferred) {
            std::scoped_lock lock(mMutex);
            mWake.notify_all();
        }
    }

    bool BackgroundWarmDeferred() const noexcept {
        return mBackgroundWarmDeferred.load(std::memory_order_acquire);
    }

    bool BackgroundWarmPending() {
        std::scoped_lock lock(mMutex);
        return !mBackgroundWarmJobs.empty() || mBusyIsBackground;
    }

  private:
    struct BackgroundWarmBatch {
        uint64_t Id = 0U;
        std::shared_ptr<CtrRomFsBlockCache> Cache;
        std::vector<CtrRomFsWarmRange> Ranges;
        size_t RangeIndex = 0U;
        uint64_t OffsetWithinRange = 0U;
        size_t MaxCachedBlocksCap = 0U;
    };

    void Loop() {
#if defined(__SWITCH__)
        // Pin to Core 1 (matching ShaderStore::CompileWorker) at lowest background
        // priority 0x3B so Render Thread (Core 2) and Game Thread (Core 0) are never
        // preempted by speculative RomFS warming.
        (void)svcSetThreadCoreMask(CUR_THREAD_HANDLE, 1, 1U << 1);
        (void)svcSetThreadPriority(CUR_THREAD_HANDLE, 0x3B);
#endif
        constexpr uint64_t kBackgroundSliceBytes =
            static_cast<uint64_t>(CtrRomFsBlockCache::kMaxWarmChunkBlocks) *
            static_cast<uint64_t>(CtrRomFsBlockCache::kBlockBytes);
        auto nextBackgroundWarmAllowed = std::chrono::steady_clock::time_point::min();
        std::unique_lock lock(mMutex);
        for (;;) {
            if (mStop) {
                return;
            }
            const auto now = std::chrono::steady_clock::now();
            const bool hasUrgentOrPrefetch = !mJobs.empty() || !mPrefetchJobs.empty();
            const bool bgDeferred = mBackgroundWarmDeferred.load(std::memory_order_acquire);
            const bool bgQueuedAndAllowed =
                !mBackgroundWarmJobs.empty() && mDrainWaiters == 0U && !bgDeferred;
            if (!hasUrgentOrPrefetch &&
                (!bgQueuedAndAllowed || now < nextBackgroundWarmAllowed)) {
                if (bgQueuedAndAllowed) {
                    const auto wakeAt = nextBackgroundWarmAllowed;
                    mWake.wait_until(lock, wakeAt, [this, wakeAt] {
                        return mStop || !mJobs.empty() || !mPrefetchJobs.empty() ||
                               mBackgroundWarmJobs.empty() || mDrainWaiters != 0U ||
                               mBackgroundWarmDeferred.load(std::memory_order_acquire) ||
                               std::chrono::steady_clock::now() >= wakeAt;
                    });
                } else {
                    mWake.wait(lock, [this] {
                        return mStop || !mJobs.empty() || !mPrefetchJobs.empty() ||
                               (!mBackgroundWarmJobs.empty() && mDrainWaiters == 0U &&
                                !mBackgroundWarmDeferred.load(std::memory_order_acquire));
                    });
                }
                continue;
            }
            if (hasUrgentOrPrefetch) {
                std::shared_ptr<CtrRomFsWarmJob> job;
                bool isUrgentJob = false;
                if (!mJobs.empty()) {
                    job = std::move(mJobs.front());
                    mJobs.pop_front();
                    isUrgentJob = true;
                } else {
                    job = std::move(mPrefetchJobs.front());
                    mPrefetchJobs.pop_front();
                }
                mBusy = true;
                mBusyIsBackground = false;
                lock.unlock();
                const auto start = std::chrono::steady_clock::now();
                if (job->FileBackend != nullptr) {
                    static_cast<void>(job->FileBackend->WarmRange(job->Offset, job->Size));
                } else if (job->Cache != nullptr) {
                    static_cast<void>(job->Cache->Warm(job->Offset, job->Size, &mStopAtomic));
                }
                auto& counters = GetHitchFileReadCounters();
                counters.BackgroundCalls.fetch_add(1U, std::memory_order_relaxed);
                counters.BackgroundNanoseconds.fetch_add(
                    static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                              std::chrono::steady_clock::now() - start)
                                              .count()),
                    std::memory_order_relaxed);
                job->Done.store(true, std::memory_order_release);
                lock.lock();
                if (isUrgentJob && mUrgentReadBackoff > std::chrono::milliseconds::zero()) {
                    nextBackgroundWarmAllowed =
                        std::chrono::steady_clock::now() + mUrgentReadBackoff;
                }
                mBusy = false;
                mIdle.notify_all();
                continue;
            }

            // Lowest priority: process at most one 128 KiB slice from the head
            // background warm batch before re-checking high-priority queues,
            // pacing microSD chunks so live guest/pack I/O is never starved.
            auto& batch = mBackgroundWarmJobs.front();
            while (batch.RangeIndex < batch.Ranges.size() &&
                   batch.OffsetWithinRange >= batch.Ranges[batch.RangeIndex].Size) {
                ++batch.RangeIndex;
                batch.OffsetWithinRange = 0U;
            }
            if (batch.RangeIndex >= batch.Ranges.size() || !batch.Cache) {
                mBackgroundWarmJobs.pop_front();
                mIdle.notify_all();
                continue;
            }
            if (batch.Cache->HasActiveSyncRead() &&
                mUrgentReadBackoff > std::chrono::milliseconds::zero()) {
                nextBackgroundWarmAllowed =
                    std::chrono::steady_clock::now() + mUrgentReadBackoff;
                continue;
            }
            const bool fastMode = mBackgroundWarmFastMode.load(std::memory_order_acquire);
            const uint64_t targetSliceBytes =
                fastMode ? std::max(kBackgroundSliceBytes, kFastBackgroundSliceBytes)
                         : kBackgroundSliceBytes;
            const auto& curRange = batch.Ranges[batch.RangeIndex];
            const uint64_t remaining = curRange.Size - batch.OffsetWithinRange;
            const size_t sliceSize =
                static_cast<size_t>(std::min<uint64_t>(remaining, targetSliceBytes));
            const uint64_t sliceOffset = curRange.Offset + batch.OffsetWithinRange;
            batch.OffsetWithinRange += sliceSize;
            while (batch.RangeIndex < batch.Ranges.size() &&
                   batch.OffsetWithinRange >= batch.Ranges[batch.RangeIndex].Size) {
                ++batch.RangeIndex;
                batch.OffsetWithinRange = 0U;
            }
            const uint64_t batchId = batch.Id;
            std::shared_ptr<CtrRomFsBlockCache> bgCache = batch.Cache;
            const size_t bgCap = batch.MaxCachedBlocksCap;
            if (batch.RangeIndex >= batch.Ranges.size()) {
                mBackgroundWarmJobs.pop_front();
            }
            mBusy = true;
            mBusyIsBackground = true;
            lock.unlock();

            bool dropBatch = false;
            bool hitDisk = false;
            if (bgCap > 0U && bgCache->CachedBlockCount() >= bgCap) {
                dropBatch = true;
            } else {
                const uint64_t readsBefore = bgCache->StreamReadCallCount();
                const auto start = std::chrono::steady_clock::now();
                const bool ok = bgCache->Warm(sliceOffset, sliceSize, &mStopAtomic);
                hitDisk = bgCache->StreamReadCallCount() != readsBefore;
                if (hitDisk) {
                    auto& counters = GetHitchFileReadCounters();
                    counters.BackgroundCalls.fetch_add(1U, std::memory_order_relaxed);
                    counters.BackgroundNanoseconds.fetch_add(
                        static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                  std::chrono::steady_clock::now() - start)
                                                  .count()),
                        std::memory_order_relaxed);
                }
                if (!ok && mStopAtomic.load(std::memory_order_acquire)) {
                    dropBatch = true;
                }
            }

            lock.lock();
            if (dropBatch && !mBackgroundWarmJobs.empty() &&
                mBackgroundWarmJobs.front().Id == batchId) {
                mBackgroundWarmJobs.pop_front();
            }
            if (hitDisk && mBackgroundChunkPace > std::chrono::milliseconds::zero()) {
                const bool fastPace = mBackgroundWarmFastMode.load(std::memory_order_acquire);
                const auto effectivePace =
                    fastPace ? std::min(mBackgroundChunkPace, kFastBackgroundChunkPace)
                             : mBackgroundChunkPace;
                if (effectivePace > std::chrono::milliseconds::zero()) {
                    nextBackgroundWarmAllowed =
                        std::chrono::steady_clock::now() + effectivePace;
                }
            }
            mBusy = false;
            mBusyIsBackground = false;
            mIdle.notify_all();
        }
    }

    std::mutex mMutex;
    std::condition_variable mWake;
    std::condition_variable mIdle;
    std::deque<std::shared_ptr<CtrRomFsWarmJob>> mJobs;
    std::deque<std::shared_ptr<CtrRomFsWarmJob>> mPrefetchJobs;
    std::deque<BackgroundWarmBatch> mBackgroundWarmJobs;
    std::thread mThread;
    std::chrono::milliseconds mBackgroundChunkPace = kDefaultBackgroundChunkPace;
    std::chrono::milliseconds mUrgentReadBackoff = kDefaultUrgentReadBackoff;
    uint64_t mNextBackgroundBatchId = 0U;
    uint32_t mDrainWaiters = 0U;
    bool mBusy = false;
    bool mBusyIsBackground = false;
    bool mStop = false;
    std::atomic<bool> mStopAtomic{false};
    std::atomic<bool> mBackgroundWarmDeferred{false};
    std::atomic<bool> mBackgroundWarmFastMode{false};
};

struct NativeA32CtrHostServices::RomFsBackingFile : public CtrRomFsBlockCache {
    using CtrRomFsBlockCache::CtrRomFsBlockCache;
};

// Wraps a cached CtrRomFsBlockCache as a read-only NativeA32CtrFile so
// CtrLayeredRomFs base-image reads share the same coalesced 64 KiB block cache
// and sequential read-ahead as direct RomFS reads.
std::shared_ptr<NativeA32CtrFile>
CreateCachedCtrRomFsBackingFile(const std::filesystem::path& path,
                                bool skipSyncReadAhead = false);
std::shared_ptr<NativeA32CtrFile>
WrapCtrRomFsBackingFile(std::shared_ptr<CtrRomFsBlockCache> backing,
                        bool skipSyncReadAhead = false);

} // namespace Sm3dlNativeGame
