// CTR host services: the ndm:u, frd:u, ptm:u, cfg:u, y2r:u and APT:U sessions.
#include "sm3dl_native_a32_ctr_host_internal.h"
#include "sm3dl_native_a32_ctr_system_archives.h"
#include "sm3dl/sha256.h"

namespace Sm3dlNativeGame {

namespace {

// Configuration blocks with a fixed value from the Azahar defaults
// (service/cfg/cfg_defaults.cpp, Global access, read by cfg:u GetConfig).
// The requested size must be the block's size (Azahar returns InvalidSize).
// A location name block (country 0x000B0001, state 0x000B0002): 16 language
// slots of 0x40 UTF-16 code units, each holding `name` (Azahar MakeLocationNames).
std::vector<uint8_t> LocationNames(std::u16string_view name) {
    std::vector<uint8_t> value(16U * 0x40U * 2U, 0U);
    for (size_t slot = 0; slot < 16U; ++slot) {
        for (size_t index = 0; index < name.size(); ++index) {
            const size_t offset = (slot * 0x40U + index) * 2U;
            value[offset] = static_cast<uint8_t>(name[index] & 0xFFU);
            value[offset + 1U] = static_cast<uint8_t>(name[index] >> 8U);
        }
    }
    return value;
}

std::optional<std::vector<uint8_t>> AzaharDefaultConfigBlock(uint32_t blockId, uint32_t size) {
    std::vector<uint8_t> value;
    switch (blockId) {
    case 0x00030001U: value.assign(8U, 0U); break;     // UserTimeOffset
    // Username: UTF-16 name[10], u32 zero, u32 ng_word. Azahar puts its own
    // name; a neutral one here.
    case 0x00090000U: value.assign(8U, 0U); break;     // ConsoleUniqueID1
    case 0x00090001U: value.assign(8U, 0U); break;     // ConsoleUniqueID2 (GetTransferableId hashes it)
    case 0x00090002U: value.assign(4U, 0U); break;     // ConsoleUniqueID3 (random number)
    case 0x000A0000U:
        value.assign(0x1CU, 0U);
        for (size_t index = 0; index < kDefaultConsoleUsername.size() && index < 10U; ++index) {
            value[index * 2U] = static_cast<uint8_t>(kDefaultConsoleUsername[index] & 0xFFU);
            value[index * 2U + 1U] = static_cast<uint8_t>(kDefaultConsoleUsername[index] >> 8U);
        }
        break;
    case 0x000A0001U: value = {11U, 7U}; break;        // Birthday: month, day
    // CountryInfo: two unknown bytes, state, country (Azahar: Washington DC,
    // United States). Without these some titles read their buffers
    // back unwritten from the logging stub.
    case 0x000B0000U: value = {0U, 0U, 2U, 49U}; break;
    case 0x000B0001U: value = LocationNames(u"United States"); break;
    case 0x000B0002U: value = LocationNames(u"Washington DC"); break;
    case 0x000B0003U: value.assign(4U, 0U); break;     // LatitudeLongitude
    // Parental controls. Reporting "display of 3D images" restricted (masks 0x5 and 0xFFF in
    // the first word, tried 2026-12-02) does not stop the title from drawing the right eye.
    case 0x000C0000U: value.assign(0xC0U, 0U); break;
    case 0x000C0001U: value.assign(0x14U, 0U); break;  // CoppacsRestriction
    case 0x000C0002U: value.assign(0x200U, 0U); break; // ParentalRestrictionEmail
    case 0x000D0000U: value = {0x7FU, 0x7FU, 0U, 0U}; break; // EULA accepted: 0x7F.0x7F
    case 0x000E0000U: value.assign(1U, 0U); break;
    case 0x00130000U: value.assign(4U, 0U); break;     // DebugMode
    case 0x00150002U: value = {'L', '1', 0U, 0U}; break; // ServerType
    case 0x00160000U: value.assign(4U, 0U); break;
    case 0x00170000U: value.assign(4U, 0U); break;     // MiiverseAccessKey
    default: return std::nullopt;
    }
    if (value.size() != size) return std::nullopt;
    return value;
}

} // namespace

// SendSyncRequest on a client session of ndm:u.
NativeA32HostResult NativeA32CtrHostServices::HandleNdmRequest(
    sm3dl::recomp::a32::GuestState& state, NativeA32Memory& memory,
    NativeA32HostContext& context, const std::optional<std::string>& sessionType,
    uint32_t commandBuffer, NativeA32CtrSvcEvent event) {
    if (event.Detail == kNdmSuspendSchedulerRequest) {
        uint32_t performInBackground = 0;
        if (memory.Read32(commandBuffer + 4U, &performInBackground) &&
            performInBackground <= 1U &&
            memory.Write32(commandBuffer,
                           kNdmSuspendSchedulerResponse) &&
            memory.Write32(commandBuffer + 4U, kResultSuccess)) {
            mNdmSchedulerSuspended = true;
            mNdmSchedulerRunsInBackground = performInBackground != 0U;
            state.r[0] = kResultSuccess;
            event.Name += ":SuspendScheduler:background=" +
                          std::to_string(performInBackground);
            event.Detail = performInBackground;
            event.Handled = true;
            mSvcEvents.push_back(std::move(event));
            return {NativeA32HostAction::Resume};
        }
    }
    if (event.Detail == kNdmResumeSchedulerRequest &&
        memory.Write32(commandBuffer, kNdmResumeSchedulerResponse) &&
        memory.Write32(commandBuffer + 4U, kResultSuccess)) {
        mNdmSchedulerSuspended = false;
        mNdmSchedulerRunsInBackground = false;
        state.r[0] = kResultSuccess;
        event.Name += ":ResumeScheduler";
        event.Handled = true;
        mSvcEvents.push_back(std::move(event));
        return {NativeA32HostAction::Resume};
    }
    if (event.Detail == kNdmSuspendDaemonsRequest || event.Detail == kNdmResumeDaemonsRequest ||
        event.Detail == kNdmOverrideDefaultDaemonsRequest) {
        uint32_t mask = 0;
        if (memory.Read32(commandBuffer + 4U, &mask) && mask <= 0xFU &&
            memory.Write32(commandBuffer, event.Detail) && memory.Write32(commandBuffer + 4U, kResultSuccess)) {
            state.r[0] = kResultSuccess;
            event.Name += event.Detail == kNdmSuspendDaemonsRequest  ? ":SuspendDaemons:mask="
                          : event.Detail == kNdmResumeDaemonsRequest ? ":ResumeDaemons:mask="
                                                                     : ":OverrideDefaultDaemons:mask=";
            event.Name += std::to_string(mask);
            event.Handled = true;
            mSvcEvents.push_back(std::move(event));
            return {NativeA32HostAction::Resume};
        }
    }
    mSvcEvents.push_back(std::move(event));
    return {NativeA32HostAction::Wait};
}

// SendSyncRequest on a client session of frd:u or frd:a (Azahar frd.cpp). Not
// logged in, no friends; my profile follows the cfg:u region, country and
// language; screen name and Mii are the ones the keyboard and the Mii selector
// return. Commands not listed here go to the logging stub (other titles).
NativeA32HostResult NativeA32CtrHostServices::HandleFrdRequest(
    sm3dl::recomp::a32::GuestState& state, NativeA32Memory& memory,
    uint32_t commandBuffer, NativeA32CtrSvcEvent event) {
    const uint32_t header = event.Detail;
    std::vector<uint32_t> reply;           // words after the result
    std::optional<uint32_t> staticSize;    // bytes written to static buffer 0
    std::string name;
    const auto packBytes = [&reply](const std::vector<uint8_t>& bytes) {
        for (size_t offset = 0; offset < bytes.size(); offset += 4U) {
            uint32_t value = 0;
            for (size_t index = 0; index < 4U && offset + index < bytes.size(); ++index)
                value |= static_cast<uint32_t>(bytes[offset + index]) << (index * 8U);
            reply.push_back(value);
        }
    };
    switch (header) {
    case kFrdHasLoggedInRequest: name = "HasLoggedIn"; reply = {0U}; break;
    case kFrdIsOnlineRequest: name = "IsOnline"; reply = {0U}; break;
    case kFrdGetMyFriendKeyRequest: name = "GetMyFriendKey"; reply.assign(4U, 0U); break;
    case kFrdGetMyPreferenceRequest: name = "GetMyPreference"; reply = {1U, 1U, 0U}; break;
    case kFrdGetMyProfileRequest:
        name = "GetMyProfile";
        // region, country, area (state), language, platform (Azahar: 1), padding.
        packBytes({mConfig.SystemRegion, 49U, 2U, mConfig.SystemLanguage, 1U, 0U, 0U, 0U});
        break;
    case kFrdGetMyPresenceRequest: name = "GetMyPresence"; staticSize = kFrdMyPresenceSize; break;
    case kFrdGetMyScreenNameRequest: {
        name = "GetMyScreenName";
        std::vector<uint8_t> bytes(0x14U, 0U);
        for (size_t index = 0; index < kDefaultConsoleUsername.size() && index < 10U; ++index) {
            bytes[index * 2U] = static_cast<uint8_t>(kDefaultConsoleUsername[index] & 0xFFU);
            bytes[index * 2U + 1U] = static_cast<uint8_t>(kDefaultConsoleUsername[index] >> 8U);
        }
        packBytes(bytes);
        reply.push_back(0U);
        break;
    }
    case kFrdGetMyMiiRequest: name = "GetMyMii"; packBytes(CtrStandardMiiData()); break;
    case kFrdGetFriendKeyListRequest: {
        uint32_t count = 0;
        if (!memory.Read32(commandBuffer + 8U, &count) || count > 100U) break;
        name = "GetFriendKeyList";
        reply = {0U};  // no friends
        staticSize = count * kFrdFriendKeySize;
        break;
    }
    case kFrdUpdateGameModeDescriptionRequest: name = "UpdateGameModeDescription"; break;
    case kFrdAttachToEventNotificationRequest: name = "AttachToEventNotification"; break;
    case kFrdSetNotificationMaskRequest: name = "SetNotificationMask"; break;
    case kFrdGetLastResponseResultRequest: name = "GetLastResponseResult"; break;
    case kFrdSetClientSdkVersionRequest: name = "SetClientSdkVersion"; break;
    default: break;
    }
    if (name.empty()) {
        mSvcEvents.push_back(std::move(event));
        return {NativeA32HostAction::Wait};
    }
    // Static buffer 0 of the reply: zeros into the receive buffer the thread
    // set up at TLS+0x180 (descriptor, address), as large as the command fills.
    uint32_t staticDescriptor = 0, staticAddress = 0;
    if (staticSize) {
        const uint32_t table = state.thread_pointer + 0x180U;
        if (!memory.Read32(table, &staticDescriptor) || !memory.Read32(table + 4U, &staticAddress) ||
            (staticDescriptor & 0x3C0FU) != 2U || (staticDescriptor >> 14U) < *staticSize ||
            !memory.WriteBytes(staticAddress, std::vector<uint8_t>(*staticSize, 0U))) {
            event.Name += ":" + name + ":no-receive-buffer";
            mSvcEvents.push_back(std::move(event));
            return {NativeA32HostAction::Wait};
        }
        reply.push_back((*staticSize << 14U) | 2U);
        reply.push_back(staticAddress);
    }
    const uint32_t normal = 1U + static_cast<uint32_t>(reply.size()) - (staticSize ? 2U : 0U);
    bool written = memory.Write32(commandBuffer, ((header >> 16U) << 16U) | (normal << 6U) |
                                                     (staticSize ? 2U : 0U)) &&
                   memory.Write32(commandBuffer + 4U, kResultSuccess);
    for (size_t index = 0; written && index < reply.size(); ++index)
        written = memory.Write32(commandBuffer + 8U + static_cast<uint32_t>(index) * 4U, reply[index]);
    if (!written) {
        return {NativeA32HostAction::Fault, std::nullopt, 0U, "frd reply write failed"};
    }
    state.r[0] = kResultSuccess;
    event.Name += ":" + name;
    event.Handled = true;
    mSvcEvents.push_back(std::move(event));
    return {NativeA32HostAction::Resume};
}

// SendSyncRequest on a client session of ptm:u (Azahar ptm.cpp defaults). The
// logging stub answered 0 for each of these: shell closed and battery empty.
NativeA32HostResult NativeA32CtrHostServices::HandlePtmRequest(
    sm3dl::recomp::a32::GuestState& state, NativeA32Memory& memory,
    uint32_t commandBuffer, NativeA32CtrSvcEvent event) {
    const uint32_t header = event.Detail;
    std::optional<uint32_t> value;
    std::string name;
    switch (header) {
    case kPtmGetAdapterStateRequest: name = "GetAdapterState"; value = 0U; break;
    case kPtmGetShellStateRequest: name = "GetShellState"; value = 1U; break;
    case kPtmGetBatteryLevelRequest: name = "GetBatteryLevel"; value = kPtmBatteryLevelFull; break;
    case kPtmGetBatteryChargeStateRequest: name = "GetBatteryChargeState"; value = 0U; break;
    case kPtmGetPedometerStateRequest: name = "GetPedometerState"; value = 0U; break;
    case kPtmGetTotalStepCountRequest: name = "GetTotalStepCount"; value = 0U; break;
    default: break;
    }
    if (value && memory.Write32(commandBuffer, (header & 0xFFFF0000U) | 0x80U) &&
        memory.Write32(commandBuffer + 4U, kResultSuccess) && memory.Write32(commandBuffer + 8U, *value)) {
        state.r[0] = kResultSuccess;
        event.Name += ":" + name;
        event.Handled = true;
        mSvcEvents.push_back(std::move(event));
        return {NativeA32HostAction::Resume};
    }
    // GetStepHistory(hours, u64 start, mapped write buffer of hours u16): no
    // steps in any hour (Azahar's default steps per hour is 0).
    uint32_t hours = 0, descriptor = 0, address = 0;
    if (header == kPtmGetStepHistoryRequest && memory.Read32(commandBuffer + 4U, &hours) &&
        memory.Read32(commandBuffer + 16U, &descriptor) && memory.Read32(commandBuffer + 20U, &address) &&
        hours <= 0x10000U && (descriptor & 0xFU) == 0xCU && (descriptor >> 4U) == hours * 2U &&
        memory.WriteBytes(address, std::vector<uint8_t>(hours * 2U, 0U)) &&
        memory.Write32(commandBuffer, kPtmGetStepHistoryResponse) &&
        memory.Write32(commandBuffer + 4U, kResultSuccess) && memory.Write32(commandBuffer + 8U, descriptor) &&
        memory.Write32(commandBuffer + 12U, address)) {
        state.r[0] = kResultSuccess;
        event.Name += ":GetStepHistory:hours=" + std::to_string(hours);
        event.Handled = true;
        mSvcEvents.push_back(std::move(event));
        return {NativeA32HostAction::Resume};
    }
    mSvcEvents.push_back(std::move(event));
    return {NativeA32HostAction::Wait};
}

// err:f ThrowFatalError: the title gave up and asks ErrDisp for the fatal error
// screen; the console stops the title there. The host stops the run with the report
// (ERRF_FatalErrInfo) decoded, so a log says why a title stopped: the result code and
// its fields, the PC, and the message or the exception registers.
NativeA32HostResult NativeA32CtrHostServices::HandleErrfRequest(
    sm3dl::recomp::a32::GuestState& state, NativeA32Memory& memory,
    uint32_t commandBuffer, NativeA32CtrSvcEvent event) {
    static_cast<void>(state);
    std::array<uint32_t, 33> w{};
    bool readable = true;
    for (size_t i = 0; i < w.size() && readable; ++i) {
        readable = memory.Read32(commandBuffer + static_cast<uint32_t>(i * 4U), &w[i]);
    }
    if (event.Detail != kErrfThrowFatalErrorRequest || !readable) {
        mSvcEvents.push_back(std::move(event));
        return {NativeA32HostAction::Wait};
    }
    static constexpr std::array<const char*, 6> kTypes{
        "generic", "memory-corrupt", "card-removed", "exception", "failure", "logged"};
    const uint32_t type = w[1] & 0xFFU;
    const uint32_t result = w[2];
    char text[256];
    std::snprintf(text, sizeof(text),
                  "type=%s result=0x%08X (level %u summary %u module %u description %u) "
                  "pc=0x%08X process=%u title=%016llX",
                  type < kTypes.size() ? kTypes[type] : "unknown", result, result >> 27U,
                  (result >> 21U) & 0x3FU, (result >> 10U) & 0xFFU, result & 0x3FFU, w[3], w[4],
                  static_cast<unsigned long long>(w[5] | (static_cast<uint64_t>(w[6]) << 32U)));
    std::string report = text;
    if (type == 3U) {
        // ERRF_ExceptionInfo (type, FSR, FAR, FPEXC, FPINST, FPINST2), then r0-r12, SP, LR, PC, CPSR.
        static constexpr std::array<const char*, 4> kExceptions{
            "prefetch-abort", "data-abort", "undefined", "vfp"};
        const uint32_t kind = w[9] & 0xFFU;
        std::snprintf(text, sizeof(text), " exception=%s fsr=0x%08X far=0x%08X",
                      kind < kExceptions.size() ? kExceptions[kind] : "unknown", w[10], w[11]);
        report += text;
        for (size_t i = 0; i < 17U; ++i) {
            static constexpr std::array<const char*, 17> kNames{
                "r0", "r1", "r2", "r3", "r4", "r5", "r6", "r7", "r8", "r9", "r10", "r11",
                "r12", "sp", "lr", "pc", "cpsr"};
            std::snprintf(text, sizeof(text), " %s=0x%08X", kNames[i], w[15U + i]);
            report += text;
        }
    } else if (type == 4U) {
        // A failure message of up to 0x60 bytes.
        std::string message;
        for (size_t i = 0; i < 0x60U; ++i) {
            const char c = static_cast<char>((w[9U + i / 4U] >> ((i % 4U) * 8U)) & 0xFFU);
            if (c == '\0') break;
            message += (c >= 0x20 && c < 0x7F) ? c : '?';
        }
        report += " message=\"" + message + "\"";
    }
    std::fprintf(stderr, "SM3DL_GUEST_FATAL %s\n", report.c_str());
    event.Name += ":ThrowFatalError";
    event.Detail = result;
    event.Handled = true;
    mSvcEvents.push_back(std::move(event));
    return {NativeA32HostAction::Fault, std::nullopt, result, "title fatal error (err:f) " + report};
}

// SendSyncRequest on a client session of cfg:u.
NativeA32HostResult NativeA32CtrHostServices::HandleCfgRequest(
    sm3dl::recomp::a32::GuestState& state, NativeA32Memory& memory,
    NativeA32HostContext& context, const std::optional<std::string>& sessionType,
    uint32_t commandBuffer, NativeA32CtrSvcEvent event) {
    if (event.Detail == kCfgGetConfigRequest) {
        uint32_t size = 0;
        uint32_t blockId = 0;
        uint32_t descriptor = 0;
        uint32_t address = 0;
        if (memory.Read32(commandBuffer + 4U, &size) &&
            memory.Read32(commandBuffer + 8U, &blockId) &&
            memory.Read32(commandBuffer + 12U, &descriptor) &&
            memory.Read32(commandBuffer + 16U, &address) &&
            (descriptor & 0x8U) != 0U &&
            ((descriptor >> 1U) & 2U) != 0U &&
            (descriptor >> 4U) == size) {
            std::vector<uint8_t> value;
#if !defined(__SWITCH__)
            // SM3DL_CFG_LOG=1: each configuration block the title asks
            // for, once (which system settings it reads).
            if (static const bool log = [] {
                    const char* text = std::getenv("SM3DL_CFG_LOG");
                    return text != nullptr && text[0] == '1';
                }();
                log) {
                static std::vector<std::pair<uint32_t, uint32_t>> seen;
                if (std::find(seen.begin(), seen.end(), std::pair{blockId, size}) == seen.end()) {
                    seen.emplace_back(blockId, size);
                    std::fprintf(stderr, "SM3DL_CFG block=0x%08X size=0x%X pc=0x%X\n", blockId, size,
                                 static_cast<unsigned>(state.r[15]));
                }
            }
#endif
            if (blockId == kCfgSoundOutputModeBlockId && size == 1U) {
                value.push_back(mConfig.SoundOutputMode);
            } else if (blockId == kCfgLanguageBlockId && size == 1U) {
                value.push_back(mConfig.SystemLanguage);
            } else if (blockId == kCfgStereoCameraSettingsBlockId &&
                       size == sizeof(mConfig.StereoCameraSettings)) {
                value.resize(size);
                std::memcpy(value.data(),
                            mConfig.StereoCameraSettings.data(),
                            value.size());
            } else if (auto fixed = AzaharDefaultConfigBlock(blockId, size)) {
                value = std::move(*fixed);
            }
            if (value.size() == size &&
                memory.WriteBytes(address, value) &&
                memory.Write32(commandBuffer, kCfgGetConfigResponse) &&
                memory.Write32(commandBuffer + 4U, kResultSuccess) &&
                memory.Write32(commandBuffer + 8U, descriptor) &&
                memory.Write32(commandBuffer + 12U, address)) {
                state.r[0] = kResultSuccess;
                std::ostringstream configDetail;
                configDetail << ":GetConfig:block=0x" << std::hex
                             << blockId << ":size=0x" << size;
                event.Name += configDetail.str();
                event.Detail = blockId;
                event.Handled = true;
                mSvcEvents.push_back(std::move(event));
                return {NativeA32HostAction::Resume};
            }
        }
    }
    if (event.Detail == kCfgGetTransferableIdRequest) {
        // Azahar: SHA-256 of ConsoleUniqueID2 (8 bytes, 0 in its default
        // configuration; Azahar draws a random one when it formats the
        // configuration, the host keeps the default so runs repeat) followed
        // by the low 20 bits of the salt; the reply is the last 8 bytes.
        uint32_t salt = 0;
        if (memory.Read32(commandBuffer + 4U, &salt)) {
            salt &= 0x000FFFFFU;
            std::array<uint8_t, 12> input{};
            for (size_t i = 0; i < 4U; ++i)
                input[8U + i] = static_cast<uint8_t>(salt >> (8U * i));
            const auto hash = sm3dl::module::detail::Sha256(input);
            auto word = [&hash](size_t offset) {
                return static_cast<uint32_t>(hash[offset]) |
                       (static_cast<uint32_t>(hash[offset + 1U]) << 8U) |
                       (static_cast<uint32_t>(hash[offset + 2U]) << 16U) |
                       (static_cast<uint32_t>(hash[offset + 3U]) << 24U);
            };
            if (memory.Write32(commandBuffer, kCfgGetTransferableIdResponse) &&
                memory.Write32(commandBuffer + 4U, kResultSuccess) &&
                memory.Write32(commandBuffer + 8U, word(24U)) &&
                memory.Write32(commandBuffer + 12U, word(28U))) {
                state.r[0] = kResultSuccess;
                std::ostringstream detail;
                detail << ":GetTransferableId:salt=0x" << std::hex << salt;
                event.Name += detail.str();
                event.Detail = salt;
                event.Handled = true;
                mSvcEvents.push_back(std::move(event));
                return {NativeA32HostAction::Resume};
            }
        }
    }
    // Azahar: COPPACS (the Canada and USA parental controls) is supported
    // only when the system region is USA (1).
    if (event.Detail == kCfgIsCoppacsSupportedRequest) {
        const uint32_t supported = mConfig.SystemRegion == 1U ? 1U : 0U;
        if (memory.Write32(commandBuffer, kCfgIsCoppacsSupportedResponse) &&
            memory.Write32(commandBuffer + 4U, kResultSuccess) &&
            memory.Write32(commandBuffer + 8U, supported)) {
            state.r[0] = kResultSuccess;
            event.Name += ":IsCoppacsSupported:" + std::to_string(supported);
            event.Detail = supported;
            event.Handled = true;
            mSvcEvents.push_back(std::move(event));
            return {NativeA32HostAction::Resume};
        }
    }
    if (event.Detail == kCfgGetRegionRequest &&
        memory.Write32(commandBuffer, kCfgGetRegionResponse) &&
        memory.Write32(commandBuffer + 4U, kResultSuccess) &&
        memory.Write32(commandBuffer + 8U, mConfig.SystemRegion)) {
        state.r[0] = kResultSuccess;
        event.Name +=
            ":GetRegion:" + std::to_string(mConfig.SystemRegion);
        event.Detail = mConfig.SystemRegion;
        event.Handled = true;
        mSvcEvents.push_back(std::move(event));
        return {NativeA32HostAction::Resume};
    }
    mSvcEvents.push_back(std::move(event));
    return {NativeA32HostAction::Wait};
}

// SendSyncRequest on a client session of y2r:u.
NativeA32HostResult NativeA32CtrHostServices::HandleY2rRequest(
    sm3dl::recomp::a32::GuestState& state, NativeA32Memory& memory,
    NativeA32HostContext& context, const std::optional<std::string>& sessionType,
    uint32_t commandBuffer, NativeA32CtrSvcEvent event) {
    const uint16_t command = static_cast<uint16_t>(event.Detail >> 16);
    std::vector<uint32_t> arguments((event.Detail >> 6) & 63U);
    bool valid = true;
    for (size_t i = 0; i < arguments.size(); ++i)
        valid &= memory.Read32(commandBuffer + 4U + static_cast<uint32_t>(i) * 4U,
                               &arguments[i]);
    if (valid) {
        auto reply = CtrServices::DispatchY2r(mY2r, command, arguments, memory);
        if (reply.Handled) {
            if (!mY2rCompletionEvent) {
                mY2rCompletionEvent = std::make_shared<KernelObject>();
                mY2rCompletionEvent->Type = "event:y2r_completion";
                mY2rCompletionEvent->ResetType = 0U;
            }
            if (reply.Clear) mY2rCompletionEvent->AvailableCount = 0;
            if (reply.Signal) mY2rCompletionEvent->AvailableCount = 1;
            const uint32_t normalWords = static_cast<uint32_t>(reply.Words.size());
            if (reply.EventHandle) {
                reply.Words.push_back(0U); // Copy one kernel handle.
                reply.Words.push_back(CreateHandle(mY2rCompletionEvent));
            }
            valid = memory.Write32(commandBuffer, uint32_t(command) << 16 |
                normalWords << 6 | (reply.EventHandle ? 2U : 0U));
            for (size_t i = 0; i < reply.Words.size(); ++i)
                valid &= memory.Write32(commandBuffer + 4U + static_cast<uint32_t>(i) * 4U,
                                        reply.Words[i]);
            if (valid) {
                state.r[0] = kResultSuccess;
                event.Handled = true;
                mSvcEvents.push_back(std::move(event));
                if (reply.Signal) WakeSynchronizationWaiters();
                return {NativeA32HostAction::Resume};
            }
        }
    }
    mSvcEvents.push_back(std::move(event));
    return {NativeA32HostAction::Wait};
}

// SendSyncRequest on a client session of APT:U.
NativeA32HostResult NativeA32CtrHostServices::HandleAptRequest(
    sm3dl::recomp::a32::GuestState& state, NativeA32Memory& memory,
    NativeA32HostContext& context, const std::optional<std::string>& sessionType,
    uint32_t commandBuffer, NativeA32CtrSvcEvent event) {
    if (auto applet = HandleAptAppletRequest(state, memory, commandBuffer, event)) {
        return *applet;
    }
    if (event.Detail == kAptGetLockHandleRequest) {
        uint32_t attributes = 0;
        if (memory.Read32(commandBuffer + 4U, &attributes)) {
            if (!mAptLock) {
                mAptLock = std::make_shared<KernelObject>();
                mAptLock->Type = "mutex:apt_lock";
                mAptLock->AvailableCount = 1;
            }
            const uint32_t lock = CreateHandle(mAptLock);
            if (memory.Write32(commandBuffer,
                               kAptGetLockHandleResponse) &&
                memory.Write32(commandBuffer + 4U, kResultSuccess) &&
                memory.Write32(commandBuffer + 8U, attributes) &&
                memory.Write32(commandBuffer + 12U, 0U) &&
                memory.Write32(commandBuffer + 16U,
                               kCopyHandleDescriptor) &&
                memory.Write32(commandBuffer + 20U, lock)) {
                state.r[0] = kResultSuccess;
                event.Name += ":GetLockHandle";
                event.Handled = true;
                mSvcEvents.push_back(std::move(event));
                return {NativeA32HostAction::Resume};
            }
            CloseHandle(lock);
        }
    }
    if (event.Detail == kAptInitializeRequest) {
        uint32_t appletId = 0;
        uint32_t attributes = 0;
        if (memory.Read32(commandBuffer + 4U, &appletId) &&
            memory.Read32(commandBuffer + 8U, &attributes)) {
            if (!mAptNotificationEvent) {
                mAptNotificationEvent =
                    std::make_shared<KernelObject>();
                mAptNotificationEvent->Type = "event:apt_notification";
            }
            if (!mAptParameterEvent) {
                mAptParameterEvent = std::make_shared<KernelObject>();
                mAptParameterEvent->Type = "event:apt_parameter";
                // The first initialized application receives Wakeup.
                mAptParameterEvent->AvailableCount = 1;
            }
            const uint32_t notification =
                CreateHandle(mAptNotificationEvent);
            const uint32_t parameter = CreateHandle(mAptParameterEvent);
            if (memory.Write32(commandBuffer, kAptInitializeResponse) &&
                memory.Write32(commandBuffer + 4U, kResultSuccess) &&
                memory.Write32(commandBuffer + 8U,
                               kTwoCopyHandlesDescriptor) &&
                memory.Write32(commandBuffer + 12U, notification) &&
                memory.Write32(commandBuffer + 16U, parameter)) {
                state.r[0] = kResultSuccess;
                event.Name += ":Initialize";
                event.Handled = true;
                event.Detail = appletId;
                mAptApplicationId = appletId;
                mAptWakeupPending = true;
                mSvcEvents.push_back(std::move(event));
                return {NativeA32HostAction::Resume};
            }
            CloseHandle(notification);
            CloseHandle(parameter);
        }
    }
    if (event.Detail == kAptGetSharedFontRequest) {
        // Memory block with the replacement font, relocated to
        // kCtrSharedFontAddress; MapMemoryBlock fills it. One object only
        // per process: reuses the one of a handle that is still open.
        std::shared_ptr<KernelObject> font;
        for (const auto& record : mHandles) {
            if (record.Object && record.Object->Type == "shared_memory:apt_font") {
                font = record.Object;
                break;
            }
        }
        if (!font) {
            font = std::make_shared<KernelObject>();
            font->Type = "shared_memory:apt_font";
            font->FileSize = kCtrSharedFontMemorySize;
        }
        const uint32_t handle = CreateHandle(font);
        const uint32_t sharedFontAddr = SharedFontAddress();
        if (memory.Write32(commandBuffer, kAptGetSharedFontResponse) &&
            memory.Write32(commandBuffer + 4U, kResultSuccess) &&
            memory.Write32(commandBuffer + 8U, sharedFontAddr) &&
            memory.Write32(commandBuffer + 12U, kCopyHandleDescriptor) &&
            memory.Write32(commandBuffer + 16U, handle)) {
            state.r[0] = kResultSuccess;
            event.Name += ":GetSharedFont";
            event.Handled = true;
            mSvcEvents.push_back(std::move(event));
            return {NativeA32HostAction::Resume};
        }
        CloseHandle(handle);
    }
    if (event.Detail == kAptEnableRequest &&
        memory.Write32(commandBuffer, kAptEnableResponse) &&
        memory.Write32(commandBuffer + 4U, kResultSuccess)) {
        state.r[0] = kResultSuccess;
        event.Name += ":Enable";
        event.Handled = true;
        mSvcEvents.push_back(std::move(event));
        return {NativeA32HostAction::Resume};
    }
    if (event.Detail == kAptNotifyToWaitRequest &&
        memory.Write32(commandBuffer, kAptNotifyToWaitResponse) &&
        memory.Write32(commandBuffer + 4U, kResultSuccess)) {
        state.r[0] = kResultSuccess;
        event.Name += ":NotifyToWait";
        event.Handled = true;
        mSvcEvents.push_back(std::move(event));
        return {NativeA32HostAction::Resume};
    }
    if (event.Detail == kAptReceiveParameterRequest &&
        mAptWakeupPending) {
        uint32_t appletId = 0;
        uint32_t bufferSize = 0;
        uint32_t staticDescriptor = 0;
        uint32_t staticAddress = 0;
        const uint32_t staticBufferTable =
            state.thread_pointer + 0x180U;
        if (memory.Read32(commandBuffer + 4U, &appletId) &&
            memory.Read32(commandBuffer + 8U, &bufferSize) &&
            appletId == mAptApplicationId && bufferSize <= 0x1000U &&
            memory.Read32(staticBufferTable, &staticDescriptor) &&
            memory.Read32(staticBufferTable + 4U, &staticAddress) &&
            (staticDescriptor & 0xFU) == 2U &&
            (staticDescriptor >> 14U) >= bufferSize &&
            memory.Fill(staticAddress, bufferSize, 0) &&
            memory.Write32(commandBuffer,
                           kAptReceiveParameterResponse) &&
            memory.Write32(commandBuffer + 4U, kResultSuccess) &&
            memory.Write32(commandBuffer + 8U, 0U) &&
            memory.Write32(commandBuffer + 12U, 1U) &&
            memory.Write32(commandBuffer + 16U, 0U) &&
            memory.Write32(commandBuffer + 20U,
                           kMoveHandleDescriptor) &&
            memory.Write32(commandBuffer + 24U, 0U) &&
            memory.Write32(commandBuffer + 28U,
                           (bufferSize << 14U) | 2U) &&
            memory.Write32(commandBuffer + 32U, staticAddress)) {
            mAptWakeupPending = false;
            state.r[0] = kResultSuccess;
            event.Name += ":ReceiveParameter:Wakeup";
            event.Handled = true;
            mSvcEvents.push_back(std::move(event));
            return {NativeA32HostAction::Resume};
        }
    }
    if (event.Detail == kAptAppletUtilityRequest) {
        uint32_t utilityCommand = 0;
        uint32_t inputSize = 0;
        uint32_t outputSize = 0;
        uint32_t inputDescriptor = 0;
        uint32_t inputAddress = 0;
        uint32_t outputDescriptor = 0;
        uint32_t outputAddress = 0;
        uint32_t transition = 0;
        uint8_t shellState = 0;
        const uint32_t staticBufferTable =
            state.thread_pointer + 0x180U;
        if (memory.Read32(commandBuffer + 4U, &utilityCommand) &&
            memory.Read32(commandBuffer + 8U, &inputSize) &&
            memory.Read32(commandBuffer + 12U, &outputSize) &&
            memory.Read32(commandBuffer + 16U, &inputDescriptor) &&
            memory.Read32(commandBuffer + 20U, &inputAddress) &&
            memory.Read32(staticBufferTable, &outputDescriptor) &&
            memory.Read32(staticBufferTable + 4U, &outputAddress)) {
            event.Name += ":AppletUtility:command=" +
                          std::to_string(utilityCommand) +
                          ":input=" + std::to_string(inputSize) +
                          ":output=" + std::to_string(outputSize);
            const bool validStaticBuffers =
                (inputDescriptor & 0xFU) == 2U &&
                ((inputDescriptor >> 10U) & 0xFU) == 1U &&
                (inputDescriptor >> 14U) >= inputSize &&
                (outputDescriptor & 0xFU) == 2U &&
                ((outputDescriptor >> 10U) & 0xFU) == 0U &&
                (outputDescriptor >> 14U) >= outputSize;
            const bool unlockTransition =
                utilityCommand == kAptUtilityUnlockTransition &&
                inputSize == sizeof(uint32_t) && outputSize == 1U &&
                memory.Read32(inputAddress, &transition);
            const bool sleepIfShellClosed =
                utilityCommand == kAptUtilitySleepIfShellClosed &&
                inputSize == sizeof(uint8_t) && outputSize == 1U &&
                memory.Read8(inputAddress, &shellState);
            if (validStaticBuffers &&
                (unlockTransition || sleepIfShellClosed) &&
                memory.Fill(outputAddress, outputSize, 0U) &&
                memory.Write32(commandBuffer,
                               kAptAppletUtilityResponse) &&
                memory.Write32(commandBuffer + 4U, kResultSuccess) &&
                memory.Write32(commandBuffer + 8U, kResultSuccess) &&
                memory.Write32(commandBuffer + 12U,
                               (outputSize << 14U) | 2U) &&
                memory.Write32(commandBuffer + 16U, outputAddress)) {
                state.r[0] = kResultSuccess;
                if (unlockTransition) {
                    event.Name += ":UnlockTransition:" +
                                  std::to_string(transition);
                    event.Detail = transition;
                } else {
                    event.Name += ":SleepIfShellClosed:open";
                    event.Detail = shellState;
                }
                event.Handled = true;
                mSvcEvents.push_back(std::move(event));
                return {NativeA32HostAction::Resume};
            }
        }
    }
    mSvcEvents.push_back(std::move(event));
    return {NativeA32HostAction::Wait};
}

} // namespace Sm3dlNativeGame
