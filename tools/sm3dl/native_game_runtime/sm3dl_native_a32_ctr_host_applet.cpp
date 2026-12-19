// CTR host services: the APT:U library applet and the Mii selector in HLE.
// The software keyboard (applets/swkbd.cpp) closes the same way with the
// console username, as Azahar's default keyboard frontend does.
//
// Follows Azahar (service/apt/applet_manager.cpp, apt.cpp and
// applets/mii_selector.cpp): PreloadLibraryApplet/PrepareToStartLibraryApplet
// register the applet in the library slot, GetAppletInfo answers
// "registered && loaded", SendParameter(Request) receives Response with the
// capture block, and StartLibraryApplet closes the selector at once with
// WakeupByExit and the default Mii (Azahar's default frontend does the same).
#include "sm3dl_native_a32_ctr_host_internal.h"
#include "ctr_aes_ccm.h"
#include "starboard_mii_bridge.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <string>
#include <string_view>

namespace Sm3dlNativeGame {

namespace {

// Azahar applet_manager.h: SoftwareKeyboard1/2 = 0x201/0x401, Ed1/Ed2 (the
// Mii selector) = 0x202/0x402.
constexpr uint32_t kAptSoftwareKeyboard1 = 0x201U;
constexpr uint32_t kAptSoftwareKeyboard2 = 0x401U;
constexpr uint32_t kAptMiiSelectorEd1 = 0x202U;
constexpr uint32_t kAptMiiSelectorEd2 = 0x402U;
// SoftwareKeyboardConfig (applets/swkbd.h, libctru SwkbdState): 0x400 bytes.
constexpr uint32_t kSwkbdConfigSize = 0x400U;
constexpr size_t kSwkbdType = 0x00U;
constexpr size_t kSwkbdButtonsMinusOne = 0x04U;
constexpr size_t kSwkbdValidInput = 0x08U;
constexpr size_t kSwkbdFilterFlags = 0x18U;
constexpr size_t kSwkbdSaveStateFlags = 0x1CU;
constexpr size_t kSwkbdMaxTextLength = 0x20U;
constexpr size_t kSwkbdHintTextOffset = 0x64U;
constexpr size_t kSwkbdHintTextMaxChars = 64U;
constexpr size_t kSwkbdInitialTextOffset = 0x120U;
constexpr size_t kSwkbdDictOffset = 0x124U;
constexpr size_t kSwkbdInitialStatusOffset = 0x128U;
constexpr size_t kSwkbdInitialLearningOffset = 0x12CU;
constexpr size_t kSwkbdSharedMemorySize = 0x130U;
constexpr size_t kSwkbdVersion = 0x134U;
constexpr size_t kSwkbdReturnCode = 0x138U;
constexpr size_t kSwkbdStatusOffset = 0x13CU;
constexpr size_t kSwkbdLearningOffset = 0x140U;
constexpr size_t kSwkbdTextOffset = 0x144U;
constexpr size_t kSwkbdTextLength = 0x148U;
constexpr size_t kSwkbdCallbackResult = 0x14CU;
constexpr uint32_t kSwkbdFilterCallback = 1U << 5U;
constexpr uint32_t kAptCaptureBufferInfoSize = 0x20U;
constexpr uint32_t kAptMiiConfigSize = 0x104U;
// AppletPos::Library: the applet was launched by the application (Azahar's
// GetLockHandle corrects AutoLibrary to Library).
constexpr uint32_t kAptLibraryAppletAttributes = 1U;
constexpr uint32_t kAptStaticBufferMaximum = 0x1000U;

// Applet id in the event name: "0x402".
std::string HexId(uint32_t value) {
    char text[16];
    std::snprintf(text, sizeof(text), "0x%03x", value);
    return text;
}

bool IsMiiSelector(uint32_t appletId) {
    return appletId == kAptMiiSelectorEd1 || appletId == kAptMiiSelectorEd2;
}

bool IsSoftwareKeyboard(uint32_t appletId) {
    return appletId == kAptSoftwareKeyboard1 || appletId == kAptSoftwareKeyboard2;
}

bool IsHleLibraryApplet(uint32_t appletId) {
    return IsMiiSelector(appletId) || IsSoftwareKeyboard(appletId);
}

const char* LibraryAppletName(uint32_t appletId) {
    return IsSoftwareKeyboard(appletId) ? "SoftwareKeyboard" : "MiiSelector";
}

uint32_t ReadLe32(const std::vector<uint8_t>& bytes, size_t offset) {
    return static_cast<uint32_t>(bytes[offset]) | (static_cast<uint32_t>(bytes[offset + 1U]) << 8U) |
           (static_cast<uint32_t>(bytes[offset + 2U]) << 16U) |
           (static_cast<uint32_t>(bytes[offset + 3U]) << 24U);
}

void WriteLe32(std::vector<uint8_t>& bytes, size_t offset, uint32_t value) {
    for (size_t index = 0; index < 4U; ++index) {
        bytes[offset + index] = static_cast<uint8_t>(value >> (index * 8U));
    }
}

std::u16string ReadUtf16Z(const uint8_t* bytes, size_t maxBytes) {
    std::u16string out;
    const size_t units = maxBytes / 2U;
    out.reserve(std::min<size_t>(units, 64U));
    for (size_t i = 0U; i < units; ++i) {
        const char16_t ch = static_cast<char16_t>(
            static_cast<uint16_t>(bytes[i * 2U]) | (static_cast<uint16_t>(bytes[i * 2U + 1U]) << 8U));
        if (ch == 0U) break;
        out.push_back(ch);
    }
    return out;
}

std::string Utf16ToUtf8(std::u16string_view in) {
    std::string out;
    out.reserve(in.size());
    for (size_t i = 0U; i < in.size(); ++i) {
        uint32_t cp = static_cast<uint32_t>(in[i]);
        if (cp >= 0xD800U && cp <= 0xDBFFU && i + 1U < in.size()) {
            const uint32_t low = static_cast<uint32_t>(in[i + 1U]);
            if (low >= 0xDC00U && low <= 0xDFFFU) {
                cp = 0x10000U + (((cp - 0xD800U) << 10U) | (low - 0xDC00U));
                ++i;
            }
        }
        if (cp < 0x80U) {
            out.push_back(static_cast<char>(cp));
        } else if (cp < 0x800U) {
            out.push_back(static_cast<char>(0xC0U | (cp >> 6U)));
            out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
        } else if (cp < 0x10000U) {
            out.push_back(static_cast<char>(0xE0U | (cp >> 12U)));
            out.push_back(static_cast<char>(0x80U | ((cp >> 6U) & 0x3FU)));
            out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
        } else {
            out.push_back(static_cast<char>(0xF0U | (cp >> 18U)));
            out.push_back(static_cast<char>(0x80U | ((cp >> 12U) & 0x3FU)));
            out.push_back(static_cast<char>(0x80U | ((cp >> 6U) & 0x3FU)));
            out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
        }
    }
    return out;
}

// Encodes keyboard result text (either from an interactive platform keyboard
// handler such as Switch swkbd, or the default console username fallback) and
// updates the 3DS SoftwareKeyboardConfig return fields.
// Sets *cancelledOut = true when the user cancelled via the left-most button.
std::vector<uint8_t> KeyboardText(std::vector<uint8_t>& config,
                                  const CtrSoftwareKeyboardHandler* handler,
                                  NativeA32Memory* memory,
                                  uint32_t sharedMemAddress,
                                  uint64_t sharedMemSize,
                                  bool* cancelledOut = nullptr) {
    if (cancelledOut != nullptr) *cancelledOut = false;
    const uint32_t maximum = config[kSwkbdMaxTextLength] | (config[kSwkbdMaxTextLength + 1U] << 8U);
    const uint32_t buttons = ReadLe32(config, kSwkbdButtonsMinusOne);

    std::u16string text(kDefaultConsoleUsername);
    bool cancelled = false;
    if (handler != nullptr && *handler) {
        CtrSoftwareKeyboardRequest req;
        req.Type = ReadLe32(config, kSwkbdType);
        req.ButtonsMinusOne = buttons;
        req.ValidInput = ReadLe32(config, kSwkbdValidInput);
        req.MaxTextLength = maximum;
        if (config.size() >= kSwkbdHintTextOffset + kSwkbdHintTextMaxChars * 2U) {
            req.HintText = ReadUtf16Z(config.data() + kSwkbdHintTextOffset, kSwkbdHintTextMaxChars * 2U);
        }
        const uint32_t initOff = ReadLe32(config, kSwkbdInitialTextOffset);
        if (memory != nullptr && initOff != 0U && sharedMemAddress != 0U &&
            initOff < sharedMemSize) {
            const size_t avail = static_cast<size_t>(std::min<uint64_t>(sharedMemSize - initOff, 256U));
            std::vector<uint8_t> initBytes(avail, 0U);
            if (memory->ReadBytes(sharedMemAddress + initOff, initBytes)) {
                req.InitialText = ReadUtf16Z(initBytes.data(), initBytes.size());
            }
        }
        const CtrSoftwareKeyboardResponse resp = (*handler)(req);
        if (resp.Handled) {
            if (resp.Cancelled && buttons >= 1U) {
                cancelled = true;
                text.clear();
            } else {
                text = resp.Text;
            }
        }
    }

    if (maximum != 0U && text.size() > maximum) text.resize(maximum);
    // num_buttons_m1:
    //   0 -> D0Click (0)
    //   1 -> D1Click0 (1, cancel) / D1Click1 (2, confirm)
    //   2 -> D2Click0 (3, cancel) / D2Click1 (4, mid) / D2Click2 (5, confirm)
    uint32_t returnCode = 0xFFFFFFFFU;
    if (cancelled) {
        returnCode = buttons == 1U ? 1U : buttons == 2U ? 3U : 0U;
        if (cancelledOut != nullptr) *cancelledOut = true;
    } else {
        returnCode = buttons == 0U ? 0U : buttons == 1U ? 2U : buttons == 2U ? 5U : 0xFFFFFFFFU;
    }
    WriteLe32(config, kSwkbdReturnCode, returnCode);
    WriteLe32(config, kSwkbdTextOffset, 0U);
    config[kSwkbdTextLength] = static_cast<uint8_t>(text.size());
    config[kSwkbdTextLength + 1U] = static_cast<uint8_t>(text.size() >> 8U);
    std::vector<uint8_t> bytes((text.size() + 1U) * 2U, 0U);
    for (size_t index = 0; index < text.size(); ++index) {
        bytes[index * 2U] = static_cast<uint8_t>(text[index] & 0xFFU);
        bytes[index * 2U + 1U] = static_cast<uint8_t>(text[index] >> 8U);
    }
    return bytes;
}

// Mii selector title by cfg region (JPN, USA, EUR, AUS, CHN, KOR, TWN).
uint64_t MiiSelectorTitleId(uint32_t region) {
    constexpr std::array<uint64_t, 7> titles{
        0x000400300000C102ULL, 0x000400300000C902ULL, 0x000400300000D102ULL,
        0x000400300000C102ULL, 0x000400300000D902ULL, 0x000400300000DF02ULL,
        0x000400300000E502ULL};
    return titles[region < titles.size() ? region : 2U];
}

// The software keyboard's title by region (Azahar applet_titleids).
uint64_t SoftwareKeyboardTitleId(uint32_t region) {
    constexpr std::array<uint64_t, 7> titles{
        0x000400300000C002ULL, 0x000400300000C802ULL, 0x000400300000D002ULL,
        0x000400300000C002ULL, 0x000400300000D802ULL, 0x000400300000DE02ULL,
        0x000400300000E402ULL};
    return titles[region < titles.size() ? region : 2U];
}

void PutBe16(std::vector<uint8_t>& bytes, size_t offset, uint16_t value) {
    bytes[offset] = static_cast<uint8_t>(value >> 8U);
    bytes[offset + 1U] = static_cast<uint8_t>(value);
}

void PutBe32(std::vector<uint8_t>& bytes, size_t offset, uint32_t value) {
    PutBe16(bytes, offset, static_cast<uint16_t>(value >> 16U));
    PutBe16(bytes, offset + 2U, static_cast<uint16_t>(value));
}

void PutUtf16Le(std::vector<uint8_t>& bytes, size_t offset, std::string_view text) {
    for (size_t i = 0; i < text.size(); ++i) {
        bytes[offset + i * 2U] = static_cast<uint8_t>(text[i]);
    }
}

// CRC-16 poly 0x1021, initial value 0, no reflection (3dbrew Mii#Checksum).
uint16_t MiiChecksum(const uint8_t* data, size_t size) {
    uint16_t crc = 0;
    for (size_t i = 0; i < size; ++i) {
        crc ^= static_cast<uint16_t>(data[i] << 8U);
        for (int bit = 0; bit < 8; ++bit) {
            crc = (crc & 0x8000U) != 0U ? static_cast<uint16_t>((crc << 1U) ^ 0x1021U)
                                        : static_cast<uint16_t>(crc << 1U);
        }
    }
    return crc;
}

// MiiResult (0x84 bytes) with Azahar's default Mii
// (MiiSelector::GetStandardMiiResult, dump of the firmware 11.8.0 selector).
std::vector<uint8_t> StandardMiiResult() {
    std::vector<uint8_t> result(0x84U, 0U);
    PutBe32(result, 0x00U, 0U);           // return_code: Mii chosen
    PutBe32(result, 0x04U, 0U);           // is_guest_mii_selected
    PutBe32(result, 0x08U, 0xFFFFFFFFU);  // selected_guest_mii_index
    constexpr size_t mii = 0x0CU;         // ChecksummedMiiData
    if (const auto bridged = StarboardCtr::MiiBridge::ActiveMiiStoreData(); bridged.has_value()) {
        std::copy(bridged->begin(), bridged->end(), result.begin() + mii);
        return result;
    }
    result[mii + 0x00U] = 0x03U;          // version
    result[mii + 0x01U] = 0x00U;          // mii_options
    result[mii + 0x02U] = 0x10U;          // mii_pos
    result[mii + 0x03U] = 0x30U;          // console_identity (3DS)
    PutBe32(result, mii + 0x04U, 0xD285B6B3U);  // system_id (u64 big-endian)
    PutBe32(result, mii + 0x08U, 0x00C8850AU);
    PutBe32(result, mii + 0x0CU, 0x98391EE4U);  // mii_id
    constexpr std::array<uint8_t, 6> mac{0x40U, 0xF4U, 0x07U, 0xB7U, 0x37U, 0x10U};
    std::copy(mac.begin(), mac.end(), result.begin() + mii + 0x10U);
    PutBe16(result, mii + 0x18U, 0xA600U);      // mii_details
    PutUtf16Le(result, mii + 0x1AU, "Citra");   // mii_name (10 UTF-16)
    result[mii + 0x2EU] = 0x40U;                // height
    result[mii + 0x2FU] = 0x40U;                // width
    result[mii + 0x32U] = 0x21U;                // hair_style
    result[mii + 0x33U] = 0x01U;                // hair_details
    PutBe32(result, mii + 0x34U, 0x02684418U);  // eye_details
    PutBe32(result, mii + 0x38U, 0x26344614U);  // eyebrow_details
    PutBe16(result, mii + 0x3CU, 0x8112U);      // nose_details
    PutBe16(result, mii + 0x3EU, 0x1768U);      // mouth_details
    PutBe16(result, mii + 0x40U, 0x0D00U);      // mustache_details
    PutBe16(result, mii + 0x42U, 0x0029U);      // beard_details
    PutBe16(result, mii + 0x44U, 0x0052U);      // glasses_details
    PutBe16(result, mii + 0x46U, 0x4850U);      // mole_details
    PutUtf16Le(result, mii + 0x48U, "flTobi");  // author_name
    // 0x5C bytes of MiiData + 2 of padding, big-endian CRC at +0x5E.
    PutBe16(result, mii + 0x5EU, MiiChecksum(result.data() + mii, 0x5EU));
    return result;
}

} // namespace

std::vector<uint8_t> CtrStandardMiiData() {
    const auto result = StandardMiiResult();
    return {result.begin() + 0x0C, result.begin() + 0x0C + 0x60};
}

void NativeA32CtrHostServices::SendAptParameter(AptParameter parameter) {
    const bool toApplication = parameter.Destination == mAptApplicationId;
    mAptParameter = std::move(parameter);
    if (toApplication && mAptParameterEvent) {
        mAptParameterEvent->AvailableCount = 1;
        WakeSynchronizationWaiters();
    }
}

void NativeA32CtrHostServices::CompleteMiiSelector(
    bool cancelled, const std::array<uint8_t, 96>* chosenCfsd) {
    if (!mPendingMiiSelector) {
        return;
    }
    const uint32_t appletId = mPendingMiiSelectorAppletId;
    const uint32_t parent = mPendingMiiSelectorParent;
    const bool allowCancel = mPendingMiiSelectorRequest.EnableCancelButton;
    mPendingMiiSelector = false;
    mPendingMiiSelectorAppletId = 0U;
    mPendingMiiSelectorParent = 0U;
    mPendingMiiSelectorRequest = {};
    mAptLibraryApplet = {};

    std::vector<uint8_t> miiResult(0x84U, 0U);
    if (cancelled && allowCancel) {
        PutBe32(miiResult, 0x00U, 1U);           // return_code: cancelled
        PutBe32(miiResult, 0x04U, 0U);           // is_guest_mii_selected
        PutBe32(miiResult, 0x08U, 0xFFFFFFFFU);  // selected_guest_mii_index
    } else if (chosenCfsd != nullptr) {
        StarboardCtr::MiiBridge::NoteSelectorMiiChosen(*chosenCfsd);
        PutBe32(miiResult, 0x00U, 0U);           // return_code: Mii chosen
        PutBe32(miiResult, 0x04U, 0U);           // is_guest_mii_selected
        PutBe32(miiResult, 0x08U, 0xFFFFFFFFU);  // selected_guest_mii_index
        std::copy(chosenCfsd->begin(), chosenCfsd->end(),
                  miiResult.begin() + 0x0CU);
    } else {
        miiResult = StandardMiiResult();
    }
    SendAptParameter({appletId, parent, kAptSignalWakeupByExit, nullptr,
                      std::move(miiResult)});
}

std::optional<NativeA32HostResult> NativeA32CtrHostServices::HandleAptAppletRequest(
    sm3dl::recomp::a32::GuestState& state, NativeA32Memory& memory,
    uint32_t commandBuffer, NativeA32CtrSvcEvent& event) {
    const uint32_t header = event.Detail;
    const uint32_t command = header >> 16U;
    // Reply with only the result (MakeBuilder(1, 0)) or with extra words.
    const auto reply = [&](uint32_t responseHeader, std::vector<uint32_t> words,
                           const std::string& name) -> std::optional<NativeA32HostResult> {
        bool written = memory.Write32(commandBuffer, responseHeader);
        for (size_t i = 0; written && i < words.size(); ++i) {
            written = memory.Write32(commandBuffer + 4U + static_cast<uint32_t>(i * 4U), words[i]);
        }
        if (!written) {
            return std::nullopt;
        }
        state.r[0] = kResultSuccess;
        event.Name += name;
        event.Handled = true;
        mSvcEvents.push_back(std::move(event));
        return NativeA32HostResult{NativeA32HostAction::Resume};
    };
    const auto result = [&](uint32_t code, const std::string& name) {
        return reply((command << 16U) | 0x40U, {code}, name);
    };
    uint32_t appletId = 0;
    if (!memory.Read32(commandBuffer + 4U, &appletId)) {
        return std::nullopt;
    }
    const std::string id = ":" + HexId(appletId);
    auto& slot = mAptLibraryApplet;
    const bool parameterPending = mAptParameter.has_value() || mAptWakeupPending;

    switch (header) {
    case kAptGetAppletInfoRequest: {
        if (slot.Registered && appletId == slot.AppletId) {
            const uint64_t title = IsSoftwareKeyboard(appletId)
                                       ? SoftwareKeyboardTitleId(mConfig.SystemRegion)
                                       : MiiSelectorTitleId(mConfig.SystemRegion);
            return reply(kAptGetAppletInfoResponse,
                         {kResultSuccess, static_cast<uint32_t>(title),
                          static_cast<uint32_t>(title >> 32U), 0U /* NAND */, 1U,
                          slot.Loaded ? 1U : 0U, kAptLibraryAppletAttributes},
                         ":GetAppletInfo" + id + (slot.Loaded ? ":loaded" : ":registered"));
        }
        if (appletId == mAptApplicationId) {
            return std::nullopt;  // the application itself: no HLE yet
        }
        return result(kAptResultNotFound, ":GetAppletInfo" + id + ":NotFound");
    }
    case kAptIsRegisteredRequest: {
        // The application and the library slot; the rest (system applets,
        // "Any*" ids) does not exist here.
        const bool registered = (mAptApplicationId != 0U && appletId == mAptApplicationId) ||
                                (slot.Registered && appletId == slot.AppletId);
        return reply(kAptIsRegisteredResponse, {kResultSuccess, registered ? 1U : 0U},
                     ":IsRegistered" + id + (registered ? ":yes" : ":no"));
    }
    case kAptPreloadLibraryAppletRequest:
    case kAptPrepareToStartLibraryAppletRequest: {
        const bool preload = header == kAptPreloadLibraryAppletRequest;
        const std::string name = preload ? ":PreloadLibraryApplet" : ":PrepareToStartLibraryApplet";
        if (!preload && parameterPending) {
            return result(kAptResultParameterPresent, name + id + ":ParameterPresent");
        }
        if (slot.Registered) {
            return result(kAptResultAlreadyExists, name + id + ":AlreadyExists");
        }
        if (!IsHleLibraryApplet(appletId)) {
            return result(kAptResultAppletNotSupported, name + id + ":no-HLE");
        }
        slot = {appletId, mAptApplicationId, true, preload, false, 0U};
        return result(kResultSuccess, name + id + ":" + LibraryAppletName(appletId));
    }
    case kAptFinishPreloadingLibraryAppletRequest:
        // Azahar marks the slot without checking the state (its own TODO).
        slot.Loaded = true;
        return result(kResultSuccess, ":FinishPreloadingLibraryApplet" + id);
    case kAptSendParameterRequest: {
        uint32_t destination = 0, signal = 0, size = 0, handleDescriptor = 0, handle = 0;
        uint32_t bufferDescriptor = 0, bufferAddress = 0;
        if (!memory.Read32(commandBuffer + 8U, &destination) ||
            !memory.Read32(commandBuffer + 12U, &signal) ||
            !memory.Read32(commandBuffer + 16U, &size) ||
            !memory.Read32(commandBuffer + 20U, &handleDescriptor) ||
            !memory.Read32(commandBuffer + 24U, &handle) ||
            !memory.Read32(commandBuffer + 28U, &bufferDescriptor) ||
            !memory.Read32(commandBuffer + 32U, &bufferAddress) ||
            (handleDescriptor & ~0x10U) != 0U || (bufferDescriptor & 0xFU) != 2U) {
            // Reason in the event (shown in the guest dump and in the stub).
            char detail[96];
            std::snprintf(detail, sizeof(detail),
                          ":SendParameter:invalid:handle_desc=0x%x:handle=0x%x:buffer_desc=0x%x",
                          handleDescriptor, handle, bufferDescriptor);
            event.Name += detail;
            return std::nullopt;
        }
        AptParameter parameter{appletId, destination, signal, nullptr, {}};
        parameter.Buffer.resize(std::min(size, bufferDescriptor >> 14U));
        if (!memory.ReadBytes(bufferAddress, parameter.Buffer)) {
            event.Name += ":SendParameter:unreadable-buffer";
            return std::nullopt;
        }
        if (handle != 0U) {
            const HandleRecord* record = LookupHandle(handle);
            if (record == nullptr) {
                event.Name += ":SendParameter:unknown-handle";
                return std::nullopt;
            }
            parameter.Object = record->Object;
        }
        const std::string name = ":SendParameter" + id + "->" + HexId(destination) +
                                 ":signal=" + std::to_string(signal);
        if (parameterPending) {
            return result(kAptResultParameterPresent, name + ":ParameterPresent");
        }
        if (slot.Registered && destination == slot.AppletId && slot.AwaitingCallback &&
            signal == kAptSignalMessage && parameter.Buffer.size() == kSwkbdConfigSize) {
            // SoftwareKeyboard::ReceiveParameterImpl, Message: the callback's
            // verdict on the text. OK closes; Close closes with BannedInput
            // and no text; Continue asks the keyboard again (the same text).
            std::vector<uint8_t> config = std::move(parameter.Buffer);
            const uint32_t verdict = ReadLe32(config, kSwkbdCallbackResult);
            const uint32_t parent = slot.Parent;
            if (verdict == 2U) {
                bool cancelled = false;
                const std::vector<uint8_t> text = KeyboardText(
                    config, &mSoftwareKeyboardHandler, &memory, slot.TextAddress, 0U, &cancelled);
                if (!memory.WriteBytes(slot.TextAddress, text)) {
                    event.Name += ":SendParameter:SoftwareKeyboard:unwritable-text";
                    return std::nullopt;
                }
                if (cancelled) {
                    const uint32_t applet = slot.AppletId;
                    slot = {};
                    SendAptParameter({applet, parent, kAptSignalWakeupByExit, nullptr, std::move(config)});
                    return result(kResultSuccess, name + ":SoftwareKeyboard:Cancelled");
                }
                SendAptParameter({slot.AppletId, parent, kAptSignalMessage, nullptr, std::move(config)});
                return result(kResultSuccess, name + ":SoftwareKeyboard:Continue");
            }
            if (verdict == 1U) {
                WriteLe32(config, kSwkbdReturnCode, 30U);  // BannedInput
                WriteLe32(config, kSwkbdTextOffset, 0U);
                config[kSwkbdTextLength] = 0U;
                config[kSwkbdTextLength + 1U] = 0U;
            }
            const uint32_t applet = slot.AppletId;
            slot = {};
            SendAptParameter({applet, parent, kAptSignalWakeupByExit, nullptr, std::move(config)});
            return result(kResultSuccess,
                          name + (verdict == 1U ? ":SoftwareKeyboard:Close" : ":SoftwareKeyboard:OK"));
        }
        if (slot.Registered && destination == slot.AppletId && IsHleLibraryApplet(destination)) {
            // MiiSelector/SoftwareKeyboard::ReceiveParameterImpl: Request with the
            // CaptureBufferInfo; answers with the capture block.
            const std::string applet = LibraryAppletName(destination);
            if (signal != kAptSignalRequest ||
                parameter.Buffer.size() != kAptCaptureBufferInfoSize) {
                event.Name += ":SendParameter:" + applet + ":unsupported:signal=" +
                              std::to_string(signal) +
                              ":size=" + std::to_string(parameter.Buffer.size());
                return std::nullopt;
            }
            uint32_t captureSize = 0;
            std::memcpy(&captureSize, parameter.Buffer.data(), sizeof(captureSize));
            auto capture = std::make_shared<KernelObject>();
            capture->Type = "shared_memory:applet_capture";
            // Size 0 (SM3DL asks for no capture) is valid: Azahar creates the empty
            // block; MapMemoryBlock refuses to map a block of size 0.
            capture->FileSize = (static_cast<uint64_t>(captureSize) + 0xFFFU) & ~0xFFFULL;
            SendAptParameter({slot.AppletId, slot.Parent, kAptSignalResponse, capture, {}});
            return result(kResultSuccess, name + ":" + applet + ":Response");
        }
        SendAptParameter(std::move(parameter));
        return result(kResultSuccess, name);
    }
    case kAptStartLibraryAppletRequest: {
        uint32_t size = 0, handleDescriptor = 0, handle = 0;
        uint32_t bufferDescriptor = 0, bufferAddress = 0;
        const bool keyboard = IsSoftwareKeyboard(appletId);
        if (!memory.Read32(commandBuffer + 8U, &size) ||
            !memory.Read32(commandBuffer + 12U, &handleDescriptor) ||
            !memory.Read32(commandBuffer + 16U, &handle) ||
            !memory.Read32(commandBuffer + 20U, &bufferDescriptor) ||
            !memory.Read32(commandBuffer + 24U, &bufferAddress) ||
            !slot.Registered || appletId != slot.AppletId || !IsHleLibraryApplet(appletId) ||
            size != (keyboard ? kSwkbdConfigSize : kAptMiiConfigSize) ||
            (bufferDescriptor & 0xFU) != 2U || (bufferDescriptor >> 14U) < size) {
            return std::nullopt;
        }
        if (parameterPending) {
            return result(kAptResultParameterPresent,
                          ":StartLibraryApplet" + id + ":ParameterPresent");
        }
        if (keyboard) {
            // SoftwareKeyboard::Start + Update: the text goes to the shared
            // memory the application passed (a block of its own memory).
            const HandleRecord* record = handle != 0U ? LookupHandle(handle) : nullptr;
            std::vector<uint8_t> config(size);
            if (record == nullptr || !record->Object->MappedAddress ||
                !memory.ReadBytes(bufferAddress, config)) {
                event.Name += ":StartLibraryApplet" + id + ":SoftwareKeyboard:no-text-memory";
                return std::nullopt;
            }
            const uint32_t textAddress = *record->Object->MappedAddress;
            bool cancelled = false;
            const std::vector<uint8_t> text = KeyboardText(
                config, &mSoftwareKeyboardHandler, &memory, textAddress, record->Object->FileSize, &cancelled);
            if (text.size() > record->Object->FileSize || !memory.WriteBytes(textAddress, text)) {
                event.Name += ":StartLibraryApplet" + id + ":SoftwareKeyboard:unwritable-text";
                return std::nullopt;
            }
            // One line per launch: what the title asked for and what it gets
            // back (interactive platform keyboard or username fallback).
            std::fprintf(stderr,
                         "[ctr-host] software keyboard 0x%03x: type=%u buttons=%u valid_input=%u "
                         "filter_flags=0x%x save_state_flags=0x%x max_text_length=%u "
                         "shared_memory=0x%08x+0x%x size_field=0x%x offsets(initial_text=0x%x "
                         "dict=0x%x initial_status=0x%x initial_learning=0x%x status=0x%x "
                         "learning=0x%x) version=0x%x -> return_code=%d text_length=%u\n",
                         appletId, ReadLe32(config, kSwkbdType), ReadLe32(config, kSwkbdButtonsMinusOne) + 1U,
                         ReadLe32(config, kSwkbdValidInput), ReadLe32(config, kSwkbdFilterFlags),
                         ReadLe32(config, kSwkbdSaveStateFlags),
                         config[kSwkbdMaxTextLength] | (config[kSwkbdMaxTextLength + 1U] << 8U), textAddress,
                         static_cast<uint32_t>(record->Object->FileSize), ReadLe32(config, kSwkbdSharedMemorySize),
                         ReadLe32(config, kSwkbdInitialTextOffset), ReadLe32(config, kSwkbdDictOffset),
                         ReadLe32(config, kSwkbdInitialStatusOffset), ReadLe32(config, kSwkbdInitialLearningOffset),
                         ReadLe32(config, kSwkbdStatusOffset), ReadLe32(config, kSwkbdLearningOffset),
                         ReadLe32(config, kSwkbdVersion),
                         static_cast<int32_t>(ReadLe32(config, kSwkbdReturnCode)),
                         config[kSwkbdTextLength] | (config[kSwkbdTextLength + 1U] << 8U));
            const uint32_t parent = slot.Parent;
            if (!cancelled && (ReadLe32(config, kSwkbdFilterFlags) & kSwkbdFilterCallback) != 0U) {
                // The application checks the text in its callback first.
                slot.AwaitingCallback = true;
                slot.TextAddress = textAddress;
                SendAptParameter({appletId, parent, kAptSignalMessage, nullptr, std::move(config)});
                return result(kResultSuccess, ":StartLibraryApplet" + id + ":SoftwareKeyboard:Message");
            }
            slot = {};
            SendAptParameter({appletId, parent, kAptSignalWakeupByExit, nullptr, std::move(config)});
            return result(kResultSuccess, ":StartLibraryApplet" + id + ":SoftwareKeyboard:WakeupByExit");
        }
        if (mInteractiveMiiSelectorEnabled) {
            std::vector<uint8_t> config(kAptMiiConfigSize, 0U);
            if (!memory.ReadBytes(bufferAddress, config)) {
                event.Name += ":StartLibraryApplet" + id + ":MiiSelector:unreadable-config";
                return std::nullopt;
            }
            CtrMiiSelectorRequest req;
            req.EnableCancelButton = config[0x00U] != 0U;
            req.EnableGuestMii = config[0x01U] != 0U;
            // MiiConfig (0x104 bytes, 3dbrew Mii_Selector): UTF-16LE title is
            // 64 code units at +0x08..+0x87 and initial_index is u32 at +0x90.
            std::string rawTitle = Utf16ToUtf8(ReadUtf16Z(config.data() + 0x08U, 0x80U));
            const bool printableTitle = !rawTitle.empty() &&
                std::all_of(rawTitle.begin(), rawTitle.end(), [](unsigned char ch) {
                    return ch >= 0x20U && ch != 0x7FU;
                });
            if (printableTitle) {
                req.Title = std::move(rawTitle);
            }
            req.InitialIndex = ReadLe32(config, 0x90U);
            mPendingMiiSelector = true;
            mPendingMiiSelectorAppletId = appletId;
            mPendingMiiSelectorParent = slot.Parent;
            mPendingMiiSelectorRequest = std::move(req);
            // Leave slot.Registered = true and defer WakeupByExit until
            // CompleteMiiSelector() is called by the host Mii picker UI.
            return result(kResultSuccess, ":StartLibraryApplet" + id + ":MiiSelector:Pending");
        }
        // Wakeup with the MiiConfig -> the selector closes at once when
        // interactive mode is disabled (unit tests & deterministic timelines):
        // WakeupByExit to the launcher, with the MiiResult.
        const uint32_t parent = slot.Parent;
        slot = {};
        SendAptParameter({appletId, parent, kAptSignalWakeupByExit, nullptr, StandardMiiResult()});
        return result(kResultSuccess, ":StartLibraryApplet" + id + ":MiiSelector:WakeupByExit");
    }
    case kAptReceiveParameterRequest:
    case kAptGlanceParameterRequest: {
        const bool glance = header == kAptGlanceParameterRequest;
        const std::string name = glance ? ":GlanceParameter" : ":ReceiveParameter";
        if (!glance && mAptWakeupPending) {
            return std::nullopt;  // the initial Wakeup goes on in HandleAptRequest
        }
        uint32_t bufferSize = 0, staticDescriptor = 0, staticAddress = 0;
        const uint32_t staticBufferTable = state.thread_pointer + 0x180U;
        if (!memory.Read32(commandBuffer + 8U, &bufferSize) ||
            !memory.Read32(staticBufferTable, &staticDescriptor) ||
            !memory.Read32(staticBufferTable + 4U, &staticAddress) ||
            bufferSize > kAptStaticBufferMaximum || (staticDescriptor & 0xFU) != 2U ||
            (staticDescriptor >> 14U) < bufferSize) {
            return std::nullopt;
        }
        AptParameter parameter;
        if (glance && mAptWakeupPending && appletId == mAptApplicationId) {
            parameter.Signal = kAptSignalWakeup;
        } else if (!mAptParameter) {
            return result(kAptResultNoData, name + id + ":NoData");
        } else if (mAptParameter->Destination != appletId) {
            return result(kAptResultNotFound, name + id + ":NotFound");
        } else {
            parameter = *mAptParameter;
        }
        // APT always returns the buffer at the requested size (Azahar).
        std::vector<uint8_t> buffer = parameter.Buffer;
        const uint32_t size = std::min(static_cast<uint32_t>(buffer.size()), bufferSize);
        buffer.resize(bufferSize, 0U);
        if (!memory.WriteBytes(staticAddress, buffer)) {
            return std::nullopt;
        }
        const uint32_t object = parameter.Object ? CreateHandle(parameter.Object) : 0U;
        const auto response = reply(glance ? kAptGlanceParameterResponse : kAptReceiveParameterResponse,
                                    {kResultSuccess, parameter.Sender, parameter.Signal, size,
                                     kMoveHandleDescriptor, object, (bufferSize << 14U) | 2U,
                                     staticAddress},
                                    name + id + ":from=" + HexId(parameter.Sender) +
                                        ":signal=" + std::to_string(parameter.Signal));
        if (!response) {
            if (object != 0U) CloseHandle(object);
            return std::nullopt;
        }
        // Receive consumes; Glance consumes only DspSleep/DspWakeup (Azahar's NS).
        if (!glance || parameter.Signal == 0x8U || parameter.Signal == 0x9U) {
            if (!(glance && mAptWakeupPending)) mAptParameter.reset();
        }
        return response;
    }
    case kAptReplySleepQueryRequest: {
        // The application's answer to a sleep query (the host sends none).
        uint32_t answer = 0;
        if (!memory.Read32(commandBuffer + 8U, &answer)) {
            return std::nullopt;
        }
        return result(kResultSuccess, ":ReplySleepQuery" + id + ":reply=" + std::to_string(answer));
    }
    case kAptSendCaptureBufferInfoRequest: {
        // Size, then a static buffer; the applet reads it with ReceiveCaptureBufferInfo.
        uint32_t size = 0, descriptor = 0, address = 0;
        if (!memory.Read32(commandBuffer + 4U, &size) || !memory.Read32(commandBuffer + 8U, &descriptor) ||
            !memory.Read32(commandBuffer + 12U, &address) || (descriptor & 0xFU) != 2U ||
            (descriptor >> 14U) < size || size < kAptCaptureBufferInfoSize) {
            return std::nullopt;
        }
        std::vector<uint8_t> info(kAptCaptureBufferInfoSize);
        if (!memory.ReadBytes(address, info)) {
            return std::nullopt;
        }
        mAptCaptureBufferInfo = std::move(info);
        return result(kResultSuccess, ":SendCaptureBufferInfo:size=" + std::to_string(size));
    }
    case kAptReceiveCaptureBufferInfoRequest: {
        // Takes what SendCaptureBufferInfo stored (nothing: size 0), padded to
        // the requested size, as Azahar's applet manager does.
        uint32_t size = 0, staticDescriptor = 0, staticAddress = 0;
        const uint32_t staticBufferTable = state.thread_pointer + 0x180U;
        if (!memory.Read32(commandBuffer + 4U, &size) || !memory.Read32(staticBufferTable, &staticDescriptor) ||
            !memory.Read32(staticBufferTable + 4U, &staticAddress) || size > kAptStaticBufferMaximum ||
            (staticDescriptor & 0xFU) != 2U || (staticDescriptor >> 14U) < size) {
            return std::nullopt;
        }
        std::vector<uint8_t> buffer = mAptCaptureBufferInfo;
        const uint32_t stored = std::min(static_cast<uint32_t>(buffer.size()), size);
        buffer.resize(size, 0U);
        if (!memory.WriteBytes(staticAddress, buffer)) {
            return std::nullopt;
        }
        mAptCaptureBufferInfo.clear();
        return reply(kAptReceiveCaptureBufferInfoResponse, {kResultSuccess, stored, (size << 14U) | 2U, staticAddress},
                     ":ReceiveCaptureBufferInfo:size=" + std::to_string(stored));
    }
    case kAptSetAppCpuTimeLimitRequest: {
        // Words: 1 (always), then the percentage of the system core.
        uint32_t percent = 0;
        if (!memory.Read32(commandBuffer + 8U, &percent)) {
            return std::nullopt;
        }
        mAptCpuTimeLimit = percent;
        return result(kResultSuccess, ":SetAppCpuTimeLimit:" + std::to_string(percent));
    }
    case kAptWrapRequest:
    case kAptUnwrapRequest: {
        // Azahar: AES-CCM with key slot 0x31; the key is a console secret,
        // and Azahar without the console keys uses a zero key, as here, so
        // data the title wraps itself unwraps again. Wrap removes the nonce
        // (nonce_size & ~3, at most 12 bytes, at nonce_offset) from the
        // input and writes it first, then the ciphertext and the 16-byte
        // MAC; Unwrap puts the nonce back at nonce_offset. Inputs over
        // 64 KiB are left to the generic stub.
        const bool wrap = header == kAptWrapRequest;
        std::array<uint32_t, 8> words{};
        for (size_t i = 0; i < words.size(); ++i) {
            if (!memory.Read32(commandBuffer + 4U + static_cast<uint32_t>(i * 4U), &words[i])) {
                return std::nullopt;
            }
        }
        const uint32_t outputSize = words[0], inputSize = words[1], nonceOffset = words[2];
        const uint32_t nonceSize = std::min<uint32_t>(words[3] & ~3U, 12U);
        const uint32_t inputDescriptor = words[4], inputAddress = words[5];
        const uint32_t outputDescriptor = words[6], outputAddress = words[7];
        // Mapped buffers (type bit 3), readable input (bit 1), writable
        // output (bit 2), each as large as its size word.
        const bool mapped = (inputDescriptor & 0xBU) == 0xAU && (inputDescriptor >> 4U) == inputSize &&
                            (outputDescriptor & 0xDU) == 0xCU && (outputDescriptor >> 4U) == outputSize;
        const uint32_t macSize = wrap ? 0U : 16U;
        if (!mapped || inputSize > 0x10000U || inputSize < nonceSize + macSize ||
            outputSize != (wrap ? inputSize + 16U : inputSize - 16U) ||
            nonceOffset > inputSize - nonceSize - macSize) {
            return std::nullopt;
        }
        std::vector<uint8_t> input(inputSize);
        if (!memory.ReadBytes(inputAddress, input)) {
            return std::nullopt;
        }
        CtrCcmNonce nonce{};
        const uint32_t nonceAt = wrap ? nonceOffset : 0U;
        std::copy_n(input.begin() + nonceAt, nonceSize, nonce.begin());
        std::vector<uint8_t> output;
        uint32_t code = kResultSuccess;
        if (wrap) {
            std::vector<uint8_t> plain(input.begin(), input.begin() + nonceOffset);
            plain.insert(plain.end(), input.begin() + nonceOffset + nonceSize, input.end());
            output.assign(nonce.begin(), nonce.begin() + nonceSize);
            const auto cipher = CtrCcmEncryptSign(plain, nonce, CtrAesKey{});
            output.insert(output.end(), cipher.begin(), cipher.end());
        } else if (auto plain = CtrCcmDecryptVerify(std::span(input).subspan(nonceSize), nonce, CtrAesKey{})) {
            output.assign(plain->begin(), plain->begin() + nonceOffset);
            output.insert(output.end(), nonce.begin(), nonce.begin() + nonceSize);
            output.insert(output.end(), plain->begin() + nonceOffset, plain->end());
        } else {
            code = kAptUnwrapMacMismatch;
        }
        if (!output.empty() && !memory.WriteBytes(outputAddress, output)) {
            return std::nullopt;
        }
        return reply(wrap ? kAptWrapResponse : kAptUnwrapResponse,
                     {code, inputDescriptor, inputAddress, outputDescriptor, outputAddress},
                     std::string(wrap ? ":Wrap:size=" : ":Unwrap:size=") + std::to_string(inputSize) +
                         (code == kResultSuccess ? "" : ":mac-mismatch"));
    }
    case kAptSetScreenCapturePostPermissionRequest: {
        uint32_t permission = 0;
        if (!memory.Read32(commandBuffer + 4U, &permission)) {
            return std::nullopt;
        }
        mAptScreenCapturePostPermission = permission & 0xFU;
        return result(kResultSuccess,
                      ":SetScreenCapturePostPermission:" + std::to_string(mAptScreenCapturePostPermission));
    }
    case kAptGetScreenCapturePostPermissionRequest:
        return reply(kAptGetScreenCapturePostPermissionResponse, {kResultSuccess, mAptScreenCapturePostPermission},
                     ":GetScreenCapturePostPermission:" + std::to_string(mAptScreenCapturePostPermission));
    case kAptGetAppCpuTimeLimitRequest:
        return reply(kAptGetAppCpuTimeLimitResponse, {kResultSuccess, mAptCpuTimeLimit},
                     ":GetAppCpuTimeLimit:" + std::to_string(mAptCpuTimeLimit));
    case kAptGetTargetPlatformRequest:
    case kAptCheckNew3dsRequest:
    case kAptGetApplicationRunningModeRequest: {
        // A New 3DS answers only a process with a New 3DS memory type: the kit
        // gives one to a title that requires a New 3DS (otherwise GetTargetPlatform
        // can loop forever expecting New 3DS). Every other title sees an Old 3DS,
        // as with Azahar's New 3DS setting off.
        uint32_t appMemType = 0;
        if (!memory.Read32(kConfigAppMemTypeAddress, &appMemType)) {
            return std::nullopt;
        }
        const uint32_t isNew3ds = appMemType >= 6U ? 1U : 0U;
        if (header == kAptGetApplicationRunningModeRequest) {
            // The application is registered: 1 Old 3DS, 2 New 3DS (Azahar's
            // ApplicationRunningMode).
            const uint32_t mode = isNew3ds != 0U ? 2U : 1U;
            return reply(kAptGetApplicationRunningModeResponse, {kResultSuccess, mode},
                         ":GetApplicationRunningMode:" + std::to_string(mode));
        }
        const bool platform = header == kAptGetTargetPlatformRequest;
        return reply(platform ? kAptGetTargetPlatformResponse : kAptCheckNew3dsResponse, {kResultSuccess, isNew3ds},
                     std::string(platform ? ":GetTargetPlatform:" : ":CheckNew3DS:") + std::to_string(isNew3ds));
    }
    default:
        return std::nullopt;
    }
}

} // namespace Sm3dlNativeGame
