// CTR host services: hid:USER, ir:rst, ir:USER, and HID/ExtraPad shared-memory samples.
#include "sm3dl_native_a32_ctr_host_internal.h"

#include <cmath>

namespace Sm3dlNativeGame {

// SendSyncRequest on a client session of hid:USER.
NativeA32HostResult NativeA32CtrHostServices::HandleHidRequest(
    sm3dl::recomp::a32::GuestState& state, NativeA32Memory& memory,
    NativeA32HostContext& context,
    uint32_t commandBuffer, NativeA32CtrSvcEvent event) {
    if (event.Detail == kHidGetIpcHandlesRequest) {
        if (!mHidSharedMemory) {
            mHidSharedMemory = std::make_shared<KernelObject>();
            mHidSharedMemory->Type = "shared_memory:hid";
            mHidSharedMemory->FileSize = 0x1000U;
            constexpr std::array<const char*, 5> eventNames{
                "event:hid_pad_touch_1",   "event:hid_pad_touch_2",
                "event:hid_accelerometer", "event:hid_gyroscope",
                "event:hid_debug_pad",
            };
            for (size_t index = 0; index < mHidEvents.size(); ++index) {
                mHidEvents[index] = std::make_shared<KernelObject>();
                mHidEvents[index]->Type = eventNames[index];
                mHidEvents[index]->ResetType = 0U;
            }
        }
        std::array<uint32_t, 6> handles{};
        handles[0] = CreateHandle(mHidSharedMemory);
        for (size_t index = 0; index < mHidEvents.size(); ++index) {
            handles[index + 1U] = CreateHandle(mHidEvents[index]);
        }
        bool written =
            memory.Write32(commandBuffer, kHidGetIpcHandlesResponse) &&
            memory.Write32(commandBuffer + 4U, kResultSuccess) &&
            memory.Write32(commandBuffer + 8U,
                           kSixCopyHandlesDescriptor);
        for (size_t index = 0; index < handles.size(); ++index) {
            written =
                written &&
                memory.Write32(commandBuffer + 12U +
                                   static_cast<uint32_t>(index * 4U),
                               handles[index]);
        }
        if (written) {
            state.r[0] = kResultSuccess;
            event.Name += ":GetIPCHandles";
            event.Handled = true;
            mSvcEvents.push_back(std::move(event));
            return {NativeA32HostAction::Resume};
        }
        for (const uint32_t handle : handles) {
            CloseHandle(handle);
        }
    }
    const bool enableAccelerometer =
        event.Detail == kHidEnableAccelerometerRequest;
    const bool disableAccelerometer =
        event.Detail == kHidDisableAccelerometerRequest;
    const bool enableGyroscope =
        event.Detail == kHidEnableGyroscopeRequest;
    const bool disableGyroscope =
        event.Detail == kHidDisableGyroscopeRequest;
    if (enableAccelerometer || disableAccelerometer ||
        enableGyroscope || disableGyroscope) {
        uint32_t* enableCount =
            (enableAccelerometer || disableAccelerometer)
                ? &mHidAccelerometerEnableCount
                : &mHidGyroscopeEnableCount;
        const uint32_t previousCount = *enableCount;
        if (enableAccelerometer || enableGyroscope) {
            ++*enableCount;
        } else if (*enableCount != 0U) {
            --*enableCount;
        }
        const uint32_t response =
            enableAccelerometer ? kHidEnableAccelerometerResponse
            : disableAccelerometer
                ? kHidDisableAccelerometerResponse
            : enableGyroscope ? kHidEnableGyroscopeResponse
                              : kHidDisableGyroscopeResponse;
        if (memory.Write32(commandBuffer, response) &&
            memory.Write32(commandBuffer + 4U, kResultSuccess)) {
            if (disableAccelerometer && *enableCount == 0U) {
                mHidAccelerometerScheduleInitialized = false;
            }
            if (disableGyroscope && *enableCount == 0U) {
                mHidGyroscopeScheduleInitialized = false;
            }
            state.r[0] = kResultSuccess;
            event.Name +=
                enableAccelerometer    ? ":EnableAccelerometer"
                : disableAccelerometer ? ":DisableAccelerometer"
                : enableGyroscope      ? ":EnableGyroscopeLow"
                                       : ":DisableGyroscopeLow";
            event.Detail = *enableCount;
            event.Handled = true;
            mSvcEvents.push_back(std::move(event));
            return {NativeA32HostAction::Resume};
        }
        *enableCount = previousCount;
    }
    if (event.Detail == kHidGetGyroscopeCoefficientRequest) {
        uint32_t coefficient = 0;
        static_assert(sizeof(coefficient) ==
                      sizeof(mConfig.GyroscopeRawToDpsCoefficient));
        std::memcpy(&coefficient, &mConfig.GyroscopeRawToDpsCoefficient,
                    sizeof(coefficient));
        if (memory.Write32(commandBuffer,
                           kHidGetGyroscopeCoefficientResponse) &&
            memory.Write32(commandBuffer + 4U, kResultSuccess) &&
            memory.Write32(commandBuffer + 8U, coefficient)) {
            state.r[0] = kResultSuccess;
            event.Name += ":GetGyroscopeLowRawToDpsCoefficient";
            event.Detail = coefficient;
            event.Handled = true;
            mSvcEvents.push_back(std::move(event));
            return {NativeA32HostAction::Resume};
        }
    }
    if (event.Detail == kHidGetGyroscopeCalibrationRequest) {
        std::array<uint8_t, sizeof(mConfig.GyroscopeCalibration)>
            calibration{};
        std::memcpy(calibration.data(),
                    mConfig.GyroscopeCalibration.data(),
                    calibration.size());
        if (memory.Write32(commandBuffer,
                           kHidGetGyroscopeCalibrationResponse) &&
            memory.Write32(commandBuffer + 4U, kResultSuccess) &&
            memory.WriteBytes(commandBuffer + 8U, calibration)) {
            state.r[0] = kResultSuccess;
            event.Name += ":GetGyroscopeLowCalibrateParam";
            event.Handled = true;
            mSvcEvents.push_back(std::move(event));
            return {NativeA32HostAction::Resume};
        }
    }
    mSvcEvents.push_back(std::move(event));
    return {NativeA32HostAction::Wait};
}

// SendSyncRequest on a client session of ir:rst (New 3DS C-Stick and ZL/ZR).
NativeA32HostResult NativeA32CtrHostServices::HandleIrRstRequest(
    sm3dl::recomp::a32::GuestState& state, NativeA32Memory& memory,
    NativeA32HostContext& context, const std::optional<std::string>& sessionType,
    uint32_t commandBuffer, NativeA32CtrSvcEvent event) {
    static_cast<void>(context);
    static_cast<void>(sessionType);
    if (event.Detail == kIrRstGetHandlesRequest) {
        if (!mIrRstSharedMemory) {
            mIrRstSharedMemory = std::make_shared<KernelObject>();
            mIrRstSharedMemory->Type = "shared_memory:ir_rst";
            mIrRstSharedMemory->FileSize = 0x1000U;
            mIrRstEvent = std::make_shared<KernelObject>();
            mIrRstEvent->Type = "event:ir_rst";
            mIrRstEvent->ResetType = 0U;
        }
        const uint32_t sharedMemoryHandle = CreateHandle(mIrRstSharedMemory);
        const uint32_t eventHandle = CreateHandle(mIrRstEvent);
        if (memory.Write32(commandBuffer, kIrRstGetHandlesResponse) &&
            memory.Write32(commandBuffer + 4U, kResultSuccess) &&
            memory.Write32(commandBuffer + 8U, kTwoMoveHandlesDescriptor) &&
            memory.Write32(commandBuffer + 12U, sharedMemoryHandle) &&
            memory.Write32(commandBuffer + 16U, eventHandle)) {
            state.r[0] = kResultSuccess;
            event.Name += ":GetHandles";
            event.Handled = true;
            mSvcEvents.push_back(std::move(event));
            return {NativeA32HostAction::Resume};
        }
        CloseHandle(sharedMemoryHandle);
        CloseHandle(eventHandle);
    }
    if (event.Detail == kIrRstInitializeRequest) {
        uint32_t periodMs = 0U;
        uint32_t rawCStick = 0U;
        if (memory.Read32(commandBuffer + 4U, &periodMs) &&
            memory.Read32(commandBuffer + 8U, &rawCStick) &&
            memory.Write32(commandBuffer, kIrRstInitializeResponse) &&
            memory.Write32(commandBuffer + 4U, kResultSuccess)) {
            mIrRstUpdatePeriodMs = std::clamp(
                periodMs == 0U ? kIrRstDefaultUpdatePeriodMs : periodMs, 1U,
                kIrRstMaxUpdatePeriodMs);
            mIrRstRawCStick = (rawCStick & 0xFFU) != 0U;
            mIrRstEnabled = true;
            mNextIrRstIndex = 0U;
            mIrRstScheduleInitialized = false;
            state.r[0] = kResultSuccess;
            event.Name += ":Initialize";
            event.Detail = mIrRstUpdatePeriodMs;
            event.Handled = true;
            mSvcEvents.push_back(std::move(event));
            return {NativeA32HostAction::Resume};
        }
    }
    if (event.Detail == kIrRstShutdownRequest) {
        if (memory.Write32(commandBuffer, kIrRstShutdownResponse) &&
            memory.Write32(commandBuffer + 4U, kResultSuccess)) {
            mIrRstEnabled = false;
            mIrRstScheduleInitialized = false;
            state.r[0] = kResultSuccess;
            event.Name += ":Shutdown";
            event.Handled = true;
            mSvcEvents.push_back(std::move(event));
            return {NativeA32HostAction::Resume};
        }
    }
    mSvcEvents.push_back(std::move(event));
    return {NativeA32HostAction::Wait};
}

namespace {

// New 3DS ExtraHID (Circle Pad Pro) 64-byte calibration data (Azahar extra_hid.cpp).
constexpr std::array<uint8_t, 0x40U> kIrUserCalibrationData{{
    0x00U, 0x00U, 0x08U, 0x80U, 0x85U, 0xEBU, 0x11U, 0x3FU,
    0x85U, 0xEBU, 0x11U, 0x3FU, 0xFFU, 0xFFU, 0xFFU, 0xF5U,
    0xFFU, 0x00U, 0x08U, 0x80U, 0x85U, 0xEBU, 0x11U, 0x3FU,
    0x85U, 0xEBU, 0x11U, 0x3FU, 0xFFU, 0xFFU, 0xFFU, 0x65U,
    0xFFU, 0x00U, 0x08U, 0x80U, 0x85U, 0xEBU, 0x11U, 0x3FU,
    0x85U, 0xEBU, 0x11U, 0x3FU, 0xFFU, 0xFFU, 0xFFU, 0x65U,
    0xFFU, 0x00U, 0x08U, 0x80U, 0x85U, 0xEBU, 0x11U, 0x3FU,
    0x85U, 0xEBU, 0x11U, 0x3FU, 0xFFU, 0xFFU, 0xFFU, 0x65U,
}};

uint32_t ScaleExtraHidAxis12(int16_t rawAxis) noexcept {
    constexpr float kMaxRadius = 154.0F;
    const float norm = std::clamp(static_cast<float>(rawAxis) / kMaxRadius, -1.0F, 1.0F);
    const int32_t scaled =
        0x800 + static_cast<int32_t>(std::lround(norm * static_cast<float>(0x7FF)));
    return static_cast<uint32_t>(std::clamp(scaled, 0, 0xFFF));
}

} // namespace

bool NativeA32CtrHostServices::PutIrUserReceivePacket(
    NativeA32Memory& memory, std::span<const uint8_t> payload) {
    if (!mIrUserSharedMemory || !mIrUserSharedMemory->MappedAddress.has_value() ||
        mIrUserRecvMaxPackets == 0U || mIrUserRecvMaxDataSize == 0U ||
        mIrUserRecvBegin >= mIrUserRecvMaxPackets ||
        mIrUserRecvEnd >= mIrUserRecvMaxPackets ||
        mIrUserRecvCount >= mIrUserRecvMaxPackets || payload.size() >= 0x4000U) {
        return false;
    }
    const uint32_t base = *mIrUserSharedMemory->MappedAddress;
    uint8_t networkId = 0U;
    if (!memory.Read8(base + 0x0DU, &networkId)) {
        return false;
    }
    std::vector<uint8_t> packet;
    packet.reserve(payload.size() + 5U);
    packet.push_back(0xA5U);
    packet.push_back(networkId);
    if (payload.size() < 0x40U) {
        packet.push_back(static_cast<uint8_t>(payload.size()));
    } else {
        packet.push_back(static_cast<uint8_t>((payload.size() >> 8U) | 0x40U));
        packet.push_back(static_cast<uint8_t>(payload.size() & 0xFFU));
    }
    packet.insert(packet.end(), payload.begin(), payload.end());
    packet.push_back(ComputeIrUserCrc8(packet));

    uint32_t writeOffset = 0U;
    if (mIrUserRecvCount == 0U) {
        if (packet.size() > mIrUserRecvMaxDataSize) {
            return false;
        }
    } else {
        const uint32_t firstIdx = mIrUserRecvBegin;
        const uint32_t lastIdx =
            (mIrUserRecvEnd + mIrUserRecvMaxPackets - 1U) % mIrUserRecvMaxPackets;
        uint32_t firstOffset = 0U;
        uint32_t lastOffset = 0U;
        uint32_t lastSize = 0U;
        if (!memory.Read32(base + kIrUserPacketsOffset + firstIdx * kIrUserPacketInfoSize,
                           &firstOffset) ||
            !memory.Read32(base + kIrUserPacketsOffset + lastIdx * kIrUserPacketInfoSize,
                           &lastOffset) ||
            !memory.Read32(base + kIrUserPacketsOffset + lastIdx * kIrUserPacketInfoSize + 4U,
                           &lastSize)) {
            return false;
        }
        if (firstOffset >= mIrUserRecvMaxDataSize ||
            lastOffset >= mIrUserRecvMaxDataSize ||
            lastSize > mIrUserRecvMaxDataSize) {
            return false;
        }
        writeOffset = static_cast<uint32_t>(
            (static_cast<uint64_t>(lastOffset) + lastSize) % mIrUserRecvMaxDataSize);
        const uint32_t freeSpace = static_cast<uint32_t>(
            (static_cast<uint64_t>(firstOffset) + mIrUserRecvMaxDataSize - writeOffset) %
            mIrUserRecvMaxDataSize);
        if (packet.size() > freeSpace) {
            return false;
        }
    }

    const uint32_t packetInfoAddr =
        base + kIrUserPacketsOffset + mIrUserRecvEnd * kIrUserPacketInfoSize;
    const uint32_t dataBaseAddr =
        base + kIrUserPacketsOffset + mIrUserRecvMaxPackets * kIrUserPacketInfoSize;
    if (!memory.WriteHost<uint32_t>(packetInfoAddr, writeOffset) ||
        !memory.WriteHost<uint32_t>(packetInfoAddr + 4U,
                                    static_cast<uint32_t>(packet.size()))) {
        return false;
    }
    for (size_t i = 0; i < packet.size(); ++i) {
        const uint32_t dstOff =
            (writeOffset + static_cast<uint32_t>(i)) % mIrUserRecvMaxDataSize;
        if (!memory.WriteHost<uint8_t>(dataBaseAddr + dstOff, packet[i])) {
            return false;
        }
    }

    mIrUserRecvEnd = (mIrUserRecvEnd + 1U) % mIrUserRecvMaxPackets;
    ++mIrUserRecvCount;
    if (!memory.WriteHost<uint32_t>(base + kIrUserBufferInfoOffset + 0U, mIrUserRecvBegin) ||
        !memory.WriteHost<uint32_t>(base + kIrUserBufferInfoOffset + 4U, mIrUserRecvEnd) ||
        !memory.WriteHost<uint32_t>(base + kIrUserBufferInfoOffset + 8U, mIrUserRecvCount) ||
        !memory.WriteHost<uint32_t>(base + kIrUserBufferInfoOffset + 12U, 0U)) {
        return false;
    }
    if (mIrUserReceiveEvent) {
        mIrUserReceiveEvent->AvailableCount = 1;
    }
    return true;
}

bool NativeA32CtrHostServices::WriteIrUserExtraHidSample(
    NativeA32Memory& memory,
    const ThreeDsRecomp::Input::ExtraHidState& extraState) {
    const uint32_t cx = ScaleExtraHidAxis12(extraState.CStickX);
    const uint32_t cy = ScaleExtraHidAxis12(extraState.CStickY);
    const uint32_t cstickWord = 0x10U | (cx << 8U) | (cy << 20U);
    const bool zlHeld =
        (extraState.Buttons & NativeA32HidButtonMask(NativeA32HidButton::Zl)) != 0U;
    const bool zrHeld =
        (extraState.Buttons & NativeA32HidButtonMask(NativeA32HidButton::Zr)) != 0U;
    const uint8_t buttonByte =
        0x1FU | (zlHeld ? 0U : static_cast<uint8_t>(1U << 5U)) |
        (zrHeld ? 0U : static_cast<uint8_t>(1U << 6U)) |
        static_cast<uint8_t>(1U << 7U); // R is delivered via main hid:USER.
    const std::array<uint8_t, 6> payload{{
        static_cast<uint8_t>(cstickWord & 0xFFU),
        static_cast<uint8_t>((cstickWord >> 8U) & 0xFFU),
        static_cast<uint8_t>((cstickWord >> 16U) & 0xFFU),
        static_cast<uint8_t>((cstickWord >> 24U) & 0xFFU),
        buttonByte,
        0x00U,
    }};
    if (!PutIrUserReceivePacket(memory, payload)) {
        return false;
    }
    ++mHidRuntimeProfile.IrUserSamplesWritten;
    mHidRuntimeProfile.LastCStickX = extraState.CStickX;
    mHidRuntimeProfile.LastCStickY = extraState.CStickY;
    return true;
}

// SendSyncRequest on a client session of ir:USER (Circle Pad Pro / ExtraHID).
NativeA32HostResult NativeA32CtrHostServices::HandleIrUserRequest(
    sm3dl::recomp::a32::GuestState& state, NativeA32Memory& memory,
    NativeA32HostContext& context, const std::optional<std::string>& sessionType,
    uint32_t commandBuffer, NativeA32CtrSvcEvent event) {
    static_cast<void>(context);
    static_cast<void>(sessionType);
    auto ensureEvents = [&]() {
        if (!mIrUserReceiveEvent) {
            mIrUserReceiveEvent = std::make_shared<KernelObject>();
            mIrUserReceiveEvent->Type = "event:ir_user_receive";
            mIrUserReceiveEvent->ResetType = 0U;
        }
        if (!mIrUserSendEvent) {
            mIrUserSendEvent = std::make_shared<KernelObject>();
            mIrUserSendEvent->Type = "event:ir_user_send";
            mIrUserSendEvent->ResetType = 0U;
        }
        if (!mIrUserConnStatusEvent) {
            mIrUserConnStatusEvent = std::make_shared<KernelObject>();
            mIrUserConnStatusEvent->Type = "event:ir_user_conn_status";
            mIrUserConnStatusEvent->ResetType = 0U;
        }
    };
    auto replyStatusOnly = [&](uint32_t responseHeader, uint32_t resultCode,
                               std::string_view suffix) -> NativeA32HostResult {
        if (memory.Write32(commandBuffer, responseHeader) &&
            memory.Write32(commandBuffer + 4U, resultCode)) {
            state.r[0] = kResultSuccess;
            event.Name += suffix;
            event.Detail = resultCode;
            event.Handled = true;
            mSvcEvents.push_back(std::move(event));
            return {NativeA32HostAction::Resume};
        }
        mSvcEvents.push_back(std::move(event));
        return {NativeA32HostAction::Wait};
    };

    if (event.Detail == kIrUserInitializeIrNopSharedRequest) {
        uint32_t sharedBuffSize = 0U;
        uint32_t recvBuffSize = 0U;
        uint32_t recvPktCount = 0U;
        uint32_t sendBuffSize = 0U;
        uint32_t sendPktCount = 0U;
        uint32_t baudRate = 0U;
        uint32_t handleDesc = 0U;
        uint32_t sharedMemHandle = 0U;
        if (memory.Read32(commandBuffer + 4U, &sharedBuffSize) &&
            memory.Read32(commandBuffer + 8U, &recvBuffSize) &&
            memory.Read32(commandBuffer + 12U, &recvPktCount) &&
            memory.Read32(commandBuffer + 16U, &sendBuffSize) &&
            memory.Read32(commandBuffer + 20U, &sendPktCount) &&
            memory.Read32(commandBuffer + 24U, &baudRate) &&
            memory.Read32(commandBuffer + 28U, &handleDesc) &&
            memory.Read32(commandBuffer + 32U, &sharedMemHandle)) {
            static_cast<void>(sendBuffSize);
            static_cast<void>(sendPktCount);
            static_cast<void>(baudRate);
            static_cast<void>(handleDesc);
            const HandleRecord* rec = LookupHandle(sharedMemHandle);
            if (rec != nullptr && rec->Object && rec->Object->MappedAddress.has_value() &&
                recvPktCount > 0U) {
                const uint64_t packetTableBytes =
                    static_cast<uint64_t>(recvPktCount) * kIrUserPacketInfoSize;
                const uint64_t totalRecvEnd =
                    static_cast<uint64_t>(kIrUserPacketsOffset) + recvBuffSize;
                const uint64_t blockLimit =
                    rec->Object->FileSize != 0U
                        ? std::min<uint64_t>(sharedBuffSize, rec->Object->FileSize)
                        : static_cast<uint64_t>(sharedBuffSize);
                if (packetTableBytes < recvBuffSize && totalRecvEnd <= blockLimit) {
                    ensureEvents();
                    mIrUserSharedMemory = rec->Object;
                    mIrUserRecvMaxPackets = recvPktCount;
                    mIrUserRecvMaxDataSize =
                        static_cast<uint32_t>(recvBuffSize - packetTableBytes);
                    mIrUserRecvBegin = 0U;
                    mIrUserRecvEnd = 0U;
                    mIrUserRecvCount = 0U;
                    mIrUserConnected = false;
                    mIrUserPollingEnabled = false;
                    mIrUserScheduleInitialized = false;
                    const uint32_t base = *mIrUserSharedMemory->MappedAddress;
                    std::array<uint8_t, 0x20U> initBytes{};
                    initBytes[0x0EU] = 1U; // initialized = 1
                    if (memory.WriteBytes(base, initBytes)) {
                        return replyStatusOnly(kIrUserInitializeIrNopSharedResponse,
                                               kResultSuccess, ":InitializeIrNopShared");
                    }
                }
            }
        }
    }
    if (event.Detail == kIrUserFinalizeIrNopRequest) {
        mIrUserConnected = false;
        mIrUserPollingEnabled = false;
        mIrUserScheduleInitialized = false;
        mIrUserSharedMemory.reset();
        mIrUserRecvMaxPackets = 0U;
        mIrUserRecvMaxDataSize = 0U;
        mIrUserRecvBegin = 0U;
        mIrUserRecvEnd = 0U;
        mIrUserRecvCount = 0U;
        return replyStatusOnly(kIrUserFinalizeIrNopResponse, kResultSuccess, ":FinalizeIrNop");
    }
    if (event.Detail == kIrUserClearReceiveBufferRequest) {
        mIrUserRecvBegin = 0U;
        mIrUserRecvEnd = 0U;
        mIrUserRecvCount = 0U;
        if (mIrUserSharedMemory && mIrUserSharedMemory->MappedAddress.has_value()) {
            const uint32_t base = *mIrUserSharedMemory->MappedAddress;
            const std::array<uint8_t, 16> zeros{};
            static_cast<void>(memory.WriteBytes(base + kIrUserBufferInfoOffset, zeros));
        }
        return replyStatusOnly(kIrUserClearReceiveBufferResponse, kResultSuccess,
                               ":ClearReceiveBuffer");
    }
    if (event.Detail == kIrUserClearSendBufferRequest) {
        return replyStatusOnly(kIrUserClearSendBufferResponse, kResultSuccess, ":ClearSendBuffer");
    }
    if (event.Detail == kIrUserRequireConnectionRequest) {
        uint32_t deviceIdWord = 0U;
        if (memory.Read32(commandBuffer + 4U, &deviceIdWord)) {
            const uint8_t deviceId = static_cast<uint8_t>(deviceIdWord & 0xFFU);
            ensureEvents();
            if (mIrUserSharedMemory && mIrUserSharedMemory->MappedAddress.has_value()) {
                const uint32_t base = *mIrUserSharedMemory->MappedAddress;
                if (deviceId == 1U) {
                    static_cast<void>(memory.WriteHost<uint8_t>(base + 0x08U, 2U)); // Connected
                    static_cast<void>(memory.WriteHost<uint8_t>(base + 0x09U, 0U));
                    static_cast<void>(memory.WriteHost<uint8_t>(base + 0x0AU, 2U)); // Role
                    static_cast<void>(memory.WriteHost<uint8_t>(base + 0x0CU, 1U)); // Connected flag
                    mIrUserConnected = true;
                    mIrUserConnStatusEvent->AvailableCount = 1;
                    WakeSynchronizationWaiters();
                } else {
                    static_cast<void>(memory.WriteHost<uint8_t>(base + 0x08U, 1U));
                    static_cast<void>(memory.WriteHost<uint8_t>(base + 0x09U, 2U));
                    mIrUserConnected = false;
                }
            }
            return replyStatusOnly(kIrUserRequireConnectionResponse, kResultSuccess,
                                   ":RequireConnection");
        }
    }
    if (event.Detail == kIrUserDisconnectRequest) {
        ensureEvents();
        const bool wasConnected = mIrUserConnected;
        mIrUserConnected = false;
        mIrUserPollingEnabled = false;
        mIrUserScheduleInitialized = false;
        if (mIrUserSharedMemory && mIrUserSharedMemory->MappedAddress.has_value()) {
            const uint32_t base = *mIrUserSharedMemory->MappedAddress;
            static_cast<void>(memory.WriteHost<uint8_t>(base + 0x08U, 0U));
            static_cast<void>(memory.WriteHost<uint8_t>(base + 0x0CU, 0U));
        }
        if (wasConnected) {
            mIrUserConnStatusEvent->AvailableCount = 1;
            WakeSynchronizationWaiters();
        }
        return replyStatusOnly(kIrUserDisconnectResponse, kResultSuccess, ":Disconnect");
    }
    if (event.Detail == kIrUserGetReceiveEventRequest ||
        event.Detail == kIrUserGetSendEventRequest ||
        event.Detail == kIrUserGetConnectionStatusEventRequest) {
        ensureEvents();
        const bool isRecv = event.Detail == kIrUserGetReceiveEventRequest;
        const bool isSend = event.Detail == kIrUserGetSendEventRequest;
        const auto& evObj =
            isRecv ? mIrUserReceiveEvent : (isSend ? mIrUserSendEvent : mIrUserConnStatusEvent);
        const uint32_t respHeader =
            isRecv ? kIrUserGetReceiveEventResponse
                   : (isSend ? kIrUserGetSendEventResponse
                             : kIrUserGetConnectionStatusEventResponse);
        const uint32_t handle = CreateHandle(evObj);
        if (memory.Write32(commandBuffer, respHeader) &&
            memory.Write32(commandBuffer + 4U, kResultSuccess) &&
            memory.Write32(commandBuffer + 8U, kCopyHandleDescriptor) &&
            memory.Write32(commandBuffer + 12U, handle)) {
            state.r[0] = kResultSuccess;
            event.Name += isRecv ? ":GetReceiveEvent"
                                 : (isSend ? ":GetSendEvent" : ":GetConnectionStatusEvent");
            event.Handled = true;
            mSvcEvents.push_back(std::move(event));
            return {NativeA32HostAction::Resume};
        }
        CloseHandle(handle);
    }
    if (event.Detail == kIrUserSendIrNopRequest) {
        uint32_t size = 0U;
        uint32_t staticDesc = 0U;
        uint32_t guestAddr = 0U;
        if (memory.Read32(commandBuffer + 4U, &size) &&
            memory.Read32(commandBuffer + 8U, &staticDesc) &&
            memory.Read32(commandBuffer + 12U, &guestAddr)) {
            static_cast<void>(staticDesc);
            if (!mIrUserConnected) {
                return replyStatusOnly(kIrUserSendIrNopResponse, kIrUserResultNotConnected,
                                       ":SendIrNop:not_connected");
            }
            std::vector<uint8_t> req(std::min<uint32_t>(size, 256U));
            if (size == req.size() && (req.empty() || memory.ReadBytes(guestAddr, req))) {
                ensureEvents();
                if (req.size() == 3U && req[0] == 1U) {
                    // ConfigureHIDPolling(period_ms).
                    mIrUserPollPeriodMs = std::clamp<uint32_t>(
                        req[1] == 0U ? kIrUserDefaultPollPeriodMs : req[1], 1U,
                        kIrUserMaxPollPeriodMs);
                    mIrUserPollingEnabled = true;
                    mIrUserScheduleInitialized = false;
                } else if (req.size() == 6U && req[0] == 2U) {
                    // ReadCalibrationData(offset, size).
                    const uint16_t rawOffset = static_cast<uint16_t>(
                        req[2] | (static_cast<uint16_t>(req[3]) << 8U));
                    const uint16_t rawSize = static_cast<uint16_t>(
                        req[4] | (static_cast<uint16_t>(req[5]) << 8U));
                    const uint16_t alignedOffset = static_cast<uint16_t>(rawOffset & ~0x0FU);
                    const uint16_t alignedSize = static_cast<uint16_t>(rawSize & ~0x0FU);
                    if (static_cast<size_t>(alignedOffset) + alignedSize <=
                        kIrUserCalibrationData.size()) {
                        std::vector<uint8_t> resp(5U + alignedSize);
                        resp[0] = 0x11U;
                        resp[1] = static_cast<uint8_t>(rawOffset & 0xFFU);
                        resp[2] = static_cast<uint8_t>(rawOffset >> 8U);
                        resp[3] = static_cast<uint8_t>(rawSize & 0xFFU);
                        resp[4] = static_cast<uint8_t>(rawSize >> 8U);
                        std::memcpy(resp.data() + 5U,
                                    kIrUserCalibrationData.data() + alignedOffset, alignedSize);
                        static_cast<void>(PutIrUserReceivePacket(memory, resp));
                    }
                }
                mIrUserSendEvent->AvailableCount = 1;
                WakeSynchronizationWaiters();
                return replyStatusOnly(kIrUserSendIrNopResponse, kResultSuccess, ":SendIrNop");
            }
        }
    }
    if (event.Detail == kIrUserReleaseReceivedDataRequest) {
        uint32_t count = 0U;
        if (memory.Read32(commandBuffer + 4U, &count)) {
            if (mIrUserRecvMaxPackets > 0U && mIrUserRecvCount >= count) {
                mIrUserRecvCount -= count;
                mIrUserRecvBegin = (mIrUserRecvBegin + count) % mIrUserRecvMaxPackets;
                if (mIrUserSharedMemory && mIrUserSharedMemory->MappedAddress.has_value()) {
                    const uint32_t base = *mIrUserSharedMemory->MappedAddress;
                    static_cast<void>(memory.WriteHost<uint32_t>(
                        base + kIrUserBufferInfoOffset + 0U, mIrUserRecvBegin));
                    static_cast<void>(memory.WriteHost<uint32_t>(
                        base + kIrUserBufferInfoOffset + 4U, mIrUserRecvEnd));
                    static_cast<void>(memory.WriteHost<uint32_t>(
                        base + kIrUserBufferInfoOffset + 8U, mIrUserRecvCount));
                }
                return replyStatusOnly(kIrUserReleaseReceivedDataResponse, kResultSuccess,
                                       ":ReleaseReceivedData");
            }
            return replyStatusOnly(kIrUserReleaseReceivedDataResponse, kIrUserResultNoData,
                                   ":ReleaseReceivedData:empty");
        }
    }
    if (event.Detail == kIrUserGetConnectionStatusRequest ||
        event.Detail == kIrUserGetTryingToConnectStatusRequest ||
        event.Detail == kIrUserGetConnectionRoleRequest) {
        const uint32_t respHeader =
            event.Detail == kIrUserGetConnectionStatusRequest
                ? kIrUserGetConnectionStatusResponse
                : (event.Detail == kIrUserGetTryingToConnectStatusRequest
                       ? kIrUserGetTryingToConnectStatusResponse
                       : kIrUserGetConnectionRoleResponse);
        const uint32_t value =
            event.Detail == kIrUserGetTryingToConnectStatusRequest
                ? 0U
                : (mIrUserConnected ? 2U : 0U);
        if (memory.Write32(commandBuffer, respHeader) &&
            memory.Write32(commandBuffer + 4U, kResultSuccess) &&
            memory.Write32(commandBuffer + 8U, value)) {
            state.r[0] = kResultSuccess;
            event.Name += ":GetStatus";
            event.Detail = value;
            event.Handled = true;
            mSvcEvents.push_back(std::move(event));
            return {NativeA32HostAction::Resume};
        }
    }
    mSvcEvents.push_back(std::move(event));
    return {NativeA32HostAction::Wait};
}

bool NativeA32CtrHostServices::WriteHidSample(NativeA32Memory& memory,
                                              const NativeA32HidState& state,
                                              uint64_t sampleTick) {
    if (!mHidSharedMemory || !mHidSharedMemory->MappedAddress.has_value()) {
        return false;
    }
    const uint32_t base = *mHidSharedMemory->MappedAddress;
    const uint32_t index = mNextHidPadIndex;
    const uint32_t previousIndex = (index + 7U) % 8U;
    const uint32_t entry =
        base + kHidPadEntriesOffset + index * kHidPadEntrySize;
    const uint32_t previousEntry =
        base + kHidPadEntriesOffset + previousIndex * kHidPadEntrySize;
    uint32_t previousButtons = 0;
    if (!memory.Read32(previousEntry, &previousButtons)) {
        return false;
    }
    const uint32_t buttons = ApplyCirclePadDirections(
        state.Buttons & ThreeDsRecomp::Input::kStandardHidButtonMask,
        state.CirclePadX, state.CirclePadY, mCirclePadDirectionState,
        sampleTick);
    const uint32_t changed = buttons ^ previousButtons;
    const uint32_t additions = changed & buttons;
    const uint32_t removals = changed & previousButtons;

    bool written =
        memory.WriteHost<uint32_t>(base + kHidPadCurrentStateOffset, buttons) &&
        memory.WriteHost<uint32_t>(base + kHidPadIndexOffset, index) &&
        memory.WriteHost<uint32_t>(entry, buttons) &&
        memory.WriteHost<uint32_t>(entry + 4U, additions) &&
        memory.WriteHost<uint32_t>(entry + 8U, removals) &&
        memory.WriteHost<uint16_t>(entry + 12U,
                                   static_cast<uint16_t>(state.CirclePadX)) &&
        memory.WriteHost<uint16_t>(entry + 14U,
                                   static_cast<uint16_t>(state.CirclePadY));
    if (index == 0U) {
        uint64_t previousResetTick = 0;
        written = written &&
                  memory.Read64(base + kHidPadIndexResetTicksOffset,
                                &previousResetTick, nullptr) &&
                  memory.WriteHost<uint64_t>(
                      base + kHidPadIndexResetTicksPreviousOffset,
                      previousResetTick) &&
                  memory.WriteHost<uint64_t>(
                      base + kHidPadIndexResetTicksOffset, sampleTick);
    }

    const uint32_t touchIndex = mNextHidTouchIndex;
    const uint32_t touchEntry =
        base + kHidTouchEntriesOffset + touchIndex * kHidTouchEntrySize;
    written =
        written &&
        memory.WriteHost<uint32_t>(base + kHidTouchIndexOffset, touchIndex) &&
        memory.WriteHost<uint16_t>(touchEntry, state.TouchX) &&
        memory.WriteHost<uint16_t>(touchEntry + 2U, state.TouchY) &&
        memory.WriteHost<uint32_t>(touchEntry + 4U,
                                   state.TouchPressed ? 1U : 0U);
    if (touchIndex == 0U) {
        uint64_t previousResetTick = 0;
        written = written &&
                  memory.Read64(base + kHidTouchIndexResetTicksOffset,
                                &previousResetTick, nullptr) &&
                  memory.WriteHost<uint64_t>(
                      base + kHidTouchIndexResetTicksPreviousOffset,
                      previousResetTick) &&
                  memory.WriteHost<uint64_t>(
                      base + kHidTouchIndexResetTicksOffset, sampleTick);
    }
    if (!written) {
        return false;
    }

    mNextHidPadIndex = (index + 1U) % 8U;
    mNextHidTouchIndex = (touchIndex + 1U) % 8U;
    ++mHidRuntimeProfile.SamplesWritten;
    mHidRuntimeProfile.LastSampleTick = sampleTick;
    mHidRuntimeProfile.LastButtons = buttons;
    mHidRuntimeProfile.LastAdditions = additions;
    mHidRuntimeProfile.LastRemovals = removals;
    mHidRuntimeProfile.LastCirclePadX = state.CirclePadX;
    mHidRuntimeProfile.LastCirclePadY = state.CirclePadY;
    mHidRuntimeProfile.NextPadIndex = mNextHidPadIndex;
    return true;
}

bool NativeA32CtrHostServices::WriteHidAccelerometerSample(
    NativeA32Memory& memory, const NativeA32HidState& state,
    uint64_t sampleTick) {
    if (!mHidSharedMemory || !mHidSharedMemory->MappedAddress.has_value()) {
        return false;
    }
    const uint32_t base = *mHidSharedMemory->MappedAddress;
    const std::array<int16_t, 3> entry{
        QuantizeHidSensor(state.Accelerometer[0], 512.0F),
        QuantizeHidSensor(state.Accelerometer[1], 512.0F),
        QuantizeHidSensor(state.Accelerometer[2], 512.0F),
    };
    // CTR raw axes are wired differently from the calibrated ring entries.
    const std::array<int16_t, 3> raw{
        SaturatingSensorMultiply(entry[0], -2),
        SaturatingSensorMultiply(entry[2], -2),
        SaturatingSensorMultiply(entry[1], 2),
    };
    const uint32_t index = mNextHidAccelerometerIndex;
    const uint32_t address = base + kHidAccelerometerEntriesOffset +
                             index * kHidAccelerometerEntrySize;
    bool written = memory.WriteHost<uint32_t>(
                       base + kHidAccelerometerIndexOffset, index) &&
                   WriteHidSensorVector(
                       memory, base + kHidAccelerometerRawEntryOffset, raw) &&
                   WriteHidSensorVector(memory, address, entry);
    if (index == 0U) {
        uint64_t previousResetTick = 0;
        written =
            written &&
            memory.Read64(base + kHidAccelerometerIndexResetTicksOffset,
                          &previousResetTick, nullptr) &&
            memory.WriteHost<uint64_t>(
                base + kHidAccelerometerIndexResetTicksPreviousOffset,
                previousResetTick) &&
            memory.WriteHost<uint64_t>(
                base + kHidAccelerometerIndexResetTicksOffset, sampleTick);
    }
    if (!written) {
        return false;
    }
    mNextHidAccelerometerIndex = (index + 1U) % 8U;
    ++mHidRuntimeProfile.AccelerometerSamplesWritten;
    mHidRuntimeProfile.LastAccelerometer = entry;
    mHidRuntimeProfile.NextAccelerometerIndex = mNextHidAccelerometerIndex;
    return true;
}

bool NativeA32CtrHostServices::WriteHidGyroscopeSample(
    NativeA32Memory& memory, const NativeA32HidState& state,
    uint64_t sampleTick) {
    if (!mHidSharedMemory || !mHidSharedMemory->MappedAddress.has_value()) {
        return false;
    }
    const uint32_t base = *mHidSharedMemory->MappedAddress;
    const std::array<int16_t, 3> entry{
        QuantizeHidSensor(state.GyroscopeDegreesPerSecond[0],
                          mConfig.GyroscopeRawToDpsCoefficient),
        QuantizeHidSensor(state.GyroscopeDegreesPerSecond[1],
                          mConfig.GyroscopeRawToDpsCoefficient),
        QuantizeHidSensor(state.GyroscopeDegreesPerSecond[2],
                          mConfig.GyroscopeRawToDpsCoefficient),
    };
    const std::array<int16_t, 3> raw{
        entry[0],
        entry[2],
        SaturatingSensorMultiply(entry[1], -1),
    };
    const uint32_t index = mNextHidGyroscopeIndex;
    const uint32_t address =
        base + kHidGyroscopeEntriesOffset + index * kHidGyroscopeEntrySize;
    bool written =
        memory.WriteHost<uint32_t>(base + kHidGyroscopeIndexOffset, index) &&
        WriteHidSensorVector(memory, base + kHidGyroscopeRawEntryOffset, raw) &&
        WriteHidSensorVector(memory, address, entry);
    if (index == 0U) {
        uint64_t previousResetTick = 0;
        written = written &&
                  memory.Read64(base + kHidGyroscopeIndexResetTicksOffset,
                                &previousResetTick, nullptr) &&
                  memory.WriteHost<uint64_t>(
                      base + kHidGyroscopeIndexResetTicksPreviousOffset,
                      previousResetTick) &&
                  memory.WriteHost<uint64_t>(
                      base + kHidGyroscopeIndexResetTicksOffset, sampleTick);
    }
    if (!written) {
        return false;
    }
    mNextHidGyroscopeIndex = (index + 1U) % 32U;
    ++mHidRuntimeProfile.GyroscopeSamplesWritten;
    mHidRuntimeProfile.LastGyroscope = entry;
    mHidRuntimeProfile.NextGyroscopeIndex = mNextHidGyroscopeIndex;
    return true;
}

bool NativeA32CtrHostServices::WriteIrRstSample(
    NativeA32Memory& memory,
    const ThreeDsRecomp::Input::ExtraHidState& extraState,
    uint64_t sampleTick) {
    if (!mIrRstSharedMemory || !mIrRstSharedMemory->MappedAddress.has_value()) {
        return false;
    }
    const uint32_t base = *mIrRstSharedMemory->MappedAddress;
    const uint32_t index = mNextIrRstIndex;
    const uint32_t previousIndex = (index + 7U) % 8U;
    const uint32_t entry =
        base + kIrRstEntriesOffset + index * kIrRstEntrySize;
    const uint32_t previousEntry =
        base + kIrRstEntriesOffset + previousIndex * kIrRstEntrySize;
    uint32_t previousButtons = 0;
    if (!memory.Read32(previousEntry, &previousButtons)) {
        return false;
    }
    uint32_t buttons =
        extraState.Buttons & ThreeDsRecomp::Input::kExtraHidButtonMask;
    if (!mIrRstRawCStick) {
        buttons = ApplyCStickDirections(buttons, extraState.CStickX,
                                        extraState.CStickY,
                                        mCStickDirectionState, sampleTick);
    }
    const uint32_t changed = buttons ^ previousButtons;
    const uint32_t additions = changed & buttons;
    const uint32_t removals = changed & previousButtons;

    bool written =
        memory.WriteHost<uint32_t>(base + kIrRstIndexOffset, index) &&
        memory.WriteHost<uint32_t>(entry, buttons) &&
        memory.WriteHost<uint32_t>(entry + 4U, additions) &&
        memory.WriteHost<uint32_t>(entry + 8U, removals) &&
        memory.WriteHost<uint16_t>(
            entry + 12U, static_cast<uint16_t>(extraState.CStickX)) &&
        memory.WriteHost<uint16_t>(
            entry + 14U, static_cast<uint16_t>(extraState.CStickY));
    if (index == 0U) {
        uint64_t previousResetTick = 0;
        const uint64_t resetTick = std::max<uint64_t>(sampleTick, 1ULL);
        written = written &&
                  memory.Read64(base + kIrRstIndexResetTicksOffset,
                                &previousResetTick, nullptr) &&
                  memory.WriteHost<uint64_t>(
                      base + kIrRstIndexResetTicksPreviousOffset,
                      previousResetTick) &&
                  memory.WriteHost<uint64_t>(
                      base + kIrRstIndexResetTicksOffset, resetTick);
    }
    if (!written) {
        return false;
    }

    mNextIrRstIndex = (index + 1U) % 8U;
    ++mHidRuntimeProfile.IrRstSamplesWritten;
    mHidRuntimeProfile.LastIrRstButtons = buttons;
    mHidRuntimeProfile.LastCStickX = extraState.CStickX;
    mHidRuntimeProfile.LastCStickY = extraState.CStickY;
    mHidRuntimeProfile.NextIrRstIndex = mNextIrRstIndex;
    return true;
}

NativeA32CtrHidUpdateResult NativeA32CtrHostServices::AdvanceHidToCurrentTick(
    NativeA32Memory& memory, const NativeA32HidState& state,
    const ThreeDsRecomp::Input::ExtraHidState& extraState,
    std::span<const uint32_t> subFrameButtonHistory) {
    mHidRuntimeProfile.SharedMemoryMapped =
        mHidSharedMemory && mHidSharedMemory->MappedAddress.has_value();
    const bool hidReady = mHidRuntimeProfile.SharedMemoryMapped &&
                          mHidEvents[0] && mHidEvents[1];
    const bool irRstReady = mIrRstEnabled && mIrRstSharedMemory &&
                            mIrRstSharedMemory->MappedAddress.has_value() &&
                            mIrRstEvent;
    const bool irUserReady = mIrUserConnected && mIrUserPollingEnabled &&
                             mIrUserSharedMemory &&
                             mIrUserSharedMemory->MappedAddress.has_value() &&
                             mIrUserReceiveEvent && mIrUserRecvMaxPackets > 0U;
    if (!hidReady && !irRstReady && !irUserReady) {
        if (!irRstReady) {
            mIrRstScheduleInitialized = false;
        }
        if (!irUserReady) {
            mIrUserScheduleInitialized = false;
        }
        return {};
    }

    NativeA32CtrHidUpdateResult result;
    result.Status = NativeA32CtrHidUpdateStatus::Idle;
    if (hidReady) {
        if (!mHidScheduleInitialized) {
            mNextHidPadTick = mSystemTicks;
            mHidScheduleInitialized = true;
        }
        uint32_t pendingPadSamples = 0U;
        uint32_t repressMask = 0U;
        if (!subFrameButtonHistory.empty()) {
            for (uint64_t tick = mNextHidPadTick; tick <= mSystemTicks;) {
                ++pendingPadSamples;
                if (tick >
                    std::numeric_limits<uint64_t>::max() - HidPadUpdateTicks) {
                    break;
                }
                tick += HidPadUpdateTicks;
            }
            if (pendingPadSamples >= 2U) {
                uint32_t subFrameLowMask = 0U;
                for (const uint32_t sampleButtons : subFrameButtonHistory) {
                    subFrameLowMask |= ~sampleButtons;
                }
                repressMask = mHidRuntimeProfile.LastButtons & state.Buttons &
                              ThreeDsRecomp::Input::kStandardHidButtonMask &
                              subFrameLowMask;
            }
        }
        uint32_t sampleIndex = 0U;
        uint32_t prevSubButtons = mHidRuntimeProfile.LastButtons;
        while (mNextHidPadTick <= mSystemTicks) {
            const NativeA32HidState* samplePtr = &state;
            NativeA32HidState subSampleState;
            if (!subFrameButtonHistory.empty() && pendingPadSamples > 1U &&
                sampleIndex + 1U < pendingPadSamples) {
                const size_t historySize = subFrameButtonHistory.size();
                uint32_t chosenButtons = subFrameButtonHistory[0];
                if (historySize == pendingPadSamples) {
                    chosenButtons = subFrameButtonHistory[sampleIndex];
                } else if (historySize > 1U) {
                    // Distribute chronological 200 Hz samples across earlier ring
                    // entries while preserving any transition inside a bucket.
                    const size_t denom = static_cast<size_t>(pendingPadSamples - 1U);
                    const size_t startIdx =
                        (static_cast<size_t>(sampleIndex) * (historySize - 1U)) / denom;
                    const size_t endIdx = std::min(
                        historySize - 1U,
                        (static_cast<size_t>(sampleIndex + 1U) * (historySize - 1U)) / denom);
                    chosenButtons = subFrameButtonHistory[startIdx];
                    if (endIdx > startIdx) {
                        for (size_t h = startIdx; h <= endIdx; ++h) {
                            if (subFrameButtonHistory[h] != prevSubButtons) {
                                chosenButtons = subFrameButtonHistory[h];
                                break;
                            }
                        }
                    }
                }
                // For any rapid 1 -> 0 -> 1 re-press across >= 2 ring samples,
                // keep the re-pressed bits cleared in earlier entries (sample 0
                // emits the release edge) so the final entry cleanly delivers
                // the 0 -> 1 rising edge in additions and current state.
                if (repressMask != 0U) {
                    chosenButtons &= ~repressMask;
                }
                prevSubButtons = chosenButtons;
                subSampleState = state;
                subSampleState.Buttons = chosenButtons;
                samplePtr = &subSampleState;
            }
            if (!WriteHidSample(memory, *samplePtr, mNextHidPadTick)) {
                result.Status = NativeA32CtrHidUpdateStatus::Failed;
                return result;
            }
            ++sampleIndex;
            ++result.SamplesWritten;
            if (mNextHidPadTick >
                std::numeric_limits<uint64_t>::max() - HidPadUpdateTicks) {
                mNextHidPadTick = std::numeric_limits<uint64_t>::max();
                break;
            }
            mNextHidPadTick += HidPadUpdateTicks;
        }
        if (HidAccelerometerEnabled()) {
            if (!mHidAccelerometerScheduleInitialized) {
                mNextHidAccelerometerTick = mSystemTicks;
                mHidAccelerometerScheduleInitialized = true;
            }
            while (mNextHidAccelerometerTick <= mSystemTicks) {
                if (!WriteHidAccelerometerSample(memory, state,
                                                 mNextHidAccelerometerTick)) {
                    result.Status = NativeA32CtrHidUpdateStatus::Failed;
                    return result;
                }
                ++result.AccelerometerSamplesWritten;
                if (mNextHidAccelerometerTick >
                    std::numeric_limits<uint64_t>::max() -
                        HidAccelerometerUpdateTicks) {
                    mNextHidAccelerometerTick =
                        std::numeric_limits<uint64_t>::max();
                    break;
                }
                mNextHidAccelerometerTick += HidAccelerometerUpdateTicks;
            }
        } else {
            mHidAccelerometerScheduleInitialized = false;
        }
        if (HidGyroscopeEnabled()) {
            if (!mHidGyroscopeScheduleInitialized) {
                mNextHidGyroscopeTick = mSystemTicks;
                mHidGyroscopeScheduleInitialized = true;
            }
            while (mNextHidGyroscopeTick <= mSystemTicks) {
                if (!WriteHidGyroscopeSample(memory, state,
                                             mNextHidGyroscopeTick)) {
                    result.Status = NativeA32CtrHidUpdateStatus::Failed;
                    return result;
                }
                ++result.GyroscopeSamplesWritten;
                if (mNextHidGyroscopeTick >
                    std::numeric_limits<uint64_t>::max() -
                        HidGyroscopeUpdateTicks) {
                    mNextHidGyroscopeTick =
                        std::numeric_limits<uint64_t>::max();
                    break;
                }
                mNextHidGyroscopeTick += HidGyroscopeUpdateTicks;
            }
        } else {
            mHidGyroscopeScheduleInitialized = false;
        }
    }
    if (irRstReady) {
        const uint64_t irRstUpdateTicks = std::max<uint64_t>(
            1ULL, (kCtrArm11TicksPerSecond *
                   static_cast<uint64_t>(mIrRstUpdatePeriodMs)) /
                      1000ULL);
        if (!mIrRstScheduleInitialized) {
            mNextIrRstTick = mSystemTicks;
            mIrRstScheduleInitialized = true;
        }
        while (mNextIrRstTick <= mSystemTicks) {
            if (!WriteIrRstSample(memory, extraState, mNextIrRstTick)) {
                result.Status = NativeA32CtrHidUpdateStatus::Failed;
                return result;
            }
            ++result.IrRstSamplesWritten;
            if (mNextIrRstTick >
                std::numeric_limits<uint64_t>::max() - irRstUpdateTicks) {
                mNextIrRstTick = std::numeric_limits<uint64_t>::max();
                break;
            }
            mNextIrRstTick += irRstUpdateTicks;
        }
    } else {
        mIrRstScheduleInitialized = false;
    }
    if (irUserReady) {
        const uint64_t irUserUpdateTicks = std::max<uint64_t>(
            1ULL, (kCtrArm11TicksPerSecond *
                   static_cast<uint64_t>(mIrUserPollPeriodMs)) /
                      1000ULL);
        if (!mIrUserScheduleInitialized) {
            mNextIrUserTick = mSystemTicks;
            mIrUserScheduleInitialized = true;
        }
        if (mNextIrUserTick <= mSystemTicks) {
            if (WriteIrUserExtraHidSample(memory, extraState)) {
                ++result.IrUserSamplesWritten;
            }
            const uint64_t steps =
                1ULL + ((mSystemTicks - mNextIrUserTick) / irUserUpdateTicks);
            if (mNextIrUserTick >
                std::numeric_limits<uint64_t>::max() - steps * irUserUpdateTicks) {
                mNextIrUserTick = std::numeric_limits<uint64_t>::max();
            } else {
                mNextIrUserTick += steps * irUserUpdateTicks;
            }
        }
    } else {
        mIrUserScheduleInitialized = false;
    }
    const bool padUpdated = result.SamplesWritten != 0U;
    const bool accelerometerUpdated = result.AccelerometerSamplesWritten != 0U;
    const bool gyroscopeUpdated = result.GyroscopeSamplesWritten != 0U;
    const bool irRstUpdated = result.IrRstSamplesWritten != 0U;
    const bool irUserUpdated = result.IrUserSamplesWritten != 0U;
    if (!padUpdated && !accelerometerUpdated && !gyroscopeUpdated &&
        !irRstUpdated && !irUserUpdated) {
        return result;
    }
    if (padUpdated) {
        mHidEvents[0]->AvailableCount = 1;
        mHidEvents[1]->AvailableCount = 1;
    }
    if (accelerometerUpdated && mHidEvents[2]) {
        mHidEvents[2]->AvailableCount = 1;
    }
    if (gyroscopeUpdated && mHidEvents[3]) {
        mHidEvents[3]->AvailableCount = 1;
    }
    if (irRstUpdated && mIrRstEvent) {
        mIrRstEvent->AvailableCount = 1;
    }
    WakeSynchronizationWaiters();
    ++mHidRuntimeProfile.EventBatchesSignaled;
    result.Status = NativeA32CtrHidUpdateStatus::Updated;
    result.EventsSignaled = true;
    return result;
}

} // namespace Sm3dlNativeGame
