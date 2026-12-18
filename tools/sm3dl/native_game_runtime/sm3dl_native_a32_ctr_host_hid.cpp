// CTR host services: hid:USER, ir:rst, and HID/ExtraPad shared-memory samples.
#include "sm3dl_native_a32_ctr_host_internal.h"

namespace Sm3dlNativeGame {

// SendSyncRequest on a client session of hid:USER.
NativeA32HostResult NativeA32CtrHostServices::HandleHidRequest(
    sm3dl::recomp::a32::GuestState& state, NativeA32Memory& memory,
    NativeA32HostContext& context, const std::optional<std::string>& sessionType,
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
        state.CirclePadX, state.CirclePadY);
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
                                        extraState.CStickY);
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
    if (!hidReady && !irRstReady) {
        if (!irRstReady) {
            mIrRstScheduleInitialized = false;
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
    const bool padUpdated = result.SamplesWritten != 0U;
    const bool accelerometerUpdated = result.AccelerometerSamplesWritten != 0U;
    const bool gyroscopeUpdated = result.GyroscopeSamplesWritten != 0U;
    const bool irRstUpdated = result.IrRstSamplesWritten != 0U;
    if (!padUpdated && !accelerometerUpdated && !gyroscopeUpdated &&
        !irRstUpdated) {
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
