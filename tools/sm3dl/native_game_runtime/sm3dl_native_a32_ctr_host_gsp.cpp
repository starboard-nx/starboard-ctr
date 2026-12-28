// CTR host services: the gsp::Gpu session.
#include "sm3dl_native_a32_ctr_host_internal.h"
#if !defined(SM3DL_CTR_HOST_SERVICE_PICA_ONLY)
#include "sm3dl_native_pica_gx_worker.h"
#endif

#include <algorithm>
#include <array>
#include <limits>
#include <span>
#include <stdexcept>

namespace Sm3dlNativeGame {

// The part of a GX request that follows the frontend: called at once for a
// request handled inside the guest's call, and by DeliverFinishedPicaJobs for
// one the GX worker has run.
bool NativeA32CtrHostServices::ExecuteGspMemoryFillPacket(
    NativeA32Memory& memory, const Sm3dlGspCommandPacket& packet,
    std::string* picaError) {
    const std::array<Sm3dlPicaMemoryFill, 2> fills{{
        {packet.Parameters[0], packet.Parameters[2], packet.Parameters[1],
         static_cast<uint16_t>(packet.Parameters[6])},
        {packet.Parameters[3], packet.Parameters[5], packet.Parameters[4],
         static_cast<uint16_t>(packet.Parameters[6] >> 16U)},
    }};
    for (const auto& fill : fills) {
        if (fill.StartAddress == 0U || (fill.Control & 1U) == 0U) {
            continue;
        }
        if (!ExecuteSm3dlPicaMemoryFill(fill, memory, picaError)) {
            return false;
        }
    }
    return true;
}

bool NativeA32CtrHostServices::FinishGspCommandPacket(
    NativeA32Memory& memory, const Sm3dlGspCommandPacket& packet,
    const NativeA32CtrPicaSubmissionResult& submissionResult,
    const std::vector<uint8_t>* interrupts, std::string* picaErrorOut,
    bool cpuFillDone, std::span<const uint8_t> inlineInterrupts,
    bool allowRawCopyDrain) {
    std::string localError;
    std::string& picaError = picaErrorOut != nullptr ? *picaErrorOut : localError;
    bool submitted = true;
    if (submitted &&
        (packet.Control & 0xFFU) ==
            static_cast<uint32_t>(
                Sm3dlGspCommandId::MemoryFill)) {
        Sm3dlPicaMemoryFillCommand fillCommand;
        fillCommand.Fills[0] = {
            packet.Parameters[0], packet.Parameters[2],
            packet.Parameters[1],
            static_cast<uint16_t>(packet.Parameters[6])};
        fillCommand.Fills[1] = {
            packet.Parameters[3], packet.Parameters[5],
            packet.Parameters[4],
            static_cast<uint16_t>(packet.Parameters[6] >>
                                  16U)};
        const bool hasBothBuffers =
            fillCommand.Fills[0].StartAddress != 0U &&
            fillCommand.Fills[1].StartAddress != 0U;
        for (size_t fillIndex = 0;
             fillIndex < fillCommand.Fills.size() &&
             submitted;
             ++fillIndex) {
            const auto& fill = fillCommand.Fills[fillIndex];
            if (fill.StartAddress == 0U ||
                (fill.Control & 1U) == 0U) {
                continue;
            }
            submitted = cpuFillDone ||
                        ExecuteSm3dlPicaMemoryFill(fill, memory, &picaError);
            if (!submitted ||
                submissionResult.MemoryFillDeferredToGpu) {
                continue;
            }
            if (fillIndex == 0U && !hasBothBuffers) {
                submitted = QueueGspInterrupt(
                    memory,
                    static_cast<uint8_t>(
                        Sm3dlPicaInterruptId::Psc0));
            } else if (fillIndex == 1U) {
                submitted = QueueGspInterrupt(
                    memory,
                    static_cast<uint8_t>(
                        hasBothBuffers
                            ? Sm3dlPicaInterruptId::Psc0
                            : Sm3dlPicaInterruptId::Psc1));
            }
        }
    }
    if (submitted &&
        (packet.Control & 0xFFU) ==
            static_cast<uint32_t>(
                Sm3dlGspCommandId::RequestDma)) {
        const uint32_t source = packet.Parameters[0];
        const uint32_t destination = packet.Parameters[1];
        const uint32_t size = packet.Parameters[2];
        if (size == 0U) {
            submitted = true;
        } else if (!memory.IsMapped(source, size) ||
                   !memory.IsWritable(destination, size)) {
            submitted = false;
        } else {
            const bool disjointFcramVram =
                (source < 0x1F000000U &&
                 static_cast<uint64_t>(source) + size <= 0x1F000000ULL &&
                 destination >= 0x1F000000U) ||
                (destination < 0x1F000000U &&
                 static_cast<uint64_t>(destination) + size <= 0x1F000000ULL &&
                 source >= 0x1F000000U);
            const auto directSrc =
                disjointFcramVram ? memory.SynchronousReadView(source, size)
                                  : std::span<const uint8_t>{};
            if (directSrc.size() == size) {
                submitted = memory.WriteBytes(destination, directSrc);
            } else if (size <= 4096U) {
                std::array<uint8_t, 4096U> stackBytes;
                const std::span<uint8_t> dmaBytes(stackBytes.data(), size);
                submitted =
                    memory.ReadBytes(source, dmaBytes) &&
                    memory.WriteBytes(destination, dmaBytes);
            } else {
                mGspDmaScratch.resize(size);
                submitted =
                    memory.ReadBytes(source, mGspDmaScratch) &&
                    memory.WriteBytes(destination, mGspDmaScratch);
                if (mGspDmaScratch.capacity() > 262144U) {
                    std::vector<uint8_t>().swap(mGspDmaScratch);
                }
            }
        }
        if (submitted) {
            submitted = QueueGspInterrupt(
                memory, static_cast<uint8_t>(
                            Sm3dlPicaInterruptId::Dma));
        } else {
            picaError = "GSP DMA range is not mapped";
        }
    }
    if (submitted &&
        ((packet.Control & 0xFFU) == static_cast<uint32_t>(Sm3dlGspCommandId::DisplayTransfer) ||
         (packet.Control & 0xFFU) == static_cast<uint32_t>(Sm3dlGspCommandId::TextureCopy)) &&
        !submissionResult.DisplayTransferDeferredToGpu) {
        if (!submissionResult
                 .DisplayTransferCpuCopySuppressed) {
            if ((packet.Control & 0xFFU) == static_cast<uint32_t>(Sm3dlGspCommandId::TextureCopy)) {
                Sm3dlPicaTextureCopyPlan copy;
                submitted = BuildSm3dlPicaTextureCopyPlan(packet, copy, &picaError) &&
                            ExecuteSm3dlPicaTextureCopy(copy, memory, &picaError);
            } else {
            submitted = ExecuteSm3dlPicaDisplayTransfer(
                {packet.Parameters[0], packet.Parameters[1],
                 packet.Parameters[2], packet.Parameters[3],
                 packet.Parameters[4]},
                memory, &picaError);
            }
        }
        if (submitted) {
            submitted = QueueGspInterrupt(
                memory, static_cast<uint8_t>(
                            Sm3dlPicaInterruptId::Ppf));
        }
    } else if (submitted && allowRawCopyDrain &&
               (((packet.Control & 0xFFU) ==
                     static_cast<uint32_t>(Sm3dlGspCommandId::TextureCopy) &&
                 submissionResult.DisplayTransferDeferredToGpu &&
                 !submissionResult.DisplayTransferCpuCopySuppressed) ||
                ((packet.Control & 0xFFU) ==
                     static_cast<uint32_t>(Sm3dlGspCommandId::DisplayTransfer) &&
                 submissionResult.DisplayTransferDeferredToGpu &&
                 submissionResult.DisplayTransferCpuCopySuppressed)) &&
               mConfig.OnDeferredRawTextureCopy) {
        submitted = mConfig.OnDeferredRawTextureCopy(&picaError);
    }
    if (submitted) {
        if (!inlineInterrupts.empty()) {
            for (const uint8_t interrupt : inlineInterrupts) {
                if (!submitted) {
                    break;
                }
                submitted = QueueGspInterrupt(memory, interrupt);
            }
            if (submitted && interrupts != nullptr) {
                for (const uint8_t interrupt : *interrupts) {
                    if (!submitted) {
                        break;
                    }
                    submitted = QueueGspInterrupt(memory, interrupt);
                }
            }
        } else if (interrupts != nullptr) {
            for (const uint8_t interrupt : *interrupts) {
                if (!submitted) {
                    break;
                }
                submitted = QueueGspInterrupt(memory, interrupt);
            }
        } else {
            std::array<uint8_t, 8> localInline{};
            size_t localInlineCount = 0U;
            std::vector<uint8_t> taken;
#if !defined(SM3DL_CTR_HOST_SERVICE_PICA_ONLY)
            if (mConfig.PicaFrontend != nullptr) {
                localInlineCount = mConfig.PicaFrontend->DrainPendingInterrupts(
                    localInline.data(), localInline.size(), &taken);
            } else
#endif
            {
                submitted = TakePicaPendingInterrupts(&taken, &picaError);
            }
            for (size_t i = 0U; i < localInlineCount && submitted; ++i) {
                submitted = QueueGspInterrupt(memory, localInline[i]);
            }
            for (const uint8_t interrupt : taken) {
                if (!submitted) {
                    break;
                }
                submitted = QueueGspInterrupt(memory, interrupt);
            }
        }
    }
    return submitted;
}

size_t NativeA32CtrHostServices::DeliverFinishedPicaJobs(
    NativeA32Memory& memory) {
#if defined(SM3DL_CTR_HOST_SERVICE_PICA_ONLY)
    (void)memory;
    return 0U;
#else
    memory.DrainPendingGpuPageRegistrations();
    if (mConfig.PicaAsync == nullptr || !mConfig.PicaAsync->FinishedPending()) {
        return 0U;
    }
    static thread_local std::vector<NativePicaGxFinishedJob> finishedJobs;
    finishedJobs.clear();
    mConfig.PicaAsync->TakeFinished(finishedJobs);
    size_t delivered = 0U;
    bool sawDeferredRawCopy = false;
    for (const auto& finished : finishedJobs) {
        if (finished.IsHardwareRegisterWrite) {
            if (!finished.Submitted) {
                const std::string message = finished.Error;
                finishedJobs.clear();
                throw std::runtime_error(
                    "GX hardware register write run by the GX worker failed: " +
                    message);
            }
            continue;
        }
        const uint32_t cmdId = finished.Packet.Control & 0xFFU;
        const bool needsCpuRead =
            cmdId == static_cast<uint32_t>(Sm3dlGspCommandId::RequestDma) ||
            ((cmdId == static_cast<uint32_t>(Sm3dlGspCommandId::DisplayTransfer) ||
              cmdId == static_cast<uint32_t>(Sm3dlGspCommandId::TextureCopy)) &&
             !finished.Result.DisplayTransferDeferredToGpu &&
             !finished.Result.DisplayTransferCpuCopySuppressed);
        if (sawDeferredRawCopy && needsCpuRead && mConfig.OnDeferredRawTextureCopy) {
            std::string drainError;
            if (!mConfig.OnDeferredRawTextureCopy(&drainError)) {
                finishedJobs.clear();
                throw std::runtime_error(
                    "GX deferred raw copy drain failed before CPU read: " + drainError);
            }
            sawDeferredRawCopy = false;
        }
        std::string picaError;
        if (!finished.Submitted ||
            !FinishGspCommandPacket(
                memory, finished.Packet, finished.Result,
                &finished.Interrupts, &picaError, finished.CpuFillDone,
                std::span<const uint8_t>(finished.InlineInterrupts.data(),
                                         finished.InlineInterruptCount),
                /*allowRawCopyDrain=*/false)) {
            const std::string message =
                !finished.Submitted && !finished.Error.empty()
                    ? finished.Error
                    : picaError;
            const uint32_t failedId = finished.Packet.Control & 0xFFU;
            finishedJobs.clear();
            throw std::runtime_error(
                "GX request " + std::to_string(failedId) +
                " run by the GX worker failed: " + message);
        }
        const bool isDeferredRawCopy =
            (cmdId == static_cast<uint32_t>(Sm3dlGspCommandId::TextureCopy) &&
             finished.Result.DisplayTransferDeferredToGpu &&
             !finished.Result.DisplayTransferCpuCopySuppressed) ||
            (cmdId == static_cast<uint32_t>(Sm3dlGspCommandId::DisplayTransfer) &&
             finished.Result.DisplayTransferDeferredToGpu &&
             finished.Result.DisplayTransferCpuCopySuppressed);
        if (isDeferredRawCopy) {
            sawDeferredRawCopy = true;
        }
        ++delivered;
    }
    if (sawDeferredRawCopy && mConfig.OnDeferredRawTextureCopy) {
        std::string drainError;
        if (!mConfig.OnDeferredRawTextureCopy(&drainError)) {
            finishedJobs.clear();
            throw std::runtime_error(
                "GX deferred raw copy drain failed after batch delivery: " + drainError);
        }
    }
    finishedJobs.clear();
    return delivered;
#endif
}

bool NativeA32CtrHostServices::IsPicaAsyncBusy() const noexcept {
#if defined(SM3DL_CTR_HOST_SERVICE_PICA_ONLY)
    return false;
#else
    return mConfig.PicaAsync != nullptr && mConfig.PicaAsync->Busy();
#endif
}

bool NativeA32CtrHostServices::HasFinishedPicaAsyncJobs() const noexcept {
#if defined(SM3DL_CTR_HOST_SERVICE_PICA_ONLY)
    return false;
#else
    return mConfig.PicaAsync != nullptr && mConfig.PicaAsync->FinishedPending();
#endif
}

size_t NativeA32CtrHostServices::SynchronizePicaAsync(NativeA32Memory& memory) {
#if defined(SM3DL_CTR_HOST_SERVICE_PICA_ONLY)
    (void)memory;
    return 0U;
#else
    if (mConfig.PicaAsync == nullptr) {
        return 0U;
    }
    mConfig.PicaAsync->WaitIdle();
    return DeliverFinishedPicaJobs(memory);
#endif
}

// SendSyncRequest on a client session of gsp::Gpu.
NativeA32HostResult NativeA32CtrHostServices::HandleGspRequest(
    sm3dl::recomp::a32::GuestState& state, NativeA32Memory& memory,
    NativeA32HostContext& context,
    uint32_t commandBuffer, NativeA32CtrSvcEvent event) {
    const auto* session = LookupHandle(state.r[0]);
    if (event.Detail == kGspFlushDataCacheRequest ||
        event.Detail == kGspInvalidateDataCacheRequest ||
        event.Detail == kGspStoreDataCacheRequest) {
        uint32_t address = 0;
        uint32_t size = 0;
        uint32_t descriptor = 0;
        uint32_t processHandle = 0;
        if (memory.Read32(commandBuffer + 4U, &address) &&
            memory.Read32(commandBuffer + 8U, &size) &&
            memory.Read32(commandBuffer + 12U, &descriptor) &&
            memory.Read32(commandBuffer + 16U, &processHandle) &&
            descriptor == kCopyHandleDescriptor &&
            processHandle == kCurrentProcessHandle &&
            (size == 0U || memory.IsMapped(address, size)) &&
            memory.Write32(commandBuffer,
                           event.Detail == kGspFlushDataCacheRequest ? kGspFlushDataCacheResponse
                           : event.Detail == kGspStoreDataCacheRequest ? kGspStoreDataCacheResponse
                                                                       : kGspInvalidateDataCacheResponse) &&
            memory.Write32(commandBuffer + 4U, kResultSuccess)) {
            state.r[0] = kResultSuccess;
            event.Name += event.Detail == kGspFlushDataCacheRequest ? ":FlushDataCache"
                          : event.Detail == kGspStoreDataCacheRequest ? ":StoreDataCache"
                                                                      : ":InvalidateDataCache";
            if (mConfig.DetailedSvcDiagnostics) {
                std::ostringstream cacheRange;
                cacheRange << ":address=0x" << std::hex << address
                           << ":size=0x" << size;
                event.Name += cacheRange.str();
            }
            event.Detail = size;
            event.Handled = true;
            mSvcEvents.push_back(std::move(event));
            return {NativeA32HostAction::Resume};
        }
    }
    if (event.Detail == kGspSetInternalPrioritiesRequest) {
        uint32_t priority = 0;
        uint32_t priorityWithRights = 0;
        if (memory.Read32(commandBuffer + 4U, &priority) &&
            memory.Read32(commandBuffer + 8U, &priorityWithRights) &&
            memory.Write32(commandBuffer,
                           kGspSetInternalPrioritiesResponse) &&
            memory.Write32(commandBuffer + 4U, kResultSuccess)) {
            mGspPriority = priority;
            mGspPriorityWithRights = priorityWithRights;
            state.r[0] = kResultSuccess;
            event.Name += ":SetInternalPriorities:normal=" +
                          std::to_string(priority) + ":rights=" +
                          std::to_string(priorityWithRights);
            event.Detail = priority;
            event.Handled = true;
            mSvcEvents.push_back(std::move(event));
            return {NativeA32HostAction::Resume};
        }
    }
    if (event.Detail == kGspSetBufferSwapRequest) {
        std::array<uint32_t, 8> words{};
        bool readable = true;
        for (size_t word = 0; word < words.size(); ++word) {
            readable =
                readable &&
                memory.Read32(commandBuffer + 4U +
                                  static_cast<uint32_t>(word * 4U),
                              &words[word]);
        }
        // Azahar (as the hardware) ignores a screen other than 0 and 1 and
        // still returns success.
        if (readable &&
            (words[0] >= 2U ||
             SetGspFramebuffer(words[0], words[1], words[2], words[3],
                               words[4], words[5], words[6])) &&
            memory.Write32(commandBuffer, kGspSetBufferSwapResponse) &&
            memory.Write32(commandBuffer + 4U, kResultSuccess)) {
            state.r[0] = kResultSuccess;
            if (mConfig.FrameBoundary != nullptr && words[0] < 2U) {
                mConfig.FrameBoundary->ObserveFramebufferCommit(
                    words[0], FrameBoundaryCommitKind::SetBufferSwap);
            }
            event.Name +=
                ":SetBufferSwap:screen=" + std::to_string(words[0]) +
                ":shown=" + std::to_string(words[6]);
            event.Detail = words[2];
            event.Handled = true;
            mSvcEvents.push_back(std::move(event));
            return {NativeA32HostAction::Resume};
        }
    }
    if (event.Detail == kGspSetLcdForceBlackRequest) {
        uint32_t forceBlack = 0;
        std::string picaError;
        const bool readable =
            memory.Read32(commandBuffer + 4U, &forceBlack);
        const bool notified =
            readable && (
#if !defined(SM3DL_CTR_HOST_SERVICE_PICA_ONLY)
                            mConfig.PicaFrontend != nullptr ||
#endif
                            mConfig.PicaBridge == nullptr ||
                            mConfig.PicaBridge->SetLcdForceBlack(
                                forceBlack != 0U, &picaError));
        if (notified &&
            memory.Write32(commandBuffer,
                           kGspSetLcdForceBlackResponse) &&
            memory.Write32(commandBuffer + 4U, kResultSuccess)) {
            mLcdForceBlack = forceBlack != 0U;
            state.r[0] = kResultSuccess;
            event.Name += mLcdForceBlack ? ":SetLcdForceBlack:on"
                                         : ":SetLcdForceBlack:off";
            event.Detail = forceBlack;
            event.Handled = true;
            mSvcEvents.push_back(std::move(event));
            return {NativeA32HostAction::Resume};
        }
        if (!picaError.empty()) {
            event.Name += ":SetLcdForceBlack:" + picaError;
        }
    }
    if (event.Detail == kGspTriggerCommandQueueRequest &&
        HasPicaBackend() && mGspSharedMemory &&
        mGspSharedMemory->MappedAddress.has_value()) {
        RuntimeProfileScope triggerProfile(
            mConfig.ProfileRuntime,
            mRuntimeProfile.TriggerCommandQueueNanoseconds);
        if (mConfig.ProfileRuntime) {
            ++mRuntimeProfile.TriggerCommandQueueCalls;
        }
        const uint32_t queueAddress =
            *mGspSharedMemory->MappedAddress + 0x800U;
        uint32_t queueHeader = 0;
        if (memory.Read32(queueAddress, &queueHeader)) {
            const uint32_t initialQueueHeader = queueHeader;
            uint32_t index = queueHeader & 0xFFU;
            uint32_t commandCount = (queueHeader >> 8U) & 0xFFU;
            uint32_t status = (queueHeader >> 16U) & 0xFFU;
            const uint32_t shouldStop = queueHeader >> 24U;
            bool submitted = index < 15U && commandCount <= 15U;
            uint32_t processed = 0;
            std::optional<std::ostringstream> commandDetail;
            if (mConfig.DetailedSvcDiagnostics) {
                commandDetail.emplace();
                *commandDetail << ":queue_before=0x" << std::hex
                               << std::setw(8) << std::setfill('0')
                               << initialQueueHeader;
            }
#if !defined(SM3DL_CTR_HOST_SERVICE_PICA_ONLY)
            thread_local std::vector<NativePicaGxJob> pendingGxBatch;
            pendingGxBatch.clear();
            bool sawTextureCopyInBurst = false;
            const auto flushGxBatch = [&] {
                if (!pendingGxBatch.empty() && mConfig.PicaAsync != nullptr) {
                    memory.DrainPendingGpuPageRegistrations();
                    mConfig.PicaAsync->SubmitBatch(pendingGxBatch);
                    pendingGxBatch.clear();
                }
            };
            if (submitted && commandCount != 0U && status == 0U &&
                shouldStop == 0U && mConfig.PicaAsync != nullptr &&
                !mConfig.PicaAsync->Busy()) {
                DeliverFinishedPicaJobs(memory);
            }
#endif
            while (submitted && commandCount != 0U && status == 0U &&
                   shouldStop == 0U) {
                const uint32_t commandAddress =
                    queueAddress + 0x20U + index * 0x20U;
                std::array<uint32_t, 8> words{};
                submitted = submitted &&
                            memory.ReadBytes(
                                commandAddress,
                                std::span<uint8_t>(
                                    reinterpret_cast<uint8_t*>(words.data()),
                                    sizeof(words)));
                Sm3dlGspCommandPacket packet{};
                packet.Control = words[0];
                std::copy_n(words.begin() + 1, packet.Parameters.size(),
                            packet.Parameters.begin());
                if (mConfig.ProfileRuntime) {
                    ++mRuntimeProfile.CommandPackets;
                }
                if (commandDetail.has_value()) {
                    *commandDetail
                        << ":command=" << std::dec << processed
                        << ",control=0x" << std::hex << std::setw(8)
                        << packet.Control << ",id=" << std::dec
                        << (packet.Control & 0xFFU) << ",p0=0x"
                        << std::hex << std::setw(8)
                        << packet.Parameters[0] << ",p1=0x"
                        << std::setw(8) << packet.Parameters[1]
                        << ",p2=0x" << std::setw(8)
                        << packet.Parameters[2] << ",p3=0x"
                        << std::setw(8) << packet.Parameters[3]
                        << ",p4=0x" << std::setw(8)
                        << packet.Parameters[4] << ",p5=0x"
                        << std::setw(8) << packet.Parameters[5]
                        << ",p6=0x" << std::setw(8)
                        << packet.Parameters[6];
                }
                const uint32_t commandId = packet.Control & 0xFFU;
                std::vector<uint32_t> commandList;
#if !defined(SM3DL_CTR_HOST_SERVICE_PICA_ONLY)
                std::vector<Sm3dlPicaCommandListCompositionSpan> compositionSpans;
                bool acquiredCompositionSpans = false;
#endif
                size_t commandListWords = 0U;
                bool commandListFromSyncScratch = false;
                if (commandId ==
                    static_cast<uint32_t>(
                        Sm3dlGspCommandId::SubmitCommandList)) {
                    const uint32_t listAddress = packet.Parameters[0];
                    const uint32_t listSize = packet.Parameters[1];
                    if ((listSize & 3U) != 0 ||
                        listSize > 0x01000000U) {
                        submitted = false;
                    } else {
                        commandListWords = listSize / 4U;
                        if (commandListWords != 0U) {
#if !defined(SM3DL_CTR_HOST_SERVICE_PICA_ONLY)
                            if (mConfig.PicaAsync != nullptr &&
                                mConfig.PicaFrontend != nullptr &&
                                mConfig.PicaAsync->Accepts()) {
                                if (mConfig.PicaCompositionProvider != nullptr) {
                                    mConfig.PicaAsync->AcquireJobBuffers(
                                        commandList, &compositionSpans);
                                    acquiredCompositionSpans = true;
                                } else {
                                    mConfig.PicaAsync->AcquireCommandListBuffer(
                                        commandList);
                                }
                            } else
#endif
                            {
                                commandList.swap(mGspSyncCommandListScratch);
                                commandListFromSyncScratch = true;
                            }
                            if (commandList.size() < commandListWords) {
                                commandList.resize(commandListWords);
                            }
                            const auto readStart =
                                mConfig.ProfileRuntime
                                    ? RuntimeProfileClock::now()
                                    : RuntimeProfileClock::time_point{};
                            submitted = submitted &&
                                        memory.ReadBytes(
                                            listAddress,
                                            std::span<uint8_t>(
                                                reinterpret_cast<uint8_t*>(
                                                    commandList.data()),
                                                commandListWords *
                                                    sizeof(uint32_t)));
                            if (mConfig.ProfileRuntime) {
                                mRuntimeProfile.CommandListBytes +=
                                    submitted ? listSize : 0U;
                                mRuntimeProfile
                                    .CommandListReadNanoseconds +=
                                    RuntimeProfileElapsedNanoseconds(
                                        readStart);
                            }
                        }
                    }
                }
#if !defined(__SWITCH__)
                // SM3DL_GX_CALLERS="START:COUNT" (desktop): for COUNT GX
                // requests from the START-th display transfer on, the
                // request, the guest's return address and the code addresses
                // on its stack that follow a call instruction: who in the
                // game issues a pass (the right-eye pass, backlog B24).
                {
                    static const auto window = [] {
                        std::pair<unsigned long, unsigned long> parsed{0UL, 0UL};
                        if (const char* text = std::getenv("SM3DL_GX_CALLERS")) {
                            std::sscanf(text, "%lu:%lu", &parsed.first, &parsed.second);
                        }
                        return parsed;
                    }();
                    static unsigned long transfers = 0;
                    static unsigned long printed = 0;
                    const uint32_t id = packet.Control & 0xFFU;
                    if (window.second != 0UL) {
                        if (id == static_cast<uint32_t>(Sm3dlGspCommandId::DisplayTransfer)) ++transfers;
                        if (transfers >= window.first && printed < window.second) {
                            ++printed;
                            std::fprintf(stderr, "SM3DL_GX_CALLER id=%u p0=0x%08X p1=0x%08X p2=0x%08X lr=0x%08X sp=0x%08X stack:",
                                         id, packet.Parameters[0], packet.Parameters[1], packet.Parameters[2],
                                         static_cast<unsigned>(state.r[14]), static_cast<unsigned>(state.r[13]));
                            unsigned found = 0;
                            for (uint32_t offset = 0; offset < 0x600U && found < 24U; offset += 4U) {
                                uint32_t word = 0;
                                if (!memory.Read32(static_cast<uint32_t>(state.r[13]) + offset, &word)) break;
                                if (word < 0x00100004U || word >= 0x00700000U || (word & 3U) != 0U) continue;
                                uint32_t before = 0;
                                if (!memory.Read32(word - 4U, &before)) continue;
                                const bool call = (before & 0x0F000000U) == 0x0B000000U ||
                                                  (before & 0x0FFFFFF0U) == 0x012FFF30U;
                                if (!call) continue;
                                ++found;
                                std::fprintf(stderr, " %06X", word);
                            }
                            std::fprintf(stderr, "\n");
                        }
                    }
                }
#endif
                std::string picaError;
                NativeA32CtrPicaSubmissionResult submissionResult;
                bool queuedToGxWorker = false;
                // CacheFlush (GSP command 5) is a CPU-side data-cache flush on
                // 3DS with no PICA state change, sink work, or GSP interrupt.
                // Eliding it when diagnostic history and profiling are off
                // avoids waking the GX worker and interrupting guest AOT slices
                // for a no-op.
                const bool elideCacheFlush =
                    submitted &&
                    commandId == static_cast<uint32_t>(Sm3dlGspCommandId::CacheFlush) &&
                    !mConfig.ProfileRuntime &&
                    (mConfig.PicaFrontend == nullptr ||
                     !mConfig.PicaFrontend->DiagnosticHistoryEnabled());
                if (elideCacheFlush) {
                    queuedToGxWorker = true;
                }
#if !defined(SM3DL_CTR_HOST_SERVICE_PICA_ONLY)
                if (submitted && !elideCacheFlush && mConfig.PicaAsync != nullptr) {
                    const bool acceptsAsync =
                        mConfig.PicaFrontend != nullptr &&
                        mConfig.PicaAsync->Accepts();
                    bool queueable =
                        commandId == static_cast<uint32_t>(Sm3dlGspCommandId::SubmitCommandList) ||
                        commandId == static_cast<uint32_t>(Sm3dlGspCommandId::MemoryFill) ||
                        commandId == static_cast<uint32_t>(Sm3dlGspCommandId::DisplayTransfer) ||
                        commandId == static_cast<uint32_t>(Sm3dlGspCommandId::CacheFlush);
                    bool rawCopyObserved = false;
                    if (acceptsAsync &&
                        commandId == static_cast<uint32_t>(Sm3dlGspCommandId::TextureCopy) &&
                        !mConfig.HoldPicaAsyncOnTextureCopy &&
                        mConfig.ObserveRawCopyDestination) {
                        Sm3dlPicaTextureCopyPlan copyPlan;
                        if (BuildSm3dlPicaTextureCopyPlan(packet, copyPlan, nullptr) &&
                            !copyPlan.Spans.empty()) {
                            bool allObserved = true;
                            for (const auto& span : copyPlan.Spans) {
                                if (!mConfig.ObserveRawCopyDestination(
                                        span.OutputAddress, span.Size)) {
                                    allObserved = false;
                                    break;
                                }
                            }
                            if (allObserved) {
                                queueable = true;
                                rawCopyObserved = true;
                                sawTextureCopyInBurst = true;
                            }
                        }
                    }
                    if (queueable && acceptsAsync) {
                        NativePicaGxJob job;
                        job.Packet = packet;
                        job.RawCopyObserved = rawCopyObserved;
                        if (mConfig.PicaCompositionDomain != nullptr) {
                            job.CompositionDomain = *mConfig.PicaCompositionDomain;
                        }
                        if (commandId == static_cast<uint32_t>(Sm3dlGspCommandId::DisplayTransfer) &&
                            mConfig.ObserveRawCopyDestination) {
                            const uint32_t flags = packet.Parameters[4];
                            const bool flipVertically = (flags & 1U) != 0U;
                            const bool inputLinear = (flags & 2U) != 0U;
                            const bool cropInputLines = (flags & 4U) != 0U;
                            const bool textureCopy = (flags & 8U) != 0U;
                            const bool dontSwizzle = (flags & 0x20U) != 0U;
                            const uint32_t scaling = (flags >> 24U) & 3U;
                            const uint32_t inputFormat = (flags >> 8U) & 7U;
                            const uint32_t outputFormat = (flags >> 12U) & 7U;
                            const bool tiledToTiled = !inputLinear && dontSwizzle;
                            const bool b2lOrL2b =
                                (!inputLinear && !dontSwizzle) ||
                                (inputLinear && !dontSwizzle && scaling == 0U);
                            bool isLcdTarget = false;
                            if (b2lOrL2b) {
                                const uint32_t dstAddr = packet.Parameters[1];
                                for (const auto& screen : mGspScreens) {
                                    for (const auto& slot : screen.Slots) {
                                        if (!slot.Configured) {
                                            continue;
                                        }
                                        if (dstAddr == slot.AddressLeft ||
                                            dstAddr == slot.AddressRight) {
                                            isLcdTarget = true;
                                            break;
                                        }
                                    }
                                    if (isLcdTarget) {
                                        break;
                                    }
                                }
                            }
                            const bool hasRawCopySource =
                                sawTextureCopyInBurst ||
                                (mConfig.HasRawCopyProducers && mConfig.HasRawCopyProducers());
                            const bool shouldPreObserve =
                                !flipVertically && !cropInputLines && !textureCopy &&
                                scaling <= 2U && inputFormat <= 4U &&
                                inputFormat == outputFormat &&
                                (tiledToTiled || (b2lOrL2b && !isLcdTarget && hasRawCopySource));
                            if (shouldPreObserve) {
                                const uint32_t hShift = scaling != 0U ? 1U : 0U;
                                const uint32_t vShift = scaling == 2U ? 1U : 0U;
                                const uint32_t outW =
                                    (packet.Parameters[3] & 0xFFFFU) >> hShift;
                                const uint32_t outH =
                                    (packet.Parameters[3] >> 16U) >> vShift;
                                const uint64_t bpp =
                                    inputFormat == 0U ? 4U
                                                      : (inputFormat == 1U ? 3U : 2U);
                                const uint64_t outBytes =
                                    uint64_t{outW} * outH * bpp;
                                if (outBytes > 0U && outBytes <= 0x7FFFFFFFULL &&
                                    mConfig.ObserveRawCopyDestination(
                                        packet.Parameters[1],
                                        static_cast<size_t>(outBytes))) {
                                    job.RawCopyObserved = true;
                                }
                            }
                        }
                        if (commandId == static_cast<uint32_t>(Sm3dlGspCommandId::SubmitCommandList) &&
                            mConfig.PicaCompositionProvider != nullptr) {
                            // The provider belongs to the game thread: its
                            // spans for this list travel with the request.
                            if (acquiredCompositionSpans) {
                                job.CompositionSpans = std::move(compositionSpans);
                            } else {
                                mConfig.PicaAsync->AcquireCompositionSpansBuffer(
                                    job.CompositionSpans);
                            }
                            job.HasCompositionSpans = true;
                            submitted =
                                mConfig.PicaCompositionProvider
                                    ->TakeCommandListCompositionSpans(
                                        packet.Parameters[0],
                                        packet.Parameters[1],
                                        job.CompositionSpans, &picaError);
                        }
                        if (submitted &&
                            commandId == static_cast<uint32_t>(Sm3dlGspCommandId::MemoryFill)) {
                            // Written now, in the guest's order
                            // (NativePicaGxJob::CpuFillDone).
                            submitted = ExecuteGspMemoryFillPacket(memory, packet, &picaError);
                            job.CpuFillDone = true;
                        }
                        if (submitted) {
                            job.CommandList = std::move(commandList);
                            job.CommandListWords = commandListWords;
                            pendingGxBatch.push_back(std::move(job));
                        }
                        queuedToGxWorker = true;
                    } else {
                        flushGxBatch();
                        SynchronizePicaAsync(memory);
                        if (mConfig.HoldPicaAsyncOnTextureCopy &&
                            commandId == static_cast<uint32_t>(Sm3dlGspCommandId::TextureCopy)) {
                            // Four seconds of refreshes: longer than a wipe.
                            mConfig.PicaAsync->HoldForRefreshes(240U);
                        }
                    }
                }
                if (submitted && !queuedToGxWorker && mConfig.PicaFrontend != nullptr) {
                    if (mConfig.PicaCompositionDomain != nullptr) {
                        mConfig.PicaFrontend
                            ->SetCommandListCompositionDomain(
                                *mConfig.PicaCompositionDomain);
                    }
                    if (commandId ==
                            static_cast<uint32_t>(
                                Sm3dlGspCommandId::SubmitCommandList) &&
                        mConfig.PicaCompositionProvider != nullptr) {
                        static thread_local std::vector<
                            Sm3dlPicaCommandListCompositionSpan>
                            syncCompositionSpans;
                        syncCompositionSpans.clear();
                        submitted =
                            mConfig.PicaCompositionProvider
                                ->TakeCommandListCompositionSpans(
                                    packet.Parameters[0],
                                    packet.Parameters[1],
                                    syncCompositionSpans, &picaError) &&
                            mConfig.PicaFrontend
                                ->SetNextCommandListCompositionSpans(
                                    packet.Parameters[0],
                                    packet.Parameters[1],
                                    syncCompositionSpans, &picaError);
                        syncCompositionSpans.clear();
                    }
                }
#endif
                if (submitted && !queuedToGxWorker) {
                    CpuPhaseProbe::Scope cpuFrontend(CpuPhaseProbe::Phase::PicaFrontend);
                    const auto submitStart =
                        mConfig.ProfileRuntime
                            ? RuntimeProfileClock::now()
                            : RuntimeProfileClock::time_point{};
                    submitted = SubmitPicaGspCommand(
                        packet,
                        std::span<const uint32_t>(commandList.data(),
                                                  commandListWords),
                        &submissionResult, &picaError);
                    if (mConfig.ProfileRuntime) {
                        const uint64_t elapsed =
                            RuntimeProfileElapsedNanoseconds(submitStart);
                        mRuntimeProfile.PicaFrontendSubmitNanoseconds += elapsed;
                        mRuntimeProfile.FrontendSubmitNanosecondsById
                            [NativeA32CtrRuntimeProfile::GspCommandSlot(commandId)] += elapsed;
                    }
                }
                if (commandListFromSyncScratch &&
                    commandList.capacity() <= 262144U) {
                    mGspSyncCommandListScratch.swap(commandList);
                }
                if (submitted && !queuedToGxWorker) {
                    const auto finishStart =
                        mConfig.ProfileRuntime
                            ? RuntimeProfileClock::now()
                            : RuntimeProfileClock::time_point{};
                    submitted = FinishGspCommandPacket(
                        memory, packet, submissionResult, nullptr,
                        &picaError);
                    if (mConfig.ProfileRuntime) {
                        const size_t slot =
                            NativeA32CtrRuntimeProfile::GspCommandSlot(commandId);
                        ++mRuntimeProfile.CommandPacketsById[slot];
                        mRuntimeProfile.FinishNanosecondsById[slot] +=
                            RuntimeProfileElapsedNanoseconds(finishStart);
                    }
                }
                if (!submitted) {
                    if (!picaError.empty()) {
                        event.Name +=
                            ":TriggerCmdReqQueue:" + picaError;
                    }
                    break;
                }
                --commandCount;
                index = (index + 1U) % 15U;
                ++processed;
                if (((packet.Control >> 16U) & 0xFFU) != 0U) {
                    status = 1U;
                }
            }
#if !defined(SM3DL_CTR_HOST_SERVICE_PICA_ONLY)
            flushGxBatch();
#endif
            queueHeader = index | (commandCount << 8U) |
                          (status << 16U) | (shouldStop << 24U);
            if (commandDetail.has_value()) {
                *commandDetail << ":queue_after=0x" << std::hex
                               << std::setw(8) << queueHeader;
            }
            if (submitted &&
                memory.Write32(queueAddress, queueHeader) &&
                memory.Write32(commandBuffer,
                               kGspTriggerCommandQueueResponse) &&
                memory.Write32(commandBuffer + 4U, kResultSuccess)) {
                state.r[0] = kResultSuccess;
                event.Name += ":TriggerCmdReqQueue";
                if (commandDetail.has_value()) {
                    event.Name += commandDetail->str();
                }
                event.Detail = processed;
                event.Handled = true;
                mSvcEvents.push_back(std::move(event));
                return {NativeA32HostAction::Resume};
            }
        }
    }
    if (event.Detail == kGspWriteHwRegsWithMaskRequest &&
        HasPicaBackend()) {
        uint32_t baseOffset = 0;
        uint32_t size = 0;
        uint32_t valueDescriptor = 0;
        uint32_t valueAddress = 0;
        uint32_t maskDescriptor = 0;
        uint32_t maskAddress = 0;
        if (memory.Read32(commandBuffer + 4U, &baseOffset) &&
            memory.Read32(commandBuffer + 8U, &size) &&
            memory.Read32(commandBuffer + 12U, &valueDescriptor) &&
            memory.Read32(commandBuffer + 16U, &valueAddress) &&
            memory.Read32(commandBuffer + 20U, &maskDescriptor) &&
            memory.Read32(commandBuffer + 24U, &maskAddress) &&
            (valueDescriptor & 0xFU) == 2U &&
            ((valueDescriptor >> 10U) & 0xFU) == 0U &&
            (valueDescriptor >> 14U) >= size &&
            (maskDescriptor & 0xFU) == 2U &&
            ((maskDescriptor >> 10U) & 0xFU) == 1U &&
            (maskDescriptor >> 14U) >= size && (size & 3U) == 0U) {
            const size_t wordCount = size / sizeof(uint32_t);
            std::array<uint32_t, 32> stackValues{};
            std::array<uint32_t, 32> stackMasks{};
            std::vector<uint32_t> heapValues;
            std::vector<uint32_t> heapMasks;
            uint32_t* valueData = stackValues.data();
            uint32_t* maskData = stackMasks.data();
            if (wordCount > stackValues.size()) {
                heapValues.resize(wordCount);
                heapMasks.resize(wordCount);
                valueData = heapValues.data();
                maskData = heapMasks.data();
            }
            bool readable = true;
            for (size_t index = 0; index < wordCount; ++index) {
                const uint32_t byteOffset =
                    static_cast<uint32_t>(index * sizeof(uint32_t));
                readable = readable &&
                           memory.Read32(valueAddress + byteOffset,
                                         &valueData[index]) &&
                           memory.Read32(maskAddress + byteOffset,
                                         &maskData[index]);
            }
            std::string picaError;
            bool hwRegWritten = false;
            const std::span<const uint32_t> valuesSpan(valueData, wordCount);
            const std::span<const uint32_t> masksSpan(maskData, wordCount);
#if !defined(SM3DL_CTR_HOST_SERVICE_PICA_ONLY)
            const bool validHwRegBounds =
                (baseOffset & 3U) == 0U && baseOffset < 0x420000U &&
                size <= 0x80U &&
                (size / 4U) <=
                    (std::numeric_limits<uint32_t>::max() - baseOffset) / 4U;
            if (readable && validHwRegBounds &&
                mConfig.PicaAsync != nullptr &&
                mConfig.PicaFrontend != nullptr &&
                mConfig.PicaAsync->Accepts() && mConfig.PicaAsync->Busy()) {
                NativePicaGxJob job;
                job.IsHardwareRegisterWrite = true;
                job.HwRegBaseOffset = baseOffset;
                job.HwRegWordCount = static_cast<uint8_t>(wordCount);
                job.HwRegHasMasks = true;
                std::copy_n(valueData, wordCount, job.HwRegValues.begin());
                std::copy_n(maskData, wordCount, job.HwRegMasks.begin());
                mConfig.PicaAsync->Submit(std::move(job));
                hwRegWritten = true;
            } else
#endif
            {
                // The frontend is the GX worker's while it has requests.
                SynchronizePicaAsync(memory);
                hwRegWritten =
                    readable &&
                    WritePicaHardwareRegisters(baseOffset, valuesSpan, masksSpan,
                                               &picaError);
            }
            if (hwRegWritten &&
                memory.Write32(commandBuffer,
                               kGspWriteHwRegsWithMaskResponse) &&
                memory.Write32(commandBuffer + 4U, kResultSuccess)) {
                state.r[0] = kResultSuccess;
                for (size_t index = 0; index < wordCount; ++index) {
                    uint32_t& value = mGspHardwareRegisters[baseOffset + static_cast<uint32_t>(index * 4U)];
                    value = (value & ~maskData[index]) | (valueData[index] & maskData[index]);
                }
                event.Name += ":WriteHWRegsWithMask";
                if (mConfig.DetailedSvcDiagnostics) {
                    std::ostringstream detail;
                    detail << ":base=0x" << std::hex
                           << baseOffset << ":size=0x" << size;
                    event.Name += detail.str();
                }
                event.Detail = size;
                event.Handled = true;
                mSvcEvents.push_back(std::move(event));
                return {NativeA32HostAction::Resume};
            }
            if (!picaError.empty()) {
                event.Name += ":WriteHWRegsWithMask:" + picaError;
            }
        }
    }
    // ReadHWRegs, as Azahar: at most 0x80 bytes of the registers the game
    // wrote (0 for the others) into the thread's static buffer 0. Some titles
    // poll 0x400058 at boot. The host does not change register values
    // itself (Azahar clears the memory fill and display transfer trigger bits
    // when they finish); games start those with GX commands.
    if (event.Detail == kGspReadHwRegsRequest) {
        uint32_t baseOffset = 0;
        uint32_t requested = 0;
        uint32_t staticDescriptor = 0;
        uint32_t staticAddress = 0;
        const uint32_t staticBufferTable = state.thread_pointer + 0x180U;
        if (memory.Read32(commandBuffer + 4U, &baseOffset) &&
            memory.Read32(commandBuffer + 8U, &requested) &&
            memory.Read32(staticBufferTable, &staticDescriptor) &&
            memory.Read32(staticBufferTable + 4U, &staticAddress)) {
            const uint32_t size = std::min(requested, 0x80U);
            uint32_t result = kResultSuccess;
            if ((baseOffset & 3U) != 0U || baseOffset >= 0x420000U) {
                result = kGspResultRegsOutOfRangeOrMisaligned;
            } else if ((size & 3U) != 0U) {
                result = kGspResultRegsMisaligned;
            }
            bool written = true;
            if (result == kResultSuccess) {
                written = (staticDescriptor & 0xFU) == 2U && ((staticDescriptor >> 10U) & 0xFU) == 0U &&
                          (staticDescriptor >> 14U) >= size;
                for (uint32_t offset = 0; written && offset < size; offset += 4U) {
                    const auto found = mGspHardwareRegisters.find(baseOffset + offset);
                    written = memory.Write32(staticAddress + offset,
                                             found == mGspHardwareRegisters.end() ? 0U : found->second);
                }
                written = written && memory.Write32(commandBuffer, kGspReadHwRegsResponse) &&
                          memory.Write32(commandBuffer + 4U, kResultSuccess) &&
                          memory.Write32(commandBuffer + 8U, (size << 14U) | 2U) &&
                          memory.Write32(commandBuffer + 12U, staticAddress);
            } else {
                written = memory.Write32(commandBuffer, kGspReadHwRegsErrorResponse) &&
                          memory.Write32(commandBuffer + 4U, result);
            }
            if (written) {
                state.r[0] = kResultSuccess;
                event.Name += ":ReadHWRegs";
                if (mConfig.DetailedSvcDiagnostics) {
                    std::ostringstream detail;
                    detail << ":base=0x" << std::hex << baseOffset << ":size=0x" << size;
                    if (result != kResultSuccess) detail << ":result=0x" << result;
                    event.Name += detail.str();
                }
                event.Detail = size;
                event.Handled = true;
                mSvcEvents.push_back(std::move(event));
                return {NativeA32HostAction::Resume};
            }
        }
    }
    if (event.Detail == kGspWriteHwRegsRequest && HasPicaBackend()) {
        uint32_t baseOffset = 0;
        uint32_t size = 0;
        uint32_t descriptor = 0;
        uint32_t sourceAddress = 0;
        if (memory.Read32(commandBuffer + 4U, &baseOffset) &&
            memory.Read32(commandBuffer + 8U, &size) &&
            memory.Read32(commandBuffer + 12U, &descriptor) &&
            memory.Read32(commandBuffer + 16U, &sourceAddress) &&
            (descriptor & 0xFU) == 2U &&
            ((descriptor >> 10U) & 0xFU) == 0U &&
            (descriptor >> 14U) >= size && (size & 3U) == 0U) {
            const size_t wordCount = size / sizeof(uint32_t);
            std::array<uint32_t, 32> stackValues{};
            std::vector<uint32_t> heapValues;
            uint32_t* valueData = stackValues.data();
            if (wordCount > stackValues.size()) {
                heapValues.resize(wordCount);
                valueData = heapValues.data();
            }
            bool readable = true;
            for (size_t index = 0; index < wordCount; ++index) {
                readable =
                    readable &&
                    memory.Read32(sourceAddress +
                                      static_cast<uint32_t>(
                                          index * sizeof(uint32_t)),
                                  &valueData[index]);
            }
            std::string picaError;
            bool hwRegWritten = false;
            const std::span<const uint32_t> valuesSpan(valueData, wordCount);
#if !defined(SM3DL_CTR_HOST_SERVICE_PICA_ONLY)
            const bool validHwRegBounds =
                (baseOffset & 3U) == 0U && baseOffset < 0x420000U &&
                size <= 0x80U &&
                (size / 4U) <=
                    (std::numeric_limits<uint32_t>::max() - baseOffset) / 4U;
            if (readable && validHwRegBounds &&
                mConfig.PicaAsync != nullptr &&
                mConfig.PicaFrontend != nullptr &&
                mConfig.PicaAsync->Accepts() && mConfig.PicaAsync->Busy()) {
                NativePicaGxJob job;
                job.IsHardwareRegisterWrite = true;
                job.HwRegBaseOffset = baseOffset;
                job.HwRegWordCount = static_cast<uint8_t>(wordCount);
                job.HwRegHasMasks = false;
                std::copy_n(valueData, wordCount, job.HwRegValues.begin());
                mConfig.PicaAsync->Submit(std::move(job));
                hwRegWritten = true;
            } else
#endif
            {
                // The frontend is the GX worker's while it has requests.
                SynchronizePicaAsync(memory);
                hwRegWritten =
                    readable &&
                    WritePicaHardwareRegisters(baseOffset, valuesSpan, {},
                                               &picaError);
            }
            if (hwRegWritten &&
                memory.Write32(commandBuffer,
                               kGspWriteHwRegsResponse) &&
                memory.Write32(commandBuffer + 4U, kResultSuccess)) {
                state.r[0] = kResultSuccess;
                for (size_t index = 0; index < wordCount; ++index) {
                    mGspHardwareRegisters[baseOffset + static_cast<uint32_t>(index * 4U)] = valueData[index];
                }
                event.Name += ":WriteHWRegs";
                if (mConfig.DetailedSvcDiagnostics) {
                    std::ostringstream detail;
                    detail << ":base=0x" << std::hex
                           << baseOffset << ":size=0x" << size;
                    event.Name += detail.str();
                }
                event.Detail = size;
                event.Handled = true;
                mSvcEvents.push_back(std::move(event));
                return {NativeA32HostAction::Resume};
            }
            if (!picaError.empty()) {
                event.Name += ":WriteHWRegs:" + picaError;
            }
        }
    }
    if (event.Detail == kGspAcquireRightRequest && session != nullptr) {
        uint32_t flags = 0;
        uint32_t descriptor = 0;
        uint32_t processHandle = 0;
        if (memory.Read32(commandBuffer + 4U, &flags) &&
            memory.Read32(commandBuffer + 8U, &descriptor) &&
            memory.Read32(commandBuffer + 12U, &processHandle) &&
            descriptor == kCopyHandleDescriptor &&
            processHandle == kCurrentProcessHandle &&
            (!mGpuRightOwner || mGpuRightOwner == session->Object) &&
            memory.Write32(commandBuffer, kGspAcquireRightResponse) &&
            memory.Write32(commandBuffer + 4U, kResultSuccess)) {
            mGpuRightOwner = session->Object;
            state.r[0] = kResultSuccess;
            event.Name += ":AcquireRight";
            event.Detail = flags;
            event.Handled = true;
            mSvcEvents.push_back(std::move(event));
            return {NativeA32HostAction::Resume};
        }
    }
    // Around a library applet (Azahar gsp_gpu.cpp) the application gives up
    // the GPU right, gives the applet its framebuffers
    // (ImportDisplayCaptureInfo) and saves VRAM; when the applet closes it
    // restores VRAM and acquires the right again. The HLE applets draw
    // nothing, so VRAM is left as it is.
    if (event.Detail == kGspReleaseRightRequest && session != nullptr &&
        memory.Write32(commandBuffer, kGspReleaseRightResponse) &&
        memory.Write32(commandBuffer + 4U, kResultSuccess)) {
        if (mGpuRightOwner == session->Object) {
            mGpuRightOwner.reset();
        }
        state.r[0] = kResultSuccess;
        event.Name += ":ReleaseRight";
        event.Handled = true;
        mSvcEvents.push_back(std::move(event));
        return {NativeA32HostAction::Resume};
    }
    if (event.Detail == kGspImportDisplayCaptureInfoRequest) {
        // Per screen (upper, lower): left and right addresses, format and
        // stride of the framebuffer shown; zeros for a screen never set.
        std::array<uint32_t, 8> capture{};
        for (uint32_t screen = 0; screen < 2U; ++screen) {
            if (const auto framebuffer = Framebuffer(screen)) {
                capture[screen * 4U] = framebuffer->AddressLeft;
                capture[screen * 4U + 1U] = framebuffer->AddressRight;
                capture[screen * 4U + 2U] = framebuffer->Format;
                capture[screen * 4U + 3U] = framebuffer->Stride;
            }
        }
        bool written =
            memory.Write32(commandBuffer,
                           kGspImportDisplayCaptureInfoResponse) &&
            memory.Write32(commandBuffer + 4U, kResultSuccess);
        for (size_t word = 0; written && word < capture.size(); ++word) {
            written = memory.Write32(
                commandBuffer + 8U + static_cast<uint32_t>(word * 4U),
                capture[word]);
        }
        if (written) {
            state.r[0] = kResultSuccess;
            event.Name += ":ImportDisplayCaptureInfo";
            event.Handled = true;
            mSvcEvents.push_back(std::move(event));
            return {NativeA32HostAction::Resume};
        }
    }
    if ((event.Detail == kGspSaveVramSysAreaRequest ||
         event.Detail == kGspRestoreVramSysAreaRequest) &&
        memory.Write32(commandBuffer,
                       event.Detail == kGspSaveVramSysAreaRequest
                           ? kGspSaveVramSysAreaResponse
                           : kGspRestoreVramSysAreaResponse) &&
        memory.Write32(commandBuffer + 4U, kResultSuccess)) {
        state.r[0] = kResultSuccess;
        event.Name += event.Detail == kGspSaveVramSysAreaRequest
                          ? ":SaveVramSysArea"
                          : ":RestoreVramSysArea";
        event.Handled = true;
        mSvcEvents.push_back(std::move(event));
        return {NativeA32HostAction::Resume};
    }
    if (event.Detail == kGspSetAxiConfigQoSModeRequest ||
        event.Detail == kGspSetLedForceOffRequest) {
        uint32_t value = 0;
        const bool qos = event.Detail == kGspSetAxiConfigQoSModeRequest;
        if (memory.Read32(commandBuffer + 4U, &value) &&
            memory.Write32(commandBuffer,
                           qos ? kGspSetAxiConfigQoSModeResponse
                               : kGspSetLedForceOffResponse) &&
            memory.Write32(commandBuffer + 4U, kResultSuccess)) {
            state.r[0] = kResultSuccess;
            event.Name += qos ? ":SetAxiConfigQoSMode" : ":SetLedForceOff";
            event.Detail = value;
            event.Handled = true;
            mSvcEvents.push_back(std::move(event));
            return {NativeA32HostAction::Resume};
        }
    }
    if (event.Detail == kGspRegisterInterruptRelayQueueRequest &&
        session != nullptr) {
        uint32_t flags = 0;
        uint32_t descriptor = 0;
        uint32_t interruptEventHandle = 0;
        const HandleRecord* interruptEvent = nullptr;
        if (memory.Read32(commandBuffer + 4U, &flags) &&
            memory.Read32(commandBuffer + 8U, &descriptor) &&
            memory.Read32(commandBuffer + 12U, &interruptEventHandle) &&
            descriptor == kCopyHandleDescriptor &&
            (interruptEvent = LookupHandle(interruptEventHandle)) !=
                nullptr &&
            interruptEvent->Object->Type.starts_with("event:") &&
            !mGspInterruptEvent) {
            const auto interruptEventObject = interruptEvent->Object;
            if (!mGspSharedMemory) {
                mGspSharedMemory = std::make_shared<KernelObject>();
                mGspSharedMemory->Type = "shared_memory:gsp";
                mGspSharedMemory->FileSize = 0x1000U;
            }
            const uint32_t sharedMemory =
                CreateHandle(mGspSharedMemory);
            if (memory.Write32(
                    commandBuffer,
                    kGspRegisterInterruptRelayQueueResponse) &&
                memory.Write32(commandBuffer + 4U,
                               kGspFirstInitialization) &&
                memory.Write32(commandBuffer + 8U, 0U) &&
                memory.Write32(commandBuffer + 12U,
                               kCopyHandleDescriptor) &&
                memory.Write32(commandBuffer + 16U, sharedMemory)) {
                mGspInterruptEvent = interruptEventObject;
                mGspThreadId = 0U;
                state.r[0] = kResultSuccess;
                event.Name += ":RegisterInterruptRelayQueue";
                event.Detail = flags;
                event.Handled = true;
                mSvcEvents.push_back(std::move(event));
                return {NativeA32HostAction::Resume};
            }
            CloseHandle(sharedMemory);
        }
    }
    mSvcEvents.push_back(std::move(event));
    return {NativeA32HostAction::Wait};
}

std::optional<uint32_t>
NativeA32CtrHostServices::GspSharedMemoryAddress() const noexcept {
    if (!mGspSharedMemory) return std::nullopt;
    return mGspSharedMemory->MappedAddress;
}

} // namespace Sm3dlNativeGame
