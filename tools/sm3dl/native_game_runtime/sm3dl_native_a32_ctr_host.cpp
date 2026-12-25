// CTR host services of the native A32 process: SVC dispatch, handles and kernel objects, GSP
// framebuffers and interrupts, memory, timing. Services: sm3dl_native_a32_ctr_host_*.cpp.
#include "sm3dl_native_a32_ctr_host_internal.h"
#if !defined(SM3DL_CTR_HOST_SERVICE_PICA_ONLY)
#include "sm3dl_native_pica_gx_worker.h"
#endif
#include "sm3dl_native_a32_ctr_save_safety.h"
#include "sm3dl_native_a32_ctr_system_archives.h"

#include <algorithm>
#include <cstdio>

namespace Sm3dlNativeGame {
namespace {

// SVC name in the "unimplemented" log (table of the CTR kernel / Azahar).
const char* CtrSvcName(uint32_t immediate) {
    switch (immediate) {
    case 0x02: return "QueryMemory";
    case 0x03: return "ExitProcess";
    case 0x04: return "GetProcessAffinityMask";
    case 0x05: return "SetProcessAffinityMask";
    case 0x06: return "GetProcessIdealProcessor";
    case 0x07: return "SetProcessIdealProcessor";
    case 0x0C: return "SetThreadPriority";
    case 0x0D: return "GetThreadAffinityMask";
    case 0x0E: return "SetThreadAffinityMask";
    case 0x0F: return "GetThreadIdealProcessor";
    case 0x10: return "SetThreadIdealProcessor";
    case 0x11: return "GetCurrentProcessorNumber";
    case 0x12: return "Run";
    case 0x1E: return "CreateMemoryBlock";
    case 0x20: return "UnmapMemoryBlock";
    case 0x26: return "SignalAndWait";
    case 0x29: return "GetHandleInfo";
    case 0x2A: return "GetSystemInfo";
    case 0x2B: return "GetProcessInfo";
    case 0x2C: return "GetThreadInfo";
    case 0x2E: return "SendSyncRequest1";
    case 0x2F: return "SendSyncRequest2";
    case 0x30: return "SendSyncRequest3";
    case 0x31: return "SendSyncRequest4";
    case 0x33: return "OpenProcess";
    case 0x34: return "OpenThread";
    case 0x36: return "GetProcessIdOfThread";
    case 0x3B: return "GetThreadContext";
    case 0x3C: return "Break";
    case 0x3D: return "OutputDebugString";
    case 0x3E: return "ControlPerformanceCounter";
    case 0x47: return "CreatePort";
    case 0x48: return "CreateSessionToPort";
    case 0x49: return "CreateSession";
    case 0x4A: return "AcceptSession";
    case 0x4F: return "ReplyAndReceive";
    case 0x50: return "BindInterrupt";
    case 0x51: return "UnbindInterrupt";
    case 0x52: return "InvalidateProcessDataCache";
    case 0x53: return "StoreProcessDataCache";
    case 0x54: return "FlushProcessDataCache";
    case 0x70: return "ControlProcessMemory";
    case 0x71: return "MapProcessMemory";
    case 0x72: return "UnmapProcessMemory";
    case 0x7C: return "KernelSetState";
    case 0x7D: return "QueryProcessMemory";
    default: return nullptr;
    }
}


// svcQueryMemory (Azahar svc.cpp QueryProcessMemory): the block that holds an
// address, its permissions (read 1, write 2, execute 4) and its memory state.
// Neighbouring regions with the same state and permissions are one block, as
// in Azahar; an unmapped address gets the free gap it lies in.
constexpr uint32_t kCtrMemoryFree = 0U;
constexpr uint32_t kCtrMemoryIo = 2U;
constexpr uint32_t kCtrMemoryStatic = 3U;
constexpr uint32_t kCtrMemoryCode = 4U;
constexpr uint32_t kCtrMemoryPrivate = 5U;
constexpr uint32_t kCtrMemoryShared = 6U;
constexpr uint32_t kCtrMemoryContinuous = 7U;
constexpr uint32_t kCtrMemoryAliased = 8U;
constexpr uint32_t kCtrMemoryAlias = 9U;
constexpr uint32_t kCtrMemoryLocked = 11U;
constexpr uint32_t kCtrPageSize = 0x1000U;
constexpr uint64_t kCtrAddressSpaceEnd = 0x40000000ULL;

std::pair<uint32_t, uint32_t> CtrMemoryKind(const NativeA32MemoryRegionInfo& region) {
    const uint32_t permissions = 1U | (region.Writable ? 2U : 0U) | (region.Executable ? 4U : 0U);
    const std::string_view name = region.Name;
    uint32_t state = kCtrMemoryPrivate;  // data and bss, heap
    if (name == "text" || name == "rodata") {
        state = kCtrMemoryCode;
    } else if (name == "primary_stack" || name == "tls") {
        state = kCtrMemoryLocked;
    } else if (name.starts_with("ctr_linear_heap_")) {
        state = kCtrMemoryContinuous;
    } else if (name.starts_with("shared_memory:") || name == "ctr_config_memory" ||
               name == "ctr_shared_page") {
        state = kCtrMemoryShared;
    } else if (name == "ctr_vram") {
        // The exheader maps VRAM read-only with bit 20 of its end descriptor
        // set (every title checked), which Azahar maps as Static and read-only.
        return {1U, kCtrMemoryStatic};
    } else if (name == "ctr_dsp_ram") {
        state = kCtrMemoryIo;
    }
    return {permissions, state};
}

uint32_t CtrPageAlignedSize(uint64_t size) {
    return static_cast<uint32_t>((size + kCtrPageSize - 1U) & ~static_cast<uint64_t>(kCtrPageSize - 1U));
}

// The address space as QueryMemory sees it, sorted by address: the regions'
// kinds, then the ControlMemory ranges in order (a later range replaces what
// it covers; a free range leaves a gap, though its backing stays mapped).
std::vector<CtrMemoryRange> CtrMemoryMap(const std::vector<NativeA32MemoryRegionInfo>& regions,
                                         const std::vector<CtrMemoryRange>& overrides) {
    std::vector<CtrMemoryRange> ranges;
    ranges.reserve(regions.size() + overrides.size() * 2U);
    for (const auto& region : regions) {
        const auto kind = CtrMemoryKind(region);
        ranges.push_back({region.BaseAddress, static_cast<uint32_t>(region.Size), kind.first, kind.second});
    }
    for (const auto& override : overrides) {
        const uint64_t base = override.BaseAddress;
        const uint64_t end = base + override.Size;
        std::vector<CtrMemoryRange> next;
        next.reserve(ranges.size() + 2U);
        for (const auto& range : ranges) {
            const uint64_t rangeEnd = static_cast<uint64_t>(range.BaseAddress) + range.Size;
            if (rangeEnd <= base || range.BaseAddress >= end) {
                next.push_back(range);
                continue;
            }
            if (range.BaseAddress < base) {
                next.push_back({range.BaseAddress, static_cast<uint32_t>(base - range.BaseAddress),
                                range.Permissions, range.State});
            }
            if (rangeEnd > end) {
                next.push_back({static_cast<uint32_t>(end), static_cast<uint32_t>(rangeEnd - end),
                                range.Permissions, range.State});
            }
        }
        if (override.State != kCtrMemoryFree) {
            next.push_back(override);
        }
        std::sort(next.begin(), next.end(), [](const CtrMemoryRange& left, const CtrMemoryRange& right) {
            return left.BaseAddress < right.BaseAddress;
        });
        ranges = std::move(next);
    }
    return ranges;
}

// The block QueryMemory reports for `address`: the range holding it merged
// with neighbours of the same state and permissions, or the free gap.
std::optional<CtrMemoryRange> QueryCtrMemoryBlock(const std::vector<CtrMemoryRange>& ranges,
                                                  uint32_t address) {
    const auto holds = [address](const CtrMemoryRange& range) {
        return address >= range.BaseAddress && address - range.BaseAddress < range.Size;
    };
    const auto found = std::find_if(ranges.begin(), ranges.end(), holds);
    if (found == ranges.end()) {
        if (address >= kCtrAddressSpaceEnd) {
            return std::nullopt;
        }
        uint64_t base = 0U;
        uint64_t end = kCtrAddressSpaceEnd;
        for (const auto& range : ranges) {
            const uint64_t rangeEnd = static_cast<uint64_t>(range.BaseAddress) + range.Size;
            if (rangeEnd <= address) {
                base = std::max(base, rangeEnd);
            } else if (range.BaseAddress > address) {
                end = std::min<uint64_t>(end, range.BaseAddress);
            }
        }
        return CtrMemoryRange{static_cast<uint32_t>(base), static_cast<uint32_t>(end - base), 0U,
                              kCtrMemoryFree};
    }
    const auto same = [&](const CtrMemoryRange& range) {
        return range.Permissions == found->Permissions && range.State == found->State;
    };
    const size_t index = static_cast<size_t>(found - ranges.begin());
    uint64_t base = found->BaseAddress;
    uint64_t end = base + found->Size;
    for (size_t below = index; below > 0U; --below) {
        const auto& range = ranges[below - 1U];
        if (static_cast<uint64_t>(range.BaseAddress) + range.Size != base || !same(range)) {
            break;
        }
        base = range.BaseAddress;
    }
    for (size_t above = index + 1U; above < ranges.size(); ++above) {
        const auto& range = ranges[above];
        if (range.BaseAddress != end || !same(range)) {
            break;
        }
        end += range.Size;
    }
    return CtrMemoryRange{static_cast<uint32_t>(base), static_cast<uint32_t>(end - base), found->Permissions,
                          found->State};
}

// The blocks of [address, address + size), cut to that span; empty when part
// of it lies past the address space.
std::vector<CtrMemoryRange> CtrMemoryPieces(const std::vector<CtrMemoryRange>& ranges, uint32_t address,
                                            uint32_t size) {
    std::vector<CtrMemoryRange> pieces;
    uint64_t cursor = address;
    const uint64_t end = static_cast<uint64_t>(address) + size;
    while (cursor < end) {
        const auto block = cursor < kCtrAddressSpaceEnd
                               ? QueryCtrMemoryBlock(ranges, static_cast<uint32_t>(cursor))
                               : std::nullopt;
        if (!block) {
            return {};
        }
        const uint64_t blockEnd = std::min<uint64_t>(end, static_cast<uint64_t>(block->BaseAddress) + block->Size);
        pieces.push_back({static_cast<uint32_t>(cursor), static_cast<uint32_t>(blockEnd - cursor),
                          block->Permissions, block->State});
        cursor = blockEnd;
    }
    return pieces;
}

template <typename Accept>
bool CtrMemoryAll(const std::vector<CtrMemoryRange>& ranges, uint32_t address, uint32_t size, Accept accept) {
    const auto pieces = CtrMemoryPieces(ranges, address, size);
    return (size == 0U || !pieces.empty()) && std::all_of(pieces.begin(), pieces.end(), accept);
}

// Maps zeroed regions (`prefix` and a number) over the pages of
// [address, address + size) that no region holds; `reused` tells whether some
// page already had backing (a range freed or unmapped before).
bool EnsureCtrBacking(NativeA32Memory& memory, uint32_t address, uint32_t size, std::string_view prefix,
                      bool writable, uint32_t& allocationIndex, bool& reused) {
    uint64_t cursor = address;
    const uint64_t end = static_cast<uint64_t>(address) + size;
    reused = false;
    const auto mapGap = [&](uint64_t gapEnd) {
        std::string error;
        return memory.MapRegion({std::string(prefix) + std::to_string(allocationIndex++),
                                 static_cast<uint32_t>(cursor), static_cast<size_t>(gapEnd - cursor),
                                 writable, false, {}},
                                &error);
    };
    for (const auto& region : memory.Regions()) {
        const uint64_t regionEnd = static_cast<uint64_t>(region.BaseAddress) + region.Size;
        if (regionEnd <= cursor) {
            continue;
        }
        if (region.BaseAddress >= end) {
            break;
        }
        if (region.BaseAddress > cursor && !mapGap(region.BaseAddress)) {
            return false;
        }
        reused = true;
        cursor = regionEnd;
        if (cursor >= end) {
            return true;
        }
    }
    return cursor >= end || mapGap(end);
}

bool CopyCtrPages(NativeA32Memory& memory, uint32_t from, uint32_t to, uint32_t size) {
    std::array<uint8_t, kCtrPageSize> page{};
    for (uint32_t offset = 0; offset < size; offset += kCtrPageSize) {
        if (!memory.ReadBytes(from + offset, page) || !memory.WriteBytes(to + offset, page)) {
            return false;
        }
    }
    return true;
}

bool ZeroCtrPages(NativeA32Memory& memory, uint32_t address, uint32_t size) {
    for (uint32_t offset = 0; offset < size; offset += kCtrPageSize) {
        if (!memory.Fill(address + offset, kCtrPageSize, 0U)) {
            return false;
        }
    }
    return true;
}

} // namespace

detail::NativeA32CtrSvcEventHistory::NativeA32CtrSvcEventHistory(
    bool retainFullHistory, bool collectIpcNameCounts,
    size_t threadCapacityHint)
    : mRetainFullHistory(retainFullHistory),
      mCollectIpcNameCounts(collectIpcNameCounts) {
    // The hint is only a reservation. Correctness does not depend on the
    // configured resource limit, but the normal CTR limit avoids allocations
    // when the first SVC from a newly-created thread arrives.
    constexpr size_t kMaximumReservationHint = 1024U;
    const size_t reservedThreads =
        std::min(threadCapacityHint, kMaximumReservationHint);
    mLastSequenceByThread.reserve(reservedThreads);
    mArchivedLastByThread.reserve(reservedThreads);
    const size_t snapshotCapacity = RecentEventCapacity +
                                    FilesystemEventCapacity + IpcEventCapacity +
                                    reservedThreads;
    mSnapshotCandidates.reserve(snapshotCapacity);
    mSnapshot.reserve(snapshotCapacity);
}

bool detail::NativeA32CtrSvcEventHistory::IsFilesystemSummaryEvent(
    const NativeA32CtrSvcEvent& event) {
    return event.Name.find("fs:USER") != std::string::npos ||
           event.Name.find("file:romfs") != std::string::npos ||
           event.Name.find("file:savedata") != std::string::npos;
}

bool detail::NativeA32CtrSvcEventHistory::IsIpcSummaryEvent(
    const NativeA32CtrSvcEvent& event) {
    return event.Immediate == 0x32U &&
           event.Name.find("file:romfs:Read") == std::string::npos &&
           event.Name.find("gsp::Gpu:FlushDataCache") == std::string::npos;
}

void detail::NativeA32CtrSvcEventHistory::EnsureThreadSlot(uint32_t threadId) {
    const size_t requiredSize = static_cast<size_t>(threadId) + 1U;
    if (mLastSequenceByThread.size() >= requiredSize) {
        return;
    }
    mLastSequenceByThread.resize(requiredSize, 0U);
    mArchivedLastByThread.resize(requiredSize);
}

void detail::NativeA32CtrSvcEventHistory::push_back(
    NativeA32CtrSvcEvent event) {
    const uint64_t sequence = ++mTotalEventCount;
    if (mCollectIpcNameCounts && event.Immediate == 0x32U) {
        ++mIpcNameCounts[event.Name];
    }
    if (mRetainFullHistory) {
        mFullEvents.push_back(std::move(event));
        return;
    }

    if (event.Immediate == 0x32U) {
        if (IsFilesystemSummaryEvent(event)) {
            mFilesystemEvents.Push(sequence, event);
        }
        if (IsIpcSummaryEvent(event)) {
            mIpcEvents.Push(sequence, event);
        }
    }

    EnsureThreadSlot(event.ThreadId);
    if (RecordedEvent* evicted = mRecentEvents.OldestIfFull();
        evicted != nullptr && evicted->Event.ThreadId != event.ThreadId) {
        const size_t evictedThread = evicted->Event.ThreadId;
        if (evictedThread < mLastSequenceByThread.size() &&
            mLastSequenceByThread[evictedThread] == evicted->Sequence) {
            mArchivedLastByThread[evictedThread].emplace(std::move(*evicted));
        }
    }
    mLastSequenceByThread[event.ThreadId] = sequence;
    mArchivedLastByThread[event.ThreadId].reset();
    mRecentEvents.Push(sequence, std::move(event));
    mSnapshotDirty = true;
}

const std::vector<NativeA32CtrSvcEvent>&
detail::NativeA32CtrSvcEventHistory::Events() const {
    if (mRetainFullHistory) {
        return mFullEvents;
    }
    if (!mSnapshotDirty) {
        return mSnapshot;
    }

    mSnapshotCandidates.clear();
    const auto collectRing = [this](const auto& ring) {
        for (size_t offset = 0U; offset < ring.Size; ++offset) {
            const size_t index = (ring.Start + offset) % ring.Records.size();
            mSnapshotCandidates.push_back(&ring.Records[index]);
        }
    };
    collectRing(mRecentEvents);
    collectRing(mFilesystemEvents);
    collectRing(mIpcEvents);
    for (const auto& archived : mArchivedLastByThread) {
        if (archived.has_value()) {
            mSnapshotCandidates.push_back(&*archived);
        }
    }
    std::sort(mSnapshotCandidates.begin(), mSnapshotCandidates.end(),
              [](const RecordedEvent* left, const RecordedEvent* right) {
                  return left->Sequence < right->Sequence;
              });
    const auto uniqueEnd =
        std::unique(mSnapshotCandidates.begin(), mSnapshotCandidates.end(),
                    [](const RecordedEvent* left, const RecordedEvent* right) {
                        return left->Sequence == right->Sequence;
                    });

    mSnapshot.clear();
    for (auto candidate = mSnapshotCandidates.begin(); candidate != uniqueEnd;
         ++candidate) {
        mSnapshot.push_back((*candidate)->Event);
    }
    mSnapshotDirty = false;
    return mSnapshot;
}

const std::map<std::string, uint64_t>&
detail::NativeA32CtrSvcEventHistory::IpcNameCounts() const noexcept {
    return mIpcNameCounts;
}

uint64_t detail::NativeA32CtrSvcEventHistory::TotalEventCount() const noexcept {
    return mTotalEventCount;
}

bool detail::NativeA32CtrSvcEventHistory::RetainsFullHistory() const noexcept {
    return mRetainFullHistory;
}

NativeA32CtrHostServices::NativeA32CtrHostServices(
    NativeA32CtrHostConfig config)
    : mSvcEvents(config.RetainFullSvcHistory,
                 config.ProfileRuntime || config.CollectIpcNameCounts,
                 static_cast<size_t>(config.ResourceLimitValues[2])),
      mConfig(std::move(config)),
      mLinearHeapCursor(mConfig.LinearHeapBaseAddress) {}

bool NativeA32CtrHostServices::HasPicaBackend() const noexcept {
#if defined(SM3DL_CTR_HOST_SERVICE_PICA_ONLY)
    return mConfig.PicaBridge != nullptr;
#else
    return mConfig.PicaFrontend != nullptr || mConfig.PicaBridge != nullptr;
#endif
}

bool NativeA32CtrHostServices::WritePicaHardwareRegisters(
    uint32_t base, std::span<const uint32_t> values,
    std::span<const uint32_t> masks, std::string* error) {
#if !defined(SM3DL_CTR_HOST_SERVICE_PICA_ONLY)
    if (mConfig.PicaFrontend != nullptr) {
        return masks.empty()
                   ? mConfig.PicaFrontend->WriteHardwareRegisters(base, values,
                                                                  error)
                   : mConfig.PicaFrontend->WriteHardwareRegistersWithMask(
                         base, values, masks, error);
    }
#endif
    if (mConfig.PicaBridge != nullptr) {
        return mConfig.PicaBridge->WriteHardwareRegisters(base, values, masks,
                                                          error);
    }
    if (error != nullptr) {
        *error = "no PICA backend is configured";
    }
    return false;
}

bool NativeA32CtrHostServices::SubmitPicaGspCommand(
    const Sm3dlGspCommandPacket& packet, std::span<const uint32_t> commandWords,
    NativeA32CtrPicaSubmissionResult* result, std::string* error) {
    if (result == nullptr) {
        if (error != nullptr) {
            *error = "PICA submission result is null";
        }
        return false;
    }
    *result = {};
#if !defined(SM3DL_CTR_HOST_SERVICE_PICA_ONLY)
    if (mConfig.PicaFrontend != nullptr) {
        return mConfig.PicaFrontend->SubmitGspCommand(
            packet, commandWords, error, &result->DisplayTransferDeferredToGpu,
            &result->MemoryFillDeferredToGpu,
            &result->DisplayTransferCpuCopySuppressed);
    }
#endif
    if (mConfig.PicaBridge != nullptr) {
        return mConfig.PicaBridge->SubmitGspCommand(
            packet.Control, packet.Parameters, commandWords, result, error);
    }
    if (error != nullptr) {
        *error = "no PICA backend is configured";
    }
    return false;
}

bool NativeA32CtrHostServices::TakePicaPendingInterrupts(
    std::vector<uint8_t>* interrupts, std::string* error) {
    if (interrupts == nullptr) {
        if (error != nullptr) {
            *error = "PICA interrupt destination is null";
        }
        return false;
    }
    interrupts->clear();
#if !defined(SM3DL_CTR_HOST_SERVICE_PICA_ONLY)
    if (mConfig.PicaFrontend != nullptr) {
        for (const auto interrupt :
             mConfig.PicaFrontend->TakePendingInterrupts()) {
            interrupts->push_back(static_cast<uint8_t>(interrupt));
        }
        return true;
    }
#endif
    if (mConfig.PicaBridge != nullptr) {
        return mConfig.PicaBridge->TakePendingInterrupts(interrupts, error);
    }
    if (error != nullptr) {
        *error = "no PICA backend is configured";
    }
    return false;
}

void NativeA32CtrHostServices::ClassifyKernelObject(
    KernelObject& object) noexcept {
    const std::string_view type = object.Type;
    object.Kind = KernelObjectKind::Other;
    object.Service = KernelServiceKind::None;
    if (type.starts_with("client_session:")) {
        object.Kind = KernelObjectKind::ClientSession;
        const std::string_view suffix = type.substr(15U);
        if (suffix == "gsp::Gpu") {
            object.Service = KernelServiceKind::GspGpu;
        } else if (suffix == "dsp::DSP") {
            object.Service = KernelServiceKind::DspDsp;
        } else if (suffix == "hid:USER") {
            object.Service = KernelServiceKind::HidUser;
        } else if (suffix == "file:romfs" || suffix == "file:savedata" ||
                   type == kCtrSystemArchiveFileType ||
                   type == kExeFsSectionFileType) {
            object.Service = KernelServiceKind::FileSession;
        } else if (suffix == "fs:USER") {
            object.Service = KernelServiceKind::FsUser;
        } else if (suffix == "APT:U") {
            object.Service = KernelServiceKind::AptU;
        } else if (suffix == "ir:rst") {
            object.Service = KernelServiceKind::IrRst;
        } else if (suffix == "ir:USER") {
            object.Service = KernelServiceKind::IrUser;
        } else if (suffix == "y2r:u") {
            object.Service = KernelServiceKind::Y2rU;
        } else if (suffix == "cfg:u") {
            object.Service = KernelServiceKind::CfgU;
        } else if (suffix == "ptm:u") {
            object.Service = KernelServiceKind::PtmU;
        } else if (suffix == "frd:u" || suffix == "frd:a") {
            object.Service = KernelServiceKind::Frd;
        } else if (suffix == "ndm:u") {
            object.Service = KernelServiceKind::NdmU;
        } else if (suffix == "err:f") {
            object.Service = KernelServiceKind::Errf;
        } else if (type == kFsDirectoryType) {
            object.Service = KernelServiceKind::FsDirectory;
        } else if (suffix == "srv:") {
            object.Service = KernelServiceKind::Srv;
        } else if (suffix.starts_with("stub:")) {
            object.Service = KernelServiceKind::Stub;
        }
    } else if (type.starts_with("mutex:")) {
        object.Kind = KernelObjectKind::Mutex;
    } else if (type.starts_with("semaphore:")) {
        object.Kind = KernelObjectKind::Semaphore;
    } else if (type.starts_with("event:")) {
        object.Kind = KernelObjectKind::Event;
    } else if (type.starts_with("timer:")) {
        object.Kind = KernelObjectKind::Timer;
    } else if (type == "thread") {
        object.Kind = KernelObjectKind::Thread;
    } else if (type == "address_arbiter") {
        object.Kind = KernelObjectKind::AddressArbiter;
    }
}

void NativeA32CtrHostServices::RebuildHandleIndex() {
    mHandleSlotToIndex.clear();
    size_t maxSlot = 0U;
    bool hasIndexed = false;
    for (const auto& record : mHandles) {
        if (record.Object != nullptr) {
            ClassifyKernelObject(*record.Object);
        }
        const size_t slot = static_cast<size_t>(record.Value >> 15U);
        if (slot < kMaxIndexedHandleSlots) {
            if (!hasIndexed || slot > maxSlot) {
                maxSlot = slot;
                hasIndexed = true;
            }
        }
    }
    if (hasIndexed) {
        mHandleSlotToIndex.assign(maxSlot + 1U, kInvalidHandleIndex);
        for (size_t i = 0U; i < mHandles.size(); ++i) {
            const size_t slot = static_cast<size_t>(mHandles[i].Value >> 15U);
            if (slot < mHandleSlotToIndex.size()) {
                auto& entry = mHandleSlotToIndex[slot];
                entry = entry == kInvalidHandleIndex
                            ? static_cast<uint32_t>(i)
                            : kAmbiguousHandleIndex;
            }
        }
    }
}

uint32_t
NativeA32CtrHostServices::CreateHandle(std::string type,
                                       std::optional<uint32_t> threadId) {
    auto object = std::make_shared<KernelObject>();
    object->Type = std::move(type);
    object->ThreadId = threadId;
    if (object->Type.starts_with("mutex:")) {
        object->AvailableCount = 1;
    }
    return CreateHandle(object);
}

uint32_t NativeA32CtrHostServices::CreateHandle(
    const std::shared_ptr<KernelObject>& object) {
    if (object != nullptr) {
        ClassifyKernelObject(*object);
    }
    const uint32_t value = static_cast<uint32_t>(mNextGeneration) |
                           (static_cast<uint32_t>(mNextSlot) << 15U);
    ++mNextSlot;
    ++mNextGeneration;
    if (mNextGeneration >= (1U << 15U)) {
        mNextGeneration = 1;
    }
    const uint32_t handleIndex = static_cast<uint32_t>(mHandles.size());
    mHandles.push_back({value, object});
    const size_t slot = static_cast<size_t>(value >> 15U);
    if (slot < kMaxIndexedHandleSlots) {
        if (slot >= mHandleSlotToIndex.size()) {
            mHandleSlotToIndex.resize(slot + 1U, kInvalidHandleIndex);
        }
        auto& entry = mHandleSlotToIndex[slot];
        entry = entry == kInvalidHandleIndex ? handleIndex : kAmbiguousHandleIndex;
    }
    return value;
}

const NativeA32CtrHostServices::HandleRecord*
NativeA32CtrHostServices::LookupHandle(uint32_t handle) const {
    const size_t slot = static_cast<size_t>(handle >> 15U);
    if (slot < mHandleSlotToIndex.size()) {
        const uint32_t index = mHandleSlotToIndex[slot];
        if (index < mHandles.size()) {
            return mHandles[index].Value == handle ? &mHandles[index] : nullptr;
        }
        if (index == kInvalidHandleIndex) {
            return nullptr;
        }
    } else if (slot < kMaxIndexedHandleSlots) {
        return nullptr;
    }
    for (const auto& record : mHandles) {
        if (record.Value == handle) {
            return &record;
        }
    }
    return nullptr;
}

bool NativeA32CtrHostServices::IsHandleType(uint32_t handle,
                                            const char* type) const {
    const auto* record = LookupHandle(handle);
    return record != nullptr && record->Object->Type == type;
}

std::optional<std::string>
NativeA32CtrHostServices::LookupHandleType(uint32_t handle) const {
    const auto* record = LookupHandle(handle);
    if (record != nullptr) {
        return record->Object->Type;
    }
    return std::nullopt;
}

bool NativeA32CtrHostServices::IsKernelObjectReady(
    const KernelObject& object, uint32_t threadId,
    const NativeA32Process& process) const {
    switch (object.Kind) {
    case KernelObjectKind::Mutex:
        return object.AvailableCount > 0 || object.OwnerThreadId == threadId;
    case KernelObjectKind::Semaphore:
    case KernelObjectKind::Event:
    case KernelObjectKind::Timer:
        return object.AvailableCount > 0;
    case KernelObjectKind::Thread:
        return object.ThreadId.has_value() &&
               process.ThreadStatus(*object.ThreadId) ==
                   NativeA32ThreadStatus::Terminated;
    default:
        return false;
    }
}

void NativeA32CtrHostServices::AcquireKernelObject(KernelObject& object,
                                                   uint32_t threadId) {
    switch (object.Kind) {
    case KernelObjectKind::Mutex:
        if (!object.OwnerThreadId.has_value()) {
            object.AvailableCount = 0;
            object.OwnerThreadId = threadId;
        }
        ++object.RecursionCount;
        break;
    case KernelObjectKind::Semaphore:
        if (object.AvailableCount > 0) {
            --object.AvailableCount;
        }
        break;
    case KernelObjectKind::Event:
        if (object.AvailableCount > 0 && object.ResetType == 0) {
            --object.AvailableCount;
        }
        break;
    case KernelObjectKind::Timer:
        if (object.ResetType == 0) {
            // One-shot: the wait that consumes it clears it (sticky and pulse do not).
            object.AvailableCount = 0;
        }
        break;
    default:
        break;
    }
}

void NativeA32CtrHostServices::WakeSynchronizationWaiters() {
    while (true) {
        auto selected = mSynchronizationWaiters.end();
        uint32_t selectedIndex = 0;
        uint32_t selectedPriority = UINT32_MAX;
        for (auto waiter = mSynchronizationWaiters.begin();
             waiter != mSynchronizationWaiters.end(); ++waiter) {
            const auto isReady = [&](const auto& object) {
                return IsKernelObjectReady(*object, waiter->ThreadId,
                                           *waiter->Process);
            };
            uint32_t readyIndex = 0;
            bool ready = false;
            if (waiter->WaitAll) {
                ready = std::all_of(waiter->Objects.begin(),
                                    waiter->Objects.end(), isReady);
            } else {
                const auto found = std::find_if(waiter->Objects.begin(),
                                                waiter->Objects.end(), isReady);
                ready = found != waiter->Objects.end();
                readyIndex = static_cast<uint32_t>(
                    std::distance(waiter->Objects.begin(), found));
            }
            const uint32_t priority =
                waiter->Process->ThreadPriority(waiter->ThreadId)
                    .value_or(UINT32_MAX);
            if (ready && priority < selectedPriority) {
                selected = waiter;
                selectedIndex = readyIndex;
                selectedPriority = priority;
            }
        }
        if (selected == mSynchronizationWaiters.end()) {
            return;
        }
        auto* state = selected->Process->ThreadState(selected->ThreadId);
        if (selected->WaitAll) {
            for (const auto& object : selected->Objects) {
                AcquireKernelObject(*object, selected->ThreadId);
            }
        } else {
            AcquireKernelObject(*selected->Objects[selectedIndex],
                                selected->ThreadId);
        }
        if (state != nullptr) {
            state->r[0] = kResultSuccess;
            if (!selected->SingleObject) {
                state->r[1] = selectedIndex;
            }
            selected->Process->ResumeThread(selected->ThreadId);
        }
        if (selected->DeadlineTick.has_value() &&
            mTimedSynchronizationWaiters > 0U) {
            --mTimedSynchronizationWaiters;
        }
        mSynchronizationWaiters.erase(selected);
    }
}

bool NativeA32CtrHostServices::QueueGspInterrupt(NativeA32Memory& memory,
                                                 uint8_t interruptId) {
    if (!mGspSharedMemory || !mGspSharedMemory->MappedAddress.has_value() ||
        !mGspInterruptEvent) {
        // No relay queue yet (RegisterInterruptRelayQueue, then the mapping
        // of the GSP shared memory): the interrupt has nowhere to go and is
        // dropped, as in Azahar. A VBlank comes first when a title's boot
        // runs longer than a refresh.
        return true;
    }
    const uint32_t relay =
        *mGspSharedMemory->MappedAddress + mGspThreadId * 0x40U;
    uint8_t index = 0;
    uint8_t count = 0;
    if (!memory.Read8(relay, &index) || !memory.Read8(relay + 1U, &count)) {
        return false;
    }
    const bool isPdc =
        interruptId == static_cast<uint8_t>(Sm3dlPicaInterruptId::Pdc0) ||
        interruptId == static_cast<uint8_t>(Sm3dlPicaInterruptId::Pdc1);
    if (isPdc) {
        uint8_t config = 0;
        if (!memory.Read8(relay + 3U, &config)) {
            return false;
        }
        if ((config & 1U) != 0U) {
            return true;
        }
        constexpr uint8_t kStopQueuingPdcThreshold = 0x20U;
        if (count >= kStopQueuingPdcThreshold) {
            const uint32_t missedOffset =
                interruptId == static_cast<uint8_t>(Sm3dlPicaInterruptId::Pdc0)
                    ? 4U
                    : 8U;
            uint32_t missed = 0;
            return memory.Read32(relay + missedOffset, &missed) &&
                   memory.Write32(relay + missedOffset, missed + 1U);
        }
    }
    if (count >= 0x34U) {
        return memory.Write8(relay + 2U, 1U);
    }
    const uint8_t slot = static_cast<uint8_t>((index + count) % 0x34U);
    if (!memory.Write8(relay + 0x0CU + slot, interruptId) ||
        !memory.Write8(relay + 1U, static_cast<uint8_t>(count + 1U))) {
        return false;
    }
    mGspInterruptEvent->AvailableCount = 1;
    WakeSynchronizationWaiters();
    return true;
}

bool NativeA32CtrHostServices::SetGspFramebuffer(
    uint32_t screenId, uint32_t activeBuffer, uint32_t addressLeft,
    uint32_t addressRight, uint32_t stride, uint32_t format,
    uint32_t shownBuffer) {
    // Azahar (GPU::SetBufferSwap): active_fb 0 writes the first address pair
    // and any other value the second; the register takes shown_fb & 0xFF and
    // its renderer shows the second pair for any nonzero value. Rejecting
    // values above 1 failed the update and kept the previous addresses.
    activeBuffer = activeBuffer != 0U ? 1U : 0U;
    shownBuffer = (shownBuffer & 0xFFU) != 0U ? 1U : 0U;
    if (screenId >= mGspScreens.size() || stride == 0U || (format & 7U) > 4U) {
        return false;
    }
#if defined(SM3DL_CTR_HOST_SERVICE_PICA_ONLY)
    if (mConfig.PicaBridge != nullptr) {
#else
    if (mConfig.PicaFrontend == nullptr && mConfig.PicaBridge != nullptr) {
#endif
        std::string error;
        if (!mConfig.PicaBridge->SetFramebuffer({screenId, activeBuffer,
                                                 addressLeft, addressRight,
                                                 stride, format, shownBuffer},
                                                &error)) {
            return false;
        }
    }
    auto& screen = mGspScreens[screenId];
    screen.Slots[activeBuffer] = {addressLeft, addressRight, stride, format,
                                  true};
    screen.ShownBuffer = shownBuffer;
    return true;
}

bool NativeA32CtrHostServices::ApplyGspFramebufferUpdate(
    NativeA32Memory& memory, uint32_t screenId) {
    if (!mGspSharedMemory || !mGspSharedMemory->MappedAddress.has_value() ||
        screenId >= mGspScreens.size()) {
        return true;
    }
    const uint32_t updateAddress = *mGspSharedMemory->MappedAddress + 0x200U +
                                   (2U * mGspThreadId + screenId) * 0x40U;
    uint8_t index = 0;
    uint8_t dirty = 0;
    if (!memory.Read8(updateAddress, &index) ||
        !memory.Read8(updateAddress + 1U, &dirty)) {
        return false;
    }
    if ((dirty & 1U) == 0U) {
        return true;
    }
    // Bit 0 of the index byte picks one of the two entries; games may count
    // the byte up instead of toggling it (Azahar reads index & 1). Refusing
    // an index of 2 or more left the framebuffer addresses of the first
    // update in place and skipped the PDC interrupt.
    const uint32_t infoAddress = updateAddress + 4U + (index & 1U) * 0x1CU;
    std::array<uint32_t, 7> info{};
    for (size_t word = 0; word < info.size(); ++word) {
        if (!memory.Read32(infoAddress + static_cast<uint32_t>(word * 4U),
                           &info[word])) {
            return false;
        }
    }
    if (!SetGspFramebuffer(screenId, info[0], info[1], info[2], info[3],
                           info[4], info[5]) ||
        !memory.Write8(updateAddress + 1U, static_cast<uint8_t>(dirty & ~1U))) {
        return false;
    }
    if (mConfig.FrameBoundary != nullptr) {
        mConfig.FrameBoundary->ObserveFramebufferCommit(
            screenId, FrameBoundaryCommitKind::SharedMemoryInfo);
    }
    return true;
}

bool NativeA32CtrHostServices::CloseHandle(uint32_t handle) {
    const auto* found = LookupHandle(handle);
    if (found == nullptr) {
        return false;
    }
    const size_t erasedIdx = static_cast<size_t>(found - mHandles.data());
    const auto object = mHandles[erasedIdx].Object;
    const size_t erasedSlot = static_cast<size_t>(handle >> 15U);
    const bool wasAmbiguous =
        erasedSlot < mHandleSlotToIndex.size() &&
        mHandleSlotToIndex[erasedSlot] == kAmbiguousHandleIndex;
    mHandles.erase(mHandles.begin() + static_cast<std::ptrdiff_t>(erasedIdx));
    if (wasAmbiguous) {
        RebuildHandleIndex();
    } else {
        if (erasedSlot < mHandleSlotToIndex.size()) {
            mHandleSlotToIndex[erasedSlot] = kInvalidHandleIndex;
        }
        for (size_t i = erasedIdx; i < mHandles.size(); ++i) {
            const size_t slot = static_cast<size_t>(mHandles[i].Value >> 15U);
            if (slot < mHandleSlotToIndex.size() &&
                mHandleSlotToIndex[slot] != kAmbiguousHandleIndex) {
                mHandleSlotToIndex[slot] = static_cast<uint32_t>(i);
            }
        }
    }
    // svcCloseHandle of the last handle of a save file without
    // FSFILE_Close: counts as Close (commits if it was the last
    // writer of the transaction; sm3dl_native_a32_ctr_save_safety.h).
    if (object && object->Type == "client_session:file:savedata" && !object->FileClosed &&
        object->SaveJournalWriter != 0U &&
        std::none_of(mHandles.begin(), mHandles.end(),
                     [&](const HandleRecord& other) { return other.Object == object; })) {
        if (auto* journal = SaveJournal(); journal != nullptr && journal->Covers(object->FilePath))
            journal->Close(object->FilePath, object->SaveJournalWriter);
        object->FileClosed = true;
    }
    // The last handle of an object without other holders destroys it.
    if (object && object.use_count() == 1) {
        ReleaseObjectResource(*object);
    }
    return true;
}

// The kernel gives an object's resource limit count back when the object is
// destroyed (Azahar's Event, Mutex, Semaphore and Timer destructors). Some titles
// open ir:USER repeatedly and create events each time: without
// this, CreateEvent fails once the event limit is used up.
void NativeA32CtrHostServices::ReleaseObjectResource(const KernelObject& object) {
    std::optional<size_t> resource;
    if (object.Type == "event:guest") {
        resource = kResourceEvent;
    } else if (object.Type == "mutex:guest") {
        resource = kResourceMutex;
    } else if (object.Type == "semaphore:guest" || object.Type == "semaphore:srv_notification") {
        resource = kResourceSemaphore;
    } else if (object.Type == "timer:guest") {
        resource = kResourceTimer;
    }
    if (resource) {
        auto& current = mConfig.ResourceCurrentValues[*resource];
        if (current > 0U) {
            --current;
        }
    }
}

NativeA32HostResult NativeA32CtrHostServices::HandleResourceLimitValues(
    bool current, sm3dl::recomp::a32::GuestState& state,
    NativeA32Memory& memory, NativeA32CtrSvcEvent event) {
    event.Handled = true;
    event.Name = current ? "GetResourceLimitCurrentValues"
                         : "GetResourceLimitLimitValues";
    const uint32_t valuesAddress = state.r[0];
    const uint32_t handle = state.r[1];
    const uint32_t namesAddress = state.r[2];
    const uint32_t count = state.r[3];
    if (!IsHandleType(handle, "resource_limit") || count > 10) {
        event.Handled = false;
        mSvcEvents.push_back(std::move(event));
        return {NativeA32HostAction::Wait};
    }
    const auto& values =
        current ? mConfig.ResourceCurrentValues : mConfig.ResourceLimitValues;
    for (uint32_t index = 0; index < count; ++index) {
        uint32_t name = 0;
        uint32_t faultAddress = 0;
        if (!memory.Read32(namesAddress + index * sizeof(uint32_t), &name) ||
            name >= values.size() ||
            !memory.Write64(valuesAddress + index * sizeof(uint64_t),
                            values[name], &faultAddress)) {
            event.Handled = false;
            mSvcEvents.push_back(std::move(event));
            return {NativeA32HostAction::Wait};
        }
    }
    state.r[0] = kResultSuccess;
    mSvcEvents.push_back(std::move(event));
    return {NativeA32HostAction::Resume};
}

void NativeA32CtrHostServices::AddMemoryOverride(CtrMemoryRange range) {
    const uint64_t end = static_cast<uint64_t>(range.BaseAddress) + range.Size;
    std::erase_if(mMemoryOverrides, [&](const CtrMemoryRange& older) {
        return older.BaseAddress >= range.BaseAddress &&
               static_cast<uint64_t>(older.BaseAddress) + older.Size <= end;
    });
    mMemoryOverrides.push_back(range);
}

NativeA32HostResult NativeA32CtrHostServices::HandleControlMemory(
    sm3dl::recomp::a32::GuestState& state, NativeA32Memory& memory,
    NativeA32CtrSvcEvent event) {
    event.Name = "ControlMemory";
    const uint32_t operation = state.r[0];
    const uint32_t requestedAddress = state.r[1];
    const uint32_t secondAddress = state.r[2];
    const uint32_t size = state.r[3];
    const uint32_t permissions = state.r[4];
    const bool linear = (operation & kMemoryOperationLinear) != 0;
    const uint32_t kind = operation & kMemoryOperationMask;
    // What the host cannot serve stops the guest, with every argument in the
    // fault line.
    const auto unserved = [&] {
        std::ostringstream arguments;
        arguments << ":op=0x" << std::hex << operation << ":addr0=0x" << requestedAddress
                  << ":addr1=0x" << secondAddress << ":size=0x" << size << ":perm=0x" << permissions;
        event.Name += arguments.str();
        mSvcEvents.push_back(std::move(event));
        return NativeA32HostResult{NativeA32HostAction::Wait};
    };
    const auto answer = [&](uint32_t result, uint32_t outAddress, std::string_view name) {
        state.r[0] = result;
        state.r[1] = outAddress;
        event.Name += name;
        event.Detail = size;
        event.Handled = true;
        mSvcEvents.push_back(std::move(event));
        return NativeA32HostResult{NativeA32HostAction::Resume};
    };
    const auto isFree = [](const CtrMemoryRange& range) { return range.State == kCtrMemoryFree; };

    if (kind != kMemoryOperationCommit) {
        // FREE, MAP, UNMAP and PROTECT check their arguments as Azahar's
        // svc.cpp and process.cpp do and answer its errors.
        const char* name = kind == kMemoryOperationFree      ? ":free"
                           : kind == kMemoryOperationMap     ? ":map"
                           : kind == kMemoryOperationUnmap   ? ":unmap"
                           : kind == kMemoryOperationProtect ? ":protect"
                                                             : nullptr;
        if (name == nullptr) {
            return unserved();
        }
        if ((requestedAddress | secondAddress) % kCtrPageSize != 0U) {
            return answer(kResultMisalignedAddress, 0U, name);
        }
        if (size % kCtrPageSize != 0U) {
            return answer(kResultMisalignedSize, 0U, name);
        }
        if ((permissions & 3U) != permissions) {
            return answer(kResultInvalidCombinationKernel, 0U, name);
        }
        const auto map = CtrMemoryMap(memory.Regions(), mMemoryOverrides);
        if (kind == kMemoryOperationFree) {
            const uint64_t end = static_cast<uint64_t>(requestedAddress) + size;
            const bool heap = requestedAddress >= kCtrHeapVirtualAddress && end <= kCtrHeapVirtualEnd;
            const bool linearHeap =
                mConfig.LinearHeapSize != 0U && requestedAddress >= mConfig.LinearHeapBaseAddress &&
                end <= static_cast<uint64_t>(mConfig.LinearHeapBaseAddress) + mConfig.LinearHeapSize;
            if (!heap && !linearHeap) {
                return answer(kResultInvalidAddress, 0U, name);
            }
            const uint32_t committed = heap ? kCtrMemoryPrivate : kCtrMemoryContinuous;
            if (!CtrMemoryAll(map, requestedAddress, size,
                              [&](const CtrMemoryRange& range) { return range.State == committed; })) {
                return answer(kResultInvalidAddressState, 0U, name);
            }
            if (size != 0U) {
                SynchronizePicaAsync(memory);
                AddMemoryOverride({requestedAddress, size, 0U, kCtrMemoryFree});
                auto& commit = mConfig.ResourceCurrentValues[kResourceCommit];
                commit -= std::min<uint64_t>(commit, size);
                if (linearHeap && end == mLinearHeapCursor) {
                    mLinearHeapCursor = requestedAddress;
                }
            }
            return answer(kResultSuccess, requestedAddress, name);
        }
        if (kind == kMemoryOperationProtect) {
            if (!CtrMemoryAll(map, requestedAddress, size,
                              [&](const CtrMemoryRange& range) { return !isFree(range); })) {
                return answer(kResultInvalidAddressState, 0U, name);
            }
            // Recorded for QueryMemory; the host does not enforce it (the SDK
            // takes away access to the source of a mapping it no longer uses).
            for (auto piece : CtrMemoryPieces(map, requestedAddress, size)) {
                piece.Permissions = permissions;
                AddMemoryOverride(piece);
            }
            return answer(kResultSuccess, 0U, name);
        }
        const uint32_t target = requestedAddress;
        const uint32_t source = secondAddress;
        if (source < kCtrHeapVirtualAddress || static_cast<uint64_t>(source) + size > kCtrHeapVirtualEnd) {
            return answer(kResultInvalidAddress, 0U, name);
        }
        if (source - target < size || target - source < size) {
            return answer(kResultInvalidAddressState, 0U, name);
        }
        if (size == 0U) {
            return answer(kResultSuccess, 0U, name);
        }
        if (kind == kMemoryOperationMap) {
            if (!CtrMemoryAll(map, target, size, isFree) ||
                !CtrMemoryAll(map, source, size, [](const CtrMemoryRange& range) {
                    return range.State == kCtrMemoryPrivate && range.Permissions == 3U;
                })) {
                return answer(kResultInvalidAddressState, 0U, name);
            }
            bool reused = false;
            if (!EnsureCtrBacking(memory, target, size, "ctr_alias_", true, mAllocationIndex, reused)) {
                return unserved();
            }
            if (reused) {
                SynchronizePicaAsync(memory);
            }
            if (!CopyCtrPages(memory, source, target, size)) {
                return unserved();
            }
            AddMemoryOverride({source, size, 3U, kCtrMemoryAliased});
            AddMemoryOverride({target, size, permissions, kCtrMemoryAlias});
            mMemoryAliases.push_back({target, source, size});
            return answer(kResultSuccess, 0U, name);
        }
        // UNMAP: the range lies in one mapping, at the same offset in its source.
        const auto alias = std::find_if(mMemoryAliases.begin(), mMemoryAliases.end(), [&](const MemoryAlias& mapped) {
            return target >= mapped.Target &&
                   static_cast<uint64_t>(target) + size <= static_cast<uint64_t>(mapped.Target) + mapped.Size &&
                   source - mapped.Source == target - mapped.Target;
        });
        if (alias == mMemoryAliases.end()) {
            return answer(kResultInvalidAddressState, 0U, name);
        }
        SynchronizePicaAsync(memory);
        if (!CopyCtrPages(memory, target, source, size)) {
            return unserved();
        }
        const MemoryAlias whole = *alias;
        mMemoryAliases.erase(alias);
        if (target > whole.Target) {
            mMemoryAliases.push_back({whole.Target, whole.Source, target - whole.Target});
        }
        const uint64_t cutEnd = static_cast<uint64_t>(target) + size;
        const uint64_t wholeEnd = static_cast<uint64_t>(whole.Target) + whole.Size;
        if (cutEnd < wholeEnd) {
            mMemoryAliases.push_back({static_cast<uint32_t>(cutEnd),
                                      whole.Source + static_cast<uint32_t>(cutEnd - whole.Target),
                                      static_cast<uint32_t>(wholeEnd - cutEnd)});
        }
        AddMemoryOverride({target, size, 0U, kCtrMemoryFree});
        AddMemoryOverride({source, size, permissions, kCtrMemoryPrivate});
        return answer(kResultSuccess, 0U, name);
    }

    if (secondAddress != 0 || size == 0 || size % 0x1000U != 0 ||
        permissions > 3U ||
        (linear ? mConfig.LinearHeapSize : mConfig.HeapSize) == 0) {
        return unserved();
    }
    const uint32_t heapBase =
        linear ? mConfig.LinearHeapBaseAddress : mConfig.HeapBaseAddress;
    const size_t heapSize = linear ? mConfig.LinearHeapSize : mConfig.HeapSize;
    const uint64_t heapEnd = static_cast<uint64_t>(heapBase) + heapSize;
    const uint32_t address =
        linear && requestedAddress == 0 ? mLinearHeapCursor : requestedAddress;
    if (address % 0x1000U != 0 || address < heapBase ||
        (!linear && requestedAddress == 0) ||
        static_cast<uint64_t>(address) + size > heapEnd ||
        mConfig.ResourceCurrentValues[kResourceCommit] + size >
            mConfig.ResourceLimitValues[kResourceCommit]) {
        return unserved();
    }
    // A range freed before keeps its backing: committed again, it is zeroed
    // like new memory.
    bool reused = false;
    if (!CtrMemoryAll(CtrMemoryMap(memory.Regions(), mMemoryOverrides), address, size, isFree) ||
        !EnsureCtrBacking(memory, address, size, linear ? "ctr_linear_heap_" : "ctr_heap_",
                          (permissions & 2U) != 0, mAllocationIndex, reused)) {
        return unserved();
    }
    if (reused) {
        SynchronizePicaAsync(memory);
        if (!ZeroCtrPages(memory, address, size)) {
            return unserved();
        }
        AddMemoryOverride({address, size, permissions, linear ? kCtrMemoryContinuous : kCtrMemoryPrivate});
    }
    if (linear) {
        mLinearHeapCursor = std::max(mLinearHeapCursor, address + size);
    }
    mConfig.ResourceCurrentValues[kResourceCommit] += size;
    state.r[0] = kResultSuccess;
    state.r[1] = address;
    event.Handled = true;
    mSvcEvents.push_back(std::move(event));
    return {NativeA32HostAction::Resume};
}

uint32_t NativeA32CtrHostServices::SharedFontAddress() const noexcept {
    const uint64_t linearEnd =
        static_cast<uint64_t>(mConfig.LinearHeapBaseAddress) + mConfig.LinearHeapSize;
    return linearEnd > kCtrSharedFontAddress ? kCtrExpandedSharedFontAddress
                                             : kCtrSharedFontAddress;
}

std::vector<std::string> ParseCtrSvcTraceRules(std::string_view text) {
    std::vector<std::string> rules;
    size_t start = 0;
    while (start <= text.size()) {
        size_t end = text.find_first_of(",\n", start);
        if (end == std::string_view::npos) end = text.size();
        std::string_view rule = text.substr(start, end - start);
        while (!rule.empty() && (rule.front() == ' ' || rule.front() == '\t')) rule.remove_prefix(1);
        while (!rule.empty() && (rule.back() == ' ' || rule.back() == '\t' || rule.back() == '\r'))
            rule.remove_suffix(1);
        if (!rule.empty() && rule.front() != '#' && rule != "-") rules.emplace_back(rule);
        start = end + 1U;
    }
    return rules;
}

bool CtrSvcTraceMatches(const std::vector<std::string>& rules, std::string_view name) noexcept {
    bool included = false;
    for (const auto& rule : rules) {
        if (rule.front() == '-') {
            if (name.starts_with(std::string_view(rule).substr(1))) return false;
        } else if (name.starts_with(rule)) {
            included = true;
        }
    }
    return included;
}

void NativeA32CtrHostServices::TraceSvcEvent(uint32_t immediate,
                                             const sm3dl::recomp::a32::GuestState& state,
                                             NativeA32Memory& memory, uint32_t threadId,
                                             const std::array<uint32_t, 6>& request) const {
    const auto* event = mSvcEvents.LastEvent();
    if (event == nullptr || !CtrSvcTraceMatches(mConfig.SvcTraceRules, event->Name)) return;
    std::fprintf(stderr, "[svc-trace] thread=%u pc=0x%08x svc=0x%02x %s detail=0x%x r0=0x%08x%s",
                 threadId, state.r[15], immediate, event->Name.c_str(), event->Detail, state.r[0],
                 event->Handled ? "" : " unhandled");
    if (immediate == 0x32U) {
        std::array<uint32_t, 6> response{};
        for (size_t index = 0; index < response.size(); ++index) {
            memory.Read32(state.thread_pointer + 0x80U + static_cast<uint32_t>(index) * 4U, &response[index]);
        }
        std::fprintf(stderr, " request=[%08x %08x %08x %08x %08x %08x] response=[%08x %08x %08x %08x %08x %08x]",
                     request[0], request[1], request[2], request[3], request[4], request[5], response[0],
                     response[1], response[2], response[3], response[4], response[5]);
    }
    std::fputc('\n', stderr);
}

NativeA32HostResult NativeA32CtrHostServices::HandleSvc(
    uint32_t immediate, sm3dl::recomp::a32::GuestState& state,
    NativeA32Memory& memory, NativeA32HostContext& context) {
    if (!mConfig.SvcTraceRules.empty()) {
        // The request words are gone once the handler writes the response.
        std::array<uint32_t, 6> request{};
        if (immediate == 0x32U) {
            for (size_t index = 0; index < request.size(); ++index) {
                memory.Read32(state.thread_pointer + 0x80U + static_cast<uint32_t>(index) * 4U,
                              &request[index]);
            }
        }
        const uint64_t before = mSvcEvents.TotalEventCount();
        auto result = HandleSvcDispatch(immediate, state, memory, context);
        if (mSvcEvents.TotalEventCount() != before) {
            TraceSvcEvent(immediate, state, memory, context.ThreadId, request);
        }
        return result;
    }
    return HandleSvcDispatch(immediate, state, memory, context);
}

NativeA32HostResult NativeA32CtrHostServices::HandleSvcDispatch(
    uint32_t immediate, sm3dl::recomp::a32::GuestState& state,
    NativeA32Memory& memory, NativeA32HostContext& context) {
#if !defined(SM3DL_CTR_HOST_SERVICE_PICA_ONLY)
    // GX worker: what it has finished reaches the guest at its next system
    // call (the interrupt thread then runs before this call's thread goes on).
    // While the worker is actively executing subsequent queued jobs, only pull
    // finished results on wait/yield SVCs so opportunistic mid-frame delivery
    // of a deferred TextureCopy cannot stall Core 0 on WaitIdle().
    if (mConfig.PicaAsync != nullptr && mConfig.PicaAsync->FinishedPending() &&
        (!mConfig.PicaAsync->Busy() || immediate == 0x0AU ||
         immediate == 0x22U || immediate == 0x24U || immediate == 0x25U)) {
        DeliverFinishedPicaJobs(memory);
    }
#endif
    auto result = HandleSvcImpl(immediate, state, memory, context);
    if (result.Action == NativeA32HostAction::Wait) {
        const auto* event = mSvcEvents.LastEvent();
        if (mConfig.StubUnknownServices && immediate == 0x32U && event &&
            !event->Handled) {
            // Service with partial HLE and a command not covered yet: in
            // another title's profile it becomes a logged stub instead of
            // stopping the boot.
            if (const auto sessionType = LookupHandleType(state.r[0]);
                sessionType.has_value() &&
                sessionType->starts_with("client_session:")) {
                NativeA32CtrSvcEvent stubEvent = *event;
                stubEvent.Name += ":no-HLE";
                return HandleStubServiceRequest(
                    state, memory, *sessionType, state.thread_pointer + 0x80U,
                    std::move(stubEvent));
            }
        }
        if (!event || !event->Handled) {
            // Only a registered/intentional wait may park a guest. Unsupported
            // host emulation must produce a named fault, not an orphan waiter.
            std::ostringstream error;
            error << "STARBOARD_HOST_REQUEST_UNSERVED svc=0x" << std::hex << immediate
                  << " pc=0x" << state.r[15] << std::dec << " thread=" << context.ThreadId;
            if (event) error << " request=" << std::quoted(event->Name)
                             << " detail=0x" << std::hex << event->Detail;
            if (immediate == 0x3CU) {
                error << " r0=0x" << std::hex << state.r[0]
                      << " r1=0x" << state.r[1]
                      << " r2=0x" << state.r[2]
                      << " r3=0x" << state.r[3]
                      << " sp=0x" << state.r[13]
                      << " lr=0x" << state.r[14]
                      << " stk=[";
                for (uint32_t i = 0U; i < 12U; ++i) {
                    uint32_t word = 0U;
                    if (!memory.Read32(state.r[13] + i * 4U, &word)) {
                        break;
                    }
                    if (i != 0U) error << ',';
                    error << "0x" << word;
                }
                error << "]";
            }
            std::fprintf(stderr, "%s\n", error.str().c_str());
            return {NativeA32HostAction::Fault, std::nullopt, 0U, error.str()};
        }
    }
    return result;
}

NativeA32HostResult NativeA32CtrHostServices::HandleSvcImpl(
    uint32_t immediate, sm3dl::recomp::a32::GuestState& state,
    NativeA32Memory& memory, NativeA32HostContext& context) {
    static_cast<void>(memory);
    NativeA32CtrSvcEvent event;
    event.Immediate = immediate;
    event.Pc = state.r[15];
    event.ThreadId = context.ThreadId;
    switch (immediate) {
    case 0x01:
        return HandleControlMemory(state, memory, std::move(event));
    case 0x02: {
        event.Name = "QueryMemory";
        event.Detail = state.r[2];
        const auto block =
            QueryCtrMemoryBlock(CtrMemoryMap(memory.Regions(), mMemoryOverrides), state.r[2]);
        if (!block) {
            state.r[0] = kResultInvalidAddress;
            event.Name += ":invalid-address";
        } else {
            state.r[0] = kResultSuccess;
            state.r[1] = block->BaseAddress;
            state.r[2] = block->Size;
            state.r[3] = block->Permissions;
            state.r[4] = block->State;
            state.r[5] = 0U;  // page flags
            event.Name += ":state=" + std::to_string(block->State);
        }
        event.Handled = true;
        mSvcEvents.push_back(std::move(event));
        return {NativeA32HostAction::Resume};
    }
    case 0x08: {
        event.Name = "CreateThread";
        const uint32_t priority = state.r[0];
        const int32_t processorId = static_cast<int32_t>(state.r[4]);
        if (priority > 0x3FU || priority < mConfig.ResourceLimitValues[0] ||
            (processorId < -2 || processorId > 3) ||
            mConfig.ResourceCurrentValues[kResourceThread] >=
                mConfig.ResourceLimitValues[kResourceThread]) {
            mSvcEvents.push_back(std::move(event));
            return {NativeA32HostAction::Wait};
        }
        std::string threadError;
        const auto threadId = context.Process.CreateThread(
            {state.r[1], state.r[2], state.r[3], 0x10U, 0x03C00000U, priority},
            &threadError);
        if (!threadId.has_value()) {
            event.Detail = 1;
            mSvcEvents.push_back(std::move(event));
            return {NativeA32HostAction::Wait};
        }
        state.r[0] = kResultSuccess;
        state.r[1] = CreateHandle("thread", *threadId);
        ++mConfig.ResourceCurrentValues[kResourceThread];
        event.Handled = true;
        event.Detail = *threadId;
        mSvcEvents.push_back(std::move(event));
        return {NativeA32HostAction::Resume};
    }
    case 0x0A: {
        const uint64_t rawNanoseconds =
            static_cast<uint64_t>(state.r[0]) |
            (static_cast<uint64_t>(state.r[1]) << 32U);
        const int64_t nanoseconds = static_cast<int64_t>(rawNanoseconds);
        event.Name = "SleepThread";
        if (nanoseconds > 0) {
            const uint64_t ticks =
                NanosecondsToCtrTicks(static_cast<uint64_t>(nanoseconds));
            const uint64_t wakeTick =
                ticks > std::numeric_limits<uint64_t>::max() - mSystemTicks
                    ? std::numeric_limits<uint64_t>::max()
                    : mSystemTicks + ticks;
            std::erase_if(mSleepWaiters, [&](const SleepWaiter& waiter) {
                return waiter.Process == &context.Process &&
                       waiter.ThreadId == context.ThreadId;
            });
            mSleepWaiters.push_back(
                {&context.Process, context.ThreadId, wakeTick});
            event.Name += ":nanoseconds=" + std::to_string(nanoseconds) +
                          ":ticks=" + std::to_string(ticks) +
                          ":wake=" + std::to_string(wakeTick);
            event.Detail = static_cast<uint32_t>(ticks);
            event.Handled = true;
            mSvcEvents.push_back(std::move(event));
            return {NativeA32HostAction::Wait};
        }
        if (nanoseconds == -1) {
            event.Name += ":infinite";
            event.Handled = true;
            mSvcEvents.push_back(std::move(event));
            return {NativeA32HostAction::Wait};
        } else {
            event.Name += ":yield=" + std::to_string(nanoseconds);
            // Another ready thread of the same priority runs first.
            context.Process.YieldThread(context.ThreadId);
        }
        event.Handled = true;
        mSvcEvents.push_back(std::move(event));
        return {NativeA32HostAction::Resume};
    }
    case 0x09:
        event.Name = "ExitThread";
        event.Handled = true;
        if (mConfig.ResourceCurrentValues[kResourceThread] > 0) {
            --mConfig.ResourceCurrentValues[kResourceThread];
        }
        // The kernel releases the mutexes of a thread that exits (Azahar's
        // ReleaseThreadMutexes) and a waiter takes them, unblocking any
        // worker waiting on a mutex an exited thread held.
        for (const auto& record : mHandles) {
            if (record.Object && record.Object->Type.starts_with("mutex:") &&
                record.Object->OwnerThreadId == context.ThreadId) {
                record.Object->OwnerThreadId.reset();
                record.Object->RecursionCount = 0;
                record.Object->AvailableCount = 1;
            }
        }
        WakeSynchronizationWaiters();
        mSvcEvents.push_back(std::move(event));
        return {NativeA32HostAction::Terminate};
    case 0x14: {
        event.Name = "ReleaseMutex";
        const auto* record = LookupHandle(state.r[0]);
        if (record == nullptr || !record->Object->Type.starts_with("mutex:") ||
            record->Object->OwnerThreadId != context.ThreadId ||
            record->Object->RecursionCount == 0) {
            mSvcEvents.push_back(std::move(event));
            return {NativeA32HostAction::Wait};
        }
        --record->Object->RecursionCount;
        if (record->Object->RecursionCount == 0) {
            record->Object->OwnerThreadId.reset();
            record->Object->AvailableCount = 1;
            WakeSynchronizationWaiters();
        }
        state.r[0] = kResultSuccess;
        event.Handled = true;
        mSvcEvents.push_back(std::move(event));
        return {NativeA32HostAction::Resume};
    }
    case 0x17: {
        event.Name = "CreateEvent";
        const uint32_t resetType = state.r[1];
        if (resetType > 2U || mConfig.ResourceCurrentValues[kResourceEvent] >=
                                  mConfig.ResourceLimitValues[kResourceEvent]) {
            mSvcEvents.push_back(std::move(event));
            return {NativeA32HostAction::Wait};
        }
        auto object = std::make_shared<KernelObject>();
        object->Type = "event:guest";
        object->ResetType = resetType;
        state.r[0] = kResultSuccess;
        state.r[1] = CreateHandle(object);
        ++mConfig.ResourceCurrentValues[kResourceEvent];
        event.Handled = true;
        event.Detail = resetType;
        mSvcEvents.push_back(std::move(event));
        return {NativeA32HostAction::Resume};
    }
    case 0x18:
    case 0x19: {
        const bool signal = immediate == 0x18;
        event.Name = signal ? "SignalEvent" : "ClearEvent";
        const auto* record = LookupHandle(state.r[0]);
        if (record == nullptr || !record->Object->Type.starts_with("event:")) {
            mSvcEvents.push_back(std::move(event));
            return {NativeA32HostAction::Wait};
        }
        record->Object->AvailableCount = signal ? 1 : 0;
        if (signal) {
            WakeSynchronizationWaiters();
        }
        state.r[0] = kResultSuccess;
        event.Handled = true;
        mSvcEvents.push_back(std::move(event));
        return {NativeA32HostAction::Resume};
    }
    case 0x1E: {
        // CreateMemoryBlock(other r0, address r1, size r2, my r3) -> handle r1.
        // Super Mario 3D Land shares a page of its own .bss; the HLE services
        // read guest memory directly, so the block only records the region.
        // Address 0 (kernel-allocated block) is not supported yet.
        event.Name = "CreateMemoryBlock";
        const uint32_t address = state.r[1];
        const uint32_t size = state.r[2];
        event.Detail = address;
        if (address == 0 || (address & 0xFFFU) != 0 || size == 0 ||
            (size & 0xFFFU) != 0 || !memory.IsMapped(address, size)) {
            mSvcEvents.push_back(std::move(event));
            return {NativeA32HostAction::Wait};
        }
        auto block = std::make_shared<KernelObject>();
        block->Type = "shared_memory:application";
        block->FileSize = size;
        block->MappedAddress = address;
        state.r[0] = kResultSuccess;
        state.r[1] = CreateHandle(block);
        event.Handled = true;
        mSvcEvents.push_back(std::move(event));
        return {NativeA32HostAction::Resume};
    }
    case 0x1F: {
        event.Name = "MapMemoryBlock";
        const HandleRecord* memoryBlock = LookupHandle(state.r[0]);
        // Address 0: the kernel picks the address of the block's own memory.
        // The shared font lives at the address APT:GetSharedFont returns (its
        // pointers are relocated there); some titles map it this way.
        const bool kernelAddress = state.r[1] == 0U;
        const bool fontBlock = memoryBlock != nullptr && memoryBlock->Object->Type == "shared_memory:apt_font";
        const uint32_t sharedFontAddr = SharedFontAddress();
        const uint32_t address = kernelAddress && fontBlock ? sharedFontAddr : state.r[1];
        const uint32_t permissions = state.r[2];
        const uint32_t otherPermissions = state.r[3];
        // Library applet block (APT): it comes from the heap, so Azahar
        // requires other_permissions other than DontCare; size 0 (no
        // capture) maps nothing and succeeds.
        const bool appletBlock = memoryBlock != nullptr &&
                                 memoryBlock->Object->Type == "shared_memory:applet_capture";
        if (appletBlock && memoryBlock->Object->FileSize == 0 &&
            (permissions & ~3U) == 0 && permissions != 0 && otherPermissions != 0x10000000U) {
            state.r[0] = kResultSuccess;
            event.Name += ":applet-capture-empty";
            event.Handled = true;
            mSvcEvents.push_back(std::move(event));
            return {NativeA32HostAction::Resume};
        }
        if (kernelAddress && !fontBlock) {
            event.Name += ":kernel-chosen-address-unsupported";
            mSvcEvents.push_back(std::move(event));
            return {NativeA32HostAction::Wait};
        }
        if (memoryBlock == nullptr ||
            !memoryBlock->Object->Type.starts_with("shared_memory:") ||
            memoryBlock->Object->FileSize == 0 ||
            memoryBlock->Object->FileSize > SIZE_MAX ||
            memoryBlock->Object->MappedAddress.has_value() ||
            (address & 0xFFFU) != 0 || (permissions & ~7U) != 0 ||
            permissions == 0 ||
            (appletBlock ? otherPermissions == 0x10000000U || (permissions & ~otherPermissions) != 0
                         : otherPermissions != 0x10000000U)) {
            mSvcEvents.push_back(std::move(event));
            return {NativeA32HostAction::Wait};
        }
        // APT:GetSharedFont: the block starts with the replacement font,
        // relocated to the address that APT returned (as on the console).
        std::vector<uint8_t> initialBytes;
        if (memoryBlock->Object->Type == "shared_memory:apt_font" &&
            !BuildCtrSharedFontMemory(sharedFontAddr, &initialBytes)) {
            event.Name += ":shared-font-unavailable";
            mSvcEvents.push_back(std::move(event));
            return {NativeA32HostAction::Wait};
        }
        const auto dormant = std::find_if(
            mDormantMappings.begin(), mDormantMappings.end(), [&](const DormantMapping& mapping) {
                return mapping.Address == address && mapping.Size == memoryBlock->Object->FileSize;
            });
        if (dormant != mDormantMappings.end()) {
            // The same block keeps its bytes; another block starts from zero
            // (and its initial image), as a fresh mapping would.
            if (dormant->Object.lock() != memoryBlock->Object) {
                SynchronizePicaAsync(memory);
                std::vector<uint8_t> bytes(static_cast<size_t>(memoryBlock->Object->FileSize), 0U);
                std::copy(initialBytes.begin(), initialBytes.end(), bytes.begin());
                if (!memory.WriteBytes(address, bytes)) {
                    event.Name += ":dormant-unwritable";
                    mSvcEvents.push_back(std::move(event));
                    return {NativeA32HostAction::Wait};
                }
            }
            mDormantMappings.erase(dormant);
            AddMemoryOverride({address, CtrPageAlignedSize(memoryBlock->Object->FileSize), permissions,
                               kCtrMemoryShared});
            memoryBlock->Object->MappedAddress = address;
            state.r[0] = kResultSuccess;
            event.Name += ":reused";
            event.Detail = address;
            event.Handled = true;
            mSvcEvents.push_back(std::move(event));
            return {NativeA32HostAction::Resume};
        }
        std::string mapError;
        if (!memory.MapRegion(
                {memoryBlock->Object->Type,
                 address,
                 static_cast<size_t>(memoryBlock->Object->FileSize),
                 (permissions & 2U) != 0,
                 (permissions & 4U) != 0,
                 initialBytes},
                &mapError)) {
            event.Name += ":" + mapError;
            mSvcEvents.push_back(std::move(event));
            return {NativeA32HostAction::Wait};
        }
        memoryBlock->Object->MappedAddress = address;
        state.r[0] = kResultSuccess;
        event.Detail = address;
        event.Handled = true;
        mSvcEvents.push_back(std::move(event));
        return {NativeA32HostAction::Resume};
    }
    case 0x20: {
        // UnmapMemoryBlock: a shared block mapped at this address leaves its
        // region dormant (guest memory does not drop regions; MapMemoryBlock
        // reuses it); the empty library-applet capture block was never mapped
        // (Azahar unmaps a range of size 0 with success). Anything else is a
        // named failure.
        event.Name = "UnmapMemoryBlock";
        const HandleRecord* memoryBlock = LookupHandle(state.r[0]);
        event.Detail = state.r[1];
        const bool mappedHere = memoryBlock != nullptr &&
                                memoryBlock->Object->Type.starts_with("shared_memory:") &&
                                memoryBlock->Object->Type != "shared_memory:application" &&
                                memoryBlock->Object->MappedAddress == state.r[1];
        if (mappedHere) {
            SynchronizePicaAsync(memory);
            mDormantMappings.push_back(
                {state.r[1], memoryBlock->Object->FileSize, memoryBlock->Object});
            // QueryMemory lists the dormant range as free, as after an unmap.
            AddMemoryOverride({state.r[1], CtrPageAlignedSize(memoryBlock->Object->FileSize), 0U,
                               kCtrMemoryFree});
            memoryBlock->Object->MappedAddress.reset();
            state.r[0] = kResultSuccess;
            event.Name += ":dormant";
            event.Handled = true;
            mSvcEvents.push_back(std::move(event));
            return {NativeA32HostAction::Resume};
        }
        if (memoryBlock == nullptr ||
            memoryBlock->Object->Type != "shared_memory:applet_capture" ||
            memoryBlock->Object->FileSize != 0) {
            event.Name += ":unsupported";
            mSvcEvents.push_back(std::move(event));
            return {NativeA32HostAction::Wait};
        }
        state.r[0] = kResultSuccess;
        event.Name += ":applet-capture-empty";
        event.Handled = true;
        mSvcEvents.push_back(std::move(event));
        return {NativeA32HostAction::Resume};
    }
    case 0x21:
        event.Handled = true;
        event.Name = "CreateAddressArbiter";
        state.r[0] = kResultSuccess;
        state.r[1] = CreateHandle("address_arbiter");
        ++mConfig.ResourceCurrentValues[kResourceAddressArbiter];
        mSvcEvents.push_back(std::move(event));
        return {NativeA32HostAction::Resume};
    case 0x22: {
        const auto* record = LookupHandle(state.r[0]);
        const uint32_t address = state.r[1];
        const uint32_t type = state.r[2];
        const int32_t value = static_cast<int32_t>(state.r[3]);
        event.Detail = type;
        char nameBuf[80];
        const int nameLen = std::snprintf(
            nameBuf, sizeof(nameBuf),
            "ArbitrateAddress:address=0x%08x:type=%u:value=%d",
            address, type, value);
        if (nameLen > 0) {
            event.Name.assign(nameBuf, static_cast<size_t>(nameLen));
        }
        if (record == nullptr ||
            record->Object->Kind != KernelObjectKind::AddressArbiter ||
            type > 4U || !memory.IsMapped(address, sizeof(uint32_t))) {
            mSvcEvents.push_back(std::move(event));
            return {NativeA32HostAction::Wait};
        }
        if (type == 0U) {
            if (!mArbiterWaiters.empty()) {
                std::vector<size_t> matches;
                for (size_t index = 0; index < mArbiterWaiters.size(); ++index) {
                    const auto& waiter = mArbiterWaiters[index];
                    if (waiter.Arbiter == record->Object &&
                        waiter.Address == address) {
                        matches.push_back(index);
                    }
                }
                const size_t wakeCount =
                    value < 0
                        ? matches.size()
                        : std::min(matches.size(), static_cast<size_t>(value));
                for (size_t count = 0; count < wakeCount; ++count) {
                    auto selected = std::min_element(
                        matches.begin(), matches.end(),
                        [&](size_t lhs, size_t rhs) {
                            const auto lhsPriority =
                                mArbiterWaiters[lhs]
                                    .Process
                                    ->ThreadPriority(mArbiterWaiters[lhs].ThreadId)
                                    .value_or(UINT32_MAX);
                            const auto rhsPriority =
                                mArbiterWaiters[rhs]
                                    .Process
                                    ->ThreadPriority(mArbiterWaiters[rhs].ThreadId)
                                    .value_or(UINT32_MAX);
                            return lhsPriority < rhsPriority;
                        });
                    const size_t index = *selected;
                    auto waiter = mArbiterWaiters[index];
                    if (auto* waiterState =
                            waiter.Process->ThreadState(waiter.ThreadId)) {
                        waiterState->r[0] = kResultSuccess;
                        waiter.Process->ResumeThread(waiter.ThreadId);
                    }
                    matches.erase(selected);
                    mArbiterWaiters.erase(mArbiterWaiters.begin() + index);
                    for (auto& remaining : matches) {
                        if (remaining > index) {
                            --remaining;
                        }
                    }
                }
            }
            state.r[0] = kResultSuccess;
            event.Handled = true;
            mSvcEvents.push_back(std::move(event));
            return {NativeA32HostAction::Resume};
        }

        uint32_t memoryValueRaw = 0;
        if (!memory.Read32(address, &memoryValueRaw)) {
            mSvcEvents.push_back(std::move(event));
            return {NativeA32HostAction::Wait};
        }
        const int32_t memoryValue = static_cast<int32_t>(memoryValueRaw);
        if (memoryValue < value) {
            if ((type == 2U || type == 4U) &&
                !memory.Write32(address,
                                static_cast<uint32_t>(memoryValue - 1))) {
                mSvcEvents.push_back(std::move(event));
                return {NativeA32HostAction::Wait};
            }
            mArbiterWaiters.push_back(
                {record->Object, &context.Process, context.ThreadId, address});
            event.Handled = true;
            mSvcEvents.push_back(std::move(event));
            return {NativeA32HostAction::Wait};
        }
        state.r[0] = kResultSuccess;
        event.Handled = true;
        mSvcEvents.push_back(std::move(event));
        return {NativeA32HostAction::Resume};
    }
    case 0x23:
        event.Name = "CloseHandle";
        event.Handled = CloseHandle(state.r[0]);
        if (!event.Handled) {
            mSvcEvents.push_back(std::move(event));
            return {NativeA32HostAction::Wait};
        }
        if (!mKernelTimers.empty()) {
            // Timer with no handle and no wait: the kernel destroys it.
            std::erase_if(mKernelTimers, [this](const auto& timer) {
                if (timer.use_count() != 1) {
                    return false;
                }
                ReleaseObjectResource(*timer);
                return true;
            });
        }
        state.r[0] = kResultSuccess;
        mSvcEvents.push_back(std::move(event));
        return {NativeA32HostAction::Resume};
    case 0x24:
    case 0x25:
        return HandleWaitSynchronization(immediate, state, memory, context,
                                         std::move(event));
    case 0x13:
    case 0x15:
    case 0x16:
    case 0x1A:
    case 0x1B:
    case 0x1C:
    case 0x1D:
        return HandleKernelSyncObjectSvc(immediate, state, context,
                                         std::move(event));
    case 0x0B:
    case 0x35:
    case 0x37: {
        // GetThreadPriority / GetProcessId / GetThreadId(out r1, handle r1).
        event.Name = immediate == 0x0BU   ? "GetThreadPriority"
                     : immediate == 0x35U ? "GetProcessId"
                                          : "GetThreadId";
        const uint32_t handle = state.r[1];
        std::optional<uint32_t> threadId;
        if (handle == kCurrentThreadHandle) {
            threadId = context.ThreadId;
        } else if (const auto* record = LookupHandle(handle);
                   record != nullptr && record->Object->Type == "thread") {
            threadId = record->Object->ThreadId;
        }
        if (immediate == 0x35U) {
            if (handle != kCurrentProcessHandle && !IsHandleType(handle, "process")) {
                mSvcEvents.push_back(std::move(event));
                return {NativeA32HostAction::Wait};
            }
            // A single process; the id is that of the first application process.
            state.r[0] = kResultSuccess;
            state.r[1] = kApplicationProcessId;
        } else {
            const auto priority =
                threadId.has_value()
                    ? context.Process.ThreadPriority(*threadId)
                    : std::nullopt;
            if (!threadId.has_value() ||
                (immediate == 0x0BU && !priority.has_value())) {
                mSvcEvents.push_back(std::move(event));
                return {NativeA32HostAction::Wait};
            }
            state.r[0] = kResultSuccess;
            state.r[1] = immediate == 0x0BU ? *priority
                                            : kFirstThreadId + *threadId;
        }
        event.Handled = true;
        event.Detail = state.r[1];
        mSvcEvents.push_back(std::move(event));
        return {NativeA32HostAction::Resume};
    }
    case 0x0C: {
        // SetThreadPriority(handle r0, priority r1); 0x18-0x3F as in the
        // kernel, 0..0x3F accepted (the kernel only checks the resource limit).
        event.Name = "SetThreadPriority";
        const uint32_t handle = state.r[0];
        const uint32_t priority = state.r[1];
        std::optional<uint32_t> threadId;
        if (handle == kCurrentThreadHandle) {
            threadId = context.ThreadId;
        } else if (const auto* record = LookupHandle(handle);
                   record != nullptr && record->Object->Type == "thread") {
            threadId = record->Object->ThreadId;
        }
        if (!threadId.has_value()) {
            mSvcEvents.push_back(std::move(event));
            return {NativeA32HostAction::Wait};
        }
        if (priority > 0x3FU) {
            state.r[0] = 0xE0E01BFDU;  // ERR_OUT_OF_RANGE
        } else if (!context.Process.SetThreadPriority(*threadId, priority)) {
            mSvcEvents.push_back(std::move(event));
            return {NativeA32HostAction::Wait};
        } else {
            state.r[0] = kResultSuccess;
        }
        event.Handled = true;
        event.Detail = priority;
        mSvcEvents.push_back(std::move(event));
        return {NativeA32HostAction::Resume};
    }
    case 0x27:
        event.Name = "DuplicateHandle";
        if (state.r[1] != kCurrentThreadHandle) {
            event.Handled = false;
            mSvcEvents.push_back(std::move(event));
            return {NativeA32HostAction::Wait};
        }
        state.r[0] = kResultSuccess;
        state.r[1] = CreateHandle("thread", context.ThreadId);
        event.Handled = true;
        mSvcEvents.push_back(std::move(event));
        return {NativeA32HostAction::Resume};
    case 0x28:
        event.Name = "GetSystemTick";
        event.Handled = true;
        // nn::fnd::DateTime::GetNow pairs this tick with the shared-page
        // RTC it reads next; publish the date at the same tick. A process
        // without the shared page (unit fixtures) simply has no RTC.
        RefreshSharedPageDateTime(memory);
        state.r[0] = static_cast<uint32_t>(mSystemTicks);
        state.r[1] = static_cast<uint32_t>(mSystemTicks >> 32U);
        mSvcEvents.push_back(std::move(event));
        return {NativeA32HostAction::Resume};
    case 0x2D: {
        const auto portName = ReadGuestCString(memory, state.r[1], 11);
        event.Name = portName.has_value() ? "ConnectToPort:" + *portName
                                          : "ConnectToPort";
        // err:f: where a title reports a fatal error (HandleErrfRequest).
        if (!portName.has_value() || (*portName != "srv:" && *portName != "err:f")) {
            mSvcEvents.push_back(std::move(event));
            return {NativeA32HostAction::Wait};
        }
        state.r[0] = kResultSuccess;
        state.r[1] = CreateHandle("client_session:" + *portName);
        event.Handled = true;
        mSvcEvents.push_back(std::move(event));
        return {NativeA32HostAction::Resume};
    }
    case 0x32: {
        const auto* sessionRecord = LookupHandle(state.r[0]);
        const std::shared_ptr<KernelObject> sessionObj =
            sessionRecord != nullptr ? sessionRecord->Object : nullptr;
        const bool isClientSession =
            sessionObj != nullptr &&
            sessionObj->Kind == KernelObjectKind::ClientSession;
        if (isClientSession) {
            const std::string& fullType = sessionObj->Type;
            event.Name.reserve(16U + (fullType.size() - 15U) + 24U);
            event.Name.assign("SendSyncRequest:", 16U);
            event.Name.append(fullType.data() + 15U, fullType.size() - 15U);
        } else {
            event.Name = "SendSyncRequest";
        }
        const uint32_t commandBuffer = state.thread_pointer + 0x80U;
        const bool headerReadable = state.thread_pointer <= UINT32_MAX - 0x80U &&
                                    memory.Read32(commandBuffer, &event.Detail);
        if (!isClientSession) {
            const std::optional<std::string> sessionType =
                sessionObj != nullptr ? std::optional<std::string>(sessionObj->Type)
                                      : std::nullopt;
            return FailFsRequest(state, memory, state.thread_pointer + 0x80U,
                                 sessionType, event, kInvalidSessionHandle, "invalid-session");
        }
        if (!headerReadable) {
            const std::optional<std::string> sessionType(sessionObj->Type);
            return FailFsRequest(state, memory, state.thread_pointer + 0x80U,
                                 sessionType, event, kInvalidBufferDescriptor, "unreadable-header");
        }
        switch (sessionObj->Service) {
        case KernelServiceKind::GspGpu:
            return HandleGspRequest(state, memory, context,
                                    commandBuffer, std::move(event));
        case KernelServiceKind::DspDsp:
            return HandleDspRequest(state, memory, context,
                                    commandBuffer, std::move(event));
        case KernelServiceKind::HidUser:
            return HandleHidRequest(state, memory, context,
                                    commandBuffer, std::move(event));
        case KernelServiceKind::FileSession: {
            const std::optional<std::string> sessionType(sessionObj->Type);
            return HandleRomFsRequest(state, memory, context, sessionType,
                                      commandBuffer, std::move(event));
        }
        case KernelServiceKind::FsUser: {
            const std::optional<std::string> sessionType(sessionObj->Type);
            return HandleFsRequest(state, memory, context, sessionType,
                                   commandBuffer, std::move(event));
        }
        case KernelServiceKind::AptU: {
            const std::optional<std::string> sessionType(sessionObj->Type);
            return HandleAptRequest(state, memory, context, sessionType,
                                    commandBuffer, std::move(event));
        }
        case KernelServiceKind::IrRst: {
            const std::optional<std::string> sessionType(sessionObj->Type);
            return HandleIrRstRequest(state, memory, context, sessionType,
                                      commandBuffer, std::move(event));
        }
        case KernelServiceKind::IrUser: {
            const std::optional<std::string> sessionType(sessionObj->Type);
            return HandleIrUserRequest(state, memory, context, sessionType,
                                       commandBuffer, std::move(event));
        }
        case KernelServiceKind::Y2rU: {
            const std::optional<std::string> sessionType(sessionObj->Type);
            return HandleY2rRequest(state, memory, context, sessionType,
                                    commandBuffer, std::move(event));
        }
        case KernelServiceKind::CfgU: {
            const std::optional<std::string> sessionType(sessionObj->Type);
            return HandleCfgRequest(state, memory, context, sessionType,
                                    commandBuffer, std::move(event));
        }
        case KernelServiceKind::PtmU:
            return HandlePtmRequest(state, memory, commandBuffer, std::move(event));
        case KernelServiceKind::Frd:
            return HandleFrdRequest(state, memory, commandBuffer, std::move(event));
        case KernelServiceKind::NdmU: {
            const std::optional<std::string> sessionType(sessionObj->Type);
            return HandleNdmRequest(state, memory, context, sessionType,
                                    commandBuffer, std::move(event));
        }
        case KernelServiceKind::Errf:
            return HandleErrfRequest(state, memory, commandBuffer, std::move(event));
        case KernelServiceKind::FsDirectory: {
            const std::optional<std::string> sessionType(sessionObj->Type);
            return HandleDirectoryRequest(state, memory, sessionType,
                                          commandBuffer, std::move(event));
        }
        case KernelServiceKind::Stub:
            return HandleStubServiceRequest(state, memory, sessionObj->Type,
                                            commandBuffer, std::move(event));
        case KernelServiceKind::Srv:
            break;
        default:
            mSvcEvents.push_back(std::move(event));
            return {NativeA32HostAction::Wait};
        }
        if (event.Detail == kSrvRegisterClientRequest &&
            memory.Write32(commandBuffer, kSrvRegisterClientResponse) &&
            memory.Write32(commandBuffer + 4U, kResultSuccess)) {
            state.r[0] = kResultSuccess;
            event.Handled = true;
            mSvcEvents.push_back(std::move(event));
            return {NativeA32HostAction::Resume};
        }
        if (event.Detail == kSrvEnableNotificationRequest &&
            mConfig.ResourceCurrentValues[kResourceSemaphore] <
                mConfig.ResourceLimitValues[kResourceSemaphore]) {
            const uint32_t semaphore =
                CreateHandle("semaphore:srv_notification");
            if (memory.Write32(commandBuffer, kSrvEnableNotificationResponse) &&
                memory.Write32(commandBuffer + 4U, kResultSuccess) &&
                memory.Write32(commandBuffer + 8U, kCopyHandleDescriptor) &&
                memory.Write32(commandBuffer + 12U, semaphore)) {
                ++mConfig.ResourceCurrentValues[kResourceSemaphore];
                state.r[0] = kResultSuccess;
                event.Handled = true;
                mSvcEvents.push_back(std::move(event));
                return {NativeA32HostAction::Resume};
            }
        }
        uint32_t notification = 0;
        if ((event.Detail == kSrvSubscribeRequest || event.Detail == kSrvUnsubscribeRequest) &&
            memory.Read32(commandBuffer + 4U, &notification) &&
            memory.Write32(commandBuffer, event.Detail) &&
            memory.Write32(commandBuffer + 4U, kResultSuccess)) {
            state.r[0] = kResultSuccess;
            event.Name += event.Detail == kSrvSubscribeRequest ? ":Subscribe:0x" : ":Unsubscribe:0x";
            AppendHex8(event.Name, notification);
            event.Handled = true;
            mSvcEvents.push_back(std::move(event));
            return {NativeA32HostAction::Resume};
        }
        if (event.Detail == kSrvGetServiceHandleRequest) {
            uint32_t nameLow = 0;
            uint32_t nameHigh = 0;
            uint32_t nameLength = 0;
            if (memory.Read32(commandBuffer + 4U, &nameLow) &&
                memory.Read32(commandBuffer + 8U, &nameHigh) &&
                memory.Read32(commandBuffer + 12U, &nameLength) &&
                nameLength <= 8U) {
                std::array<char, 8> bytes{};
                for (size_t index = 0; index < 4; ++index) {
                    bytes[index] = static_cast<char>(nameLow >> (index * 8U));
                    bytes[index + 4U] =
                        static_cast<char>(nameHigh >> (index * 8U));
                }
                event.Name += ":GetServiceHandle:" +
                              std::string(bytes.data(), nameLength);
                const std::string serviceName(bytes.data(), nameLength);
                const bool isAptAlias =
                    serviceName == "APT:U" || serviceName == "APT:A" || serviceName == "APT:S";
                if (isAptAlias || serviceName == "fs:USER" ||
                    serviceName == "gsp::Gpu" || serviceName == "dsp::DSP" ||
                    serviceName == "cfg:u" || serviceName == "hid:USER" ||
                    serviceName == "ir:rst" || serviceName == "ir:USER" ||
                    serviceName == "ndm:u" || serviceName == "y2r:u" ||
                    serviceName == "frd:u" || serviceName == "frd:a" ||
                    serviceName == "ptm:u") {
                    const uint32_t session = CreateHandle(
                        isAptAlias ? "client_session:APT:U" : ("client_session:" + serviceName));
                    if (memory.Write32(commandBuffer,
                                       kSrvGetServiceHandleResponse) &&
                        memory.Write32(commandBuffer + 4U, kResultSuccess) &&
                        memory.Write32(commandBuffer + 8U,
                                       kMoveHandleDescriptor) &&
                        memory.Write32(commandBuffer + 12U, session)) {
                        state.r[0] = kResultSuccess;
                        event.Handled = true;
                        mSvcEvents.push_back(std::move(event));
                        return {NativeA32HostAction::Resume};
                    }
                } else if (mConfig.StubUnknownServices &&
                           !serviceName.empty()) {
                    // A service without HLE: a stub session that logs each command.
                    const uint32_t session =
                        CreateHandle("client_session:stub:" + serviceName);
                    std::fprintf(stderr,
                                 "[ctr-host] srv:GetServiceHandle(\"%s\"): "
                                 "service without HLE -> stub session 0x%08x "
                                 "(pc=0x%08x thread=%u)\n",
                                 serviceName.c_str(), session, event.Pc,
                                 event.ThreadId);
                    if (memory.Write32(commandBuffer,
                                       kSrvGetServiceHandleResponse) &&
                        memory.Write32(commandBuffer + 4U, kResultSuccess) &&
                        memory.Write32(commandBuffer + 8U,
                                       kMoveHandleDescriptor) &&
                        memory.Write32(commandBuffer + 12U, session)) {
                        state.r[0] = kResultSuccess;
                        event.Name += ":stub";
                        event.Handled = true;
                        mSvcEvents.push_back(std::move(event));
                        return {NativeA32HostAction::Resume};
                    }
                } else {
                    std::fprintf(stderr,
                                 "[ctr-host] srv:GetServiceHandle(\"%s\"): "
                                 "service without HLE (pc=0x%08x thread=%u)\n",
                                 serviceName.c_str(), event.Pc,
                                 event.ThreadId);
                }
            }
        }
        if (mConfig.StubUnknownServices) {
            // Other srv commands: (Subscribe, ReceiveNotification...).
            return HandleStubServiceRequest(state, memory, sessionObj->Type,
                                            commandBuffer, std::move(event));
        }
        mSvcEvents.push_back(std::move(event));
        return {NativeA32HostAction::Wait};
    }
    case 0x29: {
        // GetHandleInfo (Azahar svc.cpp): type 0 is the tick the process was
        // created at, which is tick 0 here, since the host's clock starts with
        // the process. Nintendo's SDK reads it with the current-process handle.
        event.Name = "GetHandleInfo";
        event.Detail = state.r[2];
        const uint32_t handle = state.r[1];
        const bool currentProcess = handle == kCurrentProcessHandle;
        uint64_t value = 0U;
        if (!currentProcess && handle != kCurrentThreadHandle && LookupHandle(handle) == nullptr) {
            state.r[0] = kResultInvalidHandleKernel;
        } else if (state.r[2] == 0U || state.r[2] == 2U || state.r[2] == 0x32107U) {
            state.r[0] = kResultSuccess;
        } else if (state.r[2] == 1U) {
            state.r[0] = kResultSuccess;
            value = 1U;  // reference count: the handle itself
        } else {
            state.r[0] = kResultInvalidEnumValueKernel;
        }
        if (state.r[0] == kResultSuccess) {
            state.r[1] = static_cast<uint32_t>(value);
            state.r[2] = static_cast<uint32_t>(value >> 32U);
        }
        event.Handled = true;
        mSvcEvents.push_back(std::move(event));
        return {NativeA32HostAction::Resume};
    }
    case 0x2B: {
        // GetProcessInfo (Azahar svc.cpp) on the current process. Type 20 is
        // the offset from a linear-heap address to its physical address, which
        // the SDK adds to build GPU addresses.
        event.Name = "GetProcessInfo";
        event.Detail = state.r[2];
        if (state.r[1] != kCurrentProcessHandle) {
            mSvcEvents.push_back(std::move(event));
            return {NativeA32HostAction::Wait};
        }
        const uint32_t type = state.r[2];
        int64_t value = 0;
        state.r[0] = kResultSuccess;
        if (type == 0U || type == 2U) {
            // memory used: what the commit resource counts (code, data, heaps)
            value = static_cast<int64_t>(mConfig.ResourceCurrentValues[kResourceCommit]);
        } else if (type == 20U) {
            value = static_cast<int64_t>(kCtrFcramPhysicalAddress) -
                    static_cast<int64_t>(mConfig.LinearHeapBaseAddress);
        } else if (type >= 21U && type <= 23U) {
            state.r[0] = kResultNotImplementedOs;  // QTM memory, as Azahar
        } else if (type > 8U) {
            state.r[0] = kResultInvalidEnumValueKernel;
        }  // types 1 and 3-8 (handle and thread counts) are valid and read 0, as in Azahar
        if (state.r[0] == kResultSuccess) {
            state.r[1] = static_cast<uint32_t>(static_cast<uint64_t>(value));
            state.r[2] = static_cast<uint32_t>(static_cast<uint64_t>(value) >> 32U);
        }
        event.Handled = true;
        mSvcEvents.push_back(std::move(event));
        return {NativeA32HostAction::Resume};
    }
    case 0x33: {
        // OpenProcess(out r1, processId r1). Only the single application process exists.
        event.Name = "OpenProcess";
        const uint32_t processId = state.r[1];
        event.Detail = processId;
        event.Handled = true;
        if (processId != kApplicationProcessId) {
            state.r[0] = kResultOutOfRangeKernel;
            state.r[1] = 0U;
        } else {
            state.r[0] = kResultSuccess;
            state.r[1] = CreateHandle("process");
        }
        mSvcEvents.push_back(std::move(event));
        return {NativeA32HostAction::Resume};
    }
    case 0x3D: {
        // OutputDebugString(const char* str r0, s32 size r1).
        // Used by guest code and mod patches for diagnostic debug output.
        event.Name = "OutputDebugString";
        const uint32_t strAddr = state.r[0];
        const int32_t rawLen = static_cast<int32_t>(state.r[1]);
        event.Detail = static_cast<uint32_t>(rawLen > 0 ? rawLen : 0);
        if (rawLen > 0 && strAddr != 0U) {
            static std::atomic<uint32_t> sDebugStringCount{0U};
            if (sDebugStringCount.load(std::memory_order_relaxed) < 64U &&
                sDebugStringCount.fetch_add(1U, std::memory_order_relaxed) < 64U) {
                const size_t copyLen =
                    std::min<size_t>(static_cast<size_t>(rawLen), 255U);
                std::array<uint8_t, 256U> raw{};
                if (memory.ReadBytes(strAddr, std::span<uint8_t>(raw.data(), copyLen))) {
                    char clean[256U];
                    size_t outLen = 0U;
                    for (size_t i = 0U; i < copyLen; ++i) {
                        const uint8_t ch = raw[i];
                        if (ch == 0U) {
                            break;
                        }
                        clean[outLen++] = (ch >= 0x20U && ch <= 0x7EU) ? static_cast<char>(ch) : ' ';
                    }
                    clean[outLen] = '\0';
                    if (outLen > 0U) {
                        std::fprintf(stderr, "SM3DL_GUEST_DEBUG %s\n", clean);
                    }
                }
            }
        }
        state.r[0] = kResultSuccess;
        event.Handled = true;
        mSvcEvents.push_back(std::move(event));
        return {NativeA32HostAction::Resume};
    }
    case 0x70: {
        // ControlProcessMemory(process r0, addr0 r1, addr1 r2, size r3, type r4, perm r5).
        // Used by Luma3DS/Magikoopa code patches to apply RWX permissions
        // (MEMOP_PROT = 6, perm <= 7) to extended code regions.
        event.Name = "ControlProcessMemory";
        const uint32_t processHandle = state.r[0];
        const uint32_t addr0 = state.r[1];
        const uint32_t addr1 = state.r[2];
        const uint32_t size = state.r[3];
        const uint32_t type = state.r[4];
        const uint32_t perm = state.r[5];
        const uint32_t kind = type & kMemoryOperationMask;
        event.Detail = size;
        if (processHandle != kCurrentProcessHandle &&
            !IsHandleType(processHandle, "process")) {
            state.r[0] = kResultInvalidHandleKernel;
            event.Handled = true;
            mSvcEvents.push_back(std::move(event));
            return {NativeA32HostAction::Resume};
        }
        if (kind != kMemoryOperationProtect) {
            std::ostringstream arguments;
            arguments << ":op=0x" << std::hex << type << ":addr0=0x" << addr0
                      << ":addr1=0x" << addr1 << ":size=0x" << size << ":perm=0x" << perm;
            event.Name += arguments.str();
            mSvcEvents.push_back(std::move(event));
            return {NativeA32HostAction::Wait};
        }
        event.Name += ":protect";
        event.Handled = true;
        if ((addr0 | addr1) % kCtrPageSize != 0U) {
            state.r[0] = kResultMisalignedAddress;
        } else if (size % kCtrPageSize != 0U) {
            state.r[0] = kResultMisalignedSize;
        } else if ((perm & 7U) != perm) {
            state.r[0] = kResultInvalidCombinationKernel;
        } else if (static_cast<uint64_t>(addr0) + size > 0x100000000ULL) {
            state.r[0] = kResultInvalidAddress;
        } else if (size == 0U) {
            state.r[0] = kResultSuccess;
        } else {
            const auto map = CtrMemoryMap(memory.Regions(), mMemoryOverrides);
            if (!CtrMemoryAll(map, addr0, size, [](const CtrMemoryRange& range) {
                    return range.State != kCtrMemoryFree;
                })) {
                state.r[0] = kResultInvalidAddressState;
            } else {
                for (auto piece : CtrMemoryPieces(map, addr0, size)) {
                    piece.Permissions = perm;
                    AddMemoryOverride(piece);
                }
                state.r[0] = kResultSuccess;
            }
        }
        mSvcEvents.push_back(std::move(event));
        return {NativeA32HostAction::Resume};
    }
    case 0x39:
        return HandleResourceLimitValues(false, state, memory,
                                         std::move(event));
    case 0x3A:
        return HandleResourceLimitValues(true, state, memory, std::move(event));
    case 0x38:
        event.Handled = true;
        event.Name = "GetResourceLimit";
        if (state.r[1] != kCurrentProcessHandle) {
            event.Handled = false;
            mSvcEvents.push_back(std::move(event));
            return {NativeA32HostAction::Wait};
        }
        state.r[0] = kResultSuccess;
        state.r[1] = CreateHandle("resource_limit");
        mSvcEvents.push_back(std::move(event));
        return {NativeA32HostAction::Resume};
    default:
        event.Name = "unimplemented";
        if (const char* name = CtrSvcName(immediate)) {
            event.Name += ":";
            event.Name += name;
        }
        mSvcEvents.push_back(std::move(event));
        return {NativeA32HostAction::Wait};
    }
}

NativeA32HostResult NativeA32CtrHostServices::HandleWaitSynchronization(
    uint32_t immediate, sm3dl::recomp::a32::GuestState& state,
    NativeA32Memory& memory, NativeA32HostContext& context,
    NativeA32CtrSvcEvent event) {
    // 0x24 WaitSynchronization1(handle r0, timeout r3:r2) and
    // 0x25 WaitSynchronizationN(out r1, handles r1, count r2, all r3,
    // timeout r4:r0), as in Azahar's svc.cpp. The path without
    // KernelWaitTimeouts (SM3DL) is the usual one: every wait is infinite.
    const bool single = immediate == 0x24U;
    const uint32_t handlesAddress = state.r[1];
    const uint32_t handleCount = single ? 1U : state.r[2];
    const bool waitAll = !single && state.r[3] != 0;
    const int64_t timeoutNanoseconds =
        single ? static_cast<int64_t>(static_cast<uint64_t>(state.r[2]) |
                                      (static_cast<uint64_t>(state.r[3]) << 32U))
               : static_cast<int64_t>(static_cast<uint64_t>(state.r[0]) |
                                      (static_cast<uint64_t>(state.r[4]) << 32U));
    if (handleCount > 0x40U) {
        event.Name = single ? "WaitSynchronization1" : "WaitSynchronizationN";
        event.Name += ":count=" + std::to_string(handleCount);
        mSvcEvents.push_back(std::move(event));
        return {NativeA32HostAction::Wait};
    }
    std::array<const HandleRecord*, 0x40U> handles{};
    size_t resolvedCount = 0U;
    event.Name.reserve(single ? 56U : (28U + static_cast<size_t>(handleCount) * 28U));
    if (single) {
        event.Name.assign("WaitSynchronization1", 20U);
    } else {
        event.Name.assign(waitAll ? "WaitSynchronizationN:all" : "WaitSynchronizationN:any", 24U);
    }
    for (uint32_t index = 0; index < handleCount; ++index) {
        uint32_t handle = 0;
        if (single) {
            handle = state.r[0];
        } else if (!memory.Read32(handlesAddress + index * sizeof(uint32_t),
                                  &handle)) {
            event.Name.append(":handle list not readable");
            mSvcEvents.push_back(std::move(event));
            return {NativeA32HostAction::Wait};
        }
        event.Name.append(index == 0 ? ":0x" : ",0x", 3U);
        AppendHex8(event.Name, handle);
        const auto* record = LookupHandle(handle);
        event.Name.push_back('=');
        if (record == nullptr) {
            // The fault line names the handle: often 0 from the zeroed reply
            // of a service without HLE that should have returned an event.
            event.Name.append("invalid", 7U);
            mSvcEvents.push_back(std::move(event));
            return {NativeA32HostAction::Wait};
        }
        event.Name.append(record->Object->Type);
        handles[resolvedCount++] = record;
        // A mutex another thread holds: the thread dump names the owner.
        if (record->Object->Kind == KernelObjectKind::Mutex &&
            record->Object->OwnerThreadId.has_value() &&
            *record->Object->OwnerThreadId != context.ThreadId) {
            char ownerBuf[24];
            const int n = std::snprintf(ownerBuf, sizeof(ownerBuf), ":owner=%u",
                                        *record->Object->OwnerThreadId);
            if (n > 0) {
                event.Name.append(ownerBuf, static_cast<size_t>(n));
            }
        }
        if (index == 0) {
            event.Detail = handle;
        }
    }
    const bool timed = mConfig.KernelWaitTimeouts && timeoutNanoseconds >= 0;
    if (timed) {
        char timeoutBuf[32];
        const int n = std::snprintf(timeoutBuf, sizeof(timeoutBuf), ":timeout=%lld",
                                    static_cast<long long>(timeoutNanoseconds));
        if (n > 0) {
            event.Name.append(timeoutBuf, static_cast<size_t>(n));
        }
    }
    const auto isReady = [&](const HandleRecord* record) {
        return IsKernelObjectReady(*record->Object, context.ThreadId,
                                   context.Process);
    };
    const auto handlesBegin = handles.begin();
    const auto handlesEnd = handles.begin() + static_cast<std::ptrdiff_t>(resolvedCount);
    if (waitAll) {
        if (std::all_of(handlesBegin, handlesEnd, isReady)) {
            for (size_t i = 0U; i < resolvedCount; ++i) {
                AcquireKernelObject(*handles[i]->Object, context.ThreadId);
            }
            state.r[0] = kResultSuccess;
            event.Handled = true;
            mSvcEvents.push_back(std::move(event));
            return {NativeA32HostAction::Resume};
        }
    } else {
        const auto ready =
            std::find_if(handlesBegin, handlesEnd, isReady);
        if (ready != handlesEnd) {
            AcquireKernelObject(*(*ready)->Object, context.ThreadId);
            state.r[0] = kResultSuccess;
            if (!single) {
                state.r[1] = static_cast<uint32_t>(
                    std::distance(handlesBegin, ready));
            }
            event.Handled = true;
            mSvcEvents.push_back(std::move(event));
            return {NativeA32HostAction::Resume};
        }
    }
    if (timed && timeoutNanoseconds == 0) {
        // Poll: nothing ready, returns at once with timeout.
        state.r[0] = kResultTimeout;
        if (!single) {
            state.r[1] = 0xFFFFFFFFU;
        }
        event.Name.append(":expired", 8U);
        event.Handled = true;
        mSvcEvents.push_back(std::move(event));
        return {NativeA32HostAction::Resume};
    }
    SynchronizationWaiter waiter;
    waiter.Process = &context.Process;
    waiter.ThreadId = context.ThreadId;
    waiter.WaitAll = waitAll;
    waiter.SingleObject = single;
    if (timed) {
        const uint64_t ticks =
            NanosecondsToCtrTicks(static_cast<uint64_t>(timeoutNanoseconds));
        waiter.DeadlineTick =
            ticks > std::numeric_limits<uint64_t>::max() - mSystemTicks
                ? std::numeric_limits<uint64_t>::max()
                : mSystemTicks + ticks;
        ++mTimedSynchronizationWaiters;
    }
    waiter.Objects.reserve(resolvedCount);
    for (size_t i = 0U; i < resolvedCount; ++i) {
        waiter.Objects.push_back(handles[i]->Object);
    }
    mSynchronizationWaiters.push_back(std::move(waiter));
    event.Handled = true;
    mSvcEvents.push_back(std::move(event));
    return {NativeA32HostAction::Wait};
}

NativeA32HostResult NativeA32CtrHostServices::HandleKernelSyncObjectSvc(
    uint32_t immediate, sm3dl::recomp::a32::GuestState& state,
    NativeA32HostContext& context, NativeA32CtrSvcEvent event) {
    // Synchronization objects created by the guest (SM3DL only uses events
    // and arbiters; an EAD title uses mutex, semaphore and timer at boot).
    const auto resume = [&](uint32_t result) {
        state.r[0] = result;
        event.Handled = true;
        mSvcEvents.push_back(std::move(event));
        return NativeA32HostResult{NativeA32HostAction::Resume};
    };
    const auto unserved = [&] {
        mSvcEvents.push_back(std::move(event));
        return NativeA32HostResult{NativeA32HostAction::Wait};
    };
    const auto lookup = [&](uint32_t handle, const char* prefix)
        -> std::shared_ptr<KernelObject> {
        const auto* record = LookupHandle(handle);
        if (record == nullptr || !record->Object->Type.starts_with(prefix)) {
            return nullptr;
        }
        return record->Object;
    };
    switch (immediate) {
    case 0x13: {
        // CreateMutex(out r1, initial_locked r1)
        event.Name = "CreateMutex";
        if (mConfig.ResourceCurrentValues[kResourceMutex] >=
            mConfig.ResourceLimitValues[kResourceMutex]) {
            return unserved();
        }
        const bool locked = state.r[1] != 0U;
        auto object = std::make_shared<KernelObject>();
        object->Type = "mutex:guest";
        object->AvailableCount = locked ? 0 : 1;
        if (locked) {
            object->OwnerThreadId = context.ThreadId;
            object->RecursionCount = 1;
        }
        state.r[1] = CreateHandle(object);
        ++mConfig.ResourceCurrentValues[kResourceMutex];
        event.Detail = locked ? 1U : 0U;
        event.Name += locked ? ":locked" : ":unlocked";
        return resume(kResultSuccess);
    }
    case 0x15: {
        // CreateSemaphore(out r1, initial r1, maximum r2)
        event.Name = "CreateSemaphore";
        const int32_t initial = static_cast<int32_t>(state.r[1]);
        const int32_t maximum = static_cast<int32_t>(state.r[2]);
        event.Name += ":initial=" + std::to_string(initial) +
                      ":max=" + std::to_string(maximum);
        if (initial < 0 || maximum < 0 || initial > maximum) {
            return resume(kResultInvalidCombinationKernel);
        }
        if (mConfig.ResourceCurrentValues[kResourceSemaphore] >=
            mConfig.ResourceLimitValues[kResourceSemaphore]) {
            return unserved();
        }
        auto object = std::make_shared<KernelObject>();
        object->Type = "semaphore:guest";
        object->AvailableCount = initial;
        object->MaximumCount = maximum;
        state.r[1] = CreateHandle(object);
        ++mConfig.ResourceCurrentValues[kResourceSemaphore];
        return resume(kResultSuccess);
    }
    case 0x16: {
        // ReleaseSemaphore(out previous r1, handle r1, count r2)
        event.Name = "ReleaseSemaphore";
        const auto object = lookup(state.r[1], "semaphore:");
        const int32_t count = static_cast<int32_t>(state.r[2]);
        event.Detail = state.r[1];
        event.Name += ":count=" + std::to_string(count);
        if (!object) {
            return unserved();
        }
        // Internal host semaphores (srv notification) have no maximum.
        if (count < 0 ||
            (object->MaximumCount > 0 &&
             object->AvailableCount + count > object->MaximumCount)) {
            return resume(kResultOutOfRangeKernel);
        }
        state.r[1] = static_cast<uint32_t>(object->AvailableCount);
        object->AvailableCount += count;
        WakeSynchronizationWaiters();
        return resume(kResultSuccess);
    }
    case 0x1A: {
        // CreateTimer(out r1, reset_type r1)
        event.Name = "CreateTimer";
        const uint32_t resetType = state.r[1];
        event.Detail = resetType;
        event.Name += ":reset=" + std::to_string(resetType);
        if (resetType > 2U ||
            mConfig.ResourceCurrentValues[kResourceTimer] >=
                mConfig.ResourceLimitValues[kResourceTimer]) {
            return unserved();
        }
        auto object = std::make_shared<KernelObject>();
        object->Type = "timer:guest";
        object->ResetType = resetType;
        state.r[1] = CreateHandle(object);
        mKernelTimers.push_back(object);
        ++mConfig.ResourceCurrentValues[kResourceTimer];
        return resume(kResultSuccess);
    }
    case 0x1B: {
        // SetTimer(handle r0, initial r3:r2, interval r4:r1)
        event.Name = "SetTimer";
        const auto timer = lookup(state.r[0], "timer:");
        const int64_t initial = static_cast<int64_t>(
            static_cast<uint64_t>(state.r[2]) |
            (static_cast<uint64_t>(state.r[3]) << 32U));
        const int64_t interval = static_cast<int64_t>(
            static_cast<uint64_t>(state.r[1]) |
            (static_cast<uint64_t>(state.r[4]) << 32U));
        event.Detail = state.r[0];
        event.Name += ":initial=" + std::to_string(initial) +
                      ":interval=" + std::to_string(interval);
        if (!timer) {
            return unserved();
        }
        if (initial < 0 || interval < 0) {
            return resume(kResultOutOfRangeKernel);
        }
        // NanosecondsToCtrTicks rounds up to at least 1 tick (SleepThread);
        // here 0 means "no period" / "now".
        const auto ticksOrZero = [](int64_t nanoseconds) {
            return nanoseconds == 0
                       ? uint64_t{0}
                       : NanosecondsToCtrTicks(
                             static_cast<uint64_t>(nanoseconds));
        };
        timer->TimerIntervalTicks = ticksOrZero(interval);
        timer->TimerArmed = true;
        const uint64_t initialTicks = ticksOrZero(initial);
        timer->TimerNextTick =
            initialTicks > std::numeric_limits<uint64_t>::max() - mSystemTicks
                ? std::numeric_limits<uint64_t>::max()
                : mSystemTicks + initialTicks;
        // Result stored first: the immediate signal can wake another thread.
        auto result = resume(kResultSuccess);
        if (initial == 0) {
            FireKernelTimers();
        }
        return result;
    }
    case 0x1C:
    case 0x1D: {
        // CancelTimer / ClearTimer(handle r0)
        const bool cancel = immediate == 0x1CU;
        event.Name = cancel ? "CancelTimer" : "ClearTimer";
        const auto timer = lookup(state.r[0], "timer:");
        event.Detail = state.r[0];
        if (!timer) {
            return unserved();
        }
        if (cancel) {
            timer->TimerArmed = false;
        } else {
            timer->AvailableCount = 0;
        }
        return resume(kResultSuccess);
    }
    default:
        event.Name = "unimplemented";
        return unserved();
    }
}

void NativeA32CtrHostServices::SignalKernelTimer(KernelObject& timer) {
    timer.AvailableCount = 1;
    WakeSynchronizationWaiters();
    if (timer.ResetType == 2U) {
        // Pulse: wakes those already waiting and does not stay signaled.
        timer.AvailableCount = 0;
    }
}

void NativeA32CtrHostServices::FireKernelTimers() {
    if (mKernelTimers.empty()) {
        return;
    }
    // Copy: waking a thread does not create timers, but we do not depend on that.
    const auto timers = mKernelTimers;
    for (const auto& timer : timers) {
        if (!timer->TimerArmed || timer->TimerNextTick > mSystemTicks) {
            continue;
        }
        if (timer->TimerIntervalTicks == 0U) {
            timer->TimerArmed = false;
        } else {
            // Periods missed in a clock jump count as one signal.
            const uint64_t missed = (mSystemTicks - timer->TimerNextTick) /
                                    timer->TimerIntervalTicks;
            const uint64_t advance = (missed + 1U) * timer->TimerIntervalTicks;
            timer->TimerNextTick =
                advance > std::numeric_limits<uint64_t>::max() -
                              timer->TimerNextTick
                    ? std::numeric_limits<uint64_t>::max()
                    : timer->TimerNextTick + advance;
        }
        SignalKernelTimer(*timer);
    }
}

void NativeA32CtrHostServices::ExpireSynchronizationTimeouts() {
    if (mTimedSynchronizationWaiters == 0U) {
        return;
    }
    for (auto waiter = mSynchronizationWaiters.begin();
         waiter != mSynchronizationWaiters.end();) {
        if (!waiter->DeadlineTick.has_value() ||
            *waiter->DeadlineTick > mSystemTicks) {
            ++waiter;
            continue;
        }
        if (auto* state = waiter->Process->ThreadState(waiter->ThreadId)) {
            state->r[0] = kResultTimeout;
            if (!waiter->SingleObject) {
                state->r[1] = 0xFFFFFFFFU;
            }
            waiter->Process->ResumeThread(waiter->ThreadId);
        }
        --mTimedSynchronizationWaiters;
        waiter = mSynchronizationWaiters.erase(waiter);
    }
}

bool IsStubEventHandleCommand(std::string_view service, uint32_t command) noexcept {
    if (service.starts_with("stub:")) service.remove_prefix(5U);
    // cecd GetCecInfoEventHandle and GetChangeStateEventHandle (Azahar cecd.cpp).
    if (service == "cecd:u" || service == "cecd:s") return command == 0x000FU || command == 0x0010U;
    // ir:USER GetReceiveEvent, GetSendEvent and GetConnectionStatusEvent (Azahar
    // ir_user.cpp): no Circle Pad Pro connects; some titles wait on the
    // connection status event.
    if (service == "ir:USER") return command >= 0x000AU && command <= 0x000CU;
    // nfc GetActivateEvent and GetDeactivateEvent (Azahar nfc.cpp): no amiibo is
    // placed; some titles ask for the activate event.
    if (service == "nfc:u" || service == "nfc:m") return command == 0x000BU || command == 0x000CU;
    return false;
}

std::optional<uint32_t> StubReplyValue(std::string_view service, uint32_t command) noexcept {
    if (service.starts_with("stub:")) service.remove_prefix(5U);
    // cecd GetCecdState: Azahar's cecd.cpp answers NdmStatusIdle (1). The
    // zeroed reply is NdmStatusWorking (0), which can cause a polling caller
    // to stop cecd and spin every frame waiting for cecd to become idle.
    if ((service == "cecd:u" || service == "cecd:s") && command == 0x000EU) return 1U;
    return std::nullopt;
}

NativeA32HostResult NativeA32CtrHostServices::HandleStubServiceRequest(
    sm3dl::recomp::a32::GuestState& state, NativeA32Memory& memory,
    const std::string& sessionType, uint32_t commandBuffer,
    NativeA32CtrSvcEvent event) {
    // First-boot guide for another title: every IPC command without HLE is
    // printed to stderr (service, command, parameters) and answered with
    // success and the rest of the reply zeroed. Repeats are thinned out
    // (calls 1, 2, 3, 4, 8, 16, ...).
    const std::string service =
        sessionType.starts_with("client_session:")
            ? sessionType.substr(15U)
            : sessionType;
    const uint32_t header = event.Detail;
    const uint32_t command = header >> 16U;
    const uint32_t normalWords = (header >> 6U) & 0x3FU;
    const uint32_t translateWords = header & 0x3FU;
    const std::string key = service + ":" + std::to_string(command);
    const uint64_t count = ++mStubServiceCallCounts[key];
    // Event-handle getters: the zeroed reply would give the guest handle 0,
    // which its next wait rejects (some titles wait on the cecd:u event in a
    // worker thread). These answer with an event that is never signaled, as
    // Azahar's cecd.cpp does while no StreetPass data arrives.
    const bool eventGetter = IsStubEventHandleCommand(service, command);
    const std::optional<uint32_t> replyValue = StubReplyValue(service, command);
    if (count <= 4U || (count & (count - 1U)) == 0U) {
        std::ostringstream line;
        line << "[ctr-host] IPC without HLE: service=\"" << service
             << "\" command=0x" << std::hex << std::setw(4)
             << std::setfill('0') << command << " header=0x" << std::setw(8)
             << header << std::dec << " normal=" << normalWords
             << " translate=" << translateWords << " pc=0x" << std::hex
             << event.Pc << std::dec << " thread=" << event.ThreadId
             << " call=" << count << " params=[";
        for (uint32_t word = 0; word < std::min(normalWords, 8U); ++word) {
            uint32_t value = 0;
            if (!memory.Read32(commandBuffer + 4U + word * 4U, &value)) {
                break;
            }
            line << (word == 0U ? "" : ",") << "0x" << std::hex << value
                 << std::dec;
        }
        line << (eventGetter ? "] -> stub: success with an event that is never signaled"
                 : replyValue ? "] -> stub: success with the value " + std::to_string(*replyValue)
                              : std::string("] -> stub: success"));
        std::fprintf(stderr, "%s\n", line.str().c_str());
    }
    bool written = memory.Write32(commandBuffer, (command << 16U) | (eventGetter ? 0x42U
                                                                      : replyValue ? 0x80U
                                                                                   : 0x40U)) &&
                   memory.Write32(commandBuffer + 4U, kResultSuccess);
    for (uint32_t word = 2U; written && word < 16U; ++word) {
        written = memory.Write32(commandBuffer + word * 4U, 0U);
    }
    if (written && replyValue) {
        written = memory.Write32(commandBuffer + 8U, *replyValue);
    }
    event.Name += ":stub:cmd=0x";
    AppendHex8(event.Name, command);
    if (written && eventGetter) {
        auto object = std::make_shared<KernelObject>();
        object->Type = "event:stub:" + service;
        object->ResetType = 0U;
        // Word 2 stays 0: the descriptor that copies one handle.
        written = memory.Write32(commandBuffer + 12U, CreateHandle(object));
        event.Name += ":event";
    }
    if (!written) {
        mSvcEvents.push_back(std::move(event));
        return {NativeA32HostAction::Wait};
    }
    state.r[0] = kResultSuccess;
    event.Handled = true;
    mSvcEvents.push_back(std::move(event));
    return {NativeA32HostAction::Resume};
}

NativeA32HostResult NativeA32CtrHostServices::HandleFallback(
    sm3dl::recomp::a32::FallbackReason reason, uint32_t pc,
    const sm3dl::recomp::a32::PackedOp& op,
    sm3dl::recomp::a32::GuestState& state, NativeA32Memory& memory) {
    static_cast<void>(state);
    static_cast<void>(memory);
    mFallbackPc = pc;
    mFallbackReason = reason;
    mFallbackRawOperation = op.raw;
    std::ostringstream detail;
    detail << "boot reached an unimplemented A32 fallback at pc=0x" << std::hex
           << pc << ", raw=0x" << op.raw << std::dec
           << ", reason=" << static_cast<uint32_t>(reason);
    if (reason == sm3dl::recomp::a32::FallbackReason::MissingBlock) {
        // In ctr_title_boot_probe: no whole-AOT function covers this PC
        // (function not discovered/not translated, or a jump into data).
        detail << " (MissingBlock: no translated code at this PC)";
    }
    return {NativeA32HostAction::Fault, std::nullopt, 0, detail.str()};
}

bool NativeA32CtrHostServices::CompleteSynchronousWait(
    uint32_t immediate, const NativeA32HostResult& waitResult,
    sm3dl::recomp::a32::GuestState& state, NativeA32Memory& memory,
    NativeA32HostContext& context, std::string* error) {
    static_cast<void>(memory);
    if (immediate != 0x0AU || waitResult.Action != NativeA32HostAction::Wait) {
        return false;
    }

    const uint64_t rawNanoseconds = static_cast<uint64_t>(state.r[0]) |
                                    (static_cast<uint64_t>(state.r[1]) << 32U);
    const int64_t nanoseconds = static_cast<int64_t>(rawNanoseconds);
    if (nanoseconds <= 0) {
        if (error != nullptr) {
            *error = "synchronous SleepThread requires a finite positive "
                     "duration";
        }
        return false;
    }

    const auto waiter =
        std::find_if(mSleepWaiters.begin(), mSleepWaiters.end(),
                     [&](const SleepWaiter& candidate) {
                         return candidate.Process == &context.Process &&
                                candidate.ThreadId == context.ThreadId;
                     });
    if (waiter == mSleepWaiters.end()) {
        if (error != nullptr) {
            *error = "synchronous SleepThread has no matching CTR timer";
        }
        return false;
    }

    const uint64_t wakeTick = waiter->WakeTick;
    mSleepWaiters.erase(waiter);
    if (wakeTick > mSystemTicks) {
        AdvanceSystemTicks(wakeTick - mSystemTicks);
    } else {
        WakeSleepWaiters();
    }
    return true;
}

const std::vector<NativeA32CtrSvcEvent>&
NativeA32CtrHostServices::SvcEvents() const {
    return mSvcEvents.Events();
}

const std::map<std::string, uint64_t>&
NativeA32CtrHostServices::IpcNameCounts() const noexcept {
    return mSvcEvents.IpcNameCounts();
}

uint64_t NativeA32CtrHostServices::SvcEventCount() const noexcept {
    return mSvcEvents.TotalEventCount();
}

void NativeA32CtrHostServices::WakeSleepWaiters() {
    for (auto waiter = mSleepWaiters.begin(); waiter != mSleepWaiters.end();) {
        if (waiter->WakeTick > mSystemTicks) {
            ++waiter;
            continue;
        }
        if (waiter->Process != nullptr &&
            waiter->Process->ThreadStatus(waiter->ThreadId) ==
                NativeA32ThreadStatus::Waiting) {
            waiter->Process->ResumeThread(waiter->ThreadId);
        }
        waiter = mSleepWaiters.erase(waiter);
    }
}

void NativeA32CtrHostServices::AdvanceSystemTicks(uint64_t ticks) {
    mSystemTicks = ticks > std::numeric_limits<uint64_t>::max() - mSystemTicks
                       ? std::numeric_limits<uint64_t>::max()
                       : mSystemTicks + ticks;
    WakeSleepWaiters();
    if (!mParkedFileReads.empty()) {
        CompleteParkedFileReads();
    }
    // Both are no-ops without timers/deadlines (SM3DL creates none).
    FireKernelTimers();
    ExpireSynchronizationTimeouts();
    if (!mDspAudioRunning || mNextDspAudioFrameTick == 0U ||
        mSystemTicks < mNextDspAudioFrameTick) {
        return;
    }
    const uint64_t elapsedFrames =
        1U + (mSystemTicks - mNextDspAudioFrameTick) / DspAudioFrameTicks;
    const uint64_t pendingFrames =
        static_cast<uint64_t>(mPendingDspAudioFrames) + elapsedFrames;
    mPendingDspAudioFrames = static_cast<uint32_t>(std::min<uint64_t>(
        pendingFrames, std::numeric_limits<uint32_t>::max()));
    mNextDspAudioFrameTick += elapsedFrames * DspAudioFrameTicks;
}

std::optional<uint64_t> NativeA32CtrHostServices::NextSleepWakeTick() const {
    std::optional<uint64_t> next;
    const auto consider = [&next](uint64_t tick) {
        if (!next.has_value() || tick < *next) {
            next = tick;
        }
    };
    for (const auto& waiter : mSleepWaiters) {
        consider(waiter.WakeTick);
    }
    for (const auto& timer : mKernelTimers) {
        if (timer->TimerArmed) {
            consider(timer->TimerNextTick);
        }
    }
    if (mTimedSynchronizationWaiters != 0U) {
        for (const auto& waiter : mSynchronizationWaiters) {
            if (waiter.DeadlineTick.has_value()) {
                consider(*waiter.DeadlineTick);
            }
        }
    }
    return next;
}

size_t NativeA32CtrHostServices::PendingSleepCount() const {
    return mSleepWaiters.size();
}

uint32_t NativeA32CtrHostServices::TakePendingDspAudioFrames() {
    const uint32_t frames = mPendingDspAudioFrames;
    mPendingDspAudioFrames = 0U;
    return frames;
}

bool NativeA32CtrHostServices::SignalDspAudioFrame() {
    return mDspAudioRunning && SignalDspInterrupt(2U, kDspAudioPipe);
}

NativeA32CtrHidRuntimeProfile
NativeA32CtrHostServices::HidRuntimeProfile() const noexcept {
    return mHidRuntimeProfile;
}

uint64_t NativeA32CtrHostServices::SystemTicks() const { return mSystemTicks; }

uint32_t NativeA32CtrHostServices::FallbackPc() const { return mFallbackPc; }

sm3dl::recomp::a32::FallbackReason
NativeA32CtrHostServices::FallbackReason() const {
    return mFallbackReason;
}

uint32_t NativeA32CtrHostServices::FallbackRawOperation() const {
    return mFallbackRawOperation;
}

const std::vector<uint8_t>& NativeA32CtrHostServices::DspComponent() const {
    return mDspComponent;
}

uint16_t NativeA32CtrHostServices::DspProgramMask() const {
    return mDspProgramMask;
}

uint16_t NativeA32CtrHostServices::DspDataMask() const { return mDspDataMask; }

uint16_t NativeA32CtrHostServices::DspSemaphoreMask() const {
    return mDspSemaphoreMask;
}

uint16_t NativeA32CtrHostServices::DspSemaphoreValue() const {
    return mDspSemaphoreValue;
}

uint32_t NativeA32CtrHostServices::GspPriority() const { return mGspPriority; }

uint32_t NativeA32CtrHostServices::GspPriorityWithRights() const {
    return mGspPriorityWithRights;
}

bool NativeA32CtrHostServices::LcdForceBlack() const { return mLcdForceBlack; }

bool NativeA32CtrHostServices::HidAccelerometerEnabled() const {
    return mHidAccelerometerEnableCount != 0U;
}

bool NativeA32CtrHostServices::HidGyroscopeEnabled() const {
    return mHidGyroscopeEnableCount != 0U;
}

bool NativeA32CtrHostServices::NdmSchedulerSuspended() const {
    return mNdmSchedulerSuspended;
}

bool NativeA32CtrHostServices::NdmSchedulerRunsInBackground() const {
    return mNdmSchedulerRunsInBackground;
}

NativeA32CtrRuntimeProfile
NativeA32CtrHostServices::RuntimeProfile() const noexcept {
    return mRuntimeProfile;
}

bool NativeA32CtrHostServices::SignalDspInterrupt(uint32_t type,
                                                  uint32_t channel) {
    if (type >= mDspInterruptEvents.size() ||
        channel >= mDspInterruptEvents[type].size()) {
        return false;
    }
    const auto& event = mDspInterruptEvents[type][channel];
    if (!event) {
        return false;
    }
    event->AvailableCount = 1;
    WakeSynchronizationWaiters();
    return true;
}

bool NativeA32CtrHostServices::SignalVBlank(NativeA32Memory& memory) {
    if (!SignalPicaInterrupt(memory, Sm3dlPicaInterruptId::Pdc0) ||
        !SignalPicaInterrupt(memory, Sm3dlPicaInterruptId::Pdc1)) {
        return false;
    }
    // After both PDCs: the top and bottom commits of this VBlank are already
    // in and count as a single frame.
    if (mConfig.FrameBoundary != nullptr) {
        mConfig.FrameBoundary->ObserveVBlank();
    }
    return true;
}

std::optional<NativeA32CtrFramebufferState>
NativeA32CtrHostServices::Framebuffer(uint32_t screenId) const {
    if (screenId >= mGspScreens.size()) {
        return std::nullopt;
    }
    const auto& screen = mGspScreens[screenId];
    if (screen.ShownBuffer >= screen.Slots.size()) {
        return std::nullopt;
    }
    const auto& slot = screen.Slots[screen.ShownBuffer];
    if (!slot.Configured) {
        return std::nullopt;
    }
    return NativeA32CtrFramebufferState{slot.AddressLeft, slot.AddressRight,
                                        slot.Stride, slot.Format,
                                        screen.ShownBuffer};
}

std::optional<NativeA32CtrFramebufferState>
NativeA32CtrHostServices::TopFramebuffer() const {
    return Framebuffer(0U);
}

std::optional<NativeA32CtrFramebufferState>
NativeA32CtrHostServices::BottomFramebuffer() const {
    return Framebuffer(1U);
}

bool NativeA32CtrHostServices::SignalPicaInterrupt(
    NativeA32Memory& memory, Sm3dlPicaInterruptId interrupt) {
    if (interrupt > Sm3dlPicaInterruptId::Dma) {
        return false;
    }
    if (interrupt == Sm3dlPicaInterruptId::Pdc0 &&
        !ApplyGspFramebufferUpdate(memory, 0U)) {
        return false;
    }
    if (interrupt == Sm3dlPicaInterruptId::Pdc1 &&
        !ApplyGspFramebufferUpdate(memory, 1U)) {
        return false;
    }
    return QueueGspInterrupt(memory, static_cast<uint8_t>(interrupt));
}

} // namespace Sm3dlNativeGame
