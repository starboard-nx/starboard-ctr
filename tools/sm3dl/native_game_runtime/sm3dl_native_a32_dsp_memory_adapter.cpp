#include "sm3dl_native_a32_dsp_memory_adapter.h"

#include "sm3dl_native_a32_memory.h"
#include "sm3dl_native_a32_process_image.h"

namespace Sm3dlNativeGame {

std::vector<NativeA32DspPhysicalRegion>
BuildNativeA32DspPhysicalRegions(
    const NativeA32ProcessImageManifest& manifest) {
    std::vector<NativeA32DspPhysicalRegion> regions{
        {0x20000000U, manifest.LinearHeapBaseAddress, manifest.LinearHeapSize}};
    for (const auto& region : manifest.SystemRegions) {
        if (region.Name == "ctr_vram") {
            regions.push_back(
                {0x18000000U, region.Address, region.MappedSize});
            break;
        }
    }
    return regions;
}

bool NativeA32DspHle::ProcessFrame(
    NativeA32Memory& memory, std::vector<int16_t>& interleavedStereo,
    std::string* error) {
    struct DirectContext {
        NativeA32Memory* Memory;
        const NativeA32DspPhysicalRegion* Regions;
        size_t RegionCount;
        bool AllowRegion0Cache;
        bool Region0Probed;
        const uint8_t* Region0HostBase;
    };
    const auto regions = PhysicalRegions();
    const bool rangeWatchActive = memory.RangeWatchActive();
    DirectContext ctx{
        &memory,
        regions.data(),
        regions.size(),
        !rangeWatchActive && !memory.HasDeferredWrites(),
        false,
        nullptr,
    };

    FastMemoryAccess fast{};
    fast.Context = &ctx;
    fast.Read = [](void* rawCtx, uint32_t address, std::span<uint8_t> output) {
        return static_cast<DirectContext*>(rawCtx)->Memory->ReadBytes(address, output);
    };
    // Keep all guest memory writes going through NativeA32Memory::WriteBytes so
    // CoW rollback journaling, write generations, and watches stay 100% intact.
    fast.Write = [](void* rawCtx, uint32_t address,
                    std::span<const uint8_t> input) {
        return static_cast<DirectContext*>(rawCtx)->Memory->WriteBytes(address, input);
    };
    fast.ResolvePhysical = [](void* rawCtx, uint32_t physicalAddress,
                              size_t size) -> const uint8_t* {
        auto* c = static_cast<DirectContext*>(rawCtx);
        if (c->RegionCount > 0U) {
            const auto& r0 = c->Regions[0];
            if (physicalAddress >= r0.PhysicalAddress) {
                const uint64_t offset = physicalAddress - r0.PhysicalAddress;
                if (offset < r0.Size && size <= r0.Size - offset) {
                    if (c->AllowRegion0Cache) {
                        if (!c->Region0Probed) {
                            c->Region0Probed = true;
                            const auto fullView =
                                c->Memory->SynchronousReadView(
                                    r0.VirtualAddress, r0.Size);
                            if (fullView.size() == r0.Size) {
                                c->Region0HostBase = fullView.data();
                            }
                        }
                        if (c->Region0HostBase != nullptr) {
                            return c->Region0HostBase + offset;
                        }
                    }
                    return c->Memory
                        ->SynchronousReadView(
                            r0.VirtualAddress + static_cast<uint32_t>(offset),
                            size)
                        .data();
                }
            }
        }
        for (size_t i = 1U; i < c->RegionCount; ++i) {
            const auto& region = c->Regions[i];
            if (physicalAddress < region.PhysicalAddress) continue;
            const uint64_t offset = physicalAddress - region.PhysicalAddress;
            if (offset < region.Size && size <= region.Size - offset) {
                return c->Memory
                    ->SynchronousReadView(
                        region.VirtualAddress + static_cast<uint32_t>(offset),
                        size)
                    .data();
            }
        }
        return nullptr;
    };
    if (!rangeWatchActive) {
        constexpr uint32_t kRegionStride = 0x20000U;
        constexpr size_t kCombinedSpanBytes =
            kRegionStride + kSharedMemoryRegionBytes;
        const auto combined =
            !memory.HasDeferredWrites()
                ? memory.SynchronousReadView(0x1FF50000U, kCombinedSpanBytes)
                : std::span<const uint8_t>{};
        if (combined.size() == kCombinedSpanBytes) {
            fast.Region0ReadPtr = combined.data();
            fast.Region1ReadPtr = combined.data() + kRegionStride;
        } else {
            const auto view0 =
                memory.SynchronousReadView(0x1FF50000U, kSharedMemoryRegionBytes);
            const auto view1 =
                memory.SynchronousReadView(0x1FF70000U, kSharedMemoryRegionBytes);
            if (view0.size() == kSharedMemoryRegionBytes &&
                view1.size() == kSharedMemoryRegionBytes) {
                fast.Region0ReadPtr = view0.data();
                fast.Region1ReadPtr = view1.data();
            }
        }
    }
    return ProcessFrameInternal(fast, interleavedStereo, error);
}

} // namespace Sm3dlNativeGame
