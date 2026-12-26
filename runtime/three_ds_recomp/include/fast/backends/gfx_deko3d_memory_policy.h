#pragma once

// How much RAM the deko3d backend may pin in boot-time warm reserves (image,
// geometry and staging slabs, per-slot stream blocks) and how large the HD
// texture-pack residency budget may grow.
//
// dkMemBlockCreate without a storage pointer memalign()s every block from the
// newlib heap, so the limit is the heap [fake_heap_start, fake_heap_end), not
// InfoType_TotalMemorySize. Hidden Ryujinx gives the title a 3285 MiB process
// but a 1536 MiB heap: gating the "full title-override RAM" tier on the
// process total pinned ~390 MiB of mostly idle warm slabs (144 MiB of CPU
// cached geometry slabs for <1 MiB of live geometry) plus a 512 MiB pack
// budget inside that heap, and docked 1080p (4.5x targets) peaked at
// 1535.6 MiB and died with std::bad_alloc.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <utility>

#if defined(__SWITCH__)
#include <switch.h>
extern "C" {
extern char* fake_heap_start;
extern char* fake_heap_end;
}
#endif

namespace Fast::Deko3d::MemoryPolicy {

// Full Title Override sessions on the console (~3.2 GiB heap).
inline constexpr uint64_t kFullRamBytes = 2560ULL << 20;
// 2 GiB+ medium-high heap (e.g. 2048 MiB dev builds).
inline constexpr uint64_t kLargeMediumRamBytes = 1920ULL << 20;
// 1.5 GiB medium heap (e.g. Ryujinx 1536 MiB heap inside a 3285 MiB process).
inline constexpr uint64_t kMediumRamBytes = 1408ULL << 20;
// Below 768 MiB (non-zero): constrained Switch Applet Mode (~380-480 MiB heap).
inline constexpr uint64_t kConstrainedAppletRamBytes = 768ULL << 20;
inline constexpr uint32_t kSlabBytes = 16U << 20;

inline constexpr uint64_t kMinConfigTextureBudgetMb = 16U;
inline constexpr uint64_t kMaxConfigTextureBudgetMb = 2048U;
inline constexpr uint64_t kAppletPackBudgetBytes = 160ULL << 20;
inline constexpr uint64_t kAppletUpscaleBudgetBytes = 128ULL << 20;
inline constexpr uint64_t kStandardLeanPackBudgetBytes = 256ULL << 20;
inline constexpr uint64_t kMediumHeapPackBudgetBytes = 384ULL << 20;
inline constexpr uint64_t kLargeMediumHeapPackBudgetBytes = 512ULL << 20;
inline constexpr uint64_t kFullRamPackBudgetBytes = 1152ULL << 20;
inline constexpr uint64_t kFullRamUpscaleBudgetBytes = 384ULL << 20;
inline constexpr uint64_t kDefaultBaseTextureBudgetBytes = 96ULL << 20;

// The RAM the warm reserves can plan for: the smaller of the process total
// and the heap they are carved from (0 means "unknown" for either).
[[nodiscard]] constexpr uint64_t EffectiveRamBytes(uint64_t processTotalBytes,
                                                   uint64_t heapCapacityBytes) noexcept {
    if (heapCapacityBytes == 0U) {
        return processTotalBytes;
    }
    if (processTotalBytes == 0U) {
        return heapCapacityBytes;
    }
    return std::min(processTotalBytes, heapCapacityBytes);
}

[[nodiscard]] constexpr bool IsFullRam(uint64_t processTotalBytes, uint64_t heapCapacityBytes) noexcept {
    return EffectiveRamBytes(processTotalBytes, heapCapacityBytes) >= kFullRamBytes;
}

struct WarmReserve {
    uint32_t ImageSlabs = 2U;
    uint32_t LargeImageSlabs = 1U;
    uint32_t GeometrySlabs = 1U;
    // Image slabs pre-warmed once an HD texture pack is configured.
    uint32_t HdPackImageSlabs = 0U;
    // Extra 8 MiB CPU-cached staging block for HD pack uploads.
    bool HdPackExtraStaging = false;
    // 0 keeps the backend's applet-mode default per frame slot.
    uint32_t StreamBlockBytes = 0U;
    uint64_t PackBudgetBytes = 256ULL << 20;
};

[[nodiscard]] constexpr WarmReserve ComputeWarmReserve(bool fullRam) noexcept {
    WarmReserve reserve;
    if (fullRam) {
        reserve.ImageSlabs = 4U;
        reserve.LargeImageSlabs = 2U;
        reserve.GeometrySlabs = 9U;
        reserve.HdPackImageSlabs = 10U;
        reserve.HdPackExtraStaging = true;
        reserve.StreamBlockBytes = 10U << 20;
        // Full 3.2 GiB Switch title-override heap: hold large 4K texture packs
        // (~1.1 GiB across overworld + interiors) with zero eviction thrashing
        // while leaving >300 MiB heap headroom.
        reserve.PackBudgetBytes = kFullRamPackBudgetBytes;
    }
    return reserve;
}

enum class TextureBudgetTier : uint8_t {
    ConstrainedApplet = 0U,
    StandardLean = 1U,
    MediumHeap = 2U,
    FullTitleOverride = 3U,
    ConfigDeko3dOverride = 4U,
    ConfigGlOverride = 5U,
};

[[nodiscard]] constexpr const char* TextureBudgetTierName(TextureBudgetTier tier) noexcept {
    switch (tier) {
    case TextureBudgetTier::ConstrainedApplet:
        return "applet";
    case TextureBudgetTier::StandardLean:
        return "lean";
    case TextureBudgetTier::MediumHeap:
        return "medium";
    case TextureBudgetTier::FullTitleOverride:
        return "full";
    case TextureBudgetTier::ConfigDeko3dOverride:
        return "config/deko3d_tex_budget_mb";
    case TextureBudgetTier::ConfigGlOverride:
        return "config/gl_texture_budget_mb";
    }
    return "lean";
}

// Parses a positive whole-MiB config value in [16, 2048]; returns 0 on empty
// or invalid/out-of-range text.
[[nodiscard]] constexpr uint64_t ParseTextureBudgetMb(std::string_view text) noexcept {
    while (!text.empty() && (text.front() == ' ' || text.front() == '\t')) {
        text.remove_prefix(1U);
    }
    uint64_t megabytes = 0U;
    size_t digits = 0U;
    while (digits < text.size() && text[digits] >= '0' && text[digits] <= '9' && digits < 5U) {
        megabytes = megabytes * 10U + static_cast<uint64_t>(text[digits] - '0');
        ++digits;
    }
    if (digits == 0U || megabytes < kMinConfigTextureBudgetMb || megabytes > kMaxConfigTextureBudgetMb) {
        return 0U;
    }
    return megabytes << 20;
}

struct TextureBudgetPlanInput {
    uint64_t ProcessTotalBytes = 0U;
    uint64_t HeapCapacityBytes = 0U;
    bool HasTexturePack = false;
    bool UpscaleOrScaleForce = false;
    uint64_t BaseDefaultBudgetBytes = kDefaultBaseTextureBudgetBytes;
    std::string_view Deko3dOverrideText{};
    std::string_view GlOverrideText{};
};

struct TextureBudgetPlan {
    uint64_t BudgetBytes = kDefaultBaseTextureBudgetBytes;
    TextureBudgetTier Tier = TextureBudgetTier::StandardLean;
};

// Plans the Deko3D texture cache residency budget from effective available RAM
// (min of process total and newlib heap cap), active texture features, and
// optional config overrides (config/deko3d_tex_budget_mb > config/gl_texture_budget_mb).
//
// Switch RAM pool budget math (all Deko3D blocks + C++ live in newlib heap):
//   - Guest 3DS FCRAM/VRAM/core: ~150 MiB
//   - Deko3D fixed (swapchain, cmd, code, descriptors, stream, staging): ~75-115 MiB
//   - Render targets (720p ~45 MiB, 1080p 4.5x ~130-180 MiB) + LUTs (8 MiB)
//   - Geometry live cap (64 MiB lean / 128 MiB full) + HD pack CPU prewarm (48 MiB)
//   - Auto-savestate hot cache (up to 128 MiB, self-gated on >=256 MiB free headroom)
// Tiers:
//   - Full Title Override (>=2560 MiB, ~3.2 GiB heap): 1152 MiB pack / 384 MiB upscale
//   - Large-Medium Heap (1920..2559 MiB, e.g. 2 GiB):   512 MiB pack / 256 MiB upscale (lean slabs)
//   - Medium Heap (1408..1919 MiB, e.g. 1.5 GiB):       384 MiB pack / 256 MiB upscale (lean slabs)
//   - Constrained Applet (<768 MiB non-zero, ~440 MiB): 160 MiB pack / 128 MiB upscale
//   - Standard Lean (768..1407 MiB or unknown 0):       256 MiB pack / 256 MiB upscale
[[nodiscard]] constexpr TextureBudgetPlan PlanTextureCacheBudget(const TextureBudgetPlanInput& input) noexcept {
    if (const uint64_t overrideBytes = ParseTextureBudgetMb(input.Deko3dOverrideText); overrideBytes != 0U) {
        return {overrideBytes, TextureBudgetTier::ConfigDeko3dOverride};
    }
    if (const uint64_t overrideBytes = ParseTextureBudgetMb(input.GlOverrideText); overrideBytes != 0U) {
        return {overrideBytes, TextureBudgetTier::ConfigGlOverride};
    }
    const uint64_t effective = EffectiveRamBytes(input.ProcessTotalBytes, input.HeapCapacityBytes);
    const uint64_t baseBytes =
        input.BaseDefaultBudgetBytes != 0U ? input.BaseDefaultBudgetBytes : kDefaultBaseTextureBudgetBytes;
    if (effective >= kFullRamBytes) {
        const uint64_t bytes = input.HasTexturePack
                                   ? kFullRamPackBudgetBytes
                                   : (input.UpscaleOrScaleForce ? kFullRamUpscaleBudgetBytes : baseBytes);
        return {bytes, TextureBudgetTier::FullTitleOverride};
    }
    if (effective >= kLargeMediumRamBytes) {
        const uint64_t bytes = input.HasTexturePack
                                   ? kLargeMediumHeapPackBudgetBytes
                                   : (input.UpscaleOrScaleForce ? kStandardLeanPackBudgetBytes : baseBytes);
        return {bytes, TextureBudgetTier::MediumHeap};
    }
    if (effective >= kMediumRamBytes) {
        const uint64_t bytes = input.HasTexturePack
                                   ? kMediumHeapPackBudgetBytes
                                   : (input.UpscaleOrScaleForce ? kStandardLeanPackBudgetBytes : baseBytes);
        return {bytes, TextureBudgetTier::MediumHeap};
    }
    if (effective != 0U && effective < kConstrainedAppletRamBytes) {
        const uint64_t bytes = input.HasTexturePack
                                   ? kAppletPackBudgetBytes
                                   : (input.UpscaleOrScaleForce ? kAppletUpscaleBudgetBytes : baseBytes);
        return {bytes, TextureBudgetTier::ConstrainedApplet};
    }
    const uint64_t bytes = (input.HasTexturePack || input.UpscaleOrScaleForce)
                               ? kStandardLeanPackBudgetBytes
                               : baseBytes;
    return {bytes, TextureBudgetTier::StandardLean};
}

// Heap bytes pinned at boot with an HD pack (slabs + extra staging + stream
// blocks for `frameSlots`), excluding the residency budget.
[[nodiscard]] constexpr uint64_t PinnedBytesWithPack(const WarmReserve& reserve, uint32_t frameSlots,
                                                     uint32_t defaultStreamBlockBytes) noexcept {
    const uint64_t imageSlabs = std::max(reserve.ImageSlabs, reserve.HdPackImageSlabs);
    const uint64_t slabs = (imageSlabs + reserve.LargeImageSlabs + reserve.GeometrySlabs) * kSlabBytes;
    const uint64_t staging = reserve.HdPackExtraStaging ? (8ULL << 20) : 0U;
    const uint64_t stream =
        static_cast<uint64_t>(frameSlots) *
        (reserve.StreamBlockBytes != 0U ? reserve.StreamBlockBytes : defaultStreamBlockBytes);
    return slabs + staging + stream;
}

// ---- Non-fatal memory block creation ---------------------------------------
//
// deko3d 0.5.0 ends the program when its allocator fails inside
// dkMemBlockCreate: Device::allocMem and dkMemBlockCreate call
// dk::detail::RaiseError -> diagAbortWithResult -> svcBreak, and cbDebug is
// not called, so dkMemBlockCreate never returns nullptr. It allocates twice:
// the MemBlock object (16-byte aligned) and, without a storage pointer, the
// block's storage (DK_MEMBLOCK_ALIGNMENT). On the 1536 MiB Ryujinx heap,
// large HD texture-pack title-screen uploads (heap arena 1488 to 1531 MiB)
// left no room for a 16 to 24 MiB replacement staging block in 2 of 5 boots
// title, and in 2 more of the boots before them ("The guest program broke
// execution", 33 to 45 s in, inside AcquireLargeStaging).
// Device::MakeBlock reserves both allocations itself, where a failure is the
// nullptr every caller already handles, and the device's cbAlloc hands them
// to deko3d, which owns them from then on and frees them through cbFree.
inline constexpr size_t kBlockObjectReserveBytes = 256U;
inline constexpr size_t kBlockObjectReserveAlignment = 16U;
inline constexpr size_t kBlockStorageAlignment = 0x1000U; // DK_MEMBLOCK_ALIGNMENT

// deko3d's default allocator: aligned_alloc(alignment, size rounded up).
[[nodiscard]] constexpr size_t AlignAllocationBytes(size_t size, size_t alignment) noexcept {
    return alignment <= 1U ? size : (size + alignment - 1U) & ~(alignment - 1U);
}

struct BlockAllocHandoff {
    void* Object = nullptr;
    void* Storage = nullptr;
    size_t StorageBytes = 0U;

    [[nodiscard]] bool Armed() const noexcept { return Object != nullptr && Storage != nullptr; }

    // The reserved pointer for a request it covers (each is handed over
    // once), or nullptr for any other request (the caller allocates it).
    [[nodiscard]] void* Take(size_t alignment, size_t size) noexcept {
        // MemBlock::initialize asks for its storage with exactly
        // DK_MEMBLOCK_ALIGNMENT (deko3d 0.5.0 disassembly: mov x2, #0x1000).
        if (Storage != nullptr && alignment == kBlockStorageAlignment && size != 0U && size <= StorageBytes) {
            return std::exchange(Storage, nullptr);
        }
        if (Object != nullptr && size <= kBlockObjectReserveBytes && alignment <= kBlockObjectReserveAlignment) {
            return std::exchange(Object, nullptr);
        }
        return nullptr;
    }
};

// Reserves the object and `storageBytes` of storage through
// `alloc(alignment, size)`; when either fails, frees what it got through
// `release(ptr)` and returns a handoff that is not Armed().
template <typename Alloc, typename Release>
[[nodiscard]] BlockAllocHandoff ReserveBlockAlloc(size_t storageBytes, Alloc&& alloc, Release&& release) {
    BlockAllocHandoff handoff;
    if (storageBytes == 0U) {
        return handoff;
    }
    handoff.Object = alloc(kBlockObjectReserveAlignment, kBlockObjectReserveBytes);
    if (handoff.Object == nullptr) {
        return handoff;
    }
    handoff.Storage = alloc(kBlockStorageAlignment, AlignAllocationBytes(storageBytes, kBlockStorageAlignment));
    if (handoff.Storage == nullptr) {
        release(std::exchange(handoff.Object, nullptr));
        return handoff;
    }
    handoff.StorageBytes = AlignAllocationBytes(storageBytes, kBlockStorageAlignment);
    return handoff;
}

// Frees what deko3d did not take; returns true when the storage was among it
// (dkMemBlockCreate succeeded without using the reserve).
template <typename Release>
bool ReleaseBlockAllocLeftovers(BlockAllocHandoff& handoff, Release&& release) {
    const bool storageLeft = handoff.Storage != nullptr;
    if (handoff.Object != nullptr) {
        release(handoff.Object);
    }
    if (handoff.Storage != nullptr) {
        release(handoff.Storage);
    }
    handoff = {};
    return storageLeft;
}

#if defined(__SWITCH__)
[[nodiscard]] inline uint64_t QueryHeapCapacityBytes() noexcept {
    if (fake_heap_start == nullptr || fake_heap_end <= fake_heap_start) {
        return 0U;
    }
    return static_cast<uint64_t>(fake_heap_end - fake_heap_start);
}

[[nodiscard]] inline uint64_t QueryProcessTotalBytes() noexcept {
    uint64_t total = 0U;
    if (R_FAILED(svcGetInfo(&total, InfoType_TotalMemorySize, CUR_PROCESS_HANDLE, 0))) {
        return 0U;
    }
    return total;
}

[[nodiscard]] inline bool QueryFullRam() noexcept {
    return IsFullRam(QueryProcessTotalBytes(), QueryHeapCapacityBytes());
}
#endif

} // namespace Fast::Deko3d::MemoryPolicy
