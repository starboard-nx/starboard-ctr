#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <iosfwd>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace Sm3dlNativeGame {

// Host symbol provided to a dynamically loaded AArch64 title AOT module.
struct SwitchElfImport {
    const char* Name = nullptr;
    uintptr_t Address = 0U;
};

struct SwitchElfSegment {
    uint64_t FileOffset = 0U;
    uint64_t VirtualAddress = 0U;
    uint64_t FileSize = 0U;
    uint64_t MemorySize = 0U;
    uint64_t PageStart = 0U;
    uint64_t PageEnd = 0U;
    uint32_t Flags = 0U;  // PF_X=1, PF_W=2, PF_R=4
};

struct SwitchElfLayout {
    static constexpr uint32_t kPfX = 1U;
    static constexpr uint32_t kPfW = 2U;
    static constexpr uint32_t kPfR = 4U;

    std::vector<SwitchElfSegment> Segments;
    uint64_t TotalMemorySize = 0U;
    // Page-aligned boundary separating read/execute pages [0, RxSpan) from
    // read/write pages [RxSpan, TotalMemorySize). Valid when SplitRxRwValid.
    uint64_t RxSpan = 0U;
    bool SplitRxRwValid = false;

    uint64_t RelaVaddr = 0U;
    uint64_t RelaSize = 0U;
    uint64_t RelaEnt = 0U;

    uint64_t JmpRelVaddr = 0U;
    uint64_t JmpRelSize = 0U;
    uint64_t PltRelType = 0U;

    uint64_t SymTabVaddr = 0U;
    uint64_t SymEnt = 0U;
    uint64_t SymCount = 0U;

    uint64_t StrTabVaddr = 0U;
    uint64_t StrTabSize = 0U;

    uint64_t InitArrayVaddr = 0U;
    uint64_t InitArraySize = 0U;
    uint64_t FiniArrayVaddr = 0U;
    uint64_t FiniArraySize = 0U;

    uint64_t EhFrameVaddr = 0U;
    uint64_t EhFrameSize = 0U;

    bool HasTls = false;
    uint64_t TlsFileOffset = 0U;
    uint64_t TlsFileSize = 0U;
    uint64_t TlsMemSize = 0U;
    uint64_t TlsAlign = 16U;

    // AArch64 Variant I TLS data offset from TP (max(16, p_align)).
    [[nodiscard]] uint64_t TlsDataOffset() const noexcept {
        const uint64_t align = TlsAlign < 16U ? 16U : TlsAlign;
        return (16U + align - 1U) & ~(align - 1U);
    }
};

// Parses and validates a 64-bit little-endian AArch64 ET_DYN ELF image.
[[nodiscard]] bool ParseAArch64SharedElf(std::span<const uint8_t> image,
                                         SwitchElfLayout& out,
                                         std::string* error = nullptr);

// Parses and validates a 64-bit little-endian AArch64 ET_DYN ELF directly
// from a seekable binary stream without buffering the full file in memory.
[[nodiscard]] bool ParseAArch64SharedElfStream(std::istream& stream,
                                               uint64_t fileSize,
                                               SwitchElfLayout& out,
                                               std::string* error = nullptr);

// Copies PT_LOAD segments into a contiguous zero-initialized buffer of size
// layout.TotalMemorySize.
[[nodiscard]] bool MaterializeAArch64ElfImage(std::span<const uint8_t> fileImage,
                                              const SwitchElfLayout& layout,
                                              std::span<uint8_t> destImage,
                                              std::string* error = nullptr);

// Streams PT_LOAD segments directly from a seekable binary stream into a
// contiguous zero-initialized buffer of size layout.TotalMemorySize.
[[nodiscard]] bool MaterializeAArch64ElfFromStream(std::istream& stream,
                                                   uint64_t fileSize,
                                                   const SwitchElfLayout& layout,
                                                   std::span<uint8_t> destImage,
                                                   std::string* error = nullptr);

// Applies AArch64 dynamic relocations (RELATIVE, ABS64, GLOB_DAT, JUMP_SLOT)
// directly into the materialized writable buffer using runtimeLoadBias.
[[nodiscard]] bool ApplyAArch64ElfRelocations(const SwitchElfLayout& layout,
                                              std::span<uint8_t> materializedImage,
                                              uintptr_t runtimeLoadBias,
                                              std::span<const SwitchElfImport> imports,
                                              std::string* error = nullptr);

// Looks up a defined exported dynamic symbol by name in a materialized image.
// Returns 0 if the symbol is absent or undefined.
[[nodiscard]] uintptr_t LookupAArch64ElfExport(const SwitchElfLayout& layout,
                                               std::span<const uint8_t> materializedImage,
                                               uintptr_t runtimeLoadBias,
                                               std::string_view symbolName) noexcept;

// Load-time AArch64 fast-ABI prologue patch specification (guest ARM32 PC -> host
// AArch64 fast-ABI trampoline entry). Applied strictly before RX code mapping.
// When PatchAtEntry is false (default), patches at `tbnz w0, #0` + 4 after the
// standard 48-byte `stp x23..x28` frame so mid-function resume (`w0 != 0`)
// remains intact. When PatchAtEntry is true, patches 16 bytes directly at
// function entry (`fnOff + 0`) for non-suspending leaf/library replacements
// that preserve all AAPCS64 callee-saved registers without pushing a frame.
struct SwitchElfAotProloguePatch {
    uint32_t GuestPc = 0U;
    uintptr_t TargetHostAddress = 0U;
    const char* Label = nullptr;
    bool PatchAtEntry = false;
};

// Applies validated 16-byte AArch64 fast-ABI trampolines directly inside a
// materialized writable plugin ELF image before it is mapped RX.
[[nodiscard]] size_t ApplySwitchElfAotProloguePatches(
    std::span<uint8_t> materializedImage,
    uintptr_t runtimeLoadBias,
    uint64_t queryExportOffset,
    std::span<const SwitchElfAotProloguePatch> patches) noexcept;

// Registers load-time AOT prologue patches applied when the Switch title plugin
// is materialized (must be called before the title plugin is loaded).
void SetSwitchElfAotProloguePatches(std::span<const SwitchElfAotProloguePatch> patches);

// Load-time AArch64 AOT immediate-constant patch applied within a single
// compiled guest function before RX code mapping (high-16 shifted `movz wRd`).
struct SwitchElfAotImm32Patch {
    uint32_t OwnerGuestPc = 0U;
    uint32_t OldImm32 = 0U;
    uint32_t NewImm32 = 0U;
    uint32_t MaxMatches = 4U;
};

// Rewrites validated `movz wRd, #(OldImm32 >> 16), lsl #16` instructions inside
// each patch's exact compiled guest function body before RX mapping.
[[nodiscard]] size_t ApplySwitchElfAotImm32Patches(
    std::span<uint8_t> materializedImage,
    uintptr_t runtimeLoadBias,
    uint64_t queryExportOffset,
    std::span<const SwitchElfAotImm32Patch> patches,
    size_t* outSitesPatched = nullptr) noexcept;

// Registers load-time AOT immediate patches applied when the Switch title
// plugin is materialized (must be called before the title plugin is loaded).
void SetSwitchElfAotImm32Patches(std::span<const SwitchElfAotImm32Patch> patches);

// Registers a one-shot callback invoked immediately after the ELF file
// descriptor closes (microSD bus becomes idle) and before MapAndFinalizeModule
// runs CPU relocations / AOT patching / code-memory mapping.
void SetSwitchElfPostReadCallback(std::function<void()> callback);

// Consumes and invokes any registered post-read callback at most once.
// Returns true if a callback was present and invoked.
bool InvokeSwitchElfPostReadCallbackOnce() noexcept;

// Page-aligned contiguous [Offset, Offset + Size) span within a mapped ELF
// image that stays inside a single PT_LOAD segment or inter-segment gap.
// Horizon OS requires svcUnmapProcessCodeMemory calls not to cross Code vs
// CodeData memory-state boundaries created by svcSetProcessMemoryPermission.
struct SwitchElfUnmapSpan {
    uint64_t Offset = 0U;
    uint64_t Size = 0U;
};

[[nodiscard]] std::vector<SwitchElfUnmapSpan> PlanSwitchElfUnmapSpans(
    const SwitchElfLayout& layout,
    uint64_t totalSize);

#if defined(__SWITCH__)
// Default host C/C++ ABI import table for Switch AArch64 whole-AOT title plugins.
[[nodiscard]] std::span<const SwitchElfImport> DefaultSwitchElfHostImports() noexcept;

// Maps and manages a dynamically loaded AArch64 shared title module on Switch
// using Horizon OS code memory (svcMapProcessCodeMemory or svcCreateCodeMemory).
class SwitchElfModule final {
  public:
    SwitchElfModule() noexcept = default;
    ~SwitchElfModule() noexcept;

    SwitchElfModule(const SwitchElfModule&) = delete;
    SwitchElfModule& operator=(const SwitchElfModule&) = delete;

    [[nodiscard]] bool LoadFromFile(const char* path,
                                    std::span<const SwitchElfImport> imports,
                                    std::string* error = nullptr);
    [[nodiscard]] bool LoadFromBytes(std::span<const uint8_t> fileBytes,
                                     std::span<const SwitchElfImport> imports,
                                     std::string* error = nullptr);
    void Unload() noexcept;

    [[nodiscard]] bool Loaded() const noexcept { return mBase != 0U; }
    [[nodiscard]] uintptr_t BaseAddress() const noexcept { return mBase; }
    [[nodiscard]] uint64_t MappedSize() const noexcept { return mBase != 0U ? mLayout.TotalMemorySize : 0U; }
    [[nodiscard]] const char* MappingMode() const noexcept { return mMappingMode; }
    [[nodiscard]] bool EhFrameRegistered() const noexcept { return mEhRegistered; }
    [[nodiscard]] bool HasIsolatedTls() const noexcept { return mOwnsTlsSlot; }
    [[nodiscard]] void* FindSymbol(std::string_view symbolName) const noexcept;

  private:
    [[nodiscard]] bool MapAndFinalizeModule(SwitchElfLayout&& layout,
                                            void* backing,
                                            std::vector<uint8_t>&& tlsInitData,
                                            std::span<const SwitchElfImport> imports,
                                            std::string* error);

    SwitchElfLayout mLayout{};
    uintptr_t mBase = 0U;
    void* mReservation = nullptr;
    void* mRxBacking = nullptr;
    void* mRwBacking = nullptr;
    uint64_t mRxSize = 0U;
    uint64_t mRwSize = 0U;
    uint32_t mRxHandle = 0U;
    uint32_t mRwHandle = 0U;
    bool mUsedProcessCodeMem = false;
    bool mEhRegistered = false;
    bool mOwnsTlsSlot = false;
    const void* mEhFramePtr = nullptr;
    alignas(16) uint8_t mEhObjectStorage[128]{};
    const char* mMappingMode = "unloaded";
    // Copy of the dynamic symbol and string tables for FindSymbol lookups after RX mapping.
    std::vector<uint8_t> mSymTabCopy;
    std::vector<uint8_t> mStrTabCopy;
};
#endif

} // namespace Sm3dlNativeGame
