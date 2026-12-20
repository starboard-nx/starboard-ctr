#pragma once

#include "sm3dl_native_whole_aot_runtime.h"
#include "sm3dl_title_aot_abi.h"

#include <cstddef>
#include <cstdint>
#include <span>

namespace Sm3dlNativeGame {

class NativeA32Memory;

std::span<const uint32_t> Sm3dlWholeAotEntryPoints() noexcept;

bool Sm3dlWholeAotPluginV2Available() noexcept;
bool Sm3dlWholeAotPluginObservesMemoryWrites() noexcept;
bool Sm3dlWholeAotPluginExecutionActive() noexcept;
[[noreturn]] void Sm3dlWholeAotPluginObservableExit(
    uint32_t pc, const sm3dl::recomp::a32::GuestState &state);

struct RustAotThumbFastEntry {
    uint32_t ThumbPc = 0U; // Odd guest PC (base | 1U)
    const void* Execute = nullptr;
};

void SetRustAotThumbFastEntries(
    std::span<const RustAotThumbFastEntry> entries) noexcept;

bool ExecuteSm3dlWholeAotFunction(
    uint32_t pc, sm3dl::recomp::a32::GuestState &state, NativeA32Memory &memory,
    sm3dl::recomp::a32::ExecutionResult *result, Sm3dlWholeAotStats *stats,
    Sm3dlWholeAotExternalCall externalCall, uint32_t blockBudget,
    uint32_t *blocksConsumed, sm3dl::recomp::a32::BlockEntryCallback blockEntry,
    void *blockEntryUser, const uint32_t *blockEntryPcs,
    size_t blockEntryPcCount, const Sm3dlAotBlockEntryFilter *blockEntryFilter,
    bool skipFirstBlockEntry, uint32_t stopPc);

} // namespace Sm3dlNativeGame
