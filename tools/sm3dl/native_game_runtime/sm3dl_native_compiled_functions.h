#pragma once

#include "recomp/a32_runtime.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace Sm3dlNativeGame {

class NativeA32Memory;

struct Sm3dlCompiledFunctionStats {
    uint64_t Calls = 0;
    uint64_t BytesProcessed = 0;
    uint64_t RetainedArmFallbacks = 0;
    uint64_t MemcpyOverlapFallbacks = 0;
    uint64_t MemcpyOverlapBytes = 0;
    uint64_t MemcpyDestinationAfterSourceFallbacks = 0;
    uint64_t MemcpyDestinationBeforeSourceFallbacks = 0;
    uint64_t Mtx3x4FastCalls = 0;
    uint64_t Mtx3x4SoftCalls = 0;
    uint64_t Mtx3x4ValidationCalls = 0;
    uint64_t Mtx3x4ValueMismatches = 0;
    uint64_t Mtx3x4FlagMismatches = 0;
    uint64_t WholeAotCalls = 0;
    uint64_t WholeAotDirectCalls = 0;
    uint64_t WholeAotIndirectCalls = 0;
    uint64_t WholeAotResolvedIndirectCalls = 0;
    uint64_t WholeAotExternalCalls = 0;
    uint64_t WholeAotSvcExits = 0;
    uint64_t WholeAotBlockLimitExits = 0;
    uint64_t WholeAotMemoryFaults = 0;
    uint64_t WholeAotUnsupportedExits = 0;
};

struct Sm3dlWholeAotExternalTarget {
    uint32_t Entry = 0;
    uint64_t Calls = 0;
    uint64_t ManualCompiledCalls = 0;
    uint64_t TimingSamples = 0;
    uint64_t TimingSampleNanoseconds = 0;
};

bool Sm3dlWholeAotAvailable() noexcept;

// Native overrides of guest functions (sm3dl_native_guest_overrides).
// No effect when the build does not compile them (precompiled whole-AOT module).
void SetSm3dlGuestOverridesActive(bool enabled) noexcept;
// Connects the guest profile to the native overrides (Sm3dlGuestOverrideProfileHook
// in sm3dl_native_guest_overrides.h); without overrides in the build, does nothing.
void RegisterSm3dlGuestOverrideProfileHook(
    sm3dl::recomp::a32::BlockEntryCallback callback,
    bool (*forwards)(const void* user, uint32_t first, uint32_t last) noexcept,
    void (*mark)(void* user, uint32_t pc) noexcept) noexcept;
// One line per override: entry, name, native runs and declines.
std::string DescribeSm3dlGuestOverrides();
std::span<const uint32_t> Sm3dlCompiledFunctionEntryPoints(
    bool includeWholeAot = true,
    bool includeManualCompiledFunctions = false) noexcept;
void ResetSm3dlCompiledFunctionStats() noexcept;
Sm3dlCompiledFunctionStats GetSm3dlCompiledFunctionStats() noexcept;
void SetSm3dlCompiledFunctionProfilingEnabled(bool enabled);
std::vector<Sm3dlWholeAotExternalTarget>
GetSm3dlWholeAotExternalTargets(size_t maximumTargets = 64U);

bool ExecuteSm3dlCompiledFunction(
    uint32_t pc,
    sm3dl::recomp::a32::GuestState& state,
    NativeA32Memory& memory,
    sm3dl::recomp::a32::ExecutionResult* result,
    uint32_t blockBudget = 1'000'000U,
    uint32_t* blocksConsumed = nullptr,
    sm3dl::recomp::a32::BlockEntryCallback blockEntry = nullptr,
    void* blockEntryUser = nullptr,
    const uint32_t* blockEntryPcs = nullptr,
    size_t blockEntryPcCount = 0U,
    bool skipFirstBlockEntry = false,
    bool enableManualCompiledFunctions = false,
    bool enableWholeAot = true,
    uint32_t stopPc = 0U);

bool ExecuteSm3dlCompiledFunction(
    uint32_t pc,
    sm3dl::recomp::a32::GuestState& state,
    sm3dl::recomp::a32::MemoryBus& memory,
    sm3dl::recomp::a32::ExecutionResult* result,
    void* user);

} // namespace Sm3dlNativeGame
