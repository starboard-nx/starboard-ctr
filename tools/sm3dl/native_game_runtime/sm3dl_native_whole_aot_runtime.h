#pragma once

#include "recomp/a32_runtime.h"
#include "recomp/a32_vfp_binary64.h"
#include "sm3dl_aot_architectural_state.h"
#include "sm3dl_native_a32_vfp_aarch64.h"
#include "sm3dl_native_a32_vfp_fast.h"
#include "sm3dl_native_a32_vfp_ops.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

// Hot/cold attributes for generated-code helpers (see sm3dl_native_a32_memory.h).
#ifndef SM3DL_AOT_HOT
#if defined(__GNUC__) && !defined(__clang__)
#define SM3DL_AOT_HOT inline __attribute__((always_inline))
#define SM3DL_AOT_COLD __attribute__((noinline, cold))
#else
#define SM3DL_AOT_HOT inline
#define SM3DL_AOT_COLD
#endif
#endif

// Per-call statistics in generated code (direct, indirect and resolved
// indirect calls). They feed only the host summary JSON, never guest state,
// scheduling or the block budget, so a lean product build may compile them
// out (SM3DL_WHOLE_AOT_LEAN_STATS on the targets that compile generated
// shards and the native overrides). Only non-inline generated/override
// function bodies use this macro, so the definition may differ per target.
// Exits (SVC, block limit, fault, unsupported) and external calls are rare
// and keep their counters: whole_aot_block_limit_exits feeds boot-status.
#ifndef SM3DL_AOT_STAT
#if defined(SM3DL_WHOLE_AOT_LEAN_STATS)
#define SM3DL_AOT_STAT(counter) static_cast<void>(0)
#else
#define SM3DL_AOT_STAT(counter) static_cast<void>(++(counter))
#endif
#endif

namespace Sm3dlNativeGame {

class NativeA32Memory;

struct Sm3dlWholeAotStats {
    uint64_t Calls = 0;
    uint64_t DirectCalls = 0;
    uint64_t IndirectCalls = 0;
    uint64_t ResolvedIndirectCalls = 0;
    uint64_t ExternalCalls = 0;
    uint64_t SvcExits = 0;
    uint64_t BlockLimitExits = 0;
    uint64_t MemoryFaults = 0;
    uint64_t UnsupportedExits = 0;
};

struct Sm3dlWholeAotFrame {
    sm3dl::recomp::a32::GuestState& Guest;

    explicit Sm3dlWholeAotFrame(
        sm3dl::recomp::a32::GuestState& state) noexcept
        : Guest(state) {
    }
};

enum class Sm3dlWholeAotFlowKind : uint8_t {
    Returned,
    Branch,
    Svc,
    BlockLimit,
    MemoryFault,
    Unsupported,
};

// SM3DL_WHOLE_AOT_FLOW_IN_REGISTERS (default 1): the flow is 16 bytes. Every
// generated function returns one, and AAPCS64 returns a composite of up to 16
// bytes in x0/x1 in both cases, but GCC (16.1, AArch64) builds the 12-byte
// layout (a byte, padding and two words) in a stack temporary at every return
// and call site (store, reload, store again before the shared epilogue). The
// explicit fourth word removes the padding; GCC then assembles the flow
// directly in x0/x1. Purely a layout change: Reserved is always zero and
// nothing reads it. 0 restores the previous layout (for A/B); the whole
// program (runtime, shards, overrides) must be built with the same value.
#ifndef SM3DL_WHOLE_AOT_FLOW_IN_REGISTERS
#define SM3DL_WHOLE_AOT_FLOW_IN_REGISTERS 1
#endif

struct Sm3dlWholeAotFlow {
    Sm3dlWholeAotFlowKind Kind = Sm3dlWholeAotFlowKind::Unsupported;
    uint32_t Pc = 0;
    uint32_t Detail = 0;
#if SM3DL_WHOLE_AOT_FLOW_IN_REGISTERS
    uint32_t Reserved = 0;
#endif
};
static_assert(sizeof(Sm3dlWholeAotFlow) ==
              (SM3DL_WHOLE_AOT_FLOW_IN_REGISTERS ? 16U : 12U));

struct Sm3dlWholeAotObservableExit final {
    uint32_t Pc = 0;
};

struct Sm3dlWholeAotObservableExitSnapshot final {
    sm3dl::recomp::a32::GuestState State{};
    uint32_t Pc = 0;
    bool Valid = false;
};

// Block-entry callbacks are sparse (normally a few hundred PCs) but every
// guest basic block has to decide whether one applies.  This small
// no-false-negative filter rejects almost all non-hook PCs before the exact
// sorted lookup.  A positive result remains only a hint; callers must still
// use the exact list to reject hash collisions.
struct Sm3dlAotBlockEntryFilter final {
    static constexpr size_t kBitCount = 4096U;
    static constexpr size_t kWordCount = kBitCount / 64U;

    std::array<uint64_t, kWordCount> Words{};

    static constexpr size_t BitIndex(uint32_t pc) noexcept {
        const uint32_t instructionIndex = pc >> 2U;
        const uint32_t hash = instructionIndex * 2654435761U;
        return static_cast<size_t>(hash >> 20U);
    }

    void Insert(uint32_t pc) noexcept {
        const size_t bitIndex = BitIndex(pc);
        Words[bitIndex >> 6U] |= uint64_t{1} << (bitIndex & 63U);
    }

    SM3DL_AOT_HOT bool MayContain(uint32_t pc) const noexcept {
        const size_t bitIndex = BitIndex(pc);
        return (Words[bitIndex >> 6U] &
                (uint64_t{1} << (bitIndex & 63U))) != 0U;
    }

    static constexpr Sm3dlAotBlockEntryFilter Everything() noexcept {
        Sm3dlAotBlockEntryFilter filter{};
        for (auto& word : filter.Words) word = ~uint64_t{0};
        return filter;
    }
};

// Block-entry gate: one filter that is a superset of the blocks for which
// Sm3dlAotShouldNotifyBlock can return true. No callback: nothing passes. A
// callback for every block (empty list) or a list without a filter: every
// block passes and the exact decision is made in the cold path. Otherwise the
// caller's filter, which already rejects only PCs outside the list.
inline constexpr Sm3dlAotBlockEntryFilter kSm3dlAotBlockEntryGateNone{};
inline constexpr Sm3dlAotBlockEntryFilter kSm3dlAotBlockEntryGateAll =
    Sm3dlAotBlockEntryFilter::Everything();

constexpr const Sm3dlAotBlockEntryFilter* Sm3dlAotBlockEntryGateFor(
    sm3dl::recomp::a32::BlockEntryCallback blockEntry, size_t pcCount,
    const Sm3dlAotBlockEntryFilter* filter) noexcept {
    if (blockEntry == nullptr) return &kSm3dlAotBlockEntryGateNone;
    if (pcCount == 0U || filter == nullptr) return &kSm3dlAotBlockEntryGateAll;
    return filter;
}

inline thread_local bool gSm3dlWholeAotExecutionActive = false;
inline thread_local Sm3dlWholeAotObservableExitSnapshot
    gSm3dlWholeAotObservableExitSnapshot{};

class Sm3dlWholeAotExecutionScope final {
public:
    Sm3dlWholeAotExecutionScope() noexcept
        : mPrevious(gSm3dlWholeAotExecutionActive) {
        gSm3dlWholeAotExecutionActive = true;
    }

    Sm3dlWholeAotExecutionScope(const Sm3dlWholeAotExecutionScope&) = delete;
    Sm3dlWholeAotExecutionScope& operator=(
        const Sm3dlWholeAotExecutionScope&) = delete;

    ~Sm3dlWholeAotExecutionScope() noexcept {
        gSm3dlWholeAotExecutionActive = mPrevious;
    }

private:
    bool mPrevious = false;
};

inline bool Sm3dlWholeAotExecutionActive() noexcept {
    return gSm3dlWholeAotExecutionActive;
}

[[noreturn]] inline void Sm3dlWholeAotExitAt(uint32_t pc) {
    gSm3dlWholeAotObservableExitSnapshot.Valid = false;
    throw Sm3dlWholeAotObservableExit{pc};
}

[[noreturn]] inline void Sm3dlWholeAotExitAt(
    uint32_t pc, const sm3dl::recomp::a32::GuestState& state) {
    gSm3dlWholeAotObservableExitSnapshot = {state, pc, true};
    throw Sm3dlWholeAotObservableExit{pc};
}

inline bool Sm3dlWholeAotTakeObservableExitSnapshot(
    uint32_t pc, sm3dl::recomp::a32::GuestState* state) noexcept {
    auto& snapshot = gSm3dlWholeAotObservableExitSnapshot;
    const bool available =
        snapshot.Valid && snapshot.Pc == pc && state != nullptr;
    if (available) {
        *state = snapshot.State;
    }
    snapshot.Valid = false;
    return available;
}

using Sm3dlWholeAotExternalCall = Sm3dlWholeAotFlow (*)(
    uint32_t entry,
    Sm3dlWholeAotFrame& frame,
    NativeA32Memory& memory);

struct Sm3dlWholeAotContext {
    // The block budget is the last argument; there is no "consumed" argument
    // any more (it is derived, see BlocksConsumed()). Code generated for the
    // previous layout, which passed (budget, 0U), therefore no longer
    // compiles instead of silently starting from a wrong budget.
    Sm3dlWholeAotContext(
        NativeA32Memory& memory, sm3dl::recomp::a32::MemoryBus& callbackMemory,
        Sm3dlWholeAotStats& stats, Sm3dlWholeAotExternalCall externalCall = nullptr,
        sm3dl::recomp::a32::BlockEntryCallback blockEntry = nullptr,
        void* blockEntryUser = nullptr, const uint32_t* blockEntryPcs = nullptr,
        size_t blockEntryPcCount = 0,
        const Sm3dlAotBlockEntryFilter* blockEntryFilter = nullptr,
        bool skipFirstBlockEntry = false, uint32_t blockBudget = 0,
        bool enableSm3dlExternalAccess = false) noexcept
        : Memory(memory), CallbackMemory(callbackMemory), Stats(stats),
          ExternalCall(externalCall), BlockEntry(blockEntry),
          BlockEntryUser(blockEntryUser), BlockEntryPcs(blockEntryPcs),
          BlockEntryPcCount(blockEntryPcCount),
          BlockEntryFilter(blockEntryFilter),
          SkipFirstBlockEntry(skipFirstBlockEntry),
          EnableSm3dlExternalAccess(enableSm3dlExternalAccess),
          BlocksRemaining(blockBudget), BlockBudget(blockBudget),
          BlockEntryGate(Sm3dlAotBlockEntryGateFor(
              blockEntry, blockEntryPcCount, blockEntryFilter)) {}

    NativeA32Memory& Memory;
    sm3dl::recomp::a32::MemoryBus& CallbackMemory;
    Sm3dlWholeAotStats& Stats;
    Sm3dlWholeAotExternalCall ExternalCall = nullptr;
    sm3dl::recomp::a32::BlockEntryCallback BlockEntry = nullptr;
    void* BlockEntryUser = nullptr;
    // A non-empty filtered list is sorted by the runtime producer.
    const uint32_t* BlockEntryPcs = nullptr;
    size_t BlockEntryPcCount = 0;
    const Sm3dlAotBlockEntryFilter* BlockEntryFilter = nullptr;
    bool SkipFirstBlockEntry = false;
    bool EnableSm3dlExternalAccess = false;
    // Every consumer of the budget only decrements BlocksRemaining (no refunds),
    // so the consumed count is BlockBudget - BlocksRemaining and the generated
    // block entry maintains a single counter. Set both with ResetBlockBudget().
    uint32_t BlocksRemaining = 0;
    uint32_t BlockBudget = 0;
    // Derived from BlockEntry/BlockEntryPcCount/BlockEntryFilter when the
    // context is constructed. Code that changes any of those three afterwards
    // must call RefreshBlockEntryGate(), or blocks it newly hooks can be
    // skipped by the generated block entry.
    const Sm3dlAotBlockEntryFilter* BlockEntryGate = nullptr;

    uint32_t BlocksConsumed() const noexcept {
        return BlockBudget - BlocksRemaining;
    }

    void ResetBlockBudget(uint32_t budget) noexcept {
        BlocksRemaining = budget;
        BlockBudget = budget;
    }

    void RefreshBlockEntryGate() noexcept {
        BlockEntryGate = Sm3dlAotBlockEntryGateFor(
            BlockEntry, BlockEntryPcCount, BlockEntryFilter);
    }
};

struct Sm3dlAotExternalStateAccess final {
    uint16_t InputGprs = 0x7FFFU;
    uint16_t OutputGprs = 0x7FFFU;
    bool InputFlags = true;
    bool OutputFlags = true;
};

// The product's hand-written native helpers have a smaller architectural ABI
// than an arbitrary guest callback. Direct AOT calls pass literal entries, so
// this constexpr lookup folds away at each callsite and avoids round-tripping
// all fifteen promoted GPRs and NZCV for the hottest helpers. Unknown entries
// retain the conservative full-state boundary.
// Only applies when explicitly enabled (SM3DL manual-override mode). Generic
// titles or conservative paths leave enableSm3dlOverrides false so unknown
// guest code at these addresses always flushes/reloads full state.
constexpr Sm3dlAotExternalStateAccess Sm3dlAotExternalStateAccessFor(
    uint32_t entry, bool enableSm3dlOverrides = false) noexcept {
    if (!enableSm3dlOverrides) {
        return {};
    }
    constexpr uint16_t R0 = 1U << 0U;
    constexpr uint16_t R1 = 1U << 1U;
    constexpr uint16_t R2 = 1U << 2U;
    constexpr uint16_t R3 = 1U << 3U;
    constexpr uint16_t Sp = 1U << 13U;
    constexpr uint16_t Lr = 1U << 14U;
    // Europe v0 and Japan v0, then North America v0.3.0 (the same functions 8
    // bytes lower): none of these addresses starts a function in the other build.
    switch (entry) {
    case 0x00307BD8U: // PicaCommandWriterWriteRegisterRange
    case 0x00307BD0U:
        return {static_cast<uint16_t>(R0 | R1 | R2 | R3 | Sp | Lr),
                0U, false, false};
    case 0x0036C174U: // Mtx3x4Multiply
    case 0x0036C16CU:
        return {static_cast<uint16_t>(R0 | R1 | R2 | Lr),
                static_cast<uint16_t>(R1 | R2), false, false};
    case 0x00372224U: // Mtx3x4CopyIfDistinct
    case 0x0037221CU:
        return {static_cast<uint16_t>(R0 | R1 | Lr),
                0U, false, false};
    default:
        return {};
    }
}

SM3DL_AOT_HOT bool Sm3dlAotConsumeBlock(Sm3dlWholeAotContext& context) noexcept {
    if (context.BlocksRemaining == 0U) {
        return false;
    }
    --context.BlocksRemaining;
    return true;
}

inline bool Sm3dlAotShouldNotifyBlock(
    const Sm3dlWholeAotContext& context, uint32_t pc,
    bool firstBlock) noexcept {
    if (context.BlockEntry == nullptr ||
        (firstBlock && context.SkipFirstBlockEntry)) {
        return false;
    }
    if (context.BlockEntryPcCount == 0U) {
        return true;
    }
    if (context.BlockEntryFilter != nullptr &&
        !context.BlockEntryFilter->MayContain(pc)) {
        return false;
    }
    return std::binary_search(
        context.BlockEntryPcs,
        context.BlockEntryPcs + context.BlockEntryPcCount, pc);
}

inline bool Sm3dlAotEnterBlock(
    Sm3dlWholeAotContext& context, Sm3dlWholeAotFrame& frame,
    uint32_t pc) {
    const bool firstBlock = context.BlocksConsumed() == 0U;
    if (!Sm3dlAotConsumeBlock(context)) {
        return false;
    }
    if (!Sm3dlAotShouldNotifyBlock(context, pc, firstBlock)) {
        return true;
    }
    Sm3dlGuestFpHostCallScope hostFp(frame.Guest.fpscr);
    context.BlockEntry(pc, frame.Guest, context.CallbackMemory,
                       context.BlockEntryUser);
    return true;
}

inline bool Sm3dlAotEnterBlock(
    Sm3dlWholeAotContext& context, Sm3dlWholeAotFrame& frame,
    Sm3dlAotArchitecturalState& state, uint32_t pc) {
    const bool firstBlock = context.BlocksConsumed() == 0U;
    if (!Sm3dlAotConsumeBlock(context)) {
        return false;
    }
    if (!Sm3dlAotShouldNotifyBlock(context, pc, firstBlock)) {
        return true;
    }
    state.Flush(0x7FFFU, true);
    {
        Sm3dlGuestFpHostCallScope hostFp(frame.Guest.fpscr);
        context.BlockEntry(pc, frame.Guest, context.CallbackMemory,
                           context.BlockEntryUser);
    }
    state.Reload(0x7FFFU, true);
    return true;
}

// Cold half of the generated block entry: exact hook membership (sorted
// search), state flush, callback and reload. Reached only when a callback is
// installed and the no-false-negative bitmap does not exclude the PC.
template <typename CommitState, typename ReloadState>
SM3DL_AOT_COLD bool Sm3dlAotEnterBlockSlow(
    Sm3dlWholeAotContext& context, Sm3dlWholeAotFrame& frame,
    Sm3dlAotArchitecturalState& state, uint32_t pc, bool firstBlock,
    CommitState& commitState, ReloadState& reloadState) {
    if (!Sm3dlAotShouldNotifyBlock(context, pc, firstBlock)) {
        return true;
    }
    commitState();
    state.Flush(0x7FFFU, true);
    {
        Sm3dlGuestFpHostCallScope hostFp(frame.Guest.fpscr);
        context.BlockEntry(pc, frame.Guest, context.CallbackMemory,
                           context.BlockEntryUser);
    }
    state.Reload(0x7FFFU, true);
    reloadState();
    return true;
}

// Hot half, inlined into every generated block: budget accounting plus one
// gate test (BlockEntryGate). The gate passes every block for which
// Sm3dlAotShouldNotifyBlock can be true, so a rejection is exactly one of its
// early "false" results; the cold half still evaluates it in full. The PC is a
// literal, so the gate test is one load of a fixed word and one bit test.
// "First block" is decided after consumption: nothing was consumed before
// this block exactly when one block is consumed after it.
template <typename CommitState, typename ReloadState>
SM3DL_AOT_HOT bool Sm3dlAotEnterBlock(
    Sm3dlWholeAotContext& context, Sm3dlWholeAotFrame& frame,
    Sm3dlAotArchitecturalState& state, uint32_t pc,
    CommitState&& commitState, ReloadState&& reloadState) {
    if (!Sm3dlAotConsumeBlock(context)) {
        return false;
    }
#if defined(SM3DL_WHOLE_AOT_NO_BLOCK_ENTRY_HOOKS)
    // Built for a title that installs no block-entry hook
    // (SM3DL_WHOLE_AOT_BLOCK_ENTRY_HOOKS=OFF): the gate would reject every
    // block, so it is not tested. The window refuses to start a run that
    // needs a hook with such a build.
    (void)frame;
    (void)state;
    (void)pc;
    (void)commitState;
    (void)reloadState;
    return true;
#else
    if (!context.BlockEntryGate->MayContain(pc)) [[likely]] {
        return true;
    }
    return Sm3dlAotEnterBlockSlow(context, frame, state, pc,
                                  context.BlocksConsumed() == 1U,
                                  commitState, reloadState);
#endif
}

inline Sm3dlWholeAotFlow Sm3dlAotCallExternal(
    Sm3dlWholeAotContext& context,
    uint32_t entry,
    Sm3dlWholeAotFrame& frame) noexcept {
    ++context.Stats.ExternalCalls;
    if (context.ExternalCall == nullptr) {
        return {Sm3dlWholeAotFlowKind::Unsupported, entry, 0};
    }
    Sm3dlGuestFpHostCallScope hostFp(frame.Guest.fpscr);
    return context.ExternalCall(entry, frame, context.Memory);
}

inline Sm3dlWholeAotFlow Sm3dlAotCallExternal(
    Sm3dlWholeAotContext& context, uint32_t entry,
    Sm3dlWholeAotFrame& frame,
    Sm3dlAotArchitecturalState& state) noexcept {
    const auto access = Sm3dlAotExternalStateAccessFor(
        entry, context.EnableSm3dlExternalAccess);
    state.Flush(access.InputGprs, access.InputFlags);
    const Sm3dlWholeAotFlow flow = Sm3dlAotCallExternal(context, entry, frame);
    state.Reload(access.OutputGprs, access.OutputFlags);
    return flow;
}

template <typename CommitState, typename ReloadState>
inline Sm3dlWholeAotFlow Sm3dlAotCallExternal(
    Sm3dlWholeAotContext& context, uint32_t entry,
    Sm3dlWholeAotFrame& frame, Sm3dlAotArchitecturalState& state,
    CommitState&& commitState, ReloadState&& reloadState) noexcept {
    commitState();
    const auto access = Sm3dlAotExternalStateAccessFor(
        entry, context.EnableSm3dlExternalAccess);
    state.Flush(access.InputGprs, access.InputFlags);
    const Sm3dlWholeAotFlow flow = Sm3dlAotCallExternal(context, entry, frame);
    state.Reload(access.OutputGprs, access.OutputFlags);
    reloadState();
    return flow;
}

inline Sm3dlWholeAotFlow Sm3dlAotReturned(uint32_t target) noexcept {
    return {Sm3dlWholeAotFlowKind::Returned, target, 0};
}

inline Sm3dlWholeAotFlow Sm3dlAotBranch(uint32_t target) noexcept {
    return {Sm3dlWholeAotFlowKind::Branch, target, 0};
}

inline Sm3dlWholeAotFlow Sm3dlAotSvc(
    Sm3dlWholeAotContext& context, uint32_t pc,
    uint32_t immediate) noexcept {
    ++context.Stats.SvcExits;
    return {Sm3dlWholeAotFlowKind::Svc, pc, immediate};
}

inline Sm3dlWholeAotFlow Sm3dlAotBlockLimit(
    Sm3dlWholeAotContext& context, uint32_t pc) noexcept {
    ++context.Stats.BlockLimitExits;
    return {Sm3dlWholeAotFlowKind::BlockLimit, pc, 0};
}

inline Sm3dlWholeAotFlow Sm3dlAotMemoryFault(
    Sm3dlWholeAotContext& context, uint32_t pc, uint32_t address) noexcept {
    ++context.Stats.MemoryFaults;
    return {Sm3dlWholeAotFlowKind::MemoryFault, pc, address};
}

inline void Sm3dlAotSetNz(
    Sm3dlWholeAotFrame& frame, uint32_t value) noexcept {
    using namespace sm3dl::recomp::a32;
    frame.Guest.cpsr =
        (frame.Guest.cpsr & ~(kFlagN | kFlagZ)) |
        (value & kFlagN) | (value == 0 ? kFlagZ : 0);
}

inline void Sm3dlAotSetNz64(
    Sm3dlWholeAotFrame& frame, uint64_t value) noexcept {
    using namespace sm3dl::recomp::a32;
    frame.Guest.cpsr =
        (frame.Guest.cpsr & ~(kFlagN | kFlagZ)) |
        ((value & 0x8000000000000000ULL) != 0U ? kFlagN : 0U) |
        (value == 0U ? kFlagZ : 0U);
}

inline void Sm3dlAotSetLogicalFlags(
    Sm3dlWholeAotFrame& frame, uint32_t value, bool carry) noexcept {
    using namespace sm3dl::recomp::a32;
    frame.Guest.cpsr =
        (frame.Guest.cpsr & ~(kFlagN | kFlagZ | kFlagC)) |
        (value & kFlagN) | (value == 0 ? kFlagZ : 0) |
        (carry ? kFlagC : 0);
}

inline uint32_t Sm3dlAotSaturateSigned32(
    int64_t value, bool& saturated) noexcept {
    constexpr int64_t low = -INT64_C(2147483648);
    constexpr int64_t high = INT64_C(2147483647);
    if (value < low) {
        saturated = true;
        return 0x80000000U;
    }
    if (value > high) {
        saturated = true;
        return 0x7FFFFFFFU;
    }
    return static_cast<uint32_t>(value);
}

inline void Sm3dlAotSetSaturationFlag(
    Sm3dlWholeAotFrame& frame, bool saturated) noexcept {
    if (saturated) {
        frame.Guest.cpsr |= 1U << 27U;
    }
}

struct Sm3dlAotShiftResult {
    uint32_t Value = 0;
    bool Carry = false;
};

inline uint32_t Sm3dlAotAsr(uint32_t value, uint32_t amount) noexcept;
inline uint32_t Sm3dlAotRor(uint32_t value, uint32_t amount) noexcept;

inline Sm3dlAotShiftResult Sm3dlAotShiftImmediate(
    uint32_t value, uint32_t type, uint32_t amount,
    bool oldCarry) noexcept {
    switch (type & 3U) {
    case 0U: // LSL
        if (amount == 0U) return {value, oldCarry};
        return {value << amount, ((value >> (32U - amount)) & 1U) != 0U};
    case 1U: // LSR; an encoded zero means 32.
        if (amount == 0U) return {0U, (value & 0x80000000U) != 0U};
        return {value >> amount, ((value >> (amount - 1U)) & 1U) != 0U};
    case 2U: // ASR; an encoded zero means 32.
        if (amount == 0U) {
            const bool sign = (value & 0x80000000U) != 0U;
            return {sign ? 0xFFFFFFFFU : 0U, sign};
        }
        return {Sm3dlAotAsr(value, amount),
                ((value >> (amount - 1U)) & 1U) != 0U};
    default: // ROR, with encoded zero selecting RRX.
        if (amount == 0U) {
            return {(oldCarry ? 0x80000000U : 0U) | (value >> 1U),
                    (value & 1U) != 0U};
        }
        const uint32_t rotated = Sm3dlAotRor(value, amount);
        return {rotated, (rotated & 0x80000000U) != 0U};
    }
}

inline Sm3dlAotShiftResult Sm3dlAotShiftRegister(
    uint32_t value, uint32_t type, uint32_t amount,
    bool oldCarry) noexcept {
    amount &= 0xFFU;
    if (amount == 0U) return {value, oldCarry};
    switch (type & 3U) {
    case 0U: // LSL
        if (amount < 32U) {
            return {value << amount,
                    ((value >> (32U - amount)) & 1U) != 0U};
        }
        return {0U, amount == 32U && (value & 1U) != 0U};
    case 1U: // LSR
        if (amount < 32U) {
            return {value >> amount,
                    ((value >> (amount - 1U)) & 1U) != 0U};
        }
        return {0U, amount == 32U && (value & 0x80000000U) != 0U};
    case 2U: { // ASR
        const bool sign = (value & 0x80000000U) != 0U;
        if (amount >= 32U) return {sign ? 0xFFFFFFFFU : 0U, sign};
        return {Sm3dlAotAsr(value, amount),
                ((value >> (amount - 1U)) & 1U) != 0U};
    }
    default: { // ROR
        const uint32_t rotation = amount & 31U;
        if (rotation == 0U) return {value, (value & 0x80000000U) != 0U};
        const uint32_t rotated = Sm3dlAotRor(value, rotation);
        return {rotated, (rotated & 0x80000000U) != 0U};
    }
    }
}

inline void Sm3dlAotSetSubtractFlags(
    Sm3dlWholeAotFrame& frame, uint32_t left, uint32_t right) noexcept {
    using namespace sm3dl::recomp::a32;
    const uint32_t value = left - right;
    frame.Guest.cpsr =
        (frame.Guest.cpsr & ~(kFlagN | kFlagZ | kFlagC | kFlagV)) |
        (value & kFlagN) | (value == 0 ? kFlagZ : 0) |
        (left >= right ? kFlagC : 0) |
        ((((left ^ right) & (left ^ value)) & kFlagN) != 0 ? kFlagV : 0);
}

inline void Sm3dlAotSetAddFlags(
    Sm3dlWholeAotFrame& frame, uint32_t left, uint32_t right) noexcept {
    using namespace sm3dl::recomp::a32;
    const uint32_t value = left + right;
    const uint64_t wide = static_cast<uint64_t>(left) + right;
    frame.Guest.cpsr =
        (frame.Guest.cpsr & ~(kFlagN | kFlagZ | kFlagC | kFlagV)) |
        (value & kFlagN) | (value == 0 ? kFlagZ : 0) |
        (wide > 0xFFFFFFFFULL ? kFlagC : 0) |
        (((~(left ^ right) & (left ^ value)) & kFlagN) != 0 ? kFlagV : 0);
}

inline uint32_t Sm3dlAotAddWithCarry(
    Sm3dlWholeAotFrame& frame, uint32_t left, uint32_t right,
    bool carryIn, bool setFlags) noexcept {
    using namespace sm3dl::recomp::a32;
    const uint64_t wide = static_cast<uint64_t>(left) + right +
                          (carryIn ? 1ULL : 0ULL);
    const uint32_t value = static_cast<uint32_t>(wide);
    if (setFlags) {
        frame.Guest.cpsr =
            (frame.Guest.cpsr & ~(kFlagN | kFlagZ | kFlagC | kFlagV)) |
            (value & kFlagN) | (value == 0 ? kFlagZ : 0) |
            (wide > 0xFFFFFFFFULL ? kFlagC : 0) |
            (((~(left ^ right) & (left ^ value)) & kFlagN) != 0
                 ? kFlagV
                 : 0);
    }
    return value;
}

inline uint32_t Sm3dlAotLsl(uint32_t value, uint32_t amount) noexcept {
    if (amount == 0) {
        return value;
    }
    return amount < 32 ? value << amount : 0;
}

inline uint32_t Sm3dlAotLsr(uint32_t value, uint32_t amount) noexcept {
    amount = amount == 0 ? 32 : amount;
    return amount < 32 ? value >> amount : 0;
}

inline uint32_t Sm3dlAotAsr(uint32_t value, uint32_t amount) noexcept {
    amount = amount == 0 ? 32 : amount;
    if (amount >= 32) {
        return (value & 0x80000000U) != 0 ? 0xFFFFFFFFU : 0;
    }
    return (value >> amount) |
           ((value & 0x80000000U) != 0
                ? 0xFFFFFFFFU << (32 - amount)
                : 0);
}

inline uint32_t Sm3dlAotRor(uint32_t value, uint32_t amount) noexcept {
    amount &= 31;
    return amount == 0 ? value
                       : (value >> amount) | (value << (32 - amount));
}

inline void Sm3dlAotCommitVfp(
    uint32_t& destination,
    uint32_t& fpscr,
    sm3dl::recomp::a32::VfpBinary32Result result) noexcept {
    destination = result.value;
    fpscr |= result.exception_flags;
}

// Cold half of the block entry of a function with promoted registers
// (generator --promote-registers). The caller has already consumed the block
// and made state and context exact (it stores its possibly dirty registers,
// flags and BlocksRemaining; clean locals already equal state), and reloads
// every local afterwards; nothing local is passed here, so no local escapes. "First block" is decided after consumption, exactly as
// in Sm3dlAotEnterBlock. Kept at the end of the header so that the lines
// above (and the PGO data of code built from them) do not move.
SM3DL_AOT_COLD inline void Sm3dlAotRunBlockEntryHook(
    Sm3dlWholeAotContext& context, Sm3dlWholeAotFrame& frame,
    Sm3dlAotArchitecturalState& state, uint32_t pc) {
    if (!Sm3dlAotShouldNotifyBlock(context, pc, context.BlocksConsumed() == 1U)) {
        return;
    }
    state.Flush(0x7FFFU, true);
    {
        Sm3dlGuestFpHostCallScope hostFp(frame.Guest.fpscr);
        context.BlockEntry(pc, frame.Guest, context.CallbackMemory,
                           context.BlockEntryUser);
    }
    state.Reload(0x7FFFU, true);
}

} // namespace Sm3dlNativeGame
