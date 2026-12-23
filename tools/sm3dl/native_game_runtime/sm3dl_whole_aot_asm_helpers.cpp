#include "sm3dl_whole_aot_asm_helpers.h"
#include "ctr_fast_libc_hle.h"
#include "ctr_yaz0_hle.h"
#include "sm3dl_native_a32_memory.h"
#include "sm3dl_native_load_boost.h"

#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>

#if !defined(SM3DL_NATIVE_DIRECT_AOT_PLUGIN)
namespace Sm3dlNativeGame::GeneratedWholeAot {

Sm3dlWholeAotFlow ExecuteSm3dlWholeAotIndirect(
    uint32_t pc, Sm3dlWholeAotFrame& frame,
    Sm3dlWholeAotContext& context, Sm3dlAotArchitecturalState& state);

} // namespace Sm3dlNativeGame::GeneratedWholeAot
#endif

namespace Sm3dlNativeGame {
namespace a32 = sm3dl::recomp::a32;

// Compile-time ABI contract checked against the fixed offsets emitted by
// tools/sm3dl/native_a32_runtime/whole_aot_aarch64_asm.py.
#if defined(__aarch64__)
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Winvalid-offsetof"
#endif
static_assert(sizeof(Sm3dlWholeAotFlow) == 16U);
static_assert(offsetof(Sm3dlWholeAotFlow, Kind) == 0U);
static_assert(offsetof(Sm3dlWholeAotFlow, Pc) == 4U);
static_assert(offsetof(Sm3dlWholeAotFlow, Detail) == 8U);
static_assert(offsetof(Sm3dlAotArchitecturalState, R) == 0U);
static_assert(offsetof(Sm3dlAotArchitecturalState, Flags) == 60U);
static_assert(sizeof(Sm3dlAotLazyFlags) == 4U);
static_assert(sizeof(Sm3dlAotArchitecturalState) == 80U);
static_assert(offsetof(Sm3dlWholeAotFrame, Guest) == 0U);
static_assert(sizeof(Sm3dlAsmRead64Result) == 16U);
static_assert(offsetof(Sm3dlAsmRead64Result, Value) == 0U);
static_assert(offsetof(Sm3dlAsmRead64Result, Ok) == 8U);
static_assert(offsetof(Sm3dlAsmRead64Result, FaultAddress) == 12U);
static_assert(offsetof(Sm3dlWholeAotContext, Memory) == 0U);
static_assert(offsetof(Sm3dlWholeAotContext, Stats) == 16U);
static_assert(offsetof(Sm3dlWholeAotStats, DirectCalls) == 8U);
// The generated code also counts these (whole_aot_aarch64_asm.py _OFF_STATS_*, rust_aot abi.rs OFF_STATS_*;
// tools/sm3dl/native_a32_runtime/test_aot_abi_offsets.py checks the three copies agree).
static_assert(offsetof(Sm3dlWholeAotStats, SvcExits) == 40U);
static_assert(offsetof(Sm3dlWholeAotStats, BlockLimitExits) == 48U);
static_assert(offsetof(Sm3dlWholeAotStats, MemoryFaults) == 56U);
static_assert(offsetof(Sm3dlWholeAotContext, BlocksRemaining) == 76U);
static_assert(offsetof(Sm3dlWholeAotContext, BlockBudget) == 80U);
static_assert(offsetof(Sm3dlWholeAotContext, BlockEntryGate) == 88U);
static_assert(offsetof(a32::GuestState, r) == 0U);
static_assert(offsetof(a32::GuestState, cpsr) == 64U);
static_assert(offsetof(a32::GuestState, fpscr) == 68U);
static_assert(offsetof(a32::GuestState, thread_pointer) == 72U);
static_assert(offsetof(a32::GuestState, vfp) == 76U);
static_assert(offsetof(a32::GuestState, exclusive_address) == 204U);
static_assert(offsetof(a32::GuestState, exclusive_token) == 208U);
static_assert(offsetof(a32::GuestState, exclusive_size) == 216U);
static_assert(offsetof(a32::GuestState, exclusive_valid) == 217U);
static_assert(NativeA32Memory::WriteObservationAbiVersion() == 3U);
#if !defined(_GLIBCXX_DEBUG)
static_assert(sizeof(NativeA32Memory) == 33344U);
#endif
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
#endif

namespace {

inline uint32_t ReadCoreReg(const Sm3dlAotArchitecturalState& state,
                            uint32_t reg, uint32_t pc) noexcept {
    return reg == 15U ? (pc + 8U) : state.R[reg];
}

inline uint32_t VfpLane(uint32_t raw, uint32_t regShift, uint32_t extBit) noexcept {
    return (((raw >> regShift) & 0xFU) * 2U) + ((raw >> extBit) & 1U);
}

inline bool VfpBinary64Supported(uint32_t raw) noexcept {
    if ((raw & 0xF0000000U) == 0xF0000000U) {
        return false;
    }
    const uint32_t ternary = raw & 0x0FB00F50U;
    if (ternary == 0x0E000B00U || ternary == 0x0E000B40U ||
        ternary == 0x0E200B00U || ternary == 0x0E300B00U ||
        ternary == 0x0E300B40U || ternary == 0x0E800B00U) {
        return (raw & ((1U << 22U) | (1U << 7U) | (1U << 5U))) == 0U;
    }
    const uint32_t unary = raw & 0x0FBF0FD0U;
    if (unary == 0x0EB10B40U || unary == 0x0EB10BC0U ||
        unary == 0x0EB40B40U || unary == 0x0EB40BC0U) {
        return (raw & ((1U << 22U) | (1U << 5U))) == 0U;
    }
    if (unary == 0x0EB80BC0U || unary == 0x0EB70AC0U) {
        return (raw & (1U << 22U)) == 0U;
    }
    if (unary == 0x0EBD0BC0U || unary == 0x0EBC0BC0U || unary == 0x0EB70BC0U) {
        return (raw & (1U << 5U)) == 0U;
    }
    return false;
}

inline Sm3dlWholeAotFlow FlowOk() noexcept {
    return {Sm3dlWholeAotFlowKind::Returned, 0U, 0U};
}

} // namespace
} // namespace Sm3dlNativeGame

using namespace Sm3dlNativeGame;
namespace a32 = sm3dl::recomp::a32;

extern "C" {

uint64_t sm3dl_asm_read8(const NativeA32Memory* memory, uint32_t address) {
    uint8_t value = 0U;
    if (!memory->ReadFast<uint8_t>(address, &value)) {
        return 0ULL;
    }
    return (UINT64_C(1) << 32U) | static_cast<uint64_t>(value);
}

uint64_t sm3dl_asm_read16(const NativeA32Memory* memory, uint32_t address) {
    uint16_t value = 0U;
    if (!memory->ReadFast<uint16_t>(address, &value)) {
        return 0ULL;
    }
    return (UINT64_C(1) << 32U) | static_cast<uint64_t>(value);
}

uint64_t sm3dl_asm_read32(const NativeA32Memory* memory, uint32_t address) {
    uint32_t value = 0U;
    if (!memory->ReadFast<uint32_t>(address, &value)) {
        return 0ULL;
    }
    return (UINT64_C(1) << 32U) | static_cast<uint64_t>(value);
}

Sm3dlAsmRead64Result sm3dl_asm_read64(const NativeA32Memory* memory, uint32_t address) {
    Sm3dlAsmRead64Result out{};
    out.FaultAddress = address;
    if (memory->ReadFast<uint64_t>(address, &out.Value, &out.FaultAddress)) {
        out.Ok = 1U;
    }
    return out;
}

uint32_t sm3dl_asm_write8(NativeA32Memory* memory, uint32_t address, uint32_t value) {
    return memory->WriteFast<uint8_t>(address, static_cast<uint8_t>(value)) ? 1U : 0U;
}

uint32_t sm3dl_asm_write16(NativeA32Memory* memory, uint32_t address, uint32_t value) {
    return memory->WriteFast<uint16_t>(address, static_cast<uint16_t>(value)) ? 1U : 0U;
}

uint32_t sm3dl_asm_write32(NativeA32Memory* memory, uint32_t address, uint32_t value) {
    return memory->WriteFast<uint32_t>(address, value) ? 1U : 0U;
}

uint64_t sm3dl_asm_write64(NativeA32Memory* memory, uint32_t address, uint64_t value) {
    uint32_t faultAddress = address;
    if (!memory->WriteFast<uint64_t>(address, value, &faultAddress)) {
        return static_cast<uint64_t>(faultAddress);
    }
    return UINT64_C(1) << 32U;
}

uint64_t sm3dl_asm_ldm(const NativeA32Memory* memory,
                       uint32_t firstAddress,
                       uint32_t regMask,
                       uint32_t* stateRegs) {
    uint32_t regs[16];
    uint32_t count = 0U;
    for (uint32_t r = 0U; r < 16U; ++r) {
        if ((regMask & (1U << r)) != 0U) {
            regs[count++] = r;
        }
    }
    uint32_t words[16]{};
    if (count >= 2U) {
        if (!memory->ReadWordsFast(firstAddress, words, count)) {
            for (uint32_t i = 0U; i < count; ++i) {
                const uint32_t addr = firstAddress + i * 4U;
                if (!memory->ReadFast<uint32_t>(addr, &words[i])) {
                    return static_cast<uint64_t>(addr);
                }
            }
        }
    } else if (count == 1U) {
        if (!memory->ReadFast<uint32_t>(firstAddress, &words[0])) {
            return static_cast<uint64_t>(firstAddress);
        }
    }
    uint32_t loadedPc = 0U;
    for (uint32_t i = 0U; i < count; ++i) {
        if (regs[i] == 15U) {
            loadedPc = words[i];
        } else {
            stateRegs[regs[i]] = words[i];
        }
    }
    return (UINT64_C(1) << 32U) | static_cast<uint64_t>(loadedPc);
}

uint64_t sm3dl_asm_stm(NativeA32Memory* memory,
                       uint32_t firstAddress,
                       uint32_t regMask,
                       uint32_t pcPlus8,
                       const uint32_t* stateRegs) {
    uint32_t words[16];
    uint32_t count = 0U;
    for (uint32_t r = 0U; r < 16U; ++r) {
        if ((regMask & (1U << r)) != 0U) {
            words[count++] = (r == 15U) ? pcPlus8 : stateRegs[r];
        }
    }
    if (count >= 2U) {
        if (!memory->WriteWordsFast(firstAddress, words, count)) {
            for (uint32_t i = 0U; i < count; ++i) {
                const uint32_t addr = firstAddress + i * 4U;
                if (!memory->WriteFast<uint32_t>(addr, words[i])) {
                    return static_cast<uint64_t>(addr);
                }
            }
        }
    } else if (count == 1U) {
        if (!memory->WriteFast<uint32_t>(firstAddress, words[0])) {
            return static_cast<uint64_t>(firstAddress);
        }
    }
    return UINT64_C(1) << 32U;
}

uint64_t sm3dl_asm_shift_reg(uint32_t value,
                             uint32_t shiftType,
                             uint32_t amount,
                             uint32_t oldCarry) noexcept {
    const Sm3dlAotShiftResult res =
        Sm3dlAotShiftRegister(value, shiftType, amount, oldCarry != 0U);
    return (static_cast<uint64_t>(res.Carry ? 1U : 0U) << 32U) |
           static_cast<uint64_t>(res.Value);
}

Sm3dlWholeAotFlow sm3dl_asm_block_limit(Sm3dlWholeAotContext* context, uint32_t pc) noexcept {
    return Sm3dlAotBlockLimit(*context, pc);
}

Sm3dlWholeAotFlow sm3dl_asm_memory_fault(Sm3dlWholeAotContext* context,
                                         uint32_t pc,
                                         uint32_t address) noexcept {
    return Sm3dlAotMemoryFault(*context, pc, address);
}

Sm3dlWholeAotFlow sm3dl_asm_svc(Sm3dlWholeAotContext* context,
                                uint32_t pc,
                                uint32_t imm) noexcept {
    return Sm3dlAotSvc(*context, pc, imm);
}

Sm3dlWholeAotFlow sm3dl_asm_call_external(Sm3dlWholeAotContext* context,
                                          uint32_t target,
                                          Sm3dlWholeAotFrame* frame,
                                          Sm3dlAotArchitecturalState* state) {
    return Sm3dlAotCallExternal(*context, target, *frame, *state);
}

#if !defined(SM3DL_NATIVE_DIRECT_AOT_PLUGIN)
Sm3dlWholeAotFlow sm3dl_asm_call_indirect(uint32_t target,
                                          Sm3dlWholeAotFrame* frame,
                                          Sm3dlWholeAotContext* context,
                                          Sm3dlAotArchitecturalState* state) {
    SM3DL_AOT_STAT(context->Stats.IndirectCalls);
    return GeneratedWholeAot::ExecuteSm3dlWholeAotIndirect(target, *frame, *context, *state);
}
#endif

void sm3dl_asm_run_block_hook(Sm3dlWholeAotContext* context,
                              Sm3dlWholeAotFrame* frame,
                              Sm3dlAotArchitecturalState* state,
                              uint32_t pc) {
    const bool firstBlock = context->BlocksConsumed() == 1U;
    if (!Sm3dlAotShouldNotifyBlock(*context, pc, firstBlock)) {
        return;
    }
    state->Flush(0x7FFFU, true);
    {
        Sm3dlGuestFpHostCallScope hostFp(frame->Guest.fpscr);
        context->BlockEntry(pc, frame->Guest, context->CallbackMemory,
                            context->BlockEntryUser);
    }
    state->Reload(0x7FFFU, true);
}

} // extern "C"

namespace {

inline Sm3dlWholeAotFlow ExecVfpBinary32Dp(uint32_t raw,
                                           uint32_t pc,
                                           a32::GuestState& guest,
                                           uint32_t vfpMode) noexcept {
    if ((guest.fpscr & 0x00379F00U) != 0U) {
        return {Sm3dlWholeAotFlowKind::Unsupported, pc, raw};
    }
    const uint32_t dst = VfpLane(raw, 12U, 22U);
    const uint32_t left = VfpLane(raw, 16U, 7U);
    const uint32_t right = VfpLane(raw, 0U, 5U);
    const uint32_t ternary = raw & 0x0FB00F50U;
    if (vfpMode == 2U) {
        switch (ternary) {
            case 0x0E000A00U:
                Sm3dlVfpZeroAwareMultiplyAccumulate(
                    guest.vfp[dst], guest.vfp[dst], guest.vfp[left], guest.vfp[right], guest.fpscr);
                return FlowOk();
            case 0x0E000A40U:
                Sm3dlVfpZeroAwareMultiplySubtract(
                    guest.vfp[dst], guest.vfp[dst], guest.vfp[left], guest.vfp[right], guest.fpscr);
                return FlowOk();
            case 0x0E100A40U:
                Sm3dlVfpZeroAwareNegativeMultiplyAccumulate(
                    guest.vfp[dst], guest.vfp[dst], guest.vfp[left], guest.vfp[right], guest.fpscr);
                return FlowOk();
            case 0x0E100A00U:
                Sm3dlVfpZeroAwareNegativeMultiplySubtract(
                    guest.vfp[dst], guest.vfp[dst], guest.vfp[left], guest.vfp[right], guest.fpscr);
                return FlowOk();
            case 0x0E200A00U:
                Sm3dlVfpZeroAwareMultiply(
                    guest.vfp[dst], guest.vfp[left], guest.vfp[right], guest.fpscr);
                return FlowOk();
            case 0x0E200A40U:
                Sm3dlVfpZeroAwareNegativeMultiply(
                    guest.vfp[dst], guest.vfp[left], guest.vfp[right], guest.fpscr);
                return FlowOk();
            case 0x0E300A00U:
                Sm3dlVfpZeroAwareAdd(
                    guest.vfp[dst], guest.vfp[left], guest.vfp[right], guest.fpscr);
                return FlowOk();
            case 0x0E300A40U:
                Sm3dlVfpZeroAwareSubtract(
                    guest.vfp[dst], guest.vfp[left], guest.vfp[right], guest.fpscr);
                return FlowOk();
            case 0x0E800A00U:
                Sm3dlVfpZeroAwareDivide(
                    guest.vfp[dst], guest.vfp[left], guest.vfp[right], guest.fpscr);
                return FlowOk();
            default:
                break;
        }
    } else if (vfpMode == 1U) {
        switch (ternary) {
            case 0x0E000A00U:
                Sm3dlVfpNativeMultiplyAccumulate(
                    guest.vfp[dst], guest.vfp[dst], guest.vfp[left], guest.vfp[right], guest.fpscr);
                return FlowOk();
            case 0x0E000A40U:
                Sm3dlVfpNativeMultiplySubtract(
                    guest.vfp[dst], guest.vfp[dst], guest.vfp[left], guest.vfp[right], guest.fpscr);
                return FlowOk();
            case 0x0E100A40U:
                Sm3dlVfpNativeNegativeMultiplyAccumulate(
                    guest.vfp[dst], guest.vfp[dst], guest.vfp[left], guest.vfp[right], guest.fpscr);
                return FlowOk();
            case 0x0E100A00U:
                Sm3dlVfpNativeNegativeMultiplySubtract(
                    guest.vfp[dst], guest.vfp[dst], guest.vfp[left], guest.vfp[right], guest.fpscr);
                return FlowOk();
            case 0x0E200A00U:
                Sm3dlVfpNativeMultiply(
                    guest.vfp[dst], guest.vfp[left], guest.vfp[right], guest.fpscr);
                return FlowOk();
            case 0x0E200A40U:
                Sm3dlVfpNativeNegativeMultiply(
                    guest.vfp[dst], guest.vfp[left], guest.vfp[right], guest.fpscr);
                return FlowOk();
            case 0x0E300A00U:
                Sm3dlVfpNativeAdd(
                    guest.vfp[dst], guest.vfp[left], guest.vfp[right], guest.fpscr);
                return FlowOk();
            case 0x0E300A40U:
                Sm3dlVfpNativeSubtract(
                    guest.vfp[dst], guest.vfp[left], guest.vfp[right], guest.fpscr);
                return FlowOk();
            case 0x0E800A00U:
                Sm3dlVfpNativeDivide(
                    guest.vfp[dst], guest.vfp[left], guest.vfp[right], guest.fpscr);
                return FlowOk();
            default:
                break;
        }
    } else {
        switch (ternary) {
            case 0x0E000A00U:
                Sm3dlAotCommitVfp(guest.vfp[dst], guest.fpscr,
                    Sm3dlVfpMultiplyAccumulate(guest.vfp[dst], guest.vfp[left], guest.vfp[right], guest.fpscr));
                return FlowOk();
            case 0x0E000A40U:
                Sm3dlAotCommitVfp(guest.vfp[dst], guest.fpscr,
                    Sm3dlVfpMultiplySubtract(guest.vfp[dst], guest.vfp[left], guest.vfp[right], guest.fpscr));
                return FlowOk();
            case 0x0E100A40U:
                Sm3dlAotCommitVfp(guest.vfp[dst], guest.fpscr,
                    Sm3dlVfpNegativeMultiplyAccumulate(guest.vfp[dst], guest.vfp[left], guest.vfp[right], guest.fpscr));
                return FlowOk();
            case 0x0E100A00U:
                Sm3dlAotCommitVfp(guest.vfp[dst], guest.fpscr,
                    Sm3dlVfpNegativeMultiplySubtract(guest.vfp[dst], guest.vfp[left], guest.vfp[right], guest.fpscr));
                return FlowOk();
            case 0x0E200A00U:
                Sm3dlAotCommitVfp(guest.vfp[dst], guest.fpscr,
                    Sm3dlVfpMultiply(guest.vfp[left], guest.vfp[right], guest.fpscr));
                return FlowOk();
            case 0x0E200A40U:
                Sm3dlAotCommitVfp(guest.vfp[dst], guest.fpscr,
                    Sm3dlVfpNegativeMultiply(guest.vfp[left], guest.vfp[right], guest.fpscr));
                return FlowOk();
            case 0x0E300A00U:
                Sm3dlAotCommitVfp(guest.vfp[dst], guest.fpscr,
                    Sm3dlVfpAdd(guest.vfp[left], guest.vfp[right], guest.fpscr));
                return FlowOk();
            case 0x0E300A40U:
                Sm3dlAotCommitVfp(guest.vfp[dst], guest.fpscr,
                    Sm3dlVfpSubtract(guest.vfp[left], guest.vfp[right], guest.fpscr));
                return FlowOk();
            case 0x0E800A00U:
                Sm3dlAotCommitVfp(guest.vfp[dst], guest.fpscr,
                    a32::VfpBinary32Divide(guest.vfp[left], guest.vfp[right], guest.fpscr));
                return FlowOk();
            default:
                break;
        }
    }

    const uint32_t unary = raw & 0x0FBF0FD0U;
    switch (unary) {
        case 0x0EB00AC0U: // VABS
            guest.vfp[dst] = guest.vfp[right] & 0x7FFFFFFFU;
            return FlowOk();
        case 0x0EB10A40U: // VNEG
            guest.vfp[dst] = guest.vfp[right] ^ 0x80000000U;
            return FlowOk();
        case 0x0EB10AC0U: // VSQRT
            if (vfpMode == 2U) {
                Sm3dlVfpZeroAwareSquareRoot(guest.vfp[dst], guest.vfp[right], guest.fpscr);
            } else if (vfpMode == 1U) {
                Sm3dlVfpNativeSquareRoot(guest.vfp[dst], guest.vfp[right], guest.fpscr);
            } else {
                Sm3dlAotCommitVfp(guest.vfp[dst], guest.fpscr,
                    a32::VfpBinary32SquareRoot(guest.vfp[right], guest.fpscr));
            }
            return FlowOk();
        case 0x0EB40A40U: // VCMP
        case 0x0EB40AC0U: { // VCMPE
            const bool sig = (unary == 0x0EB40AC0U);
            if (vfpMode != 0U) {
                Sm3dlVfpNativeCompare(guest.vfp[dst], guest.vfp[right], sig, guest.fpscr);
            } else {
                const auto cmp = a32::VfpBinary32Compare(guest.vfp[dst], guest.vfp[right], sig);
                guest.fpscr = (guest.fpscr & ~0xF0000000U) | (cmp.value & 0xF0000000U);
                guest.fpscr |= cmp.exception_flags;
            }
            return FlowOk();
        }
        case 0x0EB80AC0U: // VCVT.F32.S32
            if (vfpMode != 0U) {
                Sm3dlVfpNativeFromSigned(guest.vfp[dst], guest.vfp[right], guest.fpscr);
            } else {
                Sm3dlAotCommitVfp(guest.vfp[dst], guest.fpscr,
                    Sm3dlVfpFromSigned(guest.vfp[right], guest.fpscr));
            }
            return FlowOk();
        case 0x0EB80A40U: // VCVT.F32.U32
            if (vfpMode != 0U) {
                Sm3dlVfpNativeFromUnsigned(guest.vfp[dst], guest.vfp[right], guest.fpscr);
            } else {
                Sm3dlAotCommitVfp(guest.vfp[dst], guest.fpscr,
                    a32::VfpBinary32FromUnsigned(guest.vfp[right], guest.fpscr));
            }
            return FlowOk();
        case 0x0EBC0AC0U: // VCVT.U32.F32
            if (vfpMode != 0U) {
                Sm3dlVfpNativeToUnsigned(guest.vfp[dst], guest.vfp[right], guest.fpscr);
            } else {
                Sm3dlAotCommitVfp(guest.vfp[dst], guest.fpscr,
                    a32::VfpBinary32ToUnsigned(guest.vfp[right], guest.fpscr));
            }
            return FlowOk();
        case 0x0EBD0AC0U: // VCVT.S32.F32
            if (vfpMode != 0U) {
                Sm3dlVfpNativeToSigned(guest.vfp[dst], guest.vfp[right], guest.fpscr);
            } else {
                Sm3dlAotCommitVfp(guest.vfp[dst], guest.fpscr,
                    a32::VfpBinary32ToSigned(guest.vfp[right], guest.fpscr));
            }
            return FlowOk();
        default:
            return {Sm3dlWholeAotFlowKind::Unsupported, pc, raw};
    }
}

} // namespace

extern "C" {

Sm3dlWholeAotFlow sm3dl_asm_exec_vfp(uint32_t raw,
                                     uint32_t pc,
                                     Sm3dlWholeAotFrame* frame,
                                     Sm3dlWholeAotContext* context,
                                     Sm3dlAotArchitecturalState* state,
                                     uint32_t vfpMode) {
    a32::GuestState& guest = frame->Guest;
    NativeA32Memory& memory = context->Memory;

    // Fast path: scalar binary32 VFP data processing (coproc 10, bits 27:24=0xE,
    // bit 4=0), excluding VMOV.F32 reg (0x0EB00A40) and VCVT.F64.F32 (0x0EB70AC0).
    if ((raw & 0x0F000F10U) == 0x0E000A00U) {
        const uint32_t unaryCheck = raw & 0x0FBF0FD0U;
        if (unaryCheck != 0x0EB00A40U && unaryCheck != 0x0EB70AC0U) {
            return ExecVfpBinary32Dp(raw, pc, guest, vfpMode);
        }
    }

    // VPUSH / VPOP
    const bool push = (raw & 0x0FBF0E00U) == 0x0D2D0A00U;
    const bool pop = (raw & 0x0FBF0E00U) == 0x0CBD0A00U;
    if (push || pop) {
        const uint32_t words = raw & 0xFFU;
        const bool dbl = (raw & (1U << 8U)) != 0U;
        const bool highBit = (raw & (1U << 22U)) != 0U;
        uint32_t first = ((raw >> 12U) & 0xFU) * 2U;
        if (!dbl && highBit) {
            first += 1U;
        }
        if (words == 0U || (dbl && (highBit || (words & 1U) != 0U)) || first + words > 32U) {
            return {Sm3dlWholeAotFlowKind::Unsupported, pc, raw};
        }
        const uint32_t byteCount = words * 4U;
        if (push) {
            state->R[13] -= byteCount;
            const uint32_t firstAddress = state->R[13];
            if (words >= 2U) {
                if (!memory.WriteWordsFast(firstAddress, &guest.vfp[first], words)) {
                    for (uint32_t i = 0U; i < words; ++i) {
                        const uint32_t addr = firstAddress + i * 4U;
                        if (!memory.WriteFast<uint32_t>(addr, guest.vfp[first + i])) {
                            return Sm3dlAotMemoryFault(*context, pc, addr);
                        }
                    }
                }
            } else {
                if (!memory.WriteFast<uint32_t>(firstAddress, guest.vfp[first])) {
                    return Sm3dlAotMemoryFault(*context, pc, firstAddress);
                }
            }
        } else {
            const uint32_t firstAddress = state->R[13];
            if (words >= 2U) {
                if (!memory.ReadWordsFast(firstAddress, &guest.vfp[first], words)) {
                    uint32_t tmp[32]{};
                    for (uint32_t i = 0U; i < words; ++i) {
                        const uint32_t addr = firstAddress + i * 4U;
                        if (!memory.ReadFast<uint32_t>(addr, &tmp[i])) {
                            return Sm3dlAotMemoryFault(*context, pc, addr);
                        }
                    }
                    for (uint32_t i = 0U; i < words; ++i) {
                        guest.vfp[first + i] = tmp[i];
                    }
                }
            } else {
                uint32_t val = 0U;
                if (!memory.ReadFast<uint32_t>(firstAddress, &val)) {
                    return Sm3dlAotMemoryFault(*context, pc, firstAddress);
                }
                guest.vfp[first] = val;
            }
            state->R[13] += byteCount;
        }
        return FlowOk();
    }

    // VMOV core-pair <-> Dd
    if ((raw & 0x0FF00FD0U) == 0x0C400B10U || (raw & 0x0FF00FD0U) == 0x0C500B10U) {
        const bool toCore = (raw & (1U << 20U)) != 0U;
        const uint32_t firstCore = (raw >> 12U) & 0xFU;
        const uint32_t secondCore = (raw >> 16U) & 0xFU;
        const uint32_t dblReg = (raw & 0xFU) + (((raw >> 5U) & 1U) * 16U);
        if (firstCore == 15U || secondCore == 15U || dblReg >= 16U) {
            return {Sm3dlWholeAotFlowKind::Unsupported, pc, raw};
        }
        const uint32_t firstLane = dblReg * 2U;
        if (toCore) {
            state->R[firstCore] = guest.vfp[firstLane];
            state->R[secondCore] = guest.vfp[firstLane + 1U];
        } else {
            guest.vfp[firstLane] = state->R[firstCore];
            guest.vfp[firstLane + 1U] = state->R[secondCore];
        }
        return FlowOk();
    }

    // VLDR / VSTR
    if ((raw & 0x0F300E00U) == 0x0D000A00U || (raw & 0x0F300E00U) == 0x0D100A00U) {
        const bool load = (raw & (1U << 20U)) != 0U;
        const bool addOffset = (raw & (1U << 23U)) != 0U;
        const uint32_t rn = (raw >> 16U) & 0xFU;
        const bool dbl = (raw & (1U << 8U)) != 0U;
        if ((dbl && (raw & (1U << 22U)) != 0U) || (!load && rn == 15U)) {
            return {Sm3dlWholeAotFlowKind::Unsupported, pc, raw};
        }
        const uint32_t lane = VfpLane(raw, 12U, 22U);
        const uint32_t offset = (raw & 0xFFU) * 4U;
        const uint32_t base = (rn == 15U) ? ((pc + 8U) & ~3U) : state->R[rn];
        const uint32_t address = addOffset ? (base + offset) : (base - offset);
        if (dbl) {
            if (load) {
                uint64_t val = 0U;
                if (!memory.ReadFast<uint64_t>(address, &val)) {
                    return Sm3dlAotMemoryFault(*context, pc, address);
                }
                guest.vfp[lane] = static_cast<uint32_t>(val);
                guest.vfp[lane + 1U] = static_cast<uint32_t>(val >> 32U);
            } else {
                const uint64_t val = static_cast<uint64_t>(guest.vfp[lane]) |
                                     (static_cast<uint64_t>(guest.vfp[lane + 1U]) << 32U);
                if (!memory.WriteFast<uint64_t>(address, val)) {
                    return Sm3dlAotMemoryFault(*context, pc, address);
                }
            }
        } else if (load) {
            uint32_t val = 0U;
            if (!memory.ReadFast<uint32_t>(address, &val)) {
                return Sm3dlAotMemoryFault(*context, pc, address);
            }
            guest.vfp[lane] = val;
        } else {
            if (!memory.WriteFast<uint32_t>(address, guest.vfp[lane])) {
                return Sm3dlAotMemoryFault(*context, pc, address);
            }
        }
        return FlowOk();
    }

    // VLDM / VSTM
    if ((raw & 0x0E000E00U) == 0x0C000A00U) {
        const bool preIndex = (raw & (1U << 24U)) != 0U;
        const bool addOffset = (raw & (1U << 23U)) != 0U;
        const bool highBit = (raw & (1U << 22U)) != 0U;
        const bool writeback = (raw & (1U << 21U)) != 0U;
        const bool load = (raw & (1U << 20U)) != 0U;
        const uint32_t rn = (raw >> 16U) & 0xFU;
        const bool dbl = (raw & (1U << 8U)) != 0U;
        const uint32_t words = raw & 0xFFU;
        uint32_t first = ((raw >> 12U) & 0xFU) * 2U;
        if (!dbl && highBit) {
            first += 1U;
        }
        if (rn == 15U || words == 0U || (dbl && (highBit || (words & 1U) != 0U)) ||
            first + words > 32U || !((!preIndex && addOffset) || (preIndex && !addOffset))) {
            return {Sm3dlWholeAotFlowKind::Unsupported, pc, raw};
        }
        const uint32_t byteCount = words * 4U;
        const uint32_t firstAddress = addOffset ? state->R[rn] : (state->R[rn] - byteCount);
        const uint32_t updated = addOffset ? (state->R[rn] + byteCount) : firstAddress;
        if (load) {
            if (words >= 2U) {
                if (!memory.ReadWordsFast(firstAddress, &guest.vfp[first], words)) {
                    uint32_t tmp[32]{};
                    for (uint32_t i = 0U; i < words; ++i) {
                        const uint32_t addr = firstAddress + i * 4U;
                        if (!memory.ReadFast<uint32_t>(addr, &tmp[i])) {
                            return Sm3dlAotMemoryFault(*context, pc, addr);
                        }
                    }
                    for (uint32_t i = 0U; i < words; ++i) {
                        guest.vfp[first + i] = tmp[i];
                    }
                }
            } else {
                uint32_t val = 0U;
                if (!memory.ReadFast<uint32_t>(firstAddress, &val)) {
                    return Sm3dlAotMemoryFault(*context, pc, firstAddress);
                }
                guest.vfp[first] = val;
            }
        } else {
            if (words >= 2U) {
                if (!memory.WriteWordsFast(firstAddress, &guest.vfp[first], words)) {
                    for (uint32_t i = 0U; i < words; ++i) {
                        const uint32_t addr = firstAddress + i * 4U;
                        if (!memory.WriteFast<uint32_t>(addr, guest.vfp[first + i])) {
                            return Sm3dlAotMemoryFault(*context, pc, addr);
                        }
                    }
                }
            } else {
                if (!memory.WriteFast<uint32_t>(firstAddress, guest.vfp[first])) {
                    return Sm3dlAotMemoryFault(*context, pc, firstAddress);
                }
            }
        }
        if (writeback) {
            state->R[rn] = updated;
        }
        return FlowOk();
    }

    // VMOV (register)
    if ((raw & 0x0FBF0ED0U) == 0x0EB00A40U) {
        if ((raw & (1U << 8U)) != 0U) {
            if ((raw & ((1U << 22U) | (1U << 5U))) != 0U) {
                return {Sm3dlWholeAotFlowKind::Unsupported, pc, raw};
            }
            const uint32_t dst = ((raw >> 12U) & 0xFU) * 2U;
            const uint32_t src = (raw & 0xFU) * 2U;
            const uint32_t lo = guest.vfp[src];
            const uint32_t hi = guest.vfp[src + 1U];
            guest.vfp[dst] = lo;
            guest.vfp[dst + 1U] = hi;
        } else {
            guest.vfp[VfpLane(raw, 12U, 22U)] = guest.vfp[VfpLane(raw, 0U, 5U)];
        }
        return FlowOk();
    }

    // VMOV Sn, Rt / VMOV Rt, Sn
    if ((raw & 0x0FF00F7FU) == 0x0E000A10U) {
        const uint32_t core = (raw >> 12U) & 0xFU;
        guest.vfp[VfpLane(raw, 16U, 7U)] = ReadCoreReg(*state, core, pc);
        return FlowOk();
    }
    if ((raw & 0x0FF00F7FU) == 0x0E100A10U) {
        const uint32_t core = (raw >> 12U) & 0xFU;
        if (core < 15U) {
            state->R[core] = guest.vfp[VfpLane(raw, 16U, 7U)];
        }
        return FlowOk();
    }

    // VMRS / VMSR
    if ((raw & 0x0FFF0FFFU) == 0x0EF10A10U) {
        const uint32_t core = (raw >> 12U) & 0xFU;
        if (core == 15U) {
            state->Flags.AssignPackedNzcv(guest.fpscr);
        } else {
#if SM3DL_GUEST_FP_AARCH64
            if (vfpMode != 0U) {
                Sm3dlGuestFpFoldFlags(guest.fpscr);
            }
#endif
            state->R[core] = guest.fpscr;
        }
        return FlowOk();
    }
    if ((raw & 0x0FFF0FFFU) == 0x0EE10A10U) {
        const uint32_t core = (raw >> 12U) & 0xFU;
        if (core == 15U) {
            return {Sm3dlWholeAotFlowKind::Unsupported, pc, raw};
        }
        guest.fpscr = state->R[core];
#if SM3DL_GUEST_FP_AARCH64
        if (vfpMode != 0U) {
            Sm3dlGuestFpLoadControl(guest.fpscr);
        }
#endif
        return FlowOk();
    }

    // VFP binary64 & binary32<->binary64 conversions
    if (VfpBinary64Supported(raw)) {
        const auto vfpFlow = a32::ExecuteVfpBinary64(raw, pc, guest);
        if (vfpFlow.kind != a32::ExitKind::Fallthrough || vfpFlow.pc != pc + 4U) {
            return {Sm3dlWholeAotFlowKind::Unsupported, vfpFlow.pc, raw};
        }
        return FlowOk();
    }

    return ExecVfpBinary32Dp(raw, pc, guest, vfpMode);
}

Sm3dlWholeAotFlow sm3dl_asm_exec_misc(uint32_t raw,
                                      uint32_t pc,
                                      Sm3dlWholeAotFrame* frame,
                                      Sm3dlWholeAotContext* context,
                                      Sm3dlAotArchitecturalState* state) {
    a32::GuestState& guest = frame->Guest;
    NativeA32Memory& memory = context->Memory;

    // Exclusive loads/stores: LDREX/STREX (B/H/W/D)
    const uint32_t op8 = (raw >> 20U) & 0xFFU;
    if (((raw >> 28U) & 0xFU) != 0xFU && op8 >= 0x18U && op8 <= 0x1FU &&
        (raw & 0x00000FF0U) == 0x00000F90U) {
        const bool load = (op8 & 1U) != 0U;
        const uint8_t size = (op8 <= 0x19U) ? 4U
                           : (op8 <= 0x1BU) ? 8U
                           : (op8 <= 0x1DU) ? 1U
                                            : 2U;
        const uint32_t rn = (raw >> 16U) & 0xFU;
        const uint32_t rd = (raw >> 12U) & 0xFU;
        uint32_t rt = load ? rd : (raw & 0xFU);
        if (size == 8U) {
            rt &= 0xEU;
        }
        const uint32_t address = ReadCoreReg(*state, rn, pc);
        if (load) {
            uint64_t value = 0U;
            uint64_t token = 0U;
            uint32_t faultAddress = address;
            if (!memory.LoadExclusive(address, size, &value, &token, &faultAddress)) {
                return Sm3dlAotMemoryFault(*context, pc, faultAddress);
            }
            state->R[rt] = static_cast<uint32_t>(value);
            if (size == 8U) {
                state->R[rt + 1U] = static_cast<uint32_t>(value >> 32U);
            }
            guest.exclusive_address = address;
            guest.exclusive_token = token;
            guest.exclusive_size = size;
            guest.exclusive_valid = true;
        } else {
            auto storeResult = a32::ExclusiveStoreResult::ReservationLost;
            if (guest.exclusive_valid && guest.exclusive_address == address &&
                guest.exclusive_size == size) {
                uint64_t value = ReadCoreReg(*state, rt, pc);
                if (size == 8U) {
                    value |= static_cast<uint64_t>(ReadCoreReg(*state, rt + 1U, pc)) << 32U;
                }
                uint32_t faultAddress = address;
                storeResult = memory.StoreExclusive(
                    address, size, value, guest.exclusive_token, &faultAddress);
                if (storeResult == a32::ExclusiveStoreResult::MemoryFault) {
                    return Sm3dlAotMemoryFault(*context, pc, faultAddress);
                }
            }
            state->R[rd] = (storeResult == a32::ExclusiveStoreResult::Success) ? 0U : 1U;
            guest.exclusive_address = 0U;
            guest.exclusive_token = 0U;
            guest.exclusive_size = 0U;
            guest.exclusive_valid = false;
        }
        return FlowOk();
    }

    // MRS / MSR (CPSR)
    if ((raw & 0x0FBF0FFFU) == 0x010F0000U) {
        const uint32_t rd = (raw >> 12U) & 0xFU;
        state->R[rd] = state->Flags.Materialize(state->PreservedCpsr());
        return FlowOk();
    }
    if ((raw & 0x0FB0FFF0U) == 0x0120F000U) {
        const uint32_t rm = raw & 0xFU;
        const uint32_t mask = (raw >> 16U) & 0xFU;
        const uint32_t value = ReadCoreReg(*state, rm, pc);
        if ((mask & 8U) != 0U) {
            state->SetPreservedCpsrBits(0xFF000000U, value);
            state->Flags.AssignPackedNzcv(value);
        }
        if ((mask & 4U) != 0U) {
            state->SetPreservedCpsrBits(0x000F0000U, value);
        }
        return FlowOk();
    }

    // Dual signed long multiply (SMLALD / SMLSLD)
    if ((raw & 0x0FF000D0U) == 0x07400010U || (raw & 0x0FF000D0U) == 0x07400050U) {
        const uint32_t rdHi = (raw >> 16U) & 0xFU;
        const uint32_t rdLo = (raw >> 12U) & 0xFU;
        const uint32_t rs = (raw >> 8U) & 0xFU;
        const uint32_t rm = raw & 0xFU;
        const bool exchange = (raw & (1U << 5U)) != 0U;
        const bool sub = (raw & 0x0FF000D0U) == 0x07400050U;
        const uint32_t left = state->R[rm];
        const uint32_t right = state->R[rs];
        const int64_t loProd =
            static_cast<int64_t>(static_cast<int16_t>(left)) *
            static_cast<int16_t>(right >> (exchange ? 16U : 0U));
        const int64_t hiProd =
            static_cast<int64_t>(static_cast<int16_t>(left >> 16U)) *
            static_cast<int16_t>(right >> (exchange ? 0U : 16U));
        uint64_t value = (static_cast<uint64_t>(state->R[rdHi]) << 32U) | state->R[rdLo];
        value += static_cast<uint64_t>(sub ? (loProd - hiProd) : (loProd + hiProd));
        state->R[rdLo] = static_cast<uint32_t>(value);
        state->R[rdHi] = static_cast<uint32_t>(value >> 32U);
        return FlowOk();
    }

    // Dual signed multiply (SMLAD / SMLSD / SMUAD / SMUSD)
    if ((raw & 0x0FF000D0U) == 0x07000010U || (raw & 0x0FF000D0U) == 0x07000050U) {
        const uint32_t rd = (raw >> 16U) & 0xFU;
        const uint32_t ra = (raw >> 12U) & 0xFU;
        const uint32_t rm = (raw >> 8U) & 0xFU;
        const uint32_t rn = raw & 0xFU;
        const bool exchange = (raw & (1U << 5U)) != 0U;
        const bool sub = (raw & (1U << 6U)) != 0U;
        const uint32_t left = state->R[rn];
        const uint32_t right = state->R[rm];
        const int64_t loProd =
            static_cast<int64_t>(static_cast<int16_t>(left)) *
            static_cast<int16_t>(right >> (exchange ? 16U : 0U));
        const int64_t hiProd =
            static_cast<int64_t>(static_cast<int16_t>(left >> 16U)) *
            static_cast<int16_t>(right >> (exchange ? 0U : 16U));
        int64_t result = sub ? (loProd - hiProd) : (loProd + hiProd);
        if (ra != 15U) {
            result += static_cast<int32_t>(state->R[ra]);
        }
        state->R[rd] = static_cast<uint32_t>(result);
        state->SetSaturationFlag(result != static_cast<int32_t>(static_cast<uint32_t>(result)));
        return FlowOk();
    }

    // Most-significant-word signed multiply (SMMUL / SMMLA / SMMLS)
    if ((raw & 0x0FF000D0U) == 0x07500010U || (raw & 0x0FF000D0U) == 0x075000D0U) {
        const uint32_t rd = (raw >> 16U) & 0xFU;
        const uint32_t ra = (raw >> 12U) & 0xFU;
        const uint32_t rm = (raw >> 8U) & 0xFU;
        const uint32_t rn = raw & 0xFU;
        const bool sub = (raw & 0xC0U) == 0xC0U;
        if (sub && ra == 15U) {
            return {Sm3dlWholeAotFlowKind::Unsupported, pc, raw};
        }
        const bool round = (raw & (1U << 5U)) != 0U;
        const int64_t prod =
            static_cast<int64_t>(static_cast<int32_t>(state->R[rn])) *
            static_cast<int64_t>(static_cast<int32_t>(state->R[rm]));
        const int64_t acc =
            (ra != 15U) ? (static_cast<int64_t>(static_cast<int32_t>(state->R[ra])) << 32U) : 0;
        int64_t total = sub ? (acc - prod) : (acc + prod);
        if (round) {
            total += INT64_C(0x80000000);
        }
        state->R[rd] = static_cast<uint32_t>(static_cast<uint64_t>(total) >> 32U);
        return FlowOk();
    }

    // Unsigned sum of absolute differences (USAD8 / USADA8)
    if ((raw & 0x0FF000F0U) == 0x07800010U) {
        const uint32_t rd = (raw >> 16U) & 0xFU;
        const uint32_t ra = (raw >> 12U) & 0xFU;
        const uint32_t rm = (raw >> 8U) & 0xFU;
        const uint32_t rn = raw & 0xFU;
        const uint32_t left = state->R[rn];
        const uint32_t right = state->R[rm];
        uint32_t sum = (ra != 15U) ? state->R[ra] : 0U;
        for (uint32_t lane = 0U; lane < 4U; ++lane) {
            const uint32_t shift = lane * 8U;
            const uint32_t a = (left >> shift) & 0xFFU;
            const uint32_t b = (right >> shift) & 0xFFU;
            sum += (a >= b) ? (a - b) : (b - a);
        }
        state->R[rd] = sum;
        return FlowOk();
    }

    // Saturating arithmetic (QADD / QSUB / QDADD / QDSUB)
    const uint32_t satForm = raw & 0x0FF000F0U;
    if (satForm == 0x01000050U || satForm == 0x01200050U ||
        satForm == 0x01400050U || satForm == 0x01600050U) {
        const uint32_t rn = (raw >> 16U) & 0xFU;
        const uint32_t rd = (raw >> 12U) & 0xFU;
        const uint32_t rm = raw & 0xFU;
        const bool dbl = (satForm == 0x01400050U || satForm == 0x01600050U);
        const bool sub = (satForm == 0x01200050U || satForm == 0x01600050U);
        bool saturated = false;
        const int64_t left = static_cast<int32_t>(state->R[rm]);
        int64_t right = static_cast<int32_t>(state->R[rn]);
        if (dbl) {
            right = static_cast<int32_t>(Sm3dlAotSaturateSigned32(right * 2, saturated));
        }
        state->R[rd] = Sm3dlAotSaturateSigned32(sub ? (left - right) : (left + right), saturated);
        state->SetSaturationFlag(saturated);
        return FlowOk();
    }

    // Signed word-by-halfword multiply (SMLAWB / SMLAWT / SMULWB / SMULWT)
    if ((raw & 0x0C000000U) == 0U && (raw & 0x0FF00090U) == 0x01200080U) {
        const uint32_t rd = (raw >> 16U) & 0xFU;
        const uint32_t ra = (raw >> 12U) & 0xFU;
        const uint32_t rm = (raw >> 8U) & 0xFU;
        const uint32_t rn = raw & 0xFU;
        const bool isMulOnly = (raw & (1U << 5U)) != 0U;
        const uint32_t rightShift = (raw & (1U << 6U)) != 0U ? 16U : 0U;
        const int64_t product =
            (static_cast<int64_t>(static_cast<int32_t>(state->R[rn])) *
             static_cast<int64_t>(static_cast<int16_t>(state->R[rm] >> rightShift))) >>
            16;
        if (isMulOnly) {
            state->R[rd] = static_cast<uint32_t>(product);
        } else {
            const int64_t value = product + static_cast<int32_t>(state->R[ra]);
            const bool saturated = value < -INT64_C(2147483648) || value > INT64_C(2147483647);
            state->R[rd] = static_cast<uint32_t>(value);
            state->SetSaturationFlag(saturated);
        }
        return FlowOk();
    }

    // Signed half multiply (SMLAxy / SMLALxy / SMULxy)
    const uint32_t halfForm = raw & 0x0FF00090U;
    if ((raw & 0x0C000000U) == 0U &&
        (halfForm == 0x01000080U || halfForm == 0x01400080U || halfForm == 0x01600080U)) {
        const uint32_t dstHi = (raw >> 16U) & 0xFU;
        const uint32_t accOrLo = (raw >> 12U) & 0xFU;
        const uint32_t rightReg = (raw >> 8U) & 0xFU;
        const uint32_t leftReg = raw & 0xFU;
        const uint32_t leftShift = (raw & (1U << 5U)) != 0U ? 16U : 0U;
        const uint32_t rightShift = (raw & (1U << 6U)) != 0U ? 16U : 0U;
        const int32_t left = static_cast<int16_t>(state->R[leftReg] >> leftShift);
        const int32_t right = static_cast<int16_t>(state->R[rightReg] >> rightShift);
        if (halfForm == 0x01600080U) {
            state->R[dstHi] = static_cast<uint32_t>(left * right);
        } else if (halfForm == 0x01000080U) {
            const int64_t value =
                static_cast<int64_t>(left) * right + static_cast<int32_t>(state->R[accOrLo]);
            const bool saturated = value < -INT64_C(2147483648) || value > INT64_C(2147483647);
            state->R[dstHi] = static_cast<uint32_t>(value);
            state->SetSaturationFlag(saturated);
        } else {
            const int64_t product = static_cast<int64_t>(left) * right;
            uint64_t value = (static_cast<uint64_t>(state->R[dstHi]) << 32U) | state->R[accOrLo];
            value += static_cast<uint64_t>(product);
            state->R[accOrLo] = static_cast<uint32_t>(value);
            state->R[dstHi] = static_cast<uint32_t>(value >> 32U);
        }
        return FlowOk();
    }

    // Media / Extension group ((raw & 0x0F000010) == 0x06000010)
    if ((raw & 0x0F000010U) == 0x06000010U) {
        const uint32_t rd = (raw >> 12U) & 0xFU;
        const uint32_t rm = raw & 0xFU;
        const uint32_t rev = raw & 0x0FFF0FF0U;
        if (rev == 0x06BF0F30U) {
            const uint32_t v = state->R[rm];
            state->R[rd] = ((v & 0x000000FFU) << 24U) | ((v & 0x0000FF00U) << 8U) |
                           ((v & 0x00FF0000U) >> 8U) | ((v & 0xFF000000U) >> 24U);
            return FlowOk();
        }
        if (rev == 0x06BF0FB0U) {
            const uint32_t v = state->R[rm];
            state->R[rd] = ((v & 0x00FF00FFU) << 8U) | ((v & 0xFF00FF00U) >> 8U);
            return FlowOk();
        }
        if (rev == 0x06FF0FB0U) {
            const uint32_t v = state->R[rm];
            const uint16_t swapped = static_cast<uint16_t>(((v & 0x00FFU) << 8U) | ((v & 0xFF00U) >> 8U));
            state->R[rd] = static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(swapped)));
            return FlowOk();
        }
        if ((raw & 0x0FF00FF0U) == 0x06800FB0U) { // SEL
            const uint32_t rn = (raw >> 16U) & 0xFU;
            const uint32_t ge = (state->PreservedCpsr() >> 16U) & 0xFU;
            const uint32_t left = state->R[rn];
            const uint32_t right = state->R[rm];
            uint32_t value = 0U;
            for (uint32_t lane = 0U; lane < 4U; ++lane) {
                const uint32_t mask = 0xFFU << (lane * 8U);
                value |= (((ge >> lane) & 1U) != 0U ? left : right) & mask;
            }
            state->R[rd] = value;
            return FlowOk();
        }
        const uint32_t pack = raw & 0x0FF00070U;
        if (pack == 0x06800010U || pack == 0x06800050U) {
            const uint32_t rn = (raw >> 16U) & 0xFU;
            const uint32_t amount = (raw >> 7U) & 0x1FU;
            const uint32_t stype = (pack == 0x06800010U) ? 0U : 2U;
            const auto shifted = Sm3dlAotShiftImmediate(state->R[rm], stype, amount, state->Flags.C());
            const uint32_t loMask = (stype == 0U) ? 0x0000FFFFU : 0xFFFF0000U;
            const uint32_t hiMask = (stype == 0U) ? 0xFFFF0000U : 0x0000FFFFU;
            state->R[rd] = (state->R[rn] & loMask) | (shifted.Value & hiMask);
            return FlowOk();
        }
        const uint32_t sat = raw & 0x0FE00030U;
        if (sat == 0x06A00010U || sat == 0x06E00010U) {
            const bool isSigned = (sat == 0x06A00010U);
            const uint32_t stype = (raw & (1U << 6U)) != 0U ? 2U : 0U;
            const uint32_t amount = (raw >> 7U) & 0x1FU;
            const uint32_t bits = ((raw >> 16U) & 0x1FU) + (isSigned ? 1U : 0U);
            const auto shifted = Sm3dlAotShiftImmediate(state->R[rm], stype, amount, state->Flags.C());
            const int64_t source = static_cast<int32_t>(shifted.Value);
            int64_t low = 0;
            int64_t high = 0;
            if (isSigned) {
                if (bits == 32U) {
                    low = -INT64_C(2147483648);
                    high = INT64_C(2147483647);
                } else {
                    low = -(INT64_C(1) << (bits - 1U));
                    high = (INT64_C(1) << (bits - 1U)) - 1;
                }
            } else {
                low = 0;
                high = (bits == 0U) ? 0 : ((INT64_C(1) << bits) - 1);
            }
            const int64_t clamped = source < low ? low : (source > high ? high : source);
            state->R[rd] = static_cast<uint32_t>(clamped);
            state->SetSaturationFlag(clamped != source);
            return FlowOk();
        }
        if ((raw & 0x0FF000F0U) == 0x066000F0U) { // UQSUB8
            const uint32_t rn = (raw >> 16U) & 0xFU;
            const uint32_t left = state->R[rn];
            const uint32_t right = state->R[rm];
            uint32_t value = 0U;
            for (unsigned lane = 0U; lane < 4U; ++lane) {
                const unsigned shift = lane * 8U;
                const unsigned a = (left >> shift) & 0xFFU;
                const unsigned b = (right >> shift) & 0xFFU;
                value |= (a > b ? a - b : 0U) << shift;
            }
            state->R[rd] = value;
            return FlowOk();
        }
        if ((raw & 0x0FF00FF0U) == 0x06A00F30U || (raw & 0x0FF00FF0U) == 0x06E00F30U) { // SSAT16/USAT16
            const uint32_t rn = raw & 0xFU;
            const bool isSigned = (raw & 0x0FF00000U) == 0x06A00000U;
            const uint32_t bits = ((raw >> 16U) & 0xFU) + (isSigned ? 1U : 0U);
            const int32_t low = isSigned ? -(1 << (bits - 1U)) : 0;
            const int32_t high = isSigned ? ((1 << (bits - 1U)) - 1) : ((1 << bits) - 1);
            const uint32_t source = state->R[rn];
            const int32_t lane0 = static_cast<int16_t>(source);
            const int32_t lane1 = static_cast<int16_t>(source >> 16U);
            const int32_t c0 = lane0 < low ? low : (lane0 > high ? high : lane0);
            const int32_t c1 = lane1 < low ? low : (lane1 > high ? high : lane1);
            state->R[rd] = (static_cast<uint32_t>(c0) & 0xFFFFU) | (static_cast<uint32_t>(c1) << 16U);
            state->SetSaturationFlag(c0 != lane0 || c1 != lane1);
            return FlowOk();
        }
        if ((raw & 0x0F800010U) == 0x06000010U) { // Parallel add/subtract
            const uint32_t op1 = (raw >> 20U) & 7U;
            const uint32_t op2 = (raw >> 5U) & 7U;
            if (op1 == 0U || op1 == 4U) {
                return {Sm3dlWholeAotFlowKind::Unsupported, pc, raw};
            }
            const uint32_t rn = (raw >> 16U) & 0xFU;
            const bool isSigned = (op1 == 1U || op1 == 2U || op1 == 3U);
            const bool setGe = (op1 == 1U || op1 == 5U);
            const bool sat = (op1 == 2U || op1 == 6U);
            const bool halve = (op1 == 3U || op1 == 7U);
            const uint32_t left = state->R[rn];
            const uint32_t right = state->R[rm];
            uint32_t value = 0U;
            uint32_t ge = 0U;
            auto laneVal = [&](uint32_t src, uint32_t laneIdx, uint32_t width) -> int32_t {
                const uint32_t shifted = src >> (laneIdx * width);
                if (width == 16U) {
                    return isSigned ? static_cast<int32_t>(static_cast<int16_t>(shifted))
                                    : static_cast<int32_t>(static_cast<uint16_t>(shifted));
                }
                return isSigned ? static_cast<int32_t>(static_cast<int8_t>(shifted))
                                : static_cast<int32_t>(static_cast<uint8_t>(shifted));
            };
            auto applyLane = [&](uint32_t idx, uint32_t width, uint32_t lLane, uint32_t rLane, bool isSub) {
                const uint32_t mask = (1U << width) - 1U;
                const int32_t res = isSub ? (laneVal(left, lLane, width) - laneVal(right, rLane, width))
                                          : (laneVal(left, lLane, width) + laneVal(right, rLane, width));
                int32_t outLane = res;
                if (sat) {
                    const int32_t lo = isSigned ? -(1 << (width - 1U)) : 0;
                    const int32_t hi = isSigned ? ((1 << (width - 1U)) - 1) : static_cast<int32_t>(mask);
                    outLane = res < lo ? lo : (res > hi ? hi : res);
                } else if (halve) {
                    outLane = res >> 1;
                }
                value |= (static_cast<uint32_t>(outLane) & mask) << (idx * width);
                if (setGe) {
                    const int32_t threshold = (!isSigned && !isSub) ? static_cast<int32_t>(mask + 1U) : 0;
                    const uint32_t geBits = (width == 16U) ? (0x3U << (idx * 2U)) : (1U << idx);
                    if (res >= threshold) {
                        ge |= geBits;
                    }
                }
            };
            if (op2 == 0U) {
                applyLane(0U, 16U, 0U, 0U, false);
                applyLane(1U, 16U, 1U, 1U, false);
            } else if (op2 == 1U) {
                applyLane(0U, 16U, 0U, 1U, true);
                applyLane(1U, 16U, 1U, 0U, false);
            } else if (op2 == 2U) {
                applyLane(0U, 16U, 0U, 1U, false);
                applyLane(1U, 16U, 1U, 0U, true);
            } else if (op2 == 3U) {
                applyLane(0U, 16U, 0U, 0U, true);
                applyLane(1U, 16U, 1U, 1U, true);
            } else if (op2 == 4U || op2 == 7U) {
                const bool isSub = (op2 == 7U);
                for (uint32_t i = 0U; i < 4U; ++i) {
                    applyLane(i, 8U, i, i, isSub);
                }
            } else {
                return {Sm3dlWholeAotFlowKind::Unsupported, pc, raw};
            }
            state->R[rd] = value;
            if (setGe) {
                state->SetPreservedCpsrBits(0x000F0000U, ge << 16U);
            }
            return FlowOk();
        }
        // SXT/UXT/SXTA/UXTA/SXTB16/UXTB16/SXTAB16/UXTAB16
        const uint32_t ext = raw & 0x0FF000F0U;
        const bool isSigned = (ext == 0x06800070U || ext == 0x06A00070U || ext == 0x06B00070U);
        const bool isUnsigned = (ext == 0x06C00070U || ext == 0x06E00070U || ext == 0x06F00070U);
        if (isSigned || isUnsigned) {
            const uint32_t rn = (raw >> 16U) & 0xFU;
            const uint32_t rotate = ((raw >> 10U) & 3U) * 8U;
            const uint32_t source = Sm3dlAotRor(ReadCoreReg(*state, rm, pc), rotate);
            const bool byte16 = (ext == 0x06800070U || ext == 0x06C00070U);
            if (byte16) {
                const uint32_t loSrc = isSigned
                    ? static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>(source)))
                    : static_cast<uint32_t>(static_cast<uint8_t>(source));
                const uint32_t hiSrc = isSigned
                    ? static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>(source >> 16U)))
                    : static_cast<uint32_t>(static_cast<uint8_t>(source >> 16U));
                if (rn != 15U) {
                    const uint32_t base = state->R[rn];
                    const uint32_t lo = (base + loSrc) & 0xFFFFU;
                    const uint32_t hi = ((base >> 16U) + hiSrc) & 0xFFFFU;
                    state->R[rd] = lo | (hi << 16U);
                } else {
                    state->R[rd] = (loSrc & 0xFFFFU) | ((hiSrc & 0xFFFFU) << 16U);
                }
                return FlowOk();
            }
            const bool isByte = (ext == 0x06A00070U || ext == 0x06E00070U);
            uint32_t value = 0U;
            if (isSigned) {
                value = isByte ? static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>(source)))
                               : static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(source)));
            } else {
                value = isByte ? static_cast<uint32_t>(static_cast<uint8_t>(source))
                               : static_cast<uint32_t>(static_cast<uint16_t>(source));
            }
            if (rn != 15U) {
                value += state->R[rn];
            }
            state->R[rd] = value;
            return FlowOk();
        }
    }

    return {Sm3dlWholeAotFlowKind::Unsupported, pc, raw};
}

__attribute__((used))
Sm3dlWholeAotFlow sm3dl_native_yaz0_decomp_fast_c(
    Sm3dlWholeAotContext* context,
    Sm3dlAotArchitecturalState* state) noexcept {
    if (context == nullptr || state == nullptr) {
        return {Sm3dlWholeAotFlowKind::Unsupported, 0U, 0U};
    }
    const uint32_t decompPc = GetCtrYaz0DecompPc();
    const int64_t yieldDeadlineNs =
        (decompPc != 0U && NativeCurrentThreadIsSecondary())
            ? NativeSecondaryYieldDeadlineNs()
            : 0;
    uint32_t retVal = 0U;
    uint32_t faultAddr = 0U;
    const CtrYaz0ExecStatus status = ExecuteCtrYaz0DecompEx(
        context->Memory, state->R[0], state->R[1], yieldDeadlineNs, retVal, faultAddr);
    if (status == CtrYaz0ExecStatus::Yielded) {
        return Sm3dlAotBlockLimit(*context, decompPc);
    }
    if (status == CtrYaz0ExecStatus::Faulted) {
        return sm3dl_asm_memory_fault(context, state->R[14], faultAddr);
    }
    state->R[0] = retVal;
    return {Sm3dlWholeAotFlowKind::Returned, state->R[14], 0U};
}

__attribute__((used))
Sm3dlWholeAotFlow sm3dl_native_yaz0_stream_fast_c(
    Sm3dlWholeAotContext* context,
    Sm3dlAotArchitecturalState* state) noexcept {
    if (context == nullptr || state == nullptr) {
        return {Sm3dlWholeAotFlowKind::Unsupported, 0U, 0U};
    }
    const uint32_t streamPc = GetCtrYaz0StreamDecompPc();
    const int64_t yieldDeadlineNs =
        (streamPc != 0U && NativeCurrentThreadIsSecondary())
            ? NativeSecondaryYieldDeadlineNs()
            : 0;
    uint32_t retVal = 0U;
    uint32_t faultAddr = 0U;
    uint32_t consumedSrc = 0U;
    const CtrYaz0ExecStatus status = ExecuteCtrYaz0StreamDecompEx(
        context->Memory, state->R[0], state->R[1], state->R[2],
        yieldDeadlineNs, retVal, faultAddr, consumedSrc);
    if (status == CtrYaz0ExecStatus::Yielded) {
        state->R[1] += consumedSrc;
        state->R[2] -= consumedSrc;
        return Sm3dlAotBlockLimit(*context, streamPc);
    }
    if (status == CtrYaz0ExecStatus::Faulted) {
        return sm3dl_asm_memory_fault(context, state->R[14], faultAddr);
    }
    state->R[0] = retVal;
    return {Sm3dlWholeAotFlowKind::Returned, state->R[14], 0U};
}

__attribute__((used))
Sm3dlWholeAotFlow sm3dl_native_memcpy_fast_c(
    Sm3dlWholeAotContext* context,
    Sm3dlAotArchitecturalState* state) noexcept {
    if (context == nullptr || state == nullptr) {
        return {Sm3dlWholeAotFlowKind::Unsupported, 0U, 0U};
    }
    uint32_t faultAddr = 0U;
    if (!ExecuteCtrFastMemcpy(context->Memory, state->R[0], state->R[1], state->R[2], false, faultAddr)) {
        return sm3dl_asm_memory_fault(context, state->R[14], faultAddr);
    }
    return {Sm3dlWholeAotFlowKind::Returned, state->R[14], 0U};
}

__attribute__((used))
Sm3dlWholeAotFlow sm3dl_native_memmove_fast_c(
    Sm3dlWholeAotContext* context,
    Sm3dlAotArchitecturalState* state) noexcept {
    if (context == nullptr || state == nullptr) {
        return {Sm3dlWholeAotFlowKind::Unsupported, 0U, 0U};
    }
    uint32_t faultAddr = 0U;
    if (!ExecuteCtrFastMemcpy(context->Memory, state->R[0], state->R[1], state->R[2], true, faultAddr)) {
        return sm3dl_asm_memory_fault(context, state->R[14], faultAddr);
    }
    return {Sm3dlWholeAotFlowKind::Returned, state->R[14], 0U};
}

__attribute__((used))
Sm3dlWholeAotFlow sm3dl_native_memclr_fast_c(
    Sm3dlWholeAotContext* context,
    Sm3dlAotArchitecturalState* state) noexcept {
    if (context == nullptr || state == nullptr) {
        return {Sm3dlWholeAotFlowKind::Unsupported, 0U, 0U};
    }
    uint32_t faultAddr = 0U;
    if (!ExecuteCtrFastMemset(context->Memory, state->R[0], state->R[1], 0U, faultAddr)) {
        return sm3dl_asm_memory_fault(context, state->R[14], faultAddr);
    }
    return {Sm3dlWholeAotFlowKind::Returned, state->R[14], 0U};
}

__attribute__((used))
Sm3dlWholeAotFlow sm3dl_native_memset_fast_c(
    Sm3dlWholeAotContext* context,
    Sm3dlAotArchitecturalState* state) noexcept {
    if (context == nullptr || state == nullptr) {
        return {Sm3dlWholeAotFlowKind::Unsupported, 0U, 0U};
    }
    uint32_t faultAddr = 0U;
    if (!ExecuteCtrFastMemset(context->Memory, state->R[0], state->R[1],
                              static_cast<uint8_t>(state->R[2] & 0xFFU), faultAddr)) {
        return sm3dl_asm_memory_fault(context, state->R[14], faultAddr);
    }
    return {Sm3dlWholeAotFlowKind::Returned, state->R[14], 0U};
}

__attribute__((used))
Sm3dlWholeAotFlow sm3dl_native_strlen_fast_c(
    Sm3dlWholeAotContext* context,
    Sm3dlAotArchitecturalState* state) noexcept {
    if (context == nullptr || state == nullptr) {
        return {Sm3dlWholeAotFlowKind::Unsupported, 0U, 0U};
    }
    uint32_t len = 0U;
    uint32_t faultAddr = 0U;
    if (!ExecuteCtrFastStrlen(context->Memory, state->R[0], len, faultAddr)) {
        return sm3dl_asm_memory_fault(context, state->R[14], faultAddr);
    }
    state->R[0] = len;
    return {Sm3dlWholeAotFlowKind::Returned, state->R[14], 0U};
}

__attribute__((used))
Sm3dlWholeAotFlow sm3dl_native_strcmp_fast_c(
    Sm3dlWholeAotContext* context,
    Sm3dlAotArchitecturalState* state) noexcept {
    if (context == nullptr || state == nullptr) {
        return {Sm3dlWholeAotFlowKind::Unsupported, 0U, 0U};
    }
    int32_t cmp = 0;
    uint32_t faultAddr = 0U;
    if (!ExecuteCtrFastStrcmp(context->Memory, state->R[0], state->R[1], cmp, faultAddr)) {
        return sm3dl_asm_memory_fault(context, state->R[14], faultAddr);
    }
    state->R[0] = static_cast<uint32_t>(cmp);
    return {Sm3dlWholeAotFlowKind::Returned, state->R[14], 0U};
}

__attribute__((used))
Sm3dlWholeAotFlow sm3dl_native_streq_fast_c(
    Sm3dlWholeAotContext* context,
    Sm3dlAotArchitecturalState* state) noexcept {
    if (context == nullptr || state == nullptr) {
        return {Sm3dlWholeAotFlowKind::Unsupported, 0U, 0U};
    }
    uint32_t eq = 0U;
    uint32_t faultAddr = 0U;
    if (!ExecuteCtrFastStreq(context->Memory, state->R[0], state->R[1], eq, faultAddr)) {
        return sm3dl_asm_memory_fault(context, state->R[14], faultAddr);
    }
    state->R[0] = eq;
    return {Sm3dlWholeAotFlowKind::Returned, state->R[14], 0U};
}

__attribute__((used))
Sm3dlWholeAotFlow sm3dl_native_sead_random_u32_fast_c(
    Sm3dlWholeAotContext* context,
    Sm3dlAotArchitecturalState* state) noexcept {
    if (context == nullptr || state == nullptr) {
        return {Sm3dlWholeAotFlowKind::Unsupported, 0U, 0U};
    }
    uint32_t t = 0U;
    uint32_t y = 0U;
    uint32_t z = 0U;
    uint32_t w = 0U;
    uint32_t faultAddr = 0U;
    if (!ExecuteCtrFastSeadRandomU32(context->Memory, state->R[0], t, y, z, w, faultAddr)) {
        return sm3dl_asm_memory_fault(context, state->R[14], faultAddr);
    }
    state->R[0] = t;
    state->R[1] = t;
    state->R[2] = w;
    state->R[3] = z;
    state->R[12] = y;
    return {Sm3dlWholeAotFlowKind::Returned, state->R[14], 0U};
}

__attribute__((used))
Sm3dlWholeAotFlow sm3dl_native_vec3_add_fast_c(
    Sm3dlWholeAotContext* context,
    Sm3dlAotArchitecturalState* state) noexcept {
    if (context == nullptr || state == nullptr) {
        return {Sm3dlWholeAotFlowKind::Unsupported, 0U, 0U};
    }
    uint32_t faultAddr = 0U;
    if (!ExecuteCtrFastVec3Op(context->Memory, state->R[0], state->R[1], state->R[2],
                              CtrVec3Op::Add, faultAddr)) {
        return sm3dl_asm_memory_fault(context, state->R[14], faultAddr);
    }
    return {Sm3dlWholeAotFlowKind::Returned, state->R[14], 0U};
}

__attribute__((used))
Sm3dlWholeAotFlow sm3dl_native_vec3_sub_fast_c(
    Sm3dlWholeAotContext* context,
    Sm3dlAotArchitecturalState* state) noexcept {
    if (context == nullptr || state == nullptr) {
        return {Sm3dlWholeAotFlowKind::Unsupported, 0U, 0U};
    }
    uint32_t faultAddr = 0U;
    if (!ExecuteCtrFastVec3Op(context->Memory, state->R[0], state->R[1], state->R[2],
                              CtrVec3Op::Sub, faultAddr)) {
        return sm3dl_asm_memory_fault(context, state->R[14], faultAddr);
    }
    return {Sm3dlWholeAotFlowKind::Returned, state->R[14], 0U};
}

__attribute__((used))
Sm3dlWholeAotFlow sm3dl_native_vec3_mul_fast_c(
    Sm3dlWholeAotContext* context,
    Sm3dlAotArchitecturalState* state) noexcept {
    if (context == nullptr || state == nullptr) {
        return {Sm3dlWholeAotFlowKind::Unsupported, 0U, 0U};
    }
    uint32_t faultAddr = 0U;
    if (!ExecuteCtrFastVec3Op(context->Memory, state->R[0], state->R[1], state->R[2],
                              CtrVec3Op::Mul, faultAddr)) {
        return sm3dl_asm_memory_fault(context, state->R[14], faultAddr);
    }
    return {Sm3dlWholeAotFlowKind::Returned, state->R[14], 0U};
}

__attribute__((used))
Sm3dlWholeAotFlow sm3dl_native_vec3_div_fast_c(
    Sm3dlWholeAotContext* context,
    Sm3dlAotArchitecturalState* state) noexcept {
    if (context == nullptr || state == nullptr) {
        return {Sm3dlWholeAotFlowKind::Unsupported, 0U, 0U};
    }
    uint32_t faultAddr = 0U;
    if (!ExecuteCtrFastVec3Op(context->Memory, state->R[0], state->R[1], state->R[2],
                              CtrVec3Op::Div, faultAddr)) {
        return sm3dl_asm_memory_fault(context, state->R[14], faultAddr);
    }
    return {Sm3dlWholeAotFlowKind::Returned, state->R[14], 0U};
}

__attribute__((used))
Sm3dlWholeAotFlow sm3dl_native_mtx34_mult_vec_fast_c(
    Sm3dlWholeAotContext* context,
    Sm3dlAotArchitecturalState* state) noexcept {
    if (context == nullptr || state == nullptr) {
        return {Sm3dlWholeAotFlowKind::Unsupported, 0U, 0U};
    }
    uint32_t faultAddr = 0U;
    if (!ExecuteCtrFastMtx34MultVec(context->Memory, state->R[0], state->R[1], state->R[2],
                                    faultAddr)) {
        return sm3dl_asm_memory_fault(context, state->R[14], faultAddr);
    }
    return {Sm3dlWholeAotFlowKind::Returned, state->R[14], 0U};
}

__attribute__((used))
Sm3dlWholeAotFlow sm3dl_native_mtx33_mult_vec_fast_c(
    Sm3dlWholeAotContext* context,
    Sm3dlAotArchitecturalState* state) noexcept {
    if (context == nullptr || state == nullptr) {
        return {Sm3dlWholeAotFlowKind::Unsupported, 0U, 0U};
    }
    uint32_t faultAddr = 0U;
    if (!ExecuteCtrFastMtx33MultVec(context->Memory, state->R[0], state->R[1], state->R[2],
                                    faultAddr)) {
        return sm3dl_asm_memory_fault(context, state->R[14], faultAddr);
    }
    return {Sm3dlWholeAotFlowKind::Returned, state->R[14], 0U};
}

__attribute__((used))
Sm3dlWholeAotFlow sm3dl_native_mtx34_mult_vec_sr_fast_c(
    Sm3dlWholeAotContext* context,
    Sm3dlAotArchitecturalState* state) noexcept {
    if (context == nullptr || state == nullptr) {
        return {Sm3dlWholeAotFlowKind::Unsupported, 0U, 0U};
    }
    uint32_t faultAddr = 0U;
    if (!ExecuteCtrFastMtx34MultVecSr(context->Memory, state->R[0], state->R[1], state->R[2],
                                      faultAddr)) {
        return sm3dl_asm_memory_fault(context, state->R[14], faultAddr);
    }
    return {Sm3dlWholeAotFlowKind::Returned, state->R[14], 0U};
}

__attribute__((used))
Sm3dlWholeAotFlow sm3dl_native_mtx34_mult_fast_c(
    Sm3dlWholeAotContext* context,
    Sm3dlAotArchitecturalState* state) noexcept {
    if (context == nullptr || state == nullptr) {
        return {Sm3dlWholeAotFlowKind::Unsupported, 0U, 0U};
    }
    uint32_t faultAddr = 0U;
    if (!ExecuteCtrFastMtx34Mult(context->Memory, state->R[0], state->R[1], state->R[2],
                                 faultAddr)) {
        return sm3dl_asm_memory_fault(context, state->R[14], faultAddr);
    }
    return {Sm3dlWholeAotFlowKind::Returned, state->R[14], 0U};
}

__attribute__((used))
Sm3dlWholeAotFlow sm3dl_native_mtx44_copy_fast_c(
    Sm3dlWholeAotContext* context,
    Sm3dlAotArchitecturalState* state) noexcept {
    if (context == nullptr || state == nullptr) {
        return {Sm3dlWholeAotFlowKind::Unsupported, 0U, 0U};
    }
    uint32_t faultAddr = 0U;
    if (!ExecuteCtrFastMtx44Copy(context->Memory, state->R[0], state->R[1], faultAddr)) {
        return sm3dl_asm_memory_fault(context, state->R[14], faultAddr);
    }
    return {Sm3dlWholeAotFlowKind::Returned, state->R[14], 0U};
}

__attribute__((used))
Sm3dlWholeAotFlow sm3dl_native_set_mtx34_fast_c(
    Sm3dlWholeAotContext* context,
    Sm3dlAotArchitecturalState* state) noexcept {
    if (context == nullptr || state == nullptr) {
        return {Sm3dlWholeAotFlowKind::Unsupported, 0U, 0U};
    }
    uint32_t faultAddr = 0U;
    if (!ExecuteCtrFastSetMtx(context->Memory, state->R[0], state->R[1], state->R[2], 3U,
                              faultAddr)) {
        return sm3dl_asm_memory_fault(context, state->R[14], faultAddr);
    }
    state->R[1] += 48U;
    return {Sm3dlWholeAotFlowKind::Returned, state->R[14], 0U};
}

__attribute__((used))
Sm3dlWholeAotFlow sm3dl_native_set_mtx44_fast_c(
    Sm3dlWholeAotContext* context,
    Sm3dlAotArchitecturalState* state) noexcept {
    if (context == nullptr || state == nullptr) {
        return {Sm3dlWholeAotFlowKind::Unsupported, 0U, 0U};
    }
    uint32_t faultAddr = 0U;
    if (!ExecuteCtrFastSetMtx(context->Memory, state->R[0], state->R[1], state->R[2], 4U,
                              faultAddr)) {
        return sm3dl_asm_memory_fault(context, state->R[14], faultAddr);
    }
    state->R[1] += 64U;
    return {Sm3dlWholeAotFlowKind::Returned, state->R[14], 0U};
}

__attribute__((used))
Sm3dlWholeAotFlow sm3dl_native_gr_make_padding_fast_c(
    Sm3dlWholeAotContext* context,
    Sm3dlAotArchitecturalState* state) noexcept {
    if (context == nullptr || state == nullptr) {
        return {Sm3dlWholeAotFlowKind::Unsupported, 0U, 0U};
    }
    uint32_t nextCmd = state->R[0];
    uint32_t faultAddr = 0U;
    if (!ExecuteCtrFastGrMakePaddingCmd(context->Memory, state->R[0], state->R[1],
                                        nextCmd, faultAddr)) {
        return sm3dl_asm_memory_fault(context, state->R[14], faultAddr);
    }
    state->R[0] = nextCmd;
    return {Sm3dlWholeAotFlowKind::Returned, state->R[14], 0U};
}

__attribute__((used))
Sm3dlWholeAotFlow sm3dl_native_gr_make_jump_fast_c(
    Sm3dlWholeAotContext* context,
    Sm3dlAotArchitecturalState* state) noexcept {
    if (context == nullptr || state == nullptr) {
        return {Sm3dlWholeAotFlowKind::Unsupported, 0U, 0U};
    }
    uint32_t nextCmd = state->R[0];
    uint32_t faultAddr = 0U;
    if (!ExecuteCtrFastGrMakeJumpCmd(context->Memory, state->R[0], state->R[1],
                                     state->R[2], state->R[3], nextCmd, faultAddr)) {
        return sm3dl_asm_memory_fault(context, state->R[14], faultAddr);
    }
    state->R[0] = nextCmd;
    return {Sm3dlWholeAotFlowKind::Returned, state->R[14], 0U};
}

__attribute__((used))
Sm3dlWholeAotFlow sm3dl_native_gr_jump_helper_put_fast_c(
    Sm3dlWholeAotContext* context,
    Sm3dlAotArchitecturalState* state) noexcept {
    if (context == nullptr || state == nullptr) {
        return {Sm3dlWholeAotFlowKind::Unsupported, 0U, 0U};
    }
    uint32_t outR0 = state->R[0];
    uint32_t faultAddr = 0U;
    if (!ExecuteCtrFastGrJumpHelperPut(context->Memory, state->R[0], state->R[1],
                                       state->R[2], outR0, faultAddr)) {
        return sm3dl_asm_memory_fault(context, state->R[14], faultAddr);
    }
    state->R[0] = outR0;
    return {Sm3dlWholeAotFlowKind::Returned, state->R[14], 0U};
}

__attribute__((used))
Sm3dlWholeAotFlow sm3dl_native_gr_uniform_load_fast_c(
    Sm3dlWholeAotContext* context,
    Sm3dlAotArchitecturalState* state) noexcept {
    if (context == nullptr || state == nullptr) {
        return {Sm3dlWholeAotFlowKind::Unsupported, 0U, 0U};
    }
    uint32_t vec4Count = 0U;
    if (!context->Memory.ReadFast<uint32_t>(state->R[13], &vec4Count)) {
        return sm3dl_asm_memory_fault(context, state->R[14], state->R[13]);
    }
    uint32_t nextCmd = state->R[1];
    uint32_t faultAddr = 0U;
    if (!ExecuteCtrFastGrUniformMakeLoadCmd(context->Memory, state->R[1], state->R[2],
                                            state->R[3], vec4Count, nextCmd, faultAddr)) {
        return sm3dl_asm_memory_fault(context, state->R[14], faultAddr);
    }
    state->R[0] = nextCmd;
    return {Sm3dlWholeAotFlowKind::Returned, state->R[14], 0U};
}

static_assert(offsetof(a32::GuestState, thread_pointer) == 72U);
static_assert(offsetof(a32::GuestState, exclusive_address) == 204U);
static_assert(offsetof(a32::GuestState, exclusive_token) == 208U);
static_assert(offsetof(a32::GuestState, exclusive_size) == 216U);
static_assert(offsetof(a32::GuestState, exclusive_valid) == 217U);

__attribute__((used))
Sm3dlWholeAotFlow sm3dl_native_critsec_enter_fast_c(
    a32::GuestState* guest,
    Sm3dlWholeAotContext* context,
    Sm3dlAotArchitecturalState* state,
    uint32_t isResume,
    uint32_t resumePc) noexcept {
    if (guest == nullptr || context == nullptr || state == nullptr) {
        return {Sm3dlWholeAotFlowKind::Unsupported, resumePc, 0U};
    }
    const CtrFastCritSecTargets targets = GetCtrFastCritSecTargets();
    NativeA32Memory& memory = context->Memory;
    if (isResume != 0U) {
        const uint32_t cs = state->R[4];
        if (targets.EnterPc == 0U) {
            return {Sm3dlWholeAotFlowKind::Unsupported, resumePc, 0U};
        }
        if (resumePc == targets.EnterPc + 0x18U) {
            if (targets.EnterLockTargetPc == 0U) {
                return {Sm3dlWholeAotFlowKind::Unsupported, resumePc, 0U};
            }
            state->R[0] = cs;
            state->R[14] = targets.EnterPc + 0x20U;
            return {Sm3dlWholeAotFlowKind::Branch, targets.EnterLockTargetPc, 0U};
        }
        if (resumePc == targets.EnterPc + 0x20U) {
            if (!memory.WriteFast<uint32_t>(cs + 4U, guest->thread_pointer)) {
                return sm3dl_asm_memory_fault(context, resumePc, cs + 4U);
            }
        } else if (resumePc != targets.EnterPc + 0x28U) {
            return {Sm3dlWholeAotFlowKind::Unsupported, resumePc, 0U};
        }
        uint32_t count = 0U;
        if (!memory.ReadFast<uint32_t>(cs + 8U, &count)) {
            return sm3dl_asm_memory_fault(context, resumePc, cs + 8U);
        }
        count += 1U;
        if (!memory.WriteFast<uint32_t>(cs + 8U, count)) {
            return sm3dl_asm_memory_fault(context, resumePc, cs + 8U);
        }
        state->R[0] = count;
        const uint32_t sp = state->R[13];
        uint32_t savedR4 = 0U;
        uint32_t retPc = 0U;
        if (!memory.ReadFast<uint32_t>(sp, &savedR4)) {
            return sm3dl_asm_memory_fault(context, resumePc, sp);
        }
        if (!memory.ReadFast<uint32_t>(sp + 4U, &retPc)) {
            return sm3dl_asm_memory_fault(context, resumePc, sp + 4U);
        }
        state->R[4] = savedR4;
        state->R[13] = sp + 8U;
        return {Sm3dlWholeAotFlowKind::Returned, retPc, 0U};
    }

    const uint32_t cs = state->R[0];
    uint32_t owner = 0U;
    if (!memory.ReadFast<uint32_t>(cs + 4U, &owner)) {
        return sm3dl_asm_memory_fault(context, state->R[14], cs + 4U);
    }
    if (owner == guest->thread_pointer) {
        uint32_t count = 0U;
        if (!memory.ReadFast<uint32_t>(cs + 8U, &count)) {
            return sm3dl_asm_memory_fault(context, state->R[14], cs + 8U);
        }
        count += 1U;
        if (!memory.WriteFast<uint32_t>(cs + 8U, count)) {
            return sm3dl_asm_memory_fault(context, state->R[14], cs + 8U);
        }
        state->R[0] = count;
        return {Sm3dlWholeAotFlowKind::Returned, state->R[14], 0U};
    }

    uint32_t lockRaw = 0U;
    if (!memory.ReadFast<uint32_t>(cs, &lockRaw)) {
        return sm3dl_asm_memory_fault(context, state->R[14], cs);
    }
    const int32_t lockSigned = static_cast<int32_t>(lockRaw);
    if (lockSigned > 0) {
        const uint32_t negLock = 0U - lockRaw;
        if (!memory.WriteFast<uint32_t>(cs, negLock)) {
            return sm3dl_asm_memory_fault(context, state->R[14], cs);
        }
        if (!memory.WriteFast<uint32_t>(cs + 4U, guest->thread_pointer)) {
            return sm3dl_asm_memory_fault(context, state->R[14], cs + 4U);
        }
        uint32_t count = 0U;
        if (!memory.ReadFast<uint32_t>(cs + 8U, &count)) {
            return sm3dl_asm_memory_fault(context, state->R[14], cs + 8U);
        }
        count += 1U;
        if (!memory.WriteFast<uint32_t>(cs + 8U, count)) {
            return sm3dl_asm_memory_fault(context, state->R[14], cs + 8U);
        }
        guest->exclusive_address = 0U;
        guest->exclusive_token = 0U;
        guest->exclusive_size = 0U;
        guest->exclusive_valid = false;
        state->R[0] = count;
        return {Sm3dlWholeAotFlowKind::Returned, state->R[14], 0U};
    }

    if (targets.EnterPc == 0U || targets.EnterLockTargetPc == 0U) {
        return {Sm3dlWholeAotFlowKind::Unsupported, targets.EnterPc, 0U};
    }
    const uint32_t newSp = state->R[13] - 8U;
    if (!memory.WriteFast<uint32_t>(newSp, state->R[4])) {
        return sm3dl_asm_memory_fault(context, targets.EnterPc, newSp);
    }
    if (!memory.WriteFast<uint32_t>(newSp + 4U, state->R[14])) {
        return sm3dl_asm_memory_fault(context, targets.EnterPc, newSp + 4U);
    }
    state->R[13] = newSp;
    state->R[4] = cs;
    state->R[0] = cs;
    state->R[14] = targets.EnterPc + 0x20U;
    return {Sm3dlWholeAotFlowKind::Branch, targets.EnterLockTargetPc, 0U};
}

__attribute__((used))
Sm3dlWholeAotFlow sm3dl_native_critsec_leave_fast_c(
    a32::GuestState* guest,
    Sm3dlWholeAotContext* context,
    Sm3dlAotArchitecturalState* state,
    uint32_t isResume,
    uint32_t resumePc) noexcept {
    if (guest == nullptr || context == nullptr || state == nullptr) {
        return {Sm3dlWholeAotFlowKind::Unsupported, resumePc, 0U};
    }
    const CtrFastCritSecTargets targets = GetCtrFastCritSecTargets();
    NativeA32Memory& memory = context->Memory;
    const uint32_t cs = state->R[0];
    if (isResume != 0U) {
        if (targets.LeavePc == 0U) {
            return {Sm3dlWholeAotFlowKind::Unsupported, resumePc, 0U};
        }
        if (resumePc == targets.LeavePc + 0x10U) {
            if (!memory.WriteFast<uint32_t>(cs + 4U, 0U)) {
                return sm3dl_asm_memory_fault(context, resumePc, cs + 4U);
            }
            if (targets.LeaveUnlockTargetPc == 0U) {
                return {Sm3dlWholeAotFlowKind::Unsupported, resumePc, 0U};
            }
            return {Sm3dlWholeAotFlowKind::Branch, targets.LeaveUnlockTargetPc, 0U};
        }
        if (resumePc == targets.LeavePc + 0x1CU) {
            return {Sm3dlWholeAotFlowKind::Returned, state->R[14], 0U};
        }
        return {Sm3dlWholeAotFlowKind::Unsupported, resumePc, 0U};
    }

    uint32_t count = 0U;
    if (!memory.ReadFast<uint32_t>(cs + 8U, &count)) {
        return sm3dl_asm_memory_fault(context, state->R[14], cs + 8U);
    }
    count -= 1U;
    if (!memory.WriteFast<uint32_t>(cs + 8U, count)) {
        return sm3dl_asm_memory_fault(context, state->R[14], cs + 8U);
    }
    if (count != 0U) {
        return {Sm3dlWholeAotFlowKind::Returned, state->R[14], 0U};
    }
    if (!memory.WriteFast<uint32_t>(cs + 4U, 0U)) {
        return sm3dl_asm_memory_fault(context, state->R[14], cs + 4U);
    }
    uint32_t lockRaw = 0U;
    if (!memory.ReadFast<uint32_t>(cs, &lockRaw)) {
        return sm3dl_asm_memory_fault(context, state->R[14], cs);
    }
    const uint32_t negRaw = 0U - lockRaw;
    if (static_cast<int32_t>(negRaw) <= 1) {
        if (!memory.WriteFast<uint32_t>(cs, negRaw)) {
            return sm3dl_asm_memory_fault(context, state->R[14], cs);
        }
        guest->exclusive_address = 0U;
        guest->exclusive_token = 0U;
        guest->exclusive_size = 0U;
        guest->exclusive_valid = false;
        return {Sm3dlWholeAotFlowKind::Returned, state->R[14], 0U};
    }
    if (targets.LeaveUnlockTargetPc == 0U) {
        return {Sm3dlWholeAotFlowKind::Unsupported, targets.LeavePc, 0U};
    }
    return {Sm3dlWholeAotFlowKind::Branch, targets.LeaveUnlockTargetPc, 0U};
}

__attribute__((used))
Sm3dlWholeAotFlow sm3dl_native_vec3_scale_fast_c(
    a32::GuestState* guest,
    Sm3dlWholeAotContext* context,
    Sm3dlAotArchitecturalState* state) noexcept {
    if (guest == nullptr || context == nullptr || state == nullptr) {
        return {Sm3dlWholeAotFlowKind::Unsupported, 0U, 0U};
    }
    uint32_t faultAddress = 0U;
    if (!ExecuteCtrFastVec3Scale(context->Memory, state->R[0], state->R[1],
                                 guest->vfp[0], faultAddress)) {
        return sm3dl_asm_memory_fault(context, state->R[14], faultAddress);
    }
    return {Sm3dlWholeAotFlowKind::Returned, state->R[14], 0U};
}

__attribute__((used))
Sm3dlWholeAotFlow sm3dl_native_vec3_normalize_fast_c(
    a32::GuestState* guest,
    Sm3dlWholeAotContext* context,
    Sm3dlAotArchitecturalState* state) noexcept {
    if (guest == nullptr || context == nullptr || state == nullptr) {
        return {Sm3dlWholeAotFlowKind::Unsupported, 0U, 0U};
    }
    uint32_t lenBits = 0U;
    uint32_t faultAddress = 0U;
    if (!ExecuteCtrFastVec3Normalize(context->Memory, state->R[0], lenBits,
                                     faultAddress)) {
        return sm3dl_asm_memory_fault(context, state->R[14], faultAddress);
    }
    guest->vfp[0] = lenBits;
    return {Sm3dlWholeAotFlowKind::Returned, state->R[14], 0U};
}

__attribute__((used))
Sm3dlWholeAotFlow sm3dl_native_cxa_guard_acquire_fast_c(
    Sm3dlWholeAotContext* context,
    Sm3dlAotArchitecturalState* state) noexcept {
    if (context == nullptr || state == nullptr) {
        return {Sm3dlWholeAotFlowKind::Unsupported, 0U, 0U};
    }
    const uint32_t guardAddr = state->R[0];
    uint32_t guardVal = 0U;
    if (!context->Memory.ReadFast<uint32_t>(guardAddr, &guardVal)) {
        return sm3dl_asm_memory_fault(context, state->R[14], guardAddr);
    }
    if (guardVal != 0U) {
        state->R[0] = 0U;
        state->R[1] = guardVal;
        return {Sm3dlWholeAotFlowKind::Returned, state->R[14], 0U};
    }
    if (!context->Memory.WriteFast<uint32_t>(guardAddr, 1U)) {
        return sm3dl_asm_memory_fault(context, state->R[14], guardAddr);
    }
    state->R[0] = 1U;
    state->R[1] = 1U;
    return {Sm3dlWholeAotFlowKind::Returned, state->R[14], 0U};
}

__attribute__((used))
Sm3dlWholeAotFlow sm3dl_native_aeabi_vec_ctor_fast_c(
    a32::GuestState* guest,
    Sm3dlWholeAotContext* context,
    Sm3dlAotArchitecturalState* state) noexcept {
    if (guest == nullptr || context == nullptr || state == nullptr) {
        return {Sm3dlWholeAotFlowKind::Unsupported, 0U, 0U};
    }
    const uint32_t arrayPtr = state->R[0];
    const uint32_t ctorPc = state->R[1];
    const uint32_t elemSize = state->R[2];
    const uint32_t count = state->R[3];
    const uint32_t origLr = state->R[14];
    if (ctorPc == 0U || count == 0U) {
        if (context->BlocksRemaining != 0U) {
            --context->BlocksRemaining;
        }
        return {Sm3dlWholeAotFlowKind::Returned, origLr, 0U};
    }
    // Fast path for trivial ARM32 zero-filling leaf constructors of 4/8/12/16-byte
    // structs (e.g. `mov r1, #0; str r1, [r0, #0..elemSize-4]; bx lr`), collapsing
    // tens of thousands of nested guest calls into one native FillGuestBytes.
    if ((ctorPc & 3U) == 0U && elemSize >= 4U && elemSize <= 16U && (elemSize & 3U) == 0U) {
        const uint32_t storeWords = elemSize / 4U;
        uint32_t w0 = 0U;
        uint32_t wLast = 0U;
        NativeA32Memory& mem = context->Memory;
        if (mem.ReadFast<uint32_t>(ctorPc, &w0) &&
            (w0 & 0xFFFF0FFFU) == 0xE3A00000U && // mov rRd, #0
            mem.ReadFast<uint32_t>(ctorPc + (storeWords + 1U) * 4U, &wLast) &&
            wLast == 0xE12FFF1EU) { // bx lr
            const uint32_t zeroReg = (w0 >> 12U) & 0xFU;
            if (zeroReg >= 1U && zeroReg <= 3U) {
                bool allZeroStores = true;
                uint32_t seenMask = 0U;
                for (uint32_t k = 0U; k < storeWords; ++k) {
                    uint32_t sw = 0U;
                    if (!mem.ReadFast<uint32_t>(ctorPc + (k + 1U) * 4U, &sw) ||
                        (sw & 0xFFFFF000U) != (0xE5800000U | (zeroReg << 12U))) {
                        allZeroStores = false;
                        break;
                    }
                    const uint32_t off = sw & 0xFFFU;
                    if ((off & 3U) != 0U || off >= elemSize) {
                        allZeroStores = false;
                        break;
                    }
                    seenMask |= (1U << (off / 4U));
                }
                if (allZeroStores && seenMask == ((1U << storeWords) - 1U)) {
                    const uint64_t totalBytes =
                        static_cast<uint64_t>(elemSize) * static_cast<uint64_t>(count);
                    if (totalBytes <= 0x10000000ULL) {
                        uint32_t faultAddress = 0U;
                        if (!mem.FillGuestBytes(arrayPtr, static_cast<uint32_t>(totalBytes), 0U, &faultAddress)) {
                            return sm3dl_asm_memory_fault(context, origLr, faultAddress);
                        }
                        state->R[0] = arrayPtr;
                        if (context->BlocksRemaining != 0U) {
                            --context->BlocksRemaining;
                        }
                        return {Sm3dlWholeAotFlowKind::Returned, origLr, 0U};
                    }
                }
            }
        }
    }
    const CtrFastThumbTargets targets = GetCtrFastThumbTargets();
    const uint32_t basePc = targets.AeabiVecCtorNoCookieNoDtorPc;
    if (basePc == 0U) {
        return {Sm3dlWholeAotFlowKind::Unsupported, origLr, 0U};
    }
    const uint32_t origR4 = state->R[4];
    const uint32_t origR5 = state->R[5];
    const uint32_t origR6 = state->R[6];
    const uint32_t origR7 = state->R[7];
    const uint32_t origSp = state->R[13];
    // Push the exact 40-byte Thumb stack frame (`push {r0-r7, lr}; sub sp, #4`)
    // so any mid-ctor SVC, BlockLimit, or Thumb ctor seamlessly resumes at basePc + 0x16 | 1.
    const uint32_t newSp = origSp - 40U;
    const uint32_t frameWords[10] = {
        0U, arrayPtr, ctorPc, elemSize, count,
        origR4, origR5, origR6, origR7, origLr,
    };
    NativeA32Memory& memory = context->Memory;
    if (!memory.WriteWordsFast(newSp, frameWords, 10U)) {
        for (uint32_t i = 0U; i < 10U; ++i) {
            if (!memory.WriteFast<uint32_t>(newSp + i * 4U, frameWords[i])) {
                return sm3dl_asm_memory_fault(context, basePc | 1U, newSp + i * 4U);
            }
        }
    }
    const uint32_t resumeThumbPc = (basePc + 0x16U) | 1U;
    state->R[13] = newSp;
    state->R[6] = ctorPc;
    state->R[7] = elemSize;

    const CtrFastNestedLoopFn runNested = GetCtrFastNestedLoopRunner();
    uint32_t elem = arrayPtr;
    uint32_t rem = count;
    while (rem > 0U) {
        --rem;
        state->R[0] = elem;
        state->R[4] = rem;
        state->R[5] = elem;
        state->R[14] = resumeThumbPc;
        uint32_t flowKind = 0U;
        uint32_t flowPc = 0U;
        uint32_t flowDetail = 0U;
        if (runNested == nullptr || (ctorPc & 1U) != 0U ||
            !runNested(guest, context, state, ctorPc, resumeThumbPc,
                       &flowKind, &flowPc, &flowDetail)) {
            // Fall back to executing ctor via dispatcher/Thumb with exact frame on stack.
            return {Sm3dlWholeAotFlowKind::Branch, ctorPc, 0U};
        }
        const auto kind = static_cast<Sm3dlWholeAotFlowKind>(flowKind);
        if ((kind == Sm3dlWholeAotFlowKind::Returned ||
             kind == Sm3dlWholeAotFlowKind::Branch) &&
            flowPc == resumeThumbPc) {
            elem += elemSize;
            if (rem > 0U && context->BlocksRemaining == 0U) {
                state->R[5] = elem;
                return {Sm3dlWholeAotFlowKind::BlockLimit, (basePc + 0x18U) | 1U, 0U};
            }
            continue;
        }
        return {kind, flowPc, flowDetail};
    }
    state->R[0] = arrayPtr;
    state->R[4] = origR4;
    state->R[5] = origR5;
    state->R[6] = origR6;
    state->R[7] = origR7;
    state->R[13] = origSp;
    state->R[14] = origLr;
    return {Sm3dlWholeAotFlowKind::Returned, origLr, 0U};
}

__attribute__((used))
Sm3dlWholeAotFlow sm3dl_native_aeabi_vec_dtor_fast_c(
    a32::GuestState* guest,
    Sm3dlWholeAotContext* context,
    Sm3dlAotArchitecturalState* state) noexcept {
    if (guest == nullptr || context == nullptr || state == nullptr) {
        return {Sm3dlWholeAotFlowKind::Unsupported, 0U, 0U};
    }
    const uint32_t arrayPtr = state->R[0];
    const uint32_t dtorPc = state->R[1];
    const uint32_t elemSize = state->R[2];
    const uint32_t count = state->R[3];
    const uint32_t origLr = state->R[14];
    if (count == 0U) {
        state->R[0] = arrayPtr - 8U;
        if (context->BlocksRemaining != 0U) {
            --context->BlocksRemaining;
        }
        return {Sm3dlWholeAotFlowKind::Returned, origLr, 0U};
    }
    const CtrFastThumbTargets targets = GetCtrFastThumbTargets();
    const uint32_t basePc = targets.AeabiVecDtorPc;
    if (basePc == 0U) {
        return {Sm3dlWholeAotFlowKind::Unsupported, origLr, 0U};
    }
    const uint32_t origR4 = state->R[4];
    const uint32_t origR5 = state->R[5];
    const uint32_t origR6 = state->R[6];
    const uint32_t origR7 = state->R[7];
    const uint32_t origSp = state->R[13];
    // Push the exact 24-byte Thumb stack frame (`push {r3-r7, lr}`) so any
    // mid-dtor SVC, BlockLimit, or Thumb dtor seamlessly resumes at basePc + 0x18 | 1.
    const uint32_t newSp = origSp - 24U;
    const uint32_t frameWords[6] = {
        count, origR4, origR5, origR6, origR7, origLr,
    };
    NativeA32Memory& memory = context->Memory;
    if (!memory.WriteWordsFast(newSp, frameWords, 6U)) {
        for (uint32_t i = 0U; i < 6U; ++i) {
            if (!memory.WriteFast<uint32_t>(newSp + i * 4U, frameWords[i])) {
                return sm3dl_asm_memory_fault(context, basePc | 1U, newSp + i * 4U);
            }
        }
    }
    const uint32_t resumeThumbPc = (basePc + 0x18U) | 1U;
    state->R[13] = newSp;
    state->R[5] = arrayPtr;
    state->R[6] = dtorPc;
    state->R[7] = elemSize;

    const CtrFastNestedLoopFn runNested = GetCtrFastNestedLoopRunner();
    uint32_t elem = arrayPtr + elemSize * count;
    for (uint32_t i = 0U; i < count; ++i) {
        elem -= elemSize;
        state->R[0] = elem;
        state->R[4] = elem;
        state->R[14] = resumeThumbPc;
        uint32_t flowKind = 0U;
        uint32_t flowPc = 0U;
        uint32_t flowDetail = 0U;
        if (runNested == nullptr || (dtorPc & 1U) != 0U ||
            !runNested(guest, context, state, dtorPc, resumeThumbPc,
                       &flowKind, &flowPc, &flowDetail)) {
            return {Sm3dlWholeAotFlowKind::Branch, dtorPc, 0U};
        }
        const auto kind = static_cast<Sm3dlWholeAotFlowKind>(flowKind);
        if ((kind == Sm3dlWholeAotFlowKind::Returned ||
             kind == Sm3dlWholeAotFlowKind::Branch) &&
            flowPc == resumeThumbPc) {
            if (elem == arrayPtr) {
                break;
            }
            if (context->BlocksRemaining == 0U) {
                return {Sm3dlWholeAotFlowKind::BlockLimit, (basePc + 0x12U) | 1U, 0U};
            }
            continue;
        }
        return {kind, flowPc, flowDetail};
    }
    state->R[0] = arrayPtr - 8U;
    state->R[3] = count;
    state->R[4] = origR4;
    state->R[5] = origR5;
    state->R[6] = origR6;
    state->R[7] = origR7;
    state->R[13] = origSp;
    state->R[14] = origLr;
    return {Sm3dlWholeAotFlowKind::Returned, origLr, 0U};
}

static Sm3dlWholeAotFlow RunAeabiVecCtorFromFrame(
    a32::GuestState* guest,
    Sm3dlWholeAotContext* context,
    Sm3dlAotArchitecturalState* state,
    uint32_t basePc,
    bool advanceElemFirst) noexcept {
    const uint32_t resumeThumbPc = (basePc + 0x16U) | 1U;
    const uint32_t stepThumbPc = (basePc + 0x18U) | 1U;
    uint32_t rem = state->R[4];
    uint32_t elem = state->R[5];
    const uint32_t ctorPc = state->R[6];
    const uint32_t elemSize = state->R[7];
    if (advanceElemFirst) {
        elem += elemSize;
    }
    const CtrFastNestedLoopFn runNested = GetCtrFastNestedLoopRunner();
    while (rem > 0U) {
        if (context->BlocksRemaining == 0U) {
            state->R[4] = rem;
            state->R[5] = elem;
            return {Sm3dlWholeAotFlowKind::BlockLimit, stepThumbPc, 0U};
        }
        --rem;
        state->R[0] = elem;
        state->R[4] = rem;
        state->R[5] = elem;
        state->R[14] = resumeThumbPc;
        uint32_t flowKind = 0U;
        uint32_t flowPc = 0U;
        uint32_t flowDetail = 0U;
        if (runNested == nullptr || (ctorPc & 1U) != 0U ||
            !runNested(guest, context, state, ctorPc, resumeThumbPc,
                       &flowKind, &flowPc, &flowDetail)) {
            return {Sm3dlWholeAotFlowKind::Branch, ctorPc, 0U};
        }
        const auto kind = static_cast<Sm3dlWholeAotFlowKind>(flowKind);
        if ((kind == Sm3dlWholeAotFlowKind::Returned ||
             kind == Sm3dlWholeAotFlowKind::Branch) &&
            flowPc == resumeThumbPc) {
            elem += elemSize;
            continue;
        }
        return {kind, flowPc, flowDetail};
    }
    // Loop complete: pop the 40-byte Thumb frame (`ldr r0,[sp,#4]; add sp,#20; pop {r4-r7,pc}`).
    const uint32_t sp = state->R[13];
    uint32_t frameWords[10]{};
    NativeA32Memory& memory = context->Memory;
    if (!memory.ReadWordsFast(sp, frameWords, 10U)) {
        for (uint32_t i = 0U; i < 10U; ++i) {
            if (!memory.ReadFast<uint32_t>(sp + i * 4U, &frameWords[i])) {
                return sm3dl_asm_memory_fault(context, resumeThumbPc, sp + i * 4U);
            }
        }
    }
    state->R[0] = frameWords[1];
    state->R[4] = frameWords[5];
    state->R[5] = frameWords[6];
    state->R[6] = frameWords[7];
    state->R[7] = frameWords[8];
    state->R[13] = sp + 40U;
    state->R[14] = frameWords[9];
    return {Sm3dlWholeAotFlowKind::Returned, frameWords[9], 0U};
}

__attribute__((used))
Sm3dlWholeAotFlow sm3dl_native_aeabi_vec_ctor_resume_fast_c(
    a32::GuestState* guest,
    Sm3dlWholeAotContext* context,
    Sm3dlAotArchitecturalState* state) noexcept {
    if (guest == nullptr || context == nullptr || state == nullptr) {
        return {Sm3dlWholeAotFlowKind::Unsupported, 0U, 0U};
    }
    const uint32_t basePc = GetCtrFastThumbTargets().AeabiVecCtorNoCookieNoDtorPc;
    if (basePc == 0U) {
        return {Sm3dlWholeAotFlowKind::Unsupported, state->R[14], 0U};
    }
    return RunAeabiVecCtorFromFrame(guest, context, state, basePc, true);
}

__attribute__((used))
Sm3dlWholeAotFlow sm3dl_native_aeabi_vec_ctor_resume_step_fast_c(
    a32::GuestState* guest,
    Sm3dlWholeAotContext* context,
    Sm3dlAotArchitecturalState* state) noexcept {
    if (guest == nullptr || context == nullptr || state == nullptr) {
        return {Sm3dlWholeAotFlowKind::Unsupported, 0U, 0U};
    }
    const uint32_t basePc = GetCtrFastThumbTargets().AeabiVecCtorNoCookieNoDtorPc;
    if (basePc == 0U) {
        return {Sm3dlWholeAotFlowKind::Unsupported, state->R[14], 0U};
    }
    return RunAeabiVecCtorFromFrame(guest, context, state, basePc, false);
}

static Sm3dlWholeAotFlow RunAeabiVecDtorFromFrame(
    a32::GuestState* guest,
    Sm3dlWholeAotContext* context,
    Sm3dlAotArchitecturalState* state,
    uint32_t basePc,
    bool checkDoneFirst) noexcept {
    const uint32_t resumeThumbPc = (basePc + 0x18U) | 1U;
    const uint32_t stepThumbPc = (basePc + 0x12U) | 1U;
    uint32_t elem = state->R[4];
    const uint32_t arrayPtr = state->R[5];
    const uint32_t dtorPc = state->R[6];
    const uint32_t elemSize = state->R[7];
    const CtrFastNestedLoopFn runNested = GetCtrFastNestedLoopRunner();
    bool checkDone = checkDoneFirst;
    for (;;) {
        if (checkDone && elem == arrayPtr) {
            break;
        }
        checkDone = true;
        if (context->BlocksRemaining == 0U) {
            state->R[4] = elem;
            return {Sm3dlWholeAotFlowKind::BlockLimit, stepThumbPc, 0U};
        }
        elem -= elemSize;
        state->R[0] = elem;
        state->R[4] = elem;
        state->R[14] = resumeThumbPc;
        uint32_t flowKind = 0U;
        uint32_t flowPc = 0U;
        uint32_t flowDetail = 0U;
        if (runNested == nullptr || (dtorPc & 1U) != 0U ||
            !runNested(guest, context, state, dtorPc, resumeThumbPc,
                       &flowKind, &flowPc, &flowDetail)) {
            return {Sm3dlWholeAotFlowKind::Branch, dtorPc, 0U};
        }
        const auto kind = static_cast<Sm3dlWholeAotFlowKind>(flowKind);
        if ((kind == Sm3dlWholeAotFlowKind::Returned ||
             kind == Sm3dlWholeAotFlowKind::Branch) &&
            flowPc == resumeThumbPc) {
            continue;
        }
        return {kind, flowPc, flowDetail};
    }
    const uint32_t sp = state->R[13];
    uint32_t frameWords[6]{};
    NativeA32Memory& memory = context->Memory;
    if (!memory.ReadWordsFast(sp, frameWords, 6U)) {
        for (uint32_t i = 0U; i < 6U; ++i) {
            if (!memory.ReadFast<uint32_t>(sp + i * 4U, &frameWords[i])) {
                return sm3dl_asm_memory_fault(context, resumeThumbPc, sp + i * 4U);
            }
        }
    }
    state->R[0] = arrayPtr - 8U;
    state->R[3] = frameWords[0];
    state->R[4] = frameWords[1];
    state->R[5] = frameWords[2];
    state->R[6] = frameWords[3];
    state->R[7] = frameWords[4];
    state->R[13] = sp + 24U;
    state->R[14] = frameWords[5];
    return {Sm3dlWholeAotFlowKind::Returned, frameWords[5], 0U};
}

__attribute__((used))
Sm3dlWholeAotFlow sm3dl_native_aeabi_vec_dtor_resume_fast_c(
    a32::GuestState* guest,
    Sm3dlWholeAotContext* context,
    Sm3dlAotArchitecturalState* state) noexcept {
    if (guest == nullptr || context == nullptr || state == nullptr) {
        return {Sm3dlWholeAotFlowKind::Unsupported, 0U, 0U};
    }
    const uint32_t basePc = GetCtrFastThumbTargets().AeabiVecDtorPc;
    if (basePc == 0U) {
        return {Sm3dlWholeAotFlowKind::Unsupported, state->R[14], 0U};
    }
    return RunAeabiVecDtorFromFrame(guest, context, state, basePc, true);
}

__attribute__((used))
Sm3dlWholeAotFlow sm3dl_native_aeabi_vec_dtor_resume_step_fast_c(
    a32::GuestState* guest,
    Sm3dlWholeAotContext* context,
    Sm3dlAotArchitecturalState* state) noexcept {
    if (guest == nullptr || context == nullptr || state == nullptr) {
        return {Sm3dlWholeAotFlowKind::Unsupported, 0U, 0U};
    }
    const uint32_t basePc = GetCtrFastThumbTargets().AeabiVecDtorPc;
    if (basePc == 0U) {
        return {Sm3dlWholeAotFlowKind::Unsupported, state->R[14], 0U};
    }
    return RunAeabiVecDtorFromFrame(guest, context, state, basePc, false);
}

__attribute__((used))
Sm3dlWholeAotFlow sm3dl_native_vec3_div_scalar_fast_c(
    a32::GuestState* guest,
    Sm3dlWholeAotContext* context,
    Sm3dlAotArchitecturalState* state) noexcept {
    if (guest == nullptr || context == nullptr || state == nullptr) {
        return {Sm3dlWholeAotFlowKind::Unsupported, 0U, 0U};
    }
    uint32_t faultAddress = 0U;
    if (!ExecuteCtrFastVec3DivScalar(context->Memory, state->R[0], state->R[1],
                                     guest->vfp[0], faultAddress)) {
        return sm3dl_asm_memory_fault(context, state->R[14], faultAddress);
    }
    return {Sm3dlWholeAotFlowKind::Returned, state->R[14], 0U};
}

__attribute__((used))
Sm3dlWholeAotFlow sm3dl_native_vec3_mul_add_fast_c(
    a32::GuestState* guest,
    Sm3dlWholeAotContext* context,
    Sm3dlAotArchitecturalState* state) noexcept {
    if (guest == nullptr || context == nullptr || state == nullptr) {
        return {Sm3dlWholeAotFlowKind::Unsupported, 0U, 0U};
    }
    uint32_t faultAddress = 0U;
    if (!ExecuteCtrFastVec3MulAdd(context->Memory, state->R[0], state->R[1],
                                  state->R[2], guest->vfp[0], faultAddress)) {
        return sm3dl_asm_memory_fault(context, state->R[14], faultAddress);
    }
    return {Sm3dlWholeAotFlowKind::Returned, state->R[14], 0U};
}

__attribute__((used))
Sm3dlWholeAotFlow sm3dl_native_vec3_cross_fast_c(
    Sm3dlWholeAotContext* context,
    Sm3dlAotArchitecturalState* state) noexcept {
    if (context == nullptr || state == nullptr) {
        return {Sm3dlWholeAotFlowKind::Unsupported, 0U, 0U};
    }
    uint32_t faultAddress = 0U;
    if (!ExecuteCtrFastVec3Cross(context->Memory, state->R[0], state->R[1],
                                 state->R[2], faultAddress)) {
        return sm3dl_asm_memory_fault(context, state->R[14], faultAddress);
    }
    return {Sm3dlWholeAotFlowKind::Returned, state->R[14], 0U};
}

__attribute__((used))
Sm3dlWholeAotFlow sm3dl_native_mtx34_copy_fast_c(
    Sm3dlWholeAotContext* context,
    Sm3dlAotArchitecturalState* state) noexcept {
    if (context == nullptr || state == nullptr) {
        return {Sm3dlWholeAotFlowKind::Unsupported, 0U, 0U};
    }
    uint32_t faultAddress = 0U;
    if (!ExecuteCtrFastMtx34Copy(context->Memory, state->R[0], state->R[1],
                                 faultAddress)) {
        return sm3dl_asm_memory_fault(context, state->R[14], faultAddress);
    }
    return {Sm3dlWholeAotFlowKind::Returned, state->R[14], 0U};
}

__attribute__((used))
Sm3dlWholeAotFlow sm3dl_native_thumb_ptr_null_or_zero_fast_c(
    Sm3dlWholeAotContext* context,
    Sm3dlAotArchitecturalState* state) noexcept {
    if (context == nullptr || state == nullptr) {
        return {Sm3dlWholeAotFlowKind::Unsupported, 0U, 0U};
    }
    const uint32_t ptr = state->R[0];
    if (ptr == 0U) {
        state->R[0] = 1U;
        return {Sm3dlWholeAotFlowKind::Returned, state->R[14], 0U};
    }
    uint32_t val = 0U;
    if (!context->Memory.ReadFast<uint32_t>(ptr, &val)) {
        return sm3dl_asm_memory_fault(context, state->R[14], ptr);
    }
    state->R[0] = (val == 0U) ? 1U : 0U;
    return {Sm3dlWholeAotFlowKind::Returned, state->R[14], 0U};
}

__attribute__((used))
Sm3dlWholeAotFlow sm3dl_native_thumb_memcmp_fast_c(
    Sm3dlWholeAotContext* context,
    Sm3dlAotArchitecturalState* state) noexcept {
    if (context == nullptr || state == nullptr) {
        return {Sm3dlWholeAotFlowKind::Unsupported, 0U, 0U};
    }
    int32_t cmp = 0;
    uint32_t faultAddress = 0U;
    if (!ExecuteCtrFastMemcmp(context->Memory, state->R[0], state->R[1],
                              state->R[2], cmp, faultAddress)) {
        return sm3dl_asm_memory_fault(context, state->R[14], faultAddress);
    }
    state->R[0] = static_cast<uint32_t>(cmp);
    return {Sm3dlWholeAotFlowKind::Returned, state->R[14], 0U};
}

__attribute__((used))
Sm3dlWholeAotFlow sm3dl_native_thumb_wcslen_fast_c(
    Sm3dlWholeAotContext* context,
    Sm3dlAotArchitecturalState* state) noexcept {
    if (context == nullptr || state == nullptr) {
        return {Sm3dlWholeAotFlowKind::Unsupported, 0U, 0U};
    }
    uint32_t len = 0U;
    uint32_t faultAddress = 0U;
    if (!ExecuteCtrFastWcslen(context->Memory, state->R[0], len, faultAddress)) {
        return sm3dl_asm_memory_fault(context, state->R[14], faultAddress);
    }
    state->R[0] = len;
    return {Sm3dlWholeAotFlowKind::Returned, state->R[14], 0U};
}

__attribute__((used))
Sm3dlWholeAotFlow sm3dl_native_thumb_wcsncmp_fast_c(
    Sm3dlWholeAotContext* context,
    Sm3dlAotArchitecturalState* state) noexcept {
    if (context == nullptr || state == nullptr) {
        return {Sm3dlWholeAotFlowKind::Unsupported, 0U, 0U};
    }
    int32_t cmp = 0;
    uint32_t faultAddress = 0U;
    if (!ExecuteCtrFastWcsncmp(context->Memory, state->R[0], state->R[1],
                               state->R[2], cmp, faultAddress)) {
        return sm3dl_asm_memory_fault(context, state->R[14], faultAddress);
    }
    state->R[0] = static_cast<uint32_t>(cmp);
    return {Sm3dlWholeAotFlowKind::Returned, state->R[14], 0U};
}

__attribute__((used))
Sm3dlWholeAotFlow sm3dl_native_thumb_vsnprintf_fast_c(
    Sm3dlWholeAotContext* context,
    Sm3dlAotArchitecturalState* state) noexcept {
    if (context == nullptr || state == nullptr) {
        return {Sm3dlWholeAotFlowKind::Unsupported, 0U, 0U};
    }
    uint32_t written = 0U;
    if (ExecuteCtrFastVsnprintf(context->Memory, state->R[0], state->R[1],
                                state->R[2], state->R[3], written)) {
        state->R[0] = written;
        return {Sm3dlWholeAotFlowKind::Returned, state->R[14], 0U};
    }
    const uint32_t basePc = GetCtrFastThumbTargets().ThumbVsnprintfPc;
    if (basePc != 0U) {
        return {Sm3dlWholeAotFlowKind::BlockLimit, basePc | 1U, 0U};
    }
    return {Sm3dlWholeAotFlowKind::Unsupported, state->R[14], 0U};
}

__attribute__((used))
Sm3dlWholeAotFlow sm3dl_native_thumb_vswprintf_fast_c(
    Sm3dlWholeAotContext* context,
    Sm3dlAotArchitecturalState* state) noexcept {
    if (context == nullptr || state == nullptr) {
        return {Sm3dlWholeAotFlowKind::Unsupported, 0U, 0U};
    }
    uint32_t written = 0U;
    if (ExecuteCtrFastVswprintf(context->Memory, state->R[0], state->R[1],
                                state->R[2], state->R[3], written)) {
        state->R[0] = written;
        return {Sm3dlWholeAotFlowKind::Returned, state->R[14], 0U};
    }
    const uint32_t basePc = GetCtrFastThumbTargets().ThumbVswprintfPc;
    if (basePc != 0U) {
        return {Sm3dlWholeAotFlowKind::BlockLimit, basePc | 1U, 0U};
    }
    return {Sm3dlWholeAotFlowKind::Unsupported, state->R[14], 0U};
}

__attribute__((used))
Sm3dlWholeAotFlow sm3dl_native_thumb_mbrlen_fast_c(
    Sm3dlWholeAotContext* context,
    Sm3dlAotArchitecturalState* state) noexcept {
    if (context == nullptr || state == nullptr) {
        return {Sm3dlWholeAotFlowKind::Unsupported, 0U, 0U};
    }
    const CtrFastThumbTargets targets = GetCtrFastThumbTargets();
    uint32_t res = 0U;
    if (ExecuteCtrFastMbrtowc(context->Memory, targets.ThumbLcCtypePtrAddr,
                              0U, state->R[0], state->R[1], state->R[2], res)) {
        state->R[0] = res;
        return {Sm3dlWholeAotFlowKind::Returned, state->R[14], 0U};
    }
    if (targets.ThumbMbrlenPc != 0U) {
        return {Sm3dlWholeAotFlowKind::BlockLimit, targets.ThumbMbrlenPc | 1U, 0U};
    }
    return {Sm3dlWholeAotFlowKind::Unsupported, state->R[14], 0U};
}

__attribute__((used))
Sm3dlWholeAotFlow sm3dl_native_thumb_mbrtowc_fast_c(
    Sm3dlWholeAotContext* context,
    Sm3dlAotArchitecturalState* state) noexcept {
    if (context == nullptr || state == nullptr) {
        return {Sm3dlWholeAotFlowKind::Unsupported, 0U, 0U};
    }
    const CtrFastThumbTargets targets = GetCtrFastThumbTargets();
    uint32_t res = 0U;
    if (ExecuteCtrFastMbrtowc(context->Memory, targets.ThumbLcCtypePtrAddr,
                              state->R[0], state->R[1], state->R[2], state->R[3], res)) {
        state->R[0] = res;
        return {Sm3dlWholeAotFlowKind::Returned, state->R[14], 0U};
    }
    if (targets.ThumbMbrtowcPc != 0U) {
        return {Sm3dlWholeAotFlowKind::BlockLimit, targets.ThumbMbrtowcPc | 1U, 0U};
    }
    return {Sm3dlWholeAotFlowKind::Unsupported, state->R[14], 0U};
}

__attribute__((used, visibility("hidden"))) uint32_t gSm3dlFastAtanIdxTableAddr = 0U;
__attribute__((used, visibility("hidden"))) uint32_t gSm3dlFastSinCosTableAddr = 0U;

__attribute__((used))
Sm3dlWholeAotFlow sm3dl_native_mtx33_copy_fast_c(
    Sm3dlWholeAotContext* context,
    Sm3dlAotArchitecturalState* state) noexcept {
    if (context == nullptr || state == nullptr) {
        return {Sm3dlWholeAotFlowKind::Unsupported, 0U, 0U};
    }
    uint32_t faultAddress = 0U;
    if (!ExecuteCtrFastMtx33Copy(context->Memory, state->R[0], state->R[1],
                                 faultAddress)) {
        return sm3dl_asm_memory_fault(context, state->R[14], faultAddress);
    }
    return {Sm3dlWholeAotFlowKind::Returned, state->R[14], 0U};
}

__attribute__((used))
Sm3dlWholeAotFlow sm3dl_native_mtx34_from_m33_v3_fast_c(
    Sm3dlWholeAotContext* context,
    Sm3dlAotArchitecturalState* state) noexcept {
    if (context == nullptr || state == nullptr) {
        return {Sm3dlWholeAotFlowKind::Unsupported, 0U, 0U};
    }
    uint32_t faultAddress = 0U;
    if (!ExecuteCtrFastMtx34FromMtx33Vec3(context->Memory, state->R[0],
                                          state->R[1], state->R[2],
                                          faultAddress)) {
        return sm3dl_asm_memory_fault(context, state->R[14], faultAddress);
    }
    return {Sm3dlWholeAotFlowKind::Returned, state->R[14], 0U};
}

__attribute__((used))
Sm3dlWholeAotFlow sm3dl_native_mtx33_mult_fast_c(
    Sm3dlWholeAotContext* context,
    Sm3dlAotArchitecturalState* state) noexcept {
    if (context == nullptr || state == nullptr) {
        return {Sm3dlWholeAotFlowKind::Unsupported, 0U, 0U};
    }
    uint32_t faultAddress = 0U;
    if (!ExecuteCtrFastMtx33Mult(context->Memory, state->R[0], state->R[1],
                                 state->R[2], faultAddress)) {
        return sm3dl_asm_memory_fault(context, state->R[14], faultAddress);
    }
    return {Sm3dlWholeAotFlowKind::Returned, state->R[14], 0U};
}

__attribute__((used))
Sm3dlWholeAotFlow sm3dl_native_list_node_insert_front_fast_c(
    Sm3dlWholeAotContext* context,
    Sm3dlAotArchitecturalState* state) noexcept {
    if (context == nullptr || state == nullptr) {
        return {Sm3dlWholeAotFlowKind::Unsupported, 0U, 0U};
    }
    uint32_t faultAddress = 0U;
    if (!ExecuteCtrFastListNodeInsertFront(context->Memory, state->R[0],
                                           state->R[1], faultAddress)) {
        return sm3dl_asm_memory_fault(context, state->R[14], faultAddress);
    }
    return {Sm3dlWholeAotFlowKind::Returned, state->R[14], 0U};
}

__attribute__((used))
Sm3dlWholeAotFlow sm3dl_native_list_node_erase_fast_c(
    Sm3dlWholeAotContext* context,
    Sm3dlAotArchitecturalState* state) noexcept {
    if (context == nullptr || state == nullptr) {
        return {Sm3dlWholeAotFlowKind::Unsupported, 0U, 0U};
    }
    uint32_t faultAddress = 0U;
    if (!ExecuteCtrFastListNodeErase(context->Memory, state->R[0],
                                     faultAddress)) {
        return sm3dl_asm_memory_fault(context, state->R[14], faultAddress);
    }
    return {Sm3dlWholeAotFlowKind::Returned, state->R[14], 0U};
}

__attribute__((used))
Sm3dlWholeAotFlow sm3dl_native_ptr_array_set_buffer_fast_c(
    Sm3dlWholeAotContext* context,
    Sm3dlAotArchitecturalState* state) noexcept {
    if (context == nullptr || state == nullptr) {
        return {Sm3dlWholeAotFlowKind::Unsupported, 0U, 0U};
    }
    uint32_t faultAddress = 0U;
    if (!ExecuteCtrFastPtrArraySetBuffer(context->Memory, state->R[0],
                                         state->R[1], state->R[2],
                                         faultAddress)) {
        return sm3dl_asm_memory_fault(context, state->R[14], faultAddress);
    }
    return {Sm3dlWholeAotFlowKind::Returned, state->R[14], 0U};
}

__attribute__((used))
Sm3dlWholeAotFlow sm3dl_native_atan_idx_core_fast_c(
    a32::GuestState* guest,
    Sm3dlWholeAotContext* context,
    Sm3dlAotArchitecturalState* state) noexcept {
    if (guest == nullptr || context == nullptr || state == nullptr ||
        gSm3dlFastAtanIdxTableAddr == 0U) {
        return {Sm3dlWholeAotFlowKind::Unsupported, 0U, 0U};
    }
    uint32_t angle = 0U;
    uint32_t faultAddress = 0U;
    if (!ExecuteCtrFastAtanIdxCore(context->Memory, gSm3dlFastAtanIdxTableAddr,
                                   guest->vfp[0], angle, faultAddress)) {
        return sm3dl_asm_memory_fault(context, state->R[14], faultAddress);
    }
    state->R[0] = angle;
    return {Sm3dlWholeAotFlowKind::Returned, state->R[14], 0U};
}

__attribute__((used))
Sm3dlWholeAotFlow sm3dl_native_sincos_idx_fast_c(
    Sm3dlWholeAotContext* context,
    Sm3dlAotArchitecturalState* state) noexcept {
    if (context == nullptr || state == nullptr ||
        gSm3dlFastSinCosTableAddr == 0U) {
        return {Sm3dlWholeAotFlowKind::Unsupported, 0U, 0U};
    }
    uint32_t faultAddress = 0U;
    if (!ExecuteCtrFastSinCosIdx(context->Memory, gSm3dlFastSinCosTableAddr,
                                 state->R[0], state->R[1], state->R[2],
                                 faultAddress)) {
        return sm3dl_asm_memory_fault(context, state->R[14], faultAddress);
    }
    return {Sm3dlWholeAotFlowKind::Returned, state->R[14], 0U};
}

__attribute__((used))
Sm3dlWholeAotFlow sm3dl_native_nw_eflk_find_fast_c(
    Sm3dlWholeAotContext* context,
    Sm3dlAotArchitecturalState* state) noexcept {
    if (context == nullptr || state == nullptr) {
        return {Sm3dlWholeAotFlowKind::Unsupported, 0U, 0U};
    }
    uint32_t result = 0U;
    uint32_t faultAddress = 0U;
    if (!ExecuteCtrFastNwEflkFind(context->Memory, state->R[0], state->R[1],
                                  result, faultAddress)) {
        return sm3dl_asm_memory_fault(context, state->R[14], faultAddress);
    }
    state->R[0] = result;
    return {Sm3dlWholeAotFlowKind::Returned, state->R[14], 0U};
}

__attribute__((used))
Sm3dlWholeAotFlow sm3dl_native_nw_slnk_find_fast_c(
    Sm3dlWholeAotContext* context,
    Sm3dlAotArchitecturalState* state) noexcept {
    if (context == nullptr || state == nullptr) {
        return {Sm3dlWholeAotFlowKind::Unsupported, 0U, 0U};
    }
    uint32_t result = 0U;
    uint32_t faultAddress = 0U;
    if (!ExecuteCtrFastNwSlnkFind(context->Memory, state->R[0], state->R[1],
                                  result, faultAddress)) {
        return sm3dl_asm_memory_fault(context, state->R[14], faultAddress);
    }
    state->R[0] = result;
    return {Sm3dlWholeAotFlowKind::Returned, state->R[14], 0U};
}

__attribute__((used))
Sm3dlWholeAotFlow sm3dl_native_res_table_find_fast_c(
    Sm3dlWholeAotContext* context,
    Sm3dlAotArchitecturalState* state) noexcept {
    if (context == nullptr || state == nullptr) {
        return {Sm3dlWholeAotFlowKind::Unsupported, 0U, 0U};
    }
    uint32_t result = 0xFFFFFFFFU;
    uint32_t faultAddress = 0U;
    if (!ExecuteCtrFastResTableFind(context->Memory, state->R[0], state->R[1],
                                    state->R[2], result, faultAddress)) {
        return sm3dl_asm_memory_fault(context, state->R[14], faultAddress);
    }
    state->R[0] = result;
    return {Sm3dlWholeAotFlowKind::Returned, state->R[14], 0U};
}

__attribute__((used))
Sm3dlWholeAotFlow sm3dl_native_nw_strpair_neg1_fast_c(
    Sm3dlWholeAotContext* context,
    Sm3dlAotArchitecturalState* state) noexcept {
    if (context == nullptr || state == nullptr) {
        return {Sm3dlWholeAotFlowKind::Unsupported, 0U, 0U};
    }
    uint32_t result = 0xFFFFFFFFU;
    uint32_t faultAddress = 0U;
    if (!ExecuteCtrFastNwStrPairFind(context->Memory, state->R[0], state->R[1],
                                     0xFFFFFFFFU, result, faultAddress)) {
        return sm3dl_asm_memory_fault(context, state->R[14], faultAddress);
    }
    state->R[0] = result;
    return {Sm3dlWholeAotFlowKind::Returned, state->R[14], 0U};
}

__attribute__((used))
Sm3dlWholeAotFlow sm3dl_native_nw_strpair_u16max_fast_c(
    Sm3dlWholeAotContext* context,
    Sm3dlAotArchitecturalState* state) noexcept {
    if (context == nullptr || state == nullptr) {
        return {Sm3dlWholeAotFlowKind::Unsupported, 0U, 0U};
    }
    uint32_t result = 0x0000FFFFU;
    uint32_t faultAddress = 0U;
    if (!ExecuteCtrFastNwStrPairFind(context->Memory, state->R[0], state->R[1],
                                     0x0000FFFFU, result, faultAddress)) {
        return sm3dl_asm_memory_fault(context, state->R[14], faultAddress);
    }
    state->R[0] = result;
    return {Sm3dlWholeAotFlowKind::Returned, state->R[14], 0U};
}

namespace {
uint32_t gSm3dlFastSeadSlotArrayDefaultSlotOff = 0U;
uint32_t gSm3dlFastNwBchVramFlagAddr = 0U;
uint32_t gSm3dlFastKclCollisionInitPc = 0U;
uint32_t gSm3dlFastKclCollisionInitNewPc = 0U;
uint32_t gSm3dlFastKclCollisionInitGlobAddr = 0U;
} // namespace

__attribute__((used))
Sm3dlWholeAotFlow sm3dl_native_sead_slot_array_find_fast_c(
    Sm3dlWholeAotContext* context,
    Sm3dlAotArchitecturalState* state) noexcept {
    if (context == nullptr || state == nullptr) {
        return {Sm3dlWholeAotFlowKind::Unsupported, 0U, 0U};
    }
    uint32_t result = 0U;
    uint32_t faultAddress = 0U;
    if (!ExecuteCtrFastSeadSlotArrayFind(
            context->Memory, state->R[0], state->R[1],
            static_cast<int32_t>(state->R[2]),
            gSm3dlFastSeadSlotArrayDefaultSlotOff, result, faultAddress)) {
        return sm3dl_asm_memory_fault(context, state->R[14], faultAddress);
    }
    state->R[0] = result;
    return {Sm3dlWholeAotFlowKind::Returned, state->R[14], 0U};
}

__attribute__((used))
Sm3dlWholeAotFlow sm3dl_native_nw_bch_relocate_fast_c(
    Sm3dlWholeAotContext* context,
    Sm3dlAotArchitecturalState* state) noexcept {
    if (context == nullptr || state == nullptr) {
        return {Sm3dlWholeAotFlowKind::Unsupported, 0U, 0U};
    }
    uint32_t faultAddress = 0U;
    if (!ExecuteCtrFastNwBchRelocate(
            context->Memory, state->R[0], state->R[2], state->R[3],
            state->R[13], gSm3dlFastNwBchVramFlagAddr, faultAddress)) {
        return sm3dl_asm_memory_fault(context, state->R[14], faultAddress);
    }
    // ARM AAPCS struct-return convention leaves R0 pointing to outResultAddr.
    return {Sm3dlWholeAotFlowKind::Returned, state->R[14], 0U};
}

__attribute__((used))
Sm3dlWholeAotFlow sm3dl_native_kcl_collision_init_fast_c(
    a32::GuestState* guest,
    Sm3dlWholeAotContext* context,
    Sm3dlAotArchitecturalState* state) noexcept {
    if (guest == nullptr || context == nullptr || state == nullptr ||
        gSm3dlFastKclCollisionInitPc == 0U || gSm3dlFastKclCollisionInitNewPc == 0U ||
        gSm3dlFastKclCollisionInitGlobAddr == 0U) {
        return {Sm3dlWholeAotFlowKind::Unsupported, 0U, 0U};
    }
    const uint32_t thisPtr = state->R[0];
    const uint32_t kclData = state->R[1];
    const uint32_t heapPtr = state->R[3];
    const uint32_t origR4 = state->R[4];
    const uint32_t origR5 = state->R[5];
    const uint32_t origR6 = state->R[6];
    const uint32_t origR7 = state->R[7];
    const uint32_t origR8 = state->R[8];
    const uint32_t origR9 = state->R[9];
    const uint32_t origR10 = state->R[10];
    const uint32_t origSp = state->R[13];
    const uint32_t origLr = state->R[14];
    const uint32_t origVfp[4] = {
        guest->vfp[16], guest->vfp[17], guest->vfp[18], guest->vfp[19],
    };

    NativeA32Memory& memory = context->Memory;
    uint32_t faultAddress = 0U;
    uint32_t hdrWords[4]{};
    if (!memory.WriteFast<uint32_t>(thisPtr + 180U, kclData, &faultAddress)) {
        return sm3dl_asm_memory_fault(context, gSm3dlFastKclCollisionInitPc, faultAddress);
    }
    for (uint32_t k = 0U; k < 4U; ++k) {
        if (!memory.ReadFast<uint32_t>(kclData + k * 4U, &hdrWords[k], &faultAddress) ||
            !memory.WriteFast<uint32_t>(thisPtr + 184U + k * 4U, hdrWords[k], &faultAddress)) {
            return sm3dl_asm_memory_fault(context, gSm3dlFastKclCollisionInitPc, faultAddress);
        }
    }
    for (uint32_t k = 0U; k < 4U; ++k) {
        if (!memory.WriteFast<uint32_t>(kclData + k * 4U, hdrWords[k] + kclData, &faultAddress)) {
            return sm3dl_asm_memory_fault(context, gSm3dlFastKclCollisionInitPc, faultAddress);
        }
    }
    const uint32_t triBytes = (hdrWords[3] + kclData) - (hdrWords[2] + kclData);
    const int32_t triCount = static_cast<int32_t>(triBytes >> 4U);
    if (triCount > 0) {
        // Push the exact 48-byte ARM32 prologue frame (`push {r4-r10, lr}; vpush {d8, d9}`)
        // so any mid-allocation BlockLimit or SVC resumes transparently at +0x8C.
        const uint32_t newSp = origSp - 48U;
        const uint32_t frameWords[12] = {
            origVfp[0], origVfp[1], origVfp[2], origVfp[3],
            origR4, origR5, origR6, origR7, origR8, origR9, origR10, origLr,
        };
        if (!memory.WriteWordsFast(newSp, frameWords, 12U)) {
            for (uint32_t k = 0U; k < 12U; ++k) {
                if (!memory.WriteFast<uint32_t>(newSp + k * 4U, frameWords[k], &faultAddress)) {
                    return sm3dl_asm_memory_fault(context, gSm3dlFastKclCollisionInitPc, faultAddress);
                }
            }
        }
        const uint32_t resumePc = gSm3dlFastKclCollisionInitPc + 0x8CU;
        state->R[0] = static_cast<uint32_t>(triCount) << 3U;
        state->R[1] = heapPtr;
        state->R[2] = 4U;
        state->R[4] = thisPtr;
        state->R[5] = kclData;
        state->R[6] = static_cast<uint32_t>(triCount);
        state->R[13] = newSp;
        state->R[14] = resumePc;

        const CtrFastNestedLoopFn runNested = GetCtrFastNestedLoopRunner();
        uint32_t flowKind = 0U;
        uint32_t flowPc = 0U;
        uint32_t flowDetail = 0U;
        if (runNested == nullptr ||
            !runNested(guest, context, state, gSm3dlFastKclCollisionInitNewPc, resumePc,
                       &flowKind, &flowPc, &flowDetail)) {
            return {Sm3dlWholeAotFlowKind::Branch, gSm3dlFastKclCollisionInitNewPc, 0U};
        }
        const auto kind = static_cast<Sm3dlWholeAotFlowKind>(flowKind);
        if (!((kind == Sm3dlWholeAotFlowKind::Returned ||
               kind == Sm3dlWholeAotFlowKind::Branch) &&
              flowPc == resumePc)) {
            return {kind, flowPc, flowDetail};
        }
        const uint32_t allocPtr = state->R[0];
        if (allocPtr != 0U) {
            if (!memory.FillGuestBytes(allocPtr, static_cast<uint32_t>(triCount) << 3U, 0U, &faultAddress) ||
                !memory.WriteFast<uint32_t>(thisPtr + 204U, allocPtr, &faultAddress) ||
                !memory.WriteFast<uint32_t>(thisPtr + 200U, static_cast<uint32_t>(triCount), &faultAddress)) {
                return sm3dl_asm_memory_fault(context, resumePc, faultAddress);
            }
        }
    }

    if (!ExecuteCtrFastKclCollisionFinish(
            memory, thisPtr, kclData, gSm3dlFastKclCollisionInitGlobAddr, faultAddress)) {
        return sm3dl_asm_memory_fault(context, gSm3dlFastKclCollisionInitPc, faultAddress);
    }
    state->R[0] = gSm3dlFastKclCollisionInitGlobAddr;
    state->R[4] = origR4;
    state->R[5] = origR5;
    state->R[6] = origR6;
    state->R[7] = origR7;
    state->R[8] = origR8;
    state->R[9] = origR9;
    state->R[10] = origR10;
    state->R[13] = origSp;
    state->R[14] = origLr;
    guest->vfp[16] = origVfp[0];
    guest->vfp[17] = origVfp[1];
    guest->vfp[18] = origVfp[2];
    guest->vfp[19] = origVfp[3];
    if (context->BlocksRemaining != 0U) {
        --context->BlocksRemaining;
    }
    return {Sm3dlWholeAotFlowKind::Returned, origLr, 0U};
}

} // extern "C"

namespace Sm3dlNativeGame {

void SetCtrFastMathTables(const CtrFastMathTables& tables) noexcept {
    gSm3dlFastAtanIdxTableAddr = tables.AtanIdxTableAddr;
    gSm3dlFastSinCosTableAddr = tables.SinCosTableAddr;
}

CtrFastMathTables GetCtrFastMathTables() noexcept {
    return {gSm3dlFastAtanIdxTableAddr, gSm3dlFastSinCosTableAddr};
}

void SetCtrFastRuntimeExtraConfig(const CtrFastRuntimeExtraConfig& config) noexcept {
    gSm3dlFastSeadSlotArrayDefaultSlotOff = config.SeadSlotArrayDefaultSlotOff;
    gSm3dlFastNwBchVramFlagAddr = config.NwBchVramFlagAddr;
    gSm3dlFastKclCollisionInitPc = config.KclCollisionInitPc;
    gSm3dlFastKclCollisionInitNewPc = config.KclCollisionInitNewPc;
    gSm3dlFastKclCollisionInitGlobAddr = config.KclCollisionInitGlobAddr;
}

CtrFastRuntimeExtraConfig GetCtrFastRuntimeExtraConfig() noexcept {
    return {
        gSm3dlFastSeadSlotArrayDefaultSlotOff,
        gSm3dlFastNwBchVramFlagAddr,
        gSm3dlFastKclCollisionInitPc,
        gSm3dlFastKclCollisionInitNewPc,
        gSm3dlFastKclCollisionInitGlobAddr,
    };
}

} // namespace Sm3dlNativeGame

#if defined(__aarch64__) && defined(__ELF__)
// Fast-ABI trampolines invoked from validated load-time patches placed right
// after `stp x23..x28, [sp, #-48]!` and `tbnz w0, #0, <resume_disp>` (Yaz0)
// or directly at function entry `fnOff + 0` (leaf/libc HLE).
__asm__(
    ".text\n"
    ".balign 16\n"
    ".global sm3dl_fast_yaz0_decomp_entry\n"
    ".type sm3dl_fast_yaz0_decomp_entry, %function\n"
    "sm3dl_fast_yaz0_decomp_entry:\n"
    "  stp x29, x30, [sp, #-32]!\n"
    "  mov x29, sp\n"
    "  str x4, [sp, #16]\n"
    "  mov x0, x20\n"
    "  mov x1, x21\n"
    "  bl  sm3dl_native_yaz0_decomp_fast_c\n"
    "  ldr x4, [sp, #16]\n"
    "  cbz w4, 1f\n"
    "  sub w4, w4, #1\n"
    "1:\n"
    "  ldur x3, [x22, #-32]\n"
    "  ldp x29, x30, [sp], #32\n"
    "  ldp x27, x28, [sp, #32]\n"
    "  ldp x25, x26, [sp, #16]\n"
    "  ldp x23, x24, [sp], #48\n"
    "  ret\n"
    ".size sm3dl_fast_yaz0_decomp_entry, .-sm3dl_fast_yaz0_decomp_entry\n"
    ".balign 16\n"
    ".global sm3dl_fast_yaz0_stream_entry\n"
    ".type sm3dl_fast_yaz0_stream_entry, %function\n"
    "sm3dl_fast_yaz0_stream_entry:\n"
    "  stp x29, x30, [sp, #-32]!\n"
    "  mov x29, sp\n"
    "  str x4, [sp, #16]\n"
    "  mov x0, x20\n"
    "  mov x1, x21\n"
    "  bl  sm3dl_native_yaz0_stream_fast_c\n"
    "  ldr x4, [sp, #16]\n"
    "  cbz w4, 2f\n"
    "  sub w4, w4, #1\n"
    "2:\n"
    "  ldur x3, [x22, #-32]\n"
    "  ldp x29, x30, [sp], #32\n"
    "  ldp x27, x28, [sp, #32]\n"
    "  ldp x25, x26, [sp, #16]\n"
    "  ldp x23, x24, [sp], #48\n"
    "  ret\n"
    ".size sm3dl_fast_yaz0_stream_entry, .-sm3dl_fast_yaz0_stream_entry\n"
    // Pure leaf hardware 32-bit signed/unsigned divmod (PatchAtEntry=true):
    // 0 stack frame, 0 C calls, preserves x3 and x19..x30/sp completely.
    // On den==0 matches RVCT __aeabi_idiv0: r0=0, r1=original dividend.
    ".balign 16\n"
    ".global sm3dl_fast_aeabi_idivmod_entry\n"
    ".type sm3dl_fast_aeabi_idivmod_entry, %function\n"
    "sm3dl_fast_aeabi_idivmod_entry:\n"
    "  ldp  w8, w9, [x21]\n"
    "  cbz  w9, 10f\n"
    "  sdiv w10, w8, w9\n"
    "  msub w11, w10, w9, w8\n"
    "  stp  w10, w11, [x21]\n"
    "11:\n"
    "  ldr  w1, [x21, #56]\n"
    "  lsl  x0, x1, #32\n"
    "  mov  x1, #0\n"
    "  cbz  w4, 12f\n"
    "  sub  w4, w4, #1\n"
    "12:\n"
    "  ret\n"
    "10:\n"
    "  stp  wzr, w8, [x21]\n"
    "  b    11b\n"
    ".size sm3dl_fast_aeabi_idivmod_entry, .-sm3dl_fast_aeabi_idivmod_entry\n"
    ".balign 16\n"
    ".global sm3dl_fast_aeabi_uidivmod_entry\n"
    ".type sm3dl_fast_aeabi_uidivmod_entry, %function\n"
    "sm3dl_fast_aeabi_uidivmod_entry:\n"
    "  ldp  w8, w9, [x21]\n"
    "  cbz  w9, 20f\n"
    "  udiv w10, w8, w9\n"
    "  msub w11, w10, w9, w8\n"
    "  stp  w10, w11, [x21]\n"
    "21:\n"
    "  ldr  w1, [x21, #56]\n"
    "  lsl  x0, x1, #32\n"
    "  mov  x1, #0\n"
    "  cbz  w4, 22f\n"
    "  sub  w4, w4, #1\n"
    "22:\n"
    "  ret\n"
    "20:\n"
    "  stp  wzr, w8, [x21]\n"
    "  b    21b\n"
    ".size sm3dl_fast_aeabi_uidivmod_entry, .-sm3dl_fast_aeabi_uidivmod_entry\n"
    // Pure leaf hardware 64-bit signed/unsigned divmod (PatchAtEntry=true):
    // R[0]:R[1]=num, R[2]:R[3]=den -> R[0]:R[1]=q, R[2]:R[3]=r.
    // On den==0 matches RVCT __aeabi_ldiv0: q=0, r=original dividend.
    // On INT64_MIN/-1 AArch64 sdiv/msub produces q=INT64_MIN, r=0 (matches RVCT).
    ".balign 16\n"
    ".global sm3dl_fast_aeabi_ldivmod_entry\n"
    ".type sm3dl_fast_aeabi_ldivmod_entry, %function\n"
    "sm3dl_fast_aeabi_ldivmod_entry:\n"
    "  ldp  x8, x9, [x21]\n"
    "  cbz  x9, 25f\n"
    "  sdiv x10, x8, x9\n"
    "  msub x11, x10, x9, x8\n"
    "  stp  x10, x11, [x21]\n"
    "  b    .Lfast_libc_leaf_ret\n"
    "25:\n"
    "  stp  xzr, x8, [x21]\n"
    "  b    .Lfast_libc_leaf_ret\n"
    ".size sm3dl_fast_aeabi_ldivmod_entry, .-sm3dl_fast_aeabi_ldivmod_entry\n"
    ".balign 16\n"
    ".global sm3dl_fast_aeabi_uldivmod_entry\n"
    ".type sm3dl_fast_aeabi_uldivmod_entry, %function\n"
    "sm3dl_fast_aeabi_uldivmod_entry:\n"
    "  ldp  x8, x9, [x21]\n"
    "  cbz  x9, 26f\n"
    "  udiv x10, x8, x9\n"
    "  msub x11, x10, x9, x8\n"
    "  stp  x10, x11, [x21]\n"
    "  b    .Lfast_libc_leaf_ret\n"
    "26:\n"
    "  stp  xzr, x8, [x21]\n"
    "  b    .Lfast_libc_leaf_ret\n"
    ".size sm3dl_fast_aeabi_uldivmod_entry, .-sm3dl_fast_aeabi_uldivmod_entry\n"
    // Pure leaf hardware float -> int64/uint64 truncating conversions (PatchAtEntry=true):
    // R[0]=IEEE-754 float bits -> R[0]:R[1]=int64_t / uint64_t.
    // AArch64 fcvtzs/fcvtzu saturate +/-Inf and out-of-range to INT64_MAX/INT64_MIN
    // (or UINT64_MAX/0) and map NaN to 0, bit-exact with RVCT __aeabi_f2lz/__aeabi_f2ulz.
    ".balign 16\n"
    ".global sm3dl_fast_aeabi_f2lz_entry\n"
    ".type sm3dl_fast_aeabi_f2lz_entry, %function\n"
    "sm3dl_fast_aeabi_f2lz_entry:\n"
    "  ldr    w8, [x21]\n"
    "  fmov   s0, w8\n"
    "  fcvtzs x8, s0\n"
    "  str    x8, [x21]\n"
    "  b      .Lfast_libc_leaf_ret\n"
    ".size sm3dl_fast_aeabi_f2lz_entry, .-sm3dl_fast_aeabi_f2lz_entry\n"
    ".balign 16\n"
    ".global sm3dl_fast_aeabi_f2ulz_entry\n"
    ".type sm3dl_fast_aeabi_f2ulz_entry, %function\n"
    "sm3dl_fast_aeabi_f2ulz_entry:\n"
    "  ldr    w8, [x21]\n"
    "  fmov   s0, w8\n"
    "  fcvtzu x8, s0\n"
    "  str    x8, [x21]\n"
    "  b      .Lfast_libc_leaf_ret\n"
    ".size sm3dl_fast_aeabi_f2ulz_entry, .-sm3dl_fast_aeabi_f2ulz_entry\n"
    // Slow-path C-helper trampoline macro (only hit for multi-page, watched,
    // traced, deferred, overlapping-backward, or faulting calls).
    ".macro SM3DL_FAST_SLOW_TRAMP label, cfunc\n"
    "\\label:\n"
    "  stp  x29, x30, [sp, #-32]!\n"
    "  mov  x29, sp\n"
    "  str  x4, [sp, #16]\n"
    "  mov  x0, x20\n"
    "  mov  x1, x21\n"
    "  bl   \\cfunc\n"
    "  ldr  x4, [sp, #16]\n"
    "  cbz  w4, 30f\n"
    "  sub  w4, w4, #1\n"
    "30:\n"
    "  ldur x3, [x22, #-32]\n"
    "  ldp  x29, x30, [sp], #32\n"
    "  ret\n"
    ".endm\n"
    // Shared leaf return sequence (preserves x3 and x19..x30/sp).
    ".balign 16\n"
    ".Lfast_libc_leaf_ret:\n"
    "  ldr  w1, [x21, #56]\n"
    "  lsl  x0, x1, #32\n"
    "  mov  x1, #0\n"
    "  cbz  w4, 31f\n"
    "  sub  w4, w4, #1\n"
    "31:\n"
    "  ret\n"
    // Pure-leaf single-page memcpy (R[0]=dst, R[1]=src, R[2]=len).
    // Zero stack spills, zero C calls, 16-byte ldp/stp inner loop.
    ".balign 16\n"
    ".global sm3dl_fast_memcpy_entry\n"
    ".type sm3dl_fast_memcpy_entry, %function\n"
    "sm3dl_fast_memcpy_entry:\n"
    "  ldp  w8, w9, [x21]\n"
    "  ldr  w10, [x21, #8]\n"
    "  cbz  w10, .Lfast_libc_leaf_ret\n"
    ".Lmc_body:\n"
    "  and  w11, w8, #4095\n"
    "  add  x12, x11, x10\n"
    "  cmp  x12, #4096\n"
    "  b.hi .Lmc_slow\n"
    "  and  w12, w9, #4095\n"
    "  add  x13, x12, x10\n"
    "  cmp  x13, #4096\n"
    "  b.hi .Lmc_slow\n"
    "  ldur x14, [x22, #-8]\n"
    "  lsr  x15, x9, #12\n"
    "  ldr  x14, [x14, x15, lsl #3]\n"
    "  cbz  x14, .Lmc_slow\n"
    "  add  x9, x14, x9\n"
    "  lsr  x15, x8, #20\n"
    "  ldr  x14, [x22, x15, lsl #3]\n"
    "  cbz  x14, .Lmc_slow\n"
    "  ubfx x15, x8, #12, #8\n"
    "  add  x14, x14, x15, lsl #5\n"
    "  ldr  x15, [x14, #8]\n"
    "  cbz  x15, .Lmc_slow\n"
    "  add  x8, x15, x11\n"
    "  ldur x3, [x22, #-32]\n"
    "  adds x15, x3, #1\n"
    "  b.eq .Lmc_slow\n"
    "  cmp  x10, #64\n"
    "  b.lo .Lmc_tail64\n"
    ".Lmc_loop64:\n"
    "  ldp  q0, q1, [x9], #32\n"
    "  ldp  q2, q3, [x9], #32\n"
    "  stp  q0, q1, [x8], #32\n"
    "  stp  q2, q3, [x8], #32\n"
    "  sub  x10, x10, #64\n"
    "  cmp  x10, #64\n"
    "  b.hs .Lmc_loop64\n"
    ".Lmc_tail64:\n"
    "  tbz  x10, #5, 38f\n"
    "  ldp  q0, q1, [x9], #32\n"
    "  stp  q0, q1, [x8], #32\n"
    "38:\n"
    "  tbz  x10, #4, .Lmc_tail\n"
    "  ldr  q0, [x9], #16\n"
    "  str  q0, [x8], #16\n"
    ".Lmc_tail:\n"
    "  tbz  x10, #3, 40f\n"
    "  ldr  x11, [x9], #8\n"
    "  str  x11, [x8], #8\n"
    "40:\n"
    "  tbz  x10, #2, 41f\n"
    "  ldr  w11, [x9], #4\n"
    "  str  w11, [x8], #4\n"
    "41:\n"
    "  tbz  x10, #1, 42f\n"
    "  ldrh w11, [x9], #2\n"
    "  strh w11, [x8], #2\n"
    "42:\n"
    "  tbz  x10, #0, 43f\n"
    "  ldrb w11, [x9]\n"
    "  strb w11, [x8]\n"
    "43:\n"
    "  mov  x3, x15\n"
    "  stur x3, [x22, #-32]\n"
    "  str  x3, [x14, #16]\n"
    "  b    .Lfast_libc_leaf_ret\n"
    "SM3DL_FAST_SLOW_TRAMP .Lmc_slow, sm3dl_native_memcpy_fast_c\n"
    ".size sm3dl_fast_memcpy_entry, .-sm3dl_fast_memcpy_entry\n"
    // Pure-leaf single-page memmove (uses forward leaf path when dst - src >= len).
    ".balign 16\n"
    ".global sm3dl_fast_memmove_entry\n"
    ".type sm3dl_fast_memmove_entry, %function\n"
    "sm3dl_fast_memmove_entry:\n"
    "  ldp  w8, w9, [x21]\n"
    "  ldr  w10, [x21, #8]\n"
    "  cbz  w10, .Lfast_libc_leaf_ret\n"
    "  sub  w13, w8, w9\n"
    "  cmp  w13, w10\n"
    "  b.hs .Lmc_body\n"
    "SM3DL_FAST_SLOW_TRAMP .Lmm_slow, sm3dl_native_memmove_fast_c\n"
    ".size sm3dl_fast_memmove_entry, .-sm3dl_fast_memmove_entry\n"
    // Pure-leaf single-page memclr & memset (R[0]=dst, R[1]=len [, R[2]=byte]).
    ".balign 16\n"
    ".global sm3dl_fast_memclr_entry\n"
    ".type sm3dl_fast_memclr_entry, %function\n"
    "sm3dl_fast_memclr_entry:\n"
    "  ldp  w8, w10, [x21]\n"
    "  mov  x11, #0\n"
    "  mov  w16, #0\n"
    "  b    .Lmf_body\n"
    ".size sm3dl_fast_memclr_entry, .-sm3dl_fast_memclr_entry\n"
    ".balign 16\n"
    ".global sm3dl_fast_memset_entry\n"
    ".type sm3dl_fast_memset_entry, %function\n"
    "sm3dl_fast_memset_entry:\n"
    "  ldp  w8, w10, [x21]\n"
    "  ldrb w11, [x21, #8]\n"
    "  orr  x11, x11, x11, lsl #8\n"
    "  orr  x11, x11, x11, lsl #16\n"
    "  orr  x11, x11, x11, lsl #32\n"
    "  mov  w16, #1\n"
    ".Lmf_body:\n"
    "  cbz  w10, .Lfast_libc_leaf_ret\n"
    "  and  w12, w8, #4095\n"
    "  add  x13, x12, x10\n"
    "  cmp  x13, #4096\n"
    "  b.hi .Lmf_slow\n"
    "  lsr  x15, x8, #20\n"
    "  ldr  x14, [x22, x15, lsl #3]\n"
    "  cbz  x14, .Lmf_slow\n"
    "  ubfx x15, x8, #12, #8\n"
    "  add  x14, x14, x15, lsl #5\n"
    "  ldr  x15, [x14, #8]\n"
    "  cbz  x15, .Lmf_slow\n"
    "  add  x8, x15, x12\n"
    "  ldur x3, [x22, #-32]\n"
    "  adds x15, x3, #1\n"
    "  b.eq .Lmf_slow\n"
    "  cmp  x10, #16\n"
    "  b.lo .Lmf_tail\n"
    "  dup  v0.2d, x11\n"
    "  cmp  x10, #64\n"
    "  b.lo .Lmf_tail64\n"
    ".Lmf_loop64:\n"
    "  stp  q0, q0, [x8], #32\n"
    "  stp  q0, q0, [x8], #32\n"
    "  sub  x10, x10, #64\n"
    "  cmp  x10, #64\n"
    "  b.hs .Lmf_loop64\n"
    ".Lmf_tail64:\n"
    "  tbz  x10, #5, 48f\n"
    "  stp  q0, q0, [x8], #32\n"
    "48:\n"
    "  tbz  x10, #4, .Lmf_tail\n"
    "  str  q0, [x8], #16\n"
    ".Lmf_tail:\n"
    "  tbz  x10, #3, 50f\n"
    "  str  x11, [x8], #8\n"
    "50:\n"
    "  tbz  x10, #2, 51f\n"
    "  str  w11, [x8], #4\n"
    "51:\n"
    "  tbz  x10, #1, 52f\n"
    "  strh w11, [x8], #2\n"
    "52:\n"
    "  tbz  x10, #0, 53f\n"
    "  strb w11, [x8]\n"
    "53:\n"
    "  mov  x3, x15\n"
    "  stur x3, [x22, #-32]\n"
    "  str  x3, [x14, #16]\n"
    "  b    .Lfast_libc_leaf_ret\n"
    ".Lmf_slow:\n"
    "  cbnz w16, .Lms_slow\n"
    "SM3DL_FAST_SLOW_TRAMP .Lmclr_slow, sm3dl_native_memclr_fast_c\n"
    "SM3DL_FAST_SLOW_TRAMP .Lms_slow, sm3dl_native_memset_fast_c\n"
    ".size sm3dl_fast_memset_entry, .-sm3dl_fast_memset_entry\n"
    // Pure-leaf single-page strlen via mFlatRead (R[0]=s -> R[0]=len).
    ".balign 16\n"
    ".global sm3dl_fast_strlen_entry\n"
    ".type sm3dl_fast_strlen_entry, %function\n"
    "sm3dl_fast_strlen_entry:\n"
    "  ldr  w8, [x21]\n"
    "  ldur x14, [x22, #-8]\n"
    "  lsr  x15, x8, #12\n"
    "  ldr  x14, [x14, x15, lsl #3]\n"
    "  cbz  x14, .Lsl_slow\n"
    "  add  x9, x14, x8\n"
    "  mov  x10, x9\n"
    "  and  w11, w8, #4095\n"
    "  mov  w12, #4096\n"
    "  sub  w12, w12, w11\n"
    ".Lsl_loop16:\n"
    "  cmp   w12, #16\n"
    "  b.lo  .Lsl_loop\n"
    "  ldr   q0, [x9]\n"
    "  uminv b1, v0.16b\n"
    "  fmov  w13, s1\n"
    "  cbz   w13, .Lsl_loop\n"
    "  add   x9, x9, #16\n"
    "  subs  w12, w12, #16\n"
    "  b.ne  .Lsl_loop16\n"
    "  b     .Lsl_slow\n"
    ".Lsl_loop:\n"
    "  ldrb w13, [x9], #1\n"
    "  cbz  w13, .Lsl_found\n"
    "  subs w12, w12, #1\n"
    "  b.ne .Lsl_loop\n"
    "  b    .Lsl_slow\n"
    ".Lsl_found:\n"
    "  sub  x9, x9, x10\n"
    "  sub  w9, w9, #1\n"
    "  str  w9, [x21]\n"
    "  b    .Lfast_libc_leaf_ret\n"
    "SM3DL_FAST_SLOW_TRAMP .Lsl_slow, sm3dl_native_strlen_fast_c\n"
    ".size sm3dl_fast_strlen_entry, .-sm3dl_fast_strlen_entry\n"
    // Pure-leaf single-page strcmp via mFlatRead (R[0]=a, R[1]=b -> R[0]=cmp).
    ".balign 16\n"
    ".global sm3dl_fast_strcmp_entry\n"
    ".type sm3dl_fast_strcmp_entry, %function\n"
    "sm3dl_fast_strcmp_entry:\n"
    "  ldp  w8, w9, [x21]\n"
    "  ldur x14, [x22, #-8]\n"
    "  lsr  x15, x8, #12\n"
    "  ldr  x10, [x14, x15, lsl #3]\n"
    "  cbz  x10, .Lsc_slow\n"
    "  lsr  x15, x9, #12\n"
    "  ldr  x11, [x14, x15, lsl #3]\n"
    "  cbz  x11, .Lsc_slow\n"
    "  add  x10, x10, x8\n"
    "  add  x11, x11, x9\n"
    // Fast byte-0 check avoids ~25 cycles of NEON uminv/umaxv/fmov stalls on
    // the >95% of linear-search misses that differ in their first character.
    "  ldrb w13, [x10]\n"
    "  ldrb w14, [x11]\n"
    "  cmp  w13, w14\n"
    "  b.ne .Lsc_diff\n"
    "  cbz  w13, .Lsc_eq\n"
    "  and  w12, w8, #4095\n"
    "  and  w13, w9, #4095\n"
    "  cmp  w12, w13\n"
    "  csel w12, w12, w13, hi\n"
    "  mov  w13, #4096\n"
    "  sub  w12, w13, w12\n"
    ".Lsc_loop16:\n"
    "  cmp   w12, #16\n"
    "  b.lo  .Lsc_loop\n"
    "  ldr   q0, [x10]\n"
    "  ldr   q1, [x11]\n"
    "  eor   v2.16b, v0.16b, v1.16b\n"
    "  uminv b3, v0.16b\n"
    "  umaxv b2, v2.16b\n"
    "  fmov  w13, s3\n"
    "  cbz   w13, .Lsc_loop\n"
    "  fmov  w14, s2\n"
    "  cbnz  w14, .Lsc_loop\n"
    "  add   x10, x10, #16\n"
    "  add   x11, x11, #16\n"
    "  subs  w12, w12, #16\n"
    "  b.ne  .Lsc_loop16\n"
    "  b     .Lsc_slow\n"
    ".Lsc_loop:\n"
    "  ldrb w13, [x10], #1\n"
    "  ldrb w14, [x11], #1\n"
    "  cmp  w13, w14\n"
    "  b.ne .Lsc_diff\n"
    "  cbz  w13, .Lsc_eq\n"
    "  subs w12, w12, #1\n"
    "  b.ne .Lsc_loop\n"
    "  b    .Lsc_slow\n"
    ".Lsc_diff:\n"
    "  sub  w13, w13, w14\n"
    "  str  w13, [x21]\n"
    "  b    .Lfast_libc_leaf_ret\n"
    ".Lsc_eq:\n"
    "  str  wzr, [x21]\n"
    "  b    .Lfast_libc_leaf_ret\n"
    "SM3DL_FAST_SLOW_TRAMP .Lsc_slow, sm3dl_native_strcmp_fast_c\n"
    ".size sm3dl_fast_strcmp_entry, .-sm3dl_fast_strcmp_entry\n"
    // Pure-leaf single-page streq via mFlatRead (R[0]=a, R[1]=b -> R[0]=1/0).
    ".balign 16\n"
    ".global sm3dl_fast_streq_entry\n"
    ".type sm3dl_fast_streq_entry, %function\n"
    "sm3dl_fast_streq_entry:\n"
    "  ldp  w8, w9, [x21]\n"
    "  ldur x14, [x22, #-8]\n"
    "  lsr  x15, x8, #12\n"
    "  ldr  x10, [x14, x15, lsl #3]\n"
    "  cbz  x10, .Lse_slow\n"
    "  lsr  x15, x9, #12\n"
    "  ldr  x11, [x14, x15, lsl #3]\n"
    "  cbz  x11, .Lse_slow\n"
    "  add  x10, x10, x8\n"
    "  add  x11, x11, x9\n"
    "  ldrb w13, [x10]\n"
    "  ldrb w14, [x11]\n"
    "  cmp  w13, w14\n"
    "  b.ne .Lse_ne\n"
    "  cbz  w13, .Lse_eq\n"
    "  and  w12, w8, #4095\n"
    "  and  w13, w9, #4095\n"
    "  cmp  w12, w13\n"
    "  csel w12, w12, w13, hi\n"
    "  mov  w13, #4096\n"
    "  sub  w12, w13, w12\n"
    ".Lse_loop16:\n"
    "  cmp   w12, #16\n"
    "  b.lo  .Lse_loop\n"
    "  ldr   q0, [x10]\n"
    "  ldr   q1, [x11]\n"
    "  eor   v2.16b, v0.16b, v1.16b\n"
    "  uminv b3, v0.16b\n"
    "  umaxv b2, v2.16b\n"
    "  fmov  w13, s3\n"
    "  cbz   w13, .Lse_loop\n"
    "  fmov  w14, s2\n"
    "  cbnz  w14, .Lse_ne\n"
    "  add   x10, x10, #16\n"
    "  add   x11, x11, #16\n"
    "  subs  w12, w12, #16\n"
    "  b.ne  .Lse_loop16\n"
    "  b     .Lse_slow\n"
    ".Lse_loop:\n"
    "  ldrb w13, [x10], #1\n"
    "  ldrb w14, [x11], #1\n"
    "  cmp  w13, w14\n"
    "  b.ne .Lse_ne\n"
    "  cbz  w13, .Lse_eq\n"
    "  subs w12, w12, #1\n"
    "  b.ne .Lse_loop\n"
    "  b    .Lse_slow\n"
    ".Lse_ne:\n"
    "  str  wzr, [x21]\n"
    "  b    .Lfast_libc_leaf_ret\n"
    ".Lse_eq:\n"
    "  mov  w13, #1\n"
    "  str  w13, [x21]\n"
    "  b    .Lfast_libc_leaf_ret\n"
    "SM3DL_FAST_SLOW_TRAMP .Lse_slow, sm3dl_native_streq_fast_c\n"
    ".size sm3dl_fast_streq_entry, .-sm3dl_fast_streq_entry\n"
    // Pure-leaf single-page XorShift128 PRNG (sead::Random::getU32, R[0]=state[4]).
    // Zero host stack frame, zero guest stack push/pop, 1 page-table lookup,
    // architectural parity for R[0..3] and R[12].
    ".balign 16\n"
    ".global sm3dl_fast_sead_random_u32_entry\n"
    ".type sm3dl_fast_sead_random_u32_entry, %function\n"
    "sm3dl_fast_sead_random_u32_entry:\n"
    "  ldr  w8, [x21]\n"
    "  tst  w8, #3\n"
    "  b.ne .Lrnd_slow\n"
    "  and  w11, w8, #4095\n"
    "  cmp  w11, #4080\n"
    "  b.hi .Lrnd_slow\n"
    "  lsr  x15, x8, #20\n"
    "  ldr  x14, [x22, x15, lsl #3]\n"
    "  cbz  x14, .Lrnd_slow\n"
    "  ubfx x15, x8, #12, #8\n"
    "  add  x14, x14, x15, lsl #5\n"
    "  ldr  x15, [x14, #8]\n"
    "  cbz  x15, .Lrnd_slow\n"
    "  add  x8, x15, x11\n"
    "  ldur x3, [x22, #-32]\n"
    "  adds x15, x3, #1\n"
    "  b.eq .Lrnd_slow\n"
    "  ldp  w9, w10, [x8]\n"
    "  ldp  w11, w12, [x8, #8]\n"
    "  eor  w9, w9, w9, lsl #11\n"
    "  eor  w13, w12, w12, lsr #19\n"
    "  eor  w9, w9, w9, lsr #8\n"
    "  eor  w9, w9, w13\n"
    "  stp  w10, w11, [x8]\n"
    "  stp  w12, w9, [x8, #8]\n"
    "  mov  x3, x15\n"
    "  stur x3, [x22, #-32]\n"
    "  str  x3, [x14, #16]\n"
    "  stp  w9, w9, [x21]\n"
    "  stp  w12, w11, [x21, #8]\n"
    "  str  w10, [x21, #48]\n"
    "  b    .Lfast_libc_leaf_ret\n"
    "SM3DL_FAST_SLOW_TRAMP .Lrnd_slow, sm3dl_native_sead_random_u32_fast_c\n"
    ".size sm3dl_fast_sead_random_u32_entry, .-sm3dl_fast_sead_random_u32_entry\n"
    // Pure-leaf OS GetPhysicalAddress (zero memory accesses).
    ".balign 16\n"
    ".global sm3dl_fast_get_phys_addr_entry\n"
    ".type sm3dl_fast_get_phys_addr_entry, %function\n"
    "sm3dl_fast_get_phys_addr_entry:\n"
    "  ldr  w8, [x21]\n"
    "  movz w9, #0x1400, lsl #16\n"
    "  sub  w9, w8, w9\n"
    "  movz w10, #0x0800, lsl #16\n"
    "  cmp  w9, w10\n"
    "  b.hs 70f\n"
    "  movz w10, #0x0C00, lsl #16\n"
    "  add  w8, w8, w10\n"
    "  b    72f\n"
    "70:\n"
    "  movz w9, #0x1F00, lsl #16\n"
    "  sub  w9, w8, w9\n"
    "  cmp  w9, #0x600, lsl #12\n"
    "  b.hi 71f\n"
    "  movz w10, #0x0700, lsl #16\n"
    "  sub  w8, w8, w10\n"
    "  b    72f\n"
    "71:\n"
    "  mov  w8, #0\n"
    "72:\n"
    "  stp  w8, w8, [x21]\n"
    "  b    .Lfast_libc_leaf_ret\n"
    ".size sm3dl_fast_get_phys_addr_entry, .-sm3dl_fast_get_phys_addr_entry\n"
    // Pure-leaf single-page VEC3Add/Sub/Mul/Div (R[0]=out, R[1]=a, R[2]=b).
    ".macro SM3DL_FAST_VEC3_OP sym, fpop, slowlbl, cfunc\n"
    ".balign 16\n"
    ".global \\sym\n"
    ".type \\sym, %function\n"
    "\\sym:\n"
    "  ldp  w8, w9, [x21]\n"
    "  ldr  w10, [x21, #8]\n"
    "  and  w11, w8, #4095\n"
    "  cmp  w11, #4084\n"
    "  b.hi \\slowlbl\n"
    "  and  w12, w9, #4095\n"
    "  cmp  w12, #4084\n"
    "  b.hi \\slowlbl\n"
    "  and  w13, w10, #4095\n"
    "  cmp  w13, #4084\n"
    "  b.hi \\slowlbl\n"
    "  ldur x16, [x22, #-8]\n"
    "  lsr  x15, x9, #12\n"
    "  ldr  x15, [x16, x15, lsl #3]\n"
    "  cbz  x15, \\slowlbl\n"
    "  add  x9, x15, x9\n"
    "  lsr  x15, x10, #12\n"
    "  ldr  x15, [x16, x15, lsl #3]\n"
    "  cbz  x15, \\slowlbl\n"
    "  add  x10, x15, x10\n"
    "  lsr  x15, x8, #20\n"
    "  ldr  x14, [x22, x15, lsl #3]\n"
    "  cbz  x14, \\slowlbl\n"
    "  ubfx x15, x8, #12, #8\n"
    "  add  x14, x14, x15, lsl #5\n"
    "  ldr  x15, [x14, #8]\n"
    "  cbz  x15, \\slowlbl\n"
    "  add  x8, x15, x11\n"
    "  ldur x3, [x22, #-32]\n"
    "  adds x15, x3, #1\n"
    "  b.eq \\slowlbl\n"
    "  ldp  s0, s1, [x9]\n"
    "  ldr  s2, [x9, #8]\n"
    "  ldp  s3, s4, [x10]\n"
    "  ldr  s5, [x10, #8]\n"
    "  \\fpop s0, s0, s3\n"
    "  \\fpop s1, s1, s4\n"
    "  \\fpop s2, s2, s5\n"
    "  stp  s0, s1, [x8]\n"
    "  str  s2, [x8, #8]\n"
    "  mov  x3, x15\n"
    "  stur x3, [x22, #-32]\n"
    "  str  x3, [x14, #16]\n"
    "  b    .Lfast_libc_leaf_ret\n"
    "SM3DL_FAST_SLOW_TRAMP \\slowlbl, \\cfunc\n"
    ".size \\sym, .-\\sym\n"
    ".endm\n"
    "SM3DL_FAST_VEC3_OP sm3dl_fast_vec3_add_entry, fadd, .Lv3a_slow, sm3dl_native_vec3_add_fast_c\n"
    "SM3DL_FAST_VEC3_OP sm3dl_fast_vec3_sub_entry, fsub, .Lv3s_slow, sm3dl_native_vec3_sub_fast_c\n"
    "SM3DL_FAST_VEC3_OP sm3dl_fast_vec3_mul_entry, fmul, .Lv3m_slow, sm3dl_native_vec3_mul_fast_c\n"
    "SM3DL_FAST_VEC3_OP sm3dl_fast_vec3_div_entry, fdiv, .Lv3d_slow, sm3dl_native_vec3_div_fast_c\n"
    // Pure-leaf single-page MTX34MultVec (R[0]=out, R[1]=mtx34, R[2]=vec3, non-fused).
    ".balign 16\n"
    ".global sm3dl_fast_mtx34_mult_vec_entry\n"
    ".type sm3dl_fast_mtx34_mult_vec_entry, %function\n"
    "sm3dl_fast_mtx34_mult_vec_entry:\n"
    "  ldp  w8, w9, [x21]\n"
    "  ldr  w10, [x21, #8]\n"
    "  and  w11, w8, #4095\n"
    "  cmp  w11, #4084\n"
    "  b.hi .Lm34v_slow\n"
    "  and  w12, w9, #4095\n"
    "  cmp  w12, #4048\n"
    "  b.hi .Lm34v_slow\n"
    "  and  w13, w10, #4095\n"
    "  cmp  w13, #4084\n"
    "  b.hi .Lm34v_slow\n"
    "  ldur x16, [x22, #-8]\n"
    "  lsr  x15, x9, #12\n"
    "  ldr  x15, [x16, x15, lsl #3]\n"
    "  cbz  x15, .Lm34v_slow\n"
    "  add  x9, x15, x9\n"
    "  lsr  x15, x10, #12\n"
    "  ldr  x15, [x16, x15, lsl #3]\n"
    "  cbz  x15, .Lm34v_slow\n"
    "  add  x10, x15, x10\n"
    "  lsr  x15, x8, #20\n"
    "  ldr  x14, [x22, x15, lsl #3]\n"
    "  cbz  x14, .Lm34v_slow\n"
    "  ubfx x15, x8, #12, #8\n"
    "  add  x14, x14, x15, lsl #5\n"
    "  ldr  x15, [x14, #8]\n"
    "  cbz  x15, .Lm34v_slow\n"
    "  add  x8, x15, x11\n"
    "  ldur x3, [x22, #-32]\n"
    "  adds x15, x3, #1\n"
    "  b.eq .Lm34v_slow\n"
    "  ldp  s0, s1, [x9]\n"
    "  ldp  s2, s3, [x9, #8]\n"
    "  ldp  s4, s5, [x9, #16]\n"
    "  ldp  s6, s7, [x9, #24]\n"
    "  ldp  s16, s17, [x9, #32]\n"
    "  ldp  s18, s19, [x9, #40]\n"
    "  ldp  s20, s21, [x10]\n"
    "  ldr  s22, [x10, #8]\n"
    "  fmul s23, s0, s20\n"
    "  fmul s24, s4, s20\n"
    "  fmul s25, s16, s20\n"
    "  fadd s3, s3, s23\n"
    "  fadd s7, s7, s24\n"
    "  fadd s19, s19, s25\n"
    "  fmul s23, s1, s21\n"
    "  fmul s24, s5, s21\n"
    "  fmul s25, s17, s21\n"
    "  fadd s3, s3, s23\n"
    "  fadd s7, s7, s24\n"
    "  fadd s19, s19, s25\n"
    "  fmul s23, s2, s22\n"
    "  fmul s24, s6, s22\n"
    "  fmul s25, s18, s22\n"
    "  fadd s3, s3, s23\n"
    "  fadd s7, s7, s24\n"
    "  fadd s19, s19, s25\n"
    "  stp  s3, s7, [x8]\n"
    "  str  s19, [x8, #8]\n"
    "  mov  x3, x15\n"
    "  stur x3, [x22, #-32]\n"
    "  str  x3, [x14, #16]\n"
    "  b    .Lfast_libc_leaf_ret\n"
    "SM3DL_FAST_SLOW_TRAMP .Lm34v_slow, sm3dl_native_mtx34_mult_vec_fast_c\n"
    ".size sm3dl_fast_mtx34_mult_vec_entry, .-sm3dl_fast_mtx34_mult_vec_entry\n"
    // Pure-leaf single-page MTX33MultVec (R[0]=out, R[1]=mtx33, R[2]=vec3, non-fused).
    ".balign 16\n"
    ".global sm3dl_fast_mtx33_mult_vec_entry\n"
    ".type sm3dl_fast_mtx33_mult_vec_entry, %function\n"
    "sm3dl_fast_mtx33_mult_vec_entry:\n"
    "  ldp  w8, w9, [x21]\n"
    "  ldr  w10, [x21, #8]\n"
    "  and  w11, w8, #4095\n"
    "  cmp  w11, #4084\n"
    "  b.hi .Lm33v_slow\n"
    "  and  w12, w9, #4095\n"
    "  cmp  w12, #4060\n"
    "  b.hi .Lm33v_slow\n"
    "  and  w13, w10, #4095\n"
    "  cmp  w13, #4084\n"
    "  b.hi .Lm33v_slow\n"
    "  ldur x16, [x22, #-8]\n"
    "  lsr  x15, x9, #12\n"
    "  ldr  x15, [x16, x15, lsl #3]\n"
    "  cbz  x15, .Lm33v_slow\n"
    "  add  x9, x15, x9\n"
    "  lsr  x15, x10, #12\n"
    "  ldr  x15, [x16, x15, lsl #3]\n"
    "  cbz  x15, .Lm33v_slow\n"
    "  add  x10, x15, x10\n"
    "  lsr  x15, x8, #20\n"
    "  ldr  x14, [x22, x15, lsl #3]\n"
    "  cbz  x14, .Lm33v_slow\n"
    "  ubfx x15, x8, #12, #8\n"
    "  add  x14, x14, x15, lsl #5\n"
    "  ldr  x15, [x14, #8]\n"
    "  cbz  x15, .Lm33v_slow\n"
    "  add  x8, x15, x11\n"
    "  ldur x3, [x22, #-32]\n"
    "  adds x15, x3, #1\n"
    "  b.eq .Lm33v_slow\n"
    "  ldp  s0, s1, [x9]\n"
    "  ldp  s2, s3, [x9, #8]\n"
    "  ldp  s4, s5, [x9, #16]\n"
    "  ldp  s6, s7, [x9, #24]\n"
    "  ldr  s16, [x9, #32]\n"
    "  ldp  s20, s21, [x10]\n"
    "  ldr  s22, [x10, #8]\n"
    "  fmul s17, s0, s20\n"
    "  fmul s18, s3, s20\n"
    "  fmul s19, s6, s20\n"
    "  fmul s23, s1, s21\n"
    "  fmul s24, s4, s21\n"
    "  fmul s25, s7, s21\n"
    "  fadd s17, s17, s23\n"
    "  fadd s18, s18, s24\n"
    "  fadd s19, s19, s25\n"
    "  fmul s23, s2, s22\n"
    "  fmul s24, s5, s22\n"
    "  fmul s25, s16, s22\n"
    "  fadd s17, s17, s23\n"
    "  fadd s18, s18, s24\n"
    "  fadd s19, s19, s25\n"
    "  stp  s17, s18, [x8]\n"
    "  str  s19, [x8, #8]\n"
    "  mov  x3, x15\n"
    "  stur x3, [x22, #-32]\n"
    "  str  x3, [x14, #16]\n"
    "  b    .Lfast_libc_leaf_ret\n"
    "SM3DL_FAST_SLOW_TRAMP .Lm33v_slow, sm3dl_native_mtx33_mult_vec_fast_c\n"
    ".size sm3dl_fast_mtx33_mult_vec_entry, .-sm3dl_fast_mtx33_mult_vec_entry\n"
    // Pure-leaf single-page MTX34MultVecSR (R[0]=out, R[1]=mtx34, R[2]=vec3, non-fused).
    ".balign 16\n"
    ".global sm3dl_fast_mtx34_mult_vec_sr_entry\n"
    ".type sm3dl_fast_mtx34_mult_vec_sr_entry, %function\n"
    "sm3dl_fast_mtx34_mult_vec_sr_entry:\n"
    "  ldp  w8, w9, [x21]\n"
    "  ldr  w10, [x21, #8]\n"
    "  and  w11, w8, #4095\n"
    "  cmp  w11, #4084\n"
    "  b.hi .Lm34sr_slow\n"
    "  and  w12, w9, #4095\n"
    "  cmp  w12, #4048\n"
    "  b.hi .Lm34sr_slow\n"
    "  and  w13, w10, #4095\n"
    "  cmp  w13, #4084\n"
    "  b.hi .Lm34sr_slow\n"
    "  ldur x16, [x22, #-8]\n"
    "  lsr  x15, x9, #12\n"
    "  ldr  x15, [x16, x15, lsl #3]\n"
    "  cbz  x15, .Lm34sr_slow\n"
    "  add  x9, x15, x9\n"
    "  lsr  x15, x10, #12\n"
    "  ldr  x15, [x16, x15, lsl #3]\n"
    "  cbz  x15, .Lm34sr_slow\n"
    "  add  x10, x15, x10\n"
    "  lsr  x15, x8, #20\n"
    "  ldr  x14, [x22, x15, lsl #3]\n"
    "  cbz  x14, .Lm34sr_slow\n"
    "  ubfx x15, x8, #12, #8\n"
    "  add  x14, x14, x15, lsl #5\n"
    "  ldr  x15, [x14, #8]\n"
    "  cbz  x15, .Lm34sr_slow\n"
    "  add  x8, x15, x11\n"
    "  ldur x3, [x22, #-32]\n"
    "  adds x15, x3, #1\n"
    "  b.eq .Lm34sr_slow\n"
    "  ldp  s0, s1, [x9]\n"
    "  ldr  s2, [x9, #8]\n"
    "  ldp  s4, s5, [x9, #16]\n"
    "  ldr  s6, [x9, #24]\n"
    "  ldp  s16, s17, [x9, #32]\n"
    "  ldr  s18, [x9, #40]\n"
    "  ldp  s20, s21, [x10]\n"
    "  ldr  s22, [x10, #8]\n"
    "  fmul s3, s0, s20\n"
    "  fmul s7, s4, s20\n"
    "  fmul s19, s16, s20\n"
    "  fmul s23, s1, s21\n"
    "  fmul s24, s5, s21\n"
    "  fmul s25, s17, s21\n"
    "  fadd s3, s3, s23\n"
    "  fadd s7, s7, s24\n"
    "  fadd s19, s19, s25\n"
    "  fmul s23, s2, s22\n"
    "  fmul s24, s6, s22\n"
    "  fmul s25, s18, s22\n"
    "  fadd s3, s3, s23\n"
    "  fadd s7, s7, s24\n"
    "  fadd s19, s19, s25\n"
    "  stp  s3, s7, [x8]\n"
    "  str  s19, [x8, #8]\n"
    "  mov  x3, x15\n"
    "  stur x3, [x22, #-32]\n"
    "  str  x3, [x14, #16]\n"
    "  b    .Lfast_libc_leaf_ret\n"
    "SM3DL_FAST_SLOW_TRAMP .Lm34sr_slow, sm3dl_native_mtx34_mult_vec_sr_fast_c\n"
    ".size sm3dl_fast_mtx34_mult_vec_sr_entry, .-sm3dl_fast_mtx34_mult_vec_sr_entry\n"
    // Pure-leaf single-page NEON MTX34Mult (R[0]=out, R[1]=a, R[2]=b, non-fused, aliasing-safe).
    ".balign 16\n"
    ".global sm3dl_fast_mtx34_mult_entry\n"
    ".type sm3dl_fast_mtx34_mult_entry, %function\n"
    "sm3dl_fast_mtx34_mult_entry:\n"
    "  ldp  w8, w9, [x21]\n"
    "  ldr  w10, [x21, #8]\n"
    "  and  w11, w8, #4095\n"
    "  cmp  w11, #4048\n"
    "  b.hi .Lm34m_slow\n"
    "  and  w12, w9, #4095\n"
    "  cmp  w12, #4048\n"
    "  b.hi .Lm34m_slow\n"
    "  and  w13, w10, #4095\n"
    "  cmp  w13, #4048\n"
    "  b.hi .Lm34m_slow\n"
    "  ldur x16, [x22, #-8]\n"
    "  lsr  x15, x9, #12\n"
    "  ldr  x15, [x16, x15, lsl #3]\n"
    "  cbz  x15, .Lm34m_slow\n"
    "  add  x9, x15, x9\n"
    "  lsr  x15, x10, #12\n"
    "  ldr  x15, [x16, x15, lsl #3]\n"
    "  cbz  x15, .Lm34m_slow\n"
    "  add  x10, x15, x10\n"
    "  lsr  x15, x8, #20\n"
    "  ldr  x14, [x22, x15, lsl #3]\n"
    "  cbz  x14, .Lm34m_slow\n"
    "  ubfx x15, x8, #12, #8\n"
    "  add  x14, x14, x15, lsl #5\n"
    "  ldr  x15, [x14, #8]\n"
    "  cbz  x15, .Lm34m_slow\n"
    "  add  x8, x15, x11\n"
    "  ldur x3, [x22, #-32]\n"
    "  adds x15, x3, #1\n"
    "  b.eq .Lm34m_slow\n"
    "  ldp  q0, q1, [x9]\n"
    "  ldr  q2, [x9, #32]\n"
    "  ldp  q3, q4, [x10]\n"
    "  ldr  q5, [x10, #32]\n"
    // Row 0
    "  fmul v16.4s, v3.4s, v0.s[0]\n"
    "  dup  s20, v16.s[3]\n"
    "  dup  s21, v0.s[3]\n"
    "  fadd s20, s21, s20\n"
    "  mov  v16.s[3], v20.s[0]\n"
    "  fmul v22.4s, v4.4s, v0.s[1]\n"
    "  fadd v16.4s, v16.4s, v22.4s\n"
    "  fmul v23.4s, v5.4s, v0.s[2]\n"
    "  fadd v16.4s, v16.4s, v23.4s\n"
    // Row 1
    "  fmul v17.4s, v3.4s, v1.s[0]\n"
    "  dup  s20, v17.s[3]\n"
    "  dup  s21, v1.s[3]\n"
    "  fadd s20, s21, s20\n"
    "  mov  v17.s[3], v20.s[0]\n"
    "  fmul v22.4s, v4.4s, v1.s[1]\n"
    "  fadd v17.4s, v17.4s, v22.4s\n"
    "  fmul v23.4s, v5.4s, v1.s[2]\n"
    "  fadd v17.4s, v17.4s, v23.4s\n"
    // Row 2
    "  fmul v18.4s, v3.4s, v2.s[0]\n"
    "  dup  s20, v18.s[3]\n"
    "  dup  s21, v2.s[3]\n"
    "  fadd s20, s21, s20\n"
    "  mov  v18.s[3], v20.s[0]\n"
    "  fmul v22.4s, v4.4s, v2.s[1]\n"
    "  fadd v18.4s, v18.4s, v22.4s\n"
    "  fmul v23.4s, v5.4s, v2.s[2]\n"
    "  fadd v18.4s, v18.4s, v23.4s\n"
    "  stp  q16, q17, [x8]\n"
    "  str  q18, [x8, #32]\n"
    "  mov  x3, x15\n"
    "  stur x3, [x22, #-32]\n"
    "  str  x3, [x14, #16]\n"
    "  b    .Lfast_libc_leaf_ret\n"
    "SM3DL_FAST_SLOW_TRAMP .Lm34m_slow, sm3dl_native_mtx34_mult_fast_c\n"
    ".size sm3dl_fast_mtx34_mult_entry, .-sm3dl_fast_mtx34_mult_entry\n"
    // Pure-leaf single-page MTX44Copy (R[0]=dst, R[1]=src, 64 bytes).
    ".balign 16\n"
    ".global sm3dl_fast_mtx44_copy_entry\n"
    ".type sm3dl_fast_mtx44_copy_entry, %function\n"
    "sm3dl_fast_mtx44_copy_entry:\n"
    "  ldp  w8, w9, [x21]\n"
    "  cmp  w8, w9\n"
    "  b.eq .Lfast_libc_leaf_ret\n"
    "  and  w11, w8, #4095\n"
    "  cmp  w11, #4032\n"
    "  b.hi .Lm44c_slow\n"
    "  and  w12, w9, #4095\n"
    "  cmp  w12, #4032\n"
    "  b.hi .Lm44c_slow\n"
    "  ldur x16, [x22, #-8]\n"
    "  lsr  x15, x9, #12\n"
    "  ldr  x15, [x16, x15, lsl #3]\n"
    "  cbz  x15, .Lm44c_slow\n"
    "  add  x9, x15, x9\n"
    "  lsr  x15, x8, #20\n"
    "  ldr  x14, [x22, x15, lsl #3]\n"
    "  cbz  x14, .Lm44c_slow\n"
    "  ubfx x15, x8, #12, #8\n"
    "  add  x14, x14, x15, lsl #5\n"
    "  ldr  x15, [x14, #8]\n"
    "  cbz  x15, .Lm44c_slow\n"
    "  add  x8, x15, x11\n"
    "  ldur x3, [x22, #-32]\n"
    "  adds x15, x3, #1\n"
    "  b.eq .Lm44c_slow\n"
    "  ldp  q0, q1, [x9]\n"
    "  ldp  q2, q3, [x9, #32]\n"
    "  stp  q0, q1, [x8]\n"
    "  stp  q2, q3, [x8, #32]\n"
    "  mov  x3, x15\n"
    "  stur x3, [x22, #-32]\n"
    "  str  x3, [x14, #16]\n"
    "  b    .Lfast_libc_leaf_ret\n"
    "SM3DL_FAST_SLOW_TRAMP .Lm44c_slow, sm3dl_native_mtx44_copy_fast_c\n"
    ".size sm3dl_fast_mtx44_copy_entry, .-sm3dl_fast_mtx44_copy_entry\n"
    // Pure-leaf single-page SetMtx34 (R[0]=cmd, R[1]=mtx34, R[2]=hdr).
    ".balign 16\n"
    ".global sm3dl_fast_set_mtx34_entry\n"
    ".type sm3dl_fast_set_mtx34_entry, %function\n"
    "sm3dl_fast_set_mtx34_entry:\n"
    "  ldp  w8, w9, [x21]\n"
    "  ldr  w10, [x21, #8]\n"
    "  and  w11, w8, #4095\n"
    "  cmp  w11, #4044\n"
    "  b.hi .Lsm34_slow\n"
    "  and  w12, w9, #4095\n"
    "  cmp  w12, #4048\n"
    "  b.hi .Lsm34_slow\n"
    "  ldur x16, [x22, #-8]\n"
    "  lsr  x15, x9, #12\n"
    "  ldr  x15, [x16, x15, lsl #3]\n"
    "  cbz  x15, .Lsm34_slow\n"
    "  add  x13, x15, x9\n"
    "  lsr  x15, x8, #20\n"
    "  ldr  x14, [x22, x15, lsl #3]\n"
    "  cbz  x14, .Lsm34_slow\n"
    "  ubfx x15, x8, #12, #8\n"
    "  add  x14, x14, x15, lsl #5\n"
    "  ldr  x15, [x14, #8]\n"
    "  cbz  x15, .Lsm34_slow\n"
    "  add  x8, x15, x11\n"
    "  ldur x3, [x22, #-32]\n"
    "  adds x15, x3, #1\n"
    "  b.eq .Lsm34_slow\n"
    "  ldp  q0, q1, [x13]\n"
    "  ldr  q2, [x13, #32]\n"
    "  rev64 v0.4s, v0.4s\n"
    "  ext   v0.16b, v0.16b, v0.16b, #8\n"
    "  rev64 v1.4s, v1.4s\n"
    "  ext   v1.16b, v1.16b, v1.16b, #8\n"
    "  rev64 v2.4s, v2.4s\n"
    "  ext   v2.16b, v2.16b, v2.16b, #8\n"
    "  str   s0, [x8]\n"
    "  str   w10, [x8, #4]\n"
    "  ext   v4.16b, v0.16b, v0.16b, #4\n"
    "  str   d4, [x8, #8]\n"
    "  mov   w12, v0.s[3]\n"
    "  str   w12, [x8, #16]\n"
    "  stur  q1, [x8, #20]\n"
    "  stur  q2, [x8, #36]\n"
    "  add   w9, w9, #48\n"
    "  str   w9, [x21, #4]\n"
    "  mov   x3, x15\n"
    "  stur  x3, [x22, #-32]\n"
    "  str   x3, [x14, #16]\n"
    "  b     .Lfast_libc_leaf_ret\n"
    "SM3DL_FAST_SLOW_TRAMP .Lsm34_slow, sm3dl_native_set_mtx34_fast_c\n"
    ".size sm3dl_fast_set_mtx34_entry, .-sm3dl_fast_set_mtx34_entry\n"
    // Pure-leaf single-page SetMtx44 (R[0]=cmd, R[1]=mtx44, R[2]=hdr).
    ".balign 16\n"
    ".global sm3dl_fast_set_mtx44_entry\n"
    ".type sm3dl_fast_set_mtx44_entry, %function\n"
    "sm3dl_fast_set_mtx44_entry:\n"
    "  ldp  w8, w9, [x21]\n"
    "  ldr  w10, [x21, #8]\n"
    "  and  w11, w8, #4095\n"
    "  cmp  w11, #4028\n"
    "  b.hi .Lsm44_slow\n"
    "  and  w12, w9, #4095\n"
    "  cmp  w12, #4032\n"
    "  b.hi .Lsm44_slow\n"
    "  ldur x16, [x22, #-8]\n"
    "  lsr  x15, x9, #12\n"
    "  ldr  x15, [x16, x15, lsl #3]\n"
    "  cbz  x15, .Lsm44_slow\n"
    "  add  x13, x15, x9\n"
    "  lsr  x15, x8, #20\n"
    "  ldr  x14, [x22, x15, lsl #3]\n"
    "  cbz  x14, .Lsm44_slow\n"
    "  ubfx x15, x8, #12, #8\n"
    "  add  x14, x14, x15, lsl #5\n"
    "  ldr  x15, [x14, #8]\n"
    "  cbz  x15, .Lsm44_slow\n"
    "  add  x8, x15, x11\n"
    "  ldur x3, [x22, #-32]\n"
    "  adds x15, x3, #1\n"
    "  b.eq .Lsm44_slow\n"
    "  ldp  q0, q1, [x13]\n"
    "  ldp  q2, q3, [x13, #32]\n"
    "  rev64 v0.4s, v0.4s\n"
    "  ext   v0.16b, v0.16b, v0.16b, #8\n"
    "  rev64 v1.4s, v1.4s\n"
    "  ext   v1.16b, v1.16b, v1.16b, #8\n"
    "  rev64 v2.4s, v2.4s\n"
    "  ext   v2.16b, v2.16b, v2.16b, #8\n"
    "  rev64 v3.4s, v3.4s\n"
    "  ext   v3.16b, v3.16b, v3.16b, #8\n"
    "  str   s0, [x8]\n"
    "  str   w10, [x8, #4]\n"
    "  ext   v4.16b, v0.16b, v0.16b, #4\n"
    "  str   d4, [x8, #8]\n"
    "  mov   w12, v0.s[3]\n"
    "  str   w12, [x8, #16]\n"
    "  stur  q1, [x8, #20]\n"
    "  stur  q2, [x8, #36]\n"
    "  stur  q3, [x8, #52]\n"
    "  add   w9, w9, #64\n"
    "  str   w9, [x21, #4]\n"
    "  mov   x3, x15\n"
    "  stur  x3, [x22, #-32]\n"
    "  str   x3, [x14, #16]\n"
    "  b     .Lfast_libc_leaf_ret\n"
    "SM3DL_FAST_SLOW_TRAMP .Lsm44_slow, sm3dl_native_set_mtx44_fast_c\n"
    ".size sm3dl_fast_set_mtx44_entry, .-sm3dl_fast_set_mtx44_entry\n"
    // Helper macro: inline CTR VA->PA shifted right by 3 (8-byte PICA units).
    ".macro SM3DL_FAST_VA2PA_SHR3 in, out, tmp1, tmp2\n"
    "  movz \\tmp1, #0x1400, lsl #16\n"
    "  sub  \\tmp1, \\in, \\tmp1\n"
    "  movz \\tmp2, #0x0800, lsl #16\n"
    "  cmp  \\tmp1, \\tmp2\n"
    "  b.hs 90f\n"
    "  movz \\tmp2, #0x0C00, lsl #16\n"
    "  add  \\out, \\in, \\tmp2\n"
    "  b    92f\n"
    "90:\n"
    "  movz \\tmp1, #0x1F00, lsl #16\n"
    "  sub  \\tmp1, \\in, \\tmp1\n"
    "  cmp  \\tmp1, #0x600, lsl #12\n"
    "  b.hi 91f\n"
    "  movz \\tmp2, #0x0700, lsl #16\n"
    "  sub  \\out, \\in, \\tmp2\n"
    "  b    92f\n"
    "91:\n"
    "  mov  \\out, #0\n"
    "92:\n"
    "  lsr  \\out, \\out, #3\n"
    ".endm\n"
    // Pure-leaf single-page CTR MakePaddingCommand (R[0]=cmd, R[1]=byteSize -> R[0]=nextCmd).
    ".balign 16\n"
    ".global sm3dl_fast_gr_make_padding_entry\n"
    ".type sm3dl_fast_gr_make_padding_entry, %function\n"
    "sm3dl_fast_gr_make_padding_entry:\n"
    "  ldp  w8, w9, [x21]\n"
    "  and  w9, w9, #15\n"
    "  cbz  w9, .Lfast_libc_leaf_ret\n"
    "  lsr  w9, w9, #2\n"
    "  mov  w10, #4\n"
    "  sub  w10, w10, w9\n"
    "  lsl  w11, w10, #2\n"
    "  and  w12, w8, #4095\n"
    "  add  w13, w12, w11\n"
    "  cmp  w13, #4096\n"
    "  b.hi .Lgrpad_slow\n"
    "  lsr  x15, x8, #20\n"
    "  ldr  x14, [x22, x15, lsl #3]\n"
    "  cbz  x14, .Lgrpad_slow\n"
    "  ubfx x15, x8, #12, #8\n"
    "  add  x14, x14, x15, lsl #5\n"
    "  ldr  x15, [x14, #8]\n"
    "  cbz  x15, .Lgrpad_slow\n"
    "  add  x13, x15, x12\n"
    "  ldur x3, [x22, #-32]\n"
    "  adds x15, x3, #1\n"
    "  b.eq .Lgrpad_slow\n"
    "  str  wzr, [x13]\n"
    "  cmp  w10, #1\n"
    "  b.eq 73f\n"
    "  str  wzr, [x13, #4]\n"
    "  cmp  w10, #2\n"
    "  b.eq 73f\n"
    "  str  wzr, [x13, #8]\n"
    "  cmp  w10, #3\n"
    "  b.eq 73f\n"
    "  str  wzr, [x13, #12]\n"
    "73:\n"
    "  add  w8, w8, w11\n"
    "  str  w8, [x21]\n"
    "  mov  x3, x15\n"
    "  stur x3, [x22, #-32]\n"
    "  str  x3, [x14, #16]\n"
    "  b    .Lfast_libc_leaf_ret\n"
    "SM3DL_FAST_SLOW_TRAMP .Lgrpad_slow, sm3dl_native_gr_make_padding_fast_c\n"
    ".size sm3dl_fast_gr_make_padding_entry, .-sm3dl_fast_gr_make_padding_entry\n"
    // Pure-leaf single-page CTR MakeJumpCommand (R[0]=cmd, R[1]=outSizePtr, R[2]=targetCmd, R[3]=targetBytes).
    ".balign 16\n"
    ".global sm3dl_fast_gr_make_jump_entry\n"
    ".type sm3dl_fast_gr_make_jump_entry, %function\n"
    "sm3dl_fast_gr_make_jump_entry:\n"
    "  ldp  w8, w9, [x21]\n"
    "  ldp  w10, w11, [x21, #8]\n"
    "  and  w12, w8, #4095\n"
    "  cmp  w12, #4072\n"
    "  b.hi .Lgrjmp_slow\n"
    "  and  w13, w9, #4095\n"
    "  cmp  w13, #4092\n"
    "  b.hi .Lgrjmp_slow\n"
    "  sub  w17, w8, #3\n"
    "  sub  w17, w9, w17\n"
    "  cmp  w17, #27\n"
    "  b.lo .Lgrjmp_slow\n"
    "  lsr  x15, x8, #20\n"
    "  ldr  x14, [x22, x15, lsl #3]\n"
    "  cbz  x14, .Lgrjmp_slow\n"
    "  ubfx x15, x8, #12, #8\n"
    "  add  x14, x14, x15, lsl #5\n"
    "  ldr  x15, [x14, #8]\n"
    "  cbz  x15, .Lgrjmp_slow\n"
    "  add  x5, x15, x12\n"
    "  lsr  x15, x9, #20\n"
    "  ldr  x16, [x22, x15, lsl #3]\n"
    "  cbz  x16, .Lgrjmp_slow\n"
    "  ubfx x15, x9, #12, #8\n"
    "  add  x16, x16, x15, lsl #5\n"
    "  ldr  x15, [x16, #8]\n"
    "  cbz  x15, .Lgrjmp_slow\n"
    "  add  x6, x15, x13\n"
    "  ldur x3, [x22, #-32]\n"
    "  adds x15, x3, #1\n"
    "  b.eq .Lgrjmp_slow\n"
    "  lsr  w0, w11, #3\n"
    "  movz w1, #0x0238\n"
    "  movk w1, #0x804F, lsl #16\n"
    "  stp  w0, w1, [x5]\n"
    "  add  w2, w8, #8\n"
    "  str  w2, [x6]\n"
    "  SM3DL_FAST_VA2PA_SHR3 w10, w0, w1, w17\n"
    "  stp  wzr, w0, [x5, #8]\n"
    "  add  w7, w8, #24\n"
    "  SM3DL_FAST_VA2PA_SHR3 w7, w0, w1, w17\n"
    "  mov  w1, #1\n"
    "  stp  w0, w1, [x5, #16]\n"
    "  str  w7, [x21]\n"
    "  mov  x3, x15\n"
    "  stur x3, [x22, #-32]\n"
    "  str  x3, [x14, #16]\n"
    "  str  x3, [x16, #16]\n"
    "  b    .Lfast_libc_leaf_ret\n"
    "SM3DL_FAST_SLOW_TRAMP .Lgrjmp_slow, sm3dl_native_gr_make_jump_fast_c\n"
    ".size sm3dl_fast_gr_make_jump_entry, .-sm3dl_fast_gr_make_jump_entry\n"
    // Pure-leaf single-page CTR CommandBufferJumpHelper::Put (R[0]=this, R[1]=targetCmd, R[2]=targetBytes).
    ".balign 16\n"
    ".global sm3dl_fast_gr_jump_helper_put_entry\n"
    ".type sm3dl_fast_gr_jump_helper_put_entry, %function\n"
    "sm3dl_fast_gr_jump_helper_put_entry:\n"
    "  ldp  w8, w9, [x21]\n"
    "  cbz  w9, .Lfast_libc_leaf_ret\n"
    "  ldr  w10, [x21, #8]\n"
    "  and  w11, w8, #4095\n"
    "  cmp  w11, #4076\n"
    "  b.hi .Lgrput_slow\n"
    "  lsr  x15, x8, #20\n"
    "  ldr  x14, [x22, x15, lsl #3]\n"
    "  cbz  x14, .Lgrput_slow\n"
    "  ubfx x15, x8, #12, #8\n"
    "  add  x14, x14, x15, lsl #5\n"
    "  ldr  x15, [x14, #8]\n"
    "  cbz  x15, .Lgrput_slow\n"
    "  add  x5, x15, x11\n"
    "  ldr  w12, [x5]\n"
    "  ldp  w13, w6, [x5, #8]\n"
    "  sub  w0, w12, w13\n"
    "  bic  w0, w0, #3\n"
    "  add  w0, w0, #24\n"
    "  and  w0, w0, #15\n"
    "  mov  w1, #0\n"
    "  cbz  w0, 80f\n"
    "  lsr  w0, w0, #2\n"
    "  mov  w1, #4\n"
    "  sub  w1, w1, w0\n"
    "80:\n"
    "  lsl  w0, w1, #2\n"
    "  add  w2, w0, #24\n"
    "  and  w11, w12, #4095\n"
    "  add  w17, w11, w2\n"
    "  cmp  w17, #4096\n"
    "  b.hi .Lgrput_slow\n"
    "  sub  w17, w12, w8\n"
    "  cmp  w17, #20\n"
    "  b.lo .Lgrput_slow\n"
    "  sub  w17, w8, w12\n"
    "  cmp  w17, w2\n"
    "  b.lo .Lgrput_slow\n"
    "  lsr  x15, x12, #20\n"
    "  ldr  x16, [x22, x15, lsl #3]\n"
    "  cbz  x16, .Lgrput_slow\n"
    "  ubfx x15, x12, #12, #8\n"
    "  add  x16, x16, x15, lsl #5\n"
    "  ldr  x15, [x16, #8]\n"
    "  cbz  x15, .Lgrput_slow\n"
    "  add  x7, x15, x11\n"
    "  mov  x17, #0\n"
    "  cbz  w6, 81f\n"
    "  sub  w11, w8, #3\n"
    "  sub  w11, w6, w11\n"
    "  cmp  w11, #23\n"
    "  b.lo .Lgrput_slow\n"
    "  sub  w11, w6, w12\n"
    "  cmp  w11, w2\n"
    "  b.lo .Lgrput_slow\n"
    "  sub  w11, w12, w6\n"
    "  cmp  w11, #4\n"
    "  b.lo .Lgrput_slow\n"
    "  and  w11, w6, #4095\n"
    "  cmp  w11, #4092\n"
    "  b.hi .Lgrput_slow\n"
    "  lsr  x15, x6, #20\n"
    "  ldr  x17, [x22, x15, lsl #3]\n"
    "  cbz  x17, .Lgrput_slow\n"
    "  ubfx x15, x6, #12, #8\n"
    "  add  x17, x17, x15, lsl #5\n"
    "  ldr  x15, [x17, #8]\n"
    "  cbz  x15, .Lgrput_slow\n"
    "  add  x2, x15, x11\n"
    "81:\n"
    "  ldur x3, [x22, #-32]\n"
    "  adds x15, x3, #1\n"
    "  b.eq .Lgrput_slow\n"
    "  cbz  w1, 83f\n"
    "  str  wzr, [x7]\n"
    "  cmp  w1, #1\n"
    "  b.eq 82f\n"
    "  str  wzr, [x7, #4]\n"
    "  cmp  w1, #2\n"
    "  b.eq 82f\n"
    "  str  wzr, [x7, #8]\n"
    "  cmp  w1, #3\n"
    "  b.eq 82f\n"
    "  str  wzr, [x7, #12]\n"
    "82:\n"
    "  add  x7, x7, x0\n"
    "  add  w12, w12, w0\n"
    "83:\n"
    "  lsr  w0, w10, #3\n"
    "  movz w1, #0x0238\n"
    "  movk w1, #0x804F, lsl #16\n"
    "  stp  w0, w1, [x7]\n"
    "  SM3DL_FAST_VA2PA_SHR3 w9, w0, w1, w11\n"
    "  stp  wzr, w0, [x7, #8]\n"
    "  add  w9, w12, #24\n"
    "  SM3DL_FAST_VA2PA_SHR3 w9, w0, w1, w11\n"
    "  mov  w1, #1\n"
    "  stp  w0, w1, [x7, #16]\n"
    "  cbz  x17, 84f\n"
    "  sub  w0, w9, w13\n"
    "  lsr  w0, w0, #3\n"
    "  str  w0, [x2]\n"
    "  str  x15, [x17, #16]\n"
    "84:\n"
    "  str  w9, [x5]\n"
    "  add  w0, w12, #8\n"
    "  stp  w9, w0, [x5, #8]\n"
    "  ldr  w0, [x5, #16]\n"
    "  cbnz w0, 85f\n"
    "  ldr  w0, [x5, #4]\n"
    "  sub  w9, w9, w0\n"
    "  bic  w9, w9, #3\n"
    "  str  w9, [x5, #16]\n"
    "85:\n"
    "  str  w9, [x21]\n"
    "  mov  x3, x15\n"
    "  stur x3, [x22, #-32]\n"
    "  str  x3, [x14, #16]\n"
    "  str  x3, [x16, #16]\n"
    "  b    .Lfast_libc_leaf_ret\n"
    "SM3DL_FAST_SLOW_TRAMP .Lgrput_slow, sm3dl_native_gr_jump_helper_put_fast_c\n"
    ".size sm3dl_fast_gr_jump_helper_put_entry, .-sm3dl_fast_gr_jump_helper_put_entry\n"
    // Pure-leaf single-page CTR Uniform::MakeLoadCommand (R[1]=cmd, R[2]=src, R[3]=startReg, [SP]=vec4Count).
    ".balign 16\n"
    ".global sm3dl_fast_gr_uniform_load_entry\n"
    ".type sm3dl_fast_gr_uniform_load_entry, %function\n"
    "sm3dl_fast_gr_uniform_load_entry:\n"
    "  ldp  w8, w9, [x21, #4]\n"
    "  ldr  w10, [x21, #12]\n"
    "  ldr  w11, [x21, #52]\n"
    "  and  w12, w11, #4095\n"
    "  cmp  w12, #4092\n"
    "  b.hi .Lgruni_slow\n"
    "  ldur x16, [x22, #-8]\n"
    "  lsr  x15, x11, #12\n"
    "  ldr  x15, [x16, x15, lsl #3]\n"
    "  cbz  x15, .Lgruni_slow\n"
    "  ldr  w12, [x15, x11]\n"
    "  cbz  w12, .Lgruni_slow\n"
    "  cmp  w12, #64\n"
    "  b.hi .Lgruni_slow\n"
    "  lsl  w13, w12, #4\n"
    "  add  w5, w13, #16\n"
    "  and  w0, w9, #4095\n"
    "  add  w0, w0, w13\n"
    "  cmp  w0, #4096\n"
    "  b.hi .Lgruni_slow\n"
    "  and  w11, w8, #4095\n"
    "  add  w0, w11, w5\n"
    "  cmp  w0, #4096\n"
    "  b.hi .Lgruni_slow\n"
    "  sub  w0, w9, w8\n"
    "  cmp  w0, w5\n"
    "  b.lo .Lgruni_slow\n"
    "  sub  w0, w8, w9\n"
    "  cmp  w0, w13\n"
    "  b.lo .Lgruni_slow\n"
    "  lsr  x15, x9, #12\n"
    "  ldr  x15, [x16, x15, lsl #3]\n"
    "  cbz  x15, .Lgruni_slow\n"
    "  add  x9, x15, x9\n"
    "  lsr  x15, x8, #20\n"
    "  ldr  x14, [x22, x15, lsl #3]\n"
    "  cbz  x14, .Lgruni_slow\n"
    "  ubfx x15, x8, #12, #8\n"
    "  add  x14, x14, x15, lsl #5\n"
    "  ldr  x15, [x14, #8]\n"
    "  cbz  x15, .Lgruni_slow\n"
    "  add  x6, x15, x11\n"
    "  ldur x3, [x22, #-32]\n"
    "  adds x15, x3, #1\n"
    "  b.eq .Lgruni_slow\n"
    "  and  w10, w10, #0xFF\n"
    "  orr  w10, w10, #0x80000000\n"
    "  movz w0, #0x02C0\n"
    "  movk w0, #0x000F, lsl #16\n"
    "  stp  w10, w0, [x6]\n"
    "  ldr  w1, [x9], #4\n"
    "  orr  w0, w0, #1\n"
    "  lsl  w2, w12, #22\n"
    "  sub  w2, w2, #0x100, lsl #12\n"
    "  orr  w0, w0, w2\n"
    "  stp  w1, w0, [x6, #8]\n"
    "  add  x7, x6, #16\n"
    "  subs w12, w12, #1\n"
    "  b.eq 87f\n"
    "86:\n"
    "  ldr  q0, [x9], #16\n"
    "  str  q0, [x7], #16\n"
    "  subs w12, w12, #1\n"
    "  b.ne 86b\n"
    "87:\n"
    "  ldr  x0, [x9]\n"
    "  ldr  w1, [x9, #8]\n"
    "  str  x0, [x7]\n"
    "  stp  w1, wzr, [x7, #8]\n"
    "  add  w8, w8, w5\n"
    "  str  w8, [x21]\n"
    "  mov  x3, x15\n"
    "  stur x3, [x22, #-32]\n"
    "  str  x3, [x14, #16]\n"
    "  b    .Lfast_libc_leaf_ret\n"
    "SM3DL_FAST_SLOW_TRAMP .Lgruni_slow, sm3dl_native_gr_uniform_load_fast_c\n"
    ".size sm3dl_fast_gr_uniform_load_entry, .-sm3dl_fast_gr_uniform_load_entry\n"
    // Pure-leaf single-page CTR OS CriticalSection::Enter (R[0]=cs).
    // Handles recursive and uncontended locks without touching the guest stack;
    // falls back to C for contended locks (branching to SimpleLock::Lock),
    // mid-function resumes (w0 != 0), cross-page, or watched pages.
    ".balign 16\n"
    ".global sm3dl_fast_critsec_enter_entry\n"
    ".type sm3dl_fast_critsec_enter_entry, %function\n"
    "sm3dl_fast_critsec_enter_entry:\n"
    "  cbnz w0, .Lcsent_slow\n"
    "  ldr  w8, [x21]\n"
    "  and  w11, w8, #4095\n"
    "  cmp  w11, #4084\n"
    "  b.hi .Lcsent_slow\n"
    "  lsr  x15, x8, #20\n"
    "  ldr  x14, [x22, x15, lsl #3]\n"
    "  cbz  x14, .Lcsent_slow\n"
    "  ubfx x15, x8, #12, #8\n"
    "  add  x14, x14, x15, lsl #5\n"
    "  ldr  x15, [x14, #8]\n"
    "  cbz  x15, .Lcsent_slow\n"
    "  add  x5, x15, x11\n"
    "  ldur x3, [x22, #-32]\n"
    "  adds x15, x3, #1\n"
    "  b.eq .Lcsent_slow\n"
    "  ldr  w9, [x23, #72]\n"
    "  ldp  w10, w11, [x5, #4]\n"
    "  cmp  w9, w10\n"
    "  b.eq 93f\n"
    "  ldr  w12, [x5]\n"
    "  cmp  w12, #0\n"
    "  b.le .Lcsent_slow\n"
    "  neg  w12, w12\n"
    "  add  w11, w11, #1\n"
    "  str  w12, [x5]\n"
    "  stp  w9, w11, [x5, #4]\n"
    "  str  wzr, [x23, #204]\n"
    "  str  xzr, [x23, #208]\n"
    "  strh wzr, [x23, #216]\n"
    "  str  w11, [x21]\n"
    "  mov  x3, x15\n"
    "  stur x3, [x22, #-32]\n"
    "  str  x3, [x14, #16]\n"
    "  b    .Lfast_libc_leaf_ret\n"
    "93:\n"
    "  add  w11, w11, #1\n"
    "  str  w11, [x5, #8]\n"
    "  str  w11, [x21]\n"
    "  mov  x3, x15\n"
    "  stur x3, [x22, #-32]\n"
    "  str  x3, [x14, #16]\n"
    "  b    .Lfast_libc_leaf_ret\n"
    ".Lcsent_slow:\n"
    "  stp  x29, x30, [sp, #-32]!\n"
    "  mov  x29, sp\n"
    "  str  x4, [sp, #16]\n"
    "  mov  w4, w3\n"
    "  mov  w3, w0\n"
    "  mov  x0, x23\n"
    "  mov  x1, x20\n"
    "  mov  x2, x21\n"
    "  bl   sm3dl_native_critsec_enter_fast_c\n"
    "  ldr  x4, [sp, #16]\n"
    "  cbz  w4, 94f\n"
    "  sub  w4, w4, #1\n"
    "94:\n"
    "  ldur x3, [x22, #-32]\n"
    "  ldp  x29, x30, [sp], #32\n"
    "  ret\n"
    ".size sm3dl_fast_critsec_enter_entry, .-sm3dl_fast_critsec_enter_entry\n"
    // Pure-leaf single-page CTR OS CriticalSection::Leave (R[0]=cs).
    // Handles recursive and uncontended final unlocks inline; falls back to C
    // when waiters are queued (-lock > 1, branching to SimpleLock::Unlock),
    // on mid-function resumes (w0 != 0), cross-page, or watched pages.
    ".balign 16\n"
    ".global sm3dl_fast_critsec_leave_entry\n"
    ".type sm3dl_fast_critsec_leave_entry, %function\n"
    "sm3dl_fast_critsec_leave_entry:\n"
    "  cbnz w0, .Lcslev_slow\n"
    "  ldr  w8, [x21]\n"
    "  and  w11, w8, #4095\n"
    "  cmp  w11, #4084\n"
    "  b.hi .Lcslev_slow\n"
    "  lsr  x15, x8, #20\n"
    "  ldr  x14, [x22, x15, lsl #3]\n"
    "  cbz  x14, .Lcslev_slow\n"
    "  ubfx x15, x8, #12, #8\n"
    "  add  x14, x14, x15, lsl #5\n"
    "  ldr  x15, [x14, #8]\n"
    "  cbz  x15, .Lcslev_slow\n"
    "  add  x5, x15, x11\n"
    "  ldur x3, [x22, #-32]\n"
    "  adds x15, x3, #1\n"
    "  b.eq .Lcslev_slow\n"
    "  ldr  w11, [x5, #8]\n"
    "  subs w11, w11, #1\n"
    "  b.ne 95f\n"
    "  ldr  w12, [x5]\n"
    "  neg  w12, w12\n"
    "  cmp  w12, #1\n"
    "  b.gt .Lcslev_slow\n"
    "  str  w12, [x5]\n"
    "  stp  wzr, wzr, [x5, #4]\n"
    "  str  wzr, [x23, #204]\n"
    "  str  xzr, [x23, #208]\n"
    "  strh wzr, [x23, #216]\n"
    "  mov  x3, x15\n"
    "  stur x3, [x22, #-32]\n"
    "  str  x3, [x14, #16]\n"
    "  b    .Lfast_libc_leaf_ret\n"
    "95:\n"
    "  str  w11, [x5, #8]\n"
    "  mov  x3, x15\n"
    "  stur x3, [x22, #-32]\n"
    "  str  x3, [x14, #16]\n"
    "  b    .Lfast_libc_leaf_ret\n"
    ".Lcslev_slow:\n"
    "  stp  x29, x30, [sp, #-32]!\n"
    "  mov  x29, sp\n"
    "  str  x4, [sp, #16]\n"
    "  mov  w4, w3\n"
    "  mov  w3, w0\n"
    "  mov  x0, x23\n"
    "  mov  x1, x20\n"
    "  mov  x2, x21\n"
    "  bl   sm3dl_native_critsec_leave_fast_c\n"
    "  ldr  x4, [sp, #16]\n"
    "  cbz  w4, 96f\n"
    "  sub  w4, w4, #1\n"
    "96:\n"
    "  ldur x3, [x22, #-32]\n"
    "  ldp  x29, x30, [sp], #32\n"
    "  ret\n"
    ".size sm3dl_fast_critsec_leave_entry, .-sm3dl_fast_critsec_leave_entry\n"
    // Pure-leaf single-page VEC3Scale (R[0]=out, R[1]=in, guest.vfp[0]=scale).
    ".balign 16\n"
    ".global sm3dl_fast_vec3_scale_entry\n"
    ".type sm3dl_fast_vec3_scale_entry, %function\n"
    "sm3dl_fast_vec3_scale_entry:\n"
    "  ldp  w8, w9, [x21]\n"
    "  and  w11, w8, #4095\n"
    "  cmp  w11, #4084\n"
    "  b.hi .Lv3sc_slow\n"
    "  and  w12, w9, #4095\n"
    "  cmp  w12, #4084\n"
    "  b.hi .Lv3sc_slow\n"
    "  ldur x16, [x22, #-8]\n"
    "  lsr  x15, x9, #12\n"
    "  ldr  x15, [x16, x15, lsl #3]\n"
    "  cbz  x15, .Lv3sc_slow\n"
    "  add  x9, x15, x9\n"
    "  lsr  x15, x8, #20\n"
    "  ldr  x14, [x22, x15, lsl #3]\n"
    "  cbz  x14, .Lv3sc_slow\n"
    "  ubfx x15, x8, #12, #8\n"
    "  add  x14, x14, x15, lsl #5\n"
    "  ldr  x15, [x14, #8]\n"
    "  cbz  x15, .Lv3sc_slow\n"
    "  add  x8, x15, x11\n"
    "  ldur x3, [x22, #-32]\n"
    "  adds x15, x3, #1\n"
    "  b.eq .Lv3sc_slow\n"
    "  ldr  s0, [x23, #76]\n"
    "  ldp  s1, s2, [x9]\n"
    "  ldr  s3, [x9, #8]\n"
    "  fmul s4, s1, s0\n"
    "  fmul s5, s2, s0\n"
    "  fmul s6, s3, s0\n"
    "  stp  s4, s5, [x8]\n"
    "  str  s6, [x8, #8]\n"
    "  mov  x3, x15\n"
    "  stur x3, [x22, #-32]\n"
    "  str  x3, [x14, #16]\n"
    "  b    .Lfast_libc_leaf_ret\n"
    ".Lv3sc_slow:\n"
    "  stp  x29, x30, [sp, #-32]!\n"
    "  mov  x29, sp\n"
    "  str  x4, [sp, #16]\n"
    "  mov  x0, x23\n"
    "  mov  x1, x20\n"
    "  mov  x2, x21\n"
    "  bl   sm3dl_native_vec3_scale_fast_c\n"
    "  ldr  x4, [sp, #16]\n"
    "  cbz  w4, 97f\n"
    "  sub  w4, w4, #1\n"
    "97:\n"
    "  ldur x3, [x22, #-32]\n"
    "  ldp  x29, x30, [sp], #32\n"
    "  ret\n"
    ".size sm3dl_fast_vec3_scale_entry, .-sm3dl_fast_vec3_scale_entry\n"
    // Pure-leaf single-page in-place VEC3Normalize (R[0]=v -> guest.vfp[0]=len, non-fused).
    ".balign 16\n"
    ".global sm3dl_fast_vec3_normalize_entry\n"
    ".type sm3dl_fast_vec3_normalize_entry, %function\n"
    "sm3dl_fast_vec3_normalize_entry:\n"
    "  ldr  w8, [x21]\n"
    "  and  w11, w8, #4095\n"
    "  cmp  w11, #4084\n"
    "  b.hi .Lv3nm_slow\n"
    "  lsr  x15, x8, #20\n"
    "  ldr  x14, [x22, x15, lsl #3]\n"
    "  cbz  x14, .Lv3nm_slow\n"
    "  ubfx x15, x8, #12, #8\n"
    "  add  x14, x14, x15, lsl #5\n"
    "  ldr  x15, [x14, #8]\n"
    "  cbz  x15, .Lv3nm_slow\n"
    "  add  x8, x15, x11\n"
    "  ldur x3, [x22, #-32]\n"
    "  adds x15, x3, #1\n"
    "  b.eq .Lv3nm_slow\n"
    "  ldp  s16, s17, [x8]\n"
    "  ldr  s18, [x8, #8]\n"
    "  fmul s1, s16, s16\n"
    "  fmul s2, s17, s17\n"
    "  fadd s1, s1, s2\n"
    "  fmul s2, s18, s18\n"
    "  fadd s1, s1, s2\n"
    "  fsqrt s0, s1\n"
    "  str  s0, [x23, #76]\n"
    "  fcmp s0, #0.0\n"
    "  b.le .Lfast_libc_leaf_ret\n"
    "  fmov s3, #1.0\n"
    "  fdiv s3, s3, s0\n"
    "  fmul s4, s16, s3\n"
    "  fmul s5, s17, s3\n"
    "  fmul s6, s18, s3\n"
    "  stp  s4, s5, [x8]\n"
    "  str  s6, [x8, #8]\n"
    "  mov  x3, x15\n"
    "  stur x3, [x22, #-32]\n"
    "  str  x3, [x14, #16]\n"
    "  b    .Lfast_libc_leaf_ret\n"
    ".Lv3nm_slow:\n"
    "  stp  x29, x30, [sp, #-32]!\n"
    "  mov  x29, sp\n"
    "  str  x4, [sp, #16]\n"
    "  mov  x0, x23\n"
    "  mov  x1, x20\n"
    "  mov  x2, x21\n"
    "  bl   sm3dl_native_vec3_normalize_fast_c\n"
    "  ldr  x4, [sp, #16]\n"
    "  cbz  w4, 98f\n"
    "  sub  w4, w4, #1\n"
    "98:\n"
    "  ldur x3, [x22, #-32]\n"
    "  ldp  x29, x30, [sp], #32\n"
    "  ret\n"
    ".size sm3dl_fast_vec3_normalize_entry, .-sm3dl_fast_vec3_normalize_entry\n"
    // Pure-leaf Thumb CRT __cxa_guard_acquire (R[0]=guard_ptr).
    // Fast path handles initialized (*guard != 0) guards with 1 table read and 0 writes.
    ".balign 16\n"
    ".global sm3dl_fast_cxa_guard_acquire_entry\n"
    ".type sm3dl_fast_cxa_guard_acquire_entry, %function\n"
    "sm3dl_fast_cxa_guard_acquire_entry:\n"
    "  ldr  w8, [x21]\n"
    "  tst  w8, #3\n"
    "  b.ne .Lcxa_slow\n"
    "  ldur x14, [x22, #-8]\n"
    "  lsr  x15, x8, #12\n"
    "  ldr  x14, [x14, x15, lsl #3]\n"
    "  cbz  x14, .Lcxa_slow\n"
    "  ldr  w12, [x14, x8]\n"
    "  cbz  w12, .Lcxa_slow\n"
    "  str  wzr, [x21]\n"
    "  str  w12, [x21, #4]\n"
    "  b    .Lfast_libc_leaf_ret\n"
    "SM3DL_FAST_SLOW_TRAMP .Lcxa_slow, sm3dl_native_cxa_guard_acquire_fast_c\n"
    ".size sm3dl_fast_cxa_guard_acquire_entry, .-sm3dl_fast_cxa_guard_acquire_entry\n"
    // Thumb CRT __aeabi_vec_ctor_nocookie_nodtor (R[0]=arr, R[1]=ctor, R[2]=sz, R[3]=n).
    ".balign 16\n"
    ".global sm3dl_fast_aeabi_vec_ctor_entry\n"
    ".type sm3dl_fast_aeabi_vec_ctor_entry, %function\n"
    "sm3dl_fast_aeabi_vec_ctor_entry:\n"
    "  ldr  w9, [x21, #4]\n"
    "  cbz  w9, .Lfast_libc_leaf_ret\n"
    "  ldr  w10, [x21, #12]\n"
    "  cbz  w10, .Lfast_libc_leaf_ret\n"
    "  stp  x29, x30, [sp, #-16]!\n"
    "  mov  x29, sp\n"
    "  str  w4, [x20, #76]\n"
    "  mov  x0, x23\n"
    "  mov  x1, x20\n"
    "  mov  x2, x21\n"
    "  bl   sm3dl_native_aeabi_vec_ctor_fast_c\n"
    "  ldr  w4, [x20, #76]\n"
    "  ldur x3, [x22, #-32]\n"
    "  ldp  x29, x30, [sp], #16\n"
    "  ret\n"
    ".size sm3dl_fast_aeabi_vec_ctor_entry, .-sm3dl_fast_aeabi_vec_ctor_entry\n"
    // Resume entries for __aeabi_vec_ctor_nocookie_nodtor after mid-array BlockLimit/SVC.
    ".balign 16\n"
    ".global sm3dl_fast_aeabi_vec_ctor_resume_entry\n"
    ".type sm3dl_fast_aeabi_vec_ctor_resume_entry, %function\n"
    "sm3dl_fast_aeabi_vec_ctor_resume_entry:\n"
    "  stp  x29, x30, [sp, #-16]!\n"
    "  mov  x29, sp\n"
    "  str  w4, [x20, #76]\n"
    "  mov  x0, x23\n"
    "  mov  x1, x20\n"
    "  mov  x2, x21\n"
    "  bl   sm3dl_native_aeabi_vec_ctor_resume_fast_c\n"
    "  ldr  w4, [x20, #76]\n"
    "  ldur x3, [x22, #-32]\n"
    "  ldp  x29, x30, [sp], #16\n"
    "  ret\n"
    ".size sm3dl_fast_aeabi_vec_ctor_resume_entry, .-sm3dl_fast_aeabi_vec_ctor_resume_entry\n"
    ".balign 16\n"
    ".global sm3dl_fast_aeabi_vec_ctor_resume_step_entry\n"
    ".type sm3dl_fast_aeabi_vec_ctor_resume_step_entry, %function\n"
    "sm3dl_fast_aeabi_vec_ctor_resume_step_entry:\n"
    "  stp  x29, x30, [sp, #-16]!\n"
    "  mov  x29, sp\n"
    "  str  w4, [x20, #76]\n"
    "  mov  x0, x23\n"
    "  mov  x1, x20\n"
    "  mov  x2, x21\n"
    "  bl   sm3dl_native_aeabi_vec_ctor_resume_step_fast_c\n"
    "  ldr  w4, [x20, #76]\n"
    "  ldur x3, [x22, #-32]\n"
    "  ldp  x29, x30, [sp], #16\n"
    "  ret\n"
    ".size sm3dl_fast_aeabi_vec_ctor_resume_step_entry, .-sm3dl_fast_aeabi_vec_ctor_resume_step_entry\n"
    // Thumb CRT __aeabi_vec_dtor (R[0]=arr, R[1]=dtor, R[2]=sz, R[3]=n -> R[0]=arr-8).
    ".balign 16\n"
    ".global sm3dl_fast_aeabi_vec_dtor_entry\n"
    ".type sm3dl_fast_aeabi_vec_dtor_entry, %function\n"
    "sm3dl_fast_aeabi_vec_dtor_entry:\n"
    "  ldr  w10, [x21, #12]\n"
    "  cbnz w10, 99f\n"
    "  ldr  w8, [x21]\n"
    "  sub  w8, w8, #8\n"
    "  str  w8, [x21]\n"
    "  b    .Lfast_libc_leaf_ret\n"
    "99:\n"
    "  stp  x29, x30, [sp, #-16]!\n"
    "  mov  x29, sp\n"
    "  str  w4, [x20, #76]\n"
    "  mov  x0, x23\n"
    "  mov  x1, x20\n"
    "  mov  x2, x21\n"
    "  bl   sm3dl_native_aeabi_vec_dtor_fast_c\n"
    "  ldr  w4, [x20, #76]\n"
    "  ldur x3, [x22, #-32]\n"
    "  ldp  x29, x30, [sp], #16\n"
    "  ret\n"
    ".size sm3dl_fast_aeabi_vec_dtor_entry, .-sm3dl_fast_aeabi_vec_dtor_entry\n"
    // Resume entries for __aeabi_vec_dtor after mid-array BlockLimit/SVC.
    ".balign 16\n"
    ".global sm3dl_fast_aeabi_vec_dtor_resume_entry\n"
    ".type sm3dl_fast_aeabi_vec_dtor_resume_entry, %function\n"
    "sm3dl_fast_aeabi_vec_dtor_resume_entry:\n"
    "  stp  x29, x30, [sp, #-16]!\n"
    "  mov  x29, sp\n"
    "  str  w4, [x20, #76]\n"
    "  mov  x0, x23\n"
    "  mov  x1, x20\n"
    "  mov  x2, x21\n"
    "  bl   sm3dl_native_aeabi_vec_dtor_resume_fast_c\n"
    "  ldr  w4, [x20, #76]\n"
    "  ldur x3, [x22, #-32]\n"
    "  ldp  x29, x30, [sp], #16\n"
    "  ret\n"
    ".size sm3dl_fast_aeabi_vec_dtor_resume_entry, .-sm3dl_fast_aeabi_vec_dtor_resume_entry\n"
    ".balign 16\n"
    ".global sm3dl_fast_aeabi_vec_dtor_resume_step_entry\n"
    ".type sm3dl_fast_aeabi_vec_dtor_resume_step_entry, %function\n"
    "sm3dl_fast_aeabi_vec_dtor_resume_step_entry:\n"
    "  stp  x29, x30, [sp, #-16]!\n"
    "  mov  x29, sp\n"
    "  str  w4, [x20, #76]\n"
    "  mov  x0, x23\n"
    "  mov  x1, x20\n"
    "  mov  x2, x21\n"
    "  bl   sm3dl_native_aeabi_vec_dtor_resume_step_fast_c\n"
    "  ldr  w4, [x20, #76]\n"
    "  ldur x3, [x22, #-32]\n"
    "  ldp  x29, x30, [sp], #16\n"
    "  ret\n"
    ".size sm3dl_fast_aeabi_vec_dtor_resume_step_entry, .-sm3dl_fast_aeabi_vec_dtor_resume_step_entry\n"
    // Pure-leaf wrapper adding +16 to R[0] before CTR OS CriticalSection::Enter.
    ".balign 16\n"
    ".global sm3dl_fast_critsec_enter_off16_entry\n"
    ".type sm3dl_fast_critsec_enter_off16_entry, %function\n"
    "sm3dl_fast_critsec_enter_off16_entry:\n"
    "  ldr  w8, [x21]\n"
    "  add  w8, w8, #16\n"
    "  str  w8, [x21]\n"
    "  b    sm3dl_fast_critsec_enter_entry\n"
    ".size sm3dl_fast_critsec_enter_off16_entry, .-sm3dl_fast_critsec_enter_off16_entry\n"
    // Pure-leaf single-page MTX34Copy (48 bytes, overlap-safe via 3 NEON loads then stores).
    ".balign 16\n"
    ".global sm3dl_fast_mtx34_copy_entry\n"
    ".type sm3dl_fast_mtx34_copy_entry, %function\n"
    "sm3dl_fast_mtx34_copy_entry:\n"
    "  ldp  w8, w9, [x21]\n"
    "  cmp  w8, w9\n"
    "  b.eq .Lfast_libc_leaf_ret\n"
    "  and  w11, w8, #4095\n"
    "  cmp  w11, #4048\n"
    "  b.hi .Lm34c_slow\n"
    "  and  w12, w9, #4095\n"
    "  cmp  w12, #4048\n"
    "  b.hi .Lm34c_slow\n"
    "  ldur x16, [x22, #-8]\n"
    "  lsr  x15, x9, #12\n"
    "  ldr  x15, [x16, x15, lsl #3]\n"
    "  cbz  x15, .Lm34c_slow\n"
    "  add  x9, x15, x9\n"
    "  lsr  x15, x8, #20\n"
    "  ldr  x14, [x22, x15, lsl #3]\n"
    "  cbz  x14, .Lm34c_slow\n"
    "  ubfx x15, x8, #12, #8\n"
    "  add  x14, x14, x15, lsl #5\n"
    "  ldr  x15, [x14, #8]\n"
    "  cbz  x15, .Lm34c_slow\n"
    "  add  x8, x15, x11\n"
    "  ldur x3, [x22, #-32]\n"
    "  adds x15, x3, #1\n"
    "  b.eq .Lm34c_slow\n"
    "  ldp  q0, q1, [x9]\n"
    "  ldr  q2, [x9, #32]\n"
    "  stp  q0, q1, [x8]\n"
    "  str  q2, [x8, #32]\n"
    "  mov  x3, x15\n"
    "  stur x3, [x22, #-32]\n"
    "  str  x3, [x14, #16]\n"
    "  b    .Lfast_libc_leaf_ret\n"
    "SM3DL_FAST_SLOW_TRAMP .Lm34c_slow, sm3dl_native_mtx34_copy_fast_c\n"
    ".size sm3dl_fast_mtx34_copy_entry, .-sm3dl_fast_mtx34_copy_entry\n"
    // Pure-leaf single-page VEC3DivScalar (R[0]=out, R[1]=in, guest.vfp[0]=s -> a*(1.0f/s)).
    ".balign 16\n"
    ".global sm3dl_fast_vec3_div_scalar_entry\n"
    ".type sm3dl_fast_vec3_div_scalar_entry, %function\n"
    "sm3dl_fast_vec3_div_scalar_entry:\n"
    "  ldp  w8, w9, [x21]\n"
    "  and  w11, w8, #4095\n"
    "  cmp  w11, #4084\n"
    "  b.hi .Lv3ds_slow\n"
    "  and  w12, w9, #4095\n"
    "  cmp  w12, #4084\n"
    "  b.hi .Lv3ds_slow\n"
    "  ldur x16, [x22, #-8]\n"
    "  lsr  x15, x9, #12\n"
    "  ldr  x15, [x16, x15, lsl #3]\n"
    "  cbz  x15, .Lv3ds_slow\n"
    "  add  x9, x15, x9\n"
    "  lsr  x15, x8, #20\n"
    "  ldr  x14, [x22, x15, lsl #3]\n"
    "  cbz  x14, .Lv3ds_slow\n"
    "  ubfx x15, x8, #12, #8\n"
    "  add  x14, x14, x15, lsl #5\n"
    "  ldr  x15, [x14, #8]\n"
    "  cbz  x15, .Lv3ds_slow\n"
    "  add  x8, x15, x11\n"
    "  ldur x3, [x22, #-32]\n"
    "  adds x15, x3, #1\n"
    "  b.eq .Lv3ds_slow\n"
    "  ldr  s0, [x23, #76]\n"
    "  fmov s1, #1.0\n"
    "  fdiv s2, s1, s0\n"
    "  ldp  s3, s4, [x9]\n"
    "  ldr  s5, [x9, #8]\n"
    "  fmul s3, s3, s2\n"
    "  fmul s4, s4, s2\n"
    "  fmul s5, s5, s2\n"
    "  stp  s3, s4, [x8]\n"
    "  str  s5, [x8, #8]\n"
    "  mov  x3, x15\n"
    "  stur x3, [x22, #-32]\n"
    "  str  x3, [x14, #16]\n"
    "  b    .Lfast_libc_leaf_ret\n"
    ".Lv3ds_slow:\n"
    "  stp  x29, x30, [sp, #-32]!\n"
    "  mov  x29, sp\n"
    "  str  x4, [sp, #16]\n"
    "  mov  x0, x23\n"
    "  mov  x1, x20\n"
    "  mov  x2, x21\n"
    "  bl   sm3dl_native_vec3_div_scalar_fast_c\n"
    "  ldr  x4, [sp, #16]\n"
    "  cbz  w4, .Lv3ds_done\n"
    "  sub  w4, w4, #1\n"
    ".Lv3ds_done:\n"
    "  ldur x3, [x22, #-32]\n"
    "  ldp  x29, x30, [sp], #32\n"
    "  ret\n"
    ".size sm3dl_fast_vec3_div_scalar_entry, .-sm3dl_fast_vec3_div_scalar_entry\n"
    // Pure-leaf single-page VEC3MulAdd (R[0]=out, R[1]=a, R[2]=b, guest.vfp[0]=s, non-fused).
    ".balign 16\n"
    ".global sm3dl_fast_vec3_mul_add_entry\n"
    ".type sm3dl_fast_vec3_mul_add_entry, %function\n"
    "sm3dl_fast_vec3_mul_add_entry:\n"
    "  ldp  w8, w9, [x21]\n"
    "  ldr  w10, [x21, #8]\n"
    "  and  w11, w8, #4095\n"
    "  cmp  w11, #4084\n"
    "  b.hi .Lv3ma_slow\n"
    "  and  w12, w9, #4095\n"
    "  cmp  w12, #4084\n"
    "  b.hi .Lv3ma_slow\n"
    "  and  w13, w10, #4095\n"
    "  cmp  w13, #4084\n"
    "  b.hi .Lv3ma_slow\n"
    "  ldur x16, [x22, #-8]\n"
    "  lsr  x15, x9, #12\n"
    "  ldr  x15, [x16, x15, lsl #3]\n"
    "  cbz  x15, .Lv3ma_slow\n"
    "  add  x9, x15, x9\n"
    "  lsr  x15, x10, #12\n"
    "  ldr  x15, [x16, x15, lsl #3]\n"
    "  cbz  x15, .Lv3ma_slow\n"
    "  add  x10, x15, x10\n"
    "  lsr  x15, x8, #20\n"
    "  ldr  x14, [x22, x15, lsl #3]\n"
    "  cbz  x14, .Lv3ma_slow\n"
    "  ubfx x15, x8, #12, #8\n"
    "  add  x14, x14, x15, lsl #5\n"
    "  ldr  x15, [x14, #8]\n"
    "  cbz  x15, .Lv3ma_slow\n"
    "  add  x8, x15, x11\n"
    "  ldur x3, [x22, #-32]\n"
    "  adds x15, x3, #1\n"
    "  b.eq .Lv3ma_slow\n"
    "  ldr  s0, [x23, #76]\n"
    "  ldp  s1, s2, [x9]\n"
    "  ldr  s3, [x9, #8]\n"
    "  ldp  s4, s5, [x10]\n"
    "  ldr  s6, [x10, #8]\n"
    "  fmul s1, s1, s0\n"
    "  fmul s2, s2, s0\n"
    "  fmul s3, s3, s0\n"
    "  fadd s4, s4, s1\n"
    "  fadd s5, s5, s2\n"
    "  fadd s6, s6, s3\n"
    "  stp  s4, s5, [x8]\n"
    "  str  s6, [x8, #8]\n"
    "  mov  x3, x15\n"
    "  stur x3, [x22, #-32]\n"
    "  str  x3, [x14, #16]\n"
    "  b    .Lfast_libc_leaf_ret\n"
    ".Lv3ma_slow:\n"
    "  stp  x29, x30, [sp, #-32]!\n"
    "  mov  x29, sp\n"
    "  str  x4, [sp, #16]\n"
    "  mov  x0, x23\n"
    "  mov  x1, x20\n"
    "  mov  x2, x21\n"
    "  bl   sm3dl_native_vec3_mul_add_fast_c\n"
    "  ldr  x4, [sp, #16]\n"
    "  cbz  w4, .Lv3ma_done\n"
    "  sub  w4, w4, #1\n"
    ".Lv3ma_done:\n"
    "  ldur x3, [x22, #-32]\n"
    "  ldp  x29, x30, [sp], #32\n"
    "  ret\n"
    ".size sm3dl_fast_vec3_mul_add_entry, .-sm3dl_fast_vec3_mul_add_entry\n"
    // Pure-leaf single-page VEC3Cross (R[0]=out, R[1]=a, R[2]=b, non-fused).
    ".balign 16\n"
    ".global sm3dl_fast_vec3_cross_entry\n"
    ".type sm3dl_fast_vec3_cross_entry, %function\n"
    "sm3dl_fast_vec3_cross_entry:\n"
    "  ldp  w8, w9, [x21]\n"
    "  ldr  w10, [x21, #8]\n"
    "  and  w11, w8, #4095\n"
    "  cmp  w11, #4084\n"
    "  b.hi .Lv3cr_slow\n"
    "  and  w12, w9, #4095\n"
    "  cmp  w12, #4084\n"
    "  b.hi .Lv3cr_slow\n"
    "  and  w13, w10, #4095\n"
    "  cmp  w13, #4084\n"
    "  b.hi .Lv3cr_slow\n"
    "  ldur x16, [x22, #-8]\n"
    "  lsr  x15, x9, #12\n"
    "  ldr  x15, [x16, x15, lsl #3]\n"
    "  cbz  x15, .Lv3cr_slow\n"
    "  add  x9, x15, x9\n"
    "  lsr  x15, x10, #12\n"
    "  ldr  x15, [x16, x15, lsl #3]\n"
    "  cbz  x15, .Lv3cr_slow\n"
    "  add  x10, x15, x10\n"
    "  lsr  x15, x8, #20\n"
    "  ldr  x14, [x22, x15, lsl #3]\n"
    "  cbz  x14, .Lv3cr_slow\n"
    "  ubfx x15, x8, #12, #8\n"
    "  add  x14, x14, x15, lsl #5\n"
    "  ldr  x15, [x14, #8]\n"
    "  cbz  x15, .Lv3cr_slow\n"
    "  add  x8, x15, x11\n"
    "  ldur x3, [x22, #-32]\n"
    "  adds x15, x3, #1\n"
    "  b.eq .Lv3cr_slow\n"
    "  ldp  s0, s1, [x9]\n"
    "  ldr  s2, [x9, #8]\n"
    "  ldp  s3, s4, [x10]\n"
    "  ldr  s5, [x10, #8]\n"
    "  fmul s6, s1, s5\n"
    "  fmul s16, s2, s4\n"
    "  fsub s6, s6, s16\n"
    "  fmul s7, s2, s3\n"
    "  fmul s17, s0, s5\n"
    "  fsub s7, s7, s17\n"
    "  fmul s18, s0, s4\n"
    "  fmul s19, s1, s3\n"
    "  fsub s18, s18, s19\n"
    "  stp  s6, s7, [x8]\n"
    "  str  s18, [x8, #8]\n"
    "  mov  x3, x15\n"
    "  stur x3, [x22, #-32]\n"
    "  str  x3, [x14, #16]\n"
    "  b    .Lfast_libc_leaf_ret\n"
    "SM3DL_FAST_SLOW_TRAMP .Lv3cr_slow, sm3dl_native_vec3_cross_fast_c\n"
    ".size sm3dl_fast_vec3_cross_entry, .-sm3dl_fast_vec3_cross_entry\n"
    // Pure-leaf Thumb CRT null-or-zero check: return (r0 == 0 || *r0 == 0) ? 1 : 0.
    ".balign 16\n"
    ".global sm3dl_fast_thumb_ptr_null_or_zero_entry\n"
    ".type sm3dl_fast_thumb_ptr_null_or_zero_entry, %function\n"
    "sm3dl_fast_thumb_ptr_null_or_zero_entry:\n"
    "  ldr  w8, [x21]\n"
    "  cbz  w8, .Ltpnz_one\n"
    "  and  w11, w8, #4095\n"
    "  cmp  w11, #4092\n"
    "  b.hi .Ltpnz_slow\n"
    "  ldur x14, [x22, #-8]\n"
    "  lsr  x15, x8, #12\n"
    "  ldr  x14, [x14, x15, lsl #3]\n"
    "  cbz  x14, .Ltpnz_slow\n"
    "  ldr  w12, [x14, x8]\n"
    "  cbz  w12, .Ltpnz_one\n"
    "  str  wzr, [x21]\n"
    "  b    .Lfast_libc_leaf_ret\n"
    ".Ltpnz_one:\n"
    "  mov  w12, #1\n"
    "  str  w12, [x21]\n"
    "  b    .Lfast_libc_leaf_ret\n"
    "SM3DL_FAST_SLOW_TRAMP .Ltpnz_slow, sm3dl_native_thumb_ptr_null_or_zero_fast_c\n"
    ".size sm3dl_fast_thumb_ptr_null_or_zero_entry, .-sm3dl_fast_thumb_ptr_null_or_zero_entry\n"
    // Pure-leaf single-page Thumb CRT memcmp (R[0]=a, R[1]=b, R[2]=n -> R[0]=diff).
    ".balign 16\n"
    ".global sm3dl_fast_thumb_memcmp_entry\n"
    ".type sm3dl_fast_thumb_memcmp_entry, %function\n"
    "sm3dl_fast_thumb_memcmp_entry:\n"
    "  ldp  w8, w9, [x21]\n"
    "  ldr  w10, [x21, #8]\n"
    "  cbz  w10, .Ltmcmp_zero\n"
    "  and  w11, w8, #4095\n"
    "  add  x11, x11, x10\n"
    "  cmp  x11, #4096\n"
    "  b.hi .Ltmcmp_slow\n"
    "  and  w12, w9, #4095\n"
    "  add  x12, x12, x10\n"
    "  cmp  x12, #4096\n"
    "  b.hi .Ltmcmp_slow\n"
    "  ldur x16, [x22, #-8]\n"
    "  lsr  x15, x8, #12\n"
    "  ldr  x15, [x16, x15, lsl #3]\n"
    "  cbz  x15, .Ltmcmp_slow\n"
    "  add  x8, x15, x8\n"
    "  lsr  x15, x9, #12\n"
    "  ldr  x15, [x16, x15, lsl #3]\n"
    "  cbz  x15, .Ltmcmp_slow\n"
    "  add  x9, x15, x9\n"
    "  mov  x11, #0\n"
    ".Ltmcmp_qloop:\n"
    "  sub  x12, x10, x11\n"
    "  cmp  x12, #8\n"
    "  b.lo .Ltmcmp_bloop\n"
    "  ldr  x13, [x8, x11]\n"
    "  ldr  x14, [x9, x11]\n"
    "  cmp  x13, x14\n"
    "  b.ne .Ltmcmp_bloop\n"
    "  add  x11, x11, #8\n"
    "  b    .Ltmcmp_qloop\n"
    ".Ltmcmp_bloop:\n"
    "  cmp  x11, x10\n"
    "  b.hs .Ltmcmp_zero\n"
    "  ldrb w13, [x8, x11]\n"
    "  ldrb w14, [x9, x11]\n"
    "  subs w13, w13, w14\n"
    "  b.ne .Ltmcmp_ret\n"
    "  add  x11, x11, #1\n"
    "  b    .Ltmcmp_bloop\n"
    ".Ltmcmp_zero:\n"
    "  mov  w13, #0\n"
    ".Ltmcmp_ret:\n"
    "  str  w13, [x21]\n"
    "  b    .Lfast_libc_leaf_ret\n"
    "SM3DL_FAST_SLOW_TRAMP .Ltmcmp_slow, sm3dl_native_thumb_memcmp_fast_c\n"
    ".size sm3dl_fast_thumb_memcmp_entry, .-sm3dl_fast_thumb_memcmp_entry\n"
    // Pure-leaf single-page Thumb CRT wcslen (R[0]=utf16_str -> R[0]=len).
    ".balign 16\n"
    ".global sm3dl_fast_thumb_wcslen_entry\n"
    ".type sm3dl_fast_thumb_wcslen_entry, %function\n"
    "sm3dl_fast_thumb_wcslen_entry:\n"
    "  ldr  w8, [x21]\n"
    "  tst  w8, #1\n"
    "  b.ne .Ltwlen_slow\n"
    "  ldur x16, [x22, #-8]\n"
    "  lsr  x15, x8, #12\n"
    "  ldr  x15, [x16, x15, lsl #3]\n"
    "  cbz  x15, .Ltwlen_slow\n"
    "  and  w11, w8, #4095\n"
    "  mov  w12, #4096\n"
    "  sub  w12, w12, w11\n"
    "  lsr  w12, w12, #1\n"
    "  add  x9, x15, x8\n"
    "  mov  w10, #0\n"
    ".Ltwlen_loop:\n"
    "  cmp  w10, w12\n"
    "  b.hs .Ltwlen_slow\n"
    "  ldrh w13, [x9, x10, lsl #1]\n"
    "  cbz  w13, .Ltwlen_done\n"
    "  add  w10, w10, #1\n"
    "  b    .Ltwlen_loop\n"
    ".Ltwlen_done:\n"
    "  str  w10, [x21]\n"
    "  b    .Lfast_libc_leaf_ret\n"
    "SM3DL_FAST_SLOW_TRAMP .Ltwlen_slow, sm3dl_native_thumb_wcslen_fast_c\n"
    ".size sm3dl_fast_thumb_wcslen_entry, .-sm3dl_fast_thumb_wcslen_entry\n"
    // Pure-leaf single-page Thumb CRT wcsncmp (R[0]=a, R[1]=b, R[2]=n -> R[0]=diff).
    ".balign 16\n"
    ".global sm3dl_fast_thumb_wcsncmp_entry\n"
    ".type sm3dl_fast_thumb_wcsncmp_entry, %function\n"
    "sm3dl_fast_thumb_wcsncmp_entry:\n"
    "  ldp  w8, w9, [x21]\n"
    "  ldr  w10, [x21, #8]\n"
    "  cbz  w10, .Ltwncmp_zero\n"
    "  orr  w11, w8, w9\n"
    "  tst  w11, #1\n"
    "  b.ne .Ltwncmp_slow\n"
    "  ldur x16, [x22, #-8]\n"
    "  lsr  x15, x8, #12\n"
    "  ldr  x15, [x16, x15, lsl #3]\n"
    "  cbz  x15, .Ltwncmp_slow\n"
    "  add  x13, x15, x8\n"
    "  lsr  x15, x9, #12\n"
    "  ldr  x15, [x16, x15, lsl #3]\n"
    "  cbz  x15, .Ltwncmp_slow\n"
    "  add  x14, x15, x9\n"
    "  and  w11, w8, #4095\n"
    "  mov  w12, #4096\n"
    "  sub  w11, w12, w11\n"
    "  and  w15, w9, #4095\n"
    "  sub  w12, w12, w15\n"
    "  cmp  w11, w12\n"
    "  csel w11, w11, w12, lo\n"
    "  lsr  w11, w11, #1\n"
    "  mov  w12, #0\n"
    ".Ltwncmp_loop:\n"
    "  cmp  w12, w10\n"
    "  b.hs .Ltwncmp_zero\n"
    "  cmp  w12, w11\n"
    "  b.hs .Ltwncmp_slow\n"
    "  ldrh w15, [x13, x12, lsl #1]\n"
    "  ldrh w16, [x14, x12, lsl #1]\n"
    "  cbz  w15, .Ltwncmp_diff\n"
    "  cmp  w15, w16\n"
    "  b.ne .Ltwncmp_diff\n"
    "  add  w12, w12, #1\n"
    "  b    .Ltwncmp_loop\n"
    ".Ltwncmp_diff:\n"
    "  sub  w15, w15, w16\n"
    "  str  w15, [x21]\n"
    "  b    .Lfast_libc_leaf_ret\n"
    ".Ltwncmp_zero:\n"
    "  str  wzr, [x21]\n"
    "  b    .Lfast_libc_leaf_ret\n"
    "SM3DL_FAST_SLOW_TRAMP .Ltwncmp_slow, sm3dl_native_thumb_wcsncmp_fast_c\n"
    ".size sm3dl_fast_thumb_wcsncmp_entry, .-sm3dl_fast_thumb_wcsncmp_entry\n"
    // Thumb CRT vsnprintf(dst, size, fmt, ap) -> host-native C99 fast path with exact fallback.
    ".balign 16\n"
    ".global sm3dl_fast_thumb_vsnprintf_entry\n"
    ".type sm3dl_fast_thumb_vsnprintf_entry, %function\n"
    "sm3dl_fast_thumb_vsnprintf_entry:\n"
    "SM3DL_FAST_SLOW_TRAMP .Ltvsnp_body, sm3dl_native_thumb_vsnprintf_fast_c\n"
    ".size sm3dl_fast_thumb_vsnprintf_entry, .-sm3dl_fast_thumb_vsnprintf_entry\n"
    // Thumb CRT vswprintf(dst, count, fmt, ap) -> host-native UTF-16 C99 fast path.
    ".balign 16\n"
    ".global sm3dl_fast_thumb_vswprintf_entry\n"
    ".type sm3dl_fast_thumb_vswprintf_entry, %function\n"
    "sm3dl_fast_thumb_vswprintf_entry:\n"
    "SM3DL_FAST_SLOW_TRAMP .Ltvswp_body, sm3dl_native_thumb_vswprintf_fast_c\n"
    ".size sm3dl_fast_thumb_vswprintf_entry, .-sm3dl_fast_thumb_vswprintf_entry\n"
    // Thumb CRT mbrlen(s, n, ps) -> host-native RVCT single-byte-locale fast path.
    ".balign 16\n"
    ".global sm3dl_fast_thumb_mbrlen_entry\n"
    ".type sm3dl_fast_thumb_mbrlen_entry, %function\n"
    "sm3dl_fast_thumb_mbrlen_entry:\n"
    "SM3DL_FAST_SLOW_TRAMP .Ltmbrlen_body, sm3dl_native_thumb_mbrlen_fast_c\n"
    ".size sm3dl_fast_thumb_mbrlen_entry, .-sm3dl_fast_thumb_mbrlen_entry\n"
    // Thumb CRT mbrtowc(pwc, s, n, ps) -> host-native RVCT single-byte-locale fast path.
    ".balign 16\n"
    ".global sm3dl_fast_thumb_mbrtowc_entry\n"
    ".type sm3dl_fast_thumb_mbrtowc_entry, %function\n"
    "sm3dl_fast_thumb_mbrtowc_entry:\n"
    "SM3DL_FAST_SLOW_TRAMP .Ltmbrtowc_body, sm3dl_native_thumb_mbrtowc_fast_c\n"
    ".size sm3dl_fast_thumb_mbrtowc_entry, .-sm3dl_fast_thumb_mbrtowc_entry\n"
    // Pure-leaf single-page MTX33Copy (36 bytes, overlap-safe).
    ".balign 16\n"
    ".global sm3dl_fast_mtx33_copy_entry\n"
    ".type sm3dl_fast_mtx33_copy_entry, %function\n"
    "sm3dl_fast_mtx33_copy_entry:\n"
    "  ldp  w8, w9, [x21]\n"
    "  cmp  w8, w9\n"
    "  b.eq .Lfast_libc_leaf_ret\n"
    "  and  w11, w8, #4095\n"
    "  cmp  w11, #4060\n"
    "  b.hi .Lm33c_slow\n"
    "  and  w12, w9, #4095\n"
    "  cmp  w12, #4060\n"
    "  b.hi .Lm33c_slow\n"
    "  ldur x16, [x22, #-8]\n"
    "  lsr  x15, x9, #12\n"
    "  ldr  x15, [x16, x15, lsl #3]\n"
    "  cbz  x15, .Lm33c_slow\n"
    "  add  x15, x15, x9\n"
    "  lsr  x13, x8, #20\n"
    "  ldr  x14, [x22, x13, lsl #3]\n"
    "  cbz  x14, .Lm33c_slow\n"
    "  ubfx x13, x8, #12, #8\n"
    "  add  x14, x14, x13, lsl #5\n"
    "  ldr  x13, [x14, #8]\n"
    "  cbz  x13, .Lm33c_slow\n"
    "  add  x8, x13, x11\n"
    "  ldur x3, [x22, #-32]\n"
    "  adds x13, x3, #1\n"
    "  b.eq .Lm33c_slow\n"
    "  ldp  q0, q1, [x15]\n"
    "  ldr  w10, [x15, #32]\n"
    "  stp  q0, q1, [x8]\n"
    "  str  w10, [x8, #32]\n"
    "  mov  x3, x13\n"
    "  stur x3, [x22, #-32]\n"
    "  str  x3, [x14, #16]\n"
    "  b    .Lfast_libc_leaf_ret\n"
    "SM3DL_FAST_SLOW_TRAMP .Lm33c_slow, sm3dl_native_mtx33_copy_fast_c\n"
    ".size sm3dl_fast_mtx33_copy_entry, .-sm3dl_fast_mtx33_copy_entry\n"
    // Pure-leaf single-page MTX34FromMtx33AndVec3 (R[0]=out, R[1]=m33, R[2]=v3, overlap-safe).
    ".balign 16\n"
    ".global sm3dl_fast_mtx34_from_m33_v3_entry\n"
    ".type sm3dl_fast_mtx34_from_m33_v3_entry, %function\n"
    "sm3dl_fast_mtx34_from_m33_v3_entry:\n"
    "  ldp  w8, w9, [x21]\n"
    "  ldr  w10, [x21, #8]\n"
    "  and  w11, w8, #4095\n"
    "  cmp  w11, #4048\n"
    "  b.hi .Lm34f_slow\n"
    "  and  w12, w9, #4095\n"
    "  cmp  w12, #4060\n"
    "  b.hi .Lm34f_slow\n"
    "  and  w12, w10, #4095\n"
    "  cmp  w12, #4084\n"
    "  b.hi .Lm34f_slow\n"
    "  ldur x16, [x22, #-8]\n"
    "  lsr  x15, x9, #12\n"
    "  ldr  x15, [x16, x15, lsl #3]\n"
    "  cbz  x15, .Lm34f_slow\n"
    "  add  x12, x15, x9\n"
    "  lsr  x15, x10, #12\n"
    "  ldr  x15, [x16, x15, lsl #3]\n"
    "  cbz  x15, .Lm34f_slow\n"
    "  add  x15, x15, x10\n"
    "  lsr  x13, x8, #20\n"
    "  ldr  x14, [x22, x13, lsl #3]\n"
    "  cbz  x14, .Lm34f_slow\n"
    "  ubfx x13, x8, #12, #8\n"
    "  add  x14, x14, x13, lsl #5\n"
    "  ldr  x13, [x14, #8]\n"
    "  cbz  x13, .Lm34f_slow\n"
    "  add  x8, x13, x11\n"
    "  ldur x3, [x22, #-32]\n"
    "  adds x13, x3, #1\n"
    "  b.eq .Lm34f_slow\n"
    "  ldp  s0, s1, [x12]\n"
    "  ldp  s2, s3, [x12, #8]\n"
    "  ldp  s4, s5, [x12, #16]\n"
    "  ldp  s6, s7, [x12, #24]\n"
    "  ldr  s16, [x12, #32]\n"
    "  ldp  s17, s18, [x15]\n"
    "  ldr  s19, [x15, #8]\n"
    "  stp  s0, s1, [x8]\n"
    "  stp  s2, s17, [x8, #8]\n"
    "  stp  s3, s4, [x8, #16]\n"
    "  stp  s5, s18, [x8, #24]\n"
    "  stp  s6, s7, [x8, #32]\n"
    "  stp  s16, s19, [x8, #40]\n"
    "  mov  x3, x13\n"
    "  stur x3, [x22, #-32]\n"
    "  str  x3, [x14, #16]\n"
    "  b    .Lfast_libc_leaf_ret\n"
    "SM3DL_FAST_SLOW_TRAMP .Lm34f_slow, sm3dl_native_mtx34_from_m33_v3_fast_c\n"
    ".size sm3dl_fast_mtx34_from_m33_v3_entry, .-sm3dl_fast_mtx34_from_m33_v3_entry\n"
    // Pure-leaf single-page MTX33Mult (R[0]=out, R[1]=a, R[2]=b, non-fused, overlap-safe).
    ".balign 16\n"
    ".global sm3dl_fast_mtx33_mult_entry\n"
    ".type sm3dl_fast_mtx33_mult_entry, %function\n"
    "sm3dl_fast_mtx33_mult_entry:\n"
    "  ldp  w8, w9, [x21]\n"
    "  ldr  w10, [x21, #8]\n"
    "  and  w11, w8, #4095\n"
    "  cmp  w11, #4060\n"
    "  b.hi .Lm33m_slow\n"
    "  and  w12, w9, #4095\n"
    "  cmp  w12, #4060\n"
    "  b.hi .Lm33m_slow\n"
    "  and  w12, w10, #4095\n"
    "  cmp  w12, #4060\n"
    "  b.hi .Lm33m_slow\n"
    "  ldur x16, [x22, #-8]\n"
    "  lsr  x15, x9, #12\n"
    "  ldr  x15, [x16, x15, lsl #3]\n"
    "  cbz  x15, .Lm33m_slow\n"
    "  add  x12, x15, x9\n"
    "  lsr  x15, x10, #12\n"
    "  ldr  x15, [x16, x15, lsl #3]\n"
    "  cbz  x15, .Lm33m_slow\n"
    "  add  x15, x15, x10\n"
    "  lsr  x13, x8, #20\n"
    "  ldr  x14, [x22, x13, lsl #3]\n"
    "  cbz  x14, .Lm33m_slow\n"
    "  ubfx x13, x8, #12, #8\n"
    "  add  x14, x14, x13, lsl #5\n"
    "  ldr  x13, [x14, #8]\n"
    "  cbz  x13, .Lm33m_slow\n"
    "  add  x8, x13, x11\n"
    "  ldur x3, [x22, #-32]\n"
    "  adds x13, x3, #1\n"
    "  b.eq .Lm33m_slow\n"
    "  ldr  d0, [x15]\n"
    "  ldr  s6, [x15, #8]\n"
    "  ins  v0.s[2], v6.s[0]\n"
    "  ldr  d1, [x15, #12]\n"
    "  ldr  s6, [x15, #20]\n"
    "  ins  v1.s[2], v6.s[0]\n"
    "  ldr  d2, [x15, #24]\n"
    "  ldr  s6, [x15, #32]\n"
    "  ins  v2.s[2], v6.s[0]\n"
    "  ldr  d3, [x12]\n"
    "  ldr  s6, [x12, #8]\n"
    "  ins  v3.s[2], v6.s[0]\n"
    "  ldr  d4, [x12, #12]\n"
    "  ldr  s6, [x12, #20]\n"
    "  ins  v4.s[2], v6.s[0]\n"
    "  ldr  d5, [x12, #24]\n"
    "  ldr  s6, [x12, #32]\n"
    "  ins  v5.s[2], v6.s[0]\n"
    "  fmul v16.4s, v0.4s, v3.s[0]\n"
    "  fmul v6.4s, v1.4s, v3.s[1]\n"
    "  fadd v16.4s, v16.4s, v6.4s\n"
    "  fmul v7.4s, v2.4s, v3.s[2]\n"
    "  fadd v16.4s, v16.4s, v7.4s\n"
    "  fmul v17.4s, v0.4s, v4.s[0]\n"
    "  fmul v6.4s, v1.4s, v4.s[1]\n"
    "  fadd v17.4s, v17.4s, v6.4s\n"
    "  fmul v7.4s, v2.4s, v4.s[2]\n"
    "  fadd v17.4s, v17.4s, v7.4s\n"
    "  fmul v18.4s, v0.4s, v5.s[0]\n"
    "  fmul v6.4s, v1.4s, v5.s[1]\n"
    "  fadd v18.4s, v18.4s, v6.4s\n"
    "  fmul v7.4s, v2.4s, v5.s[2]\n"
    "  fadd v18.4s, v18.4s, v7.4s\n"
    "  str  d16, [x8]\n"
    "  mov  w15, v16.s[2]\n"
    "  str  w15, [x8, #8]\n"
    "  str  d17, [x8, #12]\n"
    "  mov  w15, v17.s[2]\n"
    "  str  w15, [x8, #20]\n"
    "  str  d18, [x8, #24]\n"
    "  mov  w15, v18.s[2]\n"
    "  str  w15, [x8, #32]\n"
    "  mov  x3, x13\n"
    "  stur x3, [x22, #-32]\n"
    "  str  x3, [x14, #16]\n"
    "  b    .Lfast_libc_leaf_ret\n"
    "SM3DL_FAST_SLOW_TRAMP .Lm33m_slow, sm3dl_native_mtx33_mult_fast_c\n"
    ".size sm3dl_fast_mtx33_mult_entry, .-sm3dl_fast_mtx33_mult_entry\n"
    // Pure-leaf intrusive doubly-linked list insertFront (R[0]=this, R[1]=node).
    ".balign 16\n"
    ".global sm3dl_fast_list_node_insert_front_entry\n"
    ".type sm3dl_fast_list_node_insert_front_entry, %function\n"
    "sm3dl_fast_list_node_insert_front_entry:\n"
    "  ldp  w8, w9, [x21]\n"
    "  orr  w10, w8, w9\n"
    "  tst  w10, #3\n"
    "  b.ne .Llnif_slow\n"
    "  and  w10, w8, #4095\n"
    "  and  w11, w9, #4095\n"
    "  cmp  w11, #4088\n"
    "  b.hi .Llnif_slow\n"
    "  lsr  x15, x8, #20\n"
    "  ldr  x14, [x22, x15, lsl #3]\n"
    "  cbz  x14, .Llnif_slow\n"
    "  ubfx x15, x8, #12, #8\n"
    "  add  x14, x14, x15, lsl #5\n"
    "  ldr  x15, [x14, #8]\n"
    "  cbz  x15, .Llnif_slow\n"
    "  add  x10, x15, x10\n"
    "  lsr  x15, x9, #20\n"
    "  ldr  x13, [x22, x15, lsl #3]\n"
    "  cbz  x13, .Llnif_slow\n"
    "  ubfx x15, x9, #12, #8\n"
    "  add  x13, x13, x15, lsl #5\n"
    "  ldr  x15, [x13, #8]\n"
    "  cbz  x15, .Llnif_slow\n"
    "  add  x11, x15, x11\n"
    "  ldr  w12, [x10]\n"
    "  cbz  w12, .Llnif_noprev\n"
    "  tst  w12, #3\n"
    "  b.ne .Llnif_slow\n"
    "  and  w17, w12, #4095\n"
    "  cmp  w17, #4088\n"
    "  b.hi .Llnif_slow\n"
    "  lsr  x15, x12, #20\n"
    "  ldr  x16, [x22, x15, lsl #3]\n"
    "  cbz  x16, .Llnif_slow\n"
    "  ubfx x15, x12, #12, #8\n"
    "  add  x16, x16, x15, lsl #5\n"
    "  ldr  x15, [x16, #8]\n"
    "  cbz  x15, .Llnif_slow\n"
    "  add  x17, x15, x17\n"
    ".Llnif_noprev:\n"
    "  ldur x3, [x22, #-32]\n"
    "  adds x15, x3, #1\n"
    "  b.eq .Llnif_slow\n"
    "  str  w9, [x10]\n"
    "  str  w8, [x11, #4]\n"
    "  str  w12, [x11]\n"
    "  str  x15, [x14, #16]\n"
    "  str  x15, [x13, #16]\n"
    "  cbz  w12, .Llnif_done\n"
    "  str  w9, [x17, #4]\n"
    "  str  x15, [x16, #16]\n"
    ".Llnif_done:\n"
    "  mov  x3, x15\n"
    "  stur x3, [x22, #-32]\n"
    "  b    .Lfast_libc_leaf_ret\n"
    "SM3DL_FAST_SLOW_TRAMP .Llnif_slow, sm3dl_native_list_node_insert_front_fast_c\n"
    ".size sm3dl_fast_list_node_insert_front_entry, .-sm3dl_fast_list_node_insert_front_entry\n"
    // Pure-leaf intrusive doubly-linked list erase (R[0]=this).
    ".balign 16\n"
    ".global sm3dl_fast_list_node_erase_entry\n"
    ".type sm3dl_fast_list_node_erase_entry, %function\n"
    "sm3dl_fast_list_node_erase_entry:\n"
    "  ldr  w8, [x21]\n"
    "  tst  w8, #3\n"
    "  b.ne .Llner_slow\n"
    "  and  w10, w8, #4095\n"
    "  cmp  w10, #4088\n"
    "  b.hi .Llner_slow\n"
    "  lsr  x15, x8, #20\n"
    "  ldr  x14, [x22, x15, lsl #3]\n"
    "  cbz  x14, .Llner_slow\n"
    "  ubfx x15, x8, #12, #8\n"
    "  add  x14, x14, x15, lsl #5\n"
    "  ldr  x15, [x14, #8]\n"
    "  cbz  x15, .Llner_slow\n"
    "  add  x10, x15, x10\n"
    "  ldp  w9, w11, [x10]\n"
    "  cmp  w9, w8\n"
    "  b.eq .Llner_slow\n"
    "  cmp  w11, w8\n"
    "  b.eq .Llner_slow\n"
    "  cbz  w9, .Llner_check_next\n"
    "  tst  w9, #3\n"
    "  b.ne .Llner_slow\n"
    "  and  w12, w9, #4095\n"
    "  cmp  w12, #4088\n"
    "  b.hi .Llner_slow\n"
    "  lsr  x15, x9, #20\n"
    "  ldr  x13, [x22, x15, lsl #3]\n"
    "  cbz  x13, .Llner_slow\n"
    "  ubfx x15, x9, #12, #8\n"
    "  add  x13, x13, x15, lsl #5\n"
    "  ldr  x15, [x13, #8]\n"
    "  cbz  x15, .Llner_slow\n"
    "  add  x12, x15, x12\n"
    ".Llner_check_next:\n"
    "  cbz  w11, .Llner_write\n"
    "  tst  w11, #3\n"
    "  b.ne .Llner_slow\n"
    "  and  w17, w11, #4095\n"
    "  cmp  w17, #4088\n"
    "  b.hi .Llner_slow\n"
    "  lsr  x15, x11, #20\n"
    "  ldr  x16, [x22, x15, lsl #3]\n"
    "  cbz  x16, .Llner_slow\n"
    "  ubfx x15, x11, #12, #8\n"
    "  add  x16, x16, x15, lsl #5\n"
    "  ldr  x15, [x16, #8]\n"
    "  cbz  x15, .Llner_slow\n"
    "  add  x17, x15, x17\n"
    ".Llner_write:\n"
    "  ldur x3, [x22, #-32]\n"
    "  adds x15, x3, #1\n"
    "  b.eq .Llner_slow\n"
    "  cbz  w9, .Llner_skip_prev\n"
    "  str  w11, [x12, #4]\n"
    "  str  x15, [x13, #16]\n"
    ".Llner_skip_prev:\n"
    "  cbz  w11, .Llner_skip_next\n"
    "  str  w9, [x17]\n"
    "  str  x15, [x16, #16]\n"
    ".Llner_skip_next:\n"
    "  stp  wzr, wzr, [x10]\n"
    "  str  x15, [x14, #16]\n"
    "  mov  x3, x15\n"
    "  stur x3, [x22, #-32]\n"
    "  b    .Lfast_libc_leaf_ret\n"
    "SM3DL_FAST_SLOW_TRAMP .Llner_slow, sm3dl_native_list_node_erase_fast_c\n"
    ".size sm3dl_fast_list_node_erase_entry, .-sm3dl_fast_list_node_erase_entry\n"
    // Pure-leaf pointer-array setBuffer (R[0]=this, R[1]=max, R[2]=buf).
    ".balign 16\n"
    ".global sm3dl_fast_ptr_array_set_buffer_entry\n"
    ".type sm3dl_fast_ptr_array_set_buffer_entry, %function\n"
    "sm3dl_fast_ptr_array_set_buffer_entry:\n"
    "  ldp  w8, w9, [x21]\n"
    "  ldr  w10, [x21, #8]\n"
    "  cmp  w9, #0\n"
    "  b.le .Lfast_libc_leaf_ret\n"
    "  cbz  w10, .Lfast_libc_leaf_ret\n"
    "  and  w11, w8, #4095\n"
    "  cmp  w11, #4084\n"
    "  b.hi .Lpasb_slow\n"
    "  lsr  x15, x8, #20\n"
    "  ldr  x14, [x22, x15, lsl #3]\n"
    "  cbz  x14, .Lpasb_slow\n"
    "  ubfx x15, x8, #12, #8\n"
    "  add  x14, x14, x15, lsl #5\n"
    "  ldr  x15, [x14, #8]\n"
    "  cbz  x15, .Lpasb_slow\n"
    "  add  x11, x15, x11\n"
    "  ldur x3, [x22, #-32]\n"
    "  adds x15, x3, #1\n"
    "  b.eq .Lpasb_slow\n"
    "  stp  wzr, w9, [x11]\n"
    "  str  w10, [x11, #8]\n"
    "  mov  x3, x15\n"
    "  stur x3, [x22, #-32]\n"
    "  str  x3, [x14, #16]\n"
    "  b    .Lfast_libc_leaf_ret\n"
    "SM3DL_FAST_SLOW_TRAMP .Lpasb_slow, sm3dl_native_ptr_array_set_buffer_fast_c\n"
    ".size sm3dl_fast_ptr_array_set_buffer_entry, .-sm3dl_fast_ptr_array_set_buffer_entry\n"
    // Pure-leaf CTR math atan table lookup (guest.vfp[0]=x -> R[0]=angle, read-only).
    ".balign 16\n"
    ".global sm3dl_fast_atan_idx_core_entry\n"
    ".type sm3dl_fast_atan_idx_core_entry, %function\n"
    "sm3dl_fast_atan_idx_core_entry:\n"
    "  adrp x14, gSm3dlFastAtanIdxTableAddr\n"
    "  ldr  w14, [x14, :lo12:gSm3dlFastAtanIdxTableAddr]\n"
    "  cbz  w14, .Latan_slow\n"
    "  ldr  s0, [x23, #76]\n"
    "  movz w11, #0x4300, lsl #16\n"
    "  fmov s1, w11\n"
    "  fmul s1, s0, s1\n"
    "  fcvtzs w9, s1\n"
    "  add  w8, w14, w9, lsl #3\n"
    "  and  w11, w8, #4095\n"
    "  cmp  w11, #4088\n"
    "  b.hi .Latan_slow\n"
    "  ldur x16, [x22, #-8]\n"
    "  lsr  x15, x8, #12\n"
    "  ldr  x15, [x16, x15, lsl #3]\n"
    "  cbz  x15, .Latan_slow\n"
    "  add  x15, x15, x8\n"
    "  ldr  w10, [x15]\n"
    "  ldr  s2, [x15, #4]\n"
    "  scvtf s0, w9\n"
    "  fsub s0, s1, s0\n"
    "  fmul s0, s2, s0\n"
    "  fcvtzu w11, s0\n"
    "  add  w10, w10, w11\n"
    "  str  w10, [x21]\n"
    "  b    .Lfast_libc_leaf_ret\n"
    ".Latan_slow:\n"
    "  stp  x29, x30, [sp, #-32]!\n"
    "  mov  x29, sp\n"
    "  str  x4, [sp, #16]\n"
    "  mov  x0, x23\n"
    "  mov  x1, x20\n"
    "  mov  x2, x21\n"
    "  bl   sm3dl_native_atan_idx_core_fast_c\n"
    "  ldr  x4, [sp, #16]\n"
    "  cbz  w4, 96f\n"
    "  sub  w4, w4, #1\n"
    "96:\n"
    "  ldur x3, [x22, #-32]\n"
    "  ldp  x29, x30, [sp], #32\n"
    "  ret\n"
    ".size sm3dl_fast_atan_idx_core_entry, .-sm3dl_fast_atan_idx_core_entry\n"
    // Pure-leaf CTR math SinCosIdx (R[0]=outSin, R[1]=outCos, R[2]=angle, non-fused).
    ".balign 16\n"
    ".global sm3dl_fast_sincos_idx_entry\n"
    ".type sm3dl_fast_sincos_idx_entry, %function\n"
    "sm3dl_fast_sincos_idx_entry:\n"
    "  adrp x14, gSm3dlFastSinCosTableAddr\n"
    "  ldr  w14, [x14, :lo12:gSm3dlFastSinCosTableAddr]\n"
    "  cbz  w14, .Lsincos_slow\n"
    "  ldp  w8, w9, [x21]\n"
    "  ldr  w10, [x21, #8]\n"
    "  and  w12, w8, #4095\n"
    "  cmp  w12, #4092\n"
    "  b.hi .Lsincos_slow\n"
    "  and  w11, w9, #4095\n"
    "  cmp  w11, #4092\n"
    "  b.hi .Lsincos_slow\n"
    "  lsr  w15, w10, #24\n"
    "  add  w15, w14, w15, lsl #4\n"
    "  and  w16, w15, #4095\n"
    "  cmp  w16, #4080\n"
    "  b.hi .Lsincos_slow\n"
    "  ldur x16, [x22, #-8]\n"
    "  lsr  x17, x15, #12\n"
    "  ldr  x17, [x16, x17, lsl #3]\n"
    "  cbz  x17, .Lsincos_slow\n"
    "  add  x15, x17, x15\n"
    "  lsr  x17, x8, #20\n"
    "  ldr  x14, [x22, x17, lsl #3]\n"
    "  cbz  x14, .Lsincos_slow\n"
    "  ubfx x17, x8, #12, #8\n"
    "  add  x14, x14, x17, lsl #5\n"
    "  ldr  x17, [x14, #8]\n"
    "  cbz  x17, .Lsincos_slow\n"
    "  add  x12, x17, x12\n"
    "  eor  w16, w8, w9\n"
    "  lsr  w16, w16, #12\n"
    "  cbnz w16, .Lsincos_diff_page\n"
    "  mov  x13, x14\n"
    "  add  x11, x17, x11\n"
    "  b    .Lsincos_compute\n"
    ".Lsincos_diff_page:\n"
    "  lsr  x17, x9, #20\n"
    "  ldr  x13, [x22, x17, lsl #3]\n"
    "  cbz  x13, .Lsincos_slow\n"
    "  ubfx x17, x9, #12, #8\n"
    "  add  x13, x13, x17, lsl #5\n"
    "  ldr  x17, [x13, #8]\n"
    "  cbz  x17, .Lsincos_slow\n"
    "  add  x11, x17, x11\n"
    ".Lsincos_compute:\n"
    "  ldur x3, [x22, #-32]\n"
    "  adds x16, x3, #1\n"
    "  b.eq .Lsincos_slow\n"
    "  ldp  s0, s1, [x15]\n"
    "  ldp  s2, s3, [x15, #8]\n"
    "  and  w17, w10, #0x00FFFFFF\n"
    "  ucvtf s4, w17\n"
    "  movz w17, #0x3380, lsl #16\n"
    "  fmov s5, w17\n"
    "  fmul s4, s4, s5\n"
    "  fmul s1, s1, s4\n"
    "  fadd s0, s0, s1\n"
    "  fmul s3, s3, s4\n"
    "  fadd s2, s2, s3\n"
    "  str  s0, [x12]\n"
    "  str  s2, [x11]\n"
    "  mov  x3, x16\n"
    "  stur x3, [x22, #-32]\n"
    "  str  x3, [x14, #16]\n"
    "  str  x3, [x13, #16]\n"
    "  b    .Lfast_libc_leaf_ret\n"
    "SM3DL_FAST_SLOW_TRAMP .Lsincos_slow, sm3dl_native_sincos_idx_fast_c\n"
    ".size sm3dl_fast_sincos_idx_entry, .-sm3dl_fast_sincos_idx_entry\n"
    // O(1) hash-cached NintendoWare/CTR linear string-table search entries.
    ".balign 16\n"
    ".global sm3dl_fast_nw_eflk_find_entry\n"
    ".type sm3dl_fast_nw_eflk_find_entry, %function\n"
    "SM3DL_FAST_SLOW_TRAMP sm3dl_fast_nw_eflk_find_entry, sm3dl_native_nw_eflk_find_fast_c\n"
    ".size sm3dl_fast_nw_eflk_find_entry, .-sm3dl_fast_nw_eflk_find_entry\n"
    ".balign 16\n"
    ".global sm3dl_fast_nw_slnk_find_entry\n"
    ".type sm3dl_fast_nw_slnk_find_entry, %function\n"
    "SM3DL_FAST_SLOW_TRAMP sm3dl_fast_nw_slnk_find_entry, sm3dl_native_nw_slnk_find_fast_c\n"
    ".size sm3dl_fast_nw_slnk_find_entry, .-sm3dl_fast_nw_slnk_find_entry\n"
    ".balign 16\n"
    ".global sm3dl_fast_nw_strpair_neg1_entry\n"
    ".type sm3dl_fast_nw_strpair_neg1_entry, %function\n"
    "SM3DL_FAST_SLOW_TRAMP sm3dl_fast_nw_strpair_neg1_entry, sm3dl_native_nw_strpair_neg1_fast_c\n"
    ".size sm3dl_fast_nw_strpair_neg1_entry, .-sm3dl_fast_nw_strpair_neg1_entry\n"
    ".balign 16\n"
    ".global sm3dl_fast_nw_strpair_u16max_entry\n"
    ".type sm3dl_fast_nw_strpair_u16max_entry, %function\n"
    "SM3DL_FAST_SLOW_TRAMP sm3dl_fast_nw_strpair_u16max_entry, sm3dl_native_nw_strpair_u16max_fast_c\n"
    ".size sm3dl_fast_nw_strpair_u16max_entry, .-sm3dl_fast_nw_strpair_u16max_entry\n"
    ".balign 16\n"
    ".global sm3dl_fast_res_table_find_entry\n"
    ".type sm3dl_fast_res_table_find_entry, %function\n"
    "SM3DL_FAST_SLOW_TRAMP sm3dl_fast_res_table_find_entry, sm3dl_native_res_table_find_fast_c\n"
    ".size sm3dl_fast_res_table_find_entry, .-sm3dl_fast_res_table_find_entry\n"
    ".balign 16\n"
    ".global sm3dl_fast_sead_slot_array_find_entry\n"
    ".type sm3dl_fast_sead_slot_array_find_entry, %function\n"
    "SM3DL_FAST_SLOW_TRAMP sm3dl_fast_sead_slot_array_find_entry, sm3dl_native_sead_slot_array_find_fast_c\n"
    ".size sm3dl_fast_sead_slot_array_find_entry, .-sm3dl_fast_sead_slot_array_find_entry\n"
    ".balign 16\n"
    ".global sm3dl_fast_nw_bch_relocate_entry\n"
    ".type sm3dl_fast_nw_bch_relocate_entry, %function\n"
    "SM3DL_FAST_SLOW_TRAMP sm3dl_fast_nw_bch_relocate_entry, sm3dl_native_nw_bch_relocate_fast_c\n"
    ".size sm3dl_fast_nw_bch_relocate_entry, .-sm3dl_fast_nw_bch_relocate_entry\n"
    // Mid-function-resumable (PatchAtEntry=false) KCL collision init HLE.
    ".balign 16\n"
    ".global sm3dl_fast_kcl_init_entry\n"
    ".type sm3dl_fast_kcl_init_entry, %function\n"
    "sm3dl_fast_kcl_init_entry:\n"
    "  ldr  x0, [sp, #0]\n"
    "  stp  x29, x30, [sp, #-16]!\n"
    "  mov  x29, sp\n"
    "  str  w4, [x20, #76]\n"
    "  mov  x1, x20\n"
    "  mov  x2, x21\n"
    "  bl   sm3dl_native_kcl_collision_init_fast_c\n"
    "  ldr  w4, [x20, #76]\n"
    "  ldur x3, [x22, #-32]\n"
    "  ldp  x29, x30, [sp], #16\n"
    "  ldp  x27, x28, [sp, #32]\n"
    "  ldp  x25, x26, [sp, #16]\n"
    "  ldp  x23, x24, [sp], #48\n"
    "  ret\n"
    ".size sm3dl_fast_kcl_init_entry, .-sm3dl_fast_kcl_init_entry\n"
);
#endif
