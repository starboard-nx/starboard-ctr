#pragma once

// Thumb (ARMv6K, the 3DS's ARM11 MPCore) interpreter for the guest code that
// the ARM32 -> AArch64 translator does not translate. SM3DL has no Thumb code;
// other titles use small Thumb routines, entered by ARM `BLX <imm>` calls and left by `BX`, `BLX` and
// `POP {pc}`). ARMv6K has no Thumb-2: every instruction is 16 bits, and the BL
// and BLX "pair" is two instructions that run separately (the first sets LR).
//
// Thumb state is carried by bit 0 of the guest PC at the dispatcher boundary:
// an odd PC means "run Thumb at PC - 1". The interpreter runs until the code
// changes to ARM state or something needs the host (an SVC, a memory fault,
// an undefined instruction, a breakpoint) or the instruction budget runs out,
// so threads are scheduled as with translated code.

#include "recomp/a32_runtime.h"

#include <cstdint>

namespace Sm3dlNativeGame {

enum class CtrThumbStop : uint8_t {
    // The code went to ARM state: state.r[15] is the (even) ARM target.
    ArmState,
    // SVC #imm8: state.r[15] is the SVC's address | 1, detail the immediate.
    // The caller resumes at the next instruction: state.r[15] + 2.
    Svc,
    // A load or store failed: state.r[15] is the instruction's address | 1,
    // detail the faulting address. Nothing of that instruction was written
    // to registers.
    MemoryFault,
    // An undefined or unsupported instruction (SETEND, UDF, the BLX suffix
    // alone with bit 0 set): state.r[15] is its address | 1, detail its
    // encoding.
    Undefined,
    // BKPT #imm8: state.r[15] is its address | 1, detail the immediate.
    Breakpoint,
    // The budget ran out while still in Thumb state: state.r[15] is the next
    // instruction's address | 1.
    InstructionLimit,
};

struct CtrThumbRunResult {
    CtrThumbStop Stop = CtrThumbStop::InstructionLimit;
    uint32_t Detail = 0;
    uint32_t Instructions = 0;
};

// Runs Thumb code from state.r[15] (bit 0 set or not; the instruction is at
// r[15] & ~1) for at most maxInstructions instructions. CPSR's T bit (0x20)
// is set while in Thumb state and cleared on the way back to ARM state.
CtrThumbRunResult RunCtrThumb(sm3dl::recomp::a32::GuestState& state,
                              sm3dl::recomp::a32::MemoryBus& memory,
                              uint32_t maxInstructions) noexcept;

} // namespace Sm3dlNativeGame
