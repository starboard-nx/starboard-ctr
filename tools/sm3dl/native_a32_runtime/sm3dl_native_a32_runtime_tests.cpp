#include "recomp/a32_runtime.h"
#include "sm3dl_aot_architectural_state.h"
#include "sm3dl_native_a32_vfp_ops.h"
#include "../native_game_runtime/sm3dl_native_whole_aot_runtime.h"

#include <array>
#include <cstdint>
#include <cstring>
#include <iostream>
#if defined(_M_X64) || defined(__x86_64__)
#include <immintrin.h>
#endif

namespace {

class WordMemory final : public sm3dl::recomp::a32::MemoryBus {
  public:
    bool Read32(std::uint32_t address, std::uint32_t* value) override {
        if ((address & 3U) != 0 || address / 4U >= mWords.size()) {
            return false;
        }
        *value = mWords[address / 4U];
        return true;
    }

    bool Write32(std::uint32_t address, std::uint32_t value) override {
        if ((address & 3U) != 0 || address / 4U >= mWords.size()) {
            return false;
        }
        mWords[address / 4U] = value;
        return true;
    }

  private:
    std::array<std::uint32_t, 16> mWords{};
};

sm3dl::recomp::a32::ExecutionResult ObserveFallbackPc(
    sm3dl::recomp::a32::FallbackReason,
    std::uint32_t pc,
    const sm3dl::recomp::a32::PackedOp&,
    sm3dl::recomp::a32::GuestState& state,
    sm3dl::recomp::a32::MemoryBus&,
    void* user) {
    *static_cast<bool*>(user) = state.r[15] == pc;
    return {sm3dl::recomp::a32::ExitKind::Fallthrough, pc + 4U,
            sm3dl::recomp::a32::FallbackReason::None, 0U};
}

bool ExecuteNativeProbe(
    std::uint32_t pc,
    sm3dl::recomp::a32::GuestState& state,
    sm3dl::recomp::a32::MemoryBus&,
    sm3dl::recomp::a32::ExecutionResult* result,
    void*) {
    if (pc != 0x00103100U || result == nullptr) {
        return false;
    }
    state.r[0] = 0xC0DEF00DU;
    *result = {sm3dl::recomp::a32::ExitKind::Branch, state.r[14],
               sm3dl::recomp::a32::FallbackReason::None, pc};
    return true;
}

bool ExecuteRegistrylessNativeProbe(
    std::uint32_t pc,
    sm3dl::recomp::a32::GuestState& state,
    sm3dl::recomp::a32::MemoryBus&,
    sm3dl::recomp::a32::ExecutionResult* result,
    std::uint32_t blockBudget,
    std::uint32_t* blocksConsumed,
    void* user) {
    if (pc != 0x00104000U || result == nullptr || blockBudget != 3U) {
        return false;
    }
    *static_cast<bool*>(user) = true;
    state.r[0] = 0xA07A07U;
    *blocksConsumed = 2U;
    *result = {sm3dl::recomp::a32::ExitKind::Svc, pc,
               sm3dl::recomp::a32::FallbackReason::None, 0x42U};
    return true;
}

} // namespace

int main() {
    {
        Sm3dlNativeGame::Sm3dlAotBlockEntryFilter filter;
        constexpr std::array<std::uint32_t, 4> hookPcs{
            0x00100000U, 0x00123454U, 0x00567898U, 0x00ABCDF0U};
        for (const std::uint32_t pc : hookPcs) {
            filter.Insert(pc);
        }
        for (const std::uint32_t pc : hookPcs) {
            if (!filter.MayContain(pc)) {
                std::cerr << "AOT block-entry filter produced a false negative\n";
                return 1;
            }
        }
    }

    {
        using Sm3dlNativeGame::Sm3dlAotExternalStateAccessFor;
        // Without explicit SM3DL opt-in, even SM3DL fixed addresses must retain
        // the conservative full-state boundary so other titles are unaffected.
        for (const std::uint32_t pc : {
                 0x00307BD8U,
                 0x00307BD0U,
                 0x0036C174U,
                 0x0036C16CU,
                 0x00372224U,
                 0x0037221CU,
                 0x00100000U,
             }) {
            const auto gated = Sm3dlAotExternalStateAccessFor(pc);
            if (gated.InputGprs != 0x7FFFU || gated.OutputGprs != 0x7FFFU ||
                !gated.InputFlags || !gated.OutputFlags) {
                std::cerr << "whole-AOT external state mask leaked without opt-in\n";
                return 1;
            }
        }
        constexpr auto pica =
            Sm3dlAotExternalStateAccessFor(0x00307BD8U, true);
        constexpr auto picaUs =
            Sm3dlAotExternalStateAccessFor(0x00307BD0U, true);
        constexpr auto multiply =
            Sm3dlAotExternalStateAccessFor(0x0036C174U, true);
        constexpr auto multiplyUs =
            Sm3dlAotExternalStateAccessFor(0x0036C16CU, true);
        constexpr auto copy =
            Sm3dlAotExternalStateAccessFor(0x00372224U, true);
        constexpr auto copyUs =
            Sm3dlAotExternalStateAccessFor(0x0037221CU, true);
        constexpr auto conservative =
            Sm3dlAotExternalStateAccessFor(0x00100000U, true);
        if (pica.InputGprs != 0x600FU || pica.OutputGprs != 0U ||
            pica.InputFlags || pica.OutputFlags ||
            picaUs.InputGprs != pica.InputGprs ||
            picaUs.OutputGprs != pica.OutputGprs ||
            multiply.InputGprs != 0x4007U ||
            multiply.OutputGprs != 0x0006U || multiply.InputFlags ||
            multiply.OutputFlags ||
            multiplyUs.InputGprs != multiply.InputGprs ||
            multiplyUs.OutputGprs != multiply.OutputGprs ||
            copy.InputGprs != 0x4003U ||
            copy.OutputGprs != 0U || copy.InputFlags || copy.OutputFlags ||
            copyUs.InputGprs != copy.InputGprs ||
            copyUs.OutputGprs != copy.OutputGprs ||
            conservative.InputGprs != 0x7FFFU ||
            conservative.OutputGprs != 0x7FFFU ||
            !conservative.InputFlags || !conservative.OutputFlags) {
            std::cerr << "whole-AOT external state mask contract changed\n";
            return 1;
        }
    }


    sm3dl::recomp::a32::GuestState observableState{};
    observableState.r[0] = 0x51A7E123U;
    try {
        Sm3dlNativeGame::Sm3dlWholeAotExitAt(
            0x00123450U, observableState);
    } catch (const Sm3dlNativeGame::Sm3dlWholeAotObservableExit& exit) {
        sm3dl::recomp::a32::GuestState restoredState{};
        if (exit.Pc != 0x00123450U ||
            !Sm3dlNativeGame::Sm3dlWholeAotTakeObservableExitSnapshot(
                exit.Pc, &restoredState) ||
            restoredState.r[0] != observableState.r[0]) {
            std::cerr << "AOT observable exit lost materialized guest state\n";
            return 1;
        }
    }

    using namespace sm3dl::recomp::a32;
    constexpr PackedOp ops[] = {
        {0xE3A0002AU, EncodeMetadata(Opcode::MovImm, Condition::Al, Immediate)},
        {0xE2800001U, EncodeMetadata(Opcode::Add, Condition::Al, Immediate)},
    };
    const Block block{0x00100000U, ops, 2U};
    GuestState state{};
    WordMemory memory;
    {
        using namespace Sm3dlNativeGame;
        GuestState promotedGuest{};
        promotedGuest.r[0] = 7U;
        promotedGuest.cpsr = kFlagC | (1U << 27U);
        Sm3dlAotArchitecturalState promoted(promotedGuest);
        promoted.R[0] = 9U;
        promoted.Flags.SetAdd(
            0x7FFFFFFFU, 1U,
            Sm3dlAotFlagMask::N | Sm3dlAotFlagMask::V);
        if (promotedGuest.r[0] != 7U ||
            promotedGuest.cpsr != (kFlagC | (1U << 27U))) {
            std::cerr << "promoted state became observable before flush\n";
            return 1;
        }
        promoted.Flush(1U << 0U, true);
        if (promotedGuest.r[0] != 9U ||
            (promotedGuest.cpsr & (kFlagN | kFlagV | kFlagC)) !=
                (kFlagN | kFlagV | kFlagC) ||
            (promotedGuest.cpsr & (1U << 27U)) == 0U) {
            std::cerr << "promoted state flush or partial flags failed\n";
            return 1;
        }
        promotedGuest.r[0] = 11U;
        promotedGuest.cpsr = kFlagZ;
        promoted.Reload(1U << 0U, true);
        if (promoted.R[0] != 11U || !promoted.Flags.Z() ||
            promoted.Flags.N() || promoted.Flags.C() || promoted.Flags.V()) {
            std::cerr << "promoted state observable reload failed\n";
            return 1;
        }

        Sm3dlAotLazyFlags shiftFlags(kFlagZ | kFlagC);
        uint32_t nonZeroBitCount = 0U;
        Sm3dlAotSetLogicalFlags(
            shiftFlags, 0x7FU & 1U, shiftFlags.C(),
            Sm3dlAotFlagMask::Z);
        if (!shiftFlags.Z()) {
            ++nonZeroBitCount;
        }
        Sm3dlAotSetSubtractFlags(
            shiftFlags, 1U, 1U,
            Sm3dlAotFlagMask::C | Sm3dlAotFlagMask::Z);
        if (nonZeroBitCount != 1U || !shiftFlags.Z() || !shiftFlags.C()) {
            std::cerr << "partial flags sequence failed\n";
            return 1;
        }
    }
    const auto result = ExecuteBlock(block, state, memory);
    if (result.kind != ExitKind::Fallthrough || state.r[0] != 43U ||
        state.r[15] != 0x00100008U || !ConditionPassed(Condition::Al, state.cpsr)) {
        std::cerr << "pinned A32 runtime smoke test failed\n";
        return 1;
    }
    constexpr PackedOp classifiedOps[] = {
        {0xE1A04000U, EncodeMetadata(Opcode::CoreAlu, Condition::Al)},
        {0xE5912000U, EncodeMetadata(Opcode::CoreMemory, Condition::Al)},
        {0xEE1D3F70U, EncodeMetadata(Opcode::CoreSystem, Condition::Al)},
    };
    const Block classifiedBlock{0x00101000U, classifiedOps, 3U};
    GuestState classifiedState{};
    classifiedState.r[0] = 77U;
    classifiedState.r[1] = 0U;
    classifiedState.thread_pointer = 0x12345678U;
    memory.Write32(0U, 99U);
    const auto classifiedResult =
        ExecuteBlock(classifiedBlock, classifiedState, memory);
    if (classifiedResult.kind != ExitKind::Fallthrough ||
        classifiedState.r[4] != 77U || classifiedState.r[2] != 99U ||
        classifiedState.r[3] != classifiedState.thread_pointer) {
        std::cerr << "classified A32 core decoder test failed\n";
        return 1;
    }
    constexpr PackedOp mrsOps[] = {
        {0xE10F2000U, EncodeMetadata(Opcode::CoreSystem, Condition::Al)},
    };
    GuestState systemState{};
    systemState.cpsr = 0xA5001234U;
    const auto mrsResult =
        ExecuteBlock({0x00101800U, mrsOps, 1U}, systemState, memory);
    if (mrsResult.kind != ExitKind::Fallthrough ||
        systemState.r[2] != 0xA5001234U) {
        std::cerr << "MRS APSR execution failed\n";
        return 1;
    }
    constexpr PackedOp msrOps[] = {
        {0xE128F002U, EncodeMetadata(Opcode::CoreSystem, Condition::Al)},
    };
    systemState.cpsr = 0x01234567U;
    systemState.r[2] = 0x5AFFFFFFU;
    const auto msrResult =
        ExecuteBlock({0x00101804U, msrOps, 1U}, systemState, memory);
    if (msrResult.kind != ExitKind::Fallthrough ||
        systemState.cpsr != 0x5A234567U) {
        std::cerr << "MSR APSR_nzcvq execution failed\n";
        return 1;
    }
    constexpr PackedOp fallbackOps[] = {
        {0U, EncodeMetadata(Opcode::Unsupported, Condition::Al)},
    };
    const Block fallbackBlock{0x00102000U, fallbackOps, 1U};
    bool fallbackObservedPc = false;
    const auto fallbackResult = ExecuteBlock(
        fallbackBlock, classifiedState, memory, ObserveFallbackPc,
        &fallbackObservedPc);
    if (fallbackResult.kind != ExitKind::Fallthrough ||
        fallbackResult.pc != 0x00102004U || !fallbackObservedPc ||
        classifiedState.r[15] != 0x00102004U) {
        std::cerr << "deferred A32 PC fallback boundary test failed\n";
        return 1;
    }
    static constexpr PackedOp nativeCallOps[] = {
        {0xEB00003EU,
         EncodeMetadata(Opcode::Branch, Condition::Al, Link)},
    };
    static constexpr PackedOp nativeReturnOps[] = {
        {0xEF00002AU, EncodeMetadata(Opcode::Svc, Condition::Al)},
    };
    static constexpr Block nativeCallBlock{
        0x00103000U, nativeCallOps, 1U};
    static constexpr Block nativeReturnBlock{
        0x00103004U, nativeReturnOps, 1U};
    static constexpr Block nativeBlocks[]{
        nativeCallBlock, nativeReturnBlock};
    static constexpr BlockShard nativeShard{
        0x00103000U, 0x00103004U, nativeBlocks, 2U};
    static constexpr Registry nativeRegistry{&nativeShard, 1U, nullptr, 0U};
    constexpr std::uint32_t nativeFunctionPcs[]{0x00103100U};
    GuestState nativeState{};
    const auto nativeResult = Dispatch(
        nativeRegistry, 0x00103000U, nativeState, memory, nullptr, nullptr,
        4U, nullptr, nullptr, nullptr, 0U, &ExecuteNativeProbe, nullptr,
        nativeFunctionPcs, 1U);
    if (nativeResult.kind != ExitKind::Svc || nativeResult.detail != 0x2AU ||
        nativeState.r[0] != 0xC0DEF00DU ||
        nativeState.r[15] != 0x00103004U ||
        nativeState.r[14] != 0x00103004U) {
        std::cerr << "native compiled function dispatch test failed\n";
        return 1;
    }
    static constexpr Registry emptyRegistry{};
    bool registrylessNativeCalled = false;
    GuestState registrylessState{};
    const auto registrylessResult = Dispatch(
        emptyRegistry, 0x00104000U, registrylessState, memory, nullptr,
        nullptr, 3U, nullptr, nullptr, nullptr, 0U, nullptr, nullptr,
        nullptr, 0U, &ExecuteRegistrylessNativeProbe,
        &registrylessNativeCalled);
    if (!registrylessNativeCalled ||
        registrylessResult.kind != ExitKind::Svc ||
        registrylessResult.detail != 0x42U ||
        registrylessState.r[0] != 0xA07A07U ||
        registrylessState.r[15] != 0x00104000U) {
        std::cerr << "registry-less native block dispatch test failed\n";
        return 1;
    }

    const auto expectVfp = [](VfpBinary32Result value,
                              std::uint32_t expected) {
        return value.value == expected && value.exception_flags == 0U;
    };
    if (!expectVfp(VfpBinary32Add(0x3FC00000U, 0x40100000U, 0U),
                   0x40700000U) ||
        !expectVfp(VfpBinary32Subtract(0x40700000U, 0x3FC00000U, 0U),
                   0x40100000U) ||
        !expectVfp(VfpBinary32Multiply(0x3FC00000U, 0x40000000U, 0U),
                   0x40400000U) ||
        !expectVfp(VfpBinary32Divide(0x40400000U, 0x40000000U, 0U),
                   0x3FC00000U) ||
        !expectVfp(VfpBinary32MultiplyAccumulate(
                       0x3F800000U, 0x40000000U, 0x40400000U, 0U),
                   0x40E00000U) ||
        !expectVfp(VfpBinary32MultiplySubtract(
                       0x40E00000U, 0x40000000U, 0x40400000U, 0U),
                   0x3F800000U) ||
        !expectVfp(VfpBinary32NegativeMultiplyAccumulate(
                       0x3F800000U, 0x40000000U, 0x40400000U, 0U),
                   0xC0E00000U) ||
        !expectVfp(VfpBinary32NegativeMultiplySubtract(
                       0x3F800000U, 0x40000000U, 0x40400000U, 0U),
                   0x40A00000U) ||
        !expectVfp(VfpBinary32NegativeMultiply(
                       0x40000000U, 0x40400000U, 0U),
                   0xC0C00000U) ||
        !expectVfp(VfpBinary32SquareRoot(0x40800000U, 0U),
                   0x40000000U) ||
        !expectVfp(VfpBinary32FromUnsigned(3U, 0U), 0x40400000U)) {
        std::cerr << "named binary32 AOT primitive test failed\n";
        return 1;
    }
    // Guest rounding and cumulative flags must not inherit or change the host
    // environment. These boundaries also distinguish ARM MLA from an FMA.
#if defined(_M_X64) || defined(__x86_64__)
    const uint32_t hostMxcsr = _mm_getcsr();
    constexpr uint32_t testMxcsr = 0xFFE5U;
    _mm_setcsr(testMxcsr);
#endif
    const auto exactVfp = [](VfpBinary32Result result, uint32_t bits, uint32_t flags) {
        return result.value == bits && result.exception_flags == flags;
    };
    bool exactVfpBoundaries =
        exactVfp(VfpBinary32Add(0x3F800000U, 0x33800000U, 0x9FU),
                 0x3F800000U, 0x10U) &&
        exactVfp(VfpBinary32Add(0x3F800000U, 0x33800000U, 1U << 22U),
                 0x3F800001U, 0x10U) &&
        exactVfp(VfpBinary32MultiplyAccumulate(
                     0xBF800000U, 0x3F800001U, 0x3F7FFFFFU, 0U),
                 0U, 0x10U) &&
        exactVfp(VfpBinary32MultiplyAccumulate(
                     0x3F800000U, 0x00800000U, 0x00800000U, 0U),
                 0x3F800000U, 0x18U) &&
        exactVfp(VfpBinary32Add(1U, 0x00800000U, 1U << 24U),
                 0x00800000U, 0x80U) &&
        exactVfp(VfpBinary32Multiply(0x00800000U, 0x3F000000U, 1U << 24U),
                 0U, 0x08U) &&
        exactVfp(VfpBinary32Add(0x7FC01234U, 0x3F800000U, 1U << 25U),
                 0x7FC00000U, 0U) &&
        exactVfp(VfpBinary32Multiply(0x7F801234U, 0x3F800000U, 0U),
                 0x7FC01234U, 1U) &&
        exactVfp(VfpBinary32FromSigned(0xFFFFFFFFU, 0U), 0xBF800000U, 0U) &&
        exactVfp(VfpBinary32FromUnsigned(0xFFFFFFFFU, 0U), 0x4F800000U, 0x10U);
#if defined(_M_X64) || defined(__x86_64__)
    exactVfpBoundaries = exactVfpBoundaries && _mm_getcsr() == testMxcsr;
    _mm_setcsr(hostMxcsr);
#endif
    if (!exactVfpBoundaries) {
        std::cerr << "exact binary32 environment or boundary test failed\n";
        return 1;
    }

    // Binary64 VFP completeness: VNMLS.F64, VNMLA.F64, VNMUL.F64, VABS.F64, VCVT.F64.U32.
    {
        auto setD = [](GuestState& st, std::size_t d, double val) {
            std::uint64_t bits = 0;
            std::memcpy(&bits, &val, sizeof(bits));
            st.vfp[d * 2U] = static_cast<std::uint32_t>(bits);
            st.vfp[d * 2U + 1U] = static_cast<std::uint32_t>(bits >> 32U);
        };
        auto getD = [](const GuestState& st, std::size_t d) {
            const std::uint64_t bits =
                static_cast<std::uint64_t>(st.vfp[d * 2U]) |
                (static_cast<std::uint64_t>(st.vfp[d * 2U + 1U]) << 32U);
            double val = 0.0;
            std::memcpy(&val, &bits, sizeof(val));
            return val;
        };
        auto getDBits = [](const GuestState& st, std::size_t d) {
            return static_cast<std::uint64_t>(st.vfp[d * 2U]) |
                   (static_cast<std::uint64_t>(st.vfp[d * 2U + 1U]) << 32U);
        };
        auto runF64 = [](GuestState& st, std::uint32_t raw) {
            return ExecuteVfpScalar(raw, 0x00100000U, st);
        };

        GuestState st{};
        // VNMLS.F64 d0, d1, d2 => -(d0) + (d1 * d2) = -1.5 + (2.0 * 3.5) = 5.5
        setD(st, 0, 1.5);
        setD(st, 1, 2.0);
        setD(st, 2, 3.5);
        const auto rVnmls = runF64(st, 0xEE110B02U);
        if (rVnmls.kind != ExitKind::Fallthrough || getD(st, 0) != 5.5) {
            std::cerr << "VNMLS.F64 test failed\n";
            return 1;
        }
        // VNMLA.F64 d0, d1, d2 => -(d0) - (d1 * d2) = -1.5 - (2.0 * 3.5) = -8.5
        setD(st, 0, 1.5);
        const auto rVnmla = runF64(st, 0xEE110B42U);
        if (rVnmla.kind != ExitKind::Fallthrough || getD(st, 0) != -8.5) {
            std::cerr << "VNMLA.F64 test failed\n";
            return 1;
        }
        // VNMUL.F64 d0, d1, d2 => -(d1 * d2) = -7.0
        const auto rVnmul = runF64(st, 0xEE210B42U);
        if (rVnmul.kind != ExitKind::Fallthrough || getD(st, 0) != -7.0) {
            std::cerr << "VNMUL.F64 test failed\n";
            return 1;
        }
        // VABS.F64 d0, d1: clears sign bit even on -0.0
        st.vfp[2] = 0U;
        st.vfp[3] = 0x80000000U;
        const auto rVabsZero = runF64(st, 0xEEB00BC1U);
        if (rVabsZero.kind != ExitKind::Fallthrough || getDBits(st, 0) != 0ULL) {
            std::cerr << "VABS.F64 -0.0 test failed\n";
            return 1;
        }
        setD(st, 1, -42.25);
        const auto rVabs = runF64(st, 0xEEB00BC1U);
        if (rVabs.kind != ExitKind::Fallthrough || getD(st, 0) != 42.25) {
            std::cerr << "VABS.F64 test failed\n";
            return 1;
        }
        // VCVT.F64.U32 d0, s1 (m=0, M=1 -> s1): 0xFFFFFFFFU -> 4294967295.0 (exact in binary64, 0 flags)
        st.fpscr = 0U;
        st.vfp[1] = 0xFFFFFFFFU;
        const auto rU32 = runF64(st, 0xEEB80B60U);
        if (rU32.kind != ExitKind::Fallthrough || getD(st, 0) != 4294967295.0 || (st.fpscr & 0x9FU) != 0U) {
            std::cerr << "VCVT.F64.U32 max test failed\n";
            return 1;
        }
        st.vfp[1] = 0U;
        const auto rU32Zero = runF64(st, 0xEEB80B60U);
        if (rU32Zero.kind != ExitKind::Fallthrough || getDBits(st, 0) != 0ULL) {
            std::cerr << "VCVT.F64.U32 zero test failed\n";
            return 1;
        }
        // High double registers (D16+, bit 22/7/5 set) remain unsupported in VFPv2.
        if (runF64(st, 0xEE510B02U).kind != ExitKind::Unsupported ||
            runF64(st, 0xEEF00BC1U).kind != ExitKind::Unsupported ||
            runF64(st, 0xEEF80B60U).kind != ExitKind::Unsupported) {
            std::cerr << "VFPv2 D16+ rejection test failed\n";
            return 1;
        }
    }
    std::cout << "pinned A32 runtime smoke test passed\n";
    return 0;
}
