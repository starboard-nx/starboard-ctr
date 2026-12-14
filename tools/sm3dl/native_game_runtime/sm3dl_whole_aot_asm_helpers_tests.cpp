#include "sm3dl_whole_aot_asm_helpers.h"
#include "sm3dl_native_a32_memory.h"

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string_view>

namespace Sm3dlNativeGame::GeneratedWholeAot {
Sm3dlWholeAotFlow ExecuteSm3dlWholeAotIndirect(
    uint32_t pc, Sm3dlWholeAotFrame&, Sm3dlWholeAotContext&,
    Sm3dlAotArchitecturalState&) {
    return {Sm3dlWholeAotFlowKind::Unsupported, pc, 0U};
}
} // namespace Sm3dlNativeGame::GeneratedWholeAot

namespace {

[[noreturn]] void Fail(std::string_view message) {
    std::cerr << "sm3dl_whole_aot_asm_helpers_tests: " << message << '\n';
    std::exit(1);
}

void Require(bool condition, std::string_view message) {
    if (!condition) {
        Fail(message);
    }
}

struct DummyBus final : sm3dl::recomp::a32::MemoryBus {
    bool Read32(uint32_t, uint32_t*) override { return false; }
    bool Write32(uint32_t, uint32_t) override { return false; }
};

struct HelperTestHarness {
    Sm3dlNativeGame::NativeA32Memory Memory;
    DummyBus Bus;
    Sm3dlNativeGame::Sm3dlWholeAotStats Stats{};
    sm3dl::recomp::a32::GuestState Guest{};
    Sm3dlNativeGame::Sm3dlWholeAotFrame Frame{Guest};
    Sm3dlNativeGame::Sm3dlWholeAotContext Context{Memory, Bus, Stats};
    Sm3dlNativeGame::Sm3dlAotArchitecturalState State{Guest};
};

void TestSelectAndParallelGe() {
    HelperTestHarness h;
    auto& state = h.State;

    // USUB8 r10, r10, r9: bytes where r10 >= r9 set GE[i]=1, else 0.
    // Lane 0: 0x05 >= 0x03 -> GE0=1
    // Lane 1: 0x02 <  0x03 -> GE1=0
    // Lane 2: 0x03 >= 0x03 -> GE2=1
    // Lane 3: 0x00 <  0x03 -> GE3=0
    // => GE = 0b0101 = 0x5
    state.R[10] = 0x00030205U;
    state.R[9] = 0x03030303U;
    const uint32_t usub8 = 0xE65AAFF9U; // usub8 r10, r10, r9
    auto flow = sm3dl_asm_exec_misc(usub8, 0x1000U, &h.Frame, &h.Context, &state);
    Require(flow.Kind == Sm3dlNativeGame::Sm3dlWholeAotFlowKind::Returned,
            "USUB8 did not return normally");
    Require(((state.PreservedCpsr() >> 16U) & 0xFU) == 0x5U,
            "USUB8 produced wrong CPSR.GE bits");

    // SEL r6, r1, r6 (aliasing rd == rm): GE[i]==1 picks r1, GE[i]==0 picks r6.
    state.R[1] = 0xAABBCCDDU;
    state.R[6] = 0x11223344U;
    const uint32_t sel = 0xE6816FB6U; // sel r6, r1, r6
    flow = sm3dl_asm_exec_misc(sel, 0x1004U, &h.Frame, &h.Context, &state);
    Require(flow.Kind == Sm3dlNativeGame::Sm3dlWholeAotFlowKind::Returned,
            "SEL did not return normally");
    Require(state.R[6] == 0x11BB33DDU, "SEL selected wrong bytes for GE=0b0101");

    // UADD8 r0, r2, r3 sets GE[i]=1 when lane sum >= 0x100.
    // Lane 0: 0x80 + 0x80 = 0x100 -> GE0=1
    // Lane 1: 0x7F + 0x80 = 0xFF  -> GE1=0
    // Lane 2: 0xFF + 0x01 = 0x100 -> GE2=1
    // Lane 3: 0xFF + 0xFF = 0x1FE -> GE3=1
    // => GE = 0b1101 = 0xD
    state.R[2] = 0xFFFF7F80U;
    state.R[3] = 0xFF018080U;
    const uint32_t uadd8 = 0xE6520F93U; // uadd8 r0, r2, r3
    flow = sm3dl_asm_exec_misc(uadd8, 0x1008U, &h.Frame, &h.Context, &state);
    Require(flow.Kind == Sm3dlNativeGame::Sm3dlWholeAotFlowKind::Returned &&
                ((state.PreservedCpsr() >> 16U) & 0xFU) == 0xDU,
            "UADD8 produced wrong CPSR.GE bits");

    // SEL r1, r1, r4 (aliasing rd == rn)
    state.R[1] = 0xDEADBEEFU;
    state.R[4] = 0x55667788U;
    const uint32_t selRn = 0xE6811FB4U; // sel r1, r1, r4
    flow = sm3dl_asm_exec_misc(selRn, 0x100CU, &h.Frame, &h.Context, &state);
    Require(flow.Kind == Sm3dlNativeGame::Sm3dlWholeAotFlowKind::Returned &&
                state.R[1] == 0xDEAD77EFU,
            "SEL with rd==rn produced wrong result");

    // MRS / MSR CPSR_s round-trip for GE[3:0].
    state.R[5] = 0x000A0000U; // GE = 0b1010
    const uint32_t msrS = 0xE124F005U; // msr cpsr_s, r5
    flow = sm3dl_asm_exec_misc(msrS, 0x1010U, &h.Frame, &h.Context, &state);
    Require(flow.Kind == Sm3dlNativeGame::Sm3dlWholeAotFlowKind::Returned &&
                ((state.PreservedCpsr() >> 16U) & 0xFU) == 0xAU,
            "MSR CPSR_s did not update GE bits");
}

void TestUsadAndMulHelpers() {
    HelperTestHarness h;
    auto& state = h.State;

    // USAD8 r0, r1, r2: |0x10-0x20| + |0x40-0x10| + |0x05-0x05| + |0xFF-0xFE| = 16 + 48 + 0 + 1 = 65
    state.R[1] = 0xFF054010U;
    state.R[2] = 0xFE051020U;
    const uint32_t usad8 = 0xE780F211U; // usad8 r0, r1, r2
    auto flow = sm3dl_asm_exec_misc(usad8, 0x2000U, &h.Frame, &h.Context, &state);
    Require(flow.Kind == Sm3dlNativeGame::Sm3dlWholeAotFlowKind::Returned && state.R[0] == 65U,
            "USAD8 produced wrong sum");

    // USADA8 r0, r1, r2, r3
    state.R[3] = 100U;
    const uint32_t usada8 = 0xE7803211U; // usada8 r0, r1, r2, r3
    flow = sm3dl_asm_exec_misc(usada8, 0x2004U, &h.Frame, &h.Context, &state);
    Require(flow.Kind == Sm3dlNativeGame::Sm3dlWholeAotFlowKind::Returned && state.R[0] == 165U,
            "USADA8 produced wrong sum");

    // SMMULR r0, r1, r2: (0x40000000 * 0x40000000 + 0x80000000) >> 32 = 0x10000000
    state.R[1] = 0x40000000U;
    state.R[2] = 0x40000000U;
    const uint32_t smmulr = 0xE750F231U; // smmulr r0, r1, r2
    flow = sm3dl_asm_exec_misc(smmulr, 0x2008U, &h.Frame, &h.Context, &state);
    Require(flow.Kind == Sm3dlNativeGame::Sm3dlWholeAotFlowKind::Returned && state.R[0] == 0x10000000U,
            "SMMULR produced wrong result");

    // SMULWB r0, r1, r2: (0x00020000 * -4) >> 16 = -8
    state.R[1] = 0x00020000U;
    state.R[2] = 0x1234FFFCU; // low halfword = -4
    const uint32_t smulwb = 0xE12002A1U; // smulwb r0, r1, r2
    flow = sm3dl_asm_exec_misc(smulwb, 0x200CU, &h.Frame, &h.Context, &state);
    Require(flow.Kind == Sm3dlNativeGame::Sm3dlWholeAotFlowKind::Returned &&
                static_cast<int32_t>(state.R[0]) == -8,
            "SMULWB produced wrong result");

    // SMLAWT r0, r1, r2, r3: ((0x00020000 * 3) >> 16) + 10 = 16
    state.R[1] = 0x00020000U;
    state.R[2] = 0x0003FFFFU; // high halfword = 3
    state.R[3] = 10U;
    const uint32_t smlawt = 0xE12032C1U; // smlawt r0, r1, r2, r3
    flow = sm3dl_asm_exec_misc(smlawt, 0x2010U, &h.Frame, &h.Context, &state);
    Require(flow.Kind == Sm3dlNativeGame::Sm3dlWholeAotFlowKind::Returned && state.R[0] == 16U,
            "SMLAWT produced wrong result");
}

} // namespace

int main() {
    TestSelectAndParallelGe();
    TestUsadAndMulHelpers();
    std::cout << "sm3dl_whole_aot_asm_helpers_tests: ok\n";
    return 0;
}
