#include "sm3dl_whole_aot_asm_helpers.h"
#include "ctr_fast_libc_hle.h"
#include "ctr_yaz0_hle.h"
#include "sm3dl_native_a32_memory.h"

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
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

void TestExternalCallPreservesFullStateForGenericTitles() {
    HelperTestHarness h;
    for (uint32_t i = 0U; i < 15U; ++i) {
        h.State.R[i] = 0x90000000U + i;
        h.Frame.Guest.r[i] = 0U;
    }
    h.State.Flags.AssignPackedNzcv(0xB0000000U); // N=1, Z=0, C=1, V=1
    h.Frame.Guest.cpsr = 0U;

    static bool sawFullGuestState = false;
    sawFullGuestState = false;
    h.Context.ExternalCall =
        [](uint32_t entry, Sm3dlNativeGame::Sm3dlWholeAotFrame& frame,
           Sm3dlNativeGame::NativeA32Memory&) -> Sm3dlNativeGame::Sm3dlWholeAotFlow {
        sawFullGuestState = true;
        for (uint32_t i = 0U; i < 15U; ++i) {
            if (frame.Guest.r[i] != 0x90000000U + i) {
                sawFullGuestState = false;
            }
            frame.Guest.r[i] = 0xA0000000U + i;
        }
        // Check NZCV (N=1,Z=0,C=1,V=1 -> bits 31,29,28 set -> 0xB0000000).
        if ((frame.Guest.cpsr & 0xF0000000U) != 0xB0000000U) {
            sawFullGuestState = false;
        }
        frame.Guest.cpsr = (frame.Guest.cpsr & ~0xF0000000U) | 0x40000000U; // Z=1
        return Sm3dlNativeGame::Sm3dlAotBranch(entry);
    };

    // Call an SM3DL fixed external address with default context (EnableSm3dlExternalAccess == false).
    // All 15 GPRs and NZCV must be flushed/reloaded rather than using SM3DL narrow masks.
    Require(!h.Context.EnableSm3dlExternalAccess,
            "Sm3dlWholeAotContext must disable SM3DL narrow external masks by default");
    const auto flow = sm3dl_asm_call_external(&h.Context, 0x0036C174U, &h.Frame, &h.State);
    Require(flow.Kind == Sm3dlNativeGame::Sm3dlWholeAotFlowKind::Branch &&
                flow.Pc == 0x0036C174U && sawFullGuestState,
            "sm3dl_asm_call_external dropped GPRs or NZCV at SM3DL address for generic title");
    for (uint32_t i = 0U; i < 15U; ++i) {
        Require(h.State.R[i] == 0xA0000000U + i,
                "sm3dl_asm_call_external failed to reload full GPR outputs");
    }
    Require(!h.State.Flags.N() && h.State.Flags.Z() &&
                !h.State.Flags.C() && !h.State.Flags.V(),
            "sm3dl_asm_call_external failed to reload full NZCV flags");
}

std::vector<uint8_t> BuildYaz0TestStream(std::span<const uint8_t> expected) {
    // Emit valid Yaz0 exercising literals, 2-byte matches, 3-byte extended matches,
    // dist=1 RLE overlap, dist=3 periodic overlap, and dist=4096 max lookback.
    std::vector<uint8_t> out;
    out.push_back('Y');
    out.push_back('a');
    out.push_back('z');
    out.push_back('0');
    const uint32_t sz = static_cast<uint32_t>(expected.size());
    out.push_back(static_cast<uint8_t>((sz >> 24U) & 0xFFU));
    out.push_back(static_cast<uint8_t>((sz >> 16U) & 0xFFU));
    out.push_back(static_cast<uint8_t>((sz >> 8U) & 0xFFU));
    out.push_back(static_cast<uint8_t>(sz & 0xFFU));
    for (int i = 0; i < 8; ++i) {
        out.push_back(0U);
    }

    size_t pos = 0U;
    while (pos < expected.size()) {
        const size_t flagIdx = out.size();
        out.push_back(0U);
        uint8_t flag = 0U;
        for (int bit = 7; bit >= 0 && pos < expected.size(); --bit) {
            size_t bestLen = 0U;
            size_t bestDist = 0U;
            const size_t maxDist = std::min<size_t>(pos, 4096U);
            const size_t maxLen = std::min<size_t>(expected.size() - pos, 273U);
            if (maxLen >= 3U) {
                for (size_t d = 1U; d <= maxDist; ++d) {
                    if (expected[pos - d] != expected[pos]) {
                        continue;
                    }
                    size_t l = 1U;
                    while (l < maxLen && expected[pos - d + l] == expected[pos + l]) {
                        ++l;
                    }
                    if (l > bestLen) {
                        bestLen = l;
                        bestDist = d;
                        if (bestLen == maxLen) {
                            break;
                        }
                    }
                }
            }
            if (bestLen >= 3U) {
                const uint16_t distMinus1 = static_cast<uint16_t>(bestDist - 1U);
                if (bestLen >= 18U) {
                    out.push_back(static_cast<uint8_t>((distMinus1 >> 8U) & 0x0FU));
                    out.push_back(static_cast<uint8_t>(distMinus1 & 0xFFU));
                    out.push_back(static_cast<uint8_t>(bestLen - 18U));
                } else {
                    const uint8_t hi = static_cast<uint8_t>(bestLen - 2U);
                    out.push_back(static_cast<uint8_t>((hi << 4U) | ((distMinus1 >> 8U) & 0x0FU)));
                    out.push_back(static_cast<uint8_t>(distMinus1 & 0xFFU));
                }
                pos += bestLen;
            } else {
                flag |= static_cast<uint8_t>(1U << bit);
                out.push_back(expected[pos++]);
            }
        }
        out[flagIdx] = flag;
    }
    return out;
}

void TestNativeYaz0DiscoveryAndExecution() {
    // 1. Generic ARM32 signature scanner matches both bswap variants and both push masks.
    {
        std::vector<uint32_t> words(80U, 0xE1A00000U); // NOP
        // Variant A: rev r4, r5 (3-word offset to core loop) at word 4.
        words[4] = 0xE92D41F0U;
        words[5] = 0xE5915004U;
        words[6] = 0xE6BF4F35U;
        const std::array<uint32_t, 10> core = {
            0xE1A02004U, 0xE2811010U, 0xE3A05000U, 0xE3A0EA01U, 0xE24EE001U,
            0xE1B050A5U, 0x1A000001U, 0xE4D16001U, 0xE3A05080U, 0xE1160005U,
        };
        for (size_t i = 0U; i < core.size(); ++i) {
            words[7U + i] = core[i];
        }
        // streamDecomp at word 32.
        words[32] = 0xE92D4FF0U;
        words[33] = 0xE5D03012U;
        words[34] = 0xE3530000U;
        words[35] = 0x0A00003EU;
        words[40] = 0xE5D03012U;
        words[41] = 0xE2433001U;
        words[42] = 0xE20330FFU;
        words[43] = 0xE353000FU;
        words[44] = 0xE5C03012U;

        std::vector<uint8_t> segBytes(words.size() * 4U);
        std::memcpy(segBytes.data(), words.data(), segBytes.size());
        Sm3dlNativeGame::CtrYaz0Functions found{};
        Sm3dlNativeGame::FindCtrYaz0Functions(0x00100000U, segBytes, found);
        Require(found.DecompPc == 0x00100010U && found.StreamDecompPc == 0x00100080U,
                "FindCtrYaz0Functions missed rev-variant decomp or streamDecomp");

        // Variant B: 4-insn manual bswap (6-word offset) and push {r4-r11} without lr.
        std::fill(words.begin(), words.end(), 0xE1A00000U);
        words[8] = 0xE92D41F0U;
        words[9] = 0xE5914004U;
        for (size_t i = 0U; i < core.size(); ++i) {
            words[14U + i] = core[i];
        }
        words[40] = 0xE92D0FF0U;
        words[41] = 0xE5D03012U;
        words[42] = 0xE3530000U;
        words[43] = 0x0A000025U;
        words[48] = 0xE5D03012U;
        words[49] = 0xE2433001U;
        words[50] = 0xE20330FFU;
        words[51] = 0xE353000FU;
        words[52] = 0xE5C03012U;
        std::memcpy(segBytes.data(), words.data(), segBytes.size());
        found = {};
        Sm3dlNativeGame::FindCtrYaz0Functions(0x00100000U, segBytes, found);
        Require(found.DecompPc == 0x00100020U && found.StreamDecompPc == 0x001000A0U,
                "FindCtrYaz0Functions missed manual-bswap decomp or no-lr streamDecomp");
    }

    // 2. Construct rich payload exercising literals, RLE dist=1, periodic dist=3,
    //    extended 3-byte matches (len=273), and far lookback (dist=4096).
    std::vector<uint8_t> expected;
    expected.reserve(16384U);
    for (int i = 0; i < 64; ++i) expected.push_back(static_cast<uint8_t>(i * 7 + 3));
    for (int i = 0; i < 400; ++i) expected.push_back(0x5AU); // RLE dist=1 + 3-byte extended
    for (int i = 0; i < 300; ++i) expected.push_back(static_cast<uint8_t>((i % 3) + 0xB0)); // dist=3 overlap
    for (int i = 0; i < 4100; ++i) expected.push_back(static_cast<uint8_t>((i * 131 + (i >> 4)) & 0xFF));
    // Copy from 4096 bytes back for 300 bytes!
    const size_t farStart = expected.size() - 4096U;
    for (int i = 0; i < 300; ++i) expected.push_back(expected[farStart + i]);
    for (int i = 0; i < 1200; ++i) expected.push_back(expected[i % 97]);
    const std::vector<uint8_t> compressed = BuildYaz0TestStream(expected);

    HelperTestHarness h;
    auto& mem = h.Memory;
    std::string err;
    constexpr uint32_t kSrcBase = 0x08000000U;
    constexpr uint32_t kDstBase = 0x08020000U;
    constexpr uint32_t kCtxBase = 0x08040000U;
    Require(mem.MapRegion({"yaz0_ram", kSrcBase, 0x60000U, true, false, {}}, &err), err.c_str());
    Require(mem.WriteBytes(kSrcBase, compressed), "write compressed Yaz0");

    auto& ctx = h.Context;
    auto& st = h.State;

    // 3. Whole-buffer fast-ABI decomp + RangeWriteGeneration bump + unmapped fault.
    const auto genBefore = mem.RangeWriteGeneration(kDstBase, expected.size());
    st.R[0] = kDstBase;
    st.R[1] = kSrcBase;
    st.R[14] = 0x00492F88U;
    auto flow = sm3dl_native_yaz0_decomp_fast_c(&ctx, &st);
    Require(flow.Kind == Sm3dlNativeGame::Sm3dlWholeAotFlowKind::Returned &&
                flow.Pc == 0x00492F88U && st.R[0] == expected.size(),
            "sm3dl_native_yaz0_decomp_fast_c returned wrong flow or size");
    std::vector<uint8_t> actual(expected.size(), 0U);
    Require(mem.ReadBytes(kDstBase, actual) && actual == expected,
            "sm3dl_native_yaz0_decomp_fast_c output mismatch");
    const auto genAfter = mem.RangeWriteGeneration(kDstBase, expected.size());
    Require(genBefore.has_value() && genAfter.has_value() && *genAfter > *genBefore,
            "Native Yaz0 decomp must advance RangeWriteGeneration");

    st.R[0] = 0x30000000U; // unmapped dst
    st.R[1] = kSrcBase;
    flow = sm3dl_native_yaz0_decomp_fast_c(&ctx, &st);
    Require(flow.Kind == Sm3dlNativeGame::Sm3dlWholeAotFlowKind::MemoryFault,
            "unmapped Yaz0 dst must return MemoryFault");

    // 4. Streaming streamDecomp across extreme chunk boundaries (1, 2, 3, 7, 15, 17, 64, 4096).
    const auto initCtx = [&](uint32_t dstAddr, int32_t forceSize) {
        std::array<uint8_t, 19U> raw{};
        std::memcpy(raw.data() + 0U, &dstAddr, 4U);
        std::memcpy(raw.data() + 8U, &forceSize, 4U);
        raw[18U] = 16U;
        Require(mem.WriteBytes(kCtxBase, raw), "init DecompContext");
    };

    for (const size_t chunkSize : {size_t{1U}, size_t{2U}, size_t{3U}, size_t{7U},
                                   size_t{15U}, size_t{17U}, size_t{64U}, size_t{4096U}}) {
        Require(mem.Fill(kDstBase, expected.size(), 0xEEU), "clear dst");
        initCtx(kDstBase, 0);
        size_t off = 0U;
        int32_t lastRet = -999;
        while (off < compressed.size()) {
            const size_t n = std::min(chunkSize, compressed.size() - off);
            st.R[0] = kCtxBase;
            st.R[1] = kSrcBase + static_cast<uint32_t>(off);
            st.R[2] = static_cast<uint32_t>(n);
            st.R[14] = 0x001E1648U;
            flow = sm3dl_native_yaz0_stream_fast_c(&ctx, &st);
            Require(flow.Kind == Sm3dlNativeGame::Sm3dlWholeAotFlowKind::Returned &&
                        flow.Pc == 0x001E1648U,
                    "streamDecomp returned unexpected flow");
            lastRet = static_cast<int32_t>(st.R[0]);
            off += n;
            if (off < 16U) {
                Require(lastRet == -1, "incomplete header chunk must return -1");
            } else {
                Require(lastRet >= 0, "valid streamDecomp chunk returned error");
            }
        }
        Require(lastRet == 0, "final streamDecomp chunk must return 0 remaining");
        std::fill(actual.begin(), actual.end(), 0U);
        Require(mem.ReadBytes(kDstBase, actual) && actual == expected,
                "streamDecomp output mismatch for chunk split");
    }

    // 4b. The title's output patch: runs once per finished buffer, on both
    // paths, and a stream's later chunks still copy the file's own bytes.
    {
        static int sPatchCalls = 0;
        static size_t sPatchSize = 0U;
        sPatchCalls = 0;
        // Bytes 64..463 are one run; the 300 bytes after it and the far copy
        // later on are built from earlier output.
        Sm3dlNativeGame::SetCtrYaz0OutputPatch([](std::span<uint8_t> data) noexcept -> bool {
            ++sPatchCalls;
            sPatchSize = data.size();
            data[0] = 0xA1U;
            data[70] = 0xA2U;
            return true;
        });
        auto patched = expected;
        patched[0] = 0xA1U;
        patched[70] = 0xA2U;

        Require(mem.Fill(kDstBase, expected.size(), 0xEEU), "clear dst for patch");
        st.R[0] = kDstBase;
        st.R[1] = kSrcBase;
        st.R[14] = 0x00492F88U;
        flow = sm3dl_native_yaz0_decomp_fast_c(&ctx, &st);
        std::fill(actual.begin(), actual.end(), 0U);
        Require(flow.Kind == Sm3dlNativeGame::Sm3dlWholeAotFlowKind::Returned && sPatchCalls == 1 &&
                    sPatchSize == expected.size() && mem.ReadBytes(kDstBase, actual) && actual == patched,
                "whole-buffer output must be patched once");

        for (const size_t chunkSize : {size_t{1U}, size_t{17U}, size_t{4096U}}) {
            sPatchCalls = 0;
            Require(mem.Fill(kDstBase, expected.size(), 0xEEU), "clear dst for stream patch");
            initCtx(kDstBase, 0);
            for (size_t off = 0U; off < compressed.size();) {
                const size_t n = std::min(chunkSize, compressed.size() - off);
                st.R[0] = kCtxBase;
                st.R[1] = kSrcBase + static_cast<uint32_t>(off);
                st.R[2] = static_cast<uint32_t>(n);
                flow = sm3dl_native_yaz0_stream_fast_c(&ctx, &st);
                off += n;
                Require(off == compressed.size() || sPatchCalls == 0,
                        "a stream must not be patched before its last chunk");
            }
            std::fill(actual.begin(), actual.end(), 0U);
            Require(st.R[0] == 0U && sPatchCalls == 1 && sPatchSize == expected.size() &&
                        mem.ReadBytes(kDstBase, actual) && actual == patched,
                    "stream output must be patched once, when it is complete");
        }

        // A hook that changes nothing leaves the output as decoded.
        Sm3dlNativeGame::SetCtrYaz0OutputPatch([](std::span<uint8_t>) noexcept -> bool { return false; });
        initCtx(kDstBase, 0);
        st.R[0] = kCtxBase;
        st.R[1] = kSrcBase;
        st.R[2] = static_cast<uint32_t>(compressed.size());
        flow = sm3dl_native_yaz0_stream_fast_c(&ctx, &st);
        std::fill(actual.begin(), actual.end(), 0U);
        Require(mem.ReadBytes(kDstBase, actual) && actual == expected, "an idle patch hook must not change output");
        Sm3dlNativeGame::SetCtrYaz0OutputPatch(nullptr);
    }

    // 5. Edge cases: forceDestSize clamp, invalid magic (-1), trailing >32 bytes (-2).
    {
        constexpr int32_t kClamp = 512;
        Require(mem.Fill(kDstBase, expected.size(), 0xCCU), "clear dst clamp");
        initCtx(kDstBase, kClamp);
        st.R[0] = kCtxBase;
        st.R[1] = kSrcBase;
        st.R[2] = static_cast<uint32_t>(compressed.size());
        flow = sm3dl_native_yaz0_stream_fast_c(&ctx, &st);
        Require(flow.Kind == Sm3dlNativeGame::Sm3dlWholeAotFlowKind::Returned && st.R[0] == 0U,
                "forceDestSize clamp must finish cleanly with 0 remaining");
        std::vector<uint8_t> prefix(kClamp, 0U);
        Require(mem.ReadBytes(kDstBase, prefix) &&
                    std::equal(prefix.begin(), prefix.end(), expected.begin()),
                "forceDestSize prefix bytes mismatch");
        uint8_t guard = 0U;
        Require(mem.ReadFast<uint8_t>(kDstBase + kClamp, &guard) && guard == 0xCCU,
                "forceDestSize must not overwrite past clamp");
    }
    {
        auto bad = compressed;
        bad[2] = 'X';
        Require(mem.WriteBytes(kSrcBase + 0x10000U, bad), "write bad magic");
        initCtx(kDstBase, 0);
        st.R[0] = kCtxBase;
        st.R[1] = kSrcBase + 0x10000U;
        st.R[2] = static_cast<uint32_t>(bad.size());
        flow = sm3dl_native_yaz0_stream_fast_c(&ctx, &st);
        Require(static_cast<int32_t>(st.R[0]) == -1, "bad Yaz0 magic must return -1");
    }
    {
        auto trailing = compressed;
        trailing.resize(trailing.size() + 40U, 0U);
        Require(mem.WriteBytes(kSrcBase + 0x10000U, trailing), "write trailing");
        initCtx(kDstBase, 0);
        st.R[0] = kCtxBase;
        st.R[1] = kSrcBase + 0x10000U;
        st.R[2] = static_cast<uint32_t>(trailing.size());
        flow = sm3dl_native_yaz0_stream_fast_c(&ctx, &st);
        Require(static_cast<int32_t>(st.R[0]) == -2,
                "streamDecomp with >32 trailing bytes and forceDestSize==0 must return -2");
    }

    // 6. Comprehensive fast-loop + backref edge cases:
    //    - dist=1 (len 3..31 inline/wild-copy and 32..273 memset)
    //    - overlapping dist=2..7 (len 3..273)
    //    - dist=8, 9, 15, 16, 17, 64, 4096 (len 3..273)
    //    - unaligned src/dst offsets (+1, +3, +5, +7)
    //    - streaming chunk splits at every boundary 1..32 bytes + 128 + 4096
    //    - both directDst and overlapping-region scratch fallback paths.
    {
        std::vector<uint8_t> edgeRaw;
        std::vector<uint8_t> edgeYaz0;
        edgeYaz0.insert(edgeYaz0.end(), {'Y', 'a', 'z', '0', 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0});

        // Deterministic synthetic Yaz0 encoder with explicit backref control.
        std::vector<std::pair<bool, std::pair<uint32_t, uint32_t>>> ops;
        auto pushLit = [&](uint8_t b) {
            ops.push_back({true, {b, 0U}});
            edgeRaw.push_back(b);
        };
        auto pushRef = [&](uint32_t dist, uint32_t len) {
            ops.push_back({false, {dist, len}});
            for (uint32_t i = 0U; i < len; ++i) {
                edgeRaw.push_back(edgeRaw[edgeRaw.size() - dist]);
            }
        };

        // Seed 4096 pseudo-random bytes so all distances 1..4096 are valid.
        for (uint32_t i = 0U; i < 4096U; ++i) {
            pushLit(static_cast<uint8_t>((i * 73U + (i >> 3U) * 19U + 7U) & 0xFFU));
        }
        // Exercise dist=1..17 and far distances across lengths 3..273.
        for (uint32_t dist : {1U, 2U, 3U, 4U, 5U, 6U, 7U, 8U, 9U, 15U, 16U, 17U, 64U, 4096U}) {
            for (uint32_t len : {3U, 4U, 7U, 8U, 9U, 15U, 16U, 17U, 18U, 31U, 32U, 33U, 65U, 273U}) {
                pushRef(dist, len);
                pushLit(static_cast<uint8_t>((dist * 13U + len) & 0xFFU));
            }
        }
        // Finish with exact tail lengths right near the end of the output buffer.
        pushRef(1U, 7U);
        pushRef(3U, 11U);
        pushRef(8U, 9U);
        pushRef(12U, 5U);
        pushLit(0xAAU);

        // Emit Yaz0 stream groups from ops.
        for (size_t idx = 0U; idx < ops.size();) {
            const size_t flagIdx = edgeYaz0.size();
            edgeYaz0.push_back(0U);
            uint8_t flag = 0U;
            for (int bit = 7; bit >= 0 && idx < ops.size(); --bit, ++idx) {
                if (ops[idx].first) {
                    flag |= static_cast<uint8_t>(1U << bit);
                    edgeYaz0.push_back(static_cast<uint8_t>(ops[idx].second.first));
                } else {
                    const uint32_t distMinus1 = ops[idx].second.first - 1U;
                    const uint32_t len = ops[idx].second.second;
                    if (len >= 18U) {
                        edgeYaz0.push_back(static_cast<uint8_t>((distMinus1 >> 8U) & 0x0FU));
                        edgeYaz0.push_back(static_cast<uint8_t>(distMinus1 & 0xFFU));
                        edgeYaz0.push_back(static_cast<uint8_t>(len - 18U));
                    } else {
                        const uint8_t hi = static_cast<uint8_t>(len - 2U);
                        edgeYaz0.push_back(static_cast<uint8_t>((hi << 4U) | ((distMinus1 >> 8U) & 0x0FU)));
                        edgeYaz0.push_back(static_cast<uint8_t>(distMinus1 & 0xFFU));
                    }
                }
            }
            edgeYaz0[flagIdx] = flag;
        }
        const uint32_t edgeSize = static_cast<uint32_t>(edgeRaw.size());
        edgeYaz0[4] = static_cast<uint8_t>((edgeSize >> 24U) & 0xFFU);
        edgeYaz0[5] = static_cast<uint8_t>((edgeSize >> 16U) & 0xFFU);
        edgeYaz0[6] = static_cast<uint8_t>((edgeSize >> 8U) & 0xFFU);
        edgeYaz0[7] = static_cast<uint8_t>(edgeSize & 0xFFU);

        constexpr uint32_t kEdgeSrcBase = 0x09000000U;
        constexpr uint32_t kEdgeDstBase = 0x09040000U;
        Require(mem.MapRegion({"yaz0_edge", kEdgeSrcBase, 0xA0000U, true, false, {}}, &err), err.c_str());

        std::vector<uint8_t> edgeActual(edgeRaw.size(), 0U);
        for (const uint32_t alignOff : {0U, 1U, 3U, 5U, 7U}) {
            const uint32_t sAddr = kEdgeSrcBase + alignOff;
            const uint32_t dAddr = kEdgeDstBase + ((alignOff * 3U) & 7U);
            Require(mem.WriteBytes(sAddr, edgeYaz0), "write unaligned edge Yaz0");
            Require(mem.Fill(dAddr, edgeRaw.size() + 16U, 0xCDU), "fill edge dst");
            st.R[0] = dAddr;
            st.R[1] = sAddr;
            st.R[14] = 0x00492F88U;
            flow = sm3dl_native_yaz0_decomp_fast_c(&ctx, &st);
            Require(flow.Kind == Sm3dlNativeGame::Sm3dlWholeAotFlowKind::Returned &&
                        st.R[0] == edgeRaw.size(),
                    "edge ExecuteCtrYaz0Decomp failed");
            Require(mem.ReadBytes(dAddr, edgeActual) && edgeActual == edgeRaw,
                    "edge ExecuteCtrYaz0Decomp bit-for-bit mismatch");
            // Verify guard bytes past decompSize were never overwritten by wild-copy.
            std::array<uint8_t, 16U> guardTail{};
            Require(mem.ReadBytes(dAddr + static_cast<uint32_t>(edgeRaw.size()), guardTail) &&
                        std::all_of(guardTail.begin(), guardTail.end(),
                                    [](uint8_t b) { return b == 0xCDU; }),
                    "edge ExecuteCtrYaz0Decomp overwrote past decompSize");
        }

        // Streaming chunk splits at every boundary 1..32 + 128 + 4096 (directDst path).
        Require(mem.WriteBytes(kEdgeSrcBase, edgeYaz0), "write stream edge Yaz0");
        std::vector<size_t> chunkSizes;
        for (size_t c = 1U; c <= 32U; ++c) chunkSizes.push_back(c);
        chunkSizes.push_back(128U);
        chunkSizes.push_back(4096U);
        for (const size_t chunkSize : chunkSizes) {
            Require(mem.Fill(kEdgeDstBase, edgeRaw.size() + 16U, 0xEEU), "clear stream edge dst");
            initCtx(kEdgeDstBase, 0);
            size_t off = 0U;
            int32_t lastRet = -999;
            while (off < edgeYaz0.size()) {
                const size_t n = std::min(chunkSize, edgeYaz0.size() - off);
                st.R[0] = kCtxBase;
                st.R[1] = kEdgeSrcBase + static_cast<uint32_t>(off);
                st.R[2] = static_cast<uint32_t>(n);
                st.R[14] = 0x001E1648U;
                flow = sm3dl_native_yaz0_stream_fast_c(&ctx, &st);
                Require(flow.Kind == Sm3dlNativeGame::Sm3dlWholeAotFlowKind::Returned,
                        "edge streamDecomp flow mismatch");
                lastRet = static_cast<int32_t>(st.R[0]);
                off += n;
            }
            Require(lastRet == 0, "edge streamDecomp did not finish with 0 remaining");
            Require(mem.ReadBytes(kEdgeDstBase, edgeActual) && edgeActual == edgeRaw,
                    "edge streamDecomp output mismatch");
            std::array<uint8_t, 16U> guardTail{};
            Require(mem.ReadBytes(kEdgeDstBase + static_cast<uint32_t>(edgeRaw.size()), guardTail) &&
                        std::all_of(guardTail.begin(), guardTail.end(),
                                    [](uint8_t b) { return b == 0xEEU; }),
                    "edge streamDecomp overwrote past decompSize");
        }

        // Overlapping src/dst region forces the outBuf scratch path in ExecuteCtrYaz0StreamDecomp.
        {
            const uint32_t overlapDst = kEdgeDstBase;
            const uint32_t overlapSrc = overlapDst + static_cast<uint32_t>(edgeRaw.size()) -
                                        static_cast<uint32_t>(edgeYaz0.size());
            Require(mem.Fill(overlapDst, edgeRaw.size() + 16U, 0xDDU), "clear overlap dst");
            Require(mem.WriteBytes(overlapSrc, edgeYaz0), "write overlap src");
            initCtx(overlapDst, 0);
            st.R[0] = kCtxBase;
            st.R[1] = overlapSrc;
            st.R[2] = static_cast<uint32_t>(edgeYaz0.size());
            st.R[14] = 0x001E1648U;
            flow = sm3dl_native_yaz0_stream_fast_c(&ctx, &st);
            Require(flow.Kind == Sm3dlNativeGame::Sm3dlWholeAotFlowKind::Returned && st.R[0] == 0U,
                    "overlap streamDecomp scratch path failed");
            Require(mem.ReadBytes(overlapDst, edgeActual) && edgeActual == edgeRaw,
                    "overlap streamDecomp scratch path output mismatch");
        }
    }
}

void TestNativeFastLibcDiscoveryAndExecution() {
    // 1. Signature discovery across all RVCT routines (and rejection of backward
    //    memmove copy loop as memcpy).
    std::vector<uint32_t> code(230U, 0xE1A00000U); // nop
    const auto put = [&](size_t idx, std::initializer_list<uint32_t> ws) {
        size_t p = idx;
        for (uint32_t w : ws) code[p++] = w;
    };
    put(4U, {0xE3520008U, 0x8A00002FU, 0x0A000029U, 0xE3520004U, 0x8A00000DU,
             0x0A000019U, 0xE3520002U, 0x3A000005U, 0x0A000013U, 0xE0D120B2U});
    put(16U, {0xE0503001U, 0x21520003U, 0x9AFFFF1AU, 0xE0800002U, 0xE0811002U,
              0xE3520008U, 0x8A00002FU, 0x0A000029U, 0xE3520004U, 0x8A00000DU,
              0x0A000019U, 0xE3520002U, 0x3A000005U, 0x0A000013U, 0xE17120B2U});
    put(34U, {0xE92D47F0U, 0xE2522020U, 0x3A000009U, 0xE8B10078U,
              0xF5D1F040U, 0xE8B10780U, 0xE8A00078U, 0xE2522020U});
    put(44U, {0xE3A02000U, 0xE92D4000U, 0xE1A03002U, 0xE1A0C002U,
              0xE1A0E002U, 0xE2511020U, 0x28A0500CU, 0x28A0500CU});
    // __aeabi_memset at 54 -> b to _memset at 61 (delta = (61 - (57 + 2)) = +2)
    put(54U, {0xE20230FFU, 0xE1832403U, 0xE1822802U, 0xEA000002U});
    // __aeabi_memclr at 60 (+4 = 61 is _memset)
    put(60U, {0xE3A02000U, 0xE3510004U, 0x3A000007U, 0xE210C003U,
              0x0A000100U, 0xE26CC004U, 0xE35C0002U, 0x14C02001U});
    put(70U, {0xE1903001U, 0x4A00004DU, 0xE07130A0U, 0x3A000044U,
              0xE3B02000U, 0xE0713220U, 0x3A000034U, 0xE0713420U});
    put(80U, {0xE3B02000U, 0xE0713120U, 0x3AFFFFB3U, 0xE07132A0U,
              0x3AFFFFA8U, 0xE0713420U, 0x3AFFFF9DU, 0xE0713620U,
              0x3AFFFF8EU, 0xE0713820U, 0x3AFFFF80U, 0xEAFFFF75U});
    put(94U, {0xE2803001U, 0xEA000003U, 0xE4D01001U, 0xE3510000U,
              0x00400003U, 0x01A0F00EU, 0xE3100003U, 0x059F203CU, 0x1AFFFFF8U});
    put(104U, {0xE3100003U, 0x03110003U, 0x1A00001EU, 0xE92D4000U,
               0xE59FE0A0U, 0xE4902004U, 0xE4913004U, 0xE042C00EU});
    put(113U, {0xE0D130D1U, 0xE0D020D1U, 0xE1520003U, 0x1A000005U,
               0xE3520000U, 0x0A000005U, 0xE0D020D1U, 0xE0D130D1U,
               0xE1520003U, 0x0AFFFFF9U, 0xE3A00000U, 0xE12FFF1EU,
               0xE3A00001U, 0xE12FFF1EU});
    // RVCT rt_memcpy_v6 at 128
    put(128U, {0xE3520003U, 0x9A000017U, 0xE210C003U, 0x0A000008U,
               0xE4D13001U, 0xE35C0002U, 0xE082200CU, 0x94D1C001U});
    // sead::Random::getU32 at 138
    put(138U, {0xE52D4004U, 0xE8901002U, 0xE590200CU, 0xE5903008U,
               0xE0211581U, 0xE02249A2U, 0xE0211421U, 0xE0211004U,
               0xE580100CU, 0xE5802008U, 0xE5803004U, 0xE580C000U,
               0xE49D4004U, 0xE1A00001U, 0xE12FFF1EU});
    // __aeabi_ldivmod at 156 (BL at 166 targets __aeabi_uldivmod at 178 -> delta = 178 - (166 + 2) = +10)
    put(156U, {0xE92D4010U, 0xE1B040C1U, 0xE02440A3U, 0x5A000001U, 0xE2700000U,
               0xE2E11000U, 0xE1130003U, 0x5A000001U, 0xE2722000U, 0xE2E33000U,
               0xEB00000AU, 0xE3140101U, 0x0A000001U, 0xE2700000U, 0xE2E11000U,
               0xE3140102U, 0x0A000001U, 0xE2722000U, 0xE2E33000U, 0xE8BD8010U});
    // __aeabi_uldivmod at 178
    put(178U, {0xE92D4070U, 0xE1A04003U, 0xE1A05002U, 0xE1A03001U, 0xE1A02000U,
               0xE3540000U, 0x11A0C004U, 0x01A0C005U, 0xE16FEF1CU, 0xE28E0001U,
               0xE1A0C01CU, 0x127EE03FU});
    // __aeabi_f2lz at 192
    put(192U, {0xE1B02BC0U, 0xE1A03400U, 0x13833102U, 0x4A000007U, 0xE27220BEU,
               0x9A000012U, 0xE1A01233U, 0xE252C020U, 0x21A00C33U, 0x3262C020U,
               0x31A00C13U, 0xE12FFF1EU});
    // __aeabi_f2ulz at 206
    put(206U, {0xE1B02BC0U, 0xE1A03400U, 0x13833102U, 0x4A000007U, 0xE27220BEU,
               0x3A00000BU, 0xE1A01233U, 0xE252C020U, 0x21A00C33U, 0x3262C020U,
               0x31A00C13U, 0xE12FFF1EU});
    std::vector<uint8_t> codeBytes(code.size() * 4U);
    std::memcpy(codeBytes.data(), code.data(), codeBytes.size());

    Sm3dlNativeGame::CtrFastLibcFunctions fns{};
    Sm3dlNativeGame::FindCtrFastLibcFunctions(0x00100000U, codeBytes, fns);
    Require(fns.MemcpyPc == 0x00100000U + 4U * 4U, "memcpy discovery");
    Require(fns.MemcpyV6Pc == 0x00100000U + 128U * 4U, "memcpy_v6 discovery");
    Require(fns.MemmovePc == 0x00100000U + 16U * 4U, "memmove discovery");
    Require(fns.Memcpy4Pc == 0x00100000U + 34U * 4U, "memcpy4 discovery");
    Require(fns.Memclr4Pc == 0x00100000U + 44U * 4U, "memclr4 discovery");
    Require(fns.MemsetPc == 0x00100000U + 54U * 4U, "memset discovery");
    Require(fns.MemclrPc == 0x00100000U + 60U * 4U, "memclr discovery");
    Require(fns.MemsetWordsPc == 0x00100000U + 61U * 4U, "memset_w discovery");
    Require(fns.IdivmodPc == 0x00100000U + 70U * 4U, "idivmod discovery");
    Require(fns.UidivmodPc == 0x00100000U + 80U * 4U, "uidivmod discovery");
    Require(fns.LdivmodPc == 0x00100000U + 156U * 4U, "ldivmod discovery");
    Require(fns.UldivmodPc == 0x00100000U + 178U * 4U, "uldivmod discovery");
    Require(fns.F2lzPc == 0x00100000U + 192U * 4U, "f2lz discovery");
    Require(fns.F2ulzPc == 0x00100000U + 206U * 4U, "f2ulz discovery");
    Require(fns.StrlenPc == 0x00100000U + 94U * 4U, "strlen discovery");
    Require(fns.StrcmpPc == 0x00100000U + 104U * 4U, "strcmp discovery");
    Require(fns.StreqPc == 0x00100000U + 113U * 4U, "streq discovery");
    Require(fns.SeadRandomU32Pc == 0x00100000U + 138U * 4U, "sead_rand_u32 discovery");
    Require(fns.Count() == 18U, "all 18 RVCT/SDK functions discovered");

    // 2. Execution tests across single-page, multi-page, overlapping, and fault paths.
    HelperTestHarness h;
    auto& mem = h.Memory;
    std::string err;
    constexpr uint32_t kBase = 0x08000000U;
    Require(mem.MapRegion({"ram", kBase, 0x20000U, true, false, {}}, &err), err.c_str());
    auto& ctx = h.Context;
    auto& st = h.State;
    st.R[14] = 0x00123456U;

    // Single-page and multi-page memcpy.
    std::vector<uint8_t> srcData(10000U);
    for (size_t i = 0U; i < srcData.size(); ++i) srcData[i] = static_cast<uint8_t>((i * 37U + 11U) & 0xFFU);
    Require(mem.WriteBytes(kBase + 0x100U, srcData), "write srcData");
    st.R[0] = kBase + 0x5000U;
    st.R[1] = kBase + 0x100U;
    st.R[2] = static_cast<uint32_t>(srcData.size());
    auto flow = sm3dl_native_memcpy_fast_c(&ctx, &st);
    Require(flow.Kind == Sm3dlNativeGame::Sm3dlWholeAotFlowKind::Returned && flow.Pc == 0x00123456U, "memcpy return");
    Require(st.R[0] == kBase + 0x5000U, "memcpy preserves dst in R[0]");
    std::vector<uint8_t> dstData(srcData.size(), 0U);
    Require(mem.ReadBytes(kBase + 0x5000U, dstData) && dstData == srcData, "multi-page memcpy bytes");

    // Overlapping forward & backward memmove (both single-page and multi-page).
    st.R[0] = kBase + 0x5013U;
    st.R[1] = kBase + 0x5000U;
    st.R[2] = 6000U;
    flow = sm3dl_native_memmove_fast_c(&ctx, &st);
    Require(flow.Kind == Sm3dlNativeGame::Sm3dlWholeAotFlowKind::Returned, "memmove overlap fwd");
    std::vector<uint8_t> moved(6000U, 0U);
    Require(mem.ReadBytes(kBase + 0x5013U, moved) &&
            std::equal(moved.begin(), moved.end(), srcData.begin()), "memmove overlap fwd bytes");

    // Memclr and memset (including splatted word in R[2]).
    st.R[0] = kBase + 0x1000U;
    st.R[1] = 8500U;
    st.R[2] = 0x5A5A5A5AU;
    flow = sm3dl_native_memset_fast_c(&ctx, &st);
    Require(flow.Kind == Sm3dlNativeGame::Sm3dlWholeAotFlowKind::Returned, "memset return");
    std::vector<uint8_t> filled(8500U, 0U);
    Require(mem.ReadBytes(kBase + 0x1000U, filled), "read memset");
    for (uint8_t b : filled) Require(b == 0x5AU, "memset byte match");

    st.R[0] = kBase + 0x1000U;
    st.R[1] = 200U;
    flow = sm3dl_native_memclr_fast_c(&ctx, &st);
    Require(flow.Kind == Sm3dlNativeGame::Sm3dlWholeAotFlowKind::Returned, "memclr return");
    std::vector<uint8_t> cleared(200U, 0xFFU);
    Require(mem.ReadBytes(kBase + 0x1000U, cleared), "read memclr");
    for (uint8_t b : cleared) Require(b == 0U, "memclr zero");

    // Strlen, strcmp, streq across a 4 KiB page boundary (0x08000FF8..0x08001010).
    const char s1[] = "starboard_page_cross_alpha";
    const char s2[] = "starboard_page_cross_beta";
    Require(mem.WriteBytes(kBase + 0x0FF8U, std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(s1), sizeof(s1))), "write s1");
    Require(mem.WriteBytes(kBase + 0x2FF8U, std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(s1), sizeof(s1))), "write s1 copy");
    Require(mem.WriteBytes(kBase + 0x4FF8U, std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(s2), sizeof(s2))), "write s2");

    st.R[0] = kBase + 0x0FF8U;
    flow = sm3dl_native_strlen_fast_c(&ctx, &st);
    Require(flow.Kind == Sm3dlNativeGame::Sm3dlWholeAotFlowKind::Returned && st.R[0] == std::strlen(s1), "strlen cross-page");

    st.R[0] = kBase + 0x0FF8U;
    st.R[1] = kBase + 0x2FF8U;
    flow = sm3dl_native_strcmp_fast_c(&ctx, &st);
    Require(flow.Kind == Sm3dlNativeGame::Sm3dlWholeAotFlowKind::Returned && st.R[0] == 0U, "strcmp equal");
    st.R[0] = kBase + 0x0FF8U;
    st.R[1] = kBase + 0x4FF8U;
    flow = sm3dl_native_strcmp_fast_c(&ctx, &st);
    Require(flow.Kind == Sm3dlNativeGame::Sm3dlWholeAotFlowKind::Returned && static_cast<int32_t>(st.R[0]) < 0, "strcmp less");

    st.R[0] = kBase + 0x0FF8U;
    st.R[1] = kBase + 0x2FF8U;
    flow = sm3dl_native_streq_fast_c(&ctx, &st);
    Require(flow.Kind == Sm3dlNativeGame::Sm3dlWholeAotFlowKind::Returned && st.R[0] == 1U, "streq true");
    st.R[0] = kBase + 0x0FF8U;
    st.R[1] = kBase + 0x4FF8U;
    flow = sm3dl_native_streq_fast_c(&ctx, &st);
    Require(flow.Kind == Sm3dlNativeGame::Sm3dlWholeAotFlowKind::Returned && st.R[0] == 0U, "streq false");

    // Unmapped fault reporting.
    st.R[0] = 0x20000000U;
    st.R[1] = kBase + 0x100U;
    st.R[2] = 64U;
    flow = sm3dl_native_memcpy_fast_c(&ctx, &st);
    Require(flow.Kind == Sm3dlNativeGame::Sm3dlWholeAotFlowKind::MemoryFault, "memcpy unmapped fault");

#if defined(__aarch64__) && defined(__ELF__)
    // 3. Directly exercise the pure AArch64 leaf idivmod / uidivmod trampolines!
    const auto callFastAsm = [&](void (*fn)() noexcept, uint32_t r0, uint32_t r1, uint32_t lr,
                                 uint32_t& outR0, uint32_t& outR1, uint32_t& outW4) -> uint64_t {
        sm3dl::recomp::a32::GuestState gs{};
        Sm3dlNativeGame::Sm3dlAotArchitecturalState s(gs);
        s.R[0] = r0;
        s.R[1] = r1;
        s.R[14] = lr;
        uint64_t retX0 = 0U;
        uint64_t retX1 = 0U;
        uint32_t remBudget = 10U;
        register uint64_t x0 asm("x0") = 0U;
        register uint64_t x1 asm("x1") = 0U;
        register uint64_t x4 asm("x4") = remBudget;
        register void* x20 asm("x20") = &ctx;
        register void* x21 asm("x21") = &s;
        register void* x16 asm("x16") = reinterpret_cast<void*>(fn);
        asm volatile(
            "blr x16\n"
            : "+r"(x0), "+r"(x1), "+r"(x4)
            : "r"(x20), "r"(x21), "r"(x16)
            : "x2", "x5", "x6", "x7", "x8", "x9", "x10", "x11", "x12", "x13",
              "x14", "x15", "x17", "x30", "v0", "v1", "v2", "v3", "cc", "memory");
        retX0 = x0;
        retX1 = x1;
        outR0 = s.R[0];
        outR1 = s.R[1];
        outW4 = static_cast<uint32_t>(x4);
        Require(retX1 == 0U, "divmod Detail must be 0");
        return retX0;
    };
    uint32_t q = 0U, r = 0U, w4 = 0U;
    uint64_t f0 = callFastAsm(&sm3dl_fast_aeabi_idivmod_entry, static_cast<uint32_t>(-100), 7U, 0x0010ABCDU, q, r, w4);
    Require((f0 & 0xFFFFFFFFULL) == 0U && (f0 >> 32U) == 0x0010ABCDU && w4 == 9U, "idivmod flow & budget");
    Require(static_cast<int32_t>(q) == -14 && static_cast<int32_t>(r) == -2, "idivmod -100/7");
    f0 = callFastAsm(&sm3dl_fast_aeabi_idivmod_entry, 0x80000000U, 0xFFFFFFFFU, 0x0010ABCDU, q, r, w4);
    Require(q == 0x80000000U && r == 0U, "idivmod INT32_MIN/-1");
    f0 = callFastAsm(&sm3dl_fast_aeabi_idivmod_entry, 42U, 0U, 0x0010ABCDU, q, r, w4);
    Require(q == 0U && r == 42U, "idivmod div0");
    f0 = callFastAsm(&sm3dl_fast_aeabi_uidivmod_entry, 0xFFFFFFFDU, 10U, 0x0010BEEFU, q, r, w4);
    Require((f0 & 0xFFFFFFFFULL) == 0U && (f0 >> 32U) == 0x0010BEEFU && w4 == 9U, "uidivmod flow & budget");
    Require(q == (0xFFFFFFFDU / 10U) && r == (0xFFFFFFFDU % 10U), "uidivmod unsigned");
    f0 = callFastAsm(&sm3dl_fast_aeabi_uidivmod_entry, 99U, 0U, 0x0010BEEFU, q, r, w4);
    Require(q == 0U && r == 99U, "uidivmod div0");

    // 3b. Pure-leaf 64-bit ldivmod / uldivmod and float->int64/uint64 f2lz / f2ulz!
    const auto callFastAsm64 = [&](void (*fn)() noexcept, uint64_t a, uint64_t b, uint32_t lr,
                                   uint64_t& outLo, uint64_t& outHi, uint32_t& outW4) -> uint64_t {
        sm3dl::recomp::a32::GuestState gs{};
        Sm3dlNativeGame::Sm3dlAotArchitecturalState s(gs);
        s.R[0] = static_cast<uint32_t>(a);
        s.R[1] = static_cast<uint32_t>(a >> 32U);
        s.R[2] = static_cast<uint32_t>(b);
        s.R[3] = static_cast<uint32_t>(b >> 32U);
        s.R[14] = lr;
        uint64_t retX0 = 0U;
        uint64_t retX1 = 0U;
        register uint64_t x0 asm("x0") = 0U;
        register uint64_t x1 asm("x1") = 0U;
        register uint64_t x4 asm("x4") = 10U;
        register void* x20 asm("x20") = &ctx;
        register void* x21 asm("x21") = &s;
        register void* x16 asm("x16") = reinterpret_cast<void*>(fn);
        asm volatile(
            "blr x16\n"
            : "+r"(x0), "+r"(x1), "+r"(x4)
            : "r"(x20), "r"(x21), "r"(x16)
            : "x2", "x5", "x6", "x7", "x8", "x9", "x10", "x11", "x12", "x13",
              "x14", "x15", "x17", "x30", "v0", "cc", "memory");
        retX0 = x0;
        retX1 = x1;
        outLo = uint64_t{s.R[0]} | (uint64_t{s.R[1]} << 32U);
        outHi = uint64_t{s.R[2]} | (uint64_t{s.R[3]} << 32U);
        outW4 = static_cast<uint32_t>(x4);
        Require(retX1 == 0U, "64-bit fast asm Detail must be 0");
        return retX0;
    };
    uint64_t q64 = 0U, r64 = 0U;
    f0 = callFastAsm64(&sm3dl_fast_aeabi_ldivmod_entry,
                       static_cast<uint64_t>(int64_t{-1000000000000LL}),
                       static_cast<uint64_t>(int64_t{7000003LL}),
                       0x0010CAFEU, q64, r64, w4);
    Require((f0 & 0xFFFFFFFFULL) == 0U && (f0 >> 32U) == 0x0010CAFEU && w4 == 9U, "ldivmod flow");
    Require(static_cast<int64_t>(q64) == (-1000000000000LL / 7000003LL) &&
            static_cast<int64_t>(r64) == (-1000000000000LL % 7000003LL), "ldivmod signed 64-bit");
    f0 = callFastAsm64(&sm3dl_fast_aeabi_ldivmod_entry, 0x8000000000000000ULL,
                       0xFFFFFFFFFFFFFFFFULL, 0x0010CAFEU, q64, r64, w4);
    Require(q64 == 0x8000000000000000ULL && r64 == 0U, "ldivmod INT64_MIN/-1");
    f0 = callFastAsm64(&sm3dl_fast_aeabi_ldivmod_entry, 0x123456789ABCDEF0ULL,
                       0U, 0x0010CAFEU, q64, r64, w4);
    Require(q64 == 0U && r64 == 0x123456789ABCDEF0ULL, "ldivmod div0");

    f0 = callFastAsm64(&sm3dl_fast_aeabi_uldivmod_entry, 0xFEDCBA9876543210ULL,
                       1000000007ULL, 0x0010D00DU, q64, r64, w4);
    Require((f0 & 0xFFFFFFFFULL) == 0U && (f0 >> 32U) == 0x0010D00DU && w4 == 9U, "uldivmod flow");
    Require(q64 == (0xFEDCBA9876543210ULL / 1000000007ULL) &&
            r64 == (0xFEDCBA9876543210ULL % 1000000007ULL), "uldivmod unsigned 64-bit");
    f0 = callFastAsm64(&sm3dl_fast_aeabi_uldivmod_entry, 0xCAFEBABE12345678ULL,
                       0U, 0x0010D00DU, q64, r64, w4);
    Require(q64 == 0U && r64 == 0xCAFEBABE12345678ULL, "uldivmod div0");

    const auto floatBits = [](float f) -> uint32_t {
        uint32_t u = 0U;
        std::memcpy(&u, &f, sizeof(u));
        return u;
    };
    const auto checkF2lz = [&](uint32_t bits, int64_t expected, const char* msg) {
        uint64_t lo = 0U, hi = 0U;
        const uint64_t fl = callFastAsm64(&sm3dl_fast_aeabi_f2lz_entry, bits, 0U, 0x0010F210U, lo, hi, w4);
        Require((fl & 0xFFFFFFFFULL) == 0U && (fl >> 32U) == 0x0010F210U && w4 == 9U, msg);
        Require(static_cast<int64_t>(lo) == expected, msg);
    };
    checkF2lz(floatBits(0.0F), 0LL, "f2lz +0");
    checkF2lz(0x80000000U, 0LL, "f2lz -0");
    checkF2lz(0x00000001U, 0LL, "f2lz +denorm");
    checkF2lz(floatBits(1.999F), 1LL, "f2lz +1.999");
    checkF2lz(floatBits(-1.999F), -1LL, "f2lz -1.999");
    checkF2lz(floatBits(4611686018427387904.0F), 4611686018427387904LL, "f2lz +2^62");
    checkF2lz(floatBits(-9223372036854775808.0F), std::numeric_limits<int64_t>::min(), "f2lz -2^63");
    checkF2lz(floatBits(9223372036854775808.0F), std::numeric_limits<int64_t>::max(), "f2lz +2^63 sat");
    checkF2lz(0x7F800000U, std::numeric_limits<int64_t>::max(), "f2lz +Inf");
    checkF2lz(0xFF800000U, std::numeric_limits<int64_t>::min(), "f2lz -Inf");
    checkF2lz(0x7FC00000U, 0LL, "f2lz qNaN");
    checkF2lz(0x7F800001U, 0LL, "f2lz sNaN");

    const auto checkF2ulz = [&](uint32_t bits, uint64_t expected, const char* msg) {
        uint64_t lo = 0U, hi = 0U;
        const uint64_t fl = callFastAsm64(&sm3dl_fast_aeabi_f2ulz_entry, bits, 0U, 0x0010F220U, lo, hi, w4);
        Require((fl & 0xFFFFFFFFULL) == 0U && (fl >> 32U) == 0x0010F220U && w4 == 9U, msg);
        Require(lo == expected, msg);
    };
    checkF2ulz(floatBits(0.0F), 0ULL, "f2ulz +0");
    checkF2ulz(0x80000000U, 0ULL, "f2ulz -0");
    checkF2ulz(0x00000001U, 0ULL, "f2ulz +denorm");
    checkF2ulz(floatBits(1.999F), 1ULL, "f2ulz +1.999");
    checkF2ulz(floatBits(-0.5F), 0ULL, "f2ulz -0.5");
    checkF2ulz(floatBits(-100.0F), 0ULL, "f2ulz -100");
    checkF2ulz(floatBits(9223372036854775808.0F), 0x8000000000000000ULL, "f2ulz +2^63");
    checkF2ulz(floatBits(18446744073709551616.0F), std::numeric_limits<uint64_t>::max(), "f2ulz +2^64 sat");
    checkF2ulz(0x7F800000U, std::numeric_limits<uint64_t>::max(), "f2ulz +Inf");
    checkF2ulz(0xFF800000U, 0ULL, "f2ulz -Inf");
    checkF2ulz(0x7FC00000U, 0ULL, "f2ulz qNaN");
    checkF2ulz(0x7F800001U, 0ULL, "f2ulz sNaN");

    // 4. Directly exercise the pure-leaf AArch64 memcpy / memmove / memclr /
    //    memset / strlen / strcmp / streq entry points (single-page leaf +
    //    multi-page/overlap slow paths, x3 generation sync, fault handling).
    const auto callFastLibc = [&](void (*fn)() noexcept, uint32_t r0, uint32_t r1, uint32_t r2,
                                  uint32_t lr, uint32_t& outR0, uint64_t& outX3) -> uint64_t {
        sm3dl::recomp::a32::GuestState gs{};
        Sm3dlNativeGame::Sm3dlAotArchitecturalState s(gs);
        s.R[0] = r0;
        s.R[1] = r1;
        s.R[2] = r2;
        s.R[14] = lr;
        auto* fastGroups = reinterpret_cast<uint8_t*>(&mem) + 88U;
        uint64_t initGen = 0U;
        std::memcpy(&initGen, fastGroups - 32U, sizeof(initGen));
        register uint64_t x0 asm("x0") = 0U;
        register uint64_t x1 asm("x1") = 0U;
        register uint64_t x3 asm("x3") = initGen;
        register uint64_t x4 asm("x4") = 10U;
        register void* x20 asm("x20") = &ctx;
        register void* x21 asm("x21") = &s;
        register void* x22 asm("x22") = fastGroups;
        register void* x16 asm("x16") = reinterpret_cast<void*>(fn);
        asm volatile(
            "blr x16\n"
            : "+r"(x0), "+r"(x1), "+r"(x3), "+r"(x4), "+r"(x16)
            : "r"(x20), "r"(x21), "r"(x22)
            : "x2", "x5", "x6", "x7", "x8", "x9", "x10", "x11", "x12", "x13",
              "x14", "x15", "x17", "x30",
              "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
              "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
              "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31",
              "cc", "memory");
        outR0 = s.R[0];
        outX3 = x3;
        Require(x4 == 9U, "leaf libc budget decrement");
        uint64_t memGen = 0U;
        std::memcpy(&memGen, fastGroups - 32U, sizeof(memGen));
        Require(outX3 == memGen, "leaf libc x3 synced with mRangeGeneration");
        return x0;
    };

    // Single-page leaf memcpy across NEON 64B loops and all 32/16/8/4/2/1 tails.
    uint32_t outR0 = 0U;
    uint64_t outX3 = 0U;
    for (uint32_t sz : {0U, 1U, 7U, 15U, 16U, 31U, 32U, 48U, 63U, 64U, 65U, 79U, 127U, 128U, 129U, 255U, 513U}) {
        std::vector<uint8_t> pat(sz);
        for (uint32_t i = 0U; i < sz; ++i) pat[i] = static_cast<uint8_t>((i * 29U + sz) & 0xFFU);
        if (sz != 0U) Require(mem.WriteBytes(kBase + 0x2000U, pat), "leaf write pat");
        Require(mem.Fill(kBase + 0x2400U, sz + 32U, 0xCCU), "leaf poison dst");
        const uint64_t genBefore = mem.WriteGeneration();
        const uint64_t f = callFastLibc(&sm3dl_fast_memcpy_entry, kBase + 0x2400U, kBase + 0x2000U, sz, 0x00109999U, outR0, outX3);
        Require((f & 0xFFFFFFFFULL) == 0U && (f >> 32U) == 0x00109999U, "leaf memcpy return");
        if (sz != 0U) {
            Require(mem.WriteGeneration() == genBefore + 1U, "leaf memcpy gen bump");
            std::vector<uint8_t> got(sz, 0U);
            Require(mem.ReadBytes(kBase + 0x2400U, got) && got == pat, "leaf memcpy data match");
        }
        uint8_t guard = 0U;
        Require(mem.Read8(kBase + 0x2400U + sz, &guard) && guard == 0xCCU, "leaf memcpy no overrun");
    }
    // Single-page leaf memmove forward overlaps (dst < src, shifts 1, 7, 33, 63) across 64B NEON loop.
    for (uint32_t shift : {1U, 7U, 33U, 63U}) {
        constexpr uint32_t kLen = 195U;
        std::vector<uint8_t> ov(kLen);
        for (uint32_t i = 0U; i < kLen; ++i) ov[i] = static_cast<uint8_t>((i * 17U + shift) & 0xFFU);
        Require(mem.WriteBytes(kBase + 0x2800U + shift, ov), "leaf ov write");
        (void)callFastLibc(&sm3dl_fast_memmove_entry, kBase + 0x2800U, kBase + 0x2800U + shift, kLen, 0x0010999AU, outR0, outX3);
        std::vector<uint8_t> got(kLen, 0U);
        Require(mem.ReadBytes(kBase + 0x2800U, got) && got == ov, "leaf memmove fwd overlap NEON");
    }
    // Single-page leaf memclr & memset across NEON 64B loops and all tails.
    for (uint32_t sz : {0U, 1U, 15U, 16U, 31U, 48U, 63U, 64U, 65U, 129U, 319U}) {
        Require(mem.Fill(kBase + 0x2C00U, sz + 16U, 0xEEU), "leaf fill poison");
        (void)callFastLibc(&sm3dl_fast_memset_entry, kBase + 0x2C00U, sz, 0x37U, 0x0010999BU, outR0, outX3);
        if (sz != 0U) {
            std::vector<uint8_t> got(sz, 0U);
            Require(mem.ReadBytes(kBase + 0x2C00U, got), "leaf memset read");
            for (uint8_t b : got) Require(b == 0x37U, "leaf memset byte match");
        }
        uint8_t guard = 0U;
        Require(mem.Read8(kBase + 0x2C00U + sz, &guard) && guard == 0xEEU, "leaf memset no overrun");
        (void)callFastLibc(&sm3dl_fast_memclr_entry, kBase + 0x2C00U, sz, 0U, 0x0010999CU, outR0, outX3);
        if (sz != 0U) {
            std::vector<uint8_t> got(sz, 0xFFU);
            Require(mem.ReadBytes(kBase + 0x2C00U, got), "leaf memclr read");
            for (uint8_t b : got) Require(b == 0U, "leaf memclr byte zero");
        }
        Require(mem.Read8(kBase + 0x2C00U + sz, &guard) && guard == 0xEEU, "leaf memclr no overrun");
    }

    // Leaf memmove backward overlap (slow path) and forward overlap (leaf path).
    std::vector<uint8_t> mvPat(40U);
    for (uint32_t i = 0U; i < 40U; ++i) mvPat[i] = static_cast<uint8_t>(i + 1U);
    Require(mem.WriteBytes(kBase + 0x3100U, mvPat), "leaf mv write");
    callFastLibc(&sm3dl_fast_memmove_entry, kBase + 0x3108U, kBase + 0x3100U, 40U, 0x0010AAAAU, outR0, outX3);
    std::vector<uint8_t> mvGot(40U, 0U);
    Require(mem.ReadBytes(kBase + 0x3108U, mvGot) && mvGot == mvPat, "leaf memmove backward overlap");
    callFastLibc(&sm3dl_fast_memmove_entry, kBase + 0x3104U, kBase + 0x3108U, 40U, 0x0010AAAAU, outR0, outX3);
    Require(mem.ReadBytes(kBase + 0x3104U, mvGot) && mvGot == mvPat, "leaf memmove forward overlap");

    // Leaf memclr & memset (single-page + cross-page).
    callFastLibc(&sm3dl_fast_memset_entry, kBase + 0x3200U, 77U, 0xA5A5A5A5U, 0x0010BBBBU, outR0, outX3);
    std::vector<uint8_t> msGot(77U, 0U);
    Require(mem.ReadBytes(kBase + 0x3200U, msGot), "leaf memset read");
    for (uint8_t b : msGot) Require(b == 0xA5U, "leaf memset byte");
    callFastLibc(&sm3dl_fast_memclr_entry, kBase + 0x3200U, 35U, 0xFFFFFFFFU, 0x0010BBBBU, outR0, outX3);
    std::vector<uint8_t> mcGot(35U, 0xFFU);
    Require(mem.ReadBytes(kBase + 0x3200U, mcGot), "leaf memclr read");
    for (uint8_t b : mcGot) Require(b == 0U, "leaf memclr zero");

    // Leaf strlen / strcmp / streq (both single-page leaf and cross-page fallback).
    const char aStr[] = "starboard_leaf_fast";
    const char bStr[] = "starboard_leaf_fast";
    const char cStr[] = "starboard_leaf_slow";
    Require(mem.WriteBytes(kBase + 0x3300U, std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(aStr), sizeof(aStr))), "leaf aStr");
    Require(mem.WriteBytes(kBase + 0x3400U, std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(bStr), sizeof(bStr))), "leaf bStr");
    Require(mem.WriteBytes(kBase + 0x3500U, std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(cStr), sizeof(cStr))), "leaf cStr");
    callFastLibc(&sm3dl_fast_strlen_entry, kBase + 0x3300U, 0U, 0U, 0x0010CCCCU, outR0, outX3);
    Require(outR0 == std::strlen(aStr), "leaf strlen single-page");
    callFastLibc(&sm3dl_fast_strlen_entry, kBase + 0x0FF8U, 0U, 0U, 0x0010CCCCU, outR0, outX3);
    Require(outR0 == std::strlen(s1), "leaf strlen cross-page");
    callFastLibc(&sm3dl_fast_strcmp_entry, kBase + 0x3300U, kBase + 0x3400U, 0U, 0x0010CCCCU, outR0, outX3);
    Require(outR0 == 0U, "leaf strcmp eq");
    callFastLibc(&sm3dl_fast_strcmp_entry, kBase + 0x3300U, kBase + 0x3500U, 0U, 0x0010CCCCU, outR0, outX3);
    Require(static_cast<int32_t>(outR0) < 0, "leaf strcmp lt");
    callFastLibc(&sm3dl_fast_streq_entry, kBase + 0x3300U, kBase + 0x3400U, 0U, 0x0010CCCCU, outR0, outX3);
    Require(outR0 == 1U, "leaf streq true");
    callFastLibc(&sm3dl_fast_streq_entry, kBase + 0x3300U, kBase + 0x3500U, 0U, 0x0010CCCCU, outR0, outX3);
    Require(outR0 == 0U, "leaf streq false");
    callFastLibc(&sm3dl_fast_streq_entry, kBase + 0x0FF8U, kBase + 0x2FF8U, 0U, 0x0010CCCCU, outR0, outX3);
    Require(outR0 == 1U, "leaf streq cross-page true");

    // Exhaustive NEON 16B strlen/strcmp/streq edge cases:
    // - lengths 0, 1, 15, 16, 17, 31, 32, 48, 65
    // - garbage bytes differing AFTER NUL inside the same 16B vector
    // - exact 16-byte page boundary (offset 4080, w12 == 16 -> w12 == 0)
    // - shorter vs longer prefixes where NUL is in b before a
    {
        const char bufA[24] = {'a','b','c','\0','X','X','X','X','1','2','3','4','5','6','7','8','!','\0'};
        const char bufB[24] = {'a','b','c','\0','Y','Y','Y','Y','9','9','9','9','9','9','9','9','?','\0'};
        Require(mem.WriteBytes(kBase + 0x6000U, std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(bufA), 24U)), "bufA");
        Require(mem.WriteBytes(kBase + 0x6100U, std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(bufB), 24U)), "bufB");
        callFastLibc(&sm3dl_fast_strlen_entry, kBase + 0x6000U, 0U, 0U, 0x0010CC01U, outR0, outX3);
        Require(outR0 == 3U, "neon strlen stops at first NUL");
        callFastLibc(&sm3dl_fast_strcmp_entry, kBase + 0x6000U, kBase + 0x6100U, 0U, 0x0010CC01U, outR0, outX3);
        Require(outR0 == 0U, "neon strcmp ignores garbage after NUL");
        callFastLibc(&sm3dl_fast_streq_entry, kBase + 0x6000U, kBase + 0x6100U, 0U, 0x0010CC01U, outR0, outX3);
        Require(outR0 == 1U, "neon streq ignores garbage after NUL");

        // Exact 16-byte page-boundary crossing at offset 0xFF0 (4080 -> w12 == 16).
        const char longStr[] = "0123456789ABCDEF_crosses_at_exact_16B_boundary";
        const char longDiff[] = "0123456789ABCDEF_crosses_at_exact_16B_boundarZ";
        Require(mem.WriteBytes(kBase + 0x6FF0U, std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(longStr), sizeof(longStr))), "longStr");
        Require(mem.WriteBytes(kBase + 0x8FF0U, std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(longStr), sizeof(longStr))), "longStr2");
        Require(mem.WriteBytes(kBase + 0xAFF0U, std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(longDiff), sizeof(longDiff))), "longDiff");
        callFastLibc(&sm3dl_fast_strlen_entry, kBase + 0x6FF0U, 0U, 0U, 0x0010CC02U, outR0, outX3);
        Require(outR0 == std::strlen(longStr), "neon strlen exact 16B page boundary");
        callFastLibc(&sm3dl_fast_strcmp_entry, kBase + 0x6FF0U, kBase + 0x8FF0U, 0U, 0x0010CC02U, outR0, outX3);
        Require(outR0 == 0U, "neon strcmp exact 16B page boundary eq");
        callFastLibc(&sm3dl_fast_strcmp_entry, kBase + 0x6FF0U, kBase + 0xAFF0U, 0U, 0x0010CC02U, outR0, outX3);
        Require(static_cast<int32_t>(outR0) == ('y' - 'Z'), "neon strcmp exact 16B page boundary diff");
        callFastLibc(&sm3dl_fast_streq_entry, kBase + 0x6FF0U, kBase + 0x8FF0U, 0U, 0x0010CC02U, outR0, outX3);
        Require(outR0 == 1U, "neon streq exact 16B page boundary eq");
        callFastLibc(&sm3dl_fast_streq_entry, kBase + 0x6FF0U, kBase + 0xAFF0U, 0U, 0x0010CC02U, outR0, outX3);
        Require(outR0 == 0U, "neon streq exact 16B page boundary ne");

        // Multi-chunk single-page strings across lengths 0..65 and single-byte diffs at every index.
        for (uint32_t len : {0U, 1U, 15U, 16U, 17U, 31U, 32U, 48U, 65U}) {
            std::vector<uint8_t> sa(len + 1U, 'a');
            sa[len] = 0U;
            Require(mem.WriteBytes(kBase + 0x6200U, sa), "neon len sa");
            Require(mem.WriteBytes(kBase + 0x6300U, sa), "neon len sb");
            callFastLibc(&sm3dl_fast_strlen_entry, kBase + 0x6200U, 0U, 0U, 0x0010CC03U, outR0, outX3);
            Require(outR0 == len, "neon strlen len sweep");
            callFastLibc(&sm3dl_fast_strcmp_entry, kBase + 0x6200U, kBase + 0x6300U, 0U, 0x0010CC03U, outR0, outX3);
            Require(outR0 == 0U, "neon strcmp len sweep eq");
            callFastLibc(&sm3dl_fast_streq_entry, kBase + 0x6200U, kBase + 0x6300U, 0U, 0x0010CC03U, outR0, outX3);
            Require(outR0 == 1U, "neon streq len sweep eq");
            if (len > 0U) {
                std::vector<uint8_t> sb = sa;
                sb[len - 1U] = 'b';
                Require(mem.WriteBytes(kBase + 0x6300U, sb), "neon diff sb");
                callFastLibc(&sm3dl_fast_strcmp_entry, kBase + 0x6200U, kBase + 0x6300U, 0U, 0x0010CC03U, outR0, outX3);
                Require(static_cast<int32_t>(outR0) == ('a' - 'b'), "neon strcmp diff at last char");
                callFastLibc(&sm3dl_fast_streq_entry, kBase + 0x6200U, kBase + 0x6300U, 0U, 0x0010CC03U, outR0, outX3);
                Require(outR0 == 0U, "neon streq diff at last char");
                // Shorter b (NUL in b while a has no NUL in same 16B chunk).
                sb[len - 1U] = 0U;
                Require(mem.WriteBytes(kBase + 0x6300U, sb), "neon short sb");
                callFastLibc(&sm3dl_fast_strcmp_entry, kBase + 0x6200U, kBase + 0x6300U, 0U, 0x0010CC03U, outR0, outX3);
                Require(static_cast<int32_t>(outR0) == 'a', "neon strcmp longer a vs shorter b");
                callFastLibc(&sm3dl_fast_streq_entry, kBase + 0x6200U, kBase + 0x6300U, 0U, 0x0010CC03U, outR0, outX3);
                Require(outR0 == 0U, "neon streq longer a vs shorter b");
            }
        }
    }

    // Leaf + cross-page sead::Random::getU32 parity check.
    auto refStep = [](std::array<uint32_t, 4>& s) noexcept -> uint32_t {
        uint32_t t = s[0] ^ (s[0] << 11U);
        t ^= t >> 8U;
        t ^= s[3] ^ (s[3] >> 19U);
        s = {s[1], s[2], s[3], t};
        return t;
    };
    for (uint32_t addr : {kBase + 0x3600U, kBase + 0x0FF8U}) {
        std::array<uint32_t, 4> refState{0x12345678U, 0x9ABCDEF0U, 0xCAFEBABEU, 0xDEADBEEFU};
        Require(mem.WriteBytes(addr, std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(refState.data()), 16U)),
                "write sead_rand seed");
        for (int iter = 0; iter < 8; ++iter) {
            const uint32_t expected = refStep(refState);
            const uint64_t f = callFastLibc(&sm3dl_fast_sead_random_u32_entry, addr, 0U, 0U, 0x0010DDDDU, outR0, outX3);
            Require((f & 0xFFFFFFFFULL) == 0U && (f >> 32U) == 0x0010DDDDU, "sead_rand return flow");
            Require(outR0 == expected, "sead_rand exact xorshift128 output");
            std::array<uint32_t, 4> gotState{};
            Require(mem.ReadBytes(addr, std::span<uint8_t>(reinterpret_cast<uint8_t*>(gotState.data()), 16U)) &&
                        gotState == refState,
                    "sead_rand exact state rotation");
        }
    }
    st.R[0] = 0x20000000U;
    flow = sm3dl_native_sead_random_u32_fast_c(&ctx, &st);
    Require(flow.Kind == Sm3dlNativeGame::Sm3dlWholeAotFlowKind::MemoryFault, "sead_rand unmapped fault");

    // 12 standard CTR SDK OS/math/GX leaf HLEs: discovery + bit-exact execution
    // across single-page leaf, cross-page slow path, aliasing, and boundary values.
    {
        std::vector<uint32_t> sdkWords;
        auto pushFn = [&](std::initializer_list<uint32_t> words) -> uint32_t {
            const uint32_t pc = 0x00100000U + static_cast<uint32_t>(sdkWords.size() * 4U);
            sdkWords.insert(sdkWords.end(), words.begin(), words.end());
            sdkWords.push_back(0xE1A00000U);
            return pc;
        };
        const uint32_t pPhys1 = pushFn({
            0xE1A00000U, 0xE280133BU, 0xE3510302U, 0xE3A01000U, 0x32801303U, 0x3A000006U,
            0xE28024E1U, 0xE3520606U, 0x3A000002U, 0xE280220FU, 0xE25226F6U, 0x1A000000U,
            0xE28014F9U, 0xE1A00001U, 0xE12FFF1EU,
        });
        const uint32_t pVecAdd = pushFn({
            0xEC910A03U, 0xECD21A03U, 0xEE303A21U, 0xEE703A82U, 0xEE314A22U, 0xEC803A03U, 0xE12FFF1EU,
        });
        const uint32_t pVecSub = pushFn({
            0xEC910A03U, 0xECD21A03U, 0xEE303A61U, 0xEE703AC2U, 0xEE314A62U, 0xEC803A03U, 0xE12FFF1EU,
        });
        const uint32_t pVecMul = pushFn({
            0xEC910A03U, 0xECD21A03U, 0xEE203A21U, 0xEE603A82U, 0xEE214A22U, 0xEC803A03U, 0xE12FFF1EU,
        });
        const uint32_t pVecDiv = pushFn({
            0xEC910A03U, 0xECD21A03U, 0xEE803A21U, 0xEEC03A82U, 0xEE814A22U, 0xEC803A03U, 0xE12FFF1EU,
        });
        const uint32_t pM34V1 = pushFn({
            0xEC910A0CU, 0xEC926A03U, 0xEE401A06U, 0xEE423A06U, 0xEE445A06U,
            0xEE401AA6U, 0xEE423AA6U, 0xEE445AA6U, 0xEE411A07U, 0xEE433A07U,
            0xEE455A07U, 0xEDC01A00U, 0xEDC03A01U, 0xEDC05A02U, 0xE12FFF1EU,
        });
        const uint32_t pM34V2 = pushFn({
            0xEC910A0CU, 0xEC926A03U, 0xEE401A06U, 0xEE423A06U, 0xEE445A06U,
            0xEE401AA6U, 0xEE423AA6U, 0xEE445AA6U, 0xEE411A07U, 0xEE433A07U,
            0xEE455A07U, 0xEDC01A00U, 0xEDC03A01U, 0xEDC05A02U, 0xE12FFF1EU,
        });
        const uint32_t pM33V = pushFn({
            0xEC910A09U, 0xECD24A03U, 0xEE206A24U, 0xEE616AA4U, 0xEE237A24U,
            0xEE006A85U, 0xEE426A05U, 0xEE037A85U, 0xEE016A25U, 0xEE426AA5U,
            0xEE047A25U, 0xEC806A03U, 0xE12FFF1EU,
        });
        const uint32_t pM34VSr = pushFn({
            0xEC910A0CU, 0xEDD21A00U, 0xEDD23A01U, 0xEDD25A02U, 0xEE206A21U,
            0xEE626A21U, 0xEE247A21U, 0xEE006AA3U, 0xEE426AA3U, 0xEE047AA3U,
            0xEE016A25U, 0xEE436A25U, 0xEE057A25U, 0xEC806A03U, 0xE12FFF1EU,
        });
        const uint32_t pM34M = pushFn({
            0xED2D8B06U, 0xEDD11A03U, 0xEDD13A07U, 0xEDD15A0BU, 0xECB26A04U,
            0xED91AA00U, 0xEDD1AA04U, 0xEE260A0AU, 0xEE660A8AU, 0xEE271A0AU,
            0xEE471A8AU, 0xED91AA08U, 0xEE262A2AU, 0xEE662AAAU, 0xEE273A2AU,
            0xEE473AAAU, 0xECB28A04U, 0xEDD1AA01U, 0xEE264A0AU, 0xEE664A8AU,
            0xEE275A0AU, 0xEE475A8AU, 0xEC926A04U, 0xED91AA05U, 0xEE080A2AU,
            0xEE480AAAU, 0xEE091A2AU, 0xEE491AAAU, 0xEDD1AA09U, 0xEE082A0AU,
            0xEE482A8AU, 0xEE093A0AU, 0xEE493A8AU, 0xED91AA02U, 0xEE084A2AU,
            0xEE484AAAU, 0xEE095A2AU, 0xEE495AAAU, 0xEDD1AA06U, 0xEE060A0AU,
            0xEE460A8AU, 0xEE071A0AU, 0xEE471A8AU, 0xED91AA0AU, 0xEE062A2AU,
            0xEE462AAAU, 0xEE073A2AU, 0xEE473AAAU, 0xEE064A0AU, 0xEE464A8AU,
            0xEE075A0AU, 0xEE475A8AU, 0xECBD8B06U, 0xE1A01000U, 0xECA10A04U,
            0xEC812A08U, 0xE12FFF1EU,
        });
        const uint32_t pM44C = pushFn({
            0xE1510000U, 0x012FFF1EU, 0xEC910A10U, 0xEC800A10U, 0xE12FFF1EU,
        });
        const uint32_t pSM34 = pushFn({
            0xECB10A0CU, 0xE5802004U, 0xED800A04U, 0xEDC00A03U, 0xED801A02U,
            0xEDC01A00U, 0xED802A08U, 0xEDC02A07U, 0xED803A06U, 0xEDC03A05U,
            0xED804A0CU, 0xEDC04A0BU, 0xED805A0AU, 0xEDC05A09U, 0xE12FFF1EU,
        });
        const uint32_t pSM44 = pushFn({
            0xECB10A10U, 0xE5802004U, 0xED800A04U, 0xEDC00A03U, 0xED801A02U,
            0xEDC01A00U, 0xED802A08U, 0xEDC02A07U, 0xED803A06U, 0xEDC03A05U,
            0xED804A0CU, 0xEDC04A0BU, 0xED805A0AU, 0xEDC05A09U, 0xED806A10U,
            0xEDC06A0FU, 0xED807A0EU, 0xEDC07A0DU, 0xE12FFF1EU,
        });
        Sm3dlNativeGame::CtrFastLibcFunctions sdkFound{};
        Sm3dlNativeGame::FindCtrFastLibcFunctions(
            0x00100000U,
            std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(sdkWords.data()),
                                     sdkWords.size() * 4U),
            sdkFound);
        Require(sdkFound.GetPhysicalAddressPcs.Count == 1U && sdkFound.GetPhysicalAddressPcs.Pcs[0] == pPhys1 &&
                    sdkFound.Vec3AddPcs.First() == pVecAdd && sdkFound.Vec3SubPcs.First() == pVecSub &&
                    sdkFound.Vec3MulPcs.First() == pVecMul && sdkFound.Vec3DivPcs.First() == pVecDiv &&
                    sdkFound.Mtx34MultVecPcs.Count == 2U && sdkFound.Mtx34MultVecPcs.Pcs[0] == pM34V1 &&
                    sdkFound.Mtx34MultVecPcs.Pcs[1] == pM34V2 &&
                    sdkFound.Mtx33MultVecPcs.First() == pM33V && sdkFound.Mtx34MultVecSrPcs.First() == pM34VSr &&
                    sdkFound.Mtx34MultPcs.First() == pM34M && sdkFound.Mtx44CopyPcs.First() == pM44C &&
                    sdkFound.SetMtx34Pcs.First() == pSM34 && sdkFound.SetMtx44Pcs.First() == pSM44,
                "FindCtrFastLibcFunctions must discover all 12 CTR SDK OS/math/GX routines and duplicate copies");

        // GetPhysicalAddress boundary verification.
        for (const std::pair<uint32_t, uint32_t> tc : {
                 std::pair<uint32_t, uint32_t>{0x13FFFFFFU, 0U},
                 std::pair<uint32_t, uint32_t>{0x14000000U, 0x20000000U},
                 std::pair<uint32_t, uint32_t>{0x1BFFFFFFU, 0x27FFFFFFU},
                 std::pair<uint32_t, uint32_t>{0x1C000000U, 0U},
                 std::pair<uint32_t, uint32_t>{0x1EFFFFFFU, 0U},
                 std::pair<uint32_t, uint32_t>{0x1F000000U, 0x18000000U},
                 std::pair<uint32_t, uint32_t>{0x1F600000U, 0x18600000U},
                 std::pair<uint32_t, uint32_t>{0x1F600001U, 0U}}) {
            callFastLibc(&sm3dl_fast_get_phys_addr_entry, tc.first, 0U, 0U, 0x0010EE00U, outR0, outX3);
            Require(outR0 == tc.second &&
                        outR0 == Sm3dlNativeGame::ExecuteCtrFastGetPhysicalAddress(tc.first),
                    "leaf GetPhysicalAddress boundary parity");
        }

        auto writeFloats = [&](uint32_t addr, const float* vals, size_t n) {
            Require(mem.WriteBytes(addr, std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(vals), n * 4U)),
                    "write floats");
        };
        auto readU32s = [&](uint32_t addr, size_t n) {
            std::vector<uint32_t> out(n, 0U);
            Require(mem.ReadBytes(addr, std::span<uint8_t>(reinterpret_cast<uint8_t*>(out.data()), n * 4U)),
                    "read u32s");
            return out;
        };

        // Non-trivial floats that distinguish fused FMA from ARMv6 non-fused vmla.f32.
        const float vA[3] = {1.00000012F, -0.0F, 3.1415927F};
        const float vB[3] = {1.00000024F, -0.0F, -2.7182818F};
        const float mA[12] = {
            1.00000012F, -0.33333334F, 0.7777778F, -1.00000024F,
            0.25F,       -1.4142135F,  0.57735026F, 2.5F,
            -0.8660254F,  0.12345679F, -0.0F,      -3.125F,
        };
        const float mB[12] = {
            0.99999994F,  0.6666667F, -0.11111111F, 4.125F,
            -0.5F,        0.70710677F, 0.8164966F, -0.0F,
            0.4472136F,  -0.9876543F,  1.7320508F,  0.0625F,
        };
        const float m44[16] = {
            1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F, 7.0F, 8.0F,
            9.0F, 10.0F, 11.0F, 12.0F, 13.0F, 14.0F, 15.0F, 16.0F,
        };

        // Test single-page, cross-page, and aliased dst==a for VEC3 ops.
        for (const uint32_t baseOff : {0x4000U, 0x0FF8U}) {
            const uint32_t addrA = kBase + baseOff;
            const uint32_t addrB = kBase + baseOff + 0x100U;
            const uint32_t addrRef = kBase + baseOff + 0x200U;
            const uint32_t addrGot = kBase + baseOff + 0x300U;
            uint32_t fault = 0U;
            struct VecCase { void (*fn)() noexcept; Sm3dlNativeGame::CtrVec3Op op; };
            for (const VecCase vc : {
                     VecCase{&sm3dl_fast_vec3_add_entry, Sm3dlNativeGame::CtrVec3Op::Add},
                     VecCase{&sm3dl_fast_vec3_sub_entry, Sm3dlNativeGame::CtrVec3Op::Sub},
                     VecCase{&sm3dl_fast_vec3_mul_entry, Sm3dlNativeGame::CtrVec3Op::Mul},
                     VecCase{&sm3dl_fast_vec3_div_entry, Sm3dlNativeGame::CtrVec3Op::Div}}) {
                writeFloats(addrA, vA, 3U);
                writeFloats(addrB, vB, 3U);
                Require(Sm3dlNativeGame::ExecuteCtrFastVec3Op(mem, addrRef, addrA, addrB, vc.op, fault), "ref vec3");
                callFastLibc(vc.fn, addrGot, addrA, addrB, 0x0010EE01U, outR0, outX3);
                Require(readU32s(addrGot, 3U) == readU32s(addrRef, 3U), "leaf vec3 bit-exact parity");
                // Aliasing dst == a.
                callFastLibc(vc.fn, addrA, addrA, addrB, 0x0010EE01U, outR0, outX3);
                Require(readU32s(addrA, 3U) == readU32s(addrRef, 3U), "leaf vec3 alias dst==a");
            }

            // MTX34MultVec, MTX33MultVec, MTX34MultVecSR.
            writeFloats(addrA, mA, 12U);
            writeFloats(addrB, vA, 3U);
            Require(Sm3dlNativeGame::ExecuteCtrFastMtx34MultVec(mem, addrRef, addrA, addrB, fault), "ref m34v");
            callFastLibc(&sm3dl_fast_mtx34_mult_vec_entry, addrGot, addrA, addrB, 0x0010EE02U, outR0, outX3);
            Require(readU32s(addrGot, 3U) == readU32s(addrRef, 3U), "leaf mtx34_mult_vec bit-exact");
            callFastLibc(&sm3dl_fast_mtx34_mult_vec_entry, addrB, addrA, addrB, 0x0010EE02U, outR0, outX3);
            Require(readU32s(addrB, 3U) == readU32s(addrRef, 3U), "leaf mtx34_mult_vec alias dst==v");

            writeFloats(addrB, vA, 3U);
            Require(Sm3dlNativeGame::ExecuteCtrFastMtx33MultVec(mem, addrRef, addrA, addrB, fault), "ref m33v");
            callFastLibc(&sm3dl_fast_mtx33_mult_vec_entry, addrGot, addrA, addrB, 0x0010EE03U, outR0, outX3);
            Require(readU32s(addrGot, 3U) == readU32s(addrRef, 3U), "leaf mtx33_mult_vec bit-exact");

            Require(Sm3dlNativeGame::ExecuteCtrFastMtx34MultVecSr(mem, addrRef, addrA, addrB, fault), "ref m34sr");
            callFastLibc(&sm3dl_fast_mtx34_mult_vec_sr_entry, addrGot, addrA, addrB, 0x0010EE04U, outR0, outX3);
            Require(readU32s(addrGot, 3U) == readU32s(addrRef, 3U), "leaf mtx34_mult_vec_sr bit-exact");

            // MTX34Mult (distinct + aliased dst==a and dst==b).
            writeFloats(addrA, mA, 12U);
            writeFloats(addrB, mB, 12U);
            Require(Sm3dlNativeGame::ExecuteCtrFastMtx34Mult(mem, addrRef, addrA, addrB, fault), "ref m34m");
            callFastLibc(&sm3dl_fast_mtx34_mult_entry, addrGot, addrA, addrB, 0x0010EE05U, outR0, outX3);
            Require(readU32s(addrGot, 12U) == readU32s(addrRef, 12U), "leaf mtx34_mult bit-exact");
            callFastLibc(&sm3dl_fast_mtx34_mult_entry, addrA, addrA, addrB, 0x0010EE05U, outR0, outX3);
            Require(readU32s(addrA, 12U) == readU32s(addrRef, 12U), "leaf mtx34_mult alias dst==a");
            writeFloats(addrA, mA, 12U);
            callFastLibc(&sm3dl_fast_mtx34_mult_entry, addrB, addrA, addrB, 0x0010EE05U, outR0, outX3);
            Require(readU32s(addrB, 12U) == readU32s(addrRef, 12U), "leaf mtx34_mult alias dst==b");

            // MTX44Copy + SetMtx34 + SetMtx44.
            writeFloats(addrA, m44, 16U);
            callFastLibc(&sm3dl_fast_mtx44_copy_entry, addrGot, addrA, 0U, 0x0010EE06U, outR0, outX3);
            Require(readU32s(addrGot, 16U) == readU32s(addrA, 16U), "leaf mtx44_copy bit-exact");
            callFastLibc(&sm3dl_fast_mtx44_copy_entry, addrA, addrA, 0U, 0x0010EE06U, outR0, outX3);
            Require(readU32s(addrA, 16U) == readU32s(addrGot, 16U), "leaf mtx44_copy self no-op");

            constexpr uint32_t kCmdHdr = 0x000B02C1U;
            Require(Sm3dlNativeGame::ExecuteCtrFastSetMtx(mem, addrRef, addrA, kCmdHdr, 3U, fault), "ref set_mtx34");
            callFastLibc(&sm3dl_fast_set_mtx34_entry, addrGot, addrA, kCmdHdr, 0x0010EE07U, outR0, outX3);
            Require(readU32s(addrGot, 13U) == readU32s(addrRef, 13U), "leaf set_mtx34 bit-exact");

            Require(Sm3dlNativeGame::ExecuteCtrFastSetMtx(mem, addrRef, addrA, kCmdHdr, 4U, fault), "ref set_mtx44");
            callFastLibc(&sm3dl_fast_set_mtx44_entry, addrGot, addrA, kCmdHdr, 0x0010EE08U, outR0, outX3);
            Require(readU32s(addrGot, 17U) == readU32s(addrRef, 17U), "leaf set_mtx44 bit-exact");
        }

        // CTR SDK graphics command-buffer routines: MakePaddingCommand,
        // MakeJumpCommand, CommandBufferJumpHelper::Put, Uniform::MakeLoadCommand.
        {
            std::vector<uint32_t> grWords;
            const auto appendGr = [&](std::initializer_list<uint32_t> insns) -> uint32_t {
                const uint32_t pc = 0x00100000U + static_cast<uint32_t>(grWords.size() * 4U);
                grWords.insert(grWords.end(), insns.begin(), insns.end());
                grWords.push_back(0xE1A00000U);
                return pc;
            };
            const auto encodeBl = [](uint32_t blPc, uint32_t targetPc) -> uint32_t {
                const int32_t disp = (static_cast<int32_t>(targetPc) - static_cast<int32_t>(blPc + 8U)) >> 2;
                return 0xEB000000U | (static_cast<uint32_t>(disp) & 0x00FFFFFFU);
            };
            // Embed GetPhysicalAddress + __aeabi_memcpy4 so Pass 2/3 can validate BL targets.
            const uint32_t pPhys = appendGr({
                0xE1A00000U, 0xE280133BU, 0xE3510302U, 0xE3A01000U, 0x32801303U, 0x3A000006U,
                0xE28024E1U, 0xE3520606U, 0x3A000002U, 0xE280220FU, 0xE25226F6U, 0x1A000000U,
                0xE28014F9U, 0xE1A00001U, 0xE12FFF1EU,
            });
            const uint32_t pMc4 = appendGr({
                0xE92D47F0U, 0xE2522020U, 0x3A000009U, 0xE8B10078U,
                0xF5D1F040U, 0xE8B10780U, 0xE8A00078U, 0xE2522020U,
                0xE8BD87F0U,
            });
            const uint32_t pPad = appendGr({
                0xE311000FU, 0x0A00000FU, 0xE1A01E01U, 0xE1A01F21U, 0xE261C004U, 0xE35C0000U,
                0xDA00000AU, 0xE2401004U, 0xE31C0001U, 0xE3A03000U, 0x15A13004U, 0xE1B020CCU,
                0x0A000003U, 0xE5813004U, 0xE2522001U, 0xE5A13008U, 0x1AFFFFFBU, 0xE080010CU,
                0xE12FFF1EU,
            });
            const uint32_t pJmp = 0x00100000U + static_cast<uint32_t>(grWords.size() * 4U);
            appendGr({
                0xE59FC04CU, 0xE1A031A3U, 0xE92D4010U, 0xE4803004U, 0xE3A03000U, 0xE480C004U,
                0xE5810000U, 0xE2804004U, 0xE5803000U, 0xE1A00002U,
                encodeBl(pJmp + 40U, pPhys),
                0xE1A001A0U, 0xE4840004U, 0xE2840008U,
                encodeBl(pJmp + 56U, pPhys),
                0xE1A001A0U, 0xE3A01001U, 0xE1C400F0U, 0xE2844004U, 0xE2840004U, 0xE8BD8010U,
                0x804F0238U,
            });
            const uint32_t pPut = 0x00100000U + static_cast<uint32_t>(grWords.size() * 4U);
            appendGr({
                0xE3510000U, 0x012FFF1EU, 0xE92D40F8U, 0xE1A05001U, 0xE1A04000U, 0xE5901008U,
                0xE5900000U, 0xE1A06002U, 0xE0401001U, 0xE3C11003U, 0xE2811018U,
                encodeBl(pPut + 44U, pPad),
                0xE1A03006U, 0xE1A02005U, 0xE1A0100DU, 0xE5840000U,
                encodeBl(pPut + 64U, pJmp),
                0xE594100CU, 0xE5840000U, 0xE3510000U, 0x0A000003U, 0xE5942008U, 0xE0400002U,
                0xE1A001A0U, 0xE5810000U, 0xE5941010U, 0xE5940000U, 0xE59D2000U, 0xE3510000U,
                0xE2841008U, 0xE8810005U, 0x1A000003U, 0xE5941004U, 0xE0400001U, 0xE3C00003U,
                0xE5840010U, 0xE8BD80F8U,
            });
            const uint32_t pUni = 0x00100000U + static_cast<uint32_t>(grWords.size() * 4U);
            appendGr({
                0xE92D4070U, 0xE1A00002U, 0xE59F5068U, 0xE20320FFU, 0xE59D4010U, 0xE1A0C001U,
                0xE3822102U, 0xE88C0024U, 0xE1A02104U, 0xE18539C5U, 0xE1A05A02U, 0xE490C004U,
                0xE2811008U, 0xE2455601U, 0xE1833005U, 0xE5813004U, 0xE2814008U, 0xE581C000U,
                0xE1A01102U, 0xE2415004U, 0xE1A01000U, 0xE1A02005U, 0xE1A00004U,
                encodeBl(pUni + 92U, pMc4),
                0xE3C50003U, 0xE0801004U, 0xE3A02000U, 0xE2810004U, 0xE5812000U, 0xE8BD8070U,
                0x000F02C0U,
            });
            Sm3dlNativeGame::CtrFastLibcFunctions grFound{};
            Sm3dlNativeGame::FindCtrFastLibcFunctions(
                0x00100000U,
                std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(grWords.data()),
                                         grWords.size() * 4U),
                grFound);
            Require(grFound.GrMakePaddingCmdPcs.First() == pPad &&
                        grFound.GrMakeJumpCmdPcs.First() == pJmp &&
                        grFound.GrJumpHelperPutPcs.First() == pPut &&
                        grFound.GrUniformMakeLoadCmdPcs.First() == pUni,
                    "FindCtrFastLibcFunctions must discover all 4 CTR graphics command routines");

            const auto callFastLibcEx = [&](void (*fn)() noexcept, uint32_t r0, uint32_t r1,
                                            uint32_t r2, uint32_t r3, uint32_t sp,
                                            uint32_t lr, uint32_t& resR0, uint64_t& resX3) {
                sm3dl::recomp::a32::GuestState gs{};
                Sm3dlNativeGame::Sm3dlAotArchitecturalState s(gs);
                s.R[0] = r0;
                s.R[1] = r1;
                s.R[2] = r2;
                s.R[3] = r3;
                s.R[13] = sp;
                s.R[14] = lr;
                auto* fastGroups = reinterpret_cast<uint8_t*>(&mem) + 88U;
                uint64_t initGen = 0U;
                std::memcpy(&initGen, fastGroups - 32U, sizeof(initGen));
                register uint64_t x0 asm("x0") = 0U;
                register uint64_t x1 asm("x1") = 0U;
                register uint64_t x3 asm("x3") = initGen;
                register uint64_t x4 asm("x4") = 10U;
                register void* x20 asm("x20") = &ctx;
                register void* x21 asm("x21") = &s;
                register void* x22 asm("x22") = fastGroups;
                register void* x16 asm("x16") = reinterpret_cast<void*>(fn);
                asm volatile(
                    "blr x16\n"
                    : "+r"(x0), "+r"(x1), "+r"(x3), "+r"(x4), "+r"(x16)
                    : "r"(x20), "r"(x21), "r"(x22)
                    : "x2", "x5", "x6", "x7", "x8", "x9", "x10", "x11", "x12", "x13",
                      "x14", "x15", "x17", "x30",
                      "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
                      "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
                      "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31",
                      "cc", "memory");
                resR0 = s.R[0];
                resX3 = x3;
                Require(x4 == 9U, "gr fast-ABI budget decrement");
                uint64_t memGen = 0U;
                std::memcpy(&memGen, fastGroups - 32U, sizeof(memGen));
                Require(resX3 == memGen, "gr fast-ABI x3 synced with mRangeGeneration");
            };

            auto writeU32s = [&](uint32_t addr, const std::vector<uint32_t>& vals) {
                Require(mem.WriteBytes(addr, std::span<const uint8_t>(
                                                 reinterpret_cast<const uint8_t*>(vals.data()),
                                                 vals.size() * 4U)),
                        "write u32s");
            };

            // Test both single-page (0x4000) and page-crossing (0x0FF8) addresses!
            for (const uint32_t off : {0x4000U, 0x0FF8U}) {
                const uint32_t cmdRef = kBase + off;
                const uint32_t cmdGot = kBase + off + 0x400U;
                const uint32_t slotRef = kBase + off + 0x800U;
                const uint32_t slotGot = kBase + off + 0x804U;
                const uint32_t spAddr = kBase + 0x5000U;
                uint32_t fault = 0U;

                // 1. MakePaddingCommand across all alignment residues.
                for (const uint32_t byteSz : {0U, 16U, 1U, 4U, 8U, 12U, 20U, 28U}) {
                    const std::vector<uint32_t> sentinel(6U, 0xDEADBEEFU);
                    writeU32s(cmdRef, sentinel);
                    writeU32s(cmdGot, sentinel);
                    uint32_t refNext = 0U;
                    Require(Sm3dlNativeGame::ExecuteCtrFastGrMakePaddingCmd(
                                mem, cmdRef, byteSz, refNext, fault),
                            "ref gr_pad");
                    callFastLibcEx(&sm3dl_fast_gr_make_padding_entry, cmdGot, byteSz, 0U, 0U, spAddr,
                                   0x0010EF01U, outR0, outX3);
                    Require((outR0 - cmdGot) == (refNext - cmdRef) &&
                                readU32s(cmdGot, 6U) == readU32s(cmdRef, 6U),
                            "leaf gr_pad parity");
                }

                // 2. MakeJumpCommand with FCRAM, VRAM, and unmapped target VAs.
                for (const uint32_t targetVa : {0x14004000U, 0x1F200080U, 0x00100000U}) {
                    uint32_t refNext = 0U;
                    Require(Sm3dlNativeGame::ExecuteCtrFastGrMakeJumpCmd(
                                mem, cmdRef, slotRef, targetVa, 0x180U, refNext, fault),
                            "ref gr_jmp");
                    callFastLibcEx(&sm3dl_fast_gr_make_jump_entry, cmdGot, slotGot, targetVa,
                                   0x180U, spAddr, 0x0010EF02U, outR0, outX3);
                    Require(outR0 == cmdGot + 24U && refNext == cmdRef + 24U, "gr_jmp return ptr");
                    const auto wRef = readU32s(cmdRef, 6U);
                    const auto wGot = readU32s(cmdGot, 6U);
                    // Words 0..3 and 5 must be identical; word 4 is VA2PA(nextCmd)>>3.
                    Require(wGot[0] == wRef[0] && wGot[1] == wRef[1] && wGot[2] == wRef[2] &&
                                wGot[3] == wRef[3] && wGot[5] == wRef[5] &&
                                wGot[4] == (Sm3dlNativeGame::ExecuteCtrFastGetPhysicalAddress(cmdGot + 24U) >> 3U),
                            "gr_jmp packet words parity");
                    Require(readU32s(slotGot, 1U)[0] == cmdGot + 8U &&
                                readU32s(slotRef, 1U)[0] == cmdRef + 8U,
                            "gr_jmp outSizePtr parity");
                }

                // 3. CommandBufferJumpHelper::Put (target==0, 1st call unaligned, 2nd call with prevSizePtr).
                const uint32_t hRef = kBase + off + 0x900U;
                const uint32_t hGot = kBase + off + 0x940U;
                // Initial state: cur = cmd + 4 (needs padding!), start = cmd, secStart = cmd, prevSizePtr = 0, firstSecSize = 0.
                writeU32s(hRef, {cmdRef + 4U, cmdRef, cmdRef, 0U, 0U});
                writeU32s(hGot, {cmdGot + 4U, cmdGot, cmdGot, 0U, 0U});
                writeU32s(cmdRef, std::vector<uint32_t>(32U, 0xCAFEBABEU));
                writeU32s(cmdGot, std::vector<uint32_t>(32U, 0xCAFEBABEU));
                // targetCmd == 0 -> no-op.
                callFastLibcEx(&sm3dl_fast_gr_jump_helper_put_entry, hGot, 0U, 0x40U, 0U, spAddr,
                               0x0010EF03U, outR0, outX3);
                Require(outR0 == hGot && readU32s(hGot, 5U)[0] == cmdGot + 4U, "gr_put null target noop");
                // Call 1: mPrevSizePtr == 0, mFirstSectionByteSize == 0 -> pads & sets firstSecSize.
                uint32_t refR0 = 0U;
                Require(Sm3dlNativeGame::ExecuteCtrFastGrJumpHelperPut(
                            mem, hRef, 0x14080000U, 0x200U, refR0, fault),
                        "ref gr_put 1");
                callFastLibcEx(&sm3dl_fast_gr_jump_helper_put_entry, hGot, 0x14080000U, 0x200U, 0U,
                               spAddr, 0x0010EF04U, outR0, outX3);
                const auto hr1 = readU32s(hRef, 5U);
                const auto hg1 = readU32s(hGot, 5U);
                Require(outR0 == refR0 && (hg1[0] - cmdGot) == (hr1[0] - cmdRef) &&
                            (hg1[2] - cmdGot) == (hr1[2] - cmdRef) &&
                            (hg1[3] - cmdGot) == (hr1[3] - cmdRef) &&
                            hg1[4] == hr1[4] && hg1[4] != 0U,
                        "gr_put 1st call helper state parity");
                // Advance current pointer by 12 bytes, then Call 2: patches *mPrevSizePtr, keeps firstSecSize.
                writeU32s(hRef, {hr1[0] + 12U});
                writeU32s(hGot, {hg1[0] + 12U});
                Require(Sm3dlNativeGame::ExecuteCtrFastGrJumpHelperPut(
                            mem, hRef, 0x1F100000U, 0x80U, refR0, fault),
                        "ref gr_put 2");
                callFastLibcEx(&sm3dl_fast_gr_jump_helper_put_entry, hGot, 0x1F100000U, 0x80U, 0U,
                               spAddr, 0x0010EF05U, outR0, outX3);
                const auto hr2 = readU32s(hRef, 5U);
                const auto hg2 = readU32s(hGot, 5U);
                Require((outR0 - cmdGot) == (refR0 - cmdRef) &&
                            (hg2[0] - cmdGot) == (hr2[0] - cmdRef) &&
                            (hg2[2] - cmdGot) == (hr2[2] - cmdRef) &&
                            (hg2[3] - cmdGot) == (hr2[3] - cmdRef) &&
                            hg2[4] == hr2[4] &&
                            readU32s(hg1[3], 1U)[0] == readU32s(hr1[3], 1U)[0] &&
                            readU32s(hg1[3], 1U)[0] != 0U,
                        "gr_put 2nd call patched prevSizePtr and helper parity");

                // 4. Uniform::MakeLoadCommand for vec4Count = 1, 3, 16.
                const uint32_t srcAddr = kBase + off + 0xB00U;
                std::vector<uint32_t> srcWords(64U);
                for (uint32_t idx = 0U; idx < 64U; ++idx) {
                    srcWords[idx] = 0x3F800000U + idx * 0x00010101U;
                }
                writeU32s(srcAddr, srcWords);
                for (const uint32_t vec4Count : {1U, 3U, 16U}) {
                    writeU32s(spAddr, {vec4Count});
                    uint32_t refNext = 0U;
                    Require(Sm3dlNativeGame::ExecuteCtrFastGrUniformMakeLoadCmd(
                                mem, cmdRef, srcAddr, 86U, vec4Count, refNext, fault),
                            "ref gr_uni");
                    callFastLibcEx(&sm3dl_fast_gr_uniform_load_entry, 0x12345678U, cmdGot, srcAddr,
                                   86U, spAddr, 0x0010EF06U, outR0, outX3);
                    const uint32_t totalWords = 4U + vec4Count * 4U;
                    Require((outR0 - cmdGot) == totalWords * 4U &&
                                (refNext - cmdRef) == totalWords * 4U &&
                                readU32s(cmdGot, totalWords) == readU32s(cmdRef, totalWords),
                            "gr_uni packet words and return ptr parity");
                }
            }
        }

        // CTR OS CriticalSection::Enter and Leave discovery + fast/slow/resume tests.
        {
            std::vector<uint32_t> csWords;
            const auto appendCs = [&](std::initializer_list<uint32_t> insns) -> uint32_t {
                const uint32_t pc = 0x00100000U + static_cast<uint32_t>(csWords.size() * 4U);
                csWords.insert(csWords.end(), insns.begin(), insns.end());
                csWords.push_back(0xE1A00000U);
                return pc;
            };
            const auto encodeBr = [](uint32_t op, uint32_t pc, uint32_t target) -> uint32_t {
                const int32_t disp = (static_cast<int32_t>(target) - static_cast<int32_t>(pc + 8U)) >> 2;
                return op | (static_cast<uint32_t>(disp) & 0x00FFFFFFU);
            };
            const uint32_t pLock = appendCs({
                0xE1902F9FU, 0xE3520000U, 0xDA000004U, 0xE2622000U, 0xE1801F92U, 0xE3510000U,
            });
            const uint32_t pUnlock = appendCs({
                0xE92D4010U, 0xE24DD008U, 0xE1902F9FU, 0xE2622000U, 0xE1801F92U, 0xE3510000U,
            });
            const uint32_t pEnter = 0x00100000U + static_cast<uint32_t>(csWords.size() * 4U);
            const uint32_t blLock = encodeBr(0xEB000000U, pEnter + 28U, pLock);
            appendCs({
                0xE92D4010U, 0xE1A04000U, 0xEE1D0F70U, 0xE5941004U,
                0xE1500001U, 0x0A000003U, 0xE1A00004U, blLock,
                0xEE1D0F70U, 0xE5840004U, 0xE5940008U, 0xE2800001U,
                0xE5840008U, 0xE8BD8010U,
            });
            const uint32_t pLeave = 0x00100000U + static_cast<uint32_t>(csWords.size() * 4U);
            const uint32_t bUnlock = encodeBr(0xEA000000U, pLeave + 24U, pUnlock);
            appendCs({
                0xE5901008U, 0xE2511001U, 0xE5801008U, 0x1A000002U,
                0xE3A01000U, 0xE5801004U, bUnlock, 0xE12FFF1EU,
                0xE1A00000U, 0xE1A00000U, 0xE1A00000U, 0xE1A00000U,
            });
            std::vector<uint8_t> csBytes(csWords.size() * 4U);
            std::memcpy(csBytes.data(), csWords.data(), csBytes.size());
            Sm3dlNativeGame::CtrFastLibcFunctions csDisc{};
            Sm3dlNativeGame::FindCtrFastLibcFunctions(0x00100000U, csBytes, csDisc);
            Require(csDisc.CritSecEnterPc == pEnter && csDisc.CritSecEnterLockTargetPc == pLock &&
                        csDisc.CritSecLeavePc == pLeave && csDisc.CritSecLeaveUnlockTargetPc == pUnlock,
                    "discover CTR OS CriticalSection::Enter/Leave");

            Sm3dlNativeGame::SetCtrFastCritSecTargets({pEnter, pLock, pLeave, pUnlock});

            const auto callCritSec = [&](void (*fn)() noexcept,
                                         sm3dl::recomp::a32::GuestState& gs,
                                         Sm3dlNativeGame::Sm3dlAotArchitecturalState& s,
                                         uint32_t isResume,
                                         uint32_t resumePc) -> uint64_t {
                auto* fastGroups = reinterpret_cast<uint8_t*>(&mem) + 88U;
                uint64_t initGen = 0U;
                std::memcpy(&initGen, fastGroups - 32U, sizeof(initGen));
                register uint64_t x0 asm("x0") = isResume;
                register uint64_t x1 asm("x1") = 0U;
                register uint64_t x3 asm("x3") = (isResume != 0U) ? uint64_t{resumePc} : initGen;
                register uint64_t x4 asm("x4") = 10U;
                register void* x20 asm("x20") = &ctx;
                register void* x21 asm("x21") = &s;
                register void* x22 asm("x22") = fastGroups;
                register void* x23 asm("x23") = &gs;
                register void* x16 asm("x16") = reinterpret_cast<void*>(fn);
                asm volatile(
                    "blr x16\n"
                    : "+r"(x0), "+r"(x1), "+r"(x3), "+r"(x4), "+r"(x16)
                    : "r"(x20), "r"(x21), "r"(x22), "r"(x23)
                    : "x2", "x5", "x6", "x7", "x8", "x9", "x10", "x11", "x12", "x13",
                      "x14", "x15", "x17", "x30", "cc", "memory");
                Require(x1 == 0U && x4 == 9U, "critsec flow detail/budget");
                return x0;
            };

            const auto writeU32sCs = [&](uint32_t addr, std::initializer_list<uint32_t> vals) {
                std::vector<uint32_t> v(vals);
                Require(mem.WriteBytes(addr, std::span<const uint8_t>(
                            reinterpret_cast<const uint8_t*>(v.data()), v.size() * 4U)),
                        "write cs");
            };

            // Exercise both single-page pure leaf (0x4100) and cross-page slow path (0x0FF8).
            for (const uint32_t off : {0x4100U, 0x0FF8U}) {
                const uint32_t csAddr = kBase + off;
                const uint32_t spInit = kBase + 0x4800U;
                constexpr uint32_t kTpA = 0x1FF82000U;
                constexpr uint32_t kTpB = 0x1FF82400U;
                constexpr uint32_t kLr = 0x00223344U;

                // 1. Uncontended Enter -> lock=-1, owner=kTpA, count=1, exclusive cleared.
                writeU32sCs(csAddr, {1U, 0U, 0U});
                sm3dl::recomp::a32::GuestState gs{};
                gs.thread_pointer = kTpA;
                gs.exclusive_address = csAddr;
                gs.exclusive_token = 99U;
                gs.exclusive_size = 4U;
                gs.exclusive_valid = true;
                Sm3dlNativeGame::Sm3dlAotArchitecturalState s(gs);
                s.R[0] = csAddr;
                s.R[4] = 0xDEADBEEFU;
                s.R[13] = spInit;
                s.R[14] = kLr;
                uint64_t fl = callCritSec(&sm3dl_fast_critsec_enter_entry, gs, s, 0U, 0U);
                auto csWordsNow = readU32s(csAddr, 3U);
                Require((fl & 0xFFU) == 0U && (fl >> 32U) == kLr &&
                            csWordsNow[0] == 0xFFFFFFFFU && csWordsNow[1] == kTpA && csWordsNow[2] == 1U &&
                            s.R[0] == 1U && s.R[4] == 0xDEADBEEFU && s.R[13] == spInit &&
                            !gs.exclusive_valid && gs.exclusive_address == 0U && gs.exclusive_token == 0U,
                        "critsec uncontended enter");

                // 2. Recursive Enter -> count=2.
                s.R[0] = csAddr;
                s.R[14] = kLr;
                fl = callCritSec(&sm3dl_fast_critsec_enter_entry, gs, s, 0U, 0U);
                csWordsNow = readU32s(csAddr, 3U);
                Require((fl & 0xFFU) == 0U && (fl >> 32U) == kLr &&
                            csWordsNow[0] == 0xFFFFFFFFU && csWordsNow[1] == kTpA && csWordsNow[2] == 2U,
                        "critsec recursive enter");

                // 3. Recursive Leave -> count=1, lock and owner unchanged.
                s.R[0] = csAddr;
                s.R[14] = kLr;
                fl = callCritSec(&sm3dl_fast_critsec_leave_entry, gs, s, 0U, 0U);
                csWordsNow = readU32s(csAddr, 3U);
                Require((fl & 0xFFU) == 0U && (fl >> 32U) == kLr &&
                            csWordsNow[0] == 0xFFFFFFFFU && csWordsNow[1] == kTpA && csWordsNow[2] == 1U,
                        "critsec recursive leave");

                // 4. Final uncontended Leave -> lock=1, owner=0, count=0, exclusive cleared.
                gs.exclusive_valid = true;
                gs.exclusive_address = csAddr;
                s.R[0] = csAddr;
                s.R[14] = kLr;
                fl = callCritSec(&sm3dl_fast_critsec_leave_entry, gs, s, 0U, 0U);
                csWordsNow = readU32s(csAddr, 3U);
                Require((fl & 0xFFU) == 0U && (fl >> 32U) == kLr &&
                            csWordsNow[0] == 1U && csWordsNow[1] == 0U && csWordsNow[2] == 0U &&
                            !gs.exclusive_valid,
                        "critsec uncontended final leave");

                // 5. Contended Enter (held by kTpA, entered by kTpB) -> pushes {r4,lr}, branches to SimpleLock::Lock.
                writeU32sCs(csAddr, {0xFFFFFFFFU, kTpA, 1U});
                gs.thread_pointer = kTpB;
                s.R[0] = csAddr;
                s.R[4] = 0xCAFEBABEU;
                s.R[13] = spInit;
                s.R[14] = kLr;
                fl = callCritSec(&sm3dl_fast_critsec_enter_entry, gs, s, 0U, 0U);
                auto pushed = readU32s(spInit - 8U, 2U);
                Require((fl & 0xFFU) == static_cast<uint64_t>(Sm3dlNativeGame::Sm3dlWholeAotFlowKind::Branch) &&
                            (fl >> 32U) == pLock &&
                            s.R[13] == spInit - 8U && s.R[4] == csAddr && s.R[0] == csAddr &&
                            s.R[14] == pEnter + 0x20U &&
                            pushed[0] == 0xCAFEBABEU && pushed[1] == kLr,
                        "critsec contended enter branch");

                // 6. Mid-function resume at pEnter + 0x20 after SimpleLock::Lock acquired lock.
                writeU32sCs(csAddr, {0xFFFFFFFFU, 0U, 0U});
                fl = callCritSec(&sm3dl_fast_critsec_enter_entry, gs, s, 1U, pEnter + 0x20U);
                csWordsNow = readU32s(csAddr, 3U);
                Require((fl & 0xFFU) == 0U && (fl >> 32U) == kLr &&
                            csWordsNow[1] == kTpB && csWordsNow[2] == 1U &&
                            s.R[4] == 0xCAFEBABEU && s.R[13] == spInit,
                        "critsec enter resume +0x20");

                // 7. Contended final Leave (lock == -2, waiters present) -> count=0, owner=0, branches to SimpleLock::Unlock.
                writeU32sCs(csAddr, {0xFFFFFFFEU, kTpB, 1U});
                s.R[0] = csAddr;
                s.R[14] = kLr;
                fl = callCritSec(&sm3dl_fast_critsec_leave_entry, gs, s, 0U, 0U);
                csWordsNow = readU32s(csAddr, 3U);
                Require((fl & 0xFFU) == static_cast<uint64_t>(Sm3dlNativeGame::Sm3dlWholeAotFlowKind::Branch) &&
                            (fl >> 32U) == pUnlock &&
                            csWordsNow[0] == 0xFFFFFFFEU && csWordsNow[1] == 0U && csWordsNow[2] == 0U,
                        "critsec contended final leave branch");
            }
        }
        {
            // VEC3Scale, VEC3Normalize, and Thumb CRT (__cxa_guard_acquire,
            // __aeabi_vec_ctor_nocookie_nodtor, __aeabi_vec_dtor) discovery & execution.
            std::vector<uint8_t> code;
            const auto pushWord = [&](uint32_t w) {
                uint8_t b[4];
                std::memcpy(b, &w, 4U);
                code.insert(code.end(), b, b + 4U);
            };
            const auto pushHalf = [&](uint16_t h) {
                uint8_t b[2];
                std::memcpy(b, &h, 2U);
                code.insert(code.end(), b, b + 2U);
            };
            const uint32_t pV3Scale = 0x00100000U;
            for (uint32_t w : {0xECD10A03U, 0xEE202A80U, 0xEE612A00U,
                               0xEE213A80U, 0xEC802A03U, 0xE12FFF1EU}) {
                pushWord(w);
            }
            const uint32_t pV3Norm = 0x00100000U + static_cast<uint32_t>(code.size());
            for (uint32_t w : {0xEC901A03U, 0xEE613A01U, 0xEE413AA1U, 0xEE423A02U,
                               0xEEB10AE3U, 0xEDDF0A0AU, 0xEEB40AE0U, 0xEEF1FA10U,
                               0xD12FFF1EU, 0xEDDF3A05U, 0xEE833A80U, 0xEE214A03U,
                               0xEE614A83U, 0xEE225A03U, 0xEC804A03U, 0xE12FFF1EU,
                               0x3F800000U, 0x00000000U}) {
                pushWord(w);
            }
            // Deliberately put __cxa_guard_acquire at a 2-byte aligned (halfword-odd) offset.
            pushHalf(0x46C0U);
            const uint32_t pCxaGuard = 0x00100000U + static_cast<uint32_t>(code.size());
            for (uint16_t h : {uint16_t{0x6801U}, uint16_t{0x2900U}, uint16_t{0xD001U},
                               uint16_t{0x2000U}, uint16_t{0x4770U}, uint16_t{0x2101U},
                               uint16_t{0x6001U}, uint16_t{0x0008U}, uint16_t{0x4770U}}) {
                pushHalf(h);
            }
            const uint32_t pVecCtor = 0x00100000U + static_cast<uint32_t>(code.size());
            for (uint16_t h : {uint16_t{0xB5FFU}, uint16_t{0xB081U}, uint16_t{0x001CU},
                               uint16_t{0x000EU}, uint16_t{0x0017U}, uint16_t{0x2900U},
                               uint16_t{0xD006U}, uint16_t{0x9D01U}, uint16_t{0xE002U},
                               uint16_t{0x0028U}, uint16_t{0x47B0U}, uint16_t{0x19EDU},
                               uint16_t{0x1E64U}, uint16_t{0xD2FAU}, uint16_t{0x9801U},
                               uint16_t{0xB005U}, uint16_t{0xBDF0U}}) {
                pushHalf(h);
            }
            const uint32_t pVecDtor = 0x00100000U + static_cast<uint32_t>(code.size());
            for (uint16_t h : {uint16_t{0xB5F8U}, uint16_t{0x0005U}, uint16_t{0x000EU},
                               uint16_t{0x0017U}, uint16_t{0x2B00U}, uint16_t{0xD007U},
                               uint16_t{0x0038U}, uint16_t{0x4358U}, uint16_t{0x1944U},
                               uint16_t{0x1BE4U}, uint16_t{0x0020U}, uint16_t{0x47B0U},
                               uint16_t{0x42A5U}, uint16_t{0xD1FAU}, uint16_t{0x0028U},
                               uint16_t{0x3808U}, uint16_t{0xBDF8U}}) {
                pushHalf(h);
            }
            pushWord(0U);
            Sm3dlNativeGame::CtrFastLibcFunctions disc{};
            Sm3dlNativeGame::FindCtrFastLibcFunctions(0x00100000U, code, disc);
            Require(disc.Vec3ScalePcs.First() == pV3Scale &&
                        disc.Vec3NormalizePcs.First() == pV3Norm &&
                        disc.CxaGuardAcquirePc == pCxaGuard &&
                        disc.AeabiVecCtorNoCookieNoDtorPc == pVecCtor &&
                        disc.AeabiVecDtorPc == pVecDtor,
                    "discover VEC3Scale, VEC3Normalize, and Thumb CRT routines");

            Sm3dlNativeGame::SetCtrFastThumbTargets({pCxaGuard, pVecCtor, pVecDtor});

            const auto callThumbLeaf = [&](void (*fn)() noexcept,
                                           sm3dl::recomp::a32::GuestState& gs,
                                           Sm3dlNativeGame::Sm3dlAotArchitecturalState& s,
                                           uint32_t& budget) -> uint64_t {
                auto* fastGroups = reinterpret_cast<uint8_t*>(&mem) + 88U;
                register uint64_t x0 asm("x0") = 0U;
                register uint64_t x1 asm("x1") = 0U;
                register uint64_t x3 asm("x3") = 0x12345U;
                register uint64_t x4 asm("x4") = budget;
                register void* x20 asm("x20") = &ctx;
                register void* x21 asm("x21") = &s;
                register void* x22 asm("x22") = fastGroups;
                register void* x23 asm("x23") = &gs;
                register void* x16 asm("x16") = reinterpret_cast<void*>(fn);
                asm volatile(
                    "blr x16\n"
                    : "+r"(x0), "+r"(x1), "+r"(x3), "+r"(x4), "+r"(x16)
                    : "r"(x20), "r"(x21), "r"(x22), "r"(x23)
                    : "x2", "x5", "x6", "x7", "x8", "x9", "x10", "x11", "x12", "x13",
                      "x14", "x15", "x17", "x30", "cc", "memory");
                budget = static_cast<uint32_t>(x4);
                return x0;
            };

            constexpr uint32_t kLr = 0x002468ACU;
            // VEC3Scale (single-page + cross-page).
            for (const uint32_t off : {0x4200U, 0x0FF8U}) {
                const float inV[3] = {1.5F, -2.0F, 4.0F};
                const float scale = 2.5F;
                uint32_t scaleBits = 0U;
                std::memcpy(&scaleBits, &scale, sizeof(scale));
                Require(mem.WriteBytes(kBase + off, std::span<const uint8_t>(
                            reinterpret_cast<const uint8_t*>(inV), sizeof(inV))), "write v3scale in");
                sm3dl::recomp::a32::GuestState gs{};
                gs.vfp[0] = scaleBits;
                Sm3dlNativeGame::Sm3dlAotArchitecturalState s(gs);
                s.R[0] = kBase + off + 0x40U;
                s.R[1] = kBase + off;
                s.R[14] = kLr;
                uint32_t bud = 10U;
                const uint64_t fl = callThumbLeaf(&sm3dl_fast_vec3_scale_entry, gs, s, bud);
                float outV[3]{};
                Require(mem.ReadBytes(kBase + off + 0x40U, std::span<uint8_t>(
                            reinterpret_cast<uint8_t*>(outV), sizeof(outV))), "read v3scale out");
                Require((fl & 0xFFU) == 0U && (fl >> 32U) == kLr && bud == 9U &&
                            outV[0] == 3.75F && outV[1] == -5.0F && outV[2] == 10.0F,
                        "vec3_scale values");
            }

            // VEC3Normalize (normal + zero-length preservation).
            {
                const float inV[3] = {3.0F, 4.0F, 0.0F};
                Require(mem.WriteBytes(kBase + 0x4300U, std::span<const uint8_t>(
                            reinterpret_cast<const uint8_t*>(inV), sizeof(inV))), "write v3norm");
                sm3dl::recomp::a32::GuestState gs{};
                Sm3dlNativeGame::Sm3dlAotArchitecturalState s(gs);
                s.R[0] = kBase + 0x4300U;
                s.R[14] = kLr;
                uint32_t bud = 10U;
                const uint64_t fl = callThumbLeaf(&sm3dl_fast_vec3_normalize_entry, gs, s, bud);
                float outV[3]{};
                float lenOut = 0.0F;
                std::memcpy(&lenOut, &gs.vfp[0], sizeof(float));
                Require(mem.ReadBytes(kBase + 0x4300U, std::span<uint8_t>(
                            reinterpret_cast<uint8_t*>(outV), sizeof(outV))), "read v3norm");
                Require((fl & 0xFFU) == 0U && (fl >> 32U) == kLr && lenOut == 5.0F &&
                            std::abs(outV[0] - 0.6F) < 1e-6F && std::abs(outV[1] - 0.8F) < 1e-6F &&
                            outV[2] == 0.0F,
                        "vec3_normalize 3-4-0");

                const float zeroV[3] = {0.0F, 0.0F, 0.0F};
                Require(mem.WriteBytes(kBase + 0x4320U, std::span<const uint8_t>(
                            reinterpret_cast<const uint8_t*>(zeroV), sizeof(zeroV))), "write zero");
                s.R[0] = kBase + 0x4320U;
                s.R[14] = kLr;
                (void)callThumbLeaf(&sm3dl_fast_vec3_normalize_entry, gs, s, bud);
                std::memcpy(&lenOut, &gs.vfp[0], sizeof(float));
                Require(lenOut == 0.0F, "vec3_normalize zero len");
            }

            // __cxa_guard_acquire: first init sets guard=1 and returns 1; repeat returns 0.
            {
                const uint32_t guardAddr = kBase + 0x4400U;
                const uint32_t zero = 0U;
                Require(mem.WriteBytes(guardAddr, std::span<const uint8_t>(
                            reinterpret_cast<const uint8_t*>(&zero), 4U)), "write guard 0");
                sm3dl::recomp::a32::GuestState gs{};
                Sm3dlNativeGame::Sm3dlAotArchitecturalState s(gs);
                s.R[0] = guardAddr;
                s.R[14] = kLr;
                uint32_t bud = 10U;
                uint64_t fl = callThumbLeaf(&sm3dl_fast_cxa_guard_acquire_entry, gs, s, bud);
                uint32_t gAfter = 0U;
                Require(mem.ReadFast<uint32_t>(guardAddr, &gAfter), "read guard");
                Require((fl & 0xFFU) == 0U && (fl >> 32U) == kLr &&
                            s.R[0] == 1U && s.R[1] == 1U && gAfter == 1U && bud == 9U,
                        "cxa_guard_acquire first init");
                s.R[0] = guardAddr;
                s.R[14] = kLr;
                fl = callThumbLeaf(&sm3dl_fast_cxa_guard_acquire_entry, gs, s, bud);
                Require((fl & 0xFFU) == 0U && (fl >> 32U) == kLr &&
                            s.R[0] == 0U && s.R[1] == 1U && bud == 8U,
                        "cxa_guard_acquire initialized fast path");
            }

            // __aeabi_vec_ctor_nocookie_nodtor and __aeabi_vec_dtor with mock nested loop runner.
            {
                static std::vector<uint32_t> visitedElems;
                static uint32_t failAfterCount = 0U;
                visitedElems.clear();
                failAfterCount = 100U;
                const auto mockRunner = [](void*, void* ctxPtr, void* statePtr,
                                           uint32_t targetPc, uint32_t stopPc,
                                           uint32_t* outKind, uint32_t* outPc,
                                           uint32_t* outDetail) noexcept -> bool {
                    auto* c = static_cast<Sm3dlNativeGame::Sm3dlWholeAotContext*>(ctxPtr);
                    auto* st = static_cast<Sm3dlNativeGame::Sm3dlAotArchitecturalState*>(statePtr);
                    if (c->BlocksRemaining > 0U) {
                        --c->BlocksRemaining;
                    }
                    visitedElems.push_back(st->R[0]);
                    if (visitedElems.size() == failAfterCount) {
                        *outKind = static_cast<uint32_t>(Sm3dlNativeGame::Sm3dlWholeAotFlowKind::Svc);
                        *outPc = targetPc + 4U;
                        *outDetail = 0x22U;
                        return true;
                    }
                    *outKind = static_cast<uint32_t>(Sm3dlNativeGame::Sm3dlWholeAotFlowKind::Returned);
                    *outPc = stopPc;
                    *outDetail = 0U;
                    return true;
                };
                Sm3dlNativeGame::SetCtrFastNestedLoopRunner(mockRunner);
                const uint32_t spInit = kBase + 0x4900U;
                sm3dl::recomp::a32::GuestState gs{};
                Sm3dlNativeGame::Sm3dlAotArchitecturalState s(gs);
                s.R[0] = kBase + 0x4500U;
                s.R[1] = 0x00123400U;
                s.R[2] = 16U;
                s.R[3] = 3U;
                s.R[4] = 0x11111111U;
                s.R[13] = spInit;
                s.R[14] = kLr;
                uint32_t bud = 20U;
                uint64_t fl = callThumbLeaf(&sm3dl_fast_aeabi_vec_ctor_entry, gs, s, bud);
                Require((fl & 0xFFU) == 0U && (fl >> 32U) == kLr &&
                            s.R[0] == kBase + 0x4500U && s.R[4] == 0x11111111U &&
                            s.R[13] == spInit && bud == 17U &&
                            visitedElems.size() == 3U &&
                            visitedElems[0] == kBase + 0x4500U &&
                            visitedElems[1] == kBase + 0x4510U &&
                            visitedElems[2] == kBase + 0x4520U,
                        "aeabi_vec_ctor full loop");

                visitedElems.clear();
                s.R[0] = kBase + 0x4500U;
                s.R[1] = 0x00123500U;
                s.R[2] = 16U;
                s.R[3] = 3U;
                s.R[13] = spInit;
                s.R[14] = kLr;
                bud = 20U;
                fl = callThumbLeaf(&sm3dl_fast_aeabi_vec_dtor_entry, gs, s, bud);
                Require((fl & 0xFFU) == 0U && (fl >> 32U) == kLr &&
                            s.R[0] == kBase + 0x44F8U && s.R[13] == spInit && bud == 17U &&
                            visitedElems.size() == 3U &&
                            visitedElems[0] == kBase + 0x4520U &&
                            visitedElems[1] == kBase + 0x4510U &&
                            visitedElems[2] == kBase + 0x4500U,
                        "aeabi_vec_dtor reverse loop");

                // Mid-ctor SVC leaves authentic 40-byte Thumb stack frame and lr = pVecCtor+0x16|1.
                visitedElems.clear();
                failAfterCount = 2U;
                s.R[0] = kBase + 0x4500U;
                s.R[1] = 0x00123400U;
                s.R[2] = 16U;
                s.R[3] = 3U;
                s.R[4] = 0x22222222U;
                s.R[13] = spInit;
                s.R[14] = kLr;
                bud = 20U;
                fl = callThumbLeaf(&sm3dl_fast_aeabi_vec_ctor_entry, gs, s, bud);
                uint32_t savedArr = 0U, savedR4 = 0U, savedLr = 0U;
                Require(mem.ReadFast<uint32_t>(spInit - 36U, &savedArr) &&
                            mem.ReadFast<uint32_t>(spInit - 20U, &savedR4) &&
                            mem.ReadFast<uint32_t>(spInit - 4U, &savedLr),
                        "read ctor thumb stack frame");
                Require((fl & 0xFFU) == static_cast<uint64_t>(Sm3dlNativeGame::Sm3dlWholeAotFlowKind::Svc) &&
                            s.R[13] == spInit - 40U && s.R[4] == 1U &&
                            s.R[5] == kBase + 0x4510U && s.R[14] == ((pVecCtor + 0x16U) | 1U) &&
                            savedArr == kBase + 0x4500U && savedR4 == 0x22222222U && savedLr == kLr,
                        "aeabi_vec_ctor mid-loop svc stack frame");
                Sm3dlNativeGame::SetCtrFastNestedLoopRunner(nullptr);
            }

            // Wave 6A: VEC3DivScalar, VEC3MulAdd, VEC3Cross, MTX34Copy (A+B),
            // CriticalSection::Enter+16 wrapper, and Thumb CRT helpers.
            {
                std::vector<uint8_t> code6a;
                const auto pushW = [&](uint32_t w) {
                    const size_t pos = code6a.size();
                    code6a.resize(pos + 4U);
                    std::memcpy(code6a.data() + pos, &w, 4U);
                };
                const auto pushH = [&](uint16_t h) {
                    const size_t pos = code6a.size();
                    code6a.resize(pos + 2U);
                    std::memcpy(code6a.data() + pos, &h, 2U);
                };
                const uint32_t pDivS = 0x00100000U + static_cast<uint32_t>(code6a.size());
                for (uint32_t w : {0xEDDF0A06U, 0xEE801A80U, 0xECD11A03U, 0xEE213A81U,
                                   0xEE623A01U, 0xEE224A81U, 0xEC803A03U, 0xE12FFF1EU,
                                   0x3F800000U}) {
                    pushW(w);
                }
                const uint32_t pMulAdd = 0x00100000U + static_cast<uint32_t>(code6a.size());
                for (uint32_t w : {0xECD10A03U, 0xEC922A03U, 0xEE002A80U, 0xEE412A00U,
                                   0xEE013A80U, 0xEC802A03U, 0xE12FFF1EU}) {
                    pushW(w);
                }
                const uint32_t pCross = 0x00100000U + static_cast<uint32_t>(code6a.size());
                for (uint32_t w : {0xEC910A03U, 0xECD21A03U, 0xEE203AA2U, 0xEE613A21U,
                                   0xEE204A02U, 0xEE013A42U, 0xEE403A62U, 0xEE004AE1U,
                                   0xEC803A03U, 0xE12FFF1EU}) {
                    pushW(w);
                }
                const uint32_t pM34CopyA = 0x00100000U + static_cast<uint32_t>(code6a.size());
                for (uint32_t w : {0xEC910A0CU, 0xEC800A0CU, 0xE12FFF1EU}) {
                    pushW(w);
                }
                const uint32_t pM34CopyB = 0x00100000U + static_cast<uint32_t>(code6a.size());
                for (uint32_t w : {0xE1510000U, 0x012FFF1EU, 0xECB10A06U, 0xE1A02000U,
                                   0xEC913A06U, 0xECA20A06U, 0xEC823A06U, 0xE12FFF1EU}) {
                    pushW(w);
                }
                const uint32_t pLock = 0x00100000U + static_cast<uint32_t>(code6a.size());
                for (uint32_t w : {0xE1902F9FU, 0xE3520000U, 0xDA000004U, 0xE2622000U,
                                   0xE1801F92U, 0xE3510000U}) {
                    pushW(w);
                }
                const uint32_t pCsOff16 = 0x00100000U + static_cast<uint32_t>(code6a.size());
                pushW(0xE2800010U); // add r0, r0, #16
                pushW(0xE1A00000U); // nop
                const uint32_t pCsEnter = 0x00100000U + static_cast<uint32_t>(code6a.size());
                const int32_t lockRel = (static_cast<int32_t>(pLock) - static_cast<int32_t>(pCsEnter + 28U + 8U)) >> 2;
                const uint32_t blLock = 0xEB000000U | (static_cast<uint32_t>(lockRel) & 0x00FFFFFFU);
                for (uint32_t w : {0xE92D4010U, 0xE1A04000U, 0xEE1D0F70U, 0xE5941004U,
                                   0xE1500001U, 0x0A000003U, 0xE1A00004U, blLock,
                                   0xEE1D0F70U, 0xE5840004U, 0xE5940008U, 0xE2800001U,
                                   0xE5840008U, 0xE8BD8010U}) {
                    pushW(w);
                }
                pushH(0x46C0U); // halfword-odd alignment
                const uint32_t pThumbPtrNull = 0x00100000U + static_cast<uint32_t>(code6a.size());
                for (uint16_t h : {uint16_t{0x2800U}, uint16_t{0xD004U}, uint16_t{0x6800U},
                                   uint16_t{0x2800U}, uint16_t{0xD001U}, uint16_t{0x2000U},
                                   uint16_t{0x4770U}, uint16_t{0x2001U}, uint16_t{0x4770U}}) {
                    pushH(h);
                }
                const uint32_t pThumbWcslen = 0x00100000U + static_cast<uint32_t>(code6a.size());
                for (uint16_t h : {uint16_t{0x2100U}, uint16_t{0xE001U}, uint16_t{0x1C49U},
                                   uint16_t{0x1C80U}, uint16_t{0x8802U}, uint16_t{0x2A00U},
                                   uint16_t{0xD1FAU}, uint16_t{0x0008U}, uint16_t{0x4770U}}) {
                    pushH(h);
                }
                const uint32_t pThumbWcsncmp = 0x00100000U + static_cast<uint32_t>(code6a.size());
                for (uint16_t h : {uint16_t{0xB510U}, uint16_t{0xE002U}, uint16_t{0x1E52U},
                                   uint16_t{0x1C80U}, uint16_t{0x1C89U}, uint16_t{0x2A00U},
                                   uint16_t{0xD00AU}, uint16_t{0x8803U}, uint16_t{0x2B00U},
                                   uint16_t{0xD002U}, uint16_t{0x880CU}, uint16_t{0x42A3U},
                                   uint16_t{0xD0F4U}, uint16_t{0x8809U}, uint16_t{0x0418U},
                                   uint16_t{0x0C00U}, uint16_t{0x1A40U}, uint16_t{0xBD10U},
                                   uint16_t{0x2000U}, uint16_t{0xBD10U}}) {
                    pushH(h);
                }
                const uint32_t pThumbMemcmp = 0x00100000U + static_cast<uint32_t>(code6a.size());
                std::vector<uint16_t> memcmpBody(58U, 0x46C0U);
                const std::pair<size_t, uint16_t> memcmpSig[] = {
                    {0, 0x0003U},  {1, 0x430BU},  {2, 0xB510U},  {3, 0x079BU},
                    {4, 0xD11CU},  {5, 0x2A04U},  {6, 0xD31AU},  {7, 0xC808U},
                    {8, 0xC910U},  {9, 0x1F12U},  {10, 0x42A3U}, {11, 0xD0F8U},
                    {12, 0x0618U}, {13, 0x0621U}, {14, 0x0E00U}, {15, 0x0E09U},
                    {40, 0x2000U}, {41, 0xBD10U}, {56, 0x0018U}, {57, 0xBD10U},
                };
                for (const auto& kv : memcmpSig) {
                    memcmpBody[kv.first] = kv.second;
                }
                for (uint16_t h : memcmpBody) {
                    pushH(h);
                }
                pushW(0U);

                Sm3dlNativeGame::CtrFastLibcFunctions d6a{};
                Sm3dlNativeGame::FindCtrFastLibcFunctions(0x00100000U, code6a, d6a);
                Require(d6a.Vec3DivScalarPcs.First() == pDivS &&
                            d6a.Vec3MulAddPcs.First() == pMulAdd &&
                            d6a.Vec3CrossPcs.First() == pCross &&
                            d6a.Mtx34CopyPcs.Count == 2U &&
                            d6a.Mtx34CopyPcs.Pcs[0] == pM34CopyA &&
                            d6a.Mtx34CopyPcs.Pcs[1] == pM34CopyB &&
                            d6a.CritSecEnterPc == pCsEnter &&
                            d6a.CritSecEnterOffset16Pc == pCsOff16 &&
                            d6a.ThumbPtrNullOrZeroPc == pThumbPtrNull &&
                            d6a.ThumbWcslenPc == pThumbWcslen &&
                            d6a.ThumbWcsncmpPc == pThumbWcsncmp &&
                            d6a.ThumbMemcmpPc == pThumbMemcmp,
                        "discover Wave 6A math, critsec+16, and Thumb CRT routines");

                // CritSecEnterOffset16 fast path (uncontended acquire + recursive enter).
                {
                    const uint32_t objAddr = kBase + 0x4A00U;
                    const uint32_t initWords[3] = {1U, 0U, 0U};
                    Require(mem.WriteBytes(objAddr + 16U, std::span<const uint8_t>(
                                reinterpret_cast<const uint8_t*>(initWords), sizeof(initWords))),
                            "init critsec+16");
                    Sm3dlNativeGame::SetCtrFastCritSecTargets({pCsEnter, pLock, 0U, 0U});
                    sm3dl::recomp::a32::GuestState gs{};
                    gs.thread_pointer = 0x1FF80000U;
                    Sm3dlNativeGame::Sm3dlAotArchitecturalState s(gs);
                    s.R[0] = objAddr;
                    s.R[14] = kLr;
                    uint32_t bud = 10U;
                    uint64_t fl = callThumbLeaf(&sm3dl_fast_critsec_enter_off16_entry, gs, s, bud);
                    uint32_t w0 = 0U, w1 = 0U, w2 = 0U;
                    Require(mem.ReadFast<uint32_t>(objAddr + 16U, &w0) &&
                                mem.ReadFast<uint32_t>(objAddr + 20U, &w1) &&
                                mem.ReadFast<uint32_t>(objAddr + 24U, &w2),
                            "read critsec+16 after acquire");
                    Require((fl & 0xFFU) == 0U && (fl >> 32U) == kLr &&
                                w0 == 0xFFFFFFFFU && w1 == 0x1FF80000U && w2 == 1U && bud == 9U,
                            "critsec_enter_off16 acquire");
                    s.R[0] = objAddr;
                    s.R[14] = kLr;
                    fl = callThumbLeaf(&sm3dl_fast_critsec_enter_off16_entry, gs, s, bud);
                    Require(mem.ReadFast<uint32_t>(objAddr + 24U, &w2), "read critsec+16 recursive");
                    Require((fl & 0xFFU) == 0U && (fl >> 32U) == kLr && w2 == 2U && bud == 8U,
                            "critsec_enter_off16 recursive");
                }

                // VEC3DivScalar (single-page, cross-page, and in-place aliasing).
                for (const uint32_t off : {0x4B00U, 0x0FF8U}) {
                    const float inV[3] = {5.0F, -10.0F, 2.5F};
                    const float div = 2.0F;
                    uint32_t divBits = 0U;
                    std::memcpy(&divBits, &div, sizeof(div));
                    Require(mem.WriteBytes(kBase + off, std::span<const uint8_t>(
                                reinterpret_cast<const uint8_t*>(inV), sizeof(inV))), "write v3divs");
                    sm3dl::recomp::a32::GuestState gs{};
                    gs.vfp[0] = divBits;
                    Sm3dlNativeGame::Sm3dlAotArchitecturalState s(gs);
                    s.R[0] = kBase + off;
                    s.R[1] = kBase + off;
                    s.R[14] = kLr;
                    uint32_t bud = 10U;
                    const uint64_t fl = callThumbLeaf(&sm3dl_fast_vec3_div_scalar_entry, gs, s, bud);
                    float outV[3]{};
                    Require(mem.ReadBytes(kBase + off, std::span<uint8_t>(
                                reinterpret_cast<uint8_t*>(outV), sizeof(outV))), "read v3divs");
                    Require((fl & 0xFFU) == 0U && (fl >> 32U) == kLr && bud == 9U &&
                                outV[0] == 2.5F && outV[1] == -5.0F && outV[2] == 1.25F,
                            "vec3_div_scalar values");
                }

                // VEC3MulAdd (single-page + cross-page + non-fused rounding).
                for (const uint32_t off : {0x4B40U, 0x0FF8U}) {
                    const float aV[3] = {1.5F, -2.0F, 3.0F};
                    const float bV[3] = {10.0F, 4.0F, -1.0F};
                    const float sc = 2.0F;
                    uint32_t scBits = 0U;
                    std::memcpy(&scBits, &sc, sizeof(sc));
                    Require(mem.WriteBytes(kBase + off, std::span<const uint8_t>(
                                reinterpret_cast<const uint8_t*>(aV), sizeof(aV))) &&
                                mem.WriteBytes(kBase + off + 0x20U, std::span<const uint8_t>(
                                    reinterpret_cast<const uint8_t*>(bV), sizeof(bV))),
                            "write v3madd");
                    sm3dl::recomp::a32::GuestState gs{};
                    gs.vfp[0] = scBits;
                    Sm3dlNativeGame::Sm3dlAotArchitecturalState s(gs);
                    s.R[0] = kBase + off + 0x20U; // alias out == b
                    s.R[1] = kBase + off;
                    s.R[2] = kBase + off + 0x20U;
                    s.R[14] = kLr;
                    uint32_t bud = 10U;
                    const uint64_t fl = callThumbLeaf(&sm3dl_fast_vec3_mul_add_entry, gs, s, bud);
                    float outV[3]{};
                    Require(mem.ReadBytes(kBase + off + 0x20U, std::span<uint8_t>(
                                reinterpret_cast<uint8_t*>(outV), sizeof(outV))), "read v3madd");
                    Require((fl & 0xFFU) == 0U && (fl >> 32U) == kLr && bud == 9U &&
                                outV[0] == 13.0F && outV[1] == 0.0F && outV[2] == 5.0F,
                            "vec3_mul_add values");
                }

                // VEC3Cross (single-page + cross-page + aliasing out == a).
                for (const uint32_t off : {0x4B80U, 0x0FF8U}) {
                    const float aV[3] = {1.0F, 2.0F, 3.0F};
                    const float bV[3] = {4.0F, 5.0F, 6.0F};
                    Require(mem.WriteBytes(kBase + off, std::span<const uint8_t>(
                                reinterpret_cast<const uint8_t*>(aV), sizeof(aV))) &&
                                mem.WriteBytes(kBase + off + 0x20U, std::span<const uint8_t>(
                                    reinterpret_cast<const uint8_t*>(bV), sizeof(bV))),
                            "write v3cross");
                    sm3dl::recomp::a32::GuestState gs{};
                    Sm3dlNativeGame::Sm3dlAotArchitecturalState s(gs);
                    s.R[0] = kBase + off; // alias out == a
                    s.R[1] = kBase + off;
                    s.R[2] = kBase + off + 0x20U;
                    s.R[14] = kLr;
                    uint32_t bud = 10U;
                    const uint64_t fl = callThumbLeaf(&sm3dl_fast_vec3_cross_entry, gs, s, bud);
                    float outV[3]{};
                    Require(mem.ReadBytes(kBase + off, std::span<uint8_t>(
                                reinterpret_cast<uint8_t*>(outV), sizeof(outV))), "read v3cross");
                    Require((fl & 0xFFU) == 0U && (fl >> 32U) == kLr && bud == 9U &&
                                outV[0] == -3.0F && outV[1] == 6.0F && outV[2] == -3.0F,
                            "vec3_cross values");
                }

                // MTX34Copy (single-page, cross-page, self-copy, and forward overlap dst=src+8).
                for (const uint32_t srcOff : {0x4C00U, 0x0FE0U}) {
                    uint32_t srcWords[12]{};
                    for (uint32_t k = 0U; k < 12U; ++k) {
                        srcWords[k] = 0x3F800000U + k * 0x10101U;
                    }
                    Require(mem.WriteBytes(kBase + srcOff, std::span<const uint8_t>(
                                reinterpret_cast<const uint8_t*>(srcWords), sizeof(srcWords))),
                            "write mtx34 src");
                    sm3dl::recomp::a32::GuestState gs{};
                    Sm3dlNativeGame::Sm3dlAotArchitecturalState s(gs);
                    const uint32_t dstAddr = kBase + srcOff + 8U; // forward overlap!
                    s.R[0] = dstAddr;
                    s.R[1] = kBase + srcOff;
                    s.R[14] = kLr;
                    uint32_t bud = 10U;
                    const uint64_t fl = callThumbLeaf(&sm3dl_fast_mtx34_copy_entry, gs, s, bud);
                    uint32_t outWords[12]{};
                    Require(mem.ReadBytes(dstAddr, std::span<uint8_t>(
                                reinterpret_cast<uint8_t*>(outWords), sizeof(outWords))),
                            "read mtx34 dst");
                    bool eq = true;
                    for (uint32_t k = 0U; k < 12U; ++k) {
                        eq = eq && (outWords[k] == srcWords[k]);
                    }
                    Require((fl & 0xFFU) == 0U && (fl >> 32U) == kLr && bud == 9U && eq,
                            "mtx34_copy overlap-safe");
                }

                // Thumb ptr_null_or_zero.
                {
                    const uint32_t zeroAddr = kBase + 0x4D00U;
                    const uint32_t nonZeroAddr = kBase + 0x4D04U;
                    const uint32_t w0 = 0U, w1 = 0xDEADBEEFU;
                    Require(mem.WriteBytes(zeroAddr, std::span<const uint8_t>(
                                reinterpret_cast<const uint8_t*>(&w0), 4U)) &&
                                mem.WriteBytes(nonZeroAddr, std::span<const uint8_t>(
                                    reinterpret_cast<const uint8_t*>(&w1), 4U)),
                            "write tpnz");
                    sm3dl::recomp::a32::GuestState gs{};
                    Sm3dlNativeGame::Sm3dlAotArchitecturalState s(gs);
                    uint32_t bud = 10U;
                    s.R[0] = 0U; s.R[14] = kLr;
                    uint64_t fl = callThumbLeaf(&sm3dl_fast_thumb_ptr_null_or_zero_entry, gs, s, bud);
                    Require((fl & 0xFFU) == 0U && (fl >> 32U) == kLr && s.R[0] == 1U, "tpnz null");
                    s.R[0] = zeroAddr; s.R[14] = kLr;
                    fl = callThumbLeaf(&sm3dl_fast_thumb_ptr_null_or_zero_entry, gs, s, bud);
                    Require((fl & 0xFFU) == 0U && s.R[0] == 1U, "tpnz zero");
                    s.R[0] = nonZeroAddr; s.R[14] = kLr;
                    fl = callThumbLeaf(&sm3dl_fast_thumb_ptr_null_or_zero_entry, gs, s, bud);
                    Require((fl & 0xFFU) == 0U && s.R[0] == 0U, "tpnz nonzero");
                }

                // Thumb memcmp (n=0, >8B equal, high-bit unsigned diff, tail diff, cross-page).
                {
                    const uint8_t bufA[19] = {
                        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 0x80, 0x11, 0x22
                    };
                    const uint8_t bufB[19] = {
                        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 0x7F, 0x11, 0x22
                    };
                    const uint32_t aAddr = kBase + 0x4E00U;
                    const uint32_t bAddr = kBase + 0x0FF4U; // crosses page at +12
                    Require(mem.WriteBytes(aAddr, bufA) && mem.WriteBytes(bAddr, bufB), "write tmcmp");
                    sm3dl::recomp::a32::GuestState gs{};
                    Sm3dlNativeGame::Sm3dlAotArchitecturalState s(gs);
                    uint32_t bud = 20U;
                    s.R[0] = aAddr; s.R[1] = bAddr; s.R[2] = 0U; s.R[14] = kLr;
                    (void)callThumbLeaf(&sm3dl_fast_thumb_memcmp_entry, gs, s, bud);
                    Require(s.R[0] == 0U, "tmcmp n=0");
                    s.R[0] = aAddr; s.R[1] = aAddr; s.R[2] = 19U; s.R[14] = kLr;
                    (void)callThumbLeaf(&sm3dl_fast_thumb_memcmp_entry, gs, s, bud);
                    Require(s.R[0] == 0U, "tmcmp same");
                    s.R[0] = aAddr; s.R[1] = bAddr; s.R[2] = 16U; s.R[14] = kLr;
                    (void)callThumbLeaf(&sm3dl_fast_thumb_memcmp_entry, gs, s, bud);
                    Require(s.R[0] == 0U, "tmcmp eq cross-page");
                    s.R[0] = aAddr; s.R[1] = bAddr; s.R[2] = 19U; s.R[14] = kLr;
                    (void)callThumbLeaf(&sm3dl_fast_thumb_memcmp_entry, gs, s, bud);
                    Require(static_cast<int32_t>(s.R[0]) == 1, "tmcmp unsigned 0x80 > 0x7F");
                    // Also test single-page fast path mismatch inside 8-byte loop & tail.
                    const uint32_t bFast = kBase + 0x4E40U;
                    Require(mem.WriteBytes(bFast, bufB), "write tmcmp fast");
                    s.R[0] = aAddr; s.R[1] = bFast; s.R[2] = 19U; s.R[14] = kLr;
                    (void)callThumbLeaf(&sm3dl_fast_thumb_memcmp_entry, gs, s, bud);
                    Require(static_cast<int32_t>(s.R[0]) == 1, "tmcmp fast tail diff");
                    s.R[0] = bFast; s.R[1] = aAddr; s.R[2] = 19U; s.R[14] = kLr;
                    (void)callThumbLeaf(&sm3dl_fast_thumb_memcmp_entry, gs, s, bud);
                    Require(static_cast<int32_t>(s.R[0]) == -1, "tmcmp fast tail diff neg");
                }

                // Thumb wcslen + wcsncmp (empty, normal, cross-page, UTF-16 >= 0x8000).
                {
                    const uint16_t s1[6] = {u'H', u'e', u'l', 0x8001U, u'!', 0U};
                    const uint16_t s2[6] = {u'H', u'e', u'l', 0x7FFFU, u'!', 0U};
                    const uint16_t emptyS[1] = {0U};
                    const uint32_t p1 = kBase + 0x4F00U;
                    const uint32_t p2 = kBase + 0x4F20U;
                    const uint32_t pCross = kBase + 0x0FFAU; // crosses page after 3 halfwords
                    const uint32_t pEmpty = kBase + 0x4F40U;
                    Require(mem.WriteBytes(p1, std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(s1), sizeof(s1))) &&
                                mem.WriteBytes(p2, std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(s2), sizeof(s2))) &&
                                mem.WriteBytes(pCross, std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(s1), sizeof(s1))) &&
                                mem.WriteBytes(pEmpty, std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(emptyS), sizeof(emptyS))),
                            "write utf16 strings");
                    sm3dl::recomp::a32::GuestState gs{};
                    Sm3dlNativeGame::Sm3dlAotArchitecturalState s(gs);
                    uint32_t bud = 20U;
                    s.R[0] = pEmpty; s.R[14] = kLr;
                    (void)callThumbLeaf(&sm3dl_fast_thumb_wcslen_entry, gs, s, bud);
                    Require(s.R[0] == 0U, "twlen empty");
                    s.R[0] = p1; s.R[14] = kLr;
                    (void)callThumbLeaf(&sm3dl_fast_thumb_wcslen_entry, gs, s, bud);
                    Require(s.R[0] == 5U, "twlen fast");
                    s.R[0] = pCross; s.R[14] = kLr;
                    (void)callThumbLeaf(&sm3dl_fast_thumb_wcslen_entry, gs, s, bud);
                    Require(s.R[0] == 5U, "twlen cross-page");

                    s.R[0] = p1; s.R[1] = p2; s.R[2] = 0U; s.R[14] = kLr;
                    (void)callThumbLeaf(&sm3dl_fast_thumb_wcsncmp_entry, gs, s, bud);
                    Require(s.R[0] == 0U, "twncmp n=0");
                    s.R[0] = p1; s.R[1] = p2; s.R[2] = 3U; s.R[14] = kLr;
                    (void)callThumbLeaf(&sm3dl_fast_thumb_wcsncmp_entry, gs, s, bud);
                    Require(s.R[0] == 0U, "twncmp prefix eq");
                    s.R[0] = p1; s.R[1] = p2; s.R[2] = 5U; s.R[14] = kLr;
                    (void)callThumbLeaf(&sm3dl_fast_thumb_wcsncmp_entry, gs, s, bud);
                    Require(static_cast<int32_t>(s.R[0]) == 2, "twncmp unsigned 0x8001 - 0x7FFF");
                    s.R[0] = pCross; s.R[1] = p2; s.R[2] = 5U; s.R[14] = kLr;
                    (void)callThumbLeaf(&sm3dl_fast_thumb_wcsncmp_entry, gs, s, bud);
                    Require(static_cast<int32_t>(s.R[0]) == 2, "twncmp cross-page");
                }
            }

            // Wave 6B: MTX33Copy, MTX34FromMtx33Vec3, MTX33Mult, MTX44Copy B,
            // intrusive ListNode insertFront/erase, PtrArray setBuffer,
            // AtanIdxCore, and SinCosIdx.
            {
                std::vector<uint8_t> code6b;
                const auto pushW = [&](uint32_t w) {
                    const size_t pos = code6b.size();
                    code6b.resize(pos + 4U);
                    std::memcpy(code6b.data() + pos, &w, 4U);
                };
                const uint32_t pM44B = 0x00100000U + static_cast<uint32_t>(code6b.size());
                for (uint32_t w : {0xECB10A0CU, 0xEC916A04U, 0xECA00A10U, 0xE12FFF1EU}) {
                    pushW(w);
                }
                const uint32_t pM33Copy = 0x00100000U + static_cast<uint32_t>(code6b.size());
                for (uint32_t w : {0xEC910A09U, 0xEC800A09U, 0xE12FFF1EU}) {
                    pushW(w);
                }
                const uint32_t pM34From = 0x00100000U + static_cast<uint32_t>(code6b.size());
                for (uint32_t w : {0xECB10A03U, 0xECB12A03U, 0xECB14A03U, 0xEDD21A00U,
                                   0xEDD23A01U, 0xEDD25A02U, 0xEC800A0CU, 0xE12FFF1EU}) {
                    pushW(w);
                }
                const uint32_t pM33Mult = 0x00100000U + static_cast<uint32_t>(code6b.size());
                for (uint32_t w : {
                         0xED2D8B02U, 0xECB25A06U, 0xED918A00U, 0xEDD18A03U,
                         0xEE250A08U, 0xEE650A88U, 0xEE261A08U, 0xED918A06U,
                         0xEE651A28U, 0xEE252AA8U, 0xEE662A28U, 0xEDD18A01U,
                         0xEE253A08U, 0xEE653A88U, 0xEE264A08U, 0xED918A04U,
                         0xEC925A03U, 0xEE060AA8U, 0xEE470A28U, 0xEE071AA8U,
                         0xEDD18A07U, 0xEE461A88U, 0xEE072A08U, 0xEE472A88U,
                         0xED918A02U, 0xEE063AA8U, 0xEE473A28U, 0xEE074AA8U,
                         0xEDD18A05U, 0xEE050A08U, 0xEE450A88U, 0xEE061A08U,
                         0xED918A08U, 0xEE451A28U, 0xEE052AA8U, 0xEE462A28U,
                         0xEE053A08U, 0xEE453A88U, 0xEE064A08U, 0xECBD8B02U,
                         0xEC800A09U, 0xE12FFF1EU}) {
                    pushW(w);
                }
                const uint32_t pLnIf = 0x00100000U + static_cast<uint32_t>(code6b.size());
                for (uint32_t w : {0xE5902000U, 0xE5801000U, 0xE5810004U, 0xE3520000U,
                                   0xE5812000U, 0x15821004U, 0xE12FFF1EU}) {
                    pushW(w);
                }
                const uint32_t pLnEr = 0x00100000U + static_cast<uint32_t>(code6b.size());
                for (uint32_t w : {0xE5901000U, 0xE3510000U, 0x15902004U, 0x15812004U,
                                   0xE5901004U, 0xE3510000U, 0x15902000U, 0x15812000U,
                                   0xE3A01000U, 0xE5801004U, 0xE5801000U, 0xE12FFF1EU}) {
                    pushW(w);
                }
                const uint32_t pPasb = 0x00100000U + static_cast<uint32_t>(code6b.size());
                for (uint32_t w : {0xE3510000U, 0xDA000004U, 0xE3520000U, 0x0A000002U,
                                   0xE3A03000U, 0xE4803004U, 0xE8800006U, 0xE12FFF1EU}) {
                    pushW(w);
                }
                const uint32_t kAtanTable = kBase + 0x5200U;
                const uint32_t pAtan = 0x00100000U + static_cast<uint32_t>(code6b.size());
                for (uint32_t w : {0xEDDF0A0EU, 0xE59F1038U, 0xEE600A20U, 0xEEBD0AE0U,
                                   0xEE100A10U, 0xEE000A10U, 0xE0811180U, 0xED911A01U,
                                   0xE5911000U, 0xEEB80AC0U, 0xEE300AC0U, 0xEE210A00U,
                                   0xEEBC0AC0U, 0xEE100A10U, 0xE0800001U, 0xE12FFF1EU,
                                   0x43000000U, kAtanTable}) {
                    pushW(w);
                }
                const uint32_t kSinCosTable = kBase + 0x5400U;
                const uint32_t pSinCos = 0x00100000U + static_cast<uint32_t>(code6b.size());
                for (uint32_t w : {0xE3C234FFU, 0xEE023A10U, 0xE1A03C22U, 0xE59F2028U,
                                   0xEEB82A42U, 0xE0822203U, 0xEDDF2A06U, 0xEE223A22U,
                                   0xEC920A04U, 0xEE000A83U, 0xEE011A83U, 0xED800A00U,
                                   0xED811A00U, 0xE12FFF1EU, 0x33800000U, kSinCosTable}) {
                    pushW(w);
                }

                Sm3dlNativeGame::CtrFastLibcFunctions d6b{};
                Sm3dlNativeGame::FindCtrFastLibcFunctions(0x00100000U, code6b, d6b);
                Require(d6b.Mtx44CopyPcs.First() == pM44B &&
                            d6b.Mtx33CopyPcs.First() == pM33Copy &&
                            d6b.Mtx34FromMtx33Vec3Pcs.First() == pM34From &&
                            d6b.Mtx33MultPcs.First() == pM33Mult &&
                            d6b.ListNodeInsertFrontPc == pLnIf &&
                            d6b.ListNodeErasePc == pLnEr &&
                            d6b.PtrArraySetBufferPc == pPasb &&
                            d6b.AtanIdxCorePc == pAtan &&
                            d6b.AtanIdxTableAddr == kAtanTable &&
                            d6b.SinCosIdxPc == pSinCos &&
                            d6b.SinCosTableAddr == kSinCosTable,
                        "discover Wave 6B matrix, list, array, and math routines");

                // MTX33Copy (single-page + cross-page + forward overlap).
                for (const uint32_t srcOff : {0x5000U, 0x0FE8U}) {
                    uint32_t srcW[9]{};
                    for (uint32_t k = 0U; k < 9U; ++k) srcW[k] = 0x40000000U + k * 0x111U;
                    Require(mem.WriteBytes(kBase + srcOff, std::span<const uint8_t>(
                                reinterpret_cast<const uint8_t*>(srcW), sizeof(srcW))),
                            "write mtx33 src");
                    sm3dl::recomp::a32::GuestState gs{};
                    Sm3dlNativeGame::Sm3dlAotArchitecturalState s(gs);
                    const uint32_t dstAddr = kBase + srcOff + 4U;
                    s.R[0] = dstAddr; s.R[1] = kBase + srcOff; s.R[14] = kLr;
                    uint32_t bud = 10U;
                    const uint64_t fl = callThumbLeaf(&sm3dl_fast_mtx33_copy_entry, gs, s, bud);
                    uint32_t outW[9]{};
                    Require(mem.ReadBytes(dstAddr, std::span<uint8_t>(
                                reinterpret_cast<uint8_t*>(outW), sizeof(outW))),
                            "read mtx33 dst");
                    bool eq = true;
                    for (uint32_t k = 0U; k < 9U; ++k) eq = eq && (outW[k] == srcW[k]);
                    Require((fl & 0xFFU) == 0U && (fl >> 32U) == kLr && bud == 9U && eq,
                            "mtx33_copy overlap-safe");
                }

                // MTX34FromMtx33AndVec3 (single-page + cross-page + alias out == m33).
                for (const uint32_t mOff : {0x5060U, 0x0FE0U}) {
                    const float m33[9] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
                    const float v3[3] = {10, 20, 30};
                    const uint32_t vAddr = kBase + 0x50B0U;
                    Require(mem.WriteBytes(kBase + mOff, std::span<const uint8_t>(
                                reinterpret_cast<const uint8_t*>(m33), sizeof(m33))) &&
                                mem.WriteBytes(vAddr, std::span<const uint8_t>(
                                    reinterpret_cast<const uint8_t*>(v3), sizeof(v3))),
                            "write mtx34_from");
                    sm3dl::recomp::a32::GuestState gs{};
                    Sm3dlNativeGame::Sm3dlAotArchitecturalState s(gs);
                    s.R[0] = kBase + mOff; s.R[1] = kBase + mOff; s.R[2] = vAddr; s.R[14] = kLr;
                    uint32_t bud = 10U;
                    const uint64_t fl = callThumbLeaf(&sm3dl_fast_mtx34_from_m33_v3_entry, gs, s, bud);
                    float out[12]{};
                    Require(mem.ReadBytes(kBase + mOff, std::span<uint8_t>(
                                reinterpret_cast<uint8_t*>(out), sizeof(out))),
                            "read mtx34_from");
                    const float exp[12] = {1, 2, 3, 10, 4, 5, 6, 20, 7, 8, 9, 30};
                    bool eq = true;
                    for (uint32_t k = 0U; k < 12U; ++k) eq = eq && (out[k] == exp[k]);
                    Require((fl & 0xFFU) == 0U && (fl >> 32U) == kLr && bud == 9U && eq,
                            "mtx34_from_m33_v3 alias");
                }

                // MTX33Mult (asymmetric 3x3, single-page + cross-page + alias out == a).
                for (const uint32_t aOff : {0x5100U, 0x0FE8U}) {
                    const float a[9] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
                    const float b[9] = {9, 8, 7, 6, 5, 4, 3, 2, 1};
                    const uint32_t bAddr = kBase + 0x5140U;
                    Require(mem.WriteBytes(kBase + aOff, std::span<const uint8_t>(
                                reinterpret_cast<const uint8_t*>(a), sizeof(a))) &&
                                mem.WriteBytes(bAddr, std::span<const uint8_t>(
                                    reinterpret_cast<const uint8_t*>(b), sizeof(b))),
                            "write mtx33_mult");
                    sm3dl::recomp::a32::GuestState gs{};
                    Sm3dlNativeGame::Sm3dlAotArchitecturalState s(gs);
                    s.R[0] = kBase + aOff; s.R[1] = kBase + aOff; s.R[2] = bAddr; s.R[14] = kLr;
                    uint32_t bud = 10U;
                    const uint64_t fl = callThumbLeaf(&sm3dl_fast_mtx33_mult_entry, gs, s, bud);
                    float out[9]{};
                    Require(mem.ReadBytes(kBase + aOff, std::span<uint8_t>(
                                reinterpret_cast<uint8_t*>(out), sizeof(out))),
                            "read mtx33_mult");
                    const float exp[9] = {30, 24, 18, 84, 69, 54, 138, 114, 90};
                    bool eq = true;
                    for (uint32_t k = 0U; k < 9U; ++k) eq = eq && (out[k] == exp[k]);
                    Require((fl & 0xFFU) == 0U && (fl >> 32U) == kLr && bud == 9U && eq,
                            "mtx33_mult values");
                }

                // ListNode insertFront + erase across distinct pages.
                {
                    const uint32_t nA = kBase + 0x5180U;
                    const uint32_t nB = kBase + 0x6180U; // different page
                    const uint32_t nC = kBase + 0x51A0U;
                    const uint32_t zeros[2] = {0U, 0U};
                    Require(mem.WriteBytes(nA, std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(zeros), 8U)) &&
                                mem.WriteBytes(nB, std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(zeros), 8U)) &&
                                mem.WriteBytes(nC, std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(zeros), 8U)),
                            "init list nodes");
                    sm3dl::recomp::a32::GuestState gs{};
                    Sm3dlNativeGame::Sm3dlAotArchitecturalState s(gs);
                    uint32_t bud = 20U;
                    // Insert B in front of C -> B <-> C
                    s.R[0] = nC; s.R[1] = nB; s.R[14] = kLr;
                    (void)callThumbLeaf(&sm3dl_fast_list_node_insert_front_entry, gs, s, bud);
                    // Insert A in front of B -> A <-> B <-> C
                    s.R[0] = nB; s.R[1] = nA; s.R[14] = kLr;
                    (void)callThumbLeaf(&sm3dl_fast_list_node_insert_front_entry, gs, s, bud);
                    uint32_t aP = 0, aN = 0, bP = 0, bN = 0, cP = 0, cN = 0;
                    Require(mem.ReadFast<uint32_t>(nA, &aP) && mem.ReadFast<uint32_t>(nA + 4U, &aN) &&
                                mem.ReadFast<uint32_t>(nB, &bP) && mem.ReadFast<uint32_t>(nB + 4U, &bN) &&
                                mem.ReadFast<uint32_t>(nC, &cP) && mem.ReadFast<uint32_t>(nC + 4U, &cN),
                            "read list after insert");
                    Require(aP == 0U && aN == nB && bP == nA && bN == nC && cP == nB && cN == 0U,
                            "list insertFront topology");
                    // Erase middle B -> A <-> C, B cleared
                    s.R[0] = nB; s.R[14] = kLr;
                    (void)callThumbLeaf(&sm3dl_fast_list_node_erase_entry, gs, s, bud);
                    Require(mem.ReadFast<uint32_t>(nA + 4U, &aN) &&
                                mem.ReadFast<uint32_t>(nB, &bP) && mem.ReadFast<uint32_t>(nB + 4U, &bN) &&
                                mem.ReadFast<uint32_t>(nC, &cP),
                            "read list after erase");
                    Require(aN == nC && cP == nA && bP == 0U && bN == 0U, "list erase middle");
                }

                // PtrArray setBuffer (max<=0 no-op, buf=0 no-op, valid write).
                {
                    const uint32_t arr = kBase + 0x51C0U;
                    const uint32_t sentinel[3] = {7U, 8U, 9U};
                    Require(mem.WriteBytes(arr, std::span<const uint8_t>(
                                reinterpret_cast<const uint8_t*>(sentinel), sizeof(sentinel))),
                            "init ptr_arr");
                    sm3dl::recomp::a32::GuestState gs{};
                    Sm3dlNativeGame::Sm3dlAotArchitecturalState s(gs);
                    uint32_t bud = 10U;
                    s.R[0] = arr; s.R[1] = 0xFFFFFFFFU; s.R[2] = kBase; s.R[14] = kLr;
                    (void)callThumbLeaf(&sm3dl_fast_ptr_array_set_buffer_entry, gs, s, bud);
                    uint32_t w[3]{};
                    Require(mem.ReadBytes(arr, std::span<uint8_t>(reinterpret_cast<uint8_t*>(w), 12U)) &&
                                w[0] == 7U && w[1] == 8U && w[2] == 9U,
                            "ptr_arr negative max noop");
                    s.R[0] = arr; s.R[1] = 16U; s.R[2] = 0U; s.R[14] = kLr;
                    (void)callThumbLeaf(&sm3dl_fast_ptr_array_set_buffer_entry, gs, s, bud);
                    Require(mem.ReadBytes(arr, std::span<uint8_t>(reinterpret_cast<uint8_t*>(w), 12U)) &&
                                w[0] == 7U,
                            "ptr_arr null buf noop");
                    s.R[0] = arr; s.R[1] = 32U; s.R[2] = kBase + 0x100U; s.R[14] = kLr;
                    (void)callThumbLeaf(&sm3dl_fast_ptr_array_set_buffer_entry, gs, s, bud);
                    Require(mem.ReadBytes(arr, std::span<uint8_t>(reinterpret_cast<uint8_t*>(w), 12U)) &&
                                w[0] == 0U && w[1] == 32U && w[2] == kBase + 0x100U,
                            "ptr_arr setBuffer valid");
                }

                // AtanIdxCore + SinCosIdx.
                {
                    struct AtanEntry { uint32_t Base; float Delta; };
                    const AtanEntry atanRows[3] = {
                        {1000U, 100.0F},
                        {1100U, 200.0F},
                        {1300U, 400.0F},
                    };
                    Require(mem.WriteBytes(kAtanTable, std::span<const uint8_t>(
                                reinterpret_cast<const uint8_t*>(atanRows), sizeof(atanRows))),
                            "write atan table");
                    const float scRows[4] = {0.25F, 0.5F, 0.75F, -0.25F};
                    // Put entry at index 2 (angle >> 24 == 2) -> offset 32.
                    Require(mem.WriteBytes(kSinCosTable + 32U, std::span<const uint8_t>(
                                reinterpret_cast<const uint8_t*>(scRows), sizeof(scRows))),
                            "write sincos table");
                    Sm3dlNativeGame::SetCtrFastMathTables({kAtanTable, kSinCosTable});

                    sm3dl::recomp::a32::GuestState gs{};
                    const float xVal = 1.5F / 128.0F; // idx=1, frac=0.5 -> 1100 + 200*0.5 = 1200
                    std::memcpy(&gs.vfp[0], &xVal, sizeof(float));
                    Sm3dlNativeGame::Sm3dlAotArchitecturalState s(gs);
                    s.R[14] = kLr;
                    uint32_t bud = 10U;
                    uint64_t fl = callThumbLeaf(&sm3dl_fast_atan_idx_core_entry, gs, s, bud);
                    Require((fl & 0xFFU) == 0U && (fl >> 32U) == kLr && s.R[0] == 1200U,
                            "atan_idx_core fast");

                    // SinCosIdx: same-page AND cross-page output pointers.
                    for (const uint32_t cosAddr : {kBase + 0x51F4U, kBase + 0x61F4U}) {
                        const uint32_t sinAddr = kBase + 0x51F0U;
                        // angle: idx=2, low=0x800000 -> frac = 0.5 -> sin=0.5, cos=0.625
                        s.R[0] = sinAddr; s.R[1] = cosAddr; s.R[2] = 0x02800000U; s.R[14] = kLr;
                        fl = callThumbLeaf(&sm3dl_fast_sincos_idx_entry, gs, s, bud);
                        float sOut = 0.0F, cOut = 0.0F;
                        Require(mem.ReadBytes(sinAddr, std::span<uint8_t>(reinterpret_cast<uint8_t*>(&sOut), 4U)) &&
                                    mem.ReadBytes(cosAddr, std::span<uint8_t>(reinterpret_cast<uint8_t*>(&cOut), 4U)),
                                "read sincos out");
                        Require((fl & 0xFFU) == 0U && (fl >> 32U) == kLr &&
                                    sOut == 0.5F && cOut == 0.625F,
                                "sincos_idx values");
                    }
                    Sm3dlNativeGame::SetCtrFastMathTables({});
                }
            }
        }
    }
#endif
}

void TestCooperativeYaz0AndStringTableCaches() {
    using namespace Sm3dlNativeGame;
    NativeA32Memory mem;
    constexpr uint32_t kBase = 0x14000000U;
    constexpr uint32_t kSize = 2U * 1024U * 1024U;
    std::string mapErr;
    Require(mem.MapRegion({"coop_yaz0_ram", kBase, kSize, true, false, {}}, &mapErr), mapErr.c_str());

    // 1. Build a 256 KiB store-mode Yaz0 stream (flags = 0xFF every 8 bytes).
    constexpr uint32_t kDecompSize = 256U * 1024U;
    std::vector<uint8_t> expected(kDecompSize);
    for (uint32_t i = 0U; i < kDecompSize; ++i) {
        expected[i] = static_cast<uint8_t>((i * 37U + (i >> 8U) * 13U) & 0xFFU);
    }
    std::vector<uint8_t> yaz0;
    yaz0.reserve(16U + kDecompSize + kDecompSize / 8U);
    yaz0.push_back('Y'); yaz0.push_back('a'); yaz0.push_back('z'); yaz0.push_back('0');
    yaz0.push_back(static_cast<uint8_t>((kDecompSize >> 24U) & 0xFFU));
    yaz0.push_back(static_cast<uint8_t>((kDecompSize >> 16U) & 0xFFU));
    yaz0.push_back(static_cast<uint8_t>((kDecompSize >> 8U) & 0xFFU));
    yaz0.push_back(static_cast<uint8_t>(kDecompSize & 0xFFU));
    for (int z = 0; z < 8; ++z) yaz0.push_back(0U);
    for (uint32_t i = 0U; i < kDecompSize; i += 8U) {
        yaz0.push_back(0xFFU);
        for (uint32_t b = 0U; b < 8U; ++b) {
            yaz0.push_back(expected[i + b]);
        }
    }

    const uint32_t srcAddr = kBase + 0x1000U;
    const uint32_t dstAddr = kBase + 0x80000U;
    Require(mem.WriteBytes(srcAddr, yaz0), "write yaz0 src");
    ResetCtrYaz0RuntimeStats();
    ResetCtrYaz0ResumableState();

    // Force cooperative yielding after every 64 KiB chunk (deadlineNs = 1 is in the past).
    uint32_t ret = 0U;
    uint32_t fault = 0U;
    uint32_t yieldCount = 0U;
    CtrYaz0ExecStatus st = CtrYaz0ExecStatus::Yielded;
    while (st == CtrYaz0ExecStatus::Yielded) {
        st = ExecuteCtrYaz0DecompEx(mem, dstAddr, srcAddr, 1, ret, fault);
        if (st == CtrYaz0ExecStatus::Yielded) {
            ++yieldCount;
            Require(yieldCount < 32U, "cooperative yaz0 must finish in bounded slices");
        }
    }
    Require(st == CtrYaz0ExecStatus::Completed && ret == kDecompSize && yieldCount >= 3U,
            "cooperative yaz0 decomp must yield multiple times and complete cleanly");
    std::vector<uint8_t> got(kDecompSize);
    Require(mem.ReadBytes(dstAddr, got) && got == expected,
            "cooperative yaz0 output must match bit-for-bit");

    // Second call with same payload must hit the 24 MiB decompressed-SZS LRU cache.
    const uint32_t dst2Addr = kBase + 0xC8000U;
    const auto beforeCache = GetCtrYaz0RuntimeStats();
    st = ExecuteCtrYaz0DecompEx(mem, dst2Addr, srcAddr, 0, ret, fault);
    const auto afterCache = GetCtrYaz0RuntimeStats();
    Require(st == CtrYaz0ExecStatus::Completed && ret == kDecompSize &&
                afterCache.CacheHits == beforeCache.CacheHits + 1U,
            "repeated yaz0 decomp must hit LRU cache");
    Require(mem.ReadBytes(dst2Addr, got) && got == expected,
            "cached yaz0 output must match bit-for-bit");

    // Streaming Yaz0 cooperative preemption must advance srcAddr/srcLen cleanly.
    const uint32_t ctxAddr = kBase + 0x100U;
    const uint32_t streamDst = kBase + 0x110000U;
    std::array<uint8_t, 19U> ctxBytes{};
    std::memcpy(ctxBytes.data() + 0U, &streamDst, 4U);
    ctxBytes[18U] = 16U;
    Require(mem.WriteBytes(ctxAddr, ctxBytes), "write stream ctx");
    uint32_t curSrc = srcAddr;
    uint32_t remLen = static_cast<uint32_t>(yaz0.size());
    uint32_t streamYields = 0U;
    st = CtrYaz0ExecStatus::Yielded;
    while (st == CtrYaz0ExecStatus::Yielded) {
        uint32_t consumed = 0U;
        st = ExecuteCtrYaz0StreamDecompEx(mem, ctxAddr, curSrc, remLen, 1, ret, fault, consumed);
        if (st == CtrYaz0ExecStatus::Yielded) {
            Require(consumed > 0U && consumed < remLen, "stream yield must report partial consumed bytes");
            curSrc += consumed;
            remLen -= consumed;
            ++streamYields;
            Require(streamYields < 32U, "stream yaz0 must finish in bounded slices");
        }
    }
    Require(st == CtrYaz0ExecStatus::Completed && ret == 0U && streamYields >= 3U,
            "cooperative stream yaz0 must yield and finish");
    Require(mem.ReadBytes(streamDst, got) && got == expected,
            "cooperative stream yaz0 output must match bit-for-bit");

    // 2. Test O(1) hash-cached eflk / SLNK / ResTable lookups + RangeWriteGeneration invalidation.
    ResetCtrFastTableLookupCaches();
    const auto writeU32 = [&](uint32_t a, uint32_t v) {
        Require(mem.WriteFast<uint32_t>(a, v), "writeU32");
    };
    const auto writeStr = [&](uint32_t a, const char* s) {
        Require(mem.WriteBytes(a, std::span<const uint8_t>(
                                      reinterpret_cast<const uint8_t*>(s), std::strlen(s) + 1U)),
                "writeStr");
    };

    // 'eflk' table
    const uint32_t eflkMgr = kBase + 0x160000U;
    const uint32_t eflkArr = kBase + 0x160040U;
    const uint32_t eflkTbl = kBase + 0x161000U;
    const uint32_t keyAddr = kBase + 0x160200U;
    writeU32(eflkMgr + 4U, 1U);
    writeU32(eflkMgr + 8U, eflkArr);
    writeU32(eflkArr + 0U, eflkTbl);
    writeU32(eflkTbl + 0U, 0x6B6C6665U); // "eflk"
    writeU32(eflkTbl + 4U, 9U);
    writeU32(eflkTbl + 8U, 2U);
    writeU32(eflkTbl + 12U, 0x100U); // strTabOff
    writeU32(eflkTbl + 16U, 0x200U); writeU32(eflkTbl + 20U, 0U);
    writeU32(eflkTbl + 24U, 0x280U); writeU32(eflkTbl + 28U, 16U);
    writeStr(eflkTbl + 0x100U + 0U, "VillagerA");
    writeStr(eflkTbl + 0x100U + 16U, "Cucco");
    writeStr(keyAddr, "Cucco");
    uint32_t res = 0U;
    Require(ExecuteCtrFastNwEflkFind(mem, eflkMgr, keyAddr, res, fault) && res == eflkTbl + 0x280U,
            "eflk find initial hit");
    Require(ExecuteCtrFastNwEflkFind(mem, eflkMgr, keyAddr, res, fault) && res == eflkTbl + 0x280U,
            "eflk find cached hit");
    writeStr(keyAddr, "MissingActor");
    Require(ExecuteCtrFastNwEflkFind(mem, eflkMgr, keyAddr, res, fault) && res == 0U,
            "eflk find cached miss");
    // Mutate string table in place and verify cache invalidates via RangeWriteGeneration.
    writeStr(eflkTbl + 0x100U + 16U, "MissingActor");
    Require(ExecuteCtrFastNwEflkFind(mem, eflkMgr, keyAddr, res, fault) && res == eflkTbl + 0x280U,
            "eflk cache must invalidate when guest string table is mutated");

    // 'SLNK' table (verifies [entry + 0x1C] == strTab side effect)
    const uint32_t slnkMgr = kBase + 0x164000U;
    const uint32_t slnkArr = kBase + 0x164040U;
    const uint32_t slnkTbl = kBase + 0x165000U;
    const uint32_t slnkStrTab = slnkTbl + 16U + 2U * 4U;
    writeU32(slnkMgr + 4U, 1U);
    writeU32(slnkMgr + 8U, slnkArr);
    writeU32(slnkArr + 0U, slnkTbl);
    writeU32(slnkTbl + 0U, 0x4B4E4C53U); // "SLNK"
    writeU32(slnkTbl + 8U, 50U);
    writeU32(slnkTbl + 12U, 2U);
    writeU32(slnkTbl + 16U, 0x100U);
    writeU32(slnkTbl + 20U, 0x140U);
    writeU32(slnkTbl + 0x100U + 8U, 0U);
    writeU32(slnkTbl + 0x140U + 8U, 16U);
    writeStr(slnkStrTab + 0U, "SndDoor");
    writeStr(slnkStrTab + 16U, "SndBell");
    writeStr(keyAddr, "SndBell");
    Require(ExecuteCtrFastNwSlnkFind(mem, slnkMgr, keyAddr, res, fault) && res == slnkTbl + 0x140U,
            "slnk find hit");
    uint32_t stampedStrTab = 0U;
    Require(mem.ReadFast<uint32_t>(slnkTbl + 0x140U + 0x1CU, &stampedStrTab) &&
                stampedStrTab == slnkStrTab,
            "slnk find must stamp [entry + 0x1C] = strTab");

    // Stride-60 resource table find
    const uint32_t contAddr = kBase + 0x168000U;
    const uint32_t slotsArr = kBase + 0x168040U;
    const uint32_t rTbl = kBase + 0x168100U;
    const uint32_t rHdr = kBase + 0x168140U;
    const uint32_t rArr = kBase + 0x169000U;
    const uint32_t rStr = kBase + 0x16A000U;
    const uint32_t obj0 = kBase + 0x168200U;
    const uint32_t obj1 = kBase + 0x168240U;
    writeU32(contAddr + 0x0CU, slotsArr);
    writeU32(slotsArr + 4U, rTbl); // slot 1
    writeU32(rTbl + 0x0CU, rHdr);
    writeU32(rHdr + 0x08U, 2U);
    writeU32(rTbl + 0x10U, rStr);
    writeU32(rTbl + 0x18U, rArr);
    writeU32(rArr + 0U, obj0);
    writeU32(rArr + 60U, obj1);
    writeU32(obj0 + 8U, 0U);
    writeU32(obj1 + 8U, 16U);
    writeStr(rStr + 0U, "ObjPot");
    writeStr(rStr + 16U, "ObjSign");
    writeStr(keyAddr, "ObjSign");
    Require(ExecuteCtrFastResTableFind(mem, contAddr, keyAddr, 1U, res, fault) && res == 1U,
            "res table find hit");
    Require(ExecuteCtrFastResTableFind(mem, contAddr, keyAddr, 0U, res, fault) && res == 0xFFFFFFFFU,
            "res table find null slot returns -1");

    // Stride-8 (namePtr, u32 val) pair table find (-1 and 0xFFFF miss variants)
    const uint32_t pairTbl = kBase + 0x16B000U;
    const uint32_t pairArr = kBase + 0x16B040U;
    const uint32_t pairStr0 = kBase + 0x16B100U;
    const uint32_t pairStr1 = kBase + 0x16B120U;
    writeU32(pairTbl + 4U, 2U);
    writeU32(pairTbl + 8U, pairArr);
    writeU32(pairArr + 0U, pairStr0);
    writeU32(pairArr + 4U, 42U);
    writeU32(pairArr + 8U, pairStr1);
    writeU32(pairArr + 12U, 77U);
    writeStr(pairStr0, "PtclSpark");
    writeStr(pairStr1, "PtclSplash");
    writeStr(keyAddr, "PtclSplash");
    Require(ExecuteCtrFastNwStrPairFind(mem, pairTbl, keyAddr, 0xFFFFFFFFU, res, fault) && res == 77U,
            "strpair find hit");
    Require(ExecuteCtrFastNwStrPairFind(mem, pairTbl, keyAddr, 0x0000FFFFU, res, fault) && res == 77U,
            "strpair find cached hit");
    writeStr(keyAddr, "PtclNone");
    Require(ExecuteCtrFastNwStrPairFind(mem, pairTbl, keyAddr, 0xFFFFFFFFU, res, fault) && res == 0xFFFFFFFFU,
            "strpair find -1 miss");
    Require(ExecuteCtrFastNwStrPairFind(mem, pairTbl, keyAddr, 0x0000FFFFU, res, fault) && res == 0x0000FFFFU,
            "strpair find 0xFFFF miss");

    // 7-slot sead::PtrArray SafeString lookup (direct, cached, invalidation, slot 7, fallback chain, default -1)
    const uint32_t ssMgr = kBase + 0x170000U;
    const uint32_t ssKeyObj = kBase + 0x174000U;
    const uint32_t ssKeyStr = kBase + 0x174040U;
    writeU32(ssKeyObj + 4U, ssKeyStr);
    const uint32_t ssSlot0Arr = kBase + 0x174100U;
    const uint32_t ssSlot1Arr = kBase + 0x174140U;
    const uint32_t ssSlot4Arr = kBase + 0x174180U;
    const uint32_t ssObj0 = kBase + 0x174200U;
    const uint32_t ssObj1 = kBase + 0x174280U;
    const uint32_t ssObj4 = kBase + 0x174300U;
    const uint32_t ssName0 = kBase + 0x174400U;
    const uint32_t ssName1 = kBase + 0x174440U;
    const uint32_t ssName4 = kBase + 0x174480U;
    writeStr(ssName0, "CommonHero");
    writeStr(ssName1, "StageShared");
    writeStr(ssName4, "VillageNpc");
    writeU32(ssObj0 + 0x28U, ssName0);
    writeU32(ssObj1 + 0x28U, ssName1);
    writeU32(ssObj4 + 0x28U, ssName4);
    writeU32(ssSlot0Arr, ssObj0);
    writeU32(ssSlot1Arr, ssObj1);
    writeU32(ssSlot4Arr, ssObj4);
    auto setSeadSlot = [&](uint32_t s, uint32_t cnt, uint32_t arr) {
        const uint32_t p = ssMgr + 0x10U + s * (101U * 8U) + 0x0CU;
        writeU32(p + 0U, cnt);
        writeU32(p + 8U, arr);
    };
    setSeadSlot(0U, 1U, ssSlot0Arr);
    setSeadSlot(1U, 1U, ssSlot1Arr);
    setSeadSlot(2U, 0U, 0U);
    setSeadSlot(4U, 1U, ssSlot4Arr);
    const uint32_t defaultOff = 0x1FA4U;
    Require(mem.WriteFast<uint8_t>(ssMgr + defaultOff, 4U), "write default slot");
    writeStr(ssKeyStr, "VillageNpc");
    Require(ExecuteCtrFastSeadSlotArrayFind(mem, ssMgr, ssKeyObj, -1, defaultOff, res, fault) && res == ssObj4,
            "sead slot find default slot hit");
    Require(ExecuteCtrFastSeadSlotArrayFind(mem, ssMgr, ssKeyObj, 4, defaultOff, res, fault) && res == ssObj4,
            "sead slot find cached hit");
    // Fallback chain: slot 4 -> (slot 2 empty) -> slot 1 -> slot 0
    writeStr(ssKeyStr, "StageShared");
    Require(ExecuteCtrFastSeadSlotArrayFind(mem, ssMgr, ssKeyObj, 4, defaultOff, res, fault) && res == ssObj1,
            "sead slot find fallback 4 -> 1");
    writeStr(ssKeyStr, "CommonHero");
    Require(ExecuteCtrFastSeadSlotArrayFind(mem, ssMgr, ssKeyObj, 4, defaultOff, res, fault) && res == ssObj0,
            "sead slot find fallback 4 -> 1 -> 0");
    // Slot 7 scans all slots 0..6
    writeStr(ssKeyStr, "VillageNpc");
    Require(ExecuteCtrFastSeadSlotArrayFind(mem, ssMgr, ssKeyObj, 7, defaultOff, res, fault) && res == ssObj4,
            "sead slot find slot 7 scans all slots");
    // Mutating object name string invalidates cache cleanly
    writeStr(ssName4, "VillageGuard");
    writeStr(ssKeyStr, "VillageGuard");
    Require(ExecuteCtrFastSeadSlotArrayFind(mem, ssMgr, ssKeyObj, 4, defaultOff, res, fault) && res == ssObj4,
            "sead slot find cache invalidates on string mutation");

    // NintendoWare BCH relocation HLE (bit-exact across pointer, VRAM/phys, addr-list, and error cases)
    const uint32_t bchOut = kBase + 0x180000U;
    const uint32_t bchSp = kBase + 0x180040U;
    const uint32_t bchSecs = kBase + 0x180080U;
    const uint32_t bchHdr = kBase + 0x180100U;
    const uint32_t bchCurPtr = kBase + 0x180180U;
    const uint32_t bchAddrList = kBase + 0x180200U;
    const uint32_t bchRelocTbl = kBase + 0x180300U;
    const uint32_t bchVramFlag = kBase + 0x1803F0U;
    // Use linear FCRAM-range block inside the already-mapped 0x14000000 region.
    const uint32_t fcBase = kBase + 0x190000U;
    const uint32_t secMain = fcBase + 0x0000U;
    const uint32_t secStr = fcBase + 0x1000U;
    const uint32_t secGpu = fcBase + 0x2000U;
    const uint32_t secData = fcBase + 0x3000U;
    const uint32_t secExt = fcBase + 0x4000U;
    writeU32(bchSecs + 0U, secMain);
    writeU32(bchSecs + 4U, secStr);
    writeU32(bchSecs + 8U, secGpu);
    writeU32(bchSecs + 12U, secData);
    writeU32(bchSecs + 16U, secExt);
    writeU32(bchSecs + 32U, 0U);
    writeU32(bchSp + 0U, bchSecs);
    writeU32(bchSp + 4U, bchHdr);
    writeU32(bchSp + 8U, bchCurPtr);
    writeU32(bchCurPtr, bchAddrList);
    Require(mem.WriteFast<uint8_t>(bchVramFlag, 0U), "clear alt-VRAM flag");
    Require(mem.WriteFast<uint8_t>(bchHdr + 64U, 0U), "enable addr-list recording");
    Require(mem.WriteFast<uint16_t>(bchHdr + 66U, 3U), "expect 3 recorded physical addrs");
    // Entry 0: src=0 (main), tgt=0 (main ptr), off=0 -> [secMain+0] = secMain + 0x40
    // Entry 1: src=0, tgt=1 (str byte-off), off=4 -> [secMain+4] = secStr + 0x12
    // Entry 2: src=2 (gpu), tgt=5 (data phys>>3 + record), off=0 -> [secGpu+0] = phys(secData+0x80)>>3
    // Entry 3: src=2, tgt=7 (data phys-vram | 0x80000000 + record), off=1 -> [secGpu+4]
    // Entry 4: src=2, tgt=11 (ext phys-vram + record), off=2 -> [secGpu+8]
    // Entry 5: src=2, tgt=14 (vramPhys>>3), off=3 -> [secGpu+12] = 0x18000000>>3
    writeU32(secMain + 0U, 0x40U);
    writeU32(secMain + 4U, 0x12U);
    writeU32(secGpu + 0U, 0x80U);
    writeU32(secGpu + 4U, 0x100U);
    writeU32(secGpu + 8U, 0x20U);
    writeU32(secGpu + 12U, 0U);
    writeU32(bchRelocTbl + 0U, (0U << 29U) | (0U << 25U) | 0U);
    writeU32(bchRelocTbl + 4U, (0U << 29U) | (1U << 25U) | 4U);
    writeU32(bchRelocTbl + 8U, (2U << 29U) | (5U << 25U) | 0U);
    writeU32(bchRelocTbl + 12U, (2U << 29U) | (7U << 25U) | 1U);
    writeU32(bchRelocTbl + 16U, (2U << 29U) | (11U << 25U) | 2U);
    writeU32(bchRelocTbl + 20U, (2U << 29U) | (14U << 25U) | 3U);
    Require(ExecuteCtrFastNwBchRelocate(mem, bchOut, bchRelocTbl, 6U, bchSp, bchVramFlag, fault),
            "bch relocate succeeds");
    uint32_t v0 = 0U, v1 = 0U, v2 = 0U, v3 = 0U, v4 = 0U, v5 = 0U, outCur = 0U, outSt = 0U, rec0 = 0U;
    Require(mem.ReadFast<uint32_t>(secMain + 0U, &v0) && v0 == secMain + 0x40U &&
                mem.ReadFast<uint32_t>(secMain + 4U, &v1) && v1 == secStr + 0x12U &&
                mem.ReadFast<uint32_t>(secGpu + 0U, &v2) && v2 == ((secData + 0x80U + 0x0C000000U) >> 3U) &&
                mem.ReadFast<uint32_t>(secGpu + 4U, &v3) && v3 == (((secData + 0x100U + 0x0C000000U) - 0x18000000U) | 0x80000000U) &&
                mem.ReadFast<uint32_t>(secGpu + 8U, &v4) && v4 == ((secExt + 0x20U + 0x0C000000U) - 0x18000000U) &&
                mem.ReadFast<uint32_t>(secGpu + 12U, &v5) && v5 == (0x18000000U >> 3U) &&
                mem.ReadFast<uint32_t>(bchOut + 0U, &outCur) && outCur == bchAddrList &&
                mem.ReadFast<uint32_t>(bchOut + 4U, &outSt) && outSt == 0U &&
                mem.ReadFast<uint32_t>(bchAddrList + 0U, &rec0) && rec0 == secData + 0x80U,
            "bch relocate bit-exact outputs and address list");

    writeStr(keyAddr, "PtclNone");
    Require(ExecuteCtrFastNwStrPairFind(mem, pairTbl, keyAddr, 0xFFFFFFFFU, res, fault) && res == 0xFFFFFFFFU,
            "strpair neg1 miss");
    Require(ExecuteCtrFastNwStrPairFind(mem, pairTbl, keyAddr, 0x0000FFFFU, res, fault) && res == 0x0000FFFFU,
            "strpair u16max miss");
    writeStr(pairStr0, "PtclNone");
    Require(ExecuteCtrFastNwStrPairFind(mem, pairTbl, keyAddr, 0xFFFFFFFFU, res, fault) && res == 42U,
            "strpair cache invalidates on guest string mutation");

    // KCL collision triangle AABB + min-radius epilogue HLE test.
    const uint32_t kclThis = kBase + 0x1A0000U;
    const uint32_t kclData = kBase + 0x1A1000U;
    const uint32_t kclPos = kclData + 0x100U;
    const uint32_t kclNrm = kclData + 0x200U;
    const uint32_t kclTri = kclData + 0x300U;
    const uint32_t kclGlob = kBase + 0x1A2000U;
    const auto writeF32 = [&](uint32_t addr, float v) {
        uint32_t bits = 0U;
        std::memcpy(&bits, &v, sizeof(bits));
        writeU32(addr, bits);
    };
    const auto readF32 = [&](uint32_t addr) -> float {
        uint32_t bits = 0U;
        Require(mem.ReadFast<uint32_t>(addr, &bits), "read kcl f32");
        float v = 0.0F;
        std::memcpy(&v, &bits, sizeof(v));
        return v;
    };
    writeU32(kclThis + 180U, kclData);
    writeU32(kclThis + 200U, 3U); // tri 1 (valid right triangle) + tri 2 (degenerate denom<=0)
    writeU32(kclData + 0U, kclPos);
    writeU32(kclData + 4U, kclNrm);
    writeU32(kclData + 8U, kclTri);
    writeF32(kclData + 16U, 12.5F);
    writeF32(kclData + 56U, 4.0F);
    // v0 = (1, 2, 3) at pos[0]; v1 = (5, -1, 0) at pos[1]
    writeF32(kclPos + 0U, 1.0F); writeF32(kclPos + 4U, 2.0F); writeF32(kclPos + 8U, 3.0F);
    writeF32(kclPos + 12U, 5.0F); writeF32(kclPos + 16U, -1.0F); writeF32(kclPos + 20U, 0.0F);
    // nrm[0]=(0,1,0) fn, nrm[1]=(0,0,-1) e1, nrm[2]=(-1,0,0) e2, nrm[3]=(1,0,1) e3
    // cross(e1, fn) = (-1,0,0)? Wait: c1 = (fn.z*e1.y - fn.y*e1.z, ...) = (+1, 0, 0), d1 = 1 -> p1 = (3, 2, 3) for len=2
    // cross(fn, e2) = (e2.z*fn.y - e2.y*fn.z, e2.x*fn.z - e2.z*fn.x, e2.y*fn.x - e2.x*fn.y) = (0, 0, +1), d2 = 1 -> p2 = (1, 2, 5)
    writeF32(kclNrm + 0U, 0.0F); writeF32(kclNrm + 4U, 1.0F); writeF32(kclNrm + 8U, 0.0F);
    writeF32(kclNrm + 12U, 0.0F); writeF32(kclNrm + 16U, 0.0F); writeF32(kclNrm + 20U, -1.0F);
    writeF32(kclNrm + 24U, -1.0F); writeF32(kclNrm + 28U, 0.0F); writeF32(kclNrm + 32U, 0.0F);
    writeF32(kclNrm + 36U, 1.0F); writeF32(kclNrm + 40U, 0.0F); writeF32(kclNrm + 44U, 1.0F);
    // tri[1]: len=2.0, pos=0, fn=0, e1=1, e2=2, e3=3
    writeF32(kclTri + 16U, 2.0F);
    writeU32(kclTri + 20U, 0U | (0U << 16U));
    writeU32(kclTri + 24U, 1U | (2U << 16U));
    writeU32(kclTri + 28U, 3U);
    // tri[2]: degenerate (e3=0 -> denom=0 -> falls back to v0=pos[1]=(5,-1,0))
    writeF32(kclTri + 32U, 2.0F);
    writeU32(kclTri + 36U, 1U | (0U << 16U));
    writeU32(kclTri + 40U, 1U | (2U << 16U));
    writeU32(kclTri + 44U, 0U);
    writeF32(kclGlob + 0U, 10.0F);
    writeF32(kclGlob + 4U, 10.0F);
    Require(ExecuteCtrFastKclCollisionFinish(mem, kclThis, kclData, kclGlob, fault),
            "kcl collision finish succeeds");
    Require(readF32(kclThis + 208U) == 1.0F && readF32(kclThis + 212U) == -1.0F &&
                readF32(kclThis + 216U) == 0.0F && readF32(kclThis + 220U) == 5.0F &&
                readF32(kclThis + 224U) == 2.0F && readF32(kclThis + 228U) == 5.0F &&
                readF32(kclThis + 232U) == 16.0F &&
                readF32(kclGlob + 0U) == 4.0F && readF32(kclGlob + 4U) == 10.0F,
            "kcl collision finish computes exact AABB, radius squared, and global min trackers");

    ResetCtrYaz0ResumableState();
    ResetCtrFastTableLookupCaches();
}

} // namespace

int main() {
    TestSelectAndParallelGe();
    TestUsadAndMulHelpers();
    TestExternalCallPreservesFullStateForGenericTitles();
    TestNativeYaz0DiscoveryAndExecution();
    TestNativeFastLibcDiscoveryAndExecution();
    TestCooperativeYaz0AndStringTableCaches();
    std::cout << "sm3dl_whole_aot_asm_helpers_tests: ok\n";
    return 0;
}
