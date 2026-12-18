#include "sm3dl_whole_aot_asm_helpers.h"
#include "ctr_yaz0_hle.h"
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
}

} // namespace

int main() {
    TestSelectAndParallelGe();
    TestUsadAndMulHelpers();
    TestExternalCallPreservesFullStateForGenericTitles();
    TestNativeYaz0DiscoveryAndExecution();
    std::cout << "sm3dl_whole_aot_asm_helpers_tests: ok\n";
    return 0;
}
