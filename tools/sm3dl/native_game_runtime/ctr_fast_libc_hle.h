#pragma once

// Host-native AArch64 fast-ABI HLE for standard RVCT/ARMCC CTR library routines
// (memcpy, memmove, __aeabi_memcpy4, __aeabi_memclr, __aeabi_memclr4,
// __aeabi_memset, __aeabi_idivmod, __aeabi_uidivmod, strlen, strcmp, and
// string-equality helpers).
//
// Discovered strictly by exact ARM32 instruction byte signatures in the
// guest executable segment (never by title-specific hardcoded addresses) so it
// works automatically across all regions, revisions, and CTR titles.

#include "sm3dl_native_a32_memory.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>

namespace Sm3dlNativeGame {

struct CtrFastLibcFunctions {
    uint32_t MemcpyPc = 0U;        // __aeabi_memcpy (forward copy, r0=dst, r1=src, r2=len)
    uint32_t MemcpyV6Pc = 0U;      // RVCT rt_memcpy_v6 (word-aligning forward copy)
    uint32_t Memcpy4Pc = 0U;       // __aeabi_memcpy4 / __aeabi_memcpy8
    uint32_t MemmovePc = 0U;       // __aeabi_memmove (overlap-safe, r0=dst, r1=src, r2=len)
    uint32_t MemclrPc = 0U;        // __aeabi_memclr (r0=dst, r1=len)
    uint32_t Memclr4Pc = 0U;       // __aeabi_memclr4 / __aeabi_memclr8 (r0=dst, r1=len)
    uint32_t MemsetPc = 0U;        // __aeabi_memset (r0=dst, r1=len, r2=byte)
    uint32_t MemsetWordsPc = 0U;   // _memset (r0=dst, r1=len, r2=splatted 32-bit word)
    uint32_t IdivmodPc = 0U;       // __aeabi_idivmod (r0=num, r1=den -> r0=q, r1=r)
    uint32_t UidivmodPc = 0U;      // __aeabi_uidivmod (r0=num, r1=den -> r0=q, r1=r)
    uint32_t LdivmodPc = 0U;       // __aeabi_ldivmod (r0:r1=num, r2:r3=den -> r0:r1=q, r2:r3=r)
    uint32_t UldivmodPc = 0U;      // __aeabi_uldivmod (r0:r1=num, r2:r3=den -> r0:r1=q, r2:r3=r)
    uint32_t F2lzPc = 0U;          // __aeabi_f2lz (r0=float -> r0:r1=int64_t)
    uint32_t F2ulzPc = 0U;         // __aeabi_f2ulz (r0=float -> r0:r1=uint64_t)
    uint32_t StrlenPc = 0U;        // strlen (r0=s -> r0=len)
    uint32_t StrcmpPc = 0U;        // strcmp (r0=a, r1=b -> r0=cmp)
    uint32_t StreqPc = 0U;         // string equality (r0=a, r1=b -> r0=1 if equal else 0)
    uint32_t SeadRandomU32Pc = 0U; // sead::Random::getU32 (r0=state[4] -> r0=next u32)

    [[nodiscard]] bool Any() const noexcept {
        return MemcpyPc != 0U || MemcpyV6Pc != 0U || Memcpy4Pc != 0U || MemmovePc != 0U ||
               MemclrPc != 0U || Memclr4Pc != 0U || MemsetPc != 0U ||
               MemsetWordsPc != 0U || IdivmodPc != 0U || UidivmodPc != 0U ||
               LdivmodPc != 0U || UldivmodPc != 0U || F2lzPc != 0U || F2ulzPc != 0U ||
               StrlenPc != 0U || StrcmpPc != 0U || StreqPc != 0U ||
               SeadRandomU32Pc != 0U;
    }

    [[nodiscard]] size_t Count() const noexcept {
        size_t n = 0U;
        n += (MemcpyPc != 0U) ? 1U : 0U;
        n += (MemcpyV6Pc != 0U) ? 1U : 0U;
        n += (Memcpy4Pc != 0U) ? 1U : 0U;
        n += (MemmovePc != 0U) ? 1U : 0U;
        n += (MemclrPc != 0U) ? 1U : 0U;
        n += (Memclr4Pc != 0U) ? 1U : 0U;
        n += (MemsetPc != 0U) ? 1U : 0U;
        n += (MemsetWordsPc != 0U) ? 1U : 0U;
        n += (IdivmodPc != 0U) ? 1U : 0U;
        n += (UidivmodPc != 0U) ? 1U : 0U;
        n += (LdivmodPc != 0U) ? 1U : 0U;
        n += (UldivmodPc != 0U) ? 1U : 0U;
        n += (F2lzPc != 0U) ? 1U : 0U;
        n += (F2ulzPc != 0U) ? 1U : 0U;
        n += (StrlenPc != 0U) ? 1U : 0U;
        n += (StrcmpPc != 0U) ? 1U : 0U;
        n += (StreqPc != 0U) ? 1U : 0U;
        n += (SeadRandomU32Pc != 0U) ? 1U : 0U;
        return n;
    }
};

struct CtrFastLibcRuntimeStats {
    uint64_t CopyCalls = 0U;
    uint64_t CopyBytes = 0U;
    uint64_t FillCalls = 0U;
    uint64_t FillBytes = 0U;
    uint64_t StringCalls = 0U;
};

namespace detail {

inline std::atomic<uint64_t> gCtrFastLibcCopyCalls{0U};
inline std::atomic<uint64_t> gCtrFastLibcCopyBytes{0U};
inline std::atomic<uint64_t> gCtrFastLibcFillCalls{0U};
inline std::atomic<uint64_t> gCtrFastLibcFillBytes{0U};
inline std::atomic<uint64_t> gCtrFastLibcStringCalls{0U};

inline uint32_t ReadFastLibcLe32(const uint8_t* p) noexcept {
    uint32_t v = 0U;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline uint32_t DecodeArmBranchTarget(uint32_t pc, uint32_t word) noexcept {
    int32_t imm = static_cast<int32_t>(word & 0x00FFFFFFU);
    if ((imm & 0x00800000) != 0) {
        imm |= static_cast<int32_t>(0xFF000000U);
    }
    return pc + 8U + static_cast<uint32_t>(imm << 2);
}

} // namespace detail

[[nodiscard]] inline CtrFastLibcRuntimeStats GetCtrFastLibcRuntimeStats() noexcept {
    return {
        detail::gCtrFastLibcCopyCalls.load(std::memory_order_relaxed),
        detail::gCtrFastLibcCopyBytes.load(std::memory_order_relaxed),
        detail::gCtrFastLibcFillCalls.load(std::memory_order_relaxed),
        detail::gCtrFastLibcFillBytes.load(std::memory_order_relaxed),
        detail::gCtrFastLibcStringCalls.load(std::memory_order_relaxed),
    };
}

inline void ResetCtrFastLibcRuntimeStats() noexcept {
    detail::gCtrFastLibcCopyCalls.store(0U, std::memory_order_relaxed);
    detail::gCtrFastLibcCopyBytes.store(0U, std::memory_order_relaxed);
    detail::gCtrFastLibcFillCalls.store(0U, std::memory_order_relaxed);
    detail::gCtrFastLibcFillBytes.store(0U, std::memory_order_relaxed);
    detail::gCtrFastLibcStringCalls.store(0U, std::memory_order_relaxed);
}

inline void FindCtrFastLibcFunctions(uint32_t baseAddress,
                                     std::span<const uint8_t> codeBytes,
                                     CtrFastLibcFunctions& out) noexcept {
    const size_t nWords = codeBytes.size() / 4U;
    if (nWords < 14U) {
        return;
    }
    const auto W = [&](size_t idx) noexcept -> uint32_t {
        return detail::ReadFastLibcLe32(codeBytes.data() + idx * 4U);
    };

    // Pass 1: discover all self-contained RVCT signatures.
    for (size_t i = 0U; i + 10U <= nWords; ++i) {
        const uint32_t w0 = W(i);
        const uint32_t pc = baseAddress + static_cast<uint32_t>(i * 4U);

        // RVCT __aeabi_memcpy (forward copy; word 9 = 0xE0D120B2 excludes
        // the backward copy loop inside __aeabi_memmove which uses 0xE17120B2).
        if (out.MemcpyPc == 0U && w0 == 0xE3520008U &&
            W(i + 1U) == 0x8A00002FU && W(i + 2U) == 0x0A000029U &&
            W(i + 3U) == 0xE3520004U && W(i + 4U) == 0x8A00000DU &&
            W(i + 5U) == 0x0A000019U && W(i + 6U) == 0xE3520002U &&
            W(i + 7U) == 0x3A000005U && W(i + 8U) == 0x0A000013U &&
            W(i + 9U) == 0xE0D120B2U) {
            out.MemcpyPc = pc;
            continue;
        }

        // RVCT __aeabi_memmove.
        if (out.MemmovePc == 0U && w0 == 0xE0503001U &&
            W(i + 1U) == 0x21520003U &&
            (W(i + 2U) & 0xFF000000U) == 0x9A000000U &&
            W(i + 3U) == 0xE0800002U && W(i + 4U) == 0xE0811002U &&
            W(i + 5U) == 0xE3520008U && W(i + 6U) == 0x8A00002FU &&
            W(i + 7U) == 0x0A000029U) {
            out.MemmovePc = pc;
            continue;
        }

        // RVCT __aeabi_memcpy4 / __aeabi_memcpy8.
        if (out.Memcpy4Pc == 0U && w0 == 0xE92D47F0U &&
            W(i + 1U) == 0xE2522020U && W(i + 2U) == 0x3A000009U &&
            W(i + 3U) == 0xE8B10078U && W(i + 4U) == 0xF5D1F040U &&
            W(i + 5U) == 0xE8B10780U && W(i + 6U) == 0xE8A00078U &&
            W(i + 7U) == 0xE2522020U) {
            out.Memcpy4Pc = pc;
            continue;
        }

        // RVCT __aeabi_memclr4 / __aeabi_memclr8.
        if (out.Memclr4Pc == 0U && w0 == 0xE3A02000U &&
            W(i + 1U) == 0xE92D4000U && W(i + 2U) == 0xE1A03002U &&
            W(i + 3U) == 0xE1A0C002U && W(i + 4U) == 0xE1A0E002U &&
            W(i + 5U) == 0xE2511020U && W(i + 6U) == 0x28A0500CU &&
            W(i + 7U) == 0x28A0500CU) {
            out.Memclr4Pc = pc;
            continue;
        }

        // RVCT __aeabi_memclr (+4 is _memset taking r2=splatted 32-bit word).
        if (out.MemclrPc == 0U && w0 == 0xE3A02000U &&
            W(i + 1U) == 0xE3510004U && W(i + 2U) == 0x3A000007U &&
            W(i + 3U) == 0xE210C003U &&
            (W(i + 4U) & 0xFF000000U) == 0x0A000000U &&
            W(i + 5U) == 0xE26CC004U && W(i + 6U) == 0xE35C0002U &&
            W(i + 7U) == 0x14C02001U) {
            out.MemclrPc = pc;
            out.MemsetWordsPc = pc + 4U;
            continue;
        }

        // RVCT __aeabi_idivmod.
        if (out.IdivmodPc == 0U && w0 == 0xE1903001U &&
            W(i + 1U) == 0x4A00004DU && W(i + 2U) == 0xE07130A0U &&
            W(i + 3U) == 0x3A000044U && W(i + 4U) == 0xE3B02000U &&
            W(i + 5U) == 0xE0713220U && W(i + 6U) == 0x3A000034U &&
            W(i + 7U) == 0xE0713420U) {
            out.IdivmodPc = pc;
            continue;
        }

        // RVCT __aeabi_uidivmod (12-word stub branching into unsigned div core).
        if (out.UidivmodPc == 0U && i + 12U <= nWords && w0 == 0xE3B02000U &&
            W(i + 1U) == 0xE0713120U &&
            (W(i + 2U) & 0xFF000000U) == 0x3A000000U &&
            W(i + 3U) == 0xE07132A0U &&
            (W(i + 4U) & 0xFF000000U) == 0x3A000000U &&
            W(i + 5U) == 0xE0713420U &&
            (W(i + 6U) & 0xFF000000U) == 0x3A000000U &&
            W(i + 7U) == 0xE0713620U &&
            (W(i + 8U) & 0xFF000000U) == 0x3A000000U &&
            W(i + 9U) == 0xE0713820U &&
            (W(i + 10U) & 0xFF000000U) == 0x3A000000U &&
            (W(i + 11U) & 0xFF000000U) == 0xEA000000U) {
            out.UidivmodPc = pc;
            continue;
        }

        // RVCT __aeabi_ldivmod (20-word sign wrapper around __aeabi_uldivmod).
        if (out.LdivmodPc == 0U && i + 20U <= nWords && w0 == 0xE92D4010U &&
            W(i + 1U) == 0xE1B040C1U && W(i + 2U) == 0xE02440A3U &&
            W(i + 3U) == 0x5A000001U && W(i + 4U) == 0xE2700000U &&
            W(i + 5U) == 0xE2E11000U && W(i + 6U) == 0xE1130003U &&
            W(i + 7U) == 0x5A000001U && W(i + 8U) == 0xE2722000U &&
            W(i + 9U) == 0xE2E33000U &&
            (W(i + 10U) & 0xFF000000U) == 0xEB000000U &&
            W(i + 11U) == 0xE3140101U && W(i + 12U) == 0x0A000001U &&
            W(i + 13U) == 0xE2700000U && W(i + 14U) == 0xE2E11000U &&
            W(i + 15U) == 0xE3140102U && W(i + 16U) == 0x0A000001U &&
            W(i + 17U) == 0xE2722000U && W(i + 18U) == 0xE2E33000U &&
            W(i + 19U) == 0xE8BD8010U) {
            out.LdivmodPc = pc;
            if (out.UldivmodPc == 0U) {
                const uint32_t target = detail::DecodeArmBranchTarget(pc + 40U, W(i + 10U));
                if (target >= baseAddress &&
                    static_cast<size_t>(target - baseAddress) + 48U <= codeBytes.size()) {
                    const size_t tIdx = static_cast<size_t>(target - baseAddress) / 4U;
                    if (W(tIdx) == 0xE92D4070U && W(tIdx + 1U) == 0xE1A04003U &&
                        W(tIdx + 2U) == 0xE1A05002U && W(tIdx + 3U) == 0xE1A03001U &&
                        W(tIdx + 4U) == 0xE1A02000U && W(tIdx + 5U) == 0xE3540000U) {
                        out.UldivmodPc = target;
                    }
                }
            }
            continue;
        }

        // RVCT __aeabi_uldivmod (64-bit unsigned divmod).
        if (out.UldivmodPc == 0U && i + 12U <= nWords && w0 == 0xE92D4070U &&
            W(i + 1U) == 0xE1A04003U && W(i + 2U) == 0xE1A05002U &&
            W(i + 3U) == 0xE1A03001U && W(i + 4U) == 0xE1A02000U &&
            W(i + 5U) == 0xE3540000U && W(i + 6U) == 0x11A0C004U &&
            W(i + 7U) == 0x01A0C005U && W(i + 8U) == 0xE16FEF1CU &&
            W(i + 9U) == 0xE28E0001U && W(i + 10U) == 0xE1A0C01CU &&
            W(i + 11U) == 0x127EE03FU) {
            out.UldivmodPc = pc;
            continue;
        }

        // RVCT __aeabi_f2lz (softfp float in r0 -> signed int64 in r0:r1).
        if (out.F2lzPc == 0U && i + 12U <= nWords && w0 == 0xE1B02BC0U &&
            W(i + 1U) == 0xE1A03400U && W(i + 2U) == 0x13833102U &&
            W(i + 3U) == 0x4A000007U && W(i + 4U) == 0xE27220BEU &&
            W(i + 5U) == 0x9A000012U && W(i + 6U) == 0xE1A01233U &&
            W(i + 7U) == 0xE252C020U && W(i + 8U) == 0x21A00C33U &&
            W(i + 9U) == 0x3262C020U && W(i + 10U) == 0x31A00C13U &&
            W(i + 11U) == 0xE12FFF1EU) {
            out.F2lzPc = pc;
            continue;
        }

        // RVCT __aeabi_f2ulz (softfp float in r0 -> unsigned uint64 in r0:r1).
        if (out.F2ulzPc == 0U && i + 12U <= nWords && w0 == 0xE1B02BC0U &&
            W(i + 1U) == 0xE1A03400U && W(i + 2U) == 0x13833102U &&
            W(i + 3U) == 0x4A000007U && W(i + 4U) == 0xE27220BEU &&
            W(i + 5U) == 0x3A00000BU && W(i + 6U) == 0xE1A01233U &&
            W(i + 7U) == 0xE252C020U && W(i + 8U) == 0x21A00C33U &&
            W(i + 9U) == 0x3262C020U && W(i + 10U) == 0x31A00C13U &&
            W(i + 11U) == 0xE12FFF1EU) {
            out.F2ulzPc = pc;
            continue;
        }

        // RVCT strlen (supports both `bxeq lr` and `moveq pc, lr`).
        if (out.StrlenPc == 0U && w0 == 0xE2803001U &&
            W(i + 1U) == 0xEA000003U && W(i + 2U) == 0xE4D01001U &&
            W(i + 3U) == 0xE3510000U && W(i + 4U) == 0x00400003U &&
            (W(i + 5U) == 0x012FFF1EU || W(i + 5U) == 0x01A0F00EU) &&
            W(i + 6U) == 0xE3100003U &&
            (W(i + 7U) & 0xFFFFF000U) == 0x059F2000U &&
            W(i + 8U) == 0x1AFFFFF8U) {
            out.StrlenPc = pc;
            continue;
        }

        // RVCT word-accelerated strcmp.
        if (out.StrcmpPc == 0U && w0 == 0xE3100003U &&
            W(i + 1U) == 0x03110003U && W(i + 2U) == 0x1A00001EU &&
            W(i + 3U) == 0xE92D4000U && W(i + 4U) == 0xE59FE0A0U &&
            W(i + 5U) == 0xE4902004U && W(i + 6U) == 0xE4913004U &&
            W(i + 7U) == 0xE042C00EU) {
            out.StrcmpPc = pc;
            continue;
        }

        // RVCT rt_memcpy_v6 (word-aligning forward copy: cmp r2, #3; bls ...).
        if (out.MemcpyV6Pc == 0U && w0 == 0xE3520003U &&
            W(i + 1U) == 0x9A000017U && W(i + 2U) == 0xE210C003U &&
            W(i + 3U) == 0x0A000008U && W(i + 4U) == 0xE4D13001U &&
            W(i + 5U) == 0xE35C0002U && W(i + 6U) == 0xE082200CU &&
            W(i + 7U) == 0x94D1C001U) {
            out.MemcpyV6Pc = pc;
            continue;
        }

        // Common CTR SDK string equality helper (returns 1 if equal, 0 otherwise).
        if (out.StreqPc == 0U && i + 14U <= nWords && w0 == 0xE0D130D1U &&
            W(i + 1U) == 0xE0D020D1U && W(i + 2U) == 0xE1520003U &&
            W(i + 3U) == 0x1A000005U && W(i + 4U) == 0xE3520000U &&
            W(i + 5U) == 0x0A000005U && W(i + 6U) == 0xE0D020D1U &&
            W(i + 7U) == 0xE0D130D1U && W(i + 8U) == 0xE1520003U &&
            W(i + 9U) == 0x0AFFFFF9U && W(i + 10U) == 0xE3A00000U &&
            W(i + 11U) == 0xE12FFF1EU && W(i + 12U) == 0xE3A00001U &&
            W(i + 13U) == 0xE12FFF1EU) {
            out.StreqPc = pc;
            continue;
        }

        // Standard CTR SDK XorShift128 PRNG (sead::Random::getU32).
        if (out.SeadRandomU32Pc == 0U && i + 15U <= nWords &&
            w0 == 0xE52D4004U && W(i + 1U) == 0xE8901002U &&
            W(i + 2U) == 0xE590200CU && W(i + 3U) == 0xE5903008U &&
            W(i + 4U) == 0xE0211581U && W(i + 5U) == 0xE02249A2U &&
            W(i + 6U) == 0xE0211421U && W(i + 7U) == 0xE0211004U &&
            W(i + 8U) == 0xE580100CU && W(i + 9U) == 0xE5802008U &&
            W(i + 10U) == 0xE5803004U && W(i + 11U) == 0xE580C000U &&
            W(i + 12U) == 0xE49D4004U && W(i + 13U) == 0xE1A00001U &&
            W(i + 14U) == 0xE12FFF1EU) {
            out.SeadRandomU32Pc = pc;
            continue;
        }
    }

    // Pass 2: RVCT __aeabi_memset (splats r2 & 0xFF and tail-branches to _memset).
    if (out.MemsetPc == 0U && out.MemsetWordsPc != 0U) {
        for (size_t i = 0U; i + 4U <= nWords; ++i) {
            if (W(i) == 0xE20230FFU && W(i + 1U) == 0xE1832403U &&
                W(i + 2U) == 0xE1822802U &&
                (W(i + 3U) & 0xFF000000U) == 0xEA000000U) {
                const uint32_t pc = baseAddress + static_cast<uint32_t>(i * 4U);
                if (detail::DecodeArmBranchTarget(pc + 12U, W(i + 3U)) == out.MemsetWordsPc) {
                    out.MemsetPc = pc;
                    break;
                }
            }
        }
    }
}

[[nodiscard]] inline bool ExecuteCtrFastMemcpy(NativeA32Memory& memory,
                                               uint32_t dst,
                                               uint32_t src,
                                               uint32_t len,
                                               bool allowOverlap,
                                               uint32_t& outFaultAddress) noexcept {
    if (!memory.CopyGuestBytes(dst, src, len, allowOverlap, &outFaultAddress)) {
        return false;
    }
    detail::gCtrFastLibcCopyCalls.store(
        detail::gCtrFastLibcCopyCalls.load(std::memory_order_relaxed) + 1U,
        std::memory_order_relaxed);
    detail::gCtrFastLibcCopyBytes.store(
        detail::gCtrFastLibcCopyBytes.load(std::memory_order_relaxed) + len,
        std::memory_order_relaxed);
    return true;
}

[[nodiscard]] inline bool ExecuteCtrFastMemset(NativeA32Memory& memory,
                                               uint32_t dst,
                                               uint32_t len,
                                               uint8_t value,
                                               uint32_t& outFaultAddress) noexcept {
    if (!memory.FillGuestBytes(dst, len, value, &outFaultAddress)) {
        return false;
    }
    detail::gCtrFastLibcFillCalls.store(
        detail::gCtrFastLibcFillCalls.load(std::memory_order_relaxed) + 1U,
        std::memory_order_relaxed);
    detail::gCtrFastLibcFillBytes.store(
        detail::gCtrFastLibcFillBytes.load(std::memory_order_relaxed) + len,
        std::memory_order_relaxed);
    return true;
}

[[nodiscard]] inline bool ExecuteCtrFastStrlen(const NativeA32Memory& memory,
                                               uint32_t src,
                                               uint32_t& outLen,
                                               uint32_t& outFaultAddress) noexcept {
    if (!memory.StrlenGuest(src, &outLen, &outFaultAddress)) {
        return false;
    }
    detail::gCtrFastLibcStringCalls.store(
        detail::gCtrFastLibcStringCalls.load(std::memory_order_relaxed) + 1U,
        std::memory_order_relaxed);
    return true;
}

[[nodiscard]] inline bool ExecuteCtrFastStrcmp(const NativeA32Memory& memory,
                                               uint32_t a,
                                               uint32_t b,
                                               int32_t& outCmp,
                                               uint32_t& outFaultAddress) noexcept {
    if (!memory.StrcmpGuest(a, b, &outCmp, &outFaultAddress)) {
        return false;
    }
    detail::gCtrFastLibcStringCalls.store(
        detail::gCtrFastLibcStringCalls.load(std::memory_order_relaxed) + 1U,
        std::memory_order_relaxed);
    return true;
}

[[nodiscard]] inline bool ExecuteCtrFastStreq(const NativeA32Memory& memory,
                                              uint32_t a,
                                              uint32_t b,
                                              uint32_t& outEq,
                                              uint32_t& outFaultAddress) noexcept {
    if (!memory.StreqGuest(a, b, &outEq, &outFaultAddress)) {
        return false;
    }
    detail::gCtrFastLibcStringCalls.store(
        detail::gCtrFastLibcStringCalls.load(std::memory_order_relaxed) + 1U,
        std::memory_order_relaxed);
    return true;
}

[[nodiscard]] inline bool ExecuteCtrFastSeadRandomU32(NativeA32Memory& memory,
                                                      uint32_t statePtr,
                                                      uint32_t& outT,
                                                      uint32_t& outY,
                                                      uint32_t& outZ,
                                                      uint32_t& outW,
                                                      uint32_t& outFaultAddress) noexcept {
    uint32_t words[4]{};
    if (!memory.ReadWordsFast(statePtr, words, 4U)) {
        for (uint32_t i = 0U; i < 4U; ++i) {
            const uint32_t addr = statePtr + i * 4U;
            if (!memory.ReadFast<uint32_t>(addr, &words[i])) {
                outFaultAddress = addr;
                return false;
            }
        }
    }
    uint32_t t = words[0];
    const uint32_t y = words[1];
    const uint32_t z = words[2];
    const uint32_t w = words[3];
    t ^= t << 11U;
    t ^= t >> 8U;
    t ^= w ^ (w >> 19U);
    const uint32_t updated[4]{y, z, w, t};
    if (!memory.WriteWordsFast(statePtr, updated, 4U)) {
        for (uint32_t i = 0U; i < 4U; ++i) {
            const uint32_t addr = statePtr + i * 4U;
            if (!memory.WriteFast<uint32_t>(addr, updated[i])) {
                outFaultAddress = addr;
                return false;
            }
        }
    }
    outT = t;
    outY = y;
    outZ = z;
    outW = w;
    return true;
}

} // namespace Sm3dlNativeGame
