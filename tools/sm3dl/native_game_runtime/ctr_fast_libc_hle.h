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
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <span>

namespace Sm3dlNativeGame {

struct CtrFastPcList {
    static constexpr size_t kMax = 4U;
    std::array<uint32_t, kMax> Pcs{};
    uint8_t Count = 0U;

    constexpr void Add(uint32_t pc) noexcept {
        if (pc == 0U || Count >= kMax) {
            return;
        }
        for (uint8_t i = 0U; i < Count; ++i) {
            if (Pcs[i] == pc) {
                return;
            }
        }
        Pcs[Count++] = pc;
    }

    [[nodiscard]] constexpr bool Any() const noexcept { return Count > 0U; }
    [[nodiscard]] constexpr uint32_t First() const noexcept { return Count > 0U ? Pcs[0] : 0U; }
};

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
    // Standard CTR SDK OS/math/GX leaf routines (supporting multiple linked copies).
    CtrFastPcList GetPhysicalAddressPcs{}; // nn::os::GetPhysicalAddress(uptr) -> uptr
    CtrFastPcList Vec3AddPcs{};            // VEC3Add(out, a, b)
    CtrFastPcList Vec3SubPcs{};            // VEC3Sub(out, a, b)
    CtrFastPcList Vec3MulPcs{};            // VEC3Mul(out, a, b)
    CtrFastPcList Vec3DivPcs{};            // VEC3Div(out, a, b)
    CtrFastPcList Vec3ScalePcs{};          // VEC3Scale(out, a, s0)
    CtrFastPcList Vec3DivScalarPcs{};      // VEC3DivScalar(out, a, s0)
    CtrFastPcList Vec3MulAddPcs{};         // VEC3MulAdd(out, a, b, s0)
    CtrFastPcList Vec3CrossPcs{};          // VEC3Cross(out, a, b)
    CtrFastPcList Vec3NormalizePcs{};      // VEC3Normalize(v) -> s0=len
    CtrFastPcList Mtx34MultVecPcs{};       // MTX34MultVec(out, m, v)
    CtrFastPcList Mtx33MultVecPcs{};       // MTX33MultVec(out, m, v)
    CtrFastPcList Mtx34MultVecSrPcs{};     // MTX34MultVecSR(out, m, v)
    CtrFastPcList Mtx34MultPcs{};          // MTX34Mult(out, a, b)
    CtrFastPcList Mtx33MultPcs{};          // MTX33Mult(out, a, b)
    CtrFastPcList Mtx34CopyPcs{};          // MTX34Copy(dst, src)
    CtrFastPcList Mtx33CopyPcs{};          // MTX33Copy(dst, src)
    CtrFastPcList Mtx34FromMtx33Vec3Pcs{}; // MTX34FromMtx33AndVec3(out, m33, v3)
    CtrFastPcList Mtx44CopyPcs{};          // MTX44Copy(dst, src)
    CtrFastPcList SetMtx34Pcs{};           // PICA 3x4 uniform command writer (cmd, mtx, hdr)
    CtrFastPcList SetMtx44Pcs{};           // PICA 4x4 uniform command writer (cmd, mtx, hdr)
    CtrFastPcList GrMakePaddingCmdPcs{};   // CTR graphics command-buffer 16B alignment padding
    CtrFastPcList GrMakeJumpCmdPcs{};        // CTR graphics command-buffer jump packet writer
    CtrFastPcList GrJumpHelperPutPcs{};      // CTR graphics command-buffer jump helper Put
    CtrFastPcList GrUniformMakeLoadCmdPcs{}; // CTR graphics shader float-uniform burst writer
    uint32_t ListNodeInsertFrontPc = 0U;     // Intrusive doubly-linked list insertFront(this, node)
    uint32_t ListNodeErasePc = 0U;           // Intrusive doubly-linked list erase(this)
    uint32_t PtrArraySetBufferPc = 0U;       // Pointer array setBuffer(this, max, buf)
    uint32_t AtanIdxCorePc = 0U;             // CTR math atan table lookup (s0 -> r0)
    uint32_t AtanIdxTableAddr = 0U;          // Guest .rodata table address for AtanIdxCorePc
    uint32_t SinCosIdxPc = 0U;               // CTR math SinCosIdx(outSin, outCos, angle)
    uint32_t SinCosTableAddr = 0U;           // Guest .rodata table address for SinCosIdxPc
    uint32_t CritSecEnterPc = 0U;            // CTR OS CriticalSection::Enter(cs)
    uint32_t CritSecEnterOffset16Pc = 0U;    // Wrapper adding +0x10 then falling into Enter
    uint32_t CritSecEnterLockTargetPc = 0U;  // SimpleLock::Lock called on Enter contention
    uint32_t CritSecLeavePc = 0U;            // CTR OS CriticalSection::Leave(cs)
    uint32_t CritSecLeaveUnlockTargetPc = 0U; // SimpleLock::Unlock tail-called on Leave contention
    // Standard RVCT/ARMCC Thumb C++ runtime helpers (even base addresses; bit 0 set on entry).
    uint32_t CxaGuardAcquirePc = 0U;            // __cxa_guard_acquire(uint32_t* guard)
    uint32_t AeabiVecCtorNoCookieNoDtorPc = 0U; // __aeabi_vec_ctor_nocookie_nodtor
    uint32_t AeabiVecDtorPc = 0U;               // __aeabi_vec_dtor
    uint32_t ThumbMemcmpPc = 0U;                // Thumb memcmp(a, b, n)
    uint32_t ThumbWcslenPc = 0U;                // Thumb wcslen(s) (UTF-16)
    uint32_t ThumbWcsncmpPc = 0U;               // Thumb wcsncmp(a, b, n) (UTF-16)
    uint32_t ThumbPtrNullOrZeroPc = 0U;         // Thumb null-or-zero pointer guard
    uint32_t ThumbVsnprintfPc = 0U;             // Thumb vsnprintf(dst, n, fmt, ap)
    uint32_t ThumbVswprintfPc = 0U;             // Thumb vswprintf(dst, n, fmt, ap)
    uint32_t ThumbMbrlenPc = 0U;                // Thumb mbrlen(s, n, ps)
    uint32_t ThumbMbrtowcPc = 0U;               // Thumb mbrtowc(pwc, s, n, ps)
    uint32_t ThumbLcCtypePtrAddr = 0U;          // Guest pointer slot to active RVCT _lc_ctype table
    // NintendoWare / CTR linear string-table search routines (hash-cached in native C++).
    uint32_t NwEflkFindPc = 0U;                 // Effect linker ('eflk') table lookup(mgr, name)
    uint32_t NwSlnkFindPc = 0U;                 // Sound linker ('SLNK') table lookup(mgr, name)
    uint32_t NwStrPairFindNeg1Pc = 0U;          // Stride-8 (name, val) pair lookup returning -1 on miss
    uint32_t NwStrPairFindU16MaxPc = 0U;        // Stride-8 (name, val) pair lookup returning 0xFFFF on miss
    uint32_t ResTableFindPc = 0U;               // Stride-60 resource entry lookup(container, name, slot)
    uint32_t SeadSlotArrayFindPc = 0U;          // 7-slot sead::PtrArray SafeString lookup(mgr, key, slot)
    uint32_t SeadSlotArrayDefaultSlotOff = 0U;  // Guest offset of int8 default slot index inside mgr
    uint32_t NwBchRelocatePc = 0U;              // NintendoWare BCH section relocation loop
    uint32_t NwBchVramFlagAddr = 0U;            // Guest address of alt-VRAM mode flag byte for BCH reloc
    uint32_t KclCollisionInitPc = 0U;           // Nintendo KCL collision header + triangle AABB builder
    uint32_t KclCollisionInitNewPc = 0U;        // Guest operator new[] target called by KclCollisionInitPc
    uint32_t KclCollisionInitGlobAddr = 0U;     // Guest global float[2] min-radius tracker updated at epilogue

    [[nodiscard]] bool Any() const noexcept {
        return MemcpyPc != 0U || MemcpyV6Pc != 0U || Memcpy4Pc != 0U || MemmovePc != 0U ||
               MemclrPc != 0U || Memclr4Pc != 0U || MemsetPc != 0U ||
               MemsetWordsPc != 0U || IdivmodPc != 0U || UidivmodPc != 0U ||
               LdivmodPc != 0U || UldivmodPc != 0U || F2lzPc != 0U || F2ulzPc != 0U ||
               StrlenPc != 0U || StrcmpPc != 0U || StreqPc != 0U ||
               SeadRandomU32Pc != 0U || GetPhysicalAddressPcs.Any() ||
               Vec3AddPcs.Any() || Vec3SubPcs.Any() || Vec3MulPcs.Any() || Vec3DivPcs.Any() ||
               Vec3ScalePcs.Any() || Vec3DivScalarPcs.Any() || Vec3MulAddPcs.Any() ||
               Vec3CrossPcs.Any() || Vec3NormalizePcs.Any() ||
               Mtx34MultVecPcs.Any() || Mtx33MultVecPcs.Any() || Mtx34MultVecSrPcs.Any() ||
               Mtx34MultPcs.Any() || Mtx33MultPcs.Any() || Mtx34CopyPcs.Any() ||
               Mtx33CopyPcs.Any() || Mtx34FromMtx33Vec3Pcs.Any() || Mtx44CopyPcs.Any() ||
               SetMtx34Pcs.Any() || SetMtx44Pcs.Any() ||
               GrMakePaddingCmdPcs.Any() || GrMakeJumpCmdPcs.Any() ||
               GrJumpHelperPutPcs.Any() || GrUniformMakeLoadCmdPcs.Any() ||
               ListNodeInsertFrontPc != 0U || ListNodeErasePc != 0U ||
               PtrArraySetBufferPc != 0U || AtanIdxCorePc != 0U || SinCosIdxPc != 0U ||
               CritSecEnterPc != 0U || CritSecEnterOffset16Pc != 0U || CritSecLeavePc != 0U ||
               CxaGuardAcquirePc != 0U || AeabiVecCtorNoCookieNoDtorPc != 0U ||
               AeabiVecDtorPc != 0U || ThumbMemcmpPc != 0U || ThumbWcslenPc != 0U ||
               ThumbWcsncmpPc != 0U || ThumbPtrNullOrZeroPc != 0U ||
               ThumbVsnprintfPc != 0U || ThumbVswprintfPc != 0U ||
               ThumbMbrlenPc != 0U || ThumbMbrtowcPc != 0U ||
               NwEflkFindPc != 0U || NwSlnkFindPc != 0U ||
               NwStrPairFindNeg1Pc != 0U || NwStrPairFindU16MaxPc != 0U ||
               ResTableFindPc != 0U || SeadSlotArrayFindPc != 0U ||
               NwBchRelocatePc != 0U || KclCollisionInitPc != 0U;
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
        n += GetPhysicalAddressPcs.Count;
        n += Vec3AddPcs.Count;
        n += Vec3SubPcs.Count;
        n += Vec3MulPcs.Count;
        n += Vec3DivPcs.Count;
        n += Vec3ScalePcs.Count;
        n += Vec3DivScalarPcs.Count;
        n += Vec3MulAddPcs.Count;
        n += Vec3CrossPcs.Count;
        n += Vec3NormalizePcs.Count;
        n += Mtx34MultVecPcs.Count;
        n += Mtx33MultVecPcs.Count;
        n += Mtx34MultVecSrPcs.Count;
        n += Mtx34MultPcs.Count;
        n += Mtx33MultPcs.Count;
        n += Mtx34CopyPcs.Count;
        n += Mtx33CopyPcs.Count;
        n += Mtx34FromMtx33Vec3Pcs.Count;
        n += Mtx44CopyPcs.Count;
        n += SetMtx34Pcs.Count;
        n += SetMtx44Pcs.Count;
        n += GrMakePaddingCmdPcs.Count;
        n += GrMakeJumpCmdPcs.Count;
        n += GrJumpHelperPutPcs.Count;
        n += GrUniformMakeLoadCmdPcs.Count;
        n += (ListNodeInsertFrontPc != 0U) ? 1U : 0U;
        n += (ListNodeErasePc != 0U) ? 1U : 0U;
        n += (PtrArraySetBufferPc != 0U) ? 1U : 0U;
        n += (AtanIdxCorePc != 0U) ? 1U : 0U;
        n += (SinCosIdxPc != 0U) ? 1U : 0U;
        n += (CritSecEnterPc != 0U) ? 1U : 0U;
        n += (CritSecEnterOffset16Pc != 0U) ? 1U : 0U;
        n += (CritSecLeavePc != 0U) ? 1U : 0U;
        n += (CxaGuardAcquirePc != 0U) ? 1U : 0U;
        n += (AeabiVecCtorNoCookieNoDtorPc != 0U) ? 1U : 0U;
        n += (AeabiVecDtorPc != 0U) ? 1U : 0U;
        n += (ThumbMemcmpPc != 0U) ? 1U : 0U;
        n += (ThumbWcslenPc != 0U) ? 1U : 0U;
        n += (ThumbWcsncmpPc != 0U) ? 1U : 0U;
        n += (ThumbPtrNullOrZeroPc != 0U) ? 1U : 0U;
        n += (ThumbVsnprintfPc != 0U) ? 1U : 0U;
        n += (ThumbVswprintfPc != 0U) ? 1U : 0U;
        n += (ThumbMbrlenPc != 0U) ? 1U : 0U;
        n += (ThumbMbrtowcPc != 0U) ? 1U : 0U;
        n += (NwEflkFindPc != 0U) ? 1U : 0U;
        n += (NwSlnkFindPc != 0U) ? 1U : 0U;
        n += (NwStrPairFindNeg1Pc != 0U) ? 1U : 0U;
        n += (NwStrPairFindU16MaxPc != 0U) ? 1U : 0U;
        n += (ResTableFindPc != 0U) ? 1U : 0U;
        n += (SeadSlotArrayFindPc != 0U) ? 1U : 0U;
        n += (NwBchRelocatePc != 0U) ? 1U : 0U;
        n += (KclCollisionInitPc != 0U) ? 1U : 0U;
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

inline uint32_t DecodeThumbBlTarget(uint32_t pc, uint16_t h1, uint16_t h2, bool& outIsBlx) noexcept {
    int32_t offHi = static_cast<int32_t>(h1 & 0x07FFU);
    if ((offHi & 0x0400) != 0) {
        offHi -= 0x0800;
    }
    const uint32_t offLo = static_cast<uint32_t>(h2 & 0x07FFU);
    outIsBlx = (h2 & 0xF800U) == 0xE800U;
    uint32_t target = pc + 4U + static_cast<uint32_t>(offHi << 12) + (offLo << 1);
    if (outIsBlx) {
        target &= ~3U;
    }
    return target;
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

        // Standard CTR SDK OS GetPhysicalAddress (14-word body, optional leading nop).
        if (i + 14U <= nWords && w0 == 0xE280133BU &&
            W(i + 1U) == 0xE3510302U && W(i + 2U) == 0xE3A01000U &&
            W(i + 3U) == 0x32801303U && W(i + 4U) == 0x3A000006U &&
            W(i + 5U) == 0xE28024E1U && W(i + 6U) == 0xE3520606U &&
            W(i + 7U) == 0x3A000002U && W(i + 8U) == 0xE280220FU &&
            W(i + 9U) == 0xE25226F6U && W(i + 10U) == 0x1A000000U &&
            W(i + 11U) == 0xE28014F9U && W(i + 12U) == 0xE1A00001U &&
            W(i + 13U) == 0xE12FFF1EU) {
            const uint32_t entryPc = (i > 0U && W(i - 1U) == 0xE1A00000U) ? (pc - 4U) : pc;
            out.GetPhysicalAddressPcs.Add(entryPc);
            continue;
        }

        // Standard CTR SDK ARMv6 VEC3Add / Sub / Mul / Div (7 words).
        if (w0 == 0xEC910A03U && W(i + 1U) == 0xECD21A03U &&
            W(i + 5U) == 0xEC803A03U && W(i + 6U) == 0xE12FFF1EU) {
            const uint32_t w2 = W(i + 2U);
            const uint32_t w3 = W(i + 3U);
            const uint32_t w4 = W(i + 4U);
            if (w2 == 0xEE303A21U && w3 == 0xEE703A82U && w4 == 0xEE314A22U) {
                out.Vec3AddPcs.Add(pc);
                continue;
            }
            if (w2 == 0xEE303A61U && w3 == 0xEE703AC2U && w4 == 0xEE314A62U) {
                out.Vec3SubPcs.Add(pc);
                continue;
            }
            if (w2 == 0xEE203A21U && w3 == 0xEE603A82U && w4 == 0xEE214A22U) {
                out.Vec3MulPcs.Add(pc);
                continue;
            }
            if (w2 == 0xEE803A21U && w3 == 0xEEC03A82U && w4 == 0xEE814A22U) {
                out.Vec3DivPcs.Add(pc);
                continue;
            }
        }

        // Standard CTR SDK ARMv6 MTX34MultVec (15 words) & MTX34MultVecSR (15 words).
        if (w0 == 0xEC910A0CU && i + 15U <= nWords && W(i + 14U) == 0xE12FFF1EU) {
            if (W(i + 1U) == 0xEC926A03U && W(i + 2U) == 0xEE401A06U &&
                W(i + 3U) == 0xEE423A06U && W(i + 4U) == 0xEE445A06U &&
                W(i + 5U) == 0xEE401AA6U && W(i + 6U) == 0xEE423AA6U &&
                W(i + 7U) == 0xEE445AA6U && W(i + 8U) == 0xEE411A07U &&
                W(i + 9U) == 0xEE433A07U && W(i + 10U) == 0xEE455A07U &&
                W(i + 11U) == 0xEDC01A00U && W(i + 12U) == 0xEDC03A01U &&
                W(i + 13U) == 0xEDC05A02U) {
                out.Mtx34MultVecPcs.Add(pc);
                continue;
            }
            if (W(i + 1U) == 0xEDD21A00U && W(i + 2U) == 0xEDD23A01U &&
                W(i + 3U) == 0xEDD25A02U && W(i + 4U) == 0xEE206A21U &&
                W(i + 5U) == 0xEE626A21U && W(i + 6U) == 0xEE247A21U &&
                W(i + 7U) == 0xEE006AA3U && W(i + 8U) == 0xEE426AA3U &&
                W(i + 9U) == 0xEE047AA3U && W(i + 10U) == 0xEE016A25U &&
                W(i + 11U) == 0xEE436A25U && W(i + 12U) == 0xEE057A25U &&
                W(i + 13U) == 0xEC806A03U) {
                out.Mtx34MultVecSrPcs.Add(pc);
                continue;
            }
        }

        // Standard CTR SDK ARMv6 MTX33MultVec (13 words).
        if (w0 == 0xEC910A09U && i + 13U <= nWords &&
            W(i + 1U) == 0xECD24A03U && W(i + 2U) == 0xEE206A24U &&
            W(i + 3U) == 0xEE616AA4U && W(i + 4U) == 0xEE237A24U &&
            W(i + 5U) == 0xEE006A85U && W(i + 6U) == 0xEE426A05U &&
            W(i + 7U) == 0xEE037A85U && W(i + 8U) == 0xEE016A25U &&
            W(i + 9U) == 0xEE426AA5U && W(i + 10U) == 0xEE047A25U &&
            W(i + 11U) == 0xEC806A03U && W(i + 12U) == 0xE12FFF1EU) {
            out.Mtx33MultVecPcs.Add(pc);
            continue;
        }

        // Standard CTR SDK ARMv6 MTX34Mult (57 words, full exact match).
        if (w0 == 0xED2D8B06U && i + 57U <= nWords &&
            W(i + 1U) == 0xEDD11A03U && W(i + 2U) == 0xEDD13A07U &&
            W(i + 3U) == 0xEDD15A0BU && W(i + 4U) == 0xECB26A04U &&
            W(i + 56U) == 0xE12FFF1EU) {
            static constexpr std::array<uint32_t, 57U> kMtx34MultSig = {
                0xED2D8B06U, 0xEDD11A03U, 0xEDD13A07U, 0xEDD15A0BU,
                0xECB26A04U, 0xED91AA00U, 0xEDD1AA04U, 0xEE260A0AU,
                0xEE660A8AU, 0xEE271A0AU, 0xEE471A8AU, 0xED91AA08U,
                0xEE262A2AU, 0xEE662AAAU, 0xEE273A2AU, 0xEE473AAAU,
                0xECB28A04U, 0xEDD1AA01U, 0xEE264A0AU, 0xEE664A8AU,
                0xEE275A0AU, 0xEE475A8AU, 0xEC926A04U, 0xED91AA05U,
                0xEE080A2AU, 0xEE480AAAU, 0xEE091A2AU, 0xEE491AAAU,
                0xEDD1AA09U, 0xEE082A0AU, 0xEE482A8AU, 0xEE093A0AU,
                0xEE493A8AU, 0xED91AA02U, 0xEE084A2AU, 0xEE484AAAU,
                0xEE095A2AU, 0xEE495AAAU, 0xEDD1AA06U, 0xEE060A0AU,
                0xEE460A8AU, 0xEE071A0AU, 0xEE471A8AU, 0xED91AA0AU,
                0xEE062A2AU, 0xEE462AAAU, 0xEE073A2AU, 0xEE473AAAU,
                0xEE064A0AU, 0xEE464A8AU, 0xEE075A0AU, 0xEE475A8AU,
                0xECBD8B06U, 0xE1A01000U, 0xECA10A04U, 0xEC812A08U,
                0xE12FFF1EU,
            };
            bool matched = true;
            for (size_t k = 5U; k < kMtx34MultSig.size(); ++k) {
                if (W(i + k) != kMtx34MultSig[k]) {
                    matched = false;
                    break;
                }
            }
            if (matched) {
                out.Mtx34MultPcs.Add(pc);
                continue;
            }
        }

        // Standard CTR SDK ARMv6 VEC3Scale(out, a, s0) (6 words).
        if (w0 == 0xECD10A03U && i + 6U <= nWords &&
            W(i + 1U) == 0xEE202A80U && W(i + 2U) == 0xEE612A00U &&
            W(i + 3U) == 0xEE213A80U && W(i + 4U) == 0xEC802A03U &&
            W(i + 5U) == 0xE12FFF1EU) {
            out.Vec3ScalePcs.Add(pc);
            continue;
        }

        // Standard CTR SDK ARMv6 VEC3DivScalar(out, a, s0) (8 words + 1.0f literal).
        if (w0 == 0xEDDF0A06U && i + 9U <= nWords &&
            W(i + 1U) == 0xEE801A80U && W(i + 2U) == 0xECD11A03U &&
            W(i + 3U) == 0xEE213A81U && W(i + 4U) == 0xEE623A01U &&
            W(i + 5U) == 0xEE224A81U && W(i + 6U) == 0xEC803A03U &&
            W(i + 7U) == 0xE12FFF1EU && W(i + 8U) == 0x3F800000U) {
            out.Vec3DivScalarPcs.Add(pc);
            continue;
        }

        // Standard CTR SDK ARMv6 VEC3MulAdd(out, a, b, s0) (7 words).
        if (w0 == 0xECD10A03U && i + 7U <= nWords &&
            W(i + 1U) == 0xEC922A03U && W(i + 2U) == 0xEE002A80U &&
            W(i + 3U) == 0xEE412A00U && W(i + 4U) == 0xEE013A80U &&
            W(i + 5U) == 0xEC802A03U && W(i + 6U) == 0xE12FFF1EU) {
            out.Vec3MulAddPcs.Add(pc);
            continue;
        }

        // Standard CTR SDK ARMv6 VEC3Cross(out, a, b) (10 words).
        if (w0 == 0xEC910A03U && i + 10U <= nWords &&
            W(i + 1U) == 0xECD21A03U && W(i + 2U) == 0xEE203AA2U &&
            W(i + 3U) == 0xEE613A21U && W(i + 4U) == 0xEE204A02U &&
            W(i + 5U) == 0xEE013A42U && W(i + 6U) == 0xEE403A62U &&
            W(i + 7U) == 0xEE004AE1U && W(i + 8U) == 0xEC803A03U &&
            W(i + 9U) == 0xE12FFF1EU) {
            out.Vec3CrossPcs.Add(pc);
            continue;
        }

        // Standard CTR SDK ARMv6 VEC3Normalize(v) -> s0=len (16 words + 1.0f/0.0f literals).
        if (w0 == 0xEC901A03U && i + 18U <= nWords &&
            W(i + 1U) == 0xEE613A01U && W(i + 2U) == 0xEE413AA1U &&
            W(i + 3U) == 0xEE423A02U && W(i + 4U) == 0xEEB10AE3U &&
            W(i + 5U) == 0xEDDF0A0AU && W(i + 6U) == 0xEEB40AE0U &&
            W(i + 7U) == 0xEEF1FA10U && W(i + 8U) == 0xD12FFF1EU &&
            W(i + 9U) == 0xEDDF3A05U && W(i + 10U) == 0xEE833A80U &&
            W(i + 11U) == 0xEE214A03U && W(i + 12U) == 0xEE614A83U &&
            W(i + 13U) == 0xEE225A03U && W(i + 14U) == 0xEC804A03U &&
            W(i + 15U) == 0xE12FFF1EU && W(i + 16U) == 0x3F800000U &&
            W(i + 17U) == 0x00000000U) {
            out.Vec3NormalizePcs.Add(pc);
            continue;
        }

        // Standard CTR SDK ARMv6 MTX34Copy Variant A (3 words: vldmia/vstmia 12 floats).
        if (w0 == 0xEC910A0CU && i + 3U <= nWords &&
            W(i + 1U) == 0xEC800A0CU && W(i + 2U) == 0xE12FFF1EU) {
            out.Mtx34CopyPcs.Add(pc);
            continue;
        }

        // Standard CTR SDK ARMv6 MTX34Copy Variant B (8 words: self-copy guard + 2x6 floats).
        if (w0 == 0xE1510000U && i + 8U <= nWords &&
            W(i + 1U) == 0x012FFF1EU && W(i + 2U) == 0xECB10A06U &&
            W(i + 3U) == 0xE1A02000U && W(i + 4U) == 0xEC913A06U &&
            W(i + 5U) == 0xECA20A06U && W(i + 6U) == 0xEC823A06U &&
            W(i + 7U) == 0xE12FFF1EU) {
            out.Mtx34CopyPcs.Add(pc);
            continue;
        }

        // Standard CTR SDK ARMv6 MTX44Copy (5 words, with self-copy guard).
        if (w0 == 0xE1510000U && W(i + 1U) == 0x012FFF1EU &&
            W(i + 2U) == 0xEC910A10U && W(i + 3U) == 0xEC800A10U &&
            W(i + 4U) == 0xE12FFF1EU) {
            out.Mtx44CopyPcs.Add(pc);
            continue;
        }

        // Standard CTR SDK ARMv6 MTX44Copy Variant B (4 words: 12+4 floats).
        if (w0 == 0xECB10A0CU && i + 4U <= nWords &&
            W(i + 1U) == 0xEC916A04U && W(i + 2U) == 0xECA00A10U &&
            W(i + 3U) == 0xE12FFF1EU) {
            out.Mtx44CopyPcs.Add(pc);
            continue;
        }

        // Standard CTR SDK ARMv6 MTX33Copy (3 words: vldmia/vstmia 9 floats).
        if (w0 == 0xEC910A09U && i + 3U <= nWords &&
            W(i + 1U) == 0xEC800A09U && W(i + 2U) == 0xE12FFF1EU) {
            out.Mtx33CopyPcs.Add(pc);
            continue;
        }

        // Standard CTR SDK ARMv6 MTX34FromMtx33AndVec3 (8 words: 3x3 + vec3 -> 3x4).
        if (w0 == 0xECB10A03U && i + 8U <= nWords &&
            W(i + 1U) == 0xECB12A03U && W(i + 2U) == 0xECB14A03U &&
            W(i + 3U) == 0xEDD21A00U && W(i + 4U) == 0xEDD23A01U &&
            W(i + 5U) == 0xEDD25A02U && W(i + 6U) == 0xEC800A0CU &&
            W(i + 7U) == 0xE12FFF1EU) {
            out.Mtx34FromMtx33Vec3Pcs.Add(pc);
            continue;
        }

        // Standard CTR SDK ARMv6 MTX33Mult(out, a, b) (42 words, non-fused).
        if (w0 == 0xED2D8B02U && i + 42U <= nWords &&
            W(i + 1U) == 0xECB25A06U && W(i + 2U) == 0xED918A00U &&
            W(i + 3U) == 0xEDD18A03U && W(i + 4U) == 0xEE250A08U &&
            W(i + 40U) == 0xEC800A09U && W(i + 41U) == 0xE12FFF1EU) {
            static constexpr std::array<uint32_t, 42> kMtx33MultSig{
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
                0xEC800A09U, 0xE12FFF1EU,
            };
            bool matched = true;
            for (size_t k = 5U; k < 40U; ++k) {
                if (W(i + k) != kMtx33MultSig[k]) {
                    matched = false;
                    break;
                }
            }
            if (matched) {
                out.Mtx33MultPcs.Add(pc);
                continue;
            }
        }

        // Standard intrusive doubly-linked list insertFront(this, node) (7 words).
        if (out.ListNodeInsertFrontPc == 0U && w0 == 0xE5902000U && i + 7U <= nWords &&
            W(i + 1U) == 0xE5801000U && W(i + 2U) == 0xE5810004U &&
            W(i + 3U) == 0xE3520000U && W(i + 4U) == 0xE5812000U &&
            W(i + 5U) == 0x15821004U && W(i + 6U) == 0xE12FFF1EU) {
            out.ListNodeInsertFrontPc = pc;
            continue;
        }

        // Standard intrusive doubly-linked list erase(this) (12 words).
        if (out.ListNodeErasePc == 0U && w0 == 0xE5901000U && i + 12U <= nWords &&
            W(i + 1U) == 0xE3510000U && W(i + 2U) == 0x15902004U &&
            W(i + 3U) == 0x15812004U && W(i + 4U) == 0xE5901004U &&
            W(i + 5U) == 0xE3510000U && W(i + 6U) == 0x15902000U &&
            W(i + 7U) == 0x15812000U && W(i + 8U) == 0xE3A01000U &&
            W(i + 9U) == 0xE5801004U && W(i + 10U) == 0xE5801000U &&
            W(i + 11U) == 0xE12FFF1EU) {
            out.ListNodeErasePc = pc;
            continue;
        }

        // Standard pointer-array setBuffer(this, max, buf) (8 words).
        if (out.PtrArraySetBufferPc == 0U && w0 == 0xE3510000U && i + 8U <= nWords &&
            W(i + 1U) == 0xDA000004U && W(i + 2U) == 0xE3520000U &&
            W(i + 3U) == 0x0A000002U && W(i + 4U) == 0xE3A03000U &&
            W(i + 5U) == 0xE4803004U && W(i + 6U) == 0xE8800006U &&
            W(i + 7U) == 0xE12FFF1EU) {
            out.PtrArraySetBufferPc = pc;
            continue;
        }

        // Standard CTR math atan table lookup (16 words + 128.0f & table-ptr literals).
        if (out.AtanIdxCorePc == 0U && w0 == 0xEDDF0A0EU && i + 18U <= nWords &&
            W(i + 1U) == 0xE59F1038U && W(i + 2U) == 0xEE600A20U &&
            W(i + 3U) == 0xEEBD0AE0U && W(i + 4U) == 0xEE100A10U &&
            W(i + 5U) == 0xEE000A10U && W(i + 6U) == 0xE0811180U &&
            W(i + 7U) == 0xED911A01U && W(i + 8U) == 0xE5911000U &&
            W(i + 9U) == 0xEEB80AC0U && W(i + 10U) == 0xEE300AC0U &&
            W(i + 11U) == 0xEE210A00U && W(i + 12U) == 0xEEBC0AC0U &&
            W(i + 13U) == 0xEE100A10U && W(i + 14U) == 0xE0800001U &&
            W(i + 15U) == 0xE12FFF1EU && W(i + 16U) == 0x43000000U &&
            W(i + 17U) != 0U) {
            out.AtanIdxCorePc = pc;
            out.AtanIdxTableAddr = W(i + 17U);
            continue;
        }

        // Standard CTR math SinCosIdx(outSin, outCos, angle) (14 words + 2^-24 & table-ptr literals).
        if (out.SinCosIdxPc == 0U && w0 == 0xE3C234FFU && i + 16U <= nWords &&
            W(i + 1U) == 0xEE023A10U && W(i + 2U) == 0xE1A03C22U &&
            W(i + 3U) == 0xE59F2028U && W(i + 4U) == 0xEEB82A42U &&
            W(i + 5U) == 0xE0822203U && W(i + 6U) == 0xEDDF2A06U &&
            W(i + 7U) == 0xEE223A22U && W(i + 8U) == 0xEC920A04U &&
            W(i + 9U) == 0xEE000A83U && W(i + 10U) == 0xEE011A83U &&
            W(i + 11U) == 0xED800A00U && W(i + 12U) == 0xED811A00U &&
            W(i + 13U) == 0xE12FFF1EU && W(i + 14U) == 0x33800000U &&
            W(i + 15U) != 0U) {
            out.SinCosIdxPc = pc;
            out.SinCosTableAddr = W(i + 15U);
            continue;
        }

        // Standard CTR SDK PICA 3x4 uniform command writer (15 words).
        if (w0 == 0xECB10A0CU && i + 15U <= nWords &&
            W(i + 1U) == 0xE5802004U && W(i + 2U) == 0xED800A04U &&
            W(i + 3U) == 0xEDC00A03U && W(i + 4U) == 0xED801A02U &&
            W(i + 5U) == 0xEDC01A00U && W(i + 6U) == 0xED802A08U &&
            W(i + 7U) == 0xEDC02A07U && W(i + 8U) == 0xED803A06U &&
            W(i + 9U) == 0xEDC03A05U && W(i + 10U) == 0xED804A0CU &&
            W(i + 11U) == 0xEDC04A0BU && W(i + 12U) == 0xED805A0AU &&
            W(i + 13U) == 0xEDC05A09U && W(i + 14U) == 0xE12FFF1EU) {
            out.SetMtx34Pcs.Add(pc);
            continue;
        }

        // Standard CTR SDK PICA 4x4 uniform command writer (19 words).
        if (w0 == 0xECB10A10U && i + 19U <= nWords &&
            W(i + 1U) == 0xE5802004U && W(i + 2U) == 0xED800A04U &&
            W(i + 3U) == 0xEDC00A03U && W(i + 4U) == 0xED801A02U &&
            W(i + 5U) == 0xEDC01A00U && W(i + 6U) == 0xED802A08U &&
            W(i + 7U) == 0xEDC02A07U && W(i + 8U) == 0xED803A06U &&
            W(i + 9U) == 0xEDC03A05U && W(i + 10U) == 0xED804A0CU &&
            W(i + 11U) == 0xEDC04A0BU && W(i + 12U) == 0xED805A0AU &&
            W(i + 13U) == 0xEDC05A09U && W(i + 14U) == 0xED806A10U &&
            W(i + 15U) == 0xEDC06A0FU && W(i + 16U) == 0xED807A0EU &&
            W(i + 17U) == 0xEDC07A0DU && W(i + 18U) == 0xE12FFF1EU) {
            out.SetMtx44Pcs.Add(pc);
            continue;
        }

        // Standard CTR SDK command-buffer 16-byte padding writer (19 words).
        if (w0 == 0xE311000FU && i + 19U <= nWords &&
            W(i + 1U) == 0x0A00000FU && W(i + 2U) == 0xE1A01E01U &&
            W(i + 3U) == 0xE1A01F21U && W(i + 4U) == 0xE261C004U &&
            W(i + 5U) == 0xE35C0000U && W(i + 6U) == 0xDA00000AU &&
            W(i + 7U) == 0xE2401004U && W(i + 8U) == 0xE31C0001U &&
            W(i + 9U) == 0xE3A03000U && W(i + 10U) == 0x15A13004U &&
            W(i + 11U) == 0xE1B020CCU && W(i + 12U) == 0x0A000003U &&
            W(i + 13U) == 0xE5813004U && W(i + 14U) == 0xE2522001U &&
            W(i + 15U) == 0xE5A13008U && W(i + 16U) == 0x1AFFFFFBU &&
            W(i + 17U) == 0xE080010CU && W(i + 18U) == 0xE12FFF1EU) {
            out.GrMakePaddingCmdPcs.Add(pc);
            continue;
        }

        // CTR OS CriticalSection::Enter (14-word body calling signed SimpleLock::Lock).
        if (out.CritSecEnterPc == 0U && w0 == 0xE92D4010U && i + 14U <= nWords &&
            W(i + 1U) == 0xE1A04000U && W(i + 2U) == 0xEE1D0F70U &&
            W(i + 3U) == 0xE5941004U && W(i + 4U) == 0xE1500001U &&
            W(i + 5U) == 0x0A000003U && W(i + 6U) == 0xE1A00004U &&
            (W(i + 7U) & 0xFF000000U) == 0xEB000000U &&
            W(i + 8U) == 0xEE1D0F70U && W(i + 9U) == 0xE5840004U &&
            W(i + 10U) == 0xE5940008U && W(i + 11U) == 0xE2800001U &&
            W(i + 12U) == 0xE5840008U && W(i + 13U) == 0xE8BD8010U) {
            const uint32_t lockPc = detail::DecodeArmBranchTarget(pc + 28U, W(i + 7U));
            if (lockPc >= baseAddress && ((lockPc - baseAddress) & 3U) == 0U) {
                const size_t ti = (lockPc - baseAddress) / 4U;
                const bool matchLockA = ti + 6U <= nWords &&
                    W(ti) == 0xE1902F9FU && W(ti + 1U) == 0xE3520000U &&
                    W(ti + 2U) == 0xDA000004U && W(ti + 3U) == 0xE2622000U &&
                    W(ti + 4U) == 0xE1801F92U && W(ti + 5U) == 0xE3510000U;
                const bool matchLockB = ti + 6U <= nWords &&
                    W(ti) == 0xE1A02000U && W(ti + 1U) == 0xE1901F9FU &&
                    W(ti + 2U) == 0xE3510000U && W(ti + 3U) == 0xDA000004U &&
                    W(ti + 4U) == 0xE2611000U && W(ti + 5U) == 0xE1803F91U;
                if (matchLockA || matchLockB) {
                    out.CritSecEnterPc = pc;
                    out.CritSecEnterLockTargetPc = lockPc;
                    if (i >= 2U && W(i - 2U) == 0xE2800010U && W(i - 1U) == 0xE1A00000U) {
                        out.CritSecEnterOffset16Pc = pc - 8U;
                    } else if (i >= 1U && W(i - 1U) == 0xE2800010U) {
                        out.CritSecEnterOffset16Pc = pc - 4U;
                    }
                    continue;
                }
            }
        }

        // CTR OS CriticalSection::Leave (8-word body tail-calling signed SimpleLock::Unlock).
        if (out.CritSecLeavePc == 0U && w0 == 0xE5901008U && i + 8U <= nWords &&
            W(i + 1U) == 0xE2511001U && W(i + 2U) == 0xE5801008U &&
            W(i + 3U) == 0x1A000002U && W(i + 4U) == 0xE3A01000U &&
            W(i + 5U) == 0xE5801004U &&
            (W(i + 6U) & 0xFF000000U) == 0xEA000000U &&
            W(i + 7U) == 0xE12FFF1EU) {
            const uint32_t unlockPc = detail::DecodeArmBranchTarget(pc + 24U, W(i + 6U));
            if (unlockPc >= baseAddress && ((unlockPc - baseAddress) & 3U) == 0U) {
                const size_t ti = (unlockPc - baseAddress) / 4U;
                const bool matchUnlockA = ti + 6U <= nWords &&
                    W(ti) == 0xE92D4010U && W(ti + 1U) == 0xE24DD008U &&
                    W(ti + 2U) == 0xE1902F9FU && W(ti + 3U) == 0xE2622000U &&
                    W(ti + 4U) == 0xE1801F92U && W(ti + 5U) == 0xE3510000U;
                const bool matchUnlockB = ti + 6U <= nWords &&
                    W(ti) == 0xE92D4010U && W(ti + 1U) == 0xE24DD008U &&
                    W(ti + 2U) == 0xE1901F9FU && W(ti + 3U) == 0xE2612000U &&
                    W(ti + 4U) == 0xE1801F92U && W(ti + 5U) == 0xE3510000U;
                if (matchUnlockA || matchUnlockB) {
                    out.CritSecLeavePc = pc;
                    out.CritSecLeaveUnlockTargetPc = unlockPc;
                    continue;
                }
            }
        }
    }

    const auto containsPc = [](const CtrFastPcList& list, uint32_t target) noexcept -> bool {
        for (uint8_t k = 0U; k < list.Count; ++k) {
            if (list.Pcs[k] == target) {
                return true;
            }
        }
        return false;
    };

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

    // Pass 2b: CTR SDK command-buffer jump writer (calls GetPhysicalAddress twice,
    // writes PICA 0x804F0238 jump packet) and shader float-uniform burst writer
    // (calls __aeabi_memcpy4, writes PICA 0x000F02C0/0x000F02C1 burst).
    if (out.GetPhysicalAddressPcs.Any() || out.Memcpy4Pc != 0U) {
        for (size_t i = 0U; i + 22U <= nWords; ++i) {
            const uint32_t w0 = W(i);
            const uint32_t pc = baseAddress + static_cast<uint32_t>(i * 4U);

            if (out.GetPhysicalAddressPcs.Any() && w0 == 0xE59FC04CU &&
                W(i + 1U) == 0xE1A031A3U && W(i + 2U) == 0xE92D4010U &&
                W(i + 3U) == 0xE4803004U && W(i + 4U) == 0xE3A03000U &&
                W(i + 5U) == 0xE480C004U && W(i + 6U) == 0xE5810000U &&
                W(i + 7U) == 0xE2804004U && W(i + 8U) == 0xE5803000U &&
                W(i + 9U) == 0xE1A00002U &&
                (W(i + 10U) & 0xFF000000U) == 0xEB000000U &&
                W(i + 11U) == 0xE1A001A0U && W(i + 12U) == 0xE4840004U &&
                W(i + 13U) == 0xE2840008U &&
                (W(i + 14U) & 0xFF000000U) == 0xEB000000U &&
                W(i + 15U) == 0xE1A001A0U && W(i + 16U) == 0xE3A01001U &&
                W(i + 17U) == 0xE1C400F0U && W(i + 18U) == 0xE2844004U &&
                W(i + 19U) == 0xE2840004U && W(i + 20U) == 0xE8BD8010U &&
                W(i + 21U) == 0x804F0238U) {
                const uint32_t t0 = detail::DecodeArmBranchTarget(pc + 40U, W(i + 10U));
                const uint32_t t1 = detail::DecodeArmBranchTarget(pc + 56U, W(i + 14U));
                if (containsPc(out.GetPhysicalAddressPcs, t0) &&
                    containsPc(out.GetPhysicalAddressPcs, t1)) {
                    out.GrMakeJumpCmdPcs.Add(pc);
                    continue;
                }
            }

            if (out.Memcpy4Pc != 0U && w0 == 0xE92D4070U && i + 31U <= nWords &&
                W(i + 1U) == 0xE1A00002U && W(i + 2U) == 0xE59F5068U &&
                W(i + 3U) == 0xE20320FFU && W(i + 4U) == 0xE59D4010U &&
                W(i + 5U) == 0xE1A0C001U && W(i + 6U) == 0xE3822102U &&
                W(i + 7U) == 0xE88C0024U && W(i + 8U) == 0xE1A02104U &&
                W(i + 9U) == 0xE18539C5U && W(i + 10U) == 0xE1A05A02U &&
                W(i + 11U) == 0xE490C004U && W(i + 12U) == 0xE2811008U &&
                W(i + 13U) == 0xE2455601U && W(i + 14U) == 0xE1833005U &&
                W(i + 15U) == 0xE5813004U && W(i + 16U) == 0xE2814008U &&
                W(i + 17U) == 0xE581C000U && W(i + 18U) == 0xE1A01102U &&
                W(i + 19U) == 0xE2415004U && W(i + 20U) == 0xE1A01000U &&
                W(i + 21U) == 0xE1A02005U && W(i + 22U) == 0xE1A00004U &&
                (W(i + 23U) & 0xFF000000U) == 0xEB000000U &&
                W(i + 24U) == 0xE3C50003U && W(i + 25U) == 0xE0801004U &&
                W(i + 26U) == 0xE3A02000U && W(i + 27U) == 0xE2810004U &&
                W(i + 28U) == 0xE5812000U && W(i + 29U) == 0xE8BD8070U &&
                W(i + 30U) == 0x000F02C0U) {
                const uint32_t tMem = detail::DecodeArmBranchTarget(pc + 92U, W(i + 23U));
                if (tMem == out.Memcpy4Pc) {
                    out.GrUniformMakeLoadCmdPcs.Add(pc);
                    continue;
                }
            }
        }
    }

    // Pass 3: CTR SDK CommandBufferJumpHelper::Put (calls MakePaddingCommand + MakeJumpCommand).
    if (out.GrMakePaddingCmdPcs.Any() && out.GrMakeJumpCmdPcs.Any()) {
        for (size_t i = 0U; i + 37U <= nWords; ++i) {
            if (W(i) == 0xE3510000U && W(i + 1U) == 0x012FFF1EU &&
                W(i + 2U) == 0xE92D40F8U && W(i + 3U) == 0xE1A05001U &&
                W(i + 4U) == 0xE1A04000U && W(i + 5U) == 0xE5901008U &&
                W(i + 6U) == 0xE5900000U && W(i + 7U) == 0xE1A06002U &&
                W(i + 8U) == 0xE0401001U && W(i + 9U) == 0xE3C11003U &&
                W(i + 10U) == 0xE2811018U &&
                (W(i + 11U) & 0xFF000000U) == 0xEB000000U &&
                W(i + 12U) == 0xE1A03006U && W(i + 13U) == 0xE1A02005U &&
                W(i + 14U) == 0xE1A0100DU && W(i + 15U) == 0xE5840000U &&
                (W(i + 16U) & 0xFF000000U) == 0xEB000000U &&
                W(i + 17U) == 0xE594100CU && W(i + 18U) == 0xE5840000U &&
                W(i + 19U) == 0xE3510000U && W(i + 20U) == 0x0A000003U &&
                W(i + 21U) == 0xE5942008U && W(i + 22U) == 0xE0400002U &&
                W(i + 23U) == 0xE1A001A0U && W(i + 24U) == 0xE5810000U &&
                W(i + 25U) == 0xE5941010U && W(i + 26U) == 0xE5940000U &&
                W(i + 27U) == 0xE59D2000U && W(i + 28U) == 0xE3510000U &&
                W(i + 29U) == 0xE2841008U && W(i + 30U) == 0xE8810005U &&
                W(i + 31U) == 0x1A000003U && W(i + 32U) == 0xE5941004U &&
                W(i + 33U) == 0xE0400001U && W(i + 34U) == 0xE3C00003U &&
                W(i + 35U) == 0xE5840010U && W(i + 36U) == 0xE8BD80F8U) {
                const uint32_t pc = baseAddress + static_cast<uint32_t>(i * 4U);
                const uint32_t tPad = detail::DecodeArmBranchTarget(pc + 44U, W(i + 11U));
                const uint32_t tJmp = detail::DecodeArmBranchTarget(pc + 64U, W(i + 16U));
                if (containsPc(out.GrMakePaddingCmdPcs, tPad) &&
                    containsPc(out.GrMakeJumpCmdPcs, tJmp)) {
                    out.GrJumpHelperPutPcs.Add(pc);
                    continue;
                }
            }
        }
    }

    // Pass 3b: NintendoWare / CTR linear string-table search loops calling strcmp.
    if (out.StrcmpPc != 0U) {
        for (size_t i = 0U; i + 60U <= nWords; ++i) {
            const uint32_t w0 = W(i);
            const uint32_t pc = baseAddress + static_cast<uint32_t>(i * 4U);

            // 'eflk' Effect Linker find(mgr, name) -> entryPtr or 0:
            // push {r4-r11, lr}; sub sp, sp, #12; mov r8, #0; mov r9, r0; mov r10, r1;
            // checks 'e','f','l','k' + version 9, then scans 8-byte pairs calling strcmp.
            if (out.NwEflkFindPc == 0U && w0 == 0xE92D4FF0U && i + 69U <= nWords &&
                W(i + 1U) == 0xE24DD00CU && W(i + 2U) == 0xE3A08000U &&
                W(i + 3U) == 0xE1A09000U && W(i + 4U) == 0xE1A0A001U &&
                W(i + 5U) == 0xE5900004U && W(i + 14U) == 0xE3500065U &&
                W(i + 17U) == 0xE3500066U && W(i + 19U) == 0x0350006CU &&
                W(i + 21U) == 0x0350006BU && W(i + 29U) == 0xE3500009U &&
                W(i + 46U) == 0xE0850184U &&
                (W(i + 50U) & 0xFF000000U) == 0xEB000000U &&
                W(i + 65U) == 0xE7950184U && W(i + 67U) == 0xE0800007U &&
                W(i + 68U) == 0xE8BD8FF0U) {
                const uint32_t target = detail::DecodeArmBranchTarget(pc + 50U * 4U, W(i + 50U));
                if (target == out.StrcmpPc) {
                    out.NwEflkFindPc = pc;
                    continue;
                }
            }

            // 'SLNK' Sound Linker find(mgr, name) -> entryPtr or 0:
            // push {r4-r10, lr}; mov r8, #0; mov r9, r0; ldr r0, [r0, #4]; mov r10, r1;
            // checks 'S','L','N','K' + [table+8] == 50, writes [entry+0x1C] = strTab, calls strcmp.
            if (out.NwSlnkFindPc == 0U && w0 == 0xE92D47F0U && i + 53U <= nWords &&
                W(i + 1U) == 0xE3A08000U && W(i + 2U) == 0xE1A09000U &&
                W(i + 3U) == 0xE5900004U && W(i + 4U) == 0xE1A0A001U &&
                W(i + 12U) == 0xE3500053U && W(i + 15U) == 0xE350004CU &&
                W(i + 17U) == 0x0350004EU && W(i + 20U) == 0xE350004BU &&
                W(i + 22U) == 0x03500032U && W(i + 34U) == 0xE584701CU &&
                (W(i + 37U) & 0xFF000000U) == 0xEB000000U &&
                W(i + 50U) == 0xE8BD87F0U && W(i + 51U) == 0xE1A00004U &&
                W(i + 52U) == 0xE8BD87F0U) {
                const uint32_t target = detail::DecodeArmBranchTarget(pc + 37U * 4U, W(i + 37U));
                if (target == out.StrcmpPc) {
                    out.NwSlnkFindPc = pc;
                    continue;
                }
            }

            // Stride-8 (namePtr, u32 val) linear string-table lookup(table, name):
            //   table+4 = int32 count, table+8 = entries ptr (each 8 bytes).
            //   Variant A (eflk_ptcl_find): word+19 = mvn r0, #0 (0xFFFFFFFF on miss).
            //   Variant B (slnk_item_find): word+19 = ldr r0, [pc, #8] -> 0x0000FFFF at +23.
            if (w0 == 0xE92D41F0U && i + 23U <= nWords &&
                W(i + 1U) == 0xE1A06000U && W(i + 2U) == 0xE1A07001U &&
                W(i + 3U) == 0xE5900004U && W(i + 4U) == 0xE3A04000U &&
                W(i + 5U) == 0xE3500000U && W(i + 6U) == 0xDA00000BU &&
                W(i + 7U) == 0xE5960008U && W(i + 8U) == 0xE1A01007U &&
                W(i + 9U) == 0xE0805184U && W(i + 10U) == 0xE5950000U &&
                (W(i + 11U) & 0xFF000000U) == 0xEB000000U &&
                W(i + 12U) == 0xE3500000U && W(i + 13U) == 0xE320F000U &&
                W(i + 14U) == 0x0A000005U && W(i + 15U) == 0xE5960004U &&
                W(i + 16U) == 0xE2844001U && W(i + 17U) == 0xE1500004U &&
                W(i + 18U) == 0xCAFFFFF3U && W(i + 20U) == 0xE8BD81F0U &&
                W(i + 21U) == 0xE5950004U && W(i + 22U) == 0xE8BD81F0U) {
                const uint32_t target = detail::DecodeArmBranchTarget(pc + 11U * 4U, W(i + 11U));
                if (target == out.StrcmpPc) {
                    if (out.NwStrPairFindNeg1Pc == 0U && W(i + 19U) == 0xE3E00000U) {
                        out.NwStrPairFindNeg1Pc = pc;
                        continue;
                    }
                    if (out.NwStrPairFindU16MaxPc == 0U && W(i + 19U) == 0xE59F0008U &&
                        i + 24U <= nWords && W(i + 23U) == 0x0000FFFFU) {
                        out.NwStrPairFindU16MaxPc = pc;
                        continue;
                    }
                }
            }

            // Stride-60 resource entry table lookup(container, name, slotIdx) -> idx or -1:
            if (out.ResTableFindPc == 0U && w0 == 0xE590000CU && i + 36U <= nWords &&
                W(i + 1U) == 0xE7900102U && W(i + 2U) == 0xE3500000U &&
                W(i + 3U) == 0x03E00000U && W(i + 6U) == 0xE12FFF1EU &&
                W(i + 7U) == 0xE92D4070U && W(i + 8U) == 0xE1A04000U &&
                W(i + 9U) == 0xE590000CU && W(i + 15U) == 0xE5941018U &&
                W(i + 16U) == 0xE0650205U && W(i + 17U) == 0xE0810100U &&
                W(i + 18U) == 0xE5941010U && W(i + 19U) == 0xE5900000U &&
                W(i + 20U) == 0xE5900008U &&
                (W(i + 23U) & 0xFF000000U) == 0xEB000000U &&
                W(i + 32U) == 0xE3E00000U && W(i + 34U) == 0xE1A00005U &&
                W(i + 35U) == 0xE8BD8070U) {
                const uint32_t target = detail::DecodeArmBranchTarget(pc + 23U * 4U, W(i + 23U));
                if (target == out.StrcmpPc) {
                    out.ResTableFindPc = pc;
                    continue;
                }
            }
        }
    }

    // Pass 3c: 7-slot sead::PtrArray SafeString lookup and NintendoWare BCH relocation.
    for (size_t i = 0U; i + 114U <= nWords; ++i) {
        const uint32_t w0 = W(i);
        const uint32_t pc = baseAddress + static_cast<uint32_t>(i * 4U);

        // 7-slot sead::PtrArray SafeString lookup(mgr, keySafeStr, slot) -> objPtr or 0:
        if (out.SeadSlotArrayFindPc == 0U && w0 == 0xE92D47F0U &&
            W(i + 1U) == 0xE3720001U && W(i + 2U) == 0xE1A08000U &&
            W(i + 3U) == 0xE1A09001U && W(i + 4U) == 0xE1A07002U &&
            W(i + 5U) == 0x1A000002U &&
            (W(i + 6U) & 0xFFFFF000U) == 0xE59F0000U &&
            W(i + 7U) == 0xE7900008U && W(i + 8U) == 0xE6AF7070U &&
            W(i + 9U) == 0xE3570007U && W(i + 15U) == 0xE3A03065U &&
            W(i + 16U) == 0xE0020397U && W(i + 17U) == 0xE0811182U &&
            (W(i + 27U) & 0xFFFFF000U) == 0xE59F6000U &&
            W(i + 28U) == 0xE5B5100CU && W(i + 35U) == 0xE12FFF36U &&
            W(i + 43U) == 0xE3570001U && W(i + 45U) == 0xE3570002U &&
            W(i + 47U) == 0xE3570004U && W(i + 50U) == 0xE598166CU &&
            W(i + 102U) == 0xE5981344U && W(i + 106U) == 0xE598101CU) {
            const uint32_t lit0 = W(i + 6U) & 0xFFFU;
            const uint32_t lit6 = W(i + 27U) & 0xFFFU;
            const size_t slotOffIdx = i + 8U + (lit0 / 4U);
            const size_t cmpFnIdx = i + 29U + (lit6 / 4U);
            if ((lit0 & 3U) == 0U && (lit6 & 3U) == 0U &&
                slotOffIdx < nWords && cmpFnIdx < nWords) {
                const uint32_t cmpFnPc = W(cmpFnIdx);
                if (cmpFnPc >= baseAddress && (cmpFnPc & 3U) == 0U) {
                    const size_t c = static_cast<size_t>((cmpFnPc - baseAddress) / 4U);
                    if (c + 24U <= nWords &&
                        W(c + 0U) == 0xE92D4070U && W(c + 1U) == 0xE2804024U &&
                        W(c + 2U) == 0xE5900024U && W(c + 3U) == 0xE1A05001U &&
                        W(c + 12U) == 0xE5946004U && W(c + 16U) == 0xE5951004U &&
                        W(c + 21U) == 0xE19320D0U && W(c + 22U) == 0xE191C0D0U) {
                        out.SeadSlotArrayFindPc = pc;
                        out.SeadSlotArrayDefaultSlotOff = W(slotOffIdx);
                        continue;
                    }
                }
            }
        }

        // NintendoWare BCH relocation inner function:
        //   push {r0-r11, lr}; mov r1, #1; mov r7, r2; mov r8, #0; vpush {d8}; sub sp, #12;
        //   calls getVramStart(0x20000) + GetPhysicalAddress, then relocates relocTable[0..r3-1].
        if (out.NwBchRelocatePc == 0U && out.GetPhysicalAddressPcs.Any() &&
            w0 == 0xE92D4FFFU && i + 153U <= nWords &&
            W(i + 1U) == 0xE3A01001U && W(i + 2U) == 0xE1A07002U &&
            W(i + 3U) == 0xE3A08000U && W(i + 4U) == 0xED2D8B02U &&
            W(i + 5U) == 0xE24DD00CU && W(i + 10U) == 0xE3A00802U &&
            (W(i + 11U) & 0xFF000000U) == 0xEB000000U &&
            (W(i + 12U) & 0xFF000000U) == 0xEB000000U &&
            W(i + 21U) == 0xE7970106U && W(i + 25U) == 0xE3C004FEU &&
            W(i + 36U) == 0xE353000EU && W(i + 38U) == 0x379FF103U &&
            W(i + 63U) == 0xE353000FU && W(i + 67U) == 0x379FF103U &&
            W(i + 152U) == 0xE8BD8FF0U) {
            const uint32_t physTarget = detail::DecodeArmBranchTarget(pc + 12U * 4U, W(i + 12U));
            bool physMatched = false;
            for (uint8_t k = 0U; k < out.GetPhysicalAddressPcs.Count; ++k) {
                if (out.GetPhysicalAddressPcs.Pcs[k] == physTarget) {
                    physMatched = true;
                    break;
                }
            }
            const uint32_t vramHelperPc = detail::DecodeArmBranchTarget(pc + 11U * 4U, W(i + 11U));
            if (physMatched && vramHelperPc >= baseAddress && (vramHelperPc & 3U) == 0U) {
                const size_t v = static_cast<size_t>((vramHelperPc - baseAddress) / 4U);
                if (v + 16U <= nWords &&
                    W(v + 0U) == 0xE3500802U && W(v + 1U) == 0xE92D4010U &&
                    W(v + 2U) == 0x0A000007U &&
                    (W(v + 12U) & 0xFF000000U) == 0xEB000000U &&
                    W(v + 15U) == 0x03A0041FU) {
                    const uint32_t altFnPc = detail::DecodeArmBranchTarget(vramHelperPc + 12U * 4U, W(v + 12U));
                    if (altFnPc >= baseAddress && (altFnPc & 3U) == 0U) {
                        const size_t a = static_cast<size_t>((altFnPc - baseAddress) / 4U);
                        if (a + 4U <= nWords &&
                            W(a + 0U) == 0xE59F0004U && W(a + 1U) == 0xE1D000D1U &&
                            W(a + 2U) == 0xE12FFF1EU) {
                            out.NwBchRelocatePc = pc;
                            out.NwBchVramFlagAddr = W(a + 3U) + 1U;
                            continue;
                        }
                    }
                }
            }
        }

        // Nintendo KCL collision init (header offset relocation + 8-byte per-triangle
        // zero-initialized array allocation + triangle prism AABB builder):
        //   push {r4-r10, lr}; mov r4, r0; mov r5, r1; mov r2, #4; vpush {d8, d9};
        //   str r1, [r0, #180]; ...; vpop {d8, d9}; pop {r4-r10, pc}.
        if (out.KclCollisionInitPc == 0U &&
            w0 == 0xE92D47F0U && i + 248U <= nWords &&
            W(i + 1U) == 0xE1A04000U && W(i + 2U) == 0xE1A05001U &&
            W(i + 3U) == 0xE3A02004U && W(i + 4U) == 0xED2D8B04U &&
            W(i + 5U) == 0xE58010B4U && W(i + 27U) == 0xE1C000D8U &&
            W(i + 29U) == 0xE1A06220U &&
            (W(i + 34U) & 0xFF000000U) == 0xEB000000U &&
            W(i + 37U) == 0xE59F1330U && W(i + 39U) == 0xE3A02008U &&
            (W(i + 40U) & 0xFE000000U) == 0xFA000000U &&
            W(i + 44U) == 0xED9F0AC6U && W(i + 55U) == 0xCDDF4ABDU &&
            W(i + 225U) == 0xE59F0050U && W(i + 241U) == 0xECBD8B04U &&
            W(i + 242U) == 0xE8BD87F0U &&
            W(i + 244U) == 0x7F7FFFFFU && W(i + 245U) == 0xFF7FFFFFU &&
            W(i + 246U) == 0x00000000U) {
            const uint32_t ctorPc = W(i + 243U);
            const uint32_t globAddr = W(i + 247U);
            if (ctorPc >= baseAddress && (ctorPc & 3U) == 0U && globAddr != 0U) {
                const size_t c = static_cast<size_t>((ctorPc - baseAddress) / 4U);
                if (c + 4U <= nWords &&
                    W(c + 0U) == 0xE3A01000U && W(c + 1U) == 0xE5801000U &&
                    W(c + 2U) == 0xE5801004U && W(c + 3U) == 0xE12FFF1EU) {
                    out.KclCollisionInitPc = pc;
                    out.KclCollisionInitNewPc = detail::DecodeArmBranchTarget(pc + 34U * 4U, W(i + 34U));
                    out.KclCollisionInitGlobAddr = globAddr;
                    continue;
                }
            }
        }
    }

    // Pass 4: Standard RVCT/ARMCC Thumb-16 C++ runtime helpers (2-byte aligned scan).
    const size_t nHalfs = codeBytes.size() / 2U;
    const auto H = [&](size_t idx) noexcept -> uint16_t {
        uint16_t v = 0U;
        std::memcpy(&v, codeBytes.data() + idx * 2U, sizeof(v));
        return v;
    };
    for (size_t h = 0U; h + 9U <= nHalfs; ++h) {
        const uint16_t h0 = H(h);
        if (out.CxaGuardAcquirePc == 0U && h0 == 0x6801U &&
            H(h + 1U) == 0x2900U && H(h + 2U) == 0xD001U && H(h + 3U) == 0x2000U &&
            H(h + 4U) == 0x4770U && H(h + 5U) == 0x2101U && H(h + 6U) == 0x6001U &&
            H(h + 7U) == 0x0008U && H(h + 8U) == 0x4770U) {
            out.CxaGuardAcquirePc = baseAddress + static_cast<uint32_t>(h * 2U);
            continue;
        }
        if (out.AeabiVecCtorNoCookieNoDtorPc == 0U && h0 == 0xB5FFU && h + 17U <= nHalfs &&
            H(h + 1U) == 0xB081U && H(h + 2U) == 0x001CU && H(h + 3U) == 0x000EU &&
            H(h + 4U) == 0x0017U && H(h + 5U) == 0x2900U && H(h + 6U) == 0xD006U &&
            H(h + 7U) == 0x9D01U && H(h + 8U) == 0xE002U && H(h + 9U) == 0x0028U &&
            H(h + 10U) == 0x47B0U && H(h + 11U) == 0x19EDU && H(h + 12U) == 0x1E64U &&
            H(h + 13U) == 0xD2FAU && H(h + 14U) == 0x9801U && H(h + 15U) == 0xB005U &&
            H(h + 16U) == 0xBDF0U) {
            out.AeabiVecCtorNoCookieNoDtorPc = baseAddress + static_cast<uint32_t>(h * 2U);
            continue;
        }
        if (out.AeabiVecDtorPc == 0U && h0 == 0xB5F8U && h + 17U <= nHalfs &&
            H(h + 1U) == 0x0005U && H(h + 2U) == 0x000EU && H(h + 3U) == 0x0017U &&
            H(h + 4U) == 0x2B00U && H(h + 5U) == 0xD007U && H(h + 6U) == 0x0038U &&
            H(h + 7U) == 0x4358U && H(h + 8U) == 0x1944U && H(h + 9U) == 0x1BE4U &&
            H(h + 10U) == 0x0020U && H(h + 11U) == 0x47B0U && H(h + 12U) == 0x42A5U &&
            H(h + 13U) == 0xD1FAU && H(h + 14U) == 0x0028U && H(h + 15U) == 0x3808U &&
            H(h + 16U) == 0xBDF8U) {
            out.AeabiVecDtorPc = baseAddress + static_cast<uint32_t>(h * 2U);
            continue;
        }
        if (out.ThumbPtrNullOrZeroPc == 0U && h0 == 0x2800U &&
            H(h + 1U) == 0xD004U && H(h + 2U) == 0x6800U && H(h + 3U) == 0x2800U &&
            H(h + 4U) == 0xD001U && H(h + 5U) == 0x2000U && H(h + 6U) == 0x4770U &&
            H(h + 7U) == 0x2001U && H(h + 8U) == 0x4770U) {
            out.ThumbPtrNullOrZeroPc = baseAddress + static_cast<uint32_t>(h * 2U);
            continue;
        }
        if (out.ThumbWcslenPc == 0U && h0 == 0x2100U &&
            H(h + 1U) == 0xE001U && H(h + 2U) == 0x1C49U && H(h + 3U) == 0x1C80U &&
            H(h + 4U) == 0x8802U && H(h + 5U) == 0x2A00U && H(h + 6U) == 0xD1FAU &&
            H(h + 7U) == 0x0008U && H(h + 8U) == 0x4770U) {
            out.ThumbWcslenPc = baseAddress + static_cast<uint32_t>(h * 2U);
            continue;
        }
        if (out.ThumbWcsncmpPc == 0U && h0 == 0xB510U && h + 20U <= nHalfs &&
            H(h + 1U) == 0xE002U && H(h + 2U) == 0x1E52U && H(h + 3U) == 0x1C80U &&
            H(h + 4U) == 0x1C89U && H(h + 5U) == 0x2A00U && H(h + 6U) == 0xD00AU &&
            H(h + 7U) == 0x8803U && H(h + 8U) == 0x2B00U && H(h + 9U) == 0xD002U &&
            H(h + 10U) == 0x880CU && H(h + 11U) == 0x42A3U && H(h + 12U) == 0xD0F4U &&
            H(h + 13U) == 0x8809U && H(h + 14U) == 0x0418U && H(h + 15U) == 0x0C00U &&
            H(h + 16U) == 0x1A40U && H(h + 17U) == 0xBD10U && H(h + 18U) == 0x2000U &&
            H(h + 19U) == 0xBD10U) {
            out.ThumbWcsncmpPc = baseAddress + static_cast<uint32_t>(h * 2U);
            continue;
        }
        if (out.ThumbMemcmpPc == 0U && h0 == 0x0003U && h + 58U <= nHalfs &&
            H(h + 1U) == 0x430BU && H(h + 2U) == 0xB510U && H(h + 3U) == 0x079BU &&
            H(h + 4U) == 0xD11CU && H(h + 5U) == 0x2A04U && H(h + 6U) == 0xD31AU &&
            H(h + 7U) == 0xC808U && H(h + 8U) == 0xC910U && H(h + 9U) == 0x1F12U &&
            H(h + 10U) == 0x42A3U && H(h + 11U) == 0xD0F8U && H(h + 12U) == 0x0618U &&
            H(h + 13U) == 0x0621U && H(h + 14U) == 0x0E00U && H(h + 15U) == 0x0E09U &&
            H(h + 40U) == 0x2000U && H(h + 41U) == 0xBD10U &&
            H(h + 56U) == 0x0018U && H(h + 57U) == 0xBD10U) {
            out.ThumbMemcmpPc = baseAddress + static_cast<uint32_t>(h * 2U);
            continue;
        }
        // Standard RVCT/ARMCC Thumb vsnprintf(dst, size, fmt, ap):
        //   push {r2-r6, lr}; movs r5,r2; movs r4,r1; movs r2,r3; cmp r1,#0;
        //   str r0,[sp,#0]; beq +2; adds r0,r0,r4; subs r0,r0,#1; ... pop {r2-r6, pc}
        if (out.ThumbVsnprintfPc == 0U && h0 == 0xB57CU && h + 25U <= nHalfs &&
            H(h + 1U) == 0x0015U && H(h + 2U) == 0x000CU && H(h + 3U) == 0x001AU &&
            H(h + 4U) == 0x2900U && H(h + 5U) == 0x9000U && H(h + 6U) == 0xD001U &&
            H(h + 7U) == 0x1900U && H(h + 8U) == 0x1E40U && H(h + 10U) == 0x447BU &&
            H(h + 11U) == 0x4669U && H(h + 12U) == 0x9001U && H(h + 13U) == 0x0028U &&
            H(h + 23U) == 0x0028U && H(h + 24U) == 0xBD7CU) {
            out.ThumbVsnprintfPc = baseAddress + static_cast<uint32_t>(h * 2U);
            continue;
        }
        // Standard RVCT/ARMCC Thumb vswprintf(dst, count, fmt, ap):
        //   push {r2-r6, lr}; movs r5,r2; movs r4,r1; movs r2,r3; cmp r1,#0;
        //   str r0,[sp,#0]; beq +4; lsls r1,r4,#1; adds r0,r1,r0; subs r0,r0,#2; ...
        if (out.ThumbVswprintfPc == 0U && h0 == 0xB57CU && h + 34U <= nHalfs &&
            H(h + 1U) == 0x0015U && H(h + 2U) == 0x000CU && H(h + 3U) == 0x001AU &&
            H(h + 4U) == 0x2900U && H(h + 5U) == 0x9000U && H(h + 6U) == 0xD002U &&
            H(h + 7U) == 0x0061U && H(h + 8U) == 0x1808U && H(h + 9U) == 0x1E80U &&
            H(h + 11U) == 0x447BU && H(h + 12U) == 0x4669U && H(h + 13U) == 0x9001U &&
            H(h + 14U) == 0x0028U && H(h + 31U) == 0xBD7CU && H(h + 33U) == 0xBD7CU) {
            out.ThumbVswprintfPc = baseAddress + static_cast<uint32_t>(h * 2U);
            continue;
        }
        // Standard RVCT/ARMCC Thumb mbrlen(s, n, ps) -> tail calls mbrtowc(NULL, s, n, ps).
        if (out.ThumbMbrlenPc == 0U && h0 == 0xB570U && h + 15U <= nHalfs &&
            H(h + 1U) == 0x0004U && H(h + 2U) == 0x000DU && H(h + 3U) == 0x0010U &&
            H(h + 4U) == 0xD102U && H(h + 5U) == 0x2104U && H(h + 8U) == 0x0003U &&
            H(h + 9U) == 0x002AU && H(h + 10U) == 0x0021U && H(h + 11U) == 0x2000U &&
            (H(h + 12U) & 0xF800U) == 0xF000U && (H(h + 13U) & 0xF800U) == 0xF800U &&
            H(h + 14U) == 0xBD70U) {
            out.ThumbMbrlenPc = baseAddress + static_cast<uint32_t>(h * 2U);
            continue;
        }
        // Standard RVCT/ARMCC Thumb mbrtowc(pwc, s, n, ps):
        // Follow its internal single-byte locale helper -> __rt_lc_ctype_ptr -> locale base
        // to discover the guest _lc_ctype pointer slot dynamically with zero hardcoded addresses.
        if (out.ThumbMbrtowcPc == 0U && h0 == 0xB5FFU && h + 46U <= nHalfs &&
            H(h + 1U) == 0x000CU && H(h + 2U) == 0x0017U && H(h + 3U) == 0x2600U &&
            H(h + 4U) == 0x2900U && H(h + 5U) == 0xB081U && H(h + 6U) == 0xD103U &&
            H(h + 7U) == 0x2000U && H(h + 8U) == 0x2701U && H(h + 10U) == 0x9001U &&
            H(h + 11U) == 0x9804U && H(h + 12U) == 0x2800U && H(h + 19U) == 0x7821U &&
            H(h + 20U) == 0x4668U && H(h + 21U) == 0x9A04U && H(h + 22U) == 0x1C64U &&
            (H(h + 23U) & 0xF800U) == 0xF000U && (H(h + 24U) & 0xF800U) == 0xF800U &&
            H(h + 25U) == 0x0005U && H(h + 26U) == 0x1C76U && H(h + 27U) == 0x1C40U &&
            H(h + 29U) == 0x1CADU) {
            const uint32_t mbrPc = baseAddress + static_cast<uint32_t>(h * 2U);
            bool blxHelper = false;
            const uint32_t helperPc =
                detail::DecodeThumbBlTarget(mbrPc + 46U, H(h + 23U), H(h + 24U), blxHelper);
            if (!blxHelper && helperPc >= baseAddress &&
                static_cast<size_t>(helperPc - baseAddress) + 36U <= codeBytes.size()) {
                const size_t hh = static_cast<size_t>(helperPc - baseAddress) / 2U;
                if (H(hh) == 0xB570U && H(hh + 1U) == 0x0005U && H(hh + 2U) == 0x000CU &&
                    H(hh + 3U) == 0x0016U && (H(hh + 4U) & 0xF800U) == 0xF000U &&
                    (H(hh + 5U) & 0xF800U) == 0xE800U && H(hh + 6U) == 0x6803U &&
                    H(hh + 7U) == 0x20FFU && H(hh + 8U) == 0x3002U && H(hh + 9U) == 0x5CC0U &&
                    H(hh + 10U) == 0x2801U && H(hh + 11U) == 0xD005U && H(hh + 12U) == 0x5D18U &&
                    H(hh + 13U) == 0x2800U && H(hh + 14U) == 0xD00DU && H(hh + 15U) == 0x2001U &&
                    H(hh + 16U) == 0x802CU && H(hh + 17U) == 0xBD70U) {
                    bool blxLc = false;
                    const uint32_t lcFnPc =
                        detail::DecodeThumbBlTarget(helperPc + 8U, H(hh + 4U), H(hh + 5U), blxLc);
                    if (blxLc && lcFnPc >= baseAddress && (lcFnPc & 3U) == 0U &&
                        static_cast<size_t>(lcFnPc - baseAddress) + 16U <= codeBytes.size()) {
                        const size_t li = static_cast<size_t>(lcFnPc - baseAddress) / 4U;
                        const uint32_t lw0 = W(li);
                        const uint32_t lw1 = W(li + 1U);
                        const uint32_t lw2 = W(li + 2U);
                        const uint32_t lw3 = W(li + 3U);
                        if (lw0 == 0xE92D4010U && (lw1 & 0xFF000000U) == 0xEB000000U &&
                            (lw2 & 0xFFFFF000U) == 0xE2900000U && lw3 == 0xE8BD8010U) {
                            const uint32_t rtLocalePc =
                                detail::DecodeArmBranchTarget(lcFnPc + 4U, lw1);
                            if (rtLocalePc >= baseAddress && (rtLocalePc & 3U) == 0U &&
                                static_cast<size_t>(rtLocalePc - baseAddress) + 12U <= codeBytes.size()) {
                                const size_t ri = static_cast<size_t>(rtLocalePc - baseAddress) / 4U;
                                if (W(ri) == 0xE59F0000U && W(ri + 1U) == 0xE12FFF1EU) {
                                    out.ThumbMbrtowcPc = mbrPc;
                                    out.ThumbLcCtypePtrAddr = W(ri + 2U) + (lw2 & 0xFFU);
                                    continue;
                                }
                            }
                        }
                    }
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

namespace detail {

[[nodiscard]] inline bool ReadGuestFloats(const NativeA32Memory& memory,
                                          uint32_t addr,
                                          float* out,
                                          uint32_t count,
                                          uint32_t& outFaultAddress) noexcept {
    uint32_t words[16]{};
    if (!memory.ReadWordsFast(addr, words, count)) {
        for (uint32_t i = 0U; i < count; ++i) {
            const uint32_t cur = addr + i * 4U;
            if (!memory.ReadFast<uint32_t>(cur, &words[i])) {
                outFaultAddress = cur;
                return false;
            }
        }
    }
    std::memcpy(out, words, static_cast<size_t>(count) * 4U);
    return true;
}

[[nodiscard]] inline bool WriteGuestFloats(NativeA32Memory& memory,
                                           uint32_t addr,
                                           const float* in,
                                           uint32_t count,
                                           uint32_t& outFaultAddress) noexcept {
    uint32_t words[16]{};
    std::memcpy(words, in, static_cast<size_t>(count) * 4U);
    if (!memory.WriteWordsFast(addr, words, count)) {
        for (uint32_t i = 0U; i < count; ++i) {
            const uint32_t cur = addr + i * 4U;
            if (!memory.WriteFast<uint32_t>(cur, words[i])) {
                outFaultAddress = cur;
                return false;
            }
        }
    }
    return true;
}

[[nodiscard]] inline float NonFusedMul(float a, float b) noexcept {
    float prod = a * b;
#if defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
    __asm__ volatile("" : "+w"(prod));
#else
    volatile float barrier = prod;
    prod = barrier;
#endif
    return prod;
}

[[nodiscard]] inline float NonFusedMla(float acc, float a, float b) noexcept {
    const float prod = NonFusedMul(a, b);
    float sum = acc + prod;
#if defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
    __asm__ volatile("" : "+w"(sum));
#else
    volatile float barrier = sum;
    sum = barrier;
#endif
    return sum;
}

} // namespace detail

[[nodiscard]] inline constexpr uint32_t ExecuteCtrFastGetPhysicalAddress(uint32_t vaddr) noexcept {
    if ((vaddr - 0x14000000U) < 0x08000000U) {
        return vaddr + 0x0C000000U;
    }
    if ((vaddr - 0x1F000000U) <= 0x00600000U) {
        return vaddr - 0x07000000U;
    }
    return 0U;
}

enum class CtrVec3Op : uint8_t { Add = 0, Sub = 1, Mul = 2, Div = 3 };

[[nodiscard]] inline bool ExecuteCtrFastVec3Op(NativeA32Memory& memory,
                                               uint32_t outAddr,
                                               uint32_t aAddr,
                                               uint32_t bAddr,
                                               CtrVec3Op op,
                                               uint32_t& outFaultAddress) noexcept {
    float a[3]{};
    float b[3]{};
    if (!detail::ReadGuestFloats(memory, aAddr, a, 3U, outFaultAddress) ||
        !detail::ReadGuestFloats(memory, bAddr, b, 3U, outFaultAddress)) {
        return false;
    }
    float res[3]{};
    switch (op) {
    case CtrVec3Op::Add:
        res[0] = a[0] + b[0]; res[1] = a[1] + b[1]; res[2] = a[2] + b[2];
        break;
    case CtrVec3Op::Sub:
        res[0] = a[0] - b[0]; res[1] = a[1] - b[1]; res[2] = a[2] - b[2];
        break;
    case CtrVec3Op::Mul:
        res[0] = a[0] * b[0]; res[1] = a[1] * b[1]; res[2] = a[2] * b[2];
        break;
    case CtrVec3Op::Div:
        res[0] = a[0] / b[0]; res[1] = a[1] / b[1]; res[2] = a[2] / b[2];
        break;
    }
    return detail::WriteGuestFloats(memory, outAddr, res, 3U, outFaultAddress);
}

[[nodiscard]] inline bool ExecuteCtrFastMtx34MultVec(NativeA32Memory& memory,
                                                     uint32_t outAddr,
                                                     uint32_t mtxAddr,
                                                     uint32_t vecAddr,
                                                     uint32_t& outFaultAddress) noexcept {
    float m[12]{};
    float v[3]{};
    if (!detail::ReadGuestFloats(memory, mtxAddr, m, 12U, outFaultAddress) ||
        !detail::ReadGuestFloats(memory, vecAddr, v, 3U, outFaultAddress)) {
        return false;
    }
    float res[3]{m[3], m[7], m[11]};
    res[0] = detail::NonFusedMla(res[0], m[0], v[0]);
    res[1] = detail::NonFusedMla(res[1], m[4], v[0]);
    res[2] = detail::NonFusedMla(res[2], m[8], v[0]);
    res[0] = detail::NonFusedMla(res[0], m[1], v[1]);
    res[1] = detail::NonFusedMla(res[1], m[5], v[1]);
    res[2] = detail::NonFusedMla(res[2], m[9], v[1]);
    res[0] = detail::NonFusedMla(res[0], m[2], v[2]);
    res[1] = detail::NonFusedMla(res[1], m[6], v[2]);
    res[2] = detail::NonFusedMla(res[2], m[10], v[2]);
    return detail::WriteGuestFloats(memory, outAddr, res, 3U, outFaultAddress);
}

[[nodiscard]] inline bool ExecuteCtrFastMtx33MultVec(NativeA32Memory& memory,
                                                     uint32_t outAddr,
                                                     uint32_t mtxAddr,
                                                     uint32_t vecAddr,
                                                     uint32_t& outFaultAddress) noexcept {
    float m[9]{};
    float v[3]{};
    if (!detail::ReadGuestFloats(memory, mtxAddr, m, 9U, outFaultAddress) ||
        !detail::ReadGuestFloats(memory, vecAddr, v, 3U, outFaultAddress)) {
        return false;
    }
    float res[3]{detail::NonFusedMul(m[0], v[0]), detail::NonFusedMul(m[3], v[0]),
                 detail::NonFusedMul(m[6], v[0])};
    res[0] = detail::NonFusedMla(res[0], m[1], v[1]);
    res[1] = detail::NonFusedMla(res[1], m[4], v[1]);
    res[2] = detail::NonFusedMla(res[2], m[7], v[1]);
    res[0] = detail::NonFusedMla(res[0], m[2], v[2]);
    res[1] = detail::NonFusedMla(res[1], m[5], v[2]);
    res[2] = detail::NonFusedMla(res[2], m[8], v[2]);
    return detail::WriteGuestFloats(memory, outAddr, res, 3U, outFaultAddress);
}

[[nodiscard]] inline bool ExecuteCtrFastMtx34MultVecSr(NativeA32Memory& memory,
                                                       uint32_t outAddr,
                                                       uint32_t mtxAddr,
                                                       uint32_t vecAddr,
                                                       uint32_t& outFaultAddress) noexcept {
    float m[12]{};
    float v[3]{};
    if (!detail::ReadGuestFloats(memory, mtxAddr, m, 12U, outFaultAddress) ||
        !detail::ReadGuestFloats(memory, vecAddr, v, 3U, outFaultAddress)) {
        return false;
    }
    float res[3]{detail::NonFusedMul(m[0], v[0]), detail::NonFusedMul(m[4], v[0]),
                 detail::NonFusedMul(m[8], v[0])};
    res[0] = detail::NonFusedMla(res[0], m[1], v[1]);
    res[1] = detail::NonFusedMla(res[1], m[5], v[1]);
    res[2] = detail::NonFusedMla(res[2], m[9], v[1]);
    res[0] = detail::NonFusedMla(res[0], m[2], v[2]);
    res[1] = detail::NonFusedMla(res[1], m[6], v[2]);
    res[2] = detail::NonFusedMla(res[2], m[10], v[2]);
    return detail::WriteGuestFloats(memory, outAddr, res, 3U, outFaultAddress);
}

[[nodiscard]] inline bool ExecuteCtrFastMtx34Mult(NativeA32Memory& memory,
                                                  uint32_t outAddr,
                                                  uint32_t aAddr,
                                                  uint32_t bAddr,
                                                  uint32_t& outFaultAddress) noexcept {
    float a[12]{};
    float b[12]{};
    if (!detail::ReadGuestFloats(memory, aAddr, a, 12U, outFaultAddress) ||
        !detail::ReadGuestFloats(memory, bAddr, b, 12U, outFaultAddress)) {
        return false;
    }
    float res[12]{};
    for (uint32_t row = 0U; row < 3U; ++row) {
        const float a0 = a[row * 4U + 0U];
        const float a1 = a[row * 4U + 1U];
        const float a2 = a[row * 4U + 2U];
        const float a3 = a[row * 4U + 3U];
        for (uint32_t col = 0U; col < 3U; ++col) {
            float acc = detail::NonFusedMul(b[0U * 4U + col], a0);
            acc = detail::NonFusedMla(acc, b[1U * 4U + col], a1);
            acc = detail::NonFusedMla(acc, b[2U * 4U + col], a2);
            res[row * 4U + col] = acc;
        }
        float acc = detail::NonFusedMla(a3, b[3U], a0);
        acc = detail::NonFusedMla(acc, b[7U], a1);
        acc = detail::NonFusedMla(acc, b[11U], a2);
        res[row * 4U + 3U] = acc;
    }
    return detail::WriteGuestFloats(memory, outAddr, res, 12U, outFaultAddress);
}

[[nodiscard]] inline bool ExecuteCtrFastMtx44Copy(NativeA32Memory& memory,
                                                  uint32_t dstAddr,
                                                  uint32_t srcAddr,
                                                  uint32_t& outFaultAddress) noexcept {
    if (dstAddr == srcAddr) {
        return true;
    }
    uint32_t words[16]{};
    if (!memory.ReadWordsFast(srcAddr, words, 16U)) {
        for (uint32_t i = 0U; i < 16U; ++i) {
            const uint32_t cur = srcAddr + i * 4U;
            if (!memory.ReadFast<uint32_t>(cur, &words[i])) {
                outFaultAddress = cur;
                return false;
            }
        }
    }
    if (!memory.WriteWordsFast(dstAddr, words, 16U)) {
        for (uint32_t i = 0U; i < 16U; ++i) {
            const uint32_t cur = dstAddr + i * 4U;
            if (!memory.WriteFast<uint32_t>(cur, words[i])) {
                outFaultAddress = cur;
                return false;
            }
        }
    }
    return true;
}

[[nodiscard]] inline bool ExecuteCtrFastSetMtx(NativeA32Memory& memory,
                                               uint32_t cmdAddr,
                                               uint32_t mtxAddr,
                                               uint32_t headerWord,
                                               uint32_t rows,
                                               uint32_t& outFaultAddress) noexcept {
    const uint32_t inCount = rows * 4U;
    uint32_t src[16]{};
    if (!memory.ReadWordsFast(mtxAddr, src, inCount)) {
        for (uint32_t i = 0U; i < inCount; ++i) {
            const uint32_t cur = mtxAddr + i * 4U;
            if (!memory.ReadFast<uint32_t>(cur, &src[i])) {
                outFaultAddress = cur;
                return false;
            }
        }
    }
    uint32_t dst[17]{};
    dst[0] = src[3];
    dst[1] = headerWord;
    dst[2] = src[2];
    dst[3] = src[1];
    dst[4] = src[0];
    for (uint32_t r = 1U; r < rows; ++r) {
        dst[1U + r * 4U + 0U] = src[r * 4U + 3U];
        dst[1U + r * 4U + 1U] = src[r * 4U + 2U];
        dst[1U + r * 4U + 2U] = src[r * 4U + 1U];
        dst[1U + r * 4U + 3U] = src[r * 4U + 0U];
    }
    const uint32_t outCount = inCount + 1U;
    if (!memory.WriteWordsFast(cmdAddr, dst, outCount)) {
        for (uint32_t i = 0U; i < outCount; ++i) {
            const uint32_t cur = cmdAddr + i * 4U;
            if (!memory.WriteFast<uint32_t>(cur, dst[i])) {
                outFaultAddress = cur;
                return false;
            }
        }
    }
    return true;
}

[[nodiscard]] inline bool ExecuteCtrFastGrMakePaddingCmd(NativeA32Memory& memory,
                                                         uint32_t cmdAddr,
                                                         uint32_t byteSize,
                                                         uint32_t& outNextCmd,
                                                         uint32_t& outFaultAddress) noexcept {
    const uint32_t rem = byteSize & 0xFU;
    if (rem == 0U) {
        outNextCmd = cmdAddr;
        return true;
    }
    const uint32_t count = 4U - (rem >> 2U);
    static constexpr uint32_t kZeros[4] = {0U, 0U, 0U, 0U};
    if (!memory.WriteWordsFast(cmdAddr, kZeros, count)) {
        for (uint32_t i = 0U; i < count; ++i) {
            const uint32_t cur = cmdAddr + i * 4U;
            if (!memory.WriteFast<uint32_t>(cur, 0U)) {
                outFaultAddress = cur;
                return false;
            }
        }
    }
    outNextCmd = cmdAddr + count * 4U;
    return true;
}

[[nodiscard]] inline bool ExecuteCtrFastGrMakeJumpCmd(NativeA32Memory& memory,
                                                      uint32_t cmdAddr,
                                                      uint32_t outSizePtrAddr,
                                                      uint32_t targetCmd,
                                                      uint32_t targetBytes,
                                                      uint32_t& outNextCmd,
                                                      uint32_t& outFaultAddress) noexcept {
    const uint32_t sizeSlotAddr = cmdAddr + 8U;
    const uint32_t nextCmd = cmdAddr + 24U;
    const uint32_t words[6] = {
        targetBytes >> 3U,
        0x804F0238U,
        0U,
        ExecuteCtrFastGetPhysicalAddress(targetCmd) >> 3U,
        ExecuteCtrFastGetPhysicalAddress(nextCmd) >> 3U,
        1U,
    };
    const bool overlaps =
        static_cast<uint32_t>(outSizePtrAddr - (cmdAddr - 3U)) < 27U;
    if (!overlaps) {
        if (!memory.WriteWordsFast(cmdAddr, words, 6U)) {
            for (uint32_t i = 0U; i < 6U; ++i) {
                const uint32_t cur = cmdAddr + i * 4U;
                if (!memory.WriteFast<uint32_t>(cur, words[i])) {
                    outFaultAddress = cur;
                    return false;
                }
            }
        }
        if (!memory.WriteFast<uint32_t>(outSizePtrAddr, sizeSlotAddr)) {
            outFaultAddress = outSizePtrAddr;
            return false;
        }
    } else {
        for (uint32_t i = 0U; i < 2U; ++i) {
            if (!memory.WriteFast<uint32_t>(cmdAddr + i * 4U, words[i])) {
                outFaultAddress = cmdAddr + i * 4U;
                return false;
            }
        }
        if (!memory.WriteFast<uint32_t>(outSizePtrAddr, sizeSlotAddr)) {
            outFaultAddress = outSizePtrAddr;
            return false;
        }
        for (uint32_t i = 2U; i < 6U; ++i) {
            if (!memory.WriteFast<uint32_t>(cmdAddr + i * 4U, words[i])) {
                outFaultAddress = cmdAddr + i * 4U;
                return false;
            }
        }
    }
    outNextCmd = nextCmd;
    return true;
}

[[nodiscard]] inline bool ExecuteCtrFastGrJumpHelperPut(NativeA32Memory& memory,
                                                        uint32_t helperAddr,
                                                        uint32_t targetCmd,
                                                        uint32_t targetBytes,
                                                        uint32_t& outR0,
                                                        uint32_t& outFaultAddress) noexcept {
    if (targetCmd == 0U) {
        outR0 = helperAddr;
        return true;
    }
    uint32_t helper[5]{};
    if (!memory.ReadWordsFast(helperAddr, helper, 5U)) {
        for (uint32_t i = 0U; i < 5U; ++i) {
            const uint32_t cur = helperAddr + i * 4U;
            if (!memory.ReadFast<uint32_t>(cur, &helper[i])) {
                outFaultAddress = cur;
                return false;
            }
        }
    }
    const uint32_t curPtr = helper[0];
    const uint32_t secStart = helper[2];
    const uint32_t padSizeArg = ((curPtr - secStart) & ~3U) + 24U;
    uint32_t paddedPtr = 0U;
    if (!ExecuteCtrFastGrMakePaddingCmd(memory, curPtr, padSizeArg, paddedPtr, outFaultAddress)) {
        return false;
    }
    if (!memory.WriteFast<uint32_t>(helperAddr, paddedPtr)) {
        outFaultAddress = helperAddr;
        return false;
    }
    const uint32_t sizeSlotAddr = paddedPtr + 8U;
    const uint32_t nextPtr = paddedPtr + 24U;
    const uint32_t jmpWords[6] = {
        targetBytes >> 3U,
        0x804F0238U,
        0U,
        ExecuteCtrFastGetPhysicalAddress(targetCmd) >> 3U,
        ExecuteCtrFastGetPhysicalAddress(nextPtr) >> 3U,
        1U,
    };
    if (!memory.WriteWordsFast(paddedPtr, jmpWords, 6U)) {
        for (uint32_t i = 0U; i < 6U; ++i) {
            const uint32_t cur = paddedPtr + i * 4U;
            if (!memory.WriteFast<uint32_t>(cur, jmpWords[i])) {
                outFaultAddress = cur;
                return false;
            }
        }
    }
    uint32_t prevSizePtr = 0U;
    if (!memory.ReadFast<uint32_t>(helperAddr + 12U, &prevSizePtr)) {
        outFaultAddress = helperAddr + 12U;
        return false;
    }
    if (!memory.WriteFast<uint32_t>(helperAddr, nextPtr)) {
        outFaultAddress = helperAddr;
        return false;
    }
    if (prevSizePtr != 0U) {
        uint32_t curSecStart = 0U;
        if (!memory.ReadFast<uint32_t>(helperAddr + 8U, &curSecStart)) {
            outFaultAddress = helperAddr + 8U;
            return false;
        }
        const uint32_t secWords8 = (nextPtr - curSecStart) >> 3U;
        if (!memory.WriteFast<uint32_t>(prevSizePtr, secWords8)) {
            outFaultAddress = prevSizePtr;
            return false;
        }
    }
    uint32_t firstSecSize = 0U;
    uint32_t latestCur = 0U;
    if (!memory.ReadFast<uint32_t>(helperAddr + 16U, &firstSecSize)) {
        outFaultAddress = helperAddr + 16U;
        return false;
    }
    if (!memory.ReadFast<uint32_t>(helperAddr, &latestCur)) {
        outFaultAddress = helperAddr;
        return false;
    }
    const uint32_t secPair[2] = {latestCur, sizeSlotAddr};
    if (!memory.WriteWordsFast(helperAddr + 8U, secPair, 2U)) {
        for (uint32_t i = 0U; i < 2U; ++i) {
            const uint32_t cur = helperAddr + 8U + i * 4U;
            if (!memory.WriteFast<uint32_t>(cur, secPair[i])) {
                outFaultAddress = cur;
                return false;
            }
        }
    }
    if (firstSecSize == 0U) {
        uint32_t startPtr = 0U;
        if (!memory.ReadFast<uint32_t>(helperAddr + 4U, &startPtr)) {
            outFaultAddress = helperAddr + 4U;
            return false;
        }
        const uint32_t firstBytes = (latestCur - startPtr) & ~3U;
        if (!memory.WriteFast<uint32_t>(helperAddr + 16U, firstBytes)) {
            outFaultAddress = helperAddr + 16U;
            return false;
        }
        outR0 = firstBytes;
    } else {
        outR0 = latestCur;
    }
    return true;
}

[[nodiscard]] inline bool ExecuteCtrFastGrUniformMakeLoadCmd(NativeA32Memory& memory,
                                                             uint32_t cmdAddr,
                                                             uint32_t srcAddr,
                                                             uint32_t startReg,
                                                             uint32_t vec4Count,
                                                             uint32_t& outNextCmd,
                                                             uint32_t& outFaultAddress) noexcept {
    if (vec4Count == 0U || vec4Count > 256U) {
        outFaultAddress = cmdAddr;
        return false;
    }
    const uint32_t addrHdr[2] = {
        0x80000000U | (startReg & 0xFFU),
        0x000F02C0U,
    };
    if (!memory.WriteWordsFast(cmdAddr, addrHdr, 2U)) {
        for (uint32_t i = 0U; i < 2U; ++i) {
            if (!memory.WriteFast<uint32_t>(cmdAddr + i * 4U, addrHdr[i])) {
                outFaultAddress = cmdAddr + i * 4U;
                return false;
            }
        }
    }
    uint32_t firstWord = 0U;
    if (!memory.ReadFast<uint32_t>(srcAddr, &firstWord)) {
        outFaultAddress = srcAddr;
        return false;
    }
    const uint32_t dataHdr[2] = {
        firstWord,
        0x000F02C1U | ((vec4Count << 22U) - 0x00100000U),
    };
    if (!memory.WriteWordsFast(cmdAddr + 8U, dataHdr, 2U)) {
        for (uint32_t i = 0U; i < 2U; ++i) {
            if (!memory.WriteFast<uint32_t>(cmdAddr + 8U + i * 4U, dataHdr[i])) {
                outFaultAddress = cmdAddr + 8U + i * 4U;
                return false;
            }
        }
    }
    const uint32_t remBytes = vec4Count * 16U - 4U;
    if (!ExecuteCtrFastMemcpy(memory, cmdAddr + 16U, srcAddr + 4U, remBytes, false, outFaultAddress)) {
        return false;
    }
    const uint32_t padAddr = cmdAddr + 16U + remBytes;
    if (!memory.WriteFast<uint32_t>(padAddr, 0U)) {
        outFaultAddress = padAddr;
        return false;
    }
    outNextCmd = padAddr + 4U;
    return true;
}

struct CtrFastCritSecTargets {
    uint32_t EnterPc = 0U;
    uint32_t EnterLockTargetPc = 0U;
    uint32_t LeavePc = 0U;
    uint32_t LeaveUnlockTargetPc = 0U;
};

namespace detail {
inline std::atomic<uint32_t> gCtrFastCritSecEnterPc{0U};
inline std::atomic<uint32_t> gCtrFastCritSecEnterLockTargetPc{0U};
inline std::atomic<uint32_t> gCtrFastCritSecLeavePc{0U};
inline std::atomic<uint32_t> gCtrFastCritSecLeaveUnlockTargetPc{0U};
} // namespace detail

inline void SetCtrFastCritSecTargets(const CtrFastCritSecTargets& targets) noexcept {
    detail::gCtrFastCritSecEnterPc.store(targets.EnterPc, std::memory_order_relaxed);
    detail::gCtrFastCritSecEnterLockTargetPc.store(targets.EnterLockTargetPc, std::memory_order_relaxed);
    detail::gCtrFastCritSecLeavePc.store(targets.LeavePc, std::memory_order_relaxed);
    detail::gCtrFastCritSecLeaveUnlockTargetPc.store(targets.LeaveUnlockTargetPc, std::memory_order_relaxed);
}

[[nodiscard]] inline CtrFastCritSecTargets GetCtrFastCritSecTargets() noexcept {
    return {
        detail::gCtrFastCritSecEnterPc.load(std::memory_order_relaxed),
        detail::gCtrFastCritSecEnterLockTargetPc.load(std::memory_order_relaxed),
        detail::gCtrFastCritSecLeavePc.load(std::memory_order_relaxed),
        detail::gCtrFastCritSecLeaveUnlockTargetPc.load(std::memory_order_relaxed),
    };
}

struct CtrFastThumbTargets {
    uint32_t CxaGuardAcquirePc = 0U;
    uint32_t AeabiVecCtorNoCookieNoDtorPc = 0U;
    uint32_t AeabiVecDtorPc = 0U;
    uint32_t ThumbVsnprintfPc = 0U;
    uint32_t ThumbVswprintfPc = 0U;
    uint32_t ThumbMbrlenPc = 0U;
    uint32_t ThumbMbrtowcPc = 0U;
    uint32_t ThumbLcCtypePtrAddr = 0U;
};

namespace detail {
inline std::atomic<uint32_t> gCtrFastCxaGuardAcquirePc{0U};
inline std::atomic<uint32_t> gCtrFastAeabiVecCtorPc{0U};
inline std::atomic<uint32_t> gCtrFastAeabiVecDtorPc{0U};
inline std::atomic<uint32_t> gCtrFastThumbVsnprintfPc{0U};
inline std::atomic<uint32_t> gCtrFastThumbVswprintfPc{0U};
inline std::atomic<uint32_t> gCtrFastThumbMbrlenPc{0U};
inline std::atomic<uint32_t> gCtrFastThumbMbrtowcPc{0U};
inline std::atomic<uint32_t> gCtrFastThumbLcCtypePtrAddr{0U};
} // namespace detail

inline void SetCtrFastThumbTargets(const CtrFastThumbTargets& targets) noexcept {
    detail::gCtrFastCxaGuardAcquirePc.store(targets.CxaGuardAcquirePc, std::memory_order_relaxed);
    detail::gCtrFastAeabiVecCtorPc.store(targets.AeabiVecCtorNoCookieNoDtorPc, std::memory_order_relaxed);
    detail::gCtrFastAeabiVecDtorPc.store(targets.AeabiVecDtorPc, std::memory_order_relaxed);
    detail::gCtrFastThumbVsnprintfPc.store(targets.ThumbVsnprintfPc, std::memory_order_relaxed);
    detail::gCtrFastThumbVswprintfPc.store(targets.ThumbVswprintfPc, std::memory_order_relaxed);
    detail::gCtrFastThumbMbrlenPc.store(targets.ThumbMbrlenPc, std::memory_order_relaxed);
    detail::gCtrFastThumbMbrtowcPc.store(targets.ThumbMbrtowcPc, std::memory_order_relaxed);
    detail::gCtrFastThumbLcCtypePtrAddr.store(targets.ThumbLcCtypePtrAddr, std::memory_order_relaxed);
}

[[nodiscard]] inline CtrFastThumbTargets GetCtrFastThumbTargets() noexcept {
    return {
        detail::gCtrFastCxaGuardAcquirePc.load(std::memory_order_relaxed),
        detail::gCtrFastAeabiVecCtorPc.load(std::memory_order_relaxed),
        detail::gCtrFastAeabiVecDtorPc.load(std::memory_order_relaxed),
        detail::gCtrFastThumbVsnprintfPc.load(std::memory_order_relaxed),
        detail::gCtrFastThumbVswprintfPc.load(std::memory_order_relaxed),
        detail::gCtrFastThumbMbrlenPc.load(std::memory_order_relaxed),
        detail::gCtrFastThumbMbrtowcPc.load(std::memory_order_relaxed),
        detail::gCtrFastThumbLcCtypePtrAddr.load(std::memory_order_relaxed),
    };
}

// Callback registered by the active AOT plugin runtime so array ctor/dtor
// Thumb CRT fast-ABI HLEs can run ARM element constructors/destructors
// directly inside the AOT loop without exiting to the Thumb interpreter.
using CtrFastNestedLoopFn = bool (*)(void* guest,
                                     void* context,
                                     void* state,
                                     uint32_t targetPc,
                                     uint32_t stopPc,
                                     uint32_t* outFlowKind,
                                     uint32_t* outFlowPc,
                                     uint32_t* outFlowDetail) noexcept;

namespace detail {
inline std::atomic<CtrFastNestedLoopFn> gCtrFastNestedLoopRunner{nullptr};
} // namespace detail

inline void SetCtrFastNestedLoopRunner(CtrFastNestedLoopFn runner) noexcept {
    detail::gCtrFastNestedLoopRunner.store(runner, std::memory_order_release);
}

[[nodiscard]] inline CtrFastNestedLoopFn GetCtrFastNestedLoopRunner() noexcept {
    return detail::gCtrFastNestedLoopRunner.load(std::memory_order_acquire);
}

[[nodiscard]] inline bool ExecuteCtrFastVec3Scale(NativeA32Memory& memory,
                                                  uint32_t outAddr,
                                                  uint32_t aAddr,
                                                  uint32_t scaleBits,
                                                  uint32_t& outFaultAddress) noexcept {
    float a[3]{};
    for (uint32_t i = 0U; i < 3U; ++i) {
        uint32_t bits = 0U;
        if (!memory.ReadFast<uint32_t>(aAddr + i * 4U, &bits)) {
            outFaultAddress = aAddr + i * 4U;
            return false;
        }
        std::memcpy(&a[i], &bits, sizeof(float));
    }
    float scale = 0.0F;
    std::memcpy(&scale, &scaleBits, sizeof(float));
    uint32_t outWords[3]{};
    for (uint32_t i = 0U; i < 3U; ++i) {
        const float r = a[i] * scale;
        std::memcpy(&outWords[i], &r, sizeof(float));
    }
    if (!memory.WriteWordsFast(outAddr, outWords, 3U)) {
        for (uint32_t i = 0U; i < 3U; ++i) {
            if (!memory.WriteFast<uint32_t>(outAddr + i * 4U, outWords[i])) {
                outFaultAddress = outAddr + i * 4U;
                return false;
            }
        }
    }
    return true;
}

[[nodiscard]] inline bool ExecuteCtrFastVec3Normalize(NativeA32Memory& memory,
                                                      uint32_t vecAddr,
                                                      uint32_t& outLenBits,
                                                      uint32_t& outFaultAddress) noexcept {
    float v[3]{};
    for (uint32_t i = 0U; i < 3U; ++i) {
        uint32_t bits = 0U;
        if (!memory.ReadFast<uint32_t>(vecAddr + i * 4U, &bits)) {
            outFaultAddress = vecAddr + i * 4U;
            return false;
        }
        std::memcpy(&v[i], &bits, sizeof(float));
    }
    const float xx = v[0] * v[0];
    const float yy = v[1] * v[1];
    const float zz = v[2] * v[2];
    const float lenSq = (xx + yy) + zz;
    const float len = std::sqrt(lenSq);
    std::memcpy(&outLenBits, &len, sizeof(float));
    if (!(len > 0.0F)) {
        return true;
    }
    const float inv = 1.0F / len;
    uint32_t outWords[3]{};
    for (uint32_t i = 0U; i < 3U; ++i) {
        const float r = v[i] * inv;
        std::memcpy(&outWords[i], &r, sizeof(float));
    }
    if (!memory.WriteWordsFast(vecAddr, outWords, 3U)) {
        for (uint32_t i = 0U; i < 3U; ++i) {
            if (!memory.WriteFast<uint32_t>(vecAddr + i * 4U, outWords[i])) {
                outFaultAddress = vecAddr + i * 4U;
                return false;
            }
        }
    }
    return true;
}

[[nodiscard]] inline bool ExecuteCtrFastVec3DivScalar(NativeA32Memory& memory,
                                                      uint32_t outAddr,
                                                      uint32_t aAddr,
                                                      uint32_t scaleBits,
                                                      uint32_t& outFaultAddress) noexcept {
    float a[3]{};
    for (uint32_t i = 0U; i < 3U; ++i) {
        uint32_t bits = 0U;
        if (!memory.ReadFast<uint32_t>(aAddr + i * 4U, &bits)) {
            outFaultAddress = aAddr + i * 4U;
            return false;
        }
        std::memcpy(&a[i], &bits, sizeof(float));
    }
    float scale = 0.0F;
    std::memcpy(&scale, &scaleBits, sizeof(float));
    const float inv = 1.0F / scale;
    uint32_t outWords[3]{};
    for (uint32_t i = 0U; i < 3U; ++i) {
        const float r = a[i] * inv;
        std::memcpy(&outWords[i], &r, sizeof(float));
    }
    if (!memory.WriteWordsFast(outAddr, outWords, 3U)) {
        for (uint32_t i = 0U; i < 3U; ++i) {
            if (!memory.WriteFast<uint32_t>(outAddr + i * 4U, outWords[i])) {
                outFaultAddress = outAddr + i * 4U;
                return false;
            }
        }
    }
    return true;
}

[[nodiscard]] inline bool ExecuteCtrFastVec3MulAdd(NativeA32Memory& memory,
                                                   uint32_t outAddr,
                                                   uint32_t aAddr,
                                                   uint32_t bAddr,
                                                   uint32_t scaleBits,
                                                   uint32_t& outFaultAddress) noexcept {
    float a[3]{};
    float b[3]{};
    for (uint32_t i = 0U; i < 3U; ++i) {
        uint32_t bits = 0U;
        if (!memory.ReadFast<uint32_t>(aAddr + i * 4U, &bits)) {
            outFaultAddress = aAddr + i * 4U;
            return false;
        }
        std::memcpy(&a[i], &bits, sizeof(float));
    }
    for (uint32_t i = 0U; i < 3U; ++i) {
        uint32_t bits = 0U;
        if (!memory.ReadFast<uint32_t>(bAddr + i * 4U, &bits)) {
            outFaultAddress = bAddr + i * 4U;
            return false;
        }
        std::memcpy(&b[i], &bits, sizeof(float));
    }
    float scale = 0.0F;
    std::memcpy(&scale, &scaleBits, sizeof(float));
    uint32_t outWords[3]{};
    for (uint32_t i = 0U; i < 3U; ++i) {
        const float prod = a[i] * scale;
        const float r = b[i] + prod;
        std::memcpy(&outWords[i], &r, sizeof(float));
    }
    if (!memory.WriteWordsFast(outAddr, outWords, 3U)) {
        for (uint32_t i = 0U; i < 3U; ++i) {
            if (!memory.WriteFast<uint32_t>(outAddr + i * 4U, outWords[i])) {
                outFaultAddress = outAddr + i * 4U;
                return false;
            }
        }
    }
    return true;
}

[[nodiscard]] inline bool ExecuteCtrFastVec3Cross(NativeA32Memory& memory,
                                                  uint32_t outAddr,
                                                  uint32_t aAddr,
                                                  uint32_t bAddr,
                                                  uint32_t& outFaultAddress) noexcept {
    float a[3]{};
    float b[3]{};
    for (uint32_t i = 0U; i < 3U; ++i) {
        uint32_t bits = 0U;
        if (!memory.ReadFast<uint32_t>(aAddr + i * 4U, &bits)) {
            outFaultAddress = aAddr + i * 4U;
            return false;
        }
        std::memcpy(&a[i], &bits, sizeof(float));
    }
    for (uint32_t i = 0U; i < 3U; ++i) {
        uint32_t bits = 0U;
        if (!memory.ReadFast<uint32_t>(bAddr + i * 4U, &bits)) {
            outFaultAddress = bAddr + i * 4U;
            return false;
        }
        std::memcpy(&b[i], &bits, sizeof(float));
    }
    const float p0 = a[1] * b[2];
    const float p1 = a[2] * b[0];
    const float p2 = a[0] * b[1];
    const float q0 = a[2] * b[1];
    const float q1 = a[0] * b[2];
    const float q2 = a[1] * b[0];
    const float out[3] = {p0 - q0, p1 - q1, p2 - q2};
    uint32_t outWords[3]{};
    for (uint32_t i = 0U; i < 3U; ++i) {
        std::memcpy(&outWords[i], &out[i], sizeof(float));
    }
    if (!memory.WriteWordsFast(outAddr, outWords, 3U)) {
        for (uint32_t i = 0U; i < 3U; ++i) {
            if (!memory.WriteFast<uint32_t>(outAddr + i * 4U, outWords[i])) {
                outFaultAddress = outAddr + i * 4U;
                return false;
            }
        }
    }
    return true;
}

[[nodiscard]] inline bool ExecuteCtrFastMtx34Copy(NativeA32Memory& memory,
                                                  uint32_t dstAddr,
                                                  uint32_t srcAddr,
                                                  uint32_t& outFaultAddress) noexcept {
    if (dstAddr == srcAddr) {
        return true;
    }
    return memory.CopyGuestBytes(dstAddr, srcAddr, 48U, true, &outFaultAddress);
}

[[nodiscard]] inline bool ExecuteCtrFastMemcmp(const NativeA32Memory& memory,
                                               uint32_t aAddr,
                                               uint32_t bAddr,
                                               uint32_t count,
                                               int32_t& outCmp,
                                               uint32_t& outFaultAddress) noexcept {
    outCmp = 0;
    if (count == 0U) {
        return true;
    }
    uint32_t rem = count;
    uint32_t pa = aAddr;
    uint32_t pb = bAddr;
    while (rem > 0U) {
        const uint32_t aPageRem = 4096U - (pa & 4095U);
        const uint32_t bPageRem = 4096U - (pb & 4095U);
        const uint32_t chunk = std::min(rem, std::min(aPageRem, bPageRem));
        if (chunk >= 2U && memory.SpanOnFastReadPage(pa, chunk) &&
            memory.SpanOnFastReadPage(pb, chunk)) {
            const auto va = memory.SynchronousReadView(pa, chunk);
            const auto vb = memory.SynchronousReadView(pb, chunk);
            if (va.size() == chunk && vb.size() == chunk) {
                const uint8_t* da = va.data();
                const uint8_t* db = vb.data();
                if (std::memcmp(da, db, chunk) != 0) {
                    for (uint32_t i = 0U; i < chunk; ++i) {
                        if (da[i] != db[i]) {
                            outCmp = static_cast<int32_t>(da[i]) - static_cast<int32_t>(db[i]);
                            return true;
                        }
                    }
                }
                pa += chunk;
                pb += chunk;
                rem -= chunk;
                continue;
            }
        }
        uint8_t ba = 0U;
        if (!memory.ReadFast<uint8_t>(pa, &ba)) {
            outFaultAddress = pa;
            return false;
        }
        uint8_t bb = 0U;
        if (!memory.ReadFast<uint8_t>(pb, &bb)) {
            outFaultAddress = pb;
            return false;
        }
        if (ba != bb) {
            outCmp = static_cast<int32_t>(ba) - static_cast<int32_t>(bb);
            return true;
        }
        ++pa;
        ++pb;
        --rem;
    }
    return true;
}

[[nodiscard]] inline bool ExecuteCtrFastWcslen(const NativeA32Memory& memory,
                                               uint32_t srcAddr,
                                               uint32_t& outLen,
                                               uint32_t& outFaultAddress) noexcept {
    uint32_t len = 0U;
    uint32_t p = srcAddr;
    while (true) {
        const uint32_t pageRem = 4096U - (p & 4095U);
        if (pageRem >= 2U && memory.SpanOnFastReadPage(p, pageRem)) {
            const auto view = memory.SynchronousReadView(p, pageRem);
            if (view.size() == pageRem) {
                const uint32_t units = pageRem / 2U;
                const uint8_t* bytes = view.data();
                for (uint32_t i = 0U; i < units; ++i) {
                    uint16_t ch = 0U;
                    std::memcpy(&ch, bytes + i * 2U, sizeof(ch));
                    if (ch == 0U) {
                        outLen = len + i;
                        return true;
                    }
                }
                len += units;
                p += units * 2U;
                continue;
            }
        }
        uint16_t ch = 0U;
        if (!memory.ReadFast<uint16_t>(p, &ch)) {
            outFaultAddress = p;
            return false;
        }
        if (ch == 0U) {
            outLen = len;
            return true;
        }
        ++len;
        p += 2U;
    }
}

[[nodiscard]] inline bool ExecuteCtrFastWcsncmp(const NativeA32Memory& memory,
                                                uint32_t aAddr,
                                                uint32_t bAddr,
                                                uint32_t maxUnits,
                                                int32_t& outCmp,
                                                uint32_t& outFaultAddress) noexcept {
    outCmp = 0;
    uint32_t rem = maxUnits;
    uint32_t pa = aAddr;
    uint32_t pb = bAddr;
    while (rem > 0U) {
        const uint32_t aUnits = (4096U - (pa & 4095U)) / 2U;
        const uint32_t bUnits = (4096U - (pb & 4095U)) / 2U;
        const uint32_t chunkUnits = std::min(rem, std::min(aUnits, bUnits));
        const uint32_t chunkBytes = chunkUnits * 2U;
        if (chunkUnits >= 2U && memory.SpanOnFastReadPage(pa, chunkBytes) &&
            memory.SpanOnFastReadPage(pb, chunkBytes)) {
            const auto va = memory.SynchronousReadView(pa, chunkBytes);
            const auto vb = memory.SynchronousReadView(pb, chunkBytes);
            if (va.size() == chunkBytes && vb.size() == chunkBytes) {
                const uint8_t* da = va.data();
                const uint8_t* db = vb.data();
                for (uint32_t i = 0U; i < chunkUnits; ++i) {
                    uint16_t ca = 0U;
                    uint16_t cb = 0U;
                    std::memcpy(&ca, da + i * 2U, sizeof(ca));
                    std::memcpy(&cb, db + i * 2U, sizeof(cb));
                    if (ca == 0U || ca != cb) {
                        outCmp = static_cast<int32_t>(ca) - static_cast<int32_t>(cb);
                        return true;
                    }
                }
                pa += chunkBytes;
                pb += chunkBytes;
                rem -= chunkUnits;
                continue;
            }
        }
        uint16_t ca = 0U;
        if (!memory.ReadFast<uint16_t>(pa, &ca)) {
            outFaultAddress = pa;
            return false;
        }
        uint16_t cb = 0U;
        if (!memory.ReadFast<uint16_t>(pb, &cb)) {
            outFaultAddress = pb;
            return false;
        }
        if (ca == 0U || ca != cb) {
            outCmp = static_cast<int32_t>(ca) - static_cast<int32_t>(cb);
            return true;
        }
        pa += 2U;
        pb += 2U;
        --rem;
    }
    return true;
}

[[nodiscard]] inline bool ExecuteCtrFastMtx33Copy(NativeA32Memory& memory,
                                                  uint32_t dstAddr,
                                                  uint32_t srcAddr,
                                                  uint32_t& outFaultAddress) noexcept {
    if (dstAddr == srcAddr) {
        return true;
    }
    uint32_t words[9]{};
    if (!memory.ReadWordsFast(srcAddr, words, 9U)) {
        for (uint32_t i = 0U; i < 9U; ++i) {
            const uint32_t cur = srcAddr + i * 4U;
            if (!memory.ReadFast<uint32_t>(cur, &words[i])) {
                outFaultAddress = cur;
                return false;
            }
        }
    }
    if (!memory.WriteWordsFast(dstAddr, words, 9U)) {
        for (uint32_t i = 0U; i < 9U; ++i) {
            const uint32_t cur = dstAddr + i * 4U;
            if (!memory.WriteFast<uint32_t>(cur, words[i])) {
                outFaultAddress = cur;
                return false;
            }
        }
    }
    return true;
}

[[nodiscard]] inline bool ExecuteCtrFastMtx34FromMtx33Vec3(NativeA32Memory& memory,
                                                           uint32_t outAddr,
                                                           uint32_t mtx33Addr,
                                                           uint32_t vec3Addr,
                                                           uint32_t& outFaultAddress) noexcept {
    uint32_t m[9]{};
    uint32_t v[3]{};
    if (!memory.ReadWordsFast(mtx33Addr, m, 9U)) {
        for (uint32_t i = 0U; i < 9U; ++i) {
            const uint32_t cur = mtx33Addr + i * 4U;
            if (!memory.ReadFast<uint32_t>(cur, &m[i])) {
                outFaultAddress = cur;
                return false;
            }
        }
    }
    if (!memory.ReadWordsFast(vec3Addr, v, 3U)) {
        for (uint32_t i = 0U; i < 3U; ++i) {
            const uint32_t cur = vec3Addr + i * 4U;
            if (!memory.ReadFast<uint32_t>(cur, &v[i])) {
                outFaultAddress = cur;
                return false;
            }
        }
    }
    const uint32_t out[12]{
        m[0], m[1], m[2], v[0],
        m[3], m[4], m[5], v[1],
        m[6], m[7], m[8], v[2],
    };
    if (!memory.WriteWordsFast(outAddr, out, 12U)) {
        for (uint32_t i = 0U; i < 12U; ++i) {
            const uint32_t cur = outAddr + i * 4U;
            if (!memory.WriteFast<uint32_t>(cur, out[i])) {
                outFaultAddress = cur;
                return false;
            }
        }
    }
    return true;
}

[[nodiscard]] inline bool ExecuteCtrFastMtx33Mult(NativeA32Memory& memory,
                                                  uint32_t outAddr,
                                                  uint32_t aAddr,
                                                  uint32_t bAddr,
                                                  uint32_t& outFaultAddress) noexcept {
    float a[9]{};
    float b[9]{};
    if (!detail::ReadGuestFloats(memory, aAddr, a, 9U, outFaultAddress) ||
        !detail::ReadGuestFloats(memory, bAddr, b, 9U, outFaultAddress)) {
        return false;
    }
    float res[9]{};
    for (uint32_t row = 0U; row < 3U; ++row) {
        const float a0 = a[row * 3U + 0U];
        const float a1 = a[row * 3U + 1U];
        const float a2 = a[row * 3U + 2U];
        for (uint32_t col = 0U; col < 3U; ++col) {
            float acc = detail::NonFusedMul(b[0U * 3U + col], a0);
            acc = detail::NonFusedMla(acc, b[1U * 3U + col], a1);
            acc = detail::NonFusedMla(acc, b[2U * 3U + col], a2);
            res[row * 3U + col] = acc;
        }
    }
    return detail::WriteGuestFloats(memory, outAddr, res, 9U, outFaultAddress);
}

[[nodiscard]] inline bool ExecuteCtrFastListNodeInsertFront(NativeA32Memory& memory,
                                                            uint32_t thisAddr,
                                                            uint32_t nodeAddr,
                                                            uint32_t& outFaultAddress) noexcept {
    uint32_t prev = 0U;
    if (!memory.ReadFast<uint32_t>(thisAddr, &prev)) {
        outFaultAddress = thisAddr;
        return false;
    }
    if (!memory.WriteFast<uint32_t>(thisAddr, nodeAddr)) {
        outFaultAddress = thisAddr;
        return false;
    }
    if (!memory.WriteFast<uint32_t>(nodeAddr + 4U, thisAddr)) {
        outFaultAddress = nodeAddr + 4U;
        return false;
    }
    if (!memory.WriteFast<uint32_t>(nodeAddr, prev)) {
        outFaultAddress = nodeAddr;
        return false;
    }
    if (prev != 0U) {
        if (!memory.WriteFast<uint32_t>(prev + 4U, nodeAddr)) {
            outFaultAddress = prev + 4U;
            return false;
        }
    }
    return true;
}

[[nodiscard]] inline bool ExecuteCtrFastListNodeErase(NativeA32Memory& memory,
                                                      uint32_t thisAddr,
                                                      uint32_t& outFaultAddress) noexcept {
    uint32_t prev = 0U;
    if (!memory.ReadFast<uint32_t>(thisAddr, &prev)) {
        outFaultAddress = thisAddr;
        return false;
    }
    if (prev != 0U) {
        uint32_t next0 = 0U;
        if (!memory.ReadFast<uint32_t>(thisAddr + 4U, &next0)) {
            outFaultAddress = thisAddr + 4U;
            return false;
        }
        if (!memory.WriteFast<uint32_t>(prev + 4U, next0)) {
            outFaultAddress = prev + 4U;
            return false;
        }
    }
    uint32_t next = 0U;
    if (!memory.ReadFast<uint32_t>(thisAddr + 4U, &next)) {
        outFaultAddress = thisAddr + 4U;
        return false;
    }
    if (next != 0U) {
        uint32_t prev0 = 0U;
        if (!memory.ReadFast<uint32_t>(thisAddr, &prev0)) {
            outFaultAddress = thisAddr;
            return false;
        }
        if (!memory.WriteFast<uint32_t>(next, prev0)) {
            outFaultAddress = next;
            return false;
        }
    }
    if (!memory.WriteFast<uint32_t>(thisAddr + 4U, 0U)) {
        outFaultAddress = thisAddr + 4U;
        return false;
    }
    if (!memory.WriteFast<uint32_t>(thisAddr, 0U)) {
        outFaultAddress = thisAddr;
        return false;
    }
    return true;
}

[[nodiscard]] inline bool ExecuteCtrFastPtrArraySetBuffer(NativeA32Memory& memory,
                                                          uint32_t thisAddr,
                                                          uint32_t maxCount,
                                                          uint32_t bufAddr,
                                                          uint32_t& outFaultAddress) noexcept {
    if (static_cast<int32_t>(maxCount) <= 0 || bufAddr == 0U) {
        return true;
    }
    const uint32_t words[3]{0U, maxCount, bufAddr};
    if (!memory.WriteWordsFast(thisAddr, words, 3U)) {
        for (uint32_t i = 0U; i < 3U; ++i) {
            const uint32_t cur = thisAddr + i * 4U;
            if (!memory.WriteFast<uint32_t>(cur, words[i])) {
                outFaultAddress = cur;
                return false;
            }
        }
    }
    return true;
}

[[nodiscard]] inline bool ExecuteCtrFastAtanIdxCore(const NativeA32Memory& memory,
                                                    uint32_t tableAddr,
                                                    uint32_t xBits,
                                                    uint32_t& outAngle,
                                                    uint32_t& outFaultAddress) noexcept {
    float x = 0.0F;
    std::memcpy(&x, &xBits, sizeof(float));
    const float scaled = detail::NonFusedMul(x, 128.0F);
    uint32_t idx = 0U;
#if defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
    __asm__("fcvtzu %w0, %s1" : "=r"(idx) : "w"(scaled));
#else
    if (scaled > 0.0F) {
        idx = (scaled >= 4294967296.0F) ? 0xFFFFFFFFU : static_cast<uint32_t>(scaled);
    }
#endif
    const uint32_t entryAddr = tableAddr + (idx << 3U);
    uint32_t base = 0U;
    uint32_t deltaBits = 0U;
    if (!memory.ReadFast<uint32_t>(entryAddr, &base)) {
        outFaultAddress = entryAddr;
        return false;
    }
    if (!memory.ReadFast<uint32_t>(entryAddr + 4U, &deltaBits)) {
        outFaultAddress = entryAddr + 4U;
        return false;
    }
    float delta = 0.0F;
    std::memcpy(&delta, &deltaBits, sizeof(float));
    const float frac = scaled - static_cast<float>(idx);
    const float prod = detail::NonFusedMul(delta, frac);
    int32_t interp = 0;
#if defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
    __asm__("fcvtzs %w0, %s1" : "=r"(interp) : "w"(prod));
#else
    if (prod == prod) {
        if (prod >= 2147483648.0F) {
            interp = 0x7FFFFFFF;
        } else if (prod <= -2147483648.0F) {
            interp = static_cast<int32_t>(0x80000000U);
        } else {
            interp = static_cast<int32_t>(prod);
        }
    }
#endif
    outAngle = base + static_cast<uint32_t>(interp);
    return true;
}

[[nodiscard]] inline bool ExecuteCtrFastSinCosIdx(NativeA32Memory& memory,
                                                  uint32_t tableAddr,
                                                  uint32_t outSinAddr,
                                                  uint32_t outCosAddr,
                                                  uint32_t angle,
                                                  uint32_t& outFaultAddress) noexcept {
    const uint32_t low = angle & 0x00FFFFFFU;
    const uint32_t idx = angle >> 24U;
    const uint32_t entryAddr = tableAddr + (idx << 4U);
    float entry[4]{};
    if (!detail::ReadGuestFloats(memory, entryAddr, entry, 4U, outFaultAddress)) {
        return false;
    }
    constexpr float kInv24 = 1.0F / 16777216.0F; // 0x33800000
    const float frac = detail::NonFusedMul(static_cast<float>(low), kInv24);
    const float sinVal = detail::NonFusedMla(entry[0], entry[1], frac);
    const float cosVal = detail::NonFusedMla(entry[2], entry[3], frac);
    uint32_t sinBits = 0U;
    uint32_t cosBits = 0U;
    std::memcpy(&sinBits, &sinVal, sizeof(float));
    std::memcpy(&cosBits, &cosVal, sizeof(float));
    if (!memory.WriteFast<uint32_t>(outSinAddr, sinBits)) {
        outFaultAddress = outSinAddr;
        return false;
    }
    if (!memory.WriteFast<uint32_t>(outCosAddr, cosBits)) {
        outFaultAddress = outCosAddr;
        return false;
    }
    return true;
}

// Host-native C99 vsnprintf(dst, size, fmt, va_list) for RVCT ARM32 EABI.
// Returns false without modifying guest `dst` if any format specifier is
// unsupported or any guest pointer is unreadable, so the caller can fall back
// cleanly to the guest Thumb routine.
[[nodiscard]] inline bool ExecuteCtrFastVsnprintf(NativeA32Memory& memory,
                                                  uint32_t dstAddr,
                                                  uint32_t dstSize,
                                                  uint32_t fmtAddr,
                                                  uint32_t vaPtr,
                                                  uint32_t& outReturnLen) noexcept {
    constexpr size_t kMaxFmtLen = 1024U;
    constexpr size_t kMaxOutLen = 2048U;
    constexpr size_t kMaxStrArgLen = 1024U;
    if (fmtAddr == 0U || (dstSize != 0U && dstAddr == 0U)) {
        return false;
    }
    char fmtBuf[kMaxFmtLen + 1U];
    size_t fmtLen = 0U;
    while (fmtLen < kMaxFmtLen) {
        uint8_t ch = 0U;
        if (!memory.ReadFast<uint8_t>(fmtAddr + static_cast<uint32_t>(fmtLen), &ch)) {
            return false;
        }
        fmtBuf[fmtLen] = static_cast<char>(ch);
        if (ch == 0U) {
            break;
        }
        ++fmtLen;
    }
    if (fmtLen >= kMaxFmtLen) {
        return false;
    }

    auto readVa32 = [&](uint32_t& out) noexcept -> bool {
        if ((vaPtr & 3U) != 0U || vaPtr == 0U) {
            return false;
        }
        if (!memory.ReadFast<uint32_t>(vaPtr, &out)) {
            return false;
        }
        vaPtr += 4U;
        return true;
    };
    auto readVa64 = [&](uint64_t& out) noexcept -> bool {
        if ((vaPtr & 3U) != 0U || vaPtr == 0U) {
            return false;
        }
        vaPtr = (vaPtr + 7U) & ~7U;
        uint32_t lo = 0U;
        uint32_t hi = 0U;
        if (!memory.ReadFast<uint32_t>(vaPtr, &lo) || !memory.ReadFast<uint32_t>(vaPtr + 4U, &hi)) {
            return false;
        }
        vaPtr += 8U;
        out = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32U);
        return true;
    };

    char outBuf[kMaxOutLen];
    size_t outLen = 0U;
    const auto appendBytes = [&](const char* src, size_t n) noexcept -> bool {
        if (n > kMaxOutLen - outLen) {
            return false;
        }
        if (n != 0U) {
            std::memcpy(outBuf + outLen, src, n);
            outLen += n;
        }
        return true;
    };

    size_t pos = 0U;
    while (pos < fmtLen) {
        const size_t litStart = pos;
        while (pos < fmtLen && fmtBuf[pos] != '%') {
            ++pos;
        }
        if (pos > litStart && !appendBytes(fmtBuf + litStart, pos - litStart)) {
            return false;
        }
        if (pos >= fmtLen) {
            break;
        }
        ++pos; // skip '%'
        if (pos >= fmtLen) {
            return false;
        }
        if (fmtBuf[pos] == '%') {
            if (!appendBytes("%", 1U)) {
                return false;
            }
            ++pos;
            continue;
        }

        // Parse flags.
        char spec[64];
        size_t sp = 0U;
        spec[sp++] = '%';
        while (pos < fmtLen && (fmtBuf[pos] == '-' || fmtBuf[pos] == '+' ||
                                fmtBuf[pos] == ' ' || fmtBuf[pos] == '#' || fmtBuf[pos] == '0')) {
            if (sp >= 16U) {
                return false;
            }
            spec[sp++] = fmtBuf[pos++];
        }

        // Parse width.
        bool hasWidth = false;
        int32_t dynWidth = 0;
        if (pos < fmtLen && fmtBuf[pos] == '*') {
            uint32_t rawW = 0U;
            if (!readVa32(rawW)) {
                return false;
            }
            dynWidth = static_cast<int32_t>(rawW);
            hasWidth = true;
            ++pos;
            if (sp + 2U >= sizeof(spec)) {
                return false;
            }
            spec[sp++] = '*';
        } else {
            while (pos < fmtLen && fmtBuf[pos] >= '0' && fmtBuf[pos] <= '9') {
                if (sp + 2U >= sizeof(spec)) {
                    return false;
                }
                spec[sp++] = fmtBuf[pos++];
            }
        }

        // Parse precision.
        bool hasDynPrec = false;
        int32_t dynPrec = 0;
        bool hasStaticPrec = false;
        int32_t staticPrec = 0;
        if (pos < fmtLen && fmtBuf[pos] == '.') {
            ++pos;
            if (sp + 2U >= sizeof(spec)) {
                return false;
            }
            spec[sp++] = '.';
            if (pos < fmtLen && fmtBuf[pos] == '*') {
                uint32_t rawP = 0U;
                if (!readVa32(rawP)) {
                    return false;
                }
                dynPrec = static_cast<int32_t>(rawP);
                hasDynPrec = true;
                ++pos;
                if (sp + 2U >= sizeof(spec)) {
                    return false;
                }
                spec[sp++] = '*';
            } else {
                hasStaticPrec = true;
                while (pos < fmtLen && fmtBuf[pos] >= '0' && fmtBuf[pos] <= '9') {
                    if (sp + 2U >= sizeof(spec)) {
                        return false;
                    }
                    if (staticPrec < 100000) {
                        staticPrec = staticPrec * 10 + (fmtBuf[pos] - '0');
                    }
                    spec[sp++] = fmtBuf[pos++];
                }
            }
        }

        // Parse length modifier (ARM32: int=long=size_t=ptrdiff_t=32-bit; long long/intmax_t=64-bit).
        enum class LenMod : uint8_t { None, Hh, H, L, Ll };
        LenMod lenMod = LenMod::None;
        if (pos < fmtLen) {
            if (fmtBuf[pos] == 'h') {
                ++pos;
                if (pos < fmtLen && fmtBuf[pos] == 'h') {
                    lenMod = LenMod::Hh;
                    ++pos;
                } else {
                    lenMod = LenMod::H;
                }
            } else if (fmtBuf[pos] == 'l') {
                ++pos;
                if (pos < fmtLen && fmtBuf[pos] == 'l') {
                    lenMod = LenMod::Ll;
                    ++pos;
                } else {
                    lenMod = LenMod::L;
                }
            } else if (fmtBuf[pos] == 'z' || fmtBuf[pos] == 't') {
                ++pos;
                lenMod = LenMod::None; // 32-bit on ARM32
            } else if (fmtBuf[pos] == 'j') {
                ++pos;
                lenMod = LenMod::Ll; // 64-bit on ARM32
            }
        }
        if (pos >= fmtLen) {
            return false;
        }
        const char conv = fmtBuf[pos++];

        auto runHostSnprintf = [&](auto value) noexcept -> bool {
            char tmp[256];
            int n = -1;
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wformat-nonliteral"
#endif
            if (hasWidth && hasDynPrec) {
                n = std::snprintf(tmp, sizeof(tmp), spec, dynWidth, dynPrec, value);
            } else if (hasWidth) {
                n = std::snprintf(tmp, sizeof(tmp), spec, dynWidth, value);
            } else if (hasDynPrec) {
                n = std::snprintf(tmp, sizeof(tmp), spec, dynPrec, value);
            } else {
                n = std::snprintf(tmp, sizeof(tmp), spec, value);
            }
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif
            if (n < 0 || static_cast<size_t>(n) >= sizeof(tmp)) {
                return false;
            }
            return appendBytes(tmp, static_cast<size_t>(n));
        };

        if (conv == 's') {
            if (lenMod != LenMod::None) {
                return false; // %ls: fallback
            }
            uint32_t strAddr = 0U;
            if (!readVa32(strAddr) || strAddr == 0U) {
                return false;
            }
            size_t maxRead = kMaxStrArgLen;
            if (hasDynPrec && dynPrec >= 0) {
                maxRead = std::min<size_t>(maxRead, static_cast<size_t>(dynPrec));
            } else if (hasStaticPrec) {
                maxRead = std::min<size_t>(maxRead, static_cast<size_t>(staticPrec));
            }
            char argStr[kMaxStrArgLen + 1U];
            size_t argLen = 0U;
            while (argLen < maxRead) {
                uint8_t ch = 0U;
                if (!memory.ReadFast<uint8_t>(strAddr + static_cast<uint32_t>(argLen), &ch)) {
                    return false;
                }
                if (ch == 0U) {
                    break;
                }
                argStr[argLen++] = static_cast<char>(ch);
            }
            if (argLen == kMaxStrArgLen && !(hasStaticPrec || (hasDynPrec && dynPrec >= 0))) {
                return false;
            }
            argStr[argLen] = '\0';
            // Fast path for plain "%s" (most common in resource path builders).
            if (sp == 1U) {
                if (!appendBytes(argStr, argLen)) {
                    return false;
                }
            } else {
                if (sp + 2U >= sizeof(spec)) {
                    return false;
                }
                spec[sp++] = 's';
                spec[sp] = '\0';
                // Safe bounded formatting for padded/truncated %s.
                char tmp[kMaxStrArgLen + 128U];
                int n = -1;
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wformat-nonliteral"
#endif
                if (hasWidth && hasDynPrec) {
                    n = std::snprintf(tmp, sizeof(tmp), spec, dynWidth, dynPrec, argStr);
                } else if (hasWidth) {
                    n = std::snprintf(tmp, sizeof(tmp), spec, dynWidth, argStr);
                } else if (hasDynPrec) {
                    n = std::snprintf(tmp, sizeof(tmp), spec, dynPrec, argStr);
                } else {
                    n = std::snprintf(tmp, sizeof(tmp), spec, argStr);
                }
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif
                if (n < 0 || static_cast<size_t>(n) >= sizeof(tmp)) {
                    return false;
                }
                if (!appendBytes(tmp, static_cast<size_t>(n))) {
                    return false;
                }
            }
        } else if (conv == 'c') {
            if (lenMod != LenMod::None) {
                return false; // %lc: fallback
            }
            uint32_t rawC = 0U;
            if (!readVa32(rawC)) {
                return false;
            }
            if (sp == 1U) {
                const char c = static_cast<char>(rawC & 0xFFU);
                if (!appendBytes(&c, 1U)) {
                    return false;
                }
            } else {
                if (sp + 2U >= sizeof(spec)) {
                    return false;
                }
                spec[sp++] = 'c';
                spec[sp] = '\0';
                if (!runHostSnprintf(static_cast<int>(rawC & 0xFFU))) {
                    return false;
                }
            }
        } else if (conv == 'd' || conv == 'i') {
            if (lenMod == LenMod::Ll) {
                uint64_t raw64 = 0U;
                if (!readVa64(raw64) || sp + 4U >= sizeof(spec)) {
                    return false;
                }
                spec[sp++] = 'l';
                spec[sp++] = 'l';
                spec[sp++] = conv;
                spec[sp] = '\0';
                if (!runHostSnprintf(static_cast<long long>(static_cast<int64_t>(raw64)))) {
                    return false;
                }
            } else {
                uint32_t raw32 = 0U;
                if (!readVa32(raw32) || sp + 3U >= sizeof(spec)) {
                    return false;
                }
                int32_t val = static_cast<int32_t>(raw32);
                if (lenMod == LenMod::Hh) {
                    val = static_cast<int8_t>(raw32);
                } else if (lenMod == LenMod::H) {
                    val = static_cast<int16_t>(raw32);
                }
                spec[sp++] = conv;
                spec[sp] = '\0';
                if (!runHostSnprintf(static_cast<int>(val))) {
                    return false;
                }
            }
        } else if (conv == 'u' || conv == 'x' || conv == 'X' || conv == 'o') {
            if (lenMod == LenMod::Ll) {
                uint64_t raw64 = 0U;
                if (!readVa64(raw64) || sp + 4U >= sizeof(spec)) {
                    return false;
                }
                spec[sp++] = 'l';
                spec[sp++] = 'l';
                spec[sp++] = conv;
                spec[sp] = '\0';
                if (!runHostSnprintf(static_cast<unsigned long long>(raw64))) {
                    return false;
                }
            } else {
                uint32_t raw32 = 0U;
                if (!readVa32(raw32) || sp + 3U >= sizeof(spec)) {
                    return false;
                }
                if (lenMod == LenMod::Hh) {
                    raw32 &= 0xFFU;
                } else if (lenMod == LenMod::H) {
                    raw32 &= 0xFFFFU;
                }
                spec[sp++] = conv;
                spec[sp] = '\0';
                if (!runHostSnprintf(static_cast<unsigned int>(raw32))) {
                    return false;
                }
            }
        } else if (conv == 'f' || conv == 'F' || conv == 'e' || conv == 'E' ||
                   conv == 'g' || conv == 'G') {
            if (lenMod != LenMod::None && lenMod != LenMod::L) {
                return false;
            }
            uint64_t raw64 = 0U;
            if (!readVa64(raw64) || sp + 3U >= sizeof(spec)) {
                return false;
            }
            double val = 0.0;
            std::memcpy(&val, &raw64, sizeof(val));
            if (!std::isfinite(val)) {
                return false; // let guest RVCT format inf/nan identically
            }
            spec[sp++] = conv;
            spec[sp] = '\0';
            if (!runHostSnprintf(val)) {
                return false;
            }
        } else {
            return false; // %n, %p, %a, etc.: exact guest Thumb fallback
        }
    }

    if (dstSize != 0U) {
        const size_t toWrite = std::min<size_t>(outLen, static_cast<size_t>(dstSize) - 1U);
        for (size_t i = 0U; i < toWrite; ++i) {
            if (!memory.WriteFast<uint8_t>(dstAddr + static_cast<uint32_t>(i),
                                           static_cast<uint8_t>(outBuf[i]))) {
                return false;
            }
        }
        if (!memory.WriteFast<uint8_t>(dstAddr + static_cast<uint32_t>(toWrite), 0U)) {
            return false;
        }
    }
    outReturnLen = static_cast<uint32_t>(outLen);
    detail::gCtrFastLibcStringCalls.store(
        detail::gCtrFastLibcStringCalls.load(std::memory_order_relaxed) + 1U,
        std::memory_order_relaxed);
    return true;
}

// Host-native C99 vswprintf(dst, count, fmt, va_list) for RVCT ARM32 UTF-16LE wchar_t.
// Returns false without modifying guest `dst` on unsupported specifiers or unreadable pointers.
[[nodiscard]] inline bool ExecuteCtrFastVswprintf(NativeA32Memory& memory,
                                                  uint32_t dstAddr,
                                                  uint32_t dstCount,
                                                  uint32_t fmtAddr,
                                                  uint32_t vaPtr,
                                                  uint32_t& outReturnLen) noexcept {
    constexpr size_t kMaxFmtLen = 1024U;
    constexpr size_t kMaxOutLen = 2048U;
    constexpr size_t kMaxStrArgLen = 1024U;
    if (fmtAddr == 0U || (dstCount != 0U && dstAddr == 0U)) {
        return false;
    }
    uint16_t fmtBuf[kMaxFmtLen + 1U];
    size_t fmtLen = 0U;
    while (fmtLen < kMaxFmtLen) {
        uint16_t ch = 0U;
        if (!memory.ReadFast<uint16_t>(fmtAddr + static_cast<uint32_t>(fmtLen * 2U), &ch)) {
            return false;
        }
        fmtBuf[fmtLen] = ch;
        if (ch == 0U) {
            break;
        }
        ++fmtLen;
    }
    if (fmtLen >= kMaxFmtLen) {
        return false;
    }

    auto readVa32 = [&](uint32_t& out) noexcept -> bool {
        if ((vaPtr & 3U) != 0U || vaPtr == 0U) {
            return false;
        }
        if (!memory.ReadFast<uint32_t>(vaPtr, &out)) {
            return false;
        }
        vaPtr += 4U;
        return true;
    };
    auto readVa64 = [&](uint64_t& out) noexcept -> bool {
        if ((vaPtr & 3U) != 0U || vaPtr == 0U) {
            return false;
        }
        vaPtr = (vaPtr + 7U) & ~7U;
        uint32_t lo = 0U;
        uint32_t hi = 0U;
        if (!memory.ReadFast<uint32_t>(vaPtr, &lo) || !memory.ReadFast<uint32_t>(vaPtr + 4U, &hi)) {
            return false;
        }
        vaPtr += 8U;
        out = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32U);
        return true;
    };

    uint16_t outBuf[kMaxOutLen];
    size_t outLen = 0U;
    const auto appendWide = [&](const uint16_t* src, size_t n) noexcept -> bool {
        if (n > kMaxOutLen - outLen) {
            return false;
        }
        if (n != 0U) {
            std::memcpy(outBuf + outLen, src, n * sizeof(uint16_t));
            outLen += n;
        }
        return true;
    };
    const auto appendAscii = [&](const char* src, size_t n) noexcept -> bool {
        if (n > kMaxOutLen - outLen) {
            return false;
        }
        for (size_t i = 0U; i < n; ++i) {
            outBuf[outLen++] = static_cast<uint8_t>(src[i]);
        }
        return true;
    };

    size_t pos = 0U;
    while (pos < fmtLen) {
        const size_t litStart = pos;
        while (pos < fmtLen && fmtBuf[pos] != static_cast<uint16_t>('%')) {
            ++pos;
        }
        if (pos > litStart && !appendWide(fmtBuf + litStart, pos - litStart)) {
            return false;
        }
        if (pos >= fmtLen) {
            break;
        }
        ++pos; // skip '%'
        if (pos >= fmtLen) {
            return false;
        }
        if (fmtBuf[pos] == static_cast<uint16_t>('%')) {
            const uint16_t pct = static_cast<uint16_t>('%');
            if (!appendWide(&pct, 1U)) {
                return false;
            }
            ++pos;
            continue;
        }

        auto isAscii = [](uint16_t u) noexcept -> bool { return u < 0x80U; };
        char spec[64];
        size_t sp = 0U;
        spec[sp++] = '%';
        while (pos < fmtLen && isAscii(fmtBuf[pos])) {
            const char c = static_cast<char>(fmtBuf[pos]);
            if (c != '-' && c != '+' && c != ' ' && c != '#' && c != '0') {
                break;
            }
            if (sp >= 16U) {
                return false;
            }
            spec[sp++] = c;
            ++pos;
        }

        bool hasWidth = false;
        int32_t dynWidth = 0;
        if (pos < fmtLen && fmtBuf[pos] == static_cast<uint16_t>('*')) {
            uint32_t rawW = 0U;
            if (!readVa32(rawW)) {
                return false;
            }
            dynWidth = static_cast<int32_t>(rawW);
            hasWidth = true;
            ++pos;
            if (sp + 2U >= sizeof(spec)) {
                return false;
            }
            spec[sp++] = '*';
        } else {
            while (pos < fmtLen && fmtBuf[pos] >= static_cast<uint16_t>('0') &&
                   fmtBuf[pos] <= static_cast<uint16_t>('9')) {
                if (sp + 2U >= sizeof(spec)) {
                    return false;
                }
                spec[sp++] = static_cast<char>(fmtBuf[pos++]);
            }
        }

        bool hasDynPrec = false;
        int32_t dynPrec = 0;
        bool hasStaticPrec = false;
        int32_t staticPrec = 0;
        if (pos < fmtLen && fmtBuf[pos] == static_cast<uint16_t>('.')) {
            ++pos;
            if (sp + 2U >= sizeof(spec)) {
                return false;
            }
            spec[sp++] = '.';
            if (pos < fmtLen && fmtBuf[pos] == static_cast<uint16_t>('*')) {
                uint32_t rawP = 0U;
                if (!readVa32(rawP)) {
                    return false;
                }
                dynPrec = static_cast<int32_t>(rawP);
                hasDynPrec = true;
                ++pos;
                if (sp + 2U >= sizeof(spec)) {
                    return false;
                }
                spec[sp++] = '*';
            } else {
                hasStaticPrec = true;
                while (pos < fmtLen && fmtBuf[pos] >= static_cast<uint16_t>('0') &&
                       fmtBuf[pos] <= static_cast<uint16_t>('9')) {
                    if (sp + 2U >= sizeof(spec)) {
                        return false;
                    }
                    if (staticPrec < 100000) {
                        staticPrec = staticPrec * 10 + static_cast<int32_t>(fmtBuf[pos] - '0');
                    }
                    spec[sp++] = static_cast<char>(fmtBuf[pos++]);
                }
            }
        }

        enum class LenMod : uint8_t { None, Hh, H, L, Ll };
        LenMod lenMod = LenMod::None;
        if (pos < fmtLen && isAscii(fmtBuf[pos])) {
            const char c = static_cast<char>(fmtBuf[pos]);
            if (c == 'h') {
                ++pos;
                if (pos < fmtLen && fmtBuf[pos] == static_cast<uint16_t>('h')) {
                    lenMod = LenMod::Hh;
                    ++pos;
                } else {
                    lenMod = LenMod::H;
                }
            } else if (c == 'l') {
                ++pos;
                if (pos < fmtLen && fmtBuf[pos] == static_cast<uint16_t>('l')) {
                    lenMod = LenMod::Ll;
                    ++pos;
                } else {
                    lenMod = LenMod::L;
                }
            } else if (c == 'z' || c == 't') {
                ++pos;
                lenMod = LenMod::None;
            } else if (c == 'j') {
                ++pos;
                lenMod = LenMod::Ll;
            }
        }
        if (pos >= fmtLen || !isAscii(fmtBuf[pos])) {
            return false;
        }
        const char conv = static_cast<char>(fmtBuf[pos++]);

        auto runHostSnprintfWide = [&](auto value) noexcept -> bool {
            char tmp[256];
            int n = -1;
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wformat-nonliteral"
#endif
            if (hasWidth && hasDynPrec) {
                n = std::snprintf(tmp, sizeof(tmp), spec, dynWidth, dynPrec, value);
            } else if (hasWidth) {
                n = std::snprintf(tmp, sizeof(tmp), spec, dynWidth, value);
            } else if (hasDynPrec) {
                n = std::snprintf(tmp, sizeof(tmp), spec, dynPrec, value);
            } else {
                n = std::snprintf(tmp, sizeof(tmp), spec, value);
            }
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif
            if (n < 0 || static_cast<size_t>(n) >= sizeof(tmp)) {
                return false;
            }
            return appendAscii(tmp, static_cast<size_t>(n));
        };

        if (conv == 's') {
            if (lenMod == LenMod::L) {
                // %ls: UTF-16LE wide string argument.
                if (sp != 1U) {
                    return false; // padded/precision %ls: fallback
                }
                uint32_t wstrAddr = 0U;
                if (!readVa32(wstrAddr) || wstrAddr == 0U) {
                    return false;
                }
                uint16_t argW[kMaxStrArgLen];
                size_t argLen = 0U;
                while (argLen < kMaxStrArgLen) {
                    uint16_t ch = 0U;
                    if (!memory.ReadFast<uint16_t>(wstrAddr + static_cast<uint32_t>(argLen * 2U), &ch)) {
                        return false;
                    }
                    if (ch == 0U) {
                        break;
                    }
                    argW[argLen++] = ch;
                }
                if (argLen == kMaxStrArgLen) {
                    return false;
                }
                if (!appendWide(argW, argLen)) {
                    return false;
                }
            } else if (lenMod == LenMod::None) {
                // %s: narrow multibyte string; accelerate pure ASCII bytes.
                uint32_t strAddr = 0U;
                if (!readVa32(strAddr) || strAddr == 0U) {
                    return false;
                }
                size_t maxRead = kMaxStrArgLen;
                if (hasDynPrec && dynPrec >= 0) {
                    maxRead = std::min<size_t>(maxRead, static_cast<size_t>(dynPrec));
                } else if (hasStaticPrec) {
                    maxRead = std::min<size_t>(maxRead, static_cast<size_t>(staticPrec));
                }
                char argStr[kMaxStrArgLen + 1U];
                size_t argLen = 0U;
                while (argLen < maxRead) {
                    uint8_t ch = 0U;
                    if (!memory.ReadFast<uint8_t>(strAddr + static_cast<uint32_t>(argLen), &ch)) {
                        return false;
                    }
                    if (ch == 0U) {
                        break;
                    }
                    if (ch >= 0x80U) {
                        return false; // non-ASCII byte: let guest locale convert
                    }
                    argStr[argLen++] = static_cast<char>(ch);
                }
                if (argLen == kMaxStrArgLen && !(hasStaticPrec || (hasDynPrec && dynPrec >= 0))) {
                    return false;
                }
                argStr[argLen] = '\0';
                if (sp == 1U) {
                    if (!appendAscii(argStr, argLen)) {
                        return false;
                    }
                } else {
                    if (sp + 2U >= sizeof(spec)) {
                        return false;
                    }
                    spec[sp++] = 's';
                    spec[sp] = '\0';
                    char tmp[kMaxStrArgLen + 128U];
                    int n = -1;
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wformat-nonliteral"
#endif
                    if (hasWidth && hasDynPrec) {
                        n = std::snprintf(tmp, sizeof(tmp), spec, dynWidth, dynPrec, argStr);
                    } else if (hasWidth) {
                        n = std::snprintf(tmp, sizeof(tmp), spec, dynWidth, argStr);
                    } else if (hasDynPrec) {
                        n = std::snprintf(tmp, sizeof(tmp), spec, dynPrec, argStr);
                    } else {
                        n = std::snprintf(tmp, sizeof(tmp), spec, argStr);
                    }
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif
                    if (n < 0 || static_cast<size_t>(n) >= sizeof(tmp)) {
                        return false;
                    }
                    if (!appendAscii(tmp, static_cast<size_t>(n))) {
                        return false;
                    }
                }
            } else {
                return false;
            }
        } else if (conv == 'c') {
            uint32_t rawC = 0U;
            if (!readVa32(rawC)) {
                return false;
            }
            if (lenMod == LenMod::L) {
                if (sp != 1U) {
                    return false;
                }
                const uint16_t wc = static_cast<uint16_t>(rawC & 0xFFFFU);
                if (!appendWide(&wc, 1U)) {
                    return false;
                }
            } else if (lenMod == LenMod::None) {
                if ((rawC & 0xFFU) >= 0x80U) {
                    return false;
                }
                if (sp == 1U) {
                    const uint16_t wc = static_cast<uint16_t>(rawC & 0x7FU);
                    if (!appendWide(&wc, 1U)) {
                        return false;
                    }
                } else {
                    if (sp + 2U >= sizeof(spec)) {
                        return false;
                    }
                    spec[sp++] = 'c';
                    spec[sp] = '\0';
                    if (!runHostSnprintfWide(static_cast<int>(rawC & 0x7FU))) {
                        return false;
                    }
                }
            } else {
                return false;
            }
        } else if (conv == 'd' || conv == 'i') {
            if (lenMod == LenMod::Ll) {
                uint64_t raw64 = 0U;
                if (!readVa64(raw64) || sp + 4U >= sizeof(spec)) {
                    return false;
                }
                spec[sp++] = 'l';
                spec[sp++] = 'l';
                spec[sp++] = conv;
                spec[sp] = '\0';
                if (!runHostSnprintfWide(static_cast<long long>(static_cast<int64_t>(raw64)))) {
                    return false;
                }
            } else {
                uint32_t raw32 = 0U;
                if (!readVa32(raw32) || sp + 3U >= sizeof(spec)) {
                    return false;
                }
                int32_t val = static_cast<int32_t>(raw32);
                if (lenMod == LenMod::Hh) {
                    val = static_cast<int8_t>(raw32);
                } else if (lenMod == LenMod::H) {
                    val = static_cast<int16_t>(raw32);
                }
                spec[sp++] = conv;
                spec[sp] = '\0';
                if (!runHostSnprintfWide(static_cast<int>(val))) {
                    return false;
                }
            }
        } else if (conv == 'u' || conv == 'x' || conv == 'X' || conv == 'o') {
            if (lenMod == LenMod::Ll) {
                uint64_t raw64 = 0U;
                if (!readVa64(raw64) || sp + 4U >= sizeof(spec)) {
                    return false;
                }
                spec[sp++] = 'l';
                spec[sp++] = 'l';
                spec[sp++] = conv;
                spec[sp] = '\0';
                if (!runHostSnprintfWide(static_cast<unsigned long long>(raw64))) {
                    return false;
                }
            } else {
                uint32_t raw32 = 0U;
                if (!readVa32(raw32) || sp + 3U >= sizeof(spec)) {
                    return false;
                }
                if (lenMod == LenMod::Hh) {
                    raw32 &= 0xFFU;
                } else if (lenMod == LenMod::H) {
                    raw32 &= 0xFFFFU;
                }
                spec[sp++] = conv;
                spec[sp] = '\0';
                if (!runHostSnprintfWide(static_cast<unsigned int>(raw32))) {
                    return false;
                }
            }
        } else if (conv == 'f' || conv == 'F' || conv == 'e' || conv == 'E' ||
                   conv == 'g' || conv == 'G') {
            if (lenMod != LenMod::None && lenMod != LenMod::L) {
                return false;
            }
            uint64_t raw64 = 0U;
            if (!readVa64(raw64) || sp + 3U >= sizeof(spec)) {
                return false;
            }
            double val = 0.0;
            std::memcpy(&val, &raw64, sizeof(val));
            if (!std::isfinite(val)) {
                return false;
            }
            spec[sp++] = conv;
            spec[sp] = '\0';
            if (!runHostSnprintfWide(val)) {
                return false;
            }
        } else {
            return false;
        }
    }

    if (dstCount != 0U) {
        const size_t toWrite = std::min<size_t>(outLen, static_cast<size_t>(dstCount) - 1U);
        for (size_t i = 0U; i < toWrite; ++i) {
            if (!memory.WriteFast<uint16_t>(dstAddr + static_cast<uint32_t>(i * 2U), outBuf[i])) {
                return false;
            }
        }
        if (!memory.WriteFast<uint16_t>(dstAddr + static_cast<uint32_t>(toWrite * 2U), 0U)) {
            return false;
        }
    }
    outReturnLen = (outLen < static_cast<size_t>(dstCount))
                       ? static_cast<uint32_t>(outLen)
                       : 0xFFFFFFFFU;
    detail::gCtrFastLibcStringCalls.store(
        detail::gCtrFastLibcStringCalls.load(std::memory_order_relaxed) + 1U,
        std::memory_order_relaxed);
    return true;
}

// Host-native RVCT single-byte-locale fast path for mbrtowc(pwc, s, n, ps) and mbrlen(s, n, ps).
// Returns false without modifying guest memory if multibyte state/locale is active,
// the byte fails the active guest _lc_ctype table check, or any pointer is null/unreadable.
[[nodiscard]] inline bool ExecuteCtrFastMbrtowc(NativeA32Memory& memory,
                                                uint32_t lcCtypePtrAddr,
                                                uint32_t pwcAddr,
                                                uint32_t sAddr,
                                                uint32_t n,
                                                uint32_t psAddr,
                                                uint32_t& outResult) noexcept {
    if (lcCtypePtrAddr == 0U || psAddr == 0U) {
        return false;
    }
    if (sAddr == 0U) {
        pwcAddr = 0U;
        n = 1U;
    }
    if (n == 0U) {
        outResult = 0xFFFFFFFEU; // (size_t)-2
        detail::gCtrFastLibcStringCalls.store(
            detail::gCtrFastLibcStringCalls.load(std::memory_order_relaxed) + 1U,
            std::memory_order_relaxed);
        return true;
    }
    uint32_t lcTableAddr = 0U;
    uint8_t mbFlag = 0U;
    if (!memory.ReadFast<uint32_t>(lcCtypePtrAddr, &lcTableAddr) || lcTableAddr == 0U ||
        !memory.ReadFast<uint8_t>(lcTableAddr + 257U, &mbFlag) || mbFlag == 1U) {
        return false;
    }
    uint8_t ch = 0U;
    if (sAddr != 0U && !memory.ReadFast<uint8_t>(sAddr, &ch)) {
        return false;
    }
    uint8_t ctype = 0U;
    if (!memory.ReadFast<uint8_t>(lcTableAddr + static_cast<uint32_t>(ch), &ctype) ||
        ctype == 0U) {
        return false; // invalid byte: let guest Thumb set errno = EILSEQ
    }
    if (pwcAddr != 0U && !memory.WriteFast<uint16_t>(pwcAddr, static_cast<uint16_t>(ch))) {
        return false;
    }
    outResult = (ch == 0U) ? 0U : 1U;
    detail::gCtrFastLibcStringCalls.store(
        detail::gCtrFastLibcStringCalls.load(std::memory_order_relaxed) + 1U,
        std::memory_order_relaxed);
    return true;
}

// O(1) RangeWriteGeneration-coherent hash-table caches for NintendoWare
// 'eflk' (Effect Linker), 'SLNK' (Sound Linker), and stride-60 resource entry
// tables. Every cache slot validates both GlobalWriteCertificate and per-table
// RangeWriteGeneration before trusting a cached lookup, and every hit verifies
// the live guest string bytes against the search key.
namespace detail {

inline uint64_t HashGuestCString(std::string_view s) noexcept {
    uint64_t h = 14695981039346656037ULL;
    for (const char c : s) {
        h ^= static_cast<uint8_t>(c);
        h *= 1099511628211ULL;
    }
    return h != 0U ? h : 1U;
}

inline bool ReadGuestCStringSmall(const NativeA32Memory& memory,
                                  uint32_t addr,
                                  char* dst,
                                  size_t cap,
                                  size_t& outLen,
                                  uint32_t& outFault) noexcept {
    outLen = 0U;
    if (addr == 0U || cap == 0U) {
        outFault = addr;
        return false;
    }
    const uint32_t pageRem = 0x1000U - (addr & 0xFFFU);
    const size_t probe = std::min<size_t>(cap, pageRem);
    if (const auto view = memory.SynchronousReadView(addr, probe); view.size() == probe) {
        if (const void* nul = std::memchr(view.data(), '\0', probe); nul != nullptr) {
            outLen = static_cast<size_t>(static_cast<const uint8_t*>(nul) - view.data());
            std::memcpy(dst, view.data(), outLen + 1U);
            return true;
        }
    }
    for (size_t i = 0U; i + 1U < cap; ++i) {
        uint8_t ch = 0U;
        if (!memory.ReadFast<uint8_t>(addr + static_cast<uint32_t>(i), &ch, &outFault)) {
            return false;
        }
        dst[i] = static_cast<char>(ch);
        if (ch == 0U) {
            outLen = i;
            return true;
        }
    }
    dst[cap - 1U] = '\0';
    outLen = cap - 1U;
    return true;
}

inline bool GuestCStringEquals(const NativeA32Memory& memory,
                               uint32_t guestAddr,
                               const char* key,
                               size_t keyLen,
                               uint32_t& outFault) noexcept {
    const size_t need = keyLen + 1U;
    if (const auto view = memory.SynchronousReadView(guestAddr, need); view.size() == need) {
        return std::memcmp(view.data(), key, need) == 0;
    }
    for (size_t i = 0U; i < need; ++i) {
        uint8_t ch = 0U;
        if (!memory.ReadFast<uint8_t>(guestAddr + static_cast<uint32_t>(i), &ch, &outFault)) {
            return false;
        }
        if (ch != static_cast<uint8_t>(key[i])) {
            return false;
        }
    }
    return true;
}

struct FastStringTableBucket {
    uint64_t Hash = 0U;
    uint32_t NameAddr = 0U;
    uint32_t ResultValue = 0U;
};

struct FastStringTableCacheSlot {
    uint32_t TableAddr = 0U;
    uint32_t Count = 0U;
    uint32_t AuxAddr = 0U;
    uint32_t AuxAddr2 = 0U;
    uint32_t RangeSpan = 0U;
    uint32_t StrMinAddr = 0U;
    uint32_t StrSpan = 0U;
    uint64_t TableRangeGen = 0U;
    uint64_t StrRangeGen = 0U;
    uint64_t VerifiedGlobalCert = 0U;
    uint64_t LastUse = 0U;
    uint32_t Mask = 0U;
    std::vector<FastStringTableBucket> Buckets;

    [[nodiscard]] bool IsValid(const NativeA32Memory& memory) noexcept {
        if (TableAddr == 0U || Buckets.empty() || RangeSpan == 0U) {
            return false;
        }
        const uint64_t globalCert = memory.GlobalWriteCertificate();
        if (globalCert != 0U && globalCert == VerifiedGlobalCert) {
            return true;
        }
        const auto curTableGen = memory.RangeWriteGeneration(TableAddr, RangeSpan);
        if (!curTableGen.has_value() || *curTableGen != TableRangeGen) {
            return false;
        }
        if (StrSpan != 0U) {
            const auto curStrGen = memory.RangeWriteGeneration(StrMinAddr, StrSpan);
            if (!curStrGen.has_value() || *curStrGen != StrRangeGen) {
                return false;
            }
        }
        VerifiedGlobalCert = globalCert;
        return true;
    }

    void PrepareBuckets(uint32_t count) {
        uint32_t cap = 16U;
        while (cap < count * 2U + 8U) {
            cap <<= 1U;
        }
        Mask = cap - 1U;
        Buckets.assign(cap, FastStringTableBucket{});
    }

    void InsertFirst(uint64_t hash, uint32_t nameAddr, uint32_t value) noexcept {
        uint32_t idx = static_cast<uint32_t>(hash) & Mask;
        for (uint32_t probe = 0U; probe <= Mask; ++probe) {
            auto& b = Buckets[idx];
            if (b.Hash == 0U) {
                b.Hash = hash;
                b.NameAddr = nameAddr;
                b.ResultValue = value;
                return;
            }
            idx = (idx + 1U) & Mask;
        }
    }

    [[nodiscard]] bool Lookup(const NativeA32Memory& memory,
                              uint64_t hash,
                              const char* key,
                              size_t keyLen,
                              uint32_t& outValue,
                              uint32_t& outFault) const noexcept {
        uint32_t idx = static_cast<uint32_t>(hash) & Mask;
        for (uint32_t probe = 0U; probe <= Mask; ++probe) {
            const auto& b = Buckets[idx];
            if (b.Hash == 0U) {
                return false;
            }
            if (b.Hash == hash &&
                GuestCStringEquals(memory, b.NameAddr, key, keyLen, outFault)) {
                outValue = b.ResultValue;
                return true;
            }
            idx = (idx + 1U) & Mask;
        }
        return false;
    }
};

struct FastStringTableCachePool {
    static constexpr size_t kSlots = 8U;
    std::array<FastStringTableCacheSlot, kSlots> Slots{};
    uint64_t Clock = 0U;

    FastStringTableCacheSlot* FindSlot(uint32_t tableAddr, uint32_t count,
                                       uint32_t aux1, uint32_t aux2) noexcept {
        for (auto& s : Slots) {
            if (s.TableAddr == tableAddr && s.Count == count &&
                s.AuxAddr == aux1 && s.AuxAddr2 == aux2) {
                s.LastUse = ++Clock;
                return &s;
            }
        }
        return nullptr;
    }

    FastStringTableCacheSlot& AllocSlot() noexcept {
        size_t best = 0U;
        uint64_t oldest = std::numeric_limits<uint64_t>::max();
        for (size_t i = 0U; i < kSlots; ++i) {
            if (Slots[i].TableAddr == 0U) {
                best = i;
                break;
            }
            if (Slots[i].LastUse < oldest) {
                oldest = Slots[i].LastUse;
                best = i;
            }
        }
        Slots[best] = {};
        Slots[best].LastUse = ++Clock;
        return Slots[best];
    }

    void Clear() noexcept {
        for (auto& s : Slots) {
            s = {};
        }
        Clock = 0U;
    }
};

inline thread_local FastStringTableCachePool gNwEflkCache;
inline thread_local FastStringTableCachePool gNwSlnkCache;
inline thread_local FastStringTableCachePool gNwStrPairCache;
inline thread_local FastStringTableCachePool gResTableCache;
inline thread_local FastStringTableCachePool gSeadSlotArrayCache;

} // namespace detail

inline void ResetCtrFastTableLookupCaches() noexcept {
    detail::gNwEflkCache.Clear();
    detail::gNwSlnkCache.Clear();
    detail::gNwStrPairCache.Clear();
    detail::gResTableCache.Clear();
    detail::gSeadSlotArrayCache.Clear();
}

// Native O(1) hash-cached equivalent of NintendoWare 'eflk' Effect Linker find(mgr, name).
[[nodiscard]] inline bool ExecuteCtrFastNwEflkFind(const NativeA32Memory& memory,
                                                   uint32_t mgrAddr,
                                                   uint32_t keyAddr,
                                                   uint32_t& outResult,
                                                   uint32_t& outFaultAddress) noexcept {
    outResult = 0U;
    outFaultAddress = 0U;
    uint32_t rawTableCount = 0U;
    if (!memory.ReadFast<uint32_t>(mgrAddr + 4U, &rawTableCount, &outFaultAddress)) {
        return false;
    }
    const int32_t tableCount = static_cast<int32_t>(rawTableCount);
    if (tableCount <= 0) {
        return true;
    }
    char keyBuf[256];
    size_t keyLen = 0U;
    if (!detail::ReadGuestCStringSmall(memory, keyAddr, keyBuf, sizeof(keyBuf), keyLen, outFaultAddress)) {
        return false;
    }
    const bool keyTruncated = (keyLen + 1U >= sizeof(keyBuf));
    const uint64_t keyHash = detail::HashGuestCString(std::string_view(keyBuf, keyLen));

    uint32_t tableArrayAddr = 0U;
    if (!memory.ReadFast<uint32_t>(mgrAddr + 8U, &tableArrayAddr, &outFaultAddress)) {
        return false;
    }
    for (int32_t t = 0; t < tableCount; ++t) {
        uint32_t tableAddr = 0U;
        if (!memory.ReadFast<uint32_t>(tableArrayAddr + static_cast<uint32_t>(t) * 4U,
                                       &tableAddr, &outFaultAddress)) {
            return false;
        }
        if (tableAddr == 0U) {
            continue;
        }
        uint32_t magic = 0U;
        uint32_t version = 0U;
        uint32_t rawEntryCount = 0U;
        uint32_t strTabOff = 0U;
        if (!memory.ReadFast<uint32_t>(tableAddr + 0U, &magic, &outFaultAddress) ||
            !memory.ReadFast<uint32_t>(tableAddr + 4U, &version, &outFaultAddress)) {
            return false;
        }
        if (magic != 0x6B6C6665U || version != 9U) { // "eflk"
            continue;
        }
        if (!memory.ReadFast<uint32_t>(tableAddr + 8U, &rawEntryCount, &outFaultAddress) ||
            !memory.ReadFast<uint32_t>(tableAddr + 12U, &strTabOff, &outFaultAddress)) {
            return false;
        }
        const int32_t entryCount = static_cast<int32_t>(rawEntryCount);
        if (entryCount <= 0) {
            continue;
        }
        const uint32_t strTab = tableAddr + strTabOff;
        if (!keyTruncated && entryCount <= 32768) {
            const uint32_t uCount = static_cast<uint32_t>(entryCount);
            auto* slot = detail::gNwEflkCache.FindSlot(tableAddr, uCount, strTabOff, 0U);
            if (slot != nullptr && slot->IsValid(memory)) {
                uint32_t found = 0U;
                if (slot->Lookup(memory, keyHash, keyBuf, keyLen, found, outFaultAddress)) {
                    outResult = found;
                    return true;
                }
                if (outFaultAddress != 0U) {
                    return false;
                }
                continue;
            }
            const uint32_t headerAndEntriesBytes = 16U + uCount * 8U;
            const auto tableGen = memory.RangeWriteGeneration(tableAddr, headerAndEntriesBytes);
            if (tableGen.has_value()) {
                auto& fresh = (slot != nullptr) ? *slot : detail::gNwEflkCache.AllocSlot();
                fresh.TableAddr = tableAddr;
                fresh.Count = uCount;
                fresh.AuxAddr = strTabOff;
                fresh.AuxAddr2 = 0U;
                fresh.RangeSpan = headerAndEntriesBytes;
                fresh.TableRangeGen = *tableGen;
                fresh.PrepareBuckets(uCount);
                uint32_t minStr = 0xFFFFFFFFU;
                uint32_t maxStrEnd = 0U;
                bool ok = true;
                char nameBuf[256];
                for (uint32_t j = 0U; j < uCount; ++j) {
                    uint32_t dataOff = 0U;
                    uint32_t nameOff = 0U;
                    const uint32_t ep = tableAddr + 16U + j * 8U;
                    if (!memory.ReadFast<uint32_t>(ep + 0U, &dataOff, &outFaultAddress) ||
                        !memory.ReadFast<uint32_t>(ep + 4U, &nameOff, &outFaultAddress)) {
                        fresh = {};
                        return false;
                    }
                    const uint32_t nameAddr = strTab + nameOff;
                    size_t nLen = 0U;
                    if (!detail::ReadGuestCStringSmall(memory, nameAddr, nameBuf, sizeof(nameBuf), nLen, outFaultAddress)) {
                        fresh = {};
                        return false;
                    }
                    if (nLen + 1U >= sizeof(nameBuf)) {
                        ok = false;
                        break;
                    }
                    minStr = std::min(minStr, nameAddr);
                    maxStrEnd = std::max(maxStrEnd, nameAddr + static_cast<uint32_t>(nLen) + 1U);
                    fresh.InsertFirst(detail::HashGuestCString(std::string_view(nameBuf, nLen)),
                                      nameAddr, tableAddr + dataOff);
                }
                if (ok && minStr < maxStrEnd) {
                    const uint32_t strSpan = maxStrEnd - minStr;
                    const auto strGen = memory.RangeWriteGeneration(minStr, strSpan);
                    if (strGen.has_value()) {
                        fresh.StrMinAddr = minStr;
                        fresh.StrSpan = strSpan;
                        fresh.StrRangeGen = *strGen;
                        fresh.VerifiedGlobalCert = memory.GlobalWriteCertificate();
                        uint32_t found = 0U;
                        if (fresh.Lookup(memory, keyHash, keyBuf, keyLen, found, outFaultAddress)) {
                            outResult = found;
                            return true;
                        }
                        if (outFaultAddress != 0U) {
                            return false;
                        }
                        continue;
                    }
                }
                fresh = {};
            }
        }
        // Fallback linear scan for oversized strings or uncached regions.
        for (int32_t j = 0; j < entryCount; ++j) {
            uint32_t dataOff = 0U;
            uint32_t nameOff = 0U;
            const uint32_t ep = tableAddr + 16U + static_cast<uint32_t>(j) * 8U;
            if (!memory.ReadFast<uint32_t>(ep + 0U, &dataOff, &outFaultAddress) ||
                !memory.ReadFast<uint32_t>(ep + 4U, &nameOff, &outFaultAddress)) {
                return false;
            }
            int32_t cmp = 1;
            if (!ExecuteCtrFastStrcmp(memory, strTab + nameOff, keyAddr, cmp, outFaultAddress)) {
                return false;
            }
            if (cmp == 0) {
                outResult = tableAddr + dataOff;
                return true;
            }
        }
    }
    return true;
}

// Native O(1) hash-cached equivalent of NintendoWare 'SLNK' Sound Linker find(mgr, name).
// Preserves the guest side effect `*(uint32_t*)(entry + 0x1C) = strTab`.
[[nodiscard]] inline bool ExecuteCtrFastNwSlnkFind(NativeA32Memory& memory,
                                                   uint32_t mgrAddr,
                                                   uint32_t keyAddr,
                                                   uint32_t& outResult,
                                                   uint32_t& outFaultAddress) noexcept {
    outResult = 0U;
    outFaultAddress = 0U;
    uint32_t rawTableCount = 0U;
    if (!memory.ReadFast<uint32_t>(mgrAddr + 4U, &rawTableCount, &outFaultAddress)) {
        return false;
    }
    const int32_t tableCount = static_cast<int32_t>(rawTableCount);
    if (tableCount <= 0) {
        return true;
    }
    char keyBuf[256];
    size_t keyLen = 0U;
    if (!detail::ReadGuestCStringSmall(memory, keyAddr, keyBuf, sizeof(keyBuf), keyLen, outFaultAddress)) {
        return false;
    }
    const bool keyTruncated = (keyLen + 1U >= sizeof(keyBuf));
    const uint64_t keyHash = detail::HashGuestCString(std::string_view(keyBuf, keyLen));

    uint32_t tableArrayAddr = 0U;
    if (!memory.ReadFast<uint32_t>(mgrAddr + 8U, &tableArrayAddr, &outFaultAddress)) {
        return false;
    }
    for (int32_t t = 0; t < tableCount; ++t) {
        uint32_t tableAddr = 0U;
        if (!memory.ReadFast<uint32_t>(tableArrayAddr + static_cast<uint32_t>(t) * 4U,
                                       &tableAddr, &outFaultAddress)) {
            return false;
        }
        if (tableAddr == 0U) {
            continue;
        }
        uint32_t magic = 0U;
        uint32_t version = 0U;
        uint32_t entryCount = 0U;
        if (!memory.ReadFast<uint32_t>(tableAddr + 0U, &magic, &outFaultAddress) ||
            !memory.ReadFast<uint32_t>(tableAddr + 8U, &version, &outFaultAddress)) {
            return false;
        }
        if (magic != 0x4B4E4C53U || version != 50U) { // "SLNK"
            continue;
        }
        if (!memory.ReadFast<uint32_t>(tableAddr + 12U, &entryCount, &outFaultAddress)) {
            return false;
        }
        if (entryCount == 0U) {
            continue;
        }
        const uint32_t strTab = tableAddr + 16U + entryCount * 4U;
        if (!keyTruncated && entryCount <= 32768U) {
            auto* slot = detail::gNwSlnkCache.FindSlot(tableAddr, entryCount, strTab, 0U);
            if (slot != nullptr && slot->IsValid(memory)) {
                uint32_t found = 0U;
                if (slot->Lookup(memory, keyHash, keyBuf, keyLen, found, outFaultAddress)) {
                    uint32_t curStrTab = 0U;
                    if (!memory.ReadFast<uint32_t>(found + 0x1CU, &curStrTab, &outFaultAddress)) {
                        return false;
                    }
                    if (curStrTab != strTab) {
                        if (!memory.WriteFast<uint32_t>(found + 0x1CU, strTab, &outFaultAddress)) {
                            return false;
                        }
                    }
                    outResult = found;
                    return true;
                }
                if (outFaultAddress != 0U) {
                    return false;
                }
                continue;
            }
            const uint32_t headerAndOffsetsBytes = 16U + entryCount * 4U;
            auto& fresh = (slot != nullptr) ? *slot : detail::gNwSlnkCache.AllocSlot();
            fresh.TableAddr = tableAddr;
            fresh.Count = entryCount;
            fresh.AuxAddr = strTab;
            fresh.AuxAddr2 = 0U;
            fresh.RangeSpan = headerAndOffsetsBytes;
            fresh.PrepareBuckets(entryCount);
            uint32_t minStr = 0xFFFFFFFFU;
            uint32_t maxStrEnd = 0U;
            bool ok = true;
            char nameBuf[256];
            for (uint32_t j = 0U; j < entryCount; ++j) {
                uint32_t entryOff = 0U;
                if (!memory.ReadFast<uint32_t>(tableAddr + 16U + j * 4U, &entryOff, &outFaultAddress)) {
                    fresh = {};
                    return false;
                }
                const uint32_t entryAddr = tableAddr + entryOff;
                // Preserve exact guest write `[entry + 0x1C] = strTab`.
                uint32_t curStrTab = 0U;
                if (!memory.ReadFast<uint32_t>(entryAddr + 0x1CU, &curStrTab, &outFaultAddress)) {
                    fresh = {};
                    return false;
                }
                if (curStrTab != strTab &&
                    !memory.WriteFast<uint32_t>(entryAddr + 0x1CU, strTab, &outFaultAddress)) {
                    fresh = {};
                    return false;
                }
                uint32_t nameOff = 0U;
                if (!memory.ReadFast<uint32_t>(entryAddr + 8U, &nameOff, &outFaultAddress)) {
                    fresh = {};
                    return false;
                }
                const uint32_t nameAddr = strTab + nameOff;
                size_t nLen = 0U;
                if (!detail::ReadGuestCStringSmall(memory, nameAddr, nameBuf, sizeof(nameBuf), nLen, outFaultAddress)) {
                    fresh = {};
                    return false;
                }
                if (nLen + 1U >= sizeof(nameBuf)) {
                    ok = false;
                    break;
                }
                minStr = std::min(minStr, nameAddr);
                maxStrEnd = std::max(maxStrEnd, nameAddr + static_cast<uint32_t>(nLen) + 1U);
                fresh.InsertFirst(detail::HashGuestCString(std::string_view(nameBuf, nLen)),
                                  nameAddr, entryAddr);
            }
            const auto tableGen = memory.RangeWriteGeneration(tableAddr, headerAndOffsetsBytes);
            if (ok && tableGen.has_value() && minStr < maxStrEnd) {
                const uint32_t strSpan = maxStrEnd - minStr;
                const auto strGen = memory.RangeWriteGeneration(minStr, strSpan);
                if (strGen.has_value()) {
                    fresh.TableRangeGen = *tableGen;
                    fresh.StrMinAddr = minStr;
                    fresh.StrSpan = strSpan;
                    fresh.StrRangeGen = *strGen;
                    fresh.VerifiedGlobalCert = memory.GlobalWriteCertificate();
                    uint32_t found = 0U;
                    if (fresh.Lookup(memory, keyHash, keyBuf, keyLen, found, outFaultAddress)) {
                        outResult = found;
                        return true;
                    }
                    if (outFaultAddress != 0U) {
                        return false;
                    }
                    continue;
                }
            }
            fresh = {};
        }
        for (uint32_t j = 0U; j < entryCount; ++j) {
            uint32_t entryOff = 0U;
            if (!memory.ReadFast<uint32_t>(tableAddr + 16U + j * 4U, &entryOff, &outFaultAddress)) {
                return false;
            }
            const uint32_t entryAddr = tableAddr + entryOff;
            if (!memory.WriteFast<uint32_t>(entryAddr + 0x1CU, strTab, &outFaultAddress)) {
                return false;
            }
            uint32_t nameOff = 0U;
            if (!memory.ReadFast<uint32_t>(entryAddr + 8U, &nameOff, &outFaultAddress)) {
                return false;
            }
            int32_t cmp = 1;
            if (!ExecuteCtrFastStrcmp(memory, strTab + nameOff, keyAddr, cmp, outFaultAddress)) {
                return false;
            }
            if (cmp == 0) {
                outResult = entryAddr;
                return true;
            }
        }
    }
    return true;
}

// Native O(1) hash-cached equivalent of stride-60 resource table find(container, name, slotIdx).
[[nodiscard]] inline bool ExecuteCtrFastResTableFind(const NativeA32Memory& memory,
                                                     uint32_t containerAddr,
                                                     uint32_t keyAddr,
                                                     uint32_t slotIdx,
                                                     uint32_t& outResult,
                                                     uint32_t& outFaultAddress) noexcept {
    outResult = 0xFFFFFFFFU;
    outFaultAddress = 0U;
    uint32_t slotsPtr = 0U;
    if (!memory.ReadFast<uint32_t>(containerAddr + 0x0CU, &slotsPtr, &outFaultAddress)) {
        return false;
    }
    uint32_t tableAddr = 0U;
    if (!memory.ReadFast<uint32_t>(slotsPtr + slotIdx * 4U, &tableAddr, &outFaultAddress)) {
        return false;
    }
    if (tableAddr == 0U) {
        return true;
    }
    uint32_t hdrPtr = 0U;
    uint32_t rawCount = 0U;
    if (!memory.ReadFast<uint32_t>(tableAddr + 0x0CU, &hdrPtr, &outFaultAddress) ||
        !memory.ReadFast<uint32_t>(hdrPtr + 0x08U, &rawCount, &outFaultAddress)) {
        return false;
    }
    const int32_t count = static_cast<int32_t>(rawCount);
    if (count <= 0) {
        return true;
    }
    uint32_t strBase = 0U;
    uint32_t arrBase = 0U;
    if (!memory.ReadFast<uint32_t>(tableAddr + 0x10U, &strBase, &outFaultAddress) ||
        !memory.ReadFast<uint32_t>(tableAddr + 0x18U, &arrBase, &outFaultAddress)) {
        return false;
    }
    char keyBuf[256];
    size_t keyLen = 0U;
    if (!detail::ReadGuestCStringSmall(memory, keyAddr, keyBuf, sizeof(keyBuf), keyLen, outFaultAddress)) {
        return false;
    }
    const bool keyTruncated = (keyLen + 1U >= sizeof(keyBuf));
    const uint64_t keyHash = detail::HashGuestCString(std::string_view(keyBuf, keyLen));

    if (!keyTruncated && count <= 16384) {
        const uint32_t uCount = static_cast<uint32_t>(count);
        auto* slot = detail::gResTableCache.FindSlot(arrBase, uCount, strBase, tableAddr);
        if (slot != nullptr && slot->IsValid(memory)) {
            uint32_t foundIdx = 0xFFFFFFFFU;
            if (slot->Lookup(memory, keyHash, keyBuf, keyLen, foundIdx, outFaultAddress)) {
                outResult = foundIdx;
                return true;
            }
            return outFaultAddress == 0U;
        }
        const uint32_t arrSpan = uCount * 60U;
        const auto arrGen = memory.RangeWriteGeneration(arrBase, arrSpan);
        if (arrGen.has_value()) {
            auto& fresh = (slot != nullptr) ? *slot : detail::gResTableCache.AllocSlot();
            fresh.TableAddr = arrBase;
            fresh.Count = uCount;
            fresh.AuxAddr = strBase;
            fresh.AuxAddr2 = tableAddr;
            fresh.RangeSpan = arrSpan;
            fresh.TableRangeGen = *arrGen;
            fresh.PrepareBuckets(uCount);
            uint32_t minStr = 0xFFFFFFFFU;
            uint32_t maxStrEnd = 0U;
            bool ok = true;
            char nameBuf[256];
            for (uint32_t j = 0U; j < uCount; ++j) {
                uint32_t entryObj = 0U;
                uint32_t nameOff = 0U;
                if (!memory.ReadFast<uint32_t>(arrBase + j * 60U, &entryObj, &outFaultAddress) ||
                    !memory.ReadFast<uint32_t>(entryObj + 8U, &nameOff, &outFaultAddress)) {
                    fresh = {};
                    return false;
                }
                const uint32_t nameAddr = strBase + nameOff;
                size_t nLen = 0U;
                if (!detail::ReadGuestCStringSmall(memory, nameAddr, nameBuf, sizeof(nameBuf), nLen, outFaultAddress)) {
                    fresh = {};
                    return false;
                }
                if (nLen + 1U >= sizeof(nameBuf)) {
                    ok = false;
                    break;
                }
                minStr = std::min(minStr, nameAddr);
                maxStrEnd = std::max(maxStrEnd, nameAddr + static_cast<uint32_t>(nLen) + 1U);
                fresh.InsertFirst(detail::HashGuestCString(std::string_view(nameBuf, nLen)),
                                  nameAddr, j);
            }
            if (ok && minStr < maxStrEnd) {
                const uint32_t strSpan = maxStrEnd - minStr;
                const auto strGen = memory.RangeWriteGeneration(minStr, strSpan);
                if (strGen.has_value()) {
                    fresh.StrMinAddr = minStr;
                    fresh.StrSpan = strSpan;
                    fresh.StrRangeGen = *strGen;
                    fresh.VerifiedGlobalCert = memory.GlobalWriteCertificate();
                    uint32_t foundIdx = 0xFFFFFFFFU;
                    if (fresh.Lookup(memory, keyHash, keyBuf, keyLen, foundIdx, outFaultAddress)) {
                        outResult = foundIdx;
                        return true;
                    }
                    return outFaultAddress == 0U;
                }
            }
            fresh = {};
        }
    }
    for (int32_t j = 0; j < count; ++j) {
        uint32_t entryObj = 0U;
        uint32_t nameOff = 0U;
        if (!memory.ReadFast<uint32_t>(arrBase + static_cast<uint32_t>(j) * 60U, &entryObj, &outFaultAddress) ||
            !memory.ReadFast<uint32_t>(entryObj + 8U, &nameOff, &outFaultAddress)) {
            return false;
        }
        int32_t cmp = 1;
        if (!ExecuteCtrFastStrcmp(memory, keyAddr, strBase + nameOff, cmp, outFaultAddress)) {
            return false;
        }
        if (cmp == 0) {
            outResult = static_cast<uint32_t>(j);
            return true;
        }
    }
    return true;
}

// Native O(1) hash-cached equivalent of NintendoWare stride-8 (namePtr, u32 val)
// string-table lookup(table, name). Returns val on match or `missValue` on miss.
[[nodiscard]] inline bool ExecuteCtrFastNwStrPairFind(const NativeA32Memory& memory,
                                                      uint32_t tableAddr,
                                                      uint32_t keyAddr,
                                                      uint32_t missValue,
                                                      uint32_t& outResult,
                                                      uint32_t& outFaultAddress) noexcept {
    outResult = missValue;
    outFaultAddress = 0U;
    uint32_t rawCount = 0U;
    if (!memory.ReadFast<uint32_t>(tableAddr + 4U, &rawCount, &outFaultAddress)) {
        return false;
    }
    const int32_t count = static_cast<int32_t>(rawCount);
    if (count <= 0) {
        return true;
    }
    uint32_t entriesBase = 0U;
    if (!memory.ReadFast<uint32_t>(tableAddr + 8U, &entriesBase, &outFaultAddress)) {
        return false;
    }
    char keyBuf[256];
    size_t keyLen = 0U;
    if (!detail::ReadGuestCStringSmall(memory, keyAddr, keyBuf, sizeof(keyBuf), keyLen, outFaultAddress)) {
        return false;
    }
    const bool keyTruncated = (keyLen + 1U >= sizeof(keyBuf));
    const uint64_t keyHash = keyTruncated ? 0U : detail::HashGuestCString(std::string_view(keyBuf, keyLen));

    if (!keyTruncated && count <= 16384) {
        const uint32_t uCount = static_cast<uint32_t>(count);
        auto* slot = detail::gNwStrPairCache.FindSlot(entriesBase, uCount, tableAddr, 0U);
        if (slot != nullptr && slot->IsValid(memory)) {
            uint32_t foundVal = missValue;
            if (slot->Lookup(memory, keyHash, keyBuf, keyLen, foundVal, outFaultAddress)) {
                outResult = foundVal;
                return true;
            }
            return outFaultAddress == 0U;
        }
        const uint32_t arrSpan = uCount * 8U;
        const auto arrGen = memory.RangeWriteGeneration(entriesBase, arrSpan);
        if (arrGen.has_value()) {
            auto& fresh = (slot != nullptr) ? *slot : detail::gNwStrPairCache.AllocSlot();
            fresh.TableAddr = entriesBase;
            fresh.Count = uCount;
            fresh.AuxAddr = tableAddr;
            fresh.AuxAddr2 = 0U;
            fresh.RangeSpan = arrSpan;
            fresh.TableRangeGen = *arrGen;
            fresh.PrepareBuckets(uCount);
            uint32_t minStr = 0xFFFFFFFFU;
            uint32_t maxStrEnd = 0U;
            bool ok = true;
            char nameBuf[256];
            for (uint32_t j = 0U; j < uCount; ++j) {
                uint32_t nameAddr = 0U;
                uint32_t val = 0U;
                if (!memory.ReadFast<uint32_t>(entriesBase + j * 8U, &nameAddr, &outFaultAddress) ||
                    !memory.ReadFast<uint32_t>(entriesBase + j * 8U + 4U, &val, &outFaultAddress)) {
                    fresh = {};
                    return false;
                }
                size_t nLen = 0U;
                if (!detail::ReadGuestCStringSmall(memory, nameAddr, nameBuf, sizeof(nameBuf), nLen, outFaultAddress)) {
                    fresh = {};
                    return false;
                }
                if (nLen + 1U >= sizeof(nameBuf)) {
                    ok = false;
                    break;
                }
                minStr = std::min(minStr, nameAddr);
                maxStrEnd = std::max(maxStrEnd, nameAddr + static_cast<uint32_t>(nLen) + 1U);
                fresh.InsertFirst(detail::HashGuestCString(std::string_view(nameBuf, nLen)),
                                  nameAddr, val);
            }
            if (ok && minStr < maxStrEnd) {
                const uint32_t strSpan = maxStrEnd - minStr;
                const auto strGen = memory.RangeWriteGeneration(minStr, strSpan);
                if (strGen.has_value()) {
                    fresh.StrMinAddr = minStr;
                    fresh.StrSpan = strSpan;
                    fresh.StrRangeGen = *strGen;
                    fresh.VerifiedGlobalCert = memory.GlobalWriteCertificate();
                    uint32_t foundVal = missValue;
                    if (fresh.Lookup(memory, keyHash, keyBuf, keyLen, foundVal, outFaultAddress)) {
                        outResult = foundVal;
                        return true;
                    }
                    return outFaultAddress == 0U;
                }
            }
            fresh = {};
        }
    }
    for (int32_t j = 0; j < count; ++j) {
        uint32_t nameAddr = 0U;
        if (!memory.ReadFast<uint32_t>(entriesBase + static_cast<uint32_t>(j) * 8U, &nameAddr, &outFaultAddress)) {
            return false;
        }
        int32_t cmp = 1;
        if (!ExecuteCtrFastStrcmp(memory, nameAddr, keyAddr, cmp, outFaultAddress)) {
            return false;
        }
        if (cmp == 0) {
            return memory.ReadFast<uint32_t>(entriesBase + static_cast<uint32_t>(j) * 8U + 4U,
                                             &outResult, &outFaultAddress);
        }
    }
    return true;
}

// Native O(1) hash-cached equivalent of the 7-slot sead::PtrArray SafeString
// lookup(mgr, keySafeStr, slot) routine (replaces O(N) linear scan + 3 virtual
// assureTerminationImpl_() calls per entry).
[[nodiscard]] inline bool ExecuteCtrFastSeadSlotArrayFind(const NativeA32Memory& memory,
                                                          uint32_t mgrAddr,
                                                          uint32_t keySafeStrAddr,
                                                          int32_t slotArg,
                                                          uint32_t defaultSlotOff,
                                                          uint32_t& outResult,
                                                          uint32_t& outFaultAddress) noexcept {
    outResult = 0U;
    outFaultAddress = 0U;
    uint32_t keyAddr = 0U;
    if (!memory.ReadFast<uint32_t>(keySafeStrAddr + 4U, &keyAddr, &outFaultAddress)) {
        return false;
    }
    char keyBuf[256];
    size_t keyLen = 0U;
    if (!detail::ReadGuestCStringSmall(memory, keyAddr, keyBuf, sizeof(keyBuf), keyLen, outFaultAddress)) {
        return false;
    }
    const bool keyTruncated = (keyLen + 1U >= sizeof(keyBuf));
    const uint64_t keyHash = keyTruncated ? 0U : detail::HashGuestCString(std::string_view(keyBuf, keyLen));

    constexpr uint32_t kSlotBaseOff = 0x10U;
    constexpr uint32_t kSlotStride = 101U * 8U; // 0x328
    constexpr uint32_t kPtrArrayOff = 0x0CU;
    constexpr uint32_t kObjNamePtrOff = 0x28U;  // obj + 0x24 (SafeString) + 4 (mStringTop)

    auto slotArrayAddr = [&](int32_t s) noexcept -> uint32_t {
        const uint32_t idx = (static_cast<uint32_t>(s) < 7U) ? static_cast<uint32_t>(s) : 0U;
        return mgrAddr + kSlotBaseOff + idx * kSlotStride + kPtrArrayOff;
    };

    // Searches one slot array. Returns false on guest memory fault.
    // Sets outFound != 0 if matched; outCount returns the slot's raw int32 count.
    auto searchSlot = [&](int32_t s, uint32_t& outFound, int32_t& outCount) noexcept -> bool {
        outFound = 0U;
        outCount = 0;
        const uint32_t ptrArr = slotArrayAddr(s);
        uint32_t rawCount = 0U;
        if (!memory.ReadFast<uint32_t>(ptrArr + 0U, &rawCount, &outFaultAddress)) {
            return false;
        }
        outCount = static_cast<int32_t>(rawCount);
        if (outCount <= 0) {
            return true;
        }
        uint32_t entriesBase = 0U;
        if (!memory.ReadFast<uint32_t>(ptrArr + 8U, &entriesBase, &outFaultAddress)) {
            return false;
        }
        if (!keyTruncated && outCount <= 16384) {
            const uint32_t uCount = static_cast<uint32_t>(outCount);
            auto* slot = detail::gSeadSlotArrayCache.FindSlot(entriesBase, uCount, ptrArr, 0U);
            if (slot != nullptr && slot->IsValid(memory)) {
                uint32_t foundObj = 0U;
                if (slot->Lookup(memory, keyHash, keyBuf, keyLen, foundObj, outFaultAddress)) {
                    outFound = foundObj;
                    return true;
                }
                return outFaultAddress == 0U;
            }
            const uint32_t arrSpan = uCount * 4U;
            const auto arrGen = memory.RangeWriteGeneration(entriesBase, arrSpan);
            if (arrGen.has_value()) {
                auto& fresh = (slot != nullptr) ? *slot : detail::gSeadSlotArrayCache.AllocSlot();
                fresh.TableAddr = entriesBase;
                fresh.Count = uCount;
                fresh.AuxAddr = ptrArr;
                fresh.AuxAddr2 = 0U;
                fresh.RangeSpan = arrSpan;
                fresh.TableRangeGen = *arrGen;
                fresh.PrepareBuckets(uCount);
                uint32_t minTracked = 0xFFFFFFFFU;
                uint32_t maxTrackedEnd = 0U;
                bool ok = true;
                char nameBuf[256];
                for (uint32_t j = 0U; j < uCount; ++j) {
                    uint32_t objAddr = 0U;
                    if (!memory.ReadFast<uint32_t>(entriesBase + j * 4U, &objAddr, &outFaultAddress)) {
                        fresh = {};
                        return false;
                    }
                    if (objAddr == 0U) {
                        continue;
                    }
                    uint32_t nameAddr = 0U;
                    if (!memory.ReadFast<uint32_t>(objAddr + kObjNamePtrOff, &nameAddr, &outFaultAddress)) {
                        fresh = {};
                        return false;
                    }
                    size_t nLen = 0U;
                    if (!detail::ReadGuestCStringSmall(memory, nameAddr, nameBuf, sizeof(nameBuf), nLen, outFaultAddress)) {
                        fresh = {};
                        return false;
                    }
                    if (nLen + 1U >= sizeof(nameBuf)) {
                        ok = false;
                        break;
                    }
                    minTracked = std::min(minTracked, std::min(objAddr + kObjNamePtrOff, nameAddr));
                    maxTrackedEnd = std::max(maxTrackedEnd,
                                             std::max(objAddr + kObjNamePtrOff + 4U,
                                                      nameAddr + static_cast<uint32_t>(nLen) + 1U));
                    fresh.InsertFirst(detail::HashGuestCString(std::string_view(nameBuf, nLen)),
                                      nameAddr, objAddr);
                }
                constexpr uint32_t kMaxTrackedSpan = 32U * 1024U * 1024U;
                if (ok && minTracked < maxTrackedEnd && (maxTrackedEnd - minTracked) <= kMaxTrackedSpan) {
                    const uint32_t strSpan = maxTrackedEnd - minTracked;
                    const auto strGen = memory.RangeWriteGeneration(minTracked, strSpan);
                    if (strGen.has_value()) {
                        fresh.StrMinAddr = minTracked;
                        fresh.StrSpan = strSpan;
                        fresh.StrRangeGen = *strGen;
                        fresh.VerifiedGlobalCert = memory.GlobalWriteCertificate();
                        uint32_t foundObj = 0U;
                        if (fresh.Lookup(memory, keyHash, keyBuf, keyLen, foundObj, outFaultAddress)) {
                            outFound = foundObj;
                            return true;
                        }
                        return outFaultAddress == 0U;
                    }
                }
                fresh = {};
            }
        }
        // Fallback linear scan.
        for (int32_t j = 0; j < outCount; ++j) {
            uint32_t objAddr = 0U;
            if (!memory.ReadFast<uint32_t>(entriesBase + static_cast<uint32_t>(j) * 4U,
                                           &objAddr, &outFaultAddress)) {
                return false;
            }
            if (objAddr == 0U) {
                continue;
            }
            uint32_t nameAddr = 0U;
            if (!memory.ReadFast<uint32_t>(objAddr + kObjNamePtrOff, &nameAddr, &outFaultAddress)) {
                return false;
            }
            int32_t cmp = 1;
            if (!ExecuteCtrFastStrcmp(memory, nameAddr, keyAddr, cmp, outFaultAddress)) {
                return false;
            }
            if (cmp == 0) {
                outFound = objAddr;
                return true;
            }
        }
        return true;
    };

    int32_t curSlot = slotArg;
    if (curSlot == -1) {
        uint8_t rawSlot = 0U;
        if (!memory.ReadFast<uint8_t>(mgrAddr + defaultSlotOff, &rawSlot, &outFaultAddress)) {
            return false;
        }
        curSlot = static_cast<int32_t>(static_cast<int8_t>(rawSlot));
    }
    if (curSlot == 7) {
        for (int32_t s = 0; s < 7; ++s) {
            uint32_t found = 0U;
            int32_t cnt = 0;
            if (!searchSlot(s, found, cnt)) {
                return false;
            }
            if (found != 0U) {
                outResult = found;
                return true;
            }
        }
        return true;
    }

    // Exact tail-recursive fallback chain: (4|5) -> 2 -> 1 -> 0.
    for (int depth = 0; depth < 5; ++depth) {
        uint32_t found = 0U;
        int32_t cnt = 0;
        if (!searchSlot(curSlot, found, cnt)) {
            return false;
        }
        if (found != 0U) {
            outResult = found;
            return true;
        }
        if (cnt == 0) {
            return true;
        }
        auto slotNonEmpty = [&](int32_t s, bool& nonEmpty) noexcept -> bool {
            uint32_t c = 0U;
            if (!memory.ReadFast<uint32_t>(slotArrayAddr(s), &c, &outFaultAddress)) {
                return false;
            }
            nonEmpty = (c != 0U);
            return true;
        };
        if (curSlot == 1) {
            bool has0 = false;
            if (!slotNonEmpty(0, has0)) return false;
            if (!has0) return true;
            curSlot = 0;
        } else if (curSlot == 2) {
            bool has1 = false;
            if (!slotNonEmpty(1, has1)) return false;
            if (has1) {
                curSlot = 1;
            } else {
                bool has0 = false;
                if (!slotNonEmpty(0, has0)) return false;
                if (!has0) return true;
                curSlot = 0;
            }
        } else if (curSlot == 4 || curSlot == 5) {
            bool has2 = false;
            if (!slotNonEmpty(2, has2)) return false;
            if (has2) {
                curSlot = 2;
            } else {
                bool has1 = false;
                if (!slotNonEmpty(1, has1)) return false;
                if (has1) {
                    curSlot = 1;
                } else {
                    bool has0 = false;
                    if (!slotNonEmpty(0, has0)) return false;
                    if (!has0) return true;
                    curSlot = 0;
                }
            }
        } else {
            return true;
        }
    }
    return true;
}

// Native bit-exact equivalent of NintendoWare BCH pointer relocation loop.
// Arguments match ARM AAPCS:
//   r0 = outResultAddr ({uint32_t savedCursor, uint32_t statusFlags})
//   r2 = relocTableAddr, r3 = relocCount
//   [sp+0] = sectionAddrsPtr (9 words: [0..7] sections, [8] gpuAlt)
//   [sp+4] = bchHeaderPtr ([+64] u8 flags, [+66] u16 expectedAddrCount)
//   [sp+8] = cursorPtrAddr (uint32_t* address-list write cursor)
[[nodiscard]] inline bool ExecuteCtrFastNwBchRelocate(NativeA32Memory& memory,
                                                      uint32_t outResultAddr,
                                                      uint32_t relocTableAddr,
                                                      uint32_t relocCount,
                                                      uint32_t callerSpAddr,
                                                      uint32_t vramFlagAddr,
                                                      uint32_t& outFaultAddress) noexcept {
    outFaultAddress = 0U;
    uint32_t sectionAddrsPtr = 0U;
    uint32_t bchHeaderPtr = 0U;
    uint32_t cursorPtrAddr = 0U;
    if (!memory.ReadFast<uint32_t>(callerSpAddr + 0U, &sectionAddrsPtr, &outFaultAddress) ||
        !memory.ReadFast<uint32_t>(callerSpAddr + 4U, &bchHeaderPtr, &outFaultAddress) ||
        !memory.ReadFast<uint32_t>(callerSpAddr + 8U, &cursorPtrAddr, &outFaultAddress)) {
        return false;
    }

    uint8_t headerFlags = 0U;
    if (!memory.ReadFast<uint8_t>(bchHeaderPtr + 64U, &headerFlags, &outFaultAddress)) {
        return false;
    }
    const bool recordAddrs = (headerFlags & 4U) == 0U;

    uint8_t vramFlagByte = 0U;
    if (vramFlagAddr != 0U &&
        !memory.ReadFast<uint8_t>(vramFlagAddr, &vramFlagByte, &outFaultAddress)) {
        return false;
    }
    const uint32_t vramVirt = (vramFlagByte != 0U) ? 0x1F180000U : 0x1F000000U;
    const uint32_t vramPhys = ExecuteCtrFastGetPhysicalAddress(vramVirt);

    uint32_t savedCursor = 0U;
    if (!memory.ReadFast<uint32_t>(cursorPtrAddr, &savedCursor, &outFaultAddress)) {
        return false;
    }
    uint32_t curCursor = savedCursor;

    std::array<uint32_t, 9U> secAddrs{};
    for (uint32_t s = 0U; s < 9U; ++s) {
        if (!memory.ReadFast<uint32_t>(sectionAddrsPtr + s * 4U, &secAddrs[s], &outFaultAddress)) {
            return false;
        }
    }

    uint32_t statusFlags = 0U;
    uint32_t addrCount = 0U;
    const uint32_t gpuAlt = secAddrs[8U];
    const std::span<const uint8_t> relocView =
        (relocCount > 0U && relocCount <= (16U * 1024U * 1024U))
            ? memory.SynchronousReadView(relocTableAddr, static_cast<size_t>(relocCount) * 4U)
            : std::span<const uint8_t>{};
    const bool fastRelocView = (relocView.size() == static_cast<size_t>(relocCount) * 4U);

    auto pushRecordedAddr = [&](uint32_t addrVal) noexcept -> bool {
        ++addrCount;
        const uint32_t aligned = (curCursor + 3U) & ~3U;
        curCursor = aligned + 4U;
        if (!memory.WriteFast<uint32_t>(cursorPtrAddr, curCursor, &outFaultAddress) ||
            !memory.WriteFast<uint32_t>(aligned, addrVal, &outFaultAddress)) {
            return false;
        }
        return true;
    };

    static constexpr uint8_t kTgtSecMap[16] = {
        0U, 1U, 2U, 2U, 3U, 3U, 3U, 3U, 3U, 4U, 4U, 4U, 4U, 4U, 0U, 0U
    };

    for (uint32_t idx = 0U; idx < relocCount; ++idx) {
        uint32_t entry = 0U;
        if (fastRelocView) {
            std::memcpy(&entry, relocView.data() + static_cast<size_t>(idx) * 4U, sizeof(entry));
        } else if (!memory.ReadFast<uint32_t>(relocTableAddr + idx * 4U, &entry, &outFaultAddress)) {
            return false;
        }
        const uint32_t srcSec = entry >> 29U;
        const uint32_t tgtType = (entry >> 25U) & 0x0FU;
        uint32_t off = entry & 0x01FFFFFFU;
        if (tgtType != 1U) {
            off <<= 2U;
        }
        const uint32_t targetAddr =
            (srcSec == 2U && gpuAlt != 0U) ? (gpuAlt + off) : (secAddrs[srcSec] + off);
        uint32_t rawWord = 0U;
        if (!memory.ReadFast<uint32_t>(targetAddr, &rawWord, &outFaultAddress)) {
            return false;
        }
        const uint32_t resolved = secAddrs[kTgtSecMap[tgtType]] + rawWord;
        switch (tgtType) {
        case 0U:
        case 1U:
        case 2U:
        case 4U:
        case 9U:
            if (!memory.WriteFast<uint32_t>(targetAddr, resolved, &outFaultAddress)) {
                return false;
            }
            break;
        case 3U: {
            const uint32_t val = (gpuAlt != 0U) ? (gpuAlt + rawWord) : resolved;
            if (!memory.WriteFast<uint32_t>(targetAddr, val, &outFaultAddress)) {
                return false;
            }
            break;
        }
        case 5U:
        case 10U: {
            const uint32_t phys = ExecuteCtrFastGetPhysicalAddress(resolved);
            if (!memory.WriteFast<uint32_t>(targetAddr, phys >> 3U, &outFaultAddress)) {
                return false;
            }
            if (recordAddrs && !pushRecordedAddr(resolved)) {
                return false;
            }
            break;
        }
        case 6U:
        case 11U:
        case 8U:
        case 13U: {
            const uint32_t phys = ExecuteCtrFastGetPhysicalAddress(resolved);
            if (!memory.WriteFast<uint32_t>(targetAddr, phys - vramPhys, &outFaultAddress)) {
                return false;
            }
            if (recordAddrs && !pushRecordedAddr(resolved)) {
                return false;
            }
            break;
        }
        case 7U:
        case 12U: {
            const uint32_t phys = ExecuteCtrFastGetPhysicalAddress(resolved);
            if (!memory.WriteFast<uint32_t>(targetAddr, (phys - vramPhys) | 0x80000000U, &outFaultAddress)) {
                return false;
            }
            if (recordAddrs && !pushRecordedAddr(resolved)) {
                return false;
            }
            break;
        }
        case 14U:
            if (!memory.WriteFast<uint32_t>(targetAddr, vramPhys >> 3U, &outFaultAddress)) {
                return false;
            }
            break;
        default:
            statusFlags |= 0x80000080U;
            break;
        }
    }

    if (recordAddrs) {
        uint16_t expectedAddrCount = 0U;
        if (!memory.ReadFast<uint16_t>(bchHeaderPtr + 66U, &expectedAddrCount, &outFaultAddress)) {
            return false;
        }
        if (static_cast<uint32_t>(expectedAddrCount) != addrCount) {
            statusFlags |= 0x80000080U;
        }
    }
    if (!memory.WriteFast<uint32_t>(outResultAddr + 0U, savedCursor, &outFaultAddress) ||
        !memory.WriteFast<uint32_t>(outResultAddr + 4U, statusFlags, &outFaultAddress)) {
        return false;
    }
    return true;
}

// Host-native execution of Nintendo KCL collision triangle AABB computation +
// epilogue radius update (`KclCollision::init` +0xB0..+0x3C4). Runs the entire
// triangle-prism vertex reconstruction and bounding-box reduction natively
// instead of executing ~165 ARM32 instructions per collision triangle.
[[nodiscard]] inline bool ExecuteCtrFastKclCollisionFinish(NativeA32Memory& memory,
                                                           uint32_t thisPtr,
                                                           uint32_t kclData,
                                                           uint32_t globAddr,
                                                           uint32_t& outFaultAddress) noexcept {
    constexpr uint32_t kFltMaxBits = 0x7F7FFFFFU;
    constexpr uint32_t kNegFltMaxBits = 0xFF7FFFFFU;
    float minX = 0.0F;
    float maxX = 0.0F;
    std::memcpy(&minX, &kFltMaxBits, sizeof(minX));
    std::memcpy(&maxX, &kNegFltMaxBits, sizeof(maxX));
    float minY = minX;
    float minZ = minX;
    float maxY = maxX;
    float maxZ = maxX;

    if (!memory.WriteFast<uint32_t>(thisPtr + 208U, kFltMaxBits, &outFaultAddress) ||
        !memory.WriteFast<uint32_t>(thisPtr + 212U, kFltMaxBits, &outFaultAddress) ||
        !memory.WriteFast<uint32_t>(thisPtr + 216U, kFltMaxBits, &outFaultAddress) ||
        !memory.WriteFast<uint32_t>(thisPtr + 220U, kNegFltMaxBits, &outFaultAddress) ||
        !memory.WriteFast<uint32_t>(thisPtr + 224U, kNegFltMaxBits, &outFaultAddress) ||
        !memory.WriteFast<uint32_t>(thisPtr + 228U, kNegFltMaxBits, &outFaultAddress)) {
        return false;
    }

    uint32_t countRaw = 0U;
    if (!memory.ReadFast<uint32_t>(thisPtr + 200U, &countRaw, &outFaultAddress)) {
        return false;
    }
    const int32_t count = static_cast<int32_t>(countRaw);
    if (count > 1) {
        uint32_t hdr = 0U;
        uint32_t posBase = 0U;
        uint32_t nrmBase = 0U;
        uint32_t triBase = 0U;
        if (!memory.ReadFast<uint32_t>(thisPtr + 180U, &hdr, &outFaultAddress) ||
            !memory.ReadFast<uint32_t>(hdr + 0U, &posBase, &outFaultAddress) ||
            !memory.ReadFast<uint32_t>(hdr + 4U, &nrmBase, &outFaultAddress) ||
            !memory.ReadFast<uint32_t>(hdr + 8U, &triBase, &outFaultAddress)) {
            return false;
        }
        const auto readVec3 = [&](uint32_t addr, float outV[3]) noexcept -> bool {
            uint32_t w[3]{};
            if (!memory.ReadFast<uint32_t>(addr + 0U, &w[0], &outFaultAddress) ||
                !memory.ReadFast<uint32_t>(addr + 4U, &w[1], &outFaultAddress) ||
                !memory.ReadFast<uint32_t>(addr + 8U, &w[2], &outFaultAddress)) {
                return false;
            }
            std::memcpy(&outV[0], &w[0], sizeof(float));
            std::memcpy(&outV[1], &w[1], sizeof(float));
            std::memcpy(&outV[2], &w[2], sizeof(float));
            return true;
        };
        const auto accumPoint = [&](float x, float y, float z) noexcept {
            if (minX > x) minX = x;
            if (minY > y) minY = y;
            if (minZ > z) minZ = z;
            if (!(maxX > x)) maxX = x;
            if (!(maxY > y)) maxY = y;
            if (!(maxZ > z)) maxZ = z;
        };
        for (int32_t idx = 1; idx < count; ++idx) {
            const uint32_t triAddr = triBase + (static_cast<uint32_t>(idx) << 4U);
            uint32_t triW[4]{};
            if (!memory.ReadFast<uint32_t>(triAddr + 0U, &triW[0], &outFaultAddress) ||
                !memory.ReadFast<uint32_t>(triAddr + 4U, &triW[1], &outFaultAddress) ||
                !memory.ReadFast<uint32_t>(triAddr + 8U, &triW[2], &outFaultAddress) ||
                !memory.ReadFast<uint32_t>(triAddr + 12U, &triW[3], &outFaultAddress)) {
                return false;
            }
            float len = 0.0F;
            std::memcpy(&len, &triW[0], sizeof(len));
            const uint32_t posIdx = triW[1] & 0xFFFFU;
            const uint32_t fnIdx = triW[1] >> 16U;
            const uint32_t e1Idx = triW[2] & 0xFFFFU;
            const uint32_t e2Idx = triW[2] >> 16U;
            const uint32_t e3Idx = triW[3] & 0xFFFFU;
            float v0[3]{};
            float fn[3]{};
            float e1[3]{};
            float e2[3]{};
            float e3[3]{};
            if (!readVec3(posBase + posIdx * 12U, v0) ||
                !readVec3(nrmBase + fnIdx * 12U, fn) ||
                !readVec3(nrmBase + e1Idx * 12U, e1) ||
                !readVec3(nrmBase + e2Idx * 12U, e2) ||
                !readVec3(nrmBase + e3Idx * 12U, e3)) {
                return false;
            }
            // Vertex 1: cross(e1, fn) intersected with edge3 plane.
            const float c1x = fn[2] * e1[1] - fn[1] * e1[2];
            const float c1y = fn[0] * e1[2] - fn[2] * e1[0];
            const float c1z = fn[1] * e1[0] - fn[0] * e1[1];
            const float d1 = c1x * e3[0] + c1y * e3[1] + c1z * e3[2];
            float p1x = v0[0];
            float p1y = v0[1];
            float p1z = v0[2];
            if (d1 > 0.0F) {
                const float s1 = len / d1;
                p1x += c1x * s1;
                p1y += c1y * s1;
                p1z += c1z * s1;
            }
            // Vertex 2: cross(fn, e2) intersected with edge3 plane.
            const float c2x = e2[2] * fn[1] - e2[1] * fn[2];
            const float c2y = e2[0] * fn[2] - e2[2] * fn[0];
            const float c2z = e2[1] * fn[0] - e2[0] * fn[1];
            const float d2 = c2x * e3[0] + c2y * e3[1] + c2z * e3[2];
            float p2x = v0[0];
            float p2y = v0[1];
            float p2z = v0[2];
            if (d2 > 0.0F) {
                const float s2 = len / d2;
                p2x += c2x * s2;
                p2y += c2y * s2;
                p2z += c2z * s2;
            }
            accumPoint(v0[0], v0[1], v0[2]);
            accumPoint(p1x, p1y, p1z);
            accumPoint(p2x, p2y, p2z);
        }
        uint32_t outW[6]{};
        std::memcpy(&outW[0], &minX, sizeof(float));
        std::memcpy(&outW[1], &minY, sizeof(float));
        std::memcpy(&outW[2], &minZ, sizeof(float));
        std::memcpy(&outW[3], &maxX, sizeof(float));
        std::memcpy(&outW[4], &maxY, sizeof(float));
        std::memcpy(&outW[5], &maxZ, sizeof(float));
        for (uint32_t k = 0U; k < 6U; ++k) {
            if (!memory.WriteFast<uint32_t>(thisPtr + 208U + k * 4U, outW[k], &outFaultAddress)) {
                return false;
            }
        }
    }

    uint32_t hdr = 0U;
    uint32_t r56Bits = 0U;
    uint32_t g0Bits = 0U;
    uint32_t g4Bits = 0U;
    uint32_t h16Bits = 0U;
    if (!memory.ReadFast<uint32_t>(thisPtr + 180U, &hdr, &outFaultAddress) ||
        !memory.ReadFast<uint32_t>(hdr + 56U, &r56Bits, &outFaultAddress)) {
        return false;
    }
    float r56 = 0.0F;
    std::memcpy(&r56, &r56Bits, sizeof(r56));
    const float r56Sq = r56 * r56;
    uint32_t r56SqBits = 0U;
    std::memcpy(&r56SqBits, &r56Sq, sizeof(r56SqBits));
    if (!memory.WriteFast<uint32_t>(thisPtr + 232U, r56SqBits, &outFaultAddress)) {
        return false;
    }
    if (!memory.ReadFast<uint32_t>(globAddr + 0U, &g0Bits, &outFaultAddress) ||
        !memory.ReadFast<uint32_t>(kclData + 56U, &r56Bits, &outFaultAddress)) {
        return false;
    }
    float g0 = 0.0F;
    float k56 = 0.0F;
    std::memcpy(&g0, &g0Bits, sizeof(g0));
    std::memcpy(&k56, &r56Bits, sizeof(k56));
    if (g0 > k56) {
        g0 = k56;
        std::memcpy(&g0Bits, &g0, sizeof(g0Bits));
    }
    if (!memory.WriteFast<uint32_t>(globAddr + 0U, g0Bits, &outFaultAddress)) {
        return false;
    }
    if (!memory.ReadFast<uint32_t>(globAddr + 4U, &g4Bits, &outFaultAddress) ||
        !memory.ReadFast<uint32_t>(kclData + 16U, &h16Bits, &outFaultAddress)) {
        return false;
    }
    float g4 = 0.0F;
    float h16 = 0.0F;
    std::memcpy(&g4, &g4Bits, sizeof(g4));
    std::memcpy(&h16, &h16Bits, sizeof(h16));
    if (g4 > h16) {
        g4 = h16;
        std::memcpy(&g4Bits, &g4, sizeof(g4Bits));
    }
    if (!memory.WriteFast<uint32_t>(globAddr + 4U, g4Bits, &outFaultAddress)) {
        return false;
    }
    return true;
}

} // namespace Sm3dlNativeGame
