#pragma once

#include "sm3dl_native_a32_memory.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <vector>

namespace Sm3dlNativeGame {

// Discovered ARM32 entry points for standard CTR SZS/Yaz0 decompressor routines.
struct CtrYaz0Functions {
    uint32_t DecompPc = 0U;
    uint32_t StreamDecompPc = 0U;

    [[nodiscard]] constexpr bool Any() const noexcept {
        return DecompPc != 0U || StreamDecompPc != 0U;
    }
};

struct CtrYaz0RuntimeStats {
    uint64_t DecompCalls = 0U;
    uint64_t StreamCalls = 0U;
    uint64_t BytesDecompressed = 0U;
};

namespace detail {

inline std::atomic<uint64_t> gCtrYaz0DecompCalls{0U};
inline std::atomic<uint64_t> gCtrYaz0StreamCalls{0U};
inline std::atomic<uint64_t> gCtrYaz0BytesOut{0U};

inline uint32_t ReadLe32(const uint8_t* p) noexcept {
    uint32_t v = 0U;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline uint16_t ReadLe16(const uint8_t* p) noexcept {
    uint16_t v = 0U;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline void WriteLe32(uint8_t* p, uint32_t v) noexcept {
    std::memcpy(p, &v, sizeof(v));
}

inline void WriteLe16(uint8_t* p, uint16_t v) noexcept {
    std::memcpy(p, &v, sizeof(v));
}

inline void WriteLe64(uint8_t* p, uint64_t v) noexcept {
    std::memcpy(p, &v, sizeof(v));
}

// Compute the largest contiguous directly readable byte count starting at `addr`
// (capped at `maxBytes`) using the 4 KiB flat read table.
inline size_t ContiguousReadableBytes(const NativeA32Memory& memory,
                                      uint32_t addr,
                                      size_t maxBytes) noexcept {
    if (maxBytes == 0U) {
        return 0U;
    }
    const uintptr_t* flat = memory.FlatReadEntries();
    if (flat == nullptr) {
        return 0U;
    }
    const uint32_t firstPage = addr >> 12U;
    const uintptr_t baseBias = flat[firstPage];
    if (baseBias == 0U) {
        return 0U;
    }
    size_t avail = 0x1000U - (addr & 0xFFFU);
    if (avail >= maxBytes) {
        return maxBytes;
    }
    uint32_t page = firstPage + 1U;
    while (avail < maxBytes && page < (1U << 20U)) {
        if (flat[page] != baseBias) {
            break;
        }
        avail += 0x1000U;
        ++page;
    }
    return std::min(avail, maxBytes);
}

// Compute up to `maxBack` contiguous readable bytes immediately preceding `addr`.
inline size_t ContiguousReadableLookback(const NativeA32Memory& memory,
                                         uint32_t addr,
                                         size_t maxBack) noexcept {
    if (addr == 0U || maxBack == 0U) {
        return 0U;
    }
    const size_t clampedMax = std::min<size_t>(maxBack, addr);
    const uintptr_t* flat = memory.FlatReadEntries();
    if (flat == nullptr) {
        return 0U;
    }
    const uint32_t endAddr = addr - 1U;
    const uint32_t endPage = endAddr >> 12U;
    const uintptr_t baseBias = flat[endPage];
    if (baseBias == 0U) {
        return 0U;
    }
    size_t avail = (endAddr & 0xFFFU) + 1U;
    if (avail >= clampedMax) {
        return clampedMax;
    }
    uint32_t page = endPage;
    while (avail < clampedMax && page > 0U) {
        --page;
        if (flat[page] != baseBias) {
            break;
        }
        avail += 0x1000U;
    }
    return std::min(avail, clampedMax);
}

inline void CopyOverlapBackref(uint8_t* dst, uint32_t dist, uint32_t count) noexcept {
    if (dist == 1U) {
        std::memset(dst, dst[-1], count);
    } else if (dist >= count) {
        std::memcpy(dst, dst - dist, count);
    } else {
        const uint8_t* src = dst - dist;
        for (uint32_t i = 0U; i < count; ++i) {
            dst[i] = src[i];
        }
    }
}

inline bool FindFirstUnwritableAddress(NativeA32Memory& memory,
                                       uint32_t startAddr,
                                       size_t size,
                                       uint32_t& outFaultAddress) noexcept {
    uint32_t pageAddr = startAddr;
    size_t remaining = size;
    while (remaining > 0U) {
        uint8_t probe = 0U;
        uint32_t fault = 0U;
        // Probe read/write page validity via a checked byte check.
        const size_t step = std::min<size_t>(remaining, 0x1000U - (pageAddr & 0xFFFU));
        if (!memory.ReadFast<uint8_t>(pageAddr, &probe, &fault)) {
            outFaultAddress = fault != 0U ? fault : pageAddr;
            return true;
        }
        if (!memory.WriteFast<uint8_t>(pageAddr, probe, &fault)) {
            outFaultAddress = fault != 0U ? fault : pageAddr;
            return true;
        }
        pageAddr += static_cast<uint32_t>(step);
        remaining -= step;
    }
    outFaultAddress = startAddr;
    return false;
}

inline thread_local std::vector<uint8_t> gYaz0Scratch;

} // namespace detail

[[nodiscard]] inline CtrYaz0RuntimeStats GetCtrYaz0RuntimeStats() noexcept {
    return {
        detail::gCtrYaz0DecompCalls.load(std::memory_order_relaxed),
        detail::gCtrYaz0StreamCalls.load(std::memory_order_relaxed),
        detail::gCtrYaz0BytesOut.load(std::memory_order_relaxed),
    };
}

inline void ResetCtrYaz0RuntimeStats() noexcept {
    detail::gCtrYaz0DecompCalls.store(0U, std::memory_order_relaxed);
    detail::gCtrYaz0StreamCalls.store(0U, std::memory_order_relaxed);
    detail::gCtrYaz0BytesOut.store(0U, std::memory_order_relaxed);
}

// Generic ARM32 code-segment scanner for standard CTR SZS/Yaz0 decompressor
// routines (whole-buffer `decomp(dst, src)` and streaming `streamDecomp(ctx, src, len)`).
inline void FindCtrYaz0Functions(uint32_t segmentBasePc,
                                 std::span<const uint8_t> segmentBytes,
                                 CtrYaz0Functions& out) noexcept {
    // Core loop prefix shared by whole-buffer Yaz0 `decomp` after big-endian size load:
    //   mov r2, r4; add r1, r1, #16; mov r5, #0; mov lr, #4096; sub lr, lr, #1;
    //   lsrs r5, r5, #1; bne +4; ldrb r6, [r1], #1; mov r5, #128; tst r6, r5
    static constexpr std::array<uint32_t, 10> kDecompCore = {
        0xE1A02004U, 0xE2811010U, 0xE3A05000U, 0xE3A0EA01U, 0xE24EE001U,
        0xE1B050A5U, 0x1A000001U, 0xE4D16001U, 0xE3A05080U, 0xE1160005U,
    };
    // Streaming Yaz0 header countdown sequence after initial `ldrb r3, [r0, #18]; cmp r3, #0; beq`:
    //   ldrb r3, [r0, #18]; sub r3, r3, #1; and r3, r3, #255; cmp r3, #15; strb r3, [r0, #18]
    static constexpr std::array<uint32_t, 5> kStreamHeaderCountdown = {
        0xE5D03012U, 0xE2433001U, 0xE20330FFU, 0xE353000FU, 0xE5C03012U,
    };

    const size_t wordCount = segmentBytes.size() / 4U;
    if (wordCount < 20U) {
        return;
    }
    const uint8_t* const base = segmentBytes.data();
    const auto wordAt = [base](size_t idx) noexcept -> uint32_t {
        return detail::ReadLe32(base + idx * 4U);
    };

    for (size_t i = 0U; i + 16U < wordCount; ++i) {
        const uint32_t w0 = wordAt(i);
        if (out.DecompPc == 0U && w0 == 0xE92D41F0U) {
            const uint32_t w1 = wordAt(i + 1U);
            if ((w1 & 0xFFFF0FFFU) == 0xE5910004U) {
                for (const size_t delta : {size_t{3U}, size_t{6U}}) {
                    if (i + delta + kDecompCore.size() > wordCount) {
                        continue;
                    }
                    bool matched = true;
                    for (size_t k = 0U; k < kDecompCore.size(); ++k) {
                        if (wordAt(i + delta + k) != kDecompCore[k]) {
                            matched = false;
                            break;
                        }
                    }
                    if (matched) {
                        out.DecompPc = segmentBasePc + static_cast<uint32_t>(i * 4U);
                        break;
                    }
                }
            }
        }
        if (out.StreamDecompPc == 0U && (w0 & 0xFFFFBFFFU) == 0xE92D0FF0U) {
            if (wordAt(i + 1U) == 0xE5D03012U &&
                wordAt(i + 2U) == 0xE3530000U &&
                (wordAt(i + 3U) >> 24U) == 0x0AU) {
                bool matched = true;
                for (size_t k = 0U; k < kStreamHeaderCountdown.size(); ++k) {
                    if (wordAt(i + 8U + k) != kStreamHeaderCountdown[k]) {
                        matched = false;
                        break;
                    }
                }
                if (matched) {
                    out.StreamDecompPc = segmentBasePc + static_cast<uint32_t>(i * 4U);
                }
            }
        }
        if (out.DecompPc != 0U && out.StreamDecompPc != 0U) {
            break;
        }
    }
}

// Native equivalent of whole-buffer Yaz0 `decomp(uint8_t* dst, const uint8_t* src) -> uint32_t`.
// Returns false with `outFaultAddress` populated on guest memory access fault.
inline bool ExecuteCtrYaz0Decomp(NativeA32Memory& memory,
                                 uint32_t dstAddr,
                                 uint32_t srcAddr,
                                 uint32_t& outReturnValue,
                                 uint32_t& outFaultAddress) noexcept {
    outReturnValue = 0U;
    outFaultAddress = 0U;

    uint32_t sizeBe = 0U;
    if (!memory.ReadFast<uint32_t>(srcAddr + 4U, &sizeBe, &outFaultAddress)) {
        return false;
    }
    const uint32_t decompSize =
        ((sizeBe & 0x000000FFU) << 24U) | ((sizeBe & 0x0000FF00U) << 8U) |
        ((sizeBe & 0x00FF0000U) >> 8U) | ((sizeBe & 0xFF000000U) >> 24U);
    if (decompSize == 0U) {
        detail::gCtrYaz0DecompCalls.fetch_add(1U, std::memory_order_relaxed);
        return true;
    }

    const uint32_t dataStart = srcAddr + 16U;
    // Fast contiguous scratch path for normal archives (<= 32 MiB) where src and dst
    // do not overlap; falls back to exact byte-by-byte guest memory accesses otherwise.
    constexpr uint32_t kMaxFastScratchBytes = 32U * 1024U * 1024U;
    const size_t maxSrcProbe =
        std::min<size_t>(static_cast<size_t>(decompSize) + (static_cast<size_t>(decompSize) >> 3U) + 64U,
                         static_cast<size_t>(40U * 1024U * 1024U));
    const size_t srcContig = detail::ContiguousReadableBytes(memory, dataStart, maxSrcProbe);
    const std::span<const uint8_t> srcView =
        srcContig > 0U ? memory.SynchronousReadView(dataStart, srcContig) : std::span<const uint8_t>{};

    if (decompSize <= kMaxFastScratchBytes && !srcView.empty()) {
        auto& outBuf = detail::gYaz0Scratch;
        if (outBuf.size() < decompSize) {
            outBuf.resize(decompSize);
        }
        uint8_t* const outData = outBuf.data();
        const uint8_t* const srcPtr = srcView.data();
        const size_t srcSize = srcView.size();
        size_t srcPos = 0U;
        uint32_t outPos = 0U;
        uint32_t mask = 0U;
        uint8_t flags = 0U;

        const auto readSrcByte = [&](uint8_t& b) noexcept -> bool {
            if (srcPos < srcSize) [[likely]] {
                b = srcPtr[srcPos++];
                return true;
            }
            const uint32_t guestPc = dataStart + static_cast<uint32_t>(srcPos);
            if (!memory.ReadFast<uint8_t>(guestPc, &b, &outFaultAddress)) {
                return false;
            }
            ++srcPos;
            return true;
        };

        while (outPos < decompSize) {
            mask >>= 1U;
            if (mask == 0U) {
                if (!readSrcByte(flags)) {
                    return false;
                }
                mask = 0x80U;
            }
            if ((flags & mask) != 0U) {
                uint8_t lit = 0U;
                if (!readSrcByte(lit)) {
                    return false;
                }
                outData[outPos++] = lit;
            } else {
                uint8_t b0 = 0U;
                uint8_t b1 = 0U;
                if (!readSrcByte(b0) || !readSrcByte(b1)) {
                    return false;
                }
                const uint32_t pair = (static_cast<uint32_t>(b0) << 8U) | b1;
                const uint32_t dist = (pair & 0x0FFFU) + 1U;
                uint32_t len = (pair >> 12U);
                if (len == 0U) {
                    uint8_t b2 = 0U;
                    if (!readSrcByte(b2)) {
                        return false;
                    }
                    len = static_cast<uint32_t>(b2) + 18U;
                } else {
                    len += 2U;
                }
                const uint32_t remaining = decompSize - outPos;
                if (len > remaining) {
                    len = remaining;
                }
                if (dist <= outPos) [[likely]] {
                    detail::CopyOverlapBackref(outData + outPos, dist, len);
                    outPos += len;
                } else {
                    for (uint32_t k = 0U; k < len; ++k) {
                        uint8_t v = 0U;
                        if (dist <= outPos) {
                            v = outData[outPos - dist];
                        } else if (!memory.ReadFast<uint8_t>(dstAddr + outPos - dist, &v, &outFaultAddress)) {
                            return false;
                        }
                        outData[outPos++] = v;
                    }
                }
            }
        }
        if (!memory.WriteBytes(dstAddr, std::span<const uint8_t>(outData, decompSize))) {
            detail::FindFirstUnwritableAddress(memory, dstAddr, decompSize, outFaultAddress);
            return false;
        }
        detail::gCtrYaz0DecompCalls.fetch_add(1U, std::memory_order_relaxed);
        detail::gCtrYaz0BytesOut.fetch_add(decompSize, std::memory_order_relaxed);
        outReturnValue = decompSize;
        return true;
    }

    // Exact byte-by-byte fallback for cross-region or oversized buffers.
    uint32_t srcCur = dataStart;
    uint32_t dstCur = dstAddr;
    uint32_t rem = decompSize;
    uint32_t mask = 0U;
    uint8_t flags = 0U;
    while (rem > 0U) {
        mask >>= 1U;
        if (mask == 0U) {
            if (!memory.ReadFast<uint8_t>(srcCur++, &flags, &outFaultAddress)) {
                return false;
            }
            mask = 0x80U;
        }
        if ((flags & mask) != 0U) {
            uint8_t lit = 0U;
            if (!memory.ReadFast<uint8_t>(srcCur++, &lit, &outFaultAddress)) {
                return false;
            }
            if (!memory.WriteFast<uint8_t>(dstCur++, lit, &outFaultAddress)) {
                return false;
            }
            --rem;
        } else {
            uint8_t b0 = 0U;
            uint8_t b1 = 0U;
            if (!memory.ReadFast<uint8_t>(srcCur++, &b0, &outFaultAddress) ||
                !memory.ReadFast<uint8_t>(srcCur++, &b1, &outFaultAddress)) {
                return false;
            }
            const uint32_t pair = (static_cast<uint32_t>(b0) << 8U) | b1;
            const uint32_t dist = (pair & 0x0FFFU) + 1U;
            uint32_t len = (pair >> 12U);
            if (len == 0U) {
                uint8_t b2 = 0U;
                if (!memory.ReadFast<uint8_t>(srcCur++, &b2, &outFaultAddress)) {
                    return false;
                }
                len = static_cast<uint32_t>(b2) + 18U;
            } else {
                len += 2U;
            }
            if (len > rem) {
                len = rem;
            }
            rem -= len;
            for (uint32_t k = 0U; k < len; ++k) {
                uint8_t v = 0U;
                if (!memory.ReadFast<uint8_t>(dstCur - dist, &v, &outFaultAddress) ||
                    !memory.WriteFast<uint8_t>(dstCur++, v, &outFaultAddress)) {
                    return false;
                }
            }
        }
    }
    detail::gCtrYaz0DecompCalls.fetch_add(1U, std::memory_order_relaxed);
    detail::gCtrYaz0BytesOut.fetch_add(decompSize, std::memory_order_relaxed);
    outReturnValue = decompSize;
    return true;
}

// Native equivalent of streaming Yaz0 `streamDecomp(DecompContext* ctx, const void* src, uint32_t len) -> int32_t`.
// Exact DecompContext field layout:
//   +0x00 u32 destp
//   +0x04 s32 destCount
//   +0x08 s32 forceDestSize
//   +0x0C u8  flagMask
//   +0x0D u8  flags
//   +0x0E u8  packHigh
//   +0x0F u8  step
//   +0x10 u16 lzOffset
//   +0x12 u8  headerSize
inline bool ExecuteCtrYaz0StreamDecomp(NativeA32Memory& memory,
                                       uint32_t ctxAddr,
                                       uint32_t srcAddr,
                                       uint32_t srcLen,
                                       uint32_t& outReturnValue,
                                       uint32_t& outFaultAddress) noexcept {
    outReturnValue = 0U;
    outFaultAddress = 0U;

    std::array<uint8_t, 19U> ctxRaw{};
    if (!memory.ReadBytes(ctxAddr, ctxRaw)) {
        for (uint32_t i = 0U; i < ctxRaw.size(); ++i) {
            if (!memory.ReadFast<uint8_t>(ctxAddr + i, &ctxRaw[i], &outFaultAddress)) {
                return false;
            }
        }
    }

    uint32_t destp = detail::ReadLe32(ctxRaw.data() + 0U);
    int32_t destCount = static_cast<int32_t>(detail::ReadLe32(ctxRaw.data() + 4U));
    const int32_t forceDestSize = static_cast<int32_t>(detail::ReadLe32(ctxRaw.data() + 8U));
    uint8_t flagMask = ctxRaw[12U];
    uint8_t flags = ctxRaw[13U];
    uint8_t packHigh = ctxRaw[14U];
    uint8_t step = ctxRaw[15U];
    uint16_t lzOffset = detail::ReadLe16(ctxRaw.data() + 16U);
    uint8_t headerSize = ctxRaw[18U];

    const auto writeBackContext = [&]() noexcept -> bool {
        detail::WriteLe32(ctxRaw.data() + 0U, destp);
        detail::WriteLe32(ctxRaw.data() + 4U, static_cast<uint32_t>(destCount));
        ctxRaw[12U] = flagMask;
        ctxRaw[13U] = flags;
        ctxRaw[14U] = packHigh;
        ctxRaw[15U] = step;
        detail::WriteLe16(ctxRaw.data() + 16U, lzOffset);
        ctxRaw[18U] = headerSize;
        if (!memory.WriteBytes(ctxAddr, ctxRaw)) {
            detail::FindFirstUnwritableAddress(memory, ctxAddr, ctxRaw.size(), outFaultAddress);
            return false;
        }
        return true;
    };

    uint32_t srcCur = srcAddr;
    uint32_t remSrc = srcLen;

    // 1. Header phase (`headerSize` counts down from 16 -> 0).
    if (headerSize > 0U) {
        if (remSrc == 0U) {
            outReturnValue = 0xFFFFFFFFU;
            return true;
        }
        while (remSrc > 0U && headerSize > 0U) {
            uint8_t b = 0U;
            if (!memory.ReadFast<uint8_t>(srcCur, &b, &outFaultAddress)) {
                return false;
            }
            headerSize = static_cast<uint8_t>(headerSize - 1U);
            bool badMagic = false;
            if (headerSize == 15U) {
                badMagic = (b != static_cast<uint8_t>('Y'));
            } else if (headerSize == 14U) {
                badMagic = (b != static_cast<uint8_t>('a'));
            } else if (headerSize == 13U) {
                badMagic = (b != static_cast<uint8_t>('z'));
            } else if (headerSize == 12U) {
                badMagic = (b != static_cast<uint8_t>('0'));
            } else if (headerSize >= 8U) {
                const uint32_t shift = static_cast<uint32_t>(headerSize - 8U) * 8U;
                destCount = static_cast<int32_t>(
                    static_cast<uint32_t>(destCount) | (static_cast<uint32_t>(b) << shift));
            }
            if (badMagic) {
                if (!writeBackContext()) {
                    return false;
                }
                outReturnValue = 0xFFFFFFFFU; // -1: invalid magic
                detail::gCtrYaz0StreamCalls.fetch_add(1U, std::memory_order_relaxed);
                return true;
            }
            ++srcCur;
            --remSrc;
        }
        if (headerSize == 0U && forceDestSize > 0 && destCount > forceDestSize) {
            destCount = forceDestSize;
        }
        if (remSrc == 0U) {
            if (!writeBackContext()) {
                return false;
            }
            outReturnValue = (headerSize == 0U) ? static_cast<uint32_t>(destCount) : 0xFFFFFFFFU;
            detail::gCtrYaz0StreamCalls.fetch_add(1U, std::memory_order_relaxed);
            return true;
        }
    }

    // 2. Body phase (`headerSize == 0`, `remSrc > 0`).
    if (destCount <= 0) {
        if (destCount == 0 && forceDestSize == 0 && remSrc > 32U) {
            outReturnValue = 0xFFFFFFFEU;
        } else {
            outReturnValue = static_cast<uint32_t>(destCount);
        }
        detail::gCtrYaz0StreamCalls.fetch_add(1U, std::memory_order_relaxed);
        return true;
    }

    // Fast scratch path with up to 4096 bytes of preceding output lookback window.
    const std::span<const uint8_t> srcView = memory.SynchronousReadView(srcCur, remSrc);
    std::vector<uint8_t> srcFallbackBuf;
    const uint8_t* srcPtr = srcView.data();
    if (srcView.size() < remSrc) {
        srcFallbackBuf.resize(remSrc);
        if (!memory.ReadBytes(srcCur, srcFallbackBuf)) {
            for (uint32_t i = 0U; i < remSrc; ++i) {
                if (!memory.ReadFast<uint8_t>(srcCur + i, &srcFallbackBuf[i], &outFaultAddress)) {
                    return false;
                }
            }
        }
        srcPtr = srcFallbackBuf.data();
    }

    const uint32_t dstStart = destp;
    const size_t lookbackAvail = detail::ContiguousReadableLookback(memory, dstStart, 4096U);
    auto& outBuf = detail::gYaz0Scratch;
    const size_t initialReserve =
        lookbackAvail +
        std::min<size_t>(static_cast<size_t>(destCount),
                         static_cast<size_t>(remSrc) * 4U + 4096U);
    if (outBuf.capacity() < initialReserve) {
        outBuf.reserve(initialReserve);
    }
    outBuf.resize(lookbackAvail);
    if (lookbackAvail > 0U) {
        const std::span<const uint8_t> winView =
            memory.SynchronousReadView(dstStart - static_cast<uint32_t>(lookbackAvail), lookbackAvail);
        if (winView.size() == lookbackAvail) {
            std::memcpy(outBuf.data(), winView.data(), lookbackAvail);
        } else {
            (void)memory.ReadBytes(dstStart - static_cast<uint32_t>(lookbackAvail),
                                   std::span<uint8_t>(outBuf.data(), lookbackAvail));
        }
    }

    size_t srcIdx = 0U;
    size_t outPos = lookbackAvail;
    const auto ensureOutSpace = [&](size_t extra) noexcept {
        if (outPos + extra > outBuf.size()) {
            const size_t needed = outPos + extra;
            const size_t grown = std::min<size_t>(
                lookbackAvail + static_cast<size_t>(destCount) + (outPos - lookbackAvail),
                std::max(needed, outBuf.size() * 2U + 4096U));
            outBuf.resize(std::max(needed, grown));
        }
    };

    const auto emitBackref = [&](uint32_t dist, uint32_t count) noexcept -> bool {
        ensureOutSpace(count);
        uint8_t* const outData = outBuf.data();
        if (dist <= outPos) [[likely]] {
            detail::CopyOverlapBackref(outData + outPos, dist, count);
            outPos += count;
            return true;
        }
        for (uint32_t k = 0U; k < count; ++k) {
            uint8_t v = 0U;
            if (dist <= outPos) {
                v = outData[outPos - dist];
            } else {
                const uint32_t produced = static_cast<uint32_t>(outPos - lookbackAvail);
                if (!memory.ReadFast<uint8_t>(dstStart + produced - dist, &v, &outFaultAddress)) {
                    return false;
                }
            }
            outData[outPos++] = v;
        }
        return true;
    };

    while (remSrc > 0U && destCount > 0) {
        if (step == 2U) {
            const uint8_t b = srcPtr[srcIdx++];
            --remSrc;
            uint32_t n = static_cast<uint32_t>(b) + 18U;
            if (static_cast<int32_t>(n) > destCount) {
                if (forceDestSize == 0) {
                    outReturnValue = 0xFFFFFFFEU; // -2: dest overflow
                    detail::gCtrYaz0StreamCalls.fetch_add(1U, std::memory_order_relaxed);
                    return true;
                }
                n = static_cast<uint16_t>(destCount);
            }
            if (!emitBackref(lzOffset, n)) {
                return false;
            }
            destCount -= static_cast<int32_t>(n);
            step = 0U;
        } else if (step == 1U) {
            const uint8_t b = srcPtr[srcIdx++];
            --remSrc;
            const uint32_t pair = (static_cast<uint32_t>(packHigh) << 8U) | b;
            lzOffset = static_cast<uint16_t>((pair & 0x0FFFU) + 1U);
            const uint32_t hi = pair >> 12U;
            if (hi == 0U) {
                step = 2U;
                continue;
            }
            uint32_t n = hi + 2U;
            if (static_cast<int32_t>(n) > destCount) {
                if (forceDestSize == 0) {
                    outReturnValue = 0xFFFFFFFEU; // -2: dest overflow
                    detail::gCtrYaz0StreamCalls.fetch_add(1U, std::memory_order_relaxed);
                    return true;
                }
                n = static_cast<uint16_t>(destCount);
            }
            if (!emitBackref(lzOffset, n)) {
                return false;
            }
            destCount -= static_cast<int32_t>(n);
            step = 0U;
        } else {
            if (flagMask == 0U) {
                flags = srcPtr[srcIdx++];
                --remSrc;
                flagMask = 0x80U;
                if (remSrc == 0U) {
                    break;
                }
            }
            if ((flags & flagMask) != 0U) {
                const uint8_t lit = srcPtr[srcIdx++];
                --remSrc;
                ensureOutSpace(1U);
                outBuf[outPos++] = lit;
                --destCount;
            } else {
                packHigh = srcPtr[srcIdx++];
                --remSrc;
                step = 1U;
            }
            flagMask >>= 1U;
        }
    }

    const size_t written = outPos - lookbackAvail;
    if (written > 0U) {
        if (!memory.WriteBytes(dstStart, std::span<const uint8_t>(outBuf.data() + lookbackAvail, written))) {
            detail::FindFirstUnwritableAddress(memory, dstStart, written, outFaultAddress);
            return false;
        }
        destp = dstStart + static_cast<uint32_t>(written);
    }

    if (!writeBackContext()) {
        return false;
    }

    detail::gCtrYaz0StreamCalls.fetch_add(1U, std::memory_order_relaxed);
    detail::gCtrYaz0BytesOut.fetch_add(written, std::memory_order_relaxed);

    if (destCount == 0 && forceDestSize == 0 && remSrc > 32U) {
        outReturnValue = 0xFFFFFFFEU;
    } else {
        outReturnValue = static_cast<uint32_t>(destCount);
    }
    return true;
}

} // namespace Sm3dlNativeGame
