#pragma once

#include "sm3dl_native_a32_memory.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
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

inline void CopyOverlapBackref(uint8_t* dst, uint32_t dist, uint32_t count,
                               size_t dstSpace = 0U) noexcept {
    if (dist == 1U) {
        const uint8_t v = dst[-1];
        if (count >= 32U) {
            std::memset(dst, v, count);
        } else if (dstSpace >= static_cast<size_t>(count) + 8U) {
            const uint64_t fill = static_cast<uint64_t>(v) * 0x0101010101010101ULL;
            for (uint32_t off = 0U; off < count; off += 8U) {
                std::memcpy(dst + off, &fill, sizeof(fill));
            }
        } else {
            for (uint32_t i = 0U; i < count; ++i) {
                dst[i] = v;
            }
        }
        return;
    }
    if (dist >= 8U && dstSpace >= static_cast<size_t>(count) + 8U) {
        const uint8_t* src = dst - dist;
        for (uint32_t off = 0U; off < count; off += 8U) {
            uint64_t chunk = 0U;
            std::memcpy(&chunk, src + off, sizeof(chunk));
            std::memcpy(dst + off, &chunk, sizeof(chunk));
        }
        return;
    }
    if (count <= 16U || dist < count) {
        const uint8_t* src = dst - dist;
        for (uint32_t i = 0U; i < count; ++i) {
            dst[i] = src[i];
        }
        return;
    }
    std::memcpy(dst, dst - dist, count);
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

// Optional title hook, run once over every fully decompressed buffer before
// the game reads it. It may replace bytes in place (the size is fixed) and
// returns whether it changed any.
using CtrYaz0OutputPatchFn = bool (*)(std::span<uint8_t> data) noexcept;

namespace detail {

inline std::atomic<CtrYaz0OutputPatchFn> gCtrYaz0OutputPatch{nullptr};
// Outputs the hook changed (for the statistics line at exit).
inline std::atomic<uint64_t> gCtrYaz0OutputsPatched{0U};

// A stream's output is patched when its last chunk lands, never earlier: a
// later chunk copies from output already written, and must copy what the
// file holds. The start and size of each open stream are kept here from the
// call that finished its header.
struct Yaz0OpenStream {
    uint32_t CtxAddr = 0U;
    uint32_t Start = 0U;
    uint32_t Size = 0U;
};
inline constexpr uint32_t kYaz0MaxPatchedBytes = 64U * 1024U * 1024U;
inline std::mutex gYaz0OpenStreamsMutex;
inline std::array<Yaz0OpenStream, 8U> gYaz0OpenStreams{};
inline uint32_t gYaz0OpenStreamsNext = 0U;
inline thread_local std::vector<uint8_t> gYaz0PatchScratch;

inline void NoteYaz0StreamOpened(uint32_t ctxAddr, uint32_t start, uint32_t size) noexcept {
    if (gCtrYaz0OutputPatch.load(std::memory_order_relaxed) == nullptr) {
        return;
    }
    const std::lock_guard lock(gYaz0OpenStreamsMutex);
    for (auto& open : gYaz0OpenStreams) {
        if (open.Size != 0U && open.CtxAddr == ctxAddr) {
            open = {ctxAddr, start, size};
            return;
        }
    }
    gYaz0OpenStreams[gYaz0OpenStreamsNext] = {ctxAddr, start, size};
    gYaz0OpenStreamsNext = (gYaz0OpenStreamsNext + 1U) % static_cast<uint32_t>(gYaz0OpenStreams.size());
}

[[nodiscard]] inline Yaz0OpenStream TakeYaz0OpenStream(uint32_t ctxAddr) noexcept {
    const std::lock_guard lock(gYaz0OpenStreamsMutex);
    for (auto& open : gYaz0OpenStreams) {
        if (open.Size != 0U && open.CtxAddr == ctxAddr) {
            const Yaz0OpenStream taken = open;
            open = {};
            return taken;
        }
    }
    return {};
}

inline bool RangesOverlap(uint32_t aStart, size_t aSize, uint32_t bStart, size_t bSize) noexcept {
    if (aSize == 0U || bSize == 0U) {
        return false;
    }
    const uint64_t a0 = aStart;
    const uint64_t a1 = a0 + aSize;
    const uint64_t b0 = bStart;
    const uint64_t b1 = b0 + bSize;
    return a0 < b1 && b0 < a1;
}

// Runs the title hook over output that is already in guest memory.
inline void PatchYaz0GuestOutput(NativeA32Memory& memory, uint32_t start, uint32_t size) noexcept {
    const CtrYaz0OutputPatchFn patch = gCtrYaz0OutputPatch.load(std::memory_order_relaxed);
    if (patch == nullptr || size == 0U || size > kYaz0MaxPatchedBytes) {
        return;
    }
    if (const std::span<uint8_t> direct = memory.SynchronousWriteView(start, size);
        direct.size() == size) {
        if (patch(direct)) {
            memory.CommitSynchronousWrite(start, size);
            gCtrYaz0OutputsPatched.fetch_add(1U, std::memory_order_relaxed);
        }
        return;
    }
    auto& buffer = gYaz0PatchScratch;
    if (buffer.size() < size) {
        buffer.resize(size);
    }
    const std::span<uint8_t> data(buffer.data(), size);
    if (memory.ReadBytes(start, data) && patch(data)) {
        (void)memory.WriteBytes(start, data);
        gCtrYaz0OutputsPatched.fetch_add(1U, std::memory_order_relaxed);
    }
}

} // namespace detail

inline void SetCtrYaz0OutputPatch(CtrYaz0OutputPatchFn patch) noexcept {
    detail::gCtrYaz0OutputPatch.store(patch, std::memory_order_relaxed);
}

[[nodiscard]] inline uint64_t CtrYaz0OutputsPatched() noexcept {
    return detail::gCtrYaz0OutputsPatched.load(std::memory_order_relaxed);
}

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
    size_t maxSrcProbe =
        std::min<size_t>(static_cast<size_t>(decompSize) + (static_cast<size_t>(decompSize) >> 3U) + 64U,
                         static_cast<size_t>(40U * 1024U * 1024U));
    // sead::ExpHeap commonly places dstBuf right after srcBuf in guest RAM;
    // clamp the speculative upper probe before dstAddr so an over-wide probe
    // does not falsely flag src/dst overlap and force a 5+ MiB scratch copy.
    if (dstAddr > dataStart) {
        const size_t distToDst = static_cast<size_t>(dstAddr - dataStart);
        if (distToDst < maxSrcProbe) {
            maxSrcProbe = distToDst;
        }
    }
    const size_t srcContig = detail::ContiguousReadableBytes(memory, dataStart, maxSrcProbe);
    const std::span<const uint8_t> srcView =
        srcContig > 0U ? memory.SynchronousReadView(dataStart, srcContig) : std::span<const uint8_t>{};

    if (decompSize <= kMaxFastScratchBytes && !srcView.empty()) {
        const bool srcDstOverlap =
            detail::RangesOverlap(dstAddr, decompSize, dataStart, srcView.size());
        const std::span<uint8_t> directDst =
            !srcDstOverlap ? memory.SynchronousWriteView(dstAddr, decompSize) : std::span<uint8_t>{};
        const bool directWrite = (directDst.size() == decompSize);
        uint8_t* outData = directDst.data();
        if (!directWrite) {
            auto& outBuf = detail::gYaz0Scratch;
            if (outBuf.size() < decompSize) {
                outBuf.resize(decompSize);
            }
            outData = outBuf.data();
        }
        const uint8_t* const srcPtr = srcView.data();
        const size_t srcSize = srcView.size();
        size_t srcPos = 0U;
        uint32_t outPos = 0U;
        uint32_t mask = 0U;
        uint8_t flags = 0U;

        const auto finishFault = [&]() noexcept -> bool {
            if (directWrite && outPos > 0U) {
                memory.CommitSynchronousWrite(dstAddr, outPos);
            }
            return false;
        };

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

        // Unchecked 8-flag group fast inner loop: 1 flag byte + at most 8*3=24
        // source bytes produce at most 8*273=2184 destination bytes (+8 wild-copy
        // slack = 2192), so zero per-item bounds checks are required until near
        // the end of the source view or destination buffer.
        constexpr size_t kFastGroupMaxSrcBytes = 25U;
        constexpr uint32_t kFastGroupMaxDstBytes = 8U * 273U + 8U;
        while (srcPos <= srcSize && (srcSize - srcPos) >= kFastGroupMaxSrcBytes &&
               (decompSize - outPos) >= kFastGroupMaxDstBytes) {
            const uint8_t grpFlags = srcPtr[srcPos++];
            if (grpFlags == 0xFFU) {
                std::memcpy(outData + outPos, srcPtr + srcPos, 8U);
                srcPos += 8U;
                outPos += 8U;
                continue;
            }
            for (uint32_t bit = 0x80U; bit != 0U; bit >>= 1U) {
                if ((grpFlags & bit) != 0U) {
                    outData[outPos++] = srcPtr[srcPos++];
                } else {
                    const uint8_t b0 = srcPtr[srcPos];
                    const uint8_t b1 = srcPtr[srcPos + 1U];
                    srcPos += 2U;
                    const uint32_t dist =
                        ((static_cast<uint32_t>(b0 & 0x0FU) << 8U) | b1) + 1U;
                    uint32_t len = static_cast<uint32_t>(b0 >> 4U);
                    if (len == 0U) {
                        len = static_cast<uint32_t>(srcPtr[srcPos++]) + 18U;
                    } else {
                        len += 2U;
                    }
                    if (dist <= outPos) [[likely]] {
                        detail::CopyOverlapBackref(outData + outPos, dist, len,
                                                   decompSize - outPos);
                        outPos += len;
                    } else {
                        for (uint32_t k = 0U; k < len; ++k) {
                            uint8_t v = 0U;
                            if (dist <= outPos) {
                                v = outData[outPos - dist];
                            } else if (!memory.ReadFast<uint8_t>(dstAddr + outPos - dist, &v,
                                                                 &outFaultAddress)) {
                                return finishFault();
                            }
                            outData[outPos++] = v;
                        }
                    }
                }
            }
        }

        while (outPos < decompSize) {
            mask >>= 1U;
            if (mask == 0U) {
                // Fast path for literal-only Yaz0 groups (flags == 0xFF, including
                // store-mode virtual SZS archives): bulk-copy 8 literal bytes per
                // group instead of running 8 bit-test iterations + lambda calls.
                while (srcPos + 9U <= srcSize && outPos + 8U <= decompSize &&
                       srcPtr[srcPos] == 0xFFU) {
                    std::memcpy(outData + outPos, srcPtr + srcPos + 1U, 8U);
                    srcPos += 9U;
                    outPos += 8U;
                }
                if (outPos >= decompSize) {
                    break;
                }
                if (!readSrcByte(flags)) {
                    return finishFault();
                }
                if (flags == 0xFFU) {
                    const uint32_t chunk = std::min<uint32_t>(8U, decompSize - outPos);
                    if (srcPos + chunk <= srcSize) [[likely]] {
                        std::memcpy(outData + outPos, srcPtr + srcPos, chunk);
                        srcPos += chunk;
                        outPos += chunk;
                        continue;
                    }
                }
                mask = 0x80U;
            }
            if ((flags & mask) != 0U) {
                uint8_t lit = 0U;
                if (!readSrcByte(lit)) {
                    return finishFault();
                }
                outData[outPos++] = lit;
            } else {
                uint8_t b0 = 0U;
                uint8_t b1 = 0U;
                if (!readSrcByte(b0) || !readSrcByte(b1)) {
                    return finishFault();
                }
                const uint32_t pair = (static_cast<uint32_t>(b0) << 8U) | b1;
                const uint32_t dist = (pair & 0x0FFFU) + 1U;
                uint32_t len = (pair >> 12U);
                if (len == 0U) {
                    uint8_t b2 = 0U;
                    if (!readSrcByte(b2)) {
                        return finishFault();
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
                    detail::CopyOverlapBackref(outData + outPos, dist, len, remaining);
                    outPos += len;
                } else {
                    for (uint32_t k = 0U; k < len; ++k) {
                        uint8_t v = 0U;
                        if (dist <= outPos) {
                            v = outData[outPos - dist];
                        } else if (!memory.ReadFast<uint8_t>(dstAddr + outPos - dist, &v, &outFaultAddress)) {
                            return finishFault();
                        }
                        outData[outPos++] = v;
                    }
                }
            }
        }
        if (const CtrYaz0OutputPatchFn patch = detail::gCtrYaz0OutputPatch.load(std::memory_order_relaxed);
            patch != nullptr && patch(std::span<uint8_t>(outData, decompSize))) {
            detail::gCtrYaz0OutputsPatched.fetch_add(1U, std::memory_order_relaxed);
        }
        if (directWrite) {
            memory.CommitSynchronousWrite(dstAddr, decompSize);
        } else if (!memory.WriteBytes(dstAddr, std::span<const uint8_t>(outData, decompSize))) {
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
    detail::PatchYaz0GuestOutput(memory, dstAddr, decompSize);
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
        if (headerSize == 0U && destCount > 0) {
            detail::NoteYaz0StreamOpened(ctxAddr, destp, static_cast<uint32_t>(destCount));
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
    const size_t maxDstBytes = static_cast<size_t>(destCount);
    const bool srcDstOverlap = detail::RangesOverlap(dstStart, maxDstBytes, srcCur, remSrc);
    const std::span<uint8_t> directDst =
        !srcDstOverlap ? memory.SynchronousWriteView(dstStart, maxDstBytes) : std::span<uint8_t>{};
    if (directDst.size() == maxDstBytes) {
        size_t directLookback = 0U;
        if (lookbackAvail > 0U) {
            const std::span<const uint8_t> winView =
                memory.SynchronousReadView(dstStart - static_cast<uint32_t>(lookbackAvail), lookbackAvail);
            if (winView.size() == lookbackAvail && winView.data() + lookbackAvail == directDst.data()) {
                directLookback = lookbackAvail;
            }
        }
        uint8_t* const outData = directDst.data();
        size_t srcIdx = 0U;
        size_t outPos = 0U;
        const auto emitDirectBackref = [&](uint32_t dist, uint32_t count) noexcept -> bool {
            if (dist <= outPos + directLookback) [[likely]] {
                detail::CopyOverlapBackref(outData + outPos, dist, count,
                                           static_cast<size_t>(destCount));
                outPos += count;
                return true;
            }
            for (uint32_t k = 0U; k < count; ++k) {
                uint8_t v = 0U;
                if (dist <= outPos + directLookback) {
                    v = outData[static_cast<std::ptrdiff_t>(outPos) - static_cast<std::ptrdiff_t>(dist)];
                } else if (!memory.ReadFast<uint8_t>(dstStart + static_cast<uint32_t>(outPos) - dist,
                                                     &v, &outFaultAddress)) {
                    if (outPos > 0U) {
                        memory.CommitSynchronousWrite(dstStart, outPos);
                    }
                    return false;
                }
                outData[outPos++] = v;
            }
            return true;
        };

        constexpr uint32_t kStreamFastGroupMaxSrc = 25U;
        constexpr int32_t kStreamFastGroupMaxDst = 8 * 273 + 8;
        while (remSrc > 0U && destCount > 0) {
            if (step == 0U && flagMask == 0U &&
                remSrc >= kStreamFastGroupMaxSrc && destCount >= kStreamFastGroupMaxDst) {
                size_t s = srcIdx;
                uint32_t rSrc = remSrc;
                int32_t dCnt = destCount;
                size_t oPos = outPos;
                uint8_t lastFlags = flags;
                while (rSrc >= kStreamFastGroupMaxSrc && dCnt >= kStreamFastGroupMaxDst) {
                    const uint8_t grpFlags = srcPtr[s++];
                    --rSrc;
                    lastFlags = grpFlags;
                    if (grpFlags == 0xFFU) {
                        std::memcpy(outData + oPos, srcPtr + s, 8U);
                        oPos += 8U;
                        s += 8U;
                        rSrc -= 8U;
                        dCnt -= 8;
                        continue;
                    }
                    for (uint32_t bit = 0x80U; bit != 0U; bit >>= 1U) {
                        if ((grpFlags & bit) != 0U) {
                            outData[oPos++] = srcPtr[s++];
                            --rSrc;
                            --dCnt;
                        } else {
                            const uint8_t b0 = srcPtr[s];
                            const uint8_t b1 = srcPtr[s + 1U];
                            s += 2U;
                            rSrc -= 2U;
                            const uint32_t dist =
                                ((static_cast<uint32_t>(b0 & 0x0FU) << 8U) | b1) + 1U;
                            uint32_t len = static_cast<uint32_t>(b0 >> 4U);
                            if (len == 0U) {
                                len = static_cast<uint32_t>(srcPtr[s++]) + 18U;
                                --rSrc;
                            } else {
                                len += 2U;
                            }
                            if (dist <= oPos + directLookback) [[likely]] {
                                detail::CopyOverlapBackref(outData + oPos, dist, len,
                                                           static_cast<size_t>(dCnt));
                                oPos += len;
                            } else {
                                outPos = oPos;
                                destCount = dCnt;
                                if (!emitDirectBackref(dist, len)) {
                                    return false;
                                }
                                oPos = outPos;
                            }
                            dCnt -= static_cast<int32_t>(len);
                        }
                    }
                }
                srcIdx = s;
                remSrc = rSrc;
                destCount = dCnt;
                outPos = oPos;
                flags = lastFlags;
                continue;
            }
            if (step == 2U) {
                const uint8_t b = srcPtr[srcIdx++];
                --remSrc;
                uint32_t n = static_cast<uint32_t>(b) + 18U;
                if (static_cast<int32_t>(n) > destCount) {
                    if (forceDestSize == 0) {
                        if (outPos > 0U) {
                            memory.CommitSynchronousWrite(dstStart, outPos);
                        }
                        outReturnValue = 0xFFFFFFFEU;
                        detail::gCtrYaz0StreamCalls.fetch_add(1U, std::memory_order_relaxed);
                        return true;
                    }
                    n = static_cast<uint16_t>(destCount);
                }
                if (!emitDirectBackref(lzOffset, n)) {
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
                        if (outPos > 0U) {
                            memory.CommitSynchronousWrite(dstStart, outPos);
                        }
                        outReturnValue = 0xFFFFFFFEU;
                        detail::gCtrYaz0StreamCalls.fetch_add(1U, std::memory_order_relaxed);
                        return true;
                    }
                    n = static_cast<uint16_t>(destCount);
                }
                if (!emitDirectBackref(lzOffset, n)) {
                    return false;
                }
                destCount -= static_cast<int32_t>(n);
                step = 0U;
            } else {
                if (flagMask == 0U) {
                    flags = srcPtr[srcIdx++];
                    --remSrc;
                    if (flags == 0xFFU && remSrc >= 8U && destCount >= 8) {
                        std::memcpy(outData + outPos, srcPtr + srcIdx, 8U);
                        outPos += 8U;
                        srcIdx += 8U;
                        remSrc -= 8U;
                        destCount -= 8;
                        continue;
                    }
                    flagMask = 0x80U;
                    if (remSrc == 0U) {
                        break;
                    }
                }
                if ((flags & flagMask) != 0U) {
                    outData[outPos++] = srcPtr[srcIdx++];
                    --remSrc;
                    --destCount;
                } else {
                    packHigh = srcPtr[srcIdx++];
                    --remSrc;
                    step = 1U;
                }
                flagMask >>= 1U;
            }
        }

        if (outPos > 0U) {
            memory.CommitSynchronousWrite(dstStart, outPos);
            destp = dstStart + static_cast<uint32_t>(outPos);
        }
        if (!writeBackContext()) {
            return false;
        }
        if (destCount == 0) {
            if (const detail::Yaz0OpenStream open = detail::TakeYaz0OpenStream(ctxAddr);
                open.Size != 0U && open.Start + open.Size == destp) {
                detail::PatchYaz0GuestOutput(memory, open.Start, open.Size);
            }
        }
        detail::gCtrYaz0StreamCalls.fetch_add(1U, std::memory_order_relaxed);
        detail::gCtrYaz0BytesOut.fetch_add(outPos, std::memory_order_relaxed);
        if (destCount == 0 && forceDestSize == 0 && remSrc > 32U) {
            outReturnValue = 0xFFFFFFFEU;
        } else {
            outReturnValue = static_cast<uint32_t>(destCount);
        }
        return true;
    }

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
            detail::CopyOverlapBackref(outData + outPos, dist, count, outBuf.size() - outPos);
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

    constexpr uint32_t kScratchFastGroupMaxSrc = 25U;
    constexpr int32_t kScratchFastGroupMaxDst = 8 * 273 + 8;
    while (remSrc > 0U && destCount > 0) {
        if (step == 0U && flagMask == 0U &&
            remSrc >= kScratchFastGroupMaxSrc && destCount >= kScratchFastGroupMaxDst) {
            while (remSrc >= kScratchFastGroupMaxSrc && destCount >= kScratchFastGroupMaxDst) {
                ensureOutSpace(static_cast<size_t>(kScratchFastGroupMaxDst));
                uint8_t* const outData = outBuf.data();
                const uint8_t grpFlags = srcPtr[srcIdx++];
                --remSrc;
                flags = grpFlags;
                if (grpFlags == 0xFFU) {
                    std::memcpy(outData + outPos, srcPtr + srcIdx, 8U);
                    outPos += 8U;
                    srcIdx += 8U;
                    remSrc -= 8U;
                    destCount -= 8;
                    continue;
                }
                for (uint32_t bit = 0x80U; bit != 0U; bit >>= 1U) {
                    if ((grpFlags & bit) != 0U) {
                        outData[outPos++] = srcPtr[srcIdx++];
                        --remSrc;
                        --destCount;
                    } else {
                        const uint8_t b0 = srcPtr[srcIdx];
                        const uint8_t b1 = srcPtr[srcIdx + 1U];
                        srcIdx += 2U;
                        remSrc -= 2U;
                        const uint32_t dist =
                            ((static_cast<uint32_t>(b0 & 0x0FU) << 8U) | b1) + 1U;
                        uint32_t len = static_cast<uint32_t>(b0 >> 4U);
                        if (len == 0U) {
                            len = static_cast<uint32_t>(srcPtr[srcIdx++]) + 18U;
                            --remSrc;
                        } else {
                            len += 2U;
                        }
                        if (dist <= outPos) [[likely]] {
                            detail::CopyOverlapBackref(outData + outPos, dist, len,
                                                       outBuf.size() - outPos);
                            outPos += len;
                        } else if (!emitBackref(dist, len)) {
                            return false;
                        }
                        destCount -= static_cast<int32_t>(len);
                    }
                }
            }
            continue;
        }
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
                if (flags == 0xFFU && remSrc >= 8U && destCount >= 8) {
                    ensureOutSpace(8U);
                    std::memcpy(outBuf.data() + outPos, srcPtr + srcIdx, 8U);
                    outPos += 8U;
                    srcIdx += 8U;
                    remSrc -= 8U;
                    destCount -= 8;
                    continue;
                }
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
    if (destCount == 0) {
        if (const detail::Yaz0OpenStream open = detail::TakeYaz0OpenStream(ctxAddr);
            open.Size != 0U && open.Start + open.Size == destp) {
            detail::PatchYaz0GuestOutput(memory, open.Start, open.Size);
        }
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
