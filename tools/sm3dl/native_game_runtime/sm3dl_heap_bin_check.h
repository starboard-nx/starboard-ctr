#pragma once

// Bounded scan of the free lists of the newlib malloc (mallocr.c, the
// dlmalloc 2.6 that libnx uses), in place of mallinfo() in
// config/heap_check_windows.
//
// The newlib mallinfo() (__malloc_update_mallinfo) holds the malloc lock
// and walks each bin by `bk` until it returns to the header, with no limit and no
// checks: with a corrupted list (a double free leaves p->bk == p, a
// use-after-free writes into fd/bk) the loop does not end, the malloc lock
// stays held and the whole process freezes without a crash report: this was the
// freeze of 2026-10-17 on the mode selection screen (switch-logs/
// crash1: the perf.txt line stopped between "hold_" and the end, in the window that
// would call mallinfo). This scan does the same sum, but checks each
// link (pointer inside the heap and aligned, plausible size, p->bk->fd == p
// and p->fd->bk == p), detects a cycle (Brent) and has a step limit: a corrupted
// list becomes a report instead of an infinite loop.
//
// Layout (newlib, 64 bits): struct malloc_chunk { size_t prev_size; size_t
// size; malloc_chunk* fd; malloc_chunk* bk; }; the __malloc_av_ vector has
// 2 * 128 + 2 pointers; the header of bin i is (char*)&av[2i + 2] - 16
// (fd = av[2i + 2], bk = av[2i + 3]) and the "top" is av[2]. Checked against the
// disassembly of __malloc_update_mallinfo in the devkitA64 libc.a.

#include <cstddef>
#include <cstdint>

namespace Sm3dlNativeGame {

struct HeapBinCheckResult {
    bool Ok = true;
    const char* Reason = "ok";
    // Totals like those of mallinfo: free = sum of the bins + top.
    uint64_t FreeBytes = 0;
    uint64_t FreeChunks = 0;
    uint64_t TopBytes = 0;
    uint64_t Steps = 0;
    // Where it stopped (when !Ok): bin, chunk and the fields read from it.
    uint32_t Bin = 0;
    uintptr_t Chunk = 0;
    uintptr_t ChunkSize = 0;
    uintptr_t ChunkFd = 0;
    uintptr_t ChunkBk = 0;
};

inline constexpr size_t kNewlibMallocBins = 128U;

// `av` points to the 2 * bins + 2 pointers of __malloc_av_; the heap occupies
// [heapBegin, heapEnd). Only reads memory inside the heap (or av itself).
// Takes no lock: the caller holds the malloc lock.
HeapBinCheckResult CheckNewlibMallocBins(void* const* av, size_t bins, uintptr_t heapBegin,
                                         uintptr_t heapEnd, uint64_t maxSteps) noexcept;

#if defined(__SWITCH__)
// Takes the malloc lock, scans __malloc_av_ within
// [fake_heap_start, fake_heap_end) and releases the lock. used = arena - free
// (the uordblks of mallinfo).
HeapBinCheckResult CheckSwitchMallocHeap(uint64_t* usedBytes) noexcept;
#endif

} // namespace Sm3dlNativeGame
