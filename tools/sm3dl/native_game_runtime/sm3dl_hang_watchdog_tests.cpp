// Hang watchdog (policy, text without malloc, markers) and the bounded walk
// of the newlib malloc bins. Also run with ASan: the walk must never read
// outside the synthetic heap, not even with randomly corrupted links.
#include "sm3dl_hang_watchdog.h"
#include "sm3dl_hang_guest_threads.h"
#include "sm3dl_heap_bin_check.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace Sm3dlNativeGame;
using HangWatch::StallTracker;
using HangWatch::Thread;

void Require(bool condition, const char* message) {
    if (!condition) {
        std::fprintf(stderr, "sm3dl_hang_watchdog_tests: %s\n", message);
        std::exit(1);
    }
}

constexpr size_t kGame = static_cast<size_t>(Thread::Game);
constexpr size_t kRender = static_cast<size_t>(Thread::Render);

StallTracker::Observation Observe(uint64_t now, uint64_t game, uint64_t render,
                                  bool active = true, bool watchRender = true) {
    StallTracker::Observation observation;
    observation.NowMilliseconds = now;
    observation.Active = active;
    observation.Watched[kGame] = true;
    observation.Watched[kRender] = watchRender;
    observation.Progress[kGame] = game;
    observation.Progress[kRender] = render;
    return observation;
}

void TestTrackerReportsOnceAndRecovers() {
    StallTracker tracker;
    uint64_t frames = 0;
    for (uint64_t now = 0; now <= 10000; now += 1000) {
        frames += 60;
        Require(tracker.Observe(Observe(now, frames, frames)).Kind == StallTracker::Verdict::None,
                "progressing threads reported");
    }
    // The game stops at 10 s; the render thread continues (it does not go idle).
    StallTracker::Result hang;
    int reports = 0;
    for (uint64_t now = 11000; now <= 20000; now += 1000) {
        const auto verdict = tracker.Observe(Observe(now, frames, now));
        if (verdict.Kind == StallTracker::Verdict::Hang) {
            hang = verdict;
            ++reports;
        }
        Require(verdict.Kind != StallTracker::Verdict::Recovered, "recovered while stalled");
    }
    Require(reports == 1, "a stall must be reported exactly once");
    Require(hang.StalledMask == (1U << kGame), "only the game thread was stalled");
    Require(hang.Milliseconds >= 3000 && hang.Milliseconds < 4000, "report after ~3 s");
    // Moving again: "recovered" once, with the length of the hang.
    const auto recovered = tracker.Observe(Observe(21000, frames + 1, 21000));
    Require(recovered.Kind == StallTracker::Verdict::Recovered, "recovery not seen");
    Require(recovered.Milliseconds == 11000, "recovered duration");
    // Re-armed: a new hang is reported again.
    frames += 1;
    reports = 0;
    for (uint64_t now = 22000; now <= 30000; now += 1000) {
        if (tracker.Observe(Observe(now, frames, frames)).Kind == StallTracker::Verdict::Hang) {
            ++reports;
        }
    }
    Require(reports == 1, "watchdog did not re-arm after recovering");
}

void TestTrackerIgnoresFocusLossAndSuspend() {
    StallTracker tracker;
    Require(tracker.Observe(Observe(0, 1, 1)).Kind == StallTracker::Verdict::None, "start");
    // HOME: nothing advances for 20 s, out of focus.
    for (uint64_t now = 1000; now <= 20000; now += 1000) {
        Require(tracker.Observe(Observe(now, 1, 1, false)).Kind == StallTracker::Verdict::None,
                "stall reported out of focus");
    }
    // Back in focus: counting starts from here.
    Require(tracker.Observe(Observe(21000, 1, 1)).Kind == StallTracker::Verdict::None,
            "focus regained counted the time away");
    Require(tracker.Observe(Observe(22000, 2, 2)).Kind == StallTracker::Verdict::None,
            "progress after focus");
    // Console sleep: the watchdog also stopped (a 60 s jump).
    Require(tracker.Observe(Observe(82000, 2, 2)).Kind == StallTracker::Verdict::None,
            "a suspension gap was taken as a stall");
    Require(tracker.Observe(Observe(83000, 3, 3)).Kind == StallTracker::Verdict::None,
            "progress after resume");
    // Render thread not watched (idle): only the game counts.
    uint64_t game = 3;
    for (uint64_t now = 84000; now <= 95000; now += 1000) {
        game += 60;
        Require(tracker.Observe(Observe(now, game, 3, true, false)).Kind ==
                    StallTracker::Verdict::None,
                "an idle render thread was reported");
    }
}

void TestText() {
    char buffer[64];
    HangWatch::Text text(buffer, sizeof(buffer));
    text.Str("a=").Dec(0).Str(" b=").Dec(18446744073709551615ULL).Str(" c=").Hex(0xBEEF)
        .Str(" d=").SignedDec(-42);
    Require(std::string(text.Data()) == "a=0 b=18446744073709551615 c=0xbeef d=-42",
            "text formatting");
    char tiny[8];
    HangWatch::Text small(tiny, sizeof(tiny));
    small.Str("0123456789").Dec(12345);
    Require(small.Size() == 7 && std::strlen(tiny) == 7, "text must truncate in place");
}

void TestTitlePluginRange() {
    char buffer[64];
    HangWatch::Text before(buffer, sizeof(buffer));
    Require(!HangWatch::AppendTitlePluginRange(before) && before.Size() == 0U,
            "no plugin range before the plugin loads");
    HangWatch::SetTitlePluginRange(0x7100000000ULL, 0x7101A40000ULL);
    HangWatch::Text after(buffer, sizeof(buffer));
    Require(HangWatch::AppendTitlePluginRange(after), "plugin range after load");
    Require(std::string(after.Data()) == "base=0x7100000000 size=0x1a40000", "plugin range text");
    char modeBuffer[96];
    HangWatch::SetTitlePluginRange(0x7100000000ULL, 0x7101A40000ULL, "process-code-memory");
    HangWatch::Text withMode(modeBuffer, sizeof(modeBuffer));
    Require(HangWatch::AppendTitlePluginRange(withMode), "plugin range with mode");
    Require(std::string(withMode.Data()) == "base=0x7100000000 size=0x1a40000 mode=process-code-memory",
            "plugin range names the mapping mode like the clean-exit plugin= line");
    HangWatch::SetTitlePluginRange(0U, 0U);
}

void TestStageScope() {
    HangWatch::Bind(Thread::Game, 7U);
    HangWatch::Mark(HangWatch::Stage::GuestRefresh);
    {
        HangWatch::StageScope scope(HangWatch::Stage::WaitDrain);
        Require(HangWatch::CurrentStage() == HangWatch::Stage::WaitDrain, "scope stage");
    }
    Require(HangWatch::CurrentStage() == HangWatch::Stage::GuestRefresh, "scope restore");
    for (size_t stage = 0; stage < static_cast<size_t>(HangWatch::Stage::Count); ++stage) {
        Require(HangWatch::StageName(static_cast<uint8_t>(stage))[0] != '?', "stage name");
    }
    // A thread without a slot writes nothing.
    std::thread([] {
        HangWatch::Mark(HangWatch::Stage::RenderSwap);
        HangWatch::Advance();
    }).join();
    Require(HangWatch::gSlots[kGame].CurrentStage.load() ==
                static_cast<uint8_t>(HangWatch::Stage::GuestRefresh),
            "an unbound thread wrote a slot");
}

void TestPauseScope() {
    Require(HangWatch::gPausedDepth.load(std::memory_order_acquire) == 0U && !HangWatch::IsPaused(),
            "watchdog pause depth starts at 0");
    StallTracker tracker;
    Require(tracker.Observe(Observe(0, 1, 1, !HangWatch::IsPaused())).Kind == StallTracker::Verdict::None,
            "initial active observation");
    {
        HangWatch::PauseScope outer;
        Require(HangWatch::gPausedDepth.load(std::memory_order_acquire) == 1U && HangWatch::IsPaused(),
                "outer PauseScope increments depth to 1");
        {
            HangWatch::PauseScope inner;
            Require(HangWatch::gPausedDepth.load(std::memory_order_acquire) == 2U && HangWatch::IsPaused(),
                    "nested PauseScope increments depth to 2");
            for (uint64_t now = 1000; now <= 6000; now += 1000) {
                Require(tracker.Observe(Observe(now, 1, 1, !HangWatch::IsPaused())).Kind ==
                            StallTracker::Verdict::None,
                        "paused watchdog must suppress hang reports while nested");
            }
        }
        Require(HangWatch::gPausedDepth.load(std::memory_order_acquire) == 1U && HangWatch::IsPaused(),
                "inner PauseScope exit decrements depth to 1");
        for (uint64_t now = 7000; now <= 12000; now += 1000) {
            Require(tracker.Observe(Observe(now, 1, 1, !HangWatch::IsPaused())).Kind ==
                        StallTracker::Verdict::None,
                    "paused watchdog must suppress hang reports until outer scope exits");
        }
    }
    Require(HangWatch::gPausedDepth.load(std::memory_order_acquire) == 0U && !HangWatch::IsPaused(),
            "outer PauseScope exit restores depth to 0");
    // Re-armed cleanly after pause (last paused tick at 12000 ms): no immediate
    // hang on first unpaused ticks, then reports at 15000 ms (>= 3000 ms stalled).
    Require(tracker.Observe(Observe(13000, 1, 1, !HangWatch::IsPaused())).Kind == StallTracker::Verdict::None,
            "first tick after pause must not count paused time");
    Require(tracker.Observe(Observe(14000, 1, 1, !HangWatch::IsPaused())).Kind == StallTracker::Verdict::None,
            "2 s stall after pause");
    Require(tracker.Observe(Observe(15000, 1, 1, !HangWatch::IsPaused())).Kind == StallTracker::Verdict::Hang,
            "3 s stall after pause must report hang");
}

// ---- synthetic heap in the newlib layout ---------------------------------------

struct Chunk {
    size_t PrevSize;
    size_t Size;
    Chunk* Fd;
    Chunk* Bk;
};

struct SyntheticHeap {
    std::vector<uint64_t> Storage = std::vector<uint64_t>(1U << 16);  // 512 KiB
    std::vector<void*> Av = std::vector<void*>(2U * kNewlibMallocBins + 2U);
    size_t Next = 0;

    SyntheticHeap() {
        for (size_t bin = 0; bin < kNewlibMallocBins; ++bin) {
            Chunk* header = Header(bin);
            Av[2U * bin + 2U] = header;  // fd
            Av[2U * bin + 3U] = header;  // bk
        }
    }
    [[nodiscard]] uintptr_t Begin() const { return reinterpret_cast<uintptr_t>(Storage.data()); }
    [[nodiscard]] uintptr_t End() const {
        return reinterpret_cast<uintptr_t>(Storage.data() + Storage.size());
    }
    Chunk* Header(size_t bin) {
        return reinterpret_cast<Chunk*>(reinterpret_cast<char*>(&Av[2U * bin + 2U]) -
                                        2U * sizeof(size_t));
    }
    Chunk* Allocate(size_t bytes) {
        auto* chunk = reinterpret_cast<Chunk*>(reinterpret_cast<char*>(Storage.data()) + Next);
        Next += bytes;
        Require(Next <= Storage.size() * sizeof(uint64_t), "synthetic heap full");
        chunk->PrevSize = 0;
        chunk->Size = bytes | 1U;  // PREV_INUSE
        chunk->Fd = chunk->Bk = nullptr;
        return chunk;
    }
    // frontlink: inserts at the start of the bin.
    void Free(size_t bin, Chunk* chunk) {
        Chunk* header = Header(bin);
        chunk->Bk = header;
        chunk->Fd = header->Fd;
        header->Fd->Bk = chunk;
        header->Fd = chunk;
    }
    void Top(size_t bytes) { Av[2] = Allocate(bytes); }
    HeapBinCheckResult Check(uint64_t maxSteps = 1U << 20) {
        return CheckNewlibMallocBins(Av.data(), kNewlibMallocBins, Begin(), End(), maxSteps);
    }
};

void TestHeapWalkMatchesMallinfo() {
    SyntheticHeap heap;
    auto result = heap.Check();
    Require(result.Ok && result.FreeBytes == 0 && result.FreeChunks == 0, "empty heap");
    uint64_t expected = 0;
    for (size_t index = 0; index < 50; ++index) {
        Chunk* chunk = heap.Allocate(32U + 16U * (index % 7U));
        heap.Free(1U + index % 9U, chunk);
        expected += chunk->Size & ~uintptr_t{3};
    }
    heap.Top(4096);
    result = heap.Check();
    Require(result.Ok, "valid heap reported corrupt");
    Require(result.FreeChunks == 50 && result.TopBytes == 4096, "chunk count / top");
    Require(result.FreeBytes == expected + 4096, "free bytes (mallinfo fordblks)");
}

void TestHeapWalkStopsOnCorruption() {
    struct Case {
        const char* Name;
        void (*Corrupt)(SyntheticHeap&, std::vector<Chunk*>&);
    };
    const Case cases[] = {
        // double free: a second frontlink leaves the list with p->bk == p
        {"double_free", [](SyntheticHeap& h, std::vector<Chunk*>& c) { h.Free(3, c[1]); }},
        {"self_loop", [](SyntheticHeap&, std::vector<Chunk*>& c) { c[2]->Bk = c[2]; }},
        {"cycle", [](SyntheticHeap&, std::vector<Chunk*>& c) {
             c[3]->Bk = c[1];
             c[1]->Fd = c[3];
         }},
        {"wild_bk", [](SyntheticHeap&, std::vector<Chunk*>& c) {
             c[2]->Bk = reinterpret_cast<Chunk*>(uintptr_t{0x1234560});
         }},
        {"misaligned_bk", [](SyntheticHeap&, std::vector<Chunk*>& c) {
             c[2]->Bk = reinterpret_cast<Chunk*>(reinterpret_cast<char*>(c[1]) + 3);
         }},
        {"bad_size", [](SyntheticHeap&, std::vector<Chunk*>& c) { c[2]->Size = 8; }},
        {"huge_size", [](SyntheticHeap&, std::vector<Chunk*>& c) { c[2]->Size = ~size_t{0}; }},
        {"fd_mismatch", [](SyntheticHeap&, std::vector<Chunk*>& c) { c[2]->Fd = c[0]; }},
        {"wild_top", [](SyntheticHeap& h, std::vector<Chunk*>&) {
             h.Av[2] = reinterpret_cast<void*>(uintptr_t{16});
         }},
    };
    for (const auto& item : cases) {
        SyntheticHeap heap;
        std::vector<Chunk*> chunks;
        for (size_t index = 0; index < 6; ++index) {
            chunks.push_back(heap.Allocate(64));
            heap.Free(3, chunks.back());
        }
        heap.Top(1024);
        Require(heap.Check().Ok, "setup heap corrupt");
        item.Corrupt(heap, chunks);
        const auto result = heap.Check();
        if (result.Ok) {
            std::fprintf(stderr, "case %s\n", item.Name);
            Require(false, "corruption not detected");
        }
        Require(result.Steps <= 64, "walk did not stop early on corruption");
    }
}

// Random links and sizes: the walk always ends and never reads outside the
// heap (ASan would report it).
void TestHeapWalkFuzz() {
    std::mt19937_64 random(20261017U);
    uint64_t corrupt = 0;
    for (int round = 0; round < 3000; ++round) {
        SyntheticHeap heap;
        std::vector<Chunk*> chunks;
        const size_t count = 1U + random() % 40U;
        for (size_t index = 0; index < count; ++index) {
            chunks.push_back(heap.Allocate(32U + 16U * (random() % 8U)));
            heap.Free(1U + random() % 20U, chunks.back());
        }
        heap.Top(256);
        const size_t mutations = random() % 4U;
        for (size_t mutation = 0; mutation < mutations; ++mutation) {
            Chunk* chunk = chunks[random() % chunks.size()];
            const uintptr_t pick = random() % 5U;
            const uintptr_t value =
                pick == 0   ? reinterpret_cast<uintptr_t>(chunks[random() % chunks.size()])
                : pick == 1 ? reinterpret_cast<uintptr_t>(heap.Header(random() % 20U))
                : pick == 2 ? heap.Begin() + (random() % (heap.End() - heap.Begin()))
                : pick == 3 ? static_cast<uintptr_t>(random())
                            : reinterpret_cast<uintptr_t>(chunk);
            switch (random() % 3U) {
            case 0: chunk->Fd = reinterpret_cast<Chunk*>(value); break;
            case 1: chunk->Bk = reinterpret_cast<Chunk*>(value); break;
            default: chunk->Size = static_cast<size_t>(value); break;
            }
        }
        const auto result = heap.Check(100000U);
        Require(result.Steps <= 100000U, "fuzz walk exceeded its step cap");
        corrupt += result.Ok ? 0U : 1U;
    }
    Require(corrupt > 1000U, "fuzz mutations were not detected");
}

} // namespace

// The guest registers a hang report follows into guest memory.
// A process with a running thread and a waiting one, and one mapped guest page.
struct FakeGuestState {
    std::array<uint32_t, 16> r{};
};
enum class FakeThreadStatus : uint8_t { Empty, Ready, Running, Waiting };
struct FakeGuestMemory {
    const uintptr_t* Table = nullptr;
    const uintptr_t* FlatReadEntries() const noexcept { return Table; }
};
struct FakeGuestProcess {
    FakeGuestMemory Mem;
    std::array<FakeGuestState, 3> States{};
    std::array<FakeThreadStatus, 3> Statuses{FakeThreadStatus::Running, FakeThreadStatus::Empty,
                                             FakeThreadStatus::Waiting};
    const FakeGuestMemory& Memory() const { return Mem; }
    uint32_t CurrentThreadId() const noexcept { return 0U; }
    size_t ThreadCount() const { return States.size(); }
    const FakeGuestState* ThreadState(uint32_t id) const { return id < States.size() ? &States[id] : nullptr; }
    FakeThreadStatus ThreadStatus(uint32_t id) const { return Statuses[id]; }
};

void TestGuestThreads() {
    // Guest page 0x4E8000 at `page`; every other page unmapped.
    static uint32_t page[1024] = {};
    page[0xFEC / 4U] = 0x11111111U;
    page[0xFF0 / 4U] = 0x22222222U;
    page[0xFFC / 4U] = 0x33333333U;
    std::vector<uintptr_t> table(0x100000U, 0U);
    table[0x4E8U] = reinterpret_cast<uintptr_t>(page) - 0x4E8000U;
    FakeGuestProcess process;
    process.Mem.Table = table.data();
    process.States[0].r[10] = 0x004E8FECU;  // the last 4 words cross into an unmapped page
    process.States[0].r[13] = 0x0FFFF960U;  // stack: not mapped here
    process.States[0].r[15] = 0x00113744U;
    process.States[2].r[0] = 0x004E8FECU;   // not the current thread: no memory
    static char buffer[4096];
    HangWatch::Text text(buffer, sizeof(buffer));
    HangWatch::AppendGuestThreads(process, text);
    const std::string out(text.Data(), text.Size());
    Require(out.find("guest_thread id=0 status=running current r0=0x0") != std::string::npos &&
                out.find("r10=0x4e8fec") != std::string::npos && out.find("r15=0x113744") != std::string::npos,
            "running thread registers");
    Require(out.find("guest_thread id=1") == std::string::npos, "an empty slot is left out");
    Require(out.find("guest_thread id=2 status=waiting r0=0x4e8fec") != std::string::npos,
            "waiting thread registers");
    Require(out.find("guest_mem r10 @0x4e8fec: 0x11111111 0x22222222 0x0 0x0 0x33333333 - - -\n") != std::string::npos,
            "memory at r10 through the read table");
    Require(out.find("guest_mem r13 @0xffff960: - - - - - - - -\n") != std::string::npos,
            "an unmapped page reads as -");
    Require(out.find("guest_mem r0") == std::string::npos, "only the current thread's memory");
}

void TestGuestPointerRegisters() {
    Require(!HangWatch::LooksLikeGuestAddress(0x000FFFFCU) && HangWatch::LooksLikeGuestAddress(0x00100000U) &&
                HangWatch::LooksLikeGuestAddress(0x1FF82000U) && HangWatch::LooksLikeGuestAddress(0x3FFFFFFCU) &&
                !HangWatch::LooksLikeGuestAddress(0x40000000U) && !HangWatch::LooksLikeGuestAddress(0xFFFFFFFFU),
            "guest address range");
    // Example stuck loop: r10 holds the object, r0 an element of it;
    // r4 is a counter, r13 the stack, r15 the code.
    const uint32_t registers[16] = {0x08123400U, 0U, 0U, 0U, 3U, 0U, 0U, 0U,
                                    0U, 0U, 0x08120000U, 0x08123400U, 0U, 0x0FFFFE80U, 0x00126744U, 0x0011375CU};
    uint8_t pointers[16] = {};
    const size_t count = HangWatch::SelectGuestPointerRegisters(registers, pointers);
    Require(count == 4U && pointers[0] == 0U && pointers[1] == 10U && pointers[2] == 13U && pointers[3] == 14U,
            "selected guest pointer registers (r11 repeats r0; r15 is code)");
    // A page at host 0x50000000 for guest page 0x113000.
    Require(HangWatch::GuestHostAddress(0x50000000ULL - 0x113000ULL, 0x00113758U) == 0x50000758ULL &&
                HangWatch::GuestHostAddress(0U, 0x00113758U) == 0U,
            "guest read-table translation");
    const uint32_t none[16] = {};
    Require(HangWatch::SelectGuestPointerRegisters(none, pointers) == 0U, "zero registers select nothing");
}

int main() {
    TestTrackerReportsOnceAndRecovers();
    TestTrackerIgnoresFocusLossAndSuspend();
    TestText();
    TestTitlePluginRange();
    TestGuestPointerRegisters();
    TestGuestThreads();
    TestStageScope();
    TestPauseScope();
    TestHeapWalkMatchesMallinfo();
    TestHeapWalkStopsOnCorruption();
    TestHeapWalkFuzz();
    std::puts("sm3dl_hang_watchdog_tests: ok");
    return 0;
}
