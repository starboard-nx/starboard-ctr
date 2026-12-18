#pragma once

// Hang watchdog (diagnostics; sm3dl_hang_watchdog.cpp).
//
// Each thread that matters (game, render, PICA plans, audio) has a "slot"
// with the stage it is in and a progress counter. Marking a stage is a
// relaxed store to the thread's own slot (no read-modify-write, no barrier);
// progress is a load + store by the owner (game frame, render thread
// command). None of this happens per draw.
//
// On the Switch a service thread (0x3B) wakes about once a second; if the
// game or render thread makes no progress for more than 3 s (with the app in
// focus), it writes sdmc:/switch/sm3dl/logs/hang.txt ONCE through libnx's FS
// API (no malloc: the hang may be the malloc lock itself), with a flush: the
// stage and progress of each thread, PC/LR/FP and a return chain of each
// registered thread (paused for a moment with svcSetThreadActivity, if the
// NPDM allows it), the last service call and the sync counters.
// When the threads move again it appends "recovered after N ms" and the
// watchdog re-arms. config/no_hang_watchdog turns it off.
//
// Outside the Switch only the markers exist (the same, cheap) and the
// detection policy, testable on the host (sm3dl_hang_watchdog_tests).

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace Sm3dlNativeGame::HangWatch {

enum class Thread : uint8_t { Game, Render, PicaPlan, HostAudio, SdlAudio, Count };

enum class Stage : uint8_t {
    Unknown,
    // game thread
    FrameBegin,
    GuestRefresh,
    PresentVisual,
    UiSubmit,
    PresentSubmit,
    FrameEnd,
    PerfWindow,      // building/writing the perf.txt line
    PerfClocks,      // sys-clk IPC
    PerfHeapWalk,    // heap scan (config/heap_check_windows)
    PerfFileClose,   // closing perf.txt (write to the SD)
    // waits in NativeRenderCommandStream (submitting thread)
    WaitFramesInFlight,
    WaitDrain,
    SyncCommand,     // synchronous command (Run) on the submitting thread
    // render thread
    RenderIdle,
    RenderCommand,
    RenderPacer,
    RenderSwap,
    RenderResolvePlans,
    Count
};

inline constexpr const char* kStageNames[] = {
    "unknown",          "frame_begin",       "guest_refresh",  "present_visual",
    "ui_submit",        "present_submit",    "frame_end",      "perf_window",
    "perf_clocks",      "perf_heap_walk",    "perf_file_close", "wait_frames_in_flight",
    "wait_drain",       "sync_command",      "render_idle",    "render_command",
    "render_pacer",     "render_swap",       "render_resolve_plans"};
static_assert(sizeof(kStageNames) / sizeof(kStageNames[0]) ==
              static_cast<size_t>(Stage::Count));

inline constexpr const char* kThreadNames[] = {"game", "render", "pica_plan",
                                               "host_audio", "sdl_audio"};
static_assert(sizeof(kThreadNames) / sizeof(kThreadNames[0]) ==
              static_cast<size_t>(Thread::Count));

constexpr const char* StageName(uint8_t stage) noexcept {
    return stage < static_cast<uint8_t>(Stage::Count) ? kStageNames[stage] : "?";
}

struct Slot {
    std::atomic<uint8_t> CurrentStage{0};
    std::atomic<uint8_t> Bound{0};
    std::atomic<uint32_t> NativeHandle{0};  // handle of the thread on the Switch
    std::atomic<uint64_t> Progress{0};
};

inline Slot gSlots[static_cast<size_t>(Thread::Count)];
inline thread_local Slot* tSlot = nullptr;

// The calling thread becomes `thread` (sm3dl_switch_threads.cpp calls this in
// PlaceSwitchThread for each role).
inline void Bind(Thread thread, uint32_t nativeHandle) noexcept {
    Slot& slot = gSlots[static_cast<size_t>(thread)];
    slot.NativeHandle.store(nativeHandle, std::memory_order_relaxed);
    slot.Bound.store(1U, std::memory_order_release);
    tSlot = &slot;
}

inline Stage CurrentStage() noexcept {
    const Slot* slot = tSlot;
    return slot != nullptr ? static_cast<Stage>(slot->CurrentStage.load(std::memory_order_relaxed))
                           : Stage::Unknown;
}

// One relaxed store; nothing on a thread without a slot.
inline void Mark(Stage stage) noexcept {
    if (Slot* slot = tSlot) {
        slot->CurrentStage.store(static_cast<uint8_t>(stage), std::memory_order_relaxed);
    }
}

// Progress of the owner thread (load + store, no RMW).
inline void Advance() noexcept {
    if (Slot* slot = tSlot) {
        slot->Progress.store(slot->Progress.load(std::memory_order_relaxed) + 1U,
                             std::memory_order_relaxed);
    }
}

// Stage during a scope; restores the previous one on exit.
class StageScope {
  public:
    explicit StageScope(Stage stage) noexcept : mSlot(tSlot) {
        if (mSlot != nullptr) {
            mPrevious = mSlot->CurrentStage.load(std::memory_order_relaxed);
            mSlot->CurrentStage.store(static_cast<uint8_t>(stage), std::memory_order_relaxed);
        }
    }
    ~StageScope() {
        if (mSlot != nullptr) {
            mSlot->CurrentStage.store(mPrevious, std::memory_order_relaxed);
        }
    }
    StageScope(const StageScope&) = delete;
    StageScope& operator=(const StageScope&) = delete;

  private:
    Slot* mSlot;
    uint8_t mPrevious = 0;
};

// Depth counter for blocking system applets (software keyboard, Mii editor)
// where the game thread waits on Horizon UI. While non-zero, the watchdog
// pauses stall detection and re-arms cleanly on return.
inline std::atomic<uint32_t> gPausedDepth{0U};

[[nodiscard]] inline bool IsPaused() noexcept {
    return gPausedDepth.load(std::memory_order_acquire) != 0U;
}

class PauseScope {
  public:
    PauseScope() noexcept {
        gPausedDepth.fetch_add(1U, std::memory_order_acq_rel);
    }
    ~PauseScope() noexcept {
        gPausedDepth.fetch_sub(1U, std::memory_order_acq_rel);
    }
    PauseScope(const PauseScope&) = delete;
    PauseScope& operator=(const PauseScope&) = delete;
};

// Watchdog clock: system counter ticks on the Switch (19.2 MHz),
// nanoseconds on the host.
uint64_t NowTicks() noexcept;
uint64_t TicksToMicroseconds(uint64_t ticks) noexcept;

// Last service call (IPC) made by the app: name (static literal),
// start and end (0 = in progress).
struct ServiceCallRecord {
    std::atomic<const char*> Name{nullptr};
    std::atomic<uint64_t> StartTicks{0};
    std::atomic<uint64_t> EndTicks{0};
    std::atomic<uint64_t> Calls{0};
};
inline ServiceCallRecord gLastServiceCall;

class ServiceCallScope {
  public:
    explicit ServiceCallScope(const char* name) noexcept {
        auto& record = gLastServiceCall;
        record.EndTicks.store(0U, std::memory_order_relaxed);
        record.Name.store(name, std::memory_order_relaxed);
        record.StartTicks.store(NowTicks(), std::memory_order_relaxed);
        record.Calls.store(record.Calls.load(std::memory_order_relaxed) + 1U,
                           std::memory_order_relaxed);
    }
    ~ServiceCallScope() {
        gLastServiceCall.EndTicks.store(NowTicks(), std::memory_order_relaxed);
    }
    ServiceCallScope(const ServiceCallScope&) = delete;
    ServiceCallScope& operator=(const ServiceCallScope&) = delete;
};

// ---- text without malloc ------------------------------------------------------

// Accumulates text in a fixed buffer; never allocates (the report is built with the
// heap possibly locked). Truncates silently when it fills up.
class Text {
  public:
    Text(char* buffer, size_t capacity) noexcept : mBuffer(buffer), mCapacity(capacity) {
        if (mCapacity != 0U) mBuffer[0] = '\0';
    }
    Text& Str(const char* text) noexcept;
    Text& Dec(uint64_t value) noexcept;
    Text& SignedDec(int64_t value) noexcept;
    Text& Hex(uint64_t value) noexcept;  // 0x...
    Text& Char(char value) noexcept;
    [[nodiscard]] const char* Data() const noexcept { return mBuffer; }
    [[nodiscard]] size_t Size() const noexcept { return mSize; }
    void Clear() noexcept {
        mSize = 0U;
        if (mCapacity != 0U) mBuffer[0] = '\0';
    }

  private:
    char* mBuffer;
    size_t mCapacity;
    size_t mSize = 0U;
};

// ---- detection policy (pure, tested on the host) ----------------------------

struct StallPolicy {
    uint64_t StallMilliseconds = 3000U;
    // A watchdog interval much longer than its period = the process was
    // suspended (console sleep): restarts the count without reporting.
    uint64_t SuspendGapMilliseconds = 2500U;
};

class StallTracker {
  public:
    struct Observation {
        uint64_t NowMilliseconds = 0;
        // Out of focus (HOME, overlay) or turned off: nothing counts.
        bool Active = true;
        // Per thread: watched (registered and relevant) and current progress.
        bool Watched[static_cast<size_t>(Thread::Count)] = {};
        uint64_t Progress[static_cast<size_t>(Thread::Count)] = {};
    };
    enum class Verdict : uint8_t { None, Hang, Recovered };
    struct Result {
        Verdict Kind = Verdict::None;
        // Hang: longest stalled time among the watched threads; Recovered:
        // how long the reported hang lasted.
        uint64_t Milliseconds = 0;
        // Hang: one bit per thread stalled for >= StallMilliseconds.
        uint32_t StalledMask = 0;
        // Stalled time of each thread at the moment of the observation.
        uint64_t StalledFor[static_cast<size_t>(Thread::Count)] = {};
    };

    explicit StallTracker(StallPolicy policy = {}) noexcept : mPolicy(policy) {}
    Result Observe(const Observation& observation) noexcept;
    [[nodiscard]] bool Reporting() const noexcept { return mReported; }

  private:
    StallPolicy mPolicy;
    bool mStarted = false;
    bool mReported = false;
    uint32_t mReportedMask = 0;
    uint64_t mLastObservation = 0;
    uint64_t mStallBegan = 0;
    uint64_t mLastProgress[static_cast<size_t>(Thread::Count)] = {};
    uint64_t mLastChange[static_cast<size_t>(Thread::Count)] = {};
    uint64_t mProgressAtReport[static_cast<size_t>(Thread::Count)] = {};
};

// ---- guest memory in a report (pure, tested on the host) --------------------

// A report reads guest memory through NativeA32Memory's flat read table
// (FlatReadEntries): one 64-bit entry per 4 KiB guest page, the host address of
// a byte minus its guest address, 0 for a page that reads do not reach
// directly (sm3dl_hang_guest_threads.h).
inline constexpr uint32_t kGuestPageShift = 12U;

// Host address of the guest byte at `address` from its page's read-table
// entry; 0 when the page is not in the table.
constexpr uint64_t GuestHostAddress(uint64_t entry, uint32_t address) noexcept {
    return entry == 0U ? 0U : entry + address;
}

// A guest register value in the 3DS application's address space (code, heap,
// shared memory, linear memory, VRAM, TLS).
constexpr bool LooksLikeGuestAddress(uint32_t value) noexcept {
    return value >= 0x00100000U && value < 0x40000000U;
}

// The registers whose values a report follows into guest memory: r0-r14 that
// look like addresses, in register order, without a value already listed
// (r15 is code). Returns how many indices were written to `out`.
constexpr size_t SelectGuestPointerRegisters(const uint32_t (&registers)[16], uint8_t (&out)[16]) noexcept {
    size_t count = 0U;
    for (uint8_t index = 0U; index < 15U; ++index) {
        const uint32_t value = registers[index];
        if (!LooksLikeGuestAddress(value)) continue;
        bool listed = false;
        for (size_t previous = 0U; previous < count; ++previous) {
            listed = listed || registers[out[previous]] == value;
        }
        if (!listed) out[count++] = index;
    }
    return count;
}

// ---- lifecycle (Switch; does nothing on the host) ---------------------------

// Extra information in the report (sync counters of the session). Called by the
// watchdog thread: must not block (only try_lock) or allocate.
using ExtraReporter = void (*)(void* user, Text& text);

// The title plugin's mapped range ([begin, end), zero before it loads):
// every report names it, so a PC inside it reads as an offset in the plugin
// (address - begin).
inline std::atomic<uintptr_t> gTitlePluginBegin{0U};
inline std::atomic<uintptr_t> gTitlePluginEnd{0U};
// How the loader mapped it (a string literal from SwitchElfModule::MappingMode).
inline std::atomic<const char*> gTitlePluginMode{nullptr};
inline void SetTitlePluginRange(uintptr_t begin, uintptr_t end, const char* mode = nullptr) noexcept {
    gTitlePluginEnd.store(end, std::memory_order_relaxed);
    gTitlePluginMode.store(mode, std::memory_order_relaxed);
    gTitlePluginBegin.store(begin, std::memory_order_release);
}
// Appends "base=0x... size=0x... mode=..." of the title plugin (the same
// text as the clean-exit plugin= line); false (nothing appended) before it
// loads. boot-status.txt writes it at every stage, so a crash in the middle of
// a run still names where and how the plugin was mapped.
inline bool AppendTitlePluginRange(Text& text) noexcept {
    const uintptr_t begin = gTitlePluginBegin.load(std::memory_order_acquire);
    const uintptr_t end = gTitlePluginEnd.load(std::memory_order_relaxed);
    if (begin == 0U || end <= begin) {
        return false;
    }
    text.Str("base=").Hex(begin).Str(" size=").Hex(end - begin);
    if (const char* mode = gTitlePluginMode.load(std::memory_order_relaxed);
        mode != nullptr && mode[0] != '\0') {
        text.Str(" mode=").Str(mode);
    }
    return true;
}

// Starts the watchdog (one thread) if config/no_hang_watchdog does not exist.
void Start(ExtraReporter extra, void* user) noexcept;
// Stops and joins the thread (before the session destroys what `extra` reads).
void Stop() noexcept;
[[nodiscard]] bool Running() noexcept;
// Reports written in this run (hangs + events).
[[nodiscard]] uint32_t ReportsWritten() noexcept;
// Writes a report now with `title`, `details` and the state of all the
// threads (corrupted heap found by the scan, for example). Can be
// called from any thread; the calling thread is not paused.
void ReportEvent(const char* title, const char* details) noexcept;

// Registers of the thread that faulted (libnx exception handler).
struct FaultFrame {
    uint64_t Pc = 0;
    uint64_t Lr = 0;
    uint64_t Sp = 0;
    uint64_t Fp = 0;
    uint64_t X0 = 0;
    uint64_t X1 = 0;
    uint64_t X2 = 0;
    uint64_t X19 = 0;
};
// Exception report: `details`, PC/LR and the frame chain of the thread that
// faulted (called on that thread itself, on the exception stack) and the state of the others.
// Does not allocate; works with the watchdog turned off (config/no_hang_watchdog).
void ReportFault(const char* title, const char* details, const FaultFrame& frame) noexcept;
// Code address as in the reports: 0x... and the offset in the NRO (+0x...).
void AppendCodeAddress(Text& text, uint64_t address) noexcept;

} // namespace Sm3dlNativeGame::HangWatch
