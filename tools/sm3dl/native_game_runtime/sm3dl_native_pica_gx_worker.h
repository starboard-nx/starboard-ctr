#pragma once

// GX requests off the game thread (the Switch: on unless config/gx_worker says 0, since
// 2026-12-08 also without the file (B56); the desktop: SM3DL_GX_WORKER=1).
//
// On the 3DS the GPU works through a command list while the game goes on, and
// the game waits for the completion interrupt before it reuses the list or
// the buffers it names. Without the worker the PICA frontend and the draw
// capture run inside the guest's TriggerCmdReqQueue call, on the game thread.
// With it the call only copies the request (and, for a command list, its
// words) into a queue; one worker thread runs the frontend for each request
// in the order they were sent, and the game thread finishes each request
// later (NativeA32CtrHostServices::DeliverFinishedPicaJobs): the part that
// writes guest memory (a memory fill, a display transfer on the CPU path) and
// the interrupts the request raises at once.
//
// What the worker touches: the frontend, the packet sink behind it (the
// single-screen composer and the submission queue, which has its own mutex)
// and guest memory through the three read-only calls of
// Sm3dlPicaPhysicalMemoryView. It never writes guest memory, never changes
// the memory object's tables and never signals a guest event. The game thread
// keeps to that from its side: it waits for the worker (WaitIdle) before
// anything else uses the frontend (a request kind that stays synchronous, a
// synchronous hardware register write, a savestate) and before it changes the
// layout of guest memory (GuestMemoryExclusiveAccess in
// sm3dl_native_a32_memory.cpp).

#include "sm3dl_native_a32_ctr_pica_bridge.h"
#include "sm3dl_native_pica_frontend.h"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace Sm3dlNativeGame {

struct NativePicaGxJob {
    Sm3dlGspCommandPacket Packet{};
    std::vector<uint32_t> CommandList;
    // Active word count in CommandList (0 means use CommandList.size();
    // recycled command-list buffers keep their high-water size to avoid
    // zero-filling on every submission).
    size_t CommandListWords = 0U;
    // The composition domain the host would have set before this request,
    // and for a command list the spans its provider gave for it.
    std::optional<Sm3dlPicaCompositionDomain> CompositionDomain;
    bool HasCompositionSpans = false;
    std::vector<Sm3dlPicaCommandListCompositionSpan> CompositionSpans;
    // A memory fill's write to guest memory was done when the request was
    // queued, in the guest's order: the queue compares the memory's write
    // generation with the one stamped when a target was drawn to, and a fill
    // written after the worker has captured the draws that follow it would
    // make the target look overwritten (a captured frame of a screen wipe
    // would be the clear colour).
    bool CpuFillDone = false;
    // The raw-copy destination spans were already registered with the guest
    // write observer on the game thread before this job was queued.
    bool RawCopyObserved = false;
    // Inline, zero-heap-allocation hardware register write queued behind
    // in-flight GX work so WriteHWRegs / WriteHWRegsWithMask avoids stalling
    // Core 0 on WaitIdle().
    bool IsHardwareRegisterWrite = false;
    uint32_t HwRegBaseOffset = 0U;
    uint8_t HwRegWordCount = 0U;
    bool HwRegHasMasks = false;
    std::array<uint32_t, 32> HwRegValues{};
    std::array<uint32_t, 32> HwRegMasks{};
};

struct NativePicaGxFinishedJob {
    Sm3dlGspCommandPacket Packet{};
    // The game thread already wrote this memory fill to guest memory when it
    // queued the request (NativePicaGxJob::CpuFillDone).
    bool CpuFillDone = false;
    bool IsHardwareRegisterWrite = false;
    NativeA32CtrPicaSubmissionResult Result;
    // The interrupts the frontend left pending after the request.
    // The usual 0..8 interrupts live inline to avoid per-job heap allocations;
    // Interrupts holds any overflow or externally populated entries.
    std::array<uint8_t, 8> InlineInterrupts{};
    uint8_t InlineInterruptCount = 0U;
    std::vector<uint8_t> Interrupts;
    bool Submitted = false;
    std::string Error;
};

// What the host services need from the worker.
class NativeA32CtrPicaAsync {
  public:
    virtual ~NativeA32CtrPicaAsync() = default;
    // The next request may be queued (false: handle it synchronously).
    [[nodiscard]] virtual bool Accepts() const noexcept = 0;
    virtual void AcquireCommandListBuffer(std::vector<uint32_t>& out) {
        (void)out;
    }
    virtual void AcquireCompositionSpansBuffer(
        std::vector<Sm3dlPicaCommandListCompositionSpan>& out) {
        (void)out;
    }
    virtual void AcquireJobBuffers(
        std::vector<uint32_t>& commandListOut,
        std::vector<Sm3dlPicaCommandListCompositionSpan>* compositionSpansOut) {
        AcquireCommandListBuffer(commandListOut);
        if (compositionSpansOut != nullptr) {
            AcquireCompositionSpansBuffer(*compositionSpansOut);
        }
    }
    virtual void Submit(NativePicaGxJob job) = 0;
    virtual void SubmitBatch(std::span<NativePicaGxJob> jobs) {
        for (auto& job : jobs) {
            Submit(std::move(job));
        }
    }
    // Returns when every queued request has been run.
    virtual void WaitIdle() = 0;
    [[nodiscard]] virtual bool Busy() const noexcept = 0;
    [[nodiscard]] virtual bool FinishedPending() const noexcept = 0;
    // Requests stay synchronous for this many guest refreshes from now.
    virtual void HoldForRefreshes(uint32_t refreshes) noexcept = 0;
    // Appends the finished requests in the order they were sent.
    virtual void TakeFinished(std::vector<NativePicaGxFinishedJob>& out) = 0;
};

struct NativePicaGxWorkerStats {
    uint64_t Jobs = 0;
    uint64_t CommandLists = 0;
    uint64_t WorkNanoseconds = 0;
    // Game-thread waits for the worker (WaitIdle with work pending).
    uint64_t Waits = 0;
    uint64_t WaitNanoseconds = 0;
    // Raw texture copies that held the requests on the game thread, and the
    // guest refreshes spent in such a hold (logs/perf.txt gx_holds,
    // gx_hold_refreshes).
    uint64_t Holds = 0;
    uint64_t HoldRefreshes = 0;
    // Holds ended early because no deferred range was read for a while
    // (config/gx_hold_early; logs/perf.txt gx_hold_early).
    uint64_t EarlyReleases = 0;
};

class NativePicaGxWorker final : public NativeA32CtrPicaAsync {
  public:
    explicit NativePicaGxWorker(Sm3dlNativePicaFrontend& frontend);
    ~NativePicaGxWorker() override;
    NativePicaGxWorker(const NativePicaGxWorker&) = delete;
    NativePicaGxWorker& operator=(const NativePicaGxWorker&) = delete;

    // Requests are handled synchronously for a while after a raw texture
    // copy (a screen wipe): its destination is a deferred write, and a draw
    // that reads those bytes makes guest memory change under the frontend.
    void HoldForRefreshes(uint32_t refreshes) noexcept override {
        mHolds.fetch_add(1U, std::memory_order_relaxed);
        if (mHoldRefreshes.load(std::memory_order_relaxed) < refreshes) {
            mHoldRefreshes.store(refreshes, std::memory_order_relaxed);
        }
        mQuietRefreshes = 0U;
    }
    // Once per guest refresh, on the game thread (as HoldForRefreshes).
    // `deferredResolves`: the running count of reads that fetched a deferred
    // range (NativeA32DeferredReadResolves). With `earlyRelease`
    // (config/gx_hold_early) a hold ends once kHoldQuietRefreshes refreshes
    // in a row passed without such a read: the reads the hold keeps on the
    // game thread happen while a wipe samples the copy, and on the world
    // maps none happens at all (the transitions sample the copy on the GPU),
    // while each world change held the requests for 240 refreshes.
    static constexpr uint32_t kHoldQuietRefreshes = 30U;
    void TickRefresh(uint64_t deferredResolves = 0U, bool earlyRelease = false) noexcept {
        const uint32_t left = mHoldRefreshes.load(std::memory_order_relaxed);
        if (deferredResolves != mLastDeferredResolves) {
            mLastDeferredResolves = deferredResolves;
            mQuietRefreshes = 0U;
        } else if (mQuietRefreshes < kHoldQuietRefreshes) {
            ++mQuietRefreshes;
        }
        if (left == 0U) return;
        mHeldRefreshes.fetch_add(1U, std::memory_order_relaxed);
        if (earlyRelease && mQuietRefreshes >= kHoldQuietRefreshes) {
            mHoldRefreshes.store(0U, std::memory_order_relaxed);
            mEarlyReleases.fetch_add(1U, std::memory_order_relaxed);
            return;
        }
        mHoldRefreshes.store(left - 1U, std::memory_order_relaxed);
    }

    // Off until the session has decided that requests may leave the game
    // thread (no diagnostic that reads the frontend between requests).
    void SetEnabled(bool enabled) noexcept {
        mEnabled.store(enabled, std::memory_order_relaxed);
    }
    [[nodiscard]] bool Enabled() const noexcept {
        return mEnabled.load(std::memory_order_relaxed);
    }

    [[nodiscard]] bool Accepts() const noexcept override {
        return mEnabled.load(std::memory_order_relaxed) &&
               mHoldRefreshes.load(std::memory_order_relaxed) == 0U;
    }
    void AcquireCommandListBuffer(std::vector<uint32_t>& out) override;
    void AcquireCompositionSpansBuffer(
        std::vector<Sm3dlPicaCommandListCompositionSpan>& out) override;
    void AcquireJobBuffers(
        std::vector<uint32_t>& commandListOut,
        std::vector<Sm3dlPicaCommandListCompositionSpan>* compositionSpansOut) override;
    void Submit(NativePicaGxJob job) override;
    void SubmitBatch(std::span<NativePicaGxJob> jobs) override;
    void WaitIdle() override;
    [[nodiscard]] bool Busy() const noexcept override {
        return mPending.load(std::memory_order_acquire) != 0U;
    }
    [[nodiscard]] bool FinishedPending() const noexcept override {
        return mFinishedPending.load(std::memory_order_acquire);
    }
    void TakeFinished(std::vector<NativePicaGxFinishedJob>& out) override;

    // Set by the worker when a request finished; the game thread clears it
    // when it looks (the guest run returns to the frame loop on it).
    [[nodiscard]] std::atomic<bool>& Attention() noexcept { return mAttention; }
    [[nodiscard]] NativePicaGxWorkerStats Stats() const;

  private:
    void Loop();

    Sm3dlNativePicaFrontend& mFrontend;
    mutable std::mutex mMutex;
    std::condition_variable mWork;
    std::condition_variable mIdle;
    std::deque<NativePicaGxJob> mJobs;
    std::vector<NativePicaGxFinishedJob> mFinished;
    std::vector<std::vector<uint32_t>> mFreeCommandLists;
    std::vector<std::vector<Sm3dlPicaCommandListCompositionSpan>>
        mFreeCompositionSpans;
    NativePicaGxWorkerStats mStats;
    std::atomic<uint32_t> mPending{0U};  // queued or running
    std::atomic<bool> mFinishedPending{false};
    std::atomic<bool> mAttention{false};
    std::atomic<uint32_t> mHoldRefreshes{0U};
    std::atomic<uint64_t> mHolds{0U};
    std::atomic<uint64_t> mHeldRefreshes{0U};
    std::atomic<uint64_t> mEarlyReleases{0U};
    // Game thread only (HoldForRefreshes, TickRefresh).
    uint64_t mLastDeferredResolves = 0U;
    uint32_t mQuietRefreshes = 0U;
    std::atomic<bool> mEnabled{false};
    bool mStop = false;
    std::thread mThread;
    std::thread::id mThreadId;
};

} // namespace Sm3dlNativeGame
