#pragma once
// deko3d device layer (Switch): device, queue, swapchain, per-frame slots
// (command memory + stream memory + fence), the window image acquire and the
// present. The rendering API (gfx_deko3d.cpp) records into Cmd().
//
// Conventions (docs/DEKO3D_PROGRESSO.md, "Decisions"): DepthMinusOneToOne and
// OriginUpperLeft, so offscreen images have the GL framebuffer layout (row 0 =
// y 0) and the GL 4.3 shader texts run unchanged; only drawing into the
// window flips Y.
//
// Design references (no code copied): the deko3d renderer of Aurora in
// "Alek's Ultimate NX Edition" (MIT) and switchbrew/deko3d's examples.

#if defined(__SWITCH__)
#include <deko3d.h>
#include <switch.h>

#include "fast/backends/gfx_deko3d_burst_recorder.h"
#include "fast/backends/gfx_deko3d_pica_plan.h"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace Fast::Deko3d {

constexpr uint32_t kFramesInFlight = 2;

// Times one FinishRender (the swap) for Fast::Deko3dLastSwapTimes.
class SwapClock {
  public:
    SwapClock() noexcept;
    ~SwapClock();
    SwapClock(const SwapClock&) = delete;
    SwapClock& operator=(const SwapClock&) = delete;

  private:
    uint64_t mBegin = 0;
};

// Fast::Deko3dTagFrame of a frame: its kind and render-thread cost.
struct FrameTag {
    bool Set = false;
    uint8_t Kind = 0;
    double CpuMilliseconds = 0.0;
    uint8_t Variant = 0;
};
constexpr uint32_t kSwapchainImages = 3;
// config/deko3d_swapchain_images (2-4): more images keep the display queue
// from being full when a frame is presented (p6p: nwindowQueueBuffer still
// held the present 17-22 ms).
constexpr uint32_t kMaxSwapchainImages = 4;
// config/deko3d_present_mailbox: images the frame is drawn into (one drawn,
// one waiting, one being copied into the window).
constexpr uint32_t kMailboxImages = 3;
constexpr uint32_t kPresentCommandBytes = 32U << 10; // per half
constexpr uint32_t kCommandSliceBytes = 1U << 20;   // per slot, fed in chunks
constexpr uint32_t kCommandChunkBytes = 64U << 10;
// kCommandGuardBytes (gfx_deko3d_pica_plan.h): unused after every piece fed.
constexpr uint32_t kStreamBlockBytes = 4U << 20;     // per slot, more blocks on demand

constexpr uint32_t AlignUp(uint32_t value, uint32_t alignment) {
    return (value + alignment - 1U) & ~(alignment - 1U);
}

// sdmc:/switch/sm3dl/logs/deko3d.txt (truncated by Device::Create).
void Log(const char* format, ...) __attribute__((format(printf, 1, 2)));
// Batches direct startup log writes across multi-line init phases into single
// SD fopen/fwrite/fclose calls unless config/deko3d_log_sync is present.
void BeginLogBatch() noexcept;
void FlushDirectLog() noexcept;
void EndLogBatch() noexcept;
class ScopedLogBatch {
  public:
    ScopedLogBatch() noexcept { BeginLogBatch(); }
    ~ScopedLogBatch() { EndLogBatch(); }
    ScopedLogBatch(const ScopedLogBatch&) = delete;
    ScopedLogBatch& operator=(const ScopedLogBatch&) = delete;
};
// Writes the queued log lines and stops the writer thread (Device::Destroy).
void FlushLog();

struct StreamSpan {
    void* Cpu = nullptr;
    DkGpuAddr Gpu = DK_GPU_ADDR_INVALID;
    uint32_t Size = 0;
};

struct DeviceStats {
    uint64_t Frames = 0;
    uint64_t Submits = 0;
    uint64_t AcquireNanoseconds = 0;
    uint64_t CommandBytes = 0;     // command memory fed, totals
    uint64_t StreamBytes = 0;      // stream memory handed out, totals
    uint64_t StreamBlocks = 0;     // live stream blocks (all slots)
    uint64_t CommandOverflows = 0; // frames that needed more than their slice
    uint64_t FenceTimeouts = 0;
};

using AcquireHook = void (*)(bool after);
using PreSubmitCallback = void (*)(void* user);
using DiagnosticSnapshotCallback = void (*)(void* user, char* outBuf, size_t outBufSize);

class Device {
  public:
    Device() = default;
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    ~Device();

    bool Create(uint32_t width, uint32_t height, std::string* error);
    bool Resize(uint32_t width, uint32_t height, std::string* error = nullptr);
    void Destroy() noexcept;
    [[nodiscard]] bool Valid() const noexcept { return mDevice != nullptr; }

    [[nodiscard]] DkDevice Handle() const noexcept { return mDevice; }
    [[nodiscard]] DkQueue Queue() const noexcept { return mQueue; }
    [[nodiscard]] DkCmdBuf Cmd() const noexcept { return mCmd; }
    [[nodiscard]] uint32_t Width() const noexcept { return mWidth; }
    [[nodiscard]] uint32_t Height() const noexcept { return mHeight; }
    [[nodiscard]] uint32_t Slot() const noexcept { return mSlot; }
    [[nodiscard]] uint64_t Frame() const noexcept { return mFrame; }
    [[nodiscard]] const DeviceStats& Stats() const noexcept { return mStats; }

    // Waits until the GPU is done with this frame's slot, then resets its
    // command and stream memory. Idempotent while a frame is open.
    void BeginFrame();
    [[nodiscard]] bool FrameOpen() const noexcept { return mFrameOpen; }

    // The window image of this frame: acquired at its first use (the
    // display may block here). The recorded work is handed to the GPU first,
    // so the scene runs while the render thread waits.
    const DkImageView& AcquireWindow(AcquireHook hook);
    [[nodiscard]] bool WindowAcquired() const noexcept { return mWindowSlot >= 0; }
    // Screenshots: the window image of the frame being recorded, as RGB8 rows
    // from the top, width x height (cut or padded with black). Submits what
    // was recorded and waits for the GPU; false if no window image was drawn.
    bool ReadWindowRgb8(uint32_t width, uint32_t height, uint8_t* rgb);
    // Synchronous GPU->CPU RGBA8 readback of an uncompressed 2D image view
    // (used lazily for CPU-read raw PICA copies). Submits pending commands and
    // waits for the queue to become idle while keeping the current frame open.
    bool ReadImageRgba8(const DkImageView& view, uint32_t width, uint32_t height, std::vector<uint8_t>& outRgba);
    // Zero-stutter async GPU thumbnail capture (240x135 RGBA8, top-row-first):
    // BeginAsyncThumbnailCapture arms a single-frame blit+copy+fence recorded
    // directly into the active frame's command buffer (never calls dkQueueWaitIdle).
    // TryConsumeAsyncThumbnail polls the fence with timeout=0 and copies 129,600 B.
    bool BeginAsyncThumbnailCapture() noexcept;
    bool TryConsumeAsyncThumbnail(std::vector<uint8_t>& outRgba, uint32_t& outWidth, uint32_t& outHeight);
    void RecordPendingAsyncThumbnailIfRequested();
    // Burst frame recorder (gfx_deko3d_burst_recorder.h): a short run of
    // presented frames, 640x360 or 1280x720 RGBA8, each blitted into one of
    // four fenced staging slots, copied out by a low-priority worker into a
    // RAM ring allocated up front and written as one SBURST01 file at the
    // end. The render thread never waits for the worker: a frame that finds
    // every slot in flight is dropped and counted. Render-thread calls.
    //
    // ArmBurstCapture parses "start:count[:half|full]:outpath" (start counts
    // presented frames; the first frame is 0) and allocates everything it
    // will need; false leaves nothing behind.
    bool ArmBurstCapture(std::string_view specString);
    // True while the frame being recorded lies in the armed capture window.
    [[nodiscard]] bool IsBurstCaptureFrameActive() const noexcept;
    // Drains the copies already queued, waits for the GPU, frees the staging
    // slots, writes the file and frees the RAM ring. No-op when not armed.
    void FlushAndStopBurstCapture() noexcept;
    // Called where the frame's window image is complete (beside the thumbnail
    // hook). Disarmed, this is one relaxed load.
    void RecordPendingBurstCaptureIfRequested(uint64_t frameIndex, float lastBusyMs) {
        if (mBurstArmed.load(std::memory_order_relaxed)) {
            RecordBurstCaptureFrame(frameIndex, lastBusyMs);
        }
    }
    [[nodiscard]] bool Mailbox() const noexcept { return mMailbox; }
    // FinishRender acquired it (no draw reached the window before the pacer).
    void CountSwapAcquire();

    // Hands the commands recorded so far to the GPU.
    void Submit();
    // Tracks ANY 3D ROP draw or render-target clear since the last
    // DkBarrier_Full so Device::Submit() unconditionally emits a pre-submit
    // DkBarrier_Full before dkCmdBufFinishList / dkQueueFlush (closing the
    // GM20B libdeko3d Queue::postSubmitFlush() un-WFI'd Subch-6 MemOpB race on
    // BOTH uncompressed and compressed targets).
    void NoteRenderTargetWrite() noexcept { mRenderTargetDirty = true; }
    void ClearRenderTargetDirty() noexcept {
        mRenderTargetDirty = false;
        mCompressedTargetDirty = false;
    }
    [[nodiscard]] bool RenderTargetDirty() const noexcept { return mRenderTargetDirty; }
    void NoteCompressedTargetWrite() noexcept {
        mRenderTargetDirty = true;
        mCompressedTargetDirty = true;
    }
    void ClearCompressedTargetDirty() noexcept {
        mRenderTargetDirty = false;
        mCompressedTargetDirty = false;
    }
    [[nodiscard]] bool CompressedTargetDirty() const noexcept { return mCompressedTargetDirty; }
    [[nodiscard]] bool WindowCompression() const noexcept {
        return mMailbox ? mMailboxCompressed : (mWindowCompression && !mPresentThreaded);
    }
    // Optional hook invoked on the render thread immediately before finishing
    // and submitting a command list (used to coalesce CpuCached slab flushes).
    void SetPreSubmitCallback(PreSubmitCallback callback, void* user) noexcept {
        mPreSubmitCallback = callback;
        mPreSubmitUser = user;
    }
    // Optional hook invoked once when dkQueueIsInErrorState(mQueue) is first
    // detected, formatting active target/shader state into the diagnostic log.
    void SetDiagnosticSnapshotCallback(DiagnosticSnapshotCallback callback, void* user) noexcept {
        mDiagnosticSnapshotCallback = callback;
        mDiagnosticSnapshotUser = user;
    }
    // Returns true if mQueue is null or in error state; logs a rich diagnostic
    // snapshot cleanly once on first detection without spamming.
    [[nodiscard]] bool CheckQueueError(const char* where) noexcept;
    [[nodiscard]] bool QueueInErrorState() const noexcept { return mQueueErrorLogged; }
    // Signals the slot's fence, submits and presents (a frame that never
    // used the window acquires it here).
    void EndFrame(AcquireHook hook);
    // Waits for every submitted command (shutdown, resets).
    void WaitIdle();

    // Per-frame CPU-visible memory (valid until this slot comes round again).
    StreamSpan Stream(uint32_t size, uint32_t alignment) {
        if (mFrameOpen) [[likely]] {
            FrameSlot& slot = mSlots[mSlot];
            const uint32_t align = alignment < 4U ? 4U : alignment;
            const uint32_t offset = AlignUp(slot.StreamUsed, align);
            if (slot.ActiveStreamCpu != nullptr && offset >= slot.StreamUsed &&
                size <= slot.ActiveStreamSize && offset <= slot.ActiveStreamSize - size) [[likely]] {
                slot.StreamUsed = offset + size;
                mStats.StreamBytes += size;
                return {slot.ActiveStreamCpu + offset, slot.ActiveStreamGpu + offset, size};
            }
        }
        return StreamSlow(size, alignment);
    }

    DkMemBlock MakeBlock(uint32_t size, uint32_t flags, const char* what);
    static void DestroyBlock(DkMemBlock block) noexcept;

    // config/deko3d_sync_check: after each recorded operation the work goes
    // to the GPU and is waited for, so the first operation that puts the
    // queue in error state is named in deko3d.txt (slow; diagnosis only).
    [[nodiscard]] bool SyncCheck() const noexcept { return mSyncCheck; }
    // True only at the checkpoint where the queue failed (the caller can log
    // what it recorded). Always records into the lock-free 16-entry ring so
    // first-time queue error detection reports the exact recent GPU trail.
    bool Checkpoint(const char* what, uint64_t a = 0, uint64_t b = 0) {
        mCheckpointRing.Push(what, a, b, mFrame, mStats.Submits);
        if (!mSyncCheck) [[likely]] {
            return false;
        }
        return CheckpointSlow(what, a, b);
    }
    // True once after the checkpoint that failed.
    [[nodiscard]] bool TakeSyncFailure() noexcept {
        const bool failed = mSyncFailurePending;
        mSyncFailurePending = false;
        return failed;
    }

  private:
    static void AddCommandMemory(void* user, DkCmdBuf cmd, size_t minimumSize);
    void FeedCommandMemory(size_t minimumSize);
    bool EnsureSwapchain();
    StreamSpan StreamSlow(uint32_t size, uint32_t alignment);
    bool CheckpointSlow(const char* what, uint64_t a, uint64_t b);
    void LogQueueErrorSnapshot(const char* where) noexcept;

    // Marks inside a frame's scene part (perf.txt gpu_fill_ms, gpu_draw_ms,
    // gpu_barrier_ms): each is a GPU timestamp taken when the work recorded
    // before it has finished, labelled with the phase that work was.
  public:
    // Stencil: draws that test or write the stencil buffer (on Super Mario
    // 3D Land the shadow volumes and the pass that darkens what they marked;
    // perf.txt gpu_stencil_ms).
    // Idle: the GPU waited for the next part of the scene (SubmitScenePart);
    // not GPU work, left out of the busy time (perf.txt gpu_idle_ms).
    enum class GpuMark : uint8_t { Draws = 0, Fill = 1, Barrier = 2, Stencil = 3, Idle = kGpuMarkIdle };
    static constexpr uint32_t kGpuMarkKinds = kGpuMarkKindCount;
    static constexpr uint32_t kMaxGpuMarks = 64U;
    void Mark(GpuMark phase) {
        if (mTimestamps == nullptr || !mFrameOpen || mWindowSlot >= 0) {
            return; // no timer, or after the acquire (the tail has its own pair)
        }
        MarkSlow(phase);
    }

    // config/deko3d_early_submit: hands the part of the scene recorded so far
    // to the GPU, so it works on it while the render thread records the rest
    // (the same submit AcquireWindow makes at the end of the scene). `ended`
    // is the kind of work recorded last. Two marks go with it: the end of
    // that work, and, first thing in the next part, the end of the GPU's wait
    // for it. Does nothing (false) outside a frame's scene, after
    // kEarlySubmitMaxPartsPerFrame (or kEarlySubmitSafetyMaxPartsPerFrame when
    // commandPressureHigh is true) parts of the frame, or when the marks
    // would not fit.
    bool SubmitScenePart(GpuMark ended, bool commandPressureHigh = false);

    // Command memory chunks fed into the open command list since BeginFrame or
    // the last Submit (each chunk is at least 64 KiB). Used by the cold-burst
    // GPFIFO safety valve.
    [[nodiscard]] uint32_t CommandChunksSinceSubmit() const noexcept { return mCommandChunksSinceSubmit; }

    // config/deko3d_early_tail: hands what was drawn to the window image (the
    // scanout and the overlay) to the GPU before the pacer's wait instead of
    // after it, so a picture whose scene is done is complete at its swap. The
    // frame's last timestamp goes with it, so tail_ms stays GPU time. Does
    // nothing (false) before the window image was acquired, twice in a
    // frame, or with the switch off.
    bool SubmitTail();
    [[nodiscard]] bool EarlyTail() const noexcept { return mEarlyTail; }
    [[nodiscard]] bool ZcullEnabled() const noexcept { return mZcullEnabled; }
    [[nodiscard]] bool LastTailFinishedBeforeSwap() const noexcept { return mLastTailFinishedBeforeSwap; }
    [[nodiscard]] uint32_t SwapchainCount() const noexcept { return mSwapchainCount; }

  private:
    void MarkSlow(GpuMark phase);
    struct StreamBlockInfo {
        DkMemBlock Block = nullptr;
        uint8_t* Cpu = nullptr;
        DkGpuAddr Gpu = DK_GPU_ADDR_INVALID;
        uint32_t Size = 0;
    };
    struct FrameSlot {
        uint32_t CommandUsed = 0;
        std::vector<std::pair<DkMemBlock, uint32_t>> CommandOverflow;
        size_t CommandOverflowUsed = 0;
        std::vector<StreamBlockInfo> StreamBlocks;
        size_t StreamBlock = 0;
        uint32_t StreamUsed = 0;
        uint8_t* ActiveStreamCpu = nullptr;
        DkGpuAddr ActiveStreamGpu = DK_GPU_ADDR_INVALID;
        uint32_t ActiveStreamSize = 0;
        DkFence Fence{};
        bool Fenced = false;
        DkFence TailFence{};
        bool TailFenceArmed = false;
        bool TailFinishedBeforeSwap = false;
        bool Timed = false; // its frame top and end timestamps were recorded
        bool Split = false; // and the two around the acquire
        int64_t CpuAcquireReturnNs = 0;
        double CpuAcquireWaitMs = 0.0;
        uint64_t TailSubmitGpuTicks = 0;
        // GPU marks of the scene (Mark): the phase each one ended.
        uint8_t MarkKinds[kMaxGpuMarks] = {};
        uint32_t MarkCount = 0;
        uint32_t PartSubmits = 0; // SubmitScenePart calls of the frame
        bool TailStamped = false; // SubmitTail wrote the frame's last timestamp
        FrameTag Tag; // Deko3dTagFrame of the frame
    };
    void CollectTimestamps(uint32_t slot);
    // config/deko3d_present_thread: nwindowQueueBuffer on its own thread
    // (p6o: dkQueuePresentImage blocked the render thread 15-21 ms in the
    // frames that missed a refresh, a whole refresh after the pacer's wait).
    void StartPresentThread();
    void StopPresentThread() noexcept;
    void PresentLoop();
    void QueuePresent(int windowSlot);
    // The window can be dequeued again only after the last queue (nwindow's
    // current slot): the render thread waits here.
    void WaitPresent();
    // config/deko3d_present_mailbox (with the present thread): the frame is
    // drawn into an image of its own and the present thread copies the
    // newest one into the window; a frame not copied yet is dropped (p6v:
    // the render waited ~25 ms on nwindowQueueBuffer, and nwindow lends one
    // window image at a time, so the next one cannot be taken ahead).
    bool CreateMailbox(const DkImageLayoutMaker& windowLayout);
    void DestroyMailbox() noexcept;
    void MailboxLoop();
    int AcquireMailbox();
    void QueueMailbox();

    DkDevice mDevice = nullptr;
    DkQueue mQueue = nullptr;
    DkCmdBuf mCmd = nullptr;
    DkMemBlock mCommandMemory = nullptr;
    DkMemBlock mSwapchainMemory = nullptr;
    DkMemBlock mTimestamps = nullptr; // two reports per slot
    DkGpuAddr mTimestampsGpu = DK_GPU_ADDR_INVALID;
    DkMemBlock mReadback = nullptr;   // screenshots (ReadWindowRgb8), made at the first one
    DkMemBlock mRawReadback = nullptr; // lazy raw PICA copy GPU->CPU staging buffer
    uint64_t mRawReadbackBytes = 0;
    // Lazy 240x135 async thumbnail blit target + CPU-readable staging + fence.
    std::mutex mThumbMutex;
    DkMemBlock mThumbImageMemory = nullptr;
    DkImage mThumbImage{};
    DkImageView mThumbImageView{};
    DkMemBlock mThumbStaging = nullptr;
    DkFence mThumbFence{};
    std::atomic<bool> mThumbCaptureRequested{false};
    std::atomic<bool> mThumbInFlight{false};
    bool mThumbPendingSubmit = false;
    // Burst frame recorder. One staging slot: blit target, CPU-readable copy
    // of it and the fence that guards the copy.
    struct BurstGpuSlot {
        DkMemBlock ImageMemory = nullptr;
        DkImage Image{};
        DkImageView View{};
        DkMemBlock Staging = nullptr;
        DkFence Fence{};
        // The frame recorded into the open command list, until Submit().
        uint64_t PendingFrame = 0;
        float PendingBusyMs = 0.0F;
    };
    void RecordBurstCaptureFrame(uint64_t frameIndex, float lastBusyMs);
    void PublishPendingBurstSlots(bool submitted) noexcept;
    void BurstCopyWorkerLoop();
    void StopBurstCapture(bool submitPending) noexcept;
    void DestroyBurstGpuSlots() noexcept;
    bool WriteBurstCaptureFile() noexcept;
    std::atomic<bool> mBurstArmed{false};
    BurstCaptureSpec mBurstSpec; // written only while the worker is not running
    std::array<BurstGpuSlot, kBurstStagingSlots> mBurstSlots{};
    // Render thread only: slots whose copy is recorded but not yet submitted
    // (the ring has them as Acquired), and the first frame not yet offered.
    uint32_t mBurstPendingSubmitMask = 0;
    uint64_t mBurstNextFrame = 0;
    // mBurstMutex: the ring state, the fence mask and the stop words.
    std::mutex mBurstMutex;
    std::condition_variable mBurstWake;
    BurstStagingRingState mBurstRing;
    uint32_t mBurstFencePendingMask = 0; // fence submitted, not yet seen signalled
    bool mBurstStop = false;             // drain what was submitted, then leave
    bool mBurstAbort = false;            // leave now (the queue failed)
    std::thread mBurstWorker;
    // The RAM ring: FrameCount frames back to back, filled in frame order by
    // the worker (mBurstMetas.size() frames so far), read after the join.
    uint8_t* mBurstFrames = nullptr;
    std::vector<BurstFrameMeta> mBurstMetas;
    bool mQueueErrorLogged = false;
    Deko3dCheckpointRing<16U> mCheckpointRing{};
    DkSwapchain mSwapchain = nullptr;
    std::array<DkImage, kMaxSwapchainImages> mSwapchainImages{};
    std::array<DkImageView, kMaxSwapchainImages> mSwapchainViews{};
    uint32_t mSwapchainCount = kSwapchainImages; // 3 by default; config/deko3d_swapchain_images (2-3) or config/deko3d_swapchain_4
    std::array<FrameSlot, kFramesInFlight> mSlots{};
    uint32_t mWidth = 0;
    uint32_t mHeight = 0;
    uint32_t mSlot = 0;
    uint64_t mFrame = 0;
    int mWindowSlot = -1;
    bool mAdoptedEarlyBootSwapchain = false;
    bool mPreHandoffRenderPending = false;
    bool mFrameOpen = false;
    bool mRecorded = false;
    bool mSyncCheck = false;
    bool mSyncFailed = false;
    bool mSyncFailurePending = false;
    uint64_t mCheckpoints = 0;
    uint64_t mFrameStartSubmits = 0;
    std::string mLastCheckpoint;
    // The file's words: the checkpoint names to act on (all when none);
    // "nowait" only splits the command list there (no wait for the GPU).
    std::vector<std::string> mSyncPoints;
    bool mSyncNoWait = false;
    uint64_t mSyncTraceFrom = 0; // config/deko3d_sync_check word trace_from=N
    bool mPresentThreaded = false;
    bool mWindowCompression = false; // config/deko3d_window_compression "1": on
    bool mMailboxCompressed = false; // mailbox images allocated with DkImageFlags_HwCompression
    bool mRenderTargetDirty = false;     // any 3D draw or RT clear since last DkBarrier_Full
    bool mCompressedTargetDirty = false; // compressed RT written since last DkBarrier_Full
    bool mEarlyTail = true; // config/deko3d_early_tail "0": off
    bool mZcullEnabled = false; // main graphics queue HW ZCULL (config/deko3d_zcull "0": off)
    uint32_t mCommandChunksSinceSubmit = 0U; // chunks fed to open command list since BeginFrame/Submit
    bool mLastTailFinishedBeforeSwap = false;
    bool mLogAlwaysDirect = false; // config/deko3d_log_sync
    std::thread mPresentThread;
    std::mutex mPresentMutex;
    std::condition_variable mPresentReady;
    std::condition_variable mPresentDone;
    bool mPresentPending = false;
    bool mPresentStop = false;
    int mPresentSlot = -1;
    NvMultiFence mPresentFence{};
    bool mMailbox = false;
    DkMemBlock mMailboxMemory = nullptr;
    std::array<DkImage, kMailboxImages> mMailboxImages{};
    std::array<DkImageView, kMailboxImages> mMailboxViews{};
    // Present queue's copy out of each image (the render waits on it on the GPU).
    std::array<DkFence, kMailboxImages> mMailboxCopied{};
    std::array<bool, kMailboxImages> mMailboxCopiedSet{};
    int mMailboxPending = -1; // newest frame, not copied yet
    DkFence mMailboxPendingFence{};
    int mMailboxCopying = -1;
    DkQueue mPresentQueue = nullptr;
    DkCmdBuf mPresentCmd = nullptr;
    DkMemBlock mPresentCommandMemory = nullptr;
    std::array<DkFence, 2> mPresentCmdFence{};
    std::array<bool, 2> mPresentCmdFenceSet{};
    uint32_t mPresentCmdHalf = 0;
    uint64_t mPreviousGpuEnd = 0; // GPU ticks: the last measured frame's end
    uint32_t mStreamBlockBytes = kStreamBlockBytes;
    PreSubmitCallback mPreSubmitCallback = nullptr;
    void* mPreSubmitUser = nullptr;
    DiagnosticSnapshotCallback mDiagnosticSnapshotCallback = nullptr;
    void* mDiagnosticSnapshotUser = nullptr;
    DeviceStats mStats{};
};

} // namespace Fast::Deko3d
#endif
