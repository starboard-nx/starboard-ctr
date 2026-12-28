#include "sm3dl_native_pica_gx_worker.h"

#include "sm3dl_native_guest_memory_exclusive.h"
#include "sm3dl_switch_threads.h"

#include <algorithm>
#include <chrono>
#include <exception>
#include <span>
#include <utility>

#if defined(__SWITCH__)
#include <switch/arm/counter.h>
#endif

namespace Sm3dlNativeGame {

namespace {

#if defined(__SWITCH__)
using GxClockStamp = uint64_t;
inline GxClockStamp GxClockNow() noexcept {
    return armGetSystemTick();
}
inline uint64_t NanosecondsSince(GxClockStamp start) noexcept {
    return armTicksToNs(armGetSystemTick() - start);
}
#else
using GxClockStamp = std::chrono::steady_clock::time_point;
inline GxClockStamp GxClockNow() noexcept {
    return std::chrono::steady_clock::now();
}
inline uint64_t NanosecondsSince(GxClockStamp start) noexcept {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - start)
            .count());
}
#endif

} // namespace

NativePicaGxWorker::NativePicaGxWorker(Sm3dlNativePicaFrontend& frontend)
    : mFrontend(frontend) {
    // The game thread waits for this worker before it changes guest memory's
    // tables (sm3dl_native_guest_memory_exclusive.h).
    SetGuestMemoryTableChangeHook(
        [](void* user) { static_cast<NativePicaGxWorker*>(user)->WaitIdle(); },
        this);
}

NativePicaGxWorker::~NativePicaGxWorker() {
    SetGuestMemoryTableChangeHook(nullptr, nullptr);
    {
        std::lock_guard lock(mMutex);
        mStop = true;
    }
    mWork.notify_all();
    if (mThread.joinable()) {
        mThread.join();
    }
}

void NativePicaGxWorker::AcquireCommandListBuffer(
    std::vector<uint32_t>& out) {
    std::lock_guard lock(mMutex);
    if (!mFreeCommandLists.empty()) {
        out = std::move(mFreeCommandLists.back());
        mFreeCommandLists.pop_back();
    }
}

void NativePicaGxWorker::AcquireCompositionSpansBuffer(
    std::vector<Sm3dlPicaCommandListCompositionSpan>& out) {
    std::lock_guard lock(mMutex);
    if (!mFreeCompositionSpans.empty()) {
        out = std::move(mFreeCompositionSpans.back());
        mFreeCompositionSpans.pop_back();
    }
}

void NativePicaGxWorker::AcquireJobBuffers(
    std::vector<uint32_t>& commandListOut,
    std::vector<Sm3dlPicaCommandListCompositionSpan>* compositionSpansOut) {
    std::lock_guard lock(mMutex);
    if (!mFreeCommandLists.empty()) {
        commandListOut = std::move(mFreeCommandLists.back());
        mFreeCommandLists.pop_back();
    }
    if (compositionSpansOut != nullptr && !mFreeCompositionSpans.empty()) {
        *compositionSpansOut = std::move(mFreeCompositionSpans.back());
        mFreeCompositionSpans.pop_back();
    }
}

void NativePicaGxWorker::Submit(NativePicaGxJob job) {
    {
        std::lock_guard lock(mMutex);
        if (!mThread.joinable()) {
            mThread = std::thread([this] { Loop(); });
            mThreadId = mThread.get_id();
        }
        mPending.fetch_add(1U, std::memory_order_release);
        mJobs.push_back(std::move(job));
    }
    mWork.notify_one();
}

void NativePicaGxWorker::SubmitBatch(std::span<NativePicaGxJob> jobs) {
    if (jobs.empty()) {
        return;
    }
    {
        std::lock_guard lock(mMutex);
        if (!mThread.joinable()) {
            mThread = std::thread([this] { Loop(); });
            mThreadId = mThread.get_id();
        }
        mPending.fetch_add(jobs.size(), std::memory_order_release);
        for (auto& job : jobs) {
            mJobs.push_back(std::move(job));
        }
    }
    mWork.notify_one();
}

void NativePicaGxWorker::WaitIdle() {
    if (mPending.load(std::memory_order_acquire) == 0U) {
        return;
    }
    // The worker itself never waits for itself (a guest-memory hook reached
    // from the frontend would otherwise never return).
    if (std::this_thread::get_id() == mThreadId) {
        return;
    }
    const auto start = GxClockNow();
    std::unique_lock lock(mMutex);
    mIdle.wait(lock, [this] {
        return mPending.load(std::memory_order_acquire) == 0U;
    });
    ++mStats.Waits;
    mStats.WaitNanoseconds += NanosecondsSince(start);
}

void NativePicaGxWorker::TakeFinished(
    std::vector<NativePicaGxFinishedJob>& out) {
    std::lock_guard lock(mMutex);
    for (auto& finished : mFinished) {
        out.push_back(std::move(finished));
    }
    mFinished.clear();
    mFinishedPending.store(false, std::memory_order_release);
}

NativePicaGxWorkerStats NativePicaGxWorker::Stats() const {
    std::lock_guard lock(mMutex);
    NativePicaGxWorkerStats stats = mStats;
    stats.Holds = mHolds.load(std::memory_order_relaxed);
    stats.HoldRefreshes = mHeldRefreshes.load(std::memory_order_relaxed);
    stats.EarlyReleases = mEarlyReleases.load(std::memory_order_relaxed);
    return stats;
}

void NativePicaGxWorker::Loop() {
    SetOnPicaGxWorkerThread(true);
    struct WorkerThreadResetGuard {
        ~WorkerThreadResetGuard() noexcept { SetOnPicaGxWorkerThread(false); }
    } workerThreadResetGuard;
    PlaceSwitchThread(SwitchThreadRole::PicaFrontend);
    std::unique_lock lock(mMutex);
    for (;;) {
        mWork.wait(lock, [this] { return mStop || !mJobs.empty(); });
        if (mJobs.empty()) {
            return;  // stopping, nothing queued
        }
        NativePicaGxJob job = std::move(mJobs.front());
        mJobs.pop_front();
        lock.unlock();

        const auto start = GxClockNow();
        NativePicaGxFinishedJob finished;
        finished.Packet = job.Packet;
        finished.CpuFillDone = job.CpuFillDone;
        finished.IsHardwareRegisterWrite = job.IsHardwareRegisterWrite;
        if (job.IsHardwareRegisterWrite) {
            try {
                const size_t wordCount =
                    std::min<size_t>(job.HwRegWordCount, job.HwRegValues.size());
                const std::span<const uint32_t> values(
                    job.HwRegValues.data(), wordCount);
                if (job.HwRegHasMasks) {
                    const std::span<const uint32_t> masks(
                        job.HwRegMasks.data(), wordCount);
                    finished.Submitted = mFrontend.WriteHardwareRegistersWithMask(
                        job.HwRegBaseOffset, values, masks, &finished.Error);
                } else {
                    finished.Submitted = mFrontend.WriteHardwareRegisters(
                        job.HwRegBaseOffset, values, &finished.Error);
                }
            } catch (const std::exception& exception) {
                finished.Submitted = false;
                finished.Error = exception.what();
            }
        } else {
            if (job.CompositionDomain.has_value()) {
                mFrontend.SetCommandListCompositionDomain(*job.CompositionDomain);
            }
            // An exception out of the frontend or the sink becomes a failed
            // request: the game thread reports it where it would have been
            // thrown without the worker (DeliverFinishedPicaJobs), instead of
            // the process ending on this thread.
            try {
                struct PreObservedResetGuard {
                    Sm3dlNativePicaFrontend& Frontend;
                    bool Active = false;
                    ~PreObservedResetGuard() noexcept {
                        if (Active) {
                            Frontend.SetNextRawCopyPreObserved(false);
                        }
                    }
                } preObservedGuard{mFrontend, job.RawCopyObserved};
                if (job.RawCopyObserved) {
                    mFrontend.SetNextRawCopyPreObserved(true);
                }
                std::string compositionError;
                if (job.HasCompositionSpans &&
                    !mFrontend.SetNextCommandListCompositionSpans(
                        job.Packet.Parameters[0], job.Packet.Parameters[1],
                        job.CompositionSpans, &compositionError)) {
                    finished.Submitted = false;
                    finished.Error = compositionError;
                } else {
                    const size_t commandListWords =
                        job.CommandListWords != 0U
                            ? std::min(job.CommandListWords, job.CommandList.size())
                            : job.CommandList.size();
                    finished.Submitted = mFrontend.SubmitGspCommand(
                        job.Packet,
                        std::span<const uint32_t>(job.CommandList.data(),
                                                  commandListWords),
                        &finished.Error,
                        &finished.Result.DisplayTransferDeferredToGpu,
                        &finished.Result.MemoryFillDeferredToGpu,
                        &finished.Result.DisplayTransferCpuCopySuppressed);
                }
                finished.InlineInterruptCount = static_cast<uint8_t>(
                    mFrontend.DrainPendingInterrupts(
                        finished.InlineInterrupts.data(),
                        finished.InlineInterrupts.size(), &finished.Interrupts));
            } catch (const std::exception& exception) {
                finished.Submitted = false;
                finished.Error = exception.what();
            }
        }
        const uint64_t nanoseconds = NanosecondsSince(start);
        const bool commandList =
            !job.IsHardwareRegisterWrite &&
            (job.Packet.Control & 0xFFU) ==
                static_cast<uint32_t>(Sm3dlGspCommandId::SubmitCommandList);

        const uint32_t finishedCmdId = finished.Packet.Control & 0xFFU;
        const bool needsHostAttentionNow =
            job.IsHardwareRegisterWrite
                ? !finished.Submitted
                : (!finished.Submitted || finished.InlineInterruptCount != 0U ||
                   !finished.Interrupts.empty() ||
                   (finishedCmdId == static_cast<uint32_t>(Sm3dlGspCommandId::MemoryFill) &&
                    !finished.Result.MemoryFillDeferredToGpu) ||
                   ((finishedCmdId == static_cast<uint32_t>(Sm3dlGspCommandId::DisplayTransfer) ||
                     finishedCmdId == static_cast<uint32_t>(Sm3dlGspCommandId::TextureCopy)) &&
                    (!finished.Result.DisplayTransferDeferredToGpu ||
                     finished.Result.DisplayTransferCpuCopySuppressed)));

        lock.lock();
        if (!job.CommandList.empty() &&
            job.CommandList.capacity() <= 262144U &&
            mFreeCommandLists.size() < 4U) {
            mFreeCommandLists.push_back(std::move(job.CommandList));
        }
        if (job.CompositionSpans.capacity() > 0U &&
            job.CompositionSpans.capacity() <= 4096U &&
            mFreeCompositionSpans.size() < 4U) {
            job.CompositionSpans.clear();
            mFreeCompositionSpans.push_back(std::move(job.CompositionSpans));
        }
        if (!job.IsHardwareRegisterWrite || !finished.Submitted) {
            mFinished.push_back(std::move(finished));
            mFinishedPending.store(true, std::memory_order_release);
        }
        ++mStats.Jobs;
        mStats.CommandLists += commandList ? 1U : 0U;
        mStats.WorkNanoseconds += nanoseconds;
        if (needsHostAttentionNow || (mJobs.empty() && !mFinished.empty())) {
            mAttention.store(true, std::memory_order_release);
        }
        if (mPending.fetch_sub(1U, std::memory_order_acq_rel) == 1U) {
            mIdle.notify_all();
        }
    }
}

} // namespace Sm3dlNativeGame
