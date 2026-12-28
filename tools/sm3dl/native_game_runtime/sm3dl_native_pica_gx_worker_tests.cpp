// The GX worker (sm3dl_native_pica_gx_worker.h) against a real frontend and a
// sink that records what reaches it: order, the finished records, the
// game-thread side of the hand-over (WaitIdle, attention, the hold after a raw
// texture copy) and the guest-memory hook. Synthetic requests, no game data.

#include "sm3dl_native_pica_gx_worker.h"

#include "sm3dl_native_guest_memory_exclusive.h"

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace {

using namespace Sm3dlNativeGame;

void Require(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "sm3dl_native_pica_gx_worker_tests: " << message << '\n';
        std::exit(1);
    }
}

// Records memory fills in the order the frontend submits them. A fill can be
// made slow, to keep the worker busy while the game thread does something.
class RecordingSink final : public Sm3dlPicaPacketSink {
  public:
    bool SubmitHardwareRegisterWrite(const Sm3dlPicaHardwareRegisterWrite&, std::string*) override { return true; }
    bool SubmitDrawPacket(const Sm3dlPicaDrawPacket&, std::string*) override { return true; }
    bool SubmitMemoryFill(const Sm3dlPicaMemoryFillCommand& command, bool* deferredToGpu, std::string*) override {
        if (SlowMilliseconds != 0) std::this_thread::sleep_for(std::chrono::milliseconds(SlowMilliseconds));
        if (command.Fills[0].Value == kThrowingValue) throw std::runtime_error("sink failure");
        {
            std::lock_guard lock(Mutex);
            Values.push_back(command.Fills[0].Value);
            Threads.push_back(std::this_thread::get_id());
        }
        *deferredToGpu = true;
        return true;
    }
    bool SubmitDisplayTransfer(const Sm3dlPicaDisplayTransfer&, bool* deferredToGpu,
                               std::string*, bool* cpuCopySuppressed) override {
        if (deferredToGpu != nullptr) *deferredToGpu = true;
        if (cpuCopySuppressed != nullptr) *cpuCopySuppressed = true;
        return true;
    }
    // A fill with this value throws, as a sink that hits an internal error.
    static constexpr uint32_t kThrowingValue = 0xDEADU;
    std::mutex Mutex;
    std::vector<uint32_t> Values;
    std::vector<std::thread::id> Threads;
    std::atomic<int> SlowMilliseconds{0};
};

NativePicaGxJob FillJob(uint32_t value) {
    NativePicaGxJob job;
    job.Packet.Control = static_cast<uint32_t>(Sm3dlGspCommandId::MemoryFill);
    job.Packet.Parameters = {0x14000100U, value, 0x14000200U, 0U, 0U, 0U, 0x00000201U};
    return job;
}

} // namespace

int main() {
    RecordingSink sink;
    auto frontend = std::make_unique<Sm3dlNativePicaFrontend>(&sink);
    {
        NativePicaGxWorker worker(*frontend);

        // Off until the session turns it on; nothing pending.
        Require(!worker.Enabled() && !worker.Accepts(), "the worker accepts requests before it is enabled");
        Require(!worker.Busy() && !worker.FinishedPending(), "a new worker has something pending");
        worker.WaitIdle();   // returns at once
        worker.SetEnabled(true);
        Require(worker.Accepts(), "an enabled worker does not accept requests");

        // Requests run on another thread, in the order they were sent, and
        // each gives one finished record with the frontend's answer.
        constexpr uint32_t kRequests = 200U;
        for (uint32_t index = 0; index < kRequests; ++index) worker.Submit(FillJob(index));
        worker.WaitIdle();
        Require(!worker.Busy() && worker.FinishedPending(), "the worker is not idle with its results ready");
        Require(worker.Attention().load(), "the worker did not ask for the game thread's attention");
        std::vector<NativePicaGxFinishedJob> finished;
        worker.TakeFinished(finished);
        Require(!worker.FinishedPending(), "taking the results did not clear the pending flag");
        Require(finished.size() == kRequests && sink.Values.size() == kRequests, "a request was lost or run twice");
        for (uint32_t index = 0; index < kRequests; ++index) {
            Require(sink.Values[index] == index, "requests reached the sink out of order");
            Require(finished[index].Packet.Parameters[1] == index, "results are out of order");
            Require(finished[index].Submitted && finished[index].Result.MemoryFillDeferredToGpu,
                    "a result does not carry the frontend's answer");
            Require(sink.Threads[index] != std::this_thread::get_id(), "a request ran on the calling thread");
        }
        const auto stats = worker.Stats();
        Require(stats.Jobs == kRequests && stats.CommandLists == 0U, "the worker's counters are wrong");

        // The game thread waits for a busy worker: WaitIdle returns only once
        // the slow request is through, and the guest-memory hook does the same
        // (a change of guest memory's tables must not happen under a reader).
        sink.SlowMilliseconds = 40;
        worker.Submit(FillJob(1000U));
        Require(worker.Busy(), "a queued request does not make the worker busy");
        GuestMemoryBeforeTableChange();
        Require(!worker.Busy() && sink.Values.back() == 1000U,
                "the guest-memory hook returned while the worker was reading");
        worker.Submit(FillJob(1001U));
        worker.WaitIdle();
        Require(sink.Values.back() == 1001U, "WaitIdle returned before the request was run");
        Require(worker.Stats().Waits >= 1U, "a wait for the worker was not counted");
        sink.SlowMilliseconds = 0;
        finished.clear();
        worker.TakeFinished(finished);
        Require(finished.size() == 2U, "the slow requests have no results");

        // After a raw texture copy requests stay with the game thread for a
        // number of refreshes; a longer hold is not shortened by a shorter one.
        worker.HoldForRefreshes(3U);
        worker.HoldForRefreshes(2U);
        Require(!worker.Accepts(), "the worker accepts requests during a hold");
        worker.TickRefresh();
        worker.TickRefresh();
        Require(!worker.Accepts(), "the hold ended early");
        worker.TickRefresh();
        Require(worker.Accepts(), "the hold did not end");
        worker.TickRefresh();   // no underflow
        Require(worker.Accepts(), "a refresh without a hold changed the worker's state");

        // Early release (config/gx_hold_early): a 240-refresh hold ends after
        // 30 refreshes without a deferred read; a read restarts the count;
        // without early release the hold keeps its length.
        const uint64_t releasesBefore = worker.Stats().EarlyReleases;
        worker.HoldForRefreshes(240U);
        uint64_t resolves = 7U;
        for (uint32_t i = 0; i < 20U; ++i) worker.TickRefresh(resolves, true);
        Require(!worker.Accepts(), "an early hold ended before 30 quiet refreshes");
        ++resolves;   // a deferred range was read
        for (uint32_t i = 0; i < 29U; ++i) worker.TickRefresh(resolves, true);
        Require(!worker.Accepts(), "a deferred read did not restart the quiet count");
        for (uint32_t i = 0; i < 2U; ++i) worker.TickRefresh(resolves, true);
        Require(worker.Accepts(), "an early hold did not end after 30 quiet refreshes");
        Require(worker.Stats().EarlyReleases == releasesBefore + 1U, "the early release was not counted");
        worker.HoldForRefreshes(240U);
        for (uint32_t i = 0; i < 200U; ++i) worker.TickRefresh(resolves, false);
        Require(!worker.Accepts(), "a hold without early release ended early");
        for (uint32_t i = 0; i < 40U; ++i) worker.TickRefresh(resolves, false);
        Require(worker.Accepts(), "a hold without early release did not end after 240 refreshes");

        // An exception inside the sink does not end the process on the
        // worker thread: the request comes back failed, with the message,
        // and the requests after it still run.
        worker.Submit(FillJob(RecordingSink::kThrowingValue));
        worker.Submit(FillJob(1500U));
        worker.WaitIdle();
        finished.clear();
        worker.TakeFinished(finished);
        Require(finished.size() == 2U && !finished[0].Submitted && finished[0].Error == "sink failure" &&
                    finished[1].Submitted && sink.Values.back() == 1500U,
                "an exception in the sink was not turned into a failed request");

        // Batched submission preserves exact FIFO order and recycles both
        // command-list and composition-span buffers via AcquireJobBuffers.
        {
            std::vector<NativePicaGxJob> batch;
            batch.reserve(4U);
            for (uint32_t i = 0U; i < 4U; ++i) {
                NativePicaGxJob j = FillJob(1600U + i);
                j.CompositionSpans.resize(2U);
                batch.push_back(std::move(j));
            }
            worker.Attention().store(false, std::memory_order_release);
            worker.SubmitBatch(batch);
            worker.WaitIdle();
            Require(worker.Attention().load(std::memory_order_acquire),
                    "SubmitBatch did not raise attention when queue drained");
            finished.clear();
            worker.TakeFinished(finished);
            Require(finished.size() == 4U, "SubmitBatch finished count mismatch");
            for (uint32_t i = 0U; i < 4U; ++i) {
                Require(finished[i].Submitted &&
                            sink.Values[sink.Values.size() - 4U + i] == 1600U + i,
                        "SubmitBatch did not preserve FIFO order");
            }
            std::vector<uint32_t> recycledCmd;
            std::vector<Sm3dlPicaCommandListCompositionSpan> recycledSpans;
            worker.AcquireJobBuffers(recycledCmd, &recycledSpans);
            Require(recycledSpans.capacity() >= 2U,
                    "AcquireJobBuffers did not recycle composition spans");
        }

        // Suppressed/withheld DisplayTransfer (deferredToGpu=true,
        // cpuCopySuppressed=true) must still raise host Attention even while
        // subsequent jobs remain queued, so Core 0 promptly drains preceding
        // draws and queued P3D/PPF completions instead of stalling on WaitIdle.
        {
            sink.SlowMilliseconds = 30;
            worker.Attention().store(false, std::memory_order_release);
            std::vector<NativePicaGxJob> batch;
            NativePicaGxJob suppressedXfer;
            suppressedXfer.Packet.Control = static_cast<uint32_t>(Sm3dlGspCommandId::DisplayTransfer);
            batch.push_back(suppressedXfer);
            batch.push_back(FillJob(1701U));
            batch.push_back(FillJob(1702U));
            worker.SubmitBatch(batch);
            bool wokeBeforeIdle = false;
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
            while (std::chrono::steady_clock::now() < deadline) {
                if (worker.Attention().load(std::memory_order_acquire)) {
                    wokeBeforeIdle = worker.Busy();
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            worker.WaitIdle();
            sink.SlowMilliseconds = 0;
            finished.clear();
            worker.TakeFinished(finished);
            Require(wokeBeforeIdle && finished.size() == 3U &&
                        finished[0].Result.DisplayTransferDeferredToGpu &&
                        finished[0].Result.DisplayTransferCpuCopySuppressed,
                    "suppressed DisplayTransfer must raise host Attention immediately while later jobs still run");
        }

        // Inline hardware register writes execute in FIFO order on the worker
        // thread without needlessly raising Attention on success, while still
        // surfacing failures via FinishedPending + Attention.
        {
            worker.Attention().store(false, std::memory_order_release);
            NativePicaGxJob regWrite;
            regWrite.IsHardwareRegisterWrite = true;
            regWrite.HwRegBaseOffset = 0x400050U;
            regWrite.HwRegWordCount = 2U;
            regWrite.HwRegHasMasks = false;
            regWrite.HwRegValues[0] = 0x12345678U;
            regWrite.HwRegValues[1] = 0x9ABCDEF0U;
            NativePicaGxJob regMaskWrite;
            regMaskWrite.IsHardwareRegisterWrite = true;
            regMaskWrite.HwRegBaseOffset = 0x400054U;
            regMaskWrite.HwRegWordCount = 1U;
            regMaskWrite.HwRegHasMasks = true;
            regMaskWrite.HwRegValues[0] = 0xFACE0000U;
            regMaskWrite.HwRegMasks[0] = 0xFFFF0000U;
            worker.Submit(regWrite);
            worker.Submit(regMaskWrite);
            worker.WaitIdle();
            Require(!worker.FinishedPending() &&
                        !worker.Attention().load(std::memory_order_acquire) &&
                        frontend->ReadHardwareRegister(0x400050U) == 0x12345678U &&
                        frontend->ReadHardwareRegister(0x400054U) == 0xFACEDEF0U,
                    "inline hardware register writes did not apply cleanly on the GX worker");

            NativePicaGxJob badRegWrite;
            badRegWrite.IsHardwareRegisterWrite = true;
            badRegWrite.HwRegBaseOffset = 0x420000U;
            badRegWrite.HwRegWordCount = 1U;
            badRegWrite.HwRegValues[0] = 1U;
            worker.Submit(badRegWrite);
            worker.WaitIdle();
            finished.clear();
            worker.TakeFinished(finished);
            Require(worker.Attention().load(std::memory_order_acquire) &&
                        finished.size() == 1U &&
                        finished[0].IsHardwareRegisterWrite &&
                        !finished[0].Submitted && !finished[0].Error.empty(),
                    "failed inline hardware register write did not raise Attention and deliver error");
        }

        // Turned off: nothing is accepted, queued work is still finished.
        worker.Submit(FillJob(2000U));
        worker.SetEnabled(false);
        Require(!worker.Accepts(), "a disabled worker accepts requests");
        worker.WaitIdle();
        Require(sink.Values.back() == 2000U, "a request queued before the worker was turned off was dropped");
    }
    // The worker is gone: the hook is too (this must not touch freed memory).
    GuestMemoryBeforeTableChange();

    // A worker destroyed with requests still queued runs or drops them
    // without hanging.
    {
        NativePicaGxWorker worker(*frontend);
        worker.SetEnabled(true);
        sink.SlowMilliseconds = 5;
        for (uint32_t index = 0; index < 4U; ++index) worker.Submit(FillJob(3000U + index));
    }
    sink.SlowMilliseconds = 0;
    std::cout << "sm3dl_native_pica_gx_worker_tests: ok\n";
    return 0;
}
