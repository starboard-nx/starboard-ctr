#pragma once

#include "sm3dl_native_pica_visual_frame.h"
#include "sm3dl_native_pica_vulkan_plan.h"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace Sm3dlNativeGame {

class Sm3dlPicaDeferredPlanBuilder;

// Draw submissions of one drain pass whose Vulkan/GL plans are built off the
// guest thread. Every submission is already an immutable snapshot (register
// packet, vertex/index/texture bytes captured at the guest's submission), so
// building its plan later, on another thread, yields the same plan the guest
// thread would have built: nothing here reads guest memory.
//
// Ownership: until Publish, only the guest thread touches the batch. After
// Publish, Submissions, Plans and Status belong to the builder and are only
// touched under its mutex; Slots are immutable and may be read by anyone.
//
// Batches are recycled (Sm3dlPicaDeferredPlanBuilder's pool): every vector
// keeps its capacity, so a steady game allocates no batch storage per drain
// pass. Plans and Errors may hold more elements than the current Status.
struct Sm3dlPicaDeferredPlanBatch {
    enum class SlotStatus : uint8_t { Unused, Pending, Built, Failed, Taken };

    Sm3dlPicaDeferredPlanBuilder* Builder = nullptr;
    std::vector<Sm3dlPicaDrawSubmission> Submissions;
    std::vector<Sm3dlPicaDeferredPlanSlot> Slots;
    std::vector<Sm3dlPicaVulkanDrawPlan> Plans;
    std::vector<uint64_t> StrictIdentities;
    std::vector<SlotStatus> Status;
    std::vector<std::string> Errors;
    std::atomic<bool> Published{false};
    // Set once by WorkerLoop when every slot of the batch has been visited;
    // lets ResolveSm3dlPicaDeferredVisualFrame take the whole-vector swap fast
    // path without contending on mBuildMutex while the worker is still building.
    std::atomic<bool> WorkerCompleted{false};
    // Placeholders made by MakeDeferredPlan (guest thread only): counted
    // into the builder's stats once, at Publish, not with an atomic per draw.
    uint32_t PlaceholderCount = 0U;
};

struct Sm3dlPicaDeferredPlanStats {
    // Batches alive (placeholders, frames in flight, worker queue) and kept
    // for reuse; both must stay small and constant.
    uint64_t LiveBatches = 0;
    uint64_t PooledBatches = 0;
    uint64_t QueuedBatches = 0;
    uint64_t AllocatedBatches = 0;
    uint64_t DeferredDraws = 0;
    uint64_t WorkerBuilds = 0;
    uint64_t ConsumerBuilds = 0;
    uint64_t SerialBuilds = 0;
    uint64_t WorkerBuildNanoseconds = 0;
    uint64_t ConsumerBuildNanoseconds = 0;
    uint64_t SerialBuildNanoseconds = 0;
    // Blocked on the build mutex (contention between the render thread and
    // the worker): resolves (render thread / dependency flush) and worker.
    uint64_t ConsumerLockWaits = 0;
    uint64_t ConsumerLockWaitNanoseconds = 0;
    uint64_t WorkerLockWaits = 0;
    uint64_t WorkerLockWaitNanoseconds = 0;
    // Build-mutex acquisitions by the resolves (one per run of draws).
    uint64_t ConsumerLocks = 0;
    // Worker without a batch to build.
    uint64_t WorkerIdleNanoseconds = 0;
};

// Builds PICA draw plans for the guest thread. Serial builds (Build) run on
// the caller; deferred batches are built by an optional background worker and
// finished on demand by whoever resolves a plan (the render worker, or the
// guest thread inside a synchronous render command). All builds share one
// shader-source cache and are serialized by one mutex, so the cache never sees
// two threads at once.
class Sm3dlPicaDeferredPlanBuilder final {
  public:
    explicit Sm3dlPicaDeferredPlanBuilder(
        Sm3dlPicaVulkanShaderSourceCache& shaderCache);
    ~Sm3dlPicaDeferredPlanBuilder();

    Sm3dlPicaDeferredPlanBuilder(const Sm3dlPicaDeferredPlanBuilder&) = delete;
    Sm3dlPicaDeferredPlanBuilder& operator=(
        const Sm3dlPicaDeferredPlanBuilder&) = delete;

    // Deferred planning is used only while enabled; the worker pre-builds
    // published batches (otherwise plans are built when resolved).
    void Configure(bool deferred, bool worker);
    [[nodiscard]] bool Deferred() const noexcept { return mDeferred; }
    [[nodiscard]] bool WorkerEnabled() const noexcept { return mWorker; }
    // The worker also decodes the new textures of each plan it builds into
    // Fast::Sm3dl::SharedPicaPredecodeCache(), which the GL backend uploads
    // from instead of decoding on the render thread (pica_texture_predecode.h).
    void SetPredecodeTextures(bool enabled) noexcept {
        mPredecodeTextures.store(enabled, std::memory_order_relaxed);
    }
    // Joins the worker (it finishes at most the plan it is building). Plans
    // still pending are built when resolved.
    void StopWorker();

    // Builds immediately on the calling thread (the serial path).
    bool Build(Sm3dlPicaDrawSubmission& submission,
               Sm3dlPicaVulkanDrawPlan& plan, std::string* error = nullptr);

    // Takes the drained submissions by swapping vectors: `drained` comes back
    // empty with the capacity of a recycled batch, ready for the submission
    // queue to fill again. No submission is copied.
    std::shared_ptr<Sm3dlPicaDeferredPlanBatch> BeginBatch(
        std::vector<Sm3dlPicaDrawSubmission>& drained);
    // The placeholder plan of one submission, before Publish: identity, the
    // decoded state (framebuffer, viewport) the guest-side frame accounting
    // reads, and the copy producers its textures reference. Everything else
    // is filled when the plan is resolved.
    Sm3dlPicaVulkanDrawPlan MakeDeferredPlan(
        const std::shared_ptr<Sm3dlPicaDeferredPlanBatch>& batch,
        size_t index);
    // The same placeholder written into a default-constructed plan that
    // already sits where it will stay (the accumulator's pending vector),
    // so the guest thread moves no plan (config/offload_plan).
    void FillDeferredPlan(
        const std::shared_ptr<Sm3dlPicaDeferredPlanBatch>& batch,
        size_t index, Sm3dlPicaVulkanDrawPlan& plan);
    // Hands the batch over; the guest thread must not touch its submissions
    // afterwards.
    void Publish(std::shared_ptr<Sm3dlPicaDeferredPlanBatch> batch);

    struct ConsumerCounters {
        uint64_t Builds = 0;
        uint64_t BuildNanoseconds = 0;
        uint64_t LockWaitNanoseconds = 0;
    };

    [[nodiscard]] Sm3dlPicaDeferredPlanStats Stats() const noexcept;
    [[nodiscard]] ConsumerCounters ConsumerSnapshot() const noexcept {
        return {
            mConsumerBuilds.load(std::memory_order_relaxed),
            mConsumerNanoseconds.load(std::memory_order_relaxed),
            mConsumerLockWaitNanoseconds.load(std::memory_order_relaxed),
        };
    }

  private:
    friend bool ResolveSm3dlPicaDeferredDrawPlan(Sm3dlPicaVulkanDrawPlan&,
                                                 std::string*);
    friend class DeferredPlanResolver;

    struct PredecodeJob;
    class PredecodeRunner;

    // Outlives the builder: a batch may be released by the last frame that
    // holds one of its placeholders, on any thread.
    struct BatchPool {
        std::mutex Mutex;
        std::vector<std::unique_ptr<Sm3dlPicaDeferredPlanBatch>> Free;
        std::atomic<uint64_t> Live{0};
        std::atomic<uint64_t> Allocated{0};
    };
    struct BatchRecycler {
        std::shared_ptr<BatchPool> Pool;
        void operator()(Sm3dlPicaDeferredPlanBatch* batch) const noexcept;
    };

    static void EnsureBatchPlanStorageLocked(Sm3dlPicaDeferredPlanBatch& batch);
    static void CollectPredecodeJobs(const Sm3dlPicaVulkanDrawPlan& plan,
                                     std::vector<PredecodeJob>& jobs);
    static void RunPredecodeJob(const PredecodeJob& job);
    using DiscardResourceList = std::vector<decltype(Sm3dlPicaDrawSubmission::Resources)>;

    // Builds a pending slot without per-draw clock calls; returns true if the
    // slot was Pending and built/failed here, false if already handled.
    // When `discardResources` is provided, consumed submission resource vectors
    // are moved into it so heap deallocation runs outside mBuildMutex.
    bool BuildSlotLockedUntimed(
        Sm3dlPicaDeferredPlanBatch& batch, size_t index,
        DiscardResourceList* discardResources = nullptr);
    // Takes the build mutex, timing it only when it is contended.
    void LockBuild(std::unique_lock<std::mutex>& lock,
                   std::atomic<uint64_t>& waits,
                   std::atomic<uint64_t>& nanoseconds,
                   bool isConsumer = false);
    void EnqueuePredecodeJobs(std::vector<PredecodeJob>& jobs);
    void WorkerLoop();

    Sm3dlPicaVulkanShaderSourceCache& mShaderCache;
    std::shared_ptr<BatchPool> mPool = std::make_shared<BatchPool>();
    bool mDeferred = false;
    bool mWorker = false;
    std::atomic<bool> mPredecodeTextures{false};
    std::mutex mBuildMutex;
    // Non-zero while a render/consumer thread is waiting for mBuildMutex so
    // the chunked WorkerLoop yields after its current draw.
    std::atomic<uint32_t> mConsumerWaiting{0U};
    mutable std::mutex mQueueMutex;
    std::condition_variable mQueueReady;
    std::deque<std::shared_ptr<Sm3dlPicaDeferredPlanBatch>> mQueue;
    bool mStop = false;
    // Mirror of mStop the worker polls between slots without a lock.
    std::atomic<bool> mStopRequested{false};
    std::unique_ptr<PredecodeRunner> mPredecodeRunner;
    std::thread mThread;
    std::atomic<uint64_t> mDeferredDraws{0};
    std::atomic<uint64_t> mWorkerBuilds{0};
    std::atomic<uint64_t> mConsumerBuilds{0};
    std::atomic<uint64_t> mSerialBuilds{0};
    std::atomic<uint64_t> mWorkerNanoseconds{0};
    std::atomic<uint64_t> mConsumerNanoseconds{0};
    std::atomic<uint64_t> mSerialNanoseconds{0};
    std::atomic<uint64_t> mConsumerLockWaits{0};
    std::atomic<uint64_t> mConsumerLockWaitNanoseconds{0};
    std::atomic<uint64_t> mWorkerLockWaits{0};
    std::atomic<uint64_t> mWorkerLockWaitNanoseconds{0};
    std::atomic<uint64_t> mConsumerLocks{0};
    std::atomic<uint64_t> mWorkerIdleNanoseconds{0};
};

// Replaces a deferred placeholder with its built plan (no-op for a built
// plan). Builds it now if the worker has not. Not for two threads on the same
// plan; each placeholder resolves once.
bool ResolveSm3dlPicaDeferredDrawPlan(Sm3dlPicaVulkanDrawPlan& plan,
                                      std::string* error = nullptr);

// Resolves every draw of a frame and completes the strict identities that
// FinishFrames leaves to the resolution of a frame holding placeholders.
bool ResolveSm3dlPicaDeferredVisualFrame(Sm3dlPicaVisualFrame& frame,
                                         std::string* error = nullptr);

} // namespace Sm3dlNativeGame
