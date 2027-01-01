#include "sm3dl_native_pica_deferred_plan.h"
#include "sm3dl_switch_threads.h"

#include "fast/backends/gfx_deko3d.h"
#include "fast/backends/gfx_deko3d_dirty_atlas_plan.h"
#include "fast/sm3dl/pica_etc1_transcode.h"
#include "fast/sm3dl/pica_texture_predecode.h"

#include <array>
#include <chrono>
#include <exception>
#include <utility>

#if defined(__SWITCH__)
#include <switch.h>
#endif

namespace Sm3dlNativeGame {
namespace {

void SetError(std::string* error, std::string message) {
    if (error != nullptr) {
        *error = std::move(message);
    }
}

#if defined(__SWITCH__)
using PlanClockStamp = uint64_t;
inline PlanClockStamp PlanClockNow() noexcept {
    return armGetSystemTick();
}
inline uint64_t NanosecondsSince(PlanClockStamp start) noexcept {
    return armTicksToNs(armGetSystemTick() - start);
}
#else
using PlanClockStamp = std::chrono::steady_clock::time_point;
inline PlanClockStamp PlanClockNow() noexcept {
    return std::chrono::steady_clock::now();
}
inline uint64_t NanosecondsSince(PlanClockStamp start) noexcept {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - start)
            .count());
}
#endif

} // namespace

// A texture of a freshly built plan decoded off the render thread (bytes
// shared with the plan, so it outlives a plan the renderer takes).
struct Sm3dlPicaDeferredPlanBuilder::PredecodeJob {
    ::Fast::Sm3dl::PicaPredecodeKey Key;
    uint8_t MaxMipLevel = 0U;
    bool PreferEtc2 = false;
    std::shared_ptr<const std::vector<uint8_t>> Bytes;
};

void Sm3dlPicaDeferredPlanBuilder::CollectPredecodeJobsLocked(
    const Sm3dlPicaVulkanDrawPlan& plan,
    std::vector<Sm3dlPicaDeferredPlanBuilder::PredecodeJob>& jobs) {
    if (plan.Textures.empty()) {
        return;
    }
    auto& cache = ::Fast::Sm3dl::SharedPicaPredecodeCache();
    const bool hwEtc2Bypass = ::Fast::Deko3d::HardwareEtc2PredecodeBypassActive();
    const bool dirtyAtlasBypass = ::Fast::Deko3d::GpuScaleForceDynamicDirtyActive();
    const uint8_t bypassFlags = static_cast<uint8_t>(
        (hwEtc2Bypass ? 1U : 0U) | (dirtyAtlasBypass ? 2U : 0U));
    const uint64_t seenGen = cache.SeenGeneration();
    if (seenGen != mPredecodeSeenCacheGen ||
        bypassFlags != mPredecodeSeenBypassFlags || mPredecodeSeenEpoch == 0U) {
        mPredecodeSeenCacheGen = seenGen;
        mPredecodeSeenBypassFlags = bypassFlags;
        ++mPredecodeSeenEpoch;
        if (mPredecodeSeenEpoch == 0U) {
            mPredecodeSeenL1.fill({});
            mPredecodeSeenEpoch = 1U;
        }
    }
    for (const auto& texture : plan.Textures) {
        if (texture.State.Type == 2U || !texture.NativeContentHashAvailable ||
            !texture.CopyReferences.empty() ||
            texture.SharedNativeBytes == nullptr) {
            continue;
        }
        const uint32_t levels = ::Fast::Sm3dl::PicaTextureMipCount(
            texture.State.Width, texture.State.Height,
            texture.State.MaxMipLevel);
        if (levels == 0U) {
            continue;
        }
        const ::Fast::Sm3dl::PicaPredecodeKey key{
            texture.NativeContentHash, texture.State.Width,
            texture.State.Height, texture.State.Format,
            static_cast<uint8_t>(levels)};
        const size_t l1Idx =
            ::Fast::Sm3dl::PicaPredecodeKeyHash{}(key) & (kPredecodeSeenL1Slots - 1U);
        auto& l1Slot = mPredecodeSeenL1[l1Idx];
        if (l1Slot.Epoch == mPredecodeSeenEpoch &&
            l1Slot.ContentHash == key.ContentHash &&
            l1Slot.Width == key.Width &&
            l1Slot.Height == key.Height &&
            l1Slot.Format == key.Format &&
            l1Slot.MipLevels == key.MipLevels) {
            continue;
        }
        const auto markHandled = [&]() noexcept {
            l1Slot.ContentHash = key.ContentHash;
            l1Slot.Width = key.Width;
            l1Slot.Height = key.Height;
            l1Slot.Format = key.Format;
            l1Slot.MipLevels = key.MipLevels;
            l1Slot.Epoch = mPredecodeSeenEpoch;
        };
        // When Deko3D's incremental dirty-tile dynamic atlas path is active,
        // skip full-atlas CPU predecoding on >512 single-level atlases so
        // animated tile ticks do not burn background CPU decoding 1M+ pixels.
        if (levels == 1U && dirtyAtlasBypass &&
            (texture.State.Width > 512U || texture.State.Height > 512U) &&
            ::Fast::Deko3d::IsDirtyTileAtlasFormatSupported(texture.State.Format)) {
            markHandled();
            continue;
        }
        // When hardware RGB_ETC2 upload is active, enqueue ETC1/ETC1A4 for
        // off-render-thread ETC2 block transcoding + opacity verification
        // (falling back to RGBA8 off-thread if any mip level is refused).
        const bool preferEtc2 =
            hwEtc2Bypass &&
            (texture.State.Format == 12U || texture.State.Format == 13U);
        if (cache.Claim(key)) {
            jobs.push_back({key, texture.State.MaxMipLevel, preferEtc2,
                            texture.SharedNativeBytes});
        }
        markHandled();
    }
}

void Sm3dlPicaDeferredPlanBuilder::RunPredecodeJob(
    const Sm3dlPicaDeferredPlanBuilder::PredecodeJob& job) {
    auto& cache = ::Fast::Sm3dl::SharedPicaPredecodeCache();
    if (!cache.IsClaimedPending(job.Key)) {
        return;
    }
    cache.Put(job.Key, ::Fast::Sm3dl::PredecodePicaTextureMips(
                           job.Key.Format, job.Key.Width, job.Key.Height,
                           job.MaxMipLevel, *job.Bytes, job.PreferEtc2));
}

namespace {

// Maximum consecutive slots the worker builds per mBuildMutex acquisition when
// no consumer thread is waiting. Keeps lock hold time short while amortizing
// per-chunk lock/clock overhead (mConsumerWaiting still yields after 1 draw).
constexpr size_t kWorkerChunkSize = 8U;
// Minimum consumer-built predecode jobs collected before eagerly waking the
// predecode runner mid-resolve (remaining jobs flush when Run::Close() unlocks).
constexpr size_t kConsumerPredecodeFlushThreshold = 8U;

} // namespace

// Dedicated asynchronous texture predecode runner owned by the builder so both
// WorkerLoop() and consumer-side Resolve() can offload cold native texture
// decodes off the render thread. Starts lazily on the first predecode chunk
// and joins cleanly in StopWorker() / destructor.
class Sm3dlPicaDeferredPlanBuilder::PredecodeRunner {
  public:
    explicit PredecodeRunner(const std::atomic<bool>& stopRequested) noexcept
        : mStopRequested(stopRequested) {}

    PredecodeRunner(const PredecodeRunner&) = delete;
    PredecodeRunner& operator=(const PredecodeRunner&) = delete;

    ~PredecodeRunner() { Stop(); }

    void Reset() {
        std::lock_guard lock(mMutex);
        mStop = false;
    }

    void EnsureStarted() {
        std::lock_guard lock(mMutex);
        if (mStop || mThread.joinable()) {
            return;
        }
        mThread = std::thread([this] { WorkerMain(); });
    }

    void Enqueue(std::vector<PredecodeJob>& jobs) {
        if (jobs.empty()) {
            return;
        }
        {
            std::lock_guard lock(mMutex);
            if (mStop) {
                jobs.clear();
                return;
            }
            if (!mThread.joinable()) {
                mThread = std::thread([this] { WorkerMain(); });
            }
            if (mHead > 0U && mHead == mJobs.size()) {
                mJobs.clear();
                mHead = 0U;
            }
            mJobs.reserve(mJobs.size() + jobs.size());
            for (auto& job : jobs) {
                mJobs.push_back(std::move(job));
            }
            jobs.clear();
            mHasQueued.store(true, std::memory_order_release);
        }
        mReady.notify_one();
    }

    bool TryPopOne(PredecodeJob& out) {
        if (!mHasQueued.load(std::memory_order_acquire)) {
            return false;
        }
        std::lock_guard lock(mMutex);
        if (mHead >= mJobs.size()) {
            mJobs.clear();
            mHead = 0U;
            mHasQueued.store(false, std::memory_order_release);
            return false;
        }
        out = std::move(mJobs[mHead++]);
        if (mHead == mJobs.size()) {
            mJobs.clear();
            mHead = 0U;
            mHasQueued.store(false, std::memory_order_release);
        }
        return true;
    }

    void Stop() {
        {
            std::lock_guard lock(mMutex);
            mStop = true;
        }
        mReady.notify_all();
        if (mThread.joinable()) {
            mThread.join();
        }
        std::lock_guard lock(mMutex);
        mJobs.clear();
        mHead = 0U;
        mHasQueued.store(false, std::memory_order_release);
    }

  private:
    void WorkerMain() {
#if defined(__SWITCH__)
        // Prefer core 1 (mask 1|2) at predecode priority (0x30), strictly below
        // PicaPlan (0x2F), StepPrePrepare (0x2E), PicaFrontend (0x2D),
        // Render/Game (0x2C), and Audio (0x2B), while staying above 0x3B
        // service/RomFS/pack threads so cold scene decodes finish promptly.
        (void)svcSetThreadCoreMask(threadGetCurHandle(), 1, 0x6U);
        (void)svcSetThreadPriority(threadGetCurHandle(), kSwitchPredecodePriority);
#endif
        for (;;) {
            PredecodeJob job;
            {
                std::unique_lock lock(mMutex);
                mReady.wait(lock, [&] {
                    return mStop || mHead < mJobs.size();
                });
                if (mStop) {
                    return;
                }
                job = std::move(mJobs[mHead++]);
                if (mHead == mJobs.size()) {
                    mJobs.clear();
                    mHead = 0U;
                    mHasQueued.store(false, std::memory_order_release);
                }
            }
            if (mStopRequested.load(std::memory_order_relaxed)) {
                return;
            }
            RunPredecodeJob(job);
        }
    }

    const std::atomic<bool>& mStopRequested;
    std::mutex mMutex;
    std::condition_variable mReady;
    std::vector<PredecodeJob> mJobs;
    size_t mHead = 0U;
    bool mStop = false;
    std::atomic<bool> mHasQueued{false};
    std::thread mThread;
};

Sm3dlPicaDeferredPlanBuilder::Sm3dlPicaDeferredPlanBuilder(
    Sm3dlPicaVulkanShaderSourceCache& shaderCache)
    : mShaderCache(shaderCache),
      mPredecodeRunner(std::make_unique<PredecodeRunner>(mStopRequested)) {}

Sm3dlPicaDeferredPlanBuilder::~Sm3dlPicaDeferredPlanBuilder() {
    StopWorker();
}

void Sm3dlPicaDeferredPlanBuilder::SetPredecodeTextures(bool enabled) {
    mPredecodeTextures.store(enabled, std::memory_order_relaxed);
    if (enabled && mDeferred && !mStopRequested.load(std::memory_order_relaxed) &&
        mPredecodeRunner != nullptr) {
        mPredecodeRunner->EnsureStarted();
    }
}

void Sm3dlPicaDeferredPlanBuilder::Configure(bool deferred, bool worker) {
    mDeferred = deferred;
    mWorker = deferred && worker;
    if (mWorker && !mThread.joinable()) {
        {
            std::lock_guard lock(mQueueMutex);
            mStop = false;
            mStopRequested.store(false, std::memory_order_relaxed);
        }
        if (mPredecodeRunner != nullptr) {
            mPredecodeRunner->Reset();
            if (mPredecodeTextures.load(std::memory_order_relaxed)) {
                mPredecodeRunner->EnsureStarted();
            }
        }
        mThread = std::thread([this] { WorkerLoop(); });
    } else if (mWorker) {
        if (mPredecodeRunner != nullptr &&
            mPredecodeTextures.load(std::memory_order_relaxed)) {
            mPredecodeRunner->EnsureStarted();
        }
    } else if (!mWorker) {
        StopWorker();
        if (mDeferred) {
            mStopRequested.store(false, std::memory_order_relaxed);
            if (mPredecodeRunner != nullptr) {
                mPredecodeRunner->Reset();
                if (mPredecodeTextures.load(std::memory_order_relaxed)) {
                    mPredecodeRunner->EnsureStarted();
                }
            }
        }
    }
}

void Sm3dlPicaDeferredPlanBuilder::StopWorker() {
    if (mThread.joinable()) {
        {
            std::lock_guard lock(mQueueMutex);
            mStop = true;
            mStopRequested.store(true, std::memory_order_relaxed);
        }
        mQueueReady.notify_all();
        mThread.join();
    } else {
        mStopRequested.store(true, std::memory_order_relaxed);
    }
    if (mPredecodeRunner != nullptr) {
        mPredecodeRunner->Stop();
    }
    std::lock_guard lock(mQueueMutex);
    // Unbuilt slots stay pending: their plans are built when resolved.
    mQueue.clear();
    mWorker = false;
}

void Sm3dlPicaDeferredPlanBuilder::EnqueuePredecodeJobs(
    std::vector<PredecodeJob>& jobs) {
    if (jobs.empty()) {
        return;
    }
    if (mPredecodeRunner == nullptr ||
        mStopRequested.load(std::memory_order_relaxed)) {
        jobs.clear();
        return;
    }
    mPredecodeRunner->Enqueue(jobs);
}

bool Sm3dlPicaDeferredPlanBuilder::Build(Sm3dlPicaDrawSubmission& submission,
                                         Sm3dlPicaVulkanDrawPlan& plan,
                                         std::string* error) {
    const auto started = PlanClockNow();
    std::lock_guard lock(mBuildMutex);
    const bool built = BuildSm3dlPicaVulkanDrawPlanAndConsumeResources(
        submission, plan, error, &mShaderCache);
    mSerialBuilds.fetch_add(1U, std::memory_order_relaxed);
    mSerialNanoseconds.fetch_add(NanosecondsSince(started),
                                 std::memory_order_relaxed);
    return built;
}

// Pooled batches: covers the steady-state live batch working set across
// frames in flight and worker queue (~7-8 live) without pinning extra memory.
constexpr size_t kPooledBatches = 8U;

void Sm3dlPicaDeferredPlanBuilder::BatchRecycler::operator()(
    Sm3dlPicaDeferredPlanBatch* batch) const noexcept {
    using Status = Sm3dlPicaDeferredPlanBatch::SlotStatus;
    // Release what the batch still references (submission snapshots, plans
    // nobody took) but keep every vector's capacity.
    batch->Submissions.clear();
    for (size_t index = 0; index < batch->Status.size(); ++index) {
        if (batch->Status[index] == Status::Built) {
            batch->Plans[index].ReleasePayloads();
        }
    }
    batch->Status.clear();
    batch->Published.store(false, std::memory_order_relaxed);
    batch->WorkerCompleted.store(false, std::memory_order_relaxed);
    batch->Builder = nullptr;
    Pool->Live.fetch_sub(1U, std::memory_order_relaxed);
    std::unique_ptr<Sm3dlPicaDeferredPlanBatch> owned(batch);
    std::lock_guard lock(Pool->Mutex);
    if (Pool->Free.size() < kPooledBatches) {
        Pool->Free.push_back(std::move(owned));
    }
}

std::shared_ptr<Sm3dlPicaDeferredPlanBatch>
Sm3dlPicaDeferredPlanBuilder::BeginBatch(
    std::vector<Sm3dlPicaDrawSubmission>& drained) {
    std::unique_ptr<Sm3dlPicaDeferredPlanBatch> storage;
    {
        std::lock_guard lock(mPool->Mutex);
        if (!mPool->Free.empty()) {
            storage = std::move(mPool->Free.back());
            mPool->Free.pop_back();
        }
    }
    if (storage == nullptr) {
        storage = std::make_unique<Sm3dlPicaDeferredPlanBatch>();
        mPool->Allocated.fetch_add(1U, std::memory_order_relaxed);
    }
    mPool->Live.fetch_add(1U, std::memory_order_relaxed);
    std::shared_ptr<Sm3dlPicaDeferredPlanBatch> batch(storage.release(),
                                                      BatchRecycler{mPool});
    batch->Builder = this;
    batch->Published.store(false, std::memory_order_relaxed);
    batch->WorkerCompleted.store(false, std::memory_order_relaxed);
    batch->PlaceholderCount = 0U;
    batch->ComputeStrictIdentities =
        mComputeStrictIdentities.load(std::memory_order_relaxed);
    // The recycled vector is empty and keeps its capacity: the submission
    // queue fills it next, without regrowing.
    batch->Submissions.clear();
    batch->Submissions.swap(drained);
    const size_t count = batch->Submissions.size();
    batch->Slots.resize(count);
    batch->Status.assign(count, Sm3dlPicaDeferredPlanBatch::SlotStatus::Unused);
    for (size_t index = 0; index < count; ++index) {
        batch->Slots[index].Batch = batch.get();
        batch->Slots[index].Index = static_cast<uint32_t>(index);
    }
    return batch;
}

Sm3dlPicaVulkanDrawPlan Sm3dlPicaDeferredPlanBuilder::MakeDeferredPlan(
    const std::shared_ptr<Sm3dlPicaDeferredPlanBatch>& batch, size_t index) {
    Sm3dlPicaVulkanDrawPlan plan(Sm3dlPicaUninitializedTag{});
    FillDeferredPlan(batch, index, plan);
    return plan;
}

void Sm3dlPicaDeferredPlanBuilder::FillDeferredPlan(
    const std::shared_ptr<Sm3dlPicaDeferredPlanBatch>& batch, size_t index,
    Sm3dlPicaVulkanDrawPlan& plan) {
    const auto& submission = batch->Submissions[index];
    auto& slot = batch->Slots[index];
    // The producers the built plan's textures will carry (the plan builder
    // takes exactly these, enabled slot by slot): the guest side pins them
    // while the placeholder is pending. Fast-path the 99.9% case where no
    // resource carries derived copy references.
    if (!slot.CopyReferences.empty()) {
        slot.CopyReferences.clear();
    }
    bool hasCopyRefs = false;
    for (const auto& resource : submission.Resources) {
        if (!resource.CopyReferences.empty()) {
            hasCopyRefs = true;
            break;
        }
    }
    if (hasCopyRefs) [[unlikely]] {
        for (size_t texture = 0; texture < submission.State.Textures.size();
             ++texture) {
            if (!submission.State.Textures[texture].Enabled) {
                continue;
            }
            for (const auto& resource : submission.Resources) {
                if (resource.Kind == Sm3dlPicaResourceKind::Texture &&
                    resource.Slot == texture) {
                    slot.CopyReferences.insert(slot.CopyReferences.end(),
                                               resource.CopyReferences.begin(),
                                               resource.CopyReferences.end());
                    break;
                }
            }
        }
    }
    batch->Status[index] = Sm3dlPicaDeferredPlanBatch::SlotStatus::Pending;

    plan.SubmissionId = submission.Id;
    plan.CommandListAddress = submission.Packet.CommandListAddress;
    plan.CommandListOffsetWords = submission.Packet.CommandListOffsetWords;
    plan.CompositionDomain = submission.Packet.CompositionDomain;
    plan.Composition = submission.Packet.Composition;
    plan.State = submission.State;
    plan.DeferredMetaValid.Value = false;
    plan.LightBindingFlags &= ~Sm3dlPicaVulkanDrawPlan::kLightBindingDefaultFlag;
    plan.NonZeroLoaderMask = 0x0FFFU;
    plan.VertexFloatUniformNonZeroPageMask = 0x00FFFFFFU;
    // Aliasing pointer: the slot keeps its whole batch alive.
    plan.Deferred = std::shared_ptr<const Sm3dlPicaDeferredPlanSlot>(
        batch, &slot);
    ++batch->PlaceholderCount;
}

void Sm3dlPicaDeferredPlanBuilder::Publish(
    std::shared_ptr<Sm3dlPicaDeferredPlanBatch> batch) {
    if (batch == nullptr) {
        return;
    }
    mDeferredDraws.fetch_add(batch->PlaceholderCount, std::memory_order_relaxed);
    // Ownership barrier: everything the guest thread wrote into the batch
    // happens before any worker or consumer build/resolution of it.
    batch->Published.store(true, std::memory_order_release);
    if (!mWorker) {
        return;
    }
    std::array<std::shared_ptr<Sm3dlPicaDeferredPlanBatch>, 8> retired;
    size_t retiredCount = 0U;
    {
        std::lock_guard lock(mQueueMutex);
        // Drop batches the renderer already finished while the worker was
        // preempted: under mQueueMutex, use_count() == 1 proves no placeholder
        // and not the worker still reference the batch.
        size_t write = 0U;
        for (size_t read = 0U; read < mQueue.size(); ++read) {
            if (mQueue[read].use_count() == 1 && retiredCount < retired.size()) {
                retired[retiredCount++] = std::move(mQueue[read]);
            } else {
                if (write != read) {
                    mQueue[write] = std::move(mQueue[read]);
                }
                ++write;
            }
        }
        mQueue.resize(write);
        mQueue.push_back(std::move(batch));
    }
    // Dropping `retired` outside mQueueMutex returns batches to mPool->Free.
    for (size_t i = 0U; i < retiredCount; ++i) {
        retired[i].reset();
    }
    mQueueReady.notify_one();
}

void Sm3dlPicaDeferredPlanBuilder::LockBuild(
    std::unique_lock<std::mutex>& lock, std::atomic<uint64_t>& waits,
    std::atomic<uint64_t>& nanoseconds, bool isConsumer) {
    if (lock.try_lock()) {
        return;
    }
    const auto started = PlanClockNow();
    if (isConsumer) {
        mConsumerWaiting.fetch_add(1U, std::memory_order_relaxed);
    }
    lock.lock();
    if (isConsumer) {
        mConsumerWaiting.fetch_sub(1U, std::memory_order_relaxed);
    }
    waits.fetch_add(1U, std::memory_order_relaxed);
    nanoseconds.fetch_add(NanosecondsSince(started), std::memory_order_relaxed);
}

void Sm3dlPicaDeferredPlanBuilder::EnsureBatchPlanStorageLocked(
    Sm3dlPicaDeferredPlanBatch& batch) {
    const size_t needed = batch.Status.size();
    if (batch.Plans.size() < needed) {
        // Plans are several kilobytes each: grown by a builder (never on the
        // guest thread) and kept by the recycled batch.
        batch.Plans.reserve(needed);
        while (batch.Plans.size() < needed) {
            auto& slotPlan =
                batch.Plans.emplace_back(Sm3dlPicaUninitializedTag{});
            // Keep State initialized once on first vector growth so any later
            // reallocation moves valid bytes while per-draw builds skip copying
            // State (placeholders already hold State from FillDeferredPlan).
            slotPlan.State = {};
        }
    }
    if (batch.Errors.size() < needed) {
        batch.Errors.resize(needed);
    }
    if (batch.ComputeStrictIdentities &&
        batch.StrictIdentities.size() < needed) {
        batch.StrictIdentities.resize(needed, 0U);
    }
}

bool Sm3dlPicaDeferredPlanBuilder::BuildSlotLockedUntimed(
    Sm3dlPicaDeferredPlanBatch& batch, size_t index,
    DiscardResourceList* discardResources) {
    using Status = Sm3dlPicaDeferredPlanBatch::SlotStatus;
    if (batch.Status[index] != Status::Pending) {
        return false;
    }
    batch.Errors[index].clear();
    bool built = false;
    try {
        built = BuildSm3dlPicaVulkanDrawPlanAndConsumeResources(
            batch.Submissions[index], batch.Plans[index],
            &batch.Errors[index], &mShaderCache);
    } catch (const std::exception& exception) {
        batch.Errors[index] = exception.what();
    } catch (...) {
        batch.Errors[index] = "native PICA deferred plan build threw";
    }
    if (built && batch.ComputeStrictIdentities) {
        batch.StrictIdentities[index] =
            ComputeSm3dlPicaVisualDrawIdentity(batch.Plans[index]);
    }
    // Release the snapshot payloads the plan did not take. Never assign a
    // default submission here: a default packet allocates four fresh 16 KiB
    // shader stores (64 KiB per draw), the heap churn that made the console's
    // cost grow with play time. The packet's shared shader and LUT stores go
    // when the batch is recycled (or cleared below once every slot is built).
    if (discardResources != nullptr) {
        if (!batch.Submissions[index].Resources.empty()) {
            discardResources->push_back(std::move(batch.Submissions[index].Resources));
            batch.Submissions[index].Resources.clear();
        }
    } else {
        batch.Submissions[index].Resources.clear();
    }
    batch.Status[index] = built ? Status::Built : Status::Failed;
    return true;
}

void Sm3dlPicaDeferredPlanBuilder::WorkerLoop() {
    // Switch: stay at PicaPlan priority (0x2E), strictly below Render (0x2D)
    // and GxWorker (0x2D). Horizon does not time-slice at 0x2D, so matching
    // Render priority on core 2 caused Render wakeups to stall behind plan
    // chunks. Lower further to 0x3B while stealing background predecode work.
    PlaceSwitchThread(SwitchThreadRole::PicaPlan);
    // Retains vector capacity across batches so finished submissions and
    // predecode job lists avoid per-batch heap allocation/destruction on hot paths.
    std::vector<Sm3dlPicaDrawSubmission> discardSubmissions;
    DiscardResourceList discardChunkResources;
    discardChunkResources.reserve(kWorkerChunkSize);
    std::vector<PredecodeJob> predecode;
    for (;;) {
        // Help drain any remaining predecode backlog while no plan batch is
        // queued (parallel decode during scene-load texture bursts), yielding
        // immediately if a new batch arrives or shutdown is requested.
        bool loweredForSteal = false;
        while (!mStopRequested.load(std::memory_order_relaxed)) {
            {
                std::lock_guard lock(mQueueMutex);
                if (mStop || !mQueue.empty()) {
                    break;
                }
            }
            PredecodeJob stolen;
            if (mPredecodeRunner == nullptr ||
                !mPredecodeRunner->TryPopOne(stolen)) {
                break;
            }
#if defined(__SWITCH__)
            if (!loweredForSteal) {
                (void)svcSetThreadPriority(threadGetCurHandle(),
                                           kSwitchPredecodePriority);
                loweredForSteal = true;
            }
#else
            (void)loweredForSteal;
#endif
            RunPredecodeJob(stolen);
        }
#if defined(__SWITCH__)
        if (loweredForSteal) {
            (void)svcSetThreadPriority(threadGetCurHandle(),
                                       kSwitchPicaPlanPriority);
        }
#endif
        std::shared_ptr<Sm3dlPicaDeferredPlanBatch> batch;
        {
            std::unique_lock lock(mQueueMutex);
            if (!mStop && mQueue.empty()) {
                const auto idleStart = PlanClockNow();
                mQueueReady.wait(lock,
                                 [&] { return mStop || !mQueue.empty(); });
                mWorkerIdleNanoseconds.fetch_add(NanosecondsSince(idleStart),
                                                 std::memory_order_relaxed);
            }
            if (mStop) {
                return;
            }
            batch = mQueue.front();
        }
        NoteSwitchThreadCore();
        // Counters published once per batch, not per draw (A57 has no LSE
        // atomics: each read-modify-write is an exclusive-monitor loop).
        uint64_t builds = 0U;
        uint64_t nanoseconds = 0U;
        bool stopping = false;
        bool storageReady = false;
        bool workerCompletedBatch = false;
        predecode.clear();
        const size_t slotCount = batch->Status.size();
        const bool predecodeEnabled =
            mPredecodeTextures.load(std::memory_order_relaxed);
        for (size_t index = 0; index < slotCount;) {
            // Nobody holds a placeholder of this batch any more (a dropped
            // frame, a reset): nothing left worth building.
            if (batch.use_count() <= 2) {
                break;
            }
            if (mStopRequested.load(std::memory_order_relaxed)) {
                stopping = true;
                break;
            }
            std::unique_lock buildLock(mBuildMutex, std::defer_lock);
            LockBuild(buildLock, mWorkerLockWaits, mWorkerLockWaitNanoseconds);
            if (!storageReady) {
                EnsureBatchPlanStorageLocked(*batch);
                storageReady = true;
            }
            const auto chunkStart = PlanClockNow();
            uint64_t chunkBuilds = 0U;
            size_t chunkCount = 0U;
            while (index < slotCount && chunkCount < kWorkerChunkSize) {
                if (BuildSlotLockedUntimed(*batch, index, &discardChunkResources)) {
                    ++chunkBuilds;
                    if (predecodeEnabled &&
                        batch->Status[index] ==
                            Sm3dlPicaDeferredPlanBatch::SlotStatus::Built) {
                        CollectPredecodeJobsLocked(batch->Plans[index], predecode);
                    }
                }
                ++index;
                ++chunkCount;
                if (index == slotCount) {
                    if (!batch->Submissions.empty()) {
                        // Every Pending slot has transitioned to Built, Failed,
                        // or Taken; swap Submissions out under the existing
                        // lock so destruction happens off-lock here instead of
                        // on the render thread inside BatchRecycler.
                        discardSubmissions.swap(batch->Submissions);
                    }
                    batch->WorkerCompleted.store(true,
                                                 std::memory_order_release);
                    workerCompletedBatch = true;
                    break;
                }
                if (mConsumerWaiting.load(std::memory_order_relaxed) != 0U ||
                    mStopRequested.load(std::memory_order_relaxed) ||
                    batch.use_count() <= 2) {
                    break;
                }
            }
            if (chunkBuilds != 0U) {
                const uint64_t spent = NanosecondsSince(chunkStart);
                builds += chunkBuilds;
                nanoseconds += spent >= chunkBuilds ? spent : chunkBuilds;
            }
            buildLock.unlock();
            if (!discardChunkResources.empty()) {
                discardChunkResources.clear();
            }
            // Dispatch newly discovered textures immediately after each chunk
            // so decoding starts promptly while remaining draws are still being
            // planned instead of waiting for the entire batch to complete.
            if (!predecode.empty()) {
                if (!mStopRequested.load(std::memory_order_relaxed) &&
                    (workerCompletedBatch || batch.use_count() > 2)) {
                    EnqueuePredecodeJobs(predecode);
                } else {
                    predecode.clear();
                }
            }
        }
        mWorkerBuilds.fetch_add(builds, std::memory_order_relaxed);
        mWorkerNanoseconds.fetch_add(nanoseconds, std::memory_order_relaxed);
        if (stopping) {
            return;
        }
        {
            std::lock_guard lock(mQueueMutex);
            if (!mQueue.empty() && mQueue.front() == batch) {
                mQueue.pop_front();
            }
        }
        batch.reset();
        discardSubmissions.clear();
        predecode.clear();
    }
}

Sm3dlPicaDeferredPlanStats Sm3dlPicaDeferredPlanBuilder::Stats() const noexcept {
    Sm3dlPicaDeferredPlanStats stats;
    stats.LiveBatches = mPool->Live.load(std::memory_order_relaxed);
    stats.AllocatedBatches = mPool->Allocated.load(std::memory_order_relaxed);
    {
        std::lock_guard lock(mPool->Mutex);
        stats.PooledBatches = mPool->Free.size();
    }
    {
        std::lock_guard lock(mQueueMutex);
        stats.QueuedBatches = mQueue.size();
    }
    stats.DeferredDraws = mDeferredDraws.load(std::memory_order_relaxed);
    stats.WorkerBuilds = mWorkerBuilds.load(std::memory_order_relaxed);
    stats.ConsumerBuilds = mConsumerBuilds.load(std::memory_order_relaxed);
    stats.SerialBuilds = mSerialBuilds.load(std::memory_order_relaxed);
    stats.WorkerBuildNanoseconds =
        mWorkerNanoseconds.load(std::memory_order_relaxed);
    stats.ConsumerBuildNanoseconds =
        mConsumerNanoseconds.load(std::memory_order_relaxed);
    stats.SerialBuildNanoseconds =
        mSerialNanoseconds.load(std::memory_order_relaxed);
    stats.ConsumerLockWaits = mConsumerLockWaits.load(std::memory_order_relaxed);
    stats.ConsumerLockWaitNanoseconds =
        mConsumerLockWaitNanoseconds.load(std::memory_order_relaxed);
    stats.WorkerLockWaits = mWorkerLockWaits.load(std::memory_order_relaxed);
    stats.WorkerLockWaitNanoseconds =
        mWorkerLockWaitNanoseconds.load(std::memory_order_relaxed);
    stats.ConsumerLocks = mConsumerLocks.load(std::memory_order_relaxed);
    stats.WorkerIdleNanoseconds =
        mWorkerIdleNanoseconds.load(std::memory_order_relaxed);
    return stats;
}

// Resolution of placeholders under the build mutex (friend of the builder).
class DeferredPlanResolver {
  public:
    // One run of resolutions under one acquisition of a builder's build
    // mutex. It holds a reference to the run's batch, so no placeholder
    // released inside the run can recycle the batch (vector clears) while
    // the worker is locked out; the batch reference goes after the unlock.
    class Run {
      public:
        Run() = default;
        Run(const Run&) = delete;
        Run& operator=(const Run&) = delete;
        ~Run() { Close(); }

        [[nodiscard]] bool Open() const noexcept { return mLock.owns_lock(); }
        [[nodiscard]] const Sm3dlPicaDeferredPlanBatch* Batch() const noexcept {
            return mBatch;
        }
        [[nodiscard]] uint32_t Resolved() const noexcept { return mResolved; }
        [[nodiscard]] uint32_t BuiltCount() const noexcept { return mBuiltHereCount; }

        void Begin(const std::shared_ptr<const Sm3dlPicaDeferredPlanSlot>& slot) {
            mBatch = slot->Batch;
            mBuilder = mBatch->Builder;
            mKeeper = slot;
            mLock = std::unique_lock<std::mutex>(mBuilder->mBuildMutex,
                                                 std::defer_lock);
            mBuilder->LockBuild(mLock, mBuilder->mConsumerLockWaits,
                                mBuilder->mConsumerLockWaitNanoseconds, true);
            mResolved = 0U;
            mBuiltHereCount = 0U;
        }

        void Close() {
            if (mLock.owns_lock()) {
                mLock.unlock();
            }
            if (!mPredecodeJobs.empty()) {
                if (mBuilder != nullptr) {
                    mBuilder->EnqueuePredecodeJobs(mPredecodeJobs);
                } else {
                    mPredecodeJobs.clear();
                }
            }
            if (!mDiscardResources.empty()) {
                mDiscardResources.clear();
            }
            if (mBuilder != nullptr) {
                mBuilder->mConsumerLocks.fetch_add(1U, std::memory_order_relaxed);
                if (mBuilds != 0U) {
                    mBuilder->mConsumerBuilds.fetch_add(
                        mBuilds, std::memory_order_relaxed);
                    mBuilder->mConsumerNanoseconds.fetch_add(
                        mNanoseconds, std::memory_order_relaxed);
                }
            }
            mBuilds = 0U;
            mNanoseconds = 0U;
            mBuilder = nullptr;
            mBatch = nullptr;
            mKeeper.reset();  // after the unlock: may recycle the batch
        }

        // `slot` was moved out of `plan` by the caller (who keeps it alive);
        // the run's mutex is held and the slot belongs to the run's batch.
        bool Resolve(const Sm3dlPicaDeferredPlanSlot& slot,
                     Sm3dlPicaVulkanDrawPlan& plan, std::string* error,
                     uint64_t* strictIdentityOut = nullptr) {
            using Status = Sm3dlPicaDeferredPlanBatch::SlotStatus;
            auto& batch = *slot.Batch;
            const size_t index = slot.Index;
            ++mResolved;
            if (index >= batch.Status.size() ||
                !batch.Published.load(std::memory_order_acquire)) {
                SetError(error, "native PICA deferred plan was never published");
                return false;
            }
            if (batch.Status[index] == Status::Pending) {
                // Consumer build: write directly into the caller's plan instead
                // of building into batch.Plans[index] and copying ~4 KiB across
                // a move-assignment. The placeholder already carries the header
                // fields and decoded State from FillDeferredPlan.
                const auto started = PlanClockNow();
                std::string buildError;
                bool built = false;
                try {
                    built = BuildSm3dlPicaVulkanDrawPlanAndConsumeResourcesKeepingState(
                        batch.Submissions[index], plan, &buildError,
                        &mBuilder->mShaderCache);
                } catch (const std::exception& exception) {
                    buildError = exception.what();
                } catch (...) {
                    buildError = "native PICA deferred plan build threw";
                }
                if (!batch.Submissions[index].Resources.empty()) {
                    mDiscardResources.push_back(std::move(batch.Submissions[index].Resources));
                    batch.Submissions[index].Resources.clear();
                }
                const uint64_t spent = NanosecondsSince(started);
                ++mBuilds;
                mNanoseconds += spent != 0U ? spent : 1U;
                ++mBuiltHereCount;
                if (built) {
                    if (mBuilder->mPredecodeTextures.load(
                            std::memory_order_relaxed) &&
                        !mBuilder->mStopRequested.load(
                            std::memory_order_relaxed)) {
                        mBuilder->CollectPredecodeJobsLocked(
                            plan, mPredecodeJobs);
                        if (mPredecodeJobs.size() >=
                            kConsumerPredecodeFlushThreshold) {
                            mBuilder->EnqueuePredecodeJobs(mPredecodeJobs);
                        }
                    }
                    if (strictIdentityOut != nullptr) {
                        *strictIdentityOut =
                            ComputeSm3dlPicaVisualDrawIdentity(plan);
                    }
                    batch.Status[index] = Status::Taken;
                    return true;
                }
                if (batch.Errors.size() < batch.Status.size()) {
                    batch.Errors.resize(batch.Status.size());
                }
                batch.Errors[index] = std::move(buildError);
                batch.Status[index] = Status::Failed;
                SetError(error, "native PICA Vulkan plan failed: " +
                                    batch.Errors[index]);
                return false;
            }
            switch (batch.Status[index]) {
            case Status::Built:
                // Move builder outputs straight into the caller's plan without
                // recopying header fields or State already set by FillDeferredPlan.
                plan.MoveResolvedPayloadFrom(std::move(batch.Plans[index]));
                if (strictIdentityOut != nullptr) {
                    *strictIdentityOut =
                        (batch.ComputeStrictIdentities &&
                         index < batch.StrictIdentities.size())
                            ? batch.StrictIdentities[index]
                            : ComputeSm3dlPicaVisualDrawIdentity(plan);
                }
                batch.Status[index] = Status::Taken;
                return true;
            case Status::Failed:
                SetError(error, "native PICA Vulkan plan failed: " +
                                    batch.Errors[index]);
                return false;
            default:
                SetError(error, "native PICA deferred plan resolved twice");
                return false;
            }
        }

      private:
        std::unique_lock<std::mutex> mLock;
        Sm3dlPicaDeferredPlanBuilder* mBuilder = nullptr;
        const Sm3dlPicaDeferredPlanBatch* mBatch = nullptr;
        std::shared_ptr<const Sm3dlPicaDeferredPlanSlot> mKeeper;
        Sm3dlPicaDeferredPlanBuilder::DiscardResourceList mDiscardResources;
        std::vector<Sm3dlPicaDeferredPlanBuilder::PredecodeJob> mPredecodeJobs;
        uint32_t mResolved = 0U;
        uint64_t mBuilds = 0U;
        uint64_t mNanoseconds = 0U;
        // Count of slots this run built itself (the worker had not).
        uint32_t mBuiltHereCount = 0U;
    };

    // Fast path when the leading draws [0..prefixCount) of `frame` map 1:1 to
    // slots [0..prefixCount-1] of a single fully worker-built batch that owns
    // no other placeholders: swaps `frame.Draws` (and `StrictDrawIdentities`)
    // directly with `batch->Plans` in O(1), avoiding ~4 KiB/draw
    // MoveResolvedPayloadFrom copies on the render thread for both single-batch
    // frames and multi-batch frames (carrying only the lightweight tail
    // placeholders across the swap).
    static bool TryResolveLeadingBatch(Sm3dlPicaVisualFrame& frame,
                                       bool needIdentities,
                                       size_t& resolvedPrefixOut) {
        using Status = Sm3dlPicaDeferredPlanBatch::SlotStatus;
        resolvedPrefixOut = 0U;
        const size_t count = frame.Draws.size();
        if (count == 0U) {
            return false;
        }
        const auto& firstSlot = frame.Draws[0].Deferred;
        if (firstSlot == nullptr || firstSlot->Index != 0U) {
            return false;
        }
        Sm3dlPicaDeferredPlanBatch* const batch = firstSlot->Batch;
        if (!batch->WorkerCompleted.load(std::memory_order_acquire)) {
            return false;
        }
        size_t prefixCount = 1U;
        while (prefixCount < count) {
            const auto& slot = frame.Draws[prefixCount].Deferred;
            if (slot == nullptr || slot->Batch != batch || slot->Index != prefixCount) {
                break;
            }
            ++prefixCount;
        }
        // Only pay the tail-placeholder transfer on multi-batch frames when
        // the leading batch is large enough to beat moving it in place (and
        // never reallocate batch->Plans unless prefixCount covers at least
        // half the frame, which warms the recycled pool capacity once).
        if (prefixCount < count &&
            (prefixCount < 8U ||
             (batch->Plans.capacity() < count && prefixCount * 2U < count))) {
            return false;
        }
        // Keep the batch alive until every aliasing placeholder has been
        // cleared and swapped out. WorkerCompleted (acquire above) guarantees
        // WorkerLoop finished every slot and will never access this batch
        // again, so leading-batch resolution needs no mBuildMutex lock.
        std::shared_ptr<const Sm3dlPicaDeferredPlanSlot> keeper = firstSlot;
        bool canSwap =
            batch->Published.load(std::memory_order_acquire) &&
            batch->PlaceholderCount == prefixCount &&
            batch->Status.size() >= prefixCount && batch->Plans.size() >= prefixCount &&
            (!needIdentities ||
             (batch->ComputeStrictIdentities &&
              batch->StrictIdentities.size() >= prefixCount));
        if (canSwap) {
            for (size_t i = 0U; i < prefixCount; ++i) {
                if (batch->Status[i] != Status::Built) {
                    canSwap = false;
                    break;
                }
            }
        }
        if (canSwap) {
            if (prefixCount < count) {
                const size_t reuseEnd = std::min(batch->Plans.size(), count);
                for (size_t i = prefixCount; i < reuseEnd; ++i) {
                    batch->Plans[i] = std::move(frame.Draws[i]);
                }
                if (reuseEnd < count) {
                    batch->Plans.reserve(count);
                    for (size_t i = reuseEnd; i < count; ++i) {
                        batch->Plans.push_back(std::move(frame.Draws[i]));
                    }
                }
            }
            for (size_t i = 0U; i < prefixCount; ++i) {
                batch->Plans[i].HudViewportLinear = frame.Draws[i].HudViewportLinear;
                batch->Status[i] = Status::Taken;
                // Break the aliasing reference before swapping placeholders
                // into batch->Plans so batch never holds a self-reference.
                frame.Draws[i].Deferred.reset();
            }
            frame.Draws.swap(batch->Plans);
            if (needIdentities) {
                frame.StrictDrawIdentities.swap(batch->StrictIdentities);
            }
        }
        keeper.reset();
        if (!canSwap) {
            return false;
        }
        // Trim any excess tail slots left from an earlier larger batch outside
        // the build lock.
        if (frame.Draws.size() > count) {
            frame.Draws.resize(count);
        }
        if (needIdentities) {
            frame.StrictDrawIdentities.resize(count, 0U);
        }
        resolvedPrefixOut = prefixCount;
        return true;
    }

    // Lockless resolution for a slot whose batch has already published
    // `WorkerCompleted == true` (release-stored by WorkerLoop after every
    // Pending slot finished and Submissions were swapped out, after which the
    // worker never accesses batch slots/plans again). Returns false only if
    // the slot unexpectedly still requires locking.
    static bool TryResolveCompletedSlot(const Sm3dlPicaDeferredPlanSlot& slot,
                                        Sm3dlPicaVulkanDrawPlan& plan,
                                        std::string* error,
                                        uint64_t* strictIdentityOut,
                                        bool& okOut) {
        using Status = Sm3dlPicaDeferredPlanBatch::SlotStatus;
        auto& batch = *slot.Batch;
        if (!batch.WorkerCompleted.load(std::memory_order_acquire)) {
            return false;
        }
        const size_t index = slot.Index;
        if (index >= batch.Status.size() ||
            !batch.Published.load(std::memory_order_acquire)) {
            SetError(error, "native PICA deferred plan was never published");
            okOut = false;
            return true;
        }
        switch (batch.Status[index]) {
        case Status::Built:
            plan.MoveResolvedPayloadFrom(std::move(batch.Plans[index]));
            if (strictIdentityOut != nullptr) {
                *strictIdentityOut =
                    (batch.ComputeStrictIdentities &&
                     index < batch.StrictIdentities.size())
                        ? batch.StrictIdentities[index]
                        : ComputeSm3dlPicaVisualDrawIdentity(plan);
            }
            batch.Status[index] = Status::Taken;
            okOut = true;
            return true;
        case Status::Failed:
            SetError(error, "native PICA Vulkan plan failed: " +
                                batch.Errors[index]);
            okOut = false;
            return true;
        case Status::Pending:
            return false;
        default:
            SetError(error, "native PICA deferred plan resolved twice");
            okOut = false;
            return true;
        }
    }
};

bool ResolveSm3dlPicaDeferredDrawPlan(Sm3dlPicaVulkanDrawPlan& plan,
                                      std::string* error) {
    if (plan.Deferred == nullptr) {
        return true;
    }
    // Holds the batch alive past the assignment that drops plan.Deferred.
    const auto slot = std::move(plan.Deferred);
    bool completedOk = false;
    if (DeferredPlanResolver::TryResolveCompletedSlot(*slot, plan, error,
                                                      nullptr, completedOk)) {
        return completedOk;
    }
    DeferredPlanResolver::Run run;
    run.Begin(slot);
    return run.Resolve(*slot, plan, error);
}

namespace {
// Draws resolved under one acquisition of the build mutex, at most: bounds
// how long the plan worker waits for the render thread. When the render thread
// must build pending slots itself, chunk up to kLateResolveRunLength draws per
// acquisition instead of releasing after every single draw to avoid lock
// ping-pong with the worker during heavy spikes.
constexpr uint32_t kResolveRunLength = 32U;
constexpr uint32_t kLateResolveRunLength = 8U;
} // namespace

bool ResolveSm3dlPicaDeferredVisualFrame(Sm3dlPicaVisualFrame& frame,
                                         std::string* error) {
    bool anyDeferredDraw = false;
    bool anyBatchComputesIdentities = false;
    for (const auto& draw : frame.Draws) {
        if (draw.Deferred != nullptr) {
            anyDeferredDraw = true;
            if (draw.Deferred->Batch->ComputeStrictIdentities) {
                anyBatchComputesIdentities = true;
                break;
            }
        }
    }
    const bool needIdentities =
        frame.StrictDrawIdentities.size() != frame.Draws.size() &&
        (!anyDeferredDraw || anyBatchComputesIdentities);
    size_t startIndex = 0U;
    bool resolved = false;
    if (DeferredPlanResolver::TryResolveLeadingBatch(frame, needIdentities,
                                                     startIndex)) {
        if (startIndex == frame.Draws.size()) {
            CacheSm3dlPicaFrameCopyReferences(frame);
            return true;
        }
        resolved = true;
    }
    {
        // Consecutive placeholders of one batch share a lock acquisition
        // (instead of a lock, an unlock and a batch reference per draw).
        // Batches the worker has already completed resolve locklessly without
        // contending with the worker building the next batch.
        DeferredPlanResolver::Run run;
        for (size_t i = startIndex; i < frame.Draws.size(); ++i) {
            auto& draw = frame.Draws[i];
            if (draw.Deferred == nullptr) {
                if (resolved && needIdentities) {
                    frame.StrictDrawIdentities[i] =
                        ComputeSm3dlPicaVisualDrawIdentity(draw);
                }
                continue;
            }
            if (!resolved && needIdentities) {
                frame.StrictDrawIdentities.resize(frame.Draws.size());
                for (size_t prev = 0; prev < i; ++prev) {
                    frame.StrictDrawIdentities[prev] =
                        ComputeSm3dlPicaVisualDrawIdentity(frame.Draws[prev]);
                }
            }
            const auto slot = std::move(draw.Deferred);
            uint64_t* identityOut =
                needIdentities ? &frame.StrictDrawIdentities[i] : nullptr;
            bool completedOk = false;
            if (!run.Open() &&
                DeferredPlanResolver::TryResolveCompletedSlot(
                    *slot, draw, error, identityOut, completedOk)) {
                if (!completedOk) {
                    if (needIdentities) {
                        frame.StrictDrawIdentities.clear();
                    }
                    return false;
                }
                resolved = true;
                continue;
            }
            if (run.Open() &&
                (run.Batch() != slot->Batch ||
                 run.Resolved() >= kResolveRunLength ||
                 run.BuiltCount() >= kLateResolveRunLength)) {
                run.Close();
                if (DeferredPlanResolver::TryResolveCompletedSlot(
                        *slot, draw, error, identityOut, completedOk)) {
                    if (!completedOk) {
                        if (needIdentities) {
                            frame.StrictDrawIdentities.clear();
                        }
                        return false;
                    }
                    resolved = true;
                    continue;
                }
            }
            if (!run.Open()) {
                run.Begin(slot);
            }
            if (!run.Resolve(*slot, draw, error, identityOut)) {
                if (needIdentities) {
                    frame.StrictDrawIdentities.clear();
                }
                return false;
            }
            resolved = true;
        }
    }
    CacheSm3dlPicaFrameCopyReferences(frame);
    return true;
}

} // namespace Sm3dlNativeGame
