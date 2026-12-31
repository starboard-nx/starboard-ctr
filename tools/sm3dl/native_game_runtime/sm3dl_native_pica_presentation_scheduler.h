#pragma once

#include "sm3dl_native_bottom_screen_skip.h"
#include "sm3dl_native_dead_upper_skip.h"

#include "sm3dl_native_pica_visual_frame.h"
#include "sm3dl/renderer/pica_render_backend.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace Sm3dlNativeGame {

enum class Sm3dlPicaPresentationExecutionKind : uint8_t {
  CurrentFrame,
  InterpolatedFrame,
  RepeatedFrame,
  DependencyFlush,
  NativeFrame,
};

struct Sm3dlPicaDepthPrepassSegment {
  size_t InsertBeforeDrawIndex = 0U;
  uint32_t PrepassOffset = 0U;
  uint32_t PrepassCount = 0U;
  bool AfterStencil = false;
};

struct Sm3dlPicaDepthPrepassCensus {
  uint64_t Pictures = 0U;
  uint64_t Segments = 0U;
  uint64_t PostStencilSegments = 0U;
  uint64_t PostStencilPrepassDraws = 0U;
  uint64_t EligibleDraws = 0U;
  uint64_t EligibleVertices = 0U;
  uint64_t AfterStencilDraws = 0U;
  uint64_t AfterStencilVertices = 0U;
  uint64_t AlphaTestDraws = 0U;
  uint64_t AlphaTestVertices = 0U;
  uint64_t BlendDraws = 0U;
  uint64_t BlendVertices = 0U;
  uint64_t OtherTargetDraws = 0U;
  uint64_t OtherTargetVertices = 0U;
  uint64_t DiscardInShaderDraws = 0U;
  uint64_t DiscardInShaderVertices = 0U;
  uint64_t NoDepthWriteDraws = 0U;
  uint64_t NoDepthWriteVertices = 0U;
  uint64_t DepthFuncDraws = 0U;
  uint64_t DepthFuncVertices = 0U;
  uint64_t FarPlaneOrTinySkippedDraws = 0U;
  uint64_t FarPlaneOrTinySkippedVertices = 0U;

  void Add(const Sm3dlPicaDepthPrepassCensus &other) noexcept {
    Pictures += other.Pictures;
    Segments += other.Segments;
    PostStencilSegments += other.PostStencilSegments;
    PostStencilPrepassDraws += other.PostStencilPrepassDraws;
    EligibleDraws += other.EligibleDraws;
    EligibleVertices += other.EligibleVertices;
    AfterStencilDraws += other.AfterStencilDraws;
    AfterStencilVertices += other.AfterStencilVertices;
    AlphaTestDraws += other.AlphaTestDraws;
    AlphaTestVertices += other.AlphaTestVertices;
    BlendDraws += other.BlendDraws;
    BlendVertices += other.BlendVertices;
    OtherTargetDraws += other.OtherTargetDraws;
    OtherTargetVertices += other.OtherTargetVertices;
    DiscardInShaderDraws += other.DiscardInShaderDraws;
    DiscardInShaderVertices += other.DiscardInShaderVertices;
    NoDepthWriteDraws += other.NoDepthWriteDraws;
    NoDepthWriteVertices += other.NoDepthWriteVertices;
    DepthFuncDraws += other.DepthFuncDraws;
    DepthFuncVertices += other.DepthFuncVertices;
    FarPlaneOrTinySkippedDraws += other.FarPlaneOrTinySkippedDraws;
    FarPlaneOrTinySkippedVertices += other.FarPlaneOrTinySkippedVertices;
  }
};

struct Sm3dlPicaPresentationSchedulerStats {
  uint64_t ProducedGuestDraws = 0;
  uint64_t CapturedMemoryFills = 0;
  uint64_t CapturedDisplayTransfers = 0;
  uint64_t CompletedVisualFrames = 0;
  // Guest frames completed before the selected one within one host frame:
  // executed for the canonical target and kept as interpolation history,
  // never presented.
  uint64_t SupersededVisualFrames = 0;
  uint64_t SelectedDraws = 0;
  uint64_t ExecutedDraws = 0;
  // config/skip_bottom_screen: lower-screen draws left out of presentation.
  uint64_t SkippedBottomDraws = 0;
  uint64_t BottomSkipRefusedSamples = 0;
  // Transfers out of a lower target skipped earlier, left out.
  uint64_t BottomSkipMissingSources = 0;
  // Draws handed to the backend before their presentation sequence executed.
  uint64_t PreparedDraws = 0;
  uint64_t InterpolatedDraws = 0;
  uint64_t ExecutionLists = 0;
  uint64_t CurrentFrameLists = 0;
  uint64_t InterpolatedFrameLists = 0;
  uint64_t RepeatedFrameLists = 0;
  uint64_t DependencyFlushes = 0;
  uint64_t NativeFrameLists = 0;
  uint64_t MemoryFillsExecuted = 0;
  uint64_t DisplaySnapshotsExecuted = 0;
  uint64_t PresentedTransfers = 0;
  uint64_t ReusedSnapshots = 0;
  uint64_t DuplicateDrawAttempts = 0;
  uint64_t RedundantTopSnapshotCopiesAvoided = 0;
  uint64_t CompositionSequencesPublished = 0;
  uint64_t CompositionDrawReferencesPublished = 0;
  uint64_t CompositionPublicationFailures = 0;
  uint64_t Resets = 0;
  // config/depth_prepass: pictures that got a depth-only pass, segments, and draws.
  uint64_t DepthPrepassPictures = 0;
  uint64_t DepthPrepassSegments = 0;
  uint64_t DepthPrepassDraws = 0;
  Sm3dlPicaDepthPrepassCensus PrepassCensus{};
};

struct Sm3dlPicaPresentationSchedulerTimings {
  bool Enabled = false;
  double ExecuteSeconds = 0.0;
  double ValidationSeconds = 0.0;
  double CompositionPublicationSeconds = 0.0;
  double DrawPreparationSeconds = 0.0;
  double DrawSubmissionSeconds = 0.0;
  double DrawUniformPackingSeconds = 0.0;
  double DrawViewConstructionSeconds = 0.0;
  double DrawBackendSubmissionSeconds = 0.0;
  double MemoryFillSeconds = 0.0;
  double SnapshotTransferSeconds = 0.0;
  double PresentTransferSeconds = 0.0;
  double PresentExistingSeconds = 0.0;
};

struct Sm3dlPicaPresentationSchedulerState {
  Sm3dlPicaVisualFrameAccumulatorState Accumulator;
  std::map<std::pair<uint64_t, uint32_t>, uint64_t> SnapshotCompletions;
};

// Owns deferred PICA work between guest refreshes and host presentations.
// A draw plan is captured once. Native dependency execution and visual samples
// use distinct target namespaces; each executes a draw at most once per host
// presentation. Raw-copy completion belongs only to the native dependency.
class Sm3dlPicaPresentationScheduler final {
public:
  void Capture(Sm3dlPicaVulkanDrawPlan plan);
  // A plan appended in place for the caller to fill (deferred placeholders,
  // config/offload_plan): valid until the next Capture or FinishFrames.
  Sm3dlPicaVulkanDrawPlan &CaptureInPlace();
  void SetMoveFreeFinish(bool enabled) noexcept {
    mAccumulator.SetMoveFreeFinish(enabled);
  }
  void Capture(Sm3dlPicaMemoryFillSubmission fill);
  void Capture(Sm3dlPicaDisplayTransferSubmission transfer);

  std::optional<Sm3dlPicaVisualFrame>
  FinishFrame(const Sm3dlPicaDisplayTransferSubmission &topTransfer);
  // One visual frame per guest frame completed since the last call, oldest
  // first (see Sm3dlPicaVisualFrameAccumulator::FinishFrames).
  std::vector<Sm3dlPicaVisualFrame>
  FinishFrames(const Sm3dlPicaDisplayTransferSubmission &topTransfer,
               std::span<const uint32_t> displayOutputs,
               std::span<const Sm3dlPicaViewportState> continuationViewports = {});
  // GPU completion may precede scanout. Retain the native prefix in the complete
  // frame rather than consuming the only interpolation source.
  bool ViewDependencyWork(Sm3dlPicaVisualFrameViewSample& output);
  bool ViewUnexecutedRawCopyWork(uint64_t targetCompletionId,
                                 Sm3dlPicaVisualFrameViewSample& output);
  bool ViewUnexecutedDisplayTransferWork(uint64_t targetCompletionId,
                                         Sm3dlPicaVisualFrameViewSample& output);
  // Discharges pending raw-copy PPF obligations without rendering a separate
  // native-namespace dependency prefix (used when raw copies stay GPU-resident
  // in the presentation namespace and guest memory never observes readbacks).
  void CompleteDeferredDependencyWork();

  void BeginPresentation(uint64_t presentationSerial);
  // Clears the per-presentation executed-draw record for a single namespace
  // (used after flushing superseded frames into the presentation namespace so
  // subsequent current-frame draws in the same host presentation still run).
  void ClearExecutedDraws(uint64_t renderTargetNamespace) {
    mExecutedDrawsThisPresentation.erase(renderTargetNamespace);
  }

  bool Execute(Sm3dl::Renderer::PicaRenderBackend &backend,
               const Sm3dlPicaVisualFrameViewSample &sample,
               uint64_t renderTargetNamespace,
               Sm3dlPicaPresentationExecutionKind kind, bool present,
               std::string *error = nullptr);

  bool PresentExisting(Sm3dl::Renderer::PicaRenderBackend &backend,
                       const Sm3dlPicaDisplayTransferSubmission &transfer,
                       uint64_t renderTargetNamespace,
                       std::string *error = nullptr,
                       Sm3dl::Renderer::PicaPresentationMode mode =
                           Sm3dl::Renderer::PicaPresentationMode::Replace);

  // Present from a preserved PICA display surface after a savestate/resize
  // reset before the restored guest records new snapshot completions.
  bool PresentPreservedExisting(
      Sm3dl::Renderer::PicaRenderBackend &backend,
      const Sm3dlPicaDisplayTransferSubmission &transfer,
      uint64_t renderTargetNamespace, std::string *error = nullptr,
      Sm3dl::Renderer::PicaPresentationMode mode =
          Sm3dl::Renderer::PicaPresentationMode::Replace);

  bool HasSnapshot(const Sm3dlPicaDisplayTransferSubmission &transfer,
                   uint64_t renderTargetNamespace) const;
  // Returns true when any raw TextureCopy in `transfers` has not been captured
  // in `renderTargetNamespace`. When multiple raw copies write the same
  // OutputPhysicalAddress within one frame (e.g. C1 < C2), only the final copy
  // per unique output address is checked because mSnapshotCompletions stores
  // the last completion for each address.
  [[nodiscard]] bool HasUncapturedRawCopy(
      std::span<const Sm3dlPicaDisplayTransferSubmission> transfers,
      uint64_t renderTargetNamespace) const;
  // Completion id of the last snapshot executed into this transfer's output,
  // whichever transfer it was (the lower-screen picture-in-picture shows the
  // one the delayed visual sample executed).
  std::optional<uint64_t>
  LatestSnapshotCompletion(const Sm3dlPicaDisplayTransferSubmission &transfer,
                           uint64_t renderTargetNamespace) const;
  // Most recently executed non-primary display transfer in
  // `renderTargetNamespace` (excluding raw texture copies and the primary top
  // transfer), preventing multi-buffered lower displays from stepping backwards
  // to an older swapchain slot.
  std::optional<Sm3dlPicaDisplayTransferSubmission>
  LatestNonPrimaryTransfer(uint64_t renderTargetNamespace) const;
  // The actual top transfer presented by the most recent Execute(..., present=true)
  // call (may be a promoted deferred primary ring transfer on Interpolated/Repeated
  // samples so PresentExisting and live-preview reuse the valid presented snapshot).
  [[nodiscard]] const std::optional<Sm3dlPicaDisplayTransferSubmission> &
  LastPresentedTopTransfer() const noexcept {
    return mLastPresentedTopTransfer;
  }

  void SetTimingEnabled(bool enabled) noexcept;
  // config/skip_bottom_screen (TopScreen profile): presentation samples
  // leave out what only draws the 3DS's lower screen
  // (sm3dl_native_bottom_screen_skip.h). Native-memory work is untouched.
  void SetSkipBottomScreen(bool enabled) noexcept {
    mSkipBottomScreen.store(enabled, std::memory_order_relaxed);
  }
  [[nodiscard]] bool SkipBottomScreen() const noexcept {
    return mSkipBottomScreen.load(std::memory_order_relaxed);
  }
  // Whether non-primary display transfers (e.g. an off-screen lower display
  // whose output is not presented via a modal or corner overlay this frame)
  // need their display snapshot updated during presentation execution.
  void SetBottomDisplayTransferNeeded(bool needed) noexcept {
    mBottomDisplayTransferNeeded = needed;
  }
  [[nodiscard]] bool BottomDisplayTransferNeeded() const noexcept {
    return mBottomDisplayTransferNeeded;
  }
  // The lower display's picture is held: while it is needed, its transfers
  // are left out and the snapshot each output already has stays the one
  // presented (an output with no snapshot yet still gets its first).
  void SetBottomDisplayHeld(bool held) noexcept { mBottomDisplayHeld = held; }
  [[nodiscard]] bool BottomDisplayHeld() const noexcept { return mBottomDisplayHeld; }
  // Thread-safe check for whether the render thread has executed a fresh
  // non-primary display transfer into `outputPhysicalAddress` since the last
  // non-primary snapshot purge (prevents modal chrome from flashing an empty
  // frame before the first File Select / menu lower blit lands).
  [[nodiscard]] bool HasFreshNonPrimaryOutput(uint32_t outputPhysicalAddress) const noexcept {
    if (outputPhysicalAddress == 0U) {
      return false;
    }
    for (const auto &slot : mFreshNonPrimaryOutputs) {
      if (slot.load(std::memory_order_acquire) == outputPhysicalAddress) {
        return true;
      }
    }
    return false;
  }
  [[nodiscard]] uint32_t FreshNonPrimaryTransferCount() const noexcept {
    return mFreshNonPrimaryTransferCount.load(std::memory_order_acquire);
  }
  // Cumulative, readable from any thread (perf.txt bottom_skip:): samples by
  // BottomSkipReason, lower draws skipped, transfers left out for a
  // missing source.
  struct BottomSkipCounters {
    std::array<uint64_t, static_cast<size_t>(BottomSkipReason::Count)>
        Samples{};
    uint64_t SkippedDraws = 0U;
    uint64_t MissingSources = 0U;
  };
  [[nodiscard]] BottomSkipCounters TakeBottomSkipCounters() const noexcept {
    BottomSkipCounters out;
    for (size_t index = 0; index < out.Samples.size(); ++index)
      out.Samples[index] =
          mBottomSkipSamples[index].load(std::memory_order_relaxed);
    out.SkippedDraws = mBottomSkipDrawCount.load(std::memory_order_relaxed);
    out.MissingSources = mBottomSkipMissing.load(std::memory_order_relaxed);
    return out;
  }
  void Reset();
  Sm3dlPicaPresentationSchedulerState CaptureState() const;
  bool RestoreState(Sm3dlPicaPresentationSchedulerState state);
  size_t PendingDrawCount() const;
  // Live plans not yet published as a frame: their copy references still pin
  // the GPU copy versions they sampled.
  [[nodiscard]] std::span<const Sm3dlPicaVulkanDrawPlan> PendingDraws()
      const noexcept {
    return mAccumulator.PendingDraws();
  }
  [[nodiscard]] std::span<const Sm3dlPicaDisplayTransferSubmission>
  PendingDisplayTransfers() const noexcept {
    return mAccumulator.PendingDisplayTransfers();
  }
  // Deferred plan placeholders among the pending draws, up to a submission,
  // are replaced by their built plans in place (views stay valid).
  bool ResolveDeferredDraws(
      uint64_t throughSubmissionId,
      const std::function<bool(Sm3dlPicaVulkanDrawPlan &)> &resolve) {
    return mAccumulator.ResolveDeferredDraws(throughSubmissionId, resolve);
  }
  // True while an ordered raw TextureCopy still owes the guest a PPF
  // completion and therefore needs a dependency flush.
  bool HasPendingRawCopyCompletion() const;
  const Sm3dlPicaPresentationSchedulerStats &Stats() const noexcept;
  const Sm3dlPicaPresentationSchedulerTimings &Timings() const noexcept;

private:
  void CountBottomSkip(BottomSkipReason reason) noexcept {
    mBottomSkipSamples[static_cast<size_t>(reason)].fetch_add(
        1U, std::memory_order_relaxed);
  }
  void PlanBottomSkip(const Sm3dlPicaVisualFrameViewSample &sample,
                      uint64_t renderTargetNamespace, bool presentation,
                      bool skipBottomScreen);
  void PlanDeadUpperSkip(const Sm3dlPicaVisualFrameViewSample &sample,
                         bool presentation);

  using SnapshotTarget = std::pair<uint64_t, uint32_t>;

  static SnapshotTarget
  MakeSnapshotTarget(const Sm3dlPicaDisplayTransferSubmission &transfer,
                     uint64_t renderTargetNamespace);

  Sm3dlPicaVisualFrameAccumulator mAccumulator;
  Sm3dlPicaPresentationSchedulerStats mStats;
  Sm3dlPicaPresentationSchedulerTimings mTimings;
  std::optional<uint64_t> mPresentationSerial;
  uint64_t mNextCompositionSequenceId = 1U;
  std::map<uint64_t, std::vector<uint64_t>>
      mExecutedDrawsThisPresentation;
  std::vector<Sm3dl::Renderer::PicaCompositionDrawReference>
      mCompositionDrawScratch;
  std::map<SnapshotTarget, uint64_t> mSnapshotCompletions;
  std::vector<SnapshotTarget> mUpperSnapshotTargets;
  std::vector<SnapshotTarget> mLiveOnlyUpperSnapshotTargets;
  std::map<uint64_t, Sm3dlPicaDisplayTransferSubmission>
      mLatestNonPrimaryTransfers;
  std::optional<Sm3dlPicaDisplayTransferSubmission> mLastPresentedTopTransfer;
  std::atomic<bool> mSkipBottomScreen{false};
  bool mBottomDisplayTransferNeeded = true;
  bool mBottomDisplayHeld = false;
  bool mNonPrimarySnapshotsInvalidated = false;
  std::array<std::atomic<uint32_t>, 8U> mFreshNonPrimaryOutputs{};
  size_t mFreshNonPrimaryNextSlot = 0U;
  std::atomic<uint32_t> mFreshNonPrimaryTransferCount{0U};
  std::vector<BottomSkipDraw> mBottomSkipDraws;
  std::vector<BottomSkipFill> mBottomSkipFills;
  std::vector<BottomSkipTransfer> mBottomSkipTransfers;
  std::vector<BottomSkipRange> mBottomSkipScratch;
  BottomSkipPlan mBottomSkip;
  BottomSkipTracker mBottomSkipTracker;
  std::vector<DeadUpperDraw> mDeadUpperDraws;
  std::vector<DeadUpperFill> mDeadUpperFills;
  std::vector<DeadUpperTransfer> mDeadUpperTransfers;
  DeadUpperSkipPlan mDeadUpperSkip;
  static constexpr size_t kDeadUpperSkippedRingSize = 256U;
  std::array<uint64_t, kDeadUpperSkippedRingSize> mDeadUpperSkippedCompletions{};
  size_t mDeadUpperSkippedCount = 0U;
  size_t mDeadUpperSkippedNext = 0U;
  void RecordDeadUpperSkippedCompletion(uint64_t cid) noexcept {
    if (cid == 0U) return;
    for (size_t i = 0U; i < mDeadUpperSkippedCount; ++i) {
      if (mDeadUpperSkippedCompletions[i] == cid) return;
    }
    mDeadUpperSkippedCompletions[mDeadUpperSkippedNext] = cid;
    mDeadUpperSkippedNext = (mDeadUpperSkippedNext + 1U) % kDeadUpperSkippedRingSize;
    if (mDeadUpperSkippedCount < kDeadUpperSkippedRingSize) {
      ++mDeadUpperSkippedCount;
    }
  }
  [[nodiscard]] bool WasDeadUpperSkippedCompletion(uint64_t cid) const noexcept {
    if (cid == 0U) return false;
    for (size_t i = 0U; i < mDeadUpperSkippedCount; ++i) {
      if (mDeadUpperSkippedCompletions[i] == cid) return true;
    }
    return false;
  }
  BottomSkipMenuGate mBottomSkipMenuGate;
  std::array<std::atomic<uint64_t>, static_cast<size_t>(BottomSkipReason::Count)>
      mBottomSkipSamples{};
  std::atomic<uint64_t> mBottomSkipDrawCount{0U};
  // Fragment texts without discard or a depth write, by fragment state key
  // (config/depth_prepass).
  struct DepthPrepassPlainL1Entry {
    uint64_t Key = 0U;
    bool Valid = false;
    bool Plain = false;
  };
  static constexpr size_t kDepthPrepassPlainL1Slots = 16U;
  std::array<DepthPrepassPlainL1Entry, kDepthPrepassPlainL1Slots>
      mDepthPrepassPlainFragmentL1{};
  std::unordered_map<uint64_t, bool> mDepthPrepassPlainFragment;
  std::vector<uint32_t> mDepthPrepassDraws;
  std::vector<Sm3dlPicaDepthPrepassSegment> mDepthPrepassSegments;
  std::atomic<uint64_t> mBottomSkipMissing{0U};
};

// config/depth_prepass = auto (the default on the Switch): the depth-only
// pass is chosen per scene by the GPU time the console measures for pictures
// with and without it (sm3dl_native_gpu_variant_tuner.h). Render thread.
[[nodiscard]] bool Sm3dlPicaLastPictureUsedDepthPrepass() noexcept;
[[nodiscard]] bool Sm3dlPicaLastPictureDepthPrepassTrialOrCheck() noexcept;
[[nodiscard]] bool Sm3dlPicaLastPictureHad3dDraws() noexcept;
[[nodiscard]] bool Sm3dlPicaDepthPrepassDecisionActive() noexcept;
void ObserveSm3dlPicaDepthPrepassGpuTime(bool usedPrepass, double gpuMs);
void SetSm3dlPicaDepthPrepassSamplingSuppressed(bool suppressed) noexcept;
void NotifySm3dlPicaDepthPrepassSceneChange() noexcept;
void SetSm3dlPicaDepthPrepassDockedMode(bool docked) noexcept;
[[nodiscard]] std::string Sm3dlPicaDepthPrepassAutoReport();
[[nodiscard]] Sm3dlPicaDepthPrepassCensus TakeSm3dlPicaDepthPrepassCensus() noexcept;
[[nodiscard]] std::string Sm3dlPicaDepthPrepassCensusReport();
// The settings menu's row "Depth-only pass first": 0 auto, 1 off, 2 on.
[[nodiscard]] int Sm3dlPicaConfiguredDepthPrepassMenuValue();
void SetSm3dlPicaDepthPrepassMenuValue(int value);
size_t PlanSm3dlPicaDepthPrepassForTesting(
    const Sm3dlPicaVisualFrameViewSample &sample,
    std::vector<uint32_t> &prepassOut);
void PlanSm3dlPicaDepthPrepassSegmentsForTesting(
    const Sm3dlPicaVisualFrameViewSample &sample,
    std::vector<Sm3dlPicaDepthPrepassSegment> &segmentsOut,
    std::vector<uint32_t> &prepassOut,
    Sm3dlPicaDepthPrepassCensus *censusOut = nullptr);

} // namespace Sm3dlNativeGame
