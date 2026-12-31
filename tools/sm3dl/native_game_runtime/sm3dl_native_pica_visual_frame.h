#pragma once

#include "sm3dl_native_pica_vulkan_plan.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace Sm3dlNativeGame {

// The draw plans of a visual frame. A plan is ~16 KiB, so a frame's vector is
// several MiB; one was allocated (and a different-sized one freed, frames
// later, on the render thread) for every guest frame, and those large blocks
// of varying size fragmented the console's heap (newlib malloc, shared with
// the GL driver). The storage of a dropped vector now goes back to a small
// process-wide pool, cleared, and the accumulator takes its next frame's
// vector from there: in steady state no frame allocates its plan array.
class Sm3dlPicaPlanVector : public std::vector<Sm3dlPicaVulkanDrawPlan> {
  public:
    using Base = std::vector<Sm3dlPicaVulkanDrawPlan>;
    using Base::Base;

    Sm3dlPicaPlanVector() = default;
    Sm3dlPicaPlanVector(const Sm3dlPicaPlanVector&) = default;
    Sm3dlPicaPlanVector(Sm3dlPicaPlanVector&&) noexcept = default;
    Sm3dlPicaPlanVector(Base&& other) noexcept : Base(std::move(other)) {}
    Sm3dlPicaPlanVector& operator=(const Sm3dlPicaPlanVector& other) {
        Base::operator=(other);
        return *this;
    }
    Sm3dlPicaPlanVector& operator=(Sm3dlPicaPlanVector&& other) noexcept {
        if (this != &other) {
            Recycle();
            Base::operator=(std::move(static_cast<Base&>(other)));
        }
        return *this;
    }
    Sm3dlPicaPlanVector& operator=(Base&& other) noexcept {
        Recycle();
        Base::operator=(std::move(other));
        return *this;
    }
    Sm3dlPicaPlanVector& operator=(const Base& other) {
        Base::operator=(other);
        return *this;
    }
    Sm3dlPicaPlanVector& operator=(
        std::initializer_list<Sm3dlPicaVulkanDrawPlan> plans) {
        Base::operator=(plans);
        return *this;
    }
    ~Sm3dlPicaPlanVector() { Recycle(); }

    // An empty vector with room for at least `minimum` plans, from the pool
    // when it has one.
    [[nodiscard]] static Sm3dlPicaPlanVector Take(size_t minimum);

    struct PoolStats {
        uint64_t Taken = 0;     // Take() calls served from the pool
        uint64_t Missed = 0;    // Take() calls that had to allocate
        uint64_t Returned = 0;  // storages kept by the pool
        uint64_t Spares = 0;    // storages in the pool now
    };
    [[nodiscard]] static PoolStats Stats() noexcept;

  private:
    // Destroys the plans and hands the empty storage to the pool.
    void Recycle() noexcept;
};

struct Sm3dlPicaVisualFrame {
    uint64_t Sequence = 0;
    // Process-unique non-zero frame identity (0 = unset/synthetic) used by
    // SampleVisualFrameViewWithMatching to verify recycled draw slots hold
    // verbatim vertex-uniform pages from this frame without relying on raw
    // pointer equality.
    uint64_t Serial = 0;
    Sm3dlPicaDisplayTransferSubmission TopTransfer;
    Sm3dlPicaPlanVector Draws;
    std::vector<uint64_t> StrictDrawIdentities;
    std::vector<Sm3dlPicaMemoryFillSubmission> MemoryFills;
    std::vector<Sm3dlPicaDisplayTransferSubmission> DisplayTransfers;
    // The leading work a raw-copy dependency flush already executed for the
    // canonical target when this frame was closed: draws and fills up to this
    // submission, and this many leading display transfers. The copy itself may
    // belong to a later frame. Only the canonical continuation of a newly
    // closed frame reads it, so a restored replay frame does not carry it.
    std::optional<uint64_t> DependencyExecutedThroughDraw;
    size_t DependencyExecutedTransfers = 0;
    // Render target namespace where DependencyExecutedThroughDraw executed
    // on the GPU (0 = unknown/unset).
    uint64_t DependencyExecutedNamespace = 0U;
    // Cached copy references collected once when the frame is finalized or
    // resolved, so PinGpuCopyResources skips scanning hundreds of ~16 KiB
    // draw plans per frame when draws have zero copy references.
    bool CopyReferencesCached = false;
    bool HasDrawCopyReferences = false;
    std::vector<Fast::Renderer3ds::PicaTextureCopyReference> CachedCopyReferences;

    [[nodiscard]] bool HasAnyDrawCopyReferences() const noexcept {
        return !CopyReferencesCached || HasDrawCopyReferences;
    }

    [[nodiscard]] bool HasDependencyPrefixInNamespace(
        uint64_t renderTargetNamespace) const noexcept {
        return DependencyExecutedThroughDraw.has_value() &&
               renderTargetNamespace != 0U &&
               DependencyExecutedNamespace == renderTargetNamespace;
    }
};

struct Sm3dlPicaVisualFrameSample {
    Sm3dlPicaDisplayTransferSubmission TopTransfer;
    std::vector<Sm3dlPicaVulkanDrawPlan> Draws;
    std::vector<Sm3dlPicaMemoryFillSubmission> MemoryFills;
    std::vector<Sm3dlPicaDisplayTransferSubmission> DisplayTransfers;
    size_t MatchedDraws = 0;
    size_t StrictUniqueMatchedDraws = 0;
    size_t StrictOrdinalMatchedDraws = 0;
    size_t StructuralOrdinalMatchedDraws = 0;
    size_t PipelineOrdinalMatchedDraws = 0;
    size_t InterpolatedDraws = 0;
    size_t InterpolatedPerInstanceVertexDraws = 0;
    size_t InterpolatedPerVertexDraws = 0;
    // True unless proven false from resolved frames with zero draw copy refs.
    bool HasDrawCopyReferences = true;
};

struct Sm3dlPicaVisualDrawView {
    const Sm3dlPicaVulkanDrawPlan* BasePlan = nullptr;
    std::optional<Sm3dlPicaVertexUniformState> VertexUniforms;
    std::optional<Sm3dlPicaFragmentUniformState> FragmentUniforms;
    std::optional<Sm3dlPicaViewportState> Viewport;
    std::optional<Sm3dlPicaScissorState> Scissor;
    std::optional<std::array<float, 4>> BlendConstantColor;
    std::optional<Fast::Renderer3ds::PicaNativeLightBinding> LightBinding;
    std::vector<Sm3dlPicaVulkanVertexBinding> VertexBindings;
    // Bit p (0..23) clear guarantees VertexUniforms->Floats[p*4..p*4+3] are +0.0f
    // when VertexUniforms is engaged, letting frame reuse skip all-zero pages.
    uint32_t VertexUniformNonZeroPageMask = 0x00FFFFFFU;
    // Process-unique frame serial, draw index, and bitmask of pages 0..21
    // (0x003FFFFFU) currently stored in VertexUniforms->Floats verbatim from
    // that draw's VertexShader.Uniforms.Floats (0 = none/invalid).
    uint64_t VerbatimSerial = 0U;
    uint32_t VerbatimIndex = 0U;
    uint32_t VerbatimPages = 0U;
    bool HasVertexBindingOverrides = false;

    Sm3dlPicaVulkanDrawOverrides Overrides() const;
};

struct Sm3dlPicaVisualFrameViewSample {
    Sm3dlPicaDisplayTransferSubmission TopTransfer;
    std::vector<Sm3dlPicaVisualDrawView> Draws;
    std::span<const Sm3dlPicaMemoryFillSubmission> MemoryFills;
    std::span<const Sm3dlPicaDisplayTransferSubmission> DisplayTransfers;
    size_t MatchedDraws = 0;
    size_t StrictUniqueMatchedDraws = 0;
    size_t StrictOrdinalMatchedDraws = 0;
    size_t StructuralOrdinalMatchedDraws = 0;
    size_t PipelineOrdinalMatchedDraws = 0;
    size_t InterpolatedDraws = 0;
    size_t InterpolatedPerInstanceVertexDraws = 0;
    size_t InterpolatedPerVertexDraws = 0;
    // True unless proven false from resolved frames with zero draw copy refs.
    bool HasDrawCopyReferences = true;
};

struct Sm3dlPicaVisualFrameAccumulatorState {
    uint64_t NextSequence = 1;
    std::vector<Sm3dlPicaVulkanDrawPlan> PendingDraws;
    std::vector<Sm3dlPicaMemoryFillSubmission> PendingMemoryFills;
    std::vector<Sm3dlPicaDisplayTransferSubmission> PendingDisplayTransfers;
    uint64_t DependencyExecutedThroughCompletionId = 0;
};

struct Sm3dlPicaVisualContinuityTrackerState {
    std::vector<double> AcceptedDeltas;
};

struct Sm3dlPicaVisualTransitionStats {
    size_t PreviousDraws = 0;
    size_t CurrentDraws = 0;
    size_t MatchedDraws = 0;
    size_t StrictUniqueMatchedDraws = 0;
    size_t StrictOrdinalMatchedDraws = 0;
    size_t StructuralOrdinalMatchedDraws = 0;
    size_t PipelineOrdinalMatchedDraws = 0;
    size_t ChangedContinuousDraws = 0;
    size_t ChangedPerInstanceVertexDraws = 0;
    size_t ChangedPerVertexDraws = 0;
    size_t AmbiguousPreviousDraws = 0;
    size_t AmbiguousCurrentDraws = 0;
    size_t UnmatchedPreviousDraws = 0;
    size_t UnmatchedCurrentDraws = 0;
    size_t TopTargetMatchedDraws = 0;
    double MatchedDrawCoverage = 0.0;
    // Matched coverage over opaque 3D world draws only (-1.0 when fewer than 4
    // opaque 3D world draws exist or not populated), so transient particle
    // explosions in small rooms do not falsely trip scene-cut continuity.
    double OpaqueMatchedDrawCoverage = -1.0;
    double MedianNormalizedContinuousDelta = 0.0;
    double P90NormalizedContinuousDelta = 0.0;
    size_t CameraMatchedDraws = 0;
    size_t CameraDiscontinuousDraws = 0;
};

struct Sm3dlPicaVisualInterpolationTiming {
    uint64_t MatchingNanoseconds = 0;
    uint64_t AnalysisNanoseconds = 0;
    uint64_t SamplingNanoseconds = 0;
};

uint64_t
ComputeSm3dlPicaVisualDrawIdentity(const Sm3dlPicaVulkanDrawPlan& plan);

// Same identity when the guest-side header/state fields live in the
// submission snapshot and only the resolved payload lives in `resolvedPayload`
// (precomputed on the plan worker in BuildSlotLocked).
uint64_t ComputeSm3dlPicaVisualDrawIdentityFromSplit(
    Sm3dlPicaCompositionDomain compositionDomain,
    const Sm3dlPicaCompositionAttribution& composition,
    const Sm3dlPicaDecodedDrawState& state,
    const Sm3dlPicaVulkanDrawPlan& resolvedPayload);

// Frame interpolation: vertex float uniforms 0x59 and 0x5C are matrix rows
// (projection c86-c89, view c90-c92: Super Mario 3D Land's model shaders),
// not the material selectors they are in SM3DL. Set once at start-up.
void SetSm3dlPicaVisualNw4cViewMatrixUniforms(bool enabled) noexcept;
// In-between rule for weak pairs (config/interp_weak_pairs, 0 to 2): the
// configured value, and the value chosen in the settings menu (-1: the
// configured one).
int Sm3dlPicaVisualConfiguredWeakPairPolicy();
// config/fps60_lead (with the comparison cycle and the settings menu): the
// step picture is the newer step, the in-between picture half a step beyond.
bool Sm3dlPicaVisualLeadEnabled();
// 0: off; 1: half lead (config/fps60_lead containing h: the step slot shows
// the picture half way to the newer step, the in-between slot the newer
// step); 2: lead (as Sm3dlPicaVisualLeadEnabled).
int Sm3dlPicaVisualLeadMode();
void SetSm3dlPicaVisualWeakPairPolicy(int policy) noexcept;
// config/interp_rigid (desktop SM3DL_INTERP_RIGID, on by default; 0 turns it
// off): interpolate 3-row rigid+scale uniform matrix groups (skinned bone palettes
// and model matrices) by linear scale, shortest-arc quaternion slerp, and
// linear translation instead of row-by-row blending.
bool Sm3dlPicaVisualRigidMatrixBlendEnabled();
// Override for host tests (-1 = configured value, 0 = off, 1 = on).
void SetSm3dlPicaVisualRigidMatrixBlendOverride(int mode) noexcept;
void SetSm3dlPicaVisualCarryCameraRowsOverride(int mode) noexcept;
// Process-unique monotonic non-zero serial for Sm3dlPicaVisualFrame::Serial.
[[nodiscard]] uint64_t NextSm3dlPicaVisualFrameSerial() noexcept;
// Verification toggle (also enabled by SM3DL_VERIFY_VERBATIM_SKIP=1 on host):
// memcmp every vertex-uniform page skipped by VerbatimPages against the source
// draw and abort on any single-bit mismatch.
void SetSm3dlPicaVisualVerifyVerbatimSkip(bool enabled) noexcept;
[[nodiscard]] bool Sm3dlPicaVisualVerifyVerbatimSkip() noexcept;
void SetSm3dlPicaVisualCarryRowsProjectionOverride(int mode) noexcept;  // tests: 0 off, 1 on, -1 config
void SetSm3dlPicaVisualCarryParticlesOverride(int mode) noexcept;
// B48 carry of unpaired draws (config/interp_carry_rows, config/interp_carry_particles; on by default, "0" turns each
// off): the effective state, overrides included, for the perf log.
bool Sm3dlPicaVisualCarryCameraRowsEnabled();
bool Sm3dlPicaVisualCarryParticlesEnabled();
bool Sm3dlPicaVisualCarryRowsProjectionEnabled();

bool AreSm3dlPicaVisualDrawsCompatible(const Sm3dlPicaVulkanDrawPlan& previous,
                                       const Sm3dlPicaVulkanDrawPlan& current);

bool InterpolateSm3dlPicaVisualDraw(const Sm3dlPicaVulkanDrawPlan& previous,
                                    const Sm3dlPicaVulkanDrawPlan& current,
                                    float alpha,
                                    Sm3dlPicaVulkanDrawPlan& output);

Sm3dlPicaVisualTransitionStats
AnalyzeSm3dlPicaVisualTransition(const Sm3dlPicaVisualFrame& previous,
                                 const Sm3dlPicaVisualFrame& current);

// Measures the world-space motion cost and translation distance between a draw
// pair (previousDrawIndex -> currentDrawIndex) using MeasurePairMove.
// Returns false when no valid place measurement exists. For tests and diagnostics.
bool MeasureSm3dlPicaVisualPairMoveForTest(
    const Sm3dlPicaVisualFrame& previous,
    const Sm3dlPicaVisualFrame& current,
    size_t previousDrawIndex,
    size_t currentDrawIndex,
    float* outCost,
    float* outTranslationDistance = nullptr);

bool SampleSm3dlPicaVisualFrame(const Sm3dlPicaVisualFrame& previous,
                                const Sm3dlPicaVisualFrame& current,
                                float alpha,
                                Sm3dlPicaVisualFrameSample& output);

bool AnalyzeAndSampleSm3dlPicaVisualFrame(const Sm3dlPicaVisualFrame& previous, const Sm3dlPicaVisualFrame& current,
                                          float alpha, Sm3dlPicaVisualTransitionStats& stats,
                                          Sm3dlPicaVisualFrameSample& output);

bool AnalyzeAndSampleSm3dlPicaVisualFrameView(const Sm3dlPicaVisualFrame& previous, const Sm3dlPicaVisualFrame& current,
                                              float alpha, Sm3dlPicaVisualTransitionStats& stats,
                                              Sm3dlPicaVisualFrameViewSample& output,
                                              Sm3dlPicaVisualInterpolationTiming* timing = nullptr);

bool ViewSm3dlPicaVisualFrame(
    const Sm3dlPicaVisualFrame& frame,
    Sm3dlPicaVisualFrameViewSample& output,
    bool skipCompletedDependencies = false);

// True if any draw in `frame` carries an active, hideable gameplay HUD
// viewport tag (i.e. draws that `ViewSm3dlPicaVisualFrameForHudPreview` omits
// when `hideHud` is true).
[[nodiscard]] bool Sm3dlPicaVisualFrameHasHideableHud(
    const Sm3dlPicaVisualFrame& frame) noexcept;

// Builds a 1-frame live-preview view sample from `frame`, evaluating every
// draw's Sm3dlPicaHudViewportLinear override at `hudScale` and omitting
// Hideable gameplay HUD draws when `hideHud` is true. Any draw whose Scissor
// is temporarily rescaled has its original scissor saved into `savedScissors`
// so the caller can restore `frame` after Execute().
bool ViewSm3dlPicaVisualFrameForHudPreview(
    Sm3dlPicaVisualFrame& frame,
    float hudScale,
    bool hideHud,
    Sm3dlPicaVisualFrameViewSample& output,
    std::vector<std::pair<Sm3dlPicaVulkanDrawPlan*, Sm3dlPicaScissorState>>& savedScissors);

// Producers a plan can still re-execute. A retained plan (accumulator pending
// work, previous or latest replay frame) keeps referencing the copy versions it
// sampled, so the backend must keep those versions alive behind a weak
// completion token until the plan is dropped. Destroying a version a retained
// plan still references would make its replay fall back to CPU bytes.
void CollectSm3dlPicaPlanCopyReferences(
    const Sm3dlPicaVulkanDrawPlan& plan,
    std::vector<Fast::Renderer3ds::PicaTextureCopyReference>& out);

void CollectSm3dlPicaFrameCopyReferences(
    const Sm3dlPicaVisualFrame& frame,
    std::vector<Fast::Renderer3ds::PicaTextureCopyReference>& out);

void CacheSm3dlPicaFrameCopyReferences(Sm3dlPicaVisualFrame& frame);

// Draws that exist in only one of the two guest frames of a transition: the
// game culled them, swapped a level of detail or spawned/removed them. While
// the camera turns fast, every step adds and removes many of them at the
// screen edges.
struct Sm3dlPicaVisualTransitionOptions {
    // alpha 0 (the step frame of the delayed fps60 presentation) shows the
    // previous guest frame itself: its draws, uniforms and textures. The
    // old sample at 0 drew the current frame's draw set with the previous
    // uniforms: draws the game removed in the current step vanished one step
    // early (holes at the screen edge) and the ones it added were drawn with
    // the current step's camera, a whole step away from the rest.
    bool ExactStep = false;
    // Strictly between the endpoints, draws without a partner follow the
    // camera motion measured on the matched static world draws: a draw only
    // in the current frame starts where the previous camera saw it, a draw
    // only in the previous frame is kept (after its previous neighbour) and
    // moves toward the current camera. Without a camera measure both keep
    // the old behaviour (current-only drawn as is, previous-only absent).
    bool CarryUnmatched = false;
};

struct Sm3dlPicaVisualUnmatchedStats {
    size_t UnmatchedPrevious = 0;
    size_t UnmatchedCurrent = 0;
    size_t CarriedCurrent = 0;    // current-only draws moved by the camera
    size_t InsertedPrevious = 0;  // previous-only draws kept in the sample
    size_t WithoutCamera = 0;     // unmatched world draws left as before
    size_t RowsProjectionRejected = 0;  // camera-rows draws without the scene camera's projection (HUD pieces)
    size_t SkippedSkinned = 0;      // unmatched skeletal draws skipped by carry
    size_t SkippedBlink = 0;        // unmatched draws suppressed by blink history / skeletal attachment proximity
    size_t SkippedStencilTest = 0;  // unmatched stencil-test (or previous stencil) draws skipped
    size_t SkippedNoLayout = 0;     // unmatched world draws with no camera/particle carry layout
    size_t SkippedNonWorld = 0;     // unmatched non-world / flat-ortho / off-top-target draws
    bool CameraMeasured = false;
};

// Draw matching and transition analysis are immutable for a pair of source
// frames. Prepare once, then sample at 1/2 for 2x or at 1/3 and 2/3 for 3x
// without repeating the matching work on every host presentation.
class Sm3dlPicaPreparedVisualTransition final {
  public:
    Sm3dlPicaPreparedVisualTransition();
    ~Sm3dlPicaPreparedVisualTransition();
    Sm3dlPicaPreparedVisualTransition(
        Sm3dlPicaPreparedVisualTransition&&) noexcept;
    Sm3dlPicaPreparedVisualTransition& operator=(
        Sm3dlPicaPreparedVisualTransition&&) noexcept;
    Sm3dlPicaPreparedVisualTransition(
        const Sm3dlPicaPreparedVisualTransition&) = delete;
    Sm3dlPicaPreparedVisualTransition& operator=(
        const Sm3dlPicaPreparedVisualTransition&) = delete;

    bool Prepare(const Sm3dlPicaVisualFrame& previous,
                 const Sm3dlPicaVisualFrame& current,
                 Sm3dlPicaVisualInterpolationTiming* timing = nullptr);
    // Whether Sample() at `alpha` shows one of the two frames whole
    // (ViewSm3dlPicaVisualFrame: every view's uniform overrides reset) rather
    // than an in-between picture. The window keeps such views in a scratch of
    // their own, so the in-between scratch keeps its engaged uniform storage.
    [[nodiscard]] bool SampleViewsWholeFrame(float alpha) const noexcept;
    bool Sample(const Sm3dlPicaVisualFrame& previous,
                const Sm3dlPicaVisualFrame& current, float alpha,
                Sm3dlPicaVisualFrameViewSample& output,
                Sm3dlPicaVisualInterpolationTiming* timing = nullptr) const;
    void Reset() noexcept;
    // Copies cross-frame temporal history (camera view history, blink carry
    // history, and per-draw world-space motion history) from another prepared
    // transition so async StepPrePrepare <-> Render handoffs never lose history.
    void SyncTemporalHistoryFrom(const Sm3dlPicaPreparedVisualTransition& other);
    // O(1) pointer swap of temporal history fields between Core 1 and Core 2
    // so preprep hits avoid deep-copying 6 history vectors on Core 2.
    void SwapTemporalHistoryWith(Sm3dlPicaPreparedVisualTransition& other) noexcept;
    // Monotonic epoch bumped on every Prepare() and propagated by
    // SyncTemporalHistoryFrom(), so callers can skip redundant syncs.
    [[nodiscard]] uint64_t TemporalHistoryEpoch() const noexcept;
    // Kept across Reset(); applies from the next Prepare().
    void SetOptions(const Sm3dlPicaVisualTransitionOptions& options) noexcept;
    [[nodiscard]] Sm3dlPicaVisualTransitionOptions Options() const noexcept;
    // Of the last Prepare() (zero unless CarryUnmatched).
    [[nodiscard]] const Sm3dlPicaVisualUnmatchedStats& UnmatchedStats() const noexcept;
    [[nodiscard]] bool Ready() const noexcept;
    [[nodiscard]] const Sm3dlPicaVisualTransitionStats& Stats() const noexcept;
    // The previous-frame draw paired with a current draw (and how: 0 strict
    // unique, 1 strict ordinal, 2 structural ordinal, 3 pipeline ordinal),
    // or -1. For tests and diagnostics.
    [[nodiscard]] int64_t PreviousIndexOf(size_t currentIndex,
                                          uint8_t* kind = nullptr) const noexcept;

  private:
    enum class WholeFrame : uint8_t { None, Current, Previous };
    // Sample()'s choice at `alpha` (adjusted in place for an in-between picture).
    WholeFrame PlanSample(float& alpha) const noexcept;
    struct Impl;
    std::unique_ptr<Impl> mImpl;
};

class Sm3dlPicaVisualFrameAccumulator final {
  public:
    void Append(Sm3dlPicaVulkanDrawPlan plan);
    // A default-constructed plan appended in place, for the caller to fill
    // (deferred placeholders): no ~16 KiB plan is moved into the vector.
    // The reference is valid until the next Append/Emplace/Finish.
    Sm3dlPicaVulkanDrawPlan& EmplaceDraw();
    // config/offload_plan: FinishFrames hands the pending vector's storage
    // to a frame that takes every pending draw (one guest frame closed, the
    // usual case) instead of moving each plan. Same frames, same order;
    // false keeps the element-wise move.
    void SetMoveFreeFinish(bool enabled) noexcept { mMoveFreeFinish = enabled; }
    [[nodiscard]] bool MoveFreeFinish() const noexcept { return mMoveFreeFinish; }
    void Append(Sm3dlPicaMemoryFillSubmission fill);
    void Append(Sm3dlPicaDisplayTransferSubmission transfer);
    std::optional<Sm3dlPicaVisualFrame>
    Finish(const Sm3dlPicaDisplayTransferSubmission& topTransfer);
    // Closes the pending work as one visual frame per completed guest frame,
    // oldest first. When the host falls behind, several guest refreshes
    // accumulate: an earlier snapshot of the selected transfer's source into a
    // known top-screen display framebuffer (displayOutputs) ends one guest
    // frame. Other transfers of that source (captures into other buffers)
    // stay inside their frame. Work of the guest's next frame, drawn after the
    // selected snapshot into its source, stays pending for the next call.
    // Draws into the source on one of continuationViewports (compared by
    // corner and half extents) are not next-frame work: a guest frame that
    // draws there after its snapshot keeps them.
    std::vector<Sm3dlPicaVisualFrame>
    FinishFrames(const Sm3dlPicaDisplayTransferSubmission& topTransfer,
                 std::span<const uint32_t> displayOutputs,
                 std::span<const Sm3dlPicaViewportState> continuationViewports = {});
    size_t PendingDrawCount() const;
    // Live plans the accumulator has not published as a frame yet. They still
    // pin the copy versions their textures reference.
    [[nodiscard]] std::span<const Sm3dlPicaVulkanDrawPlan> PendingDraws()
        const noexcept {
        return mPendingDraws;
    }
    [[nodiscard]] std::span<const Sm3dlPicaDisplayTransferSubmission>
    PendingDisplayTransfers() const noexcept {
        return mPendingDisplayTransfers;
    }
    // A deferred raw TextureCopy owns one guest PPF completion. The obligation
    // is part of the ordered replay state, so it must survive save and restore
    // and be discharged by the dependency boundary, never by host-local state.
    bool HasPendingRawCopyCompletion() const;
    // Views only the unexecuted native prefix. The owning plans remain available
    // for the complete visual frame and its subsequent interpolated samples.
    bool ViewDependencyWork(Sm3dlPicaVisualFrameViewSample& output);
    // Views unexecuted draws, fills, and transfers through a specific raw copy
    // completion (even after CompleteDependencyWork(false) discharged PPF) so
    // lazy CPU readbacks can execute the producer prefix on demand.
    bool ViewUnexecutedRawCopyWork(uint64_t targetCompletionId,
                                   Sm3dlPicaVisualFrameViewSample& output);
    // Views unexecuted draws, fills, and transfers through any pending display
    // transfer completion (including plain LCD transfers) so lazy CPU readbacks
    // of GPU-deferred display buffers can materialize them on demand.
    bool ViewUnexecutedDisplayTransferWork(uint64_t targetCompletionId,
                                           Sm3dlPicaVisualFrameViewSample& output);
    void CompleteDependencyWork(
        bool executedOnGpu = true,
        std::optional<uint64_t> throughCompletionId = std::nullopt,
        uint64_t executedNamespace = 0U);
    // Replaces deferred placeholders among the pending draws up to a
    // submission (sm3dl_native_pica_deferred_plan.h) before they execute.
    bool ResolveDeferredDraws(
        uint64_t throughSubmissionId,
        const std::function<bool(Sm3dlPicaVulkanDrawPlan&)>& resolve);
    // Plans are copied: deferred placeholders must be resolved first.
    Sm3dlPicaVisualFrameAccumulatorState CaptureState() const;
    bool RestoreState(Sm3dlPicaVisualFrameAccumulatorState state);

  private:
    uint64_t mNextSequence = 1;
    uint64_t mDependencyExecutedThroughCompletionId = 0;
    uint64_t mDependencyExecutedNamespace = 0;
    bool mMoveFreeFinish = true;
    std::vector<Sm3dlPicaVulkanDrawPlan> mPendingDraws;
    std::vector<Sm3dlPicaMemoryFillSubmission> mPendingMemoryFills;
    std::vector<Sm3dlPicaDisplayTransferSubmission> mPendingDisplayTransfers;
};

class Sm3dlPicaVisualContinuityTracker final {
  public:
    bool Accept(const Sm3dlPicaVisualTransitionStats& transition);
    double CurrentThreshold() const;
    Sm3dlPicaVisualContinuityTrackerState CaptureState() const;
    bool RestoreState(Sm3dlPicaVisualContinuityTrackerState state);

  private:
    std::vector<double> mAcceptedDeltas;
};

} // namespace Sm3dlNativeGame
