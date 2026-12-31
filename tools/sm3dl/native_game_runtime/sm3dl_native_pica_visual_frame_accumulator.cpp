#include "sm3dl_native_pica_visual_frame.h"
#include "sm3dl_native_pica_deferred_plan.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <mutex>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace Sm3dlNativeGame {

bool ViewSm3dlPicaVisualFrame(
    const Sm3dlPicaVisualFrame& frame,
    Sm3dlPicaVisualFrameViewSample& output, bool skipCompletedDependencies) {
    output.TopTransfer = frame.TopTransfer;
    output.MemoryFills = frame.MemoryFills;
    output.DisplayTransfers = frame.DisplayTransfers;
    output.HasDrawCopyReferences = frame.HasAnyDrawCopyReferences();
    size_t firstDraw = 0U;
    if (skipCompletedDependencies && frame.DependencyExecutedThroughDraw) {
        const auto lastDraw = *frame.DependencyExecutedThroughDraw;
        while (firstDraw < frame.Draws.size() &&
               frame.Draws[firstDraw].SubmissionId <= lastDraw) ++firstDraw;
        const auto firstFill = std::find_if(
            frame.MemoryFills.begin(), frame.MemoryFills.end(),
            [lastDraw](const auto& fill) {
                return fill.BeforeDrawSubmissionId > lastDraw;
            });
        output.MemoryFills = {firstFill, frame.MemoryFills.end()};
        output.DisplayTransfers = output.DisplayTransfers.subspan(
            std::min(frame.DependencyExecutedTransfers,
                     output.DisplayTransfers.size()));
    }
    output.MatchedDraws = 0;
    output.StrictUniqueMatchedDraws = 0;
    output.StrictOrdinalMatchedDraws = 0;
    output.StructuralOrdinalMatchedDraws = 0;
    output.PipelineOrdinalMatchedDraws = 0;
    output.InterpolatedDraws = 0;
    output.InterpolatedPerInstanceVertexDraws = 0;
    output.InterpolatedPerVertexDraws = 0;
    output.Draws.resize(frame.Draws.size() - firstDraw);
    for (size_t index = 0; index < output.Draws.size(); ++index) {
        auto& view = output.Draws[index];
        view.BasePlan = &frame.Draws[firstDraw + index];
        view.VertexUniforms.reset();
        view.FragmentUniforms.reset();
        view.Viewport.reset();
        view.Scissor.reset();
        view.BlendConstantColor.reset();
        view.LightBinding.reset();
        // Not cleared: without HasVertexBindingOverrides they are ignored,
        // and the next interpolated sample reuses their byte storage instead
        // of allocating it again every guest frame.
        view.HasVertexBindingOverrides = false;
    }
    return !frame.Draws.empty();
}

bool Sm3dlPicaVisualFrameHasHideableHud(
    const Sm3dlPicaVisualFrame& frame) noexcept {
    for (const auto& plan : frame.Draws) {
        if (plan.HudViewportLinear.Active && plan.HudViewportLinear.Hideable) {
            return true;
        }
    }
    return false;
}

bool ViewSm3dlPicaVisualFrameForHudPreview(
    Sm3dlPicaVisualFrame& frame,
    float hudScale,
    bool hideHud,
    Sm3dlPicaVisualFrameViewSample& output,
    std::vector<std::pair<Sm3dlPicaVulkanDrawPlan*, Sm3dlPicaScissorState>>& savedScissors) {
    savedScissors.clear();
    output.TopTransfer = frame.TopTransfer;
    output.MemoryFills = frame.MemoryFills;
    output.DisplayTransfers = frame.DisplayTransfers;
    output.HasDrawCopyReferences = frame.HasAnyDrawCopyReferences();
    output.MatchedDraws = 0;
    output.StrictUniqueMatchedDraws = 0;
    output.StrictOrdinalMatchedDraws = 0;
    output.StructuralOrdinalMatchedDraws = 0;
    output.PipelineOrdinalMatchedDraws = 0;
    output.InterpolatedDraws = 0;
    output.InterpolatedPerInstanceVertexDraws = 0;
    output.InterpolatedPerVertexDraws = 0;
    if (output.Draws.size() < frame.Draws.size()) {
        output.Draws.resize(frame.Draws.size());
    }
    size_t outIndex = 0U;
    for (auto& plan : frame.Draws) {
        if (plan.HudViewportLinear.Active && hideHud && plan.HudViewportLinear.Hideable) {
            continue;
        }
        auto& view = output.Draws[outIndex++];
        view.BasePlan = &plan;
        view.VertexUniforms.reset();
        view.FragmentUniforms.reset();
        view.Viewport.reset();
        view.Scissor.reset();
        view.BlendConstantColor.reset();
        view.LightBinding.reset();
        view.HasVertexBindingOverrides = false;
        if (plan.HudViewportLinear.Active) {
            const Sm3dlPicaViewportState previewVp =
                plan.HudViewportLinear.Evaluate(plan.State.Viewport, hudScale);
            const bool vpChanged =
                previewVp.CornerX != plan.State.Viewport.CornerX ||
                previewVp.CornerY != plan.State.Viewport.CornerY ||
                previewVp.HalfWidth != plan.State.Viewport.HalfWidth ||
                previewVp.HalfHeight != plan.State.Viewport.HalfHeight;
            if (vpChanged) {
                view.Viewport = previewVp;
                if (plan.State.Scissor.Mode == Sm3dlPicaScissorMode::Include) {
                    const Sm3dlPicaScissorState origScissor = plan.State.Scissor;
                    Sm3dlPicaScissorState rescaled =
                        MoveSm3dlPicaScissor(origScissor, plan.State.Viewport, previewVp);
                    if (rescaled.Mode == Sm3dlPicaScissorMode::Include) {
                        if (origScissor.X1 == 0U && plan.State.Viewport.CornerX < 0) {
                            rescaled.X1 = 0U;
                        }
                        if (origScissor.Y1 == 0U && plan.State.Viewport.CornerY < 0) {
                            rescaled.Y1 = 0U;
                        }
                    }
                    savedScissors.emplace_back(&plan, origScissor);
                    plan.State.Scissor = rescaled;
                }
            }
        }
    }
    output.Draws.resize(outIndex);
    return !frame.Draws.empty();
}

void CollectSm3dlPicaPlanCopyReferences(
    const Sm3dlPicaVulkanDrawPlan& plan,
    std::vector<Fast::Renderer3ds::PicaTextureCopyReference>& out) {
    if (plan.Deferred != nullptr) {
        out.insert(out.end(), plan.Deferred->CopyReferences.begin(),
                   plan.Deferred->CopyReferences.end());
        return;
    }
    for (const auto& texture : plan.Textures) {
        out.insert(out.end(), texture.CopyReferences.begin(),
                   texture.CopyReferences.end());
    }
}

void CacheSm3dlPicaFrameCopyReferences(Sm3dlPicaVisualFrame& frame) {
    frame.CachedCopyReferences.clear();
    frame.HasDrawCopyReferences = false;
    for (const auto& plan : frame.Draws) {
        const size_t before = frame.CachedCopyReferences.size();
        CollectSm3dlPicaPlanCopyReferences(plan, frame.CachedCopyReferences);
        if (frame.CachedCopyReferences.size() != before) {
            frame.HasDrawCopyReferences = true;
        }
    }
    for (const auto& transfer : frame.DisplayTransfers) {
        if (!transfer.InputCopyReferences.empty()) {
            frame.CachedCopyReferences.insert(
                frame.CachedCopyReferences.end(),
                transfer.InputCopyReferences.begin(),
                transfer.InputCopyReferences.end());
        }
    }
    frame.CopyReferencesCached = true;
}

void CollectSm3dlPicaFrameCopyReferences(
    const Sm3dlPicaVisualFrame& frame,
    std::vector<Fast::Renderer3ds::PicaTextureCopyReference>& out) {
    if (frame.CopyReferencesCached) [[likely]] {
        if (!frame.CachedCopyReferences.empty()) {
            out.insert(out.end(), frame.CachedCopyReferences.begin(),
                       frame.CachedCopyReferences.end());
        }
        return;
    }
    for (const auto& plan : frame.Draws) {
        CollectSm3dlPicaPlanCopyReferences(plan, out);
    }
    for (const auto& transfer : frame.DisplayTransfers) {
        if (!transfer.InputCopyReferences.empty()) {
            out.insert(out.end(), transfer.InputCopyReferences.begin(),
                       transfer.InputCopyReferences.end());
        }
    }
}

namespace {

// Storages of dropped plan vectors (Sm3dlPicaPlanVector). Frames die on the
// render thread and are taken on the guest thread, hence the lock; both run
// once per frame. A handful is enough: an accumulator frame, the previous
// and latest replay frames and one in flight.
struct PlanVectorPool {
    static constexpr size_t kMaxSpares = 6U;
    // Below this a vector is not worth keeping (its storage is small).
    static constexpr size_t kMinCapacity = 8U;
    std::mutex Mutex;
    std::vector<std::vector<Sm3dlPicaVulkanDrawPlan>> Spares;
    uint64_t Taken = 0U;
    uint64_t Missed = 0U;
    uint64_t Returned = 0U;

    PlanVectorPool() { Spares.reserve(kMaxSpares); }
};

PlanVectorPool& PlanPool() {
    // Never destroyed: frames may die during static destruction.
    static auto* pool = new PlanVectorPool();
    return *pool;
}

} // namespace

Sm3dlPicaPlanVector Sm3dlPicaPlanVector::Take(size_t minimum) {
    Sm3dlPicaPlanVector result;
    {
        auto& pool = PlanPool();
        std::lock_guard lock(pool.Mutex);
        if (!pool.Spares.empty()) {
            // The largest storage: it fits any frame seen so far.
            auto best = std::max_element(
                pool.Spares.begin(), pool.Spares.end(),
                [](const auto& left, const auto& right) {
                    return left.capacity() < right.capacity();
                });
            static_cast<Base&>(result) = std::move(*best);
            pool.Spares.erase(best);
            ++pool.Taken;
        } else {
            ++pool.Missed;
        }
    }
    if (result.capacity() < minimum) {
        result.reserve(minimum);
    }
    return result;
}

Sm3dlPicaPlanVector::PoolStats Sm3dlPicaPlanVector::Stats() noexcept {
    auto& pool = PlanPool();
    std::lock_guard lock(pool.Mutex);
    return {pool.Taken, pool.Missed, pool.Returned, pool.Spares.size()};
}

void Sm3dlPicaPlanVector::Recycle() noexcept {
    if (capacity() < PlanVectorPool::kMinCapacity) {
        return;
    }
    clear();
    Base evicted;
    {
        auto& pool = PlanPool();
        std::lock_guard lock(pool.Mutex);
        if (pool.Spares.size() < PlanVectorPool::kMaxSpares) {
            pool.Spares.push_back(std::move(static_cast<Base&>(*this)));
            ++pool.Returned;
            return;
        }
        // Full: keep the larger storages, free the smallest outside the lock.
        auto smallest = std::min_element(
            pool.Spares.begin(), pool.Spares.end(),
            [](const auto& left, const auto& right) {
                return left.capacity() < right.capacity();
            });
        if (smallest->capacity() < capacity()) {
            evicted = std::move(*smallest);
            *smallest = std::move(static_cast<Base&>(*this));
            ++pool.Returned;
        }
    }
}

void Sm3dlPicaVisualFrameAccumulator::Append(Sm3dlPicaVulkanDrawPlan plan) {
    mPendingDraws.push_back(std::move(plan));
}

Sm3dlPicaVulkanDrawPlan& Sm3dlPicaVisualFrameAccumulator::EmplaceDraw() {
    return mPendingDraws.emplace_back(Sm3dlPicaUninitializedTag{});
}

void Sm3dlPicaVisualFrameAccumulator::Append(
    Sm3dlPicaMemoryFillSubmission fill) {
    mPendingMemoryFills.push_back(std::move(fill));
}

void Sm3dlPicaVisualFrameAccumulator::Append(
    Sm3dlPicaDisplayTransferSubmission transfer) {
    mPendingDisplayTransfers.push_back(std::move(transfer));
}

std::optional<Sm3dlPicaVisualFrame> Sm3dlPicaVisualFrameAccumulator::Finish(
    const Sm3dlPicaDisplayTransferSubmission& topTransfer) {
    auto frames = FinishFrames(topTransfer, {});
    if (frames.empty()) {
        return std::nullopt;
    }
    return std::move(frames.back());
}

std::vector<Sm3dlPicaVisualFrame> Sm3dlPicaVisualFrameAccumulator::FinishFrames(
    const Sm3dlPicaDisplayTransferSubmission& topTransfer,
    std::span<const uint32_t> displayOutputs,
    std::span<const Sm3dlPicaViewportState> continuationViewports) {
    std::vector<Sm3dlPicaVisualFrame> frames;
    if (mPendingDraws.empty()) {
        return frames;
    }
    // A raw-copy dependency flush has executed every pending draw, fill and
    // transfer up to the last completed copy (ViewDependencyWork). The guest
    // may have issued that copy in its next frame, after the selected
    // snapshot: the boundary then also covers the frames closed here, which no
    // longer hold the copy.
    std::optional<uint64_t> executedThroughDraw;
    size_t executedTransfers = 0U;
    for (size_t index = 0U; index < mPendingDisplayTransfers.size(); ++index) {
        const auto& transfer = mPendingDisplayTransfers[index];
        if (transfer.IsCopyProducerTransfer() && !transfer.SignalInterrupt &&
            transfer.CompletionId <= mDependencyExecutedThroughCompletionId) {
            executedThroughDraw = transfer.AfterDrawSubmissionId;
            executedTransfers = index + 1U;
        }
    }
    // The guest may already have drawn its next frame into the other display
    // buffer: from the first later draw into the selected transfer's source,
    // the work belongs to the next visual frame and stays pending (the
    // selected frame's later draws into other targets, such as the bottom
    // screen, remain in it). Draws into the source on a continuation canvas
    // (a lower-screen menu relocated onto the upper target after the upper
    // snapshot), or an other-screen pass reusing the same color address with
    // different dimensions (such as a 240x320 bottom pass following a 240x400
    // top snapshot when that frame has not already drawn one before the top
    // snapshot), still complete the frame that snapshot belongs to.
    const uint16_t topInputWidth =
        static_cast<uint16_t>(topTransfer.Transfer.InputSize & 0xFFFFU);
    const uint16_t topInputHeight =
        static_cast<uint16_t>(topTransfer.Transfer.InputSize >> 16U);
    const auto matchesTopTargetGeometry = [&](const Sm3dlPicaVulkanDrawPlan& draw) noexcept {
        if (topInputWidth == 0U || topInputHeight == 0U ||
            draw.State.Framebuffer.Width == 0U || draw.State.Framebuffer.Height == 0U) {
            return true;
        }
        if (draw.State.Framebuffer.Width != topInputWidth ||
            draw.State.Framebuffer.Height != topInputHeight) {
            return false;
        }
        // Titles sharing a 240x400 or padded 256x416 render target between top
        // and bottom screens render the lower screen with a <=320-column
        // viewport inside the same framebuffer; keep those lower-screen draws
        // in the current frame rather than splitting them into the next frame.
        if (topInputHeight >= 400U) {
            const float vpHeight = draw.State.Viewport.HalfHeight * 2.0F;
            if (vpHeight > 0.0F && vpHeight <= 322.0F) {
                return false;
            }
        }
        return true;
    };
    const auto hasOtherGeometryInSegment = [&](uint64_t afterId, uint64_t throughId) {
        if (topInputWidth == 0U || topInputHeight == 0U) {
            return false;
        }
        return std::any_of(mPendingDraws.begin(), mPendingDraws.end(), [&](const auto& draw) {
            return draw.SubmissionId > afterId && draw.SubmissionId <= throughId &&
                   draw.State.Framebuffer.ColorPhysicalAddress == topTransfer.InputPhysicalAddress &&
                   !matchesTopTargetGeometry(draw);
        });
    };
    const auto continuesFrame = [&](const Sm3dlPicaVulkanDrawPlan& draw) {
        const auto& viewport = draw.State.Viewport;
        return std::any_of(continuationViewports.begin(), continuationViewports.end(),
                           [&](const Sm3dlPicaViewportState& canvas) {
                               return viewport.CornerX == canvas.CornerX &&
                                      viewport.CornerY == canvas.CornerY &&
                                      viewport.HalfWidth == canvas.HalfWidth &&
                                      viewport.HalfHeight == canvas.HalfHeight;
                           });
    };
    const auto startsNextFrame = [&](const Sm3dlPicaVulkanDrawPlan& draw,
                                     uint64_t snapshotDraw,
                                     bool allowOtherGeometryContinuation) {
        if (draw.SubmissionId <= snapshotDraw ||
            draw.State.Framebuffer.ColorPhysicalAddress != topTransfer.InputPhysicalAddress ||
            continuesFrame(draw)) {
            return false;
        }
        if (allowOtherGeometryContinuation && !matchesTopTargetGeometry(draw)) {
            return false;
        }
        return true;
    };
    // Find the earliest display-framebuffer snapshot in the pending queue so we
    // can tell whether this stream draws the other screen before its top
    // snapshot (bottom-first titles) or after it (top-first titles). Checking
    // before the earliest snapshot prevents an earlier frame's trailing bottom
    // pass from making a later accumulated top-first frame look bottom-first.
    uint64_t earliestSnapshotDraw = topTransfer.AfterDrawSubmissionId;
    for (const auto& transfer : mPendingDisplayTransfers) {
        if (!transfer.IsCopyProducerTransfer() &&
            transfer.CompletionId != topTransfer.CompletionId &&
            transfer.InputPhysicalAddress == topTransfer.InputPhysicalAddress &&
            transfer.AfterDrawSubmissionId < earliestSnapshotDraw &&
            std::find(displayOutputs.begin(), displayOutputs.end(),
                      transfer.OutputPhysicalAddress) != displayOutputs.end()) {
            earliestSnapshotDraw = transfer.AfterDrawSubmissionId;
        }
    }
    const bool streamAllowsOtherGeometryContinuation =
        !hasOtherGeometryInSegment(0U, earliestSnapshotDraw);
    Sm3dlPicaPlanVector nextDraws;
    std::vector<Sm3dlPicaMemoryFillSubmission> nextFills;
    std::vector<Sm3dlPicaDisplayTransferSubmission> nextTransfers;
    const auto next = std::find_if(mPendingDraws.begin(), mPendingDraws.end(), [&](const auto& draw) {
        return startsNextFrame(draw, topTransfer.AfterDrawSubmissionId,
                               streamAllowsOtherGeometryContinuation);
    });
    if (next != mPendingDraws.begin() && next != mPendingDraws.end()) {
        const uint64_t nextStart = next->SubmissionId;
        nextDraws = Sm3dlPicaPlanVector::Take(
            static_cast<size_t>(std::distance(next, mPendingDraws.end())));
        nextDraws.insert(nextDraws.end(), std::make_move_iterator(next),
                         std::make_move_iterator(mPendingDraws.end()));
        mPendingDraws.erase(next, mPendingDraws.end());
        const auto fillOrder = [](const Sm3dlPicaMemoryFillSubmission& item) noexcept -> uint64_t {
            return item.OrderCompletionId != 0U ? item.OrderCompletionId : item.CompletionId;
        };
        const auto fill = std::find_if(mPendingMemoryFills.begin(), mPendingMemoryFills.end(),
                                       [&](const auto& item) {
                                           if (item.BeforeDrawSubmissionId < nextStart) {
                                               return false;
                                           }
                                           if (item.BeforeDrawSubmissionId == nextStart &&
                                               nextStart == topTransfer.AfterDrawSubmissionId + 1U &&
                                               topTransfer.CompletionId != 0U) {
                                               const uint64_t orderId = fillOrder(item);
                                               if (orderId != 0U && orderId <= topTransfer.CompletionId) {
                                                   return false;
                                               }
                                           }
                                           return true;
                                       });
        nextFills.assign(fill, mPendingMemoryFills.end());
        mPendingMemoryFills.erase(fill, mPendingMemoryFills.end());
        const auto transfer = std::find_if(mPendingDisplayTransfers.begin(), mPendingDisplayTransfers.end(),
                                           [&](const auto& item) { return item.AfterDrawSubmissionId >= nextStart; });
        nextTransfers.assign(transfer, mPendingDisplayTransfers.end());
        mPendingDisplayTransfers.erase(transfer, mPendingDisplayTransfers.end());
    }
    // Ends of earlier guest frames: their snapshot of the same source into a
    // display framebuffer, each followed by at least one draw.
    std::vector<const Sm3dlPicaDisplayTransferSubmission*> boundaries;
    for (const auto& transfer : mPendingDisplayTransfers) {
        if (transfer.IsCopyProducerTransfer() ||
            transfer.CompletionId == topTransfer.CompletionId ||
            transfer.InputPhysicalAddress != topTransfer.InputPhysicalAddress ||
            transfer.AfterDrawSubmissionId >= topTransfer.AfterDrawSubmissionId ||
            std::find(displayOutputs.begin(), displayOutputs.end(),
                      transfer.OutputPhysicalAddress) == displayOutputs.end()) {
            continue;
        }
        const uint64_t previousEnd = boundaries.empty() ? 0U : boundaries.back()->AfterDrawSubmissionId;
        const bool drawsBefore = std::any_of(mPendingDraws.begin(), mPendingDraws.end(), [&](const auto& draw) {
            return draw.SubmissionId > previousEnd && draw.SubmissionId <= transfer.AfterDrawSubmissionId;
        });
        if (drawsBefore) boundaries.push_back(&transfer);
    }
    std::vector<uint64_t> ends;
    for (const auto* boundary : boundaries) ends.push_back(boundary->AfterDrawSubmissionId);
    const bool drawsAfter = !ends.empty() &&
        std::any_of(mPendingDraws.begin(), mPendingDraws.end(),
                    [&](const auto& draw) { return draw.SubmissionId > ends.back(); });
    if (!drawsAfter) {
        boundaries.clear();
        ends.clear();
    }
    // An earlier guest frame likewise keeps its continuation-canvas work and
    // any other-screen pass sharing the same color address (such as a 240x320
    // bottom pass after a 240x400 top snapshot), up to the following frame's
    // first draw into the top target (never crossing the next snapshot).
    if (!continuationViewports.empty() ||
        (topInputWidth != 0U && topInputHeight != 0U)) {
        for (size_t i = 0U; i < ends.size(); ++i) {
            const uint64_t boundaryEnd = ends[i];
            const uint64_t nextLimit =
                (i + 1U < ends.size()) ? ends[i + 1U] : topTransfer.AfterDrawSubmissionId;
            const auto following = std::find_if(mPendingDraws.begin(), mPendingDraws.end(),
                                                [&](const auto& draw) {
                                                    return startsNextFrame(
                                                        draw, boundaryEnd,
                                                        streamAllowsOtherGeometryContinuation);
                                                });
            if (following != mPendingDraws.begin() && following != mPendingDraws.end()) {
                const uint64_t beforeFollowing = std::prev(following)->SubmissionId;
                if (beforeFollowing < nextLimit) {
                    ends[i] = std::max(boundaryEnd, beforeFollowing);
                }
            }
        }
    }
    std::vector<Sm3dlPicaDisplayTransferSubmission> tops;
    for (const auto* boundary : boundaries) tops.push_back(*boundary);
    tops.push_back(topTransfer);
    ends.push_back(UINT64_MAX);

    size_t draw = 0U, fill = 0U, transfer = 0U;
    bool storageHandedOver = false;
    for (size_t segment = 0U; segment < ends.size(); ++segment) {
        const uint64_t end = ends[segment];
        Sm3dlPicaVisualFrame frame;
        frame.Sequence = mNextSequence++;
        frame.Serial = NextSm3dlPicaVisualFrameSerial();
        frame.TopTransfer = tops[segment];
        const size_t firstDraw = draw;
        while (draw < mPendingDraws.size() && mPendingDraws[draw].SubmissionId <= end) ++draw;
        if (mMoveFreeFinish && ends.size() == 1U && firstDraw == 0U &&
            draw == mPendingDraws.size()) {
            // The only frame takes every pending draw: hand over the storage
            // (the plans stay where they are) instead of moving each one.
            frame.Draws = Sm3dlPicaPlanVector(std::move(mPendingDraws));
            mPendingDraws = {};
            storageHandedOver = true;
            draw = frame.Draws.size();
        } else {
            frame.Draws = Sm3dlPicaPlanVector::Take(draw - firstDraw);
            frame.Draws.insert(frame.Draws.end(),
                               std::make_move_iterator(mPendingDraws.begin() + firstDraw),
                               std::make_move_iterator(mPendingDraws.begin() + draw));
        }
        // A frame holding deferred placeholders gets its identities when they
        // are resolved (ResolveSm3dlPicaDeferredVisualFrame), not here.
        const bool deferredDraws = std::any_of(frame.Draws.begin(), frame.Draws.end(),
                                               [](const auto& plan) { return plan.Deferred != nullptr; });
        if (!deferredDraws) {
            frame.StrictDrawIdentities.reserve(frame.Draws.size());
            for (const auto& plan : frame.Draws) {
                frame.StrictDrawIdentities.push_back(ComputeSm3dlPicaVisualDrawIdentity(plan));
            }
        }
        // A fill precedes its draw; a transfer follows its draw. A fill with no
        // intervening draw before this segment's snapshot also belongs here.
        const auto fillOrder = [](const Sm3dlPicaMemoryFillSubmission& item) noexcept -> uint64_t {
            return item.OrderCompletionId != 0U ? item.OrderCompletionId : item.CompletionId;
        };
        const size_t firstFill = fill;
        while (fill < mPendingMemoryFills.size()) {
            const auto& f = mPendingMemoryFills[fill];
            const bool beforeEnd = f.BeforeDrawSubmissionId <= end;
            const bool beforeBoundaryTransfer =
                end != UINT64_MAX && f.BeforeDrawSubmissionId == end + 1U &&
                tops[segment].CompletionId != 0U &&
                fillOrder(f) != 0U && fillOrder(f) <= tops[segment].CompletionId;
            if (!beforeEnd && !beforeBoundaryTransfer) {
                break;
            }
            ++fill;
        }
        frame.MemoryFills.assign(mPendingMemoryFills.begin() + firstFill, mPendingMemoryFills.begin() + fill);
        const size_t firstTransfer = transfer;
        while (transfer < mPendingDisplayTransfers.size() &&
               mPendingDisplayTransfers[transfer].AfterDrawSubmissionId <= end) ++transfer;
        frame.DisplayTransfers.assign(mPendingDisplayTransfers.begin() + firstTransfer,
                                      mPendingDisplayTransfers.begin() + transfer);
        if (!deferredDraws) {
            CacheSm3dlPicaFrameCopyReferences(frame);
        }
        frame.DependencyExecutedThroughDraw = executedThroughDraw;
        frame.DependencyExecutedNamespace =
            executedThroughDraw.has_value() ? mDependencyExecutedNamespace : 0U;
        frame.DependencyExecutedTransfers =
            std::min(executedTransfers, transfer) - std::min(executedTransfers, firstTransfer);
        frames.push_back(std::move(frame));
    }
    const size_t largest = std::max_element(frames.begin(), frames.end(), [](const auto& a, const auto& b) {
        return a.Draws.size() < b.Draws.size();
    })->Draws.size();
    // The pending vector keeps its storage (no reallocation per frame); the
    // carried-over draws move into it and nextDraws' storage returns to the
    // pool. When the frame took the storage, the pending vector starts from
    // the carried-over draws' storage or from a pooled one.
    if (storageHandedOver) {
        if (!nextDraws.empty()) {
            mPendingDraws = std::move(static_cast<Sm3dlPicaPlanVector::Base&>(nextDraws));
        } else {
            auto pooled = Sm3dlPicaPlanVector::Take(largest);
            mPendingDraws = std::move(static_cast<Sm3dlPicaPlanVector::Base&>(pooled));
        }
    } else {
        mPendingDraws.clear();
        mPendingDraws.insert(mPendingDraws.end(),
                             std::make_move_iterator(nextDraws.begin()),
                             std::make_move_iterator(nextDraws.end()));
    }
    mPendingMemoryFills = std::move(nextFills);
    mPendingDisplayTransfers = std::move(nextTransfers);
    // Draw plans are several kilobytes each. Starting the next frame at this
    // frame's size avoids regrowing the vector and moving every plan again.
    mPendingDraws.reserve(largest);
    return frames;
}

size_t Sm3dlPicaVisualFrameAccumulator::PendingDrawCount() const {
    return mPendingDraws.size();
}

bool Sm3dlPicaVisualFrameAccumulator::HasPendingRawCopyCompletion() const {
    return std::any_of(
        mPendingDisplayTransfers.begin(), mPendingDisplayTransfers.end(),
        [](const Sm3dlPicaDisplayTransferSubmission& transfer) {
            return transfer.SignalInterrupt &&
                   transfer.IsCopyProducerTransfer();
        });
}

bool Sm3dlPicaVisualFrameAccumulator::ViewDependencyWork(
    Sm3dlPicaVisualFrameViewSample& output) {
    size_t firstTransfer = 0U;
    size_t endTransfer = 0U;
    std::optional<uint64_t> completedDraw;
    uint64_t lastDraw = 0U;
    for (size_t index = 0U; index < mPendingDisplayTransfers.size(); ++index) {
        const auto& transfer = mPendingDisplayTransfers[index];
        if (!transfer.IsCopyProducerTransfer()) {
            continue;
        }
        if (!transfer.SignalInterrupt) {
            firstTransfer = index + 1U;
            completedDraw = transfer.AfterDrawSubmissionId;
        } else {
            endTransfer = index + 1U;
            lastDraw = transfer.AfterDrawSubmissionId;
        }
    }
    if (endTransfer <= firstTransfer) return false;

    output.TopTransfer = {};
    output.Draws.clear();
    bool hasDrawCopyRefs = false;
    for (const auto& draw : mPendingDraws) {
        if ((!completedDraw || draw.SubmissionId > *completedDraw) &&
            draw.SubmissionId <= lastDraw) {
            if (!hasDrawCopyRefs) {
                if (draw.Deferred != nullptr) {
                    hasDrawCopyRefs = !draw.Deferred->CopyReferences.empty();
                } else {
                    for (const auto& tex : draw.Textures) {
                        if (!tex.CopyReferences.empty()) {
                            hasDrawCopyRefs = true;
                            break;
                        }
                    }
                }
            }
            output.Draws.push_back({.BasePlan = &draw});
        }
    }
    output.HasDrawCopyReferences = hasDrawCopyRefs;
    const auto firstFill = std::find_if(
        mPendingMemoryFills.begin(), mPendingMemoryFills.end(),
        [completedDraw](const auto& fill) {
            return !completedDraw || fill.BeforeDrawSubmissionId > *completedDraw;
        });
    const auto endFill = std::find_if(
        firstFill, mPendingMemoryFills.end(),
        [lastDraw](const auto& fill) {
            return fill.BeforeDrawSubmissionId > lastDraw;
        });
    output.MemoryFills = {firstFill, endFill};
    output.DisplayTransfers =
        std::span<const Sm3dlPicaDisplayTransferSubmission>(
            mPendingDisplayTransfers).subspan(
                firstTransfer, endTransfer - firstTransfer);
    return true;
}

bool Sm3dlPicaVisualFrameAccumulator::ViewUnexecutedRawCopyWork(
    uint64_t targetCompletionId,
    Sm3dlPicaVisualFrameViewSample& output) {
    if (targetCompletionId == 0U ||
        targetCompletionId <= mDependencyExecutedThroughCompletionId) {
        return false;
    }
    size_t firstTransfer = 0U;
    std::optional<uint64_t> executedDraw;
    std::optional<size_t> targetIndex;
    for (size_t index = 0U; index < mPendingDisplayTransfers.size(); ++index) {
        const auto& transfer = mPendingDisplayTransfers[index];
        if (!transfer.IsCopyProducerTransfer()) {
            continue;
        }
        if (transfer.CompletionId <= mDependencyExecutedThroughCompletionId) {
            firstTransfer = index + 1U;
            executedDraw = transfer.AfterDrawSubmissionId;
        }
        if (transfer.CompletionId == targetCompletionId) {
            targetIndex = index;
            break;
        }
    }
    if (!targetIndex.has_value() || *targetIndex < firstTransfer) {
        return false;
    }
    const uint64_t lastDraw = mPendingDisplayTransfers[*targetIndex].AfterDrawSubmissionId;
    output.TopTransfer = {};
    output.Draws.clear();
    bool hasDrawCopyRefs = false;
    for (const auto& draw : mPendingDraws) {
        if ((!executedDraw || draw.SubmissionId > *executedDraw) &&
            draw.SubmissionId <= lastDraw) {
            if (!hasDrawCopyRefs) {
                if (draw.Deferred != nullptr) {
                    hasDrawCopyRefs = !draw.Deferred->CopyReferences.empty();
                } else {
                    for (const auto& tex : draw.Textures) {
                        if (!tex.CopyReferences.empty()) {
                            hasDrawCopyRefs = true;
                            break;
                        }
                    }
                }
            }
            output.Draws.push_back({.BasePlan = &draw});
        }
    }
    output.HasDrawCopyReferences = hasDrawCopyRefs;
    const auto firstFill = std::find_if(
        mPendingMemoryFills.begin(), mPendingMemoryFills.end(),
        [executedDraw](const auto& fill) {
            return !executedDraw || fill.BeforeDrawSubmissionId > *executedDraw;
        });
    const auto endFill = std::find_if(
        firstFill, mPendingMemoryFills.end(),
        [lastDraw](const auto& fill) {
            return fill.BeforeDrawSubmissionId > lastDraw;
        });
    output.MemoryFills = {firstFill, endFill};
    output.DisplayTransfers =
        std::span<const Sm3dlPicaDisplayTransferSubmission>(
            mPendingDisplayTransfers).subspan(
                firstTransfer, (*targetIndex + 1U) - firstTransfer);
    return true;
}

bool Sm3dlPicaVisualFrameAccumulator::ViewUnexecutedDisplayTransferWork(
    uint64_t targetCompletionId,
    Sm3dlPicaVisualFrameViewSample& output) {
    if (targetCompletionId == 0U) {
        return false;
    }
    std::optional<size_t> targetIndex;
    for (size_t index = 0U; index < mPendingDisplayTransfers.size(); ++index) {
        if (mPendingDisplayTransfers[index].CompletionId == targetCompletionId) {
            targetIndex = index;
            break;
        }
    }
    if (!targetIndex.has_value()) {
        return false;
    }
    const uint64_t lastDraw = mPendingDisplayTransfers[*targetIndex].AfterDrawSubmissionId;
    output.TopTransfer = {};
    output.Draws.clear();
    bool hasDrawCopyRefs = false;
    for (const auto& draw : mPendingDraws) {
        if (draw.SubmissionId <= lastDraw) {
            if (!hasDrawCopyRefs) {
                if (draw.Deferred != nullptr) {
                    hasDrawCopyRefs = !draw.Deferred->CopyReferences.empty();
                } else {
                    for (const auto& tex : draw.Textures) {
                        if (!tex.CopyReferences.empty()) {
                            hasDrawCopyRefs = true;
                            break;
                        }
                    }
                }
            }
            output.Draws.push_back({.BasePlan = &draw});
        }
    }
    output.HasDrawCopyReferences = hasDrawCopyRefs;
    const auto endFill = std::find_if(
        mPendingMemoryFills.begin(), mPendingMemoryFills.end(),
        [lastDraw](const auto& fill) {
            return fill.BeforeDrawSubmissionId > lastDraw;
        });
    output.MemoryFills = {mPendingMemoryFills.begin(), endFill};
    output.DisplayTransfers =
        std::span<const Sm3dlPicaDisplayTransferSubmission>(
            mPendingDisplayTransfers).subspan(0U, *targetIndex + 1U);
    return true;
}

bool Sm3dlPicaVisualFrameAccumulator::ResolveDeferredDraws(
    uint64_t throughSubmissionId,
    const std::function<bool(Sm3dlPicaVulkanDrawPlan&)>& resolve) {
    // In place: views of the pending draws keep pointing at them.
    for (auto& draw : mPendingDraws) {
        if (draw.SubmissionId > throughSubmissionId) break;
        if (draw.Deferred != nullptr && !resolve(draw)) return false;
    }
    return true;
}

void Sm3dlPicaVisualFrameAccumulator::CompleteDependencyWork(
    bool executedOnGpu,
    std::optional<uint64_t> throughCompletionId,
    uint64_t executedNamespace) {
    for (auto& transfer : mPendingDisplayTransfers) {
        if (transfer.IsCopyProducerTransfer() &&
            (!throughCompletionId.has_value() ||
             transfer.CompletionId <= *throughCompletionId)) {
            transfer.SignalInterrupt = false;
            if (executedOnGpu &&
                transfer.CompletionId > mDependencyExecutedThroughCompletionId) {
                mDependencyExecutedThroughCompletionId = transfer.CompletionId;
                if (executedNamespace != 0U) {
                    mDependencyExecutedNamespace = executedNamespace;
                }
            }
        }
    }
}

Sm3dlPicaVisualFrameAccumulatorState
Sm3dlPicaVisualFrameAccumulator::CaptureState() const {
    return {mNextSequence, mPendingDraws, mPendingMemoryFills,
            mPendingDisplayTransfers, mDependencyExecutedThroughCompletionId};
}

bool Sm3dlPicaVisualFrameAccumulator::RestoreState(
    Sm3dlPicaVisualFrameAccumulatorState state) {
    if (state.NextSequence == 0U) {
        return false;
    }
    mNextSequence = state.NextSequence;
    mPendingDraws = std::move(state.PendingDraws);
    mPendingMemoryFills = std::move(state.PendingMemoryFills);
    mPendingDisplayTransfers = std::move(state.PendingDisplayTransfers);
    mDependencyExecutedThroughCompletionId =
        state.DependencyExecutedThroughCompletionId;
    mDependencyExecutedNamespace = 0U;
    return true;
}

double Sm3dlPicaVisualContinuityTracker::CurrentThreshold() const {
    constexpr double kMinimumNormalizedDeltaThreshold = 0.5;
    constexpr double kBaselineMultiplier = 4.0;
    constexpr double kBaselineAllowance = 0.1;
    if (mAcceptedDeltas.empty()) {
        return kMinimumNormalizedDeltaThreshold;
    }
    auto sorted = mAcceptedDeltas;
    std::sort(sorted.begin(), sorted.end());
    const double baseline = sorted[sorted.size() / 2U];
    return std::max(kMinimumNormalizedDeltaThreshold,
                    baseline * kBaselineMultiplier + kBaselineAllowance);
}

bool Sm3dlPicaVisualContinuityTracker::Accept(
    const Sm3dlPicaVisualTransitionStats& transition) {
    constexpr size_t kMaximumAcceptedDeltaHistory = 31U;
    constexpr double kMinimumMatchedDrawCoverage = 0.85;
    constexpr double kCameraContinuousMinCoverage = 0.50;
    const bool cameraContinuous =
        transition.CameraMatchedDraws >= 4U &&
        transition.CameraDiscontinuousDraws == 0U;
    const double effectiveCoverage =
        (cameraContinuous && transition.OpaqueMatchedDrawCoverage >= 0.0)
            ? std::max(transition.MatchedDrawCoverage,
                       transition.OpaqueMatchedDrawCoverage)
            : transition.MatchedDrawCoverage;
    const bool structuralDiscontinuity =
        effectiveCoverage <
        (cameraContinuous ? kCameraContinuousMinCoverage
                          : kMinimumMatchedDrawCoverage);
    const bool motionOutlier =
        transition.MedianNormalizedContinuousDelta > CurrentThreshold();
    if (transition.TopTargetMatchedDraws == 0U ||
        (transition.CameraDiscontinuousDraws != 0U &&
         transition.CameraDiscontinuousDraws * 2U >= transition.CameraMatchedDraws) ||
        (structuralDiscontinuity && motionOutlier)) {
        mAcceptedDeltas.clear();
        return false;
    }
    if (mAcceptedDeltas.size() == kMaximumAcceptedDeltaHistory) {
        mAcceptedDeltas.erase(mAcceptedDeltas.begin());
    }
    mAcceptedDeltas.push_back(
        transition.MedianNormalizedContinuousDelta);
    return true;
}

Sm3dlPicaVisualContinuityTrackerState
Sm3dlPicaVisualContinuityTracker::CaptureState() const {
    return {mAcceptedDeltas};
}

bool Sm3dlPicaVisualContinuityTracker::RestoreState(
    Sm3dlPicaVisualContinuityTrackerState state) {
    constexpr size_t kMaximumAcceptedDeltaHistory = 31U;
    if (state.AcceptedDeltas.size() > kMaximumAcceptedDeltaHistory ||
        std::any_of(state.AcceptedDeltas.begin(), state.AcceptedDeltas.end(),
                    [](double value) {
                        return !std::isfinite(value) || value < 0.0;
                    })) {
        return false;
    }
    mAcceptedDeltas = std::move(state.AcceptedDeltas);
    return true;
}

} // namespace Sm3dlNativeGame
