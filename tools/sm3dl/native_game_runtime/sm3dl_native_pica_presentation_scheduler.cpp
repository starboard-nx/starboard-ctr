#include "sm3dl_native_pica_presentation_scheduler.h"
#include "starboard_runtime_toggles.h"
#include "fast/backends/pica_ab_cycle.h"

#include "sm3dl_native_pica_vulkan_bridge.h"
#include "sm3dl_native_gpu_variant_tuner.h"
#include "starboard_title_hooks.h"
#include "starboard_title_identity.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <chrono>
#include <string_view>
#include <utility>

#if defined(__SWITCH__)
namespace Fast {
uint64_t Deko3dShaderCompileEvents() noexcept;
} // namespace Fast
#endif

namespace Sm3dlNativeGame {
namespace {

void SetError(std::string *error, std::string_view message) {
  if (error != nullptr) {
    *error = message;
  }
}

bool SameTransfer(const Sm3dlPicaDisplayTransferSubmission &left,
                  const Sm3dlPicaDisplayTransferSubmission &right) {
  return left.CompletionId == right.CompletionId &&
         left.InputPhysicalAddress == right.InputPhysicalAddress &&
         left.OutputPhysicalAddress == right.OutputPhysicalAddress;
}

class OptionalTimer final {
public:
  OptionalTimer(bool enabled, double &destination)
      : mEnabled(enabled), mDestination(destination),
        mStarted(enabled ? std::chrono::steady_clock::now()
                         : std::chrono::steady_clock::time_point{}) {
  }

  ~OptionalTimer() {
    if (mEnabled) {
      mDestination +=
          std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                        mStarted)
              .count();
    }
  }

private:
  bool mEnabled = false;
  double &mDestination;
  std::chrono::steady_clock::time_point mStarted;
};

} // namespace

void Sm3dlPicaPresentationScheduler::Capture(Sm3dlPicaVulkanDrawPlan plan) {
  ++mStats.ProducedGuestDraws;
  mAccumulator.Append(std::move(plan));
}

Sm3dlPicaVulkanDrawPlan &Sm3dlPicaPresentationScheduler::CaptureInPlace() {
  ++mStats.ProducedGuestDraws;
  return mAccumulator.EmplaceDraw();
}

void Sm3dlPicaPresentationScheduler::Capture(
    Sm3dlPicaMemoryFillSubmission fill) {
  ++mStats.CapturedMemoryFills;
  mAccumulator.Append(std::move(fill));
}

void Sm3dlPicaPresentationScheduler::Capture(
    Sm3dlPicaDisplayTransferSubmission transfer) {
  ++mStats.CapturedDisplayTransfers;
  mAccumulator.Append(std::move(transfer));
}

std::optional<Sm3dlPicaVisualFrame> Sm3dlPicaPresentationScheduler::FinishFrame(
    const Sm3dlPicaDisplayTransferSubmission &topTransfer) {
  auto frame = mAccumulator.Finish(topTransfer);
  mStats.CompletedVisualFrames += frame.has_value() ? 1U : 0U;
  return frame;
}

std::vector<Sm3dlPicaVisualFrame> Sm3dlPicaPresentationScheduler::FinishFrames(
    const Sm3dlPicaDisplayTransferSubmission &topTransfer,
    std::span<const uint32_t> displayOutputs,
    std::span<const Sm3dlPicaViewportState> continuationViewports) {
  auto frames = mAccumulator.FinishFrames(topTransfer, displayOutputs,
                                          continuationViewports);
  mStats.CompletedVisualFrames += frames.size();
  mStats.SupersededVisualFrames += frames.empty() ? 0U : frames.size() - 1U;
  return frames;
}

void Sm3dlPicaPresentationScheduler::BeginPresentation(
    uint64_t presentationSerial) {
  if (mPresentationSerial == presentationSerial) {
    return;
  }
  mPresentationSerial = presentationSerial;
  for (auto& [targetNamespace, draws] : mExecutedDrawsThisPresentation) {
    draws.clear();
  }
}

bool Sm3dlPicaPresentationScheduler::ViewDependencyWork(
    Sm3dlPicaVisualFrameViewSample& output) {
  return mAccumulator.ViewDependencyWork(output);
}

bool Sm3dlPicaPresentationScheduler::ViewUnexecutedRawCopyWork(
    uint64_t targetCompletionId,
    Sm3dlPicaVisualFrameViewSample& output) {
  return mAccumulator.ViewUnexecutedRawCopyWork(targetCompletionId, output);
}

void Sm3dlPicaPresentationScheduler::CompleteDeferredDependencyWork() {
  mAccumulator.CompleteDependencyWork(/*executedOnGpu=*/false);
  ++mStats.DependencyFlushes;
}

Sm3dlPicaPresentationSchedulerState
Sm3dlPicaPresentationScheduler::CaptureState() const {
  return {mAccumulator.CaptureState(), mSnapshotCompletions};
}

bool Sm3dlPicaPresentationScheduler::RestoreState(
    Sm3dlPicaPresentationSchedulerState state) {
  if (!mAccumulator.RestoreState(std::move(state.Accumulator))) {
    return false;
  }
  mSnapshotCompletions = std::move(state.SnapshotCompletions);
  mUpperSnapshotTargets.clear();
  mLiveOnlyUpperSnapshotTargets.clear();
  mLatestNonPrimaryTransfers.clear();
  mPresentationSerial.reset();
  mExecutedDrawsThisPresentation.clear();
  return true;
}

template <typename Plan>
static BottomSkipDraw BottomSkipDrawOf(const Plan &plan) {
  const auto &framebuffer = plan.State.Framebuffer;
  const auto colorBytes = [](uint8_t format) -> uint32_t {
    return format == 0U ? 4U : (format == 1U ? 3U : 2U);
  };
  const auto depthBytes = [](uint8_t format) -> uint32_t {
    return format == 0U ? 2U : (format == 2U ? 3U : 4U);
  };
    BottomSkipDraw draw;
    draw.FramebufferWidth = framebuffer.Width;
    draw.FramebufferHeight = framebuffer.Height;
    const uint64_t pixels =
        static_cast<uint64_t>(framebuffer.Width) * framebuffer.Height;
    if (framebuffer.ColorPhysicalAddress != 0U)
      draw.Color = {framebuffer.ColorPhysicalAddress,
                    BottomSkipEnd(framebuffer.ColorPhysicalAddress,
                                  pixels * colorBytes(framebuffer.ColorFormat))};
    if (framebuffer.DepthPhysicalAddress != 0U)
      draw.Depth = {framebuffer.DepthPhysicalAddress,
                    BottomSkipEnd(framebuffer.DepthPhysicalAddress,
                                  pixels * depthBytes(framebuffer.DepthFormat))};
    for (size_t unit = 0; unit < draw.Textures.size(); ++unit) {
      const auto &texture = plan.State.Textures[unit];
      if (!texture.Enabled || texture.PhysicalAddress == 0U)
        continue;
      const auto bytes = Sm3dlPicaTextureMipChainByteSize(texture);
      draw.Textures[unit] = {
          texture.PhysicalAddress,
          BottomSkipEnd(texture.PhysicalAddress,
                        bytes.has_value()
                            ? *bytes
                            : static_cast<uint64_t>(texture.Width) *
                                  texture.Height * 4U)};
    }
  return draw;
}

// The transfer's output memory is sampled or rendered into by a draw of the
// sample (4 bytes per pixel bound, as PlanBottomSkip).
static bool TransferOutputRead(const Sm3dlPicaVisualFrameViewSample &sample,
                               const Sm3dlPicaDisplayTransferSubmission &transfer) {
  const uint64_t bytes =
      transfer.Transfer.TextureCopyBytes != 0U
          ? transfer.Transfer.TextureCopyBytes
          : static_cast<uint64_t>(transfer.Transfer.OutputSize & 0xFFFFU) *
                (transfer.Transfer.OutputSize >> 16U) * 4U;
  const BottomSkipRange out{
      transfer.OutputPhysicalAddress,
      BottomSkipEnd(transfer.OutputPhysicalAddress, bytes == 0U ? 1U : bytes)};
  for (const auto &view : sample.Draws) {
    const auto draw = BottomSkipDrawOf(*view.BasePlan);
    if (draw.Color.Overlaps(out) || draw.Depth.Overlaps(out))
      return true;
    for (const auto &texture : draw.Textures)
      if (texture.Overlaps(out))
        return true;
  }
  return false;
}

void Sm3dlPicaPresentationScheduler::PlanBottomSkip(
    const Sm3dlPicaVisualFrameViewSample &sample, uint64_t renderTargetNamespace,
    bool presentation) {
  mBottomSkip.Active = false;
  if (!mSkipBottomScreen || !presentation)
    return;
  mBottomSkipDraws.clear();
  bool anyBottom = false;
  bool anyOther = false;
  for (const auto &view : sample.Draws) {
    const auto &plan = *view.BasePlan;
    const auto &framebuffer = plan.State.Framebuffer;
    BottomSkipDraw draw = BottomSkipDrawOf(plan);
    if (IsBottomScreenFramebuffer(draw.FramebufferWidth,
                                  draw.FramebufferHeight)) {
      // Once read without its image (a later transfer out of it): drawn.
      if (mBottomSkipTracker.Unsafe(renderTargetNamespace,
                                    framebuffer.ColorPhysicalAddress)) {
        CountBottomSkip(BottomSkipReason::Unsafe);
        return;
      }
      anyBottom = true;
    } else {
      anyOther = true;
    }
    mBottomSkipDraws.push_back(draw);
  }
  const auto gate = mBottomSkipMenuGate.Observe(anyBottom && !anyOther);
  if (!anyBottom) {
    CountBottomSkip(BottomSkipReason::NoBottom);
    return;
  }
  if (gate != BottomSkipReason::Skipped) {
    ++mStats.BottomSkipRefusedSamples;
    CountBottomSkip(gate);
    return;
  }
  mBottomSkipFills.clear();
  for (const auto &fill : sample.MemoryFills)
    mBottomSkipFills.push_back(
        {fill.StartPhysicalAddress, fill.EndPhysicalAddress});
  const auto extent = [](uint32_t address, uint32_t size,
                         uint32_t textureCopyBytes) -> BottomSkipRange {
    // Display transfer: size = height << 16 | width; 4 bytes per pixel
    // bounds every format. TextureCopy: its byte count.
    const uint64_t bytes =
        textureCopyBytes != 0U
            ? textureCopyBytes
            : static_cast<uint64_t>(size & 0xFFFFU) * (size >> 16U) * 4U;
    return {address, BottomSkipEnd(address, bytes == 0U ? 1U : bytes)};
  };
  mBottomSkipTransfers.clear();
  bool topAmongTransfers = false;
  for (const auto &transfer : sample.DisplayTransfers) {
    topAmongTransfers =
        topAmongTransfers || SameTransfer(transfer, sample.TopTransfer);
    mBottomSkipTransfers.push_back(
        {extent(transfer.InputPhysicalAddress, transfer.Transfer.InputSize,
                transfer.Transfer.TextureCopyBytes),
         extent(transfer.OutputPhysicalAddress, transfer.Transfer.OutputSize,
                transfer.Transfer.TextureCopyBytes),
         SameTransfer(transfer, sample.TopTransfer)});
  }
  // Submitted apart when not among them (Execute): it must see it too.
  if (!topAmongTransfers) {
    const auto &top = sample.TopTransfer;
    mBottomSkipTransfers.push_back(
        {extent(top.InputPhysicalAddress, top.Transfer.InputSize,
                top.Transfer.TextureCopyBytes),
         extent(top.OutputPhysicalAddress, top.Transfer.OutputSize,
                top.Transfer.TextureCopyBytes),
         true});
  }
  PlanBottomScreenSkip(mBottomSkipDraws, mBottomSkipFills,
                       mBottomSkipTransfers, mBottomSkipScratch, mBottomSkip);
  if (!mBottomSkip.Active)
    ++mStats.BottomSkipRefusedSamples;
  CountBottomSkip(mBottomSkip.Reason);
}

void Sm3dlPicaPresentationScheduler::PlanDeadUpperSkip(
    const Sm3dlPicaVisualFrameViewSample &sample, bool presentation) {
  mDeadUpperSkip.Active = false;
  if (!presentation || sample.Draws.empty() ||
      sample.DisplayTransfers.empty() ||
      sample.TopTransfer.InputPhysicalAddress == 0U) {
    return;
  }
  const auto formatBpp = [](uint32_t fmt) -> uint64_t {
    return fmt == 0U ? 4U : (fmt == 1U ? 3U : (fmt <= 4U ? 2U : 4U));
  };
  const auto inputExtent = [&](uint32_t address, uint32_t size, uint32_t flags,
                               uint32_t textureCopyBytes) -> BottomSkipRange {
    if (address == 0U) return {};
    const uint64_t bpp = formatBpp((flags >> 8U) & 7U);
    const uint64_t bytes =
        textureCopyBytes != 0U
            ? textureCopyBytes
            : static_cast<uint64_t>(size & 0xFFFFU) * (size >> 16U) * bpp;
    return {address, BottomSkipEnd(address, bytes == 0U ? 1U : bytes)};
  };
  const auto outputExtent = [&](uint32_t address, uint32_t size, uint32_t flags,
                                uint32_t textureCopyBytes) -> BottomSkipRange {
    if (address == 0U) return {};
    const uint32_t scaling = (flags >> 24U) & 3U;
    const uint32_t hShift = scaling != 0U ? 1U : 0U;
    const uint32_t vShift = scaling == 2U ? 1U : 0U;
    const uint32_t outW = (size & 0xFFFFU) >> hShift;
    const uint32_t outH = (size >> 16U) >> vShift;
    const uint64_t bpp = formatBpp((flags >> 12U) & 7U);
    const uint64_t bytes =
        textureCopyBytes != 0U
            ? textureCopyBytes
            : static_cast<uint64_t>(outW) * outH * bpp;
    return {address, BottomSkipEnd(address, bytes == 0U ? 1U : bytes)};
  };
  mDeadUpperTransfers.clear();
  mDeadUpperTransfers.reserve(sample.DisplayTransfers.size() + 1U);
  bool hasUnpresentedUpper = false;
  bool topAmongTransfers = false;
  bool hasPrimaryUpperInTransfers = false;
  bool hasAnyUpperLcdInTransfers = false;
  for (const auto &transfer : sample.DisplayTransfers) {
    const bool isTop = SameTransfer(transfer, sample.TopTransfer);
    topAmongTransfers = topAmongTransfers || isTop;
    const bool dontSwizzle = (transfer.Transfer.Flags & 0x20U) != 0U;
    const uint32_t scaling = (transfer.Transfer.Flags >> 24U) & 3U;
    const uint32_t hShift = scaling != 0U ? 1U : 0U;
    const uint32_t vShift = scaling == 2U ? 1U : 0U;
    const uint32_t outW = (transfer.Transfer.OutputSize & 0xFFFFU) >> hShift;
    const uint32_t outH = (transfer.Transfer.OutputSize >> 16U) >> vShift;
    const bool isRaw = transfer.Transfer.TextureCopyBytes != 0U;
    const bool isUpperLcd =
        !isRaw && !dontSwizzle && scaling <= 2U &&
        (outW == 240U || outW == 256U) && (outH == 400U || outH == 416U);
    const bool isLowerLcd =
        !isRaw && !dontSwizzle && scaling <= 1U &&
        (outW == 240U || outW == 256U) && outH > 0U && outH <= 320U;
    if (isUpperLcd) {
      hasAnyUpperLcdInTransfers = true;
      if (transfer.InputPhysicalAddress ==
          sample.TopTransfer.InputPhysicalAddress) {
        hasPrimaryUpperInTransfers = true;
      } else if (!isTop) {
        hasUnpresentedUpper = true;
      }
    }
    DeadUpperTransfer rec{};
    rec.CompletionId = transfer.CompletionId;
    rec.AfterDrawSubmissionId = transfer.AfterDrawSubmissionId;
    rec.Input = inputExtent(transfer.InputPhysicalAddress,
                            transfer.Transfer.InputSize,
                            transfer.Transfer.Flags,
                            transfer.Transfer.TextureCopyBytes);
    rec.Output = outputExtent(transfer.OutputPhysicalAddress,
                              transfer.Transfer.OutputSize,
                              transfer.Transfer.Flags,
                              transfer.Transfer.TextureCopyBytes);
    for (const auto &ref : transfer.InputCopyReferences) {
      bool dup = false;
      for (uint8_t k = 0U; k < rec.InputCopyRefCount; ++k) {
        if (rec.InputCopyRefIds[k] == ref.CompletionId) {
          dup = true;
          break;
        }
      }
      if (dup) continue;
      if (rec.InputCopyRefCount < rec.InputCopyRefIds.size()) {
        rec.InputCopyRefIds[rec.InputCopyRefCount++] = ref.CompletionId;
      } else {
        rec.InputCopyRefOverflow = true;
      }
    }
    rec.IsTop = isTop;
    rec.IsUpperLcd = isUpperLcd;
    rec.IsLowerLcd = isLowerLcd;
    rec.IsRawCopy = isRaw;
    rec.MaterializeGuest = false;
    mDeadUpperTransfers.push_back(rec);
  }
  if (!hasUnpresentedUpper) {
    bool hasSecondaryUpperDraw = false;
    for (const auto &view : sample.Draws) {
      const auto &fb = view.BasePlan->State.Framebuffer;
      if (IsUpperScreenFramebufferDims(fb.Width, fb.Height) &&
          fb.ColorPhysicalAddress != 0U &&
          fb.ColorPhysicalAddress != sample.TopTransfer.InputPhysicalAddress) {
        hasSecondaryUpperDraw = true;
        break;
      }
    }
    if (!hasSecondaryUpperDraw) {
      return;
    }
  }
  if (!topAmongTransfers && !hasPrimaryUpperInTransfers) {
    if (hasAnyUpperLcdInTransfers) {
      // Sample has current-frame upper LCD transfers from a different address
      // than a stale TopTransfer; do not guess which eye is primary.
      return;
    }
    const auto &top = sample.TopTransfer;
    DeadUpperTransfer rec{};
    rec.CompletionId = top.CompletionId;
    rec.AfterDrawSubmissionId = top.AfterDrawSubmissionId;
    if (!sample.Draws.empty() &&
        rec.AfterDrawSubmissionId < sample.Draws.front().BasePlan->SubmissionId) {
      rec.AfterDrawSubmissionId = sample.Draws.back().BasePlan->SubmissionId;
    }
    rec.Input = inputExtent(top.InputPhysicalAddress, top.Transfer.InputSize,
                            top.Transfer.Flags, top.Transfer.TextureCopyBytes);
    rec.Output = outputExtent(top.OutputPhysicalAddress, top.Transfer.OutputSize,
                              top.Transfer.Flags, top.Transfer.TextureCopyBytes);
    rec.IsTop = true;
    rec.IsUpperLcd = true;
    mDeadUpperTransfers.push_back(rec);
  }
  mDeadUpperDraws.clear();
  mDeadUpperDraws.reserve(sample.Draws.size());
  for (const auto &view : sample.Draws) {
    const auto &plan = *view.BasePlan;
    const BottomSkipDraw base = BottomSkipDrawOf(plan);
    DeadUpperDraw rec{};
    rec.SubmissionId = plan.SubmissionId;
    rec.FramebufferWidth = base.FramebufferWidth;
    rec.FramebufferHeight = base.FramebufferHeight;
    rec.Color = base.Color;
    rec.Depth = base.Depth;
    rec.Textures = base.Textures;
    uint8_t copyTexMask = 0U;
    for (const auto &tex : plan.Textures) {
      if (!tex.CopyReferences.empty()) {
        bool overflowed = false;
        for (const auto &ref : tex.CopyReferences) {
          bool dup = false;
          for (uint8_t k = 0U; k < rec.CopyRefCount; ++k) {
            if (rec.CopyRefIds[k] == ref.CompletionId) {
              dup = true;
              break;
            }
          }
          if (dup) continue;
          if (rec.CopyRefCount < rec.CopyRefIds.size()) {
            rec.CopyRefIds[rec.CopyRefCount++] = ref.CompletionId;
          } else {
            overflowed = true;
          }
        }
        if (!overflowed && tex.Slot < 3U) {
          copyTexMask |= static_cast<uint8_t>(1U << tex.Slot);
        }
      }
    }
    for (uint8_t u = 0U; u < 3U; ++u) {
      if (!rec.Textures[u].Empty() && (copyTexMask & (1U << u)) == 0U) {
        rec.PlainTextureMask |= static_cast<uint8_t>(1U << u);
      }
    }
    const auto &fb = plan.State.Framebuffer;
    const auto &om = plan.State.OutputMerger;
    const auto &vp = plan.State.Viewport;
    const auto &sc = plan.State.Scissor;
    const bool activeStencil =
        om.Stencil.Enabled &&
        !(om.Stencil.Compare == Sm3dlPicaCompareFunction::Always &&
          om.Stencil.Fail == Sm3dlPicaStencilAction::Keep &&
          om.Stencil.DepthFail == Sm3dlPicaStencilAction::Keep &&
          om.Stencil.Pass == Sm3dlPicaStencilAction::Keep);
    rec.ReadsDepth =
        (om.Depth.TestEnabled &&
         om.Depth.Compare != Sm3dlPicaCompareFunction::Always) ||
        activeStencil;
    rec.WritesDepth =
        fb.DepthStencilWriteEnabled &&
        (om.Depth.WriteEnabled ||
         (om.Stencil.Enabled && om.Stencil.WriteMask != 0U &&
          !(om.Stencil.Fail == Sm3dlPicaStencilAction::Keep &&
            om.Stencil.DepthFail == Sm3dlPicaStencilAction::Keep &&
            om.Stencil.Pass == Sm3dlPicaStencilAction::Keep)));
    const bool hasPostProcessTex = [&]() noexcept {
      if (rec.CopyRefCount > 0U) {
        return true;
      }
      for (size_t u = 0U; u < rec.Textures.size(); ++u) {
        if (rec.Textures[u].Empty()) continue;
        const auto &texState = plan.State.Textures[u];
        if ((texState.Width >= 240U && texState.Height >= 256U) ||
            (texState.Width >= 256U && texState.Height >= 240U)) {
          return true;
        }
      }
      return false;
    }();
    const bool effectiveDepthWrite =
        fb.DepthStencilWriteEnabled && om.Depth.TestEnabled && om.Depth.WriteEnabled;
    if (hasPostProcessTex && plan.VertexCount >= 3U &&
        plan.VertexCount <= 6U && fb.ColorWriteEnabled &&
        (om.ColorWriteMask & 0x7U) == 0x7U && !rec.ReadsDepth &&
        (rec.CopyRefCount > 0U || !effectiveDepthWrite)) {
      // Allow active 240x400 / 480x400 full-screen quads inside padded
      // 256x400 / 256x416 / 256x512 / 512x400 upper framebuffers.
      const uint32_t activeW =
          (fb.Width == 256U) ? 240U : ((fb.Width == 512U) ? 480U : fb.Width);
      const uint32_t activeH =
          (fb.Height == 416U || fb.Height == 512U) ? 400U : fb.Height;
      const bool fullViewport =
          vp.CornerX <= 0 && vp.CornerY <= 0 &&
          static_cast<float>(vp.CornerX) + vp.HalfWidth * 2.0F >=
              static_cast<float>(activeW) - 0.5F &&
          static_cast<float>(vp.CornerY) + vp.HalfHeight * 2.0F >=
              static_cast<float>(activeH) - 0.5F;
      const bool fullScissor =
          sc.Mode == Sm3dlPicaScissorMode::Disabled ||
          (sc.Mode == Sm3dlPicaScissorMode::Include && sc.X1 == 0U &&
           sc.Y1 == 0U &&
           static_cast<uint32_t>(sc.X2) + 1U >= activeW &&
           static_cast<uint32_t>(sc.Y2) + 1U >= activeH);
      const bool srcIgnoresDestColor =
          om.Blend.SourceColor != Sm3dlPicaBlendFactor::DestinationColor &&
          om.Blend.SourceColor != Sm3dlPicaBlendFactor::OneMinusDestinationColor &&
          om.Blend.SourceColor != Sm3dlPicaBlendFactor::DestinationAlpha &&
          om.Blend.SourceColor != Sm3dlPicaBlendFactor::OneMinusDestinationAlpha &&
          om.Blend.SourceColor != Sm3dlPicaBlendFactor::SourceAlphaSaturate;
      const bool opaqueColor =
          !om.Blend.Enabled
              ? (om.LogicOperation == Sm3dlPicaLogicOperation::Copy ||
                 om.LogicOperation == Sm3dlPicaLogicOperation::CopyInverted ||
                 om.LogicOperation == Sm3dlPicaLogicOperation::Clear ||
                 om.LogicOperation == Sm3dlPicaLogicOperation::Set)
              : ((om.Blend.ColorEquation == Sm3dlPicaBlendEquation::Add ||
                  om.Blend.ColorEquation == Sm3dlPicaBlendEquation::Subtract) &&
                 om.Blend.DestinationColor == Sm3dlPicaBlendFactor::Zero &&
                 srcIgnoresDestColor);
      if (fullViewport && fullScissor && opaqueColor) {
        const auto alphaTest = DecodeSm3dlPicaAlphaTest(
            plan.FragmentShader.Uniforms.FragmentControl[1]);
        // PICA alpha compare function 1 is ALWAYS (never discards).
        const bool noDiscardFromState =
            om.FragmentOperationMode == 0U &&
            (!alphaTest.Enabled || alphaTest.Compare == 1U);
        if (noDiscardFromState) {
          rec.IsFullColorOverwrite = true;
        } else if (plan.FragmentShader.PrewarmedDkshKey != 0U) {
          if ((plan.FragmentShader.PrewarmedStageFlags &
               Fast::Deko3d::kShaderStageFlagNoDiscard) != 0U) {
            rec.IsFullColorOverwrite = true;
          }
        } else {
          const std::string_view fragText = plan.ResolvedFragmentShaderSource();
          if (!fragText.empty() &&
              fragText.find("discard") == std::string_view::npos) {
            rec.IsFullColorOverwrite = true;
          }
        }
      }
    }
    mDeadUpperDraws.push_back(rec);
  }
  mDeadUpperFills.clear();
  mDeadUpperFills.reserve(sample.MemoryFills.size());
  for (const auto &fill : sample.MemoryFills) {
    mDeadUpperFills.push_back(
        {fill.BeforeDrawSubmissionId,
         {fill.StartPhysicalAddress, fill.EndPhysicalAddress}});
  }
  PlanDeadUpperTargetSkip(mDeadUpperDraws, mDeadUpperFills,
                          mDeadUpperTransfers,
                          sample.TopTransfer.InputPhysicalAddress,
                          mBottomDisplayTransferNeeded, mDeadUpperSkip,
                          mDeadUpperSkippedCompletions.data(),
                          mDeadUpperSkippedCount);
}

namespace {

// config/sky_last (SM3DL_SKY_LAST=1 on the desktop), turned by the
// comparison cycle's "sky" variant (fast/backends/pica_ab_cycle.h).
bool SkyLastEnabled() {
  static const bool configured = [] {
#if defined(__SWITCH__)
    if (std::FILE *file = std::fopen(StarboardCtr::GetTitleIdentity().SwitchConfigPath("sky_last").c_str(), "rb")) {
      const int first = std::fgetc(file);
      std::fclose(file);
      return first != '0';
    }
    return false;
#else
    const char *value = std::getenv("SM3DL_SKY_LAST");
    return value != nullptr && value[0] == '1';
#endif
  }();
  return configured != Fast::PicaAbCycle::Toggled(Fast::PicaAbCycle::kSkyLast);
}

// The draw's colour does not depend on what is under it: no blend, or the
// factors One/Zero with an equation that uses them (Add or Subtract). With
// Minimum or Maximum the factors are ignored and the result depends on the
// destination; such draws (with One/Zero factors) are in the last castle, and
// counting them as opaque changed a few pixels at wall seams there with the
// depth-only pass (2026-11-29).
bool OpaqueBlend(const Sm3dlPicaBlendState &blend) {
  const auto plainEquation = [](Sm3dlPicaBlendEquation equation) {
    return equation == Sm3dlPicaBlendEquation::Add || equation == Sm3dlPicaBlendEquation::Subtract;
  };
  return !blend.Enabled ||
         (blend.SourceColor == Sm3dlPicaBlendFactor::One &&
          blend.DestinationColor == Sm3dlPicaBlendFactor::Zero &&
          blend.SourceAlpha == Sm3dlPicaBlendFactor::One &&
          blend.DestinationAlpha == Sm3dlPicaBlendFactor::Zero &&
          plainEquation(blend.ColorEquation) && plainEquation(blend.AlphaEquation));
}

// The game draws the sky first: an opaque dome that tests and writes depth
// (draw A), in most levels followed by a second, blended layer that tests
// depth and does not write it (draw B). Together they shade one to two
// screens per picture, and the level drawn after them covers most of that
// (World 1-1's start: 12% of the picture shows sky). Issued after the run of
// opaque depth-writing draws that follows them, the GPU's depth test drops
// the covered part before shading.
//
// Exactness: A and the draws of the run all test (same comparison) and
// write depth and replace the colour, so their order does not change the
// result. B is assumed to lie behind the level's opaque geometry, like A; a
// surface between B and A would get B blended over it. That is why this is
// a switch and not the default.
//
// Conditions: A is the first draw into the picture's target, has at most
// 512 vertices and no stencil test; no memory fill or display transfer
// falls between A and the end of the run.
template <typename Skip>
void PlanSkyLast(const Sm3dlPicaVisualFrameViewSample &sample, Skip skip,
                 std::vector<uint32_t> &order) {
  const auto &draws = sample.Draws;
  const uint32_t target = sample.TopTransfer.InputPhysicalAddress;
  size_t a = draws.size();
  for (size_t index = 0; index < draws.size(); ++index) {
    if (skip(index) || draws[index].BasePlan == nullptr) continue;
    if (draws[index].BasePlan->State.Framebuffer.ColorPhysicalAddress == target) {
      a = index;
      break;
    }
  }
  if (a >= draws.size()) return;
  const auto &planA = *draws[a].BasePlan;
  const auto &mergerA = planA.State.OutputMerger;
  if (!mergerA.Depth.TestEnabled || !mergerA.Depth.WriteEnabled ||
      (mergerA.Depth.Compare != Sm3dlPicaCompareFunction::Less &&
       mergerA.Depth.Compare != Sm3dlPicaCompareFunction::LessOrEqual) ||
      !OpaqueBlend(mergerA.Blend) || mergerA.Stencil.Enabled ||
      mergerA.FragmentOperationMode != 0U || planA.VertexCount > 512U) {
    return;
  }
  // The first fill or transfer after A ends what may be reordered.
  uint64_t limit = std::numeric_limits<uint64_t>::max();
  for (const auto &fill : sample.MemoryFills) {
    if (fill.BeforeDrawSubmissionId > planA.SubmissionId)
      limit = std::min<uint64_t>(limit, fill.BeforeDrawSubmissionId);
  }
  for (const auto &transfer : sample.DisplayTransfers) {
    if (transfer.AfterDrawSubmissionId >= planA.SubmissionId)
      limit = std::min<uint64_t>(limit, transfer.AfterDrawSubmissionId);
  }
  const auto sameTarget = [&](const Sm3dlPicaVulkanDrawPlan &plan) {
    const auto &fb = plan.State.Framebuffer;
    const auto &fbA = planA.State.Framebuffer;
    return fb.ColorPhysicalAddress == fbA.ColorPhysicalAddress &&
           fb.DepthPhysicalAddress == fbA.DepthPhysicalAddress &&
           plan.SubmissionId < limit;
  };
  size_t next = a + 1U;
  while (next < draws.size() && skip(next)) ++next;
  size_t b = draws.size();
  if (next < draws.size() && draws[next].BasePlan != nullptr) {
    const auto &planB = *draws[next].BasePlan;
    const auto &mergerB = planB.State.OutputMerger;
    if (sameTarget(planB) && mergerB.Depth.TestEnabled && !mergerB.Depth.WriteEnabled &&
        mergerB.Depth.Compare == mergerA.Depth.Compare && mergerB.Blend.Enabled &&
        !OpaqueBlend(mergerB.Blend) && !mergerB.Stencil.Enabled &&
        mergerB.FragmentOperationMode == 0U && planB.VertexCount <= 512U) {
      b = next;
      ++next;
    }
  }
  // Without the blended second layer the first draw is not known to be a
  // sky: in two indoor courses moving it cost 5% more fragments. (Desktop:
  // SM3DL_SKY_LAST_ANY=1 moves a lone first draw as well.)
  static const bool anyFirstDraw = [] {
    const char *value = std::getenv("SM3DL_SKY_LAST_ANY");
    return value != nullptr && value[0] == '1';
  }();
  if (b >= draws.size() && !anyFirstDraw) return;
  // The run of opaque depth-writing draws.
  size_t end = next;
  size_t runLength = 0;
  for (; end < draws.size(); ++end) {
    if (skip(end)) continue;
    if (draws[end].BasePlan == nullptr) break;
    const auto &plan = *draws[end].BasePlan;
    const auto &merger = plan.State.OutputMerger;
    if (!sameTarget(plan) || !merger.Depth.TestEnabled || !merger.Depth.WriteEnabled ||
        merger.Depth.Compare != mergerA.Depth.Compare || !OpaqueBlend(merger.Blend) ||
        merger.Stencil.Enabled || merger.FragmentOperationMode != 0U) {
      break;
    }
    ++runLength;
  }
  if (runLength == 0U) return;
  // order: [0, a) [next, end) a (b) [end, size)
  size_t position = a;
  for (size_t index = next; index < end; ++index) order[position++] = static_cast<uint32_t>(index);
  order[position++] = static_cast<uint32_t>(a);
  if (b < draws.size()) order[position++] = static_cast<uint32_t>(b);
  // Skipped draws between a and next keep a slot each.
  for (size_t index = a + 1U; index < next; ++index) {
    if (index != b) order[position++] = static_cast<uint32_t>(index);
  }
}

// config/depth_prepass: "0" off, "auto" (or anything starting with 'a')
// chosen per scene by the GPU time the console measures (GpuVariantTuner),
// other content on. Without the file: auto. Desktop SM3DL_DEPTH_PREPASS:
// "1" on, "a" auto, otherwise off. The comparison cycle's "prepass" variant
// and the settings menu turn it around: off becomes on, on and auto off.
enum class DepthPrepassMode : uint8_t { Off, On, Auto };
DepthPrepassMode ConfiguredDepthPrepassMode() {
  static const DepthPrepassMode mode = [] {
#if defined(__SWITCH__)
    if (std::FILE *file = std::fopen(StarboardCtr::GetTitleIdentity().SwitchConfigPath("depth_prepass").c_str(), "rb")) {
      const int first = std::fgetc(file);
      std::fclose(file);
      if (first == '0') return DepthPrepassMode::Off;
      if (first == 'a' || first == 'A') return DepthPrepassMode::Auto;
      return DepthPrepassMode::On;
    }
    return StarboardCtr::GetTitleHooks().DefaultDepthPrepassOff
               ? DepthPrepassMode::Off
               : DepthPrepassMode::Auto;
#else
    const char *value = std::getenv("SM3DL_DEPTH_PREPASS");
    if (value == nullptr) return DepthPrepassMode::Off;
    if (value[0] == '1') return DepthPrepassMode::On;
    if (value[0] == 'a') return DepthPrepassMode::Auto;
    return DepthPrepassMode::Off;
#endif
  }();
  return mode;
}

GpuVariantTuner &DepthPrepassTuner() {
  static GpuVariantTuner tuner([] {
    GpuVariantTuner::Config cfg;
    // Require a clear >= 6% GPU win before doubling vertex draws with a depth
    // prepass (hardware logs showed 10.82 vs 10.72 ms noise trips causing
    // 19-22 ms spikes), abort hurting trials in 2 frames, and drop a held
    // prepass immediately if a vertex-heavy cutscene/boss spikes >= 14.5 ms.
    cfg.MinGain = 0.06;
    cfg.TrialPictures = 12U;
    cfg.TrialAbortRegressFraction = 0.12;
    cfg.HoldBSpikeMs = 14.5;
    return cfg;
  }());
  return tuner;
}

// Whether the last presented picture was drawn with depth-only copies (the
// tag its GPU time comes back with). Render thread.
std::atomic<bool> gLastPictureUsedDepthPrepass{false};
// Whether the last presented picture contained any 3D / depth-tested draws
// (false on pure 2D loading cards / splash screens so DRS and depth_prepass=auto
// freeze instead of ramping up right before a heavy 3D scene reveal).
std::atomic<bool> gLastPictureHad3dDraws{false};

#if defined(__SWITCH__)
// Suppress DepthPrepassTuner observations while shader compilation or
// compile-skipped draws are in flight (covering the 2-3 frame GPU timestamp
// lag plus margin) so compile stalls never poison the prepass benchmark.
constexpr uint32_t kDepthPrepassCompileCooldownPictures = 6U;
std::atomic<uint32_t> gDepthPrepassCompileCooldownPictures{0U};
std::atomic<uint64_t> gLastObservedShaderCompileEvents{0U};
#endif

// The settings menu's choice for this run (-1: none; else a DepthPrepassMode).
// The menu's row has three values (auto, off, on), which one cycle bit cannot
// express, so the row sets the mode itself; the comparison cycle then leaves
// the pass alone.
std::atomic<int> gDepthPrepassMenuMode{-1};
std::atomic<bool> gDepthPrepassSamplingSuppressed{false};

// Once per presented picture.
bool DepthPrepassEnabled() {
  const int menu = gDepthPrepassMenuMode.load(std::memory_order_relaxed);
  const DepthPrepassMode mode = menu >= 0 ? static_cast<DepthPrepassMode>(menu) : ConfiguredDepthPrepassMode();
  if (menu < 0 && Fast::PicaAbCycle::Toggled(Fast::PicaAbCycle::kDepthPrepass)) return mode == DepthPrepassMode::Off;
  if (mode == DepthPrepassMode::On) return true;
  if (mode == DepthPrepassMode::Off) return false;
  if (gDepthPrepassSamplingSuppressed.load(std::memory_order_relaxed)) {
    return DepthPrepassTuner().HeldVariant();
  }
  return DepthPrepassTuner().NextPicture();
}

// Depth-only pass of the opaque geometry. Before the first draw into the
// picture's target, every eligible draw is issued once with colour writes
// off, a fragment program without outputs and its depth pushed back by a few
// depth units (PicaDrawView::DepthOnly); then the picture's draws run in
// their own order, unchanged. The GPU's depth test then drops, before
// shading, every fragment that a later opaque surface covers (the sky behind
// the level, hidden parts of the level).
//
// Why the picture stays the same (the depth compare is Less or LessOrEqual):
// - an eligible draw's own fragments are nearer than its pushed-back copy, so
//   it still passes where it passed before and writes its true depth and
//   colour;
// - a fragment the pass rejects lies behind (or within the push of) an
//   eligible surface at that pixel. If it comes after that surface, it failed
//   against the surface's true depth before as well. If it comes before it,
//   the opaque surface replaced its colour (all channels, no blend, no
//   discard) and its depth (the surface passes there) later anyway;
// - only draws before the first draw that tests stencil take part: when that
//   draw runs (shadow volumes count depth failures), the depth buffer holds
//   exactly the values it held without the pass.
//
// One assumption (reviewed 2026-12-01): no eligible surface lies behind a
// see-through draw that writes depth and was issued before it (a solid object
// drawn after, and under, depth-writing water). There the game itself would
// drop the object, and with the pass a fragment farther than the object's copy
// would be dropped too, so the see-through draw would blend over what was
// behind that fragment. Ending the pass at the first see-through depth writer
// was tried: pictures identical with and without it (World 1-1, 3-2, 6-1, the
// last castle, Special 2-1; 207 pairs), while it took 74% of the copies in
// World 6-1 and 59% in the last castle (the blended sky layer writes depth),
// so the pass keeps its full range.
//
// Eligible: same colour and depth target as the first draw, before the first
// memory fill or display transfer that follows it, depth test Less or
// LessOrEqual with depth write, no stencil test, colour mask RGBA, no blend
// (or One/Zero) and logic op Copy, no alpha test, fragment operation mode 0,
// and a fragment text without discard and without a depth write of its own.
template <typename Skip, typename Plain>
size_t PlanDepthPrepass(const Sm3dlPicaVisualFrameViewSample &sample, Skip skip, Plain plain,
                        std::vector<uint32_t> &prepass) {
  prepass.clear();
  const auto &draws = sample.Draws;
  const uint32_t target = sample.TopTransfer.InputPhysicalAddress;
  size_t first = draws.size();
  for (size_t index = 0; index < draws.size(); ++index) {
    if (skip(index) || draws[index].BasePlan == nullptr) continue;
    if (draws[index].BasePlan->State.Framebuffer.ColorPhysicalAddress == target) {
      first = index;
      break;
    }
  }
  if (first >= draws.size()) return draws.size();
  const auto &planA = *draws[first].BasePlan;
  uint64_t limit = std::numeric_limits<uint64_t>::max();
  for (const auto &fill : sample.MemoryFills) {
    if (fill.BeforeDrawSubmissionId > planA.SubmissionId)
      limit = std::min<uint64_t>(limit, fill.BeforeDrawSubmissionId);
  }
  for (const auto &transfer : sample.DisplayTransfers) {
    if (transfer.AfterDrawSubmissionId >= planA.SubmissionId)
      limit = std::min<uint64_t>(limit, transfer.AfterDrawSubmissionId);
  }
  // Advance past leading unconditional full-screen clear/sky draws (depth write
  // with compare Always, and either no stencil or stencil compare Always) so
  // titles that clear depth+stencil via a sky quad instead of a memory fill
  // place the depth prepass right after the clear quad rather than aborting at
  // draw 0.
  while (first < draws.size()) {
    if (skip(first) || draws[first].BasePlan == nullptr) {
      ++first;
      continue;
    }
    const auto &plan = *draws[first].BasePlan;
    if (plan.SubmissionId >= limit) break;
    const auto &fb = plan.State.Framebuffer;
    const auto &merger = plan.State.OutputMerger;
    if (fb.ColorPhysicalAddress != planA.State.Framebuffer.ColorPhysicalAddress ||
        fb.DepthPhysicalAddress != planA.State.Framebuffer.DepthPhysicalAddress) {
      ++first;
      continue;
    }
    const bool unconditionalClear =
        merger.Depth.WriteEnabled &&
        (!merger.Depth.TestEnabled || merger.Depth.Compare == Sm3dlPicaCompareFunction::Always) &&
        (!merger.Stencil.Enabled || merger.Stencil.Compare == Sm3dlPicaCompareFunction::Always);
    if (!unconditionalClear) break;
    ++first;
  }
  if (first >= draws.size()) return draws.size();
  for (size_t index = first; index < draws.size(); ++index) {
    if (draws[index].BasePlan == nullptr) break;
    const auto &plan = *draws[index].BasePlan;
    if (plan.SubmissionId >= limit || plan.State.OutputMerger.Stencil.Enabled) break;
    if (skip(index)) continue;
    const auto &fb = plan.State.Framebuffer;
    const auto &merger = plan.State.OutputMerger;
    if (fb.ColorPhysicalAddress != planA.State.Framebuffer.ColorPhysicalAddress ||
        fb.DepthPhysicalAddress != planA.State.Framebuffer.DepthPhysicalAddress) {
      continue;
    }
    if (plan.Composition.Layer == Sm3dlPicaCompositionLayer::Atmosphere) {
      continue;
    }
    const auto alphaTest =
        DecodeSm3dlPicaAlphaTest(plan.FragmentShader.Uniforms.FragmentControl[1]);
    const bool effectiveAlphaTest = alphaTest.Enabled && alphaTest.Compare != 1U;
    if (!merger.Depth.TestEnabled || !merger.Depth.WriteEnabled ||
        (merger.Depth.Compare != Sm3dlPicaCompareFunction::Less &&
         merger.Depth.Compare != Sm3dlPicaCompareFunction::LessOrEqual) ||
        !OpaqueBlend(merger.Blend) || merger.ColorWriteMask != 0xFU ||
        (!merger.Blend.Enabled && merger.LogicOperation != Sm3dlPicaLogicOperation::Copy) ||
        merger.FragmentOperationMode != 0U ||
        effectiveAlphaTest ||
        !plain(plan)) {
      continue;
    }
    prepass.push_back(static_cast<uint32_t>(index));
  }
  // Depth-only prepass writes only min(z) with colour writes disabled, no
  // stencil, and one shared empty fragment shader, so draw order produces the
  // exact same depth buffer. Grouping by (VertexShader, GeometryIdentity) cuts
  // redundant shader, vertex-layout, and VBO/IBO binds across wide scenes.
  if (prepass.size() > 1U) {
    std::stable_sort(prepass.begin(), prepass.end(),
                     [&](uint32_t lhsIdx, uint32_t rhsIdx) noexcept {
                       const auto &lhs = *draws[lhsIdx].BasePlan;
                       const auto &rhs = *draws[rhsIdx].BasePlan;
                       if (lhs.VertexShader.StateKey != rhs.VertexShader.StateKey) {
                         return lhs.VertexShader.StateKey < rhs.VertexShader.StateKey;
                       }
                       return lhs.GeometryIdentity < rhs.GeometryIdentity;
                     });
  }
#if !defined(__SWITCH__)
  // SM3DL_DEPTH_PREPASS_RANGE=from:to (desktop bisection): only the
  // eligible draws with ordinal in [from, to) take part.
  static const std::pair<size_t, size_t> range = [] {
    const char *value = std::getenv("SM3DL_DEPTH_PREPASS_RANGE");
    if (value == nullptr) return std::pair<size_t, size_t>{0U, SIZE_MAX};
    char *end = nullptr;
    const size_t from = std::strtoull(value, &end, 10);
    const size_t to = (end != nullptr && *end == ':') ? std::strtoull(end + 1, nullptr, 10) : SIZE_MAX;
    return std::pair<size_t, size_t>{from, to};
  }();
  if (range.first != 0U || range.second != SIZE_MAX) {
    std::vector<uint32_t> kept;
    for (size_t ordinal = range.first; ordinal < std::min(range.second, prepass.size()); ++ordinal)
      kept.push_back(prepass[ordinal]);
    prepass.swap(kept);
    // With a range: each kept draw's state on stderr (bisection).
    for (const uint32_t index : prepass) {
      const auto &plan = *draws[index].BasePlan;
      const auto &merger = plan.State.OutputMerger;
      std::fprintf(stderr,
                   "SM3DL_DEPTH_PREPASS_DRAW submission=%llu index=%u vertices=%u indexed=%d vkey=%016llx "
                   "fkey=%016llx compare=%d blend=%d src=%d dst=%d cull=%d viewport=%gx%g first=%zu\n",
                   static_cast<unsigned long long>(plan.SubmissionId), index, plan.VertexCount,
                   plan.Indexed ? 1 : 0, static_cast<unsigned long long>(plan.VertexShader.StateKey),
                   static_cast<unsigned long long>(plan.FragmentShader.StateKey),
                   static_cast<int>(merger.Depth.Compare), merger.Blend.Enabled ? 1 : 0,
                   static_cast<int>(merger.Blend.SourceColor), static_cast<int>(merger.Blend.DestinationColor),
                   static_cast<int>(plan.State.CullMode), double(plan.State.Viewport.HalfWidth) * 2.0,
                   double(plan.State.Viewport.HalfHeight) * 2.0, first);
    }
  }
#endif
  return first;
}

} // namespace

bool Sm3dlPicaPresentationScheduler::Execute(
    Sm3dl::Renderer::PicaRenderBackend &backend,
    const Sm3dlPicaVisualFrameViewSample &sample,
    uint64_t renderTargetNamespace, Sm3dlPicaPresentationExecutionKind kind,
    bool present, std::string *error) {
  OptionalTimer executeTimer(mTimings.Enabled, mTimings.ExecuteSeconds);
  if (!mPresentationSerial.has_value()) {
    SetError(error, "PICA presentation execution began without a host frame");
    return false;
  }
  if (sample.Draws.empty() && sample.DisplayTransfers.empty() &&
      kind == Sm3dlPicaPresentationExecutionKind::DependencyFlush) {
    SetError(error, "PICA presentation sample is incomplete");
    return false;
  }

  {
    OptionalTimer validationTimer(mTimings.Enabled,
                                  mTimings.ValidationSeconds);
    auto &executedDraws =
        mExecutedDrawsThisPresentation[renderTargetNamespace];
    const size_t priorCount = executedDraws.size();
    const uint64_t priorMax =
        priorCount > 0U ? executedDraws[priorCount - 1U] : 0U;
    if (executedDraws.capacity() < priorCount + sample.Draws.size()) {
      executedDraws.reserve(
          std::max(priorCount + sample.Draws.size(), size_t{256U}));
    }
    const auto rejectDuplicate = [&] {
      executedDraws.resize(priorCount);
      ++mStats.DuplicateDrawAttempts;
      SetError(error,
               "PICA draw would execute more than once in one presentation");
      return false;
    };
    bool newDrawsSortedStrict = true;
    bool allAfterPrior = true;
    uint64_t prevNewId = 0U;
    bool haveNewId = false;
    for (const auto &draw : sample.Draws) {
      if (draw.BasePlan == nullptr) {
        return rejectDuplicate();
      }
      const uint64_t id = draw.BasePlan->SubmissionId;
      if (haveNewId && id <= prevNewId) {
        if (id == prevNewId) {
          return rejectDuplicate();
        }
        newDrawsSortedStrict = false;
      }
      if (priorCount > 0U && id <= priorMax) {
        if (id == priorMax ||
            std::binary_search(executedDraws.begin(),
                               executedDraws.begin() +
                                   static_cast<std::ptrdiff_t>(priorCount),
                               id)) {
          return rejectDuplicate();
        }
        allAfterPrior = false;
      }
      executedDraws.push_back(id);
      prevNewId = id;
      haveNewId = true;
    }
    if (!newDrawsSortedStrict) {
      const auto newBegin =
          executedDraws.begin() + static_cast<std::ptrdiff_t>(priorCount);
      std::sort(newBegin, executedDraws.end());
      if (std::adjacent_find(newBegin, executedDraws.end()) !=
          executedDraws.end()) {
        return rejectDuplicate();
      }
    }
    if (!allAfterPrior) {
      std::inplace_merge(
          executedDraws.begin(),
          executedDraws.begin() + static_cast<std::ptrdiff_t>(priorCount),
          executedDraws.end());
    }
  }
  mStats.SelectedDraws += sample.Draws.size();

  const bool presentation =
      kind != Sm3dlPicaPresentationExecutionKind::DependencyFlush &&
      kind != Sm3dlPicaPresentationExecutionKind::NativeFrame;
  PlanBottomSkip(sample, renderTargetNamespace, presentation);
  PlanDeadUpperSkip(sample, presentation);
  const auto skipDraw = [&](size_t index) {
    return (mBottomSkip.Active && mBottomSkip.SkipDraw[index] != 0U) ||
           (mDeadUpperSkip.Active && mDeadUpperSkip.SkipDraw[index] != 0U);
  };

  // The order the draws are issued in: native order, or with the sky moved
  // behind the opaque geometry (PlanSkyLast).
  static thread_local std::vector<uint32_t> order;
  order.resize(sample.Draws.size());
  for (size_t index = 0; index < order.size(); ++index)
    order[index] = static_cast<uint32_t>(index);
  // Depth-only pass (PlanDepthPrepass): it covers what the sky's move
  // gains, so the two are not combined.
  mDepthPrepassDraws.clear();
  size_t depthPrepassAt = sample.Draws.size();
  if (presentation && DepthPrepassEnabled() && backend.SupportsPicaDepthOnlyDraws()) {
    const auto plain = [&](const Sm3dlPicaVulkanDrawPlan &plan) {
      const uint64_t key = plan.FragmentShader.StateKey;
      const size_t slot =
          ((key ^ (key >> 16U) ^ (key >> 32U)) * 0x9E3779B97F4A7C15ULL) >> 60U;
      auto &l1 = mDepthPrepassPlainFragmentL1[slot];
      if (l1.Valid && l1.Key == key) return l1.Plain;
      const auto found = mDepthPrepassPlainFragment.find(key);
      if (found != mDepthPrepassPlainFragment.end()) {
        l1 = {key, true, found->second};
        return found->second;
      }
      bool result = false;
      if (plan.FragmentShader.PrewarmedDkshKey != 0U) {
        constexpr uint8_t kPlainDepthMask =
            Fast::Deko3d::kShaderStageFlagNoDiscard |
            Fast::Deko3d::kShaderStageFlagNoFragDepth;
        result = (plan.FragmentShader.PrewarmedStageFlags & kPlainDepthMask) ==
                 kPlainDepthMask;
      } else {
        const std::string_view text = plan.ResolvedFragmentShaderSource();
        result = !text.empty() && text.find("discard") == std::string_view::npos &&
                 text.find("gl_FragDepth") == std::string_view::npos;
      }
      mDepthPrepassPlainFragment.emplace(key, result);
      l1 = {key, true, result};
      return result;
    };
    depthPrepassAt = PlanDepthPrepass(sample, [&](size_t index) { return skipDraw(index); }, plain,
                                      mDepthPrepassDraws);
    if (mDepthPrepassDraws.empty()) depthPrepassAt = sample.Draws.size();
  }
  if (presentation) {
    gLastPictureUsedDepthPrepass.store(!mDepthPrepassDraws.empty(), std::memory_order_relaxed);
    bool had3dDraws = false;
    for (size_t index = 0U; index < sample.Draws.size(); ++index) {
      if (skipDraw(index) || sample.Draws[index].BasePlan == nullptr) {
        continue;
      }
      const auto &plan = *sample.Draws[index].BasePlan;
      const auto layer = plan.Composition.Layer;
      const auto &depth = plan.State.OutputMerger.Depth;
      if (layer == Sm3dlPicaCompositionLayer::OpaqueWorld ||
          layer == Sm3dlPicaCompositionLayer::TransparentWorld ||
          layer == Sm3dlPicaCompositionLayer::Atmosphere ||
          (depth.TestEnabled && depth.Compare != Sm3dlPicaCompareFunction::Always)) {
        had3dDraws = true;
        break;
      }
    }
    gLastPictureHad3dDraws.store(had3dDraws, std::memory_order_relaxed);
  }
#if defined(__SWITCH__)
  struct ShaderCompileActivityGuard {
    bool Active = false;
    uint64_t EventsBefore = 0U;
    ~ShaderCompileActivityGuard() {
      if (Active && Fast::Deko3dShaderCompileEvents() != EventsBefore) {
        gDepthPrepassCompileCooldownPictures.store(
            kDepthPrepassCompileCooldownPictures, std::memory_order_relaxed);
      }
    }
  } shaderCompileGuard{presentation,
                       presentation ? Fast::Deko3dShaderCompileEvents() : 0U};
#endif
  if (presentation && depthPrepassAt >= sample.Draws.size() && SkyLastEnabled()) {
    PlanSkyLast(sample, [&](size_t index) { return skipDraw(index); }, order);
  }

  if (backend.UsesPicaCompositionSequence()) {
    mCompositionDrawScratch.clear();
    mCompositionDrawScratch.reserve(sample.Draws.size());
    for (size_t position = 0; position < sample.Draws.size(); ++position) {
      const size_t drawIndex = order[position];
      if (skipDraw(drawIndex))
        continue;
      const auto &draw = *sample.Draws[drawIndex].BasePlan;
      const auto &framebuffer = draw.State.Framebuffer;
      mCompositionDrawScratch.push_back({
          .SubmissionId = draw.SubmissionId,
          .Target = {
              .RenderTargetNamespace = renderTargetNamespace,
              .ColorPhysicalAddress = framebuffer.ColorPhysicalAddress,
              .DepthPhysicalAddress = framebuffer.DepthPhysicalAddress,
              .FramebufferWidth = framebuffer.Width,
              .FramebufferHeight = framebuffer.Height,
              .ColorFormat = framebuffer.ColorFormat,
              .DepthFormat = framebuffer.DepthFormat,
          },
          .Domain = static_cast<Sm3dl::Renderer::PicaCompositionDomain>(
              static_cast<uint8_t>(draw.CompositionDomain)),
          .Composition = {
              .Layer = static_cast<Sm3dl::Renderer::PicaCompositionLayer>(
                  static_cast<uint8_t>(draw.Composition.Layer)),
              .Provenance =
                  static_cast<Sm3dl::Renderer::PicaCompositionProvenance>(
                      static_cast<uint8_t>(draw.Composition.Provenance)),
              .SourcePc = draw.Composition.SourcePc,
              .NativeValue = draw.Composition.NativeValue,
              .NativeProjectedShadow = draw.Composition.NativeProjectedShadow,
              .NativeActorGeometry = draw.Composition.NativeActorGeometry,
              .NativeActorIdentity = draw.Composition.NativeActorIdentity,
              .IsolatedLighting = draw.Composition.IsolatedLighting,
              .TemporalIdentity = draw.Composition.TemporalIdentity,
          },
      });
    }
    uint64_t compositionSequenceId = mNextCompositionSequenceId++;
    if (mNextCompositionSequenceId == 0U) {
      mNextCompositionSequenceId = 1U;
    }
    {
      OptionalTimer timer(mTimings.Enabled,
                          mTimings.CompositionPublicationSeconds);
      if (!backend.PublishPicaCompositionSequence(
              {
                  .SchemaVersion = Sm3dl::Renderer::
                      kPicaCompositionSequenceSchemaVersion,
                  .SequenceId = compositionSequenceId,
                  .Draws = mCompositionDrawScratch,
                  .Purpose =
                      presentation
                          ? Sm3dl::Renderer::PicaCompositionPurpose::Presentation
                          : Sm3dl::Renderer::PicaCompositionPurpose::NativeMemory,
              },
              error)) {
        ++mStats.CompositionPublicationFailures;
        return false;
      }
    }
    ++mStats.CompositionSequencesPublished;
    mStats.CompositionDrawReferencesPublished +=
        mCompositionDrawScratch.size();

    // Presentation work the backend needs ahead of native order (this sample's
    // shadow casters before their receivers) receives the draws it selects
    // first; every draw is still submitted below, in native order, exactly once.
    // Native-memory execution keeps its canonical sequence untouched.
    if (presentation) {
      OptionalTimer timer(mTimings.Enabled, mTimings.DrawPreparationSeconds);
      size_t compositionIndex = 0;
      for (size_t position = 0; position < sample.Draws.size(); ++position) {
        const size_t index = order[position];
        if (skipDraw(index))
          continue;
        if (!backend.WantsPicaSequenceDrawPreparation(
                mCompositionDrawScratch[compositionIndex++])) {
          continue;
        }
        const auto &drawView = sample.Draws[index];
        const auto overrides = drawView.Overrides();
        if (!PrepareSm3dlPicaVulkanSequenceDraw(backend, *drawView.BasePlan,
                                                error, renderTargetNamespace,
                                                &overrides)) {
          return false;
        }
        ++mStats.PreparedDraws;
      }
    }
  }

  ++mStats.ExecutionLists;
  switch (kind) {
  case Sm3dlPicaPresentationExecutionKind::CurrentFrame:
    ++mStats.CurrentFrameLists;
    break;
  case Sm3dlPicaPresentationExecutionKind::InterpolatedFrame:
    ++mStats.InterpolatedFrameLists;
    break;
  case Sm3dlPicaPresentationExecutionKind::RepeatedFrame:
    ++mStats.RepeatedFrameLists;
    break;
  case Sm3dlPicaPresentationExecutionKind::NativeFrame:
    ++mStats.NativeFrameLists;
    break;
  case Sm3dlPicaPresentationExecutionKind::DependencyFlush:
    ++mStats.DependencyFlushes;
    break;
  }
  mStats.InterpolatedDraws += sample.InterpolatedDraws;

  size_t fillIndex = 0;
  size_t transferIndex = 0;
  bool topSnapshotExecuted = false;
  bool topSourceSkipped = false;
  const auto fills = sample.MemoryFills;
  const auto transfers = sample.DisplayTransfers;
  const auto isUpperSnapshotTarget = [&](const SnapshotTarget &target) noexcept -> bool {
    return std::find(mUpperSnapshotTargets.begin(), mUpperSnapshotTargets.end(), target) !=
           mUpperSnapshotTargets.end();
  };
  const auto markUpperSnapshotTarget = [&](const SnapshotTarget &target) {
    if (!isUpperSnapshotTarget(target)) {
      mUpperSnapshotTargets.push_back(target);
    }
  };
  const auto unmarkUpperSnapshotTarget = [&](const SnapshotTarget &target) {
    const auto it = std::find(mUpperSnapshotTargets.begin(), mUpperSnapshotTargets.end(), target);
    if (it != mUpperSnapshotTargets.end()) {
      mUpperSnapshotTargets.erase(it);
    }
  };
  const auto isLiveOnlyUpperSnapshotTarget = [&](const SnapshotTarget &target) noexcept -> bool {
    return std::find(mLiveOnlyUpperSnapshotTargets.begin(),
                     mLiveOnlyUpperSnapshotTargets.end(), target) !=
           mLiveOnlyUpperSnapshotTargets.end();
  };
  const auto markLiveOnlyUpperSnapshotTarget = [&](const SnapshotTarget &target) {
    if (!isLiveOnlyUpperSnapshotTarget(target)) {
      mLiveOnlyUpperSnapshotTargets.push_back(target);
    }
  };
  const auto unmarkLiveOnlyUpperSnapshotTarget = [&](const SnapshotTarget &target) {
    const auto it = std::find(mLiveOnlyUpperSnapshotTargets.begin(),
                              mLiveOnlyUpperSnapshotTargets.end(), target);
    if (it != mLiveOnlyUpperSnapshotTargets.end()) {
      mLiveOnlyUpperSnapshotTargets.erase(it);
    }
  };
  const auto isUpperLcdTransferOf =
      [](const Sm3dlPicaDisplayTransferSubmission &transfer) noexcept -> bool {
    if (transfer.Transfer.TextureCopyBytes != 0U) {
      return false;
    }
    const bool dontSwizzle = (transfer.Transfer.Flags & 0x20U) != 0U;
    if (dontSwizzle) {
      return false;
    }
    const uint32_t scaling = (transfer.Transfer.Flags >> 24U) & 3U;
    if (scaling > 2U) {
      return false;
    }
    const uint32_t hShift = scaling != 0U ? 1U : 0U;
    const uint32_t vShift = scaling == 2U ? 1U : 0U;
    const uint32_t outW = (transfer.Transfer.OutputSize & 0xFFFFU) >> hShift;
    const uint32_t outH = (transfer.Transfer.OutputSize >> 16U) >> vShift;
    return (outW == 240U || outW == 256U) && (outH == 400U || outH == 416U);
  };
  const bool topInTransfers = std::any_of(
      transfers.begin(), transfers.end(),
      [&](const Sm3dlPicaDisplayTransferSubmission &t) noexcept {
        return SameTransfer(t, sample.TopTransfer);
      });
  if (presentation && sample.TopTransfer.OutputPhysicalAddress != 0U &&
      sample.TopTransfer.Transfer.TextureCopyBytes == 0U) {
    markUpperSnapshotTarget(MakeSnapshotTarget(sample.TopTransfer, renderTargetNamespace));
  }
  size_t primaryInputUpperLcdTransferCount = 0U;
  if (presentation && !topInTransfers && sample.TopTransfer.InputPhysicalAddress != 0U) {
    for (size_t i = 0U; i < transfers.size(); ++i) {
      if ((mBottomSkip.Active && mBottomSkip.SkipTransfer[i] != 0U) ||
          (mDeadUpperSkip.Active && mDeadUpperSkip.SkipTransfer[i] != 0U)) {
        continue;
      }
      const auto &t = transfers[i];
      if (isUpperLcdTransferOf(t) &&
          !SameTransfer(t, sample.TopTransfer) &&
          t.InputPhysicalAddress == sample.TopTransfer.InputPhysicalAddress &&
          !TransferOutputRead(sample, t)) {
        ++primaryInputUpperLcdTransferCount;
      }
    }
  }
  // When no lower-screen overlay/modal/minimap is needed during presentation,
  // proactively purge stale lower-screen snapshots in this namespace even on
  // top-only frames with zero lower display transfers so stale gameplay lower
  // buffers can never flash when a menu opens later. Preserve triple-buffered
  // upper LCD snapshots so delayed GSP top swaps never lose their captured picture.
  if (presentation && !mBottomDisplayTransferNeeded) {
    const SnapshotTarget topTarget =
        MakeSnapshotTarget(sample.TopTransfer, renderTargetNamespace);
    bool erasedAny = false;
    for (auto it = mSnapshotCompletions.begin();
         it != mSnapshotCompletions.end();) {
      if (it->first.first == renderTargetNamespace && it->first != topTarget &&
          !isUpperSnapshotTarget(it->first)) {
        it = mSnapshotCompletions.erase(it);
        erasedAny = true;
      } else {
        ++it;
      }
    }
    if (erasedAny || !mNonPrimarySnapshotsInvalidated) {
      backend.InvalidateNonPrimaryPicaDisplaySnapshots(
          renderTargetNamespace, sample.TopTransfer.OutputPhysicalAddress);
      mLatestNonPrimaryTransfers.erase(renderTargetNamespace);
      for (auto &slot : mFreshNonPrimaryOutputs) {
        slot.store(0U, std::memory_order_release);
      }
      mFreshNonPrimaryNextSlot = 0U;
      mFreshNonPrimaryTransferCount.store(0U, std::memory_order_release);
      mNonPrimarySnapshotsInvalidated = true;
    }
  }
  struct ColorTargetScreenRole {
    uint32_t Address = 0U;
    bool UpperOnlySinceWrite = false;
  };
  std::array<ColorTargetScreenRole, 8> colorTargetRoles{};
  size_t colorTargetRoleCount = 0U;
  const auto setColorTargetUpperOnly = [&](uint32_t addr, bool upperOnly) noexcept {
    if (addr == 0U) return;
    for (size_t i = 0U; i < colorTargetRoleCount; ++i) {
      if (colorTargetRoles[i].Address == addr) {
        colorTargetRoles[i].UpperOnlySinceWrite = upperOnly;
        return;
      }
    }
    if (colorTargetRoleCount < colorTargetRoles.size()) {
      colorTargetRoles[colorTargetRoleCount++] = {addr, upperOnly};
    }
  };
  const auto clearColorTargetUpperOnlyInRange = [&](uint32_t startAddr, uint32_t endAddr) noexcept {
    for (size_t i = 0U; i < colorTargetRoleCount; ++i) {
      if (colorTargetRoles[i].Address >= startAddr && colorTargetRoles[i].Address < endAddr) {
        colorTargetRoles[i].UpperOnlySinceWrite = false;
      }
    }
  };
  const auto isColorTargetUpperOnly = [&](uint32_t addr) noexcept -> bool {
    if (addr == 0U) return false;
    for (size_t i = 0U; i < colorTargetRoleCount; ++i) {
      if (colorTargetRoles[i].Address == addr) {
        return colorTargetRoles[i].UpperOnlySinceWrite;
      }
    }
    return false;
  };
  const auto submitFill = [&](const Sm3dlPicaMemoryFillSubmission &fill) {
    const size_t fillIdx = static_cast<size_t>(&fill - fills.data());
    if ((mBottomSkip.Active && mBottomSkip.SkipFill[fillIdx] != 0U) ||
        (mDeadUpperSkip.Active && mDeadUpperSkip.SkipFill[fillIdx] != 0U))
      return true;
    OptionalTimer timer(mTimings.Enabled, mTimings.MemoryFillSeconds);
    if (!SubmitSm3dlPicaVulkanMemoryFill(backend, fill, error,
                                         renderTargetNamespace)) {
      return false;
    }
    clearColorTargetUpperOnlyInRange(fill.StartPhysicalAddress, fill.EndPhysicalAddress);
    ++mStats.MemoryFillsExecuted;
    return true;
  };
  const auto transferColorOverwrittenLater = [&](const Sm3dlPicaDisplayTransferSubmission& transfer,
                                                 size_t nextDrawPos, size_t nextFillIdx) noexcept -> bool {
    if (transfer.Transfer.TextureCopyBytes != 0U || transfer.InputPhysicalAddress == 0U) {
      return false;
    }
    const auto formatBpp = [](uint32_t fmt) noexcept -> uint64_t {
      return fmt == 0U ? 4U : (fmt == 1U ? 3U : (fmt <= 4U ? 2U : 4U));
    };
    const uint32_t addr = transfer.InputPhysicalAddress;
    const uint32_t inW = transfer.Transfer.InputSize & 0xFFFFU;
    const uint32_t inH = transfer.Transfer.InputSize >> 16U;
    const uint64_t xferBytes =
        (inW != 0U && inH != 0U)
            ? static_cast<uint64_t>(inW) * static_cast<uint64_t>(inH) *
                  formatBpp((transfer.Transfer.Flags >> 8U) & 7U)
            : 1U;
    const uint64_t xferStart = addr;
    const uint64_t xferEnd = xferStart + std::max<uint64_t>(xferBytes, 1U);
    for (size_t fi = nextFillIdx; fi < fills.size(); ++fi) {
      if ((mBottomSkip.Active && mBottomSkip.SkipFill[fi] != 0U) ||
          (mDeadUpperSkip.Active && mDeadUpperSkip.SkipFill[fi] != 0U)) {
        continue;
      }
      if (fills[fi].StartPhysicalAddress < xferEnd && fills[fi].EndPhysicalAddress > xferStart) {
        return true;
      }
    }
    for (size_t di = nextDrawPos; di < sample.Draws.size(); ++di) {
      const size_t drawIdx = order[di];
      if (skipDraw(drawIdx)) {
        continue;
      }
      const auto& plan = *sample.Draws[drawIdx].BasePlan;
      const auto& fb = plan.State.Framebuffer;
      if (fb.ColorPhysicalAddress == 0U || !fb.ColorWriteEnabled) {
        continue;
      }
      const uint64_t fbStart = fb.ColorPhysicalAddress;
      const uint64_t fbBytes =
          (fb.Width != 0U && fb.Height != 0U)
              ? static_cast<uint64_t>(fb.Width) * static_cast<uint64_t>(fb.Height) *
                    formatBpp(fb.ColorFormat)
              : 1U;
      const uint64_t fbEnd = fbStart + std::max<uint64_t>(fbBytes, 1U);
      if (fbStart < xferEnd && fbEnd > xferStart) {
        return true;
      }
    }
    return false;
  };
  const auto submitTransfer = [&](const Sm3dlPicaDisplayTransferSubmission& transfer,
                                  size_t nextDrawPos, size_t nextFillIdx) {
    // A lower-screen or dead secondary-upper transfer (only ever one of the sample's own).
    if (&transfer >= transfers.data() &&
        &transfer < transfers.data() + transfers.size()) {
      const size_t xferIdx = static_cast<size_t>(&transfer - transfers.data());
      if (mBottomSkip.Active && mBottomSkip.SkipTransfer[xferIdx] != 0U) {
        return true;
      }
      if (mDeadUpperSkip.Active && mDeadUpperSkip.SkipTransfer[xferIdx] != 0U) {
        RecordDeadUpperSkippedCompletion(transfer.CompletionId);
        return true;
      }
    }
    if (presentation && mDeadUpperSkippedCount > 0U &&
        !SameTransfer(transfer, sample.TopTransfer) &&
        !transfer.InputCopyReferences.empty()) {
      for (const auto& ref : transfer.InputCopyReferences) {
        if (WasDeadUpperSkippedCompletion(ref.CompletionId)) {
          RecordDeadUpperSkippedCompletion(transfer.CompletionId);
          return true;
        }
      }
    }
    // Out of a lower target skipped in an earlier sample: no GPU image to
    // copy (the backend threw "source is missing"). Left out, and that
    // target is drawn from now on.
    if (mSkipBottomScreen &&
        mBottomSkipTracker.ForTransfer(
            renderTargetNamespace, transfer.InputPhysicalAddress,
            SameTransfer(transfer, sample.TopTransfer) ||
                TransferOutputRead(sample, transfer)) ==
            BottomSkipTracker::TransferAction::Skip) {
      ++mStats.BottomSkipMissingSources;
      mBottomSkipMissing.fetch_add(1U, std::memory_order_relaxed);
      if (SameTransfer(transfer, sample.TopTransfer))
        topSourceSkipped = true;
      return true;
    }
    // Non-primary display transfers (e.g. an off-screen lower display on a
    // single-screen frame with no modal or corner overlay active) have no GPU
    // consumer when their output VRAM is not read by any draw in the sample.
    // Skipping them eliminates a full-resolution blit + DkBarrier_Full every
    // frame and prevents shared colour targets from latching unnecessary CoW
    // snapshots. Invalidate any older snapshot for that output so stale
    // frames never flash if the lower screen opens on a later frame.
    // The same transfers while the lower display is held
    // (SetBottomDisplayHeld): left out, and the snapshot stays.
    const bool transferDontSwizzle = (transfer.Transfer.Flags & 0x20U) != 0U;
    const uint32_t transferScaling = (transfer.Transfer.Flags >> 24U) & 3U;
    const uint32_t transferHorizShift = transferScaling != 0U ? 1U : 0U;
    const uint32_t transferVertShift = transferScaling == 2U ? 1U : 0U;
    const uint32_t transferOutWidth =
        (transfer.Transfer.OutputSize & 0xFFFFU) >> transferHorizShift;
    const uint32_t transferOutHeight =
        (transfer.Transfer.OutputSize >> 16U) >> transferVertShift;
    const bool isLowerLcdTransfer =
        transfer.Transfer.TextureCopyBytes == 0U &&
        !transferDontSwizzle && transferScaling <= 1U &&
        (transferOutWidth == 240U || transferOutWidth == 256U) &&
        transferOutHeight > 0U && transferOutHeight <= 320U;
    const bool isUpperLcdTransfer = isUpperLcdTransferOf(transfer);
    const SnapshotTarget candidateTarget =
        MakeSnapshotTarget(transfer, renderTargetNamespace);
    // Preserve deferred primary upper-LCD ring transfers when GSP presents
    // one frame behind PICA (!topInTransfers): when lower draws redirect to a
    // scratch target and the withheld upper transfer releases at sample end,
    // transferColorOverwrittenLater is false, yet GSP will flip to this ring
    // buffer on the very next frame. Still skip auxiliary same-frame upper
    // transfers (topInTransfers == true), separate-buffer stereo right-eye
    // transfers (InputPhysicalAddress != sample.TopTransfer.InputPhysicalAddress),
    // and unpresented secondary right-eye/capture transfers when another upper
    // transfer shares the same color buffer.
    const bool isDeferredPrimaryRingUpperTransfer =
        !topInTransfers &&
        transfer.InputPhysicalAddress != 0U &&
        transfer.InputPhysicalAddress == sample.TopTransfer.InputPhysicalAddress &&
        (isUpperSnapshotTarget(candidateTarget) ||
         primaryInputUpperLcdTransferCount == 1U);
    if (presentation && isUpperLcdTransfer &&
        !SameTransfer(transfer, sample.TopTransfer) &&
        !TransferOutputRead(sample, transfer) &&
        !transferColorOverwrittenLater(transfer, nextDrawPos, nextFillIdx) &&
        !isDeferredPrimaryRingUpperTransfer) {
      // Skip non-primary upper LCD transfers (e.g. auxiliary/other-buffer
      // 240x400 transfers that are not presented, not read by any draw, and
      // not part of a deferred primary upper-LCD ring) so they never allocate
      // unused full-screen DisplayImages or shadow direct 60 FPS scanout.
      return true;
    }
    if (presentation && mBottomDisplayHeld && mBottomDisplayTransferNeeded &&
        isLowerLcdTransfer &&
        !SameTransfer(transfer, sample.TopTransfer) &&
        !TransferOutputRead(sample, transfer) &&
        mSnapshotCompletions.find(MakeSnapshotTarget(
            transfer, renderTargetNamespace)) != mSnapshotCompletions.end()) {
      return true;
    }
    if (presentation && !mBottomDisplayTransferNeeded &&
        isLowerLcdTransfer &&
        !SameTransfer(transfer, sample.TopTransfer) &&
        !TransferOutputRead(sample, transfer)) {
      // Purge lower-screen snapshots in this namespace so neither lower
      // double-buffer can keep a stale frame when the lower overlay opens,
      // while keeping triple-buffered upper LCD snapshots intact.
      const SnapshotTarget topTarget = MakeSnapshotTarget(sample.TopTransfer, renderTargetNamespace);
      const SnapshotTarget lowerTarget = MakeSnapshotTarget(transfer, renderTargetNamespace);
      unmarkUpperSnapshotTarget(lowerTarget);
      unmarkLiveOnlyUpperSnapshotTarget(lowerTarget);
      for (auto it = mSnapshotCompletions.begin(); it != mSnapshotCompletions.end();) {
        if (it->first.first == renderTargetNamespace && it->first != topTarget &&
            !isUpperSnapshotTarget(it->first)) {
          it = mSnapshotCompletions.erase(it);
        } else {
          ++it;
        }
      }
      mLatestNonPrimaryTransfers.erase(renderTargetNamespace);
      return true;
    }
    // Never overwrite a lower-screen display snapshot from a shared colour
    // target that currently holds only an un-cleared primary upper-screen pass
    // (e.g. a transient transition frame with zero lower draws or clears).
    if (presentation && isLowerLcdTransfer &&
        !SameTransfer(transfer, sample.TopTransfer) &&
        !TransferOutputRead(sample, transfer) &&
        isColorTargetUpperOnly(transfer.InputPhysicalAddress)) {
      return true;
    }
    OptionalTimer timer(mTimings.Enabled, mTimings.SnapshotTransferSeconds);
    // Real execution publishes byte visibility and discharges PPF, including
    // guarded deferred RAM. Replayed/interpolated/restored transfers recreate
    // only the GPU version; they never publish a second guest write.
    const bool materializeGuest =
        kind == Sm3dlPicaPresentationExecutionKind::DependencyFlush &&
        transfer.Transfer.TextureCopyBytes != 0U && transfer.SignalInterrupt;
    const bool sharedColorTarget =
        transferColorOverwrittenLater(transfer, nextDrawPos, nextFillIdx);
    if (!SubmitSm3dlPicaVulkanDisplayTransfer(backend, transfer, false, error,
                                              renderTargetNamespace,
                                              materializeGuest,
                                              Sm3dl::Renderer::PicaPresentationMode::Replace,
                                              sharedColorTarget)) {
      return false;
    }
    const SnapshotTarget executedTarget = MakeSnapshotTarget(transfer, renderTargetNamespace);
    mSnapshotCompletions[executedTarget] = transfer.CompletionId;
    if (SameTransfer(transfer, sample.TopTransfer) || isUpperLcdTransfer) {
      markUpperSnapshotTarget(executedTarget);
      if (sharedColorTarget) {
        unmarkLiveOnlyUpperSnapshotTarget(executedTarget);
      } else {
        markLiveOnlyUpperSnapshotTarget(executedTarget);
      }
    } else if (isLowerLcdTransfer) {
      unmarkUpperSnapshotTarget(executedTarget);
      unmarkLiveOnlyUpperSnapshotTarget(executedTarget);
    }
    if (presentation && !SameTransfer(transfer, sample.TopTransfer) &&
        isLowerLcdTransfer) {
      mNonPrimarySnapshotsInvalidated = false;
      auto &latest = mLatestNonPrimaryTransfers[renderTargetNamespace];
      if (transfer.CompletionId >= latest.CompletionId) {
        latest = transfer;
      }
      const uint32_t outAddr = transfer.OutputPhysicalAddress;
      if (outAddr != 0U) {
        bool found = false;
        for (const auto &slot : mFreshNonPrimaryOutputs) {
          if (slot.load(std::memory_order_relaxed) == outAddr) {
            found = true;
            break;
          }
        }
        if (!found) {
          for (auto &slot : mFreshNonPrimaryOutputs) {
            if (slot.load(std::memory_order_relaxed) == 0U) {
              slot.store(outAddr, std::memory_order_release);
              found = true;
              break;
            }
          }
          if (!found) {
            mFreshNonPrimaryOutputs[mFreshNonPrimaryNextSlot].store(
                outAddr, std::memory_order_release);
            mFreshNonPrimaryNextSlot =
                (mFreshNonPrimaryNextSlot + 1U) % mFreshNonPrimaryOutputs.size();
          }
        }
        mFreshNonPrimaryTransferCount.fetch_add(1U, std::memory_order_release);
      }
    }
    ++mStats.DisplaySnapshotsExecuted;
    topSnapshotExecuted =
        topSnapshotExecuted || SameTransfer(transfer, sample.TopTransfer);
    return true;
  };

  struct ReleaseFrameStableUniformsGuard {
    Sm3dl::Renderer::PicaRenderBackend &Backend;
    ~ReleaseFrameStableUniformsGuard() {
      Backend.ReleaseFrameStableUniformPointers();
    }
  } releaseFrameStableUniforms{backend};

  const bool topAlreadySnapshottedFromPriorFrame =
      presentation && !topInTransfers &&
      sample.TopTransfer.CompletionId != 0U &&
      HasSnapshot(sample.TopTransfer, renderTargetNamespace);
  const bool topPriorSnapshotLiveOnly =
      topAlreadySnapshottedFromPriorFrame &&
      isLiveOnlyUpperSnapshotTarget(
          MakeSnapshotTarget(sample.TopTransfer, renderTargetNamespace));
  const bool unlistedTopNeedsSnapshot =
      presentation && !topInTransfers && !topAlreadySnapshottedFromPriorFrame &&
      sample.TopTransfer.InputPhysicalAddress != 0U &&
      sample.TopTransfer.Transfer.TextureCopyBytes == 0U;
  const bool topNeedsPreLowerSnapshot =
      (unlistedTopNeedsSnapshot || topPriorSnapshotLiveOnly) &&
      sample.TopTransfer.InputPhysicalAddress != 0U &&
      sample.TopTransfer.Transfer.TextureCopyBytes == 0U;
  const auto isLowerStyleDrawFor = [](const Sm3dlPicaVisualDrawView &view,
                                      const Sm3dlPicaVulkanDrawPlan &plan) noexcept -> bool {
    const auto &fb = plan.State.Framebuffer;
    if (fb.Height > 0U && fb.Height <= 320U) {
      return true;
    }
    const auto &vp = view.Viewport.has_value() ? *view.Viewport : plan.State.Viewport;
    const float drawVpHeight = vp.HalfHeight * 2.0F;
    return drawVpHeight >= 238.0F && drawVpHeight <= 322.0F &&
           vp.WidePlacement <= 1U &&
           plan.CompositionDomain != Sm3dlPicaCompositionDomain::Ui &&
           plan.Composition.Layer != Sm3dlPicaCompositionLayer::Ui;
  };
  const auto formatBppForTop = [](uint32_t fmt) noexcept -> uint64_t {
    return fmt == 0U ? 4U : (fmt == 1U ? 3U : (fmt <= 4U ? 2U : 4U));
  };
  const uint64_t topXferStart = sample.TopTransfer.InputPhysicalAddress;
  const uint64_t topXferEnd = [&]() noexcept -> uint64_t {
    if (topXferStart == 0U) return 0U;
    const uint32_t inW = sample.TopTransfer.Transfer.InputSize & 0xFFFFU;
    const uint32_t inH = sample.TopTransfer.Transfer.InputSize >> 16U;
    const uint64_t bytes =
        (inW != 0U && inH != 0U)
            ? static_cast<uint64_t>(inW) * static_cast<uint64_t>(inH) *
                  formatBppForTop((sample.TopTransfer.Transfer.Flags >> 8U) & 7U)
            : 1U;
    return topXferStart + std::max<uint64_t>(bytes, 1U);
  }();
  const auto overlapsTopTransferVram = [&](uint64_t startAddr, uint64_t endAddr) noexcept -> bool {
    return topXferStart != 0U && startAddr < topXferEnd && endAddr > topXferStart;
  };
  const uint64_t firstSampleDrawId =
      !sample.Draws.empty() ? sample.Draws.front().BasePlan->SubmissionId : 0U;
  const uint64_t lastSampleDrawId =
      !sample.Draws.empty() ? sample.Draws.back().BasePlan->SubmissionId : 0U;
  const bool unlistedTopHasInSampleSubmissionId =
      unlistedTopNeedsSnapshot && sample.TopTransfer.AfterDrawSubmissionId != 0U &&
      !sample.Draws.empty() &&
      sample.TopTransfer.AfterDrawSubmissionId >= firstSampleDrawId &&
      sample.TopTransfer.AfterDrawSubmissionId <= lastSampleDrawId;
  bool topTargetWrittenByUpperDraw = false;

  // This execution list will draw and present fresh transfers at the end,
  // superseding the previous frame's post-present direct snapshots on those
  // colour targets (avoiding wasted CoW blits on the first draw/fill).
  // Never discard a prior frame's primary snapshot when sample.TopTransfer is
  // not in this sample's DisplayTransfers and already holds a valid snapshot
  // (e.g. triple-buffered upper swaps across wantCompose true->false): letting
  // Deko3D CoW-preserve it prevents lower-screen passes from clobbering it.
  if (present && presentation && !mSkipBottomScreen) {
    if (sample.TopTransfer.InputPhysicalAddress != 0U &&
        !topAlreadySnapshottedFromPriorFrame) {
      backend.DiscardSupersededPrimarySnapshot(
          renderTargetNamespace, sample.TopTransfer.InputPhysicalAddress);
    }
    for (const auto &xfer : transfers) {
      if (xfer.Transfer.TextureCopyBytes == 0U &&
          xfer.InputPhysicalAddress != 0U &&
          xfer.InputPhysicalAddress != sample.TopTransfer.InputPhysicalAddress) {
        backend.DiscardSupersededPrimarySnapshot(
            renderTargetNamespace, xfer.InputPhysicalAddress);
      }
    }
  }

  const auto flushUnlistedTopIfPending = [&](size_t nextDrawPos, size_t nextFillIdx) -> bool {
    if (!topNeedsPreLowerSnapshot || topSnapshotExecuted) {
      return true;
    }
    return submitTransfer(sample.TopTransfer, nextDrawPos, nextFillIdx);
  };

  const auto drainFillsAndTransfers = [&](uint64_t limitDrawId, size_t nextDrawPos,
                                          bool trailing) -> bool {
    while (true) {
      const bool hasTransfer =
          transferIndex < transfers.size() &&
          (trailing || transfers[transferIndex].AfterDrawSubmissionId < limitDrawId);
      const bool hasUnlistedTop =
          unlistedTopHasInSampleSubmissionId && !topSnapshotExecuted &&
          (trailing || sample.TopTransfer.AfterDrawSubmissionId < limitDrawId);
      const bool hasFill =
          fillIndex < fills.size() &&
          (trailing || fills[fillIndex].BeforeDrawSubmissionId <= limitDrawId);
      if (!hasTransfer && !hasUnlistedTop && !hasFill) {
        return true;
      }
      const Sm3dlPicaDisplayTransferSubmission *nextXfer = nullptr;
      bool nextXferIsUnlistedTop = false;
      if (hasTransfer && hasUnlistedTop) {
        if (sample.TopTransfer.AfterDrawSubmissionId < transfers[transferIndex].AfterDrawSubmissionId ||
            (sample.TopTransfer.AfterDrawSubmissionId == transfers[transferIndex].AfterDrawSubmissionId &&
             sample.TopTransfer.CompletionId != 0U && transfers[transferIndex].CompletionId != 0U &&
             sample.TopTransfer.CompletionId < transfers[transferIndex].CompletionId)) {
          nextXfer = &sample.TopTransfer;
          nextXferIsUnlistedTop = true;
        } else {
          nextXfer = &transfers[transferIndex];
        }
      } else if (hasTransfer) {
        nextXfer = &transfers[transferIndex];
      } else if (hasUnlistedTop) {
        nextXfer = &sample.TopTransfer;
        nextXferIsUnlistedTop = true;
      }
      bool runFillFirst = false;
      if (hasFill && nextXfer == nullptr) {
        runFillFirst = true;
      } else if (hasFill && nextXfer != nullptr) {
        const auto &f = fills[fillIndex];
        const auto &t = *nextXfer;
        if (f.BeforeDrawSubmissionId <= t.AfterDrawSubmissionId) {
          runFillFirst = true;
        } else if (f.BeforeDrawSubmissionId == t.AfterDrawSubmissionId + 1U) {
          const uint64_t fOrder =
              f.OrderCompletionId != 0U ? f.OrderCompletionId : f.CompletionId;
          if (fOrder != 0U && t.CompletionId != 0U) {
            runFillFirst = (fOrder <= t.CompletionId);
          } else {
            runFillFirst = false;
          }
        }
      }
      if (runFillFirst) {
        const auto &f = fills[fillIndex];
        const bool fillSkipped =
            (mBottomSkip.Active && mBottomSkip.SkipFill[fillIndex] != 0U) ||
            (mDeadUpperSkip.Active && mDeadUpperSkip.SkipFill[fillIndex] != 0U);
        if (!fillSkipped && topNeedsPreLowerSnapshot && !topSnapshotExecuted &&
            (topTargetWrittenByUpperDraw || topPriorSnapshotLiveOnly) &&
            overlapsTopTransferVram(f.StartPhysicalAddress, f.EndPhysicalAddress)) {
          if (!flushUnlistedTopIfPending(nextDrawPos, fillIndex)) {
            return false;
          }
        }
        if (!submitFill(fills[fillIndex++])) {
          return false;
        }
      } else if (nextXferIsUnlistedTop) {
        if (!flushUnlistedTopIfPending(nextDrawPos, fillIndex)) {
          return false;
        }
      } else {
        if (!submitTransfer(transfers[transferIndex++], nextDrawPos, fillIndex)) {
          return false;
        }
      }
    }
  };

  for (size_t position = 0; position < sample.Draws.size(); ++position) {
    const size_t drawIndex = order[position];
    const auto &drawView = sample.Draws[drawIndex];
    const auto &draw = *drawView.BasePlan;
    if (!drainFillsAndTransfers(draw.SubmissionId, position, false)) {
      return false;
    }
    if (drawIndex == depthPrepassAt) {
      // The depth-only copies, right before the picture's first draw (its
      // fills are done), with the same overrides as their own draws.
      for (const uint32_t prepassIndex : mDepthPrepassDraws) {
        const auto &prepassView = sample.Draws[prepassIndex];
        auto prepassOverrides = prepassView.Overrides();
        prepassOverrides.DepthOnly = true;
        prepassOverrides.FrameStableVertexUniforms = true;
        if (!SubmitSm3dlPicaVulkanDrawPlan(backend, *prepassView.BasePlan, error, renderTargetNamespace,
                                           &prepassOverrides, nullptr)) {
          return false;
        }
      }
      ++mStats.DepthPrepassPictures;
      mStats.DepthPrepassDraws += mDepthPrepassDraws.size();
#if !defined(__SWITCH__)
      // SM3DL_DEPTH_PREPASS_LOG=1: copies per picture, every 600 pictures.
      static const bool log = [] {
        const char *value = std::getenv("SM3DL_DEPTH_PREPASS_LOG");
        return value != nullptr && value[0] == '1';
      }();
      if (log && mStats.DepthPrepassPictures % 600U == 0U) {
        std::fprintf(stderr, "SM3DL_DEPTH_PREPASS pictures=%llu copies=%llu\n",
                     static_cast<unsigned long long>(mStats.DepthPrepassPictures),
                     static_cast<unsigned long long>(mStats.DepthPrepassDraws));
      }
#endif
    }
    if (skipDraw(drawIndex)) {
      ++mStats.SkippedBottomDraws;
      mBottomSkipDrawCount.fetch_add(1U, std::memory_order_relaxed);
      mBottomSkipTracker.Skipped(renderTargetNamespace,
                                 draw.State.Framebuffer.ColorPhysicalAddress);
    } else {
    if (topNeedsPreLowerSnapshot && !topSnapshotExecuted &&
        (topTargetWrittenByUpperDraw || topPriorSnapshotLiveOnly) &&
        draw.State.Framebuffer.ColorWriteEnabled &&
        draw.State.Framebuffer.ColorPhysicalAddress != 0U) {
      const auto &fb = draw.State.Framebuffer;
      const uint64_t fbStart = fb.ColorPhysicalAddress;
      const uint64_t fbBytes =
          (fb.Width != 0U && fb.Height != 0U)
              ? static_cast<uint64_t>(fb.Width) * static_cast<uint64_t>(fb.Height) *
                    formatBppForTop(fb.ColorFormat)
              : 1U;
      const uint64_t fbEnd = fbStart + std::max<uint64_t>(fbBytes, 1U);
      if (isLowerStyleDrawFor(drawView, draw) && overlapsTopTransferVram(fbStart, fbEnd)) {
        if (!flushUnlistedTopIfPending(position, fillIndex)) {
          return false;
        }
      }
    }
    if (mSkipBottomScreen)
      mBottomSkipTracker.Drawn(renderTargetNamespace,
                               draw.State.Framebuffer.ColorPhysicalAddress);
    auto overrides = drawView.Overrides();
    overrides.FrameStableVertexUniforms = true;
    {
      OptionalTimer timer(mTimings.Enabled, mTimings.DrawSubmissionSeconds);
      Sm3dlPicaVulkanDrawBridgeTiming bridgeTiming;
      const bool submitted = SubmitSm3dlPicaVulkanDrawPlan(
          backend, draw, error, renderTargetNamespace, &overrides,
          mTimings.Enabled ? &bridgeTiming : nullptr);
      if (mTimings.Enabled) {
        mTimings.DrawUniformPackingSeconds +=
            bridgeTiming.UniformPackingSeconds;
        mTimings.DrawViewConstructionSeconds +=
            bridgeTiming.ViewConstructionSeconds;
        mTimings.DrawBackendSubmissionSeconds +=
            bridgeTiming.BackendSubmissionSeconds;
      }
      if (!submitted) {
        return false;
      }
    }
    if (draw.State.Framebuffer.ColorWriteEnabled && draw.State.Framebuffer.ColorPhysicalAddress != 0U) {
      const float drawVpHeight = draw.State.Viewport.HalfHeight * 2.0F;
      const bool upperOnlyDraw =
          (draw.State.Framebuffer.Width == 240U || draw.State.Framebuffer.Width == 256U ||
           draw.State.Framebuffer.Width == 480U || draw.State.Framebuffer.Width == 512U) &&
          (draw.State.Framebuffer.Height == 400U || draw.State.Framebuffer.Height == 416U) &&
          drawVpHeight > 322.0F;
      setColorTargetUpperOnly(draw.State.Framebuffer.ColorPhysicalAddress, upperOnlyDraw);
      if (topNeedsPreLowerSnapshot && !topSnapshotExecuted) {
        const auto &fb = draw.State.Framebuffer;
        const uint64_t fbStart = fb.ColorPhysicalAddress;
        const uint64_t fbBytes =
            (fb.Width != 0U && fb.Height != 0U)
                ? static_cast<uint64_t>(fb.Width) * static_cast<uint64_t>(fb.Height) *
                      formatBppForTop(fb.ColorFormat)
                : 1U;
        const uint64_t fbEnd = fbStart + std::max<uint64_t>(fbBytes, 1U);
        if (!isLowerStyleDrawFor(drawView, draw) && overlapsTopTransferVram(fbStart, fbEnd)) {
          topTargetWrittenByUpperDraw = true;
        }
      }
    }
    ++mStats.ExecutedDraws;
    }
    while (transferIndex < transfers.size() &&
           transfers[transferIndex].AfterDrawSubmissionId ==
               draw.SubmissionId) {
      if (!submitTransfer(transfers[transferIndex++], position + 1U, fillIndex)) {
        return false;
      }
    }
    if (unlistedTopHasInSampleSubmissionId && !topSnapshotExecuted &&
        sample.TopTransfer.AfterDrawSubmissionId == draw.SubmissionId) {
      if (!flushUnlistedTopIfPending(position + 1U, fillIndex)) {
        return false;
      }
    }
  }
  if (!drainFillsAndTransfers(UINT64_MAX, sample.Draws.size(), true)) {
    return false;
  }

  if (kind == Sm3dlPicaPresentationExecutionKind::DependencyFlush) {
    if (present) {
      SetError(error, "PICA dependency flush cannot present a scanout");
      return false;
    }
    uint64_t maxRawCompletionId = 0U;
    for (const auto& t : transfers) {
      if (t.Transfer.TextureCopyBytes != 0U && t.CompletionId > maxRawCompletionId) {
        maxRawCompletionId = t.CompletionId;
      }
    }
    mAccumulator.CompleteDependencyWork(
        /*executedOnGpu=*/true,
        maxRawCompletionId != 0U ? std::optional<uint64_t>(maxRawCompletionId)
                                 : std::nullopt);
    return true;
  }
  if (!topSnapshotExecuted && !topAlreadySnapshottedFromPriorFrame && !topSourceSkipped) {
    if (!submitTransfer(sample.TopTransfer, sample.Draws.size(), fills.size())) {
      return false;
    }
  } else {
    ++mStats.RedundantTopSnapshotCopiesAvoided;
  }
  if (present && topSourceSkipped) {
    // Nothing to show from this sample: the previous picture stays.
    return true;
  }
  if (present) {
    {
      OptionalTimer timer(mTimings.Enabled, mTimings.PresentTransferSeconds);
      if (!SubmitSm3dlPicaVulkanDisplayTransfer(
              backend, sample.TopTransfer, true, error,
              renderTargetNamespace)) {
        return false;
      }
    }
    ++mStats.PresentedTransfers;
  }
  return true;
}

bool Sm3dlPicaPresentationScheduler::PresentExisting(
    Sm3dl::Renderer::PicaRenderBackend &backend,
    const Sm3dlPicaDisplayTransferSubmission &transfer,
    uint64_t renderTargetNamespace, std::string *error,
    Sm3dl::Renderer::PicaPresentationMode mode) {
  OptionalTimer timer(mTimings.Enabled, mTimings.PresentExistingSeconds);
  if (!HasSnapshot(transfer, renderTargetNamespace)) {
    SetError(error, "PICA display snapshot has not been executed");
    return false;
  }
  if (!SubmitSm3dlPicaVulkanDisplayTransfer(backend, transfer, true, error,
                                            renderTargetNamespace, false, mode)) {
    return false;
  }
  ++mStats.PresentedTransfers;
  ++mStats.ReusedSnapshots;
  return true;
}

bool Sm3dlPicaPresentationScheduler::PresentPreservedExisting(
    Sm3dl::Renderer::PicaRenderBackend &backend,
    const Sm3dlPicaDisplayTransferSubmission &transfer,
    uint64_t renderTargetNamespace, std::string *error,
    Sm3dl::Renderer::PicaPresentationMode mode) {
  OptionalTimer timer(mTimings.Enabled, mTimings.PresentExistingSeconds);
  if (!SubmitSm3dlPicaVulkanDisplayTransfer(backend, transfer, true, error,
                                            renderTargetNamespace, false, mode)) {
    return false;
  }
  ++mStats.PresentedTransfers;
  ++mStats.ReusedSnapshots;
  return true;
}

bool Sm3dlPicaPresentationScheduler::HasSnapshot(
    const Sm3dlPicaDisplayTransferSubmission &transfer,
    uint64_t renderTargetNamespace) const {
  const auto found = mSnapshotCompletions.find(
      MakeSnapshotTarget(transfer, renderTargetNamespace));
  return found != mSnapshotCompletions.end() &&
         found->second == transfer.CompletionId;
}

std::optional<uint64_t> Sm3dlPicaPresentationScheduler::LatestSnapshotCompletion(
    const Sm3dlPicaDisplayTransferSubmission &transfer,
    uint64_t renderTargetNamespace) const {
  const auto found = mSnapshotCompletions.find(
      MakeSnapshotTarget(transfer, renderTargetNamespace));
  if (found == mSnapshotCompletions.end()) return std::nullopt;
  return found->second;
}

std::optional<Sm3dlPicaDisplayTransferSubmission>
Sm3dlPicaPresentationScheduler::LatestNonPrimaryTransfer(
    uint64_t renderTargetNamespace) const {
  const auto found = mLatestNonPrimaryTransfers.find(renderTargetNamespace);
  if (found == mLatestNonPrimaryTransfers.end() ||
      found->second.CompletionId == 0U) {
    return std::nullopt;
  }
  return found->second;
}

void Sm3dlPicaPresentationScheduler::SetTimingEnabled(bool enabled) noexcept {
  if (mTimings.Enabled == enabled) {
    return;
  }
  mTimings = {};
  mTimings.Enabled = enabled;
}

void Sm3dlPicaPresentationScheduler::Reset() {
  const bool timingEnabled = mTimings.Enabled;
  const bool moveFreeFinish = mAccumulator.MoveFreeFinish();
  mAccumulator = {};
  mAccumulator.SetMoveFreeFinish(moveFreeFinish);
  mPresentationSerial.reset();
  mExecutedDrawsThisPresentation.clear();
  mCompositionDrawScratch.clear();
  mSnapshotCompletions.clear();
  mUpperSnapshotTargets.clear();
  mLiveOnlyUpperSnapshotTargets.clear();
  mLatestNonPrimaryTransfers.clear();
  mNonPrimarySnapshotsInvalidated = false;
  for (auto &slot : mFreshNonPrimaryOutputs) {
    slot.store(0U, std::memory_order_release);
  }
  mFreshNonPrimaryNextSlot = 0U;
  mFreshNonPrimaryTransferCount.store(0U, std::memory_order_release);
  mBottomSkipTracker.Reset();
  mBottomSkipMenuGate.Reset();
  mDeadUpperSkippedCompletions = {};
  mDeadUpperSkippedCount = 0U;
  mDeadUpperSkippedNext = 0U;
  mDepthPrepassPlainFragmentL1 = {};
  mDepthPrepassPlainFragment.clear();
  mTimings = {};
  mTimings.Enabled = timingEnabled;
  ++mStats.Resets;
}

size_t Sm3dlPicaPresentationScheduler::PendingDrawCount() const {
  return mAccumulator.PendingDrawCount();
}

bool Sm3dlPicaPresentationScheduler::HasPendingRawCopyCompletion() const {
  return mAccumulator.HasPendingRawCopyCompletion();
}

const Sm3dlPicaPresentationSchedulerStats &
Sm3dlPicaPresentationScheduler::Stats() const noexcept {
  return mStats;
}

const Sm3dlPicaPresentationSchedulerTimings &
Sm3dlPicaPresentationScheduler::Timings() const noexcept {
  return mTimings;
}

Sm3dlPicaPresentationScheduler::SnapshotTarget
Sm3dlPicaPresentationScheduler::MakeSnapshotTarget(
    const Sm3dlPicaDisplayTransferSubmission &transfer,
    uint64_t renderTargetNamespace) {
  return {renderTargetNamespace, transfer.OutputPhysicalAddress};
}

bool Sm3dlPicaLastPictureUsedDepthPrepass() noexcept {
  return gLastPictureUsedDepthPrepass.load(std::memory_order_relaxed);
}

bool Sm3dlPicaLastPictureHad3dDraws() noexcept {
  return gLastPictureHad3dDraws.load(std::memory_order_relaxed);
}

// The tuner belongs to the render thread; the perf line is written by the
// game thread. What the line shows is published here after each observation.
struct DepthPrepassTunerSnapshot {
  std::atomic<uint32_t> State{0};
  std::atomic<bool> ChosenB{false};
  std::atomic<uint64_t> Trials{0};
  std::atomic<uint64_t> ChoicesB{0};
  std::atomic<uint64_t> Checks{0};
  std::atomic<uint64_t> ChecksConfirmed{0};
  std::atomic<double> LastMeanA{0.0};
  std::atomic<double> LastMeanB{0.0};
};
static DepthPrepassTunerSnapshot gDepthPrepassTunerSnapshot;

bool Sm3dlPicaDepthPrepassDecisionActive() noexcept {
  const int menu = gDepthPrepassMenuMode.load(std::memory_order_relaxed);
  const DepthPrepassMode mode =
      menu >= 0 ? static_cast<DepthPrepassMode>(menu) : ConfiguredDepthPrepassMode();
  if (menu < 0 && Fast::PicaAbCycle::Toggled(Fast::PicaAbCycle::kDepthPrepass)) {
    return mode == DepthPrepassMode::Off;
  }
  if (mode == DepthPrepassMode::On) return true;
  if (mode == DepthPrepassMode::Off) return false;
  return gDepthPrepassTunerSnapshot.ChosenB.load(std::memory_order_relaxed);
}

void ObserveSm3dlPicaDepthPrepassGpuTime(bool usedPrepass, double gpuMs) {
  // The mode in force, as in DepthPrepassEnabled: with the file saying off or
  // on and the menu's row turned to auto, the tuner was never fed and stayed
  // idle (the pass off) whatever the pictures cost.
  const int menu = gDepthPrepassMenuMode.load(std::memory_order_relaxed);
  const DepthPrepassMode mode = menu >= 0 ? static_cast<DepthPrepassMode>(menu) : ConfiguredDepthPrepassMode();
  if (mode != DepthPrepassMode::Auto) return;
#if defined(__SWITCH__)
  const uint64_t compileEvents = Fast::Deko3dShaderCompileEvents();
  const uint64_t previousCompileEvents =
      gLastObservedShaderCompileEvents.exchange(compileEvents, std::memory_order_relaxed);
  if (compileEvents != previousCompileEvents) {
    gDepthPrepassCompileCooldownPictures.store(
        kDepthPrepassCompileCooldownPictures, std::memory_order_relaxed);
  }
  const uint32_t cooldown =
      gDepthPrepassCompileCooldownPictures.load(std::memory_order_relaxed);
  if (cooldown > 0U) {
    gDepthPrepassCompileCooldownPictures.store(cooldown - 1U, std::memory_order_relaxed);
    return;
  }
#endif
  auto &tuner = DepthPrepassTuner();
  tuner.Observe(usedPrepass, gpuMs);
  auto &snapshot = gDepthPrepassTunerSnapshot;
  snapshot.State.store(static_cast<uint32_t>(tuner.CurrentState()), std::memory_order_relaxed);
  snapshot.ChosenB.store(tuner.ChosenB(), std::memory_order_relaxed);
  snapshot.Trials.store(tuner.Trials(), std::memory_order_relaxed);
  snapshot.ChoicesB.store(tuner.ChoicesB(), std::memory_order_relaxed);
  snapshot.Checks.store(tuner.Checks(), std::memory_order_relaxed);
  snapshot.ChecksConfirmed.store(tuner.ChecksConfirmed(), std::memory_order_relaxed);
  snapshot.LastMeanA.store(tuner.LastMeanA(), std::memory_order_relaxed);
  snapshot.LastMeanB.store(tuner.LastMeanB(), std::memory_order_relaxed);
}

void SetSm3dlPicaDepthPrepassSamplingSuppressed(bool suppressed) noexcept {
  gDepthPrepassSamplingSuppressed.store(suppressed, std::memory_order_relaxed);
}

void NotifySm3dlPicaDepthPrepassSceneChange() noexcept {
  auto &tuner = DepthPrepassTuner();
  tuner.NotifySceneTransition();
  auto &snapshot = gDepthPrepassTunerSnapshot;
  snapshot.State.store(static_cast<uint32_t>(tuner.CurrentState()), std::memory_order_relaxed);
  snapshot.ChosenB.store(tuner.ChosenB(), std::memory_order_relaxed);
}

int Sm3dlPicaConfiguredDepthPrepassMenuValue() {
  switch (ConfiguredDepthPrepassMode()) {
  case DepthPrepassMode::Off: return 1;
  case DepthPrepassMode::On: return 2;
  default: return 0;
  }
}

void SetSm3dlPicaDepthPrepassMenuValue(int value) {
  const DepthPrepassMode mode = value == 1 ? DepthPrepassMode::Off
                                : value == 2 ? DepthPrepassMode::On
                                             : DepthPrepassMode::Auto;
  gDepthPrepassMenuMode.store(static_cast<int>(mode), std::memory_order_relaxed);
}

std::string Sm3dlPicaDepthPrepassAutoReport() {
  // prepass_mode: the mode in force (the menu's, else the file's);
  // prepass_last: the last picture was drawn with the pass.
  const int menu = gDepthPrepassMenuMode.load(std::memory_order_relaxed);
  const DepthPrepassMode mode = menu >= 0 ? static_cast<DepthPrepassMode>(menu) : ConfiguredDepthPrepassMode();
  const char *name = mode == DepthPrepassMode::Off ? "off" : mode == DepthPrepassMode::On ? "on" : "auto";
  char text[288];
  const int used = gLastPictureUsedDepthPrepass.load(std::memory_order_relaxed) ? 1 : 0;
  if (mode != DepthPrepassMode::Auto) {
    std::snprintf(text, sizeof(text), " prepass_auto=0 prepass_mode=%s%s prepass_last=%d", name,
                  menu >= 0 ? "(menu)" : "", used);
    return text;
  }
  const auto &tuner = gDepthPrepassTunerSnapshot;
  std::snprintf(text, sizeof(text),
                " prepass_auto=1 prepass_mode=%s%s prepass_last=%d prepass_state=%u prepass_on=%d prepass_trials=%llu "
                "prepass_chosen=%llu prepass_checks=%llu prepass_confirmed=%llu prepass_ms_off=%.2f prepass_ms_on=%.2f",
                name, menu >= 0 ? "(menu)" : "", used, static_cast<unsigned>(tuner.State.load(std::memory_order_relaxed)),
                tuner.ChosenB.load(std::memory_order_relaxed) ? 1 : 0,
                static_cast<unsigned long long>(tuner.Trials.load(std::memory_order_relaxed)),
                static_cast<unsigned long long>(tuner.ChoicesB.load(std::memory_order_relaxed)),
                static_cast<unsigned long long>(tuner.Checks.load(std::memory_order_relaxed)),
                static_cast<unsigned long long>(tuner.ChecksConfirmed.load(std::memory_order_relaxed)),
                tuner.LastMeanA.load(std::memory_order_relaxed), tuner.LastMeanB.load(std::memory_order_relaxed));
  return text;
}

} // namespace Sm3dlNativeGame
