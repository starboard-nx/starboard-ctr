#pragma once

// Epoch-based dead secondary upper-screen target pruning for stereoscopic
// titles that render two upper-screen eye targets (e.g. left and right eye)
// into distinct VRAM colour buffers before emitting either LCD transfer.
//
// Why colour epochs matter:
// - Some engines interleave left-eye and right-eye draws per mesh and even
//   ping-pong post-process passes across both eye colour targets (e.g. writing
//   Eye A's bloom composite via a full-screen opaque overwrite into Eye B's
//   colour buffer, copying it out, and blitting it back into Eye A).
// - Grouping every draw to a buffer into one monolithic liveness bit falsely
//   marks Eye B's entire 3D scene live whenever Eye A reuses Eye B's buffer as
//   a temporary full-overwrite bounce target.
// - Splitting each tracked upper colour target into chronological epochs at
//   full-target MemoryFills and full-viewport opaque copy-repaint overwrites
//   lets backward reachability prove Eye B's scene, bloom pyramid, bounce, UI,
//   final post-pass, and clears dead while keeping Eye A's bounce draw live.
//
// Strict soundness guarantees:
// - Activates only when the sample has at least one secondary upper-screen
//   colour target distinct from TopTransfer.InputPhysicalAddress.
// - Every draw targeting an untracked buffer or non-upper-screen dimensions
//   starts unconditionally live (PlanBottomSkip owns lower-screen skipping).
// - Every root transfer (TopTransfer, live lower LCD when bottomNeeded,
//   MaterializeGuest, non-copy transfers) starts live.
// - Deduplicated CopyReference CompletionIds track exact producer-consumer
//   chains across shared scratch addresses; overflow or plain-texture sampling
//   falls back conservatively to address-overlap reachability.
// - Depth reads conservatively pull in earlier depth-writing draws on the
//   same depth range back to the most recent covering depth fill.
// - Copy transfers sourced from a live epoch are never skipped even if unread
//   within the current sample (preserving cross-frame history buffers).
//
// Pure (no backend or plan types); host unit tests verify every case.

#include "sm3dl_native_bottom_screen_skip.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

namespace Sm3dlNativeGame {

struct DeadUpperDraw {
  uint64_t SubmissionId = 0U;
  uint16_t FramebufferWidth = 0U;
  uint16_t FramebufferHeight = 0U;
  BottomSkipRange Color;
  BottomSkipRange Depth;
  std::array<BottomSkipRange, 3> Textures{};
  // Deduplicated CompletionIds referenced by raw-copy texture views on this draw.
  std::array<uint64_t, 16> CopyRefIds{};
  uint8_t CopyRefCount = 0U;
  // Bitmask of texture units sampling an address without complete CopyReferences.
  uint8_t PlainTextureMask = 0U;
  // True only when this draw provably overwrites every pixel of Color
  // (opaque, unblended, no discard/alpha-test, no depth/stencil test,
  // full-viewport, full-scissor fullscreen post-process quad).
  bool IsFullColorOverwrite = false;
  // True when depth or stencil testing reads prior depth/stencil contents.
  bool ReadsDepth = false;
  // True when depth or stencil writes modify the bound depth/stencil buffer.
  bool WritesDepth = false;
};

struct DeadUpperFill {
  uint64_t BeforeDrawSubmissionId = 0U;
  BottomSkipRange Range;
};

struct DeadUpperTransfer {
  uint64_t CompletionId = 0U;
  uint64_t AfterDrawSubmissionId = 0U;
  BottomSkipRange Input;
  BottomSkipRange Output;
  // Deduplicated CompletionIds feeding this copy-display transfer.
  std::array<uint64_t, 16> InputCopyRefIds{};
  uint8_t InputCopyRefCount = 0U;
  bool InputCopyRefOverflow = false;
  bool IsTop = false;
  bool IsUpperLcd = false;
  bool IsLowerLcd = false;
  bool IsRawCopy = false;
  bool MaterializeGuest = false;
};

struct DeadUpperSkipPlan {
  bool Active = false;
  std::vector<uint8_t> SkipDraw;
  std::vector<uint8_t> SkipFill;
  std::vector<uint8_t> SkipTransfer;
  size_t SkippedDraws = 0U;
  size_t SkippedTransfers = 0U;
  size_t SkippedFills = 0U;
};

[[nodiscard]] inline bool IsUpperScreenFramebufferDims(
    uint16_t width, uint16_t height) noexcept {
  const bool validW = width == 240U || width == 256U ||
                      width == 480U || width == 512U;
  return validW && (height == 400U || height == 416U || height == 512U);
}

inline void PlanDeadUpperTargetSkip(
    const std::vector<DeadUpperDraw> &draws,
    const std::vector<DeadUpperFill> &fills,
    const std::vector<DeadUpperTransfer> &transfers,
    uint32_t topTransferInputAddr,
    bool bottomNeeded,
    DeadUpperSkipPlan &plan,
    const uint64_t *previouslySkippedCompletions = nullptr,
    size_t previouslySkippedCompletionCount = 0U) {
  plan.Active = false;
  plan.SkippedDraws = 0U;
  plan.SkippedTransfers = 0U;
  plan.SkippedFills = 0U;
  plan.SkipDraw.assign(draws.size(), 0U);
  plan.SkipFill.assign(fills.size(), 0U);
  plan.SkipTransfer.assign(transfers.size(), 0U);

  if (draws.empty() || transfers.empty() || topTransferInputAddr == 0U) {
    return;
  }

  // Step 1: Collect tracked upper-screen colour targets:
  //   targets[0] = primary upper target (topTransferInputAddr)
  //   targets[1..k] = distinct secondary upper targets from unpresented upper
  //                   LCD transfers or orphan upper-screen draws.
  struct TrackedTarget {
    BottomSkipRange Color;
    // Canonical active upper colour extent (smallest non-empty upper colour
    // range drawn at Color.Begin, e.g. 240x400 even when a padded 256x512
    // post-process pass also targets the same buffer) so 240x400 clears still
    // split epochs and never falsely overlap adjacent scratch buffers.
    BottomSkipRange ActiveColor;
    BottomSkipRange Depth;
    bool IsPrimary = false;
  };
  std::array<TrackedTarget, 5> targets{};
  size_t targetCount = 0U;

  const auto buildUpperTarget = [&](uint32_t addr, bool isPrimary) {
    if (addr == 0U || targetCount >= targets.size()) {
      return;
    }
    for (size_t i = 0U; i < targetCount; ++i) {
      if (targets[i].Color.Begin == addr) {
        return;
      }
    }
    BottomSkipRange colorRange{};
    BottomSkipRange activeColorRange{};
    BottomSkipRange depthRange{};
    bool sawUpperDraw = false;
    for (const auto &draw : draws) {
      if (draw.Color.Begin != addr) {
        continue;
      }
      if (IsUpperScreenFramebufferDims(draw.FramebufferWidth,
                                       draw.FramebufferHeight)) {
        sawUpperDraw = true;
        if (colorRange.Empty() || draw.Color.End > colorRange.End) {
          colorRange = draw.Color;
        }
        if (activeColorRange.Empty() || draw.Color.End < activeColorRange.End) {
          activeColorRange = draw.Color;
        }
        if (!draw.Depth.Empty()) {
          if (depthRange.Empty()) {
            depthRange = draw.Depth;
          } else if (depthRange.Begin == draw.Depth.Begin &&
                     draw.Depth.End > depthRange.End) {
            depthRange.End = draw.Depth.End;
          }
        }
      } else if (!isPrimary) {
        // Secondary targets shared with non-upper passes (e.g. lower screen)
        // are not eligible candidates.
        return;
      }
    }
    if (!sawUpperDraw || colorRange.Empty()) {
      return;
    }
    if (activeColorRange.Empty()) {
      activeColorRange = colorRange;
    }
    if (!isPrimary) {
      for (size_t i = 0U; i < targetCount; ++i) {
        if (targets[i].ActiveColor.Overlaps(activeColorRange)) {
          return;
        }
      }
    }
    targets[targetCount++] = {colorRange, activeColorRange, depthRange, isPrimary};
  };

  buildUpperTarget(topTransferInputAddr, true);
  if (targetCount == 0U) {
    return;
  }
  for (const auto &xfer : transfers) {
    if (!xfer.IsUpperLcd || xfer.IsTop || xfer.MaterializeGuest ||
        xfer.Input.Empty() || xfer.Input.Begin == topTransferInputAddr) {
      continue;
    }
    buildUpperTarget(xfer.Input.Begin, false);
  }
  for (const auto &draw : draws) {
    if (!IsUpperScreenFramebufferDims(draw.FramebufferWidth,
                                      draw.FramebufferHeight) ||
        draw.Color.Empty() || draw.Color.Begin == topTransferInputAddr) {
      continue;
    }
    bool feedsLowerLcd = false;
    for (const auto &xfer : transfers) {
      if (xfer.IsLowerLcd && xfer.Input.Overlaps(draw.Color)) {
        feedsLowerLcd = true;
        break;
      }
    }
    if (!feedsLowerLcd) {
      buildUpperTarget(draw.Color.Begin, false);
    }
  }

  // Only engage full dead-target epoch analysis when at least one secondary
  // upper target is present. Even with a single target, still prune any
  // transfer whose input copy reference depends on a previously skipped
  // completion from an earlier sample (and cascade within this sample).
  if (targetCount < 2U) {
    if (previouslySkippedCompletions != nullptr &&
        previouslySkippedCompletionCount != 0U) {
      bool changed = true;
      while (changed) {
        changed = false;
        for (size_t i = 0U; i < transfers.size(); ++i) {
          if (plan.SkipTransfer[i] != 0U || transfers[i].IsTop ||
              transfers[i].MaterializeGuest ||
              transfers[i].InputCopyRefCount == 0U) {
            continue;
          }
          bool dependsOnSkipped = false;
          for (uint8_t r = 0U; r < transfers[i].InputCopyRefCount && !dependsOnSkipped; ++r) {
            const uint64_t refCid = transfers[i].InputCopyRefIds[r];
            for (size_t k = 0U; k < previouslySkippedCompletionCount; ++k) {
              if (previouslySkippedCompletions[k] == refCid) {
                dependsOnSkipped = true;
                break;
              }
            }
            for (size_t j = 0U; j < transfers.size() && !dependsOnSkipped; ++j) {
              if (plan.SkipTransfer[j] != 0U && transfers[j].CompletionId == refCid) {
                dependsOnSkipped = true;
              }
            }
          }
          if (dependsOnSkipped) {
            plan.SkipTransfer[i] = 1U;
            ++plan.SkippedTransfers;
            plan.Active = true;
            changed = true;
          }
        }
      }
    }
    return;
  }

  const auto targetIndexOfColor = [&](const BottomSkipRange &r) noexcept -> int {
    if (r.Empty()) return -1;
    for (size_t i = 0U; i < targetCount; ++i) {
      if (targets[i].Color.Begin == r.Begin && targets[i].Color.Overlaps(r)) {
        return static_cast<int>(i);
      }
    }
    return -1;
  };

  // Step 2: Partition each tracked target's timeline into colour epochs.
  // A new epoch starts at any full-target colour MemoryFill or any upper-screen
  // full-colour-overwrite draw (e.g. fullscreen opaque post-process blit).
  struct ColorEpoch {
    uint8_t TargetIdx = 0U;
    uint64_t StartSub = 0U;
    uint64_t EndSub = 0U;
    int32_t StartFill = -1;
    bool StartsWithFullOverwrite = false;
  };
  std::vector<ColorEpoch> epochs;
  epochs.reserve(targetCount * 6U);
  std::array<int32_t, 5> curEpoch{};
  for (size_t t = 0U; t < targetCount; ++t) {
    curEpoch[t] = static_cast<int32_t>(epochs.size());
    epochs.push_back({static_cast<uint8_t>(t), 0U, 0U, -1, false});
  }

  std::vector<int32_t> drawEpoch(draws.size(), -1);
  std::vector<int32_t> fillStartsEpoch(fills.size(), -1);
  std::vector<int32_t> xferReadEpoch(transfers.size(), -1);
  std::vector<uint8_t> xferAssigned(transfers.size(), 0U);

  auto assignTransfersUpTo = [&](uint64_t maxAfterSub) {
    for (size_t ti = 0U; ti < transfers.size(); ++ti) {
      if (xferAssigned[ti] != 0U ||
          transfers[ti].AfterDrawSubmissionId > maxAfterSub) {
        continue;
      }
      xferAssigned[ti] = 1U;
      const auto &xfer = transfers[ti];
      if (xfer.InputCopyRefCount == 0U && !xfer.InputCopyRefOverflow &&
          !xfer.Input.Empty()) {
        int matchedTarget = -1;
        for (size_t t = 0U; t < targetCount; ++t) {
          if (targets[t].Color.Begin == xfer.Input.Begin &&
              targets[t].Color.Overlaps(xfer.Input)) {
            matchedTarget = static_cast<int>(t);
            break;
          }
        }
        if (matchedTarget < 0) {
          for (size_t t = 0U; t < targetCount; ++t) {
            if (targets[t].ActiveColor.Overlaps(xfer.Input)) {
              matchedTarget = static_cast<int>(t);
              break;
            }
          }
        }
        if (matchedTarget >= 0) {
          xferReadEpoch[ti] = curEpoch[static_cast<size_t>(matchedTarget)];
        }
      }
    }
  };

  size_t nextFill = 0U;
  for (size_t di = 0U; di < draws.size(); ++di) {
    const auto &d = draws[di];
    // Assign transfers ordered strictly before this draw.
    if (d.SubmissionId > 0U) {
      assignTransfersUpTo(d.SubmissionId - 1U);
    }
    // Apply fills ordered before this draw.
    while (nextFill < fills.size() &&
           fills[nextFill].BeforeDrawSubmissionId <= d.SubmissionId) {
      const auto &f = fills[nextFill];
      for (size_t t = 0U; t < targetCount; ++t) {
        if (f.Range.Contains(targets[t].ActiveColor)) {
          const int32_t newEpoch = static_cast<int32_t>(epochs.size());
          epochs.push_back({static_cast<uint8_t>(t), d.SubmissionId,
                            d.SubmissionId, static_cast<int32_t>(nextFill),
                            true});
          curEpoch[t] = newEpoch;
          fillStartsEpoch[nextFill] = newEpoch;
        }
      }
      ++nextFill;
    }

    const int ti = targetIndexOfColor(d.Color);
    if (ti >= 0) {
      if (IsUpperScreenFramebufferDims(d.FramebufferWidth,
                                       d.FramebufferHeight) &&
          d.IsFullColorOverwrite) {
        const int32_t newEpoch = static_cast<int32_t>(epochs.size());
        epochs.push_back({static_cast<uint8_t>(ti), d.SubmissionId,
                          d.SubmissionId, -1, true});
        curEpoch[static_cast<size_t>(ti)] = newEpoch;
      }
      const int32_t ep = curEpoch[static_cast<size_t>(ti)];
      drawEpoch[di] = ep;
      epochs[static_cast<size_t>(ep)].EndSub =
          std::max(epochs[static_cast<size_t>(ep)].EndSub, d.SubmissionId);
    }
  }
  assignTransfersUpTo(UINT64_MAX);

  // Build per-epoch draw membership for fast backward propagation.
  std::vector<std::vector<uint32_t>> epochDraws(epochs.size());
  for (size_t di = 0U; di < draws.size(); ++di) {
    if (drawEpoch[di] >= 0) {
      epochDraws[static_cast<size_t>(drawEpoch[di])].push_back(
          static_cast<uint32_t>(di));
    }
  }

  // Step 3: Seed roots.
  // - Non-tracked draws and non-upper-screen draws start live.
  // - Root transfers (Top, live lower, MaterializeGuest, non-copy) start live.
  std::vector<uint8_t> drawLive(draws.size(), 0U);
  std::vector<uint8_t> epochLive(epochs.size(), 0U);
  std::vector<uint8_t> xferLive(transfers.size(), 0U);

  for (size_t di = 0U; di < draws.size(); ++di) {
    const auto &d = draws[di];
    const bool upperTracked =
        drawEpoch[di] >= 0 &&
        IsUpperScreenFramebufferDims(d.FramebufferWidth, d.FramebufferHeight);
    if (!upperTracked) {
      drawLive[di] = 1U;
      if (drawEpoch[di] >= 0) {
        epochLive[static_cast<size_t>(drawEpoch[di])] = 1U;
      }
      // If an untracked draw writes into a tracked target's colour range,
      // conservatively keep all epochs of that target live.
      if (drawEpoch[di] < 0) {
        for (size_t t = 0U; t < targetCount; ++t) {
          if (targets[t].Color.Overlaps(d.Color) ||
              targets[t].Color.Overlaps(d.Depth)) {
            for (size_t e = 0U; e < epochs.size(); ++e) {
              if (epochs[e].TargetIdx == t) epochLive[e] = 1U;
            }
          }
        }
      }
    }
  }

  for (size_t ti = 0U; ti < transfers.size(); ++ti) {
    const auto &t = transfers[ti];
    // Non-LCD transfers that are either chained copies (raw/CopyRef) OR read
    // directly from a tracked upper-screen target (e.g. tiled-to-tiled bounce
    // copies or 2x2 bloom downscale DisplayTransfers out of Eye 2) are resolved
    // by backward reachability (Step 4) + live-epoch preservation (Step 5)
    // instead of unconditionally keeping their source eye epoch alive.
    const bool isChainableCopy =
        t.IsRawCopy || t.InputCopyRefCount > 0U || t.InputCopyRefOverflow ||
        xferReadEpoch[ti] >= 0;
    const bool isPrimaryUpperLcd =
        t.IsUpperLcd && !t.Input.Empty() && t.Input.Begin == topTransferInputAddr;
    if (t.IsTop || isPrimaryUpperLcd || t.MaterializeGuest ||
        (t.IsLowerLcd && bottomNeeded) ||
        (!t.IsUpperLcd && !t.IsLowerLcd && !isChainableCopy)) {
      xferLive[ti] = 1U;
    }
  }

  const auto markCompletionLive = [&](uint64_t cid) -> bool {
    if (cid == 0U) return false;
    bool changed = false;
    for (size_t ti = 0U; ti < transfers.size(); ++ti) {
      if (transfers[ti].CompletionId == cid && xferLive[ti] == 0U) {
        xferLive[ti] = 1U;
        changed = true;
      }
    }
    return changed;
  };

  // Step 4: Fixed-point backward reachability across epochs, draws, transfers,
  // and depth producers.
  bool progress = true;
  while (progress) {
    progress = false;

    // 4a: Live epochs mark all their draws live.
    for (size_t e = 0U; e < epochs.size(); ++e) {
      if (epochLive[e] == 0U) continue;
      for (const uint32_t di : epochDraws[e]) {
        if (drawLive[di] == 0U) {
          drawLive[di] = 1U;
          progress = true;
        }
      }
    }

    // 4b: Live transfers pull in their source CopyReferences or source epoch.
    for (size_t ti = 0U; ti < transfers.size(); ++ti) {
      if (xferLive[ti] == 0U) continue;
      const auto &t = transfers[ti];
      if (t.InputCopyRefCount > 0U && !t.InputCopyRefOverflow) {
        for (uint8_t r = 0U; r < t.InputCopyRefCount; ++r) {
          if (markCompletionLive(t.InputCopyRefIds[r])) {
            progress = true;
          }
        }
      } else if (xferReadEpoch[ti] >= 0) {
        const size_t ep = static_cast<size_t>(xferReadEpoch[ti]);
        if (epochLive[ep] == 0U) {
          epochLive[ep] = 1U;
          progress = true;
        }
      } else if (!t.Input.Empty()) {
        // Conservative fallback for overflowed or partial-overlap transfer inputs.
        for (size_t pj = 0U; pj < transfers.size(); ++pj) {
          if (xferLive[pj] == 0U &&
              transfers[pj].AfterDrawSubmissionId <= t.AfterDrawSubmissionId &&
              transfers[pj].CompletionId != t.CompletionId &&
              transfers[pj].Output.Overlaps(t.Input)) {
            xferLive[pj] = 1U;
            progress = true;
          }
        }
        for (size_t e = 0U; e < epochs.size(); ++e) {
          if (epochLive[e] == 0U &&
              epochs[e].StartSub <= t.AfterDrawSubmissionId &&
              targets[epochs[e].TargetIdx].Color.Overlaps(t.Input)) {
            epochLive[e] = 1U;
            progress = true;
          }
        }
      }
    }

    // 4c: Live draws pull in their CopyRef producers, plain-texture overlaps,
    // and depth-buffer producers.
    for (size_t di = 0U; di < draws.size(); ++di) {
      if (drawLive[di] == 0U) continue;
      const auto &d = draws[di];
      for (uint8_t r = 0U; r < d.CopyRefCount; ++r) {
        if (markCompletionLive(d.CopyRefIds[r])) {
          progress = true;
        }
      }
      if (d.PlainTextureMask != 0U) {
        for (size_t u = 0U; u < d.Textures.size(); ++u) {
          if ((d.PlainTextureMask & (1U << u)) == 0U || d.Textures[u].Empty()) {
            continue;
          }
          const auto &tex = d.Textures[u];
          for (size_t t = 0U; t < targetCount; ++t) {
            if (targets[t].ActiveColor.Overlaps(tex) || targets[t].Color.Overlaps(tex)) {
              // Walk backward through target t's epochs prior to d.SubmissionId,
              // stopping at the most recent full-overwrite epoch so plain-texture
              // reads never resurrect dead earlier epochs overwritten before d.
              for (size_t rev = epochs.size(); rev > 0U; --rev) {
                const size_t e = rev - 1U;
                if (epochs[e].TargetIdx != t || epochs[e].StartSub >= d.SubmissionId) {
                  continue;
                }
                if (epochLive[e] == 0U) {
                  epochLive[e] = 1U;
                  progress = true;
                }
                if (epochs[e].StartsWithFullOverwrite) {
                  break;
                }
              }
            }
            if (!targets[t].Depth.Empty() && targets[t].Depth.Overlaps(tex)) {
              uint64_t depthClearSub = 0U;
              for (const auto &f : fills) {
                if (f.BeforeDrawSubmissionId <= d.SubmissionId &&
                    f.Range.Contains(targets[t].Depth) &&
                    f.BeforeDrawSubmissionId > depthClearSub) {
                  depthClearSub = f.BeforeDrawSubmissionId;
                }
              }
              for (size_t dj = 0U; dj < di; ++dj) {
                if (drawLive[dj] != 0U) continue;
                const auto &prev = draws[dj];
                if (prev.SubmissionId >= depthClearSub && prev.WritesDepth &&
                    prev.Depth.Overlaps(tex)) {
                  drawLive[dj] = 1U;
                  progress = true;
                }
              }
            }
          }
          // Only pull in transfers writing tex from the latest transfer that
          // completely covers tex before d onward (earlier overwritten copies
          // into shared scratch like a bounce buffer cannot affect d).
          size_t minTransferIdx = 0U;
          for (size_t ti = 0U; ti < transfers.size(); ++ti) {
            if (transfers[ti].AfterDrawSubmissionId < d.SubmissionId &&
                transfers[ti].Output.Contains(tex)) {
              minTransferIdx = ti;
            }
          }
          for (size_t ti = minTransferIdx; ti < transfers.size(); ++ti) {
            if (xferLive[ti] == 0U &&
                transfers[ti].AfterDrawSubmissionId < d.SubmissionId &&
                transfers[ti].Output.Overlaps(tex)) {
              xferLive[ti] = 1U;
              progress = true;
            }
          }
        }
      }
      if (d.ReadsDepth && !d.Depth.Empty()) {
        // Find the most recent depth fill covering d.Depth before d.SubmissionId.
        uint64_t depthClearSub = 0U;
        for (const auto &f : fills) {
          if (f.BeforeDrawSubmissionId <= d.SubmissionId &&
              f.Range.Contains(d.Depth) &&
              f.BeforeDrawSubmissionId > depthClearSub) {
            depthClearSub = f.BeforeDrawSubmissionId;
          }
        }
        for (size_t dj = 0U; dj < di; ++dj) {
          if (drawLive[dj] != 0U) continue;
          const auto &prev = draws[dj];
          if (prev.SubmissionId >= depthClearSub && prev.WritesDepth &&
              prev.Depth.Overlaps(d.Depth)) {
            drawLive[dj] = 1U;
            progress = true;
          }
        }
      }
    }
  }

  // Step 5: Preserve any copy transfer sourced from a LIVE epoch (or live
  // external buffer) even if unread within this sample, so cross-frame history
  // buffers stay intact. Dead-epoch copies and chains derived from them (or
  // referencing a completion skipped by an earlier dead-upper pass) stay
  // skipped.
  const auto wasPreviouslySkipped = [&](uint64_t cid) noexcept -> bool {
    if (cid == 0U || previouslySkippedCompletions == nullptr) return false;
    for (size_t i = 0U; i < previouslySkippedCompletionCount; ++i) {
      if (previouslySkippedCompletions[i] == cid) return true;
    }
    return false;
  };
  bool transferPreserveProgress = true;
  while (transferPreserveProgress) {
    transferPreserveProgress = false;
    for (size_t ti = 0U; ti < transfers.size(); ++ti) {
      if (xferLive[ti] != 0U) continue;
      const auto &t = transfers[ti];
      if (t.IsUpperLcd || t.IsLowerLcd) continue;
      bool sourceIsDead = false;
      if (t.InputCopyRefCount > 0U && !t.InputCopyRefOverflow) {
        for (uint8_t r = 0U; r < t.InputCopyRefCount; ++r) {
          const uint64_t cid = t.InputCopyRefIds[r];
          if (wasPreviouslySkipped(cid)) {
            sourceIsDead = true;
            break;
          }
          for (size_t pj = 0U; pj < transfers.size(); ++pj) {
            if (transfers[pj].CompletionId == cid && xferLive[pj] == 0U) {
              sourceIsDead = true;
              break;
            }
          }
          if (sourceIsDead) break;
        }
      } else if (xferReadEpoch[ti] >= 0) {
        sourceIsDead = (epochLive[static_cast<size_t>(xferReadEpoch[ti])] == 0U);
      }
      if (!sourceIsDead) {
        xferLive[ti] = 1U;
        transferPreserveProgress = true;
      }
    }
  }

  for (size_t di = 0U; di < draws.size(); ++di) {
    if (drawLive[di] == 0U) {
      plan.SkipDraw[di] = 1U;
      ++plan.SkippedDraws;
    }
  }
  for (size_t ti = 0U; ti < transfers.size(); ++ti) {
    if (xferLive[ti] == 0U) {
      plan.SkipTransfer[ti] = 1U;
      ++plan.SkippedTransfers;
    }
  }

  if (plan.SkippedDraws == 0U && plan.SkippedTransfers == 0U) {
    return;
  }

  // Step 6: Skip fills that either:
  // (a) Start a dead colour epoch whose contents are never read before the next
  //     full-overwrite epoch on that target (or end of sample), OR
  // (b) Lie strictly inside a secondary target's depth buffer that is untouched
  //     by any live draw or live transfer.
  const auto overlapsLiveWork = [&](const BottomSkipRange &r) noexcept -> bool {
    for (size_t di = 0U; di < draws.size(); ++di) {
      if (drawLive[di] == 0U) continue;
      const auto &d = draws[di];
      if (d.Color.Overlaps(r) ||
          ((d.ReadsDepth || d.WritesDepth) && d.Depth.Overlaps(r))) {
        return true;
      }
      for (const auto &tex : d.Textures) {
        if (tex.Overlaps(r)) return true;
      }
    }
    for (size_t ti = 0U; ti < transfers.size(); ++ti) {
      if (xferLive[ti] == 0U) continue;
      if (transfers[ti].Input.Overlaps(r) || transfers[ti].Output.Overlaps(r)) {
        return true;
      }
    }
    return false;
  };

  for (size_t fi = 0U; fi < fills.size(); ++fi) {
    const auto &f = fills[fi];
    if (f.Range.Empty()) continue;

    bool skipFill = false;
    const int32_t epIdx = fillStartsEpoch[fi];
    if (epIdx >= 0 && epochLive[static_cast<size_t>(epIdx)] == 0U) {
      const uint8_t tIdx = epochs[static_cast<size_t>(epIdx)].TargetIdx;
      // Ensure this fill only clears that tracked colour target and is not read
      // as depth/texture by any live draw or live transfer during its epoch.
      if (f.Range.Begin == targets[tIdx].Color.Begin &&
          (f.Range.End == targets[tIdx].Color.End ||
           f.Range.End == targets[tIdx].ActiveColor.End)) {
        bool readBeforeOverwrite = false;
        uint64_t nextOverwriteSub = UINT64_MAX;
        for (size_t e2 = static_cast<size_t>(epIdx) + 1U; e2 < epochs.size();
             ++e2) {
          if (epochs[e2].TargetIdx == tIdx &&
              epochs[e2].StartsWithFullOverwrite) {
            nextOverwriteSub = epochs[e2].StartSub;
            break;
          }
        }
        for (size_t di = 0U; di < draws.size(); ++di) {
          if (drawLive[di] == 0U) continue;
          const auto &d = draws[di];
          if (d.SubmissionId < f.BeforeDrawSubmissionId ||
              d.SubmissionId >= nextOverwriteSub) {
            continue;
          }
          if (d.Color.Overlaps(f.Range) || d.Depth.Overlaps(f.Range)) {
            readBeforeOverwrite = true;
            break;
          }
          for (const auto &tex : d.Textures) {
            if (tex.Overlaps(f.Range)) {
              readBeforeOverwrite = true;
              break;
            }
          }
          if (readBeforeOverwrite) break;
        }
        if (!readBeforeOverwrite) {
          for (size_t ti = 0U; ti < transfers.size(); ++ti) {
            if (xferLive[ti] == 0U) continue;
            const auto &t = transfers[ti];
            if (t.AfterDrawSubmissionId >= f.BeforeDrawSubmissionId &&
                t.AfterDrawSubmissionId < nextOverwriteSub &&
                (t.Input.Overlaps(f.Range) || t.Output.Overlaps(f.Range))) {
              readBeforeOverwrite = true;
              break;
            }
          }
        }
        if (!readBeforeOverwrite) {
          skipFill = true;
        }
      }
    }

    if (!skipFill) {
      bool insideSecondaryDepth = false;
      for (size_t t = 1U; t < targetCount; ++t) {
        if (!targets[t].Depth.Empty() && targets[t].Depth.Contains(f.Range)) {
          insideSecondaryDepth = true;
          break;
        }
      }
      if (insideSecondaryDepth && !overlapsLiveWork(f.Range)) {
        skipFill = true;
      }
    }

    if (skipFill) {
      plan.SkipFill[fi] = 1U;
      ++plan.SkippedFills;
    }
  }

  plan.Active = plan.SkippedDraws > 0U || plan.SkippedTransfers > 0U ||
                plan.SkippedFills > 0U;
}

} // namespace Sm3dlNativeGame
