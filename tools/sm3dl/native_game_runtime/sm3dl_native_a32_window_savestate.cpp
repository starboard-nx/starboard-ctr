// Native A32 window session: savestate save, load and the restore of renderer and title state.
#include "sm3dl_native_a32_window_session.h"
#include "sm3dl_native_pica_visual_savestate.h"
#include "sm3dl_hang_watchdog.h"
#include "sm3dl_native_a32_ctr_save_safety.h"
#include "sm3dl_native_settings_menu_runtime.h"
#include "starboard_hd_rumble.h"
#include "fast/renderer3ds/pica_framebuffer_encode.h"
#include "fast/renderer3ds/pica_guest_extent_snapshot.h"

#include <algorithm>
#include <limits>
#include <optional>
#include <vector>

namespace Sm3dlA32Window {

namespace {

// Uses hostServices.SaveJournal() when publicly exposed on NativeA32CtrHostServices;
// falls back safely to nullptr otherwise.
template <typename Host>
Sm3dlNativeGame::CtrSaveJournal *TryGetSaveJournal(Host &host) {
  if constexpr (requires(Host &h) {
                  static_cast<Sm3dlNativeGame::CtrSaveJournal *>(h.SaveJournal());
                }) {
    return host.SaveJournal();
  } else {
    return nullptr;
  }
}

bool SaveDataSnapshotsEqual(const Sm3dlNativeGame::CtrSaveDataSnapshot &a,
                            const Sm3dlNativeGame::CtrSaveDataSnapshot &b) {
  if (a.Present != b.Present || a.FormatText != b.FormatText ||
      a.Files.size() != b.Files.size()) {
    return false;
  }
  const size_t n = a.Files.size();
  std::vector<size_t> orderA(n);
  std::vector<size_t> orderB(n);
  for (size_t i = 0U; i < n; ++i) {
    orderA[i] = i;
    orderB[i] = i;
  }
  std::sort(orderA.begin(), orderA.end(), [&](size_t l, size_t r) {
    return a.Files[l].RelativePath < a.Files[r].RelativePath;
  });
  std::sort(orderB.begin(), orderB.end(), [&](size_t l, size_t r) {
    return b.Files[l].RelativePath < b.Files[r].RelativePath;
  });
  for (size_t i = 0U; i < n; ++i) {
    const auto &fa = a.Files[orderA[i]];
    const auto &fb = b.Files[orderB[i]];
    if (fa.RelativePath != fb.RelativePath || fa.Fnv1a64 != fb.Fnv1a64 ||
        fa.Bytes != fb.Bytes) {
      return false;
    }
  }
  return true;
}

struct AutoSavePreMaterializeState {
  const NativeA32WindowSession *Session = nullptr;
  bool Active = false;
  bool Done = false;
  int StepsCompleted = 0;
  uint32_t NextScanPage = 0U;

  void BindSession(const NativeA32WindowSession *session) noexcept {
    if (Session != session) {
      Session = session;
      Reset();
    }
  }

  void Arm() noexcept {
    Active = true;
    Done = false;
    StepsCompleted = 0;
    NextScanPage = 0U;
  }

  void Reset() noexcept {
    Active = false;
    Done = false;
    StepsCompleted = 0;
    NextScanPage = 0U;
  }
};

AutoSavePreMaterializeState &PreMaterializeStateFor(
    const NativeA32WindowSession *session) noexcept {
  static AutoSavePreMaterializeState state{};
  state.BindSession(session);
  return state;
}

bool FindNextDeferredGuestPage(const Sm3dlNativeGame::NativeA32Memory &memory,
                               uint32_t minPage, uint32_t &outPage,
                               uint32_t &outAddr, size_t &outLen) {
  if (!memory.HasDeferredWrites()) {
    return false;
  }
  const auto regions = memory.Regions();
  for (const auto &info : regions) {
    if (!info.Writable || info.Size == 0U) {
      continue;
    }
    const uint64_t regionStart = info.BaseAddress;
    const uint64_t regionEnd = regionStart + info.Size;
    const uint64_t firstPage = regionStart >> 12U;
    const uint64_t lastPage = (regionEnd - 1U) >> 12U;
    if (lastPage < static_cast<uint64_t>(minPage)) {
      continue;
    }
    const uint64_t startPage =
        std::max<uint64_t>(firstPage, static_cast<uint64_t>(minPage));
    for (uint64_t gp = startPage; gp <= lastPage; ++gp) {
      if (memory.IsGuestPageDeferred(static_cast<size_t>(gp))) {
        const uint64_t pageStart = gp << 12U;
        const uint64_t low = std::max(regionStart, pageStart);
        const uint64_t high = std::min<uint64_t>(regionEnd, pageStart + uint64_t{4096U});
        outPage = static_cast<uint32_t>(gp);
        outAddr = static_cast<uint32_t>(low);
        outLen = static_cast<size_t>(high - low);
        return true;
      }
    }
  }
  return false;
}

} // namespace

bool IsAutoSavePreMaterializePending(
    const NativeA32WindowSession *session) noexcept {
  return PreMaterializeStateFor(session).Active;
}

void NativeA32WindowSession::RestoreSavestateTiming(const Sm3dlNativeGame::NativeA32SavestateRuntimeState &runtime) {
  auto &frameRatePolicy = *frameRatePolicyStorage;
  auto &presentationScheduler = *presentationSchedulerStorage;
  if (!runtime.GameplayClockAvailable) {
    frameRatePolicy.ResetGameplayClock();
    ++savestateStats.LegacyClockRestoreCount;
    std::cerr
        << "sm3dl_native_game: legacy savestate has no gameplay clock; "
           "starting at a quiescent logical-frame boundary\n";
  } else {
    if (!frameRatePolicy.RestoreGameplayClock(
            runtime.GameplayTiming, runtime.GameplayClock)) {
      throw std::runtime_error(
          "savestate gameplay clock restore failed: " +
          frameRatePolicy.LastError());
    }
  }
  if (!runtime.PresentationSchedulerAvailable) {
    presentationScheduler.Reset();
    ++savestateStats.LegacyPresentationSchedulerRestoreCount;
  } else if (!presentationScheduler.Restore(
                 runtime.PresentationScheduler, &error)) {
    throw std::runtime_error(
        "savestate presentation scheduler restore failed: " + error);
  }
  if (!runtime.FrameRatePolicyTemporalStateAvailable) {
    frameRatePolicy.ResetTemporalState();
    ++savestateStats.LegacyFrameRatePolicyRestoreCount;
  } else if (!frameRatePolicy.RestoreTemporalState(
                 runtime.FrameRatePolicyTemporalState, &error)) {
    throw std::runtime_error(
        "savestate frame-rate policy restore failed: " + error);
  }
}

void NativeA32WindowSession::RestoreSavestatePicaTextureCache(const Sm3dlNativeGame::NativeA32SavestateRuntimeState &runtime) {
#if defined(__SWITCH__)
  if (runtime.PicaTextureCacheAvailable && !runtime.PicaTextureCache.empty()) {
    std::cerr << "sm3dl_native_game: skipping unsupported PICA texture cache restore on Switch ("
              << runtime.PicaTextureCache.size() << " entries)\n";
  }
  ++savestateStats.LegacyPicaTextureCacheRestoreCount;
  return;
#else
  auto &api = *apiPointer;
  if (!runtime.PicaTextureCacheAvailable) {
    ++savestateStats.LegacyPicaTextureCacheRestoreCount;
    return;
  }
  if (!api.RestorePicaTextureCache(
          runtime.PicaTextureCache, &error)) {
    throw std::runtime_error(
        "savestate native PICA texture restore failed: " + error);
  }
  for (const auto &texture : runtime.PicaTextureCache) {
    savestateStats.PicaTextureBytesRestored +=
        texture.PixelBytes.size();
  }
  savestateStats.PicaTexturesRestored +=
      runtime.PicaTextureCache.size();
#endif
}

void NativeA32WindowSession::RestoreSavestatePicaColorTargets(const Sm3dlNativeGame::NativeA32SavestateRuntimeState &runtime) {
#if defined(__SWITCH__)
  if (runtime.PicaGuestFramebuffersAvailable && !runtime.PicaGuestFramebuffers.empty()) {
    std::cerr << "sm3dl_native_game: skipping unsupported PICA guest framebuffer restore on Switch ("
              << runtime.PicaGuestFramebuffers.size() << " targets)\n";
  } else if (runtime.PicaColorTargetsAvailable && !runtime.PicaColorTargets.empty()) {
    std::cerr << "sm3dl_native_game: skipping unsupported PICA color target restore on Switch ("
              << runtime.PicaColorTargets.size() << " targets)\n";
  }
  ++savestateStats.LegacyPicaColorTargetRestoreCount;
  return;
#else
  auto &submissionQueue = *submissionQueueStorage;
  auto &api = *apiPointer;
  if (runtime.PicaGuestFramebuffersAvailable) {
    // Graphics-free state: the targets are decoded from the restored
    // emulated memory at the guest extent and rebuilt at this renderer's
    // resolution, like a fresh renderer reading VRAM.
    auto &process = *processStorage;
    const auto regions = dspHleStorage->PhysicalRegions();
    const auto readPhysical = [&](uint32_t address, size_t size) {
      std::vector<uint8_t> bytes(size);
      for (const auto &region : regions) {
        if (address < region.PhysicalAddress) continue;
        const uint64_t offset = address - region.PhysicalAddress;
        if (offset + size <= region.Size &&
            process.Memory().ReadBytes(region.VirtualAddress + static_cast<uint32_t>(offset), bytes))
          return bytes;
      }
      throw std::runtime_error("savestate guest framebuffer lies outside emulated memory");
    };
    std::vector<Sm3dl::Renderer::PicaRenderTargetColorSnapshot> targets = runtime.PicaGuestFramebuffers;
    std::vector<uint32_t> restoredAddresses;
    for (auto &target : targets) {
      const uint32_t width = target.FramebufferWidth;
      const uint32_t height = target.FramebufferHeight;
      const uint8_t colorFormat = target.FramebufferColorFormat;
      const uint32_t colorBytes = colorFormat == 0 ? 4U : colorFormat == 1 ? 3U : 2U;
      target.ColorRgba8 = Fast::Renderer3ds::DecodePicaFramebuffer(
          readPhysical(target.ColorPhysicalAddress, size_t{width} * height * colorBytes), width, height,
          colorFormat);
      const uint32_t depthBytes = Fast::Renderer3ds::PicaDepthFormatBytes(target.FramebufferDepthFormat);
      if (target.DepthPhysicalAddress != 0U && depthBytes != 0U) {
        Fast::Renderer3ds::DecodePicaDepthStencil(
            readPhysical(target.DepthPhysicalAddress, size_t{width} * height * depthBytes), width, height,
            target.FramebufferDepthFormat, target.DepthValues, target.StencilValues);
      } else {
        target.DepthValues.assign(size_t{width} * height, 1.0F);
      }
      restoredAddresses.push_back(target.ColorPhysicalAddress);
      savestateStats.PicaColorTargetBytesRestored += target.ColorRgba8.size();
    }
    if (!api.RestorePicaColorTargets(targets, &error)) {
      throw std::runtime_error("savestate guest framebuffer restore failed: " + error);
    }
    submissionQueue.RestoreGpuColorRenderTargetOwnership(restoredAddresses);
    savestateStats.PicaColorTargetsRestored += restoredAddresses.size();
    return;
  }
  if (!runtime.PicaColorTargetsAvailable) {
    ++savestateStats.LegacyPicaColorTargetRestoreCount;
    return;
  }
  if (!api.RestorePicaColorTargets(
          runtime.PicaColorTargets, &error)) {
    throw std::runtime_error(
        "savestate native PICA color restore failed: " + error);
  }
  std::vector<uint32_t> restoredAddresses;
  restoredAddresses.reserve(runtime.PicaColorTargets.size());
  for (const auto &target : runtime.PicaColorTargets) {
    restoredAddresses.push_back(target.ColorPhysicalAddress);
    savestateStats.PicaColorTargetBytesRestored +=
        target.ColorRgba8.size();
  }
  submissionQueue.RestoreGpuColorRenderTargetOwnership(
      restoredAddresses);
  savestateStats.PicaColorTargetsRestored += restoredAddresses.size();
#endif
}

void NativeA32WindowSession::RestoreSavestatePicaPresentationState(const Sm3dlNativeGame::NativeA32SavestateRuntimeState &runtime) {
#if defined(__SWITCH__)
  if (runtime.PicaPresentationStateAvailable &&
      (!runtime.PicaPresentationState.DisplayImages.empty() ||
       runtime.PicaPresentationState.LastPresentedTransfer.has_value())) {
    std::cerr << "sm3dl_native_game: skipping unsupported PICA presentation state restore on Switch ("
              << runtime.PicaPresentationState.DisplayImages.size() << " images)\n";
  }
  ++savestateStats.LegacyPicaPresentationRestoreCount;
  return;
#else
  auto &api = *apiPointer;
  if (!runtime.PicaPresentationStateAvailable) {
    ++savestateStats.LegacyPicaPresentationRestoreCount;
    return;
  }
  if (!api.RestorePicaPresentationState(
          runtime.PicaPresentationState, &error)) {
    throw std::runtime_error(
        "savestate native PICA presentation restore failed: " +
        error);
  }
  for (const auto &image :
       runtime.PicaPresentationState.DisplayImages) {
    savestateStats.PicaDisplayImageBytesRestored +=
        image.ColorRgba8.size();
  }
  savestateStats.PicaDisplayImagesRestored +=
      runtime.PicaPresentationState.DisplayImages.size();
#endif
}

void NativeA32WindowSession::RestoreSavestatePicaVisualReplayState(const Sm3dlNativeGame::NativeA32SavestateRuntimeState &runtime) {
  if (!runtime.PicaVisualReplayStateAvailable) {
    picaPresentationScheduler.Reset();
    lastDependencyFlushNamespace = 0U;
    visualContinuityTracker = {};
    preparedVisualTransition.Reset();
    ClearPrePreparedStep();
    lastSubmittedPrePrepareSeq = 0U;
    latestVisualFrame.reset();
    previousVisualFrame.reset();
    retiredVisualFrame.reset();
    lastStepBottomPresents.clear();
    latestVisualTransitionContinuous = false;
    visualSampleCadence.Reset();
    displayTransfersByOutput.clear();
    DiscardLazyDisplayTransferDeferredWrites();
    lastSubmittedDrawId =
        Sm3dlNativeGame::SynchronizeRestoredPicaLastSubmittedDrawId(
            0U, submissionQueueStorage.has_value()
                    ? submissionQueueStorage->LastSubmittedDrawId()
                    : 0U);
    lastSelectedTopTransferCompletionId = 0U;
    lastSelectedTopTransfer.reset();
    ++visualContinuityEpoch;
    ++savestateStats.LegacyPicaVisualReplayRestoreCount;
    return;
  }
  Sm3dlNativeGame::Sm3dlPicaVisualReplayState state;
  if (!Sm3dlNativeGame::DecodeSm3dlPicaVisualReplayState(
          runtime.PicaVisualReplayState, state, &error) ||
      !picaPresentationScheduler.RestoreState(
          std::move(state.Scheduler)) ||
      !visualContinuityTracker.RestoreState(
          std::move(state.Continuity))) {
    throw std::runtime_error(
        "savestate native PICA visual replay restore failed: " +
        error);
  }
  retiredVisualFrame.reset();
  lastDependencyFlushNamespace = 0U;
  lastStepBottomPresents.clear();
  previousVisualFrame = state.PreviousFrame.has_value()
                            ? std::make_shared<Sm3dlNativeGame::Sm3dlPicaVisualFrame>(
                                  std::move(*state.PreviousFrame))
                            : nullptr;
  latestVisualFrame = state.LatestFrame.has_value()
                          ? std::make_shared<Sm3dlNativeGame::Sm3dlPicaVisualFrame>(
                                std::move(*state.LatestFrame))
                          : nullptr;
  latestVisualTransitionContinuous =
      state.LatestTransitionContinuous;
  preparedVisualTransition.Reset();
  ClearPrePreparedStep();
  lastSubmittedPrePrepareSeq =
      latestVisualFrame != nullptr ? latestVisualFrame->Sequence : 0U;
  PublishAsyncLatestFrame(latestVisualFrame);
  visualSampleCadence.Reset();
  if (latestVisualTransitionContinuous &&
      previousVisualFrame != nullptr &&
      latestVisualFrame != nullptr) {
    latestVisualTransitionContinuous =
        preparedVisualTransition.Prepare(*previousVisualFrame,
                                         *latestVisualFrame);
  }
  ++visualContinuityEpoch;
  displayTransfersByOutput =
      std::move(state.DisplayTransfersByOutput);
  lastSelectedTopTransferCompletionId =
      state.LastSelectedTopTransferCompletionId;
  lastSelectedTopTransfer.reset();
  if (lastSelectedTopTransferCompletionId != 0U) {
    for (const auto &[addr, xfer] : displayTransfersByOutput) {
      if (xfer.CompletionId == lastSelectedTopTransferCompletionId) {
        auto restored = xfer;
        if (hostServicesStorage.has_value()) {
          if (const auto topFb = hostServicesStorage->TopFramebuffer(); topFb.has_value()) {
            if (Sm3dlNativeGame::Sm3dlPicaDisplayTransferCovers(restored.Transfer, topFb->AddressLeft)) {
              Sm3dlNativeGame::ApplySm3dlFramebufferScanoutCrop(restored, topFb->AddressLeft, 240U, 400U);
            } else if (topFb->AddressRight != topFb->AddressLeft &&
                       Sm3dlNativeGame::Sm3dlPicaDisplayTransferCovers(restored.Transfer, topFb->AddressRight)) {
              Sm3dlNativeGame::ApplySm3dlFramebufferScanoutCrop(restored, topFb->AddressRight, 240U, 400U);
            }
          }
        }
        lastSelectedTopTransfer = std::move(restored);
        break;
      }
    }
  }
  lastSubmittedDrawId =
      Sm3dlNativeGame::SynchronizeRestoredPicaLastSubmittedDrawId(
          state.LastSubmittedDrawId,
          submissionQueueStorage.has_value()
              ? submissionQueueStorage->LastSubmittedDrawId()
              : 0U);
  savestateStats.PicaVisualReplayBytesRestored +=
      runtime.PicaVisualReplayState.size();
}

NativeA32WindowSession::SaveStateOutcome
NativeA32WindowSession::FailSave(std::string message) {
  std::cerr << "sm3dl_native_game: " << message << '\n';
  ++savestateStats.SaveFailureCount;
  lastSavestateMessage = std::move(message);
  return SaveStateOutcome::Failed;
}

NativeA32WindowSession::SaveStateOutcome
NativeA32WindowSession::SaveState(const std::filesystem::path &path, bool withSettings,
                                  const std::string *storedSettings) {
#if defined(__SWITCH__)
  const bool useAsyncSave =
      launch.ConvertStatePath.empty() && launch.SavestateActions.empty() &&
      !launch.SaveStateFrameAvailable;
  // The previous interactive save (or rolling auto-save) is still being
  // compressed and written by its worker. Capturing now would have to wait for
  // it on the game thread (up to a second of frozen picture and faded audio);
  // the request is retried at the next frame boundary, and the game keeps
  // running until the worker is done.
  if (useAsyncSave &&
      (Sm3dlNativeGame::IsAsyncSavestatePending() ||
       Sm3dlNativeGame::IsAutoSavestatePending())) {
    return SaveStateOutcome::Deferred;
  }
  StarboardCtr::HdRumble::SilenceForBlockingIo();
  const bool willBlockForAudioFade = !useAsyncSave;
#else
  StarboardCtr::HdRumble::SilenceForBlockingIo();
  const bool willBlockForAudioFade = true;
#endif
  struct ScopedAudioFadeGuard {
    bool Active = false;
    bool WasSuspended = false;
    ~ScopedAudioFadeGuard() {
      if (Active) {
        Sm3dlNativeGame::SetHostAudioSuspended(WasSuspended);
      }
    }
  } audioFadeGuard;
  if (willBlockForAudioFade && hostAudioStream != nullptr) {
    audioFadeGuard.Active = true;
    audioFadeGuard.WasSuspended = Sm3dlNativeGame::HostAudioSuspended();
    if (!audioFadeGuard.WasSuspended) {
      Sm3dlNativeGame::SetHostAudioSuspended(true);
      hostAudioStream->Pump();
      if (audioPlayer != nullptr && audioPlayer->IsInitialized() &&
          audioPlayer->Buffered() > 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(6));
      }
    }
  }
  auto &hostServices = *hostServicesStorage;
  auto &frameRatePolicy = *frameRatePolicyStorage;
  auto &process = *processStorage;
  auto &submissionQueue = *submissionQueueStorage;
  auto &api = *apiPointer;
  auto &dspHle = *dspHleStorage;
  auto &presentationScheduler = *presentationSchedulerStorage;
  // File reads that a host worker is making for waiting guest threads are
  // completed first: their replies and the woken threads belong in the state
  // (a thread saved while it waits for the worker would never wake again).
  hostServices.DrainParkedFileReads();
  // The GX worker has nothing left and its finished requests are delivered:
  // the frontend, the queue and guest memory are the game thread's alone.
  (void)hostServices.SynchronizePicaAsync(process.Memory());
  // If the GX worker just finished a command list on an in-between frame,
  // drain it through the normal submission path so the queue is quiescent
  // before capturing state (prevents spurious quiescence rejections).
  if (!submissionQueue.IsQuiescent()) {
    std::string drainError;
    if (!DrainSubmittedPicaWork(&drainError)) {
      return FailSave("native PICA drain before savestate failed: " + drainError);
    }
  }
#if !defined(__SWITCH__)
  // Barrier: desktop savestates read back renderer-owned PICA color targets.
  // Switch backends skip VRAM color-target readback, so draining the render
  // stream on Switch only adds an unnecessary GPU/render-thread stall.
  renderStream.Drain();
#endif
  // Leaving the game: discarded render commands left that state incomplete.
  if (renderStream.ShutdownRequested()) return SaveStateOutcome::Deferred;
  Sm3dlNativeGame::HangWatch::Advance();
  const auto started = std::chrono::steady_clock::now();
  Sm3dlNativeGame::NativeA32SavestateRuntimeState runtime;
  runtime.FrameCount = frameCount;
  runtime.RefreshTickRemainder = refreshTickRemainder;
  runtime.NextVblankTick = nextVblankTick;
  runtime.ProcessRunKind = static_cast<uint32_t>(processResult.Kind);
  runtime.GameplayClockAvailable = true;
  runtime.GameplayTiming = frameRateContract.Mode;
  runtime.GameplayClock =
      frameRatePolicy.GameplayClock().CaptureState();
  runtime.PresentationSchedulerAvailable = true;
  runtime.PresentationScheduler = presentationScheduler.CaptureState();
  runtime.FrameRatePolicyTemporalStateAvailable = true;
  runtime.FrameRatePolicyTemporalState =
      frameRatePolicy.CaptureTemporalState();
  if (const auto &cheats = StarboardCtr::GetTitleHooks().Cheats;
      cheats.SaveStateBlob != nullptr) {
    std::array<uint8_t, 512U> blob{};
    const size_t n = cheats.SaveStateBlob(blob.data(), blob.size());
    if (n > 0U && n <= blob.size()) {
      runtime.TitleCheatsStateAvailable = true;
      runtime.TitleCheatsState.assign(
          blob.begin(), blob.begin() + static_cast<std::ptrdiff_t>(n));
    }
  }
  // Presentation state (visual replay, interpolation targets, display
  // images) is not the game moment: the restoring session starts its
  // presentation afresh and the next guest frame rebuilds it.
  // Graphics-free state, like an Azahar state after its rasterizer flush:
  // the game's render targets (the native namespace) are written at their
  // native extent and formats into the saved copy of emulated memory (VRAM),
  // and only their identities travel. GPU copies the game made are already in
  // memory (the memory capture resolves deferred writes). No texture cache,
  // interpolation target or display image is saved: the restoring renderer
  // rebuilds them from memory and the next frame.
  {
    std::vector<Sm3dl::Renderer::PicaRenderTargetColorSnapshot> targets;
    bool capturedTargets = api.CapturePicaColorTargets(targets, &error);
#if defined(__SWITCH__)
    if (!capturedTargets &&
        error.find("does not capture native PICA color targets") != std::string::npos) {
      // Switch backends (deko3d / GL) do not implement VRAM color-target readback.
      // Save CPU/RAM/HLE/PICA-register state without guest framebuffer overlays;
      // RestoreSavestatePicaColorTargets skips cleanly when unavailable and the
      // next guest frame renders fresh.
      error.clear();
      targets.clear();
      runtime.PicaGuestFramebuffersAvailable = false;
    } else
#endif
    if (!capturedTargets) {
      return FailSave("native PICA color capture failed: " + error);
    } else {
      const auto regions = dspHleStorage->PhysicalRegions();
      const auto virtualAddress = [&](uint32_t address, size_t size) -> std::optional<uint32_t> {
        for (const auto &region : regions) {
          if (address < region.PhysicalAddress) continue;
          const uint64_t offset = address - region.PhysicalAddress;
          if (offset + size <= region.Size) return region.VirtualAddress + static_cast<uint32_t>(offset);
        }
        return std::nullopt;
      };
      try {
        for (auto &target : targets) {
          if (target.RenderTargetNamespace != kNativeDependencyRenderTargetNamespace) continue;
          if (target.RenderScalePermille != Fast::Renderer3ds::kPicaGuestExtentRenderScalePermille ||
              target.ImageWidth != target.FramebufferWidth || target.ImageHeight != target.FramebufferHeight) {
            return FailSave("native PICA color capture is not at the guest extent");
          }
          auto color = Fast::Renderer3ds::EncodePicaFramebuffer(
              target.ColorRgba8, target.ImageWidth, target.ImageHeight, target.FramebufferWidth,
              target.FramebufferHeight, target.FramebufferColorFormat);
          const auto colorAddress = virtualAddress(target.ColorPhysicalAddress, color.size());
          if (!colorAddress) return FailSave("native PICA color target lies outside emulated memory");
          // A target the CPU wrote after its last draw was abandoned: its memory
          // holds game data now (SM3DL W1-1 heap objects), not the GPU image.
          if (!submissionQueue.RenderTargetWrittenSinceDraw(target.ColorPhysicalAddress)) {
            savestateStats.PicaColorTargetBytesCaptured += color.size();
            runtime.GuestMemoryOverlays.push_back({*colorAddress, std::move(color)});
          }
          if (target.DepthPhysicalAddress != 0U &&
              !submissionQueue.RenderTargetWrittenSinceDraw(target.DepthPhysicalAddress) &&
              Fast::Renderer3ds::PicaDepthFormatBytes(target.FramebufferDepthFormat) != 0U &&
              target.DepthValues.size() == size_t{target.ImageWidth} * target.ImageHeight) {
            auto depth = Fast::Renderer3ds::EncodePicaDepthStencil(
                target.DepthValues, target.StencilValues, target.ImageWidth, target.ImageHeight,
                target.FramebufferDepthFormat);
            const auto depthAddress = virtualAddress(target.DepthPhysicalAddress, depth.size());
            if (!depthAddress) return FailSave("native PICA depth target lies outside emulated memory");
            runtime.GuestMemoryOverlays.push_back({*depthAddress, std::move(depth)});
          }
          target.ColorRgba8.clear();
          target.DepthValues.clear();
          target.StencilValues.clear();
          runtime.PicaGuestFramebuffers.push_back(std::move(target));
        }
      } catch (const std::exception &exception) {
        return FailSave(std::string("native PICA framebuffer encode failed: ") + exception.what());
      }
      runtime.PicaGuestFramebuffersAvailable = true;
      savestateStats.PicaColorTargetsCaptured += runtime.PicaGuestFramebuffers.size();
    }
  }
  if (storedSettings != nullptr) {
    runtime.HostSettingsAvailable = true;
    runtime.HostSettingsJson = *storedSettings;
  } else if (withSettings) {
    runtime.HostSettingsAvailable = true;
    runtime.HostSettingsJson =
        Sm3dlNativeGame::CaptureSavestateSettings(SavestateSettingsOwners());
  }
  if (!saveDataDirectory.empty()) {
    Sm3dlNativeGame::HangWatch::Advance();
    auto *saveJournalMut = TryGetSaveJournal(hostServices);
    if (!Sm3dlNativeGame::CaptureCtrSaveDataSnapshot(
            saveDataDirectory, saveJournalMut, &runtime.SaveDataSnapshot,
            &error)) {
      autoSaveDataSnapshotCache.Invalidate();
      return FailSave("save data snapshot capture failed: " + error);
    }
    if (saveJournalMut != nullptr &&
        !saveJournalMut->HasPendingAsyncCommits()) {
      autoSaveDataSnapshotCache.SaveDir = saveDataDirectory;
      autoSaveDataSnapshotCache.Journal = saveJournalMut;
      autoSaveDataSnapshotCache.Generation =
          hostServices.SaveDataMutationGeneration();
      autoSaveDataSnapshotCache.Snapshot =
          std::make_shared<Sm3dlNativeGame::CtrSaveDataSnapshot>(
              runtime.SaveDataSnapshot);
      autoSaveDataSnapshotCache.Valid = true;
    } else {
      autoSaveDataSnapshotCache.Invalidate();
    }
  }
  Sm3dlNativeGame::HangWatch::Advance();
  Sm3dlNativeGame::NativeA32SavestateIoResult ioResult;
#if defined(__SWITCH__)
  const bool savedOk =
      useAsyncSave
          ? Sm3dlNativeGame::SaveNativeA32StateFastStreamingAsync(
                path, savestateCompatibility, runtime, process, hostServices,
                picaFrontend, submissionQueue, dspHle, &ioResult, &error)
          : Sm3dlNativeGame::SaveNativeA32State(
                path, savestateCompatibility, runtime, process, hostServices,
                picaFrontend, submissionQueue, dspHle, &ioResult, &error);
#else
  const bool savedOk = Sm3dlNativeGame::SaveNativeA32State(
      path, savestateCompatibility, runtime, process, hostServices, picaFrontend,
      submissionQueue, dspHle, &ioResult, &error);
#endif
  if (!savedOk) {
    return FailSave("savestate save failed: " + error);
  }
  Sm3dlNativeGame::HangWatch::Advance();
  ++savestateStats.SaveCount;
  savestateStats.SaveBytes += ioResult.FileBytes;
  savestateStats.LastSemanticFingerprint = ioResult.SemanticFingerprint;
  savestateStats.SaveSeconds += SecondsSince(started);
  savestateStats.CaptureSeconds += ioResult.CaptureSeconds;
  savestateStats.EncodeSeconds += ioResult.EncodeSeconds;
  savestateStats.WriteSeconds += ioResult.IoSeconds;
  std::cout << "sm3dl_native_game: saved state at frame " << frameCount
            << " to " << path.string() << '\n';
  lastSavestateMessage.clear();
  return SaveStateOutcome::Saved;
}

bool NativeA32WindowSession::LoadState(const std::filesystem::path &path,
                                       bool applySettings) {
  StarboardCtr::HdRumble::SilenceForBlockingIo();
  Sm3dlNativeGame::SettingsMenuRuntime::CloseMiiPicker();
  // Smoothly fade audio to digital silence BEFORE blocking on SDMC I/O,
  // decompression, and PICA reset so loading a save state never clicks or
  // buzzes; Flush() while menu-paused resets fade progress to 0 so the loaded
  // state glides back in cleanly over 100 ms.
  struct ScopedLoadAudioFade {
    bool Active = false;
    bool WasSuspended = false;
    ~ScopedLoadAudioFade() {
      if (Active) {
        Sm3dlNativeGame::SetHostAudioSuspended(WasSuspended);
      }
    }
  } loadAudioFade;
  if (hostAudioStream != nullptr) {
    loadAudioFade.Active = true;
    loadAudioFade.WasSuspended = Sm3dlNativeGame::HostAudioSuspended();
    if (!loadAudioFade.WasSuspended) {
      Sm3dlNativeGame::SetHostAudioSuspended(true);
      hostAudioStream->Pump();
      if (audioPlayer != nullptr && audioPlayer->IsInitialized() &&
          audioPlayer->Buffered() > 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(6));
      }
    }
  }
  auto &hostServices = *hostServicesStorage;
  auto &process = *processStorage;
  auto &submissionQueue = *submissionQueueStorage;
  auto &api = *apiPointer;
  auto &dspHle = *dspHleStorage;
  auto &realtimePacer = *realtimePacerStorage;
  // As in SaveState: nothing of the state about to be replaced is with the
  // GX worker.
  (void)hostServices.SynchronizePicaAsync(process.Memory());
  // Drain any pending PICA batch produced by the GX worker (e.g. when Settings
  // or Rewind was opened on an in-between frame) so LoadNativeA32State always
  // sees a quiescent boundary while keeping live state intact if loading fails.
  if (!submissionQueue.IsQuiescent()) {
    std::string drainError;
    (void)DrainSubmittedPicaWork(&drainError);
  }
  // Barrier: loading resets renderer-owned state.
  renderStream.Drain();
  if (renderStream.ShutdownRequested()) {
    lastSavestateMessage = "renderer is shutting down";
    return false;
  }
  Sm3dlNativeGame::HangWatch::Advance();
  const auto started = std::chrono::steady_clock::now();
  Sm3dlNativeGame::NativeA32SavestateRuntimeState runtime;
  Sm3dlNativeGame::NativeA32SavestateIoResult ioResult;
  std::filesystem::path preloadBackupDir;
  bool saveDataApplied = false;
  auto *saveJournal = TryGetSaveJournal(hostServices);
  Sm3dlNativeGame::NativeA32SavestateLoadHooks loadHooks;
  loadHooks.BeforeRestore =
      [&](const Sm3dlNativeGame::NativeA32SavestateRuntimeState &validatedRuntime,
          std::string *hookError) {
        if (validatedRuntime.SaveDataSnapshot.Present && !saveDataDirectory.empty()) {
          Sm3dlNativeGame::HangWatch::Advance();
          Sm3dlNativeGame::CtrSaveDataSnapshot currentDiskSnapshot;
          std::string inspectError;
          const bool diskAlreadyMatches =
              Sm3dlNativeGame::CaptureCtrSaveDataSnapshot(
                  saveDataDirectory, saveJournal, &currentDiskSnapshot,
                  &inspectError) &&
              SaveDataSnapshotsEqual(currentDiskSnapshot,
                                     validatedRuntime.SaveDataSnapshot);
          if (!diskAlreadyMatches) {
            if (!Sm3dlNativeGame::CreateCtrPreloadSaveBackup(
                    saveDataDirectory, saveJournal, &preloadBackupDir, hookError)) {
              return false;
            }
            Sm3dlNativeGame::HangWatch::Advance();
            if (!Sm3dlNativeGame::ApplyCtrSaveDataSnapshotAtomically(
                    saveDataDirectory, validatedRuntime.SaveDataSnapshot,
                    saveJournal, preloadBackupDir, hookError)) {
              return false;
            }
            saveDataApplied = true;
            Sm3dlNativeGame::HangWatch::Advance();
          }
        }
        return true;
      };
  if (!Sm3dlNativeGame::LoadNativeA32State(
          path, savestateCompatibility, runtime, process, hostServices,
          picaFrontend, submissionQueue, dspHle, &ioResult, &error, &loadHooks)) {
    if (saveDataApplied && !preloadBackupDir.empty()) {
      std::string rollbackError;
      (void)Sm3dlNativeGame::RestoreCtrSaveDataFromBackup(
          saveDataDirectory, preloadBackupDir, saveJournal, &rollbackError);
    }
    std::cerr << "sm3dl_native_game: savestate load failed: " << error
              << '\n';
    lastSavestateMessage = error;
    return false;
  }
  try {
    // Settings first: the renderer restore below rebuilds the saved content at
    // the scale they select.
    ApplyLoadedSavestateSettings(runtime, applySettings);
    picaCompositionTracker.Reset();
    const auto restoredGravity = hostServices.HidRuntimeProfile().LastAccelerometer;
    nativeControlPollingState.VirtualMotion.RestoreGravity(
        {static_cast<float>(restoredGravity[0]), static_cast<float>(restoredGravity[1]),
         static_cast<float>(restoredGravity[2])});
    nativeControlPollingState.PendingMouseDeltaX = 0;
    nativeControlPollingState.PendingMouseDeltaY = 0;
    nativeControlPollingState.PendingInputSeconds = 0.0;
    Sm3dlNativeGame::HangWatch::Advance();
    {
      bool picaResetOk = true;
      bool titleResetOk = true;
      std::string resetError;
      if (!renderStream.ShutdownRequested()) {
        // Submit + Drain runs on the render worker thread in worker mode
        // (owning the GL context or Deko3D command buffer) and synchronously
        // on the caller in inline mode.
        renderStream.Submit([&] {
          picaResetOk = api.ResetPicaState(&resetError);
          if (picaResetOk && titleRenderBackend != nullptr) {
            titleResetOk = titleRenderBackend->ResetTitleState(&resetError);
          }
        });
        renderStream.Drain();
      }
      if (!picaResetOk) {
        error = std::move(resetError);
        throw std::runtime_error(
            "native PICA reset after savestate load failed: " + error);
      }
      if (!titleResetOk) {
        error = std::move(resetError);
        throw std::runtime_error(
            "Starboard renderer reset after savestate load failed: " + error);
      }
    }
    Sm3dlNativeGame::HangWatch::Advance();
    RestoreSavestatePicaTextureCache(runtime);
    RestoreSavestatePicaColorTargets(runtime);
    RestoreSavestatePicaPresentationState(runtime);
    if (hostAudioStream != nullptr) {
      hostAudioStream->Flush();
    } else if (audioPlayer != nullptr && audioPlayer->IsInitialized()) {
      audioPlayer->Flush();
    }
    if (hostAudioResampler.has_value()) {
      hostAudioResampler->Reset();
      hostAudioQueueEstimate = -1.0;
    }
    frameCount = runtime.FrameCount;
    rightEyeSkip.NoteStateRestored();
    widescreenFrustum.NoteStateRestored();
    if (const auto &cheats = StarboardCtr::GetTitleHooks().Cheats;
        runtime.TitleCheatsStateAvailable && !runtime.TitleCheatsState.empty() &&
        cheats.NoteStateRestoredWithBlob != nullptr) {
      cheats.NoteStateRestoredWithBlob(runtime.TitleCheatsState.data(),
                                       runtime.TitleCheatsState.size());
    } else if (cheats.NoteStateRestored != nullptr) {
      cheats.NoteStateRestored();
    }
    refreshTickRemainder = runtime.RefreshTickRemainder;
    nextVblankTick = runtime.NextVblankTick;
    processResult = {};
    processResult.Kind = static_cast<Sm3dlNativeGame::NativeA32ProcessRunKind>(
        runtime.ProcessRunKind);
    RestoreSavestateTiming(runtime);
    if (singleScreenComposerStorage) {
      singleScreenComposerStorage->ResetForStateLoad();
    }
    if (widescreenFilterStorage.has_value()) {
      widescreenFilterStorage->ResetForStateLoad();
    }
    if (titleProfile.BottomScreenAutoHideAfterBoot) {
      bottomScreenAutoHiddenAfterBoot = true;
      bottomScreenBootMenuOpened = true;
    }
    bottomScreenOverlayTabs.Reset();
    bottomScreenCursorActive = false;
    centeredOverlayOpenProgress = 0.0F;
    centeredOverlayWasAutoModal = false;
    if (titleProfile.BottomScreenPictureInPicture &&
        titleProfile.BottomScreenCenteredOverlay) {
      const int styleNow =
          Sm3dlNativeGame::SettingsMenuRuntime::BottomScreenStyle();
      bottomScreenStyleLast = styleNow;
      bottomScreenPictureInPictureVisible = (styleNow != 0);
    }
    guestRefreshInterrupted = false;
    halfStepArmed = false;
    interruptedRefreshSeconds = 0.0;
    pairCadence.Reset();
    reserveItemShortcutState = {};
    mapWorldShortcutState = {};
    dockedTouchNav.Reset();
    rightStickDpadState = {};
    crouchJumpBufferState = {};
    // Re-bind build signatures and re-sync vtable hooks against restored RAM
    // immediately so the very next guest refresh never hits a synthetic hook
    // PC with a cleared mBuild pointer.
    UpdateWidescreenFrustum(process.Memory());
    if (const auto &cheats = StarboardCtr::GetTitleHooks().Cheats;
        cheats.Update != nullptr) {
      cheats.Update(MakeTitleCheatMemory(process.Memory()));
    }
    picaFrontend.SetPacketSink(
        singleScreenComposerStorage.has_value()
            ? static_cast<Sm3dlNativeGame::Sm3dlPicaPacketSink *>(&*singleScreenComposerStorage)
            : (widescreenFilterStorage.has_value()
                   ? static_cast<Sm3dlNativeGame::Sm3dlPicaPacketSink *>(&*widescreenFilterStorage)
                   : &submissionQueue));
    nativeCandidateDispatch.StartButtonLatch = {};
    sceneViewProbe.Reset();
    publishedEmptySceneView = false;
    hasSubmittedSceneViewState = false;
    sceneEnvironment->ObserveScene(std::nullopt);
    Fast::Sm3dl::GrassInteractionBridge::Instance().Reset();
    temporalEventLedger.Reset();
    lastPublishedSceneViewSerial = 0;
    picaPresentationScheduler.Reset();
    lastDependencyFlushNamespace = 0U;
    visualContinuityTracker = {};
    preparedVisualTransition.Reset();
    ClearPrePreparedStep();
    lastSubmittedPrePrepareSeq = 0U;
    latestVisualFrame.reset();
    previousVisualFrame.reset();
    retiredVisualFrame.reset();
    lastStepBottomPresents.clear();
    latestVisualTransitionContinuous = false;
    visualFrameSampleScratch = {};
    visualFrameStepViewScratch = {};
    displayTransfersByOutput.clear();
    DiscardLazyDisplayTransferDeferredWrites();
    drainedDraws.clear();
    drainedCompletions.clear();
    drainedDisplayTransfers.clear();
    drainedMemoryFills.clear();
    lastSubmittedDrawId = submissionQueue.LastSubmittedDrawId();
    lastSelectedTopTransferCompletionId = 0;
    lastSelectedTopTransfer.reset();
    ++visualContinuityEpoch;
    RestoreSavestatePicaVisualReplayState(runtime);
    lastSubmittedDrawId =
        Sm3dlNativeGame::SynchronizeRestoredPicaLastSubmittedDrawId(
            lastSubmittedDrawId, submissionQueue.LastSubmittedDrawId());
    holdPreservedTopAfterSavestateLoad = displayTransfersByOutput.empty();
    autoSavestateScheduler.Reset();
    autoSaveDataSnapshotCache.Invalidate();
    Sm3dlNativeGame::InvalidateAutoSavestateShadowMirror();
    autoSaveThumbArmed = false;
    autoSaveThumbWaitFrames = 0;
    autoSaveThumbReady = false;
    autoSaveQuiescentDeferFrames = 0;
    autoSaveShadowPrepFrames = 0;
    autoSaveThumbWidth = 0U;
    autoSaveThumbHeight = 0U;
    PreMaterializeStateFor(this).Reset();
    consecutiveZeroDrawRefreshes = 0U;
    lastFrameOpaqueBlackout = false;
    curtainHdReadiness.Reset();
    Fast::Deko3d::SetCurtainHdDrainActive(false);
    pcmContinuityDiagnostics = {};
    realtimePacer.ResetDeadline();
    lastPresentationTime = std::chrono::steady_clock::now();
    Sm3dlNativeGame::HangWatch::Advance();
  } catch (...) {
    if (saveDataApplied && !preloadBackupDir.empty() && !saveDataDirectory.empty()) {
      std::string rollbackError;
      if (!Sm3dlNativeGame::RestoreCtrSaveDataFromBackup(
              saveDataDirectory, preloadBackupDir, saveJournal, &rollbackError)) {
        std::cerr << "sm3dl_native_game: save data rollback after load error failed: "
                  << rollbackError << '\n';
      }
    }
    throw;
  }
  ++savestateStats.LoadCount;
  savestateLoadGeneration.fetch_add(1U, std::memory_order_release);
  savestateStats.LoadBytes += ioResult.FileBytes;
  savestateStats.LoadSeconds += SecondsSince(started);
  savestateStats.ReadSeconds += ioResult.IoSeconds;
  savestateStats.DecodeSeconds += ioResult.DecodeSeconds;
  savestateStats.RestoreSeconds += ioResult.RestoreSeconds;
  std::cout << "sm3dl_native_game: loaded state at frame " << frameCount
            << " from " << path.string() << '\n';
  return true;
}

void NativeA32WindowSession::ApplyLoadedSavestateSettings(
    const Sm3dlNativeGame::NativeA32SavestateRuntimeState &runtime,
    bool applySettings) {
  lastSavestateMessage.clear();
  if (!applySettings) return;
  if (!runtime.HostSettingsAvailable) {
    lastSavestateMessage = "this state has no saved settings; current settings kept";
    std::cout << "sm3dl_native_game: savestate settings: none stored\n";
    return;
  }
  const auto applied = Sm3dlNativeGame::ApplySavestateSettings(
      runtime.HostSettingsJson, SavestateSettingsOwners());
  for (const auto &line : applied.Lines) {
    std::cout << "sm3dl_native_game: savestate settings: " << line << '\n';
    lastSavestateMessage += (lastSavestateMessage.empty() ? "" : "\n") + line;
  }
}

Sm3dlNativeGame::SavestateSettingsOwners
NativeA32WindowSession::SavestateSettingsOwners() const {
  return {controlConfigRuntime, languageSettings};
}

void NativeA32WindowSession::ServiceSavestateRequests() {
  {
    bool asyncOk = true;
    std::string asyncErr;
    if (Sm3dlNativeGame::ConsumeAsyncSavestateCompleted(&asyncOk, &asyncErr)) {
      if (!asyncOk) {
        const std::string msg = "Save state failed: " + asyncErr;
        std::cerr << "sm3dl_native_game: " << msg << '\n';
        Fast::Sm3dl::PostHostNotice(msg, true);
        savestateLibrary->Report(false, msg);
        Sm3dlNativeGame::SettingsMenuRuntime::NotifyStatusToast(msg);
      }
      Sm3dlNativeGame::SettingsMenuRuntime::RefreshSavestateSlots();
    }
  }
  auto request = savestateLibrary->TakeRequest();
  if (!request.has_value()) return;
  const bool interactive = launch.SavestateActions.empty();
  const bool bannerAlreadyShown =
      Sm3dlNativeGame::SettingsMenuRuntime::ConsumeSavestateBannerShown();
  const bool hotLoadReady =
      request->Kind == Sm3dlNativeGame::SavestateRequestKind::Load &&
      [&]() -> bool {
        const auto candidate = request->Path.empty()
                                   ? savestateLibrary->LastState()
                                   : std::optional(request->Path);
        return candidate.has_value() &&
               Sm3dlNativeGame::HasHotSavestateCache(*candidate);
      }();
  if (interactive && !bannerAlreadyShown && !hotLoadReady) {
    // Present one visible "Saving state..." / "Loading state..." banner frame
    // before blocking on disk I/O so interactive savestate operations never
    // appear hung.
    Sm3dlNativeGame::SettingsMenuRuntime::NotifyStatusToast(
        request->Kind == Sm3dlNativeGame::SavestateRequestKind::Save
            ? "Saving state..."
            : "Loading state...",
        10.0F);
    Sm3dlNativeGame::SettingsMenuRuntime::MarkSavestateBannerShown();
    savestateLibrary->Request(*request);
    return;
  }
  const auto report = [&](bool success, std::string message) {
    std::cout << "sm3dl_native_game: savestate request "
              << (success ? "succeeded" : "failed") << ": " << message << '\n';
    Fast::Sm3dl::PostHostNotice(message, !success);
    savestateLibrary->Report(success, std::move(message));
    Sm3dlNativeGame::SettingsMenuRuntime::RefreshSavestateSlots();
  };
  const auto fileName = [](const std::filesystem::path &path) {
    const auto text = path.filename().u8string();
    return std::string(text.begin(), text.end());
  };
  if (request->Kind == Sm3dlNativeGame::SavestateRequestKind::Save) {
    // A scripted save may name its file (--savestate-action FRAME:save:PATH).
    const auto path = request->Path.empty()
                          ? savestateLibrary->NewStatePath(request->WithSettings)
                          : request->Path;
#if !defined(__SWITCH__)
    std::error_code directoryError;
    std::filesystem::create_directories(path.parent_path(), directoryError);
    if (directoryError) {
      report(false, "Save state failed: cannot create the folder (" +
                        directoryError.message() + ")");
      return;
    }
#endif
    switch (SaveState(path, request->WithSettings)) {
    case SaveStateOutcome::Deferred:
      ++savestateStats.SaveDeferralCount;
      Sm3dlNativeGame::SettingsMenuRuntime::MarkSavestateBannerShown();
      savestateLibrary->Request(*request);  // Retried at the next boundary.
      return;
    case SaveStateOutcome::Failed:
      report(false, "Save state failed: " + lastSavestateMessage);
      return;
    case SaveStateOutcome::Saved:
      savestateLibrary->SetLastState(path);
      report(true, std::string(request->WithSettings ? "State and settings saved: "
                                                     : "State saved: ") +
                       fileName(path));
      return;
    }
    return;
  }
  const auto path = request->Path.empty() ? savestateLibrary->LastState()
                                          : std::optional(request->Path);
  if (!path.has_value()) {
    report(false, "No save state to load yet");
    return;
  }
  // When the requested slot is already in the hot RAM cache (including a
  // pending async save snapshot), restore immediately without blocking on the
  // background Zstd disk write or touching the SD card.
  if (!Sm3dlNativeGame::HasHotSavestateCache(*path)) {
    (void)Sm3dlNativeGame::JoinPendingAsyncSavestate();
    bool asyncOk = true;
    std::string asyncError;
    if (Sm3dlNativeGame::ConsumeAsyncSavestateCompleted(&asyncOk, &asyncError) && !asyncOk) {
      report(false, "Save state failed: " + asyncError);
      return;
    }
    std::error_code existsError;
    if (!std::filesystem::is_regular_file(*path, existsError)) {
      report(false, "Save state not found: " + fileName(*path));
      return;
    }
  }
  if (!LoadState(*path, request->WithSettings)) {
    report(false, "Load failed: " + lastSavestateMessage);
    return;
  }
  savestateLibrary->SetLastState(*path);
  std::string message = (request->WithSettings ? "State and settings loaded: "
                                               : "State loaded: ") +
                        fileName(*path);
  if (!lastSavestateMessage.empty()) message += "\n" + lastSavestateMessage;
  report(true, std::move(message));
}

void NativeA32WindowSession::ServiceAutoSavestate(double dtSeconds,
                                                  bool hostGuiVisible,
                                                  bool preRefreshQuiescentPass) {
  if (savestateLibrary == nullptr) {
    return;
  }
  auto &preMat = PreMaterializeStateFor(this);
  if (preRefreshQuiescentPass && autoSaveQuiescentDeferFrames <= 0 &&
      !autoSaveThumbArmed && !autoSaveThumbReady && !preMat.Active) {
    return;
  }
  {
    bool autoOk = true;
    std::filesystem::path autoPath;
    std::string autoErr;
    if (Sm3dlNativeGame::ConsumeAutoSavestateCompleted(&autoOk, &autoPath,
                                                       &autoErr)) {
      inFlightAutoSaveRingIndex = -1;
      if (autoOk) {
        // Ring update + PruneAutoSaves already executed on the Core-2 worker
        // thread via OnWriteSucceededBackground. Mark slot cache dirty with
        // zero SD I/O; RefreshSavestateSlots() refreshes immediately only when
        // Settings is open on the Save states tab, keeping gameplay and opens
        // onto other tabs completely free of microSD stalls.
        Sm3dlNativeGame::SettingsMenuRuntime::RefreshSavestateSlots();
        if (Sm3dlNativeGame::SettingsMenuRuntime::AutoSaveToastOn()) {
          Sm3dlNativeGame::SettingsMenuRuntime::NotifyStatusToast(
              "Auto-saved", 1.8F,
              Sm3dlNativeGame::SettingsMenuRuntime::StatusToastStyle::SubtleTopRight);
        }
      } else {
        std::cerr << "sm3dl_native_game: background auto-savestate failed: "
                  << autoErr << '\n';
      }
    }
  }

  const int intervalSeconds =
      Sm3dlNativeGame::SettingsMenuRuntime::AutoSaveIntervalSeconds();
  if (intervalSeconds <= 0) {
    autoSavestateScheduler.Reset();
    autoSaveThumbArmed = false;
    autoSaveThumbWaitFrames = 0;
    autoSaveThumbReady = false;
    autoSaveQuiescentDeferFrames = 0;
    autoSaveShadowPrepFrames = 0;
    autoSaveThumbWidth = 0U;
    autoSaveThumbHeight = 0U;
    preMat.Reset();
    return;
  }

  auto &hostServices = *hostServicesStorage;
  auto &process = *processStorage;
  auto &submissionQueue = *submissionQueueStorage;
  auto &api = *apiPointer;
  auto &dspHle = *dspHleStorage;
  auto &frameRatePolicy = *frameRatePolicyStorage;
  auto &presentationScheduler = *presentationSchedulerStorage;

  auto *saveJournalMut = TryGetSaveJournal(hostServices);
  const uint64_t saveMutationGen = hostServices.SaveDataMutationGeneration();
  if (!saveDataDirectory.empty() && saveJournalMut != nullptr) {
    (void)Sm3dlNativeGame::TryAdoptWarmedAutoSavestateSaveData(
        saveDataDirectory, saveJournalMut, saveMutationGen,
        &autoSaveDataSnapshotCache);
  }

  bool bootOrTitle = (frameCount < 180U);
  if (singleScreenComposerStorage.has_value()) {
    const auto scene = singleScreenComposerStorage->Scene();
    bootOrTitle = bootOrTitle ||
                  (scene != Sm3dlNativeGame::CtrSingleScreenScene::Course &&
                   scene != Sm3dlNativeGame::CtrSingleScreenScene::Map);
  } else if (titleProfile.BottomScreenAutoHideAfterBoot &&
             !bottomScreenAutoHiddenAfterBoot) {
    bootOrTitle = true;
  }
  if (const auto &cheats = StarboardCtr::GetTitleHooks().Cheats;
      cheats.CurrentModeMarker != nullptr) {
    if (const char *mode = cheats.CurrentModeMarker(); mode != nullptr) {
      const std::string_view mv(mode);
      if (mv == "boot" || mv == "title" || mv == "file_select" ||
          mv == "loading" || mv == "menu") {
        bootOrTitle = true;
      }
    }
  }

  // Strictly non-blocking PICA quiescence check: never call SynchronizePicaAsync
  // (WaitIdle) or DrainSubmittedPicaWork on Core 0 for background auto-saves.
  // If an async GX job is still running at frame end, defer cleanly to the next
  // quiescent pre-refresh boundary before new GX commands are queued.
  if (!hostServices.IsPicaAsyncBusy() && hostServices.HasFinishedPicaAsyncJobs()) {
    (void)hostServices.DeliverFinishedPicaJobs(process.Memory());
  }
  const bool picaQuiescentNow =
      !hostServices.IsPicaAsyncBusy() && submissionQueue.IsQuiescent();

  const Sm3dlNativeGame::AutoSavestateGateSignals signals{
      .IntervalSeconds = intervalSeconds,
      .BootOrTitlePhase = bootOrTitle,
      .LoadingPhase =
          (preparationScreenStorage.has_value() &&
           !preparationScreenStorage->Done()) ||
          holdPreservedTopAfterSavestateLoad ||
          lastFrameSceneTransitionActive ||
          lastFrameUpperFadeActive ||
          (singleScreenComposerStorage.has_value() &&
           singleScreenComposerStorage->UpperFadeAlpha() >= 0.85F) ||
          loadCpuBoostApplied,
      .MenuOrPaused =
          Sm3dlNativeGame::SettingsMenuRuntime::IsOpen() ||
          Sm3dlNativeGame::SettingsMenuRuntime::HoldsGame() ||
          hostGuiVisible,
      .AppletOrModalOpen =
          Sm3dlNativeGame::SettingsMenuRuntime::MiiPickerOpen() ||
          lastFrameOverlayModalOpen,
      .FatalOrShuttingDown =
          renderStream.ShutdownRequested() ||
          scriptedExit.load() ||
          processResult.Kind ==
              Sm3dlNativeGame::NativeA32ProcessRunKind::Terminated,
      .GuestRefreshInterrupted = guestRefreshInterrupted,
      .ParkedFileReadInFlight = (hostServices.ParkedFileReadCount() != 0U),
      .SaveJournalCommitPending =
          (saveJournalMut != nullptr &&
           saveJournalMut->HasPendingAsyncCommits()),
      .AsyncSaveInFlight =
          Sm3dlNativeGame::IsAsyncSavestatePending() ||
          Sm3dlNativeGame::IsAutoSavestatePending(),
      .PicaQuiescent = picaQuiescentNow,
      .ScriptedSession =
          !launch.SavestateActions.empty() ||
          !launch.ConvertStatePath.empty() ||
          launch.SaveStateFrameAvailable ||
          hostArgs.FrameLimit > 0,
  };

  constexpr int kMaxQuiescentDeferFrames = 30;
  const double effectiveDt = preRefreshQuiescentPass ? 0.0 : dtSeconds;
  if (!autoSavestateScheduler.Tick(effectiveDt, signals)) {
    if (!preRefreshQuiescentPass) {
      if (!signals.BootOrTitlePhase && !signals.LoadingPhase &&
          !signals.FatalOrShuttingDown && !signals.ScriptedSession &&
          !signals.AsyncSaveInFlight) {
        // Pre-allocate and demand-touch auto-save staging slabs, pre-hash
        // immutable .text, and pre-warm savedata snapshot off Core 0 so the
        // first periodic auto-save has zero cold spike.
        Sm3dlNativeGame::WarmAutoSavestateStagingAsync(
            process, saveDataDirectory, saveJournalMut, saveMutationGen);
        if (!saveDataDirectory.empty() && saveJournalMut != nullptr &&
            !saveJournalMut->HasPendingAsyncCommits() &&
            (!autoSaveDataSnapshotCache.Valid ||
             autoSaveDataSnapshotCache.Generation != saveMutationGen ||
             autoSaveDataSnapshotCache.SaveDir != saveDataDirectory ||
             autoSaveDataSnapshotCache.Journal != saveJournalMut)) {
          Sm3dlNativeGame::WarmAutoSavestateSaveDataAsync(
              saveDataDirectory, saveJournalMut, saveMutationGen);
        }
        const double remainingSec =
            autoSavestateScheduler.RemainingGameplaySeconds(signals);
        const bool inPreSyncWindow = (remainingSec <= 6.0);
        Sm3dlNativeGame::TickAutoSavestateShadowMirror(process, inPreSyncWindow);
        if (remainingSec <= 0.0 && !picaQuiescentNow &&
            !signals.MenuOrPaused && !signals.AppletOrModalOpen &&
            !signals.GuestRefreshInterrupted &&
            !signals.ParkedFileReadInFlight &&
            !signals.SaveJournalCommitPending) {
          if (++autoSaveQuiescentDeferFrames >= kMaxQuiescentDeferFrames) {
            autoSaveQuiescentDeferFrames = 0;
            autoSaveThumbArmed = false;
            autoSaveThumbWaitFrames = 0;
            autoSaveThumbReady = false;
            preMat.Reset();
            autoSavestateScheduler.NoteBackoff(2.0);
          }
        }
      }
      if (signals.BootOrTitlePhase || signals.LoadingPhase ||
          signals.MenuOrPaused || signals.AppletOrModalOpen ||
          signals.FatalOrShuttingDown) {
        autoSaveThumbArmed = false;
        autoSaveThumbWaitFrames = 0;
        autoSaveThumbReady = false;
        autoSaveQuiescentDeferFrames = 0;
        autoSaveShadowPrepFrames = 0;
        preMat.Reset();
      }
    }
    return;
  }

  // Ensure the incremental dirty-page shadow mirror has completed a pre-sync
  // sweep before final Core-0 capture (e.g. after returning from Home Menu or
  // right after a large stage load) so TrySaveNativeA32StateAutoAsync copies
  // only the tiny 1-frame delta (<1 ms) and never triggers a multi-core LPDDR4
  // copy storm that stalls the GPU.
  constexpr int kMaxShadowPrepFrames = 180;
  if (!Sm3dlNativeGame::IsAutoSavestateShadowMirrorReadyForLowLatencyCapture(process) &&
      autoSaveShadowPrepFrames < kMaxShadowPrepFrames) {
    if (!preRefreshQuiescentPass) {
      Sm3dlNativeGame::WarmAutoSavestateStagingAsync(
          process, saveDataDirectory, saveJournalMut, saveMutationGen);
      Sm3dlNativeGame::TickAutoSavestateShadowMirror(process, /*inPreSyncWindow=*/true);
      ++autoSaveShadowPrepFrames;
    }
    return;
  }

  // Two-phase zero-stutter capture: arm a 1-frame non-blocking GPU thumbnail
  // downsample+copy first, then consume it on the very next frame (with a
  // 4-frame fallback so saves never block even on a busy GPU).
  constexpr int kMaxThumbWaitFrames = 4;
  constexpr int kMaxPreMaterializeSteps = 4;
  if (!autoSaveThumbReady) {
    if (!autoSaveThumbArmed) {
      autoSaveThumbWidth = 0U;
      autoSaveThumbHeight = 0U;
      if (api.BeginAsyncThumbnailCapture()) {
        autoSaveThumbArmed = true;
        autoSaveThumbWaitFrames = 0;
        autoSaveQuiescentDeferFrames = 0;
        if (process.Memory().HasDeferredWrites()) {
          preMat.Arm();
        } else {
          preMat.Reset();
        }
        return;
      }
      autoSaveThumbReady = true;
    } else {
      const bool gotThumb = api.TryConsumeAsyncThumbnail(
          autoSaveThumbScratch, autoSaveThumbWidth, autoSaveThumbHeight);
      if (gotThumb) {
        autoSaveThumbArmed = false;
        autoSaveThumbWaitFrames = 0;
        autoSaveThumbReady = true;
      } else if (!preRefreshQuiescentPass &&
                 ++autoSaveThumbWaitFrames >= kMaxThumbWaitFrames) {
        autoSaveThumbArmed = false;
        autoSaveThumbWaitFrames = 0;
        autoSaveThumbReady = true;
        autoSaveThumbWidth = 0U;
        autoSaveThumbHeight = 0U;
      }
    }
  }

  // Re-check non-blocking quiescence without stalling Core 0 on GX WaitIdle.
  if (!hostServices.IsPicaAsyncBusy() && hostServices.HasFinishedPicaAsyncJobs()) {
    (void)hostServices.DeliverFinishedPicaJobs(process.Memory());
  }
  if (hostServices.IsPicaAsyncBusy() || !submissionQueue.IsQuiescent() ||
      hostServices.ParkedFileReadCount() != 0U ||
      renderStream.ShutdownRequested()) {
    if (!preRefreshQuiescentPass &&
        ++autoSaveQuiescentDeferFrames >= kMaxQuiescentDeferFrames) {
      autoSaveQuiescentDeferFrames = 0;
      autoSaveThumbArmed = false;
      autoSaveThumbWaitFrames = 0;
      autoSaveThumbReady = false;
      preMat.Reset();
      autoSavestateScheduler.NoteBackoff(2.0);
    }
    return;
  }

  // Spread deferred raw-copy readbacks across the pre-refresh quiescent
  // boundary (at most one surface per frame, BEFORE beginRendererFrame and
  // with InputFrameDelay suppressed) so TrySaveNativeA32StateAutoAsync does
  // not stall Core 0 reading back multiple surfaces on the save frame.
  if (process.Memory().HasDeferredWrites()) {
    if (!preRefreshQuiescentPass &&
        renderStream.CurrentMode() ==
            Sm3dlNativeGame::NativeRenderCommandStream::Mode::Worker) {
      if (!preMat.Active && !preMat.Done) {
        preMat.Arm();
      }
      if (++autoSaveQuiescentDeferFrames >= kMaxQuiescentDeferFrames) {
        autoSaveQuiescentDeferFrames = 0;
        autoSaveThumbArmed = false;
        autoSaveThumbWaitFrames = 0;
        autoSaveThumbReady = false;
        preMat.Reset();
        autoSavestateScheduler.NoteBackoff(2.0);
      }
      return;
    }
    if (preRefreshQuiescentPass && !preMat.Done &&
        preMat.StepsCompleted < kMaxPreMaterializeSteps) {
      uint32_t page = 0U;
      uint32_t addr = 0U;
      size_t len = 0U;
      if (FindNextDeferredGuestPage(process.Memory(), preMat.NextScanPage, page,
                                    addr, len)) {
        const auto view = process.Memory().SynchronousReadView(addr, len);
        if (!view.empty()) {
          ++preMat.StepsCompleted;
          uint32_t nextPage = 0U;
          uint32_t unusedAddr = 0U;
          size_t unusedLen = 0U;
          if (preMat.StepsCompleted < kMaxPreMaterializeSteps &&
              page < std::numeric_limits<uint32_t>::max() &&
              FindNextDeferredGuestPage(process.Memory(), page + 1U, nextPage,
                                        unusedAddr, unusedLen)) {
            preMat.Active = true;
            preMat.NextScanPage = nextPage;
          } else {
            preMat.Active = false;
            preMat.Done = true;
          }
          if (autoSaveQuiescentDeferFrames == 0) {
            autoSaveQuiescentDeferFrames = 1;
          }
          return;
        }
        preMat.Active = false;
        preMat.Done = true;
      } else {
        preMat.Active = false;
        preMat.Done = true;
      }
    }
  } else {
    preMat.Active = false;
  }

  if (!autoSaveThumbReady) {
    return;
  }

  Sm3dlNativeGame::NativeA32SavestateRuntimeState runtime;
  runtime.FrameCount = frameCount;
  runtime.RefreshTickRemainder = refreshTickRemainder;
  runtime.NextVblankTick = nextVblankTick;
  runtime.ProcessRunKind = static_cast<uint32_t>(processResult.Kind);
  runtime.GameplayClockAvailable = true;
  runtime.GameplayTiming = frameRateContract.Mode;
  runtime.GameplayClock = frameRatePolicy.GameplayClock().CaptureState();
  runtime.PresentationSchedulerAvailable = true;
  runtime.PresentationScheduler = presentationScheduler.CaptureState();
  runtime.FrameRatePolicyTemporalStateAvailable = true;
  runtime.FrameRatePolicyTemporalState =
      frameRatePolicy.CaptureTemporalState();
  if (const auto &cheats = StarboardCtr::GetTitleHooks().Cheats;
      cheats.SaveStateBlob != nullptr) {
    std::array<uint8_t, 512U> blob{};
    const size_t n = cheats.SaveStateBlob(blob.data(), blob.size());
    if (n > 0U && n <= blob.size()) {
      runtime.TitleCheatsStateAvailable = true;
      runtime.TitleCheatsState.assign(
          blob.begin(), blob.begin() + static_cast<std::ptrdiff_t>(n));
    }
  }
  if (!saveDataDirectory.empty()) {
    std::string saveSnapErr;
    if (!Sm3dlNativeGame::CaptureCtrSaveDataSnapshotCached(
            saveDataDirectory, saveJournalMut, &autoSaveDataSnapshotCache,
            &runtime.SharedSaveDataSnapshot, &saveSnapErr, saveMutationGen)) {
      std::cerr << "sm3dl_native_game: auto-savestate savedata capture "
                   "skipped: "
                << saveSnapErr << '\n';
      autoSaveQuiescentDeferFrames = 0;
      autoSaveThumbReady = false;
      preMat.Reset();
      autoSavestateScheduler.NoteBackoff(15.0);
      return;
    }
  }

  const int maxKeep = Sm3dlNativeGame::SettingsMenuRuntime::AutoSaveMaxKeep();
  int ringIdx = -1;
  const auto targetPath = savestateLibrary->NextAutoSavePath(maxKeep, &ringIdx);
  Sm3dlNativeGame::AutoSavestateOptions autoOpts{};
  autoOpts.OnWriteSucceededBackground =
      [lib = savestateLibrary, ringIdx, maxKeep]() {
        if (ringIdx >= 0) {
          lib->NoteAutoSaveWritten(ringIdx);
        }
        (void)lib->PruneAutoSaves(maxKeep);
      };
  if (autoSaveThumbWidth > 0U && autoSaveThumbHeight > 0U &&
      autoSaveThumbScratch.size() ==
          static_cast<size_t>(autoSaveThumbWidth) * autoSaveThumbHeight * 4U) {
    autoOpts.ThumbnailRgba8 = autoSaveThumbScratch;
    autoOpts.ThumbnailWidth = autoSaveThumbWidth;
    autoOpts.ThumbnailHeight = autoSaveThumbHeight;
  }
  Sm3dlNativeGame::NativeA32SavestateIoResult ioResult;
  std::string autoErr;
  const auto status = Sm3dlNativeGame::TrySaveNativeA32StateAutoAsync(
      targetPath, savestateCompatibility, runtime, process, hostServices,
      picaFrontend, submissionQueue, dspHle, autoOpts, &ioResult, &autoErr);
  switch (status) {
  case Sm3dlNativeGame::AutoSavestateStatus::Started:
    inFlightAutoSaveRingIndex = ringIdx;
    autoSaveQuiescentDeferFrames = 0;
    autoSaveShadowPrepFrames = 0;
    autoSaveThumbReady = false;
    preMat.Reset();
    autoSavestateScheduler.NoteStarted();
    {
      // Telemetry of this capture (the render thread logs it as a marker).
      const auto metrics = Sm3dlNativeGame::GetAutoSavestateMetrics();
      const double captureNs = metrics.LastCaptureSeconds * 1.0e9;
      autoSaveLastCaptureNs.store(
          captureNs > 0.0 && captureNs < 1.0e12
              ? static_cast<uint64_t>(captureNs)
              : uint64_t{0U},
          std::memory_order_relaxed);
      autoSaveLastDirtyBytes.store(metrics.LastCaptureIncremental
                                       ? metrics.LastDirtyBytesCopied
                                       : metrics.LastPayloadBytes,
                                   std::memory_order_relaxed);
      autoSaveLastPresyncSkippedPages.store(metrics.LastPresyncSkippedPages,
                                            std::memory_order_relaxed);
      autoSaveLastIncremental.store(metrics.LastCaptureIncremental,
                                    std::memory_order_relaxed);
    }
    autoSaveCaptureGeneration.fetch_add(1U, std::memory_order_release);
    break;
  case Sm3dlNativeGame::AutoSavestateStatus::SkippedBusy:
    // Stay armed and retry cleanly at the next quiescent gameplay boundary.
    break;
  case Sm3dlNativeGame::AutoSavestateStatus::SkippedLowMemory:
    std::cerr << "sm3dl_native_game: " << autoErr << '\n';
    autoSaveQuiescentDeferFrames = 0;
    autoSaveShadowPrepFrames = 0;
    autoSaveThumbReady = false;
    preMat.Reset();
    autoSavestateScheduler.NoteBackoff(30.0);
    break;
  case Sm3dlNativeGame::AutoSavestateStatus::Failed:
    std::cerr << "sm3dl_native_game: auto-savestate failed: " << autoErr
              << '\n';
    autoSaveQuiescentDeferFrames = 0;
    autoSaveShadowPrepFrames = 0;
    autoSaveThumbReady = false;
    preMat.Reset();
    autoSavestateScheduler.NoteBackoff(15.0);
    break;
  }
}

} // namespace Sm3dlA32Window
