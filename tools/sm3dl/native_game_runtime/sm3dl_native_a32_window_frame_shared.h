#pragma once

#include <chrono>
#include <cstdint>
#include <optional>

#include "ctr_title_profile.h"

namespace Sm3dlNativeGame {
class CtrWidescreenFilter;
class FpsCounter;
class NativeGpuFrameTimer;
class NativeRenderWaitClock;
class SwapchainBacklogDrainTracker;
struct VsyncClockSnapshot;
} // namespace Sm3dlNativeGame

namespace Sm3dlA32Window {

struct PairedPictureHeadroom {
  bool Valid = false;
  double PacerWaitMs = 0.0;
  double GpuWallSlackMs = 0.0;
  bool GpuFinishedBeforeSwap = false;
  bool DeadlineMissed = false;
};

struct DualScreenOverlayState {
  bool BootPhase = false;
  bool UseCenteredLayout = false;
  bool ModalOpen = false;
  bool CornerVisible = false;
  bool AutoModalActive = false;
  bool AutoCornerCardActive = false;
  const Sm3dlNativeGame::CtrTitleProfile::LowerScreenAutoModeRule *AutoModeRule = nullptr;
  const Sm3dlNativeGame::CtrTitleProfile::LowerQuickTapRule *QuickTapRule = nullptr;
};

Sm3dlNativeGame::NativeGpuFrameTimer &GpuFrameTimer();
Sm3dlNativeGame::NativeRenderWaitClock &RenderWaitClock();
std::chrono::steady_clock::time_point &CurrentStepPollTime() noexcept;

PairedPictureHeadroom &LastPairedPictureHeadroom() noexcept;
void ResetRenderHeadroomTiming() noexcept;
[[nodiscard]] bool ObserveRenderHeadroomPresentMissed(
    const Sm3dlNativeGame::VsyncClockSnapshot &vsync,
    bool pacerVsyncConfigured,
    uint32_t targetRateHz,
    bool thirtyStep) noexcept;
#if defined(__SWITCH__)
Sm3dlNativeGame::SwapchainBacklogDrainTracker &ThreadSwapchainBacklogDrainTracker() noexcept;
#endif

void PushPresentedTimestampNow() noexcept;
void DrainPresentedTimestamps(Sm3dlNativeGame::FpsCounter &counter) noexcept;
void ClearPresentedTimestamps() noexcept;

[[nodiscard]] DualScreenOverlayState ComputeDualScreenOverlayState(
    const Sm3dlNativeGame::CtrTitleProfile &titleProfile,
    const Sm3dlNativeGame::CtrCenteredOverlayTabController &tabs,
    const std::optional<Sm3dlNativeGame::CtrWidescreenFilter> &widescreenFilter,
    int bottomScreenStyle,
    bool bottomScreenVisible,
    bool bottomScreenAutoHiddenAfterBoot,
    bool hideHudNow) noexcept;

} // namespace Sm3dlA32Window
