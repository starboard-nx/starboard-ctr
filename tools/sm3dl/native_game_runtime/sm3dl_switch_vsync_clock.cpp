// Display vsync thread: see sm3dl_vsync_clock.h.
#include "sm3dl_vsync_clock.h"

#include <chrono>
#include <cstdio>
#include <thread>

#if defined(__SWITCH__)
#include <switch.h>
#endif

namespace Sm3dlNativeGame {

#if defined(__SWITCH__)
namespace {

struct SwitchVsyncImpl {
  ViDisplay Display{};
  Service ViRoot{};
  Service ViAppDisplay{};
  uint64_t DirectDisplayId = 0U;
  Event Vsync{};
  bool ViInitialized = false;
  bool DisplayOpen = false;
  bool DirectSessionOpen = false;
  bool DirectDisplayOpen = false;
  bool EventOpen = false;
  std::thread Thread;
};

Result OpenIndependentViVsync(SwitchVsyncImpl *impl, uint32_t *stageOut) {
  // libnx's default window (nwindowGetDefault) already opened "Default" on the
  // global g_viIApplicationDisplayService session, so viOpenDefaultDisplay()
  // returns 0x1272 (AlreadyOpen). Opening an independent vi:u ->
  // IApplicationDisplayService session gives us our own display handle and
  // hardware VSync event without touching libnx's default window session.
  *stageOut = 4U;
  Result rc = smGetService(&impl->ViRoot, "vi:u");
  if (R_FAILED(rc)) return rc;
  *stageOut = 5U;
  const u32 policy = 0U; // ViServiceType_Application
  rc = serviceDispatchIn(&impl->ViRoot, 0, policy,
                         .out_num_objects = 1,
                         .out_objects = &impl->ViAppDisplay);
  if (R_FAILED(rc)) {
    serviceClose(&impl->ViRoot);
    return rc;
  }
  impl->DirectSessionOpen = true;
  *stageOut = 6U;
  struct {
    char Name[0x40];
  } displayName{};
  std::snprintf(displayName.Name, sizeof(displayName.Name), "Default");
  rc = serviceDispatchInOut(&impl->ViAppDisplay, 1010, displayName,
                            impl->DirectDisplayId);
  if (R_FAILED(rc)) {
    serviceClose(&impl->ViAppDisplay);
    serviceClose(&impl->ViRoot);
    impl->DirectSessionOpen = false;
    return rc;
  }
  impl->DirectDisplayOpen = true;
  *stageOut = 7U;
  Handle evtHandle = INVALID_HANDLE;
  rc = serviceDispatchIn(&impl->ViAppDisplay, 5202, impl->DirectDisplayId,
                         .out_handle_attrs = {SfOutHandleAttr_HipcCopy},
                         .out_handles = &evtHandle);
  if (R_FAILED(rc)) {
    serviceDispatchIn(&impl->ViAppDisplay, 1020, impl->DirectDisplayId);
    serviceClose(&impl->ViAppDisplay);
    serviceClose(&impl->ViRoot);
    impl->DirectDisplayOpen = false;
    impl->DirectSessionOpen = false;
    return rc;
  }
  eventLoadRemote(&impl->Vsync, evtHandle, false);
  return 0;
}

int64_t SteadyNowNs() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

} // namespace

bool SwitchVsyncClock::Start() {
  if (Running()) return true;
  auto *impl = new SwitchVsyncImpl();
  // vi was already opened by the default window (nwindowGetDefault); the service is
  // reference counted, and the "Default" display can be opened again
  // (the vsync event is per display handle).
  // tour19: rc 0x1272 (vi desc 9) here; StartStage says at which step, and the
  // session falls back to the fallback source (StartAcquireFallback).
  mStartStage = 1U;
  Result rc = viInitialize(ViServiceType_Default);
  if (R_SUCCEEDED(rc)) {
    impl->ViInitialized = true;
    mStartStage = 2U;
    rc = viOpenDefaultDisplay(&impl->Display);
  }
  if (R_SUCCEEDED(rc)) {
    impl->DisplayOpen = true;
    mStartStage = 3U;
    rc = viGetDisplayVsyncEvent(&impl->Display, &impl->Vsync);
  }
  if (R_FAILED(rc)) {
    if (impl->DisplayOpen) {
      viCloseDisplay(&impl->Display);
      impl->DisplayOpen = false;
    }
    if (impl->ViInitialized) {
      viExit();
      impl->ViInitialized = false;
    }
    uint32_t directStage = 4U;
    const Result directRc = OpenIndependentViVsync(impl, &directStage);
    if (R_FAILED(directRc)) {
      mStartStage = directStage;
      mStartResult = directRc;
      delete impl;
      return false;
    }
  }
  impl->EventOpen = true;
  mStartStage = 0U;
  mImpl = impl;
  mStop.store(false, std::memory_order_relaxed);
  mRunning.store(true, std::memory_order_release);
  impl->Thread = std::thread([this] { Loop(); });
  return true;
}

void SwitchVsyncClock::Loop() {
  auto *impl = static_cast<SwitchVsyncImpl *>(mImpl);
  // Above the game threads (0x2C) and the render thread: the wake-up
  // delay is the phase error (the thread barely runs: ~1 us per vsync).
  svcSetThreadPriority(CUR_THREAD_HANDLE, 0x20);
  VsyncClockModel model;
  while (!mStop.load(std::memory_order_relaxed)) {
    // 100 ms: Stop() does not wait longer than this.
    if (R_FAILED(eventWait(&impl->Vsync, 100000000ULL))) continue;
    const uint64_t tick = armGetSystemTick(); // cntpct_el0
    // steady_clock clock: the difference measured now (the two advance together).
    const int64_t steadyNow = SteadyNowNs();
    const uint64_t tickNow = armGetSystemTick();
    const int64_t stampNs =
        steadyNow - static_cast<int64_t>(armTicksToNs(tickNow - tick));
    eventClear(&impl->Vsync);
    model.Observe(stampNs);
    mPublisher.Publish(model.Snapshot());
  }
}

void SwitchVsyncClock::Stop() {
  auto *impl = static_cast<SwitchVsyncImpl *>(mImpl);
  if (impl == nullptr) return;
  mStop.store(true, std::memory_order_relaxed);
  if (impl->Thread.joinable()) impl->Thread.join();
  if (impl->EventOpen) eventClose(&impl->Vsync);
  if (impl->DisplayOpen) viCloseDisplay(&impl->Display);
  if (impl->ViInitialized) viExit();
  if (impl->DirectDisplayOpen) {
    serviceDispatchIn(&impl->ViAppDisplay, 1020, impl->DirectDisplayId);
  }
  if (impl->DirectSessionOpen) {
    serviceClose(&impl->ViAppDisplay);
    serviceClose(&impl->ViRoot);
  }
  delete impl;
  mImpl = nullptr;
  mRunning.store(false, std::memory_order_release);
}

#else

bool SwitchVsyncClock::Start() { return false; }
void SwitchVsyncClock::Loop() {}
void SwitchVsyncClock::Stop() {}

#endif

SwitchVsyncClock::~SwitchVsyncClock() {
  SwitchVsyncClock *self = this;
  (void)gAcquireVsyncClock.compare_exchange_strong(self, nullptr);
  Stop();
}

} // namespace Sm3dlNativeGame
