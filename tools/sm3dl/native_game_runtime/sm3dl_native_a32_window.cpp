// Native A32 window: the session driver (Run, Finish) and the guest-run helpers the session files share.
#include "sm3dl_native_a32_window.h"
#include "sm3dl_native_a32_savestate.h"
#include "sm3dl_native_a32_window_session.h"
#if defined(__SWITCH__)
#include "sm3dl_switch_shader_precompile.h"
#endif
#include "sm3dl_native_guest_wait_policy.h"
#include "ship/controller/physicaldevice/ConnectedPhysicalDeviceManager.h"
#include "sm3dl_native_a32_window_summary.h"
#include "sm3dl_hang_watchdog.h"
#include "sm3dl_hang_guest_threads.h"
#include "sm3dl_native_settings_menu_runtime.h"
#include "starboard_hd_rumble.h"
#include "sm3dl_switch_guard_alloc.h"
#include "sm3dl_switch_cpu_boost.h"
#include "sm3dl_switch_loading_screen.h"
#include "sm3dl_title_plugin_loader.h"
#include "starboard_title_hooks.h"
#include "fast/backends/gfx_deko3d.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>

#if defined(__SWITCH__)
#include <switch.h>
#endif

namespace Sm3dlA32Window {

#if defined(__SWITCH__)
namespace {
bool IsCoalescedIntermediateBootStage(std::string_view stage) noexcept {
  return stage == "process_image_mounted" ||
         stage == "host_context_initialized" ||
         stage == "opengl_renderer_initialized" ||
         stage == "ui_runtime_initialized" ||
         stage == "guest_callbacks_initialized" ||
         stage == "audio_runtime_initialized" ||
         stage == "initial_savestate_loading" ||
         stage == "initial_guest_dispatch" ||
         stage == "initial_guest_wait" ||
         stage == "runtime_loop";
}

struct BootStatusAsyncWriter {
  std::mutex Mutex;
  std::condition_variable Wake;
  std::condition_variable Idle;
  std::string PendingPath;
  std::string PendingBody;
  bool HasPending = false;
  bool Busy = false;
  bool Stop = false;
  bool ShutdownDone = false;
  std::thread Thread;

  static void WriteDirect(const std::string& path, const std::string& content) noexcept {
    try {
      if (std::ofstream out(path, std::ios::trunc); out) {
        out.write(content.data(), static_cast<std::streamsize>(content.size()));
      }
    } catch (...) {
    }
  }

  ~BootStatusAsyncWriter() {
    Shutdown();
  }

  void Shutdown() noexcept {
    std::thread toJoin;
    {
      std::lock_guard lock(Mutex);
      Stop = true;
      ShutdownDone = true;
      toJoin = std::move(Thread);
    }
    Wake.notify_all();
    if (toJoin.joinable()) {
      try {
        toJoin.join();
      } catch (...) {
      }
    }
    std::lock_guard lock(Mutex);
    Idle.notify_all();
  }

  void Enqueue(std::string path, std::string content) {
    bool writeSync = false;
    {
      std::lock_guard lock(Mutex);
      if (ShutdownDone || Stop) {
        writeSync = true;
      } else {
        PendingPath = std::move(path);
        PendingBody = std::move(content);
        HasPending = true;
        if (!Thread.joinable()) {
          Thread = std::thread([this] { Loop(); });
        }
      }
    }
    if (writeSync) {
      WriteDirect(path, content);
      return;
    }
    Wake.notify_one();
  }

  void Drain() {
    std::unique_lock lock(Mutex);
    Idle.wait(lock, [this] { return !HasPending && !Busy; });
  }

  void Loop() {
    std::unique_lock lock(Mutex);
    for (;;) {
      Wake.wait(lock, [this] { return Stop || HasPending; });
      if (!HasPending) {
        return;
      }
      std::string path = std::move(PendingPath);
      std::string content = std::move(PendingBody);
      HasPending = false;
      Busy = true;
      lock.unlock();
      WriteDirect(path, content);
      lock.lock();
      Busy = false;
      Idle.notify_all();
    }
  }
};

std::atomic<BootStatusAsyncWriter*> gBootStatusAsyncWriter{nullptr};

BootStatusAsyncWriter& SwitchBootStatusAsyncWriter() noexcept {
  static BootStatusAsyncWriter writer;
  gBootStatusAsyncWriter.store(&writer, std::memory_order_release);
  return writer;
}
} // namespace

bool SwitchConfigFilePresent(std::string_view name) {
  return Sm3dlNativeGame::SwitchBootConfigFilePresent(name);
}

void DrainSwitchBootStatusWriter() noexcept {
  if (BootStatusAsyncWriter* writer =
          gBootStatusAsyncWriter.load(std::memory_order_acquire)) {
    writer->Drain();
  }
}

void ShutdownSwitchBootStatusWriterImpl() noexcept {
  if (BootStatusAsyncWriter* writer =
          gBootStatusAsyncWriter.load(std::memory_order_acquire)) {
    writer->Shutdown();
  }
}

void WriteSwitchBootStage(const char* stage) {
  const std::string_view stageView = stage != nullptr ? std::string_view(stage) : std::string_view{};
  Sm3dlNativeGame::SwitchLoadingScreen::Instance().SetStage(stageView);
  (void)Sm3dlNativeGame::RecordBootTimelineStage(stageView);
  // Coalesce SD truncates: record every milestone in the in-memory boot timeline
  // and stderr immediately, and only flush boot-status.txt to SD at key
  // milestones (manifest_loaded, runtime_running, preparation_done, and
  // exit/error) so cold boot avoids ~10 synchronous microSD truncates.
  if (IsCoalescedIntermediateBootStage(stageView)) {
    return;
  }
  const auto& titleId = StarboardCtr::GetTitleHooks().Identity;
  const std::string version = Sm3dlNativeGame::ReadCachedSwitchAppVersion(
#if defined(SM3DL_SWITCH_APP_VERSION)
      SM3DL_SWITCH_APP_VERSION
#endif
  );
  std::ostringstream payload;
  payload << "status=launching\n";
  if (!version.empty()) {
    payload << "version=" << version << '\n';
  }
  payload << "stage=" << stageView << '\n';
  char plugin[96];
  Sm3dlNativeGame::HangWatch::Text pluginText(plugin, sizeof(plugin));
  if (Sm3dlNativeGame::HangWatch::AppendTitlePluginRange(pluginText)) {
    payload << "plugin=" << pluginText.Data() << '\n';
  }
  payload << "timeline_ms=" << Sm3dlNativeGame::SnapshotBootTimeline() << '\n'
          << "whole_aot_functions="
#if defined(SM3DL_REQUIRE_WHOLE_AOT_PLUGIN_V2)
          << Sm3dlNativeGame::SwitchTitlePluginFunctionCount()
#else
          << 12419
#endif
          << '\n'
          << "host_boundaries=3\n"
          << "residual_a32=0\n"
          << "block_hook_count=" << gSwitchBlockHookCount << '\n'
          << "block_hooks_sorted=" << (gSwitchBlockHooksSorted ? 1 : 0)
          << '\n'
          << "block_hooks_contain_process_entry="
          << (gSwitchBlockHooksContainProcessEntry ? 1 : 0) << '\n'
          << "host_frames=" << gSwitchRuntimeHostFrames << '\n'
          << "guest_frames=" << gSwitchRuntimeGuestFrames << '\n'
          << "ui_profile=" << gSwitchUiProfile << '\n'
          << "gameplay_timing=" << gSwitchGameplayTiming << '\n'
          << "presentation_rate_hz=" << gSwitchPresentationRateHz << '\n'
          << "visual_interpolation=" << (gSwitchVisualInterpolation ? 1 : 0)
          << '\n'
          << "control_profile=" << gSwitchControlProfile << '\n'
          << "topscreen_211_assets=" << (gSwitchTopScreen211Assets ? 1 : 0)
          << '\n'
          << "whole_aot_block_budget=" << gSwitchWholeAotBlockBudget << '\n'
          << "whole_aot_block_limit_exits="
          << gSwitchWholeAotBlockLimitExits << '\n'
          << "pica_geometry_cache_enabled="
          << (gSwitchPicaGeometryCacheEnabled ? 1 : 0) << '\n'
          << "pica_geometry_persistent_draws="
          << gSwitchPicaGeometryPersistentDraws << '\n'
          << "pica_geometry_persistent_uploads="
          << gSwitchPicaGeometryPersistentUploads << '\n'
          << "pica_geometry_registry_entries="
          << gSwitchPicaGeometryRegistryEntries << '\n';

  const std::string statusPath = titleId.SwitchPath("boot-status.txt");
  std::string body = payload.str();
  // Cold-boot manifest_loaded (right after main() already synced status=launching
  // + plugin range) and live-loop receipts ("runtime_running", "preparation_done")
  // write off Core 0 on a background thread so microSD truncates never stall
  // cold boot or spike a rendered frame; exit/error stages drain and flush
  // synchronously, and ~NativeA32WindowSession() drains before returning to main().
  auto& asyncWriter = SwitchBootStatusAsyncWriter();
  const bool asyncStage =
      stageView == "manifest_loaded" ||
      stageView == "runtime_running" ||
      stageView == "preparation_done";
  if (asyncStage) {
    asyncWriter.Enqueue(statusPath, std::move(body));
    return;
  }
  asyncWriter.Drain();
  if (std::ofstream stream(statusPath, std::ios::trunc); stream) {
    stream.write(body.data(), static_cast<std::streamsize>(body.size()));
  }
}
#endif

void WriteA32BlockTrace(const std::filesystem::path &path,
                        const NativeWidescreenProjectionState &runtime) {
  const auto parent = path.parent_path();
  if (!parent.empty()) {
    std::filesystem::create_directories(parent);
  }
  std::ofstream stream(path, std::ios::binary | std::ios::trunc);
  if (!stream) {
    throw std::runtime_error("cannot open A32 block trace: " + path.string());
  }
  stream << nlohmann::json({
                               {"format", "sm3dl_a32_block_trace_v2"},
                               {"records", runtime.BlockTrace.size()},
                               {"records_observed",
                                runtime.BlockTraceRecordsObserved},
                               {"truncated", runtime.BlockTraceTruncated},
                           })
                .dump()
         << '\n';
  for (const auto &record : runtime.BlockTrace) {
    stream
        << nlohmann::json(
               {
                   {"host_frame", record.HostFrame},
                   {"pc", record.Pc},
                   {"memory_write_generation", record.MemoryWriteGeneration},
                   {"memory_write_fingerprint", record.MemoryWriteFingerprint},
                   {"fast_read_mismatch_count", record.FastReadMismatchCount},
                   {"last_fast_read_mismatch_address",
                    record.LastFastReadMismatchAddress},
                   {"last_fast_read_mismatch_value",
                    record.LastFastReadMismatchValue},
                   {"last_checked_read_mismatch_value",
                    record.LastCheckedReadMismatchValue},
                   {"r", record.Registers},
                   {"cpsr", record.Cpsr},
                   {"fpscr", record.Fpscr},
                   {"thread_pointer", record.ThreadPointer},
                   {"vfp", record.Vfp},
                   {"exclusive_address", record.ExclusiveAddress},
                   {"exclusive_token", record.ExclusiveToken},
                   {"exclusive_size", record.ExclusiveSize},
                   {"exclusive_valid", record.ExclusiveValid},
               })
               .dump()
        << '\n';
  }
  if (!stream) {
    throw std::runtime_error("cannot write A32 block trace: " + path.string());
  }
}

Sm3dlNativeGame::NativeA32ProcessRunResult
RunUntilGuestWait(
    Sm3dlNativeGame::NativeA32Process &process,
    uint32_t wholeAotBlockBudget,
    const std::atomic<bool> *attention,
    const std::chrono::steady_clock::time_point *deadline,
    const std::chrono::steady_clock::time_point *secondaryDeadline,
    bool allowForegroundSpinWallCap,
    const std::chrono::steady_clock::time_point *foregroundWallDeadline,
    bool blackoutLoadingActive,
    uint32_t *sharedForegroundSlices,
    bool pairStepWallBudget) {
  // With `attention` (GX worker): the run also returns, with threads still
  // ready, once the flag is set and a system call has been handled.
  struct AttentionScope {
    Sm3dlNativeGame::NativeA32Process &Process;
    ~AttentionScope() { Process.SetHostAttention(nullptr); }
  } attentionScope{process};
  process.SetHostAttention(attention);
  static const bool diagnoseWait = std::getenv("SM3DL_DIAGNOSE_GUEST_WAIT") != nullptr;
  const bool trackWaitStart = Sm3dlNativeGame::ShouldCaptureGuestWaitStart(
      diagnoseWait, gForegroundSpinSlices);
  const auto waitStart = trackWaitStart ? std::chrono::steady_clock::now()
                                        : std::chrono::steady_clock::time_point{};
  // A block-limit exit unwinds the native whole-AOT call chain. The caller
  // resumes it immediately: this is a stack-safety boundary, not an SDL event
  // pump or guest scheduling boundary.
  // With `deadline` or a shared foreground wall deadline: the run also returns,
  // with threads still ready, once that time has come. The guest runs in slices
  // short enough to honor the deadline inside NativeA32Process::Run().
  constexpr uint32_t kDeadlineSliceBlocks = 20'000U;
  const auto foregroundWallBudget =
      Sm3dlNativeGame::ComputeHostFrameGuestWallBudget(blackoutLoadingActive,
                                                       pairStepWallBudget);
  std::optional<std::chrono::steady_clock::time_point> effectiveForegroundDeadline;
  if (gForegroundSpinSlices != 0U) {
    if (foregroundWallDeadline != nullptr) {
      if (allowForegroundSpinWallCap || blackoutLoadingActive) {
        effectiveForegroundDeadline = *foregroundWallDeadline;
      } else {
        const auto hardCap = std::max(
            std::chrono::duration_cast<std::chrono::nanoseconds>(foregroundWallBudget),
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                Sm3dlNativeGame::kWithheldTransferHardWallCap));
        effectiveForegroundDeadline =
            (*foregroundWallDeadline - foregroundWallBudget) + hardCap;
      }
    } else if (trackWaitStart) {
      effectiveForegroundDeadline =
          waitStart + ((allowForegroundSpinWallCap || blackoutLoadingActive)
                           ? Sm3dlNativeGame::kForegroundSpinWallCap
                           : Sm3dlNativeGame::kWithheldTransferHardWallCap);
    }
  }
  std::optional<std::chrono::steady_clock::time_point> processWallDeadline;
  if (deadline != nullptr) {
    processWallDeadline = *deadline;
  }
  if (effectiveForegroundDeadline.has_value() &&
      (!processWallDeadline.has_value() ||
       *effectiveForegroundDeadline < *processWallDeadline)) {
    processWallDeadline = *effectiveForegroundDeadline;
  }
  if (processWallDeadline.has_value()) {
    wholeAotBlockBudget = std::min(wholeAotBlockBudget, kDeadlineSliceBlocks);
  }
#if !defined(__SWITCH__)
  // SM3DL_TEST_SLOW_GUEST_US=N (desktop, tests): the guest runs in the
  // same short slices and the thread sleeps N microseconds after each, to
  // stand in for a slower processor (a step that takes longer than two
  // display periods, for the half-step presents).
  static const long slowGuestMicroseconds = [] {
    const char *value = std::getenv("SM3DL_TEST_SLOW_GUEST_US");
    return value != nullptr ? std::strtol(value, nullptr, 10) : 0L;
  }();
  if (slowGuestMicroseconds > 0) {
    wholeAotBlockBudget = std::min(wholeAotBlockBudget, kDeadlineSliceBlocks);
  }
  const auto slowGuest = [] {
    if (slowGuestMicroseconds > 0) {
      std::this_thread::sleep_for(std::chrono::microseconds(slowGuestMicroseconds));
    }
  };
#else
  const auto slowGuest = [] {};
#endif
  gForegroundSpinYielded = false;
  const uint32_t inheritedSecondaryQuantum =
      Sm3dlNativeGame::NativeSecondaryBlockQuantum();
  const uint32_t activeSecondaryQuantum =
      (secondaryDeadline != nullptr)
          ? Sm3dlNativeGame::NativeLoadBoost::kSecondaryForegroundBlockQuantum
          : inheritedSecondaryQuantum;
  Sm3dlNativeGame::ScopedNativeSecondaryBlockQuantum secondaryScope(
      activeSecondaryQuantum);
  int64_t activeSecondaryYieldDeadlineNs = 0;
  const auto updateEarliestDeadline = [&](const std::chrono::steady_clock::time_point* tp) {
    if (tp == nullptr) return;
    const int64_t ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                           tp->time_since_epoch())
                           .count();
    if (ns > 0 && (activeSecondaryYieldDeadlineNs == 0 || ns < activeSecondaryYieldDeadlineNs)) {
      activeSecondaryYieldDeadlineNs = ns;
    }
  };
  updateEarliestDeadline(secondaryDeadline);
  updateEarliestDeadline(deadline);
  Sm3dlNativeGame::ScopedNativeSecondaryYieldDeadline secondaryYieldScope(
      activeSecondaryYieldDeadlineNs);
  struct DeferSecondaryScope {
    Sm3dlNativeGame::NativeA32Process &Process;
    bool Previous = false;
    explicit DeferSecondaryScope(Sm3dlNativeGame::NativeA32Process &p) noexcept
        : Process(p), Previous(p.DeferSecondaryWorkers()) {}
    ~DeferSecondaryScope() noexcept {
      Process.SetDeferSecondaryWorkers(Previous);
    }
  } deferSecondaryScope{process};
  const auto applySecondaryDeadline = [&]() noexcept -> bool {
    if (secondaryDeadline == nullptr ||
        std::chrono::steady_clock::now() < *secondaryDeadline) {
      return false;
    }
    // Once this refresh's secondary-worker budget has elapsed:
    // - If primary & elevated threads are waiting, yield back so the frame
    //   presents on time and workers resume during post-present idle headroom.
    // - If primary (or an elevated thread) is Ready while a near-peer worker
    //   (priority == primary - 1, e.g. sead ResourceMgr at 47) is also Ready,
    //   defer secondary workers for the remainder of this run so primary runs
    //   immediately instead of being starved by the yielded loader.
    if (process.OnlySecondaryThreadsReady()) {
      gForegroundSpinYielded = true;
      return true;
    }
    process.SetDeferSecondaryWorkers(true);
    return false;
  };
  if (applySecondaryDeadline()) {
    return {Sm3dlNativeGame::NativeA32ProcessRunKind::Yielded, {}, 0U, {}};
  }
  uint32_t localForegroundSlices = 0U;
  uint32_t &foregroundSlices =
      sharedForegroundSlices != nullptr ? *sharedForegroundSlices
                                        : localForegroundSlices;
  if (sharedForegroundSlices != nullptr && gForegroundSpinSlices != 0U &&
      !process.OnlyBackgroundThreadsReady() &&
      (attention == nullptr || !attention->load(std::memory_order_acquire))) {
    const bool alreadyOverSlices = foregroundSlices >= gForegroundSpinSlices;
    const bool alreadyOverWall =
        effectiveForegroundDeadline.has_value() &&
        std::chrono::steady_clock::now() >= *effectiveForegroundDeadline;
    if (alreadyOverSlices || alreadyOverWall) {
      gForegroundSpinYielded = true;
      return {Sm3dlNativeGame::NativeA32ProcessRunKind::Yielded, {}, 0U, {}};
    }
  }
  const std::chrono::steady_clock::time_point *const runWallDeadline =
      processWallDeadline.has_value() ? &*processWallDeadline : nullptr;
  // On 30 Hz interpolated titles, yield foreground Run() as soon as only
  // background loader threads remain ready so pre-stage archive bursts obey
  // boostLowPriorityThreads()'s 4.5 ms cap. On Native60Hz titles, secondary
  // and background preloaders are already bounded by secondaryDeadline and
  // must keep running smoothly ahead of overworld seams.
  const bool yieldOnBackgroundOnly =
      (deadline == nullptr) && !StarboardCtr::GetTitleHooks().Native60Hz;
  auto result = process.Run(wholeAotBlockBudget, 1024U, runWallDeadline,
                            yieldOnBackgroundOnly);
  slowGuest();
  while (result.Kind == Sm3dlNativeGame::NativeA32ProcessRunKind::Yielded) {
    // Low-priority workers may poll indefinitely. Once the foreground is
    // waiting, let the host deliver its timers, HID and GPU completions.
    // The worker stays Ready and resumes after those events, not next boot.
    // GX worker wakeups (attention) and explicit pause/boost deadlines MUST
    // precede the foreground spin limit so mid-frame GX completions never
    // count as spin slices or mark gForegroundSpinYielded=true.
    const bool onlyBg = process.OnlyBackgroundThreadsReady();
    const bool secondaryYielded = !onlyBg && applySecondaryDeadline();
    const bool attentionPending =
        !onlyBg && !secondaryYielded &&
        attention != nullptr && attention->load(std::memory_order_acquire);
    const auto now =
        (!onlyBg && !secondaryYielded && !attentionPending &&
         (deadline != nullptr || trackWaitStart ||
          foregroundWallDeadline != nullptr))
            ? std::chrono::steady_clock::now()
            : std::chrono::steady_clock::time_point{};
    const bool deadlineReached =
        !onlyBg && !secondaryYielded && !attentionPending &&
        deadline != nullptr && now >= *deadline;
    if (!onlyBg && !secondaryYielded && !attentionPending && !deadlineReached &&
        gForegroundSpinSlices != 0U) {
      ++foregroundSlices;
    }
    Sm3dlNativeGame::GuestWaitYieldInput yieldInput{};
    yieldInput.OnlyBackgroundThreadsReady = onlyBg;
    yieldInput.SecondaryDeadlineYielded = secondaryYielded;
    yieldInput.HostAttentionPending = attentionPending;
    yieldInput.PauseDeadlineReached = deadlineReached;
    yieldInput.ForegroundSpinSlicesLimit = gForegroundSpinSlices;
    yieldInput.CompletedForegroundSlices = foregroundSlices;
    yieldInput.AllowForegroundSpinWallCap = allowForegroundSpinWallCap;
    if (foregroundWallDeadline != nullptr) {
      yieldInput.ElapsedSinceWaitStart =
          now - (*foregroundWallDeadline - foregroundWallBudget);
      yieldInput.ForegroundSpinWallCapOverride =
          std::chrono::duration_cast<std::chrono::nanoseconds>(
              foregroundWallBudget);
    } else {
      yieldInput.ElapsedSinceWaitStart =
          trackWaitStart ? (now - waitStart) : std::chrono::nanoseconds{0};
    }
    yieldInput.BlackoutLoadingActive = blackoutLoadingActive;
    const auto yieldAction =
        Sm3dlNativeGame::EvaluateGuestWaitYieldAction(yieldInput);
    switch (yieldAction) {
      case Sm3dlNativeGame::GuestWaitYieldAction::BackgroundOnlyReady:
      case Sm3dlNativeGame::GuestWaitYieldAction::SecondaryDeadlineYield:
      case Sm3dlNativeGame::GuestWaitYieldAction::HostAttention:
      case Sm3dlNativeGame::GuestWaitYieldAction::PauseDeadline:
        return result;
      case Sm3dlNativeGame::GuestWaitYieldAction::ForegroundSpinYield:
        gForegroundSpinYielded = true;
        return result;
      case Sm3dlNativeGame::GuestWaitYieldAction::Continue:
        break;
    }
    if (diagnoseWait && (now - waitStart) > std::chrono::seconds(20)) {
      for (uint32_t id = 0; id < process.ThreadCount(); ++id) {
        const auto* thread = process.ThreadState(id);
        if (thread != nullptr)
          std::fprintf(stderr, "GUEST_WAIT_TIMEOUT thread=%u pc=%08x lr=%08x sp=%08x r0=%08x r1=%08x r2=%08x\n",
                       id, thread->r[15], thread->r[14], thread->r[13],
                       thread->r[0], thread->r[1], thread->r[2]);
      }
      throw std::runtime_error("guest did not reach a wait boundary within diagnostic deadline");
    }
    result = process.Run(wholeAotBlockBudget, 1024U, runWallDeadline,
                         yieldOnBackgroundOnly);
    slowGuest();
  }
  return result;
}

void RequireRunnableGuest(
    const Sm3dlNativeGame::NativeA32ProcessRunResult &result) {
  if (result.Kind == Sm3dlNativeGame::NativeA32ProcessRunKind::Faulted) {
    throw std::runtime_error("native A32 process faulted: " + result.Error);
  }
}

void NativeA32WindowSession::Run() {
  Setup();
  if (!launch.ConvertStatePath.empty()) {
    // The loaded moment, re-saved before any guest frame runs.
    const std::string *settings =
        initialStateHostSettings ? &*initialStateHostSettings : nullptr;
    const auto outcome = SaveState(launch.ConvertStatePath, false, settings);
    Finish();
    if (outcome != SaveStateOutcome::Saved) {
      throw std::runtime_error("savestate conversion failed: " +
                               (lastSavestateMessage.empty()
                                    ? std::string("a host continuation is pending")
                                    : lastSavestateMessage));
    }
    return;
  }
  auto &window = *windowPointer;
#if defined(__SWITCH__)
  if (Fast::Deko3dRendererSelected()) {
    if (StarboardCtr::UsesSm3dlDefaultGrassRules(StarboardCtr::GetTitleHooks())) {
      // config/grass (mod): the grass source rules of the product preset (the
      // PC's default Grass object) for the deko3d backend; off without the file.
      static constexpr std::string_view kProductGraphics =
#include "sm3dl_product_graphics.inc"
          ;
      Fast::Deko3dConfigureGrass(kProductGraphics);
    }
    if (!apiPointer->UsesMinimalPicaDrawView()) {
      shaderSourceCache.MinimalPlan = false;
    }
  }
  // Guard pages (config/guard_alloc) from here on: the boot is left out (it
  // ran out of memory with every small block guarded).
  Sm3dlNativeGame::GuardAlloc::Arm();
  // Hang watchdog (sm3dl_hang_watchdog.h): logs/hang.txt when the game or
  // the render thread stops for > 3 s. The extra section reads the stream's
  // sync state with try_lock only (it runs while something may be stuck).
  Sm3dlNativeGame::HangWatch::Start(
      [](void *user, Sm3dlNativeGame::HangWatch::Text &text) {
        auto &session = *static_cast<NativeA32WindowSession *>(user);
        Sm3dlNativeGame::NativeRenderCommandStream::SyncSnapshot sync;
        text.Str("stream: shutdown=")
            .Dec(session.renderStream.ShutdownRequested() ? 1U : 0U);
        if (session.renderStream.TryGetSyncSnapshot(sync)) {
          text.Str(" queued=").Dec(sync.Queued)
              .Str(" frames_queued=").Dec(sync.FramesQueued)
              .Str(" busy=").Dec(sync.Busy ? 1U : 0U)
              .Str(" worker_waiting=").Dec(sync.WorkerWaiting ? 1U : 0U)
              .Str(" progress_waiters=").Dec(sync.ProgressWaiters)
              .Str(" stop=").Dec(sync.Stop ? 1U : 0U)
              .Str(" failed=").Dec(sync.Failed ? 1U : 0U)
              .Str(" submitted=").Dec(sync.Submitted)
              .Str(" executed=").Dec(sync.Executed)
              .Str(" submit_waits=").Dec(sync.Waits.SubmitWaits)
              .Str(" drain_waits=").Dec(sync.Waits.DrainWaits)
              .Str(" worker_idle_waits=").Dec(sync.Waits.WorkerIdleWaits)
              .Str(" signals_skipped=").Dec(sync.Waits.SkippedNotifies);
        } else {
          text.Str(" mutex=OCUPADO");
        }
        if (session.realtimePacerStorage.has_value()) {
          const auto tail = session.realtimePacerStorage->TailCounters();
          text.Str("\npacer: waits=").Dec(tail.Waits)
              .Str(" oversleep_max_us=")
              .Dec(tail.MaximumOversleepNanoseconds / 1000U);
        }
        // Guest threads and the guest memory at the running one's registers
        // (sm3dl_hang_guest_threads.h).
        if (session.processStorage.has_value()) {
          text.Char('\n');
          Sm3dlNativeGame::HangWatch::AppendGuestThreads(*session.processStorage, text);
        }
      },
      this);
#endif
  while (window.IsRunning() &&
         processResult.Kind !=
             Sm3dlNativeGame::NativeA32ProcessRunKind::Terminated) {
    if (!RunFrame()) break;
  }
  Finish();
}

NativeA32WindowSession::~NativeA32WindowSession() {
#if defined(__SWITCH__)
  Sm3dlNativeGame::ShutdownSwitchApmAsyncDispatcher();
  Sm3dlNativeGame::ShutdownBackgroundShaderPackUpgrade();
#endif
  (void)Sm3dlNativeGame::JoinPendingAsyncSavestate();
  Sm3dlNativeGame::ReleaseAutoSavestateResources();
  StarboardCtr::HdRumble::Shutdown();
  Sm3dlA32Window::ShutdownNativeA32WindowInput();
  Sm3dlNativeGame::SettingsMenuRuntime::Shutdown();
#if defined(__SWITCH__)
  // A run that left by an exception never reached Finish.
  if (loadCpuBoostApplied) {
    Sm3dlNativeGame::ReleaseSwitchFastLoadBoost();
    loadCpuBoostApplied = false;
  }
  Sm3dlNativeGame::EndSwitchBootFastLoad();
  Sm3dlNativeGame::HangWatch::Stop();
  DrainSwitchBootStatusWriter();
  Sm3dlNativeGame::ShutdownSwitchBootStatusWriter();
#endif
  StopRendering();
}

void NativeA32WindowSession::StopRendering() noexcept {
  if (renderingStopped) return;
  renderingStopped = true;
  // Wake any wait on prePrepareDoneCv before joining renderStream, then join
  // the render thread BEFORE resetting async pre-prepare scratch buffers so
  // neither thread can race on asyncCompletedStep / asyncPreparedTransition.
  {
    std::lock_guard lock(prePrepareMutex);
    prePrepareClosed = true;
  }
  prePrepareCv.notify_all();
  prePrepareDoneCv.notify_all();
  // No queued command starts any more; the one running finishes (and draws
  // no further sample: ExecuteVisualSample checks the stream); the worker is
  // joined. The GL context stays where it was, as before: teardown after
  // this point issues no rendering.
  const size_t discarded = renderStream.Shutdown();
  CancelPendingPrePrepare();
#if defined(__SWITCH__)
  Sm3dlNativeGame::ShutdownSwitchApmAsyncDispatcher();
#endif
  if (discarded != 0U) {
    std::fprintf(stderr, "SM3DL_RENDER_SHUTDOWN discarded_commands=%zu\n",
                 discarded);
  }
  // The overlay no longer routes into the closed stream.
  guiRendererRoutingReset.reset();
  // After the render worker: resolving a placeholder takes the builder's
  // lock, so the plan worker stops once nobody can resolve any more.
  picaPlanBuilder.StopWorker();
  if (rendererTiming != &phaseTiming && rendererTiming != nullptr) {
    phaseTiming.PicaBackendSeconds += workerPhaseTiming.PicaBackendSeconds;
    phaseTiming.VisualReplaySeconds += workerPhaseTiming.VisualReplaySeconds;
    phaseTiming.PacingWaitSeconds += workerPhaseTiming.PacingWaitSeconds;
    rendererTiming = &phaseTiming;
  }
}

void NativeA32WindowSession::Finish() {
#if defined(__SWITCH__)
  Sm3dlNativeGame::ShutdownSwitchApmAsyncDispatcher();
  Sm3dlNativeGame::ShutdownBackgroundShaderPackUpgrade();
#endif
  (void)Sm3dlNativeGame::JoinPendingAsyncSavestate();
  Sm3dlNativeGame::ReleaseAutoSavestateResources();
  StarboardCtr::HdRumble::Shutdown();
  Sm3dlA32Window::ShutdownNativeA32WindowInput();
  Sm3dlNativeGame::SettingsMenuRuntime::Shutdown();
#if defined(__SWITCH__)
  if (loadCpuBoostApplied) {
    Sm3dlNativeGame::ReleaseSwitchFastLoadBoost();
    loadCpuBoostApplied = false;
  }
  Sm3dlNativeGame::EndSwitchBootFastLoad();
  // Before anything the watchdog's extra section reads goes away.
  Sm3dlNativeGame::HangWatch::Stop();
#endif
  auto &hostServices = *hostServicesStorage;
  auto &frameRatePolicy = *frameRatePolicyStorage;
  auto &blockTraceWriter = *blockTraceWriterStorage;
  auto &process = *processStorage;
  auto &submissionQueue = *submissionQueueStorage;
  auto &window = *windowPointer;
  auto &api = *apiPointer;
  auto &preparationScreen = *preparationScreenStorage;
  auto &picaSemanticTrace = *picaSemanticTraceStorage;
  auto &presentationScheduler = *presentationSchedulerStorage;
  auto &realtimePacer = *realtimePacerStorage;
  // Before anything is released: frames still queued behind the exit are
  // discarded, not drained (they would run against state the exit tears
  // down), the render worker is joined and the plan worker stopped. Every
  // renderer-owned value below is read after the last command ran, and the
  // shader-source cache with no build still running. A run that closed
  // itself first completes what it submitted (nothing is released yet).
  if (scriptedExit.load() && !renderStream.ShutdownRequested()) renderStream.Drain();
  // Materialize any live deferred GPU copy writes (e.g. DirectTargetCopy / raw
  // TextureCopy) while the render stream and GPU backend are still alive,
  // before StopRendering() sets renderStream.ShutdownRequested(). Otherwise
  // WriteNativeA32WindowRuntimeSummary()'s StateFingerprint()/ContentFingerprint()
  // calls would fail trying to read back GPU copies after shutdown.
  (void)hostServices.SynchronizePicaAsync(process.Memory());
  DiscardInvalidatedRawCopyDeferredWrites();
  DiscardLazyDisplayTransferDeferredWrites();
  if (!renderStream.ShutdownRequested() && process.Memory().HasDeferredWrites()) {
    if (!process.Memory().MaterializeDeferredWrites()) {
      std::fprintf(stderr,
                   "SM3DL_SHUTDOWN_DEFERRED_MATERIALIZE_FAILED error=%s\n",
                   renderError.c_str());
    }
  }
  if (cpuTopTextureId != 0U && !renderStream.ShutdownRequested()) {
    renderStream.Run([&] {
      if (cpuTopTextureId != 0U) {
        api.DeleteTexture(cpuTopTextureId);
        cpuTopTextureId = 0U;
      }
    });
  }
  StopRendering();
  CpuProbe::Thread.Active = false;
  // The audio worker stops before anything below can tear the device down.
  Sm3dlNativeGame::SetHostAudioSuspended(true);
  Sm3dlNativeGame::SetHostAudioMenuPaused(false);
  hostAudioStream.reset();
  Sm3dlNativeGame::SetHostAudioSuspended(false);

#if defined(__SWITCH__)
  WriteSwitchBootStage(
      processResult.Kind ==
              Sm3dlNativeGame::NativeA32ProcessRunKind::Terminated
          ? "runtime_guest_terminated"
          : "runtime_window_closed");
#endif

  if (!launch.AudioPcmDumpPath.empty()) {
    Sm3dlNativeGame::WriteStereoPcm16Wave(
        launch.AudioPcmDumpPath,
        Sm3dlNativeGame::NativeA32DspHle::NativeSampleRate, pcmDumpSamples);
  }

  blockTraceWriter.Write();
  picaSemanticTrace.Finish();

  WriteNativeA32WindowRuntimeSummary({launch,
      controlConfigRuntime, scenarioBootstrap,
      quickStatePath, hostServices, frameRatePolicy,
      sceneViewProbe, playerTimingProbe, temporalEventLedger,
      widescreenProjection, enableCompiledFunctions, wholeAotAvailable, enableWholeAot,
      enableManualCompiledFunctions, process, nativeCandidateDispatch,
      submissionQueue, hostArgs, window, api,
      inputTimeline,
      phaseTiming, inputDiagnostics, inputConsumerDiagnostics, nativeControlPollingState,
      shaderSourceCache, audioPlayer, processResult, frameCount,
      runFrameCount, presentationFrameCount, nextVblankTick, lateVblankDeadlineCount,
      maximumVblankDeadlineOvershootTicks, savestateStats, presentationScheduler, visualSampleCadence,
      visualContinuityEpoch, picaStats, visualStats, visualInterpolationTiming,
      vblankCount, dspStats, displayTransferEvents, drawEvents,
      visualTransitionEvents, timing, frameCompositionPolicy, realtimePacer,
      visualInterpolationEnabled, audioOutputDiagnostics, pcmContinuityDiagnostics, pcmDumpSamples,
      screenshotState, publishedSceneViewCount, automatedStateSavedAtRunFrame, automatedStateSavedAtGuestFrame,
      benchmark, benchmarkFrameTimes, cpuProbeRequested, benchmarkCpuPhases,
      picaCompositionTracker, preparationScreen,
      picaPresentationScheduler, parallelPresentation});

  if (launch.ExtendedDiagnostics &&
      (process.Memory().RangeWatchActive() || watchReportRequested)) {
    const auto& watched = process.Memory().WatchCounters();
    std::fprintf(
        stderr,
        "SM3DL_RAW_COPY_HOST_ACCESS active=%d ranges=%zu typed_reads=%llu typed_writes=%llu "
        "byte_reads=%llu pointer_reads=%llu pointer_writes=%llu byte_writes=%llu "
        "host_byte_writes=%llu fills=%llu suppressed_byte_writes=%llu first_read=0x%08X "
        "first_size=%u first_write=0x%08X first_write_size=%u\n",
        process.Memory().RangeWatchActive() ? 1 : 0,
        process.Memory().WatchedRangeCount(),
        static_cast<unsigned long long>(watched.TypedReads),
        static_cast<unsigned long long>(watched.TypedWrites),
        static_cast<unsigned long long>(watched.ByteReads),
        static_cast<unsigned long long>(watched.PointerReads),
        static_cast<unsigned long long>(watched.PointerWrites),
        static_cast<unsigned long long>(watched.ByteWrites),
        static_cast<unsigned long long>(watched.HostByteWrites),
        static_cast<unsigned long long>(watched.Fills),
        static_cast<unsigned long long>(watched.SuppressedByteWrites),
        watched.FirstReadAddress,
        static_cast<unsigned>(watched.FirstReadSize),
        watched.FirstWriteAddress,
        static_cast<unsigned>(watched.FirstWriteSize));
  }

  if (launch.ScenarioStrict &&
      (!scenarioBootstrap.has_value() || !scenarioBootstrap->Complete())) {
    const std::string detail =
        scenarioBootstrap.has_value()
            ? scenarioBootstrap->Stats().Error
            : "structural scenario bootstrap is unavailable";
    throw std::runtime_error("structural scenario did not complete capture" +
                             (detail.empty() ? std::string() : ": " + detail));
  }
}

} // namespace Sm3dlA32Window

void RunSm3dlNativeA32Window(const Sm3dlNativeGameLaunch &launch) {
  struct OverlayShutdownGuard {
    ~OverlayShutdownGuard() {
      const auto &overlay = StarboardCtr::GetTitleHooks().NativeOverlay;
      if (overlay.Shutdown != nullptr) {
        overlay.Shutdown();
      }
    }
  } overlayShutdownGuard;
  auto session =
      std::make_unique<Sm3dlA32Window::NativeA32WindowSession>(launch);
  session->Run();
}

namespace Sm3dlNativeGame {
void ShutdownSwitchBootStatusWriter() noexcept {
#if defined(__SWITCH__)
  Sm3dlA32Window::ShutdownSwitchBootStatusWriterImpl();
#endif
}
} // namespace Sm3dlNativeGame
