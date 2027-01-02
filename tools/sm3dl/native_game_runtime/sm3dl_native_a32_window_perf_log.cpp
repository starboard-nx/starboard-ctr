// Switch periodic perf.txt / dkperf / hitch-bucket logger extracted from RunFrame().
#include "sm3dl_native_a32_window_session.h"

#if defined(__SWITCH__)
#include "sm3dl_native_a32_window_frame_shared.h"
#include "sm3dl_hang_watchdog.h"
#include "sm3dl_heap_bin_check.h"
#include "sm3dl_native_deferred_read_stats.h"
#include "sm3dl_native_gpu_frame_timer.h"
#include "sm3dl_switch_clocks.h"
#include "sm3dl_switch_guard_alloc.h"
#include "sm3dl_switch_threads.h"
#include "starboard_hitch_counters.h"
#include "starboard_title_hooks.h"
#include "fast/backends/gfx_deko3d.h"
#include "fast/backends/gfx_deko3d_pica_plan.h"
#include "fast/backends/gl_frame_profiler.h"
#include "fast/backends/gl_pica_dynamic_scale.h"
#include "fast/backends/pica_ab_cycle.h"
#include "fast/sm3dl/pica_texture_predecode.h"

#include <array>
#include <chrono>
#include <fstream>
#include <locale>
#include <malloc.h>
#include <sstream>
#include <switch.h>

extern "C" {
unsigned mesa_switch_get_stats(uint64_t* out, unsigned count) __attribute__((weak));
const char* mesa_switch_shader_cache_status(void) __attribute__((weak));
extern struct mallinfo __malloc_current_mallinfo __attribute__((weak));
extern size_t __malloc_max_sbrked_mem __attribute__((weak));
extern char* fake_heap_start;
extern char* fake_heap_end;
}

namespace Sm3dlA32Window {

void NativeA32WindowSession::FlushPeriodicPerfLog(Fast::GfxRenderingAPI &api) {
  auto &process = *processStorage;
  auto &realtimePacer = *realtimePacerStorage;
    static auto windowStart = std::chrono::steady_clock::now();
    static std::array<double, 15> windowValues{};
    static uint64_t windowHostFrames = 0U;
    static uint64_t windowGuestFrames = 0U;
    if (runFrameCount - windowHostFrames >= 150U) {
      Sm3dlNativeGame::HangWatch::Mark(Sm3dlNativeGame::HangWatch::Stage::PerfWindow);
      const auto now = std::chrono::steady_clock::now();
      const double seconds = std::chrono::duration<double>(now - windowStart).count();
      const auto values = phaseTiming.Values();
      const uint64_t hostFrames = runFrameCount - windowHostFrames;
      static constexpr std::array<const char*, 15> kNames{
          "guest", "frame_start", "host_frame_start", "input", "renderer_frame_start",
          "dsp_mix", "audio_out", "pica_submit", "pica_plan", "pica_backend",
          "pica_diag", "visual_present", "visual_replay", "present", "pacing_wait"};
      // The line is built in memory and written in one piece: by the
      // service thread (config/offload_perf) or here, as before.
      // Reuse one classic-locale ostringstream across windows so we avoid
      // per-window locale mutexes and repeated heap growth on the game thread.
      const auto perfLineStart = std::chrono::steady_clock::now();
      static std::ostringstream perf = [] {
        std::ostringstream s;
        s.imbue(std::locale::classic());
        // Give the reused buffer its working size once, so the first windows'
        // 3-6 KiB lines do not grow it step by step on the game thread.
        s.str(std::string(8192U, '\0'));
        s.str("");
        s.clear();
        return s;
      }();
      perf.str("");
      perf.clear();
      const uint64_t guestFrameDelta =
          frameCount >= windowGuestFrames ? (frameCount - windowGuestFrames) : 0ULL;
      perf << "host_frames=" << runFrameCount << " fps=" << (hostFrames / seconds)
           << " guest_fps=" << (guestFrameDelta / seconds) << " ms/frame:";
      for (size_t index = 0; index < values.size(); ++index) {
        perf << ' ' << kNames[index] << '='
             << ((values[index] - windowValues[index]) * 1000.0 / hostFrames);
      }
      perf << " guest_in_pica=" << phaseTiming.GuestInsidePicaSubmitSeconds
           << " total_ms=" << (seconds * 1000.0 / hostFrames);
      // Half-step presents (config/fps60_half_step): active now, and the
      // refreshes paused in this window. GX worker (config/gx_worker): its
      // requests, its frontend time and the game thread's waits for it, per
      // host frame.
      {
        static uint64_t windowHalfStepPauses = 0U;
        static uint64_t windowPairPictures = 0U;
        const uint64_t pairPictures =
            pairPresentedPictures.load(std::memory_order_relaxed);
        perf << " pair=" << (fps60PairPresents ? 1 : 0)
             << " pair_pictures=" << (pairPictures - windowPairPictures)
             << " pictures_fps="
             << ((hostFrames + static_cast<double>(pairPictures -
                                                    windowPairPictures)) /
                 seconds);
        windowPairPictures = pairPictures;
        perf << " half_step=" << (halfStepPresents.Active() ? 1 : 0)
             << " half_step_pauses=" << (halfStepPauses - windowHalfStepPauses)
             << " load_boosted=" << loadBoost.TotalBoostedRefreshes()
             << " cpu_boost_load=" << (loadCpuBoostApplied ? 1 : 0)
             << " cpu_boost_switches=" << loadCpuBoostSwitches;
        windowHalfStepPauses = halfStepPauses;
        if (gxWorkerStorage.has_value() && gxWorkerStorage->Enabled()) {
          static Sm3dlNativeGame::NativePicaGxWorkerStats windowGx{};
          const auto gx = gxWorkerStorage->Stats();
          perf << " gx_jobs=" << (gx.Jobs - windowGx.Jobs) << " gx_work_ms="
               << (static_cast<double>(gx.WorkNanoseconds - windowGx.WorkNanoseconds) / 1.0e6 / hostFrames)
               << " gx_cl_ms="
               << (static_cast<double>(gx.CommandListWorkNanoseconds - windowGx.CommandListWorkNanoseconds) / 1.0e6 / hostFrames)
               << " gx_other_ms="
               << (static_cast<double>(gx.OtherWorkNanoseconds - windowGx.OtherWorkNanoseconds) / 1.0e6 / hostFrames)
               << " gx_gates=" << (gx.GuestWriteGates - windowGx.GuestWriteGates)
               << " gx_lut_tr=" << (gx.LutTransitionHits - windowGx.LutTransitionHits)
               << '/' << (gx.LutTransitionMisses - windowGx.LutTransitionMisses)
               << " gx_prog_tr=" << (gx.ProgramTableTransitionHits - windowGx.ProgramTableTransitionHits)
               << '/' << (gx.ProgramTableTransitionMisses - windowGx.ProgramTableTransitionMisses)
               << " gx_wait_ms="
               << (static_cast<double>(gx.WaitNanoseconds - windowGx.WaitNanoseconds) / 1.0e6 / hostFrames)
               << " gx_holds=" << (gx.Holds - windowGx.Holds)
               << " gx_hold_refreshes=" << (gx.HoldRefreshes - windowGx.HoldRefreshes)
               << " gx_hold_early=" << (gx.EarlyReleases - windowGx.EarlyReleases);
          if (widescreenFilterStorage.has_value()) {
            static Sm3dlNativeGame::CtrWidescreenMeasureDetail::MemoStats windowWsMemo{};
            const auto wsMemo = widescreenFilterStorage->MeasureMemoStatsAtomic();
            const uint64_t wsHits = wsMemo.Hits >= windowWsMemo.Hits ? (wsMemo.Hits - windowWsMemo.Hits) : wsMemo.Hits;
            const uint64_t wsMiss = wsMemo.Misses >= windowWsMemo.Misses ? (wsMemo.Misses - windowWsMemo.Misses) : wsMemo.Misses;
            const uint64_t wsVer = wsMemo.VersionHits >= windowWsMemo.VersionHits ? (wsMemo.VersionHits - windowWsMemo.VersionHits) : wsMemo.VersionHits;
            const uint64_t wsCon = wsMemo.ContentHits >= windowWsMemo.ContentHits ? (wsMemo.ContentHits - windowWsMemo.ContentHits) : wsMemo.ContentHits;
            const uint64_t wsLg = wsMemo.LargeDraws >= windowWsMemo.LargeDraws ? (wsMemo.LargeDraws - windowWsMemo.LargeDraws) : wsMemo.LargeDraws;
            const uint64_t wsLgEv = wsMemo.LargeDrawEvals >= windowWsMemo.LargeDrawEvals ? (wsMemo.LargeDrawEvals - windowWsMemo.LargeDrawEvals) : wsMemo.LargeDrawEvals;
            perf << " ws_memo=" << wsHits << '/' << wsMiss
                 << "(v=" << wsVer << ",c=" << wsCon << ",lg=" << wsLg;
            if (wsLg > 0U || wsMemo.MaxLargeDrawVerts > 0U) {
              char lgBuf[96];
              std::snprintf(lgBuf, sizeof(lgBuf),
                            ",lg_max=%u,lg_ev=%llu,lg_p=0x%x,lg_vs=0x%llx",
                            static_cast<unsigned>(wsMemo.MaxLargeDrawVerts),
                            static_cast<unsigned long long>(wsLgEv),
                            static_cast<unsigned>(wsMemo.LargeDrawPathMask),
                            static_cast<unsigned long long>(wsMemo.MaxLargeDrawVsHash));
              perf << lgBuf;
            }
            perf << ')';
            windowWsMemo = wsMemo;
          }
          {
            static uint64_t windowFilterRightEyeDropped = 0U;
            const auto &eye = rightEyeSkip.GetStats();
            const auto &wf = widescreenFrustum.GetStats();
            const bool filterEyeArmed =
                widescreenFilterStorage.has_value() &&
                widescreenFilterStorage->InterleavedRightEyeSkipArmedAtomic();
            const uint64_t filterEyeDropped =
                widescreenFilterStorage.has_value()
                    ? widescreenFilterStorage->DroppedRightEyeDrawsAtomic()
                    : 0ULL;
            const uint64_t filterEyeDroppedDelta =
                filterEyeDropped >= windowFilterRightEyeDropped
                    ? (filterEyeDropped - windowFilterRightEyeDropped)
                    : filterEyeDropped;
            windowFilterRightEyeDropped = filterEyeDropped;
            perf << " right_eye_skip=" << ((eye.Skipping || filterEyeArmed) ? 1 : 0)
                 << " right_eye_writes=" << eye.Writes
                 << " right_eye_scans=" << eye.Scans
                 << " filter_right_eye_dropped=" << filterEyeDroppedDelta
                 << " shadow_margin=" << (shadowMarginGate.Enabled() ? 1 : 0)
                 << " shadow_margin_draws=" << shadowMarginGate.LastMeanDraws()
                 << " shadow_margin_switches=" << shadowMarginGate.Switches()
                 << " frustum_wide=" << (wf.Patched ? 1 : 0)
                 << " frustum_calls=" << wf.HookCalls
                 << " frustum_patch_calls=" << wf.FrustumPatchCalls;
          }
          windowGx = gx;
          // Reads that fetched a deferred range (the event the hold guards
          // against; config/gx_hold_early assumes it stays rare).
          static uint64_t windowResolves = 0U;
          const uint64_t resolves = Sm3dlNativeGame::NativeA32DeferredReadResolves();
          perf << " deferred_resolves=" << (resolves - windowResolves);
          windowResolves = resolves;
        }
      }
      // Clocks of this window (sys-clk IPC, read only; -1 when unknown): one
      // IPC per window, after `now`, so it is not billed to this window.
      {
        Sm3dlNativeGame::HangWatch::StageScope hangClocks(
            Sm3dlNativeGame::HangWatch::Stage::PerfClocks);
        perf << ' ' << Sm3dlNativeGame::SwitchClockPerfSummary();
      }
      if (hostAudioStream != nullptr) {
        perf << ' ' << hostAudioStream->PerfSummary();
      }
      // Plan builds off the guest thread (deferred planning): ms per host
      // frame on the plan worker and on the render thread / dependency
      // flushes ("late": the worker had not reached them yet).
      {
        static Sm3dlNativeGame::Sm3dlPicaDeferredPlanStats windowPlanStats{};
        const auto planStats = picaPlanBuilder.Stats();
        const auto perFrameMs = [&](uint64_t now, uint64_t before) {
          return static_cast<double>(now - before) / 1.0e6 / hostFrames;
        };
        perf << " pica_plan_deferred=" << (picaPlanBuilder.Deferred() ? 1 : 0)
             << " plan_worker=" << (picaPlanBuilder.WorkerEnabled() ? 1 : 0)
             << " plan_worker_ms="
             << perFrameMs(planStats.WorkerBuildNanoseconds,
                           windowPlanStats.WorkerBuildNanoseconds)
             << " plan_late_ms="
             << perFrameMs(planStats.ConsumerBuildNanoseconds,
                           windowPlanStats.ConsumerBuildNanoseconds)
             << " plan_late_draws="
             << (planStats.ConsumerBuilds - windowPlanStats.ConsumerBuilds)
             << " plan_serial_ms="
             << perFrameMs(planStats.SerialBuildNanoseconds,
                           windowPlanStats.SerialBuildNanoseconds)
             // Must stay small and constant (recycled batches).
             << " plan_batches_live=" << planStats.LiveBatches
             << " plan_batches_queued=" << planStats.QueuedBatches
             << " plan_batches_allocated=" << planStats.AllocatedBatches
             // Build-mutex contention, ms per host frame and count: render
             // thread (resolves) and worker; resolve_locks = acquisitions by
             // the resolves (runs of up to 32 draws, not one per draw).
             << " plan_lock_wait_render_ms="
             << perFrameMs(planStats.ConsumerLockWaitNanoseconds,
                           windowPlanStats.ConsumerLockWaitNanoseconds)
             << " plan_lock_waits_render="
             << (planStats.ConsumerLockWaits - windowPlanStats.ConsumerLockWaits)
             << " plan_lock_wait_worker_ms="
             << perFrameMs(planStats.WorkerLockWaitNanoseconds,
                           windowPlanStats.WorkerLockWaitNanoseconds)
             << " plan_resolve_locks="
             << (planStats.ConsumerLocks - windowPlanStats.ConsumerLocks)
             << " plan_worker_idle_ms="
             << perFrameMs(planStats.WorkerIdleNanoseconds,
                           windowPlanStats.WorkerIdleNanoseconds);
        windowPlanStats = planStats;
      }
      // Waits between threads, ms per host frame: the guest blocked by the
      // frames-in-flight limit (renderer behind) or in Drain/Run (synchronous
      // renderer work), the render thread without commands (guest behind),
      // and the pacer's tail (spin = busy-wait, oversleep = woke late).
      {
        static Sm3dlNativeGame::NativeRenderCommandStream::WaitStats previousWaits{};
        static Sm3dlNativeGame::NativePacerTailCounters previousTail{};
        const auto waits = renderStream.GetWaitStats();
        const auto tail = realtimePacer.TailCounters();
        const auto perFrameMs = [&](uint64_t now, uint64_t before) {
          return static_cast<double>(now - before) / 1.0e6 / hostFrames;
        };
        perf << " sync: guest_wait_frames_ms="
             << perFrameMs(waits.SubmitWaitNanoseconds, previousWaits.SubmitWaitNanoseconds)
             << " guest_wait_frames_n=" << (waits.SubmitWaits - previousWaits.SubmitWaits)
             << " guest_wait_drain_ms="
             << perFrameMs(waits.DrainWaitNanoseconds, previousWaits.DrainWaitNanoseconds)
             << " guest_wait_drain_n=" << (waits.DrainWaits - previousWaits.DrainWaits)
             << " render_idle_ms="
             << perFrameMs(waits.WorkerIdleNanoseconds, previousWaits.WorkerIdleNanoseconds)
             << " signals_skipped=" << (waits.SkippedNotifies - previousWaits.SkippedNotifies)
             << " pacer_spin_ms="
             << perFrameMs(tail.SpinNanoseconds, previousTail.SpinNanoseconds)
             << " pacer_oversleep_ms="
             << perFrameMs(tail.OversleepNanoseconds, previousTail.OversleepNanoseconds)
             << " pacer_oversleep_max_ms="
             << static_cast<double>(realtimePacer.TakeMaximumOversleepNanoseconds()) / 1.0e6
             << " early_slot=" << (earlyFrameSlot ? 1 : 0)
             << " early_slot_releases="
             << (waits.EarlyFrameSlotReleases - previousWaits.EarlyFrameSlotReleases)
             << " early_slot_clock_frames=" << earlySlotClockFrames
             << ' ' << Sm3dlNativeGame::SwitchThreadPerfSummary()
             // Hang watchdog (logs/hang.txt): on, and reports written.
             << " hang_wd=" << (Sm3dlNativeGame::HangWatch::Running() ? 1 : 0)
             << " hang_reports=" << Sm3dlNativeGame::HangWatch::ReportsWritten();
#if defined(__SWITCH__)
        // Guard pages (config/guard_alloc): blocks made, live, quarantined.
        if (const auto guard = Sm3dlNativeGame::GuardAlloc::CurrentStats(); guard.Enabled) {
          perf << " guard_alloc=1 guard_made=" << guard.Guarded
               << " guard_live=" << guard.Live
               << " guard_quarantine=" << guard.Quarantined
               << " guard_fallbacks=" << guard.Fallbacks
               << " guard_skipped=" << guard.Skipped
               << " guard_canary=" << (guard.Canary ? 1 : 0)
               << " guard_canary_hits=" << guard.CanaryHits
               << " guard_double_frees=" << guard.DoubleFrees;
        }
#endif
        previousWaits = waits;
        previousTail = tail;
      }
      // Paced interpolation (config/fps60) and frame costs: frames of each
      // kind in the window, their GPU ms (GL_TIMESTAMP; gpu_timer=0 until
      // the clock is calibrated) and render-thread ms, the governor's level
      // and estimates, and the native replays skipped.
      {
        static NativeA32WindowSession::InterpolationPerfCounters previous{};
        NativeA32WindowSession::InterpolationPerfCounters current;
        {
          std::lock_guard lock(interpolationPerfMutex);
          current = interpolationPerf;
        }
        const auto frames = [&](size_t kind) {
          return current.Frames[kind] - previous.Frames[kind];
        };
        {
          // Controller read to swap (sm3dl_native_input_latency.h).
          const auto lag = inputLatency.Take();
          perf << " lag: lag_first_ms=" << lag.FirstMedianMs << " lag_first_max_ms=" << lag.FirstMaxMs
               << " lag_full_ms=" << lag.FullMedianMs << " lag_full_max_ms=" << lag.FullMaxMs
               << " lag_samples=" << lag.Samples
               << " frame_delay_ms=" << inputFrameDelayTotalMs / static_cast<double>(hostFrames)
               << " slot_wait_ms=" << frameSlotWaitTotalMs / static_cast<double>(hostFrames);
          inputFrameDelayTotalMs = 0.0;
          frameSlotWaitTotalMs = 0.0;
        }
        perf << " interp: pacing=" << (interpolationPacingOptions.KeepGameSpeed ? 1 : 0)
             << " interp_scale=" << current.ReducedScale
             << " level=" << Sm3dlNativeGame::InterpolatedSampleLevelName(
                    static_cast<Sm3dlNativeGame::InterpolatedSampleLevel>(current.Level))
             << " step_frames=" << frames(1)
             << " interp_frames=" << frames(2)
             << " interp_reduced=" << frames(3)
             << " interp_dropped=" << frames(4)
             << " other_frames=" << frames(0)
             << " reduced_refused=" << (current.ReducedRefused - previous.ReducedRefused)
             << " repeat_fallbacks=" << (current.RepeatFallbacks - previous.RepeatFallbacks)
             << " native_replay_skipped=" << (current.NativeReplaysSkipped - previous.NativeReplaysSkipped)
             << " probes=" << (current.Probes - previous.Probes)
             << " level_changes=" << (current.LevelChanges - previous.LevelChanges)
             << Sm3dlNativeGame::Sm3dlPicaDepthPrepassAutoReport()
             << " gpu_timer=" << (current.GpuTimer ? 1 : 0)
             << " gpu_ns_per_tick=" << current.GpuFactor;
        for (size_t kind = 0U; kind < Sm3dlNativeGame::kRenderFrameKindCount; ++kind) {
          const uint64_t gpuFrames = current.GpuFrames[kind] - previous.GpuFrames[kind];
          if (gpuFrames != 0U) {
            perf << " gpu_ms_" << Sm3dlNativeGame::kRenderFrameKindNames[kind] << '='
                 << ((current.GpuMs[kind] - previous.GpuMs[kind]) / gpuFrames);
            if (kind == 1U) {
              // The settings menu's "Show GPU time" line (gpu_ms_step).
              Sm3dlNativeGame::SettingsMenuRuntime::SetGpuMsStep(
                  (current.GpuMs[kind] - previous.GpuMs[kind]) / gpuFrames);
            }
          }
          if (frames(kind) != 0U) {
            perf << " rt_ms_" << Sm3dlNativeGame::kRenderFrameKindNames[kind] << '='
                 << ((current.CpuMs[kind] - previous.CpuMs[kind]) / frames(kind))
                 // Part of rt_ms_ blocked at the window acquire (not costed
                 // with config/interp_cpu_exclude_wait).
                 << " rt_wait_ms_" << Sm3dlNativeGame::kRenderFrameKindNames[kind] << '='
                 << ((current.WaitMs[kind] - previous.WaitMs[kind]) / frames(kind));
          }
        }
        // Visual-frame preparation before the first draw (matching and
        // analysis of the new guest frame) and its samples, ms per host frame.
        const auto visualMs = [&](uint64_t now, uint64_t before) {
          return static_cast<double>(now - before) / 1.0e6 / hostFrames;
        };
        perf << " rt_prepare_ms="
             << visualMs(current.VisualTiming.MatchingNanoseconds +
                             current.VisualTiming.AnalysisNanoseconds,
                         previous.VisualTiming.MatchingNanoseconds +
                             previous.VisualTiming.AnalysisNanoseconds)
             << " rt_match_ms="
             << visualMs(current.VisualTiming.MatchingNanoseconds,
                         previous.VisualTiming.MatchingNanoseconds)
             << " rt_sample_ms="
             << visualMs(current.VisualTiming.SamplingNanoseconds,
                         previous.VisualTiming.SamplingNanoseconds)
             << " preprep_prep="
             << (current.PrePrepare.ConsumedPrepare -
                 previous.PrePrepare.ConsumedPrepare)
             << " preprep_samp="
             << (current.PrePrepare.ConsumedSample -
                 previous.PrePrepare.ConsumedSample)
             << " preprep_skip="
             << (current.PrePrepare.SkippedBudget -
                 previous.PrePrepare.SkippedBudget)
             << " preprep_tight="
             << (current.PrePrepare.EarlyTightDeadline -
                 previous.PrePrepare.EarlyTightDeadline)
             << " preprep_to="
             << (current.PrePrepare.WaitTimedOut -
                 previous.PrePrepare.WaitTimedOut)
             << " preprep_mis="
             << (current.PrePrepare.DiscardedMismatch -
                 previous.PrePrepare.DiscardedMismatch);
        // Draws without a partner (config/interp_exact_step,
        // config/interp_carry_unmatched): per transition in the window.
        {
          const auto &now = current.Unmatched;
          const auto &before = previous.Unmatched;
          const auto transitions = now.Transitions - before.Transitions;
          const auto perTransition = [&](uint64_t a, uint64_t b) {
            return transitions != 0U ? static_cast<double>(a - b) / transitions
                                     : 0.0;
          };
          const auto options = preparedVisualTransition.Options();
          perf << " exact_step=" << (options.ExactStep ? 1 : 0)
               << " carry_unmatched=" << (options.CarryUnmatched ? 1 : 0)
               << " carry_rows=" << (Sm3dlNativeGame::Sm3dlPicaVisualCarryCameraRowsEnabled() ? 1 : 0)
               << " carry_particles=" << (Sm3dlNativeGame::Sm3dlPicaVisualCarryParticlesEnabled() ? 1 : 0)
               << " carry_rows_proj=" << (Sm3dlNativeGame::Sm3dlPicaVisualCarryRowsProjectionEnabled() ? 1 : 0)
               << " transitions=" << transitions
               << " trans_unmatched=" << (now.WithUnmatched - before.WithUnmatched)
               << " unmatched_prev=" << perTransition(now.UnmatchedPrevious, before.UnmatchedPrevious)
               << " unmatched_cur=" << perTransition(now.UnmatchedCurrent, before.UnmatchedCurrent)
               << " carried_cur=" << perTransition(now.CarriedCurrent, before.CarriedCurrent)
               << " inserted_prev=" << perTransition(now.InsertedPrevious, before.InsertedPrevious)
               << " unmatched_no_camera=" << perTransition(now.WithoutCamera, before.WithoutCamera)
               << " rows_proj_rejected=" << perTransition(now.RowsProjectionRejected, before.RowsProjectionRejected)
               << " camera_measured=" << (now.CameraMeasured - before.CameraMeasured)
               << " discontinuities=" << (now.Discontinuities - before.Discontinuities);
          const uint64_t skipSkinned = now.SkippedSkinned - before.SkippedSkinned;
          const uint64_t skipBlink = now.SkippedBlink - before.SkippedBlink;
          const uint64_t skipStencil = now.SkippedStencilTest - before.SkippedStencilTest;
          const uint64_t skipNoLayout = now.SkippedNoLayout - before.SkippedNoLayout;
          const uint64_t skipNonWorld = now.SkippedNonWorld - before.SkippedNonWorld;
          if ((skipSkinned | skipBlink | skipStencil | skipNoLayout | skipNonWorld) != 0U) {
            perf << " uncarried_skip(skin=" << perTransition(now.SkippedSkinned, before.SkippedSkinned)
                 << ",blink=" << perTransition(now.SkippedBlink, before.SkippedBlink)
                 << ",stencil=" << perTransition(now.SkippedStencilTest, before.SkippedStencilTest)
                 << ",nolayout=" << perTransition(now.SkippedNoLayout, before.SkippedNoLayout)
                 << ",nonworld=" << perTransition(now.SkippedNonWorld, before.SkippedNonWorld) << ")";
          }
        }
        perf << " est_step_ms=" << current.StepCostMs
             << " est_full_ms=" << current.FullEstimateMs
             << " est_reduced_ms=" << current.ReducedEstimateMs
             << " pair_budget_ms=" << current.BudgetMs
             << " decision_budget_ms=" << current.DecisionBudgetMs;
        // Dynamic resolution (config/dynamic_resolution): on, the scale now
        // and its lowest, the mean scale of the presented top-screen frames
        // in the window, the controller's pair average (GPU ms) and its
        // changes (down/up, ups undone soon) in the window.
        {
          static uint64_t previousPresented = 0U, previousMilli = 0U,
                          previousApplied = 0U, previousAppliedDraw = 0U;
          const auto &backendScale = Fast::PicaGlDynamicScale::gState;
          const uint64_t presented =
              backendScale.PresentedFrames.load(std::memory_order_relaxed);
          const uint64_t milli =
              backendScale.PresentedScaleMilli.load(std::memory_order_relaxed);
          const uint64_t applied =
              backendScale.Applied.load(std::memory_order_relaxed);
          const uint64_t appliedDraw =
              backendScale.AppliedAtDraw.load(std::memory_order_relaxed);
          const uint64_t presentedWindow = presented - previousPresented;
          perf << " drs=" << (current.DrsActive ? 1 : 0)
               << " drs_scale=" << current.DrsScale
               << " drs_min=" << current.DrsMinScale << " drs_scale_avg="
               << (presentedWindow != 0U
                       ? static_cast<double>(milli - previousMilli) /
                             1000.0 / static_cast<double>(presentedWindow)
                       : 0.0)
               << " drs_pair_ms=" << current.DrsPairMs
               << " drs_budget_ms=" << current.DrsBudgetMs
               << " drs_changes=" << (current.Drs.Changes - previous.Drs.Changes)
               << " drs_downs=" << (current.Drs.Downs - previous.Drs.Downs)
               << " drs_ups=" << (current.Drs.Ups - previous.Drs.Ups)
               << " drs_bounces=" << (current.Drs.Bounces - previous.Drs.Bounces)
               << " drs_applied=" << (applied - previousApplied)
               << " drs_applied_draw=" << (appliedDraw - previousAppliedDraw)
               << " drs_shed=" << (current.Drs.Shedding - previous.Drs.Shedding)
               << " drs_exempt="
               << backendScale.ExemptTargets.load(std::memory_order_relaxed);
          previousAppliedDraw = appliedDraw;
          previousPresented = presented;
          previousMilli = milli;
          previousApplied = applied;
        }
        previous = current;
      }
      // Presentation cadence (config/fps60_mode, sm3dl_native_cadence_governor.h),
      // per window: presents 1/2/3/4+ refreshes after the previous one, how
      // many refreshes each new picture stayed (hold_), repeats of the same
      // picture, changes of hold between consecutive pictures, late steps,
      // guest frames never shown, the lock (60/30) and its changes, ms at
      // 30, and the game thread's step pair (mean and p90 of the last 64).
      {
        static Sm3dlNativeGame::CadenceStats previousCadence{};
        static uint64_t previousSuperseded = 0U;
        Sm3dlNativeGame::CadenceStats cadence;
        bool thirty = false;
        double holdSeconds = 0.0;
        double gameP90 = 0.0;
        uint64_t superseded = 0U;
        {
          std::lock_guard lock(interpolationPerfMutex);
          cadence = interpolationPerf.Cadence;
          thirty = interpolationPerf.CadenceThirty;
          holdSeconds = interpolationPerf.CadenceHoldSeconds;
          gameP90 = interpolationPerf.GamePairP90Ms;
          superseded = interpolationPerf.SupersededFrames;
        }
        const auto delta = [](uint64_t now, uint64_t before) {
          return now - before;
        };
        static constexpr std::array<const char *, 4> kBuckets{"1", "2", "3",
                                                              "4p"};
        perf << " cadence: fps60_mode="
             << Sm3dlNativeGame::Fps60ModeName(
                    interpolationPacingOptions.Fps60Mode.Mode)
             << " lock=" << (thirty ? 30 : 60);
        for (size_t bucket = 0U; bucket < kBuckets.size(); ++bucket)
          perf << " present_" << kBuckets[bucket] << '='
               << delta(cadence.Intervals[bucket],
                        previousCadence.Intervals[bucket]);
        for (size_t bucket = 0U; bucket < kBuckets.size(); ++bucket)
          perf << " hold_" << kBuckets[bucket] << '='
               << delta(cadence.Holds[bucket], previousCadence.Holds[bucket]);
        const uint64_t pairs = cadence.GamePairs - previousCadence.GamePairs;
        perf << " repeats=" << delta(cadence.Repeats, previousCadence.Repeats)
             << " cadence_switches="
             << delta(cadence.CadenceSwitches, previousCadence.CadenceSwitches)
             << " late_steps="
             << delta(cadence.LateSteps, previousCadence.LateSteps)
             << " superseded_frames=" << (superseded - previousSuperseded)
             << " lock_changes="
             << delta(cadence.LockChanges, previousCadence.LockChanges)
             << " lock30_ms="
             << (cadence.ThirtySeconds - previousCadence.ThirtySeconds) * 1000.0
             << " hold_s=" << holdSeconds << " game_pair_ms="
             << (pairs != 0U ? (cadence.GamePairMsSum -
                                previousCadence.GamePairMsSum) /
                                   static_cast<double>(pairs)
                             : 0.0)
             << " game_pair_p90_ms=" << gameP90;
        // Late presentations by cause since the start (logs/hitches.txt) + micro-hitch buckets.
        for (size_t cause = 0U; cause < hitchCounts.size(); ++cause)
          perf << " hitch_"
               << Sm3dlNativeGame::HitchCauseName(
                      static_cast<Sm3dlNativeGame::HitchCause>(cause))
               << '=' << hitchCounts[cause].load(std::memory_order_relaxed);
        const uint64_t liveSyncFsReads = [&]() -> uint64_t {
          if (!syncFsPrepDoneCaptured.load(std::memory_order_relaxed)) {
            return 0U;
          }
          const auto &fsCounters = Sm3dlNativeGame::GetHitchFileReadCounters();
          const uint64_t syncDisk = fsCounters.SyncDiskCalls.load(std::memory_order_relaxed);
          const uint64_t atPrep = syncFsReadsAtPrepDone.load(std::memory_order_relaxed);
          return syncDisk >= atPrep ? (syncDisk - atPrep) : 0U;
        }();
        perf << " micro_17=" << hitchMicroBuckets[0].load(std::memory_order_relaxed)
             << " micro_18_5=" << hitchMicroBuckets[1].load(std::memory_order_relaxed)
             << " micro_20=" << hitchMicroBuckets[2].load(std::memory_order_relaxed)
             << " micro_25=" << hitchMicroBuckets[3].load(std::memory_order_relaxed)
             << " gpu_late=" << hitchGpuLateEvents.load(std::memory_order_relaxed)
             << " sync_fs_reads_live=" << liveSyncFsReads;
        // Frames that lost their vsync in this window (logs/spikes.txt):
        // refreshes lost, by the stage that went over budget.
        if (frameSpikesEnabled) {
          static Sm3dlNativeGame::FrameSpikeTotals::Snapshot previousSpikes;
          static uint64_t previousHolds = 0U;
          const auto spikes = spikeTotals.Take();
          const uint64_t holds = spikeHoldPresents.load(std::memory_order_relaxed);
          perf << " missed_refresh="
               << (spikes.MissedRefreshes - previousSpikes.MissedRefreshes)
               << " missed_frames="
               << (spikes.MissedFrames - previousSpikes.MissedFrames);
          for (size_t stage = 0U; stage < Sm3dlNativeGame::kSpikeStageCount; ++stage)
            perf << " missed_by_stage_"
                 << Sm3dlNativeGame::SpikeStageName(
                        static_cast<Sm3dlNativeGame::SpikeStage>(stage))
                 << '='
                 << (spikes.MissedByStage[stage] - previousSpikes.MissedByStage[stage]);
          perf << " hold_presents=" << (holds - previousHolds)
               << " spikes_dropped=" << spikeRing.Dropped();
          previousSpikes = spikes;
          previousHolds = holds;
          DrainFrameSpikes();
        }
        if (frameSpikesEnabled || pacerVsyncConfigured) {
          const auto vsync = vsyncClock.Read();
          const auto tail = realtimePacer.TailCounters();
          perf << " vsync_clock=" << (vsync.Valid ? 1 : 0)
               << " vsync_period_us=" << (vsync.PeriodNs / 1000.0)
               << " vsync_resets=" << vsync.Resets
               << " pacer_vsync=" << (pacerVsyncConfigured ? 1 : 0)
               << " pacer_vsync_waits=" << tail.VsyncAnchoredWaits
               << " pacer_vsync_snap_max_us="
               << (tail.MaximumVsyncSnapNanoseconds / 1000U)
               << " vsync_lock_drains=" << realtimePacer.VsyncLockDrainCount();
        }
        // Guest time per guest thread in this window: thr_<entry>_us and
        // thr_<entry>_n (dispatches).
        perf << " audio_deferred=" << (deferDspAudio ? 1 : 0)
             << " audio_in_render_wait=" << dspAudioInRenderWait;
        if (process.ThreadTimingEnabled()) {
          static std::array<Sm3dlNativeGame::NativeA32ThreadTime,
                            Sm3dlNativeGame::kNativeA32ThreadTimeSlots>
              previousThreads{};
          const auto& threads = process.ThreadTimes();
          for (size_t i = 0U; i < threads.size(); ++i) {
            if (threads[i].Dispatches == 0U) break;
            perf << " thr_" << std::hex << threads[i].EntryAddress << std::dec
                 << "_us="
                 << (threads[i].Nanoseconds - previousThreads[i].Nanoseconds) / 1000U
                 << " thr_" << std::hex << threads[i].EntryAddress << std::dec
                 << "_n=" << (threads[i].Dispatches - previousThreads[i].Dispatches);
          }
          previousThreads = threads;
        }
        // Textures the plan worker decoded ahead (hit) or the render thread
        // still decoded itself (miss), since the start.
        {
          const auto predecode =
              Fast::Sm3dl::SharedPicaPredecodeCache().Snapshot();
          perf << " predecode_hit=" << predecode.Hits
               << " predecode_miss=" << predecode.Misses
               << " predecode_evicted=" << predecode.Evicted
               << " predecode_kb=" << (predecode.Bytes >> 10U);
        }
        previousCadence = cadence;
        previousSuperseded = superseded;
      }
      // GPU residency and memory: every live count and byte total must stay
      // bounded over a long session (a texture cache that never released
      // ran the console out of memory after ~8 minutes).
      const auto gpu = api.GetNativePicaBackendStats();
      {
        constexpr double kMb = 1024.0 * 1024.0;
        perf << " gl_textures_live=" << gpu.TexturesLive
             << " gl_tex_mb=" << (gpu.TextureBytes / kMb)
             << " gl_tex_budget_mb=" << (gpu.TextureBudgetBytes / kMb)
             << " gl_tex_created=" << gpu.TexturesCreated
             << " gl_tex_evicted=" << gpu.TexturesEvicted
             << " gl_luts_live=" << gpu.LutsLive
             << " gl_lut_mb=" << (gpu.LutBytes / kMb)
             << " gl_programs=" << gpu.ProgramsLive
             << " gl_targets=" << gpu.TargetsLive
             << " gl_target_mb=" << (gpu.TargetBytes / kMb)
             << " gl_slab_mb=" << (gpu.SlabBytes / kMb)
             << " gl_displays=" << gpu.DisplaysLive
             << " gl_buffers_live=" << gpu.GeometryBuffersLive
             << " gl_buffer_mb=" << (gpu.GeometryBufferBytes / kMb)
             << " gl_geometry_entries=" << gpu.GeometryRegistryEntries
             << " gl_ring_orphans=" << gpu.StreamRingOrphans
             << " gl_oom=" << gpu.OutOfMemoryEvents
             << " gl_draws_skipped=" << gpu.SkippedDraws
             << " curtain_cap_lifts=" << transitionCurtainDrain.CapLifts()
             << " pending_at_lift=" << transitionCurtainDrain.PendingAtLiftTotal()
             << " hd_late_swaps=" << Fast::Deko3d::HdLateSwapsCount();
        // config/skip_bottom_screen: samples by decision (cumulative).
        if (picaPresentationScheduler.SkipBottomScreen()) {
          const auto bottom = picaPresentationScheduler.TakeBottomSkipCounters();
          perf << " bottom_skip: draws=" << bottom.SkippedDraws
               << " missing_sources=" << bottom.MissingSources;
          for (size_t reason = 0; reason < bottom.Samples.size(); ++reason) {
            perf << ' '
                 << Sm3dlNativeGame::BottomSkipReasonName(
                        static_cast<Sm3dlNativeGame::BottomSkipReason>(reason))
                 << '=' << bottom.Samples[reason];
          }
        }
        // Lock-free arena every window. The bytes in use need mallinfo(),
        // which holds the malloc lock shared with Mesa and walks the heap
        // (a corrupted heap crashes there): opt-in only, with
        // config/heap_stats or config/gpu_timing, every 20th window.
        static uint32_t heapWindows = 0U;
        if (&__malloc_current_mallinfo != nullptr) {
          const volatile size_t& arena = __malloc_current_mallinfo.arena;
          perf << " heap_arena_mb=" << (static_cast<double>(arena) / kMb);
        }
        if (&__malloc_max_sbrked_mem != nullptr) {
          const volatile size_t& peak = __malloc_max_sbrked_mem;
          perf << " heap_arena_peak_mb=" << (static_cast<double>(peak) / kMb);
        }
        // The newlib heap's hard cap: arena reaching it is std::bad_alloc.
        if (fake_heap_end > fake_heap_start) {
          perf << " heap_cap_mb="
               << (static_cast<double>(fake_heap_end - fake_heap_start) / kMb);
        }
        const uint32_t heapEvery =
            switchHeapCheckWindows != 0U ? switchHeapCheckWindows : 20U;
        // Not mallinfo(): with a corrupted free list (a double free leaves
        // p->bk == p) its walk never ends while it holds the malloc lock, and
        // the whole process freezes without a crash report (switch-logs/
        // crash1, 2026-10-17). The bounded walk checks every link and reports
        // instead (sm3dl_heap_bin_check.h); after a corruption it stops.
        static bool heapCorrupt = false;
        if ((switchHeapStatsEnabled || switchHeapCheckWindows != 0U) && !heapCorrupt &&
            heapWindows++ % heapEvery == 0U) {
          uint64_t usedBytes = 0U;
          Sm3dlNativeGame::HeapBinCheckResult heap;
          {
            Sm3dlNativeGame::HangWatch::StageScope hangHeap(
                Sm3dlNativeGame::HangWatch::Stage::PerfHeapWalk);
            heap = Sm3dlNativeGame::CheckSwitchMallocHeap(&usedBytes);
          }
          perf << " heap_used_mb=" << (static_cast<double>(usedBytes) / kMb)
               << " heap_free_chunks=" << heap.FreeChunks;
          if (!heap.Ok) {
            heapCorrupt = true;
            char details[512];
            Sm3dlNativeGame::HangWatch::Text text(details, sizeof(details));
            text.Str("heap_corrupt=").Str(heap.Reason).Str(" bin=").Dec(heap.Bin)
                .Str(" chunk=").Hex(heap.Chunk).Str(" size=").Hex(heap.ChunkSize)
                .Str(" fd=").Hex(heap.ChunkFd).Str(" bk=").Hex(heap.ChunkBk)
                .Str(" steps=").Dec(heap.Steps).Str(" host_frames=").Dec(runFrameCount);
            perf << ' ' << text.Data();
            Sm3dlNativeGame::HangWatch::ReportEvent(
                "HEAP CORRUPTED (scan of the malloc bins)", text.Data());
          }
        }
        uint64_t usedMemory = 0U;
        uint64_t totalMemory = 0U;
        if (R_SUCCEEDED(svcGetInfo(&usedMemory, InfoType_UsedMemorySize,
                                   CUR_PROCESS_HANDLE, 0)) &&
            R_SUCCEEDED(svcGetInfo(&totalMemory, InfoType_TotalMemorySize,
                                   CUR_PROCESS_HANDLE, 0))) {
          perf << " proc_used_mb=" << (usedMemory / kMb)
               << " proc_total_mb=" << (totalMemory / kMb);
        }
      }
      // OpenGL PICA draw path (config/gl_stats), per host frame: draws,
      // fixed-function GL calls issued and dropped by the state cache
      // (config/gl_state_cache), binds, uniform uploads and render-thread
      // time inside SubmitPicaDraw.
      {
        const auto& gl = gpu;
        if (gl.GlStatsEnabled) {
          static decltype(api.GetNativePicaBackendStats()) windowGl{};
          if (gl.PicaDraws < windowGl.PicaDraws ||
              gl.PicaPresents < windowGl.PicaPresents) {
            windowGl = {}; // backend state was recreated
          }
          const auto perFrame = [&](uint64_t now, uint64_t before) {
            return static_cast<double>(now - before) / hostFrames;
          };
          const uint64_t draws = gl.PicaDraws - windowGl.PicaDraws;
          const uint64_t issued =
              gl.GlStateCallsIssued - windowGl.GlStateCallsIssued;
          const uint64_t skipped =
              gl.GlStateCallsSkipped - windowGl.GlStateCallsSkipped;
          const uint64_t nanoseconds =
              gl.PicaDrawNanoseconds - windowGl.PicaDrawNanoseconds;
          perf << " gl_cache=" << (gl.GlStateCacheEnabled ? 1 : 0)
               << " gl_draws=" << perFrame(gl.PicaDraws, windowGl.PicaDraws)
               << " gl_presents="
               << perFrame(gl.PicaPresents, windowGl.PicaPresents)
               << " gl_state_calls=" << static_cast<double>(issued) / hostFrames
               << " gl_state_skipped="
               << static_cast<double>(skipped) / hostFrames
               << " gl_state_calls_per_draw="
               << (draws != 0U ? static_cast<double>(issued) / draws : 0.0)
               << " gl_program_binds="
               << perFrame(gl.GlProgramBinds, windowGl.GlProgramBinds)
               << " gl_texture_binds="
               << perFrame(gl.GlTextureBinds, windowGl.GlTextureBinds)
               << " gl_vao_binds="
               << perFrame(gl.GlVertexArrayBinds, windowGl.GlVertexArrayBinds)
               << " gl_fb_binds="
               << perFrame(gl.GlFramebufferBinds, windowGl.GlFramebufferBinds)
               << " gl_ubo_uploads="
               << perFrame(gl.PublishedUniformUploads,
                           windowGl.PublishedUniformUploads)
               << " gl_draw_ms="
               << static_cast<double>(nanoseconds) / 1.0e6 / hostFrames
               << " gl_us_per_draw="
               << (draws != 0U ? static_cast<double>(nanoseconds) / 1.0e3 / draws
                               : 0.0);
          windowGl = gl;
        }
      }
      // Work taken off the game thread (config/offload_*), per host frame:
      // the guest thread's time inside the draw submissions (part of
      // `guest`: decode, vertex/index/texture snapshots, hashes) and its
      // bytes, pica_submit without the guest resumed inside it, and the
      // game-thread cost of the previous perf line (format + write/enqueue).
      {
        static Sm3dlNativeGame::Sm3dlNativePicaSubmissionQueue::CaptureCounters
            previousCapture{};
        static double previousGuestInPica = 0.0;
        static double previousPicaSubmit = 0.0;
        static double previousPicaBoost = 0.0;
        static double previousPicaWait = 0.0;
        static double previousPicaDeliver = 0.0;
        static uint64_t previousWriterNanoseconds = 0U;
        const auto capture = submissionQueueStorage->Counters();
        const double picaSubmitSeconds = phaseTiming.PicaSubmitSeconds;
        const double picaSubmitDelta = picaSubmitSeconds - previousPicaSubmit;
        const double guestInPicaDelta =
            phaseTiming.GuestInsidePicaSubmitSeconds - previousGuestInPica;
        const double picaBoostDelta =
            phaseTiming.PicaSubmitBoostSeconds - previousPicaBoost;
        const double picaWaitDelta =
            phaseTiming.PicaSubmitWaitSeconds - previousPicaWait;
        const double picaDeliverDelta =
            phaseTiming.PicaSubmitDeliverSeconds - previousPicaDeliver;
        perf << " offload: offload_capture=" << (offload.Capture ? 1 : 0)
             << " offload_plan=" << (offload.Plan ? 1 : 0)
             << " offload_perf=" << (perfWriter.has_value() ? 1 : 0)
             << " offload_actors=" << (offload.Actors ? 1 : 0)
             << " pica_capture_ms="
             << static_cast<double>(capture.Nanoseconds - previousCapture.Nanoseconds) /
                    1.0e6 / hostFrames
             << " pica_capture_draws="
             << static_cast<double>(capture.Draws - previousCapture.Draws) / hostFrames
             << " capture_copy_kb="
             << static_cast<double>(capture.CopiedBytes - previousCapture.CopiedBytes) /
                    1024.0 / hostFrames
             << " capture_hash_kb="
             << static_cast<double>(capture.HashedBytes - previousCapture.HashedBytes) /
                    1024.0 / hostFrames
             << " index_range_reuses="
             << static_cast<double>(capture.IndexRangeReuses -
                                    previousCapture.IndexRangeReuses) /
                    hostFrames
             << " pica_submit_host_ms="
             << (picaSubmitDelta - guestInPicaDelta) * 1000.0 / hostFrames
             << " pica_submit_guest_ms="
             << (guestInPicaDelta - picaBoostDelta) * 1000.0 / hostFrames
             << " pica_submit_boost_ms="
             << picaBoostDelta * 1000.0 / hostFrames
             << " pica_submit_wait_ms="
             << picaWaitDelta * 1000.0 / hostFrames
             << " pica_submit_deliver_ms="
             << picaDeliverDelta * 1000.0 / hostFrames
             << " perf_line_ms=" << perfLineGameMs;
        // The save's time on the card in this window, only in windows with a
        // save (B35): sums and the longest single write or commit, in ms.
        {
          const auto saveIo = Sm3dlNativeGame::TakeCtrSaveIoTotals();
          if (saveIo.Writes != 0U || saveIo.Commits != 0U) {
            perf << " save_write_ms=" << static_cast<double>(saveIo.WriteNanoseconds) / 1.0e6
                 << " save_write_max_ms=" << static_cast<double>(saveIo.WriteMaxNanoseconds) / 1.0e6
                 << " save_writes=" << saveIo.Writes
                 << " save_commit_ms=" << static_cast<double>(saveIo.CommitNanoseconds) / 1.0e6
                 << " save_commit_max_ms=" << static_cast<double>(saveIo.CommitMaxNanoseconds) / 1.0e6
                 << " save_commits=" << saveIo.Commits;
          }
        }
        if (perfWriter.has_value()) {
          const uint64_t writer = perfWriter->WriteNanoseconds();
          perf << " perf_writer_ms="
               << static_cast<double>(writer - previousWriterNanoseconds) / 1.0e6
               << " perf_dropped=" << perfWriter->Dropped();
          previousWriterNanoseconds = writer;
        }
        previousCapture = capture;
        previousGuestInPica = phaseTiming.GuestInsidePicaSubmitSeconds;
        previousPicaSubmit = picaSubmitSeconds;
        previousPicaBoost = phaseTiming.PicaSubmitBoostSeconds;
        previousPicaWait = phaseTiming.PicaSubmitWaitSeconds;
        previousPicaDeliver = phaseTiming.PicaSubmitDeliverSeconds;
      }
      // Totals of a Mesa built with the Horizon shader cache (absent from
      // the stock devkitPro library, hence weak).
      if (mesa_switch_get_stats != nullptr) {
        static constexpr std::array<const char*, 25> kMesaNames{
            "glsl_compiles", "glsl_compile_ms", "glsl_compiles_skipped", "links", "link_ms",
            "link_glsl_ms", "link_st_ms", "links_from_cache", "nvc0_translates", "nvc0_translate_ms",
            "nvc0_cache_hits", "binary_loads", "binary_load_fails", "binary_load_ms", "binary_saves",
            "binary_save_ms", "cache_gets", "cache_get_hits", "cache_get_ms", "cache_corrupt",
            "cache_puts", "cache_put_bytes", "cache_put_ms", "cache_puts_dropped", "cache_has_key_hits"};
        std::array<uint64_t, 32> mesa{};
        const unsigned count = std::min<unsigned>(
            mesa_switch_get_stats(mesa.data(), static_cast<unsigned>(mesa.size())), kMesaNames.size());
        perf << " mesa:";
        for (unsigned index = 0; index < count; ++index) {
          const bool nanoseconds = std::string_view(kMesaNames[index]).ends_with("_ms");
          perf << ' ' << kMesaNames[index] << '='
               << (nanoseconds ? mesa[index] / 1000000U : mesa[index]);
        }
        if (mesa_switch_shader_cache_status != nullptr) {
          perf << " cache_status=\"" << mesa_switch_shader_cache_status() << '"';
        }
      }
      if (const auto formatTitlePerf = StarboardCtr::GetTitleHooks().Cheats.FormatPerfMetrics) {
        char titlePerfBuf[256];
        const size_t n = formatTitlePerf(titlePerfBuf, sizeof(titlePerfBuf));
        if (n > 0U) {
          const size_t clamped = std::min(n, sizeof(titlePerfBuf) - 1U);
          titlePerfBuf[clamped] = '\0';
          perf << ' ' << titlePerfBuf;
        }
      }
      perf << '\n';
      // config/gpu_timing: GPU/CPU per render-thread stage and GL call
      // counts over the same window (empty when off).
      if (Fast::GlPerf::Enabled()) {
        perf << Fast::GlPerf::TakeReport(runFrameCount) << '\n';
      }
      // deko3d: GPU time per frame over the same window (empty with GL).
      if (const std::string dkperf = Fast::Deko3dPerfReport(runFrameCount); !dkperf.empty()) {
        perf << dkperf << '\n';
      }
      // Comparison cycle (fast/backends/pica_ab_cycle.h): which variant
      // this window ran with, then the next window's variant. A variant
      // lasts three windows; the first one after a change holds the change
      // itself (new shader stages, new targets) and is marked window=0.
      if (const auto& ab = Fast::PicaAbCycle::GetConfig(); ab.Enabled) {
        static constexpr uint64_t kWindowsPerVariant = 3U;
        static uint64_t abWindows = 0U;
        static const auto abStart = std::chrono::steady_clock::now();
        auto& abState = Fast::PicaAbCycle::gState;
        const uint32_t activeIndex = abState.Index.load(std::memory_order_relaxed);
        perf << "abcycle host_frames=" << runFrameCount << " variant=" << activeIndex
             << " name=" << Fast::PicaAbCycle::NameOfIndex(ab, activeIndex)
             << " window=" << (abWindows % kWindowsPerVariant) << '\n';
        if (frameCount != windowGuestFrames) ++abWindows;
        const bool running =
            std::chrono::duration<double>(now - abStart).count() < ab.Minutes * 60.0;
        uint32_t nextIndex =
            running ? Fast::PicaAbCycle::IndexOfStep(abWindows / kWindowsPerVariant, ab.Variants.size()) : 0U;
        // A switch the settings menu changed is the menu's: its variant
        // runs as base.
        if (nextIndex != 0U &&
            (ab.Variants[nextIndex - 1U].Bits & abState.MenuTouched.load(std::memory_order_relaxed)) != 0U) {
          nextIndex = 0U;
        }
        if (nextIndex != activeIndex) {
          abState.Bits.store(nextIndex != 0U ? ab.Variants[nextIndex - 1U].Bits : 0U,
                             std::memory_order_relaxed);
          abState.Index.store(nextIndex, std::memory_order_relaxed);
          Sm3dlNativeGame::ApplySwitchPicaPlanAbToggle(
              Fast::PicaAbCycle::Toggled(Fast::PicaAbCycle::kPlanCore0));
          std::fprintf(stderr, "SM3DL_AB_CYCLE host_frames=%llu variant=%u name=%s\n",
                       static_cast<unsigned long long>(runFrameCount), nextIndex,
                       Fast::PicaAbCycle::NameOfIndex(ab, nextIndex));
        }
        abState.Running.store(running, std::memory_order_relaxed);
      }
      if (perfWriter.has_value()) {
        (void)perfWriter->Push(perf.str());
      } else {
        // The SD write (open, write, close) as before, on this thread.
        Sm3dlNativeGame::HangWatch::Mark(Sm3dlNativeGame::HangWatch::Stage::PerfFileClose);
        std::ofstream file(
            StarboardCtr::GetTitleHooks().Identity.SwitchLogPath("perf.txt"),
            std::ios::app);
        file << perf.str();
      }
      perfLineGameMs = SecondsSince(perfLineStart) * 1000.0;
      windowStart = now;
      windowValues = values;
      windowHostFrames = runFrameCount;
      windowGuestFrames = frameCount;
      Sm3dlNativeGame::HangWatch::Mark(Sm3dlNativeGame::HangWatch::Stage::FrameEnd);
    }
}

} // namespace Sm3dlA32Window
#endif
