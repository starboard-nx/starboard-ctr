// GPU time of a frame without the window acquire's idle gap
// (sm3dl_native_gpu_frame_timer.h). Regression: the console counted the
// gap as GPU work (18.5 ms per step frame against 12.3 ms of real work) and
// the interpolation governor dropped almost every in-between frame.

#include "sm3dl_native_gpu_frame_timer.h"
#include "sm3dl_native_gpu_variant_tuner.h"
#include "sm3dl_native_interpolation_pacing.h"

#include <algorithm>
#include <cstdio>
#include <vector>

namespace {

int gFailures = 0;

#define CHECK(condition)                                                      \
  do {                                                                        \
    if (!(condition)) {                                                       \
      std::fprintf(stderr, "%s:%d: CHECK(%s)\n", __FILE__, __LINE__,          \
                   #condition);                                               \
      ++gFailures;                                                            \
    }                                                                         \
  } while (false)

using Sm3dlNativeGame::NativeGpuFrameBusyTicks;

void TestWithoutAcquire() {
  CHECK(NativeGpuFrameBusyTicks(100, 300, 0, false, 0, 0) == 200U);
  // Queued behind the previous frame: starts at its end.
  CHECK(NativeGpuFrameBusyTicks(100, 300, 150, false, 0, 0) == 150U);
  // Previous end outside the frame: ignored.
  CHECK(NativeGpuFrameBusyTicks(100, 300, 400, false, 0, 0) == 200U);
  CHECK(NativeGpuFrameBusyTicks(300, 100, 0, false, 0, 0) == 0U);
}

void TestAcquireGapIsNotGpuWork() {
  // Scene 0-120, GPU idle while the render thread waits for the display
  // (120-180), scanout and UI 180-200.
  CHECK(NativeGpuFrameBusyTicks(0, 200, 0, true, 120, 180) == 140U);
  // GPU still busy when the acquire returned: no gap, nothing taken out.
  CHECK(NativeGpuFrameBusyTicks(0, 200, 0, true, 150, 150) == 150U + 50U);
  // Gap partly before a queued start or past the end: left in (inconsistent
  // timestamps are never subtracted).
  CHECK(NativeGpuFrameBusyTicks(0, 200, 130, true, 120, 180) == 70U);
  CHECK(NativeGpuFrameBusyTicks(0, 200, 0, true, 120, 260) == 200U);
  CHECK(NativeGpuFrameBusyTicks(0, 200, 0, true, 180, 120) == 200U);
}

// The governor's decision with the console's tour2 numbers: GPU span with
// the gap 18.5 ms (step) + 17.5 ms (in-between) drops; without it
// (12.3 + 10.0) the pair fits in 33.3 ms and the in-between frame is drawn.
void TestGovernorKeepsInBetweenWithoutTheGap() {
  using namespace Sm3dlNativeGame;
  const auto decide = [](double stepMs, double fullMs) {
    InterpolationPacingGovernor governor;
    InterpolationPacingConfig config;
    config.MarginMs = 0.0; // the measure alone (the margin: pacing tests)
    governor.Configure(config, 2000.0 / 60.0, 2.0F,
                       false);
    for (int frame = 0; frame < 240; ++frame) {
      governor.ObserveStep(stepMs);
      const auto level = governor.Decide();
      governor.ObserveInterpolated(level, level ==
                                                  InterpolatedSampleLevel::Full
                                              ? fullMs
                                              : 0.5);
    }
    return governor.Decide();
  };
  CHECK(decide(18.5, 17.5) == InterpolatedSampleLevel::Dropped);
  CHECK(decide(12.3, 10.0) == InterpolatedSampleLevel::Full);
}

// tour14 (2026-10-23): the render-thread side counted the blocking window
// acquire (glperf clear 7-10 ms in the windows that dropped). Per frame the
// governor takes max(GPU, render thread).
void TestRenderThreadBusyWithoutTheWait() {
  using Sm3dlNativeGame::NativeRenderThreadBusyMs;
  CHECK(NativeRenderThreadBusyMs(17.6, 9.8) > 7.79);
  CHECK(NativeRenderThreadBusyMs(17.6, 9.8) < 7.81);
  CHECK(NativeRenderThreadBusyMs(10.0, 0.0) == 10.0);
  CHECK(NativeRenderThreadBusyMs(10.0, -1.0) == 10.0);
  CHECK(NativeRenderThreadBusyMs(10.0, 12.0) == 0.0);
  CHECK(NativeRenderThreadBusyMs(0.0, 1.0) == 0.0);

  Sm3dlNativeGame::NativeRenderWaitClock clock;
  clock.Begin(100U);
  clock.End(160U);
  clock.Begin(200U);
  clock.End(230U);
  CHECK(clock.Take() == 90U);
  CHECK(clock.Take() == 0U);
  // End without begin, begin without end, clock going back: nothing.
  clock.End(500U);
  clock.Begin(600U);
  CHECK(clock.Take() == 0U);
  clock.End(700U);
  CHECK(clock.Take() == 0U);
  clock.Begin(800U);
  clock.End(790U);
  CHECK(clock.Take() == 0U);
}

void TestGovernorKeepsInBetweenWithoutTheRenderWait() {
  using namespace Sm3dlNativeGame;
  struct Frame {
    double Gpu, Cpu, Wait;
  };
  const auto decide = [](Frame step, Frame full, bool countWait) {
    const auto cost = [&](const Frame &frame) {
      return std::max(frame.Gpu, countWait ? frame.Cpu
                                           : NativeRenderThreadBusyMs(
                                                 frame.Cpu, frame.Wait));
    };
    InterpolationPacingGovernor governor;
    InterpolationPacingConfig config;
    config.MarginMs = 0.0; // the measure alone (the margin: pacing tests)
    governor.Configure(config, 2000.0 / 60.0, 2.0F,
                       false);
    for (int frame = 0; frame < 240; ++frame) {
      governor.ObserveStep(cost(step));
      const auto level = governor.Decide();
      governor.ObserveInterpolated(
          level, level == InterpolatedSampleLevel::Full ? cost(full) : 0.5);
    }
    return governor.Decide();
  };
  // A heavy window of tour14: GPU 14.5 + 14.0, render thread 19.0 and 15.5
  // ms of wall time of which ~10 and 7 are the acquire.
  const Frame step{14.5, 19.0, 10.0};
  const Frame full{14.0, 15.5, 7.0};
  CHECK(decide(step, full, true) == InterpolatedSampleLevel::Dropped);
  CHECK(decide(step, full, false) == InterpolatedSampleLevel::Full);
  // GPU over the pair: dropped either way (the fix only removes waits).
  const Frame gpuStep{17.5, 19.0, 10.0};
  const Frame gpuFull{17.0, 15.5, 7.0};
  CHECK(decide(gpuStep, gpuFull, false) == InterpolatedSampleLevel::Dropped);
}

void TestDepthPrepassDefaultTunerThresholds() {
  using Sm3dlNativeGame::GpuVariantTuner;
  GpuVariantTuner::Config defaults;
  CHECK(defaults.EnterMs == 12.5);
  CHECK(defaults.ExitMs == 9.5);

  const auto runWithLag = [](GpuVariantTuner &tuner, double msA, double msB,
                             int pictures) {
    std::vector<bool> pending;
    for (int i = 0; i < pictures; ++i) {
      pending.push_back(tuner.NextPicture());
      if (pending.size() > 3U) {
        const bool usedB = pending.front();
        pending.erase(pending.begin());
        tuner.Observe(usedB, usedB ? msB : msA);
      }
    }
  };

  // A heavy GPU scene above EnterMs (15.5 ms -> 10.6 ms with depth prepass)
  // engages immediately and stays in Hold/Check while B remains above ExitMs.
  {
    GpuVariantTuner tuner;
    runWithLag(tuner, 15.5, 10.6, 200);
    CHECK(tuner.Trials() == 1U && tuner.ChosenB());
    CHECK(tuner.CurrentState() == GpuVariantTuner::State::Hold);
    // Run past the long hold (3 * 1800 = 5400 pictures) to confirm Check keeps B.
    runWithLag(tuner, 15.5, 10.6, 6000);
    CHECK(tuner.ChosenB() && tuner.Checks() >= 1U &&
          tuner.ChecksConfirmed() == tuner.Checks());
    CHECK(tuner.CurrentState() != GpuVariantTuner::State::Idle);
  }

  // Light scenes (< 9.5 ms) stay Idle and never run a trial.
  {
    GpuVariantTuner tuner;
    runWithLag(tuner, 5.0, 5.0, 400);
    CHECK(tuner.CurrentState() == GpuVariantTuner::State::Idle &&
          tuner.Trials() == 0U);
  }

  // Sudden transition from light hub (4.0 ms) to heavy open stage
  // (17.5 ms plain vs 11.7 ms prepass) engages prepass rapidly (< 40 pictures).
  {
    GpuVariantTuner tuner;
    runWithLag(tuner, 4.0, 4.0, 120);
    CHECK(tuner.CurrentState() == GpuVariantTuner::State::Idle);
    runWithLag(tuner, 17.5, 11.7, 36);
    CHECK(tuner.CurrentState() == GpuVariantTuner::State::Hold && tuner.ChosenB());
  }

  // Holding plain A from a medium stage (12.8 ms) and entering a heavy stage
  // (17.5 ms vs 11.7 ms) breaks out of Hold without waiting 600 MinimumHoldPictures.
  {
    GpuVariantTuner tuner;
    runWithLag(tuner, 12.8, 13.0, 200);
    CHECK(tuner.CurrentState() == GpuVariantTuner::State::Hold && !tuner.ChosenB());
    runWithLag(tuner, 17.5, 11.7, 36);
    CHECK(tuner.CurrentState() == GpuVariantTuner::State::Hold && tuner.ChosenB());
  }

  // Stage transition clears stale Hold(off) back to Idle when GPU >= EnterMs,
  // while keeping Hold(on) active across heavy stages.
  {
    GpuVariantTuner tuner;
    runWithLag(tuner, 12.8, 13.0, 200);
    CHECK(tuner.CurrentState() == GpuVariantTuner::State::Hold && !tuner.ChosenB());
    tuner.NotifySceneTransition();
    CHECK(tuner.CurrentState() == GpuVariantTuner::State::Idle && !tuner.ChosenB());
    runWithLag(tuner, 16.5, 11.2, 32);
    CHECK(tuner.CurrentState() == GpuVariantTuner::State::Hold && tuner.ChosenB());
    tuner.NotifySceneTransition();
    CHECK(tuner.CurrentState() == GpuVariantTuner::State::Hold && tuner.ChosenB());
  }

  // Thrash guard: if plain A (13.0 ms) genuinely beat prepass B (14.5 ms),
  // staying at 13.0 ms must NOT repeatedly re-trigger trials.
  {
    GpuVariantTuner tuner;
    runWithLag(tuner, 13.0, 14.5, 160);
    CHECK(tuner.CurrentState() == GpuVariantTuner::State::Hold && !tuner.ChosenB());
    const uint64_t trialsBefore = tuner.Trials();
    runWithLag(tuner, 13.0, 14.5, 200);
    CHECK(tuner.Trials() == trialsBefore);
  }

  // Wave 31C heavy steady-load thrash guard: a steady 15.8 ms load with equal
  // A/B times must run exactly 1 trial across a 1,800-picture hold (never
  // looping every 25 pictures due to an absolute >= 15.0 ms trigger), while a
  // real >= 15% scene jump (18.5 ms) or hold expiry past 1,800 still re-trials.
  {
    GpuVariantTuner tuner;
    CHECK(tuner.ActiveConfig().HoldPictures == 1800U);
    runWithLag(tuner, 15.8, 15.8, 1800);
    CHECK(tuner.CurrentState() == GpuVariantTuner::State::Hold && !tuner.ChosenB());
    CHECK(tuner.Trials() == 1U);
    // Genuine >= 15% GPU jump (18.5 >= 15.8 * 1.15) breaks out early to re-trial.
    runWithLag(tuner, 18.5, 13.0, 48);
    CHECK(tuner.Trials() == 2U && tuner.ChosenB());
  }
  {
    GpuVariantTuner tuner;
    runWithLag(tuner, 15.8, 15.8, 1800);
    CHECK(tuner.Trials() == 1U && !tuner.ChosenB());
    // Hold expiry past 1,800 held pictures starts trial 2 cleanly.
    runWithLag(tuner, 15.8, 15.8, 200);
    CHECK(tuner.Trials() == 2U && !tuner.ChosenB());
  }

  // Lightening drift guard: holding B at 11.5 ms and panning to a lighter 8.0 ms
  // view (still above ExitMs) must NOT start a mid-scene oscillation trial.
  {
    GpuVariantTuner::Config cfg;
    cfg.HoldPictures = 5000U;
    cfg.MinimumHoldPictures = 50U;
    GpuVariantTuner tuner(cfg);
    runWithLag(tuner, 15.0, 11.5, 200);
    CHECK(tuner.CurrentState() == GpuVariantTuner::State::Hold && tuner.ChosenB());
    const uint64_t trialsBefore = tuner.Trials();
    runWithLag(tuner, 8.0, 8.0, 400);
    CHECK(tuner.Trials() == trialsBefore);
  }

  // Zero-eligible-B guard: if a heavy scene (13.5 ms) enters Trial but has zero
  // prepass-eligible draws (every frame reports usedB=false), Trial must exit
  // cleanly to Hold(A) instead of toggling prepass on/off indefinitely.
  {
    GpuVariantTuner tuner;
    for (int i = 0; i < 80; ++i) {
      (void)tuner.NextPicture();
      tuner.Observe(false, 13.5);
    }
    CHECK(tuner.CurrentState() == GpuVariantTuner::State::Hold && !tuner.ChosenB() &&
          tuner.Trials() == 1U);
  }

  // StartWithB opt-in (TitleHooks::StartDepthPrepassEnabled): begins in Hold(B)
  // on frame 0 so fillrate-heavy boot scenes avoid plain-A GPU overruns, keeps
  // B active across steady heavy scenes and scene transitions without falsely
  // tripping HoldBSpikeMs, drops to Idle on light scenes (< ExitMs) after the
  // initial hold, and switches cleanly to A after Trial if plain A is faster.
  {
    GpuVariantTuner::Config cfg;
    cfg.StartWithB = true;
    cfg.HoldBSpikeMs = 14.5;
    cfg.MinimumHoldPictures = 40U;
    cfg.HoldPictures = 100U;
    cfg.TrialPictures = 12U;
    GpuVariantTuner tuner(cfg);
    CHECK(tuner.CurrentState() == GpuVariantTuner::State::Hold &&
          tuner.ChosenB() && tuner.HeldVariant());
    CHECK(tuner.NextPicture());
    tuner.NotifySceneTransition();
    CHECK(tuner.CurrentState() == GpuVariantTuner::State::Hold && tuner.ChosenB());
    // Steady heavy scene (15.0 ms with B vs 20.7 ms with A): seeds mHoldMeanMs
    // at 12 frames so HoldBSpikeMs does not falsely drop B, then Trial confirms B.
    runWithLag(tuner, 20.7, 15.0, 35);
    CHECK(tuner.CurrentState() == GpuVariantTuner::State::Hold && tuner.ChosenB());
    runWithLag(tuner, 20.7, 15.0, 80);
    CHECK(tuner.CurrentState() == GpuVariantTuner::State::Hold && tuner.ChosenB() &&
          tuner.Trials() >= 1U);

    // Light scene (< ExitMs) returns to Idle after the initial hold.
    GpuVariantTuner lightTuner(cfg);
    runWithLag(lightTuner, 5.0, 5.0, 60);
    CHECK(lightTuner.CurrentState() == GpuVariantTuner::State::Idle &&
          !lightTuner.ChosenB());

    // Scene where plain A is genuinely faster switches to Hold(A) after Trial.
    GpuVariantTuner fasterATuner(cfg);
    runWithLag(fasterATuner, 10.5, 13.0, 120);
    CHECK(fasterATuner.CurrentState() == GpuVariantTuner::State::Hold &&
          !fasterATuner.ChosenB() && fasterATuner.Trials() >= 1U);
  }

  // Proven-B stage lock (LockProvenB=true): once a Trial proves B faster by
  // >= ProvenBGain (10%) or >= ProvenBGainMs (1.5 ms), Hold(B) stays locked on
  // spike, drift, and hold expiry above ExitMs (zero mid-stage off-probes), and
  // exits cleanly to Idle once GPU drops below ExitMs (or unlocks on transition).
  {
    GpuVariantTuner::Config cfg;
    cfg.MinGain = 0.06;
    cfg.TrialPictures = 12U;
    cfg.HoldPictures = 60U;
    cfg.MinimumHoldPictures = 20U;
    cfg.LongHoldFactor = 2U;
    cfg.TrialAbortRegressFraction = 0.12;
    cfg.HoldBSpikeMs = 14.5;
    cfg.LockProvenB = true;
    cfg.ProvenBGain = 0.10;
    cfg.ProvenBGainMs = 1.5;
    cfg.ProbeOffMaxMeanMs = 10.5;
    GpuVariantTuner tuner(cfg);
    runWithLag(tuner, 15.6, 12.6, 80);
    CHECK(tuner.CurrentState() == GpuVariantTuner::State::Hold &&
          tuner.ChosenB() && tuner.ProvenB() && tuner.Trials() == 1U);
    const uint64_t trialsAfterWin = tuner.Trials();
    // Advance past mHeld >= 24, then hit HoldBSpikeMs spikes >= 14.5 ms:
    // proven stage-winning B must stay locked ON (never evicted to Idle).
    runWithLag(tuner, 16.0, 12.6, 30);
    tuner.Observe(true, 16.2);
    tuner.Observe(true, 16.5);
    CHECK(tuner.CurrentState() == GpuVariantTuner::State::Hold &&
          tuner.ChosenB() && tuner.ProvenB());
    // Drift slower (+30% over baseline) and run well past hold expiry while
    // still above ExitMs: zero extra trials or off-checks!
    runWithLag(tuner, 19.5, 16.4, 300);
    CHECK(tuner.CurrentState() == GpuVariantTuner::State::Hold &&
          tuner.ChosenB() && tuner.ProvenB() &&
          tuner.Trials() == trialsAfterWin && tuner.Checks() == 0U);
    // Dropping below ExitMs (7.0 ms) cleanly returns to Idle and clears ProvenB.
    runWithLag(tuner, 7.0, 7.0, 200);
    CHECK(tuner.CurrentState() == GpuVariantTuner::State::Idle &&
          !tuner.ChosenB() && !tuner.ProvenB());
  }

  // Headroom guard (ProbeOffMaxMeanMs=10.5): even while holding an unproven
  // StartWithB prepass, never flip prepass=off when mMeanMs > 10.5 ms; once GPU
  // load sits safely inside [ExitMs, ProbeOffMaxMeanMs], off-probing is allowed.
  {
    GpuVariantTuner::Config cfg;
    cfg.StartWithB = true;
    cfg.HoldPictures = 40U;
    cfg.MinimumHoldPictures = 20U;
    cfg.TrialPictures = 12U;
    cfg.ProbeOffMaxMeanMs = 10.5;
    GpuVariantTuner tuner(cfg);
    CHECK(tuner.CurrentState() == GpuVariantTuner::State::Hold &&
          tuner.ChosenB() && !tuner.ProvenB());
    runWithLag(tuner, 18.8, 12.8, 160);
    CHECK(tuner.CurrentState() == GpuVariantTuner::State::Hold &&
          tuner.ChosenB() && tuner.Trials() == 0U && tuner.Checks() == 0U);
    // In the safe headroom band (9.9 ms in [9.5, 10.5]), hold expiry probes A.
    runWithLag(tuner, 9.8, 10.0, 140);
    CHECK(tuner.Trials() >= 1U);
  }

  // Symmetric Trial early-abort when A regresses >= 12% over B: aborts quickly
  // into Hold(B) with ProvenB=true instead of burning 16-24 slow plain-A frames.
  {
    GpuVariantTuner::Config cfg;
    cfg.BlockPictures = 4U;
    cfg.EarlyPictures = 16U;
    cfg.TrialPictures = 24U;
    cfg.TrialAbortRegressFraction = 0.12;
    cfg.LockProvenB = true;
    cfg.ProvenBGain = 0.10;
    cfg.ProvenBGainMs = 1.5;
    GpuVariantTuner tuner(cfg);
    // Enter Trial via 2 heavy plain-A samples, then measure A vs B.
    tuner.Observe(false, 18.5);
    tuner.Observe(false, 18.5);
    CHECK(tuner.CurrentState() == GpuVariantTuner::State::Trial);
    int drawnA = 0;
    std::vector<bool> pending;
    for (int i = 0; i < 40; ++i) {
      const bool b = tuner.NextPicture();
      if (!b && tuner.CurrentState() == GpuVariantTuner::State::Trial) {
        ++drawnA;
      }
      pending.push_back(b);
      if (pending.size() > 2U) {
        const bool oldB = pending.front();
        pending.erase(pending.begin());
        tuner.Observe(oldB, oldB ? 12.6 : 18.5);
      }
    }
    CHECK(tuner.CurrentState() == GpuVariantTuner::State::Hold &&
          tuner.ChosenB() && tuner.ProvenB() &&
          tuner.Trials() == 1U && drawnA <= 8);
  }
}

void TestDepthPrepassDockAwareTuner() {
  using Sm3dlNativeGame::GpuVariantTuner;
  using Sm3dlNativeGame::MakeDepthPrepassTunerConfig;

  const auto handheldCfg = MakeDepthPrepassTunerConfig(false);
  const auto dockedCfg = MakeDepthPrepassTunerConfig(true);
  const auto dockedStartB = MakeDepthPrepassTunerConfig(true, true);
  CHECK(handheldCfg.EnterMs == 10.5 && handheldCfg.MinGain == 0.04 &&
        !handheldCfg.StartWithB);
  CHECK(dockedCfg.EnterMs == 9.5 && dockedCfg.MinGain == 0.04 &&
        !dockedCfg.StartWithB);
  CHECK(dockedStartB.EnterMs == 9.5 && dockedStartB.MinGain == 0.04 &&
        dockedStartB.StartWithB);

  const auto runWithLag = [](GpuVariantTuner &tuner, double msA, double msB,
                             int pictures) {
    std::vector<bool> pending;
    for (int i = 0; i < pictures; ++i) {
      pending.push_back(tuner.NextPicture());
      if (pending.size() > 3U) {
        const bool usedB = pending.front();
        pending.erase(pending.begin());
        tuner.Observe(usedB, usedB ? msB : msA);
      }
    }
  };

  // Docked enters Trial at 10.0 ms (below handheld 10.5 ms) and picks B on a
  // 5.0% gain (10.0 -> 9.50 ms), while handheld remains Idle.
  {
    GpuVariantTuner hh(handheldCfg);
    GpuVariantTuner dk(dockedCfg);
    runWithLag(hh, 10.0, 9.50, 120);
    runWithLag(dk, 10.0, 9.50, 120);
    CHECK(hh.CurrentState() == GpuVariantTuner::State::Idle &&
          hh.Trials() == 0U);
    CHECK(dk.CurrentState() == GpuVariantTuner::State::Hold && dk.ChosenB() &&
          dk.Trials() == 1U);
  }

  // At 13.01 ms -> 12.28 ms (5.6% / -0.73 ms real win): both handheld and
  // docked accept (>= 4% MinGain), while a tiny 2.5% gain (13.0 -> 12.68 ms)
  // is still rejected by both so noise does not toggle prepass.
  {
    GpuVariantTuner hhWin(handheldCfg);
    GpuVariantTuner dkWin(dockedCfg);
    runWithLag(hhWin, 13.01, 12.28, 120);
    runWithLag(dkWin, 13.01, 12.28, 120);
    CHECK(hhWin.CurrentState() == GpuVariantTuner::State::Hold &&
          hhWin.ChosenB());
    CHECK(dkWin.CurrentState() == GpuVariantTuner::State::Hold &&
          dkWin.ChosenB());

    GpuVariantTuner hhNoise(handheldCfg);
    GpuVariantTuner dkNoise(dockedCfg);
    runWithLag(hhNoise, 13.0, 12.68, 120);
    runWithLag(dkNoise, 13.0, 12.68, 120);
    CHECK(hhNoise.CurrentState() == GpuVariantTuner::State::Hold &&
          !hhNoise.ChosenB());
    CHECK(dkNoise.CurrentState() == GpuVariantTuner::State::Hold &&
          !dkNoise.ChosenB());
  }

  // Dock-mode change clears an active 1,800-picture Hold(off) immediately so
  // docking mid-scene triggers a clean trial with docked thresholds.
  {
    GpuVariantTuner tuner(handheldCfg);
    runWithLag(tuner, 13.0, 13.2, 120);
    CHECK(tuner.CurrentState() == GpuVariantTuner::State::Hold &&
          !tuner.ChosenB());
    tuner.NotifyDockModeChange(dockedCfg);
    CHECK(tuner.CurrentState() == GpuVariantTuner::State::Idle &&
          !tuner.ChosenB() && tuner.ActiveConfig().EnterMs == 9.5 &&
          tuner.ActiveConfig().MinGain == 0.04);
    runWithLag(tuner, 10.2, 9.6, 80);
    CHECK(tuner.CurrentState() == GpuVariantTuner::State::Hold &&
          tuner.ChosenB());

    // Switching to StartWithB config enters Hold(B) immediately.
    tuner.NotifyDockModeChange(dockedStartB);
    CHECK(tuner.CurrentState() == GpuVariantTuner::State::Hold &&
          tuner.ChosenB() && tuner.ActiveConfig().StartWithB);
  }
}

} // namespace

int main() {
  TestRenderThreadBusyWithoutTheWait();
  TestGovernorKeepsInBetweenWithoutTheRenderWait();
  TestWithoutAcquire();
  TestAcquireGapIsNotGpuWork();
  TestGovernorKeepsInBetweenWithoutTheGap();
  TestDepthPrepassDefaultTunerThresholds();
  TestDepthPrepassDockAwareTuner();
  if (gFailures != 0) {
    std::fprintf(stderr, "%d failure(s)\n", gFailures);
    return 1;
  }
  std::printf("sm3dl_native_gpu_frame_timer_tests: ok\n");
  return 0;
}
