// Paced 60 Hz interpolation: the governor that draws, reduces or drops the
// in-between frame (sm3dl_native_interpolation_pacing.h), the reduced-replay
// eligibility of a sample and the config parser.
#include "sm3dl_native_interpolation_pacing.h"
#include "sm3dl_native_gpu_variant_tuner.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

using Sm3dlNativeGame::InterpolatedSampleLevel;
using Sm3dlNativeGame::InterpolationPacingConfig;
using Sm3dlNativeGame::InterpolationPacingGovernor;
using Sm3dlNativeGame::InterpolationReducedScaleMode;

int gFailures = 0;

void Check(bool condition, const char *what, int line) {
  if (!condition) {
    std::fprintf(stderr, "FAIL line %d: %s\n", line, what);
    ++gFailures;
  }
}
#define CHECK(condition) Check((condition), #condition, __LINE__)

constexpr double kPair = 2000.0 / 60.0;

// The mechanics are tested on the bare pair (margin 0); the margin has its
// own tests.
InterpolationPacingGovernor Make(bool keepSpeed = true, float reduced = 0.0F,
                                 bool always = false, double marginMs = 0.0) {
  InterpolationPacingConfig config;
  config.MarginMs = marginMs;
  config.KeepGameSpeed = keepSpeed;
  config.ReducedScale = reduced;
  config.ReducedMode = always ? InterpolationReducedScaleMode::Always
                              : InterpolationReducedScaleMode::Auto;
  InterpolationPacingGovernor governor;
  governor.Configure(config, kPair, 2.0F, reduced > 0.0F);
  return governor;
}

// One pair: the step frame, then the in-between decision and its cost.
// interpolated(level) gives the cost of the in-between frame at that level.
template <typename Cost>
InterpolatedSampleLevel Pair(InterpolationPacingGovernor &governor,
                             double stepMs, Cost interpolated) {
  governor.ObserveStep(stepMs);
  const auto level = governor.Decide();
  governor.ObserveInterpolated(level, interpolated(level));
  return level;
}

double Costs(InterpolatedSampleLevel level, double full, double reduced,
             double dropped = 1.0) {
  switch (level) {
  case InterpolatedSampleLevel::Full:
    return full;
  case InterpolatedSampleLevel::Reduced:
    return reduced;
  case InterpolatedSampleLevel::Dropped:
    return dropped;
  }
  return full;
}

void TestNoMeasurementsKeepsPreferredLevel() {
  auto governor = Make();
  CHECK(governor.Decide() == InterpolatedSampleLevel::Full);
  auto always = Make(true, 1.5F, true);
  CHECK(always.Decide() == InterpolatedSampleLevel::Reduced);
}

void TestLightLoadDrawsEveryInBetweenFrame() {
  auto governor = Make();
  for (int pair = 0; pair < 600; ++pair) {
    CHECK(Pair(governor, 12.0, [](auto level) {
            return Costs(level, 12.0, 8.0);
          }) == InterpolatedSampleLevel::Full);
  }
  CHECK(governor.Stats().DroppedFrames == 0U);
  CHECK(governor.Stats().LevelChanges == 0U);
}

void TestHeavyLoadDropsWithoutReducedLevel() {
  auto governor = Make();
  int dropped = 0;
  for (int pair = 0; pair < 600; ++pair) {
    dropped += Pair(governor, 19.0, [](auto level) {
                 return Costs(level, 19.0, 12.0);
               }) == InterpolatedSampleLevel::Dropped
                   ? 1
                   : 0;
  }
  // Only the first DropAfter decisions and the probes (one in
  // ProbeInterval) draw a full in-between frame.
  CHECK(dropped >= 580);
  CHECK(governor.Level() == InterpolatedSampleLevel::Dropped);
}

void TestHeavyLoadReducesWhenTheReducedFrameFits() {
  auto governor = Make(true, 1.5F);
  int reduced = 0;
  for (int pair = 0; pair < 600; ++pair) {
    reduced += Pair(governor, 19.0, [](auto level) {
                 return Costs(level, 19.0, 10.5);
               }) == InterpolatedSampleLevel::Reduced
                   ? 1
                   : 0;
  }
  CHECK(reduced >= 580);
  CHECK(governor.Level() == InterpolatedSampleLevel::Reduced);
}

void TestEvenReducedTooSlowDrops() {
  auto governor = Make(true, 1.5F);
  for (int pair = 0; pair < 300; ++pair) {
    Pair(governor, 24.0, [](auto level) { return Costs(level, 24.0, 16.0); });
  }
  CHECK(governor.Level() == InterpolatedSampleLevel::Dropped);
}

void TestStepFrameAloneOverBudgetDrops() {
  auto governor = Make(true, 1.5F);
  for (int pair = 0; pair < 100; ++pair)
    Pair(governor, 36.0, [](auto level) { return Costs(level, 36.0, 20.0); });
  CHECK(governor.Level() == InterpolatedSampleLevel::Dropped);
}

void TestRecoversWhenTheSceneGetsLighterWithoutProbing() {
  auto governor = Make();
  for (int pair = 0; pair < 120; ++pair)
    Pair(governor, 20.0, [](auto level) { return Costs(level, 20.0, 12.0); });
  CHECK(governor.Level() == InterpolatedSampleLevel::Dropped);
  const auto probesBefore = governor.Stats().Probes;
  int pairsToRecover = -1;
  for (int pair = 0; pair < 60; ++pair) {
    const auto level = Pair(governor, 11.0, [](auto level) {
      return Costs(level, 11.0, 7.0);
    });
    if (level == InterpolatedSampleLevel::Full && pairsToRecover < 0)
      pairsToRecover = pair;
  }
  // The full in-between estimate follows the step frame's cost: a few
  // pairs for the step average to settle, no probe needed.
  CHECK(pairsToRecover >= 0 && pairsToRecover < 10);
  CHECK(governor.Level() == InterpolatedSampleLevel::Full);
  CHECK(governor.Stats().Probes == probesBefore);
}

void TestHysteresisDoesNotFlapNearTheBudget() {
  auto governor = Make();
  // Pairs between the recover (0.97) and budget (1.0) fractions, noisy.
  uint32_t seed = 12345U;
  for (int pair = 0; pair < 2000; ++pair) {
    seed = seed * 1664525U + 1013904223U;
    const double noise = ((seed >> 8) % 1000U) / 2500.0 - 0.2; // +-0.2 ms
    const double cost = 16.4 + noise;                           // pair ~32.8
    Pair(governor, cost, [&](auto level) { return Costs(level, cost, cost); });
  }
  CHECK(governor.Stats().LevelChanges <= 2U);
  CHECK(governor.Level() == InterpolatedSampleLevel::Full);

  // Coming back from dropped, the same pair must fit with margin: stays
  // dropped (up to probes) instead of alternating.
  auto dropped = Make();
  for (int pair = 0; pair < 100; ++pair)
    Pair(dropped, 18.0, [](auto level) { return Costs(level, 18.0, 18.0); });
  CHECK(dropped.Level() == InterpolatedSampleLevel::Dropped);
  const auto changes = dropped.Stats().LevelChanges;
  for (int pair = 0; pair < 600; ++pair)
    Pair(dropped, 16.4, [](auto level) { return Costs(level, 16.4, 16.4); });
  CHECK(dropped.Stats().LevelChanges == changes);
}

void TestHitchDoesNotKeepFramesOut() {
  auto governor = Make();
  for (int pair = 0; pair < 60; ++pair)
    Pair(governor, 12.0, [](auto level) { return Costs(level, 12.0, 8.0); });
  // A 120 ms step (a shader compiled): counted at most twice the average.
  governor.ObserveStep(120.0);
  int dropped = 0;
  for (int pair = 0; pair < 30; ++pair) {
    dropped += Pair(governor, 12.0, [](auto level) {
                 return Costs(level, 12.0, 8.0);
               }) == InterpolatedSampleLevel::Dropped
                   ? 1
                   : 0;
  }
  CHECK(dropped <= 4);
  CHECK(governor.Level() == InterpolatedSampleLevel::Full);
}

void TestNeverDropsWithoutKeepGameSpeed() {
  auto governor = Make(false);
  for (int pair = 0; pair < 200; ++pair) {
    CHECK(Pair(governor, 25.0, [](auto level) {
            return Costs(level, 25.0, 15.0);
          }) == InterpolatedSampleLevel::Full);
  }
  auto reduced = Make(false, 1.5F);
  for (int pair = 0; pair < 200; ++pair)
    Pair(reduced, 25.0, [](auto level) { return Costs(level, 25.0, 15.0); });
  CHECK(reduced.Level() == InterpolatedSampleLevel::Reduced);
  CHECK(reduced.Stats().DroppedFrames == 0U);
}

void TestAlwaysReducedNeverDrawsFull() {
  auto governor = Make(true, 1.5F, true);
  for (int pair = 0; pair < 300; ++pair) {
    CHECK(Pair(governor, 10.0, [](auto level) {
            return Costs(level, 10.0, 6.0);
          }) == InterpolatedSampleLevel::Reduced);
  }
}

void TestProbeRefreshesAStaleEstimate() {
  auto governor = Make();
  // The full in-between frame once cost far more than the step (an effect
  // only the in-between frame had), then became as cheap as the step.
  for (int pair = 0; pair < 20; ++pair)
    Pair(governor, 10.0, [](auto level) { return Costs(level, 30.0, 30.0); });
  CHECK(governor.Level() == InterpolatedSampleLevel::Dropped);
  int full = 0;
  for (int pair = 0; pair < 400; ++pair) {
    full += Pair(governor, 10.0, [](auto level) {
              return Costs(level, 10.0, 10.0);
            }) == InterpolatedSampleLevel::Full
                ? 1
                : 0;
  }
  CHECK(governor.Stats().Probes >= 1U);
  CHECK(governor.Level() == InterpolatedSampleLevel::Full);
  CHECK(full > 200);
}

// The point of dropping: a GPU-bound pair is late; the step frames stay on
// time when the in-between frames that do not fit go. Model: each frame
// occupies the GPU for its cost; a pair must end within two refreshes of
// its start (the step frame keeps the game's 30 Hz). Count late steps.
void TestDroppingKeepsStepFramesOnTime() {
  const auto simulate = [](bool keepSpeed) {
    auto governor = Make(keepSpeed);
    double gpuFree = 0.0;
    int lateSteps = 0;
    for (int pair = 0; pair < 900; ++pair) {
      const double start = pair * kPair;
      // A scene that alternates between light and heavy every 5 s.
      const double cost = (pair / 150) % 2 == 0 ? 11.0 : 19.0;
      const double stepStart = std::max(start, gpuFree);
      const double stepEnd = stepStart + cost;
      // Queued behind the previous pair by more than a refresh: the step
      // frame misses its slot and the backlog keeps growing.
      if (stepStart - start > 0.5 * kPair)
        ++lateSteps;
      governor.ObserveStep(cost);
      const auto level = governor.Decide();
      const double inBetween = Costs(level, cost, cost, 1.0);
      governor.ObserveInterpolated(level, inBetween);
      gpuFree = stepEnd + inBetween;
    }
    return lateSteps;
  };
  const int paced = simulate(true);
  const int unpaced = simulate(false);
  CHECK(paced <= 4);
  CHECK(unpaced > 100);
}

// Costs come back a few frames late (GPU timestamps read asynchronously):
// the governor must still settle, with one probe at a time.
void TestDelayedMeasurements() {
  auto governor = Make(true, 1.5F);
  struct Pending {
    bool Step;
    InterpolatedSampleLevel Level;
    double Cost;
  };
  std::vector<Pending> queue;
  int reduced = 0;
  for (int pair = 0; pair < 600; ++pair) {
    queue.push_back({true, InterpolatedSampleLevel::Full, 19.0});
    const auto level = governor.Decide();
    reduced += level == InterpolatedSampleLevel::Reduced ? 1 : 0;
    queue.push_back({false, level, Costs(level, 19.0, 10.5)});
    // Three frames of latency.
    while (queue.size() > 3U) {
      const auto result = queue.front();
      queue.erase(queue.begin());
      if (result.Step)
        governor.ObserveStep(result.Cost);
      else
        governor.ObserveInterpolated(result.Level, result.Cost);
    }
  }
  CHECK(reduced >= 580);
  CHECK(governor.Stats().Probes <= 10U);
}

// Console, 2026-10-17 (fps60, scale 2): perf.txt after 2.7 min showed
// level=dropped, interp_frames=0, probes=0, level_changes=0 with
// gpu_ms_step=15.93 rt_ms_step=11.68 est_step_ms=13.13 est_full_ms=13.22
// pair_budget_ms=33.33. The first seconds (no calibrated GPU clock) fed
// render-thread time plus the swap, vsync wait included (~27 ms a frame):
// dropped. Afterwards the pair fits and the governor must come back to full.
void TestConsoleStuckAtDroppedComesBackToFull() {
  auto governor = Make();
  CHECK(governor.Level() == InterpolatedSampleLevel::Full);
  // Start-up: inflated costs (11.7 ms of render thread + ~15 ms of swap).
  for (int pair = 0; pair < 30; ++pair)
    Pair(governor, 27.0, [](auto level) { return Costs(level, 27.0, 27.0); });
  CHECK(governor.Level() == InterpolatedSampleLevel::Dropped);
  // Calibrated GPU clock: the numbers of the console window.
  int full = 0;
  int pairsToFull = -1;
  for (int pair = 0; pair < 150; ++pair) {
    const auto level = Pair(governor, 13.13, [](auto level) {
      return Costs(level, 13.22, 13.22, 0.059);
    });
    if (level == InterpolatedSampleLevel::Full) {
      ++full;
      if (pairsToFull < 0) pairsToFull = pair;
    }
  }
  CHECK(pairsToFull >= 0 && pairsToFull <= 5);
  CHECK(full >= 140);
  CHECK(governor.Level() == InterpolatedSampleLevel::Full);
  CHECK(std::abs(governor.StepCostMs() - 13.13) < 0.01);
  CHECK(std::abs(governor.Estimate(InterpolatedSampleLevel::Full) - 13.22) <
        0.05);

  // The GPU side of that window: 15.93 ms step frames (render thread
  // 11.68). A 15.93 + 15.93 pair is 31.9 of 33.3: it fits, stays full.
  for (int pair = 0; pair < 600; ++pair) {
    CHECK(Pair(governor, std::max(15.93, 11.68), [](auto level) {
            return Costs(level, 15.93, 15.93, 0.059);
          }) == InterpolatedSampleLevel::Full);
  }
  // And from dropped it comes back to it as well (97% of 33.3 = 32.3).
  auto fromDropped = Make();
  for (int pair = 0; pair < 30; ++pair)
    Pair(fromDropped, 27.0, [](auto level) { return Costs(level, 27.0, 27.0); });
  CHECK(fromDropped.Level() == InterpolatedSampleLevel::Dropped);
  for (int pair = 0; pair < 60; ++pair)
    Pair(fromDropped, 15.93, [](auto level) {
      return Costs(level, 15.93, 15.93, 0.059);
    });
  CHECK(fromDropped.Level() == InterpolatedSampleLevel::Full);
}

// Full at the start, and no drop on a guess or on one slow pair.
void TestStartsFullAndDropsOnlyOnLastingMeasurements() {
  auto governor = Make();
  governor.ObserveStep(25.0);
  // The full in-between frame was never measured: kept.
  CHECK(governor.Decide() == InterpolatedSampleLevel::Full);
  CHECK(governor.Decide() == InterpolatedSampleLevel::Full);
  CHECK(governor.Decide() == InterpolatedSampleLevel::Full);
  governor.ObserveInterpolated(InterpolatedSampleLevel::Full, 25.0);
  // Measured over budget (50 of 33.3): dropped only on the third decision.
  CHECK(governor.Decide() == InterpolatedSampleLevel::Full);
  CHECK(governor.Decide() == InterpolatedSampleLevel::Full);
  CHECK(governor.Decide() == InterpolatedSampleLevel::Dropped);
  // One slow pair in a light scene does not drop.
  auto light = Make();
  for (int pair = 0; pair < 60; ++pair)
    Pair(light, 12.0, [](auto level) { return Costs(level, 12.0, 8.0); });
  light.ObserveStep(24.0);
  CHECK(light.Decide() == InterpolatedSampleLevel::Full);
  light.ObserveStep(12.0);
  for (int pair = 0; pair < 10; ++pair)
    CHECK(Pair(light, 12.0, [](auto level) { return Costs(level, 12.0, 8.0); }) ==
          InterpolatedSampleLevel::Full);
}

// Below the preferred level, probes keep re-measuring the level above.
void TestProbesHappenWhileDropped() {
  auto governor = Make();
  for (int pair = 0; pair < 600; ++pair)
    Pair(governor, 19.0, [](auto level) { return Costs(level, 19.0, 19.0); });
  CHECK(governor.Level() == InterpolatedSampleLevel::Dropped);
  CHECK(governor.Stats().Probes >= 8U);
}

void TestSampleClearsEveryTarget() {
  using Sm3dlNativeGame::ReducedReplayDraw;
  using Sm3dlNativeGame::ReducedReplayFill;
  using Sm3dlNativeGame::SampleClearsEveryTarget;
  const ReducedReplayDraw scene{10, 0x1000, 0x2000, 0x3000, 0x4000, true};
  const ReducedReplayDraw scene2{11, 0x1000, 0x2000, 0x3000, 0x4000, true};
  const ReducedReplayDraw ui{12, 0x1000, 0x2000, 0x3000, 0x4000, false};
  const ReducedReplayFill color{10, 0x1000, 0x2000};
  const ReducedReplayFill depth{10, 0x3000, 0x4000};
  const ReducedReplayFill lateColor{11, 0x1000, 0x2000};
  {
    const std::vector<ReducedReplayDraw> draws{scene, scene2, ui};
    const std::vector<ReducedReplayFill> fills{color, depth};
    CHECK(SampleClearsEveryTarget(draws, fills));
  }
  {
    // No depth clear while the draws test depth: last frame's depth.
    const std::vector<ReducedReplayDraw> draws{scene, scene2};
    const std::vector<ReducedReplayFill> fills{color};
    CHECK(!SampleClearsEveryTarget(draws, fills));
  }
  {
    // UI over a target whose depth is never used: colour clear suffices.
    const std::vector<ReducedReplayDraw> draws{ui};
    const std::vector<ReducedReplayFill> fills{
        ReducedReplayFill{12, 0x1000, 0x2000}};
    CHECK(SampleClearsEveryTarget(draws, fills));
  }
  {
    // The clear comes after the first draw into the target.
    const std::vector<ReducedReplayDraw> draws{scene, scene2};
    const std::vector<ReducedReplayFill> fills{lateColor, depth};
    CHECK(!SampleClearsEveryTarget(draws, fills));
  }
  {
    // A partial fill does not clear the target.
    const std::vector<ReducedReplayDraw> draws{ui};
    const std::vector<ReducedReplayFill> fills{
        ReducedReplayFill{12, 0x1000, 0x1800}};
    CHECK(!SampleClearsEveryTarget(draws, fills));
  }
  {
    const std::vector<ReducedReplayDraw> draws{};
    const std::vector<ReducedReplayFill> fills{};
    CHECK(SampleClearsEveryTarget(draws, fills));
  }
}

void TestParseReducedScale() {
  using Sm3dlNativeGame::ParseInterpolationReducedScale;
  CHECK(ParseInterpolationReducedScale("1.5", 2.0F) == 1.5F);
  CHECK(ParseInterpolationReducedScale("1,5\n", 2.0F) == 1.5F);
  CHECK(ParseInterpolationReducedScale(" 1.75 ", 2.0F) == 1.75F);
  CHECK(ParseInterpolationReducedScale("1.6", 2.0F) == 1.5F);
  CHECK(ParseInterpolationReducedScale("2", 2.0F) == 0.0F);
  CHECK(ParseInterpolationReducedScale("2.5", 2.0F) == 0.0F);
  CHECK(ParseInterpolationReducedScale("0.5", 2.0F) == 0.0F);
  CHECK(ParseInterpolationReducedScale("", 2.0F) == 0.0F);
  CHECK(ParseInterpolationReducedScale("abc", 2.0F) == 0.0F);
  CHECK(ParseInterpolationReducedScale("2", 3.0F) == 2.0F);
  CHECK(ParseInterpolationReducedScale("1.5", 1.0F) == 0.0F);
}

} // namespace

// tour15 (pgo5j, margin 0): a measured pair of 29-30 ms "fit" 33.3 and the
// area lost 3-5 FPS. With the default margin (5 ms) that pair drops, one of
// 26-27 is still drawn.
void TestMarginDropsPairsNearTheBudget() {
  using Sm3dlNativeGame::ParseInterpolationMarginMs;
  CHECK(InterpolationPacingConfig{}.MarginMs == 0.0); // pgo5i
  CHECK(Sm3dlNativeGame::kExcludedWaitMarginMs == 5.0);
  CHECK(ParseInterpolationMarginMs("0") == 0.0);
  CHECK(ParseInterpolationMarginMs("1,5\n") == 1.5);
  CHECK(ParseInterpolationMarginMs(" 2.25") == 2.25);
  CHECK(!ParseInterpolationMarginMs("x").has_value());
  CHECK(!ParseInterpolationMarginMs("").has_value());
  CHECK(!ParseInterpolationMarginMs("16").has_value());
  const auto steady = [](double marginMs, double stepMs, double fullMs) {
    auto governor = Make(true, 0.0F, false, marginMs);
    InterpolatedSampleLevel level = InterpolatedSampleLevel::Full;
    for (int pair = 0; pair < 300; ++pair) {
      governor.ObserveStep(stepMs);
      level = governor.Decide();
      governor.ObserveInterpolated(
          level, level == InterpolatedSampleLevel::Full ? fullMs : 0.5);
    }
    return governor.Level();
  };
  CHECK(steady(0.0, 15.0, 14.9) == InterpolatedSampleLevel::Full);
  CHECK(steady(5.0, 15.0, 14.9) == InterpolatedSampleLevel::Dropped);
  CHECK(steady(5.0, 13.5, 13.4) == InterpolatedSampleLevel::Full);
  // Never more than half the pair.
  CHECK(Make(true, 0.0F, false, 15.0).DecisionBudgetMs() == kPair - 15.0);
  InterpolationPacingConfig config;
  config.MarginMs = 15.0;
  InterpolationPacingGovernor governor;
  governor.Configure(config, 20.0, 2.0F, false); // a 100 Hz pair
  CHECK(governor.DecisionBudgetMs() == 10.0);
  CHECK(Make().DecisionBudgetMs() == kPair);
}

// GpuVariantTuner: draws the picture one way (A) or the other (B) and keeps
// the one with less GPU time, only under load. Results arrive late, tagged.
void TestGpuVariantTuner() {
  using Sm3dlNativeGame::GpuVariantTuner;
  GpuVariantTuner::Config config;
  config.EnterMs = 12.0;
  config.ExitMs = 8.0;
  config.BlockPictures = 4U;
  config.TrialPictures = 20U;
  config.HoldPictures = 100U;
  config.MinGain = 0.03;
  // Light load: always A, never a trial.
  {
    GpuVariantTuner tuner(config);
    for (int i = 0; i < 500; ++i) {
      const bool b = tuner.NextPicture();
      CHECK(!b);
      tuner.Observe(b, 6.0);
    }
    CHECK(tuner.CurrentState() == GpuVariantTuner::State::Idle && tuner.Trials() == 0U);
  }
  // Heavy load where B is faster (11 ms against 15): a trial, then B held;
  // the results come back three pictures late.
  const auto run = [&](double msA, double msB, int pictures, GpuVariantTuner &tuner) {
    std::vector<bool> pending;
    for (int i = 0; i < pictures; ++i) {
      pending.push_back(tuner.NextPicture());
      if (pending.size() > 3U) {
        const bool b = pending.front();
        pending.erase(pending.begin());
        tuner.Observe(b, b ? msB : msA);
      }
    }
  };
  {
    GpuVariantTuner tuner(config);
    run(15.0, 11.0, 400, tuner);
    CHECK(tuner.Trials() >= 1U && tuner.ChoicesB() >= 1U);
    CHECK(tuner.LastMeanA() > 14.9 && tuner.LastMeanB() < 11.1);
    CHECK(tuner.CurrentState() != GpuVariantTuner::State::Idle);
  }
  // Heavy load where B is slower: A is kept.
  {
    GpuVariantTuner tuner(config);
    run(15.0, 16.0, 400, tuner);
    CHECK(tuner.Trials() >= 1U && tuner.ChoicesB() == 0U && !tuner.ChosenB());
  }
  // B only 1% faster: under MinGain, A is kept.
  {
    GpuVariantTuner tuner(config);
    run(15.0, 14.85, 400, tuner);
    CHECK(tuner.Trials() >= 1U && tuner.ChoicesB() == 0U);
  }
  // A clear difference ends the trial early: 60 pictures of each would be
  // needed otherwise.
  {
    GpuVariantTuner::Config early = config;
    early.TrialPictures = 60U;
    early.EarlyPictures = 16U;
    GpuVariantTuner tuner(early);
    run(15.0, 11.0, 60, tuner);
    CHECK(tuner.Trials() == 1U && tuner.ChosenB());
  }
  // While holding, a scene that changes (B now slower than A) starts the
  // next trial early, and A is chosen.
  {
    GpuVariantTuner::Config drift = config;
    drift.HoldPictures = 5000U;
    drift.MinimumHoldPictures = 50U;
    GpuVariantTuner tuner(drift);
    run(15.0, 11.0, 200, tuner);
    CHECK(tuner.ChosenB() && tuner.Trials() == 1U);
    run(14.0, 20.0, 600, tuner);
    CHECK(!tuner.ChosenB() && tuner.Trials() >= 2U);
  }
  // Load falls after B was chosen: back to Idle (A) after the hold.
  {
    GpuVariantTuner tuner(config);
    run(15.0, 11.0, 200, tuner);
    CHECK(tuner.ChosenB());
    run(5.0, 5.0, 600, tuner);
    CHECK(tuner.CurrentState() == GpuVariantTuner::State::Idle && !tuner.ChosenB());
  }
  // Implausible times are ignored.
  {
    GpuVariantTuner tuner(config);
    tuner.Observe(false, 0.0);
    tuner.Observe(false, 5000.0);
    CHECK(tuner.CurrentState() == GpuVariantTuner::State::Idle && tuner.MeanMs() == 0.0);
  }
  // The same runs, counting the pictures drawn each way.
  const auto runCounting = [&](double msA, double msB, int pictures, GpuVariantTuner &tuner, int &drawnA,
                               int &drawnB, std::vector<bool> &pending) {
    for (int i = 0; i < pictures; ++i) {
      const bool b = tuner.NextPicture();
      (b ? drawnB : drawnA) += 1;
      pending.push_back(b);
      if (pending.size() > 3U) {
        const bool observed = pending.front();
        pending.erase(pending.begin());
        tuner.Observe(observed, observed ? msB : msA);
      }
    }
  };
  // A clear choice (B: 11 ms against 15) is checked with one block of the
  // other way when its hold ends, not tried in full again: over 20,000
  // pictures one trial, and four slow pictures per check. Each confirmed
  // check doubles the hold, up to MaximumHoldFactor times HoldPictures.
  {
    GpuVariantTuner::Config check = config;
    check.HoldPictures = 100U;
    check.LongHoldFactor = 3U;
    check.CheckPictures = 4U;
    check.MaximumHoldFactor = 12U;
    GpuVariantTuner tuner(check);
    int drawnA = 0, drawnB = 0;
    std::vector<bool> pending;
    runCounting(15.0, 11.0, 200, tuner, drawnA, drawnB, pending);
    CHECK(tuner.Trials() == 1U && tuner.ChosenB());
    const int slowInTrial = drawnA;
    runCounting(15.0, 11.0, 20000, tuner, drawnA, drawnB, pending);
    CHECK(tuner.Trials() == 1U && tuner.ChosenB());
    CHECK(tuner.Checks() >= 3U && tuner.ChecksConfirmed() == tuner.Checks());
    CHECK(drawnA - slowInTrial == static_cast<int>(tuner.Checks()) * 4);
    // Holds of 300, 600, 1200 (the cap), 1200, ...: about 17 checks, not the
    // 66 of a fixed hold of 300.
    CHECK(tuner.Checks() <= 20U);
    CHECK(tuner.LastMeanA() > 14.9 && tuner.LastMeanB() < 11.1);
  }
  // After a confirmed check a tight drift rule (5% after 80 held pictures)
  // does not start a trial in the unchanged scene: the block's four slow
  // pictures raise the running mean only for a while, and the baseline is
  // the mean from before the block.
  {
    GpuVariantTuner::Config check = config;
    check.HoldPictures = 100U;
    check.MinimumHoldPictures = 80U;
    check.DriftRetrial = 0.05;
    GpuVariantTuner tuner(check);
    int drawnA = 0, drawnB = 0;
    std::vector<bool> pending;
    runCounting(22.0, 11.0, 5000, tuner, drawnA, drawnB, pending);
    CHECK(tuner.Trials() == 1U && tuner.Checks() >= 2U && tuner.ChecksConfirmed() == tuner.Checks());
  }
  // One hitch among the block's four pictures does not confirm a choice
  // that is no longer clearly the faster way (medians, not means): the other
  // way costs 11.4 against 11, one of its four pictures 60.
  {
    GpuVariantTuner::Config check = config;
    check.HoldPictures = 100U;
    check.MinimumHoldPictures = 100000U;
    GpuVariantTuner tuner(check);
    run(15.0, 11.0, 200, tuner);
    CHECK(tuner.ChosenB() && tuner.Trials() == 1U);
    std::vector<bool> pending;
    int otherSeen = 0;
    for (int i = 0; i < 400 && tuner.Checks() == 0U; ++i) {
      pending.push_back(tuner.NextPicture());
      if (pending.size() > 3U) {
        const bool b = pending.front();
        pending.erase(pending.begin());
        double ms = b ? 11.0 : 11.4;
        if (!b && tuner.CurrentState() == GpuVariantTuner::State::Check && ++otherSeen == 2) ms = 60.0;
        tuner.Observe(b, ms);
      }
    }
    CHECK(tuner.Checks() == 1U && tuner.ChecksConfirmed() == 0U);
    CHECK(tuner.CurrentState() == GpuVariantTuner::State::Trial);
  }
  // Pictures asked for the chosen way come back tagged as the other way (a
  // scene with nothing for the pass): more of them than the block has, so
  // the check gives way to a full trial instead of comparing them.
  {
    GpuVariantTuner::Config check = config;
    check.HoldPictures = 100U;
    check.MinimumHoldPictures = 100000U;
    GpuVariantTuner tuner(check);
    run(15.0, 11.0, 200, tuner);
    CHECK(tuner.ChosenB() && tuner.Trials() == 1U);
    bool sawCheck = false;
    for (int i = 0; i < 2000 && tuner.Trials() == 1U; ++i) {
      (void)tuner.NextPicture();
      if (tuner.CurrentState() == GpuVariantTuner::State::Check) {
        sawCheck = true;
        tuner.Observe(false, 15.0); // every picture drawn without the pass
      } else {
        tuner.Observe(true, 11.0);
      }
      if (sawCheck && tuner.CurrentState() != GpuVariantTuner::State::Check) break;
    }
    CHECK(sawCheck && tuner.Checks() == 0U && tuner.CurrentState() == GpuVariantTuner::State::Trial);
  }
  // The same scene with CheckPictures 0: a full trial after every hold.
  {
    GpuVariantTuner::Config full = config;
    full.HoldPictures = 100U;
    full.CheckPictures = 0U;
    GpuVariantTuner tuner(full);
    int drawnA = 0, drawnB = 0;
    std::vector<bool> pending;
    runCounting(15.0, 11.0, 5000, tuner, drawnA, drawnB, pending);
    CHECK(tuner.Trials() >= 5U && tuner.Checks() == 0U);
  }
  // The scene changes slowly (no drift large enough for an early trial) and
  // the other way is now the faster one: the check does not confirm, a full
  // trial follows and the other way is chosen.
  {
    GpuVariantTuner::Config check = config;
    check.HoldPictures = 100U;
    check.MinimumHoldPictures = 100000U; // no early trial by drift in this test
    GpuVariantTuner tuner(check);
    int drawnA = 0, drawnB = 0;
    std::vector<bool> pending;
    runCounting(15.0, 11.0, 200, tuner, drawnA, drawnB, pending);
    CHECK(tuner.ChosenB() && tuner.Trials() == 1U);
    runCounting(11.5, 12.5, 600, tuner, drawnA, drawnB, pending);
    // (The new choice is not a clear one, so full trials follow its holds.)
    CHECK(!tuner.ChosenB() && tuner.Trials() >= 2U);
    CHECK(tuner.Checks() == 1U && tuner.ChecksConfirmed() == 0U);
  }
  // The other way only slightly slower (4%): under ConfirmGain, so a full
  // trial decides (and keeps B: it is still 4% faster, over MinGain).
  {
    GpuVariantTuner::Config check = config;
    check.HoldPictures = 100U;
    check.MinimumHoldPictures = 100000U;
    GpuVariantTuner tuner(check);
    int drawnA = 0, drawnB = 0;
    std::vector<bool> pending;
    runCounting(15.0, 11.0, 200, tuner, drawnA, drawnB, pending);
    runCounting(12.0, 11.5, 400, tuner, drawnA, drawnB, pending);
    CHECK(tuner.Checks() == 1U && tuner.ChecksConfirmed() == 0U && tuner.Trials() >= 2U && tuner.ChosenB());
  }
  // A choice that was not clear (B 5% faster) gets full trials, no checks.
  {
    GpuVariantTuner::Config check = config;
    check.HoldPictures = 100U;
    GpuVariantTuner tuner(check);
    int drawnA = 0, drawnB = 0;
    std::vector<bool> pending;
    runCounting(15.0, 14.25, 2000, tuner, drawnA, drawnB, pending);
    CHECK(tuner.ChosenB() && tuner.Trials() >= 3U && tuner.Checks() == 0U);
  }
  // The check's block never gets its GPU times: a full trial after a while.
  {
    GpuVariantTuner::Config check = config;
    check.HoldPictures = 100U;
    GpuVariantTuner tuner(check);
    run(15.0, 11.0, 200, tuner);
    CHECK(tuner.ChosenB() && tuner.Trials() == 1U);
    bool sawCheck = false;
    for (int i = 0; i < 2000 && tuner.Trials() == 1U; ++i) {
      const bool b = tuner.NextPicture();
      sawCheck = sawCheck || tuner.CurrentState() == GpuVariantTuner::State::Check;
      if (b) tuner.Observe(true, 11.0); // the other way's times are lost
    }
    CHECK(sawCheck && tuner.Trials() == 1U);
    CHECK(tuner.CurrentState() == GpuVariantTuner::State::Trial);
  }
  // Trial spike abort: when B regresses >= 12% over A, abort after 2 B samples
  // instead of burning a full 6-24 picture trial of slow prepass frames.
  {
    GpuVariantTuner::Config abortCfg = config;
    abortCfg.EarlyPictures = 16U;
    abortCfg.TrialPictures = 24U;
    abortCfg.TrialAbortRegressFraction = 0.12;
    GpuVariantTuner tuner(abortCfg);
    int drawnA = 0, drawnB = 0;
    std::vector<bool> pending;
    runCounting(13.0, 15.2, 40, tuner, drawnA, drawnB, pending);
    CHECK(tuner.Trials() == 1U && !tuner.ChosenB());
    CHECK(tuner.CurrentState() == GpuVariantTuner::State::Hold);
    CHECK(drawnB <= 8);
  }
  // Hold(B) spike escape: entering a vertex-heavy cutscene/boss while holding B
  // reverts immediately to Idle (plain A) after 2 spikes >= HoldBSpikeMs instead
  // of holding a hurting prepass for 600+ pictures.
  {
    GpuVariantTuner::Config escapeCfg = config;
    escapeCfg.HoldPictures = 5000U;
    escapeCfg.MinimumHoldPictures = 600U;
    escapeCfg.HoldBSpikeMs = 14.5;
    GpuVariantTuner tuner(escapeCfg);
    run(15.0, 11.0, 120, tuner);
    CHECK(tuner.CurrentState() == GpuVariantTuner::State::Hold && tuner.ChosenB());
    run(13.0, 11.0, 30, tuner); // advance mHeld >= 24
    CHECK(tuner.CurrentState() == GpuVariantTuner::State::Hold && tuner.ChosenB());
    tuner.Observe(true, 15.5);
    tuner.Observe(true, 15.8);
    CHECK(tuner.CurrentState() == GpuVariantTuner::State::Idle && !tuner.ChosenB());
  }
}

int main() {
  TestGpuVariantTuner();
  TestMarginDropsPairsNearTheBudget();
  TestNoMeasurementsKeepsPreferredLevel();
  TestLightLoadDrawsEveryInBetweenFrame();
  TestHeavyLoadDropsWithoutReducedLevel();
  TestHeavyLoadReducesWhenTheReducedFrameFits();
  TestEvenReducedTooSlowDrops();
  TestStepFrameAloneOverBudgetDrops();
  TestRecoversWhenTheSceneGetsLighterWithoutProbing();
  TestHysteresisDoesNotFlapNearTheBudget();
  TestHitchDoesNotKeepFramesOut();
  TestNeverDropsWithoutKeepGameSpeed();
  TestAlwaysReducedNeverDrawsFull();
  TestProbeRefreshesAStaleEstimate();
  TestDroppingKeepsStepFramesOnTime();
  TestDelayedMeasurements();
  TestConsoleStuckAtDroppedComesBackToFull();
  TestStartsFullAndDropsOnlyOnLastingMeasurements();
  TestProbesHappenWhileDropped();
  TestSampleClearsEveryTarget();
  TestParseReducedScale();
  if (gFailures != 0) {
    std::fprintf(stderr, "%d failure(s)\n", gFailures);
    return EXIT_FAILURE;
  }
  std::puts("sm3dl_native_interpolation_pacing_tests: ok");
  return EXIT_SUCCESS;
}
