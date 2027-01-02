// Dynamic resolution controller (sm3dl_native_dynamic_resolution.h):
// limits, hysteresis, settling after a change, bounce backoff and the
// config parser.
#include "sm3dl_native_dynamic_resolution.h"
#include "sm3dl_native_gpu_variant_tuner.h"
#include "fast/backends/gl_pica_dynamic_scale.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace {

using Sm3dlNativeGame::DynamicResolutionConfig;
using Sm3dlNativeGame::DynamicResolutionController;
using Sm3dlNativeGame::ParseDynamicResolutionMinScale;
using Sm3dlNativeGame::ParseDynamicResolutionPinMinScale;

int gFailures = 0;

void Check(bool condition, const char *what, int line) {
  if (!condition) {
    std::fprintf(stderr, "FAIL line %d: %s\n", line, what);
    ++gFailures;
  }
}
#define CHECK(condition) Check((condition), #condition, __LINE__)

constexpr double kPair = 2000.0 / 60.0;

bool Near(double a, double b) { return std::fabs(a - b) < 1.0e-4; }

// The threshold tests below use the bare timer pair (no hidden GPU); the
// tour19 tests use the defaults.
DynamicResolutionController Make(float minScale = 2.25F,
                                 double hiddenMs = 0.0) {
  DynamicResolutionConfig config;
  config.MaxScale = 3.0F;
  config.MinScale = minScale;
  config.HiddenGpuMs = hiddenMs;
  DynamicResolutionController controller;
  controller.Configure(config, kPair);
  return controller;
}

// A scene whose pair costs `pairAt3` ms at scale 3 and follows the
// controller's own pixel model at other scales.
double PairAt(const DynamicResolutionController &c, double pairAt3) {
  return pairAt3 * c.CostRatio(3.0F, c.Scale());
}

void Run(DynamicResolutionController &c, double pairAt3, int steps) {
  for (int i = 0; i < steps; ++i)
    (void)c.ObservePair(PairAt(c, pairAt3));
}

void TestParser() {
  CHECK(Near(ParseDynamicResolutionMinScale("", 3.0F), 2.25));
  CHECK(Near(ParseDynamicResolutionMinScale("\n", 3.0F), 2.25));
  CHECK(Near(ParseDynamicResolutionMinScale("2.25", 3.0F), 2.25));
  CHECK(Near(ParseDynamicResolutionMinScale("2,5\r\n", 3.0F), 2.5));
  CHECK(Near(ParseDynamicResolutionMinScale(" 2.6", 3.0F), 2.5));
  CHECK(Near(ParseDynamicResolutionMinScale("2", 3.0F), 2.0));
  // Above the configured scale: nothing to vary.
  CHECK(Near(ParseDynamicResolutionMinScale("4", 3.0F), 3.0));
  // Below 1 or unreadable: the default.
  CHECK(Near(ParseDynamicResolutionMinScale("0.5", 3.0F), 2.25));
  CHECK(Near(ParseDynamicResolutionMinScale("abc", 3.0F), 2.25));
  // Low configured scales never go below 1.
  CHECK(Near(ParseDynamicResolutionMinScale("", 1.5F), 1.0));
  CHECK(Near(ParseDynamicResolutionMinScale("", 1.0F), 1.0));
  // Fixed sub-rectangle scale mode ("fixed=3" / "fixed 2.5").
  CHECK(!ParseDynamicResolutionPinMinScale("3.0"));
  CHECK(ParseDynamicResolutionPinMinScale("fixed=3"));
  CHECK(ParseDynamicResolutionPinMinScale(" fixed 2.5\n"));
  CHECK(Near(ParseDynamicResolutionMinScale("fixed=2.5", 4.5F), 2.5));
  CHECK(Near(ParseDynamicResolutionMinScale("fixed=", 4.5F), 3.75));
  DynamicResolutionConfig pinnedCfg;
  pinnedCfg.MaxScale = 4.5F;
  pinnedCfg.MinScale = 3.0F;
  pinnedCfg.PinMinScale = true;
  DynamicResolutionController pinned;
  pinned.Configure(pinnedCfg, kPair);
  CHECK(Near(pinned.Scale(), 3.0));
  for (int i = 0; i < 200; ++i)
    CHECK(!pinned.ObservePair(5.0));
  CHECK(Near(pinned.Scale(), 3.0));
}

void TestLevels() {
  auto c = Make();
  CHECK(c.LowestLevel() == 3U);
  CHECK(Near(c.ScaleOf(0U), 3.0));
  CHECK(Near(c.ScaleOf(1U), 2.75));
  CHECK(Near(c.ScaleOf(3U), 2.25));
  CHECK(Near(c.ScaleOf(9U), 2.25));
  auto none = Make(3.0F);
  CHECK(none.LowestLevel() == 0U);
  // Nothing to vary: never changes, whatever the cost.
  for (int i = 0; i < 100; ++i)
    CHECK(!none.ObservePair(60.0));
  CHECK(Near(none.Scale(), 3.0));
}

// A pair that fits stays at the configured scale.
void TestFitsStaysAtMax() {
  auto c = Make();
  Run(c, 20.0, 600);
  CHECK(Near(c.Scale(), 3.0));
  CHECK(c.Stats().Changes == 0U);
}

// tour17 Water Temple: 2 x 14.8 ms at 3.0 goes down, and settles at the
// first scale whose pair is under 85% (28.3 ms): 2.75 (~26.3 ms).
void TestWaterTempleGoesDownOneStep() {
  auto c = Make();
  const double water = 2.0 * 14.8;
  // Over budget, but only after DownAfter results in a row.
  CHECK(!c.ObservePair(water));
  CHECK(!c.ObservePair(water));
  CHECK(c.ObservePair(water));
  CHECK(Near(c.Scale(), 2.75));
  Run(c, water, 1200);
  CHECK(Near(c.Scale(), 2.75));
  CHECK(c.Stats().Downs == 1U);
  CHECK(c.Stats().Ups == 0U);
}

// One slow result (a hitch) does not move the scale.
void TestSingleSpikeIgnored() {
  auto c = Make();
  Run(c, 20.0, 30);
  (void)c.ObservePair(60.0);
  Run(c, 20.0, 30);
  CHECK(Near(c.Scale(), 3.0));
}

// Never below the minimum, whatever the cost.
void TestMinimumLimit() {
  auto c = Make();
  Run(c, 80.0, 2000);
  CHECK(Near(c.Scale(), 2.25));
  CHECK(c.Level() == c.LowestLevel());
  auto high = Make(2.5F);
  Run(high, 80.0, 2000);
  CHECK(Near(high.Scale(), 2.5));
}

// After a change the next SettleSteps results (old scale, late GPU
// timestamps) are ignored: no second step down on stale costs.
void TestSettleAfterChange() {
  auto c = Make();
  for (int i = 0; i < 3; ++i)
    (void)c.ObservePair(40.0);
  CHECK(Near(c.Scale(), 2.75));
  // Five more stale results at the old cost: still 2.75.
  for (int i = 0; i < 5; ++i)
    CHECK(!c.ObservePair(40.0));
  CHECK(Near(c.Scale(), 2.75));
  // Fresh results still over budget: the next step down after DownAfter.
  CHECK(!c.ObservePair(40.0));
  CHECK(!c.ObservePair(40.0));
  CHECK(c.ObservePair(40.0));
  CHECK(Near(c.Scale(), 2.5));
}

// Up only with sustained room: UpAfter results in a row whose predicted
// pair at the scale above fits UpFraction (inside the normal 1x band above the
// ampleRoom threshold); one mild spike is averaged away, three break the run.
void TestUpNeedsSustainedRoom() {
  auto c = Make();
  Run(c, 40.0, 200);
  CHECK(Near(c.Scale(), 2.25));
  // Moderate room at 2.25 (20.5 ms -> predicted ~23.63 ms at 2.5, above the
  // ampleRoom 23.33 ms threshold and <= 26.67 ms UpFraction -> 1x recovery).
  const double moderateAt225 = 20.5;
  for (int i = 0; i < 30; ++i)
    (void)c.ObservePair(moderateAt225);
  CHECK(Near(c.Scale(), 2.25));
  // One mild slow result is averaged away and does not break the run...
  {
    auto spiked = c;
    (void)spiked.ObservePair(30.0);
    for (int i = 0; i < 33; ++i)
      (void)spiked.ObservePair(moderateAt225);
    CHECK(Near(spiked.Scale(), 2.5));
  }
  // ...but three heavy results in a row lift the predicted pair over 80% and do.
  for (int i = 0; i < 3; ++i)
    (void)c.ObservePair(40.0);
  CHECK(Near(c.Scale(), 2.25));
  for (int i = 0; i < 59; ++i)
    (void)c.ObservePair(moderateAt225);
  CHECK(Near(c.Scale(), 2.25));
  for (int i = 0; i < 30; ++i)
    (void)c.ObservePair(moderateAt225);
  CHECK(Near(c.Scale(), 2.5));
  // Then the rest of the way up (each level settles and waits again).
  Run(c, 26.0, 400);
  CHECK(Near(c.Scale(), 3.0));
}

// Ample headroom (predicted <= (UpFraction - 0.10) * budget, e.g. light World
// Map after a spike): recovers 2x faster and decays tail-late hold-up 3x faster.
void TestAmpleRoomFastRecovery() {
  auto c = Make();
  Run(c, 40.0, 200);
  CHECK(Near(c.Scale(), 2.25));
  const double light = 18.0; // predicted ~14.85 ms <= 20.67 ms (ampleRoom)
  Run(c, light, 25);
  CHECK(Near(c.Scale(), 2.25));
  // 2x under-budget accumulation crosses UpAfter (60) well before 60 steps.
  Run(c, light, 15);
  CHECK(Near(c.Scale(), 2.5));
  // Three consecutive spikes still break an ample-room run.
  Run(c, light, 20);
  for (int i = 0; i < 3; ++i)
    (void)c.ObservePair(40.0);
  CHECK(Near(c.Scale(), 2.5));
  Run(c, light, 25);
  CHECK(Near(c.Scale(), 2.5));
  Run(c, light, 20);
  CHECK(Near(c.Scale(), 2.75));
  Run(c, light, 120);
  CHECK(Near(c.Scale(), 3.0));
}

// Hysteresis: between the up threshold (predicted <= 80%) and the down one
// (> 85%) nothing moves. 2.75 measuring 27 ms (81%): it would cost ~30.3
// at 3.0, so it stays; 3.0 measuring 27.5 (82.5%) stays as well.
void TestHysteresisBand() {
  auto c = Make();
  for (int i = 0; i < 3; ++i)
    (void)c.ObservePair(30.0);
  CHECK(Near(c.Scale(), 2.75));
  for (int i = 0; i < 1000; ++i)
    (void)c.ObservePair(27.0);
  CHECK(Near(c.Scale(), 2.75));
  CHECK(c.PredictedUpPairMs() > 0.85 * kPair);
  auto top = Make();
  for (int i = 0; i < 1000; ++i)
    (void)top.ObservePair(27.5);
  CHECK(Near(top.Scale(), 3.0));
}

// An up step that has to come back down soon doubles the wait before the
// next try of that level; a level that holds returns to UpAfter.
void TestBounceBackoff() {
  auto c = Make();
  for (int i = 0; i < 3; ++i)
    (void)c.ObservePair(30.0);
  CHECK(Near(c.Scale(), 2.75));
  CHECK(c.UpWait(1U) == 60U);
  // Model says 3.0 fits (25 at 2.75 -> ~28.1 > 26.7: not yet). Use 23:
  // predicted ~25.9 <= 26.7, so it goes up after 60 + settle.
  Run(c, 23.0 / c.CostRatio(3.0F, 2.75F), 70);
  CHECK(Near(c.Scale(), 3.0));
  // But at 3.0 the scene really costs 30 (the model underestimated).
  for (int i = 0; i < 5 + 3; ++i)
    (void)c.ObservePair(30.0);
  CHECK(Near(c.Scale(), 2.75));
  CHECK(c.Stats().Bounces == 1U);
  CHECK(c.UpWait(1U) == 120U);
  // Twice more: capped at MaxBackoff (8x).
  for (int round = 0; round < 4; ++round) {
    for (uint32_t i = 0; i < c.UpWait(1U) + 10U; ++i)
      (void)c.ObservePair(23.0);
    for (int i = 0; i < 5 + 3; ++i)
      (void)c.ObservePair(30.0);
  }
  CHECK(c.UpWait(1U) == 480U);
  // Now 3.0 really fits: up, and after BounceWindow results it holds.
  for (uint32_t i = 0; i < c.UpWait(1U) + 10U; ++i)
    (void)c.ObservePair(23.0);
  CHECK(Near(c.Scale(), 3.0));
  for (int i = 0; i < 200; ++i)
    (void)c.ObservePair(24.0);
  CHECK(Near(c.Scale(), 3.0));
  CHECK(c.UpWait(1U) == 60U);
}

void TestInvalidSamples() {
  auto c = Make();
  CHECK(!c.ObservePair(0.0));
  CHECK(!c.ObservePair(-1.0));
  CHECK(!c.ObservePair(std::nan("")));
  CHECK(!c.ObservePair(INFINITY));
  CHECK(c.Stats().Steps == 0U);
}

// tour19 Water Temple: the timer saw a pair of ~26 ms (under 85%) while the
// governor dropped in-between frames. With the hidden GPU (3 ms) it is over
// (29 > 28.3): down to 2.75 (~26.3 with the hidden part), and it stays.
void TestTour19WaterTempleHiddenGpu() {
  DynamicResolutionConfig defaults;
  CHECK(Near(defaults.HiddenGpuMs, 3.0));
  auto c = Make(2.25F, 3.0);
  Run(c, 26.0, 3);
  CHECK(Near(c.Scale(), 2.75));
  Run(c, 26.0, 2000);
  CHECK(Near(c.Scale(), 2.75));
  CHECK(c.Stats().Downs == 1U);
  CHECK(c.Stats().Ups == 0U);
  // Without the hidden part the same scene never moved (the tour19 bug).
  auto old = Make(2.25F, 0.0);
  Run(old, 26.0, 2000);
  CHECK(Near(old.Scale(), 3.0));
}

// Calibration (tour17/tour19 perf.txt): pairs under ~24 ms kept almost
// every in-between frame at 3x: they stay at the configured scale.
void TestTour19FittingAreasStay() {
  auto c = Make(2.25F, 3.0);
  Run(c, 23.5, 3000);
  CHECK(Near(c.Scale(), 3.0));
  CHECK(c.Stats().Changes == 0U);
}

// The governor shedding in-between frames counts as over budget when the
// GPU pair is a real part of the budget (>= 65%: 21.7 ms).
void TestGovernorSheddingGoesDown() {
  auto c = Make(2.25F, 3.0);
  for (int i = 0; i < 3; ++i)
    (void)c.ObservePair(22.0, true);
  CHECK(Near(c.Scale(), 2.75));
  CHECK(c.Stats().Shedding == 3U);
  // A light GPU pair (CPU-bound shedding) never moves the scale.
  auto light = Make(2.25F, 3.0);
  for (int i = 0; i < 500; ++i)
    (void)light.ObservePair(15.0, true);
  CHECK(Near(light.Scale(), 3.0));
  CHECK(light.Stats().Shedding == 0U);
}

// No up step while the governor sheds; up again once it stops.
void TestNoUpWhileShedding() {
  auto c = Make(2.25F, 3.0);
  Run(c, 40.0, 200);
  CHECK(Near(c.Scale(), 2.25));
  for (int i = 0; i < 1000; ++i)
    (void)c.ObservePair(PairAt(c, 12.0), true);
  CHECK(Near(c.Scale(), 2.25));
  Run(c, 12.0, 400);
  CHECK(Near(c.Scale(), 3.0));
}

// Backend bookkeeping (gl_pica_dynamic_scale.h): the scale moves at a
// frame's colour clear or, without one, at its first draw (tour19: no
// colour clear ever reached the top-screen target, drs_applied=0); never
// twice within one frame.
void TestBackendAppliesAtFirstDraw() {
  using Fast::PicaGlDynamicScale::ScaleAtColourClear;
  using Fast::PicaGlDynamicScale::ScaleAtDraw;
  using Fast::PicaGlDynamicScale::TargetPhase;
  TargetPhase target{3.0F, 0U};
  uint32_t serial = 0U;
  // Frame 1 asks 2.75; the target is never cleared: first draw applies.
  ++serial;
  CHECK(ScaleAtDraw(target, serial, 2.75F));
  CHECK(Near(target.Scale, 2.75));
  // Later draws of the same frame do nothing, even if Requested moved.
  CHECK(!ScaleAtDraw(target, serial, 2.5F));
  CHECK(Near(target.Scale, 2.75));
  // The in-between frame (same serial) keeps it.
  CHECK(!ScaleAtDraw(target, serial, 2.75F));
  // Frame 2 asks the same scale: nothing to do.
  ++serial;
  CHECK(!ScaleAtDraw(target, serial, 2.75F));
  // Frame 3 clears first: the clear applies, its draws do not move again.
  ++serial;
  CHECK(Near(ScaleAtColourClear(target, serial, 2.5F), 2.5));
  CHECK(!ScaleAtDraw(target, serial, 2.5F));
  CHECK(Near(target.Scale, 2.5));
  // Every frame of a long run applies exactly once per change.
  int applied = 0;
  float want = 2.5F;
  for (int frame = 0; frame < 300; ++frame) {
    ++serial;
    if (frame % 50 == 0)
      want = want == 2.5F ? 3.0F : 2.5F;
    for (int draw = 0; draw < 40; ++draw)
      applied += ScaleAtDraw(target, serial, want) ? 1 : 0;
    CHECK(Near(target.Scale, want));
  }
  CHECK(applied == 6);
}

// Native 60 Hz sporadic early_tail_late (e.g. 2-4 missed scanout deadlines per
// 150 frames at ~11.4 ms GPU avg + ~7 ms guest): steps down cleanly and holds
// until late tails stop, while fitting areas with 0 late tails stay at 4.5x.
void TestNative60HzSporadicTailLate() {
  DynamicResolutionConfig cfg;
  cfg.MaxScale = 4.5F;
  cfg.MinScale = 3.0F;
  cfg.HiddenGpuMs = 1.5;
  cfg.GpuBoundFraction = 0.52;
  DynamicResolutionController c;
  c.Configure(cfg, 1000.0 / 60.0);
  // Outside heavy area: 11.5 ms GPU with 0 late tails stays at crisp 4.5x.
  for (int i = 0; i < 300; ++i)
    (void)c.ObservePair(11.5, false, false);
  CHECK(Near(c.Scale(), 4.5));
  CHECK(c.Stats().Changes == 0U);
  // Heavy area: 11.4 ms avg, but frames 30 and 75 miss early_tail_late -> steps down!
  for (int i = 0; i < 90; ++i)
    (void)c.ObservePair(11.4, false, i == 30 || i == 75);
  CHECK(Near(c.Scale(), 4.25));
  // Single sporadic late tail holds up-steps without bouncing back up to 4.5x.
  for (int i = 0; i < 150; ++i)
    (void)c.ObservePair(10.0, false, i == 50);
  CHECK(Near(c.Scale(), 4.25));
  // Leave heavy area (0 late tails, lower GPU cost): smoothly recovers to 4.5x.
  for (int i = 0; i < 300; ++i)
    (void)c.ObservePair(9.0, false, false);
  CHECK(Near(c.Scale(), 4.5));
  // Pure CPU stall (low GPU ms + tailLate) never drops resolution.
  DynamicResolutionController cpuOnly;
  cpuOnly.Configure(cfg, 1000.0 / 60.0);
  for (int i = 0; i < 300; ++i)
    (void)cpuOnly.ObservePair(4.0, false, (i % 10) == 0);
  CHECK(Near(cpuOnly.Scale(), 4.5));
}

// Fast-attack peak protection: emergency 1-step, severe 2-step, faster
// DownSettleSteps, and immediate tail-late drop when GPU-bound.
void TestFastAttackEmergencyAndSevereDrops() {
  DynamicResolutionConfig cfg;
  cfg.MaxScale = 4.5F;
  cfg.MinScale = 2.5F;
  cfg.HiddenGpuMs = 1.5;
  cfg.GpuBoundFraction = 0.52;
  cfg.DownFraction = 0.80;
  cfg.UpFraction = 0.72;
  cfg.DownAfter = 2U;
  cfg.SettleSteps = 5U;
  cfg.DownSettleSteps = 3U;
  cfg.EmergencyDownFraction = 0.94;
  cfg.SevereDownFraction = 1.05;
  cfg.TailLateImmediateAboveDown = true;

  // Emergency spike: 14.5 ms GPU (+ 1.5 = 16.0 >= 0.94 * 16.67) drops 1 step immediately.
  {
    DynamicResolutionController c;
    c.Configure(cfg, 1000.0 / 60.0);
    for (int i = 0; i < 10; ++i)
      (void)c.ObservePair(9.0);
    CHECK(Near(c.Scale(), 4.5));
    CHECK(c.ObservePair(14.5));
    CHECK(Near(c.Scale(), 4.25));
    // Faster DownSettleSteps = 3 ignores 3 stale timestamps, then reacts on the 4th.
    for (int i = 0; i < 3; ++i)
      CHECK(!c.ObservePair(14.5));
    CHECK(c.ObservePair(14.5));
    CHECK(Near(c.Scale(), 4.0));
  }
  // Severe spike: 16.5 ms GPU (+ 1.5 = 18.0 >= 1.05 * 16.67) drops 2 steps immediately.
  {
    DynamicResolutionController c;
    c.Configure(cfg, 1000.0 / 60.0);
    CHECK(c.ObservePair(16.5));
    CHECK(Near(c.Scale(), 4.0));
  }
  // Immediate GPU-bound tail-late above DownFraction drops on the 1st late frame.
  {
    DynamicResolutionController c;
    c.Configure(cfg, 1000.0 / 60.0);
    for (int i = 0; i < 10; ++i)
      (void)c.ObservePair(9.0);
    // 12.2 ms + 1.5 = 13.7 >= 0.80 * 16.67 (13.33), GPU-bound (>= 8.67).
    CHECK(c.ObservePair(12.2, false, true));
    CHECK(Near(c.Scale(), 4.25));
    // Pure CPU stall (4.0 ms + tailLate) never drops.
    DynamicResolutionController cpuOnly;
    cpuOnly.Configure(cfg, 1000.0 / 60.0);
    for (int i = 0; i < 30; ++i)
      CHECK(!cpuOnly.ObservePair(4.0, false, true));
    CHECK(Near(cpuOnly.Scale(), 4.5));
  }
}

void TestSampleSuppressionGuards() {
  using Sm3dlNativeGame::ShouldSuppressDynamicResolutionSample;
  CHECK(ShouldSuppressDynamicResolutionSample(true, true, "TitleStage"));
  CHECK(ShouldSuppressDynamicResolutionSample(true, false, nullptr));
  CHECK(ShouldSuppressDynamicResolutionSample(false, true, nullptr));
  CHECK(ShouldSuppressDynamicResolutionSample(false, true, ""));
  CHECK(!ShouldSuppressDynamicResolutionSample(false, true, "TitleStage"));
  CHECK(!ShouldSuppressDynamicResolutionSample(false, false, nullptr));
  // World Map / MapPause regression guard: SM3DL reports CurrentStageName()==nullptr
  // on the 3D World Map, which must NEVER suppress DRS sampling (otherwise docked
  // 4.5x stalls GPU >18 ms and drops 100% of interpolated frames).
  CHECK(!ShouldSuppressDynamicResolutionSample(false, true, nullptr, true));
  CHECK(!ShouldSuppressDynamicResolutionSample(false, true, "", true));
  // FastLoad boost still suppresses even on active non-stage scenes.
  CHECK(ShouldSuppressDynamicResolutionSample(true, true, nullptr, true));
  // Loading screens (activeNonStageScene=false, stageName=null) remain suppressed.
  CHECK(ShouldSuppressDynamicResolutionSample(false, true, nullptr, false));
  // Pause / auto-save grace suppresses sampling even during active stage or map.
  CHECK(ShouldSuppressDynamicResolutionSample(false, true, "World5Castle", false, true));
  CHECK(ShouldSuppressDynamicResolutionSample(false, true, nullptr, true, true));
  CHECK(ShouldSuppressDynamicResolutionSample(false, false, nullptr, false, true));
  CHECK(!ShouldSuppressDynamicResolutionSample(false, true, "World5Castle", false, false));
  // 2D-only loading cards / non-3D frames / active scene transitions or fades
  // suppress DRS and depth_prepass=auto sampling so scale freezes before heavy 3D reveals.
  CHECK(ShouldSuppressDynamicResolutionSample(false, true, "StageA", false, false, true));
  CHECK(ShouldSuppressDynamicResolutionSample(false, true, nullptr, true, false, true));
  CHECK(ShouldSuppressDynamicResolutionSample(false, false, nullptr, false, false, true));
  CHECK(!ShouldSuppressDynamicResolutionSample(false, true, "StageA", false, false, false));

  // Case-insensitive pause mode marker helper.
  using Sm3dlNativeGame::IsPausedModeMarker;
  CHECK(!IsPausedModeMarker(nullptr));
  CHECK(!IsPausedModeMarker(""));
  CHECK(!IsPausedModeMarker("gameplay"));
  CHECK(IsPausedModeMarker("pause"));
  CHECK(IsPausedModeMarker("MapPauseMenu"));
  CHECK(IsPausedModeMarker("GAME_PAUSED"));

  // Pause-resume DRS freeze: ObservePair(..., freezeUp=true) prevents upward
  // scale climbs during low-draw pause screens so resuming keeps gameplay scale.
  DynamicResolutionConfig cfg{};
  cfg.MaxScale = 4.5F;
  cfg.MinScale = 2.5F;
  cfg.StepScale = 0.25F;
  cfg.DownAfter = 2U;
  cfg.UpAfter = 4U;
  cfg.SettleSteps = 1U;
  DynamicResolutionController drs;
  drs.Configure(cfg, 1000.0 / 60.0);
  // Drop DRS down under heavy gameplay load.
  for (int i = 0; i < 12; ++i) {
    (void)drs.ObservePair(18.0, false, false, false);
  }
  const float gameplayScale = drs.Scale();
  CHECK(gameplayScale < 4.5F);
  // Pause with very light 3 ms frames and freezeUp=true: must NEVER climb up.
  for (int i = 0; i < 60; ++i) {
    CHECK(!drs.ObservePair(3.0, false, false, true));
  }
  CHECK(Near(drs.Scale(), gameplayScale));
  // Once unpaused (freezeUp=false), light frames recover upward normally.
  bool climbed = false;
  for (int i = 0; i < 40; ++i) {
    if (drs.ObservePair(3.0, false, false, false)) {
      climbed = true;
      break;
    }
  }
  CHECK(climbed && drs.Scale() > gameplayScale);
}

// Regression test for 20 Hz map permanent 2.50x DRS lockup:
// On locked 60.0 FPS scenes with healthy ~10.67 ms GPU and 0 missed frames,
// continuous early_tail_late signals must NOT trap DRS at MinScale (2.50x) or
// block climb-back to 4.50x (docked) / 3.00x (handheld). Genuine GPU overload
// (>= 13.0 ms with tailLate, >= 14.2 ms sustained, or emergency/severe spikes)
// must still step down immediately to protect 60.0 FPS.
void TestDeko3dNative60HzHealthyClimbBackAndOverload() {
  const double budget60 = 1000.0 / 60.0;
  auto makeDeko60Config = [](float maxScale, float minScale) {
    DynamicResolutionConfig cfg;
    cfg.MaxScale = maxScale;
    cfg.MinScale = minScale;
    cfg.HiddenGpuMs = 0.5;
    cfg.GpuBoundFraction = 0.65;
    cfg.DownFraction = 0.85;
    cfg.UpFraction = 0.80;
    cfg.DownAfter = 2U;
    cfg.UpAfter = 60U;
    cfg.SettleSteps = 5U;
    cfg.DownSettleSteps = 3U;
    cfg.EmergencyDownFraction = 0.94;
    cfg.SevereDownFraction = 1.05;
    cfg.TailLateImmediateAboveDown = true;
    cfg.TailLateGpuFloorFraction = 0.78;
    return cfg;
  };

  // 1) Docked 4.50x -> forced down to 2.50x by heavy storm -> returns to healthy
  //    10.67 ms 20 Hz overworld map frames (even if tailLate=true every frame):
  //    must climb all the way back to 4.50x instead of locking at 2.50x!
  {
    DynamicResolutionController c;
    c.Configure(makeDeko60Config(4.5F, 2.5F), budget60);
    // Drive down to MinScale (2.50x) under real GPU overload.
    for (int i = 0; i < 60; ++i) {
      (void)c.ObservePair(16.5, false, true);
    }
    CHECK(Near(c.Scale(), 2.5));
    // Now run healthy 60.0 FPS 10.67 ms frames (with persistent tailLate=true
    // simulating pipelined early_tail_late): totalPairMs = 11.17 ms < 0.78 * 16.67 (13.00 ms).
    for (int i = 0; i < 900; ++i) {
      (void)c.ObservePair(10.67, false, true);
    }
    CHECK(Near(c.Scale(), 4.5));
  }

  // 2) Handheld 3.00x -> forced down to 2.00x -> climbs cleanly back to 3.00x
  //    on healthy 10.5 ms frames with persistent tailLate=true.
  {
    DynamicResolutionController c;
    c.Configure(makeDeko60Config(3.0F, 2.0F), budget60);
    for (int i = 0; i < 40; ++i) {
      (void)c.ObservePair(16.5, false, true);
    }
    CHECK(Near(c.Scale(), 2.0));
    for (int i = 0; i < 600; ++i) {
      (void)c.ObservePair(10.5, false, true);
    }
    CHECK(Near(c.Scale(), 3.0));
  }

  // 3) Genuine GPU overload near budget MUST still step down immediately:
  //    a) 12.6 ms GPU (+ 0.5 = 13.1 >= 0.78 * 16.67 = 13.00 ms) with 2 late tails -> steps down.
  {
    DynamicResolutionController c;
    c.Configure(makeDeko60Config(4.5F, 2.5F), budget60);
    for (int i = 0; i < 10; ++i) {
      (void)c.ObservePair(10.5, false, false);
    }
    CHECK(Near(c.Scale(), 4.5));
    CHECK(!c.ObservePair(12.6, false, true)); // 1st late tail arms hold-up
    CHECK(c.ObservePair(12.6, false, true));  // 2nd late tail steps down immediately
    CHECK(Near(c.Scale(), 4.25));
  }
  //    b) 14.0 ms GPU (+ 0.5 = 14.5 >= DownFraction 14.17 ms) with 1 late tail -> drops on 1st frame.
  {
    DynamicResolutionController c;
    c.Configure(makeDeko60Config(4.5F, 2.5F), budget60);
    for (int i = 0; i < 10; ++i) {
      (void)c.ObservePair(10.5, false, false);
    }
    CHECK(c.ObservePair(14.0, false, true));
    CHECK(Near(c.Scale(), 4.25));
  }
  //    c) Severe 17.5 ms GPU spike (no tailLate) -> drops 2 steps immediately.
  {
    DynamicResolutionController c;
    c.Configure(makeDeko60Config(4.5F, 2.5F), budget60);
    CHECK(c.ObservePair(17.5, false, false));
    CHECK(Near(c.Scale(), 4.0));
  }
}

// InitialScale (TitleHooks::InitialDockedDrsScale): starts below MaxScale on
// docked 1080p boot so fillrate-heavy titles avoid initial 4.50x overrun
// bursts, clamps to [MinScale, MaxScale], respects PinMinScale, and climbs
// smoothly back up to MaxScale whenever GPU headroom allows.
void TestInitialScaleBootStartAndClimb() {
  {
    DynamicResolutionConfig cfg;
    cfg.MaxScale = 4.5F;
    cfg.MinScale = 2.5F;
    cfg.InitialScale = 3.75F;
    cfg.HiddenGpuMs = 0.5;
    cfg.UpAfter = 20U;
    DynamicResolutionController c;
    c.Configure(cfg, kPair);
    CHECK(Near(c.Scale(), 3.75));
    CHECK(c.Level() == 3U);
    // Plenty of GPU headroom -> smoothly climbs 3.75 -> 4.0 -> 4.25 -> 4.50.
    for (int i = 0; i < 300; ++i) {
      (void)c.ObservePair(14.0);
    }
    CHECK(Near(c.Scale(), 4.5));
    CHECK(c.Stats().Ups == 3U);
  }
  {
    DynamicResolutionConfig cfg;
    cfg.MaxScale = 4.5F;
    cfg.MinScale = 2.5F;
    cfg.InitialScale = 3.0F;
    DynamicResolutionController c;
    c.Configure(cfg, kPair);
    CHECK(Near(c.Scale(), 3.0));
    CHECK(c.Level() == 6U);
  }
  {
    // Out-of-range InitialScale clamps safely to [MinScale, MaxScale]; 0 keeps MaxScale.
    DynamicResolutionConfig lowCfg;
    lowCfg.MaxScale = 4.5F;
    lowCfg.MinScale = 2.5F;
    lowCfg.InitialScale = 1.5F;
    DynamicResolutionController low;
    low.Configure(lowCfg, kPair);
    CHECK(Near(low.Scale(), 2.5));

    DynamicResolutionConfig zeroCfg;
    zeroCfg.MaxScale = 4.5F;
    zeroCfg.MinScale = 2.5F;
    zeroCfg.InitialScale = 0.0F;
    DynamicResolutionController zero;
    zero.Configure(zeroCfg, kPair);
    CHECK(Near(zero.Scale(), 4.5));

    DynamicResolutionConfig pinnedCfg;
    pinnedCfg.MaxScale = 4.5F;
    pinnedCfg.MinScale = 2.5F;
    pinnedCfg.InitialScale = 3.75F;
    pinnedCfg.PinMinScale = true;
    DynamicResolutionController pinned;
    pinned.Configure(pinnedCfg, kPair);
    CHECK(Near(pinned.Scale(), 2.5));
  }
}

// Clock-before-DRS priority: freezeDown=true (handheld Auto GPU still below
// 460 MHz or within post-step-up grace) blocks all downward steps (including
// emergency/severe/tail-late/shedding) and clears down/tail-late counters,
// while still updating AveragePairMs and allowing upward resolution recovery.
void TestFreezeDownClockBeforeDrsPriority() {
  const double budget60 = 1000.0 / 60.0;
  DynamicResolutionConfig cfg;
  cfg.MaxScale = 3.0F;
  cfg.MinScale = 2.0F;
  cfg.HiddenGpuMs = 0.5;
  cfg.GpuBoundFraction = 0.65;
  cfg.DownFraction = 0.85;
  cfg.UpFraction = 0.80;
  cfg.DownAfter = 2U;
  cfg.UpAfter = 10U;
  cfg.SettleSteps = 2U;
  cfg.DownSettleSteps = 2U;
  cfg.EmergencyDownFraction = 0.94;
  cfg.SevereDownFraction = 1.05;
  cfg.TailLateImmediateAboveDown = true;
  cfg.TailLateGpuFloorFraction = 0.78;

  // 1) Heavy load at 307/384 MHz (freezeDown=true) NEVER drops DRS, even on
  //    severe spikes, shedding, or repeated late tails, yet still tracks EMA.
  {
    DynamicResolutionController c;
    c.Configure(cfg, budget60);
    for (int i = 0; i < 15; ++i) {
      CHECK(!c.ObservePair(18.0, true, true, false, true));
    }
    CHECK(Near(c.Scale(), 3.0));
    CHECK(c.Stats().Downs == 0U);
    CHECK(c.Stats().Changes == 0U);
    CHECK(c.AveragePairMs() > 16.0);

    // Once GPU hits 460 MHz and grace finishes (freezeDown=false), settle to
    // comfortable 10.5 ms -> stays crisp at 3.00x; a single 12.6 ms tail-late
    // does NOT drop immediately because freezeDown cleared mTailLateWindowCount.
    for (int i = 0; i < 20; ++i) {
      CHECK(!c.ObservePair(10.5, false, false, false, false));
    }
    CHECK(!c.ObservePair(12.6, false, true, false, false));
    CHECK(Near(c.Scale(), 3.0));
    // Genuine second late tail at 460 MHz steps down cleanly.
    CHECK(c.ObservePair(12.6, false, true, false, false));
    CHECK(Near(c.Scale(), 2.75));
  }

  // 2) Already dropped (e.g. 2.50x): freezeDown=true STILL allows upward
  //    recovery cleanly when GPU load is light, while freezeUp+freezeDown
  //    holds steady in both directions.
  {
    DynamicResolutionController c;
    c.Configure(cfg, budget60);
    CHECK(c.ObservePair(17.5, false, false, false, false)); // severe -> 2.50x
    CHECK(Near(c.Scale(), 2.5));
    // Both frozen: never climbs or drops, still updates AveragePairMs.
    for (int i = 0; i < 40; ++i) {
      CHECK(!c.ObservePair(8.0, false, false, true, true));
    }
    CHECK(Near(c.Scale(), 2.5));
    CHECK(c.AveragePairMs() > 0.0 && c.AveragePairMs() < 10.0);
    // Only freezeDown=true: light frames climb cleanly all the way back to 3.00x.
    for (int i = 0; i < 100; ++i) {
      (void)c.ObservePair(8.0, false, false, false, true);
    }
    CHECK(Near(c.Scale(), 3.0));
    CHECK(c.Stats().Ups == 2U);
  }
}

// Deko3D native 60 Hz backend profile (backed by real hardware measurements:
// FixedFraction=0.50, 13.84 ms holds 3.00x, 12.69 ms at 2.75x recovers to 3.00x
// with 0 bounce, 15.5 ms overload drops cleanly, single 15.2 ms late tail holds).
void TestDeko3dNative60HzBackendProfile() {
  using Sm3dlNativeGame::ApplyDynamicResolutionBackendProfile;
  const double budget60 = 1000.0 / 60.0;

  DynamicResolutionConfig cfg;
  cfg.MaxScale = 3.0F;
  cfg.MinScale = 2.0F;
  ApplyDynamicResolutionBackendProfile(cfg, /*visualInterpolationEnabled=*/false,
                                       /*deko3dTiming=*/true);
  CHECK(Near(cfg.HiddenGpuMs, 0.5));
  CHECK(Near(cfg.FixedFraction, 0.50));
  CHECK(Near(cfg.GpuBoundFraction, 0.65));
  CHECK(Near(cfg.DownFraction, 0.93));
  CHECK(Near(cfg.UpFraction, 0.88));
  CHECK(cfg.DownAfter == 4U);
  CHECK(cfg.UpAfter == 35U);
  CHECK(cfg.DownSettleSteps == 3U);
  CHECK(Near(cfg.EmergencyDownFraction, 1.02));
  CHECK(Near(cfg.SevereDownFraction, 1.15));
  CHECK(cfg.EmergencyAfter == 2U);
  CHECK(Near(cfg.OutlierPairBudgetMultiple, 2.5));
  CHECK(!cfg.TailLateImmediateAboveDown);
  CHECK(Near(cfg.TailLateGpuFloorFraction, 0.92));
  CHECK(cfg.TailLateDownCount == 3U);
  CHECK(cfg.TailLateHoldUpSteps == 45U);

  // Verify non-Deko3D GL profiles preserve legacy thresholds verbatim.
  {
    DynamicResolutionConfig gl60;
    ApplyDynamicResolutionBackendProfile(gl60, false, false);
    CHECK(Near(gl60.HiddenGpuMs, 1.5));
    CHECK(Near(gl60.FixedFraction, 0.35));
    CHECK(Near(gl60.GpuBoundFraction, 0.52));
    CHECK(Near(gl60.DownFraction, 0.80));
    CHECK(Near(gl60.UpFraction, 0.72));
    CHECK(gl60.DownAfter == 2U);
    CHECK(gl60.UpAfter == 60U);
    CHECK(gl60.DownSettleSteps == 3U);
    CHECK(Near(gl60.EmergencyDownFraction, 0.94));
    CHECK(Near(gl60.SevereDownFraction, 1.05));
    CHECK(gl60.EmergencyAfter == 1U);
    CHECK(Near(gl60.OutlierPairBudgetMultiple, 0.0));
    CHECK(gl60.TailLateImmediateAboveDown);
    CHECK(Near(gl60.TailLateGpuFloorFraction, 0.0));
    CHECK(gl60.TailLateDownCount == 2U);
    CHECK(gl60.TailLateHoldUpSteps == 180U);

    DynamicResolutionConfig glInterp;
    ApplyDynamicResolutionBackendProfile(glInterp, true, false);
    CHECK(Near(glInterp.HiddenGpuMs, 3.0));
    CHECK(Near(glInterp.FixedFraction, 0.35));
    CHECK(Near(glInterp.GpuBoundFraction, 0.65));
    CHECK(Near(glInterp.DownFraction, 0.82));
    CHECK(Near(glInterp.UpFraction, 0.74));
    CHECK(glInterp.DownAfter == 2U);
    CHECK(glInterp.UpAfter == 60U);
    CHECK(glInterp.DownSettleSteps == 3U);
    CHECK(Near(glInterp.EmergencyDownFraction, 0.96));
    CHECK(Near(glInterp.SevereDownFraction, 1.08));
    CHECK(glInterp.EmergencyAfter == 1U);
    CHECK(Near(glInterp.OutlierPairBudgetMultiple, 0.0));
    CHECK(!glInterp.TailLateImmediateAboveDown);
    CHECK(Near(glInterp.TailLateGpuFloorFraction, 0.0));
    CHECK(glInterp.TailLateDownCount == 2U);
    CHECK(glInterp.TailLateHoldUpSteps == 180U);
  }

  // 1) Heavy native 60 Hz overworld scene at 13.84 ms holds 3.00x with 0 drops.
  {
    DynamicResolutionController c;
    c.Configure(cfg, budget60);
    for (int i = 0; i < 300; ++i) {
      CHECK(!c.ObservePair(13.84, false, (i % 15) == 0));
    }
    CHECK(Near(c.Scale(), 3.0));
    CHECK(c.Stats().Changes == 0U);
  }

  // 2) Sustained 15.5 ms overload drops cleanly after DownAfter (4) frames,
  //    then 12.69 ms at 2.75x recovers cleanly back to 3.00x with 0 bounce.
  {
    DynamicResolutionController c;
    c.Configure(cfg, budget60);
    CHECK(!c.ObservePair(15.5));
    CHECK(!c.ObservePair(15.5));
    CHECK(!c.ObservePair(15.5));
    CHECK(c.ObservePair(15.5));
    CHECK(Near(c.Scale(), 2.75));
    CHECK(c.Stats().Downs == 1U);

    // 3 DownSettleSteps + 35 UpAfter frames at 12.69 ms -> climbs to 3.00x.
    for (int i = 0; i < 37; ++i) {
      CHECK(!c.ObservePair(12.69));
    }
    CHECK(c.ObservePair(12.69));
    CHECK(Near(c.Scale(), 3.0));
    CHECK(c.Stats().Ups == 1U);

    // At 3.00x, steady 13.84 ms holds cleanly with 0 bounce!
    for (int i = 0; i < 240; ++i) {
      CHECK(!c.ObservePair(13.84));
    }
    CHECK(Near(c.Scale(), 3.0));
    CHECK(c.Stats().Bounces == 0U);
    CHECK(c.Stats().Downs == 1U);
  }

  // 3) Single 15.2 ms late tail does NOT immediately drop; 3 late tails within
  //    TailLateWindowSteps drop cleanly.
  {
    DynamicResolutionController c;
    c.Configure(cfg, budget60);
    for (int i = 0; i < 10; ++i) {
      (void)c.ObservePair(12.0);
    }
    CHECK(!c.ObservePair(15.2, false, true));
    CHECK(Near(c.Scale(), 3.0));
    for (int i = 0; i < 5; ++i) {
      (void)c.ObservePair(12.0);
    }
    CHECK(!c.ObservePair(15.2, false, true));
    CHECK(Near(c.Scale(), 3.0));
    for (int i = 0; i < 5; ++i) {
      (void)c.ObservePair(12.0);
    }
    CHECK(c.ObservePair(15.2, false, true));
    CHECK(Near(c.Scale(), 2.75));
  }

  // 4) EmergencyAfter == 2: single emergency/severe spike holds 3.00x;
  //    two consecutive emergency/severe frames step down 1 or 2 levels.
  {
    DynamicResolutionController singleSpike;
    singleSpike.Configure(cfg, budget60);
    for (int i = 0; i < 10; ++i) {
      (void)singleSpike.ObservePair(13.5);
    }
    CHECK(!singleSpike.ObservePair(18.8)); // 1-frame explosion/cut holds 3.00x
    CHECK(Near(singleSpike.Scale(), 3.0));
    for (int i = 0; i < 20; ++i) {
      CHECK(!singleSpike.ObservePair(13.5));
    }
    CHECK(Near(singleSpike.Scale(), 3.0));
    CHECK(singleSpike.Stats().Changes == 0U);

    DynamicResolutionController em;
    em.Configure(cfg, budget60);
    CHECK(!em.ObservePair(16.6));
    CHECK(Near(em.Scale(), 3.0));
    CHECK(em.ObservePair(16.6));
    CHECK(Near(em.Scale(), 2.75));

    DynamicResolutionController sev;
    sev.Configure(cfg, budget60);
    CHECK(!sev.ObservePair(18.8));
    CHECK(Near(sev.Scale(), 3.0));
    CHECK(sev.ObservePair(18.8));
    CHECK(Near(sev.Scale(), 2.5));

    // Normal heavy 20.0 ms frames (~1.23x budget <= 2.5x outlier limit) still
    // trigger SevereDown on the 2nd consecutive frame.
    DynamicResolutionController heavy;
    heavy.Configure(cfg, budget60);
    CHECK(!heavy.ObservePair(20.0));
    CHECK(heavy.ObservePair(20.0));
    CHECK(Near(heavy.Scale(), 2.5));
  }

  // 5) OutlierPairBudgetMultiple (2.5x): single 250-360 ms OS/capture/screenshot
  //    stall is ignored without poisoning EMA, tail-late hold-up, or dropping.
  {
    DynamicResolutionController c;
    c.Configure(cfg, budget60);
    for (int i = 0; i < 20; ++i) {
      CHECK(!c.ObservePair(13.0));
    }
    const double avgBefore = c.AveragePairMs();
    CHECK(!c.ObservePair(250.0, false, true));
    CHECK(!c.ObservePair(360.0, false, true));
    CHECK(Near(c.Scale(), 3.0));
    CHECK(Near(c.AveragePairMs(), avgBefore));
    CHECK(c.Stats().Changes == 0U);
    CHECK(c.Stats().Downs == 0U);

    // At 2.75x recovering to 3.00x, an outlier with tailLate=true must not
    // poison EMA or arm TailLateHoldUpSteps.
    DynamicResolutionController rec;
    rec.Configure(cfg, budget60);
    CHECK(!rec.ObservePair(16.6));
    CHECK(rec.ObservePair(16.6));
    CHECK(Near(rec.Scale(), 2.75));
    // 3 DownSettleSteps + 18 ampleRoom steps at 11.2 ms (predicted 12.81 ms
    // <= (0.88 - 0.10) * 16.67 = 13.00 ms) climbs back to 3.00x even with a
    // mid-recovery 250 ms outlier stall!
    for (int i = 0; i < 10; ++i) {
      CHECK(!rec.ObservePair(11.2));
    }
    const double recAvgBefore = rec.AveragePairMs();
    CHECK(!rec.ObservePair(250.0, false, true));
    CHECK(Near(rec.AveragePairMs(), recAvgBefore));
    for (int i = 0; i < 10; ++i) {
      CHECK(!rec.ObservePair(11.2));
    }
    CHECK(rec.ObservePair(11.2));
    CHECK(Near(rec.Scale(), 3.0));
    CHECK(rec.Stats().Ups == 1U);
  }
}

// Deko3D interpolated 30->60 Hz backend profile: 13.8 ms holds 3.00x, 15.5 ms
// drops after 3 steps, 12.5 ms at 2.75x recovers cleanly back to 3.00x.
void TestDeko3dInterpolatedBackendProfile() {
  using Sm3dlNativeGame::ApplyDynamicResolutionBackendProfile;
  DynamicResolutionConfig cfg;
  cfg.MaxScale = 3.0F;
  cfg.MinScale = 2.0F;
  ApplyDynamicResolutionBackendProfile(cfg, /*visualInterpolationEnabled=*/true,
                                       /*deko3dTiming=*/true);
  CHECK(Near(cfg.HiddenGpuMs, 0.5));
  CHECK(Near(cfg.FixedFraction, 0.50));
  CHECK(Near(cfg.GpuBoundFraction, 0.65));
  CHECK(Near(cfg.DownFraction, 0.91));
  CHECK(Near(cfg.UpFraction, 0.86));
  CHECK(cfg.DownAfter == 3U);
  CHECK(cfg.UpAfter == 25U);
  CHECK(cfg.DownSettleSteps == 3U);
  CHECK(Near(cfg.EmergencyDownFraction, 1.00));
  CHECK(Near(cfg.SevereDownFraction, 1.12));
  CHECK(cfg.EmergencyAfter == 2U);
  CHECK(Near(cfg.OutlierPairBudgetMultiple, 2.5));
  CHECK(!cfg.TailLateImmediateAboveDown);
  CHECK(Near(cfg.TailLateGpuFloorFraction, 0.90));
  CHECK(cfg.TailLateDownCount == 3U);
  CHECK(cfg.TailLateHoldUpSteps == 25U);

  // 1) 13.8 ms/frame (pair 27.6 ms) holds 3.00x cleanly.
  {
    DynamicResolutionController c;
    c.Configure(cfg, kPair);
    for (int i = 0; i < 300; ++i) {
      CHECK(!c.ObservePair(2.0 * 13.8));
    }
    CHECK(Near(c.Scale(), 3.0));
    CHECK(c.Stats().Changes == 0U);
  }

  // 2) 15.5 ms/frame (pair 31.0 ms) drops after 3 steps, then 12.5 ms/frame
  //    at 2.75x recovers cleanly back to 3.00x with 0 bounce.
  {
    DynamicResolutionController c;
    c.Configure(cfg, kPair);
    CHECK(!c.ObservePair(2.0 * 15.5));
    CHECK(!c.ObservePair(2.0 * 15.5));
    CHECK(c.ObservePair(2.0 * 15.5));
    CHECK(Near(c.Scale(), 2.75));
    // 3 DownSettleSteps + 25 UpAfter steps at 12.5 ms/frame -> 3.00x.
    for (int i = 0; i < 27; ++i) {
      CHECK(!c.ObservePair(2.0 * 12.5));
    }
    CHECK(c.ObservePair(2.0 * 12.5));
    CHECK(Near(c.Scale(), 3.0));
    for (int i = 0; i < 200; ++i) {
      CHECK(!c.ObservePair(2.0 * 13.8));
    }
    CHECK(Near(c.Scale(), 3.0));
    CHECK(c.Stats().Bounces == 0U);
  }

  // 3) Single emergency/severe spike holds 3.00x, 2 consecutive drop, and a
  //    single 250 ms OS/screenshot stall is rejected cleanly.
  {
    DynamicResolutionController c;
    c.Configure(cfg, kPair);
    for (int i = 0; i < 10; ++i) {
      CHECK(!c.ObservePair(2.0 * 13.0));
    }
    const double avgBefore = c.AveragePairMs();
    CHECK(!c.ObservePair(250.0, false, true));
    CHECK(Near(c.AveragePairMs(), avgBefore));
    CHECK(!c.ObservePair(2.0 * 19.0));
    CHECK(Near(c.Scale(), 3.0));
    CHECK(c.ObservePair(2.0 * 19.0));
    CHECK(Near(c.Scale(), 2.5));
  }
}

// Upload-burst detection and warmup suppression: catches in-place HD pack /
// upscaling bursts even when texturesNew == 0 (>= 1.5 ms tex create delta),
// ignores cheap < 1.5 ms dynamic subtile blits, and suppresses cold frames.
void TestUploadBurstAndWarmupSuppression() {
  using Sm3dlNativeGame::AdvanceDynamicResolutionBurstSuppression;
  using Sm3dlNativeGame::ApplyDynamicResolutionBackendProfile;
  using Sm3dlNativeGame::IsDynamicResolutionUploadBurst;
  using Sm3dlNativeGame::kDrsMaxConsecutiveShaderCompileSuppressFrames;
  using Sm3dlNativeGame::kDrsMaxConsecutiveUploadSuppressFrames;
  using Sm3dlNativeGame::kDrsShaderCompileGraceFrames;
  using Sm3dlNativeGame::kDrsUploadGraceFrames;
  using Sm3dlNativeGame::kDrsUploadProgLoadMinNs;
  using Sm3dlNativeGame::kDrsUploadTexCreateMinNs;
  using Sm3dlNativeGame::kDrsWarmupGraceFrames;
  using Sm3dlNativeGame::ShouldSuppressDynamicResolutionSample;

  static_assert(kDrsUploadTexCreateMinNs == 1'500'000ULL);
  static_assert(kDrsUploadProgLoadMinNs == 500'000ULL);
  static_assert(kDrsWarmupGraceFrames == 16U);
  static_assert(kDrsUploadGraceFrames == 2U);
  static_assert(kDrsMaxConsecutiveUploadSuppressFrames == 30U);
  static_assert(kDrsShaderCompileGraceFrames == 4U);
  static_assert(kDrsMaxConsecutiveShaderCompileSuppressFrames == 240U);

  // Calm frame and < 1.5 ms dynamic subtile blits (tex_new == 0) are NOT bursts.
  CHECK(!IsDynamicResolutionUploadBurst(0U, 0U, 0U, 0U, false));
  CHECK(!IsDynamicResolutionUploadBurst(0U, 0U, 280'000ULL, 0U, false));
  CHECK(!IsDynamicResolutionUploadBurst(0U, 0U, 1'499'999ULL, 499'999ULL, false));

  // In-place HD replacement / upscaling burst with tex_new == 0 and >= 1.5 ms.
  CHECK(IsDynamicResolutionUploadBurst(0U, 0U, 1'500'000ULL, 0U, false));
  CHECK(IsDynamicResolutionUploadBurst(0U, 0U, 4'200'000ULL, 0U, false));
  // New texture or program allocation, >= 0.5 ms program load, or active shader compile.
  CHECK(IsDynamicResolutionUploadBurst(1U, 0U, 0U, 0U, false));
  CHECK(IsDynamicResolutionUploadBurst(0U, 1U, 0U, 0U, false));
  CHECK(IsDynamicResolutionUploadBurst(0U, 0U, 0U, 500'000ULL, false));
  CHECK(IsDynamicResolutionUploadBurst(0U, 0U, 0U, 0U, true));

  // Separate upload-burst (30-frame cap, 2 grace) vs shader-compile (240-frame
  // cap, 4 grace) suppression state machines.
  {
    uint32_t uploadGrace = 0U;
    uint32_t uploadConsec = 0U;
    uint32_t compileGrace = 0U;
    uint32_t compileConsec = 0U;
    // Continuous texture uploads stay capped at 30 frames while a 90-frame
    // on-console shader compile stays suppressed throughout + 4 grace frames.
    for (uint32_t frame = 0U; frame < 100U; ++frame) {
      const bool uploadActive = frame < 40U;
      const bool compileActive = frame < 90U;
      const bool uploadSuppress = AdvanceDynamicResolutionBurstSuppression(
          uploadActive, kDrsUploadGraceFrames,
          kDrsMaxConsecutiveUploadSuppressFrames, uploadGrace, uploadConsec);
      const bool compileSuppress = AdvanceDynamicResolutionBurstSuppression(
          compileActive, kDrsShaderCompileGraceFrames,
          kDrsMaxConsecutiveShaderCompileSuppressFrames, compileGrace,
          compileConsec);
      CHECK(uploadSuppress == (frame < 30U));
      CHECK(compileSuppress == (frame < 94U));
    }
    CHECK(uploadConsec == 0U);
    CHECK(compileConsec == 0U);

    // Pathological stuck shader-compile flag caps safely at 240 frames.
    for (uint32_t frame = 0U; frame < 250U; ++frame) {
      const bool compileSuppress = AdvanceDynamicResolutionBurstSuppression(
          true, kDrsShaderCompileGraceFrames,
          kDrsMaxConsecutiveShaderCompileSuppressFrames, compileGrace,
          compileConsec);
      CHECK(compileSuppress == (frame < 240U));
    }
  }

  // 7th parameter of ShouldSuppressDynamicResolutionSample (backward-compatible default).
  CHECK(!ShouldSuppressDynamicResolutionSample(false, true, "StageA", false, false, false));
  CHECK(!ShouldSuppressDynamicResolutionSample(false, true, "StageA", false, false, false, false));
  CHECK(ShouldSuppressDynamicResolutionSample(false, true, "StageA", false, false, false, true));
  CHECK(ShouldSuppressDynamicResolutionSample(false, true, nullptr, true, false, false, true));
  CHECK(ShouldSuppressDynamicResolutionSample(false, false, nullptr, false, false, false, true));

  // Cold-start simulation: frames 1..8 have 17.3..30.6 ms HD-pack upload spikes
  // inside the 16-frame warmup window, followed by steady 13.84 ms -> holds 3.00x.
  DynamicResolutionConfig cfg;
  cfg.MaxScale = 3.0F;
  cfg.MinScale = 2.0F;
  ApplyDynamicResolutionBackendProfile(cfg, false, true);
  DynamicResolutionController c;
  c.Configure(cfg, 1000.0 / 60.0);
  const double coldSpikes[8] = {30.6, 26.4, 24.1, 21.8, 19.5, 18.7, 17.9, 17.3};
  uint32_t warmup = kDrsWarmupGraceFrames;
  for (int frame = 0; frame < 120; ++frame) {
    const bool burst = (frame < 8)
                           ? IsDynamicResolutionUploadBurst(0U, 0U, 2'500'000ULL, 0U, false)
                           : false;
    const bool warmupActive = warmup > 0U;
    if (warmup > 0U)
      --warmup;
    const bool suppress = ShouldSuppressDynamicResolutionSample(
        false, true, "Overworld_A01", false, false, false, warmupActive || burst);
    const double gpuMs = (frame < 8) ? coldSpikes[frame] : 13.84;
    if (!suppress) {
      (void)c.ObservePair(gpuMs);
    }
  }
  CHECK(Near(c.Scale(), 3.0));
  CHECK(c.Stats().Changes == 0U);
  CHECK(c.Stats().Steps == 120U - kDrsWarmupGraceFrames);
}

} // namespace

// The stall-outlier discard is capped at kDrsMaxConsecutiveOutlierDiscards
// step frames in a row: a 1-3 frame stall (capture, screenshot, OS hitch) is
// ignored whole, a longer run above the limit is a sustained GPU overload and
// is observed like any other sample.
void TestSustainedOutlierCap() {
  using Sm3dlNativeGame::ApplyDynamicResolutionBackendProfile;
  using Sm3dlNativeGame::kDrsMaxConsecutiveOutlierDiscards;
  const double budget60 = 1000.0 / 60.0;
  DynamicResolutionConfig cfg;
  cfg.MaxScale = 3.0F;
  cfg.MinScale = 2.0F;
  ApplyDynamicResolutionBackendProfile(cfg, /*visualInterpolationEnabled=*/false,
                                       /*deko3dTiming=*/true);
  CHECK(kDrsMaxConsecutiveOutlierDiscards == 3U);
  CHECK(Near(cfg.OutlierPairBudgetMultiple, 2.5));
  CHECK(cfg.EmergencyAfter == 2U);
  const double kStallMs = 250.0;
  const auto warm = [&](DynamicResolutionController &c) {
    c.Configure(cfg, budget60);
    for (int i = 0; i < 20; ++i) {
      CHECK(!c.ObservePair(13.0));
    }
    CHECK(c.OutlierStreak() == 0U);
    CHECK(c.Stats().Outliers == 0U);
  };

  // 1) Exactly 3 consecutive stall frames are discarded whole: no EMA
  //    poisoning, no tail-late bookkeeping, no scale change.
  {
    DynamicResolutionController c;
    warm(c);
    const double avgBefore = c.AveragePairMs();
    const uint64_t stepsBefore = c.Stats().Steps;
    for (uint32_t i = 0U; i < 3U; ++i) {
      CHECK(!c.ObservePair(kStallMs, false, /*tailLate=*/true));
      CHECK(c.OutlierStreak() == i + 1U);
      CHECK(c.Stats().Outliers == i + 1U);
    }
    CHECK(Near(c.AveragePairMs(), avgBefore));
    CHECK(c.Stats().Steps == stepsBefore + 3U);
    CHECK(Near(c.Scale(), 3.0));
    CHECK(c.Stats().Changes == 0U);

    // 2) The 4th consecutive frame above the limit is observed (first
    //    severe frame of EmergencyAfter=2), the 5th drops the scale.
    CHECK(!c.ObservePair(kStallMs));
    CHECK(c.OutlierStreak() == 3U);
    CHECK(c.Stats().Outliers == 3U);
    CHECK(c.AveragePairMs() > avgBefore + 1.0);
    CHECK(Near(c.Scale(), 3.0));
    CHECK(c.ObservePair(kStallMs));
    CHECK(c.Scale() < 3.0F);
    CHECK(c.Stats().Downs == 1U);
    CHECK(c.Stats().Outliers == 3U);

    // A sustained overload keeps being observed down to the minimum scale;
    // nothing else in the run is discarded.
    for (int i = 0; i < 200; ++i) {
      (void)c.ObservePair(kStallMs);
    }
    CHECK(Near(c.Scale(), 2.0));
    CHECK(c.Stats().Outliers == 3U);
    CHECK(c.OutlierStreak() == 3U);

    // One normal sample ends the run: the next stall gets the full
    // 3-frame allowance again.
    (void)c.ObservePair(9.0);
    CHECK(c.OutlierStreak() == 0U);
    const uint64_t changesBefore = c.Stats().Changes;
    for (uint32_t i = 0U; i < 3U; ++i) {
      CHECK(!c.ObservePair(kStallMs));
    }
    CHECK(c.Stats().Outliers == 6U);
    CHECK(c.Stats().Changes == changesBefore);
  }

  // 3) Stalls separated by a single normal sample never accumulate: 3 + 3
  //    frames above the limit around one 13.0 ms frame are all discarded.
  {
    DynamicResolutionController c;
    warm(c);
    const double avgBefore = c.AveragePairMs();
    for (int i = 0; i < 3; ++i) {
      CHECK(!c.ObservePair(kStallMs));
    }
    CHECK(!c.ObservePair(13.0));
    CHECK(c.OutlierStreak() == 0U);
    for (int i = 0; i < 3; ++i) {
      CHECK(!c.ObservePair(360.0, false, true));
    }
    CHECK(c.OutlierStreak() == 3U);
    CHECK(c.Stats().Outliers == 6U);
    CHECK(Near(c.AveragePairMs(), avgBefore));
    CHECK(Near(c.Scale(), 3.0));
    CHECK(c.Stats().Changes == 0U);
  }

  // 4) A periodic 2-frame hitch (e.g. a capture every few frames) is
  //    ignored forever: the cap only counts consecutive frames.
  {
    DynamicResolutionController c;
    warm(c);
    for (int i = 0; i < 50; ++i) {
      CHECK(!c.ObservePair(kStallMs));
      CHECK(!c.ObservePair(kStallMs));
      CHECK(c.OutlierStreak() == 2U);
      CHECK(!c.ObservePair(13.0));
      CHECK(c.OutlierStreak() == 0U);
    }
    CHECK(c.Stats().Outliers == 100U);
    CHECK(Near(c.Scale(), 3.0));
    CHECK(c.Stats().Changes == 0U);
  }

  // 5) ResetOutlierStreak() (a suppressed step sample: stage load,
  //    transition, pause, warmup) ends the run like a normal sample.
  {
    DynamicResolutionController c;
    warm(c);
    for (int i = 0; i < 3; ++i) {
      CHECK(!c.ObservePair(kStallMs));
    }
    CHECK(c.OutlierStreak() == 3U);
    c.ResetOutlierStreak();
    CHECK(c.OutlierStreak() == 0U);
    for (int i = 0; i < 3; ++i) {
      CHECK(!c.ObservePair(kStallMs));
    }
    CHECK(c.Stats().Outliers == 6U);
    CHECK(Near(c.Scale(), 3.0));
    CHECK(c.Stats().Changes == 0U);
  }

  // 6) Invalid samples (0, NaN, infinity) neither count toward the cap nor
  //    end the run.
  {
    DynamicResolutionController c;
    warm(c);
    CHECK(!c.ObservePair(kStallMs));
    CHECK(!c.ObservePair(kStallMs));
    CHECK(!c.ObservePair(0.0));
    CHECK(!c.ObservePair(std::nan("")));
    CHECK(!c.ObservePair(HUGE_VAL));
    CHECK(c.OutlierStreak() == 2U);
    CHECK(c.Stats().Outliers == 2U);
    const double avgBefore = c.AveragePairMs();
    CHECK(!c.ObservePair(kStallMs));
    CHECK(c.OutlierStreak() == 3U);
    CHECK(Near(c.AveragePairMs(), avgBefore));
    // The 4th frame above the limit is observed.
    CHECK(!c.ObservePair(kStallMs));
    CHECK(c.Stats().Outliers == 3U);
    CHECK(c.AveragePairMs() > avgBefore + 1.0);
  }

  // 7) The limit itself is exclusive, and HiddenGpuMs counts toward it: a
  //    sample just under the limit is a normal one and ends the run.
  {
    DynamicResolutionController c;
    warm(c);
    const double limitMs = cfg.OutlierPairBudgetMultiple * budget60;
    const double hiddenMs = cfg.HiddenGpuMs > 0.0 ? cfg.HiddenGpuMs : 0.0;
    CHECK(!c.ObservePair(limitMs - hiddenMs + 0.01));
    CHECK(c.OutlierStreak() == 1U);
    CHECK(c.Stats().Outliers == 1U);
    (void)c.ObservePair(limitMs - hiddenMs - 0.01);
    CHECK(c.OutlierStreak() == 0U);
    CHECK(c.Stats().Outliers == 1U);
  }

  // 8) Configure() starts a new run.
  {
    DynamicResolutionController c;
    warm(c);
    for (int i = 0; i < 3; ++i) {
      CHECK(!c.ObservePair(kStallMs));
    }
    CHECK(c.OutlierStreak() == 3U);
    c.Configure(cfg, budget60);
    CHECK(c.OutlierStreak() == 0U);
  }

  // 9) Profiles without an outlier limit (legacy GL) never discard and
  //    never count: the first 250 ms sample is observed.
  {
    DynamicResolutionConfig gl;
    gl.MaxScale = 3.0F;
    gl.MinScale = 2.0F;
    ApplyDynamicResolutionBackendProfile(gl, false, false);
    CHECK(Near(gl.OutlierPairBudgetMultiple, 0.0));
    DynamicResolutionController c;
    c.Configure(gl, budget60);
    for (int i = 0; i < 20; ++i) {
      (void)c.ObservePair(9.0);
    }
    const float scaleBefore = c.Scale();
    const bool changed = c.ObservePair(kStallMs);
    CHECK(changed);
    CHECK(c.Scale() < scaleBefore);
    CHECK(c.OutlierStreak() == 0U);
    CHECK(c.Stats().Outliers == 0U);
  }

  // 10) Same cap on the Deko3D interpolated 30->60 Hz profile (pair budget).
  {
    DynamicResolutionConfig interp;
    interp.MaxScale = 3.0F;
    interp.MinScale = 2.0F;
    ApplyDynamicResolutionBackendProfile(interp, true, true);
    CHECK(Near(interp.OutlierPairBudgetMultiple, 2.5));
    DynamicResolutionController c;
    c.Configure(interp, kPair);
    for (int i = 0; i < 20; ++i) {
      CHECK(!c.ObservePair(2.0 * 13.0));
    }
    const double avgBefore = c.AveragePairMs();
    for (int i = 0; i < 3; ++i) {
      CHECK(!c.ObservePair(400.0, false, true));
    }
    CHECK(Near(c.AveragePairMs(), avgBefore));
    CHECK(c.Stats().Outliers == 3U);
    CHECK(c.Stats().Changes == 0U);
    (void)c.ObservePair(400.0);
    CHECK(c.Stats().Outliers == 3U);
    CHECK(c.AveragePairMs() > avgBefore + 1.0);
    for (int i = 0; i < 200; ++i) {
      (void)c.ObservePair(400.0);
    }
    CHECK(Near(c.Scale(), 2.0));
    CHECK(c.Stats().Outliers == 3U);
  }
}

void TestSustainedRawTailMissedSwapFallback() {
  using Sm3dlNativeGame::kDrsSustainedRawTailMissDownCount;
  using Sm3dlNativeGame::kDrsSustainedRawTailMissWindowSteps;
  DynamicResolutionConfig cfg;
  cfg.MaxScale = 3.0F;
  cfg.MinScale = 2.0F;
  ApplyDynamicResolutionBackendProfile(cfg, /*interpolated=*/false, /*deko3d=*/true);
  constexpr double kBudget60 = 1000.0 / 60.0;
  const auto warm = [&](DynamicResolutionController& c) {
    c.Configure(cfg, kBudget60);
    for (uint32_t i = 0U; i < cfg.SettleSteps + 4U; ++i) {
      CHECK(!c.ObservePair(10.0));
    }
  };

  // 1) Below kDrsSustainedRawTailMissGpuFloorFraction (0.78 -> 13.0 ms):
  //    even 15 raw tail misses do NOT drop DRS.
  {
    DynamicResolutionController c;
    warm(c);
    for (uint32_t i = 0U; i < 15U; ++i) {
      CHECK(!c.ObservePair(12.0, false, false, false, false, /*rawTailMissedSwap=*/true));
    }
    CHECK(Near(c.Scale(), 3.0));
    CHECK(c.Stats().Downs == 0U);
  }

  // 2) At >= 0.78 budget (13.5 ms = 0.81, well below DownFraction 0.88):
  //    11 misses hold 3.00x; 12th miss within 30 steps cleanly drops 1 step to 2.75x.
  {
    DynamicResolutionController c;
    warm(c);
    for (uint32_t i = 0U; i < kDrsSustainedRawTailMissDownCount - 1U; ++i) {
      CHECK(!c.ObservePair(13.5, false, false, false, false, /*rawTailMissedSwap=*/true));
    }
    CHECK(Near(c.Scale(), 3.0));
    CHECK(c.Stats().Downs == 0U);
    CHECK(c.ObservePair(13.5, false, false, false, false, /*rawTailMissedSwap=*/true));
    CHECK(Near(c.Scale(), 2.75));
    CHECK(c.Stats().Downs == 1U);
    CHECK(c.Stats().Shedding == 1U);
  }

  // 3) freezeDown=true blocks sustained raw-tail-miss drops and resets the window
  //    while handheld clocks are still ramping.
  {
    DynamicResolutionController c;
    warm(c);
    for (uint32_t i = 0U; i < 20U; ++i) {
      CHECK(!c.ObservePair(13.5, false, false, false, /*freezeDown=*/true,
                           /*rawTailMissedSwap=*/true));
    }
    CHECK(Near(c.Scale(), 3.0));
    CHECK(c.Stats().Downs == 0U);
    // Releasing freezeDown starts fresh: 1 single miss does not immediately drop.
    CHECK(!c.ObservePair(13.5, false, false, false, /*freezeDown=*/false,
                         /*rawTailMissedSwap=*/true));
    CHECK(Near(c.Scale(), 3.0));
  }

  // 4) Window expiry: 11 misses followed by enough clean frames to expire the
  //    30-step window resets the count so a new miss does not drop DRS.
  {
    DynamicResolutionController c;
    warm(c);
    for (uint32_t i = 0U; i < kDrsSustainedRawTailMissDownCount - 1U; ++i) {
      CHECK(!c.ObservePair(13.5, false, false, false, false, /*rawTailMissedSwap=*/true));
    }
    for (uint32_t i = 0U; i < kDrsSustainedRawTailMissWindowSteps; ++i) {
      CHECK(!c.ObservePair(12.0, false, false, false, false, /*rawTailMissedSwap=*/false));
    }
    CHECK(!c.ObservePair(13.5, false, false, false, false, /*rawTailMissedSwap=*/true));
    CHECK(Near(c.Scale(), 3.0));
    CHECK(c.Stats().Downs == 0U);
  }
}

// Item 1: StageChanged up-step hold window (~2s: 120 frames at native 60 Hz,
// 60 steps = 120 display frames in 30->60 interpolated mode). Prevents rapid
// scale bounces across overworld/stage transitions while still allowing
// immediate emergency/sustained down-steps.
void TestStageChangeHoldUpWindow() {
  using Sm3dlNativeGame::ApplyDynamicResolutionBackendProfile;
  using Sm3dlNativeGame::kDrsStageChangeHoldUpSteps;
  using Sm3dlNativeGame::kDrsStageChangeHoldUpStepsInterpolated;

  static_assert(kDrsStageChangeHoldUpSteps == 120U);
  static_assert(kDrsStageChangeHoldUpStepsInterpolated == 60U);

  const double budget60 = 1000.0 / 60.0;
  DynamicResolutionConfig cfg;
  cfg.MaxScale = 3.0F;
  cfg.MinScale = 2.0F;
  ApplyDynamicResolutionBackendProfile(cfg, /*visualInterpolationEnabled=*/false,
                                       /*deko3dTiming=*/true);
  CHECK(cfg.StageChangeHoldUpSteps == kDrsStageChangeHoldUpSteps);

  DynamicResolutionConfig interpCfg;
  interpCfg.MaxScale = 3.0F;
  interpCfg.MinScale = 2.0F;
  ApplyDynamicResolutionBackendProfile(interpCfg, /*visualInterpolationEnabled=*/true,
                                       /*deko3dTiming=*/true);
  CHECK(interpCfg.StageChangeHoldUpSteps == kDrsStageChangeHoldUpStepsInterpolated);

  // 1) Overworld boundary transition at 2.50x: brief ample-room GPU dip (9.0 ms)
  //    must NOT bounce 2.50 -> 2.75 -> 3.00 within the 120-frame hold window,
  //    even though ampleRoom normally accelerates recovery 2x in ~18 frames.
  {
    DynamicResolutionController c;
    c.Configure(cfg, budget60);
    // Drop to 2.50x under sustained severe load.
    CHECK(!c.ObservePair(19.0));
    CHECK(c.ObservePair(19.0));
    CHECK(Near(c.Scale(), 2.5));
    // Trigger StageChanged (e.g. seamless overworld tile crossing Area_A19 -> Area_A20).
    c.NotifyStageChange();
    CHECK(c.StageChangeHoldUpRemaining() == 120U);
    // Outliers and invalid samples must not burn the stage hold window.
    CHECK(!c.ObservePair(0.0));
    CHECK(!c.ObservePair(std::nan("")));
    CHECK(!c.ObservePair(250.0));
    CHECK(c.StageChangeHoldUpRemaining() == 120U);
    // 120 light ample-room frames (9.0 ms) stay strictly at 2.50x.
    for (uint32_t i = 0U; i < 120U; ++i) {
      CHECK(!c.ObservePair(9.0));
      CHECK(Near(c.Scale(), 2.5));
    }
    CHECK(c.StageChangeHoldUpRemaining() == 0U);
    CHECK(c.Stats().Ups == 0U);
    CHECK(c.Stats().Bounces == 0U);
    // Once the hold expires, sustained headroom recovers cleanly to 2.75x -> 3.00x.
    bool climbed = false;
    for (uint32_t i = 0U; i < 40U; ++i) {
      if (c.ObservePair(9.0)) {
        climbed = true;
        break;
      }
    }
    CHECK(climbed && Near(c.Scale(), 2.75));
  }

  // 2) Emergency and sustained down-steps remain 100% active during the hold,
  //    and a down-step preserves the remaining hold frames without clearing them.
  {
    DynamicResolutionController c;
    c.Configure(cfg, budget60);
    c.NotifyStageChange();
    CHECK(c.StageChangeHoldUpRemaining() == 120U);
    // Enter heavy new stage at 3.00x -> emergency down-step fires immediately.
    CHECK(!c.ObservePair(17.0));
    CHECK(c.ObservePair(17.0));
    CHECK(Near(c.Scale(), 2.75));
    CHECK(c.Stats().Downs == 1U);
    CHECK(c.StageChangeHoldUpRemaining() == 118U);
    // Brief dip right after emergency drop cannot bounce back to 3.00x until
    // the remaining 118 hold frames expire.
    for (uint32_t i = 0U; i < 118U; ++i) {
      CHECK(!c.ObservePair(9.0));
      CHECK(Near(c.Scale(), 2.75));
    }
    CHECK(c.StageChangeHoldUpRemaining() == 0U);
    // Additional severe load still steps down immediately even if re-armed.
    c.NotifyStageChange();
    CHECK(!c.ObservePair(19.5));
    CHECK(c.ObservePair(19.5));
    CHECK(Near(c.Scale(), 2.25));
  }

  // 3) Re-arming with a shorter explicit hold never shortens a longer active hold;
  //    Configure() clears any pending hold.
  {
    DynamicResolutionController c;
    c.Configure(cfg, budget60);
    c.NotifyStageChange(120U);
    c.NotifyStageChange(30U);
    CHECK(c.StageChangeHoldUpRemaining() == 120U);
    c.Configure(cfg, budget60);
    CHECK(c.StageChangeHoldUpRemaining() == 0U);
  }
}

// Item 2: Depth-prepass Trial/Check blocks and ON/OFF toggle transition frames
// are 100% exempt from DRS sampling while the prepass tuner itself still
// observes GPU times and settles cleanly.
void TestPrepassTrialAndToggleDrsExemption() {
  using Sm3dlNativeGame::ApplyDynamicResolutionBackendProfile;
  using Sm3dlNativeGame::DynamicResolutionPrepassExemptTracker;
  using Sm3dlNativeGame::GpuVariantTuner;
  using Sm3dlNativeGame::kDrsPrepassToggleGraceFrames;
  using Sm3dlNativeGame::MakeDepthPrepassTunerConfig;

  static_assert(kDrsPrepassToggleGraceFrames == 4U);

  // 1) Coupled GpuVariantTuner + DynamicResolutionPrepassExemptTracker +
  //    DynamicResolutionController with 3-frame GPU timestamp lag:
  //    Prepass=ON fits at 13.0 ms, Prepass=OFF spikes to 19.5 ms.
  //    Running an entire Trial + trailing toggle grace must NEVER drop DRS,
  //    while the tuner still converges to Hold(B) (prepass=ON).
  {
    const double budgetPair = 2000.0 / 60.0;
    DynamicResolutionConfig drsCfg;
    drsCfg.MaxScale = 3.0F;
    drsCfg.MinScale = 2.0F;
    ApplyDynamicResolutionBackendProfile(drsCfg, /*visualInterpolationEnabled=*/true,
                                         /*deko3dTiming=*/true);
    DynamicResolutionController drs;
    drs.Configure(drsCfg, budgetPair);

    GpuVariantTuner tuner(MakeDepthPrepassTunerConfig(/*docked=*/false,
                                                      /*startWithB=*/false));
    DynamicResolutionPrepassExemptTracker exemptTracker;

    struct QueuedGpuFrame {
      bool UsedPrepass = false;
      bool PrepassDrsExempt = false;
      double GpuMs = 0.0;
    };
    constexpr size_t kLag = 3U;
    std::array<QueuedGpuFrame, kLag> pipe{};
    size_t head = 0U;
    size_t filled = 0U;

    bool sawTrial = false;
    uint32_t exemptFrames = 0U;
    for (int step = 0; step < 120; ++step) {
      const bool inTrialOrCheck = tuner.InTrialOrCheck();
      if (inTrialOrCheck) {
        sawTrial = true;
      }
      const bool usePrepass = tuner.NextPicture();
      const bool exemptNow = exemptTracker.ObserveFrame(usePrepass, inTrialOrCheck);
      if (exemptNow) {
        ++exemptFrames;
      }
      // First 2 frames are 11.0 ms (triggers Idle -> Trial since EnterMs=10.5 ms
      // while staying well below DRS DownFraction 0.91 * 33.33 = 30.33 ms).
      // Once in Trial, prepass=OFF spikes to 19.5 ms (39.0 ms pair > SevereDown!)
      // while prepass=ON runs comfortably at 13.0 ms (26.0 ms pair).
      const double gpuMs =
          usePrepass ? 13.0 : (inTrialOrCheck ? 19.5 : 11.0);

      if (filled == kLag) {
        const auto drained = pipe[head];
        // Prepass tuner ALWAYS observes GPU time (never blocked by DRS exemption).
        tuner.Observe(drained.UsedPrepass, drained.GpuMs);
        // DRS skips any frame tagged exempt OR draining while exemptNow is active.
        const bool frameExempt = exemptNow || drained.PrepassDrsExempt;
        if (!frameExempt) {
          CHECK(!drs.ObservePair(2.0 * drained.GpuMs));
        } else {
          drs.ResetOutlierStreak();
        }
      } else {
        ++filled;
      }
      pipe[head] = {usePrepass, exemptNow, gpuMs};
      head = (head + 1U) % kLag;
    }

    CHECK(sawTrial);
    CHECK(exemptFrames > 0U);
    CHECK(tuner.CurrentState() == GpuVariantTuner::State::Hold && tuner.ChosenB());
    CHECK(Near(drs.Scale(), 3.0));
    CHECK(drs.Stats().Downs == 0U);
    CHECK(drs.Stats().Changes == 0U);

    // 2) After settling in Hold(ON), a genuine sustained overload (15.5 ms with
    //    prepass=ON, no toggle) STILL steps down DRS cleanly!
    for (int i = 0; i < 6; ++i) {
      const bool exempt = exemptTracker.ObserveFrame(/*prepassUsedNow=*/true,
                                                     /*trialOrCheckNow=*/false);
      CHECK(!exempt);
    }
    bool droppedAfterHold = false;
    for (int i = 0; i < 16; ++i) {
      if (drs.ObservePair(2.0 * 15.5)) {
        droppedAfterHold = true;
        break;
      }
    }
    CHECK(droppedAfterHold);
    CHECK(Near(drs.Scale(), 2.75));
    CHECK(drs.Stats().Downs == 1U);
  }

  // 3) Direct prepass toggle (Hold(ON) -> Idle(OFF), e.g. manual menu toggle
  //    or spike revert) exempts exactly kDrsPrepassToggleGraceFrames frames so
  //    adjacent off-toggle frames cannot trigger DRS down-step 6 frames later.
  {
    DynamicResolutionPrepassExemptTracker tracker;
    CHECK(!tracker.ObserveFrame(true, false));
    CHECK(!tracker.ObserveFrame(true, false));
    // Toggle ON -> OFF: next 4 frames exempt, 5th frame resumes normal sampling.
    for (uint32_t i = 0U; i < kDrsPrepassToggleGraceFrames; ++i) {
      CHECK(tracker.ObserveFrame(false, false));
    }
    CHECK(!tracker.ObserveFrame(false, false));
    // Check block (trialOrCheckNow=true) followed by Hold: exempt throughout
    // Check plus kDrsPrepassToggleGraceFrames trailing frames.
    CHECK(tracker.ObserveFrame(true, true));
    CHECK(tracker.ObserveFrame(false, true));
    CHECK(tracker.ObserveFrame(false, true));
    for (uint32_t i = 0U; i < kDrsPrepassToggleGraceFrames; ++i) {
      CHECK(tracker.ObserveFrame(true, false));
    }
    CHECK(!tracker.ObserveFrame(true, false));
  }
}

// Item 3: Unpaired native 60 FPS scenes inside a 30->60 interpolated session
// (e.g. non-stage 3D menus/maps presenting consecutive Step frames with no
// in-between pictures) switch DRS to the 16.67 ms single-frame budget so
// 16.3-20.7 ms GPU overloads react cleanly, without regressing paired 30->60
// gameplay, locked-30 cadence, or static pause screens.
void TestUnpairedNative60HzBudgetSwitching() {
  using Sm3dlNativeGame::ApplyDynamicResolutionBackendProfile;
  using Sm3dlNativeGame::DynamicResolutionPairingTracker;
  using Sm3dlNativeGame::kDrsUnpairedNativeStepThreshold;

  static_assert(kDrsUnpairedNativeStepThreshold == 4U);

  // 1) DynamicResolutionPairingTracker state machine verification:
  {
    DynamicResolutionPairingTracker tracker;
    // Normal paired 30->60 (Step, Full, Step, Full...): NEVER unpaired.
    for (int i = 0; i < 40; ++i) {
      CHECK(!tracker.ObserveRenderedFrame(/*isStepFrame=*/true,
                                          /*isThirtyLockedStep=*/false));
      CHECK(!tracker.ObserveRenderedFrame(/*isStepFrame=*/false,
                                          /*isThirtyLockedStep=*/false));
    }
    // Locked 30 Hz (every present is Step, but isThirtyLockedStep=true): NEVER unpaired.
    for (int i = 0; i < 40; ++i) {
      CHECK(!tracker.ObserveRenderedFrame(/*isStepFrame=*/true,
                                          /*isThirtyLockedStep=*/true));
    }
    // Static pause / non-Step Other frames: NEVER unpaired.
    for (int i = 0; i < 10; ++i) {
      CHECK(!tracker.ObserveRenderedFrame(/*isStepFrame=*/false,
                                          /*isThirtyLockedStep=*/false));
    }
    // Unpaired native 60 Hz (consecutive Step frames, not locked-30):
    // activates on the 4th consecutive Step frame.
    CHECK(!tracker.ObserveRenderedFrame(true, false));
    CHECK(!tracker.ObserveRenderedFrame(true, false));
    CHECK(!tracker.ObserveRenderedFrame(true, false));
    CHECK(tracker.ObserveRenderedFrame(true, false));
    CHECK(tracker.ObserveRenderedFrame(true, false));
    // Returning to paired 30->60 (one non-Step in-between frame) immediately
    // exits unpaired mode.
    CHECK(!tracker.ObserveRenderedFrame(false, false));
    CHECK(!tracker.ObserveRenderedFrame(true, false));
  }

  // 2) Controller budget switching on 16.3-20.7 ms native 60 Hz non-stage 3D
  //    menu/map inside a 30->60 interpolated session:
  {
    const double kSingleBudget = 1000.0 / 60.0;
    const double kPairBudget = 2000.0 / 60.0;
    DynamicResolutionConfig cfg;
    cfg.MaxScale = 3.0F;
    cfg.MinScale = 2.0F;
    ApplyDynamicResolutionBackendProfile(cfg, /*visualInterpolationEnabled=*/true,
                                         /*deko3dTiming=*/true);

    // Without budget switching (legacy bug: single-frame 16.3-20.7 ms evaluated
    // against 33.33 ms pair budget), DRS never reacted at all.
    {
      DynamicResolutionController legacy;
      legacy.Configure(cfg, kPairBudget);
      for (int i = 0; i < 60; ++i) {
        CHECK(!legacy.ObservePair(18.5));
      }
      CHECK(Near(legacy.Scale(), 3.0));
      CHECK(legacy.Stats().Downs == 0U);
    }

    // With unpaired single-frame budget (16.67 ms):
    // a) 16.3 ms GPU (+ 0.5 hidden = 16.8 >= 1.00 * 16.67) drops cleanly.
    {
      DynamicResolutionController c;
      c.Configure(cfg, kPairBudget);
      CHECK(Near(c.BudgetMs(), kPairBudget));
      c.SetBudgetMs(kSingleBudget);
      CHECK(Near(c.BudgetMs(), kSingleBudget));
      CHECK(!c.ObservePair(16.3));
      CHECK(c.ObservePair(16.3));
      CHECK(Near(c.Scale(), 2.75));
      CHECK(c.Stats().Downs == 1U);
    }
    // b) 20.7 ms GPU (+ 0.5 = 21.2 >= 1.12 * 16.67 severe) drops 2 steps.
    {
      DynamicResolutionController c;
      c.Configure(cfg, kPairBudget);
      c.SetBudgetMs(kSingleBudget);
      CHECK(!c.ObservePair(20.7));
      CHECK(c.ObservePair(20.7));
      CHECK(Near(c.Scale(), 2.5));
      CHECK(c.Stats().Downs == 1U);
    }
    // c) Comfortable 13.5 ms native 60 Hz menu holds crisp 3.00x with 0 drops.
    {
      DynamicResolutionController c;
      c.Configure(cfg, kPairBudget);
      c.SetBudgetMs(kSingleBudget);
      for (int i = 0; i < 120; ++i) {
        CHECK(!c.ObservePair(13.5));
      }
      CHECK(Near(c.Scale(), 3.0));
      CHECK(c.Stats().Changes == 0U);
    }
    // d) Switching back to paired 30->60 (33.33 ms) preserves scale and stage-hold,
    //    resets EMA cleanly, and evaluates paired 2*gpuMs accurately.
    {
      DynamicResolutionController c;
      c.Configure(cfg, kPairBudget);
      c.SetBudgetMs(kSingleBudget);
      CHECK(!c.ObservePair(16.3));
      CHECK(c.ObservePair(16.3));
      CHECK(Near(c.Scale(), 2.75));
      c.NotifyStageChange(60U);
      c.SetBudgetMs(kPairBudget);
      CHECK(Near(c.BudgetMs(), kPairBudget));
      CHECK(Near(c.Scale(), 2.75));
      CHECK(c.StageChangeHoldUpRemaining() == 60U);
      CHECK(Near(c.AveragePairMs(), 0.0));
      // Invalid / NaN budget updates are safely ignored.
      c.SetBudgetMs(0.0);
      c.SetBudgetMs(std::nan(""));
      c.SetBudgetMs(HUGE_VAL);
      CHECK(Near(c.BudgetMs(), kPairBudget));
      // Paired gameplay at 2 * 13.5 = 27.0 ms initializes EMA cleanly in pair space.
      for (int i = 0; i < 10; ++i) {
        CHECK(!c.ObservePair(27.0));
      }
      CHECK(c.AveragePairMs() > 26.0 && c.AveragePairMs() < 29.0);
      CHECK(Near(c.Scale(), 2.75));
    }
  }
}

// Console flight logs (2026-12-31): heavy stages with a 12.0 ms step GPU
// time (under the solo thresholds) but a 34.2 ms chain per step.
constexpr double kFlightStepGpuMs = 12.0;
constexpr double kFlightGameMs = 16.4;
constexpr double kFlightRenderMs = 5.8;

void TestPairPressureHelperMatchesTheFlightLogs() {
  using Sm3dlNativeGame::EffectiveDrsPressureMsForPair;
  const double pair = 2.0 * kFlightStepGpuMs;
  const double cap = Sm3dlNativeGame::kDrsPairPressureCapFraction * kPair - 0.5;
  // Two late pairs in a row, GPU significant, chain over budget: the
  // controller sees the overrun (capped below the severe fraction).
  const double pressure = EffectiveDrsPressureMsForPair(
      pair, kFlightStepGpuMs, kFlightGameMs, kFlightRenderMs, kPair, 2U, 0.5);
  CHECK(pressure > pair);
  CHECK(Near(pressure, std::min(kFlightStepGpuMs + kFlightGameMs +
                                    kFlightRenderMs,
                                cap)));
  CHECK(pressure + 0.5 < 1.05 * kPair);
  // One late pair only: untouched.
  CHECK(EffectiveDrsPressureMsForPair(pair, kFlightStepGpuMs, kFlightGameMs,
                                      kFlightRenderMs, kPair, 1U, 0.5) == pair);
  // On time: untouched.
  CHECK(EffectiveDrsPressureMsForPair(pair, kFlightStepGpuMs, kFlightGameMs,
                                      kFlightRenderMs, kPair, 0U, 0.5) == pair);
  // GPU too small a part (fewer pixels would buy nothing back): untouched.
  CHECK(EffectiveDrsPressureMsForPair(18.0, 9.0, 20.0, 6.0, kPair, 5U, 0.5) ==
        18.0);
  // Late but the chain fits (the lateness is not this pair's cost).
  CHECK(EffectiveDrsPressureMsForPair(pair, kFlightStepGpuMs, 12.0, 5.0, kPair,
                                      5U, 0.5) == pair);
  // A pair already above the chain keeps its own value.
  CHECK(EffectiveDrsPressureMsForPair(40.0, 20.0, 10.0, 5.0, kPair, 5U, 0.5) ==
        40.0);
  // Invalid inputs: untouched.
  CHECK(EffectiveDrsPressureMsForPair(pair, kFlightStepGpuMs, std::nan(""),
                                      kFlightRenderMs, kPair, 5U, 0.5) == pair);
  CHECK(EffectiveDrsPressureMsForPair(pair, kFlightStepGpuMs, kFlightGameMs,
                                      -1.0, kPair, 5U, 0.5) == pair);
  CHECK(EffectiveDrsPressureMsForPair(pair, kFlightStepGpuMs, kFlightGameMs,
                                      kFlightRenderMs, 0.0, 5U, 0.5) == pair);
  CHECK(EffectiveDrsPressureMsForPair(pair, kFlightStepGpuMs, kFlightGameMs,
                                      kFlightRenderMs, kPair, 5U,
                                      std::nan("")) > pair);
  // Even an extreme chain (a game-thread hitch) stays at the cap.
  CHECK(Near(EffectiveDrsPressureMsForPair(pair, kFlightStepGpuMs, 80.0,
                                           kFlightRenderMs, kPair, 5U, 0.5),
             cap));
}

void TestPairPressureTrackerStreak() {
  Sm3dlNativeGame::DrsPairPressureTracker tracker;
  const double pair = 2.0 * kFlightStepGpuMs;
  CHECK(tracker.Observe(pair, kFlightStepGpuMs, kFlightGameMs, kFlightRenderMs,
                        kPair, true) == pair);
  CHECK(tracker.Observe(pair, kFlightStepGpuMs, kFlightGameMs, kFlightRenderMs,
                        kPair, true) > pair);
  CHECK(tracker.Applied == 1U);
  // One on-time pair ends the streak.
  CHECK(tracker.Observe(pair, kFlightStepGpuMs, kFlightGameMs, kFlightRenderMs,
                        kPair, false) == pair);
  CHECK(tracker.LateStreak == 0U);
  CHECK(tracker.Observe(pair, kFlightStepGpuMs, kFlightGameMs, kFlightRenderMs,
                        kPair, true) == pair);
  tracker.Reset();
  CHECK(tracker.LateStreak == 0U);
}

DynamicResolutionController MakeDeko3dInterpolated() {
  DynamicResolutionConfig config;
  config.MaxScale = 3.0F;
  config.MinScale = 2.0F;
  Sm3dlNativeGame::ApplyDynamicResolutionBackendProfile(config, true, true);
  DynamicResolutionController controller;
  controller.Configure(config, kPair);
  return controller;
}

void TestPairPressureLeavesThePinnedMaximum() {
  const double pair = 2.0 * kFlightStepGpuMs;
  // Before: the GPU pair alone, late on every step, holds 3.00 through 65
  // hitches (the console's behaviour).
  {
    auto drs = MakeDeko3dInterpolated();
    for (int i = 0; i < 65; ++i)
      (void)drs.ObservePair(pair, false, true, false, false, true);
    CHECK(drs.Level() == 0U);
    CHECK(Near(drs.Scale(), 3.0F));
  }
  // With the pair pressure: one level down within a few hitches, one level
  // per change, and the next level (2.75: chain 33.2 ms) is not pushed
  // further once the pairs are on time.
  {
    auto drs = MakeDeko3dInterpolated();
    Sm3dlNativeGame::DrsPairPressureTracker tracker;
    int firstDownAt = -1;
    uint32_t lastLevel = 0U;
    bool oneLevelAtATime = true;
    for (int i = 0; i < 65 && drs.Level() == 0U; ++i) {
      const double pressure =
          tracker.Observe(pair, kFlightStepGpuMs, kFlightGameMs,
                          kFlightRenderMs, kPair, true,
                          drs.Config().HiddenGpuMs);
      (void)drs.ObservePair(pressure, false, true, false, false, true);
      if (drs.Level() != lastLevel) {
        oneLevelAtATime = oneLevelAtATime && drs.Level() == lastLevel + 1U;
        lastLevel = drs.Level();
        if (firstDownAt < 0)
          firstDownAt = i;
      }
    }
    CHECK(firstDownAt >= 1 && firstDownAt <= 8);
    CHECK(oneLevelAtATime);
    CHECK(drs.Level() == 1U);
    CHECK(Near(drs.Scale(), 2.75F));
    // At 2.75 the pairs are on time again: no further pressure and no
    // further drop (the controller's own up rule and bounce backoff decide
    // when 3.00 is tried again).
    const double stepAt275 = kFlightStepGpuMs * drs.CostRatio(3.0F, 2.75F);
    const uint64_t downsBefore = drs.Stats().Downs;
    for (int i = 0; i < 40; ++i) {
      const double pressure =
          tracker.Observe(2.0 * stepAt275, stepAt275, kFlightGameMs,
                          kFlightRenderMs, kPair, false,
                          drs.Config().HiddenGpuMs);
      CHECK(pressure == 2.0 * stepAt275);
      (void)drs.ObservePair(pressure, false, false, false, false, false);
      CHECK(drs.Level() <= 1U);
    }
    CHECK(drs.Stats().Downs == downsBefore);
  }
}

void TestPairPressureLeavesOnTimePairsUntouched() {
  // Steady on-time pairs: the controller behaves exactly as without the
  // tracker (same level, average and counters on every step).
  auto plain = MakeDeko3dInterpolated();
  auto tracked = MakeDeko3dInterpolated();
  Sm3dlNativeGame::DrsPairPressureTracker tracker;
  for (int i = 0; i < 400; ++i) {
    const double step = 11.0 + 1.5 * std::sin(0.1 * i);
    const double pair = 2.0 * step;
    const double pressure =
        tracker.Observe(pair, step, 17.0, 6.0, kPair, false,
                        tracked.Config().HiddenGpuMs);
    CHECK(pressure == pair);
    (void)plain.ObservePair(pair);
    (void)tracked.ObservePair(pressure);
    CHECK(plain.Level() == tracked.Level());
    CHECK(Near(plain.AveragePairMs(), tracked.AveragePairMs()));
  }
  CHECK(tracker.Applied == 0U);
  CHECK(tracked.Stats().Downs == plain.Stats().Downs);
  CHECK(tracked.Level() == 0U);
}

void TestEmptyStage3dTrackerAndLoadingMarker() {
  using Sm3dlNativeGame::DynamicResolutionEmptyStage3dTracker;
  using Sm3dlNativeGame::IsLoadingModeMarker;
  using Sm3dlNativeGame::kDrsEmptyStageActive3dThreshold;
  using Sm3dlNativeGame::ShouldSuppressDynamicResolutionSample;

  static_assert(kDrsEmptyStageActive3dThreshold == 30U);

  // IsLoadingModeMarker: case-insensitive "load" detection.
  CHECK(!IsLoadingModeMarker(nullptr));
  CHECK(!IsLoadingModeMarker(""));
  CHECK(!IsLoadingModeMarker("gameplay"));
  CHECK(!IsLoadingModeMarker("cutscene"));
  CHECK(IsLoadingModeMarker("loading"));
  CHECK(IsLoadingModeMarker("AreaLoad"));
  CHECK(IsLoadingModeMarker("SCENE_LOADING"));

  // DynamicResolutionEmptyStage3dTracker:
  // 1) 29 clean empty-stage 3D frames stay false; frame 30 activates true.
  DynamicResolutionEmptyStage3dTracker tracker;
  for (uint32_t f = 1U; f < kDrsEmptyStageActive3dThreshold; ++f) {
    CHECK(!tracker.ObserveFrame(true, true, false, false));
    CHECK(tracker.ConsecutiveActive3dFrames == f);
  }
  // Transient hold before threshold preserves streak without advancing or resetting.
  CHECK(!tracker.ObserveFrame(true, true, false, true));
  CHECK(tracker.ConsecutiveActive3dFrames == kDrsEmptyStageActive3dThreshold - 1U);
  CHECK(!tracker.Active3dEmptyStage);

  // 30th clean frame activates empty-stage 3D DRS sampling.
  CHECK(tracker.ObserveFrame(true, true, false, false));
  CHECK(tracker.ConsecutiveActive3dFrames == kDrsEmptyStageActive3dThreshold);
  CHECK(tracker.Active3dEmptyStage);
  CHECK(!ShouldSuppressDynamicResolutionSample(false, true, "", true, false, false, false));

  // Transient hold after threshold preserves active state.
  CHECK(tracker.ObserveFrame(true, true, false, true));
  CHECK(tracker.Active3dEmptyStage);
  CHECK(tracker.ConsecutiveActive3dFrames == kDrsEmptyStageActive3dThreshold);

  // Hard resets clear immediately:
  // (a) Non-empty stage name.
  {
    auto t = tracker;
    CHECK(!t.ObserveFrame(false, true, false, false));
    CHECK(t.ConsecutiveActive3dFrames == 0U && !t.Active3dEmptyStage);
  }
  // (b) No 3D draws (2D card/menu).
  {
    auto t = tracker;
    CHECK(!t.ObserveFrame(true, false, false, false));
    CHECK(t.ConsecutiveActive3dFrames == 0U && !t.Active3dEmptyStage);
  }
  // (c) Hard reset condition (fade/transition, FastLoad, or loading mode).
  {
    auto t = tracker;
    CHECK(!t.ObserveFrame(true, true, true, false));
    CHECK(t.ConsecutiveActive3dFrames == 0U && !t.Active3dEmptyStage);
  }
}

int main() {
  TestPairPressureHelperMatchesTheFlightLogs();
  TestPairPressureTrackerStreak();
  TestPairPressureLeavesThePinnedMaximum();
  TestPairPressureLeavesOnTimePairsUntouched();
  TestTour19WaterTempleHiddenGpu();
  TestTour19FittingAreasStay();
  TestGovernorSheddingGoesDown();
  TestNoUpWhileShedding();
  TestNative60HzSporadicTailLate();
  TestFastAttackEmergencyAndSevereDrops();
  TestSampleSuppressionGuards();
  TestDeko3dNative60HzHealthyClimbBackAndOverload();
  TestInitialScaleBootStartAndClimb();
  TestFreezeDownClockBeforeDrsPriority();
  TestDeko3dNative60HzBackendProfile();
  TestDeko3dInterpolatedBackendProfile();
  TestSustainedOutlierCap();
  TestSustainedRawTailMissedSwapFallback();
  TestStageChangeHoldUpWindow();
  TestPrepassTrialAndToggleDrsExemption();
  TestUnpairedNative60HzBudgetSwitching();
  TestUploadBurstAndWarmupSuppression();
  TestEmptyStage3dTrackerAndLoadingMarker();
  TestBackendAppliesAtFirstDraw();
  TestParser();
  TestLevels();
  TestFitsStaysAtMax();
  TestWaterTempleGoesDownOneStep();
  TestSingleSpikeIgnored();
  TestMinimumLimit();
  TestSettleAfterChange();
  TestUpNeedsSustainedRoom();
  TestAmpleRoomFastRecovery();
  TestHysteresisBand();
  TestBounceBackoff();
  TestInvalidSamples();
  if (gFailures != 0) {
    std::fprintf(stderr, "%d failure(s)\n", gFailures);
    return 1;
  }
  std::printf("dynamic resolution: all tests passed\n");
  return 0;
}
