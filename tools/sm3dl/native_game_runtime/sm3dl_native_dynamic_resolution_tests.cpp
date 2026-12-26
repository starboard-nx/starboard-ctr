// Dynamic resolution controller (sm3dl_native_dynamic_resolution.h):
// limits, hysteresis, settling after a change, bounce backoff and the
// config parser.
#include "sm3dl_native_dynamic_resolution.h"
#include "fast/backends/gl_pica_dynamic_scale.h"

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
  // Moderate room (26 ms at 3.0 -> predicted ~20.84 ms at 2.5, above the
  // ampleRoom 20.67 ms threshold and <= 26.67 ms UpFraction -> 1x recovery).
  const double moderate = 26.0;
  Run(c, moderate, 30);
  CHECK(Near(c.Scale(), 2.25));
  // One mild slow result is averaged away and does not break the run...
  {
    auto spiked = c;
    (void)spiked.ObservePair(30.0);
    Run(spiked, moderate, 33);
    CHECK(Near(spiked.Scale(), 2.5));
  }
  // ...but three heavy results in a row lift the predicted pair over 80% and do.
  for (int i = 0; i < 3; ++i)
    (void)c.ObservePair(40.0);
  CHECK(Near(c.Scale(), 2.25));
  Run(c, moderate, 59);
  CHECK(Near(c.Scale(), 2.25));
  Run(c, moderate, 30);
  CHECK(Near(c.Scale(), 2.5));
  // Then the rest of the way up (each level settles and waits again).
  Run(c, moderate, 400);
  CHECK(Near(c.Scale(), 3.0));
}

// Ample headroom (predicted <= (UpFraction - 0.18) * budget, e.g. light World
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

// Regression test for NSMB2 World Map permanent 2.50x DRS lockup:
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
  //    10.67 ms NSMB2 World Map frames (even if tailLate=true every frame):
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

} // namespace

int main() {
  TestTour19WaterTempleHiddenGpu();
  TestTour19FittingAreasStay();
  TestGovernorSheddingGoesDown();
  TestNoUpWhileShedding();
  TestNative60HzSporadicTailLate();
  TestFastAttackEmergencyAndSevereDrops();
  TestSampleSuppressionGuards();
  TestDeko3dNative60HzHealthyClimbBackAndOverload();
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
