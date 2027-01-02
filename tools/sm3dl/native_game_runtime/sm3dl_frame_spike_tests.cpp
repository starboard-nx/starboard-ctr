// Per-spike measurement (sm3dl_frame_spike_log.h), vsync clock
// (sm3dl_vsync_clock.h) and pacer anchored to the vsync (config/pacer_vsync).
// --report prints the table of the drift simulation.
#include "sm3dl_frame_spike_log.h"
#include "sm3dl_native_cadence_sim.h"
#include "sm3dl_native_presentation_pacer.h"
#include "sm3dl_vsync_clock.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>

namespace {

using namespace Sm3dlNativeGame;

int gFailures = 0;

void Require(bool condition, const char *message) {
  if (!condition) {
    std::fprintf(stderr, "FAIL: %s\n", message);
    ++gFailures;
  }
}

constexpr double kNominalNs = 1.0e9 / 60.0;
// Display ~0.2% slower than the CPU clock (console).
constexpr double kDisplayNs = kNominalNs * 1.002;

void TestVsyncModelPeriodAndPhase() {
  std::mt19937 rng(7U);
  std::uniform_real_distribution<double> wake(0.0, 300000.0); // up to 300 us
  std::uniform_real_distribution<double> unit(0.0, 1.0);
  VsyncClockModel model;
  const double phase0 = 3.0e9;
  for (int index = 0; index < 3000; ++index) {
    if (unit(rng) < 0.03) continue; // the thread missed this vsync
    const double t = phase0 + index * kDisplayNs + wake(rng);
    model.Observe(static_cast<int64_t>(t));
  }
  const auto snapshot = model.Snapshot();
  Require(snapshot.Valid, "valid model");
  Require(std::abs(snapshot.PeriodNs - kDisplayNs) < 20.0,
          "measured period within 20 ns of the real one");
  // Phase: a real vsync within 100 us (lower envelope).
  const double since = static_cast<double>(snapshot.LastVsyncNs) - phase0;
  const double error = since - std::round(since / kDisplayNs) * kDisplayNs;
  Require(error > -20000.0 && error < 100000.0, "phase close to the real vsync");
  Require(snapshot.Resets == 0U, "no restart with normal jitter");
}

// tour19: without the display event (rc 0x1272), the fallback source is the return
// of the acquire that blocked: vsync + latency of 50-500 us, on 1 of every 1-3
// vsyncs (the render thread does not always wait), mixed with acquires that
// did not wait (they return at any time) and that the filter discards.
void TestAcquireFallbackFindsVsync() {
  std::mt19937 rng(11U);
  std::uniform_real_distribution<double> latency(50000.0, 500000.0);
  std::uniform_real_distribution<double> unit(0.0, 1.0);
  AcquireVsyncFilter filter;
  const double phase0 = 5.0e9;
  int index = 0;
  for (int frame = 0; frame < 4000; ++frame) {
    index += unit(rng) < 0.6 ? 1 : (unit(rng) < 0.7 ? 2 : 3);
    if (unit(rng) < 0.35) {
      // Did not block: returns in the middle of the frame, short wait.
      const double t = phase0 + index * kDisplayNs + unit(rng) * kDisplayNs;
      Require(!filter.Observe(static_cast<int64_t>(t), unit(rng) * 1.4),
              "acquire without a wait is left out");
      continue;
    }
    const double t = phase0 + index * kDisplayNs + latency(rng);
    (void)filter.Observe(static_cast<int64_t>(t), 2.0 + unit(rng) * 10.0);
  }
  const auto snapshot = filter.Snapshot();
  Require(snapshot.Valid, "fallback source: valid model");
  Require(std::abs(snapshot.PeriodNs - kDisplayNs) < 50.0,
          "fallback source: period within 50 ns of the real one");
  const double since = static_cast<double>(snapshot.LastVsyncNs) - phase0;
  const double error = since - std::round(since / kDisplayNs) * kDisplayNs;
  Require(error > -20000.0 && error < 150000.0,
          "fallback source: phase within 150 us of the real vsync");
  Require(snapshot.Resets == 0U, "fallback source: no restart");
  Require(filter.Used() > 2000U && filter.Ignored() > 1000U,
          "fallback source: count of used and ignored");
  // A long suspend / Album / HOME acquire (> 40 ms) must be rejected so it does
  // not poison the vsync phase, and Reset() must invalidate the stale estimate.
  Require(!filter.Observe(static_cast<int64_t>(phase0 + (index + 300) * kDisplayNs), 5000.0),
          "fallback source: multi-second Album/HOME acquire stall is ignored");
  filter.Reset();
  Require(!filter.Snapshot().Valid, "fallback source: Reset invalidates stale phase after resume");
}

// The Switch clock opens nothing on the host; the fallback turns on and publishes.
void TestSwitchClockFallbackOnHost() {
  SwitchVsyncClock clock;
  Require(!clock.Start(), "host: no vsync event");
  Require(clock.Source() == VsyncClockSource::None, "host: no source");
  clock.ObserveAcquire(1000, 5.0); // before turning on: ignored
  Require(clock.AcquireSamples() == 0U, "host: fallback off ignores");
  Require(clock.StartAcquireFallback(), "host: fallback turns on");
  Require(clock.Source() == VsyncClockSource::Acquire, "host: acquire source");
  for (int index = 0; index < 100; ++index)
    clock.ObserveAcquire(static_cast<int64_t>(1.0e9 + index * kDisplayNs + 1.0e5),
                         4.0);
  const auto snapshot = clock.Read();
  Require(snapshot.Valid && std::abs(snapshot.PeriodNs - kDisplayNs) < 5.0,
          "host: fallback publishes the period");
  gAcquireVsyncClock.store(&clock);
}

void TestVsyncModelResetsOnModeChange() {
  VsyncClockModel model;
  for (int index = 0; index < 200; ++index)
    model.Observe(static_cast<int64_t>(1.0e9 + index * kDisplayNs));
  // Phase jump of half a period (mode change, suspend).
  const double t0 = 1.0e9 + 200.5 * kDisplayNs;
  for (int index = 0; index < 200; ++index)
    model.Observe(static_cast<int64_t>(t0 + index * kDisplayNs));
  const auto snapshot = model.Snapshot();
  Require(snapshot.Resets == 1U, "one restart");
  Require(snapshot.Valid && std::abs(snapshot.PeriodNs - kDisplayNs) < 5.0,
          "period again after the restart");
}

void TestVsyncModelPreservesLockAcrossQuietGap() {
  AcquireVsyncFilter filter;
  // Lock on 50 blocked acquires.
  for (int i = 0; i < 50; ++i) {
    Require(filter.Observe(static_cast<int64_t>(1.0e9 + i * kDisplayNs), 4.0),
            "initial acquire sample accepted");
  }
  const auto locked = filter.Snapshot();
  Require(locked.Valid && locked.Resets == 0U &&
              std::abs(locked.PeriodNs - kDisplayNs) < 5.0,
          "filter locked on initial samples");
  // Simulate 60 seconds (3600 vsyncs) of healthy 1-deep FIFO with zero samples,
  // then a single blocked acquire (slightly phase-shifted).
  const int64_t afterGap =
      static_cast<int64_t>(1.0e9 + 3650.0 * kDisplayNs + 0.3e6);
  Require(filter.Observe(afterGap, 2.2), "post-gap acquire sample accepted");
  const auto postGap = filter.Snapshot();
  Require(postGap.Valid && postGap.Resets == 0U,
          "quiet gap (>600 vsyncs) must preserve lock without resetting");
  Require(std::abs(postGap.PeriodNs - locked.PeriodNs) < 20.0,
          "quiet gap must keep learned period");
  Require(postGap.LastVsyncNs == afterGap,
          "quiet gap must re-anchor phase to fresh vsync");
  // A single isolated outlier sample while locked must NOT discard a valid
  // lock (which would drop vsync_clock=0 for 30+ seconds).
  Require(filter.Observe(afterGap + static_cast<int64_t>(1.5 * kDisplayNs), 2.2),
          "single outlier sample accepted");
  const auto afterSingleOutlier = filter.Snapshot();
  Require(afterSingleOutlier.Resets == 0U && afterSingleOutlier.Valid,
          "single outlier residual must preserve vsync lock");
  // An in-band sample clears the outlier streak.
  Require(filter.Observe(afterGap + static_cast<int64_t>(2.0 * kDisplayNs), 2.2),
          "in-band sample clears outlier streak");
  // Genuine mode-change phase jump (3 consecutive out-of-band samples) resets.
  for (int k = 0; k < 3; ++k) {
    Require(filter.Observe(afterGap + static_cast<int64_t>((3.5 + k) * kDisplayNs), 2.2),
            "mode-change sample accepted");
  }
  const auto afterModeChange = filter.Snapshot();
  Require(afterModeChange.Resets == 1U && !afterModeChange.Valid,
          "genuine half-period phase jump must still reset lock");
}

void TestSnapDeadlineToNextVsync() {
  const double periods[] = {1.0e9 / 60.0, 1.0e9 / 59.94005994};
  const double offsets[] = {-1.25e6, 0.0, 1.0e6};
  const int64_t base = 5000000000LL;
  for (const double p : periods) {
    for (const double off : offsets) {
      // Late frame finishing 2 ms past vsync_n: next grid point must be >= now
      // and strictly within 1 period ahead, so adding +period lands in the
      // following scanout interval (never the same vsync).
      const int64_t nowNs = base + static_cast<int64_t>(std::llround(10.0 * p + 2.0e6));
      const int64_t nextGrid = SnapDeadlineToNextVsync(nowNs, base, p, off);
      Require(nextGrid >= nowNs - 1,
              "SnapDeadlineToNextVsync must not land before nowNs");
      Require(nextGrid <= nowNs + static_cast<int64_t>(std::ceil(p)) + 1,
              "SnapDeadlineToNextVsync must stay within one period ahead");
      const int64_t following = SnapDeadlineToVsync(
          nextGrid + static_cast<int64_t>(std::llround(p)), base, p, off);
      Require(std::llabs((following - nextGrid) - static_cast<int64_t>(std::llround(p))) <= 2,
              "following snapped deadline must advance by one full period");
    }
  }
}

void TestSnapResyncBaseToVsync() {
  const double periods[] = {1.0e9 / 60.0, 1.0e9 / 59.94005994};
  const int64_t base = 5'000'000'000LL;
  constexpr double kPreVsyncOffset = -1.25e6;
  for (const double p : periods) {
    const int64_t vsync10 = base + static_cast<int64_t>(std::llround(10.0 * p));
    const int64_t grid10 = base + static_cast<int64_t>(std::llround(10.0 * p + kPreVsyncOffset));
    const int64_t grid11 = base + static_cast<int64_t>(std::llround(11.0 * p + kPreVsyncOffset));
    // Arriving 0.5 ms past grid10 is still 0.75 ms before hardware vsync10:
    // the frame catches vsync10, so base stays on grid10 (next frame hits grid11,
    // never forcing a phantom 32 ms wait to grid12).
    const int64_t stillBeforeVsync = grid10 + 500'000LL;
    const int64_t baseBefore =
        SnapResyncBaseToVsync(stillBeforeVsync, base, p, kPreVsyncOffset);
    Require(std::llabs(baseBefore - grid10) <= 2,
            "late pre-vsync arrival before hardware vsync must keep current grid base");
    // Arriving 2.0 ms after hardware vsync10 missed vsync10 and scans out on vsync11:
    // base advances to grid11 so the next frame targets grid12 and keeps FIFO depth 1.
    const int64_t afterVsync = vsync10 + 2'000'000LL;
    const int64_t baseAfter =
        SnapResyncBaseToVsync(afterVsync, base, p, kPreVsyncOffset);
    Require(std::llabs(baseAfter - grid11) <= 2,
            "arrival past hardware vsync must advance resync base to following grid point");
  }
}

void TestSlewDeadlineToVsync() {
  const double p = kDisplayNs;
  const int64_t base = 5'000'000'000LL;
  // A +7.9 ms mid-gameplay phase shift must slew by at most 150 us per frame,
  // never creating a >17.0 ms hitch, and converge onto the exact vsync grid.
  int64_t deadline = base + static_cast<int64_t>(std::llround(p));
  const int64_t shiftedVsync = base + 7'900'000LL;
  for (int step = 0; step < 60; ++step) {
    const int64_t unadjusted = deadline + static_cast<int64_t>(std::llround(p));
    const int64_t slewed = SlewDeadlineToVsync(unadjusted, shiftedVsync, p, 0.0,
                                               kDefaultMaxVsyncPhaseSlewNs);
    const int64_t correction = std::llabs(slewed - unadjusted);
    Require(correction <= kDefaultMaxVsyncPhaseSlewNs,
            "SlewDeadlineToVsync must cap per-frame phase correction to 150 us");
    deadline = slewed;
  }
  const int64_t exactGrid = SnapDeadlineToVsync(deadline, shiftedVsync, p, 0.0);
  Require(std::llabs(deadline - exactGrid) <= 2,
          "SlewDeadlineToVsync must converge smoothly within 60 frames");
}

void TestSnap() {
  const double p = kDisplayNs;
  // Deadline 3 ms after vsync 10: goes to vsync 10 + 1 ms.
  const int64_t last = 1000000000;
  const int64_t deadline = last + static_cast<int64_t>(10 * p + 3.0e6);
  const int64_t snapped = SnapDeadlineToVsync(deadline, last, p, 1.0e6);
  Require(std::llabs(snapped - (last + static_cast<int64_t>(10 * p + 1.0e6))) <= 1,
          "snap to the nearest vsync + offset");
  // Deadline before lastVsync (new vsync published later): still on the grid.
  const int64_t before = SnapDeadlineToVsync(last - 2000000, last, p, 0.0);
  Require(before == last, "snap backwards");

  // Negative pre-vsync offset (-2.0 ms) across both 60.00 Hz and 59.94 Hz,
  // including large uptime timestamps: consecutive periods must advance by
  // exactly 1 period with no backward wrap or double-snap.
  constexpr double kOffsetsNs = -2.0e6;
  const double periods[] = {1.0e9 / 60.0, 1.0e9 / 59.94005994};
  for (const double periodNs : periods) {
    const int64_t baseVsync = 36000LL * 1000000000LL; // 10 hours uptime
    int64_t prevSnapped = SnapDeadlineToVsync(
        baseVsync + static_cast<int64_t>(std::llround(periodNs + kOffsetsNs)),
        baseVsync, periodNs, kOffsetsNs);
    const int64_t expectedFirst =
        baseVsync + static_cast<int64_t>(std::llround(periodNs + kOffsetsNs));
    Require(std::llabs(prevSnapped - expectedFirst) <= 2,
            "negative -2.0 ms offset lands 2.0 ms before vsync 1");
    for (int step = 2; step <= 120; ++step) {
      // Advance by nominal 60.00 Hz step plus slight jitter, then snap.
      const int64_t candidate = prevSnapped + static_cast<int64_t>(std::llround(kNominalNs)) +
                                ((step % 3 == 0) ? 250000 : -200000);
      const int64_t nextSnapped =
          SnapDeadlineToVsync(candidate, baseVsync, periodNs, kOffsetsNs);
      const int64_t delta = nextSnapped - prevSnapped;
      Require(std::abs(static_cast<double>(delta) - periodNs) <= 2.0,
              "negative -2.0 ms offset advances cleanly by 1 period without double-snap or wrap");
      prevSnapped = nextSnapped;
    }
    // Just after vsync 0 (e.g. +1 ms) snaps to vsync 0 - 2 ms (offset-relative nearest),
    // while +10 ms snaps forward to vsync 1 - 2 ms.
    const int64_t nearZero =
        SnapDeadlineToVsync(baseVsync + 1000000, baseVsync, periodNs, kOffsetsNs);
    Require(std::llabs(nearZero - (baseVsync + static_cast<int64_t>(kOffsetsNs))) <= 2,
            "negative offset near vsync 0 snaps to vsync 0 - 2 ms");
    const int64_t nearNext =
        SnapDeadlineToVsync(baseVsync + 10000000, baseVsync, periodNs, kOffsetsNs);
    Require(std::llabs(nearNext - (baseVsync + static_cast<int64_t>(std::llround(periodNs + kOffsetsNs)))) <= 2,
            "negative offset past midpoint snaps forward to vsync 1 - 2 ms");
  }
}

void TestRefreshCounterVsync() {
  SpikeRefreshCounter counter;
  const int64_t v0 = 1000000000;
  const double p = kDisplayNs;
  const auto at = [&](double periods, double extraNs) {
    return static_cast<int64_t>(v0 + periods * p + extraNs);
  };
  Require(counter.Observe(at(0, 1.0e6), true, v0, p, kNominalNs) == 1U, "first");
  Require(counter.Observe(at(1, 1.0e6), true, v0, p, kNominalNs) == 1U, "on time");
  Require(counter.Observe(at(2, 1.5e6), true, v0, p, kNominalNs) == 1U, "jitter inside");
  // Swap 2 ms after vsync 4 (skipped vsync 3): 2 refreshes.
  Require(counter.Observe(at(4, 2.0e6), true, v0, p, kNominalNs) == 2U, "missed one");
  // Two swaps in the same interval: the queue shows the second one on the next vsync.
  Require(counter.Observe(at(4, 9.0e6), true, v0, p, kNominalNs) == 1U, "queue 1");
  Require(counter.Observe(at(5, 0.5e6), true, v0, p, kNominalNs) == 1U, "queue 2");
  // Hold of 3 refreshes.
  Require(counter.Observe(at(9, 1.0e6), true, v0, p, kNominalNs) == 3U, "three");
}

void TestRefreshCounterFallback() {
  SpikeRefreshCounter counter;
  const double p = kNominalNs;
  int64_t t = 0;
  Require(counter.Observe(t, false, 0, 0.0, p) == 1U, "first");
  t += static_cast<int64_t>(p * 1.1);
  Require(counter.Observe(t, false, 0, 0.0, p) == 1U, "1.1 periods = 1");
  t += static_cast<int64_t>(p * 2.0);
  Require(counter.Observe(t, false, 0, 0.0, p) == 2U, "2 periods");
  t += static_cast<int64_t>(p * 0.3);
  Require(counter.Observe(t, false, 0, 0.0, p) == 1U, "short counts 1");
}

void TestClassificationRingAndFormat() {
  FrameSpikeTotals totals;
  FrameSpikeRing<8> ring;
  const double period = 1000.0 / 60.0;
  FrameSpikeSample sample;
  sample.Kind = SpikeFrameKind::Step;
  sample.Refreshes = 1U;
  Require(!ObserveFrameSpike(sample, period, totals, ring), "on time does not record");
  sample.Refreshes = 2U;
  sample.GameBusyMs = 22.0F;
  sample.HostFrame = 42U;
  sample.GuestFrame = 21U;
  sample.Context = kSpikeLoad | kSpikeShader;
  sample.TopStage = 2U;
  sample.TopStageMs = 9.5F;
  Require(ObserveFrameSpike(sample, period, totals, ring), "missed: records");
  sample.GameBusyMs = 5.0F;
  sample.RenderBusyMs = 18.0F;
  sample.Refreshes = 3U;
  (void)ObserveFrameSpike(sample, period, totals, ring);
  sample.RenderBusyMs = 5.0F;
  sample.GpuMs = 17.5F;
  sample.Refreshes = 2U;
  (void)ObserveFrameSpike(sample, period, totals, ring);
  sample.GpuMs = 10.0F;
  (void)ObserveFrameSpike(sample, period, totals, ring);
  // Step of the locked 30: 2 expected refreshes, 2 measured = on time.
  sample.Expected = 2U;
  Require(!ObserveFrameSpike(sample, period, totals, ring), "locked 30 on time");
  // ... and at 30 the budget is two periods: 25 ms of game is not the game's fault.
  sample.Refreshes = 3U;
  sample.GameBusyMs = 25.0F;
  (void)ObserveFrameSpike(sample, period, totals, ring);
  const auto snapshot = totals.Take();
  Require(snapshot.Presents == 7U, "presents");
  Require(snapshot.MissedFrames == 5U, "frames that missed");
  Require(snapshot.MissedRefreshes == 6U, "missed refreshes");
  Require(snapshot.MissedByStage[0] == 1U && snapshot.MissedByStage[1] == 2U &&
              snapshot.MissedByStage[2] == 1U && snapshot.MissedByStage[3] == 2U,
          "per stage (guest 1, render 2, gpu 1, pacer 2)");
  std::string text;
  const size_t drained = ring.Drain([&](const FrameSpikeRecord &record) {
    char line[512];
    const int size = FormatFrameSpike(record, line, sizeof(line));
    Require(size > 0 && static_cast<size_t>(size) < sizeof(line), "line fits");
    text += line;
  });
  Require(drained == 5U, "ring buffer with 5");
  Require(text.find("host=42 guest=21 kind=step refreshes=2 expected=1 stage=guest") !=
              std::string::npos,
          "main fields");
  Require(text.find("top=pica_top top_ms=9.50 ctx=load,shader") != std::string::npos,
          "stage and context");
  Require(text.find("stage=render") != std::string::npos &&
              text.find("stage=gpu") != std::string::npos &&
              text.find("stage=pacer") != std::string::npos,
          "all stages");
  // Full ring buffer: drops and counts, without blocking.
  for (int index = 0; index < 10; ++index) (void)ring.Push({});
  Require(ring.Dropped() == 2U, "drops of the full ring buffer");
  // Guest spike attribution formatting (guest_top and svc_top appended only when >= 0.5 ms).
  {
    FrameSpikeRecord profRec;
    profRec.Stage = SpikeStage::Guest;
    profRec.Sample.HostFrame = 77U;
    profRec.Sample.GuestMs = 44.5F;
    profRec.Sample.GameBusyMs = 45.0F;
    profRec.Sample.GuestTopEntryPc = 0x001a4b20U;
    profRec.Sample.GuestTopExitPc = 0x001a4e90U;
    profRec.Sample.GuestTopThreadPc = 0x00100000U;
    profRec.Sample.GuestTopMs = 38.25F;
    profRec.Sample.SvcTopImm = 0x32U;
    profRec.Sample.SvcTopPc = 0x0021c044U;
    profRec.Sample.SvcTopMs = 1.75F;
    char line[640];
    const int n = FormatFrameSpike(profRec, line, sizeof(line));
    Require(n > 0 && static_cast<size_t>(n) < sizeof(line), "guest spike line fits");
    const std::string formatted(line, static_cast<size_t>(n));
    Require(formatted.find("guest_top=001a4b20->001a4e90@00100000:38.25") != std::string::npos,
            "guest_top formatted with entry, exit, thread, and ms");
    Require(formatted.find("svc_top=0x32@0021c044:1.75") != std::string::npos,
            "svc_top formatted with immediate, pc, and ms");
    Require(formatted.find("svc_name=") == std::string::npos,
            "svc_name omitted when svc_top < 2 ms");
    profRec.Sample.SvcTopMs = 9.07F;
    std::snprintf(profRec.Sample.SvcTopName.data(), profRec.Sample.SvcTopName.size(),
                  "%s", "SendSyncRequest:file:romfs:Read");
    const int n2 = FormatFrameSpike(profRec, line, sizeof(line));
    Require(n2 > 0 && static_cast<size_t>(n2) < sizeof(line), "guest spike line with svc_name fits");
    const std::string formatted2(line, static_cast<size_t>(n2));
    Require(formatted2.find("svc_top=0x32@0021c044:9.07 svc_name=SendSyncRequest:file:romfs:Read") !=
                std::string::npos,
            "svc_name appended when svc_top >= 2 ms");

    // Wave H6A-2: delay_ms, delay_cap_ms, and busy_hw_ms format cleanly inside char[512].
    FrameSpikeRecord delayRec;
    delayRec.Stage = SpikeStage::Guest;
    delayRec.Sample.HostFrame = 88U;
    delayRec.Sample.GuestFrame = 44U;
    delayRec.Sample.InputDelayMs = 6.25F;
    delayRec.Sample.DelayCapMs = 9.50F;
    delayRec.Sample.PassBusyHighWaterMs = 11.75F;
    char compactLine[512];
    const int nDelay = FormatFrameSpike(delayRec, compactLine, sizeof(compactLine));
    Require(nDelay > 0 && static_cast<size_t>(nDelay) < sizeof(compactLine),
            "Wave H6A-2: spike line with delay fields fits in char[512]");
    const std::string delayStr(compactLine, static_cast<size_t>(nDelay));
    Require(delayStr.find("delay_ms=6.25 delay_cap_ms=9.50 busy_hw_ms=11.75\n") !=
                std::string::npos,
            "Wave H6A-2: FormatFrameSpike emits delay_ms, delay_cap_ms, and busy_hw_ms");
  }
}

// Drift: display 0.2% slower than the pacer, everything fits in the budget
// (game 14 ms per step, render thread 9-11 ms, GPU 10 ms).
CadenceSim::Result RunDrift(bool pacerVsync, uint32_t framesInFlight) {
  CadenceSim::Segment segment;
  segment.Seconds = 60.0;
  segment.GameStepMs = 14.0;
  segment.GpuMs = 10.0;
  segment.RtStepMinMs = 9.0;
  segment.RtStepMaxMs = 11.0;
  segment.SpikeProbability = 0.0;
  CadenceSim::Params params;
  params.DisplayRefreshMs = params.RefreshMs * 1.002;
  params.SwapchainBuffers = 3U;
  params.FramesInFlight = framesInFlight;
  params.PacerVsync = pacerVsync;
  return CadenceSim::Run({segment}, params);
}

void TestDriftDisappearsWithVsyncPacer(bool report) {
  if (report)
    std::printf("drift 60 s (display 0.2%% slower, swapchain 3, fits in the budget)\n");
  for (const uint32_t inFlight : {1U, 2U}) {
    const auto cpu = RunDrift(false, inFlight);
    const auto vsync = RunDrift(true, inFlight);
    if (report) {
      for (const auto *run : {&cpu, &vsync}) {
        std::printf("  frames_in_flight=%u pacer %-5s: held_refresh=%llu missed_refresh=%llu "
                    "pictures=%llu acquire_wait_ms=%.0f judder_ms=%.2f\n",
                    inFlight, run == &cpu ? "CPU" : "vsync",
                    static_cast<unsigned long long>(run->HeldPictureRefreshes),
                    static_cast<unsigned long long>(run->MissedRefreshes),
                    static_cast<unsigned long long>(run->Pictures), run->AcquireWaitMs,
                    run->JudderRmsMs);
      }
    }
    // CPU pacer: the swapchain fills up (the acquire holds the render thread
    // half of the time) and, on each wrap of the phase, one refresh without a new image.
    Require(cpu.HeldPictureRefreshes >= 3U, "CPU pacer: periodic refresh without a new image");
    Require(cpu.AcquireWaitMs > 10000.0, "CPU pacer: render thread stuck in the acquire");
    // On the vsync: no refresh without a new image, swapchain never full.
    Require(vsync.HeldPictureRefreshes == 0U, "pacer on vsync: no refresh without a new image");
    Require(vsync.MissedRefreshes == 0U, "pacer on vsync: no missed vsync");
    Require(vsync.AcquireWaitMs < 1.0, "pacer on vsync: acquire does not wait");
    // One image per display refresh (59.88 Hz x 60 s).
    Require(vsync.Pictures + 2U >= static_cast<uint64_t>(60000.0 / (1000.0 / 60.0 * 1.002)),
            "pacer on vsync: one new image per refresh");
  }
  // Without drift, the pacer on the vsync gives the same result as the CPU pacer.
  CadenceSim::Segment segment;
  segment.Seconds = 20.0;
  segment.SpikeProbability = 0.0;
  segment.GameStepMs = 14.0;
  segment.GpuMs = 10.0;
  CadenceSim::Params params;
  params.SwapchainBuffers = 3U;
  const auto cpu = CadenceSim::Run({segment}, params);
  params.PacerVsync = true;
  const auto vsync = CadenceSim::Run({segment}, params);
  Require(vsync.HeldPictureRefreshes <= cpu.HeldPictureRefreshes &&
              vsync.Pictures + 1U >= cpu.Pictures,
          "no drift: the vsync does not make it worse");
}

// The real pacer with a fake vsync reader: the deadlines fall on the grid
// (phase of half a period relative to the start).
struct FakeVsync {
  int64_t LastNs = 0;
  double PeriodNs = kDisplayNs;
};
bool ReadFakeVsync(const void *user, VsyncClockSnapshot *snapshot) {
  const auto *fake = static_cast<const FakeVsync *>(user);
  snapshot->Valid = true;
  snapshot->LastVsyncNs = fake->LastNs;
  snapshot->PeriodNs = fake->PeriodNs;
  return true;
}

int64_t SteadyNs() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

void TestPacerAnchorsToVsyncGrid() {
  NativeRealtimeRefreshPacer pacer(true, 60U);
  FakeVsync fake;
  fake.LastNs = SteadyNs() + static_cast<int64_t>(kDisplayNs / 2.0);
  pacer.SetVsyncAnchor(&ReadFakeVsync, &fake, std::chrono::nanoseconds(0));
  std::chrono::steady_clock::time_point announced{};
  const auto capture = [](void *user, std::chrono::steady_clock::time_point dl) {
    *static_cast<std::chrono::steady_clock::time_point *>(user) = dl;
  };
  pacer.WaitForNextRefresh(1U, false, capture, &announced); // starts the clock (now, off the grid)
  int onGrid = 0;
  int sleptToDeadline = 0;
  constexpr int kWaits = 24;
  for (int index = 0; index < kWaits; ++index) {
    pacer.WaitForNextRefresh(1U, false, capture, &announced);
    const int64_t wokeNs = SteadyNs();
    const int64_t dlNs =
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            announced.time_since_epoch())
            .count();
    const double since = static_cast<double>(dlNs - fake.LastNs);
    const double phase = since - std::floor(since / kDisplayNs) * kDisplayNs;
    const double gridDist = std::min(phase, kDisplayNs - phase);
    if (gridDist < 1.0e3) ++onGrid;
    if (wokeNs >= dlNs) ++sleptToDeadline;
  }
  Require(onGrid == kWaits, "anchored pacer deadlines land on the vsync grid");
  Require(sleptToDeadline == kWaits, "anchored pacer waits until the vsync deadline");
  const auto tail = pacer.TailCounters();
  Require(tail.VsyncAnchoredWaits == static_cast<uint64_t>(kWaits),
          "anchored waits counted");
  // Without a reader: goes back to the CPU clock.
  pacer.SetVsyncAnchor(nullptr, nullptr, std::chrono::nanoseconds(0));
  pacer.WaitForNextRefresh();
  Require(pacer.TailCounters().VsyncAnchoredWaits == static_cast<uint64_t>(kWaits),
          "without a reader it does not anchor");
}

// config/early_frame_slot: the pacer announces the deadline once per wait, before
// sleeping (the frame slot is returned there); when off or late, the
// announcement is "now" and is never left out (otherwise the slot would only come
// back at the end).
void TestPacerAnnouncesDeadlineBeforeWait() {
  struct Seen {
    int Calls = 0;
    std::chrono::steady_clock::time_point Deadline{};
  } seen;
  const auto record = [](void *user, std::chrono::steady_clock::time_point deadline) {
    auto &s = *static_cast<Seen *>(user);
    ++s.Calls;
    s.Deadline = deadline;
  };
  NativeRealtimeRefreshPacer pacer(true, 60U);
  pacer.WaitForNextRefresh(1U, false, record, &seen); // first: starts the clock
  Require(seen.Calls == 1, "first wait announces");
  pacer.WaitForNextRefresh(1U, false, record, &seen);
  const auto woke = std::chrono::steady_clock::now();
  Require(seen.Calls == 2, "normal wait announces once");
  Require(seen.Deadline <= woke && woke - seen.Deadline < std::chrono::milliseconds(15),
          "announcement is the deadline at which the pacer wakes up");
  std::this_thread::sleep_for(std::chrono::milliseconds(60)); // late
  const auto beforeLate = std::chrono::steady_clock::now();
  pacer.WaitForNextRefresh(1U, true, record, &seen);
  Require(seen.Calls == 3 && seen.Deadline >= beforeLate, "late announces now");
  NativeRealtimeRefreshPacer off(false, 60U);
  off.WaitForNextRefresh(1U, false, record, &seen);
  Require(seen.Calls == 4, "pacer off also announces");
  pacer.WaitForNextRefresh(1U, false, nullptr, nullptr); // without a callback it does not break
}

void TestShouldDrainFullSwapchainOnLock() {
  // Exact trigger matrix: true ONLY for Acquire + swapchain >= 3 + (false -> true).
  const VsyncClockSource sources[] = {
      VsyncClockSource::None,
      VsyncClockSource::DisplayEvent,
      VsyncClockSource::Acquire,
  };
  const uint32_t counts[] = {0U, 1U, 2U, 3U, 4U};
  for (const auto src : sources) {
    for (const uint32_t n : counts) {
      for (const bool wasValid : {false, true}) {
        for (const bool nowValid : {false, true}) {
          const bool expected =
              (src == VsyncClockSource::Acquire) && (n >= 3U) && !wasValid && nowValid;
          Require(ShouldDrainFullSwapchainOnLock(src, n, wasValid, nowValid) == expected,
                  "ShouldDrainFullSwapchainOnLock matrix mismatch");
        }
      }
    }
  }

  // Live pacer check: one-shot +1 period drain fires once on Acquire lock
  // transition with 3 swapchain images, never repeats while locked, and
  // re-arms cleanly after ResetDeadline() (e.g. Sleep/HOME resume).
  struct ToggleVsync {
    bool Valid = false;
    int64_t LastNs = 0;
    double PeriodNs = kNominalNs;
  } toggle{};
  const auto readToggle = [](const void *user, VsyncClockSnapshot *snap) -> bool {
    const auto *t = static_cast<const ToggleVsync *>(user);
    snap->Valid = t->Valid;
    snap->LastVsyncNs = t->LastNs;
    snap->PeriodNs = t->PeriodNs;
    return t->Valid;
  };
  NativeRealtimeRefreshPacer pacer(true, 60U);
  pacer.SetMaximumSpin(std::chrono::nanoseconds(0));
  pacer.SetVsyncAnchor(readToggle, &toggle, std::chrono::milliseconds(-2));
  pacer.ConfigureVsyncLockDrain(VsyncClockSource::Acquire, 3U);

  std::chrono::steady_clock::time_point lastDeadline{};
  const auto capture = [](void *user, std::chrono::steady_clock::time_point dl) {
    *static_cast<std::chrono::steady_clock::time_point *>(user) = dl;
  };
  pacer.WaitForNextRefresh(1U, false, capture, &lastDeadline); // starts clock while unlocked
  Require(pacer.VsyncLockDrainCount() == 0U, "no drain while vsync clock is unlocked");
  toggle.LastNs = SteadyNs();
  toggle.Valid = true;
  const auto beforeDrain = lastDeadline;
  pacer.WaitForNextRefresh(1U, false, capture, &lastDeadline); // false -> true triggers 1 drain
  Require(pacer.VsyncLockDrainCount() == 1U, "Acquire lock on 3-image swapchain triggers one-shot drain");
  const double drainIntervalMs =
      std::chrono::duration<double, std::milli>(lastDeadline - beforeDrain).count();
  Require(drainIntervalMs > 24.0, "one-shot drain extended interval by ~1 extra period");
  // Next wait stays locked -> must NOT drain a second time.
  pacer.WaitForNextRefresh(1U, false, capture, &lastDeadline);
  Require(pacer.VsyncLockDrainCount() == 1U, "subsequent locked waits do not re-drain");
  // ResetDeadline (sleep/HOME resume) re-arms drain once vsync re-locks.
  toggle.Valid = false;
  pacer.ResetDeadline();
  pacer.WaitForNextRefresh(1U, false, capture, &lastDeadline);
  toggle.LastNs = SteadyNs();
  toggle.Valid = true;
  pacer.WaitForNextRefresh(1U, false, capture, &lastDeadline);
  Require(pacer.VsyncLockDrainCount() == 2U, "ResetDeadline re-arms one-shot drain on resume");

  // Unlock -> re-lock WITHOUT ResetDeadline (e.g. internal phase-jump reset)
  // must also re-arm drain automatically.
  toggle.Valid = false;
  pacer.WaitForNextRefresh(1U, false, capture, &lastDeadline);
  toggle.LastNs = SteadyNs();
  toggle.Valid = true;
  pacer.WaitForNextRefresh(1U, false, capture, &lastDeadline);
  Require(pacer.VsyncLockDrainCount() == 3U,
          "unlock -> re-lock without ResetDeadline re-arms swapchain lock drain");

  // Explicit sustained-backlog drain while already locked fires once and does
  // not repeat on the following locked wait.
  pacer.RequestSwapchainBacklogDrain();
  const auto beforeBacklogDrain = lastDeadline;
  pacer.WaitForNextRefresh(1U, false, capture, &lastDeadline);
  Require(pacer.VsyncLockDrainCount() == 4U,
          "RequestSwapchainBacklogDrain fires one +1 period drain while locked");
  const double backlogDrainMs =
      std::chrono::duration<double, std::milli>(lastDeadline - beforeBacklogDrain).count();
  Require(backlogDrainMs > 24.0, "backlog drain extended interval by ~1 extra period");
  pacer.WaitForNextRefresh(1U, false, capture, &lastDeadline);
  Require(pacer.VsyncLockDrainCount() == 4U,
          "backlog drain does not repeat after firing once");

  // SwapchainBacklogDrainTracker policy checks.
  {
    SwapchainBacklogDrainTracker tracker;
    // Ignored when unlocked, None source, or < 3 swapchain images.
    for (uint32_t i = 0U; i < SwapchainBacklogDrainTracker::kConsecutiveFrames + 5U; ++i) {
      Require(!tracker.Observe(false, VsyncClockSource::Acquire, 3U, 6.7, 9.0),
              "backlog tracker must not fire when unlocked");
      Require(!tracker.Observe(true, VsyncClockSource::None, 3U, 6.7, 9.0),
              "backlog tracker must not fire on None source");
      Require(!tracker.Observe(true, VsyncClockSource::Acquire, 2U, 6.7, 9.0),
              "backlog tracker must not fire on <3 image swapchain");
    }
    tracker.Reset();
    // DisplayEvent (hardware vsync) must never trigger +1 period drains on
    // healthy on-time frames or low-acquire-wait pipelined frames.
    for (uint32_t i = 0U; i < 120U; ++i) {
      Require(!tracker.Observe(true, VsyncClockSource::DisplayEvent, 3U, 6.5, 8.3, 9.5, true),
              "DisplayEvent healthy frames must never trigger backlog drain");
      Require(!tracker.Observe(true, VsyncClockSource::DisplayEvent, 3U, 0.2, 11.5, 2.0, false),
              "DisplayEvent low-acquire-wait pipelined frames must never trigger +1 period backlog drain");
    }
    Require(tracker.Streak() == 0U && tracker.Cooldown() == 0U,
            "DisplayEvent must keep backlog drain tracker idle");
    tracker.Reset();
    // Overloaded GPU (>= 14 ms) or suspend stall (> 20 ms) never drains.
    for (uint32_t i = 0U; i < SwapchainBacklogDrainTracker::kConsecutiveFrames + 5U; ++i) {
      Require(!tracker.Observe(true, VsyncClockSource::Acquire, 3U, 6.7, 14.5),
              "backlog tracker must not fire when GPU busy >= 14 ms");
      Require(!tracker.Observe(true, VsyncClockSource::Acquire, 3U, 25.0, 9.0),
              "backlog tracker must not fire on abnormal >20 ms stall");
    }
    tracker.Reset();
    // A clean frame resets streak before threshold.
    for (uint32_t i = 0U; i + 1U < SwapchainBacklogDrainTracker::kConsecutiveFrames; ++i) {
      Require(!tracker.Observe(true, VsyncClockSource::Acquire, 3U, 6.7, 9.0),
              "backlog tracker must wait for full consecutive streak");
    }
    Require(!tracker.Observe(true, VsyncClockSource::Acquire, 3U, 0.2, 9.0) &&
                tracker.Streak() == 0U,
            "clean frame must reset backlog streak");
    // Exact kConsecutiveFrames triggers once, then honours kCooldownFrames.
    for (uint32_t i = 0U; i + 1U < SwapchainBacklogDrainTracker::kConsecutiveFrames; ++i) {
      Require(!tracker.Observe(true, VsyncClockSource::Acquire, 3U, 7.5, 6.3),
              "streak must reach kConsecutiveFrames before draining");
    }
    Require(tracker.Observe(true, VsyncClockSource::Acquire, 3U, 7.5, 6.3) &&
                tracker.Cooldown() == SwapchainBacklogDrainTracker::kCooldownFrames,
            "kConsecutiveFrames of sustained GPU acquire wait must trigger backlog drain");
    for (uint32_t i = 0U; i < SwapchainBacklogDrainTracker::kCooldownFrames; ++i) {
      Require(!tracker.Observe(true, VsyncClockSource::Acquire, 3U, 7.5, 6.3),
              "backlog tracker must stay quiet during cooldown");
    }
    for (uint32_t i = 0U; i + 1U < SwapchainBacklogDrainTracker::kConsecutiveFrames; ++i) {
      Require(!tracker.Observe(true, VsyncClockSource::Acquire, 3U, 7.5, 6.3),
              "streak restarts cleanly after cooldown");
    }
    Require(tracker.Observe(true, VsyncClockSource::Acquire, 3U, 7.5, 6.3),
            "backlog tracker can fire again after cooldown + fresh streak");

    // DisplayEvent hard-stuck 2-deep FIFO recovery (Switch hardware logs):
    // 1) CPU dequeue block (SM3DL hf=300..1500: acqc=2.6 ms, busy=3.5 ms, tailLate)
    //    drains after kDisplayEventCpuConsecutiveFrames (30) and honours cooldown.
    tracker.Reset();
    for (uint32_t i = 0U; i + 1U < SwapchainBacklogDrainTracker::kDisplayEventCpuConsecutiveFrames; ++i) {
      Require(!tracker.Observe(true, VsyncClockSource::DisplayEvent, 3U, 2.6, 3.5, 14.7, false),
              "DisplayEvent CPU-blocked FIFO-2 waits for full 30-frame streak");
    }
    Require(tracker.Observe(true, VsyncClockSource::DisplayEvent, 3U, 2.6, 3.5, 14.7, false) &&
                tracker.Cooldown() == SwapchainBacklogDrainTracker::kDisplayEventCooldownFrames,
            "DisplayEvent CPU-blocked FIFO-2 drains after 30 consecutive frames");
    for (uint32_t i = 0U; i < SwapchainBacklogDrainTracker::kDisplayEventCooldownFrames; ++i) {
      Require(!tracker.Observe(true, VsyncClockSource::DisplayEvent, 3U, 2.6, 3.5, 14.7, false),
              "DisplayEvent backlog drain respects 300-frame cooldown");
    }

    // 2) Sustained NVFlinger FIFO-2 lock (both light-GPU 6.37+11.38 ms and
    //    post-level-entry docked 10.7+4.9 ms signatures) drains after 12 consecutive frames.
    tracker.Reset();
    for (uint32_t i = 0U; i + 1U < SwapchainBacklogDrainTracker::kDisplayEventGpuConsecutiveFrames; ++i) {
      Require(!tracker.Observe(true, VsyncClockSource::DisplayEvent, 3U, 0.13, 6.37, 11.38, false),
              "DisplayEvent light-GPU FIFO-2 waits for full 12-frame streak");
    }
    Require(tracker.Observe(true, VsyncClockSource::DisplayEvent, 3U, 0.13, 6.37, 11.38, false),
            "DisplayEvent sustained light-GPU FIFO-2 drains after 12 consecutive frames");

    // Exact SM3DL 5-Castle post-spike FIFO-2 lock: gpuBusyMs=10.7, gpuAcquireWaitMs=4.9,
    // tailFinishedBeforeSwap=false for 12 frames triggers a drain.
    tracker.Reset();
    for (uint32_t i = 0U; i + 1U < SwapchainBacklogDrainTracker::kDisplayEventGpuConsecutiveFrames; ++i) {
      Require(!tracker.Observe(true, VsyncClockSource::DisplayEvent, 3U, 0.20, 10.7, 4.9, false),
              "DisplayEvent 10.7+4.9 FIFO-2 lock waits for full 12-frame streak");
    }
    Require(tracker.Observe(true, VsyncClockSource::DisplayEvent, 3U, 0.20, 10.7, 4.9, false) &&
                tracker.Cooldown() == SwapchainBacklogDrainTracker::kDisplayEventCooldownFrames,
            "DisplayEvent sustained 10.7+4.9 FIFO-2 lock triggers drain on frame 12");

    // 3) Healthy FIFO-1 on-time frames (gpuBusyMs=11.5, gpuAcquireWaitMs=0.2, tailFinished=true),
    //    genuinely GPU-bound frames (gpuBusyMs=14.0 >= 13.0, gpuAcquireWaitMs=3.5), and
    //    low-acquire-wait frames (< 3.0 ms) NEVER trigger a drain.
    tracker.Reset();
    for (uint32_t i = 0U; i < 180U; ++i) {
      Require(!tracker.Observe(true, VsyncClockSource::DisplayEvent, 3U, 0.21, 11.5, 0.2, true),
              "healthy FIFO-1 on-time frame must never drain");
      Require(!tracker.Observe(true, VsyncClockSource::DisplayEvent, 3U, 0.20, 14.0, 3.5, false),
              "genuinely GPU-bound (>=13 ms) frame must never drain");
      Require(!tracker.Observe(true, VsyncClockSource::DisplayEvent, 3U, 0.15, 11.0, 2.5, false),
              "low gpuAcquireWaitMs (<3 ms) frame must never drain");
      Require(!tracker.Observe(true, VsyncClockSource::DisplayEvent, 3U, 0.11, 2.02, 2.55, true),
              "light on-time frame with small acquire wait must never drain");
    }
    Require(tracker.Streak() == 0U && tracker.Cooldown() == 0U,
            "non-FIFO-2 DisplayEvent traffic keeps drain tracker completely idle");

    // 4) Cold-boot / hidden-screen drain: when screenHiddenOrBoot == true,
    //    FIFO-2 drains in kHiddenBootConsecutiveFrames (2) and sets only a
    //    short kHiddenBootCooldownFrames (3) cooldown instead of trapping the
    //    tracker for 300 frames into visible gameplay.
    tracker.Reset();
    for (uint32_t i = 0U; i < 10U; ++i) {
      Require(!tracker.Observe(true, VsyncClockSource::DisplayEvent, 3U, 0.20, 2.0, 0.2, true, true),
              "healthy FIFO-1 during black boot screen must never trigger drain");
    }
    Require(!tracker.Observe(true, VsyncClockSource::DisplayEvent, 3U, 3.0, 2.0, 14.0, false, true),
            "hidden boot drain waits for 2 consecutive FIFO-2 frames");
    Require(tracker.Observe(true, VsyncClockSource::DisplayEvent, 3U, 3.0, 2.0, 14.0, false, true) &&
                tracker.Cooldown() == SwapchainBacklogDrainTracker::kHiddenBootCooldownFrames,
            "hidden boot FIFO-2 drains on frame 2 with short 3-frame cooldown (no 300-frame trap)");
    for (uint32_t i = 0U; i < SwapchainBacklogDrainTracker::kHiddenBootCooldownFrames; ++i) {
      Require(!tracker.Observe(true, VsyncClockSource::DisplayEvent, 3U, 0.20, 10.7, 4.9, false, false),
              "short hidden-boot cooldown suppresses double-drain");
    }
    for (uint32_t i = 0U; i + 1U < SwapchainBacklogDrainTracker::kDisplayEventGpuConsecutiveFrames; ++i) {
      Require(!tracker.Observe(true, VsyncClockSource::DisplayEvent, 3U, 0.20, 10.7, 4.9, false, false),
              "visible FIFO-2 detection immediately resumes after 3-frame hidden cooldown");
    }
    Require(tracker.Observe(true, VsyncClockSource::DisplayEvent, 3U, 0.20, 10.7, 4.9, false, false) &&
                tracker.Cooldown() == SwapchainBacklogDrainTracker::kDisplayEventCooldownFrames,
            "visible drain arms full 300-frame cooldown cleanly after an earlier hidden boot drain");
  }
}

} // namespace

// p6v: wait for the present thread, acquire and nwindowQueueBuffer at the end of the
// line (the old columns stay in the same place for spike_report.py).
void TestDeko3dPresentFieldsAtTheEnd() {
  FrameSpikeRecord record;
  record.Sample.DkPresentMs = 0.01F;
  record.Sample.DkWaitPresentMs = 23.5F;
  record.Sample.DkAcquireMs = 0.25F;
  record.Sample.DkQueueBufferMs = 24.0F;
  char line[1024];
  const int size = FormatFrameSpike(record, line, sizeof(line));
  Require(size > 0 && static_cast<size_t>(size) < sizeof(line), "line fits");
  const std::string text(line);
  Require(text.find(" dk_present_ms=0.01 dk_wait_present_ms=23.50 dk_acquire_ms=0.25 dk_qb_ms=24.00 "
                    "delay_ms=0.00 delay_cap_ms=0.00 busy_hw_ms=0.00\n") !=
              std::string::npos,
          "present and delay fields at the end, in order");
}

void TestParsePacerVsyncConfig() {
  double offset = 99.0;
  Require(ParsePacerVsyncConfig(false, "", &offset) && std::abs(offset - (-3.0)) < 1e-9,
          "absent pacer_vsync defaults on with -3.00 ms pre-vsync offset");
  Require(ParsePacerVsyncConfig(true, " \n", &offset) && std::abs(offset - (-3.0)) < 1e-9,
          "empty pacer_vsync defaults on with -3.00 ms pre-vsync offset");
  Require(!ParsePacerVsyncConfig(true, "0\n", &offset), "pacer_vsync=0 disables");
  Require(!ParsePacerVsyncConfig(true, " OFF \r\n", &offset), "pacer_vsync=off disables");
  Require(!ParsePacerVsyncConfig(true, "false", &offset), "pacer_vsync=false disables");
  Require(ParsePacerVsyncConfig(true, "0.0\n", &offset) && std::abs(offset - 0.0) < 1e-9,
          "pacer_vsync=0.0 enables with 0 ms offset");
  Require(ParsePacerVsyncConfig(true, " -3.5 ", &offset) && std::abs(offset - (-3.5)) < 1e-9,
          "pacer_vsync=-3.5 enables with -3.5 ms offset");
  Require(ParsePacerVsyncConfig(true, "-8.0", &offset) && std::abs(offset - (-8.0)) < 1e-9,
          "pacer_vsync=-8.0 enables at negative lower bound");
  Require(ParsePacerVsyncConfig(true, " 2.5 ", &offset) && std::abs(offset - 2.5) < 1e-9,
          "pacer_vsync=2.5 enables with 2.5 ms positive offset for A/B");
  Require(ParsePacerVsyncConfig(true, "-9.0", &offset) && std::abs(offset - (-3.0)) < 1e-9,
          "below-range negative offset falls back to -3.00 ms");
  Require(ParsePacerVsyncConfig(true, "99", &offset) && std::abs(offset - (-3.0)) < 1e-9,
          "out-of-range positive offset falls back to -3.00 ms");
}

int main(int argc, char **argv) {
  const bool report = argc > 1 && std::strcmp(argv[1], "--report") == 0;
  TestParsePacerVsyncConfig();
  TestVsyncModelPeriodAndPhase();
  TestVsyncModelResetsOnModeChange();
  TestVsyncModelPreservesLockAcrossQuietGap();
  TestAcquireFallbackFindsVsync();
  TestSwitchClockFallbackOnHost();
  Require(gAcquireVsyncClock.load() == nullptr,
          "destructor releases the fallback pointer");
  TestSnap();
  TestSlewDeadlineToVsync();
  TestSnapDeadlineToNextVsync();
  TestSnapResyncBaseToVsync();
  TestShouldDrainFullSwapchainOnLock();
  TestRefreshCounterVsync();
  TestRefreshCounterFallback();
  TestClassificationRingAndFormat();
  TestDriftDisappearsWithVsyncPacer(report);
  TestPacerAnchorsToVsyncGrid();
  TestPacerAnnouncesDeadlineBeforeWait();
  TestDeko3dPresentFieldsAtTheEnd();
  if (gFailures != 0) {
    std::fprintf(stderr, "%d failure(s)\n", gFailures);
    return 1;
  }
  std::printf("sm3dl_frame_spike_tests: ok\n");
  return 0;
}
