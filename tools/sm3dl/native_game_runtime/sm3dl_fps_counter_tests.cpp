#include "sm3dl_fps_counter.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

void Require(bool condition, const char *message) {
  if (!condition) {
    std::fprintf(stderr, "FAIL: %s\n", message);
    std::exit(1);
  }
}

bool Near(double a, double b, double tolerance) { return std::fabs(a - b) <= tolerance; }

} // namespace

int main() {
  using Sm3dlNativeGame::FpsCounter;
  {
    FpsCounter counter;
    Require(std::strcmp(counter.Text(), "-- FPS") == 0, "text before the 1st window");
    bool closed = false;
    for (int frame = 0; frame <= 30; ++frame) closed |= counter.Observe(frame / 30.0);
    Require(closed, "0.5 s window closes at 30 FPS");
    Require(Near(counter.Fps(), 30.0, 0.01), "exactly 30 FPS");
    Require(Near(counter.AverageFrameMs(), 33.33, 0.01), "average frame 33.3 ms");
    Require(Near(counter.WorstFrameMs(), 33.33, 0.01), "worst frame 33.3 ms");
    Require(std::strcmp(counter.Text(), "30.0 FPS  33.3 ms") == 0, "text 30.0 FPS  33.3 ms");
  }
  {
    // Locked 60 FPS with +/- 2 ms scheduling jitter still displays 60.0 FPS  16.7 ms.
    FpsCounter counter;
    double base = 0.0;
    counter.Observe(base);
    for (int frame = 1; frame <= 30; ++frame) {
      const double jitter = (frame == 30) ? 0.0 : ((frame % 2 == 1) ? 0.002 : -0.002);
      counter.Observe(frame / 60.0 + jitter);
    }
    Require(Near(counter.Fps(), 60.0, 0.05), "jittered 60 FPS averages 60.0");
    Require(Near(counter.AverageFrameMs(), 16.67, 0.05), "jittered 60 FPS averages 16.7 ms");
    Require(std::strcmp(counter.Text(), "60.0 FPS  16.7 ms") == 0, "text reads 60.0 FPS  16.7 ms");
  }
  {
    // 60 FPS with one 50 ms stutter: average frame time rises and worst frame records the spike.
    FpsCounter counter;
    double now = 0.0;
    counter.Observe(now);
    for (int frame = 0; frame < 40; ++frame) {
      now += frame == 20 ? 0.050 : 1.0 / 60.0;
      counter.Observe(now);
    }
    Require(counter.Fps() > 55.0 && counter.Fps() < 60.0, "average with one stutter");
    Require(counter.AverageFrameMs() > 16.8 && counter.AverageFrameMs() < 18.5, "average ms rises on stutter");
    Require(Near(counter.WorstFrameMs(), 50.0, 0.01), "50 ms stutter appears");
  }
  {
    // The next window restarts the worst frame.
    FpsCounter counter;
    double now = 0.0;
    counter.Observe(now);
    now += 0.2; counter.Observe(now);
    for (int frame = 0; frame < 60; ++frame) { now += 1.0 / 60.0; counter.Observe(now); }
    Require(Near(counter.WorstFrameMs(), 16.67, 0.01), "worst frame resets every window");
  }
  {
    // Cold boot or sleep/wake gaps (> 1 s) re-anchor instead of showing a huge spike.
    FpsCounter counter;
    double now = 10.0;
    counter.Observe(now);
    now += 3.5;
    Require(!counter.Observe(now), "sleep gap must re-anchor without closing a window");
    for (int frame = 0; frame < 35; ++frame) { now += 1.0 / 60.0; counter.Observe(now); }
    Require(Near(counter.Fps(), 60.0, 0.2) && Near(counter.WorstFrameMs(), 16.67, 0.05),
            "post-sleep window must report clean 60 FPS");
    counter.Reset();
    counter.Observe(now);
    for (int frame = 0; frame < 35; ++frame) { now += 1.0 / 60.0; counter.Observe(now); }
    Require(Near(counter.WorstFrameMs(), 16.67, 0.05), "Reset re-anchors cleanly");
  }
  std::puts("fps counter: PASS");
  return 0;
}
