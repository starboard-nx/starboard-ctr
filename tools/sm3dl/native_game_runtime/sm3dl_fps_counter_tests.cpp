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
    Require(Near(counter.WorstFrameMs(), 33.33, 0.01), "worst frame 33.3 ms");
    Require(std::strncmp(counter.Text(), "30.0 FPS", 8) == 0, "text 30.0 FPS");
  }
  {
    // 60 FPS with one 50 ms stutter: the average barely changes, the worst frame shows it.
    FpsCounter counter;
    double now = 0.0;
    counter.Observe(now);
    for (int frame = 0; frame < 40; ++frame) {
      now += frame == 20 ? 0.050 : 1.0 / 60.0;
      counter.Observe(now);
    }
    Require(counter.Fps() > 55.0 && counter.Fps() < 60.0, "average with one stutter");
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
