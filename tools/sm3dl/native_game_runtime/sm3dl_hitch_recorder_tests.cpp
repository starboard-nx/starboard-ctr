#include "sm3dl_hitch_recorder.h"

#include <cstdio>
#include <cstdlib>
#include <string>

namespace {

void Require(bool condition, const char *message) {
  if (!condition) {
    std::fprintf(stderr, "FAIL: %s\n", message);
    std::exit(1);
  }
}

} // namespace

int main() {
  using namespace Sm3dlNativeGame;
  constexpr double kTarget = 1000.0 / 30.0;
  {
    // Exactly 30 FPS: no hitch.
    HitchRecorder recorder;
    HitchSample sample;
    for (int frame = 0; frame < 300; ++frame)
      Require(!recorder.Observe(frame / 30.0, frame, kTarget, sample), "30 FPS without a hitch");
    Require(recorder.Total() == 0U, "total zero");
  }
  {
    // A 55 ms frame with a new shader, a 70 ms one with a texture burst, a
    // 60 ms one with the logic over budget and a 55 ms one with no cause in
    // the game.
    HitchRecorder recorder;
    HitchSample sample;
    double now = 0.0;
    recorder.Observe(now, 0, kTarget, sample);
    now += 0.055; sample.ProgramsLive += 1;
    auto line = recorder.Observe(now, 1, kTarget, sample);
    Require(line && line->find("cause=shader") != std::string::npos, "shader");
    Require(line->find("prog_new=1") != std::string::npos, "prog_new");
    now += 0.070; sample.TexturesCreated += 40; sample.TextureCreateNanoseconds += 25500000U;
    sample.TexturesDecodedOnRenderThread += 7U;
    line = recorder.Observe(now, 2, kTarget, sample);
    Require(line && line->find("cause=texturas") != std::string::npos, "textures");
    Require(line->find("tex_new=40") != std::string::npos, "tex_new");
    Require(line->find("tex_ms=25.5") != std::string::npos && line->find("tex_rt=7") != std::string::npos &&
                line->find("prog_ms=0.0") != std::string::npos,
            "texture creation time and render-thread decodes since the previous picture");
    Require(line->find("fs_n=0 fs_kb=0 fs_ms=0.0") != std::string::npos, "no file reads in that picture");
    now += 0.060; sample.GameBusyMs = 45.0;
    sample.FileReadCalls += 12U; sample.FileReadBytes += 3U * 1024U * 1024U;
    sample.FileReadNanoseconds += 41500000U;
    line = recorder.Observe(now, 3, kTarget, sample);
    Require(line && line->find("cause=logica") != std::string::npos, "logic");
    Require(line->find("fs_n=12 fs_kb=3072 fs_ms=41.5 fs_bg_n=0 fs_bg_ms=0.0") != std::string::npos,
            "file reads since the previous picture");
    now += 0.060; sample.BackgroundFileReadCalls += 2U; sample.BackgroundFileReadNanoseconds += 81000000U;
    line = recorder.Observe(now, 3, kTarget, sample);
    Require(line && line->find("fs_n=0 fs_kb=0 fs_ms=0.0 fs_bg_n=2 fs_bg_ms=81.0") != std::string::npos,
            "card reads made on the worker since the previous picture");
    now += 0.055; sample.GameBusyMs = 10.0;
    line = recorder.Observe(now, 4, kTarget, sample);
    Require(line && line->find("cause=render") != std::string::npos, "render");
    // 40 ms (1.2× the target) is not a hitch yet; few textures are not a burst.
    now += 0.040; sample.TexturesCreated += 3;
    Require(!recorder.Observe(now, 5, kTarget, sample), "below the threshold");
    Require(recorder.Total() == 4U, "4 hitches");
    Require(recorder.Count(HitchCause::Shader) == 1U && recorder.Count(HitchCause::Textures) == 1U &&
                recorder.Count(HitchCause::Logic) == 1U && recorder.Count(HitchCause::Render) == 1U,
            "count per cause");
  }
  {
    // Destroyed programs (ProgramsLive drops) do not count as a new shader.
    HitchRecorder recorder;
    HitchSample sample;
    sample.ProgramsLive = 50;
    recorder.Observe(0.0, 0, kTarget, sample);
    sample.ProgramsLive = 40;
    auto line = recorder.Observe(0.1, 1, kTarget, sample);
    Require(line && line->find("cause=render") != std::string::npos, "program count drop");
  }
  std::puts("hitch recorder: PASS");
  return 0;
}
