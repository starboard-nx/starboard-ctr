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
    // (The picture with the worker's card reads still had the logic over
    // budget: two "logic" hitches.)
    Require(recorder.Total() == 5U, "5 hitches");
    Require(recorder.Count(HitchCause::Shader) == 1U && recorder.Count(HitchCause::Textures) == 1U &&
                recorder.Count(HitchCause::Logic) == 2U && recorder.Count(HitchCause::Render) == 1U,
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
  {
    // A hitch line carries the picture's own render, GPU and swap times.
    HitchRecorder recorder;
    HitchSample sample;
    recorder.Observe(0.0, 0, kTarget, sample);
    sample.RenderBusyMs = 21.5;
    sample.GpuMs = 9.25;
    sample.SwapMs = 30.0;
    sample.Refreshes = 6U;
    sample.SoundFrames = 19U;
    sample.PlanConsumerBuildNanoseconds = 42500000U;
    sample.PlanConsumerLockWaitNanoseconds = 11200000U;
    sample.PlanConsumerBuilds = 35U;
    sample.ShaderGenNanoseconds = 3400000U;
    sample.ShaderCompileActive = true;
    auto line = recorder.Observe(0.1, 1, kTarget, sample);
    Require(line && line->find("fs_bg_ms=0.0 rt_ms=21.5 gpu_ms=9.2 swap_ms=30.0 vblanks=6 snd=19 "
                               "plan_ms=42.5 plan_w=11.2 plan_n=35 shgen_ms=3.4 uam=1") !=
                        std::string::npos,
            "render, GPU, swap, plan, shader-gen and compile-active fields on hitch line");
  }
  {
    // One game frame with far fewer draws than its neighbours is noted once.
    ThinFrameWatch watch;
    const auto frame = [](uint64_t sequence, uint32_t draws, uint32_t superseded = 0U) {
      SceneFrameNote note;
      note.Sequence = sequence;
      note.Draws = draws;
      note.Fills = 2U;
      note.Transfers = 1U;
      note.InputAddress = 0x18000000U;
      note.OutputAddress = 0x18100000U;
      note.Superseded = superseded;
      return note;
    };
    Require(!watch.Observe(frame(1, 300)) && !watch.Observe(frame(2, 310)) && !watch.Observe(frame(3, 295)),
            "steady scene: nothing noted");
    Require(!watch.Observe(frame(4, 120, 1U)), "the thin frame itself is not judged before the next one");
    auto line = watch.Observe(frame(5, 305));
    Require(line && line->find("thin_frame seq=4 draws=295/120/305") != std::string::npos, "thin frame noted");
    Require(line->find("superseded=0/1/0") != std::string::npos &&
                line->find("in=18000000/18000000/18000000") != std::string::npos,
            "with what was dropped before it and where it went");
    Require(!watch.Observe(frame(6, 300)) && watch.Total() == 1U, "noted once");
    // A scene that ends (a cut to a menu) is a step down, not a thin frame.
    Require(!watch.Observe(frame(7, 30)) && !watch.Observe(frame(8, 28)) && !watch.Observe(frame(9, 300)),
            "a step down and back up over two frames is not noted");
    // Screens with few draws on both sides are not a scene.
    ThinFrameWatch quiet;
    Require(!quiet.Observe(frame(1, 30)) && !quiet.Observe(frame(2, 5)) && !quiet.Observe(frame(3, 30)),
            "small frames are ignored");
  }
  {
    // Absolute threshold (config/hitch_threshold_ms) catches 60 Hz 17.2 ms micro-hitches
    // and populates per-frame phase breakdown fields + micro-hitch buckets.
    constexpr double kTarget60 = 1000.0 / 60.0;
    HitchRecorder recorder;
    recorder.SetThresholdMs(17.0);
    HitchSample sample;
    recorder.Observe(0.0, 0, kTarget60, sample);
    Require(!recorder.Observe(0.0167, 1, kTarget60, sample), "16.7 ms is below 17.0 ms");
    sample.GxWorkMs = 2.45;
    sample.CaptureMs = 0.68;
    sample.UiOverlayMs = 0.35;
    sample.AcquireWaitMs = 0.22;
    sample.StageName = "FieldLight_05";
    auto line = recorder.Observe(0.0167 + 0.0173, 2, kTarget60, sample);
    Require(line && line->find("dt_ms=17.3") != std::string::npos, "17.3 ms micro-hitch logged");
    Require(line->find("gx_ms=2.45 cap_ms=0.68 ui_ms=0.35 acq_ms=0.22") != std::string::npos,
            "per-frame phase breakdown logged");
    Require(line->find("stage=FieldLight_05") != std::string::npos, "stage preserved after phases");
    Require(recorder.MicroBuckets()[0] == 1U && recorder.MicroBuckets()[1] == 0U,
            "micro-hitch >17.0ms bucket incremented");
  }
  {
    // Extended hitch telemetry (pacer, kind, drs, prepass, tail_late, guest_top, svc_top),
    // rate-limited gpu_late logging on locked-60 frames, and timeline markers.
    constexpr double kTarget60 = 1000.0 / 60.0;
    HitchRecorder recorder;
    recorder.SetThresholdMs(17.0);
    HitchSample sample;
    sample.FrameKindName = "step";
    sample.PacerWaitMs = 5.25;
    sample.DrsScale = 3.75F;
    sample.PrepassUsed = 1;
    sample.StageName = "Overworld_A16";
    double t = 0.0;
    recorder.Observe(t, 0, kTarget60, sample);
    // Locked 16.6 ms frame with TailLate=true emits a gpu_late line without
    // incrementing hitch totals or micro-hitch buckets.
    sample.TailLate = true;
    sample.GpuMs = 17.8;
    sample.RenderBusyMs = 4.2;
    sample.SwapMs = 0.4;
    t += 0.0166;
    auto gpuLine = recorder.Observe(t, 1, kTarget60, sample);
    Require(gpuLine && gpuLine->find("gpu_late frame=1 ") == 0U, "gpu_late prefix");
    Require(gpuLine->find("gpu_ms=17.8") != std::string::npos &&
                gpuLine->find("pacer_ms=5.25 kind=step drs=3.75 prepass=1") != std::string::npos &&
                gpuLine->find("stage=Overworld_A16") != std::string::npos,
            "gpu_late carries gpu, pacer, kind, drs, prepass, and stage");
    Require(recorder.Total() == 0U && recorder.MicroBuckets()[0] == 0U &&
                recorder.GpuLateTotal() == 1U,
            "gpu_late does not inflate hitch counts or micro buckets");
    // Rate-limited for frames 2..10, then emits again at frame 11.
    for (uint64_t f = 2U; f <= 10U; ++f) {
      t += 0.0166;
      Require(!recorder.Observe(t, f, kTarget60, sample), "gpu_late rate-limited within 10 frames");
    }
    Require(recorder.GpuLateTotal() == 10U, "gpu_late counter tracks every late tail");
    t += 0.0166;
    auto gpuLine2 = recorder.Observe(t, 11, kTarget60, sample);
    Require(gpuLine2 && gpuLine2->find("gpu_late frame=11 ") == 0U,
            "gpu_late emits again after cooldown");
    // Real >17.0 ms hitch carries extended guest_top, svc_top, and tail_late=1.
    sample.GuestTopEntryPc = 0x00123456U;
    sample.GuestTopExitPc = 0x00123490U;
    sample.GuestTopThreadPc = 0x00100000U;
    sample.GuestTopMs = 14.25F;
    sample.SvcTopImm = 0x32U;
    sample.SvcTopPc = 0x00234560U;
    sample.SvcTopMs = 2.15F;
    t += 0.0195;
    auto hitchLine = recorder.Observe(t, 12, kTarget60, sample);
    Require(hitchLine && hitchLine->find("pacer_ms=5.25 kind=step drs=3.75 prepass=1 tail_late=1") !=
                             std::string::npos,
            "extended hitch fields logged");
    Require(hitchLine->find("guest_top=00123456->00123490@00100000:14.25") != std::string::npos &&
                hitchLine->find("svc_top=0x32@00234560:2.15") != std::string::npos,
            "guest_top and svc_top logged on hitch");
    const std::string marker = FormatHitchMarker(42U, 1.25, "stage", "Overworld_A16");
    Require(marker == "marker frame=42 t=1.250 event=stage detail=Overworld_A16\n",
            "FormatHitchMarker format");
  }
  std::puts("hitch recorder: PASS");
  return 0;
}
