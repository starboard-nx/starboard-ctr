// Pure parts of the deko3d backend (docs/DEKO3D_PROGRESSO.md): what runs
// without a GPU is tested here on the host.
#include "fast/backends/gfx_deko3d.h"
#include "fast/backends/gfx_deko3d_compile_order.h"
#include "fast/backends/gfx_deko3d_pica_pipeline.h"
#include "fast/backends/gfx_deko3d_pica_plan.h"
#include "fast/backends/pica_ab_cycle.h"
#include "fast/sm3dl/scene_presentation_policy.h"
#include "fast/backends/gfx_deko3d_programs.h"
#include "fast/backends/gfx_deko3d_shader_pack.h"
#include "fast/backends/gfx_deko3d_shader_cache_stamp.h"
#include "fast/backends/gfx_deko3d_ui_plan.h"
#include "fast/renderer3ds/pica_lighting_program.h"
#include "sm3dl/renderer/ui_presentation_layout.h"
#include "../../../runtime/three_ds_recomp/src/fast/backends/gfx_deko3d_scanout_dksh.h"

#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <string>
#include <deque>
#include <unordered_map>
#include <cstring>
#include <string_view>
#include <vector>

#include <cstdio>
#include <cstdlib>

namespace {

void Require(bool condition, const char *message) {
  if (!condition) {
    std::fprintf(stderr, "FAIL: %s\n", message);
    std::exit(1);
  }
}

void TestCompileOrder() {
  // B50: which queued compile the console's compile thread takes next.
  struct Job {
    uint64_t Key = 0;
    bool Blocking = false;
  };
  using Fast::Deko3d::PickCompileJob;
  std::deque<Job> jobs{{1, false}, {2, false}, {3, false}};
  std::unordered_map<uint64_t, uint32_t> awaited{{2, 5}, {3, 9}};
  Require(PickCompileJob(jobs, awaited, false)->Key == 1, "compile order: first in, first out without the switch");
  Require(PickCompileJob(jobs, awaited, true)->Key == 3, "compile order: the most awaited stage first");
  awaited[2] = 9;
  Require(PickCompileJob(jobs, awaited, true)->Key == 2, "compile order: the earliest on a tie");
  jobs.push_front({7, true});
  Require(PickCompileJob(jobs, awaited, true)->Key == 7, "compile order: a blocking request first");
  jobs.pop_front();
  jobs.push_back({8, true});
  Require(PickCompileJob(jobs, awaited, true)->Key == 8, "compile order: a blocking request anywhere in the queue first");
  std::deque<Job> unseen{{4, false}, {5, false}};
  Require(PickCompileJob(unseen, {}, true)->Key == 4, "compile order: no counts yet: the first");
  std::deque<Job> empty;
  Require(PickCompileJob(empty, awaited, true) == empty.end(), "compile order: an empty queue");

  // B50: vertex stages precede fragment stages (each vertex stage unlocks many fragments),
  // while blocking requests still precede non-blocking vertex stages.
  struct StageJob {
    uint64_t Key = 0;
    bool Blocking = false;
    bool PriorityVertex = false;
  };
  std::deque<StageJob> staged{{10, false, false}, {11, false, true}, {12, false, true}};
  std::unordered_map<uint64_t, uint32_t> stageAwaited{{10, 500}, {11, 1}, {12, 4}};
  Require(PickCompileJob(staged, stageAwaited, true)->Key == 12,
          "compile order: most awaited vertex stage beats heavily awaited fragment stage");
  Require(PickCompileJob(staged, stageAwaited, false)->Key == 10,
          "compile order: fifo mode still picks earliest non-blocking stage");
  staged.push_back({13, true, false});
  Require(PickCompileJob(staged, stageAwaited, true)->Key == 13,
          "compile order: blocking request still beats priority vertex stages");

  // B50: deferred disk-write drain rules.
  using Fast::Deko3d::ShouldDrainShaderDiskWrite;
  Require(!ShouldDrainShaderDiskWrite(0, 0, 0, false, false), "disk drain: nothing pending");
  Require(ShouldDrainShaderDiskWrite(0, 1, 0, false, false), "disk drain: idle worker drains writes");
  Require(!ShouldDrainShaderDiskWrite(2, 5, 0, false, false), "disk drain: compile jobs preempt small write backlog");
  Require(ShouldDrainShaderDiskWrite(2, 64, 0, false, false), "disk drain: capped write backlog drains when unblocked");
  Require(!ShouldDrainShaderDiskWrite(0, 64, 1, false, false), "disk drain: blocking waiter suppresses disk I/O");
  Require(!ShouldDrainShaderDiskWrite(1, 64, 0, true, false), "disk drain: queued blocking job suppresses disk I/O");
  Require(ShouldDrainShaderDiskWrite(5, 3, 1, true, true), "disk drain: shutdown flushes all remaining writes");

  // B50: config/shader_compile_vertex policy and the per-frame wait budget.
  using Fast::Deko3d::ParseVertexCompilePolicy;
  using Fast::Deko3d::VertexCompileMode;
  using Fast::Deko3d::VertexWaitAllowanceNs;
  Require(ParseVertexCompilePolicy("").Mode == VertexCompileMode::Block, "vertex policy: empty = the picture waits");
  Require(ParseVertexCompilePolicy("block").Mode == VertexCompileMode::Block, "vertex policy: unknown word = waits");
  Require(ParseVertexCompilePolicy("skip").Mode == VertexCompileMode::Skip, "vertex policy: skip");
  Require(ParseVertexCompilePolicy(" skip\r\n").Mode == VertexCompileMode::Skip, "vertex policy: skip with blanks");
  Require(ParseVertexCompilePolicy("skipper").Mode == VertexCompileMode::Block, "vertex policy: skip must be whole");
  const auto waitDefault = ParseVertexCompilePolicy("wait");
  Require(waitDefault.Mode == VertexCompileMode::Wait &&
              waitDefault.WaitBudgetMs == Fast::Deko3d::kDefaultVertexWaitBudgetMs,
          "vertex policy: wait with the default budget");
  Require(ParseVertexCompilePolicy("wait 12").WaitBudgetMs == 12U, "vertex policy: wait 12");
  Require(ParseVertexCompilePolicy("wait=5\r").WaitBudgetMs == 5U, "vertex policy: wait=5");
  Require(ParseVertexCompilePolicy("wait:30").WaitBudgetMs == 30U, "vertex policy: wait:30");
  Require(ParseVertexCompilePolicy("wait 0").WaitBudgetMs == 1U, "vertex policy: at least 1 ms");
  Require(ParseVertexCompilePolicy("wait 99999999999").WaitBudgetMs == Fast::Deko3d::kMaxVertexWaitBudgetMs,
          "vertex policy: budget capped");
  Require(ParseVertexCompilePolicy("wait ms").WaitBudgetMs == Fast::Deko3d::kDefaultVertexWaitBudgetMs,
          "vertex policy: unreadable number = default budget");

  Require(VertexWaitAllowanceNs({}, 123456789ULL) == Fast::Deko3d::kUnlimitedWaitNs,
          "vertex allowance: block mode has no limit");
  Require(VertexWaitAllowanceNs({VertexCompileMode::Skip, 0U}, 0U) == 0U, "vertex allowance: skip never waits");
  const Fast::Deko3d::VertexCompilePolicy wait8{VertexCompileMode::Wait, 8U};
  Require(VertexWaitAllowanceNs(wait8, 0U) == 8000000ULL, "vertex allowance: full budget at frame start");
  Require(VertexWaitAllowanceNs(wait8, 3000000ULL) == 5000000ULL, "vertex allowance: what is left");
  Require(VertexWaitAllowanceNs(wait8, 8000000ULL) == 0U, "vertex allowance: used up");
  Require(VertexWaitAllowanceNs(wait8, 9000000ULL) == 0U, "vertex allowance: overspent");
}

void TestRendererConfigSelection() {
  using Fast::Deko3dRendererConfigSelects;
  // Since 2026-12-08 (B56) deko3d is the default: only "opengl" or "gl" selects OpenGL.
  Require(Deko3dRendererConfigSelects("deko3d"), "deko3d selects deko3d");
  Require(Deko3dRendererConfigSelects("deko3d\n"), "with a line break");
  Require(Deko3dRendererConfigSelects("  DEKO3D \r\n"), "capitals and blanks");
  Require(Deko3dRendererConfigSelects("deko3d\ngl"), "only the first line counts");
  Require(Deko3dRendererConfigSelects(""), "an empty file = deko3d (the default)");
  Require(!Deko3dRendererConfigSelects("gl"), "gl = OpenGL");
  Require(!Deko3dRendererConfigSelects("opengl"), "opengl = OpenGL");
  Require(!Deko3dRendererConfigSelects("  OpenGL\r\n"), "OpenGL in capitals with blanks");
  Require(!Deko3dRendererConfigSelects("opengl\ndeko3d"), "only the first line counts (opengl)");
  Require(Deko3dRendererConfigSelects("deko3d2"), "an unknown name = deko3d (the default)");
  Require(Deko3dRendererConfigSelects("\nopengl"), "an empty first line = deko3d");
  // Off the Switch it never selects (the file is not even read).
  Require(!Fast::Deko3dRendererSelected(), "host: always GL");

  // Multi-title Switch root directory hook (starboard-ctr).
  const std::string savedRoot(Fast::Deko3d::SwitchRootDir());
  Require(savedRoot == "sdmc:/switch/sm3dl", "default Switch root is sm3dl");
  Require(Fast::Deko3d::SwitchPath("logs/deko3d.txt") == "sdmc:/switch/sm3dl/logs/deko3d.txt",
          "SwitchPath joins default root");
  Fast::Deko3d::SetSwitchRootDir("sdmc:/switch/demo3ds");
  Require(Fast::Deko3d::SwitchPath("config/renderer") == "sdmc:/switch/demo3ds/config/renderer",
          "SetSwitchRootDir updates SwitchPath");
  Fast::Deko3d::SetSwitchRootDir(savedRoot);
}

void Put32(std::vector<uint8_t> &bytes, size_t at, uint32_t value) {
  std::memcpy(bytes.data() + at, &value, sizeof(value));
}

std::vector<uint8_t> MakePack(uint64_t keyA, uint64_t keyB) {
  // header 16 + 2 entries 24 + two 8-byte DKSH stubs
  std::vector<uint8_t> bytes(16 + 48 + 16, 0);
  Put32(bytes, 0, Fast::Deko3d::kShaderPackMagic);
  Put32(bytes, 4, Fast::Deko3d::kShaderPackVersion);
  Put32(bytes, 8, 2);
  Fast::Deko3d::ShaderPackEntry entries[2] = {{keyA, 64, 8, 0, 0}, {keyB, 72, 8, 1, 0}};
  std::memcpy(bytes.data() + 16, entries, sizeof(entries));
  Put32(bytes, 64, Fast::Deko3d::kDkshMagic);
  Put32(bytes, 72, Fast::Deko3d::kDkshMagic);
  bytes[76] = 0x42;
  return bytes;
}

void TestShaderPack() {
  using namespace Fast::Deko3d;
  // Same vector as tools/sm3dl/deko3d_shader_pack.py --selftest.
  Require(ShaderTextKey(ShaderStage::Fragment, "abc") == 0x593522965D44E8B2ULL,
          "FNV key equal to the pack tool's key");
  Require(ShaderTextKey(ShaderStage::Vertex, "abc") != ShaderTextKey(ShaderStage::Fragment, "abc"),
          "the stage is part of the key");
  ShaderPackIndex index;
  std::string error;
  Require(index.Parse(MakePack(10, 20), &error), "valid pack");
  Require(index.Count() == 2, "two entries");
  ShaderStage stage = ShaderStage::Vertex;
  const auto blob = index.Find(20, &stage);
  Require(blob.size() == 8 && blob[4] == 0x42 && stage == ShaderStage::Fragment, "finds entry 20");
  Require(index.Find(15).empty(), "missing key");
  Require(!index.Parse(MakePack(20, 10), &error) && index.Count() == 0, "out of order is rejected");
  auto bad = MakePack(10, 20);
  Put32(bad, 72, 0);
  Require(!index.Parse(bad, &error), "blob without DKSH is rejected");
  auto shortPack = MakePack(10, 20);
  shortPack.resize(70);
  Require(!index.Parse(shortPack, &error), "blob past the end is rejected");
  Require(!index.Parse({}, &error), "empty is rejected");
}

// p6f on the console: lighting shaders with 4096 bytes of scratch and the queue with the
// default of 2048 crashed the GPU during scene transitions.
void TestCompiledCacheStamp() {
  // Stages compiled on the console by another shader compiler are removed once.
  namespace fs = std::filesystem;
  using Fast::Deko3d::ResetCompiledCacheForCompiler;
  const fs::path dir = fs::temp_directory_path() / "sm3dl_deko3d_cache_stamp_test";
  fs::remove_all(dir);
  fs::create_directories(dir);
  const auto touch = [&](const char *name) { std::ofstream(dir / name) << "x"; };
  touch("0123456789abcdef.dksh");
  touch("fedcba9876543210.dksh");
  touch("0123456789abcdef.dksh.tmp");
  touch("deko3d.pack");
  Require(!ResetCompiledCacheForCompiler(dir, "").Changed, "a build without UAM changes nothing");
  Require(fs::exists(dir / "0123456789abcdef.dksh"), "a build without UAM keeps the stages");
  auto reset = ResetCompiledCacheForCompiler(dir, "aaaaaaaaaaaaaaaa");
  Require(reset.Changed && reset.Removed == 2U, "no stamp: the stages of an unknown compiler go");
  Require(!fs::exists(dir / "0123456789abcdef.dksh") && !fs::exists(dir / "fedcba9876543210.dksh"),
          "compiled stages removed");
  Require(fs::exists(dir / "0123456789abcdef.dksh.tmp") && fs::exists(dir / "deko3d.pack"),
          "other files stay");
  touch("1111111111111111.dksh");
  reset = ResetCompiledCacheForCompiler(dir, "aaaaaaaaaaaaaaaa");
  Require(!reset.Changed && fs::exists(dir / "1111111111111111.dksh"), "same compiler keeps its stages");
  reset = ResetCompiledCacheForCompiler(dir, "bbbbbbbbbbbbbbbb");
  Require(reset.Changed && reset.Removed == 1U && !fs::exists(dir / "1111111111111111.dksh"),
          "another compiler removes them");
  std::string stamp;
  std::getline(std::ifstream(dir / ".compiler"), stamp);
  Require(stamp == "bbbbbbbbbbbbbbbb", "stamp names the new compiler");
  fs::remove_all(dir);
}

void TestDkshScratch() {
  using namespace Fast::Deko3d;
  std::vector<uint8_t> dksh(0x80, 0);
  Put32(dksh, 0, kDkshMagic);
  Put32(dksh, 4, 0x18);  // header_sz
  Put32(dksh, 8, 0x60);  // control_sz
  Put32(dksh, 12, 0x20); // code_sz
  Put32(dksh, 16, 0x40); // programs_off
  Put32(dksh, 20, 1);    // num_programs
  Put32(dksh, 0x40 + 8, 105);
  Put32(dksh, 0x40 + 20, 4096);
  Require(DkshLayoutValid(dksh), "DKSH layout: well-formed blob");
  Require(DkshPerWarpScratchBytes(dksh) == 4096U, "reads per_warp_scratch_sz");

  // A cached .dksh cut short (full card, closed while writing) is refused.
  {
    std::vector<uint8_t> shortBlob(dksh.begin(), dksh.end() - 1);
    Require(!DkshLayoutValid(shortBlob), "DKSH layout: one byte short of control + code");
    Require(!DkshPerWarpScratchBytes(shortBlob).has_value(), "DKSH layout: short blob gives no scratch");
    std::vector<uint8_t> headerOnly(dksh.begin(), dksh.begin() + 0x58);
    Require(!DkshLayoutValid(headerOnly), "DKSH layout: control section only");
    std::vector<uint8_t> tiny(dksh.begin(), dksh.begin() + 8);
    Require(!DkshLayoutValid(tiny), "DKSH layout: shorter than the header");
    std::vector<uint8_t> padded = dksh;
    padded.resize(0x100, 0);
    Require(DkshLayoutValid(padded), "DKSH layout: padding after the code is allowed");
    std::vector<uint8_t> bad = dksh;
    Put32(bad, 12, 0);
    Require(!DkshLayoutValid(bad), "DKSH layout: no code");
    bad = dksh;
    Put32(bad, 4, 0x70);
    Require(!DkshLayoutValid(bad), "DKSH layout: header larger than the control section");
    bad = dksh;
    Put32(bad, 8, 0xFFFFFFF0U);
    Require(!DkshLayoutValid(bad), "DKSH layout: control size beyond the blob (no 32-bit wrap)");
    bad = dksh;
    Put32(bad, 16, 0x10);
    Require(!DkshLayoutValid(bad), "DKSH layout: program table inside the header");
    bad = dksh;
    Put32(bad, 20, 1000);
    Require(!DkshLayoutValid(bad), "DKSH layout: implausible program count");
  }
  Require(kPerWarpScratchBytes >= 4096U && kPerWarpScratchBytes % 0x200U == 0U,
          "the queue covers the pack's shaders (multiple of 0x200)");
  Put32(dksh, 20, 0);
  Require(!DkshPerWarpScratchBytes(dksh).has_value(), "no programs is rejected");
  Put32(dksh, 20, 1);
  Put32(dksh, 16, 0x50);
  Require(!DkshPerWarpScratchBytes(dksh).has_value(), "header past the end is rejected");
  Put32(dksh, 0, 0);
  Require(!DkshPerWarpScratchBytes(dksh).has_value(), "no DKSH is rejected");
}

// p6d-p6j: the bind of the 16 vertex buffers wrote past the command block
// (deko3d 0.5.0 reserves 5 words per buffer and writes 6) and the next block
// overwrote it: "GPU rejected command list" during scene transitions.
void TestCommandGuard() {
  using namespace Fast::Deko3d;
  Require(DekoBindVtxBuffersOverrunWords(kPicaVertexAttributeCount) == 16U, "16 buffers overflow by 16 words");
  Require(kCommandGuardBytes >= 16U * 4U && kCommandGuardBytes % 4U == 0U, "the slack covers the overflow");
}

void TestProgramPick() {
  using namespace Fast::Deko3d;
  Require(PickPicaProgram(true, true, true) == PicaProgramPick::Specialized, "specialized wins over uber");
  Require(PickPicaProgram(true, true, false) == PicaProgramPick::Specialized, "specialized without uber");
  Require(PickPicaProgram(true, false, true) == PicaProgramPick::Uber, "specialized missing: uber");
  Require(PickPicaProgram(true, false, false) == PicaProgramPick::NoFragment, "no fragment at all: skips");
  Require(PickPicaProgram(false, true, true) == PicaProgramPick::NoVertex, "no vertex: skips even with fragment");
  PicaProgramPickCounters counters;
  counters.Count(PicaProgramPick::Uber);
  counters.Count(PicaProgramPick::Uber);
  counters.Count(PicaProgramPick::NoVertex);
  Require(counters.Uber == 2 && counters.NoVertex == 1 && counters.Specialized == 0, "counters per pick");
}

// Drawing regression: each text is translated/looked up in the pack only once
// per identity, also when it is missing (otherwise each draw without DKSH would redo
// the ~31 KB translation on the render thread).
void TestStageCacheResolvesOnce() {
  using namespace Fast::Deko3d;
  struct FakeShader {
    int Id;
  };
  const FakeShader shader{7};
  const FakeShader shaderB{11};
  PicaStageCache<FakeShader> cache;
  const auto present = Fast::Renderer3ds::IdentifyPicaShaderSource("void main() {}");
  const auto absent = Fast::Renderer3ds::IdentifyPicaShaderSource("void main() { discard; }");
  int calls = 0;
  for (int draw = 0; draw < 5; ++draw) {
    Require(cache.Get(present, [&] { ++calls; return &shader; }) == &shader, "finds the shader");
    Require(cache.Get(absent, [&]() -> const FakeShader* { ++calls; return nullptr; }) == nullptr,
            "missing stays missing");
  }
  Require(calls == 2 && cache.Resolutions() == 2 && cache.Size() == 2, "one resolution per identity");
  // Force an L1 slot collision (same Id low/mid bits, different Id upper bits) and verify both
  // entries stay cached in the backing map without re-resolving or aliasing each other.
  Fast::Renderer3ds::PicaShaderSourceIdentity collided = present;
  collided.Id ^= (1ULL << 32U);
  for (int draw = 0; draw < 4; ++draw) {
    const auto a = cache.GetEntry(present, [&]() -> PicaStageEntry<FakeShader> {
      ++calls;
      return {&shaderB, 999U};
    });
    const auto b = cache.GetEntry(collided, [&]() -> PicaStageEntry<FakeShader> {
      ++calls;
      return {&shaderB, 512U};
    });
    Require(a.Shader == &shader && a.UsedUniformBytes == static_cast<size_t>(-1),
            "L1 collision preserves the original entry");
    Require(b.Shader == &shaderB && b.UsedUniformBytes == 512U,
            "L1 collision returns the collided entry");
  }
  Require(calls == 3 && cache.Resolutions() == 3 && cache.Size() == 3,
          "L1 collision resolves the new identity once");
  cache.Clear();
  Require(cache.Size() == 0, "Clear empties");
  const auto trimmed = cache.GetEntry(present, [&]() -> PicaStageEntry<FakeShader> {
    ++calls;
    return {&shaderB, 384U};
  });
  Require(calls == 4 && trimmed.Shader == &shaderB && trimmed.UsedUniformBytes == 384U,
          "Clear invalidates L1 and stores a new uniform prefix per stage");
}

// Package 4: the same rules as the GL backend (ToPicaGlWrap, PicaGlMinFilter,
// LOD range) so that deko3d samples the same way.
void TestSamplerAndTextureKeys() {
  using namespace Fast::Deko3d;
  Require(MapPicaWrap(0) == PicaWrap::ClampToEdge, "wrap 0 = clamp to edge");
  Require(MapPicaWrap(1) == PicaWrap::ClampToBorder && MapPicaWrap(5) == PicaWrap::ClampToBorder,
          "wrap 1/5 = clamp to border");
  Require(MapPicaWrap(2) == PicaWrap::Repeat && MapPicaWrap(6) == PicaWrap::Repeat &&
              MapPicaWrap(7) == PicaWrap::Repeat, "wrap 2/6/7 = repeat");
  Require(MapPicaWrap(3) == PicaWrap::MirroredRepeat, "wrap 3 = mirrored");
  Require(MapPicaWrap(4) == PicaWrap::Unsupported && MapPicaWrap(9) == PicaWrap::Unsupported,
          "asymmetric/invalid = unsupported");
  {
    const auto border = DecodePicaBorderColor(0x804020FFU);
    Require(border[0] == 1.0F && border[1] == 32.0F / 255.0F &&
                border[2] == 64.0F / 255.0F && border[3] == 128.0F / 255.0F,
            "DecodePicaBorderColor unpacks RGBA8 with R in bits 0..7 and A in bits 24..31");
  }
  Fast::Renderer3ds::PicaTextureView view;
  view.Width = 128;
  view.Height = 64;
  view.MinLinear = true;
  view.MagLinear = true;
  view.MipLinear = true;
  view.MinMipLevel = 9;
  view.MaxMipLevel = 7;
  view.NativeWrapS = 2;
  view.NativeWrapT = 3;
  view.LodBiasRaw = -128;
  auto key = MakePicaSamplerKey(view, 4);
  Require(key.Mip == PicaMipFilter::Linear, "linear mip with a chain");
  Require(key.MaxLevel == 3, "MAX_LEVEL limited to the uploaded chain (min(7, 4-1))");
  Require(key.MinLevel == 3, "BASE_LEVEL does not go past MAX_LEVEL");
  Require(key.WrapS == PicaWrap::Repeat && key.WrapT == PicaWrap::MirroredRepeat && key.LodBiasRaw == -128,
          "wrap and bias");
  Require(MakePicaSamplerKey(view, 1).Mip == PicaMipFilter::None, "no mip: mip filter off");
  auto nearestUi = view;
  nearestUi.MinLinear = false;
  nearestUi.MagLinear = false;
  const auto sameSizePack = MakePicaReplacementSamplerKey(nearestUi, 128, 64);
  Require(!sameSizePack.MinLinear && !sameSizePack.MagLinear && sameSizePack.Mip == PicaMipFilter::None,
          "1:1 replacement preserves Nearest");
  const auto hdPack = MakePicaReplacementSamplerKey(nearestUi, 512, 256);
  Require(hdPack.MinLinear && hdPack.MagLinear && hdPack.Mip == PicaMipFilter::None,
          "HD replacement promotes Nearest to Linear");
  auto blurred = nearestUi;
  blurred.LodBiasRaw = 256;
  const auto hdPackMips = MakePicaReplacementSamplerKey(blurred, 512, 256, 6);
  Require(hdPackMips.MinLinear && hdPackMips.MagLinear && hdPackMips.Mip == PicaMipFilter::Linear &&
              hdPackMips.MinLevel == 0 && hdPackMips.MaxLevel == 5 && hdPackMips.LodBiasRaw == 0,
          "HD replacement with mip chain enables linear mip filtering and clamps positive LOD bias");
  PicaSamplerKeyHash samplerHash;
  Require(samplerHash(key) == samplerHash(MakePicaSamplerKey(view, 4)), "stable hash");
  const auto textureKey = MakePicaTextureKey(view, 0x1234);
  auto other = view;
  other.NativeWrapS = 0;
  Require(!(textureKey == MakePicaTextureKey(other, 0x1234)), "sampler state is part of the key (as in GL)");
  {
    auto mutate = [&](auto&& fn, const char* what) {
      PicaTextureKey k = textureKey;
      fn(k);
      Require(!(textureKey == k) && !(k == textureKey), what);
    };
    mutate([](PicaTextureKey& k) { k.ContentHash ^= 1U; }, "PicaTextureKey ContentHash mismatch");
    mutate([](PicaTextureKey& k) { k.PhysicalAddress ^= 0x10U; }, "PicaTextureKey PhysicalAddress mismatch");
    mutate([](PicaTextureKey& k) { k.Width ^= 1U; }, "PicaTextureKey Width mismatch");
    mutate([](PicaTextureKey& k) { k.Height ^= 1U; }, "PicaTextureKey Height mismatch");
    mutate([](PicaTextureKey& k) { k.Format ^= 1U; }, "PicaTextureKey Format mismatch");
    mutate([](PicaTextureKey& k) { k.Type ^= 1U; }, "PicaTextureKey Type mismatch");
    mutate([](PicaTextureKey& k) { k.WrapS ^= 1U; }, "PicaTextureKey WrapS mismatch");
    mutate([](PicaTextureKey& k) { k.WrapT ^= 1U; }, "PicaTextureKey WrapT mismatch");
    mutate([](PicaTextureKey& k) { k.MinLinear = !k.MinLinear; }, "PicaTextureKey MinLinear mismatch");
    mutate([](PicaTextureKey& k) { k.MagLinear = !k.MagLinear; }, "PicaTextureKey MagLinear mismatch");
    mutate([](PicaTextureKey& k) { k.MipLinear = !k.MipLinear; }, "PicaTextureKey MipLinear mismatch");
    mutate([](PicaTextureKey& k) { k.LodBiasRaw = static_cast<int16_t>(k.LodBiasRaw + 1); },
           "PicaTextureKey LodBiasRaw mismatch");
    mutate([](PicaTextureKey& k) { k.MinMipLevel ^= 1U; }, "PicaTextureKey MinMipLevel mismatch");
    mutate([](PicaTextureKey& k) { k.MaxMipLevel ^= 1U; }, "PicaTextureKey MaxMipLevel mismatch");
    mutate([](PicaTextureKey& k) { k.BorderColor ^= 0x01020304U; }, "PicaTextureKey BorderColor mismatch");
    Require(textureKey == MakePicaTextureKey(view, 0x1234), "PicaTextureKey exact match");
  }
  {
    // BorderColor is normalized to 0 when neither axis uses ClampToBorder,
    // and preserved in both sampler and texture keys when either axis does.
    auto nonBorder = view;
    nonBorder.BorderColor = 0x11223344U;
    Require(MakePicaSamplerKey(nonBorder, 4) == key && MakePicaSamplerKey(nonBorder, 4).BorderColor == 0U,
            "non-border wrap ignores BorderColor in PicaSamplerKey");
    Require(MakePicaTextureKey(nonBorder, 0x1234) == textureKey &&
                MakePicaTextureKey(nonBorder, 0x1234).BorderColor == 0U,
            "non-border wrap ignores BorderColor in PicaTextureKey");
    auto borderA = view;
    borderA.NativeWrapS = 1U;
    borderA.BorderColor = 0xFF0000FFU;
    auto borderB = borderA;
    borderB.BorderColor = 0x00FF00FFU;
    const auto sampA = MakePicaSamplerKey(borderA, 4);
    const auto sampB = MakePicaSamplerKey(borderB, 4);
    Require(sampA.WrapS == PicaWrap::ClampToBorder && sampA.BorderColor == 0xFF0000FFU &&
                !(sampA == sampB) && samplerHash(sampA) != samplerHash(sampB),
            "ClampToBorder keeps distinct BorderColor in PicaSamplerKey");
    const auto texA = MakePicaTextureKey(borderA, 0x1234);
    const auto texB = MakePicaTextureKey(borderB, 0x1234);
    Require(texA.BorderColor == 0xFF0000FFU && !(texA == texB),
            "ClampToBorder keeps distinct BorderColor in PicaTextureKey");
    // Ensure 3-bit WrapS/WrapT packing in PicaSamplerKeyHash keeps Unsupported distinct from ClampToEdge.
    auto unsup = view;
    unsup.NativeWrapS = 4U;
    auto edge = view;
    edge.NativeWrapS = 0U;
    Require(!(MakePicaSamplerKey(unsup, 4) == MakePicaSamplerKey(edge, 4)) &&
                samplerHash(MakePicaSamplerKey(unsup, 4)) != samplerHash(MakePicaSamplerKey(edge, 4)),
            "3-bit PicaWrap encoding keeps Unsupported distinct from ClampToEdge in hash");
  }
  PicaTextureKeyHash textureHash;
  Require(textureHash(textureKey) == textureHash(MakePicaTextureKey(view, 0x1234)), "stable texture hash");
  auto movedSampler = view;
  movedSampler.PhysicalAddress = 0x20123400U;
  movedSampler.NativeWrapS = 0;
  movedSampler.NativeWrapT = 0;
  movedSampler.MinLinear = false;
  movedSampler.MagLinear = false;
  movedSampler.MipLinear = false;
  movedSampler.LodBiasRaw = 64;
  const auto imgKey = MakePicaImageKey(view, 0x1234, 4U, key.MinLevel, key.MaxLevel);
  const auto imgKeyOther = MakePicaImageKey(movedSampler, 0x1234, 4U, key.MinLevel, key.MaxLevel);
  PicaImageKeyHash imageHash;
  Require(imgKey == imgKeyOther && imageHash(imgKey) == imageHash(imgKeyOther),
          "same content with another sampler or physical address shares the same DkImage");
  Require(!(imgKey == MakePicaImageKey(view, 0x1234, 4U, 0U, 3U)), "different mip view = different image key");
  Require(!(imgKey == MakePicaReplacementImageKey(view, 0x1234)), "texture pack replacement has its own key");
  Require(ClassifyPicaTexture(view) == PicaTextureUse::Color, "type 0 = color");
  view.NativeType = 2;
  Require(ClassifyPicaTexture(view) == PicaTextureUse::Shadow2D, "type 2 in slot 0 = Shadow2D");
  view.Slot = 1;
  Require(ClassifyPicaTexture(view) == PicaTextureUse::Unsupported, "type 2 outside slot 0 = rejected");
  view.Slot = 0;
  view.NativeType = 3;
  Require(ClassifyPicaTexture(view) == PicaTextureUse::Color, "type 3 in slot 0 = color");
  for (uint8_t disabledType : {uint8_t{5}, uint8_t{6}, uint8_t{7}}) {
    view.Slot = 0;
    view.NativeType = disabledType;
    Require(ClassifyPicaTexture(view) == PicaTextureUse::Disabled, "types 5..7 in slot 0 = disabled");
  }
  view.Slot = 1;
  view.NativeType = 5;
  Require(ClassifyPicaTexture(view) == PicaTextureUse::Unsupported, "type 5 outside slot 0 = rejected");
}

void TestMipPlanAndSlots() {
  using namespace Fast::Deko3d;
  std::array<PicaMipPlan, kMaxPicaMipLevels> mips{};
  const uint32_t total = PlanPicaRgba8Mips(64, 32, 3, 256, mips);
  Require(mips[0].Bytes == 64 * 32 * 4 && mips[0].Offset == 0, "level 0");
  Require(mips[1].Width == 32 && mips[1].Height == 16 && mips[1].Offset == 8192, "level 1 aligned");
  Require(mips[2].Width == 16 && mips[2].Height == 8 && mips[2].Offset == 8192 + 2048, "level 2");
  Require(total == 8192 + 2048 + 512, "chain total");
  Require(PlanPicaRgba8Mips(0, 8, 1, 256, mips) == 0 && PlanPicaRgba8Mips(8, 8, 17, 256, mips) == 0,
          "empty/too long chain = 0");
  DescriptorSlots<4> slots(2);
  Require(slots.Allocate() == 2 && slots.Allocate() == 3, "reserved slots skipped");
  Require(slots.Allocate() == 4, "full returns the capacity");
  slots.Free(2);
  Require(slots.Live() == 3 && slots.Allocate() == 2, "free slot reused");
  slots.Free(9);
  Require(slots.Live() == 4, "out-of-range slot ignored");
}

void TestTileHeight() {
  using namespace Fast::Deko3d;
  // 8 rows: deko3d keeps two GOBs but sizes one; the custom value is one.
  Require(PicaDekoDefaultTileHeightShift(8) == 1U && PicaDekoTileHeightShift(8) == 0U, "8 rows: one GOB");
  Require(PicaDekoTileHeightShift(6) == 0U && PicaDekoTileHeightShift(7) == 0U, "6 and 7 rows: one GOB");
  // Only heights 6 to 8 differ from deko3d's own choice.
  for (uint32_t height = 1U; height <= 4096U; ++height) {
    const bool differs = PicaDekoTileHeightShift(height) != PicaDekoDefaultTileHeightShift(height);
    Require(differs == (height >= 6U && height <= 8U), "only heights 6 to 8 change");
  }
  Require(PicaDekoTileHeightShift(16) == 1U && PicaDekoTileHeightShift(32) == 2U &&
              PicaDekoTileHeightShift(256) == 4U,
          "larger heights keep deko3d's block");
}

void TestVertexPlan() {
  using namespace Fast::Deko3d;
  using Fast::Renderer3ds::PicaVertexAttributeView;
  using Fast::Renderer3ds::PicaVertexBindingView;
  using Fast::Renderer3ds::PicaVertexFormat;
  const std::vector<uint8_t> a(36, 1), b(10, 2);
  const PicaVertexBindingView bindings[] = {{0, 12, false, a}, {3, 2, false, b}};
  const PicaVertexAttributeView attributes[] = {{0, 0, PicaVertexFormat::Float, 3, 0},
                                                {5, 3, PicaVertexFormat::SignedShort, 1, 0}};
  PicaVertexPlan plan;
  Require(PlanPicaVertices(bindings, attributes, plan), "valid plan");
  Require(plan.BindingOffset[0] == 0 && plan.BindingOffset[3] == 48 && plan.StreamBytes == 58,
          "bindings aligned to 16 in a single block");
  Require(plan.Attributes[0].Kind == PicaAttributeKind::Float && plan.Attributes[0].Components == 3,
          "position float x3");
  Require(plan.Attributes[5].Kind == PicaAttributeKind::SignedShort && plan.Attributes[5].Binding == 3,
          "attribute 5 in binding 3");
  // Drawing regression: a missing attribute reads (0,0,0,1) like a disabled GL array.
  Require(plan.Attributes[1].Kind == PicaAttributeKind::Constant &&
              plan.Attributes[1].Binding == kPicaConstantVertexBinding, "missing = constant buffer");
  Require(plan.AttributeMask == 0x21 && plan.BindingMask == 0x9, "masks");
  Require(plan.CompactConstantBinding == 4 && plan.ActiveBufferCount == 5,
          "compact constant slot right after the highest binding used");
  const PicaVertexBindingView singleBinding[] = {{0, 12, false, a}};
  const PicaVertexAttributeView singleAttr[] = {{0, 0, PicaVertexFormat::Float, 3, 0}};
  PicaVertexPlan compactPlan;
  Require(PlanPicaVertices(singleBinding, singleAttr, compactPlan) && compactPlan.CompactConstantBinding == 1 &&
              compactPlan.ActiveBufferCount == 2,
          "a single binding binds only 2 VBO slots instead of 16");
  const PicaVertexAttributeView orphan[] = {{2, 7, PicaVertexFormat::Float, 4, 0}};
  Require(!PlanPicaVertices(bindings, orphan, plan) && plan.Error != nullptr, "attribute without binding is rejected");
  const PicaVertexBindingView reserved[] = {{15, 4, false, a}};
  Require(!PlanPicaVertices(reserved, {}, plan), "binding 15 belongs to the constant buffer");
  const PicaVertexAttributeView five[] = {{0, 0, PicaVertexFormat::Float, 5, 0}};
  Require(!PlanPicaVertices(bindings, five, plan), "5 components is rejected");
  Require(PicaUniformBindBytes(1) == 256 && PicaUniformBindBytes(256) == 256 && PicaUniformBindBytes(6112) == 6144 &&
              PicaUniformBindBytes(1 << 20) == 0x10000, "UBO size aligned and limited to 64 KiB");
}

void TestSlabPool() {
  using namespace Fast::Deko3d;
  SlabPool pool(4096U);
  Require(!pool.TryAllocate(512U, 256U).Valid(), "no slab returns invalid");
  Require(pool.AddSlab() == 0U && pool.SlabCount() == 1U, "creates the first slab");
  const auto a = pool.TryAllocate(500U, 256U);
  const auto b = pool.TryAllocate(1024U, 512U);
  const auto c = pool.TryAllocate(2048U, 256U);
  Require(a.Valid() && a.Offset == 0U && b.Valid() && b.Offset == 512U && c.Valid() && c.Offset == 1536U,
          "sub-allocates with alignment");
  Require(pool.LiveBytes() == 500U + 1024U + 2048U, "live bytes summed");
  // Free out of order (b, c, a) must coalesce the entire 4096-byte slab back into one block.
  pool.Free(b);
  pool.Free(c);
  pool.Free(a);
  Require(pool.LiveBytes() == 0U, "everything returned");
  const auto whole = pool.TryAllocate(4096U, 4096U);
  Require(whole.Valid() && whole.SlabIndex == 0U && whole.Offset == 0U, "neighboring blocks coalesce completely");
  Require(!pool.TryAllocate(64U, 64U).Valid(), "slab full");
  Require(pool.AddSlab() == 1U, "second slab");
  const auto second = pool.TryAllocate(64U, 64U);
  Require(second.Valid() && second.SlabIndex == 1U && second.Offset == 0U, "allocates in the second slab");
  Require(pool.ActiveSlabCount() == 2U, "two active slabs");
  Require(!pool.IsSlabEmpty(0U) && !pool.IsSlabEmpty(1U), "allocated slabs are not empty");
  Require(!pool.ReclaimEmptySlab(0U), "cannot reclaim non-empty slab");
  pool.Free(whole);
  Require(pool.IsSlabEmpty(0U) && !pool.IsSlabEmpty(1U), "freed slab 0 is empty while slab 1 stays live");
  Require(pool.ReclaimEmptySlab(0U), "reclaims empty slab 0");
  Require(!pool.IsSlabActive(0U) && pool.IsSlabActive(1U) && pool.ActiveSlabCount() == 1U,
          "reclaimed slab marked inactive without shifting live slab 1 index");
  // Re-adding a slab reuses the inactive slot 0.
  Require(pool.AddSlab() == 0U && pool.ActiveSlabCount() == 2U && pool.IsSlabActive(0U),
          "AddSlab reuses reclaimed slot 0");
  const auto reused = pool.TryAllocate(256U, 256U);
  Require(reused.Valid() && reused.SlabIndex == 0U && reused.Offset == 0U, "allocates in reused slab 0");
  pool.Free(second);
  pool.Free(reused);
  Require(pool.LiveBytes() == 0U && pool.IsSlabEmpty(0U) && pool.IsSlabEmpty(1U), "all reclaimed and freed");
}

} // namespace

// Off the Switch the selection is constant (gfx_deko3d_selection.cpp is not
// linked into this test).
namespace Fast {
bool Deko3dRendererSelected() { return false; }
} // namespace Fast

// ---- package 5: targets, state, transfer, scanout ----

void TestPipelineEnums() {
  using namespace Fast::Deko3d;
  using C = Fast::Renderer3ds::PicaCompareFunction;
  // Values from deko3d.h (DkCompareOp_*): Never=1 ... Always=8.
  Require(DekoCompareOp(C::Never) == 1 && DekoCompareOp(C::Less) == 2 && DekoCompareOp(C::Equal) == 3 &&
              DekoCompareOp(C::LessOrEqual) == 4 && DekoCompareOp(C::Greater) == 5 &&
              DekoCompareOp(C::NotEqual) == 6 && DekoCompareOp(C::GreaterOrEqual) == 7 &&
              DekoCompareOp(C::Always) == 8,
          "comparisons at the DkCompareOp values");
  using L = Fast::Renderer3ds::PicaLogicOperation;
  // The PICA order is not the GL/deko3d order: Set (PICA 4) is DkLogicOp_Set 15.
  Require(DekoLogicOp(L::Copy) == kDekoLogicOpCopy && DekoLogicOp(L::Set) == 15 && DekoLogicOp(L::Xor) == 6 &&
              DekoLogicOp(L::Invert) == 10 && DekoLogicOp(L::NoOp) == 5 && DekoLogicOp(L::Nand) == 14 &&
              DekoLogicOp(L::CopyInverted) == 12 && DekoLogicOp(L::AndInverted) == 4,
          "PICA logic operation -> DkLogicOp");
  using F = Fast::Renderer3ds::NativeBlendFactor;
  Require(DekoBlendFactor(F::DestColor) == 9 && DekoBlendFactor(F::SourceAlpha) == 5 &&
              DekoBlendFactor(F::OneMinusConstantAlpha) == (4 | 0x20) && DekoBlendFactor(F::SourceAlphaSaturate) == 11,
          "blend factors at the DkBlendFactor values");
  using T = Fast::Renderer3ds::PicaTopology;
  Require(DekoPrimitive(T::TriangleList) == 4 && DekoPrimitive(T::GeometryShader) == 4 &&
              DekoPrimitive(T::TriangleStrip) == 5 && DekoPrimitive(T::TriangleFan) == 6,
          "topologies as in GL");

  Fast::Renderer3ds::NativeBlendState blend;
  blend.Enabled = true;
  blend.EquationRgb = Fast::Renderer3ds::NativeBlendEquation::Add;
  blend.EquationAlpha = Fast::Renderer3ds::NativeBlendEquation::Add;
  blend.SourceRgb = Fast::Renderer3ds::NativeBlendFactor::One;
  blend.DestRgb = Fast::Renderer3ds::NativeBlendFactor::Zero;
  blend.SourceAlpha = Fast::Renderer3ds::NativeBlendFactor::One;
  blend.DestAlpha = Fast::Renderer3ds::NativeBlendFactor::Zero;
  const auto identity = PlanPicaOutputMerger(blend, L::Copy, 0xFU);
  Require(!identity.BlendEnable && identity.ColorMask == 0xFU && identity.LogicOp == kDekoLogicOpCopy,
          "identity blend (One, Zero) becomes a direct write");
  blend.SourceRgb = Fast::Renderer3ds::NativeBlendFactor::Zero;
  blend.DestRgb = Fast::Renderer3ds::NativeBlendFactor::One;
  blend.SourceAlpha = Fast::Renderer3ds::NativeBlendFactor::Zero;
  blend.DestAlpha = Fast::Renderer3ds::NativeBlendFactor::One;
  const auto keeps = PlanPicaOutputMerger(blend, L::Copy, 0xFU);
  Require(!keeps.BlendEnable && keeps.ColorMask == 0U, "blend (Zero, One) turns off the color mask");
  {
    // Alpha-zero fragments keep the destination only for the alpha-blend
    // and alpha-additive forms.
    using F = Fast::Renderer3ds::NativeBlendFactor;
    Fast::Renderer3ds::NativeBlendState alpha;
    alpha.Enabled = true;
    alpha.SourceRgb = F::SourceAlpha;
    alpha.DestRgb = F::OneMinusSourceAlpha;
    alpha.SourceAlpha = F::SourceAlpha;
    alpha.DestAlpha = F::OneMinusSourceAlpha;
    Require(PlanPicaOutputMerger(alpha, L::Copy, 0xFU).AlphaZeroKeepsDestination, "alpha blend: alpha 0 keeps the target");
    alpha.DestRgb = F::One;
    alpha.DestAlpha = F::One;
    Require(PlanPicaOutputMerger(alpha, L::Copy, 0xFU).AlphaZeroKeepsDestination, "additive by alpha: alpha 0 keeps the target");
    alpha.DestAlpha = F::Zero;
    Require(!PlanPicaOutputMerger(alpha, L::Copy, 0xFU).AlphaZeroKeepsDestination, "destination alpha would be cleared");
    Require(PlanPicaOutputMerger(alpha, L::Copy, 0x7U).AlphaZeroKeepsDestination, "alpha channel not written");
    alpha.DestAlpha = F::One;
    alpha.SourceRgb = F::One;
    Require(!PlanPicaOutputMerger(alpha, L::Copy, 0xFU).AlphaZeroKeepsDestination, "plain additive adds colour at alpha 0");
    alpha.SourceRgb = F::SourceAlpha;
    alpha.DestRgb = F::Zero;
    Require(!PlanPicaOutputMerger(alpha, L::Copy, 0xFU).AlphaZeroKeepsDestination, "destination colour would be cleared");
    alpha.DestRgb = F::One;
    alpha.EquationRgb = Fast::Renderer3ds::NativeBlendEquation::Subtract;
    Require(!PlanPicaOutputMerger(alpha, L::Copy, 0xFU).AlphaZeroKeepsDestination, "only the Add equation");
    alpha.EquationRgb = Fast::Renderer3ds::NativeBlendEquation::ReverseSubtract;
    Require(!PlanPicaOutputMerger(alpha, L::Copy, 0xFU).AlphaZeroKeepsDestination, "ReverseSubtract rejected");
    alpha.EquationRgb = Fast::Renderer3ds::NativeBlendEquation::Min;
    Require(!PlanPicaOutputMerger(alpha, L::Copy, 0xFU).AlphaZeroKeepsDestination, "Min equation rejected");
    alpha.EquationRgb = Fast::Renderer3ds::NativeBlendEquation::Max;
    Require(!PlanPicaOutputMerger(alpha, L::Copy, 0xFU).AlphaZeroKeepsDestination, "Max equation rejected");
    alpha.EquationRgb = Fast::Renderer3ds::NativeBlendEquation::Add;
    alpha.EquationAlpha = Fast::Renderer3ds::NativeBlendEquation::Subtract;
    Require(!PlanPicaOutputMerger(alpha, L::Copy, 0xFU).AlphaZeroKeepsDestination, "alpha Subtract rejected");
    alpha.EquationAlpha = Fast::Renderer3ds::NativeBlendEquation::Add;
    alpha.DestRgb = F::DestColor;
    Require(!PlanPicaOutputMerger(alpha, L::Copy, 0xFU).AlphaZeroKeepsDestination, "DestColor does not preserve dst");
    alpha.DestRgb = F::OneMinusSourceAlpha;
    alpha.DestAlpha = F::OneMinusDestAlpha;
    Require(!PlanPicaOutputMerger(alpha, L::Copy, 0xFU).AlphaZeroKeepsDestination,
            "OneMinusDestAlpha does not preserve dst alpha");
    alpha.DestAlpha = F::OneMinusSourceAlpha;
    alpha.SourceAlpha = F::One;
    Require(PlanPicaOutputMerger(alpha, L::Copy, 0xFU).AlphaZeroKeepsDestination,
            "src_a=0 multiplied by One still yields 0 + dst_a");
    alpha.SourceAlpha = F::ConstantAlpha;
    Require(PlanPicaOutputMerger(alpha, L::Copy, 0xFU).AlphaZeroKeepsDestination,
            "src_a=0 multiplied by ConstantAlpha still yields 0 + dst_a");
    Require(!PlanPicaOutputMerger(alpha, L::Copy, 0x0U).AlphaZeroKeepsDestination,
            "zero color mask skips blend and alpha-zero drop");
  }
  blend.SourceRgb = Fast::Renderer3ds::NativeBlendFactor::ConstantAlpha;
  const auto constantBlend = PlanPicaOutputMerger(blend, L::Copy, 0xFU);
  Require(constantBlend.BlendEnable && constantBlend.UsesConstantColor, "detects use of the constant color");
  blend.Enabled = false;
  const auto noop = PlanPicaOutputMerger(blend, L::NoOp, 0xFU);
  Require(!noop.BlendEnable && noop.ColorMask == 0U && noop.LogicOp == kDekoLogicOpCopy,
          "LogicOp::NoOp turns off the color mask");
}

void TestCullPlan() {
  using namespace Fast::Deko3d;
  using M = Fast::Renderer3ds::NativeCullMode;
  Require(!PlanPicaCull(M::KeepAll, false, false).Enabled, "KeepAll without cull");
  // Origin at the top (like Vulkan): the face winding is inverted relative to GL.
  const auto ccw = PlanPicaCull(M::KeepCounterClockwise, false, false);
  Require(ccw.Enabled && !ccw.CullFront && !ccw.FrontCcw, "KeepCCW -> front CW, cull back");
  const auto cw = PlanPicaCull(M::KeepClockwise, true, false);
  Require(cw.Enabled && cw.CullFront && cw.FrontCcw, "inverted framebuffer culls the front");
  Require(PlanPicaCull(M::KeepCounterClockwise, false, true).FrontCcw, "config/deko3d_cull_invert goes back to GL");
}

void TestTargetsAndRects() {
  using namespace Fast::Deko3d;
  Require(kTopScreenPhysicalWidth == Fast::Sm3dl::kNativeTopScreenPhysicalWidth &&
              kTopScreenPhysicalHeight == Fast::Sm3dl::kNativeTopScreenPhysicalHeight,
          "top screen = the GL one");
  const auto top = PlanPicaTargetExtent(480, 400, 2.0F, 1.0666F, 480, 400);
  Require(top.Width == 960 && top.Wide && top.Height == 853 && top.ScaleY > 2.13F, "top target widened");
  const auto bottom = PlanPicaTargetExtent(320, 240, 2.0F, 1.0666F, 480, 400);
  Require(bottom.Width == 640 && bottom.Height == 480 && !bottom.Wide, "other targets are not widened");
  Require(!PlanPicaTargetExtent(480, 400, 3.0F, 1.0F, 480, 400).Wide, "widescreen off");
  // Small auxiliary offscreen targets (<= 128x128, e.g. dynamic shadow maps)
  // are capped at 2.0x so docked 4.5x does not burn 20.25x fillrate/VRAM.
  const auto shadowDocked = PlanPicaTargetExtent(128, 128, 4.5F, 1.0666F, 480, 400);
  Require(shadowDocked.Width == 256 && shadowDocked.Height == 256 &&
              shadowDocked.Scale == 2.0F && shadowDocked.ScaleY == 2.0F && !shadowDocked.Wide,
          "small offscreen target capped at 2x");
  const auto shadowLow = PlanPicaTargetExtent(128, 128, 1.5F, 1.0666F, 480, 400);
  Require(shadowLow.Width == 192 && shadowLow.Height == 192 && shadowLow.Scale == 1.5F,
          "small offscreen target keeps lower scale");
  Require(ScaledEdge(7, 1.5F) == 11 && ScaledExtent(0, 2.0F) == 0 && ScaledExtent(1, 0.1F) == 1,
          "edges equal to those of PicaGlScale");
  const PicaRect viewport = PlanPicaViewport(10.7F, 0.0F, 240.9F, 400.0F, 2.0F);
  Require(viewport == PicaRect{20, 0, 480, 800}, "viewport truncates and scales both edges");
  Require(PlanPicaScissor(3, 5, 6, 14, 6, 2.0F, 960, 800) == PicaRect{10, 12, 20, 2}, "inclusive scissor");
  Require(PlanPicaScissor(0, 5, 6, 14, 6, 2.0F, 960, 800) == PicaRect{0, 0, 960, 800}, "no scissor = target");
  Require(PlanPicaScissor(3, 9, 0, 3, 0, 1.0F, 64, 64).Width == 0, "inverted scissor is empty");
  Require(ClipPicaRect({-4, 10, 20, 100}, 64, 64) == PicaRect{0, 10, 16, 54}, "clipped to the target");
  Require(ClipPicaRect({70, 0, 5, 5}, 64, 64) == PicaRect{}, "outside the target = empty");
  PicaTargetKey a{1, 0x18000000, 0x18100000, 240, 400, 0, 3};
  PicaTargetKey b = a;
  Require(a == b && PicaTargetKeyHash{}(a) == PicaTargetKeyHash{}(b), "equal key");
  b.DepthFormat = 2;
  Require(!(a == b), "depth format makes a difference");
  // Independent colour/depth target keys: switching DepthAddress while keeping
  // ColorAddress shares the colour surface; switching ColorAddress while keeping
  // DepthAddress shares the depth surface; DepthAddress == 0 keeps a private
  // depth surface per ColorAddress.
  Fast::Renderer3ds::PicaDrawView sceneDraw{};
  sceneDraw.RenderTargetNamespace = 2;
  sceneDraw.FramebufferColorPhysicalAddress = 0x18080000;
  sceneDraw.FramebufferDepthPhysicalAddress = 0x18380000;
  sceneDraw.FramebufferWidth = 256;
  sceneDraw.FramebufferHeight = 512;
  sceneDraw.FramebufferColorFormat = 0;
  sceneDraw.FramebufferDepthFormat = 3;
  Fast::Renderer3ds::PicaDrawView hudDraw = sceneDraw;
  hudDraw.FramebufferDepthPhysicalAddress = 0x18300000;
  Require(MakePicaColorTargetKey(sceneDraw) == MakePicaColorTargetKey(hudDraw) &&
              PicaColorTargetKeyHash{}(MakePicaColorTargetKey(sceneDraw)) ==
                  PicaColorTargetKeyHash{}(MakePicaColorTargetKey(hudDraw)),
          "colour key is independent of depth address");
  Require(!(MakePicaDepthTargetKey(sceneDraw) == MakePicaDepthTargetKey(hudDraw)),
          "distinct depth addresses produce distinct depth keys");
  Fast::Renderer3ds::PicaDrawView sharedDepthDraw = sceneDraw;
  sharedDepthDraw.FramebufferColorPhysicalAddress = 0x18180000;
  Require(!(MakePicaColorTargetKey(sceneDraw) == MakePicaColorTargetKey(sharedDepthDraw)),
          "distinct colour addresses produce distinct colour keys");
  Require(MakePicaDepthTargetKey(sceneDraw) == MakePicaDepthTargetKey(sharedDepthDraw) &&
              PicaDepthTargetKeyHash{}(MakePicaDepthTargetKey(sceneDraw)) ==
                  PicaDepthTargetKeyHash{}(MakePicaDepthTargetKey(sharedDepthDraw)),
          "depth key is independent of colour address when DepthAddress != 0");
  Fast::Renderer3ds::PicaDrawView noDepthA = sceneDraw;
  noDepthA.FramebufferDepthPhysicalAddress = 0;
  Fast::Renderer3ds::PicaDrawView noDepthB = sharedDepthDraw;
  noDepthB.FramebufferDepthPhysicalAddress = 0;
  Require(!(MakePicaDepthTargetKey(noDepthA) == MakePicaDepthTargetKey(noDepthB)),
          "DepthAddress == 0 isolates depth surfaces by FallbackColorAddress");
}

void TestFills() {
  using namespace Fast::Deko3d;
  Fast::Renderer3ds::PicaMemoryFillView fill;
  fill.RenderTargetNamespace = 1;
  fill.StartPhysicalAddress = 0x1000;
  fill.EndPhysicalAddress = 0x1000 + 240 * 400 * 4;
  fill.Value = 0x11223344;
  fill.Control = 1U | (1U << 9U); // 32 bits
  const PicaTargetKey key{1, 0x1000, 0, 240, 400, 0, 0};
  const auto coverage = PicaFillCovers(fill, key);
  Require(coverage.Color && !coverage.Depth, "fill covers the color; no depth (address 0)");
  const auto color = DecodePicaClearColor(fill, 0);
  Require(color[0] == 0x11 / 255.0F && color[3] == 0x44 / 255.0F, "RGBA8 of the fill (byte 3 = R)");
  PicaTargetKey shortKey = key;
  shortKey.Height = 401;
  Require(!PicaFillCovers(fill, shortKey).Color, "fill smaller than the target does not clear");
  Fast::Renderer3ds::PicaMemoryFillView depth;
  depth.Value = 0x00FFFFFF;
  depth.Control = 1U | (1U << 9U);
  const auto [d, s] = DecodePicaClearDepthStencil(depth, 3);
  Require(d == 1.0F && s == 0, "D24S8 1.0 / stencil 0");
  const PicaColorTargetKey colorKey{1, 0x1000, 240, 400, 0};
  const PicaDepthTargetKey depthKey{1, 0x100000, 0, 240, 400, 3};
  const PicaDepthTargetKey zeroDepthKey{1, 0, 0x1000, 240, 400, 3};
  Require(PicaFillCoversColor(fill, colorKey), "decoupled colour fill check covers matching colour surface");
  Require(!PicaFillCoversDepth(fill, depthKey), "colour fill does not cover disjoint depth surface");
  Require(!PicaFillCoversDepth(fill, zeroDepthKey), "DepthAddress == 0 is never covered by a memory fill");
  depth.RenderTargetNamespace = 1;
  depth.StartPhysicalAddress = 0x100000;
  depth.EndPhysicalAddress = 0x100000 + 240 * 400 * 4;
  Require(PicaFillCoversDepth(depth, depthKey), "decoupled depth fill check covers matching depth surface");
  Require(!PicaFillCoversColor(depth, colorKey), "depth fill does not cover disjoint colour surface");
}

void TestTransferAndScanout() {
  using namespace Fast::Deko3d;
  Fast::Renderer3ds::PicaDisplayTransferView transfer;
  transfer.InputPhysicalAddress = 0x1000;
  transfer.OutputPhysicalAddress = 0x2000;
  transfer.InputWidth = 240;
  transfer.InputHeight = 400;
  transfer.OutputWidth = 240;
  transfer.OutputHeight = 400;
  transfer.Flags = 0;
  auto plan = PlanPicaTransfer(transfer, 240, 400, 2.0F, 2.0F, 480, 800);
  Require(plan.Valid && !plan.Linear && plan.SourceWidth == 480 && plan.ContentHeight == 800, "1:1 copy");
  transfer.Flags = 1U << 24U; // 2:1 horizontal
  transfer.OutputWidth = 120;
  plan = PlanPicaTransfer(transfer, 240, 400, 2.0F, 2.0F, 480, 800);
  Require(plan.Valid && plan.Linear && plan.OutputWidth == 120 && plan.SourceWidth == 480 && plan.AllocWidth == 240,
          "2:1 linear reads twice as much");
  transfer.Flags = 8U;
  Require(!PlanPicaTransfer(transfer, 240, 400, 2.0F, 2.0F, 480, 800).Valid, "unsupported mode is rejected");
  transfer.Flags = 0x10000U; // block_32: ignored, as Azahar
  Require(PlanPicaTransfer(transfer, 240, 400, 2.0F, 2.0F, 480, 800).Valid, "a block_32 transfer is planned");
  transfer.Flags = 0;
  transfer.InputWidth = 300;
  transfer.OutputWidth = 240;
  // An input larger than the target copies the target, scaled as the whole
  // input would be (240 of 300 lines -> 192 of 240).
  plan = PlanPicaTransfer(transfer, 240, 400, 2.0F, 2.0F, 480, 800);
  Require(plan.Valid && plan.OutputWidth == 192 && plan.OutputHeight == 400 && plan.SourceWidth == 384,
          "larger than the source copies the source");
  // Example: a 2:1 upper transfer (480x400) from a 240x320 lower target.
  transfer.Flags = 1U << 24U;
  transfer.InputWidth = 480;
  transfer.OutputWidth = 240;
  plan = PlanPicaTransfer(transfer, 240, 320, 2.0F, 2.0F, 480, 640);
  Require(plan.Valid && plan.Linear && plan.OutputWidth == 120 && plan.OutputHeight == 320 &&
              plan.SourceWidth == 480 && plan.SourceHeight == 640,
          "a 2:1 transfer larger than its source reads the whole source");
  transfer.Flags = 0;
  // Flip: non-linear input without dont-swizzle and without bit 0 = flipped (GL).
  transfer.InputWidth = 240;
  transfer.OutputWidth = 240;
  Require(PlanPicaTransfer(transfer, 240, 400, 1.0F, 1.0F, 240, 400).Flip, "default flip as in GL");
  transfer.Flags = 1U;
  Require(!PlanPicaTransfer(transfer, 240, 400, 1.0F, 1.0F, 240, 400).Flip, "bit 0 undoes the flip");
  // Dynamic resolution (p6m): target allocated at 3x, drawn at 2x - the display
  // image keeps the allocation size and the content is the 2x corner.
  transfer.Flags = 0;
  plan = PlanPicaTransfer(transfer, 240, 400, 2.0F, 2.0F, 480, 800, 3.0F, 3.0F);
  Require(plan.Valid && plan.AllocWidth == 720 && plan.AllocHeight == 1200 && plan.ContentWidth == 480 &&
              plan.ContentHeight == 800 && plan.SourceWidth == 480 && plan.SourceHeight == 800,
          "DRS: content smaller than the allocation");
  Require(CanDirectScanoutPicaTransfer(true, true, plan, 720, 1200),
          "DRS: direct scanout accepts a 1:1 sub-rectangle");
  Require(!CanDirectScanoutPicaTransfer(false, true, plan, 720, 1200),
          "DRS: config/deko3d_direct_scanout 0 turns it off");
  Require(!CanDirectScanoutPicaTransfer(true, true, plan, 480, 800),
          "DRS: a different allocation rejects direct scanout");
  const auto drsUv = PlanPicaScanoutUv(true, plan.ContentWidth, plan.ContentHeight, plan.AllocWidth, plan.AllocHeight);
  Require(drsUv.Flip == 1.0F && drsUv.OffsetU == 0.0F && drsUv.OffsetV == 0.0F &&
              drsUv.ScaleU == 480.0F / 720.0F && drsUv.ScaleV == 800.0F / 1200.0F &&
              drsUv.MinU == 0.5F / 720.0F && drsUv.MinV == 0.5F / 1200.0F &&
              drsUv.MaxU == 479.5F / 720.0F && drsUv.MaxV == 799.5F / 1200.0F &&
              drsUv.RcpTexU == 1.0F / 720.0F && drsUv.RcpTexV == 1.0F / 1200.0F,
          "DRS: UV limited to the center of the last valid texel and reciprocal texel size matches alloc");
  Require(DkshLayoutValid(std::span<const uint8_t>(Fast::Deko3d::kScanoutVertexDksh)) &&
              DkshLayoutValid(std::span<const uint8_t>(Fast::Deko3d::kScanoutFragmentDksh)) &&
              DkshLayoutValid(std::span<const uint8_t>(Fast::Deko3d::kScanoutFxaaFragmentDksh)) &&
              DkshLayoutValid(std::span<const uint8_t>(Fast::Deko3d::kDepthOnlyFragmentDksh)),
          "embedded deko3d scanout and FXAA DKSH blobs pass layout validation");
  Fast::Deko3d::SetTexturePackDetected(true);
  Require(Fast::Deko3d::HasInstalledTexturePack(), "SetTexturePackDetected(true) reports installed pack");
  Fast::Deko3d::SetTexturePackDetected(false);
  Require(!Fast::Deko3d::HasInstalledTexturePack(), "SetTexturePackDetected(false) clears installed pack flag");
  Require(!Fast::Deko3d::TexturePackLivePreviewBoost(), "live preview boost defaults to off");
  Require(Fast::Deko3d::kLiveFrameSyncPackWaitBudgetMs == 0U, "live frames never block on texture-pack waits");
  Require(Fast::Deko3d::RemainingSyncPackWaitBudgetMs(0ULL) == Fast::Deko3d::kPreferSyncUiPackWaitBudgetMs &&
              Fast::Deko3d::RemainingSyncPackWaitBudgetMs(Fast::Deko3d::kPreferSyncUiPackFrameWaitBudgetNs -
                                                          2'500'000ULL) == 3U &&
              Fast::Deko3d::RemainingSyncPackWaitBudgetMs(Fast::Deko3d::kPreferSyncUiPackFrameWaitBudgetNs) == 0U,
          "cumulative per-frame sync pack wait budget decays monotonically to zero");
  Require(Fast::Deko3d::EffectivePackResolvesPerFrame() == 2U, "normal pack resolves/frame is 2");
  Require(Fast::Deko3d::EffectiveReplacementBytesPerFrame() == (2ULL << 20), "normal replacement bytes/frame is 2 MiB");
  Require(Fast::Deko3d::EffectiveReplacementUploadBudgetNs() == 2'000'000ULL, "normal replacement time budget is 2 ms");
  Fast::Deko3d::SetTexturePackLivePreviewBoost(true);
  Require(Fast::Deko3d::TexturePackLivePreviewBoost(), "live preview boost turns on");
  Require(Fast::Deko3d::EffectivePackResolvesPerFrame() == 16U, "boosted pack resolves/frame is 16");
  Require(Fast::Deko3d::EffectiveReplacementBytesPerFrame() == (64ULL << 20), "boosted replacement bytes/frame is 64 MiB");
  Require(Fast::Deko3d::EffectiveReplacementUploadBudgetNs() == 20'000'000ULL, "boosted replacement time budget is 20 ms");
  Fast::Deko3d::SetTexturePackLivePreviewBoost(false);
  Require(!Fast::Deko3d::TexturePackLivePreviewBoost(), "live preview boost turns off cleanly");
  // Padded 256x416 transfer cropped to (0, 16, 240, 400) at 4x scale (1024x1664).
  const auto croppedFlipUv = PlanPicaScanoutUv(true, 1024, 1664, 1024, 1664, 256, 416, 0, 16, 240, 400);
  Require(croppedFlipUv.Flip == 1.0F && croppedFlipUv.OffsetU == 0.0F && croppedFlipUv.OffsetV == 0.0F &&
              croppedFlipUv.ScaleU == 960.0F / 1024.0F && croppedFlipUv.ScaleV == 1600.0F / 1664.0F &&
              croppedFlipUv.MinU == 0.5F / 1024.0F && croppedFlipUv.MaxU == 959.5F / 1024.0F &&
              croppedFlipUv.MinV == 0.5F / 1664.0F && croppedFlipUv.MaxV == 1599.5F / 1664.0F,
          "flipped cropped scanout maps [0,1] into texels [0..959] x [0..1599]");
  const auto croppedUnflippedUv = PlanPicaScanoutUv(false, 1024, 1664, 1024, 1664, 256, 416, 0, 16, 240, 400);
  Require(croppedUnflippedUv.Flip == 0.0F && croppedUnflippedUv.OffsetU == 0.0F &&
              croppedUnflippedUv.OffsetV == 64.0F / 1664.0F &&
              croppedUnflippedUv.ScaleU == 960.0F / 1024.0F && croppedUnflippedUv.ScaleV == 1600.0F / 1664.0F &&
              croppedUnflippedUv.MinV == 64.5F / 1664.0F && croppedUnflippedUv.MaxV == 1663.5F / 1664.0F,
          "unflipped cropped scanout offsets V by cropY and clamps inside valid texels");
  const auto croppedDrsUv = PlanPicaScanoutUv(true, 512, 832, 1024, 1664, 256, 416, 0, 16, 240, 400);
  Require(croppedDrsUv.ScaleU == 480.0F / 1024.0F && croppedDrsUv.ScaleV == 800.0F / 1664.0F &&
              croppedDrsUv.MaxU == 479.5F / 1024.0F && croppedDrsUv.MaxV == 799.5F / 1664.0F,
          "cropped scanout composes cleanly with dynamic resolution content sub-rectangles");
  // A source rectangle in parts of a pixel (4 texels a pixel here): on whole
  // pixels it is the crop; moved by part of a pixel it glides by that much
  // and keeps its size.
  const auto wholeUv = PlanPicaScanoutUv(false, 1024, 1664, 1024, 1664, 256, 416, 40, 100, 84, 84);
  const auto sameUv =
      PlanPicaScanoutUv(false, 1024, 1664, 1024, 1664, 256, 416, 40, 100, 84, 84, 40.0F, 100.0F, 84.0F, 84.0F);
  Require(sameUv.OffsetU == wholeUv.OffsetU && sameUv.OffsetV == wholeUv.OffsetV && sameUv.ScaleU == wholeUv.ScaleU &&
              sameUv.ScaleV == wholeUv.ScaleV && sameUv.MinU == wholeUv.MinU && sameUv.MaxV == wholeUv.MaxV,
          "a source rectangle on whole pixels is the whole-pixel crop");
  const auto glideUv =
      PlanPicaScanoutUv(false, 1024, 1664, 1024, 1664, 256, 416, 40, 100, 84, 84, 40.5F, 100.25F, 84.0F, 84.0F);
  Require(glideUv.ScaleU == wholeUv.ScaleU && glideUv.ScaleV == wholeUv.ScaleV &&
              glideUv.OffsetU == wholeUv.OffsetU + 2.0F / 1024.0F &&
              glideUv.OffsetV == wholeUv.OffsetV + 1.0F / 1664.0F,
          "a source rectangle glides by parts of a pixel without changing size");
  const auto glideFlipUv =
      PlanPicaScanoutUv(true, 1024, 1664, 1024, 1664, 256, 416, 40, 100, 84, 84, 40.0F, 100.25F, 84.0F, 84.0F);
  const auto wholeFlipUv = PlanPicaScanoutUv(true, 1024, 1664, 1024, 1664, 256, 416, 40, 100, 84, 84);
  Require(glideFlipUv.OffsetV == wholeFlipUv.OffsetV - 1.0F / 1664.0F && glideFlipUv.ScaleV == wholeFlipUv.ScaleV,
          "on a flipped scanout the source rectangle moves the other way in V");
  // Reaching past the content: the mapping is unchanged and the clamp stops
  // at the outer texels, so the edge repeats.
  const auto pastUv =
      PlanPicaScanoutUv(false, 1024, 1664, 1024, 1664, 256, 416, 0, 100, 64, 84, -20.0F, 100.0F, 84.0F, 84.0F);
  Require(pastUv.OffsetU == -80.0F / 1024.0F && pastUv.ScaleU == 336.0F / 1024.0F &&
              pastUv.MinU == 0.5F / 1024.0F && pastUv.MaxU == 255.5F / 1024.0F,
          "a source rectangle past the content keeps its mapping and repeats the edge texels");
  transfer.Flags = 1U << 24U;
  transfer.OutputWidth = 120;
  const auto linearPlan = PlanPicaTransfer(transfer, 240, 400, 2.0F, 2.0F, 480, 800);
  Require(!CanDirectScanoutPicaTransfer(true, true, linearPlan, 240, 800),
          "2:1 linear requires a downsample copy");
  // Copy-on-write direct-scanout snapshot policy:
  Require(PlanPicaDirectSnapshot(true, false, 42, false, 0) == PicaDirectSnapshotAction::ScanoutLiveTarget,
          "deferred direct transfer arms guard without immediate copy");
  Require(PlanPicaDirectSnapshot(true, true, 42, true, 42) == PicaDirectSnapshotAction::ReuseCapturedDisplay,
          "captured CoW display image matching CompletionId wins over overwritten live target");
  Require(PlanPicaDirectSnapshot(true, true, 43, true, 42) == PicaDirectSnapshotAction::ScanoutLiveTarget,
          "stale captured display image with older CompletionId does not mask newer live target");
  Require(PlanPicaDirectSnapshot(true, true, 0, true, 0) == PicaDirectSnapshotAction::ScanoutLiveTarget,
          "zero CompletionId never aliases an older captured display image");
  Require(PlanPicaDirectSnapshot(false, true, 42, false, 0) == PicaDirectSnapshotAction::CopyToDisplay,
          "non-direct transfers use the display copy path");
  Require(!ShouldArmDirectSnapshot(false, Fast::Renderer3ds::PicaPresentationMode::Replace),
          "exclusive primary screen does not arm CoW display snapshot on unpresented transfers");
  Require(ShouldArmDirectSnapshot(true, Fast::Renderer3ds::PicaPresentationMode::Replace),
          "shared colour VRAM arms CoW display snapshot before present");
  Require(!ShouldKeepDirectSnapshotAfterPresent(false, Fast::Renderer3ds::PicaPresentationMode::Replace),
          "exclusive primary screen clears direct snapshot guard on present");
  Require(ShouldKeepDirectSnapshotAfterPresent(true, Fast::Renderer3ds::PicaPresentationMode::Replace),
          "shared colour VRAM keeps direct snapshot guard armed across frames");
  Require(ShouldKeepDirectSnapshotAfterPresent(false, Fast::Renderer3ds::PicaPresentationMode::PictureInPicture),
          "PiP secondary screen keeps direct snapshot guard armed across frames");
  Require(ShouldKeepDirectSnapshotAfterPresent(
              false, Fast::Renderer3ds::PicaPresentationMode::PictureInPictureTopRight),
          "top-right PiP secondary screen keeps direct snapshot guard armed across frames");
  Require(ShouldArmDirectSnapshot(
              false, Fast::Renderer3ds::PicaPresentationMode::PictureInPictureTopRight),
          "top-right PiP secondary screen arms CoW display snapshot");
  Require(!ShouldLatchSharedOutputTarget(Fast::Renderer3ds::PicaPresentationMode::Replace, 0U),
          "exclusive primary target does not latch SharedOutput regardless of AA/widescreen scale");
  Require(ShouldLatchSharedOutputTarget(Fast::Renderer3ds::PicaPresentationMode::Replace, 80U),
          "sub-rectangle shared framebuffer slice latches SharedOutput");
  Require(ShouldLatchSharedOutputTarget(Fast::Renderer3ds::PicaPresentationMode::PictureInPicture, 0U),
          "PiP secondary presentation latches SharedOutput");
  Require(!IsSharedOutputTargetActive(false, 100U, 100U),
          "unlatched SharedOutput is inactive");
  Require(IsSharedOutputTargetActive(true, 100U, 100U),
          "latched SharedOutput is active on same frame");
  Require(IsSharedOutputTargetActive(true, 102U, 100U),
          "latched SharedOutput remains active through 2 frames");
  Require(!IsSharedOutputTargetActive(true, 103U, 100U),
          "latched SharedOutput auto-expires after 2 primary-only frames");
  Require(!IsSharedOutputTargetActive(true, 99U, 100U),
          "SharedOutput rejects non-monotonic frame stamps");
  transfer.Flags = 0;
  transfer.OutputWidth = 240;
  plan = PlanPicaTransfer(transfer, 240, 400, 3.0F, 3.0F, 720, 1200);
  Require(plan.AllocWidth == plan.ContentWidth && plan.AllocHeight == plan.ContentHeight, "no DRS: content = allocation");
  Require(CanDirectScanoutPicaTransfer(true, true, plan, 720, 1200), "no DRS: 1:1 direct scanout");
  // Top screen 400x240 presented at 1280x720: 5:3 with bars.
  const auto placement = PlanPicaScanout(240, 400, 800, 2.0F, 1280, 720);
  Require(placement.Viewport == PicaRect{40, 0, 1200, 720} && !placement.CoversWindow, "5:3 centered");
  // Widened (16:9): covers the window without a 1-pixel bar.
  const auto wide = PlanPicaScanout(240, 400, 853, 2.0F, 1280, 720);
  Require(wide.CoversWindow && wide.Viewport.Width == 1280, "16:9 covers the window");
  // Sub-rectangle lower-screen transfer out of a shared 240x400 target
  // (InputLineOffset=80, InputHeight=400, OutputHeight=320): reads 320 rows, never direct-scans out.
  {
    Fast::Renderer3ds::PicaDisplayTransferView sub = transfer;
    sub.InputLineOffset = 80;
    sub.InputWidth = 240;
    sub.InputHeight = 400;
    sub.OutputWidth = 240;
    sub.OutputHeight = 320;
    const auto sub53 = PlanPicaTransfer(sub, 240, 400, 4.5F, 4.5F, 1080, 1800);
    Require(sub53.Valid && sub53.SourceY == 0U && sub53.SourceHeight == 1440U &&
                sub53.OutputWidth == 240U && sub53.OutputHeight == 320U &&
                sub53.AllocHeight == 1440U,
            "sub-rect transfer (5:3 shared target) extracts exact 240x320 bottom screen");
    Require(CanDirectScanoutPicaTransfer(true, true, sub53, 1080, 1800),
            "sub-rect transfer with SourceY==0 scans out directly from bottom-left of target");
    Fast::Renderer3ds::PicaDisplayTransferView subOffset = sub;
    subOffset.InputLineOffset = 0;
    subOffset.InputHeight = 320;
    const auto subNonZeroY = PlanPicaTransfer(subOffset, 240, 400, 4.5F, 4.5F, 1080, 1800);
    Require(subNonZeroY.Valid && subNonZeroY.SourceY > 0U &&
                !CanDirectScanoutPicaTransfer(true, true, subNonZeroY, 1080, 1800),
            "sub-rect transfer with SourceY>0 falls back to display copy");
    const auto sub169 = PlanPicaTransfer(sub, 240, 400, 4.5F, 4.8F, 1080, 1920);
    Require(sub169.Valid && sub169.SourceY == 0U && sub169.SourceHeight == 1536U &&
                sub169.OutputWidth == 240U && sub169.OutputHeight == 320U &&
                sub169.AllocHeight == 1536U,
            "sub-rect transfer (16:9 widened target) preserves full 320 rows proportionally");
    // Padded 256x512 shared target with InputLineOffset=112:
    // top 240x400 reads rows [0, 400), bottom 240x320 reads rows [80, 400).
    Fast::Renderer3ds::PicaDisplayTransferView padded = transfer;
    padded.InputLineOffset = 112;
    padded.InputWidth = 256;
    padded.InputHeight = 512;
    padded.OutputWidth = 240;
    padded.OutputHeight = 400;
    const auto paddedTop = PlanPicaTransfer(padded, 256, 512, 3.0F, 3.0F, 768, 1536);
    Require(paddedTop.Valid && paddedTop.SourceY == 0U && paddedTop.SourceHeight == 1200U &&
                paddedTop.OutputWidth == 240U && paddedTop.OutputHeight == 400U,
            "padded 256x512+112 top 240x400 transfer reads [0, 400)");
    padded.OutputHeight = 320;
    const auto paddedBottom = PlanPicaTransfer(padded, 256, 512, 3.0F, 3.0F, 768, 1536);
    Require(paddedBottom.Valid && paddedBottom.SourceY == 240U && paddedBottom.SourceHeight == 960U &&
                paddedBottom.OutputWidth == 240U && paddedBottom.OutputHeight == 320U,
            "padded 256x512+112 bottom 240x320 transfer reads [80, 400)");
    padded.Flags = 2U << 24U; // 2:1 horizontal + vertical box filter (readRows = 160 * 2 = 320)
    padded.OutputWidth = 120;
    padded.OutputHeight = 160;
    const auto paddedScaled = PlanPicaTransfer(padded, 256, 512, 3.0F, 3.0F, 768, 1536);
    Require(paddedScaled.Valid && paddedScaled.Linear && paddedScaled.SourceY == 240U &&
                paddedScaled.SourceHeight == 960U && paddedScaled.OutputHeight == 160U &&
                paddedScaled.AllocHeight == 480U,
            "padded 256x512+112 2:1 vertical scaled transfer reads [80, 400)");
  }
  // Shared colour VRAM target ranking: exact match > containing target > fallback.
  {
    // Top 480x400 and bottom 240x320 sharing one colour address:
    Require(PicaTransferTargetMatchTier(480, 400, 480, 400, 0, 400) == 2U, "exact 480x400 transfer matches tier 2");
    Require(PicaTransferTargetMatchTier(240, 320, 480, 400, 0, 400) == 0U, "smaller target is tier 0 for 480x400");
    Require(PicaTransferTargetMatchTier(240, 320, 240, 320, 0, 320) == 2U, "exact 240x320 transfer matches tier 2");
    Require(PicaTransferTargetMatchTier(480, 400, 240, 320, 0, 320) == 1U,
            "larger target is tier 1 (containing) for 240x320");
    // Padded 256x512 top target vs 240x320 bottom target at the same address:
    Require(PicaTransferTargetMatchTier(256, 512, 256, 512, 0, 400) == 2U, "exact 256x512 transfer matches tier 2");
    Require(PicaTransferTargetMatchTier(240, 320, 256, 512, 0, 400) == 0U, "240x320 is tier 0 for 256x512");
    // Offset sub-rectangle transfer (offset 80, output height 320):
    Require(PicaTransferTargetMatchTier(240, 400, 240, 400, 80, 320) == 2U,
            "240x400 target covers offset 80 + 320 rows at tier 2");
    Require(PicaTransferTargetMatchTier(240, 320, 240, 400, 80, 320) == 1U,
            "240x320 target is only tier 1 for offset 80 + 320");
    Require(PicaTransferTargetMatchTier(240, 80, 240, 400, 80, 320) == 0U,
            "target shorter than InputLineOffset is tier 0");
  }
  // Shared-VRAM pending memory fills: serial-tracked so multiple targets sharing
  // a depth or colour range all observe every fill without one consuming it first.
  {
    std::vector<PendingPicaFill> pending;
    uint64_t nextSerial = 0U;
    PicaTargetKey mainTarget{2U, 0x18119400U, 0x18370800U, 256U, 1024U, 0U, 3U};
    PicaTargetKey auxTarget{2U, 0x18299400U, 0x18370800U, 128U, 512U, 0U, 3U};
    uint64_t mainAppliedSerial = 0U;
    uint64_t auxAppliedSerial = 0U;
    int mainDepthClears = 0;
    int auxDepthClears = 0;
    const auto applyTo = [&](const PicaTargetKey& key, uint64_t& appliedSerial, int& depthClears) {
      if (appliedSerial >= nextSerial) return;
      for (const PendingPicaFill& entry : pending) {
        if (entry.Serial <= appliedSerial || entry.Fill.RenderTargetNamespace != key.Namespace) continue;
        const PicaFillCoverage cov = PicaFillCovers(entry.Fill, key);
        if (cov.Depth) ++depthClears;
      }
      appliedSerial = nextSerial;
    };
    Fast::Renderer3ds::PicaMemoryFillView depthFill{};
    depthFill.RenderTargetNamespace = 2U;
    depthFill.StartPhysicalAddress = 0x18370800U;
    depthFill.EndPhysicalAddress = 0x18470800U;
    depthFill.Control = 0x0201U;
    depthFill.Value = 0U;
    const uint64_t s1 = UpsertPendingPicaFill(pending, nextSerial, depthFill);
    Require(s1 == 1U && pending.size() == 1U, "first depth fill gets serial 1");
    // Aux target sees fill first, main target must still observe the same fill.
    applyTo(auxTarget, auxAppliedSerial, auxDepthClears);
    applyTo(mainTarget, mainAppliedSerial, mainDepthClears);
    Require(auxDepthClears == 1 && mainDepthClears == 1,
            "both targets sharing depth VRAM receive the depth fill");
    // Re-running without a new fill must be a no-op.
    applyTo(auxTarget, auxAppliedSerial, auxDepthClears);
    applyTo(mainTarget, mainAppliedSerial, mainDepthClears);
    Require(auxDepthClears == 1 && mainDepthClears == 1, "observed fills are not re-applied");
    // Upserting the same range advances the serial without duplicating entries,
    // and both existing targets receive the new frame's clear.
    const uint64_t s2 = UpsertPendingPicaFill(pending, nextSerial, depthFill);
    Require(s2 == 2U && pending.size() == 1U, "same range fill replaces in place with higher serial");
    applyTo(auxTarget, auxAppliedSerial, auxDepthClears);
    applyTo(mainTarget, mainAppliedSerial, mainDepthClears);
    Require(auxDepthClears == 2 && mainDepthClears == 2,
            "subsequent frame depth fill clears both shared-depth targets");
  }
  // Direct render-to-texture matching and Bloom filter.
  {
    const uint64_t bloom = PicaColorAddressBloomMask(0x18119400U) | PicaColorAddressBloomMask(0x18299400U);
    Require((bloom & PicaColorAddressBloomMask(0x18119400U)) == PicaColorAddressBloomMask(0x18119400U),
            "bloom mask contains active target colour address");
    Require(PicaDirectRttTargetMatches(2U, 0x18119400U, 256U, 1024U, 0U, 1U, 2U, 0x18119400U, 256U, 1024U, 0U),
            "direct RTT matches live RGBA8 target with identical extent");
    Require(!PicaDirectRttTargetMatches(2U, 0x18119400U, 256U, 1024U, 0U, 0U, 2U, 0x18119400U, 256U, 1024U, 0U),
            "direct RTT rejects unwritten target (WriteSerial == 0)");
    Require(!PicaDirectRttTargetMatches(2U, 0x18119400U, 256U, 1024U, 0U, 1U, 2U, 0x18119400U, 128U, 512U, 0U),
            "direct RTT rejects mismatched dimensions");
    Require(!PicaDirectRttTargetMatches(2U, 0x18119400U, 256U, 1024U, 0U, 1U, 2U, 0x18119400U, 256U, 1024U, 1U),
            "direct RTT rejects incompatible pixel format");
    Require(PicaDirectRttTargetMatches(2U, 0x18119400U, 256U, 512U, 3U, 5U, 2U, 0x18119400U, 256U, 512U, 3U),
            "direct RTT matches RGB565 color buffer (3) with RGB565 texture (3)");
    Require(PicaDirectRttTargetMatches(2U, 0x18119400U, 256U, 512U, 2U, 5U, 2U, 0x18119400U, 256U, 512U, 2U),
            "direct RTT matches RGB5A1 color buffer (2) with RGB5A1 texture (2)");
    Require(!PicaDirectRttTargetMatches(2U, 0x18119400U, 256U, 512U, 2U, 5U, 2U, 0x18119400U, 256U, 512U, 3U),
            "direct RTT rejects mismatched 16-bit color/texture formats");
    Require(!PicaDirectRttTargetMatches(2U, 0x18119400U, 256U, 1024U, 0U, 1U, 3U, 0x18119400U, 256U, 1024U, 0U),
            "direct RTT isolates namespaces");
  }
}

void TestLogSchedule() {
  // Lines that show whether p5 reached the console (24/10: the log did not say
  // which NRO it came from nor whether PICA reached the backend before frame 1800).
  // 25/10: the tag changed to p5c without this test being updated. Only the form
  // is checked (pN...), not the value of each build.
  const std::string_view tag(Fast::kDeko3dBuildTag);
  Require(tag.size() >= 2U && tag[0] == 'p' && tag[1] >= '0' && tag[1] <= '9', "build tag at the top of the log");
  Require(Fast::Deko3dFrameLogDue(1) && Fast::Deko3dFrameLogDue(60) && Fast::Deko3dFrameLogDue(300) &&
              Fast::Deko3dFrameLogDue(1800) && Fast::Deko3dFrameLogDue(7200) && !Fast::Deko3dFrameLogDue(61) &&
              !Fast::Deko3dFrameLogDue(0),
          "frames with a log");
  Require(Fast::Deko3dPicaLogDue(300) && Fast::Deko3dPicaLogDue(1800) && Fast::Deko3dPicaLogDue(3600) &&
              !Fast::Deko3dPicaLogDue(60) && !Fast::Deko3dPicaLogDue(0),
          "PICA counters early (300) and every 1800");
}

void TestUiPlan() {
  using namespace Fast::Deko3d;
  // Package 6: the UI and ImGui in the window (origin at the top, NDC y = -1 at the top).
  // glViewport of the GL window (origin at the bottom) becomes a rectangle with origin at the top.
  Require(GlRectToUpperLeft(160, 0, 960, 720, 1280, 720, false) == UiRect{160, 0, 960, 720}, "full viewport");
  Require(GlRectToUpperLeft(0, 600, 100, 120, 1280, 720, false) == UiRect{0, 0, 100, 120},
          "top rectangle (GL y=600) goes to row 0");
  Require(GlRectToUpperLeft(0, 600, 100, 120, 1280, 720, true) == UiRect{0, 600, 100, 120},
          "inverted framebuffer keeps y");
  Require(GlRectToUpperLeft(-50, -10, 100, 40, 1280, 720, false) == UiRect{0, 690, 50, 30},
          "clips at the edges");
  Require(UiClipYScale(false) == -1.0F && UiClipYScale(true) == 1.0F, "UI y negated in the window");
  // Layouts of the two UI programs (sm3dl_legacy_ui_adapters.cpp).
  Require(ClassifyUiVertices(2U * 3U * 8U, 2U) == UiVertexLayout::Solid, "solid: xyzw + rgba");
  Require(ClassifyUiVertices(2U * 3U * 10U, 2U) == UiVertexLayout::Textured, "textured: xyzw + uv + rgba");
  Require(ClassifyUiVertices(2U * 3U * 9U, 2U) == UiVertexLayout::Unsupported, "another layout is refused");
  Require(ClassifyUiVertices(0U, 0U) == UiVertexLayout::Unsupported, "an empty list is refused");
  Require(ClassifyUiVertices(25U, 1U) == UiVertexLayout::Unsupported, "a broken size is refused");
  // ImGui: pixels (origin at the top) to GL clip; with UiClipYScale(false) the top becomes -1.
  const auto topLeft = ImGuiVertexToUi(0.0F, 0.0F, 0.25F, 0.5F, 0xFF3366FFU, 0.0F, 0.0F, 1280.0F, 720.0F);
  Require(topLeft[0] == -1.0F && topLeft[1] == 1.0F && topLeft[3] == 1.0F, "top-left corner");
  Require(topLeft[1] * UiClipYScale(false) == -1.0F, "top of the screen = NDC -1 in deko3d");
  Require(topLeft[4] == 0.25F && topLeft[5] == 0.5F, "uv");
  Require(topLeft[6] == 1.0F && topLeft[7] == 0x66 / 255.0F && topLeft[8] == 0x33 / 255.0F && topLeft[9] == 1.0F,
          "IM_COL32 is ABGR: red in the low byte");
  const auto bottomRight = ImGuiVertexToUi(1280.0F, 720.0F, 0.0F, 0.0F, 0U, 0.0F, 0.0F, 1280.0F, 720.0F);
  Require(bottomRight[0] == 1.0F && bottomRight[1] == -1.0F, "bottom-right corner");
  {
    // Indexed ImGui path uses MakeImGuiOrthoTransform + UiClipYScale(false) in
    // the vertex shader (`ui_position * ui_transform`), which must match ImGuiVertexToUi.
    const auto evalOrtho = [](const std::array<float, 16>& m, float px, float py) {
      const float x = px * m[0] + py * m[1] + m[3];
      const float y = px * m[4] + py * m[5] + m[7];
      return std::array<float, 2>{x, y * UiClipYScale(false)};
    };
    const auto m0 = MakeImGuiOrthoTransform(0.0F, 0.0F, 1280.0F, 720.0F);
    const auto pTopLeft = evalOrtho(m0, 0.0F, 0.0F);
    const auto pBottomRight = evalOrtho(m0, 1280.0F, 720.0F);
    Require(std::abs(pTopLeft[0] - topLeft[0]) < 1e-6F &&
                std::abs(pTopLeft[1] - topLeft[1] * UiClipYScale(false)) < 1e-6F,
            "MakeImGuiOrthoTransform matches top-left ImGuiVertexToUi");
    Require(std::abs(pBottomRight[0] - bottomRight[0]) < 1e-6F &&
                std::abs(pBottomRight[1] - bottomRight[1] * UiClipYScale(false)) < 1e-6F,
            "MakeImGuiOrthoTransform matches bottom-right ImGuiVertexToUi");
    const auto mOff = MakeImGuiOrthoTransform(100.0F, 50.0F, 800.0F, 600.0F);
    const auto ref = ImGuiVertexToUi(300.0F, 200.0F, 0.0F, 0.0F, 0U, 100.0F, 50.0F, 800.0F, 600.0F);
    const auto got = evalOrtho(mOff, 300.0F, 200.0F);
    Require(std::abs(got[0] - ref[0]) < 1e-6F && std::abs(got[1] - ref[1] * UiClipYScale(false)) < 1e-6F,
            "MakeImGuiOrthoTransform matches ImGuiVertexToUi with non-zero DisplayPos");
  }
  Require(ImGuiClipToScissor(10.0F, 20.0F, 110.0F, 70.0F, 0.0F, 0.0F, 1280U, 720U) == UiRect{10, 20, 100, 50},
          "ImGui clip becomes the scissor directly");
  Require(ImGuiClipToScissor(-5.0F, 700.0F, 2000.0F, 900.0F, 0.0F, 0.0F, 1280U, 720U) == UiRect{0, 700, 1280, 20},
          "clip cut to the window");
  Require(ImGuiClipToScissor(50.0F, 50.0F, 40.0F, 60.0F, 0.0F, 0.0F, 1280U, 720U).Width == 0U, "empty clip");
  // Samplers: the UI contract (linear + clamp) that p5c did not accept.
  Fast::Renderer3ds::NativeSamplerState ui;
  ui.MinFilter = Fast::Renderer3ds::NativeTextureFilter::Linear;
  ui.MagFilter = Fast::Renderer3ds::NativeTextureFilter::Linear;
  ui.WrapS = Fast::Renderer3ds::NativeTextureWrap::ClampToEdge;
  ui.WrapT = Fast::Renderer3ds::NativeTextureWrap::ClampToEdge;
  const PicaSamplerKey key = UiSamplerKey(ui);
  Require(key.MinLinear && key.MagLinear && key.WrapS == PicaWrap::ClampToEdge &&
              key.WrapT == PicaWrap::ClampToEdge && key.Mip == PicaMipFilter::None,
          "UI sampler: linear, clamp, no mips");
  ui.WrapS = Fast::Renderer3ds::NativeTextureWrap::MirroredRepeat;
  Require(UiSamplerKey(ui).WrapS == PicaWrap::MirroredRepeat, "mirrored");
  const PicaSamplerKey legacy = UiLegacySamplerKey(false, 2U, 1U);
  Require(!legacy.MinLinear && legacy.WrapS == PicaWrap::ClampToEdge && legacy.WrapT == PicaWrap::MirroredRepeat,
          "N64 cms/cmt: 2 clamp, 1 mirror");
  Require(UiLegacySamplerKey(true, 0U, 0U).WrapS == PicaWrap::Repeat, "0 = repeat");
  // p6 on the console: NDC -1 landed on the last row (UI upside down, scene rotated 180 deg).
  // p6b (negative height) gave a black screen: the flip is the NegativeY swizzle.
  Require(ClipYSwizzleNegates(true) && !ClipYSwizzleNegates(false), "NegativeY swizzle only with deko3d_flip_y");
  // Centered lower-screen overlay layout (76% height, 4:3 centered, 1:1 touch mapping).
  {
    const auto ov = Sm3dl::Renderer::PlaceUiCenteredOverlay(1920U, 1080U, 320.0F, 240.0F);
    Require(ov.Valid() && std::abs(ov.Height - 1080.0F * 0.76F) < 0.01F &&
                std::abs(ov.Width - ov.Height * (320.0F / 240.0F)) < 0.01F &&
                std::abs(ov.X - (1920.0F - ov.Width) * 0.5F) < 0.01F &&
                std::abs(ov.Y - (1080.0F - ov.Height) * 0.5F) < 0.01F,
            "PlaceUiCenteredOverlay centers a 76%-height 4:3 rect");
    const auto centerPt = Sm3dl::Renderer::MapUiCenteredOverlayPoint(1920U, 1080U, 320.0F, 240.0F, 960.0F, 540.0F);
    Require(centerPt.Inside && std::abs(centerPt.X - 160.0F) < 0.01F && std::abs(centerPt.Y - 120.0F) < 0.01F,
            "MapUiCenteredOverlayPoint maps center to (160, 120)");
    const auto outsidePt = Sm3dl::Renderer::MapUiCenteredOverlayPoint(1920U, 1080U, 320.0F, 240.0F, 10.0F, 10.0F);
    Require(!outsidePt.Inside, "MapUiCenteredOverlayPoint rejects points outside the overlay");
    const auto pipBottom = Sm3dl::Renderer::PlaceUiPictureInPicture(1280U, 720U, 320.0F, 240.0F, false);
    const auto pipTop = Sm3dl::Renderer::PlaceUiPictureInPicture(1280U, 720U, 320.0F, 240.0F, true);
    Require(pipBottom.Valid() && pipTop.Valid() &&
                std::abs(pipTop.Width - pipBottom.Width) < 0.01F &&
                std::abs(pipTop.Height - pipBottom.Height) < 0.01F &&
                std::abs(pipTop.X - pipBottom.X) < 0.01F &&
                std::abs(pipTop.Y - 720.0F * 0.02F) < 0.01F,
            "PlaceUiPictureInPicture topRight mirrors vertically to the top-right margin");
    const auto pipTopHit =
        Sm3dl::Renderer::MapUiPictureInPicturePoint(1280U, 720U, 320.0F, 240.0F, 1106.0F, 134.4F, true);
    Require(pipTopHit.Inside && std::abs(pipTopHit.Y - 120.0F) < 0.1F,
            "MapUiPictureInPicturePoint topRight maps top-right center");
    const auto pipTopMiss =
        Sm3dl::Renderer::MapUiPictureInPicturePoint(1280U, 720U, 320.0F, 240.0F, 1106.0F, 586.0F, true);
    Require(!pipTopMiss.Inside, "MapUiPictureInPicturePoint topRight rejects bottom-right corner");
  }
}

// config/deko3d_early_submit: the setting, the turn by the comparison cycle,
// and the split of a scene's GPU time at its marks with the waits between
// submitted parts left out.
void TestEarlySubmit() {
  using namespace Fast::Deko3d;
  Require(kEarlySubmitDefaultDraws == 64U, "default early submit part size is 64 draws");
  Require(ParseEarlySubmitDraws(false, "") == kEarlySubmitDefaultDraws,
          "no file: on by default with default part size");
  Require(ParseEarlySubmitDraws(false, "0") == kEarlySubmitDefaultDraws,
          "no file: ignores text and uses default part size");
  Require(ParseEarlySubmitDraws(true, "") == kEarlySubmitDefaultDraws, "empty file: default part size");
  Require(ParseEarlySubmitDraws(true, "1") == kEarlySubmitDefaultDraws, "1 (the menu's on): default part size");
  Require(ParseEarlySubmitDraws(true, "0") == 0U, "0: off");
  Require(ParseEarlySubmitDraws(true, "0\r") == 0U, "0 with a line end: off");
  Require(ParseEarlySubmitDraws(true, " 48 ") == 48U, "a number: draws per part");
  Require(ParseEarlySubmitDraws(true, "2") == kEarlySubmitMinDraws, "small numbers are raised to the minimum");
  Require(ParseEarlySubmitDraws(true, "99999999999999999999") == kEarlySubmitMaxDraws, "large numbers are capped");
  Require(ParseEarlySubmitDraws(true, "on") == kEarlySubmitDefaultDraws, "other text: on");
  Require(EffectiveEarlySubmitDraws(0U, false) == 0U && EffectiveEarlySubmitDraws(40U, false) == 40U,
          "not turned: as configured");
  Require(EffectiveEarlySubmitDraws(0U, true) == kEarlySubmitDefaultDraws, "turned from off: default part size");
  Require(EffectiveEarlySubmitDraws(40U, true) == 0U, "turned from on: off");

  // Adaptive early-submit cadence: first kick at perPart (64), subsequent
  // kicks at 2*perPart (128), skipping kicks within perPart/2 of previous end.
  Require(!ShouldSubmitEarlyScenePart(0U, 64U, 64U, 0U, 200U), "disabled early submit never kicks");
  Require(!ShouldSubmitEarlyScenePart(64U, 63U, 63U, 0U, 204U), "below first threshold does not kick");
  Require(ShouldSubmitEarlyScenePart(64U, 64U, 64U, 0U, 204U), "first part kicks at perPart (64)");
  Require(!ShouldSubmitEarlyScenePart(64U, 128U, 64U, 1U, 204U), "second part waits for 2*perPart (128)");
  Require(!ShouldSubmitEarlyScenePart(64U, 192U, 128U, 1U, 204U),
          "kick within perPart/2 of previous frame end is skipped");
  Require(ShouldSubmitEarlyScenePart(64U, 192U, 128U, 1U, 380U),
          "second part kicks at 2*perPart when plenty of draws remain");
  Require(!ShouldSubmitEarlyScenePart(64U, 64U, 64U, 0U, 80U),
          "first kick skipped when previous frame ended shortly after perPart");
  Require(ShouldSubmitEarlyScenePart(64U, 64U, 64U, 0U, 0U),
          "first frame with unknown previous count still kicks at perPart");
  Require(!ShouldSubmitEarlyScenePart(64U, 1000U, 128U, kEarlySubmitMaxPartsPerFrame, 2000U),
          "respects max parts per frame cap");

  // No marks: everything is draws.
  {
    const GpuSceneSplit split = SplitGpuScene(100U, 1100U, {});
    Require(split.Ticks[kGpuMarkDraws] == 1000U && split.Busy() == 1000U && split.Idle() == 0U, "no marks: draws");
  }
  // fill, draws, part end, wait, draws, stencil, rest.
  {
    const std::array<GpuSceneMark, 5> marks{{
        {1U, 150U},            // fill ended at 150: 50 of fill
        {kGpuMarkDraws, 400U}, // part 1's draws: 250
        {kGpuMarkIdle, 700U},  // the GPU waited 300 for part 2
        {3U, 900U},            // stencil run: 200
        {kGpuMarkDraws, 950U}, // draws: 50
    }};
    const GpuSceneSplit split = SplitGpuScene(100U, 1100U, marks);
    Require(split.Ticks[1] == 50U && split.Ticks[3] == 200U, "fill and stencil time");
    Require(split.Ticks[kGpuMarkDraws] == 250U + 50U + 150U, "draws: both runs and what follows the last mark");
    Require(split.Idle() == 300U, "the wait between parts");
    Require(split.Busy() == 700U && split.Busy() + split.Idle() == 1000U, "busy time leaves the wait out");
  }
  // The GPU was still busy when the next part arrived: the two marks of the
  // part read the same time and no wait is counted.
  {
    const std::array<GpuSceneMark, 2> marks{{{kGpuMarkDraws, 500U}, {kGpuMarkIdle, 500U}}};
    const GpuSceneSplit split = SplitGpuScene(0U, 800U, marks);
    Require(split.Idle() == 0U && split.Busy() == 800U, "no wait when the next part was already queued");
  }
  // The scene was queued behind the previous frame (start after the frame's
  // own top): marks before the start are ignored, also a wait among them.
  {
    const std::array<GpuSceneMark, 3> marks{{{kGpuMarkDraws, 40U}, {kGpuMarkIdle, 90U}, {1U, 260U}}};
    const GpuSceneSplit split = SplitGpuScene(200U, 300U, marks);
    Require(split.Idle() == 0U && split.Ticks[1] == 60U && split.Ticks[kGpuMarkDraws] == 40U,
            "marks before the start are ignored");
  }
  // A report that was not written (0, or a stale value past the end) is skipped.
  {
    const std::array<GpuSceneMark, 3> marks{{{kGpuMarkIdle, 0U}, {kGpuMarkIdle, 5000U}, {2U, 450U}}};
    const GpuSceneSplit split = SplitGpuScene(400U, 500U, marks);
    Require(split.Idle() == 0U && split.Ticks[2] == 50U && split.Busy() == 100U, "unwritten reports are skipped");
  }
  Require(SplitGpuScene(500U, 500U, {}).Busy() == 0U && SplitGpuScene(600U, 500U, {}).Busy() == 0U,
          "an empty or reversed scene has no time");
  Require(EarlySubmitMarksFit(0U, 64U) && EarlySubmitMarksFit(62U, 64U) && !EarlySubmitMarksFit(63U, 64U) &&
              !EarlySubmitMarksFit(64U, 64U),
          "a part needs room for two marks");
  // Parts per frame are limited (the command buffer's control memory): with
  // more draws than the parts cover, the parts grow so that they spread over
  // the frame; a frame of the previous frame's size never needs a 13th part.
  Require(EarlySubmitPartDraws(0U, 5000U) == 0U, "off stays off");
  Require(EarlySubmitPartDraws(64U, 0U) == 64U && EarlySubmitPartDraws(64U, 100U) == 64U &&
              EarlySubmitPartDraws(96U, 0U) == 96U && EarlySubmitPartDraws(96U, 900U) == 96U &&
              EarlySubmitPartDraws(32U, 0U) == 32U && EarlySubmitPartDraws(32U, 300U) == 32U,
          "the configured size while the parts cover the frame");
  for (const uint32_t draws : {1U, 31U, 32U, 63U, 64U, 95U, 96U, 384U, 415U, 416U, 417U, 1000U, 5000U, 100000U}) {
    for (const uint32_t configured : {4U, 32U, 64U, 96U, 512U}) {
      const uint32_t perPart = EarlySubmitPartDraws(configured, draws);
      Require(perPart >= configured, "never smaller than configured");
      Require(draws / perPart <= kEarlySubmitMaxPartsPerFrame, "the parts cover the frame");
    }
  }
  Require(EarlySubmitPartAllowed(0U, 0U, 64U, true) && EarlySubmitPartAllowed(11U, 0U, 64U, true) &&
              !EarlySubmitPartAllowed(12U, 0U, 64U, true),
          "at most 12 parts per frame");
  Require(!EarlySubmitPartAllowed(0U, 63U, 64U, true) && EarlySubmitPartAllowed(0U, 63U, 64U, false),
          "the marks only count when the GPU timer is there");
  // 12 lists of 48 bytes on top of a frame's 250 bytes stay inside one
  // 992-byte chunk of control memory.
  Require(kEarlySubmitMaxPartsPerFrame * 48U + 250U <= 992U, "the parts' control memory fits one chunk");
  // The comparison cycle knows the variant.
  const auto cycle = Fast::PicaAbCycle::ParseConfig("8 prepass submit");
  Require(cycle.Variants.size() == 2U && cycle.Variants[1].Bits == Fast::PicaAbCycle::kEarlySubmit,
          "comparison cycle variant \"submit\"");
}

void TestUniformDedupCache() {
  using namespace Fast::Deko3d;
  constexpr uint64_t kInvalid = UINT64_MAX;
  PicaUniformDedupCache<8U, 512U> cache;
  std::array<uint8_t, 512U> a{};
  std::array<uint8_t, 512U> b{};
  std::array<uint8_t, 512U> c{};
  for (size_t i = 0; i < a.size(); ++i) {
    a[i] = static_cast<uint8_t>(i * 3U + 1U);
    b[i] = a[i];
    c[i] = a[i];
  }
  // Differ only in tail bytes of a 256-byte prefix (shared header)
  b[255] ^= 0x5AU;
  c[120] ^= 0x33U;

  Require(!cache.Find(1U, kInvalid, 512U, a, 256U, 256U).Found, "cold cache misses");
  cache.Remember(1U, 0x1000U, 512U, 512U, a, 512U);
  cache.Remember(1U, 0x2000U, 256U, 512U, b, 256U);
  cache.Remember(1U, 0x3000U, 256U, 512U, c, 256U);

  // Alternating A / B / C hits all three without re-uploading.
  const auto hitA = cache.Find(1U, kInvalid, 512U, a, 512U, 512U);
  const auto hitB = cache.Find(1U, kInvalid, 512U, b, 256U, 256U);
  const auto hitC = cache.Find(1U, kInvalid, 512U, c, 256U, 256U);
  Require(hitA.Found && hitA.Address == 0x1000U && hitA.BoundSize == 512U, "hits A after B and C");
  Require(hitB.Found && hitB.Address == 0x2000U && hitB.BoundSize == 256U, "hits B with distinct tail");
  Require(hitC.Found && hitC.Address == 0x3000U && hitC.BoundSize == 256U, "hits C with distinct middle");

  // Shorter active prefix reuses A (which has SentBytes=512 >= 128 and matching prefix).
  const auto hitPrefix = cache.Find(1U, kInvalid, 512U, a, 128U, 256U);
  Require(hitPrefix.Found && hitPrefix.Address == 0x1000U && hitPrefix.BoundSize == 512U,
          "shorter prefix reuses superset entry");
  // Longer send than B's 256 must not match B, and B's tail differs from A.
  Require(!cache.Find(1U, kInvalid, 512U, b, 512U, 512U).Found, "longer send does not match shorter entry");
  // Frame advance invalidates prior frame entries without explicit reset.
  Require(!cache.Find(2U, kInvalid, 512U, a, 256U, 256U).Found, "next frame invalidates old slots");
  // Zero-byte send still records and reuses a dummy allocation.
  cache.Remember(2U, 0x4000U, 256U, 512U, a, 0U);
  const auto hitZero = cache.Find(2U, kInvalid, 512U, b, 0U, 256U);
  Require(hitZero.Found && hitZero.Address == 0x4000U, "zero-byte send reuses cached dummy allocation");
  // Oversized send (> MaxBytes) cleanly misses without crashing or clobbering.
  std::array<uint8_t, 600U> big{};
  cache.Remember(2U, 0x5000U, 768U, 600U, big, 600U);
  Require(!cache.Find(2U, kInvalid, 600U, big, 600U, 768U).Found, "oversized block bypasses cache");
  // Differences solely at head (offset 0) or probe (offset 80) must reject cleanly.
  std::array<uint8_t, 512U> diffHead = a;
  std::array<uint8_t, 512U> diffProbe = a;
  diffHead[0] ^= 0xFFU;
  diffProbe[80] ^= 0xFFU;
  cache.Remember(3U, 0x6000U, 512U, 512U, a, 512U);
  Require(!cache.Find(3U, kInvalid, 512U, diffHead, 512U, 512U).Found, "head mismatch rejects");
  Require(!cache.Find(3U, kInvalid, 512U, diffProbe, 512U, 512U).Found, "offset-80 probe mismatch rejects");
  Require(!cache.Find(3U, kInvalid, 512U, diffProbe, 256U, 256U).Found, "prefix probe mismatch rejects");
  cache.Reset();
  Require(!cache.Find(2U, kInvalid, 512U, b, 0U, 256U).Found, "Reset clears all slots");

  // Vertex uniforms differing only in the 4x3 world-view translation column (c0.w=88, c1.w=104,
  // c2.w=120) must produce distinct Mid probes and stay hit-able across a 64-slot cache.
  {
    PicaUniformDedupCache<64U, 1664U> vtxCache;
    std::array<uint8_t, 1664U> base{};
    for (size_t i = 0; i < base.size(); ++i) {
      base[i] = static_cast<uint8_t>((i * 5U + 3U) & 0xFFU);
    }
    const auto baseProbe = PicaUniformDedupCache<64U, 1664U>::ExtractProbes(base.data(), 1664U);
    for (const size_t off : {size_t{88U}, size_t{104U}, size_t{120U}}) {
      auto moved = base;
      moved[off] ^= 0x55U;
      const auto movedProbe = PicaUniformDedupCache<64U, 1664U>::ExtractProbes(moved.data(), 1664U);
      Require(movedProbe.Mid != baseProbe.Mid, "translation column offsets differentiate Mid probe");
    }
    for (uint32_t i = 0U; i < 64U; ++i) {
      auto prop = base;
      prop[88U] = static_cast<uint8_t>(i);
      prop[104U] = static_cast<uint8_t>(i * 3U);
      prop[120U] = static_cast<uint8_t>(i * 7U);
      vtxCache.Remember(1U, 0x10000U + uint64_t{i} * 0x1000U, 1664U, 1664U, prop, 1664U);
    }
    for (uint32_t i = 0U; i < 64U; ++i) {
      auto prop = base;
      prop[88U] = static_cast<uint8_t>(i);
      prop[104U] = static_cast<uint8_t>(i * 3U);
      prop[120U] = static_cast<uint8_t>(i * 7U);
      const auto hit = vtxCache.Find(1U, kInvalid, 1664U, prop, 1664U, 1664U);
      Require(hit.Found && hit.Address == 0x10000U + uint64_t{i} * 0x1000U,
              "64 rigid props with distinct world-view translations all hit");
    }
    for (const size_t off : {size_t{152U}, size_t{168U}, size_t{184U}}) {
      auto moved = base;
      moved[off] ^= 0x33U;
      const auto movedProbe = PicaUniformDedupCache<64U, 1664U>::ExtractProbes(moved.data(), 1664U);
      Require(movedProbe.Mid != baseProbe.Mid, "c4..c6 model-view offsets differentiate vertex Mid probe");
    }
    // Heavy 64-slot eviction stress (256 hash buckets): exercises bucket 255
    // (0xFF) without colliding with empty-slot sentinel in backward-shift delete.
    PicaUniformDedupCache<64U, 512U> hash64;
    std::vector<std::array<uint8_t, 512U>> churn64(500U);
    for (size_t k = 0U; k < churn64.size(); ++k) {
      for (size_t i = 0U; i < 512U; ++i) {
        churn64[k][i] = static_cast<uint8_t>((i * 13U + k * 37U + (k >> 2U)) & 0xFFU);
      }
      churn64[k][0U] = static_cast<uint8_t>(k & 0xFFU);
      churn64[k][1U] = static_cast<uint8_t>((k >> 8U) & 0xFFU);
      hash64.Remember(1U, 0x200000U + k * 0x200U, 512U, 512U, churn64[k], 512U, true);
    }
    for (size_t k = churn64.size() - 63U; k < churn64.size(); ++k) {
      const auto h = hash64.Find(1U, kInvalid, 512U, churn64[k], 512U, 512U, true);
      Require(h.Found && h.Address == 0x200000U + k * 0x200U,
              "64-slot hash-indexed cache retained recent 63 entries across bucket 255");
    }
    Require(!hash64.Find(1U, kInvalid, 512U, churn64[0], 512U, 512U, true).Found,
            "64-slot hash-indexed cache evicted oldest churn entry cleanly");
  }
  {
    std::array<uint8_t, 2496U> frag{};
    for (size_t i = 0; i < frag.size(); ++i) {
      frag[i] = static_cast<uint8_t>((i * 11U + 7U) & 0xFFU);
    }
    const auto baseProbe = PicaUniformDedupCache<64U, 2560U, 6144U>::ExtractProbes(frag.data(), frag.size());
    for (const size_t off : {size_t{16U}, size_t{32U}, size_t{48U}, size_t{2112U}, size_t{2480U}}) {
      auto diff = frag;
      diff[off] ^= 0x5AU;
      const auto diffProbe = PicaUniformDedupCache<64U, 2560U, 6144U>::ExtractProbes(diff.data(), diff.size());
      Require(diffProbe.Mid != baseProbe.Mid, "fragment TEV constants/program/control differentiate Mid probe");
      Require(diffProbe.Head == baseProbe.Head, "fragment Mid probe additions keep Head prefix-compatible");
    }
  }

  // Cache with lazy OverflowMaxBytes caches rare oversized blocks and allows prefix reuse.
  PicaUniformDedupCache<4U, 256U, 640U> withOverflow;
  for (size_t i = 0; i < big.size(); ++i) {
    big[i] = static_cast<uint8_t>(i * 7U + 5U);
  }
  withOverflow.Remember(1U, 0x7000U, 768U, 600U, big, 600U);
  const auto hitOv = withOverflow.Find(1U, kInvalid, 600U, big, 600U, 768U);
  Require(hitOv.Found && hitOv.Address == 0x7000U && hitOv.BoundSize == 768U,
          "overflow slot hits exact oversized block");
  const auto hitOvPrefix = withOverflow.Find(1U, kInvalid, 600U, big, 200U, 256U);
  Require(hitOvPrefix.Found && hitOvPrefix.Address == 0x7000U,
          "shorter prefix reuses cached overflow block");
  std::array<uint8_t, 600U> bigDiff = big;
  bigDiff[599] ^= 0x11U;
  Require(!withOverflow.Find(1U, kInvalid, 600U, bigDiff, 600U, 768U).Found,
          "overflow tail mismatch rejects");
  withOverflow.Reset();
  Require(!withOverflow.Find(1U, kInvalid, 600U, big, 600U, 768U).Found,
          "Reset clears overflow slot");

  // 1-slot legacy mode (multiSlot=false, toggled by ab_cycle "caches"):
  // alternating A and B evicts A from slot 0 while keeping B hit-able.
  PicaUniformDedupCache<4U, 512U> coldSingle;
  Require(!coldSingle.Find(1U, kInvalid, 512U, a, 512U, 512U, false).Found,
          "1-slot cold cache rejects before allocation");
  cache.Remember(4U, 0x8000U, 512U, 512U, a, 512U, false);
  Require(cache.Find(4U, kInvalid, 512U, a, 512U, 512U, false).Found,
          "1-slot mode hits most recent entry A");
  Require(!cache.Find(5U, kInvalid, 512U, a, 512U, 512U, false).Found,
          "1-slot mode rejects mismatched frame");
  Require(!cache.Find(4U, kInvalid, 256U, a, 256U, 256U, false).Found,
          "1-slot mode rejects mismatched blockBytes");
  // Differences solely at quarter-point (offset 128) or equal flips at mid (256) + quarter (128) reject cleanly.
  std::array<uint8_t, 512U> diffQuarter = a;
  diffQuarter[128] ^= 0xAAU;
  Require(!cache.Find(4U, kInvalid, 512U, diffQuarter, 512U, 512U, false).Found,
          "quarter-point mismatch rejects");
  std::array<uint8_t, 512U> diffMidAndQuarter = a;
  diffMidAndQuarter[128] ^= 0x55U;
  diffMidAndQuarter[256] ^= 0x55U;
  Require(!cache.Find(4U, kInvalid, 512U, diffMidAndQuarter, 512U, 512U, false).Found,
          "identical mid and quarter-point flip still rejects");
  // Small send around the 40-byte quarter-point threshold.
  std::array<uint8_t, 40U> smallBuf{};
  for (size_t i = 0; i < smallBuf.size(); ++i) smallBuf[i] = static_cast<uint8_t>(i + 3U);
  cache.Remember(6U, 0xA000U, 256U, 40U, smallBuf, 40U, false);
  Require(cache.Find(6U, kInvalid, 40U, smallBuf, 40U, 256U, false).Found,
          "40-byte exact send hits");
  auto smallDiff = smallBuf;
  smallDiff[8] ^= 0x01U;
  Require(!cache.Find(6U, kInvalid, 40U, smallDiff, 40U, 256U, false).Found,
          "40-byte quarter-point mismatch rejects");
  // Overflow prefix reuse still works under multiSlot=false when main payloads are null.
  PicaUniformDedupCache<4U, 256U, 640U> ovSingle;
  ovSingle.Remember(1U, 0xB000U, 768U, 600U, big, 600U, false);
  const auto hitOvSingle = ovSingle.Find(1U, kInvalid, 600U, big, 200U, 256U, false);
  Require(hitOvSingle.Found && hitOvSingle.Address == 0xB000U,
          "overflow prefix reuse works in 1-slot mode when main payloads are null");
  cache.Remember(4U, 0x9000U, 256U, 512U, b, 256U, false);
  Require(!cache.Find(4U, kInvalid, 512U, a, 512U, 512U, false).Found,
          "1-slot mode evicts A once B is recorded");
  const auto hitB1 = cache.Find(4U, kInvalid, 512U, b, 256U, 256U, false);
  Require(hitB1.Found && hitB1.Address == 0x9000U,
          "1-slot mode hits B in slot 0");

  // 16-slot hash-indexed cache: 16 distinct blocks hit in O(1) across alternating
  // lookups, shorter-prefix reuse still succeeds, single-byte interior mismatch rejects,
  // and frame advance invalidates all slots.
  PicaUniformDedupCache<16U, 512U> hash16;
  std::array<std::array<uint8_t, 512U>, 16U> blocks{};
  for (size_t s = 0U; s < 16U; ++s) {
    for (size_t i = 0U; i < 512U; ++i) {
      blocks[s][i] = static_cast<uint8_t>((i * 5U + s * 17U + 3U) & 0xFFU);
    }
    hash16.Remember(10U, 0x10000U + s * 0x1000U, 512U, 512U, blocks[s], 512U, true);
  }
  for (size_t round = 0U; round < 3U; ++round) {
    for (size_t s = 0U; s < 16U; ++s) {
      const auto h = hash16.Find(10U, kInvalid, 512U, blocks[s], 512U, 512U, true);
      Require(h.Found && h.Address == 0x10000U + s * 0x1000U && h.BoundSize == 512U,
              "16-slot hash-indexed cache hit all 16 alternating entries");
    }
  }
  const auto hash16Prefix = hash16.Find(10U, kInvalid, 512U, blocks[7], 128U, 256U, true);
  Require(hash16Prefix.Found && hash16Prefix.Address == 0x17000U,
          "16-slot hash-indexed cache supports shorter-prefix reuse");
  // With allowPrefixScan=false, exact-size lookup still hits in O(1) without scanning all 16 slots.
  const auto hash16ExactNoScan = hash16.Find(10U, kInvalid, 512U, blocks[3], 512U, 512U, true, false);
  Require(hash16ExactNoScan.Found && hash16ExactNoScan.Address == 0x13000U,
          "16-slot hash-indexed cache hits exact entry with allowPrefixScan=false");
  auto diffInterior = blocks[5];
  diffInterior[300] ^= 0x01U;
  Require(!hash16.Find(10U, kInvalid, 512U, diffInterior, 512U, 512U, true).Found,
          "16-slot hash-indexed cache rejects interior byte difference");
  // Heavy eviction stress: 200 distinct blocks on the same frame exercise
  // backward-shift hash deletion across all 16 slots without tombstones or
  // broken probe chains; the most recent 15 distinct blocks must all still hit.
  std::array<std::array<uint8_t, 512U>, 200U> churn{};
  for (size_t k = 0U; k < churn.size(); ++k) {
    for (size_t i = 0U; i < 512U; ++i) {
      churn[k][i] = static_cast<uint8_t>((i * 11U + k * 29U + (k >> 3U)) & 0xFFU);
    }
    hash16.Remember(10U, 0x100000U + k * 0x200U, 512U, 512U, churn[k], 512U, true);
  }
  for (size_t k = churn.size() - 15U; k < churn.size(); ++k) {
    const auto h = hash16.Find(10U, kInvalid, 512U, churn[k], 512U, 512U, true);
    Require(h.Found && h.Address == 0x100000U + k * 0x200U,
            "16-slot hash-indexed cache retained recent 15 entries after heavy eviction");
  }
  Require(!hash16.Find(10U, kInvalid, 512U, churn[0], 512U, 512U, true).Found,
          "16-slot hash-indexed cache evicted oldest churn entry cleanly");
  Require(!hash16.Find(11U, kInvalid, 512U, blocks[0], 512U, 512U, true).Found,
          "16-slot hash-indexed cache invalidates on frame advance");

  // Borrowed frame-stable external pointers: zero owned payload allocation,
  // same-pointer O(1) hit, equal-content hit, mismatch rejection, clean
  // release via ClearExternalPointers(), and mixed borrowed+owned slots.
  {
    PicaUniformDedupCache<16U, 512U> borrowed;
    Require(!borrowed.HasOwnedPayloadStorage(), "fresh cache has no owned payload storage");
    borrowed.Remember(1U, 0x21000U, 512U, 512U, a, 512U, true, nullptr, true);
    borrowed.Remember(1U, 0x22000U, 512U, 512U, b, 512U, true, nullptr, true);
    Require(!borrowed.HasOwnedPayloadStorage(), "borrowed entries never allocate owned payload storage");
    const auto hitSamePtr = borrowed.Find(1U, kInvalid, 512U, a, 512U, 512U, true);
    Require(hitSamePtr.Found && hitSamePtr.Address == 0x21000U, "borrowed same-pointer lookup hits");
    const auto hitAltB = borrowed.Find(1U, kInvalid, 512U, b, 512U, 512U, true);
    Require(hitAltB.Found && hitAltB.Address == 0x22000U, "borrowed alternating slot B hits by pointer");
    const auto hitAltA = borrowed.Find(1U, kInvalid, 512U, a, 256U, 256U, true);
    Require(hitAltA.Found && hitAltA.Address == 0x21000U && hitAltA.BoundSize == 512U,
            "borrowed alternating slot A shorter prefix hits by pointer");
    const auto aCopy = a;
    const auto hitEqualCopy = borrowed.Find(1U, kInvalid, 512U, aCopy, 512U, 512U, true);
    Require(hitEqualCopy.Found && hitEqualCopy.Address == 0x21000U, "borrowed equal-content copy hits");
    auto aDiff = a;
    aDiff[300] ^= 0x01U;
    Require(!borrowed.Find(1U, kInvalid, 512U, aDiff, 512U, 512U, true).Found,
            "borrowed entry rejects mismatched content");
    // Mix an owned entry in the same frame; ClearExternalPointers() must drop
    // borrowed slots while preserving the owned slot.
    borrowed.Remember(1U, 0x23000U, 512U, 512U, c, 512U, true, nullptr, false);
    Require(borrowed.HasOwnedPayloadStorage(), "owned entry allocates payload storage on demand");
    borrowed.ClearExternalPointers();
    Require(!borrowed.Find(1U, kInvalid, 512U, a, 512U, 512U, true).Found,
            "ClearExternalPointers drops borrowed slot A");
    Require(!borrowed.Find(1U, kInvalid, 512U, b, 512U, 512U, true).Found,
            "ClearExternalPointers drops borrowed slot B");
    const auto hitOwned = borrowed.Find(1U, kInvalid, 512U, c, 512U, 512U, true);
    Require(hitOwned.Found && hitOwned.Address == 0x23000U,
            "ClearExternalPointers preserves owned slot in same frame");
    // Pure borrowed frame resets cleanly when all slots are cleared.
    borrowed.Remember(2U, 0x24000U, 512U, 512U, a, 512U, true, nullptr, true);
    Require(borrowed.Find(2U, kInvalid, 512U, a, 512U, 512U, true).Found,
            "borrowed slot hits on new frame");
    borrowed.ClearExternalPointers();
    Require(!borrowed.Find(2U, kInvalid, 512U, a, 512U, 512U, true).Found,
            "ClearExternalPointers invalidates pure borrowed frame");
  }
}

void TestCachesAbCycleVariant() {
  using namespace Fast::PicaAbCycle;
  const auto cfg = ParseConfig("8 caches");
  Require(cfg.Enabled && cfg.Variants.size() == 1U &&
              cfg.Variants[0].Bits == kCaches &&
              std::string_view(cfg.Variants[0].Name) == "caches",
          "ParseConfig(\"8 caches\") must resolve kCaches");

  const uint32_t savedBits = gState.Bits.load();
  const uint32_t savedMenuBits = gState.MenuBits.load();
  const uint32_t savedMenuTouched = gState.MenuTouched.load();
  struct RestoreAbCycle {
    uint32_t Bits, MenuBits, MenuTouched;
    ~RestoreAbCycle() {
      gState.Bits.store(Bits);
      gState.MenuBits.store(MenuBits);
      gState.MenuTouched.store(MenuTouched);
    }
  } restore{savedBits, savedMenuBits, savedMenuTouched};

  gState.MenuBits.store(0U);
  gState.MenuTouched.store(0U);
  gState.Bits.store(0U);
  Require(!UseNewCaches(), "UseNewCaches should be false in base state (v68 sizes)");
  gState.Bits.store(kCaches);
  Require(UseNewCaches(), "UseNewCaches should be true when kCaches is active");

  // PicaStageCache must resolve identically when toggling kCaches mid-run.
  Fast::Deko3d::PicaStageCache<int> stages;
  std::array<int, 80> payloads{};
  for (int i = 0; i < 80; ++i) payloads[static_cast<size_t>(i)] = i + 1;
  for (int round = 0; round < 4; ++round) {
    gState.Bits.store((round & 1) != 0 ? kCaches : 0U);
    for (int i = 0; i < 80; ++i) {
      const Fast::Renderer3ds::PicaShaderSourceIdentity id{
          static_cast<uint64_t>(i + 1), static_cast<uint64_t>(i * 31 + 7), 128U};
      const int* got = stages.Get(id, [&]() { return &payloads[static_cast<size_t>(i)]; });
      Require(got == &payloads[static_cast<size_t>(i)],
              "PicaStageCache returned wrong stage across kCaches toggle");
    }
  }
  Require(stages.Resolutions() == 80U,
          "PicaStageCache must resolve each identity once across kCaches toggles");
}

void TestDeko3dLatencyDefaults() {
  using namespace Fast::Deko3d;
  bool ignoredFour = false;
  Require(ResolveDeko3dSwapchainImages(false, "", false, "", &ignoredFour) == 3U && !ignoredFour,
          "default swapchain count must be 3");
  Require(ResolveDeko3dSwapchainImages(true, "2\n", false, "", &ignoredFour) == 2U && !ignoredFour,
          "explicit swapchain count 2 must be honoured");
  Require(ResolveDeko3dSwapchainImages(true, " 3 \r\n", false, "", &ignoredFour) == 3U && !ignoredFour,
          "explicit swapchain count 3 must be honoured");
  Require(ResolveDeko3dSwapchainImages(true, "4\n", false, "", &ignoredFour) == 3U && ignoredFour,
          "legacy swapchain count 4 must migrate to 3 unless force-four is set");
  Require(ResolveDeko3dSwapchainImages(true, "4\n", true, "1\n", &ignoredFour) == 4U && !ignoredFour,
          "config/deko3d_swapchain_4=1 must force 4 swapchain images");
  Require(ResolveDeko3dSwapchainImages(false, "", true, "", &ignoredFour) == 4U && !ignoredFour,
          "empty config/deko3d_swapchain_4 must force 4 swapchain images");
  Require(ResolveDeko3dSwapchainImages(true, "4\n", true, "0\n", &ignoredFour) == 3U && ignoredFour,
          "config/deko3d_swapchain_4=0 must not force 4 swapchain images");

  Require(!ResolveDeko3dWindowCompression(false, ""),
          "window compression must default off");
  Require(!ResolveDeko3dWindowCompression(true, "0\n"),
          "window compression 0 must stay off");
  Require(!ResolveDeko3dWindowCompression(true, ""),
          "empty window compression file must stay off");
  Require(ResolveDeko3dWindowCompression(true, " 1\n"),
          "window compression 1 must opt back in");

  Require(ResolveDeko3dEarlyTail(false, ""),
          "early tail must default on");
  Require(ResolveDeko3dEarlyTail(true, ""),
          "empty early tail file must stay on");
  Require(ResolveDeko3dEarlyTail(true, "1\n"),
          "early tail 1 must stay on");
  Require(!ResolveDeko3dEarlyTail(true, " 0\n"),
          "early tail 0 must disable");

  Require(!Deko3dIsEarlyTailLate(true, 0ULL, 1'200'000ULL),
          "on-time early tail must never report late");
  Require(Deko3dIsEarlyTailLate(false, 0ULL, 1'200'000ULL),
          "unfinished early tail without display-release wait must report late");
  Require(!Deko3dIsEarlyTailLate(false, 12'200'000ULL, 1'300'000ULL),
          "pipelined display-release wait (>= 1.5 ms) with fast tail must not report gpu_late");
  Require(Deko3dIsEarlyTailLate(false, 2'000'000ULL, 9'000'000ULL),
          "abnormally slow scanout tail (>= 8 ms) after display-release wait must still report late");
  Require(!Deko3dIsEarlyTailLate(false, 0ULL, 1'200'000ULL, 13'000'000ULL),
          "light frame (< 14.0 ms total GPU busy) with normal tail must not false-trigger gpu_late");
  Require(Deko3dIsEarlyTailLate(false, 0ULL, 1'200'000ULL, 14'500'000ULL),
          "heavy frame (>= 14.0 ms total GPU busy) without display-release wait must report late");

  Require(ResolveDeko3dAlphaZeroDrop(false, ""),
          "alpha zero drop must default on");
  Require(ResolveDeko3dAlphaZeroDrop(true, ""),
          "empty alpha zero drop file must stay on");
  Require(ResolveDeko3dAlphaZeroDrop(true, "1\n"),
          "alpha zero drop 1 must stay on");
  Require(!ResolveDeko3dAlphaZeroDrop(true, " 0\n"),
          "alpha zero drop 0 must disable");
}

void TestIs2dUiOrArtworkDrawPlan() {
  using namespace Fast::Deko3d;
  using Domain = Fast::Renderer3ds::PicaCompositionDomain;
  using Layer = Fast::Renderer3ds::PicaCompositionLayer;
  using Compare = Fast::Renderer3ds::PicaCompareFunction;

  auto makeDraw = []() {
    Fast::Renderer3ds::PicaDrawView draw{};
    draw.FramebufferWidth = 240U;
    draw.FramebufferHeight = 400U;
    draw.CompositionDomain = Domain::Scene;
    draw.Composition.Layer = Layer::Unknown;
    return draw;
  };

  // WidescreenPlacement == 2 is always 2D UI/HUD regardless of depth state.
  {
    auto d = makeDraw();
    d.WidescreenPlacement = 2U;
    d.DepthTestEnabled = true;
    d.DepthWriteEnabled = true;
    d.DepthCompare = Compare::LessOrEqual;
    Require(IsPica2dUiOrArtworkDrawPlan(d), "placement 2 with depth enabled is 2D UI");
  }

  // WidescreenPlacement == 1: 3D world draws have an effective depth compare
  // (DepthTestEnabled && DepthCompare != Always) and must classify as 3D
  // (false), while depthless 2D layouts including 0x1F40 folded writes
  // (DepthTestEnabled=true, DepthWriteEnabled=true, DepthCompare=Always)
  // classify as 2D UI/artwork (true).
  {
    auto d = makeDraw();
    d.WidescreenPlacement = 1U;
    d.DepthTestEnabled = true;
    d.DepthWriteEnabled = true;
    d.DepthCompare = Compare::LessOrEqual;
    Require(!IsPica2dUiOrArtworkDrawPlan(d),
            "placement 1 with effective DepthTestEnabled and DepthWriteEnabled is 3D");
    Require(IsPica3dWorldDrawForFxaa(d, false, false),
            "placement 1 real 3D draw triggers FXAA Saw3dDrawSinceClear");
    Require(!IsPica3dWorldDrawForFxaa(d, false, true),
            "wipe-capture copy reference never triggers FXAA Saw3dDrawSinceClear");

    d.DepthWriteEnabled = false;
    Require(!IsPica2dUiOrArtworkDrawPlan(d),
            "placement 1 with effective DepthTestEnabled only is 3D");
    // Even if c4-c7 carries an affine 4x4 modelview matrix (w-row 0,0,0,1),
    // placement 1 with effective depth test enabled must still classify as 3D.
    std::array<uint8_t, Fast::Sm3dl::kPicaPackedVertexFloatOffset + 8U * Fast::Sm3dl::kPicaPackedVec4Bytes> vtxUbo{};
    const std::array<float, 16> affineRows = {
        1.0F, 0.0F, 0.0F, 0.0F,
        0.0F, 1.0F, 0.0F, 0.0F,
        0.0F, 0.0F, 1.0F, 0.0F,
        0.0F, 0.0F, 0.0F, 1.0F,
    };
    std::memcpy(vtxUbo.data() + Fast::Sm3dl::kPicaPackedVertexFloatOffset + 4U * Fast::Sm3dl::kPicaPackedVec4Bytes,
                affineRows.data(), sizeof(affineRows));
    d.VertexUniformBytes = vtxUbo;
    Require(!IsPica2dUiOrArtworkDrawPlan(d),
            "placement 1 with effective DepthTestEnabled stays 3D even with affine c4-c7");

    // PICA 0x1F40 layout draws (requestedDepthTest=false, requestedDepthWrite=true)
    // decode as DepthTestEnabled=true, DepthWriteEnabled=true, DepthCompare=Always.
    d.DepthTestEnabled = true;
    d.DepthWriteEnabled = true;
    d.DepthCompare = Compare::Always;
    Require(IsPica2dUiOrArtworkDrawPlan(d),
            "placement 1 with DepthTestEnabled=true, DepthWriteEnabled=true, DepthCompare=Always is 2D UI");
    Require(!IsPica3dWorldDrawForFxaa(d, true, false) && !IsPica3dWorldDrawForFxaa(d, false, false),
            "DepthCompare=Always layout draw never triggers FXAA Saw3dDrawSinceClear");

    d.DepthTestEnabled = false;
    d.DepthWriteEnabled = true;
    d.DepthCompare = Compare::Less;
    Require(IsPica2dUiOrArtworkDrawPlan(d),
            "placement 1 with DepthTestEnabled=false has no effective depth test and is 2D UI");

    d.DepthTestEnabled = false;
    d.DepthWriteEnabled = false;
    Require(IsPica2dUiOrArtworkDrawPlan(d),
            "placement 1 with DepthTestEnabled=false and DepthWriteEnabled=false is 2D artwork");
  }

  // Explicit layers/domains and small offscreen targets still take precedence.
  {
    auto d = makeDraw();
    d.Composition.Layer = Layer::OpaqueWorld;
    d.WidescreenPlacement = 2U;
    Require(!IsPica2dUiOrArtworkDrawPlan(d), "explicit OpaqueWorld layer is never 2D UI");
    Require(IsPica3dWorldDrawForFxaa(d, false, false), "explicit OpaqueWorld layer triggers FXAA");
    Require(!IsPica3dWorldDrawForFxaa(d, false, true), "copy reference suppresses explicit layer FXAA");

    d.Composition.Layer = Layer::Ui;
    d.DepthTestEnabled = true;
    d.DepthCompare = Compare::Less;
    Require(IsPica2dUiOrArtworkDrawPlan(d), "explicit Ui layer is always 2D UI");

    auto small = makeDraw();
    small.FramebufferWidth = 128U;
    small.FramebufferHeight = 128U;
    small.WidescreenPlacement = 2U;
    Require(!IsPica2dUiOrArtworkDrawPlan(small), "small offscreen target is never 2D UI");
  }

  // WidescreenPlacement == 0 retains orthographic projection and stencil checks.
  {
    auto d = makeDraw();
    d.WidescreenPlacement = 0U;
    d.DepthTestEnabled = true;
    d.DepthWriteEnabled = true;
    d.DepthCompare = Compare::Less;
    Require(!IsPica2dUiOrArtworkDrawPlan(d), "placement 0 with effective depth test and no ortho is 3D");
    d.DepthCompare = Compare::Always;
    Require(IsPica2dUiOrArtworkDrawPlan(d),
            "placement 0 with 0x1F40 DepthCompare=Always and no stencil is 2D UI");
    d.DepthTestEnabled = false;
    d.DepthWriteEnabled = false;
    d.Stencil.Enabled = true;
    Require(!IsPica2dUiOrArtworkDrawPlan(d), "placement 0 with stencil and no ortho is not 2D UI");
    d.Stencil.Enabled = false;
    Require(IsPica2dUiOrArtworkDrawPlan(d), "placement 0 depthless without stencil is 2D");
  }
}

void TestCompiledDkshRamCache() {
  using namespace Fast::Deko3d;
  CompiledDkshRamCache cache(64U);
  Require(cache.MaxBytes() == 64U && cache.Count() == 0U && cache.TotalBytes() == 0U,
          "fresh RAM cache starts empty with configured cap");
  Require(!cache.Put(1U, {}), "empty DKSH blob is rejected");
  Require(!cache.Put(2U, std::vector<uint8_t>(65U, 0xABU)), "blob larger than cap is rejected");
  Require(cache.Put(10U, std::vector<uint8_t>{1U, 2U, 3U, 4U}), "inserts first DKSH blob");
  Require(cache.Put(20U, std::vector<uint8_t>(40U, 0x55U)), "inserts second DKSH blob");
  Require(cache.Count() == 2U && cache.TotalBytes() == 44U, "tracks entry count and total bytes");
  // Updating an existing key adjusts TotalBytes cleanly.
  Require(cache.Put(10U, std::vector<uint8_t>(24U, 0x77U)), "overwrites existing key within cap");
  Require(cache.Count() == 2U && cache.TotalBytes() == 64U, "overwrite updates total bytes exactly");
  Require(!cache.Put(30U, std::vector<uint8_t>{9U}), "insert past cap is rejected cleanly");
  std::vector<uint8_t> taken;
  Require(cache.Take(10U, taken) && taken.size() == 24U && taken[0] == 0x77U,
          "Take returns updated bytes and removes entry");
  Require(cache.Count() == 1U && cache.TotalBytes() == 40U, "Take decrements count and bytes");
  Require(!cache.Take(10U, taken), "second Take for same key misses");
  Require(cache.Put(30U, std::vector<uint8_t>(20U, 0x33U)), "freed capacity allows new insert");
  cache.Erase(20U);
  Require(cache.Count() == 1U && cache.TotalBytes() == 20U, "Erase removes entry and reclaims bytes");
  cache.Clear();
  Require(cache.Count() == 0U && cache.TotalBytes() == 0U, "Clear empties RAM cache");
}

void TestLightingProgramPackHashPin() {
  using namespace Fast::Deko3d;
  using namespace Fast::Renderer3ds;
  // Pin every GLSL lighting helper string from pica_lighting_program.h to its
  // exact v0.2.0 text hash so minor updates cannot silently invalidate users'
  // precompiled deko3d shader packs.
  Require(ShaderTextKey(ShaderStage::Fragment, PicaLightingProgramDeclaration) == 0x53E766EBD2740D83ULL,
          "PicaLightingProgramDeclaration must match v0.2.0 shader pack hash");
  Require(ShaderTextKey(ShaderStage::Fragment, PicaLightingArithmeticFunctions) == 0xA41B125C37ABF85BULL,
          "PicaLightingArithmeticFunctions must match v0.2.0 shader pack hash");
  Require(ShaderTextKey(ShaderStage::Fragment, PicaLightingProgramFunctions) == 0x7E71F1EC4217E37DULL,
          "PicaLightingProgramFunctions must match v0.2.0 shader pack hash");
  Require(ShaderTextKey(ShaderStage::Fragment, PicaLightingProgramBody) == 0x80488A0AC190ABCBULL,
          "PicaLightingProgramBody must match v0.2.0 shader pack hash");
  Require(ShaderTextKey(ShaderStage::Fragment, PicaLightingUniformProgramFunctions) == 0xA9208332B4130345ULL,
          "PicaLightingUniformProgramFunctions must match v0.2.0 shader pack hash");
  Require(ShaderTextKey(ShaderStage::Fragment, PicaLightingUniformProgramBody) == 0x821EA29C6C9EC023ULL,
          "PicaLightingUniformProgramBody must match v0.2.0 shader pack hash");
}

void TestCompactMipPlanAndLargeStagingPool() {
  using namespace Fast::Deko3d;
  std::array<PicaMipPlan, kMaxPicaMipLevels> r8Mips{};
  const uint32_t r8Total = PlanPicaPackedMips(64U, 32U, 3U, 1U, 256U, r8Mips);
  Require(r8Total == 2048U + 512U + 128U, "R8 3-level mip plan aligns each level to 256 bytes");
  Require(r8Mips[0].Offset == 0U && r8Mips[0].Bytes == 2048U, "R8 level 0 layout");
  Require(r8Mips[1].Offset == 2048U && r8Mips[1].Bytes == 512U, "R8 level 1 layout");
  Require(r8Mips[2].Offset == 2560U && r8Mips[2].Bytes == 128U, "R8 level 2 layout");

  std::array<PicaMipPlan, kMaxPicaMipLevels> rg8Mips{};
  const uint32_t rg8Total = PlanPicaPackedMips(32U, 32U, 2U, 2U, 256U, rg8Mips);
  Require(rg8Total == 2048U + 512U, "RG8 2-level mip plan matches 2 bpp");
  Require(PlanPicaPackedMips(32U, 32U, 1U, 3U, 256U, rg8Mips) == 0U, "unsupported 3 bpp is rejected");

  Require(AllowsLargeTextureUpload(0U, 10ULL << 20, 4ULL << 20), "first upload on empty frame always proceeds");
  Require(AllowsLargeTextureUpload(2ULL << 20, 2ULL << 20, 4ULL << 20), "combined upload within budget proceeds");
  Require(!AllowsLargeTextureUpload(2ULL << 20, 3ULL << 20, 4ULL << 20), "combined upload over budget defers");
  Require(AllowsReplacementTextureUpload(0U, 16ULL << 20, 2ULL << 20, 0U, 2'000'000ULL),
          "first replacement upload on empty frame always proceeds");
  Require(AllowsReplacementTextureUpload(1ULL << 20, 1ULL << 20, 2ULL << 20, 1'000'000ULL, 2'000'000ULL),
          "replacement upload within byte and time budgets proceeds");
  Require(!AllowsReplacementTextureUpload(1ULL << 20, 1ULL << 20, 2ULL << 20, 2'000'000ULL, 2'000'000ULL),
          "replacement upload defers once per-frame time budget is exhausted");
  Require(!AllowsReplacementTextureUpload(1ULL << 20, 2ULL << 20, 2ULL << 20, 500'000ULL, 2'000'000ULL),
          "replacement upload defers once per-frame byte budget is exhausted");
  Require(!ShouldDeferOptionalTextureUpload(false, 500'000ULL, 128ULL << 10, 0U),
          "quiet frame does not defer optional HD texture upgrades");
  Require(ShouldDeferOptionalTextureUpload(false, kDeferOptionalUploadNativeTexNs, 0U, 0U),
          "heavy native texture burst defers optional HD upgrade by one frame");
  Require(ShouldDeferOptionalTextureUpload(false, 0U, kDeferOptionalUploadGeometryBytes, 1U),
          "heavy geometry upload burst defers optional HD upgrade by one frame");
  Require(!ShouldDeferOptionalTextureUpload(true, kDeferOptionalUploadNativeTexNs * 4U,
                                            kDeferOptionalUploadGeometryBytes * 4U, 0U),
          "boosted title/preview uploads never defer during bursts");
  Require(!ShouldDeferOptionalTextureUpload(false, kDeferOptionalUploadNativeTexNs * 4U,
                                            kDeferOptionalUploadGeometryBytes * 4U,
                                            kMaxConsecutiveOptionalUploadDefers),
          "consecutive deferral cap guarantees forward progress");

  Require(RoundLargeStagingAllocationBytes(3U << 20) == (4U << 20), "3 MiB rounds to 4 MiB tier");
  Require(RoundLargeStagingAllocationBytes(5U << 20) == (6U << 20), "5 MiB rounds to 6 MiB tier");
  Require(RoundLargeStagingAllocationBytes(10U << 20) == (12U << 20), "10 MiB rounds to 12 MiB tier");
  Require(RoundLargeStagingAllocationBytes(16U << 20) == (16U << 20), "16 MiB hits 16 MiB tier");
  Require(RoundLargeStagingAllocationBytes(20U << 20) == (24U << 20), "20 MiB rounds to 24 MiB tier for 4K mips");
  Require(RoundLargeStagingAllocationBytes(28U << 20) == (28U << 20), "above 24 MiB preserves aligned size");

  const std::array<PicaLargeStagingSlotMeta, 2> slots{{
      {6U << 20, 100U},
      {12U << 20, 99U},
  }};
  // Pre-warmed (never-used) slots are immediately GPU-free on frame 0 and not idle-expired.
  Require(IsLargeStagingSlotGpuFree(kLargeStagingNeverUsedFrame, 0U, 2U) &&
              !IsLargeStagingSlotIdleExpired(kLargeStagingNeverUsedFrame, 10000U),
          "pre-warmed never-used staging slot is immediately usable on frame 0");
  // Frame 101 with 2 frames in flight: slot 0 (frame 100) still in flight; slot 1 (frame 99) free.
  Require(SelectReusableLargeStagingSlot(slots, 5U << 20, 101U, 2U) == 1U, "picks GPU-free 12 MiB slot");
  // Frame 102: both slots GPU-free; picks smallest fitting slot (6 MiB) for a 5 MiB upload.
  Require(SelectReusableLargeStagingSlot(slots, 5U << 20, 102U, 2U) == 0U, "picks smallest fitting GPU-free slot");
  Require(SelectReusableLargeStagingSlot(slots, 10U << 20, 102U, 2U) == 1U, "picks 12 MiB slot for 10 MiB upload");
  Require(SelectReusableLargeStagingSlot(slots, 16U << 20, 102U, 2U) == 2U, "misses when no slot fits");
  Require(SelectReplaceableLargeStagingSlot(slots, 101U, 2U) == 1U, "replaces only GPU-free slot at frame 101");
  Require(SelectReplaceableLargeStagingSlot(slots, 102U, 2U) == 0U, "replaces smallest GPU-free slot at frame 102");
  Require(SelectReplaceableLargeStagingSlot(slots, 100U, 2U) == 2U, "replaces nothing when all slots in flight");
  Require(!IsLargeStagingSlotIdleExpired(100U, 399U, 300U), "slot stays warm before idle threshold");
  Require(IsLargeStagingSlotIdleExpired(100U, 400U, 300U), "slot expires at idle threshold");
  Require(kLargeStagingIdleFrames >= 3600U, "default large staging idle window covers 60 seconds");
  const std::array<PicaLargeStagingSlotMeta, 3> retainSlots{{
      {4U << 20, 10U},
      {12U << 20, 10U},
      {24U << 20, 10U},
  }};
  Require(SelectRetainedWarmLargeStagingSlot(retainSlots) == 1U,
          "retains largest warm staging block within permanent 16 MiB cap");
  const std::array<PicaLargeStagingSlotMeta, 1> oversizedOnly{{{24U << 20, 10U}}};
  Require(SelectRetainedWarmLargeStagingSlot(oversizedOnly) == 1U,
          "does not permanently retain staging blocks above 16 MiB cap");
}

void TestStageMetaCache() {
  using Fast::Deko3d::ShaderStage;
  using Fast::Deko3d::StageMetaCache;
  StageMetaCache cache;
  Require(cache.Count() == 0U, "stage meta cache starts empty");
  Require(cache.Insert(ShaderStage::Vertex, 0x1111222233334444ULL, 512U, 0xAAAABBBBCCCCDDDDULL, 1024U),
          "vertex stage meta inserts");
  Require(cache.Insert(ShaderStage::Fragment, 0x5555666677778888ULL, 2048U, 0x123456789ABCDEF0ULL, 384U),
          "fragment stage meta inserts");
  Require(!cache.Insert(ShaderStage::Vertex, 0x1111222233334444ULL, 512U, 0xAAAABBBBCCCCDDDDULL, 1024U),
          "identical stage meta insert is a no-op");
  Require(!cache.Insert(ShaderStage::Vertex, 0U, 512U, 0x1234ULL, 64U),
          "zero canonical hash is rejected");

  const auto bytes = cache.Serialize(/*fastMode=*/true, /*packCount=*/5954U);
  StageMetaCache loaded;
  Require(loaded.Deserialize(bytes, /*expectedFastMode=*/true, /*expectedPackCount=*/5954U),
          "valid stage meta cache deserializes");
  Require(loaded.Count() == 2U, "deserialized stage meta count matches");
  uint64_t dkshKey = 0U;
  size_t usedBytes = 0U;
  Require(loaded.Find(ShaderStage::Vertex, 0x1111222233334444ULL, 512U, dkshKey, usedBytes) &&
              dkshKey == 0xAAAABBBBCCCCDDDDULL && usedBytes == 1024U,
          "vertex stage meta round-trips");
  Require(loaded.Find(ShaderStage::Fragment, 0x5555666677778888ULL, 2048U, dkshKey, usedBytes) &&
              dkshKey == 0x123456789ABCDEF0ULL && usedBytes == 384U,
          "fragment stage meta round-trips");
  Require(!loaded.Find(ShaderStage::Fragment, 0x1111222233334444ULL, 512U, dkshKey, usedBytes),
          "stage mismatch does not alias");
  Require(!loaded.Deserialize(bytes, /*expectedFastMode=*/false, /*expectedPackCount=*/5954U),
          "fast-mode mismatch rejects cache");
  Require(!loaded.Deserialize(bytes, /*expectedFastMode=*/true, /*expectedPackCount=*/1617U),
          "pack-count mismatch rejects cache");
  auto corrupt = bytes;
  corrupt.back() ^= 0xFFU;
  Require(!loaded.Deserialize(corrupt, /*expectedFastMode=*/true, /*expectedPackCount=*/5954U),
          "corrupted payload checksum rejects cache");
}

void TestPreservedScanoutFlipAndUploadBudget() {
  using namespace Fast::Deko3d;
  // Standard 3DS swizzled display transfer flags (e.g. 0x00002200) must invert
  // Y on scanout so preserved displays never mirror left-to-right across
  // savestate loads or dock transitions.
  Require(PicaTransferFlipFromFlags(0x00002200U), "swizzled PICA transfer requires flip");
  Require(!PicaTransferFlipFromFlags(0x00002201U), "bit 0 toggles swizzled PICA transfer flip");
  Require(!PicaTransferFlipFromFlags(0x00002220U), "dont_swizzle without linear clears flip");
  Require(!PicaTransferFlipFromFlags(0x00002222U), "linear + dont_swizzle clears flip");
  Require(PicaTransferFlipFromFlags(0x00002223U), "linear + dont_swizzle + flip bit sets flip");
  for (uint32_t flags : {0x00002200U, 0x00002201U, 0x00002202U, 0x00002220U, 0x00002222U, 0x00002223U}) {
    Fast::Renderer3ds::PicaDisplayTransferView view{};
    view.InputPhysicalAddress = 0x180bb880U;
    view.OutputPhysicalAddress = 0x18300000U;
    view.InputWidth = 240U;
    view.InputHeight = 400U;
    view.OutputWidth = 240U;
    view.OutputHeight = 400U;
    view.Flags = flags;
    const PicaTransferPlan plan = PlanPicaTransfer(view, 240U, 400U, 1.0F, 1.0F, 240U, 400U);
    Require(plan.Valid && plan.Flip == PicaTransferFlipFromFlags(flags),
            "PicaTransferFlipFromFlags matches PlanPicaTransfer");
  }
  Require(EffectiveReplacementBytesPerFrame(true) >= (64ULL << 20),
          "boosted UI replacement byte budget covers multi-part HD title logos on frame 1");
  Require(EffectiveReplacementUploadBudgetNs(true) >= 20'000'000ULL,
          "boosted UI replacement time budget covers multi-part HD title logos on frame 1");
}

void TestSlabDirtyTracker() {
  using namespace Fast::Deko3d;
  SlabDirtyTracker<16U << 20, 16U> tracker;
  std::vector<std::pair<uint32_t, uint32_t>> spans;
  const auto flush = [&]() {
    spans.clear();
    tracker.FlushAndReset([&](uint32_t offset, uint32_t size) { spans.emplace_back(offset, size); });
  };
  Require(!tracker.Dirty(), "fresh tracker is clean");
  // Empty / degenerate / out-of-range marks stay clean.
  tracker.Mark(0x100U, 0x100U);
  tracker.Mark(0x200U, 0x100U);
  tracker.Mark(16U << 20, (16U << 20) + 64U);
  Require(!tracker.Dirty(), "degenerate marks stay clean");
  flush();
  Require(spans.empty(), "clean tracker emits no flushes");

  // Single small write: exact byte span flushed (zero over-flush).
  tracker.Mark(0x100U, 0x340U);
  Require(tracker.Dirty(), "single mark sets dirty");
  flush();
  Require(spans.size() == 1U && spans[0].first == 0x100U && spans[0].second == 0x240U,
          "single small write flushes exact clamped range");
  Require(!tracker.Dirty(), "flush resets dirty state");

  // 285 contiguous buffers spanning 12 MiB coalesce into 1 single flush.
  uint32_t cursor = 0x00100000U;
  for (uint32_t i = 0U; i < 285U; ++i) {
    const uint32_t sz = 0x0000A800U; // ~42 KiB each -> ~11.7 MiB total
    tracker.Mark(cursor, cursor + sz);
    cursor += sz;
  }
  flush();
  Require(spans.size() == 1U && spans[0].first == 0x00100000U && spans[0].second == cursor - 0x00100000U,
          "285 contiguous geometry uploads coalesce into one flush");

  // Disjoint allocations separated by an ~11.9 MiB clean gap emit 2 flushes.
  tracker.Mark(0x00001000U, 0x00002000U);
  tracker.Mark(0x00C01000U, 0x00C02000U);
  flush();
  Require(spans.size() == 2U &&
              spans[0].first == 0x00001000U && spans[0].second == 0x0000F000U &&
              spans[1].first == 0x00C00000U && spans[1].second == 0x00002000U,
          "disjoint dirty allocations skip multi-MiB clean gap");

  // Allocation touching the very end of the 16 MiB slab.
  tracker.Mark(0x00FFF000U, 0x01000000U);
  flush();
  Require(spans.size() == 1U && spans[0].first == 0x00FFF000U && spans[0].second == 0x00001000U,
          "end-of-slab dirty range flushes without overflow");
}

void TestStageFallbackWhilePrimaryCompiles() {
  using namespace Fast::Deko3d;
  using Fast::Renderer3ds::PicaShaderSourceIdentity;

  int fallbackShader = 6;
  int primaryShader = 7;
  constexpr uint64_t kPrimaryKey = 0x7777777777777777ULL;
  constexpr size_t kFallbackBytes = 320U;
  constexpr size_t kPrimaryBytes = 336U;
  const PicaShaderSourceIdentity id{0x1234ULL, 0x5678ULL, 512U};

  PicaStageCache<int> cache;
  std::unordered_map<PicaShaderSourceIdentity, PicaPendingStage<int>, PicaShaderIdentityHash> pending;

  bool primaryReady = false;
  bool primaryFailed = false;
  int blockingPollCalls = 0;
  int nonBlockingPollCalls = 0;
  int freshResolveCalls = 0;

  auto pollPending = [&](uint64_t key, bool block, uint64_t waitLimitNs, bool *failed) -> const int * {
    Require(key == kPrimaryKey, "fallback poll received wrong primary key");
    if (block || waitLimitNs != 0U) {
      ++blockingPollCalls;
    } else {
      ++nonBlockingPollCalls;
    }
    if (failed != nullptr) *failed = primaryFailed;
    return primaryReady ? &primaryShader : nullptr;
  };
  auto resolveFresh = [&](PicaPendingStage<int> &pendingInfo) -> PicaStageEntry<int> {
    ++freshResolveCalls;
    pendingInfo = {kPrimaryKey, kPrimaryBytes, &fallbackShader, kFallbackBytes};
    return {&fallbackShader, kFallbackBytes, true};
  };

  // 1. First acquire while primary is compiling and fallback is ready: returns
  //    fallback immediately (non-null -> draw NOT skipped), zero blocking,
  //    primary stays queued in pending map.
  const auto first = ResolvePicaStageWithFallback(cache, pending, id, /*block=*/true, kUnlimitedWaitNs,
                                                  pollPending, resolveFresh);
  Require(first.Shader == &fallbackShader && first.UsedUniformBytes == kFallbackBytes && first.Pending &&
              freshResolveCalls == 1 && blockingPollCalls == 0 && pending.size() == 1U && cache.Size() == 0U,
          "first acquire with ready fallback must return fallback without blocking or caching");

  // 2. Subsequent acquire while primary still compiling (even with block=true):
  //    must poll non-blocking and keep returning fallback without skipping draws.
  const auto second = ResolvePicaStageWithFallback(cache, pending, id, /*block=*/true, kUnlimitedWaitNs,
                                                   pollPending, resolveFresh);
  Require(second.Shader == &fallbackShader && second.UsedUniformBytes == kFallbackBytes && second.Pending &&
              blockingPollCalls == 0 && nonBlockingPollCalls == 1 && freshResolveCalls == 1 &&
              pending.size() == 1U && cache.Size() == 0U,
          "pending acquire with ready fallback must never block and must return fallback");

  // 3. Background compile finishes: next acquire hot-swaps to primary, caches
  //    it permanently, and removes it from pending map.
  primaryReady = true;
  const auto third = ResolvePicaStageWithFallback(cache, pending, id, /*block=*/true, kUnlimitedWaitNs,
                                                  pollPending, resolveFresh);
  Require(third.Shader == &primaryShader && third.UsedUniformBytes == kPrimaryBytes && !third.Pending &&
              blockingPollCalls == 0 && pending.empty() && cache.Size() == 1U,
          "completed primary shader did not hot-swap seamlessly from fallback");

  // 4. Subsequent acquire hits PicaStageCache directly without polling or resolving.
  const int pollsBefore = nonBlockingPollCalls;
  const auto fourth = ResolvePicaStageWithFallback(cache, pending, id, /*block=*/true, kUnlimitedWaitNs,
                                                   pollPending, resolveFresh);
  Require(fourth.Shader == &primaryShader && fourth.UsedUniformBytes == kPrimaryBytes && !fourth.Pending &&
              nonBlockingPollCalls == pollsBefore && freshResolveCalls == 1,
          "warm acquire after hot-swap did not hit stage cache");

  // 5. Compile failure with ready fallback: DrainPendingPicaStages pins fallback
  //    into cache instead of nullptr so draws still never skip.
  const PicaShaderSourceIdentity failId{0x9999ULL, 0xAAAAULL, 256U};
  pending.emplace(failId, PicaPendingStage<int>{kPrimaryKey + 1U, kPrimaryBytes, &fallbackShader, kFallbackBytes});
  DrainPendingPicaStages(cache, pending, [](uint64_t, bool *failed) -> const int * {
    if (failed != nullptr) *failed = true;
    return nullptr;
  });
  Require(pending.empty(), "DrainPendingPicaStages did not clear failed pending stage");
  const auto pinned = cache.GetEntry(failId, []() -> PicaStageEntry<int> { return {}; });
  Require(pinned.Shader == &fallbackShader && pinned.UsedUniformBytes == kFallbackBytes && !pinned.Pending,
          "failed primary compile did not retain ready fallback shader");
}

void TestGlyphOutlinePlan() {
  using namespace Fast::Deko3d;
  using E = Fast::Renderer3ds::NativeBlendEquation;
  using F = Fast::Renderer3ds::NativeBlendFactor;

  Fast::Renderer3ds::NativeBlendState alphaBlend{};
  alphaBlend.Enabled = true;
  alphaBlend.EquationRgb = E::Add;
  alphaBlend.EquationAlpha = E::Add;
  alphaBlend.SourceRgb = F::SourceAlpha;
  alphaBlend.DestRgb = F::OneMinusSourceAlpha;
  alphaBlend.SourceAlpha = F::One;
  alphaBlend.DestAlpha = F::OneMinusSourceAlpha;
  const auto merger = PlanPicaOutputMerger(alphaBlend, Fast::Renderer3ds::PicaLogicOperation::Copy, 0xFU);

  const auto normal = PlanPicaGlyphOutline(1.5F, 3.0F, merger, alphaBlend, false);
  Require(normal.Active && std::fabs(normal.ReachPixels - 4.5F) < 1e-4F &&
              std::fabs(normal.OuterWeight - 0.48F) < 1e-4F &&
              std::fabs(normal.InnerWeight - 0.88F) < 1e-4F &&
              std::fabs(normal.OuterToInnerRatio - (0.48F / 0.88F)) < 1e-4F,
          "glyph outline plan: default SrcAlpha weights and reach");

  // Verify the exact two-step GPU blend math:
  // innerWeight * max((outerWeight / innerWeight) * outerAlpha, innerAlpha)
  // == max(outerWeight * outerAlpha, innerWeight * innerAlpha) without
  // relying on DkBlendOp_Max honouring ConstAlpha blend factors.
  for (const float outerA : {0.0F, 0.25F, 0.5F, 1.0F}) {
    for (const float innerA : {0.0F, 0.25F, 0.5F, 1.0F}) {
      const float step1 = outerA * normal.OuterToInnerRatio;
      const float step2 = std::max(step1, innerA);
      const float combined = step2 * normal.InnerWeight;
      const float expected = std::max(normal.OuterWeight * outerA, normal.InnerWeight * innerA);
      Require(std::fabs(combined - expected) < 1e-5F,
              "glyph outline two-step scale-and-max math mismatch");
    }
  }

  // ConstantAlpha fade scales outline weights cleanly and skips when faded to zero.
  auto constFadeBlend = alphaBlend;
  constFadeBlend.SourceRgb = F::ConstantAlpha;
  constFadeBlend.DestRgb = F::OneMinusConstantAlpha;
  constFadeBlend.ConstantColor[3] = 0.5F;
  const auto constMerger = PlanPicaOutputMerger(constFadeBlend, Fast::Renderer3ds::PicaLogicOperation::Copy, 0xFU);
  const auto halfFade = PlanPicaGlyphOutline(1.0F, 2.0F, constMerger, constFadeBlend, false);
  Require(halfFade.Active && std::fabs(halfFade.OuterWeight - 0.24F) < 1e-4F &&
              std::fabs(halfFade.InnerWeight - 0.44F) < 1e-4F &&
              std::fabs(halfFade.OuterToInnerRatio - (0.48F / 0.88F)) < 1e-4F,
          "glyph outline plan: ConstantAlpha=0.5 scales outline weights");
  constFadeBlend.ConstantColor[3] = 0.0F;
  Require(!PlanPicaGlyphOutline(1.0F, 2.0F, constMerger, constFadeBlend, false).Active,
          "glyph outline plan: ConstantAlpha=0 skips outline pass");

  // ConstantColor fade scales by max RGB channel.
  auto constColorBlend = alphaBlend;
  constColorBlend.SourceRgb = F::ConstantColor;
  constColorBlend.ConstantColor[0] = 0.2F;
  constColorBlend.ConstantColor[1] = 0.4F;
  constColorBlend.ConstantColor[2] = 0.1F;
  constColorBlend.ConstantColor[3] = 1.0F;
  const auto colorFade = PlanPicaGlyphOutline(1.0F, 2.0F, constMerger, constColorBlend, false);
  Require(colorFade.Active && std::fabs(colorFade.InnerWeight - 0.88F * 0.4F) < 1e-4F,
          "glyph outline plan: ConstantColor scales by peak RGB");

  // Inactive on zero outline, depth-only, disabled blend, or empty write mask.
  Require(!PlanPicaGlyphOutline(0.0F, 2.0F, merger, alphaBlend, false).Active &&
              !PlanPicaGlyphOutline(1.0F, 2.0F, merger, alphaBlend, true).Active,
          "glyph outline plan: disabled on zero reach or depth-only");
  auto noMaskMerger = merger;
  noMaskMerger.ColorMask = 0U;
  auto noBlendMerger = merger;
  noBlendMerger.BlendEnable = false;
  Require(!PlanPicaGlyphOutline(1.0F, 2.0F, noMaskMerger, alphaBlend, false).Active &&
              !PlanPicaGlyphOutline(1.0F, 2.0F, noBlendMerger, alphaBlend, false).Active,
          "glyph outline plan: disabled without blend or colour write mask");
}

int main() {
  TestGlyphOutlinePlan();
  TestStageFallbackWhilePrimaryCompiles();
  TestPreservedScanoutFlipAndUploadBudget();
  TestSlabDirtyTracker();
  TestEarlySubmit();
  TestDeko3dLatencyDefaults();
  TestIs2dUiOrArtworkDrawPlan();
  TestCompiledDkshRamCache();
  TestCompactMipPlanAndLargeStagingPool();
  TestStageMetaCache();
  TestCompileOrder();
  TestRendererConfigSelection();
  TestShaderPack();
  TestLightingProgramPackHashPin();
  TestDkshScratch();
  TestCompiledCacheStamp();
  TestCommandGuard();
  TestProgramPick();
  TestStageCacheResolvesOnce();
  TestUniformDedupCache();
  TestCachesAbCycleVariant();
  TestSamplerAndTextureKeys();
  TestMipPlanAndSlots();
  TestTileHeight();
  TestSlabPool();
  TestVertexPlan();
  TestPipelineEnums();
  TestCullPlan();
  TestTargetsAndRects();
  TestFills();
  TestTransferAndScanout();
  TestLogSchedule();
  TestUiPlan();
  std::puts("sm3dl_deko3d_backend_tests: ok");
  return 0;
}
