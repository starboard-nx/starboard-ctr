// Pure parts of the deko3d backend (docs/DEKO3D_PROGRESSO.md): what runs
// without a GPU is tested here on the host.
#include "fast/backends/gfx_deko3d.h"
#include "fast/backends/gfx_deko3d_compile_order.h"
#include "fast/backends/gfx_deko3d_dirty_atlas_plan.h"
#include "fast/backends/gfx_deko3d_pica_pipeline.h"
#include "fast/backends/gfx_deko3d_pica_plan.h"
#include "fast/backends/pica_ab_cycle.h"
#include "fast/sm3dl/scene_presentation_policy.h"
#include "fast/backends/gfx_deko3d_programs.h"
#include "fast/backends/gfx_deko3d_shader_pack.h"
#include "fast/backends/gfx_deko3d_shader_cache_stamp.h"
#include "fast/backends/gfx_deko3d_ui_plan.h"
#include "fast/renderer3ds/pica_lighting_program.h"
#include "fast/renderer3ds/pica_proctex_program.h"
#include "sm3dl/renderer/azahar_texture_pack.h"
#include "sm3dl/renderer/ui_presentation_layout.h"
#include "../../../runtime/three_ds_recomp/src/fast/backends/gfx_deko3d_scanout_dksh.h"

#include <cstddef>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <string>
#include <deque>
#include <map>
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
  using Fast::Deko3d::CompiledCacheResetReason;
  using Fast::Deko3d::kCompiledCacheStampName;
  using Fast::Deko3d::kCompiledCacheVisibleStampName;
  using Fast::Deko3d::kDkshMagic;
  using Fast::Deko3d::ResetCompiledCacheForCompiler;
  const fs::path root = fs::temp_directory_path() / "sm3dl_deko3d_cache_stamp_test";
  const fs::path dir = root / "compiled";
  fs::remove_all(root);
  fs::create_directories(dir);
  const auto touch = [&](const char *name) { std::ofstream(dir / name) << "x"; };
  const auto makeValidDksh = [](uint32_t scratch) {
    std::vector<uint8_t> dksh(0x80, 0);
    Put32(dksh, 0, kDkshMagic);
    Put32(dksh, 4, 0x18);
    Put32(dksh, 8, 0x60);
    Put32(dksh, 12, 0x20);
    Put32(dksh, 16, 0x40);
    Put32(dksh, 20, 1);
    Put32(dksh, 0x40 + 8, 32);
    Put32(dksh, 0x40 + 20, scratch);
    return dksh;
  };
  touch("0123456789abcdef.dksh");
  touch("fedcba9876543210.dksh");
  touch("0123456789abcdef.dksh.tmp");
  touch("deko3d.pack");
  Require(!ResetCompiledCacheForCompiler(dir, "").Changed, "a build without UAM changes nothing");
  Require(fs::exists(dir / "0123456789abcdef.dksh"), "a build without UAM keeps the stages");
  auto reset = ResetCompiledCacheForCompiler(dir, "aaaaaaaaaaaaaaaa");
  Require(reset.Changed && !reset.Adopted && reset.Removed == 2U &&
              reset.Reason == CompiledCacheResetReason::MissingStamp,
          "no stamp and no sibling precompile stamp: unknown stages go");
  Require(!fs::exists(dir / "0123456789abcdef.dksh") && !fs::exists(dir / "fedcba9876543210.dksh"),
          "compiled stages removed");
  Require(fs::exists(dir / "0123456789abcdef.dksh.tmp") && fs::exists(dir / "deko3d.pack"),
          "other files stay");
  Require(fs::exists(dir / kCompiledCacheVisibleStampName) && fs::exists(dir / kCompiledCacheStampName),
          "both visible compiler.stamp and legacy .compiler are written");
  touch("1111111111111111.dksh");
  reset = ResetCompiledCacheForCompiler(dir, "aaaaaaaaaaaaaaaa");
  Require(!reset.Changed && fs::exists(dir / "1111111111111111.dksh"), "same compiler keeps its stages");

  // CRLF line endings in legacy .compiler (e.g. FTP ASCII transfer) must not wipe cache.
  fs::remove(dir / kCompiledCacheVisibleStampName);
  {
    std::ofstream out(dir / kCompiledCacheStampName, std::ios::binary | std::ios::trunc);
    out << "aaaaaaaaaaaaaaaa\r\n";
  }
  reset = ResetCompiledCacheForCompiler(dir, "aaaaaaaaaaaaaaaa");
  Require(!reset.Changed && fs::exists(dir / "1111111111111111.dksh") &&
              fs::exists(dir / kCompiledCacheVisibleStampName),
          "CRLF legacy .compiler preserves stages and heals visible compiler.stamp");

  // Visible compiler.stamp alone (after dotfile-stripping transfer) must preserve cache.
  fs::remove(dir / kCompiledCacheStampName);
  reset = ResetCompiledCacheForCompiler(dir, "aaaaaaaaaaaaaaaa");
  Require(!reset.Changed && fs::exists(dir / "1111111111111111.dksh") &&
              fs::exists(dir / kCompiledCacheStampName),
          "visible compiler.stamp preserves stages and restores legacy .compiler");

  // Missing both stamps in compiled/ WITH a matching sibling precompile-fast.stamp adopts
  // valid DKSH files instead of wiping them, while pruning truncated/corrupt blobs.
  fs::remove(dir / kCompiledCacheStampName);
  fs::remove(dir / kCompiledCacheVisibleStampName);
  {
    const auto validBlob = makeValidDksh(0U);
    std::ofstream good(dir / "2222222222222222.dksh", std::ios::binary | std::ios::trunc);
    good.write(reinterpret_cast<const char *>(validBlob.data()), static_cast<std::streamsize>(validBlob.size()));
    const auto badScratchBlob = makeValidDksh(65536U);
    std::ofstream badScratch(dir / "3333333333333333.dksh", std::ios::binary | std::ios::trunc);
    badScratch.write(reinterpret_cast<const char *>(badScratchBlob.data()),
                     static_cast<std::streamsize>(badScratchBlob.size()));
    std::ofstream sibling(root / "precompile-fast.stamp", std::ios::binary | std::ios::trunc);
    sibling << "recipe=6\r\nuam=aaaaaaaaaaaaaaaa\r\nfast=1\r\n";
  }
  reset = ResetCompiledCacheForCompiler(dir, "aaaaaaaaaaaaaaaa");
  Require(!reset.Changed && reset.Adopted && reset.Reason == CompiledCacheResetReason::AdoptedFromSiblingStamp &&
              reset.Removed == 2U,
          "matching sibling precompile stamp adopts valid stages and removes only invalid ones");
  Require(fs::exists(dir / "2222222222222222.dksh") && !fs::exists(dir / "1111111111111111.dksh") &&
              !fs::exists(dir / "3333333333333333.dksh"),
          "valid DKSH kept while corrupt and excess-scratch DKSH pruned");

  // Genuine compiler change still wipes all stages and updates both stamps.
  reset = ResetCompiledCacheForCompiler(dir, "bbbbbbbbbbbbbbbb");
  Require(reset.Changed && !reset.Adopted && reset.Removed == 1U &&
              reset.Reason == CompiledCacheResetReason::CompilerMismatch &&
              reset.PreviousIdentity == "aaaaaaaaaaaaaaaa" && !fs::exists(dir / "2222222222222222.dksh"),
          "another compiler removes stages and reports previous identity");
  std::string stamp;
  std::getline(std::ifstream(dir / ".compiler"), stamp);
  Require(stamp == "bbbbbbbbbbbbbbbb", "legacy .compiler names the new compiler");
  std::string visibleStamp;
  std::getline(std::ifstream(dir / "compiler.stamp"), visibleStamp);
  Require(visibleStamp == "bbbbbbbbbbbbbbbb", "visible compiler.stamp names the new compiler");
  fs::remove_all(root);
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
  // Fix #4: negative guest PICA LOD bias (authored for tiny 64x64 3DS textures)
  // is clamped to 0 on multi-level HD pack replacements to stop 4K ground/moss
  // shimmer, while native 3DS textures keep their exact guest LOD bias.
  auto sharpened = nearestUi;
  sharpened.LodBiasRaw = -512;
  const auto nativeSharpened = MakePicaSamplerKey(sharpened, 4);
  const auto hdPackNegBiasMips = MakePicaReplacementSamplerKey(sharpened, 1024, 1024, 6);
  const auto hdPackNegBiasSingle = MakePicaReplacementSamplerKey(sharpened, 1024, 1024, 1);
  Require(nativeSharpened.LodBiasRaw == -512 &&
              hdPackNegBiasMips.LodBiasRaw == 0 &&
              hdPackNegBiasSingle.LodBiasRaw == -512,
          "multi-level HD pack replacements clamp negative guest LOD bias to 0 while native/single-level stay untouched");
  {
    std::vector<uint8_t> fragUbo(Fast::Sm3dl::kPicaPackedFragmentTextureLodBiasOffset + 16U, 0U);
    const std::array<float, 4> guestBias{-1.5F, 0.75F, -0.5F, 0.0F};
    std::memcpy(fragUbo.data() + Fast::Sm3dl::kPicaPackedFragmentTextureLodBiasOffset, guestBias.data(),
                sizeof(guestBias));
    std::array<float, 4> patched{};
    // Native-only draw (mask 0): untouched.
    Require(!Fast::Deko3d::ClampPicaReplacementFragmentLodBias(fragUbo, 0x0U, patched),
            "native texture draw must not modify fragment_uniforms.texture_lod_bias");
    // Only slot 1 is a multi-level HD replacement (positive bias +0.75): untouched.
    Require(!Fast::Deko3d::ClampPicaReplacementFragmentLodBias(fragUbo, 0x2U, patched),
            "positive guest bias on multi-level replacement does not trigger negative clamp");
    // Slot 0 is multi-level HD replacement (negative -1.5), slot 2 is native (-0.5):
    // clamps slot 0 to 0.0 while leaving slot 1 (+0.75) and native slot 2 (-0.5) intact.
    Require(Fast::Deko3d::ClampPicaReplacementFragmentLodBias(fragUbo, 0x1U, patched) &&
                patched[0] == 0.0F && patched[1] == 0.75F && patched[2] == -0.5F && patched[3] == 0.0F,
            "ClampPicaReplacementFragmentLodBias must zero negative bias strictly on multi-level HD replacement slots");
    // Both slots 0 and 2 are multi-level HD replacements: clamps both to 0.0.
    Require(Fast::Deko3d::ClampPicaReplacementFragmentLodBias(fragUbo, 0x5U, patched) &&
                patched[0] == 0.0F && patched[1] == 0.75F && patched[2] == 0.0F && patched[3] == 0.0F,
            "ClampPicaReplacementFragmentLodBias must zero all masked negative slots");
  }
  // Anisotropic filtering: filtered mipmapped samplers only.
  Require(Fast::Deko3d::PicaSamplerMaxAnisotropy(hdPackMips, Fast::Deko3d::kPicaDefaultMaxAnisotropy) == 8.0F &&
              Fast::Deko3d::kPicaDefaultMaxAnisotropy == 8.0F,
          "aniso: a linear pack mip chain gets the 8x default");
  auto nearestMip = hdPackMips;
  nearestMip.Mip = PicaMipFilter::Nearest;
  Require(Fast::Deko3d::PicaSamplerMaxAnisotropy(nearestMip, 8.0F) == 8.0F,
          "aniso: a bilinear sampler with a nearest-mip chain also gets it");
  Require(Fast::Deko3d::PicaSamplerMaxAnisotropy(sameSizePack, 8.0F) == 1.0F &&
              Fast::Deko3d::PicaSamplerMaxAnisotropy(hdPack, 8.0F) == 1.0F,
          "aniso: point-sampled and single-level samplers (UI, pixel art, copies) stay 1x");
  auto pinned = hdPackMips;
  pinned.MinLevel = 2;
  pinned.MaxLevel = 2;
  Require(Fast::Deko3d::PicaSamplerMaxAnisotropy(pinned, 8.0F) == 1.0F &&
              Fast::Deko3d::PicaSamplerMaxAnisotropy(hdPackMips, 1.0F) == 1.0F &&
              Fast::Deko3d::PicaSamplerMaxAnisotropy(hdPackMips, 32.0F) == 16.0F,
          "aniso: a sampler pinned to one level stays 1x, off is 1x, the level caps at 16x");
  Require(Fast::Deko3d::ParsePicaAnisotropyLevel("0") == 1.0F && Fast::Deko3d::ParsePicaAnisotropyLevel("2") == 2.0F &&
              Fast::Deko3d::ParsePicaAnisotropyLevel("4\n") == 4.0F &&
              Fast::Deko3d::ParsePicaAnisotropyLevel("16") == 16.0F &&
              Fast::Deko3d::ParsePicaAnisotropyLevel("1") == 8.0F &&
              Fast::Deko3d::ParsePicaAnisotropyLevel("") == 8.0F,
          "aniso: config/deko3d_aniso 0 = off, 2/4/8/16 = level, legacy 1 or empty = default");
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

  // Per-address dynamic texture key and superseding policy (e.g. NSMB2's 4 MiB
  // 1024x1024 animated course tileset atlas rewritten in-place at 0x18461D00).
  {
    auto animA = view;
    animA.PhysicalAddress = 0x18461D00U;
    animA.Width = 1024U;
    animA.Height = 1024U;
    animA.NativeFormat = 13U;
    auto animB = animA;
    animB.PhysicalAddress = 0x18561D00U;
    const auto addrA = MakePicaTextureAddressKey(animA, 1U, 0U, 0U);
    const auto addrB = MakePicaTextureAddressKey(animB, 1U, 0U, 0U);
    PicaTextureAddressKeyHash addrHash;
    Require(addrA == MakePicaTextureAddressKey(animA, 1U, 0U, 0U) &&
                addrHash(addrA) == addrHash(MakePicaTextureAddressKey(animA, 1U, 0U, 0U)),
            "PicaTextureAddressKey matches identical slot and hashes stably");
    Require(!(addrA == addrB), "distinct physical addresses have distinct PicaTextureAddressKey");
    Require(!(addrA == MakePicaTextureAddressKey(animA, 1U, 0U, 1U)),
            "distinct mip ranges have distinct PicaTextureAddressKey");
    // Small animated textures stay multi-version cached (up to 8 versions / 2 MiB);
    // large >= 2 MiB dynamic atlases keep only the latest version.
    Require(PicaDynamicAddressMaxVersions(4U << 10) == kPicaDynamicAddressMaxVersions,
            "4 KiB animated texture keeps max 8 versions");
    Require(PicaDynamicAddressMaxVersions(256U << 10) == 8U,
            "256 KiB animated texture keeps 8 versions within 2 MiB");
    Require(PicaDynamicAddressMaxVersions(512U << 10) == 4U,
            "512 KiB animated texture keeps 4 versions within 2 MiB");
    Require(PicaDynamicAddressMaxVersions(1U << 20) == 2U,
            "1 MiB animated texture keeps 2 versions within 2 MiB");
    Require(PicaDynamicAddressMaxVersions(2U << 20) == 1U &&
                PicaDynamicAddressMaxVersions(4U << 20) == 1U,
            "2 MiB and 4 MiB dynamic textures keep only 1 live version");
    // Safety guard: never supersede replacements, upscales, another address's
    // shared texture, or an entry still used in the current frame.
    Require(CanSupersedeDynamicTextureVersion(false, false, 0x18461D00U, 0x18461D00U, 4U, 5U),
            "prior-frame native image at matching address can be superseded");
    Require(!CanSupersedeDynamicTextureVersion(false, false, 0x18461D00U, 0x18461D00U, 5U, 5U),
            "same-frame image must not be superseded");
    Require(!CanSupersedeDynamicTextureVersion(true, false, 0x18461D00U, 0x18461D00U, 4U, 5U) &&
                !CanSupersedeDynamicTextureVersion(false, true, 0x18461D00U, 0x18461D00U, 4U, 5U),
            "replacement and upscaled entries must not be superseded");
    Require(!CanSupersedeDynamicTextureVersion(false, false, 0x18561D00U, 0x18461D00U, 4U, 5U) &&
                !CanSupersedeDynamicTextureVersion(false, false, 0U, 0U, 4U, 5U),
            "re-homed or zero-address entries must not be superseded");
  }
  {
    // Only genuine VRAM-budget / descriptor-cap / LRU evictions increment
    // TexturesEvicted; intentional in-place HD pack / PendingAlphaGlyphPatch
    // BCFNT font upgrades, pack toggles/switches, colour-transform reloads,
    // and dynamic address superseding must NOT count as evictions.
    Require(CountsAsVramTextureEviction(PicaTextureRetirementReason::BudgetEviction),
            "true VRAM budget/LRU eviction must increment TexturesEvicted");
    Require(!CountsAsVramTextureEviction(PicaTextureRetirementReason::InPlaceReplacementUpgrade),
            "in-place HD pack / alpha-glyph font upgrade must not increment TexturesEvicted");
    Require(!CountsAsVramTextureEviction(PicaTextureRetirementReason::PackToggleOff),
            "toggling HD texture packs off must not increment TexturesEvicted");
    Require(!CountsAsVramTextureEviction(PicaTextureRetirementReason::PackSwitchFallback),
            "pack switch fallback to base must not increment TexturesEvicted");
    Require(!CountsAsVramTextureEviction(PicaTextureRetirementReason::ColorTransformReload),
            "colour transform reload must not increment TexturesEvicted");
    Require(!CountsAsVramTextureEviction(PicaTextureRetirementReason::DynamicAddressSupersede),
            "dynamic VRAM address superseding must not increment TexturesEvicted");
  }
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
  // Fresh slots are allocated before recycling freed ones, and freed slots
  // recycle in FIFO order for maximum TIC descriptor reuse cooldown.
  DescriptorSlots<6> fifoSlots(2);
  Require(fifoSlots.Allocate() == 2 && fifoSlots.Allocate() == 3, "fifo initial");
  fifoSlots.Free(2);
  fifoSlots.Free(3);
  Require(fifoSlots.Allocate() == 4 && fifoSlots.Allocate() == 5, "fresh slots precede recycled");
  Require(fifoSlots.Allocate() == 2 && fifoSlots.Allocate() == 3, "recycled slots follow FIFO order");
  Require(fifoSlots.Allocate() == 6, "fifo full returns capacity");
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
              DkshLayoutValid(std::span<const uint8_t>(Fast::Deko3d::kDepthOnlyFragmentDksh)) &&
              DkshLayoutValid(std::span<const uint8_t>(Fast::Deko3d::kScanoutPostFragmentDksh)) &&
              DkshLayoutValid(std::span<const uint8_t>(Fast::Deko3d::kScanoutBloomDownFragmentDksh)) &&
              DkshLayoutValid(std::span<const uint8_t>(Fast::Deko3d::kScanoutBloomBlurFragmentDksh)),
          "embedded deko3d scanout, FXAA, post-grade and bloom DKSH blobs pass layout validation");
  {
    // config/post_grade: the UV block is carried unchanged at offset 0 and the
    // post vec4s follow it (scanout_post_fsh.glsl std140 layout).
    const auto off = BuildPicaScanoutPostParams(drsUv, false, false);
    Require(off.Uv.ScaleU == drsUv.ScaleU && off.Uv.MaxV == drsUv.MaxV && off.Uv.RcpTexU == drsUv.RcpTexU &&
                off.Fxaa == 0.0F && off.Grade == 0.0F && off.SharpenStrength == 0.0F && off.Exposure == 1.0F &&
                off.Gamma == 1.0F && off.Saturation == 0.0F && off.Lift == 1.0F,
            "post params: grade off is an identity grade with no sharpening");
    const auto on = BuildPicaScanoutPostParams(drsUv, true, true);
    Require(on.Fxaa == 1.0F && on.Grade == 1.0F && on.Gamma > 1.2F && on.Gamma < 1.3F && on.Exposure > 1.0F &&
                on.Saturation < 0.0F && on.Saturation > -1.0F && on.SharpenStrength > 0.0F &&
                on.SharpenStrength <= 1.0F && on.SharpenLimit > 0.0F && on.SharpenLimit <= 0.15F &&
                on.Lift >= 1.0F && on.Lift < 1.5F,
            "post params: grade on uses the cinematic tone-map stage with bounded sharpening");
    Require(offsetof(PicaScanoutPostParams, Fxaa) == 48 && offsetof(PicaScanoutPostParams, Exposure) == 64 &&
                offsetof(PicaScanoutPostParams, Lift) == 80,
            "post params: post vec4s start right after the 48-byte UV block");
    // Grade only (config/post_bloom 0) stays the 47731ef8 look.
    Require(on.BloomMix == 0.0F && on.Lightroom == 0.0F && on.Lift == 1.15F,
            "post params: grade without bloom keeps the grade-only look (lift 1.15, no bloom, no Lightroom)");
    const auto bloomed = BuildPicaScanoutPostParams(drsUv, true, true, true);
    Require(bloomed.BloomMix == Fast::Deko3d::kPicaBloomMix && bloomed.BloomMix == 0.377F &&
                bloomed.Lightroom == 1.0F && bloomed.Lift == Fast::Deko3d::kPicaBloomGradeLift &&
                bloomed.Gamma == on.Gamma && bloomed.Exposure == on.Exposure && bloomed.SharpenLimit == 0.10F,
            "post params: bloom adds the PD80 mix 0.377 and Lightroom, keeps the Tonemap grade and CAS cap");
    const auto bloomOff = BuildPicaScanoutPostParams(drsUv, true, false, true);
    Require(bloomOff.BloomMix == 0.0F && bloomOff.Lightroom == 0.0F && bloomOff.Grade == 0.0F,
            "post params: bloom never runs without the Remaster look");
    Require(offsetof(PicaScanoutPostParams, BloomMix) == 84 && offsetof(PicaScanoutPostParams, Lightroom) == 88 &&
                offsetof(PicaScanoutPostParams, LightroomHue) == 96 &&
                offsetof(PicaScanoutPostParams, LightroomSat) == 128 &&
                offsetof(PicaScanoutPostParams, GiStrength) == 160 &&
                offsetof(PicaScanoutPostParams, GiBlackFade) == 168 && offsetof(PicaScanoutPostParams, AoDebug) == 172 &&
                offsetof(PicaScanoutPostParams, AoStrength) == 176 &&
                offsetof(PicaScanoutPostParams, AoStepU) == 192 && offsetof(PicaScanoutPostParams, AoSign) == 204 &&
                offsetof(PicaScanoutPostParams, AoPairMode) == 208 &&
                offsetof(PicaScanoutPostParams, AoAsymLimit) == 212 &&
                offsetof(PicaScanoutPostParams, BloomUvScaleU) == 224 &&
                offsetof(PicaScanoutPostParams, BloomUvScaleV) == 228 &&
                offsetof(PicaScanoutPostParams, BloomUvMaxU) == 232 &&
                offsetof(PicaScanoutPostParams, BloomUvMaxV) == 236 &&
                offsetof(PicaScanoutPostParams, CasPeak) == 240 &&
                offsetof(PicaScanoutPostParams, GiInvBlackFade) == 244 &&
                offsetof(PicaScanoutPostParams, AoFarInvSpan) == 248 &&
                offsetof(PicaScanoutPostParams, AoFarLo) == 252 &&
                offsetof(PicaScanoutPostParams, GiContrast) == 256 &&
                offsetof(PicaScanoutPostParams, AoShine) == 260 &&
                offsetof(PicaScanoutPostParams, CasFarFade) == 264 &&
                offsetof(PicaScanoutPostParams, CasFarRef) == 268 &&
                offsetof(PicaScanoutPostParams, EdgeAa) == 272 &&
                sizeof(PicaScanoutPostParams) == 288 && sizeof(PicaScanoutPostParams) <= 512U,
            "post params: bloom/Lightroom/fake GI/precomputed/Super-Wave 3/edgeaa fields match scanout_post_fsh.glsl std140 layout");
    // Fake GI shadow fill rides on the bloom image's alpha: only with bloom.
    Require(bloomed.GiStrength == Fast::Deko3d::kPicaFakeGiStrength && bloomed.GiStrength > 0.0F &&
                bloomed.GiSaturation == Fast::Deko3d::kPicaFakeGiSaturation &&
                bloomed.GiBlackFade == Fast::Deko3d::kPicaFakeGiBlackFade && bloomed.GiBlackFade > 0.0F &&
                bloomed.GiBlackFade < 0.5F && on.GiStrength == 0.0F && off.GiStrength == 0.0F &&
                bloomOff.GiStrength == 0.0F,
            "post params: fake GI fill only with bloom (it reads the bloom image's local luma)");
    // Wave 18 sweep winner (lift 0.9, GI 0.5; 8x AF, 16x looked the same).
    Require(Fast::Deko3d::kPicaBloomGradeLift == 0.9F && Fast::Deko3d::kPicaFakeGiStrength == 0.5F &&
                bloomed.Lift == 0.9F && bloomed.GiStrength == 0.5F,
            "post params: shipping look is the Wave 18 sweep winner (lift 0.9, fake GI 0.5)");
    // config/post_tune overrides for A/B sweeps.
    const auto tuneDefault = Fast::Deko3d::ParsePicaPostTuning("");
    Require(tuneDefault.Lift == Fast::Deko3d::kPicaBloomGradeLift &&
                tuneDefault.GiStrength == Fast::Deko3d::kPicaFakeGiStrength &&
                tuneDefault.GiSaturation == Fast::Deko3d::kPicaFakeGiSaturation &&
                tuneDefault.GiBlackFade == Fast::Deko3d::kPicaFakeGiBlackFade,
            "post tune: empty text keeps the shipping constants");
    const auto tuned = Fast::Deko3d::ParsePicaPostTuning("lift=1.08, gi=0.6\tgisat=0.25 gifade=0.2 junk foo=1\n");
    Require(tuned.Lift == 1.08F && tuned.GiStrength == 0.6F && tuned.GiSaturation == 0.25F &&
                tuned.GiBlackFade == 0.2F,
            "post tune: lift/gi/gisat/gifade parsed, separators and unknown keys skipped");
    const auto rejected = Fast::Deko3d::ParsePicaPostTuning("lift=0 gi=-1 gisat=2 gifade=0 gi=x lift=9");
    Require(rejected.Lift == tuneDefault.Lift && rejected.GiStrength == tuneDefault.GiStrength &&
                rejected.GiSaturation == tuneDefault.GiSaturation &&
                rejected.GiBlackFade == tuneDefault.GiBlackFade,
            "post tune: out-of-range or malformed values keep the defaults");
    Require(Fast::Deko3d::ParsePicaPostTuning("gi=0").GiStrength == 0.0F,
            "post tune: gi=0 turns the fill off");
    const auto tunedPost = BuildPicaScanoutPostParams(drsUv, true, true, true, tuned);
    const auto tunedDown = Fast::Deko3d::BuildPicaBloomPassParams(drsUv, false, Fast::Deko3d::PlanPicaBloom(640U, 384U),
                                                                  0, tuned);
    Require(tunedPost.Lift == 1.08F && tunedPost.GiStrength == 0.6F && tunedPost.GiSaturation == 0.25F &&
                tunedPost.GiBlackFade == 0.2F && tunedDown.Lift == 1.08F &&
                BuildPicaScanoutPostParams(drsUv, true, true, false, tuned).Lift == 1.15F,
            "post tune: carried into the post pass and the bloom down pass grade; grade-only look unchanged");
    // Grade keys (a title's own look, e.g. a bright palette). Defaults
    // are the cinematic look constants, so no config/post_tune means no change.
    Require(tuneDefault.Exposure == Fast::Deko3d::kPicaGradeExposure && tuneDefault.Gamma == 1.271F &&
                tuneDefault.Saturation == -0.12F && tuneDefault.Vibrance == 0.15F &&
                tuneDefault.SharpenStrength == 0.75F && tuneDefault.SharpenLimit == 0.10F &&
                tuneDefault.BloomMix == Fast::Deko3d::kPicaBloomMix && tuneDefault.LightroomStrength == 1.0F,
            "post tune: grade keys default to the cinematic look constants");
    const auto defaultPost = BuildPicaScanoutPostParams(drsUv, true, true, true, tuneDefault);
    Require(defaultPost.Exposure == bloomed.Exposure && defaultPost.Gamma == bloomed.Gamma &&
                defaultPost.Saturation == bloomed.Saturation && defaultPost.Vibrance == bloomed.Vibrance &&
                defaultPost.SharpenStrength == bloomed.SharpenStrength &&
                defaultPost.SharpenLimit == bloomed.SharpenLimit && defaultPost.BloomMix == bloomed.BloomMix &&
                defaultPost.Lightroom == 1.0F && bloomed.Exposure == 1.0792F && bloomed.Gamma == 1.271F &&
                bloomed.SharpenStrength == 0.75F && bloomed.BloomMix == Fast::Deko3d::kPicaBloomMix,
            "post tune: an empty tune builds the same post params as before the grade keys");
    const auto mario =
        Fast::Deko3d::ParsePicaPostTuning("ev=-0.5 gamma=1.05 sat=0.08 vib=-0.2 cas=0.5 casmax=0.06 bloom=0.2 lr=0");
    Require(std::fabs(mario.Exposure - std::exp2(-0.5F)) < 1e-6F && mario.Gamma == 1.05F &&
                mario.Saturation == 0.08F && mario.Vibrance == -0.2F && mario.SharpenStrength == 0.5F &&
                mario.SharpenLimit == 0.06F && mario.BloomMix == 0.2F && mario.LightroomStrength == 0.0F &&
                mario.Lift == tuneDefault.Lift && mario.Ao == tuneDefault.Ao,
            "post tune: grade keys parsed (signed ev/sat/vib), the rest of the look untouched");
    const auto marioPost = BuildPicaScanoutPostParams(drsUv, true, true, true, mario);
    const auto marioGradeOnly = BuildPicaScanoutPostParams(drsUv, true, true, false, mario);
    const auto marioDown =
        Fast::Deko3d::BuildPicaBloomPassParams(drsUv, false, Fast::Deko3d::PlanPicaBloom(640U, 384U), 0, mario);
    Require(marioPost.Gamma == 1.05F && marioPost.Saturation == 0.08F && marioPost.BloomMix == 0.2F &&
                marioPost.Lightroom == 0.0F && marioPost.SharpenStrength == 0.5F && marioGradeOnly.Gamma == 1.05F &&
                marioGradeOnly.BloomMix == 0.0F && marioGradeOnly.Lift == 1.15F && marioDown.Gamma == 1.05F &&
                marioDown.Saturation == 0.08F,
            "post tune: grade keys reach the post pass, the grade-only look and the bloom down pass");
    const auto gradeRejected =
        Fast::Deko3d::ParsePicaPostTuning("ev=3 gamma=0.1 sat=-1 vib=2 cas=1.5 casmax=0.9 bloom=2 lr=-1 lift=-1 gi=-0.5");
    Require(gradeRejected.Exposure == tuneDefault.Exposure && gradeRejected.Gamma == tuneDefault.Gamma &&
                gradeRejected.Saturation == tuneDefault.Saturation &&
                gradeRejected.Vibrance == tuneDefault.Vibrance &&
                gradeRejected.SharpenStrength == tuneDefault.SharpenStrength &&
                gradeRejected.SharpenLimit == tuneDefault.SharpenLimit &&
                gradeRejected.BloomMix == tuneDefault.BloomMix &&
                gradeRejected.LightroomStrength == tuneDefault.LightroomStrength &&
                gradeRejected.Lift == tuneDefault.Lift && gradeRejected.GiStrength == tuneDefault.GiStrength,
            "post tune: out-of-range grade values, and negative values of the unsigned keys, keep the defaults");
    {
        auto plan = Fast::Deko3d::PlanPicaBloom(640U, 384U);
        const auto shipped = plan;
        Fast::Deko3d::ApplyPicaBloomTuning(plan, tuneDefault);
        Require(plan.Threshold == shipped.Threshold && plan.Gain == shipped.Gain && shipped.Threshold == 0.30F,
                "bloom tune: no bloomth keeps the 0.30 threshold and its gain");
        const auto bright = Fast::Deko3d::ParsePicaPostTuning("bloomth=0.6");
        Fast::Deko3d::ApplyPicaBloomTuning(plan, bright);
        Require(plan.Threshold == 0.6F &&
                    std::fabs(plan.Gain - Fast::Deko3d::kPicaBloomGreyValue / 0.6F / 0.4F) < 1e-5F &&
                    plan.Width == shipped.Width && plan.SigmaU == shipped.SigmaU &&
                    Fast::Deko3d::ParsePicaPostTuning("bloomth=0.05 bloomth=0.99").BloomThreshold == 0.0F,
                "bloom tune: bloomth moves the threshold and gain only, within [0.1, 0.95]");
    }
    constexpr auto neutral = Fast::Deko3d::BuildPicaLightroomBands(0.0F);
    constexpr float kCentres[7] = {0.0F, 1.0F / 12.0F, 2.0F / 12.0F, 4.0F / 12.0F, 0.5F, 8.0F / 12.0F, 10.0F / 12.0F};
    bool neutralOk = true;
    for (int i = 0; i < 7; ++i) {
        neutralOk = neutralOk && std::fabs(neutral.Hue[i] - kCentres[i]) < 1e-6F && neutral.Sat[i] == 1.0F;
    }
    const auto half = Fast::Deko3d::BuildPicaLightroomBands(0.5F);
    Require(neutralOk && std::fabs(half.Hue[5] - (8.0F / 12.0F - 0.125F * 2.0F / 12.0F)) < 1e-6F &&
                std::fabs(half.Sat[1] - 1.025F) < 1e-6F,
            "lightroom: strength 0 gives the band centres (identity), 0.5 halves the shifts and offsets");
    // 7-band Lightroom huefactors of the default cinematic look.
    constexpr auto bands = Fast::Deko3d::BuildPicaLightroomBands();
    const auto near = [](float a, float b) { return std::fabs(a - b) < 1e-5F; };
    Require(near(bands.Hue[0], 0.05F / 12.0F) && near(bands.Hue[1], (1.0F - 0.019F) / 12.0F) &&
                near(bands.Hue[2], 2.0F / 12.0F - 0.1F / 12.0F) && near(bands.Hue[3], 4.0F / 12.0F) &&
                near(bands.Hue[4], 0.5F) && near(bands.Hue[5], 8.0F / 12.0F - 0.25F * 2.0F / 12.0F) &&
                near(bands.Hue[6], 10.0F / 12.0F),
            "lightroom: band hues follow red +0.05, orange -0.019, yellow -0.1, blue -0.25");
    Require(near(bands.Sat[0], 1.0F) && near(bands.Sat[1], 1.05F) && near(bands.Sat[4], 1.05F) &&
                near(bands.Sat[5], 1.0F) && bloomed.LightroomHue[5] == bands.Hue[5] &&
                bloomed.LightroomSat[1] == bands.Sat[1] &&
                bands.Hue[7] == bands.Hue[0] && bands.Sat[7] == bands.Sat[0] &&
                bloomed.LightroomHue[7] == bands.Hue[0] && bloomed.LightroomSat[7] == bands.Sat[0],
            "lightroom: orange and aqua saturation +0.05, band 7 wraps to red, carried into the post params");
  }
  {
    // Wave 19 depth crease AO (config/post_ao, post_tune ao/aor/aok/aomax/aolight/aodepth/debug).
    using Fast::Deko3d::PicaAoPairOcclusion;
    const auto uv = Fast::Deko3d::PicaScanoutUvParams{};
    const auto tuning = Fast::Deko3d::ParsePicaPostTuning("");
    Require(tuning.Ao == Fast::Deko3d::kPicaAoStrength && tuning.AoRadius == Fast::Deko3d::kPicaAoRadiusNative &&
                tuning.AoGain == Fast::Deko3d::kPicaAoGain && tuning.AoMaxRelative == Fast::Deko3d::kPicaAoMaxRelative &&
                tuning.AoLightReduce == Fast::Deko3d::kPicaAoLightReduce && tuning.AoDepthMode == 0U &&
                tuning.Debug == 0U,
            "AO tune: empty text keeps the shipping AO constants (z/w depth, no debug view)");
    const auto aoTuned =
        Fast::Deko3d::ParsePicaPostTuning("ao=0.5 aor=3 aok=0.4 aomax=0.07 aolight=0.25 aodepth=1 debug=1");
    Require(aoTuned.Ao == 0.5F && aoTuned.AoRadius == 3.0F && aoTuned.AoGain == 0.4F &&
                aoTuned.AoMaxRelative == 0.07F && aoTuned.AoLightReduce == 0.25F && aoTuned.AoDepthMode == 1U &&
                aoTuned.Debug == 1U && aoTuned.Lift == tuning.Lift,
            "AO tune: every AO key parsed, the rest of the look untouched");
    const auto aoRejected = Fast::Deko3d::ParsePicaPostTuning("ao=2 aor=0.1 aok=0 aomax=0 aolight=3 aodepth=3 debug=3");
    Require(aoRejected.Ao == tuning.Ao && aoRejected.AoRadius == tuning.AoRadius &&
                aoRejected.AoGain == tuning.AoGain && aoRejected.AoMaxRelative == tuning.AoMaxRelative &&
                aoRejected.AoLightReduce == tuning.AoLightReduce && aoRejected.AoDepthMode == 0U &&
                aoRejected.Debug == 0U,
            "AO tune: out-of-range AO values keep the defaults");
    Require(Fast::Deko3d::ParsePicaPostTuning("ao=0").Ao == 0.0F, "AO tune: ao=0 turns the AO off");
    // Wave 19 sweep winner (variant F: strength 0.9, radius 3.5 native px, gain 40, gap 0.08).
    Require(tuning.Ao == 0.9F && tuning.AoRadius == 3.5F && tuning.AoGain == 0.4F && tuning.AoMaxRelative == 0.08F &&
                tuning.AoLightReduce == 0.5F,
            "AO tune: shipping AO is the Wave 19 sweep winner (0.9, 3.5 px, gain 40, gap 0.08)");
    // Enabling: only on graded params, only with a positive strength and radius.
    auto graded = BuildPicaScanoutPostParams(uv, true, true, true, aoTuned);
    Require(graded.AoStrength == 0.0F && graded.AoStepU == 0.0F && graded.AoDebug == 1.0F,
            "AO params: BuildPicaScanoutPostParams leaves AO off until a depth target is bound");
    Fast::Deko3d::EnablePicaScanoutPostAo(graded, aoTuned, 0.01F, 0.02F);
    Require(graded.AoStrength == 0.5F && graded.AoGain == 0.4F * Fast::Deko3d::kPicaAoGainScale &&
                graded.AoMaxRelative == 0.07F && graded.AoLightReduce == 0.25F && graded.AoStepU == 0.01F &&
                graded.AoStepV == 0.02F && graded.AoPivot == 0.0F && graded.AoSign == -1.0F,
            "AO params: reversed z/w puts the far pivot at 0 with a negative sign");
    auto zw = BuildPicaScanoutPostParams(uv, true, true, true, Fast::Deko3d::ParsePicaPostTuning("ao=0.7"));
    Fast::Deko3d::EnablePicaScanoutPostAo(zw, Fast::Deko3d::ParsePicaPostTuning("ao=0.7"), 0.01F, 0.01F);
    auto wbuf = zw;
    Fast::Deko3d::EnablePicaScanoutPostAo(wbuf, Fast::Deko3d::ParsePicaPostTuning("ao=0.7 aodepth=2"), 0.01F, 0.01F);
    Require(zw.AoPivot == 1.0F && zw.AoSign == 1.0F && wbuf.AoPivot == 0.0F && wbuf.AoSign == 1.0F,
            "AO params: z/w (far at 1) and w-buffer conventions");
    auto ungraded = BuildPicaScanoutPostParams(uv, true, false, false);
    Fast::Deko3d::EnablePicaScanoutPostAo(ungraded, aoTuned, 0.01F, 0.01F);
    auto noRadius = BuildPicaScanoutPostParams(uv, true, true, true);
    Fast::Deko3d::EnablePicaScanoutPostAo(noRadius, aoTuned, 0.0F, 0.01F);
    auto noStrength = BuildPicaScanoutPostParams(uv, true, true, true);
    Fast::Deko3d::EnablePicaScanoutPostAo(noStrength, Fast::Deko3d::ParsePicaPostTuning("ao=0"), 0.01F, 0.01F);
    Require(ungraded.AoStrength == 0.0F && noRadius.AoStrength == 0.0F && noStrength.AoStrength == 0.0F,
            "AO params: never without the Remaster grade, a radius, or a strength");
    // The pair occlusion (mirrors scanout_post_fsh.glsl AoPair) in z/w depth.
    const float gain = 100.0F;
    const float maxRel = 0.1F;
    // d = 1 - n/z with n = 1: a plane is affine in z/w, so a symmetric pair averages to the centre.
    const auto zwOf = [](float z) { return 1.0F - 1.0F / z; };
    const float dPlane0 = 0.9F;
    Require(PicaAoPairOcclusion(dPlane0, dPlane0 - 0.004F, dPlane0 + 0.004F, 1.0F, 1.0F, gain, maxRel) == 0.0F &&
                PicaAoPairOcclusion(dPlane0, dPlane0, dPlane0, 1.0F, 1.0F, gain, maxRel) == 0.0F,
            "AO pair: a sloped or facing plane gives no occlusion (no self-shadowing on floors)");
    // A crease: the centre 1% farther than both taps (a wall-floor corner at z = 10).
    const float dc = zwOf(10.1F);
    const float dt = zwOf(10.0F);
    const float crease = PicaAoPairOcclusion(dc, dt, dt, 1.0F, 1.0F, gain, maxRel);
    Require(crease > 0.9F && crease <= 1.0F, "AO pair: a concave corner is occluded");
    // The same relative crease far away (z = 100) gives the same occlusion: relative depth.
    const float creaseFar = PicaAoPairOcclusion(zwOf(101.0F), zwOf(100.0F), zwOf(100.0F), 1.0F, 1.0F, gain, maxRel);
    Require(std::fabs(creaseFar - crease) < 0.05F, "AO pair: relative depth keeps the look the same near and far");
    // A convex edge (centre nearer than its taps) is never darkened.
    Require(PicaAoPairOcclusion(dt, dc, dc, 1.0F, 1.0F, gain, maxRel) == 0.0F,
            "AO pair: convex edges are not darkened");
    // A wall pixel next to a character 30% nearer: the pair straddles a large gap and is dropped (no halo).
    Require(PicaAoPairOcclusion(zwOf(10.0F), zwOf(7.0F), zwOf(7.0F), 1.0F, 1.0F, gain, maxRel) == 0.0F &&
                PicaAoPairOcclusion(zwOf(10.0F), zwOf(7.0F), zwOf(10.0F), 1.0F, 1.0F, gain, maxRel) == 0.0F,
            "AO pair: taps across a large depth gap are dropped, so silhouettes get no halo");
    // The sky / far clear (depth 1): no AO, and a surface next to the sky is not darkened by it.
    Require(PicaAoPairOcclusion(1.0F, 0.95F, 0.95F, 1.0F, 1.0F, gain, maxRel) == 0.0F &&
                PicaAoPairOcclusion(zwOf(10.0F), 1.0F, zwOf(10.0F), 1.0F, 1.0F, gain, maxRel) == 0.0F,
            "AO pair: the far clear neither receives nor casts AO");
    // Distance fade at typical outdoor scene depths (1 - z/w): the sky dome
    // and far background (0.002) get none, nearby geometry (0.010) and
    // foreground platforms (0.034) get the full AO.
    {
        using Fast::Deko3d::PicaAoFarWeight;
        const float far = tuning.AoFar;
        Require(far == Fast::Deko3d::kPicaAoFarFade && far == 0.010F,
                "AO far fade: shipping distance 0.010 in 1 - z/w");
        Require(PicaAoFarWeight(1.0F - 0.002F, 1.0F, far) == 0.0F &&
                    PicaAoFarWeight(1.0F - 0.0035F, 1.0F, far) == 0.0F,
                "AO far fade: the sky dome and the far town get no AO");
        Require(PicaAoFarWeight(1.0F - 0.010F, 1.0F, far) > 0.999F &&
                    PicaAoFarWeight(1.0F - 0.034F, 1.0F, far) == 1.0F,
                "AO far fade: near-camera and intro-platform depths keep the full AO");
        const float mid = PicaAoFarWeight(1.0F - 0.007F, 1.0F, far);
        Require(mid > 0.3F && mid < 0.7F, "AO far fade: smooth between 0.004 and 0.010");
        Require(PicaAoFarWeight(0.002F, 0.0F, far) == 0.0F && PicaAoFarWeight(0.5F, 1.0F, 0.0F) == 1.0F,
                "AO far fade: reversed z/w mirrors it, 0 turns it off");
        Require(Fast::Deko3d::ParsePicaPostTuning("aofar=0").AoFar == 0.0F &&
                    Fast::Deko3d::ParsePicaPostTuning("aofar=0.02").AoFar == 0.02F &&
                    Fast::Deko3d::ParsePicaPostTuning("aofar=0.9").AoFar == far,
                "AO far fade: post_tune aofar parsed, out of range ignored");
        Fast::Deko3d::PicaScanoutPostParams w{};
        w.Grade = 1.0F;
        auto wbuf = tuning;
        wbuf.AoDepthMode = 2U;
        Fast::Deko3d::EnablePicaScanoutPostAo(w, wbuf, 0.001F, 0.001F);
        Fast::Deko3d::PicaScanoutPostParams z{};
        z.Grade = 1.0F;
        Fast::Deko3d::EnablePicaScanoutPostAo(z, tuning, 0.001F, 0.001F);
        Require(z.AoFarFade == far && w.AoFarFade == 0.0F,
                "AO far fade: on for z/w, off for a w-buffer (its pivot is the near plane)");
    }
    // Reversed z/w (pivot 0, sign -1) mirrors the z/w result.
    const float rev = PicaAoPairOcclusion(1.0F - dc, 1.0F - dt, 1.0F - dt, 0.0F, -1.0F, gain, maxRel);
    Require(std::fabs(rev - crease) < 1e-4F, "AO pair: reversed depth gives the same occlusion");
  }
  {
    // PD80 bloom plan: docked 2x horizontal AA top target 2304x1920.
    const auto docked = Fast::Deko3d::PlanPicaBloom(2304U, 1920U);
    Require(docked.Width == 288U && docked.Height == 240U && docked.SigmaU > 7.9F && docked.SigmaU <= 8.0F &&
                docked.SigmaV > 3.9F && docked.SigmaV < 4.1F,
            "bloom plan: docked 2304x1920 -> 288x240, sigma 8 x 4 texels (30 px of 1080p)");
    const auto handheld = Fast::Deko3d::PlanPicaBloom(1536U, 1280U);
    Require(handheld.Width == 192U && handheld.Height == 160U && handheld.SigmaU < 8.0F,
            "bloom plan: handheld 1536x1280 -> 192x160");
    const auto huge = Fast::Deko3d::PlanPicaBloom(4608U, 3840U);
    Require(huge.Width <= 288U && huge.Width >= 287U && huge.Height >= 479U && huge.Height <= 480U &&
                huge.SigmaU <= 8.001F && huge.SigmaV <= 8.001F,
            "bloom plan: sigma capped at 8 texels (the 24-texel blur reach) on large targets");
    Require(Fast::Deko3d::PlanPicaBloom(0U, 100U).Width == 0U && Fast::Deko3d::PlanPicaBloom(3U, 3U).Width == 1U,
            "bloom plan: empty content plans nothing, tiny content one texel");
    Require(docked.Threshold == 0.30F && docked.Threshold >= Fast::Deko3d::kPicaBloomLimit &&
                std::fabs(docked.Gain - 0.333F / 0.30F / 0.70F) < 1e-5F,
            "bloom plan: PD80 BloomIn threshold max(scene luma, BloomLimit) and GreyValue exposure gain");
    // 2304x1920 bloom images: 2 x 288x240 RGBA16F = 1.05 MiB (0.25% of the 2304x1920 RGBA8 target pair).
    Require(2ULL * docked.Width * docked.Height * 8ULL < (5ULL << 20) / 4ULL,
            "bloom plan: docked bloom images stay under 1.25 MiB");
    Fast::Deko3d::PicaScanoutUvParams src{};
    src.ScaleU = 2304.0F / 2560.0F;
    src.ScaleV = 1.0F;
    src.RcpTexU = 1.0F / 2560.0F;
    src.RcpTexV = 1.0F / 1920.0F;
    src.MaxU = src.ScaleU;
    const auto down = Fast::Deko3d::BuildPicaBloomPassParams(src, true, docked, 0);
    Require(down.Uv.Flip == 1.0F && down.Uv.Reserved == 1.0F && down.Uv.ScaleU == src.ScaleU &&
                down.Uv.RcpTexU == src.RcpTexU && down.Grade == 1.0F && down.Gamma > 1.2F &&
                down.Threshold == docked.Threshold && down.Lift == Fast::Deko3d::kPicaBloomGradeLift,
            "bloom pass 0: identity orientation over the source rect, graded like the post pass");
    const auto blurU = Fast::Deko3d::BuildPicaBloomPassParams(src, true, docked, 1);
    const auto blurV = Fast::Deko3d::BuildPicaBloomPassParams(src, true, docked, 2);
    Require(blurU.Uv.ScaleU == 1.0F && blurU.Uv.RcpTexU == 1.0F / 288.0F && blurU.StepU == 1.0F / 288.0F &&
                blurU.StepV == 0.0F && blurU.Sigma == docked.SigmaU && blurV.StepU == 0.0F &&
                blurV.StepV == 1.0F / 240.0F && blurV.Sigma == docked.SigmaV && blurV.Uv.MaxV < 1.0F &&
                blurV.Uv.MinV > 0.0F,
            "bloom passes 1/2: separable U then V blur of the bloom image, clamped to texel centres");
    Require(sizeof(Fast::Deko3d::PicaBloomPassParams) == 208 &&
                sizeof(Fast::Deko3d::PicaBloomPassParams) <= 256U &&
                offsetof(Fast::Deko3d::PicaBloomPassParams, Threshold) == 48 &&
                offsetof(Fast::Deko3d::PicaBloomPassParams, Exposure) == 64 &&
                offsetof(Fast::Deko3d::PicaBloomPassParams, Lift) == 80 &&
                offsetof(Fast::Deko3d::PicaBloomPassParams, BlurCenterWeight) == 92 &&
                offsetof(Fast::Deko3d::PicaBloomPassParams, BlurTapOffset) == 96 &&
                offsetof(Fast::Deko3d::PicaBloomPassParams, BlurTapWeight) == 144 &&
                offsetof(Fast::Deko3d::PicaBloomPassParams, PassLoopCount) == 192,
            "bloom params: std140 layout of scanout_bloom_{down,blur}_fsh.glsl");
    // Verify precomputed Gaussian kernel weights normalize to 1.0 and match exact exp() math.
    {
        for (const auto& blurPass : {blurU, blurV}) {
            const int pairs = static_cast<int>(blurPass.PassLoopCount);
            Require(pairs >= 1 && pairs <= 12, "bloom blur: active pair count within [1, 12]");
            double weightSum = static_cast<double>(blurPass.BlurCenterWeight);
            double prevOff = 0.0;
            for (int i = 0; i < pairs; ++i) {
                Require(blurPass.BlurTapOffset[i] > prevOff && blurPass.BlurTapWeight[i] > 0.0F,
                        "bloom blur: precomputed offsets strictly increase with positive weights");
                prevOff = blurPass.BlurTapOffset[i];
                weightSum += 2.0 * static_cast<double>(blurPass.BlurTapWeight[i]);
            }
            for (int i = pairs; i < 12; ++i) {
                Require(blurPass.BlurTapWeight[i] == 0.0F && blurPass.BlurTapOffset[i] == 0.0F,
                        "bloom blur: inactive tail slots remain zero");
            }
            Require(std::fabs(weightSum - 1.0) < 1e-5, "bloom blur: normalized Gaussian weights sum to 1.0");
        }
        Require(down.PassLoopCount == 8.0F &&
                    std::fabs(down.LiftMinusOne - (down.Lift - 1.0F)) < 1e-6F &&
                    std::fabs(down.DownGainScale - down.Gain / 16.0F) < 1e-6F,
                "bloom down: precomputed loop count, lift-1, and gain/16 match");
        Require(Fast::Deko3d::PicaPostNeedsBloomImage(Fast::Deko3d::ParsePicaPostTuning("")) &&
                    Fast::Deko3d::PicaPostNeedsBloomImage(Fast::Deko3d::ParsePicaPostTuning("bloom=0 gi=0.1")) &&
                    Fast::Deko3d::PicaPostNeedsBloomImage(Fast::Deko3d::ParsePicaPostTuning("bloom=0.1 gi=0")) &&
                    !Fast::Deko3d::PicaPostNeedsBloomImage(Fast::Deko3d::ParsePicaPostTuning("bloom=0 gi=0")),
                "PicaPostNeedsBloomImage skips bloom passes only when both BloomMix and GiStrength are zero");
    }
  }
  Fast::Deko3d::SetTexturePackDetected(true);
  Require(Fast::Deko3d::HasInstalledTexturePack(), "SetTexturePackDetected(true) reports installed pack");
  Fast::Deko3d::SetTexturePackDetected(false);
  Require(!Fast::Deko3d::HasInstalledTexturePack(), "SetTexturePackDetected(false) clears installed pack flag");
  Require(!Fast::Deko3d::TexturePackLivePreviewBoost(), "live preview boost defaults to off");
  Require(Fast::Deko3d::kLiveFrameSyncPackWaitBudgetMs == 0U, "live 3D frames never block on texture-pack waits");
  Require(Fast::Deko3d::kPreferSyncUiPackWaitBudgetMs == 45U &&
              Fast::Deko3d::kPreferSyncUiPackFrameWaitBudgetNs == 60'000'000ULL &&
              Fast::Deko3d::kPreferSyncUiPackBytesPerFrame == (32ULL << 20) &&
              Fast::Deko3d::kPreferSyncUiPackUploadBudgetNs == 32'000'000ULL &&
              Fast::Deko3d::kLive2dUiPackWaitBudgetMs == 2U &&
              Fast::Deko3d::kLive2dUiPackFrameWaitBudgetNs == 2'000'000ULL &&
              Fast::Deko3d::RemainingSyncPackWaitBudgetMs(0ULL) == Fast::Deko3d::kPreferSyncUiPackWaitBudgetMs &&
              Fast::Deko3d::RemainingSyncPackWaitBudgetMs(Fast::Deko3d::kPreferSyncUiPackFrameWaitBudgetNs -
                                                          1'000'000ULL) == 1U &&
              Fast::Deko3d::RemainingSyncPackWaitBudgetMs(Fast::Deko3d::kPreferSyncUiPackFrameWaitBudgetNs) == 0U &&
              Fast::Deko3d::EffectiveSyncPackWaitBudgetMs(false, false, false, 0ULL) == 0U &&
              Fast::Deko3d::EffectiveSyncPackWaitBudgetMs(false, true, false, 0ULL) == 0U &&
              Fast::Deko3d::EffectiveSyncPackWaitBudgetMs(false, true, true, 0ULL) == 45U &&
              Fast::Deko3d::EffectiveSyncPackWaitBudgetMs(false, true, true, 59'000'000ULL) == 1U &&
              Fast::Deko3d::EffectiveSyncPackWaitBudgetMs(false, true, true, 60'000'000ULL) == 0U &&
              Fast::Deko3d::EffectiveSyncPackWaitBudgetMs(false, false, true, 0ULL) == 2U &&
              Fast::Deko3d::EffectiveSyncPackWaitBudgetMs(false, false, true, 2'000'000ULL) == 0U &&
              Fast::Deko3d::EffectiveSyncPackWaitBudgetMs(true, false, false, 0ULL) ==
                  Fast::Deko3d::kTransitionSyncPackWaitBudgetMs &&
              Fast::Deko3d::EffectiveSyncPackWaitBudgetMs(true, true, true, 5'000'000ULL) == 1U &&
              Fast::Deko3d::EffectiveSyncPackWaitBudgetMs(true, true, true, 6'000'000ULL) == 0U,
          "preferSyncPack grants 45ms/60ms sync wait strictly to 2D UI draws while live 3D textures never block");
  Require(Fast::Deko3d::ResolveDeko3dFbCompression(false, "") &&
              Fast::Deko3d::ResolveDeko3dFbCompression(true, "") &&
              !Fast::Deko3d::ResolveDeko3dFbCompression(true, "0\n") &&
              Fast::Deko3d::ResolveDeko3dFbCompression(true, " 1\r\n"),
          "FB HwCompression defaults to DockedOnly and honors explicit '0' disable");
  Require(Fast::Deko3d::ResolveDeko3dEarlyBootSwapchain(true, false, false, "") &&
              Fast::Deko3d::ResolveDeko3dEarlyBootSwapchain(true, false, true, "1") &&
              !Fast::Deko3d::ResolveDeko3dEarlyBootSwapchain(true, false, true, "0\n") &&
              !Fast::Deko3d::ResolveDeko3dEarlyBootSwapchain(false, false, false, "") &&
              !Fast::Deko3d::ResolveDeko3dEarlyBootSwapchain(true, true, false, ""),
          "persistent early-boot Deko3D swapchain policy defaults ON for standard Deko3D");
  Require(Fast::Deko3d::EffectivePackResolvesPerFrame() == 16U, "normal pack resolves/frame is 16");
  Require(Fast::Deko3d::kNormalModernPackResolvesPerFrame == 32U &&
              Fast::Deko3d::kTransitionSyncPackResolvesPerFrame == 64U,
          "modern and transition pack resolves/frame are expanded");
  Require(Fast::Deko3d::EffectiveReplacementBytesPerFrame() == (8ULL << 20), "normal replacement bytes/frame is 8 MiB");
  Require(Fast::Deko3d::EffectiveReplacementUploadBudgetNs() == 2'500'000ULL,
          "normal replacement time budget is 2.5 ms");
  Require(Fast::Deko3d::kTransitionSyncPackWaitBudgetMs == 6U &&
              Fast::Deko3d::kTransitionSyncPackFrameWaitBudgetNs == 6'000'000ULL &&
              Fast::Deko3d::kTransitionSyncPackUploadBudgetNs == 4'000'000ULL &&
              Fast::Deko3d::kTransitionShaderCompileWaitBudgetNs == 6'000'000ULL &&
              Fast::Deko3d::RemainingTransitionSyncPackWaitBudgetMs(0ULL) ==
                  Fast::Deko3d::kTransitionSyncPackWaitBudgetMs &&
              Fast::Deko3d::RemainingTransitionSyncPackWaitBudgetMs(
                  Fast::Deko3d::kTransitionSyncPackFrameWaitBudgetNs - 4'000'000ULL) == 4U &&
              Fast::Deko3d::RemainingTransitionSyncPackWaitBudgetMs(
                  Fast::Deko3d::kTransitionSyncPackFrameWaitBudgetNs) == 0U,
          "transition sync pack wait/upload/shader budgets stay strictly under 16.7 ms (<=6ms wait + <=4ms upload)");
  Require(Fast::Deko3d::RemainingTransitionShaderWaitNs(0ULL) ==
              Fast::Deko3d::kTransitionShaderCompileWaitBudgetNs &&
          Fast::Deko3d::RemainingTransitionShaderWaitNs(2'000'000ULL) ==
              Fast::Deko3d::kTransitionShaderCompileWaitBudgetNs - 2'000'000ULL &&
          Fast::Deko3d::RemainingTransitionShaderWaitNs(
              Fast::Deko3d::kTransitionShaderCompileWaitBudgetNs) == 0U,
          "transition shader wait budget decays monotonically to zero");
  {
    Fast::Deko3d::SceneTransitionSyncTracker tracker;
    Require(!tracker.Active() && !tracker.BlockingWaitActive(), "transition tracker starts inactive");
    Require(!tracker.Observe({}) && !tracker.BlockingWaitActive(), "idle frame stays inactive");
    Require(tracker.Observe({.UpperFadeActive = true}) && tracker.BlockingWaitActive() &&
                tracker.RemainingHoldFrames() == Fast::Deko3d::SceneTransitionSyncTracker::kHoldFrames,
            "upper fade frame 1 triggers transition sync hold and allows bounded blocking wait");
    Require(tracker.Observe({.UpperFadeActive = true}) && tracker.BlockingWaitActive(),
            "upper fade frame 2 uses final bounded blocking frame");
    for (uint32_t f = 0U; f < 4U; ++f) {
      Require(tracker.Observe({.UpperFadeActive = true}) && !tracker.BlockingWaitActive(),
              "multi-frame fade caps blocking wait so audio & VSync never stall across consecutive fade frames");
    }
    for (uint32_t f = 1U; f < Fast::Deko3d::SceneTransitionSyncTracker::kHoldFrames; ++f) {
      Require(tracker.Observe({}) && !tracker.BlockingWaitActive(),
              "post-transition visible hold drains asynchronously without blocking waits");
    }
    Require(!tracker.Observe({}) && !tracker.BlockingWaitActive(),
            "hold expires cleanly after kHoldFrames quiet frames");
    Require(tracker.Observe({.UpperFadeActive = true}) && tracker.BlockingWaitActive(),
            "new fade entry after clearing re-arms bounded blocking wait");
    tracker.Reset();
    Require(tracker.Observe({.FsReadBytesDelta = Fast::Deko3d::SceneTransitionSyncTracker::kFsBurstBytesThreshold}) &&
                !tracker.BlockingWaitActive(),
            "RomFS read burst triggers non-blocking transition drain without stalling live frames");
    tracker.Reset();
    Require(!tracker.Active() && !tracker.BlockingWaitActive(), "reset clears hold immediately");
    Require(tracker.Observe({.StageChanged = true}) && !tracker.BlockingWaitActive(),
            "stage change triggers non-blocking transition sync");
    tracker.Reset();
    Require(tracker.Observe({.LoadingPhase = true}) && tracker.BlockingWaitActive(),
            "loading phase allows blocking transition wait while hidden");
    tracker.Reset();
    Require(tracker.Observe({.FsReadCallsDelta = Fast::Deko3d::SceneTransitionSyncTracker::kFsBurstCallsThreshold}) &&
                !tracker.BlockingWaitActive(),
            "RomFS call burst triggers non-blocking transition sync");
  }
  {
    // 2x-SSAA top render targets (512x400) halve portrait-X at >= 2x scale so
    // handheld 3x produces 768x1280 (720x1280 active) and docked 4.5x produces
    // 1152x1920 (1080x1920 active), with 1:1 display transfer output dimensions.
    const auto ssaa3x = Fast::Deko3d::PlanPicaTargetExtent(512U, 400U, 3.0F, 16.0F / 15.0F, 512U, 400U);
    Require(ssaa3x.SsaaHalfX && ssaa3x.Width == 768U && ssaa3x.Height == 1280U &&
                std::fabs(ssaa3x.Scale - 1.5F) < 1.0e-4F &&
                std::fabs(Fast::Deko3d::PicaTargetNominalScale(ssaa3x) - 3.0F) < 1.0e-4F,
            "512x400 2x-SSAA top target at 3x handheld maps to 768x1280 (nominal 3x)");
    const auto ssaa45x = Fast::Deko3d::PlanPicaTargetExtent(512U, 400U, 4.5F, 16.0F / 15.0F, 512U, 400U);
    Require(ssaa45x.SsaaHalfX && ssaa45x.Width == 1152U && ssaa45x.Height == 1920U &&
                std::fabs(ssaa45x.Scale - 2.25F) < 1.0e-4F &&
                std::fabs(Fast::Deko3d::PicaTargetNominalScale(ssaa45x) - 4.5F) < 1.0e-4F,
            "512x400 2x-SSAA top target at 4.5x docked maps to 1152x1920 (nominal 4.5x)");
    Fast::Renderer3ds::PicaDisplayTransferView xfer{};
    xfer.InputPhysicalAddress = 0x18237FC0U;
    xfer.OutputPhysicalAddress = 0x2014F630U;
    xfer.InputWidth = 512U;
    xfer.InputHeight = 400U;
    xfer.OutputWidth = 240U;
    xfer.OutputHeight = 400U;
    xfer.Flags = 0x01001004U; // scaling = 1 (2:1 horizontal SSAA box)
    const auto xferPlan = Fast::Deko3d::PlanPicaTransfer(
        xfer, 512U, 400U, ssaa3x.Scale, ssaa3x.ScaleY, ssaa3x.Width, ssaa3x.Height,
        ssaa3x.Scale, ssaa3x.ScaleY, ssaa3x.SsaaHalfX);
    Require(xferPlan.Valid && xferPlan.SourceWidth == 720U && xferPlan.ContentWidth == 720U &&
                xferPlan.AllocWidth == 720U && xferPlan.SourceHeight == 1280U &&
                xferPlan.ContentHeight == 1280U && !xferPlan.Linear,
            "2x-SSAA display transfer matches 720x1280 1:1 without redundant 2x oversampling or linear blit");
    Require(Fast::Deko3d::CanDirectScanoutPicaTransfer(true, true, xferPlan, ssaa3x.Width, ssaa3x.Height),
            "2x-SSAA 512x400 handheld transfer qualifies for zero-copy direct scanout");
    const auto xferPlan45x = Fast::Deko3d::PlanPicaTransfer(
        xfer, 512U, 400U, ssaa45x.Scale, ssaa45x.ScaleY, ssaa45x.Width, ssaa45x.Height,
        ssaa45x.Scale, ssaa45x.ScaleY, ssaa45x.SsaaHalfX);
    Require(xferPlan45x.Valid && xferPlan45x.SourceWidth == 1080U && xferPlan45x.ContentWidth == 1080U &&
                xferPlan45x.AllocWidth == 1080U && xferPlan45x.SourceHeight == 1920U &&
                xferPlan45x.ContentHeight == 1920U && !xferPlan45x.Linear &&
                Fast::Deko3d::CanDirectScanoutPicaTransfer(true, true, xferPlan45x, ssaa45x.Width, ssaa45x.Height),
            "2x-SSAA 512x400 docked 1080p transfer qualifies for zero-copy direct scanout");
    const auto xferPlanDrs = Fast::Deko3d::PlanPicaTransfer(
        xfer, 512U, 400U, ssaa3x.Scale, ssaa3x.ScaleY, ssaa3x.Width, ssaa3x.Height,
        ssaa45x.Scale, ssaa45x.ScaleY, ssaa45x.SsaaHalfX);
    Require(xferPlanDrs.Valid && xferPlanDrs.SourceWidth == 720U && xferPlanDrs.ContentWidth == 720U &&
                xferPlanDrs.AllocWidth == 1080U && xferPlanDrs.SourceHeight == 1280U &&
                xferPlanDrs.ContentHeight == 1280U && xferPlanDrs.AllocHeight == 1920U && !xferPlanDrs.Linear &&
                Fast::Deko3d::CanDirectScanoutPicaTransfer(true, true, xferPlanDrs, ssaa45x.Width, ssaa45x.Height),
            "2x-SSAA DRS sub-rect transfer inside 4.5x alloc keeps zero-copy direct scanout");
    Require(Fast::Deko3d::PicaPostPassContentWidth(ssaa3x) == 720U &&
                Fast::Deko3d::PicaPostPassContentWidth(ssaa45x) == 1080U,
            "2x-SSAA post/bloom content width clamps out 512->480 PoT stride padding");
    const auto nonSsaa = Fast::Deko3d::PlanPicaTargetExtent(240U, 400U, 4.5F, 16.0F / 15.0F, 240U, 400U);
    Require(Fast::Deko3d::PicaPostPassContentWidth(nonSsaa) == nonSsaa.Width,
            "non-SSAA post/bloom content width stays equal to full target extent width");
  }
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
  // Stale CoW snapshot discard on a repeated unpresented CompletionId:
  Require(ShouldDiscardStaleDirectSnapshot(42, true, 42, false, false, false),
          "exclusive upper target re-rendered for the same CompletionId discards the older step snapshot");
  Require(!ShouldDiscardStaleDirectSnapshot(42, true, 42, false, true, false),
          "shared multi-screen output keeps the captured snapshot (newer version is the other screen's pass)");
  Require(!ShouldDiscardStaleDirectSnapshot(42, true, 42, false, false, true),
          "target overwritten later in the same sample keeps the captured snapshot");
  Require(!ShouldDiscardStaleDirectSnapshot(42, true, 42, true, false, false),
          "snapshot that already matches the live version is kept");
  Require(!ShouldDiscardStaleDirectSnapshot(43, true, 42, false, false, false),
          "a different CompletionId never discards another frame's snapshot");
  Require(!ShouldDiscardStaleDirectSnapshot(0, true, 0, false, false, false),
          "zero CompletionId never discards a snapshot");
  Require(!ShouldDiscardStaleDirectSnapshot(42, false, 0, false, false, false),
          "no captured display: nothing to discard");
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
  Require(IsMultiScreenOutputTarget(true, 103U, 100U),
          "multi-screen target survives a 20 Hz scene's 3-refresh gap past the CoW window");
  Require(IsMultiScreenOutputTarget(true, 130U, 100U),
          "multi-screen target holds for 30 frames");
  Require(!IsMultiScreenOutputTarget(true, 131U, 100U),
          "multi-screen target expires once the title returns to exclusive output");
  Require(!IsMultiScreenOutputTarget(false, 100U, 100U) &&
              !IsMultiScreenOutputTarget(true, 99U, 100U),
          "multi-screen target requires a latch and monotonic frame stamps");
  // Copy-on-write direct snapshot preservation on color-writing draws (same target
  // and aliased sibling targets sharing the same VRAM address, e.g. NSMB2 pipe
  // transition where lower screen draws an opaque quad over shared 0x180b8000
  // with no MemoryFill after upper DisplayTransfer armed PendingDirectSnapshot).
  Require(ShouldPreserveDirectSnapshotOnDraw(false, 0xFU, true),
          "opaque color-writing draw preserves pending direct snapshot");
  Require(ShouldPreserveDirectSnapshotOnDraw(false, 0x7U, true),
          "partial RGB color-writing draw preserves pending direct snapshot");
  Require(!ShouldPreserveDirectSnapshotOnDraw(true, 0xFU, true),
          "depth-only prepass draw does not flush pending direct snapshot");
  Require(!ShouldPreserveDirectSnapshotOnDraw(false, 0x0U, true),
          "color-mask-zero stencil/depth draw does not flush pending direct snapshot");
  Require(!ShouldPreserveDirectSnapshotOnDraw(false, 0xFU, false),
          "draw without pending direct snapshot is a no-op");
  Require(ShouldPreserveSiblingDirectSnapshotOnDraw(false, 0xFU, 1U, 0x180b8000U, 1U, 0x180b8000U, true),
          "color-writing draw on aliased VRAM address preserves sibling pending direct snapshot");
  Require(!ShouldPreserveSiblingDirectSnapshotOnDraw(true, 0xFU, 1U, 0x180b8000U, 1U, 0x180b8000U, true),
          "depth-only draw does not flush sibling pending direct snapshot");
  Require(!ShouldPreserveSiblingDirectSnapshotOnDraw(false, 0x0U, 1U, 0x180b8000U, 1U, 0x180b8000U, true),
          "color-mask-zero draw does not flush sibling pending direct snapshot");
  Require(!ShouldPreserveSiblingDirectSnapshotOnDraw(false, 0xFU, 1U, 0x180b8000U, 2U, 0x180b8000U, true),
          "sibling target in a different namespace is unaffected");
  Require(!ShouldPreserveSiblingDirectSnapshotOnDraw(false, 0xFU, 1U, 0x180b8000U, 1U, 0x18100000U, true),
          "sibling target at a different VRAM address is unaffected");
  Require(!ShouldPreserveSiblingDirectSnapshotOnDraw(false, 0xFU, 1U, 0U, 1U, 0U, true),
          "zero physical address never triggers sibling preservation");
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
    // Shared-address lower-screen transfer (InputSize=240x400 stride, OutputSize=240x320, unscaled):
    // both 240x400 and 240x320 rank tier 2 so WriteSerial recency breaks the tie safely.
    Require(PicaTransferTargetMatchTier(240, 320, 240, 400, 0, 320, 0U) == 2U,
            "unscaled 240x320 target on 240x400->240x320 transfer ranks tier 2");
    Require(PicaTransferTargetMatchTier(480, 400, 480, 800, 0, 400, 2U) == 0U,
            "scaled downscale must not rank half-height target as exact match");
    {
      Fast::Renderer3ds::PicaDisplayTransferView strideLower{};
      strideLower.InputPhysicalAddress = 0x18000000U;
      strideLower.OutputPhysicalAddress = 0x18200000U;
      strideLower.InputWidth = 240U;
      strideLower.InputHeight = 400U;
      strideLower.OutputWidth = 240U;
      strideLower.OutputHeight = 320U;
      const auto stridePlan = PlanPicaTransfer(strideLower, 240U, 320U, 3.0F, 3.0F, 720U, 960U);
      Require(stridePlan.Valid && stridePlan.OutputWidth == 240U && stridePlan.OutputHeight == 320U &&
                  stridePlan.SourceY == 0U && stridePlan.SourceHeight == 960U,
              "unscaled 240x320 target on 240x400 stride transfer plans full 240x320 output");
    }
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
    // Akokoo rc.9 item 1: written Mii-sized RTTs survive a dock change; screen targets do not.
    Require(PicaKeepRttAcrossScaleChange(64U, 64U, 7U, true, 0U, 147456U),
            "dock change keeps a written 64x64 Mii portrait RTT");
    Require(PicaKeepRttAcrossScaleChange(256U, 256U, 3U, true, 0U, 5308416U),
            "dock change keeps a written 256x256 CFL face texture RTT");
    Require(!PicaKeepRttAcrossScaleChange(64U, 64U, 0U, true, 0U, 147456U),
            "dock change drops an unwritten RTT");
    Require(!PicaKeepRttAcrossScaleChange(64U, 64U, 7U, false, 0U, 147456U),
            "dock change drops a target without memory");
    Require(!PicaKeepRttAcrossScaleChange(240U, 400U, 9U, true, 0U, 7776000U),
            "dock change drops the upper-screen target (rebuilt every frame)");
    Require(!PicaKeepRttAcrossScaleChange(240U, 320U, 9U, true, 0U, 6220800U),
            "dock change drops the lower-screen target");
    Require(!PicaKeepRttAcrossScaleChange(256U, 512U, 9U, true, 0U, 10616832U),
            "dock change drops the 256x512 frame capture");
    Require(!PicaKeepRttAcrossScaleChange(64U, 64U, 7U, true, kPicaCarriedRttMaxBytes - 100U, 147456U),
            "dock change stops carrying RTTs past the byte budget");
    Require(!PicaKeepRttAcrossScaleChange(64U, 64U, 7U, true, kPicaCarriedRttMaxBytes + 1U, 1U),
            "dock change budget arithmetic never wraps");
    // Fable P2 review: sort <=256x256 dock-preserved candidates by Bytes ascending
    // so 64x64 Mii portraits always beat 5.3 MiB 256x256 RTTs under the 24 MiB cap,
    // and age out stale carried targets by LastUsedFrame.
    Require(!PicaCarriedRttShouldAgeOut(1000U, 1000U), "fresh carried RTT does not age out");
    Require(!PicaCarriedRttShouldAgeOut(1000U + kPicaCarriedRttMaxIdleFrames - 1U, 1000U),
            "carried RTT one frame before idle threshold stays live");
    Require(PicaCarriedRttShouldAgeOut(1000U + kPicaCarriedRttMaxIdleFrames, 1000U),
            "carried RTT at idle threshold ages out");
    Require(!PicaCarriedRttShouldAgeOut(50U, 100U), "frame wrap/monotonic guard never ages out");
    {
        const uint64_t now = 5000U;
        const uint64_t big256 = 5308416U; // ~5.06 MiB (256x256 @ 4.5x)
        const uint64_t mii64 = 331776U;   // ~324 KiB (64x64 @ 4.5x)
        // Put five 5.3 MiB RTTs FIRST (exceeding 24 MiB) and three 64x64 Mii RTTs AFTER them,
        // plus one aged-out 64x64 target and one oversized screen target.
        const std::vector<PicaCarriedRttCandidate> cands = {
            {0U, 256U, 256U, 10U, true, big256, now - 5U},
            {1U, 256U, 256U, 11U, true, big256, now - 4U},
            {2U, 256U, 256U, 12U, true, big256, now - 3U},
            {3U, 256U, 256U, 13U, true, big256, now - 2U},
            {4U, 256U, 256U, 14U, true, big256, now - 1U},
            {5U, 64U, 64U, 1U, true, mii64, now - 100U},
            {6U, 64U, 64U, 2U, true, mii64, now - 20U},
            {7U, 64U, 64U, 3U, true, mii64, now - 10U},
            {8U, 64U, 64U, 4U, true, mii64, now - kPicaCarriedRttMaxIdleFrames}, // aged out
            {9U, 240U, 400U, 99U, true, 7776000U, now},                          // screen target
        };
        const auto picked = SelectPicaCarriedRttCandidates(cands, now);
        const auto has = [&](size_t idx) {
            return std::find(picked.begin(), picked.end(), idx) != picked.end();
        };
        Require(has(5U) && has(6U) && has(7U),
                "all three live 64x64 Mii RTTs beat five 5.3 MiB 256x256 RTTs under 24 MiB cap");
        Require(!has(8U), "aged-out 64x64 carried RTT is dropped");
        Require(!has(9U), "oversized screen target is dropped");
        // Four of the five 5.3 MiB targets fit after the three Mii portraits (~22.2 MiB <= 24 MiB);
        // the oldest one (idx 0) is the one dropped by LastUsedFrame tie-break.
        Require(has(4U) && has(3U) && has(2U) && has(1U) && !has(0U),
                "remaining budget keeps the most recently used 256x256 RTTs and drops the oldest");
    }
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
  Require(ParseEarlySubmitDraws(false, "") == kEarlySubmitDefaultDraws &&
              ResolveDeko3dEarlySubmitDraws(false, "") == kEarlySubmitDefaultDraws,
          "no file: early submit defaults ON at 64 draws now that pre-submit WFI and GPU-only post-FX barriers are safe");
  Require(ParseEarlySubmitDraws(false, "0") == kEarlySubmitDefaultDraws &&
              ResolveDeko3dEarlySubmitDraws(false, "0") == kEarlySubmitDefaultDraws,
          "no file: ignores text and uses default 64 draws");
  Require(ParseEarlySubmitDraws(true, "") == kEarlySubmitDefaultDraws, "empty file: default part size");
  Require(ParseEarlySubmitDraws(true, "1") == kEarlySubmitDefaultDraws, "1 (the menu's on): default part size");
  Require(ParseEarlySubmitDraws(true, "0") == 0U, "0: off");
  Require(ParseEarlySubmitDraws(true, "0\r") == 0U, "0 with a line end: off");
  Require(ParseEarlySubmitDraws(true, " 48 ") == 48U && ResolveDeko3dEarlySubmitDraws(true, "48") == 48U,
          "a number: draws per part");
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
  Require(!Deko3dIsEarlyTailLate(false, 0ULL, 1'200'000ULL, 10'670'000ULL),
          "NSMB2 World Map 10.67 ms actual GPU busy frame must not trigger gpu_late");
  Require(Deko3dIsEarlyTailLate(false, 0ULL, 1'200'000ULL, 14'500'000ULL),
          "heavy frame (>= 14.0 ms total GPU busy) without display-release wait must report late");
  // Pipelined GPU timestamps: when Frame N's t[0] lands before Frame N-1's
  // end (overlap = 5 ms) and Frame N has 10.67 ms of actual GPU busy work,
  // raw (t[1]-t[0]) + tail would exceed 15 ms, whereas SplitGpuScene(start, t[1])
  // + tail yields 10.67 ms and stays below kEarlyTailLightFrameBusyCeilingNs.
  {
    const uint64_t ticksPerMs = 1'000'000ULL;
    const uint64_t t0 = 100U * ticksPerMs;
    const uint64_t prevEnd = 105U * ticksPerMs; // 5 ms overlap behind previous frame
    const uint64_t t1 = 114'470'000ULL;         // 9.47 ms actual scene busy
    const uint64_t tailNs = 1'200'000ULL;       // 1.20 ms scanout tail -> 10.67 ms total
    const uint64_t start = prevEnd > t0 && prevEnd < t1 ? prevEnd : t0;
    const GpuSceneSplit split = SplitGpuScene(start, t1, {});
    const uint64_t actualBusyNs = split.Busy() + tailNs;
    const uint64_t rawWithOverlapNs = (t1 - t0) + tailNs;
    Require(rawWithOverlapNs > kEarlyTailLightFrameBusyCeilingNs &&
                actualBusyNs == 10'670'000ULL &&
                !Deko3dIsEarlyTailLate(false, 0ULL, tailNs, actualBusyNs),
            "pipelined overlap behind previous frame must not inflate early-tail busy classification");
  }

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

    d.Stencil.Enabled = true;
    Require(!IsPica2dUiOrArtworkDrawPlan(d),
            "placement 1 with stencil enabled is 3D shadow/mask geometry, not 2D UI");
    d.Stencil.Enabled = false;
  }

  // Explicit layers/domains and small offscreen targets still take precedence.
  {
    auto d = makeDraw();
    d.Composition.Layer = Layer::OpaqueWorld;
    d.WidescreenPlacement = 2U;
    Require(!IsPica2dUiOrArtworkDrawPlan(d), "explicit OpaqueWorld layer is never 2D UI");
    Require(IsPica3dWorldDrawForFxaa(d, false, false), "explicit OpaqueWorld layer triggers FXAA");
    Require(!IsPica3dWorldDrawForFxaa(d, false, true), "copy reference suppresses explicit layer FXAA");

    // config/post_repaint (MSR): a full-viewport single-copy repaint over a
    // picture the pass already ran on re-arms it; HUD pieces, 2D layers,
    // multi-texture composites and pre-pass repaints do not.
    Require(RepaintsPassedPicaScene(true, 1U, 0.0F, 0.0F, 240.0F, 400.0F, 240U, 400U, true, true),
            "full-viewport copy repaint over a passed 3D picture re-arms the pass");
    Require(RepaintsPassedPicaScene(true, 1U, 0.0F, 0.0F, 240.1F, 400.2F, 240U, 400U, true, true),
            "float24-rounded full viewport (MSR: 240.1x400.2) re-arms the pass");
    Require(!RepaintsPassedPicaScene(true, 1U, 0.0F, 0.0F, 238.0F, 400.0F, 240U, 400U, true, true),
            "viewport two pixels short of the target is not a full repaint");
    Require(!RepaintsPassedPicaScene(true, 1U, 0.0F, 0.0F, 240.0F, 400.0F, 240U, 400U, true, false),
            "repaint before the pass ran changes nothing");
    Require(!RepaintsPassedPicaScene(true, 1U, 117.0F, 256.0F, 120.0F, 160.0F, 240U, 400U, true, true),
            "partial-viewport copy (HUD, minimap) never re-arms the pass");
    Require(!RepaintsPassedPicaScene(false, 1U, 0.0F, 0.0F, 240.0F, 400.0F, 240U, 400U, true, true),
            "full-screen 2D layer without a copy never re-arms the pass");
    Require(!RepaintsPassedPicaScene(true, 2U, 0.0F, 0.0F, 240.0F, 400.0F, 240U, 400U, true, true),
            "multi-texture composite is not a plain repaint");
    Require(!RepaintsPassedPicaScene(true, 1U, 0.0F, 0.0F, 240.0F, 400.0F, 240U, 400U, false, true),
            "target without 3D never re-arms the pass");
    Require(!RepaintsPassedPicaScene(true, 1U, 0.0F, 0.0F, 240.0F, 400.0F, 0U, 0U, true, true),
            "unknown framebuffer never re-arms the pass");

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

  // Title-opt-in unmipmapped world texture upscaling: off by default, keeps
  // 2D UI / FXAA classification separate, and excludes dynamic VRAM rewrites.
  {
    Require(!Fast::Deko3d::UpscaleUnmipmappedWorldTextures(),
            "world texture upscaling defaults to false for 3D titles");
    Fast::Deko3d::SetUpscaleUnmipmappedWorldTextures(true);
    Require(Fast::Deko3d::UpscaleUnmipmappedWorldTextures(),
            "SetUpscaleUnmipmappedWorldTextures(true) enables opt-in world upscaling");
    Fast::Deko3d::SetUpscaleUnmipmappedWorldTextures(false);
    Require(!Fast::Deko3d::UpscaleUnmipmappedWorldTextures(),
            "SetUpscaleUnmipmappedWorldTextures(false) restores default");

    auto worldDraw = makeDraw();
    worldDraw.WidescreenPlacement = 1U;
    worldDraw.DepthTestEnabled = true;
    worldDraw.DepthWriteEnabled = true;
    worldDraw.DepthCompare = Compare::LessOrEqual;
    const bool is2d = IsPica2dUiOrArtworkDrawPlan(worldDraw);
    Require(!is2d && IsPica3dWorldDrawForFxaa(worldDraw, is2d, false),
            "depth-tested world draw stays 3D for FXAA regardless of world upscaling");
    Require(!IsPicaWorldUpscaleDrawPlan(worldDraw, is2d, false),
            "world upscaling draw plan stays false when title opt-in is off");
    Require(IsPicaWorldUpscaleDrawPlan(worldDraw, is2d, true),
            "depth-tested top-screen draw is eligible for opt-in world upscaling");
    Require(!IsPicaWorldUpscaleDrawPlan(worldDraw, true, true),
            "2D UI draws stay on the UI upscale path rather than world path");
    auto depthOnly = worldDraw;
    depthOnly.DepthOnly = true;
    Require(!IsPicaWorldUpscaleDrawPlan(depthOnly, false, true),
            "depth-only prepass draw never requests world upscaling");
    auto smallRtt = worldDraw;
    smallRtt.FramebufferWidth = 128U;
    smallRtt.FramebufferHeight = 128U;
    Require(!IsPicaWorldUpscaleDrawPlan(smallRtt, false, true),
            "small offscreen target never requests world upscaling");

    // Texture & upscaled image keys distinguish native/UI/world modes and wrap variants.
    Fast::Renderer3ds::PicaTextureView tex{};
    tex.PhysicalAddress = 0x18120000U;
    tex.Width = 256U;
    tex.Height = 128U;
    tex.NativeFormat = 13U;
    tex.NativeWrapT = 3U;
    const auto tkNative = MakePicaTextureKey(tex, 0xABCDU, 0U);
    const auto tkUi = MakePicaTextureKey(tex, 0xABCDU, 1U);
    const auto tkWorld = MakePicaTextureKey(tex, 0xABCDU, 2U);
    Require(!(tkNative == tkUi) && !(tkUi == tkWorld) && !(tkNative == tkWorld),
            "PicaTextureKey distinguishes native, UI upscale, and world upscale modes");
    const auto ikClamp = MakePicaUpscaledImageKey(tex, 0xABCDU, 0x10U, 4U);
    const auto ikMirror = MakePicaUpscaledImageKey(tex, 0xABCDU, 0x18U, 4U);
    const auto ikScale2 = MakePicaUpscaledImageKey(tex, 0xABCDU, 0x18U, 2U);
    Require(!(ikClamp == ikMirror) && !(ikMirror == ikScale2),
            "MakePicaUpscaledImageKey distinguishes wrap/mode flags and scale");

    // Per-address stability tracker: static textures settle after 6 frames / 4 observations,
    // dynamic per-frame or cyclic rewrites are excluded immediately, and level transitions recover.
    PicaAddressStability staticAddr{};
    for (uint64_t f = 100U; f <= 105U; ++f) {
      ObservePicaAddressStability(staticAddr, 0x1111ULL, f);
      ObservePicaAddressStability(staticAddr, 0x1111ULL, f); // repeated draws in same frame
      Require(!IsPicaAddressDynamic(staticAddr, f) &&
                  !IsPicaAddressStableForWorldUpscale(staticAddr, 0x1111ULL, f),
              "static world texture waits for stability settling window");
    }
    ObservePicaAddressStability(staticAddr, 0x1111ULL, 106U);
    Require(!IsPicaAddressDynamic(staticAddr, 106U) &&
                IsPicaAddressStableForWorldUpscale(staticAddr, 0x1111ULL, 106U),
            "static world texture becomes eligible after settling window");

    // Level transition reuse of the same guest address after > 90 frames recovers cleanly.
    ObservePicaAddressStability(staticAddr, 0x2222ULL, 300U);
    Require(!IsPicaAddressDynamic(staticAddr, 300U) &&
                !IsPicaAddressStableForWorldUpscale(staticAddr, 0x2222ULL, 300U),
            "level transition hash change resets settling without flagging dynamic");
    for (uint64_t f = 301U; f <= 306U; ++f) {
      ObservePicaAddressStability(staticAddr, 0x2222ULL, f);
    }
    Require(IsPicaAddressStableForWorldUpscale(staticAddr, 0x2222ULL, 306U),
            "level-transition texture settles and becomes eligible again");

    // Dynamically rewritten animated VRAM atlas (changes every 2 frames or ping-pongs A<->B).
    PicaAddressStability dynAddr{};
    ObservePicaAddressStability(dynAddr, 0xAAAAULL, 50U);
    ObservePicaAddressStability(dynAddr, 0xBBBBULL, 52U);
    Require(IsPicaAddressDynamic(dynAddr, 52U) &&
                !IsPicaAddressStableForWorldUpscale(dynAddr, 0xBBBBULL, 52U),
            "rapid per-address rewrite immediately flags dynamic and blocks world upscaling");
    for (uint64_t f = 54U; f < 100U; f += 2U) {
      const uint64_t h = ((f / 2U) & 1U) != 0U ? 0xAAAAULL : 0xBBBBULL;
      ObservePicaAddressStability(dynAddr, h, f);
      Require(IsPicaAddressDynamic(dynAddr, f) && !IsPicaAddressStableForWorldUpscale(dynAddr, h, f),
              "cyclic ping-pong animated atlas stays excluded from world upscaling");
    }
    // After staying completely unchanged for >= kPicaWorldDynamicCooldownFrames, address cools down.
    for (uint64_t f = 100U; f <= 300U; f += 20U) {
      ObservePicaAddressStability(dynAddr, 0xCCCCULL, f);
    }
    Require(!IsPicaAddressDynamic(dynAddr, 300U) &&
                IsPicaAddressStableForWorldUpscale(dynAddr, 0xCCCCULL, 300U),
            "previously dynamic address recovers once static across full cooldown window");

    // Dynamic high-churn texture-pack miss quarantine (e.g. NSMB2's animated
    // 1024x1024 ETC1A4 level tileset atlas).
    PicaPackMissQuarantine quarantine{};
    const PicaPackQuarantineKey atlasKey{0x18100000U, 1024U, 1024U, 13U};
    const PicaPackQuarantineKey staticKey{0x18200000U, 1024U, 1024U, 13U};
    const PicaPackQuarantineKey smallKey{0x18300000U, 128U, 128U, 13U};

    // First 5 changing misses within 60 frames stay below threshold.
    for (uint32_t i = 0U; i < 5U; ++i) {
      quarantine.RecordMiss(atlasKey, 0x1000ULL + i, 10U + i * 2U);
      Require(!quarantine.ShouldSkipPackLookup(atlasKey, 10U + i * 2U),
              "atlas must not quarantine before 6 consecutive changing misses");
    }
    // 6th changing miss within 60 frames quarantines the key.
    quarantine.RecordMiss(atlasKey, 0x1005ULL, 20U);
    Require(quarantine.ShouldSkipPackLookup(atlasKey, 20U) &&
                quarantine.ShouldSkipPackLookup(atlasKey, 319U),
            "6th changing miss within 60 frames quarantines high-churn atlas");
    // Static texture at a different address (or repeated unchanged hash) stays unquarantined.
    for (uint32_t i = 0U; i < 12U; ++i) {
      quarantine.RecordMiss(staticKey, 0x9999ULL, 10U + i);
      Require(!quarantine.ShouldSkipPackLookup(staticKey, 10U + i),
              "unchanged static hash must never trigger high-churn quarantine");
    }
    // Small textures (< 256x256) are never quarantined.
    for (uint32_t i = 0U; i < 12U; ++i) {
      quarantine.RecordMiss(smallKey, 0x2000ULL + i, 10U + i);
      Require(!quarantine.ShouldSkipPackLookup(smallKey, 10U + i),
              "small textures below 256x256 must not be quarantined");
    }
    // Slow misses (> 60 frames apart) reset the window and do not quarantine.
    const PicaPackQuarantineKey slowKey{0x18400000U, 512U, 512U, 13U};
    for (uint32_t i = 0U; i < 10U; ++i) {
      quarantine.RecordMiss(slowKey, 0x3000ULL + i, 100U + static_cast<uint64_t>(i) * 70U);
      Require(!quarantine.ShouldSkipPackLookup(slowKey, 100U + static_cast<uint64_t>(i) * 70U),
              "slow misses spaced beyond 60 frames must not quarantine");
    }
    // Periodic safety re-probe after 300 frames: allows one probe; miss extends quarantine.
    Require(!quarantine.ShouldSkipPackLookup(atlasKey, 320U),
            "quarantined atlas allows periodic re-probe after 300 frames");
    quarantine.RecordMiss(atlasKey, 0x1006ULL, 320U);
    Require(quarantine.ShouldSkipPackLookup(atlasKey, 321U) &&
                quarantine.ShouldSkipPackLookup(atlasKey, 619U),
            "failed re-probe extends quarantine for another 300 frames");
    // A pack hit immediately clears quarantine.
    quarantine.RecordHit(atlasKey);
    Require(!quarantine.ShouldSkipPackLookup(atlasKey, 322U),
            "pack hit clears quarantine immediately");
    // Re-quarantine and verify Reset() clears everything (scene change / pack reload).
    for (uint32_t i = 0U; i < 6U; ++i) {
      quarantine.RecordMiss(atlasKey, 0x4000ULL + i, 700U + i);
    }
    Require(quarantine.ShouldSkipPackLookup(atlasKey, 706U),
            "re-quarantine works cleanly after earlier hit");
    quarantine.Reset();
    Require(!quarantine.ShouldSkipPackLookup(atlasKey, 707U),
            "Reset clears all quarantined addresses for new scenes or pack reloads");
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
  // PicaLightingUniformProgramFunctions (used exclusively by parametric uber
  // fragment shaders, never specialized shaders) was intentionally updated to
  // replace its GLSL switch with structured if/else so uam never emits broken
  // PBK/PCNT(imm=-8/-16) overlapping loops on Maxwell SM53.
  Require(ShaderTextKey(ShaderStage::Fragment, PicaLightingUniformProgramFunctions) == 0xE3AE32A3BDBDD522ULL,
          "PicaLightingUniformProgramFunctions must match switch-free Maxwell-safe uber hash");
  Require(ShaderTextKey(ShaderStage::Fragment, PicaLightingUniformProgramBody) == 0x821EA29C6C9EC023ULL,
          "PicaLightingUniformProgramBody must match v0.2.0 shader pack hash");
  // Maxwell uam switch-free invariant for header-only parametric uber GLSL building blocks.
  Require(PicaLightingUniformProgramFunctions.find("switch") == std::string_view::npos &&
              PicaProcTexCode.find("switch") == std::string_view::npos,
          "parametric uber GLSL building blocks must contain zero GLSL switch statements");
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
  Require(normal.GainDoublings == 0U, "glyph outline: default gain adds no doubling pass");
  {
    const auto boosted = PlanPicaGlyphOutline(1.5F, 3.0F, merger, alphaBlend, false, 2.0F);
    Require(boosted.Active && boosted.GainDoublings == 1U &&
                boosted.InnerWeight == normal.InnerWeight && boosted.ReachPixels == normal.ReachPixels,
            "glyph outline: gain 2 adds exactly one saturating doubling, weights/reach unchanged");
    Require(PlanPicaGlyphOutline(1.5F, 3.0F, merger, alphaBlend, false, 4.0F).GainDoublings == 2U,
            "glyph outline: gain 4 adds two doublings");
    Require(PlanPicaGlyphOutline(1.5F, 3.0F, merger, alphaBlend, false, 1.5F).GainDoublings == 0U,
            "glyph outline: sub-2 gain stays off");
    Require(!PlanPicaGlyphOutline(0.0F, 3.0F, merger, alphaBlend, false, 4.0F).Active,
            "glyph outline: gain never enables an outline by itself");
  }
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

// The 3D-only post pass of titles that composite a scene rendered elsewhere.
void TestPostPassSceneComposite() {
  using Fast::Deko3d::IsPicaSceneCompositeDrawForPost;
  // Composite: a copy of an unprocessed 3D scene over (nearly) the whole target.
  Require(IsPicaSceneCompositeDrawForPost(true, true, false, 0, 0, 1080, 1920, 1080U, 1920U) &&
              IsPicaSceneCompositeDrawForPost(true, true, false, -40, -60, 1200, 2040, 1080U, 1920U) &&
              IsPicaSceneCompositeDrawForPost(true, true, false, 54, 96, 1026, 1824, 1080U, 1920U),
          "scene composite: a fullscreen copy of an unprocessed 3D scene arms the post pass");
  Require(!IsPicaSceneCompositeDrawForPost(true, false, false, 0, 0, 1080, 1920, 1080U, 1920U) &&
              !IsPicaSceneCompositeDrawForPost(false, true, false, 0, 0, 1080, 1920, 1080U, 1920U) &&
              !IsPicaSceneCompositeDrawForPost(true, true, true, 0, 0, 1080, 1920, 1080U, 1920U),
          "scene composite: a processed copy, no copy, or a depth-only draw never arms it");
  Require(!IsPicaSceneCompositeDrawForPost(true, true, false, 0, 0, 540, 1920, 1080U, 1920U) &&
              !IsPicaSceneCompositeDrawForPost(true, true, false, 200, 0, 1080, 1920, 1080U, 1920U) &&
              !IsPicaSceneCompositeDrawForPost(true, true, false, 0, 0, 1080, 1700, 1080U, 1920U) &&
              !IsPicaSceneCompositeDrawForPost(true, true, false, 0, 0, 0, 1920, 1080U, 1920U) &&
              !IsPicaSceneCompositeDrawForPost(true, true, false, 0, 0, 1080, 1920, 0U, 1920U),
          "scene composite: partial copies (wipe patches, icons) and empty viewports do not");
  {
    struct Surface {
      Fast::PicaRawCopy::CopySurfaceMeta Meta;
    };
    std::map<uint64_t, Surface> surfaces;
    surfaces[1].Meta.Unprocessed3d = true;
    surfaces[2].Meta.Unprocessed3d = false;
    Fast::PicaRawCopy::CopyConsumerResolution direct;
    direct.DirectBind = true;
    direct.DirectSurfaceIdentity = 1;
    Fast::PicaRawCopy::CopyConsumerResolution processed = direct;
    processed.DirectSurfaceIdentity = 2;
    Fast::PicaRawCopy::CopyConsumerResolution lost = direct;
    lost.DirectSurfaceIdentity = 9;
    Fast::PicaRawCopy::CopyConsumerResolution groups;
    groups.Groups.resize(2);
    groups.Groups[0].SurfaceIdentity = 2;
    groups.Groups[1].SurfaceIdentity = 1;
    Fast::PicaRawCopy::CopyConsumerResolution groupsProcessed;
    groupsProcessed.Groups.resize(1);
    groupsProcessed.Groups[0].SurfaceIdentity = 2;
    using Fast::PicaRawCopy::CopyResolutionCarriesUnprocessed3d;
    Require(CopyResolutionCarriesUnprocessed3d(direct, surfaces) &&
                !CopyResolutionCarriesUnprocessed3d(processed, surfaces) &&
                !CopyResolutionCarriesUnprocessed3d(lost, surfaces) &&
                CopyResolutionCarriesUnprocessed3d(groups, surfaces) &&
                !CopyResolutionCarriesUnprocessed3d(groupsProcessed, surfaces) &&
                !Fast::PicaRawCopy::CopySurfaceMeta{}.Unprocessed3d,
            "raw copy: unprocessed 3D is carried through direct binds and region groups, lost surfaces count as processed");
  }
  {
    using Fast::Deko3d::IsPica2dUiOrArtworkDrawPlan;
    using Fast::Deko3d::IsPicaPostProcessDrawForFxaa;
    using Domain = Fast::Renderer3ds::PicaCompositionDomain;
    using Layer = Fast::Renderer3ds::PicaCompositionLayer;
    using BlendEq = Fast::Renderer3ds::NativeBlendEquation;
    using BlendFactor = Fast::Renderer3ds::NativeBlendFactor;

    auto makeUpperPostDraw = []() {
      Fast::Renderer3ds::PicaDrawView draw{};
      draw.FramebufferWidth = 240U;
      draw.FramebufferHeight = 400U;
      draw.WidescreenPlacement = 1U;
      draw.DepthTestEnabled = false;
      draw.DepthWriteEnabled = false;
      draw.CompositionDomain = Domain::Unknown;
      draw.Composition.Layer = Layer::Unknown;
      return draw;
    };

    // Fullscreen RTT-textured ortho bloom/blur composite quad after 3D draws:
    // must NOT trigger premature ApplyTargetFxaa (works in both 16:9 and 5:3).
    auto rttBloom = makeUpperPostDraw();
    Require(IsPicaPostProcessDrawForFxaa(rttBloom, 0xFU, true, 0, 0, 1080, 1920, 1080U, 1920U, 1080U, 1920U),
            "post-process guard: fullscreen RTT bloom composite (placement 1) stays in 3D post pass");
    rttBloom.WidescreenPlacement = 0U;
    Require(IsPicaPostProcessDrawForFxaa(rttBloom, 0xFU, true, 0, 0, 1080, 1920, 1080U, 1920U, 1080U, 1920U),
            "post-process guard: fullscreen RTT bloom composite (placement 0 / 5:3) stays in 3D post pass");

    // Fullscreen additive / destination-alpha atmospheric glow/fog quad stays in World.
    auto additiveFog = makeUpperPostDraw();
    additiveFog.Blend.Enabled = true;
    additiveFog.Blend.EquationRgb = BlendEq::Add;
    additiveFog.Blend.SourceRgb = BlendFactor::SourceAlpha;
    additiveFog.Blend.DestRgb = BlendFactor::One;
    Require(IsPicaPostProcessDrawForFxaa(additiveFog, 0xFU, false, 0, 0, 1080, 1920, 1080U, 1920U, 1080U, 1920U),
            "post-process guard: fullscreen additive screen glow stays in 3D post pass");

    auto dstAlphaPost = makeUpperPostDraw();
    dstAlphaPost.Blend.Enabled = true;
    dstAlphaPost.Blend.EquationRgb = BlendEq::Add;
    dstAlphaPost.Blend.DestRgb = BlendFactor::DestAlpha;
    Require(IsPicaPostProcessDrawForFxaa(dstAlphaPost, 0xFU, false, 0, 0, 1080, 1920, 1080U, 1920U, 1080U, 1920U),
            "post-process guard: fullscreen DestAlpha post-process quad stays in 3D post pass");

    // Atmosphere-layer quad (tagged by CtrWidescreenFilter for fullscreen atmospheric
    // fog/RTT composites) is neither 2D UI nor a premature FXAA trigger.
    auto atmosFog = makeUpperPostDraw();
    atmosFog.Composition.Layer = Layer::Atmosphere;
    Require(!IsPica2dUiOrArtworkDrawPlan(atmosFog) &&
                IsPicaPostProcessDrawForFxaa(atmosFog, 0xFU, false, 0, 0, 1080, 1920, 1080U, 1920U, 1080U, 1920U),
            "post-process guard: Atmosphere layer fullscreen fog/post quad never triggers premature FXAA");

    // Alpha-only write mask (R/G/B masked off) never triggers HUD FXAA split.
    auto alphaOnlyMask = makeUpperPostDraw();
    Require(IsPicaPostProcessDrawForFxaa(alphaOnlyMask, 0x8U, false, 0, 0, 200, 200, 200U, 200U, 1080U, 1920U),
            "post-process guard: alpha-only write mask never triggers FXAA HUD split");

    // Subsequent sub-fullscreen 2D HUD sprite (Ui domain, placement 2, or partial
    // viewport/scissor) MUST trigger ApplyTargetFxaa right before HUD draws.
    auto hudSprite = makeUpperPostDraw();
    hudSprite.CompositionDomain = Domain::Ui;
    Require(IsPica2dUiOrArtworkDrawPlan(hudSprite) &&
                !IsPicaPostProcessDrawForFxaa(hudSprite, 0xFU, false, 0, 0, 1080, 1920, 1080U, 1920U, 1080U, 1920U) &&
                !IsPicaPostProcessDrawForFxaa(hudSprite, 0xFU, true, 0, 0, 1080, 1920, 1080U, 1920U, 1080U, 1920U),
            "post-process guard: Ui-tagged HUD sprite (even sampling an RTT icon) triggers FXAA split");

    auto hudCanvas = makeUpperPostDraw();
    hudCanvas.WidescreenPlacement = 2U;
    Require(IsPica2dUiOrArtworkDrawPlan(hudCanvas) &&
                !IsPicaPostProcessDrawForFxaa(hudCanvas, 0xFU, true, 0, 0, 1080, 1920, 1080U, 1920U, 1080U, 1920U),
            "post-process guard: native UI canvas (placement 2) always triggers FXAA split");

    auto partialViewportHud = makeUpperPostDraw();
    Require(!IsPicaPostProcessDrawForFxaa(partialViewportHud, 0xFU, true, 0, 0, 400, 400, 1080U, 1920U, 1080U, 1920U) &&
                !IsPicaPostProcessDrawForFxaa(partialViewportHud, 0xFU, true, 0, 0, 1080, 1920, 400U, 1920U, 1080U, 1920U),
            "post-process guard: sub-fullscreen viewport or scissor never treated as fullscreen post-process");

    // Pause dim scrim & real opaque black fade (non-RTT, normal alpha blend or non-blended,
    // not Atmosphere) still split cleanly before UI / fade.
    auto pauseDimScrim = makeUpperPostDraw();
    pauseDimScrim.Blend.Enabled = true;
    pauseDimScrim.Blend.EquationRgb = BlendEq::Add;
    pauseDimScrim.Blend.SourceRgb = BlendFactor::SourceAlpha;
    pauseDimScrim.Blend.DestRgb = BlendFactor::OneMinusSourceAlpha;
    Require(IsPica2dUiOrArtworkDrawPlan(pauseDimScrim) &&
                !IsPicaPostProcessDrawForFxaa(pauseDimScrim, 0xFU, false, 0, 0, 1080, 1920, 1080U, 1920U, 1080U, 1920U),
            "post-process guard: Pause dim scrim / normal alpha fade triggers FXAA split cleanly");
  }
}

// The named looks of config/post_tune (look=cinematic|neutral|scifi).
void TestPostTuneLooks() {
  // Named looks. No look key, look=cinematic, look=default and an unknown look keep the cinematic look.
  using Fast::Deko3d::ParsePicaPostTuning;
  const auto cinematic = ParsePicaPostTuning("");
  const auto same = [](const Fast::Deko3d::PicaPostTuning& a, const Fast::Deko3d::PicaPostTuning& b) {
    return a.Lift == b.Lift && a.GiStrength == b.GiStrength && a.Ao == b.Ao && a.AoRadius == b.AoRadius &&
           a.AoGain == b.AoGain && a.Exposure == b.Exposure && a.Gamma == b.Gamma &&
           a.Saturation == b.Saturation && a.Vibrance == b.Vibrance && a.SharpenStrength == b.SharpenStrength &&
           a.BloomMix == b.BloomMix && a.LightroomStrength == b.LightroomStrength && a.AoFar == b.AoFar;
  };
  Require(same(ParsePicaPostTuning("look=cinematic"), cinematic) &&
              same(ParsePicaPostTuning("look=default"), cinematic) &&
              same(ParsePicaPostTuning("look=vibrant"), cinematic) &&
              same(Fast::Deko3d::PicaPostTuningForLook(Fast::Deko3d::PicaPostLook::Cinematic), cinematic) &&
              cinematic.Gamma == 1.271F && cinematic.LightroomStrength == 1.0F,
          "post look: the default, look=cinematic and unknown looks use the cinematic preset");
  const auto neutral = ParsePicaPostTuning("look=neutral");
  Require(neutral.Exposure == 1.0F && neutral.Gamma == 1.0F && neutral.Saturation == 0.0F &&
              neutral.LightroomStrength == 0.0F && neutral.Lift == 1.0F &&
              neutral.Vibrance == cinematic.Vibrance && neutral.SharpenStrength == cinematic.SharpenStrength &&
              neutral.BloomMix == cinematic.BloomMix && neutral.Ao == cinematic.Ao &&
              neutral.GiStrength == cinematic.GiStrength,
          "post look: neutral drops the tone and hue shifts only");
  const auto scifi = ParsePicaPostTuning("look=scifi");
  Require(scifi.Gamma == 1.0F && scifi.LightroomStrength == 0.0F && scifi.GiStrength == 0.25F && scifi.Ao == 0.9F &&
              scifi.AoRadius == 3.5F && scifi.AoGain == 0.4F && scifi.BloomMix == 0.2F,
          "post look: scifi is neutral plus its GI, AO and bloom values");
  const auto overridden = ParsePicaPostTuning("gamma=1.1 look=neutral bloom=0");
  Require(overridden.Gamma == 1.1F && overridden.BloomMix == 0.0F && overridden.Saturation == 0.0F,
          "post look: keys override the look wherever they stand in the line");
  // The neutral look's post params are what the shader's uniform skips test for
  // (gamma 1, saturation 0, lift 1: no pow(), no divides).
  const auto uv = Fast::Deko3d::PlanPicaScanoutUv(true, 1080U, 1920U, 1088U, 1920U);
  const auto neutralPost = Fast::Deko3d::BuildPicaScanoutPostParams(uv, true, true, true, neutral);
  const auto cinematicPost = Fast::Deko3d::BuildPicaScanoutPostParams(uv, true, true, true, cinematic);
  Require(neutralPost.Gamma == 1.0F && neutralPost.Saturation == 0.0F && neutralPost.Lift == 1.0F &&
              neutralPost.Lightroom == 0.0F && neutralPost.Exposure == 1.0F && cinematicPost.Gamma == 1.271F &&
              cinematicPost.Saturation == -0.12F && cinematicPost.Lift == Fast::Deko3d::kPicaBloomGradeLift &&
              cinematicPost.Lightroom == 1.0F,
          "post look: neutral params take the shader's identity fast paths, cinematic keeps the full grade");
}

// Wave 21: Tegra X1 early-out of scanout_post_fsh.glsl's depth crease AO.
void TestScanoutPostAoEarlyOut() {
  // AO early-out (scanout_post_fsh.glsl CreaseAo): skipping the 8 taps where the
  // far weight is 0 gives exactly the full computation's result.
  {
    const float pivot = 1.0F;
    const float far = Fast::Deko3d::kPicaAoFarFade;
    const float gain = Fast::Deko3d::kPicaAoGain * Fast::Deko3d::kPicaAoGainScale;
    const float maxRel = Fast::Deko3d::kPicaAoMaxRelative;
    int skipped = 0;
    int checked = 0;
    for (int i = 0; i <= 200; ++i) {
      const float d0 = 0.95F + 0.05F * static_cast<float>(i) / 200.0F;
      for (int k = 0; k < 4; ++k) {
        std::array<float, 8> taps{};
        for (size_t t = 0; t < taps.size(); ++t) {
          const float wobble = 0.0004F * static_cast<float>(((t * 7U + static_cast<size_t>(k) * 3U) % 5U)) - 0.0008F;
          taps[t] = std::min(1.0F, d0 + wobble);
        }
        float sum = 0.0F;
        for (size_t p = 0; p < 4U; ++p) {
          sum += Fast::Deko3d::PicaAoPairOcclusion(d0, taps[2U * p], taps[2U * p + 1U], pivot, 1.0F, gain, maxRel);
        }
        const float full = std::clamp(sum * (1.0F / 3.0F), 0.0F, 1.0F) * Fast::Deko3d::PicaAoFarWeight(d0, pivot, far);
        const float fast = Fast::Deko3d::PicaAoCreaseOcclusion(d0, taps, pivot, 1.0F, gain, maxRel, far);
        Require(fast == full, "AO early-out: identical to the full crease AO");
        skipped += Fast::Deko3d::PicaAoFarWeight(d0, pivot, far) <= 0.0F ? 1 : 0;
        ++checked;
      }
    }
    Require(skipped > 0 && skipped < checked, "AO early-out: the sweep covers skipped (far) and computed pixels");
  }
}

static void TestBloomBytesAndPostSettle() {
  // Bloom bytes join LiveTargetBytes only once both images exist: a failure
  // of the second image releases nothing and leaves other targets' bytes.
  uint64_t live = 1000U;
  uint64_t peak = 1000U;
  uint64_t owned = 0U;
  uint64_t pending = 300U; // image 0 placed; image 1 fails before the commit
  Fast::Deko3d::ReleasePicaGroupBytes(live, owned);
  Require(live == 1000U && owned == 0U && pending == 300U,
          "bloom bytes: a partial failure's release keeps the other targets' live bytes");
  pending += 300U;
  Fast::Deko3d::CommitPicaGroupBytes(live, peak, owned, pending);
  Require(live == 1600U && peak == 1600U && owned == 600U, "bloom bytes: both images commit 600 bytes at once");
  Fast::Deko3d::ReleasePicaGroupBytes(live, owned);
  Require(live == 1000U && peak == 1600U && owned == 0U, "bloom bytes: a release takes back exactly the commit");
  Fast::Deko3d::ReleasePicaGroupBytes(live, owned);
  Require(live == 1000U, "bloom bytes: a second release is a no-op");
  uint64_t small = 100U;
  uint64_t big = 600U;
  Fast::Deko3d::ReleasePicaGroupBytes(small, big);
  Require(small == 0U && big == 0U, "bloom bytes: a release never wraps the live total");

  // A failed post pass settles the target (FxaaAppliedSinceClear = true): no
  // retry on later HUD draws of the same clear.
  Require(Fast::Deko3d::PicaPostPassDue(true, false, true), "post pass: due after 3D draws");
  Require(!Fast::Deko3d::PicaPostPassDue(true, true, true), "post pass: settled (ran or failed) is not retried");
  Require(!Fast::Deko3d::PicaPostPassDue(false, false, true) && !Fast::Deko3d::PicaPostPassDue(true, false, false),
          "post pass: not due without 3D draws or with the pass off");
}

// Tegra X1 two-pair AO, one-sided step rejection (config/post_tune
// aopairs=2|4 aoasym=X), DRS primary-transfer eligibility restoration, and
// alloc-sized bloom sub-rect reuse across dynamic-resolution steps.
void TestScanoutPostAoTwoPairAndAsym() {
  using Fast::Deko3d::PicaAoPairOcclusion;
  const float pivot = 1.0F;
  const float gain = Fast::Deko3d::kPicaAoGain * Fast::Deko3d::kPicaAoGainScale;
  const float maxRel = Fast::Deko3d::kPicaAoMaxRelative;
  {
    const auto tuning = Fast::Deko3d::ParsePicaPostTuning("");
    Require(tuning.AoPairs == 2U && tuning.AoAsym == 0.03F,
            "AO X1: defaults to two diagonal pairs (-44% depth fetches) and aoasym=0.03 halo rejection");
    const Fast::Deko3d::PicaScanoutUvParams uv{};
    auto post = BuildPicaScanoutPostParams(uv, true, true, true);
    Fast::Deko3d::EnablePicaScanoutPostAo(post, tuning, 0.01F, 0.01F);
    Require(post.AoStrength > 0.0F && post.AoPairMode == 1.0F && post.AoAsymLimit == 0.03F,
            "AO X1: default AO uploads pica_post6 = (1, 0.03) for fast two-pair diagonal AO");
    const auto fourPair = Fast::Deko3d::ParsePicaPostTuning("aopairs=4 aoasym=0");
    auto post4 = BuildPicaScanoutPostParams(uv, true, true, true);
    Fast::Deko3d::EnablePicaScanoutPostAo(post4, fourPair, 0.01F, 0.01F);
    Require(fourPair.AoPairs == 4U && fourPair.AoAsym == 0.0F && post4.AoPairMode == 0.0F &&
                post4.AoAsymLimit == 0.0F,
            "AO X1: explicit aopairs=4 aoasym=0 restores four-pair path for A/B comparison");
    const auto bad = Fast::Deko3d::ParsePicaPostTuning("aopairs=3 aoasym=2");
    Require(bad.AoPairs == Fast::Deko3d::kPicaAoDefaultPairs && bad.AoAsym == Fast::Deko3d::kPicaAoDefaultAsym,
            "AO X1: out-of-range aopairs / aoasym keep defaults");
  }
  // asymLimit 0 is the old pair function bit for bit.
  {
    int checked = 0;
    for (int i = 0; i <= 64; ++i) {
      const float d0 = 0.9F + 0.0015F * static_cast<float>(i);
      for (int k = -8; k <= 8; ++k) {
        const float da = std::min(1.0F, d0 + 0.0003F * static_cast<float>(k));
        const float db = std::min(1.0F, d0 - 0.0002F * static_cast<float>(k) - 0.0004F);
        Require(PicaAoPairOcclusion(d0, da, db, pivot, 1.0F, gain, maxRel) ==
                    PicaAoPairOcclusion(d0, da, db, pivot, 1.0F, gain, maxRel, 0.0F),
                "AO X1: aoasym off leaves the pair occlusion unchanged");
        ++checked;
      }
    }
    Require(checked > 1000, "AO X1: identity sweep ran");
  }
  // Silhouette halo: a wall pixel (z = 10.5) next to a block 5% nearer (z = 10).
  {
    const auto zwOf = [](float z) { return 1.0F - 1.0F / z; };
    const float wall = zwOf(10.5F);
    const float block = zwOf(10.0F);
    const float halo = PicaAoPairOcclusion(wall, block, wall, pivot, 1.0F, gain, maxRel);
    const float haloCut = PicaAoPairOcclusion(wall, block, wall, pivot, 1.0F, gain, maxRel, 0.03F);
    Require(halo > 0.5F && haloCut == 0.0F, "AO X1: aoasym drops the one-sided step that makes the block halo");
    const float dc = zwOf(10.1F);
    const float dt = zwOf(10.0F);
    Require(PicaAoPairOcclusion(dc, dt, dt, pivot, 1.0F, gain, maxRel, 0.03F) ==
                    PicaAoPairOcclusion(dc, dt, dt, pivot, 1.0F, gain, maxRel) &&
                PicaAoPairOcclusion(dc, dt, dc, pivot, 1.0F, gain, maxRel, 0.03F) ==
                    PicaAoPairOcclusion(dc, dt, dc, pivot, 1.0F, gain, maxRel),
            "AO X1: aoasym keeps small creases (wall-floor corners)");
    Require(PicaAoPairOcclusion(0.9F, 0.896F, 0.904F, pivot, 1.0F, gain, maxRel, 0.03F) == 0.0F,
            "AO X1: aoasym gives planes no occlusion");
  }
  // Two diagonal pairs vs four pairs on linear axis and 45-degree creases.
  {
    const float d0 = 0.9F;
    const float e0 = pivot - d0;
    const float k = 0.01F * e0;
    const float s = 0.70710678F;
    const std::array<float, 8> axis4 = {d0, d0, d0 - k, d0 - k, d0 - k * s, d0 - k * s, d0 - k * s, d0 - k * s};
    const std::array<float, 4> axis2 = {d0 - k, d0 - k, d0 - k, d0 - k};
    const float a4 = Fast::Deko3d::PicaAoCreaseOcclusion(d0, axis4, pivot, 1.0F, gain, maxRel, 0.0F);
    const float a2 = Fast::Deko3d::PicaAoDiagonalCreaseOcclusion(d0, axis2, pivot, 1.0F, gain, maxRel, 0.0F);
    Require(a4 > 0.2F && std::fabs(a2 - a4) < 1.0e-3F,
            "AO X1: two diagonal pairs match four pairs on an axis-aligned crease");
    const std::array<float, 8> diag4 = {d0 - k * s, d0 - k * s, d0 - k * s, d0 - k * s, d0, d0, d0 - k, d0 - k};
    const float q = k * 1.41421356F;
    const std::array<float, 4> diag2 = {d0, d0, d0 - q, d0 - q};
    const float g4 = Fast::Deko3d::PicaAoCreaseOcclusion(d0, diag4, pivot, 1.0F, gain, maxRel, 0.0F);
    const float g2 = Fast::Deko3d::PicaAoDiagonalCreaseOcclusion(d0, diag2, pivot, 1.0F, gain, maxRel, 0.0F);
    Require(g2 > 0.65F * g4 && g2 <= g4, "AO X1: a 45 degree crease keeps about 0.71 of the four-pair AO");
    const std::array<float, 4> sky = {1.0F, 1.0F, 1.0F, 1.0F};
    Require(Fast::Deko3d::PicaAoDiagonalCreaseOcclusion(0.9995F, sky, pivot, 1.0F, gain, maxRel,
                                                        Fast::Deko3d::kPicaAoFarFade) == 0.0F,
            "AO X1: two-pair AO keeps the far-fade early-out");
  }
  // Shared-target DRS eligibility restoration after primary top-screen transfer.
  {
    Require(Fast::Deko3d::ResolvePicaTargetDynamicEligibleAfterPrimary(512U, 400U, 512U, 400U) &&
                Fast::Deko3d::ResolvePicaTargetDynamicEligibleAfterPrimary(240U, 400U, 240U, 400U) &&
                !Fast::Deko3d::ResolvePicaTargetDynamicEligibleAfterPrimary(240U, 320U, 240U, 400U) &&
                !Fast::Deko3d::ResolvePicaTargetDynamicEligibleAfterPrimary(512U, 320U, 512U, 400U),
            "DRS primary promotion restores DynamicEligible for top targets (shared 512x400, 240x400) only");
  }
  // Alloc-sized DRS bloom plan: AllocWidth/AllocHeight stay invariant across DRS steps.
  {
    const auto full = Fast::Deko3d::PlanPicaBloom(1536U, 1280U, 1536U, 1280U);
    const auto drs2 = Fast::Deko3d::PlanPicaBloom(1024U, 854U, 1536U, 1280U);
    Require(full.AllocWidth == drs2.AllocWidth && full.AllocHeight == drs2.AllocHeight &&
                drs2.Width < drs2.AllocWidth && drs2.Height < drs2.AllocHeight &&
                drs2.SigmaU < full.SigmaU && drs2.SigmaV < full.SigmaV,
            "DRS bloom: alloc size stays invariant while active sub-rect and sigma scale with DRS content");
    const Fast::Deko3d::PicaScanoutUvParams uv =
        Fast::Deko3d::PlanPicaScanoutUv(true, 1024U, 854U, 1536U, 1280U);
    const auto blurU = Fast::Deko3d::BuildPicaBloomPassParams(uv, true, drs2, 1);
    Require(std::fabs(blurU.Uv.ScaleU - static_cast<float>(drs2.Width) / static_cast<float>(drs2.AllocWidth)) < 1e-5F &&
                blurU.Uv.MaxU < blurU.Uv.ScaleU && blurU.Uv.MinU > 0.0F &&
                std::fabs(blurU.StepU - 1.0F / static_cast<float>(drs2.AllocWidth)) < 1e-6F,
            "DRS bloom blur: UV scale, clamp, and step use alloc size and active sub-rect");
    auto post = BuildPicaScanoutPostParams(uv, false, true, true);
    Fast::Deko3d::SetPicaScanoutPostBloomSubrect(post, drs2);
    const float expectedMinU = 0.5F / static_cast<float>(drs2.AllocWidth);
    const float expectedMaxU = (static_cast<float>(drs2.Width) - 0.5F) / static_cast<float>(drs2.AllocWidth);
    Require(std::fabs((post.BloomUvScaleU - post.BloomUvMaxU) - expectedMinU) < 1e-5F &&
                std::fabs(post.BloomUvMaxU - expectedMaxU) < 1e-5F,
            "DRS bloom composite: pica_post7 encodes exact sub-rect scale and [min, max] clamp");
  }
}

void TestPendingFragmentPolicyAndZeroPopIn() {
  using namespace Fast::Deko3d;
  Require(ParsePendingFragmentPolicy("") == PendingFragmentPolicy::Uber &&
              ParsePendingFragmentPolicy("1") == PendingFragmentPolicy::Uber &&
              ParsePendingFragmentPolicy("uber") == PendingFragmentPolicy::Uber,
          "default pending fragment policy uses ready uber fallback to prevent invisible models");
  Require(ParsePendingFragmentPolicy("skip") == PendingFragmentPolicy::Skip,
          "explicit skip restores legacy skip-while-compiling mode");
  Require(ParsePendingFragmentPolicy("block") == PendingFragmentPolicy::Block,
          "explicit block enables synchronous console compilation");
  Require(ShouldSyncSpecializedFragment(true, false, false, false) &&
              ShouldSyncSpecializedFragment(false, true, false, false) &&
              ShouldSyncSpecializedFragment(false, false, true, false) &&
              ShouldSyncSpecializedFragment(false, false, false, true),
          "specialized fragment sync engages on stencil, block, transitions, and frame 1 after black cut");
  Require(!ShouldSyncSpecializedFragment(false, false, false, false),
          "mid-gameplay frames never block on specialized fragment compiles");
  Require(IsPostGapFirstSceneFrame(10U, ~uint64_t{0}) && IsPostGapFirstSceneFrame(20U, 15U),
          "boot/reset and multi-frame zero-draw cuts arm first-scene-frame sync");
  Require(!IsPostGapFirstSceneFrame(10U, 9U) && !IsPostGapFirstSceneFrame(10U, 8U) &&
              !IsPostGapFirstSceneFrame(10U, 7U) && !IsPostGapFirstSceneFrame(10U, 6U),
          "steady 60/30/20/15 Hz gameplay cadences do not false-trigger first-scene-frame sync");
  Require(PickPicaProgram(true, false, true) == PicaProgramPick::Uber,
          "pending specialized fragment falls back to ready uber instead of dropping the draw");
}

void TestDeko3dConfigDirIndex() {
  namespace fs = std::filesystem;
  const std::string prevRoot(Fast::Deko3d::SwitchRootDir());
  const fs::path root = fs::temp_directory_path() / "sm3dl_deko3d_config_index_test";
  std::error_code ec;
  fs::remove_all(root, ec);
  fs::create_directories(root / "config", ec);
  {
    std::ofstream out(root / "config" / "fxaa");
    out << "1\n";
  }
  Fast::Deko3d::SetSwitchRootDir(root.string());
  Require(Fast::Deko3d::ConfigFilePresent("fxaa"), "existing config/fxaa detected");
  Require(Fast::Deko3d::ConfigFilePresent("config/fxaa"), "config/ prefix stripped cleanly");
  Require(!Fast::Deko3d::ConfigFilePresent("deko3d_zcull"), "missing config/deko3d_zcull avoided without SD open");
  // Live file creation tracked via NoteConfigFileChange without rescanning.
  Fast::Deko3d::NoteConfigFileChange((root / "config" / "deko3d_zcull").string(), true);
  Require(Fast::Deko3d::ConfigFilePresent("deko3d_zcull"), "NoteConfigFileChange adds new config entry");
  Fast::Deko3d::NoteConfigFileChange("fxaa", false);
  Require(!Fast::Deko3d::ConfigFilePresent("fxaa"), "NoteConfigFileChange removes deleted config entry");
  // Explicit invalidation rescans disk state cleanly.
  Fast::Deko3d::InvalidateConfigDirIndex();
  Require(Fast::Deko3d::ConfigFilePresent("fxaa"), "InvalidateConfigDirIndex restores actual disk entry");
  Require(!Fast::Deko3d::ConfigFilePresent("deko3d_zcull"), "InvalidateConfigDirIndex clears transient entry");
  fs::remove_all(root, ec);
  Fast::Deko3d::SetSwitchRootDir(prevRoot);
}

void TestDrsMipLodBiasAndFxaaPolicy() {
  using namespace Fast::Deko3d;
  Require(ComputePicaDrsLodBiasQuarters(4.5F, 4.5F) == 0 &&
              ComputePicaDrsLodBiasQuarters(4.4F, 4.5F) == 0 &&
              ComputePicaDrsLodBiasQuarters(3.75F, 4.5F) == 0 &&
              ComputePicaDrsLodBiasQuarters(3.25F, 4.5F) == 0 &&
              ComputePicaDrsLodBiasQuarters(2.75F, 4.5F) == 0 &&
              ComputePicaDrsLodBiasQuarters(2.50F, 4.5F) == 0 &&
              ComputePicaDrsLodBiasQuarters(0.0F, 4.5F) == 0 &&
              ComputePicaDrsLodBiasQuarters(2.50F, 0.0F) == 0,
          "negative DRS mip LOD bias is disabled globally (returns 0 across all scales)");

  Fast::Renderer3ds::PicaTextureView view{};
  view.Width = 128U;
  view.Height = 128U;
  view.MinLinear = true;
  view.MagLinear = true;
  view.MipLinear = true;
  const auto nativeRepl = MakePicaReplacementSamplerKey(view, 512U, 512U, 6U, 0);
  const auto drsRepl = MakePicaReplacementSamplerKey(view, 512U, 512U, 6U, -3);
  const auto singleLevelRepl = MakePicaReplacementSamplerKey(view, 512U, 512U, 1U, -3);
  Require(nativeRepl.DrsLodBiasQuarters == 0 && drsRepl.DrsLodBiasQuarters == -3 &&
              singleLevelRepl.DrsLodBiasQuarters == 0,
          "DRS LOD bias applies only to multi-level HD replacements");
  PicaSamplerKeyHash samplerHash;
  Require(!(nativeRepl == drsRepl) && samplerHash(nativeRepl) != samplerHash(drsRepl),
          "DRS LOD bias differentiates sampler keys and hashes");
  Require(PicaSamplerMaxAnisotropy(nativeRepl, 8.0F) == 8.0F &&
              PicaSamplerMaxAnisotropy(drsRepl, 8.0F) == 4.0F &&
              PicaSamplerMaxAnisotropy(drsRepl, 16.0F) == 4.0F &&
              PicaSamplerMaxAnisotropy(drsRepl, 2.0F) == 2.0F &&
              PicaSamplerMaxAnisotropy(drsRepl, 1.0F) == 1.0F,
          "DRS dip caps anisotropy at 4x while preserving native 8x/16x and lower user settings");
  Require(PackPicaTextureKeyMode(0U, 0) == 0x0U && PackPicaTextureKeyMode(1U, 0) == 0x1U &&
              PackPicaTextureKeyMode(2U, 0) == 0x2U && PackPicaTextureKeyMode(0U, -3) == 0xCU &&
              PackPicaTextureKeyMode(2U, -2) == 0xAU,
          "PackPicaTextureKeyMode packs upscale mode and DRS bias cleanly into one byte");

  Require(!PicaPostFxaaActiveAtScale(false, true, 0.63F, 4.5F, 4.5F) &&
              PicaPostFxaaActiveAtScale(true, true, 0.63F, 4.5F, 4.5F) &&
              PicaPostFxaaActiveAtScale(true, true, 0.63F, 3.75F, 4.5F) &&
              !PicaPostFxaaActiveAtScale(true, true, 0.63F, 3.50F, 4.5F) &&
              !PicaPostFxaaActiveAtScale(true, true, 0.63F, 2.50F, 4.5F) &&
              PicaPostFxaaActiveAtScale(true, true, 0.63F, 2.50F, 3.0F) &&
              PicaPostFxaaActiveAtScale(true, false, 0.63F, 2.50F, 4.5F) &&
              PicaPostFxaaActiveAtScale(true, true, 0.0F, 2.50F, 4.5F),
          "sub-native DRS bypasses FXAA only when post grade + CAS sharpening are active below 78% scale");

  using namespace Sm3dl::Renderer;
  Require(ParseAzaharTextureMaxDimension("") == 0U &&
              ParseAzaharTextureMaxDimension("auto\n") == 0U &&
              ParseAzaharTextureMaxDimension("1024") == 1024U &&
              ParseAzaharTextureMaxDimension("2048\r\n") == 2048U &&
              ParseAzaharTextureMaxDimension("128") == 256U &&
              ParseAzaharTextureMaxDimension("8192") == 4096U &&
              ParseAzaharTextureMaxDimension("bogus") == 0U,
          "ParseAzaharTextureMaxDimension parses and clamps config/hd_texture_max_dim");
  const auto uiLim = ResolveSwitchTexturePackLimits(true, 128U, 128U, 512U);
  const auto panoLim = ResolveSwitchTexturePackLimits(false, 512U, 256U, 0U);
  const auto unknownLim = ResolveSwitchTexturePackLimits(false, 0U, 0U, 0U);
  const auto worldLim = ResolveSwitchTexturePackLimits(false, 256U, 256U, 0U);
  const auto world4kLim = ResolveSwitchTexturePackLimits(false, 256U, 256U, 2048U);
  const auto world512Lim = ResolveSwitchTexturePackLimits(false, 128U, 128U, 512U);
  Require(uiLim.MaxDimension == 2048U && uiLim.MaxBytes == (8ULL << 20) &&
              uiLim.UiKeepMaxBytes == (16ULL << 20) && uiLim.UiKeepScale == 4U &&
              panoLim.MaxDimension == 2048U && panoLim.MaxBytes == (8ULL << 20) &&
              unknownLim.MaxDimension == 2048U && unknownLim.MaxBytes == (8ULL << 20) &&
              worldLim.MaxDimension == 1024U && worldLim.MaxBytes == (4ULL << 20) &&
              world4kLim.MaxDimension == 2048U && world4kLim.MaxBytes == (16ULL << 20) &&
              world512Lim.MaxDimension == 512U && world512Lim.MaxBytes == (1ULL << 20),
          "ResolveSwitchTexturePackLimits preserves 1080p UI/panoramas, 16 MiB for explicit 2048px world override, and 1024px default");
}

void TestHalfResAoAndNonLcdTransferSkip() {
  using namespace Fast::Deko3d;
  // 1. PlanPicaHalfResAo sizing and DRS alloc invariance.
  {
    const auto p1080 = PlanPicaHalfResAo(1080U, 1920U, 1080U, 1920U);
    Require(p1080.Width == 540U && p1080.Height == 960U && p1080.AllocWidth == 540U && p1080.AllocHeight == 960U,
            "half-res AO 1080p dimensions match exact half");
    const auto p720 = PlanPicaHalfResAo(720U, 1280U, 720U, 1280U);
    Require(p720.Width == 360U && p720.Height == 640U && p720.AllocWidth == 360U && p720.AllocHeight == 640U,
            "half-res AO 720p dimensions match exact half");
    const auto pDrsOdd = PlanPicaHalfResAo(781U, 1387U, 1080U, 1920U);
    Require(pDrsOdd.Width == 391U && pDrsOdd.Height == 694U &&
                pDrsOdd.AllocWidth == p1080.AllocWidth && pDrsOdd.AllocHeight == p1080.AllocHeight,
            "half-res AO keeps AllocWidth/AllocHeight invariant across DRS steps and rounds odd content up");
    const auto pSsaa = PlanPicaHalfResAo(1080U, 1920U, 1152U, 1920U);
    Require(pSsaa.Width == 540U && pSsaa.Height == 960U && pSsaa.AllocWidth == 576U && pSsaa.AllocHeight == 960U,
            "half-res AO supports padded SSAA half-X targets");
    const auto pInvalid = PlanPicaHalfResAo(0U, 1920U, 1080U, 1920U);
    Require(pInvalid.Width == 0U && pInvalid.AllocWidth == 0U, "zero content produces empty AO plan");
  }
  // 2. BuildPicaAoPassParams exact full-res depth texel centers + std140 UBO layout.
  {
    static_assert(sizeof(PicaAoPassParams) == 112U);
    const auto tuning = ParsePicaPostTuning("");
    const auto plan = PlanPicaHalfResAo(781U, 1387U, 1080U, 1920U);
    const auto pp = BuildPicaAoPassParams(true, plan, 1080U, 1920U, tuning, 0.005F, 0.003F);
    // Half-res texel center ax=0 -> u_ao = 0.5/plan.Width -> depth u = 0.5 / 1080.0
    const float uAo0 = 0.5F / static_cast<float>(plan.Width);
    const float depthU0 = uAo0 * pp.Uv.ScaleU + pp.Uv.OffsetU;
    Require(std::fabs(depthU0 - (0.5F / 1080.0F)) < 1e-6F,
            "half-res AO texel 0 maps to exact full-res depth texel 0 center");
    // Half-res texel center ax=390 -> depth texel 2*390 = 780 (last valid odd texel)
    const float uAoLast = 390.5F / static_cast<float>(plan.Width);
    const float depthULast = uAoLast * pp.Uv.ScaleU + pp.Uv.OffsetU;
    Require(std::fabs(depthULast - (780.5F / 1080.0F)) < 1e-5F && depthULast <= pp.Uv.MaxU + 1e-6F,
            "half-res AO last odd texel maps inside active full-res content");
    Require(pp.AoPairMode == 1.0F && std::fabs(pp.AoAsymLimit - 0.03F) < 1e-6F &&
                pp.AoFarInvSpan > 0.0F,
            "half-res AO pass forwards pair mode, asym limit, and far-fade span");
  }
  // 3. SetPicaScanoutPostHalfResAo preserves PicaScanoutPostParams size/offsets and packs bilateral params.
  {
    const auto tuning = ParsePicaPostTuning("");
    const auto uv = PlanPicaScanoutUv(true, 1080U, 1920U, 1080U, 1920U);
    const auto plan = PlanPicaHalfResAo(1080U, 1920U, 1080U, 1920U);
    auto post = BuildPicaScanoutPostParams(uv, true, true, true);
    EnablePicaScanoutPostAo(post, tuning, 0.01F, 0.01F);
    SetPicaScanoutPostHalfResAo(post, plan, tuning);
    Require(post.AoStrength > 0.0F &&
                std::fabs(post.AoGain - PicaAoBilateralInvTolerance(tuning)) < 1e-5F &&
                std::fabs(post.AoStepU - 540.0F) < 1e-5F &&
                std::fabs(post.AoStepV - 960.0F) < 1e-5F &&
                std::fabs(post.AoInvHalfGap - (1.0F / 540.0F)) < 1e-6F &&
                std::fabs(post.AoInvHalfAsym - (1.0F / 960.0F)) < 1e-6F,
            "SetPicaScanoutPostHalfResAo packs bilateral tolerance, half-content scale, and rcp AO alloc");
  }
  // 4. PicaAoBilateralUpsample CPU reference: flat interpolation, silhouette halo rejection, far fade, FP16 near-far.
  {
    const auto tuning = ParsePicaPostTuning("");
    const float invTol = PicaAoBilateralInvTolerance(tuning);
    const float farFade = tuning.AoFar;
    // Flat surface: matches smooth bilinear interpolation.
    const float eFlat = 0.9F - 1.0F;
    const std::array<float, 4> occFlat = {0.2F, 0.4F, 0.6F, 0.8F};
    const std::array<float, 4> eArrFlat = {eFlat, eFlat, eFlat, eFlat};
    const float upFlat = PicaAoBilateralUpsample(0.9F, 1.0F, 1.0F, farFade, invTol, 0.5F, 0.5F, occFlat, eArrFlat);
    Require(std::fabs(upFlat - 0.5F) < 1e-5F, "bilateral AO upsample matches bilinear on flat depth");
    // Silhouette depth cliff: wall at z=10.5 next to foreground block at z=10.0 (5% depth cliff).
    const auto zw = [](float z) { return 1.0F - 1.0F / z; };
    const float dWall = zw(10.5F);
    const float dBlock = zw(10.0F);
    const float eWall = dWall - 1.0F;
    const float eBlock = dBlock - 1.0F;
    // Two taps on wall (occ=0), two taps on foreground block (occ=0.8): wall must get 0.0 halo.
    const float upWall = PicaAoBilateralUpsample(
        dWall, 1.0F, 1.0F, farFade, invTol, 0.5F, 0.5F, {0.0F, 0.8F, 0.0F, 0.8F}, {eWall, eBlock, eWall, eBlock});
    Require(upWall < 0.01F, "bilateral AO rejects 5% silhouette depth cliff without halo bleed");
    // Thin foreground sliver over distant wall (all 4 taps far away >= 2x tolerance): returns 0.0.
    const float dNear = zw(2.0F);
    const float upSliver = PicaAoBilateralUpsample(
        dNear, 1.0F, 1.0F, farFade, invTol, 0.5F, 0.5F, {0.9F, 0.9F, 0.9F, 0.9F}, {eWall, eWall, eWall, eWall});
    Require(upSliver == 0.0F, "bilateral AO returns 0 on thin foreground over distant wall instead of bleeding");
    // Steep continuous slope (< 2x tolerance): nearest-depth fallback preserves AO.
    const float eSlope = eWall * 1.045F;
    const float upSlope = PicaAoBilateralUpsample(
        dWall, 1.0F, 1.0F, farFade, invTol, 0.5F, 0.5F, {0.6F, 0.6F, 0.6F, 0.6F}, {eSlope, eSlope, eSlope, eSlope});
    Require(upSlope > 0.55F, "bilateral AO preserves crease on steep slope within 2x tolerance");
    // Far-plane sky early-out.
    Require(PicaAoBilateralUpsample(0.9999F, 1.0F, 1.0F, farFade, invTol, 0.5F, 0.5F,
                                    {0.8F, 0.8F, 0.8F, 0.8F}, {-0.0001F, -0.0001F, -0.0001F, -0.0001F}) == 0.0F,
            "bilateral AO early-outs cleanly on sky / far plane");
    // Near-far precision (d=0.995, signedE=-0.005, just inside far-fade):
    // raw FP16 d has ~1e-3 ULP (would collapse a 6% step), while signedE has ~7e-6 ULP.
    const float dFar = 0.995F;
    const float eFarA = dFar - 1.0F;        // -0.005
    const float eFarB = eFarA * 1.06F;      // 6% closer
    const float upFar = PicaAoBilateralUpsample(
        dFar, 1.0F, 1.0F, farFade, invTol, 0.5F, 0.5F, {0.1F, 0.9F, 0.1F, 0.9F}, {eFarA, eFarB, eFarA, eFarB});
    Require(std::fabs(upFar - 0.1F) < 0.01F, "bilateral AO signedE keeps crisp edge separation at d=0.995");
  }
  // 5. IsPresentablePicaLcdDisplayTransfer skips dead non-LCD VRAM blits (256x200 / 32x64 / tiled).
  {
    const uint32_t scale0 = 0U;
    const uint32_t scale1 = 1U << 24U;
    const uint32_t scale2 = 2U << 24U;
    const uint32_t tiled = 0x20U;
    Require(IsPresentablePicaLcdDisplayTransfer(scale0, 240U, 400U) &&
                IsPresentablePicaLcdDisplayTransfer(scale1, 240U, 400U) &&
                IsPresentablePicaLcdDisplayTransfer(scale2, 240U, 400U) &&
                IsPresentablePicaLcdDisplayTransfer(scale0, 256U, 416U),
            "top LCD display transfers are presentable");
    Require(IsPresentablePicaLcdDisplayTransfer(scale0, 240U, 320U) &&
                IsPresentablePicaLcdDisplayTransfer(scale1, 256U, 320U) &&
                IsPresentablePicaLcdDisplayTransfer(scale0, 240U, 240U),
            "bottom LCD display transfers (scaling <= 1) are presentable");
    Require(!IsPresentablePicaLcdDisplayTransfer(scale2, 256U, 200U) &&
                !IsPresentablePicaLcdDisplayTransfer(scale2, 240U, 200U) &&
                !IsPresentablePicaLcdDisplayTransfer(scale0, 32U, 64U) &&
                !IsPresentablePicaLcdDisplayTransfer(scale1, 32U, 64U) &&
                !IsPresentablePicaLcdDisplayTransfer(tiled | scale0, 240U, 400U) &&
                !IsPresentablePicaLcdDisplayTransfer(tiled | scale0, 240U, 320U),
            "non-LCD 2x2 VRAM downscales (256x200), small buffers (32x64), and tiled outputs are skipped");
  }
}

void TestShaderStateMapCache() {
  using namespace Fast::Deko3d;
  // 1. Canonical stage-flag extraction (no-discard / no-FragDepth / no-imageStore).
  Require(ComputeCanonicalShaderStageFlags(ShaderStage::Vertex, "void main() { discard; }") == 0U,
          "vertex stage flags are always 0");
  Require(ComputeCanonicalShaderStageFlags(ShaderStage::Fragment, "void main() { outColor = vec4(1.0); }") ==
              kShaderStageFlagPlainNoSideEffect,
          "plain fragment has all no-side-effect flags set");
  Require((ComputeCanonicalShaderStageFlags(ShaderStage::Fragment, "void main() { if (a) discard; }") &
           kShaderStageFlagNoDiscard) == 0U,
          "discard clears kShaderStageFlagNoDiscard");
  Require((ComputeCanonicalShaderStageFlags(ShaderStage::Fragment, "void main() { gl_FragDepth = 0.5; }") &
           kShaderStageFlagNoFragDepth) == 0U,
          "gl_FragDepth clears kShaderStageFlagNoFragDepth");
  Require((ComputeCanonicalShaderStageFlags(ShaderStage::Fragment, "void main() { imageStore(img, p, v); }") &
           kShaderStageFlagNoImageStore) == 0U,
          "imageStore clears kShaderStageFlagNoImageStore");

  // 2. Insert, dedup, update, and strict v7 vs v8 dialect isolation for identical stateKey.
  ShaderStateMapCache cache;
  constexpr uint64_t kSharedStateKey = 0xABCDEF0123456789ULL;
  constexpr uint16_t kV7Flags = kShaderDialectFastMath;
  constexpr uint16_t kV8Flags = kShaderDialectFastMath | kShaderDialectFastMathV8;
  constexpr uint16_t kExactFlags = 0U;

  Require(cache.Insert(ShaderStage::Fragment, kSharedStateKey, kV7Flags, 0x7000000000000007ULL, 256U,
                       kShaderStageFlagPlainNoSideEffect),
          "insert v7 fragment mapping");
  Require(!cache.Insert(ShaderStage::Fragment, kSharedStateKey, kV7Flags, 0x7000000000000007ULL, 256U,
                        kShaderStageFlagPlainNoSideEffect),
          "duplicate identical mapping returns false");
  Require(cache.Insert(ShaderStage::Fragment, kSharedStateKey, kV8Flags, 0x8000000000000008ULL, 224U,
                       kShaderStageFlagNoDiscard | kShaderStageFlagNoImageStore),
          "insert v8 fragment mapping for same stateKey");
  Require(cache.Insert(ShaderStage::Vertex, kSharedStateKey, kShaderDialectCanonicalizeNormquat,
                       0x1000000000000001ULL, 512U, 0U),
          "insert vertex mapping");
  Require(cache.Count() == 3U, "state map holds all 3 distinct (stage, stateKey, dialect) entries");

  uint64_t dksh = 0U;
  uint32_t used = 0U;
  uint8_t flags = 0U;
  Require(cache.Find(ShaderStage::Fragment, kSharedStateKey, kV7Flags, dksh, used, flags) &&
              dksh == 0x7000000000000007ULL && used == 256U && flags == kShaderStageFlagPlainNoSideEffect,
          "v7 lookup returns exact v7 DKSH");
  Require(cache.Find(ShaderStage::Fragment, kSharedStateKey, kV8Flags, dksh, used, flags) &&
              dksh == 0x8000000000000008ULL && used == 224U &&
              flags == (kShaderStageFlagNoDiscard | kShaderStageFlagNoImageStore),
          "v8 lookup returns exact v8 DKSH without colliding with v7");
  Require(!cache.Find(ShaderStage::Fragment, kSharedStateKey, kExactFlags, dksh, used, flags),
          "exact dialect misses fast-math entries");
  Require(cache.Find(ShaderStage::Vertex, kSharedStateKey, kShaderDialectCanonicalizeNormquat, dksh, used, flags) &&
              dksh == 0x1000000000000001ULL && used == 512U && flags == 0U,
          "vertex lookup returns exact vertex DKSH");

  // 3. Serialize / Deserialize round-trip + invalidation guards (UAM, fastMath, v7 vs v8, packCount, checksum).
  const auto bytes = cache.Serialize("uam-identity-v1", true, true, 420U);
  ShaderStateMapCache loaded;
  Require(loaded.Deserialize(bytes, "uam-identity-v1", true, true, 420U) && loaded.Count() == 3U,
          "round-trip deserialize succeeds on exact match");
  Require(loaded.Find(ShaderStage::Fragment, kSharedStateKey, kV8Flags, dksh, used, flags) &&
              dksh == 0x8000000000000008ULL && used == 224U,
          "deserialized entry matches v8 DKSH");

  ShaderStateMapCache mismatch;
  Require(!mismatch.Deserialize(bytes, "uam-identity-v1", true, false, 420U),
          "header mismatch rejects v8 state map when running v7");
  Require(!mismatch.Deserialize(bytes, "uam-identity-v1", false, false, 420U),
          "header mismatch rejects fast-math state map when running exact");
  Require(!mismatch.Deserialize(bytes, "uam-identity-v2", true, true, 420U),
          "header mismatch rejects stale UAM compiler identity");
  Require(!mismatch.Deserialize(bytes, "uam-identity-v1", true, true, 421U),
          "header mismatch rejects changed pack entry count");

  auto corrupted = bytes;
  corrupted.back() ^= 0x5AU;
  Require(!mismatch.Deserialize(corrupted, "uam-identity-v1", true, true, 420U),
          "payload FNV checksum rejects corrupted shader_state_map cache");
}

void TestDeko3dHwCompressionSyncAndSlabPolicy() {
  using Fast::Deko3d::Deko3dFbCompressionMode;
  using Fast::Deko3d::Deko3dImageSurfaceRole;
  using Fast::Deko3d::ParseDeko3dFbCompressionMode;
  using Fast::Deko3d::PlanPicaColorClearRect;
  using Fast::Deko3d::PlanPicaDepthClearRect;
  using Fast::Deko3d::ResolveDeko3dFbCompression;
  using Fast::Deko3d::ResolveDeko3dSurfaceHwCompression;
  using Fast::Deko3d::ShouldClearFxaaAltOnDrsChange;
  using Fast::Deko3d::ShouldEmit2dBlitPreBarrier;
  using Fast::Deko3d::ShouldEmitPreSubmitCompressedBarrier;
  using Fast::Deko3d::ShouldEmitPreSubmitRenderBarrier;
  using Fast::Deko3d::ShouldSkipBlackoutPostEffects;
  using Fast::Deko3d::ShouldUseFullRopToTexBarrier;

  // 1. Default DockedOnly; "0" maps to Off; "1"/empty -> DockedOnly; "force"/"all"/"2" -> ForceAll.
  Require(ParseDeko3dFbCompressionMode(false, "") == Deko3dFbCompressionMode::DockedOnly &&
              ParseDeko3dFbCompressionMode(true, "") == Deko3dFbCompressionMode::DockedOnly &&
              ParseDeko3dFbCompressionMode(true, "0\n") == Deko3dFbCompressionMode::Off &&
              ParseDeko3dFbCompressionMode(true, " 1\r\n") == Deko3dFbCompressionMode::DockedOnly &&
              ParseDeko3dFbCompressionMode(true, "force\n") == Deko3dFbCompressionMode::ForceAll &&
              ParseDeko3dFbCompressionMode(true, "2") == Deko3dFbCompressionMode::ForceAll &&
              ResolveDeko3dFbCompression(false, "") &&
              !ResolveDeko3dFbCompression(true, "0") &&
              ResolveDeko3dFbCompression(true, "1") &&
              ResolveDeko3dFbCompression(true, "force"),
          "FB HwCompression mode defaults to DockedOnly, disables on '0', and recognizes explicit force");

  // 2. Shared-slab surfaces and non-top dedicated targets are NEVER compressed
  //    (eliminating nvAddressSpaceModify 0xDB vs 0xFE aliasing in mImageSlabs).
  for (const auto mode : {Deko3dFbCompressionMode::Off,
                          Deko3dFbCompressionMode::DockedOnly,
                          Deko3dFbCompressionMode::ForceAll}) {
    for (const bool docked : {false, true}) {
      for (const bool ab : {false, true}) {
        Require(!ResolveDeko3dSurfaceHwCompression(mode, docked, ab, Deko3dImageSurfaceRole::SharedSlabDisplay) &&
                    !ResolveDeko3dSurfaceHwCompression(mode, docked, ab, Deko3dImageSurfaceRole::SharedSlabDirectRttSnapshot) &&
                    !ResolveDeko3dSurfaceHwCompression(mode, docked, ab, Deko3dImageSurfaceRole::SharedSlabCopySurface) &&
                    !ResolveDeko3dSurfaceHwCompression(mode, docked, ab, Deko3dImageSurfaceRole::NonTopDedicatedTarget),
                "shared-slab and non-top surfaces must never enable HwCompression");
      }
    }
  }

  // 3. Dedicated top-screen targets + FxaaAlt: default OFF in both handheld and
  //    docked; '1' (DockedOnly) activates ONLY when docked (never handheld);
  //    A/B cycle toggle only flips in docked mode (never enables handheld).
  for (const auto role : {Deko3dImageSurfaceRole::TopScreenDedicatedTarget,
                          Deko3dImageSurfaceRole::TopScreenDedicatedFxaaAlt}) {
    Require(!ResolveDeko3dSurfaceHwCompression(Deko3dFbCompressionMode::Off, false, false, role) &&
                !ResolveDeko3dSurfaceHwCompression(Deko3dFbCompressionMode::Off, true, false, role) &&
                !ResolveDeko3dSurfaceHwCompression(Deko3dFbCompressionMode::Off, false, true, role) &&
                ResolveDeko3dSurfaceHwCompression(Deko3dFbCompressionMode::Off, true, true, role) &&
                !ResolveDeko3dSurfaceHwCompression(Deko3dFbCompressionMode::DockedOnly, false, false, role) &&
                !ResolveDeko3dSurfaceHwCompression(Deko3dFbCompressionMode::DockedOnly, false, true, role) &&
                ResolveDeko3dSurfaceHwCompression(Deko3dFbCompressionMode::DockedOnly, true, false, role) &&
                !ResolveDeko3dSurfaceHwCompression(Deko3dFbCompressionMode::DockedOnly, true, true, role) &&
                ResolveDeko3dSurfaceHwCompression(Deko3dFbCompressionMode::ForceAll, false, false, role) &&
                ResolveDeko3dSurfaceHwCompression(Deko3dFbCompressionMode::ForceAll, true, false, role),
            "dedicated top-screen Color/FxaaAlt HwCompression is default OFF and strictly docked-gated unless forced");
  }

  // 4. Mailbox images follow docked gating too (never handheld unless ForceAll).
  Require(!ResolveDeko3dSurfaceHwCompression(Deko3dFbCompressionMode::Off, true, false,
                                             Deko3dImageSurfaceRole::MailboxImage) &&
              !ResolveDeko3dSurfaceHwCompression(Deko3dFbCompressionMode::DockedOnly, false, false,
                                                 Deko3dImageSurfaceRole::MailboxImage) &&
              ResolveDeko3dSurfaceHwCompression(Deko3dFbCompressionMode::DockedOnly, true, false,
                                                Deko3dImageSurfaceRole::MailboxImage) &&
              ResolveDeko3dSurfaceHwCompression(Deko3dFbCompressionMode::ForceAll, false, false,
                                                Deko3dImageSurfaceRole::MailboxImage),
          "mailbox HwCompression defaults OFF and stays docked-only unless forced");

  // 5. Full-alloc clear rect when HwCompression is active, extent rect otherwise.
  const auto compClear = PlanPicaColorClearRect(true, 900U, 1500U, 1080U, 1800U);
  const auto rawClear = PlanPicaColorClearRect(false, 900U, 1500U, 1080U, 1800U);
  Require(compClear == Fast::Deko3d::PicaRect{0, 0, 1080, 1800} &&
              rawClear == Fast::Deko3d::PicaRect{0, 0, 900, 1500},
          "compressed color clears cover full target allocation; uncompressed clears cover extent");

  // 6. DRS FxaaAlt clear fires on BOTH shrink AND grow (any scale change).
  Require(ShouldClearFxaaAltOnDrsChange(3.75F, 4.50F, true) &&
              ShouldClearFxaaAltOnDrsChange(4.50F, 3.75F, true) &&
              !ShouldClearFxaaAltOnDrsChange(4.50F, 4.50F, true) &&
              !ShouldClearFxaaAltOnDrsChange(3.75F, 4.50F, false),
          "DRS FxaaAlt full-alloc clear triggers on both shrink and grow");

  // 7. Unconditional ROP -> TEX full barrier, unconditional 2D-blit pre-barrier,
  //    and unconditional pre-submit render-target WFI guard (both uncompressed and
  //    compressed targets) closing libdeko3d Queue::postSubmitFlush() MemOpB races.
  Require(ShouldUseFullRopToTexBarrier(false, false) &&
              ShouldUseFullRopToTexBarrier(false, true) &&
              ShouldUseFullRopToTexBarrier(true, false) &&
              ShouldUseFullRopToTexBarrier(true, true) &&
              ShouldEmit2dBlitPreBarrier(false, false) &&
              ShouldEmit2dBlitPreBarrier(false, true) &&
              ShouldEmit2dBlitPreBarrier(true, false) &&
              !ShouldEmitPreSubmitRenderBarrier(false) &&
              ShouldEmitPreSubmitRenderBarrier(true) &&
              !ShouldEmitPreSubmitCompressedBarrier(false) &&
              ShouldEmitPreSubmitCompressedBarrier(true),
          "GM20B ROP->TEX and 2D-blit barriers unconditionally use DkBarrier_Full, and pre-submit emits WFI on any dirty RT");

  // 8. Active DRS depth-clear scissor rect and blackout post-FX skip.
  Require(PlanPicaDepthClearRect(1080U, 1920U, 600U, 1067U) == Fast::Deko3d::PicaRect{0, 0, 600, 1067} &&
              PlanPicaDepthClearRect(1080U, 1920U, 0U, 0U) == Fast::Deko3d::PicaRect{0, 0, 1080, 1920} &&
              PlanPicaDepthClearRect(1080U, 1920U, 1200U, 2000U) == Fast::Deko3d::PicaRect{0, 0, 1080, 1920} &&
              !ShouldSkipBlackoutPostEffects(false) && ShouldSkipBlackoutPostEffects(true),
          "depth clear scissors strictly to active DRS extent and solid blackouts skip bloom/AO post-FX");

  // 9. Mid-frame texture/LUT uploads and descriptor writes MUST always
  //    invalidate L2Cache alongside Image/Descriptors so GpuCached Stream
  //    staging, copied images, and 128B descriptor lines never read stale L2
  //    for 1 frame (1-frame stale-L2 texture/LUT whiteout).
  {
    using Fast::Deko3d::kDefaultPicaImageBarrierFlags;
    using Fast::Deko3d::kDekoBarrierFull;
    using Fast::Deko3d::kDekoBarrierNone;
    using Fast::Deko3d::kDekoInvalidateDescriptors;
    using Fast::Deko3d::kDekoInvalidateImage;
    using Fast::Deko3d::kDekoInvalidateL2Cache;
    using Fast::Deko3d::kDekoInvalidateShader;
    using Fast::Deko3d::PlanPicaInvalidationBarrier;

    Require((kDefaultPicaImageBarrierFlags & kDekoInvalidateL2Cache) != 0U &&
                (kDefaultPicaImageBarrierFlags & kDekoInvalidateImage) != 0U &&
                (kDefaultPicaImageBarrierFlags & kDekoInvalidateDescriptors) != 0U &&
                (kDefaultPicaImageBarrierFlags & kDekoInvalidateShader) != 0U,
            "default PICA image/LUT upload barrier flags always include Image, Descriptors, Shader, and L2Cache");

    // Mid-frame new LUT or texture upload (beginFrame=false, descWritten=true, imageUploaded=true).
    const auto midUpload = PlanPicaInvalidationBarrier(
        false, kDekoBarrierFull, kDefaultPicaImageBarrierFlags, false, true, true, false, false);
    Require(midUpload.Mode == kDekoBarrierFull &&
                (midUpload.Flags & (kDekoInvalidateImage | kDekoInvalidateDescriptors | kDekoInvalidateL2Cache)) ==
                    (kDekoInvalidateImage | kDekoInvalidateDescriptors | kDekoInvalidateL2Cache),
            "mid-frame texture/LUT upload emits DkBarrier_Full with Image, Descriptors, and L2Cache");

    // Mid-frame image-only upload (e.g. mip/LUT copy without separate descriptor write).
    const auto imageOnly = PlanPicaInvalidationBarrier(
        false, kDekoBarrierFull, kDefaultPicaImageBarrierFlags, false, false, true, false, false);
    Require(imageOnly.Mode == kDekoBarrierFull && (imageOnly.Flags & kDekoInvalidateL2Cache) != 0U,
            "mid-frame image-only upload invalidates L2Cache under DkBarrier_Full");

    // Mid-frame descriptor-only update (default and lean barrier modes).
    const auto descDefault = PlanPicaInvalidationBarrier(
        false, kDekoBarrierFull, kDefaultPicaImageBarrierFlags, false, true, false, false, false);
    const auto descLean = PlanPicaInvalidationBarrier(
        true, kDekoBarrierFull, kDefaultPicaImageBarrierFlags, false, true, false, false, false);
    Require((descDefault.Flags & (kDekoInvalidateDescriptors | kDekoInvalidateL2Cache)) ==
                    (kDekoInvalidateDescriptors | kDekoInvalidateL2Cache) &&
                (descLean.Flags & (kDekoInvalidateImage | kDekoInvalidateDescriptors | kDekoInvalidateL2Cache)) ==
                    (kDekoInvalidateImage | kDekoInvalidateDescriptors | kDekoInvalidateL2Cache),
            "mid-frame descriptor updates invalidate L2Cache in both standard and lean barrier modes");

    // Lean mode image/LUT upload also gets DkBarrier_Full + L2Cache, and beginFrame never downgrades.
    const auto leanImage = PlanPicaInvalidationBarrier(
        true, kDekoBarrierFull, kDefaultPicaImageBarrierFlags, false, true, true, false, false);
    const auto leanBeginWithWeakImage = PlanPicaInvalidationBarrier(
        true, kDekoBarrierNone, kDefaultPicaImageBarrierFlags, true, false, true, false, false);
    Require(leanImage.Mode == kDekoBarrierFull && (leanImage.Flags & kDekoInvalidateL2Cache) != 0U &&
                leanBeginWithWeakImage.Mode == kDekoBarrierFull &&
                (leanBeginWithWeakImage.Flags & kDekoInvalidateL2Cache) != 0U,
            "lean barrier mode keeps DkBarrier_Full + L2Cache on uploads and never downgrades beginFrame");

    // 10. GM20B GPU-only post-FX ROP -> TEX barriers (RenderPicaBloom,
    //     RenderPicaHalfResAo, ApplyTargetFxaa) MUST NEVER emit L2Cache
    //     invalidation (which triggers Subch-6 MemOpB and discards dirty
    //     RGBA16F 1 KiB L2 partition tiles). CPU descriptor/code/image writes
    //     MUST request a standalone pre-WFI before L2Cache invalidation.
    const auto gpuOnlyPost = Fast::Deko3d::PlanPicaPostFxBarrier(false, false, false);
    Require(!gpuOnlyPost.EmitPreWfi && gpuOnlyPost.Mode == kDekoBarrierFull &&
                gpuOnlyPost.Flags == kDekoInvalidateImage &&
                (gpuOnlyPost.Flags & kDekoInvalidateL2Cache) == 0U &&
                (gpuOnlyPost.Flags & kDekoInvalidateDescriptors) == 0U,
            "GPU-only post-FX ROP->TEX barrier must use DkBarrier_Full + Image ONLY (never L2Cache)");

    const auto postAfterDesc = Fast::Deko3d::PlanPicaPostFxBarrier(true, false, false);
    Require(postAfterDesc.EmitPreWfi && postAfterDesc.Mode == kDekoBarrierFull &&
                (postAfterDesc.Flags & (kDekoInvalidateImage | kDekoInvalidateL2Cache | kDekoInvalidateDescriptors)) ==
                    (kDekoInvalidateImage | kDekoInvalidateL2Cache | kDekoInvalidateDescriptors) &&
                (postAfterDesc.Flags & kDekoInvalidateShader) == 0U,
            "post-FX barrier after CPU descriptor write must emit pre-WFI before L2Cache | Descriptors");

    const auto postAfterCode = Fast::Deko3d::PlanPicaPostFxBarrier(false, true, false);
    Require(postAfterCode.EmitPreWfi && postAfterCode.Mode == kDekoBarrierFull &&
                (postAfterCode.Flags & (kDekoInvalidateImage | kDekoInvalidateL2Cache | kDekoInvalidateShader)) ==
                    (kDekoInvalidateImage | kDekoInvalidateL2Cache | kDekoInvalidateShader),
            "post-FX barrier after CPU shader write must emit pre-WFI before L2Cache | Shader");

    Require(Fast::Deko3d::ShouldEmitPreL2InvalidateWfi(kDekoInvalidateL2Cache | kDekoInvalidateImage, true) &&
                !Fast::Deko3d::ShouldEmitPreL2InvalidateWfi(kDekoInvalidateL2Cache | kDekoInvalidateImage, false) &&
                !Fast::Deko3d::ShouldEmitPreL2InvalidateWfi(kDekoInvalidateImage, true),
            "pre-L2-invalidate WFI must fire iff L2Cache is invalidated while ROP writes are dirty");

    // Non-aliasing 3-image bloom pipeline: Pass 0, Pass 1, Pass 2 write distinct slots.
    Require(Fast::Deko3d::kPicaBloomImageCount == 3U &&
                Fast::Deko3d::kPicaBloomResultIndex == 2U &&
                Fast::Deko3d::kPicaBloomPassOutputIndices[0] == 0U &&
                Fast::Deko3d::kPicaBloomPassOutputIndices[1] == 1U &&
                Fast::Deko3d::kPicaBloomPassOutputIndices[2] == 2U,
            "bloom passes 0/1/2 must target 3 distinct images so Pass 0 never aliases Pass 2");

    // 11. Background shader RAM preload deferral & color-fill deduplication.
    Require(!Fast::Deko3d::ShouldRunShaderBackgroundPreload(0U, false, false, false, 144U) &&
                !Fast::Deko3d::ShouldRunShaderBackgroundPreload(239U, false, false, false, 144U) &&
                Fast::Deko3d::ShouldRunShaderBackgroundPreload(240U, false, false, false, 144U) &&
                !Fast::Deko3d::ShouldRunShaderBackgroundPreload(300U, true, false, false, 144U) &&
                !Fast::Deko3d::ShouldRunShaderBackgroundPreload(300U, false, true, false, 144U) &&
                !Fast::Deko3d::ShouldRunShaderBackgroundPreload(300U, false, false, true, 144U) &&
                !Fast::Deko3d::ShouldRunShaderBackgroundPreload(300U, false, false, false, 0U) &&
                Fast::Deko3d::kShaderPreloadInterFileYieldMs == 2U,
            "background shader RAM preload must defer until hostFrame >= 240 and yield to active jobs");

    const std::array<float, 4> black{0.0F, 0.0F, 0.0F, 1.0F};
    const std::array<float, 4> blue{0.0F, 0.0F, 1.0F, 1.0F};
    Require(Fast::Deko3d::CanDedupePicaColorFill(true, black, black, 1080U, 1920U, 1080U, 1920U) &&
                Fast::Deko3d::CanDedupePicaColorFill(true, black, black, 1080U, 1920U, 900U, 1600U) &&
                !Fast::Deko3d::CanDedupePicaColorFill(false, black, black, 1080U, 1920U, 1080U, 1920U) &&
                !Fast::Deko3d::CanDedupePicaColorFill(true, black, blue, 1080U, 1920U, 1080U, 1920U) &&
                !Fast::Deko3d::CanDedupePicaColorFill(true, black, black, 900U, 1600U, 1080U, 1920U),
            "color fill dedupe must skip only exact identical clears covering at least the requested rect");

    // Idle draw with no pending uploads emits no barrier.
    const auto noop = PlanPicaInvalidationBarrier(
        false, kDekoBarrierFull, kDefaultPicaImageBarrierFlags, false, false, false, false, false);
    Require(noop.Mode == kDekoBarrierNone && noop.Flags == 0U,
            "steady draw with no pending invalidations emits no barrier");

    // 12. Cold-compile uber fallback barrier, pre-L2 WFI, and binding/UBO hygiene:
    //     - Mid-frame codeWritten (uber load or newly compiled shader),
    //       geometryUploaded, and lean descWritten MUST promote Mode to
    //       DkBarrier_Full (never DkBarrier_None with L2Cache/Shader/Descriptors).
    //     - ShouldEmitInvalidationPreL2Wfi fires on mid-frame codeWritten,
    //       compressedTargetDirty, or mid-frame desc/geometry uploads even when
    //       RenderTargetDirty was cleared by early_submit or a 2D blit.
    //     - PlanPicaUberFallbackState forces full shader/UBO/texture rebind and
    //       disables fragment uniform trimming on Uber draws, forces rebind on
    //       Uber -> Specialized recovery, and invalidates Program L1 on cut-short waits.
    {
      using Fast::Deko3d::PicaProgramPick;
      using Fast::Deko3d::PlanPicaUberFallbackState;
      using Fast::Deko3d::ShouldEmitInvalidationPreL2Wfi;

      const auto codeOnly = PlanPicaInvalidationBarrier(
          false, kDekoBarrierFull, kDefaultPicaImageBarrierFlags, false, false, false, false, true);
      const auto codeOnlyLean = PlanPicaInvalidationBarrier(
          true, kDekoBarrierFull, kDefaultPicaImageBarrierFlags, false, false, false, false, true);
      const auto geomOnly = PlanPicaInvalidationBarrier(
          false, kDekoBarrierFull, kDefaultPicaImageBarrierFlags, false, false, false, true, false);
      const auto descLeanFull = PlanPicaInvalidationBarrier(
          true, kDekoBarrierFull, kDefaultPicaImageBarrierFlags, false, true, false, false, false);
      Require(codeOnly.Mode == kDekoBarrierFull &&
                  (codeOnly.Flags & (kDekoInvalidateShader | kDekoInvalidateL2Cache)) ==
                      (kDekoInvalidateShader | kDekoInvalidateL2Cache) &&
                  codeOnlyLean.Mode == kDekoBarrierFull &&
                  geomOnly.Mode == kDekoBarrierFull &&
                  (geomOnly.Flags & kDekoInvalidateL2Cache) != 0U &&
                  descLeanFull.Mode == kDekoBarrierFull,
              "mid-frame codeWritten, geometryUploaded, and lean descWritten must always promote to DkBarrier_Full");

      Require(ShouldEmitInvalidationPreL2Wfi(codeOnly.Flags, false, false, false, false, false, true) &&
                  ShouldEmitInvalidationPreL2Wfi(kDekoInvalidateL2Cache, false, true, true, false, false, false) &&
                  ShouldEmitInvalidationPreL2Wfi(kDekoInvalidateL2Cache | kDekoInvalidateDescriptors, false, false,
                                                 false, true, false, false) &&
                  ShouldEmitInvalidationPreL2Wfi(kDekoInvalidateL2Cache, false, false, false, false, true, false) &&
                  !ShouldEmitInvalidationPreL2Wfi(kDekoInvalidateL2Cache, false, false, true, false, false, false) &&
                  !ShouldEmitInvalidationPreL2Wfi(kDekoInvalidateImage, true, true, false, true, true, true),
              "pre-L2 WFI fires on mid-frame code/desc/geometry uploads and dirty/compressed RTs without double-WFI on clean beginFrame");

      // Steady specialized draw: no forced rebind, trim stays enabled.
      const auto steadySpec = PlanPicaUberFallbackState(PicaProgramPick::Specialized, false, false, false);
      Require(!steadySpec.ForceRebindBindings && !steadySpec.DisableFragmentUniformTrim &&
                  !steadySpec.InvalidateProgramL1 && !steadySpec.NextLastDrawUsedUber,
              "steady specialized draws preserve binding cache and uniform trim");

      // Cold-compile uber fallback draw (with or without cut-short wait): forces
      // full rebind, disables fragment uniform trim, and marks NextLastDrawUsedUber.
      const auto uberDraw = PlanPicaUberFallbackState(PicaProgramPick::Uber, false, true, false);
      Require(uberDraw.ForceRebindBindings && uberDraw.DisableFragmentUniformTrim &&
                  uberDraw.InvalidateProgramL1 && uberDraw.NextLastDrawUsedUber,
              "uber fallback with blocking timeout must force rebind, disable UBO trim, and invalidate Program L1");

      // Next specialized draw transitioning out of uber: forces fresh rebind and clears flag.
      const auto backToSpec = PlanPicaUberFallbackState(PicaProgramPick::Specialized, true, false, false);
      Require(backToSpec.ForceRebindBindings && !backToSpec.DisableFragmentUniformTrim &&
                  !backToSpec.InvalidateProgramL1 && !backToSpec.NextLastDrawUsedUber,
              "first specialized draw after uber fallback must force fresh shader/UBO/texture rebinds");

      // Skipped draw during cut-short wait: invalidates bindings & Program L1, preserves LastDrawUsedUber.
      const auto skippedAfterTimeout = PlanPicaUberFallbackState(PicaProgramPick::NoFragment, true, true, true);
      Require(skippedAfterTimeout.ForceRebindBindings && !skippedAfterTimeout.DisableFragmentUniformTrim &&
                  skippedAfterTimeout.InvalidateProgramL1 && skippedAfterTimeout.NextLastDrawUsedUber,
              "skipped draw after cut-short compile wait must invalidate bindings and Program L1 while preserving uber latch");
    }
  }
}

void TestGpuScaleForcePolicyAndDynamicPool() {
  using namespace Fast::Deko3d;

  // 1. Default OFF flag and runtime config/gpu_scaleforce ("0"/"1") override.
  Require(!Fast::Deko3d::GpuScaleForceWorldTextures(),
          "GpuScaleForceWorldTextures defaults to false so non-opt-in titles are untouched");
  Fast::Deko3d::SetGpuScaleForceWorldTextures(true);
  Require(Fast::Deko3d::GpuScaleForceWorldTextures(),
          "SetGpuScaleForceWorldTextures(true) enables GPU ScaleForce opt-in");
  Fast::Deko3d::SetGpuScaleForceWorldTextures(false);
  Require(!Fast::Deko3d::GpuScaleForceWorldTextures(),
          "SetGpuScaleForceWorldTextures(false) restores default false");

  Require(!ResolveGpuScaleForceWorldTextures(false, false, "") &&
              ResolveGpuScaleForceWorldTextures(true, false, "") &&
              ResolveGpuScaleForceWorldTextures(false, true, "1\n") &&
              ResolveGpuScaleForceWorldTextures(false, true, "") &&
              !ResolveGpuScaleForceWorldTextures(true, true, "0\n") &&
              !ResolveGpuScaleForceWorldTextures(true, true, "  0  \r\n"),
          "config/gpu_scaleforce cleanly overrides TitleHooks default with 0 or 1");

  // 2. ShouldGpuScaleForceTexture eligibility matrix.
  // Default OFF leaves every texture untouched.
  Require(!ShouldGpuScaleForceTexture(false, false, false, 1024U, 1024U, false, 0U, 0U) &&
              !ShouldGpuScaleForceTexture(false, false, false, 128U, 128U, false, 0U, 0U) &&
              !ShouldGpuScaleForceTexture(false, false, false, 128U, 32U, true, 128U, 32U),
          "disabled GPU ScaleForce leaves all world, dynamic atlas, and 1x pack textures untouched");

  // Enabled ON accepts 1024x1024 dynamic atlas, 128x128 unreplaced actor, min/max
  // bounds (16..1024), and 1.0x same-resolution pack replacements.
  Require(ShouldGpuScaleForceTexture(true, false, false, 1024U, 1024U, false, 0U, 0U),
          "accepts unreplaced 1024x1024 dynamic tileset atlas");
  Require(ShouldGpuScaleForceTexture(true, false, false, 128U, 128U, false, 0U, 0U),
          "accepts unreplaced 128x128 3D actor texture");
  Require(ShouldGpuScaleForceTexture(true, false, false, 16U, 16U, false, 0U, 0U) &&
              ShouldGpuScaleForceTexture(true, false, false, 1024U, 512U, false, 0U, 0U),
          "accepts boundary native dimensions 16..1024");
  Require(ShouldGpuScaleForceTexture(true, false, false, 128U, 32U, true, 128U, 32U) &&
              ShouldGpuScaleForceTexture(true, false, false, 256U, 256U, true, 256U, 256U),
          "accepts 1.0x same-resolution denoised texture-pack replacements");

  // Enabled ON rejects >= 2x HD pack replacements, UI textures, RTTs, and out-of-range dimensions.
  Require(!ShouldGpuScaleForceTexture(true, false, false, 128U, 32U, true, 512U, 128U) &&
              !ShouldGpuScaleForceTexture(true, false, false, 128U, 32U, true, 256U, 64U) &&
              !ShouldGpuScaleForceTexture(true, false, false, 128U, 32U, true, 64U, 16U),
          "rejects 4x/2x HD pack textures and mismatched-resolution replacements");
  Require(!ShouldGpuScaleForceTexture(true, true, false, 128U, 128U, false, 0U, 0U) &&
              !ShouldGpuScaleForceTexture(true, true, false, 128U, 32U, true, 128U, 32U),
          "rejects 2D UI textures");
  Require(!ShouldGpuScaleForceTexture(true, false, true, 256U, 256U, false, 0U, 0U) &&
              !ShouldGpuScaleForceTexture(true, false, true, 1024U, 1024U, false, 0U, 0U),
          "rejects render-target / framebuffer textures");
  Require(!ShouldGpuScaleForceTexture(true, false, false, 8U, 64U, false, 0U, 0U) &&
              !ShouldGpuScaleForceTexture(true, false, false, 64U, 15U, false, 0U, 0U) &&
              !ShouldGpuScaleForceTexture(true, false, false, 2048U, 1024U, false, 0U, 0U) &&
              !ShouldGpuScaleForceTexture(true, false, false, 1024U, 2048U, false, 0U, 0U),
          "rejects textures below 16 px or above 1024 px");

  // 2b. Scale factor policy (4x docked / 2x handheld on >512 atlases, 4x on <=512, config override).
  Require(ParseGpuScaleForceScaleOverride("") == 0U && ParseGpuScaleForceScaleOverride("0") == 0U &&
              ParseGpuScaleForceScaleOverride("3") == 0U && ParseGpuScaleForceScaleOverride("2") == 2U &&
              ParseGpuScaleForceScaleOverride(" 4\n") == 4U,
          "ParseGpuScaleForceScaleOverride parses optional 2x/4x overrides cleanly");
  Require(ResolveGpuScaleForceFactor(128U, 128U, true) == 4U &&
              ResolveGpuScaleForceFactor(128U, 128U, false) == 4U &&
              ResolveGpuScaleForceFactor(512U, 512U, true) == 4U &&
              ResolveGpuScaleForceFactor(512U, 512U, false) == 4U,
          "textures <= 512x512 always resolve to 4x ScaleForce in both docked and handheld modes");
  Require(ResolveGpuScaleForceFactor(1024U, 1024U, true) == 4U &&
              ResolveGpuScaleForceFactor(1024U, 512U, true) == 4U &&
              ResolveGpuScaleForceFactor(1024U, 1024U, false) == 2U &&
              ResolveGpuScaleForceFactor(512U, 1024U, false) == 2U,
          "non-dirty-tile >512 textures resolve to 4x docked and 2x handheld");
  Require(ResolveGpuScaleForceFactor(1024U, 1024U, true, 0U, /*dirtyTileEligible=*/true) == 4U &&
              ResolveGpuScaleForceFactor(1024U, 1024U, false, 0U, /*dirtyTileEligible=*/true) == 4U &&
              ResolveGpuScaleForceFactor(1024U, 512U, false, 0U, /*dirtyTileEligible=*/true) == 4U &&
              ResolveGpuScaleForceFactor(1024U, 1024U, false, 2U, /*dirtyTileEligible=*/true) == 2U,
          "dirty-tile-eligible dynamic atlases resolve to full 4x (4096x4096) in both docked and handheld unless overridden");
  Require(ResolveGpuScaleForceFactor(1024U, 1024U, false, 4U) == 4U &&
              ResolveGpuScaleForceFactor(128U, 128U, true, 2U) == 2U,
          "explicit config/gpu_scaleforce_scale overrides automatic docked/handheld scale");

  // 3. Sampler keys, pass uniforms, and L1 texture key separation.
  {
    Fast::Renderer3ds::PicaTextureView tex{};
    tex.PhysicalAddress = 0x18100000U;
    tex.Width = 1024U;
    tex.Height = 1024U;
    tex.NativeFormat = 13U;
    tex.NativeWrapS = 2U; // Repeat
    tex.NativeWrapT = 3U; // MirroredRepeat
    tex.MinLinear = false;
    tex.MagLinear = false;

    const PicaSamplerKey srcKey = MakeScaleForceSourceSamplerKey(tex);
    Require(!srcKey.MinLinear && !srcKey.MagLinear && srcKey.Mip == PicaMipFilter::None &&
                srcKey.WrapS == PicaWrap::Repeat && srcKey.WrapT == PicaWrap::MirroredRepeat &&
                srcKey.MinLevel == 0U && srcKey.MaxLevel == 0U,
            "ScaleForce source sampler is Nearest mip-0 while preserving Repeat/MirroredRepeat");

    const PicaSamplerKey outKey = MakeScaleForceOutputSamplerKey(tex, 4096U, 4096U);
    Require(outKey.MinLinear && outKey.MagLinear && outKey.Mip == PicaMipFilter::None &&
                outKey.WrapS == PicaWrap::Repeat && outKey.WrapT == PicaWrap::MirroredRepeat,
            "ScaleForce output sampler preserves wrap modes with Linear filtering");

    const PicaScaleForcePassParams passParams = BuildPicaScaleForcePassParams(1024U, 512U, 4096U, 2048U, true);
    Require(passParams.SrcWidth == 1024.0F && passParams.SrcHeight == 512.0F &&
                std::fabs(passParams.InvSrcWidth - (1.0F / 1024.0F)) < 1.0e-7F &&
                std::fabs(passParams.InvSrcHeight - (1.0F / 512.0F)) < 1.0e-7F &&
                passParams.DstWidth == 4096.0F && passParams.DstHeight == 2048.0F &&
                passParams.Scale == 4.0F && passParams.FlipY == 1.0F,
            "BuildPicaScaleForcePassParams populates exact docked 4x source/dst dimensions, scale, and Y-flip");

    const PicaScaleForcePassParams hhParams = BuildPicaScaleForcePassParams(1024U, 1024U, 2048U, 2048U, false);
    Require(hhParams.DstWidth == 2048.0F && hhParams.DstHeight == 2048.0F &&
                hhParams.Scale == 2.0F && hhParams.FlipY == 0.0F,
            "BuildPicaScaleForcePassParams populates exact handheld 2x scale and non-flipped Y");

    // Verify embedded single-pass xBRZ Freescale DKSH header & Maxwell bytecode safety:
    // valid DKSH magic, fragment stage, 0 B scratch, 0 RET (0xe32) instructions, >= 1 EXIT (0xe30).
    {
      constexpr const uint8_t* dksh = Fast::Deko3d::kScanoutXbrzFreescaleFragmentDksh;
      constexpr size_t dkshLen = sizeof(Fast::Deko3d::kScanoutXbrzFreescaleFragmentDksh);
      auto readU32 = [&](size_t off) noexcept -> uint32_t {
        uint32_t v = 0U;
        std::memcpy(&v, dksh + off, sizeof(v));
        return v;
      };
      Require(dkshLen >= 0x100U && readU32(0U) == 0x48534B44U,
              "embedded xBRZ Freescale DKSH has valid DKSH magic");
      const uint32_t controlSz = readU32(8U);
      const uint32_t codeSz = readU32(12U);
      const uint32_t programsOff = readU32(16U);
      Require(controlSz + codeSz <= dkshLen && programsOff + 24U <= controlSz,
              "embedded xBRZ Freescale DKSH section bounds are valid");
      const uint32_t progType = readU32(programsOff + 0U);
      const uint32_t constbuf1Off = readU32(programsOff + 12U);
      const uint32_t perWarpScratch = readU32(programsOff + 20U);
      Require(progType == 1U && perWarpScratch == 0U,
              "embedded xBRZ Freescale DKSH is a fragment shader with 0 B per-warp scratch");
      const size_t codeStart = static_cast<size_t>(controlSz) + 0x80U;
      const size_t codeEnd =
          constbuf1Off > 0x80U ? (static_cast<size_t>(controlSz) + constbuf1Off)
                               : (static_cast<size_t>(controlSz) + codeSz);
      Require(codeEnd > codeStart && codeEnd <= dkshLen,
              "embedded xBRZ Freescale Maxwell code range is valid");
      uint32_t exitCount = 0U;
      uint32_t retCount = 0U;
      size_t wordIndex = 0U;
      for (size_t off = codeStart; off + 8U <= codeEnd; off += 8U, ++wordIndex) {
        if ((wordIndex % 4U) == 0U) {
          continue; // Maxwell SM53 scheduling control word
        }
        uint64_t insn = 0U;
        std::memcpy(&insn, dksh + off, sizeof(insn));
        const uint32_t top12 = static_cast<uint32_t>((insn >> 52U) & 0xFFFU);
        if (top12 == 0xE30U) {
          ++exitCount;
        } else if (top12 == 0xE32U) {
          ++retCount;
        }
      }
      Require(exitCount == 1U && retCount == 0U,
              "embedded xBRZ Freescale DKSH has exact 1 Maxwell EXIT and 0 RET instructions");
    }

    const auto tkNative = MakePicaTextureKey(tex, 0x1234ULL, PackPicaTextureKeyMode(0U, 0));
    const auto tkUi = MakePicaTextureKey(tex, 0x1234ULL, PackPicaTextureKeyMode(1U, 0));
    const auto tkCpuWorld = MakePicaTextureKey(tex, 0x1234ULL, PackPicaTextureKeyMode(2U, 0));
    const auto tkGpuSf = MakePicaTextureKey(tex, 0x1234ULL, PackPicaTextureKeyMode(3U, 0));
    Require(!(tkGpuSf == tkNative) && !(tkGpuSf == tkUi) && !(tkGpuSf == tkCpuWorld),
            "PicaTextureKey distinguishes GPU ScaleForce mode 3 from native, UI, and CPU world modes");
  }

  // 4. Reusable dynamic-atlas slot pool (72 MiB budget): repeated mutations of
  //    a docked 4x 1024x1024 -> 4096x4096 (64 MiB) atlas reuse slot 0 with zero
  //    memory growth, and dock <-> handheld switches cleanly resize in place.
  {
    constexpr uint64_t kAtlas4xBytes = 64ULL << 20;
    constexpr uint64_t kAtlas2xBytes = 16ULL << 20;
    Require(kPicaScaleForceDynamicBudgetBytes == (72ULL << 20),
            "dynamic ScaleForce pool budget holds one 64 MiB 4096x4096 atlas plus headroom");
    PicaScaleForceDynamicSlotPool pool(kPicaScaleForceDynamicBudgetBytes);
    const PicaScaleForceDynamicKey atlasKey{0x18100000U, 1024U, 1024U, 13U};
    const uint8_t wrapClamp = PicaScaleForceWrapFlags(PicaWrap::ClampToEdge, PicaWrap::ClampToEdge);

    // First docked upload allocates slot 0 (64 MiB, 4096x4096).
    const auto first = pool.Acquire(atlasKey, 0xAAAA0001ULL, 0U, wrapClamp, 10U, 4096U, 4096U, kAtlas4xBytes);
    Require(first.Action == PicaScaleForceSlotAction::AllocateNew && first.SlotIndex == 0U &&
                !first.ReplacesExistingAllocation,
            "first docked 1024x1024 -> 4096x4096 atlas allocates slot 0");
    pool.CommitAllocation(first.SlotIndex, atlasKey, 0xAAAA0001ULL, 0U, wrapClamp, 10U, 4096U, 4096U, kAtlas4xBytes);
    Require(pool.AllocatedSlots() == 1U && pool.TotalBytes() == kAtlas4xBytes,
            "dynamic pool records 1 allocated 64 MiB docked 4x slot");

    // Unchanged hash on subsequent steady frames hits clean (0 GPU passes, 0 allocations).
    for (uint64_t frame = 11U; frame <= 15U; ++frame) {
      const auto hit = pool.Acquire(atlasKey, 0xAAAA0001ULL, 0U, wrapClamp, frame, 4096U, 4096U, kAtlas4xBytes);
      Require(hit.Action == PicaScaleForceSlotAction::HitClean && hit.SlotIndex == 0U,
              "steady frames with identical contentHash hit clean with zero ScaleForce passes");
    }

    // 100 rapid animation-strip mutations of the same (addr, 1024, 1024, 13)
    // ALWAYS reuse slot 0 in place without allocating or growing memory.
    for (uint64_t step = 0U; step < 100U; ++step) {
      const uint64_t frame = 16U + step;
      const uint64_t hash = 0xBBBB0000ULL + (step % 8U);
      const auto mut = pool.Acquire(atlasKey, hash, 0U, wrapClamp, frame, 4096U, 4096U, kAtlas4xBytes);
      Require(mut.Action == PicaScaleForceSlotAction::ReuseInPlace && mut.SlotIndex == 0U &&
                  !mut.ReplacesExistingAllocation,
              "repeated dynamic 4x atlas mutations reuse slot 0 in place");
      Require(pool.AllocatedSlots() == 1U && pool.TotalBytes() == kAtlas4xBytes,
              "dynamic 4x atlas slot pool memory never grows across repeated mutations");
    }

    // Level transition to a new guest address with identical 4096x4096 extent
    // on a subsequent frame reuses the existing 4096x4096 slot 0 in place.
    const PicaScaleForceDynamicKey nextLevelKey{0x18500000U, 1024U, 1024U, 13U};
    const auto transition = pool.Acquire(nextLevelKey, 0xCCCC0001ULL, 0U, wrapClamp, 200U, 4096U, 4096U, kAtlas4xBytes);
    Require(transition.Action == PicaScaleForceSlotAction::ReuseInPlace && transition.SlotIndex == 0U &&
                pool.AllocatedSlots() == 1U && pool.TotalBytes() == kAtlas4xBytes,
            "same-size docked 4x dynamic atlas at a new address reuses idle slot 0 with zero churn");

    // Undocking (docked 4096x4096 -> handheld 2048x2048) cleanly replaces idle
    // slot 0 and reclaims 48 MiB of VRAM.
    const auto undock = pool.Acquire(nextLevelKey, 0xCCCC0001ULL, 0U, wrapClamp, 201U, 2048U, 2048U, kAtlas2xBytes);
    Require(undock.Action == PicaScaleForceSlotAction::AllocateNew && undock.SlotIndex == 0U &&
                undock.ReplacesExistingAllocation,
            "undocking replaces idle 64 MiB 4x slot with 16 MiB 2x slot");
    pool.CommitAllocation(undock.SlotIndex, nextLevelKey, 0xCCCC0001ULL, 0U, wrapClamp, 201U, 2048U, 2048U,
                          kAtlas2xBytes);
    Require(pool.AllocatedSlots() == 1U && pool.TotalBytes() == kAtlas2xBytes,
            "dynamic pool shrinks to 16 MiB after undocking");

    // A second simultaneous handheld 2x atlas in the SAME frame allocates slot 1
    // instead of clobbering active slot 0.
    const PicaScaleForceDynamicKey secondSameFrameKey{0x18900000U, 1024U, 1024U, 13U};
    const auto second =
        pool.Acquire(secondSameFrameKey, 0xDDDD0001ULL, 0U, wrapClamp, 201U, 2048U, 2048U, kAtlas2xBytes);
    Require(second.Action == PicaScaleForceSlotAction::AllocateNew && second.SlotIndex == 1U &&
                !second.ReplacesExistingAllocation,
            "second simultaneous handheld 2x atlas in same frame allocates slot 1");
    pool.CommitAllocation(second.SlotIndex, secondSameFrameKey, 0xDDDD0001ULL, 0U, wrapClamp, 201U, 2048U, 2048U,
                          kAtlas2xBytes);
    Require(pool.AllocatedSlots() == 2U && pool.TotalBytes() == 2U * kAtlas2xBytes,
            "two concurrent handheld 2048x2048 slots occupy 32 MiB inside 72 MiB budget");

    // Touching slot 0 via its L1 LastUsedFrame pointer protects it from eviction on frame 202.
    *pool.MutableLastUsedFrame(0U) = 202U;
    Require(pool.FindEvictableIdleSlot(202U) == 1U,
            "L1-touched slot 0 stays protected while idle slot 1 is evictable");

    // InvalidateSlotContent forces a re-render on the next acquisition of the same hash.
    pool.InvalidateSlotContent(0U);
    const auto reRender = pool.Acquire(nextLevelKey, 0xCCCC0001ULL, 0U, wrapClamp, 203U, 2048U, 2048U, kAtlas2xBytes);
    Require(reRender.Action == PicaScaleForceSlotAction::ReuseInPlace && reRender.SlotIndex == 0U,
            "invalidated dynamic slot re-renders on next acquisition even for identical hash");

    // Pointer-stability regression guard: dynamic slots live in fixed-size storage
    // (never reallocating across mutations/allocations/evictions) and static
    // node-based targets keep stable addresses across heavy map growth/rehashes.
    const PicaScaleForceDynamicSlotMeta* const slot0MetaAddr = &pool.Slot(0U);
    const uint64_t* const slot0LastUsedAddr = pool.MutableLastUsedFrame(0U);
    for (uint64_t f = 210U; f < 250U; ++f) {
      const auto r = pool.Acquire(nextLevelKey, 0xF0000000ULL + f, 0U, wrapClamp, f, 2048U, 2048U, kAtlas2xBytes);
      Require(r.Action == PicaScaleForceSlotAction::ReuseInPlace && r.SlotIndex == 0U &&
                  &pool.Slot(0U) == slot0MetaAddr && pool.MutableLastUsedFrame(0U) == slot0LastUsedAddr,
              "dynamic ScaleForce slot addresses remain immutable across repeated mutations");
    }
    struct NonCopyableTargetStub {
      NonCopyableTargetStub() = default;
      NonCopyableTargetStub(const NonCopyableTargetStub&) = delete;
      NonCopyableTargetStub& operator=(const NonCopyableTargetStub&) = delete;
      NonCopyableTargetStub(NonCopyableTargetStub&&) = delete;
      NonCopyableTargetStub& operator=(NonCopyableTargetStub&&) = delete;
      uint64_t Tag = 0U;
    };
    static_assert(!std::is_copy_constructible_v<NonCopyableTargetStub> &&
                  !std::is_move_constructible_v<NonCopyableTargetStub>);
    std::unordered_map<PicaScaleForceStaticKey, NonCopyableTargetStub, PicaScaleForceStaticKeyHash> staticMap;
    const PicaScaleForceStaticKey firstStaticKey{0xCAFE0001ULL, 0U, 128U, 128U, 13U, wrapClamp, 4U};
    auto [firstIt, firstEmplaced] = staticMap.try_emplace(firstStaticKey);
    Require(firstEmplaced, "in-place try_emplace constructs non-copyable static ScaleForce target");
    firstIt->second.Tag = 0x12345678ULL;
    const NonCopyableTargetStub* const firstStaticAddr = &firstIt->second;
    for (uint32_t i = 0U; i < 600U; ++i) {
      const PicaScaleForceStaticKey k{0xCAFE0002ULL + i, 0U, 64U, 64U, 13U, wrapClamp, 4U};
      auto [it, ok] = staticMap.try_emplace(k);
      Require(ok, "subsequent static target try_emplace succeeds");
      it->second.Tag = i;
    }
    Require(&staticMap.find(firstStaticKey)->second == firstStaticAddr && firstStaticAddr->Tag == 0x12345678ULL,
            "node-based static ScaleForce map preserves target addresses across bucket rehashes");
  }
}

void TestDirtyTileAtlasPlannerAndSubTileRules() {
  using namespace Fast::Deko3d;

  // 1. Format tile-size table and base-level byte calculations.
  Require(DirtyTileBytesPer8x8Block(0U) == 256U && DirtyTileBytesPer8x8Block(2U) == 128U &&
              DirtyTileBytesPer8x8Block(3U) == 128U && DirtyTileBytesPer8x8Block(4U) == 128U &&
              DirtyTileBytesPer8x8Block(12U) == 32U && DirtyTileBytesPer8x8Block(13U) == 64U &&
              DirtyTileBytesPer8x8Block(1U) == 0U && DirtyTileBytesPer8x8Block(7U) == 0U &&
              DirtyTileBytesPer8x8Block(14U) == 0U,
          "DirtyTileBytesPer8x8Block reports exact 8x8 tile bytes for supported PICA formats");
  Require(DirtyTileBaseLevelBytes(13U, 1024U, 1024U) == (1ULL << 20) &&
              DirtyTileBaseLevelBytes(12U, 1024U, 1024U) == (512ULL << 10) &&
              DirtyTileBaseLevelBytes(0U, 1024U, 1024U) == (4ULL << 20) &&
              DirtyTileBaseLevelBytes(3U, 512U, 512U) == (512ULL << 10) &&
              DirtyTileBaseLevelBytes(13U, 1020U, 1024U) == 0U,
          "DirtyTileBaseLevelBytes computes exact byte sizes and rejects non-multiple-of-8 dims");

  // 2. 1024x1024 ETC1A4 dynamic atlas diffing: 0 dirty -> NoOp, 6 scattered
  //    24x24 animated tiles -> <= 6 compact rects covering < 1% of pixels,
  //    exact 2-texel halo clamping & 4x/2x scaling, > 25% -> FullRefresh.
  constexpr uint32_t kW = 1024U;
  constexpr uint32_t kH = 1024U;
  constexpr uint8_t kFmt = 13U; // ETC1A4
  constexpr uint32_t kTileBytes = 64U;
  constexpr uint32_t kTilesX = kW / 8U;
  const size_t atlasBytes = DirtyTileBaseLevelBytes(kFmt, kW, kH);
  std::vector<uint8_t> shadow(atlasBytes, 0x3AU);
  std::vector<uint8_t> cur = shadow;

  auto mutateTile = [&](std::vector<uint8_t>& buf, uint32_t tx, uint32_t ty, uint8_t val) {
    const size_t off = (static_cast<size_t>(ty) * kTilesX + tx) * kTileBytes;
    std::memset(buf.data() + off, val, kTileBytes);
  };
  auto mutateCell = [&](std::vector<uint8_t>& buf, uint32_t x, uint32_t y, uint32_t w, uint32_t h, uint8_t val) {
    for (uint32_t ty = y / 8U; ty < (y + h) / 8U; ++ty) {
      for (uint32_t tx = x / 8U; tx < (x + w) / 8U; ++tx) {
        mutateTile(buf, tx, ty, val);
      }
    }
  };

  DirtyAtlasUpdatePlan plan;
  PlanDirtyTileAtlasUpdate(kFmt, kW, kH, 4U, shadow, cur, plan);
  Require(plan.Mode == DirtyAtlasUpdateMode::NoOp && plan.DirtyTiles == 0U &&
              plan.DirtyRects.empty() && plan.UpscaleScissorRects.empty(),
          "identical 1024x1024 ETC1A4 atlas produces 0-work NoOp plan");

  // Mutate 6 scattered 24x24 animated tiles (including top-left edge (0,0) and
  // bottom-right corner (1000,1000) to verify exact 2-texel halo clamping).
  const std::array<DirtyAtlasRect, 6U> animCells{{
      {0U, 0U, 24U, 24U},
      {360U, 0U, 24U, 24U},
      {512U, 128U, 24U, 24U},
      {120U, 480U, 24U, 24U},
      {768U, 640U, 24U, 24U},
      {1000U, 1000U, 24U, 24U},
  }};
  for (size_t i = 0U; i < animCells.size(); ++i) {
    mutateCell(cur, animCells[i].X, animCells[i].Y, animCells[i].W, animCells[i].H,
               static_cast<uint8_t>(0x80U + i));
  }

  // Docked 4x (1024 -> 4096)
  PlanDirtyTileAtlasUpdate(kFmt, kW, kH, 4U, shadow, cur, plan);
  Require(plan.Mode == DirtyAtlasUpdateMode::Incremental && plan.TotalTiles == 16384U &&
              plan.DirtyTiles == 54U && plan.DirtyRects.size() == 6U &&
              plan.HaloSourceRects.size() == 6U && plan.UpscaleScissorRects.size() == 6U,
          "6 scattered 24x24 animated tiles coalesce into exact 6 dirty rects (54/16384 tiles)");
  uint64_t dirtyArea = 0U;
  uint64_t scissorArea4x = 0U;
  for (const DirtyAtlasRect& r : plan.DirtyRects) {
    dirtyArea += r.Area();
  }
  for (const DirtyAtlasRect& r : plan.UpscaleScissorRects) {
    scissorArea4x += r.Area();
  }
  Require(dirtyArea == 6ULL * 24ULL * 24ULL && dirtyArea * 100ULL < static_cast<uint64_t>(kW) * kH,
          "6 dirty 24x24 tiles cover 3456 px (< 1% of 1024x1024 atlas)");
  Require(scissorArea4x < 80000ULL && scissorArea4x * 200ULL < 4096ULL * 4096ULL,
          "4x halo-expanded scissor rects cover < 0.5% of 4096x4096 target (>200x less GPU shading)");

  // Exact halo clamping checks:
  // (0,0,24,24) -> halo clamped to (0,0,26,26) -> 4x (0,0,104,104)
  // (360,0,24,24) -> halo clamped to (358,0,28,26) -> 4x (1432,0,112,104)
  // (512,128,24,24) -> halo (510,126,28,28) -> 4x (2040,504,112,112)
  // (1000,1000,24,24) -> halo clamped to (998,998,26,26) -> 4x (3992,3992,104,104)
  Require(plan.HaloSourceRects[0] == (DirtyAtlasRect{0U, 0U, 26U, 26U}) &&
              plan.UpscaleScissorRects[0] == (DirtyAtlasRect{0U, 0U, 104U, 104U}) &&
              plan.HaloSourceRects[1] == (DirtyAtlasRect{358U, 0U, 28U, 26U}) &&
              plan.UpscaleScissorRects[1] == (DirtyAtlasRect{1432U, 0U, 112U, 104U}) &&
              plan.HaloSourceRects[2] == (DirtyAtlasRect{510U, 126U, 28U, 28U}) &&
              plan.UpscaleScissorRects[2] == (DirtyAtlasRect{2040U, 504U, 112U, 112U}) &&
              plan.HaloSourceRects[5] == (DirtyAtlasRect{998U, 998U, 26U, 26U}) &&
              plan.UpscaleScissorRects[5] == (DirtyAtlasRect{3992U, 3992U, 104U, 104U}),
          "2-texel halo expansion clamps accurately at [0..srcW, 0..srcH] and scales 4x");

  // Handheld 2x (1024 -> 2048)
  DirtyAtlasUpdatePlan hhPlan;
  PlanDirtyTileAtlasUpdate(kFmt, kW, kH, 2U, shadow, cur, hhPlan);
  Require(hhPlan.Mode == DirtyAtlasUpdateMode::Incremental &&
              hhPlan.UpscaleScissorRects[0] == (DirtyAtlasRect{0U, 0U, 52U, 52U}) &&
              hhPlan.UpscaleScissorRects[2] == (DirtyAtlasRect{1020U, 252U, 56U, 56U}) &&
              hhPlan.UpscaleScissorRects[5] == (DirtyAtlasRect{1996U, 1996U, 52U, 52U}),
          "2-texel halo expansion scales cleanly at 2x handheld (2048x2048)");

  // Repeat-wrap boundary check: dirty cell at (0,0) adds opposite wrap edge strips.
  DirtyAtlasUpdatePlan wrapPlan;
  std::vector<uint8_t> curCorner = shadow;
  mutateCell(curCorner, 0U, 0U, 16U, 16U, 0xCC);
  PlanDirtyTileAtlasUpdate(kFmt, kW, kH, 4U, shadow, curCorner, wrapPlan, /*wrapRepeatS=*/true, /*wrapRepeatT=*/true);
  bool sawRightWrap = false;
  bool sawBottomWrap = false;
  for (const DirtyAtlasRect& hr : wrapPlan.HaloSourceRects) {
    if (hr.X == kW - kDirtyAtlasHaloTexels && hr.W == kDirtyAtlasHaloTexels) {
      sawRightWrap = true;
    }
    if (hr.Y == kH - kDirtyAtlasHaloTexels && hr.H == kDirtyAtlasHaloTexels) {
      sawBottomWrap = true;
    }
  }
  Require(wrapPlan.Mode == DirtyAtlasUpdateMode::Incremental && sawRightWrap && sawBottomWrap,
          "repeat-wrap dirty atlas adds opposite-edge halo strips when boundary tiles mutate");

  // CopyDirtyAtlasRectRawTiles synchronizes only dirty tiles into shadow -> next diff is NoOp.
  for (const DirtyAtlasRect& r : plan.DirtyRects) {
    Require(CopyDirtyAtlasRectRawTiles(cur, shadow, kW, kH, kFmt, r),
            "CopyDirtyAtlasRectRawTiles copies dirty tile block rows cleanly");
  }
  PlanDirtyTileAtlasUpdate(kFmt, kW, kH, 4U, shadow, cur, plan);
  Require(plan.Mode == DirtyAtlasUpdateMode::NoOp && plan.DirtyTiles == 0U,
          "shadow updated by CopyDirtyAtlasRectRawTiles matches cur identically (NoOp)");

  // > 16 scattered small tiles coalesce down to <= kDirtyAtlasMaxRects (16).
  std::vector<uint8_t> manyCur = shadow;
  for (uint32_t i = 0U; i < 24U; ++i) {
    mutateTile(manyCur, (i * 5U) % kTilesX, (i * 3U) % kTilesX, 0x55U);
  }
  PlanDirtyTileAtlasUpdate(kFmt, kW, kH, 4U, shadow, manyCur, plan);
  Require(plan.Mode == DirtyAtlasUpdateMode::Incremental && plan.DirtyRects.size() <= kDirtyAtlasMaxRects &&
              plan.UpscaleScissorRects.size() <= kDirtyAtlasMaxRects,
          "24 scattered dirty tiles coalesce within the 16-rect budget");

  // > 25% dirty tiles -> FullRefresh (4097 / 16384 > 1/4).
  std::vector<uint8_t> bigCur = shadow;
  for (uint32_t i = 0U; i < 4200U; ++i) {
    mutateTile(bigCur, i % kTilesX, i / kTilesX, 0x77U);
  }
  PlanDirtyTileAtlasUpdate(kFmt, kW, kH, 4U, shadow, bigCur, plan);
  Require(plan.Mode == DirtyAtlasUpdateMode::FullRefresh && plan.DirtyRects.size() == 1U &&
              plan.DirtyRects[0] == (DirtyAtlasRect{0U, 0U, kW, kH}) &&
              plan.UpscaleScissorRects[0] == (DirtyAtlasRect{0U, 0U, 4096U, 4096U}),
          ">25% dirty tiles triggers clean single FullRefresh plan");

  // 3. Sub-tile raw block hashing determinism, parity with contiguous block hash,
  //    multi-frame animation matching, adjacent halo re-match, and blit rect mapping.
  std::vector<uint8_t> subAtlas(atlasBytes, 0x11U);
  std::vector<uint8_t> frame0Blocks(9U * kTileBytes, 0U);
  std::vector<uint8_t> frame3Blocks(9U * kTileBytes, 0U);
  for (size_t i = 0U; i < frame0Blocks.size(); ++i) {
    frame0Blocks[i] = static_cast<uint8_t>((i * 37U + 13U) & 0xFFU);
    frame3Blocks[i] = static_cast<uint8_t>((i * 53U + 97U) & 0xFFU);
  }
  auto writeCellBlocks = [&](uint16_t cx, uint16_t cy, std::span<const uint8_t> blocks) {
    size_t srcOff = 0U;
    for (uint32_t dy = 0U; dy < 3U; ++dy) {
      for (uint32_t dx = 0U; dx < 3U; ++dx) {
        const size_t dstOff =
            (static_cast<size_t>(cy / 8U + dy) * kTilesX + (cx / 8U + dx)) * kTileBytes;
        std::memcpy(subAtlas.data() + dstOff, blocks.data() + srcOff, kTileBytes);
        srcOff += kTileBytes;
      }
    }
  };
  writeCellBlocks(360U, 0U, frame0Blocks);
  const uint64_t h0Atlas = HashSubTileRawBlocks(subAtlas, kW, kH, kFmt, 360U, 0U, 24U, 24U);
  const uint64_t h0Contig = HashRawTileBlockBytes(frame0Blocks);
  const uint64_t h3Contig = HashRawTileBlockBytes(frame3Blocks);
  Require(h0Atlas != 0U && h0Atlas == h0Contig && h0Atlas != h3Contig,
          "HashSubTileRawBlocks matches HashRawTileBlockBytes deterministically and distinguishes frames");
  Require(HashSubTileRawBlocks(subAtlas, kW, kH, kFmt, 362U, 0U, 24U, 24U) == 0U &&
              HashSubTileRawBlocks(subAtlas, kW, kH, kFmt, 1008U, 0U, 24U, 24U) == 0U,
          "HashSubTileRawBlocks rejects misaligned or out-of-bounds cells");

  const std::array<DynamicAtlasSubTileReplacement, 2U> rules{{
      {kW, kH, kFmt, 360U, 0U, 24U, 24U, h0Contig, 32U, 512U, kFmt, 0x1122334455667788ULL, 0U, 0U, 24U, 24U},
      {kW, kH, kFmt, 360U, 0U, 24U, 24U, h3Contig, 32U, 512U, kFmt, 0x1122334455667788ULL, 0U, 72U, 24U, 24U},
  }};
  DynamicAtlasSubTileIndex index;
  index.Build(rules);
  Require(!index.Empty() && index.RuleCount() == 2U && index.HasRulesForAtlas(kW, kH, kFmt) &&
              !index.HasRulesForAtlas(512U, 512U, kFmt),
          "DynamicAtlasSubTileIndex indexes valid rules grouped by atlas shape");

  std::vector<const DynamicAtlasSubTileReplacement*> matches;
  // Unrelated dirty rect -> 0 matches.
  const std::array<DirtyAtlasRect, 1U> unrelatedRect{{DirtyAtlasRect{0U, 256U, 24U, 24U}}};
  index.MatchTouchedCells(kW, kH, kFmt, subAtlas, unrelatedRect, matches);
  Require(matches.empty(), "untouched sub-tile cells emit zero matches");

  // Adjacent dirty rect whose 2-texel halo touches (382..384) re-matches cell (360,0,24,24)!
  const std::array<DirtyAtlasRect, 1U> adjacentHalo{{DirtyAtlasRect{382U, 0U, 28U, 26U}}};
  index.MatchTouchedCells(kW, kH, kFmt, subAtlas, adjacentHalo, matches);
  Require(matches.size() == 1U && matches[0]->RawTileHash == h0Contig && matches[0]->PackSrcY == 0U,
          "adjacent 2-texel xBRZ halo overlap triggers clean sub-tile re-match for frame 0");

  // Swap cell to frame 3 -> matches rule 1 (PackSrcY == 72).
  writeCellBlocks(360U, 0U, frame3Blocks);
  const std::array<DirtyAtlasRect, 1U> cellTouch{{DirtyAtlasRect{358U, 0U, 28U, 26U}}};
  index.MatchTouchedCells(kW, kH, kFmt, subAtlas, cellTouch, matches);
  Require(matches.size() == 1U && matches[0]->RawTileHash == h3Contig && matches[0]->PackSrcY == 72U,
          "mutated animated cell switches cleanly to matching frame-3 sub-tile rule");

  // Blit rect mapping: 4x pack (128x2048) -> 4x docked (1:1 Nearest) and 2x handheld (Linear).
  SubTileBlitPlan blitDocked{};
  Require(ComputeSubTileBlitPlan(*matches[0], 128U, 2048U, 4U, 4096U, 4096U, blitDocked) &&
              blitDocked.SrcRect == (DirtyAtlasRect{0U, 288U, 96U, 96U}) &&
              blitDocked.DstRect == (DirtyAtlasRect{1440U, 0U, 96U, 96U}) && !blitDocked.UseLinearFilter,
          "4x pack -> 4x docked sub-tile blit maps 1:1 (96x96 Nearest at PackSrcY*4=288)");

  SubTileBlitPlan blitHandheld{};
  Require(ComputeSubTileBlitPlan(*matches[0], 128U, 2048U, 2U, 2048U, 2048U, blitHandheld) &&
              blitHandheld.SrcRect == (DirtyAtlasRect{0U, 288U, 96U, 96U}) &&
              blitHandheld.DstRect == (DirtyAtlasRect{720U, 0U, 48U, 48U}) && blitHandheld.UseLinearFilter,
          "4x pack -> 2x handheld sub-tile blit downscales smoothly with Linear filter (96x96 -> 48x48)");

  SubTileBlitPlan blitHalfPack{};
  Require(ComputeSubTileBlitPlan(*matches[0], 64U, 1024U, 4U, 4096U, 4096U, blitHalfPack) &&
              blitHalfPack.SrcRect == (DirtyAtlasRect{0U, 144U, 48U, 48U}) &&
              blitHalfPack.DstRect == (DirtyAtlasRect{1440U, 0U, 96U, 96U}) && blitHalfPack.UseLinearFilter,
          "2x downscaled pack -> 4x docked sub-tile blit scales cleanly (48x48 -> 96x96)");

  SubTileBlitPlan badBlit{};
  Require(!ComputeSubTileBlitPlan(*matches[0], 128U, 2048U, 4U, 1024U, 1024U, badBlit),
          "ComputeSubTileBlitPlan rejects destination rect exceeding target bounds");
}

void TestDirtyTileQuarantine1000FramesAndProgressiveBands() {
  using namespace Fast::Deko3d;

  // 1. Simulate 1,000 consecutive frames of a mutating 1024x1024 fmt=13 atlas
  //    with a legacy pack that has MayHaveAnyTexture(1024, 1024, 13) == true.
  //    Must enter dirty-tile cleanly on Frame 0 (zero 6-frame miss burn) and
  //    NEVER fall out of dirty-tile or wipe LastRawValid across f=300,301,600,601,900,901!
  {
    const PicaPackQuarantineKey qKey{0x18100000U, 1024U, 1024U, 13U};
    const PicaScaleForceDynamicKey dynKey{0x18100000U, 1024U, 1024U, 13U};
    const uint8_t wrapClamp = PicaScaleForceWrapFlags(PicaWrap::ClampToEdge, PicaWrap::ClampToEdge);
    constexpr uint64_t kAtlasBytes = 64ULL << 20;

    for (const bool hasSubTileRules : {false, true}) {
      PicaPackMissQuarantine quarantine{};
      PicaScaleForceDynamicSlotPool pool(kPicaScaleForceDynamicBudgetBytes);
      bool lastRawValid = false;
      uint32_t coldProbesExecuted = 0U;
      uint32_t fallbackFullPathCount = 0U;
      uint32_t fullAtlasRefreshesAfterFrame0 = 0U;
      uint32_t lastRawWipesAfterFrame0 = 0U;

      for (uint64_t f = 0U; f <= 1000U; ++f) {
        const uint64_t contentHash = 0xAA000000ULL + f;
        const bool hasActiveDirtySlot =
            pool.Slot(0U).Allocated && pool.Slot(0U).Key == dynKey && (lastRawValid || pool.Slot(0U).Rendered);

        DirtyTilePackGateContext ctx{};
        ctx.PackActive = true;
        ctx.PackIndexReady = true;
        ctx.PackHasIndexedTextures = true;
        ctx.PackMayHaveAnyTexture = true;
        ctx.PackModernOnly = false; // legacy pack present!
        ctx.QuarantineSkipsLookup = quarantine.ShouldSkipPackLookup(qKey, f);
        ctx.HasActiveDirtySlot = hasActiveDirtySlot;
        ctx.HasSubTileRules = hasSubTileRules;
        ctx.IsLargeUnmipmappedAtlas = true;
        ctx.AddrSeenMutating = (f > 0U);

        const DirtyTilePackGateDecision decision = PlanDirtyTileAtlasPackGate(ctx);
        if (f == 0U) {
          Require(decision == (hasSubTileRules ? DirtyTilePackGateDecision::EnterDirtyTileDirect
                                               : DirtyTilePackGateDecision::EnterDirtyTileWithColdProbe),
                  "Frame 0 of a large unmipmapped atlas enters dirty-tile immediately without 6-frame burn");
          if (decision == DirtyTilePackGateDecision::EnterDirtyTileWithColdProbe) {
            ++coldProbesExecuted;
            quarantine.QuarantineImmediate(qKey, contentHash, f);
          }
          const auto slotDec = pool.Acquire(dynKey, contentHash, 0U, wrapClamp, f, 4096U, 4096U, kAtlasBytes);
          Require(slotDec.Action == PicaScaleForceSlotAction::AllocateNew && slotDec.SlotIndex == 0U,
                  "Frame 0 allocates dynamic 4096x4096 slot cleanly");
          pool.CommitAllocation(0U, dynKey, contentHash, 0U, wrapClamp, f, 4096U, 4096U, kAtlasBytes);
          lastRawValid = true;
        } else {
          // Specifically verify quarantine re-probe boundaries f=300, 600, 900.
          if (decision == DirtyTilePackGateDecision::FallbackStandardPackPath) {
            ++fallbackFullPathCount;
            lastRawValid = false;
            ++lastRawWipesAfterFrame0;
            ++fullAtlasRefreshesAfterFrame0;
            continue;
          }
          Require(decision == DirtyTilePackGateDecision::EnterDirtyTileDirect,
                  "active dirty-tile dynamic atlas must NEVER leave dirty-tile across frames 1..1000 (incl. 300/600/900)");
          const auto slotDec = pool.Acquire(dynKey, contentHash, 0U, wrapClamp, f, 4096U, 4096U, kAtlasBytes);
          Require(slotDec.Action == PicaScaleForceSlotAction::ReuseInPlace && slotDec.SlotIndex == 0U && lastRawValid,
                  "mutating frames 1..1000 reuse slot in place with intact LastRawValid");
        }
      }
      Require(coldProbesExecuted == (hasSubTileRules ? 0U : 1U) && fallbackFullPathCount == 0U &&
                  fullAtlasRefreshesAfterFrame0 == 0U && lastRawWipesAfterFrame0 == 0U,
              "1000-frame dynamic atlas run performs at most 1 cold probe on Frame 0, zero fallbacks, zero wipes, and zero periodic full passes");
    }
  }

  // 2. Progressive band-sliced full-atlas refresh: exact coverage, zero gaps,
  //    zero out-of-bounds, sub-tile alignment per band, and return to NoOp.
  {
    Require(ComputeProgressiveAtlasBandCount(1024U, 1024U, 4U, /*docked=*/true) == 4U &&
                ComputeProgressiveAtlasBandCount(1024U, 1024U, 4U, /*docked=*/false) == 8U &&
                ComputeProgressiveAtlasBandCount(512U, 512U, 4U, /*docked=*/true) == 2U &&
                ComputeProgressiveAtlasBandCount(512U, 512U, 4U, /*docked=*/false) == 2U &&
                ComputeProgressiveAtlasBandCount(256U, 256U, 4U, /*docked=*/false) == 1U,
            "ComputeProgressiveAtlasBandCount slices 4096x4096 into 4 docked / 8 handheld bands and skips <2048x2048");

    for (const bool docked : {true, false}) {
      constexpr uint32_t kSrcW = 1024U;
      constexpr uint32_t kSrcH = 1024U;
      constexpr uint32_t kScale = 4U;
      constexpr uint32_t kDstW = kSrcW * kScale;
      constexpr uint32_t kDstH = kSrcH * kScale;
      const uint32_t expectedBands = docked ? 4U : 8U;

      // Place one sub-tile cell in every band to verify per-band sub-tile matching.
      constexpr uint8_t kFmt = 13U;
      const size_t atlasBytes = DirtyTileBaseLevelBytes(kFmt, kSrcW, kSrcH);
      std::vector<uint8_t> rawAtlas(atlasBytes, 0x33U);
      std::vector<DynamicAtlasSubTileReplacement> rules;
      const uint32_t bandSrcH = kSrcH / expectedBands;
      for (uint32_t b = 0U; b < expectedBands; ++b) {
        const uint16_t cy = static_cast<uint16_t>(b * bandSrcH + 8U);
        const uint64_t h = HashSubTileRawBlocks(rawAtlas, kSrcW, kSrcH, kFmt, 16U, cy, 16U, 16U);
        rules.push_back({kSrcW, kSrcH, kFmt, 16U, cy, 16U, 16U, h, 32U, 32U, kFmt, 0x5500ULL + b, 0U, 0U, 16U, 16U});
      }
      DynamicAtlasSubTileIndex subIdx;
      subIdx.Build(rules);
      std::vector<const DynamicAtlasSubTileReplacement*> matched;

      ProgressiveAtlasRefreshState prog{};
      const ProgressiveAtlasBand b0 = prog.Begin(kSrcW, kSrcH, kScale, docked, /*frame=*/100U);
      Require(b0.BandIndex == 0U && b0.BandCount == expectedBands && b0.NeedsSeedBlit &&
                  b0.SrcRect.X == 0U && b0.SrcRect.Y == 0U && b0.SrcRect.W == kSrcW &&
                  b0.DstRect.X == 0U && b0.DstRect.Y == 0U && b0.DstRect.W == kDstW && prog.Active(),
              "Band 0 requests 2D seed blit and keeps progressive state active");

      // Multiple draws on the SAME frame (100) must NOT advance a second band!
      ProgressiveAtlasBand dupBand{};
      Require(!prog.AdvanceBand(100U, dupBand),
              "multiple draws binding the atlas on the same frame advance at most one band");

      uint32_t coveredSrcY = b0.SrcRect.Y + b0.SrcRect.H;
      uint32_t coveredDstY = b0.DstRect.Y + b0.DstRect.H;
      uint32_t totalMatchedCells = 0U;
      const std::array<DirtyAtlasRect, 1U> b0Span{b0.SrcRect};
      subIdx.MatchTouchedCells(kSrcW, kSrcH, kFmt, rawAtlas, b0Span, matched);
      Require(matched.size() == 1U && matched[0]->CellY == 8U, "Band 0 matches exactly its own sub-tile cell");
      totalMatchedCells += static_cast<uint32_t>(matched.size());

      for (uint32_t k = 1U; k < expectedBands; ++k) {
        ProgressiveAtlasBand bk{};
        Require(prog.AdvanceBand(100U + k, bk), "subsequent frames advance the next horizontal band");
        Require(bk.BandIndex == k && bk.BandCount == expectedBands && !bk.NeedsSeedBlit &&
                    bk.SrcRect.X == 0U && bk.SrcRect.W == kSrcW && bk.SrcRect.Y == coveredSrcY &&
                    bk.DstRect.X == 0U && bk.DstRect.W == kDstW && bk.DstRect.Y == coveredDstY &&
                    bk.SrcRect.Y + bk.SrcRect.H <= kSrcH && bk.DstRect.Y + bk.DstRect.H <= kDstH,
                "each progressive band is contiguous with zero gaps, zero overlap, and zero out-of-bounds");
        coveredSrcY += bk.SrcRect.H;
        coveredDstY += bk.DstRect.H;
        const std::array<DirtyAtlasRect, 1U> bkSpan{bk.SrcRect};
        subIdx.MatchTouchedCells(kSrcW, kSrcH, kFmt, rawAtlas, bkSpan, matched);
        Require(matched.size() == 1U && matched[0]->CellY == static_cast<uint16_t>(k * bandSrcH + 8U),
                "each progressive band composites only overlapping sub-tile cells");
        totalMatchedCells += static_cast<uint32_t>(matched.size());
      }
      Require(!prog.Active() && coveredSrcY == kSrcH && coveredDstY == kDstH &&
                  totalMatchedCells == expectedBands,
              "progressive refresh finishes after N frames with 100% exact coverage and all sub-tiles composited");

      // Steady state after all bands finish returns to 0.00 ms NoOp when dirtyTiles == 0.
      ProgressiveAtlasBand extra{};
      Require(!prog.AdvanceBand(200U, extra), "completed progressive refresh stays idle");
      DirtyAtlasUpdatePlan steadyPlan;
      PlanDirtyTileAtlasUpdate(kFmt, kSrcW, kSrcH, kScale, rawAtlas, rawAtlas, steadyPlan);
      Require(steadyPlan.Mode == DirtyAtlasUpdateMode::NoOp && steadyPlan.DirtyTiles == 0U,
              "steady-state atlas with 0 dirty tiles returns to 0.00 ms NoOp after progressive bands complete");
    }

    // Small target (< 2048x2048) runs single-shot with no seed blit.
    ProgressiveAtlasRefreshState smallProg{};
    const ProgressiveAtlasBand single = smallProg.Begin(256U, 256U, 4U, false, 10U);
    Require(!smallProg.Active() && single.BandCount == 1U && !single.NeedsSeedBlit &&
                single.DstRect == (DirtyAtlasRect{0U, 0U, 1024U, 1024U}),
            "atlases below 2048x2048 execute single-shot without band slicing");
  }
}

void TestTransitionCurtainDrainState() {
  using namespace Fast::Deko3d;

  Require(kTransitionCurtainDrainPackResolvesPerFrame == 128U &&
              kTransitionCurtainDrainPackBytesPerFrame == (48ULL << 20) &&
              kTransitionCurtainDrainPackUploadBudgetNs == 8'000'000ULL,
          "black-curtain drain expands GPU replacement upload budget to 8 ms / 48 MiB / 128 resolves per 60 Hz frame");
  SetTexturePackActiveNow(true);
  SetPendingReplacementUploads(true);
  Require(TexturePackActiveNow() && HasPendingReplacementUploads(),
          "lock-free pack active & pending upload flags publish cleanly");
  SetTexturePackActiveNow(false);
  SetPendingReplacementUploads(false);
  Require(!TexturePackActiveNow() && !HasPendingReplacementUploads(),
          "lock-free pack active & pending upload flags clear cleanly");

  TransitionCurtainDrainState state{};

  // 1. Mid-gameplay pending loads WITHOUT a blackout transition must NEVER arm curtain!
  for (uint32_t f = 0U; f < 30U; ++f) {
    const auto r = state.Observe({
        .UpperBlackout = false,
        .StageOrModeChanged = false,
        .LoadingPhase = false,
        .PackActive = true,
        .PendingPackLoads = 25U,
        .PendingGpuUploads = true,
    });
    Require(!r.HoldBlackCurtain && !r.DrainBoostActive && r.CurtainAlpha == 0.0F && !state.Holding(),
            "mid-gameplay pending pack loads without blackout transition must never trigger black curtain");
  }

  // 2. Real blackout transition -> holds cleanly until pending == 0, then lifts immediately!
  for (uint32_t f = 0U; f < 4U; ++f) {
    const auto r = state.Observe({
        .UpperBlackout = true,
        .StageOrModeChanged = (f == 1U),
        .LoadingPhase = false,
        .PackActive = true,
        .PendingPackLoads = 10U,
        .PendingGpuUploads = false,
    });
    Require(!r.HoldBlackCurtain && r.DrainBoostActive && r.CurtainAlpha == 0.0F,
            "during guest blackout, drain boost runs without layering an extra curtain");
  }
  for (uint32_t f = 0U; f < 10U; ++f) {
    const auto r = state.Observe({
        .UpperBlackout = false,
        .StageOrModeChanged = false,
        .LoadingPhase = false,
        .PackActive = true,
        .PendingPackLoads = 10U - f,
        .PendingGpuUploads = true,
    });
    Require(r.HoldBlackCurtain && r.DrainBoostActive && r.CurtainAlpha == 1.0F && state.Holding(),
            "opening from blackout with pending pack loads holds solid black curtain at 60 Hz");
  }
  // Pending loads reach 0, but GPU uploads still draining for 1 frame -> stays black!
  {
    const auto r = state.Observe({
        .UpperBlackout = false,
        .StageOrModeChanged = false,
        .LoadingPhase = false,
        .PackActive = true,
        .PendingPackLoads = 0U,
        .PendingGpuUploads = true,
    });
    Require(r.HoldBlackCurtain && r.DrainBoostActive && r.CurtainAlpha == 1.0F && state.Holding(),
            "curtain stays black while decoded pack replacements finish final GPU upload frame");
  }
  // Pending loads == 0 AND GPU uploads == false -> releases IMMEDIATELY!
  {
    const auto r = state.Observe({
        .UpperBlackout = false,
        .StageOrModeChanged = false,
        .LoadingPhase = false,
        .PackActive = true,
        .PendingPackLoads = 0U,
        .PendingGpuUploads = false,
    });
    Require(!r.HoldBlackCurtain && !r.DrainBoostActive && !state.Holding() && r.CurtainAlpha < 1.0F,
            "curtain releases immediately on the exact frame pending reaches zero");
  }
  // Smooth reveal fade decays monotonically to 0.0.
  float prevAlpha = 1.0F;
  for (uint32_t f = 0U; f < TransitionCurtainDrainState::kLiftFadeFrames; ++f) {
    const auto r = state.Observe({.PackActive = true});
    Require(!r.HoldBlackCurtain && r.CurtainAlpha <= prevAlpha,
            "curtain lift fades out smoothly without re-arming");
    prevAlpha = r.CurtainAlpha;
  }
  Require(prevAlpha == 0.0F, "curtain lift completes cleanly at 0.0 alpha");

  // 3. Hard cap guarantees zero deadlock even if a pack load stalls forever.
  state.Reset();
  for (uint32_t f = 0U; f < 3U; ++f) {
    (void)state.Observe({.UpperBlackout = true, .PackActive = true, .PendingPackLoads = 5U});
  }
  uint32_t heldCount = 0U;
  for (uint32_t f = 0U; f < 60U; ++f) {
    const auto r = state.Observe({.UpperBlackout = false, .PackActive = true, .PendingPackLoads = 5U});
    if (r.HoldBlackCurtain) {
      ++heldCount;
    } else {
      break;
    }
  }
  Require(heldCount == TransitionCurtainDrainState::kDefaultMaxHoldFrames - 1U && !state.Holding(),
          "stalled pack load hard-caps at kDefaultMaxHoldFrames (36 frames / 600 ms) with zero deadlock");

  // 4. Actively draining large scene gets extended 45-frame (750 ms) cap, then hard-caps.
  state.Reset();
  for (uint32_t f = 0U; f < 3U; ++f) {
    (void)state.Observe({.UpperBlackout = true, .PackActive = true, .PendingPackLoads = 100U});
  }
  uint32_t extendedHeld = 0U;
  for (uint32_t f = 0U; f < 60U; ++f) {
    const auto r = state.Observe({.UpperBlackout = false, .PackActive = true, .PendingPackLoads = 100U - f});
    if (r.HoldBlackCurtain) {
      ++extendedHeld;
    } else {
      break;
    }
  }
  Require(extendedHeld == TransitionCurtainDrainState::kExtendedMaxHoldFrames - 1U && !state.Holding(),
          "actively draining burst caps cleanly at kExtendedMaxHoldFrames (45 frames / 750 ms)");

  // 5. Threshold must be strictly >= 0.99F so partially visible fade-in frames
  //    (e.g. 14/15 = 0.9333 or 44/45 = 0.976) are never treated as opaque blackouts.
  Require(TransitionCurtainDrainState::kBlackoutFadeAlphaThreshold >= 0.99F,
          "blackout threshold requires truly opaque black (>= 0.99F) and rejects partial fades");

  // 6. 15-frame fade-in with zero pending pack loads (1.0 -> 0.9333 -> 0.8667 -> ... -> 0.0):
  //    NEVER slams a 1-frame black curtain over an already-visible fade frame.
  state.Reset();
  for (uint32_t f = 0U; f < 10U; ++f) {
    const float fade = 1.0F;
    const auto r = state.Observe({
        .UpperBlackout = fade >= TransitionCurtainDrainState::kBlackoutFadeAlphaThreshold,
        .StageOrModeChanged = (f == 2U),
        .LoadingPhase = false,
        .PackActive = true,
        .PendingPackLoads = 0U,
        .PendingGpuUploads = false,
    });
    Require(!r.HoldBlackCurtain && !r.DrainBoostActive && r.CurtainAlpha == 0.0F && !state.Holding(),
            "opaque blackout with zero pending loads keeps curtain alpha at 0.0");
  }
  Require(state.PendingBlackoutExit(),
          "qualified opaque blackout arms PendingBlackoutExit before first visible frame");
  for (uint32_t step = 1U; step <= 15U; ++step) {
    const float fade = static_cast<float>(15U - step) / 15.0F; // 0.9333, 0.8667, ..., 0.0
    const bool upperBlackout = fade >= TransitionCurtainDrainState::kBlackoutFadeAlphaThreshold;
    Require(!upperBlackout, "15-frame fade-in step 1+ (<= 0.9333) must not count as opaque blackout");
    const auto r = state.Observe({
        .UpperBlackout = upperBlackout,
        .StageOrModeChanged = false,
        .LoadingPhase = false,
        .PackActive = true,
        .PendingPackLoads = 0U,
        .PendingGpuUploads = false,
    });
    Require(!r.HoldBlackCurtain && !r.DrainBoostActive && r.CurtainAlpha == 0.0F && !state.Holding(),
            "15-frame fade-in with zero pending loads must keep CurtainAlpha == 0.0 and HoldBlackCurtain == false on every frame");
  }
  Require(!state.PendingBlackoutExit(),
          "zero-pending fade-in clears PendingBlackoutExit immediately on frame 1");

  // 7. 45-frame fade-in with zero pending pack loads (1.0 -> 0.976 -> 0.955 -> 0.929 -> 0.907 -> ... -> 0.0):
  //    NEVER slams a 1-frame black curtain anywhere in the fade.
  state.Reset();
  for (uint32_t f = 0U; f < 10U; ++f) {
    const auto r = state.Observe({
        .UpperBlackout = true,
        .StageOrModeChanged = (f == 1U),
        .LoadingPhase = false,
        .PackActive = true,
        .PendingPackLoads = 0U,
        .PendingGpuUploads = false,
    });
    Require(!r.HoldBlackCurtain && r.CurtainAlpha == 0.0F,
            "blackout before 45-frame fade-in keeps CurtainAlpha == 0.0");
  }
  constexpr float kEarlySlowFadeSteps[] = {0.976F, 0.955F, 0.929F, 0.907F};
  for (const float fade : kEarlySlowFadeSteps) {
    const bool upperBlackout = fade >= TransitionCurtainDrainState::kBlackoutFadeAlphaThreshold;
    Require(!upperBlackout, "45-frame fade-in steps (0.976..0.907) must not count as opaque blackout");
    const auto r = state.Observe({
        .UpperBlackout = upperBlackout,
        .StageOrModeChanged = false,
        .LoadingPhase = false,
        .PackActive = true,
        .PendingPackLoads = 0U,
        .PendingGpuUploads = false,
    });
    Require(!r.HoldBlackCurtain && !r.DrainBoostActive && r.CurtainAlpha == 0.0F && !state.Holding(),
            "45-frame fade-in with zero pending loads must keep CurtainAlpha == 0.0 and HoldBlackCurtain == false on every frame");
  }
  for (uint32_t step = 5U; step <= 45U; ++step) {
    const float fade = static_cast<float>(45U - step) / 45.0F;
    const auto r = state.Observe({
        .UpperBlackout = fade >= TransitionCurtainDrainState::kBlackoutFadeAlphaThreshold,
        .StageOrModeChanged = false,
        .LoadingPhase = false,
        .PackActive = true,
        .PendingPackLoads = 0U,
        .PendingGpuUploads = false,
    });
    Require(!r.HoldBlackCurtain && !r.DrainBoostActive && r.CurtainAlpha == 0.0F && !state.Holding(),
            "remainder of 45-frame zero-pending fade-in must never trigger black curtain");
  }

  // 8. Heavy scene blackout transition: 10 opaque frames (fade=1.0) -> first
  //    non-opaque frame (fade=0.95) with pending pack loads for 12 frames ->
  //    anyPending becomes false -> seamless CurtainAlpha == 1.0F from the exact
  //    first non-opaque frame (zero partial bright flash!), then smooth lift 1.0 -> 0.0.
  state.Reset();
  for (uint32_t f = 0U; f < 10U; ++f) {
    const float fade = 1.0F;
    const auto r = state.Observe({
        .UpperBlackout = fade >= TransitionCurtainDrainState::kBlackoutFadeAlphaThreshold,
        .StageOrModeChanged = (f == 4U),
        .LoadingPhase = false,
        .PackActive = true,
        .PendingPackLoads = 0U,
        .PendingGpuUploads = false,
    });
    Require(!r.HoldBlackCurtain && r.CurtainAlpha == 0.0F && !state.Holding(),
            "10-frame opaque blackout accumulates qualified blackout before scene reveal");
  }
  Require(state.PendingBlackoutExit(),
          "10-frame opaque blackout has PendingBlackoutExit ready for frame 1 check");
  for (uint32_t f = 0U; f < 12U; ++f) {
    const float fade = (f == 0U) ? 0.95F : std::max(0.0F, 0.95F - static_cast<float>(f) * 0.08F);
    const bool upperBlackout = fade >= TransitionCurtainDrainState::kBlackoutFadeAlphaThreshold;
    Require(!upperBlackout, "first non-opaque frame at fade=0.95 must immediately exit UpperBlackout");
    const auto r = state.Observe({
        .UpperBlackout = upperBlackout,
        .StageOrModeChanged = false,
        .LoadingPhase = false,
        .PackActive = true,
        .PendingPackLoads = 12U - f,
        .PendingGpuUploads = true,
    });
    Require(r.HoldBlackCurtain && r.DrainBoostActive && r.CurtainAlpha == 1.0F && state.Holding(),
            "heavy scene blackout transition holds seamless CurtainAlpha == 1.0F from exact fade=0.95 frame until drained");
  }
  float heavyLiftPrev = 1.0F;
  {
    const auto r = state.Observe({
        .UpperBlackout = false,
        .StageOrModeChanged = false,
        .LoadingPhase = false,
        .PackActive = true,
        .PendingPackLoads = 0U,
        .PendingGpuUploads = false,
    });
    Require(!r.HoldBlackCurtain && !r.DrainBoostActive && !state.Holding() &&
                r.CurtainAlpha > 0.0F && r.CurtainAlpha < 1.0F,
            "heavy scene curtain begins smooth lift immediately when pending drops to zero");
    heavyLiftPrev = r.CurtainAlpha;
  }
  for (uint32_t f = 0U; f < TransitionCurtainDrainState::kLiftFadeFrames; ++f) {
    const auto r = state.Observe({.UpperBlackout = false, .PackActive = true});
    Require(!r.HoldBlackCurtain && !r.DrainBoostActive && r.CurtainAlpha <= heavyLiftPrev,
            "heavy scene curtain lift ramps monotonically from 1.0 to 0.0");
    heavyLiftPrev = r.CurtainAlpha;
  }
  Require(heavyLiftPrev == 0.0F, "heavy scene curtain lift finishes cleanly at 0.0");
}

void TestSuperWave3VisualParityAndShaderBytecodeAudit() {
  using namespace Fast::Deko3d;

  // 1. Exhaustive Maxwell GM20B DKSH bytecode audit for every regenerated scanout shader:
  //    valid magic & section bounds, 0 B per-warp scratch, exact 1 EXIT (0xE30),
  //    0 RET (0xE32), 0 TLD4S (top8 == 0xDF) / TLD4 (top12 == 0xC09).
  auto auditDksh = [](const uint8_t* dksh, size_t dkshLen, uint32_t expectedType, const char* label) {
    auto readU32 = [&](size_t off) noexcept -> uint32_t {
      uint32_t v = 0U;
      std::memcpy(&v, dksh + off, sizeof(v));
      return v;
    };
    Require(dkshLen >= 0x100U && readU32(0U) == 0x48534B44U, label);
    const uint32_t controlSz = readU32(8U);
    const uint32_t codeSz = readU32(12U);
    const uint32_t programsOff = readU32(16U);
    Require(controlSz + codeSz <= dkshLen && programsOff + 24U <= controlSz, label);
    const uint32_t progType = readU32(programsOff + 0U);
    const uint32_t constbuf1Off = readU32(programsOff + 12U);
    const uint32_t perWarpScratch = readU32(programsOff + 20U);
    Require(progType == expectedType && perWarpScratch == 0U, label);
    const size_t codeStart = static_cast<size_t>(controlSz) + 0x80U;
    const size_t codeEnd =
        constbuf1Off > 0x80U ? (static_cast<size_t>(controlSz) + constbuf1Off)
                             : (static_cast<size_t>(controlSz) + codeSz);
    Require(codeEnd > codeStart && codeEnd <= dkshLen, label);
    uint32_t exitCount = 0U;
    uint32_t retCount = 0U;
    uint32_t tld4Count = 0U;
    size_t wordIndex = 0U;
    for (size_t off = codeStart; off + 8U <= codeEnd; off += 8U, ++wordIndex) {
      if ((wordIndex % 4U) == 0U) {
        continue; // Maxwell SM53 scheduling control word
      }
      uint64_t insn = 0U;
      std::memcpy(&insn, dksh + off, sizeof(insn));
      const uint32_t top12 = static_cast<uint32_t>((insn >> 52U) & 0xFFFU);
      const uint32_t top8 = static_cast<uint32_t>((insn >> 56U) & 0xFFU);
      if (top12 == 0xE30U) {
        ++exitCount;
      } else if (top12 == 0xE32U) {
        ++retCount;
      } else if (top8 == 0xDFU || top12 == 0xC09U) {
        ++tld4Count;
      }
    }
    Require(exitCount == 1U && retCount == 0U && tld4Count == 0U, label);
  };

  auditDksh(kScanoutVertexDksh, sizeof(kScanoutVertexDksh), 0U,
            "kScanoutVertexDksh: 0 scratch, 1 EXIT, 0 RET, 0 TLD4S");
  auditDksh(kScanoutFragmentDksh, sizeof(kScanoutFragmentDksh), 1U,
            "kScanoutFragmentDksh: 0 scratch, 1 EXIT, 0 RET, 0 TLD4S");
  auditDksh(kScanoutFxaaFragmentDksh, sizeof(kScanoutFxaaFragmentDksh), 1U,
            "kScanoutFxaaFragmentDksh: 0 scratch, 1 EXIT, 0 RET, 0 TLD4S");
  auditDksh(kDepthOnlyFragmentDksh, sizeof(kDepthOnlyFragmentDksh), 1U,
            "kDepthOnlyFragmentDksh: 0 scratch, 1 EXIT, 0 RET, 0 TLD4S");
  auditDksh(kScanoutRoundFragmentDksh, sizeof(kScanoutRoundFragmentDksh), 1U,
            "kScanoutRoundFragmentDksh: 0 scratch, 1 EXIT, 0 RET, 0 TLD4S");
  auditDksh(kScanoutPostFragmentDksh, sizeof(kScanoutPostFragmentDksh), 1U,
            "kScanoutPostFragmentDksh: 0 scratch, 1 EXIT, 0 RET, 0 TLD4S");
  auditDksh(kScanoutAoFragmentDksh, sizeof(kScanoutAoFragmentDksh), 1U,
            "kScanoutAoFragmentDksh: 0 scratch, 1 EXIT, 0 RET, 0 TLD4S");
  auditDksh(kScanoutBloomDownFragmentDksh, sizeof(kScanoutBloomDownFragmentDksh), 1U,
            "kScanoutBloomDownFragmentDksh: 0 scratch, 1 EXIT, 0 RET, 0 TLD4S");
  auditDksh(kScanoutBloomBlurFragmentDksh, sizeof(kScanoutBloomBlurFragmentDksh), 1U,
            "kScanoutBloomBlurFragmentDksh: 0 scratch, 1 EXIT, 0 RET, 0 TLD4S");
  auditDksh(kScanoutXbrzFreescaleFragmentDksh, sizeof(kScanoutXbrzFreescaleFragmentDksh), 1U,
            "kScanoutXbrzFreescaleFragmentDksh: 0 scratch, 1 EXIT, 0 RET, 0 TLD4S");
  auditDksh(kScanoutDepthResolveFragmentDksh, sizeof(kScanoutDepthResolveFragmentDksh), 1U,
            "kScanoutDepthResolveFragmentDksh: 0 scratch, 1 EXIT, 0 RET, 0 TLD4S");

  // 2. New post_tune keys default to 0.0F, parse cleanly, reject invalid ranges,
  //    and round-trip through FormatPicaPostTuning -> ParsePicaPostTuning.
  const PicaPostTuning def = ParsePicaPostTuning("");
  Require(def.GiContrast == 0.0F && def.AoShine == 0.0F && def.BloomAdapt == 0.0F &&
              def.BloomWide == 0.0F && def.CasFarFade == 0.0F,
          "Super-Wave 3 post_tune keys default to 0.0F for 100% backward compatibility");
  const PicaPostTuning sw3 = ParsePicaPostTuning(
      "gicon=0.25 aoshine=0.3 bloomadapt=1.0 bloomwide=0.4 casfar=0.5 bloomth=0.28");
  Require(std::fabs(sw3.GiContrast - 0.25F) < 1e-6F && std::fabs(sw3.AoShine - 0.30F) < 1e-6F &&
              std::fabs(sw3.BloomAdapt - 1.0F) < 1e-6F && std::fabs(sw3.BloomWide - 0.40F) < 1e-6F &&
              std::fabs(sw3.CasFarFade - 0.50F) < 1e-6F && std::fabs(sw3.BloomThreshold - 0.28F) < 1e-6F,
          "Super-Wave 3 post_tune keys parse accurately");
  const PicaPostTuning sw3Bad = ParsePicaPostTuning(
      "gicon=-0.2 gicon=3.0 aoshine=-1 aoshine=2.5 bloomadapt=1.5 bloomwide=2.0 casfar=1.2");
  Require(sw3Bad.GiContrast == 0.0F && sw3Bad.AoShine == 0.0F && sw3Bad.BloomAdapt == 0.0F &&
              sw3Bad.BloomWide == 0.0F && sw3Bad.CasFarFade == 0.0F,
          "out-of-range Super-Wave 3 post_tune keys are ignored");
  const std::string formatted = FormatPicaPostTuning(sw3);
  const PicaPostTuning rt = ParsePicaPostTuning(formatted);
  Require(std::fabs(rt.Exposure - sw3.Exposure) < 1e-3F && std::fabs(rt.Gamma - sw3.Gamma) < 1e-3F &&
              std::fabs(rt.GiContrast - sw3.GiContrast) < 1e-4F &&
              std::fabs(rt.AoShine - sw3.AoShine) < 1e-4F &&
              std::fabs(rt.BloomAdapt - sw3.BloomAdapt) < 1e-4F &&
              std::fabs(rt.BloomWide - sw3.BloomWide) < 1e-4F &&
              std::fabs(rt.CasFarFade - sw3.CasFarFade) < 1e-4F &&
              std::fabs(rt.BloomThreshold - sw3.BloomThreshold) < 1e-4F,
          "FormatPicaPostTuning round-trips every key cleanly through ParsePicaPostTuning");

  // 3. Glamayre multiplicative colored GI + adaptive local contrast (gicon):
  //    pure black stays exact (0,0,0), dark crevices deepen instead of lifting 2x,
  //    and lit surfaces pick up warm colored bounce tint.
  {
    const auto black = PicaPostApplyGlamayreGi({0.0F, 0.0F, 0.0F}, {0.8F, 0.5F, 0.1F, 0.35F},
                                               0.5F, 0.5F, 0.10F, 0.25F);
    Require(black[0] == 0.0F && black[1] == 0.0F && black[2] == 0.0F,
            "Glamayre GI preserves pure black (0,0,0) with zero additive haze lift");
    const auto shadow = PicaPostApplyGlamayreGi({0.04F, 0.05F, 0.04F}, {0.3F, 0.25F, 0.2F, 0.25F},
                                                0.5F, 0.5F, 0.10F, 0.25F);
    Require(shadow[1] <= 0.052F,
            "Glamayre GI with gicon=0.25 keeps dark shadows deep instead of 2x gray fog lift");
    const auto warmLit = PicaPostApplyGlamayreGi({0.40F, 0.40F, 0.40F}, {0.90F, 0.45F, 0.09F, 0.35F},
                                                 0.5F, 0.6F, 0.10F, 0.25F);
    Require(warmLit[0] > warmLit[1] && warmLit[1] > warmLit[2] && warmLit[0] > 0.42F,
            "Glamayre GI imparts warm colored bounce hue onto lit surfaces");
    Require(PicaPostNeedsBloomImage(ParsePicaPostTuning("bloom=0 gi=0 gicon=0.25")) &&
                !PicaPostNeedsBloomImage(ParsePicaPostTuning("bloom=0 gi=0 gicon=0")),
            "PicaPostNeedsBloomImage activates when gicon > 0 even with bloom=0 gi=0");
  }

  // 4. Convex AO Shine (aoshine): flat planes and concave corners give 0, smooth
  //    convex ridges give >0.9, silhouette depth cliffs give 0 (zero bright halo).
  {
    const auto zw = [](float z) { return 1.0F - 1.0F / z; };
    const float gain = 100.0F;
    const float maxRel = 0.08F;
    const float dPlane = 0.9F;
    Require(PicaAoPairConvexity(dPlane, dPlane - 0.003F, dPlane + 0.003F, 1.0F, 1.0F, gain, maxRel, 0.03F) == 0.0F,
            "AO shine: sloped planes produce zero convex shine");
    const float dNear = zw(10.0F);
    const float dFar = zw(10.1F);
    Require(PicaAoPairConvexity(dFar, dNear, dNear, 1.0F, 1.0F, gain, maxRel, 0.03F) == 0.0F,
            "AO shine: concave crevices produce zero convex shine");
    const float ridge = PicaAoPairConvexity(dNear, dFar, dFar, 1.0F, 1.0F, gain, maxRel, 0.03F);
    Require(ridge > 0.9F && ridge <= 1.0F, "AO shine: smooth convex ridge produces strong exposure");
    // Foreground edge next to 5% deeper background drop -> rejected by aoasym=0.03 (zero halo).
    const float silhouette = PicaAoPairConvexity(zw(10.0F), zw(10.5F), zw(10.0F), 1.0F, 1.0F, gain, maxRel, 0.03F);
    Require(silhouette == 0.0F, "AO shine: one-sided silhouette step drops cleanly with zero halo");

    const auto plan = PlanPicaHalfResAo(1080U, 1920U, 1080U, 1920U);
    const auto aoPassOff = BuildPicaAoPassParams(true, plan, 1080U, 1920U, def, 0.005F, 0.003F);
    const auto aoPassOn = BuildPicaAoPassParams(true, plan, 1080U, 1920U, sw3, 0.005F, 0.003F);
    Require(aoPassOff.ComputeConvex == 0.0F && aoPassOn.ComputeConvex == 1.0F,
            "BuildPicaAoPassParams gates convex exposure ALU cleanly on aoshine > 0");
    // aoshine works even when ao=0.
    const auto shineOnly = ParsePicaPostTuning("ao=0 aoshine=0.35");
    auto post = BuildPicaScanoutPostParams(PicaScanoutUvParams{}, false, true, true, shineOnly);
    EnablePicaScanoutPostAo(post, shineOnly, 0.005F, 0.003F);
    SetPicaScanoutPostHalfResAo(post, plan, shineOnly);
    Require(post.AoStrength == 0.0F && std::fabs(post.AoShine - 0.35F) < 1e-6F &&
                post.AoStepU == 540.0F && post.AoStepV == 960.0F,
            "aoshine enables half-res bilateral upsample cleanly even when ao=0");
  }

  // 5. PD80 scene-adaptive bloom (bloomadapt) + 1/16 wide atmospheric halo (bloomwide).
  {
    const auto darkAdapt = ComputePicaBloomAdaptiveParams(0.28F, 0.12F, 1.0F);
    const auto sunnyAdapt = ComputePicaBloomAdaptiveParams(0.28F, 0.58F, 1.0F);
    const auto fixedOff = ComputePicaBloomAdaptiveParams(0.28F, 0.58F, 0.0F);
    Require(std::fabs(darkAdapt.Threshold - 0.28F) < 1e-5F && darkAdapt.Gain > 1.6F &&
                std::fabs(sunnyAdapt.Threshold - 0.5336F) < 1e-3F && sunnyAdapt.Gain < darkAdapt.Gain &&
                std::fabs(fixedOff.Threshold - 0.28F) < 1e-5F,
            "PD80 bloomadapt keeps dark cave glow threshold at 0.28 while lifting sunny scenes to ~0.53");

    const PicaBloomPlan full = PlanPicaBloom(1080U, 1920U, 1080U, 1920U);
    const PicaBloomPlan drs = PlanPicaBloom(720U, 1280U, 1080U, 1920U);
    Require(kPicaBloomWideImageCount == 2U &&
                full.WideAllocWidth == (full.AllocWidth + 1U) / 2U &&
                full.WideAllocHeight == (full.AllocHeight + 1U) / 2U &&
                drs.WideAllocWidth == full.WideAllocWidth &&
                drs.WideAllocHeight == full.WideAllocHeight &&
                drs.WideWidth < full.WideWidth && full.WideSigmaU > full.SigmaU,
            "1/16 wide bloom plan keeps WideAlloc invariant across DRS steps with wider halo sigma");

    const auto uv = PlanPicaScanoutUv(true, 1080U, 1920U, 1080U, 1920U);
    const auto p0 = BuildPicaBloomPassParams(uv, true, full, 0, sw3);
    const auto p3 = BuildPicaBloomPassParams(uv, true, full, 3, sw3);
    const auto p4 = BuildPicaBloomPassParams(uv, true, full, 4, sw3);
    const auto p5 = BuildPicaBloomPassParams(uv, true, full, 5, sw3);
    Require(p0.BloomAdapt == 1.0F &&
                std::fabs(p3.StepU - 2.0F / static_cast<float>(full.AllocWidth)) < 1e-6F &&
                p3.StepV == 0.0F && p3.PassLoopCount >= 4.0F &&
                p4.StepU == 0.0F &&
                std::fabs(p4.StepV - 1.0F / static_cast<float>(full.WideAllocHeight)) < 1e-6F &&
                p5.PassLoopCount == 0.0F && p5.BlurCenterWeight == 1.0F &&
                p5.StepU == 0.0F && p5.StepV == 0.0F,
            "BuildPicaBloomPassParams builds exact 1/16 wide halo H/V blur and single-tap composite params");
  }

  // 6. Depth-attenuated CAS (casfar): off at scanout (no depth), 100% foreground,
  //    smoothly reduced by casfar on distant background.
  {
    auto post = BuildPicaScanoutPostParams(PicaScanoutUvParams{}, false, true, true, sw3);
    Require(post.CasFarFade == 0.0F && post.AoShine == 0.0F,
            "BuildPicaScanoutPostParams leaves depth-dependent casfar/aoshine off until depth is bound");
    EnablePicaScanoutPostDepthCas(post, sw3);
    Require(std::fabs(post.CasFarFade - 0.50F) < 1e-6F &&
                std::fabs(post.CasFarRef - kPicaAoFarFade) < 1e-6F &&
                post.AoPivot == 1.0F && post.AoSign == 1.0F,
            "EnablePicaScanoutPostDepthCas wires casfar and depth reference when scene depth is bound");
    const float fgScale = PicaCasFarScale(1.0F - 0.030F, 1.0F, 1.0F, 0.50F, 0.010F);
    const float midScale = PicaCasFarScale(1.0F - 0.007F, 1.0F, 1.0F, 0.50F, 0.010F);
    const float farScale = PicaCasFarScale(1.0F - 0.0015F, 1.0F, 1.0F, 0.50F, 0.010F);
    Require(fgScale == 1.0F && midScale > 0.65F && midScale < 0.90F &&
                std::fabs(farScale - 0.50F) < 1e-5F,
            "PicaCasFarScale keeps foreground 100% sharp while attenuating distant background by casfar");
    auto wbufPost = BuildPicaScanoutPostParams(PicaScanoutUvParams{}, false, true, true,
                                               ParsePicaPostTuning("casfar=0.5 aodepth=2"));
    EnablePicaScanoutPostDepthCas(wbufPost, ParsePicaPostTuning("casfar=0.5 aodepth=2"));
    Require(wbufPost.CasFarFade == 0.0F, "casfar stays disabled for w-buffer depth mode");
  }

  // 7. ComputeAzaharStreamMaxDim & ShouldDownscaleForSwitchByteCap policy verification.
  {
    using namespace Sm3dl::Renderer;
    const auto uiFontLimits = ResolveSwitchTexturePackLimits(true, 1024U, 1024U, 0U);
    Require(ComputeAzaharStreamMaxDim(uiFontLimits, true, 1024U, 1024U) == 4096U &&
                !ShouldDownscaleForSwitchByteCap(4096U, 4096U, 1U, true, 1024U, 1024U, uiFontLimits) &&
                ShouldDownscaleForSwitchByteCap(4096U, 4096U, 4U, true, 1024U, 1024U, uiFontLimits) &&
                !ShouldDownscaleForSwitchByteCap(2048U, 2048U, 4U, true, 1024U, 1024U, uiFontLimits),
            "Switch stream ceiling keeps 4096x4096 R8Alpha UI fonts (16 MiB) while capping 4096 RGBA8 to 2048 (16 MiB)");
    const auto ui512Limits = ResolveSwitchTexturePackLimits(true, 512U, 512U, 0U);
    Require(ComputeAzaharStreamMaxDim(ui512Limits, true, 512U, 512U) == 2048U,
            "512x512 UI streams directly at 2048px (4x native)");
    const auto world2kLimits = ResolveSwitchTexturePackLimits(false, 256U, 256U, 2048U);
    Require(ComputeAzaharStreamMaxDim(world2kLimits, false, 256U, 256U) == 2048U &&
                !ShouldDownscaleForSwitchByteCap(2048U, 2048U, 4U, false, 256U, 256U, world2kLimits),
            "hd_texture_max_dim=2048 preserves full 2048x2048 RGBA8 world textures without halving to 1024");
  }
}

void TestDeko3dHardwareMsaaPolicyAndStateMachine() {
  using namespace Fast::Deko3d;

  // 1. config/deko3d_msaa parser + TitleHooks default fallback (0/1/2/4/8/9).
  Require(ParseDeko3dMsaaConfig(0U, false, "") == kDeko3dMsaaModeOff &&
              ParseDeko3dMsaaConfig(1U, false, "") == kDeko3dMsaaModeAuto &&
              ParseDeko3dMsaaConfig(2U, false, "") == kDeko3dMsaaMode2x &&
              ParseDeko3dMsaaConfig(4U, false, "") == kDeko3dMsaaMode4x &&
              ParseDeko3dMsaaConfig(8U, false, "") == kDeko3dMsaaMode8x &&
              ParseDeko3dMsaaConfig(9U, false, "") == kDeko3dMsaaModeAutoUltra &&
              ParseDeko3dMsaaConfig(99U, false, "") == kDeko3dMsaaModeOff,
          "ParseDeko3dMsaaConfig falls back to sanitized title default when config file is absent");
  Require(ParseDeko3dMsaaConfig(0U, true, "") == kDeko3dMsaaModeAuto &&
              ParseDeko3dMsaaConfig(4U, true, "0\n") == kDeko3dMsaaModeOff &&
              ParseDeko3dMsaaConfig(4U, true, " off \r\n") == kDeko3dMsaaModeOff &&
              ParseDeko3dMsaaConfig(4U, true, "1x") == kDeko3dMsaaModeOff &&
              ParseDeko3dMsaaConfig(0U, true, "1") == kDeko3dMsaaModeAuto &&
              ParseDeko3dMsaaConfig(0U, true, "AUTO\n") == kDeko3dMsaaModeAuto &&
              ParseDeko3dMsaaConfig(0U, true, "2") == kDeko3dMsaaMode2x &&
              ParseDeko3dMsaaConfig(0U, true, "2X") == kDeko3dMsaaMode2x &&
              ParseDeko3dMsaaConfig(0U, true, "4") == kDeko3dMsaaMode4x &&
              ParseDeko3dMsaaConfig(0U, true, " 4x ") == kDeko3dMsaaMode4x &&
              ParseDeko3dMsaaConfig(0U, true, "8") == kDeko3dMsaaMode8x &&
              ParseDeko3dMsaaConfig(0U, true, " 8X ") == kDeko3dMsaaMode8x &&
              ParseDeko3dMsaaConfig(0U, true, "9") == kDeko3dMsaaModeAutoUltra &&
              ParseDeko3dMsaaConfig(0U, true, "ultra") == kDeko3dMsaaModeAutoUltra &&
              ParseDeko3dMsaaConfig(0U, true, "auto-ultra") == kDeko3dMsaaModeAutoUltra &&
              ParseDeko3dMsaaConfig(0U, true, "AUTO_ULTRA\n") == kDeko3dMsaaModeAutoUltra &&
              ParseDeko3dMsaaConfig(2U, true, "invalid") == kDeko3dMsaaMode2x,
          "ParseDeko3dMsaaConfig parses off/auto/2x/4x/8x/auto-ultra tokens case-insensitively");

  // 2. ResolveDeko3dMsaaSamples: off, auto (4x/2x), explicit 2x/4x/8x, auto-ultra (8x/4x),
  //    and stays active when depthSamplingNeeded == true (unlocked by 2DMS -> 2D depth resolve).
  Require(ResolveDeko3dMsaaSamples(kDeko3dMsaaModeOff, true, false) == 0U &&
              ResolveDeko3dMsaaSamples(kDeko3dMsaaModeOff, false, false) == 0U &&
              ResolveDeko3dMsaaSamples(kDeko3dMsaaModeAuto, true, false) == 4U &&
              ResolveDeko3dMsaaSamples(kDeko3dMsaaModeAuto, false, false) == 2U &&
              ResolveDeko3dMsaaSamples(kDeko3dMsaaMode2x, true, false) == 2U &&
              ResolveDeko3dMsaaSamples(kDeko3dMsaaMode2x, false, false) == 2U &&
              ResolveDeko3dMsaaSamples(kDeko3dMsaaMode4x, true, false) == 4U &&
              ResolveDeko3dMsaaSamples(kDeko3dMsaaMode4x, false, false) == 4U &&
              ResolveDeko3dMsaaSamples(kDeko3dMsaaMode8x, true, false) == 8U &&
              ResolveDeko3dMsaaSamples(kDeko3dMsaaMode8x, false, false) == 8U &&
              ResolveDeko3dMsaaSamples(kDeko3dMsaaModeAutoUltra, true, false) == 8U &&
              ResolveDeko3dMsaaSamples(kDeko3dMsaaModeAutoUltra, false, false) == 4U &&
              ResolveDeko3dMsaaSamples(kDeko3dMsaaModeAuto, true, true) == 4U &&
              ResolveDeko3dMsaaSamples(kDeko3dMsaaModeAuto, false, true) == 2U &&
              ResolveDeko3dMsaaSamples(kDeko3dMsaaMode4x, true, true) == 4U &&
              ResolveDeko3dMsaaSamples(kDeko3dMsaaMode8x, true, true) == 8U &&
              ResolveDeko3dMsaaSamples(kDeko3dMsaaModeAutoUltra, true, true) == 8U &&
              ResolveDeko3dMsaaSamples(kDeko3dMsaaModeAutoUltra, false, true) == 4U &&
              ResolveDeko3dMsaaSamples(kDeko3dMsaaMode2x, false, true) == 2U,
          "ResolveDeko3dMsaaSamples resolves 2x/4x/8x/auto-ultra cleanly with or without depth sampling");

  // 3. MSAA target eligibility: primary top-screen targets only (Height > 320, Width >= 240);
  //    offscreen RTTs, shadow maps, lower screen, secondary lower screen, and dynamic atlases stay 1x.
  Require(IsPicaTargetMsaaEligible(240U, 400U, 240U, 400U, false) &&
              IsPicaTargetMsaaEligible(256U, 416U, 240U, 400U, false) &&
              IsPicaTargetMsaaEligible(256U, 400U, 240U, 400U, false) &&
              IsPicaTargetMsaaEligible(240U, 416U, 240U, 400U, false) &&
              IsPicaTargetMsaaEligible(512U, 400U, 512U, 400U, false) &&
              !IsPicaTargetMsaaEligible(240U, 320U, 240U, 400U, false) &&
              !IsPicaTargetMsaaEligible(256U, 320U, 240U, 400U, false) &&
              !IsPicaTargetMsaaEligible(240U, 400U, 240U, 400U, true) &&
              !IsPicaTargetMsaaEligible(64U, 64U, 240U, 400U, false) &&
              !IsPicaTargetMsaaEligible(128U, 128U, 240U, 400U, false) &&
              !IsPicaTargetMsaaEligible(256U, 256U, 240U, 400U, false) &&
              !IsPicaTargetMsaaEligible(512U, 512U, 240U, 400U, false) &&
              !IsPicaTargetMsaaEligible(1024U, 1024U, 240U, 400U, false),
          "IsPicaTargetMsaaEligible restricts MSAA strictly to primary top-screen targets");

  // 4. MSAA resolve state machine: dirty on colour writes, resolves once, clears dirty,
  //    exits MSAA before 2D HUD draws, preserves MSAA across mid-scene copy resolves,
  //    and re-arms on next frame / colour clear.
  {
    PicaTargetMsaaState st{4U, true, false};
    Require(!PicaTargetMsaaNeedsResolve(st), "fresh MSAA target does not need resolve before writes");
    PicaTargetMsaaNoteClearOrDraw(st, false);
    Require(!PicaTargetMsaaNeedsResolve(st), "depth-only/colorMask=0 draw does not mark MSAA colour dirty");
    PicaTargetMsaaNoteClearOrDraw(st, true);
    Require(PicaTargetMsaaNeedsResolve(st), "colour draw into active MSAA target marks ColorDirty");
    // Mid-scene copy resolve keeps MSAA active for subsequent 3D draws.
    Require(PicaTargetMsaaConsumeResolve(st, /*exitMsaaAfterResolve=*/false) &&
                !st.ColorDirty && st.Active,
            "mid-scene MSAA resolve consumes dirty flag once while keeping MSAA active");
    Require(!PicaTargetMsaaConsumeResolve(st, /*exitMsaaAfterResolve=*/false),
            "repeated resolve without intervening writes is a no-op");
    PicaTargetMsaaNoteClearOrDraw(st, true);
    // HUD-split resolve exits MSAA so post-grade/CAS and 2D HUD run on 1x Color.
    Require(PicaTargetMsaaConsumeResolve(st, /*exitMsaaAfterResolve=*/true) &&
                !st.ColorDirty && !st.Active,
            "HUD-split MSAA resolve consumes dirty flag once and exits MSAA for 1x 2D HUD");
    PicaTargetMsaaNoteClearOrDraw(st, true);
    Require(!st.ColorDirty && !PicaTargetMsaaNeedsResolve(st),
            "post-resolve 1x 2D HUD draws do not re-dirty MSAA");
    PicaTargetMsaaRearm(st);
    Require(st.Active && !st.ColorDirty, "Rearm re-enables MSAA cleanly for next frame or clear");
  }

  // 5. FXAA is bypassed on MSAA-resolved targets (2x/4x/8x) while preserving
  //    post-grade / CAS, and pure edge-only silhouette post-AA (edgeaa, subpix=0)
  //    activates strictly on MSAA targets when configured.
  Require(!PicaPostFxaaActiveForTarget(true, true, 0.20F, 4.5F, 4.5F, 8U) &&
              !PicaPostFxaaActiveForTarget(true, true, 0.20F, 4.5F, 4.5F, 4U) &&
              !PicaPostFxaaActiveForTarget(true, true, 0.0F, 3.0F, 3.0F, 2U) &&
              !PicaPostFxaaActiveForTarget(true, false, 0.0F, 4.5F, 4.5F, 4U) &&
              PicaPostFxaaActiveForTarget(true, true, 0.20F, 4.5F, 4.5F, 1U) &&
              !PicaPostFxaaActiveForTarget(false, true, 0.20F, 4.5F, 4.5F, 1U),
          "PicaPostFxaaActiveForTarget disables FXAA on 2x/4x/8x MSAA targets while preserving 1x behavior");
  {
    const PicaPostTuning defEdge = ParsePicaPostTuning("");
    Require(defEdge.EdgeAa == 0.0F, "edgeaa defaults to 0.0F");
    const PicaPostTuning parsedEdge = ParsePicaPostTuning("edgeaa=0.85 cas=0.0");
    Require(std::fabs(parsedEdge.EdgeAa - 0.85F) < 1e-6F, "edgeaa parses valid [0, 1] strength");
    const PicaPostTuning badEdge = ParsePicaPostTuning("edgeaa=-0.1 edgeaa=1.5");
    Require(badEdge.EdgeAa == 0.0F, "edgeaa ignores out-of-range values");
    const std::string fmtEdge = FormatPicaPostTuning(parsedEdge);
    Require(fmtEdge.find("edgeaa=") != std::string::npos &&
                std::fabs(ParsePicaPostTuning(fmtEdge).EdgeAa - 0.85F) < 1e-4F,
            "FormatPicaPostTuning round-trips edgeaa cleanly");
    Require(FormatPicaPostTuning(defEdge).find("edgeaa=") == std::string::npos,
            "FormatPicaPostTuning omits default zero edgeaa");

    const PicaScanoutUvParams uv =
        PlanPicaScanoutUv(false, 1080U, 1920U, 1080U, 1920U, 0U, 0U, 0U, 0U, 0U, 0U);
    PicaScanoutPostParams msaaPost = BuildPicaScanoutPostParams(uv, false, false, false, parsedEdge);
    EnablePicaScanoutPostEdgeAa(msaaPost, parsedEdge, 4U);
    Require(msaaPost.Fxaa == 0.0F && std::fabs(msaaPost.EdgeAa - 0.85F) < 1e-6F,
            "EnablePicaScanoutPostEdgeAa activates edgeaa on MSAA targets when full FXAA is disabled");

    PicaScanoutPostParams oneXPost = BuildPicaScanoutPostParams(uv, false, false, false, parsedEdge);
    EnablePicaScanoutPostEdgeAa(oneXPost, parsedEdge, 1U);
    Require(oneXPost.Fxaa == 0.0F && oneXPost.EdgeAa == 0.0F,
            "EnablePicaScanoutPostEdgeAa stays zero on 1x targets");

    PicaScanoutPostParams fxaaPost = BuildPicaScanoutPostParams(uv, true, false, false, parsedEdge);
    EnablePicaScanoutPostEdgeAa(fxaaPost, parsedEdge, 4U);
    Require(fxaaPost.Fxaa == 1.0F && fxaaPost.EdgeAa == 0.0F,
            "EnablePicaScanoutPostEdgeAa stays zero when full FXAA is already enabled");
  }

  // 6. Atomic TitleHooks default MSAA storage defaults to 0 (off) and round-trips cleanly.
  Require(DefaultDeko3dMsaaMode() == 0U, "DefaultDeko3dMsaaMode defaults to 0 (off)");
  SetDefaultDeko3dMsaaMode(kDeko3dMsaaModeAutoUltra);
  Require(DefaultDeko3dMsaaMode() == kDeko3dMsaaModeAutoUltra, "SetDefaultDeko3dMsaaMode stores auto-ultra (9)");
  SetDefaultDeko3dMsaaMode(kDeko3dMsaaMode8x);
  Require(DefaultDeko3dMsaaMode() == kDeko3dMsaaMode8x, "SetDefaultDeko3dMsaaMode stores 8x");
  SetDefaultDeko3dMsaaMode(kDeko3dMsaaModeAuto);
  Require(DefaultDeko3dMsaaMode() == kDeko3dMsaaModeAuto, "SetDefaultDeko3dMsaaMode stores opt-in mode");
  SetDefaultDeko3dMsaaMode(0U);
}

void TestPass2HardwareHitchKillersAndZeroLossPost() {
  using namespace Fast::Deko3d;

  // Fix 1: Hidden SecondaryLowerScreen must never run post-FX / fxaa alt class
  // and must stay capped <= 2.0x when !Present instead of bouncing to 4.5x.
  Require(PicaDrawNeedsFxaaClass(false, false, 0x0FU, 240U, 400U, false, false, false, true, false),
          "primary 3D target with post-FX enabled uses fxaa alt class");
  Require(!PicaDrawNeedsFxaaClass(true, false, 0x0FU, 240U, 320U, false, false, false, true, false),
          "SecondaryLowerScreen never triggers post-FX / fxaa alt class");
  Require(!PicaDrawNeedsFxaaClass(false, true, 0x0FU, 240U, 400U, false, false, false, true, false),
          "depth-only draw does not trigger fxaa alt class");
  Require(PicaTransferNeedsNoHudPostPass(true, false, true, false, true, true),
          "primary 3D transfer with no HUD still runs no-HUD post-FX pass");
  Require(!PicaTransferNeedsNoHudPostPass(true, true, true, false, true, true),
          "SecondaryLowerScreen transfer never triggers no-HUD post-FX pass");
  Require(!PicaTransferNeedsNoHudPostPass(true, false, true, true, true, true),
          "already-post-processed transfer does not run a second post pass");
  Require(ResolvePicaSecondaryLowerScale(4.5F, false, false, 0.0F) == 2.0F,
          "hidden SecondaryLowerScreen (!Present) stays capped at <= 2.0x even on 4.5x target");
  Require(ResolvePicaSecondaryLowerScale(1.5F, false, false, 0.0F) == 1.5F,
          "hidden SecondaryLowerScreen (!Present) respects lower target Alloc.Scale");
  Require(ResolvePicaSecondaryLowerScale(4.5F, true, false, 0.30F) == 2.0F,
          "compact corner PiP (< 45% viewport height) stays capped at <= 2.0x");
  Require(ResolvePicaSecondaryLowerScale(4.5F, true, true, 0.80F) == 4.5F,
          "presented centered overlay uses full Alloc.Scale");

  // Fix 2.1: Replacement upload-cap bypass strictly gated on is2dUi and size cap
  // for live non-curtain 2D atlases.
  Require(!ShouldBypassReplacementUploadCap(false, true, false, false, 64ULL << 10),
          "preferSyncPack never bypasses upload cap for 3D world textures");
  Require(ShouldBypassReplacementUploadCap(false, true, false, true, 8ULL << 20),
          "preferSyncPack bypasses upload cap for 2D UI textures");
  Require(ShouldBypassReplacementUploadCap(false, false, true, true, 8ULL << 20),
          "curtainDrain bypasses upload cap for 2D UI textures");
  Require(ShouldBypassReplacementUploadCap(false, false, false, true, kSmallLive2dUiBypassMaxBytes),
          "live non-curtain 2D UI textures <= 1 MiB bypass upload cap");
  Require(!ShouldBypassReplacementUploadCap(false, false, false, true, kSmallLive2dUiBypassMaxBytes + 1ULL),
          "live non-curtain 4-8 MiB 2D atlases pace cleanly under upload budget");
  Require(ShouldBypassReplacementUploadCap(true, false, false, false, 8ULL << 20),
          "livePreviewBoosted bypasses upload cap when explicitly armed");

  // Fix 3.1: SceneTransitionSyncTracker::HiddenTransitionActive() only boosts
  // upload caps on opaque UpperFadeActive / LoadingPhase, NOT visible StageChanged.
  {
    SceneTransitionSyncTracker tr;
    Require(tr.Observe({.StageChanged = true}) && !tr.HiddenTransitionActive(),
            "visible StageChanged activates async sync without tripling upload caps");
    tr.Reset();
    Require(tr.Observe({.ModeChanged = true}) && !tr.HiddenTransitionActive(),
            "visible ModeChanged activates async sync without tripling upload caps");
    tr.Reset();
    Require(tr.Observe({.FsReadBytesDelta = SceneTransitionSyncTracker::kFsBurstBytesThreshold}) &&
                !tr.HiddenTransitionActive(),
            "visible RomFS burst does not triple upload caps");
    tr.Reset();
    Require(tr.Observe({.UpperFadeActive = true}) && tr.HiddenTransitionActive(),
            "UpperFadeActive enables hidden transition upload boost");
    Require(tr.Observe({}) && !tr.HiddenTransitionActive(),
            "post-fade visible hold drops hidden transition upload boost immediately");
    tr.Reset();
    Require(tr.Observe({.LoadingPhase = true}) && tr.HiddenTransitionActive(),
            "LoadingPhase enables hidden transition upload boost");
  }

  // Fix 4.2: Depth-disabled target skip and PicaCopyImagePool reuse/clear-skip/aging.
  Require(!ShouldAllocatePicaDepthTarget(false, false, false, false),
          "depth-disabled fullscreen bounce draw skips lazy depth target allocation");
  Require(ShouldAllocatePicaDepthTarget(true, false, false, false) &&
              ShouldAllocatePicaDepthTarget(false, true, false, false) &&
              ShouldAllocatePicaDepthTarget(false, false, true, false) &&
              ShouldAllocatePicaDepthTarget(false, false, false, true),
          "depth-only, depth-test, depth-write, or stencil draws allocate depth target");
  {
    const PicaCopyImagePoolMeta entry{
        .Width = 256U,
        .Height = 512U,
        .OpaqueAlpha = true,
        .Bytes = 524288U,
        .RetiredFrame = 100U,
        .CleanBackground = true,
        .CleanBackgroundOpaqueAlpha = true,
        .WrittenMinX = 0U,
        .WrittenMinY = 0U,
        .WrittenMaxX = 240U,
        .WrittenMaxY = 400U,
    };
    Require(CanReusePooledCopyImage(entry, 256U, 512U, true, 103U, 3U),
            "copy image pool reuses exact match once frames-in-flight elapsed");
    Require(!CanReusePooledCopyImage(entry, 256U, 512U, true, 102U, 3U),
            "copy image pool never reuses image before GPU frames-in-flight finish");
    Require(!CanReusePooledCopyImage(entry, 512U, 512U, true, 110U, 3U) &&
                !CanReusePooledCopyImage(entry, 256U, 256U, true, 110U, 3U) &&
                !CanReusePooledCopyImage(entry, 256U, 512U, false, 110U, 3U),
            "copy image pool rejects mismatched width, height, or alpha mode");
    Require(CanSkipPooledDerivedCopyClear(entry, true, true, 0U, 0U, 240U, 400U),
            "reused derived copy covering previous written bounds skips redundant clear pass");
    Require(!CanSkipPooledDerivedCopyClear(entry, false, true, 0U, 0U, 240U, 400U) &&
                !CanSkipPooledDerivedCopyClear(entry, true, false, 0U, 0U, 240U, 400U) &&
                !CanSkipPooledDerivedCopyClear(entry, true, true, 0U, 0U, 200U, 400U) &&
                !CanSkipPooledDerivedCopyClear(entry, true, true, 16U, 0U, 240U, 400U),
            "alpha mismatch, multi-region, or narrower write rect keeps clear pass");
    Require(!ShouldAgeOutPooledCopyImage(entry, 100U + kPicaCopyImagePoolIdleFrames, 3U) &&
                ShouldAgeOutPooledCopyImage(entry, 100U + kPicaCopyImagePoolIdleFrames + 1U, 3U),
            "pooled copy images age out cleanly after kPicaCopyImagePoolIdleFrames");
  }

  // Fix 5: Center-merged hardware bilinear half-tap Gaussian blur params and
  // opaque fullscreen overlay post-FX skip.
  {
    const auto plan = PlanPicaBloom(1080U, 1920U);
    const auto uv = PlanPicaScanoutUv(true, 1080U, 1920U, 1080U, 1920U);
    const auto sw3 = ParsePicaPostTuning("look=vivid bloomwide=1");
    for (int pass : {1, 2, 3, 4}) {
      const auto p = BuildPicaBloomPassParams(uv, true, plan, pass, sw3);
      const int pairs = static_cast<int>(p.PassLoopCount);
      Require(p.BlurCenterWeight == 0.0F && pairs >= 1 && pairs <= 12 &&
                  p.BlurTapOffset[0] > 0.0F && p.BlurTapOffset[0] < 1.0F,
              "center-merged Gaussian blur folds center tap into pair 0 (BlurCenterWeight == 0)");
      double sum = 0.0;
      for (int i = 0; i < pairs; ++i) {
        sum += 2.0 * static_cast<double>(p.BlurTapWeight[i]);
      }
      Require(std::fabs(sum - 1.0) < 1e-5,
              "center-merged Gaussian blur normalized pair weights sum exactly to 1.0");
    }
    const auto p5 = BuildPicaBloomPassParams(uv, true, plan, 5, sw3);
    Require(p5.BlurCenterWeight == 1.0F && p5.PassLoopCount == 0.0F,
            "bloom pass 5 preserves single center-tap composite mode");
    Require(!ShouldSkipBlackoutPostEffects(false, false) &&
                ShouldSkipBlackoutPostEffects(true, false) &&
                ShouldSkipBlackoutPostEffects(false, true) &&
                ShouldSkipBlackoutPostEffects(true, true),
            "opaque fullscreen overlay skips hidden 3D post-FX pass cleanly");
  }

  // Bonus B: EffectiveDeko3dMsaaMode live override precedence & atomic state.
  {
    Require(EffectiveDeko3dMsaaMode(kDeko3dMsaaMode2x, kDeko3dMsaaMode4x, kDeko3dLiveMsaaOverrideUnset) ==
                kDeko3dMsaaMode2x,
            "untouched live MSAA override preserves boot config mode");
    Require(EffectiveDeko3dMsaaMode(kDeko3dMsaaMode2x, kDeko3dMsaaMode4x, kDeko3dLiveMsaaOverrideUseTitleDefault) ==
                kDeko3dMsaaMode4x,
            "Default live MSAA selection restores title DefaultDeko3dMsaaMode live");
    Require(EffectiveDeko3dMsaaMode(kDeko3dMsaaMode4x, kDeko3dMsaaMode4x, kDeko3dMsaaModeOff) == kDeko3dMsaaModeOff &&
                EffectiveDeko3dMsaaMode(kDeko3dMsaaModeOff, kDeko3dMsaaModeOff, kDeko3dMsaaMode8x) == kDeko3dMsaaMode8x &&
                EffectiveDeko3dMsaaMode(kDeko3dMsaaModeOff, kDeko3dMsaaModeOff, kDeko3dMsaaModeAutoUltra) ==
                    kDeko3dMsaaModeAutoUltra,
            "explicit live MSAA overrides take effect immediately");
    Require(LiveDeko3dMsaaModeOverride() == kDeko3dLiveMsaaOverrideUnset,
            "LiveDeko3dMsaaModeOverride defaults to unset");
    SetLiveDeko3dMsaaModeOverride(kDeko3dMsaaMode4x);
    Require(LiveDeko3dMsaaModeOverride() == kDeko3dMsaaMode4x,
            "SetLiveDeko3dMsaaModeOverride stores explicit mode");
    SetLiveDeko3dMsaaModeOverride(kDeko3dLiveMsaaOverrideUnset);
  }
}

int main() {
  TestPass2HardwareHitchKillersAndZeroLossPost();
  TestDeko3dConfigDirIndex();
  TestSuperWave3VisualParityAndShaderBytecodeAudit();
  TestDeko3dHardwareMsaaPolicyAndStateMachine();
  TestDrsMipLodBiasAndFxaaPolicy();
  TestHalfResAoAndNonLcdTransferSkip();
  TestPendingFragmentPolicyAndZeroPopIn();
  TestBloomBytesAndPostSettle();
  TestPostPassSceneComposite();
  TestPostTuneLooks();
  TestScanoutPostAoEarlyOut();
  TestScanoutPostAoTwoPairAndAsym();
  TestGlyphOutlinePlan();
  TestStageFallbackWhilePrimaryCompiles();
  TestPreservedScanoutFlipAndUploadBudget();
  TestSlabDirtyTracker();
  TestEarlySubmit();
  TestDeko3dLatencyDefaults();
  TestDeko3dHwCompressionSyncAndSlabPolicy();
  TestGpuScaleForcePolicyAndDynamicPool();
  TestDirtyTileAtlasPlannerAndSubTileRules();
  TestDirtyTileQuarantine1000FramesAndProgressiveBands();
  TestTransitionCurtainDrainState();
  TestIs2dUiOrArtworkDrawPlan();
  TestCompiledDkshRamCache();
  TestCompactMipPlanAndLargeStagingPool();
  TestStageMetaCache();
  TestShaderStateMapCache();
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
  Require(Fast::kDeko3dAsyncThumbWidth == 240U &&
              Fast::kDeko3dAsyncThumbHeight == 135U &&
              Fast::kDeko3dAsyncThumbRgbaBytes == 129600U &&
              Fast::Deko3dAsyncThumbStagingBytes(4096U) == 131072U &&
              Fast::Deko3dAsyncThumbStagingBytes(256U) == 129792U,
          "async rewind thumbnail target dimensions and staging alignment");
  std::puts("sm3dl_deko3d_backend_tests: ok");
  return 0;
}
