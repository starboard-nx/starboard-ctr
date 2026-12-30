// Pure parts of the deko3d backend (docs/DEKO3D_PROGRESSO.md): what runs
// without a GPU is tested here on the host.
#include "fast/backends/gfx_deko3d.h"
#include "fast/backends/gfx_deko3d_compile_order.h"
#include "fast/backends/gfx_deko3d_dirty_atlas_plan.h"
#include "fast/backends/gfx_deko3d_pica_pipeline.h"
#include "fast/backends/gfx_deko3d_pica_plan.h"
#include "fast/backends/pica_ab_cycle.h"
#include "fast/sm3dl/pica_etc1_transcode.h"
#include "fast/sm3dl/pica_ui_upscale.h"
#include "fast/sm3dl/scene_presentation_policy.h"
#include "fast/backends/gfx_deko3d_programs.h"
#include "fast/backends/gfx_deko3d_shader_pack.h"
#include "fast/backends/gfx_deko3d_shader_cache_stamp.h"
#include "fast/backends/gfx_deko3d_ui_plan.h"
#include "fast/renderer3ds/pica_lighting_program.h"
#include "fast/renderer3ds/pica_proctex_program.h"
#include "sm3dl/renderer/azahar_texture_pack.h"
#include "sm3dl/renderer/ui_presentation_layout.h"
#include "starboard_title_identity.h"
#include "../../../runtime/three_ds_recomp/src/fast/backends/gfx_deko3d_scanout_dksh.h"
#include "../../../runtime/three_ds_recomp/src/fast/backends/gfx_opengl_pica_uniform_trim.h"

#include <cstddef>
#include <array>
#include <bit>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <deque>
#include <map>
#include <memory>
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
  const auto hdPackLargeMips = MakePicaReplacementSamplerKey(blurred, 1024, 1024, 6);
  const auto hdPackCutoutMips = MakePicaReplacementSamplerKey(blurred, 512, 256, 6, 0, true);
  Require(hdPackMips.MinLinear && hdPackMips.MagLinear && hdPackMips.Mip == PicaMipFilter::Linear &&
              hdPackMips.MinLevel == 0 && hdPackMips.MaxLevel == 5 && hdPackMips.LodBiasRaw == 0 &&
              hdPackMips.DrsLodBiasQuarters == Fast::Deko3d::kPicaReplacementMediumWorldMipLodBiasQuarters &&
              hdPackMips.DrsLodBiasQuarters == -2 &&
              hdPackLargeMips.DrsLodBiasQuarters == Fast::Deko3d::kPicaReplacementWorldMipLodBiasQuarters &&
              hdPackLargeMips.DrsLodBiasQuarters == 0 &&
              hdPackCutoutMips.DrsLodBiasQuarters == 0,
          "HD replacement with mip chain enables linear mip filtering, applies -0.50 on <=512x512 opaque world, and keeps >512px and cutouts at 0.00");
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
    // Slot 1 is a multi-level HD replacement with positive guest blur bias (+0.75):
    // clamped to 0.0 so positive guest blur cannot push 4K HD mip chains down a blurry mip.
    Require(Fast::Deko3d::ClampPicaReplacementFragmentLodBias(fragUbo, 0x2U, patched) &&
                patched[0] == -1.5F && patched[1] == 0.0F && patched[2] == -0.5F && patched[3] == 0.0F,
            "positive guest bias on multi-level replacement must clamp to 0.0 while native slots stay intact");
    // Slot 0 is multi-level HD replacement (extreme negative -1.5), slot 2 is native (-0.5):
    // clamps slot 0 to -0.5 while leaving slot 1 (+0.75) and native slot 2 (-0.5) intact.
    Require(Fast::Deko3d::ClampPicaReplacementFragmentLodBias(fragUbo, 0x1U, patched) &&
                patched[0] == -0.5F && patched[1] == 0.75F && patched[2] == -0.5F && patched[3] == 0.0F,
            "ClampPicaReplacementFragmentLodBias must clamp extreme negative bias (< -0.5) to -0.5 on masked slots");
    // All 3 slots are multi-level HD replacements: clamps -1.5 -> -0.5, +0.75 -> 0.0, preserves -0.5.
    Require(Fast::Deko3d::ClampPicaReplacementFragmentLodBias(fragUbo, 0x7U, patched) &&
                patched[0] == -0.5F && patched[1] == 0.0F && patched[2] == -0.5F && patched[3] == 0.0F,
            "ClampPicaReplacementFragmentLodBias must clamp masked slots to [-0.5, 0.0]");
    // Already-in-range [-0.5, 0.0] slots (including modest authored negative sharpen) return false.
    std::vector<uint8_t> inRangeBiasUbo(Fast::Sm3dl::kPicaPackedFragmentTextureLodBiasOffset + 16U, 0U);
    const std::array<float, 4> inRangeBias{0.0F, -0.102F, -0.5F, 0.0F};
    std::memcpy(inRangeBiasUbo.data() + Fast::Sm3dl::kPicaPackedFragmentTextureLodBiasOffset, inRangeBias.data(),
                sizeof(inRangeBias));
    Require(!Fast::Deko3d::ClampPicaReplacementFragmentLodBias(inRangeBiasUbo, 0x7U, patched) &&
                patched[0] == 0.0F && patched[1] == -0.102F && patched[2] == -0.5F && patched[3] == 0.0F,
            "ClampPicaReplacementFragmentLodBias preserves authored negative sharpen bias in [-0.5, 0.0]");
    // Clamps +1.25 -> 0.0 and -1.5 -> -0.5 while preserving -0.102 on masked slots.
    std::vector<uint8_t> mixedBiasUbo(Fast::Sm3dl::kPicaPackedFragmentTextureLodBiasOffset + 16U, 0U);
    const std::array<float, 4> mixedBias{1.25F, -0.102F, -1.5F, 0.0F};
    std::memcpy(mixedBiasUbo.data() + Fast::Sm3dl::kPicaPackedFragmentTextureLodBiasOffset, mixedBias.data(),
                sizeof(mixedBias));
    Require(Fast::Deko3d::ClampPicaReplacementFragmentLodBias(mixedBiasUbo, 0x7U, patched) &&
                patched[0] == 0.0F && patched[1] == -0.102F && patched[2] == -0.5F && patched[3] == 0.0F,
            "ClampPicaReplacementFragmentLodBias clamps +1.25 -> 0.0, -1.5 -> -0.5, and preserves -0.102");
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

  // Per-address dynamic texture key and superseding policy (e.g. a 4 MiB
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
  const PicaVertexBindingView bindings[] = {{0, 12, false, a, 0U, 0U, {}}, {3, 2, false, b, 0U, 0U, {}}};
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
  const PicaVertexBindingView singleBinding[] = {{0, 12, false, a, 0U, 0U, {}}};
  const PicaVertexAttributeView singleAttr[] = {{0, 0, PicaVertexFormat::Float, 3, 0}};
  PicaVertexPlan compactPlan;
  Require(PlanPicaVertices(singleBinding, singleAttr, compactPlan) && compactPlan.CompactConstantBinding == 1 &&
              compactPlan.ActiveBufferCount == 2,
          "a single binding binds only 2 VBO slots instead of 16");
  const PicaVertexAttributeView orphan[] = {{2, 7, PicaVertexFormat::Float, 4, 0}};
  Require(!PlanPicaVertices(bindings, orphan, plan) && plan.Error != nullptr, "attribute without binding is rejected");
  const PicaVertexBindingView reserved[] = {{15, 4, false, a, 0U, 0U, {}}};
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
              DkshLayoutValid(std::span<const uint8_t>(Fast::Deko3d::kScanoutBloomDownMsaaFragmentDksh)) &&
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
    // Independent Bloom with Color grading Off: Bloom & Fake GI stay active
    // while Grade, Lightroom, and Lift stay neutral (1.0 / 0.0).
    const auto bloomOnly = BuildPicaScanoutPostParams(drsUv, true, false, true);
    Require(bloomOnly.BloomMix == Fast::Deko3d::kPicaBloomMix && bloomOnly.Lightroom == 0.0F &&
                bloomOnly.Grade == 0.0F && bloomOnly.Exposure == 1.0F && bloomOnly.Gamma == 1.0F &&
                bloomOnly.Saturation == 0.0F && bloomOnly.Vibrance == 0.0F && bloomOnly.Lift == 1.0F &&
                bloomOnly.SharpenStrength == 0.0F && bloomOnly.GiStrength == Fast::Deko3d::kPicaFakeGiStrength,
            "post params: bloom runs cleanly with Color grading Off using neutral grade uniforms");
    // Independent Sharpening with Color grading Off, and Color grading On with Sharpening Off.
    const auto sharpenOnly = BuildPicaScanoutPostParams(drsUv, false, false, false, {}, true);
    const auto gradeOnlyNoSharpen = BuildPicaScanoutPostParams(drsUv, false, true, false, {}, false);
    Require(sharpenOnly.Grade == 0.0F && sharpenOnly.Exposure == 1.0F && sharpenOnly.Gamma == 1.0F &&
                sharpenOnly.SharpenStrength == Fast::Deko3d::kPicaSharpenStrength &&
                sharpenOnly.SharpenLimit == Fast::Deko3d::kPicaSharpenLimit && sharpenOnly.CasPeak < 0.0F &&
                gradeOnlyNoSharpen.Grade == 1.0F && gradeOnlyNoSharpen.Gamma == Fast::Deko3d::kPicaGradeGamma &&
                gradeOnlyNoSharpen.SharpenStrength == 0.0F && gradeOnlyNoSharpen.SharpenLimit == 0.0F &&
                gradeOnlyNoSharpen.CasPeak == 0.0F,
            "post params: Sharpening and Color grading toggle 100% independently");
    // Independent Bloom downsample pass with Color grading Off skips Grade().
    const auto ungradedDown = Fast::Deko3d::BuildPicaBloomPassParams(
        drsUv, false, Fast::Deko3d::PlanPicaBloom(640U, 384U), 0, {}, /*applyGrade=*/false);
    Require(ungradedDown.Grade == 0.0F && ungradedDown.Exposure == 1.0F && ungradedDown.Gamma == 1.0F &&
                ungradedDown.Saturation == 0.0F && ungradedDown.Vibrance == 0.0F && ungradedDown.Lift == 1.0F &&
                ungradedDown.LiftMinusOne == 0.0F,
            "bloom down pass: applyGrade=false keeps neutral ungraded source");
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
                offsetof(PicaScanoutPostParams, FxaaSubpix) == 276 &&
                sizeof(PicaScanoutPostParams) == 288 && sizeof(PicaScanoutPostParams) <= 512U,
            "post params: bloom/Lightroom/fake GI/precomputed/Super-Wave 3/edgeaa/subpix fields match scanout_post_fsh.glsl std140 layout");
    // Fake GI shadow fill rides on the bloom image's alpha: only with bloom (independent of Color grading).
    Require(bloomed.GiStrength == Fast::Deko3d::kPicaFakeGiStrength && bloomed.GiStrength > 0.0F &&
                bloomed.GiSaturation == Fast::Deko3d::kPicaFakeGiSaturation &&
                bloomed.GiBlackFade == Fast::Deko3d::kPicaFakeGiBlackFade && bloomed.GiBlackFade > 0.0F &&
                bloomed.GiBlackFade < 0.5F && on.GiStrength == 0.0F && off.GiStrength == 0.0F &&
                bloomOnly.GiStrength == Fast::Deko3d::kPicaFakeGiStrength,
            "post params: fake GI fill runs whenever bloom is active (independent of Color grading)");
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
    auto ungraded = BuildPicaScanoutPostParams(uv, true, false, false, {}, false);
    Fast::Deko3d::EnablePicaScanoutPostAo(ungraded, aoTuned, 0.01F, 0.01F);
    auto noRadius = BuildPicaScanoutPostParams(uv, true, true, true);
    Fast::Deko3d::EnablePicaScanoutPostAo(noRadius, aoTuned, 0.0F, 0.01F);
    auto noStrength = BuildPicaScanoutPostParams(uv, true, true, true);
    Fast::Deko3d::EnablePicaScanoutPostAo(noStrength, Fast::Deko3d::ParsePicaPostTuning("ao=0"), 0.01F, 0.01F);
    Require(ungraded.Grade == 0.0F && ungraded.AoStrength == aoTuned.Ao && ungraded.AoStepU == 0.01F &&
                noRadius.AoStrength == 0.0F && noStrength.AoStrength == 0.0F,
            "AO params: runs independently of Color grading, requires positive radius and strength");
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
  Require(Fast::Deko3d::kPreferSyncUiPackWaitBudgetMs == 3U &&
              Fast::Deko3d::kPreferSyncUiPackFrameWaitBudgetNs == 4'000'000ULL &&
              Fast::Deko3d::kPreferSyncUiPackBytesPerFrame == (32ULL << 20) &&
              Fast::Deko3d::kPreferSyncUiPackUploadBudgetNs == 4'000'000ULL &&
              Fast::Deko3d::kLive2dUiPackWaitBudgetMs == 2U &&
              Fast::Deko3d::kLive2dUiPackFrameWaitBudgetNs == 2'000'000ULL &&
              Fast::Deko3d::RemainingSyncPackWaitBudgetMs(0ULL) == Fast::Deko3d::kPreferSyncUiPackWaitBudgetMs &&
              Fast::Deko3d::RemainingSyncPackWaitBudgetMs(Fast::Deko3d::kPreferSyncUiPackFrameWaitBudgetNs -
                                                          1'000'000ULL) == 1U &&
              Fast::Deko3d::RemainingSyncPackWaitBudgetMs(Fast::Deko3d::kPreferSyncUiPackFrameWaitBudgetNs) == 0U &&
              Fast::Deko3d::EffectiveSyncPackWaitBudgetMs(false, false, false, 0ULL) == 0U &&
              Fast::Deko3d::EffectiveSyncPackWaitBudgetMs(false, true, false, 0ULL) == 0U &&
              Fast::Deko3d::EffectiveSyncPackWaitBudgetMs(false, true, true, 0ULL) == 3U &&
              Fast::Deko3d::EffectiveSyncPackWaitBudgetMs(false, true, true, 3'000'000ULL) == 1U &&
              Fast::Deko3d::EffectiveSyncPackWaitBudgetMs(false, true, true, 4'000'000ULL) == 0U &&
              Fast::Deko3d::EffectiveSyncPackWaitBudgetMs(false, false, true, 0ULL) == 2U &&
              Fast::Deko3d::EffectiveSyncPackWaitBudgetMs(false, false, true, 2'000'000ULL) == 0U &&
              Fast::Deko3d::EffectiveSyncPackWaitBudgetMs(true, false, false, 0ULL) ==
                  Fast::Deko3d::kTransitionSyncPackWaitBudgetMs &&
              Fast::Deko3d::EffectiveSyncPackWaitBudgetMs(true, true, true, 5'000'000ULL) == 1U &&
              Fast::Deko3d::EffectiveSyncPackWaitBudgetMs(true, true, true, 6'000'000ULL) == 0U,
          "preferSyncPack caps 2D UI sync wait to 3ms/4ms and upload to 4ms so animated slides stay 60 FPS");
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
              Fast::Deko3d::kTransitionSyncPackUploadBudgetNs == 2'500'000ULL &&
              Fast::Deko3d::kTransitionSyncPackBytesPerFrame == (12ULL << 20) &&
              Fast::Deko3d::kTransitionShaderCompileWaitBudgetNs == 6'000'000ULL &&
              Fast::Deko3d::RemainingTransitionSyncPackWaitBudgetMs(0ULL) ==
                  Fast::Deko3d::kTransitionSyncPackWaitBudgetMs &&
              Fast::Deko3d::RemainingTransitionSyncPackWaitBudgetMs(
                  Fast::Deko3d::kTransitionSyncPackFrameWaitBudgetNs - 4'000'000ULL) == 4U &&
              Fast::Deko3d::RemainingTransitionSyncPackWaitBudgetMs(
                  Fast::Deko3d::kTransitionSyncPackFrameWaitBudgetNs) == 0U,
          "transition sync pack wait/upload/shader budgets stay strictly under 16.7 ms (<=6ms wait + <=2.5ms upload)");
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
  // Dedicated lower-screen target (!HasPrimaryTopTransfer && !ColorAddressShared)
  // must NOT be treated as a shared multi-screen buffer (unblocking 60 FPS
  // interpolated updates), while a shared top+bottom target preserves CoW protection.
  Require(!IsPicaSharedMultiScreenTarget(/*hasPrimaryTopTransfer=*/false,
                                         /*colorAddressShared=*/false,
                                         /*sharedOutput=*/true, 103U, 100U),
          "dedicated lower target must not latch multi-screen snapshot lock");
  Require(IsPicaSharedMultiScreenTarget(/*hasPrimaryTopTransfer=*/true,
                                        /*colorAddressShared=*/false,
                                        /*sharedOutput=*/true, 103U, 100U) &&
              IsPicaSharedMultiScreenTarget(/*hasPrimaryTopTransfer=*/false,
                                            /*colorAddressShared=*/true,
                                            /*sharedOutput=*/true, 103U, 100U),
          "shared top+bottom or aliased target retains multi-screen snapshot protection");
  Require(ShouldDiscardPicaDirectSnapshotTarget(false, false, false, false) &&
              !ShouldDiscardPicaDirectSnapshotTarget(false, false, true, false) &&
              !ShouldDiscardPicaDirectSnapshotTarget(false, false, false, true) &&
              ShouldDiscardPicaDirectSnapshotTarget(true, false, true, true) &&
              ShouldDiscardPicaDirectSnapshotTarget(false, true, true, true),
          "dedicated non-shared lower target supersedes direct snapshot while shared primary stays protected");
  // PlanRawCopy source-version dedup: skip only when live source target Version
  // is unchanged (or evicted), never when an interpolated pass re-rendered it.
  Require(ShouldSkipRawCopyForSourceVersion(true, true, 5U, 5U) &&
              !ShouldSkipRawCopyForSourceVersion(true, true, 6U, 5U) &&
              ShouldSkipRawCopyForSourceVersion(true, false, 0U, 5U) &&
              !ShouldSkipRawCopyForSourceVersion(false, true, 5U, 5U),
          "raw copy dedup must re-capture whenever live source target Version advances");
  // Copy-on-write direct snapshot preservation on color-writing draws (same target
  // and aliased sibling targets sharing the same VRAM address, e.g. sub-level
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
    // GBAtemp #14: small carried RTTs (<= 128x128 or <= 256 KiB, e.g. 64x64 File Select /
    // StreetPass / Mystery Box Mii faces) survive >3600 idle frames across dock/undock while
    // total carried bytes <= 24 MiB and count <= 64, whereas large 256x256 RTTs still age out
    // past 1800 idle frames.
    {
        const uint64_t now = 8000U;
        const uint64_t big256 = 5308416U; // ~5.06 MiB (256x256 @ 4.5x)
        const uint64_t mii64 = 331776U;   // ~324 KiB (64x64 @ 4.5x)
        Require(PicaCarriedRttIsSmallProtected(64U, 64U, mii64) &&
                    PicaCarriedRttIsSmallProtected(128U, 128U, 1ULL << 20) &&
                    PicaCarriedRttIsSmallProtected(256U, 128U, 256ULL << 10) &&
                    !PicaCarriedRttIsSmallProtected(256U, 256U, big256),
                "small carried RTT protection matches <= 128x128 or <= 256 KiB");
        Require(!PicaCarriedRttShouldAgeOutForTarget(64U, 64U, mii64, now, now - 3601U,
                                                     3U * mii64, 3U),
                "64x64 Mii RTT survives >3600 idle frames under 24 MiB and 64-count caps");
        Require(PicaCarriedRttShouldAgeOutForTarget(64U, 64U, mii64, now, now - 3601U,
                                                    kPicaCarriedRttMaxBytes + 1U, 3U) &&
                    PicaCarriedRttShouldAgeOutForTarget(64U, 64U, mii64, now, now - 3601U,
                                                        3U * mii64, kPicaCarriedRttMaxCount + 1U),
                "small carried RTT still evicts when over total byte or 64-count budget");
        Require(PicaCarriedRttShouldAgeOutForTarget(256U, 256U, big256, now, now - kPicaCarriedRttMaxIdleFrames,
                                                    big256, 1U),
                "large 256x256 carried RTT still ages out at 1800 idle frames");
        // Put five 5.3 MiB RTTs FIRST (exceeding 24 MiB) and four 64x64 Mii RTTs AFTER them
        // (including one idle >3600 frames!), plus one aged-out 256x256 target and one screen target.
        const std::vector<PicaCarriedRttCandidate> cands = {
            {0U, 256U, 256U, 10U, true, big256, now - 5U},
            {1U, 256U, 256U, 11U, true, big256, now - 4U},
            {2U, 256U, 256U, 12U, true, big256, now - 3U},
            {3U, 256U, 256U, 13U, true, big256, now - 2U},
            {4U, 256U, 256U, 14U, true, big256, now - 1U},
            {5U, 64U, 64U, 1U, true, mii64, now - 100U},
            {6U, 64U, 64U, 2U, true, mii64, now - 20U},
            {7U, 64U, 64U, 3U, true, mii64, now - 10U},
            {8U, 64U, 64U, 4U, true, mii64, now - 4000U},                         // >3600 frames idle Mii face
            {9U, 256U, 256U, 5U, true, big256, now - kPicaCarriedRttMaxIdleFrames}, // aged-out 256x256
            {10U, 240U, 400U, 99U, true, 7776000U, now},                          // screen target
        };
        const auto picked = SelectPicaCarriedRttCandidates(cands, now);
        const auto has = [&](size_t idx) {
            return std::find(picked.begin(), picked.end(), idx) != picked.end();
        };
        Require(has(5U) && has(6U) && has(7U) && has(8U),
                "all four 64x64 Mii RTTs (including >3600 idle frames) survive dock/undock under 24 MiB cap");
        Require(!has(9U), "aged-out large 256x256 carried RTT is dropped");
        Require(!has(10U), "oversized screen target is dropped");
        // Four of the five 5.3 MiB targets fit after the four Mii portraits (~21.5 MiB <= 24 MiB);
        // the oldest one (idx 0) is the one dropped by LastUsedFrame tie-break.
        Require(has(4U) && has(3U) && has(2U) && has(1U) && !has(0U),
                "remaining budget keeps the most recently used 256x256 RTTs and drops the oldest");

        // Reset(/*preserveDisplays=*/true) retention policy for mCopySurfaces & mDirectRttSnapshots.
        Require(PicaResetShouldPreserveCopySurfaces(true) && !PicaResetShouldPreserveCopySurfaces(false),
                "Reset(true) preserves mCopySurfaces across dock/undock while Reset(false) frees them");
        Require(PicaResetShouldPreserveDirectRttSnapshot(true, true) &&
                    !PicaResetShouldPreserveDirectRttSnapshot(true, false) &&
                    !PicaResetShouldPreserveDirectRttSnapshot(false, true),
                "Reset(true) preserves mDirectRttSnapshots only when key survived into mCarriedRttTargets");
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
  // Custom Title Overlay / ImGui RGBA8 mipmap policy: 3 levels for 16px-aligned
  // >=64x64 HD icons/atlases, 2 levels for >=32x32, 1 level for unaligned grids
  // (such as 240x135 rewind thumbnail strips) or tiny textures.
  Require(UiCustomTextureMipLevels(128U, 128U) == 3U &&
              UiCustomTextureMipLevels(2048U, 1024U) == 3U &&
              UiCustomTextureMipLevels(640U, 64U) == 3U &&
              UiCustomTextureMipLevels(64U, 32U) == 2U &&
              UiCustomTextureMipLevels(32U, 32U) == 2U &&
              UiCustomTextureMipLevels(16U, 16U) == 1U &&
              UiCustomTextureMipLevels(1200U, 135U) == 1U &&
              UiCustomTextureMipLevels(1200U, 270U) == 1U,
          "UiCustomTextureMipLevels enables 2-3 mips only on 16px-aligned >=32px textures");
  const PicaSamplerKey customMip3 = UiCustomTextureSamplerKey(3U);
  const PicaSamplerKey customMip1 = UiCustomTextureSamplerKey(1U);
  Require(customMip3.MinLinear && customMip3.MagLinear &&
              customMip3.Mip == PicaMipFilter::Linear &&
              customMip3.MinLevel == 0U && customMip3.MaxLevel == 2U &&
              customMip3.WrapS == PicaWrap::ClampToEdge &&
              customMip3.WrapT == PicaWrap::ClampToEdge,
          "UiCustomTextureSamplerKey(3) enables linear trilinear clamp over Mip0..2");
  Require(customMip1.MinLinear && customMip1.MagLinear &&
              customMip1.Mip == PicaMipFilter::None &&
              customMip1.MinLevel == 0U && customMip1.MaxLevel == 0U,
          "UiCustomTextureSamplerKey(1) stays single-level bilinear clamp");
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

// A frame of `draws` recorded draws run through the early-submit planner with
// the counters MaybeSubmitScenePart keeps: the draws at which a part goes to
// the GPU (the EndFrame flush is not listed). `pressureAt` is a draw at which
// command pressure is high (0: never); `refuseFrom` makes the device refuse
// every part from that draw on (0: never), as it does after the window acquire
// or when the GPU marks are used up.
struct EarlySubmitFrame {
  std::vector<uint32_t> Parts;
  uint32_t Tail = 0; // draws left for the EndFrame flush
};
EarlySubmitFrame SimulateEarlySubmitFrame(uint32_t perPart, uint32_t draws, uint32_t previousFrameDraws,
                                          uint32_t maxParts = Fast::Deko3d::kEarlySubmitMaxPartsPerFrame,
                                          uint32_t pressureAt = 0U, uint32_t refuseFrom = 0U) {
  using namespace Fast::Deko3d;
  EarlySubmitFrame frame;
  uint32_t sincePart = 0U;
  uint32_t parts = 0U;
  for (uint32_t draw = 1U; draw <= draws; ++draw) {
    ++sincePart;
    const bool pressure = draw == pressureAt || IsEarlySubmitCommandPressureHigh(0U, perPart, sincePart);
    if (perPart == 0U && !pressure) {
      continue;
    }
    if (!ShouldSubmitEarlyScenePart(perPart, draw, sincePart, parts, previousFrameDraws, pressure, maxParts)) {
      continue;
    }
    if (refuseFrom != 0U && draw >= refuseFrom) {
      continue; // Device::SubmitScenePart returned false: counters stay
    }
    Require(sincePart > 0U, "a submitted part is never empty");
    frame.Parts.push_back(draw);
    sincePart = 0U;
    ++parts;
  }
  frame.Tail = sincePart;
  return frame;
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

  // Early-submit cadence: 1 initial kickoff at perPart (64) so Maxwell wakes
  // promptly at frame start, on heavy frames (>= 160 draws) 1 more part around
  // the middle of the draws that are left, and the final EndFrame flush
  // (capped by kEarlySubmitMaxPartsPerFrame == 2U: every part pays one
  // DkBarrier_Full WFI drain and one dkQueueFlush), plus a command-memory
  // pressure safety valve up to kEarlySubmitSafetyMaxPartsPerFrame (12U) when
  // open command memory reaches kEarlySubmitPressureChunkThreshold (3 chunks /
  // 192 KiB), fills > 75% of the 1 MiB slice, or when early submit is disabled
  // (perPart == 0) and drawsSincePart reaches
  // kEarlySubmitDisabledEmergencyDraws (256).
  Require(kEarlySubmitMaxPartsPerFrame == 2U && kEarlySubmitDefaultMaxPartsPerFrame == 1U,
          "early submit defaults to 1 steady-state mid-frame kickoff and caps opt-in override at 2");
  Require(kEarlySubmitMaxPartsPerFrame * 2U + 16U <= 64U,
          "steady-state early submit parts fit comfortably inside kMaxGpuMarks (64)");
  Require(kEarlySubmitMaxPartsPerFrame < kEarlySubmitSafetyMaxPartsPerFrame,
          "the steady-state cap stays below the safety valve's");
  Require(kEarlySubmitSecondPartHeavyPreviousDraws == 180U && kEarlySubmitSecondPartMinFrameDraws == 160U &&
              kEarlySubmitSecondPartMinStrideDraws == 80U && kEarlySubmitSecondPartMinTailDraws == 32U,
          "part 2: heavy from 180 previous draws, not before draw 160, 80 draws apart, 32 draws of tail");
  Require(kEarlySubmitDefaultDraws + kEarlySubmitSecondPartMinStrideDraws <= kEarlySubmitSecondPartMinFrameDraws,
          "with the default kickoff the 160-draw floor already keeps the parts 80 draws apart");
  Require(kEarlySubmitSafetyMaxPartsPerFrame == 12U, "cold-burst safety valve allows up to 12 parts per frame");
  Require(kEarlySubmitPressureChunkThreshold == 3U, "command pressure threshold is 3 chunks (192 KiB)");
  Require(kEarlySubmitDisabledEmergencyDraws == 256U, "disabled early submit emergency draw threshold is 256");
  Require(!IsEarlySubmitSliceSpaceTight(0U) &&
              !IsEarlySubmitSliceSpaceTight((kEarlySubmitCommandSliceBytes * 3U) / 4U) &&
              IsEarlySubmitSliceSpaceTight((kEarlySubmitCommandSliceBytes * 3U) / 4U + 1U) &&
              !IsEarlySubmitSliceSpaceTight(1024U, 0U),
          "IsEarlySubmitSliceSpaceTight triggers strictly above 75% of command slice");
  Require(!IsEarlySubmitCommandPressureHigh(2U, 64U, 64U) &&
              IsEarlySubmitCommandPressureHigh(3U, 64U, 1U) &&
              !IsEarlySubmitCommandPressureHigh(1U, 64U, 64U, (kEarlySubmitCommandSliceBytes * 3U) / 4U) &&
              IsEarlySubmitCommandPressureHigh(1U, 64U, 64U, (kEarlySubmitCommandSliceBytes * 3U) / 4U + 1U) &&
              !IsEarlySubmitCommandPressureHigh(2U, 0U, 255U) &&
              IsEarlySubmitCommandPressureHigh(0U, 0U, 256U) &&
              !IsEarlySubmitCommandPressureHigh(0U, 64U, 256U),
          "IsEarlySubmitCommandPressureHigh fires at >=3 chunks (192 KiB), >75% slice, or perPart==0 && >=256 draws");
  Require(!ShouldSubmitEarlyScenePart(0U, 64U, 64U, 0U, 200U), "disabled early submit does not kick below 256 draws");
  Require(!ShouldSubmitEarlyScenePart(0U, 255U, 255U, 0U, 300U), "disabled early submit holds at 255 draws");
  Require(ShouldSubmitEarlyScenePart(0U, 256U, 256U, 0U, 300U),
          "disabled early submit fires emergency flush at >=256 draws to prevent GPFIFO overflow");
  Require(ShouldSubmitEarlyScenePart(0U, 512U, 256U, 1U, 600U),
          "disabled early submit allows repeated emergency flushes up to safety cap");
  Require(!ShouldSubmitEarlyScenePart(0U, 3500U, 256U, kEarlySubmitSafetyMaxPartsPerFrame, 4000U),
          "disabled early submit emergency flush stops at kEarlySubmitSafetyMaxPartsPerFrame");
  Require(!ShouldSubmitEarlyScenePart(64U, 63U, 63U, 0U, 204U), "below first threshold does not kick");
  Require(ShouldSubmitEarlyScenePart(64U, 64U, 64U, 0U, 204U), "first part kicks at perPart (64)");
  Require(!ShouldSubmitEarlyScenePart(64U, 128U, 64U, 1U, 204U),
          "no second part 64 draws after the kickoff: below draw 160 and below the 80-draw stride");
  Require(!ShouldSubmitEarlyScenePart(64U, 159U, 95U, 1U, 204U, false, 2U), "no second part at draw 159");
  Require(!ShouldSubmitEarlyScenePart(64U, 160U, 96U, 1U, 204U) &&
              !ShouldSubmitEarlyScenePart(64U, 222U, 158U, 1U, 380U),
          "default steady-state cap (1) stops after the 64-draw kickoff");
  Require(ShouldSubmitEarlyScenePart(64U, 160U, 96U, 1U, 204U, false, 2U),
          "204-draw frame with maxParts=2: part 2 at draw 160 (halfway 134 is raised to the floor)");
  Require(!ShouldSubmitEarlyScenePart(64U, 192U, 32U, 2U, 204U, false, 2U) &&
              !ShouldSubmitEarlyScenePart(64U, 204U, 44U, 2U, 204U, false, 2U),
          "no third steady-state part");
  // Heavy 380-draw scene with maxParts=2 opt-in: GPU wakes at draw 64, part 2
  // halfway through the 316 draws that are left (64 + 158 = 222), nothing else.
  Require(ShouldSubmitEarlyScenePart(64U, 64U, 64U, 0U, 380U, false, 2U) &&
              !ShouldSubmitEarlyScenePart(64U, 128U, 64U, 1U, 380U, false, 2U) &&
              !ShouldSubmitEarlyScenePart(64U, 160U, 96U, 1U, 380U, false, 2U) &&
              !ShouldSubmitEarlyScenePart(64U, 221U, 157U, 1U, 380U, false, 2U) &&
              ShouldSubmitEarlyScenePart(64U, 222U, 158U, 1U, 380U, false, 2U) &&
              !ShouldSubmitEarlyScenePart(64U, 302U, 80U, 2U, 380U, false, 2U) &&
              !ShouldSubmitEarlyScenePart(64U, 380U, 158U, 2U, 380U, false, 2U),
          "heavy 380-draw frame with maxParts=2 kicks at 64 and 222 only");
  Require(!ShouldSubmitEarlyScenePart(64U, 222U, 158U, 1U, 380U, /*commandPressureHigh=*/false, /*maxParts=*/1U) &&
              ShouldSubmitEarlyScenePart(64U, 64U, 64U, 0U, 380U, /*commandPressureHigh=*/false, /*maxParts=*/1U) &&
              !ShouldSubmitEarlyScenePart(64U, 64U, 64U, 0U, 380U, /*commandPressureHigh=*/false, /*maxParts=*/0U) &&
              ShouldSubmitEarlyScenePart(64U, 222U, 158U, 1U, 380U, /*commandPressureHigh=*/false, /*maxParts=*/9U) &&
              !ShouldSubmitEarlyScenePart(64U, 380U, 158U, 2U, 380U, /*commandPressureHigh=*/false, /*maxParts=*/9U),
          "maxParts lowers the steady-state cap and cannot raise it past kEarlySubmitMaxPartsPerFrame");

  // PlanEarlySubmitSecondPartDraw: max(160, last + max(80, (prev - last) / 2 if prev >= 180)).
  Require(PlanEarlySubmitSecondPartDraw(64U, 0U) == 160U && PlanEarlySubmitSecondPartDraw(64U, 34U) == 160U &&
              PlanEarlySubmitSecondPartDraw(64U, 179U) == 160U && PlanEarlySubmitSecondPartDraw(64U, 180U) == 160U &&
              PlanEarlySubmitSecondPartDraw(64U, 256U) == 160U && PlanEarlySubmitSecondPartDraw(64U, 258U) == 161U,
          "part 2 sits on the 160-draw floor up to 256 previous draws");
  Require(PlanEarlySubmitSecondPartDraw(64U, 300U) == 182U && PlanEarlySubmitSecondPartDraw(64U, 350U) == 207U &&
              PlanEarlySubmitSecondPartDraw(64U, 380U) == 222U && PlanEarlySubmitSecondPartDraw(64U, 400U) == 232U,
          "part 2 halves the draws a heavy previous frame predicts are left");
  Require(PlanEarlySubmitSecondPartDraw(4U, 0U) == 160U && PlanEarlySubmitSecondPartDraw(4U, 400U) == 202U &&
              PlanEarlySubmitSecondPartDraw(120U, 0U) == 200U && PlanEarlySubmitSecondPartDraw(120U, 250U) == 200U &&
              PlanEarlySubmitSecondPartDraw(512U, 600U) == 592U && PlanEarlySubmitSecondPartDraw(512U, 400U) == 592U,
          "other kickoff draws: the 80-draw stride and the 160-draw floor hold");
  Require(PlanEarlySubmitSecondPartDraw(~uint32_t{0}, ~uint32_t{0}) == ~uint32_t{0} &&
              PlanEarlySubmitSecondPartDraw(~uint32_t{0} - 10U, 0U) == ~uint32_t{0},
          "the plan saturates instead of wrapping");
  for (uint32_t last = 0U; last <= 600U; ++last) {
    for (uint32_t prev = 0U; prev <= 900U; ++prev) {
      const uint32_t at = PlanEarlySubmitSecondPartDraw(last, prev);
      Require(at >= kEarlySubmitSecondPartMinFrameDraws && at >= last + kEarlySubmitSecondPartMinStrideDraws,
              "part 2 is never before draw 160 nor within 80 draws of the last flush");
      Require(PlanEarlySubmitSecondPartDraw(last + 1U, prev) >= at && PlanEarlySubmitSecondPartDraw(last, prev + 1U) >= at,
              "the plan is monotonic in the last flush and in the previous frame's draws");
    }
  }
  Require(!IsEarlySubmitSecondPartTailShort(160U, 0U) && !IsEarlySubmitSecondPartTailShort(160U, 192U) &&
              IsEarlySubmitSecondPartTailShort(160U, 191U) && IsEarlySubmitSecondPartTailShort(160U, 160U) &&
              IsEarlySubmitSecondPartTailShort(191U, 160U) && !IsEarlySubmitSecondPartTailShort(192U, 160U) &&
              !IsEarlySubmitSecondPartTailShort(160U, 34U),
          "short tail: within 32 draws on either side of the previous frame's end, never without a prediction");
  Require(!ShouldSubmitSecondScenePart(300U, 0U, 400U) && !ShouldSubmitSecondScenePart(100U, 101U, 400U) &&
              !ShouldSubmitSecondScenePart(300U, 79U, 0U) && ShouldSubmitSecondScenePart(300U, 80U, 0U),
          "part 2 needs draws since the last flush: none never, 80 at least");

  // Whole frames, steady scene (previous frame == this frame), default kickoff.
  const auto parts = [](uint32_t perPart, uint32_t draws, uint32_t previous,
                        uint32_t maxParts = kEarlySubmitMaxPartsPerFrame) {
    return SimulateEarlySubmitFrame(perPart, draws, previous, maxParts).Parts;
  };
  using Draws = std::vector<uint32_t>;
  // Small frames: no early part at all.
  for (uint32_t draws = 0U; draws < 64U; ++draws) {
    Require(parts(64U, draws, draws).empty() && parts(64U, draws, 0U).empty() && parts(64U, draws, 400U).empty(),
            "small frame (< 64 draws): 0 early parts");
  }
  Require(parts(64U, 80U, 80U).empty() && parts(64U, 95U, 95U).empty() && parts(64U, 96U, 96U).empty(),
          "steady frame ending within 32 draws of the kickoff: 0 early parts");
  // Medium frames: exactly the kickoff, whatever the previous frame was.
  for (uint32_t draws = 100U; draws <= 159U; ++draws) {
    for (const uint32_t previous : {0U, 34U, draws - 1U, draws, draws + 1U, 250U, 400U}) {
      Require(parts(64U, draws, previous) == Draws{64U}, "medium frame (100..159 draws): 1 early part at 64");
    }
  }
  for (uint32_t draws = 160U; draws <= 191U; ++draws) {
    Require(parts(64U, draws, draws) == Draws{64U}, "steady 160..191-draw frame: part 2's tail is short, 1 early part");
  }
  Require(parts(64U, 192U, 192U) == Draws({64U, 160U}), "steady 192-draw frame: parts at 64 and 160");
  // Heavy frames: two parts, well spaced, with a tail worth a flush.
  Require(parts(64U, 250U, 250U) == Draws({64U, 160U}) && parts(64U, 300U, 300U) == Draws({64U, 182U}) &&
              parts(64U, 350U, 350U) == Draws({64U, 207U}) && parts(64U, 380U, 380U) == Draws({64U, 222U}) &&
              parts(64U, 400U, 400U) == Draws({64U, 232U}),
          "heavy steady frames: 250 -> 64,160; 300 -> 64,182; 350 -> 64,207; 380 -> 64,222; 400 -> 64,232");
  for (uint32_t draws = 192U; draws <= 512U; ++draws) {
    for (const uint32_t previous : {draws, draws - 7U, draws + 7U}) {
      const EarlySubmitFrame frame = SimulateEarlySubmitFrame(64U, draws, previous);
      Require(frame.Parts.size() <= kEarlySubmitMaxPartsPerFrame && !frame.Parts.empty() && frame.Parts[0] == 64U,
              "heavy frame: kickoff at 64 and at most 2 early parts");
      if (frame.Parts.size() == 2U) {
        Require(frame.Parts[1] >= 160U && frame.Parts[1] - frame.Parts[0] >= kEarlySubmitSecondPartMinStrideDraws,
                "heavy frame: part 2 at draw 160 or later, 80 draws or more after the kickoff");
        Require(frame.Tail >= kEarlySubmitSecondPartMinTailDraws - 7U, "heavy frame: part 2 leaves a real tail");
      }
    }
    if (draws >= 250U) {
      const EarlySubmitFrame frame = SimulateEarlySubmitFrame(64U, draws, draws);
      Require(frame.Parts.size() == 2U && frame.Tail >= 90U && frame.Tail == draws - frame.Parts[1],
              "heavy steady frame (>= 250 draws): 2 early parts and 90 draws or more left for EndFrame");
      // Part 2 sits within one draw of the middle of what the kickoff left.
      Require(frame.Parts[1] == std::max(160U, 64U + (draws - 64U) / 2U), "part 2 is halfway through the rest");
    }
  }
  // Draw count jumps: a stale short previous frame, no previous frame, growth.
  Require(parts(64U, 350U, 34U) == Draws({64U, 160U}) && parts(64U, 350U, 0U) == Draws({64U, 160U}),
          "2D -> 3D jump or first frame: parts at 64 and at the 160-draw floor");
  Require(parts(64U, 300U, 170U) == Draws({64U, 202U}),
          "growth past a 170-draw frame: part 2 waits until the frame is 32 draws past the old end");
  Require(parts(64U, 171U, 170U) == Draws{64U} && parts(64U, 201U, 170U) == Draws{64U},
          "a steady scene's jitter past the previous count does not flush a zero-draw tail");
  Require(parts(64U, 150U, 400U) == Draws{64U} && parts(64U, 232U, 400U) == Draws({64U, 232U}),
          "a frame that shrank: no part 2 before the planned draw");
  Require(parts(64U, 100U, 80U) == Draws{81U} && parts(64U, 300U, 80U) == Draws({81U, 161U}),
          "late kickoff (previous frame ended at 80): part 2 keeps 80 draws of distance");
  // config/deko3d_early_submit overrides.
  for (const uint32_t draws : {40U, 150U, 255U}) {
    Require(parts(0U, draws, draws).empty(), "off: no early part below the 256-draw emergency flush");
  }
  Require(parts(0U, 400U, 400U) == Draws{256U} && parts(0U, 600U, 600U) == Draws({256U, 512U}),
          "off: only the emergency flush every 256 draws");
  Require(parts(64U, 380U, 380U, 1U) == Draws{64U} && parts(64U, 150U, 150U, 1U) == Draws{64U} &&
              parts(64U, 40U, 40U, 1U).empty(),
          "max parts 1: the single kickoff schedule, no part 2");
  Require(parts(48U, 380U, 380U) == Draws({48U, 214U}) && parts(48U, 150U, 150U) == Draws{48U} &&
              parts(128U, 380U, 380U) == Draws({128U, 254U}) && parts(128U, 250U, 250U) == Draws({128U, 208U}) &&
              parts(512U, 400U, 400U).empty() && parts(4U, 120U, 120U) == Draws{4U} &&
              parts(4U, 300U, 300U) == Draws({4U, 160U}),
          "configured kickoff draws move part 1; part 2 follows the same plan");
  // Safety guards. The device refusing parts (after the window acquire, GPU
  // marks used up) leaves the counters alone: no part is recorded, none is lost.
  Require(SimulateEarlySubmitFrame(64U, 380U, 380U, 2U, 0U, /*refuseFrom=*/1U).Parts.empty() &&
              SimulateEarlySubmitFrame(64U, 380U, 380U, 2U, 0U, /*refuseFrom=*/1U).Tail == 380U,
          "a refusing device: everything goes with EndFrame");
  Require(SimulateEarlySubmitFrame(64U, 380U, 380U, 2U, 0U, /*refuseFrom=*/100U).Parts == Draws{64U},
          "a device refusing from draw 100: only the kickoff");
  // Command pressure counts as a part: after one before the kickoff a frame
  // gets one more steady-state part at most, 80 draws or more later.
  Require(SimulateEarlySubmitFrame(64U, 380U, 380U, 2U, /*pressureAt=*/20U).Parts == Draws({20U, 200U}) &&
              SimulateEarlySubmitFrame(64U, 150U, 150U, 2U, /*pressureAt=*/20U).Parts == Draws{20U} &&
              SimulateEarlySubmitFrame(64U, 380U, 380U, 2U, /*pressureAt=*/100U).Parts == Draws({64U, 100U}) &&
              SimulateEarlySubmitFrame(64U, 380U, 380U, 2U, /*pressureAt=*/300U).Parts == Draws({64U, 222U, 300U}),
          "command pressure parts count toward the steady-state cap and still fire past it");
  Require(!ShouldSubmitEarlyScenePart(64U, 222U, 0U, 1U, 380U) &&
              !ShouldSubmitEarlyScenePart(64U, 400U, 0U, 1U, 0U) &&
              !ShouldSubmitEarlyScenePart(64U, 222U, 300U, 1U, 380U),
          "no part 2 with no draw since the last flush or with counters that do not add up");
  // Exhaustive: no schedule ever submits an empty part, more than 2 steady
  // parts, a part 2 below draw 160 or within 80 draws of the part before it.
  for (const uint32_t perPart : {4U, 32U, 48U, 64U, 96U, 128U, 512U}) {
    for (uint32_t draws = 0U; draws <= 640U; draws += 3U) {
      for (uint32_t previous = 0U; previous <= 640U; previous += 5U) {
        const EarlySubmitFrame frame = SimulateEarlySubmitFrame(perPart, draws, previous);
        Require(frame.Parts.size() <= kEarlySubmitMaxPartsPerFrame, "at most 2 steady-state early parts");
        Require(draws >= kEarlySubmitSecondPartMinFrameDraws || frame.Parts.size() <= 1U,
                "a frame below 160 draws flushes early once at most");
        Require(frame.Parts.empty() || frame.Parts[0] >= perPart, "the kickoff is not before perPart draws");
        if (frame.Parts.size() == 2U) {
          Require(frame.Parts[1] >= kEarlySubmitSecondPartMinFrameDraws &&
                      frame.Parts[1] - frame.Parts[0] >= kEarlySubmitSecondPartMinStrideDraws,
                  "part 2 respects the floor and the stride");
        }
        Require(SimulateEarlySubmitFrame(perPart, draws, previous, 1U).Parts.size() <= 1U &&
                    (frame.Parts.empty() ||
                     SimulateEarlySubmitFrame(perPart, draws, previous, 1U).Parts == Draws{frame.Parts[0]}),
                "max parts 1 is the same schedule without part 2");
      }
    }
  }
  // The second token of config/deko3d_early_submit_draws (whitespace or comma).
  Require(ParseEarlySubmitMaxParts(false, "", 2U) == 1U && ParseEarlySubmitMaxParts(false, "64 2", 2U) == 1U &&
              ParseEarlySubmitMaxParts(false, "64,2", 2U) == 1U,
          "no file: defaults to 1 early part per frame");
  Require(ParseEarlySubmitMaxParts(true, "", 2U) == 1U && ParseEarlySubmitMaxParts(true, "64", 2U) == 1U &&
              ParseEarlySubmitMaxParts(true, " 64 \r", 2U) == 1U && ParseEarlySubmitMaxParts(true, "on", 2U) == 1U &&
              ParseEarlySubmitMaxParts(true, "0", 2U) == 1U,
          "no second token: defaults to 1 early part per frame");
  Require(ParseEarlySubmitMaxParts(true, "64 1", 2U) == 1U && ParseEarlySubmitMaxParts(true, " 64\t1\r", 2U) == 1U &&
              ParseEarlySubmitMaxParts(true, "on 1", 2U) == 1U && ParseEarlySubmitMaxParts(true, "64 2", 2U) == 2U &&
              ParseEarlySubmitMaxParts(true, "64,2", 2U) == 2U && ParseEarlySubmitMaxParts(true, "64,1", 2U) == 1U,
          "second token (space or comma): overrides the steady-state cap");
  Require(ParseEarlySubmitMaxParts(true, "64 0", 2U) == 1U && ParseEarlySubmitMaxParts(true, "64 9", 2U) == 2U &&
              ParseEarlySubmitMaxParts(true, "64,9", 2U) == 2U &&
              ParseEarlySubmitMaxParts(true, "64 99999999999999999999", 2U) == 2U &&
              ParseEarlySubmitMaxParts(true, "64 x", 2U) == 1U && ParseEarlySubmitMaxParts(true, "64 1x", 2U) == 1U &&
              ParseEarlySubmitMaxParts(true, "64 2 7", 2U) == 2U && ParseEarlySubmitMaxParts(true, "64 1", 0U) == 0U,
          "second token: clamped to 1..cap, other text leaves the default (1)");
  Require(ParseEarlySubmitDraws(true, "64 1") == 64U && ParseEarlySubmitDraws(true, "48 2") == 48U &&
              ParseEarlySubmitDraws(true, "0 2") == 0U && ParseEarlySubmitDraws(true, "64,2") == 64U &&
              ParseEarlySubmitDraws(true, "48,2") == 48U && ParseEarlySubmitDraws(true, "0,2") == 0U,
          "the second token (space or comma) leaves the draws per part alone");
  Require(!ShouldSubmitEarlyScenePart(64U, 64U, 64U, 0U, 80U),
          "first kick skipped when previous frame ended shortly after perPart");
  Require(ShouldSubmitEarlyScenePart(64U, 64U, 64U, 0U, 34U),
          "2D->3D transition exceeding short previousFrameDraws still fires first kickoff");
  Require(ShouldSubmitEarlyScenePart(64U, 64U, 64U, 0U, 0U),
          "first frame with unknown previous count still kicks at perPart");
  Require(!ShouldSubmitEarlyScenePart(64U, 1100U, 500U, kEarlySubmitMaxPartsPerFrame, 2000U),
          "respects max parts per frame cap");
  // Cold-burst GPFIFO safety valve (commandPressureHigh == true).
  Require(ShouldSubmitEarlyScenePart(64U, 20U, 20U, 0U, 34U, /*commandPressureHigh=*/true),
          "command pressure flushes even before perPart draws");
  Require(ShouldSubmitEarlyScenePart(64U, 320U, 1U, kEarlySubmitMaxPartsPerFrame, 400U, /*commandPressureHigh=*/true),
          "command pressure bypasses the steady-state cap");
  Require(ShouldSubmitEarlyScenePart(0U, 10U, 10U, 0U, 100U, /*commandPressureHigh=*/true),
          "command pressure flushes even when early submit is disabled (perPart == 0)");
  Require(!ShouldSubmitEarlyScenePart(64U, 128U, 0U, 1U, 204U, /*commandPressureHigh=*/true),
          "command pressure requires at least 1 draw since last part");
  Require(ShouldSubmitEarlyScenePart(64U, 500U, 1U, kEarlySubmitSafetyMaxPartsPerFrame - 1U, 1000U,
                                     /*commandPressureHigh=*/true),
          "command pressure allows up to kEarlySubmitSafetyMaxPartsPerFrame - 1");
  Require(!ShouldSubmitEarlyScenePart(64U, 500U, 1U, kEarlySubmitSafetyMaxPartsPerFrame, 1000U,
                                      /*commandPressureHigh=*/true),
          "command pressure stops at kEarlySubmitSafetyMaxPartsPerFrame");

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
  // Steady-state early kickoff cap: EarlySubmitPartDraws preserves the configured
  // kickoff draw count (e.g. 64) regardless of total frame draw count, and
  // EarlySubmitPartAllowed allows up to kEarlySubmitMaxPartsPerFrame (2)
  // mid-frame submissions before the final EndFrame flush.
  Require(EarlySubmitPartDraws(0U, 5000U) == 0U, "off stays off");
  Require(EarlySubmitPartDraws(64U, 0U) == 64U && EarlySubmitPartDraws(64U, 100U) == 64U &&
              EarlySubmitPartDraws(64U, 5000U) == 64U &&
              EarlySubmitPartDraws(96U, 0U) == 96U && EarlySubmitPartDraws(96U, 900U) == 96U &&
              EarlySubmitPartDraws(32U, 0U) == 32U && EarlySubmitPartDraws(32U, 300U) == 32U,
          "configured kickoff threshold is preserved across small and large frames");
  Require(EarlySubmitPartAllowed(0U, 0U, 64U, true) && EarlySubmitPartAllowed(1U, 2U, 64U, true) &&
              !EarlySubmitPartAllowed(kEarlySubmitMaxPartsPerFrame, 0U, 64U, true),
          "at most kEarlySubmitMaxPartsPerFrame (2) steady-state early parts per frame");
  Require(!EarlySubmitPartAllowed(1U, 63U, 64U, true) && EarlySubmitPartAllowed(1U, 62U, 64U, true),
          "part 2 is refused as well when its two marks would not fit");
  Require(EarlySubmitPartAllowed(kEarlySubmitMaxPartsPerFrame, 0U, 64U, true, /*commandPressureHigh=*/true) &&
              EarlySubmitPartAllowed(kEarlySubmitSafetyMaxPartsPerFrame - 1U, 0U, 64U, true,
                                     /*commandPressureHigh=*/true) &&
              !EarlySubmitPartAllowed(kEarlySubmitSafetyMaxPartsPerFrame, 0U, 64U, true,
                                      /*commandPressureHigh=*/true),
          "command pressure allows up to kEarlySubmitSafetyMaxPartsPerFrame (12) parts per frame");
  Require(!EarlySubmitPartAllowed(0U, 63U, 64U, true) && EarlySubmitPartAllowed(0U, 63U, 64U, false),
          "the marks only count when the GPU timer is there");
  // 12 lists of 48 bytes on top of a frame's 250 bytes stay inside one
  // 992-byte chunk of control memory.
  Require(kEarlySubmitSafetyMaxPartsPerFrame * 48U + 250U <= 992U,
          "all safety-valve parts' control memory still fits one 992-byte chunk");
  // The comparison cycle knows the variant.
  const auto cycle = Fast::PicaAbCycle::ParseConfig("8 prepass submit");
  Require(cycle.Variants.size() == 2U && cycle.Variants[1].Bits == Fast::PicaAbCycle::kEarlySubmit,
          "comparison cycle variant \"submit\"");
}

// Track 3 Wave D2a. A frame run through both early-submit hooks the way the
// console backend calls them: before each draw the aligned part 2
// (PlanAlignedSecondScenePart, MaybeSubmitAlignedScenePart), after it the
// schedule of the parts that follow a draw (ShouldSubmitEarlyScenePart).
// `drainedBefore(draw)` tells whether the start of the 1-based draw is a
// drained boundary (a DkBarrier_Full recorded, no render target write since).
struct AlignedSubmitFrame {
  std::vector<uint32_t> Parts;  // recorded draws at each early part
  uint32_t AlignedAt = 0;       // recorded draws at the aligned part 2 (0: none)
  uint32_t Misses = 0;          // windows that passed without a drained boundary
  uint32_t MidPassBarriers = 0; // parts submitted with a dirty render target
  uint32_t Tail = 0;            // draws left for the EndFrame flush
};
template <typename DrainedBefore>
AlignedSubmitFrame SimulateAlignedSubmitFrame(uint32_t perPart, uint32_t draws, uint32_t previousFrameDraws,
                                              Fast::Deko3d::EarlySubmitFrameParts frameParts,
                                              DrainedBefore &&drainedBefore, uint32_t pressureAt = 0U) {
  using namespace Fast::Deko3d;
  AlignedSubmitFrame frame;
  uint32_t sincePart = 0U;
  uint32_t parts = 0U;
  bool settled = false;
  for (uint32_t draw = 1U; draw <= draws; ++draw) {
    if (frameParts.AlignedSecondPart && !settled) {
      const bool drained = drainedBefore(draw);
      const EarlySubmitAlignedStep step =
          PlanAlignedSecondScenePart(perPart, draw - 1U, sincePart, parts, previousFrameDraws, drained);
      if (step == EarlySubmitAlignedStep::Expired) {
        settled = true;
        ++frame.Misses;
      } else if (step == EarlySubmitAlignedStep::Submit) {
        Require(drained, "an aligned part is only submitted at a drained boundary");
        Require(sincePart > 0U, "an aligned part is never empty");
        frame.Parts.push_back(draw - 1U);
        frame.AlignedAt = draw - 1U;
        sincePart = 0U;
        ++parts;
        settled = true;
      }
    }
    ++sincePart; // the draw is recorded: the render target is dirty
    const bool pressure = draw == pressureAt || IsEarlySubmitCommandPressureHigh(0U, perPart, sincePart);
    if (perPart == 0U && !pressure) {
      continue;
    }
    if (!ShouldSubmitEarlyScenePart(perPart, draw, sincePart, parts, previousFrameDraws, pressure,
                                    frameParts.PostDrawMaxParts)) {
      continue;
    }
    frame.Parts.push_back(draw);
    ++frame.MidPassBarriers; // Device::Submit() drains the dirty target first
    sincePart = 0U;
    ++parts;
  }
  frame.Tail = sincePart;
  return frame;
}

// Samples for the adaptive controller, in microseconds.
Fast::Deko3d::EarlySubmitGpuSample AdaptiveSample(uint32_t draws, uint64_t idleUs, uint64_t busyUs,
                                                  uint64_t barrierUs) {
  return {draws, idleUs * 1000U, busyUs * 1000U, barrierUs * 1000U};
}
// Feeds `count` equal samples; the last event that was not None.
Fast::Deko3d::EarlySubmitAdaptiveEvent FeedAdaptive(Fast::Deko3d::EarlySubmitAdaptiveController &controller,
                                                    uint32_t count, uint32_t draws, uint64_t idleUs,
                                                    uint64_t busyUs, uint64_t barrierUs) {
  using namespace Fast::Deko3d;
  EarlySubmitAdaptiveEvent last = EarlySubmitAdaptiveEvent::None;
  for (uint32_t i = 0U; i < count; ++i) {
    const EarlySubmitAdaptiveEvent event = controller.Observe(AdaptiveSample(draws, idleUs, busyUs, barrierUs));
    if (event != EarlySubmitAdaptiveEvent::None) {
      last = event;
    }
  }
  return last;
}
// A controller that has just raised the cap on the heavy scene the console
// reported (busy 13.0 ms, idle 2.9 ms, barrier 0.02 ms) and is past the
// frames it skips after the change.
Fast::Deko3d::EarlySubmitAdaptiveController RaisedAdaptiveController(uint64_t idleUs = 2900U,
                                                                     uint64_t busyUs = 13000U,
                                                                     uint64_t barrierUs = 20U) {
  using namespace Fast::Deko3d;
  EarlySubmitAdaptiveController controller;
  Require(FeedAdaptive(controller, kEarlySubmitAdaptiveWindowFrames, 320U, idleUs, busyUs, barrierUs) ==
              EarlySubmitAdaptiveEvent::Raised,
          "adaptive: the heavy idle scene raises the cap");
  Require(FeedAdaptive(controller, kEarlySubmitAdaptiveSettleFrames, 320U, idleUs, busyUs, barrierUs) ==
              EarlySubmitAdaptiveEvent::None,
          "adaptive: the frames in flight at the raise are skipped");
  return controller;
}

// Track 3 Wave D2a: config/deko3d_early_submit's second token, the
// boundary-aligned part 2 and the adaptive cap.
void TestEarlySubmitAlignedAndAdaptive() {
  using namespace Fast::Deko3d;
  using Mode = EarlySubmitPartsMode;
  using Step = EarlySubmitAlignedStep;
  using Event = EarlySubmitAdaptiveEvent;
  using Draws = std::vector<uint32_t>;

  // ---- config: numeric second token verbatim, "auto", "aligned", "0" ----
  {
    const EarlySubmitPartsPolicy kAuto{Mode::Auto, 1U};
    const EarlySubmitPartsPolicy kAligned{Mode::Aligned, 1U};
    const EarlySubmitPartsPolicy kFixed1{Mode::Fixed, 1U};
    const EarlySubmitPartsPolicy kFixed2{Mode::Fixed, 2U};
    static_assert(kEarlySubmitDefaultPartsMode == Mode::Auto);
    static_assert(ParseEarlySubmitPartsPolicy(false, "") == EarlySubmitPartsPolicy{Mode::Auto, 1U});
    static_assert(ParseEarlySubmitPartsPolicy(true, "64 2") == EarlySubmitPartsPolicy{Mode::Fixed, 2U});
    static_assert(ParseEarlySubmitPartsPolicy(true, "64 aligned") == EarlySubmitPartsPolicy{Mode::Aligned, 1U});
    Require(EarlySubmitPartsPolicy{} == kAuto, "policy: the default is auto with the single kickoff after a draw");
    Require(ParseEarlySubmitPartsPolicy(false, "") == kAuto && ParseEarlySubmitPartsPolicy(false, "64 2") == kAuto &&
                ParseEarlySubmitPartsPolicy(false, "64 aligned") == kAuto,
            "policy: no file is auto, whatever the text");
    Require(ParseEarlySubmitPartsPolicy(true, "") == kAuto && ParseEarlySubmitPartsPolicy(true, "64") == kAuto &&
                ParseEarlySubmitPartsPolicy(true, " 64 \r") == kAuto && ParseEarlySubmitPartsPolicy(true, "1") == kAuto &&
                ParseEarlySubmitPartsPolicy(true, "on") == kAuto,
            "policy: no second token is auto");
    Require(ParseEarlySubmitPartsPolicy(true, "0") == kAuto && ParseEarlySubmitPartsPolicy(true, "0\r") == kAuto &&
                ParseEarlySubmitDraws(true, "0") == 0U && ParseEarlySubmitDraws(true, "0 auto") == 0U &&
                ParseEarlySubmitDraws(true, "0 aligned") == 0U && ParseEarlySubmitDraws(true, "0 2") == 0U,
            "policy: 0 is still off, with any second token");
    Require(ParseEarlySubmitPartsPolicy(true, "64 1") == kFixed1 && ParseEarlySubmitPartsPolicy(true, "64,1") == kFixed1 &&
                ParseEarlySubmitPartsPolicy(true, " 64\t1\r") == kFixed1 &&
                ParseEarlySubmitPartsPolicy(true, "on 1") == kFixed1 &&
                ParseEarlySubmitPartsPolicy(true, "64 0") == kFixed1,
            "policy: a numeric second token of 1 (or 0) is the fixed single kickoff");
    Require(ParseEarlySubmitPartsPolicy(true, "64 2") == kFixed2 && ParseEarlySubmitPartsPolicy(true, "64,2") == kFixed2 &&
                ParseEarlySubmitPartsPolicy(true, "48 2") == kFixed2 && ParseEarlySubmitPartsPolicy(true, "0 2") == kFixed2 &&
                ParseEarlySubmitPartsPolicy(true, "64 9") == kFixed2 &&
                ParseEarlySubmitPartsPolicy(true, "64 99999999999999999999") == kFixed2 &&
                ParseEarlySubmitPartsPolicy(true, "64 2 7") == kFixed2,
            "policy: a numeric second token of 2 or more is the fixed two-part schedule");
    for (const std::string_view line : {"64 1", "64 2", "64,2", "64 0", "64 9", "48 2", "0 2", "on 1", "64 2 7",
                                        " 64\t1\r", "64 99999999999999999999"}) {
      const EarlySubmitPartsPolicy policy = ParseEarlySubmitPartsPolicy(true, line);
      Require(policy.Mode == Mode::Fixed && policy.FixedParts == ParseEarlySubmitMaxParts(true, line),
              "policy: a numeric second token keeps the cap ParseEarlySubmitMaxParts gave it");
      Require(PlanEarlySubmitFrameParts(policy, 1U) == EarlySubmitFrameParts{policy.FixedParts, false} &&
                  PlanEarlySubmitFrameParts(policy, 2U) == EarlySubmitFrameParts{policy.FixedParts, false},
              "policy: a fixed cap never aligns and ignores the adaptive controller");
    }
    Require(ParseEarlySubmitPartsPolicy(true, "64 auto") == kAuto && ParseEarlySubmitPartsPolicy(true, "64,auto") == kAuto &&
                ParseEarlySubmitPartsPolicy(true, "64 AUTO") == kAuto &&
                ParseEarlySubmitPartsPolicy(true, " 64\tAuto\r") == kAuto &&
                ParseEarlySubmitPartsPolicy(true, "auto") == kAuto && ParseEarlySubmitPartsPolicy(true, "auto auto") == kAuto,
            "policy: auto, in any letter case, as the second or the only token");
    Require(ParseEarlySubmitPartsPolicy(true, "64 aligned") == kAligned &&
                ParseEarlySubmitPartsPolicy(true, "64,aligned") == kAligned &&
                ParseEarlySubmitPartsPolicy(true, "64 Aligned\r") == kAligned &&
                ParseEarlySubmitPartsPolicy(true, "aligned") == kAligned &&
                ParseEarlySubmitPartsPolicy(true, "auto aligned") == kAligned &&
                ParseEarlySubmitPartsPolicy(true, "64 aligned 2") == kAligned &&
                ParseEarlySubmitPartsPolicy(true, "aligned x") == kAligned,
            "policy: aligned, in any letter case, as the second or the only token");
    Require(ParseEarlySubmitPartsPolicy(true, "aligned 2") == kFixed2 && ParseEarlySubmitPartsPolicy(true, "auto 1") == kFixed1,
            "policy: a numeric second token wins over a keyword in the first");
    Require(ParseEarlySubmitPartsPolicy(true, "64 x") == kAuto && ParseEarlySubmitPartsPolicy(true, "64 1x") == kAuto &&
                ParseEarlySubmitPartsPolicy(true, "64 autox") == kAuto &&
                ParseEarlySubmitPartsPolicy(true, "64 alignedd") == kAuto &&
                ParseEarlySubmitPartsPolicy(true, "64 aut") == kAuto && ParseEarlySubmitPartsPolicy(true, "64 -2") == kAuto,
            "policy: other text leaves the default");
    Require(ParseEarlySubmitDraws(true, "64 auto") == 64U && ParseEarlySubmitDraws(true, "48 aligned") == 48U &&
                ParseEarlySubmitDraws(true, "48,auto") == 48U && ParseEarlySubmitDraws(true, "auto") == 64U &&
                ParseEarlySubmitDraws(true, "aligned") == 64U,
            "policy: the keywords leave the draws per part alone (a keyword alone is on, 64 draws)");
    Require(ParseEarlySubmitMaxParts(true, "64 auto") == 1U && ParseEarlySubmitMaxParts(true, "64 aligned") == 1U,
            "policy: the numeric cap of a keyword line is the kickoff");
    Require(ParseEarlySubmitPartsPolicy(true, "64 2", 0U) == EarlySubmitPartsPolicy{Mode::Fixed, 0U} &&
                ParseEarlySubmitPartsPolicy(true, "64 auto", 0U) == EarlySubmitPartsPolicy{Mode::Auto, 0U} &&
                PlanEarlySubmitFrameParts(ParseEarlySubmitPartsPolicy(true, "64 auto", 0U), 2U) ==
                    EarlySubmitFrameParts{0U, false} &&
                PlanEarlySubmitFrameParts(ParseEarlySubmitPartsPolicy(true, "64 aligned", 0U), 2U) ==
                    EarlySubmitFrameParts{0U, false},
            "policy: a cap of 0 parts allows nothing in any mode");
    Require(PlanEarlySubmitFrameParts(kAuto, 1U) == EarlySubmitFrameParts{1U, false} &&
                PlanEarlySubmitFrameParts(kAuto, 0U) == EarlySubmitFrameParts{1U, false},
            "frame parts: auto at cap 1 is exactly the single kickoff schedule");
    Require(PlanEarlySubmitFrameParts(kAuto, 2U) == EarlySubmitFrameParts{1U, true},
            "frame parts: auto at cap 2 keeps one part after a draw and aligns part 2");
    Require(PlanEarlySubmitFrameParts(kAligned, 1U) == EarlySubmitFrameParts{1U, true} &&
                PlanEarlySubmitFrameParts(kAligned, 2U) == EarlySubmitFrameParts{1U, true},
            "frame parts: aligned always aligns part 2, whatever the controller says");
    Require(PlanEarlySubmitFrameParts(kFixed1, 2U) == EarlySubmitFrameParts{1U, false} &&
                PlanEarlySubmitFrameParts(kFixed2, 1U) == EarlySubmitFrameParts{2U, false},
            "frame parts: the numeric caps are the old schedules");
    Require(EarlySubmitTokenIs("AUTO", "auto") && EarlySubmitTokenIs("aLiGnEd", "aligned") &&
                !EarlySubmitTokenIs("aut", "auto") && !EarlySubmitTokenIs("autos", "auto") &&
                !EarlySubmitTokenIs("", "auto") && EarlySubmitTokenIs("", ""),
            "policy: keyword match is exact apart from letter case");
  }

  // ---- the aligned part 2: the decision at one boundary ----
  {
    static_assert(kEarlySubmitAlignedWindowDraws == 24U);
    static_assert(PlanAlignedSecondScenePart(64U, 222U, 158U, 1U, 380U, true) == Step::Submit);
    // Not armed: off, before the kickoff, parts used up, nothing since the flush.
    Require(PlanAlignedSecondScenePart(0U, 222U, 158U, 1U, 380U, true) == Step::NotArmed &&
                PlanAlignedSecondScenePart(64U, 222U, 222U, 0U, 380U, true) == Step::NotArmed &&
                PlanAlignedSecondScenePart(64U, 222U, 158U, 2U, 380U, true) == Step::NotArmed &&
                PlanAlignedSecondScenePart(64U, 222U, 158U, 3U, 380U, true) == Step::NotArmed &&
                PlanAlignedSecondScenePart(64U, 222U, 0U, 1U, 380U, true) == Step::NotArmed &&
                PlanAlignedSecondScenePart(64U, 222U, 300U, 1U, 380U, true) == Step::NotArmed,
            "aligned: not armed when off, before the kickoff, after 2 parts or with nothing recorded since the flush");
    // 380-draw steady frame, kickoff at 64: the unaligned schedule plans draw 222.
    Require(PlanEarlySubmitSecondPartDraw(64U, 380U) == 222U, "aligned: the window of a 380-draw frame opens at 222");
    for (const bool drained : {false, true}) {
      Require(PlanAlignedSecondScenePart(64U, 100U, 36U, 1U, 380U, drained) == Step::Early &&
                  PlanAlignedSecondScenePart(64U, 159U, 95U, 1U, 380U, drained) == Step::Early &&
                  PlanAlignedSecondScenePart(64U, 221U, 157U, 1U, 380U, drained) == Step::Early,
              "aligned: no part before the planned draw, drained or not");
      Require(PlanAlignedSecondScenePart(64U, 247U, 183U, 1U, 380U, drained) == Step::Expired &&
                  PlanAlignedSecondScenePart(64U, 300U, 236U, 1U, 380U, drained) == Step::Expired &&
                  PlanAlignedSecondScenePart(64U, 379U, 315U, 1U, 380U, drained) == Step::Expired,
              "aligned: no part once 24 draws have passed since the planned draw, drained or not");
    }
    for (uint32_t recorded = 222U; recorded <= 246U; ++recorded) {
      Require(PlanAlignedSecondScenePart(64U, recorded, recorded - 64U, 1U, 380U, false) == Step::Waiting &&
                  PlanAlignedSecondScenePart(64U, recorded, recorded - 64U, 1U, 380U, true) == Step::Submit,
              "aligned: in the window (planned draw + 0..24) a drained boundary submits, any other waits");
    }
    // The 80-draw stride and the 160-draw floor hold (late kickoff at 120).
    Require(PlanAlignedSecondScenePart(64U, 199U, 79U, 1U, 0U, true) == Step::Early &&
                PlanAlignedSecondScenePart(64U, 200U, 80U, 1U, 0U, true) == Step::Submit &&
                PlanAlignedSecondScenePart(4U, 159U, 155U, 1U, 0U, true) == Step::Early &&
                PlanAlignedSecondScenePart(4U, 160U, 156U, 1U, 0U, true) == Step::Submit,
            "aligned: never within 80 draws of the last flush nor before draw 160");
    // A frame about to end: 200 previous draws, window 160..184, tail short from 169.
    Require(PlanAlignedSecondScenePart(64U, 168U, 104U, 1U, 200U, true) == Step::Submit &&
                PlanAlignedSecondScenePart(64U, 169U, 105U, 1U, 200U, true) == Step::TailShort &&
                PlanAlignedSecondScenePart(64U, 184U, 120U, 1U, 200U, true) == Step::TailShort &&
                PlanAlignedSecondScenePart(64U, 184U, 120U, 1U, 200U, false) == Step::TailShort &&
                PlanAlignedSecondScenePart(64U, 185U, 121U, 1U, 200U, true) == Step::Expired,
            "aligned: no part with fewer than 32 predicted draws left");
    // An emergency flush at draw 20 counts as the kickoff: window from 200.
    Require(PlanAlignedSecondScenePart(64U, 199U, 179U, 1U, 380U, true) == Step::Early &&
                PlanAlignedSecondScenePart(64U, 200U, 180U, 1U, 380U, true) == Step::Submit &&
                PlanAlignedSecondScenePart(64U, 224U, 204U, 1U, 380U, true) == Step::Submit &&
                PlanAlignedSecondScenePart(64U, 225U, 205U, 1U, 380U, true) == Step::Expired,
            "aligned: the window follows the frame's last flush");
    Require(PlanAlignedSecondScenePart(64U, ~uint32_t{0}, ~uint32_t{0} - 64U, 1U, ~uint32_t{0}, true) != Step::Submit,
            "aligned: saturated counters do not submit");
  }

  // ---- the aligned part 2: whole frames ----
  {
    const EarlySubmitFrameParts kAlignedParts{1U, true};  // "aligned", or "auto" at cap 2
    const EarlySubmitFrameParts kSingle{1U, false};       // "64 1", or "auto" at cap 1
    const EarlySubmitFrameParts kNaiveTwo{2U, false};     // "64 2"
    const auto never = [](uint32_t) { return false; };
    const auto always = [](uint32_t) { return true; };
    const auto at = [](std::vector<uint32_t> boundaries) {
      return [boundaries](uint32_t draw) {
        return std::find(boundaries.begin(), boundaries.end(), draw) != boundaries.end();
      };
    };
    // The fixed caps are the old schedules, draw for draw.
    for (const uint32_t draws : {40U, 150U, 192U, 250U, 300U, 380U, 400U}) {
      Require(SimulateAlignedSubmitFrame(64U, draws, draws, kSingle, always).Parts ==
                      SimulateEarlySubmitFrame(64U, draws, draws, 1U).Parts &&
                  SimulateAlignedSubmitFrame(64U, draws, draws, kNaiveTwo, always).Parts ==
                      SimulateEarlySubmitFrame(64U, draws, draws, 2U).Parts,
              "fixed caps: \"64 1\" and \"64 2\" keep their schedules whatever the boundaries are");
    }
    // The barrier each schedule adds: the unaligned part 2 pays a second
    // mid-pass drain, the aligned one pays none.
    {
      const AlignedSubmitFrame naive = SimulateAlignedSubmitFrame(64U, 380U, 380U, kNaiveTwo, always);
      const AlignedSubmitFrame single = SimulateAlignedSubmitFrame(64U, 380U, 380U, kSingle, always);
      const AlignedSubmitFrame aligned = SimulateAlignedSubmitFrame(64U, 380U, 380U, kAlignedParts, at({240U}));
      Require(naive.Parts == Draws({64U, 222U}) && naive.MidPassBarriers == 2U,
              "\"64 2\": part 2 after draw 222 drains a dirty target (2 mid-pass barriers)");
      Require(single.Parts == Draws{64U} && single.MidPassBarriers == 1U, "\"64 1\": the kickoff's drain only");
      Require(aligned.Parts == Draws({64U, 239U}) && aligned.AlignedAt == 239U && aligned.Misses == 0U &&
                  aligned.MidPassBarriers == single.MidPassBarriers && aligned.Tail == 141U,
              "aligned: part 2 before draw 240 (239 recorded), no barrier beyond the kickoff's");
    }
    // The window of a 380-draw frame: boundaries before draws 223..247.
    Require(SimulateAlignedSubmitFrame(64U, 380U, 380U, kAlignedParts, at({223U})).Parts == Draws({64U, 222U}) &&
                SimulateAlignedSubmitFrame(64U, 380U, 380U, kAlignedParts, at({247U})).Parts == Draws({64U, 246U}) &&
                SimulateAlignedSubmitFrame(64U, 380U, 380U, kAlignedParts, at({230U, 240U})).Parts == Draws({64U, 229U}) &&
                SimulateAlignedSubmitFrame(64U, 380U, 380U, kAlignedParts, at({100U, 200U, 222U, 236U})).Parts ==
                    Draws({64U, 235U}),
            "aligned: the first drained boundary in the window takes the part");
    {
      const AlignedSubmitFrame early = SimulateAlignedSubmitFrame(64U, 380U, 380U, kAlignedParts, at({100U, 200U, 222U}));
      const AlignedSubmitFrame late = SimulateAlignedSubmitFrame(64U, 380U, 380U, kAlignedParts, at({248U, 300U, 379U}));
      const AlignedSubmitFrame none = SimulateAlignedSubmitFrame(64U, 380U, 380U, kAlignedParts, never);
      for (const AlignedSubmitFrame *frame : {&early, &late, &none}) {
        Require(frame->Parts == Draws{64U} && frame->AlignedAt == 0U && frame->Misses == 1U &&
                    frame->MidPassBarriers == 1U && frame->Tail == 316U,
                "aligned: no drained boundary in the window skips part 2 (one miss, the single-part frame)");
      }
    }
    // Light frames never get a part 2 and never count a miss.
    for (uint32_t draws = 0U; draws <= 191U; ++draws) {
      const AlignedSubmitFrame frame = SimulateAlignedSubmitFrame(64U, draws, draws, kAlignedParts, always);
      Require(frame.AlignedAt == 0U && frame.Misses == 0U &&
                  frame.Parts == SimulateEarlySubmitFrame(64U, draws, draws, 1U).Parts,
              "aligned: a steady frame below 192 draws is the single-part frame");
    }
    Require(SimulateAlignedSubmitFrame(64U, 192U, 192U, kAlignedParts, always).Parts == Draws({64U, 160U}),
            "aligned: a steady 192-draw frame has its part 2 at 160 when that boundary is drained");
    // An emergency flush before the kickoff: one aligned part more at most.
    Require(SimulateAlignedSubmitFrame(64U, 380U, 380U, kAlignedParts, always, /*pressureAt=*/20U).Parts ==
                    Draws({20U, 200U}) &&
                SimulateAlignedSubmitFrame(64U, 380U, 380U, kAlignedParts, never, /*pressureAt=*/20U).Parts ==
                    Draws{20U} &&
                SimulateAlignedSubmitFrame(64U, 380U, 380U, kAlignedParts, at({240U}), /*pressureAt=*/300U).Parts ==
                    Draws({64U, 239U, 300U}),
            "aligned: command pressure parts count toward the cap and still fire past it");
    // Off: nothing but the emergency flush.
    Require(SimulateAlignedSubmitFrame(0U, 400U, 400U, kAlignedParts, always).Parts == Draws{256U} &&
                SimulateAlignedSubmitFrame(0U, 400U, 400U, kAlignedParts, always).AlignedAt == 0U,
            "aligned: early submit off sends no aligned part");

    // Exhaustive. With no drained boundary the frame is the single-part frame;
    // with every boundary drained part 2 sits where the unaligned schedule
    // put it whenever that draw is inside the window and not the frame's
    // last; with any pattern the part respects floor, stride, window and
    // boundary, and adds no barrier.
    uint32_t alignedFrames = 0U;
    uint32_t missedFrames = 0U;
    for (const uint32_t perPart : {4U, 32U, 48U, 64U, 96U, 128U, 512U}) {
      for (uint32_t draws = 0U; draws <= 640U; draws += 3U) {
        for (uint32_t previous = 0U; previous <= 640U; previous += 5U) {
          const EarlySubmitFrame single = SimulateEarlySubmitFrame(perPart, draws, previous, 1U);
          const EarlySubmitFrame naive = SimulateEarlySubmitFrame(perPart, draws, previous, 2U);
          const AlignedSubmitFrame dry = SimulateAlignedSubmitFrame(perPart, draws, previous, kAlignedParts, never);
          Require(dry.Parts == single.Parts && dry.AlignedAt == 0U && dry.Misses <= 1U && dry.Tail == single.Tail &&
                      dry.MidPassBarriers == single.Parts.size(),
                  "aligned: without a drained boundary the schedule is exactly the single-part schedule");
          const AlignedSubmitFrame wet = SimulateAlignedSubmitFrame(perPart, draws, previous, kAlignedParts, always);
          const bool naiveInWindow =
              naive.Parts.size() == 2U && naive.Parts[1] < draws &&
              naive.Parts[1] - PlanEarlySubmitSecondPartDraw(naive.Parts[0], previous) <= kEarlySubmitAlignedWindowDraws;
          Require(naiveInWindow ? (wet.Parts == naive.Parts && wet.AlignedAt == naive.Parts[1])
                                : (wet.Parts == single.Parts && wet.AlignedAt == 0U),
                  "aligned: with every boundary drained part 2 is the unaligned part 2 when that is in the window");
          // A deterministic pattern of sparse boundaries.
          uint32_t seed = perPart * 2654435761U + draws * 40503U + previous * 9176U + 1U;
          const uint32_t density = 2U + (draws + previous) % 29U;
          const auto sparse = [seed, density](uint32_t draw) {
            uint32_t x = seed ^ (draw * 2246822519U);
            x ^= x >> 15U;
            x *= 2654435761U;
            x ^= x >> 13U;
            return x % density == 0U;
          };
          const AlignedSubmitFrame frame = SimulateAlignedSubmitFrame(perPart, draws, previous, kAlignedParts, sparse);
          Require(frame.Parts.size() <= kEarlySubmitMaxPartsPerFrame, "aligned: at most 2 steady-state early parts");
          Require(frame.MidPassBarriers == single.Parts.size(), "aligned: never a barrier beyond the single-part frame's");
          Require(!(frame.AlignedAt != 0U && frame.Misses != 0U) && frame.Misses <= 1U,
                  "aligned: a frame has its part 2 or one miss, not both");
          if (frame.AlignedAt != 0U) {
            ++alignedFrames;
            Require(frame.Parts.size() == 2U && frame.Parts[0] == single.Parts[0] && frame.Parts[1] == frame.AlignedAt,
                    "aligned: the kickoff is unchanged and part 2 follows it");
            Require(sparse(frame.AlignedAt + 1U), "aligned: part 2 sits at a drained boundary");
            const uint32_t planned = PlanEarlySubmitSecondPartDraw(frame.Parts[0], previous);
            Require(frame.AlignedAt >= kEarlySubmitSecondPartMinFrameDraws &&
                        frame.AlignedAt - frame.Parts[0] >= kEarlySubmitSecondPartMinStrideDraws &&
                        frame.AlignedAt >= planned && frame.AlignedAt - planned <= kEarlySubmitAlignedWindowDraws,
                    "aligned: part 2 respects the floor, the stride and the 24-draw window");
            Require(frame.Tail >= 1U && frame.Tail == draws - frame.AlignedAt, "aligned: part 2 leaves draws for EndFrame");
            for (uint32_t draw = planned + 1U; draw <= frame.AlignedAt; ++draw) {
              Require(!sparse(draw) || IsEarlySubmitSecondPartTailShort(draw - 1U, previous),
                      "aligned: no earlier drained boundary of the window was passed over");
            }
          } else {
            Require(frame.Parts == single.Parts, "aligned: no part 2 leaves the single-part frame");
            missedFrames += frame.Misses;
          }
        }
      }
    }
    Require(alignedFrames > 1000U && missedFrames > 1000U, "aligned: the sweep covers hits and misses");
  }

  // ---- the adaptive cap ----
  {
    static_assert(kEarlySubmitAdaptiveWindowFrames == 32U && kEarlySubmitAdaptiveSettleFrames == 4U);
    static_assert(kEarlySubmitAdaptiveMinFrameDraws == 192U);
    static_assert(kEarlySubmitAdaptiveRaiseIdleNs == 1'000'000U);
    static_assert(kEarlySubmitAdaptiveHoldoffBaseFrames == 300U && kEarlySubmitAdaptiveHoldoffMaxShift == 5U);
    static_assert(kEarlySubmitAdaptiveStableWindows == 8U && kEarlySubmitAdaptiveLightResetFrames == 120U);
    // Usable in a constant expression (no state outside the object).
    static_assert([]() constexpr {
      EarlySubmitAdaptiveController controller;
      EarlySubmitAdaptiveEvent last = EarlySubmitAdaptiveEvent::None;
      for (uint32_t i = 0U; i < 32U; ++i) {
        last = controller.Observe({320U, 2'900'000U, 13'000'000U, 20'000U});
      }
      return last == EarlySubmitAdaptiveEvent::Raised && controller.MaxParts() == 2U;
    }());

    const uint32_t kWindow = kEarlySubmitAdaptiveWindowFrames;
    {
      EarlySubmitAdaptiveController controller;
      Require(controller.MaxParts() == 1U && !controller.Probing() && controller.HoldoffFrames() == 0U &&
                  controller.Raises() == 0U && controller.Rollbacks() == 0U,
              "adaptive: starts at 1 part");
    }
    // 1 -> 2 on the heavy scenes the console reported: busy 12.7..13.6 ms with
    // idle 2.6..3.4 ms (no busy cap), on the 32nd frame and not before.
    for (const auto &scene : {std::array<uint64_t, 2>{2600U, 12700U}, std::array<uint64_t, 2>{2900U, 13000U},
                              std::array<uint64_t, 2>{3400U, 13600U}, std::array<uint64_t, 2>{1000U, 13000U},
                              std::array<uint64_t, 2>{1000U, 10000U}, std::array<uint64_t, 2>{1500U, 16000U},
                              std::array<uint64_t, 2>{2000U, 30000U}}) {
      EarlySubmitAdaptiveController controller;
      Require(FeedAdaptive(controller, kWindow - 1U, 320U, scene[0], scene[1], 20U) == Event::None &&
                  controller.MaxParts() == 1U,
              "adaptive: no raise before a full window of 32 heavy frames");
      Require(controller.Observe(AdaptiveSample(320U, scene[0], scene[1], 20U)) == Event::Raised &&
                  controller.MaxParts() == 2U && controller.Probing() && controller.Raises() == 1U &&
                  controller.HoldoffFrames() == 0U,
              "adaptive: sustained idle >= 1.00 ms raises to 2 parts, also at busy 13 ms and above");
      Require(controller.Baseline() ==
                  EarlySubmitAdaptiveController::Means{scene[0] * 1000U, scene[1] * 1000U, 20'000U},
              "adaptive: the raising window is the baseline");
    }
    // Below the threshold, or not sustained: no raise.
    {
      EarlySubmitAdaptiveController controller;
      Require(FeedAdaptive(controller, 10U * kWindow, 320U, 999U, 13000U, 20U) == Event::None &&
                  controller.MaxParts() == 1U,
              "adaptive: mean idle of 0.999 ms does not raise");
      Require(FeedAdaptive(controller, 10U * kWindow, 320U, 0U, 9000U, 20U) == Event::None && controller.MaxParts() == 1U,
              "adaptive: a scene without idle time stays at 1 part");
    }
    {
      // One 40 ms wait in a window of busy frames: mean 1.25 ms, 1 frame of 32.
      EarlySubmitAdaptiveController controller;
      (void)FeedAdaptive(controller, kWindow - 1U, 320U, 0U, 13000U, 20U);
      Require(controller.Observe(AdaptiveSample(320U, 40000U, 13000U, 20U)) == Event::None &&
                  controller.MaxParts() == 1U,
              "adaptive: one long wait in a window is not sustained idle");
    }
    {
      // 16 of 32 frames at 2.0 ms (mean 1.0 ms): sustained; 15 of 32 at 2.2 ms (mean 1.03 ms): not.
      EarlySubmitAdaptiveController half;
      EarlySubmitAdaptiveController less;
      Event halfEvent = Event::None;
      Event lessEvent = Event::None;
      for (uint32_t i = 0U; i < kWindow; ++i) {
        halfEvent = half.Observe(AdaptiveSample(320U, i % 2U == 0U ? 2000U : 0U, 13000U, 20U));
        lessEvent = less.Observe(AdaptiveSample(320U, i < 15U ? 2200U : 0U, 13000U, 20U));
      }
      Require(halfEvent == Event::Raised && half.MaxParts() == 2U, "adaptive: half the window idle >= 1 ms is sustained");
      Require(lessEvent == Event::None && less.MaxParts() == 1U, "adaptive: fewer than half the frames idle is not");
    }
    // Light frames (< 192 draws) and hitches (busy > 33.3 ms) are not counted.
    {
      EarlySubmitAdaptiveController controller;
      Require(FeedAdaptive(controller, 1000U, 191U, 3000U, 13000U, 20U) == Event::None && controller.MaxParts() == 1U,
              "adaptive: frames below 192 draws never raise");
      Require(FeedAdaptive(controller, kWindow, 192U, 3000U, 13000U, 20U) == Event::Raised,
              "adaptive: frames of 192 draws do");
    }
    {
      EarlySubmitAdaptiveController controller;
      Require(FeedAdaptive(controller, 1000U, 320U, 3000U, 33334U, 20U) == Event::None && controller.MaxParts() == 1U,
              "adaptive: frames busy for more than two refreshes are not counted");
      Event last = Event::None;
      uint32_t fed = 0U;
      for (uint32_t i = 0U; i < 2U * kWindow && last == Event::None; ++i, ++fed) {
        last = controller.Observe(i % 2U == 0U ? AdaptiveSample(320U, 3000U, 50000U, 5000U)
                                               : AdaptiveSample(320U, 3000U, 13000U, 20U));
      }
      Require(last == Event::Raised && fed == 2U * kWindow &&
                  controller.Baseline() == EarlySubmitAdaptiveController::Means{3'000'000U, 13'000'000U, 20'000U},
              "adaptive: hitches between heavy frames leave the window's means alone");
    }

    // The probe window after the raise: idle 2.9 -> 0.2 ms, busy flat.
    {
      EarlySubmitAdaptiveController controller;
      (void)FeedAdaptive(controller, kWindow, 320U, 2900U, 13000U, 20U);
      // The 4 frames in flight are skipped even when they look terrible.
      Require(FeedAdaptive(controller, kEarlySubmitAdaptiveSettleFrames, 320U, 9000U, 30000U, 5000U) == Event::None &&
                  controller.MaxParts() == 2U,
              "adaptive: the frames in flight at the raise are not judged");
      Require(FeedAdaptive(controller, kWindow - 1U, 320U, 200U, 13000U, 20U) == Event::None && controller.Probing(),
              "adaptive: the probe takes a full window");
      Require(controller.Observe(AdaptiveSample(320U, 200U, 13000U, 20U)) == Event::Confirmed &&
                  controller.MaxParts() == 2U && !controller.Probing() && controller.Rollbacks() == 0U &&
                  controller.HoldoffFrames() == 0U,
              "adaptive: idle 2.9 -> 0.2 ms with busy flat at 13.0 ms confirms 2 parts");
      Require(controller.LastWindow() == EarlySubmitAdaptiveController::Means{200'000U, 13'000'000U, 20'000U},
              "adaptive: the last window's means are kept for the log");
      for (uint32_t window = 0U; window < 20U; ++window) {
        Require(FeedAdaptive(controller, kWindow, 320U, 200U, 13000U, 20U) == Event::Kept && controller.MaxParts() == 2U,
                "adaptive: a steady scene keeps 2 parts");
      }
    }

    // 2 -> 1: barrier time rose (more than 0.25 ms over the reference).
    {
      EarlySubmitAdaptiveController pass = RaisedAdaptiveController();
      Require(FeedAdaptive(pass, kWindow, 320U, 200U, 13000U, 270U) == Event::Confirmed,
              "adaptive: barrier +0.25 ms is inside the slack");
      EarlySubmitAdaptiveController fail = RaisedAdaptiveController();
      Require(FeedAdaptive(fail, kWindow, 320U, 200U, 13000U, 271U) == Event::RollbackBarrier &&
                  fail.MaxParts() == 1U && !fail.Probing() && fail.Rollbacks() == 1U &&
                  fail.HoldoffFrames() == kEarlySubmitAdaptiveHoldoffBaseFrames && fail.HoldoffLevel() == 1U,
              "adaptive: barrier +0.251 ms rolls back to 1 part with a 300-frame holdoff");
      // The 61x case: 0.02 ms -> 1.22 ms, checked before anything else.
      EarlySubmitAdaptiveController spike = RaisedAdaptiveController();
      Require(FeedAdaptive(spike, kWindow, 320U, 100U, 12000U, 1220U) == Event::RollbackBarrier,
              "adaptive: a barrier spike rolls back even when idle and busy improved");
    }
    // 2 -> 1: idle did not drop by max(0.25 ms, a quarter of the baseline).
    {
      EarlySubmitAdaptiveController same = RaisedAdaptiveController();
      Require(FeedAdaptive(same, kWindow, 320U, 2900U, 13000U, 20U) == Event::RollbackIdle && same.MaxParts() == 1U,
              "adaptive: idle that stays at 2.9 ms rolls back");
      EarlySubmitAdaptiveController small = RaisedAdaptiveController();
      Require(FeedAdaptive(small, kWindow, 320U, 2176U, 13000U, 20U) == Event::RollbackIdle,
              "adaptive: 2.9 -> 2.176 ms is less than a quarter");
      EarlySubmitAdaptiveController quarter = RaisedAdaptiveController();
      Require(FeedAdaptive(quarter, kWindow, 320U, 2175U, 13000U, 20U) == Event::Confirmed,
              "adaptive: 2.9 -> 2.175 ms is a quarter");
      EarlySubmitAdaptiveController low = RaisedAdaptiveController(1000U);
      Require(FeedAdaptive(low, kWindow, 320U, 751U, 13000U, 20U) == Event::RollbackIdle,
              "adaptive: from 1.0 ms the drop must be 0.25 ms");
      EarlySubmitAdaptiveController lowPass = RaisedAdaptiveController(1000U);
      Require(FeedAdaptive(lowPass, kWindow, 320U, 750U, 13000U, 20U) == Event::Confirmed,
              "adaptive: 1.0 -> 0.75 ms passes");
      EarlySubmitAdaptiveController worse = RaisedAdaptiveController();
      Require(FeedAdaptive(worse, kWindow, 320U, 4000U, 13000U, 20U) == Event::RollbackIdle,
              "adaptive: idle that grew rolls back");
    }
    // 2 -> 1: busy rose by more than max(0.50 ms, half of the idle saved).
    {
      // Saved 2.7 ms: 1.35 ms of slack.
      EarlySubmitAdaptiveController pass = RaisedAdaptiveController();
      Require(FeedAdaptive(pass, kWindow, 320U, 200U, 14350U, 20U) == Event::Confirmed,
              "adaptive: busy +1.35 ms against 2.7 ms of idle saved is still a net win");
      EarlySubmitAdaptiveController fail = RaisedAdaptiveController();
      Require(FeedAdaptive(fail, kWindow, 320U, 200U, 14351U, 20U) == Event::RollbackBusy && fail.MaxParts() == 1U &&
                  fail.HoldoffFrames() == kEarlySubmitAdaptiveHoldoffBaseFrames,
              "adaptive: busy +1.351 ms rolls back");
      // Saved 0.3 ms: the 0.50 ms floor.
      EarlySubmitAdaptiveController floorPass = RaisedAdaptiveController(1000U);
      Require(FeedAdaptive(floorPass, kWindow, 320U, 700U, 13500U, 20U) == Event::Confirmed,
              "adaptive: busy +0.50 ms is inside the slack");
      EarlySubmitAdaptiveController floorFail = RaisedAdaptiveController(1000U);
      Require(FeedAdaptive(floorFail, kWindow, 320U, 700U, 13501U, 20U) == Event::RollbackBusy,
              "adaptive: busy +0.501 ms rolls back");
    }
    // After the probe the reference follows the windows that pass: slow drift
    // is kept, a jump between two windows rolls back, idle returning rolls back.
    {
      EarlySubmitAdaptiveController controller = RaisedAdaptiveController();
      Require(FeedAdaptive(controller, kWindow, 320U, 200U, 13000U, 20U) == Event::Confirmed, "adaptive: confirmed");
      uint64_t busy = 13000U;
      uint64_t barrier = 20U;
      for (uint32_t window = 0U; window < 12U; ++window) {
        busy += 400U;
        barrier += 100U;
        Require(FeedAdaptive(controller, kWindow, 320U, 200U, busy, barrier) == Event::Kept,
                "adaptive: a scene that drifts 0.4 ms busy and 0.1 ms barrier per window keeps 2 parts");
      }
      EarlySubmitAdaptiveController jump = controller;
      Require(FeedAdaptive(jump, kWindow, 320U, 200U, busy + 1400U, barrier) == Event::RollbackBusy,
              "adaptive: a busy jump between two windows rolls back");
      EarlySubmitAdaptiveController spike = controller;
      Require(FeedAdaptive(spike, kWindow, 320U, 200U, busy, barrier + 300U) == Event::RollbackBarrier,
              "adaptive: a barrier spike between two windows rolls back");
      EarlySubmitAdaptiveController back = controller;
      Require(FeedAdaptive(back, kWindow, 320U, 2900U, busy, barrier) == Event::RollbackIdle,
              "adaptive: idle time that returns at 2 parts rolls back");
    }

    // Holdoff: after a rollback nothing is counted for 300 frames (the 4
    // skipped frames included), then a full window raises again.
    {
      EarlySubmitAdaptiveController controller = RaisedAdaptiveController();
      Require(FeedAdaptive(controller, kWindow, 320U, 2900U, 13000U, 20U) == Event::RollbackIdle, "adaptive: rollback");
      const uint32_t quiet = kEarlySubmitAdaptiveHoldoffBaseFrames + kWindow - 2U;
      Require(FeedAdaptive(controller, quiet, 320U, 2900U, 13000U, 20U) == Event::None && controller.MaxParts() == 1U &&
                  controller.HoldoffFrames() == 0U,
              "adaptive: no raise during the holdoff nor before a full window after it");
      Require(controller.Observe(AdaptiveSample(320U, 2900U, 13000U, 20U)) == Event::Raised && controller.Raises() == 2U,
              "adaptive: the first full window after the holdoff raises again");
    }
    {
      // Light frames run the holdoff down as well.
      EarlySubmitAdaptiveController controller = RaisedAdaptiveController();
      (void)FeedAdaptive(controller, kWindow, 320U, 2900U, 13000U, 20U);
      Require(FeedAdaptive(controller, 100U, 40U, 0U, 3000U, 0U) == Event::None && controller.HoldoffFrames() == 200U,
              "adaptive: every frame counts toward the holdoff");
    }
    // Exponential: 300, 600, 1200, 2400, 4800, 9600, 9600 frames.
    {
      EarlySubmitAdaptiveController controller;
      uint32_t expected = kEarlySubmitAdaptiveHoldoffBaseFrames;
      for (uint32_t failure = 0U; failure < 8U; ++failure) {
        uint32_t fed = 0U;
        while (controller.Observe(AdaptiveSample(320U, 2900U, 13000U, 20U)) != Event::Raised) {
          ++fed;
          Require(fed < 20000U, "adaptive: the cap is raised again after every holdoff");
        }
        if (failure != 0U) {
          Require(fed + 1U == (expected >> 1U) + kWindow - 1U || expected == 9600U,
                  "adaptive: the wait before the next probe is the holdoff plus a window");
        }
        (void)FeedAdaptive(controller, kEarlySubmitAdaptiveSettleFrames, 320U, 2900U, 13000U, 20U);
        Require(FeedAdaptive(controller, kWindow, 320U, 2900U, 13000U, 20U) == Event::RollbackIdle &&
                    controller.HoldoffFrames() == expected && controller.Rollbacks() == failure + 1U,
                "adaptive: every further failure doubles the holdoff up to 9600 frames");
        expected = std::min(expected * 2U, 9600U);
      }
      Require(controller.HoldoffLevel() == kEarlySubmitAdaptiveHoldoffMaxShift, "adaptive: the doubling is capped");
    }
    // 8 windows that pass in a row end the doubling; fewer do not.
    {
      EarlySubmitAdaptiveController controller = RaisedAdaptiveController();
      (void)FeedAdaptive(controller, kWindow, 320U, 2900U, 13000U, 20U); // rollback 1: 300
      Require(controller.HoldoffLevel() == 1U, "adaptive: one failure");
      for (uint32_t i = 0U; i < 400U && controller.MaxParts() < 2U; ++i) {
        (void)controller.Observe(AdaptiveSample(320U, 2900U, 13000U, 20U));
      }
      (void)FeedAdaptive(controller, kEarlySubmitAdaptiveSettleFrames, 320U, 2900U, 13000U, 20U);
      Require(controller.MaxParts() == 2U, "adaptive: raised again after the holdoff");
      EarlySubmitAdaptiveController brief = controller;
      Event last = Event::None;
      for (uint32_t i = 0U; i < 3U * kWindow && !IsEarlySubmitAdaptiveRollback(last); ++i) {
        last = brief.Observe(AdaptiveSample(320U, i < 2U * kWindow ? 200U : 2900U, 13000U, 20U));
      }
      Require(last == Event::RollbackIdle && brief.HoldoffFrames() == 600U && brief.HoldoffLevel() == 2U,
              "adaptive: a failure after fewer than 8 good windows doubles the holdoff");
      uint32_t passed = 0U;
      for (uint32_t window = 0U; window < 9U; ++window) {
        const Event event = FeedAdaptive(controller, kWindow, 320U, 200U, 13000U, 20U);
        passed += (event == Event::Confirmed || event == Event::Kept) ? 1U : 0U;
      }
      Require(passed >= kEarlySubmitAdaptiveStableWindows && controller.HoldoffLevel() == 0U,
              "adaptive: 8 good windows in a row end the doubling");
      Require(FeedAdaptive(controller, kWindow, 320U, 2900U, 13000U, 20U) == Event::RollbackIdle &&
                  controller.HoldoffFrames() == kEarlySubmitAdaptiveHoldoffBaseFrames,
              "adaptive: the next failure starts at 300 frames again");
    }
    // A light scene at cap 2: back to 1 after 120 light frames in a row,
    // without a holdoff; light frames between heavy ones do nothing.
    {
      EarlySubmitAdaptiveController controller = RaisedAdaptiveController();
      (void)FeedAdaptive(controller, kWindow, 320U, 200U, 13000U, 20U);
      Require(FeedAdaptive(controller, kEarlySubmitAdaptiveLightResetFrames - 1U, 60U, 0U, 4000U, 0U) == Event::None &&
                  controller.MaxParts() == 2U,
              "adaptive: 119 light frames keep the cap");
      EarlySubmitAdaptiveController interrupted = controller;
      (void)interrupted.Observe(AdaptiveSample(320U, 200U, 13000U, 20U));
      Require(FeedAdaptive(interrupted, kEarlySubmitAdaptiveLightResetFrames - 1U, 60U, 0U, 4000U, 0U) == Event::None &&
                  interrupted.MaxParts() == 2U,
              "adaptive: a heavy frame restarts the run of light frames");
      Require(controller.Observe(AdaptiveSample(60U, 0U, 4000U, 0U)) == Event::LightReset &&
                  controller.MaxParts() == 1U && controller.HoldoffFrames() == 0U && controller.Rollbacks() == 0U &&
                  controller.HoldoffLevel() == 0U,
              "adaptive: 120 light frames drop to 1 part without a holdoff");
      Require(FeedAdaptive(controller, kEarlySubmitAdaptiveSettleFrames + kWindow - 1U, 320U, 2900U, 13000U, 20U) ==
                      Event::None &&
                  controller.Observe(AdaptiveSample(320U, 2900U, 13000U, 20U)) == Event::Raised,
              "adaptive: the next heavy scene raises on a baseline of its own");
    }
    {
      // At cap 1 a run of light frames drops a window that was being filled.
      EarlySubmitAdaptiveController controller;
      (void)FeedAdaptive(controller, 20U, 320U, 2900U, 13000U, 20U);
      Require(FeedAdaptive(controller, kEarlySubmitAdaptiveLightResetFrames, 60U, 0U, 4000U, 0U) == Event::None,
              "adaptive: no event for a light scene at cap 1");
      Require(FeedAdaptive(controller, kWindow - 1U, 320U, 2900U, 13000U, 20U) == Event::None &&
                  controller.Observe(AdaptiveSample(320U, 2900U, 13000U, 20U)) == Event::Raised,
              "adaptive: a window does not span a light scene");
    }
    {
      EarlySubmitAdaptiveController controller = RaisedAdaptiveController();
      (void)FeedAdaptive(controller, kWindow, 320U, 2900U, 13000U, 20U);
      controller.Reset();
      Require(controller.MaxParts() == 1U && controller.HoldoffFrames() == 0U && controller.HoldoffLevel() == 0U &&
                  controller.Raises() == 0U && controller.Rollbacks() == 0U,
              "adaptive: Reset is a fresh controller");
    }
    Require(IsEarlySubmitAdaptiveRollback(Event::RollbackBarrier) && IsEarlySubmitAdaptiveRollback(Event::RollbackIdle) &&
                IsEarlySubmitAdaptiveRollback(Event::RollbackBusy) && !IsEarlySubmitAdaptiveRollback(Event::LightReset) &&
                !IsEarlySubmitAdaptiveRollback(Event::FallbackUnaligned) &&
                !IsEarlySubmitAdaptiveRollback(Event::Raised) && !IsEarlySubmitAdaptiveRollback(Event::None),
            "adaptive: which events are rollbacks");
    for (const Event event : {Event::None, Event::Raised, Event::Confirmed, Event::Kept, Event::RollbackBarrier,
                              Event::RollbackIdle, Event::RollbackBusy, Event::LightReset,
                              Event::FallbackUnaligned}) {
      for (const char *c = EarlySubmitAdaptiveEventName(event); *c != '\0'; ++c) {
        Require(*c >= ' ' && *c <= '~', "adaptive: event names are printable ASCII");
      }
    }
    // Wave 28P: depth-only prepass draws are excluded from steady-state early-submit pacing.
    Require(!EarlySubmitCountsDrawInSteadyState(true) && EarlySubmitCountsDrawInSteadyState(false),
            "wave 28P: depth-only draws excluded from steady-state early-submit draw counters");
    // Wave 28P: PlanEarlySubmitFrameParts switches Auto to PostDrawMaxParts=2 when unalignedFallback is active,
    // while keeping Aligned strict and Fixed unchanged.
    {
      const EarlySubmitPartsPolicy autoPol = ParseEarlySubmitPartsPolicy(true, "64 auto");
      const EarlySubmitPartsPolicy alignedPol = ParseEarlySubmitPartsPolicy(true, "64 aligned");
      const EarlySubmitPartsPolicy fixedPol = ParseEarlySubmitPartsPolicy(true, "64 1");
      Require(PlanEarlySubmitFrameParts(autoPol, 2U, false) == (EarlySubmitFrameParts{1U, true}),
              "wave 28P: auto cap 2 without fallback uses aligned part 2");
      Require(PlanEarlySubmitFrameParts(autoPol, 2U, true) == (EarlySubmitFrameParts{2U, false}),
              "wave 28P: auto cap 2 with unaligned fallback enables post-draw part 2");
      Require(PlanEarlySubmitFrameParts(alignedPol, 2U, true) == (EarlySubmitFrameParts{1U, true}),
              "wave 28P: explicit aligned mode never falls back to unaligned part 2");
      Require(PlanEarlySubmitFrameParts(fixedPol, 2U, true) == (EarlySubmitFrameParts{1U, false}),
              "wave 28P: fixed mode ignores adaptive fallback");
    }
    // Wave 28P: single-RT scenes where aligned part 2 misses every frame while idle >= 1 ms fall back
    // to unaligned part 2 and confirm if idle drops cleanly without barrier regression (or roll back if
    // barrier time rises).
    {
      EarlySubmitAdaptiveController controller = RaisedAdaptiveController();
      EarlySubmitGpuSample missed{240U, 1'800'000ULL, 13'000'000ULL, 20'000ULL, /*AlignedPartMissed=*/true};
      Event fb = Event::None;
      for (uint32_t i = 0U; i < kWindow; ++i) {
        fb = controller.Observe(missed);
      }
      Require(fb == Event::FallbackUnaligned && controller.MaxParts() == 2U && controller.UnalignedFallback() &&
                  controller.Probing(),
              "wave 28P: repeated aligned misses while idle >= 1 ms trigger unaligned part 2 fallback");
      // Settle frames then confirm when unaligned part 2 cuts idle to 0.06 ms with +0.01 ms barrier.
      for (uint32_t i = 0U; i < kEarlySubmitAdaptiveSettleFrames; ++i) {
        Require(controller.Observe(AdaptiveSample(240U, 60U, 13100U, 30U)) == Event::None,
                "wave 28P: settle frames skipped after unaligned fallback");
      }
      const Event confirmed = FeedAdaptive(controller, kWindow, 240U, 60U, 13100U, 30U);
      Require(confirmed == Event::Confirmed && controller.MaxParts() == 2U && controller.UnalignedFallback(),
              "wave 28P: unaligned part 2 confirms when idle drops cleanly without barrier regression");
      // Barrier rise still rolls back cleanly and clears unaligned fallback.
      const Event rolled = FeedAdaptive(controller, kWindow, 240U, 60U, 13600U, 500U);
      Require(rolled == Event::RollbackBarrier && controller.MaxParts() == 1U && !controller.UnalignedFallback(),
              "wave 28P: barrier regression rolls back unaligned fallback to 1 part");
    }
    // Wave D2b: the drained boundary in front of a depth-only prepass segment takes the aligned part 2.
    // The frame is replayed the way MaybeSubmitAlignedScenePart (start of a draw) and
    // MaybeSubmitScenePart (after it) walk it: 320 shaded draws a frame, kickoff 64, cap 1 after a draw.
    {
      struct AlignedFrame {
        bool Submitted = false;
        bool Missed = false;
        bool AtDepthOnly = false;
        uint32_t AtShaded = 0U;
        uint32_t Parts = 0U;
        uint32_t KickoffShaded = 0U;
        uint32_t KickoffTotal = 0U;
      };
      struct Run {
        uint32_t Count;
        bool DepthOnly;
        bool FillBefore; // a fill / transfer ends the previous segment: DkBarrier_Full, target drained
      };
      const auto replay = [](std::initializer_list<Run> runs, bool (*checksDraw)(bool)) {
        AlignedFrame out{};
        uint32_t total = 0U;
        uint32_t shaded = 0U;
        uint32_t shadedSince = 0U;
        bool dirty = false;
        bool settled = false;
        for (const Run &run : runs) {
          if (run.FillBefore) {
            dirty = false;
          }
          for (uint32_t i = 0U; i < run.Count; ++i) {
            if (!settled && checksDraw(run.DepthOnly)) {
              const EarlySubmitAlignedStep step =
                  PlanAlignedSecondScenePart(64U, shaded, shadedSince, out.Parts, 320U, !dirty);
              if (step == EarlySubmitAlignedStep::Expired) {
                settled = true;
                out.Missed = true;
              } else if (step == EarlySubmitAlignedStep::Submit) {
                settled = true;
                out.Submitted = true;
                out.AtDepthOnly = run.DepthOnly;
                out.AtShaded = shaded;
                shadedSince = 0U;
                ++out.Parts;
              }
            }
            dirty = true;
            ++total;
            if (!EarlySubmitCountsDrawInSteadyState(run.DepthOnly)) {
              continue;
            }
            ++shaded;
            ++shadedSince;
            if (ShouldSubmitEarlyScenePart(64U, shaded, shadedSince, out.Parts, 320U, false, 1U)) {
              if (out.Parts == 0U) {
                out.KickoffShaded = shaded;
                out.KickoffTotal = total;
              }
              shadedSince = 0U;
              ++out.Parts;
              dirty = false; // Device::Submit drains before the flush
            }
          }
        }
        return out;
      };
      const auto d2b = [](bool depthOnly) { return EarlySubmitAlignedBoundaryChecksDraw(depthOnly); };
      const auto wave28P = [](bool depthOnly) { return EarlySubmitCountsDrawInSteadyState(depthOnly); };
      Require(EarlySubmitAlignedBoundaryChecksDraw(true) && EarlySubmitAlignedBoundaryChecksDraw(false),
              "wave D2b: the aligned boundary is looked at in front of depth-only and shaded draws");
      // 200 shaded draws, a fill, a 40-copy prepass segment, 120 shaded draws: the window (192..216
      // shaded draws) is open at the fill, and the first draw after it is a prepass copy.
      const std::initializer_list<Run> segmented = {{200U, false, false}, {40U, true, true}, {120U, false, false}};
      const AlignedFrame fixed = replay(segmented, d2b);
      Require(fixed.Submitted && !fixed.Missed && fixed.AtDepthOnly && fixed.AtShaded == 200U && fixed.Parts == 2U,
              "wave D2b: part 2 goes out at the drained boundary in front of the prepass segment");
      const AlignedFrame before = replay(segmented, wave28P);
      Require(!before.Submitted && before.Missed && before.Parts == 1U,
              "wave D2b: skipping prepass copies let them dirty the target and the window expired");
      Require(fixed.KickoffShaded == 64U && before.KickoffShaded == 64U && fixed.KickoffTotal == before.KickoffTotal,
              "wave D2b: the kickoff is where it was");
      // Without a prepass segment at the boundary nothing changes.
      const std::initializer_list<Run> plain = {{200U, false, false}, {120U, false, true}};
      const AlignedFrame plainFixed = replay(plain, d2b);
      const AlignedFrame plainBefore = replay(plain, wave28P);
      Require(plainFixed.Submitted && plainBefore.Submitted && plainFixed.AtShaded == 200U &&
                  plainBefore.AtShaded == 200U && !plainFixed.AtDepthOnly && plainFixed.Parts == plainBefore.Parts,
              "wave D2b: a shaded draw at the drained boundary takes part 2 as before");
      // No drained boundary in the window: still a miss, never a barrier of its own.
      const AlignedFrame noBoundary = replay({{180U, false, false}, {40U, true, false}, {140U, false, false}}, d2b);
      Require(!noBoundary.Submitted && noBoundary.Missed && noBoundary.Parts == 1U,
              "wave D2b: a prepass segment without a drained boundary does not take part 2");
      // A frame that opens with its prepass: no part during the copies (wave 28P), kickoff at the
      // 64th shaded draw, and the boundary check in front of the copies is not armed before it.
      const AlignedFrame leading = replay({{97U, true, true}, {202U, false, false}}, d2b);
      Require(leading.KickoffShaded == 64U && leading.KickoffTotal == 161U && !leading.AtDepthOnly,
              "wave D2b: a leading prepass never takes a part");
    }
  }

  // ---- closed loop: policy + controller + aligned schedule + a GPU model ----
  // A 320-draw scene, busy 13.0 ms. The GPU waits 2.9 ms for the rest of the
  // scene after the kickoff; an aligned part 2 cuts the wait to 0.2 ms. A
  // frame's sample arrives two frames later (kFramesInFlight).
  {
    struct Loop {
      uint32_t Frames = 0;
      uint32_t AlignedParts = 0;
      uint32_t Misses = 0;
      uint32_t ExtraBarriers = 0;  // mid-pass drains beyond the kickoff's
      uint32_t FramesAtCapTwo = 0;
      uint32_t FirstCapTwoFrame = 0;
      uint64_t LastGpuUs = 0; // busy + idle of the last frame
      EarlySubmitAdaptiveController Controller;
    };
    // boundaryBefore: the draw whose start is drained in every frame (0: none).
    // barrierPenaltyUs: barrier time an aligned part 2 costs in the model.
    const auto run = [](std::string_view line, uint32_t frames, uint32_t boundaryBefore, uint64_t barrierPenaltyUs) {
      Loop loop;
      const EarlySubmitPartsPolicy policy = ParseEarlySubmitPartsPolicy(true, line);
      const uint32_t perPart = ParseEarlySubmitDraws(true, line);
      std::deque<EarlySubmitGpuSample> inFlight;
      for (uint32_t frame = 0U; frame < frames; ++frame) {
        if (inFlight.size() == 2U) {
          if (perPart != 0U && policy.Mode == EarlySubmitPartsMode::Auto) {
            (void)loop.Controller.Observe(inFlight.front());
          }
          inFlight.pop_front();
        }
        const EarlySubmitFrameParts frameParts = PlanEarlySubmitFrameParts(policy, loop.Controller.MaxParts());
        const AlignedSubmitFrame result = SimulateAlignedSubmitFrame(
            perPart, 320U, 320U, frameParts, [boundaryBefore](uint32_t draw) { return draw == boundaryBefore; });
        const bool second = result.Parts.size() >= 2U;
        const bool aligned = result.AlignedAt != 0U;
        const uint64_t idleUs = second ? 200U : 2900U;
        const uint64_t barrierUs = 20U + (second ? (aligned ? barrierPenaltyUs : 1200U) : 0U);
        const uint64_t busyUs = 13000U + (barrierUs - 20U);
        inFlight.push_back(AdaptiveSample(320U, idleUs, busyUs, barrierUs));
        ++loop.Frames;
        loop.AlignedParts += aligned ? 1U : 0U;
        loop.Misses += result.Misses;
        loop.ExtraBarriers += result.MidPassBarriers > 1U ? result.MidPassBarriers - 1U : 0U;
        if (frameParts.AlignedSecondPart) {
          ++loop.FramesAtCapTwo;
          if (loop.FirstCapTwoFrame == 0U) {
            loop.FirstCapTwoFrame = frame;
          }
        }
        loop.LastGpuUs = busyUs + idleUs;
      }
      return loop;
    };
    // Window of a 320-draw frame: planned draw 64 + 256 / 2 = 192, boundaries before draws 193..217.
    Require(PlanEarlySubmitSecondPartDraw(64U, 320U) == 192U, "loop: part 2 of a 320-draw frame is planned at 192");
    {
      const Loop loop = run("64 auto", 600U, /*boundaryBefore=*/205U, 0U);
      Require(loop.FirstCapTwoFrame == kEarlySubmitAdaptiveWindowFrames + 1U,
              "loop: auto raises the cap one window (plus the frames in flight) into the heavy scene");
      Require(loop.Controller.MaxParts() == 2U && loop.Controller.Raises() == 1U && loop.Controller.Rollbacks() == 0U &&
                  loop.AlignedParts == loop.FramesAtCapTwo && loop.AlignedParts == 600U - 33U && loop.Misses == 0U &&
                  loop.ExtraBarriers == 0U,
              "loop: auto holds 2 parts on the idle heavy scene, every part 2 aligned, no barrier added");
      Require(loop.LastGpuUs == 13200U && loop.LastGpuUs < 16667U,
              "loop: busy + idle falls from 15.9 ms to 13.2 ms, inside a refresh");
      const Loop defaults = run("64", 600U, 205U, 0U);
      Require(defaults.AlignedParts == loop.AlignedParts && defaults.Controller.MaxParts() == 2U,
              "loop: no second token behaves as auto");
    }
    {
      // No drained boundary in the window: the probe finds no gain and the
      // cap falls back, each time for twice as long.
      const Loop loop = run("64 auto", 6000U, /*boundaryBefore=*/0U, 0U);
      Require(loop.AlignedParts == 0U && loop.ExtraBarriers == 0U && loop.Controller.MaxParts() == 1U &&
                  loop.Misses == loop.FramesAtCapTwo,
              "loop: without a drained boundary auto never submits a part 2 and never adds a barrier");
      Require(loop.Controller.Rollbacks() == 5U && loop.Controller.Raises() == 5U &&
                  loop.FramesAtCapTwo == 5U * (kEarlySubmitAdaptiveSettleFrames + kEarlySubmitAdaptiveWindowFrames),
              "loop: the fruitless probes are bounded by the doubling holdoff (5 in 6000 frames)");
      Require(loop.LastGpuUs == 15900U, "loop: the frame is the single-part frame");
    }
    {
      // If an aligned part 2 did cost barrier time after all, one probe finds it.
      const Loop loop = run("64 auto", 330U, /*boundaryBefore=*/205U, /*barrierPenaltyUs=*/1200U);
      Require(loop.Controller.Rollbacks() == 1U && loop.Controller.MaxParts() == 1U &&
                  loop.FramesAtCapTwo == kEarlySubmitAdaptiveSettleFrames + kEarlySubmitAdaptiveWindowFrames &&
                  loop.Controller.HoldoffFrames() != 0U,
              "loop: a barrier regression is rolled back after one probe window");
    }
    {
      // The diagnostic tokens: aligned from the first frame; "64 2" pays a drain per frame; "64 1" nothing.
      const Loop aligned = run("64 aligned", 100U, 205U, 0U);
      const Loop alignedDry = run("64 aligned", 100U, 0U, 0U);
      const Loop naive = run("64 2", 100U, 205U, 0U);
      const Loop single = run("64 1", 100U, 205U, 0U);
      const Loop off = run("0", 100U, 205U, 0U);
      Require(aligned.AlignedParts == 100U && aligned.ExtraBarriers == 0U && aligned.Controller.Raises() == 0U,
              "loop: aligned sends part 2 at the boundary from the first frame without the controller");
      Require(alignedDry.AlignedParts == 0U && alignedDry.Misses == 100U && alignedDry.ExtraBarriers == 0U,
              "loop: aligned without a boundary only counts misses");
      Require(naive.AlignedParts == 0U && naive.ExtraBarriers == 100U && naive.Controller.Raises() == 0U,
              "loop: \"64 2\" is the unaligned part 2, one mid-pass drain per frame");
      Require(single.AlignedParts == 0U && single.ExtraBarriers == 0U && single.FramesAtCapTwo == 0U &&
                  single.Controller.Raises() == 0U,
              "loop: \"64 1\" never has a part 2");
      Require(off.AlignedParts == 0U && off.FramesAtCapTwo == 0U,
              "loop: \"0\" sends nothing early below the emergency flush");
    }
  }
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
          "light frame (< 15.4 ms total GPU busy) with normal tail must not false-trigger gpu_late");
  Require(!Deko3dIsEarlyTailLate(false, 0ULL, 1'200'000ULL, 10'670'000ULL),
          "10.67 ms actual GPU busy frame must not trigger gpu_late");
  Require(!Deko3dIsEarlyTailLate(false, 0ULL, 1'200'000ULL, 14'500'000ULL) &&
              !Deko3dIsEarlyTailLate(false, 0ULL, 1'200'000ULL, 15'300'000ULL),
          "healthy 14.5-15.3 ms frames (< 15.4 ms ceiling) with normal tail must not false-trigger DRS bounce");
  Require(Deko3dIsEarlyTailLate(false, 0ULL, 1'200'000ULL, 15'400'000ULL) &&
              Deko3dIsEarlyTailLate(false, 0ULL, 1'200'000ULL, 15'800'000ULL),
          "heavy frame (>= 15.4 ms total GPU busy) without display-release wait must report late");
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
  // Mid-scene EarlySubmit GPU idle hole: when actual GPU busy is 12.8 ms (< 15.4 ms)
  // but an EarlySubmit idle stall of 2.9 ms stretches the total GPU span to 15.7 ms
  // and TailFence missed before swap, Deko3dIsEarlyTailLate must report late (never
  // hiding real 16.5-18.1 ms missed scanouts as late_scene_frames=0).
  {
    const uint64_t ticksPerMs = 1'000'000ULL;
    const uint64_t t0 = 200U * ticksPerMs;
    const uint64_t t1 = t0 + 15'000'000ULL; // 12.1 ms busy + 2.9 ms idle
    const uint64_t tailNs = 700'000ULL;     // 0.7 ms tail -> 12.8 ms busy, 15.7 ms span
    const std::array<GpuSceneMark, 2> marks{{
        {kGpuMarkDraws, t0 + 3'000'000ULL},
        {kGpuMarkIdle, t0 + 5'900'000ULL},  // 2.9 ms mid-scene GPU idle gap
    }};
    const GpuSceneSplit split = SplitGpuScene(t0, t1, marks);
    const uint64_t actualBusyNs = split.Busy() + tailNs;
    const uint64_t effectiveSpanNs = actualBusyNs + split.Idle();
    Require(actualBusyNs == 12'800'000ULL && split.Idle() == 2'900'000ULL &&
                effectiveSpanNs == 15'700'000ULL &&
                Deko3dIsEarlyTailLate(false, 0ULL, tailNs, effectiveSpanNs),
            "mid-scene GPU idle hole pushing total span >= 15.4 ms must report early_tail_late");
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

  // WidescreenPlacement == 2 is 2D UI/HUD regardless of depth state, unless
  // stencil testing is active (a sub-fullscreen 3D shadow-volume darken quad
  // must stay in the 3D MSAA pass so DepthMsaaView stencil bits stay bound).
  {
    auto d = makeDraw();
    d.WidescreenPlacement = 2U;
    d.DepthTestEnabled = true;
    d.DepthWriteEnabled = true;
    d.DepthCompare = Compare::LessOrEqual;
    Require(IsPica2dUiOrArtworkDrawPlan(d), "placement 2 with depth enabled is 2D UI");
    d.DepthTestEnabled = false;
    d.DepthWriteEnabled = false;
    d.Stencil.Enabled = true;
    Require(!IsPica2dUiOrArtworkDrawPlan(d),
            "placement 2 with stencil enabled stays 3D shadow pass, not 2D UI");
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

    // config/post_repaint: a full-viewport single-copy repaint over a
    // picture the pass already ran on re-arms it; HUD pieces, 2D layers,
    // multi-texture composites and pre-pass repaints do not.
    Require(RepaintsPassedPicaScene(true, 1U, 0.0F, 0.0F, 240.0F, 400.0F, 240U, 400U, true, true),
            "full-viewport copy repaint over a passed 3D picture re-arms the pass");
    Require(RepaintsPassedPicaScene(true, 1U, 0.0F, 0.0F, 240.1F, 400.2F, 240U, 400U, true, true),
            "float24-rounded full viewport (240.1x400.2) re-arms the pass");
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
    // Orthographic stencil-tested shadow volume darken pass (SM3DL Mario drop shadow)
    // must remain 3D so MSAA does not resolve and switch to empty 1x stencil.
    std::array<float, 16> orthoMat = {
        0.005F, 0.0F, 0.0F, -1.0F,
        0.0F, 0.00833333F, 0.0F, -1.0F,
        0.0F, 0.0F, -1.0F, 0.0F,
        0.0F, 0.0F, 0.0F, 1.0F,
    };
    std::vector<uint8_t> orthoUniforms(Fast::Sm3dl::kPicaPackedVertexFloatOffset + 64U, 0U);
    std::memcpy(orthoUniforms.data() + Fast::Sm3dl::kPicaPackedVertexFloatOffset, orthoMat.data(), sizeof(orthoMat));
    d.VertexUniformBytes = orthoUniforms;
    Require(!IsPica2dUiOrArtworkDrawPlan(d), "placement 0 ortho with stencil is 3D shadow volume, not 2D UI");
    d.Stencil.Enabled = false;
    Require(IsPica2dUiOrArtworkDrawPlan(d), "placement 0 ortho without stencil is 2D UI");
    d.VertexUniformBytes = {};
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

    // Dynamic high-churn texture-pack miss quarantine (e.g. an animated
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
  const auto largeRepl = MakePicaReplacementSamplerKey(view, 1024U, 1024U, 6U, 0);
  const auto drsRepl = MakePicaReplacementSamplerKey(view, 512U, 512U, 6U, -3);
  const auto cutoutRepl = MakePicaReplacementSamplerKey(view, 512U, 512U, 6U, -3, true);
  const auto sameSizeMipsRepl = MakePicaReplacementSamplerKey(view, 128U, 128U, 6U, -3);
  const auto singleLevelRepl = MakePicaReplacementSamplerKey(view, 512U, 512U, 1U, -3);
  Require(nativeRepl.DrsLodBiasQuarters == kPicaReplacementMediumWorldMipLodBiasQuarters &&
              nativeRepl.DrsLodBiasQuarters == -2 &&
              drsRepl.DrsLodBiasQuarters == kPicaReplacementMediumWorldMipLodBiasQuarters &&
              largeRepl.DrsLodBiasQuarters == kPicaReplacementWorldMipLodBiasQuarters &&
              largeRepl.DrsLodBiasQuarters == 0 &&
              cutoutRepl.DrsLodBiasQuarters == 0 &&
              sameSizeMipsRepl.DrsLodBiasQuarters == 0 &&
              singleLevelRepl.DrsLodBiasQuarters == 0,
          "multi-level upscaled HD world replacements apply -0.50 on <=512x512 opaque world while keeping >512px/cutouts/1x/single-mip at 0");
  PicaSamplerKey negativeBiasKey = nativeRepl;
  negativeBiasKey.DrsLodBiasQuarters = -3;
  PicaSamplerKeyHash samplerHash;
  Require(!(nativeRepl == negativeBiasKey) && samplerHash(nativeRepl) != samplerHash(negativeBiasKey),
          "DRS LOD bias differentiates sampler keys and hashes");
  Require(PicaSamplerMaxAnisotropy(nativeRepl, 8.0F) == 8.0F &&
              PicaSamplerMaxAnisotropy(drsRepl, 8.0F) == 8.0F &&
              PicaSamplerMaxAnisotropy(negativeBiasKey, 8.0F) == 8.0F &&
              PicaSamplerMaxAnisotropy(negativeBiasKey, 16.0F) == 16.0F &&
              PicaSamplerMaxAnisotropy(negativeBiasKey, 2.0F) == 2.0F &&
              PicaSamplerMaxAnisotropy(negativeBiasKey, 1.0F) == 1.0F,
          "PicaSamplerMaxAnisotropy preserves full configured 8x/16x anisotropy across DRS scales");
  Require(PackPicaTextureKeyMode(0U, 0) == 0x0U && PackPicaTextureKeyMode(1U, 0) == 0x1U &&
              PackPicaTextureKeyMode(2U, 0) == 0x2U && PackPicaTextureKeyMode(0U, -3) == 0xCU &&
              PackPicaTextureKeyMode(2U, -2) == 0xAU,
          "PackPicaTextureKeyMode packs upscale mode and DRS bias cleanly into one byte");

  Require(!PicaPostFxaaActiveAtScale(false, true, 0.63F, 4.5F, 4.5F) &&
              PicaPostFxaaActiveAtScale(true, true, 0.63F, 4.5F, 4.5F) &&
              PicaPostFxaaActiveAtScale(true, true, 0.63F, 3.75F, 4.5F) &&
              PicaPostFxaaActiveAtScale(true, true, 0.63F, 3.50F, 4.5F) &&
              PicaPostFxaaActiveAtScale(true, true, 0.63F, 2.75F, 4.5F) &&
              PicaPostFxaaActiveAtScale(true, true, 0.63F, 2.50F, 3.0F) &&
              PicaPostFxaaActiveAtScale(true, false, 0.63F, 2.50F, 4.5F) &&
              PicaPostFxaaActiveAtScale(true, true, 0.0F, 2.50F, 4.5F),
          "FXAA stays active at all DRS scales whenever configured on 1x targets");
  {
    const PicaScanoutUvParams uv{};
    PicaPostTuning casTune;
    casTune.SharpenStrength = 0.50F;
    casTune.SharpenLimit = 0.10F;
    PicaScanoutPostParams nativeCas = BuildPicaScanoutPostParams(uv, true, true, false, casTune);
    ApplyPicaDrsCasAttenuation(nativeCas, 4.50F);
    PicaScanoutPostParams hh30Cas = BuildPicaScanoutPostParams(uv, true, true, false, casTune);
    ApplyPicaDrsCasAttenuation(hh30Cas, 3.00F);
    PicaScanoutPostParams drs25Cas = BuildPicaScanoutPostParams(uv, true, true, false, casTune);
    ApplyPicaDrsCasAttenuation(drs25Cas, 2.50F);
    PicaScanoutPostParams drs20Cas = BuildPicaScanoutPostParams(uv, true, true, false, casTune);
    ApplyPicaDrsCasAttenuation(drs20Cas, 2.00F);
    Require(std::fabs(nativeCas.SharpenStrength - 0.50F) < 1e-6F &&
                std::fabs(hh30Cas.SharpenStrength - 0.50F) < 1e-6F &&
                drs25Cas.SharpenStrength < hh30Cas.SharpenStrength &&
                drs20Cas.SharpenStrength < drs25Cas.SharpenStrength &&
                std::fabs(drs20Cas.SharpenStrength - 0.50F * kPicaDrsCasMinFactor) < 1e-5F &&
                std::fabs(drs20Cas.SharpenLimit - 0.10F * kPicaDrsCasMinFactor) < 1e-5F,
            "ApplyPicaDrsCasAttenuation keeps 100% CAS at >=3.00x (720p handheld) and scales down under sub-3.00x DRS");
  }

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
  Require(uiLim.MaxDimension == 2048U && uiLim.MaxBytes == (16ULL << 20) &&
              uiLim.UiKeepMaxBytes == (16ULL << 20) && uiLim.UiKeepScale == 4U &&
              panoLim.MaxDimension == 2048U && panoLim.MaxBytes == (16ULL << 20) &&
              unknownLim.MaxDimension == 2048U && unknownLim.MaxBytes == (16ULL << 20) &&
              worldLim.MaxDimension == 1024U && worldLim.MaxBytes == (4ULL << 20) &&
              world4kLim.MaxDimension == 2048U && world4kLim.MaxBytes == (16ULL << 20) &&
              world512Lim.MaxDimension == 512U && world512Lim.MaxBytes == (1ULL << 20),
          "ResolveSwitchTexturePackLimits preserves 2048px/16 MiB for UI/panoramas/explicit 2048px world and 1024px default");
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

  // 3. Dedicated top-screen targets + FxaaAlt: default (DockedOnly) activates
  //    lossless CBC across docked, handheld MSAA, and handheld 1x; Off ('0')
  //    disables everywhere; A/B cycle flips cleanly in both docked and handheld.
  for (const auto role : {Deko3dImageSurfaceRole::TopScreenDedicatedTarget,
                          Deko3dImageSurfaceRole::TopScreenDedicatedFxaaAlt}) {
    Require(!ResolveDeko3dSurfaceHwCompression(Deko3dFbCompressionMode::Off, false, false, role) &&
                !ResolveDeko3dSurfaceHwCompression(Deko3dFbCompressionMode::Off, true, false, role) &&
                ResolveDeko3dSurfaceHwCompression(Deko3dFbCompressionMode::Off, false, true, role) &&
                ResolveDeko3dSurfaceHwCompression(Deko3dFbCompressionMode::Off, true, true, role) &&
                ResolveDeko3dSurfaceHwCompression(Deko3dFbCompressionMode::DockedOnly, false, false, role) &&
                !ResolveDeko3dSurfaceHwCompression(Deko3dFbCompressionMode::DockedOnly, false, true, role) &&
                ResolveDeko3dSurfaceHwCompression(Deko3dFbCompressionMode::DockedOnly, true, false, role) &&
                !ResolveDeko3dSurfaceHwCompression(Deko3dFbCompressionMode::DockedOnly, true, true, role) &&
                ResolveDeko3dSurfaceHwCompression(Deko3dFbCompressionMode::ForceAll, false, false, role) &&
                ResolveDeko3dSurfaceHwCompression(Deko3dFbCompressionMode::ForceAll, true, false, role),
            "dedicated top-screen Color/FxaaAlt HwCompression enables on docked + handheld 1x, honors Off ('0'), and supports A/B toggle");
  }

  // 4. Mailbox images follow docked/MSAA gating too (never 1x handheld unless ForceAll).
  Require(!ResolveDeko3dSurfaceHwCompression(Deko3dFbCompressionMode::Off, true, false,
                                             Deko3dImageSurfaceRole::MailboxImage) &&
              !ResolveDeko3dSurfaceHwCompression(Deko3dFbCompressionMode::DockedOnly, false, false,
                                                 Deko3dImageSurfaceRole::MailboxImage) &&
              ResolveDeko3dSurfaceHwCompression(Deko3dFbCompressionMode::DockedOnly, true, false,
                                                Deko3dImageSurfaceRole::MailboxImage) &&
              ResolveDeko3dSurfaceHwCompression(Deko3dFbCompressionMode::ForceAll, false, false,
                                                Deko3dImageSurfaceRole::MailboxImage) &&
              ResolveDeko3dSurfaceHwCompression(Deko3dFbCompressionMode::DockedOnly, false, false,
                                                Deko3dImageSurfaceRole::MailboxImage, 2U) &&
              !ResolveDeko3dSurfaceHwCompression(Deko3dFbCompressionMode::Off, false, false,
                                                 Deko3dImageSurfaceRole::MailboxImage, 2U),
          "mailbox HwCompression stays docked-or-MSAA gated unless forced");

  // 4b. Handheld 1x + MSAA Maxwell CBC: default enables lossless CBC for 1x, 2x,
  //     and 4x handheld top-screen color/FxaaAlt/depth (when depth sampling is off),
  //     while respecting Off ('0'), A/B toggle, depth-sampling exclusion, and ForceAll.
  for (const auto role : {Deko3dImageSurfaceRole::TopScreenDedicatedTarget,
                          Deko3dImageSurfaceRole::TopScreenDedicatedFxaaAlt}) {
    Require(ResolveDeko3dSurfaceHwCompression(Deko3dFbCompressionMode::DockedOnly, false, false, role, 1U) &&
                ResolveDeko3dSurfaceHwCompression(Deko3dFbCompressionMode::DockedOnly, false, false, role, 2U) &&
                ResolveDeko3dSurfaceHwCompression(Deko3dFbCompressionMode::DockedOnly, false, false, role, 4U) &&
                !ResolveDeko3dSurfaceHwCompression(Deko3dFbCompressionMode::DockedOnly, false, true, role, 1U) &&
                !ResolveDeko3dSurfaceHwCompression(Deko3dFbCompressionMode::DockedOnly, false, true, role, 2U) &&
                !ResolveDeko3dSurfaceHwCompression(Deko3dFbCompressionMode::Off, false, false, role, 1U) &&
                !ResolveDeko3dSurfaceHwCompression(Deko3dFbCompressionMode::Off, false, false, role, 2U) &&
                !ResolveDeko3dSurfaceHwCompression(Deko3dFbCompressionMode::Off, false, false, role, 4U) &&
                ResolveDeko3dSurfaceHwCompression(Deko3dFbCompressionMode::ForceAll, false, false, role, 1U) &&
                ResolveDeko3dSurfaceHwCompression(Deko3dFbCompressionMode::ForceAll, false, false, role, 2U),
            "default CBC enables lossless compression for 1x/2x/4x handheld top-screen targets while respecting Off/AB/ForceAll");
  }
  Require(ResolveDeko3dDepthHwCompression(Deko3dFbCompressionMode::DockedOnly, false, false, false, true, 1U) &&
              ResolveDeko3dDepthHwCompression(Deko3dFbCompressionMode::DockedOnly, false, false, false, true, 2U) &&
              ResolveDeko3dDepthHwCompression(Deko3dFbCompressionMode::DockedOnly, false, false, false, true, 4U) &&
              !ResolveDeko3dDepthHwCompression(Deko3dFbCompressionMode::DockedOnly, false, false, true, true, 1U) &&
              !ResolveDeko3dDepthHwCompression(Deko3dFbCompressionMode::DockedOnly, false, false, true, true, 2U) &&
              !ResolveDeko3dDepthHwCompression(Deko3dFbCompressionMode::DockedOnly, false, false, false, false, 1U) &&
              !ResolveDeko3dDepthHwCompression(Deko3dFbCompressionMode::DockedOnly, false, false, false, false, 2U) &&
              !ResolveDeko3dDepthHwCompression(Deko3dFbCompressionMode::Off, false, false, false, true, 1U) &&
              !ResolveDeko3dDepthHwCompression(Deko3dFbCompressionMode::Off, false, false, false, true, 2U) &&
              ResolveDeko3dDepthHwCompression(Deko3dFbCompressionMode::ForceAll, false, false, false, true, 1U),
          "depth HwCompression enables for 1x/2x/4x handheld top-screen targets only when depth sampling is off and CBC is not Off");

  // 4d. Boot texture-pack prewarm hold budget: bounded to <= 250 ms once indexed
  //     and <= 600 ms while cold-indexing so massive 4K packs never stall boot 2.5 s.
  {
    using Fast::Deko3d::kBootPackPrewarmIndexMaxHoldMs;
    using Fast::Deko3d::kBootPackPrewarmMaxHoldMs;
    using Fast::Deko3d::ShouldHoldBootForTexturePackPrewarm;
    Require(kBootPackPrewarmMaxHoldMs <= 250 && kBootPackPrewarmIndexMaxHoldMs <= 600 &&
                !ShouldHoldBootForTexturePackPrewarm(0, false, 0U, 10U, true) &&
                ShouldHoldBootForTexturePackPrewarm(0, true, 2U, 10U, true) &&
                ShouldHoldBootForTexturePackPrewarm(kBootPackPrewarmMaxHoldMs - 1, true, 2U, 10U, true) &&
                !ShouldHoldBootForTexturePackPrewarm(kBootPackPrewarmMaxHoldMs, true, 2U, 10U, true) &&
                !ShouldHoldBootForTexturePackPrewarm(50, true, 10U, 10U, true) &&
                ShouldHoldBootForTexturePackPrewarm(kBootPackPrewarmMaxHoldMs + 50, true, 0U, 1U, false) &&
                !ShouldHoldBootForTexturePackPrewarm(kBootPackPrewarmIndexMaxHoldMs, true, 0U, 1U, false),
            "ShouldHoldBootForTexturePackPrewarm bounds indexed wait to 250 ms and cold-index wait to 600 ms");
  }

  // 4c. Handheld anisotropy cap: docked preserves configured aniso, handheld caps <= 8x.
  Require(Fast::Deko3d::EffectiveDeko3dAnisotropy(0U, true) == 0U &&
              Fast::Deko3d::EffectiveDeko3dAnisotropy(0U, false) == 0U &&
              Fast::Deko3d::EffectiveDeko3dAnisotropy(1U, false) == 1U &&
              Fast::Deko3d::EffectiveDeko3dAnisotropy(2U, true) == 2U &&
              Fast::Deko3d::EffectiveDeko3dAnisotropy(2U, false) == 2U &&
              Fast::Deko3d::EffectiveDeko3dAnisotropy(4U, true) == 4U &&
              Fast::Deko3d::EffectiveDeko3dAnisotropy(4U, false) == 4U &&
              Fast::Deko3d::EffectiveDeko3dAnisotropy(8U, true) == 8U &&
              Fast::Deko3d::EffectiveDeko3dAnisotropy(8U, false) == 8U &&
              Fast::Deko3d::EffectiveDeko3dAnisotropy(16U, true) == 16U &&
              Fast::Deko3d::EffectiveDeko3dAnisotropy(16U, false) == 8U,
          "EffectiveDeko3dAnisotropy caps anisotropy to <= 8x in handheld while preserving docked config");

  // 5. 64x16 Maxwell CBC-aligned partial DRS clear rect when HwCompression is
  //    active (falling back to full Alloc if Extent is unset), extent rect otherwise.
  const auto compClear = PlanPicaColorClearRect(true, 900U, 1500U, 1080U, 1800U);
  const auto compClamped = PlanPicaColorClearRect(true, 1050U, 1795U, 1080U, 1800U);
  const auto compUnset = PlanPicaColorClearRect(true, 0U, 0U, 1080U, 1800U);
  const auto rawClear = PlanPicaColorClearRect(false, 900U, 1500U, 1080U, 1800U);
  Require(compClear == Fast::Deko3d::PicaRect{0, 0, 960, 1504} &&
              compClamped == Fast::Deko3d::PicaRect{0, 0, 1080, 1800} &&
              compUnset == Fast::Deko3d::PicaRect{0, 0, 1080, 1800} &&
              rawClear == Fast::Deko3d::PicaRect{0, 0, 900, 1500},
          "compressed color clears align DRS extent outward to 64x16 CBC tiles inside Alloc; uncompressed clears cover extent");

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

  // 8. Active DRS depth-clear scissor rect (including 64x16 CBC alignment) and blackout post-FX skip.
  Require(PlanPicaDepthClearRect(1080U, 1920U, 600U, 1067U) == Fast::Deko3d::PicaRect{0, 0, 600, 1067} &&
              PlanPicaDepthClearRect(1080U, 1920U, 600U, 1067U, true) == Fast::Deko3d::PicaRect{0, 0, 640, 1072} &&
              PlanPicaDepthClearRect(1080U, 1920U, 0U, 0U) == Fast::Deko3d::PicaRect{0, 0, 1080, 1920} &&
              PlanPicaDepthClearRect(1080U, 1920U, 0U, 0U, true) == Fast::Deko3d::PicaRect{0, 0, 1080, 1920} &&
              PlanPicaDepthClearRect(1080U, 1920U, 1200U, 2000U) == Fast::Deko3d::PicaRect{0, 0, 1080, 1920} &&
              !ShouldSkipBlackoutPostEffects(false) && ShouldSkipBlackoutPostEffects(true),
          "depth clear scissors strictly to active DRS extent (64x16-aligned when CBC) and solid blackouts skip bloom/AO post-FX");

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

    // 10b. Wave C2: barriers between passes of one GPU-only post-FX chain
    //      (RenderPicaBloom, RenderPicaSmaa, RenderPicaSmaaAndBloomInterleaved)
    //      and the MSAA depth-resolve barriers. Default stays DkBarrier_Full +
    //      Image; config/deko3d_lean_barriers may only relax a hazard-free
    //      color-only chain to DkBarrier_Fragments + Image.
    {
      namespace D = Fast::Deko3d;
      struct C2 {
        static constexpr D::PicaPostBetweenPassesInputs Inputs(uint32_t bits) noexcept {
          D::PicaPostBetweenPassesInputs in{};
          in.LeanBarriers = (bits & 1U) != 0U;
          in.AnyTargetHwCompressed = (bits & 2U) != 0U;
          in.DepthStencilWritten = (bits & 4U) != 0U;
          in.SamplesDepthStencil = (bits & 8U) != 0U;
          in.Used2dEngine = (bits & 16U) != 0U;
          in.ConsumerUnknown = (bits & 32U) != 0U;
          in.DescriptorWritten = (bits & 64U) != 0U;
          in.CodeWritten = (bits & 128U) != 0U;
          in.ImageUploaded = (bits & 256U) != 0U;
          return in;
        }
        static constexpr bool Same(const D::PicaPostFxBarrierPlan& a, const D::PicaPostFxBarrierPlan& b) noexcept {
          return a.EmitPreWfi == b.EmitPreWfi && a.Mode == b.Mode && a.Flags == b.Flags;
        }
        // Exhaustive over all 2^9 input combinations.
        static constexpr uint32_t Violations() noexcept {
          uint32_t violations = 0U;
          for (uint32_t bits = 0U; bits < 512U; ++bits) {
            const D::PicaPostBetweenPassesInputs in = Inputs(bits);
            const D::PicaPostFxBarrierPlan plan = D::PlanPicaPostBetweenPassesBarrier(in);
            const D::PicaPostFxBarrierPlan strict =
                D::PlanPicaPostFxBarrier(in.DescriptorWritten, in.CodeWritten, in.ImageUploaded);
            const bool hazard = (bits & ~1U) != 0U;
            if (in.LeanBarriers && !hazard) {
              // The single relaxed case: fragment ordering + Image only.
              if (plan.EmitPreWfi || plan.Mode != D::kDekoBarrierFragments || plan.Flags != D::kDekoInvalidateImage) {
                ++violations;
              }
            } else if (!Same(plan, strict) || plan.Mode != D::kDekoBarrierFull) {
              // Lean off, or any hazard: byte-identical to the strict post-FX plan.
              ++violations;
            }
            // A mode below Full never carries L2Cache/Descriptors/Shader/Zcull.
            if (plan.Mode < D::kDekoBarrierFull && plan.Flags != D::kDekoInvalidateImage) {
              ++violations;
            }
            // L2Cache invalidation always rides DkBarrier_Full behind a pre-WFI.
            if ((plan.Flags & D::kDekoInvalidateL2Cache) != 0U &&
                (!plan.EmitPreWfi || plan.Mode != D::kDekoBarrierFull)) {
              ++violations;
            }
            if ((plan.Flags & D::kDekoInvalidateImage) == 0U) {
              ++violations;
            }
            // Dirty-target trackers are cleared by a Full barrier only.
            if (D::PicaPostBarrierDrainsRop(plan) != (plan.Mode == D::kDekoBarrierFull)) {
              ++violations;
            }
          }
          return violations;
        }
        static constexpr uint32_t RelaxedCases() noexcept {
          uint32_t relaxed = 0U;
          for (uint32_t bits = 0U; bits < 512U; ++bits) {
            if (D::PlanPicaPostBetweenPassesBarrier(Inputs(bits)).Mode != D::kDekoBarrierFull) {
              ++relaxed;
            }
          }
          return relaxed;
        }
      };
      static_assert(C2::Violations() == 0U);
      static_assert(C2::RelaxedCases() == 1U);
      Require(C2::Violations() == 0U && C2::RelaxedCases() == 1U,
              "Wave C2: of 512 between-pass input cases exactly one (lean, hazard-free) relaxes to Fragments + Image");

      const D::PicaPostFxBarrierPlan strictPost = D::PlanPicaPostFxBarrier(false, false, false);
      static_assert(C2::Same(D::PlanPicaPostBetweenPassesBarrier(D::PicaPostBetweenPassesInputs{}),
                             D::PlanPicaPostFxBarrier(false, false, false)));
      // Default config: every site keeps the pre-C2 DkBarrier_Full + Image barrier.
      Require(C2::Same(D::PlanPicaPostColorChainBarrier(false, false), strictPost) &&
                  C2::Same(D::PlanPicaPostColorChainBarrier(false, true), strictPost) &&
                  C2::Same(D::PlanPicaPostStencilWaveBarrier(false, false), strictPost) &&
                  C2::Same(D::PlanPicaPostStencilWaveBarrier(false, true), strictPost) &&
                  C2::Same(D::PlanPicaPostTrailingBarrier(), strictPost),
              "Wave C2: default between-pass barriers are unchanged DkBarrier_Full + Image at every site");
      // Lean opt-in: only the uncompressed color-only chain relaxes.
      const D::PicaPostFxBarrierPlan leanColor = D::PlanPicaPostColorChainBarrier(true, false);
      Require(!leanColor.EmitPreWfi && leanColor.Mode == D::kDekoBarrierFragments &&
                  leanColor.Flags == D::kDekoInvalidateImage && !D::PicaPostBarrierDrainsRop(leanColor),
              "Wave C2: lean uncompressed color chain uses Fragments + Image and leaves dirty-target trackers set");
      Require(C2::Same(D::PlanPicaPostColorChainBarrier(true, true), strictPost) &&
                  D::PicaPostBarrierDrainsRop(D::PlanPicaPostColorChainBarrier(true, true)),
              "Wave C2: a CBC-compressed surface keeps DkBarrier_Full even with lean barriers");
      Require(C2::Same(D::PlanPicaPostStencilWaveBarrier(true, false), strictPost) &&
                  C2::Same(D::PlanPicaPostStencilWaveBarrier(true, true), strictPost),
              "Wave C2: a wave that wrote stencil keeps DkBarrier_Full even with lean barriers");
      Require(C2::Same(D::PlanPicaPostTrailingBarrier(), strictPost) &&
                  D::PicaPostBarrierDrainsRop(D::PlanPicaPostTrailingBarrier()),
              "Wave C2: a trailing barrier with an unknown consumer keeps DkBarrier_Full");

      // MSAA depth resolve / deferred depth clear: Z24S8 -> TEX is always Full.
      const D::PicaPostFxBarrierPlan resolveNoZcull = D::PlanPicaDepthResolveBarrier(false);
      const D::PicaPostFxBarrierPlan resolveZcull = D::PlanPicaDepthResolveBarrier(true);
      Require(!resolveNoZcull.EmitPreWfi && resolveNoZcull.Mode == D::kDekoBarrierFull &&
                  resolveNoZcull.Flags == D::kDekoInvalidateImage && !resolveZcull.EmitPreWfi &&
                  resolveZcull.Mode == D::kDekoBarrierFull &&
                  resolveZcull.Flags == (D::kDekoInvalidateImage | D::kDekoInvalidateZcull) &&
                  D::PicaPostBarrierDrainsRop(resolveNoZcull) && D::PicaPostBarrierDrainsRop(resolveZcull),
              "Wave C2: depth-resolve barriers stay DkBarrier_Full + Image (+ Zcull), never L2Cache");
      std::puts("sm3dl_deko3d_backend_tests: Wave C2 post-FX between-pass barriers: ok");
    }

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
  // bounds (8..1024, covering narrow 8xN/Nx8 trim/spike strips), and 1.0x
  // same-resolution pack replacements.
  Require(ShouldGpuScaleForceTexture(true, false, false, 1024U, 1024U, false, 0U, 0U),
          "accepts unreplaced 1024x1024 dynamic tileset atlas");
  Require(ShouldGpuScaleForceTexture(true, false, false, 128U, 128U, false, 0U, 0U),
          "accepts unreplaced 128x128 3D actor texture");
  Require(ShouldGpuScaleForceTexture(true, false, false, 8U, 8U, false, 0U, 0U) &&
              ShouldGpuScaleForceTexture(true, false, false, 8U, 64U, false, 0U, 0U) &&
              ShouldGpuScaleForceTexture(true, false, false, 64U, 8U, false, 0U, 0U) &&
              ShouldGpuScaleForceTexture(true, false, false, 16U, 16U, false, 0U, 0U) &&
              ShouldGpuScaleForceTexture(true, false, false, 1024U, 512U, false, 0U, 0U),
          "accepts boundary native dimensions 8..1024");
  Require(ShouldGpuScaleForceTexture(true, false, false, 8U, 32U, true, 8U, 32U) &&
              ShouldGpuScaleForceTexture(true, false, false, 128U, 32U, true, 128U, 32U) &&
              ShouldGpuScaleForceTexture(true, false, false, 256U, 256U, true, 256U, 256U),
          "accepts 1.0x same-resolution denoised texture-pack replacements");

  // Enabled ON rejects >= 2x HD pack replacements, 1-mip <=512 2D UI textures,
  // RTTs, and out-of-range dimensions (< 8 px 1D ramps or > 1024 px).
  Require(!ShouldGpuScaleForceTexture(true, false, false, 128U, 32U, true, 512U, 128U) &&
              !ShouldGpuScaleForceTexture(true, false, false, 128U, 32U, true, 256U, 64U) &&
              !ShouldGpuScaleForceTexture(true, false, false, 128U, 32U, true, 64U, 16U),
          "rejects 4x/2x HD pack textures and mismatched-resolution replacements");
  Require(!ShouldGpuScaleForceTexture(true, true, false, 128U, 128U, false, 0U, 0U) &&
              !ShouldGpuScaleForceTexture(true, true, false, 128U, 32U, true, 128U, 32U),
          "rejects 1-mip <=512 2D UI textures");
  Require(ShouldGpuScaleForceTexture(true, true, false, 128U, 128U, false, 0U, 0U, false, 12U, false, 4U) &&
              ShouldGpuScaleForceTexture(true, true, false, 256U, 256U, true, 256U, 256U, false, 13U, false, 5U) &&
              ShouldGpuScaleForceTexture(true, true, false, 1024U, 512U, false, 0U, 0U, false, 12U, false, 1U) &&
              ShouldGpuScaleForceTexture(true, true, false, 1024U, 512U, true, 1024U, 512U, false, 12U, false, 1U) &&
              !ShouldGpuScaleForceTexture(true, true, false, 128U, 128U, false, 0U, 0U, false, 11U, false, 4U) &&
              !ShouldGpuScaleForceTexture(true, true, false, 1024U, 512U, false, 0U, 0U, false, 9U, false, 1U) &&
              !ShouldGpuScaleForceTexture(true, true, false, 1024U, 512U, false, 0U, 0U, false, 12U, true, 1U) &&
              !ShouldGpuScaleForceTexture(true, true, false, 256U, 256U, true, 1024U, 1024U, false, 12U, false, 4U),
          "world ScaleForce accepts mipmapped (>1) and static panoramic (>512) non-font color backdrops under fallback 2D classification while rejecting fonts, dynamic sheets, and 4x packs");
  Require(!ShouldGpuScaleForceTexture(true, false, true, 256U, 256U, false, 0U, 0U) &&
              !ShouldGpuScaleForceTexture(true, false, true, 1024U, 1024U, false, 0U, 0U),
          "rejects render-target / framebuffer textures");
  Require(!ShouldGpuScaleForceTexture(true, false, false, 4U, 64U, false, 0U, 0U) &&
              !ShouldGpuScaleForceTexture(true, false, false, 64U, 7U, false, 0U, 0U) &&
              !ShouldGpuScaleForceTexture(true, false, false, 2048U, 1024U, false, 0U, 0U) &&
              !ShouldGpuScaleForceTexture(true, false, false, 1024U, 2048U, false, 0U, 0U),
          "rejects textures below 8 px or above 1024 px");

  // 2a. Optional static GPU ScaleForce on large unreplaced non-font 2D color art (128..512 px).
  Require(!ResolveGpuScaleForceLargeUnreplaced2d(false, false, "") &&
              ResolveGpuScaleForceLargeUnreplaced2d(true, false, "") &&
              ResolveGpuScaleForceLargeUnreplaced2d(false, true, "1\n") &&
              ResolveGpuScaleForceLargeUnreplaced2d(false, true, "") &&
              !ResolveGpuScaleForceLargeUnreplaced2d(true, true, "0\n"),
          "config/gpu_scaleforce_2d cleanly overrides TitleHooks::GpuScaleForceLargeUnreplaced2d");
  Require(IsPicaScaleForceFontOrMaskFormat(5U) && IsPicaScaleForceFontOrMaskFormat(7U) &&
              IsPicaScaleForceFontOrMaskFormat(8U) && IsPicaScaleForceFontOrMaskFormat(9U) &&
              IsPicaScaleForceFontOrMaskFormat(10U) && IsPicaScaleForceFontOrMaskFormat(11U) &&
              !IsPicaScaleForceFontOrMaskFormat(0U) && !IsPicaScaleForceFontOrMaskFormat(12U) &&
              !IsPicaScaleForceFontOrMaskFormat(13U),
          "IsPicaScaleForceFontOrMaskFormat excludes LA8/L8/A8/LA4/L4/A4 fonts and masks");
  Require(IsPicaScaleForcePureGlyphMaskFormat(8U) && IsPicaScaleForcePureGlyphMaskFormat(9U) &&
              IsPicaScaleForcePureGlyphMaskFormat(11U) &&
              !IsPicaScaleForcePureGlyphMaskFormat(5U) && !IsPicaScaleForcePureGlyphMaskFormat(7U) &&
              !IsPicaScaleForcePureGlyphMaskFormat(10U),
          "IsPicaScaleForcePureGlyphMaskFormat isolates A8/LA4/A4 while allowing 3D world LA8/L8/L4");
  Require(ShouldGpuScaleForceTexture(true, false, false, 64U, 64U, false, 0U, 0U, false, 7U, false, 1U) &&
              ShouldGpuScaleForceTexture(true, false, false, 128U, 128U, false, 0U, 0U, false, 5U, false, 1U) &&
              ShouldGpuScaleForceTexture(true, false, false, 64U, 64U, false, 0U, 0U, false, 10U, false, 1U) &&
              !ShouldGpuScaleForceTexture(true, false, false, 64U, 64U, false, 0U, 0U, false, 8U, false, 1U) &&
              !ShouldGpuScaleForceTexture(true, false, false, 64U, 64U, false, 0U, 0U, false, 11U, false, 1U),
          "3D world ScaleForce accepts L8/LA8/L4 grayscale stone/metal textures while still excluding A8/A4 masks");
  Require(ResolveScaleForceStaticMipLevels(512U, 512U, false) == 5U &&
              ResolveScaleForceStaticMipLevels(256U, 256U, false) == 4U &&
              ResolveScaleForceStaticMipLevels(128U, 128U, false) == 3U &&
              ResolveScaleForceStaticMipLevels(64U, 64U, false) == 2U &&
              ResolveScaleForceStaticMipLevels(32U, 32U, false) == 1U &&
              ResolveScaleForceStaticMipLevels(512U, 512U, true) == 1U,
          "ResolveScaleForceStaticMipLevels generates full 3D world mip pyramid down to 32 px and 1 mip for 2D UI");
  Require(ShouldGpuScaleForceTexture(false, true, false, 128U, 128U, false, 0U, 0U, true, 0U, false) &&
              ShouldGpuScaleForceTexture(false, true, false, 512U, 256U, false, 0U, 0U, true, 12U, false) &&
              ShouldGpuScaleForceTexture(false, true, false, 512U, 512U, false, 0U, 0U, true, 13U, false) &&
              ShouldGpuScaleForceTexture(false, true, false, 256U, 256U, true, 256U, 256U, true, 0U, false) &&
              ShouldGpuScaleForceTexture(true, true, false, 512U, 256U, true, 512U, 256U, true, 12U, false),
          "opt-in large 2D color art (128..512) accepts unreplaced and 1.0x same-resolution pack backdrops");
  Require(!ShouldGpuScaleForceTexture(false, true, false, 64U, 64U, false, 0U, 0U, true, 0U, false) &&
              !ShouldGpuScaleForceTexture(false, true, false, 128U, 64U, false, 0U, 0U, true, 0U, false) &&
              !ShouldGpuScaleForceTexture(false, true, false, 1024U, 512U, false, 0U, 0U, true, 0U, false) &&
              !ShouldGpuScaleForceTexture(false, true, false, 256U, 256U, false, 0U, 0U, true, 11U, false) &&
              !ShouldGpuScaleForceTexture(false, true, false, 256U, 256U, false, 0U, 0U, true, 9U, false) &&
              !ShouldGpuScaleForceTexture(false, true, false, 256U, 256U, true, 512U, 512U, true, 0U, false) &&
              !ShouldGpuScaleForceTexture(false, true, false, 256U, 256U, true, 1024U, 1024U, true, 0U, false) &&
              !ShouldGpuScaleForceTexture(false, true, false, 256U, 256U, false, 0U, 0U, true, 0U, true) &&
              !ShouldGpuScaleForceTexture(false, true, true, 256U, 256U, false, 0U, 0U, true, 0U, false),
          "large 2D ScaleForce rejects tiny icons, >512 sheets, fonts/masks, >=2x HD pack replacements, dynamic textures, and RTTs");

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
              ResolveGpuScaleForceFactor(1024U, 512U, true, 0U, /*dirtyTileEligible=*/true) == 4U &&
              ResolveGpuScaleForceFactor(512U, 1024U, false, 0U, /*dirtyTileEligible=*/true) == 4U &&
              ResolveGpuScaleForceFactor(512U, 512U, false, 0U, /*dirtyTileEligible=*/true) == 4U &&
              ResolveGpuScaleForceFactor(1024U, 1024U, true, 2U, /*dirtyTileEligible=*/true) == 2U &&
              ResolveGpuScaleForceFactor(1024U, 1024U, false, 2U, /*dirtyTileEligible=*/true) == 2U &&
              ResolveGpuScaleForceFactor(1024U, 1024U, false, 4U, /*dirtyTileEligible=*/true) == 4U,
          "dirty-tile dynamic atlases run at true 4x (4096x4096) docked and handheld unless overridden to 2x");
  Require(Fast::Deko3d::ResolveScaleForceDynamicAtlasMipLevels(true, 4096U, 4096U) == 3U &&
              Fast::Deko3d::ResolveScaleForceDynamicAtlasMipLevels(true, 2048U, 2048U) == 3U &&
              Fast::Deko3d::ResolveScaleForceDynamicAtlasMipLevels(true, 1024U, 1024U) == 1U &&
              Fast::Deko3d::ResolveScaleForceDynamicAtlasMipLevels(false, 4096U, 4096U) == 1U,
          "ResolveScaleForceDynamicAtlasMipLevels allocates Mip0..2 strictly for >=2048 dirty-tile dynamic atlases");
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
    const PicaSamplerKey mipOutKey = MakeScaleForceOutputSamplerKey(tex, 4096U, 4096U, 3U);
    Require(mipOutKey.MinLinear && mipOutKey.MagLinear && mipOutKey.Mip == PicaMipFilter::Linear &&
                mipOutKey.MinLevel == 0U && mipOutKey.MaxLevel == 2U && mipOutKey.LodBiasRaw == 0 &&
                mipOutKey.DrsLodBiasQuarters == kScaleForceDynamicAtlasLodBiasQuarters &&
                mipOutKey.WrapS == PicaWrap::Repeat && mipOutKey.WrapT == PicaWrap::MirroredRepeat,
            "mipmapped ScaleForce output sampler enables linear Mip0..2 filtering with crisp -0.75 LOD bias");
    const PicaSamplerKey mipCutoutOutKey = MakeScaleForceOutputSamplerKey(tex, 4096U, 4096U, 3U, true, true);
    Require(mipCutoutOutKey.Mip == PicaMipFilter::Linear &&
                mipCutoutOutKey.DrsLodBiasQuarters == kScaleForceDynamicAtlasLodBiasQuarters,
            "alpha-tested dynamic-atlas ScaleForce sampler keeps -0.75 LOD bias so 2D cutout tiles sample Mip0");
    Fast::Renderer3ds::PicaTextureView staticTex = tex;
    staticTex.Width = 128U;
    staticTex.Height = 128U;
    const PicaSamplerKey staticMipOutKey = MakeScaleForceOutputSamplerKey(staticTex, 512U, 512U, 5U, false);
    const PicaSamplerKey staticLargeMipOutKey = MakeScaleForceOutputSamplerKey(staticTex, 1024U, 1024U, 5U, false);
    Require(staticMipOutKey.MinLinear && staticMipOutKey.MagLinear &&
                staticMipOutKey.Mip == PicaMipFilter::Linear && staticMipOutKey.MinLevel == 0U &&
                staticMipOutKey.MaxLevel == 4U &&
                staticMipOutKey.DrsLodBiasQuarters == Fast::Deko3d::kScaleForceStaticMediumWorldLodBiasQuarters &&
                Fast::Deko3d::kScaleForceStaticMediumWorldLodBiasQuarters == -2 &&
                staticLargeMipOutKey.DrsLodBiasQuarters == Fast::Deko3d::kScaleForceStaticWorldLodBiasQuarters &&
                Fast::Deko3d::kScaleForceStaticWorldLodBiasQuarters == -1,
            "static 3D ScaleForce mipmapped sampler applies -0.50 on <=512x512 opaque world and -0.25 on >512px world");
    const PicaSamplerKey staticAlphaCutoutMipOutKey =
        MakeScaleForceOutputSamplerKey(staticTex, 512U, 512U, 5U, false, true);
    Require(staticAlphaCutoutMipOutKey.Mip == PicaMipFilter::Linear &&
                staticAlphaCutoutMipOutKey.DrsLodBiasQuarters ==
                    Fast::Deko3d::kScaleForceStaticWorldAlphaTestLodBiasQuarters &&
                Fast::Deko3d::kScaleForceStaticWorldAlphaTestLodBiasQuarters == 0,
            "alpha-tested cutout static ScaleForce sampler uses neutral 0.00 LOD bias to avoid Nyquist shimmer");
    const PicaSamplerKey staticSingleMipOutKey = MakeScaleForceOutputSamplerKey(staticTex, 512U, 512U, 1U, false);
    Require(staticSingleMipOutKey.Mip == PicaMipFilter::None && staticSingleMipOutKey.DrsLodBiasQuarters == 0,
            "single-mip static ScaleForce output sampler keeps neutral 0 LOD bias");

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

  // 4. Reusable dynamic-atlas slot pool (128 MiB budget): repeated mutations of
  //    a 4x 1024x1024 -> 4096x4096 Mip0..2 (~84 MiB) atlas reuse slot 0 with
  //    zero memory growth, spare headroom accommodates secondary atlases, and
  //    in-flight 1-frame-old slots are never evicted prematurely.
  {
    constexpr uint64_t kAtlas4xMipBytes = 84ULL << 20;
    constexpr uint64_t kAtlas2xBytes = 16ULL << 20;
    constexpr uint64_t kLargeAltBytes = 64ULL << 20;
    Require(kPicaScaleForceDynamicBudgetBytes >= (256ULL << 20),
            "dynamic ScaleForce pool budget >= 256 MiB holds multiple concurrent 4x atlases and panoramic backdrops");
    // Verify default 256 MiB pool holds concurrent 84 MiB 4096x4096 Mip0..2 + 64 MiB 4096x4096 backdrop.
    {
      PicaScaleForceDynamicSlotPool fullPool(kPicaScaleForceDynamicBudgetBytes);
      const PicaScaleForceDynamicKey k0{0x18100000U, 1024U, 1024U, 13U};
      const PicaScaleForceDynamicKey k1{0x18200000U, 1024U, 1024U, 12U};
      const uint8_t wc = PicaScaleForceWrapFlags(PicaWrap::ClampToEdge, PicaWrap::ClampToEdge);
      const auto a0 = fullPool.Acquire(k0, 0x1111ULL, 0U, wc, 10U, 4096U, 4096U, kAtlas4xMipBytes, 3U);
      Require(a0.Action == PicaScaleForceSlotAction::AllocateNew && a0.SlotIndex == 0U,
              "default dynamic pool allocates 84 MiB primary atlas");
      fullPool.CommitAllocation(a0.SlotIndex, k0, 0x1111ULL, 0U, wc, 10U, 4096U, 4096U, kAtlas4xMipBytes, 3U);
      const auto a1 = fullPool.Acquire(k1, 0x2222ULL, 0U, wc, 10U, 4096U, 4096U, kLargeAltBytes, 1U);
      Require(a1.Action == PicaScaleForceSlotAction::AllocateNew && a1.SlotIndex == 1U &&
                  !a1.ReplacesExistingAllocation,
              "default 256 MiB dynamic pool fits second concurrent 64 MiB 4x backdrop alongside 84 MiB atlas");
    }
    // Exercise tight 128 MiB budget eviction hysteresis and in-flight slot protection.
    PicaScaleForceDynamicSlotPool pool(128ULL << 20);
    const PicaScaleForceDynamicKey atlasKey{0x18100000U, 1024U, 1024U, 13U};
    const uint8_t wrapClamp = PicaScaleForceWrapFlags(PicaWrap::ClampToEdge, PicaWrap::ClampToEdge);

    // First upload allocates slot 0 (84 MiB, 4096x4096 Mip0..2).
    const auto first = pool.Acquire(atlasKey, 0xAAAA0001ULL, 0U, wrapClamp, 10U, 4096U, 4096U, kAtlas4xMipBytes, 3U);
    Require(first.Action == PicaScaleForceSlotAction::AllocateNew && first.SlotIndex == 0U &&
                !first.ReplacesExistingAllocation,
            "first 1024x1024 -> 4096x4096 Mip0..2 atlas allocates slot 0");
    pool.CommitAllocation(first.SlotIndex, atlasKey, 0xAAAA0001ULL, 0U, wrapClamp, 10U, 4096U, 4096U,
                          kAtlas4xMipBytes, 3U);
    Require(pool.AllocatedSlots() == 1U && pool.TotalBytes() == kAtlas4xMipBytes &&
                pool.Slot(0U).MipLevels == 3U,
            "dynamic pool records 1 allocated 84 MiB 4x Mip0..2 slot");

    // Unchanged hash on subsequent steady frames hits clean (0 GPU passes, 0 allocations).
    for (uint64_t frame = 11U; frame <= 15U; ++frame) {
      const auto hit = pool.Acquire(atlasKey, 0xAAAA0001ULL, 0U, wrapClamp, frame, 4096U, 4096U, kAtlas4xMipBytes, 3U);
      Require(hit.Action == PicaScaleForceSlotAction::HitClean && hit.SlotIndex == 0U,
              "steady frames with identical contentHash hit clean with zero ScaleForce passes");
    }

    // 100 rapid animation-strip mutations of the same (addr, 1024, 1024, 13)
    // ALWAYS reuse slot 0 in place without allocating or growing memory.
    for (uint64_t step = 0U; step < 100U; ++step) {
      const uint64_t frame = 16U + step;
      const uint64_t hash = 0xBBBB0000ULL + (step % 8U);
      const auto mut = pool.Acquire(atlasKey, hash, 0U, wrapClamp, frame, 4096U, 4096U, kAtlas4xMipBytes, 3U);
      Require(mut.Action == PicaScaleForceSlotAction::ReuseInPlace && mut.SlotIndex == 0U &&
                  !mut.ReplacesExistingAllocation,
              "repeated dynamic 4x atlas mutations reuse slot 0 in place");
      Require(pool.AllocatedSlots() == 1U && pool.TotalBytes() == kAtlas4xMipBytes,
              "dynamic 4x atlas slot pool memory never grows across repeated mutations");
    }

    // BUG-2 regression: 1-frame reuse/takeover/eviction MUST be refused so
    // Frame N-1 Subch-0 TEX reads never race Subch-4 writes or slot retirement;
    // reuse/eviction is only allowed once >= kPicaScaleForceDynamicIdleFrames (2)
    // frames have elapsed.
    static_assert(kPicaScaleForceDynamicIdleFrames == 2U);
    Require(!PicaScaleForceDynamicSlotPool::IsSlotIdleForReuse(115U, 115U) &&
                !PicaScaleForceDynamicSlotPool::IsSlotIdleForReuse(115U, 116U) &&
                PicaScaleForceDynamicSlotPool::IsSlotIdleForReuse(115U, 117U),
            "dynamic ScaleForce slot requires >= 2 completed frames before takeover/eviction");
    const PicaScaleForceDynamicKey nextLevelKey{0x18500000U, 1024U, 1024U, 13U};
    const auto tooSoonSameDim =
        pool.Acquire(nextLevelKey, 0xCCCC0001ULL, 0U, wrapClamp, 116U, 4096U, 4096U, kAtlas4xMipBytes, 3U);
    Require(tooSoonSameDim.Action == PicaScaleForceSlotAction::Unavailable &&
                pool.FindEvictableIdleSlot(116U) == kPicaScaleForceDynamicMaxSlots,
            "1-frame-old 84 MiB dynamic ScaleForce slot refuses same-dim takeover and eviction");

    // Level transition to a new guest address with identical 4096x4096 Mip0..2 extent
    // once >= 2 frames have elapsed reuses the existing slot 0 in place.
    const auto transition =
        pool.Acquire(nextLevelKey, 0xCCCC0001ULL, 0U, wrapClamp, 200U, 4096U, 4096U, kAtlas4xMipBytes, 3U);
    Require(transition.Action == PicaScaleForceSlotAction::ReuseInPlace && transition.SlotIndex == 0U &&
                pool.AllocatedSlots() == 1U && pool.TotalBytes() == kAtlas4xMipBytes,
            "same-size 4x Mip0..2 dynamic atlas at a new address reuses idle slot 0 with zero churn");

    // 1 frame after frame 200 (frame 201), slot 0 is still in flight on the GPU:
    // an allocation exceeding remaining headroom (84 + 64 > 128 MiB) MUST refuse eviction,
    // while a smaller secondary atlas (16 MiB, 84 + 16 <= 128 MiB) fits in spare slot 1.
    const auto overBudgetTooSoon =
        pool.Acquire(nextLevelKey, 0xCCCC0001ULL, 0U, wrapClamp, 201U, 4096U, 4096U, kLargeAltBytes, 1U);
    Require(overBudgetTooSoon.Action == PicaScaleForceSlotAction::Unavailable &&
                pool.FindEvictableIdleSlot(201U) == kPicaScaleForceDynamicMaxSlots,
            "over-budget allocation refuses to evict 1-frame-old in-flight 84 MiB slot and never aliases mip counts");

    // Once >= 2 frames have elapsed (frame 202), replacing with a 2x override
    // (2048x2048, 16 MiB) or a different mip count fits cleanly without racing slot 0.
    const auto spareOrReplace =
        pool.Acquire(nextLevelKey, 0xCCCC0001ULL, 0U, wrapClamp, 202U, 2048U, 2048U, kAtlas2xBytes, 1U);
    Require(spareOrReplace.Action == PicaScaleForceSlotAction::AllocateNew &&
                spareOrReplace.SlotIndex < kPicaScaleForceDynamicMaxSlots,
            "128 MiB budget accommodates secondary dynamic slot cleanly");
    const auto undock =
        pool.Acquire(nextLevelKey, 0xCCCC0001ULL, 0U, wrapClamp, 202U, 4096U, 4096U, kLargeAltBytes, 1U);
    Require(undock.Action == PicaScaleForceSlotAction::AllocateNew && undock.SlotIndex == 0U &&
                undock.ReplacesExistingAllocation,
            "once >= 2 idle frames elapse, over-budget allocation cleanly replaces idle slot 0");
    pool.CommitAllocation(undock.SlotIndex, nextLevelKey, 0xCCCC0001ULL, 0U, wrapClamp, 202U, 2048U, 2048U,
                          kAtlas2xBytes, 1U);
    Require(pool.AllocatedSlots() == 1U && pool.TotalBytes() == kAtlas2xBytes && pool.Slot(0U).MipLevels == 1U,
            "CommitAllocation updates slot mip count and shrinks pool to 16 MiB");

    // A second simultaneous handheld 2x atlas in the SAME frame allocates slot 1
    // instead of clobbering active slot 0.
    const PicaScaleForceDynamicKey secondSameFrameKey{0x18900000U, 1024U, 1024U, 13U};
    const auto second =
        pool.Acquire(secondSameFrameKey, 0xDDDD0001ULL, 0U, wrapClamp, 202U, 2048U, 2048U, kAtlas2xBytes);
    Require(second.Action == PicaScaleForceSlotAction::AllocateNew && second.SlotIndex == 1U &&
                !second.ReplacesExistingAllocation,
            "second simultaneous handheld 2x atlas in same frame allocates slot 1");
    pool.CommitAllocation(second.SlotIndex, secondSameFrameKey, 0xDDDD0001ULL, 0U, wrapClamp, 202U, 2048U, 2048U,
                          kAtlas2xBytes);
    Require(pool.AllocatedSlots() == 2U && pool.TotalBytes() == 2U * kAtlas2xBytes,
            "two concurrent handheld 2048x2048 slots occupy 32 MiB inside 128 MiB budget");

    // On frame 203 (only 1 frame elapsed), neither slot is evictable.
    Require(pool.FindEvictableIdleSlot(203U) == kPicaScaleForceDynamicMaxSlots,
            "1-frame-old dynamic ScaleForce slots stay non-evictable");
    // Touching slot 0 via its L1 LastUsedFrame pointer protects it from eviction on frame 204
    // while 2-frame-idle slot 1 becomes evictable.
    *pool.MutableLastUsedFrame(0U) = 204U;
    Require(pool.FindEvictableIdleSlot(204U) == 1U,
            "L1-touched slot 0 stays protected while >=2-frame-idle slot 1 is evictable");

    // InvalidateSlotContent forces a re-render on the next acquisition of the same hash.
    pool.InvalidateSlotContent(0U);
    const auto reRender = pool.Acquire(nextLevelKey, 0xCCCC0001ULL, 0U, wrapClamp, 205U, 2048U, 2048U, kAtlas2xBytes);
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
  // Page-hash accelerated PlanDirtyTileAtlasUpdate produces identical dirty/halo/scissor rects.
  {
    const size_t pages = atlasBytes >> 12U;
    std::vector<uint64_t> prevPh(pages), curPh(pages);
    for (size_t p = 0U; p < pages; ++p) {
      uint64_t h0 = 0x123456789ABCDEF0ULL ^ p;
      uint64_t h1 = 0x123456789ABCDEF0ULL ^ p;
      for (size_t i = 0U; i < 4096U; ++i) {
        h0 = (h0 * 1099511628211ULL) ^ shadow[(p << 12U) + i];
        h1 = (h1 * 1099511628211ULL) ^ manyCur[(p << 12U) + i];
      }
      prevPh[p] = h0;
      curPh[p] = h1;
    }
    DirtyAtlasUpdatePlan hintedPlan{};
    PlanDirtyTileAtlasUpdate(kFmt, kW, kH, 4U, shadow, manyCur, hintedPlan, false, false, prevPh, curPh);
    Require(hintedPlan.Mode == plan.Mode && hintedPlan.DirtyTiles == plan.DirtyTiles &&
                hintedPlan.DirtyRects == plan.DirtyRects &&
                hintedPlan.UpscaleScissorRects == plan.UpscaleScissorRects,
            "4 KiB page-hash fast-skip produces identical DirtyAtlasUpdatePlan");
  }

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
  Require(!IsSubTilePackResolutionEligible(32U, 512U, 32U, 512U, 4U) &&
              !IsSubTilePackResolutionEligible(32U, 512U, 32U, 512U, 2U) &&
              IsSubTilePackResolutionEligible(32U, 512U, 32U, 512U, 1U) &&
              IsSubTilePackResolutionEligible(64U, 1024U, 32U, 512U, 4U),
          "IsSubTilePackResolutionEligible skips <= 1x pack sheets on upscaled atlases");
  Require(!ComputeSubTileBlitPlan(*matches[0], 32U, 512U, 4U, 4096U, 4096U, badBlit) &&
              !ComputeSubTileBlitPlan(*matches[0], 32U, 512U, 2U, 2048U, 2048U, badBlit),
          "ComputeSubTileBlitPlan rejects 1x de-artifacted pack sheets so they never blur 2x/4x xBRZ tiles");
  SubTileBlitPlan blitNative{};
  Require(ComputeSubTileBlitPlan(*matches[0], 32U, 512U, 1U, 1024U, 1024U, blitNative) &&
              blitNative.SrcRect == (DirtyAtlasRect{0U, 72U, 24U, 24U}) &&
              blitNative.DstRect == (DirtyAtlasRect{360U, 0U, 24U, 24U}) && !blitNative.UseLinearFilter,
          "1x pack -> 1x target sub-tile blit remains allowed with Nearest filtering");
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
          // Even when sub-tile rules exist, if the pack has full-atlas candidates
          // (PackMayHaveAnyTexture=true) Frame 0 runs a single cold probe so a
          // matching full-atlas HD replacement is never blocked.
          Require(decision == DirtyTilePackGateDecision::EnterDirtyTileWithColdProbe,
                  "Frame 0 of a large unmipmapped atlas enters dirty-tile with 1 cold probe when pack may match");
          ++coldProbesExecuted;
          quarantine.QuarantineImmediate(qKey, contentHash, f);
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
      Require(coldProbesExecuted == 1U && fallbackFullPathCount == 0U &&
                  fullAtlasRefreshesAfterFrame0 == 0U && lastRawWipesAfterFrame0 == 0U,
              "1000-frame dynamic atlas run performs at most 1 cold probe on Frame 0, zero fallbacks, zero wipes, and zero periodic full passes");
    }

    // Sub-tile-ruled atlas with NO full-atlas pack candidates skips probe completely;
    // with modern-only full-atlas candidates, runs ProbeModernThenDirtyTile.
    {
      DirtyTilePackGateContext subOnly{};
      subOnly.PackActive = true;
      subOnly.PackIndexReady = true;
      subOnly.PackHasIndexedTextures = true;
      subOnly.PackMayHaveAnyTexture = false;
      subOnly.HasSubTileRules = true;
      subOnly.IsLargeUnmipmappedAtlas = true;
      Require(PlanDirtyTileAtlasPackGate(subOnly) == DirtyTilePackGateDecision::EnterDirtyTileDirect,
              "sub-tile-ruled atlas with no full-atlas pack match enters dirty-tile directly");

      DirtyTilePackGateContext subWithFullModern = subOnly;
      subWithFullModern.PackMayHaveAnyTexture = true;
      subWithFullModern.PackModernOnly = true;
      Require(PlanDirtyTileAtlasPackGate(subWithFullModern) == DirtyTilePackGateDecision::ProbeModernThenDirtyTile,
              "sub-tile-ruled atlas with matching modern full-atlas candidate probes modern pack first");
    }
  }

  // 2. Progressive band-sliced full-atlas refresh: exact coverage, zero gaps,
  //    zero out-of-bounds, sub-tile alignment per band, and return to NoOp.
  {
    Require(ComputeProgressiveAtlasBandCount(1024U, 1024U, 4U, /*docked=*/true) == 64U &&
                ComputeProgressiveAtlasBandCount(1024U, 1024U, 4U, /*docked=*/false) == 128U &&
                ComputeProgressiveAtlasBandCount(1024U, 1024U, 4U, /*docked=*/true, /*opaqueBlackout=*/true) == 32U &&
                ComputeProgressiveAtlasBandCount(1024U, 1024U, 4U, /*docked=*/false, /*opaqueBlackout=*/true) == 64U &&
                ComputeProgressiveAtlasBandCount(512U, 512U, 4U, /*docked=*/true) == 16U &&
                ComputeProgressiveAtlasBandCount(512U, 512U, 4U, /*docked=*/false) == 32U &&
                ComputeProgressiveAtlasBandCount(512U, 512U, 4U, /*docked=*/true, /*opaqueBlackout=*/true) == 8U &&
                ComputeProgressiveAtlasBandCount(512U, 512U, 4U, /*docked=*/false, /*opaqueBlackout=*/true) == 16U &&
                ComputeProgressiveAtlasBandCount(256U, 256U, 4U, /*docked=*/false) == 1U,
            "ComputeProgressiveAtlasBandCount slices 4096x4096 into 64/128 live (32/64 blackout) bands and skips <2048x2048");

    for (const bool docked : {true, false}) {
      constexpr uint32_t kSrcW = 1024U;
      constexpr uint32_t kSrcH = 1024U;
      constexpr uint32_t kScale = 4U;
      constexpr uint32_t kDstW = kSrcW * kScale;
      constexpr uint32_t kDstH = kSrcH * kScale;
      const uint32_t expectedBands = docked ? 64U : 128U;
      const uint64_t expectedBandArea = docked ? (256ULL * 1024ULL) : (128ULL * 1024ULL);

      // Place one sub-tile cell in every band to verify per-band sub-tile matching.
      constexpr uint8_t kFmt = 13U;
      const size_t atlasBytes = DirtyTileBaseLevelBytes(kFmt, kSrcW, kSrcH);
      std::vector<uint8_t> rawAtlas(atlasBytes, 0x33U);
      std::vector<DynamicAtlasSubTileReplacement> rules;
      const uint32_t bandSrcH = kSrcH / expectedBands;
      for (uint32_t b = 0U; b < expectedBands; ++b) {
        const uint16_t cy = static_cast<uint16_t>(b * bandSrcH);
        const uint16_t ch = static_cast<uint16_t>(bandSrcH);
        const uint64_t h = HashSubTileRawBlocks(rawAtlas, kSrcW, kSrcH, kFmt, 16U, cy, 16U, ch);
        rules.push_back({kSrcW, kSrcH, kFmt, 16U, cy, 16U, ch, h, 32U, 32U, kFmt, 0x5500ULL + b, 0U, 0U, 16U, ch});
      }
      DynamicAtlasSubTileIndex subIdx;
      subIdx.Build(rules);
      std::vector<const DynamicAtlasSubTileReplacement*> matched;

      ProgressiveAtlasRefreshState prog{};
      const ProgressiveAtlasBand b0 = prog.Begin(kSrcW, kSrcH, kScale, docked, /*frame=*/100U);
      Require(b0.BandIndex == 0U && b0.BandCount == expectedBands && b0.NeedsSeedBlit &&
                  b0.SrcRect.X == 0U && b0.SrcRect.Y == 0U && b0.SrcRect.W == kSrcW &&
                  b0.DstRect.X == 0U && b0.DstRect.Y == 0U && b0.DstRect.W == kDstW &&
                  b0.DstRect.Area() == expectedBandArea && prog.Active() &&
                  prog.NextBandDstPixels() == expectedBandArea,
              "Band 0 requests 2D seed blit, sizes to per-clock target, and keeps progressive state active");

      // Multiple draws on the SAME frame (100) must NOT advance a second band!
      ProgressiveAtlasBand dupBand{};
      Require(!prog.AdvanceBand(100U, dupBand),
              "multiple draws binding the atlas on the same frame advance at most one band");

      uint32_t coveredSrcY = b0.SrcRect.Y + b0.SrcRect.H;
      uint32_t coveredDstY = b0.DstRect.Y + b0.DstRect.H;
      uint32_t totalMatchedCells = 0U;
      const std::array<DirtyAtlasRect, 1U> b0Span{b0.SrcRect};
      subIdx.MatchTouchedCells(kSrcW, kSrcH, kFmt, rawAtlas, b0Span, matched);
      Require(matched.size() == 1U && matched[0]->CellY == 0U, "Band 0 matches exactly its own sub-tile cell");
      totalMatchedCells += static_cast<uint32_t>(matched.size());

      for (uint32_t k = 1U; k < expectedBands; ++k) {
        ProgressiveAtlasBand bk{};
        Require(prog.AdvanceBand(100U + k, bk), "subsequent frames advance the next horizontal band");
        Require(bk.BandIndex == k && bk.BandCount == expectedBands && !bk.NeedsSeedBlit &&
                    bk.SrcRect.X == 0U && bk.SrcRect.W == kSrcW && bk.SrcRect.Y == coveredSrcY &&
                    bk.DstRect.X == 0U && bk.DstRect.W == kDstW && bk.DstRect.Y == coveredDstY &&
                    bk.SrcRect.Y + bk.SrcRect.H <= kSrcH && bk.DstRect.Y + bk.DstRect.H <= kDstH &&
                    bk.DstRect.Area() == expectedBandArea,
                "each progressive band is contiguous, sized to target, with zero gaps/overlap/OOB");
        coveredSrcY += bk.SrcRect.H;
        coveredDstY += bk.DstRect.H;
        const std::array<DirtyAtlasRect, 1U> bkSpan{bk.SrcRect};
        subIdx.MatchTouchedCells(kSrcW, kSrcH, kFmt, rawAtlas, bkSpan, matched);
        Require(matched.size() == 1U && matched[0]->CellY == static_cast<uint16_t>(k * bandSrcH),
                "each progressive band composites only overlapping sub-tile cells");
        totalMatchedCells += static_cast<uint32_t>(matched.size());
      }
      Require(!prog.Active() && prog.NextBandDstPixels() == 0ULL &&
                  coveredSrcY == kSrcH && coveredDstY == kDstH &&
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

    // Opaque blackout MUST keep progressive banding active on >= 2048x2048
    // atlases (32 bands / 512 Kpx docked, 64 bands / 256 Kpx handheld) so
    // blackout fades converge cleanly without a GPU spike.
    ProgressiveAtlasRefreshState blackoutDockedProg{};
    const ProgressiveAtlasBand blackoutDockedBand =
        blackoutDockedProg.Begin(1024U, 1024U, 4U, /*docked=*/true, /*frame=*/50U, /*opaqueBlackout=*/true);
    Require(blackoutDockedProg.Active() && blackoutDockedBand.BandCount == 32U &&
                blackoutDockedBand.NeedsSeedBlit &&
                blackoutDockedBand.DstRect.Area() == 512ULL * 1024ULL,
            "docked opaque blackout slices 4096x4096 into 32 bands (512 Kpx/band)");

    ProgressiveAtlasRefreshState blackoutHhProg{};
    const ProgressiveAtlasBand blackoutHhBand =
        blackoutHhProg.Begin(1024U, 1024U, 4U, /*docked=*/false, /*frame=*/50U, /*opaqueBlackout=*/true);
    Require(blackoutHhProg.Active() && blackoutHhBand.BandCount == 64U &&
                blackoutHhBand.NeedsSeedBlit &&
                blackoutHhBand.DstRect.Area() == 256ULL * 1024ULL,
            "handheld opaque blackout slices 4096x4096 into 64 bands (256 Kpx/band)");

    // BeginDeferredAfterSeed queues Band 0 for the next frame when another pass
    // already spent the current frame's ScaleForce pixel budget.
    ProgressiveAtlasRefreshState deferredProg{};
    deferredProg.BeginDeferredAfterSeed(1024U, 1024U, 4U, 128U, /*frame=*/70U);
    ProgressiveAtlasBand deferredBand{};
    Require(deferredProg.Active() && !deferredProg.CanAdvanceOnFrame(70U) &&
                !deferredProg.AdvanceBand(70U, deferredBand) &&
                deferredProg.CanAdvanceOnFrame(71U) &&
                deferredProg.NextBandDstPixels() == 128ULL * 1024ULL &&
                deferredProg.AdvanceBand(71U, deferredBand) &&
                deferredBand.BandIndex == 0U && deferredBand.BandCount == 128U &&
                deferredBand.DstRect.Area() == 128ULL * 1024ULL,
            "BeginDeferredAfterSeed holds Band 0 until the next frame without skipping Band 0");

    // Empty-band skip allows advancing consecutive bands on the same frame
    // when allowSameFrame=true, while blocking normal same-frame double advance.
    {
      ProgressiveAtlasRefreshState skipProg{};
      skipProg.BeginDeferredAfterSeed(1024U, 1024U, 4U, 128U, /*frame=*/80U);
      ProgressiveAtlasBand b0{};
      ProgressiveAtlasBand b1{};
      Require(skipProg.AdvanceBand(81U, b0, /*allowSameFrame=*/false) && b0.BandIndex == 0U &&
                  !skipProg.AdvanceBand(81U, b1, /*allowSameFrame=*/false) &&
                  skipProg.AdvanceBand(81U, b1, /*allowSameFrame=*/true) && b1.BandIndex == 1U,
              "AdvanceBand allows same-frame advance only when allowSameFrame=true for empty-band skipping");
    }

    // BuildNonZeroProgressiveBandSourceRects skips all-zero bands, trims empty
    // half-bands, and conservatively includes the 1-tile neighborhood around
    // non-zero tiles (respecting clamp vs wrap repeat).
    {
      using Fast::Deko3d::BuildNonZeroProgressiveBandSourceRects;
      constexpr uint8_t kFmt = 13U;
      constexpr uint32_t kW = 64U;
      constexpr uint32_t kH = 64U;
      std::vector<uint8_t> raw(DirtyTileBaseLevelBytes(kFmt, kW, kH), 0U);
      const std::array<DirtyAtlasRect, 1U> bandRow0{{{0U, 0U, kW, 8U}}};
      std::vector<DirtyAtlasRect> trimmed;
      BuildNonZeroProgressiveBandSourceRects(kFmt, kW, kH, raw, bandRow0, trimmed, false, false);
      Require(trimmed.empty(), "BuildNonZeroProgressiveBandSourceRects returns empty for all-zero band");

      // Mark tile (tx=3, ty=0) non-zero -> band row 0 keeps tx=2..4 (x=16..40, w=24).
      raw[(0U * 8U + 3U) * 64U + 7U] = 0x5AU;
      BuildNonZeroProgressiveBandSourceRects(kFmt, kW, kH, raw, bandRow0, trimmed, false, false);
      Require(trimmed.size() == 1U && trimmed[0] == (DirtyAtlasRect{16U, 0U, 24U, 8U}),
              "BuildNonZeroProgressiveBandSourceRects keeps exact 1-tile conservative halo around non-zero tile");

      // Mark tile (tx=0, ty=7) non-zero: clamped row 0 ignores ty=7; wrapRepeatT includes ty=7 -> tx=0..1 and tx=7!
      std::fill(raw.begin(), raw.end(), 0U);
      raw[(7U * 8U + 0U) * 64U + 12U] = 0xA5U;
      BuildNonZeroProgressiveBandSourceRects(kFmt, kW, kH, raw, bandRow0, trimmed, false, false);
      Require(trimmed.empty(), "Clamped band ignores non-zero tiles at opposite vertical edge");
      BuildNonZeroProgressiveBandSourceRects(kFmt, kW, kH, raw, bandRow0, trimmed, true, true);
      Require(trimmed.size() == 2U &&
                  trimmed[0] == (DirtyAtlasRect{0U, 0U, 16U, 8U}) &&
                  trimmed[1] == (DirtyAtlasRect{56U, 0U, 8U, 8U}),
              "Repeat-wrapped band preserves 1-tile wrap halo across vertical and horizontal edges");
    }

    // ClipSubTileBlitPlanToSourceRect clips HD sub-tile cells cleanly to exact
    // progressive bands and 2-texel halo borders without re-blitting full quadrants.
    {
      using Fast::Deko3d::ClipSubTileBlitPlanToSourceRect;
      using Fast::Deko3d::SubTileBlitPlan;
      const DynamicAtlasSubTileReplacement quadRule{
          1024U, 1024U, 13U, 0U, 512U, 512U, 512U, 0x1234ULL,
          512U, 512U, 13U, 0x5678ULL, 0U, 0U, 512U, 512U,
      };
      const SubTileBlitPlan fullQuad{
          /*SrcRect=*/{0U, 0U, 2048U, 2048U},
          /*DstRect=*/{0U, 2048U, 2048U, 2048U},
          /*UseLinearFilter=*/false,
      };
      SubTileBlitPlan clipped{};
      Require(ClipSubTileBlitPlanToSourceRect(quadRule, 2048U, 2048U, 4U, {0U, 520U, 1024U, 8U}, fullQuad, clipped) &&
                  clipped.SrcRect == (DirtyAtlasRect{0U, 32U, 2048U, 32U}) &&
                  clipped.DstRect == (DirtyAtlasRect{0U, 2080U, 2048U, 32U}) && !clipped.UseLinearFilter,
              "ClipSubTileBlitPlanToSourceRect clips 512x512 quadrant rule to exact 8-row progressive band");
      Require(ClipSubTileBlitPlanToSourceRect(quadRule, 2048U, 2048U, 4U, {24U, 512U, 2U, 24U}, fullQuad, clipped) &&
                  clipped.SrcRect == (DirtyAtlasRect{96U, 0U, 8U, 96U}) &&
                  clipped.DstRect == (DirtyAtlasRect{96U, 2048U, 8U, 96U}) && !clipped.UseLinearFilter,
              "ClipSubTileBlitPlanToSourceRect clips sub-tile cell to exact 2-texel halo border strip");
      Require(!ClipSubTileBlitPlanToSourceRect(quadRule, 2048U, 2048U, 4U, {0U, 0U, 1024U, 8U}, fullQuad, clipped),
              "ClipSubTileBlitPlanToSourceRect rejects disjoint clip rects");
    }

    // Fast 4-lane block hasher parity: HashRawTileBlockBytes matches HashSubTileRawBlocks
    // for every PICA tile stride (32B, 64B, 128B, 256B) and tail sizes.
    {
      for (const uint8_t fmt : {uint8_t{12U}, uint8_t{13U}, uint8_t{2U}, uint8_t{0U}}) {
        const size_t bytes = DirtyTileBaseLevelBytes(fmt, 32U, 32U);
        std::vector<uint8_t> buf(bytes);
        for (size_t i = 0U; i < bytes; ++i) {
          buf[i] = static_cast<uint8_t>((i * 131U + fmt * 17U + 7U) & 0xFFU);
        }
        const uint64_t hDirect = Fast::Deko3d::HashRawTileBlockBytes(buf);
        const uint64_t hSub = HashSubTileRawBlocks(buf, 32U, 32U, fmt, 0U, 0U, 32U, 32U);
        Require(hDirect != 0ULL && hDirect == hSub,
                "HashRawTileBlockBytes and HashSubTileRawBlocks produce identical non-zero hashes for full contiguous tile blocks");
        std::vector<uint8_t> mutated = buf;
        mutated[bytes - 1U] ^= 0x01U;
        Require(Fast::Deko3d::HashRawTileBlockBytes(mutated) != hDirect,
                "HashRawTileBlockBytes detects single-bit tail byte mutation");
      }
    }

    // Wave 25C: Banded seed blit slices 4096x4096 Mip0..2 (84 MiB) into 8 mip-aligned
    // ~10.5 MiB strips while keeping SeedPending()==true until Strip 7 runs, then
    // starts progressive Band 0..63 on the following frame.
    {
      using Fast::Deko3d::ComputeProgressiveSeedStripCount;
      using Fast::Deko3d::ProgressiveSeedStrip;
      Require(ComputeProgressiveSeedStripCount(1024U, 1024U, 4U) == 8U &&
                  ComputeProgressiveSeedStripCount(512U, 1024U, 4U) == 4U &&
                  ComputeProgressiveSeedStripCount(512U, 512U, 4U) == 2U &&
                  ComputeProgressiveSeedStripCount(1024U, 1024U, 2U) == 2U &&
                  ComputeProgressiveSeedStripCount(256U, 256U, 4U) == 1U,
              "ComputeProgressiveSeedStripCount slices >=2048x2048 atlases into mip-aligned ~2 MiPx strips");

      ProgressiveAtlasRefreshState seededProg{};
      const ProgressiveSeedStrip strip0 = seededProg.BeginBandedSeed(1024U, 1024U, 4U, 64U, /*frame=*/100U);
      Require(strip0.StripIndex == 0U && strip0.StripCount == 8U && !strip0.FinalStrip &&
                  strip0.SrcRect == (DirtyAtlasRect{0U, 0U, 1024U, 128U}) &&
                  strip0.DstRect == (DirtyAtlasRect{0U, 0U, 4096U, 512U}) &&
                  seededProg.SeedPending() && seededProg.Active() &&
                  seededProg.SeededSrcRows() == 128U &&
                  !seededProg.CanAdvanceSeedOnFrame(100U) &&
                  !seededProg.CanAdvanceOnFrame(100U) &&
                  !seededProg.CanAdvanceOnFrame(101U),
              "BeginBandedSeed queues Strip 0 (4096x512) and defers Band 0 until all 8 seed strips finish");

      uint32_t expectedSrcY = 128U;
      for (uint32_t k = 1U; k < 8U; ++k) {
        const uint64_t f = 100U + k;
        ProgressiveSeedStrip nextStrip{};
        Require(seededProg.CanAdvanceSeedOnFrame(f) && seededProg.AdvanceSeedStrip(f, nextStrip),
                "AdvanceSeedStrip advances 1 strip per host frame");
        Require(nextStrip.StripIndex == k && nextStrip.StripCount == 8U &&
                    nextStrip.SrcRect == (DirtyAtlasRect{0U, expectedSrcY, 1024U, 128U}) &&
                    nextStrip.DstRect == (DirtyAtlasRect{0U, expectedSrcY * 4U, 4096U, 512U}) &&
                    (nextStrip.DstRect.Y & 3U) == 0U && (nextStrip.DstRect.H & 3U) == 0U &&
                    nextStrip.FinalStrip == (k == 7U),
                "each seed strip covers exact 128 src / 512 dst rows aligned to Mip 2 boundaries");
        expectedSrcY += 128U;
        if (k < 7U) {
          Require(seededProg.SeedPending() && seededProg.SeededSrcRows() == expectedSrcY &&
                      !seededProg.CanAdvanceOnFrame(f + 1U),
                  "SeedPending stays true and blocks Band 0 while strips remain");
        } else {
          Require(!seededProg.SeedPending() && seededProg.Active() &&
                      !seededProg.CanAdvanceOnFrame(f) && seededProg.CanAdvanceOnFrame(f + 1U),
                  "final seed strip clears SeedPending and unlocks Band 0 on the next frame");
        }
      }
      Require(expectedSrcY == 1024U, "8 seed strips cover 100% of 1024 source rows");
      ProgressiveAtlasBand bandAfterSeed{};
      Require(seededProg.AdvanceBand(108U, bandAfterSeed) && bandAfterSeed.BandIndex == 0U &&
                  bandAfterSeed.BandCount == 64U && bandAfterSeed.SrcRect.Y == 0U,
              "progressive Band 0 begins cleanly on the frame immediately after the final seed strip");
    }

    // Dirty-rect Mip0..2 hardware 2D downsample alignment, halo expansion, and clamping.
    {
      using Fast::Deko3d::ComputeScaleForceMipDownsampleRects;
      const auto full = ComputeScaleForceMipDownsampleRects({0U, 0U, 4096U, 4096U}, 4096U, 4096U);
      Require(!full.Empty() &&
                  full.Mip0 == (DirtyAtlasRect{0U, 0U, 4096U, 4096U}) &&
                  full.Mip1 == (DirtyAtlasRect{0U, 0U, 2048U, 2048U}) &&
                  full.Mip2 == (DirtyAtlasRect{0U, 0U, 1024U, 1024U}),
              "full 4096x4096 mip downsample rects map exactly to 4096 -> 2048 -> 1024");

      const auto interior = ComputeScaleForceMipDownsampleRects({128U, 256U, 64U, 64U}, 4096U, 4096U);
      Require(!interior.Empty() &&
                  interior.Mip0 == (DirtyAtlasRect{124U, 252U, 72U, 72U}) &&
                  interior.Mip1 == (DirtyAtlasRect{62U, 126U, 36U, 36U}) &&
                  interior.Mip2 == (DirtyAtlasRect{31U, 63U, 18U, 18U}),
              "interior dirty tile expands by >= 4 px (1 Mip2 texel) on all sides aligned to 4-px bounds");

      const auto topLeft = ComputeScaleForceMipDownsampleRects({0U, 0U, 32U, 32U}, 4096U, 4096U);
      Require(!topLeft.Empty() &&
                  topLeft.Mip0 == (DirtyAtlasRect{0U, 0U, 36U, 36U}) &&
                  topLeft.Mip1 == (DirtyAtlasRect{0U, 0U, 18U, 18U}) &&
                  topLeft.Mip2 == (DirtyAtlasRect{0U, 0U, 9U, 9U}),
              "top-left dirty tile clamps cleanly at 0 without underflow");

      const auto botRight = ComputeScaleForceMipDownsampleRects({4064U, 4064U, 32U, 32U}, 4096U, 4096U);
      Require(!botRight.Empty() &&
                  botRight.Mip0 == (DirtyAtlasRect{4060U, 4060U, 36U, 36U}) &&
                  botRight.Mip1 == (DirtyAtlasRect{2030U, 2030U, 18U, 18U}) &&
                  botRight.Mip2 == (DirtyAtlasRect{1015U, 1015U, 9U, 9U}),
              "bottom-right dirty tile clamps cleanly at dstW/dstH without out-of-bounds");

      const auto unaligned = ComputeScaleForceMipDownsampleRects({130U, 258U, 30U, 30U}, 4096U, 4096U);
      Require(!unaligned.Empty() && (unaligned.Mip0.X & 3U) == 0U && (unaligned.Mip0.Y & 3U) == 0U &&
                  (unaligned.Mip0.W & 3U) == 0U && (unaligned.Mip0.H & 3U) == 0U &&
                  unaligned.Mip0.X <= 126U && unaligned.Mip0.X + unaligned.Mip0.W >= 164U &&
                  unaligned.Mip1.W * 2U == unaligned.Mip0.W && unaligned.Mip2.W * 4U == unaligned.Mip0.W,
              "unaligned dirty sub-rect snaps outward to 4-px boundaries with exact 2:1 Mip1/Mip2 ratios");

      Require(ComputeScaleForceMipDownsampleRects({0U, 0U, 0U, 64U}, 4096U, 4096U).Empty() &&
                  ComputeScaleForceMipDownsampleRects({4096U, 0U, 32U, 32U}, 4096U, 4096U).Empty(),
              "empty or out-of-bounds dirty rects return empty mip downsample rects");
    }

    // Generic sub-tile HSV fallback recolor (preserves alpha and neutral highlights).
    {
      using Fast::Deko3d::ApplySubTileHsvRecolorRgba8;
      const DynamicAtlasSubTileReplacement defRule{};
      Require(defRule.FallbackPackSourceHash == 0ULL && defRule.FallbackHueShiftDeg == 0.0F &&
                  defRule.FallbackSatScale == 1.0F && defRule.FallbackValScale == 1.0F,
              "DynamicAtlasSubTileReplacement fallback recolor fields default to disabled identity");

      // Pixel 0: transparent gold (must stay untouched), Pixel 1: neutral white,
      // Pixel 2: opaque yellow/gold (245, 204, 0, 255), Pixel 3: half-alpha gold.
      const std::vector<uint8_t> base{
          245U, 204U, 0U, 0U,
          240U, 240U, 240U, 255U,
          245U, 204U, 0U, 255U,
          245U, 204U, 0U, 128U,
      };
      std::vector<uint8_t> id = base;
      ApplySubTileHsvRecolorRgba8(id, 0.0F, 1.0F, 1.0F);
      Require(id == base, "ApplySubTileHsvRecolorRgba8 identity parameters are an exact no-op");

      std::vector<uint8_t> red = base;
      ApplySubTileHsvRecolorRgba8(red, -52.0F, 0.85F, 1.00F);
      Require(red[0] == 245U && red[1] == 204U && red[2] == 0U && red[3] == 0U,
              "ApplySubTileHsvRecolorRgba8 leaves alpha=0 pixels untouched");
      Require(red[4] == 240U && red[5] == 240U && red[6] == 240U && red[7] == 255U,
              "ApplySubTileHsvRecolorRgba8 preserves neutral white highlights");
      Require(red[8] > 220U && red[9] < 60U && red[10] < 60U && red[11] == 255U,
              "ApplySubTileHsvRecolorRgba8 shifts warm yellow cleanly to red");
      Require(red[12] == red[8] && red[13] == red[9] && red[14] == red[10] && red[15] == 128U,
              "ApplySubTileHsvRecolorRgba8 preserves non-zero alpha bit-for-bit");

      std::vector<uint8_t> blue = base;
      ApplySubTileHsvRecolorRgba8(blue, +158.6F, 1.05F, 0.90F);
      Require(blue[8] < 25U && blue[9] >= 90U && blue[9] <= 145U && blue[10] > 195U && blue[11] == 255U,
              "ApplySubTileHsvRecolorRgba8 shifts warm yellow cleanly to blue");
      Require(blue[4] == blue[5] && blue[5] == blue[6] && blue[4] >= 214U && blue[4] <= 218U && blue[7] == 255U,
              "ApplySubTileHsvRecolorRgba8 scales neutral luminance cleanly by valScale");
    }
  }
}

void TestTransitionCurtainDrainState() {
  using namespace Fast::Deko3d;

  Require(kTransitionCurtainDrainPackResolvesPerFrame == 128U &&
              kTransitionCurtainDrainPackBytesPerFrame == (16ULL << 20) &&
              kTransitionCurtainDrainPackUploadBudgetNs == 3'000'000ULL,
          "black-curtain drain time-slices GPU replacement uploads to <= 3 ms / 16 MiB / 128 resolves per 60 Hz frame");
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
  // Pending loads == 0 AND GPU uploads == false -> requires 2 consecutive clean
  // 3D frames (kCleanReadyFramesRequired == 2U) before releasing so Frame 1's
  // async ETC1/ETC1A4 pack loads & GPU uploads are 100% resident!
  {
    const auto r1 = state.Observe({
        .UpperBlackout = false,
        .StageOrModeChanged = false,
        .LoadingPhase = false,
        .PackActive = true,
        .PendingPackLoads = 0U,
        .PendingGpuUploads = false,
    });
    Require(r1.HoldBlackCurtain && r1.DrainBoostActive && state.Holding() && r1.CurtainAlpha == 1.0F,
            "first clean frame after pending reaches zero holds 1 confirmation frame");
    const auto r2 = state.Observe({
        .UpperBlackout = false,
        .StageOrModeChanged = false,
        .LoadingPhase = false,
        .PackActive = true,
        .PendingPackLoads = 0U,
        .PendingGpuUploads = false,
    });
    Require(!r2.HoldBlackCurtain && !r2.DrainBoostActive && !state.Holding() && r2.CurtainAlpha < 1.0F,
            "curtain releases cleanly on the 2nd consecutive clean 3D frame");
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

  // 4b. When cold pack decodes finish right near kDefaultMaxHoldFrames (frame 35)
  //     while GPU uploads are still draining (PendingPackLoads == 0, PendingGpuUploads == true),
  //     the cap must stay at kExtendedMaxHoldFrames instead of snapping back to 36 and
  //     revealing un-uploaded textures!
  state.Reset();
  for (uint32_t f = 0U; f < 3U; ++f) {
    (void)state.Observe({.UpperBlackout = true, .PackActive = true, .PendingPackLoads = 4U});
  }
  for (uint32_t f = 0U; f < 35U; ++f) {
    const uint32_t rem = f < 10U ? 4U : (f < 20U ? 2U : (f < 34U ? 1U : 0U));
    const auto r = state.Observe(
        {.UpperBlackout = false, .PackActive = true, .PendingPackLoads = rem, .PendingGpuUploads = true});
    Require(r.HoldBlackCurtain && r.CurtainAlpha == 1.0F,
            "curtain holds cleanly across cold decode progress up to frame 35");
  }
  // Frames 36..37: PendingPackLoads == 0, PendingGpuUploads == true -> must stay held!
  for (uint32_t f = 0U; f < 2U; ++f) {
    const auto r = state.Observe(
        {.UpperBlackout = false, .PackActive = true, .PendingPackLoads = 0U, .PendingGpuUploads = true});
    Require(r.HoldBlackCurtain && r.CurtainAlpha == 1.0F,
            "curtain must not snap cap back to 36 while PendingGpuUploads is still true");
  }
  // Two clean frames -> lifts cleanly.
  {
    const auto rClean1 = state.Observe(
        {.UpperBlackout = false, .PackActive = true, .PendingPackLoads = 0U, .PendingGpuUploads = false});
    Require(rClean1.HoldBlackCurtain, "1st clean confirmation frame stays held");
    const auto rClean2 = state.Observe(
        {.UpperBlackout = false, .PackActive = true, .PendingPackLoads = 0U, .PendingGpuUploads = false});
    Require(!rClean2.HoldBlackCurtain && rClean2.CurtainAlpha < 1.0F,
            "curtain lifts cleanly on 2nd clean frame after GPU uploads drain");
  }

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
    const auto r1 = state.Observe({
        .UpperBlackout = false,
        .StageOrModeChanged = false,
        .LoadingPhase = false,
        .PackActive = true,
        .PendingPackLoads = 0U,
        .PendingGpuUploads = false,
    });
    Require(r1.HoldBlackCurtain && r1.DrainBoostActive && state.Holding() && r1.CurtainAlpha == 1.0F,
            "heavy scene curtain holds 1st clean confirmation frame before revealing room");
    const auto r2 = state.Observe({
        .UpperBlackout = false,
        .StageOrModeChanged = false,
        .LoadingPhase = false,
        .PackActive = true,
        .PendingPackLoads = 0U,
        .PendingGpuUploads = false,
    });
    Require(!r2.HoldBlackCurtain && !r2.DrainBoostActive && !state.Holding() &&
                r2.CurtainAlpha > 0.0F && r2.CurtainAlpha < 1.0F,
            "heavy scene curtain begins smooth lift on 2nd consecutive clean frame");
    heavyLiftPrev = r2.CurtainAlpha;
  }
  for (uint32_t f = 0U; f < TransitionCurtainDrainState::kLiftFadeFrames; ++f) {
    const auto r = state.Observe({.UpperBlackout = false, .PackActive = true});
    Require(!r.HoldBlackCurtain && !r.DrainBoostActive && r.CurtainAlpha <= heavyLiftPrev,
            "heavy scene curtain lift ramps monotonically from 1.0 to 0.0");
    heavyLiftPrev = r.CurtainAlpha;
  }
  Require(heavyLiftPrev == 0.0F, "heavy scene curtain lift finishes cleanly at 0.0");

  // Wave 24C: 0-draw / clear-only black loading screen gap between rooms
  // preserves mSawBlackout with CurtainAlpha == 1.0F & DrainBoostActive == true
  // until Frame 1 of the new room draws 3D geometry, then drains & requires
  // 2 consecutive clean 3D frames (resetting streak if late pending pops up).
  {
    TransitionCurtainDrainState gapState{};
    for (uint32_t f = 0U; f < 3U; ++f) {
      const auto r = gapState.Observe({
          .UpperBlackout = true,
          .StageOrModeChanged = (f == 1U),
          .LoadingPhase = false,
          .PackActive = true,
          .PendingPackLoads = 0U,
          .PendingGpuUploads = false,
          .Upper3dSceneSeen = true,
      });
      Require(!r.HoldBlackCurtain && r.CurtainAlpha == 0.0F,
              "opaque blackout arms transition before 0-draw loading gap");
    }
    // 6 consecutive 0-draw loading frames (UpperBlackout=false, Upper3dSceneSeen=false):
    for (uint32_t f = 0U; f < 6U; ++f) {
      const auto r = gapState.Observe({
          .UpperBlackout = false,
          .StageOrModeChanged = false,
          .LoadingPhase = false,
          .PackActive = true,
          .PendingPackLoads = 0U,
          .PendingGpuUploads = false,
          .Upper3dSceneSeen = false,
      });
      Require(r.HoldBlackCurtain && r.DrainBoostActive && r.CurtainAlpha == 1.0F &&
                  gapState.PendingBlackoutExit(),
              "0-draw loading gap must preserve mSawBlackout and hold CurtainAlpha == 1.0F / DrainBoostActive");
    }
    // Frame 1 of new dungeon draws 3D geometry and queues 4 ETC1/ETC1A4 pack loads:
    for (uint32_t f = 0U; f < 4U; ++f) {
      const auto r = gapState.Observe({
          .UpperBlackout = false,
          .StageOrModeChanged = false,
          .LoadingPhase = false,
          .PackActive = true,
          .PendingPackLoads = 4U - f,
          .PendingGpuUploads = true,
          .Upper3dSceneSeen = true,
      });
      Require(r.HoldBlackCurtain && r.DrainBoostActive && r.CurtainAlpha == 1.0F && gapState.Holding(),
              "Frame 1 after 0-draw gap must seamlessly arm active drain hold while pack loads drain");
    }
    // Clean frame 1 -> holds; late pending upload interrupts -> resets clean streak!
    {
      const auto c1 = gapState.Observe({
          .UpperBlackout = false, .PackActive = true,
          .PendingPackLoads = 0U, .PendingGpuUploads = false, .Upper3dSceneSeen = true,
      });
      Require(c1.HoldBlackCurtain && gapState.Holding() && c1.CurtainAlpha == 1.0F,
              "clean frame 1 must hold waiting for 2nd clean confirmation frame");
      const auto latePending = gapState.Observe({
          .UpperBlackout = false, .PackActive = true,
          .PendingPackLoads = 0U, .PendingGpuUploads = true, .Upper3dSceneSeen = true,
      });
      Require(latePending.HoldBlackCurtain && gapState.Holding() && latePending.CurtainAlpha == 1.0F,
              "late GPU upload interrupts clean streak and keeps curtain black");
      const auto c1Again = gapState.Observe({
          .UpperBlackout = false, .PackActive = true,
          .PendingPackLoads = 0U, .PendingGpuUploads = false, .Upper3dSceneSeen = true,
      });
      Require(c1Again.HoldBlackCurtain && gapState.Holding() && c1Again.CurtainAlpha == 1.0F,
              "restarted clean streak requires full 2 consecutive clean frames");
      const auto c2 = gapState.Observe({
          .UpperBlackout = false, .PackActive = true,
          .PendingPackLoads = 0U, .PendingGpuUploads = false, .Upper3dSceneSeen = true,
      });
      Require(!c2.HoldBlackCurtain && !gapState.Holding() && c2.CurtainAlpha > 0.0F && c2.CurtainAlpha < 1.0F,
              "2nd consecutive clean 3D frame lifts curtain smoothly");
    }

    // 0-draw gap safety cap: transitioning from 3D blackout into a pure-2D menu
    // (Upper3dSceneSeen == false forever) caps cleanly at kExtendedMaxHoldFrames!
    gapState.Reset();
    for (uint32_t f = 0U; f < 3U; ++f) {
      (void)gapState.Observe({.UpperBlackout = true, .PackActive = true, .Upper3dSceneSeen = true});
    }
    uint32_t gapHeld = 0U;
    for (uint32_t f = 0U; f < 64U; ++f) {
      const auto r = gapState.Observe({
          .UpperBlackout = false, .PackActive = true,
          .PendingPackLoads = 0U, .PendingGpuUploads = false, .Upper3dSceneSeen = false,
      });
      if (r.HoldBlackCurtain) {
        ++gapHeld;
      } else {
        Require(r.CurtainAlpha > 0.0F && r.CurtainAlpha < 1.0F && !gapState.PendingBlackoutExit(),
                "0-draw gap safety cap must disarm cleanly into smooth lift fade");
        break;
      }
    }
    Require(gapHeld == TransitionCurtainDrainState::kExtendedMaxHoldFrames - 1U,
            "0-draw gap safety cap must bound pure-2D menu hold to kExtendedMaxHoldFrames");
  }

  // Wave 19: translucent fade-in/out (UpperFading=true) keeps DrainBoostActive while
  // pending HD pack work exists without holding the opaque black curtain.
  {
    TransitionCurtainDrainState fadeState{};
    const auto duringFade = fadeState.Observe({
        .UpperBlackout = false,
        .StageOrModeChanged = false,
        .LoadingPhase = false,
        .PackActive = true,
        .PendingPackLoads = 3U,
        .PendingGpuUploads = false,
        .UpperFading = true,
    });
    Require(!duringFade.HoldBlackCurtain && duringFade.DrainBoostActive && duringFade.CurtainAlpha == 0.0F,
            "UpperFading keeps DrainBoostActive while pending loads exist without black curtain");
    const auto afterFade = fadeState.Observe({
        .UpperBlackout = false,
        .StageOrModeChanged = false,
        .LoadingPhase = false,
        .PackActive = true,
        .PendingPackLoads = 3U,
        .PendingGpuUploads = false,
        .UpperFading = false,
    });
    Require(!afterFade.HoldBlackCurtain && !afterFade.DrainBoostActive,
            "DrainBoostActive clears once UpperFading finishes");
  }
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
  {
    uint32_t postCodeSz = 0U;
    std::memcpy(&postCodeSz, kScanoutPostFragmentDksh + 12U, sizeof(postCodeSz));
    Require(postCodeSz <= 12288U,
            "kScanoutPostFragmentDksh code section must fit strictly inside Maxwell 12 KB L1 I-cache");
  }
  auditDksh(kScanoutAoFragmentDksh, sizeof(kScanoutAoFragmentDksh), 1U,
            "kScanoutAoFragmentDksh: 0 scratch, 1 EXIT, 0 RET, 0 TLD4S");
  auditDksh(kScanoutBloomDownFragmentDksh, sizeof(kScanoutBloomDownFragmentDksh), 1U,
            "kScanoutBloomDownFragmentDksh: 0 scratch, 1 EXIT, 0 RET, 0 TLD4S");
  auditDksh(kScanoutBloomDownMsaaFragmentDksh, sizeof(kScanoutBloomDownMsaaFragmentDksh), 1U,
            "kScanoutBloomDownMsaaFragmentDksh: 0 scratch, 1 EXIT, 0 RET, 0 TLD4S");
  auditDksh(kScanoutBloomBlurFragmentDksh, sizeof(kScanoutBloomBlurFragmentDksh), 1U,
            "kScanoutBloomBlurFragmentDksh: 0 scratch, 1 EXIT, 0 RET, 0 TLD4S");
  auditDksh(kScanoutXbrzFreescaleFragmentDksh, sizeof(kScanoutXbrzFreescaleFragmentDksh), 1U,
            "kScanoutXbrzFreescaleFragmentDksh: 0 scratch, 1 EXIT, 0 RET, 0 TLD4S");
  {
    uint32_t sfCodeSz = 0U;
    uint32_t sfProgOff = 0U;
    uint32_t sfGprs = 0U;
    std::memcpy(&sfCodeSz, kScanoutXbrzFreescaleFragmentDksh + 12U, sizeof(sfCodeSz));
    std::memcpy(&sfProgOff, kScanoutXbrzFreescaleFragmentDksh + 16U, sizeof(sfProgOff));
    std::memcpy(&sfGprs, kScanoutXbrzFreescaleFragmentDksh + sfProgOff + 8U, sizeof(sfGprs));
    Require(sfCodeSz <= 12288U,
            "kScanoutXbrzFreescaleFragmentDksh code section must fit strictly inside Maxwell 12 KB L1 I-cache");
    Require(sfGprs > 0U && sfGprs <= 32U,
            "kScanoutXbrzFreescaleFragmentDksh must stay <= 32 GPRs for 100% Maxwell SM occupancy");
  }
  auditDksh(kScanoutArtUpscaleFragmentDksh, sizeof(kScanoutArtUpscaleFragmentDksh), 1U,
            "kScanoutArtUpscaleFragmentDksh: 0 scratch, 1 EXIT, 0 RET, 0 TLD4S");
  {
    uint32_t artCodeSz = 0U;
    uint32_t artProgOff = 0U;
    uint32_t artGprs = 0U;
    std::memcpy(&artCodeSz, kScanoutArtUpscaleFragmentDksh + 12U, sizeof(artCodeSz));
    std::memcpy(&artProgOff, kScanoutArtUpscaleFragmentDksh + 16U, sizeof(artProgOff));
    std::memcpy(&artGprs, kScanoutArtUpscaleFragmentDksh + artProgOff + 8U, sizeof(artGprs));
    Require(artCodeSz <= 12288U,
            "kScanoutArtUpscaleFragmentDksh code section must fit strictly inside Maxwell 12 KB L1 I-cache");
    Require(artGprs > 0U && artGprs <= 36U,
            "kScanoutArtUpscaleFragmentDksh must stay <= 36 GPRs for high Maxwell SM occupancy");
  }
  auditDksh(kScanoutDepthResolveFragmentDksh, sizeof(kScanoutDepthResolveFragmentDksh), 1U,
            "kScanoutDepthResolveFragmentDksh: 0 scratch, 1 EXIT, 0 RET, 0 TLD4S");
  auditDksh(kScanoutColorResolveFragmentDksh, sizeof(kScanoutColorResolveFragmentDksh), 1U,
            "kScanoutColorResolveFragmentDksh: 0 scratch, 1 EXIT, 0 RET, 0 TLD4S");
  auditDksh(kScanoutAoMsaaFragmentDksh, sizeof(kScanoutAoMsaaFragmentDksh), 1U,
            "kScanoutAoMsaaFragmentDksh: 0 scratch, 1 EXIT, 0 RET, 0 TLD4S");
  auditDksh(kScanoutPostMsaaFragmentDksh, sizeof(kScanoutPostMsaaFragmentDksh), 1U,
            "kScanoutPostMsaaFragmentDksh: 0 scratch, 1 EXIT, 0 RET, 0 TLD4S");
  {
    uint32_t postMsaaCodeSz = 0U;
    std::memcpy(&postMsaaCodeSz, kScanoutPostMsaaFragmentDksh + 12U, sizeof(postMsaaCodeSz));
    Require(postMsaaCodeSz <= 12288U,
            "kScanoutPostMsaaFragmentDksh code section must fit strictly inside Maxwell 12 KB L1 I-cache");
  }
  auditDksh(kScanoutPostMsaaLeanFragmentDksh, sizeof(kScanoutPostMsaaLeanFragmentDksh), 1U,
            "kScanoutPostMsaaLeanFragmentDksh: 0 scratch, 1 EXIT, 0 RET, 0 TLD4S");
  {
    uint32_t leanCodeSz = 0U;
    uint32_t leanProgOff = 0U;
    uint32_t leanGprs = 0U;
    std::memcpy(&leanCodeSz, kScanoutPostMsaaLeanFragmentDksh + 12U, sizeof(leanCodeSz));
    std::memcpy(&leanProgOff, kScanoutPostMsaaLeanFragmentDksh + 16U, sizeof(leanProgOff));
    std::memcpy(&leanGprs, kScanoutPostMsaaLeanFragmentDksh + leanProgOff + 8U, sizeof(leanGprs));
    Require(leanCodeSz < 6144U,
            "kScanoutPostMsaaLeanFragmentDksh code section must be strictly under 6 KB");
    Require(leanGprs > 0U && leanGprs <= 28U,
            "kScanoutPostMsaaLeanFragmentDksh must stay <= 28 GPRs for 100% Maxwell SM occupancy");
  }
  auditDksh(kScanoutSmaaEdgeFragmentDksh, sizeof(kScanoutSmaaEdgeFragmentDksh), 1U,
            "kScanoutSmaaEdgeFragmentDksh: 0 scratch, 1 EXIT, 0 RET, 0 TLD4S");
  auditDksh(kScanoutSmaaWeightFragmentDksh, sizeof(kScanoutSmaaWeightFragmentDksh), 1U,
            "kScanoutSmaaWeightFragmentDksh: 0 scratch, 1 EXIT, 0 RET, 0 TLD4S");
  auditDksh(kScanoutSmaaBlendFragmentDksh, sizeof(kScanoutSmaaBlendFragmentDksh), 1U,
            "kScanoutSmaaBlendFragmentDksh: 0 scratch, 1 EXIT, 0 RET, 0 TLD4S");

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
              ParseDeko3dMsaaConfig(10U, false, "") == kDeko3dMsaaModeDocked2x &&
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
              ParseDeko3dMsaaConfig(0U, true, "10") == kDeko3dMsaaModeDocked2x &&
              ParseDeko3dMsaaConfig(0U, true, "docked2x") == kDeko3dMsaaModeDocked2x &&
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
              ResolveDeko3dMsaaSamples(kDeko3dMsaaModeDocked2x, true, false) == 2U &&
              ResolveDeko3dMsaaSamples(kDeko3dMsaaModeDocked2x, false, false) == 0U &&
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

    // Skybox / depth-only-clear frame re-arm: Frame 1 renders 3D -> HUD split exits MSAA ->
    // 1x HUD draws -> primary top-screen display transfer -> Frame 2 clears ONLY depth (no
    // colour fill). MSAA must cleanly re-arm on Frame 2's depth clear (and Frame 3's
    // post-transfer 3D draw if depth clear is also skipped), while mid-frame post-HUD 3D
    // overlays (before display transfer) and un-cleared 1x raw-copy backdrops stay 1x.
    PicaTargetMsaaNoteClearOrDraw(st, true);
    Require(PicaTargetMsaaConsumeResolve(st, /*exitMsaaAfterResolve=*/true) && !st.Active,
            "Frame 1 HUD split resolves and exits MSAA");
    // Mid-frame 1x HUD draw followed by mid-frame depth clear (before display transfer) must
    // NOT re-arm MSAA and clobber the 1x HUD underneath.
    PicaTargetMsaaNoteClearOrDraw(st, true);
    Require(st.Saw1xColorDrawSinceExit && !PicaTargetMsaaTryRearmOnDepthClear(st),
            "mid-frame post-HUD depth clear before display transfer must keep 1x mode");
    // Primary top-screen display transfer closes Frame 1 -> Frame 2 depth-only clear re-arms MSAA!
    PicaTargetMsaaNotePrimaryTransfer(st);
    Require(PicaTargetMsaaTryRearmOnDepthClear(st) && st.Active && !st.ColorDirty &&
                !st.PresentedSinceRearm && !st.Saw1xColorDrawSinceExit,
            "Frame 2 depth-only clear after primary transfer must re-arm MSAA cleanly");
    PicaTargetMsaaNoteClearOrDraw(st, true);
    Require(PicaTargetMsaaConsumeResolve(st, /*exitMsaaAfterResolve=*/true) && !st.Active,
            "Frame 2 MSAA resolves cleanly after depth-clear re-arm");
    // Secondary lower-screen target must never re-arm on depth clear.
    PicaTargetMsaaNotePrimaryTransfer(st);
    Require(!PicaTargetMsaaTryRearmOnDepthClear(st, /*secondaryLowerScreen=*/true) && !st.Active,
            "secondary lower-screen target must not re-arm MSAA on depth clear");
    // Post-transfer 3D draw re-arms MSAA even if a skybox frame skips both colour and depth clears.
    Require(PicaTargetMsaaTryRearmOnPostTransfer3dDraw(st) && st.Active && !st.PresentedSinceRearm,
            "post-transfer 3D draw must re-arm MSAA on skybox frames without clears");
    // Raw copy into 1x Color sets RawCopy1xPending and blocks blind depth-clear re-arm until colour clear.
    PicaTargetMsaaNoteRawCopy1x(st);
    PicaTargetMsaaNotePrimaryTransfer(st);
    Require(!st.Active && st.RawCopy1xPending &&
                !PicaTargetMsaaTryRearmOnDepthClear(st) &&
                !PicaTargetMsaaTryRearmOnPostTransfer3dDraw(st),
            "raw-copy 1x backdrop must stay 1x until explicit colour clear/frame re-arm");
    // Immediate depth-clear after HUD-less MSAA exit (no 1x HUD draws landed) also re-arms cleanly.
    PicaTargetMsaaRearm(st);
    PicaTargetMsaaNoteClearOrDraw(st, true);
    Require(PicaTargetMsaaConsumeResolve(st, /*exitMsaaAfterResolve=*/true) && !st.Active &&
                !st.Saw1xColorDrawSinceExit &&
                PicaTargetMsaaTryRearmOnDepthClear(st) && st.Active,
            "depth clear after HUD-less MSAA exit without intervening 1x colour draws re-arms MSAA");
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
    Require(defEdge.EdgeAa == 0.0F && !defEdge.MsaaEdgeAaOverride,
            "edgeaa defaults to 0.0F and msaa_edgeaa defaults to false");
    const PicaPostTuning parsedEdge = ParsePicaPostTuning("edgeaa=0.85 cas=0.0");
    Require(std::fabs(parsedEdge.EdgeAa - 0.85F) < 1e-6F && !parsedEdge.MsaaEdgeAaOverride,
            "edgeaa parses valid [0, 1] strength without forcing MSAA edgeaa");
    const PicaPostTuning explicitMsaaEdge = ParsePicaPostTuning("edgeaa=0.85 cas=0.0 msaa_edgeaa=1");
    Require(std::fabs(explicitMsaaEdge.EdgeAa - 0.85F) < 1e-6F &&
                explicitMsaaEdge.MsaaEdgeAaOverride,
            "msaa_edgeaa=1 explicitly opts hardware MSAA into post edgeaa");
    const PicaPostTuning explicitMsaaEdgeOff = ParsePicaPostTuning("edgeaa=0.85 msaa_edgeaa=0");
    Require(!explicitMsaaEdgeOff.MsaaEdgeAaOverride &&
                !ShouldEnablePicaMsaaEdgeAa(2U, explicitMsaaEdgeOff),
            "msaa_edgeaa=0 explicitly disables MSAA edgeaa");
    const PicaPostTuning badEdge = ParsePicaPostTuning("edgeaa=-0.1 edgeaa=1.5");
    Require(badEdge.EdgeAa == 0.0F, "edgeaa ignores out-of-range values");
    const std::string fmtEdge = FormatPicaPostTuning(parsedEdge);
    Require(fmtEdge.find("edgeaa=") != std::string::npos &&
                fmtEdge.find("msaa_edgeaa=") == std::string::npos &&
                std::fabs(ParsePicaPostTuning(fmtEdge).EdgeAa - 0.85F) < 1e-4F,
            "FormatPicaPostTuning round-trips edgeaa cleanly and omits auto msaa_edgeaa");
    const std::string fmtMsaaEdge = FormatPicaPostTuning(explicitMsaaEdge);
    Require(fmtMsaaEdge.find("msaa_edgeaa=1") != std::string::npos &&
                ParsePicaPostTuning(fmtMsaaEdge).MsaaEdgeAaOverride,
            "FormatPicaPostTuning round-trips explicit msaa_edgeaa=1");
    Require(FormatPicaPostTuning(defEdge).find("edgeaa=") == std::string::npos,
            "FormatPicaPostTuning omits default zero edgeaa");

    const PicaScanoutUvParams uv =
        PlanPicaScanoutUv(false, 1080U, 1920U, 1080U, 1920U, 0U, 0U, 0U, 0U, 0U, 0U);
    // Default MSAA behavior: legacy edgeaa=0.85 stays OFF on hardware MSAA to
    // avoid moving edge bars on 0.5px interp frames and unlock 9-GPR fast resolve+grade.
    PicaScanoutPostParams msaaDefaultOff = BuildPicaScanoutPostParams(uv, false, false, false, parsedEdge);
    EnablePicaScanoutPostEdgeAa(msaaDefaultOff, parsedEdge, 2U);
    Require(msaaDefaultOff.Fxaa == 0.0F && msaaDefaultOff.EdgeAa == 0.0F &&
                !ShouldEnablePicaMsaaEdgeAa(2U, parsedEdge) &&
                !ShouldEnablePicaMsaaEdgeAa(4U, parsedEdge) &&
                CanUseFastMsaa2xResolveGradePass(
                    true, true, false, false, false, false,
                    ShouldEnablePicaMsaaEdgeAa(2U, parsedEdge), false, true) &&
                !CanUseFastMsaa2xResolveGradePass(
                    true, true, false, false, false, false,
                    ShouldEnablePicaMsaaEdgeAa(2U, explicitMsaaEdge), false, true),
            "EnablePicaScanoutPostEdgeAa stays off by default on MSAA and unlocks 9-GPR fast resolve+grade");

    // Explicit opt-in (msaa_edgeaa=1) activates EdgeAA on 2x/4x/8x MSAA targets.
    PicaScanoutPostParams msaaPost = BuildPicaScanoutPostParams(uv, false, false, false, explicitMsaaEdge);
    EnablePicaScanoutPostEdgeAa(msaaPost, explicitMsaaEdge, 4U);
    Require(msaaPost.Fxaa == 0.0F && std::fabs(msaaPost.EdgeAa - 0.85F) < 1e-6F &&
                std::fabs(msaaPost.FxaaSubpix) < 1e-6F,
            "EnablePicaScanoutPostEdgeAa activates edgeaa with subpix=0 on 4x MSAA when opted in");

    PicaScanoutPostParams msaa2xPost = BuildPicaScanoutPostParams(uv, false, false, false, explicitMsaaEdge);
    EnablePicaScanoutPostEdgeAa(msaa2xPost, explicitMsaaEdge, 2U);
    Require(msaa2xPost.Fxaa == 0.0F && std::fabs(msaa2xPost.EdgeAa - 0.85F) < 1e-6F &&
                std::fabs(msaa2xPost.FxaaSubpix - 0.15F) < 1e-6F,
            "EnablePicaScanoutPostEdgeAa activates mild subpix=0.15 on 2x MSAA when opted in");

    PicaScanoutPostParams msaa8xPost = BuildPicaScanoutPostParams(uv, false, false, false, explicitMsaaEdge);
    EnablePicaScanoutPostEdgeAa(msaa8xPost, explicitMsaaEdge, 8U);
    Require(msaa8xPost.Fxaa == 0.0F && std::fabs(msaa8xPost.EdgeAa - 0.85F) < 1e-6F &&
                std::fabs(msaa8xPost.FxaaSubpix) < 1e-6F,
            "EnablePicaScanoutPostEdgeAa keeps subpix=0 on 8x MSAA when opted in");

    PicaScanoutPostParams oneXPost = BuildPicaScanoutPostParams(uv, false, false, false, explicitMsaaEdge);
    EnablePicaScanoutPostEdgeAa(oneXPost, explicitMsaaEdge, 1U);
    Require(oneXPost.Fxaa == 0.0F && oneXPost.EdgeAa == 0.0F,
            "EnablePicaScanoutPostEdgeAa stays zero on 1x targets");

    PicaScanoutPostParams fxaaPost = BuildPicaScanoutPostParams(uv, true, false, false, explicitMsaaEdge);
    EnablePicaScanoutPostEdgeAa(fxaaPost, explicitMsaaEdge, 4U);
    Require(fxaaPost.Fxaa == 1.0F && fxaaPost.EdgeAa == 0.0F,
            "EnablePicaScanoutPostEdgeAa stays zero when full FXAA is already enabled");

    // FXAA subpix / fxaasubpix tunable: defaults to 0.40F, parses [0, 1], rejects out-of-range,
    // round-trips through FormatPicaPostTuning (omitted when default), and writes FxaaSubpix UBO lane.
    Require(std::fabs(defEdge.FxaaSubpix - kPicaFxaaSubpix) < 1e-6F &&
                std::fabs(kPicaFxaaSubpix - 0.40F) < 1e-6F,
            "FXAA subpix defaults to clean 0.40F");
    const PicaPostTuning subpixShort = ParsePicaPostTuning("subpix=0.25");
    const PicaPostTuning subpixLong = ParsePicaPostTuning("fxaasubpix=0.0");
    const PicaPostTuning subpixLegacy = ParsePicaPostTuning("subpix=1.0");
    const PicaPostTuning subpixBad = ParsePicaPostTuning("subpix=-0.1 fxaasubpix=1.5");
    Require(std::fabs(subpixShort.FxaaSubpix - 0.25F) < 1e-6F &&
                std::fabs(subpixLong.FxaaSubpix - 0.0F) < 1e-6F &&
                std::fabs(subpixLegacy.FxaaSubpix - 1.0F) < 1e-6F &&
                std::fabs(subpixBad.FxaaSubpix - kPicaFxaaSubpix) < 1e-6F,
            "subpix/fxaasubpix parses [0, 1] and rejects out-of-range values");
    const std::string fmtSubpix = FormatPicaPostTuning(subpixShort);
    Require(fmtSubpix.find("subpix=") != std::string::npos &&
                std::fabs(ParsePicaPostTuning(fmtSubpix).FxaaSubpix - 0.25F) < 1e-4F &&
                FormatPicaPostTuning(defEdge).find("subpix=") == std::string::npos,
            "FormatPicaPostTuning round-trips non-default subpix and omits default 0.40");
    const PicaScanoutPostParams subpixPost = BuildPicaScanoutPostParams(uv, true, false, false, subpixShort);
    Require(std::fabs(subpixPost.FxaaSubpix - 0.25F) < 1e-6F &&
                std::fabs(BuildPicaScanoutPostParams(uv, true, true, true).FxaaSubpix - 0.40F) < 1e-6F,
            "BuildPicaScanoutPostParams populates FxaaSubpix UBO lane cleanly");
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

  // Replacement upload-cap bypass strictly gated on is2dUi, live-frame time
  // ceiling, and never unbounded during curtainDrain (curtain holds black until
  // all paced 3 ms/frame uploads finish).
  Require(!ShouldBypassReplacementUploadCap(false, true, false, false, 64ULL << 10),
          "preferSyncPack never bypasses upload cap for 3D world textures");
  Require(ShouldBypassReplacementUploadCap(false, true, false, true, 8ULL << 20) &&
              ShouldBypassReplacementUploadCap(false, true, false, true, 8ULL << 20,
                                               kPreferSyncUiPackUploadBudgetNs - 1U) &&
              !ShouldBypassReplacementUploadCap(false, true, false, true, 8ULL << 20,
                                                kPreferSyncUiPackUploadBudgetNs),
          "preferSyncPack bypasses 2D UI byte cap while frame upload time remains under 4 ms");
  Require(!ShouldBypassReplacementUploadCap(false, false, true, true, 8ULL << 20) &&
              !ShouldBypassReplacementUploadCap(false, false, true, true, 256ULL << 10),
          "curtainDrain paces 2D UI textures under the 3 ms curtain budget instead of unbounded spikes");
  Require(ShouldBypassReplacementUploadCap(false, false, false, true, kSmallLive2dUiBypassMaxBytes, 0U),
          "live non-curtain 2D UI textures <= 1 MiB bypass upload cap while frame budget remains");
  Require(ShouldBypassReplacementUploadCap(false, false, false, true, kSmallLive2dUiBypassMaxBytes,
                                           kSmallLive2dUiBypassBudgetNs - 1U),
          "small live 2D UI bypass remains active right below the 3 ms safety ceiling");
  Require(!ShouldBypassReplacementUploadCap(false, false, false, true, kSmallLive2dUiBypassMaxBytes,
                                            kSmallLive2dUiBypassBudgetNs),
          "small live 2D UI burst stops bypassing once cumulative upload time hits 3 ms");
  Require(!ShouldBypassReplacementUploadCap(false, false, false, true, kSmallLive2dUiBypassMaxBytes + 1ULL),
          "live non-curtain 4-8 MiB 2D atlases pace cleanly under upload budget");
  Require(ShouldBypassReplacementUploadCap(true, false, false, false, 8ULL << 20),
          "livePreviewBoosted bypasses upload cap when explicitly armed");

  // Intra-frame large staging bump sub-allocation packs multiple same-frame
  // HD texture uploads into one warm CpuCached DkMemBlock at 256 B alignment.
  {
    const std::array<PicaLargeStagingSlotMeta, 3> bumpSlots{{
        {8U << 20, 42U, 2U << 20},
        {4U << 20, 42U, (3U << 20) + 17U},
        {8U << 20, 41U, 0U},
    }};
    uint32_t offset = 0U;
    Require(SelectIntraFrameLargeStagingSlot(bumpSlots, 512U << 10, 256U, 42U, offset) == 1U &&
                offset == ((3U << 20) + 256U),
            "intra-frame bump picks tightest-fitting same-frame slot with 256 B alignment");
    Require(SelectIntraFrameLargeStagingSlot(bumpSlots, 2U << 20, 256U, 42U, offset) == 0U &&
                offset == (2U << 20),
            "intra-frame bump skips slot without enough tail space and picks larger same-frame slot");
    Require(SelectIntraFrameLargeStagingSlot(bumpSlots, 7U << 20, 256U, 42U, offset) == 3U && offset == 0U,
            "intra-frame bump misses when no same-frame slot fits (never touches prior-frame slot)");
    Require(SelectIntraFrameLargeStagingSlot(bumpSlots, 1U << 20, 256U, 43U, offset) == 3U,
            "intra-frame bump never sub-allocates into a different frame's staging block");
  }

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

void TestMsaaPerfOptimizationsAndSafetyGuards() {
  using namespace Fast::Deko3d;

  // 1. Deko3dCheckpointRing wrap-around preserves the newest 16 checkpoints in FIFO order.
  {
    Deko3dCheckpointRing<16U> ring;
    Require(ring.Size() == 0U && ring.TotalCount() == 0U, "fresh checkpoint ring starts empty");
    for (uint64_t i = 0U; i < 20U; ++i) {
      ring.Push("cp", i, i * 10U, 100U + i, 200U + i);
    }
    Require(ring.Size() == 16U && ring.TotalCount() == 20U, "checkpoint ring saturates at capacity 16");
    for (size_t i = 0U; i < ring.Size(); ++i) {
      const auto e = ring.At(i);
      Require(e.A == 4U + i && e.B == (4U + i) * 10U &&
                  e.Frame == 104U + i && e.Submit == 204U + i,
              "checkpoint ring yields oldest-to-newest entries after wrap-around");
    }
    ring.Reset();
    Require(ring.Size() == 0U && ring.TotalCount() == 0U, "checkpoint ring Reset() clears state");
  }

  // 2. Depth / DepthMsaa HwCompression (CBC) policy: enabled strictly on top-screen
  //    targets when FB compression is active AND depth sampling (AO / depth-CAS) is off.
  {
    Require(ResolveDeko3dDepthHwCompression(Deko3dFbCompressionMode::DockedOnly, true, false, false, true) &&
                !ResolveDeko3dDepthHwCompression(Deko3dFbCompressionMode::DockedOnly, true, false, true, true) &&
                ResolveDeko3dDepthHwCompression(Deko3dFbCompressionMode::DockedOnly, false, false, false, true) &&
                !ResolveDeko3dDepthHwCompression(Deko3dFbCompressionMode::DockedOnly, false, false, true, true) &&
                !ResolveDeko3dDepthHwCompression(Deko3dFbCompressionMode::DockedOnly, true, false, false, false) &&
                !ResolveDeko3dDepthHwCompression(Deko3dFbCompressionMode::Off, true, false, false, true) &&
                !ResolveDeko3dDepthHwCompression(Deko3dFbCompressionMode::Off, false, false, false, true) &&
                ResolveDeko3dDepthHwCompression(Deko3dFbCompressionMode::ForceAll, false, false, false, true) &&
                !ResolveDeko3dDepthHwCompression(Deko3dFbCompressionMode::ForceAll, false, false, true, true),
            "Depth/DepthMsaa HwCompression enables on docked + handheld top-screen targets only when !depthSamplingEnabled and not Off");
  }

  // 3. MSAA sub-rect resolve planner (DRS sub-rect, SsaaHalfX, 256x416 overscan trim, fullExtent).
  {
    // DRS sub-rect (720x1200 inside 1080x1920 Alloc): resolves strictly active Extent.
    const PicaRect drsRect = PlanPicaMsaaResolveRect(720U, 1200U, 1080U, 1920U);
    Require(drsRect == PicaRect{0, 0, 720, 1200},
            "MSAA resolve clamps strictly to active DRS Extent instead of full Alloc");

    // 512x400 SsaaHalfX (contentWidth 1080 inside 1152x1920 Alloc): skips 72px stride padding.
    const PicaRect halfXRect = PlanPicaMsaaResolveRect(1080U, 1920U, 1152U, 1920U);
    Require(halfXRect == PicaRect{0, 0, 1080, 1920},
            "MSAA resolve honors SsaaHalfX active content width");

    // 256x416 padded top target (1152x1997 docked) with SourceY=77 (top 240x400 transfer):
    // PlanPicaTransferReadRect computes exact read rect, PlanPicaMsaaResolveRect adds 4px guard
    // and unions with drawn bounds without clipping.
    PicaTransferPlan paddedPlan{};
    paddedPlan.Valid = true;
    paddedPlan.OutputWidth = 240U;
    paddedPlan.OutputHeight = 400U;
    paddedPlan.SourceY = 77U;
    paddedPlan.SourceWidth = 1080U;
    paddedPlan.SourceHeight = 1920U;
    const PicaRect readRect = PlanPicaTransferReadRect(paddedPlan, 1152U, 1997U);
    Require(readRect == PicaRect{0, 77, 1080, 1920},
            "PlanPicaTransferReadRect tracks exact 256x416 SourceY=77 transfer rect");
    const PicaRect trimmed = PlanPicaMsaaResolveRect(1152U, 1997U, 1152U, 1997U, false, &readRect, nullptr);
    Require(trimmed == PicaRect{0, 73, 1084, 1924},
            "256x416 MSAA resolve trims dead overscan strip with 4px guard clamped to extent");

    // SourceY=0 layout with slightly wider drawn bounds: drawn bounds are preserved via union.
    const PicaRect readY0{0, 0, 1080, 1920};
    const PicaRect drawn{0, 0, 1096, 1936};
    const PicaRect unioned = PlanPicaMsaaResolveRect(1152U, 1997U, 1152U, 1997U, false, &readY0, &drawn);
    Require(unioned == PicaRect{0, 0, 1096, 1936},
            "256x416 MSAA resolve unions tracked drawn bounds so active geometry is never clipped");

    // fullExtent override (raw copy / direct RTT snapshot) always resolves full content extent.
    const PicaRect full = PlanPicaMsaaResolveRect(1152U, 1997U, 1152U, 1997U, true, &readRect, &drawn);
    Require(full == PicaRect{0, 0, 1152, 1997},
            "fullExtent override resolves full target extent for raw copies and direct RTT snapshots");
  }

  // 4. Lazy 3D MSAA state machine: clear-only / 2D-only / <=320 lower passes incur
  //    0 MSAA clears and 0 MSAA resolves; top-screen 3D passes incur exactly 1 resolve.
  {
    // Clear-only wipe frame: 0 MSAA clears, 0 resolves, 1 deferred 1x clear materialized at present.
    PicaTargetLazyMsaaState wipe{};
    wipe.Samples = 4U;
    PicaTargetLazyMsaaNoteColorClear(wipe);
    Require(wipe.MsaaClearCount == 0U && wipe.Color1xClearCount == 0U && !wipe.Active,
            "deferred color clear emits zero GPU clears before draws or transfer");
    const bool wipeResolved = PicaTargetLazyMsaaConsumeResolveOrClear(wipe, true);
    Require(!wipeResolved && wipe.ResolveCount == 0U && wipe.MsaaClearCount == 0U &&
                wipe.Color1xClearCount == 1U,
            "clear-only frame materializes 1x clear only with zero MSAA clear or resolve");

    // Pure 2D top screen (e.g. menu/title): 0 MSAA clears, 0 resolves, 1x clear + 1x draws.
    PicaTargetLazyMsaaState pure2d{};
    pure2d.Samples = 4U;
    PicaTargetLazyMsaaNoteColorClear(pure2d);
    PicaTargetLazyMsaaOnDraw(pure2d, /*is3dWorld=*/false, 416U, 400.0F);
    PicaTargetLazyMsaaOnDraw(pure2d, /*is3dWorld=*/false, 416U, 400.0F);
    const bool pure2dResolved = PicaTargetLazyMsaaConsumeResolveOrClear(pure2d, true);
    Require(!pure2dResolved && pure2d.ResolveCount == 0U && pure2d.MsaaClearCount == 0U &&
                pure2d.Color1xClearCount == 1U && pure2d.SeedBlitCount == 0U,
            "pure 2D frame runs strictly at 1x with zero MSAA clears or resolves");

    // Shared-target 256x320 lower screen pass (e.g. 0x180b8000): even if draws
    // look 3D, viewportHeight <= 320 stays 1x with 0 MSAA clears and 0 resolves!
    PicaTargetLazyMsaaState lowerShared{};
    lowerShared.Samples = 4U;
    PicaTargetLazyMsaaNoteColorClear(lowerShared);
    PicaTargetLazyMsaaOnDraw(lowerShared, /*is3dWorld=*/true, 416U, 320.0F);
    PicaTargetLazyMsaaOnDraw(lowerShared, /*is3dWorld=*/false, 416U, 320.0F);
    const bool lowerResolved = PicaTargetLazyMsaaConsumeResolveOrClear(lowerShared, true);
    Require(!lowerResolved && lowerShared.ResolveCount == 0U && lowerShared.MsaaClearCount == 0U &&
                lowerShared.Color1xClearCount == 1U && lowerShared.SeedBlitCount == 0U,
            "shared-target <=320 bottom-screen pass bypasses MSAA completely (0 clears, 0 resolves)");

    // Top-screen 3D world pass followed by 2D HUD split: 1 MSAA clear, 0 1x clears, 1 resolve!
    PicaTargetLazyMsaaState top3d{};
    top3d.Samples = 4U;
    PicaTargetLazyMsaaNoteColorClear(top3d);
    PicaTargetLazyMsaaOnDraw(top3d, /*is3dWorld=*/true, 416U, 400.0F);
    PicaTargetLazyMsaaOnDraw(top3d, /*is3dWorld=*/true, 416U, 400.0F);
    const bool hudSplitResolved = PicaTargetLazyMsaaConsumeResolveOrClear(top3d, true);
    PicaTargetLazyMsaaOnDraw(top3d, /*is3dWorld=*/false, 416U, 400.0F); // HUD at 1x
    const bool xferResolved = PicaTargetLazyMsaaConsumeResolveOrClear(top3d, false);
    Require(hudSplitResolved && !xferResolved && top3d.ResolveCount == 1U &&
                top3d.MsaaClearCount == 1U && top3d.Color1xClearCount == 0U && top3d.SeedBlitCount == 0U,
            "top-screen 3D + 2D HUD frame performs exactly 1 MSAA clear and 1 MSAA resolve");

    // 2D backdrop BEFORE 3D world geometry: 1x clear + 1x backdrop -> 3D shader seed to MSAA -> 1 resolve!
    PicaTargetLazyMsaaState backdrop3d{};
    backdrop3d.Samples = 4U;
    PicaTargetLazyMsaaNoteColorClear(backdrop3d);
    PicaTargetLazyMsaaOnDraw(backdrop3d, /*is3dWorld=*/false, 400U, 400.0F);
    PicaTargetLazyMsaaOnDraw(backdrop3d, /*is3dWorld=*/true, 400U, 400.0F);
    const bool backdropResolved = PicaTargetLazyMsaaConsumeResolveOrClear(backdrop3d, true);
    Require(backdropResolved && backdrop3d.ResolveCount == 1U && backdrop3d.MsaaClearCount == 0U &&
                backdrop3d.Color1xClearCount == 1U && backdrop3d.SeedBlitCount == 1U,
            "2D backdrop before 3D world seeds MSAA cleanly from 1x ColorView before resolving once");

    // Shared-target sequence: clear -> lower 256x320 bottom screen -> lower transfer
    // (exitMsaa=false) -> top 256x400 3D draw -> top resolve. Lower pass must NEVER clear
    // PendingMsaaClear or falsely arm Has1xBackdrop for the top screen!
    PicaTargetLazyMsaaState sharedLowerThenTop{};
    sharedLowerThenTop.Samples = 4U;
    PicaTargetLazyMsaaNoteColorClear(sharedLowerThenTop);
    PicaTargetLazyMsaaOnDraw(sharedLowerThenTop, /*is3dWorld=*/true, 416U, 320.0F);
    const bool lowerXfer = PicaTargetLazyMsaaConsumeResolveOrClear(sharedLowerThenTop, /*exitMsaa=*/false);
    Require(!lowerXfer && sharedLowerThenTop.PendingMsaaClear && !sharedLowerThenTop.Has1xBackdrop &&
                sharedLowerThenTop.Color1xClearCount == 1U && sharedLowerThenTop.MsaaClearCount == 0U &&
                sharedLowerThenTop.SeedBlitCount == 0U,
            "lower-screen draw on shared target preserves PendingMsaaClear and does not arm Has1xBackdrop");
    PicaTargetLazyMsaaOnDraw(sharedLowerThenTop, /*is3dWorld=*/true, 416U, 400.0F);
    const bool topXfer = PicaTargetLazyMsaaConsumeResolveOrClear(sharedLowerThenTop, /*exitMsaa=*/true);
    Require(topXfer && sharedLowerThenTop.MsaaClearCount == 1U && sharedLowerThenTop.SeedBlitCount == 0U &&
                sharedLowerThenTop.ResolveCount == 1U,
            "subsequent top-screen 3D pass uses deferred MSAA clear instead of false 1x backdrop seed");

    // PicaTargetMsaaShouldRecord1xDraw excludes isLowerPass explicitly.
    Require(!PicaTargetMsaaShouldRecord1xDraw(/*isLowerPass=*/true, false, 4U, true, 0xFU) &&
                !PicaTargetMsaaShouldRecord1xDraw(false, /*msaaActive=*/true, 4U, true, 0xFU) &&
                !PicaTargetMsaaShouldRecord1xDraw(false, false, 1U, true, 0xFU) &&
                !PicaTargetMsaaShouldRecord1xDraw(false, false, 4U, false, 0xFU) &&
                !PicaTargetMsaaShouldRecord1xDraw(false, false, 4U, true, 0U) &&
                PicaTargetMsaaShouldRecord1xDraw(false, false, 4U, true, 0xFU),
            "PicaTargetMsaaShouldRecord1xDraw guards 1x backdrop tracking against shared lower-screen draws");

    // Clear-less sky+depth clear quad (ColorMask != 0, DepthWriteEnabled = true,
    // DepthCompare = Always, is3dWorld = false, !isLowerPass): MUST activate MSAA immediately
    // so Z = 1.0 writes into DepthMsaaView instead of leaving stale previous-frame MSAA depth!
    // Pure-2D UI (!DepthWriteEnabled && !stencilWrites) and shared-target <=320 lower passes
    // MUST remain at 1x.
    Require(PicaDrawRequiresMsaaForDepthOrStencil(
                /*hasDepthTarget=*/true, /*depthOnly=*/false, /*colorMask=*/0xFU,
                /*depthWriteEnabled=*/true, /*stencilWrites=*/false, /*depthStencilInert=*/false),
            "colour+depth clear quad with DepthWriteEnabled must require MSAA activation");
    Require(PicaDrawRequiresMsaaForDepthOrStencil(
                /*hasDepthTarget=*/true, /*depthOnly=*/false, /*colorMask=*/0xFU,
                /*depthWriteEnabled=*/false, /*stencilWrites=*/true, /*depthStencilInert=*/false),
            "colour+stencil draw with stencil writes must require MSAA activation");
    Require(!PicaDrawRequiresMsaaForDepthOrStencil(
                /*hasDepthTarget=*/true, /*depthOnly=*/false, /*colorMask=*/0xFU,
                /*depthWriteEnabled=*/false, /*stencilWrites=*/false, /*depthStencilInert=*/true),
            "pure-2D UI draw without depth or stencil writes must stay 1x");
    Require(!PicaDrawRequiresMsaaForDepthOrStencil(
                /*hasDepthTarget=*/false, /*depthOnly=*/false, /*colorMask=*/0xFU,
                /*depthWriteEnabled=*/true, /*stencilWrites=*/true, /*depthStencilInert=*/false),
            "draw without a bound depth target must not trigger depth-write MSAA activation");
    Require(PicaDrawRequiresMsaaForDepthOrStencil(
                /*hasDepthTarget=*/true, /*depthOnly=*/true, /*colorMask=*/0U,
                /*depthWriteEnabled=*/false, /*stencilWrites=*/false, /*depthStencilInert=*/false) &&
                !PicaDrawRequiresMsaaForDepthOrStencil(
                    /*hasDepthTarget=*/true, /*depthOnly=*/true, /*colorMask=*/0U,
                    /*depthWriteEnabled=*/false, /*stencilWrites=*/false, /*depthStencilInert=*/true),
            "depth-only prepass activates MSAA only when depth/stencil is non-inert");

    {
      // Clear-less 3D lifecycle (fills=0 clears=0): Frame 1 starts with sky+depth clear quad,
      // then 3D geometry, then HUD split, then top transfer; Frame 2 post-transfer re-arms on the
      // next sky+depth clear quad with zero stale DepthMsaaView and zero 1x backdrop seed!
      PicaTargetLazyMsaaState clearless{};
      clearless.Samples = 4U;
      PicaTargetLazyMsaaRearm(clearless);
      // Draw #1: sky+depth clear quad (is3dWorld=false, writesDepthOrStencil=true)
      PicaTargetLazyMsaaOnDraw(clearless, /*is3dWorld=*/false, 416U, 400.0F,
                               /*writesColor=*/true, /*writesDepthOrStencil=*/true);
      Require(clearless.Active && clearless.ColorDirty && !clearless.Has1xBackdrop && clearless.SeedBlitCount == 0U,
              "clear-less sky+depth clear quad must activate MSAA on draw #1 without 1x backdrop seed");
      // Draw #2: 3D world geometry renders cleanly in MSAA
      PicaTargetLazyMsaaOnDraw(clearless, /*is3dWorld=*/true, 416U, 400.0F, true, true);
      // HUD split resolves once and exits MSAA
      const bool frame1HudSplit = PicaTargetLazyMsaaConsumeResolveOrClear(clearless, /*exitMsaa=*/true);
      PicaTargetLazyMsaaOnDraw(clearless, /*is3dWorld=*/false, 416U, 400.0F, true, false); // pure 2D HUD
      Require(frame1HudSplit && !clearless.Active && clearless.ResolveCount == 1U,
              "clear-less frame 1 resolves once at HUD split and keeps 2D HUD at 1x");
      // Top display transfer marks PresentedSinceRearm (no clears before frame 2)
      clearless.PresentedSinceRearm = true;
      // Frame 2 Draw #1: sky+depth clear quad re-arms and activates MSAA immediately!
      PicaTargetLazyMsaaOnDraw(clearless, /*is3dWorld=*/false, 416U, 400.0F,
                               /*writesColor=*/true, /*writesDepthOrStencil=*/true);
      Require(clearless.Active && clearless.ColorDirty && !clearless.PresentedSinceRearm && clearless.SeedBlitCount == 0U,
              "post-transfer sky+depth clear quad must re-arm and activate MSAA on frame 2");
      const bool frame2Resolved = PicaTargetLazyMsaaConsumeResolveOrClear(clearless, /*exitMsaa=*/true);
      Require(frame2Resolved && clearless.ResolveCount == 2U,
              "clear-less frame 2 resolves cleanly");

      // Shared-target <=320 lower pass with depth writes MUST still stay 1x!
      PicaTargetLazyMsaaState lowerDepth{};
      lowerDepth.Samples = 4U;
      PicaTargetLazyMsaaRearm(lowerDepth);
      PicaTargetLazyMsaaOnDraw(lowerDepth, /*is3dWorld=*/false, 416U, 320.0F,
                               /*writesColor=*/true, /*writesDepthOrStencil=*/true);
      Require(!lowerDepth.Active && !lowerDepth.ColorDirty && lowerDepth.PendingActivation,
              "shared-target <=320 lower-screen draw with depth writes must stay 1x");

      // Depth-writing non-3D draw followed only by pure-2D UI (no 3D draw) resolves cleanly at transfer!
      PicaTargetLazyMsaaState depthOnly2dFrame{};
      depthOnly2dFrame.Samples = 4U;
      PicaTargetLazyMsaaRearm(depthOnly2dFrame);
      PicaTargetLazyMsaaOnDraw(depthOnly2dFrame, /*is3dWorld=*/false, 416U, 400.0F,
                               /*writesColor=*/true, /*writesDepthOrStencil=*/true);
      PicaTargetLazyMsaaOnDraw(depthOnly2dFrame, /*is3dWorld=*/false, 416U, 400.0F,
                               /*writesColor=*/true, /*writesDepthOrStencil=*/false);
      const bool transferResolved = PicaTargetLazyMsaaConsumeResolveOrClear(depthOnly2dFrame, false);
      Require(transferResolved && !depthOnly2dFrame.ColorDirty && depthOnly2dFrame.ResolveCount == 1U,
              "depth-writing clear quad plus pure-2D UI resolves cleanly at transfer without stranding");
    }

    // BuildPicaMsaaSeedUvParams: identity UV (Reserved=1, no transpose) + 1-tap FXAA bypass (RcpTex=0).
    const PicaScanoutUvParams seedFull = BuildPicaMsaaSeedUvParams(1080U, 1920U, 1080U, 1920U, true);
    Require(seedFull.Flip == 1.0F && seedFull.Reserved == 1.0F &&
                std::fabs(seedFull.ScaleU - 1.0F) < 1e-6F && std::fabs(seedFull.ScaleV - 1.0F) < 1e-6F &&
                seedFull.OffsetU == 0.0F && seedFull.OffsetV == 0.0F &&
                seedFull.RcpTexU == 0.0F && seedFull.RcpTexV == 0.0F &&
                seedFull.MinU > 0.0F && seedFull.MaxU < 1.0F &&
                seedFull.MinV > 0.0F && seedFull.MaxV < 1.0F,
            "BuildPicaMsaaSeedUvParams produces identity non-transposed 1-tap UV payload");
    const PicaScanoutUvParams seedDrs = BuildPicaMsaaSeedUvParams(720U, 1280U, 1080U, 1920U, false);
    Require(seedDrs.Flip == 0.0F && seedDrs.Reserved == 1.0F &&
                std::fabs(seedDrs.ScaleU - (720.0F / 1080.0F)) < 1e-6F &&
                std::fabs(seedDrs.ScaleV - (1280.0F / 1920.0F)) < 1e-6F &&
                seedDrs.RcpTexU == 0.0F && seedDrs.RcpTexV == 0.0F,
            "BuildPicaMsaaSeedUvParams scales and clamps DRS sub-rects cleanly");
  }
}

void TestWaveC3DrawStateElision() {
  // Wave C3: the pure parts of RecordPicaDraw's redundant-state elision.
  using Fast::Deko3d::kPicaDkCompareOpAlways;
  using Fast::Deko3d::kPicaVertexAttributeCount;
  using Fast::Deko3d::PackPicaBlendStateKey;
  using Fast::Deko3d::PackPicaColorStateKey;
  using Fast::Deko3d::PicaBufferExtentKey;
  using Fast::Deko3d::PicaDepthStencilStateInfo;
  using Fast::Deko3d::PicaDepthStencilStatePlan;
  using Fast::Deko3d::PicaSlotRun;
  using Fast::Deko3d::PicaVertexExtentCache;
  using Fast::Deko3d::PlanPicaDepthStencilState;
  using Fast::Deko3d::PlanPicaSlotSpanRebind;
  using Fast::Deko3d::TakePicaLowestSlotRun;
  static_assert(kPicaVertexAttributeCount == 16U);
  uint64_t cases = 0U;

  // 1) Dirty-slot mask -> runs of consecutive slots: every 16-bit mask, low and high half.
  {
    for (uint32_t mask = 0U; mask <= 0xFFFFU; ++mask) {
      for (const uint32_t shift : {0U, 16U}) {
        const uint32_t original = mask << shift;
        uint32_t rest = original;
        uint32_t rebuilt = 0U;
        uint32_t previousEnd = 0U;
        uint32_t runs = 0U;
        while (rest != 0U) {
          const PicaSlotRun run = TakePicaLowestSlotRun(rest);
          Require(run.Count != 0U && run.First + run.Count <= 32U, "Wave C3: a slot run stays inside the mask");
          Require(runs == 0U || run.First > previousEnd, "Wave C3: slot runs ascend and never touch");
          const uint32_t bits = run.Count >= 32U ? ~uint32_t{0} : ((uint32_t{1} << run.Count) - 1U);
          Require((rebuilt & (bits << run.First)) == 0U, "Wave C3: slot runs never overlap");
          rebuilt |= bits << run.First;
          previousEnd = run.First + run.Count;
          ++runs;
        }
        Require(rebuilt == original, "Wave C3: the slot runs cover exactly the dirty slots");
        Require(runs == static_cast<uint32_t>(std::popcount(original & ~(original << 1U))),
                "Wave C3: one bind call per maximal run of dirty slots");
        ++cases;
      }
    }
    uint32_t none = 0U;
    Require(TakePicaLowestSlotRun(none) == PicaSlotRun{} && none == 0U, "Wave C3: no dirty slot, no run");
    uint32_t all = ~uint32_t{0};
    Require(TakePicaLowestSlotRun(all) == (PicaSlotRun{0U, 32U}) && all == 0U, "Wave C3: 32 dirty slots are one run");
    uint32_t top = 0x80000000U;
    Require(TakePicaLowestSlotRun(top) == (PicaSlotRun{31U, 1U}) && top == 0U, "Wave C3: the top slot alone");
    uint32_t split = 0x0000A005U;
    Require(TakePicaLowestSlotRun(split) == (PicaSlotRun{0U, 1U}) &&
                TakePicaLowestSlotRun(split) == (PicaSlotRun{2U, 1U}) &&
                TakePicaLowestSlotRun(split) == (PicaSlotRun{13U, 1U}) &&
                TakePicaLowestSlotRun(split) == (PicaSlotRun{15U, 1U}) && split == 0U,
            "Wave C3: isolated dirty slots come out lowest first");
  }

  // 2) Texture units 1 .. 3: the smallest span covering every changed unit, on
  //    every (bound, wanted) pair of a 4-value alphabet, cache valid or not.
  {
    for (uint32_t boundCode = 0U; boundCode < 64U; ++boundCode) {
      for (uint32_t wantedCode = 0U; wantedCode < 64U; ++wantedCode) {
        for (const bool valid : {false, true}) {
          const std::array<uint32_t, 3> bound{boundCode & 3U, (boundCode >> 2U) & 3U, (boundCode >> 4U) & 3U};
          const std::array<uint32_t, 3> wanted{wantedCode & 3U, (wantedCode >> 2U) & 3U, (wantedCode >> 4U) & 3U};
          const PicaSlotRun run = PlanPicaSlotSpanRebind(valid, bound, wanted);
          Require(run.First + run.Count <= 3U, "Wave C3: the texture span stays inside the three units");
          // The hardware holds the bound handles, or anything at all when the cache is invalid.
          std::array<uint32_t, 3> hardware = valid ? bound : std::array<uint32_t, 3>{0xDEADU, 0xBEEFU, 0xF00DU};
          for (uint32_t unit = run.First; unit < run.First + run.Count; ++unit) {
            hardware[unit] = wanted[unit];
          }
          Require(hardware == wanted, "Wave C3: after the span bind every texture unit holds the wanted handle");
          if (!valid) {
            Require(run == (PicaSlotRun{0U, 3U}), "Wave C3: an invalid texture cache rebinds all three units");
          } else if (bound == wanted) {
            Require(run.Count == 0U, "Wave C3: unchanged textures bind nothing");
          } else {
            Require(run.Count != 0U && bound[run.First] != wanted[run.First] &&
                        bound[run.First + run.Count - 1U] != wanted[run.First + run.Count - 1U],
                    "Wave C3: the texture span starts and ends on a changed unit");
          }
          ++cases;
        }
      }
    }
    static_assert(PlanPicaSlotSpanRebind(true, std::array<uint32_t, 3>{1U, 2U, 3U},
                                         std::array<uint32_t, 3>{1U, 9U, 3U}) == PicaSlotRun{1U, 1U});
    static_assert(PlanPicaSlotSpanRebind(true, std::array<uint32_t, 3>{1U, 2U, 3U},
                                         std::array<uint32_t, 3>{9U, 2U, 9U}) == PicaSlotRun{0U, 3U});
    static_assert(PlanPicaSlotSpanRebind(true, std::array<uint32_t, 3>{1U, 2U, 3U},
                                         std::array<uint32_t, 3>{1U, 2U, 9U}) == PicaSlotRun{2U, 1U});
  }

  // 3) Vertex-buffer extents per slot against a simulated register file.
  {
    struct Extent { // the layout of DkBufExtents
      uint64_t addr;
      uint32_t size;
    };
    std::array<Extent, 16> wanted{};
    for (uint32_t slot = 0U; slot < 16U; ++slot) {
      wanted[slot] = {0x100000ULL + slot * 0x1000ULL, 64U + slot};
    }
    // A cache that knows nothing rebinds every slot of the draw (and never more than 16).
    for (uint32_t count = 0U; count <= 40U; ++count) {
      const PicaVertexExtentCache fresh{};
      const uint32_t clamped = count < 16U ? count : 16U;
      Require(fresh.PlanRebindMask(wanted.data(), count) == (uint32_t{1} << clamped) - 1U,
              "Wave C3: a default extent cache rebinds every slot of the draw");
    }
    {
      PicaVertexExtentCache cache{};
      cache.NoteAllBound(wanted.data(), 5U);
      Require(cache.ValidMask == 0x1FU && cache.PlanRebindMask(wanted.data(), 5U) == 0U,
              "Wave C3: slots bound by an unconditional bind are known");
      Require(cache.PlanRebindMask(wanted.data(), 7U) == 0x60U, "Wave C3: slots above the last bind are unknown");
      std::array<Extent, 16> moved = wanted;
      moved[2].addr += 4U;
      Require(cache.PlanRebindMask(moved.data(), 5U) == 0x04U, "Wave C3: an address change rebinds that slot only");
      moved = wanted;
      moved[4].size -= 1U;
      Require(cache.PlanRebindMask(moved.data(), 5U) == 0x10U, "Wave C3: a size change rebinds that slot only");
      cache.NoteAllBound(wanted.data(), 99U);
      Require(cache.ValidMask == 0xFFFFU && cache.PlanRebindMask(wanted.data(), 16U) == 0U,
              "Wave C3: the bound slot count clamps to the 16 slots");
      cache.Invalidate();
      Require(cache.ValidMask == 0U && cache.PlanRebindMask(wanted.data(), 16U) == 0xFFFFU,
              "Wave C3: an invalidated extent cache rebinds everything even with matching contents");
      cache.NoteBound(wanted.data(), 0xFFFF0001U);
      Require(cache.ValidMask == 0x1U, "Wave C3: slots past 16 are never noted");
    }
    // Reset() of the draw state cache is a whole-struct assignment: the nested
    // extent cache and every key fall back to "unknown".
    {
      struct DrawStateMirror {
        bool OutputMergerValid = false;
        uint32_t ColorStateKey = 0U;
        bool DepthStencilValid = false;
        uint64_t DepthStencilKey = 0U;
        bool TexturesValid = false;
        std::array<uint32_t, 3> Textures{};
        PicaVertexExtentCache VtxExtents{};
        void Reset() noexcept { *this = DrawStateMirror{}; }
      };
      DrawStateMirror state{};
      state.OutputMergerValid = true;
      state.ColorStateKey = PackPicaColorStateKey(true, 3U, 5U);
      state.DepthStencilValid = true;
      state.DepthStencilKey = 0x1234U;
      state.TexturesValid = true;
      state.Textures = {7U, 8U, 9U};
      state.VtxExtents.NoteAllBound(wanted.data(), 16U);
      Require(state.VtxExtents.PlanRebindMask(wanted.data(), 16U) == 0U, "Wave C3: bound extents are elided");
      state.Reset();
      Require(!state.OutputMergerValid && !state.DepthStencilValid && !state.TexturesValid &&
                  state.ColorStateKey == 0U && state.DepthStencilKey == 0U && state.VtxExtents.ValidMask == 0U,
              "Wave C3: Reset() forgets every cached key");
      Require(state.VtxExtents.PlanRebindMask(wanted.data(), 16U) == 0xFFFFU,
              "Wave C3: after Reset() every vertex-buffer slot rebinds");
      Require(PlanPicaSlotSpanRebind(state.TexturesValid, state.Textures, std::array<uint32_t, 3>{}) ==
                  (PicaSlotRun{0U, 3U}),
              "Wave C3: after Reset() all three texture units rebind even when the handles look equal");
    }
    // 200000 draws with foreign binds in between: the register file always
    // holds what the draw wants, and a slot is bound exactly when it has to be.
    {
      PicaVertexExtentCache cache{};
      std::array<Extent, 16> hardware{};
      uint32_t rng = 0x2F6E2B1U;
      const auto next = [&rng]() noexcept {
        rng = rng * 1664525U + 1013904223U;
        return rng >> 8U;
      };
      const auto scribble = [&]() {
        for (Extent& slot : hardware) {
          slot = {0xF0000000ULL + next(), 0x80000000U + next()};
        }
      };
      scribble();
      uint64_t boundSlots = 0U;
      uint64_t elidedSlots = 0U;
      uint64_t bindCalls = 0U;
      uint64_t resets = 0U;
      for (uint32_t step = 0U; step < 200000U; ++step) {
        const uint32_t event = next() % 48U;
        if (event == 0U) { // UI, post-FX, clear ...: Reset() after their own vertex buffer binds
          scribble();
          cache = PicaVertexExtentCache{};
          ++resets;
        } else if (event == 1U) { // glyph outline solid quad
          hardware[0] = {0xE0000000ULL + next(), 12U};
          cache.Invalidate();
          ++resets;
        }
        const uint32_t count = 1U + next() % 16U;
        std::array<Extent, 16> draw{};
        for (uint32_t slot = 0U; slot < count; ++slot) {
          draw[slot] = {0x1000ULL * (next() % 3U), 16U + 16U * (next() % 2U)};
        }
        const PicaVertexExtentCache before = cache;
        uint32_t dirty = cache.PlanRebindMask(draw.data(), count);
        Require((count == 32U ? 0U : (dirty >> count)) == 0U, "Wave C3: only slots of the draw are bound");
        for (uint32_t slot = 0U; slot < count; ++slot) {
          const bool mustBind = ((before.ValidMask >> slot) & 1U) == 0U ||
                                before.Slots[slot].Addr != draw[slot].addr ||
                                before.Slots[slot].Size != draw[slot].size;
          Require((((dirty >> slot) & 1U) != 0U) == mustBind,
                  "Wave C3: a vertex-buffer slot rebinds exactly when it is unknown or changed");
        }
        cache.NoteBound(draw.data(), dirty);
        elidedSlots += count - static_cast<uint32_t>(std::popcount(dirty));
        while (dirty != 0U) {
          const PicaSlotRun run = TakePicaLowestSlotRun(dirty);
          for (uint32_t slot = run.First; slot < run.First + run.Count; ++slot) {
            hardware[slot] = draw[slot];
            ++boundSlots;
          }
          ++bindCalls;
        }
        for (uint32_t slot = 0U; slot < count; ++slot) {
          Require(hardware[slot].addr == draw[slot].addr && hardware[slot].size == draw[slot].size,
                  "Wave C3: every vertex-buffer slot of the draw holds the wanted extents");
        }
        Require((cache.ValidMask >> 16U) == 0U, "Wave C3: the valid mask stays inside the 16 slots");
        for (uint32_t slot = 0U; slot < 16U; ++slot) {
          if (((cache.ValidMask >> slot) & 1U) != 0U) {
            Require(cache.Slots[slot] == (PicaBufferExtentKey{hardware[slot].addr, hardware[slot].size}),
                    "Wave C3: a valid cache slot mirrors the register file");
          }
        }
        ++cases;
      }
      Require(resets > 1000U && boundSlots > 100000U && elidedSlots > 100000U && bindCalls <= boundSlots,
              "Wave C3: the extent sweep exercised binds, elisions and resets");
    }
  }

  // 4) DkColorState key: equal exactly when the bound state is equal.
  {
    for (uint32_t a = 0U; a < 2U * 16U * 9U; ++a) {
      const bool blendA = (a & 1U) != 0U;
      const auto logicA = static_cast<uint8_t>((a >> 1U) % 16U);
      const auto alphaA = static_cast<uint8_t>((a >> 1U) / 16U);
      for (uint32_t b = 0U; b < 2U * 16U * 9U; ++b) {
        const bool blendB = (b & 1U) != 0U;
        const auto logicB = static_cast<uint8_t>((b >> 1U) % 16U);
        const auto alphaB = static_cast<uint8_t>((b >> 1U) / 16U);
        // A blending DkColorState keeps the default logic op: it is not state.
        const bool sameState = blendA == blendB && alphaA == alphaB && (blendA || logicA == logicB);
        Require((PackPicaColorStateKey(blendA, logicA, alphaA) == PackPicaColorStateKey(blendB, logicB, alphaB)) ==
                    sameState,
                "Wave C3: color state keys collide exactly on identical DkColorState");
        ++cases;
      }
    }
    static_assert(PackPicaColorStateKey(true, 3U, 8U) == PackPicaColorStateKey(true, 12U, 8U));
    static_assert(PackPicaColorStateKey(false, 3U, 8U) != PackPicaColorStateKey(false, 12U, 8U));
    static_assert(PackPicaColorStateKey(false, 3U, 8U) != PackPicaColorStateKey(true, 3U, 8U));
    static_assert(PackPicaColorStateKey(true, 3U, 8U) != PackPicaColorStateKey(true, 3U, 5U));
  }

  // 5) DkBlendState key: each of the six bytes is recoverable (so it is injective).
  {
    uint32_t rng = 0x00C0FFEEU;
    const auto nextByte = [&rng]() noexcept {
      rng = rng * 1664525U + 1013904223U;
      return static_cast<uint8_t>(rng >> 24U);
    };
    for (uint32_t sample = 0U; sample < 100000U; ++sample) {
      const std::array<uint8_t, 6> f{nextByte(), nextByte(), nextByte(), nextByte(), nextByte(), nextByte()};
      const uint64_t key = PackPicaBlendStateKey(f[0], f[1], f[2], f[3], f[4], f[5]);
      Require((key >> 48U) == 0U, "Wave C3: the blend key uses 48 bits");
      for (uint32_t field = 0U; field < 6U; ++field) {
        Require(static_cast<uint8_t>(key >> (8U * field)) == f[field],
                "Wave C3: every blend equation / factor is recoverable from the key");
        std::array<uint8_t, 6> g = f;
        g[field] = static_cast<uint8_t>(g[field] + 1U + (sample % 255U));
        Require(PackPicaBlendStateKey(g[0], g[1], g[2], g[3], g[4], g[5]) != key,
                "Wave C3: changing one blend field changes the key");
      }
      ++cases;
    }
    static_assert(PackPicaBlendStateKey(1U, 2U, 3U, 4U, 5U, 6U) == 0x060504030201ULL);
  }

  // 6) DkDepthStencilState: canonical state and key over every input.
  {
    std::unordered_map<uint64_t, uint64_t> stateOfKey;
    std::unordered_map<uint64_t, uint64_t> keyOfState;
    for (uint32_t code = 0U; code < 2U * 2U * 8U * 2U * 4096U; ++code) {
      PicaDepthStencilStateInfo info{};
      info.DepthTestEnable = (code & 1U) != 0U;
      info.DepthWriteEnable = (code & 2U) != 0U;
      info.DkDepthCompareOp = static_cast<uint8_t>(1U + ((code >> 2U) & 7U)); // DkCompareOp_Never .. _Always
      info.StencilEnable = (code & 32U) != 0U;
      info.StencilFail = static_cast<uint8_t>((code >> 6U) & 7U);
      info.StencilDepthFail = static_cast<uint8_t>((code >> 9U) & 7U);
      info.StencilPass = static_cast<uint8_t>((code >> 12U) & 7U);
      info.StencilCompare = static_cast<uint8_t>((code >> 15U) & 7U);
      const PicaDepthStencilStatePlan plan = PlanPicaDepthStencilState(info);
      Require(plan.DepthTestEnable == info.DepthTestEnable && plan.StencilEnable == info.StencilEnable,
              "Wave C3: the depth and stencil test enables pass through");
      if (info.DepthTestEnable) {
        Require(plan.DepthWriteEnable == info.DepthWriteEnable && plan.DkDepthCompareOp == info.DkDepthCompareOp,
                "Wave C3: a depth-tested draw keeps its depth write and compare op");
        // The pre-C3 key, bit for bit, wherever the depth test is on.
        uint64_t legacy = 1ULL | (info.DepthWriteEnable ? 2ULL : 0ULL) |
                          (static_cast<uint64_t>(info.DkDepthCompareOp) << 2U) |
                          (info.StencilEnable ? (1ULL << 10U) : 0ULL);
        if (info.StencilEnable) {
          legacy |= (static_cast<uint64_t>(info.StencilFail) << 16U) |
                    (static_cast<uint64_t>(info.StencilDepthFail) << 24U) |
                    (static_cast<uint64_t>(info.StencilPass) << 32U) |
                    (static_cast<uint64_t>(info.StencilCompare) << 40U);
        }
        Require(plan.Key == legacy, "Wave C3: depth-tested keys are unchanged");
      } else {
        Require(!plan.DepthWriteEnable && plan.DkDepthCompareOp == kPicaDkCompareOpAlways,
                "Wave C3: without the depth test there is no depth write and the compare op is ALWAYS");
      }
      // The state the hardware gets, encoded independently of the key layout.
      uint64_t state = (plan.DepthTestEnable ? 1U : 0U) + 2U * (plan.DepthWriteEnable ? 1U : 0U) +
                       4U * static_cast<uint64_t>(plan.DkDepthCompareOp) + 64U * (plan.StencilEnable ? 1U : 0U);
      if (plan.StencilEnable) {
        state += 128U * (1U + info.StencilFail + 8U * info.StencilDepthFail + 64U * info.StencilPass +
                         512U * static_cast<uint64_t>(info.StencilCompare));
      }
      const auto [stateIt, newKey] = stateOfKey.emplace(plan.Key, state);
      Require(newKey || stateIt->second == state, "Wave C3: one depth/stencil key never names two states");
      const auto [keyIt, newState] = keyOfState.emplace(state, plan.Key);
      Require(newState || keyIt->second == plan.Key, "Wave C3: one depth/stencil state never has two keys");
      ++cases;
    }
    // 16 depth-tested (write x compare) + 1 untested, times stencil off + 8^4 stencil op sets.
    Require(stateOfKey.size() == 17U * 4097U && keyOfState.size() == 17U * 4097U,
            "Wave C3: 69649 distinct depth/stencil states, one key each");
    // Cutout pass 2 restores its own key: depth test on, no write, the pass-2 compare op.
    for (uint8_t compare = 1U; compare <= 8U; ++compare) {
      PicaDepthStencilStateInfo pass2{};
      pass2.DepthTestEnable = true;
      pass2.DkDepthCompareOp = compare;
      Require(PlanPicaDepthStencilState(pass2).Key == (1ULL | (static_cast<uint64_t>(compare) << 2U)),
              "Wave C3: the cutout pass-2 depth key matches the pre-C3 encoding");
    }
    // No depth target: depth write / compare differences no longer rebind.
    PicaDepthStencilStateInfo a{};
    a.DepthWriteEnable = true;
    a.DkDepthCompareOp = 2U;
    PicaDepthStencilStateInfo b{};
    b.DkDepthCompareOp = 7U;
    Require(PlanPicaDepthStencilState(a).Key == PlanPicaDepthStencilState(b).Key &&
                PlanPicaDepthStencilState(a).Key == PlanPicaDepthStencilState(PicaDepthStencilStateInfo{}).Key,
            "Wave C3: untested depth states share one key");
    b.StencilEnable = true;
    Require(PlanPicaDepthStencilState(a).Key != PlanPicaDepthStencilState(b).Key,
            "Wave C3: the stencil enable still separates untested depth states");
  }
  std::printf("sm3dl_deko3d_backend_tests: Wave C3 draw state elision: ok (%llu cases)\n",
              static_cast<unsigned long long>(cases));
}

void TestWaveC4DrawStateElision() {
  // Wave C4: viewport emit cache, split vertex-input rebind, index base reuse.
  using Fast::Deko3d::kPicaIndexBaseReuseMaxIndex;
  using Fast::Deko3d::PicaIndexBindPlan;
  using Fast::Deko3d::PicaVertexInputRebindPlan;
  using Fast::Deko3d::PicaViewportEmitCache;
  using Fast::Deko3d::PlanPicaIndexBind;
  using Fast::Deko3d::PlanPicaVertexInputRebind;
  using Fast::Deko3d::ResolveDeko3dIndexBaseReuse;
  uint64_t cases = 0U;
  uint32_t rng = 0x51C4D00DU;
  const auto next = [&rng]() noexcept {
    rng = rng * 1664525U + 1013904223U;
    return rng >> 8U;
  };

  // 1) Viewport: written exactly when the viewport in place is unknown or differs.
  {
    using Viewport = std::array<float, 6>;
    using Bits = std::array<uint32_t, 6>;
    const auto bitsOf = [](const Viewport& v) {
      Bits bits{};
      for (size_t i = 0U; i < bits.size(); ++i) {
        bits[i] = std::bit_cast<uint32_t>(v[i]);
      }
      return bits;
    };
    static_assert([] {
      PicaViewportEmitCache cache{};
      return cache.ShouldEmit(0.0F, 0.0F, 400.0F, 240.0F, 0.0F, 1.0F) &&
             !cache.ShouldEmit(0.0F, 0.0F, 400.0F, 240.0F, 0.0F, 1.0F) &&
             cache.ShouldEmit(0.0F, 0.0F, 400.0F, 240.0F, 0.0F, 0.5F);
    }());
    PicaViewportEmitCache cache{};
    const auto emit = [&cache](const Viewport& v) { return cache.ShouldEmit(v[0], v[1], v[2], v[3], v[4], v[5]); };
    const Viewport base = {0.0F, 0.0F, 400.0F, 240.0F, 0.0F, 1.0F};
    Require(!cache.Valid && emit(base) && cache.Valid, "Wave C4: an unknown viewport is written");
    Require(!emit(base) && !emit(base), "Wave C4: the viewport in place is not written again");
    for (size_t field = 0U; field < base.size(); ++field) {
      Viewport changed = base;
      changed[field] += 0.25F;
      Require(emit(changed) && !emit(changed) && emit(base) && !emit(base),
              "Wave C4: each of the six viewport fields is part of the key");
      ++cases;
    }
    cache.Invalidate();
    Require(emit(base) && !emit(base), "Wave C4: Invalidate() forgets the viewport");
    cache = PicaViewportEmitCache{};
    Require(emit(base), "Wave C4: Reset() (a fresh cache) forgets the viewport");
    Viewport negativeZero = base;
    negativeZero[0] = -0.0F;
    Require(emit(negativeZero) && !emit(negativeZero), "Wave C4: -0.0 after +0.0 is written (bit patterns)");
    Viewport notANumber = base;
    notANumber[4] = std::numeric_limits<float>::quiet_NaN();
    Require(emit(notANumber) && !emit(notANumber), "Wave C4: a repeated NaN viewport is written once");

    // 200000 viewports from PICA draws and from the paths that never touched
    // the PICA cache (glyph outline, clears, post-FX), with Reset() in between.
    const std::array<Viewport, 6> palette = {{
        {0.0F, 0.0F, 400.0F, 240.0F, 0.0F, 1.0F},   {0.0F, 0.0F, 400.0F, 240.0F, 0.0F, 0.5F},
        {0.0F, 0.0F, 1280.0F, 720.0F, 0.0F, 1.0F},  {40.0F, 0.0F, 320.0F, 240.0F, 0.0F, 1.0F},
        {0.5F, -0.5F, 400.0F, 240.0F, 0.0F, 1.0F},  {0.0F, 0.0F, 640.0F, 360.0F, 0.0F, 1.0F},
    }};
    cache = PicaViewportEmitCache{};
    Bits hardware{};
    bool known = false;
    uint64_t written = 0U;
    uint64_t elided = 0U;
    uint64_t resets = 0U;
    for (uint32_t step = 0U; step < 200000U; ++step) {
      if (next() % 40U == 0U) { // new frame / UI / post-FX epilogue: Reset()
        for (uint32_t& word : hardware) {
          word = 0xDEAD0000U + next();
        }
        cache = PicaViewportEmitCache{};
        known = false;
        ++resets;
      }
      // PICA draws repeat their viewport; other paths pick any.
      const Viewport& want = palette[(next() % 8U < 6U) ? (step / 64U) % 2U : next() % palette.size()];
      const Bits wantBits = bitsOf(want);
      const bool mustWrite = !known || hardware != wantBits;
      const bool wrote = emit(want);
      if (wrote) {
        hardware = wantBits;
        known = true;
        ++written;
      } else {
        ++elided;
      }
      Require(wrote == mustWrite, "Wave C4: a viewport is written exactly when it is unknown or differs");
      Require(hardware == wantBits, "Wave C4: the viewport in place is always the one asked for");
      ++cases;
    }
    Require(written > resets && elided > written, "Wave C4: repeated viewports are elided, resets re-write");
  }

  // 2) Vertex input: attribute state and buffer state each only when its own half changed.
  {
    for (uint32_t mask = 0U; mask < 16U; ++mask) {
      const bool valid = (mask & 1U) != 0U;
      const bool attribsEqual = (mask & 2U) != 0U;
      const bool sameCount = (mask & 4U) != 0U;
      const bool buffersEqual = (mask & 8U) != 0U;
      const PicaVertexInputRebindPlan plan = PlanPicaVertexInputRebind(valid, attribsEqual, sameCount, buffersEqual);
      Require(plan.BindAttribs == (!valid || !attribsEqual) &&
                  plan.BindBuffers == (!valid || !sameCount || !buffersEqual),
              "Wave C4: vertex-input halves rebind exactly when unknown or changed");
      ++cases;
    }
    static_assert(PlanPicaVertexInputRebind(true, true, true, true) == (PicaVertexInputRebindPlan{false, false}));
    static_assert(PlanPicaVertexInputRebind(true, false, true, true) == (PicaVertexInputRebindPlan{true, false}));
    static_assert(PlanPicaVertexInputRebind(true, true, false, true) == (PicaVertexInputRebindPlan{false, true}));
    static_assert(PlanPicaVertexInputRebind(false, true, true, true) == (PicaVertexInputRebindPlan{true, true}));

    // Register model: layouts that share one half keep it bound.
    struct Layout {
      uint32_t Attribs = 0U; // identity of the 16 attribute states
      uint32_t Buffers = 0U; // identity of the first Count buffer states
      uint32_t Count = 0U;
    };
    const std::array<Layout, 6> layouts = {{{1U, 1U, 1U}, {2U, 1U, 1U}, {3U, 2U, 2U},
                                            {3U, 3U, 2U}, {4U, 2U, 3U}, {1U, 1U, 1U}}};
    Layout hardware{};
    Layout tracked{};
    bool valid = false;
    uint64_t attribBinds = 0U;
    uint64_t bufferBinds = 0U;
    uint64_t pairedBinds = 0U; // the pre-C4 rule: both halves whenever either changed
    for (uint32_t step = 0U; step < 100000U; ++step) {
      if (next() % 50U == 0U) { // Reset(): something else bound vertex input state
        hardware = {0xFFFFU + next(), 0xFFFFU + next(), 7U};
        tracked = Layout{};
        valid = false;
      }
      const Layout& want = layouts[next() % layouts.size()];
      const PicaVertexInputRebindPlan plan = PlanPicaVertexInputRebind(
          valid, tracked.Attribs == want.Attribs, tracked.Count == want.Count, tracked.Buffers == want.Buffers);
      if (plan.BindAttribs || plan.BindBuffers) {
        pairedBinds += 2U;
      }
      if (plan.BindAttribs) {
        hardware.Attribs = want.Attribs;
        tracked.Attribs = want.Attribs;
        ++attribBinds;
      }
      if (plan.BindBuffers) {
        hardware.Buffers = want.Buffers;
        hardware.Count = want.Count;
        tracked.Buffers = want.Buffers;
        tracked.Count = want.Count;
        ++bufferBinds;
      }
      valid = true;
      Require(hardware.Attribs == want.Attribs && hardware.Buffers == want.Buffers && hardware.Count == want.Count,
              "Wave C4: after a draw both vertex-input halves hold the draw's layout");
      ++cases;
    }
    Require(attribBinds + bufferBinds < pairedBinds && attribBinds != 0U && bufferBinds != 0U,
            "Wave C4: layouts sharing a half bind fewer halves than the paired rule");
  }

  // 3) Index buffer: firstIndex from the bound address instead of a new bind.
  {
    static_assert(PlanPicaIndexBind(true, false, 0x1000U, true, 0x1000U, 2U, 6U) == (PicaIndexBindPlan{true, 0U}));
    static_assert(PlanPicaIndexBind(true, true, 0x1000U, false, 0x1000U, 2U, 6U) == (PicaIndexBindPlan{true, 0U}));
    static_assert(PlanPicaIndexBind(true, true, 0x1000U, true, 0x1000U, 2U, 6U) == (PicaIndexBindPlan{false, 0U}));
    static_assert(PlanPicaIndexBind(true, true, 0x1000U, true, 0x1010U, 2U, 6U) == (PicaIndexBindPlan{false, 8U}));
    static_assert(PlanPicaIndexBind(true, true, 0x1000U, true, 0x1010U, 1U, 6U) == (PicaIndexBindPlan{false, 16U}));
    static_assert(PlanPicaIndexBind(true, true, 0x1000U, true, 0x1011U, 2U, 6U) == (PicaIndexBindPlan{true, 0U}));
    static_assert(PlanPicaIndexBind(true, true, 0x1000U, true, 0x0FFEU, 2U, 6U) == (PicaIndexBindPlan{true, 0U}));
    static_assert(PlanPicaIndexBind(false, true, 0x1000U, true, 0x1010U, 2U, 6U) == (PicaIndexBindPlan{true, 0U}));
    static_assert(PlanPicaIndexBind(false, true, 0x1000U, true, 0x1000U, 2U, 6U) == (PicaIndexBindPlan{false, 0U}));
    static_assert(PlanPicaIndexBind(true, true, 0x1000U, true, 0x1010U, 0U, 6U) == (PicaIndexBindPlan{true, 0U}));
    // The cap: first index + count <= kPicaIndexBaseReuseMaxIndex, without overflow.
    static_assert(kPicaIndexBaseReuseMaxIndex == 0x0FFFFFFFU);
    constexpr uint64_t kFar = 0x1000U + (kPicaIndexBaseReuseMaxIndex - 6U) * 2U;
    static_assert(PlanPicaIndexBind(true, true, 0x1000U, true, kFar, 2U, 6U) ==
                  (PicaIndexBindPlan{false, static_cast<uint32_t>(kPicaIndexBaseReuseMaxIndex - 6U)}));
    static_assert(PlanPicaIndexBind(true, true, 0x1000U, true, kFar, 2U, 7U) == (PicaIndexBindPlan{true, 0U}));
    static_assert(PlanPicaIndexBind(true, true, 0x1000U, true, kFar + 2U, 2U, 6U) == (PicaIndexBindPlan{true, 0U}));
    static_assert(PlanPicaIndexBind(true, true, 0U, true, 0xFFFFFFFFFFULL, 1U, 3U) == (PicaIndexBindPlan{true, 0U}));
    static_assert(PlanPicaIndexBind(true, true, 0x1000U, true, 0x1002U, 2U, 0xFFFFFFFFU) ==
                  (PicaIndexBindPlan{true, 0U}));
    static_assert(PlanPicaIndexBind(true, true, 0U, true, 0xFFFFFFFFFFFFFFFFULL, 1U, 0xFFFFFFFFU) ==
                  (PicaIndexBindPlan{true, 0U}));

    // Every small case against the definition: the draw reads its own bytes.
    for (uint32_t flags = 0U; flags < 8U; ++flags) {
      const bool reuse = (flags & 1U) != 0U;
      const bool valid = (flags & 2U) != 0U;
      const bool sameFormat = (flags & 4U) != 0U;
      for (const uint32_t size : {1U, 2U}) {
        for (const uint32_t count : {0U, 1U, 6U, 300U}) {
          for (uint64_t want = 0x0FF0U; want <= 0x1040U; ++want) {
            const uint64_t base = 0x1000U;
            const PicaIndexBindPlan plan = PlanPicaIndexBind(reuse, valid, base, sameFormat, want, size, count);
            const uint64_t boundAfter = plan.Rebind ? want : base;
            Require(boundAfter + static_cast<uint64_t>(plan.FirstIndex) * size == want,
                    "Wave C4: bound address + firstIndex * indexSize is the draw's index address");
            Require(!plan.Rebind || plan.FirstIndex == 0U, "Wave C4: a fresh index bind starts at index 0");
            const bool reachable = valid && sameFormat &&
                                   (want == base || (reuse && want > base && (want - base) % size == 0U));
            Require(plan.Rebind == !reachable, "Wave C4: an index bind happens exactly when the base cannot serve");
            Require(reuse || plan.FirstIndex == 0U, "Wave C4: reuse off never uses firstIndex");
            ++cases;
          }
        }
      }
    }

    // 200000 indexed draws: streamed indices moving up, cached geometry at
    // fixed addresses, both index formats, Reset() in between. Reuse on and
    // off run side by side on their own register files.
    struct IndexRegisters {
      bool Valid = false;    // the cache (mDrawState.IndexValid)
      uint64_t Base = 0U;    // the cache (mDrawState.IndexBase)
      uint32_t Format = 0U;  // the cache (mDrawState.IndexFormat)
      uint64_t HwBase = 0xBAD0BAD0ULL;
      uint32_t HwFormat = 99U;
      uint64_t Binds = 0U;
    };
    IndexRegisters on{};
    IndexRegisters off{};
    uint64_t streamHead = 0x40000000ULL;
    const std::array<uint64_t, 4> cachedGeometry = {0x30000000ULL, 0x30004000ULL, 0x30004001ULL, 0x50000000ULL};
    uint64_t draws = 0U;
    for (uint32_t step = 0U; step < 200000U; ++step) {
      const uint32_t event = next() % 64U;
      if (event == 0U) { // UI / post-FX / new frame: Reset()
        for (IndexRegisters* regs : {&on, &off}) {
          regs->Valid = false;
          regs->HwBase = 0xBAD00000ULL + next();
          regs->HwFormat = 99U;
        }
        if (next() % 4U == 0U) {
          streamHead = 0x40000000ULL; // the stream starts over with the frame
        }
      }
      const uint32_t size = (next() % 4U == 0U) ? 1U : 2U;
      const uint32_t count = 3U + 3U * (next() % 64U);
      uint64_t want = 0U;
      if (next() % 4U == 0U) {
        want = cachedGeometry[next() % cachedGeometry.size()];
        if (size == 2U && (want & 1U) != 0U && next() % 2U == 0U) {
          want &= ~uint64_t{1};
        }
      } else {
        want = streamHead;
        streamHead += (static_cast<uint64_t>(count) * size + 3U) & ~uint64_t{3};
      }
      for (IndexRegisters* regs : {&on, &off}) {
        const bool reuse = regs == &on;
        const PicaIndexBindPlan plan =
            PlanPicaIndexBind(reuse, regs->Valid, regs->Base, regs->Format == size, want, size, count);
        if (plan.Rebind) {
          regs->HwBase = want;
          regs->HwFormat = size;
          regs->Valid = true;
          regs->Base = want;
          regs->Format = size;
          ++regs->Binds;
        }
        Require(regs->HwFormat == size &&
                    regs->HwBase + static_cast<uint64_t>(plan.FirstIndex) * size == want,
                "Wave C4: every indexed draw reads its own indices in its own format");
        Require(static_cast<uint64_t>(plan.FirstIndex) + count <= kPicaIndexBaseReuseMaxIndex,
                "Wave C4: firstIndex + count stays within the cap");
        Require(reuse || plan.FirstIndex == 0U, "Wave C4: reuse off is the pre-C4 bind rule");
        ++cases;
      }
      ++draws;
    }
    Require(on.Binds < off.Binds && off.Binds <= draws, "Wave C4: index base reuse binds less often");
    std::printf("sm3dl_deko3d_backend_tests: Wave C4 index binds over %llu simulated draws: %llu -> %llu\n",
                static_cast<unsigned long long>(draws), static_cast<unsigned long long>(off.Binds),
                static_cast<unsigned long long>(on.Binds));
  }

  // 4) config/deko3d_index_base_reuse: on unless the file starts with '0'.
  {
    static_assert(ResolveDeko3dIndexBaseReuse(false, ""));
    static_assert(ResolveDeko3dIndexBaseReuse(false, "0"));
    static_assert(ResolveDeko3dIndexBaseReuse(true, ""));
    static_assert(ResolveDeko3dIndexBaseReuse(true, " \r\n"));
    static_assert(ResolveDeko3dIndexBaseReuse(true, "1"));
    static_assert(ResolveDeko3dIndexBaseReuse(true, "on"));
    static_assert(!ResolveDeko3dIndexBaseReuse(true, "0"));
    static_assert(!ResolveDeko3dIndexBaseReuse(true, "0\n"));
    static_assert(!ResolveDeko3dIndexBaseReuse(true, " \t0 # one bind per index address"));
    cases += 9U;
  }
  std::printf("sm3dl_deko3d_backend_tests: Wave C4 draw state elision: ok (%llu cases)\n",
              static_cast<unsigned long long>(cases));
}

void TestWaveC5UniformReuse() {
  // Wave C5: uniform buffer bind slots, stream reuse of uniform blocks that
  // have no frame-stable source pointer, constant stream reuse.
  using Fast::Deko3d::PicaConstantStreamCache;
  using Fast::Deko3d::PicaUniformBindSlot;
  using Fast::Deko3d::PicaUniformStreamReuseCache;
  uint64_t cases = 0U;
  const auto block = [](uint8_t seed) noexcept {
    std::array<uint8_t, 96> bytes{};
    for (size_t i = 0U; i < bytes.size(); ++i) {
      bytes[i] = static_cast<uint8_t>(static_cast<size_t>(seed) * 31U + i * 7U + 1U);
    }
    return bytes;
  };

  // 1) PicaUniformBindSlot: an equal (address, bytes) pair is bound once.
  {
    static_assert([] {
      PicaUniformBindSlot slot{};
      return slot.ShouldBind(1U, 2U) && !slot.ShouldBind(1U, 2U) && slot.ShouldBind(1U, 3U) &&
             slot.ShouldBind(2U, 3U) && !slot.ShouldBind(2U, 3U);
    }());
    PicaUniformBindSlot slot{};
    Require(!slot.Valid && slot.ShouldBind(0x1000U, 256U) && slot.Valid,
            "Wave C5: an unknown uniform buffer slot is bound");
    Require(!slot.ShouldBind(0x1000U, 256U) && !slot.ShouldBind(0x1000U, 256U),
            "Wave C5: the uniform buffer in place is not bound again");
    Require(slot.ShouldBind(0x1100U, 256U) && !slot.ShouldBind(0x1100U, 256U),
            "Wave C5: the address is part of the bind key");
    Require(slot.ShouldBind(0x1100U, 512U) && !slot.ShouldBind(0x1100U, 512U),
            "Wave C5: the size is part of the bind key");
    Require(slot.ShouldBind(0x1100U, 256U), "Wave C5: a smaller range at the same address is bound");
    slot.Invalidate();
    Require(!slot.Valid && slot.ShouldBind(0x1100U, 256U) && !slot.ShouldBind(0x1100U, 256U),
            "Wave C5: Invalidate() (a foreign bind) forgets the slot");
    slot = PicaUniformBindSlot{};
    Require(slot.ShouldBind(0x1100U, 256U), "Wave C5: Reset() (a fresh slot) forgets the slot");
    PicaUniformBindSlot zero{};
    Require(zero.ShouldBind(0U, 0U) && !zero.ShouldBind(0U, 0U),
            "Wave C5: address 0 with size 0 is an ordinary key, not the empty slot");
    Require(zero.ShouldBind(1ULL << 32U, 0U) && zero.ShouldBind(0U, 0U) &&
                zero.ShouldBind(std::numeric_limits<uint64_t>::max(), std::numeric_limits<uint32_t>::max()) &&
                !zero.ShouldBind(std::numeric_limits<uint64_t>::max(), std::numeric_limits<uint32_t>::max()),
            "Wave C5: all 64 address bits and all 32 size bits are compared");
    PicaUniformBindSlot vertexSlot{};
    PicaUniformBindSlot fragmentSlot{};
    Require(vertexSlot.ShouldBind(0x2000U, 256U) && fragmentSlot.ShouldBind(0x2000U, 256U) &&
                !vertexSlot.ShouldBind(0x2000U, 256U) && !fragmentSlot.ShouldBind(0x2000U, 256U),
            "Wave C5: the vertex and fragment slots are tracked apart");
    fragmentSlot.Invalidate();
    Require(!vertexSlot.ShouldBind(0x2000U, 256U) && fragmentSlot.ShouldBind(0x2000U, 256U),
            "Wave C5: invalidating one slot leaves the other");
    cases += 12U;

    // Every sequence of five operations over three addresses, two sizes and
    // Invalidate(), against "bind unless the slot holds exactly this pair".
    constexpr std::array<uint64_t, 3> kAddresses{0x1000U, 0x1100U, 0x100001000ULL};
    constexpr std::array<uint32_t, 2> kSizes{256U, 512U};
    constexpr uint32_t kSymbols = 7U;
    constexpr uint32_t kLength = 5U;
    uint32_t sequences = 1U;
    for (uint32_t i = 0U; i < kLength; ++i) {
      sequences *= kSymbols;
    }
    bool modelOk = true;
    for (uint32_t sequence = 0U; sequence < sequences; ++sequence) {
      PicaUniformBindSlot checked{};
      bool refValid = false;
      uint64_t refGpu = 0U;
      uint32_t refBytes = 0U;
      uint32_t digits = sequence;
      for (uint32_t step = 0U; step < kLength; ++step) {
        const uint32_t symbol = digits % kSymbols;
        digits /= kSymbols;
        if (symbol == 6U) {
          checked.Invalidate();
          refValid = false;
          continue;
        }
        const uint64_t gpu = kAddresses[symbol % 3U];
        const uint32_t bytes = kSizes[symbol / 3U];
        const bool expected = !refValid || refGpu != gpu || refBytes != bytes;
        modelOk = modelOk && checked.ShouldBind(gpu, bytes) == expected;
        refValid = true;
        refGpu = gpu;
        refBytes = bytes;
        ++cases;
      }
    }
    Require(modelOk, "Wave C5: the bind slot matches the reference model over every 5-step sequence");
  }

  // 2) PicaUniformStreamReuseCache: exact byte compare over what was sent.
  {
    using Small = PicaUniformStreamReuseCache<64U, 2U>;
    const std::array<uint8_t, 96> a = block(1U);
    const std::array<uint8_t, 96> b = block(2U);
    const std::array<uint8_t, 96> c = block(3U);
    const std::array<uint8_t, 96> d = block(4U);
    Small cache{};
    Require(!cache.Find(7U, 96U, a, 48U, 256U).Found, "Wave C5: an empty stream reuse cache finds nothing");
    cache.Remember(7U, 0x4000U, 256U, 96U, a, 48U);
    {
      const auto hit = cache.Find(7U, 96U, a, 48U, 256U);
      Require(hit.Found && hit.Address == 0x4000U && hit.BoundSize == 256U,
              "Wave C5: an identical block of the same frame reuses the streamed address");
    }
    ++cases;

    // Every single-bit difference inside the sent prefix is a miss.
    bool bitOk = true;
    for (size_t byte = 0U; byte < 48U; ++byte) {
      for (uint32_t bit = 0U; bit < 8U; ++bit) {
        std::array<uint8_t, 96> changed = a;
        changed[byte] = static_cast<uint8_t>(changed[byte] ^ (1U << bit));
        bitOk = bitOk && !cache.Find(7U, 96U, changed, 48U, 256U).Found;
        ++cases;
      }
    }
    Require(bitOk, "Wave C5: any one-bit difference in the sent bytes is a miss (384 cases)");
    // Bytes past the sent prefix are not streamed and not compared.
    bool tailOk = true;
    for (size_t byte = 48U; byte < 96U; ++byte) {
      std::array<uint8_t, 96> changed = a;
      changed[byte] = static_cast<uint8_t>(changed[byte] ^ 0xFFU);
      const auto hit = cache.Find(7U, 96U, changed, 48U, 256U);
      tailOk = tailOk && hit.Found && hit.Address == 0x4000U;
      ++cases;
    }
    Require(tailOk, "Wave C5: bytes past the sent prefix do not take part in the compare");

    Require(!cache.Find(7U, 96U, a, 47U, 256U).Found && !cache.Find(7U, 96U, a, 49U, 256U).Found,
            "Wave C5: a different number of sent bytes is a miss");
    Require(!cache.Find(7U, 95U, a, 48U, 256U).Found && !cache.Find(7U, 97U, a, 48U, 256U).Found,
            "Wave C5: a different logical block size is a miss");
    Require(!cache.Find(7U, 96U, a, 48U, 257U).Found && !cache.Find(7U, 96U, a, 48U, 512U).Found &&
                cache.Find(7U, 96U, a, 48U, 255U).Found && cache.Find(7U, 96U, a, 48U, 1U).Found,
            "Wave C5: the streamed range must cover the range asked for");
    Require(!cache.Find(6U, 96U, a, 48U, 256U).Found && !cache.Find(8U, 96U, a, 48U, 256U).Found &&
                !cache.Find(7U + (1ULL << 32U), 96U, a, 48U, 256U).Found,
            "Wave C5: another frame never reuses the address (stream memory rolls over)");
    Require(!cache.Find(7U, 96U, a, 0U, 256U).Found, "Wave C5: nothing sent is never a hit");
    Require(!cache.Find(7U, 96U, std::span<const uint8_t>(a.data(), 40U), 48U, 256U).Found,
            "Wave C5: more sent bytes than the block has is a miss, not an overread");
    Require(!cache.Find(7U, 96U, a, 65U, 256U).Found, "Wave C5: a block past the way capacity is a miss");
    cases += 14U;

    // Refused Remember() calls keep nothing and evict nothing.
    cache.Remember(7U, 0x5000U, 256U, 96U, b, 65U);
    cache.Remember(7U, 0x5100U, 256U, 96U, b, 0U);
    cache.Remember(7U, 0x5200U, 32U, 96U, b, 48U);
    cache.Remember(7U, 0x5300U, 256U, 96U, std::span<const uint8_t>(b.data(), 40U), 48U);
    Require(!cache.Find(7U, 96U, b, 65U, 256U).Found && !cache.Find(7U, 96U, b, 48U, 32U).Found &&
                !cache.Find(7U, 96U, b, 48U, 256U).Found && !cache.Find(7U, 96U, b, 40U, 256U).Found &&
                cache.Find(7U, 96U, a, 48U, 256U).Found,
            "Wave C5: oversized, empty, short-range and overreading blocks are not kept");
    cases += 5U;

    // The cache owns its copy: the source can change or go away.
    {
      Small owned{};
      {
        std::vector<uint8_t> source(a.begin(), a.end());
        owned.Remember(7U, 0x6000U, 256U, 96U, source, 64U);
        source[5] = static_cast<uint8_t>(source[5] ^ 0x10U);
        Require(!owned.Find(7U, 96U, source, 64U, 256U).Found,
                "Wave C5: a source changed after it was streamed is a miss");
      }
      const auto hit = owned.Find(7U, 96U, a, 64U, 256U);
      Require(hit.Found && hit.Address == 0x6000U,
              "Wave C5: the owned copy outlives the source buffer");
      cases += 2U;
    }

    // Two ways: the way after the most recently used one is replaced.
    {
      Small lru{};
      lru.Remember(7U, 0x1000U, 256U, 96U, a, 48U);
      lru.Remember(7U, 0x1100U, 256U, 96U, b, 48U);
      Require(lru.Find(7U, 96U, a, 48U, 256U).Address == 0x1000U &&
                  lru.Find(7U, 96U, b, 48U, 256U).Address == 0x1100U,
              "Wave C5: two alternating blocks are both kept");
      lru.Remember(7U, 0x1200U, 256U, 96U, c, 48U);
      Require(!lru.Find(7U, 96U, a, 48U, 256U).Found && lru.Find(7U, 96U, b, 48U, 256U).Found &&
                  lru.Find(7U, 96U, c, 48U, 256U).Address == 0x1200U,
              "Wave C5: a third block replaces the least recently used way");
      Require(lru.Find(7U, 96U, b, 48U, 256U).Found, "Wave C5: a hit marks its way most recently used");
      lru.Remember(7U, 0x1300U, 256U, 96U, d, 48U);
      Require(lru.Find(7U, 96U, b, 48U, 256U).Found && lru.Find(7U, 96U, d, 48U, 256U).Found &&
                  !lru.Find(7U, 96U, c, 48U, 256U).Found,
              "Wave C5: the way that was just hit survives the next replacement");
      // Stream memory rolled over: the same addresses hold other bytes now.
      Require(!lru.Find(8U, 96U, b, 48U, 256U).Found && !lru.Find(8U, 96U, d, 48U, 256U).Found,
              "Wave C5: frame start, nothing of the last frame is reused");
      lru.Remember(8U, 0x1000U, 256U, 96U, c, 48U);
      lru.Remember(8U, 0x1100U, 256U, 96U, a, 48U);
      Require(lru.Find(8U, 96U, c, 48U, 256U).Address == 0x1000U &&
                  lru.Find(8U, 96U, a, 48U, 256U).Address == 0x1100U &&
                  !lru.Find(8U, 96U, b, 48U, 256U).Found && !lru.Find(8U, 96U, d, 48U, 256U).Found &&
                  !lru.Find(7U, 96U, b, 48U, 256U).Found && !lru.Find(7U, 96U, d, 48U, 256U).Found,
              "Wave C5: ways of an older frame are replaced first and never answer for the new frame");
      lru.Invalidate();
      Require(!lru.Find(8U, 96U, c, 48U, 256U).Found && !lru.Find(8U, 96U, a, 48U, 256U).Found,
              "Wave C5: Invalidate() forgets every way");
      cases += 7U;
    }

    // Other shapes: one way, eight ways, the default 1664-byte ways.
    {
      PicaUniformStreamReuseCache<16U, 1U> one{};
      one.Remember(1U, 0x100U, 256U, 16U, std::span<const uint8_t>(a.data(), 16U), 16U);
      one.Remember(1U, 0x200U, 256U, 16U, std::span<const uint8_t>(b.data(), 16U), 16U);
      Require(!one.Find(1U, 16U, std::span<const uint8_t>(a.data(), 16U), 16U, 256U).Found &&
                  one.Find(1U, 16U, std::span<const uint8_t>(b.data(), 16U), 16U, 256U).Address == 0x200U,
              "Wave C5: a one-way cache keeps the last block only");
      PicaUniformStreamReuseCache<64U, 8U> eight{};
      bool eightOk = true;
      for (uint8_t seed = 0U; seed < 8U; ++seed) {
        eight.Remember(1U, 0x1000U + seed * 0x100U, 256U, 96U, block(seed), 64U);
      }
      for (uint8_t seed = 0U; seed < 8U; ++seed) {
        eightOk = eightOk && eight.Find(1U, 96U, block(seed), 64U, 256U).Address == 0x1000U + seed * 0x100U;
      }
      Require(eightOk, "Wave C5: eight ways keep eight different blocks");
      auto big = std::make_unique<PicaUniformStreamReuseCache<>>();
      std::vector<uint8_t> large(1700U);
      for (size_t i = 0U; i < large.size(); ++i) {
        large[i] = static_cast<uint8_t>(i * 13U + 5U);
      }
      big->Remember(1U, 0x8000U, 1792U, 1664U, large, 1664U);
      Require(big->Find(1U, 1664U, large, 1664U, 1792U).Address == 0x8000U,
              "Wave C5: a full 1664-byte block fits a default way");
      large[1663] = static_cast<uint8_t>(large[1663] ^ 1U);
      Require(!big->Find(1U, 1664U, large, 1664U, 1792U).Found,
              "Wave C5: the last byte of a full way takes part in the compare");
      big->Remember(1U, 0x9000U, 1792U, 1700U, large, 1665U);
      Require(!big->Find(1U, 1700U, large, 1665U, 1792U).Found,
              "Wave C5: 1665 bytes do not fit a default way and are streamed every time");
      cases += 5U;
    }

    // Randomized run against a mock of the stream memory: a hit must name an
    // address that holds exactly the bytes of this draw, written this frame.
    {
      uint64_t rng = 0x243F6A8885A308D3ULL;
      const auto next = [&rng]() noexcept {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<uint32_t>(rng >> 33U);
      };
      Small fuzz{};
      std::map<std::pair<uint64_t, uint64_t>, std::vector<uint8_t>> written;
      uint64_t frame = 100U;
      uint64_t cursor = 0x10000U;
      uint64_t hits = 0U;
      uint64_t misses = 0U;
      bool exact = true;
      bool repeats = true;
      for (uint32_t step = 0U; step < 20000U; ++step) {
        const uint32_t op = next() % 64U;
        if (op == 0U) {
          // Next frame: the ring starts over at the same addresses.
          ++frame;
          cursor = 0x10000U;
          continue;
        }
        if (op == 1U) {
          fuzz.Invalidate();
          continue;
        }
        std::array<uint8_t, 96> bytes = block(static_cast<uint8_t>(next() % 5U));
        if ((next() & 3U) == 0U) {
          const size_t at = next() % 64U;
          bytes[at] = static_cast<uint8_t>(bytes[at] ^ (1U << (next() % 8U)));
        }
        const size_t send = (next() & 1U) != 0U ? 64U : 40U;
        const size_t blockBytes = (next() & 7U) == 0U ? 80U : 96U;
        const uint32_t size = 256U;
        const auto match = fuzz.Find(frame, blockBytes, bytes, send, size);
        if (match.Found) {
          ++hits;
          const auto it = written.find({frame, match.Address});
          exact = exact && it != written.end() && it->second.size() == send && match.BoundSize >= size &&
                  std::memcmp(it->second.data(), bytes.data(), send) == 0;
        } else {
          ++misses;
          written[{frame, cursor}] =
              std::vector<uint8_t>(bytes.begin(), bytes.begin() + static_cast<std::ptrdiff_t>(send));
          fuzz.Remember(frame, cursor, size, blockBytes, bytes, send);
          cursor += 256U;
        }
        repeats = repeats && fuzz.Find(frame, blockBytes, bytes, send, size).Found;
        ++cases;
      }
      Require(exact, "Wave C5: every reuse names an address holding exactly the sent bytes of this frame");
      Require(repeats, "Wave C5: an immediate repeat of a block always reuses it");
      Require(hits > 1000U && misses > 1000U, "Wave C5: the randomized run exercises hits and misses");
    }
  }

  // 3) Bind slot and stream reuse together, as RecordPicaDraw uses them.
  {
    PicaUniformStreamReuseCache<64U, 2U> cache{};
    PicaUniformBindSlot slot{};
    const std::array<uint8_t, 96> a = block(9U);
    const std::array<uint8_t, 96> b = block(10U);
    uint64_t cursor = 0x20000U;
    uint32_t streams = 0U;
    uint32_t binds = 0U;
    const auto draw = [&](uint64_t frame, const std::array<uint8_t, 96>& bytes) {
      uint64_t address = 0U;
      if (const auto hit = cache.Find(frame, 96U, bytes, 64U, 256U); hit.Found) {
        address = hit.Address;
      } else {
        address = cursor;
        cursor += 256U;
        ++streams;
        cache.Remember(frame, address, 256U, 96U, bytes, 64U);
      }
      if (slot.ShouldBind(address, 256U)) {
        ++binds;
      }
      return address;
    };
    const uint64_t first = draw(1U, a);
    Require(draw(1U, a) == first && draw(1U, a) == first && streams == 1U && binds == 1U,
            "Wave C5: three equal draws stream once and bind once");
    const uint64_t second = draw(1U, b);
    Require(second != first && draw(1U, b) == second && streams == 2U && binds == 2U,
            "Wave C5: a different block streams and binds once");
    Require(draw(1U, a) == first && streams == 2U && binds == 3U,
            "Wave C5: going back to an earlier block rebinds its address without streaming");
    slot.Invalidate(); // a UI / post / helper pass bound the slot
    Require(draw(1U, a) == first && streams == 2U && binds == 4U && draw(1U, a) == first && binds == 4U,
            "Wave C5: after a foreign bind the address is bound again, and nothing is streamed again");
    // Frame start: Deko3dDrawStateCache::Reset() and PicaResources::BeginFrame.
    slot = PicaUniformBindSlot{};
    cache.Invalidate();
    cursor = 0x20000U;
    Require(draw(2U, b) == first && streams == 3U && binds == 5U,
            "Wave C5: a new frame streams and binds again, even at a recycled address");
    Require(draw(2U, b) == first && streams == 3U && binds == 5U,
            "Wave C5: and reuses from there on");
    cases += 6U;
  }

  // 4) PicaConstantStreamCache: constant data streamed once per frame.
  {
    static_assert([] {
      PicaConstantStreamCache cache{};
      uint64_t gpu = 0U;
      if (cache.Find(1U, 256U, gpu)) {
        return false;
      }
      cache.Remember(1U, 0x9000U, 256U);
      return cache.Find(1U, 256U, gpu) && gpu == 0x9000U;
    }());
    PicaConstantStreamCache cache{};
    uint64_t gpu = 0xDEADU;
    Require(!cache.Find(3U, 256U, gpu) && gpu == 0xDEADU, "Wave C5: an empty constant stream entry is a miss");
    cache.Remember(3U, 0x9000U, 256U);
    Require(cache.Find(3U, 256U, gpu) && gpu == 0x9000U, "Wave C5: constant data is streamed once per frame");
    gpu = 0xDEADU;
    Require(!cache.Find(4U, 256U, gpu) && !cache.Find(2U, 256U, gpu) && gpu == 0xDEADU,
            "Wave C5: another frame never reuses a constant stream address");
    Require(!cache.Find(3U, 96U, gpu) && !cache.Find(3U, 257U, gpu) && gpu == 0xDEADU,
            "Wave C5: the size is part of the constant stream key");
    cache.Remember(4U, 0x9100U, 256U);
    Require(cache.Find(4U, 256U, gpu) && gpu == 0x9100U && !cache.Find(3U, 256U, gpu),
            "Wave C5: remembering replaces the entry");
    cache.Invalidate();
    gpu = 0xDEADU;
    Require(!cache.Find(4U, 256U, gpu) && gpu == 0xDEADU, "Wave C5: Invalidate() forgets the constant stream");
    cache = PicaConstantStreamCache{};
    Require(!cache.Find(0U, 0U, gpu), "Wave C5: a fresh entry does not answer for frame 0, size 0");
    cases += 7U;
  }
  std::printf("sm3dl_deko3d_backend_tests: Wave C5 uniform reuse: ok (%llu cases)\n",
              static_cast<unsigned long long>(cases));
}

int main() {
  TestWaveC5UniformReuse();
  TestWaveC4DrawStateElision();
  TestWaveC3DrawStateElision();
  TestMsaaPerfOptimizationsAndSafetyGuards();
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
  TestEarlySubmitAlignedAndAdaptive();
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
  // Fix 8.3: shared top+bottom target lower-screen pass after top present (fills=0)
  // must stay classified as a lower pass so World Map bottom-screen draws never re-arm MSAA.
  Require(Fast::Deko3d::IsPicaSharedTargetLowerScreenDraw(416U, 320.0F, false, false, false),
          "shared target <=320 viewport before top 3D draw is lower pass");
  Require(!Fast::Deko3d::IsPicaSharedTargetLowerScreenDraw(416U, 320.0F, false, true, false),
          "shared target <=320 viewport mid-top-3D pass before present is not lower pass");
  Require(Fast::Deko3d::IsPicaSharedTargetLowerScreenDraw(416U, 320.0F, false, true, true),
          "shared target <=320 viewport after top present (fills=0) is lower pass");
  Require(!Fast::Deko3d::IsPicaSharedTargetLowerScreenDraw(416U, 400.0F, false, true, true),
          "primary >320 viewport after top present is never lower pass");
  // Wave 2A: Black-Curtain HD Readiness Hold + independent post-FX DRS/depth-CAS.
  {
    using namespace Fast::Deko3d;
    // (a) Normal non-transition live gameplay NEVER blocks even with pending loads/uploads.
    CurtainHdReadinessTracker tracker;
    const auto liveDecision = tracker.Observe({
        .OpaqueBlackout = false,
        .UpperFadeActive = false,
        .PackActive = true,
        .HasPendingLoads = true,
        .HasPendingGpuUploads = true,
    });
    Require(!liveDecision.Active && !liveDecision.ResetBudget &&
                EffectiveCurtainHdSyncWaitMs(liveDecision.Active, kCurtainHdDrainCapUs) == 0U,
            "curtain HD readiness: normal live gameplay never blocks on async decodes");

    // (b) Genuine opaque blackout resets 200 ms transition cap; translucent fade alone
    //     and non-blackout visible frames after blackout ends disarm immediately (0 exit grace).
    const auto enterBlack = tracker.Observe({
        .OpaqueBlackout = true,
        .UpperFadeActive = true,
        .PackActive = true,
        .HasPendingLoads = true,
        .HasPendingGpuUploads = false,
    });
    Require(enterBlack.Active && enterBlack.ResetBudget && enterBlack.RemainingBudgetMs == 200.0 &&
                !enterBlack.ExitGraceFrame,
            "curtain HD readiness: fresh opaque blackout arms active hold and resets 200 ms cap");
    tracker.ConsumeMs(40.0);
    const auto stillBlack = tracker.Observe({
        .OpaqueBlackout = true,
        .UpperFadeActive = true,
        .PackActive = true,
        .HasPendingLoads = true,
        .HasPendingGpuUploads = true,
    });
    Require(stillBlack.Active && !stillBlack.ResetBudget && stillBlack.RemainingBudgetMs == 160.0,
            "curtain HD readiness: continuing opaque blackout keeps remaining budget without resetting");
    const auto translucentFadeOnly = tracker.Observe({
        .OpaqueBlackout = false,
        .UpperFadeActive = true,
        .PackActive = true,
        .HasPendingLoads = true,
        .HasPendingGpuUploads = true,
    });
    Require(!translucentFadeOnly.Active && !translucentFadeOnly.ExitGraceFrame &&
                translucentFadeOnly.RemainingBudgetMs == 0.0,
            "curtain HD readiness: translucent fade without opaque blackout disarms immediately");
    const auto exit1 = tracker.Observe({
        .OpaqueBlackout = false,
        .UpperFadeActive = false,
        .PackActive = true,
        .HasPendingLoads = true,
        .HasPendingGpuUploads = true,
    });
    Require(!exit1.Active && !exit1.ExitGraceFrame,
            "curtain HD readiness: first visible frame after blackout never blocks synchronously");

    // (c) Bounded 200 ms transition safety cap + 6 ms per-frame slice cap.
    const auto enter2 = tracker.Observe({.OpaqueBlackout = true, .PackActive = true, .HasPendingLoads = true});
    Require(enter2.Active && enter2.ResetBudget, "curtain HD readiness: next transition resets 200 ms budget");
    tracker.ConsumeMs(250.0);
    const auto capped = tracker.Observe({.OpaqueBlackout = true, .PackActive = true, .HasPendingLoads = true});
    Require(!capped.Active && capped.RemainingBudgetMs == 0.0,
            "curtain HD readiness: exhausting 200 ms cap stops blocking immediately");

    // Shared atomic budget helpers clamp cleanly, respect per-frame 6 ms slice, and gate on opaque blackout.
    ResetCurtainHdDrainBudget(kCurtainHdDrainCapUs);
    SetCurtainHdDrainActive(true);
    Require(CurtainHdDrainActive() && CurtainHdDrainRemainingUs() == kCurtainHdDrainCapUs &&
                EffectiveCurtainHdSyncWaitMs(true, CurtainHdDrainRemainingUs(), true, 0ULL) ==
                    kCurtainHdDrainPerFrameWaitCapMs &&
                EffectiveCurtainHdSyncWaitMs(true, CurtainHdDrainRemainingUs(), false, 0ULL) == 0U &&
                EffectiveCurtainHdSyncWaitMs(true, CurtainHdDrainRemainingUs(), true,
                                             kCurtainHdDrainPerFrameWaitCapNs - 1'000'000ULL) == 1U &&
                EffectiveCurtainHdSyncWaitMs(true, CurtainHdDrainRemainingUs(), true,
                                             kCurtainHdDrainPerFrameWaitCapNs) == 0U,
            "curtain HD readiness: wait slices cap at 6 ms/frame and return 0 ms when not opaque-black");
    Require(ConsumeCurtainHdDrainUs(197'000ULL) == 3'000ULL &&
                EffectiveCurtainHdSyncWaitMs(true, CurtainHdDrainRemainingUs(), true, 0ULL) == 3U &&
                ConsumeCurtainHdDrainUs(500'000ULL) == 0ULL &&
                EffectiveCurtainHdSyncWaitMs(true, CurtainHdDrainRemainingUs(), true, 0ULL) == 0U,
            "curtain HD readiness: ConsumeCurtainHdDrainUs deducts and clamps cleanly at 0");
    SetCurtainHdDrainActive(false);

    // Depth-CAS and DRS CAS attenuation work when Sharpening is On even with Color grading Off.
    const auto depthTune = ParsePicaPostTuning("cas=0.6 casfar=0.5 aodepth=0");
    auto sharpenNoGrade = BuildPicaScanoutPostParams(PicaScanoutUvParams{}, false, false, false, depthTune, true);
    EnablePicaScanoutPostDepthCas(sharpenNoGrade, depthTune);
    Require(sharpenNoGrade.Grade == 0.0F && sharpenNoGrade.CasFarFade == 0.5F,
            "EnablePicaScanoutPostDepthCas activates with Sharpening On and Color grading Off");
    ApplyPicaDrsCasAttenuation(sharpenNoGrade, 2.0F);
    Require(sharpenNoGrade.SharpenStrength < 0.6F && sharpenNoGrade.SharpenStrength > 0.0F,
            "ApplyPicaDrsCasAttenuation scales Sharpening even with Color grading Off");
    Require(sizeof(Fast::Deko3d::kScanoutPostFragmentDksh) <= 12288U,
            "kScanoutPostFragmentDksh stays strictly within 12,288 B Maxwell L1 I-cache limit");

    // Wave 2B: SecondaryLowerScreen >= latch, PiP corner scale cap + hysteresis,
    // mPostRepaint pre-repaint defer & offscreen target skip, sub-rect MSAA
    // resolve, MSAA cutout alphaToCoverage, and rebuilt DKSH audit.
    {
      // Dedicated 240x320 lower target (minimap): targetHeight == outputHeight == 320.
      Require(ShouldLatchPicaSecondaryLowerScreen(false, 320U, 320U) &&
                  ShouldLatchPicaSecondaryLowerScreen(false, 320U, 400U) &&
                  !ShouldLatchPicaSecondaryLowerScreen(true, 320U, 320U) &&
                  !ShouldLatchPicaSecondaryLowerScreen(false, 400U, 400U) &&
                  !ShouldLatchPicaSecondaryLowerScreen(false, 320U, 256U),
              "ShouldLatchPicaSecondaryLowerScreen must latch 240x320 dedicated lower targets (>=)");

      // Tiny corner PiP (< 0.25F height) caps at 1.5x; compact panel (< 0.45F) caps at 2.0x;
      // full map / centered overlay (>= 0.45F) restores full allocScale (4.5x).
      Require(std::fabs(ResolvePicaSecondaryLowerScale(4.5F, true, false, 0.20F, 0.0F, 1.0F) - 1.5F) < 0.001F &&
                  std::fabs(ResolvePicaSecondaryLowerScale(4.5F, true, false, 0.0F, 0.20F, 1.0F) - 1.5F) < 0.001F &&
                  std::fabs(ResolvePicaSecondaryLowerScale(4.5F, true, false, 0.35F, 0.0F, 1.0F) - 2.0F) < 0.001F &&
                  std::fabs(ResolvePicaSecondaryLowerScale(4.5F, true, true, 0.80F, 0.0F, 1.0F) - 4.5F) < 0.001F &&
                  std::fabs(ResolvePicaSecondaryLowerScale(1.0F, true, false, 0.20F, 0.0F, 1.0F) - 1.0F) < 0.001F,
              "ResolvePicaSecondaryLowerScale must cap tiny PiP minimap to 1.5x and restore allocScale for full map");

      // Hysteresis: non-presented execute steps (!present) keep recent PiP scale for <= 4 frames
      // without bouncing back to 2.0x; presenting a large overlay immediately restores allocScale.
      uint64_t lastPresentFrame = 0U;
      float frameMaxScale = 0.0F;
      float desired = 2.0F;
      UpdatePicaSecondaryDesiredScale(4.5F, true, false, 0.20F, 0.0F, 1.0F, 10U,
                                      lastPresentFrame, frameMaxScale, desired);
      Require(std::fabs(desired - 1.5F) < 0.001F && lastPresentFrame == 10U,
              "PiP corner present latches desired scale to 1.5x");
      for (uint64_t f = 11U; f <= 14U; ++f) {
        UpdatePicaSecondaryDesiredScale(4.5F, false, false, 0.0F, 0.0F, 1.0F, f,
                                        lastPresentFrame, frameMaxScale, desired);
        Require(std::fabs(desired - 1.5F) < 0.001F,
                "non-presented frames within hysteresis window must not bounce PiP scale to 2.0x");
      }
      UpdatePicaSecondaryDesiredScale(4.5F, false, false, 0.0F, 0.0F, 1.0F, 15U,
                                      lastPresentFrame, frameMaxScale, desired);
      Require(std::fabs(desired - 2.0F) < 0.001F,
              "after >4 hidden frames desired scale settles cleanly to hidden cap 2.0x");
      UpdatePicaSecondaryDesiredScale(4.5F, true, true, 0.75F, 0.0F, 1.0F, 16U,
                                      lastPresentFrame, frameMaxScale, desired);
      Require(std::fabs(desired - 4.5F) < 0.001F,
              "full map overlay immediately restores full allocScale");

      // Post-repaint: defer Pass #1 pre-repaint FXAA on primary top target and
      // never allocate/run FXAA on offscreen intermediate targets.
      Require(IsFullViewportPicaCopyRepaint(true, 1U, 0.0F, 0.0F, 240.0F, 400.0F, 240U, 400U) &&
                  !IsFullViewportPicaCopyRepaint(false, 1U, 0.0F, 0.0F, 240.0F, 400.0F, 240U, 400U) &&
                  !IsFullViewportPicaCopyRepaint(true, 2U, 0.0F, 0.0F, 240.0F, 400.0F, 240U, 400U) &&
                  !IsFullViewportPicaCopyRepaint(true, 1U, 0.0F, 0.0F, 120.0F, 200.0F, 240U, 400U),
              "IsFullViewportPicaCopyRepaint must match only single-texture fullscreen copy repaints");
      Require(ShouldDeferPicaPostPassUntilRepaint(true, false, 101U, 100U) &&
                  ShouldDeferPicaPostPassUntilRepaint(true, false, 102U, 100U) &&
                  !ShouldDeferPicaPostPassUntilRepaint(true, false, 103U, 100U) &&
                  !ShouldDeferPicaPostPassUntilRepaint(true, true, 101U, 100U) &&
                  !ShouldDeferPicaPostPassUntilRepaint(false, false, 101U, 100U),
              "ShouldDeferPicaPostPassUntilRepaint must defer Pass #1 pre-repaint FXAA only before repaint within window");
      Require(ShouldSkipOffscreenPicaPostPass(true, false, true, false) &&
                  ShouldSkipOffscreenPicaPostPass(true, false, false, true) &&
                  !ShouldSkipOffscreenPicaPostPass(true, true, true, true) &&
                  !ShouldSkipOffscreenPicaPostPass(false, false, true, true) &&
                  !ShouldSkipOffscreenPicaPostPass(true, false, false, false),
              "ShouldSkipOffscreenPicaPostPass must skip offscreen intermediate targets under mPostRepaint");

      // Sub-rect shader MSAA color resolve & cutout alpha-to-coverage guards.
      Require(ShouldUseSubRectShaderMsaaResolve(720U, 1280U, 1080U, 1920U, 4U) &&
                  !ShouldUseSubRectShaderMsaaResolve(1080U, 1920U, 1080U, 1920U, 4U) &&
                  !ShouldUseSubRectShaderMsaaResolve(720U, 1280U, 1080U, 1920U, 1U),
              "ShouldUseSubRectShaderMsaaResolve must trigger only when MSAA > 1 and DRS content < alloc");
      using Fast::Renderer3ds::PicaCompareFunction;
      Require(!ShouldEnablePicaMsaaAlphaToCoverage(2U, false, 0xFU, true, PicaCompareFunction::Greater, false, false, 0U) &&
                  !ShouldEnablePicaMsaaAlphaToCoverage(4U, false, 0xFU, true, PicaCompareFunction::Greater, false, false, 0U) &&
                  !ShouldEnablePicaMsaaAlphaToCoverage(4U, false, 0x7U, true, PicaCompareFunction::GreaterOrEqual, false, false, 0U) &&
                  !ShouldEnablePicaMsaaAlphaToCoverage(1U, false, 0xFU, true, PicaCompareFunction::Greater, false, false, 0U) &&
                  !ShouldEnablePicaMsaaAlphaToCoverage(4U, true, 0xFU, true, PicaCompareFunction::Greater, false, false, 0U) &&
                  !ShouldEnablePicaMsaaAlphaToCoverage(4U, false, 0xFU, false, PicaCompareFunction::Greater, false, false, 0U) &&
                  !ShouldEnablePicaMsaaAlphaToCoverage(4U, false, 0xFU, true, PicaCompareFunction::NotEqual, false, false, 0U) &&
                  !ShouldEnablePicaMsaaAlphaToCoverage(4U, false, 0xFU, true, PicaCompareFunction::Greater, true, false, 0U) &&
                  !ShouldEnablePicaMsaaAlphaToCoverage(4U, false, 0xFU, true, PicaCompareFunction::Greater, false, true, 0U) &&
                  !ShouldEnablePicaMsaaAlphaToCoverage(4U, false, 0xFU, true, PicaCompareFunction::Greater, false, false, 3U),
              "ShouldEnablePicaMsaaAlphaToCoverage must stay disabled so PICA non-blended alphaTest meshes with out.a < 1 never stipple or vanish");

      // Mid-frame MSAA depth/stencil coherence guard: non-UI depth-writing or
      // stencil draws must block premature 3D->2D MSAA exit splits while
      // explicit UI draws and depthless draws still split normally.
      using Fast::Deko3d::PicaDrawBlocksMsaaExitSplit;
      using Fast::Renderer3ds::PicaCompositionDomain;
      using Fast::Renderer3ds::PicaCompositionLayer;
      Require(PicaDrawBlocksMsaaExitSplit(true, false, 0xFU, true, false, false,
                                          PicaCompositionDomain::Unknown, PicaCompositionLayer::Unknown, 0U) &&
                  PicaDrawBlocksMsaaExitSplit(true, false, 0xFU, false, false, false,
                                              PicaCompositionDomain::Unknown, PicaCompositionLayer::Unknown, 0U) &&
                  PicaDrawBlocksMsaaExitSplit(true, false, 0xFU, false, true, false,
                                              PicaCompositionDomain::Unknown, PicaCompositionLayer::Unknown, 0U) &&
                  !PicaDrawBlocksMsaaExitSplit(true, false, 0xFU, false, false, true,
                                               PicaCompositionDomain::Unknown, PicaCompositionLayer::Unknown, 0U) &&
                  !PicaDrawBlocksMsaaExitSplit(false, false, 0xFU, true, false, false,
                                               PicaCompositionDomain::Unknown, PicaCompositionLayer::Unknown, 0U) &&
                  !PicaDrawBlocksMsaaExitSplit(true, false, 0xFU, true, false, false,
                                               PicaCompositionDomain::Ui, PicaCompositionLayer::Unknown, 0U) &&
                  !PicaDrawBlocksMsaaExitSplit(true, false, 0xFU, true, false, false,
                                               PicaCompositionDomain::Unknown, PicaCompositionLayer::Ui, 0U) &&
                  !PicaDrawBlocksMsaaExitSplit(true, false, 0xFU, true, false, false,
                                               PicaCompositionDomain::Unknown, PicaCompositionLayer::Unknown, 2U),
              "PicaDrawBlocksMsaaExitSplit blocks premature MSAA exit on non-UI depth/stencil draws while preserving UI splits");

      // Per-frame GPU ScaleForce xBRZ pixel/pass budget & horizontal band slicer.
      {
        using Fast::Deko3d::CanAdvanceProgressiveScaleForceBand;
        using Fast::Deko3d::ComputePicaScaleForceBandCount;
        using Fast::Deko3d::ComputePicaScaleForceBandRect;
        using Fast::Deko3d::PicaScaleForceFrameBudget;
        using Fast::Deko3d::kPicaScaleForceMaxPassesHandheld;
        using Fast::Deko3d::kPicaScaleForceMaxPixelsHandheld;
        using Fast::Deko3d::kPicaScaleForceMaxPixelsDocked;
        using Fast::Deko3d::kPicaScaleForceMaxPixelsBlackoutHandheld;
        using Fast::Deko3d::kPicaScaleForceMaxPixelsBlackoutDocked;

        // 1) Burst of 128x128 -> 512x512 (256 Kpx each) textures paces cleanly
        //    at 1 texture/frame handheld (256 Kpx) and 1 texture + smaller textures
        //    within 384 Kpx docked.
        PicaScaleForceFrameBudget hhBudget{};
        hhBudget.BeginFrame(/*docked=*/false, /*opaqueBlackout=*/false);
        const uint64_t tex512Px = 512ULL * 512ULL;
        const uint64_t tex256Px = 256ULL * 256ULL;
        Require(hhBudget.TryConsume(tex512Px) && !hhBudget.TryConsume(tex512Px) &&
                    !hhBudget.TryConsume(tex256Px) &&
                    hhBudget.UsedPasses() == 1U && hhBudget.UsedPixels() == kPicaScaleForceMaxPixelsHandheld,
                "handheld ScaleForce frame budget caps 512x512 bursts at 1 pass (256 Kpx) per live frame");
        PicaScaleForceFrameBudget dockedBudget{};
        dockedBudget.BeginFrame(/*docked=*/true, /*opaqueBlackout=*/false);
        Require(dockedBudget.TryConsume(tex512Px) && dockedBudget.TryConsume(tex256Px) &&
                    dockedBudget.TryConsume(tex256Px) && !dockedBudget.TryConsume(tex256Px) &&
                    dockedBudget.UsedPixels() == kPicaScaleForceMaxPixelsDocked,
                "docked ScaleForce budget stops cleanly at 384 Kpx per live frame");

        // 2) Small texture bursts (256x256 = 64 Kpx) cap cleanly at MaxPasses (4 handheld).
        hhBudget.BeginFrame(false, false);
        for (uint32_t i = 0U; i < kPicaScaleForceMaxPassesHandheld; ++i) {
          Require(hhBudget.TryConsume(tex256Px), "small ScaleForce passes fit within pass limit");
        }
        Require(!hhBudget.TryConsume(tex256Px) && hhBudget.UsedPasses() == kPicaScaleForceMaxPassesHandheld,
                "ScaleForce frame budget caps small-texture bursts by pass count");

        // 3) Dynamic atlas RecordPixels throttles additional static ScaleForce passes
        //    AND prevents a second progressive dynamic atlas from stacking in the same frame.
        hhBudget.BeginFrame(false, false);
        Require(CanAdvanceProgressiveScaleForceBand(hhBudget, 0U, tex512Px) &&
                    CanAdvanceProgressiveScaleForceBand(hhBudget, 16ULL * 1024ULL, tex512Px) &&
                    !CanAdvanceProgressiveScaleForceBand(hhBudget, 128ULL * 1024ULL, tex512Px),
                "progressive band advances on fresh frame (including <=64 Kpx animated tiles) but skips heavy dirty frames");
        hhBudget.RecordPixels(kPicaScaleForceMaxPixelsHandheld);
        Require(!hhBudget.CanConsume(tex256Px) && !hhBudget.TryConsume(tex256Px) &&
                    !CanAdvanceProgressiveScaleForceBand(hhBudget, 0U, tex512Px) &&
                    !CanAdvanceProgressiveScaleForceBand(hhBudget, 4ULL * 1024ULL, tex512Px),
                "dynamic atlas ScaleForce pixels block stacking of static passes and secondary progressive bands");

        // 4) Opaque blackout keeps safe bounded caps (512 Kpx docked, 256 Kpx handheld).
        PicaScaleForceFrameBudget blackoutHh{};
        blackoutHh.BeginFrame(false, true);
        Require(blackoutHh.MaxPixels() == kPicaScaleForceMaxPixelsBlackoutHandheld &&
                    blackoutHh.MaxPixels() == 256ULL * 1024ULL &&
                    blackoutHh.MaxPasses() > kPicaScaleForceMaxPassesHandheld,
                "handheld opaque blackout caps pixels at 256 Kpx while expanding pass limit");
        PicaScaleForceFrameBudget blackoutDocked{};
        blackoutDocked.BeginFrame(true, true);
        Require(blackoutDocked.MaxPixels() == kPicaScaleForceMaxPixelsBlackoutDocked &&
                    blackoutDocked.MaxPixels() == 512ULL * 1024ULL &&
                    blackoutDocked.MaxPixels() > kPicaScaleForceMaxPixelsDocked,
                "docked opaque blackout caps pixels at 512 Kpx (above 384 Kpx live cap)");

        // 5) Large single textures (2048x2048 and 4096x4096) slice into
        //    scale-aligned horizontal bands covering exact [0, dstH) within budget.
        const uint32_t hhBands = ComputePicaScaleForceBandCount(2048U, 2048U, 4U, kPicaScaleForceMaxPixelsHandheld);
        const uint32_t dockBands = ComputePicaScaleForceBandCount(2048U, 2048U, 4U, kPicaScaleForceMaxPixelsDocked);
        const uint32_t hh4kBands = ComputePicaScaleForceBandCount(4096U, 4096U, 4U, kPicaScaleForceMaxPixelsHandheld);
        const uint32_t smallBands = ComputePicaScaleForceBandCount(512U, 512U, 4U, kPicaScaleForceMaxPixelsHandheld);
        Require(hhBands == 16U && dockBands == 11U && hh4kBands == 64U && smallBands == 1U,
                "ComputePicaScaleForceBandCount slices 2048x2048 into 16/11 bands, 4096x4096 into 64 bands, and keeps <=512x512 single-pass");
        uint32_t coveredY = 0U;
        for (uint32_t b = 0U; b < hhBands; ++b) {
          const auto rect = ComputePicaScaleForceBandRect(2048U, 2048U, 4U, b, hhBands);
          Require(rect.X == 0U && rect.W == 2048U && rect.Y == coveredY && rect.H > 0U &&
                      (rect.Y % 4U) == 0U && (rect.H % 4U) == 0U &&
                      rect.Pixels() <= kPicaScaleForceMaxPixelsHandheld,
                  "each handheld ScaleForce band is contiguous, scale-aligned, and within 256 Kpx budget");
          coveredY += rect.H;
        }
        Require(coveredY == 2048U, "ScaleForce bands cover exact full target height");
      }

      // DKSH binary header verification (magic, 0 scratch, GPR/size limits).
      auto checkDksh = [](const uint8_t* data, size_t size, size_t maxBytes, uint32_t maxGprs, const char* name) {
        Require(size >= 128U && size <= maxBytes, name);
        Require(data[0] == 'D' && data[1] == 'K' && data[2] == 'S' && data[3] == 'H', name);
        uint32_t progOff = 0U;
        std::memcpy(&progOff, data + 0x1CU, sizeof(progOff));
        Require(progOff + 0x20U <= size, name);
        uint32_t numGprs = 0U, scratchLo = 0U, scratchHi = 0U;
        std::memcpy(&numGprs, data + progOff + 0x10U, sizeof(numGprs));
        std::memcpy(&scratchLo, data + progOff + 0x18U, sizeof(scratchLo));
        std::memcpy(&scratchHi, data + progOff + 0x1CU, sizeof(scratchHi));
        Require(numGprs <= maxGprs && scratchLo == 0U && scratchHi == 0U, name);
      };
      checkDksh(Fast::Deko3d::kScanoutPostFragmentDksh, sizeof(Fast::Deko3d::kScanoutPostFragmentDksh),
                12288U, 48U, "kScanoutPostFragmentDksh limits");
      checkDksh(Fast::Deko3d::kScanoutAoMsaaFragmentDksh, sizeof(Fast::Deko3d::kScanoutAoMsaaFragmentDksh),
                12288U, 48U, "kScanoutAoMsaaFragmentDksh limits");
      checkDksh(Fast::Deko3d::kScanoutPostMsaaFragmentDksh, sizeof(Fast::Deko3d::kScanoutPostMsaaFragmentDksh),
                12288U, 48U, "kScanoutPostMsaaFragmentDksh limits");
      checkDksh(Fast::Deko3d::kScanoutPostMsaaLeanFragmentDksh, sizeof(Fast::Deko3d::kScanoutPostMsaaLeanFragmentDksh),
                6144U, 28U, "kScanoutPostMsaaLeanFragmentDksh limits");
      checkDksh(Fast::Deko3d::kScanoutBloomDownMsaaFragmentDksh,
                sizeof(Fast::Deko3d::kScanoutBloomDownMsaaFragmentDksh),
                8192U, 32U, "kScanoutBloomDownMsaaFragmentDksh limits");
      checkDksh(Fast::Deko3d::kScanoutColorResolveFragmentDksh, sizeof(Fast::Deko3d::kScanoutColorResolveFragmentDksh),
                4096U, 32U, "kScanoutColorResolveFragmentDksh limits");
      checkDksh(Fast::Deko3d::kScanoutSmaaEdgeFragmentDksh, sizeof(Fast::Deko3d::kScanoutSmaaEdgeFragmentDksh),
                12288U, 48U, "kScanoutSmaaEdgeFragmentDksh limits");
      checkDksh(Fast::Deko3d::kScanoutSmaaWeightFragmentDksh, sizeof(Fast::Deko3d::kScanoutSmaaWeightFragmentDksh),
                12288U, 48U, "kScanoutSmaaWeightFragmentDksh limits");
      checkDksh(Fast::Deko3d::kScanoutSmaaBlendFragmentDksh, sizeof(Fast::Deko3d::kScanoutSmaaBlendFragmentDksh),
                12288U, 48U, "kScanoutSmaaBlendFragmentDksh limits");
      checkDksh(Fast::Deko3d::kScanoutXbrzFreescaleFragmentDksh, sizeof(Fast::Deko3d::kScanoutXbrzFreescaleFragmentDksh),
                65536U, 96U, "kScanoutXbrzFreescaleFragmentDksh limits");
      checkDksh(Fast::Deko3d::kScanoutArtUpscaleFragmentDksh, sizeof(Fast::Deko3d::kScanoutArtUpscaleFragmentDksh),
                16384U, 64U, "kScanoutArtUpscaleFragmentDksh limits");

      // Wave 3 Part A: PlanPicaBlockCompressedMips & IsBlockCompressed4x4DkFormat GOB-height guard.
      {
        std::array<PicaMipPlan, kMaxPicaMipLevels> bcMips{};
        const uint32_t bc1Total = PlanPicaBlockCompressedMips(1024U, 1024U, 11U, 8U, 256U, bcMips);
        Require(bc1Total > 0U && bcMips[0].Width == 1024U && bcMips[0].Bytes == 524288U &&
                    bcMips[9].Width == 2U && bcMips[9].Height == 2U && bcMips[9].Bytes == 8U &&
                    (bcMips[9].Offset % 256U) == 0U &&
                    bcMips[10].Width == 1U && bcMips[10].Height == 1U && bcMips[10].Bytes == 8U &&
                    (bcMips[10].Offset % 256U) == 0U,
                "PlanPicaBlockCompressedMips BC1 1024x1024 full chain down to 2x2 and 1x1 tails");
        const uint32_t bc3Total = PlanPicaBlockCompressedMips(512U, 256U, 10U, 16U, 256U, bcMips);
        Require(bc3Total > 0U && bcMips[0].Bytes == 131072U && bcMips[9].Width == 1U &&
                    bcMips[9].Height == 1U && bcMips[9].Bytes == 16U,
                "PlanPicaBlockCompressedMips BC3 512x256 full chain");
        Require(PlanPicaBlockCompressedMips(256U, 256U, 1U, 4U, 256U, bcMips) == 0U &&
                    PlanPicaBlockCompressedMips(0U, 256U, 1U, 8U, 256U, bcMips) == 0U,
                "PlanPicaBlockCompressedMips rejects invalid block bytes and zero dimensions");

        Require(IsBlockCompressed4x4DkFormat(kDkImageFormatRgbEtc2) &&
                    IsBlockCompressed4x4DkFormat(kDkImageFormatRgbBc1) &&
                    IsBlockCompressed4x4DkFormat(kDkImageFormatRgbaBc1) &&
                    IsBlockCompressed4x4DkFormat(kDkImageFormatRgbaBc3) &&
                    IsBlockCompressed4x4DkFormat(kDkImageFormatRgbaBc7Unorm) &&
                    !IsBlockCompressed4x4DkFormat(28U) && !IsBlockCompressed4x4DkFormat(1U) &&
                    !IsBlockCompressed4x4DkFormat(13U),
                "IsBlockCompressed4x4DkFormat covers ETC2/BC1/BC3/BC7 and rejects unpacked formats");
        // Verify GOB-height bug window on block rows 6..8 (texel heights 24..32 for 4x4 BC/ETC2).
        for (uint32_t h = 24U; h <= 32U; ++h) {
          const uint32_t blkRows = (h + 3U) / 4U;
          Require(blkRows >= 6U && blkRows <= 8U &&
                      PicaDekoTileHeightShift(blkRows) != PicaDekoDefaultTileHeightShift(blkRows),
                  "BC/ETC2 block-row GOB-height guard catches heights 24..32");
        }
      }

      // Wave 3 Part B + Wave 4A: CanUseFusedMsaa2xPostPass predicate (EdgeAA + direct MSAA Bloom)
      // + non-overlapping Post10 UBO packing helpers.
      {
        // Eligible: 2x MSAA, dirty color, post shader, EdgeAA + Bloom/GI + AO + casfar all active.
        Require(CanUseFusedMsaa2xPostPass(2U, true, true, true, false, true, true, true, true,
                                          true, true, true, 2U, true, false, false, true, true),
                "CanUseFusedMsaa2xPostPass allows 2x MSAA + EdgeAA + Bloom/GI + grade/CAS/AO/casfar");
        // Eligible: 2x MSAA + EdgeAA without bloom (even without bloom MSAA shader).
        Require(CanUseFusedMsaa2xPostPass(2U, true, true, true, false, true, false, true, true,
                                          true, true, true, 2U, true, false, false, true, false),
                "CanUseFusedMsaa2xPostPass allows 2x MSAA + wantEdgeAa without bloom");
        // Eligible: 2x MSAA + Bloom/GI with bloom MSAA shader and without depth.
        Require(CanUseFusedMsaa2xPostPass(2U, true, true, true, false, true, true, false, true,
                                          false, false, false, 1U, false, true, true, false, true),
                "CanUseFusedMsaa2xPostPass allows 2x MSAA + needBloomImage when bloom MSAA shader ready");
        // Eligible when neither AO nor depth-CAS nor bloom is needed.
        Require(CanUseFusedMsaa2xPostPass(2U, true, true, true, false, true, false, false, true,
                                          false, false, false, 1U, false, true, true, false, false),
                "CanUseFusedMsaa2xPostPass allows 2x MSAA grade/CAS without depth or bloom");
        // Rejected cases:
        Require(!CanUseFusedMsaa2xPostPass(4U, true, true, true, false, true, true, true, true,
                                           false, false, false, 4U, true, false, false, true, true),
                "CanUseFusedMsaa2xPostPass rejects 4x MSAA");
        Require(!CanUseFusedMsaa2xPostPass(1U, true, true, true, false, true, false, false, true,
                                           false, false, false, 1U, false, false, false, true, true),
                "CanUseFusedMsaa2xPostPass rejects 1x non-MSAA");
        Require(!CanUseFusedMsaa2xPostPass(2U, true, true, false, false, true, false, false, true,
                                           false, false, false, 2U, true, false, false, true, true),
                "CanUseFusedMsaa2xPostPass rejects clean MsaaColorDirty=false");
        Require(!CanUseFusedMsaa2xPostPass(2U, true, true, true, true, true, false, false, true,
                                           false, false, false, 2U, true, false, false, true, true),
                "CanUseFusedMsaa2xPostPass rejects PostArmedByComposite");
        Require(!CanUseFusedMsaa2xPostPass(2U, true, true, true, false, true, true, false, true,
                                           false, false, false, 2U, true, false, false, true, false),
                "CanUseFusedMsaa2xPostPass rejects needBloomImage when bloom MSAA shader is missing");
        Require(!CanUseFusedMsaa2xPostPass(2U, true, true, true, false, true, false, true, false,
                                           false, false, false, 2U, true, false, false, true, true),
                "CanUseFusedMsaa2xPostPass rejects missing PostMsaa shader");
        Require(!CanUseFusedMsaa2xPostPass(2U, true, true, true, false, true, false, false, true,
                                           true, false, true, 2U, true, true, false, true, true),
                "CanUseFusedMsaa2xPostPass rejects compressed MsaaHwCompressed depth");
        Require(!CanUseFusedMsaa2xPostPass(2U, true, true, true, false, true, false, false, true,
                                           true, false, true, 2U, true, false, true, true, true),
                "CanUseFusedMsaa2xPostPass rejects PendingMsaaClear depth");
        Require(!CanUseFusedMsaa2xPostPass(2U, true, true, true, false, true, false, false, true,
                                           true, false, true, 2U, true, false, false, false, true),
                "CanUseFusedMsaa2xPostPass rejects missing AoMsaa shader when wantAo");
        Require(!CanUseFusedMsaa2xPostPass(2U, true, true, true, false, true, false, false, true,
                                           false, true, true, 1U, false, false, false, false, true),
                "CanUseFusedMsaa2xPostPass rejects 1x depth when wantDepthCas");

        // Wave 11B: Deep 2x MSAA fast path (identity-grade bypass, 9-GPR resolve+grade shader, active scissor)
        const PicaPostTuning neutralIdentity = ParsePicaPostTuning("look=neutral vib=0.0 cas=0.0");
        Require(!IsPicaPostGradeNonIdentity(neutralIdentity, /*bloomMode=*/true),
                "IsPicaPostGradeNonIdentity returns false for neutral identity grade with bloom lift=1.0");
        Require(IsPicaPostGradeNonIdentity(neutralIdentity, /*bloomMode=*/false),
                "IsPicaPostGradeNonIdentity returns true when bloom=false implies 1.15 mid-tone lift");
        const PicaPostTuning neutralVib = ParsePicaPostTuning("look=neutral vib=0.15 cas=0.0");
        Require(IsPicaPostGradeNonIdentity(neutralVib, /*bloomMode=*/true),
                "IsPicaPostGradeNonIdentity detects non-zero vibrance");
        const PicaPostTuning neutralLr = ParsePicaPostTuning("look=neutral vib=0.0 lr=0.5");
        Require(IsPicaPostGradeNonIdentity(neutralLr, /*bloomMode=*/true),
                "IsPicaPostGradeNonIdentity detects active Lightroom strength when bloom=true");

        Require(CanUseFastMsaa2xResolveGradePass(true, true, false, false, false, false, false, false, true),
                "CanUseFastMsaa2xResolveGradePass selects lean 9-GPR shader for 2x MSAA grade-only");
        Require(!CanUseFastMsaa2xResolveGradePass(true, true, true, false, false, false, false, false, true),
                "CanUseFastMsaa2xResolveGradePass rejects CAS sharpen");
        Require(!CanUseFastMsaa2xResolveGradePass(true, true, false, true, false, false, false, false, true),
                "CanUseFastMsaa2xResolveGradePass rejects Bloom/GI");
        Require(!CanUseFastMsaa2xResolveGradePass(true, true, false, false, true, false, false, false, true),
                "CanUseFastMsaa2xResolveGradePass rejects AO");
        Require(!CanUseFastMsaa2xResolveGradePass(true, true, false, false, false, true, false, false, true),
                "CanUseFastMsaa2xResolveGradePass rejects EdgeAA");
        Require(!CanUseFastMsaa2xResolveGradePass(true, true, false, false, false, false, false, true, true),
                "CanUseFastMsaa2xResolveGradePass rejects Lightroom");
        Require(!CanUseFastMsaa2xResolveGradePass(true, true, false, false, false, false, false, false, false),
                "CanUseFastMsaa2xResolveGradePass rejects missing fast shader");

        // Wave 15A: Lean 100%-SM-occupancy 2x MSAA Bloom+CAS+Grade post shader selector.
        {
          const PicaScanoutUvParams uv{};
          const PicaPostTuning sm3dlLike = ParsePicaPostTuning("look=neutral vib=0.18 cas=0.35 bloom=0.25 gi=0.20 lr=0.0");
          const PicaScanoutPostParams sm3dlParams =
              BuildPicaScanoutPostParams(uv, /*fxaa=*/false, /*grade=*/true, /*bloom=*/true, sm3dlLike, /*sharpen=*/true);
          Require(CanUseLeanMsaa2xPostPass(sm3dlParams, 2U, true),
                  "CanUseLeanMsaa2xPostPass selects lean shader for 2x MSAA Bloom+CAS+Grade config");

          const PicaScanoutPostParams casOnly =
              BuildPicaScanoutPostParams(uv, false, false, false, sm3dlLike, true);
          Require(CanUseLeanMsaa2xPostPass(casOnly, 2U, true),
                  "CanUseLeanMsaa2xPostPass selects lean shader for 2x MSAA CAS-only config");

          const PicaScanoutPostParams bloomOnly =
              BuildPicaScanoutPostParams(uv, false, false, true, sm3dlLike, false);
          Require(CanUseLeanMsaa2xPostPass(bloomOnly, 2U, true),
                  "CanUseLeanMsaa2xPostPass selects lean shader for 2x MSAA Bloom+GI-only config");

          PicaScanoutPostParams giContrastOnly{};
          giContrastOnly.GiContrast = 0.25F;
          Require(CanUseLeanMsaa2xPostPass(giContrastOnly, 2U, true),
                  "CanUseLeanMsaa2xPostPass selects lean shader for 2x MSAA Glamayre GI contrast config");

          const PicaScanoutPostParams gradeOnly =
              BuildPicaScanoutPostParams(uv, false, true, false, sm3dlLike, false);
          Require(!CanUseLeanMsaa2xPostPass(gradeOnly, 2U, true),
                  "CanUseLeanMsaa2xPostPass defers Grade-only 2x MSAA to 9-GPR CanUseFastMsaa2xResolveGradePass");

          PicaScanoutPostParams withAo = sm3dlParams;
          withAo.AoStrength = 0.40F;
          Require(!CanUseLeanMsaa2xPostPass(withAo, 2U, true),
                  "CanUseLeanMsaa2xPostPass rejects active AO strength");

          PicaScanoutPostParams withAoShine = sm3dlParams;
          withAoShine.AoShine = 0.25F;
          Require(!CanUseLeanMsaa2xPostPass(withAoShine, 2U, true),
                  "CanUseLeanMsaa2xPostPass rejects active AO convex shine");

          PicaScanoutPostParams withEdgeAa = sm3dlParams;
          withEdgeAa.EdgeAa = 0.75F;
          Require(!CanUseLeanMsaa2xPostPass(withEdgeAa, 2U, true),
                  "CanUseLeanMsaa2xPostPass rejects active EdgeAA");

          PicaScanoutPostParams withLightroom = sm3dlParams;
          withLightroom.Lightroom = 1.0F;
          Require(!CanUseLeanMsaa2xPostPass(withLightroom, 2U, true),
                  "CanUseLeanMsaa2xPostPass rejects active Lightroom");

          PicaScanoutPostParams withCasFar = sm3dlParams;
          withCasFar.CasFarFade = 0.50F;
          Require(!CanUseLeanMsaa2xPostPass(withCasFar, 2U, true),
                  "CanUseLeanMsaa2xPostPass rejects active casFar depth attenuation");

          PicaScanoutPostParams withDebug = sm3dlParams;
          withDebug.AoDebug = 1.0F;
          Require(!CanUseLeanMsaa2xPostPass(withDebug, 2U, true),
                  "CanUseLeanMsaa2xPostPass rejects active debug view");

          Require(!CanUseLeanMsaa2xPostPass(sm3dlParams, 1U, true) &&
                      !CanUseLeanMsaa2xPostPass(sm3dlParams, 4U, true) &&
                      !CanUseLeanMsaa2xPostPass(sm3dlParams, 8U, true),
                  "CanUseLeanMsaa2xPostPass rejects non-2x MSAA sample counts");

          Require(!CanUseLeanMsaa2xPostPass(sm3dlParams, 2U, false),
                  "CanUseLeanMsaa2xPostPass rejects missing lean shader");
        }

        const PicaRect paddedVis{0, 48, 720, 1280};
        const PicaRect trimmed = PlanPicaPostPassScissor(768U, 1331U, true, paddedVis);
        Require(trimmed == paddedVis,
                "PlanPicaPostPassScissor trims padded 256x416 post pass to PrimaryTransferRect");
        const PicaRect fallback = PlanPicaPostPassScissor(768U, 1331U, false, paddedVis);
        Require(fallback == PicaRect{0, 0, 768, 1331},
                "PlanPicaPostPassScissor falls back to full content extent when PrimaryTransferRect is unset");
        const PicaRect oobRect{0, 100, 768, 1300};
        const PicaRect oobFallback = PlanPicaPostPassScissor(768U, 1331U, true, oobRect);
        Require(oobFallback == PicaRect{0, 0, 768, 1331},
                "PlanPicaPostPassScissor rejects out-of-bounds PrimaryTransferRect");

        PicaAoPassParams aoParams{};
        ConfigurePicaAoPassParamsForMsaa(aoParams, 1080U, 1920U, 6.0F, 6.5F);
        Require(aoParams.AoStepU == 6.0F && aoParams.AoStepV == 6.5F &&
                    aoParams.Reserved2 == 1079.0F && aoParams.Reserved3 == 1919.0F,
                "ConfigurePicaAoPassParamsForMsaa packs pixel radius and maxCoord");

        // Post10[0..1] (EdgeAa, FxaaSubpix) and Post10[2..3] (MsaaMaxCoord) must coexist without overlap.
        const PicaPostTuning edgeTuning = ParsePicaPostTuning("edgeaa=0.85 msaa_edgeaa=1");
        PicaScanoutPostParams postParams{};
        EnablePicaScanoutPostEdgeAa(postParams, edgeTuning, 2U);
        SetPicaScanoutPostMsaaMaxCoord(postParams, 1080U, 1920U);
        Require(std::fabs(postParams.EdgeAa - 0.85F) < 1e-6F &&
                    std::fabs(postParams.FxaaSubpix - 0.15F) < 1e-6F &&
                    postParams.ReservedPost10Z == 1079.0F && postParams.ReservedPost10W == 1919.0F,
                "Post10[0..1] (EdgeAa/Subpix) and Post10[2..3] (MsaaMaxCoord) coexist without clobbering");

        PicaScanoutPostParams postParamsRev{};
        SetPicaScanoutPostMsaaMaxCoord(postParamsRev, 1152U, 1997U);
        EnablePicaScanoutPostEdgeAa(postParamsRev, edgeTuning, 2U);
        Require(std::fabs(postParamsRev.EdgeAa - 0.85F) < 1e-6F &&
                    std::fabs(postParamsRev.FxaaSubpix - 0.15F) < 1e-6F &&
                    postParamsRev.ReservedPost10Z == 1151.0F && postParamsRev.ReservedPost10W == 1996.0F,
                "Post10[0..1] and Post10[2..3] coexist cleanly regardless of setter call order");
      }

      // Wave 3B: Clean-room analytical SMAA 1x config, activation, zero-allocation, and trapezoid math.
      {
        // 1. config/fxaa parsing (100% backwards-compatible 0/1 + default/auto + 2/smaa).
        Require(ParseDeko3dPostAaConfig(false, "") == kDeko3dPostAaModeFxaa &&
                    ParseDeko3dPostAaConfig(true, "") == kDeko3dPostAaModeFxaa &&
                    ParseDeko3dPostAaConfig(true, "default\n") == kDeko3dPostAaModeFxaa &&
                    ParseDeko3dPostAaConfig(true, " AUTO ") == kDeko3dPostAaModeFxaa &&
                    ParseDeko3dPostAaConfig(true, "1\n") == kDeko3dPostAaModeFxaa &&
                    ParseDeko3dPostAaConfig(true, " fxaa \r\n") == kDeko3dPostAaModeFxaa &&
                    ParseDeko3dPostAaConfig(true, "0") == kDeko3dPostAaModeOff &&
                    ParseDeko3dPostAaConfig(true, "OFF") == kDeko3dPostAaModeOff &&
                    ParseDeko3dPostAaConfig(true, "2") == kDeko3dPostAaModeSmaa &&
                    ParseDeko3dPostAaConfig(true, " smaa \n") == kDeko3dPostAaModeSmaa &&
                    ParseDeko3dPostAaConfig(true, "SMAA1x") == kDeko3dPostAaModeSmaa,
                "ParseDeko3dPostAaConfig parses absent/default/0/1/2/fxaa/smaa cleanly");

        // 2. EffectiveDeko3dPostAaMode live override precedence & atomic state.
        Require(EffectiveDeko3dPostAaMode(kDeko3dPostAaModeSmaa, kDeko3dLivePostAaOverrideUnset, false) ==
                    kDeko3dPostAaModeSmaa,
                "untouched live post-AA override preserves boot SMAA mode");
        Require(EffectiveDeko3dPostAaMode(kDeko3dPostAaModeOff, kDeko3dLivePostAaOverrideUseTitleDefault, false) ==
                    kDeko3dPostAaModeFxaa &&
                    EffectiveDeko3dPostAaMode(kDeko3dPostAaModeSmaa, kDeko3dLivePostAaOverrideUseTitleDefault, true,
                                              kDeko3dPostAaModeSmaa) == kDeko3dPostAaModeSmaa,
                "kDeko3dLivePostAaOverrideUseTitleDefault restores title shipping post-AA default immediately");
        Require(EffectiveDeko3dPostAaMode(kDeko3dPostAaModeSmaa, kDeko3dLivePostAaOverrideUnset, true) ==
                    kDeko3dPostAaModeOff &&
                    EffectiveDeko3dPostAaMode(kDeko3dPostAaModeOff, kDeko3dLivePostAaOverrideUnset, true) ==
                        kDeko3dPostAaModeFxaa,
                "A/B kFxaa toggle flips boot mode cleanly when live override is unset");
        Require(EffectiveDeko3dPostAaMode(kDeko3dPostAaModeFxaa, kDeko3dPostAaModeSmaa, true) ==
                    kDeko3dPostAaModeSmaa &&
                    EffectiveDeko3dPostAaMode(kDeko3dPostAaModeSmaa, kDeko3dPostAaModeOff, false) ==
                        kDeko3dPostAaModeOff &&
                    EffectiveDeko3dPostAaMode(kDeko3dPostAaModeOff, kDeko3dPostAaModeFxaa, false) ==
                        kDeko3dPostAaModeFxaa,
                "explicit live post-AA override supersedes boot config and A/B cycle immediately");
        Require(LiveDeko3dPostAaModeOverride() == kDeko3dLivePostAaOverrideUnset,
                "LiveDeko3dPostAaModeOverride defaults to unset");
        SetLiveDeko3dPostAaModeOverride(kDeko3dPostAaModeSmaa);
        Require(LiveDeko3dPostAaModeOverride() == kDeko3dPostAaModeSmaa,
                "SetLiveDeko3dPostAaModeOverride stores live SMAA mode");
        SetLiveDeko3dPostAaModeOverride(kDeko3dLivePostAaOverrideUnset);

        // 3. SMAA activation and zero-allocation predicates (0 B VRAM when Off / FXAA / 2x MSAA / 4x MSAA).
        Require(ShouldUsePicaSmaa(true, 1U, false, true) &&
                    ShouldAllocatePicaSmaaTargets(true, 1U, false, true),
                "SMAA activates and allocates strictly for 1x non-blackout targets when SMAA is active");
        Require(!ShouldUsePicaSmaa(false, 1U, false, true) &&
                    !ShouldAllocatePicaSmaaTargets(false, 1U, false, true),
                "SMAA stays inactive with zero target allocation when Off or FXAA");
        Require(!ShouldUsePicaSmaa(true, 2U, false, true) &&
                    !ShouldUsePicaSmaa(true, 4U, false, true) &&
                    !ShouldAllocatePicaSmaaTargets(true, 2U, false, true) &&
                    !ShouldAllocatePicaSmaaTargets(true, 4U, false, true),
                "SMAA stays inactive with zero target allocation under 2x/4x hardware MSAA");
        Require(!ShouldUsePicaSmaa(true, 1U, true, true) &&
                    !ShouldUsePicaSmaa(true, 1U, false, false),
                "SMAA skips blackout frames and missing shaders cleanly");

        // 4. UBO packing for DRS sub-rect clamping.
        const PicaScanoutUvParams drsUv = PlanPicaScanoutUv(true, 720U, 1280U, 1080U, 1920U);
        const PicaSmaaPassParams smaaUbo = BuildPicaSmaaPassParams(drsUv, 720U, 1280U);
        Require(smaaUbo.MaxCoordX == 719.0F && smaaUbo.MaxCoordY == 1279.0F &&
                    smaaUbo.MaxSearchSteps == 12.0F &&
                    std::fabs(smaaUbo.EdgeThreshold - 0.08F) < 1e-6F &&
                    std::fabs(smaaUbo.Uv.MaxU - drsUv.MaxU) < 1e-6F &&
                    std::fabs(smaaUbo.Uv.MaxV - drsUv.MaxV) < 1e-6F,
                "BuildPicaSmaaPassParams packs exact DRS maxCoord, search radius, and UV clamp");

        // 5. Analytical subpixel trapezoid weight invariants (Flat, L-shape, Z-step, U-shape, symmetries).
        // Flat (0 crossings): zero blur everywhere.
        for (int i = 0; i < 6; ++i) {
          const auto flat = EvaluatePicaSmaaTrapezoidWeights(static_cast<float>(i), static_cast<float>(5 - i), 0, 0);
          Require(flat.PosSide == 0.0F && flat.NegSide == 0.0F,
                  "SMAA analytical trapezoid produces exact zero weight on flat edges");
        }
        // L-shape (left crossing only, L=4): linear ramp on near half, exact 0 on far half.
        {
          const auto l0 = EvaluatePicaSmaaTrapezoidWeights(0.0F, 3.0F, 1, 0);
          const auto l1 = EvaluatePicaSmaaTrapezoidWeights(1.0F, 2.0F, 1, 0);
          const auto l2 = EvaluatePicaSmaaTrapezoidWeights(2.0F, 1.0F, 1, 0);
          const auto l3 = EvaluatePicaSmaaTrapezoidWeights(3.0F, 0.0F, 1, 0);
          Require(std::fabs(l0.PosSide - 0.375F) < 1e-6F && l0.NegSide == 0.0F &&
                      std::fabs(l1.PosSide - 0.125F) < 1e-6F && l1.NegSide == 0.0F &&
                      l2.PosSide == 0.0F && l2.NegSide == 0.0F &&
                      l3.PosSide == 0.0F && l3.NegSide == 0.0F,
                  "SMAA L-shape ramps linearly from crossing corner to midpoint and stays 0 on far half");
        }
        // Z-step (opposite crossings, even L=4 and odd L=3): exact antisymmetry across center.
        {
          const auto z0 = EvaluatePicaSmaaTrapezoidWeights(0.0F, 3.0F, 1, -1);
          const auto z1 = EvaluatePicaSmaaTrapezoidWeights(1.0F, 2.0F, 1, -1);
          const auto z2 = EvaluatePicaSmaaTrapezoidWeights(2.0F, 1.0F, 1, -1);
          const auto z3 = EvaluatePicaSmaaTrapezoidWeights(3.0F, 0.0F, 1, -1);
          Require(std::fabs(z0.PosSide - 0.375F) < 1e-6F && z0.NegSide == 0.0F &&
                      std::fabs(z1.PosSide - 0.125F) < 1e-6F && z1.NegSide == 0.0F &&
                      z2.PosSide == 0.0F && std::fabs(z2.NegSide - 0.125F) < 1e-6F &&
                      z3.PosSide == 0.0F && std::fabs(z3.NegSide - 0.375F) < 1e-6F,
                  "SMAA Z-step (L=4) produces exact antisymmetric subpixel trapezoid coverage");
          const auto zMid3 = EvaluatePicaSmaaTrapezoidWeights(1.0F, 1.0F, 1, -1);
          Require(std::fabs(zMid3.PosSide - (1.0F / 24.0F)) < 1e-6F &&
                      std::fabs(zMid3.NegSide - (1.0F / 24.0F)) < 1e-6F,
                  "SMAA Z-step (odd L=3) center pixel splits exact 1/24 triangles symmetrically");
        }
        // U-shape (same-side crossings, L=4 & L=1): symmetric positive coverage, 0 opposite side.
        {
          const auto u0 = EvaluatePicaSmaaTrapezoidWeights(0.0F, 3.0F, 1, 1);
          const auto u3 = EvaluatePicaSmaaTrapezoidWeights(3.0F, 0.0F, 1, 1);
          const auto u1 = EvaluatePicaSmaaTrapezoidWeights(0.0F, 0.0F, 1, 1);
          Require(std::fabs(u0.PosSide - 0.375F) < 1e-6F && std::fabs(u3.PosSide - 0.375F) < 1e-6F &&
                      u0.NegSide == 0.0F && u3.NegSide == 0.0F &&
                      std::fabs(u1.PosSide - 0.25F) < 1e-6F && u1.NegSide == 0.0F,
                  "SMAA U-shape produces symmetric coverage on crossing side only");
        }
        // Exhaustive bounds + mirror/sign symmetry across all span lengths 1..25 and crossing patterns.
        for (int len = 1; len <= 25; ++len) {
          for (int dL = 0; dL < len; ++dL) {
            const int dR = len - 1 - dL;
            for (const int sL : {-1, 0, 1}) {
              for (const int sR : {-1, 0, 1}) {
                const auto w = EvaluatePicaSmaaTrapezoidWeights(static_cast<float>(dL), static_cast<float>(dR), sL, sR);
                const auto wRev = EvaluatePicaSmaaTrapezoidWeights(static_cast<float>(dR), static_cast<float>(dL), sR, sL);
                const auto wFlip = EvaluatePicaSmaaTrapezoidWeights(static_cast<float>(dL), static_cast<float>(dR), -sL, -sR);
                Require(w.PosSide >= 0.0F && w.PosSide <= 0.5F &&
                            w.NegSide >= 0.0F && w.NegSide <= 0.5F &&
                            std::fabs(w.PosSide - wRev.PosSide) < 1e-5F &&
                            std::fabs(w.NegSide - wRev.NegSide) < 1e-5F &&
                            std::fabs(w.PosSide - wFlip.NegSide) < 1e-5F &&
                            std::fabs(w.NegSide - wFlip.PosSide) < 1e-5F,
                        "SMAA trapezoid weights stay bounded in [0, 0.5] and satisfy mirror + sign symmetries");
              }
            }
          }
        }
        // 6. Fused SMAA blend + post planner and redundant trailing-barrier elimination.
        Require(CanUseFusedSmaaPostPass(true, 1U, true, true),
                "CanUseFusedSmaaPostPass enables fused 2-pass SMAA + post on 1x targets when post is active");
        Require(!CanUseFusedSmaaPostPass(false, 1U, true, true) &&
                    !CanUseFusedSmaaPostPass(true, 2U, true, true) &&
                    !CanUseFusedSmaaPostPass(true, 1U, false, true) &&
                    !CanUseFusedSmaaPostPass(true, 1U, true, false),
                "CanUseFusedSmaaPostPass falls back cleanly when SMAA/post/shader is off or MSAA > 1x");
        Require(ShouldEmitSmaaTrailingBarrier(false, false) &&
                    !ShouldEmitSmaaTrailingBarrier(true, true) &&
                    !ShouldEmitSmaaTrailingBarrier(true, false) &&
                    !ShouldEmitSmaaTrailingBarrier(false, true),
                "ShouldEmitSmaaTrailingBarrier omits trailing DkBarrier_Full when fused or when post/bloom follows");

        // 7. Exhaustive 2-texel linear SMAA weight search parity vs 1-texel reference
        // across all 14-bit edge bitmasks, left/right directions, borders, and odd/even maxSteps.
        {
          constexpr int kLen = 14;
          for (int maxSteps : {1, 5, 11, 12}) {
            for (uint32_t mask = 0U; mask < (1U << kLen); mask += 7U) {
              uint8_t bits[kLen]{};
              for (int k = 0; k < kLen; ++k) {
                bits[k] = static_cast<uint8_t>((mask >> k) & 1U);
              }
              for (int startIdx : {0, 1, 2, 6, 7, kLen - 2, kLen - 1}) {
                for (int dir : {-1, 1}) {
                  int refDist = 0;
                  for (int step = 1; step <= maxSteps; ++step) {
                    const int idx = startIdx + dir * step;
                    if (idx < 0 || idx >= kLen || bits[idx] == 0U) {
                      break;
                    }
                    refDist = step;
                  }
                  const int linDist = EvaluatePicaSmaa2TexelLinearSpan(bits, kLen, startIdx, dir, maxSteps);
                  Require(linDist == refDist,
                          "2-texel linear SMAA edge search matches 1-texel reference bit-for-bit across all patterns and borders");
                }
              }
            }
          }
        }
      }
      // must never inflate OomFailures or OutOfMemoryEvents (gl_oom) or starve
      // the genuine OOM diagnostic log budget.
      {
        using Fast::Deko3d::ComputeDeko3dOutOfMemoryEvents;
        using Fast::Deko3d::PicaTargetFailureAccounting;
        using Fast::Deko3d::PicaTargetFailureKind;

        PicaTargetFailureAccounting stats{};
        for (uint64_t i = 0U; i < 15U; ++i) {
          Require(stats.Record(PicaTargetFailureKind::NonOomCopyRejection) == i,
                  "non-OOM copy rejection returns its own prior bucket count");
        }
        Require(stats.CopyRejections == 15U && stats.Failures == 15U && stats.OomFailures == 0U &&
                    ComputeDeko3dOutOfMemoryEvents(0U, stats.OomFailures) == 0U,
                "non-OOM copy rejections must never report OomFailures or OutOfMemoryEvents");

        Require(stats.Record(PicaTargetFailureKind::OomAllocation) == 0U &&
                    stats.Record(PicaTargetFailureKind::OomAllocation) == 1U,
                "first genuine OOM allocation starts at prior count 0 independent of prior copy rejections");
        Require(stats.OomFailures == 2U && stats.CopyRejections == 15U && stats.Failures == 17U &&
                    ComputeDeko3dOutOfMemoryEvents(3U, stats.OomFailures) == 5U,
                "OutOfMemoryEvents sums stream failures and genuine target OomFailures only");
      }
      // Missing display-transfer source recovery (e.g. live MSAA/AA toggle during
      // loading retiring top-screen targets before the guest redraws them):
      // must never be treated as a fatal runtime error.
      {
        using Fast::Deko3d::ShouldTreatMissingTransferSourceAsFatal;
        Require(!ShouldTreatMissingTransferSourceAsFatal(false, false) &&
                    !ShouldTreatMissingTransferSourceAsFatal(true, false) &&
                    !ShouldTreatMissingTransferSourceAsFatal(false, true) &&
                    !ShouldTreatMissingTransferSourceAsFatal(true, true),
                "missing PICA display transfer source must recover non-fatally across live target resets");
      }
      // Universal console Display settings (Brightness, Color profile, Screen size)
      // + alpha-atlas font sampler LOD bias & 4096px stream cap.
      {
        using namespace Fast::Deko3d;
        // 1. Config parsers & clamping.
        Require(ParseDisplayBrightnessPercent("") == 0 &&
                    ParseDisplayBrightnessPercent("-20%") == -20 &&
                    ParseDisplayBrightnessPercent("-13") == -15 &&
                    ParseDisplayBrightnessPercent("+15%") == 15 &&
                    ParseDisplayBrightnessPercent("50") == 20 &&
                    ParseDisplayBrightnessPercent("-50") == -20 &&
                    ParseDisplayBrightnessPercent("bad") == 0,
                "ParseDisplayBrightnessPercent snaps and clamps to -20..+20%");
        Require(ParseDisplayColorProfile("") == kDisplayColorProfileDefault &&
                    ParseDisplayColorProfile("vivid") == kDisplayColorProfileVivid &&
                    ParseDisplayColorProfile("WARM\n") == kDisplayColorProfileWarm &&
                    ParseDisplayColorProfile("original_3ds") == kDisplayColorProfileOriginal3ds &&
                    ParseDisplayColorProfile("raw") == kDisplayColorProfileOriginal3ds &&
                    ParseDisplayColorProfile("other") == kDisplayColorProfileDefault,
                "ParseDisplayColorProfile parses Default/Vivid/Warm/Original 3DS");
        Require(ParseDisplayScreenScalePercent("") == 100U &&
                    ParseDisplayScreenScalePercent("98%") == 98U &&
                    ParseDisplayScreenScalePercent("96") == 96U &&
                    ParseDisplayScreenScalePercent("94") == 94U &&
                    ParseDisplayScreenScalePercent("92") == 92U &&
                    ParseDisplayScreenScalePercent("80") == 92U &&
                    ParseDisplayScreenScalePercent("110") == 100U &&
                    ParseDisplayScreenScalePercent("bogus") == 100U,
                "ParseDisplayScreenScalePercent snaps and clamps to 92..100%");

        // 2. Brightness & Color profile math (zero-cost at default, works when post_grade=0,
        //    routes through fast 9-GPR resolve+grade when Lightroom==0, never clobbers post_tune).
        const PicaScanoutUvParams uv = PlanPicaScanoutUv(true, 1080U, 1920U, 1080U, 1920U);
        const PicaPostTuning tune = ParsePicaPostTuning("ev=0.1 vib=0.15 sat=0.05");
        Require(!HasPicaDisplayScanoutGradeOverride(0, kPicaColorProfileDefault) &&
                    !HasPicaDisplayScanoutGradeOverride(0, kPicaColorProfileOriginal3ds) &&
                    HasPicaDisplayScanoutGradeOverride(10, kPicaColorProfileDefault) &&
                    HasPicaDisplayScanoutGradeOverride(-15, kPicaColorProfileOriginal3ds) &&
                    HasPicaDisplayScanoutGradeOverride(0, kPicaColorProfileVivid) &&
                    HasPicaDisplayScanoutGradeOverride(0, kPicaColorProfileWarm),
                "HasPicaDisplayScanoutGradeOverride stays false at Default/Original 3DS + 0% (zero extra cost)");
        Require(IsEffectivePicaTitleGradeActive(true, tune, false, kPicaColorProfileDefault) &&
                    !IsEffectivePicaTitleGradeActive(true, tune, false, kPicaColorProfileOriginal3ds) &&
                    !IsEffectivePicaTitleGradeActive(false, tune, false, kPicaColorProfileDefault) &&
                    IsEffectivePicaPostGradeNonIdentity(false, tune, false, 15, kPicaColorProfileDefault) &&
                    !IsEffectivePicaPostGradeNonIdentity(true, tune, false, 0, kPicaColorProfileOriginal3ds),
                "Original 3DS disables title color grade cleanly while Brightness works even when post_grade=0");

        // Brightness +15% with post_grade=0: pure Exposure=1.15, Grade=1, Lightroom=0 (fast 9-GPR eligible!).
        PicaScanoutPostParams brightNoGrade = BuildPicaScanoutPostParams(uv, false, false, false, tune, false);
        ApplyPicaDisplayGradeOverrides(brightNoGrade, 15, kPicaColorProfileDefault);
        Require(brightNoGrade.Grade == 1.0F &&
                    std::fabs(brightNoGrade.Exposure - 1.15F) < 1e-5F &&
                    brightNoGrade.Gamma == 1.0F &&
                    brightNoGrade.Saturation == 0.0F &&
                    brightNoGrade.Vibrance == 0.0F &&
                    brightNoGrade.Lift == 1.0F &&
                    brightNoGrade.Lightroom == 0.0F &&
                    CanUseFastMsaa2xResolveGradePass(true, brightNoGrade.Grade != 0.0F, false, false, false,
                                                     false, false, brightNoGrade.Lightroom != 0.0F, true),
                "Brightness with post_grade=0 sets pure exposure multiplier and stays fast 9-GPR eligible");

        // Vivid composes +0.22 vibrance / +0.06 saturation on top of active post_tune without Lightroom overhead.
        PicaScanoutPostParams vividParams = BuildPicaScanoutPostParams(uv, false, true, false, tune, false);
        const float baseVib = vividParams.Vibrance;
        const float baseSat = vividParams.Saturation;
        ApplyPicaDisplayGradeOverrides(vividParams, -10, kPicaColorProfileVivid);
        Require(std::fabs(vividParams.Vibrance - (baseVib + 0.22F)) < 1e-5F &&
                    std::fabs(vividParams.Saturation - (baseSat + 0.06F)) < 1e-5F &&
                    std::fabs(vividParams.Exposure - tune.Exposure * 0.90F) < 1e-5F &&
                    vividParams.Lightroom == 0.0F,
                "Vivid profile composes +0.22 vibrance, +0.06 saturation, and brightness multiplier cleanly");

        // Warm composes gentle warm gamma + Lightroom bands cleanly both from neutral and on top of bloom Lightroom.
        PicaScanoutPostParams warmParams = BuildPicaScanoutPostParams(uv, false, false, false, tune, false);
        ApplyPicaDisplayGradeOverrides(warmParams, 0, kPicaColorProfileWarm);
        Require(warmParams.Grade == 1.0F && warmParams.Lightroom == 1.0F &&
                    std::fabs(warmParams.Gamma - 0.96F) < 1e-5F &&
                    std::fabs(warmParams.Vibrance - 0.05F) < 1e-5F &&
                    warmParams.LightroomHue[7] == warmParams.LightroomHue[0] &&
                    warmParams.LightroomSat[7] == warmParams.LightroomSat[0] &&
                    warmParams.LightroomSat[0] > 1.0F && warmParams.LightroomSat[5] < 1.0F,
                "Warm profile sets warm gamma, wrapped Lightroom bands, and softened cool blues");

        // 3. Screen size TV overscan safe-area viewport + ImGui safe scissor math.
        const PicaRect safe100 = ComputePicaScreenSafeArea(1920U, 1080U, 100U);
        const PicaRect safe94 = ComputePicaScreenSafeArea(1920U, 1080U, 94U);
        const PicaRect safe92 = ComputePicaScreenSafeArea(1280U, 720U, 92U);
        Require(safe100.X == 0 && safe100.Y == 0 && safe100.Width == 1920 && safe100.Height == 1080 &&
                    safe94.X > 0 && safe94.Y > 0 && (safe94.Width & 1) == 0 && (safe94.Height & 1) == 0 &&
                    safe94.X * 2 + safe94.Width == 1920 && safe94.Y * 2 + safe94.Height == 1080 &&
                    safe92.X > 0 && safe92.Y > 0 && (safe92.Width & 1) == 0 && (safe92.Height & 1) == 0 &&
                    safe92.X * 2 + safe92.Width == 1280 && safe92.Y * 2 + safe92.Height == 720,
                "ComputePicaScreenSafeArea keeps exact full window at 100% and centered symmetric even rect below 100%");
        const PicaScanoutPlacement place100 = PlanPicaScanoutInSafeArea(240U, 400U, 1920U, 4.5F, 1920U, 1080U, 100U);
        const PicaScanoutPlacement place94 = PlanPicaScanoutInSafeArea(240U, 400U, 1920U, 4.5F, 1920U, 1080U, 94U);
        Require(place100.CoversWindow && !place94.CoversWindow &&
                    place94.Viewport.X == safe94.X && place94.Viewport.Y == safe94.Y &&
                    place94.Viewport.Width == safe94.Width && place94.Viewport.Height == safe94.Height,
                "PlanPicaScanoutInSafeArea sets CoversWindow=false below 100% for clean black border clear");
        const UiRect uiScissor92 = ImGuiClipToSafeScissor(
            0.0F, 0.0F, 1280.0F, 720.0F, 0.0F, 0.0F, 1280.0F, 720.0F,
            static_cast<uint32_t>(safe92.X), static_cast<uint32_t>(safe92.Y),
            static_cast<uint32_t>(safe92.Width), static_cast<uint32_t>(safe92.Height),
            1280U, 720U);
        Require(uiScissor92.X == static_cast<uint32_t>(safe92.X) &&
                    uiScissor92.Y == static_cast<uint32_t>(safe92.Y) &&
                    uiScissor92.Width == static_cast<uint32_t>(safe92.Width) &&
                    uiScissor92.Height == static_cast<uint32_t>(safe92.Height),
                "ImGuiClipToSafeScissor maps full-canvas ImGui clip rect identically to TV safe area");

        // 4. Multi-mip alpha-atlas font sampler negative LOD bias (-3 quarters = -0.75)
        //    + 4096px ComputeAzaharStreamMaxDim for 256x256 A4/A8 font packs.
        for (const uint8_t fmt : {uint8_t{5U}, uint8_t{8U}, uint8_t{9U}, uint8_t{11U}}) {
          Fast::Renderer3ds::PicaTextureView fontView{};
          fontView.Width = 256U;
          fontView.Height = 256U;
          fontView.NativeFormat = fmt;
          fontView.MinLinear = true;
          fontView.MagLinear = true;
          fontView.MipLinear = true;
          const auto multiMipFont = MakePicaReplacementSamplerKey(fontView, 4096U, 4096U, 3U, 0);
          const auto singleMipFont = MakePicaReplacementSamplerKey(fontView, 4096U, 4096U, 1U, 0);
          Require(multiMipFont.DrsLodBiasQuarters == kPicaAlphaAtlasMipLodBiasQuarters &&
                      multiMipFont.DrsLodBiasQuarters == -3 &&
                      multiMipFont.LodBiasRaw == 0 &&
                      singleMipFont.DrsLodBiasQuarters == 0,
                  "MakePicaReplacementSamplerKey applies -0.75 LOD bias (-3 quarters) to multi-mip alpha-atlas fonts only");
        }
        for (const uint8_t worldFmt : {uint8_t{0U}, uint8_t{1U}, uint8_t{12U}, uint8_t{13U}}) {
          Fast::Renderer3ds::PicaTextureView worldView{};
          worldView.Width = 256U;
          worldView.Height = 256U;
          worldView.NativeFormat = worldFmt;
          const auto worldKey = MakePicaReplacementSamplerKey(worldView, 2048U, 2048U, 5U, -3);
          const auto worldCutoutKey = MakePicaReplacementSamplerKey(worldView, 2048U, 2048U, 5U, -3, true);
          const auto world1xKey = MakePicaReplacementSamplerKey(worldView, 256U, 256U, 5U, -3);
          const auto worldSingleKey = MakePicaReplacementSamplerKey(worldView, 2048U, 2048U, 1U, -3);
          Require(worldKey.DrsLodBiasQuarters == kPicaReplacementWorldMipLodBiasQuarters &&
                      worldKey.DrsLodBiasQuarters == 0 &&
                      worldCutoutKey.DrsLodBiasQuarters == 0 &&
                      world1xKey.DrsLodBiasQuarters == 0 &&
                      worldSingleKey.DrsLodBiasQuarters == 0,
                  "MakePicaReplacementSamplerKey uses neutral 0.00 LOD bias on multi-mip upscaled world packs, cutouts, and 1x/single-mip");
        }
        using namespace Sm3dl::Renderer;
        const auto uiLimits = ResolveSwitchTexturePackLimits(true, 256U, 256U, 0U);
        Require(ComputeAzaharStreamMaxDim(uiLimits, true, 256U, 256U, 11U) == 4096U &&
                    ComputeAzaharStreamMaxDim(uiLimits, true, 256U, 256U, 8U) == 4096U &&
                    ComputeAzaharStreamMaxDim(uiLimits, false, 256U, 256U, 11U) == 4096U &&
                    ComputeAzaharStreamMaxDim(uiLimits, true, 256U, 256U, 0U) == 2048U,
                "ComputeAzaharStreamMaxDim retains 4096px for 256x256 A4/A8 alpha-atlas font packs within 16 MiB");
      }
      // Wave 13B-1: O(1) 2-way vertex uniform cache, exact float viewport planning,
      // and unreplaced alpha/luminance font ScaleForce exclusion.
      {
        // 1. PicaVertexUniform2WayCache<32U>: zero-copy external borrow, O(1) lookup,
        //    non-borrowing skip, and O(1) epoch invalidation on ClearExternalPointers.
        PicaVertexUniform2WayCache<32U> vtxCache;
        std::array<uint8_t, 256> bufA{};
        std::array<uint8_t, 256> bufB{};
        std::array<uint8_t, 256> bufACopy{};
        for (size_t i = 0U; i < bufA.size(); ++i) {
          bufA[i] = static_cast<uint8_t>(i * 3U + 1U);
          bufB[i] = static_cast<uint8_t>(i * 5U + 7U);
          bufACopy[i] = bufA[i];
        }
        // Non-borrowing remember is intentionally skipped (caller streams directly).
        vtxCache.Remember(10U, 0x1000ULL, 256U, 256U, bufA, 256U, nullptr, false);
        Require(!vtxCache.HasEntriesForFrame(10U) &&
                    !vtxCache.Find(10U, UINT64_MAX, 256U, bufA, 256U, 256U).Found,
                "PicaVertexUniform2WayCache skips caching when borrowExternalPtr is false");

        // Borrowing remember caches O(1) hit for both same pointer and distinct pointer with equal bytes.
        PicaVertexUniform2WayCache<32U>::ProbeWords probesA{};
        Require(!vtxCache.Find(10U, UINT64_MAX, 256U, bufA, 256U, 256U, &probesA).Found,
                "empty 2-way cache misses cleanly");
        vtxCache.Remember(10U, 0x2000ULL, 256U, 256U, bufA, 256U, &probesA, true);
        vtxCache.Remember(10U, 0x3000ULL, 256U, 256U, bufB, 256U, nullptr, true);
        const auto hitSamePtr = vtxCache.Find(10U, UINT64_MAX, 256U, bufA, 256U, 256U);
        const auto hitCopyBytes = vtxCache.Find(10U, UINT64_MAX, 256U, bufACopy, 256U, 256U);
        const auto hitB = vtxCache.Find(10U, UINT64_MAX, 256U, bufB, 256U, 256U);
        Require(hitSamePtr.Found && hitSamePtr.Address == 0x2000ULL &&
                    hitCopyBytes.Found && hitCopyBytes.Address == 0x2000ULL &&
                    hitB.Found && hitB.Address == 0x3000ULL,
                "PicaVertexUniform2WayCache hits by pointer identity and byte equality");
        Require(!vtxCache.Find(11U, UINT64_MAX, 256U, bufA, 256U, 256U).Found,
                "PicaVertexUniform2WayCache isolates entries across frame indices");
        vtxCache.ClearExternalPointers();
        Require(!vtxCache.HasEntriesForFrame(10U) &&
                    !vtxCache.Find(10U, UINT64_MAX, 256U, bufA, 256U, 256U).Found,
                "PicaVertexUniform2WayCache::ClearExternalPointers invalidates via O(1) epoch bump");

        // 2. PlanPicaViewportF preserves exact subpixel floating-point coordinates without truncation.
        const PicaViewportF vpf = PlanPicaViewportF(-0.5F, 0.25F, 240.0F, 400.0F, 3.0F);
        Require(std::fabs(vpf.X - (-1.5F)) < 1e-5F &&
                    std::fabs(vpf.Y - 0.75F) < 1e-5F &&
                    std::fabs(vpf.Width - 720.0F) < 1e-5F &&
                    std::fabs(vpf.Height - 1200.0F) < 1e-5F,
                "PlanPicaViewportF preserves exact fractional origin and scaled extent");

        // 3. ShouldGpuScaleForceTexture excludes all alpha/luminance font/mask formats
        //    (LA8=5, L8=7, A8=8, LA4=9, L4=10, A4=11) on 2D UI, and excludes pure glyph/mask
        //    formats (A8=8, LA4=9, A4=11) on 3D world draws while allowing 3D grayscale LA8/L8/L4.
        for (const uint8_t fontFmt : {uint8_t{5U}, uint8_t{7U}, uint8_t{8U}, uint8_t{9U}, uint8_t{10U}, uint8_t{11U}}) {
          Require(!ShouldGpuScaleForceTexture(true, true, false, 256U, 256U, false, 0U, 0U, true, fontFmt, false, 1U),
                  "ShouldGpuScaleForceTexture excludes 2D UI alpha/luminance font/mask formats");
        }
        for (const uint8_t pureMaskFmt : {uint8_t{8U}, uint8_t{9U}, uint8_t{11U}}) {
          Require(!ShouldGpuScaleForceTexture(true, false, false, 256U, 256U, false, 0U, 0U, true, pureMaskFmt, false, 1U),
                  "ShouldGpuScaleForceTexture excludes pure glyph/mask formats (A8/LA4/A4) on 3D world draws");
        }
        for (const uint8_t worldGrayFmt : {uint8_t{5U}, uint8_t{7U}, uint8_t{10U}}) {
          Require(ShouldGpuScaleForceTexture(true, false, false, 256U, 256U, false, 0U, 0U, false, worldGrayFmt, false, 1U),
                  "ShouldGpuScaleForceTexture allows 3D world LA8/L8/L4 stone/metal textures");
        }
        for (const uint8_t colorFmt : {uint8_t{0U}, uint8_t{1U}, uint8_t{2U}, uint8_t{3U}, uint8_t{4U}, uint8_t{12U}, uint8_t{13U}}) {
          Require(ShouldGpuScaleForceTexture(true, false, false, 256U, 256U, false, 0U, 0U, false, colorFmt, false, 1U),
                  "ShouldGpuScaleForceTexture keeps color world textures eligible");
        }
      }

      // Wave 13B-2: Safe Hardware ZCULL, In-Range Viewport Depth Folding, and
      // Exact 256-Entry Read-Only-Z/S Fixed-Function ROP Alpha-Test.
      {
        using namespace Fast::Deko3d;
        using C = Fast::Renderer3ds::PicaCompareFunction;

        // 1. ResolveDeko3dZcull default ON with config/deko3d_zcull=0 kill-switch.
        Require(ResolveDeko3dZcull(false, "") && ResolveDeko3dZcull(true, "1") &&
                    ResolveDeko3dZcull(true, "") && !ResolveDeko3dZcull(true, "0"),
                "ResolveDeko3dZcull must default ON and honor config/deko3d_zcull=0 kill-switch");

        // 2. PlanPicaDepthClearRect forces full-allocation clears when ZCULL is enabled.
        const PicaRect zcullClear = PlanPicaDepthClearRect(720U, 1200U, 480U, 800U, false, true);
        Require(zcullClear.X == 0U && zcullClear.Y == 0U && zcullClear.Width == 720U && zcullClear.Height == 1200U,
                "PlanPicaDepthClearRect must clear full allocation under ZCULL on DRS frames");

        // 3. PicaZcullTracker exhaustive invalidation invariants.
        constexpr uint8_t kDkLess = 2U;
        constexpr uint8_t kDkLequal = 4U;
        constexpr uint8_t kDkGreater = 5U;
        constexpr uint8_t kDkNotEqual = 6U;
        constexpr uint8_t kDkGequal = 7U;
        PicaZcullTracker zcull;
        zcull.ResetFrame();

        // Full-alloc extremal depth clear (1.0) needs no invalidation and sets known image.
        Require(!zcull.OnDepthClear(/*zcullEnabled=*/true, /*imageId=*/101ULL, /*isMsaa=*/false,
                                    /*isFullAlloc=*/true, /*clearDepthValue=*/1.0F),
                "full-alloc extremal depth clear (1.0) must not emit ZCULL invalidate");

        // DepthOnly prepass draw (Less + depth write + depthBias=4) -> clean, no invalidate!
        PicaZcullDrawInfo prepassDraw{};
        prepassDraw.ZcullEnabled = true;
        prepassDraw.HasBoundDepth = true;
        prepassDraw.DepthImageId = 101ULL;
        prepassDraw.DepthIsMsaa = false;
        prepassDraw.DepthTestEnabled = true;
        prepassDraw.DepthWriteEnabled = true;
        prepassDraw.DkDepthCompareOp = kDkLess;
        const auto aPrepass = zcull.PrepareDraw(prepassDraw);
        Require(!aPrepass.InvalidateBefore,
                "first Less depth-writing draw after full clear must not invalidate ZCULL");

        // Color draw immediately after prepass (LEqual + depth write + depthBias=0):
        // depth_bias changes MUST NOT invalidate ZCULL!
        PicaZcullDrawInfo colorDraw = prepassDraw;
        colorDraw.DkDepthCompareOp = kDkLequal;
        const auto aColor = zcull.PrepareDraw(colorDraw);
        Require(!aColor.InvalidateBefore,
                "depth_bias change with same compare direction must preserve ZCULL");

        // Switching 1x <-> MSAA inside the same PICA target (different image view/flag) without full clear -> invalidate!
        PicaZcullDrawInfo msaaDraw = colorDraw;
        msaaDraw.DepthImageId = 102ULL;
        msaaDraw.DepthIsMsaa = true;
        const auto aMsaa = zcull.PrepareDraw(msaaDraw);
        Require(aMsaa.InvalidateBefore,
                "1x<->MSAA depth image switch without full clear must invalidate ZCULL");

        // Recreated depth image (e.g. dock/scale change) with same MSAA flag -> invalidate!
        PicaZcullDrawInfo resizedDraw = msaaDraw;
        resizedDraw.DepthImageId = 202ULL;
        const auto aResized = zcull.PrepareDraw(resizedDraw);
        Require(aResized.InvalidateBefore,
                "recreated depth image handle must invalidate ZCULL");

        // Compare direction flip (<0 -> >0) with depth write -> invalidate before and defer post-draw invalidation!
        PicaZcullDrawInfo revDirDraw = resizedDraw;
        revDirDraw.DkDepthCompareOp = kDkGequal;
        const auto aFlip = zcull.PrepareDraw(revDirDraw);
        Require(aFlip.InvalidateBefore && zcull.PendingInvalidate,
                "compare direction flip (<0 <-> >0) with depth write invalidates before and arms deferred post-invalidate");

        // Next normal draw consumes the deferred post-draw invalidation cleanly.
        PicaZcullDrawInfo normalLess = resizedDraw;
        normalLess.DkDepthCompareOp = kDkLess;
        const auto aConsumeFlip = zcull.PrepareDraw(normalLess);
        Require(aConsumeFlip.InvalidateBefore && !zcull.PendingInvalidate,
                "next depth draw must consume deferred post-draw ZCULL invalidation once");
        const auto aCleanLess = zcull.PrepareDraw(normalLess);
        Require(!aCleanLess.InvalidateBefore,
                "subsequent monotonic Less draw needs no ZCULL invalidation");

        // Unconditional depth write (!DepthTestEnabled && DepthWriteEnabled -> Always+write) -> defer post-invalidate!
        PicaZcullDrawInfo alwaysWriteDraw = normalLess;
        alwaysWriteDraw.DepthTestEnabled = false;
        alwaysWriteDraw.DepthWriteEnabled = true;
        const auto aAlways = zcull.PrepareDraw(alwaysWriteDraw);
        Require(!aAlways.InvalidateBefore && zcull.PendingInvalidate,
                "!DepthTestEnabled && DepthWriteEnabled (Always write) must arm deferred ZCULL invalidation");

        // Depth-inert draw between hazard and next depth draw must NOT consume PendingInvalidate.
        PicaZcullDrawInfo inertDraw = normalLess;
        inertDraw.DepthTestEnabled = false;
        inertDraw.DepthWriteEnabled = false;
        inertDraw.StencilEnabled = false;
        const auto aInert = zcull.PrepareDraw(inertDraw);
        Require(!aInert.InvalidateBefore && zcull.PendingInvalidate,
                "depth/stencil-inert draw must preserve deferred PendingInvalidate");
        const auto aConsumeAlways = zcull.PrepareDraw(normalLess);
        Require(aConsumeAlways.InvalidateBefore && !zcull.PendingInvalidate,
                "next depth-using draw after inert draw must emit deferred ZCULL invalidation");

        // NotEqual depth write -> defer post-invalidate!
        PicaZcullDrawInfo neqWriteDraw = normalLess;
        neqWriteDraw.DepthTestEnabled = true;
        neqWriteDraw.DepthWriteEnabled = true;
        neqWriteDraw.DkDepthCompareOp = kDkNotEqual;
        const auto aNeq = zcull.PrepareDraw(neqWriteDraw);
        Require(!aNeq.InvalidateBefore && zcull.PendingInvalidate,
                "NotEqual depth write must arm deferred ZCULL invalidation");
        const auto aConsumeNeq = zcull.PrepareDraw(normalLess);
        Require(aConsumeNeq.InvalidateBefore && !zcull.PendingInvalidate,
                "next depth draw consumes deferred NotEqual ZCULL invalidation");

        // Read-only-Z gl_FragDepth draw: invalidates BEFORE only (never modifies depth/stencil -> no deferred post-invalidate!).
        PicaZcullDrawInfo readOnlyFragDepth = normalLess;
        readOnlyFragDepth.DepthWriteEnabled = false;
        readOnlyFragDepth.ShaderWritesFragDepth = true;
        const auto aRoFragDepth = zcull.PrepareDraw(readOnlyFragDepth);
        Require(aRoFragDepth.InvalidateBefore && !zcull.PendingInvalidate,
                "read-only-Z gl_FragDepth draw invalidates before only and never arms post-draw invalidation");
        const auto aAfterRoFragDepth = zcull.PrepareDraw(normalLess);
        Require(!aAfterRoFragDepth.InvalidateBefore,
                "normal draw after read-only-Z gl_FragDepth needs zero extra ZCULL barrier");

        // Depth-writing gl_FragDepth draws: the first one invalidates ZCULL; the second one
        // finds it still invalidated (late-Z draws never update ZCULL) and elides its barrier.
        PicaZcullDrawInfo fragDepthDraw = normalLess;
        fragDepthDraw.DepthWriteEnabled = true;
        fragDepthDraw.ShaderWritesFragDepth = true;
        const auto aFragDepth1 = zcull.PrepareDraw(fragDepthDraw);
        const auto aFragDepth2 = zcull.PrepareDraw(fragDepthDraw);
        Require(aFragDepth1.InvalidateBefore && !aFragDepth1.Elided &&
                    !aFragDepth2.InvalidateBefore && aFragDepth2.Elided && zcull.PendingInvalidate &&
                    zcull.CleanSinceInvalidate,
                "back-to-back depth-writing gl_FragDepth draws pay one barrier in total and keep the deferred "
                "invalidation armed");
        // Full-alloc extremal depth clear absorbs deferred PendingInvalidate for free!
        Require(!zcull.OnDepthClear(true, 202ULL, true, /*isFullAlloc=*/true, 1.0F) && !zcull.PendingInvalidate,
                "full-alloc extremal depth clear must absorb deferred PendingInvalidate without extra barrier");
        const auto aAfterAbsorbedClear = zcull.PrepareDraw(normalLess);
        Require(!aAfterAbsorbedClear.InvalidateBefore,
                "normal draw after absorbed full-alloc clear needs zero ZCULL barrier");

        // Stencil enabled + WriteMask!=0 + Pass!=Keep ONLY (Fail=Keep, DepthFail=Keep) -> NO invalidate!
        PicaZcullDrawInfo stencilPassOnly = normalLess;
        stencilPassOnly.StencilEnabled = true;
        stencilPassOnly.StencilWriteMask = 0xFFU;
        stencilPassOnly.StencilFailOrDepthFailModifies = false;
        const auto aStencilPass = zcull.PrepareDraw(stencilPassOnly);
        Require(!aStencilPass.InvalidateBefore && !zcull.PendingInvalidate,
                "stencil Pass-only modification (Fail=Keep, DepthFail=Keep) must not invalidate ZCULL");

        // Stencil enabled + WriteMask!=0 + DepthFail!=Keep -> invalidate BEFORE and defer post-invalidate!
        PicaZcullDrawInfo stencilDepthFail = stencilPassOnly;
        stencilDepthFail.StencilFailOrDepthFailModifies = true;
        const auto aStencilDf = zcull.PrepareDraw(stencilDepthFail);
        Require(aStencilDf.InvalidateBefore && zcull.PendingInvalidate,
                "stencil DepthFail!=Keep with writeMask!=0 invalidates before and arms deferred post-invalidate");

        // Scissored / partial depth clear while PendingInvalidate is armed -> returns true AND keeps PendingInvalidate
        // so the next depth draw still drains in-flight fragments via DkBarrier_Fragments | Zcull.
        Require(zcull.OnDepthClear(true, 202ULL, true, /*isFullAlloc=*/false, 1.0F) && zcull.PendingInvalidate,
                "scissored/partial depth clear must invalidate ZCULL and preserve pending fragment-drain invalidation");
        const auto aAfterPartialClear = zcull.PrepareDraw(normalLess);
        Require(aAfterPartialClear.InvalidateBefore && !zcull.PendingInvalidate,
                "draw after partial clear with deferred hazard must drain fragments and clear PendingInvalidate");

        // Mid-range non-extremal depth clear (0.5) -> must invalidate!
        Require(zcull.OnDepthClear(true, 202ULL, true, /*isFullAlloc=*/true, 0.5F) && !zcull.PendingInvalidate,
                "mid-range non-extremal depth clear (0.5) must invalidate ZCULL");

        // Full-alloc extremal clear resets compare direction so switching direction after clear needs NO barrier.
        Require(!zcull.OnDepthClear(true, 202ULL, true, /*isFullAlloc=*/true, 0.0F),
                "full-alloc extremal depth clear (0.0) must not emit ZCULL invalidate");
        PicaZcullDrawInfo postClearGreater = resizedDraw;
        postClearGreater.DkDepthCompareOp = kDkGreater;
        const auto aPostClear = zcull.PrepareDraw(postClearGreater);
        Require(!aPostClear.InvalidateBefore,
                "full-alloc clear must reset compare direction without extra barrier on next draw");

        // Depth MSAA resolve without already-emitted barrier arms invalidation on next draw.
        zcull.OnDepthResolveOrExternalWrite(/*alreadyInvalidatedByBarrier=*/false);
        const auto aAfterResolve = zcull.PrepareDraw(postClearGreater);
        Require(aAfterResolve.InvalidateBefore,
                "depth MSAA resolve/external write must invalidate ZCULL before next draw");

        // 3b. CleanSinceInvalidate barrier elision, checked exhaustively against
        //     (a) the tracker as it was before elision existed and
        //     (b) a model of the hardware ZCULL state built from the GM20B premises:
        //         a DkBarrier_Fragments | DkInvalidateFlags_Zcull barrier leaves ZCULL invalid
        //         with the pipeline drained; it stays invalid until an early-Z depth write
        //         (no gl_FragDepth), any depth clear, any resolve/blit/upload or any
        //         depth-using draw on an untracked image.
        //     Proven for every event sequence up to length 5 plus a long random walk:
        //       I1  barrier-or-elided == the pre-elision barrier decision (never both),
        //       I2  every elided barrier finds the model ZCULL already invalid,
        //       I3  CleanSinceInvalidate is never more optimistic than the model,
        //       I4  a depth image switch (Target) is never elided,
        //       I5  LastDepthImageId / LastDepthIsMsaa / LastCompareDir / PendingInvalidate and
        //           the clear-path barrier decision are identical to the pre-elision tracker,
        //       I6  the census accounts for every emitted and every elided barrier.
        {
            struct RefTracker { // PicaZcullTracker before CleanSinceInvalidate
                uint64_t LastDepthImageId = 0U;
                bool LastDepthIsMsaa = false;
                int8_t LastCompareDir = 0;
                bool PendingInvalidate = false;

                bool OnDepthClear(uint64_t imageId, bool isMsaa, bool isFullAlloc, float clearDepthValue) {
                    LastDepthImageId = imageId;
                    LastDepthIsMsaa = isMsaa;
                    LastCompareDir = 0;
                    const bool extremal = (clearDepthValue == 0.0F || clearDepthValue == 1.0F);
                    if (isFullAlloc && extremal) {
                        PendingInvalidate = false;
                        return false;
                    }
                    return true;
                }
                void OnExternalWrite(bool alreadyInvalidatedByBarrier) {
                    LastDepthImageId = 0U;
                    LastDepthIsMsaa = false;
                    LastCompareDir = 0;
                    PendingInvalidate = !alreadyInvalidatedByBarrier;
                }
                bool PrepareDraw(const PicaZcullDrawInfo& info) {
                    if (!info.ZcullEnabled || !info.HasBoundDepth || info.DepthImageId == 0U) {
                        return false;
                    }
                    if (!info.DepthTestEnabled && !info.DepthWriteEnabled && !info.StencilEnabled) {
                        return false;
                    }
                    bool invBefore = PendingInvalidate;
                    bool needsPostInvalidate = false;
                    if (LastDepthImageId != info.DepthImageId || LastDepthIsMsaa != info.DepthIsMsaa) {
                        invBefore = true;
                        LastCompareDir = 0;
                    }
                    const uint8_t effCompareOp = info.DepthTestEnabled ? info.DkDepthCompareOp : uint8_t{8U};
                    const int8_t dir = PicaZcullCompareDirection(effCompareOp);
                    const bool compareFlipped = (dir != 0 && LastCompareDir != 0 && dir != LastCompareDir);
                    if (compareFlipped) {
                        invBefore = true;
                    }
                    const bool stencilUnsafe = info.StencilEnabled && info.StencilWriteMask != 0U &&
                                               info.StencilFailOrDepthFailModifies;
                    if (info.ShaderWritesFragDepth || stencilUnsafe) {
                        invBefore = true;
                    }
                    if ((info.ShaderWritesFragDepth && info.DepthWriteEnabled) || stencilUnsafe) {
                        needsPostInvalidate = true;
                    }
                    if (info.DepthWriteEnabled &&
                        (!info.DepthTestEnabled || effCompareOp == 8U || effCompareOp == 6U || compareFlipped)) {
                        needsPostInvalidate = true;
                    }
                    LastDepthImageId = info.DepthImageId;
                    LastDepthIsMsaa = info.DepthIsMsaa;
                    if (needsPostInvalidate) {
                        PendingInvalidate = true;
                        LastCompareDir = 0;
                    } else {
                        PendingInvalidate = false;
                        if (dir != 0) {
                            LastCompareDir = dir;
                        }
                    }
                    return invBefore;
                }
            };
            enum class EventKind : uint8_t { Draw, Clear, ExternalWrite, ResetFrame };
            struct Event {
                EventKind Kind = EventKind::Draw;
                PicaZcullDrawInfo Info{};
                uint64_t ImageId = 0U;
                bool IsMsaa = false;
                bool FullAlloc = false;
                float ClearDepth = 1.0F;
                bool AlreadyInvalidated = false;
            };
            struct State {
                PicaZcullTracker Now{};
                RefTracker Ref{};
                bool HwInvalid = false; // model: ZCULL invalid, pipeline drained
            };
            struct Walker {
                PicaZcullBarrierCensus Census{};
                uint64_t Events = 0U;
                uint64_t RefDrawBarriers = 0U;
                uint64_t DrawBarriers = 0U;
                uint64_t ElidedBarriers = 0U;
                uint64_t ClearBarriers = 0U;
                uint64_t DecisionViolations = 0U; // I1
                uint64_t SafetyViolations = 0U;   // I2
                uint64_t FlagViolations = 0U;     // I3
                uint64_t TargetViolations = 0U;   // I4
                uint64_t StateViolations = 0U;    // I5

                void Step(State& s, const Event& e) {
                    ++Events;
                    switch (e.Kind) {
                    case EventKind::Draw: {
                        const bool refBarrier = s.Ref.PrepareDraw(e.Info);
                        const PicaZcullDrawActions a = s.Now.PrepareDraw(e.Info);
                        Census.NoteDraw(a);
                        RefDrawBarriers += refBarrier ? 1U : 0U;
                        DrawBarriers += a.InvalidateBefore ? 1U : 0U;
                        ElidedBarriers += a.Elided ? 1U : 0U;
                        if ((a.InvalidateBefore && a.Elided) || (a.InvalidateBefore || a.Elided) != refBarrier ||
                            (a.Reason != PicaZcullBarrierReason::None) != refBarrier ||
                            s.Now.InvalidatedForCurrentDraw != a.InvalidateBefore) {
                            ++DecisionViolations;
                        }
                        if (a.Elided && !s.HwInvalid) {
                            ++SafetyViolations;
                        }
                        if (a.Reason == PicaZcullBarrierReason::Target && !a.InvalidateBefore) {
                            ++TargetViolations;
                        }
                        if (a.InvalidateBefore) {
                            s.HwInvalid = true;
                        }
                        // The draw itself runs after the barrier.
                        const bool usesDepth =
                            e.Info.HasBoundDepth &&
                            (e.Info.DepthTestEnabled || e.Info.DepthWriteEnabled || e.Info.StencilEnabled);
                        const bool earlyZDepthWrite = e.Info.DepthWriteEnabled && !e.Info.ShaderWritesFragDepth;
                        if (usesDepth && (earlyZDepthWrite || e.Info.DepthImageId == 0U)) {
                            s.HwInvalid = false;
                        }
                        break;
                    }
                    case EventKind::Clear: {
                        const bool refBarrier = s.Ref.OnDepthClear(e.ImageId, e.IsMsaa, e.FullAlloc, e.ClearDepth);
                        const bool barrier = s.Now.OnDepthClear(true, e.ImageId, e.IsMsaa, e.FullAlloc, e.ClearDepth);
                        if (barrier != refBarrier) {
                            ++StateViolations;
                        }
                        if (barrier) {
                            Census.NoteClearBarrier();
                            ++ClearBarriers;
                        }
                        s.HwInvalid = false;
                        break;
                    }
                    case EventKind::ExternalWrite:
                        s.Ref.OnExternalWrite(e.AlreadyInvalidated);
                        s.Now.OnDepthResolveOrExternalWrite(e.AlreadyInvalidated);
                        s.HwInvalid = false;
                        break;
                    case EventKind::ResetFrame:
                        s.Ref = RefTracker{};
                        s.Now.ResetFrame();
                        s.HwInvalid = false;
                        break;
                    }
                    if (s.Now.LastDepthImageId != s.Ref.LastDepthImageId ||
                        s.Now.LastDepthIsMsaa != s.Ref.LastDepthIsMsaa ||
                        s.Now.LastCompareDir != s.Ref.LastCompareDir ||
                        s.Now.PendingInvalidate != s.Ref.PendingInvalidate) {
                        ++StateViolations;
                    }
                    if (s.Now.CleanSinceInvalidate && !s.HwInvalid) {
                        ++FlagViolations;
                    }
                }

                void Exhaust(const State& s, const Event* events, size_t count, uint32_t depth) {
                    for (size_t i = 0U; i < count; ++i) {
                        State next = s;
                        Step(next, events[i]);
                        if (depth > 1U) {
                            Exhaust(next, events, count, depth - 1U);
                        }
                    }
                }
            };

            const auto drawOn = [](uint64_t imageId, bool isMsaa, bool test, bool write, uint8_t op, bool fragDepth,
                                   bool stencil, bool stencilFailModifies) {
                Event e{};
                e.Kind = EventKind::Draw;
                e.Info.ZcullEnabled = true;
                e.Info.HasBoundDepth = true;
                e.Info.DepthImageId = imageId;
                e.Info.DepthIsMsaa = isMsaa;
                e.Info.DepthTestEnabled = test;
                e.Info.DepthWriteEnabled = write;
                e.Info.DkDepthCompareOp = op;
                e.Info.ShaderWritesFragDepth = fragDepth;
                e.Info.StencilEnabled = stencil;
                e.Info.StencilWriteMask = stencil ? uint8_t{0xFFU} : uint8_t{0U};
                e.Info.StencilFailOrDepthFailModifies = stencilFailModifies;
                return e;
            };
            const auto clearOf = [](uint64_t imageId, bool isMsaa, bool fullAlloc, float depthValue) {
                Event e{};
                e.Kind = EventKind::Clear;
                e.ImageId = imageId;
                e.IsMsaa = isMsaa;
                e.FullAlloc = fullAlloc;
                e.ClearDepth = depthValue;
                return e;
            };
            const auto externalWrite = [](bool alreadyInvalidated) {
                Event e{};
                e.Kind = EventKind::ExternalWrite;
                e.AlreadyInvalidated = alreadyInvalidated;
                return e;
            };
            Event resetFrame{};
            resetFrame.Kind = EventKind::ResetFrame;
            constexpr uint64_t kImgA = 101ULL;
            constexpr uint64_t kImgB = 202ULL;
            const Event events[] = {
                drawOn(kImgA, false, true, true, kDkLess, false, false, false),      // normal early-Z write
                drawOn(kImgA, false, true, false, kDkLequal, false, false, false),   // read-only depth
                drawOn(kImgA, false, true, true, kDkGreater, false, false, false),   // reversed direction write
                drawOn(kImgA, false, false, true, kDkLess, false, false, false),     // Always write
                drawOn(kImgA, false, true, true, kDkNotEqual, false, false, false),  // NotEqual write
                drawOn(kImgA, false, true, true, kDkLess, true, false, false),       // gl_FragDepth + write
                drawOn(kImgA, false, true, false, kDkLess, true, false, false),      // gl_FragDepth read-only
                drawOn(kImgA, false, true, false, kDkLess, false, true, true),       // unsafe stencil, no depth write
                drawOn(kImgA, false, true, true, kDkLess, false, true, true),        // unsafe stencil + depth write
                drawOn(kImgA, false, true, false, kDkLess, false, true, false),      // stencil Pass-only
                drawOn(kImgA, false, false, false, kDkLess, false, false, false),    // depth/stencil inert
                drawOn(kImgB, true, true, true, kDkLess, false, false, false),       // other image, early-Z write
                drawOn(kImgB, true, true, true, kDkLess, true, false, false),        // other image, gl_FragDepth
                drawOn(0ULL, false, true, true, kDkLess, false, false, false),       // untracked image write
                drawOn(0ULL, false, true, false, kDkLess, true, false, false),       // untracked image, late-Z
                clearOf(kImgA, false, true, 1.0F),                                   // full extremal clear
                clearOf(kImgA, false, false, 1.0F),                                  // scissored clear
                clearOf(kImgA, false, true, 0.5F),                                   // mid-range clear
                clearOf(kImgB, true, true, 0.0F),                                    // full extremal clear, MSAA
                externalWrite(false),
                externalWrite(true),
                resetFrame,
            };
            constexpr size_t kEventCount = sizeof(events) / sizeof(events[0]);

            Walker walk;
            walk.Exhaust(State{}, events, kEventCount, 5U);
            const uint64_t exhaustiveEvents = walk.Events;
            Require(exhaustiveEvents == 22ULL + 22ULL * 22ULL + 22ULL * 22ULL * 22ULL +
                                            22ULL * 22ULL * 22ULL * 22ULL + 22ULL * 22ULL * 22ULL * 22ULL * 22ULL,
                    "ZCULL elision proof must visit every event sequence up to length 5");

            // Long deterministic random walk (frames far longer than 5 events).
            State longRun{};
            uint64_t lcg = 0x9E3779B97F4A7C15ULL;
            for (uint32_t i = 0U; i < 2000000U; ++i) {
                lcg = lcg * 6364136223846793005ULL + 1442695040888963407ULL;
                size_t pick = static_cast<size_t>((lcg >> 33U) % (kEventCount * 8U));
                // ResetFrame only once in a while, so that frames get long.
                pick = pick < kEventCount ? pick : pick % (kEventCount - 1U);
                walk.Step(longRun, events[pick]);
            }

            Require(walk.DecisionViolations == 0U,
                    "I1: barrier-or-elided must equal the pre-elision ZCULL barrier decision for every draw");
            Require(walk.SafetyViolations == 0U,
                    "I2: a ZCULL barrier may only be elided while the hardware ZCULL is still invalid");
            Require(walk.FlagViolations == 0U,
                    "I3: CleanSinceInvalidate must never outlive an event that can repopulate ZCULL");
            Require(walk.TargetViolations == 0U, "I4: a depth image switch must always pay its ZCULL barrier");
            Require(walk.StateViolations == 0U,
                    "I5: elision must not change any pre-existing ZCULL tracker state or clear barrier");
            Require(walk.DrawBarriers + walk.ElidedBarriers == walk.RefDrawBarriers &&
                        walk.Census.Emitted() == walk.DrawBarriers + walk.ClearBarriers &&
                        walk.Census.Elided == walk.ElidedBarriers && walk.Census.Clear == walk.ClearBarriers,
                    "I6: the ZCULL census must account for every emitted and every elided barrier");
            Require(walk.ElidedBarriers > 0U && walk.DrawBarriers > 0U && walk.DrawBarriers < walk.RefDrawBarriers,
                    "ZCULL elision proof must exercise both emitted and elided barriers");
            std::printf("zcull elision proof: events=%llu (exhaustive=%llu) ref_draw_barriers=%llu emitted=%llu "
                        "elided=%llu clear_barriers=%llu violations=0\n",
                        static_cast<unsigned long long>(walk.Events),
                        static_cast<unsigned long long>(exhaustiveEvents),
                        static_cast<unsigned long long>(walk.RefDrawBarriers),
                        static_cast<unsigned long long>(walk.DrawBarriers),
                        static_cast<unsigned long long>(walk.ElidedBarriers),
                        static_cast<unsigned long long>(walk.ClearBarriers));

            // Census reasons, one by one.
            PicaZcullBarrierCensus census;
            census.NoteClearBarrier();
            census.NoteDraw({true, false, PicaZcullBarrierReason::Target});
            census.NoteDraw({true, false, PicaZcullBarrierReason::Pending});
            census.NoteDraw({true, false, PicaZcullBarrierReason::FragDepth});
            census.NoteDraw({true, false, PicaZcullBarrierReason::Stencil});
            census.NoteDraw({true, false, PicaZcullBarrierReason::Flip});
            census.NoteDraw({false, true, PicaZcullBarrierReason::FragDepth});
            census.NoteDraw({false, true, PicaZcullBarrierReason::Pending});
            census.NoteDraw({});
            Require(census.Clear == 1U && census.Target == 1U && census.Pending == 1U && census.FragDepth == 1U &&
                        census.Stencil == 1U && census.Flip == 1U && census.Elided == 2U && census.Emitted() == 6U,
                    "ZCULL census counts each emitted barrier under its reason and elided barriers apart");

            // Elision by reason on a fresh frame.
            PicaZcullTracker t;
            t.ResetFrame();
            Require(!t.OnDepthClear(true, kImgA, false, true, 1.0F), "full extremal clear needs no barrier");
            const PicaZcullDrawInfo unsafeStencil = events[7].Info;
            const PicaZcullDrawInfo normalWrite = events[0].Info;
            const PicaZcullDrawInfo fragDepthWrite = events[5].Info;
            const PicaZcullDrawInfo reversedWrite = events[2].Info;
            const auto s1 = t.PrepareDraw(unsafeStencil);
            const auto s2 = t.PrepareDraw(unsafeStencil);
            Require(s1.InvalidateBefore && s1.Reason == PicaZcullBarrierReason::Stencil && s2.Elided &&
                        s2.Reason == PicaZcullBarrierReason::Stencil,
                    "back-to-back unsafe stencil draws without depth write pay one ZCULL barrier");
            const auto n1 = t.PrepareDraw(normalWrite);
            Require(n1.Elided && n1.Reason == PicaZcullBarrierReason::Pending && !t.CleanSinceInvalidate &&
                        !t.PendingInvalidate,
                    "deferred invalidation after a non-repopulating hazard is elided and the early-Z write "
                    "ends the invalid window");
            const auto f1 = t.PrepareDraw(fragDepthWrite);
            Require(f1.InvalidateBefore && f1.Reason == PicaZcullBarrierReason::FragDepth,
                    "gl_FragDepth draw after an early-Z depth write must pay its ZCULL barrier again");
            const auto n2 = t.PrepareDraw(normalWrite);
            const auto r1 = t.PrepareDraw(reversedWrite);
            Require(n2.Elided && r1.InvalidateBefore && r1.Reason == PicaZcullBarrierReason::Flip,
                    "compare direction flip after ZCULL was repopulated must pay its ZCULL barrier");
            const PicaZcullDrawInfo unsafeStencilWrite = events[8].Info;
            const auto w1 = t.PrepareDraw(unsafeStencilWrite);
            const auto w2 = t.PrepareDraw(normalWrite);
            Require(w1.InvalidateBefore && w2.InvalidateBefore && w2.Reason == PicaZcullBarrierReason::Pending,
                    "unsafe stencil draw that writes depth repopulates ZCULL, so its deferred invalidation fires");
            const auto x1 = t.PrepareDraw(fragDepthWrite);
            const auto x2 = t.PrepareDraw(events[12].Info);
            Require(x1.InvalidateBefore && x2.InvalidateBefore && !x2.Elided &&
                        x2.Reason == PicaZcullBarrierReason::Target,
                    "depth image switch is never elided, even right after a ZCULL barrier");
        }

        // 4. PlanPicaViewportDepth invariants (in-range viewport fold; out-of-[0, 1] polygon-offset stays explicit).
        const auto vpDef = PlanPicaViewportDepth(-1.0F, 0.0F, true, 0U, true, true, false);
        Require(vpDef.Folded && vpDef.Near == 0.0F && vpDef.Far == 1.0F && !vpDef.UseDepthBias &&
                    vpDef.DepthBiasUnits == 0.0F,
                "default (-1, 0) Z-buffer depth always folds to [0, 1] without depth bias");
        const auto vpAffine = PlanPicaViewportDepth(-0.5F, 0.25F, true, 0U, false, false, true);
        Require(vpAffine.Folded && std::fabs(vpAffine.Near - 0.25F) < 1e-6F &&
                    std::fabs(vpAffine.Far - 0.75F) < 1e-6F && !vpAffine.UseDepthBias,
                "in-range affine depth (-0.5, 0.25) folds to near=0.25, far=0.75");
        const auto vpFogAffine = PlanPicaViewportDepth(-0.5F, 0.25F, true, 0U, true, false, true);
        Require(vpFogAffine.Folded && std::fabs(vpFogAffine.Near - 0.25F) < 1e-6F &&
                    std::fabs(vpFogAffine.Far - 0.75F) < 1e-6F && !vpFogAffine.UseDepthBias,
                "fogged in-range affine depth (-0.5, 0.25) folds cleanly to viewport [0.25, 0.75]");
        const auto vpRev = PlanPicaViewportDepth(1.0F, 1.0F, true, 0U, false, false, true);
        Require(vpRev.Folded && std::fabs(vpRev.Near - 1.0F) < 1e-6F &&
                    std::fabs(vpRev.Far - 0.0F) < 1e-6F && !vpRev.UseDepthBias,
                "reversed-Z in-range depth (+1.0, 1.0) folds to near=1.0, far=0.0");
        const auto vpNegBias1 = PlanPicaViewportDepth(-1.0F, -1.52587890625e-5F, true, 0U, false, false, true);
        const auto vpNegBias2 = PlanPicaViewportDepth(-1.0F, -4.58e-5F, true, 0U, false, false, true);
        const auto vpPosBias = PlanPicaViewportDepth(-1.0F, 3.0517578125e-5F, true, 0U, false, false, true);
        const auto vpFogBias = PlanPicaViewportDepth(-1.0F, -1.52587890625e-5F, true, 0U, true, false, true);
        const auto vpMaxBias = PlanPicaViewportDepth(-1.0F, -0.015625F, true, 0U, false, false, true);
        Require(!vpNegBias1.Folded && !vpNegBias1.UseDepthBias &&
                    !vpNegBias2.Folded && !vpNegBias2.UseDepthBias &&
                    !vpPosBias.Folded && !vpPosBias.UseDepthBias &&
                    !vpFogBias.Folded && !vpFogBias.UseDepthBias &&
                    !vpMaxBias.Folded && !vpMaxBias.UseDepthBias,
                "out-of-[0, 1] polygon-offset NearPlane draws stay explicit gl_FragDepth until GM20B depth bias is calibrated");
        Require(!PlanPicaViewportDepth(-0.5F, 0.25F, false, 0U, false, false, true).Folded &&
                    !PlanPicaViewportDepth(-1.0F, -1.52587890625e-5F, false, 0U, false, false, true).Folded &&
                    !PlanPicaViewportDepth(-1.0F, -1.52587890625e-5F, false, 0U, false, false, true).UseDepthBias &&
                    !PlanPicaViewportDepth(-0.5F, 0.25F, true, 0U, false, true, true).Folded &&
                    !PlanPicaViewportDepth(-1.0F, -1.52587890625e-5F, true, 0U, false, true, true).Folded &&
                    !PlanPicaViewportDepth(-0.5F, 0.25F, true, 0U, false, false, false).Folded &&
                    !PlanPicaViewportDepth(-1.0F, -1.52587890625e-5F, true, 0U, false, false, false).Folded &&
                    !PlanPicaViewportDepth(-0.5F, 0.25F, true, 3U, false, false, true).Folded &&
                    !PlanPicaViewportDepth(-1.0F, -1.52587890625e-5F, true, 3U, false, false, true).Folded &&
                    !PlanPicaViewportDepth(-1.0F, -0.25F, true, 0U, false, false, true).Folded &&
                    !PlanPicaViewportDepth(-1.0F, -0.25F, true, 0U, false, false, true).UseDepthBias &&
                    !PlanPicaViewportDepth(-1.0F, 1.0F, true, 0U, false, false, true).Folded &&
                    !PlanPicaViewportDepth(-1.0F, 1.0F, true, 0U, false, false, true).UseDepthBias &&
                    !PlanPicaViewportDepth(-0.5F, -1e-5F, true, 0U, false, false, true).Folded &&
                    !PlanPicaViewportDepth(-1.0F, std::numeric_limits<float>::quiet_NaN(), true, 0U, false, false, true).Folded,
                "PlanPicaViewportDepth must reject W-buffer, BeforeDepth, shadow mode, allowNonDefaultFold=false, and out-of-range");

        // 5. PicaRopAlphaThresholdTable exact 256-entry verification + PlanPicaRopAlphaTest.
        const auto& alphaTable = PicaRopAlphaThresholdTable();
        Require(alphaTable[0] == 0.0F, "PicaRopAlphaThresholdTable[0] must be 0.0F");
        for (uint32_t k = 1U; k < 256U; ++k) {
          const float t = alphaTable[k];
          const float prev = std::nextafterf(t, 0.0F);
          Require(static_cast<int>(t * 255.0F) == static_cast<int>(k) &&
                      static_cast<int>(prev * 255.0F) < static_cast<int>(k),
                  "PicaRopAlphaThresholdTable[k] must be exact smallest float with int(t*255) >= k");
        }
        const auto ropGt = PlanPicaRopAlphaTest(true, true, C::Greater, 128U, false, false, 0U, false);
        Require(ropGt.HandledByRop && ropGt.DkAlphaCompareOp == 7U && ropGt.AlphaRef == alphaTable[129],
                "ROP alpha Greater(128) must map to DkCompareOp_Gequal with table[129]");
        const auto ropGt255 = PlanPicaRopAlphaTest(true, true, C::Greater, 255U, false, false, 0U, false);
        Require(ropGt255.HandledByRop && ropGt255.DkAlphaCompareOp == 1U,
                "ROP alpha Greater(255) must map to DkCompareOp_Never");
        const auto ropLe255 = PlanPicaRopAlphaTest(true, true, C::LessOrEqual, 255U, false, false, 0U, false);
        Require(ropLe255.HandledByRop && ropLe255.DkAlphaCompareOp == 8U,
                "ROP alpha LessOrEqual(255) must map to DkCompareOp_Always");
        const auto ropLt0 = PlanPicaRopAlphaTest(true, true, C::Less, 0U, false, false, 0U, false);
        Require(ropLt0.HandledByRop && ropLt0.DkAlphaCompareOp == 1U,
                "ROP alpha Less(0) must map to DkCompareOp_Never");
        const auto ropGe0 = PlanPicaRopAlphaTest(true, true, C::GreaterOrEqual, 0U, false, false, 0U, false);
        const auto ropGe0Az = PlanPicaRopAlphaTest(true, true, C::GreaterOrEqual, 0U, false, false, 0U, true);
        Require(ropGe0.HandledByRop && ropGe0.DkAlphaCompareOp == 8U &&
                    ropGe0Az.HandledByRop && ropGe0Az.DkAlphaCompareOp == 5U && ropGe0Az.AlphaRef == 0.0F,
                "ROP alpha GreaterOrEqual(0) must preserve alphaZeroDrop when active");
        Require(!PlanPicaRopAlphaTest(true, true, C::Greater, 128U, /*depthWrite=*/true, false, 0U, false).HandledByRop &&
                    !PlanPicaRopAlphaTest(true, true, C::Greater, 128U, false, /*stencilWrites=*/true, 0U, false).HandledByRop &&
                    !PlanPicaRopAlphaTest(false, true, C::Greater, 128U, false, false, 0U, false).HandledByRop &&
                    !PlanPicaRopAlphaTest(true, true, C::Less, 128U, false, false, 0U, /*alphaZeroDrop=*/true).HandledByRop &&
                    !PlanPicaRopAlphaTest(true, true, C::Equal, 128U, false, false, 0U, false).HandledByRop,
                "PlanPicaRopAlphaTest must reject depth/stencil writers, shader-discard, Equal, and alphaZeroDrop+Less");
      }

      // Wave 21C: Smooth2dArtwork routing & key separation, HiddenTransitionActive
      // burst gating, Lean SMAA+post predicate, and mip-pyramid budget accounting.
      {
        // 1. Smooth2dArtwork routing & static/L1 key separation.
        Require(ShouldUseSmooth2dArtworkScaleForce(
                    /*enabled=*/true, /*is2dUi=*/true, /*isRenderTarget=*/false, 256U, 256U,
                    /*hasReplacement=*/false, /*allowLargeUnreplaced2d=*/true, /*nativeFormat=*/12U,
                    /*isDynamic=*/false, /*nativeMipLevels=*/1U),
                "effectiveIs2dUi large unreplaced 2D artwork routes to Smooth2dArtwork shader");
        Require(!ShouldUseSmooth2dArtworkScaleForce(
                    /*enabled=*/true, /*is2dUi=*/false, /*isRenderTarget=*/false, 256U, 256U,
                    /*hasReplacement=*/false, /*allowLargeUnreplaced2d=*/true, /*nativeFormat=*/12U,
                    /*isDynamic=*/false, /*nativeMipLevels=*/1U),
                "3D world textures stay on xBRZ Freescale (Smooth2dArtwork=false)");
        Require(!ShouldUseSmooth2dArtworkScaleForce(
                    /*enabled=*/true, /*is2dUi=*/true, /*isRenderTarget=*/false, 256U, 256U,
                    /*hasReplacement=*/false, /*allowLargeUnreplaced2d=*/false, /*nativeFormat=*/12U,
                    /*isDynamic=*/false, /*nativeMipLevels=*/1U),
                "2D artwork requires allowLargeUnreplaced2d");
        Require(!ShouldUseSmooth2dArtworkScaleForce(
                    /*enabled=*/true, /*is2dUi=*/true, /*isRenderTarget=*/false, 256U, 256U,
                    /*hasReplacement=*/true, /*allowLargeUnreplaced2d=*/true, /*nativeFormat=*/12U,
                    /*isDynamic=*/false, /*nativeMipLevels=*/1U),
                "replaced 2D textures do not route to Smooth2dArtwork");
        Require(!ShouldUseSmooth2dArtworkScaleForce(
                    /*enabled=*/true, /*is2dUi=*/true, /*isRenderTarget=*/false, 1024U, 512U,
                    /*hasReplacement=*/false, /*allowLargeUnreplaced2d=*/true, /*nativeFormat=*/12U,
                    /*isDynamic=*/false, /*nativeMipLevels=*/1U),
                "panoramic >512 fallback-2D backdrops stay on xBRZ Freescale");
        Require(!ShouldUseSmooth2dArtworkScaleForce(
                    /*enabled=*/true, /*is2dUi=*/true, /*isRenderTarget=*/false, 256U, 256U,
                    /*hasReplacement=*/false, /*allowLargeUnreplaced2d=*/true, /*nativeFormat=*/12U,
                    /*isDynamic=*/false, /*nativeMipLevels=*/3U),
                "mipmapped fallback-2D world textures stay on xBRZ Freescale");
        Require(!ShouldUseSmooth2dArtworkScaleForce(
                    /*enabled=*/true, /*is2dUi=*/true, /*isRenderTarget=*/false, 256U, 256U,
                    /*hasReplacement=*/false, /*allowLargeUnreplaced2d=*/true, /*nativeFormat=*/5U,
                    /*isDynamic=*/false, /*nativeMipLevels=*/1U),
                "font/mask 2D formats do not route to Smooth2dArtwork");

        const uint8_t clampWrap = PicaScaleForceWrapFlags(PicaWrap::ClampToEdge, PicaWrap::ClampToEdge);
        const PicaScaleForceStaticKey sfWorldKey{0xABCD1234ULL, 0U, 256U, 256U, 12U, clampWrap, 4U, false};
        const PicaScaleForceStaticKey sfArtKey{0xABCD1234ULL, 0U, 256U, 256U, 12U, clampWrap, 4U, true};
        const PicaScaleForceStaticKeyHash sfHash{};
        Require(!(sfWorldKey == sfArtKey) && sfHash(sfWorldKey) != sfHash(sfArtKey),
                "PicaScaleForceStaticKey encodes Smooth2dArtwork mode bit in equality and hash");
        Require(PackPicaTextureKeyMode(3U, 0, false) != PackPicaTextureKeyMode(3U, 0, true),
                "PackPicaTextureKeyMode separates Smooth2dArtwork from xBRZ in texture L1 key");

        // 2. HiddenTransitionActive gating for SceneTransitionSync bursts.
        SceneTransitionSyncTracker tr;
        Require(tr.Observe({.StageChanged = true}) && !tr.HiddenTransitionActive(),
                "visible StageChanged arms tracker without hidden transition flag");
        Require(!ShouldResetPackMissQuarantineForTransition(tr.HiddenTransitionActive(), false),
                "visible StageChanged must not wipe pack miss quarantine");
        Require(ResolveTransitionPackResolvesPerFrame(false, false, tr.HiddenTransitionActive(), false, false,
                                                      kNormalPackResolvesPerFrame) == kNormalPackResolvesPerFrame,
                "visible StageChanged must not spike pack resolves to 64/frame");
        Require(!ShouldWakeTransitionDecodeWorker(false, tr.HiddenTransitionActive(), false),
                "visible StageChanged must not wake 3rd transition decode worker");

        tr.Reset();
        Require(tr.Observe({.FsReadBytesDelta = SceneTransitionSyncTracker::kFsBurstBytesThreshold}) &&
                    !tr.HiddenTransitionActive(),
                "visible FS read burst does not set HiddenTransitionActive");
        Require(!ShouldResetPackMissQuarantineForTransition(tr.HiddenTransitionActive(), false) &&
                    ResolveTransitionPackResolvesPerFrame(false, false, tr.HiddenTransitionActive(), false, true,
                                                          kNormalPackResolvesPerFrame) ==
                        kNormalModernPackResolvesPerFrame &&
                    !ShouldWakeTransitionDecodeWorker(false, tr.HiddenTransitionActive(), false),
                "visible FS burst keeps quarantine intact, normal modern resolve pacing, and 3rd worker asleep");

        tr.Reset();
        Require(tr.Observe({.UpperFadeActive = true}) && tr.HiddenTransitionActive(),
                "UpperFadeActive enables HiddenTransitionActive");
        Require(ShouldResetPackMissQuarantineForTransition(tr.HiddenTransitionActive(), false) &&
                    ResolveTransitionPackResolvesPerFrame(false, false, tr.HiddenTransitionActive(), false, false,
                                                          kNormalPackResolvesPerFrame) ==
                        kTransitionSyncPackResolvesPerFrame &&
                    ShouldWakeTransitionDecodeWorker(false, tr.HiddenTransitionActive(), false),
                "hidden UpperFadeActive enables quarantine reset, 64/frame resolves, and 3rd decode worker");

        tr.Reset();
        Require(tr.Observe({.LoadingPhase = true}) && tr.HiddenTransitionActive(),
                "LoadingPhase enables HiddenTransitionActive");
        Require(ShouldResetPackMissQuarantineForTransition(tr.HiddenTransitionActive(), false) &&
                    ResolveTransitionPackResolvesPerFrame(false, false, tr.HiddenTransitionActive(), false, false,
                                                          kNormalPackResolvesPerFrame) ==
                        kTransitionSyncPackResolvesPerFrame &&
                    ShouldWakeTransitionDecodeWorker(false, tr.HiddenTransitionActive(), false),
                "hidden LoadingPhase enables quarantine reset, 64/frame resolves, and 3rd decode worker");
        Require(ShouldResetPackMissQuarantineForTransition(false, true) &&
                    ResolveTransitionPackResolvesPerFrame(false, true, false, false, false,
                                                          kNormalPackResolvesPerFrame) ==
                        kTransitionCurtainDrainPackResolvesPerFrame &&
                    ShouldWakeTransitionDecodeWorker(true, false, false),
                "curtain drain enables quarantine reset, 128/frame resolves, and 3rd decode worker");

        // 3. Lean <=24-GPR fused SMAA + post selection predicate.
        const PicaScanoutUvParams leanUv{};
        const PicaPostTuning sm3dlHandheld =
            ParsePicaPostTuning("look=neutral vib=0.18 cas=0.35 bloom=0.25 gi=0.20 lr=0.0");
        const PicaScanoutPostParams leanSmaaParams = BuildPicaScanoutPostParams(
            leanUv, /*fxaa=*/false, /*grade=*/true, /*bloom=*/true, sm3dlHandheld, /*sharpen=*/true);
        Require(CanUseLeanSmaaPostPass(leanSmaaParams, /*hasLeanShader=*/true),
                "CanUseLeanSmaaPostPass selects lean shader when ao=0, lightroom=0, casfar=0, gamma=1");
        Require(CanUseLeanSmaaPostPass(/*aoActive=*/false, /*lightroomActive=*/false, 0.0F, 1.0F, true),
                "CanUseLeanSmaaPostPass scalar overload accepts clean handheld SMAA+post state");

        PicaScanoutPostParams smaaWithAo = leanSmaaParams;
        smaaWithAo.AoStrength = 0.35F;
        Require(!CanUseLeanSmaaPostPass(smaaWithAo, true),
                "CanUseLeanSmaaPostPass rejects active AO strength");

        PicaScanoutPostParams smaaWithShine = leanSmaaParams;
        smaaWithShine.AoShine = 0.20F;
        Require(!CanUseLeanSmaaPostPass(smaaWithShine, true),
                "CanUseLeanSmaaPostPass rejects active AO convex shine");

        PicaScanoutPostParams smaaWithLr = leanSmaaParams;
        smaaWithLr.Lightroom = 1.0F;
        Require(!CanUseLeanSmaaPostPass(smaaWithLr, true),
                "CanUseLeanSmaaPostPass rejects active Lightroom");

        PicaScanoutPostParams smaaWithCasFar = leanSmaaParams;
        smaaWithCasFar.CasFarFade = 0.50F;
        Require(!CanUseLeanSmaaPostPass(smaaWithCasFar, true),
                "CanUseLeanSmaaPostPass rejects active casFar");

        PicaScanoutPostParams smaaWithGamma = leanSmaaParams;
        smaaWithGamma.Gamma = 1.15F;
        Require(!CanUseLeanSmaaPostPass(smaaWithGamma, true),
                "CanUseLeanSmaaPostPass rejects non-unit gamma");

        PicaScanoutPostParams smaaWithDebug = leanSmaaParams;
        smaaWithDebug.AoDebug = 1.0F;
        Require(!CanUseLeanSmaaPostPass(smaaWithDebug, true),
                "CanUseLeanSmaaPostPass rejects active debug view");

        Require(!CanUseLeanSmaaPostPass(leanSmaaParams, false),
                "CanUseLeanSmaaPostPass rejects missing lean shader");

        // 4. Mip-pyramid pixel budget accounting.
        Require(ComputePicaScaleForceMipPyramidPixels(512U, 512U, 1U) == 0U &&
                    ComputePicaScaleForceMipPyramidPixels(0U, 512U, 5U) == 0U,
                "single-mip or empty ScaleForce target charges 0 mip-pyramid pixels");
        // 512x512 with 5 mips: 256^2 + 128^2 + 64^2 + 32^2 = 87,040 (~base/3).
        const uint64_t mips512 = ComputePicaScaleForceMipPyramidPixels(512U, 512U, 5U);
        Require(mips512 == (256ULL * 256ULL + 128ULL * 128ULL + 64ULL * 64ULL + 32ULL * 32ULL),
                "ComputePicaScaleForceMipPyramidPixels matches exact Mip 1..4 area sum");
        // 256x256 with 4 mips: 128^2 + 64^2 + 32^2 = 21,504.
        const uint64_t mips256 = ComputePicaScaleForceMipPyramidPixels(256U, 256U, 4U);
        Require(mips256 == (128ULL * 128ULL + 64ULL * 64ULL + 32ULL * 32ULL),
                "ComputePicaScaleForceMipPyramidPixels matches 256x256 4-mip area sum");
        Require(ComputePicaScaleForceAreaMipPixels(65536ULL, 1U) == 0U &&
                    ComputePicaScaleForceAreaMipPixels(65536ULL, 3U) == (16384ULL + 4096ULL),
                "ComputePicaScaleForceAreaMipPixels computes exact partial dynamic mip area");

        // Verify handheld budget (262,144 px) fits 3x 256x256 mipmapped jobs
        // (3 * (65,536 + 21,504) = 261,120 <= 262,144) and defers the 4th
        // (which previously slipped in when mip pixels went uncounted!).
        PicaScaleForceFrameBudget budget;
        budget.BeginFrame(/*docked=*/false, /*opaqueBlackout=*/false);
        const uint64_t job256WithMips = (256ULL * 256ULL) + mips256;
        Require(budget.TryConsume(job256WithMips) &&
                    budget.TryConsume(job256WithMips) &&
                    budget.TryConsume(job256WithMips) &&
                    !budget.TryConsume(job256WithMips),
                "mip-pyramid accounting caps 4x 256x256 mipmapped burst to 3/frame on handheld instead of 4");
      }

      // Wave 22-BumpDrsArtEtc2: bump/HILO8 upscaler exclusion, visible-frame
      // vs hidden-transition ScaleForce static throttling, and Deko3D ETC2 policy.
      {
        using Fast::Deko3d::ComputePicaBumpTextureSlotMask;
        using Fast::Deko3d::IsPicaScaleForceNonColorDataFormat;
        using Fast::Deko3d::PicaScaleForceFrameBudget;
        using Fast::Deko3d::kPicaScaleForceMaxPassesBlackout;
        using Fast::Deko3d::kPicaScaleForceMaxPixelsBlackoutDocked;
        using Fast::Deko3d::kPicaScaleForceMaxPixelsBlackoutHandheld;
        using Fast::Deko3d::kPicaScaleForceVisibleStaticMaxPasses;
        using Fast::Deko3d::kPicaScaleForceVisibleStaticMaxPixels;

        // 1. Bump-map and HILO8 (format 6) exclusion across ScaleForce & CPU upscalers.
        Require(IsPicaScaleForceNonColorDataFormat(6U) &&
                    !IsPicaScaleForceNonColorDataFormat(0U) &&
                    !IsPicaScaleForceNonColorDataFormat(5U) &&
                    !IsPicaScaleForceNonColorDataFormat(12U) &&
                    !IsPicaScaleForceNonColorDataFormat(13U),
                "IsPicaScaleForceNonColorDataFormat identifies HILO8 (format 6) only");

        Require(!ShouldGpuScaleForceTexture(
                    /*enabled=*/true, /*is2dUi=*/false, /*isRenderTarget=*/false, 128U, 128U,
                    /*hasReplacement=*/false, 0U, 0U, /*allowLargeUnreplaced2d=*/false, /*nativeFormat=*/6U,
                    /*isDynamic=*/false, /*nativeMipLevels=*/1U, /*isBumpMap=*/false) &&
                    !ShouldGpuScaleForceTexture(
                        /*enabled=*/true, /*is2dUi=*/false, /*isRenderTarget=*/false, 128U, 128U,
                        /*hasReplacement=*/true, 128U, 128U, /*allowLargeUnreplaced2d=*/false, /*nativeFormat=*/6U,
                        /*isDynamic=*/false, /*nativeMipLevels=*/1U, /*isBumpMap=*/false) &&
                    !ShouldGpuScaleForceTexture(
                        /*enabled=*/true, /*is2dUi=*/true, /*isRenderTarget=*/false, 256U, 256U,
                        /*hasReplacement=*/false, 0U, 0U, /*allowLargeUnreplaced2d=*/true, /*nativeFormat=*/6U,
                        /*isDynamic=*/false, /*nativeMipLevels=*/1U, /*isBumpMap=*/false),
                "ShouldGpuScaleForceTexture excludes HILO8 native, 1.0x replacement, and 2D textures");

        Require(!ShouldGpuScaleForceTexture(
                    /*enabled=*/true, /*is2dUi=*/false, /*isRenderTarget=*/false, 128U, 128U,
                    /*hasReplacement=*/false, 0U, 0U, /*allowLargeUnreplaced2d=*/false, /*nativeFormat=*/0U,
                    /*isDynamic=*/false, /*nativeMipLevels=*/1U, /*isBumpMap=*/true) &&
                    !ShouldGpuScaleForceTexture(
                        /*enabled=*/true, /*is2dUi=*/false, /*isRenderTarget=*/false, 128U, 128U,
                        /*hasReplacement=*/true, 128U, 128U, /*allowLargeUnreplaced2d=*/false, /*nativeFormat=*/12U,
                        /*isDynamic=*/false, /*nativeMipLevels=*/1U, /*isBumpMap=*/true) &&
                    ShouldGpuScaleForceTexture(
                        /*enabled=*/true, /*is2dUi=*/false, /*isRenderTarget=*/false, 128U, 128U,
                        /*hasReplacement=*/false, 0U, 0U, /*allowLargeUnreplaced2d=*/false, /*nativeFormat=*/12U,
                        /*isDynamic=*/false, /*nativeMipLevels=*/1U, /*isBumpMap=*/false),
                "ShouldGpuScaleForceTexture excludes bump-mapped color textures (native & 1.0x pack) while keeping non-bump color textures");

        Require(!ShouldUseSmooth2dArtworkScaleForce(
                    /*enabled=*/true, /*is2dUi=*/true, /*isRenderTarget=*/false, 256U, 256U,
                    /*hasReplacement=*/false, /*allowLargeUnreplaced2d=*/true, /*nativeFormat=*/6U,
                    /*isDynamic=*/false, /*nativeMipLevels=*/1U, /*isBumpMap=*/false) &&
                    !ShouldUseSmooth2dArtworkScaleForce(
                        /*enabled=*/true, /*is2dUi=*/true, /*isRenderTarget=*/false, 256U, 256U,
                        /*hasReplacement=*/false, /*allowLargeUnreplaced2d=*/true, /*nativeFormat=*/12U,
                        /*isDynamic=*/false, /*nativeMipLevels=*/1U, /*isBumpMap=*/true) &&
                    ShouldUseSmooth2dArtworkScaleForce(
                        /*enabled=*/true, /*is2dUi=*/true, /*isRenderTarget=*/false, 256U, 256U,
                        /*hasReplacement=*/false, /*allowLargeUnreplaced2d=*/true, /*nativeFormat=*/12U,
                        /*isDynamic=*/false, /*nativeMipLevels=*/1U, /*isBumpMap=*/false),
                "ShouldUseSmooth2dArtworkScaleForce excludes HILO8 and bump maps");

        Fast::Renderer3ds::PicaFragmentFeatureView bumpFeatures{};
        Require(ComputePicaBumpTextureSlotMask(bumpFeatures) == 0U,
                "ComputePicaBumpTextureSlotMask returns 0 when lighting is disabled");
        bumpFeatures.FragmentLightingEnabled = true;
        bumpFeatures.FragmentLighting.SchemaVersion =
            Fast::Renderer3ds::kPicaFragmentLightingLayoutSchemaVersion;
        bumpFeatures.FragmentLighting.BumpMode = Fast::Renderer3ds::PicaFragmentLightingBumpMode::None;
        bumpFeatures.FragmentLighting.BumpTextureUnit = 1U;
        Require(ComputePicaBumpTextureSlotMask(bumpFeatures) == 0U,
                "ComputePicaBumpTextureSlotMask returns 0 when BumpMode is None");
        bumpFeatures.FragmentLighting.BumpMode = Fast::Renderer3ds::PicaFragmentLightingBumpMode::NormalMap;
        Require(ComputePicaBumpTextureSlotMask(bumpFeatures) == 0x02U,
                "ComputePicaBumpTextureSlotMask sets slot 1 bit for NormalMap on unit 1");
        bumpFeatures.FragmentLighting.BumpMode = Fast::Renderer3ds::PicaFragmentLightingBumpMode::TangentMap;
        bumpFeatures.FragmentLighting.BumpTextureUnit = 2U;
        Require(ComputePicaBumpTextureSlotMask(bumpFeatures) == 0x04U,
                "ComputePicaBumpTextureSlotMask sets slot 2 bit for TangentMap on unit 2");
        bumpFeatures.FragmentLighting.BumpTextureUnit = 3U;
        Require(ComputePicaBumpTextureSlotMask(bumpFeatures) == 0U,
                "ComputePicaBumpTextureSlotMask ignores out-of-range procedural unit 3");

        Require(Fast::Sm3dl::PicaUiUpscaleFactor(128U, 128U, 1U, 6U) == 1U &&
                    Fast::Sm3dl::PicaUiUpscaleFactor(128U, 128U, 1U, 0U) == 4U &&
                    Fast::Sm3dl::PicaWorldUpscaleFactor(128U, 128U, 1U, 6U) == 1U &&
                    Fast::Sm3dl::PicaWorldUpscaleFactor(128U, 128U, 1U, 0U) == 4U,
                "PicaUiUpscaleFactor and PicaWorldUpscaleFactor return 1x for HILO8 (format 6)");

        // 2. Visible-frame vs hidden-transition ScaleForce static-world budget throttling.
        PicaScaleForceFrameBudget visHh{};
        visHh.BeginFrame(/*docked=*/false, /*opaqueBlackout=*/false);
        Require(!visHh.HiddenTransition() &&
                    visHh.MaxStaticWorldPasses() == Fast::Deko3d::kPicaScaleForceVisibleStaticMaxPassesHandheld &&
                    visHh.MaxStaticWorldPasses() == 1U &&
                    visHh.MaxStaticWorldPixels() == Fast::Deko3d::kPicaScaleForceVisibleStaticMaxPixelsHandheld &&
                    visHh.MaxStaticWorldPixels() == 128ULL * 1024ULL,
                "visible handheld ScaleForce static budget caps at 1 pass and 128 Kpx");
        const uint64_t static256Mips = (256ULL * 256ULL) + ComputePicaScaleForceMipPyramidPixels(256U, 256U, 4U);
        const uint64_t static128Mips = (128ULL * 128ULL) + ComputePicaScaleForceMipPyramidPixels(128U, 128U, 3U);
        Require(visHh.TryConsumeStaticWorld(static256Mips) &&
                    !visHh.TryConsumeStaticWorld(static128Mips) &&
                    visHh.UsedStaticWorldPasses() == 1U,
                "visible handheld static world burst caps at 1 texture per frame");
        // Smooth 2D artwork panels stay responsive even after static-world pass cap is reached.
        Require(visHh.TryConsume(64ULL * 1024ULL) && visHh.UsedPasses() == 2U,
                "smooth 2D artwork ScaleForce stays responsive after static world pass cap");

        // Heavy native texture-creation or geometry-burst deferral for visible handheld static ScaleForce.
        static_assert(!Fast::Deko3d::ShouldDeferVisibleStaticScaleForce(
            false, false, Fast::Deko3d::kDeferOptionalUploadNativeTexNs - 1ULL, 0U));
        static_assert(Fast::Deko3d::ShouldDeferVisibleStaticScaleForce(
            false, false, Fast::Deko3d::kDeferOptionalUploadNativeTexNs, 0U));
        static_assert(Fast::Deko3d::ShouldDeferVisibleStaticScaleForce(
            false, false, 0U, Fast::Deko3d::kDeferOptionalUploadGeometryBytes));
        static_assert(!Fast::Deko3d::ShouldDeferVisibleStaticScaleForce(
            true, false, Fast::Deko3d::kDeferOptionalUploadNativeTexNs * 10ULL,
            Fast::Deko3d::kDeferOptionalUploadGeometryBytes * 4ULL));
        static_assert(!Fast::Deko3d::ShouldDeferVisibleStaticScaleForce(
            false, true, Fast::Deko3d::kDeferOptionalUploadNativeTexNs * 10ULL,
            Fast::Deko3d::kDeferOptionalUploadGeometryBytes * 4ULL));

        PicaScaleForceFrameBudget visDocked{};
        visDocked.BeginFrame(/*docked=*/true, /*opaqueBlackout=*/false);
        Require(!visDocked.HiddenTransition() &&
                    visDocked.MaxStaticWorldPasses() == 2U &&
                    visDocked.MaxStaticWorldPixels() == 256ULL * 1024ULL &&
                    visDocked.MaxPixels() == 384ULL * 1024ULL,
                "visible docked keeps tight 2-pass / 256 Kpx static world cap while preserving 384 Kpx total budget");
        const uint64_t static512Mips = (512ULL * 512ULL) + ComputePicaScaleForceMipPyramidPixels(512U, 512U, 5U);
        Require(visDocked.TryConsumeStaticWorld(static512Mips) &&
                    !visDocked.TryConsumeStaticWorld(static128Mips) &&
                    visDocked.UsedStaticWorldPasses() == 1U,
                "single 512x512 mipmapped static world texture consumes visible static budget without stacking");

        visDocked.BeginFrame(/*docked=*/true, /*opaqueBlackout=*/false);
        Require(visDocked.TryConsumeStaticWorld(static128Mips) &&
                    visDocked.TryConsumeStaticWorld(static128Mips) &&
                    !visDocked.TryConsumeStaticWorld(static128Mips) &&
                    visDocked.TryConsume(128ULL * 1024ULL),
                "visible docked caps small static world textures at 2/frame while keeping smooth 2D/dynamic responsive");

        PicaScaleForceFrameBudget hiddenHh{};
        hiddenHh.BeginFrame(/*docked=*/false, /*opaqueBlackout=*/true);
        Require(hiddenHh.HiddenTransition() &&
                    hiddenHh.MaxStaticWorldPasses() == kPicaScaleForceMaxPassesBlackout &&
                    hiddenHh.MaxStaticWorldPixels() == kPicaScaleForceMaxPixelsBlackoutHandheld,
                "hidden transition handheld restores full blackout static pass/pixel budget");
        for (uint32_t i = 0U; i < kPicaScaleForceMaxPassesBlackout; ++i) {
          Require(hiddenHh.TryConsumeStaticWorld(static128Mips),
                  "hidden transition drains full 8-pass static world burst per frame");
        }
        Require(!hiddenHh.TryConsumeStaticWorld(static128Mips),
                "hidden transition stops cleanly at blackout pass cap");

        PicaScaleForceFrameBudget hiddenDocked{};
        hiddenDocked.BeginFrame(/*docked=*/true, /*opaqueBlackout=*/true);
        Require(hiddenDocked.HiddenTransition() &&
                    hiddenDocked.MaxStaticWorldPasses() == kPicaScaleForceMaxPassesBlackout &&
                    hiddenDocked.MaxStaticWorldPixels() == kPicaScaleForceMaxPixelsBlackoutDocked,
                "hidden transition docked restores full 8-pass / 512 Kpx static budget");

        // 3. Deko3D hardware RGB_ETC2 policy: default ON, config/deko3d_etc2 & config/gl_etc2 overrides.
        Require(Fast::Sm3dl::ResolvePicaDeko3dEtc2Enabled(false, "", false, ""),
                "Deko3D ETC2 defaults ON when no override config is present");
        Require(!Fast::Sm3dl::ResolvePicaDeko3dEtc2Enabled(true, "0", false, "") &&
                    !Fast::Sm3dl::ResolvePicaDeko3dEtc2Enabled(true, "  0\n", false, "") &&
                    !Fast::Sm3dl::ResolvePicaDeko3dEtc2Enabled(true, "false", false, ""),
                "config/deko3d_etc2=0 disables Deko3D ETC2");
        Require(Fast::Sm3dl::ResolvePicaDeko3dEtc2Enabled(true, "1", false, "") &&
                    Fast::Sm3dl::ResolvePicaDeko3dEtc2Enabled(true, "", false, ""),
                "config/deko3d_etc2=1 or empty enables Deko3D ETC2");
        Require(!Fast::Sm3dl::ResolvePicaDeko3dEtc2Enabled(false, "", true, "0") &&
                    Fast::Sm3dl::ResolvePicaDeko3dEtc2Enabled(false, "", true, "1"),
                "config/gl_etc2=0 disables Deko3D ETC2 when deko3d_etc2 is absent");
        Require(Fast::Sm3dl::ResolvePicaDeko3dEtc2Enabled(true, "1", true, "0") &&
                    !Fast::Sm3dl::ResolvePicaDeko3dEtc2Enabled(true, "0", true, "1"),
                "config/deko3d_etc2 takes precedence over config/gl_etc2");
        if (std::getenv("SM3DL_DEKO3D_ETC2") == nullptr && std::getenv("SM3DL_GL_ETC2") == nullptr) {
          Require(Fast::Sm3dl::PicaDeko3dEtc2Enabled() && !Fast::Sm3dl::PicaEtc2UploadEnabled(),
                  "PicaDeko3dEtc2Enabled defaults true while legacy OpenGL PicaEtc2UploadEnabled defaults false");
        }

        // 4. Wave 23 Pillar 2: RG16F combined Lighting+Fog LUT, fallback slots,
        //    kShaderStageFlagFloatLut / kShaderStageFlagCompactFragmentUbo, and
        //    compact v10 fragment UBO (-1,024 B/draw) layout + dedup isolation.
        {
          // (a) Dedicated fallback slot invariants (kFallbackIntegerImage == 1U untouched!).
          Require(kPicaFallbackColorImageSlot == 0U &&
                      kPicaFallbackIntegerImageSlot == 1U &&
                      kPicaFallbackFloatLutImageSlot == 2U &&
                      kPicaReservedImageSlots == 3U,
                  "fallback slots must preserve integer=1 and add dedicated floatLut=2 with reserved=3");
          Require(HalfBitsToFloat(static_cast<uint16_t>(kPicaFloatLutIdentityTexel & 0xFFFFU)) == 1.0F &&
                      HalfBitsToFloat(static_cast<uint16_t>(kPicaFloatLutIdentityTexel >> 16U)) == 0.0F,
                  "kPicaFloatLutIdentityTexel must decode to (1.0h, 0.0h)");

          // (b) RG16F Lighting + Fog LUT encode/decode accuracy, including steep
          //     fog slope [-2.001, +2.001] with ZERO clamping!
          std::vector<uint32_t> lightingEntries(24U * 256U, 0U);
          auto packPicaLutWord = [](uint32_t val12, uint32_t mag11, bool neg) -> uint32_t {
            return (val12 & 0xFFFU) | ((mag11 & 0x7FFU) << 12U) | (neg ? 0x800000U : 0U);
          };
          lightingEntries[0U] = packPicaLutWord(0U, 0U, false);
          lightingEntries[1U] = packPicaLutWord(1U, 1U, true);
          lightingEntries[2U] = packPicaLutWord(2048U, 1024U, false);
          lightingEntries[3U] = packPicaLutWord(4095U, 2047U, true);
          lightingEntries[23U * 256U + 255U] = packPicaLutWord(4095U, 2047U, false);

          std::array<float, 256U> fogEntries{};
          for (size_t i = 0U; i < 128U; ++i) {
            fogEntries[i * 2U] = static_cast<float>(i) / 127.0F;
            fogEntries[i * 2U + 1U] = 0.0F;
          }
          // Steepest legal PICA fog slopes: -4096/2047 (~-2.000977) and +4095/2047 (~+2.000488).
          fogEntries[0U] = 1.0F;
          fogEntries[1U] = -4096.0F / 2047.0F;
          fogEntries[2U] = 0.0F;
          fogEntries[3U] = 4095.0F / 2047.0F;
          // 50% scaled steep fog slope
          fogEntries[4U] = 0.5F + 0.5F * 0.25F;
          fogEntries[5U] = (-4096.0F / 2047.0F) * 0.5F;
          // Entry 127 replicated into cols 128..255
          fogEntries[127U * 2U] = 0.25F;
          fogEntries[127U * 2U + 1U] = -1.75F;

          std::vector<uint32_t> rg16f(kPicaFloatLutTexelCount, 0U);
          EncodePicaFloatLut256x25(lightingEntries, fogEntries, rg16f.data());
          const auto unpackTexel = [](uint32_t texel) -> std::pair<float, float> {
            return {HalfBitsToFloat(static_cast<uint16_t>(texel & 0xFFFFU)),
                    HalfBitsToFloat(static_cast<uint16_t>(texel >> 16U))};
          };
          const auto [lv0, ld0] = unpackTexel(rg16f[0U]);
          const auto [lv1, ld1] = unpackTexel(rg16f[1U]);
          const auto [lv2, ld2] = unpackTexel(rg16f[2U]);
          const auto [lv3, ld3] = unpackTexel(rg16f[3U]);
          const auto [lvEnd, ldEnd] = unpackTexel(rg16f[23U * 256U + 255U]);
          Require(lv0 == 0.0F && ld0 == 0.0F &&
                      std::abs(lv1 - (1.0F / 4095.0F)) < 1.0e-5F &&
                      std::abs(ld1 - (-1.0F / 2047.0F)) < 1.0e-5F &&
                      std::abs(lv2 - (2048.0F / 4095.0F)) < 5.0e-4F &&
                      std::abs(ld2 - (1024.0F / 2047.0F)) < 5.0e-4F &&
                      std::abs(lv3 - 1.0F) < 1.0e-5F && std::abs(ld3 - (-1.0F)) < 1.0e-5F &&
                      std::abs(lvEnd - 1.0F) < 1.0e-5F && std::abs(ldEnd - 1.0F) < 1.0e-5F,
                  "RG16F lighting LUT rows 0..23 must decode accurately within FP16 precision");

          const size_t fogBase = kPicaFloatLutFogRow * kPicaFloatLutWidth;
          const auto [fv0, fd0] = unpackTexel(rg16f[fogBase + 0U]);
          const auto [fv1, fd1] = unpackTexel(rg16f[fogBase + 1U]);
          const auto [fv2, fd2] = unpackTexel(rg16f[fogBase + 2U]);
          const auto [fv127, fd127] = unpackTexel(rg16f[fogBase + 127U]);
          const auto [fv255, fd255] = unpackTexel(rg16f[fogBase + 255U]);
          Require(fv0 == 1.0F && fd0 < -1.99F && std::abs(fd0 - (-4096.0F / 2047.0F)) < 2.0e-3F &&
                      fv1 == 0.0F && fd1 > 1.99F && std::abs(fd1 - (4095.0F / 2047.0F)) < 2.0e-3F &&
                      std::abs(fv2 - 0.625F) < 1.0e-3F && std::abs(fd2 - (-1.0004885F)) < 2.0e-3F &&
                      fv127 == 0.25F && fd127 == -1.75F &&
                      fv255 == fv127 && fd255 == fd127,
                  "RG16F fog LUT row 24 must preserve steep [-2.001, +2.001] slopes without clamping and replicate col 127");

          // Empty lighting / empty fog fills identity (1.0h, 0.0h) cleanly.
          std::vector<uint32_t> emptyRg16f(kPicaFloatLutTexelCount, 0U);
          EncodePicaFloatLut256x25({}, {}, emptyRg16f.data());
          Require(emptyRg16f[0U] == kPicaFloatLutIdentityTexel &&
                      emptyRg16f[fogBase] == kPicaFloatLutIdentityTexel &&
                      emptyRg16f[kPicaFloatLutTexelCount - 1U] == kPicaFloatLutIdentityTexel,
                  "empty lighting/fog inputs must encode identity (1.0h, 0.0h)");

          // Cache key distinguishes valid all-zero fog (100% fog) from absent fog.
          const uint64_t kZeroFog = ComputePicaFloatLutCacheKey(0x1234ULL, true, 0ULL, true);
          const uint64_t kNoFog = ComputePicaFloatLutCacheKey(0x1234ULL, true, 0ULL, false);
          const uint64_t kUnlitFog = ComputePicaFloatLutCacheKey(0ULL, false, 0x5678ULL, true);
          Require(kZeroFog != kNoFog && kZeroFog != kUnlitFog && kNoFog != kUnlitFog,
                  "float LUT cache key must distinguish all-zero fog from absent fog and unlit fog");

          // (c) kShaderStageFlagFloatLut & kShaderStageFlagCompactFragmentUbo detection.
          const std::string_view kLegacyFrag =
              "layout(set=0,binding=4,std140) uniform PicaFragmentUniforms {\n"
              "    vec4 tev_constants[6];\n"
              "    vec4 fog_lut[64];\n"
              "    vec4 texture_lod_bias;\n"
              "    vec4 lighting_global_ambient;\n"
              "} fragment_uniforms;\n"
              "layout(set=0,binding=13) uniform usampler2D pica_lighting_lut;\n"
              "void main() { vec4 x = fragment_uniforms.lighting_global_ambient; }\n";
          const std::string_view kV10LitFrag =
              "layout(set=0,binding=4,std140) uniform PicaFragmentUniforms {\n"
              "    vec4 tev_constants[6];\n"
              "    vec4 texture_lod_bias;\n"
              "    vec4 lighting_global_ambient;\n"
              "} fragment_uniforms;\n"
              "layout(set=0,binding=13) uniform sampler2D pica_lighting_lut;\n"
              "void main() { vec4 x = fragment_uniforms.lighting_global_ambient; }\n";
          const std::string_view kV10UnlitFrag =
              "layout(set=0,binding=4,std140) uniform PicaFragmentUniforms {\n"
              "    vec4 tev_constants[6];\n"
              "    vec4 texture_lod_bias;\n"
              "} fragment_uniforms;\n"
              "void main() { float b = fragment_uniforms.texture_lod_bias[0]; }\n";
          const uint8_t legacyFlags = ComputeCanonicalShaderStageFlags(ShaderStage::Fragment, kLegacyFrag);
          const uint8_t v10LitFlags = ComputeCanonicalShaderStageFlags(ShaderStage::Fragment, kV10LitFrag);
          const uint8_t v10UnlitFlags = ComputeCanonicalShaderStageFlags(ShaderStage::Fragment, kV10UnlitFrag);
          Require((legacyFlags & (kShaderStageFlagFloatLut | kShaderStageFlagCompactFragmentUbo)) == 0U,
                  "legacy usampler2D + fog_lut[64] shader must clear FloatLut and CompactFragmentUbo flags");
          Require((v10LitFlags & kShaderStageFlagFloatLut) != 0U &&
                      (v10LitFlags & kShaderStageFlagCompactFragmentUbo) != 0U,
                  "v10 sampler2D + compact UBO shader must set both FloatLut and CompactFragmentUbo flags");
          Require((v10UnlitFlags & kShaderStageFlagFloatLut) == 0U &&
                      (v10UnlitFlags & kShaderStageFlagCompactFragmentUbo) != 0U,
                  "v10 unlit unfogged shader must set CompactFragmentUbo and clear FloatLut");

          // (d) ShaderStateMapCache v9 vs v10 dialect isolation and flag round-trip.
          Require(EncodeShaderStateHeaderDialectFlags(true, true, true, false) == 7U &&
                      EncodeShaderStateHeaderDialectFlags(true, true, true, true) == 15U,
                  "EncodeShaderStateHeaderDialectFlags must allocate bit 3 for fastMathV10");
          {
            ShaderStateMapCache v10Map;
            const uint16_t v10Dialect = kShaderDialectFastMath | kShaderDialectFastMathV8 |
                                        kShaderDialectFastMathV9 | kShaderDialectFastMathV10;
            Require(v10Map.Insert(ShaderStage::Fragment, 0xCAFEBABE12345678ULL, v10Dialect,
                                  0x1010101010101010ULL, 1072U, v10LitFlags),
                    "insert v10 entry into ShaderStateMapCache");
            const auto blob = v10Map.Serialize("uam-v10-test", true, true, 1668U, true, true);
            ShaderStateMapCache wrongV9;
            Require(!wrongV9.Deserialize(blob, "uam-v10-test", true, true, 1668U, true, false, nullptr, false),
                    "v10 state map must not load into a v9 session");
            ShaderStateMapCache loadedV10;
            uint64_t outKey = 0U;
            uint32_t outUsed = 0U;
            uint8_t outFlags = 0U;
            Require(loadedV10.Deserialize(blob, "uam-v10-test", true, true, 1668U, true, false, nullptr, true) &&
                        loadedV10.Find(ShaderStage::Fragment, 0xCAFEBABE12345678ULL, v10Dialect, outKey, outUsed,
                                       outFlags) &&
                        outKey == 0x1010101010101010ULL && outUsed == 1072U && outFlags == v10LitFlags,
                    "v10 state map must round-trip compact used bytes and FloatLut|CompactFragmentUbo flags");
          }

          // (e) Compact v10 fragment UBO layout size (-1,024 B) & packing/dedup compatibility.
          Require(Fast::PicaGlUniformTrim::FragmentUsedBytes(kLegacyFrag) == 2096U &&
                      Fast::PicaGlUniformTrim::FragmentUsedBytesCompact(kV10LitFrag) == 1072U &&
                      Fast::PicaGlUniformTrim::FragmentUsedBytes(kLegacyFrag) -
                              Fast::PicaGlUniformTrim::FragmentUsedBytesCompact(kV10LitFrag) ==
                          1024U,
                  "compact v10 lit fragment UBO must shrink by exactly 1,024 B (2096 -> 1072)");
          Require(Fast::PicaGlUniformTrim::FragmentUsedBytesCompact(kV10UnlitFrag) == 160U &&
                      Fast::PicaGlUniformTrim::FragmentUsedBytes(
                          "void main() { float b = fragment_uniforms.texture_lod_bias[0]; }") == 1184U,
                  "compact v10 textured unlit fragment UBO must shrink by exactly 1,024 B (1184 -> 160)");
          Require(Fast::PicaGlUniformTrim::FragmentUsedBytesCompact(
                      "void main() { float s = fragment_uniforms.shadow_bias_linear; }") == 1088U &&
                      Fast::PicaGlUniformTrim::FragmentUsedBytes(
                          "void main() { float s = fragment_uniforms.shadow_bias_linear; }") == 2112U,
                  "compact v10 max fragment UBO must shrink by exactly 1,024 B (2112 -> 1088)");

          std::vector<uint8_t> legacyBlock(Fast::Sm3dl::kPicaPackedFragmentUniformSize, 0U);
          for (size_t i = 0U; i < 144U; ++i) {
            legacyBlock[i] = static_cast<uint8_t>((i * 7U + 3U) & 0xFFU);
          }
          // Poison the 1,024-byte fog_lut hole [144..1168) to prove it is skipped.
          std::memset(legacyBlock.data() + 144U, 0xEE, 1024U);
          const std::array<float, 4> origLod{-1.5F, 2.0F, -0.5F, 0.0F};
          std::memcpy(legacyBlock.data() + Fast::Sm3dl::kPicaPackedFragmentTextureLodBiasOffset,
                      origLod.data(), sizeof(origLod));
          for (size_t i = 1184U; i < 2112U; ++i) {
            legacyBlock[i] = static_cast<uint8_t>((i * 13U + 5U) & 0xFFU);
          }
          std::array<uint8_t, Fast::Sm3dl::kPicaPackedFragmentCompactUniformSize> compactBlock{};
          const std::array<float, 4> clampedLod{0.0F, 2.0F, 0.0F, 0.0F};
          const size_t packedBytes = PackCompactPicaFragmentUniforms(
              legacyBlock, compactBlock.data(), compactBlock.size(), &clampedLod);
          Require(packedBytes == 1088U &&
                      std::memcmp(compactBlock.data(), legacyBlock.data(), 144U) == 0 &&
                      std::memcmp(compactBlock.data() + 144U, clampedLod.data(), sizeof(clampedLod)) == 0 &&
                      std::memcmp(compactBlock.data() + 160U, legacyBlock.data() + 1184U, 2112U - 1184U) == 0,
                  "PackCompactPicaFragmentUniforms must pack [0..144) + clamped lod + [1184..2112) cleanly");

          // Dedup cache never aliases legacy (6112 B) and compact (1088 B) blocks.
          PicaUniformDedupCache<64U, 2560U, 6144U> dedup;
          dedup.Remember(1U, 0x10000ULL, 256U, Fast::Sm3dl::kPicaPackedFragmentUniformSize,
                         legacyBlock, 144U, true, nullptr, false);
          const auto compactMiss = dedup.Find(1U, UINT64_MAX, Fast::Sm3dl::kPicaPackedFragmentCompactUniformSize,
                                              compactBlock, 144U, 256U, true, false);
          Require(!compactMiss.Found,
                  "compact fragment UBO must never alias legacy fragment UBO in dedup cache");
          dedup.Remember(1U, 0x20000ULL, 256U, Fast::Sm3dl::kPicaPackedFragmentCompactUniformSize,
                         compactBlock, 144U, true, nullptr, false);
          const auto compactHit = dedup.Find(1U, UINT64_MAX, Fast::Sm3dl::kPicaPackedFragmentCompactUniformSize,
                                             compactBlock, 144U, 256U, true, false);
          const auto legacyHit = dedup.Find(1U, UINT64_MAX, Fast::Sm3dl::kPicaPackedFragmentUniformSize,
                                            legacyBlock, 144U, 256U, true, false);
          Require(compactHit.Found && compactHit.Address == 0x20000ULL &&
                      legacyHit.Found && legacyHit.Address == 0x10000ULL,
                  "legacy and compact fragment UBOs must coexist independently in dedup cache");
        }

        // Wave 23: Skip GPU xBRZ ScaleForce on small soft translucent VFX and
        // tiny AlphaTest dissolve heightmaps, plus oblique mip sharpness polish.
        {
          using Fast::Deko3d::ClampPicaReplacementFragmentLodBias;
          using Fast::Deko3d::MakePicaTextureKey;
          using Fast::Deko3d::MakeScaleForceOutputSamplerKey;
          using Fast::Deko3d::PackPicaTextureKeyMode;
          using Fast::Deko3d::ShouldGpuScaleForceTexture;
          using Fast::Deko3d::kScaleForceDynamicAtlasLodBiasQuarters;
          using Fast::Deko3d::kScaleForceStaticWorldLodBiasQuarters;

          // (a) Soft translucent VFX exclusion narrowed in Wave 24B to tiny <=32x32
          //     sprites/particles when unreplaced; 64x32 / 64x64 / 128x64 blended
          //     decals now upscale smoothly via continuous 12-tap EASU.
          Require(!ShouldGpuScaleForceTexture(true, false, false, 32U, 16U, false, 0U, 0U, false, 7U, false, 1U,
                                              false, /*isSoftTranslucentVfx=*/true, /*isAlphaTestDissolve=*/false) &&
                      !ShouldGpuScaleForceTexture(true, false, false, 16U, 32U, false, 0U, 0U, false, 12U, false, 1U,
                                                  false, /*isSoftTranslucentVfx=*/true, false) &&
                      !ShouldGpuScaleForceTexture(true, false, false, 32U, 32U, false, 0U, 0U, false, 12U, false, 1U,
                                                  false, /*isSoftTranslucentVfx=*/true, false) &&
                      !ShouldGpuScaleForceTexture(true, false, false, 16U, 16U, false, 0U, 0U, false, 13U, false, 1U,
                                                  false, /*isSoftTranslucentVfx=*/true, false) &&
                      !ShouldGpuScaleForceTexture(true, false, false, 64U, 32U, false, 0U, 0U, false, 12U, false, 1U,
                                                  false, /*isSoftTranslucentVfx=*/true, false) &&
                      !ShouldGpuScaleForceTexture(true, false, false, 32U, 64U, false, 0U, 0U, false, 12U, false, 1U,
                                                  false, /*isSoftTranslucentVfx=*/true, false),
                  "tiny soft translucent VFX and 32x64/64x32 shadow gradients skip GPU ScaleForce when unreplaced");

          // Opaque world textures, >=64x64 blended decals, 1.0x pack replacements,
          // and 2D UI artwork stay eligible.
          Require(ShouldGpuScaleForceTexture(true, false, false, 64U, 64U, false, 0U, 0U, false, 13U, false, 1U,
                                             false, /*isSoftTranslucentVfx=*/true, false) &&
                      ShouldGpuScaleForceTexture(true, false, false, 128U, 64U, false, 0U, 0U, false, 12U, false, 1U,
                                                 false, /*isSoftTranslucentVfx=*/true, false) &&
                      ShouldGpuScaleForceTexture(true, false, false, 64U, 128U, false, 0U, 0U, false, 12U, false, 1U,
                                                 false, /*isSoftTranslucentVfx=*/true, false) &&
                      ShouldGpuScaleForceTexture(true, false, false, 64U, 32U, false, 0U, 0U, false, 12U, false, 1U,
                                                 false, /*isSoftTranslucentVfx=*/false, false) &&
                      ShouldGpuScaleForceTexture(true, false, false, 32U, 16U, false, 0U, 0U, false, 7U, false, 1U,
                                                 false, /*isSoftTranslucentVfx=*/false, false) &&
                      ShouldGpuScaleForceTexture(true, false, false, 128U, 128U, false, 0U, 0U, false, 13U, false, 1U,
                                                 false, /*isSoftTranslucentVfx=*/true, false) &&
                      ShouldGpuScaleForceTexture(true, false, false, 256U, 64U, false, 0U, 0U, false, 13U, false, 1U,
                                                 false, /*isSoftTranslucentVfx=*/true, false) &&
                      ShouldGpuScaleForceTexture(true, false, false, 256U, 256U, false, 0U, 0U, false, 13U, false, 1U,
                                                 false, /*isSoftTranslucentVfx=*/true, false) &&
                      ShouldGpuScaleForceTexture(true, false, false, 32U, 32U, /*hasReplacement=*/true, 32U, 32U,
                                                 false, 12U, false, 1U, false, /*isSoftTranslucentVfx=*/true, false) &&
                      ShouldGpuScaleForceTexture(false, true, false, 128U, 128U, false, 0U, 0U,
                                                 /*allowLargeUnreplaced2d=*/true, 12U, false, 1U, false, true, true),
                  "opaque 32x16, >=64x64 blended decals, 1.0x pack replacements, and 2D UI stay eligible");

          // (b) Tiny AlphaTest dissolve heightmaps (min axis <= 32) skipped when unreplaced;
          // >= 64x64 alpha-cutout foliage/fences and opaque 32x64 stay eligible.
          Require(!ShouldGpuScaleForceTexture(true, false, false, 32U, 64U, false, 0U, 0U, false, 13U, false, 1U,
                                              false, false, /*isAlphaTestDissolve=*/true) &&
                      !ShouldGpuScaleForceTexture(true, false, false, 64U, 32U, false, 0U, 0U, false, 13U, false, 1U,
                                                  false, false, /*isAlphaTestDissolve=*/true) &&
                      !ShouldGpuScaleForceTexture(true, false, false, 32U, 32U, false, 0U, 0U, false, 13U, false, 1U,
                                                  false, false, /*isAlphaTestDissolve=*/true) &&
                      !ShouldGpuScaleForceTexture(true, false, false, 16U, 64U, false, 0U, 0U, false, 13U, false, 1U,
                                                  false, false, /*isAlphaTestDissolve=*/true),
                  "tiny AlphaTest dissolve heightmaps (32x64, 64x32, 32x32, 16x64) skip GPU ScaleForce");
          Require(ShouldGpuScaleForceTexture(true, false, false, 64U, 64U, false, 0U, 0U, false, 13U, false, 1U,
                                             false, false, /*isAlphaTestDissolve=*/true) &&
                      ShouldGpuScaleForceTexture(true, false, false, 128U, 64U, false, 0U, 0U, false, 13U, false, 1U,
                                                 false, false, /*isAlphaTestDissolve=*/true) &&
                      ShouldGpuScaleForceTexture(true, false, false, 32U, 64U, false, 0U, 0U, false, 13U, false, 1U,
                                                 false, false, /*isAlphaTestDissolve=*/false) &&
                      ShouldGpuScaleForceTexture(true, false, false, 32U, 64U, /*hasReplacement=*/true, 32U, 64U,
                                                 false, 13U, false, 1U, false, false, /*isAlphaTestDissolve=*/true),
                  "64x64+ AlphaTest foliage/fences, non-AlphaTest 32x64, and 1.0x pack replacements stay eligible");

          // (c) Excluded VFX texture key (mode 0) never aliases ScaleForce L1 key (mode 3).
          Fast::Renderer3ds::PicaTextureView vfxTex{};
          vfxTex.PhysicalAddress = 0x18200000U;
          vfxTex.Width = 64U;
          vfxTex.Height = 32U;
          vfxTex.NativeFormat = 13U;
          vfxTex.MinLinear = true;
          vfxTex.MagLinear = true;
          const auto vfxNativeKey = MakePicaTextureKey(vfxTex, 0xABCD1234ULL, PackPicaTextureKeyMode(0U, 0));
          const auto vfxScaleForceKey = MakePicaTextureKey(vfxTex, 0xABCD1234ULL, PackPicaTextureKeyMode(3U, 0));
          Require(!(vfxNativeKey == vfxScaleForceKey),
                  "excluded VFX native PicaTextureKey (mode 0) must not alias GPU ScaleForce L1 entry (mode 3)");

          // (d) ClampPicaReplacementFragmentLodBias preserves [-0.5, 0.0], clamps +1.25 -> 0.0 and -1.5 -> -0.5.
          std::vector<uint8_t> lodUbo(Fast::Sm3dl::kPicaPackedFragmentTextureLodBiasOffset + 16U, 0U);
          const std::array<float, 4> inBias{1.25F, -0.102F, -1.5F, 0.0F};
          std::memcpy(lodUbo.data() + Fast::Sm3dl::kPicaPackedFragmentTextureLodBiasOffset, inBias.data(),
                      sizeof(inBias));
          std::array<float, 4> outBias{};
          Require(ClampPicaReplacementFragmentLodBias(lodUbo, 0x7U, outBias) &&
                      outBias[0] == 0.0F && outBias[1] == -0.102F && outBias[2] == -0.5F && outBias[3] == 0.0F,
                  "Wave 23 ClampPicaReplacementFragmentLodBias clamps +1.25 -> 0.0, -1.5 -> -0.5, keeps -0.102");
          Require(!ClampPicaReplacementFragmentLodBias(lodUbo, 0x2U, outBias) && outBias[1] == -0.102F,
                  "Wave 23 ClampPicaReplacementFragmentLodBias returns false when masked slot is already in [-0.5, 0.0]");

          // (d2) Wave 24C/25B anti-double-stacking + positive-blur prevention:
          // when sampler already carries -0.50F..-1.00F (-2..-4 quarters),
          // negative guest bias clamps up to 0.0F (zero Nyquist foliage shimmer)
          // AND positive guest blur (> 0.0F) clamps down to 0.0F so positive
          // guest blur never cancels our negative sampler bias on world surfaces.
          {
            std::vector<uint8_t> stackUbo(Fast::Sm3dl::kPicaPackedFragmentTextureLodBiasOffset + 16U, 0U);
            const std::array<float, 4> guestNeg{-0.5F, -0.102F, 0.25F, 0.0F};
            std::memcpy(stackUbo.data() + Fast::Sm3dl::kPicaPackedFragmentTextureLodBiasOffset, guestNeg.data(),
                        sizeof(guestNeg));
            std::array<float, 4> clamped{};
            const std::array<int8_t, 3> worldSampler{-2, -2, -2}; // -0.50F on all 3 slots
            Require(ClampPicaReplacementFragmentLodBias(stackUbo, 0x7U, clamped, worldSampler) &&
                        clamped[0] == 0.0F && clamped[1] == 0.0F && clamped[2] == 0.0F && clamped[3] == 0.0F,
                    "Wave 25B -0.50F world sampler clamps both negative and positive guest bias to 0.0F");
            // 0.0F needs no change (returns false); positive +0.50F / +1.25F both clamp to 0.0F.
            const std::array<float, 4> guestPos{0.0F, 0.5F, 1.25F, 0.0F};
            std::memcpy(stackUbo.data() + Fast::Sm3dl::kPicaPackedFragmentTextureLodBiasOffset, guestPos.data(),
                        sizeof(guestPos));
            Require(!ClampPicaReplacementFragmentLodBias(stackUbo, 0x1U, clamped, worldSampler) &&
                        clamped[0] == 0.0F,
                    "Wave 25B -0.50F sampler keeps 0.0F guest bias untouched");
            Require(ClampPicaReplacementFragmentLodBias(stackUbo, 0x6U, clamped, worldSampler) &&
                        clamped[1] == 0.0F && clamped[2] == 0.0F,
                    "Wave 25B -0.50F sampler clamps positive +0.50F and +1.25F guest blur to 0.0F");
            // -0.25F (-1 quarter) sampler clamps -0.50F -> -0.25F (combined -0.50F), keeps -0.102F,
            // and clamps +0.25F -> 0.0F.
            const std::array<int8_t, 3> quarterSampler{-1, -1, -3};
            std::memcpy(stackUbo.data() + Fast::Sm3dl::kPicaPackedFragmentTextureLodBiasOffset, guestNeg.data(),
                        sizeof(guestNeg));
            Require(ClampPicaReplacementFragmentLodBias(stackUbo, 0x7U, clamped, quarterSampler) &&
                        clamped[0] == -0.25F && clamped[1] == -0.102F && clamped[2] == 0.0F,
                    "Wave 25B -0.25F sampler clamps -0.50F -> -0.25F, keeps -0.102F, and -0.75F clamps +0.25F -> 0.0F");
            // -1.00F (-4 quarters) static 4x ScaleForce world sampler clamps both negative & positive guest bias to 0.0F.
            const std::array<float, 4> sfBias{-0.5F, 0.0F, 0.5F, 0.0F};
            std::memcpy(stackUbo.data() + Fast::Sm3dl::kPicaPackedFragmentTextureLodBiasOffset, sfBias.data(),
                        sizeof(sfBias));
            const std::array<int8_t, 3> sfSampler{-4, -4, -4};
            Require(ClampPicaReplacementFragmentLodBias(stackUbo, 0x7U, clamped, sfSampler) &&
                        clamped[0] == 0.0F && clamped[1] == 0.0F && clamped[2] == 0.0F,
                    "Wave 25B -1.00F static world sampler clamps negative and positive guest bias to 0.0F");
          }
          // (d3) Wave 24C config/trace_lighting_frames parser and per-frame line cap.
          {
            using Fast::Deko3d::ParseTraceLightingFramesConfig;
            using Fast::Deko3d::TraceLightingMaxLinesPerFrame;
            Require(ParseTraceLightingFramesConfig(false, "60") == 0U &&
                        ParseTraceLightingFramesConfig(true, "0") == 0U &&
                        ParseTraceLightingFramesConfig(true, "off") == 0U &&
                        ParseTraceLightingFramesConfig(true, "") == 60U &&
                        ParseTraceLightingFramesConfig(true, " 60 \n") == 60U &&
                        ParseTraceLightingFramesConfig(true, "9999") == 600U,
                    "ParseTraceLightingFramesConfig parses absent/0/off/empty/numeric/clamped values cleanly");
            Require(TraceLightingMaxLinesPerFrame(0U) == 0U &&
                        TraceLightingMaxLinesPerFrame(60U, 200U) == 3U &&
                        TraceLightingMaxLinesPerFrame(200U, 200U) == 1U &&
                        TraceLightingMaxLinesPerFrame(10U, 200U) == 4U,
                    "TraceLightingMaxLinesPerFrame balances per-frame lines within 200-line log cap");
          }

          // (e) MakeScaleForceOutputSamplerKey applies -1 quarter (-0.25) on opaque multi-mip static world targets
          //     and 0 quarters (0.00) on alpha-tested cutout targets, with L1 key isolation in PackPicaTextureKeyMode.
          Fast::Renderer3ds::PicaTextureView floorTex{};
          floorTex.Width = 128U;
          floorTex.Height = 128U;
          floorTex.NativeFormat = 12U;
          floorTex.NativeWrapS = 2U;
          floorTex.NativeWrapT = 2U;
          const auto staticFloorKey = MakeScaleForceOutputSamplerKey(floorTex, 512U, 512U, 5U, false);
          const auto staticLargeFloorKey = MakeScaleForceOutputSamplerKey(floorTex, 1024U, 1024U, 5U, false);
          const auto cutoutFoliageKey = MakeScaleForceOutputSamplerKey(floorTex, 512U, 512U, 5U, false, true);
          const auto dynAtlasKey = MakeScaleForceOutputSamplerKey(floorTex, 4096U, 4096U, 3U, true);
          const auto dynAtlasCutoutKey = MakeScaleForceOutputSamplerKey(floorTex, 4096U, 4096U, 3U, true, true);
          const auto singleMipKey = MakeScaleForceOutputSamplerKey(floorTex, 128U, 128U, 1U, false);
          Require(staticFloorKey.DrsLodBiasQuarters == -2 &&
                      staticFloorKey.DrsLodBiasQuarters ==
                          Fast::Deko3d::kScaleForceStaticMediumWorldLodBiasQuarters &&
                      staticLargeFloorKey.DrsLodBiasQuarters == -1 &&
                      staticLargeFloorKey.DrsLodBiasQuarters == kScaleForceStaticWorldLodBiasQuarters &&
                      cutoutFoliageKey.DrsLodBiasQuarters == 0 &&
                      cutoutFoliageKey.DrsLodBiasQuarters ==
                          Fast::Deko3d::kScaleForceStaticWorldAlphaTestLodBiasQuarters &&
                      dynAtlasKey.DrsLodBiasQuarters == kScaleForceDynamicAtlasLodBiasQuarters &&
                      dynAtlasCutoutKey.DrsLodBiasQuarters == kScaleForceDynamicAtlasLodBiasQuarters &&
                      singleMipKey.DrsLodBiasQuarters == 0,
                  "MakeScaleForceOutputSamplerKey keeps -0.75 on dynamic-atlas cutouts, -0.50 on <=512x512 opaque static world, -0.25 on >512px static world, and 0 on static cutouts");
          const auto opaqueL1Key = MakePicaTextureKey(
              floorTex, 0xCAFE1234ULL, PackPicaTextureKeyMode(3U, 0, false, false, false));
          const auto cutoutL1Key = MakePicaTextureKey(
              floorTex, 0xCAFE1234ULL, PackPicaTextureKeyMode(3U, 0, false, false, true));
          Require(!(opaqueL1Key == cutoutL1Key) &&
                      (PackPicaTextureKeyMode(3U, 0, false, false, true) & 0x40U) != 0U &&
                      (PackPicaTextureKeyMode(3U, 0, false, false, false) & 0x40U) == 0U,
                  "PackPicaTextureKeyMode bit 6 isolates opaque vs alpha-test cutout ScaleForce L1 cache entries");
        }
        // Wave 24: whole-draw provably-alpha-zero TEV analysis, fused SMAA+post
        // specialization permutation selector, and depth-prepass census atomics.
        {
          using F = Fast::Renderer3ds::NativeBlendFactor;
          using E = Fast::Renderer3ds::NativeBlendEquation;
          using L = Fast::Renderer3ds::PicaLogicOperation;
          using TevProg = Fast::Renderer3ds::PicaTevProgram;

          auto makeStage = [](uint32_t aSrc0, uint32_t aSrc1, uint32_t aSrc2,
                              uint32_t aOp0, uint32_t aOp1, uint32_t aOp2,
                              uint32_t alphaComb, uint32_t alphaScale = 0U,
                              uint32_t colorComb = 0U) noexcept -> std::array<uint32_t, 4> {
            const uint32_t w0 = ((aSrc0 & 0xFU) << 16U) | ((aSrc1 & 0xFU) << 20U) | ((aSrc2 & 0xFU) << 24U);
            const uint32_t w1 = ((aOp0 & 7U) << 12U) | ((aOp1 & 7U) << 16U) | ((aOp2 & 7U) << 20U);
            const uint32_t w2 = (colorComb & 0xFU) | ((alphaComb & 0xFU) << 16U);
            const uint32_t w3 = (alphaScale & 3U) << 16U;
            return {w0, w1, w2, w3};
          };
          auto makePassThrough = [&]() noexcept -> TevProg {
            TevProg prog{};
            // Stage 0: Replace(Constant.a), stages 1..5: Replace(Previous.a)
            prog.Stages[0] = makeStage(14U, 15U, 15U, 0U, 0U, 0U, 0U);
            for (size_t s = 1U; s < 6U; ++s) {
              prog.Stages[s] = makeStage(15U, 15U, 15U, 0U, 0U, 0U, 0U);
            }
            return prog;
          };

          Fast::Renderer3ds::NativeBlendState alphaBlend{};
          alphaBlend.Enabled = true;
          alphaBlend.EquationRgb = E::Add;
          alphaBlend.EquationAlpha = E::Add;
          alphaBlend.SourceRgb = F::SourceAlpha;
          alphaBlend.DestRgb = F::OneMinusSourceAlpha;
          alphaBlend.SourceAlpha = F::Zero;
          alphaBlend.DestAlpha = F::One;
          const PicaOutputMergerPlan alphaMerger = PlanPicaOutputMerger(alphaBlend, L::Copy, 0xFU);

          std::array<std::array<float, 4>, 6> consts{};
          for (auto& c : consts) c = {1.0F, 1.0F, 1.0F, 1.0F};
          std::array<float, 4> bufColor{1.0F, 1.0F, 1.0F, 1.0F};

          // 1. Constant-0 Replace -> provably zero; non-zero constant -> NOT zero.
          {
            TevProg prog = makePassThrough();
            consts[0] = {1.0F, 1.0F, 1.0F, 0.0F};
            Require(IsPicaTevAlphaProvablyZero(prog, consts, bufColor),
                    "TEV Replace(Const0.a == 0) must be provably zero");
            Require(IsPicaDrawProvablyAlphaZeroNoOp(alphaMerger, false, false, 0U, false, false,
                                                    prog, consts, bufColor),
                    "blended non-Z/S draw with Replace(Const0.a == 0) must be skipped");
            consts[0][3] = 1.0F / 255.0F;
            Require(!IsPicaTevAlphaProvablyZero(prog, consts, bufColor),
                    "TEV Replace(Const0.a == 1/255) must NOT be provably zero");
          }

          // 2. Modulate(Tex0.a, Const.a == 0) and OneMinusAlpha(Const.a == 1.0) + 4x scale -> provably zero.
          {
            TevProg prog = makePassThrough();
            prog.Stages[0] = makeStage(3U, 14U, 15U, 0U, 0U, 0U, 1U, /*scale=*/2U); // Tex0.a * Const0.a * 4
            consts[0] = {1.0F, 0.5F, 0.25F, 0.0F};
            Require(IsPicaTevAlphaProvablyZero(prog, consts, bufColor),
                    "TEV Modulate(Tex0.a, Const0.a==0) with 4x scale must be provably zero");
            prog.Stages[0] = makeStage(14U, 3U, 15U, 1U, 0U, 0U, 1U, /*scale=*/1U); // (1 - Const0.a) * Tex0.a * 2
            consts[0][3] = 1.0F;
            Require(IsPicaTevAlphaProvablyZero(prog, consts, bufColor),
                    "TEV Modulate(1 - Const0.a==1, Tex0.a) must be provably zero");
            // RGB channel operand: (1 - Const0.r) when r == 1.0 -> 0.
            prog.Stages[0] = makeStage(14U, 3U, 15U, 3U, 0U, 0U, 1U); // (1 - Const0.r) * Tex0.a
            consts[0] = {1.0F, 0.5F, 0.5F, 0.5F};
            Require(IsPicaTevAlphaProvablyZero(prog, consts, bufColor),
                    "TEV Modulate(1 - Const0.r==1, Tex0.a) must be provably zero");
          }

          // 3. Add, AddSigned, Subtract, Interpolate, MultiplyAdd, AddMult.
          {
            TevProg prog = makePassThrough();
            consts[0] = {0.0F, 0.0F, 0.0F, 0.0F};
            // AddSigned(0, 0) = clamp(0 + 0 - 0.5, 0, 1) == 0.
            prog.Stages[0] = makeStage(14U, 14U, 15U, 0U, 0U, 0U, 3U);
            Require(IsPicaTevAlphaProvablyZero(prog, consts, bufColor),
                    "TEV AddSigned(0, 0) must clamp to 0");
            // Subtract(0, Tex0.a) = clamp(0 - Tex0.a, 0, 1) == 0.
            prog.Stages[0] = makeStage(14U, 3U, 15U, 0U, 0U, 0U, 5U);
            Require(IsPicaTevAlphaProvablyZero(prog, consts, bufColor),
                    "TEV Subtract(0, Tex0.a) must clamp to 0");
            // Subtract(Tex0.a, 0) must NOT be provably zero.
            prog.Stages[0] = makeStage(3U, 14U, 15U, 0U, 0U, 0U, 5U);
            Require(!IsPicaTevAlphaProvablyZero(prog, consts, bufColor),
                    "TEV Subtract(Tex0.a, 0) must NOT be provably zero");
            // Interpolate: mix(b=0, a=Tex0, c=0) == 0.
            prog.Stages[0] = makeStage(3U, 14U, 14U, 0U, 0U, 0U, 4U);
            Require(IsPicaTevAlphaProvablyZero(prog, consts, bufColor),
                    "TEV Interpolate(Tex0, 0, 0) must be provably zero");
            // Interpolate: mix(b=Tex0, a=0, c=1) == 0.
            consts[0] = {1.0F, 0.0F, 0.0F, 0.0F}; // r=1, a=0
            prog.Stages[0] = makeStage(14U, 3U, 14U, 0U, 0U, 2U, 4U); // a=Const.a(0), b=Tex0, c=Const.r(1)
            Require(IsPicaTevAlphaProvablyZero(prog, consts, bufColor),
                    "TEV Interpolate(0, Tex0, 1) must be provably zero");
            // MultiplyAdd((Tex0 * 0) + 0) == 0.
            prog.Stages[0] = makeStage(3U, 14U, 14U, 0U, 0U, 0U, 8U);
            Require(IsPicaTevAlphaProvablyZero(prog, consts, bufColor),
                    "TEV MultiplyAdd(Tex0, 0, 0) must be provably zero");
            // MultiplyAdd((Tex0 * 0) + Tex0) != 0.
            prog.Stages[0] = makeStage(3U, 14U, 3U, 0U, 0U, 0U, 8U);
            Require(!IsPicaTevAlphaProvablyZero(prog, consts, bufColor),
                    "TEV MultiplyAdd(Tex0, 0, Tex0) must NOT be provably zero");
            // AddMult(min(Tex0 + Tex1, 1) * 0) == 0.
            prog.Stages[0] = makeStage(3U, 4U, 14U, 0U, 0U, 0U, 9U);
            Require(IsPicaTevAlphaProvablyZero(prog, consts, bufColor),
                    "TEV AddMult(Tex0, Tex1, 0) must be provably zero");
          }

          // 4. Multi-stage overwrite: stage 0 is 0, stage 1 overwrites with texture -> MUST NOT skip!
          {
            TevProg prog = makePassThrough();
            consts[0][3] = 0.0F;
            prog.Stages[1] = makeStage(3U, 15U, 15U, 0U, 0U, 0U, 0U); // Replace(Tex0.a)
            Require(!IsPicaTevAlphaProvablyZero(prog, consts, bufColor),
                    "stage 1 overwriting stage 0 zero with texture must NOT skip");
            // Stage 2 Dot3_RGBA (colorOp == 7) overwrites alpha -> MUST NOT skip!
            prog = makePassThrough();
            consts[0][3] = 0.0F;
            prog.Stages[2] = makeStage(15U, 15U, 15U, 0U, 0U, 0U, 0U, 0U, /*colorComb=*/7U);
            Require(!IsPicaTevAlphaProvablyZero(prog, consts, bufColor),
                    "Dot3_RGBA (colorOp == 7) overwriting alpha must NOT skip");
          }

          // 5. PreviousBuffer 1-stage delay carry & buffer-update mask.
          {
            TevProg prog = makePassThrough();
            // Stage 0 produces 0 and updates nextBuffer.a (bit 12 = 1 << (12 + 0)).
            // Stage 1 produces unknown Tex0.a (does NOT update nextBuffer.a), while buffer.a becomes CombinerBufferColor.a.
            // Stage 2 reads buffer.a (which is now stage 0's 0.0!).
            consts[0][3] = 0.0F;
            bufColor = {1.0F, 1.0F, 1.0F, 0.5F};
            prog.Stages[0] = makeStage(14U, 15U, 15U, 0U, 0U, 0U, 0U); // prev=0 -> nextBuffer.a=0
            prog.Stages[1] = makeStage(3U, 15U, 15U, 0U, 0U, 0U, 0U);  // prev=Tex0
            prog.Stages[2] = makeStage(13U, 15U, 15U, 0U, 0U, 0U, 0U); // Replace(PreviousBuffer.a) -> 0!
            prog.Control[0] = 1U << 12U;
            Require(IsPicaTevAlphaProvablyZero(prog, consts, bufColor),
                    "PreviousBuffer carry from stage 0 (bit 12) visible in stage 2 must be provably zero");
            // Without bit 12, stage 2 sees CombinerBufferColor.a == 0.5 -> MUST NOT skip!
            prog.Control[0] = 0U;
            Require(!IsPicaTevAlphaProvablyZero(prog, consts, bufColor),
                    "without buffer alpha update bit, stage 2 reads non-zero CombinerBufferColor.a");
            // If CombinerBufferColor.a == 0.0, stage 1 reading PreviousBuffer.a sees 0.0!
            bufColor[3] = 0.0F;
            prog.Stages[1] = makeStage(13U, 15U, 15U, 0U, 0U, 0U, 0U);
            prog.Stages[2] = makeStage(15U, 15U, 15U, 0U, 0U, 0U, 0U);
            Require(IsPicaTevAlphaProvablyZero(prog, consts, bufColor),
                    "stage 1 reading CombinerBufferColor.a == 0.0 must be provably zero");
          }

          // 6. Stage-0 PREVIOUS aliasing to source C + output-merger safety guards + UBO span overload.
          {
            TevProg prog = makePassThrough();
            // Stage 0 input 0 = 15 (PREVIOUS) aliases input 2 = 3 (Tex0) -> NOT zero!
            prog.Stages[0] = makeStage(15U, 15U, 3U, 0U, 0U, 0U, 0U);
            Require(!IsPicaTevAlphaProvablyZero(prog, consts, bufColor),
                    "stage 0 PREVIOUS aliasing to Tex0 source C must NOT be provably zero");
            // Stage 0 input 0 = 15 aliases input 2 = 14 (Const0.a == 0) -> zero!
            consts[0][3] = 0.0F;
            prog.Stages[0] = makeStage(15U, 15U, 14U, 0U, 0U, 0U, 0U);
            Require(IsPicaTevAlphaProvablyZero(prog, consts, bufColor),
                    "stage 0 PREVIOUS aliasing to Const0.a==0 source C must be provably zero");

            // Output-merger safety guards on provably-zero TEV program:
            Require(!IsPicaDrawProvablyAlphaZeroNoOp(alphaMerger, /*depthWrite=*/true, false, 0U, false, false,
                                                     prog, consts, bufColor),
                    "active depthWrite must NOT skip provably-zero-alpha draw");
            Require(!IsPicaDrawProvablyAlphaZeroNoOp(alphaMerger, false, /*stencilWrites=*/true, 0U, false, false,
                                                     prog, consts, bufColor),
                    "active stencilWrites must NOT skip provably-zero-alpha draw");
            Require(!IsPicaDrawProvablyAlphaZeroNoOp(alphaMerger, false, false, /*fragOpMode=*/3U, false, false,
                                                     prog, consts, bufColor),
                    "non-zero FragmentOperationMode must NOT skip");
            Require(!IsPicaDrawProvablyAlphaZeroNoOp(alphaMerger, false, false, 0U, /*glyphOutline=*/true, false,
                                                     prog, consts, bufColor),
                    "active glyph outline must NOT skip");
            Require(!IsPicaDrawProvablyAlphaZeroNoOp(alphaMerger, false, false, 0U, false, /*bottomScrim=*/true,
                                                     prog, consts, bufColor),
                    "active bottom scrim must NOT skip");

            // Non-identity blend equations MUST NOT skip:
            Fast::Renderer3ds::NativeBlendState badRgb = alphaBlend;
            badRgb.DestRgb = F::Zero;
            Require(!IsPicaDrawProvablyAlphaZeroNoOp(PlanPicaOutputMerger(badRgb, L::Copy, 0xFU),
                                                     false, false, 0U, false, false, prog, consts, bufColor),
                    "DestRgb == Zero clears destination color and must NOT skip");
            Fast::Renderer3ds::NativeBlendState badAlpha = alphaBlend;
            badAlpha.DestAlpha = F::Zero;
            Require(!IsPicaDrawProvablyAlphaZeroNoOp(PlanPicaOutputMerger(badAlpha, L::Copy, 0xFU),
                                                     false, false, 0U, false, false, prog, consts, bufColor),
                    "ColorMask 0xF with DestAlpha == Zero modifies dstA and must NOT skip");
            Require(IsPicaDrawProvablyAlphaZeroNoOp(PlanPicaOutputMerger(badAlpha, L::Copy, 0x7U),
                                                    false, false, 0U, false, false, prog, consts, bufColor),
                    "ColorMask 0x7 (alpha write masked off) with DestAlpha == Zero may safely skip");

            // FragmentUniformBytes span overload:
            std::vector<uint8_t> fragUbo(Fast::Sm3dl::kPicaPackedFragmentCombinerBufferOffset + 16U, 0U);
            std::memcpy(fragUbo.data() + Fast::Sm3dl::kPicaPackedFragmentTevConstantsOffset,
                        consts.data(), sizeof(consts));
            std::memcpy(fragUbo.data() + Fast::Sm3dl::kPicaPackedFragmentCombinerBufferOffset,
                        bufColor.data(), sizeof(bufColor));
            Require(IsPicaDrawProvablyAlphaZeroNoOp(alphaMerger, false, false, 0U, false, false, prog, fragUbo),
                    "FragmentUniformBytes span overload must skip provably-zero-alpha draw");
            Require(!IsPicaDrawProvablyAlphaZeroNoOp(alphaMerger, false, false, 0U, false, false, prog,
                                                     std::span<const uint8_t>(fragUbo).subspan(0U, 64U)),
                    "truncated FragmentUniformBytes span must conservatively refuse to skip");
          }

          // 7. Fused SMAA 1x + 3D post permutation selector.
          {
            const PicaScanoutUvParams uv{};
            const FusedSmaaPostAvailableShaders allAvail{
                .Full = true, .NoAo = true, .Lean = true, .FastNoGi = true, .FastGi1 = true, .FastGi2 = true};
            // Hot shipping neutral additive-GI config (post_ao=0, gamma=1, lr=0, gi=0.12, gicon=0, cas=0.20, casfar=0):
            const PicaPostTuning hotNeutral =
                ParsePicaPostTuning("look=neutral vib=0.12 cas=0.20 casfar=0.0 bloom=0.09 bloomth=0.82 gi=0.12");
            const PicaScanoutPostParams hotParams = BuildPicaScanoutPostParams(
                uv, /*fxaa=*/false, /*grade=*/true, /*bloom=*/true, hotNeutral, /*sharpen=*/true);
            Require(SelectFusedSmaaPostVariant(hotParams, allAvail) == FusedSmaaPostVariant::FastGi1 &&
                        !FusedSmaaPostVariantUsesDepthOrAo(FusedSmaaPostVariant::FastGi1),
                    "shipping neutral additive-GI config must select FastGi1 without depth/AO bindings");

            // Glamayre GI mode (gicon > 0) -> FastGi2.
            PicaScanoutPostParams gi2Params = hotParams;
            gi2Params.GiContrast = 0.35F;
            Require(SelectFusedSmaaPostVariant(gi2Params, allAvail) == FusedSmaaPostVariant::FastGi2,
                    "Glamayre GI config must select FastGi2");

            // GI off -> FastNoGi.
            PicaScanoutPostParams noGiParams = hotParams;
            noGiParams.GiStrength = 0.0F;
            noGiParams.GiContrast = 0.0F;
            Require(SelectFusedSmaaPostVariant(noGiParams, allAvail) == FusedSmaaPostVariant::FastNoGi,
                    "GI-off config must select FastNoGi");

            // Non-unit gamma or Lightroom with AO=0, CasFar=0, Debug=0 -> NoAo (strips BilateralAo + depth).
            PicaScanoutPostParams cinematicNoAo = hotParams;
            cinematicNoAo.Gamma = 1.271F;
            cinematicNoAo.Lightroom = 1.0F;
            Require(SelectFusedSmaaPostVariant(cinematicNoAo, allAvail) == FusedSmaaPostVariant::NoAo &&
                        !FusedSmaaPostVariantUsesDepthOrAo(FusedSmaaPostVariant::NoAo),
                    "non-unit gamma / Lightroom with AO=0 and casfar=0 must select NoAo");

            // Active AO, convex shine, casfar, or debug view -> Full fallback.
            PicaScanoutPostParams withAo = hotParams;
            withAo.AoStrength = 0.4F;
            PicaScanoutPostParams withShine = hotParams;
            withShine.AoShine = 0.2F;
            PicaScanoutPostParams withFarCas = hotParams;
            withFarCas.CasFarFade = 0.3F;
            PicaScanoutPostParams withDebug = hotParams;
            withDebug.AoDebug = 1.0F;
            Require(SelectFusedSmaaPostVariant(withAo, allAvail) == FusedSmaaPostVariant::Full &&
                        SelectFusedSmaaPostVariant(withShine, allAvail) == FusedSmaaPostVariant::Full &&
                        SelectFusedSmaaPostVariant(withFarCas, allAvail) == FusedSmaaPostVariant::Full &&
                        SelectFusedSmaaPostVariant(withDebug, allAvail) == FusedSmaaPostVariant::Full &&
                        FusedSmaaPostVariantUsesDepthOrAo(FusedSmaaPostVariant::Full),
                    "active AO, shine, casfar, or debug view must fall back to Full shader");

            // Graceful fallback to Lean / Full when specialized permutations are absent.
            const FusedSmaaPostAvailableShaders leanOnly{.Full = true, .Lean = true};
            Require(SelectFusedSmaaPostVariant(hotParams, leanOnly) == FusedSmaaPostVariant::Lean &&
                        SelectFusedSmaaPostVariant(cinematicNoAo, leanOnly) == FusedSmaaPostVariant::Full,
                    "missing specialized permutations must fall back cleanly to Lean / Full");
          }

          // 8. Depth-prepass census atomic snapshot round-trip.
          {
            const DepthPrepassCensusSnapshot before = ReadDepthPrepassCensus();
            DepthPrepassCensusSnapshot delta{};
            delta.Pictures = 2U;
            delta.Segments = 5U;
            delta.PostStencilSegments = 3U;
            delta.PostStencilPrepassDraws = 14U;
            delta.AfterStencilDraws = 6U;
            delta.AfterStencilVertices = 360U;
            delta.FarPlaneOrTinySkippedDraws = 4U;
            delta.FarPlaneOrTinySkippedVertices = 24U;
            AddDepthPrepassCensus(delta);
            const DepthPrepassCensusSnapshot after = ReadDepthPrepassCensus();
            Require(after.Pictures == before.Pictures + 2U &&
                        after.Segments == before.Segments + 5U &&
                        after.PostStencilSegments == before.PostStencilSegments + 3U &&
                        after.PostStencilPrepassDraws == before.PostStencilPrepassDraws + 14U &&
                        after.AfterStencilDraws == before.AfterStencilDraws + 6U &&
                        after.AfterStencilVertices == before.AfterStencilVertices + 360U &&
                        after.FarPlaneOrTinySkippedDraws == before.FarPlaneOrTinySkippedDraws + 4U &&
                        after.FarPlaneOrTinySkippedVertices == before.FarPlaneOrTinySkippedVertices + 24U,
                    "AddDepthPrepassCensus/ReadDepthPrepassCensus must accumulate all fields atomically");
          }
        }
        // Wave 24B: HD pack world mip sharpness (-0.50 sampler LOD bias, 2048px
        // BC7 texcache budget) and EASU ScaleForce bypass closures (1.0x 2D/ortho
        // backdrops + >=64px blended decals).
        {
          using Fast::Deko3d::MakePicaReplacementSamplerKey;
          using Fast::Deko3d::ShouldGpuScaleForceTexture;
          using Fast::Deko3d::kPicaAlphaAtlasMipLodBiasQuarters;
          using Fast::Deko3d::kPicaReplacementWorldMipLodBiasQuarters;
          using Sm3dl::Renderer::ResolveSwitchTexturePackLimits;

          Fast::Renderer3ds::PicaTextureView worldTex{};
          worldTex.Width = 128U;
          worldTex.Height = 128U;
          worldTex.NativeFormat = 12U;
          const auto hdWorldKey = MakePicaReplacementSamplerKey(worldTex, 1024U, 1024U, 6U, 0);
          const auto hdMediumWorldKey = MakePicaReplacementSamplerKey(worldTex, 512U, 512U, 6U, 0);
          const auto hdMediumCutoutKey = MakePicaReplacementSamplerKey(worldTex, 512U, 512U, 6U, 0, true);
          const auto hdCutoutKey = MakePicaReplacementSamplerKey(worldTex, 1024U, 1024U, 6U, 0, true);
          const auto same1xWorldKey = MakePicaReplacementSamplerKey(worldTex, 128U, 128U, 6U, 0);
          const auto singleMipHdKey = MakePicaReplacementSamplerKey(worldTex, 1024U, 1024U, 1U, 0);
          Fast::Renderer3ds::PicaTextureView fontTex = worldTex;
          fontTex.NativeFormat = 11U;
          const auto hdFontKey = MakePicaReplacementSamplerKey(fontTex, 1024U, 1024U, 3U, 0);
          Require(kPicaReplacementWorldMipLodBiasQuarters == 0 &&
                      Fast::Deko3d::kPicaReplacementMediumWorldMipLodBiasQuarters == -2 &&
                      hdWorldKey.DrsLodBiasQuarters == 0 &&
                      hdMediumWorldKey.DrsLodBiasQuarters == -2 &&
                      hdMediumCutoutKey.DrsLodBiasQuarters == 0 &&
                      hdCutoutKey.DrsLodBiasQuarters == 0 &&
                      same1xWorldKey.DrsLodBiasQuarters == 0 &&
                      singleMipHdKey.DrsLodBiasQuarters == 0 &&
                      hdFontKey.DrsLodBiasQuarters == kPicaAlphaAtlasMipLodBiasQuarters,
                  "multi-mip upscaled HD world replacements apply -0.50 on <=512x512 opaque world, 0.00 on >512px and cutouts, and -0.75 on alpha-atlas fonts");

          // BC7 texcache-backed world limit allows 2048px (4 MiB in BC7) except in
          // constrained applet mode or when TextureCacheEnabled is false.
          const auto bc7WorldLim = ResolveSwitchTexturePackLimits(false, 256U, 256U, 0U, true, false);
          const auto appletBc7Lim = ResolveSwitchTexturePackLimits(false, 256U, 256U, 0U, true, true);
          const auto noCacheWorldLim = ResolveSwitchTexturePackLimits(false, 256U, 256U, 0U, false, false);
          Require(bc7WorldLim.MaxDimension == 2048U && bc7WorldLim.MaxBytes == (16ULL << 20) &&
                      appletBc7Lim.MaxDimension == 1024U && appletBc7Lim.MaxBytes == (4ULL << 20) &&
                      noCacheWorldLim.MaxDimension == 1024U && noCacheWorldLim.MaxBytes == (4ULL << 20),
                  "Wave 24B: ResolveSwitchTexturePackLimits allows 2048px for BC7 texcache world textures outside applet mode");

          // 1.0x pack replacements on 2D/ortho backdrops pass allowLargeUnreplaced2d
          // while >=2x HD pack replacements and font formats remain excluded.
          Require(ShouldGpuScaleForceTexture(true, true, false, 256U, 256U, true, 256U, 256U, true, 12U, false, 1U) &&
                      !ShouldGpuScaleForceTexture(true, true, false, 256U, 256U, true, 512U, 512U, true, 12U, false, 1U) &&
                      !ShouldGpuScaleForceTexture(true, true, false, 256U, 256U, true, 256U, 256U, false, 12U, false, 1U) &&
                      !ShouldGpuScaleForceTexture(true, true, false, 256U, 256U, true, 256U, 256U, true, 11U, false, 1U),
                  "Wave 24B: 1.0x 2D/ortho pack backdrops upscale when allowLargeUnreplaced2d is active");

          // Soft translucent VFX & 32x64/64x32 shadow-gradient atlases stay native while
          // 64x64 / 128x64 blended decals and opaque 32x64 world textures upscale via EASU.
          Require(!ShouldGpuScaleForceTexture(true, false, false, 32U, 32U, false, 0U, 0U, false, 12U, false, 1U, false, true, false) &&
                      !ShouldGpuScaleForceTexture(true, false, false, 32U, 64U, false, 0U, 0U, false, 12U, false, 1U, false, true, false) &&
                      !ShouldGpuScaleForceTexture(true, false, false, 64U, 32U, false, 0U, 0U, false, 12U, false, 1U, false, true, false) &&
                      ShouldGpuScaleForceTexture(true, false, false, 32U, 64U, false, 0U, 0U, false, 12U, false, 1U, false, false, false) &&
                      ShouldGpuScaleForceTexture(true, false, false, 64U, 64U, false, 0U, 0U, false, 12U, false, 1U, false, true, false) &&
                      ShouldGpuScaleForceTexture(true, false, false, 128U, 64U, false, 0U, 0U, false, 12U, false, 1U, false, true, false),
                  "Wave 24B/28: 64x64 and 128x64 blended decals + opaque 32x64 upscale while <=32x64 soft VFX/shadows stay native");

          // Frame-0 dynamic atlas seed saturates ScaleForce budget and defers Band 0 to Frame 1+.
          {
            using Fast::Deko3d::CanAdvanceProgressiveScaleForceBand;
            using Fast::Deko3d::ComputeProgressiveAtlasBandCount;
            using Fast::Deko3d::PicaScaleForceFrameBudget;
            using Fast::Deko3d::ProgressiveAtlasBand;
            using Fast::Deko3d::ProgressiveAtlasRefreshState;

            const uint32_t bands = ComputeProgressiveAtlasBandCount(1024U, 1024U, 4U, /*docked=*/true, false);
            Require(bands > 1U, "Wave 24B: 1024x1024 -> 4096x4096 dynamic atlas must plan multiple progressive bands");
            ProgressiveAtlasRefreshState prog{};
            prog.BeginDeferredAfterSeed(1024U, 1024U, 4U, bands, /*frame=*/100U);
            Require(prog.Active() && !prog.CanAdvanceOnFrame(100U) && prog.CanAdvanceOnFrame(101U),
                    "Wave 24B: Frame-0 seed must defer Band 0 to Frame 1");
            PicaScaleForceFrameBudget budget{};
            budget.BeginFrame(/*docked=*/true, /*opaqueBlackout=*/false);
            const uint64_t seedCharge = std::max<uint64_t>(budget.MaxPixels(), 4096ULL * 4096ULL);
            budget.RecordPixels(seedCharge);
            Require(!budget.CanConsume(1U) && !budget.CanConsumeStaticWorld(1U) &&
                        !CanAdvanceProgressiveScaleForceBand(budget, 0U, prog.NextBandDstPixels()),
                    "Wave 24B: charging Frame-0 seed must saturate ScaleForce budget so static world passes defer to Frame 1+");
            ProgressiveAtlasBand band0{};
            Require(prog.AdvanceBand(101U, band0) && band0.BandIndex == 0U && band0.SrcRect.Y == 0U,
                    "Wave 24B: Band 0 must begin cleanly on Frame 1 after deferred seed");
          }
        }
        // Wave 25A: frame-boundary post-pass preservation, legacy pack VS guard,
        // depth-only RT binding (rtCount=0), interleaved SMAA+Bloom, constant-blend
        // no-op/identity ROP folding, 1:1 nearest direct scanout, and per-stage shader rebind.
        {
          using namespace Fast::Deko3d;
          using E = Fast::Renderer3ds::NativeBlendEquation;
          using F = Fast::Renderer3ds::NativeBlendFactor;
          using L = Fast::Renderer3ds::PicaLogicOperation;

          // 1. Frame-boundary post-pass re-arm + no-HUD COW snapshot reset/apply gates.
          static_assert(ShouldRearmPicaTargetPostPassAtBeginFrame(false, false));
          static_assert(ShouldRearmPicaTargetPostPassAtBeginFrame(false, true));
          static_assert(ShouldRearmPicaTargetPostPassAtBeginFrame(true, true));
          static_assert(!ShouldRearmPicaTargetPostPassAtBeginFrame(true, false));
          Require(ShouldRearmPicaTargetPostPassAtBeginFrame(false, false) &&
                      ShouldRearmPicaTargetPostPassAtBeginFrame(false, true) &&
                      ShouldRearmPicaTargetPostPassAtBeginFrame(true, true) &&
                      !ShouldRearmPicaTargetPostPassAtBeginFrame(true, false),
                  "Wave 25A: BeginFrame must preserve pending 3D post-pass state across frame boundary");

          static_assert(ShouldResetPendingSnapshotBeforeNoHudPost(42U, 0x18000000U, 42U, 0x18000000U));
          static_assert(!ShouldResetPendingSnapshotBeforeNoHudPost(41U, 0x18000000U, 42U, 0x18000000U));
          static_assert(!ShouldResetPendingSnapshotBeforeNoHudPost(42U, 0x18100000U, 42U, 0x18000000U));
          Require(ShouldResetPendingSnapshotBeforeNoHudPost(99U, 0x18200000U, 99U, 0x18200000U) &&
                      !ShouldResetPendingSnapshotBeforeNoHudPost(98U, 0x18200000U, 99U, 0x18200000U) &&
                      !ShouldResetPendingSnapshotBeforeNoHudPost(99U, 0x18280000U, 99U, 0x18200000U),
                  "Wave 25A: matching pending COW snapshot resets before no-HUD post; mismatched snapshot preserves");

          Require(PicaTransferNeedsNoHudPostPass(true, false, true, false, true, true) &&
                      !PicaTransferNeedsNoHudPostPass(true, true, true, false, true, true) &&
                      !PicaTransferNeedsNoHudPostPass(true, false, true, true, true, true) &&
                      !PicaTransferNeedsNoHudPostPass(false, false, true, false, true, true),
                  "Wave 25A: COW snapshot no-HUD post pass runs only on unsettled primary top 3D frames");

          // 2. Optional PositionOnly VS ready-only variant guard (protects legacy packs).
          static_assert(IsOptionalReadyOnlyVertexVariant(ShaderStage::Vertex, kShaderDialectPositionOnly));
          static_assert(IsOptionalReadyOnlyVertexVariant(
              ShaderStage::Vertex,
              static_cast<uint16_t>(kShaderDialectPositionOnly | kShaderDialectCanonicalizeNormquat)));
          static_assert(!IsOptionalReadyOnlyVertexVariant(ShaderStage::Vertex, 0U));
          static_assert(!IsOptionalReadyOnlyVertexVariant(ShaderStage::Vertex, kShaderDialectCanonicalizeNormquat));
          static_assert(!IsOptionalReadyOnlyVertexVariant(ShaderStage::Vertex, kShaderDialectBoolSpecialized));
          static_assert(!IsOptionalReadyOnlyVertexVariant(
              ShaderStage::Vertex,
              static_cast<uint16_t>(kShaderDialectPositionOnly | kShaderDialectBoolSpecialized)));
          static_assert(!IsOptionalReadyOnlyVertexVariant(ShaderStage::Fragment, kShaderDialectPositionOnly));
          Require(IsOptionalReadyOnlyVertexVariant(ShaderStage::Vertex, kShaderDialectPositionOnly) &&
                      !IsOptionalReadyOnlyVertexVariant(ShaderStage::Vertex, kShaderDialectCanonicalizeNormquat) &&
                      !IsOptionalReadyOnlyVertexVariant(
                          ShaderStage::Vertex,
                          static_cast<uint16_t>(kShaderDialectPositionOnly | kShaderDialectBoolSpecialized)) &&
                      !IsOptionalReadyOnlyVertexVariant(ShaderStage::Fragment, kShaderDialectPositionOnly),
                  "Wave 25A: PositionOnly VS (0x20/0x28) must be ready-only while generic and opt-in bool-spec stay normal");

          // 3. True depth-only RT binding (rtCount = 0) early-out and draw gate.
          static_assert(CanSkipBindPicaDepthOnly(true, true, false, false));
          static_assert(CanSkipBindPicaDepthOnly(true, true, true, true));
          static_assert(!CanSkipBindPicaDepthOnly(false, true, false, false));
          static_assert(!CanSkipBindPicaDepthOnly(false, true, true, true));
          static_assert(!CanSkipBindPicaDepthOnly(true, false, false, false));
          static_assert(!CanSkipBindPicaDepthOnly(true, true, false, true));
          static_assert(ShouldBindPicaDepthOnlyForDraw(true, true));
          static_assert(!ShouldBindPicaDepthOnlyForDraw(false, true));
          static_assert(!ShouldBindPicaDepthOnlyForDraw(true, false));
          Require(CanSkipBindPicaDepthOnly(true, true, false, false) &&
                      !CanSkipBindPicaDepthOnly(false, true, false, false) &&
                      !CanSkipBindPicaDepthOnly(true, true, true, false) &&
                      ShouldBindPicaDepthOnlyForDraw(true, true) &&
                      !ShouldBindPicaDepthOnlyForDraw(false, true),
                  "Wave 25A: BindPicaDepthOnly must never early-out while RT0 color is still bound");

          // 4. Interleaved fused SMAA Pass 1/2 + Bloom Pass 0/1/2 eligibility gate.
          static_assert(CanInterleaveFusedSmaaAndBloom(true, true));
          static_assert(!CanInterleaveFusedSmaaAndBloom(true, false));
          static_assert(!CanInterleaveFusedSmaaAndBloom(false, true));
          static_assert(!CanInterleaveFusedSmaaAndBloom(false, false));
          Require(CanInterleaveFusedSmaaAndBloom(true, true) &&
                      !CanInterleaveFusedSmaaAndBloom(true, false) &&
                      !CanInterleaveFusedSmaaAndBloom(false, true) &&
                      !CanInterleaveFusedSmaaAndBloom(false, false),
                  "Wave 25A: interleaved SMAA+Bloom activates iff both fused SMAA post and bloom image are active");

          // 5. Provable constant-blend no-op whole-draw skip + constant-identity ROP fold.
          {
            constexpr float kZero[4] = {0.0F, 0.0F, 0.0F, 0.0F};
            constexpr float kOne[4] = {1.0F, 1.0F, 1.0F, 1.0F};
            constexpr float kMixed[4] = {0.0F, 0.5F, 0.0F, 1.0F};
            const float kNan[4] = {std::numeric_limits<float>::quiet_NaN(), 0.0F, 0.0F, 0.0F};
            const float kInf[4] = {0.0F, 0.0F, 0.0F, std::numeric_limits<float>::infinity()};

            static_assert(PicaBlendFactorIsConstZero(F::Zero, kOne, 0xFU, false));
            static_assert(PicaBlendFactorIsConstZero(F::ConstantAlpha, kZero, 0xFU, false));
            static_assert(PicaBlendFactorIsConstZero(F::OneMinusConstantAlpha, kOne, 0xFU, false));
            static_assert(PicaBlendFactorIsConstZero(F::ConstantColor, kZero, 0x7U, false));
            static_assert(PicaBlendFactorIsConstZero(F::ConstantColor, kMixed, 0x5U, false));
            static_assert(!PicaBlendFactorIsConstZero(F::ConstantColor, kMixed, 0x7U, false));
            static_assert(!PicaBlendFactorIsConstZero(F::ConstantColor, kMixed, 0xFU, true));
            static_assert(PicaBlendFactorIsConstZero(F::OneMinusConstantColor, kMixed, 0xFU, true));
            static_assert(PicaBlendFactorIsConstOne(F::One, kZero, 0xFU, false));
            static_assert(PicaBlendFactorIsConstOne(F::ConstantAlpha, kOne, 0xFU, false));
            static_assert(PicaBlendFactorIsConstOne(F::OneMinusConstantAlpha, kZero, 0xFU, false));
            static_assert(PicaBlendFactorIsConstOne(F::ConstantColor, kOne, 0x7U, false));
            static_assert(PicaBlendFactorIsConstOne(F::ConstantColor, kMixed, 0xFU, true));
            static_assert(!PicaBlendFactorIsConstOne(F::ConstantColor, kMixed, 0x7U, false));
            static_assert(!PicaBlendFactorIsConstZero(F::SourceAlpha, kZero, 0xFU, false));
            static_assert(!PicaBlendFactorIsConstOne(F::SourceAlpha, kOne, 0xFU, false));

            Require(!PicaBlendFactorIsConstZero(F::ConstantColor, kNan, 0x7U, false) &&
                        !PicaBlendFactorIsConstZero(F::ConstantAlpha, kInf, 0xFU, false) &&
                        !PicaBlendFactorIsConstOne(F::ConstantColor, kNan, 0x7U, false) &&
                        !PicaBlendFactorIsConstOne(F::ConstantAlpha, kInf, 0xFU, false),
                    "Wave 25A: non-finite constant blend values must conservatively return false");

            // Constant-blend no-op: constA = 0.0 -> src*0 + dst*1 == dst.
            Fast::Renderer3ds::NativeBlendState constFade{};
            constFade.Enabled = true;
            constFade.EquationRgb = E::Add;
            constFade.EquationAlpha = E::Add;
            constFade.SourceRgb = F::ConstantAlpha;
            constFade.DestRgb = F::OneMinusConstantAlpha;
            constFade.SourceAlpha = F::ConstantColor;
            constFade.DestAlpha = F::OneMinusConstantColor;
            constFade.ConstantColor[0] = 0.5F;
            constFade.ConstantColor[1] = 0.25F;
            constFade.ConstantColor[2] = 0.75F;
            constFade.ConstantColor[3] = 0.0F;
            const PicaOutputMergerPlan fadeMerger = PlanPicaOutputMerger(constFade, L::Copy, 0xFU);
            Require(fadeMerger.BlendEnable && fadeMerger.UsesConstantColor,
                    "Wave 25A: PlanPicaOutputMerger keeps ConstantColor flag intact");
            Require(IsPicaDrawProvablyConstantBlendNoOp(fadeMerger, constFade, false, false, 0U, false),
                    "Wave 25A: ConstantAlpha(0)/OneMinusConstantAlpha(1) + Alpha ConstantColor([3]==0) skips whole draw");
            Require(!IsPicaDrawProvablyConstantBlendNoOp(fadeMerger, constFade, true, false, 0U, false) &&
                        !IsPicaDrawProvablyConstantBlendNoOp(fadeMerger, constFade, false, true, 0U, false) &&
                        !IsPicaDrawProvablyConstantBlendNoOp(fadeMerger, constFade, false, false, 3U, false) &&
                        !IsPicaDrawProvablyConstantBlendNoOp(fadeMerger, constFade, false, false, 0U, true),
                    "Wave 25A: depth write, stencil write, frag op mode, or bottom scrim must block constant-blend no-op skip");
            Fast::Renderer3ds::NativeBlendState badEq = constFade;
            badEq.EquationRgb = E::Subtract;
            Require(!IsPicaDrawProvablyConstantBlendNoOp(PlanPicaOutputMerger(badEq, L::Copy, 0xFU),
                                                         badEq, false, false, 0U, false),
                    "Wave 25A: non-Add equation must not be treated as constant-blend no-op");
            // Alpha masked off (0x7) ignores non-constant alpha factors.
            Fast::Renderer3ds::NativeBlendState rgbOnlyNoOp = constFade;
            rgbOnlyNoOp.SourceAlpha = F::SourceAlpha;
            rgbOnlyNoOp.DestAlpha = F::Zero;
            Require(!IsPicaDrawProvablyConstantBlendNoOp(PlanPicaOutputMerger(rgbOnlyNoOp, L::Copy, 0xFU),
                                                         rgbOnlyNoOp, false, false, 0U, false) &&
                        IsPicaDrawProvablyConstantBlendNoOp(PlanPicaOutputMerger(rgbOnlyNoOp, L::Copy, 0x7U),
                                                            rgbOnlyNoOp, false, false, 0U, false),
                    "Wave 25A: constant-blend no-op checks only channels enabled in ColorMask");

            // Constant-identity blend fold: constA = 1.0 -> src*1 + dst*0 == src.
            constFade.ConstantColor[3] = 1.0F;
            const PicaOutputMergerPlan idMerger = PlanPicaOutputMerger(constFade, L::Copy, 0xFU);
            Require(IsPicaDrawProvablyConstantBlendIdentity(idMerger, constFade, false) &&
                        !IsPicaDrawProvablyConstantBlendIdentity(idMerger, constFade, true),
                    "Wave 25A: constant-identity blend folds when glyphOutline is inactive and blocks when active");
            // Non-exact constant (0.99F) must not fold.
            constFade.ConstantColor[3] = 0.99F;
            Require(!IsPicaDrawProvablyConstantBlendIdentity(idMerger, constFade, false) &&
                        !IsPicaDrawProvablyConstantBlendNoOp(idMerger, constFade, false, false, 0U, false),
                    "Wave 25A: fractional ConstantColor must neither skip nor fold");
            // Partial RGB mask (0x7) with One/Zero RGB and SourceAlpha/OneMinusSourceAlpha Alpha folds to identity.
            Fast::Renderer3ds::NativeBlendState rgbIdentityBlend{};
            rgbIdentityBlend.Enabled = true;
            rgbIdentityBlend.EquationRgb = E::Add;
            rgbIdentityBlend.EquationAlpha = E::Add;
            rgbIdentityBlend.SourceRgb = F::One;
            rgbIdentityBlend.DestRgb = F::Zero;
            rgbIdentityBlend.SourceAlpha = F::SourceAlpha;
            rgbIdentityBlend.DestAlpha = F::OneMinusSourceAlpha;
            Require(IsPicaDrawProvablyConstantBlendIdentity(
                        PlanPicaOutputMerger(rgbIdentityBlend, L::Copy, 0x7U), rgbIdentityBlend, false) &&
                        !IsPicaDrawProvablyConstantBlendIdentity(
                            PlanPicaOutputMerger(rgbIdentityBlend, L::Copy, 0xFU), rgbIdentityBlend, false),
                    "Wave 25A: RGB-only One/Zero blend with masked alpha folds to ROP identity");
          }

          // 6. 1:1 nearest-sampler direct scanout + per-stage dkCmdBufBindShaders split.
          static_assert(CanUseNearestDirectPicaScanout(false, false, false, false, 0.0F, 0.0F, 1920, 1080, 1080U, 1920U));
          static_assert(CanUseNearestDirectPicaScanout(false, false, false, false, 0.0F, 0.0F, 1280, 720, 720U, 1280U));
          static_assert(!CanUseNearestDirectPicaScanout(true, false, false, false, 0.0F, 0.0F, 1920, 1080, 1080U, 1920U));
          static_assert(!CanUseNearestDirectPicaScanout(false, true, false, false, 0.0F, 0.0F, 1920, 1080, 1080U, 1920U));
          static_assert(!CanUseNearestDirectPicaScanout(false, false, true, false, 0.0F, 0.0F, 1920, 1080, 1080U, 1920U));
          static_assert(!CanUseNearestDirectPicaScanout(false, false, false, true, 0.0F, 0.0F, 1920, 1080, 1080U, 1920U));
          static_assert(!CanUseNearestDirectPicaScanout(false, false, false, false, 240.0F, 0.0F, 1920, 1080, 1080U, 1920U));
          static_assert(!CanUseNearestDirectPicaScanout(false, false, false, false, 0.0F, 400.0F, 1920, 1080, 1080U, 1920U));
          static_assert(!CanUseNearestDirectPicaScanout(false, false, false, false, 0.0F, 0.0F, 1920, 1080, 720U, 1280U));
          static_assert(!CanUseNearestDirectPicaScanout(false, false, false, false, 0.0F, 0.0F, 1920, 1080, 1920U, 1080U));
          Require(CanUseNearestDirectPicaScanout(false, false, false, false, 0.0F, 0.0F, 1920, 1080, 1080U, 1920U) &&
                      !CanUseNearestDirectPicaScanout(false, false, false, false,
                                                      std::numeric_limits<float>::quiet_NaN(), 0.0F,
                                                      1920, 1080, 1080U, 1920U) &&
                      !CanUseNearestDirectPicaScanout(false, false, false, false, 0.0F, 0.0F, 0, 1080, 1080U, 0U),
                  "Wave 25A: nearest direct scanout triggers only on plain 1:1 rotated pixel-aligned copies");

          {
            const int vsA = 1;
            const int vsB = 2;
            const int fsA = 3;
            const int fsB = 4;
            const auto cold = PlanPicaShaderRebind(false, &vsA, &fsA, &vsA, &fsA);
            const auto same = PlanPicaShaderRebind(true, &vsA, &fsA, &vsA, &fsA);
            const auto vsOnly = PlanPicaShaderRebind(true, &vsA, &fsA, &vsB, &fsA);
            const auto fsOnly = PlanPicaShaderRebind(true, &vsA, &fsA, &vsA, &fsB);
            const auto both = PlanPicaShaderRebind(true, &vsA, &fsA, &vsB, &fsB);
            Require(cold.BindVertex && cold.BindFragment &&
                        !same.BindVertex && !same.BindFragment &&
                        vsOnly.BindVertex && !vsOnly.BindFragment &&
                        !fsOnly.BindVertex && fsOnly.BindFragment &&
                        both.BindVertex && both.BindFragment,
                    "Wave 25A: PlanPicaShaderRebind must only rebind changed shader stages once ShadersValid is true");
          }

          // Wave 25B: 3-bit replLodKey packing (0..4 quarters), native multi-mip
          // bump-map Linear mip + -0.50 LOD bias + L1 key isolation, compact UBO
          // clamped-LOD packing, and static 4x ScaleForce native-source mip seeding.
          {
            using Fast::Deko3d::kPicaNativeBumpMapMipLodBiasQuarters;
            using Fast::Deko3d::MakePicaNativeSamplerKey;
            using Fast::Deko3d::MakePicaTextureKey;
            using Fast::Deko3d::PackCompactPicaFragmentUniforms;
            using Fast::Deko3d::PackPicaReplacementLodKey;
            using Fast::Deko3d::PackPicaTextureKeyMode;
            using Fast::Deko3d::PicaMipFilter;
            using Fast::Deko3d::PlanScaleForceStaticMipStep;
            using Fast::Deko3d::ScaleForceMipSource;

            // 1) PackPicaReplacementLodKey uses 3 bits/slot (0..4) without saturating -4 to -3 or colliding with bit 12.
            const uint16_t kSlot0_q3 = PackPicaReplacementLodKey(0x1U, {-3, 0, 0});
            const uint16_t kSlot0_q4 = PackPicaReplacementLodKey(0x1U, {-4, 0, 0});
            const uint16_t kSlot1_q4 = PackPicaReplacementLodKey(0x2U, {0, -4, 0});
            const uint16_t kSlot2_q3 = PackPicaReplacementLodKey(0x4U, {0, 0, -3});
            const uint16_t kSlot2_q4 = PackPicaReplacementLodKey(0x4U, {0, 0, -4});
            const uint16_t kAll_q4 = PackPicaReplacementLodKey(0x7U, {-4, -4, -4});
            Require(kSlot0_q3 != kSlot0_q4 && kSlot2_q3 != kSlot2_q4 && kSlot0_q4 != kSlot1_q4 &&
                        kAll_q4 < 4096U && (kAll_q4 & 0x7U) == 0x7U &&
                        ((kAll_q4 >> 3U) & 0x7U) == 4U && ((kAll_q4 >> 6U) & 0x7U) == 4U &&
                        ((kAll_q4 >> 9U) & 0x7U) == 4U,
                    "Wave 25B: PackPicaReplacementLodKey encodes 0..4 quarters across 3 slots inside 12 bits");
            Require(PackPicaReplacementLodKey(0x1U, {-4, -4, -4}) == kSlot0_q4 &&
                        PackPicaReplacementLodKey(0x0U, {-4, -4, -4}) == 0U,
                    "Wave 25B: PackPicaReplacementLodKey ignores unmasked texture slots");

            // 2) Native multi-mip bump/normal maps promote Nearest -> Linear mip & -2 quarters (-0.50F),
            //    and PackPicaTextureKeyMode isolates bump vs non-bump entries in mTextureL1.
            Fast::Renderer3ds::PicaTextureView bumpTex{};
            bumpTex.Width = 128U;
            bumpTex.Height = 128U;
            bumpTex.NativeFormat = 12U;
            bumpTex.MinLinear = true;
            bumpTex.MagLinear = true;
            bumpTex.MipLinear = false; // Nearest mip authored by game
            bumpTex.MaxMipLevel = 3U;
            const auto bumpMultiKey = MakePicaNativeSamplerKey(bumpTex, 4U, /*isBumpMap=*/true);
            const auto nonBumpMultiKey = MakePicaNativeSamplerKey(bumpTex, 4U, /*isBumpMap=*/false);
            const auto bumpSingleKey = MakePicaNativeSamplerKey(bumpTex, 1U, /*isBumpMap=*/true);
            Require(bumpMultiKey.Mip == PicaMipFilter::Linear &&
                        bumpMultiKey.DrsLodBiasQuarters == kPicaNativeBumpMapMipLodBiasQuarters &&
                        kPicaNativeBumpMapMipLodBiasQuarters == -2 &&
                        nonBumpMultiKey.Mip == PicaMipFilter::Nearest &&
                        nonBumpMultiKey.DrsLodBiasQuarters == 0 &&
                        bumpSingleKey.Mip == PicaMipFilter::None &&
                        bumpSingleKey.DrsLodBiasQuarters == 0,
                    "Wave 25B: MakePicaNativeSamplerKey promotes multi-mip linear bump maps to trilinear + -0.50 bias");
            Fast::Renderer3ds::PicaTextureView pointBump = bumpTex;
            pointBump.MinLinear = false;
            const auto pointBumpKey = MakePicaNativeSamplerKey(pointBump, 4U, /*isBumpMap=*/true);
            Require(pointBumpKey.Mip == PicaMipFilter::Nearest &&
                        pointBumpKey.DrsLodBiasQuarters == kPicaNativeBumpMapMipLodBiasQuarters,
                    "Wave 25B: point-filtered multi-mip bump map keeps Nearest mip while applying -0.50 bias");
            const auto l1NonBump = MakePicaTextureKey(bumpTex, 0x55AAULL, PackPicaTextureKeyMode(0U, 0, false, false));
            const auto l1Bump = MakePicaTextureKey(bumpTex, 0x55AAULL, PackPicaTextureKeyMode(0U, 0, false, true));
            Require(!(l1NonBump == l1Bump) &&
                        (PackPicaTextureKeyMode(0U, 0, false, true) & 0x20U) != 0U &&
                        (PackPicaTextureKeyMode(0U, 0, false, false) & 0x20U) == 0U,
                    "Wave 25B: PackPicaTextureKeyMode prevents bump vs non-bump L1 aliasing");

            // 3) PackCompactPicaFragmentUniforms applies clampedLodBias even on partial tail copies (>144 B).
            std::vector<uint8_t> legacyUbo(Fast::Sm3dl::kPicaPackedFragmentLegacyUniformSize, 0x33U);
            const std::array<float, 4> rawBias{1.5F, 0.75F, -0.5F, 0.0F};
            const std::array<float, 4> clampedBias{0.0F, 0.0F, 0.0F, 0.0F};
            std::memcpy(legacyUbo.data() + Fast::Sm3dl::kPicaPackedFragmentTextureLodBiasOffset,
                        rawBias.data(), sizeof(rawBias));
            std::array<uint8_t, Fast::Sm3dl::kPicaPackedFragmentCompactUniformSize> packedBuf{};
            const size_t n160 = PackCompactPicaFragmentUniforms(
                legacyUbo, packedBuf.data(), Fast::Sm3dl::kPicaPackedFragmentCompactBaseUniformSize, &clampedBias);
            std::array<float, 4> readBack{};
            std::memcpy(readBack.data(), packedBuf.data() + Fast::Sm3dl::kPicaPackedFragmentCompactTextureLodBiasOffset,
                        sizeof(readBack));
            Require(n160 == 160U && packedBuf[0] == 0x33U && packedBuf[143] == 0x33U &&
                        readBack[0] == 0.0F && readBack[1] == 0.0F && readBack[2] == 0.0F,
                    "Wave 25B: PackCompactPicaFragmentUniforms writes clamped LOD bias at compact offset 144");
            packedBuf.fill(0xAAU);
            const size_t n148 = PackCompactPicaFragmentUniforms(
                legacyUbo, packedBuf.data(), Fast::Sm3dl::kPicaPackedFragmentCompactPrefixBytes + 4U, &clampedBias);
            float partialLane0 = 9.0F;
            std::memcpy(&partialLane0, packedBuf.data() + Fast::Sm3dl::kPicaPackedFragmentCompactTextureLodBiasOffset,
                        sizeof(partialLane0));
            Require(n148 == 148U && partialLane0 == 0.0F,
                    "Wave 25B: PackCompactPicaFragmentUniforms clamps partial tail copies above prefix cleanly");

            // 4) PlanScaleForceStaticMipStep seeds 4x Mip 2 from native Mip 0 and Mip 3+ from native Mip (lv - 2),
            //    falling back cleanly to linear downsample when native mips run out or scale != 4x.
            const auto sMip1 = PlanScaleForceStaticMipStep(1U, 128U, 128U, 4U, 512U, 512U, true);
            const auto sMip2 = PlanScaleForceStaticMipStep(2U, 128U, 128U, 4U, 512U, 512U, true);
            const auto sMip3 = PlanScaleForceStaticMipStep(3U, 128U, 128U, 4U, 512U, 512U, true);
            const auto sMip5 = PlanScaleForceStaticMipStep(5U, 128U, 128U, 4U, 512U, 512U, true);
            const auto sMip6 = PlanScaleForceStaticMipStep(6U, 128U, 128U, 4U, 512U, 512U, true);
            const auto sSingleSrcMip2 = PlanScaleForceStaticMipStep(2U, 128U, 128U, 1U, 512U, 512U, true);
            const auto sSingleSrcMip3 = PlanScaleForceStaticMipStep(3U, 128U, 128U, 1U, 512U, 512U, true);
            const auto s2xMip2 = PlanScaleForceStaticMipStep(2U, 128U, 128U, 4U, 256U, 256U, true);
            const auto sNoSrcMip2 = PlanScaleForceStaticMipStep(2U, 128U, 128U, 4U, 512U, 512U, false);
            Require(sMip1.Source == ScaleForceMipSource::DownsamplePrevMip && sMip1.Width == 256U && sMip1.Height == 256U &&
                        sMip2.Source == ScaleForceMipSource::CopyNativeSourceMip && sMip2.SourceMipLevel == 0U &&
                        sMip2.Width == 128U && sMip2.Height == 128U &&
                        sMip3.Source == ScaleForceMipSource::CopyNativeSourceMip && sMip3.SourceMipLevel == 1U &&
                        sMip3.Width == 64U && sMip3.Height == 64U &&
                        sMip5.Source == ScaleForceMipSource::CopyNativeSourceMip && sMip5.SourceMipLevel == 3U &&
                        sMip5.Width == 16U && sMip5.Height == 16U &&
                        sMip6.Source == ScaleForceMipSource::DownsamplePrevMip && sMip6.SourceMipLevel == 5U &&
                        sMip6.Width == 8U && sMip6.Height == 8U &&
                        sSingleSrcMip2.Source == ScaleForceMipSource::CopyNativeSourceMip && sSingleSrcMip2.SourceMipLevel == 0U &&
                        sSingleSrcMip3.Source == ScaleForceMipSource::DownsamplePrevMip &&
                        s2xMip2.Source == ScaleForceMipSource::DownsamplePrevMip &&
                        sNoSrcMip2.Source == ScaleForceMipSource::DownsamplePrevMip,
                    "Wave 25B: PlanScaleForceStaticMipStep seeds 4x Mip 2..N from native Mip (lv-2) and falls back cleanly");
          }

          // Wave 25D: Generation-guarded borrowed fragment UBO dedup, FogLut
          // content hashing, and zero-hazard FloatLut in-place ring recycling.
          {
            using Fast::Deko3d::ClampPicaReplacementFragmentLodBias;
            using Fast::Deko3d::ComputePicaFogLutContentHash;
            using Fast::Deko3d::IsPicaFloatLutSlotSafeToRecycle;
            using Fast::Deko3d::kPicaFloatLutSafeRecycleFrames;
            using Fast::Deko3d::kPicaFloatLutSoftCap;
            using Fast::Deko3d::PicaFloatLutSlotMeta;
            using Fast::Deko3d::PicaUniformDedupCache;
            using Fast::Deko3d::SelectPicaFloatLutRecycleVictim;

            // 1) Generation-guarded borrowExternalPtr in PicaUniformDedupCache:
            //    zero owned payload allocation on borrow, valid reuse while
            //    generation matches, and immediate invalidation when the
            //    borrowed scratch slot is overwritten in-place.
            PicaUniformDedupCache<64U, 2560U, 6144U> fragDedup;
            std::array<uint8_t, Fast::Sm3dl::kPicaPackedFragmentCompactUniformSize> slotBuf{};
            slotBuf.fill(0x11U);
            uint64_t slotGen = 101U;
            constexpr size_t kCompactSz = Fast::Sm3dl::kPicaPackedFragmentCompactUniformSize;
            fragDedup.Remember(1U, 0x30000ULL, 1088U, kCompactSz, slotBuf, kCompactSz, true, nullptr,
                               /*borrowExternalPtr=*/true, &slotGen, slotGen);
            Require(!fragDedup.HasOwnedPayloadStorage(),
                    "Wave 25D: borrowed compact fragment UBO must not allocate owned payload storage");
            const auto hitSame = fragDedup.Find(1U, UINT64_MAX, kCompactSz, slotBuf, kCompactSz, 1088U, true, false);
            Require(hitSame.Found && hitSame.Address == 0x30000ULL,
                    "Wave 25D: borrowed compact fragment UBO must hit while generation matches");

            // Overwrite borrowed scratch slot in-place and bump its generation:
            // neither pointer-identity lookup nor byte-equal lookup from a
            // separate buffer may return the stale GPU address 0x30000ULL.
            slotBuf.fill(0x22U);
            slotGen = 102U;
            const auto missAfterOverwrite =
                fragDedup.Find(1U, UINT64_MAX, kCompactSz, slotBuf, kCompactSz, 1088U, true, false);
            std::array<uint8_t, Fast::Sm3dl::kPicaPackedFragmentCompactUniformSize> otherBuf{};
            otherBuf.fill(0x22U);
            const auto missOtherMatchingOverwritten =
                fragDedup.Find(1U, UINT64_MAX, kCompactSz, otherBuf, kCompactSz, 1088U, true, false);
            Require(!missAfterOverwrite.Found && !missOtherMatchingOverwritten.Found,
                    "Wave 25D: bumped generation must invalidate stale borrowed slot immediately");

            // Direct-compact LOD bias clamping at offset 144.
            std::array<uint8_t, kCompactSz> compactLodBuf{};
            const std::array<float, 4> biasIn{1.25F, -1.0F, 0.5F, 0.0F};
            std::memcpy(compactLodBuf.data() + Fast::Sm3dl::kPicaPackedFragmentCompactTextureLodBiasOffset,
                        biasIn.data(), sizeof(biasIn));
            std::array<float, 4> clampedOut{};
            const bool didClamp = ClampPicaReplacementFragmentLodBias(
                compactLodBuf, 0x3U, clampedOut, {0, -2, 0},
                Fast::Sm3dl::kPicaPackedFragmentCompactTextureLodBiasOffset);
            Require(didClamp && clampedOut[0] == 0.0F && clampedOut[1] == 0.0F && clampedOut[2] == 0.5F,
                    "Wave 25D: ClampPicaReplacementFragmentLodBias must clamp compact offset 144 accurately");

            // 2) ComputePicaFogLutContentHash: zero -> 0, identical arrays -> identical hash,
            //    single-float mutation -> distinct hash.
            std::array<float, 256U> fogZero{};
            std::array<float, 256U> fogA{};
            std::array<float, 256U> fogB{};
            for (size_t i = 0U; i < 256U; ++i) {
              fogA[i] = static_cast<float>(i) * 0.00390625F;
              fogB[i] = fogA[i];
            }
            const uint64_t hZero = ComputePicaFogLutContentHash(fogZero);
            const uint64_t hA = ComputePicaFogLutContentHash(fogA);
            const uint64_t hB = ComputePicaFogLutContentHash(fogB);
            fogB[127U] += 0.015625F;
            const uint64_t hC = ComputePicaFogLutContentHash(fogB);
            Require(hZero == 0ULL && hA != 0ULL && hA != UINT64_MAX && hA == hB && hC != hA,
                    "Wave 25D: ComputePicaFogLutContentHash must be deterministic and collision-sensitive");

            // 3) SelectPicaFloatLutRecycleVictim: strict >= 4-frame GPU hazard safety,
            //    static LUT protection, and bounded image count over 1,800 animated frames.
            static_assert(kPicaFloatLutSafeRecycleFrames >= 4U);
            Require(!IsPicaFloatLutSlotSafeToRecycle(10U, 10U) &&
                        !IsPicaFloatLutSlotSafeToRecycle(10U, 13U) &&
                        IsPicaFloatLutSlotSafeToRecycle(10U, 14U),
                    "Wave 25D: FloatLut recycle safety window must enforce >= 4 frames old");
            std::vector<PicaFloatLutSlotMeta> ring;
            constexpr size_t kStaticCount = 16U;
            size_t createdImages = 0U;
            size_t recycledImages = 0U;
            size_t staticEvictions = 0U;
            for (size_t s = 0U; s < kStaticCount; ++s) {
              ring.push_back({1U, 1U});
              ++createdImages;
            }
            for (uint64_t frame = 1U; frame <= 1800U; ++frame) {
              // Touch all 16 static LUTs every frame.
              for (size_t s = 0U; s < kStaticCount; ++s) {
                if (ring[s].LastUsedFrame != frame) {
                  ring[s].LastUsedFrame = frame;
                  ++ring[s].DistinctFramesUsed;
                }
              }
              // New animated fog LUT every 2 frames (~30/sec).
              if ((frame & 1U) == 0U) {
                if (const auto victim = SelectPicaFloatLutRecycleVictim(ring, frame); victim.has_value()) {
                  Require(IsPicaFloatLutSlotSafeToRecycle(ring[*victim].LastUsedFrame, frame),
                          "Wave 25D: recycled FloatLut violated in-flight GPU safety window");
                  if (*victim < kStaticCount) {
                    ++staticEvictions;
                  }
                  ring[*victim] = {frame, 1U};
                  ++recycledImages;
                } else {
                  ring.push_back({frame, 1U});
                  ++createdImages;
                }
              }
            }
            Require(ring.size() == kPicaFloatLutSoftCap && createdImages == kPicaFloatLutSoftCap &&
                        recycledImages > 800U && staticEvictions == 0U,
                    "Wave 25D: 1,800-frame animated FloatLut simulation must cap creations at softCap with 0 static evictions");

            // 4) Wave 25E: 1x (handheld) primary top-screen targets without clears must re-arm
            //    their post-pass when a second guest frame draws 3D in the same host frame after
            //    a prior primary top-screen transfer already settled FxaaAppliedSinceClear.
            Require(PicaTargetPostPassShouldRearmOnPostTransfer3dDraw(
                        /*secondaryLowerScreen=*/false, /*fxaaAppliedSinceClear=*/true,
                        /*presentedSinceLastRearm=*/true, /*framePostPassActive=*/true),
                    "Wave 25E: 1x post-transfer 3D draw must re-arm post-pass on catch-up guest step");
            Require(!PicaTargetPostPassShouldRearmOnPostTransfer3dDraw(
                        /*secondaryLowerScreen=*/true, true, true, true) &&
                        !PicaTargetPostPassShouldRearmOnPostTransfer3dDraw(
                            false, /*fxaaAppliedSinceClear=*/false, true, true) &&
                        !PicaTargetPostPassShouldRearmOnPostTransfer3dDraw(
                            false, true, /*presentedSinceLastRearm=*/false, true) &&
                        !PicaTargetPostPassShouldRearmOnPostTransfer3dDraw(
                            false, true, true, /*framePostPassActive=*/false),
                    "Wave 25E: 1x post-transfer re-arm must stay off for lower screens, pre-transfer draws, or disabled post");
            Require(PicaDrawNeedsFxaaClass(
                        /*secondaryLowerScreen=*/false, /*depthOnly=*/false, /*colorMask=*/0xFU,
                        720U, 1280U, /*wide=*/true, /*saw3d=*/true, /*fxaaApplied=*/true,
                        /*framePostActive=*/true, /*canRearmPostTransfer=*/true),
                    "Wave 25E: PicaDrawNeedsFxaaClass stays armed for catch-up 3D draw after transfer");
          }

          // Wave 27B:
          // 1) Eliminate multi-frame static-world ScaleForce starvation during
          //    progressive dynamic-atlas seed/band refreshes via reserved 192 Kpx
          //    single-pass static-world allowance.
          // 2) Accelerated 4096x4096 dynamic-atlas progressive EASU convergence
          //    (32 bands @ 512 Kpx live, 16 bands @ 1024 Kpx opaque blackout).
          // 3) Provably 0%-weight Texture Unit 1 (Tex1) TEV elimination gate.
          {
            using namespace Fast::Deko3d;

            // 1) Reserved static-world ScaleForce allowance alongside progressive dynamic bands.
            static_assert(kPicaScaleForceReservedStaticMaxPixels == 196608ULL);
            static_assert(kPicaScaleForceReservedStaticMaxPasses == 1U);
            const uint64_t cloud512x128Mips =
                (512ULL * 128ULL) + ComputePicaScaleForceMipPyramidPixels(512U, 128U, 10U);
            const uint64_t cloud512x256Mips =
                (512ULL * 256ULL) + ComputePicaScaleForceMipPyramidPixels(512U, 256U, 10U);
            const uint64_t large512x512Mips =
                (512ULL * 512ULL) + ComputePicaScaleForceMipPyramidPixels(512U, 512U, 10U);
            const uint64_t dynBandCharge =
                (512ULL * 1024ULL) + ComputePicaScaleForceAreaMipPixels(512ULL * 1024ULL, 3U);

            PicaScaleForceFrameBudget progHh{};
            progHh.BeginFrame(/*docked=*/false, /*opaqueBlackout=*/false);
            progHh.RecordProgressiveDynamicPixels(dynBandCharge);
            Require(progHh.UsedPasses() == 1U && progHh.UsedProgressiveDynamicPasses() == 1U &&
                        progHh.UsedProgressiveDynamicPixels() == dynBandCharge &&
                        progHh.UsedStaticWorldPasses() == 0U && progHh.UsedStaticWorldPixels() == 0U &&
                        !progHh.CanConsume(64ULL * 1024ULL) &&
                        !CanAdvanceProgressiveScaleForceBand(progHh, 0U, 512ULL * 1024ULL),
                    "Wave 27B: progressive dynamic band still blocks stacking of dynamic/2D and secondary bands");
            Require(!progHh.CanConsumeStaticWorld(large512x512Mips) &&
                        !progHh.CanConsumeStaticWorld(kPicaScaleForceReservedStaticMaxPixels + 1ULL) &&
                        progHh.CanConsumeStaticWorld(kPicaScaleForceReservedStaticMaxPixels) &&
                        progHh.CanConsumeStaticWorld(cloud512x128Mips) &&
                        progHh.TryConsumeStaticWorld(cloud512x128Mips),
                    "Wave 27B: reserved static allowance admits 1 <=192 Kpx static pass (512x128 + mips) and rejects >192 Kpx");
            Require(progHh.UsedPasses() == 2U && progHh.UsedStaticWorldPasses() == 1U &&
                        progHh.UsedStaticWorldPixels() == cloud512x128Mips &&
                        !progHh.CanConsumeStaticWorld(16ULL * 1024ULL) &&
                        !progHh.TryConsumeStaticWorld(16ULL * 1024ULL),
                    "Wave 27B: reserved static allowance caps strictly at 1 static pass per progressive dynamic frame");

            // Frame 2: 512x256 + mips (~175 Kpx <= 192 Kpx) also admitted on progressive frame,
            // and a rejected >192 Kpx candidate does not burn the reserved slot.
            progHh.BeginFrame(/*docked=*/false, /*opaqueBlackout=*/false);
            progHh.RecordProgressiveDynamicPixels(dynBandCharge);
            Require(!progHh.TryConsumeStaticWorld(large512x512Mips) &&
                        progHh.UsedStaticWorldPasses() == 0U &&
                        progHh.TryConsumeStaticWorld(cloud512x256Mips) &&
                        progHh.UsedStaticWorldPasses() == 1U &&
                        !progHh.CanConsumeStaticWorld(1U),
                    "Wave 27B: rejected >192 Kpx static pass leaves reserved slot free for 512x256 + mips cloud");

            // Opaque blackout with progressive dynamic band also admits 1 reserved <=192 Kpx static pass.
            PicaScaleForceFrameBudget progBlackout{};
            progBlackout.BeginFrame(/*docked=*/false, /*opaqueBlackout=*/true);
            progBlackout.RecordProgressiveDynamicPixels(1024ULL * 1024ULL);
            Require(progBlackout.TryConsumeStaticWorld(cloud512x256Mips) &&
                        !progBlackout.CanConsumeStaticWorld(1U),
                    "Wave 27B: blackout progressive band also admits 1 reserved <=192 Kpx static pass");

            // Non-progressive RecordPixels (Frame-0 seed / heavy dirty upload) must NOT trigger reserved static pass.
            PicaScaleForceFrameBudget nonProg{};
            nonProg.BeginFrame(/*docked=*/false, /*opaqueBlackout=*/false);
            nonProg.RecordPixels(349525ULL);
            Require(nonProg.UsedProgressiveDynamicPasses() == 0U &&
                        !nonProg.CanConsumeStaticWorld(cloud512x128Mips) &&
                        !nonProg.CanConsumeStaticWorld(1U),
                    "Wave 27B: non-progressive RecordPixels preserves full static-world throttle");

            // RecordStaticWorldPixels tracks static pass & pixel counters cleanly.
            PicaScaleForceFrameBudget staticDirect{};
            staticDirect.BeginFrame(/*docked=*/false, /*opaqueBlackout=*/false);
            staticDirect.RecordStaticWorldPixels(cloud512x128Mips);
            Require(staticDirect.UsedPasses() == 1U && staticDirect.UsedStaticWorldPasses() == 1U &&
                        staticDirect.UsedStaticWorldPixels() == cloud512x128Mips &&
                        staticDirect.UsedPixels() == cloud512x128Mips &&
                        staticDirect.UsedProgressiveDynamicPasses() == 0U,
                    "Wave 27B: RecordStaticWorldPixels tracks static-world counters cleanly");

            // 2) Dynamic-atlas progressive convergence targets & contiguous scale-aligned coverage,
            //    while keeping static ComputePicaScaleForceBandCount untouched.
            static_assert(kProgressiveAtlasBandTargetPixelsHandheld == 131072ULL);
            static_assert(kProgressiveAtlasBandTargetPixelsDocked == 262144ULL);
            static_assert(kProgressiveAtlasBandTargetPixelsBlackoutHandheld == 262144ULL);
            static_assert(kProgressiveAtlasBandTargetPixelsBlackoutDocked == 524288ULL);
            static_assert(ComputeProgressiveAtlasBandCount(1024U, 1024U, 4U, false, false) == 128U);
            static_assert(ComputeProgressiveAtlasBandCount(1024U, 1024U, 4U, true, false) == 64U);
            static_assert(ComputeProgressiveAtlasBandCount(1024U, 1024U, 4U, false, true) == 64U);
            static_assert(ComputeProgressiveAtlasBandCount(1024U, 1024U, 4U, true, true) == 32U);
            static_assert(ComputePicaScaleForceBandCount(4096U, 4096U, 4U, kPicaScaleForceMaxPixelsHandheld) == 64U);

            for (const bool blackout : {false, true}) {
              const uint32_t expected = blackout ? 64U : 128U;
              const uint64_t expectedArea = blackout ? (256ULL * 1024ULL) : (128ULL * 1024ULL);
              ProgressiveAtlasRefreshState st{};
              ProgressiveAtlasBand b = st.Begin(1024U, 1024U, 4U, /*docked=*/false, /*frame=*/10U, blackout);
              Require(b.BandCount == expected && b.DstRect.Y == 0U &&
                          (b.DstRect.H % 4U) == 0U && b.DstRect.Area() == expectedArea,
                      "progressive dynamic band 0 has exact expected area and scale alignment");
              uint32_t y = b.DstRect.H;
              for (uint32_t i = 1U; i < expected; ++i) {
                Require(st.AdvanceBand(10U + i, b) && b.BandIndex == i &&
                            b.DstRect.Y == y && (b.DstRect.Y % 4U) == 0U &&
                            (b.DstRect.H % 4U) == 0U && b.DstRect.Area() == expectedArea,
                        "progressive dynamic bands stay contiguous and scale-aligned");
                y += b.DstRect.H;
              }
              Require(!st.Active() && y == 4096U,
                      "progressive dynamic bands cover exact 4096 height with zero gaps");
            }

            // 3) Provably 0%-weight Tex1 TEV gate (IsPicaTevTextureUnitProvablyZeroWeight).
            constexpr auto makeTevStage = [](uint32_t rgbS0, uint32_t rgbS1, uint32_t rgbS2,
                                             uint32_t alpS0, uint32_t alpS1, uint32_t alpS2,
                                             uint32_t rgbO0, uint32_t rgbO1, uint32_t rgbO2,
                                             uint32_t alpO0, uint32_t alpO1, uint32_t alpO2,
                                             uint32_t rgbOp, uint32_t alpOp) constexpr noexcept {
              const uint32_t w0 = (rgbS0 & 0xFU) | ((rgbS1 & 0xFU) << 4U) | ((rgbS2 & 0xFU) << 8U) |
                                  ((alpS0 & 0xFU) << 16U) | ((alpS1 & 0xFU) << 20U) | ((alpS2 & 0xFU) << 24U);
              const uint32_t w1 = (rgbO0 & 0xFU) | ((rgbO1 & 0xFU) << 4U) | ((rgbO2 & 0xFU) << 8U) |
                                  ((alpO0 & 7U) << 12U) | ((alpO1 & 7U) << 16U) | ((alpO2 & 7U) << 20U);
              const uint32_t w2 = (rgbOp & 0xFU) | ((alpOp & 0xFU) << 16U);
              return std::array<uint32_t, 4>{w0, w1, w2, 0U};
            };
            constexpr std::array<uint32_t, 4> kPassThroughStage =
                makeTevStage(15U, 0U, 0U, 15U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U);
            // Stage 0: Interpolate(Tex0=3, Tex1=4, Const=14) with RGB op2=Alpha(2), Alpha op2=Alpha(0).
            constexpr std::array<std::array<uint32_t, 4>, 6> kStereoStages{{
                makeTevStage(3U, 4U, 14U, 3U, 4U, 14U, 0U, 0U, 2U, 0U, 0U, 0U, 4U, 4U),
                kPassThroughStage,
                kPassThroughStage,
                kPassThroughStage,
                kPassThroughStage,
                kPassThroughStage,
            }};
            constexpr std::array<std::array<float, 4>, 6> kConst255{{
                {0.0F, 0.0F, 0.0F, 1.0F},
                {}, {}, {}, {}, {},
            }};
            constexpr std::array<std::array<float, 4>, 6> kConst254{{
                {0.0F, 0.0F, 0.0F, 254.0F / 255.0F},
                {}, {}, {}, {}, {},
            }};
            static_assert(IsPicaTevTextureUnitProvablyZeroWeight(kStereoStages, kConst255, 1U));
            static_assert(!IsPicaTevTextureUnitProvablyZeroWeight(kStereoStages, kConst255, 0U));
            static_assert(!IsPicaTevTextureUnitProvablyZeroWeight(kStereoStages, kConst255, 2U));
            static_assert(!IsPicaTevTextureUnitProvablyZeroWeight(kStereoStages, kConst254, 1U));

            Fast::Renderer3ds::PicaTevProgram kStereoProg{};
            kStereoProg.Stages = kStereoStages;

            Require(IsPicaTevTextureUnitProvablyZeroWeight(kStereoProg, kConst255, 1U) &&
                        !IsPicaTevTextureUnitProvablyZeroWeight(kStereoProg, kConst255, 0U) &&
                        !IsPicaTevTextureUnitProvablyZeroWeight(kStereoProg, kConst255, 2U) &&
                        !IsPicaTevTextureUnitProvablyZeroWeight(kStereoProg, kConst254, 1U),
                    "Wave 27B: Interpolate(Tex0, Tex1, ConstAlpha) skips Tex1 at ConstA==255 and keeps at ConstA==254");

            // Stage 0 RGB Interpolate + Stage 0 Alpha Replace(Tex0) (no Tex1 in Alpha) -> skipped.
            auto rgbOnlyInterp = kStereoProg;
            rgbOnlyInterp.Stages[0] = makeTevStage(3U, 4U, 14U, 3U, 0U, 0U, 0U, 0U, 2U, 0U, 0U, 0U, 4U, 0U);
            Require(IsPicaTevTextureUnitProvablyZeroWeight(rgbOnlyInterp, kConst255, 1U),
                    "Wave 27B: RGB zero-weight Interpolate with Alpha not referencing Tex1 skips Tex1");

            // Stage 0 RGB Interpolate + Stage 0 Alpha Modulate(Tex0, Tex1) -> NOT skipped.
            auto alphaUsesTex1 = kStereoProg;
            alphaUsesTex1.Stages[0] = makeTevStage(3U, 4U, 14U, 3U, 4U, 0U, 0U, 0U, 2U, 0U, 0U, 0U, 4U, 1U);
            Require(!IsPicaTevTextureUnitProvablyZeroWeight(alphaUsesTex1, kConst255, 1U),
                    "Wave 27B: Alpha referencing Tex1 with non-zero weight must NOT skip Tex1");

            // Symmetric OneMinusAlpha with Tex1 in src0 and ConstA == 255 (factor == 0.0) -> skipped.
            auto symInterp = kStereoProg;
            symInterp.Stages[0] = makeTevStage(4U, 3U, 14U, 4U, 3U, 14U, 0U, 0U, 3U, 0U, 0U, 1U, 4U, 4U);
            Require(IsPicaTevTextureUnitProvablyZeroWeight(symInterp, kConst255, 1U) &&
                        !IsPicaTevTextureUnitProvablyZeroWeight(symInterp, kConst254, 1U),
                    "Wave 27B: symmetric Interpolate(Tex1, Tex0, 1-ConstAlpha) skips Tex1 only at ConstA==255");

            // Stage 1 active RGB or Alpha reference to Tex1 -> NOT skipped; inactive src1 on Replace -> skipped.
            auto stage1RgbTex1 = kStereoProg;
            stage1RgbTex1.Stages[1] = makeTevStage(15U, 4U, 0U, 15U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 1U, 0U);
            auto stage1AlphaTex1 = kStereoProg;
            stage1AlphaTex1.Stages[1] = makeTevStage(15U, 0U, 0U, 15U, 4U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 1U);
            auto stage1InactiveTex1 = kStereoProg;
            stage1InactiveTex1.Stages[1] = makeTevStage(15U, 4U, 4U, 15U, 4U, 4U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U);
            Require(!IsPicaTevTextureUnitProvablyZeroWeight(stage1RgbTex1, kConst255, 1U) &&
                        !IsPicaTevTextureUnitProvablyZeroWeight(stage1AlphaTex1, kConst255, 1U) &&
                        IsPicaTevTextureUnitProvablyZeroWeight(stage1InactiveTex1, kConst255, 1U),
                    "Wave 27B: stage 1..5 active RGB/Alpha Tex1 use blocks skip; inactive Replace operand does not");

            // src2 != ConstantAlpha (either non-Constant source OR RGB op2 == Color(0)) -> NOT skipped.
            auto nonConstSrc2 = kStereoProg;
            nonConstSrc2.Stages[0] = makeTevStage(3U, 4U, 0U, 3U, 4U, 0U, 0U, 0U, 2U, 0U, 0U, 0U, 4U, 4U);
            auto nonAlphaOp2 = kStereoProg;
            nonAlphaOp2.Stages[0] = makeTevStage(3U, 4U, 14U, 3U, 4U, 14U, 0U, 0U, 0U, 0U, 0U, 0U, 4U, 4U);
            constexpr std::array<std::array<float, 4>, 6> kConstAllOnes{{
                {1.0F, 1.0F, 1.0F, 1.0F},
                {}, {}, {}, {}, {},
            }};
            auto bothSrcTex1 = kStereoProg;
            bothSrcTex1.Stages[0] = makeTevStage(4U, 4U, 14U, 4U, 4U, 14U, 0U, 0U, 2U, 0U, 0U, 0U, 4U, 4U);
            Fast::Renderer3ds::PicaTevProgram emptyProg{};
            std::array<std::array<float, 4>, 6> nanConst = kConst255;
            nanConst[0][3] = std::numeric_limits<float>::quiet_NaN();
            Require(!IsPicaTevTextureUnitProvablyZeroWeight(nonConstSrc2, kConstAllOnes, 1U) &&
                        !IsPicaTevTextureUnitProvablyZeroWeight(nonAlphaOp2, kConstAllOnes, 1U) &&
                        !IsPicaTevTextureUnitProvablyZeroWeight(bothSrcTex1, kConst255, 1U) &&
                        !IsPicaTevTextureUnitProvablyZeroWeight(emptyProg, kConst255, 1U) &&
                        !IsPicaTevTextureUnitProvablyZeroWeight(kStereoProg, nanConst, 1U),
                    "Wave 27B: non-ConstantAlpha src2, dual-Tex1, empty TEV, and NaN constants never skip Tex1");

            // PicaDrawView overload: direct TevProgram pointer, legacy embedded fallback, and missing/truncated guards.
            std::array<uint8_t, Fast::Sm3dl::kPicaPackedFragmentCompactUniformSize> compactUbo{};
            std::memcpy(compactUbo.data(), kConst255[0].data(), sizeof(kConst255[0]));
            Fast::Renderer3ds::PicaDrawView view{};
            view.TevProgram = &kStereoProg;
            view.FragmentUniformBytes = compactUbo;
            view.FragmentUniformBytesCompact = true;
            Require(IsPicaTevTextureUnitProvablyZeroWeight(view, 1U) &&
                        !IsPicaTevTextureUnitProvablyZeroWeight(view, 0U),
                    "Wave 27B: PicaDrawView overload skips Tex1 with TevProgram + compact UBO ConstA==255");

            std::memcpy(compactUbo.data(), kConst254[0].data(), sizeof(kConst254[0]));
            Require(!IsPicaTevTextureUnitProvablyZeroWeight(view, 1U),
                    "Wave 27B: PicaDrawView overload does NOT skip Tex1 when ConstA==254");

            view.TevProgram = nullptr;
            std::memcpy(compactUbo.data(), kConst255[0].data(), sizeof(kConst255[0]));
            Require(!IsPicaTevTextureUnitProvablyZeroWeight(view, 1U),
                    "Wave 27B: compact UBO without TevProgram pointer conservatively returns false");

            std::vector<uint8_t> legacyUbo(
                Fast::Sm3dl::kPicaPackedFragmentTevProgramOffset + sizeof(Fast::Renderer3ds::PicaTevProgram), 0U);
            std::memcpy(legacyUbo.data(), kConst255[0].data(), sizeof(kConst255[0]));
            std::memcpy(legacyUbo.data() + Fast::Sm3dl::kPicaPackedFragmentTevProgramOffset,
                        &kStereoProg, sizeof(kStereoProg));
            view.FragmentUniformBytes = legacyUbo;
            view.FragmentUniformBytesCompact = false;
            Require(IsPicaTevTextureUnitProvablyZeroWeight(view, 1U),
                    "Wave 27B: legacy non-compact UBO fallback reads embedded TevProgram cleanly");
            view.FragmentUniformBytes = std::span<const uint8_t>(compactUbo.data(), 8U);
            view.TevProgram = &kStereoProg;
            Require(!IsPicaTevTextureUnitProvablyZeroWeight(view, 1U),
                    "Wave 27B: truncated FragmentUniformBytes conservatively returns false");
          }

          // Wave 28A: Embedded pica_normquat alignment Geometry Shader planner & DKSH verification.
          {
            using Fast::Deko3d::Deko3dNormquatGsModeName;
            using Fast::Deko3d::DkshLayoutValid;
            using Fast::Deko3d::DkshPerWarpScratchBytes;
            using Fast::Deko3d::IsPicaTriangleTopologyForNormquatGs;
            using Fast::Deko3d::kDeko3dNormquatGsModeAllLit;
            using Fast::Deko3d::kDeko3dNormquatGsModeAuto;
            using Fast::Deko3d::kDeko3dNormquatGsModeBumpOnly;
            using Fast::Deko3d::kDeko3dNormquatGsModeOff;
            using Fast::Deko3d::kDkshMagic;
            using Fast::Deko3d::kPicaNormquatAlignGeometryDksh;
            using Fast::Deko3d::ParseDeko3dNormquatGsConfig;
            using Fast::Deko3d::ShouldUsePicaNormquatAlignGeometryShader;
            using Fast::Renderer3ds::PicaTopology;

            // 1) Config parser and mode names.
            static_assert(ParseDeko3dNormquatGsConfig(false, "") == kDeko3dNormquatGsModeAuto);
            static_assert(ParseDeko3dNormquatGsConfig(true, "") == kDeko3dNormquatGsModeAuto);
            static_assert(ParseDeko3dNormquatGsConfig(true, "0") == kDeko3dNormquatGsModeOff);
            static_assert(ParseDeko3dNormquatGsConfig(true, "off") == kDeko3dNormquatGsModeOff);
            static_assert(ParseDeko3dNormquatGsConfig(true, "  OFF \r\n") == kDeko3dNormquatGsModeOff);
            static_assert(ParseDeko3dNormquatGsConfig(true, "1") == kDeko3dNormquatGsModeAuto);
            static_assert(ParseDeko3dNormquatGsConfig(true, "auto") == kDeko3dNormquatGsModeAuto);
            static_assert(ParseDeko3dNormquatGsConfig(true, "2") == kDeko3dNormquatGsModeBumpOnly);
            static_assert(ParseDeko3dNormquatGsConfig(true, "bump") == kDeko3dNormquatGsModeBumpOnly);
            static_assert(ParseDeko3dNormquatGsConfig(true, "BUMP_ONLY") == kDeko3dNormquatGsModeBumpOnly);
            static_assert(ParseDeko3dNormquatGsConfig(true, "3") == kDeko3dNormquatGsModeAllLit);
            static_assert(ParseDeko3dNormquatGsConfig(true, "all") == kDeko3dNormquatGsModeAllLit);
            static_assert(ParseDeko3dNormquatGsConfig(true, "AllLit") == kDeko3dNormquatGsModeAllLit);
            static_assert(ParseDeko3dNormquatGsConfig(true, "garbage") == kDeko3dNormquatGsModeAuto);
            Require(std::string_view(Deko3dNormquatGsModeName(kDeko3dNormquatGsModeOff)) == "off" &&
                        std::string_view(Deko3dNormquatGsModeName(kDeko3dNormquatGsModeAuto)) == "auto" &&
                        std::string_view(Deko3dNormquatGsModeName(kDeko3dNormquatGsModeBumpOnly)) == "bump" &&
                        std::string_view(Deko3dNormquatGsModeName(kDeko3dNormquatGsModeAllLit)) == "all",
                    "Wave 28A: Deko3dNormquatGsModeName labels match modes");

            // 2) Topology eligibility: Triangles(0), TriangleStrip(1), TriangleFan(2) yes; GeometryShader(3) no.
            static_assert(IsPicaTriangleTopologyForNormquatGs(PicaTopology::TriangleList));
            static_assert(IsPicaTriangleTopologyForNormquatGs(PicaTopology::TriangleStrip));
            static_assert(IsPicaTriangleTopologyForNormquatGs(PicaTopology::TriangleFan));
            static_assert(IsPicaTriangleTopologyForNormquatGs(PicaTopology::GeometryShader));
            static_assert(!IsPicaTriangleTopologyForNormquatGs(static_cast<PicaTopology>(99U)));

            // 3) Mode Off: always false.
            for (const PicaTopology topo : {PicaTopology::TriangleList, PicaTopology::TriangleStrip,
                                            PicaTopology::TriangleFan, PicaTopology::GeometryShader}) {
              for (const bool canon : {false, true}) {
                for (const uint8_t bump : {uint8_t{0U}, uint8_t{1U}, uint8_t{2U}, uint8_t{4U}}) {
                  Require(!ShouldUsePicaNormquatAlignGeometryShader(
                              kDeko3dNormquatGsModeOff, false, false, false, true, canon, bump, topo, 0.0F),
                          "Wave 28A: Off mode never enables normquat GS");
                }
              }
            }

            // 4) Mode Auto: uncanonicalized lit draws OR any bump-mapped lit draw on triangle topologies.
            for (const PicaTopology topo : {PicaTopology::TriangleList, PicaTopology::TriangleStrip,
                                            PicaTopology::TriangleFan, PicaTopology::GeometryShader}) {
              Require(ShouldUsePicaNormquatAlignGeometryShader(
                          kDeko3dNormquatGsModeAuto, false, false, false, true, false, 0U, topo, 0.0F) &&
                          ShouldUsePicaNormquatAlignGeometryShader(
                              kDeko3dNormquatGsModeAuto, false, false, false, true, false, 1U, topo, 0.0F) &&
                          ShouldUsePicaNormquatAlignGeometryShader(
                              kDeko3dNormquatGsModeAuto, false, false, false, true, false, 2U, topo, 0.0F) &&
                          !ShouldUsePicaNormquatAlignGeometryShader(
                              kDeko3dNormquatGsModeAuto, false, false, false, true, true, 0U, topo, 0.0F) &&
                          ShouldUsePicaNormquatAlignGeometryShader(
                              kDeko3dNormquatGsModeAuto, false, false, false, true, true, 1U, topo, 0.0F) &&
                          ShouldUsePicaNormquatAlignGeometryShader(
                              kDeko3dNormquatGsModeAuto, false, false, false, true, true, 2U, topo, 0.0F),
                      "Wave 28A: Auto mode enables GS for uncanonicalized lit draws and bump-mapped lit draws");
            }

            // 5) Mode BumpOnly: only lit triangle draws with bumpTextureSlotMask != 0.
            for (const PicaTopology topo : {PicaTopology::TriangleList, PicaTopology::TriangleStrip,
                                            PicaTopology::TriangleFan, PicaTopology::GeometryShader}) {
              Require(!ShouldUsePicaNormquatAlignGeometryShader(
                          kDeko3dNormquatGsModeBumpOnly, false, false, false, true, false, 0U, topo, 0.0F) &&
                          !ShouldUsePicaNormquatAlignGeometryShader(
                              kDeko3dNormquatGsModeBumpOnly, false, false, false, true, true, 0U, topo, 0.0F) &&
                          ShouldUsePicaNormquatAlignGeometryShader(
                              kDeko3dNormquatGsModeBumpOnly, false, false, false, true, false, 1U, topo, 0.0F) &&
                          ShouldUsePicaNormquatAlignGeometryShader(
                              kDeko3dNormquatGsModeBumpOnly, false, false, false, true, true, 2U, topo, 0.0F),
                      "Wave 28A: BumpOnly mode enables GS iff bumpTextureSlotMask != 0");
            }

            // 6) Mode AllLit: all lit triangle draws regardless of canonicalization or bump mask.
            for (const PicaTopology topo : {PicaTopology::TriangleList, PicaTopology::TriangleStrip,
                                            PicaTopology::TriangleFan, PicaTopology::GeometryShader}) {
              Require(ShouldUsePicaNormquatAlignGeometryShader(
                          kDeko3dNormquatGsModeAllLit, false, false, false, true, false, 0U, topo, 0.0F) &&
                          ShouldUsePicaNormquatAlignGeometryShader(
                              kDeko3dNormquatGsModeAllLit, false, false, false, true, true, 0U, topo, 0.0F) &&
                          ShouldUsePicaNormquatAlignGeometryShader(
                              kDeko3dNormquatGsModeAllLit, false, false, false, true, true, 2U, topo, 0.0F),
                      "Wave 28A: AllLit mode enables GS on all lit triangle draws");
            }

            // 7) Disqualifiers across Auto, BumpOnly, AllLit, plus unknown mode.
            for (const uint8_t mode : {kDeko3dNormquatGsModeAuto, kDeko3dNormquatGsModeBumpOnly,
                                       kDeko3dNormquatGsModeAllLit}) {
              Require(!ShouldUsePicaNormquatAlignGeometryShader(
                          mode, true, false, false, true, false, 2U, PicaTopology::TriangleList, 0.0F) &&
                          !ShouldUsePicaNormquatAlignGeometryShader(
                              mode, false, true, false, true, false, 2U, PicaTopology::TriangleList, 0.0F) &&
                          !ShouldUsePicaNormquatAlignGeometryShader(
                              mode, false, false, true, true, false, 2U, PicaTopology::TriangleList, 0.0F) &&
                          !ShouldUsePicaNormquatAlignGeometryShader(
                              mode, false, false, false, false, false, 2U, PicaTopology::TriangleList, 0.0F) &&
                          !ShouldUsePicaNormquatAlignGeometryShader(
                              mode, false, false, false, true, false, 2U, static_cast<PicaTopology>(99U), 0.0F) &&
                          !ShouldUsePicaNormquatAlignGeometryShader(
                              mode, false, false, false, true, false, 2U, PicaTopology::TriangleList, 1.5F) &&
                          !ShouldUsePicaNormquatAlignGeometryShader(
                              mode, false, false, false, true, false, 2U, PicaTopology::TriangleList,
                              std::numeric_limits<float>::quiet_NaN()),
                      "Wave 28A: noColorShader, depthOnly, is2dUi, unlit, invalid topology, and glyph outline always disable normquat GS");
            }
            Require(!ShouldUsePicaNormquatAlignGeometryShader(
                        99U, false, false, false, true, false, 2U, PicaTopology::TriangleList, 0.0F),
                    "Wave 28A: unknown mode safely disables normquat GS");

            // 7b) Track 1 Wave B1: reason-split classification and census of the normquat GS decision.
            {
              using Fast::Deko3d::ClassifyPicaNormquatAlignGeometryShader;
              using Fast::Deko3d::PicaNormquatGsCensus;
              using Fast::Deko3d::PicaNormquatGsReason;
              using Fast::Deko3d::PicaNormquatGsReasonBindsShader;
              using R = PicaNormquatGsReason;
              constexpr PicaTopology kBadTopology = static_cast<PicaTopology>(99U);
              // A lit, color-shaded, non-UI, non-outline draw: only mode, canonicalization, bump and topology vary.
              const auto lit = [](uint8_t mode, bool canon, uint8_t bump,
                                  PicaTopology topo = PicaTopology::TriangleList) noexcept {
                  return ClassifyPicaNormquatAlignGeometryShader(mode, false, false, false, true, canon, bump, topo,
                                                                 0.0F);
              };
              static_assert(ClassifyPicaNormquatAlignGeometryShader(
                                kDeko3dNormquatGsModeAuto, false, false, false, true, false, 0U,
                                PicaTopology::TriangleList) == R::Uncanon);
              static_assert(ClassifyPicaNormquatAlignGeometryShader(
                                kDeko3dNormquatGsModeAuto, false, false, false, true, true, 0U,
                                PicaTopology::TriangleList) == R::SkippedCanon);

              // Which reasons bind the shader.
              static_assert(PicaNormquatGsReasonBindsShader(R::Forced) && PicaNormquatGsReasonBindsShader(R::Bump) &&
                            PicaNormquatGsReasonBindsShader(R::Uncanon));
              static_assert(!PicaNormquatGsReasonBindsShader(R::None) &&
                            !PicaNormquatGsReasonBindsShader(R::SkippedCanon) &&
                            !PicaNormquatGsReasonBindsShader(R::SkippedOff) &&
                            !PicaNormquatGsReasonBindsShader(R::SkippedNonTriangle));

              // Bump: every enabled mode keeps the alignment, canonicalized or not, on each bump slot.
              for (const uint8_t mode : {kDeko3dNormquatGsModeAuto, kDeko3dNormquatGsModeBumpOnly,
                                         kDeko3dNormquatGsModeAllLit}) {
                for (const uint8_t bump : {uint8_t{1U}, uint8_t{2U}, uint8_t{4U}, uint8_t{7U}}) {
                  Require(lit(mode, false, bump) == R::Bump && lit(mode, true, bump) == R::Bump,
                          "Wave B1: bump-mapped lit draws classify as Bump in Auto, BumpOnly and AllLit");
                }
              }
              // Uncanon: non-bump lit draw without vertex canonicalization (Auto and AllLit bind it).
              Require(lit(kDeko3dNormquatGsModeAuto, false, 0U) == R::Uncanon &&
                          lit(kDeko3dNormquatGsModeAllLit, false, 0U) == R::Uncanon &&
                          lit(kDeko3dNormquatGsModeAuto, false, 0xF8U) == R::Uncanon,
                      "Wave B1: uncanonicalized non-bump lit draws classify as Uncanon (mask bits 3..7 ignored)");
              // SkippedCanon: the vertex shader canonicalized, so Auto and BumpOnly go without the GS.
              Require(lit(kDeko3dNormquatGsModeAuto, true, 0U) == R::SkippedCanon &&
                          lit(kDeko3dNormquatGsModeBumpOnly, true, 0U) == R::SkippedCanon &&
                          lit(kDeko3dNormquatGsModeAuto, true, 0xF8U) == R::SkippedCanon,
                      "Wave B1: canonicalized non-bump lit draws classify as SkippedCanon");
              // Forced: AllLit binds the GS where Auto would have skipped.
              Require(lit(kDeko3dNormquatGsModeAllLit, true, 0U) == R::Forced,
                      "Wave B1: AllLit on a canonicalized non-bump lit draw classifies as Forced");
              // SkippedOff: Off, an unknown mode, or BumpOnly dropping what Auto would have bound.
              for (const bool canon : {false, true}) {
                for (const uint8_t bump : {uint8_t{0U}, uint8_t{1U}}) {
                  Require(lit(kDeko3dNormquatGsModeOff, canon, bump) == R::SkippedOff &&
                              lit(kDeko3dNormquatGsModeOff, canon, bump, kBadTopology) == R::SkippedOff &&
                              lit(uint8_t{99U}, canon, bump) == R::SkippedOff,
                          "Wave B1: Off and unknown modes classify every lit draw as SkippedOff");
                }
              }
              Require(lit(kDeko3dNormquatGsModeBumpOnly, false, 0U) == R::SkippedOff,
                      "Wave B1: BumpOnly on an uncanonicalized non-bump lit draw classifies as SkippedOff");
              // SkippedNonTriangle: enabled mode, topology the GS cannot consume.
              for (const uint8_t mode : {kDeko3dNormquatGsModeAuto, kDeko3dNormquatGsModeBumpOnly,
                                         kDeko3dNormquatGsModeAllLit, uint8_t{99U}}) {
                Require(lit(mode, false, 0U, kBadTopology) == R::SkippedNonTriangle &&
                            lit(mode, true, 2U, kBadTopology) == R::SkippedNonTriangle,
                        "Wave B1: an invalid topology classifies as SkippedNonTriangle");
              }
              // None: not a lit color draw at all, whatever the mode.
              for (const uint8_t mode : {kDeko3dNormquatGsModeOff, kDeko3dNormquatGsModeAuto,
                                         kDeko3dNormquatGsModeBumpOnly, kDeko3dNormquatGsModeAllLit, uint8_t{99U}}) {
                Require(ClassifyPicaNormquatAlignGeometryShader(
                            mode, true, false, false, true, false, 2U, PicaTopology::TriangleList, 0.0F) == R::None &&
                            ClassifyPicaNormquatAlignGeometryShader(
                                mode, false, true, false, true, false, 2U, PicaTopology::TriangleList, 0.0F) ==
                                R::None &&
                            ClassifyPicaNormquatAlignGeometryShader(
                                mode, false, false, true, true, false, 2U, PicaTopology::TriangleList, 0.0F) ==
                                R::None &&
                            ClassifyPicaNormquatAlignGeometryShader(
                                mode, false, false, false, false, false, 2U, PicaTopology::TriangleList, 0.0F) ==
                                R::None &&
                            ClassifyPicaNormquatAlignGeometryShader(
                                mode, false, false, false, true, false, 2U, PicaTopology::TriangleList, 1.5F) ==
                                R::None &&
                            ClassifyPicaNormquatAlignGeometryShader(
                                mode, false, false, false, true, false, 2U, kBadTopology,
                                std::numeric_limits<float>::quiet_NaN()) == R::None,
                        "Wave B1: no color shader, depth-only, 2D UI, unlit and glyph-outline draws classify as None");
              }

              // Exhaustive: the classifier binds exactly where the pre-split boolean planner did, the public
              // predicate agrees, bump alignment is never weakened, and the census adds up.
              const auto refBind = [](uint8_t mode, bool noColor, bool depthOnly, bool ui, bool lighting, bool canon,
                                      uint8_t bump, PicaTopology topo, float outline) noexcept {
                  if (mode == kDeko3dNormquatGsModeOff || noColor || depthOnly || ui || !lighting ||
                      !IsPicaTriangleTopologyForNormquatGs(topo) || !(outline == 0.0F)) {
                      return false;
                  }
                  const bool hasBump = (bump & 0x07U) != 0U;
                  if (mode == kDeko3dNormquatGsModeAuto) {
                      return !canon || hasBump;
                  }
                  if (mode == kDeko3dNormquatGsModeBumpOnly) {
                      return hasBump;
                  }
                  return mode == kDeko3dNormquatGsModeAllLit;
              };
              PicaNormquatGsCensus walk;
              uint64_t refBound = 0U;
              uint64_t refLit = 0U;
              uint64_t cases = 0U;
              bool sameAsRef = true;
              bool noneIffNotLit = true;
              bool bumpNeverWeakened = true;
              for (const uint8_t mode : {kDeko3dNormquatGsModeOff, kDeko3dNormquatGsModeAuto,
                                         kDeko3dNormquatGsModeBumpOnly, kDeko3dNormquatGsModeAllLit, uint8_t{99U}}) {
                for (uint32_t bits = 0U; bits < 32U; ++bits) {
                  const bool noColor = (bits & 1U) != 0U;
                  const bool depthOnly = (bits & 2U) != 0U;
                  const bool ui = (bits & 4U) != 0U;
                  const bool lighting = (bits & 8U) != 0U;
                  const bool canon = (bits & 16U) != 0U;
                  for (const uint8_t bump : {uint8_t{0U}, uint8_t{1U}, uint8_t{2U}, uint8_t{4U}, uint8_t{7U},
                                             uint8_t{8U}}) {
                    for (const PicaTopology topo : {PicaTopology::TriangleList, PicaTopology::TriangleStrip,
                                                    PicaTopology::TriangleFan, PicaTopology::GeometryShader,
                                                    kBadTopology}) {
                      for (const float outline : {0.0F, 1.5F, std::numeric_limits<float>::quiet_NaN()}) {
                        const R reason = ClassifyPicaNormquatAlignGeometryShader(
                            mode, noColor, depthOnly, ui, lighting, canon, bump, topo, outline);
                        const bool ref = refBind(mode, noColor, depthOnly, ui, lighting, canon, bump, topo, outline);
                        const bool isLit = !noColor && !depthOnly && !ui && lighting && outline == 0.0F;
                        sameAsRef = sameAsRef && PicaNormquatGsReasonBindsShader(reason) == ref &&
                                    ShouldUsePicaNormquatAlignGeometryShader(
                                        mode, noColor, depthOnly, ui, lighting, canon, bump, topo, outline) == ref;
                        noneIffNotLit = noneIffNotLit && (reason == R::None) == !isLit;
                        const bool enabledMode = mode == kDeko3dNormquatGsModeAuto ||
                                                 mode == kDeko3dNormquatGsModeBumpOnly ||
                                                 mode == kDeko3dNormquatGsModeAllLit;
                        if (isLit && enabledMode && (bump & 0x07U) != 0U &&
                            IsPicaTriangleTopologyForNormquatGs(topo)) {
                          bumpNeverWeakened = bumpNeverWeakened && reason == R::Bump;
                        }
                        walk.NoteDraw(reason);
                        refBound += ref ? 1U : 0U;
                        refLit += isLit ? 1U : 0U;
                        ++cases;
                      }
                    }
                  }
                }
              }
              Require(cases == 5U * 32U * 6U * 5U * 3U && sameAsRef,
                      "Wave B1: classifier and ShouldUsePicaNormquatAlignGeometryShader match the pre-split planner");
              Require(noneIffNotLit, "Wave B1: reason is None exactly when the draw is not a lit color draw");
              Require(bumpNeverWeakened,
                      "Wave B1: every lit bump-mapped triangle draw keeps the GS in Auto, BumpOnly and AllLit");
              Require(walk.Bound() == refBound && walk.Bound() + walk.Skipped() == refLit && walk.Bound() != 0U &&
                          walk.Forced != 0U && walk.Bump != 0U && walk.Uncanon != 0U && walk.SkippedCanon != 0U &&
                          walk.SkippedOff != 0U && walk.SkippedNonTriangle != 0U,
                      "Wave B1: census Bound()/Skipped() add up over the exhaustive walk and reach every reason");

              // Census reasons, one by one.
              PicaNormquatGsCensus census;
              Require(census.Bound() == 0U && census.Skipped() == 0U, "Wave B1: a fresh census is empty");
              census.NoteDraw(R::None);
              Require(census.Bound() == 0U && census.Skipped() == 0U, "Wave B1: None is not counted");
              census.NoteDraw(R::Forced);
              census.NoteDraw(R::Bump);
              census.NoteDraw(R::Bump);
              census.NoteDraw(R::Uncanon);
              census.NoteDraw(R::Uncanon);
              census.NoteDraw(R::Uncanon);
              census.NoteDraw(R::SkippedCanon);
              census.NoteDraw(R::SkippedCanon);
              census.NoteDraw(R::SkippedCanon);
              census.NoteDraw(R::SkippedCanon);
              census.NoteDraw(R::SkippedOff);
              census.NoteDraw(R::SkippedOff);
              census.NoteDraw(R::SkippedOff);
              census.NoteDraw(R::SkippedOff);
              census.NoteDraw(R::SkippedOff);
              census.NoteDraw(R::SkippedNonTriangle);
              census.NoteDraw({});
              Require(census.Forced == 1U && census.Bump == 2U && census.Uncanon == 3U &&
                          census.SkippedCanon == 4U && census.SkippedOff == 5U && census.SkippedNonTriangle == 1U &&
                          census.Bound() == 6U && census.Skipped() == 10U,
                      "Wave B1: census counts each lit draw under exactly its reason");
              constexpr PicaNormquatGsCensus kConstexprCensus = [] {
                  PicaNormquatGsCensus c;
                  c.NoteDraw(R::Bump);
                  c.NoteDraw(R::SkippedCanon);
                  return c;
              }();
              static_assert(kConstexprCensus.Bound() == 1U && kConstexprCensus.Skipped() == 1U);
            }

            // 7c) Track 1 Wave B3: pre-canonicalization vertex fallback propagation for older shader packs.
            {
              using Fast::Deko3d::ClassifyPicaNormquatAlignGeometryShader;
              using Fast::Deko3d::DrainPendingPicaStages;
              using Fast::Deko3d::IsPreCanonVertexFallback;
              using Fast::Deko3d::PicaNormquatGsReason;
              using Fast::Deko3d::PicaPendingStage;
              using Fast::Deko3d::PicaShaderIdentityHash;
              using Fast::Deko3d::PicaStageCache;
              using Fast::Deko3d::PicaStageEntry;
              using Fast::Deko3d::ResolvePicaStageWithFallback;
              using Fast::Deko3d::ShouldUsePicaNormquatAlignGeometryShader;
              using Fast::Renderer3ds::PicaShaderSourceIdentity;
              using R = PicaNormquatGsReason;

              constexpr std::string_view kCanonVs =
                  "uniform vs_data { uint b; int flip_viewport; int canonicalize_normquat; };\n"
                  "void main() { if (uniforms.canonicalize_normquat != 0) {} }\n";
              constexpr std::string_view kPreCanonVs =
                  "uniform vs_data { uint b; int flip_viewport; };\n"
                  "void main() {}\n";
              constexpr std::string_view kNoNormquatVs =
                  "uniform vs_data { uint b; int flip_viewport; };\n"
                  "void main() { gl_Position = vec4(0.0); }\n";

              // Detector: only flags a fallback vertex stage lacking canonicalize_normquat
              // when the primary vertex stage requested and emitted canonicalization.
              static_assert(IsPreCanonVertexFallback(
                  ShaderStage::Vertex, kShaderDialectCanonicalizeNormquat, kCanonVs, kPreCanonVs));
              static_assert(!IsPreCanonVertexFallback(
                  ShaderStage::Vertex, kShaderDialectCanonicalizeNormquat, kCanonVs, kCanonVs));
              static_assert(!IsPreCanonVertexFallback(
                  ShaderStage::Vertex, kShaderDialectCanonicalizeNormquat, kCanonVs, ""));
              static_assert(!IsPreCanonVertexFallback(
                  ShaderStage::Vertex, kShaderDialectCanonicalizeNormquat, kNoNormquatVs, kPreCanonVs));
              static_assert(!IsPreCanonVertexFallback(
                  ShaderStage::Vertex, 0U, kCanonVs, kPreCanonVs));
              static_assert(!IsPreCanonVertexFallback(
                  ShaderStage::Fragment, kShaderDialectCanonicalizeNormquat, kCanonVs, kPreCanonVs));
              static_assert(IsPreCanonVertexFallback(
                  ShaderStage::Vertex,
                  static_cast<uint16_t>(kShaderDialectCanonicalizeNormquat | kShaderDialectParametric),
                  kCanonVs, kPreCanonVs));
              static_assert(!IsPreCanonVertexFallback(
                  ShaderStage::Vertex,
                  static_cast<uint16_t>(kShaderDialectCanonicalizeNormquat | kShaderDialectBoolSpecialized),
                  kCanonVs, kCanonVs));

              // Classifier: vertexStageUsedPreCanonFallback=true treats normquatCanonicalized as false
              // across every mode, bump mask, topology, and draw class.
              static_assert(ClassifyPicaNormquatAlignGeometryShader(
                                kDeko3dNormquatGsModeAuto, false, false, false, true, true, 0U,
                                PicaTopology::TriangleList, 0.0F, /*vertexStageUsedPreCanonFallback=*/false) ==
                            R::SkippedCanon);
              static_assert(ClassifyPicaNormquatAlignGeometryShader(
                                kDeko3dNormquatGsModeAuto, false, false, false, true, true, 0U,
                                PicaTopology::TriangleList, 0.0F, /*vertexStageUsedPreCanonFallback=*/true) ==
                            R::Uncanon);
              static_assert(ShouldUsePicaNormquatAlignGeometryShader(
                  kDeko3dNormquatGsModeAuto, false, false, false, true, true, 0U,
                  PicaTopology::TriangleList, 0.0F, /*vertexStageUsedPreCanonFallback=*/true));
              static_assert(ClassifyPicaNormquatAlignGeometryShader(
                                kDeko3dNormquatGsModeAllLit, false, false, false, true, true, 0U,
                                PicaTopology::TriangleList, 0.0F, /*vertexStageUsedPreCanonFallback=*/true) ==
                            R::Uncanon);
              static_assert(ClassifyPicaNormquatAlignGeometryShader(
                                kDeko3dNormquatGsModeBumpOnly, false, false, false, true, true, 0U,
                                PicaTopology::TriangleList, 0.0F, /*vertexStageUsedPreCanonFallback=*/true) ==
                            R::SkippedOff);

              bool fallbackMatchesUncanon = true;
              constexpr PicaTopology kBadTopo = static_cast<PicaTopology>(99U);
              for (const uint8_t mode : {kDeko3dNormquatGsModeOff, kDeko3dNormquatGsModeAuto,
                                         kDeko3dNormquatGsModeBumpOnly, kDeko3dNormquatGsModeAllLit, uint8_t{99U}}) {
                for (uint32_t bits = 0U; bits < 32U; ++bits) {
                  const bool noColor = (bits & 1U) != 0U;
                  const bool depthOnly = (bits & 2U) != 0U;
                  const bool ui = (bits & 4U) != 0U;
                  const bool lighting = (bits & 8U) != 0U;
                  const bool canon = (bits & 16U) != 0U;
                  for (const uint8_t bump : {uint8_t{0U}, uint8_t{1U}, uint8_t{4U}}) {
                    for (const PicaTopology topo : {PicaTopology::TriangleList, PicaTopology::TriangleStrip,
                                                    PicaTopology::TriangleFan, kBadTopo}) {
                      const R withFallback = ClassifyPicaNormquatAlignGeometryShader(
                          mode, noColor, depthOnly, ui, lighting, canon, bump, topo, 0.0F, true);
                      const R uncanonRef = ClassifyPicaNormquatAlignGeometryShader(
                          mode, noColor, depthOnly, ui, lighting, false, bump, topo, 0.0F, false);
                      const bool bindWithFallback = ShouldUsePicaNormquatAlignGeometryShader(
                          mode, noColor, depthOnly, ui, lighting, canon, bump, topo, 0.0F, true);
                      const bool bindUncanonRef = ShouldUsePicaNormquatAlignGeometryShader(
                          mode, noColor, depthOnly, ui, lighting, false, bump, topo, 0.0F, false);
                      fallbackMatchesUncanon = fallbackMatchesUncanon &&
                                               withFallback == uncanonRef &&
                                               bindWithFallback == bindUncanonRef;
                    }
                  }
                }
              }
              Require(fallbackMatchesUncanon,
                      "Wave B3: vertexStageUsedPreCanonFallback=true must match normquatCanonicalized=false across all draw combinations");

              // End-to-end stage cache + pending fallback propagation:
              //   1) Pending pre-canon fallback binds GS (Uncanon) while canonicalizing VS compiles.
              //   2) Completing primary hot-swaps to UsedPreCanonFallback=false (SkippedCanon).
              //   3) Failed primary (via poll or DrainPendingPicaStages) permanently pins
              //      UsedPreCanonFallback=true (Uncanon) so upgraders never see seams.
              //   4) Canonicalizing generic fallback (e.g. bool-spec) keeps UsedPreCanonFallback=false.
              int preCanonVs = 11;
              int canonVs = 22;
              int genericCanonVs = 33;
              PicaStageCache<int> stageCache;
              std::unordered_map<PicaShaderSourceIdentity, PicaPendingStage<int>, PicaShaderIdentityHash> pendingMap;

              const PicaShaderSourceIdentity upgradeId{0xB301ULL, 0x1111ULL, 512U};
              bool compileReady = false;
              bool compileFailed = false;
              auto pollFn = [&](uint64_t, bool, uint64_t, bool* failed) -> const int* {
                if (failed != nullptr) *failed = compileFailed;
                return compileReady ? &canonVs : nullptr;
              };
              const bool preCanonFlag = IsPreCanonVertexFallback(
                  ShaderStage::Vertex, kShaderDialectCanonicalizeNormquat, kCanonVs, kPreCanonVs);
              auto resolveUpgradeFresh = [&](PicaPendingStage<int>& pendingInfo) -> PicaStageEntry<int> {
                pendingInfo = {0xB3010001ULL, 336U, &preCanonVs, 320U, 0U, 0U, preCanonFlag};
                return {&preCanonVs, 320U, true, 0U, preCanonFlag};
              };

              const auto e1 = ResolvePicaStageWithFallback(
                  stageCache, pendingMap, upgradeId, true, kUnlimitedWaitNs, pollFn, resolveUpgradeFresh);
              Require(e1.Shader == &preCanonVs && e1.Pending && e1.UsedPreCanonFallback &&
                          ClassifyPicaNormquatAlignGeometryShader(
                              kDeko3dNormquatGsModeAuto, false, false, false, true, true, 0U,
                              PicaTopology::TriangleList, 0.0F, e1.UsedPreCanonFallback) == R::Uncanon,
                      "Wave B3: initial pre-canon fallback bind must classify as Uncanon and bind GS");

              const auto e2 = ResolvePicaStageWithFallback(
                  stageCache, pendingMap, upgradeId, true, kUnlimitedWaitNs, pollFn, resolveUpgradeFresh);
              Require(e2.Shader == &preCanonVs && e2.Pending && e2.UsedPreCanonFallback &&
                          ClassifyPicaNormquatAlignGeometryShader(
                              kDeko3dNormquatGsModeAuto, false, false, false, true, true, 0U,
                              PicaTopology::TriangleList, 0.0F, e2.UsedPreCanonFallback) == R::Uncanon,
                      "Wave B3: subsequent pending polls must preserve UsedPreCanonFallback=true");

              compileReady = true;
              const auto e3 = ResolvePicaStageWithFallback(
                  stageCache, pendingMap, upgradeId, true, kUnlimitedWaitNs, pollFn, resolveUpgradeFresh);
              Require(e3.Shader == &canonVs && !e3.Pending && !e3.UsedPreCanonFallback &&
                          ClassifyPicaNormquatAlignGeometryShader(
                              kDeko3dNormquatGsModeAuto, false, false, false, true, true, 0U,
                              PicaTopology::TriangleList, 0.0F, e3.UsedPreCanonFallback) == R::SkippedCanon,
                      "Wave B3: primary completion must clear UsedPreCanonFallback and drop GS to SkippedCanon");

              const auto e4 = ResolvePicaStageWithFallback(
                  stageCache, pendingMap, upgradeId, true, kUnlimitedWaitNs, pollFn, resolveUpgradeFresh);
              Require(e4.Shader == &canonVs && !e4.Pending && !e4.UsedPreCanonFallback,
                      "Wave B3: cached primary stage retains UsedPreCanonFallback=false");

              // Failed compile via ResolvePicaStageWithFallback poll permanently pins UsedPreCanonFallback=true.
              const PicaShaderSourceIdentity pollFailId{0xB302ULL, 0x2222ULL, 512U};
              compileReady = false;
              compileFailed = false;
              (void)ResolvePicaStageWithFallback(
                  stageCache, pendingMap, pollFailId, true, kUnlimitedWaitNs, pollFn, resolveUpgradeFresh);
              compileFailed = true;
              const auto failPoll = ResolvePicaStageWithFallback(
                  stageCache, pendingMap, pollFailId, true, kUnlimitedWaitNs, pollFn, resolveUpgradeFresh);
              const auto failCached = stageCache.GetEntry(pollFailId, []() -> PicaStageEntry<int> { return {}; });
              Require(failPoll.Shader == &preCanonVs && !failPoll.Pending && failPoll.UsedPreCanonFallback &&
                          failCached.Shader == &preCanonVs && failCached.UsedPreCanonFallback &&
                          ClassifyPicaNormquatAlignGeometryShader(
                              kDeko3dNormquatGsModeAuto, false, false, false, true, true, 0U,
                              PicaTopology::TriangleList, 0.0F, failCached.UsedPreCanonFallback) == R::Uncanon,
                      "Wave B3: poll failure must permanently pin UsedPreCanonFallback=true in stage cache");

              // Failed compile via DrainPendingPicaStages also permanently pins UsedPreCanonFallback=true.
              const PicaShaderSourceIdentity drainFailId{0xB303ULL, 0x3333ULL, 512U};
              pendingMap.emplace(
                  drainFailId, PicaPendingStage<int>{0xB3030001ULL, 336U, &preCanonVs, 320U, 0U, 0U, true});
              DrainPendingPicaStages(stageCache, pendingMap, [](uint64_t, bool* failed) -> const int* {
                if (failed != nullptr) *failed = true;
                return nullptr;
              });
              const auto drainPinned = stageCache.GetEntry(drainFailId, []() -> PicaStageEntry<int> { return {}; });
              Require(drainPinned.Shader == &preCanonVs && !drainPinned.Pending && drainPinned.UsedPreCanonFallback &&
                          ClassifyPicaNormquatAlignGeometryShader(
                              kDeko3dNormquatGsModeAuto, false, false, false, true, true, 0U,
                              PicaTopology::TriangleList, 0.0F, drainPinned.UsedPreCanonFallback) == R::Uncanon,
                      "Wave B3: DrainPendingPicaStages compile failure must preserve UsedPreCanonFallback=true");

              // Canonicalizing fallback (bool-spec falling back to generic canonicalizing VS) keeps SkippedCanon.
              const PicaShaderSourceIdentity boolSpecId{0xB304ULL, 0x4444ULL, 512U};
              const bool boolSpecFallbackPreCanon = IsPreCanonVertexFallback(
                  ShaderStage::Vertex,
                  static_cast<uint16_t>(kShaderDialectCanonicalizeNormquat | kShaderDialectBoolSpecialized),
                  kCanonVs, kCanonVs);
              compileReady = false;
              compileFailed = false;
              const auto bsEntry = ResolvePicaStageWithFallback(
                  stageCache, pendingMap, boolSpecId, true, kUnlimitedWaitNs, pollFn,
                  [&](PicaPendingStage<int>& pendingInfo) -> PicaStageEntry<int> {
                    pendingInfo = {0xB3040001ULL, 336U, &genericCanonVs, 336U, 0U, 0U, boolSpecFallbackPreCanon};
                    return {&genericCanonVs, 336U, true, 0U, boolSpecFallbackPreCanon};
                  });
              Require(bsEntry.Shader == &genericCanonVs && bsEntry.Pending && !bsEntry.UsedPreCanonFallback &&
                          ClassifyPicaNormquatAlignGeometryShader(
                              kDeko3dNormquatGsModeAuto, false, false, false, true, true, 0U,
                              PicaTopology::TriangleList, 0.0F, bsEntry.UsedPreCanonFallback) == R::SkippedCanon,
                      "Wave B3: canonicalizing generic fallback must keep UsedPreCanonFallback=false (SkippedCanon)");
            }

            // 8) Embedded kPicaNormquatAlignGeometryDksh binary verification:
            //    valid DKSH layout, geometry stage (type == 2), 0 per-warp scratch, compact GPRs (<= 32).
            const std::span<const uint8_t> gsDksh(kPicaNormquatAlignGeometryDksh);
            Require(DkshLayoutValid(gsDksh) && gsDksh.size() <= 4096U,
                    "Wave 28A: kPicaNormquatAlignGeometryDksh must have valid DKSH layout within 4 KiB");
            const auto gsScratch = DkshPerWarpScratchBytes(gsDksh);
            Require(gsScratch.has_value() && *gsScratch == 0U,
                    "Wave 28A: kPicaNormquatAlignGeometryDksh must use 0 per-warp scratch bytes");
            uint32_t dkshHdr[6]{};
            std::memcpy(dkshHdr, gsDksh.data(), sizeof(dkshHdr));
            Require(dkshHdr[0] == kDkshMagic && dkshHdr[1] >= 24U && dkshHdr[2] >= dkshHdr[1] + 24U &&
                        dkshHdr[3] > 0U && dkshHdr[2] + dkshHdr[3] <= gsDksh.size() &&
                        dkshHdr[4] >= dkshHdr[1] && dkshHdr[5] == 1U,
                    "Wave 28A: kPicaNormquatAlignGeometryDksh header geometry valid");
            uint32_t progHdr[6]{};
            std::memcpy(progHdr, gsDksh.data() + dkshHdr[4], sizeof(progHdr));
            const uint32_t progType = progHdr[0];
            const uint32_t numGprs = progHdr[2];
            const uint32_t scratchBytes = progHdr[5];
            Require(progType == 2U && numGprs > 0U && numGprs <= 32U && scratchBytes == 0U,
                    "Wave 28A: kPicaNormquatAlignGeometryDksh must be Geometry stage (type=2), <=32 GPRs, 0 scratch");
          }

          // Zero-pack-rebuild GPU optimizations (Ranks #1, #2, #4):
          //   Rank #1: CanonicalizeVertexNormalQuaternion defaults true while keeping bump/tangent GS guarded.
          //   Rank #2: Exact conservative alpha-test AlwaysPass/AlwaysFail prover + texture opacity + ROP bypass.
          //   Rank #4: Fullscreen DepthCompare=Always clear-quad promotion to HW fast-clear + ZCULL reset.
          {
            // ---- Rank #1: Global CanonicalizeVertexNormalQuaternion = true ----
            const StarboardCtr::TitleIdentity defaultIdentity{};
            Require(defaultIdentity.CanonicalizeVertexNormalQuaternion,
                    "Rank #1: TitleIdentity::CanonicalizeVertexNormalQuaternion defaults to true");
            Require(!Fast::Deko3d::ShouldUsePicaNormquatAlignGeometryShader(
                        Fast::Deko3d::kDeko3dNormquatGsModeAuto, false, false, false, true,
                        defaultIdentity.CanonicalizeVertexNormalQuaternion, 0U,
                        Fast::Renderer3ds::PicaTopology::TriangleList, 0.0F),
                    "Rank #1: canonicalized non-bump lit draws drop Maxwell normquat GS in Auto mode");
            Require(Fast::Deko3d::ShouldUsePicaNormquatAlignGeometryShader(
                        Fast::Deko3d::kDeko3dNormquatGsModeAuto, false, false, false, true,
                        defaultIdentity.CanonicalizeVertexNormalQuaternion, 1U,
                        Fast::Renderer3ds::PicaTopology::TriangleList, 0.0F) &&
                        Fast::Deko3d::ShouldUsePicaNormquatAlignGeometryShader(
                            Fast::Deko3d::kDeko3dNormquatGsModeAuto, false, false, false, true,
                            false, 0U, Fast::Renderer3ds::PicaTopology::TriangleList, 0.0F),
                    "Rank #1: bump-mapped and uncanonicalized tangent-lit draws retain normquat GS");

            // ---- Rank #2: Opaque / Always-Pass Alpha-Test Early-Z Folding ----
            using C = Fast::Renderer3ds::PicaCompareFunction;
            using TevProg = Fast::Renderer3ds::PicaTevProgram;
            using Fast::Deko3d::CanPicaAlphaTestUsePrecompiledRopVariant;
            using Fast::Deko3d::EvaluatePicaAlphaTestOutcome;
            using Fast::Deko3d::IsPicaSampledTextureAlphaOpaque;
            using Fast::Deko3d::PicaAlphaTestOutcome;
            using Fast::Deko3d::PicaAlphaTestProofKind;
            using Fast::Deko3d::PlanPicaRopAlphaTest;

            // (a) Precompiled ROP alpha-test variant parity (Less/LEqual/Greater/GEqual only).
            static_assert(!CanPicaAlphaTestUsePrecompiledRopVariant(true, C::Never, 0U, 0.0F));
            static_assert(!CanPicaAlphaTestUsePrecompiledRopVariant(true, C::Always, 0U, 0.0F));
            static_assert(!CanPicaAlphaTestUsePrecompiledRopVariant(true, C::Equal, 0U, 0.0F));
            static_assert(!CanPicaAlphaTestUsePrecompiledRopVariant(true, C::NotEqual, 0U, 0.0F));
            static_assert(CanPicaAlphaTestUsePrecompiledRopVariant(true, C::Less, 0U, 0.0F));
            static_assert(CanPicaAlphaTestUsePrecompiledRopVariant(true, C::LessOrEqual, 0U, 0.0F));
            static_assert(CanPicaAlphaTestUsePrecompiledRopVariant(true, C::Greater, 0U, 0.0F));
            static_assert(CanPicaAlphaTestUsePrecompiledRopVariant(true, C::GreaterOrEqual, 0U, 0.0F));
            static_assert(!CanPicaAlphaTestUsePrecompiledRopVariant(false, C::GreaterOrEqual, 0U, 0.0F));
            static_assert(!CanPicaAlphaTestUsePrecompiledRopVariant(true, C::GreaterOrEqual, 3U, 0.0F));
            static_assert(!CanPicaAlphaTestUsePrecompiledRopVariant(true, C::GreaterOrEqual, 0U, 1.0F));

            // (b) Sampled texture opacity vs wrap mode & border color alpha.
            static_assert(!IsPicaSampledTextureAlphaOpaque(false, 2U, 2U, 0xFFFFFFFFU));
            static_assert(IsPicaSampledTextureAlphaOpaque(true, 0U, 2U, 0x00000000U));
            static_assert(IsPicaSampledTextureAlphaOpaque(true, 3U, 6U, 0x00000000U));
            static_assert(!IsPicaSampledTextureAlphaOpaque(true, 1U, 2U, 0x00FFFFFFU));
            static_assert(!IsPicaSampledTextureAlphaOpaque(true, 2U, 5U, 0xFEFFFFFFU));
            static_assert(IsPicaSampledTextureAlphaOpaque(true, 1U, 5U, 0xFF000000U));
            static_assert(!IsPicaSampledTextureAlphaOpaque(true, 4U, 2U, 0xFFFFFFFFU));

            // (c) Trivial compare/ref AlwaysPass and AlwaysFail without needing TEV.
            const std::array<bool, 3> noOpaque{false, false, false};
            const std::array<bool, 3> tex0Opaque{true, false, false};
            const std::array<bool, 3> tex01Opaque{true, true, false};
            {
              const auto rOff = EvaluatePicaAlphaTestOutcome(false, C::Never, 0U, nullptr, nullptr, nullptr, noOpaque);
              Require(rOff.Outcome == PicaAlphaTestOutcome::AlwaysPass &&
                          rOff.Proof == PicaAlphaTestProofKind::Trivial,
                      "Rank #2: disabled alpha test is trivially AlwaysPass");
            }
            {
              const auto rAlways = EvaluatePicaAlphaTestOutcome(true, C::Always, 128U, nullptr, nullptr, nullptr, noOpaque);
              const auto rGe0 = EvaluatePicaAlphaTestOutcome(true, C::GreaterOrEqual, 0U, nullptr, nullptr, nullptr, noOpaque);
              const auto rLe255 = EvaluatePicaAlphaTestOutcome(true, C::LessOrEqual, 255U, nullptr, nullptr, nullptr, noOpaque);
              Require(rAlways.Outcome == PicaAlphaTestOutcome::AlwaysPass &&
                          rAlways.Proof == PicaAlphaTestProofKind::Trivial &&
                          rGe0.Outcome == PicaAlphaTestOutcome::AlwaysPass &&
                          rGe0.Proof == PicaAlphaTestProofKind::Trivial &&
                          rLe255.Outcome == PicaAlphaTestOutcome::AlwaysPass &&
                          rLe255.Proof == PicaAlphaTestProofKind::Trivial,
                      "Rank #2: Always, GEqual(0), and LEqual(255) prove trivial AlwaysPass");
              const auto rNever = EvaluatePicaAlphaTestOutcome(true, C::Never, 0U, nullptr, nullptr, nullptr, noOpaque);
              const auto rLt0 = EvaluatePicaAlphaTestOutcome(true, C::Less, 0U, nullptr, nullptr, nullptr, noOpaque);
              const auto rGt255 = EvaluatePicaAlphaTestOutcome(true, C::Greater, 255U, nullptr, nullptr, nullptr, noOpaque);
              Require(rNever.Outcome == PicaAlphaTestOutcome::AlwaysFail &&
                          rNever.Proof == PicaAlphaTestProofKind::Trivial &&
                          rLt0.Outcome == PicaAlphaTestOutcome::AlwaysFail &&
                          rLt0.Proof == PicaAlphaTestProofKind::Trivial &&
                          rGt255.Outcome == PicaAlphaTestOutcome::AlwaysFail &&
                          rGt255.Proof == PicaAlphaTestProofKind::Trivial,
                      "Rank #2: Never, Less(0), and Greater(255) prove trivial AlwaysFail");
            }

            // Helper building TEV stage words for alpha/color tests.
            auto makeTevStage = [](uint32_t cSrc0, uint32_t cSrc1, uint32_t cSrc2,
                                   uint32_t cOp0, uint32_t cOp1, uint32_t cOp2, uint32_t colorComb,
                                   uint32_t aSrc0, uint32_t aSrc1, uint32_t aSrc2,
                                   uint32_t aOp0, uint32_t aOp1, uint32_t aOp2, uint32_t alphaComb,
                                   uint32_t colorScale = 0U, uint32_t alphaScale = 0U) noexcept
                -> std::array<uint32_t, 4> {
              const uint32_t w0 = (cSrc0 & 0xFU) | ((cSrc1 & 0xFU) << 4U) | ((cSrc2 & 0xFU) << 8U) |
                                  ((aSrc0 & 0xFU) << 16U) | ((aSrc1 & 0xFU) << 20U) | ((aSrc2 & 0xFU) << 24U);
              const uint32_t w1 = (cOp0 & 0xFU) | ((cOp1 & 0xFU) << 4U) | ((cOp2 & 0xFU) << 8U) |
                                  ((aOp0 & 7U) << 12U) | ((aOp1 & 7U) << 16U) | ((aOp2 & 7U) << 20U);
              const uint32_t w2 = (colorComb & 0xFU) | ((alphaComb & 0xFU) << 16U);
              const uint32_t w3 = (colorScale & 3U) | ((alphaScale & 3U) << 16U);
              return {w0, w1, w2, w3};
            };
            auto makePassTev = [&]() noexcept -> TevProg {
              TevProg p{};
              for (size_t s = 0U; s < 6U; ++s) {
                p.Stages[s] = makeTevStage(15U, 15U, 15U, 0U, 0U, 0U, 0U,
                                           15U, 15U, 15U, 0U, 0U, 0U, 0U);
              }
              return p;
            };
            std::array<std::array<float, 4>, 6> tevConsts{};
            for (auto& c : tevConsts) c = {1.0F, 1.0F, 1.0F, 1.0F};
            std::array<float, 4> combBuf{1.0F, 1.0F, 1.0F, 1.0F};

            // (d) Opaque Texture0 Replace, Modulate, OneMinusAlpha, Add, Subtract, Interpolate, MultAdd.
            {
              TevProg replTex0 = makePassTev();
              replTex0.Stages[0] = makeTevStage(3U, 15U, 15U, 0U, 0U, 0U, 0U,
                                                3U, 15U, 15U, 0U, 0U, 0U, 0U);
              const auto opGt0 = EvaluatePicaAlphaTestOutcome(
                  true, C::Greater, 0U, &replTex0, &tevConsts, &combBuf, tex0Opaque);
              const auto opGe128 = EvaluatePicaAlphaTestOutcome(
                  true, C::GreaterOrEqual, 128U, &replTex0, &tevConsts, &combBuf, tex0Opaque);
              const auto opLt128 = EvaluatePicaAlphaTestOutcome(
                  true, C::Less, 128U, &replTex0, &tevConsts, &combBuf, tex0Opaque);
              const auto dynNonOpaque = EvaluatePicaAlphaTestOutcome(
                  true, C::Greater, 0U, &replTex0, &tevConsts, &combBuf, noOpaque);
              Require(opGt0.Outcome == PicaAlphaTestOutcome::AlwaysPass &&
                          opGt0.Proof == PicaAlphaTestProofKind::TevOpaqueTex &&
                          opGe128.Outcome == PicaAlphaTestOutcome::AlwaysPass &&
                          opLt128.Outcome == PicaAlphaTestOutcome::AlwaysFail &&
                          dynNonOpaque.Outcome == PicaAlphaTestOutcome::Dynamic,
                      "Rank #2: Replace(Tex0.a) proves AlwaysPass/AlwaysFail when opaque and Dynamic otherwise");

              // Non-alpha operand (Red = op 2) on opaque texture must stay conservatively Dynamic.
              TevProg redOpTex0 = makePassTev();
              redOpTex0.Stages[0] = makeTevStage(3U, 15U, 15U, 0U, 0U, 0U, 0U,
                                                 3U, 15U, 15U, 2U, 0U, 0U, 0U);
              Require(EvaluatePicaAlphaTestOutcome(
                          true, C::Greater, 0U, &redOpTex0, &tevConsts, &combBuf, tex0Opaque).Outcome ==
                          PicaAlphaTestOutcome::Dynamic,
                      "Rank #2: non-alpha channel operand (Red) stays conservatively Dynamic");

              // Modulate(Tex0.a, Const0.a) across 1.0, 0.5, and 0.0.
              TevProg modTexConst = makePassTev();
              modTexConst.Stages[0] = makeTevStage(3U, 14U, 15U, 0U, 0U, 0U, 1U,
                                                   3U, 14U, 15U, 0U, 0U, 0U, 1U);
              tevConsts[0] = {1.0F, 1.0F, 1.0F, 1.0F};
              Require(EvaluatePicaAlphaTestOutcome(
                          true, C::GreaterOrEqual, 128U, &modTexConst, &tevConsts, &combBuf, tex0Opaque).Outcome ==
                          PicaAlphaTestOutcome::AlwaysPass,
                      "Rank #2: Modulate(OpaqueTex0.a, 1.0) proves AlwaysPass for GEqual(128)");
              tevConsts[0] = {1.0F, 1.0F, 1.0F, 0.5F};
              Require(EvaluatePicaAlphaTestOutcome(
                          true, C::Greater, 0U, &modTexConst, &tevConsts, &combBuf, tex0Opaque).Outcome ==
                              PicaAlphaTestOutcome::AlwaysPass &&
                          EvaluatePicaAlphaTestOutcome(
                              true, C::GreaterOrEqual, 128U, &modTexConst, &tevConsts, &combBuf, tex0Opaque).Outcome ==
                              PicaAlphaTestOutcome::Dynamic &&
                          EvaluatePicaAlphaTestOutcome(
                              true, C::GreaterOrEqual, 200U, &modTexConst, &tevConsts, &combBuf, tex0Opaque).Outcome ==
                              PicaAlphaTestOutcome::AlwaysFail,
                      "Rank #2: Modulate(OpaqueTex0.a, 0.5) handles conservative [127, 128] interval");
              tevConsts[0] = {1.0F, 1.0F, 1.0F, 0.0F};
              Require(EvaluatePicaAlphaTestOutcome(
                          true, C::Greater, 0U, &modTexConst, &tevConsts, &combBuf, noOpaque).Outcome ==
                          PicaAlphaTestOutcome::AlwaysFail,
                      "Rank #2: Modulate(Unknown, 0.0) proves AlwaysFail for Greater(0)");
              tevConsts[0] = {1.0F, 1.0F, 1.0F, 1.0F};

              // OneMinusAlpha(OpaqueTex0.a) -> [0, 0] -> AlwaysFail for Greater(0).
              TevProg invTex0 = makePassTev();
              invTex0.Stages[0] = makeTevStage(3U, 15U, 15U, 0U, 0U, 0U, 0U,
                                               3U, 15U, 15U, 1U, 0U, 0U, 0U);
              Require(EvaluatePicaAlphaTestOutcome(
                          true, C::Greater, 0U, &invTex0, &tevConsts, &combBuf, tex0Opaque).Outcome ==
                          PicaAlphaTestOutcome::AlwaysFail,
                      "Rank #2: OneMinusAlpha(OpaqueTex0.a) proves AlwaysFail for Greater(0)");

              // Add(OpaqueTex0.a, PrimaryColor.a) -> clamped [255, 255] -> AlwaysPass.
              TevProg addTexVtx = makePassTev();
              addTexVtx.Stages[0] = makeTevStage(3U, 0U, 15U, 0U, 0U, 0U, 2U,
                                                 3U, 0U, 15U, 0U, 0U, 0U, 2U);
              Require(EvaluatePicaAlphaTestOutcome(
                          true, C::GreaterOrEqual, 255U, &addTexVtx, &tevConsts, &combBuf, tex0Opaque).Outcome ==
                          PicaAlphaTestOutcome::AlwaysPass,
                      "Rank #2: Add(OpaqueTex0.a, PrimaryColor.a) saturates to 255 -> AlwaysPass");

              // Subtract(OpaqueTex0.a, OpaqueTex1.a) -> [0, 0] -> AlwaysFail for Greater(0).
              TevProg subTex01 = makePassTev();
              subTex01.Stages[0] = makeTevStage(3U, 4U, 15U, 0U, 0U, 0U, 5U,
                                                3U, 4U, 15U, 0U, 0U, 0U, 5U);
              Require(EvaluatePicaAlphaTestOutcome(
                          true, C::Greater, 0U, &subTex01, &tevConsts, &combBuf, tex01Opaque).Outcome ==
                              PicaAlphaTestOutcome::AlwaysFail &&
                          EvaluatePicaAlphaTestOutcome(
                              true, C::Greater, 0U, &subTex01, &tevConsts, &combBuf, tex0Opaque).Outcome ==
                              PicaAlphaTestOutcome::Dynamic,
                      "Rank #2: Subtract(OpaqueTex0.a, OpaqueTex1.a) proves AlwaysFail only when both opaque");

              // Interpolate(OpaqueTex0.a, PrimaryColor.a, Const0.a=1.0) -> 255; Const0.a=0.0 -> Dynamic.
              TevProg interp = makePassTev();
              interp.Stages[0] = makeTevStage(3U, 0U, 14U, 0U, 0U, 0U, 4U,
                                              3U, 0U, 14U, 0U, 0U, 0U, 4U);
              tevConsts[0] = {1.0F, 1.0F, 1.0F, 1.0F};
              Require(EvaluatePicaAlphaTestOutcome(
                          true, C::GreaterOrEqual, 128U, &interp, &tevConsts, &combBuf, tex0Opaque).Outcome ==
                          PicaAlphaTestOutcome::AlwaysPass,
                      "Rank #2: Interpolate(OpaqueTex0, Unknown, 1.0) proves AlwaysPass");
              tevConsts[0] = {1.0F, 1.0F, 1.0F, 0.0F};
              Require(EvaluatePicaAlphaTestOutcome(
                          true, C::GreaterOrEqual, 128U, &interp, &tevConsts, &combBuf, tex0Opaque).Outcome ==
                          PicaAlphaTestOutcome::Dynamic,
                      "Rank #2: Interpolate(OpaqueTex0, Unknown, 0.0) stays Dynamic");

              // Packed fragment UBO overload parity.
              std::vector<uint8_t> fragUbo(
                  Fast::Sm3dl::kPicaPackedFragmentCombinerBufferOffset + Fast::Sm3dl::kPicaPackedVec4Bytes, 0U);
              tevConsts[0] = {1.0F, 1.0F, 1.0F, 1.0F};
              std::memcpy(fragUbo.data() + Fast::Sm3dl::kPicaPackedFragmentTevConstantsOffset,
                          tevConsts.data(), sizeof(tevConsts));
              std::memcpy(fragUbo.data() + Fast::Sm3dl::kPicaPackedFragmentCombinerBufferOffset,
                          combBuf.data(), sizeof(combBuf));
              const auto uboRes = EvaluatePicaAlphaTestOutcome(
                  true, C::Greater, 0U, &replTex0, fragUbo, false, tex0Opaque);
              Require(uboRes.Outcome == PicaAlphaTestOutcome::AlwaysPass &&
                          uboRes.Proof == PicaAlphaTestProofKind::TevOpaqueTex,
                      "Rank #2: fragmentUniformBytes overload matches explicit TEV constants");

              // PlanPicaRopAlphaTest disables ROP test when alphaAlwaysPass == true.
              const auto ropBypassDepthWrite = PlanPicaRopAlphaTest(
                  /*shaderHasNoDiscard=*/true, true, C::GreaterOrEqual, 128U,
                  /*depthWriteEnabled=*/true, /*stencilWrites=*/false, 0U, false, false, false,
                  /*alphaAlwaysPass=*/true);
              const auto ropNormalReadOnly = PlanPicaRopAlphaTest(
                  /*shaderHasNoDiscard=*/true, true, C::GreaterOrEqual, 128U,
                  /*depthWriteEnabled=*/false, /*stencilWrites=*/false, 0U, false, false, false,
                  /*alphaAlwaysPass=*/false);
              const auto ropBypassReadOnly = PlanPicaRopAlphaTest(
                  /*shaderHasNoDiscard=*/true, true, C::GreaterOrEqual, 128U,
                  /*depthWriteEnabled=*/false, /*stencilWrites=*/false, 0U, false, false, false,
                  /*alphaAlwaysPass=*/true);
              Require(!ropBypassDepthWrite.HandledByRop && ropBypassDepthWrite.DkAlphaCompareOp == 8U &&
                          ropNormalReadOnly.HandledByRop && ropNormalReadOnly.DkAlphaCompareOp == 7U &&
                          !ropBypassReadOnly.HandledByRop && ropBypassReadOnly.DkAlphaCompareOp == 8U,
                      "Rank #2: PlanPicaRopAlphaTest folds alphaAlwaysPass to DkCompareOp_Always (no ROP reject)");
            }

            // ---- Rank #4: Fullscreen Clear-Quad Promotion + ZCULL Reset ----
            {
              using Fast::Deko3d::PicaFullscreenClearQuadMatch;
              using Fast::Deko3d::PicaOutputMergerPlan;
              using Fast::Deko3d::PicaViewportF;
              using Fast::Deko3d::PicaZcullDrawInfo;
              using Fast::Deko3d::PicaZcullTracker;
              using Fast::Deko3d::PlanPicaOutputMerger;
              using Fast::Deko3d::TryEvaluatePicaTevConstantRgba;
              using Fast::Deko3d::TryMatchPicaFullscreenClearQuad;
              using L = Fast::Renderer3ds::PicaLogicOperation;
              using S = Fast::Renderer3ds::PicaStencilAction;
              using T = Fast::Renderer3ds::PicaTopology;

              // (a) TryEvaluatePicaTevConstantRgba positive + negative + partial mask.
              TevProg constTev = makePassTev();
              constTev.Stages[0] = makeTevStage(14U, 15U, 15U, 0U, 0U, 0U, 0U,
                                                14U, 15U, 15U, 0U, 0U, 0U, 0U);
              tevConsts[0] = {64.0F / 255.0F, 128.0F / 255.0F, 192.0F / 255.0F, 1.0F};
              std::array<float, 4> evalRgba{};
              Require(TryEvaluatePicaTevConstantRgba(constTev, tevConsts, combBuf, 0xFU, evalRgba) &&
                          std::fabs(evalRgba[0] - 64.0F / 255.0F) < 1.0e-5F &&
                          std::fabs(evalRgba[1] - 128.0F / 255.0F) < 1.0e-5F &&
                          std::fabs(evalRgba[2] - 192.0F / 255.0F) < 1.0e-5F &&
                          std::fabs(evalRgba[3] - 1.00F) < 1.0e-5F,
                      "Rank #4: TryEvaluatePicaTevConstantRgba evaluates exact constant RGBA");

              // Constant RGB + Texture0 alpha: rejected for RGBA mask (0xF), accepted for RGB-only mask (0x7).
              TevProg constRgbTexA = makePassTev();
              constRgbTexA.Stages[0] = makeTevStage(14U, 15U, 15U, 0U, 0U, 0U, 0U,
                                                    3U, 15U, 15U, 0U, 0U, 0U, 0U);
              Require(!TryEvaluatePicaTevConstantRgba(constRgbTexA, tevConsts, combBuf, 0xFU, evalRgba) &&
                          TryEvaluatePicaTevConstantRgba(constRgbTexA, tevConsts, combBuf, 0x7U, evalRgba),
                      "Rank #4: TryEvaluatePicaTevConstantRgba respects written channel mask");

              // (b) Fullscreen clear quad via TransformProgram (6-vertex TriangleList).
              std::vector<uint8_t> fragUbo(
                  Fast::Sm3dl::kPicaPackedFragmentCombinerBufferOffset + Fast::Sm3dl::kPicaPackedVec4Bytes, 0U);
              std::memcpy(fragUbo.data() + Fast::Sm3dl::kPicaPackedFragmentTevConstantsOffset,
                          tevConsts.data(), sizeof(tevConsts));
              std::memcpy(fragUbo.data() + Fast::Sm3dl::kPicaPackedFragmentCombinerBufferOffset,
                          combBuf.data(), sizeof(combBuf));

              std::vector<uint8_t> vtxUbo(Fast::Sm3dl::kPicaPackedVertexFloatOffset + 12U * 16U, 0U);
              // Projection = c0..c3 (identity), View = c4..c6 (identity 3x4), Model = c7..c9 (identity 3x4).
              const std::array<std::array<float, 4>, 10> idMats{{
                  {1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1},
                  {1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0},
                  {1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0},
              }};
              std::memcpy(vtxUbo.data() + Fast::Sm3dl::kPicaPackedVertexFloatOffset,
                          idMats.data(), sizeof(idMats));
              const std::array<std::array<float, 3>, 6> quadVerts{{
                  {-1.0F, -1.0F, -1.0F}, {1.0F, -1.0F, -1.0F}, {1.0F, 1.0F, -1.0F},
                  {-1.0F, -1.0F, -1.0F}, {1.0F, 1.0F, -1.0F}, {-1.0F, 1.0F, -1.0F},
              }};
              Fast::Renderer3ds::PicaVertexBindingView vb{};
              vb.Binding = 0U;
              vb.ByteStride = 12U;
              vb.PerInstance = false;
              vb.Bytes = std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(quadVerts.data()), sizeof(quadVerts));
              const Fast::Renderer3ds::PicaVertexAttributeView va{
                  0U, 0U, Fast::Renderer3ds::PicaVertexFormat::Float, 3U, 0U};

              Fast::Renderer3ds::PicaDrawView draw{};
              draw.Topology = T::TriangleList;
              draw.CullMode = Fast::Renderer3ds::NativeCullMode::KeepAll;
              draw.VertexCount = 6U;
              draw.VertexBindings = std::span<const Fast::Renderer3ds::PicaVertexBindingView>(&vb, 1U);
              draw.VertexAttributes = std::span<const Fast::Renderer3ds::PicaVertexAttributeView>(&va, 1U);
              draw.VertexUniformBytes = vtxUbo;
              draw.FragmentUniformBytes = fragUbo;
              draw.TevProgram = &constTev;
              draw.DepthTestEnabled = true;
              draw.DepthWriteEnabled = true;
              draw.DepthCompare = C::Always;
              draw.DepthRange = -1.0F;
              draw.NearPlane = 0.0F;
              draw.ColorWriteMask = 0xFU;
              draw.LogicOperation = L::Copy;
              draw.TemporalVertexProgram.Hooks.Semantics =
                  Fast::Renderer3ds::PicaVertexShaderSemantic::TransformProgram;
              draw.TemporalVertexProgram.Hooks.Transform.Operation =
                  Fast::Renderer3ds::PicaVertexTransformOperation::ModelViewProjection3x4;
              draw.TemporalVertexProgram.Hooks.Transform.PositionInputRegister = 0U;
              draw.TemporalVertexProgram.Hooks.Transform.NormalInputRegister = 1U;
              draw.TemporalVertexProgram.Hooks.Transform.ProjectionFirstUniform = 0U;
              draw.TemporalVertexProgram.Hooks.Transform.ProjectionRowCount = 4U;
              draw.TemporalVertexProgram.Hooks.Transform.ViewFirstUniform = 4U;
              draw.TemporalVertexProgram.Hooks.Transform.ViewRowCount = 3U;
              draw.TemporalVertexProgram.Hooks.Transform.ModelFirstUniform = 7U;
              draw.TemporalVertexProgram.Hooks.Transform.ModelRowCount = 3U;

              const PicaOutputMergerPlan copyMerger = PlanPicaOutputMerger(draw.Blend, L::Copy, 0xFU);
              const PicaViewportF fullVp{0.0F, 0.0F, 1200.0F, 720.0F, 0.0F, 1.0F};
              const auto matched = TryMatchPicaFullscreenClearQuad(
                  draw, copyMerger, fullVp, 0U, 0U, 1200U, 720U, 1200U, 720U,
                  true, false, false, false, PicaAlphaTestOutcome::Dynamic);
              Require(matched.Matched && matched.ClearColor && matched.ColorMask == 0xFU &&
                          std::fabs(matched.ColorRgba[0] - 64.0F / 255.0F) < 1.0e-5F &&
                          matched.ClearDepth && std::fabs(matched.ClearDepthValue - 1.0F) < 1.0e-5F &&
                          !matched.ClearStencil,
                      "Rank #4: 6-vertex fullscreen TriangleList clear quad promotes cleanly");

              // (c) PreEvaluatedClipPositions (4-vertex TriangleStrip, no TransformProgram, stencil Replace).
              const std::array<std::array<float, 4>, 4> stripClips{{
                  {-1.0F, -1.0F, -0.5F, 1.0F}, {1.0F, -1.0F, -0.5F, 1.0F},
                  {-1.0F, 1.0F, -0.5F, 1.0F}, {1.0F, 1.0F, -0.5F, 1.0F},
              }};
              Fast::Renderer3ds::PicaDrawView stripDraw = draw;
              stripDraw.TemporalVertexProgram = {};
              stripDraw.Topology = T::TriangleStrip;
              stripDraw.VertexCount = 4U;
              stripDraw.PreEvaluatedClipPositions = stripClips;
              stripDraw.Stencil.Enabled = true;
              stripDraw.Stencil.Compare = C::Always;
              stripDraw.Stencil.Pass = S::Replace;
              stripDraw.Stencil.WriteMask = 0xFFU;
              stripDraw.Stencil.Reference = 0x5AU;
              const auto stripMatch = TryMatchPicaFullscreenClearQuad(
                  stripDraw, copyMerger, fullVp, 0U, 0U, 1200U, 720U, 1200U, 720U,
                  true, false, false, false, PicaAlphaTestOutcome::Dynamic);
              Require(stripMatch.Matched && stripMatch.ClearColor && stripMatch.ClearDepth &&
                          std::fabs(stripMatch.ClearDepthValue - 0.5F) < 1.0e-5F &&
                          stripMatch.ClearStencil && stripMatch.StencilMask == 0xFFU &&
                          stripMatch.StencilValue == 0x5AU,
                      "Rank #4: 4-vertex PreEvaluatedClipPositions strip + stencil Replace promotes cleanly");

              // (d) Oversized single triangle depth-only clear + FramebufferFlipped winding check.
              const std::array<std::array<float, 4>, 3> triClipsCcw{{
                  {-1.0F, -1.0F, -1.0F, 1.0F}, {3.0F, -1.0F, -1.0F, 1.0F}, {-1.0F, 3.0F, -1.0F, 1.0F},
              }};
              Fast::Renderer3ds::PicaDrawView triDraw = stripDraw;
              triDraw.Topology = T::TriangleList;
              triDraw.VertexCount = 3U;
              triDraw.PreEvaluatedClipPositions = triClipsCcw;
              triDraw.Stencil.Enabled = false;
              triDraw.CullMode = Fast::Renderer3ds::NativeCullMode::KeepCounterClockwise;
              const PicaOutputMergerPlan depthOnlyMerger = PlanPicaOutputMerger(triDraw.Blend, L::Copy, 0x0U);
              Require(TryMatchPicaFullscreenClearQuad(
                          triDraw, depthOnlyMerger, fullVp, 0U, 0U, 1200U, 720U, 1200U, 720U,
                          true, false, false, false, PicaAlphaTestOutcome::Dynamic).Matched &&
                          !TryMatchPicaFullscreenClearQuad(
                              triDraw, depthOnlyMerger, fullVp, 0U, 0U, 1200U, 720U, 1200U, 720U,
                              true, false, false, false, PicaAlphaTestOutcome::Dynamic, /*depthBiasEnabled=*/true).Matched,
                      "Rank #4: single-triangle depth-only clear matches and rejects depthBiasEnabled");
              triDraw.FramebufferFlipped = true;
              Require(!TryMatchPicaFullscreenClearQuad(
                          triDraw, depthOnlyMerger, fullVp, 0U, 0U, 1200U, 720U, 1200U, 720U,
                          true, false, false, false, PicaAlphaTestOutcome::Dynamic).Matched,
                      "Rank #4: CCW triangle with KeepCounterClockwise is rejected when FramebufferFlipped");
              triDraw.CullMode = Fast::Renderer3ds::NativeCullMode::KeepClockwise;
              Require(TryMatchPicaFullscreenClearQuad(
                          triDraw, depthOnlyMerger, fullVp, 0U, 0U, 1200U, 720U, 1200U, 720U,
                          true, false, false, false, PicaAlphaTestOutcome::Dynamic).Matched,
                      "Rank #4: CCW triangle with KeepClockwise matches when FramebufferFlipped");

              // (e) Negative edge cases: ALL must cleanly reject.
              // 1. Partial scissor
              Require(!TryMatchPicaFullscreenClearQuad(
                          draw, copyMerger, fullVp, 0U, 0U, 1199U, 720U, 1200U, 720U,
                          true, false, false, false, PicaAlphaTestOutcome::Dynamic).Matched,
                      "Rank #4 negative: partial scissor rejects");
              // 2. Partial viewport
              const PicaViewportF partialVp{0.0F, 0.0F, 1198.0F, 720.0F, 0.0F, 1.0F};
              Require(!TryMatchPicaFullscreenClearQuad(
                          draw, copyMerger, partialVp, 0U, 0U, 1200U, 720U, 1200U, 720U,
                          true, false, false, false, PicaAlphaTestOutcome::Dynamic).Matched,
                      "Rank #4 negative: partial viewport rejects");
              // 3. Varying Z
              auto varyingClips = stripClips;
              varyingClips[3][2] = -0.25F;
              {
                auto d = stripDraw;
                d.PreEvaluatedClipPositions = varyingClips;
                Require(!TryMatchPicaFullscreenClearQuad(
                            d, copyMerger, fullVp, 0U, 0U, 1200U, 720U, 1200U, 720U,
                            true, false, false, false, PicaAlphaTestOutcome::Dynamic).Matched,
                        "Rank #4 negative: varying vertex Z rejects");
              }
              // 4. Blend enabled
              {
                PicaOutputMergerPlan blendedMerger = copyMerger;
                blendedMerger.BlendEnable = true;
                Require(!TryMatchPicaFullscreenClearQuad(
                            draw, blendedMerger, fullVp, 0U, 0U, 1200U, 720U, 1200U, 720U,
                            true, false, false, false, PicaAlphaTestOutcome::Dynamic).Matched,
                        "Rank #4 negative: blend enabled rejects");
              }
              // 5. Textured TEV
              {
                TevProg texTev = makePassTev();
                texTev.Stages[0] = makeTevStage(3U, 15U, 15U, 0U, 0U, 0U, 0U,
                                                3U, 15U, 15U, 0U, 0U, 0U, 0U);
                auto d = draw;
                d.TevProgram = &texTev;
                Require(!TryMatchPicaFullscreenClearQuad(
                            d, copyMerger, fullVp, 0U, 0U, 1200U, 720U, 1200U, 720U,
                            true, false, false, false, PicaAlphaTestOutcome::Dynamic).Matched,
                        "Rank #4 negative: textured TEV rejects");
              }
              // 6. Stencil test (Compare != Always)
              {
                auto d = stripDraw;
                d.Stencil.Compare = C::Equal;
                Require(!TryMatchPicaFullscreenClearQuad(
                            d, copyMerger, fullVp, 0U, 0U, 1200U, 720U, 1200U, 720U,
                            true, false, false, false, PicaAlphaTestOutcome::Dynamic).Matched,
                        "Rank #4 negative: stencil Compare != Always rejects");
              }
              // 7. Fog enabled & Dynamic alpha test vs AlwaysPass alpha test
              {
                auto dFog = draw;
                dFog.FogEnabled = true;
                Require(!TryMatchPicaFullscreenClearQuad(
                            dFog, copyMerger, fullVp, 0U, 0U, 1200U, 720U, 1200U, 720U,
                            true, false, false, false, PicaAlphaTestOutcome::Dynamic).Matched,
                        "Rank #4 negative: FogEnabled rejects");
                auto dAlpha = draw;
                dAlpha.AlphaTestEnabled = true;
                dAlpha.AlphaCompare = C::Greater;
                Require(!TryMatchPicaFullscreenClearQuad(
                            dAlpha, copyMerger, fullVp, 0U, 0U, 1200U, 720U, 1200U, 720U,
                            true, false, false, false, PicaAlphaTestOutcome::Dynamic).Matched &&
                            TryMatchPicaFullscreenClearQuad(
                                dAlpha, copyMerger, fullVp, 0U, 0U, 1200U, 720U, 1200U, 720U,
                                true, false, false, false, PicaAlphaTestOutcome::AlwaysPass).Matched,
                        "Rank #4: dynamic alpha test rejects while provably AlwaysPass alpha test promotes");
              }
              // 8. DepthCompare != Always
              {
                auto d = draw;
                d.DepthCompare = C::Less;
                Require(!TryMatchPicaFullscreenClearQuad(
                            d, copyMerger, fullVp, 0U, 0U, 1200U, 720U, 1200U, 720U,
                            true, false, false, false, PicaAlphaTestOutcome::Dynamic).Matched,
                        "Rank #4 negative: DepthCompare != Always rejects");
              }
              // 9. Partial coverage quad
              {
                const std::array<std::array<float, 4>, 4> smallClips{{
                    {-0.5F, -0.5F, -1.0F, 1.0F}, {0.5F, -0.5F, -1.0F, 1.0F},
                    {-0.5F, 0.5F, -1.0F, 1.0F}, {0.5F, 0.5F, -1.0F, 1.0F},
                }};
                auto d = stripDraw;
                d.PreEvaluatedClipPositions = smallClips;
                Require(!TryMatchPicaFullscreenClearQuad(
                            d, copyMerger, fullVp, 0U, 0U, 1200U, 720U, 1200U, 720U,
                            true, false, false, false, PicaAlphaTestOutcome::Dynamic).Matched,
                        "Rank #4 negative: partial-screen quad rejects");
              }
              // (f) ZCULL tracker zero-barrier reset after promoted fullscreen clear quad.
              {
                PicaZcullTracker zcull;
                PicaZcullDrawInfo lessDraw{};
                lessDraw.ZcullEnabled = true;
                lessDraw.HasBoundDepth = true;
                lessDraw.DepthImageId = 42U;
                lessDraw.DepthTestEnabled = true;
                lessDraw.DepthWriteEnabled = true;
                lessDraw.DkDepthCompareOp = 2U; // Less
                (void)zcull.PrepareDraw(lessDraw);
                // Without promotion, an Always depth-write draw sets PendingInvalidate
                // so the next Less depth draw trips InvalidateBefore (ZCULL drain).
                PicaZcullDrawInfo alwaysDraw = lessDraw;
                alwaysDraw.DkDepthCompareOp = 8U; // Always
                (void)zcull.PrepareDraw(alwaysDraw);
                Require(zcull.PrepareDraw(lessDraw).InvalidateBefore,
                        "Rank #4 baseline: unpromoted Always depth-write draw trips ZCULL barrier on next Less draw");
                // With promotion, OnDepthClear(fullAlloc=true) resets ZCULL with ZERO barrier
                // and the following Less draw also needs ZERO ZCULL barrier.
                const bool clearNeedsBarrier = zcull.OnDepthClear(true, 42U, false, true, 1.0F);
                const auto afterClear = zcull.PrepareDraw(lessDraw);
                Require(!clearNeedsBarrier && !afterClear.InvalidateBefore,
                        "Rank #4: promoted full-alloc depth clear resets ZCULL with zero barriers");
              }
            }
          }
        }
      }
    }
  }
  // Track 1 Wave B2: config-gated two-pass early-Z alpha-cutout prepass (config/deko3d_cutout_prepass).
  {
    using Fast::Deko3d::BuildPicaAlphaOnlyDiscardFragmentSource;
    using Fast::Deko3d::ComputeCanonicalShaderStageFlags;
    using Fast::Deko3d::PicaCutoutTwoPassCensus;
    using Fast::Deko3d::PicaCutoutTwoPassInfo;
    using Fast::Deko3d::PicaCutoutTwoPassPlan;
    using Fast::Deko3d::PicaCutoutTwoPassReason;
    using Fast::Deko3d::PicaNoDiscardFragmentKeepsTestAlpha;
    using Fast::Deko3d::PicaRopAlphaTestPlan;
    using Fast::Deko3d::PlanPicaCutoutTwoPass;
    using Fast::Deko3d::PlanPicaRopAlphaTest;
    using Fast::Deko3d::ResolveDeko3dCutoutPrepass;
    using R = PicaCutoutTwoPassReason;
    using C = decltype(PicaCutoutTwoPassInfo{}.DepthCompare);

    // 1) config/deko3d_cutout_prepass: off unless the file opts in.
    static_assert(!ResolveDeko3dCutoutPrepass(false, "") && !ResolveDeko3dCutoutPrepass(false, "1") &&
                  !ResolveDeko3dCutoutPrepass(false, "on"));
    static_assert(ResolveDeko3dCutoutPrepass(true, "") && ResolveDeko3dCutoutPrepass(true, " \r\n") &&
                  ResolveDeko3dCutoutPrepass(true, "1") && ResolveDeko3dCutoutPrepass(true, "1\n") &&
                  ResolveDeko3dCutoutPrepass(true, "  ON \r\n") && ResolveDeko3dCutoutPrepass(true, "true") &&
                  ResolveDeko3dCutoutPrepass(true, "Yes") && ResolveDeko3dCutoutPrepass(true, "enable") &&
                  ResolveDeko3dCutoutPrepass(true, "ENABLED") && ResolveDeko3dCutoutPrepass(true, "1\n0"));
    static_assert(!ResolveDeko3dCutoutPrepass(true, "0") && !ResolveDeko3dCutoutPrepass(true, "off") &&
                  !ResolveDeko3dCutoutPrepass(true, "false") && !ResolveDeko3dCutoutPrepass(true, "no") &&
                  !ResolveDeko3dCutoutPrepass(true, "2") && !ResolveDeko3dCutoutPrepass(true, "11") &&
                  !ResolveDeko3dCutoutPrepass(true, "garbage") && !ResolveDeko3dCutoutPrepass(true, "on now") &&
                  !ResolveDeko3dCutoutPrepass(true, "0\n1"));

    // 2) Planner: a lit, specialized, opaque, LessOrEqual depth-writing cutout with both stages ready.
    const auto good = []() noexcept {
      PicaCutoutTwoPassInfo i;
      i.Enabled = true;
      i.HasDepth = true;
      i.DepthTestEnabled = true;
      i.DepthWriteEnabled = true;
      i.DepthCompare = C::LessOrEqual;
      i.AlphaTestEnabled = true;
      i.AlphaCompare = C::GreaterOrEqual;
      i.AlphaReference = 128U;
      i.FragmentLightingEnabled = true;
      i.ProgramSpecialized = true;
      i.ShaderHasDiscard = true;
      i.LogicOpIsCopy = true;
      i.ColorMask = 0x0FU;
      i.AlphaOnlyStageReady = true;
      i.ColorStageReady = true;
      return i;
    };
    const auto planWith = [&](auto&& mutate) {
      PicaCutoutTwoPassInfo i = good();
      mutate(i);
      return PlanPicaCutoutTwoPass(i);
    };
    const auto skippedAs = [](const PicaCutoutTwoPassPlan& plan, R reason) noexcept {
      PicaCutoutTwoPassPlan expected;
      expected.Reason = reason;
      return !plan.Use && plan == expected;
    };
    const auto& ropTable = Fast::Deko3d::PicaRopAlphaThresholdTable();
    Require(skippedAs(PlanPicaCutoutTwoPass(PicaCutoutTwoPassInfo{}), R::None),
            "Wave B2: a default draw is no cutout candidate and plans a single pass");
    {
      const PicaCutoutTwoPassPlan plan = PlanPicaCutoutTwoPass(good());
      Require(plan.Use && plan.Reason == R::TwoPass && plan.Pass1DkDepthCompareOp == 4U &&
                  plan.Pass2DkDepthCompareOp == 3U &&
                  plan.Pass2DkDepthCompareOp == Fast::Deko3d::kPicaCutoutPass2DkDepthCompareOp &&
                  plan.Pass2DkAlphaCompareOp == 7U && plan.Pass2AlphaRef == ropTable[128],
              "Wave B2: LessOrEqual cutout splits into Lequal depth pass + EQUAL color pass with ROP Gequal alpha");
      const PicaCutoutTwoPassPlan gequal = planWith([](PicaCutoutTwoPassInfo& i) {
        i.DepthCompare = C::GreaterOrEqual;
        i.AlphaCompare = C::Less;
        i.AlphaReference = 64U;
      });
      Require(gequal.Use && gequal.Reason == R::TwoPass && gequal.Pass1DkDepthCompareOp == 7U &&
                  gequal.Pass2DkDepthCompareOp == 3U && gequal.Pass2DkAlphaCompareOp == 2U &&
                  gequal.Pass2AlphaRef == ropTable[64],
              "Wave B2: GreaterOrEqual cutout splits into Gequal depth pass + EQUAL color pass with ROP Less alpha");
    }
    Require(skippedAs(planWith([](PicaCutoutTwoPassInfo& i) { i.NoColorShader = true; }), R::None) &&
                skippedAs(planWith([](PicaCutoutTwoPassInfo& i) { i.AlphaTestEnabled = false; }), R::None) &&
                skippedAs(planWith([](PicaCutoutTwoPassInfo& i) { i.AlphaCompare = C::Always; }), R::None) &&
                skippedAs(planWith([](PicaCutoutTwoPassInfo& i) { i.AlphaAlwaysPass = true; }), R::None) &&
                skippedAs(planWith([](PicaCutoutTwoPassInfo& i) { i.HasDepth = false; }), R::None) &&
                skippedAs(planWith([](PicaCutoutTwoPassInfo& i) { i.DepthWriteEnabled = false; }), R::None),
            "Wave B2: no color shader, no effective alpha test, no depth buffer or no depth write is no candidate");
    Require(skippedAs(planWith([](PicaCutoutTwoPassInfo& i) { i.Enabled = false; }), R::SkippedOff),
            "Wave B2: config off keeps a perfect candidate single-pass (SkippedOff)");
    Require(skippedAs(planWith([](PicaCutoutTwoPassInfo& i) { i.FragmentLightingEnabled = false; }),
                      R::SkippedUnlit),
            "Wave B2: unlit cutouts stay single-pass");
    Require(skippedAs(planWith([](PicaCutoutTwoPassInfo& i) { i.ProgramSpecialized = false; }), R::SkippedProgram) &&
                skippedAs(planWith([](PicaCutoutTwoPassInfo& i) { i.ShaderHasDiscard = false; }),
                          R::SkippedProgram) &&
                skippedAs(planWith([](PicaCutoutTwoPassInfo& i) { i.ShaderWritesFragDepth = true; }),
                          R::SkippedProgram) &&
                skippedAs(planWith([](PicaCutoutTwoPassInfo& i) { i.ShaderStoresImage = true; }),
                          R::SkippedProgram),
            "Wave B2: uber programs and stages without discard, with gl_FragDepth or image stores stay single-pass");
    Require(skippedAs(planWith([](PicaCutoutTwoPassInfo& i) { i.StencilEnabled = true; }), R::SkippedState) &&
                skippedAs(planWith([](PicaCutoutTwoPassInfo& i) { i.BlendEnable = true; }), R::SkippedState) &&
                skippedAs(planWith([](PicaCutoutTwoPassInfo& i) { i.LogicOpIsCopy = false; }), R::SkippedState) &&
                skippedAs(planWith([](PicaCutoutTwoPassInfo& i) { i.ColorMask = 0U; }), R::SkippedState) &&
                skippedAs(planWith([](PicaCutoutTwoPassInfo& i) { i.FragmentOperationMode = 3U; }),
                          R::SkippedState) &&
                skippedAs(planWith([](PicaCutoutTwoPassInfo& i) { i.GlyphOutlineActive = true; }),
                          R::SkippedState) &&
                skippedAs(planWith([](PicaCutoutTwoPassInfo& i) { i.AlphaToCoverage = true; }), R::SkippedState),
            "Wave B2: stencil, blend, logic op, color mask 0, fragment op mode, outline and A2C stay single-pass");
    for (const C func : {C::Never, C::Always, C::Equal, C::NotEqual, C::Less, C::Greater}) {
      Require(skippedAs(planWith([func](PicaCutoutTwoPassInfo& i) { i.DepthCompare = func; }), R::SkippedDepthFunc),
              "Wave B2: only LessOrEqual / GreaterOrEqual depth compares are split");
    }
    Require(skippedAs(planWith([](PicaCutoutTwoPassInfo& i) { i.DepthTestEnabled = false; }), R::SkippedDepthFunc),
            "Wave B2: depth write without depth test (Always) is not split");
    Require(skippedAs(planWith([](PicaCutoutTwoPassInfo& i) { i.AlphaCompare = C::Equal; }), R::SkippedAlphaFunc) &&
                skippedAs(planWith([](PicaCutoutTwoPassInfo& i) { i.AlphaCompare = C::NotEqual; }),
                          R::SkippedAlphaFunc) &&
                skippedAs(planWith([](PicaCutoutTwoPassInfo& i) { i.AlphaCompare = C::Never; }),
                          R::SkippedAlphaFunc) &&
                skippedAs(planWith([](PicaCutoutTwoPassInfo& i) {
                            i.AlphaCompare = C::Greater;
                            i.AlphaReference = 255U;
                          }),
                          R::SkippedAlphaFunc) &&
                skippedAs(planWith([](PicaCutoutTwoPassInfo& i) {
                            i.AlphaCompare = C::GreaterOrEqual;
                            i.AlphaReference = 0U;
                          }),
                          R::SkippedAlphaFunc) &&
                skippedAs(planWith([](PicaCutoutTwoPassInfo& i) {
                            i.AlphaCompare = C::Less;
                            i.AlphaReference = 0U;
                          }),
                          R::SkippedAlphaFunc) &&
                skippedAs(planWith([](PicaCutoutTwoPassInfo& i) {
                            i.AlphaCompare = C::LessOrEqual;
                            i.AlphaReference = 255U;
                          }),
                          R::SkippedAlphaFunc),
            "Wave B2: alpha compares without an exact ROP threshold stay single-pass");
    Require(skippedAs(planWith([](PicaCutoutTwoPassInfo& i) { i.AlphaOnlyStageReady = false; }),
                      R::SkippedNoShader) &&
                skippedAs(planWith([](PicaCutoutTwoPassInfo& i) { i.ColorStageReady = false; }),
                          R::SkippedNoShader) &&
                skippedAs(planWith([](PicaCutoutTwoPassInfo& i) {
                            i.AlphaOnlyStageReady = false;
                            i.ColorStageReady = false;
                          }),
                          R::SkippedNoShader),
            "Wave B2: a missing pass-1 or pass-2 stage keeps the draw single-pass");
    {
      // Reason priority: Off > Unlit > Program > State > DepthFunc > AlphaFunc > NoShader.
      PicaCutoutTwoPassInfo i = good();
      i.Enabled = false;
      i.FragmentLightingEnabled = false;
      i.ProgramSpecialized = false;
      i.StencilEnabled = true;
      i.DepthCompare = C::Less;
      i.AlphaCompare = C::Equal;
      i.AlphaOnlyStageReady = false;
      bool ordered = PlanPicaCutoutTwoPass(i).Reason == R::SkippedOff;
      i.Enabled = true;
      ordered = ordered && PlanPicaCutoutTwoPass(i).Reason == R::SkippedUnlit;
      i.FragmentLightingEnabled = true;
      ordered = ordered && PlanPicaCutoutTwoPass(i).Reason == R::SkippedProgram;
      i.ProgramSpecialized = true;
      ordered = ordered && PlanPicaCutoutTwoPass(i).Reason == R::SkippedState;
      i.StencilEnabled = false;
      ordered = ordered && PlanPicaCutoutTwoPass(i).Reason == R::SkippedDepthFunc;
      i.DepthCompare = C::LessOrEqual;
      ordered = ordered && PlanPicaCutoutTwoPass(i).Reason == R::SkippedAlphaFunc;
      i.AlphaCompare = C::GreaterOrEqual;
      ordered = ordered && PlanPicaCutoutTwoPass(i).Reason == R::SkippedNoShader;
      i.AlphaOnlyStageReady = true;
      ordered = ordered && PlanPicaCutoutTwoPass(i).Reason == R::TwoPass;
      Require(ordered, "Wave B2: reasons resolve in priority order Off > Unlit > Program > State > Depth > Alpha > Shader");
    }

    // 3) Exhaustive walk: 2^21 flag combinations x 4 depth compares x 3 alpha tests against a reference.
    {
      const auto refReason = [](const PicaCutoutTwoPassInfo& i) noexcept -> R {
        const bool cutout = !i.NoColorShader && i.AlphaTestEnabled && i.AlphaCompare != C::Always &&
                            !i.AlphaAlwaysPass && i.HasDepth && i.DepthWriteEnabled;
        if (!cutout) {
          return R::None;
        }
        if (!i.Enabled) {
          return R::SkippedOff;
        }
        if (!i.FragmentLightingEnabled) {
          return R::SkippedUnlit;
        }
        if (!i.ProgramSpecialized || !i.ShaderHasDiscard || i.ShaderWritesFragDepth || i.ShaderStoresImage) {
          return R::SkippedProgram;
        }
        if (i.StencilEnabled || i.BlendEnable || !i.LogicOpIsCopy || i.ColorMask == 0U ||
            i.FragmentOperationMode != 0U || i.GlyphOutlineActive || i.AlphaToCoverage) {
          return R::SkippedState;
        }
        if (!i.DepthTestEnabled || (i.DepthCompare != C::LessOrEqual && i.DepthCompare != C::GreaterOrEqual)) {
          return R::SkippedDepthFunc;
        }
        const PicaRopAlphaTestPlan rop =
            PlanPicaRopAlphaTest(true, true, i.AlphaCompare, i.AlphaReference, false, false, 0U, false);
        if (!rop.HandledByRop || (rop.DkAlphaCompareOp != 2U && rop.DkAlphaCompareOp != 7U)) {
          return R::SkippedAlphaFunc;
        }
        if (!i.AlphaOnlyStageReady || !i.ColorStageReady) {
          return R::SkippedNoShader;
        }
        return R::TwoPass;
      };
      struct AlphaCase {
        C Func;
        uint8_t Reference;
      };
      static constexpr std::array<C, 4> kDepthFuncs{C::Less, C::LessOrEqual, C::GreaterOrEqual, C::Always};
      static constexpr std::array<AlphaCase, 3> kAlphaCases{
          {{C::GreaterOrEqual, 128U}, {C::Equal, 128U}, {C::Always, 0U}}};
      constexpr uint32_t kFlagBits = 21U;
      uint64_t cases = 0U;
      uint64_t refTwoPass = 0U;
      uint64_t refCandidates = 0U;
      bool matchesRef = true;
      bool offNeverSplits = true;
      bool splitIsSafe = true;
      bool skippedPlansAreInert = true;
      PicaCutoutTwoPassCensus walk;
      for (uint32_t bits = 0U; bits < (1U << kFlagBits); ++bits) {
        const auto bit = [bits](uint32_t n) noexcept { return ((bits >> n) & 1U) != 0U; };
        PicaCutoutTwoPassInfo i;
        i.Enabled = bit(0U);
        i.NoColorShader = bit(1U);
        i.HasDepth = bit(2U);
        i.DepthTestEnabled = bit(3U);
        i.DepthWriteEnabled = bit(4U);
        i.AlphaTestEnabled = bit(5U);
        i.AlphaAlwaysPass = bit(6U);
        i.FragmentLightingEnabled = bit(7U);
        i.ProgramSpecialized = bit(8U);
        i.ShaderHasDiscard = bit(9U);
        i.ShaderWritesFragDepth = bit(10U);
        i.ShaderStoresImage = bit(11U);
        i.StencilEnabled = bit(12U);
        i.BlendEnable = bit(13U);
        i.LogicOpIsCopy = bit(14U);
        i.ColorMask = bit(15U) ? uint8_t{0x0FU} : uint8_t{0U};
        i.FragmentOperationMode = bit(16U) ? uint8_t{3U} : uint8_t{0U};
        i.GlyphOutlineActive = bit(17U);
        i.AlphaToCoverage = bit(18U);
        i.AlphaOnlyStageReady = bit(19U);
        i.ColorStageReady = bit(20U);
        for (const C depthFunc : kDepthFuncs) {
          i.DepthCompare = depthFunc;
          for (const AlphaCase& alpha : kAlphaCases) {
            i.AlphaCompare = alpha.Func;
            i.AlphaReference = alpha.Reference;
            const PicaCutoutTwoPassPlan plan = PlanPicaCutoutTwoPass(i);
            const R ref = refReason(i);
            matchesRef = matchesRef && plan.Reason == ref && plan.Use == (ref == R::TwoPass);
            offNeverSplits = offNeverSplits && (i.Enabled || !plan.Use);
            if (plan.Use) {
              splitIsSafe = splitIsSafe && i.Enabled && !i.NoColorShader && i.HasDepth && i.DepthTestEnabled &&
                            i.DepthWriteEnabled && i.AlphaTestEnabled && !i.AlphaAlwaysPass &&
                            i.FragmentLightingEnabled && i.ProgramSpecialized && i.ShaderHasDiscard &&
                            !i.ShaderWritesFragDepth && !i.ShaderStoresImage && !i.StencilEnabled &&
                            !i.BlendEnable && i.LogicOpIsCopy && i.ColorMask != 0U &&
                            i.FragmentOperationMode == 0U && !i.GlyphOutlineActive && !i.AlphaToCoverage &&
                            i.AlphaOnlyStageReady && i.ColorStageReady &&
                            (i.DepthCompare == C::LessOrEqual || i.DepthCompare == C::GreaterOrEqual) &&
                            plan.Pass1DkDepthCompareOp == (i.DepthCompare == C::LessOrEqual ? 4U : 7U) &&
                            plan.Pass2DkDepthCompareOp == 3U &&
                            (plan.Pass2DkAlphaCompareOp == 2U || plan.Pass2DkAlphaCompareOp == 7U);
            } else {
              skippedPlansAreInert = skippedPlansAreInert && plan.Pass1DkDepthCompareOp == 8U &&
                                     plan.Pass2DkDepthCompareOp == 8U && plan.Pass2DkAlphaCompareOp == 8U &&
                                     plan.Pass2AlphaRef == 0.0F;
            }
            walk.NoteDraw(plan.Reason, 3U);
            refTwoPass += ref == R::TwoPass ? 1U : 0U;
            refCandidates += ref != R::None ? 1U : 0U;
            ++cases;
          }
        }
      }
      Require(cases == (uint64_t{1U} << kFlagBits) * 4U * 3U && matchesRef,
              "Wave B2: PlanPicaCutoutTwoPass matches the reference over the 25165824-case exhaustive walk");
      Require(offNeverSplits, "Wave B2: config off never plans two passes (zero regression by default)");
      Require(splitIsSafe, "Wave B2: every planned split satisfies all exactness preconditions");
      Require(skippedPlansAreInert, "Wave B2: a skipped plan carries no pass state");
      Require(walk.TwoPass == refTwoPass && walk.TwoPass != 0U && walk.TwoPassVertices == 3U * refTwoPass &&
                  walk.Candidates() == refCandidates && walk.Skipped() == refCandidates - refTwoPass &&
                  walk.SkippedOff != 0U && walk.SkippedUnlit != 0U && walk.SkippedProgram != 0U &&
                  walk.SkippedState != 0U && walk.SkippedDepthFunc != 0U && walk.SkippedAlphaFunc != 0U &&
                  walk.SkippedNoShader != 0U,
              "Wave B2: census totals add up over the exhaustive walk and reach every reason");
    }

    // 4) Pass 1 (shader discard on int(alpha * 255.0)) and pass 2 (ROP alpha test) kill the same fragments.
    {
      uint32_t splitAlphaStates = 0U;
      uint64_t alphaSamples = 0U;
      bool killsAgree = true;
      for (const C func : {C::Never, C::Always, C::Equal, C::NotEqual, C::Less, C::LessOrEqual, C::Greater,
                           C::GreaterOrEqual}) {
        for (uint32_t ref = 0U; ref < 256U; ++ref) {
          const PicaCutoutTwoPassPlan plan = planWith([func, ref](PicaCutoutTwoPassInfo& i) {
            i.AlphaCompare = func;
            i.AlphaReference = static_cast<uint8_t>(ref);
          });
          if (!plan.Use) {
            continue;
          }
          ++splitAlphaStates;
          const int refByte = static_cast<int>(ref);
          for (uint32_t k = 0U; k < 256U; ++k) {
            for (const float alpha : {ropTable[k], std::nextafterf(ropTable[k], -1.0F),
                                      std::nextafterf(ropTable[k], 2.0F), static_cast<float>(k) / 255.0F}) {
              if (alpha < 0.0F) {
                continue;
              }
              const int alphaByte = static_cast<int>(alpha * 255.0F);
              const bool shaderKeeps = func == C::Less             ? alphaByte < refByte
                                       : func == C::LessOrEqual    ? alphaByte <= refByte
                                       : func == C::Greater        ? alphaByte > refByte
                                                                   : alphaByte >= refByte;
              const bool ropKeeps = plan.Pass2DkAlphaCompareOp == 7U ? alpha >= plan.Pass2AlphaRef
                                                                     : alpha < plan.Pass2AlphaRef;
              killsAgree = killsAgree && shaderKeeps == ropKeeps;
              ++alphaSamples;
            }
          }
        }
      }
      Require(splitAlphaStates == 4U * 255U && alphaSamples != 0U && killsAgree,
              "Wave B2: pass-1 discard and pass-2 ROP alpha test agree on every byte threshold of all 1020 states");
    }

    // 5) Per-pixel proof: two passes leave the depth and color of the single pass for every fragment
    //    sequence (up to 4 fragments, 3 depths, alive/killed, 3 starting depths) with LessOrEqual /
    //    GreaterOrEqual; a strict compare or a pass 2 without alpha test would not.
    {
      enum class Z { Lequal, Gequal, Less };
      struct Pixel {
        int Depth;
        int Color; // index of the fragment that wrote the color; -1: untouched
        bool operator==(const Pixel&) const = default;
      };
      const auto zPass = [](Z func, int z, int depth) noexcept {
        return func == Z::Lequal ? z <= depth : func == Z::Gequal ? z >= depth : z < depth;
      };
      const auto singlePass = [&](Z func, int startDepth, uint32_t code, uint32_t count) noexcept {
        Pixel pixel{startDepth, -1};
        for (uint32_t f = 0U; f < count; ++f, code /= 6U) {
          const uint32_t digit = code % 6U;
          const int z = static_cast<int>(digit / 2U);
          const bool alive = (digit & 1U) != 0U;
          if (alive && zPass(func, z, pixel.Depth)) {
            pixel.Depth = z;
            pixel.Color = static_cast<int>(f);
          }
        }
        return pixel;
      };
      const auto twoPass = [&](Z func, int startDepth, uint32_t code, uint32_t count,
                               bool pass2AlphaTest) noexcept {
        Pixel pixel{startDepth, -1};
        uint32_t rest = code;
        for (uint32_t f = 0U; f < count; ++f, rest /= 6U) {
          const uint32_t digit = rest % 6U;
          const int z = static_cast<int>(digit / 2U);
          if ((digit & 1U) != 0U && zPass(func, z, pixel.Depth)) {
            pixel.Depth = z; // pass 1: depth only
          }
        }
        rest = code;
        for (uint32_t f = 0U; f < count; ++f, rest /= 6U) {
          const uint32_t digit = rest % 6U;
          const int z = static_cast<int>(digit / 2U);
          const bool alive = (digit & 1U) != 0U;
          if ((alive || !pass2AlphaTest) && z == pixel.Depth) {
            pixel.Color = static_cast<int>(f); // pass 2: EQUAL, no depth write
          }
        }
        return pixel;
      };
      uint64_t sequences = 0U;
      uint64_t lequalMismatches = 0U;
      uint64_t gequalMismatches = 0U;
      uint64_t strictMismatches = 0U;
      uint64_t noAlphaTestMismatches = 0U;
      uint32_t codes = 1U;
      for (uint32_t count = 1U; count <= 4U; ++count) {
        codes *= 6U;
        for (uint32_t code = 0U; code < codes; ++code) {
          for (int startDepth = 0; startDepth < 3; ++startDepth) {
            ++sequences;
            lequalMismatches += singlePass(Z::Lequal, startDepth, code, count) ==
                                        twoPass(Z::Lequal, startDepth, code, count, true)
                                    ? 0U
                                    : 1U;
            gequalMismatches += singlePass(Z::Gequal, startDepth, code, count) ==
                                        twoPass(Z::Gequal, startDepth, code, count, true)
                                    ? 0U
                                    : 1U;
            strictMismatches += singlePass(Z::Less, startDepth, code, count) ==
                                        twoPass(Z::Less, startDepth, code, count, true)
                                    ? 0U
                                    : 1U;
            noAlphaTestMismatches += singlePass(Z::Lequal, startDepth, code, count) ==
                                             twoPass(Z::Lequal, startDepth, code, count, false)
                                         ? 0U
                                         : 1U;
          }
        }
      }
      Require(sequences == 3U * (6U + 36U + 216U + 1296U) && lequalMismatches == 0U && gequalMismatches == 0U,
              "Wave B2: two-pass LessOrEqual / GreaterOrEqual is pixel-exact over all 4662 fragment sequences");
      Require(strictMismatches != 0U && noAlphaTestMismatches != 0U,
              "Wave B2: strict depth compares and an untested pass 2 are inexact, so the planner rejects them");
    }

    // 6) Census, one reason at a time.
    {
      PicaCutoutTwoPassCensus census;
      Require(census.Candidates() == 0U && census.Skipped() == 0U, "Wave B2: a fresh census is empty");
      census.NoteDraw(R::None, 99U);
      census.NoteDraw({});
      Require(census.Candidates() == 0U && census.TwoPassVertices == 0U, "Wave B2: None is not counted");
      census.NoteDraw(R::TwoPass, 30U);
      census.NoteDraw(R::TwoPass, 12U);
      census.NoteDraw(R::SkippedOff, 1000U);
      for (int n = 0; n < 2; ++n) {
        census.NoteDraw(R::SkippedUnlit);
      }
      for (int n = 0; n < 3; ++n) {
        census.NoteDraw(R::SkippedProgram, 7U);
      }
      for (int n = 0; n < 4; ++n) {
        census.NoteDraw(R::SkippedState);
      }
      for (int n = 0; n < 5; ++n) {
        census.NoteDraw(R::SkippedDepthFunc);
      }
      for (int n = 0; n < 6; ++n) {
        census.NoteDraw(R::SkippedAlphaFunc);
      }
      for (int n = 0; n < 7; ++n) {
        census.NoteDraw(R::SkippedNoShader);
      }
      Require(census.TwoPass == 2U && census.TwoPassVertices == 42U && census.SkippedOff == 1U &&
                  census.SkippedUnlit == 2U && census.SkippedProgram == 3U && census.SkippedState == 4U &&
                  census.SkippedDepthFunc == 5U && census.SkippedAlphaFunc == 6U && census.SkippedNoShader == 7U &&
                  census.Skipped() == 28U && census.Candidates() == 30U,
              "Wave B2: census counts each candidate under exactly its reason and vertices only for splits");
      constexpr PicaCutoutTwoPassCensus kConstexprCutoutCensus = [] {
        PicaCutoutTwoPassCensus c;
        c.NoteDraw(R::TwoPass, 6U);
        c.NoteDraw(R::SkippedOff, 6U);
        c.NoteDraw(R::None, 6U);
        return c;
      }();
      static_assert(kConstexprCutoutCensus.TwoPass == 1U && kConstexprCutoutCensus.TwoPassVertices == 6U &&
                    kConstexprCutoutCensus.Skipped() == 1U && kConstexprCutoutCensus.Candidates() == 2U);
    }

    // 7) Pass-1 stage derivation and the zero-rebuild contract: the AlphaOnlyDiscard stage is the canonical
    //    text cut after its hoisted alpha kill; the canonical text, its flags and its layout are untouched.
    {
      const std::string canonical =
          "#version 450\n"
          "layout(location=0) in vec4 pica_primary_color;\n"
          "layout(location=0) out vec4 pica_color;\n"
          "layout(std140, binding=4) uniform PicaFragmentUniforms { vec4 tev_constant[6]; int alpha_reference; };\n"
          "layout(binding=1) uniform sampler2D pica_texture0;\n"
          "uniform sampler2D pica_lighting_lut;\n"
          "void main() {\n"
          "    vec4 combiner_output = texture(pica_texture0, vec2(0.5));\n"
          "    float pica_early_alpha = combiner_output.a;\n"
          "    int alpha_byte = int(pica_early_alpha * 255.0);\n"
          "    if (alpha_byte < alpha_reference) discard;\n"
          "    vec3 lit = combiner_output.rgb * texture(pica_lighting_lut, vec2(0.5)).r;\n"
          "    combiner_output.a = pica_early_alpha;\n"
          "    pica_color = vec4(lit, combiner_output.a);\n"
          "}\n";
      const std::string before = canonical;
      const std::string_view killLine = "    if (alpha_byte < alpha_reference) discard;\n";
      const size_t cut = canonical.find(killLine) + killLine.size();
      std::string derived = "stale";
      const bool built = BuildPicaAlphaOnlyDiscardFragmentSource(canonical, derived);
      Require(built && derived == canonical.substr(0U, cut) + std::string(Fast::Deko3d::kPicaAlphaOnlyDiscardEpilogue),
              "Wave B2: AlphaOnlyDiscard stage is the canonical text through the hoisted kill plus a constant write");
      Require(canonical == before && derived != canonical && derived.find("vec3 lit") == std::string::npos &&
                  derived.find("discard") != std::string::npos,
              "Wave B2: derivation leaves the canonical text untouched and drops the lighting, not the kill");
      const uint8_t canonicalFlags =
          ComputeCanonicalShaderStageFlags(Fast::Deko3d::ShaderStage::Fragment, canonical);
      const uint8_t derivedFlags = ComputeCanonicalShaderStageFlags(Fast::Deko3d::ShaderStage::Fragment, derived);
      Require(derivedFlags == canonicalFlags &&
                  (derivedFlags & Fast::Deko3d::kShaderStageFlagNoDiscard) == 0U &&
                  (derivedFlags & Fast::Deko3d::kShaderStageFlagNoFragDepth) != 0U &&
                  (derivedFlags & Fast::Deko3d::kShaderStageFlagNoImageStore) != 0U &&
                  (derivedFlags & Fast::Deko3d::kShaderStageFlagFloatLut) != 0U &&
                  (derivedFlags & Fast::Deko3d::kShaderStageFlagCompactFragmentUbo) != 0U,
              "Wave B2: AlphaOnlyDiscard stage keeps the stage flags and uniform layout of the stage it was cut from");
      std::string again;
      std::string twice;
      Require(BuildPicaAlphaOnlyDiscardFragmentSource(canonical, again) && again == derived &&
                  BuildPicaAlphaOnlyDiscardFragmentSource(derived, twice) && twice == derived,
              "Wave B2: derivation is deterministic and idempotent (stable text key for the DKSH cache)");
      const auto replaced = [&](std::string_view from, std::string_view to) {
        std::string text = canonical;
        const size_t at = text.find(from);
        Require(at != std::string::npos, "Wave B2: test fixture anchor present");
        text.replace(at, from.size(), to);
        return text;
      };
      const auto rejects = [&](const std::string& text) {
        std::string out = "stale";
        return !BuildPicaAlphaOnlyDiscardFragmentSource(text, out) && out.empty();
      };
      Require(rejects("") && rejects(replaced("float pica_early_alpha", "float pica_alpha_x")),
              "Wave B2: text without the hoisted alpha kill is not derivable");
      Require(rejects(replaced("    combiner_output.a = pica_early_alpha;\n",
                               "    if (lit.r < 0.0) discard;\n")) &&
                  rejects(replaced(") discard;\n", ") { discard; }\n")),
              "Wave B2: a second discard or a kill that is not the hoisted one-liner is not derivable");
      Require(rejects(replaced("    combiner_output.a = pica_early_alpha;\n", "    gl_FragDepth = 0.5;\n")) &&
                  rejects(replaced("#version 450\n", "#version 450\nlayout(early_fragment_tests) in;\n")) &&
                  rejects(replaced("    combiner_output.a = pica_early_alpha;\n",
                                   "    imageStore(pica_shadow_buffer, ivec2(0), uvec4(0U));\n")),
              "Wave B2: gl_FragDepth, early_fragment_tests and image stores are not derivable");
      Require(rejects(replaced("layout(location=0) out vec4 pica_color;\n",
                               "layout(location=0) out vec4 pica_out;\n")) &&
                  rejects(replaced("    float pica_early_alpha = combiner_output.a;\n",
                                   "    if (combiner_output.r >= 0.0) {\n"
                                   "    float pica_early_alpha = combiner_output.a;\n")),
              "Wave B2: a missing color output or a kill below main's top brace level is not derivable");

      // Pass 2 must output the alpha the test looks at.
      static_assert(!PicaNoDiscardFragmentKeepsTestAlpha(""));
      static_assert(PicaNoDiscardFragmentKeepsTestAlpha(
          "void main() {\n    pica_color = vec4(combiner_output.rgb, combiner_output.a);\n}\n"));
      static_assert(PicaNoDiscardFragmentKeepsTestAlpha(
          "void main() {\n    pica_color = vec4(byteround3(combiner_output.rgb), combiner_output.a);\n}\n"));
      static_assert(!PicaNoDiscardFragmentKeepsTestAlpha(
          "void main() {\n    pica_color = vec4(combiner_output.rgb, 1.0);\n}\n"));
      static_assert(!PicaNoDiscardFragmentKeepsTestAlpha(
          "void main() {\n    pica_color = vec4(byteround3(combiner_output.rgb), byteround1(combiner_output.a));\n}\n"));
      static_assert(!PicaNoDiscardFragmentKeepsTestAlpha(
          "void main() {\n    if (a) discard;\n    pica_color = vec4(combiner_output.rgb, combiner_output.a);\n}\n"));
      static_assert(!PicaNoDiscardFragmentKeepsTestAlpha(
          "void main() {\n    gl_FragDepth = 0.5;\n    pica_color = vec4(combiner_output.rgb, combiner_output.a);\n}\n"));
      Require(!PicaNoDiscardFragmentKeepsTestAlpha(canonical) && !PicaNoDiscardFragmentKeepsTestAlpha(derived),
              "Wave B2: discard stages never qualify as the pass-2 color stage");
    }
    std::puts("sm3dl_deko3d_backend_tests: Wave B2 cutout two-pass: ok");
  }
  std::puts("sm3dl_deko3d_backend_tests: ok");
  return 0;
}
